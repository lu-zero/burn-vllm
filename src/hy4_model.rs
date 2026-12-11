//! Hy4-flash CPU forward, transcribed from llama.cpp `hy-v4-flash.cpp` @ 15fcfc735.
//!
//! # Numerics
//!
//! Each token is decoded on its own, with the arithmetic llama.cpp applies to a
//! single-token decode on aarch64 (DotProd + i8mm, weight repacking enabled)
//! reproduced bit for bit: the same activation quantization and kernel reduction
//! orders, libm for the transcendental functions ggml calls, and ggml's own
//! polynomial `expf` where it uses that instead. Decoding the same tokens one at
//! a time, every tensor both sides expose by name and every KV cell compared
//! equal with that oracle along two greedy paths, and the ten single-decode
//! chains of the `hy4-parity` harness (`golden-single-decode.txt`) match.
//!
//! Not covered by that claim:
//! - multi-token batches: llama.cpp runs them through gemm kernels whose
//!   rounding differs, so a prompt decoded in one batch can pick another
//!   near-tie token than the same prompt decoded token by token;
//! - other targets (x86_64, builds without repacking) and other libms. The code
//!   is correct there, but only the configuration above is verified bit for bit;
//! - 512 or more cached keys against a multi-threaded oracle, whose flash
//!   kernel then splits the key range per thread. This implementation does not
//!   depend on `--cpu-threads`.
//!
//! # Environment knobs
//!
//! All off by default.
//! - `HY4_NO_Q8DOT`: dequantize-then-f32-dot for Q8_0 rows instead of the
//!   quantized dots (an A/B aid, not oracle-exact).
//! - `HY4_NO_MV_MANY`: one Rayon dispatch per projection instead of batching
//!   compatible ones.
//! - `HY4_PREFILL_BATCH=1` (`HY4_PREFILL_BATCH_SIZE` tokens per batch): batched
//!   prompt prefill through [`forward_prompt_batch`]; not verified bit for bit.
//! - `HY4_USE_INDEXER`: the pooled indexer instead of all causal cells; not
//!   verified bit for bit.
//! - `HY4_NO_FA_EXACT`: opt out of [`crate::fa_exact`] (the oracle's exact
//!   attention arithmetic, on by default); `HY4_FA_EXACT` is the old opt-in
//!   kernel arithmetic, one-chunk below 64 prompt tokens and tiled from 64)
//!   and, for prompts of at most 128 tokens, the prompt as one batched
//!   prefill -- the oracle's own graph shape, whose per-element arithmetic
//!   differs from the per-token path.
//! - `HY4_DUMP=<dir>`: text dumps of named tensors (one f32 per line) for the
//!   token at `HY4_DUMP_POS`, or every token when unset. Layer 0 only unless
//!   `HY4_DUMP_ALL` is set. `HY4_DUMP_KV_CELLS` adds the KV cache,
//!   `HY4_MOE_DUMP_LAYER=<n>` the MoE intermediates of one layer.
//!
//! # Deliberate approximations
//! - The indexer's top-2048 selection is replaced by all causal MLA cells (valid
//!   while the prompt is shorter than ~2048 cells, where top-k covers them all).
//! - M-RoPE text inputs use one position plane, i.e. plain RoPE on the tail 64 dims.

use crate::cpu_moe::{QuantX, dot_q8};
use crate::hy4::Config;
use crate::quant::{GgmlType, dequant};
use anyhow::{Result, ensure};
use lm_loader::{Gguf, TensorInfo};
use rayon::prelude::*;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Current forward position, used by HY4_DUMP_POS to isolate one prompt token.
static DUMP_POS: AtomicUsize = AtomicUsize::new(usize::MAX);
/// Selected layer for per-layer numeric dumps.
static DUMP_LAYER: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Route Q8_0 rows through ggml's quantized dots. `HY4_NO_Q8DOT` swaps in a
/// dequantize-then-f32-dot path for A/B checks (not oracle-exact).
pub(crate) fn q8dot_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("HY4_NO_Q8DOT").is_none())
}

/// Batch compatible projections into one Rayon dispatch. Default ON; `HY4_NO_MV_MANY`
/// restores the original one-dispatch-per-tensor path for A/B checks.
fn mv_many_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("HY4_NO_MV_MANY").is_none())
}

/// The oracle's nrc=2 MMLA tile for even-count Q8_0 matmuls in the batched
/// prefill. `HY4_NO_PREFILL_TILE` forces the per-row order for A/B checks.
fn tile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("HY4_NO_PREFILL_TILE").is_none())
}

/// Batched prompt prefill. Off by default: `forward` is used verbatim. With
/// `HY4_PREFILL_BATCH=1`, main.rs feeds prompt tokens through `forward_prompt_batch`,
/// which batches the two dominant serial head projections (q_nope @ wk_b and the MLA
/// value decompression @ wv_b) across B tokens and all heads/rows in one Rayon dispatch.
/// The KV-cache, iHC/Engram recurrence, attention and MoE stay sequential and unchanged.
pub fn prefill_batch_enabled() -> bool {
    std::env::var_os("HY4_PREFILL_BATCH").is_some_and(|v| v == "1")
}

/// Tokens per prefill batch (clamped to a sane range).
fn prefill_batch_size() -> usize {
    std::env::var("HY4_PREFILL_BATCH_SIZE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(8)
        .clamp(1, 64)
}

pub struct State {
    /// MLA K rows [576] per layer, oldest first.
    pub kv: Vec<Vec<Vec<f32>>>,
    pub pos: usize,
    pub prev_token: u32,
    /// Token history (oldest first) for the Engram n-gram hash.
    pub tokens: Vec<u32>,
    /// Indexer LID rows [iv(128), ig(128)] per sparse layer, cell order.
    pub lid: Vec<Vec<Vec<f32>>>,
    /// Tokens in the oracle ubatch this forward belongs to. The oracle's
    /// flash-attention driver switches from the one-chunk kernel to the tiled
    /// one at `>= 64` rows, so exact mode follows it. 1 for a decode step.
    pub fa_ubatch: usize,
}

impl State {
    pub fn new(cfg: &Config) -> Self {
        Self {
            kv: vec![Vec::new(); cfg.n_layers - cfg.nextn_layers],
            pos: 0,
            prev_token: 0,
            tokens: Vec::new(),
            lid: vec![Vec::new(); cfg.n_layers - cfg.nextn_layers],
            fa_ubatch: 1,
        }
    }
}

/// Coarse decode phase timing (`HY4_PHASE_TIME=1`): aggregates wall time per
/// phase across `forward_one` calls and prints running per-token averages
/// every 32 calls. Zero cost when the env var is unset.
mod phase_time {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    const NAMES: [&str; 6] = ["pre", "absorb_k", "scores", "decompress_v", "post", "head"];
    static NANOS: [AtomicU64; 6] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

    fn enabled() -> bool {
        *ON.get_or_init(|| std::env::var_os("HY4_PHASE_TIME").is_some())
    }

    /// Runs `f` and, when timing is on, adds its wall time to phase `p`.
    pub fn time<R>(p: usize, f: impl FnOnce() -> R) -> R {
        if !enabled() {
            return f();
        }
        let t = Instant::now();
        let r = f();
        NANOS[p].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }

    /// Bumps the call counter and prints running per-token averages every 32 calls.
    pub fn tick() {
        if !enabled() {
            return;
        }
        let n = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        if n % 32 == 0 {
            let parts: Vec<String> = NAMES
                .iter()
                .zip(NANOS.iter())
                .map(|(name, c)| {
                    format!(
                        "{}={:.1}ms",
                        name,
                        c.load(Ordering::Relaxed) as f64 / n as f64 / 1e6
                    )
                })
                .collect();
            eprintln!("hy4 phases over {n} tokens: {}", parts.join(" "));
        }
    }
}

pub struct Model<'a> {
    g: &'a Gguf,
    pub cfg: Config,
    shard2: Option<std::path::PathBuf>,
}

/// Dump directory from `HY4_DUMP`; `None` means every dump is a no-op.
fn dump_dir() -> Option<&'static str> {
    static DIR: OnceLock<Option<String>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var("HY4_DUMP").ok())
        .as_deref()
}

/// Whether the per-layer tensors of layer `il` are dumped: every layer with
/// `HY4_DUMP_ALL`, otherwise layer 0 only.
pub(crate) fn dump_layer(il: usize) -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    dump_dir().is_some()
        && (il == 0 || *ALL.get_or_init(|| std::env::var_os("HY4_DUMP_ALL").is_some()))
}

/// Write `data` as text, one f32 per line, to
/// `$HY4_DUMP/rust_s0_<name>[_l<layer>].bin`. With `HY4_DUMP_POS` set, only the
/// token at that position is written.
pub(crate) fn dump(name: &str, data: &[f32]) {
    let Some(dir) = dump_dir() else {
        return;
    };
    if let Ok(pos) = std::env::var("HY4_DUMP_POS") {
        let cur = DUMP_POS.load(Ordering::Relaxed);
        if pos.parse::<usize>().is_ok_and(|p| p != cur) {
            return;
        }
    }
    let cur_layer = DUMP_LAYER.load(Ordering::Relaxed);
    let layer = (cur_layer != usize::MAX)
        .then(|| format!("_l{cur_layer}"))
        .unwrap_or_default();
    let path = format!("{dir}/rust_s0_{name}{layer}.bin");
    use std::io::Write;
    if let Ok(mut f) = std::fs::File::create(&path) {
        for &v in data {
            writeln!(f, "{v}").ok();
        }
    }
}
fn f32_vec(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let (t, raw) = tensor(g, name)?;
    ensure!(
        t.ty == GgmlType::F32,
        "{name}: expected F32, got {:?}",
        t.ty
    );
    Ok(bytemuck::cast_slice::<u8, f32>(raw).to_vec())
}

fn tensor<'a>(g: &'a Gguf, name: &str) -> Result<(&'a TensorInfo, &'a [u8])> {
    let t = g.tensor(name)?;
    Ok((t, g.bytes(t)))
}

/// Matvec: `out[r] = sum_j w[r,j] * x[j]`.
///
/// Q8_0 rows go through `dot_q8` with per-32 quantized activations, so the dequantized
/// scratch row disappears and the optimized backends can fuse the dot. Every other
/// format keeps the exact dequantize-then-f32-dot path.
/// Items per Rayon task. The per-row dots are small enough that one task per
/// row costs more in Rayon bookkeeping than in the dot itself, so each task
/// gets a contiguous span (~4 tasks per thread left for load balancing).
fn rayon_chunk_size(items: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    (items / (threads * 4)).clamp(64, 16_384).max(1)
}

/// ggml's dot over a dequantized row. BF16 is special: on ARM the oracle's
/// `ggml_vec_dot_bf16` has no SIMD path, and it rounds the activation to BF16
/// (round-to-nearest-even) before multiplying: f32 products accumulated in a
/// double (`ggml_float`), converted once at the end. Every other type keeps
/// the plain f32 accumulation.
fn dot_dequant(ty: GgmlType, scratch: &[f32], x: &[f32]) -> f32 {
    if ty == GgmlType::Bf16 {
        let mut acc = 0.0f64;
        for (a, &b) in scratch.iter().zip(x) {
            // ggml_fp32_to_bf16: round-to-nearest-even on the top 16 bits.
            let bits = b.to_bits();
            let rounded = bits.wrapping_add(0x8000 + ((bits >> 16) & 1)) >> 16;
            let b = f32::from_bits(rounded << 16);
            acc += f64::from(a * b);
        }
        acc as f32
    } else {
        scratch.iter().zip(x).map(|(a, b)| a * b).sum()
    }
}

fn matvec(t: &TensorInfo, raw: &[u8], x: &[f32]) -> Vec<f32> {
    ensure_dims(t, x.len());
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let rb = t.ty.row_bytes(cols).expect("hy4: row_bytes");
    let qx = (t.ty == GgmlType::Q8_0 && q8dot_enabled() && x.len() % 32 == 0)
        .then(|| QuantX::from_f32(x));
    let mut out = vec![0.0f32; rows];
    let chunk = rayon_chunk_size(rows);
    out.par_chunks_mut(chunk).enumerate().for_each_init(
        || vec![0.0f32; cols],
        |scratch, (ci, dst)| {
            for (k, o) in dst.iter_mut().enumerate() {
                let r = ci * chunk + k;
                let row = &raw[r * rb..(r + 1) * rb];
                *o = if let Some(qx) = &qx {
                    dot_q8(t.ty, row, qx, x)
                } else if t.ty == GgmlType::F32 {
                    crate::cpu_moe::dot_scalar(t.ty, row, x)
                } else {
                    dequant(t.ty, row, scratch).expect("hy4: row length");
                    dot_dequant(t.ty, scratch, x)
                };
            }
        },
    );
    out
}
/// Reusable staging buffer for the grouped dispatches: one flat f32 buffer,
/// taken out of the pool for a call and returned afterwards. Every element is
/// written before it is read, so stale contents are never observed; this just
/// keeps the multi-MB allocations from churning every layer.
fn staging_pool() -> &'static std::sync::Mutex<Vec<f32>> {
    static POOL: OnceLock<std::sync::Mutex<Vec<f32>>> = OnceLock::new();
    POOL.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

fn pool_lock() -> std::sync::MutexGuard<'static, Vec<f32>> {
    staging_pool()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// [`matvec`] for several token activations at once: every weight row is read
/// once and dotted against each activation with the same per-row kernel as
/// `matvec`. Output is per token, `[rows]`.
fn matvec_grouped(t: &TensorInfo, raw: &[u8], xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    ensure_dims(t, xs[0].len());
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let rb = t.ty.row_bytes(cols).expect("hy4: row_bytes");
    let n = xs.len();
    let qxs: Vec<Option<QuantX>> = xs
        .iter()
        .map(|x| {
            (t.ty == GgmlType::Q8_0 && q8dot_enabled() && x.len() % 32 == 0)
                .then(|| QuantX::from_f32(x))
        })
        .collect();
    let mut pooled = pool_lock();
    if pooled.len() < rows * n {
        pooled.resize(rows * n, 0.0);
    }
    {
        let flat = &mut pooled[..rows * n];
        let chunk = rayon_chunk_size(rows);
        flat.par_chunks_mut(chunk * n).enumerate().for_each_init(
            || vec![0.0f32; cols],
            |scratch, (ci, block)| {
                for (k, out_row) in block.chunks_mut(n).enumerate() {
                    let r = ci * chunk + k;
                    let row = &raw[r * rb..(r + 1) * rb];
                    for (ti, o) in out_row.iter_mut().enumerate() {
                        *o = match &qxs[ti] {
                            Some(qx) => dot_q8(t.ty, row, qx, &xs[ti]),
                            None => {
                                if t.ty == GgmlType::F32 {
                                    crate::cpu_moe::dot_scalar(t.ty, row, &xs[ti])
                                } else {
                                    dequant(t.ty, row, scratch).expect("hy4: row length");
                                    dot_dequant(t.ty, scratch, &xs[ti])
                                }
                            }
                        };
                    }
                }
            },
        );
    }
    let mut out = vec![vec![0.0f32; rows]; n];
    for (ti, o) in out.iter_mut().enumerate() {
        for (r, v) in o.iter_mut().enumerate() {
            *v = pooled[r * n + ti];
        }
    }
    out
}

/// Per-tensor plan for `matvec_many`: row geometry plus the optional Q8_0 activation
/// quantization. Reproduces `matvec`'s per-row math exactly.
struct MatvecPlan {
    cols: usize,
    rows: usize,
    rb: usize,
    qx: Option<QuantX>,
}

/// Matvec several tensors in ONE Rayon dispatch over (tensor, row), then split the
/// concatenated output back into per-tensor vectors. `xs[i]` belongs to `weights[i]`;
/// callers pass the same slice repeatedly for projections sharing an activation.
///
/// Each row uses the same dequant/dot and element order as `matvec`, so results are
/// bit-identical to issuing separate dispatches.
fn matvec_many(weights: &[(&TensorInfo, &[u8])], xs: &[&[f32]]) -> Vec<Vec<f32>> {
    assert_eq!(
        weights.len(),
        xs.len(),
        "matvec_many: weights/xs length mismatch"
    );
    let mut plans = Vec::with_capacity(weights.len());
    let mut starts = Vec::with_capacity(weights.len() + 1);
    starts.push(0usize);
    for (&(t, _), &x) in weights.iter().zip(xs) {
        ensure_dims(t, x.len());
        let cols = t.dims[0] as usize;
        plans.push(MatvecPlan {
            cols,
            rows: t.dims[1] as usize,
            rb: t.ty.row_bytes(cols).expect("hy4: row_bytes"),
            qx: (t.ty == GgmlType::Q8_0 && q8dot_enabled() && x.len() % 32 == 0)
                .then(|| QuantX::from_f32(x)),
        });
        starts.push(starts.last().copied().unwrap() + plans.last().unwrap().rows);
    }
    let total = *starts.last().unwrap();
    let scratch_cols = plans.iter().map(|p| p.cols).max().unwrap_or(0);
    // Write into a preallocated flat output instead of collecting: one Rayon dispatch,
    // one output allocation, no per-row intermediate Vec.
    let mut values = vec![0.0f32; total];
    let chunk = rayon_chunk_size(total);
    values.par_chunks_mut(chunk).enumerate().for_each_init(
        || vec![0.0f32; scratch_cols],
        |scratch, (ci, slice)| {
            for (k, dst) in slice.iter_mut().enumerate() {
                let idx = ci * chunk + k;
                let ti = starts.partition_point(|&s| s <= idx) - 1;
                let r = idx - starts[ti];
                let plan = &plans[ti];
                let (t, raw) = weights[ti];
                let row = &raw[r * plan.rb..(r + 1) * plan.rb];
                let x = xs[ti];
                *dst = match &plan.qx {
                    Some(qx) => dot_q8(t.ty, row, qx, x),
                    None => {
                        let scratch = &mut scratch[..plan.cols];
                        dequant(t.ty, row, scratch).expect("hy4: row length");
                        dot_dequant(t.ty, scratch, x)
                    }
                };
            }
        },
    );
    (0..weights.len())
        .map(|i| values[starts[i]..starts[i + 1]].to_vec())
        .collect()
}

/// K-quant expert row against a Q8_K-quantized activation, using the
/// repacked-gemv arithmetic the oracle runs on this class of CPU. `None` when
/// the type or the activation length is not handled.
fn kquant_row(ty: GgmlType, row: &[u8], q8s: &[crate::q8k::Q8K]) -> Option<f32> {
    match ty {
        GgmlType::Q4K => Some(crate::q8k::dot_q4_k_q8_k_repack_blocks(row, q8s).ok()?),
        GgmlType::Q6K => Some(crate::q8k::dot_q6_k_q8_k_repack_blocks(row, q8s).ok()?),
        _ => None,
    }
}

/// Assert that the weight takes `cols` inputs.
fn ensure_dims(t: &TensorInfo, cols: usize) {
    assert_eq!(t.dims[0] as usize, cols, "{}: cols mismatch", t.name);
}

/// Compute one matvec per expert in a SINGLE Rayon dispatch over (expert, row).
fn experts_matvec(t: &TensorInfo, raw: &[u8], experts: &[usize], xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let rb = t.ty.row_bytes(cols).expect("hy4: row_bytes");
    let per = rows * rb;
    let kquant = matches!(t.ty, GgmlType::Q4K | GgmlType::Q6K) && cols % 256 == 0;
    let q8s: Vec<Vec<crate::q8k::Q8K>> = if kquant {
        xs.iter()
            .map(|x| crate::q8k::quantize_q8_k_blocks(x).expect("hy4: 256-aligned activation"))
            .collect()
    } else {
        Vec::new()
    };
    let items = experts.len() * rows;
    let mut values = vec![0.0f32; items];
    let chunk = rayon_chunk_size(items);
    values.par_chunks_mut(chunk).enumerate().for_each_init(
        || vec![0.0f32; cols],
        |scratch, (ci, slice)| {
            for (k, dst) in slice.iter_mut().enumerate() {
                let idx = ci * chunk + k;
                let ei = idx / rows;
                let r = idx % rows;
                let base = &raw[experts[ei] * per..(experts[ei] + 1) * per];
                let row = &base[r * rb..(r + 1) * rb];
                if kquant {
                    if let Some(v) = kquant_row(t.ty, row, &q8s[ei]) {
                        *dst = v;
                        continue;
                    }
                }
                dequant(t.ty, row, scratch).expect("hy4: row length");
                *dst = scratch.iter().zip(&xs[ei]).map(|(a, b)| a * b).sum();
            }
        },
    );
    (0..experts.len())
        .map(|ei| values[ei * rows..(ei + 1) * rows].to_vec())
        .collect()
}

/// Compute two expert projections sharing one activation in a SINGLE Rayon dispatch
/// over (tensor, expert, row). Row order and per-row math match two consecutive
/// `experts_matvec` calls exactly, so down/routed_up stay untouched.
fn experts_matvec_pair(
    ta: &TensorInfo,
    ra: &[u8],
    tb: &TensorInfo,
    rb: &[u8],
    experts: &[usize],
    x: &[f32],
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    ensure_dims(ta, x.len());
    ensure_dims(tb, x.len());
    let cols = ta.dims[0] as usize;
    let rows_a = ta.dims[1] as usize;
    let rows_b = tb.dims[1] as usize;
    let ra_bytes = ta.ty.row_bytes(cols).expect("hy4: row_bytes");
    let rb_bytes = tb.ty.row_bytes(cols).expect("hy4: row_bytes");
    let per_a = rows_a * ra_bytes;
    let per_b = rows_b * rb_bytes;
    let split = experts.len() * rows_a;
    let q8s: Option<Vec<crate::q8k::Q8K>> = (cols % 256 == 0
        && matches!(ta.ty, GgmlType::Q4K | GgmlType::Q6K)
        && matches!(tb.ty, GgmlType::Q4K | GgmlType::Q6K))
    .then(|| crate::q8k::quantize_q8_k_blocks(x).expect("hy4: 256-aligned activation"));
    let mut values = vec![0.0f32; split + experts.len() * rows_b];
    let items = values.len();
    let chunk = rayon_chunk_size(items);
    values.par_chunks_mut(chunk).enumerate().for_each_init(
        || vec![0.0f32; cols],
        |scratch, (ci, slice)| {
            for (k, dst) in slice.iter_mut().enumerate() {
                let idx = ci * chunk + k;
                let (first, local) = if idx < split {
                    (true, idx)
                } else {
                    (false, idx - split)
                };
                let (t, raw, row_bytes, rows, per) = if first {
                    (ta, ra, ra_bytes, rows_a, per_a)
                } else {
                    (tb, rb, rb_bytes, rows_b, per_b)
                };
                let ei = local / rows;
                let r = local % rows;
                let base = &raw[experts[ei] * per..(experts[ei] + 1) * per];
                let row = &base[r * row_bytes..(r + 1) * row_bytes];
                if let Some(q8s) = &q8s {
                    if let Some(v) = kquant_row(t.ty, row, q8s) {
                        *dst = v;
                        continue;
                    }
                }
                dequant(t.ty, row, scratch).expect("hy4: row length");
                *dst = dot_dequant(t.ty, scratch, x);
            }
        },
    );
    let a = (0..experts.len())
        .map(|ei| values[ei * rows_a..(ei + 1) * rows_a].to_vec())
        .collect();
    let b = (0..experts.len())
        .map(|ei| values[split + ei * rows_b..split + (ei + 1) * rows_b].to_vec())
        .collect();
    (a, b)
}

/// Per-expert token groups over one prefill chunk: `groups[e]` lists the
/// `(token index, slot in that token's expert order)` pairs that selected
/// expert `e`, in token order. Keeping the slot keeps every token's
/// accumulation order over its experts identical to the per-token path.
fn expert_groups(ids_all: &[Vec<usize>], n_experts: usize) -> Vec<Vec<(usize, usize)>> {
    let mut groups = vec![Vec::new(); n_experts];
    for (ti, ids) in ids_all.iter().enumerate() {
        for (slot, &e) in ids.iter().enumerate() {
            groups[e].push((ti, slot));
        }
    }
    groups
}

/// One `(expert weight row, token activation)` dot: the exact kernel of
/// `experts_matvec` / `experts_matvec_pair`, shared by the per-token and
/// grouped dispatches.
#[inline]
fn expert_row_dot(
    t: &TensorInfo,
    row: &[u8],
    scratch: &mut [f32],
    q8: Option<&[crate::q8k::Q8K]>,
    x: &[f32],
) -> f32 {
    if let Some(q8) = q8 {
        if let Some(v) = kquant_row(t.ty, row, q8) {
            return v;
        }
    }
    dequant(t.ty, row, scratch).expect("hy4: row length");
    dot_dequant(t.ty, scratch, x)
}

/// [`experts_matvec`] for a whole chunk, grouped by expert: every weight row
/// is read once and dotted against every token that selected that expert.
/// Output is per token, `[slot][row]` in the token's selection order.
fn experts_matvec_grouped_with(
    t: &TensorInfo,
    raw: &[u8],
    groups: &[Vec<(usize, usize)>],
    xs: &[Vec<f32>],
    n_used: usize,
    q8s: Option<&[Vec<crate::q8k::Q8K>]>,
    per_slot: bool,
) -> Vec<Vec<f32>> {
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let rb = t.ty.row_bytes(cols).expect("hy4: row_bytes");
    let per = rows * rb;
    let n = xs.len();
    // Expert-major: one task streams an expert's rows once and dots them
    // against every token in that expert's group. Each task writes its own
    // staging slice, so no two tasks touch the same element.
    let offsets: Vec<usize> = {
        let mut o = Vec::with_capacity(groups.len() + 1);
        o.push(0usize);
        for grp in groups {
            o.push(o.last().copied().unwrap() + rows * grp.len());
        }
        o
    };
    let total = *offsets.last().unwrap();
    let mut pooled = pool_lock();
    if pooled.len() < total {
        pooled.resize(total, 0.0);
    }
    {
        let mut rest = &mut pooled[..total];
        let mut slices: Vec<&mut [f32]> = Vec::with_capacity(groups.len());
        for grp in groups {
            let (a, b) = rest.split_at_mut(rows * grp.len());
            slices.push(a);
            rest = b;
        }
        slices.par_iter_mut().enumerate().for_each_init(
            || vec![0.0f32; cols],
            |scratch, (e, out_e)| {
                let grp = &groups[e];
                if grp.is_empty() {
                    return;
                }
                let base = &raw[e * per..(e + 1) * per];
                for r in 0..rows {
                    let row = &base[r * rb..(r + 1) * rb];
                    for (gi, &(ti, slot)) in grp.iter().enumerate() {
                        // up/gate share one activation across a token's slots;
                        // down consumes the per-slot swiglu output.
                        let act = if per_slot {
                            &xs[ti][slot * cols..(slot + 1) * cols]
                        } else {
                            &xs[ti]
                        };
                        let q8 = q8s.map(|q| {
                            if per_slot {
                                q[ti * n_used + slot].as_slice()
                            } else {
                                q[ti].as_slice()
                            }
                        });
                        out_e[gi * rows + r] = expert_row_dot(t, row, scratch, q8, act);
                    }
                }
            },
        );
    }
    // Scatter each token's slots back into its selection order.
    let mut out = vec![vec![0.0f32; n_used * rows]; n];
    for (e, grp) in groups.iter().enumerate() {
        for (gi, &(ti, slot)) in grp.iter().enumerate() {
            out[ti][slot * rows..(slot + 1) * rows]
                .copy_from_slice(&pooled[offsets[e] + gi * rows..offsets[e] + (gi + 1) * rows]);
        }
    }
    out
}

/// [`experts_matvec`] grouped by expert, with this tensor's own K-quant plan.
fn experts_matvec_grouped(
    t: &TensorInfo,
    raw: &[u8],
    groups: &[Vec<(usize, usize)>],
    xs: &[Vec<f32>],
    n_used: usize,
) -> Vec<Vec<f32>> {
    let cols = t.dims[0] as usize;
    let kquant = matches!(t.ty, GgmlType::Q4K | GgmlType::Q6K) && cols % 256 == 0;
    let q8s: Option<Vec<Vec<crate::q8k::Q8K>>> = kquant.then(|| {
        xs.iter()
            .map(|x| crate::q8k::quantize_q8_k_blocks(x).expect("hy4: 256-aligned activation"))
            .collect()
    });
    experts_matvec_grouped_with(t, raw, groups, xs, n_used, q8s.as_deref(), false)
}

/// [`experts_matvec_grouped`] where each `(token, slot)` has its own activation
/// (`xs[ti]` is `[slot][cols]`, the swiglu output of the down projection).
fn experts_matvec_grouped_slot(
    t: &TensorInfo,
    raw: &[u8],
    groups: &[Vec<(usize, usize)>],
    xs: &[Vec<f32>],
    n_used: usize,
) -> Vec<Vec<f32>> {
    let cols = t.dims[0] as usize;
    let kquant = matches!(t.ty, GgmlType::Q4K | GgmlType::Q6K) && cols % 256 == 0;
    let q8s: Option<Vec<Vec<crate::q8k::Q8K>>> = kquant.then(|| {
        xs.iter()
            .flat_map(|x| {
                x.chunks_exact(cols).map(|c| {
                    crate::q8k::quantize_q8_k_blocks(c).expect("hy4: 256-aligned activation")
                })
            })
            .collect()
    });
    experts_matvec_grouped_with(t, raw, groups, xs, n_used, q8s.as_deref(), true)
}

/// [`experts_matvec_pair`] grouped by expert: the same joint K-quant decision
/// (both tensors K-quant, one activation quantization per token).
fn experts_matvec_pair_grouped(
    ta: &TensorInfo,
    ra: &[u8],
    tb: &TensorInfo,
    rb: &[u8],
    groups: &[Vec<(usize, usize)>],
    xs: &[Vec<f32>],
    n_used: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    ensure_dims(ta, xs[0].len());
    ensure_dims(tb, xs[0].len());
    let cols = ta.dims[0] as usize;
    let q8s: Option<Vec<Vec<crate::q8k::Q8K>>> = (cols % 256 == 0
        && matches!(ta.ty, GgmlType::Q4K | GgmlType::Q6K)
        && matches!(tb.ty, GgmlType::Q4K | GgmlType::Q6K))
    .then(|| {
        xs.iter()
            .map(|x| crate::q8k::quantize_q8_k_blocks(x).expect("hy4: 256-aligned activation"))
            .collect()
    });
    (
        experts_matvec_grouped_with(ta, ra, groups, xs, n_used, q8s.as_deref(), false),
        experts_matvec_grouped_with(tb, rb, groups, xs, n_used, q8s.as_deref(), false),
    )
}

/// Batched head-slice matvec over a 3-D `[cols, rows, heads]` weight.
///
/// `inputs[i]` is one token's head-major activation `[heads * cols]`; the result is the
/// same-shaped concatenation of `heads` matvecs against `W[.., .., h]`. With prefill
/// batching enabled every (token, head, row) is one Rayon dispatch; otherwise the
/// original serial token/head/row loops are used. Both paths use the exact same per-row
/// dequant/dot and element order, so predictions are bit-identical.
/// Two weight rows against one activation with the 2-row MMLA kernel;
/// `None` falls back to two single-row dots.
#[cfg(target_arch = "aarch64")]
fn dot2(row0: &[u8], row1: &[u8], qx: &QuantX) -> Option<(f32, f32)> {
    crate::cpu_moe::neon::q8_0_tile_dot2(row0, row1, qx)
}

#[cfg(not(target_arch = "aarch64"))]
fn dot2(_row0: &[u8], _row1: &[u8], _qx: &QuantX) -> Option<(f32, f32)> {
    None
}

fn heads_matvec_many(
    t: &TensorInfo,
    raw: &[u8],
    heads: usize,
    inputs: &[Vec<f32>],
) -> Vec<Vec<f32>> {
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    for x in inputs {
        assert_eq!(
            x.len(),
            heads * cols,
            "{}: head activation mismatch",
            t.name
        );
    }
    let rb = t.ty.row_bytes(cols).expect("hy4: row_bytes");
    let per = raw.len() / heads;
    let mut out = vec![vec![0.0f32; heads * rows]; inputs.len()];
    // A single activation row is the plain per-element kernel.
    if inputs.len() == 1 {
        for (o, x) in out.iter_mut().zip(inputs) {
            for h in 0..heads {
                let base = &raw[h * per..(h + 1) * per];
                let xh = &x[h * cols..(h + 1) * cols];
                let qx = QuantX::from_f32(xh);
                let mut scratch = vec![0.0f32; cols];
                for r in 0..rows {
                    let row = &base[r * rb..(r + 1) * rb];
                    o[h * rows + r] = if t.ty == GgmlType::Q8_0 && q8dot_enabled() {
                        crate::cpu_moe::dot_q8_3d(t.ty, row, &qx, xh)
                    } else {
                        dequant(t.ty, row, &mut scratch).expect("hy4: row length");
                        dot_dequant(t.ty, &scratch, xh)
                    };
                }
            }
        }
        return out;
    }
    // Several activation rows: group by weight row. Each (head, row) is read
    // once and dotted against every token, instead of once per token; the
    // per-(token, row) kernel and its operands are unchanged.
    let n = inputs.len();
    let hr = heads * rows;
    // Pure per-activation quantization: parallel, order preserved.
    let qxs: Vec<QuantX> = inputs
        .par_iter()
        .flat_map_iter(|x| (0..heads).map(move |h| QuantX::from_f32(&x[h * cols..(h + 1) * cols])))
        .collect();
    let q8ok = t.ty == GgmlType::Q8_0 && q8dot_enabled();
    // Even row counts take the oracle's nrc=2 MMLA tile (as the per-row path
    // did); the 2-row kernel needs i8mm and falls back per row without it.
    let pair_tile = q8ok && n % 2 == 0 && n >= 2 && tile_enabled();
    let mut pooled = pool_lock();
    if pooled.len() < hr * n {
        pooled.resize(hr * n, 0.0);
    }
    {
        let flat = &mut pooled[..hr * n];
        let pair = pair_tile && rows % 2 == 0;
        let step = if pair { 2 * n } else { n };
        flat.par_chunks_mut(step).enumerate().for_each_init(
            || vec![0.0f32; cols],
            |scratch, (idx, dst)| {
                let g = idx * (step / n);
                let h = g / rows;
                let r0 = g % rows;
                let base = &raw[h * per..(h + 1) * per];
                if pair {
                    let row0 = &base[r0 * rb..(r0 + 1) * rb];
                    let row1 = &base[(r0 + 1) * rb..(r0 + 2) * rb];
                    for ti in 0..n {
                        let qx = &qxs[ti * heads + h];
                        let (a, b) = match dot2(row0, row1, qx) {
                            Some(v) => v,
                            None => (
                                crate::cpu_moe::q8_0_tile_dot(row0, qx),
                                crate::cpu_moe::q8_0_tile_dot(row1, qx),
                            ),
                        };
                        dst[ti] = a;
                        dst[n + ti] = b;
                    }
                } else {
                    for (ri, row) in [r0, r0 + 1]
                        .into_iter()
                        .take(step / n)
                        .map(|r| &base[r * rb..(r + 1) * rb])
                        .enumerate()
                    {
                        for ti in 0..n {
                            let xh = &inputs[ti][h * cols..(h + 1) * cols];
                            let qx = &qxs[ti * heads + h];
                            dst[ri * n + ti] = if q8ok {
                                if n % 2 == 0 && n >= 2 && tile_enabled() {
                                    crate::cpu_moe::q8_0_tile_dot(row, qx)
                                } else {
                                    crate::cpu_moe::dot_q8_3d(t.ty, row, qx, xh)
                                }
                            } else {
                                dequant(t.ty, row, scratch).expect("hy4: row length");
                                dot_dequant(t.ty, scratch, xh)
                            };
                        }
                    }
                }
            },
        );
    }
    // Blocked transpose [head*row][token] -> [token][head*row].
    out.par_chunks_mut(64).enumerate().for_each(|(blk, ob)| {
        let ti0 = blk * 64;
        let tn = ob.len();
        let mut j0 = 0usize;
        while j0 < hr {
            let jn = (hr - j0).min(64);
            let mut tile = [[0.0f32; 64]; 64];
            for jj in 0..jn {
                for (k, tk) in tile.iter_mut().enumerate().take(tn) {
                    tk[jj] = pooled[(j0 + jj) * n + ti0 + k];
                }
            }
            for (k, o) in ob.iter_mut().enumerate() {
                o[j0..j0 + jn].copy_from_slice(&tile[k][..jn]);
            }
            j0 += 64;
        }
    });
    out
}

/// C library `expf`, bit-identical to ggml's `expf`. Rust's `f32::exp` uses its own
/// implementation and differs in the last ulp.
pub(crate) fn expf(x: f32) -> f32 {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn expf(x: f32) -> f32;
        }
        // SAFETY: libm expf is a pure function.
        unsafe { expf(x) }
    }
    #[cfg(not(unix))]
    {
        x.exp()
    }
}

/// C library `powf`, matching ggml's RoPE theta scale bit for bit (Rust's
/// `f32::powf` uses its own implementation).
pub(crate) fn powf(x: f32, y: f32) -> f32 {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn powf(x: f32, y: f32) -> f32;
        }
        // SAFETY: libm powf is a pure function.
        unsafe { powf(x, y) }
    }
    #[cfg(not(unix))]
    {
        x.powf(y)
    }
}

/// ggml's vectorized `expf` (`ggml_v_expf`, the "arm limited optimized routine"
/// behind its NEON SiLU kernel): an f32 polynomial with fused multiply-adds. It
/// differs from libm `expf` in the last ulp on roughly half of all inputs, so
/// anything that goes through `ggml_swiglu_split` (the dense and shared-expert
/// FFNs) needs this arithmetic rather than `expf`.
fn ggml_v_expf(x: f32) -> f32 {
    const R: f32 = 12582912.0; // 0x1.8p23
    const LOG2E: f32 = f32::from_bits(0x3fb8_aa3b);
    const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
    const LN2_LO: f32 = f32::from_bits(0x35bf_be8e);
    const C0: f32 = f32::from_bits(0x3f7f_fff6);
    const C1: f32 = f32::from_bits(0x3eff_fedb);
    const C2: f32 = f32::from_bits(0x3e2a_af33);
    const C3: f32 = f32::from_bits(0x3d2b_9f17);
    const C4: f32 = f32::from_bits(0x3c07_2010);

    let z = x.mul_add(LOG2E, R);
    let n = z - R;
    let b = (-n).mul_add(LN2_HI, x);
    let b = (-n).mul_add(LN2_LO, b);
    // 2^n through the exponent field: low 9 bits of `z`'s mantissa become the
    // biased exponent once added to the bits of 1.0.
    let e = z.to_bits() << 23;
    let k = f32::from_bits(e.wrapping_add(1.0f32.to_bits()));
    let u = b * b;
    let p1 = C2.mul_add(b, C1);
    let p2 = C4.mul_add(b, C3);
    let big = p2.mul_add(u, p1);
    let j = big.mul_add(u, C0 * b);
    if n.abs() <= 126.0 {
        return k.mul_add(j, k);
    }
    // Wide-exponent path: scale by 2^(+-126) to stay in range.
    let d = if n <= 0.0 { 0x8200_0000u32 } else { 0 };
    let s1 = f32::from_bits(d.wrapping_add(0x7f00_0000));
    let s2 = f32::from_bits(e.wrapping_sub(d));
    if n.abs() > 192.0 {
        s1 * s1
    } else {
        s2.mul_add(s2, j) * s1
    }
}

/// `ggml_vec_swiglu_f32`: groups of four go through the vector SiLU (polynomial
/// `expf`, then a division), a scalar tail through libm `expf`.
fn swiglu_split(gate: &[f32], up: &[f32]) -> Vec<f32> {
    let n = gate.len();
    debug_assert_eq!(n, up.len());
    let mut out = vec![0.0f32; n];
    let tail = n & !3;
    for i in 0..tail {
        out[i] = gate[i] / (1.0 + ggml_v_expf(-gate[i])) * up[i];
    }
    for i in tail..n {
        out[i] = gate[i] / (1.0 + expf(-gate[i])) * up[i];
    }
    out
}

/// C library `cosf`/`sinf`, matching ggml's RoPE bit for bit (unlike Rust's).
pub(crate) fn cos_sin_f32(x: f32) -> (f32, f32) {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn cosf(x: f32) -> f32;
            fn sinf(x: f32) -> f32;
        }
        // SAFETY: libm cosf/sinf are pure functions.
        unsafe { (cosf(x), sinf(x)) }
    }
    #[cfg(not(unix))]
    {
        (x.cos(), x.sin())
    }
}

/// The oracle's KV cache stores cells as f16, so attention sees f16-rounded K/V.
fn kv_cell(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect()
}

/// Reduction order of ggml's NEON `ggml_vec_dot_f32`: four `float32x4`
/// accumulators over 16-element blocks with fused multiply-add, a pairwise
/// lane reduction, then a scalar tail. On aarch64 the four accumulators are
/// real `float32x4` `vfmaq` lanes -- per element a fused multiply-add into the
/// same lane, which is exactly what the scalar pattern spells out -- so the
/// two forms are bit-identical.
fn dot_f32_ggml_n(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let np = n & !15;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; the lane mapping below matches
        // the scalar pattern element for element.
        unsafe {
            use core::arch::aarch64::*;
            let mut acc = [vdupq_n_f32(0.0f32); 4];
            let mut i = 0usize;
            while i < np {
                for j in 0..4 {
                    let o = i + 4 * j;
                    let va = vld1q_f32(a.as_ptr().add(o));
                    let vb = vld1q_f32(b.as_ptr().add(o));
                    acc[j] = vfmaq_f32(acc[j], va, vb);
                }
                i += 16;
            }
            for j in 0..2 {
                acc[j] = vaddq_f32(acc[j], acc[j + 2]);
            }
            acc[0] = vaddq_f32(acc[0], acc[1]);
            // vaddvq_f32: pairwise within the vector, i.e. (v0+v1) + (v2+v3).
            let mut sum = vaddvq_f32(acc[0]);
            for k in np..n {
                sum += a[k] * b[k];
            }
            sum
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut acc = [[0.0f32; 4]; 4];
        for i in (0..np).step_by(16) {
            for j in 0..4 {
                for l in 0..4 {
                    let k = i + 4 * j + l;
                    acc[j][l] = a[k].mul_add(b[k], acc[j][l]);
                }
            }
        }
        for j in 0..2 {
            for l in 0..4 {
                acc[j][l] += acc[j + 2][l];
            }
        }
        for l in 0..4 {
            acc[0][l] += acc[1][l];
        }
        // vaddvq_f32: pairwise within the vector, i.e. (v0+v1) + (v2+v3).
        let mut sum = (acc[0][0] + acc[0][1]) + (acc[0][2] + acc[0][3]);
        for k in np..n {
            sum += a[k] * b[k];
        }
        sum
    }
}

/// ggml `ggml_vec_dot_f16_f32` over two contiguous vectors: the same
/// 64-element chunking with a double accumulator as the pair-iterator form
/// (the cache cells are already f16-rounded at write time, so reading them as
/// f32 is value-identical to widening from f16).
pub(crate) fn dot_f16_f32_ggml_slices(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sumf = 0.0f64;
    let mut c = 0usize;
    while c + 64 <= a.len() {
        sumf += f64::from(dot_f32_ggml_n(&a[c..c + 64], &b[c..c + 64]));
        c += 64;
    }
    if c < a.len() {
        sumf += f64::from(dot_f32_ggml_n(&a[c..], &b[c..]));
    }
    sumf as f32
}

/// One attention head for one query token, the way ggml's CPU flash-attention
/// kernel computes it: an online softmax over the cached cells in index order
/// with the sink folded into the denominator.
///
/// `scores` holds the scaled query·key logits and `values` the first `vdim`
/// elements of each cache cell. A logit above the running maximum rescales the
/// value accumulator. The value update is a fused multiply-add, and so is the
/// running sum inside the key loop, while the sink's copy of the sum is a plain
/// multiply-add: that is how the oracle's compiler left the two, and swapping
/// either moves nearly every output by an ulp.
fn flash_attention<'a>(
    scores: &[f32],
    values: impl Iterator<Item = &'a [f32]>,
    vdim: usize,
    sink: f32,
) -> Vec<f32> {
    let mut vkq = vec![0.0f32; vdim];
    let mut m = f32::NEG_INFINITY;
    let mut total = 0.0f32;
    for (&s, value) in scores.iter().zip(values) {
        let mut ms = 1.0f32;
        let mut vs = 1.0f32;
        if s > m {
            let mold = m;
            m = s;
            ms = expf(mold - m);
            flash_rescale(&mut vkq, ms);
        } else {
            vs = expf(s - m);
        }
        flash_accum(&mut vkq, value, vs);
        total = total.mul_add(ms, vs);
    }
    let mut ms = 1.0f32;
    let mut vs = 1.0f32;
    if sink > m {
        ms = expf(m - sink);
        flash_rescale(&mut vkq, ms);
    } else {
        vs = expf(sink - m);
    }
    total = total * ms + vs;
    let inv = 1.0f32 / total;
    vkq.iter().map(|v| v * inv).collect()
}

/// `*v *= ms` over the accumulator. On aarch64 a `vmulq` lane pattern --
/// a plain multiply per element, bit-identical to the scalar spelling.
pub(crate) fn flash_rescale(vkq: &mut [f32], ms: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            use core::arch::aarch64::*;
            let vms = vdupq_n_f32(ms);
            let mut i = 0usize;
            while i + 4 <= vkq.len() {
                let v = vld1q_f32(vkq.as_ptr().add(i));
                vst1q_f32(vkq.as_mut_ptr().add(i), vmulq_f32(v, vms));
                i += 4;
            }
            for v in &mut vkq[i..] {
                *v *= ms;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for v in vkq.iter_mut() {
            *v *= ms;
        }
    }
}

/// `*v = kv.mul_add(vs, *v)` over the accumulator. On aarch64 a `vfmaq` lane
/// pattern -- per element a fused multiply-add, bit-identical to the scalar
/// spelling.
pub(crate) fn flash_accum(vkq: &mut [f32], value: &[f32], vs: f32) {
    debug_assert_eq!(vkq.len(), value.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            use core::arch::aarch64::*;
            let vvs = vdupq_n_f32(vs);
            let mut i = 0usize;
            while i + 4 <= vkq.len() {
                let v = vld1q_f32(vkq.as_ptr().add(i));
                let kv = vld1q_f32(value.as_ptr().add(i));
                vst1q_f32(vkq.as_mut_ptr().add(i), vfmaq_f32(v, kv, vvs));
                i += 4;
            }
            for (v, &kv) in vkq[i..].iter_mut().zip(&value[i..]) {
                *v = kv.mul_add(vs, *v);
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (v, &kv) in vkq.iter_mut().zip(value) {
            *v = kv.mul_add(vs, *v);
        }
    }
}
fn mv(g: &Gguf, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let (t, raw) = tensor(g, name)?;
    Ok(matvec(t, raw, x))
}

/// Reciprocal RMS of `x` as ggml's `rms_norm_f32` computes it: the f32 squares
/// are accumulated in `ggml_float` (double), the mean is narrowed to f32, then
/// `1 / sqrtf(mean + eps)`.
pub(crate) fn rms_scale(x: &[f32], eps: f32) -> f32 {
    let sum: f64 = x.iter().fold(0.0f64, |s, &v| s + f64::from(v * v));
    let mean = (sum / x.len() as f64) as f32;
    1.0f32 / (mean + eps).sqrt()
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let scale = rms_scale(x, eps);
    x.iter().zip(w).map(|(&v, &s)| v * scale * s).collect()
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + expf(-x))
}

fn rope_tail(v: &mut [f32], dim: usize, pos: usize, base: f64) {
    // ggml builds the angle in f32: `theta_scale = powf(freq_base, -2.0f/n_dims)`,
    // then `theta *= theta_scale` once per pair, with `cosf`/`sinf`.
    let theta_scale = powf(base as f32, -2.0f32 / dim as f32);
    let mut theta = pos as f32;
    let n = v.len();
    let start = n - dim;
    for i in 0..dim / 2 {
        let (c, s) = cos_sin_f32(theta);
        let a = v[start + 2 * i];
        let b = v[start + 2 * i + 1];
        // The oracle is compiled with FMA contraction (clang's default), so each
        // rotation is one rounded product plus one fused multiply-add.
        v[start + 2 * i] = (-b).mul_add(s, a * c);
        v[start + 2 * i + 1] = a.mul_add(s, b * c);
        theta *= theta_scale;
    }
}

/// iHC gate affine from llama.cpp `build_hc_pre` (hy-v4-flash.cpp:558-575).
/// The pre half gets `hc_eps` after the sigmoid; the post half is scaled by
/// `hc_magnitude` first and then gets the same additive epsilon.
fn hc_gates(
    mixes: &[f32],
    base: &[f32],
    scale: &[f32],
    hc: usize,
    eps: f32,
    magnitude: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut pre = vec![0.0; hc];
    let mut post = vec![0.0; hc];
    for i in 0..hc {
        pre[i] = sigmoid(mixes[i] * scale[0] + base[i]) + eps;
        post[i] = magnitude * sigmoid(mixes[hc + i] * scale[1] + base[hc + i]) + eps;
    }
    (pre, post)
}

fn hc_pre(g: &Gguf, b: &str, x: &[f32], cfg: &Config) -> Result<(Vec<f32>, Vec<f32>)> {
    let hc = cfg.hc_count;
    let mut flat = Vec::with_capacity(x.len() * hc);
    for s in 0..hc {
        flat.extend_from_slice(&x[s * cfg.hidden..(s + 1) * cfg.hidden]);
    }
    let normed = rms_norm(&flat, &vec![1.0; flat.len()], cfg.eps);
    let mixes = mv(g, &format!("{b}hc_attn_fn.weight"), &normed)?;
    let base = f32_vec(g, &format!("{b}hc_attn_base.weight"))?;
    let scale = f32_vec(g, &format!("{b}hc_attn_scale.weight"))?;
    Ok(hc_gates(
        &mixes,
        &base,
        &scale,
        hc,
        cfg.hc_eps,
        cfg.hc_magnitude,
    ))
}

fn hc_ffn(g: &Gguf, b: &str, streams: &[f32], cfg: &Config) -> Result<(Vec<f32>, Vec<f32>)> {
    let hc = cfg.hc_count;
    let mut flat = Vec::with_capacity(cfg.hidden * hc);
    for s in 0..hc {
        flat.extend_from_slice(&streams[s * cfg.hidden..(s + 1) * cfg.hidden]);
    }
    let normed = rms_norm(&flat, &vec![1.0; flat.len()], cfg.eps);
    let mixes = mv(g, &format!("{b}hc_ffn_fn.weight"), &normed)?;
    let base = f32_vec(g, &format!("{b}hc_ffn_base.weight"))?;
    let scale = f32_vec(g, &format!("{b}hc_ffn_scale.weight"))?;
    Ok(hc_gates(
        &mixes,
        &base,
        &scale,
        hc,
        cfg.hc_eps,
        cfg.hc_magnitude,
    ))
}

/// `dense_ffn` for a whole prefill chunk: the three dense matmuls run batched
/// (rows x tokens, same per-row dots), swiglu stays per token.
fn dense_ffn_many(g: &Gguf, b: &str, xs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
    let (ut, uraw) = tensor(g, &format!("{b}ffn_up.weight"))?;
    let ups = Model::matvec_batched(ut, uraw, xs);
    let (gt, graw) = tensor(g, &format!("{b}ffn_gate.weight"))?;
    let gates = Model::matvec_batched(gt, graw, xs);
    let acts: Vec<Vec<f32>> = gates
        .into_iter()
        .zip(ups)
        .map(|(gate, up)| swiglu_split(&gate, &up))
        .collect();
    let refs: Vec<&[f32]> = acts.iter().map(|v| v.as_slice()).collect();
    let (dt, draw) = tensor(g, &format!("{b}ffn_down.weight"))?;
    Ok(Model::matvec_batched(dt, draw, &refs))
}

fn dense_ffn(g: &Gguf, b: &str, x: &[f32]) -> Result<Vec<f32>> {
    let (up, gate) = if mv_many_enabled() {
        let (ut, uraw) = tensor(g, &format!("{b}ffn_up.weight"))?;
        let (gt, graw) = tensor(g, &format!("{b}ffn_gate.weight"))?;
        let mut outs = matvec_many(&[(ut, uraw), (gt, graw)], &[x, x]).into_iter();
        (outs.next().unwrap(), outs.next().unwrap())
    } else {
        (
            mv(g, &format!("{b}ffn_up.weight"), x)?,
            mv(g, &format!("{b}ffn_gate.weight"), x)?,
        )
    };
    let act = swiglu_split(&gate, &up);
    mv(g, &format!("{b}ffn_down.weight"), &act)
}

/// The one layer whose MoE intermediates are dumped (`HY4_MOE_DUMP_LAYER`, default 1).
fn moe_dump_layer() -> usize {
    static LAYER: OnceLock<usize> = OnceLock::new();
    *LAYER.get_or_init(|| {
        std::env::var("HY4_MOE_DUMP_LAYER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    })
}

/// Expert selection as llama.cpp's `build_moe_ffn` does it: the `n_used` experts
/// with the largest `sigmoid(logit) + bias`, in that order, each weighted by its
/// un-biased `sigmoid(logit)`.
fn select_experts(logits: &[f32], bias: &[f32], n_used: usize) -> (Vec<usize>, Vec<f32>) {
    let mut sel: Vec<(f32, usize)> = logits
        .iter()
        .zip(bias)
        .enumerate()
        .map(|(e, (&l, &b))| (sigmoid(l) + b, e))
        .collect();
    sel.sort_by(|a, b| b.0.total_cmp(&a.0));
    sel.truncate(n_used);
    let weights = sel.iter().map(|&(_, e)| sigmoid(logits[e])).collect();
    (sel.into_iter().map(|(_, e)| e).collect(), weights)
}

/// Normalize expert weights the way ggml does: the sum is accumulated in double
/// and narrowed once (`ggml_sum_rows`), floored at `min_sum` (`ggml_clamp`),
/// and each weight is divided by it before being scaled. A plain f32 running
/// sum lands an ulp away and shifts every weight.
fn normalize_expert_weights(raw: &[f32], min_sum: f32, scale: f32) -> Vec<f32> {
    let sum = raw.iter().fold(0.0f64, |acc, &v| acc + f64::from(v)) as f32;
    let sum = sum.max(min_sum);
    raw.iter().map(|&w| w / sum * scale).collect()
}
fn moe_ffn(g: &Gguf, b: &str, x: &[f32], cfg: &Config, il: usize) -> Result<Vec<f32>> {
    let logits = mv(g, &format!("{b}ffn_gate_inp.weight"), x)?;
    let routed = mv(g, &format!("{b}ffn_routed_down.weight"), x)?;
    moe_ffn_from(g, b, x, &logits, &routed, cfg, il)
}

/// As `moe_ffn`, with the router logits and routed-down projection supplied:
/// a prefill chunk computes both as batched matvecs (same per-row dots,
/// weight rows streamed once for the chunk).
fn moe_ffn_from(
    g: &Gguf,
    b: &str,
    x: &[f32],
    logits: &[f32],
    routed: &[f32],
    cfg: &Config,
    il: usize,
) -> Result<Vec<f32>> {
    let bias = f32_vec(g, &format!("{b}exp_probs_b.bias"))?;
    let (ids, raw) = select_experts(&logits, &bias, cfg.n_expert_used);
    let weights = normalize_expert_weights(&raw, 6.103515625e-5, cfg.expert_weights_scale);
    let dbg = dump_dir().is_some() && il == moe_dump_layer();
    if dbg {
        dump("moe_logits", &logits);
        dump("moe_raw_weights", &raw);
        dump("moe_weights", &weights);
        dump(
            "moe_ids",
            &ids.iter().map(|&e| e as f32).collect::<Vec<_>>(),
        );
    }
    if dbg {
        dump("moe_routed", routed);
    }
    // One dispatch for up+gate across all selected experts (two before batching), then
    // a sequential activation/accumulation pass. Down stays its own dispatch.
    let (ut, uraw) = tensor(g, &format!("{b}ffn_up_exps.weight"))?;
    let (gt, graw) = tensor(g, &format!("{b}ffn_gate_exps.weight"))?;
    let (ups, gates) = if mv_many_enabled() {
        experts_matvec_pair(ut, uraw, gt, graw, &ids, &routed)
    } else {
        let xs = vec![routed.to_vec(); ids.len()];
        (
            experts_matvec(ut, uraw, &ids, &xs),
            experts_matvec(gt, graw, &ids, &xs),
        )
    };
    // ggml_swiglu_clamp: a scalar loop with libm `expf`, the gate capped and the
    // up value clamped at the limit (10 in this checkpoint).
    let acts: Vec<Vec<f32>> = gates
        .iter()
        .zip(&ups)
        .map(|(gate, up)| {
            gate.iter()
                .zip(up)
                .map(|(&g, &u)| {
                    let g = g.min(10.0);
                    let u = u.clamp(-10.0, 10.0);
                    g / (1.0 + expf(-g)) * u
                })
                .collect()
        })
        .collect();
    let (dt, draw) = tensor(g, &format!("{b}ffn_down_exps.weight"))?;
    let downs = experts_matvec(dt, draw, &ids, &acts);
    if dbg {
        for (idx, &e) in ids.iter().enumerate() {
            dump(&format!("moe_up_e{e}"), &ups[idx]);
            dump(&format!("moe_gate_e{e}"), &gates[idx]);
            dump(&format!("moe_situ_e{e}"), &acts[idx]);
            dump(&format!("moe_down_e{e}"), &downs[idx]);
        }
    }
    // routed_up is linear: apply once to the weighted sum of expert outputs.
    let mut summed = vec![0.0f32; downs[0].len()];
    for (idx, d) in downs.iter().enumerate() {
        for (s, &v) in summed.iter_mut().zip(d) {
            *s += weights[idx] * v;
        }
    }
    if dbg {
        dump("moe_summed", &summed);
    }
    let mut out = mv(g, &format!("{b}ffn_routed_up.weight"), &summed)?;
    if dbg {
        dump("moe_routed_up", &out);
    }
    // Shared gate/up take the same ffn-normed input: one dispatch for both.
    let (sg, su) = if mv_many_enabled() {
        let (st, sraw) = tensor(g, &format!("{b}ffn_gate_shexp.weight"))?;
        let (sut, suraw) = tensor(g, &format!("{b}ffn_up_shexp.weight"))?;
        let mut outs = matvec_many(&[(st, sraw), (sut, suraw)], &[x, x]).into_iter();
        (outs.next().unwrap(), outs.next().unwrap())
    } else {
        (
            mv(g, &format!("{b}ffn_gate_shexp.weight"), x)?,
            mv(g, &format!("{b}ffn_up_shexp.weight"), x)?,
        )
    };
    let sa = swiglu_split(&sg, &su);
    let shared = mv(g, &format!("{b}ffn_down_shexp.weight"), &sa)?;
    if dbg {
        dump("moe_sh_gate", &sg);
        dump("moe_sh_up", &su);
        dump("moe_sh_act", &sa);
        dump("moe_shared", &shared);
    }
    for (o, &v) in out.iter_mut().zip(&shared) {
        *o += v;
    }
    Ok(out)
}

/// [`moe_ffn_from`] for a whole prefill chunk: expert selection stays per
/// token, then every expert's weight rows are streamed once for all the
/// tokens that selected it. Each `(token, expert, row)` dot is the same
/// kernel on the same operands, and each token's accumulation over its
/// experts keeps its selection order, so the result is bit-identical to
/// calling `moe_ffn_from` per token.
fn moe_ffn_from_many(
    g: &Gguf,
    b: &str,
    xs: &[Vec<f32>],
    logits_all: &[Vec<f32>],
    routed_all: &[Vec<f32>],
    cfg: &Config,
    il: usize,
    poss: &[usize],
) -> Result<Vec<Vec<f32>>> {
    let n = xs.len();
    let n_used = cfg.n_expert_used;
    let bias = f32_vec(g, &format!("{b}exp_probs_b.bias"))?;
    let dbg = dump_dir().is_some() && il == moe_dump_layer();
    let mut ids_all: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut weights_all: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut raw_all: Vec<Vec<f32>> = Vec::with_capacity(n);
    for logits in logits_all {
        let (ids, raw) = select_experts(logits, &bias, n_used);
        weights_all.push(normalize_expert_weights(
            &raw,
            6.103515625e-5,
            cfg.expert_weights_scale,
        ));
        ids_all.push(ids);
        raw_all.push(raw);
    }
    let groups = expert_groups(&ids_all, cfg.n_expert);

    // up/gate: every selected expert's rows streamed once for the chunk.
    let (ut, uraw) = tensor(g, &format!("{b}ffn_up_exps.weight"))?;
    let (gt, graw) = tensor(g, &format!("{b}ffn_gate_exps.weight"))?;
    let (ups, gates) = if mv_many_enabled() {
        experts_matvec_pair_grouped(ut, uraw, gt, graw, &groups, routed_all, n_used)
    } else {
        (
            experts_matvec_grouped(ut, uraw, &groups, routed_all, n_used),
            experts_matvec_grouped(gt, graw, &groups, routed_all, n_used),
        )
    };
    let rows_up = ut.dims[1] as usize;
    // ggml_swiglu_clamp per (token, slot): element-wise, so the tokens can run
    // in parallel without changing a single value.
    let mut acts_all: Vec<Vec<f32>> = vec![vec![0.0f32; n_used * rows_up]; n];
    acts_all
        .par_iter_mut()
        .enumerate()
        .for_each(|(ti, out_ti)| {
            for slot in 0..n_used {
                let gate = &gates[ti][slot * rows_up..(slot + 1) * rows_up];
                let up = &ups[ti][slot * rows_up..(slot + 1) * rows_up];
                let o = &mut out_ti[slot * rows_up..(slot + 1) * rows_up];
                for ((d, &g), &u) in o.iter_mut().zip(gate).zip(up) {
                    let g = g.min(10.0);
                    let u = u.clamp(-10.0, 10.0);
                    *d = g / (1.0 + expf(-g)) * u;
                }
            }
        });
    let (dt, draw) = tensor(g, &format!("{b}ffn_down_exps.weight"))?;
    let downs = experts_matvec_grouped_slot(dt, draw, &groups, &acts_all, n_used);
    let rows_down = dt.dims[1] as usize;

    // The rest of the MoE path streams its weights once per chunk as well:
    // the routed-up projection and the shared expert use the same grouped
    // row dispatch (same per-row kernels, same operands).
    let mut summed_all: Vec<Vec<f32>> = vec![vec![0.0f32; rows_down]; n];
    summed_all
        .par_iter_mut()
        .enumerate()
        .for_each(|(ti, summed)| {
            for (slot, d) in downs[ti].chunks_exact(rows_down).enumerate() {
                let w = weights_all[ti][slot];
                for (s, &v) in summed.iter_mut().zip(d) {
                    *s += w * v;
                }
            }
        });
    let (rt, rraw) = tensor(g, &format!("{b}ffn_routed_up.weight"))?;
    let routed_up_all = matvec_grouped(rt, rraw, &summed_all);
    let (sgt, sgraw) = tensor(g, &format!("{b}ffn_gate_shexp.weight"))?;
    let (sut, suraw) = tensor(g, &format!("{b}ffn_up_shexp.weight"))?;
    let sg_all = matvec_grouped(sgt, sgraw, xs);
    let su_all = matvec_grouped(sut, suraw, xs);
    let sa_all: Vec<Vec<f32>> = (0..n)
        .into_par_iter()
        .map(|ti| swiglu_split(&sg_all[ti], &su_all[ti]))
        .collect();
    let (sdt, sd_raw) = tensor(g, &format!("{b}ffn_down_shexp.weight"))?;
    let shared_all = matvec_grouped(sdt, sd_raw, &sa_all);

    let mut outs = Vec::with_capacity(n);
    for ti in 0..n {
        if dbg {
            DUMP_POS.store(poss[ti], Ordering::Relaxed);
            dump("moe_logits", &logits_all[ti]);
            dump("moe_raw_weights", &raw_all[ti]);
            dump("moe_weights", &weights_all[ti]);
            dump(
                "moe_ids",
                &ids_all[ti].iter().map(|&e| e as f32).collect::<Vec<_>>(),
            );
            dump("moe_routed", &routed_all[ti]);
            for (slot, &e) in ids_all[ti].iter().enumerate() {
                dump(
                    &format!("moe_up_e{e}"),
                    &ups[ti][slot * rows_up..(slot + 1) * rows_up],
                );
                dump(
                    &format!("moe_gate_e{e}"),
                    &gates[ti][slot * rows_up..(slot + 1) * rows_up],
                );
                dump(
                    &format!("moe_situ_e{e}"),
                    &acts_all[ti][slot * rows_up..(slot + 1) * rows_up],
                );
                dump(
                    &format!("moe_down_e{e}"),
                    &downs[ti][slot * rows_down..(slot + 1) * rows_down],
                );
            }
            dump("moe_summed", &summed_all[ti]);
            dump("moe_routed_up", &routed_up_all[ti]);
            dump("moe_sh_gate", &sg_all[ti]);
            dump("moe_sh_up", &su_all[ti]);
            dump("moe_sh_act", &sa_all[ti]);
            dump("moe_shared", &shared_all[ti]);
        }
        let mut out = routed_up_all[ti].clone();
        for (o, &v) in out.iter_mut().zip(&shared_all[ti]) {
            *o += v;
        }
        outs.push(out);
    }
    Ok(outs)
}

/// One prompt token's in-flight work. A batch owns one of these per token; all fields
/// are per-token (the cross-token state lives in [`State`]).
struct TokenWork {
    token: u32,
    pos: usize,
    /// History visible to the Engram n-gram hash (the tokens before this one).
    history: Vec<u32>,
    /// iHC streams: `[hc_count][hidden]`, flattened.
    streams: Vec<f32>,
    /// Attention iHC post gates, applied after the attention scatter.
    post: Vec<f32>,
    /// Attention-normed iHC reduction, shared by q/kv projections and the attn gate.
    cur: Vec<f32>,
    /// Normalized q_a projection.
    qr: Vec<f32>,
    /// q_b projection after RoPE: `[heads][key_len_mla]`.
    qb: Vec<f32>,
    /// q_nope (q_b tail before RoPE) fed to wk_b: `[heads][key_len_mla - rope_dim]`.
    qnope: Vec<f32>,
    /// q_nope @ wk_b: `[heads][kv_lora_rank]`.
    qabsorbed: Vec<f32>,
    /// MLA KV cell appended to the cache before attention.
    krow: Vec<f32>,
    /// Indexer LID row, if this layer uses the real indexer.
    lid_row: Option<Vec<f32>>,
    /// Attention output per head `[heads][value_len]`, fed to wv_b.
    attn: Vec<f32>,
    /// wv_b-decompressed per-head values: `[heads][kv_lora_rank]`.
    decompressed: Vec<f32>,
}

impl<'a> Model<'a> {
    pub fn new(g: &'a Gguf, cfg: Config, shard2: Option<std::path::PathBuf>) -> Result<Self> {
        Ok(Self { g, cfg, shard2 })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Single-token forward. Unchanged semantics: returns this token's logits.
    pub fn forward(&self, st: &mut State, token: u32) -> Result<Vec<f32>> {
        self.forward_one(st, token, true)
    }

    /// Batched prompt prefill. State-equivalent to calling `forward` for each token;
    /// only the LAST token's logits are returned (the caller discards the rest).
    /// See [`prefill_batch_enabled`] for what is actually batched.
    pub fn forward_prompt_batch(&self, st: &mut State, tokens: &[u32]) -> Result<Vec<f32>> {
        self.forward_prompt_batch_with(st, tokens, prefill_batch_size())
    }

    /// [`Self::forward_prompt_batch`] with an explicit tokens-per-chunk size.
    pub fn forward_prompt_batch_with(
        &self,
        st: &mut State,
        tokens: &[u32],
        bsz: usize,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let bsz = bsz.max(1);
        let mut logits = Vec::new();
        for chunk in tokens.chunks(bsz) {
            st.fa_ubatch = chunk.len();
            let engram = self
                .shard2
                .as_ref()
                .map(|p| crate::hy4_engram::Engram::new(self.g, p, &self.cfg))
                .transpose()?;
            let mut works = Vec::with_capacity(chunk.len());
            // Tokens earlier in this chunk are not committed to `st` yet, but the
            // Engram n-gram hash must see them just as the sequential path would.
            let mut seen: Vec<u32> = Vec::with_capacity(chunk.len());
            for (i, &token) in chunk.iter().enumerate() {
                let mut w = self.token_work(st, token, st.pos + i)?;
                w.history.extend_from_slice(&seen);
                works.push(w);
                seen.push(token);
            }
            for il in 0..self.cfg.n_layers - self.cfg.nextn_layers {
                DUMP_LAYER.store(il, Ordering::Relaxed);
                let b = format!("blk.{il}.");
                // Phase 1: Engram per token; iHC gates and the attention
                // projections batched across the chunk (same per-row dots).
                phase_time::time(0, || {
                    self.layer_pre_many(&mut works, il, &b, engram.as_ref())
                })?;
                // Phase 2: one Rayon dispatch for q_nope @ wk_b across every token/head.
                let (kt, kraw) = tensor(self.g, &format!("{b}attn_k_b.weight"))?;
                let qnope: Vec<Vec<f32>> = works.iter().map(|w| w.qnope.clone()).collect();
                let absorbed = phase_time::time(1, || {
                    heads_matvec_many(kt, kraw, self.cfg.head_counts[il], &qnope)
                });
                for (w, a) in works.iter_mut().zip(absorbed) {
                    DUMP_POS.store(w.pos, Ordering::Relaxed);
                    w.qabsorbed = a;
                    if dump_layer(il) {
                        dump("qabsorbed", &w.qabsorbed);
                    }
                }
                // Phase 3: commit this layer's KV cells in token order and run the
                // (cheap, causal) attention score loop. Later batch tokens cannot see
                // earlier tokens' future layers because each layer is a full barrier.
                phase_time::time(2, || -> Result<()> {
                    if crate::fa_exact::enabled() && std::env::var_os("HY4_USE_INDEXER").is_none() {
                        // Exact mode: commit the chunk's cells first, then one
                        // row-grouped attention pass over the whole chunk (the
                        // per-row causal bound keeps each token's view exact).
                        for w in &mut works {
                            DUMP_POS.store(w.pos, Ordering::Relaxed);
                            st.kv[il].push(kv_cell(&w.krow));
                            if let Some(row) = w.lid_row.take() {
                                st.lid[il].push(row);
                            }
                        }
                        self.layer_scores_many(st, &mut works, il, &b)?;
                    } else {
                        for w in &mut works {
                            DUMP_POS.store(w.pos, Ordering::Relaxed);
                            st.kv[il].push(kv_cell(&w.krow));
                            if let Some(row) = w.lid_row.take() {
                                st.lid[il].push(row);
                            }
                            self.layer_scores(st, w, il, &b)?;
                        }
                    }
                    Ok(())
                })?;
                // Phase 4: one Rayon dispatch for the MLA value decompression.
                let (vt, vraw) = tensor(self.g, &format!("{b}attn_v_b.weight"))?;
                let attns: Vec<Vec<f32>> = works.iter().map(|w| w.attn.clone()).collect();
                let decompressed = phase_time::time(3, || {
                    heads_matvec_many(vt, vraw, self.cfg.head_counts[il], &attns)
                });
                for (w, d) in works.iter_mut().zip(decompressed) {
                    DUMP_POS.store(w.pos, Ordering::Relaxed);
                    w.decompressed = d;
                    if dump_layer(il) {
                        dump("attn_values", &w.attn);
                        dump("attn_kqv", &w.decompressed);
                    }
                }
                // Phase 5: attention gate/output per token; iHC FFN gates,
                // router and routed-down batched; experts per token.
                phase_time::time(4, || self.layer_post_many(&mut works, il, &b))?;
                phase_time::tick();
            }
            // Commit cross-token state only once every layer has seen the whole chunk,
            // so the next chunk's Engram history and RoPE positions stay identical.
            for w in &works {
                st.pos += 1;
                st.prev_token = w.token;
                st.tokens.push(w.token);
            }
            logits = phase_time::time(5, || self.head(works.last().unwrap()))?;
        }
        Ok(logits)
    }

    fn forward_one(&self, st: &mut State, token: u32, need_logits: bool) -> Result<Vec<f32>> {
        let mut w = phase_time::time(0, || self.token_work(st, token, st.pos))?;
        let engram = phase_time::time(0, || {
            self.shard2
                .as_ref()
                .map(|p| crate::hy4_engram::Engram::new(self.g, p, &self.cfg))
                .transpose()
        })?;
        for il in 0..self.cfg.n_layers - self.cfg.nextn_layers {
            DUMP_LAYER.store(il, Ordering::Relaxed);
            let b = format!("blk.{il}.");
            phase_time::time(0, || self.layer_pre(&mut w, il, &b, engram.as_ref()))?;
            let (kt, kraw) = tensor(self.g, &format!("{b}attn_k_b.weight"))?;
            w.qabsorbed = phase_time::time(1, || {
                heads_matvec_many(kt, kraw, self.cfg.head_counts[il], &[w.qnope.clone()])
                    .pop()
                    .unwrap()
            });
            if dump_layer(il) {
                dump("qabsorbed", &w.qabsorbed);
            }
            st.kv[il].push(kv_cell(&w.krow));
            if let Some(row) = w.lid_row.take() {
                st.lid[il].push(row);
            }
            phase_time::time(2, || self.layer_scores(st, &mut w, il, &b))?;
            let (vt, vraw) = tensor(self.g, &format!("{b}attn_v_b.weight"))?;
            w.decompressed = phase_time::time(3, || {
                heads_matvec_many(vt, vraw, self.cfg.head_counts[il], &[w.attn.clone()])
                    .pop()
                    .unwrap()
            });
            if dump_layer(il) {
                dump("attn_values", &w.attn);
                dump("attn_kqv", &w.decompressed);
            }
            phase_time::time(4, || self.layer_post(&mut w, il, &b))?;
            if dump_layer(il) {
                dump("l_out", &w.streams);
            }
        }
        if dump_dir().is_some() && std::env::var_os("HY4_DUMP_KV_CELLS").is_some() {
            for (il, cells) in st.kv.iter().enumerate() {
                let flat: Vec<f32> = cells.iter().flatten().copied().collect();
                dump(&format!("kvcell_{il}"), &flat);
            }
        }
        st.pos += 1;
        st.prev_token = token;
        st.tokens.push(token);
        phase_time::tick();
        if need_logits {
            phase_time::time(5, || self.head(&w))
        } else {
            Ok(Vec::new())
        }
    }

    /// Embedding + initial iHC streams for one token. Does not touch `st`.
    /// `pos` is the token's absolute position: in a prefill chunk that is the
    /// chunk base plus the offset (st.pos is only committed at the end), and
    /// token_work tags its dumps with it.
    fn token_work(&self, st: &State, token: u32, pos: usize) -> Result<TokenWork> {
        let g = self.g;
        let cfg = &self.cfg;
        DUMP_POS.store(pos, Ordering::Relaxed);
        let (te, traw) = tensor(g, "token_embd.weight")?;
        if std::env::var_os("HY4_DEBUG_OFFSETS").is_some() {
            eprintln!(
                "token_embd offset={} ty={:?} rb={}",
                te.offset,
                te.ty,
                te.ty
                    .row_bytes(te.dims[0] as usize)
                    .expect("hy4: row_bytes")
            );
        }
        // token embedding is a row lookup, not a projection.
        let cols = te.dims[0] as usize;
        let rb = te.ty.row_bytes(cols).expect("hy4: row_bytes");
        let mut emb = vec![0.0f32; cols];
        dequant(
            te.ty,
            &traw[token as usize * rb..(token as usize + 1) * rb],
            &mut emb,
        )
        .expect("hy4: token embedding row");
        if std::env::var_os("HY4_DEBUG_OFFSETS").is_some() {
            eprintln!("EMB token={token} first={:?}", &emb[..8]);
        }
        let mut streams = Vec::with_capacity(cfg.hidden * cfg.hc_count);
        for _ in 0..cfg.hc_count {
            streams.extend_from_slice(&emb);
        }
        dump("hc_init", &streams);
        Ok(TokenWork {
            token,
            pos,
            history: st.tokens.clone(),
            streams,
            post: Vec::new(),
            cur: Vec::new(),
            qr: Vec::new(),
            qb: Vec::new(),
            qnope: Vec::new(),
            qabsorbed: Vec::new(),
            krow: Vec::new(),
            lid_row: None,
            attn: Vec::new(),
            decompressed: Vec::new(),
        })
    }

    /// Attention-side work up to (but excluding) q_nope @ wk_b. Also builds the new
    /// MLA KV cell and, optionally, the indexer LID row; the caller appends them to the
    /// cache before running attention so causality is preserved.
    /// T matvecs against one weight: per (weight row, token) exactly the dot the
    /// per-token `matvec` computes, with the weight rows streamed once for the
    /// whole chunk instead of once per token. Row chunking keeps Rayon
    /// bookkeeping amortized; outputs are bit-identical to `T` separate calls.
    /// GEMM-class batched Q8_0 matvec: 4x4 i8mm tiles over full token groups
    /// and whole row-quads, tails (token or row remainders) through the
    /// per-row `dot_q8` -- per output the same fused per-block chain, so
    /// bit-identical to `matvec_batched`. `None` when i8mm is unavailable.
    #[cfg(target_arch = "aarch64")]
    fn matvec_batched_gemm(
        raw: &[u8],
        cols: usize,
        rows: usize,
        xs: &[&[f32]],
        qxs: &[QuantX],
    ) -> Option<Vec<Vec<f32>>> {
        if !crate::cpu_moe::neon::i8mm_available() || cols % 32 != 0 {
            return None;
        }
        let rb = 34 * (cols / 32);
        let nt = xs.len();
        let row_quads = rows / 4;
        let tok_quads = nt / 4;
        let mut flat = vec![0.0f32; rows * nt];
        // Row-quad tiles, each covering all full token quads + token tails.
        let quads = row_quads.max(1);
        let chunk = rayon_chunk_size(quads).max(1);
        flat.par_chunks_mut(4 * nt)
            .enumerate()
            .take(row_quads)
            .for_each(|(qi, slice)| {
                let r0 = qi * 4;
                let rows4: [&[u8]; 4] = [
                    &raw[(r0) * rb..(r0 + 1) * rb],
                    &raw[(r0 + 1) * rb..(r0 + 2) * rb],
                    &raw[(r0 + 2) * rb..(r0 + 3) * rb],
                    &raw[(r0 + 3) * rb..(r0 + 4) * rb],
                ];
                for tq in 0..tok_quads {
                    let t0 = tq * 4;
                    let a: [&QuantX; 4] = [&qxs[t0], &qxs[t0 + 1], &qxs[t0 + 2], &qxs[t0 + 3]];
                    let tile = crate::cpu_moe::neon::q8_0_gemm_tile(rows4, a).expect("i8mm tile");
                    for rr in 0..4 {
                        for tt in 0..4 {
                            // tile is [act][weight]: slot (act tt, weight rr).
                            slice[rr * nt + t0 + tt] = tile[tt * 4 + rr];
                        }
                    }
                }
                // Token tails for this row quad.
                for t in (tok_quads * 4)..nt {
                    for rr in 0..4 {
                        let row = &raw[(r0 + rr) * rb..(r0 + rr + 1) * rb];
                        slice[rr * nt + t] =
                            crate::cpu_moe::dot_q8(GgmlType::Q8_0, row, &qxs[t], xs[t]);
                    }
                }
            });
        // Row tails: per-row dot over all tokens.
        for r in (row_quads * 4)..rows {
            let row = &raw[r * rb..(r + 1) * rb];
            for t in 0..nt {
                flat[r * nt + t] = crate::cpu_moe::dot_q8(GgmlType::Q8_0, row, &qxs[t], xs[t]);
            }
        }
        let mut out = vec![vec![0.0f32; rows]; nt];
        for (r, chunk) in flat.chunks(nt).enumerate() {
            for (ti, o) in out.iter_mut().enumerate() {
                o[r] = chunk[ti];
            }
        }
        Some(out)
    }

    fn matvec_batched(t: &TensorInfo, raw: &[u8], xs: &[&[f32]]) -> Vec<Vec<f32>> {
        // The i8mm tile kernel lives in the aarch64 NEON module; other
        // targets keep the per-row dots (values are bit-identical).
        #[cfg(target_arch = "aarch64")]
        if t.ty == GgmlType::Q8_0 && xs.len() >= 4 && q8dot_enabled() && tile_enabled() {
            let qxs: Vec<QuantX> = xs.iter().map(|x| QuantX::from_f32(x)).collect();
            if let Some(mut out) =
                Self::matvec_batched_gemm(raw, xs[0].len(), t.dims[1] as usize, xs, &qxs)
            {
                let rows = t.dims[1] as usize;
                let rb = t.ty.row_bytes(xs[0].len()).expect("hy4: row_bytes");
                // Row tails: per-row dot over all tokens.
                let full = rows - rows % 4;
                for r in full..rows {
                    let row = &raw[r * rb..(r + 1) * rb];
                    for (ti, o) in out.iter_mut().enumerate() {
                        o[r] = dot_q8(t.ty, row, &qxs[ti], xs[ti]);
                    }
                }
                return out;
            }
        }
        ensure_dims(t, xs[0].len());
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        let rb = t.ty.row_bytes(cols).expect("hy4: row_bytes");
        let nt = xs.len();
        let qxs: Vec<Option<QuantX>> = xs
            .iter()
            .map(|x| {
                (t.ty == GgmlType::Q8_0 && q8dot_enabled() && x.len() % 32 == 0)
                    .then(|| QuantX::from_f32(x))
            })
            .collect();
        // Flat [row][token]: a weight row's bytes are read once and reused across
        // the chunk's tokens.
        let mut flat = vec![0.0f32; rows * nt];
        let row_chunk = rayon_chunk_size(rows).max(1);
        flat.par_chunks_mut(row_chunk * nt)
            .enumerate()
            .for_each_init(
                || vec![0.0f32; cols],
                |scratch, (ci, slice)| {
                    for (k, o) in slice.iter_mut().enumerate() {
                        let r = ci * row_chunk + k / nt;
                        let ti = k % nt;
                        let row = &raw[r * rb..(r + 1) * rb];
                        *o = if let Some(qx) = &qxs[ti] {
                            dot_q8(t.ty, row, qx, xs[ti])
                        } else if t.ty == GgmlType::F32 {
                            crate::cpu_moe::dot_scalar(t.ty, row, xs[ti])
                        } else {
                            dequant(t.ty, row, scratch).expect("hy4: row length");
                            scratch.iter().zip(xs[ti]).map(|(a, b)| a * b).sum()
                        };
                    }
                },
            );
        let mut out = vec![vec![0.0f32; rows]; nt];
        for (r, chunk) in flat.chunks(nt).enumerate() {
            for (ti, o) in out.iter_mut().enumerate() {
                o[r] = chunk[ti];
            }
        }
        out
    }

    /// iHC gates for a whole prefill chunk. The `hc_{attn,ffn}_fn` matmul runs
    /// batched (rows x tokens, same per-row dots); the gate arithmetic is per
    /// token.
    fn hc_gates_many(
        g: &Gguf,
        b: &str,
        streams_all: &[&[f32]],
        cfg: &Config,
        ffn: bool,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let hc = cfg.hc_count;
        let (ft, fraw) = tensor(
            g,
            &format!("{b}hc_{}_fn.weight", if ffn { "ffn" } else { "attn" }),
        )?;
        let normed: Vec<Vec<f32>> = streams_all
            .iter()
            .map(|x| {
                let mut flat = Vec::with_capacity(cfg.hidden * hc);
                for s in 0..hc {
                    flat.extend_from_slice(&x[s * cfg.hidden..(s + 1) * cfg.hidden]);
                }
                rms_norm(&flat, &vec![1.0; flat.len()], cfg.eps)
            })
            .collect();
        let refs: Vec<&[f32]> = normed.iter().map(|v| v.as_slice()).collect();
        let mixes_all = Self::matvec_batched(ft, fraw, &refs);
        let base = f32_vec(
            g,
            &format!("{b}hc_{}_base.weight", if ffn { "ffn" } else { "attn" }),
        )?;
        let scale = f32_vec(
            g,
            &format!("{b}hc_{}_scale.weight", if ffn { "ffn" } else { "attn" }),
        )?;
        Ok(mixes_all
            .into_iter()
            .map(|m| hc_gates(&m, &base, &scale, hc, cfg.hc_eps, cfg.hc_magnitude))
            .collect())
    }

    fn layer_pre(
        &self,
        w: &mut TokenWork,
        il: usize,
        b: &str,
        engram: Option<&crate::hy4_engram::Engram>,
    ) -> Result<()> {
        if let Some(en) = engram {
            self.engram_apply(en, w, il)?;
        }
        let (pre, post) = hc_pre(self.g, b, &w.streams, &self.cfg)?;
        self.layer_pre_gated(w, il, b, pre, post)
    }

    /// The Engram/PLE recurrence for one token: an all-elementwise adjustment of
    /// the streams (its only projection is 2-D Q8_0, whose batched and per-row
    /// orders agree), so the prefill chunk applies it per token.
    fn engram_apply(
        &self,
        en: &crate::hy4_engram::Engram,
        w: &mut TokenWork,
        il: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        if en.has_layer(il) {
            let n_prev = cfg.ple_ngram.saturating_sub(1);
            let start = w.history.len().saturating_sub(n_prev);
            let delta = en.delta(il, w.token, &w.history[start..], &w.streams)?;
            if dump_layer(il) {
                dump("engram_delta", &delta);
            }
            for (s, &d) in w.streams.iter_mut().zip(&delta) {
                *s += d;
            }
        }
        Ok(())
    }

    /// From gated streams through the attention projections.
    fn layer_pre_gated(
        &self,
        w: &mut TokenWork,
        il: usize,
        b: &str,
        pre: Vec<f32>,
        post: Vec<f32>,
    ) -> Result<()> {
        let g = self.g;
        let cfg = &self.cfg;
        let mut cur = vec![0.0f32; cfg.hidden];
        for s in 0..cfg.hc_count {
            for (c, &v) in cur
                .iter_mut()
                .zip(&w.streams[s * cfg.hidden..(s + 1) * cfg.hidden])
            {
                *c += v * pre[s];
            }
        }
        if dump_layer(il) {
            dump("hc_attn_pre", &pre);
            dump("hc_attn_post_gate", &post);
        }
        w.post = post;
        w.cur = cur;
        self.layer_attn(g, b, w, il)
    }

    /// `layer_pre` for a whole prefill chunk. The Engram recurrence stays per
    /// token; the iHC gate projection is the one value-changing matmul here, so
    /// it is computed across the chunk (`hc_gates_many`).
    fn layer_pre_many(
        &self,
        works: &mut [TokenWork],
        il: usize,
        b: &str,
        engram: Option<&crate::hy4_engram::Engram>,
    ) -> Result<()> {
        let g = self.g;
        let cfg = &self.cfg;
        // 1. Engram recurrence per token (modifies streams).
        for w in works.iter_mut() {
            DUMP_POS.store(w.pos, Ordering::Relaxed);
            if let Some(en) = engram {
                self.engram_apply(en, w, il)?;
            }
        }
        // 2. iHC gates batched; then per token: the gated reduction and dumps.
        let streams: Vec<&[f32]> = works.iter().map(|w| w.streams.as_slice()).collect();
        let gates = Self::hc_gates_many(g, b, &streams, cfg, false)?;
        for (w, (pre, post)) in works.iter_mut().zip(gates) {
            DUMP_POS.store(w.pos, Ordering::Relaxed);
            let mut cur = vec![0.0f32; cfg.hidden];
            for s in 0..cfg.hc_count {
                for (c, &v) in cur
                    .iter_mut()
                    .zip(&w.streams[s * cfg.hidden..(s + 1) * cfg.hidden])
                {
                    *c += v * pre[s];
                }
            }
            if dump_layer(il) {
                dump("hc_attn_pre", &pre);
                dump("hc_attn_post_gate", &post);
            }
            w.post = post;
            w.cur = cur;
        }
        // 3. Attention norm per token.
        let an = f32_vec(g, &format!("{b}attn_norm.weight"))?;
        let normed: Vec<Vec<f32>> = works
            .iter()
            .map(|w| {
                DUMP_POS.store(w.pos, Ordering::Relaxed);
                let c = rms_norm(&w.cur, &an, cfg.eps);
                if dump_layer(il) {
                    dump("attn_norm", &c);
                }
                c
            })
            .collect();
        // 4. q_a + kv_a batched.
        let (qat, qaraw) = tensor(g, &format!("{b}attn_q_a.weight"))?;
        let (kvt, kvraw) = tensor(g, &format!("{b}attn_kv_a_mqa.weight"))?;
        let refs: Vec<&[f32]> = normed.iter().map(|v| v.as_slice()).collect();
        let qa_all = Self::matvec_batched(qat, qaraw, &refs);
        let kva_all = Self::matvec_batched(kvt, kvraw, &refs);
        // 5. q_a norm per token.
        let mut qrs = Vec::with_capacity(works.len());
        for qa in &qa_all {
            qrs.push(self.layer_attn_mid(g, b, il, qa)?);
        }
        // 6. q_b batched.
        let (qbt, qbraw) = tensor(g, &format!("{b}attn_q_b.weight"))?;
        let qr_refs: Vec<&[f32]> = qrs.iter().map(|v| v.as_slice()).collect();
        let mut qb_all = Self::matvec_batched(qbt, qbraw, &qr_refs);
        // 7. RoPE, KV assembly, indexer per token.
        for (ti, w) in works.iter_mut().enumerate() {
            DUMP_POS.store(w.pos, Ordering::Relaxed);
            self.layer_attn_tail(
                g,
                b,
                w,
                il,
                &normed[ti],
                &qrs[ti],
                std::mem::take(&mut qb_all[ti]),
                &kva_all[ti],
            )?;
        }
        Ok(())
    }

    /// [`Self::layer_scores`] for a whole prefill chunk. Every cell of the
    /// chunk must already be committed; row `ti` sees only the first
    /// `n0 + ti + 1` of them (causal), exactly the oracle's masked range.
    /// Exact mode runs one dispatch over (head, 64-row Q tile) with the K/V
    /// tiles shared by all rows of the tile; the per-row arithmetic is
    /// unchanged.
    fn layer_scores_many(
        &self,
        st: &State,
        works: &mut [TokenWork],
        il: usize,
        b: &str,
    ) -> Result<()> {
        let g = self.g;
        let cfg = &self.cfg;
        let heads = cfg.head_counts[il];
        let vdim = cfg.value_len;
        let sinks = f32_vec(g, &format!("{b}attn_sinks.weight"))?;
        let scale = 1.0 / (cfg.key_len_mla as f32).sqrt();
        let n = works.len();
        let n0 = st.kv[il].len() - n;
        let keys: Vec<&[f32]> = st.kv[il].iter().map(|k| k.as_slice()).collect();
        let values: Vec<&[f32]> = st.kv[il].iter().map(|k| &k[..vdim]).collect();
        let vis: Vec<usize> = (0..n).map(|ti| n0 + ti + 1).collect();
        let kr = cfg.kv_lora_rank;
        let qdim = cfg.key_len_mla;
        let qnope_dim = qdim - cfg.qk_rope_dim;
        let q_row = |w: &TokenWork, h: usize| -> Vec<f32> {
            let mut qv = Vec::with_capacity(kr + cfg.qk_rope_dim);
            qv.extend_from_slice(&w.qabsorbed[h * kr..(h + 1) * kr]);
            qv.extend_from_slice(&w.qb[h * qdim + qnope_dim..h * qdim + qdim]);
            qv
        };
        let mut attn_all = vec![vec![0.0f32; heads * vdim]; n];
        if n < 64 {
            // Below one Q tile the oracle runs the one-chunk kernel per row.
            let mut flat = vec![0.0f32; n * heads * vdim];
            flat.par_chunks_mut(vdim)
                .enumerate()
                .for_each(|(idx, out)| {
                    let ti = idx / heads;
                    let h = idx % heads;
                    let qv = q_row(&works[ti], h);
                    let r = crate::fa_exact::flash_row(
                        &qv,
                        &keys[..vis[ti]],
                        &values[..vis[ti]],
                        None,
                        vdim,
                        sinks[h],
                        scale,
                    );
                    out.copy_from_slice(&r);
                });
            for (ti, a) in attn_all.iter_mut().enumerate() {
                a.copy_from_slice(&flat[ti * heads * vdim..(ti + 1) * heads * vdim]);
            }
        } else {
            // Row-grouped tiled kernel: one task per (head, Q tile of 64 rows).
            let mut kt = crate::fa_exact::KTiles::new(keys[0].len());
            kt.fill(&keys);
            let tasks: Vec<(usize, usize)> = (0..heads)
                .flat_map(|h| (0..n).step_by(64).map(move |r0| (h, r0)))
                .collect();
            let works_ref: &[TokenWork] = works;
            let results: Vec<(usize, usize, Vec<Vec<f32>>)> = tasks
                .par_iter()
                .map(|&(h, r0)| {
                    let r1 = (r0 + 64).min(n);
                    let qrows: Vec<Vec<f32>> =
                        (r0..r1).map(|ti| q_row(&works_ref[ti], h)).collect();
                    let qrefs: Vec<&[f32]> = qrows.iter().map(|q| q.as_slice()).collect();
                    let sinks_row = vec![sinks[h]; r1 - r0];
                    let out = crate::fa_exact::flash_tiled_head_kt(
                        &qrefs,
                        &kt,
                        &keys,
                        &values,
                        &vis[r0..r1],
                        vdim,
                        &sinks_row,
                        scale,
                    );
                    (h, r0, out)
                })
                .collect();
            for (h, r0, rows_out) in results {
                for (i, row) in rows_out.into_iter().enumerate() {
                    attn_all[r0 + i][h * vdim..(h + 1) * vdim].copy_from_slice(&row);
                }
            }
        }
        for (ti, (w, a)) in works.iter_mut().zip(attn_all).enumerate() {
            DUMP_POS.store(w.pos, Ordering::Relaxed);
            if dump_layer(il) {
                let qv = q_row(w, 0);
                let scores: Vec<f32> = keys[..vis[ti]]
                    .iter()
                    .map(|key| dot_f16_f32_ggml_slices(key, &qv) * scale)
                    .collect();
                dump("scores_h0", &scores);
            }
            w.attn = a;
        }
        Ok(())
    }

    /// MLA q/kv projections, RoPE, KV cell assembly and indexer LID row.
    fn layer_attn(&self, g: &Gguf, b: &str, w: &mut TokenWork, il: usize) -> Result<()> {
        let cur_normed = self.layer_attn_norm(g, b, w, il)?;
        let (qa, kva) = self.layer_attn_projs(g, b, il, &cur_normed)?;
        let qr = self.layer_attn_mid(g, b, il, &qa)?;
        let qb = self.layer_attn_qb(g, b, &qr)?;
        self.layer_attn_tail(g, b, w, il, &cur_normed, &qr, qb, &kva)
    }

    /// Attention-norm of `w.cur` (the iHC reduction).
    fn layer_attn_norm(&self, g: &Gguf, b: &str, w: &TokenWork, il: usize) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let an = f32_vec(g, &format!("{b}attn_norm.weight"))?;
        let cur = rms_norm(&w.cur, &an, cfg.eps);
        if dump_layer(il) {
            dump("attn_norm", &cur);
        }
        Ok(cur)
    }

    /// The MLA q/kv compressions sharing the normed reduction.
    fn layer_attn_projs(
        &self,
        g: &Gguf,
        b: &str,
        il: usize,
        cur: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if mv_many_enabled() {
            let (qat, qaraw) = tensor(g, &format!("{b}attn_q_a.weight"))?;
            let (kvt, kvraw) = tensor(g, &format!("{b}attn_kv_a_mqa.weight"))?;
            let mut outs = matvec_many(&[(qat, qaraw), (kvt, kvraw)], &[cur, cur]).into_iter();
            Ok((outs.next().unwrap(), outs.next().unwrap()))
        } else {
            Ok((
                mv(g, &format!("{b}attn_q_a.weight"), cur)?,
                mv(g, &format!("{b}attn_kv_a_mqa.weight"), cur)?,
            ))
        }
    }

    /// q_a norm -> `qr`.
    fn layer_attn_mid(&self, g: &Gguf, b: &str, il: usize, qa: &[f32]) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let qan = f32_vec(g, &format!("{b}attn_q_a_norm.weight"))?;
        let qr = rms_norm(qa, &qan, cfg.eps);
        if dump_layer(il) {
            dump("q_resid", &qr);
        }
        Ok(qr)
    }

    /// The q_b projection.
    fn layer_attn_qb(&self, g: &Gguf, b: &str, qr: &[f32]) -> Result<Vec<f32>> {
        mv(g, &format!("{b}attn_q_b.weight"), qr)
    }

    /// RoPE, KV-cell assembly, q_nope, sinks, indexer and the work-item
    /// assignments. `cur_normed` is stored on `w.cur` (as in the combined form).
    fn layer_attn_tail(
        &self,
        g: &Gguf,
        b: &str,
        w: &mut TokenWork,
        il: usize,
        cur_normed: &[f32],
        qr: &[f32],
        mut qb: Vec<f32>,
        kva: &[f32],
    ) -> Result<()> {
        let cfg = &self.cfg;
        let pos = w.pos;
        let heads = cfg.head_counts[il];
        let qdim = cfg.key_len_mla; // 256 per head
        let rope_base = if cfg.swa_pattern[il] {
            cfg.freq_base_swa
        } else {
            cfg.freq_base
        };
        for h in 0..heads {
            rope_tail(
                &mut qb[h * qdim..(h + 1) * qdim],
                cfg.qk_rope_dim,
                pos,
                rope_base,
            );
        }

        // MLA kv path: compressed [512] + rope tail [64].
        if dump_layer(il) {
            dump("kva_raw", kva);
        }
        let kvn = f32_vec(g, &format!("{b}attn_kv_a_norm.weight"))?;
        let mut kv = vec![0.0f32; cfg.kv_lora_rank];
        kv.copy_from_slice(&kva[..cfg.kv_lora_rank]);
        kv = rms_norm(&kv, &kvn, cfg.eps);
        let mut kpe = vec![0.0f32; cfg.qk_rope_dim];
        kpe.copy_from_slice(&kva[cfg.kv_lora_rank..]);
        rope_tail(&mut kpe, cfg.qk_rope_dim, pos, rope_base);
        if dump_layer(il) {
            dump("k_pe", &kpe);
            dump("kv_cmpr", &kv);
        }
        let mut krow = Vec::with_capacity(cfg.kv_lora_rank + cfg.qk_rope_dim);
        krow.extend_from_slice(&kv);
        krow.extend_from_slice(&kpe);

        // Absorb q_nope with wk_b: [192,512,heads] -> [512,heads]. The actual matvec
        // is deferred to `heads_matvec_many` so a whole prefill batch shares one dispatch.
        let (kt, _) = tensor(g, &format!("{b}attn_k_b.weight"))?;
        let qnope_dim = cfg.key_len_mla - cfg.qk_rope_dim;
        let mut qnope = vec![0.0f32; qnope_dim * heads];
        for h in 0..heads {
            qnope[h * qnope_dim..(h + 1) * qnope_dim]
                .copy_from_slice(&qb[h * qdim..h * qdim + qnope_dim]);
        }
        if std::env::var_os("HY4_DEBUG_OFFSETS").is_some() && il == 0 {
            eprintln!(
                "q_b offset={} wk_b offset={} wv_b offset={}",
                tensor(g, &format!("{b}attn_q_b.weight"))
                    .map(|x| x.0.offset)
                    .unwrap_or(0),
                kt.offset,
                tensor(g, &format!("{b}attn_v_b.weight"))
                    .map(|x| x.0.offset)
                    .unwrap_or(0)
            );
        }

        let sinks = f32_vec(g, &format!("{b}attn_sinks.weight"))?;
        if dump_layer(il) {
            dump("sinks", &sinks);
            // The oracle's `q_pe` holds only the rotated tails, 64 per head.
            let tails: Vec<f32> = (0..heads)
                .flat_map(|h| &qb[h * qdim + qnope_dim..(h + 1) * qdim])
                .copied()
                .collect();
            dump("q_pe", &tails);
        }
        // Optional real pooled indexer; short prompts can use the all-causal stub.
        let lid_row = if std::env::var_os("HY4_USE_INDEXER").is_some()
            && cfg.indexer_types.get(il).copied().unwrap_or(false)
        {
            let idx = crate::hy4_indexer::Indexer::new(g, b, cfg)?;
            Some(idx.lid_row(cur_normed)?)
        } else {
            None
        };
        w.cur = cur_normed.to_vec();
        w.qr = qr.to_vec();
        w.qb = qb;
        w.qnope = qnope;
        w.krow = krow;
        w.lid_row = lid_row;
        Ok(())
    }

    /// Causal attention scores over the cache plus this token's sink. The new KV cell
    /// must already be in `st.kv[il]`; indexer selection, when enabled, uses the LID
    /// rows committed so far (no future tokens).
    fn layer_scores(&self, st: &State, w: &mut TokenWork, il: usize, b: &str) -> Result<()> {
        let g = self.g;
        let cfg = &self.cfg;
        let heads = cfg.head_counts[il];
        let selected_keys: Option<Vec<Vec<f32>>> = if std::env::var_os("HY4_USE_INDEXER").is_some()
            && cfg.indexer_types.get(il).copied().unwrap_or(false)
        {
            let idx = crate::hy4_indexer::Indexer::new(g, b, cfg)?;
            let sel = idx.select(&w.cur, &w.qr, w.pos, &st.lid[il], self.rope_base(il))?;
            let n_cells = st.kv[il].len();
            let mut seen = std::collections::HashSet::new();
            Some(
                sel.into_iter()
                    .filter(|&i| i < n_cells && seen.insert(i))
                    .map(|i| st.kv[il][i].clone())
                    .collect(),
            )
        } else {
            None
        };
        let keys: &[Vec<f32>] = selected_keys.as_deref().unwrap_or(&st.kv[il]);
        let sinks = f32_vec(g, &format!("{b}attn_sinks.weight"))?;
        let scale = 1.0 / (cfg.key_len_mla as f32).sqrt();
        // Heads are independent: score dot, flash accumulation and sink per
        // head, in parallel. The per-head math is unchanged.
        let qabs = &w.qabsorbed;
        let qb = &w.qb;
        let vdim = cfg.value_len;
        // HY4_FA_EXACT: the row views the exact kernel needs, built once.
        let exact_refs: Option<(Vec<&[f32]>, Vec<&[f32]>)> =
            crate::fa_exact::enabled().then(|| {
                (
                    keys.iter().map(|k| k.as_slice()).collect(),
                    keys.iter().map(|k| &k[..vdim]).collect(),
                )
            });
        let per_head = |h: usize| -> Vec<f32> {
            let kr = cfg.kv_lora_rank;
            let qdim = cfg.key_len_mla;
            let qnope_dim = qdim - cfg.qk_rope_dim;
            // kq = mul_mat(k_f16, q_f32) over one 576-wide row: the cell is
            // [kv_cmpr | rope], the query [q_nope @ w_k_b | q_pe].
            let mut qv = Vec::with_capacity(qdim);
            qv.extend_from_slice(&qabs[h * kr..(h + 1) * kr]);
            qv.extend_from_slice(&qb[h * qdim + qnope_dim..h * qdim + qdim]);
            if let Some((key_refs, value_refs)) = &exact_refs {
                // The oracle kernel's own row: dot, scale, mask, online
                // softmax, V accumulation, sink and normalisation.
                if dump_layer(il) && h == 0 {
                    let scores: Vec<f32> = key_refs
                        .iter()
                        .map(|key| dot_f16_f32_ggml_slices(key, &qv) * scale)
                        .collect();
                    dump("scores_h0", &scores);
                }
                return if st.fa_ubatch >= 64 {
                    crate::fa_exact::flash_tiled_row(
                        &qv, key_refs, value_refs, None, vdim, sinks[h], scale,
                    )
                } else {
                    crate::fa_exact::flash_row(
                        &qv, key_refs, value_refs, None, vdim, sinks[h], scale,
                    )
                };
            }
            let scores: Vec<f32> = keys
                .iter()
                .map(|key| dot_f16_f32_ggml_slices(key, &qv) * scale)
                .collect();
            if dump_layer(il) && h == 0 {
                dump("scores_h0", &scores);
            }
            flash_attention(&scores, keys.iter().map(|k| &k[..vdim]), vdim, sinks[h])
        };
        let per_head = &per_head;
        let attn: Vec<f32> = (0..heads)
            .into_par_iter()
            .flat_map_iter(per_head)
            .collect::<Vec<f32>>();
        w.attn = attn;
        Ok(())
    }

    fn rope_base(&self, il: usize) -> f64 {
        if self.cfg.swa_pattern[il] {
            self.cfg.freq_base_swa
        } else {
            self.cfg.freq_base
        }
    }

    /// `layer_post` for a whole prefill chunk: the attention gate/output, the
    /// iHC FFN gates, the router and the routed-down projection run batched
    /// (rows x tokens, same per-row dots -- bit-identical outputs); gating,
    /// scatters, expert selection and the expert path stay per token.
    fn layer_post_many(&self, works: &mut [TokenWork], il: usize, b: &str) -> Result<()> {
        let g = self.g;
        let cfg = &self.cfg;
        // 1. Attention gate batched over the normed reduction.
        let (gt_t, gt_raw) = tensor(g, &format!("{b}attn_gate.weight"))?;
        let cur_refs: Vec<&[f32]> = works.iter().map(|w| w.cur.as_slice()).collect();
        let gate_all = Self::matvec_batched(gt_t, gt_raw, &cur_refs);
        // 2. Gating per token.
        let mut gated_all = Vec::with_capacity(works.len());
        for (w, gate) in works.iter_mut().zip(gate_all) {
            DUMP_POS.store(w.pos, Ordering::Relaxed);
            let mut gated = w.decompressed.clone();
            for (a, &gval) in gated.iter_mut().zip(&gate) {
                *a *= sigmoid(gval);
            }
            if dump_layer(il) {
                dump("attn_gated", &gated);
            }
            gated_all.push(gated);
        }
        // 3. Attention output batched.
        let (ao_t, ao_raw) = tensor(g, &format!("{b}attn_output.weight"))?;
        let gated_refs: Vec<&[f32]> = gated_all.iter().map(|v| v.as_slice()).collect();
        let ao_all = Self::matvec_batched(ao_t, ao_raw, &gated_refs);
        // 4. Norm + scatter per token.
        let pan = f32_vec(g, &format!("{b}post_attention_norm.weight"))?;
        for (w, ao) in works.iter_mut().zip(ao_all) {
            DUMP_POS.store(w.pos, Ordering::Relaxed);
            if dump_layer(il) {
                dump("attn_out_raw", &ao);
            }
            let ao = rms_norm(&ao, &pan, cfg.eps);
            if dump_layer(il) {
                dump("attn_out", &ao);
            }
            let post = w.post.clone();
            for s in 0..cfg.hc_count {
                for i in 0..cfg.hidden {
                    w.streams[s * cfg.hidden + i] += post[s] * ao[i];
                }
            }
        }
        // 5. iHC FFN gates batched.
        let streams: Vec<&[f32]> = works.iter().map(|w| w.streams.as_slice()).collect();
        let ffn_gates = Self::hc_gates_many(g, b, &streams, cfg, true)?;
        // 6. FFN input per token.
        let fnorm = f32_vec(g, &format!("{b}ffn_norm.weight"))?;
        let mut ffn_normed = Vec::with_capacity(works.len());
        let mut ffn_post = Vec::with_capacity(works.len());
        for (w, (pre_ffn, post_ffn)) in works.iter_mut().zip(ffn_gates) {
            DUMP_POS.store(w.pos, Ordering::Relaxed);
            // The oracle's cb_eval dump_cb writes every tensor whose name
            // matches, so duplicate `hc_pre-0` / `hc_post_gate-0` names leave
            // the FFN values in the file; keep the same names here.
            if dump_layer(il) {
                dump("hc_pre", &pre_ffn);
                dump("hc_post_gate", &post_ffn);
            }
            let mut ffn_in = vec![0.0f32; cfg.hidden];
            for s in 0..cfg.hc_count {
                for i in 0..cfg.hidden {
                    ffn_in[i] += w.streams[s * cfg.hidden + i] * pre_ffn[s];
                }
            }
            let ffn_in = rms_norm(&ffn_in, &fnorm, cfg.eps);
            if dump_layer(il) {
                dump("ffn_norm", &ffn_in);
            }
            ffn_normed.push(ffn_in);
            ffn_post.push(post_ffn);
        }
        // 7. Dense (layer 0) batched, or router + routed-down batched for MoE
        //    layers; experts stay per token, then norm + scatter per token.
        let pfn = f32_vec(g, &format!("{b}post_ffw_norm.weight"))?;
        let ffn_refs: Vec<&[f32]> = ffn_normed.iter().map(|v| v.as_slice()).collect();
        if il < cfg.leading_dense {
            let outs = dense_ffn_many(g, b, &ffn_refs)?;
            for ((ti, w), ffn_out_raw) in works.iter_mut().enumerate().zip(outs) {
                DUMP_POS.store(w.pos, Ordering::Relaxed);
                let post_ffn = &ffn_post[ti];
                let ffn_out = rms_norm(&ffn_out_raw, &pfn, cfg.eps);
                if dump_layer(il) {
                    dump("ffn_out", &ffn_out);
                }
                for s in 0..cfg.hc_count {
                    for i in 0..cfg.hidden {
                        w.streams[s * cfg.hidden + i] += post_ffn[s] * ffn_out[i];
                    }
                }
            }
        } else {
            let (ro_t, ro_raw) = tensor(g, &format!("{b}ffn_gate_inp.weight"))?;
            let logits_all = Self::matvec_batched(ro_t, ro_raw, &ffn_refs);
            let (rd_t, rd_raw) = tensor(g, &format!("{b}ffn_routed_down.weight"))?;
            let routed_all = Self::matvec_batched(rd_t, rd_raw, &ffn_refs);
            let poss: Vec<usize> = works.iter().map(|w| w.pos).collect();
            let outs =
                moe_ffn_from_many(g, b, &ffn_normed, &logits_all, &routed_all, cfg, il, &poss)?;
            for ((ti, w), ffn_out) in works.iter_mut().enumerate().zip(outs) {
                DUMP_POS.store(w.pos, Ordering::Relaxed);
                let ffn_out = rms_norm(&ffn_out, &pfn, cfg.eps);
                if dump_layer(il) {
                    dump("ffn_out", &ffn_out);
                }
                let post_ffn = &ffn_post[ti];
                for s in 0..cfg.hc_count {
                    for i in 0..cfg.hidden {
                        w.streams[s * cfg.hidden + i] += post_ffn[s] * ffn_out[i];
                    }
                }
            }
        }
        Ok(())
    }

    /// Post-attention scatter + FFN/MoE. `w.decompressed` must be ready.
    fn layer_post(&self, w: &mut TokenWork, il: usize, b: &str) -> Result<()> {
        let g = self.g;
        let cfg = &self.cfg;
        let gate = mv(g, &format!("{b}attn_gate.weight"), &w.cur)?;
        let mut gated = w.decompressed.clone();
        for (a, &gval) in gated.iter_mut().zip(&gate) {
            *a *= sigmoid(gval);
        }
        if dump_layer(il) {
            dump("attn_gated", &gated);
        }
        let mut ao = mv(g, &format!("{b}attn_output.weight"), &gated)?;
        if dump_layer(il) {
            dump("attn_out_raw", &ao);
        }
        let pan = f32_vec(g, &format!("{b}post_attention_norm.weight"))?;
        ao = rms_norm(&ao, &pan, cfg.eps);
        if dump_layer(il) {
            dump("attn_out", &ao);
        }

        // Scatter back into four streams with attention post gates.
        // `post` was computed in layer_pre and stored in the work item.
        let post = w.post.clone();
        for s in 0..cfg.hc_count {
            for i in 0..cfg.hidden {
                w.streams[s * cfg.hidden + i] += post[s] * ao[i];
            }
        }

        // FFN pre: recompute both gate sets from the scattered streams, reduce with `pre`.
        let (pre_ffn, post_ffn) = hc_ffn(g, b, &w.streams, cfg)?;
        // The oracle's cb_eval dump_cb writes every tensor whose name
        // matches, so duplicate `hc_pre-0` / `hc_post_gate-0` names
        // (attention and FFN in the same layer) leave the FFN values
        // in the file. Use the same names here for an apples-to-apples
        // comparison; the attention gates stay under their own names.
        if dump_layer(il) {
            dump("hc_pre", &pre_ffn);
            dump("hc_post_gate", &post_ffn);
        }
        let mut ffn_in = vec![0.0f32; cfg.hidden];
        for s in 0..cfg.hc_count {
            for i in 0..cfg.hidden {
                ffn_in[i] += w.streams[s * cfg.hidden + i] * pre_ffn[s];
            }
        }
        let fnorm = f32_vec(g, &format!("{b}ffn_norm.weight"))?;
        let ffn_in = rms_norm(&ffn_in, &fnorm, cfg.eps);
        if dump_layer(il) {
            dump("ffn_norm", &ffn_in);
        }

        let ffn_out = if il < cfg.leading_dense {
            // Dense FFN at layer 0; other PLE layers use MoE too in llama.cpp.
            dense_ffn(g, b, &ffn_in)?
        } else {
            moe_ffn(g, b, &ffn_in, cfg, il)?
        };
        let pfn = f32_vec(g, &format!("{b}post_ffw_norm.weight"))?;
        let ffn_out = rms_norm(&ffn_out, &pfn, cfg.eps);
        if dump_layer(il) {
            dump("ffn_out", &ffn_out);
        }
        for s in 0..cfg.hc_count {
            for i in 0..cfg.hidden {
                w.streams[s * cfg.hidden + i] += post_ffn[s] * ffn_out[i];
            }
        }
        Ok(())
    }

    /// Head: hc reduce -> output norm -> lm_head.
    fn head(&self, w: &TokenWork) -> Result<Vec<f32>> {
        let g = self.g;
        let cfg = &self.cfg;
        dump("l_out", &w.streams);
        let mut flat = Vec::with_capacity(cfg.hidden * cfg.hc_count);
        for s in 0..cfg.hc_count {
            flat.extend_from_slice(&w.streams[s * cfg.hidden..(s + 1) * cfg.hidden]);
        }
        let mixes = mv(
            g,
            "output_hc_fn.weight",
            &rms_norm(&flat, &vec![1.0; flat.len()], cfg.eps),
        )?;
        let hbase = f32_vec(g, "output_hc_base.weight")?;
        let hscale = f32_vec(g, "output_hc_scale.weight")?[0];
        let mut hidden = vec![0.0f32; cfg.hidden];
        for s in 0..cfg.hc_count {
            let wt = sigmoid(mixes[s] * hscale + hbase[s]) + 1e-6;
            for i in 0..cfg.hidden {
                hidden[i] += wt * w.streams[s * cfg.hidden + i];
            }
        }
        dump("hc_head", &hidden);
        let on = f32_vec(g, "output_norm.weight")?;
        hidden = rms_norm(&hidden, &on, cfg.eps);
        dump("result_norm", &hidden);
        let logits = matvec(
            tensor(g, "output.weight")?.0,
            g.bytes(g.tensor("output.weight")?),
            &hidden,
        );
        dump("logits", &logits);
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(name: &str, ty: GgmlType, dims: Vec<u64>) -> TensorInfo {
        TensorInfo {
            name: name.into(),
            dims,
            ty,
            offset: 0,
            nbytes: 0,
        }
    }

    fn assert_bits(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert_eq!(g.to_bits(), w.to_bits());
        }
    }

    /// Grouped expert dispatch is a pure reordering of weight reads: every
    /// (token, expert, row) dot is the same kernel on the same operands and a
    /// token's slot order is preserved, so the per-token sequence is the
    /// reference. Covers the K-quant path (Q4_K) and the dequant path (F32).
    #[test]
    fn grouped_expert_dispatch_is_bit_identical_to_per_token() {
        let (cols, rows, n_experts, n_tok, n_used) = (256usize, 6usize, 5usize, 7usize, 4usize);
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let xs: Vec<Vec<f32>> = (0..n_tok)
            .map(|ti| {
                (0..cols)
                    .map(|j| ((j * 11 + ti * 5) % 97) as f32 / 97.0 - 0.5)
                    .collect()
            })
            .collect();
        let ids_all: Vec<Vec<usize>> = (0..n_tok)
            .map(|ti| {
                (0..n_used)
                    .map(|slot| (ti + slot * 2) % n_experts)
                    .collect()
            })
            .collect();
        let groups = expert_groups(&ids_all, n_experts);

        // K-quant path: Q4_K rows, 144 bytes per 256 values.
        let q4_raw: Vec<u8> = (0..n_experts * rows * 144).map(|_| next() as u8).collect();
        let tq4 = info(
            "exps_q4k",
            GgmlType::Q4K,
            vec![cols as u64, rows as u64, n_experts as u64],
        );
        let grouped = experts_matvec_grouped(&tq4, &q4_raw, &groups, &xs, n_used);
        for ti in 0..n_tok {
            let want = experts_matvec(&tq4, &q4_raw, &ids_all[ti], &vec![xs[ti].clone(); n_used]);
            for (slot, w) in want.iter().enumerate() {
                assert_bits(&grouped[ti][slot * rows..(slot + 1) * rows], w);
            }
        }

        // Dequant path: F32 rows, plus the grouped up/gate pair.
        let f32_raw: Vec<u8> = (0..n_experts * rows * cols)
            .flat_map(|i| ((i as f32) * 0.001 - 2.0).to_le_bytes())
            .collect();
        let tf = info(
            "exps_f32",
            GgmlType::F32,
            vec![cols as u64, rows as u64, n_experts as u64],
        );
        let (ups, gates) =
            experts_matvec_pair_grouped(&tf, &f32_raw, &tf, &f32_raw, &groups, &xs, n_used);
        for ti in 0..n_tok {
            let (wu, wg) = experts_matvec_pair(&tf, &f32_raw, &tf, &f32_raw, &ids_all[ti], &xs[ti]);
            for slot in 0..n_used {
                assert_bits(&ups[ti][slot * rows..(slot + 1) * rows], &wu[slot]);
                assert_bits(&gates[ti][slot * rows..(slot + 1) * rows], &wg[slot]);
            }
        }

        // Tail path (routed-up / shared expert): grouped plain matvec.
        let tf32_tail = info("tail_f32", GgmlType::F32, vec![cols as u64, rows as u64]);
        let tail_f32: Vec<u8> = (0..rows * cols)
            .flat_map(|i| ((i as f32) * 0.002 - 1.0).to_le_bytes())
            .collect();
        for (t, raw) in [(&tf32_tail, &tail_f32), (&tq4, &q4_raw)] {
            let tail = matvec_grouped(t, raw, &xs);
            for ti in 0..n_tok {
                assert_bits(&tail[ti], &matvec(t, raw, &xs[ti]));
            }
        }
        let tq8 = info("tail_q8", GgmlType::Q8_0, vec![cols as u64, rows as u64]);
        let mut q8_raw = Vec::new();
        for r in 0..rows {
            for blk in 0..cols / 32 {
                q8_raw.extend_from_slice(&half::f16::from_f32(0.25 + 0.5 * r as f32).to_le_bytes());
                for j in 0..32 {
                    q8_raw.push((j as i8).wrapping_sub(16).wrapping_add((r + blk) as i8) as u8);
                }
            }
        }
        let tail = matvec_grouped(&tq8, &q8_raw, &xs);
        for ti in 0..n_tok {
            assert_bits(&tail[ti], &matvec(&tq8, &q8_raw, &xs[ti]));
        }
    }

    /// The batched GEMM path must be bit-identical to the per-row fallback at
    /// an expert-shaped size (rows not covered by the unit tile test: full
    /// quads + token tails through dot_q8).
    #[test]
    fn matvec_batched_gemm_matches_per_row_fallback() {
        let cols = 3072usize;
        let rows = 576usize;
        let nt = 5usize;
        let mut s = 0x1234_5678u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let raw: Vec<u8> = (0..rows * cols * 34 / 32).map(|_| next() as u8).collect();
        let xs: Vec<Vec<f32>> = (0..nt)
            .map(|t| {
                (0..cols)
                    .map(|j| (((j * 7 + t * 13) % 251) as f32 / 251.0 - 0.5))
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = xs.iter().map(|x| x.as_slice()).collect();
        let mk = || TensorInfo {
            name: "kv_a".into(),
            offset: 0,
            ty: GgmlType::Q8_0,
            dims: vec![cols as u64, rows as u64],
            nbytes: raw.len(),
        };
        let with = Model::matvec_batched(&mk(), &raw, &refs);
        // SAFETY: only this test touches HY4_NO_PREFILL_TILE.
        unsafe { std::env::set_var("HY4_NO_PREFILL_TILE", "1") };
        let without = Model::matvec_batched(&mk(), &raw, &refs);
        // SAFETY: see above.
        unsafe { std::env::remove_var("HY4_NO_PREFILL_TILE") };
        let mut bad = 0usize;
        for t in 0..nt {
            for r in 0..rows {
                if with[t][r].to_bits() != without[t][r].to_bits() {
                    bad += 1;
                }
            }
        }
        assert_eq!(bad, 0, "gemm tiles diverge from per-row dots");
    }

    #[test]
    fn matvec_many_is_bit_identical_to_separate_dispatches() {
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 8.0) * 0.125).collect();
        let f32_raw: Vec<u8> = (0..32 * 3)
            .flat_map(|i| ((i as f32) * 0.01).to_le_bytes())
            .collect();
        let mut q8_raw = Vec::new();
        for r in 0..2 {
            q8_raw.extend_from_slice(&half::f16::from_f32(0.125).to_le_bytes());
            for j in 0..32 {
                q8_raw.push((j as i8).wrapping_sub(16).wrapping_add(r as i8) as u8);
            }
        }
        let t1 = info("f32", GgmlType::F32, vec![32, 3]);
        let t2 = info("q8_0", GgmlType::Q8_0, vec![32, 2]);
        let got = matvec_many(&[(&t1, &f32_raw), (&t2, &q8_raw)], &[&x, &x]);
        assert_bits(&got[0], &matvec(&t1, &f32_raw, &x));
        assert_bits(&got[1], &matvec(&t2, &q8_raw, &x));
    }

    #[test]
    fn experts_matvec_pair_is_bit_identical_to_separate_dispatches() {
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.0625).collect();
        let up_raw: Vec<u8> = (0..4 * 3 * 32)
            .flat_map(|i| ((i as f32) * 0.002).to_le_bytes())
            .collect();
        let gate_raw: Vec<u8> = (0..4 * 2 * 32)
            .flat_map(|i| ((i as f32) * -0.003).to_le_bytes())
            .collect();
        let tu = info("up", GgmlType::F32, vec![32, 3, 4]);
        let tg = info("gate", GgmlType::F32, vec![32, 2, 4]);
        let ids = [3usize, 1usize];
        let xs = vec![x.clone(); 2];
        let (ups, gates) = experts_matvec_pair(&tu, &up_raw, &tg, &gate_raw, &ids, &x);
        for (got, want) in ups.iter().zip(experts_matvec(&tu, &up_raw, &ids, &xs)) {
            assert_bits(got, &want);
        }
        for (got, want) in gates.iter().zip(experts_matvec(&tg, &gate_raw, &ids, &xs)) {
            assert_bits(got, &want);
        }
    }

    #[test]
    fn heads_matvec_many_batches_are_bit_identical() {
        let heads = 3usize;
        let cols = 32usize;
        let rows = 5usize;
        let raw: Vec<u8> = (0..heads * rows * cols)
            .flat_map(|i| ((i as f32) * 0.003 - 0.2).to_le_bytes())
            .collect();
        let t = info("heads", GgmlType::F32, vec![cols as u64, rows as u64]);
        let xs: Vec<Vec<f32>> = (0..4)
            .map(|ti| {
                (0..heads * cols)
                    .map(|j| (j as f32 + ti as f32) * 0.031 - 1.0)
                    .collect()
            })
            .collect();
        let batched = heads_matvec_many(&t, &raw, heads, &xs);
        for (out, x) in batched.iter().zip(&xs) {
            for h in 0..heads {
                let mut want = vec![0.0f32; rows];
                let base = &raw[h * rows * cols * 4..];
                let xh = &x[h * cols..(h + 1) * cols];
                for r in 0..rows {
                    let row = &base[r * cols * 4..(r + 1) * cols * 4];
                    let w: Vec<f32> = bytemuck::cast_slice(row).to_vec();
                    want[r] = w.iter().zip(xh).map(|(a, b)| a * b).sum();
                }
                assert_bits(&out[h * rows..(h + 1) * rows], &want);
            }
        }
    }

    /// The token-grouped head dispatch returns exactly the per-token sequence:
    /// same kernel selection (nrc=2 tile for even batches, plain dot
    /// otherwise), same operands, rows dotted in pairs with the odd tail row
    /// on the single-row path.
    #[test]
    fn heads_matvec_many_grouped_matches_per_token_sequence() {
        let heads = 3usize;
        let cols = 64usize;
        let rows = 7usize; // odd: a pair dispatch plus a tail row
        let blocks = cols / 32;
        let mut s = 0x1234_5678u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut raw = Vec::new();
        for _ in 0..heads * rows {
            for _ in 0..blocks {
                let d = half::f16::from_f32(((next() % 100) as f32 + 1.0) / 64.0);
                raw.extend_from_slice(&d.to_le_bytes());
                for _ in 0..32 {
                    raw.push(next() as u8);
                }
            }
        }
        let t = info(
            "q8_heads_grp",
            GgmlType::Q8_0,
            vec![cols as u64, rows as u64],
        );
        for n in [2usize, 3, 4, 5] {
            let xs: Vec<Vec<f32>> = (0..n)
                .map(|ti| {
                    (0..heads * cols)
                        .map(|j| ((j * 7 + ti * 13) % 101) as f32 / 50.0 - 1.0)
                        .collect()
                })
                .collect();
            let got = heads_matvec_many(&t, &raw, heads, &xs);
            let tile = n % 2 == 0 && n >= 2 && tile_enabled();
            for (ti, x) in xs.iter().enumerate() {
                let mut want = vec![0.0f32; heads * rows];
                for h in 0..heads {
                    let base = &raw[h * rows * blocks * 34..];
                    let xh = &x[h * cols..(h + 1) * cols];
                    let qx = QuantX::from_f32(xh);
                    for r in 0..rows {
                        let row = &base[r * blocks * 34..(r + 1) * blocks * 34];
                        want[h * rows + r] = if tile {
                            crate::cpu_moe::q8_0_tile_dot(row, &qx)
                        } else {
                            crate::cpu_moe::dot_q8_3d(t.ty, row, &qx, xh)
                        };
                    }
                }
                assert_bits(&got[ti], &want);
            }
        }
    }

    #[test]
    fn heads_matvec_many_q8_0_matches_per_head_dot_q8() {
        let heads = 2usize;
        let cols = 32usize;
        let rows = 3usize;
        let mut raw = Vec::new();
        for h in 0..heads {
            for r in 0..rows {
                raw.extend_from_slice(&half::f16::from_f32(0.25 + h as f32).to_le_bytes());
                for j in 0..cols {
                    raw.push((j as i8).wrapping_sub(16).wrapping_add(r as i8) as u8);
                }
            }
        }
        let t = info("q8_heads", GgmlType::Q8_0, vec![cols as u64, rows as u64]);
        let xs: Vec<Vec<f32>> = (0..3)
            .map(|ti| {
                (0..heads * cols)
                    .map(|j| (j as f32 - 30.0) * 0.125 + ti as f32)
                    .collect()
            })
            .collect();
        // Exercise the batched branch (the even/odd kernel choice lives there).
        // SAFETY: only this test touches HY4_PREFILL_BATCH.
        unsafe { std::env::set_var("HY4_PREFILL_BATCH", "1") };
        let got = heads_matvec_many(&t, &raw, heads, &xs);
        // An even-count batch takes the oracle's nrc=2 MMLA tile.
        let two = heads_matvec_many(&t, &raw, heads, &xs[..2]);
        unsafe { std::env::remove_var("HY4_PREFILL_BATCH") };
        for (out, x) in got.iter().zip(&xs) {
            for h in 0..heads {
                let qx = QuantX::from_f32(&x[h * cols..(h + 1) * cols]);
                let base = h * rows * t.ty.row_bytes(cols).expect("hy4: row_bytes");
                for r in 0..rows {
                    let rb = t.ty.row_bytes(cols).expect("hy4: row_bytes");
                    let want = dot_q8(
                        t.ty,
                        &raw[base + r * rb..base + (r + 1) * rb],
                        &qx,
                        &x[h * cols..(h + 1) * cols],
                    );
                    assert_eq!(
                        out[h * rows + r].to_bits(),
                        want.to_bits(),
                        "first h={h} r={r} got={} want={}",
                        out[h * rows + r],
                        want
                    );
                }
            }
        }
        // An even-count batch takes the oracle's nrc=2 MMLA tile.
        for (ti, out) in two.iter().enumerate() {
            for h in 0..heads {
                let qx = QuantX::from_f32(&xs[ti][h * cols..(h + 1) * cols]);
                let base = h * rows * t.ty.row_bytes(cols).expect("hy4: row_bytes");
                for r in 0..rows {
                    let rb = t.ty.row_bytes(cols).expect("hy4: row_bytes");
                    let want = crate::cpu_moe::q8_0_tile_dot(
                        &raw[base + r * rb..base + (r + 1) * rb],
                        &qx,
                    );
                    assert_eq!(
                        out[h * rows + r].to_bits(),
                        want.to_bits(),
                        "tile ti={ti} h={h} r={r}"
                    );
                }
            }
        }
    }

    #[test]
    fn hc_gates_match_llama_cpp_oracle() {
        // Mixes reconstructed from layer 0's GGUF hc_ffn weights and the
        // oracle's pre-FFN streams (derived from its l_out/ffn_out dumps);
        // expected gates are the oracle's hc_pre-0 / hc_post_gate-0 dumps.
        let mixes = [
            46.363404919962626,
            13.768153751825583,
            61.25920194286107,
            -0.21866374971841163,
            -71.4978042631353,
            -73.01675480395812,
            -68.49864367902363,
            -75.44309509037527,
        ];
        let base = [
            -0.45957013964653015,
            -1.0124915838241577,
            -0.5869624018669128,
            -1.2386435270309448,
            -1.0106960535049438,
            -0.9643658995628357,
            -0.9665372967720032,
            -0.9494650959968567,
        ];
        let scale = [0.036176469177007675, 0.03920025750994682];
        let (pre, post) = hc_gates(&mixes, &base, &scale, 4, 1e-6, 2.0);
        let want_pre = [0.77165854, 0.37416163, 0.8360582, 0.2232982];
        let want_post = [0.04319239, 0.04263756, 0.05058242, 0.0394159];
        for (got, want) in pre.iter().zip(want_pre) {
            assert!((got - want).abs() < 1e-6, "pre: {got} != {want}");
        }
        for (got, want) in post.iter().zip(want_post) {
            assert!((got - want).abs() < 1e-6, "post: {got} != {want}");
        }
    }

    /// `ggml_v_expf` golden bits from the oracle's vector `expf`. Note 1.0:
    /// libm returns 2.7182817, the oracle's polynomial 2.718282, one ulp up.
    #[test]
    fn ggml_vector_expf_matches_oracle() {
        for (x, bits) in [
            (0.0f32, 0x3f80_0000u32),
            (1.0, 0x402d_f855),
            (-1.0, 0x3ebc_5ab2),
            (0.5, 0x3fd3_094c),
            (-0.3486, 0x3f34_a723),
            (2.0, 0x40ec_7326),
            (7.0, 0x4489_1442),
            (-7.0, 0x3a6f_0b5d),
            (20.0, 0x4de7_5844),
            (-20.0, 0x310d_a432),
        ] {
            assert_eq!(ggml_v_expf(x).to_bits(), bits, "v_expf({x})");
        }
        // It is a close approximation everywhere in the SiLU domain.
        for i in -800..=800 {
            let x = i as f32 / 10.0;
            let err = (ggml_v_expf(x) - x.exp()).abs() / x.exp();
            assert!(err < 1e-6, "v_expf({x}) off by {err}");
        }
    }

    /// Shared-expert `ffn_swiglu` as the oracle computed it (layer 4). A SiLU
    /// built on libm `expf` lands an ulp away on several of these.
    #[test]
    fn swiglu_split_matches_oracle() {
        let pairs = [
            (
                0.509341835975647f32,
                0.14487998187541962f32,
                0.04609522968530655f32,
            ),
            (
                -0.05717168748378754,
                0.0017693970585241914,
                -4.9134239816339687e-5,
            ),
            (
                -0.11632166802883148,
                0.25105804204940796,
                -0.013753452338278294,
            ),
            (
                -0.3486405909061432,
                0.28360357880592346,
                -0.040906086564064026,
            ),
            (
                0.30851563811302185,
                0.24801473319530487,
                0.04411346837878227,
            ),
            (
                -0.03281345218420029,
                0.04021568223834038,
                -0.0006489834049716592,
            ),
            (
                -0.20192459225654602,
                0.09503008425235748,
                -0.008629055693745613,
            ),
            (
                0.05970150604844093,
                0.07934098690748215,
                0.002439065370708704,
            ),
        ];
        let gate: Vec<f32> = pairs.iter().map(|p| p.0).collect();
        let up: Vec<f32> = pairs.iter().map(|p| p.1).collect();
        let got = swiglu_split(&gate, &up);
        for (i, (g, u, want)) in pairs.iter().enumerate() {
            assert_eq!(got[i].to_bits(), want.to_bits(), "silu({g}) * {u}");
        }
    }

    /// splitmix64: the state advances before each output and its top 24 bits
    /// become an f32 in [0, 1).
    fn unit_stream(seed: u64) -> impl Iterator<Item = f32> {
        const G: u64 = 0x9E37_79B9_7F4A_7C15;
        std::iter::successors(Some(seed), |s| Some(s.wrapping_add(G))).map(|s| {
            let mut z = s.wrapping_add(G);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 40) as f32 / (1u64 << 24) as f32
        })
    }

    /// FNV-1a over the little-endian bits of `v`.
    fn fnv1a_bits(v: &[f32]) -> u64 {
        v.iter().fold(0xcbf2_9ce4_8422_2325, |h, x| {
            x.to_bits()
                .to_le_bytes()
                .into_iter()
                .fold(h, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
        })
    }

    /// Four cached cells and a query from `unit_stream(seed)`, with the scaled
    /// logits the model computes for them.
    fn flash_case(seed: u64, sink: f32) -> (Vec<f32>, Vec<f32>, Vec<Vec<f32>>, f32) {
        let mut units = unit_stream(seed);
        let q: Vec<f32> = (0..576)
            .map(|_| (units.next().unwrap() * 2.0 - 1.0) * 0.3)
            .collect();
        let cells: Vec<Vec<f32>> = units
            .take(4 * 576)
            .map(|u| half::f16::from_f32(u * 2.0 - 1.0).to_f32())
            .collect::<Vec<_>>()
            .chunks(576)
            .map(<[f32]>::to_vec)
            .collect();
        let scores: Vec<f32> = cells
            .iter()
            .map(|cell| dot_f16_f32_ggml_slices(cell, &q) * 0.0625)
            .collect();
        (q, scores, cells, sink)
    }

    /// One attention head as ggml's CPU flash-attention kernel computed it
    /// (`ggml_flash_attn_ext` with sinks, single thread, oracle library). The
    /// golden values are the FNV-1a of the 512 output bits and the first four
    /// outputs; the fixtures come from the `hy4-parity` tools.
    ///
    /// The cases isolate the two contractions of the running sum one at a time:
    /// - seed 29: the running maximum rises again at cell 2, after another cell
    ///   was accumulated. Only the in-loop fused multiply-add matches.
    /// - seed 1: the sink raises the maximum after four accumulated cells. Only
    ///   the sink's plain multiply-add matches.
    ///
    /// glibc's `expf` is part of the oracle's arithmetic and other libms may
    /// differ in the last ulp, so this runs only where the oracle was recorded.
    #[cfg(all(target_arch = "aarch64", target_os = "linux", target_env = "gnu"))]
    #[test]
    fn flash_attention_matches_ggml_kernel() {
        let cases: [(u64, f32, u64, [u32; 4]); 2] = [
            (
                29,
                -3.0,
                0xfe5e_fc8c_8731_d625,
                [0xbe6d_0d73, 0xbea3_2715, 0xbeb6_676c, 0x3e5a_1e93],
            ),
            (
                1,
                1.0,
                0x4b4f_e1ab_99fb_f3bd,
                [0xbde4_863b, 0xbdcb_b4b4, 0xba17_22ec, 0xbe3a_c383],
            ),
        ];
        for (seed, sink, want_hash, want_head) in cases {
            let (q, scores, cells, sink) = flash_case(seed, sink);
            let values: Vec<&[f32]> = cells.iter().map(|c| &c[..512]).collect();
            let out = flash_attention(&scores, values.iter().copied(), 512, sink);
            assert_eq!(
                fnv1a_bits(&out),
                want_hash,
                "seed {seed}: output differs from ggml"
            );
            let head: Vec<u32> = out[..4].iter().map(|v| v.to_bits()).collect();
            assert_eq!(head, want_head, "seed {seed}");
            // The fa_exact port runs the kernel's own row: dot, scale, online
            // softmax, V accumulation, sink -- same golden.
            let keys: Vec<&[f32]> = cells.iter().map(|c| c.as_slice()).collect();
            let exact = crate::fa_exact::flash_row(&q, &keys, &values, None, 512, sink, 0.0625);
            assert_eq!(
                fnv1a_bits(&exact),
                want_hash,
                "seed {seed}: fa_exact differs from ggml"
            );
            let head: Vec<u32> = exact[..4].iter().map(|v| v.to_bits()).collect();
            assert_eq!(head, want_head, "seed {seed} fa_exact");
        }
    }

    /// Expert weights as the oracle computed them for layer 8. An f32 running
    /// sum lands an ulp low and shifts 12 of the 16 weights.
    #[test]
    fn expert_weights_match_ggml() {
        let raw = [
            0.4566124975681305f32,
            0.44326090812683105,
            0.3085441291332245,
            0.25783464312553406,
            0.2601236104965215,
            0.23159505426883698,
            0.14180141687393188,
            0.1380649358034134,
            0.11800742894411087,
            0.11397671699523926,
            0.11221635341644287,
            0.10336744785308838,
            0.09854140877723694,
            0.10016082972288132,
            0.09722453355789185,
            0.09753623604774475,
        ];
        let want = [
            0.5929245948791504f32,
            0.5755872130393982,
            0.40065351128578186,
            0.33480578660964966,
            0.33777809143066406,
            0.30073291063308716,
            0.18413326144218445,
            0.1792813390493393,
            0.15323607623577118,
            0.14800208806991577,
            0.14571620523929596,
            0.13422565162181854,
            0.12795889377593994,
            0.13006174564361572,
            0.12624888122081757,
            0.12665364146232605,
        ];
        let got = normalize_expert_weights(&raw, 6.103515625e-5, 3.998);
        for (g, w) in got.iter().zip(want) {
            assert_eq!(g.to_bits(), w.to_bits());
        }
    }

    /// `rms_norm` as ggml computed it for a vector whose squares lose their low
    /// bits in an f32 running sum (16777216 + 1 + 1). The double accumulator
    /// keeps them, which moves every output.
    #[test]
    fn rms_norm_accumulates_in_double_like_ggml() {
        let x = [4096.0f32, 1.0, 1.0];
        let got = rms_norm(&x, &[1.0; 3], 1e-6);
        let want = [0x3fdd_b3d6u32, 0x39dd_b3d6, 0x39dd_b3d6];
        for (g, w) in got.iter().zip(want) {
            assert_eq!(g.to_bits(), w);
        }
    }
}

#[cfg(test)]
mod bf16_dot_tests {
    use super::*;

    /// ggml's ARM bf16 dot: both operands rounded to bf16, f32 products
    /// accumulated in f64, narrowed once. Checked against the oracle's
    /// exported `ggml_vec_dot_bf16` on real output.weight/result_norm data
    /// (kernel result 0x400c00bd).
    #[test]
    fn bf16_dot_rounds_operands_and_accumulates_in_double() {
        let n = 96;
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 16) as u16 // bf16 bits
        };
        let weights: Vec<u16> = (0..n).map(|_| next()).collect();
        let mut raw = Vec::with_capacity(n * 2);
        let mut scratch = Vec::with_capacity(n);
        for w in &weights {
            raw.extend_from_slice(&w.to_le_bytes());
            scratch.push(f32::from_bits(u32::from(*w) << 16));
        }
        let x: Vec<f32> = (0..n)
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let got = dot_dequant(GgmlType::Bf16, &scratch, &x);
        // reference: bf16-rounded operands, f32 products, f64 accumulation
        let mut acc = 0.0f64;
        for (a, &b) in weights.iter().zip(&x) {
            let a = f32::from_bits(u32::from(*a) << 16);
            let bits = b.to_bits();
            let rounded = bits.wrapping_add(0x8000 + ((bits >> 16) & 1)) >> 16;
            let b = f32::from_bits(rounded << 16);
            acc += f64::from(a * b);
        }
        assert_eq!(got.to_bits(), (acc as f32).to_bits());
    }
}

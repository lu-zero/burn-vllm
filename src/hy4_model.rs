//! Hy4-flash CPU forward (P2), transcribed from llama.cpp `hy-v4-flash.cpp` @ 15fcfc735.
//!
//! Deliberate approximations for the first gate:
//! - Engram/PLE deltas are skipped: their lookup table lives on shard 2 as F8_E4M3.
//! - The indexer's top-2048 selection is replaced by all causal MLA cells (valid while the
//!   prompt is shorter than ~2044 cells).
//! - M-RoPE text inputs use one position plane, i.e. plain RoPE on the tail 64 dims.

use crate::cpu_moe::{QuantX, dot_q8};
use crate::gguf::{Gguf, TensorInfo};
use crate::hy4::Config;
use crate::q8k;
use crate::quant::{GgmlType, dequant};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Current forward position, used by HY4_DUMP_POS to isolate one prompt token.
static DUMP_POS: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Route Q8_0 rows through the per-32 quantized-dot path (ggml's own scheme).
/// HY4_NO_Q8DOT restores the exact dequantize-then-f32-dot path for A/B checks.
fn q8dot_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("HY4_NO_Q8DOT").is_none())
}

/// Batch compatible projections into one Rayon dispatch. Default ON; `HY4_NO_MV_MANY`
/// restores the original one-dispatch-per-tensor path for A/B checks.
fn mv_many_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("HY4_NO_MV_MANY").is_none())
}

/// Dot one weight row with `x`, using the quantized path for Q8_0 rows when enabled.
/// `qx` is the per-32 activation quantization of `x` (unused by scalar backends).
fn q8dot_row(ty: GgmlType, row: &[u8], x: &[f32], qx: &QuantX) -> Option<f32> {
    (ty == GgmlType::Q8_0 && q8dot_enabled() && x.len() % 32 == 0).then(|| dot_q8(ty, row, qx, x))
}

/// Fuse dequantization with the dot product for rows that do not take the Q8_0
/// quantized path. Opt out with `HY4_NO_FUSED=1` to restore the old
/// dequantize-into-heap-scratch-then-dot path for A/B checks.
fn fused_dot_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("HY4_NO_FUSED").is_none())
}

/// Dot one weight row against `x` without heap scratch.
///
/// `dequant` fills a fixed-size stack buffer with up to 256 elements at a time
/// (a whole GGML block for quantized formats, a 256-element slice for the
/// one-element formats), and the products are accumulated in strict element
/// order. The result is bit-identical to dequantizing the whole row and summing
/// `w[j] * x[j]` with `Iterator::sum`.
fn row_dot_fused(ty: GgmlType, row: &[u8], cols: usize, x: &[f32]) -> f32 {
    let (be, bb) = ty.block();
    assert!(be <= 256 && cols % be == 0 && x.len() == cols);
    // Keep the per-call work large enough that the one-element formats (F32,
    // F16, BF16) do not pay a `dequant` call per element.
    let blocks_per_call = if be == 1 { 256 } else { 1 };
    let nblocks = cols / be;
    let mut block = [0.0f32; 256];
    let mut sum = 0.0f32;
    let mut b = 0;
    while b < nblocks {
        let nb = blocks_per_call.min(nblocks - b);
        let w = &mut block[..nb * be];
        dequant(ty, &row[b * bb..(b + nb) * bb], w);
        for j in 0..nb * be {
            sum += w[j] * x[b * be + j];
        }
        b += nb;
    }
    sum
}

/// Route K-quant expert rows through ggml's Q8_K dot kernels. Opt-in: the truncated-BF16
/// scheme matches the oracle on some prompts but drifts on others, so the exact dequantize
/// path stays the default until the remaining difference is understood.
fn q8k_wire_enabled() -> bool {
    std::env::var_os("HY4_Q8K_WIRE").is_some_and(|v| v == "1")
        && std::env::var_os("HY4_NO_Q8K").is_none()
}

/// ggml's `ggml_cpu_bf16_to_vec_dot_type` widens BF16 activations to f32 by
/// truncating the low 16 mantissa bits. llama.cpp's expert matmuls see those
/// BF16-rounded values, so Q8_K must quantize the truncated form: round-to-nearest
/// BF16 changes the q8 quants enough to break greedy parity.
#[inline]
fn bf16_truncate(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| f32::from_bits(v.to_bits() & 0xffff_0000))
        .collect()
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
}

impl State {
    pub fn new(cfg: &Config) -> Self {
        Self {
            kv: vec![Vec::new(); cfg.n_layers - cfg.nextn_layers],
            pos: 0,
            prev_token: 0,
            tokens: Vec::new(),
            lid: vec![Vec::new(); cfg.n_layers - cfg.nextn_layers],
        }
    }
}

pub struct Model<'a> {
    g: &'a Gguf,
    pub cfg: Config,
    shard2: Option<std::path::PathBuf>,
}

fn dump(name: &str, data: &[f32]) {
    let Ok(dir) = std::env::var("HY4_DUMP") else {
        return;
    };
    if let Ok(pos) = std::env::var("HY4_DUMP_POS") {
        let cur = DUMP_POS.load(std::sync::atomic::Ordering::Relaxed);
        if pos.parse::<usize>().is_ok_and(|p| p != cur) {
            return;
        }
    }
    let path = format!("{dir}/rust_s0_{name}.bin");
    use std::io::Write;
    if let Ok(mut f) = std::fs::File::create(path) {
        for &v in data {
            writeln!(f, "{v:.7}").ok();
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
/// scratch row disappears and the optimized backends can fuse the dot. Other formats
/// use the allocation-free fused dot, which keeps the exact element order.
fn matvec(t: &TensorInfo, raw: &[u8], x: &[f32]) -> Vec<f32> {
    ensure_dims(t, x.len());
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let rb = t.ty.row_bytes(cols);
    if t.ty == GgmlType::Q8_0 && q8dot_enabled() && x.len() % 32 == 0 {
        let qx = QuantX::from_f32(x);
        (0..rows)
            .into_par_iter()
            .map(|r| dot_q8(t.ty, &raw[r * rb..(r + 1) * rb], &qx, x))
            .collect()
    } else if fused_dot_enabled() {
        (0..rows)
            .into_par_iter()
            .map(|r| row_dot_fused(t.ty, &raw[r * rb..(r + 1) * rb], cols, x))
            .collect()
    } else {
        (0..rows)
            .into_par_iter()
            .map_init(
                || vec![0.0f32; cols],
                |scratch, r| {
                    dequant(t.ty, &raw[r * rb..(r + 1) * rb], scratch);
                    scratch.iter().zip(x).map(|(a, b)| a * b).sum()
                },
            )
            .collect()
    }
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
            rb: t.ty.row_bytes(cols),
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
    values
        .par_iter_mut()
        .enumerate()
        .for_each_init(
            || vec![0.0f32; scratch_cols],
            |scratch, (idx, dst)| {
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
                        dequant(t.ty, row, scratch);
                        scratch.iter().zip(x).map(|(a, b)| a * b).sum()
                    }
                };
            },
        );
    (0..weights.len())
        .map(|i| values[starts[i]..starts[i + 1]].to_vec())
        .collect()
}

/// Expert slice of a 3-D [cols, rows, experts] weight.
///
/// Q4_K/Q5_K/Q6_K rows use ggml's Q8_K kernel with BF16-truncated activations,
/// matching llama.cpp's `ggml_mul_mat_id` path. `HY4_NO_Q8K` A/Bs against exact
/// dequantize-then-f32-dot.
fn expert_matvec(t: &TensorInfo, raw: &[u8], e: usize, x: &[f32]) -> Vec<f32> {
    ensure_dims(t, x.len());
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let rb = t.ty.row_bytes(cols);
    let per = rows * rb;
    let base = &raw[e * per..(e + 1) * per];
    if t.ty == GgmlType::Q8_0 && q8dot_enabled() && x.len() % 32 == 0 {
        let qx = QuantX::from_f32(x);
        (0..rows)
            .into_par_iter()
            .map(|r| dot_q8(t.ty, &base[r * rb..(r + 1) * rb], &qx, x))
            .collect()
    } else if q8k_wire_enabled()
        && matches!(t.ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
        && x.len() % q8k::QK_K == 0
    {
        let xq = bf16_truncate(x);
        let blocks = q8k::quantize_q8_k_blocks(&xq).expect("q8k activation blocks");
        let bb = t.ty.block().1;
        (0..rows)
            .into_par_iter()
            .map(|r| {
                let row = &base[r * rb..(r + 1) * rb];
                let mut sum = 0.0f32;
                for (bi, q) in blocks.iter().enumerate() {
                    let w = &row[bi * bb..];
                    sum += match t.ty {
                        GgmlType::Q4K => q8k::dot_q4_k_q8_k(w, q),
                        GgmlType::Q5K => q8k::dot_q5_k_q8_k(w, q),
                        GgmlType::Q6K => q8k::dot_q6_k_q8_k(w, q),
                        _ => unreachable!(),
                    }
                    .expect("q8k dot");
                }
                sum
            })
            .collect()
    } else if fused_dot_enabled() {
        (0..rows)
            .into_par_iter()
            .map(|r| row_dot_fused(t.ty, &base[r * rb..(r + 1) * rb], cols, x))
            .collect()
    } else {
        (0..rows)
            .into_par_iter()
            .map_init(
                || vec![0.0f32; cols],
                |scratch, r| {
                    dequant(t.ty, &base[r * rb..(r + 1) * rb], scratch);
                    scratch.iter().zip(x).map(|(a, b)| a * b).sum()
                },
            )
            .collect()
    }
}

fn ensure_dims(t: &TensorInfo, cols: usize) {
    assert_eq!(t.dims[0] as usize, cols, "{}: cols mismatch", t.name);
}

/// Compute one matvec per expert in a SINGLE Rayon dispatch over (expert, row).
fn experts_matvec(t: &TensorInfo, raw: &[u8], experts: &[usize], xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let rb = t.ty.row_bytes(cols);
    let per = rows * rb;
    let values: Vec<f32> = if fused_dot_enabled() {
        (0..experts.len() * rows)
            .into_par_iter()
            .map(|idx| {
                let ei = idx / rows;
                let r = idx % rows;
                let base = &raw[experts[ei] * per..(experts[ei] + 1) * per];
                row_dot_fused(t.ty, &base[r * rb..(r + 1) * rb], cols, &xs[ei])
            })
            .collect()
    } else {
        (0..experts.len() * rows)
            .into_par_iter()
            .map_init(
                || vec![0.0f32; cols],
                |scratch, idx| {
                    let ei = idx / rows;
                    let r = idx % rows;
                    let base = &raw[experts[ei] * per..(experts[ei] + 1) * per];
                    dequant(t.ty, &base[r * rb..(r + 1) * rb], scratch);
                    scratch.iter().zip(&xs[ei]).map(|(a, b)| a * b).sum()
                },
            )
            .collect()
    };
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
    let ra_bytes = ta.ty.row_bytes(cols);
    let rb_bytes = tb.ty.row_bytes(cols);
    let per_a = rows_a * ra_bytes;
    let per_b = rows_b * rb_bytes;
    let split = experts.len() * rows_a;
    let mut values = vec![0.0f32; split + experts.len() * rows_b];
    values
        .par_iter_mut()
        .enumerate()
        .for_each_init(
            || vec![0.0f32; cols],
            |scratch, (idx, dst)| {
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
                dequant(t.ty, &base[r * row_bytes..(r + 1) * row_bytes], scratch);
                *dst = scratch.iter().zip(x).map(|(a, b)| a * b).sum();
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

fn mv(g: &Gguf, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let (t, raw) = tensor(g, name)?;
    Ok(matvec(t, raw, x))
}

fn emv(g: &Gguf, name: &str, e: usize, x: &[f32]) -> Result<Vec<f32>> {
    let (t, raw) = tensor(g, name)?;
    Ok(expert_matvec(t, raw, e, x))
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let sum: f32 = x.iter().map(|v| v * v).sum();
    let scale = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(&v, &s)| v * scale * s).collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn rope_tail(v: &mut [f32], dim: usize, pos: usize, base: f64) {
    let n = v.len();
    let start = n - dim;
    let mut neox = vec![0.0f32; dim];
    for i in 0..dim / 2 {
        neox[i] = v[start + 2 * i];
        neox[i + dim / 2] = v[start + 2 * i + 1];
    }
    for i in 0..dim / 2 {
        let theta = pos as f64 / base.powf(2.0 * i as f64 / dim as f64);
        let (c, s) = (theta.cos() as f32, theta.sin() as f32);
        let a = neox[i];
        let b = neox[i + dim / 2];
        neox[i] = a * c - b * s;
        neox[i + dim / 2] = a * s + b * c;
    }
    for i in 0..dim / 2 {
        v[start + 2 * i] = neox[i];
        v[start + 2 * i + 1] = neox[i + dim / 2];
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

impl<'a> Model<'a> {
    pub fn new(g: &'a Gguf, cfg: Config, shard2: Option<std::path::PathBuf>) -> Result<Self> {
        Ok(Self { g, cfg, shard2 })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn forward(&self, st: &mut State, token: u32) -> Result<Vec<f32>> {
        let g = self.g;
        let cfg = &self.cfg;
        let pos = st.pos;
        DUMP_POS.store(pos, Ordering::Relaxed);
        let (te, traw) = tensor(g, "token_embd.weight")?;
        if std::env::var_os("HY4_DEBUG_OFFSETS").is_some() {
            eprintln!(
                "token_embd offset={} ty={:?} rb={}",
                te.offset,
                te.ty,
                te.ty.row_bytes((te.dims[0] as usize))
            );
        }
        // token embedding is a row lookup, not a projection.
        let cols = te.dims[0] as usize;
        let rb = te.ty.row_bytes(cols);
        let mut emb = vec![0.0f32; cols];
        dequant(
            te.ty,
            &traw[token as usize * rb..(token as usize + 1) * rb],
            &mut emb,
        );
        if std::env::var_os("HY4_DEBUG_OFFSETS").is_some() {
            eprintln!("EMB token={token} first={:?}", &emb[..8]);
        }
        let mut streams = Vec::with_capacity(cfg.hidden * cfg.hc_count);
        for _ in 0..cfg.hc_count {
            streams.extend_from_slice(&emb);
        }
        dump("hc_init", &streams);

        let engram = self
            .shard2
            .as_ref()
            .map(|p| crate::hy4_engram::Engram::new(g, p, cfg))
            .transpose()?;

        for il in 0..cfg.n_layers - cfg.nextn_layers {
            let b = format!("blk.{il}.");
            if let Some(ref en) = engram {
                if en.has_layer(il) {
                    let n_prev = cfg.ple_ngram.saturating_sub(1);
                    let start = st.tokens.len().saturating_sub(n_prev);
                    let delta = en.delta(il, token, &st.tokens[start..], &streams)?;
                    for (s, &d) in streams.iter_mut().zip(&delta) {
                        *s += d;
                    }
                }
            }
            let (pre, post) = hc_pre(g, &b, &streams, cfg)?;
            let mut cur = vec![0.0f32; cfg.hidden];
            for s in 0..cfg.hc_count {
                for (c, &v) in cur
                    .iter_mut()
                    .zip(&streams[s * cfg.hidden..(s + 1) * cfg.hidden])
                {
                    *c += v * pre[s];
                }
            }
            if il == 0 {
                dump("hc_attn_pre", &pre);
                dump("hc_attn_post_gate", &post);
            }
            let an = f32_vec(g, &format!("{b}attn_norm.weight"))?;
            cur = rms_norm(&cur, &an, cfg.eps);
            if il == 0 {
                dump("attn_norm", &cur);
            }

            // MLA q/kv compressions share `cur`: one dispatch for both.
            let (qa, kva) = if mv_many_enabled() {
                let (qat, qaraw) = tensor(g, &format!("{b}attn_q_a.weight"))?;
                let (kvt, kvraw) = tensor(g, &format!("{b}attn_kv_a_mqa.weight"))?;
                let mut outs = matvec_many(&[(qat, qaraw), (kvt, kvraw)], &[&cur, &cur]).into_iter();
                (outs.next().unwrap(), outs.next().unwrap())
            } else {
                (
                    mv(g, &format!("{b}attn_q_a.weight"), &cur)?,
                    mv(g, &format!("{b}attn_kv_a_mqa.weight"), &cur)?,
                )
            };
            let qan = f32_vec(g, &format!("{b}attn_q_a_norm.weight"))?;
            let qr = rms_norm(&qa, &qan, cfg.eps);
            if il == 0 {
                dump("q_resid", &qr);
            }
            let heads = cfg.head_counts[il];
            let mut qb = mv(g, &format!("{b}attn_q_b.weight"), &qr)?;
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
            let kvn = f32_vec(g, &format!("{b}attn_kv_a_norm.weight"))?;
            let mut kv = vec![0.0f32; cfg.kv_lora_rank];
            kv.copy_from_slice(&kva[..cfg.kv_lora_rank]);
            kv = rms_norm(&kv, &kvn, cfg.eps);
            let mut kpe = vec![0.0f32; cfg.qk_rope_dim];
            kpe.copy_from_slice(&kva[cfg.kv_lora_rank..]);
            rope_tail(&mut kpe, cfg.qk_rope_dim, pos, rope_base);
            if il == 0 {
                dump("k_pe", &kpe);
                dump("kv_cmpr", &kv);
            }
            let mut krow = Vec::with_capacity(cfg.kv_lora_rank + cfg.qk_rope_dim);
            krow.extend_from_slice(&kv);
            krow.extend_from_slice(&kpe);
            st.kv[il].push(krow);

            // Absorb q_nope with wk_b: [192,512,heads] -> [512,heads].
            let (kt, kraw) = tensor(g, &format!("{b}attn_k_b.weight"))?;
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
            let kc = kt.dims[0] as usize; // 192
            let kr = kt.dims[1] as usize; // 512
            let krb = kt.ty.row_bytes(kc);
            let kper = kraw.len() / heads;
            let mut qabsorbed = vec![0.0f32; kr * heads];
            let mut scratch = vec![0.0f32; kc];
            for h in 0..heads {
                let base = &kraw[h * kper..];
                let x = &qnope[h * qnope_dim..(h + 1) * qnope_dim];
                let qx = QuantX::from_f32(x);
                for r in 0..kr {
                    let row = &base[r * krb..(r + 1) * krb];
                    qabsorbed[h * kr + r] = q8dot_row(kt.ty, row, x, &qx).unwrap_or_else(|| {
                        if fused_dot_enabled() {
                            row_dot_fused(kt.ty, row, kc, x)
                        } else {
                            dequant(kt.ty, row, &mut scratch);
                            scratch.iter().zip(x).map(|(a, b)| a * b).sum()
                        }
                    });
                }
            }

            if il == 0 {
                dump("qabsorbed", &qabsorbed);
            }
            // Attention over all cached cells (indexer stub: full causal set).
            let sinks = f32_vec(g, &format!("{b}attn_sinks.weight"))?;
            if il == 0 {
                dump("sinks", &sinks);
                dump("q_pe", &qb);
            }
            // Optional real pooled indexer; short prompts can use the all-causal stub.
            let selected_keys: Option<Vec<Vec<f32>>> = if std::env::var_os("HY4_USE_INDEXER")
                .is_some()
                && cfg.indexer_types.get(il).copied().unwrap_or(false)
            {
                let idx = crate::hy4_indexer::Indexer::new(g, &b, cfg)?;
                let row = idx.lid_row(&cur)?;
                st.lid[il].push(row);
                let sel = idx.select(&cur, &qr, pos, &st.lid[il], rope_base)?;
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
            let scale = 1.0 / (cfg.key_len_mla as f32).sqrt();
            let mut attn = vec![0.0f32; heads * cfg.value_len];
            for h in 0..heads {
                let mut scores = Vec::with_capacity(keys.len() + 1);
                for key in keys {
                    let mut dot = 0.0f32;
                    for i in 0..kr {
                        dot += qabsorbed[h * kr + i] * key[i];
                    }
                    for i in 0..cfg.qk_rope_dim {
                        dot += qb[h * qdim + qnope_dim + i] * key[cfg.kv_lora_rank + i];
                    }
                    scores.push(dot * scale);
                }
                if il == 0 && h == 0 {
                    dump("scores_h0", &scores);
                }
                scores.push(sinks[h]); // sink logit
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let vdim = cfg.value_len;
                for (j, key) in keys.iter().enumerate() {
                    let w = exps[j] / sum;
                    for i in 0..vdim {
                        attn[h * vdim + i] += w * key[i];
                    }
                }
            }
            // MLA value decompression via wv_b [512,256,heads].
            let (vt, vraw) = tensor(g, &format!("{b}attn_v_b.weight"))?;
            let vc = vt.dims[0] as usize;
            let vr = vt.dims[1] as usize;
            let vrb = vt.ty.row_bytes(vc);
            let vper = vraw.len() / heads;
            let mut decompressed = vec![0.0f32; heads * vr];
            let mut scratch = vec![0.0f32; vc];
            for h in 0..heads {
                let base = &vraw[h * vper..];
                let x = &attn[h * vc..(h + 1) * vc];
                let qx = QuantX::from_f32(x);
                for r in 0..vr {
                    let row = &base[r * vrb..(r + 1) * vrb];
                    decompressed[h * vr + r] = q8dot_row(vt.ty, row, x, &qx).unwrap_or_else(|| {
                        if fused_dot_enabled() {
                            row_dot_fused(vt.ty, row, vc, x)
                        } else {
                            dequant(vt.ty, row, &mut scratch);
                            scratch.iter().zip(x).map(|(a, b)| a * b).sum()
                        }
                    });
                }
            }
            if il == 0 {
                dump("attn_values", &attn);
                dump("attn_kqv", &decompressed);
            }
            let gate = mv(g, &format!("{b}attn_gate.weight"), &cur)?;
            let mut gated = decompressed.clone();
            for (a, &gval) in gated.iter_mut().zip(&gate) {
                *a *= sigmoid(gval);
            }
            if il == 0 {
                dump("attn_gated", &gated);
            }
            let mut ao = mv(g, &format!("{b}attn_output.weight"), &gated)?;
            if il == 0 {
                dump("attn_gated", &ao);
            }
            let pan = f32_vec(g, &format!("{b}post_attention_norm.weight"))?;
            ao = rms_norm(&ao, &pan, cfg.eps);
            if il == 0 {
                dump("attn_out", &ao);
            }

            // Scatter back into four streams with attention post gates.
            for s in 0..cfg.hc_count {
                for i in 0..cfg.hidden {
                    streams[s * cfg.hidden + i] += post[s] * ao[i];
                }
            }

            // FFN pre: recompute both gate sets from the scattered streams, reduce with `pre`.
            let (pre_ffn, post_ffn) = hc_ffn(g, &b, &streams, cfg)?;
            if il == 0 {
                // The oracle's cb_eval dump_cb writes every tensor whose name
                // matches, so duplicate `hc_pre-0` / `hc_post_gate-0` names
                // (attention and FFN in the same layer) leave the FFN values
                // in the file. Use the same names here for an apples-to-apples
                // comparison; the attention gates stay under their own names.
                dump("hc_pre", &pre_ffn);
                dump("hc_post_gate", &post_ffn);
            }
            let mut ffn_in = vec![0.0f32; cfg.hidden];
            for s in 0..cfg.hc_count {
                for i in 0..cfg.hidden {
                    ffn_in[i] += streams[s * cfg.hidden + i] * pre_ffn[s];
                }
            }
            let fnorm = f32_vec(g, &format!("{b}ffn_norm.weight"))?;
            let ffn_in = rms_norm(&ffn_in, &fnorm, cfg.eps);
            if il == 0 {
                dump("ffn_norm", &ffn_in);
            }

            let ffn_out = if il < cfg.leading_dense {
                // Dense FFN at layer 0; other PLE layers use MoE too in llama.cpp.
                dense_ffn(g, &b, &ffn_in)?
            } else {
                moe_ffn(g, &b, &ffn_in, cfg, il)?
            };
            let pfn = f32_vec(g, &format!("{b}post_ffw_norm.weight"))?;
            let ffn_out = rms_norm(&ffn_out, &pfn, cfg.eps);
            if il == 0 {
                dump("ffn_out", &ffn_out);
            }
            for s in 0..cfg.hc_count {
                for i in 0..cfg.hidden {
                    streams[s * cfg.hidden + i] += post_ffn[s] * ffn_out[i];
                }
            }
        }

        dump("l_out", &streams);
        // Head: hc reduce -> output norm -> lm_head.
        let mut flat = Vec::with_capacity(cfg.hidden * cfg.hc_count);
        for s in 0..cfg.hc_count {
            flat.extend_from_slice(&streams[s * cfg.hidden..(s + 1) * cfg.hidden]);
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
            let w = sigmoid(mixes[s] * hscale + hbase[s]) + 1e-6;
            for i in 0..cfg.hidden {
                hidden[i] += w * streams[s * cfg.hidden + i];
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
        st.pos += 1;
        st.prev_token = token;
        st.tokens.push(token);
        Ok(logits)
    }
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
    let act: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    mv(g, &format!("{b}ffn_down.weight"), &act)
}

fn moe_ffn(g: &Gguf, b: &str, x: &[f32], cfg: &Config, il: usize) -> Result<Vec<f32>> {
    let logits = mv(g, &format!("{b}ffn_gate_inp.weight"), x)?;
    let bias = f32_vec(g, &format!("{b}exp_probs_b.bias"))?;
    let mut sel: Vec<(f32, usize)> = logits
        .iter()
        .zip(&bias)
        .enumerate()
        .map(|(e, (&l, &b))| (sigmoid(l) + b, e))
        .collect();
    sel.sort_by(|a, b| b.0.total_cmp(&a.0));
    sel.truncate(cfg.n_expert_used);
    let mut weights: Vec<f32> = sel.iter().map(|&(_, e)| sigmoid(logits[e])).collect();
    let wsum: f32 = weights.iter().sum::<f32>().max(6.103515625e-5);
    for w in &mut weights {
        *w = *w / wsum * cfg.expert_weights_scale;
    }
    let routed = mv(g, &format!("{b}ffn_routed_down.weight"), x)?;
    if il == 1 {
        dump("moe_routed_l1", &routed);
        dump("ffn_norm_l1", x);
    }
    // One dispatch for up+gate across all selected experts (two before batching), then
    // a sequential activation/accumulation pass. Down stays its own dispatch.
    let ids: Vec<usize> = sel.iter().map(|&(_, e)| e).collect();
    let (ut, uraw) = tensor(g, &format!("{b}ffn_up_exps.weight"))?;
    let (gt, graw) = tensor(g, &format!("{b}ffn_gate_exps.weight"))?;
    let (ups, gates) = if mv_many_enabled() {
        experts_matvec_pair(ut, uraw, gt, graw, &ids, &routed)
    } else {
        let xs = vec![routed.clone(); ids.len()];
        (
            experts_matvec(ut, uraw, &ids, &xs),
            experts_matvec(gt, graw, &ids, &xs),
        )
    };
    let acts: Vec<Vec<f32>> = gates
        .iter()
        .zip(&ups)
        .map(|(gate, up)| {
            gate.iter()
                .zip(up)
                .map(|(&g, &u)| {
                    let g = g.min(10.0);
                    let u = u.clamp(-10.0, 10.0);
                    g / (1.0 + (-g).exp()) * u
                })
                .collect()
        })
        .collect();
    let (dt, draw) = tensor(g, &format!("{b}ffn_down_exps.weight"))?;
    let downs = experts_matvec(dt, draw, &ids, &acts);
    if il == 1 {
        for (idx, &(_, e)) in sel.iter().enumerate() {
            dump(&format!("moe_up_l1_e{e}"), &ups[idx]);
            dump(&format!("moe_gate_l1_e{e}"), &gates[idx]);
            dump(&format!("moe_situ_l1_e{e}"), &acts[idx]);
            dump(&format!("moe_down_l1_e{e}"), &downs[idx]);
        }
    }
    // routed_up is linear: apply once to the weighted sum of expert outputs.
    let mut summed = vec![0.0f32; downs[0].len()];
    for (idx, d) in downs.iter().enumerate() {
        for (s, &v) in summed.iter_mut().zip(d) {
            *s += weights[idx] * v;
        }
    }
    let mut out = mv(g, &format!("{b}ffn_routed_up.weight"), &summed)?;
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
    let sa: Vec<f32> = sg
        .iter()
        .zip(&su)
        .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    let shared = mv(g, &format!("{b}ffn_down_shexp.weight"), &sa)?;
    for (o, &v) in out.iter_mut().zip(&shared) {
        *o += v;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_dot_matches_dequant_then_dot_bit_exactly() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::Bf16,
            GgmlType::Q8_0,
            GgmlType::Q5_1,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Mxfp4,
            GgmlType::Nvfp4,
            GgmlType::Iq4Nl,
            GgmlType::Iq2Xxs,
            GgmlType::Iq2Xs,
            GgmlType::Iq2S,
            GgmlType::Iq3S,
            GgmlType::Iq3Xxs,
        ];
        for ty in types {
            let (be, bb) = ty.block();
            let cols = 1024;
            let row: Vec<u8> = (0..cols / be * bb).map(|_| next() as u8).collect();
            let x: Vec<f32> = (0..cols)
                .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
                .collect();
            let mut w = vec![0.0f32; cols];
            dequant(ty, &row, &mut w);
            let expected: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
            let got = row_dot_fused(ty, &row, cols, &x);
            assert_eq!(got.to_bits(), expected.to_bits(), "{ty:?} differs");
        }
    }

    #[test]
    fn bf16_truncate_matches_ggml_widening() {
        // ggml_cpu_bf16_to_fp32 widens a BF16 word by shifting it into the
        // top half of an f32 (truncation, not round-to-nearest-even).
        let x = [1.0f32, -1.5, 0.1, f32::from_bits(0x3f80_ffff)];
        let got = bf16_truncate(&x);
        for (&v, &g) in x.iter().zip(&got) {
            assert_eq!(g.to_bits(), v.to_bits() & 0xffff_0000);
        }
        assert_ne!(got[3].to_bits(), f32::from_bits(0x3f80_ffff).to_bits());
    }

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
}

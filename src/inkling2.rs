//! Inkling-2 (`inkling2_loop`) tensor inventory and forward pass.
//!
//! The reference is llama.cpp `src/models/inkling2.cpp` + `inkling2-loop.cpp`. This is a
//! CPU-first port: it reads mmap'd GGUF bytes directly and uses `cpu_moe::dot_q8` (native
//! NEON on aarch64), so decode measurements are meaningful without the CubeCL CPU backend.

use crate::cpu_moe::{QuantX, dot_q8};
use crate::inkling2_lora::{Lora, Target};
use anyhow::{Result, ensure};
use lm_loader::{GgmlType, Gguf, TensorInfo};

pub use lm_loader::Inkling2Config as Config;

// ---------------------------------------------------------------------------
// LoopCD decoding (arXiv:2610.02185)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopCdMode {
    Off,
    Hidden,
    Logits,
}

#[derive(Debug, Clone, Copy)]
struct LoopCd {
    mode: LoopCdMode,
    /// Guidance strength ω; the upper bound when `adaptive` is set.
    omega: f32,
    adaptive: bool,
    /// Zero-based loop pass used as the weak reference (0 = first pass).
    ref_pass: usize,
}

impl LoopCd {
    fn from_env() -> Self {
        let mode = match std::env::var("LOOPCD").ok().as_deref() {
            Some("hidden") => LoopCdMode::Hidden,
            Some("logits") => LoopCdMode::Logits,
            _ => LoopCdMode::Off,
        };
        // The paper's generation window is ω ∈ [0.2, 0.3]; larger values compound errors.
        let omega = std::env::var("LOOPCD_OMEGA")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.25);
        let adaptive = std::env::var_os("LOOPCD_ADAPTIVE").is_some();
        let ref_pass = std::env::var("LOOPCD_REF_PASS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        Self {
            mode,
            omega,
            adaptive,
            ref_pass,
        }
    }

    /// Effective strength for this token. Adaptive scaling needs the unguided logits, so it
    /// is only used by `Logits` mode (Hidden has no extra output pass to read them from).
    fn strength(&self, logits: &[f32]) -> f32 {
        if !self.adaptive {
            return self.omega;
        }
        let (mut first, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &v in logits {
            if v > first {
                second = first;
                first = v;
            } else if v > second {
                second = v;
            }
        }
        if !second.is_finite() {
            return 0.0;
        }
        // ω = ω_max [1 - (p_(1) - p_(2))], Eq. (4). A softmax shift keeps exp in range.
        let mut sum = 0.0f32;
        for &v in logits {
            sum += (v - first).exp();
        }
        let p1 = 1.0 / sum;
        let p2 = (second - first).exp() / sum;
        (self.omega * (1.0 - (p1 - p2))).clamp(0.0, self.omega)
    }
}

/// `strong + w * (strong - weak)` — continue the direction recurrence took from the weak
/// state. A zero strength returns the strong vector unchanged (no rounding drift).
fn extrapolate(strong: &[f32], weak: &[f32], w: f32) -> Vec<f32> {
    assert_eq!(
        strong.len(),
        weak.len(),
        "LoopCD reference and final states have different lengths"
    );
    if w == 0.0 {
        return strong.to_vec();
    }
    strong
        .iter()
        .zip(weak)
        .map(|(&s, &r)| s + w * (s - r))
        .collect()
}

/// Softcap and drop padding tokens, exactly as the unguided path always did.
fn finish_logits(logits: &[f32], cfg: &Config) -> Vec<f32> {
    logits
        .iter()
        .take(cfg.vocab_unpadded)
        .map(|&v| {
            if cfg.softcap != 0.0 {
                cfg.softcap * (v / cfg.softcap).tanh()
            } else {
                v
            }
        })
        .collect()
}

/// Validate the global and per-layer tensor inventory of an Inkling-2 checkpoint.
pub fn validate(g: &Gguf) -> Result<()> {
    lm_loader::validate_inkling2(g)?;
    Ok(())
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    crate::vec::backend().rms_norm(x, w, eps)
}

/// Clip each row (head) of `x` to L2 norm <= threshold, after optional per-channel scale.
fn clip(x: &[f32], width: usize, scale: Option<&[f32]>, threshold: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    let backend = crate::vec::backend();
    if let Some(s) = scale {
        backend.mul_inplace(&mut out, s);
    }
    for row in out.chunks_exact_mut(width) {
        // llama.cpp: sqrt(sum_rows(sqr(x))) then scale_bias(+1e-6), i.e. sqrt(sum) + eps.
        let norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-6;
        let factor = (threshold / norm).min(1.0).max(0.0);
        backend.mul_scalar(row, factor);
    }
    out
}

/// Print `name`'s element sum when `INKLING2_DUMP` is set: a checkpoint comparable with
/// llama.cpp's `cb()` tensor trace (`llama-eval-callback`).
fn dump(name: &str, v: &[f32]) {
    if std::env::var_os("INKLING2_DUMP").is_some() {
        eprintln!("DUMP {} {:.6}", name, v.iter().sum::<f32>());
    }
}

/// Causal short convolution with residual, from llama.cpp `graph::convolve`.
/// `history` holds the `conv - 1` most recent inputs, oldest first; one row is appended
/// and the oldest dropped, so a caller can truncate it back to an earlier length.
fn convolve(
    cur: &[f32],
    weight: &[f32],
    dynamic: Option<&[f32]>,
    history: &mut ConvPath,
    heads: usize,
    conv: usize,
    keep_undo: bool,
) -> Vec<f32> {
    let channels = cur.len();
    let mut out = vec![0.0f32; channels];
    for lag in 0..conv {
        // ggml stores conv weights and dynamic taps as [lag, channel/head] with lag
        // contiguous: element (lag, c) lives at `c * conv + lag`.
        let window: &[f32] = if lag + 1 < conv {
            &history.rows[lag]
        } else {
            cur
        };
        for (i, &x) in window.iter().enumerate() {
            out[i] += x * weight[i * conv + lag];
        }
        if let Some(d) = dynamic {
            let per_head = channels / heads;
            // llama.cpp pairs tap `lag` with window row `n_conv-1-lag`: tap 0 is the
            // current input, tap n_conv-1 the oldest history row.
            let dyn_window: &[f32] = if lag == 0 {
                cur
            } else {
                &history.rows[conv - 1 - lag]
            };
            for h in 0..heads {
                let t = d[h * conv + lag];
                for i in 0..per_head {
                    out[h * per_head + i] += dyn_window[h * per_head + i] * t;
                }
            }
        }
    }
    // Shift history left by one row and append the current input.
    history.append(cur.to_vec(), conv - 1, keep_undo);
    let scale = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * conv + 1) as f32).sqrt();
    out.iter()
        .zip(cur)
        .map(|(&o, &c)| (o + c) * scale)
        .collect()
}

/// Attention over the residual stream, from llama.cpp `graph::mix`.
fn mix(blocks: &[Vec<f32>], cur: &[f32], queries: &[f32], hidden: usize, eps: f32) -> Vec<f32> {
    let nq = queries.len() / hidden;
    let n = blocks.len() + 1;
    // llama.cpp prepends each block, so the newest block comes first and `cur` is last.
    let mut all: Vec<Vec<f32>> = blocks.iter().rev().cloned().collect();
    all.push(cur.to_vec());
    let mut states = Vec::with_capacity(n * hidden);
    for b in &all {
        states.extend_from_slice(b);
    }
    // ggml_rms_norm normalizes dim 0 (n_embd) independently for each residual block.
    let ones = vec![1.0f32; hidden];
    for block in states.chunks_exact_mut(hidden) {
        let sum: f32 = block.iter().map(|v| v * v).sum();
        let s = 1.0 / (sum / hidden as f32 + eps).sqrt();
        for (v, &one) in block.iter_mut().zip(&ones) {
            *v *= s * one;
        }
    }
    let scale = 1.0 / (hidden as f32).sqrt();
    let mut out = vec![0.0f32; hidden * nq];
    for q in 0..nq {
        let query = &queries[q * hidden..(q + 1) * hidden];
        let mut scores = vec![0.0f32; n];
        for (j, state) in states.chunks_exact(hidden).enumerate() {
            scores[j] = state.iter().zip(query).map(|(a, b)| a * b).sum::<f32>() * scale;
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for (j, e) in exps.iter().enumerate() {
            let w = e / sum;
            for (o, &v) in out[q * hidden..(q + 1) * hidden]
                .iter_mut()
                .zip(&states[j * hidden..(j + 1) * hidden])
            {
                *o += w * v;
            }
        }
    }
    out
}

/// Gated cross-pass message merge, from llama.cpp `graph::control`.
fn control(
    cur: &[f32],
    msg: &[f32],
    down: &[f32],
    gain: &[f32],
    forget: &[f32],
    cfg: &Config,
) -> Vec<f32> {
    let mut gate = rms_norm(cur, &vec![1.0; cur.len()], 1e-6);
    gate.extend_from_slice(&rms_norm(msg, &vec![1.0; msg.len()], 1e-6));
    let h = matvec_f32(down, cfg.gate_rank, gate.len(), &gate);
    let g = matvec_f32(gain, cfg.hidden, cfg.gate_rank, &h);
    let f = matvec_f32(forget, cfg.hidden, cfg.gate_rank, &h);
    cur.iter()
        .zip(msg)
        .zip(g)
        .zip(f)
        .map(|(((&c, &m), gv), fv)| c - fv.tanh() * c + gv.tanh() * m)
        .collect()
}

/// Matrix-vector product over a flat F32 weight matrix (row-major, `rows` rows).
fn matvec_f32(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    assert_eq!(w.len(), rows * cols);
    use rayon::prelude::*;
    (0..rows)
        .into_par_iter()
        .map(|r| {
            w[r * cols..(r + 1) * cols]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

/// Matrix-vector product over a GGUF weight row slice, using native quantized dots.
fn matvec_gguf(ty: GgmlType, raw: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    if ty == GgmlType::F32 {
        let w: &[f32] = bytemuck::cast_slice(&raw[..rows * cols * 4]);
        return matvec_f32(w, rows, cols, x);
    }
    let rb = ty.row_bytes(cols).expect("validated matrix row width");
    if std::env::var_os("INKLING2_Q8_DOT").is_some() {
        // Faster but less accurate: per-32 Q8 activations. llama.cpp uses per-256 Q8_K
        // activations, so this shifts top logits enough to change greedy tokens.
        let qx = QuantX::from_f32(x);
        return (0..rows)
            .into_par_iter()
            .map(|r| dot_q8(ty, &raw[r * rb..(r + 1) * rb], &qx, x))
            .collect();
    }
    // Opt-in fused dequant+dot: same element order, no f32 scratch round-trip.
    if std::env::var_os("INKLING2_FUSED_DOT").is_some() && crate::fused::supports(ty) {
        use rayon::prelude::*;
        return (0..rows)
            .into_par_iter()
            .map(|r| {
                crate::fused::dot_row(ty, &raw[r * rb..(r + 1) * rb], x)
                    .expect("fused format checked by supports()")
            })
            .collect();
    }
    // Default: exact dequantized dot. Matches llama.cpp's top-1 token on the APEX oracle.
    use rayon::prelude::*;
    (0..rows)
        .into_par_iter()
        .map_init(
            || vec![0.0f32; cols], // one scratch buffer per worker, not per row
            |w, r| {
                crate::quant::dequant(ty, &raw[r * rb..(r + 1) * rb], w)
                    .expect("validated matrix row");
                w.iter().zip(x).map(|(a, b)| a * b).sum()
            },
        )
        .collect()
}

/// Batched quantized matvec: every weight row is dequantized once and dotted with every
/// token. Layout of the result is `[row][token]`, flattened row-major.
fn matvec_gguf_multi(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    xs: &[&[f32]],
) -> Vec<f32> {
    use rayon::prelude::*;
    let t = xs.len();
    let mut out = vec![0.0f32; rows * t];
    if ty == GgmlType::F32 {
        let w: &[f32] = bytemuck::cast_slice(&raw[..rows * cols * 4]);
        out.par_chunks_exact_mut(t).enumerate().for_each(|(r, o)| {
            let wr = &w[r * cols..(r + 1) * cols];
            for (j, x) in xs.iter().enumerate() {
                o[j] = wr.iter().zip(*x).map(|(a, b)| a * b).sum();
            }
        });
        return out;
    }
    let rb = ty.row_bytes(cols).expect("validated matrix row width");
    out.par_chunks_exact_mut(t).enumerate().for_each_init(
        || vec![0.0f32; cols], // one scratch buffer per worker, not per row
        |w, (r, o)| {
            crate::quant::dequant(ty, &raw[r * rb..(r + 1) * rb], w).expect("validated matrix row");
            for (j, x) in xs.iter().enumerate() {
                o[j] = w.iter().zip(*x).map(|(a, b)| a * b).sum();
            }
        },
    );
    out
}

// ---------------------------------------------------------------------------
// Model, state and forward pass
// ---------------------------------------------------------------------------

/// Independent short-conv histories kept per KV slot: k, v, post-attention, post-FFN.
const CONV_PATHS: usize = 4;

#[derive(Clone)]
struct KvSlot {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

/// One short-conv history: a FIFO of the most recent inputs plus an undo log of the rows
/// evicted since a mark was taken, so a partial rollback can restore an earlier window.
#[derive(Clone)]
struct ConvPath {
    rows: Vec<Vec<f32>>,
    undo: Vec<Vec<f32>>,
    appends: u64,
}

impl ConvPath {
    fn new(channels: usize, cap: usize) -> Self {
        Self {
            rows: vec![vec![0.0f32; channels]; cap],
            undo: Vec::new(),
            appends: 0,
        }
    }

    fn append(&mut self, row: Vec<f32>, cap: usize, keep_undo: bool) {
        if self.rows.len() == cap {
            let front = self.rows.remove(0);
            if keep_undo {
                self.undo.push(front);
            }
        }
        self.rows.push(row);
        self.appends += 1;
    }

    fn rewind(&mut self, to: u64, keep: u64) {
        let keep = keep.min(self.appends - to);
        for _ in keep..self.appends - to {
            self.rows.pop();
            if let Some(front) = self.undo.pop() {
                self.rows.insert(0, front);
            }
        }
        self.appends = to + keep;
    }
}

#[derive(Clone)]
pub struct State {
    kv: Vec<KvSlot>,
    conv: Vec<[ConvPath; CONV_PATHS]>,
    pos: usize,
    /// Outstanding marks; the undo log is only recorded while this is positive.
    marks: usize,
}

impl State {
    pub fn new(cfg: &Config) -> Self {
        let slots = cfg.n_layers + (cfg.loop_passes - 1) * (cfg.loop_end - cfg.loop_start);
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let cap = cfg.conv - 1;
        Self {
            kv: (0..slots)
                .map(|_| KvSlot {
                    keys: Vec::new(),
                    values: Vec::new(),
                })
                .collect(),
            conv: (0..slots)
                .map(|_| {
                    [
                        ConvPath::new(kv_dim, cap),
                        ConvPath::new(kv_dim, cap),
                        ConvPath::new(cfg.hidden, cap),
                        ConvPath::new(cfg.hidden, cap),
                    ]
                })
                .collect(),
            pos: 0,
            marks: 0,
        }
    }

    /// Record the state length so a speculative draft can be discarded with [`Self::rewind`].
    pub fn mark(&mut self) -> Mark {
        self.marks += 1;
        Mark {
            pos: self.pos,
            kv: self.kv.iter().map(|s| s.keys.len()).collect(),
            conv: self
                .conv
                .iter()
                .map(|paths| paths.each_ref().map(|c| c.appends))
                .collect(),
        }
    }

    /// Discard everything appended since `mark`.
    pub fn rewind(&mut self, mark: Mark) {
        self.rewind_to(mark, 0);
    }

    /// Keep only the first `keep` tokens appended since `mark`: the partial rollback a
    /// batched verify needs when only part of its block is accepted.
    pub fn rewind_to(&mut self, mark: Mark, keep: usize) {
        self.pos = mark.pos + keep;
        for (slot, len) in self.kv.iter_mut().zip(mark.kv) {
            let k = keep.min(slot.keys.len() - len);
            slot.keys.truncate(len + k);
            slot.values.truncate(len + k);
        }
        for (paths, appends) in self.conv.iter_mut().zip(mark.conv) {
            for (path, to) in paths.iter_mut().zip(appends) {
                path.rewind(to, keep as u64);
            }
        }
        self.marks -= 1;
    }

    /// Drop the undo log of marks that will never be rewound (call once per round).
    pub fn forget_marks(&mut self) {
        for paths in &mut self.conv {
            for path in paths {
                path.undo.clear();
            }
        }
        self.marks = 0;
    }
}

/// A saved state length, from [`State::mark`].
#[derive(Clone)]
pub struct Mark {
    pos: usize,
    kv: Vec<usize>,
    conv: Vec<[u64; CONV_PATHS]>,
}

pub struct Model<'a> {
    g: &'a Gguf,
    cfg: Config,
    lora: Option<Lora>,
}

impl<'a> Model<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        validate(g)?;
        Ok(Self {
            g,
            cfg: Config::from_gguf(g)?,
            lora: None,
        })
    }

    /// Attach a draft LoRA adapter; it is only applied when [`Self::forward_opts`] asks for it.
    pub fn with_lora(mut self, lora: Lora) -> Self {
        self.lora = Some(lora);
        self
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    fn tensor(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let t = self.g.tensor(name)?;
        Ok((t, self.g.bytes(t)))
    }

    /// Matvec over a 2-D weight tensor; `rows` is `dims[0]`, `cols` is `dims[1]`.
    fn mat(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let (t, raw) = self.tensor(name)?;
        if t.dims.len() == 1 {
            // A 1-D query vector (residual query): no projection, just its weights.
            return Ok(bytemuck::cast_slice::<u8, f32>(raw).to_vec());
        }
        // ggml weights are stored [input, output]; mul_mat reads rows of `dims[0]` inputs.
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        let rb = t.ty.row_bytes(cols)?;
        ensure!(
            raw.len() >= rows * rb,
            "{name}: {} bytes for {rows} rows of {rb} bytes ({:?})",
            raw.len(),
            t.ty
        );
        Ok(matvec_gguf(t.ty, raw, rows, cols, x))
    }

    /// Add the draft adapter's delta for `target` to a projection output, if one is loaded.
    fn lora_apply(&self, layer: usize, target: Target, x: &[f32], y: &mut [f32]) {
        if let Some(lora) = &self.lora {
            lora.apply(layer, target, x, y);
        }
    }

    /// Read an F32 residual-query weight matrix as raw values (not a projection).
    fn query(&self, name: &str) -> Result<Vec<f32>> {
        let (_, raw) = self.tensor(name)?;
        Ok(bytemuck::cast_slice::<u8, f32>(raw).to_vec())
    }

    /// Read a 1-D F32 tensor (RMSNorm weights, biases) as a vector.
    fn f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let (_, raw) = self.tensor(name)?;
        Ok(bytemuck::cast_slice::<u8, f32>(raw).to_vec())
    }

    /// Per-expert output scale (`<weight>.scale`, one f32 per expert); empty when absent.
    fn expert_scale(&self, weight: &str) -> Result<Vec<f32>> {
        let name = format!("{}.scale", weight.trim_end_matches(".weight"));
        if self.g.tensors.contains_key(&name) {
            self.f32_vec(&name)
        } else {
            Ok(Vec::new())
        }
    }

    /// One expert's slice of a 3-D [rows, cols, experts] tensor.
    fn expert(&self, name: &str, e: usize) -> Result<(GgmlType, &[u8], usize, usize)> {
        let (t, raw) = self.tensor(name)?;
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        let rb = t.ty.row_bytes(cols)?;
        ensure!(
            raw.len() >= (e + 1) * rows * rb,
            "{name}: expert {e} out of bounds ({} bytes, need {})",
            raw.len(),
            (e + 1) * rows * rb
        );
        Ok((t.ty, &raw[e * rows * rb..(e + 1) * rows * rb], rows, cols))
    }

    fn convolve(
        &self,
        st: &mut State,
        slot: usize,
        cur: &[f32],
        weight_name: &str,
        dynamic: Option<&[f32]>,
        path: usize,
        heads: usize,
    ) -> Result<Vec<f32>> {
        let (_, raw) = self.tensor(weight_name)?;
        let channels = cur.len();
        let w: &[f32] = bytemuck::cast_slice(&raw[..self.cfg.conv * channels * 4]);
        let keep_undo = st.marks > 0;
        Ok(convolve(
            cur,
            w,
            dynamic,
            &mut st.conv[slot][path],
            heads,
            self.cfg.conv,
            keep_undo,
        ))
    }

    /// Relative-position bias: R projected onto the bias table, minus the sink logit.
    fn rel_bias(&self, layer_name: &str, r: &[f32], sinks: &[f32]) -> Result<Vec<f32>> {
        let (_, raw) = self.tensor(&format!("{layer_name}attn_rel_bias.weight"))?;
        let table: &[f32] = bytemuck::cast_slice(raw);
        let (rel_len, extent) = (self.cfg.rel_len, self.cfg.rel_extent);
        let heads = self.cfg.n_head;
        let mut out = vec![0.0f32; (extent + 1) * heads];
        for d in 0..=extent {
            for h in 0..heads {
                // ggml layout: table is (rel_len, extent) with rel_len contiguous, padded
                // with one zero row at distance `extent`; r is (rel_len, heads).
                let mut s = 0.0f32;
                if d < extent {
                    for i in 0..rel_len {
                        s += table[d * rel_len + i] * r[h * rel_len + i];
                    }
                }
                out[d * heads + h] = s - sinks[h];
            }
        }
        Ok(out)
    }

    fn dump_layer_tensor(name: &str, data: &[f32]) {
        let Ok(dir) = std::env::var("INKLING2_DUMP_LAYERS") else {
            return;
        };
        let path = format!("{dir}/rust_s0_{name}.bin");
        use std::io::Write;
        let mut f = std::fs::File::create(path).expect("create layer dump");
        for &v in data {
            writeln!(f, "{v:.7}").unwrap();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        st: &mut State,
        li: usize,
        ip: usize,
        slot: usize,
        x: &[f32],
        blocks: &mut Vec<Vec<f32>>,
        message: Option<(&[f32], usize)>,
        tau: f32,
        lora: bool,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let b = format!("blk.{li}.");
        let hidden = cfg.hidden;
        let is_swa = cfg.is_swa(ip);
        let n_kv_heads = cfg.n_head_kv;
        let inp_sa = x.to_vec();
        if st.pos == 5 && (slot == 5 || slot == 6) {
            Self::dump_layer_tensor(&format!("layerin_{slot}"), x);
        }

        // Attention inputs: residual stream, optionally mixed with earlier blocks and
        // merged with the previous pass's gated message.
        let mut inputs = vec![x.to_vec(); 3];
        let res_name = format!("{b}attn_res_query.weight");
        if self.g.tensors.contains_key(&res_name) {
            let q = self.query(&res_name)?;
            let nq = q.len() / hidden;
            let mixed = mix(blocks, x, &q, hidden, cfg.eps);
            if st.pos == 5 && (slot == 5 || slot == 6) {
                Self::dump_layer_tensor(&format!("mixed_{slot}"), &mixed);
                Self::dump_layer_tensor(&format!("nblocks_{slot}"), &[blocks.len() as f32]);
                for (bi, b) in blocks.iter().enumerate() {
                    Self::dump_layer_tensor(&format!("block{bi}_slot{slot}"), b);
                }
            }
            for (j, input) in inputs.iter_mut().enumerate() {
                let off = if is_swa {
                    0
                } else {
                    j.min(nq.saturating_sub(1))
                } * hidden;
                *input = mixed[off..off + hidden].to_vec();
            }
        }
        if let Some((msg, phys)) = message {
            for j in 0..3 {
                let base = format!("blk.{phys}.loop_{}_ctrl", ["q", "k", "v"][j]);
                let down: &[f32] =
                    bytemuck::cast_slice(self.tensor(&format!("{base}_down.weight"))?.1);
                let gain: &[f32] =
                    bytemuck::cast_slice(self.tensor(&format!("{base}_gain.weight"))?.1);
                let forget: &[f32] =
                    bytemuck::cast_slice(self.tensor(&format!("{base}_forget.weight"))?.1);
                let one = &msg[j * hidden..(j + 1) * hidden];
                inputs[j] = control(&inputs[j], one, down, gain, forget, cfg);
            }
        }
        let norm_name = if is_swa {
            format!("{b}attn_norm.weight")
        } else {
            format!("{b}attn_q_inp_norm.weight")
        };
        if is_swa && message.is_some() {
            let w = self.f32_vec(&norm_name)?;
            for input in &mut inputs {
                *input = rms_norm(input, &w, cfg.eps);
            }
        } else if is_swa {
            let w = self.f32_vec(&norm_name)?;
            inputs[0] = rms_norm(&inputs[0], &w, cfg.eps);
            inputs[1] = inputs[0].clone();
            inputs[2] = inputs[0].clone();
        } else {
            for (j, stream) in ["q", "k", "v"].iter().enumerate() {
                let w = self.f32_vec(&format!("{b}attn_{stream}_inp_norm.weight"))?;
                inputs[j] = rms_norm(&inputs[j], &w, cfg.eps);
            }
        }

        if st.pos == 5 && slot == 6 {
            Self::dump_layer_tensor("inputs0_slot6", &inputs[0]);
        }
        let mut q = self.mat(&format!("{b}attn_q.weight"), &inputs[0])?;
        let mut k = self.mat(&format!("{b}attn_k.weight"), &inputs[1])?;
        let mut v = self.mat(&format!("{b}attn_v.weight"), &inputs[2])?;
        let mut r = self.mat(&format!("{b}attn_rel.weight"), &inputs[0])?;
        if lora {
            self.lora_apply(li, Target::Q, &inputs[0], &mut q);
            self.lora_apply(li, Target::K, &inputs[1], &mut k);
            self.lora_apply(li, Target::V, &inputs[2], &mut v);
            self.lora_apply(li, Target::Rel, &inputs[0], &mut r);
        }

        let dynamic_k = if is_swa {
            None
        } else {
            Some(self.mat(&format!("{b}attn_k_conv_proj.weight"), &inputs[1])?)
        };
        let dynamic_v = if is_swa {
            None
        } else {
            Some(self.mat(&format!("{b}attn_v_conv_proj.weight"), &inputs[2])?)
        };
        k = self.convolve(
            st,
            slot,
            &k,
            &format!("{b}attn_k_conv.weight"),
            dynamic_k.as_deref(),
            0,
            n_kv_heads,
        )?;
        v = self.convolve(
            st,
            slot,
            &v,
            &format!("{b}attn_v_conv.weight"),
            dynamic_v.as_deref(),
            1,
            n_kv_heads,
        )?;

        let q_clip: &[f32] =
            bytemuck::cast_slice(self.tensor(&format!("{b}attn_q_clip.weight"))?.1);
        let r_clip: &[f32] =
            bytemuck::cast_slice(self.tensor(&format!("{b}attn_rel_clip.weight"))?.1);
        q = clip(&q, cfg.head_dim, Some(q_clip), cfg.qk_clip);
        k = clip(&k, cfg.head_dim, None, cfg.qk_clip);
        // Per-head RMS norm of V.
        for head in v.chunks_exact_mut(cfg.head_dim) {
            let s: f32 = head.iter().map(|x| x * x).sum::<f32>() / cfg.head_dim as f32;
            let scale = 1.0 / (s + cfg.eps).sqrt();
            for x in head {
                *x *= scale;
            }
        }
        r = clip(&r, cfg.rel_len, Some(r_clip), cfg.rel_clip);
        if !is_swa {
            for x in q.iter_mut().chain(r.iter_mut()) {
                *x *= tau;
            }
        }
        dump(&format!("Qcur-{slot}"), &q);
        dump(&format!("Kcur-{slot}"), &k);
        dump(&format!("Vcur-{slot}"), &v);
        dump(&format!("Rcur-{slot}"), &r);

        let sinks = self.mat(&format!("{b}attn_sink_proj.weight"), &inputs[0])?;
        let bias = self.rel_bias(&b, &r, &sinks)?;
        if st.pos == 5 {
            Self::dump_layer_tensor(&format!("kq_b_{slot}_pos{}", st.pos), &bias);
        }
        let kv = &mut st.kv[slot];
        kv.keys.push(k.clone());
        kv.values.push(v.clone());
        let start = kv.keys.len().saturating_sub(cfg.swa);
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let mut attn = vec![0.0f32; cfg.n_head * cfg.head_dim];
        for h in 0..cfg.n_head {
            let kh = h / (cfg.n_head / n_kv_heads);
            let qh = &q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            let mut scores = Vec::with_capacity(kv.keys.len() - start + 1);
            let mut vids = Vec::with_capacity(kv.keys.len() - start);
            for (kpos, (key, val)) in kv.keys[start..].iter().zip(&kv.values[start..]).enumerate() {
                let _ = kpos;
                let kk = &key[kh * cfg.head_dim..(kh + 1) * cfg.head_dim];
                let dot: f32 = qh.iter().zip(kk).map(|(a, b)| a * b).sum();
                let d = st.pos.saturating_sub(start + kpos);
                scores.push(dot * scale + bias[d.min(cfg.rel_extent) * cfg.n_head + h]);
                vids.push(val);
            }
            scores.push(0.0); // zero sink
            if slot == 0 && st.pos == 5 && h == 0 {
                Self::dump_layer_tensor("scores_h0_pos5", &scores);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let out = &mut attn[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            for (e, val) in exps.iter().zip(vids) {
                let w = e / sum;
                let vv = &val[kh * cfg.head_dim..(kh + 1) * cfg.head_dim];
                for (o, &x) in out.iter_mut().zip(vv) {
                    *o += w * x;
                }
            }
        }

        if st.pos == 5 {
            Self::dump_layer_tensor(&format!("kqv_out_{slot}_pos{}", st.pos), &attn);
        }
        let gate = self.mat(&format!("{b}attn_gate.weight"), &inputs[0])?;
        for (a, g) in attn.iter_mut().zip(gate) {
            *a *= 1.0 / (1.0 + (-g).exp());
        }
        let mut wo = self.mat(&format!("{b}attn_output.weight"), &attn)?;
        if lora {
            self.lora_apply(li, Target::O, &attn, &mut wo);
        }
        let mut cur = self.convolve(
            st,
            slot,
            &wo,
            &format!("{b}attn_post_conv.weight"),
            None,
            2,
            cfg.hidden,
        )?;
        dump(&format!("attn_out-{slot}"), &cur);

        if st.pos == 5 {
            Self::dump_layer_tensor(&format!("attn_out_{slot}"), &cur);
        }
        if ip % cfg.block == 0 {
            blocks.push(inp_sa);
        } else {
            for (c, &s) in cur.iter_mut().zip(&inp_sa) {
                *c += s;
            }
        }
        dump(&format!("ffn_inp-{slot}"), &cur);

        // MoE.
        let mut ffn_inp = cur.clone();
        let fq = self.mat(&format!("{b}ffn_res_query.weight"), &cur)?;
        cur = mix(blocks, &cur, &fq, hidden, cfg.eps);
        if let Some((msg, phys)) = message {
            let base = format!("blk.{phys}.loop_ffn_ctrl");
            let down: &[f32] = bytemuck::cast_slice(self.tensor(&format!("{base}_down.weight"))?.1);
            let gain: &[f32] = bytemuck::cast_slice(self.tensor(&format!("{base}_gain.weight"))?.1);
            let forget: &[f32] =
                bytemuck::cast_slice(self.tensor(&format!("{base}_forget.weight"))?.1);
            cur = control(&cur, &msg[3 * hidden..4 * hidden], down, gain, forget, cfg);
        }
        let norm: &[f32] = bytemuck::cast_slice(self.tensor(&format!("{b}ffn_norm.weight"))?.1);
        cur = rms_norm(&cur, norm, cfg.eps);

        let logits = self.mat(&format!("{b}ffn_gate_inp.weight"), &cur)?;
        if st.pos == 5 {
            Self::dump_layer_tensor(&format!("ffn_inp_{slot}"), &ffn_inp);
            Self::dump_layer_tensor(&format!("ffn_moe_logits_{slot}"), &logits);
        }
        let probs: Vec<f32> = logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect();
        let bias: &[f32] = bytemuck::cast_slice(self.tensor(&format!("{b}exp_probs_b.bias"))?.1);
        let selection: Vec<(f32, usize)> = probs
            .iter()
            .zip(bias)
            .enumerate()
            .map(|(e, (&p, &b))| (p + b, e))
            .collect();
        let mut selected: Vec<(f32, usize)> = selection;
        selected.sort_by(|a, b| b.0.total_cmp(&a.0));
        selected.truncate(cfg.n_expert_used);
        let expert_in = cur.clone();
        let wsum: f32 = selected.iter().map(|&(_, e)| probs[e]).sum::<f32>() + 1e-20;
        cur = vec![0.0f32; hidden];
        let gu_scale = self.expert_scale(&format!("{b}ffn_gate_up_exps.weight"))?;
        let dn_scale = self.expert_scale(&format!("{b}ffn_down_exps.weight"))?;
        let mut dump_acts = Vec::new();
        let mut dump_downs = Vec::new();
        for &(_, e) in &selected {
            let (gu_ty, gu, gu_rows, gu_cols) =
                self.expert(&format!("{b}ffn_gate_up_exps.weight"), e)?;
            let mut guv = matvec_gguf(gu_ty, gu, gu_rows, gu_cols, &expert_in);
            if !gu_scale.is_empty() {
                guv.iter_mut().for_each(|v| *v *= gu_scale[e]);
            }
            let ff = gu_rows / 2;
            let act: Vec<f32> = guv[..ff]
                .iter()
                .zip(&guv[ff..])
                .map(|(&gate, &up)| {
                    cfg.situ_beta * (gate / cfg.situ_beta).tanh() / (1.0 + (-gate).exp())
                        * cfg.situ_lb
                        * (up / cfg.situ_lb).tanh()
                })
                .collect();
            let (dn_ty, dn, dn_rows, dn_cols) =
                self.expert(&format!("{b}ffn_down_exps.weight"), e)?;
            let mut down = matvec_gguf(dn_ty, dn, dn_rows, dn_cols, &act);
            if !dn_scale.is_empty() {
                down.iter_mut().for_each(|v| *v *= dn_scale[e]);
            }
            if st.pos == 5 && slot == 5 {
                dump_acts.extend_from_slice(&act);
                dump_downs.extend_from_slice(&down);
            }
            let w = probs[e] / wsum * cfg.expert_scale;
            for (c, d) in cur.iter_mut().zip(down) {
                *c += w * d;
            }
        }
        if st.pos == 5 && slot == 5 {
            Self::dump_layer_tensor("moe_acts_5", &dump_acts);
            Self::dump_layer_tensor("moe_downs_5", &dump_downs);
            Self::dump_layer_tensor("ffn_moe_out_5", &cur);
        }
        let ffn_out = self.convolve(
            st,
            slot,
            &cur,
            &format!("{b}ffn_post_conv.weight"),
            None,
            3,
            hidden,
        )?;
        dump(&format!("ffn_out-{slot}"), &ffn_out);
        for (c, f) in ffn_inp.iter_mut().zip(&ffn_out) {
            *c += f;
        }
        dump(&format!("l_out-{slot}"), &ffn_inp);
        Ok(ffn_inp)
    }

    fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        let (t, raw) = self.tensor("token_embd.weight")?;
        let cols = t.dims[0] as usize;
        let rb = t.ty.row_bytes(cols)?;
        let mut out = vec![0.0f32; cols];
        crate::quant::dequant(
            t.ty,
            &raw[token as usize * rb..(token as usize + 1) * rb],
            &mut out,
        )?;
        Ok(out)
    }

    /// Run one token through the whole network, returning unpadded logits.
    pub fn forward(&self, st: &mut State, token: u32) -> Result<Vec<f32>> {
        self.forward_opts(st, token, self.cfg.loop_passes, false)
    }

    /// One token through the network with `loops` loop passes and, when `lora` is set, the
    /// draft adapter applied to the attention projections. The self-speculative draft runs
    /// `loops = 1` with the adapter; the verifier runs the checkpoint's loop count without it.
    pub fn forward_opts(
        &self,
        st: &mut State,
        token: u32,
        loops: usize,
        lora: bool,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        ensure!(
            (1..=cfg.loop_passes).contains(&loops),
            "loops {loops} must be in 1..={}",
            cfg.loop_passes
        );
        let pos = st.pos;
        let emb = self.embedding(token)?;
        let ln: &[f32] = bytemuck::cast_slice(self.tensor("token_embd_norm.weight")?.1);
        let mut cur = rms_norm(&emb, ln, cfg.eps);
        if pos == 5 {
            Self::dump_layer_tensor("embd", &emb);
            Self::dump_layer_tensor("norm", &cur);
        }

        let tau = 1.0 + cfg.log_alpha * (((pos + 1) / cfg.log_floor).max(1) as f32).ln();
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        for il in 0..cfg.loop_start {
            cur = self.layer(st, il, il, il, &cur, &mut blocks, None, tau, lora)?;
        }
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..loops {
            let (bank, bank_out) = if pass > 0 {
                (
                    blocks[prelude_blocks.len() + 1..].to_vec(),
                    Some(cur.clone()),
                )
            } else {
                (Vec::new(), None)
            };
            if pass > 0 {
                cur = prelude.clone();
                blocks = prelude_blocks.clone();
            }
            for ip in cfg.loop_start..cfg.loop_end {
                let phys = if pass == 0 {
                    ip
                } else {
                    cfg.n_layers
                        + (pass - 1) * (cfg.loop_end - cfg.loop_start)
                        + (ip - cfg.loop_start)
                };
                let msg = if pass > 0 {
                    let mq = self.query(&format!("blk.{ip}.loop_msg_query.weight"))?;
                    let merged = mix(&bank, bank_out.as_ref().unwrap(), &mq, cfg.hidden, cfg.eps);
                    Some((merged, ip))
                } else {
                    None
                };
                cur = self.layer(
                    st,
                    ip,
                    ip,
                    phys,
                    &cur,
                    &mut blocks,
                    msg.as_ref().map(|(m, p)| (m.as_slice(), *p)),
                    tau,
                    lora,
                )?;
            }
        }
        for il in cfg.loop_end..cfg.n_layers {
            cur = self.layer(st, il, il, il, &cur, &mut blocks, None, tau, lora)?;
        }
        let oq: &[f32] = bytemuck::cast_slice(self.tensor("output_res_query.weight")?.1);
        cur = mix(&blocks, &cur, oq, cfg.hidden, cfg.eps);
        let on: &[f32] = bytemuck::cast_slice(self.tensor("output_norm.weight")?.1);
        cur = rms_norm(&cur, on, cfg.eps);
        dump("result_norm", &cur);
        let logits = self.mat("output.weight", &cur)?;
        st.pos += 1;
        let out: Vec<f32> = logits
            .into_iter()
            .take(cfg.vocab_unpadded)
            .map(|v| {
                if cfg.softcap != 0.0 {
                    cfg.softcap * (v / cfg.softcap).tanh()
                } else {
                    v
                }
            })
            .collect();
        dump("result_output", &out);
        Ok(out)
    }

    /// Batched projection: one weight read, one dot per token. Returns one `rows` vector per
    /// token, with each dot summed in the same order as [`Self::mat`].
    fn mat_t(&self, name: &str, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let (t, raw) = self.tensor(name)?;
        ensure!(!xs.is_empty(), "mat_t: empty block");
        if t.dims.len() == 1 {
            // A 1-D query vector (residual query): no projection, just its weights.
            let w: Vec<f32> = bytemuck::cast_slice::<u8, f32>(raw).to_vec();
            return Ok(vec![w; xs.len()]);
        }
        ensure!(t.dims.len() == 2, "{name}: expected a matrix");
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        ensure!(
            xs.iter().all(|x| x.len() == cols),
            "{name}: token width {} != {cols}",
            xs[0].len()
        );
        let views: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        let flat = matvec_gguf_multi(t.ty, raw, rows, cols, &views);
        let n = xs.len();
        let mut out = vec![vec![0.0f32; rows]; n];
        for (t, row) in out.iter_mut().enumerate() {
            for (r, o) in row.iter_mut().enumerate() {
                *o = flat[r * n + t];
            }
        }
        Ok(out)
    }

    /// Run a block of tokens through the network in order, returning one logits vector per
    /// token. Dense projections are shared across the block (each weight row is read once and
    /// dotted with every token); attention, MoE, short conv and residual gating stay per token
    /// with the same arithmetic as [`Self::forward`], so row `t` equals `forward` run on the
    /// same prefix.
    pub fn forward_batch(&self, st: &mut State, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.forward_batch_opts(st, tokens, self.cfg.loop_passes, false)
    }

    /// [`Self::forward_batch`] with a loop-count override and optional draft adapter, the
    /// same knobs as [`Self::forward_opts`].
    pub fn forward_batch_opts(
        &self,
        st: &mut State,
        tokens: &[u32],
        loops: usize,
        lora: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.cfg;
        ensure!(
            (1..=cfg.loop_passes).contains(&loops),
            "loops {loops} must be in 1..={}",
            cfg.loop_passes
        );
        let t_count = tokens.len();
        ensure!(t_count > 0, "forward_batch: empty block");
        let pos = st.pos;
        let ln: &[f32] = bytemuck::cast_slice(self.tensor("token_embd_norm.weight")?.1);
        let mut cur = Vec::with_capacity(t_count);
        for &token in tokens {
            let emb = self.embedding(token)?;
            cur.push(rms_norm(&emb, ln, cfg.eps));
        }
        let taus: Vec<f32> = (0..t_count)
            .map(|t| {
                let p = pos + t;
                1.0 + cfg.log_alpha * (((p + 1) / cfg.log_floor).max(1) as f32).ln()
            })
            .collect();
        let mut blocks: Vec<Vec<Vec<f32>>> = vec![Vec::new(); t_count];
        let none: Vec<Option<Vec<f32>>> = vec![None; t_count];

        for il in 0..cfg.loop_start {
            cur = self.layer_multi(st, il, il, il, &cur, &mut blocks, &none, &taus, lora)?;
        }
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..loops {
            let mut bank: Vec<Vec<Vec<f32>>> = vec![Vec::new(); t_count];
            let mut bank_out: Vec<Vec<f32>> = vec![Vec::new(); t_count];
            if pass > 0 {
                for t in 0..t_count {
                    bank[t] = blocks[t][prelude_blocks[t].len() + 1..].to_vec();
                    bank_out[t] = cur[t].clone();
                    cur[t] = prelude[t].clone();
                    blocks[t] = prelude_blocks[t].clone();
                }
            }
            for ip in cfg.loop_start..cfg.loop_end {
                let phys = if pass == 0 {
                    ip
                } else {
                    cfg.n_layers
                        + (pass - 1) * (cfg.loop_end - cfg.loop_start)
                        + (ip - cfg.loop_start)
                };
                let mut msgs: Vec<Option<Vec<f32>>> = vec![None; t_count];
                if pass > 0 {
                    let mq = self.query(&format!("blk.{ip}.loop_msg_query.weight"))?;
                    for t in 0..t_count {
                        msgs[t] = Some(mix(&bank[t], &bank_out[t], &mq, cfg.hidden, cfg.eps));
                    }
                }
                cur = self.layer_multi(st, ip, ip, phys, &cur, &mut blocks, &msgs, &taus, lora)?;
            }
        }
        for il in cfg.loop_end..cfg.n_layers {
            cur = self.layer_multi(st, il, il, il, &cur, &mut blocks, &none, &taus, lora)?;
        }
        let oq: &[f32] = bytemuck::cast_slice(self.tensor("output_res_query.weight")?.1);
        let on: &[f32] = bytemuck::cast_slice(self.tensor("output_norm.weight")?.1);
        let mut out = Vec::with_capacity(t_count);
        for t in 0..t_count {
            let mixed = mix(&blocks[t], &cur[t], oq, cfg.hidden, cfg.eps);
            let normed = rms_norm(&mixed, on, cfg.eps);
            let logits = self.mat("output.weight", &normed)?;
            out.push(
                logits
                    .into_iter()
                    .take(cfg.vocab_unpadded)
                    .map(|v| {
                        if cfg.softcap != 0.0 {
                            cfg.softcap * (v / cfg.softcap).tanh()
                        } else {
                            v
                        }
                    })
                    .collect(),
            );
        }
        st.pos += t_count;
        Ok(out)
    }

    /// One layer application for a block of `t_count` tokens, causal within the block. The
    /// per-token arithmetic is the same as [`Self::layer`]; only the projections are shared.
    #[allow(clippy::too_many_arguments)]
    fn layer_multi(
        &self,
        st: &mut State,
        li: usize,
        ip: usize,
        slot: usize,
        xs: &[Vec<f32>],
        blocks: &mut [Vec<Vec<f32>>],
        msgs: &[Option<Vec<f32>>],
        taus: &[f32],
        lora: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.cfg;
        let b = format!("blk.{li}.");
        let hidden = cfg.hidden;
        let n = xs.len();
        let is_swa = cfg.is_swa(ip);
        let n_kv_heads = cfg.n_head_kv;
        let inp_sa: Vec<Vec<f32>> = xs.to_vec();

        // Attention inputs per token: residual stream mixed with earlier blocks, merged with
        // the previous pass's gated message, then normalized.
        let mut inputs: Vec<[Vec<f32>; 3]> = Vec::with_capacity(n);
        let res_name = format!("{b}attn_res_query.weight");
        let has_res = self.g.tensors.contains_key(&res_name);
        let res_q = if has_res {
            Some(self.query(&res_name)?)
        } else {
            None
        };
        for (t, x) in xs.iter().enumerate() {
            let mut inp = [x.clone(), x.clone(), x.clone()];
            if let Some(q) = &res_q {
                let nq = q.len() / hidden;
                let mixed = mix(&blocks[t], x, q, hidden, cfg.eps);
                for (j, input) in inp.iter_mut().enumerate() {
                    let off = if is_swa {
                        0
                    } else {
                        j.min(nq.saturating_sub(1))
                    } * hidden;
                    *input = mixed[off..off + hidden].to_vec();
                }
            }
            if let Some(msg) = &msgs[t] {
                for j in 0..3 {
                    let base = format!("blk.{ip}.loop_{}_ctrl", ["q", "k", "v"][j]);
                    let down: &[f32] =
                        bytemuck::cast_slice(self.tensor(&format!("{base}_down.weight"))?.1);
                    let gain: &[f32] =
                        bytemuck::cast_slice(self.tensor(&format!("{base}_gain.weight"))?.1);
                    let forget: &[f32] =
                        bytemuck::cast_slice(self.tensor(&format!("{base}_forget.weight"))?.1);
                    let one = &msg[j * hidden..(j + 1) * hidden];
                    inp[j] = control(&inp[j], one, down, gain, forget, cfg);
                }
            }
            let norm_name = if is_swa {
                format!("{b}attn_norm.weight")
            } else {
                format!("{b}attn_q_inp_norm.weight")
            };
            if is_swa && msgs[t].is_some() {
                let w = self.f32_vec(&norm_name)?;
                for input in &mut inp {
                    *input = rms_norm(input, &w, cfg.eps);
                }
            } else if is_swa {
                let w = self.f32_vec(&norm_name)?;
                let normed = rms_norm(&inp[0], &w, cfg.eps);
                inp = [normed.clone(), normed.clone(), normed];
            } else {
                for (j, stream) in ["q", "k", "v"].iter().enumerate() {
                    let w = self.f32_vec(&format!("{b}attn_{stream}_inp_norm.weight"))?;
                    inp[j] = rms_norm(&inp[j], &w, cfg.eps);
                }
            }
            inputs.push(inp);
        }

        let mut qs = self.mat_t(
            &format!("{b}attn_q.weight"),
            &inputs.iter().map(|i| i[0].clone()).collect::<Vec<_>>(),
        )?;
        let mut ks = self.mat_t(
            &format!("{b}attn_k.weight"),
            &inputs.iter().map(|i| i[1].clone()).collect::<Vec<_>>(),
        )?;
        let mut vs = self.mat_t(
            &format!("{b}attn_v.weight"),
            &inputs.iter().map(|i| i[2].clone()).collect::<Vec<_>>(),
        )?;
        let mut rs = self.mat_t(
            &format!("{b}attn_rel.weight"),
            &inputs.iter().map(|i| i[0].clone()).collect::<Vec<_>>(),
        )?;
        if lora {
            for t in 0..n {
                self.lora_apply(li, Target::Q, &inputs[t][0], &mut qs[t]);
                self.lora_apply(li, Target::K, &inputs[t][1], &mut ks[t]);
                self.lora_apply(li, Target::V, &inputs[t][2], &mut vs[t]);
                self.lora_apply(li, Target::Rel, &inputs[t][0], &mut rs[t]);
            }
        }

        let dyn_k: Vec<Option<Vec<f32>>> = if is_swa {
            vec![None; n]
        } else {
            let out = self.mat_t(
                &format!("{b}attn_k_conv_proj.weight"),
                &inputs.iter().map(|i| i[1].clone()).collect::<Vec<_>>(),
            )?;
            out.into_iter().map(Some).collect()
        };
        let dyn_v: Vec<Option<Vec<f32>>> = if is_swa {
            vec![None; n]
        } else {
            let out = self.mat_t(
                &format!("{b}attn_v_conv_proj.weight"),
                &inputs.iter().map(|i| i[2].clone()).collect::<Vec<_>>(),
            )?;
            out.into_iter().map(Some).collect()
        };
        let mut ks = ks;
        let mut vs = vs;
        for t in 0..n {
            ks[t] = self.convolve(
                st,
                slot,
                &ks[t],
                &format!("{b}attn_k_conv.weight"),
                dyn_k[t].as_deref(),
                0,
                n_kv_heads,
            )?;
            vs[t] = self.convolve(
                st,
                slot,
                &vs[t],
                &format!("{b}attn_v_conv.weight"),
                dyn_v[t].as_deref(),
                1,
                n_kv_heads,
            )?;
        }

        let q_clip: &[f32] =
            bytemuck::cast_slice(self.tensor(&format!("{b}attn_q_clip.weight"))?.1);
        let r_clip: &[f32] =
            bytemuck::cast_slice(self.tensor(&format!("{b}attn_rel_clip.weight"))?.1);
        let mut qs = qs;
        let mut rs = rs;
        for t in 0..n {
            qs[t] = clip(&qs[t], cfg.head_dim, Some(q_clip), cfg.qk_clip);
            ks[t] = clip(&ks[t], cfg.head_dim, None, cfg.qk_clip);
            for head in vs[t].chunks_exact_mut(cfg.head_dim) {
                let s: f32 = head.iter().map(|x| x * x).sum::<f32>() / cfg.head_dim as f32;
                let scale = 1.0 / (s + cfg.eps).sqrt();
                for x in head {
                    *x *= scale;
                }
            }
            rs[t] = clip(&rs[t], cfg.rel_len, Some(r_clip), cfg.rel_clip);
            if !is_swa {
                let tau = taus[t];
                for x in qs[t].iter_mut().chain(rs[t].iter_mut()) {
                    *x *= tau;
                }
            }
        }

        let sinks = self.mat_t(
            &format!("{b}attn_sink_proj.weight"),
            &inputs.iter().map(|i| i[0].clone()).collect::<Vec<_>>(),
        )?;
        let biases: Vec<Vec<f32>> = (0..n)
            .map(|t| self.rel_bias(&b, &rs[t], &sinks[t]))
            .collect::<Result<_>>()?;

        // Append the whole block, then attend causally within it.
        let base = st.kv[slot].keys.len();
        for (k, v) in ks.iter().zip(vs.iter()) {
            st.kv[slot].keys.push(k.clone());
            st.kv[slot].values.push(v.clone());
        }
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let mut attn = vec![vec![0.0f32; cfg.n_head * cfg.head_dim]; n];
        for t in 0..n {
            let pos_t = st.pos + t;
            let start = (base + t + 1).saturating_sub(cfg.swa);
            let kv = &st.kv[slot];
            for h in 0..cfg.n_head {
                let kh = h / (cfg.n_head / n_kv_heads);
                let qh = &qs[t][h * cfg.head_dim..(h + 1) * cfg.head_dim];
                let mut scores = Vec::with_capacity(base + t + 2 - start);
                let mut vids = Vec::with_capacity(base + t + 1 - start);
                for j in start..=base + t {
                    let kk = &kv.keys[j][kh * cfg.head_dim..(kh + 1) * cfg.head_dim];
                    let dot: f32 = qh.iter().zip(kk).map(|(a, b)| a * b).sum();
                    let d = pos_t.saturating_sub(j);
                    scores.push(dot * scale + biases[t][d.min(cfg.rel_extent) * cfg.n_head + h]);
                    vids.push(&kv.values[j]);
                }
                scores.push(0.0); // zero sink
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let out = &mut attn[t][h * cfg.head_dim..(h + 1) * cfg.head_dim];
                for (e, val) in exps.iter().zip(vids) {
                    let w = e / sum;
                    let vv = &val[kh * cfg.head_dim..(kh + 1) * cfg.head_dim];
                    for (o, &x) in out.iter_mut().zip(vv) {
                        *o += w * x;
                    }
                }
            }
        }

        let gates = self.mat_t(
            &format!("{b}attn_gate.weight"),
            &inputs.iter().map(|i| i[0].clone()).collect::<Vec<_>>(),
        )?;
        for t in 0..n {
            for (a, g) in attn[t].iter_mut().zip(&gates[t]) {
                *a *= 1.0 / (1.0 + (-g).exp());
            }
        }
        let mut wos = self.mat_t(&format!("{b}attn_output.weight"), &attn)?;
        if lora {
            for t in 0..n {
                self.lora_apply(li, Target::O, &attn[t], &mut wos[t]);
            }
        }
        let mut curs = Vec::with_capacity(n);
        for t in 0..n {
            let mut cur = self.convolve(
                st,
                slot,
                &wos[t],
                &format!("{b}attn_post_conv.weight"),
                None,
                2,
                hidden,
            )?;
            if ip % cfg.block == 0 {
                blocks[t].push(inp_sa[t].clone());
            } else {
                for (c, &s) in cur.iter_mut().zip(&inp_sa[t]) {
                    *c += s;
                }
            }
            curs.push(cur);
        }

        // MoE: route every token first, then run each selected expert once for all of its
        // tokens (one weight read per expert instead of one per token-expert pair). Each
        // token still accumulates its experts in rank order, so the result matches the
        // per-token path exactly.
        let fqs = self.mat_t(
            &format!("{b}ffn_res_query.weight"),
            &curs.iter().cloned().collect::<Vec<_>>(),
        )?;
        let mut normed = Vec::with_capacity(n);
        for t in 0..n {
            let mut cur = mix(&blocks[t], &curs[t], &fqs[t], hidden, cfg.eps);
            if let Some(msg) = &msgs[t] {
                let base = format!("blk.{ip}.loop_ffn_ctrl");
                let down: &[f32] =
                    bytemuck::cast_slice(self.tensor(&format!("{base}_down.weight"))?.1);
                let gain: &[f32] =
                    bytemuck::cast_slice(self.tensor(&format!("{base}_gain.weight"))?.1);
                let forget: &[f32] =
                    bytemuck::cast_slice(self.tensor(&format!("{base}_forget.weight"))?.1);
                cur = control(&cur, &msg[3 * hidden..4 * hidden], down, gain, forget, cfg);
            }
            let norm: &[f32] = bytemuck::cast_slice(self.tensor(&format!("{b}ffn_norm.weight"))?.1);
            normed.push(rms_norm(&cur, norm, cfg.eps));
        }
        let router = self.mat_t(&format!("{b}ffn_gate_inp.weight"), &normed)?;
        let bias: &[f32] = bytemuck::cast_slice(self.tensor(&format!("{b}exp_probs_b.bias"))?.1);
        let gu_scale = self.expert_scale(&format!("{b}ffn_gate_up_exps.weight"))?;
        let dn_scale = self.expert_scale(&format!("{b}ffn_down_exps.weight"))?;
        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut picks: Vec<Vec<(usize, usize)>> = vec![Vec::new(); cfg.n_experts]; // expert -> (token, rank)
        for (t, logits) in router.iter().enumerate() {
            let probs: Vec<f32> = logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect();
            let mut selected: Vec<(f32, usize)> = probs
                .iter()
                .zip(bias)
                .enumerate()
                .map(|(e, (&p, &b))| (p + b, e))
                .collect();
            selected.sort_by(|a, b| b.0.total_cmp(&a.0));
            selected.truncate(cfg.n_expert_used);
            let wsum: f32 = selected.iter().map(|&(_, e)| probs[e]).sum::<f32>() + 1e-20;
            for (rank, &(_, e)) in selected.iter().enumerate() {
                picks[e].push((t, rank));
            }
            weights.push(
                selected
                    .iter()
                    .map(|&(_, e)| probs[e] / wsum * cfg.expert_scale)
                    .collect(),
            );
        }
        let mut downs: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); cfg.n_expert_used]; n];
        for (e, group) in picks.iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let nt = group.len();
            let xs: Vec<&[f32]> = group.iter().map(|&(t, _)| normed[t].as_slice()).collect();
            let (gu_ty, gu, gu_rows, gu_cols) =
                self.expert(&format!("{b}ffn_gate_up_exps.weight"), e)?;
            let guf = matvec_gguf_multi(gu_ty, gu, gu_rows, gu_cols, &xs);
            let ff = gu_rows / 2;
            let acts: Vec<Vec<f32>> = (0..nt)
                .map(|j| {
                    (0..ff)
                        .map(|i| {
                            let mut gate = guf[i * nt + j];
                            let mut up = guf[(ff + i) * nt + j];
                            if !gu_scale.is_empty() {
                                gate *= gu_scale[e];
                                up *= gu_scale[e];
                            }
                            cfg.situ_beta * (gate / cfg.situ_beta).tanh() / (1.0 + (-gate).exp())
                                * cfg.situ_lb
                                * (up / cfg.situ_lb).tanh()
                        })
                        .collect()
                })
                .collect();
            let act_refs: Vec<&[f32]> = acts.iter().map(Vec::as_slice).collect();
            let (dn_ty, dn, dn_rows, dn_cols) =
                self.expert(&format!("{b}ffn_down_exps.weight"), e)?;
            let df = matvec_gguf_multi(dn_ty, dn, dn_rows, dn_cols, &act_refs);
            for (j, &(t, rank)) in group.iter().enumerate() {
                let mut down: Vec<f32> = (0..dn_rows).map(|r| df[r * nt + j]).collect();
                if !dn_scale.is_empty() {
                    down.iter_mut().for_each(|v| *v *= dn_scale[e]);
                }
                downs[t][rank] = down;
            }
        }
        for t in 0..n {
            let mut cur = vec![0.0f32; hidden];
            for (rank, w) in weights[t].iter().enumerate() {
                for (c, d) in cur.iter_mut().zip(&downs[t][rank]) {
                    *c += w * d;
                }
            }
            let ffn_out = self.convolve(
                st,
                slot,
                &cur,
                &format!("{b}ffn_post_conv.weight"),
                None,
                3,
                hidden,
            )?;
            let mut ffn_inp = curs[t].clone();
            for (c, f) in ffn_inp.iter_mut().zip(&ffn_out) {
                *c += f;
            }
            curs[t] = ffn_inp;
        }
        Ok(curs)
    }
}

/// Token-by-token generation with the shared sampler. Prefill and decode both run through
/// `forward`, so the reported decode rate includes all layer work.
pub fn generate(
    model: &Model,
    st: &mut State,
    prompt: &[u32],
    max_new: usize,
    temp: f32,
    mut on_token: impl FnMut(u32),
) -> Result<()> {
    let mut sampler = crate::sampler::Sampler::new(crate::sampler::Params {
        temperature: temp,
        top_k: if temp <= 0.0 { 1 } else { 20 },
        top_p: 0.95,
        seed: 0x5eed,
    });
    let mut logits = Vec::new();
    if !prompt.is_empty() {
        logits = model.forward_batch(st, prompt)?.pop().unwrap();
    }
    let debug = std::env::var_os("INKLING2_DEBUG").is_some();
    let dump = std::env::var("INKLING2_DUMP_LOGITS").ok();
    let mut dump_file = dump
        .as_ref()
        .map(|p| std::fs::File::create(p).expect("create INKLING2_DUMP_LOGITS file"));
    for step in 0..max_new {
        if let Some(f) = dump_file.as_mut() {
            use std::io::Write;
            writeln!(f, "STEP {step}").unwrap();
            for (i, &v) in logits.iter().enumerate() {
                writeln!(f, "{i} {v:.7}").unwrap();
            }
        }
        if debug {
            let mut top: Vec<(f32, usize)> = logits
                .iter()
                .copied()
                .enumerate()
                .map(|(i, v)| (v, i))
                .collect();
            top.sort_by(|a, b| b.0.total_cmp(&a.0));
            eprintln!(
                "STEP {step} TOP: {}",
                top[..8]
                    .iter()
                    .map(|(v, i)| format!("{i}:{v:.2}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
        let next = sampler.sample(&logits);
        if debug {
            eprint!("{next} ");
        }
        on_token(next);
        logits = model.forward(st, next)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn apex_balanced_inventory() {
        let path =
            Path::new("/mnt/models/inkling2-mini-apex-gguf/Inkling-2-Mini-APEX-Balanced.gguf");
        if !path.exists() {
            eprintln!("skipping: APEX GGUF not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        validate(&g).unwrap();
    }
}

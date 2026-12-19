//! Shortcut/latent MoE blocks (C4 owner): score-space router bias, normalized
//! sigmoid, top-10 of 512 experts, routed scale 3.16, latent up/down and one
//! shared expert.
//!
//! The numeric contract is `docs/kernel-specs.md` §7.7 (readings Q6-Q9, Q18):
//!
//! - the router computes `s = sigmoid(gate x)`, selects the top-10 by
//!   descending `s + router_biases` (ties: lower expert id) and weights the
//!   selection by `normalize(s[sel]) * routed_scale`: the bias drives the
//!   selection only, never the weights;
//! - the routed path projects to the latent width (`routed_expert_down_proj`),
//!   runs the selected experts (MXFP4 up and down, squared-ReLU between them),
//!   sums them weighted, RMS-norms with `routed_expert_norm` and projects back
//!   (`routed_expert_up_proj`) - the norm is applied exactly once, on the
//!   768-wide expert output;
//! - the shared expert is one FP8 block-scaled up/down pair added ungated with
//!   weight 1 (the router has exactly `n_experts` rows, no shared row);
//! - every squared-ReLU activation uses the model-wide tanh clamp at 16.
//!
//! Weights are stored in checkpoint encoding: f32 for the dense projections,
//! BF16 bits plus UE8M0 block scales for the shared expert, packed MXFP4 for the
//! routed experts. The quantization math itself lives in [`super::fp8`] and
//! [`super::mxfp4`]; this file only orchestrates it.
//!
//! The frozen `route(cfg, x)` signature carries no weight argument, so it is
//! the selection/weighting stage over a router score vector; [`MoeW::route`] is
//! the full router over the hidden state. Both share one selection core.

use anyhow::{Result, ensure};

use super::ffn::Fp8Proj;
use super::{NemoConfig, fp8, mxfp4};

/// Routed experts per token, fixed by the frozen `[_; 10]` return type.
pub const TOPK: usize = 10;

/// Tanh clamp scale of the squared-ReLU activation (`squared_relu_tanh_clamp_scale`, Q18).
const SRELU_CLAMP: f32 = 16.0;

/// 2^-14, the floor of the router weight denominator (as in `src/olala/moe.rs`):
/// only reached when every selected sigmoid underflows to zero.
const SUM_CLAMP: f32 = 6.103515625e-5;

/// One routed expert's MXFP4 weights.
///
/// `w1` is `[expert_hidden, expert_latent]` and `w2` is
/// `[expert_latent, expert_hidden]`, each packed two values per byte with one
/// E8M0 scale byte per 32 inputs (`docs/kernel-specs.md` §7.1).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ExpertW {
    /// Up projection packed weights `[expert_hidden, expert_latent / 2]`.
    pub w1: Vec<u8>,
    /// Up projection E8M0 scales `[expert_hidden, expert_latent / 32]`.
    pub s1: Vec<u8>,
    /// Down projection packed weights `[expert_latent, expert_hidden / 2]`.
    pub w2: Vec<u8>,
    /// Down projection E8M0 scales `[expert_latent, expert_hidden / 32]`.
    pub s2: Vec<u8>,
}

/// Shortcut/latent MoE weights for one block.
///
/// Shapes are relative to [`NemoConfig`]; every matrix is row-major
/// `[rows, cols]` with `out = W x`.
#[derive(Debug, Default, Clone)]
pub struct MoeW {
    /// `gate.weight`: `[n_experts, dim]` f32 router matrix.
    pub gate: Vec<f32>,
    /// `router_biases`: `[n_experts]`, added to the sigmoid scores for selection only.
    pub router_biases: Vec<f32>,
    /// `routed_expert_down_proj.weight`: `[expert_latent, dim]`.
    pub down: Vec<f32>,
    /// `routed_expert_norm.weight`: `[expert_latent]` RMSNorm before the up projection.
    pub routed_norm: Vec<f32>,
    /// `routed_expert_up_proj.weight`: `[dim, expert_latent]`.
    pub up: Vec<f32>,
    /// One MXFP4 expert per router row.
    pub experts: Vec<ExpertW>,
    /// `shared_experts.w1`: `[expert_hidden, dim]`.
    pub shared_w1: Fp8Proj,
    /// `shared_experts.w2`: `[dim, expert_hidden]`.
    pub shared_w2: Fp8Proj,
    /// `shortcut_moe_pre_norm.weight`: `[dim]` RMSNorm applied after the shortcut read.
    pub shortcut_pre_norm: Vec<f32>,
    /// `shortcut_moe_reader.read_logit`: `[wide_streams]`.
    pub shortcut_reader: Vec<f32>,
}

impl MoeW {
    /// The full router: `s = sigmoid(gate x)`, top-10 by `s + bias`, weights
    /// `normalize(s[sel]) * routed_scale`.
    pub fn route(&self, cfg: &NemoConfig, x: &[f32]) -> Result<([u32; TOPK], [f32; TOPK])> {
        let dim = cfg.dim;
        ensure!(
            dim > 0 && x.len() == dim,
            "nemochonk MoE: router input has {} values, expected dim {dim}",
            x.len()
        );
        let n = cfg.n_experts;
        expect_len("gate", self.gate.len(), n * dim)?;
        expect_len("router_biases", self.router_biases.len(), n)?;
        let mut scores = vec![0.0f32; n];
        crate::core::stage("moe.router", || {
            crate::core::for_each_row_mut(&mut scores, |e, s| {
                *s = sigmoid(dot(&self.gate[e * dim..(e + 1) * dim], x));
            });
        });
        let mut select = scores.clone();
        for (s, b) in select.iter_mut().zip(&self.router_biases) {
            *s += b;
        }
        select_and_weight(cfg, &select, &scores)
    }

    /// Reads the MoE input from wide-residual `streams` (`[wide_streams, dim]`):
    /// `p = sigmoid(shortcut_moe_reader)`, `h = sum_s p_s streams_s`, then
    /// `h = rmsnorm(h; shortcut_moe_pre_norm)`.
    ///
    /// `[reading]` (Q9): the reader selects the streams with the same sigmoid
    /// mix as every other wide-residual read (the factors are not normalized),
    /// and the pre-norm is an RMSNorm weight on the read result before the
    /// block. Writing the result back into the streams is the residual
    /// package's job.
    pub fn shortcut_input(&self, cfg: &NemoConfig, streams: &[f32]) -> Result<Vec<f32>> {
        let dim = cfg.dim;
        let ns = cfg.wide_streams;
        ensure!(
            dim > 0 && ns > 0,
            "nemochonk MoE: shortcut read needs dim and wide_streams, got {dim} and {ns}"
        );
        ensure!(
            streams.len() == ns * dim,
            "nemochonk MoE: shortcut streams have {} values, expected {ns}x{dim}",
            streams.len()
        );
        expect_len(
            "shortcut_moe_reader.read_logit",
            self.shortcut_reader.len(),
            ns,
        )?;
        expect_len("shortcut_moe_pre_norm", self.shortcut_pre_norm.len(), dim)?;

        let mut h = vec![0.0f32; dim];
        for (s, &z) in self.shortcut_reader.iter().enumerate() {
            let p = sigmoid(z);
            for (o, v) in h.iter_mut().zip(&streams[s * dim..(s + 1) * dim]) {
                *o += p * v;
            }
        }
        rms_norm(&h, &self.shortcut_pre_norm, cfg.norm_eps)
    }
}

/// Picks the routed experts from the router's sigmoid scores `x` (`[n_experts]`).
///
/// This is the bias-free selection stage: [`MoeW::route`] computes the scores,
/// selects on `s + bias` and calls the same core with the unbiased scores for
/// the weights. The array size fixes top-k at [`TOPK`], so
/// `cfg.experts_per_tok` must be 10.
pub fn route(cfg: &NemoConfig, x: &[f32]) -> Result<([u32; TOPK], [f32; TOPK])> {
    select_and_weight(cfg, x, x)
}

/// One MoE block applied to `x` (`[dim]`): the routed experts and the shared
/// expert both read it (the MTP MoE, which has no shortcut stream).
pub fn forward(cfg: &NemoConfig, w: &MoeW, x: &[f32]) -> Result<Vec<f32>> {
    forward_split(cfg, w, x, x)
}

/// One MoE block with the routed experts reading `routed` and the shared
/// expert reading `shared` (`[dim]` each).
///
/// `[reading]` (Q9): the decoder feeds the routed path the shortcut stream and
/// the shared expert the post-attention FFN stream (`shared_experts(ffn_input)`
/// in the reference); the MTP block has no shortcut, so [`forward`] passes the
/// same normed input to both.
pub fn forward_split(
    cfg: &NemoConfig,
    w: &MoeW,
    routed: &[f32],
    shared: &[f32],
) -> Result<Vec<f32>> {
    let dim = cfg.dim;
    let latent = cfg.expert_latent;
    ensure!(dim > 0, "nemochonk MoE: dim must be non-zero");
    for (name, x) in [("routed", routed), ("shared", shared)] {
        ensure!(
            x.len() == dim,
            "nemochonk MoE: {name} input has {} values, expected {dim}",
            x.len()
        );
    }
    check_moe(cfg, w)?;

    let (ids, weights) = w.route(cfg, routed)?;
    let mut xl = vec![0.0f32; latent];
    matvec(&w.down, dim, routed, &mut xl);
    let mut y = expert_mix(cfg, w, &ids, &weights, &xl)?;
    let sy = shared_expert(cfg, w, shared)?;
    for (o, v) in y.iter_mut().zip(&sy) {
        *o += v;
    }
    Ok(y)
}

/// Shape contract shared by the single-token and grouped MoE forwards.
fn check_moe(cfg: &NemoConfig, w: &MoeW) -> Result<()> {
    let dim = cfg.dim;
    let n = cfg.n_experts;
    let hidden = cfg.expert_hidden;
    let latent = cfg.expert_latent;
    ensure!(
        hidden > 0 && latent > 0,
        "nemochonk MoE: expert width and latent width must be non-zero"
    );
    ensure!(
        hidden.is_multiple_of(fp8::BLOCK) && latent.is_multiple_of(fp8::BLOCK),
        "nemochonk MoE: expert widths {hidden}/{latent} must be multiples of {}",
        fp8::BLOCK
    );
    ensure!(
        dim.is_multiple_of(fp8::BLOCK),
        "nemochonk MoE: dim {dim} must be a multiple of {} for the shared expert",
        fp8::BLOCK
    );
    ensure!(
        cfg.n_shared_experts == 1,
        "nemochonk MoE: expected exactly one shared expert, config has {}",
        cfg.n_shared_experts
    );

    expect_len("routed_expert_down_proj", w.down.len(), latent * dim)?;
    expect_len("routed_expert_norm", w.routed_norm.len(), latent)?;
    expect_len("routed_expert_up_proj", w.up.len(), dim * latent)?;
    ensure!(
        w.experts.len() == n,
        "nemochonk MoE: {} expert tensors for {n} router rows",
        w.experts.len()
    );
    for (e, ex) in w.experts.iter().enumerate() {
        ensure!(
            ex.w1.len() == hidden * latent / 2
                && ex.s1.len() == hidden * latent / 32
                && ex.w2.len() == latent * hidden / 2
                && ex.s2.len() == latent * hidden / 32,
            "nemochonk MoE: expert {e} has ({}, {}, {}, {}) MXFP4 values, expected ({}, {}, {}, {})",
            ex.w1.len(),
            ex.s1.len(),
            ex.w2.len(),
            ex.s2.len(),
            hidden * latent / 2,
            hidden * latent / 32,
            latent * hidden / 2,
            latent * hidden / 32
        );
    }
    expect_len("shared_experts.w1", w.shared_w1.weights_len(), hidden * dim)?;
    expect_len(
        "shared_experts.w1.qscale_weight",
        w.shared_w1.scales_len(),
        hidden * (dim / fp8::BLOCK),
    )?;
    expect_len("shared_experts.w2", w.shared_w2.weights_len(), dim * hidden)?;
    expect_len(
        "shared_experts.w2.qscale_weight",
        w.shared_w2.scales_len(),
        dim * (hidden / fp8::BLOCK),
    )?;
    Ok(())
}

/// [`crate::cpu_moe::QuantX::from_f32`] across the pool. Every 32-value block
/// is quantized independently (its own max, scale, codes and sum), so chunks
/// fill disjoint output ranges with arithmetic identical to the serial path.
fn quantize_par(x: &[f32]) -> crate::cpu_moe::QuantX {
    /// 32-value blocks per parallel unit.
    const BLOCKS: usize = 32;
    debug_assert_eq!(x.len() % 32, 0);
    let nb = x.len() / 32;
    let mut q = crate::cpu_moe::QuantX {
        qs: vec![0; x.len()],
        qs_q8: vec![0; x.len()],
        d: vec![0.0; nb],
        bsum: vec![0.0; nb],
    };
    // Disjoint mutable slices of the four outputs, one tuple per chunk: the
    // tuples are the dispatch's rows, so no raw pointers are needed.
    let crate::cpu_moe::QuantX { qs, qs_q8, d, bsum } = &mut q;
    let (mut qs, mut q8, mut d, mut bs) = (
        qs.as_mut_slice(),
        qs_q8.as_mut_slice(),
        d.as_mut_slice(),
        bsum.as_mut_slice(),
    );
    let mut chunks = Vec::with_capacity(nb.div_ceil(BLOCKS));
    while !qs.is_empty() {
        let blocks = (qs.len() / 32).min(BLOCKS);
        let (a, qs_rest) = qs.split_at_mut(blocks * 32);
        let (b, q8_rest) = q8.split_at_mut(blocks * 32);
        let (c, d_rest) = d.split_at_mut(blocks);
        let (e, bs_rest) = bs.split_at_mut(blocks);
        chunks.push((a, b, c, e));
        qs = qs_rest;
        q8 = q8_rest;
        d = d_rest;
        bs = bs_rest;
    }
    crate::core::for_each_chunk_mut(&mut chunks[..], 1, |ci, chunk| {
        let (qsc, q8c, dc, bsc) = &mut chunk[0];
        let xc = &x[ci * BLOCKS * 32..][..qsc.len()];
        crate::vec::backend().quantize_into(xc, qsc, dc, bsc);
        for (bi, x32) in xc.chunks_exact(32).enumerate() {
            let inv = if dc[bi] > 0.0 { 1.0 / dc[bi] } else { 0.0 };
            for (o, &v) in q8c[bi * 32..(bi + 1) * 32].iter_mut().zip(x32) {
                *o = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
        }
    });
    q
}

/// Expert-major order of the 4-row groups of a routed stage: every token's
/// rows for one expert are adjacent, so the expert's weights are fetched once
/// per group instead of once per selecting token. Entry `c` is the row start
/// of the group the dispatch's chunk `c` handles.
fn expert_major_order(selected: &[Vec<(usize, f32)>], off: &[usize], width: usize) -> Vec<u32> {
    let n_experts = selected
        .iter()
        .flatten()
        .map(|&(e, _)| e)
        .max()
        .map_or(0, |e| e + 1);
    let mut pairs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_experts];
    for (t, sel) in selected.iter().enumerate() {
        for (k, &(e, _)) in sel.iter().enumerate() {
            pairs[e].push((t, k));
        }
    }
    let mut order = Vec::with_capacity(off[selected.len()] / 4);
    for ps in &pairs {
        if ps.is_empty() {
            continue;
        }
        for r in (0..width).step_by(4) {
            for &(t, k) in ps {
                order.push((off[t] + k * width + r) as u32);
            }
        }
    }
    order
}

/// `(token, expert slot, row block)` of a routed row-group start.
fn decode_group(off: &[usize], width: usize, idx: usize) -> (usize, usize, usize) {
    let t = off.partition_point(|&o| o <= idx) - 1;
    let local = idx - off[t];
    (t, local / width, local % width)
}

/// Chunk ranges of a routed stage's expert-major order, one per participant,
/// split by routed-token cost instead of chunk count: an expert's cost is its
/// token count times its weight bytes (equal across experts), so ranges are
/// equal in work and each stays contiguous in memory.
fn cost_ranges(selected: &[Vec<(usize, f32)>], width: usize) -> Vec<(u32, u32)> {
    let n_experts = selected
        .iter()
        .flatten()
        .map(|&(e, _)| e)
        .max()
        .map_or(0, |e| e + 1);
    let mut tokens = vec![0u64; n_experts];
    for sel in selected {
        for &(e, _) in sel {
            tokens[e] += 1;
        }
    }
    let entries: u64 = tokens.iter().map(|&c| c * (width as u64 / 4)).sum();
    let chunks = entries.div_ceil(4);
    let parts = crate::core::width().max(1);
    let target = entries as f64 / parts as f64;
    let mut bounds: Vec<u32> = Vec::with_capacity(parts);
    let mut acc = 0u64;
    let mut next = target;
    for &c in &tokens {
        acc += c * (width as u64 / 4);
        if acc as f64 >= next && bounds.len() + 1 < parts {
            bounds.push((acc as usize).div_ceil(4) as u32);
            next += target;
        }
    }
    let mut ranges = Vec::with_capacity(bounds.len() + 1);
    let mut prev = 0u32;
    for b in bounds {
        ranges.push((prev, b.max(prev)));
        prev = b;
    }
    ranges.push((prev, chunks as u32));
    ranges
}

/// Output base shared by a permuted dispatch: `order` is a bijection over
/// disjoint row groups, so each participant owns the range it writes.
struct OutRows {
    ptr: *mut f32,
}

// SAFETY: expert_major_order visits every row group exactly once, and a group
// is only handled by the participant that the partition gave it to.
unsafe impl Sync for OutRows {}

impl OutRows {
    /// The 4-row group at `idx`.
    ///
    /// # Safety
    /// `idx` must be a group the caller owns for the whole dispatch.
    unsafe fn rows(&self, idx: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(idx), 4) }
    }
}

/// `T` tokens through one MoE block: the router, the selected experts and every
/// shared projection run as one flat task space per stage, and each token keeps
/// its own accumulator order.
pub fn forward_split_batch<const T: usize>(
    cfg: &NemoConfig,
    w: &MoeW,
    routeds: &[&[f32]; T],
    shareds: &[&[f32]; T],
) -> Result<[Vec<f32>; T]> {
    let dim = cfg.dim;
    let hidden = cfg.expert_hidden;
    let latent = cfg.expert_latent;
    for (i, x) in routeds.iter().enumerate() {
        ensure!(
            x.len() == dim,
            "nemochonk MoE: routed[{i}] input has {} values, expected {dim}",
            x.len()
        );
    }
    for (i, x) in shareds.iter().enumerate() {
        ensure!(
            x.len() == dim,
            "nemochonk MoE: shared[{i}] input has {} values, expected {dim}",
            x.len()
        );
    }
    check_moe(cfg, w)?;

    // Router: one region for every expert row against every token.
    let scores = router_scores(cfg, w, routeds);
    let mut routes: Vec<([u32; TOPK], [f32; TOPK])> = Vec::with_capacity(T);
    for score in &scores {
        let mut select = score.clone();
        for (s, b) in select.iter_mut().zip(&w.router_biases) {
            *s += b;
        }
        routes.push(crate::core::stage("moe.select", || {
            select_and_weight(cfg, &select, score)
        })?);
    }
    let selected: Vec<Vec<(usize, f32)>> = routes
        .iter()
        .map(|(ids, weights)| {
            (0..TOPK)
                .filter(|&k| weights[k] != 0.0)
                .map(|k| (ids[k] as usize, weights[k]))
                .collect()
        })
        .collect();

    // Latent down projection, shared across tokens.
    let xls = matvec_tokens(&w.down, dim, routeds);

    // Routed experts: one flat (token, expert, row) space for the up stage.
    let up_off = offsets(selected.iter().map(|s| s.len() * hidden));
    let q8 = mxfp4::expert_q8_enabled();
    let qx_up: Vec<crate::cpu_moe::QuantX> = if q8 {
        crate::core::stage("moe.quant", || {
            xls.iter()
                .map(|x| crate::cpu_moe::QuantX::from_f32(x))
                .collect()
        })
    } else {
        Vec::new()
    };
    let mut hiddens = vec![0.0f32; up_off[T]];
    let mut order = expert_major_order(&selected, &up_off, hidden);
    let up_out = OutRows {
        ptr: hiddens.as_mut_ptr(),
    };
    let (wb_up, sb_up) = (latent / 2, latent / 32);
    let mut ranges = cost_ranges(&selected, hidden);
    let order_ref = &order[..];
    let process = |chunk: &[u32]| {
        {
            let mut i = 0;
            while i < chunk.len() {
                let (t0, k0, r0) = decode_group(&up_off, hidden, chunk[i] as usize);
                let e = selected[t0][k0].0;
                let mut j = i + 1;
                while j < chunk.len() {
                    let (t, k, r) = decode_group(&up_off, hidden, chunk[j] as usize);
                    if r != r0 || selected[t][k].0 != e {
                        break;
                    }
                    j += 1;
                }
                if q8 && j - i == 4 {
                    // One weight decode for four tokens of this expert.
                    let qs: [&[i8]; 4] = std::array::from_fn(|x| {
                        qx_up[decode_group(&up_off, hidden, chunk[i + x] as usize).0]
                            .qs_q8
                            .as_slice()
                    });
                    let ds: [&[f32]; 4] = std::array::from_fn(|x| {
                        qx_up[decode_group(&up_off, hidden, chunk[i + x] as usize).0]
                            .d
                            .as_slice()
                    });
                    let ex = &w.experts[e];
                    let mut res = mxfp4::mxfp4_q8_dot4_quad(
                        &ex.w1[r0 * wb_up..],
                        &ex.s1[r0 * sb_up..],
                        qs,
                        ds,
                        latent,
                    );
                    for (x, row) in res.iter_mut().enumerate() {
                        for v in row.iter_mut() {
                            *v = srelu(*v);
                        }
                        // SAFETY: each order entry is dispatched once.
                        unsafe { up_out.rows(chunk[i + x] as usize) }.copy_from_slice(row);
                    }
                } else {
                    for &idx in &chunk[i..j] {
                        let idx = idx as usize;
                        let (t, k, r) = decode_group(&up_off, hidden, idx);
                        expert_up(
                            cfg,
                            &w.experts[selected[t][k].0],
                            &xls[t],
                            r,
                            // SAFETY: `order` is a bijection over the 4-row
                            // groups of `hiddens`, dispatched exactly once.
                            unsafe { up_out.rows(idx) },
                            qx_up.get(t).map(|q| (q.qs_q8.as_slice(), q.d.as_slice())),
                        );
                    }
                }
                i = j;
            }
        }
    };
    crate::core::stage("moe.expert_up", || {
        crate::core::for_each_row_mut(&mut ranges, |_, r| {
            for c in r.0..r.1 {
                process(&order_ref[c as usize * 4..][..4]);
            }
        });
    });
    let down_off = offsets(selected.iter().map(|s| s.len() * latent));
    let qx_down = q8.then(|| crate::core::stage("moe.quant", || quantize_par(&hiddens)));
    let mut outs = vec![0.0f32; down_off[T]];
    let mut order = expert_major_order(&selected, &down_off, latent);
    let down_out = OutRows {
        ptr: outs.as_mut_ptr(),
    };
    let (wb_down, sb_down) = (hidden / 2, hidden / 32);
    let mut ranges = cost_ranges(&selected, latent);
    let order_ref = &order[..];
    let process = |chunk: &[u32]| {
        {
            let mut i = 0;
            while i < chunk.len() {
                let (t0, k0, r0) = decode_group(&down_off, latent, chunk[i] as usize);
                let e = selected[t0][k0].0;
                let mut j = i + 1;
                while j < chunk.len() {
                    let (t, k, r) = decode_group(&down_off, latent, chunk[j] as usize);
                    if r != r0 || selected[t][k].0 != e {
                        break;
                    }
                    j += 1;
                }
                if let (Some(q), 4) = (qx_down.as_ref(), j - i) {
                    // One weight decode for four tokens of this expert.
                    let mut qs: [&[i8]; 4] = [&[]; 4];
                    let mut ds: [&[f32]; 4] = [&[]; 4];
                    for x in 0..4 {
                        let (t, k, _) = decode_group(&down_off, latent, chunk[i + x] as usize);
                        let start = up_off[t] + k * hidden;
                        qs[x] = &q.qs_q8[start..];
                        ds[x] = &q.d[start / 32..];
                    }
                    let ex = &w.experts[e];
                    let res = mxfp4::mxfp4_q8_dot4_quad(
                        &ex.w2[r0 * wb_down..],
                        &ex.s2[r0 * sb_down..],
                        qs,
                        ds,
                        hidden,
                    );
                    for (x, row) in res.iter().enumerate() {
                        // SAFETY: each order entry is dispatched once.
                        unsafe { down_out.rows(chunk[i + x] as usize) }.copy_from_slice(row);
                    }
                } else {
                    for &idx in &chunk[i..j] {
                        let idx = idx as usize;
                        let (t, k, r) = decode_group(&down_off, latent, idx);
                        let start = up_off[t] + k * hidden;
                        expert_down(
                            cfg,
                            &w.experts[selected[t][k].0],
                            &hiddens[start..][..hidden],
                            r,
                            // SAFETY: `order` is a bijection over the 4-row
                            // groups of `outs`, dispatched exactly once.
                            unsafe { down_out.rows(idx) },
                            qx_down
                                .as_ref()
                                .map(|q| (&q.qs_q8[start..], &q.d[start / 32..])),
                        );
                    }
                }
                i = j;
            }
        }
    };
    crate::core::stage("moe.expert_down", || {
        crate::core::for_each_row_mut(&mut ranges, |_, r| {
            for c in r.0..r.1 {
                process(&order_ref[c as usize * 4..][..4]);
            }
        });
    });
    let yrs: Vec<Vec<f32>> = crate::core::stage("moe.combine", || {
        (0..T)
            .map(|t| {
                let mut routed = vec![0.0f32; latent];
                for (k, (_, weight)) in selected[t].iter().enumerate() {
                    for (o, v) in routed
                        .iter_mut()
                        .zip(&outs[down_off[t] + k * latent..][..latent])
                    {
                        *o += weight * v;
                    }
                }
                rms_norm(&routed, &w.routed_norm, cfg.norm_eps)
            })
            .collect::<Result<_>>()
    })?;
    let yrefs: [&[f32]; T] = std::array::from_fn(|t| yrs[t].as_slice());
    let mut ys = matvec_tokens(&w.up, latent, &yrefs);

    let mut shs = crate::core::stage("moe.shared.w1", || {
        w.shared_w1.matvec_tokens(hidden, dim, shareds)
    })?;
    crate::core::stage("moe.srelu", || {
        crate::core::for_each_row_mut(&mut shs, |_, sh| {
            for v in sh.iter_mut() {
                *v = srelu(*v);
            }
        });
    });
    let refs: [&[f32]; T] = std::array::from_fn(|t| shs[t].as_slice());
    let sys = crate::core::stage("moe.shared.w2", || {
        w.shared_w2.matvec_tokens(dim, hidden, &refs)
    })?;
    for (y, sy) in ys.iter_mut().zip(&sys) {
        for (o, v) in y.iter_mut().zip(sy) {
            *o += v;
        }
    }
    Ok(ys)
}

/// Exclusive prefix sums of `lens` plus the total.
fn offsets(lens: impl Iterator<Item = usize> + Clone) -> Vec<usize> {
    let mut v: Vec<usize> = lens.clone().collect();
    let mut sum = 0;
    for x in &mut v {
        let cur = *x;
        *x = sum;
        sum += cur;
    }
    v.push(sum);
    v
}

/// Router sigmoid scores `[T][n_experts]`, one region over the gate rows.
fn router_scores<const T: usize>(cfg: &NemoConfig, w: &MoeW, xs: &[&[f32]; T]) -> [Vec<f32>; T] {
    let n = cfg.n_experts;
    let dim = cfg.dim;
    let mut out = vec![[0.0f32; T]; n];
    crate::core::stage("moe.router", || {
        crate::core::for_each_row_mut(&mut out, |e, o| {
            let row = &w.gate[e * dim..(e + 1) * dim];
            let mut a = [0.0f32; T];
            for (j, &wj) in row.iter().enumerate() {
                for (t, x) in xs.iter().enumerate() {
                    a[t] += wj * x[j];
                }
            }
            for v in a.iter_mut() {
                *v = sigmoid(*v);
            }
            *o = a;
        });
    });
    std::array::from_fn(|t| out.iter().map(|a| a[t]).collect())
}

/// The routed half of a MoE block from the latent input `xl`: every selected
/// expert, the weighted sum in selection order, the routed norm and the up
/// projection.
fn expert_mix(
    cfg: &NemoConfig,
    w: &MoeW,
    ids: &[u32; TOPK],
    weights: &[f32; TOPK],
    xl: &[f32],
) -> Result<Vec<f32>> {
    let dim = cfg.dim;
    let hidden = cfg.expert_hidden;
    let latent = cfg.expert_latent;
    // One flat task per (expert, row) so all threads share the work: the
    // weighted sum below stays in selection order, which keeps it bit-identical
    // to running the experts one after another.
    let selected: Vec<(usize, f32)> = (0..TOPK)
        .filter(|&k| weights[k] != 0.0)
        .map(|k| (ids[k] as usize, weights[k]))
        .collect();
    // Flat (expert, row) space: hidden and latent are multiples of the FP8
    // block, so a four-row chunk never crosses an expert.
    let q8 = mxfp4::expert_q8_enabled();
    let qx_up = q8.then(|| crate::cpu_moe::QuantX::from_f32(xl));
    let mut hiddens = vec![0.0f32; selected.len() * hidden];
    crate::core::stage("moe.expert_up", || {
        crate::core::for_each_chunk_mut(&mut hiddens, 4, |g, out| {
            let idx = g * 4;
            let e = &w.experts[selected[idx / hidden].0];
            expert_up(
                cfg,
                e,
                xl,
                idx % hidden,
                out,
                qx_up.as_ref().map(|q| (q.qs_q8.as_slice(), q.d.as_slice())),
            );
        });
    });
    // The Q8 scales are per 32-value block, so one quantization of the whole
    // flat hidden buffer equals quantizing each expert's slice separately.
    let qx_down =
        q8.then(|| crate::core::stage("moe.quant", || crate::cpu_moe::QuantX::from_f32(&hiddens)));
    let mut outs = vec![0.0f32; selected.len() * latent];
    crate::core::stage("moe.expert_down", || {
        crate::core::for_each_chunk_mut(&mut outs, 4, |g, out| {
            let idx = g * 4;
            let (k, r) = (idx / latent, idx % latent);
            let e = &w.experts[selected[k].0];
            let start = k * hidden;
            expert_down(
                cfg,
                e,
                &hiddens[start..][..hidden],
                r,
                out,
                qx_down
                    .as_ref()
                    .map(|q| (&q.qs_q8[start..], &q.d[start / 32..])),
            );
        });
    });
    let mut routed = vec![0.0f32; latent];
    crate::core::stage("moe.combine", || {
        for (k, (_, weight)) in selected.iter().enumerate() {
            for (o, v) in routed.iter_mut().zip(&outs[k * latent..(k + 1) * latent]) {
                *o += weight * v;
            }
        }
    });

    let yr = rms_norm(&routed, &w.routed_norm, cfg.norm_eps)?;
    let mut y = vec![0.0f32; dim];
    matvec(&w.up, latent, &yr, &mut y);
    Ok(y)
}

/// The shared expert: one FP8 block-scaled up/down pair, ungated.
fn shared_expert(cfg: &NemoConfig, w: &MoeW, shared: &[f32]) -> Result<Vec<f32>> {
    let dim = cfg.dim;
    let hidden = cfg.expert_hidden;
    let mut sh = vec![0.0f32; hidden];
    w.shared_w1.matvec(hidden, dim, shared, &mut sh)?;
    for v in &mut sh {
        *v = srelu(*v);
    }
    let mut sy = vec![0.0f32; dim];
    w.shared_w2.matvec(dim, hidden, &sh, &mut sy)?;
    Ok(sy)
}

/// `T` independent matvecs over one matrix, one ascending accumulator per
/// token, sharing each weight load.
fn matvec_tokens<const T: usize>(w: &[f32], cols: usize, xs: &[&[f32]; T]) -> [Vec<f32>; T] {
    let rows = w.len() / cols;
    let mut out = vec![[0.0f32; T]; rows];
    crate::core::stage("moe.matvec.tok", || {
        crate::core::for_each_row_mut(&mut out, |r, o| {
            let row = &w[r * cols..(r + 1) * cols];
            let mut a = [0.0f32; T];
            for (j, &wj) in row.iter().enumerate() {
                for (t, x) in xs.iter().enumerate() {
                    a[t] += wj * x[j];
                }
            }
            *o = a;
        });
    });
    std::array::from_fn(|t| out.iter().map(|a| a[t]).collect())
}

/// Four rows of one MXFP4 expert's up projection, starting at row `r0`:
/// `h[r0..r0 + 4] = w1 @ xl`. `out.len()` may be shorter at the tail.
fn expert_up(
    cfg: &NemoConfig,
    e: &ExpertW,
    xl: &[f32],
    r0: usize,
    out: &mut [f32],
    q8: Option<(&[i8], &[f32])>,
) {
    let wb = cfg.expert_latent / 2;
    let sb = cfg.expert_latent / 32;
    if let Some((qs, ds)) = q8 {
        out.copy_from_slice(&mxfp4::mxfp4_q8_dot4(
            &e.w1[r0 * wb..],
            &e.s1[r0 * sb..],
            qs,
            ds,
            cfg.expert_latent,
        ));
        for v in out.iter_mut() {
            *v = srelu(*v);
        }
        return;
    }
    if out.len() == 4 {
        let w = [
            &e.w1[r0 * wb..][..wb],
            &e.w1[(r0 + 1) * wb..][..wb],
            &e.w1[(r0 + 2) * wb..][..wb],
            &e.w1[(r0 + 3) * wb..][..wb],
        ];
        let s = [
            &e.s1[r0 * sb..][..sb],
            &e.s1[(r0 + 1) * sb..][..sb],
            &e.s1[(r0 + 2) * sb..][..sb],
            &e.s1[(r0 + 3) * sb..][..sb],
        ];
        out.copy_from_slice(&mxfp4::mxfp4_hf_dot4(w, s, xl));
    } else {
        for (i, o) in out.iter_mut().enumerate() {
            let r = r0 + i;
            *o = mxfp4::mxfp4_hf_dot(&e.w1[r * wb..][..wb], &e.s1[r * sb..][..sb], xl);
        }
    }
    for v in out.iter_mut() {
        *v = srelu(*v);
    }
}

/// Four rows of one MXFP4 expert's down projection, starting at row `r0`:
/// `y[r0..r0 + 4] = w2 @ h`.
fn expert_down(
    cfg: &NemoConfig,
    e: &ExpertW,
    h: &[f32],
    r0: usize,
    out: &mut [f32],
    q8: Option<(&[i8], &[f32])>,
) {
    let wb = cfg.expert_hidden / 2;
    let sb = cfg.expert_hidden / 32;
    if let Some((qs, ds)) = q8 {
        out.copy_from_slice(&mxfp4::mxfp4_q8_dot4(
            &e.w2[r0 * wb..],
            &e.s2[r0 * sb..],
            qs,
            ds,
            cfg.expert_hidden,
        ));
        return;
    }
    if out.len() == 4 {
        let w = [
            &e.w2[r0 * wb..][..wb],
            &e.w2[(r0 + 1) * wb..][..wb],
            &e.w2[(r0 + 2) * wb..][..wb],
            &e.w2[(r0 + 3) * wb..][..wb],
        ];
        let s = [
            &e.s2[r0 * sb..][..sb],
            &e.s2[(r0 + 1) * sb..][..sb],
            &e.s2[(r0 + 2) * sb..][..sb],
            &e.s2[(r0 + 3) * sb..][..sb],
        ];
        out.copy_from_slice(&mxfp4::mxfp4_hf_dot4(w, s, h));
    } else {
        for (i, o) in out.iter_mut().enumerate() {
            let r = r0 + i;
            *o = mxfp4::mxfp4_hf_dot(&e.w2[r * wb..][..wb], &e.s2[r * sb..][..sb], h);
        }
    }
}

/// Shared top-k core: select `TOPK` entries of `select_scores` (descending,
/// ties to the lower index), then normalize `weight_scores` of the selection.
fn select_and_weight(
    cfg: &NemoConfig,
    select_scores: &[f32],
    weight_scores: &[f32],
) -> Result<([u32; TOPK], [f32; TOPK])> {
    ensure!(
        cfg.experts_per_tok == TOPK,
        "nemochonk MoE: the frozen interface is top-{TOPK}, config says {}",
        cfg.experts_per_tok
    );
    ensure!(
        cfg.n_experts >= TOPK,
        "nemochonk MoE: {} experts is fewer than top-{TOPK}",
        cfg.n_experts
    );
    ensure!(
        cfg.routed_scale.is_finite() && cfg.routed_scale > 0.0,
        "nemochonk MoE: routed_scale must be positive, got {}",
        cfg.routed_scale
    );
    ensure!(
        select_scores.len() == cfg.n_experts,
        "nemochonk MoE: {} selection scores for {} experts",
        select_scores.len(),
        cfg.n_experts
    );
    ensure!(
        weight_scores.len() == cfg.n_experts,
        "nemochonk MoE: {} weight scores for {} experts",
        weight_scores.len(),
        cfg.n_experts
    );
    ensure!(
        !select_scores
            .iter()
            .chain(weight_scores)
            .any(|s| s.is_nan()),
        "nemochonk MoE: NaN router score"
    );

    // Strict `>` keeps the first (lowest id) on ties.
    let mut used = vec![false; cfg.n_experts];
    let mut ids = [0u32; TOPK];
    for slot in ids.iter_mut() {
        let mut best: Option<usize> = None;
        for (e, &s) in select_scores.iter().enumerate() {
            if !used[e] && best.is_none_or(|b| s > select_scores[b]) {
                best = Some(e);
            }
        }
        let e = best.expect("n_experts >= TOPK checked above");
        used[e] = true;
        *slot = e as u32;
    }

    // Weights come from the (unbiased) score of each selected expert, summed in
    // selection order.
    let mut weights = [0.0f32; TOPK];
    let mut sum = 0.0f32;
    for (wt, &e) in weights.iter_mut().zip(&ids) {
        *wt = weight_scores[e as usize];
        sum += *wt;
    }
    let denom = sum.max(SUM_CLAMP);
    for wt in &mut weights {
        *wt = *wt / denom * cfg.routed_scale;
    }
    Ok((ids, weights))
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Squared ReLU with the model-wide tanh clamp (`§7.5`, scale 16, Q18).
fn srelu(h: f32) -> f32 {
    if h.is_nan() {
        return f32::NAN;
    }
    let clamped = SRELU_CLAMP * (h.max(0.0) / SRELU_CLAMP).tanh();
    clamped * clamped
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    crate::core::stage("moe.norm", || rms_norm_inner(x, weight, eps))
}

fn rms_norm_inner(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    ensure!(
        x.len() == weight.len(),
        "nemochonk MoE: norm has {} weights for {} values",
        weight.len(),
        x.len()
    );
    ensure!(!x.is_empty(), "nemochonk MoE: norm of an empty vector");
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    Ok(x.iter().zip(weight).map(|(&v, &w)| v * scale * w).collect())
}

/// One f32 accumulator per row, ascending `j`.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for (a, b) in a.iter().zip(b) {
        acc += a * b;
    }
    acc
}

/// Row-major `[rows, cols]` times `x`; rows are independent, so the parallel
/// map is deterministic.
fn matvec(w: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), out.len() * cols);
    debug_assert_eq!(x.len(), cols);
    crate::core::stage("moe.matvec", || {
        crate::core::for_each_chunk_mut(out, 4, |g, o| {
            let ws = &w[g * 4 * cols..];
            if o.len() == 4 {
                o.copy_from_slice(&dot4(ws, cols, x));
            } else {
                for (row, v) in o.iter_mut().enumerate() {
                    *v = dot(&ws[row * cols..(row + 1) * cols], x);
                }
            }
        });
    });
}

/// Four independent [`dot`] chains interleaved; each row keeps its own
/// ascending accumulator.
#[inline]
fn dot4(w: &[f32], cols: usize, x: &[f32]) -> [f32; 4] {
    let (w0, w1, w2, w3) = (
        &w[..cols],
        &w[cols..2 * cols],
        &w[2 * cols..3 * cols],
        &w[3 * cols..4 * cols],
    );
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (j, &xj) in x.iter().enumerate() {
        a0 += w0[j] * xj;
        a1 += w1[j] * xj;
        a2 += w2[j] * xj;
        a3 += w3[j] * xj;
    }
    [a0, a1, a2, a3]
}

fn expect_len(name: &str, got: usize, want: usize) -> Result<()> {
    ensure!(
        got == want,
        "nemochonk MoE: {name} has {got} values, expected {want}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::selftest::{Dump, Tolerance, compare};

    /// Round to nearest even, for building BF16 fixtures from f32 values.
    fn to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }

        /// Uniform in `[-1, 1)`.
        fn f32(&mut self) -> f32 {
            (self.next_u32() as f64 / u32::MAX as f64) as f32 * 2.0 - 1.0
        }

        fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| self.next_u32() as u8).collect()
        }

        /// A normal-range E8M0 exponent, so every scale is a finite power of two.
        fn scale_byte(&mut self) -> u8 {
            100 + (self.next_u32() % 60) as u8
        }
    }

    fn f32s(rng: &mut Lcg, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.f32()).collect()
    }

    fn tiny_cfg() -> NemoConfig {
        NemoConfig {
            dim: 32,
            n_experts: 12,
            experts_per_tok: TOPK,
            expert_hidden: 32,
            expert_latent: 32,
            n_shared_experts: 1,
            routed_scale: 3.16,
            norm_eps: 1e-5,
            wide_streams: 3,
            ..NemoConfig::default()
        }
    }

    /// A valid random block in checkpoint encodings.
    fn random_moe(cfg: &NemoConfig, seed: u64) -> MoeW {
        let mut rng = Lcg::new(seed);
        let (dim, n, hidden, latent) =
            (cfg.dim, cfg.n_experts, cfg.expert_hidden, cfg.expert_latent);
        let mut experts = Vec::with_capacity(n);
        for _ in 0..n {
            let w1 = rng.bytes(hidden * latent / 2);
            let s1 = (0..hidden * latent / 32)
                .map(|_| rng.scale_byte())
                .collect();
            let w2 = rng.bytes(latent * hidden / 2);
            let s2 = (0..latent * hidden / 32)
                .map(|_| rng.scale_byte())
                .collect();
            experts.push(ExpertW { w1, s1, w2, s2 });
        }
        MoeW {
            gate: f32s(&mut rng, n * dim),
            router_biases: f32s(&mut rng, n),
            down: f32s(&mut rng, latent * dim),
            routed_norm: (0..latent).map(|_| 1.0 + 0.1 * rng.f32()).collect(),
            up: f32s(&mut rng, dim * latent),
            experts,
            shared_w1: Fp8Proj::f32(
                (0..hidden * dim).map(|_| to_bf16(rng.f32())).collect(),
                (0..hidden * (dim / 32))
                    .map(|i| 2f32.powi(-((i % 5) as i32)))
                    .collect(),
            ),
            shared_w2: Fp8Proj::f32(
                (0..dim * hidden).map(|_| to_bf16(rng.f32())).collect(),
                (0..dim * (hidden / 32))
                    .map(|i| 2f32.powi(-((i % 5) as i32)))
                    .collect(),
            ),
            shortcut_pre_norm: (0..dim).map(|_| 1.0 + 0.1 * rng.f32()).collect(),
            shortcut_reader: f32s(&mut rng, cfg.wide_streams),
        }
    }

    fn srelu_f64(h: f64) -> f64 {
        let clamped = 16.0 * (h.max(0.0) / 16.0).tanh();
        clamped * clamped
    }

    /// Independent f64 reference of one block: router, latent path, MXFP4
    /// dequant-then-dot experts, routed norm, up projection, shared expert
    /// (which reads `shared` while the routed path reads `routed`).
    fn reference_f64(cfg: &NemoConfig, w: &MoeW, routed: &[f32], shared: &[f32]) -> Vec<f64> {
        let (dim, n, hidden, latent) =
            (cfg.dim, cfg.n_experts, cfg.expert_hidden, cfg.expert_latent);
        let f = |v: f32| f64::from(v);

        // 1. Router: sigmoid logits, select on biased scores, weight unbiased.
        let s: Vec<f64> = (0..n)
            .map(|e| {
                let z: f64 = (0..dim)
                    .map(|j| f(w.gate[e * dim + j]) * f(routed[j]))
                    .sum();
                1.0 / (1.0 + (-z).exp())
            })
            .collect();
        let biased: Vec<f64> = s
            .iter()
            .zip(&w.router_biases)
            .map(|(s, b)| s + f(*b))
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| biased[b].total_cmp(&biased[a]).then(a.cmp(&b)));
        order.truncate(TOPK);
        let sum: f64 = order.iter().map(|&e| s[e]).sum();
        let weights: Vec<f64> = order
            .iter()
            .map(|&e| s[e] / sum * f(cfg.routed_scale))
            .collect();

        // 2. Routed path.
        let xl: Vec<f64> = (0..latent)
            .map(|r| {
                (0..dim)
                    .map(|j| f(w.down[r * dim + j]) * f(routed[j]))
                    .sum()
            })
            .collect();
        let mut routed = vec![0.0f64; latent];
        for (&e, &wt) in order.iter().zip(&weights) {
            let ex = &w.experts[e];
            let w1 = mxfp4::dequant_mxfp4_hf(&ex.w1, &ex.s1, hidden, latent);
            let h: Vec<f64> = (0..hidden)
                .map(|r| (0..latent).map(|j| f(w1[r * latent + j]) * xl[j]).sum())
                .map(srelu_f64)
                .collect();
            let w2 = mxfp4::dequant_mxfp4_hf(&ex.w2, &ex.s2, latent, hidden);
            for (r, o) in routed.iter_mut().enumerate() {
                let yk: f64 = (0..hidden).map(|j| f(w2[r * hidden + j]) * h[j]).sum();
                *o += wt * yk;
            }
        }
        let ss: f64 = routed.iter().map(|v| v * v).sum();
        let scale = 1.0 / (ss / latent as f64 + f(cfg.norm_eps)).sqrt();
        let yn: Vec<f64> = routed
            .iter()
            .zip(&w.routed_norm)
            .map(|(v, n)| v * scale * f(*n))
            .collect();
        let mut y: Vec<f64> = (0..dim)
            .map(|r| (0..latent).map(|j| f(w.up[r * latent + j]) * yn[j]).sum())
            .collect();

        // 3. Shared expert, ungated, on its own input.
        let sh: Vec<f64> = (0..hidden)
            .map(|r| {
                (0..dim)
                    .map(|j| {
                        let b = r * (dim / 32) + j / 32;
                        f(fp8::bf16_to_f32(w.shared_w1.as_f32().0[r * dim + j]))
                            * f(w.shared_w1.as_f32().1[b])
                            * f(shared[j])
                    })
                    .sum::<f64>()
            })
            .map(srelu_f64)
            .collect();
        for (r, o) in y.iter_mut().enumerate() {
            let sy: f64 = (0..hidden)
                .map(|j| {
                    let b = r * (hidden / 32) + j / 32;
                    f(fp8::bf16_to_f32(w.shared_w2.as_f32().0[r * hidden + j]))
                        * f(w.shared_w2.as_f32().1[b])
                        * sh[j]
                })
                .sum();
            *o += sy;
        }
        y
    }

    fn assert_close(name: &str, ours: &[f32], reference: &[f64], tol: Tolerance) {
        let ours = [Dump {
            step: 0,
            name: name.into(),
            data: ours.to_vec(),
        }];
        let reference = [Dump {
            step: 0,
            name: name.into(),
            data: reference.iter().map(|&v| v as f32).collect(),
        }];
        let report = compare(&ours, &reference, tol);
        assert!(report.ok(), "{report}");
    }

    #[test]
    fn route_is_deterministic_and_weights_sum_to_the_scale() {
        let cfg = tiny_cfg();
        let w = random_moe(&cfg, 3);
        let x = f32s(&mut Lcg::new(5), cfg.dim);
        let a = w.route(&cfg, &x).unwrap();
        let b = w.route(&cfg, &x).unwrap();
        assert_eq!(a, b);
        let (ids, weights) = a;
        let mut distinct = ids.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), TOPK);
        assert!(ids.iter().all(|&e| (e as usize) < cfg.n_experts));
        let sum: f32 = weights.iter().sum();
        assert!((sum - cfg.routed_scale).abs() <= 1e-6, "{sum}");
    }

    #[test]
    fn ties_select_lower_expert_ids() {
        let cfg = tiny_cfg();
        // Zero gate and zero bias: every score is 0.5 and every tie picks the
        // lowest id, in order.
        let w = MoeW {
            gate: vec![0.0; cfg.n_experts * cfg.dim],
            router_biases: vec![0.0; cfg.n_experts],
            ..Default::default()
        };
        let x = vec![1.0f32; cfg.dim];
        let (ids, weights) = w.route(&cfg, &x).unwrap();
        assert_eq!(ids, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        for wt in weights {
            assert!((wt - 0.1 * 3.16).abs() <= 1e-6, "{wt}");
        }
        // The frozen score-space stage agrees when the bias is zero.
        let scores = vec![0.5f32; cfg.n_experts];
        assert_eq!(route(&cfg, &scores).unwrap().0, ids);
    }

    #[test]
    fn bias_steers_selection_but_not_the_weights() {
        let cfg = tiny_cfg();
        let x = vec![1.0f32; cfg.dim];
        let zero_gate = vec![0.0; cfg.n_experts * cfg.dim];
        let plain = MoeW {
            gate: zero_gate.clone(),
            router_biases: vec![0.0; cfg.n_experts],
            ..Default::default()
        };
        assert_eq!(
            plain.route(&cfg, &x).unwrap().0,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        );

        let mut biases = vec![0.0; cfg.n_experts];
        biases[11] = 10.0;
        let biased = MoeW {
            gate: zero_gate,
            router_biases: biases,
            ..Default::default()
        };
        let (ids, weights) = biased.route(&cfg, &x).unwrap();
        // 11 jumps to the front; 9 falls out of the top-10.
        assert_eq!(ids, [11, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
        // The bias changed the selection only: all sigmoid scores are equal, so
        // every weight is still 0.1 * 3.16.
        for wt in weights {
            assert!((wt - 0.1 * 3.16).abs() <= 1e-6, "{wt}");
        }
    }

    #[test]
    fn top10_of_512_experts() {
        let mut cfg = tiny_cfg();
        cfg.n_experts = 512;
        let mut rng = Lcg::new(9);
        let gate = f32s(&mut rng, 512 * cfg.dim);
        let w = MoeW {
            gate: gate.clone(),
            router_biases: vec![0.0; 512],
            ..Default::default()
        };
        let x = f32s(&mut rng, cfg.dim);
        let (ids, weights) = w.route(&cfg, &x).unwrap();
        // Exactly the 10 highest scores, in descending order.
        let scores: Vec<f32> = (0..512)
            .map(|e| sigmoid(dot(&gate[e * cfg.dim..(e + 1) * cfg.dim], &x)))
            .collect();
        let mut order: Vec<usize> = (0..512).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        let want: Vec<u32> = order[..TOPK].iter().map(|&e| e as u32).collect();
        assert_eq!(ids.to_vec(), want);
        let sum: f32 = weights.iter().sum();
        assert!((sum - cfg.routed_scale).abs() <= 1e-6, "{sum}");
    }

    #[test]
    fn all_zero_input_gives_uniform_weights() {
        let cfg = tiny_cfg();
        let mut w = random_moe(&cfg, 13);
        w.router_biases = vec![0.0; cfg.n_experts];
        let (ids, weights) = w.route(&cfg, &vec![0.0; cfg.dim]).unwrap();
        assert_eq!(ids, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "ties pick lower ids");
        for wt in weights {
            assert!((wt - 0.1 * 3.16).abs() <= 1e-6, "{wt}");
        }
    }

    #[test]
    fn shared_and_routed_paths_add() {
        let cfg = tiny_cfg();
        let w = random_moe(&cfg, 21);
        let routed_x = f32s(&mut Lcg::new(22), cfg.dim);
        let shared_x = f32s(&mut Lcg::new(23), cfg.dim);
        let both = forward_split(&cfg, &w, &routed_x, &shared_x).unwrap();

        let mut h = vec![0.0f32; cfg.expert_hidden];
        w.shared_w1
            .matvec(cfg.expert_hidden, cfg.dim, &shared_x, &mut h)
            .unwrap();
        for v in &mut h {
            *v = srelu(*v);
        }
        let mut shared_only = vec![0.0f32; cfg.dim];
        w.shared_w2
            .matvec(cfg.dim, cfg.expert_hidden, &h, &mut shared_only)
            .unwrap();

        let mut routed_w = random_moe(&cfg, 21);
        routed_w.shared_w1 = Fp8Proj::f32(
            vec![0; cfg.expert_hidden * cfg.dim],
            vec![1.0; cfg.expert_hidden * (cfg.dim / 32)],
        );
        routed_w.shared_w2 = Fp8Proj::f32(
            vec![0; cfg.dim * cfg.expert_hidden],
            vec![1.0; cfg.dim * (cfg.expert_hidden / 32)],
        );
        let routed_only = forward(&cfg, &routed_w, &routed_x).unwrap();

        for i in 0..cfg.dim {
            assert_eq!(
                both[i],
                routed_only[i] + shared_only[i],
                "element {i} is not the sum of the two paths"
            );
        }
        // Removing the shared expert changes the output (Q7), and the shared
        // path reads its own input: swapping it changes the output.
        assert!(both.iter().zip(&routed_only).any(|(a, b)| a != b));
        assert_ne!(both, forward(&cfg, &w, &routed_x).unwrap());
    }

    #[test]
    fn moe_block_matches_f64_reference() {
        let cfg = tiny_cfg();
        let w = random_moe(&cfg, 31);
        let routed_x = f32s(&mut Lcg::new(32), cfg.dim);
        let shared_x = f32s(&mut Lcg::new(33), cfg.dim);
        let got = forward_split(&cfg, &w, &routed_x, &shared_x).unwrap();
        let want = reference_f64(&cfg, &w, &routed_x, &shared_x);
        assert_close("moe.out", &got, &want, Tolerance::PER_OP);
    }

    #[test]
    fn zero_router_weight_expert_is_skipped() {
        let cfg = tiny_cfg();
        let mut w = random_moe(&cfg, 41);
        // Expert 11 has logit -1000 (s underflows to exactly 0) but a bias of
        // +1000, so it is selected with a zero weight - and its weights are
        // poisoned, so computing it would produce NaN.
        for v in &mut w.gate[11 * cfg.dim..12 * cfg.dim] {
            *v = 0.0;
        }
        w.gate[11 * cfg.dim] = -1000.0;
        w.router_biases[11] = 1000.0;
        w.experts[11].w1 = vec![0xFF; cfg.expert_hidden * cfg.expert_latent / 2];
        w.experts[11].s1 = vec![255; cfg.expert_hidden * cfg.expert_latent / 32];
        w.experts[11].w2 = vec![0xFF; cfg.expert_latent * cfg.expert_hidden / 2];
        w.experts[11].s2 = vec![255; cfg.expert_latent * cfg.expert_hidden / 32];

        let mut x = vec![0.0f32; cfg.dim];
        x[0] = 1.0;
        let (ids, weights) = w.route(&cfg, &x).unwrap();
        let k = ids.iter().position(|&e| e == 11).unwrap();
        assert_eq!(weights[k], 0.0);
        let y = forward(&cfg, &w, &x).unwrap();
        assert!(y.iter().all(|v| v.is_finite()), "{y:?}");
    }

    #[test]
    fn srelu_matches_the_spec_boundaries() {
        assert_eq!(srelu(-1.0), 0.0);
        assert_eq!(srelu(0.0), 0.0);
        let at_16 = (16.0 * 1.0f64.tanh()).powi(2) as f32;
        assert!((srelu(16.0) - at_16).abs() <= 1e-4 * at_16);
        assert!((srelu(1e6) - 256.0).abs() <= 1e-3);
        assert!(srelu(f32::NAN).is_nan());
        // Monotone on h >= 0 and bounded by 256.
        let mut prev = 0.0f32;
        for i in 0..100 {
            let v = srelu(i as f32 * 0.5);
            assert!(v >= prev && v <= 256.0);
            prev = v;
        }
    }

    #[test]
    fn rms_norm_scales_to_unit_rms() {
        let x = [3.0f32, 4.0, 0.0, 5.0];
        let ones = [1.0f32; 4];
        let y = rms_norm(&x, &ones, 0.0).unwrap();
        let rms = (y.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() <= 1e-6, "{rms}");
        let y2 = rms_norm(&x, &[2.0, 1.0, 1.0, 1.0], 0.0).unwrap();
        assert!((y2[0] - 2.0 * y[0]).abs() <= 1e-6);
        assert!(rms_norm(&x, &ones[..3], 0.0).is_err());
        assert!(rms_norm(&[], &[], 0.0).is_err());
    }

    #[test]
    fn shortcut_input_reads_streams_then_pre_norms() {
        let cfg = tiny_cfg();
        let ones = vec![1.0f32; cfg.dim];

        // Basis streams make the read the factors themselves: sigmoid of each
        // logit, unnormalized (they do not sum to one).
        let mut streams = vec![0.0f32; cfg.wide_streams * cfg.dim];
        for s in 0..cfg.wide_streams {
            streams[s * cfg.dim + s] = 1.0;
        }
        let logits = [1.0f32, -2.0, 0.5];
        let w = MoeW {
            shortcut_reader: logits.to_vec(),
            shortcut_pre_norm: ones.clone(),
            ..Default::default()
        };
        let factors: Vec<f32> = logits.iter().map(|&z| sigmoid(z)).collect();
        assert!(
            (factors.iter().sum::<f32>() - 1.0).abs() > 0.1,
            "not a softmax"
        );
        let got = w.shortcut_input(&cfg, &streams).unwrap();
        let mut mix = vec![0.0f32; cfg.dim];
        mix[..factors.len()].copy_from_slice(&factors);
        let want = rms_norm(&mix, &ones, cfg.norm_eps).unwrap();
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() <= 1e-6, "{a} vs {b}");
        }

        // A dominant logit reads stream 0 only.
        let streams: Vec<f32> = (0..cfg.wide_streams * cfg.dim)
            .map(|i| (i % 7) as f32 - 3.0)
            .collect();
        let w0 = MoeW {
            shortcut_reader: {
                let mut r = vec![-100.0; cfg.wide_streams];
                r[0] = 100.0;
                r
            },
            shortcut_pre_norm: ones.clone(),
            ..Default::default()
        };
        let got = w0.shortcut_input(&cfg, &streams).unwrap();
        let want = rms_norm(&streams[..cfg.dim], &ones, cfg.norm_eps).unwrap();
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() <= 1e-6, "{a} vs {b}");
        }

        assert!(w.shortcut_input(&cfg, &streams[..cfg.dim]).is_err());
        assert!(
            MoeW {
                shortcut_reader: vec![0.0; cfg.wide_streams],
                shortcut_pre_norm: vec![1.0; cfg.dim - 1],
                ..Default::default()
            }
            .shortcut_input(&cfg, &streams)
            .is_err()
        );
    }

    #[test]
    fn route_rejects_nan_and_bad_config() {
        let cfg = tiny_cfg();
        let mut scores = vec![0.5f32; cfg.n_experts];
        scores[3] = f32::NAN;
        assert!(route(&cfg, &scores).is_err());
        // Wrong score count.
        assert!(route(&cfg, &scores[..3]).is_err());
        // The interface is fixed at top-10.
        let mut cfg3 = tiny_cfg();
        cfg3.experts_per_tok = 3;
        assert!(route(&cfg3, &vec![0.5; cfg3.n_experts]).is_err());
        // Fewer experts than top-k.
        let mut small = tiny_cfg();
        small.n_experts = TOPK - 1;
        assert!(route(&small, &vec![0.5; small.n_experts]).is_err());
        // Non-positive routed scale.
        let mut bad_scale = tiny_cfg();
        bad_scale.routed_scale = 0.0;
        assert!(route(&bad_scale, &vec![0.5; bad_scale.n_experts]).is_err());
    }

    #[test]
    fn forward_rejects_bad_shapes() {
        let cfg = tiny_cfg();
        let x = vec![0.0f32; cfg.dim];
        // The scaffold's empty block is not a valid set of weights.
        assert!(forward(&cfg, &MoeW::default(), &x).is_err());
        // Wrong input length.
        let w = random_moe(&cfg, 1);
        assert!(forward(&cfg, &w, &x[..cfg.dim - 1]).is_err());
        assert!(forward_split(&cfg, &w, &x, &x[..cfg.dim - 1]).is_err());
        // Missing expert tensors.
        let mut bad = random_moe(&cfg, 1);
        bad.experts.pop();
        assert!(forward(&cfg, &bad, &x).is_err());
        // A shared-expert scale that is not a power of two.
        let mut bad = random_moe(&cfg, 1);
        bad.shared_w1.as_f32_mut().1[0] = 3.0;
        assert!(forward(&cfg, &bad, &x).is_err());
        // No shared expert configured.
        let mut cfg0 = tiny_cfg();
        cfg0.n_shared_experts = 0;
        assert!(forward(&cfg0, &random_moe(&cfg0, 1), &x).is_err());
        // Route validates the router shapes it owns.
        let mut bad = random_moe(&cfg, 1);
        bad.router_biases.pop();
        assert!(bad.route(&cfg, &x).is_err());
    }

    #[test]
    fn parallel_quantize_matches_serial() {
        // Chunk-boundary sizes: empty, exact, and a short tail.
        for len in [0usize, 1024, 1056, 40 * 1024] {
            let x: Vec<f32> = (0..len)
                .map(|i| ((i.wrapping_mul(2_654_435_761) % 2001) as f32 / 1000.0) - 1.0)
                .collect();
            let serial = crate::cpu_moe::QuantX::from_f32(&x);
            let par = quantize_par(&x);
            assert_eq!(serial.qs, par.qs, "len {len}");
            assert_eq!(serial.qs_q8, par.qs_q8, "len {len}");
            assert_eq!(serial.d, par.d, "len {len}");
            assert_eq!(serial.bsum, par.bsum, "len {len}");
        }
    }
}

//! Attention blocks (C1 owner): 16 query heads x 256, one KV head, NoPE.
//!
//! One block is the Mistral/Megatron attention of `docs/kernel-specs.md` §7.0:
//! q/k/v projections with no bias and no per-head q/k norm, no positional
//! encoding at all (NoPE, Q2), an f32 KV cache (Q13), a softmax over the
//! selected key set with scale `1/sqrt(head_dim)` (Q3), and an output
//! projection. `sel` is the DSA hook: `Some` restricts the softmax to those
//! positions (ascending, distinct, within the causal prefix), `None` attends
//! to the whole prefix.
//!
//! The public shape is frozen by `super`. [`AttnW`] holds effective f32
//! weights: dequantizing the BF16 checkpoint weights and applying their block
//! scales is the loader's job (F7 owns the block-scaled matvec), so the
//! attention math is independent of the weight encoding.
//!
//! KV layout (fixed here): position-major, each position storing its
//! `n_kv_heads * head_dim` key values followed by the same number of value
//! values. A rejected draft is rewound with `st.pos -= 1`; the next append
//! overwrites the stale tail.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use super::NemoConfig;
use super::gdp::{self, PackedMode, PackedW};

/// Attention weights for one block.
///
/// Every matrix is row-major `[rows, cols]` (row `r` starts at `r * cols`) and
/// holds effective f32 values, the checkpoint's block scale already applied.
#[derive(Debug, Default)]
pub struct AttnW {
    /// Query projection `[n_heads * head_dim, dim]`.
    pub wq: AttnProj,
    /// Key projection `[n_kv_heads * head_dim, dim]`.
    pub wk: AttnProj,
    /// Value projection `[n_kv_heads * head_dim, dim]`.
    pub wv: AttnProj,
    /// Output projection `[dim, n_heads * head_dim]`.
    pub wo: AttnProj,
}

/// One attention projection: exact f32 rows, or the checkpoint's packed GGML
/// blocks (opt-in through `NEMO_PACKED` + `NEMO_PACKED_SCOPE`).
#[derive(Debug, Clone, PartialEq)]
pub enum AttnProj {
    F32(Vec<f32>),
    Packed(PackedW),
}

impl Default for AttnProj {
    fn default() -> Self {
        Self::F32(Vec::new())
    }
}

impl AttnProj {
    pub fn len(&self) -> usize {
        match self {
            AttnProj::F32(w) => w.len(),
            AttnProj::Packed(p) => p.rows() * p.cols(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Row-major view (exact path only; tests and references).
    pub fn as_rows(&self) -> &[f32] {
        match self {
            AttnProj::F32(w) => w,
            AttnProj::Packed(_) => panic!("packed attention rows are not addressable"),
        }
    }

    /// Logical element `(r, j)` of a `[_, cols]` matrix (tests and references).
    pub fn get(&self, r: usize, j: usize, cols: usize) -> f32 {
        match self {
            AttnProj::F32(w) => w[r * cols + j],
            AttnProj::Packed(_) => panic!("packed attention rows are not addressable"),
        }
    }

    pub fn set(&mut self, r: usize, j: usize, cols: usize, v: f32) {
        match self {
            AttnProj::F32(w) => w[r * cols + j] = v,
            AttnProj::Packed(_) => panic!("packed attention rows are not addressable"),
        }
    }

    /// One activation through every row.
    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        match self {
            AttnProj::F32(w) => matvec(w, x.len(), x, out),
            AttnProj::Packed(p) if gdp::packed_q8k() && gdp::has_q8k_kernel(p.ty()) => {
                let q = crate::q8k::quantize_q8_k_blocks(x).expect("K-quant row width");
                out.par_iter_mut().enumerate().for_each(|(r, o)| {
                    gdp::with_scratch(9, |s| {
                        let (lanes, obuf) = s.split_at_mut(8);
                        gdp::kquant_row_multi(p.ty(), p.row(r), &q, 1, &mut obuf[..1], lanes);
                        *o = obuf[0];
                    });
                });
            }
            AttnProj::Packed(p) => match p.mode() {
                PackedMode::Q8 => {
                    let qx = crate::cpu_moe::QuantX::from_f32(x);
                    out.par_iter_mut()
                        .enumerate()
                        .for_each(|(r, o)| *o = p.q8_row(r, &qx, x));
                }
                PackedMode::Exact => {
                    out.par_iter_mut().enumerate().for_each(|(r, o)| {
                        *o = gdp::with_scratch(p.cols(), |scratch| {
                            p.dequant_row(r, scratch);
                            dot(scratch, x)
                        });
                    });
                }
            },
        }
    }

    /// `T` activations through every row.
    fn matvec_tokens<const T: usize>(&self, xs: &[&[f32]; T]) -> [Vec<f32>; T] {
        match self {
            AttnProj::F32(w) => matvec_batch(w, xs[0].len(), xs),
            AttnProj::Packed(p) if gdp::packed_q8k() && gdp::has_q8k_kernel(p.ty()) => {
                let q = gdp::q8k_blocks(xs).expect("Q8_K blocks");
                let mut out = vec![[0.0f32; T]; p.rows()];
                if !gdp::q6k_tile_tokens(p, &q, &mut out) {
                    out.par_iter_mut().enumerate().for_each(|(r, o)| {
                        gdp::with_scratch(9 * T, |s| {
                            let (lanes, obuf) = s.split_at_mut(8 * T);
                            gdp::kquant_row_multi(p.ty(), p.row(r), &q, T, &mut obuf[..T], lanes);
                            o.copy_from_slice(&obuf[..T]);
                        });
                    });
                }
                std::array::from_fn(|t| out.iter().map(|a| a[t]).collect())
            }
            AttnProj::Packed(p) => {
                let mut out = vec![[0.0f32; T]; p.rows()];
                match p.mode() {
                    PackedMode::Q8 => {
                        let qxs: Vec<crate::cpu_moe::QuantX> = xs
                            .iter()
                            .map(|x| crate::cpu_moe::QuantX::from_f32(x))
                            .collect();
                        out.par_iter_mut().enumerate().for_each(|(r, o)| {
                            for (t, x) in xs.iter().enumerate() {
                                o[t] = p.q8_row(r, &qxs[t], x);
                            }
                        });
                    }
                    PackedMode::Exact => {
                        out.par_iter_mut().enumerate().for_each(|(r, o)| {
                            gdp::with_scratch(p.cols(), |scratch| {
                                p.dequant_row(r, scratch);
                                for (t, x) in xs.iter().enumerate() {
                                    o[t] = dot(scratch, x);
                                }
                            });
                        });
                    }
                }
                std::array::from_fn(|t| out.iter().map(|a| a[t]).collect())
            }
        }
    }
}

/// Attention decode state: the contiguous KV cache and its position.
#[derive(Debug, Default)]
pub struct AttnState {
    /// Cached keys followed by values, position-major: position `p` occupies
    /// `kv[p * 2 * kv_dim..(p + 1) * 2 * kv_dim]`, its `kv_dim` keys then its
    /// `kv_dim` values. After a rewind the length may exceed `pos * 2 * kv_dim`.
    pub kv: Vec<f32>,
    /// Number of cached positions (the next write position).
    pub pos: usize,
}

/// One attention block over `x` (`[dim]`), appending position `pos` to `st`.
///
/// `sel` restricts a sparse (DSA) block to the selected key positions; `None`
/// attends to every cached position.
pub fn forward(
    cfg: &NemoConfig,
    w: &AttnW,
    x: &[f32],
    st: &mut AttnState,
    pos: usize,
    sel: Option<&[u32]>,
) -> Result<Vec<f32>> {
    let hd = cfg.head_dim;
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    ensure!(hd > 0, "nemochonk: attention head_dim must be non-zero");
    ensure!(
        nh > 0 && nkv > 0 && nh % nkv == 0,
        "nemochonk: attention needs n_heads ({nh}) divisible by n_kv_heads ({nkv})"
    );
    ensure!(cfg.dim > 0, "nemochonk: attention needs a non-zero dim");
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    ensure!(
        x.len() == cfg.dim,
        "nemochonk: attention input has {} values, expected {}",
        x.len(),
        cfg.dim
    );
    ensure!(
        w.wq.len() == q_dim * cfg.dim,
        "nemochonk: attention wq has {} values, expected {}",
        w.wq.len(),
        q_dim * cfg.dim
    );
    ensure!(
        w.wk.len() == kv_dim * cfg.dim,
        "nemochonk: attention wk has {} values, expected {}",
        w.wk.len(),
        kv_dim * cfg.dim
    );
    ensure!(
        w.wv.len() == kv_dim * cfg.dim,
        "nemochonk: attention wv has {} values, expected {}",
        w.wv.len(),
        kv_dim * cfg.dim
    );
    ensure!(
        w.wo.len() == cfg.dim * q_dim,
        "nemochonk: attention wo has {} values, expected {}",
        w.wo.len(),
        cfg.dim * q_dim
    );
    ensure!(
        pos == st.pos,
        "nemochonk: attention position {pos} does not match the cache position {}",
        st.pos
    );
    ensure!(
        st.kv.len() % (2 * kv_dim) == 0 && st.kv.len() >= pos * 2 * kv_dim,
        "nemochonk: attention cache holds {} values, not a prefix of {pos} positions of {kv_dim} keys and values",
        st.kv.len()
    );
    if let Some(sel) = sel {
        check_selection(sel, pos)?;
    }

    let mut q = vec![0.0f32; q_dim];
    w.wq.matvec(x, &mut q);
    let mut k = vec![0.0f32; kv_dim];
    w.wk.matvec(x, &mut k);
    let mut v = vec![0.0f32; kv_dim];
    w.wv.matvec(x, &mut v);

    let start = pos * 2 * kv_dim;
    let end = start + 2 * kv_dim;
    if st.kv.len() < end {
        st.kv.resize(end, 0.0);
    }
    st.kv[start..start + kv_dim].copy_from_slice(&k);
    st.kv[start + kv_dim..end].copy_from_slice(&v);
    st.pos = pos + 1;

    let positions: Vec<usize> = match sel {
        Some(sel) => sel.iter().map(|&p| p as usize).collect(),
        None => (0..=pos).collect(),
    };
    let scale = 1.0 / (hd as f32).sqrt();
    let group = nh / nkv;
    let mut ctx = vec![0.0f32; q_dim];
    // Heads are independent (each reads the shared cache, writes its own
    // slice), so the parallel map is deterministic.
    ctx.par_chunks_mut(hd).enumerate().for_each(|(h, c)| {
        let head = head_ctx(
            &st.kv,
            kv_dim,
            h / group,
            hd,
            &positions,
            &q[h * hd..(h + 1) * hd],
            scale,
        );
        c.copy_from_slice(&head);
    });

    let mut out = vec![0.0f32; cfg.dim];
    w.wo.matvec(&ctx, &mut out);
    Ok(out)
}

/// `T` tokens through one attention block, in token order: the projections
/// read each weight row once for all tokens, the keys and values are appended
/// in order, and every `(token, head)` softmax runs as one task. Each token's
/// arithmetic is exactly [`forward`]'s.
pub fn forward_batch<const T: usize>(
    cfg: &NemoConfig,
    w: &AttnW,
    xs: &[&[f32]; T],
    st: &mut AttnState,
    pos0: usize,
    sels: &[Option<&[u32]>; T],
) -> Result<[Vec<f32>; T]> {
    let hd = cfg.head_dim;
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    ensure!(hd > 0, "nemochonk: attention head_dim must be non-zero");
    ensure!(
        nh > 0 && nkv > 0 && nh % nkv == 0,
        "nemochonk: attention needs n_heads ({nh}) divisible by n_kv_heads ({nkv})"
    );
    ensure!(cfg.dim > 0, "nemochonk: attention needs a non-zero dim");
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    ensure!(
        w.wq.len() == q_dim * cfg.dim
            && w.wk.len() == kv_dim * cfg.dim
            && w.wv.len() == kv_dim * cfg.dim
            && w.wo.len() == cfg.dim * q_dim,
        "nemochonk: attention weights do not match the config"
    );
    ensure!(
        pos0 == st.pos,
        "nemochonk: attention position {pos0} does not match the cache position {}",
        st.pos
    );
    ensure!(
        st.kv.len() % (2 * kv_dim) == 0 && st.kv.len() >= pos0 * 2 * kv_dim,
        "nemochonk: attention cache holds {} values, not a prefix of {pos0} positions of {kv_dim} keys and values",
        st.kv.len()
    );
    for (t, x) in xs.iter().enumerate() {
        ensure!(
            x.len() == cfg.dim,
            "nemochonk: attention input has {} values, expected {}",
            x.len(),
            cfg.dim
        );
        if let Some(sel) = sels[t] {
            check_selection(sel, pos0 + t)?;
        }
    }

    let qs = w.wq.matvec_tokens(xs);
    let ks = w.wk.matvec_tokens(xs);
    let vs = w.wv.matvec_tokens(xs);
    for t in 0..T {
        let pos = pos0 + t;
        let start = pos * 2 * kv_dim;
        let end = start + 2 * kv_dim;
        if st.kv.len() < end {
            st.kv.resize(end, 0.0);
        }
        st.kv[start..start + kv_dim].copy_from_slice(&ks[t]);
        st.kv[start + kv_dim..end].copy_from_slice(&vs[t]);
        st.pos = pos + 1;
    }

    let positions: Vec<Vec<usize>> = (0..T)
        .map(|t| match sels[t] {
            Some(sel) => sel.iter().map(|&p| p as usize).collect(),
            None => (0..=pos0 + t).collect(),
        })
        .collect();
    let scale = 1.0 / (hd as f32).sqrt();
    let group = nh / nkv;
    let mut ctx = vec![0.0f32; T * q_dim];
    ctx.par_chunks_mut(hd).enumerate().for_each(|(task, c)| {
        let (t, h) = (task / nh, task % nh);
        let head = head_ctx(
            &st.kv,
            kv_dim,
            h / group,
            hd,
            &positions[t],
            &qs[t][h * hd..(h + 1) * hd],
            scale,
        );
        c.copy_from_slice(&head);
    });
    let ctx_refs: [&[f32]; T] = std::array::from_fn(|t| &ctx[t * q_dim..(t + 1) * q_dim]);
    Ok(w.wo.matvec_tokens(&ctx_refs))
}

/// Causal-prefix check of a DSA selection at `pos`.
fn check_selection(sel: &[u32], pos: usize) -> Result<()> {
    ensure!(!sel.is_empty(), "nemochonk: empty DSA selection");
    let mut prev = None;
    for &s in sel {
        let s = s as usize;
        ensure!(
            s <= pos,
            "nemochonk: selected key {s} is outside the causal prefix [0, {pos}]"
        );
        if let Some(p) = prev {
            ensure!(
                s > p,
                "nemochonk: selection must be strictly ascending, got {p} then {s}"
            );
        }
        prev = Some(s);
    }
    Ok(())
}

/// One head's softmax read: `scores = k[qh] * scale` over `positions`, then the
/// value mix in ascending position order.
fn head_ctx(
    kv: &[f32],
    kv_dim: usize,
    kvh: usize,
    hd: usize,
    positions: &[usize],
    qh: &[f32],
    scale: f32,
) -> Vec<f32> {
    let mut scores = vec![0.0f32; positions.len()];
    let mut m = f32::NEG_INFINITY;
    let key_at = |p: usize| &kv[p * 2 * kv_dim + kvh * hd..p * 2 * kv_dim + (kvh + 1) * hd];
    let mut i = 0;
    while i + 4 <= positions.len() {
        let (k0, k1, k2, k3) = (
            key_at(positions[i]),
            key_at(positions[i + 1]),
            key_at(positions[i + 2]),
            key_at(positions[i + 3]),
        );
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (j, &q) in qh.iter().enumerate() {
            a0 += k0[j] * q;
            a1 += k1[j] * q;
            a2 += k2[j] * q;
            a3 += k3[j] * q;
        }
        for (s, a) in scores[i..i + 4].iter_mut().zip([a0, a1, a2, a3]) {
            *s = a * scale;
            m = m.max(*s);
        }
        i += 4;
    }
    for (j, &p) in positions[i..].iter().enumerate() {
        scores[i + j] = dot(key_at(p), qh) * scale;
        m = m.max(scores[i + j]);
    }
    let mut acc = vec![0.0f32; hd];
    let mut sum = 0.0f32;
    for (i, &p) in positions.iter().enumerate() {
        let e = (scores[i] - m).exp();
        sum += e;
        let base = p * 2 * kv_dim + kv_dim + kvh * hd;
        for (a, &vv) in acc.iter_mut().zip(&kv[base..base + hd]) {
            *a += e * vv;
        }
    }
    let inv = 1.0 / sum;
    for a in &mut acc {
        *a *= inv;
    }
    acc
}

/// `T` independent matvecs over one matrix, sharing each weight load.
fn matvec_batch<const T: usize>(w: &[f32], cols: usize, xs: &[&[f32]; T]) -> [Vec<f32>; T] {
    let rows = w.len() / cols;
    let mut out = vec![[0.0f32; T]; rows];
    out.par_iter_mut().enumerate().for_each(|(r, o)| {
        let row = &w[r * cols..(r + 1) * cols];
        let mut a = [0.0f32; T];
        for (j, &wj) in row.iter().enumerate() {
            for (t, x) in xs.iter().enumerate() {
                a[t] += wj * x[j];
            }
        }
        *o = a;
    });
    std::array::from_fn(|t| out.iter().map(|a| a[t]).collect())
}

/// `out[r] = dot(w[r, :], x)` for a row-major `[rows, cols]` matrix.
fn matvec(w: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    out.par_chunks_mut(4)
        .zip(w.par_chunks(4 * cols))
        .for_each(|(o, ws)| {
            if o.len() == 4 {
                o.copy_from_slice(&dot4(ws, cols, x));
            } else {
                for (r, v) in o.iter_mut().enumerate() {
                    *v = dot(&ws[r * cols..(r + 1) * cols], x);
                }
            }
        });
}

/// Four independent [`dot`] chains interleaved against one activation.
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

/// Ascending-order f32 dot product.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        sum += x * y;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Attention hyperparameters with everything else at its default.
    fn cfg(dim: usize, nh: usize, nkv: usize, hd: usize) -> NemoConfig {
        NemoConfig {
            dim,
            n_heads: nh,
            n_kv_heads: nkv,
            head_dim: hd,
            ..NemoConfig::default()
        }
    }

    /// Deterministic pseudo-random values in `[-0.5, 0.5)`.
    fn sample(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / (1u32 << 24) as f32) - 0.5
            })
            .collect()
    }

    fn weights(c: &NemoConfig) -> AttnW {
        let q_dim = c.n_heads * c.head_dim;
        let kv_dim = c.n_kv_heads * c.head_dim;
        AttnW {
            wq: AttnProj::F32(sample(q_dim * c.dim, 1)),
            wk: AttnProj::F32(sample(kv_dim * c.dim, 2)),
            wv: AttnProj::F32(sample(kv_dim * c.dim, 3)),
            wo: AttnProj::F32(sample(c.dim * q_dim, 4)),
        }
    }

    /// Ledger tolerance for an op against its f64 reference (§3.2 PER_OP).
    fn assert_close(ours: &[f32], reference: &[f64]) {
        assert_eq!(ours.len(), reference.len());
        for (i, (&a, &r)) in ours.iter().zip(reference).enumerate() {
            assert!(a.is_finite() && r.is_finite(), "non-finite value at {i}");
            let err = (a as f64 - r).abs();
            assert!(
                err <= 1e-4 * r.abs() + 1e-6,
                "index {i}: got {a}, reference {r}, error {err}"
            );
        }
    }

    #[test]
    fn rejects_bad_shapes_positions_and_selections() {
        let c = cfg(8, 2, 1, 4);
        let w = weights(&c);
        let x = sample(8, 7);
        let mut st = AttnState::default();
        assert!(forward(&c, &w, &x[..7], &mut st, 0, None).is_err());
        assert!(forward(&c, &w, &x, &mut st, 1, None).is_err());
        assert!(forward(&c, &w, &x, &mut st, 0, Some(&[1])).is_err());
        assert!(forward(&c, &w, &x, &mut st, 0, Some(&[])).is_err());
        assert!(forward(&c, &AttnW::default(), &x, &mut st, 0, None).is_err());

        let mut bad = weights(&c);
        bad.wo = AttnProj::F32(vec![0.0; c.dim * (c.n_heads * c.head_dim + 4)]);
        assert!(forward(&c, &bad, &x, &mut st, 0, None).is_err());
        let mut bad_cfg = c.clone();
        bad_cfg.n_kv_heads = 3;
        assert!(forward(&bad_cfg, &w, &x, &mut st, 0, None).is_err());

        forward(&c, &w, &x, &mut st, 0, None).unwrap();
        assert!(forward(&c, &w, &x, &mut st, 0, None).is_err());
        assert!(forward(&c, &w, &x, &mut st, 1, Some(&[0, 0])).is_err());
        assert!(forward(&c, &w, &x, &mut st, 1, Some(&[1, 0])).is_err());
    }

    #[test]
    fn rope_theta_is_unused() {
        let c = cfg(8, 2, 1, 4);
        let w = weights(&c);
        let x = sample(8, 5);
        let mut a = AttnState::default();
        let mut b = AttnState::default();
        let plain = forward(&c, &w, &x, &mut a, 0, None).unwrap();
        let mut rotated = c.clone();
        rotated.rope_theta = 12_345.0;
        assert_eq!(forward(&rotated, &w, &x, &mut b, 0, None).unwrap(), plain);
    }

    #[test]
    fn kv_append_and_rewind_are_exact() {
        let c = cfg(8, 2, 1, 4);
        let w = weights(&c);
        let toks: Vec<Vec<f32>> = (0..3).map(|i| sample(8, 10 + i)).collect();
        let mut st = AttnState::default();
        let mut outs = Vec::new();
        for (p, t) in toks.iter().enumerate() {
            outs.push(forward(&c, &w, t, &mut st, p, None).unwrap());
        }
        assert_eq!(st.pos, 3);
        assert_eq!(st.kv.len(), 3 * 2 * 4);
        let snapshot = st.kv.clone();

        st.pos = 2;
        let again = forward(&c, &w, &toks[2], &mut st, 2, None).unwrap();
        assert_eq!(again, outs[2]);
        assert_eq!(st.kv, snapshot);

        st.pos = 2;
        let other = sample(8, 99);
        let changed = forward(&c, &w, &other, &mut st, 2, None).unwrap();
        assert_ne!(changed, outs[2]);
        assert_eq!(&st.kv[..2 * 2 * 4], &snapshot[..2 * 2 * 4]);
    }

    #[test]
    fn causal_prefix_is_independent_of_later_tokens() {
        let c = cfg(8, 2, 1, 4);
        let w = weights(&c);
        let toks: Vec<Vec<f32>> = (0..4).map(|i| sample(8, 20 + i)).collect();
        let mut short = AttnState::default();
        let mut long = AttnState::default();
        let mut prefix = Vec::new();
        let mut full = Vec::new();
        for (p, t) in toks.iter().enumerate() {
            let a = forward(&c, &w, t, &mut short, p, None).unwrap();
            let b = forward(&c, &w, t, &mut long, p, None).unwrap();
            assert_eq!(a, b);
            prefix.push(a);
            full.push(b);
            if p == 1 {
                break;
            }
        }
        for t in &toks[2..] {
            full.push(forward(&c, &w, t, &mut long, full.len(), None).unwrap());
        }
        assert_eq!(prefix, full[..prefix.len()]);
    }

    #[test]
    fn gqa_heads_read_their_kv_group() {
        let c = cfg(4, 4, 2, 2);
        let mut w = AttnW {
            wq: AttnProj::F32(vec![0.0; 4 * 2 * 4]),
            wk: AttnProj::F32(vec![0.0; 2 * 2 * 4]),
            wv: AttnProj::F32(vec![0.0; 2 * 2 * 4]),
            wo: AttnProj::F32(vec![0.0; 4 * 4 * 2]),
        };
        // v = [x0, 0, 0, x1]: kv head 0 carries [1, 0], kv head 1 [0, 1] for x = [1, 1, 0, 0].
        w.wv.set(0, 0, 4, 1.0);
        w.wv.set(3, 1, 4, 1.0);
        // Read heads 0 and 2 back out.
        w.wo.set(0, 0, 8, 1.0);
        w.wo.set(1, 1, 8, 1.0);
        w.wo.set(2, 4, 8, 1.0);
        w.wo.set(3, 5, 8, 1.0);
        let x = [1.0, 1.0, 0.0, 0.0];
        let mut st = AttnState::default();
        let out = forward(&c, &w, &x, &mut st, 0, None).unwrap();
        assert_eq!(out, [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn selection_matches_dense_and_skips_unselected_keys() {
        let c = cfg(8, 2, 1, 4);
        let w = weights(&c);
        let toks: Vec<Vec<f32>> = (0..4).map(|i| sample(8, 30 + i)).collect();
        let mut st = AttnState::default();
        let mut dense = Vec::new();
        for (p, t) in toks.iter().enumerate() {
            dense.push(forward(&c, &w, t, &mut st, p, None).unwrap());
        }
        // topk >= prefix: the full selection must be bit-identical to dense.
        for (p, t) in toks.iter().enumerate() {
            st.pos = p;
            let sel: Vec<u32> = (0..=p as u32).collect();
            let out = forward(&c, &w, t, &mut st, p, Some(&sel)).unwrap();
            assert_eq!(out, dense[p]);
        }
        // A subset ignores the unselected positions even if their cache is corrupt.
        st.pos = 3;
        let sel = [1u32, 3];
        let clean = forward(&c, &w, &toks[3], &mut st, 3, Some(&sel)).unwrap();
        st.pos = 3;
        for p in [0usize, 2] {
            for i in 0..4 {
                st.kv[p * 8 + i] = 100.0;
                st.kv[p * 8 + 4 + i] = -100.0;
            }
        }
        let dirty = forward(&c, &w, &toks[3], &mut st, 3, Some(&sel)).unwrap();
        assert_eq!(clean, dirty);
    }

    /// Independent f64 transcription of the block: every token of the prefix is
    /// projected from scratch, so it shares no cache or indexing with `forward`.
    fn reference(c: &NemoConfig, w: &AttnW, seq: &[Vec<f32>], p: usize) -> Vec<f64> {
        let hd = c.head_dim;
        let nh = c.n_heads;
        let nkv = c.n_kv_heads;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let matvec64 = |m: &[f32], rows: usize, x: &[f64]| -> Vec<f64> {
            (0..rows)
                .map(|r| {
                    (0..x.len())
                        .map(|j| m[r * x.len() + j] as f64 * x[j])
                        .sum::<f64>()
                })
                .collect()
        };
        let project = |t: usize| -> (Vec<f64>, Vec<f64>) {
            let xt: Vec<f64> = seq[t].iter().map(|&v| v as f64).collect();
            let k = matvec64(&w.wk.as_rows(), kv_dim, &xt);
            let v = matvec64(&w.wv.as_rows(), kv_dim, &xt);
            (k, v)
        };

        let x: Vec<f64> = seq[p].iter().map(|&v| v as f64).collect();
        let q = matvec64(&w.wq.as_rows(), q_dim, &x);
        let cached: Vec<(Vec<f64>, Vec<f64>)> = (0..=p).map(project).collect();

        let scale = 1.0 / (hd as f64).sqrt();
        let group = nh / nkv;
        let mut ctx = vec![0.0f64; q_dim];
        for h in 0..nh {
            let kvh = h / group;
            let scores: Vec<f64> = cached
                .iter()
                .map(|(k, _)| {
                    (0..hd)
                        .map(|i| q[h * hd + i] * k[kvh * hd + i])
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
            let sum: f64 = exps.iter().sum();
            for (e, (_, v)) in exps.iter().zip(&cached) {
                for i in 0..hd {
                    ctx[h * hd + i] += e / sum * v[kvh * hd + i];
                }
            }
        }
        (0..c.dim)
            .map(|r| {
                (0..q_dim)
                    .map(|j| w.wo.get(r, j, q_dim) as f64 * ctx[j])
                    .sum::<f64>()
            })
            .collect()
    }

    #[test]
    fn matches_the_f64_reference() {
        let c = cfg(16, 4, 2, 8);
        let w = weights(&c);
        let seq: Vec<Vec<f32>> = (0..4).map(|i| sample(16, 40 + i)).collect();
        let mut st = AttnState::default();
        let mut incremental = Vec::new();
        for (p, t) in seq.iter().enumerate() {
            let ours = forward(&c, &w, t, &mut st, p, None).unwrap();
            assert_close(&ours, &reference(&c, &w, &seq, p));
            incremental.push(ours);
        }
        // The same sequence in a fresh state: the cache changes nothing.
        let mut fresh = AttnState::default();
        for (p, t) in seq.iter().enumerate() {
            assert_eq!(
                forward(&c, &w, t, &mut fresh, p, None).unwrap(),
                incremental[p]
            );
        }
    }
}

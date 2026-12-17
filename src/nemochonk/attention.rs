//! Attention blocks (C1 owner): 16 query heads x 256, one KV head, RoPE theta 1e4.
//!
//! One block is the Mistral/Megatron attention of `docs/kernel-specs.md` §7.0:
//! q/k/v projections with no bias and no per-head q/k norm, NeoX half-split RoPE
//! over all `head_dim` channels of q and k at theta 1e4 (Q2), an f32 KV cache
//! (Q13), a softmax over the selected key set with scale `1/sqrt(head_dim)`
//! (Q3), and an output projection. `sel` is the DSA hook: `Some` restricts the
//! softmax to those positions (ascending, distinct, within the causal prefix),
//! `None` attends to the whole prefix.
//!
//! The public shape is frozen by `super`. [`AttnW`] holds effective f32
//! weights: dequantizing the BF16 checkpoint weights and applying their block
//! scales is the loader's job (F7 owns the block-scaled matvec), so the
//! attention math is independent of the weight encoding.
//!
//! KV layout (fixed here): position-major, each position storing its
//! `n_kv_heads * head_dim` RoPE'd key values followed by the same number of
//! value values. A rejected draft is rewound with `st.pos -= 1`; the next
//! append overwrites the stale tail.

use anyhow::{Result, ensure};

use super::NemoConfig;

/// Attention weights for one block.
///
/// Every matrix is row-major `[rows, cols]` (row `r` starts at `r * cols`) and
/// holds effective f32 values, the checkpoint's block scale already applied.
#[derive(Debug, Default)]
pub struct AttnW {
    /// Query projection `[n_heads * head_dim, dim]`.
    pub wq: Vec<f32>,
    /// Key projection `[n_kv_heads * head_dim, dim]`.
    pub wk: Vec<f32>,
    /// Value projection `[n_kv_heads * head_dim, dim]`.
    pub wv: Vec<f32>,
    /// Output projection `[dim, n_heads * head_dim]`.
    pub wo: Vec<f32>,
}

impl AttnW {
    const fn empty() -> Self {
        Self {
            wq: Vec::new(),
            wk: Vec::new(),
            wv: Vec::new(),
            wo: Vec::new(),
        }
    }
}

/// An empty block, keeping `AttnW` usable in value position as the unit struct
/// it replaced.
#[allow(non_upper_case_globals)]
pub const AttnW: AttnW = AttnW::empty();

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
    ensure!(
        hd > 0 && hd % 2 == 0,
        "nemochonk: attention head_dim must be even and non-zero, got {hd}"
    );
    ensure!(
        nh > 0 && nkv > 0 && nh % nkv == 0,
        "nemochonk: attention needs n_heads ({nh}) divisible by n_kv_heads ({nkv})"
    );
    ensure!(cfg.dim > 0, "nemochonk: attention needs a non-zero dim");
    ensure!(
        cfg.rope_theta > 0.0,
        "nemochonk: attention needs a positive RoPE theta, got {}",
        cfg.rope_theta
    );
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
    }

    let mut q = vec![0.0f32; q_dim];
    matvec(&w.wq, cfg.dim, x, &mut q);
    let mut k = vec![0.0f32; kv_dim];
    matvec(&w.wk, cfg.dim, x, &mut k);
    let mut v = vec![0.0f32; kv_dim];
    matvec(&w.wv, cfg.dim, x, &mut v);

    let inv_freq: Vec<f64> = (0..hd / 2)
        .map(|j| (cfg.rope_theta as f64).powf(-2.0 * j as f64 / hd as f64))
        .collect();
    for head in q.chunks_exact_mut(hd) {
        rope(head, pos, &inv_freq);
    }
    for head in k.chunks_exact_mut(hd) {
        rope(head, pos, &inv_freq);
    }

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
    let mut scores = vec![0.0f32; positions.len()];
    for h in 0..nh {
        let kvh = h / group;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut m = f32::NEG_INFINITY;
        for (i, &p) in positions.iter().enumerate() {
            let key = &st.kv[p * 2 * kv_dim + kvh * hd..p * 2 * kv_dim + (kvh + 1) * hd];
            scores[i] = dot(key, qh) * scale;
            m = m.max(scores[i]);
        }
        let mut acc = vec![0.0f32; hd];
        let mut sum = 0.0f32;
        for (i, &p) in positions.iter().enumerate() {
            let e = (scores[i] - m).exp();
            sum += e;
            let base = p * 2 * kv_dim + kv_dim + kvh * hd;
            for (a, &vv) in acc.iter_mut().zip(&st.kv[base..base + hd]) {
                *a += e * vv;
            }
        }
        let inv = 1.0 / sum;
        for (c, a) in ctx[h * hd..(h + 1) * hd].iter_mut().zip(&acc) {
            *c = a * inv;
        }
    }

    let mut out = vec![0.0f32; cfg.dim];
    matvec(&w.wo, q_dim, &ctx, &mut out);
    Ok(out)
}

/// `out[r] = dot(w[r, :], x)` for a row-major `[rows, cols]` matrix.
fn matvec(w: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    for (r, o) in out.iter_mut().enumerate() {
        *o = dot(&w[r * cols..(r + 1) * cols], x);
    }
}

/// Ascending-order f32 dot product.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        sum += x * y;
    }
    sum
}

/// NeoX half-split RoPE on one head row at `pos`: channel `j` pairs with
/// `j + len/2` at frequency `theta^(-2j/len)`. Angles are f64, the rotation f32.
fn rope(row: &mut [f32], pos: usize, inv_freq: &[f64]) {
    let half = row.len() / 2;
    for (j, &freq) in inv_freq.iter().enumerate() {
        let (sin, cos) = (pos as f64 * freq).sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        let x0 = row[j];
        let x1 = row[j + half];
        row[j] = x0 * cos - x1 * sin;
        row[j + half] = x0 * sin + x1 * cos;
    }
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
            rope_theta: 1e4,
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
            wq: sample(q_dim * c.dim, 1),
            wk: sample(kv_dim * c.dim, 2),
            wv: sample(kv_dim * c.dim, 3),
            wo: sample(c.dim * q_dim, 4),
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
        assert!(forward(&c, &AttnW, &x, &mut st, 0, None).is_err());

        let mut bad = weights(&c);
        bad.wo.pop();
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
    fn rope_is_half_split_and_norm_preserving() {
        let inv_freq: Vec<f64> = (0..2).map(|j| 1e4f64.powf(-2.0 * j as f64 / 4.0)).collect();
        let mut row = [1.0f32, 0.0, 0.0, 0.0];
        rope(&mut row, 0, &inv_freq);
        assert_eq!(row, [1.0, 0.0, 0.0, 0.0]);
        let mut row = [1.0f32, 1.0, 0.0, 0.0];
        rope(&mut row, 1, &inv_freq);
        assert!((row[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((row[2] - 1.0f32.sin()).abs() < 1e-6);
        assert!((row[1] - 0.01f32.cos()).abs() < 1e-6);
        assert!((row[3] - 0.01f32.sin()).abs() < 1e-6);

        let inv: Vec<f64> = (0..4).map(|j| 1e4f64.powf(-2.0 * j as f64 / 8.0)).collect();
        let mut row = sample(8, 3);
        let before: f32 = row.iter().map(|v| v * v).sum();
        rope(&mut row, 12_345, &inv);
        let after: f32 = row.iter().map(|v| v * v).sum();
        assert!((before - after).abs() <= 1e-6 * before.max(1.0));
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
            wq: vec![0.0; 4 * 2 * 4],
            wk: vec![0.0; 2 * 2 * 4],
            wv: vec![0.0; 2 * 2 * 4],
            wo: vec![0.0; 4 * 4 * 2],
        };
        // v = [x0, 0, 0, x1]: kv head 0 carries [1, 0], kv head 1 [0, 1] for x = [1, 1, 0, 0].
        w.wv[0] = 1.0;
        w.wv[3 * 4 + 1] = 1.0;
        // Read heads 0 and 2 back out.
        w.wo[0] = 1.0;
        w.wo[1 * 8 + 1] = 1.0;
        w.wo[2 * 8 + 4] = 1.0;
        w.wo[3 * 8 + 5] = 1.0;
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
        let rope64 = |row: &mut [f64], pos: usize| {
            let half = row.len() / 2;
            for j in 0..half {
                let angle = pos as f64 * (c.rope_theta as f64).powf(-2.0 * j as f64 / hd as f64);
                let (sin, cos) = angle.sin_cos();
                let (x0, x1) = (row[j], row[j + half]);
                row[j] = x0 * cos - x1 * sin;
                row[j + half] = x0 * sin + x1 * cos;
            }
        };
        let project = |t: usize| -> (Vec<f64>, Vec<f64>) {
            let xt: Vec<f64> = seq[t].iter().map(|&v| v as f64).collect();
            let mut k = matvec64(&w.wk, kv_dim, &xt);
            let v = matvec64(&w.wv, kv_dim, &xt);
            for head in k.chunks_exact_mut(hd) {
                rope64(head, t);
            }
            (k, v)
        };

        let x: Vec<f64> = seq[p].iter().map(|&v| v as f64).collect();
        let mut q = matvec64(&w.wq, q_dim, &x);
        for head in q.chunks_exact_mut(hd) {
            rope64(head, p);
        }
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
                    .map(|j| w.wo[r * q_dim + j] as f64 * ctx[j])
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

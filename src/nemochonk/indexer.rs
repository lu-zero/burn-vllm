//! DSA indexer (C2 owner): top-`topk` key selection on the 8 sparse layers.
//!
//! The contract is `docs/kernel-specs.md` §7.3 and Q4 of
//! `docs/nemochonk-oracle.md`: the token is LayerNormed with `q_input_norm`,
//! projected to `dsa_heads` queries of `dsa_head_dim` by the FP8 block-scaled
//! `wq_b`, each cached key is scored
//! `sum_h ((weights_proj[h] · x) / sqrt(head_dim * n_heads)) * relu(q_h · k)`,
//! and the highest `min(topk, pos + 1)` positions are returned ascending.
//! Keys and head weights come from the unnormalized block input; only the
//! query passes through `q_input_norm`.
//!
//! Cache contract: `k_cache` is the indexer key cache, position-major
//! `[rows, dsa_head_dim]`, row `j` holding the normalized key of position `j`
//! ([`IndexerW::key`]). Like the attention KV cache it holds the current
//! position when [`select`] runs and may carry a stale tail after a rewind, so
//! only rows `0..=pos` are read. `select` never writes it: the caller appends
//! the current token's key first.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use anyhow::{Result, ensure};

use super::NemoConfig;
use super::fp8;

/// Indexer norm epsilon (`dsa.indexer`, 1e-6 in §7.0), not the decoder's
/// `norm_eps` (1e-5).
const INDEXER_EPS: f32 = 1e-6;

/// Indexer weights for one sparse block.
///
/// Shapes relative to [`NemoConfig`]: `d = dim`, `h = dsa_heads`,
/// `n = dsa_head_dim`. Every matrix is row-major `[rows, cols]`.
#[derive(Debug, Default, Clone)]
pub struct IndexerW {
    /// `wq_b` BF16 bits `[h * n, d]` (FP8 block-scaled).
    pub wq_b: Vec<u16>,
    /// `wq_b` UE8M0 block scales `[h * n, d / 32]`.
    pub wq_b_qscale: Vec<f32>,
    /// `wk` effective f32 `[n, d]`.
    pub wk: Vec<f32>,
    /// `weights_proj` effective f32 `[h, d]`.
    pub weights_proj: Vec<f32>,
    /// `q_input_norm` weight `[d]`.
    pub q_norm: Vec<f32>,
    /// `q_input_norm` bias `[d]`.
    pub q_norm_bias: Vec<f32>,
    /// `k_norm` weight `[n]`.
    pub k_norm: Vec<f32>,
    /// `k_norm` bias `[n]`.
    pub k_norm_bias: Vec<f32>,
}

impl IndexerW {
    const fn empty() -> Self {
        Self {
            wq_b: Vec::new(),
            wq_b_qscale: Vec::new(),
            wk: Vec::new(),
            weights_proj: Vec::new(),
            q_norm: Vec::new(),
            q_norm_bias: Vec::new(),
            k_norm: Vec::new(),
            k_norm_bias: Vec::new(),
        }
    }

    /// The normalized indexer key of one token: `k_norm(wk @ x)` from the
    /// unnormalized block input. The caller caches it per position.
    pub fn key(&self, cfg: &NemoConfig, x: &[f32]) -> Result<Vec<f32>> {
        let dim = cfg.dim;
        check_weights(cfg, self)?;
        ensure!(
            x.len() == dim,
            "nemochonk dsa: key input has {} values, expected {dim}",
            x.len()
        );

        let raw = matvec(&self.wk, dim, x);
        Ok(layer_norm(
            &raw,
            &self.k_norm,
            &self.k_norm_bias,
            INDEXER_EPS,
        ))
    }
}

/// An empty block, keeping `IndexerW` usable in value position as the unit
/// struct it replaced.
#[allow(non_upper_case_globals)]
pub const IndexerW: IndexerW = IndexerW::empty();

/// Fills `out` with the selected key positions and returns how many were written.
///
/// `k_cache` is the indexer key cache in the layout described on the module:
/// at least `pos + 1` rows of `cfg.dsa_head_dim` values, the current position
/// included. `out` is sized by the caller and must hold at least
/// `min(cfg.dsa_topk, pos + 1)` entries; only that prefix is written.
pub fn select(
    cfg: &NemoConfig,
    w: &IndexerW,
    x: &[f32],
    k_cache: &[f32],
    pos: usize,
    out: &mut [u32],
) -> Result<usize> {
    let dim = cfg.dim;
    let h = cfg.dsa_heads;
    let n = cfg.dsa_head_dim;
    let topk = cfg.dsa_topk;
    check_weights(cfg, w)?;
    ensure!(topk > 0, "nemochonk dsa: topk must be non-zero");
    ensure!(
        x.len() == dim,
        "nemochonk dsa: input has {} values, expected {dim}",
        x.len()
    );
    ensure!(
        pos < u32::MAX as usize,
        "nemochonk dsa: position {pos} does not fit a u32 index"
    );

    let rows = pos
        .checked_add(1)
        .and_then(|p| p.checked_mul(n))
        .ok_or_else(|| anyhow::anyhow!("nemochonk dsa: position {pos} overflows the key cache"))?;
    ensure!(
        k_cache.len() >= rows,
        "nemochonk dsa: key cache has {} values, needs {rows} for position {pos}",
        k_cache.len()
    );
    ensure!(
        k_cache.len().is_multiple_of(n),
        "nemochonk dsa: key cache has {} values, not whole rows of {n}",
        k_cache.len()
    );

    let count = topk.min(pos + 1);
    ensure!(
        out.len() >= count,
        "nemochonk dsa: output has {} slots, needs {count} for position {pos} with topk {topk}",
        out.len()
    );

    let xn = layer_norm(x, &w.q_norm, &w.q_norm_bias, INDEXER_EPS);
    let mut q = vec![0.0f32; h * n];
    fp8::block_matvec(&w.wq_b, &w.wq_b_qscale, h * n, dim, &xn, &mut q)?;
    let wts = head_weights(w, x, h, n, dim);

    // Keep the `count` best keys in a heap whose top is the worst kept one:
    // lowest score first, and on exact ties the highest index (so lower
    // indices win).
    let mut heap = BinaryHeap::with_capacity(count + 1);
    for j in 0..=pos {
        let k = &k_cache[j * n..(j + 1) * n];
        let mut score = 0.0f32;
        for (i, &wh) in wts.iter().enumerate() {
            let d = dot(&q[i * n..(i + 1) * n], k);
            ensure!(
                d.is_finite(),
                "nemochonk dsa: key {j} head {i} dot is not finite ({d})"
            );
            score += wh * d.max(0.0);
        }
        ensure!(
            score.is_finite(),
            "nemochonk dsa: score of key {j} is not finite ({score})"
        );
        heap.push(Candidate {
            score: if score == 0.0 { 0.0 } else { score },
            index: j as u32,
        });
        if heap.len() > count {
            heap.pop();
        }
    }

    let mut picked: Vec<u32> = heap.into_iter().map(|c| c.index).collect();
    picked.sort_unstable();
    for (slot, &index) in out.iter_mut().zip(&picked) {
        *slot = index;
    }
    Ok(count)
}

/// A scored key. [`Ord`] is reversed on the score so a max-heap pops the worst
/// candidate: lowest score, and the highest index among exact ties.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    score: f32,
    index: u32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then(self.index.cmp(&other.index))
    }
}

/// The per-head score factors `(weights_proj[h] · x) / sqrt(head_dim * heads)`
/// from the unnormalized block input.
fn head_weights(w: &IndexerW, x: &[f32], heads: usize, head_dim: usize, dim: usize) -> Vec<f32> {
    let wscale = 1.0 / ((head_dim * heads) as f32).sqrt();
    (0..heads)
        .map(|i| wscale * dot(&w.weights_proj[i * dim..(i + 1) * dim], x))
        .collect()
}

/// LayerNorm with bias: mean-centered, biased variance, `eps` inside the sqrt.
fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let len = x.len() as f32;
    let mean = x.iter().sum::<f32>() / len;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / len;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, v)| (v - mean) * inv * w[i] + b[i])
        .collect()
}

/// `out[r] = dot(w[r, :], x)` for a row-major `[rows, cols]` matrix.
fn matvec(w: &[f32], cols: usize, x: &[f32]) -> Vec<f32> {
    w.chunks_exact(cols).map(|row| dot(row, x)).collect()
}

/// Ascending-order f32 dot product.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        sum += x * y;
    }
    sum
}

fn expect_len(name: &str, got: usize, want: usize) -> Result<()> {
    ensure!(
        got == want,
        "nemochonk dsa: {name} has {got} values, expected {want}"
    );
    Ok(())
}

/// Validates every indexer tensor against the geometry in `cfg`.
fn check_weights(cfg: &NemoConfig, w: &IndexerW) -> Result<()> {
    let (dim, h, n) = (cfg.dim, cfg.dsa_heads, cfg.dsa_head_dim);
    ensure!(
        dim > 0 && h > 0 && n > 0,
        "nemochonk dsa: weights need non-zero dim, heads and head dim"
    );
    expect_len("wq_b", w.wq_b.len(), h * n * dim)?;
    expect_len(
        "wq_b qscale",
        w.wq_b_qscale.len(),
        h * n * (dim / fp8::BLOCK),
    )?;
    expect_len("wk", w.wk.len(), n * dim)?;
    expect_len("weights_proj", w.weights_proj.len(), h * dim)?;
    expect_len("q_input_norm", w.q_norm.len(), dim)?;
    expect_len("q_input_norm bias", w.q_norm_bias.len(), dim)?;
    expect_len("k_norm", w.k_norm.len(), n)?;
    expect_len("k_norm bias", w.k_norm_bias.len(), n)
}

#[cfg(test)]
mod tests {
    use super::*;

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

        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32() * scale).collect()
        }
    }

    /// Round to nearest even, for BF16 weight fixtures.
    fn to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    /// Small but non-degenerate: 2 indexer heads of 4, top-3, width 64.
    fn cfg() -> NemoConfig {
        NemoConfig {
            dim: 64,
            dsa_heads: 2,
            dsa_head_dim: 4,
            dsa_topk: 3,
            ..Default::default()
        }
    }

    fn weights(c: &NemoConfig, rng: &mut Lcg) -> IndexerW {
        let (dim, h, n) = (c.dim, c.dsa_heads, c.dsa_head_dim);
        IndexerW {
            wq_b: (0..h * n * dim).map(|_| to_bf16(rng.f32() * 0.5)).collect(),
            wq_b_qscale: (0..h * n * (dim / fp8::BLOCK))
                .map(|i| 2f32.powi(-((i % 4) as i32)))
                .collect(),
            wk: rng.vec(n * dim, 0.5),
            weights_proj: rng.vec(h * dim, 0.5),
            q_norm: (0..dim).map(|i| 0.5 + 0.01 * i as f32).collect(),
            q_norm_bias: rng.vec(dim, 0.1),
            k_norm: (0..n).map(|i| 0.5 + 0.1 * i as f32).collect(),
            k_norm_bias: rng.vec(n, 0.1),
        }
    }

    fn sequence(c: &NemoConfig, len: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut rng = Lcg::new(seed);
        (0..len).map(|_| rng.vec(c.dim, 1.0)).collect()
    }

    /// The indexer key cache after positions `0..=upto`.
    fn cache(w: &IndexerW, c: &NemoConfig, seq: &[Vec<f32>], upto: usize) -> Vec<f32> {
        let mut k = Vec::new();
        for x in &seq[..=upto] {
            k.extend(w.key(c, x).unwrap());
        }
        k
    }

    /// f64 LayerNorm with bias over already-f64 input.
    fn ln64(x: &[f64], w: &[f32], b: &[f32], eps: f64) -> Vec<f64> {
        let len = x.len() as f64;
        let mean = x.iter().sum::<f64>() / len;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / len;
        let inv = 1.0 / (var + eps).sqrt();
        x.iter()
            .enumerate()
            .map(|(i, v)| (v - mean) * inv * f64::from(w[i]) + f64::from(b[i]))
            .collect()
    }

    /// Independent f64 transcription of §7.3: keys are projected from each
    /// token's unnormalized input from scratch, sharing neither the cache nor
    /// `key()` with `select`.
    fn reference_scores(c: &NemoConfig, w: &IndexerW, seq: &[Vec<f32>], pos: usize) -> Vec<f64> {
        let (dim, h, n) = (c.dim, c.dsa_heads, c.dsa_head_dim);
        let eps = f64::from(INDEXER_EPS);
        let xn: Vec<f64> = {
            let x: Vec<f64> = seq[pos].iter().map(|&v| f64::from(v)).collect();
            ln64(&x, &w.q_norm, &w.q_norm_bias, eps)
        };
        let keys: Vec<Vec<f64>> = seq[..=pos]
            .iter()
            .map(|x| {
                let x: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
                let raw: Vec<f64> = (0..n)
                    .map(|r| (0..dim).map(|j| f64::from(w.wk[r * dim + j]) * x[j]).sum())
                    .collect();
                ln64(&raw, &w.k_norm, &w.k_norm_bias, eps)
            })
            .collect();
        let nb = dim / fp8::BLOCK;
        let q: Vec<f64> = (0..h * n)
            .map(|r| {
                (0..dim)
                    .map(|j| {
                        f64::from(fp8::bf16_to_f32(w.wq_b[r * dim + j]))
                            * f64::from(w.wq_b_qscale[r * nb + j / fp8::BLOCK])
                            * xn[j]
                    })
                    .sum()
            })
            .collect();
        let wscale = 1.0 / ((n * h) as f64).sqrt();
        let wts: Vec<f64> = (0..h)
            .map(|i| {
                wscale
                    * (0..dim)
                        .map(|j| f64::from(w.weights_proj[i * dim + j]) * f64::from(seq[pos][j]))
                        .sum::<f64>()
            })
            .collect();
        (0..=pos)
            .map(|p| {
                (0..h)
                    .map(|i| {
                        let d: f64 = (0..n).map(|j| q[i * n + j] * keys[p][j]).sum();
                        wts[i] * d.max(0.0)
                    })
                    .sum()
            })
            .collect()
    }

    /// Brute-force top-k: sort descending by score, ties to the lower index,
    /// then return the kept indices ascending.
    fn expected(scores: &[f64], topk: usize) -> Vec<u32> {
        let mut idx: Vec<usize> = (0..scores.len()).collect();
        idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        idx.truncate(topk.min(scores.len()));
        idx.sort_unstable();
        idx.into_iter().map(|i| i as u32).collect()
    }

    fn run(c: &NemoConfig, w: &IndexerW, x: &[f32], k: &[f32], pos: usize) -> (usize, Vec<u32>) {
        let mut out = vec![u32::MAX; c.dsa_topk];
        let count = select(c, w, x, k, pos, &mut out).unwrap();
        out.truncate(count);
        (count, out)
    }

    #[test]
    fn topk_matches_brute_force_on_small_prefixes() {
        let c = cfg();
        let mut rng = Lcg::new(5);
        let w = weights(&c, &mut rng);
        let seq = sequence(&c, 6, 6);
        for pos in 0..6 {
            let k = cache(&w, &c, &seq, pos);
            let (count, got) = run(&c, &w, &seq[pos], &k, pos);
            let want = expected(&reference_scores(&c, &w, &seq, pos), c.dsa_topk);
            assert_eq!(count, want.len(), "pos {pos}");
            assert_eq!(got, want, "pos {pos}");
        }
    }

    #[test]
    fn output_is_ascending_and_distinct() {
        let c = cfg();
        let mut rng = Lcg::new(7);
        let w = weights(&c, &mut rng);
        let seq = sequence(&c, 8, 8);
        for pos in 0..8 {
            let k = cache(&w, &c, &seq, pos);
            let (count, got) = run(&c, &w, &seq[pos], &k, pos);
            assert_eq!(count, c.dsa_topk.min(pos + 1));
            assert!(got.windows(2).all(|p| p[0] < p[1]), "pos {pos}: {got:?}");
            assert!(got.iter().all(|&i| (i as usize) <= pos));
            let mut uniq = got.clone();
            uniq.dedup();
            assert_eq!(uniq, got);
        }
    }

    #[test]
    fn short_prefix_selects_every_key() {
        let mut c = cfg();
        c.dsa_topk = 8;
        let mut rng = Lcg::new(9);
        let w = weights(&c, &mut rng);
        let seq = sequence(&c, 3, 10);
        for pos in 0..3 {
            let k = cache(&w, &c, &seq, pos);
            let (count, got) = run(&c, &w, &seq[pos], &k, pos);
            assert_eq!(count, pos + 1);
            assert_eq!(got, (0..=pos as u32).collect::<Vec<_>>());
        }
    }

    #[test]
    fn exact_ties_keep_the_lower_index() {
        let c = cfg();
        let mut rng = Lcg::new(11);
        let mut w = weights(&c, &mut rng);
        w.wq_b.iter_mut().for_each(|v| *v = 0);
        let seq = sequence(&c, 6, 12);
        let k = cache(&w, &c, &seq, 5);
        let (count, got) = run(&c, &w, &seq[5], &k, 5);
        assert_eq!(count, c.dsa_topk);
        assert_eq!(got, vec![0, 1, 2]);
    }

    #[test]
    fn selection_is_deterministic_and_ignores_the_stale_tail() {
        let c = cfg();
        let mut rng = Lcg::new(13);
        let w = weights(&c, &mut rng);
        let seq = sequence(&c, 6, 14);
        let full = cache(&w, &c, &seq, 5);
        let pos = 2;
        let short = &full[..(pos + 1) * c.dsa_head_dim];
        let a = run(&c, &w, &seq[pos], short, pos);
        let b = run(&c, &w, &seq[pos], short, pos);
        let c2 = run(&c, &w, &seq[pos], &full, pos);
        assert_eq!(a, b);
        assert_eq!(a, c2);
    }

    #[test]
    fn rejects_bad_shapes_positions_and_inputs() {
        let c = cfg();
        let mut rng = Lcg::new(17);
        let w = weights(&c, &mut rng);
        let seq = sequence(&c, 3, 18);
        let k = cache(&w, &c, &seq, 2);
        let x = &seq[2];
        let mut out = vec![0u32; c.dsa_topk];

        // Position beyond the cache, empty cache, partial row.
        assert!(select(&c, &w, x, &k, 3, &mut out).is_err());
        assert!(select(&c, &w, x, &[], 0, &mut out).is_err());
        assert!(select(&c, &w, x, &k[..k.len() - 1], 2, &mut out).is_err());

        // Wrong input width, weight sizes, output capacity.
        assert!(select(&c, &w, &x[..c.dim - 1], &k, 2, &mut out).is_err());
        assert!(select(&c, &w, x, &k, 2, &mut out[..1]).is_err());
        let mut bad = w.clone();
        bad.wk.pop();
        assert!(select(&c, &bad, x, &k, 2, &mut out).is_err());
        let mut bad = w.clone();
        bad.wq_b_qscale[0] = 3.0;
        assert!(select(&c, &bad, x, &k, 2, &mut out).is_err());

        // topk == 0 is rejected, and so is the all-default scaffold config.
        let mut zero = c.clone();
        zero.dsa_topk = 0;
        assert!(select(&zero, &w, x, &k, 2, &mut out).is_err());
        let empty = NemoConfig::default();
        assert!(select(&empty, &IndexerW, &[], &[], 0, &mut out).is_err());

        // A NaN anywhere in the scored path is an error, not last place.
        let mut nan_x = x.clone();
        nan_x[3] = f32::NAN;
        assert!(select(&c, &w, &nan_x, &k, 2, &mut out).is_err());
        let mut nan_k = k.clone();
        nan_k[2 * c.dsa_head_dim] = f32::NAN;
        assert!(select(&c, &w, x, &nan_k, 2, &mut out).is_err());
    }

    #[test]
    fn key_is_a_normalized_projection() {
        let c = cfg();
        let mut rng = Lcg::new(19);
        let w = weights(&c, &mut rng);
        let x = sequence(&c, 1, 20).remove(0);
        let k = w.key(&c, &x).unwrap();
        assert_eq!(k.len(), c.dsa_head_dim);
        assert!(k.iter().all(|v| v.is_finite()));
        // The k_norm output with unit weight and zero bias has zero mean and
        // unit variance.
        let mut plain = w.clone();
        plain.k_norm.iter_mut().for_each(|v| *v = 1.0);
        plain.k_norm_bias.iter_mut().for_each(|b| *b = 0.0);
        let k = plain.key(&c, &x).unwrap();
        let mean = k.iter().sum::<f32>() / k.len() as f32;
        let var = k.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / k.len() as f32;
        assert!(mean.abs() < 1e-5, "mean {mean}");
        assert!((var - 1.0).abs() < 1e-3, "var {var}");

        // Keys come from the unnormalized input: q_input_norm is query-only.
        let mut other_norm = w.clone();
        other_norm.q_norm.iter_mut().for_each(|v| *v *= 3.0);
        other_norm.q_norm_bias.iter_mut().for_each(|b| *b -= 1.0);
        assert_eq!(w.key(&c, &x).unwrap(), other_norm.key(&c, &x).unwrap());

        assert!(w.key(&c, &x[..c.dim - 1]).is_err());
        assert!(IndexerW.key(&c, &x).is_err());
    }

    #[test]
    fn head_weights_carry_the_attention_scale() {
        let c = cfg();
        let mut rng = Lcg::new(21);
        let w = weights(&c, &mut rng);
        let x = sequence(&c, 1, 22).remove(0);
        let got = head_weights(&w, &x, c.dsa_heads, c.dsa_head_dim, c.dim);
        let wscale = 1.0 / ((c.dsa_head_dim * c.dsa_heads) as f64).sqrt();
        for (i, &g) in got.iter().enumerate() {
            let raw: f64 = (0..c.dim)
                .map(|j| f64::from(w.weights_proj[i * c.dim + j]) * f64::from(x[j]))
                .sum();
            let want = wscale * raw;
            assert!(
                (f64::from(g) - want).abs() <= 1e-4 * want.abs() + 1e-6,
                "head {i}: {g} vs {want}"
            );
        }
    }
}

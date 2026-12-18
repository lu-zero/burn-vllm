//! Dense squared-ReLU FFN (C5 owner) with the tanh clamp at scale 16.
//!
//! The public shape is frozen by `super`; C5 adds the weight fields and the
//! forward here. The numeric contract is `docs/kernel-specs.md` §7.5: two FP8
//! block-scaled projections with `srelu` between them.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use super::NemoConfig;
use super::fp8;
use super::gdp::{self, PackedMode, PackedW};

/// Clamp scale `s` of the squared-ReLU activation
/// (`squared_relu_tanh_clamp_scale`, 16).
pub const SRELU_CLAMP: f32 = 16.0;

/// Dense FFN weights for one block.
///
/// `w1` is `[ffn_hidden, dim]` and `w2` is `[dim, ffn_hidden]`, both BF16 bits
/// with one UE8M0 scale per 32 inputs (`qs1 [ffn_hidden, dim/32]`,
/// `qs2 [dim, ffn_hidden/32]`).
#[derive(Debug, Default, Clone)]
pub struct FfnW {
    /// `ffn.ffn.w1` `[ffn_hidden, dim]`.
    pub w1: Fp8Proj,
    /// `ffn.ffn.w2` `[dim, ffn_hidden]`.
    pub w2: Fp8Proj,
}

/// One FP8-block-scaled projection: BF16 bits plus UE8M0 scales, or the
/// checkpoint's packed GGML blocks (opt-in through `NEMO_PACKED`).
#[derive(Debug, Clone, PartialEq)]
pub enum Fp8Proj {
    F32 { w: Vec<u16>, qs: Vec<f32> },
    Packed(PackedW),
}

impl Default for Fp8Proj {
    fn default() -> Self {
        Self::F32 {
            w: Vec::new(),
            qs: Vec::new(),
        }
    }
}

impl Fp8Proj {
    pub fn f32(w: Vec<u16>, qs: Vec<f32>) -> Self {
        Self::F32 { w, qs }
    }

    pub fn weights_len(&self) -> usize {
        match self {
            Fp8Proj::F32 { w, .. } => w.len(),
            Fp8Proj::Packed(p) => p.rows() * p.cols(),
        }
    }

    pub fn scales_len(&self) -> usize {
        match self {
            Fp8Proj::F32 { qs, .. } => qs.len(),
            Fp8Proj::Packed(p) => p.rows() * (p.cols() / fp8::BLOCK),
        }
    }

    /// BF16 bits and scales of the exact representation (tests and references).
    pub fn as_f32(&self) -> (&[u16], &[f32]) {
        match self {
            Fp8Proj::F32 { w, qs } => (w, qs),
            Fp8Proj::Packed(_) => panic!("packed FP8 rows are not addressable"),
        }
    }

    pub fn as_f32_mut(&mut self) -> (&mut [u16], &mut [f32]) {
        match self {
            Fp8Proj::F32 { w, qs } => (w, qs),
            Fp8Proj::Packed(_) => panic!("packed FP8 rows are not addressable"),
        }
    }

    /// `out[r] = qscale[r,b] * sum_j bf16(w[r,j]) * x[j]`, or the packed dot.
    pub fn matvec(&self, rows: usize, cols: usize, x: &[f32], out: &mut [f32]) -> Result<()> {
        match self {
            Fp8Proj::F32 { w, qs } => fp8::block_matvec(w, qs, rows, cols, x, out),
            Fp8Proj::Packed(p) => {
                if gdp::packed_q8k() && gdp::has_q8k_kernel(p.ty()) {
                    let q = crate::q8k::quantize_q8_k_blocks(x).expect("K-quant row width");
                    op_rows(out, |r, o| {
                        gdp::with_scratch(9, |s| {
                            let (lanes, obuf) = s.split_at_mut(8);
                            gdp::kquant_row_multi(p.ty(), p.row(r), &q, 1, &mut obuf[..1], lanes);
                            *o = obuf[0];
                        });
                    });
                    return Ok(());
                }
                ensure!(
                    p.mode() == PackedMode::Q8,
                    "nemochonk: exact packing is not supported for FP8-blocked rows"
                );
                let qx = crate::cpu_moe::QuantX::from_f32(x);
                op_rows(out, |r, o| *o = p.q8_row(r, &qx, x));
                Ok(())
            }
        }
    }

    /// `T` tokens through the same projection.
    pub fn matvec_tokens<const T: usize>(
        &self,
        rows: usize,
        cols: usize,
        xs: &[&[f32]; T],
    ) -> Result<[Vec<f32>; T]> {
        match self {
            Fp8Proj::F32 { w, qs } => fp8::block_matmul_tokens(w, qs, rows, cols, xs),
            Fp8Proj::Packed(p) => {
                if gdp::packed_q8k() && gdp::has_q8k_kernel(p.ty()) {
                    let q = gdp::q8k_blocks(xs).expect("Q8_K blocks");
                    let mut out = vec![[0.0f32; T]; rows];
                    if gdp::q6k_tile_tokens(p, &q, &mut out) {
                        return Ok(std::array::from_fn(|t| out.iter().map(|a| a[t]).collect()));
                    }
                    out.par_iter_mut().enumerate().for_each(|(r, o)| {
                        gdp::with_scratch(9 * T, |s| {
                            let (lanes, obuf) = s.split_at_mut(8 * T);
                            gdp::kquant_row_multi(p.ty(), p.row(r), &q, T, &mut obuf[..T], lanes);
                            o.copy_from_slice(&obuf[..T]);
                        });
                    });
                    return Ok(std::array::from_fn(|t| out.iter().map(|a| a[t]).collect()));
                }
                ensure!(
                    p.mode() == PackedMode::Q8,
                    "nemochonk: exact packing is not supported for FP8-blocked rows"
                );
                let qxs: Vec<crate::cpu_moe::QuantX> = xs
                    .iter()
                    .map(|x| crate::cpu_moe::QuantX::from_f32(x))
                    .collect();
                let mut out = vec![[0.0f32; T]; rows];
                out.par_iter_mut().enumerate().for_each(|(r, o)| {
                    for (t, x) in xs.iter().enumerate() {
                        o[t] = p.q8_row(r, &qxs[t], x);
                    }
                });
                Ok(std::array::from_fn(|t| out.iter().map(|a| a[t]).collect()))
            }
        }
    }
}

/// Parallel row map.
fn op_rows(out: &mut [f32], f: impl Fn(usize, &mut f32) + Sync + Send) {
    out.par_iter_mut().enumerate().for_each(|(r, o)| f(r, o));
}

/// `srelu(h) = (s * tanh(relu(h) / s))^2` with `s = 16` (§7.5).
///
/// Negative input gives exactly zero and the output is bounded by `s^2 = 256`.
/// NaN propagates, as `relu` does in the reference frameworks.
pub fn srelu(h: f32) -> f32 {
    if h.is_nan() {
        return h;
    }
    let c = SRELU_CLAMP * (h.max(0.0) / SRELU_CLAMP).tanh();
    c * c
}

/// One squared-ReLU FFN applied to `x` (`[dim]`).
pub fn forward(cfg: &NemoConfig, w: &FfnW, x: &[f32]) -> Result<Vec<f32>> {
    let dim = cfg.dim;
    let hidden = cfg.ffn_hidden;
    ensure!(
        dim > 0 && hidden > 0,
        "nemochonk: dense FFN needs non-zero dim and ffn_hidden"
    );
    ensure!(
        x.len() == dim,
        "nemochonk: dense FFN input has {} values, expected {dim}",
        x.len()
    );

    let mut h = vec![0.0f32; hidden];
    w.w1.matvec(hidden, dim, x, &mut h)?;
    for v in &mut h {
        *v = srelu(*v);
    }
    let mut y = vec![0.0f32; dim];
    w.w2.matvec(dim, hidden, &h, &mut y)?;
    Ok(y)
}

/// `T` tokens through one squared-ReLU FFN: the projections read each weight
/// row once for all tokens; each token's chain is [`forward`]'s.
pub fn forward_batch<const T: usize>(
    cfg: &NemoConfig,
    w: &FfnW,
    xs: &[&[f32]; T],
) -> Result<[Vec<f32>; T]> {
    let dim = cfg.dim;
    let hidden = cfg.ffn_hidden;
    ensure!(
        dim > 0 && hidden > 0,
        "nemochonk: dense FFN needs non-zero dim and ffn_hidden"
    );
    for x in xs {
        ensure!(
            x.len() == dim,
            "nemochonk: dense FFN input has {} values, expected {dim}",
            x.len()
        );
    }
    let mut hs = w.w1.matvec_tokens(hidden, dim, xs)?;
    for h in &mut hs {
        for v in h.iter_mut() {
            *v = srelu(*v);
        }
    }
    let refs: [&[f32]; T] = std::array::from_fn(|t| hs[t].as_slice());
    w.w2.matvec_tokens(dim, hidden, &refs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::fp8::bf16_to_f32;

    /// Deterministic weights in `[-1, 1)` without a rand dependency.
    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        }

        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32() * scale).collect()
        }
    }

    /// Round to nearest even, for building BF16 fixtures from f32 values.
    fn to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    /// One block of 32 inputs, 64 hidden: the smallest shape the FP8 path takes.
    fn cfg() -> NemoConfig {
        NemoConfig {
            dim: 32,
            ffn_hidden: 64,
            ..Default::default()
        }
    }

    fn weights(c: &NemoConfig, rng: &mut Lcg) -> FfnW {
        let (d, h) = (c.dim, c.ffn_hidden);
        FfnW {
            w1: Fp8Proj::f32(
                (0..h * d).map(|_| to_bf16(rng.f32() * 2.0)).collect(),
                (0..h * (d / 32))
                    .map(|i| 2f32.powi(-((i % 5) as i32)))
                    .collect(),
            ),
            w2: Fp8Proj::f32(
                (0..d * h).map(|_| to_bf16(rng.f32() * 2.0)).collect(),
                (0..d * (h / 32))
                    .map(|i| 2f32.powi(-((i % 4) as i32)))
                    .collect(),
            ),
        }
    }

    /// Dequant-then-dot in f64 with the activation also evaluated in f64.
    fn reference_f64(c: &NemoConfig, w: &FfnW, x: &[f32]) -> Vec<f64> {
        let (d, h) = (c.dim, c.ffn_hidden);
        let s = f64::from(SRELU_CLAMP);
        let act: Vec<f64> = (0..h)
            .map(|r| {
                let mut z = 0.0f64;
                for j in 0..d {
                    let wq = f64::from(bf16_to_f32(w.w1.as_f32().0[r * d + j]))
                        * f64::from(w.w1.as_f32().1[r * (d / 32) + j / 32]);
                    z += wq * f64::from(x[j]);
                }
                let t = s * (z.max(0.0) / s).tanh();
                t * t
            })
            .collect();
        (0..d)
            .map(|r| {
                (0..h)
                    .map(|j| {
                        f64::from(bf16_to_f32(w.w2.as_f32().0[r * h + j]))
                            * f64::from(w.w2.as_f32().1[r * (h / 32) + j / 32])
                            * act[j]
                    })
                    .sum()
            })
            .collect()
    }

    #[test]
    fn activation_edge_cases() {
        assert_eq!(srelu(-1.0), 0.0);
        assert_eq!(srelu(-1e6), 0.0);
        assert_eq!(srelu(f32::NEG_INFINITY), 0.0);
        assert_eq!(srelu(0.0), 0.0);

        // (16 tanh 1)^2, the documented value at the clamp boundary.
        let at16 = srelu(16.0);
        assert!((at16 - 148.486).abs() < 1e-2, "srelu(16) = {at16}");

        // The tanh saturates: large inputs approach exactly s^2.
        assert_eq!(srelu(1e6), 256.0);
        assert_eq!(srelu(f32::INFINITY), 256.0);
        assert!(srelu(f32::NAN).is_nan());
    }

    #[test]
    fn activation_is_continuous_monotone_and_bounded() {
        // Near zero the tanh is linear, so srelu behaves like h^2.
        assert!((srelu(1e-3) - 1e-6).abs() < 1e-9, "{}", srelu(1e-3));
        let mut prev = 0.0f32;
        let mut h = -10.0f32;
        while h <= 100.0 {
            let v = srelu(h);
            assert!(v >= prev, "not monotone at {h}: {v} < {prev}");
            assert!((0.0..=256.0).contains(&v), "out of range at {h}: {v}");
            prev = v;
            h += 0.5;
        }
    }

    #[test]
    fn forward_matches_f64_reference() {
        let c = cfg();
        let mut rng = Lcg::new(7);
        let w = weights(&c, &mut rng);
        let x = rng.vec(c.dim, 2.0);
        let got = forward(&c, &w, &x).unwrap();
        let want = reference_f64(&c, &w, &x);
        assert_eq!(got.len(), c.dim);
        for (i, (g, r)) in got.iter().zip(&want).enumerate() {
            let err = (*g as f64 - r).abs();
            assert!(
                err <= 1e-4 * r.abs() + 1e-6,
                "row {i}: {g} vs {r} (err {err})"
            );
        }
    }

    #[test]
    fn identity_weights_reproduce_the_activation() {
        let c = NemoConfig {
            dim: 32,
            ffn_hidden: 32,
            ..Default::default()
        };
        let identity: Vec<u16> = (0..32 * 32)
            .map(|i| if i / 32 == i % 32 { to_bf16(1.0) } else { 0 })
            .collect();
        let w = FfnW {
            w1: Fp8Proj::f32(identity.clone(), vec![1.0; 32]),
            w2: Fp8Proj::f32(identity, vec![1.0; 32]),
        };
        let x: Vec<f32> = (0..32)
            .map(|i| [-5.0, -1.0, 0.0, 1e-6, 1.0, 16.0, 1e6][i % 7])
            .collect();
        let y = forward(&c, &w, &x).unwrap();
        for (i, (v, h)) in y.iter().zip(&x).enumerate() {
            assert_eq!(*v, srelu(*h), "index {i}");
        }
    }

    #[test]
    fn rejects_bad_shapes() {
        let c = cfg();
        let mut rng = Lcg::new(1);
        let w = weights(&c, &mut rng);
        let x = rng.vec(c.dim, 1.0);

        assert!(forward(&c, &w, &x[..c.dim - 1]).is_err());
        assert!(forward(&c, &FfnW::default(), &x).is_err());
        assert!(forward(&NemoConfig::default(), &w, &[]).is_err());

        for (bad, name) in [
            (
                FfnW {
                    w1: Fp8Proj::f32(
                        w.w1.as_f32().0[..w.w1.as_f32().0.len() - 1].to_vec(),
                        w.w1.as_f32().1.to_vec(),
                    ),
                    ..w.clone()
                },
                "w1",
            ),
            (
                FfnW {
                    w1: Fp8Proj::f32(
                        w.w1.as_f32().0.to_vec(),
                        w.w1.as_f32().1[..w.w1.as_f32().1.len() - 1].to_vec(),
                    ),
                    ..w.clone()
                },
                "qs1",
            ),
            (
                FfnW {
                    w2: Fp8Proj::f32(
                        w.w2.as_f32().0[..w.w2.as_f32().0.len() - 1].to_vec(),
                        w.w2.as_f32().1.to_vec(),
                    ),
                    ..w.clone()
                },
                "w2",
            ),
            (
                FfnW {
                    w2: Fp8Proj::f32(
                        w.w2.as_f32().0.to_vec(),
                        w.w2.as_f32().1[..w.w2.as_f32().1.len() - 1].to_vec(),
                    ),
                    ..w.clone()
                },
                "qs2",
            ),
        ] {
            assert!(forward(&c, &bad, &x).is_err(), "{name} was accepted");
        }

        // The FP8 block path requires a multiple of 32 inputs.
        let odd = NemoConfig {
            dim: 30,
            ffn_hidden: 64,
            ..Default::default()
        };
        let w_odd = FfnW {
            w1: Fp8Proj::f32(vec![0; 64 * 30], vec![1.0; 64]),
            w2: Fp8Proj::f32(vec![0; 30 * 64], vec![1.0; 30 * 2]),
        };
        assert!(forward(&odd, &w_odd, &vec![0.0; 30]).is_err());
    }
}

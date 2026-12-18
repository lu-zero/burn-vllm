//! FP8 block-scaled matvec: BF16 weights with one UE8M0 scale per 32-input
//! block, the `fp8_block_matvec` contract of `docs/kernel-specs.md` §7.2.
//!
//! The checkpoint stores these weights as BF16 (already fake-quantized to
//! E4M3), so decoding a weight is exact: BF16 is the upper half of an f32. The
//! effective weight is `bf16(w) * qscale`, with the scale applied per row and
//! per 32-input block. A row is reduced block by block: each 32-value partial
//! accumulates in ascending `j`, then one f32 accumulator per row takes
//! `partial * qscale` in ascending block order.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use super::LinearOp;

/// Input values per scale block (`block_size_in` in params.json).
pub const BLOCK: usize = 32;

/// BF16 bit pattern to `f32` (exact: BF16 is the upper half of an f32).
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// OCP E4M3FN (`F8_E4M3`) byte to `f32`, as ggml's `ggml_f8_e4m3_to_fp32`.
///
/// There is no infinity; only `0x7f`/`0xff` are NaN. Subnormals are `m * 2^-9`,
/// normals `(1 + m/8) * 2^(e-7)`.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let ax = b & 0x7f;
    if ax == 0x7f {
        return f32::NAN;
    }
    let exp = (ax >> 3) as u32;
    let man = (ax & 7) as u32;
    let value = if exp == 0 {
        man as f32 * (1.0 / 512.0)
    } else {
        f32::from_bits(((exp + 120) << 23) | (man << 20))
    };
    f32::from_bits(value.to_bits() | (((b & 0x80) as u32) << 24))
}

/// Whether `s` is a legal UE8M0 block scale: positive and an exact power of two.
///
/// The smallest UE8M0 scale is `2^-127` (exponent field 0), the only subnormal
/// f32 power a byte can produce; smaller subnormals are rejected.
pub fn is_ue8m0_scale(s: f32) -> bool {
    if !(s > 0.0) || !s.is_finite() {
        return false;
    }
    let bits = s.to_bits();
    let exp = (bits >> 23) & 0xff;
    let man = bits & 0x7f_ffff;
    if exp == 0 {
        // Subnormal: `man * 2^-149`, so only 2^22 is 2^-127.
        man == 0x40_0000
    } else {
        man == 0
    }
}

fn check_scales(qscale: &[f32]) -> Result<()> {
    for (i, &s) in qscale.iter().enumerate() {
        ensure!(
            is_ue8m0_scale(s),
            "nemochonk fp8: qscale[{i}] = {s} is not a positive power of two"
        );
    }
    Ok(())
}

fn check_matrix(w_bf16: &[u16], qscale: &[f32], rows: usize, cols: usize) -> Result<()> {
    ensure!(
        cols.is_multiple_of(BLOCK),
        "nemochonk fp8: cols {cols} is not a multiple of {BLOCK}"
    );
    ensure!(
        w_bf16.len() == rows * cols,
        "nemochonk fp8: weights have {} values, expected {rows}x{cols}",
        w_bf16.len()
    );
    ensure!(
        qscale.len() == rows * (cols / BLOCK),
        "nemochonk fp8: qscale has {} values, expected {rows}x{}",
        qscale.len(),
        cols / BLOCK
    );
    check_scales(qscale)
}

/// One weight row against `x` in the §7.2 order: per 32-value block, ascending
/// `j`, then `y += partial * qscale`.
fn block_dot(w_row: &[u16], qs_row: &[f32], x: &[f32]) -> f32 {
    let mut y = 0.0f32;
    for (block, &scale) in qs_row.iter().enumerate() {
        let base = block * BLOCK;
        let mut partial = 0.0f32;
        for j in base..base + BLOCK {
            partial += bf16_to_f32(w_row[j]) * x[j];
        }
        y += partial * scale;
    }
    y
}

fn matvec_into(
    w_bf16: &[u16],
    qscale: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let nb = cols / BLOCK;
    debug_assert_eq!(w_bf16.len(), rows * cols);
    debug_assert_eq!(qscale.len(), rows * nb);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    if rows == 0 {
        return;
    }
    if cols == 0 {
        out.fill(0.0);
        return;
    }
    // Rows are independent and each keeps its own accumulation order.
    out.par_chunks_mut(4)
        .zip(w_bf16.par_chunks(4 * cols))
        .zip(qscale.par_chunks(4 * nb))
        .for_each(|((o, w), qs)| {
            if o.len() == 4 {
                o.copy_from_slice(&block_dot4(w, qs, x));
            } else {
                for (r, v) in o.iter_mut().enumerate() {
                    *v = block_dot(&w[r * cols..][..cols], &qs[r * nb..][..nb], x);
                }
            }
        });
}

/// Four independent [`block_dot`] chains interleaved: same per-row block order,
/// four accumulators so the f32 dependency chain of one row does not stall.
#[inline]
fn block_dot4(w: &[u16], qs: &[f32], x: &[f32]) -> [f32; 4] {
    let cols = x.len();
    let nb = cols / BLOCK;
    let (w0, w1, w2, w3) = (
        &w[..cols],
        &w[cols..2 * cols],
        &w[2 * cols..3 * cols],
        &w[3 * cols..4 * cols],
    );
    let (s0, s1, s2, s3) = (
        &qs[..nb],
        &qs[nb..2 * nb],
        &qs[2 * nb..3 * nb],
        &qs[3 * nb..4 * nb],
    );
    let mut y = [0.0f32; 4];
    for b in 0..nb {
        let (mut p0, mut p1, mut p2, mut p3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for j in b * BLOCK..(b + 1) * BLOCK {
            let xj = x[j];
            p0 += bf16_to_f32(w0[j]) * xj;
            p1 += bf16_to_f32(w1[j]) * xj;
            p2 += bf16_to_f32(w2[j]) * xj;
            p3 += bf16_to_f32(w3[j]) * xj;
        }
        y[0] += p0 * s0[b];
        y[1] += p1 * s1[b];
        y[2] += p2 * s2[b];
        y[3] += p3 * s3[b];
    }
    y
}

/// Rejects an infinity produced by overflow from finite inputs. Non-finite
/// inputs keep the documented NaN propagation instead of being rejected.
fn check_overflow(w_bf16: &[u16], x: &[f32], out: &[f32]) -> Result<()> {
    if out.iter().all(|v| v.is_finite()) {
        return Ok(());
    }
    let finite_inputs =
        x.iter().all(|v| v.is_finite()) && w_bf16.iter().all(|&b| bf16_to_f32(b).is_finite());
    ensure!(
        !finite_inputs,
        "nemochonk fp8: finite weights and input overflowed to a non-finite output"
    );
    Ok(())
}

/// `x` and `out` lengths for a `[rows, cols]` matrix.
fn check_io(x: &[f32], out: &[f32], rows: usize, cols: usize) -> Result<()> {
    ensure!(
        x.len() == cols,
        "nemochonk fp8: input has {} values, expected {cols}",
        x.len()
    );
    ensure!(
        out.len() == rows,
        "nemochonk fp8: output has {} slots, expected {rows}",
        out.len()
    );
    Ok(())
}

/// `out[r] = sum_b qscale[r,b] * sum_{j in b} bf16(w[r,j]) * x[j]`.
///
/// `w_bf16` is `[rows, cols]` row-major BF16 bits, `qscale` is
/// `[rows, cols/32]` row-major, `x` is `[cols]` and `out` is `[rows]`.
/// `cols == 0` yields zeros and `rows == 0` is a no-op; every `qscale` must be
/// a positive power of two. A NaN in `w` or `x` propagates to its rows.
pub fn block_matvec(
    w_bf16: &[u16],
    qscale: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    check_matrix(w_bf16, qscale, rows, cols)?;
    check_io(x, out, rows, cols)?;
    matvec_into(w_bf16, qscale, rows, cols, x, out);
    check_overflow(w_bf16, x, out)
}

/// Batch form of [`block_matvec`]: `x` is `[n, cols]` token-major and `out` is
/// `[n, rows]` token-major, `n = x.len() / cols`.
///
/// Each token's row follows the same accumulation order as [`block_matvec`],
/// so the results are bit-identical to calling it per token.
pub fn block_matmul(
    w_bf16: &[u16],
    qscale: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    ensure!(cols > 0, "nemochonk fp8: batch matmul needs cols > 0");
    ensure!(
        x.len().is_multiple_of(cols),
        "nemochonk fp8: input has {} values, not a multiple of cols {cols}",
        x.len()
    );
    let n = x.len() / cols;
    ensure!(
        out.len() == n * rows,
        "nemochonk fp8: output has {} slots, expected {n}x{rows}",
        out.len()
    );
    check_matrix(w_bf16, qscale, rows, cols)?;
    batch_into(w_bf16, qscale, rows, cols, x, out);
    check_overflow(w_bf16, x, out)
}

/// `T` independent [`block_matvec`]s over the same weights: each weight row is
/// read once and drives one accumulator chain per token. Every token's chain
/// is the same block-then-`j` order as [`block_dot`].
pub fn block_matmul_tokens<const T: usize>(
    w_bf16: &[u16],
    qscale: &[f32],
    rows: usize,
    cols: usize,
    xs: &[&[f32]; T],
) -> Result<[Vec<f32>; T]> {
    check_matrix(w_bf16, qscale, rows, cols)?;
    for x in xs {
        ensure!(
            x.len() == cols,
            "nemochonk fp8: input has {} values, expected {cols}",
            x.len()
        );
    }
    let nb = cols / BLOCK;
    // Token-major transpose: `xt[j * T + t] = xs[t][j]`.
    let xt: Vec<f32> = (0..cols)
        .flat_map(|j| (0..T).map(move |t| xs[t][j]))
        .collect();
    let mut out = vec![[0.0f32; T]; rows];
    out.par_iter_mut().enumerate().for_each(|(r, o)| {
        let w_row = &w_bf16[r * cols..(r + 1) * cols];
        let qs_row = &qscale[r * nb..(r + 1) * nb];
        #[cfg(target_arch = "aarch64")]
        {
            if T == 16 {
                block_dot_t16_neon(w_row, qs_row, &xt, o);
                return;
            }
        }
        let mut y = [0.0f32; T];
        for (b, &scale) in qs_row.iter().enumerate() {
            let mut p = [0.0f32; T];
            for j in b * BLOCK..(b + 1) * BLOCK {
                let wj = bf16_to_f32(w_row[j]);
                for (t, x) in xs.iter().enumerate() {
                    p[t] += wj * x[j];
                }
            }
            for (t, a) in y.iter_mut().enumerate() {
                *a += p[t] * scale;
            }
        }
        *o = y;
    });
    Ok(std::array::from_fn(|t| out.iter().map(|a| a[t]).collect()))
}

/// Sixteen token chains as four NEON vectors, one lane per token: the block
/// partial and its `* scale` are the same mul-then-add as [`block_dot`].
#[cfg(target_arch = "aarch64")]
#[inline]
fn block_dot_t16_neon(w_row: &[u16], qs_row: &[f32], xt: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(out.len(), 16);
    debug_assert_eq!(xt.len(), w_row.len() * 16);
    // SAFETY: NEON is baseline on aarch64; every load/store is four in-bounds
    // lanes of `xt` (w_row.len() * 16 long) or of `out` (16 long).
    unsafe {
        let mut y = [
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
        ];
        for (b, &scale) in qs_row.iter().enumerate() {
            let mut p = [
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            ];
            for j in b * BLOCK..(b + 1) * BLOCK {
                let w = vdupq_n_f32(bf16_to_f32(w_row[j]));
                let x = xt[j * 16..].as_ptr();
                for (g, pg) in p.iter_mut().enumerate() {
                    *pg = vaddq_f32(*pg, vmulq_f32(w, vld1q_f32(x.add(4 * g))));
                }
            }
            let s = vdupq_n_f32(scale);
            for (g, yg) in y.iter_mut().enumerate() {
                *yg = vaddq_f32(*yg, vmulq_f32(p[g], s));
            }
        }
        let p = out.as_mut_ptr();
        for (g, yg) in y.into_iter().enumerate() {
            vst1q_f32(p.add(4 * g), yg);
        }
    }
}

/// `n = x.len() / cols` independent matvecs, assumes the lengths were checked.
fn batch_into(
    w_bf16: &[u16],
    qscale: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    for t in 0..x.len() / cols {
        matvec_into(
            w_bf16,
            qscale,
            rows,
            cols,
            &x[t * cols..(t + 1) * cols],
            &mut out[t * rows..(t + 1) * rows],
        );
    }
}

/// One FP8 block-scaled projection: BF16 weights `[rows, cols]` and a UE8M0
/// scale per 32-input block `[rows, cols/32]`.
#[derive(Debug, Clone)]
pub struct Fp8Block {
    w: Vec<u16>,
    qscale: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl Fp8Block {
    /// Validates the shapes and that every scale is a positive power of two.
    pub fn new(w_bf16: &[u16], qscale: &[f32], rows: usize, cols: usize) -> Result<Self> {
        check_matrix(w_bf16, qscale, rows, cols)?;
        Ok(Self {
            w: w_bf16.to_vec(),
            qscale: qscale.to_vec(),
            rows,
            cols,
        })
    }

    /// Batch matmul; see [`block_matmul`]. The scales were validated by
    /// [`Self::new`], so they are not re-checked per call.
    pub fn matmul(&self, x: &[f32], out: &mut [f32]) -> Result<()> {
        ensure!(self.cols > 0, "nemochonk fp8: batch matmul needs cols > 0");
        ensure!(
            x.len().is_multiple_of(self.cols),
            "nemochonk fp8: input has {} values, not a multiple of cols {}",
            x.len(),
            self.cols
        );
        let n = x.len() / self.cols;
        ensure!(
            out.len() == n * self.rows,
            "nemochonk fp8: output has {} slots, expected {n}x{}",
            out.len(),
            self.rows
        );
        batch_into(&self.w, &self.qscale, self.rows, self.cols, x, out);
        check_overflow(&self.w, x, out)
    }
}

impl LinearOp for Fp8Block {
    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    fn dot(&self, row: usize, x: &[f32]) -> Result<f32> {
        ensure!(
            row < self.rows,
            "nemochonk fp8: row {row} out of bounds ({} rows)",
            self.rows
        );
        ensure!(
            x.len() == self.cols,
            "nemochonk fp8: input has {} values, expected {}",
            x.len(),
            self.cols
        );
        let nb = self.cols / BLOCK;
        Ok(block_dot(
            &self.w[row * self.cols..(row + 1) * self.cols],
            &self.qscale[row * nb..(row + 1) * nb],
            x,
        ))
    }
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
    }

    /// Dequant-then-dot in f64: `wq[r,j] = bf16(w[r,j]) * qs[r, j/32]`.
    fn reference_f64(w: &[u16], qs: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f64> {
        let nb = cols / BLOCK;
        let mut y = vec![0.0f64; rows];
        for (r, yr) in y.iter_mut().enumerate() {
            for j in 0..cols {
                let wq =
                    f64::from(bf16_to_f32(w[r * cols + j])) * f64::from(qs[r * nb + j / BLOCK]);
                *yr += wq * f64::from(x[j]);
            }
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
    fn e4m3_decodes_ocp_values() {
        let cases: &[(u8, f32)] = &[
            (0x00, 0.0),
            (0x01, 1.0 / 512.0),
            (0x07, 7.0 / 512.0),
            (0x08, 1.0 / 64.0),
            (0x0f, 1.875 / 64.0),
            (0x38, 1.0),
            (0x3f, 1.875),
            (0x40, 2.0),
            (0x7e, 448.0),
            (0x80, -0.0),
            (0xc0, -2.0),
            (0xfe, -448.0),
        ];
        for &(b, want) in cases {
            assert_eq!(e4m3_to_f32(b).to_bits(), want.to_bits(), "byte {b:#04x}");
        }
        for b in [0x7f, 0xff] {
            assert!(e4m3_to_f32(b).is_nan(), "byte {b:#04x}");
        }
        // Every finite byte agrees with the OCP formula in f64.
        for b in 0..=255u8 {
            if b & 0x7f == 0x7f {
                continue;
            }
            let exp = ((b >> 3) & 0xf) as i32;
            let man = (b & 7) as f64;
            let mag = if exp == 0 {
                man * 2f64.powi(-9)
            } else {
                (1.0 + man / 8.0) * 2f64.powi(exp - 7)
            };
            let want = if b & 0x80 != 0 { -mag } else { mag };
            assert_eq!(f64::from(e4m3_to_f32(b)), want, "byte {b:#04x}");
        }
    }

    #[test]
    fn bf16_is_the_upper_half_of_f32() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xbf80), -1.0);
        assert_eq!(bf16_to_f32(0x0000), 0.0);
        let mut rng = Lcg::new(3);
        for _ in 0..1000 {
            let v = rng.f32() * 1000.0;
            let round = bf16_to_f32(to_bf16(v));
            assert!((round - v).abs() <= v.abs() * (1.0 / 256.0) + 1e-30);
        }
    }

    #[test]
    fn ue8m0_scales_are_positive_powers_of_two() {
        for s in [
            1.0f32,
            0.5,
            2.0,
            2f32.powi(-71),
            2f32.powi(127),
            2f32.powi(-127),
        ] {
            assert!(is_ue8m0_scale(s), "{s}");
        }
        for s in [0.0f32, -0.0, -1.0, -2.0, 3.0, 0.75, f32::NAN, f32::INFINITY] {
            assert!(!is_ue8m0_scale(s), "{s}");
        }
        // Only 2^-127 is a subnormal UE8M0 scale; smaller powers of two cannot
        // come from a byte.
        for s in [2f32.powi(-128), 2f32.powi(-140), 2f32.powi(-149)] {
            assert!(!is_ue8m0_scale(s), "{s}");
        }
    }

    #[test]
    fn matvec_matches_f64_dequant_then_dot() {
        let mut rng = Lcg::new(7);
        let (rows, cols) = (5, 96);
        let nb = cols / BLOCK;
        let w: Vec<u16> = (0..rows * cols).map(|_| to_bf16(rng.f32() * 4.0)).collect();
        let qs: Vec<f32> = (0..rows * nb)
            .map(|i| 2f32.powi(-((i % 9) as i32) - 1))
            .collect();
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
        let mut out = vec![0.0f32; rows];
        block_matvec(&w, &qs, rows, cols, &x, &mut out).unwrap();
        assert_close(
            "fp8.matvec",
            &out,
            &reference_f64(&w, &qs, rows, cols, &x),
            Tolerance::QUANTIZED_DOT,
        );
    }

    #[test]
    fn block_scale_applies_to_its_own_block_only() {
        let mut rng = Lcg::new(11);
        let (rows, cols) = (3, 64);
        let w: Vec<u16> = (0..rows * cols).map(|_| to_bf16(rng.f32())).collect();
        // x lives in the second block only: the first partial is exactly zero.
        let mut x = vec![0.0f32; cols];
        for v in &mut x[BLOCK..] {
            *v = rng.f32();
        }
        let qs_one = vec![1.0f32; rows * 2];
        let qs_scaled: Vec<f32> = (0..rows * 2)
            .map(|i| if i % 2 == 1 { 4.0 } else { 1.0 })
            .collect();
        let mut y_one = vec![0.0f32; rows];
        let mut y_scaled = vec![0.0f32; rows];
        block_matvec(&w, &qs_one, rows, cols, &x, &mut y_one).unwrap();
        block_matvec(&w, &qs_scaled, rows, cols, &x, &mut y_scaled).unwrap();
        for r in 0..rows {
            assert_ne!(y_one[r], 0.0);
            // A power-of-two scale multiply is exact.
            assert_eq!(y_scaled[r], y_one[r] * 4.0, "row {r}");
        }
    }

    #[test]
    fn unit_qscale_matches_plain_bf16_dot() {
        let mut rng = Lcg::new(13);
        let (rows, cols) = (2, 512);
        let w: Vec<u16> = (0..rows * cols).map(|_| to_bf16(rng.f32() * 2.0)).collect();
        let qs = vec![1.0f32; rows * (cols / BLOCK)];
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
        let mut out = vec![0.0f32; rows];
        block_matvec(&w, &qs, rows, cols, &x, &mut out).unwrap();
        for r in 0..rows {
            let mut plain = 0.0f32;
            for j in 0..cols {
                plain += bf16_to_f32(w[r * cols + j]) * x[j];
            }
            let rel = (out[r] - plain).abs() / plain.abs().max(1e-12);
            assert!(rel <= 1e-6, "row {r}: {} vs {plain} (rel {rel})", out[r]);
        }
    }

    #[test]
    fn batch_matches_per_token_matvec() {
        let mut rng = Lcg::new(17);
        let (rows, cols, n) = (4, 64, 3);
        let w: Vec<u16> = (0..rows * cols).map(|_| to_bf16(rng.f32())).collect();
        let qs: Vec<f32> = (0..rows * 2).map(|i| 2f32.powi(-(i as i32 % 5))).collect();
        let x: Vec<f32> = (0..n * cols).map(|_| rng.f32()).collect();
        let mut batched = vec![0.0f32; n * rows];
        block_matmul(&w, &qs, rows, cols, &x, &mut batched).unwrap();
        for t in 0..n {
            let mut one = vec![0.0f32; rows];
            block_matvec(&w, &qs, rows, cols, &x[t * cols..(t + 1) * cols], &mut one).unwrap();
            assert_eq!(one, batched[t * rows..(t + 1) * rows], "token {t}");
        }
    }

    #[test]
    fn fp8_block_implements_linear_op() {
        let mut rng = Lcg::new(19);
        let (rows, cols) = (3, 96);
        let w: Vec<u16> = (0..rows * cols).map(|_| to_bf16(rng.f32())).collect();
        let qs: Vec<f32> = (0..rows * 3).map(|i| 2f32.powi(-(i as i32 % 4))).collect();
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
        let op = Fp8Block::new(&w, &qs, rows, cols).unwrap();
        assert_eq!(op.shape(), (rows, cols));
        let mut out = vec![0.0f32; rows];
        op.matvec(&x, &mut out).unwrap();
        for r in 0..rows {
            assert_eq!(out[r], op.dot(r, &x).unwrap(), "row {r}");
        }
        let mut batched = vec![0.0f32; 2 * rows];
        op.matmul(&[x.clone(), x.clone()].concat(), &mut batched)
            .unwrap();
        assert_eq!(&batched[..rows], &out[..]);
        assert!(op.dot(rows, &x).is_err());
        assert!(op.dot(0, &x[..cols - 1]).is_err());
        assert!(op.matvec(&x[..cols - 1], &mut out).is_err());
        assert!(op.matvec(&x, &mut out[..rows - 1]).is_err());
    }

    #[test]
    fn overflow_is_rejected_but_non_finite_inputs_propagate() {
        let w = vec![to_bf16(1.0); BLOCK];
        let qs = vec![1.0f32];
        let mut out = vec![0.0f32; 1];

        // Finite operands whose sum overflows f32: an error, not a silent inf.
        let x = vec![f32::MAX; BLOCK];
        assert!(block_matvec(&w, &qs, 1, BLOCK, &x, &mut out).is_err());
        assert!(
            Fp8Block::new(&w, &qs, 1, BLOCK)
                .unwrap()
                .matmul(&x, &mut out)
                .is_err()
        );

        // NaN/inf in the input stays a propagation, as §7.2 requires.
        let mut x = vec![1.0f32; BLOCK];
        x[3] = f32::NAN;
        block_matvec(&w, &qs, 1, BLOCK, &x, &mut out).unwrap();
        assert!(out[0].is_nan());
        x[3] = f32::INFINITY;
        block_matvec(&w, &qs, 1, BLOCK, &x, &mut out).unwrap();
        assert!(out[0].is_infinite());
    }

    #[test]
    fn rejects_bad_shapes_and_scales() {
        let w = vec![to_bf16(1.0); 2 * BLOCK];
        let qs = vec![1.0f32; 2];
        let x = vec![1.0f32; BLOCK];
        let mut out = vec![0.0f32; 2];
        assert!(block_matvec(&w, &qs, 2, BLOCK, &x, &mut out).is_ok());

        // K not a multiple of 32, wrong operand lengths, wrong weight sizes.
        assert!(block_matvec(&w, &qs, 2, BLOCK - 1, &x[..BLOCK - 1], &mut out).is_err());
        assert!(block_matvec(&w, &qs, 2, BLOCK, &x[..BLOCK - 1], &mut out).is_err());
        assert!(block_matvec(&w, &qs, 2, BLOCK, &x, &mut out[..1]).is_err());
        assert!(block_matvec(&w[..1], &qs, 2, BLOCK, &x, &mut out).is_err());
        assert!(block_matvec(&w, &qs[..1], 2, BLOCK, &x, &mut out).is_err());

        // A scale that is not a positive power of two is rejected.
        for bad in [0.0f32, -1.0, 3.0, f32::NAN] {
            let qs = vec![bad; 2];
            assert!(block_matvec(&w, &qs, 2, BLOCK, &x, &mut out).is_err());
            assert!(Fp8Block::new(&w, &qs, 2, BLOCK).is_err());
        }

        // Empty shapes: rows == 0 is a no-op, cols == 0 yields zeros.
        assert!(block_matvec(&[], &[], 0, BLOCK, &x, &mut []).is_ok());
        let mut zeros = vec![1.0f32; 2];
        block_matvec(&[], &[], 2, 0, &[], &mut zeros).unwrap();
        assert_eq!(zeros, [0.0, 0.0]);

        // The batch form needs a non-zero cols to infer the token count.
        assert!(block_matmul(&[], &[], 0, 0, &[], &mut []).is_err());
        assert!(block_matmul(&w, &qs, 2, BLOCK, &x, &mut out).is_ok());
        assert!(block_matmul(&w, &qs, 2, BLOCK, &x, &mut out[..1]).is_err());
    }

    #[test]
    fn nan_input_propagates() {
        let w = vec![to_bf16(1.0); BLOCK];
        let qs = vec![1.0f32];
        let mut x = vec![0.0f32; BLOCK];
        x[5] = f32::NAN;
        let mut out = [0.0f32];
        block_matvec(&w, &qs, 1, BLOCK, &x, &mut out).unwrap();
        assert!(out[0].is_nan());
    }
}

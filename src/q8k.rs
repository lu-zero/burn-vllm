//! ggml-compatible Q8_K activation quantization and the K-quant × Q8_K dot
//! products llama.cpp runs for a single token when weight repacking is enabled
//! on aarch64.
//!
//! Transcribed from ggml's own implementations:
//! - `ggml/src/ggml-quants.c`: `quantize_row_q8_K_ref`, `nearest_int`.
//! - `ggml/src/ggml-cpu/arch/arm/repack.cpp`: `ggml_gemv_q4_K_8x8_q8_K`,
//!   `ggml_gemv_q6_K_8x8_q8_K`, one column at a time.
//!
//! Q8_K activations are quantized 256 elements (one K-block) at a time. The dot
//! routines take **raw ggml block bytes** (little-endian f16 scales first for
//! Q4_K, last for Q6_K), so they apply directly to mmap-ed GGUF weight data:
//! - Q4_K: 144 bytes = d(f16) dmin(f16) scales(12) qs(128)
//! - Q6_K: 210 bytes = ql(128) qh(64) scales(16) d(f16)
//!
//! The arithmetic keeps the C code's order and types, including the rounding
//! the oracle's compiler leaves behind (see `nearest_int_prod`). The tests
//! compare serialized `Q8K` blocks and gemv outputs byte for byte with the
//! oracle's library.

use anyhow::{Result, bail};
use half::f16;

pub const QK_K: usize = 256;
const K_SCALE_SIZE: usize = 12;
const Q4_K_SIZE: usize = 144;
const Q6_K_SIZE: usize = 210;

/// One ggml `block_q8_K`: f32 scale `d`, 256 signed quants and 16 per-16 sums.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Q8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
}

/// `nearest_int(a * b)` as the oracle computes it: its build contracts the
/// inlined `a*b + 12582912` into one fused rounding, so a product that lands
/// exactly on `.5` only after rounding (exact value just below) rounds inward.
/// The unfused form flips such codes by one, e.g. `-225.40256 * 0.2284801`.
#[inline]
pub(crate) fn nearest_int_prod(a: f32, b: f32) -> i32 {
    let i = a.mul_add(b, 12582912.0f32).to_bits() as i32;
    (i & 0x007fffff) - 0x00400000
}

/// Quantize exactly one 256-element activation block (`quantize_row_q8_K_ref`).
///
/// `iscale = -127/max` is computed over the whole block; `d = 1/iscale` is
/// signed. An all-zero block gets `d = 0` and zero quants/sums.
pub fn quantize_q8_k(x: &[f32]) -> Result<Q8K> {
    if x.len() != QK_K {
        bail!("quantize_q8_k expects {} f32 values, got {}", QK_K, x.len());
    }

    let mut max = 0.0f32;
    let mut amax = 0.0f32;
    for &v in x {
        let ax = v.abs();
        if ax > amax {
            amax = ax;
            max = v;
        }
    }
    if amax == 0.0 {
        return Ok(Q8K {
            d: 0.0,
            qs: [0; QK_K],
            bsums: [0; QK_K / 16],
        });
    }

    // ggml changed this from -128/max so the AVX IQ2_XXS path stays simple.
    let iscale = -127.0f32 / max;
    let mut qs = [0i8; QK_K];
    for (q, &v) in qs.iter_mut().zip(x.iter()) {
        let v = nearest_int_prod(iscale, v);
        *q = if v < 127 { v as i8 } else { 127i8 };
    }
    let mut bsums = [0i16; QK_K / 16];
    for (j, b) in bsums.iter_mut().enumerate() {
        let mut sum = 0i32;
        for &q in &qs[j * 16..j * 16 + 16] {
            sum += q as i32;
        }
        *b = sum as i16;
    }
    Ok(Q8K {
        d: 1.0f32 / iscale,
        qs,
        bsums,
    })
}

/// Quantize any number of whole K-blocks into a row of `Q8K` blocks.
pub fn quantize_q8_k_blocks(x: &[f32]) -> Result<Vec<Q8K>> {
    if x.len() % QK_K != 0 {
        bail!(
            "quantize_q8_k_blocks expects a multiple of {}, got {}",
            QK_K,
            x.len()
        );
    }
    x.chunks_exact(QK_K).map(quantize_q8_k).collect()
}

#[inline]
fn f16_at(b: &[u8], off: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
}

/// ggml's `get_scale_min_k4`: unpack the 6-bit scale/min pair `j`.
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | (q[j] >> 6) << 4,
        )
    }
}

/// Multi-block form: the f32 accumulator carries across blocks exactly as the
/// gemv's per-column accumulator does.
/// Runtime DotProd support for the NEON K-quant dots below.
#[inline]
pub(crate) fn dotprod_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// NEON form of [`dot_q4_k_q8_k_repack_blocks`]: each 32-element sub-block's
/// nibble dot runs as SDOTs over the packed bytes (exact integer sums, so lane
/// and chunk order are free), and the per-sub-block fma sequence is the scalar
/// reference's verbatim -- bit-equal output by construction.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q4_k_q8_k_repack_blocks_neon(w_row: &[u8], q8s: &[Q8K]) -> f32 {
    use core::arch::aarch64::*;
    let lo_mask = vdupq_n_u8(0xF);
    let mut acc = 0.0f32;
    for (b, q) in q8s.iter().enumerate() {
        let w = &w_row[b * Q4_K_SIZE..(b + 1) * Q4_K_SIZE];
        let sb_scale = f16_at(w, 0) * q.d;
        let sb_min = f16_at(w, 2) * q.d;
        let scales = &w[4..4 + K_SCALE_SIZE];
        let mut bias = 0i32;
        for sb in 0..4 {
            let (sc_lo, m_lo) = get_scale_min_k4(2 * sb, scales);
            let (sc_hi, m_hi) = get_scale_min_k4(2 * sb + 1, scales);
            // 32 packed bytes: low nibbles feed dot_lo, high nibbles dot_hi.
            let bytes = &w[16 + sb * 32..16 + sb * 32 + 32];
            let b0 = vld1q_u8(bytes.as_ptr());
            let b1 = vld1q_u8(bytes.as_ptr().add(16));
            let vlo = vreinterpretq_s8_u8(vandq_u8(b0, lo_mask));
            let vlo2 = vreinterpretq_s8_u8(vandq_u8(b1, lo_mask));
            let vhi = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
            let vhi2 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
            let qlo = vld1q_s8(q.qs[64 * sb..].as_ptr());
            let qlo2 = vld1q_s8(q.qs[64 * sb + 16..].as_ptr());
            let qhi = vld1q_s8(q.qs[64 * sb + 32..].as_ptr());
            let qhi2 = vld1q_s8(q.qs[64 * sb + 48..].as_ptr());
            let dot_lo = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vlo, qlo))
                + vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vlo2, qlo2));
            let dot_hi = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vhi, qhi))
                + vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vhi2, qhi2));
            acc = sb_scale.mul_add((sc_lo as i32 * dot_lo) as f32, acc);
            acc = sb_scale.mul_add((sc_hi as i32 * dot_hi) as f32, acc);
            bias += (q.bsums[4 * sb] as i32 + q.bsums[4 * sb + 1] as i32) * m_lo as i32
                + (q.bsums[4 * sb + 2] as i32 + q.bsums[4 * sb + 3] as i32) * m_hi as i32;
        }
        // vmlsq_f32 is a multiply followed by a subtract, not a fused multiply-add.
        let corr = (bias as f32) * sb_min;
        acc -= corr;
    }
    acc
}

/// NEON form of [`dot_q6_k_q8_k_repack_blocks`]: each 16-value group's 6-bit
/// unpack (nibble | 2-bit high << 4) runs in NEON and its integer dot as one
/// SDOT; the per-superblock scale/bias sequence is the scalar reference's
/// verbatim -- bit-equal output by construction.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q6_k_q8_k_repack_blocks_neon(w_row: &[u8], q8s: &[Q8K]) -> f32 {
    use core::arch::aarch64::*;
    let lo_mask = vdupq_n_u8(0xF);
    let hi_mask = vdupq_n_u8(0x3);
    let mut acc_f32 = 0.0f32;
    for (b, q) in q8s.iter().enumerate() {
        let w = &w_row[b * Q6_K_SIZE..(b + 1) * Q6_K_SIZE];
        let scales: [i8; 16] = std::array::from_fn(|i| w[192 + i] as i8);
        let mut bias = 0i32;
        for i in 0..16 {
            bias += scales[i] as i32 * q.bsums[i] as i32;
        }
        bias <<= 5;
        let mut int_acc = 0i32;
        for hf in 0..2 {
            let ql = &w[hf * 64..hf * 64 + 64];
            let qh = &w[128 + hf * 32..128 + hf * 32 + 32];
            for g in 0..8 {
                let (ql_off, high) = match g {
                    0 | 1 => (16 * (g % 2), false),
                    2 | 3 => (32 + 16 * (g % 2), false),
                    4 | 5 => (16 * (g % 2), true),
                    _ => (32 + 16 * (g % 2), true),
                };
                let qh_off = 16 * (g % 2);
                let qlv = vld1q_u8(ql.as_ptr().add(ql_off));
                let lo = if high {
                    vshrq_n_u8(qlv, 4)
                } else {
                    vandq_u8(qlv, lo_mask)
                };
                let qhv = vld1q_u8(qh.as_ptr().add(qh_off));
                let hishifted = match g {
                    0 | 1 => qhv,
                    2 | 3 => vshrq_n_u8(qhv, 2),
                    4 | 5 => vshrq_n_u8(qhv, 4),
                    _ => vshrq_n_u8(qhv, 6),
                };
                let hi = vshlq_n_u8(vandq_u8(hishifted, hi_mask), 4);
                let val = vreinterpretq_s8_u8(vorrq_u8(lo, hi));
                let qv = vld1q_s8(q.qs.as_ptr().add(hf * 128 + g * 16));
                let dot = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), val, qv));
                int_acc += dot * scales[hf * 8 + g] as i32;
            }
        }
        int_acc -= bias;
        let sb_scale = f16_at(w, 208) * q.d;
        acc_f32 += (int_acc as f32) * sb_scale;
    }
    acc_f32
}

pub fn dot_q4_k_q8_k_repack_blocks(w_row: &[u8], q8s: &[Q8K]) -> Result<f32> {
    if w_row.len() < q8s.len() * Q4_K_SIZE {
        bail!(
            "Q4_K row needs {} bytes, got {}",
            q8s.len() * Q4_K_SIZE,
            w_row.len()
        );
    }
    #[cfg(target_arch = "aarch64")]
    if dotprod_available() {
        // SAFETY: DotProd support detected at runtime.
        return Ok(unsafe { dot_q4_k_q8_k_repack_blocks_neon(w_row, q8s) });
    }
    Ok(dot_q4_k_q8_k_repack_blocks_scalar(w_row, q8s))
}

/// Portable scalar reference for [`dot_q4_k_q8_k_repack_blocks`].
fn dot_q4_k_q8_k_repack_blocks_scalar(w_row: &[u8], q8s: &[Q8K]) -> f32 {
    let mut acc = 0.0f32;
    for (b, q) in q8s.iter().enumerate() {
        let w = &w_row[b * Q4_K_SIZE..(b + 1) * Q4_K_SIZE];
        let sb_scale = f16_at(w, 0) * q.d;
        let sb_min = f16_at(w, 2) * q.d;
        let scales = &w[4..4 + K_SCALE_SIZE];
        let mut bias = 0i32;
        for sb in 0..4 {
            let (sc_lo, m_lo) = get_scale_min_k4(2 * sb, scales);
            let (sc_hi, m_hi) = get_scale_min_k4(2 * sb + 1, scales);
            let mut dot_lo = 0i32;
            let mut dot_hi = 0i32;
            for j in 0..32 {
                let byte = w[16 + sb * 32 + j];
                dot_lo += (byte & 0xF) as i32 * q.qs[64 * sb + j] as i32;
                dot_hi += (byte >> 4) as i32 * q.qs[64 * sb + 32 + j] as i32;
            }
            acc = sb_scale.mul_add((sc_lo as i32 * dot_lo) as f32, acc);
            acc = sb_scale.mul_add((sc_hi as i32 * dot_hi) as f32, acc);
            bias += (q.bsums[4 * sb] as i32 + q.bsums[4 * sb + 1] as i32) * m_lo as i32
                + (q.bsums[4 * sb + 2] as i32 + q.bsums[4 * sb + 3] as i32) * m_hi as i32;
        }
        // vmlsq_f32 is a multiply followed by a subtract, not a fused multiply-add.
        let corr = (bias as f32) * sb_min;
        acc -= corr;
    }
    acc
}

pub fn dot_q6_k_q8_k_repack_blocks(w_row: &[u8], q8s: &[Q8K]) -> Result<f32> {
    if w_row.len() < q8s.len() * Q6_K_SIZE {
        bail!(
            "Q6_K row needs {} bytes, got {}",
            q8s.len() * Q6_K_SIZE,
            w_row.len()
        );
    }
    #[cfg(target_arch = "aarch64")]
    if dotprod_available() {
        // SAFETY: DotProd support detected at runtime.
        return Ok(unsafe { dot_q6_k_q8_k_repack_blocks_neon(w_row, q8s) });
    }
    Ok(dot_q6_k_q8_k_repack_blocks_scalar(w_row, q8s))
}

/// Portable scalar reference for [`dot_q6_k_q8_k_repack_blocks`].
fn dot_q6_k_q8_k_repack_blocks_scalar(w_row: &[u8], q8s: &[Q8K]) -> f32 {
    let mut acc_f32 = 0.0f32;
    for (b, q) in q8s.iter().enumerate() {
        let w = &w_row[b * Q6_K_SIZE..(b + 1) * Q6_K_SIZE];
        let scales: [i8; 16] = std::array::from_fn(|i| w[192 + i] as i8);
        let mut bias = 0i32;
        for i in 0..16 {
            bias += scales[i] as i32 * q.bsums[i] as i32;
        }
        bias <<= 5;
        let mut int_acc = 0i32;
        for hf in 0..2 {
            let ql = &w[hf * 64..hf * 64 + 64];
            let qh = &w[128 + hf * 32..128 + hf * 32 + 32];
            for g in 0..8 {
                let (ql_off, high) = match g {
                    0 | 1 => (16 * (g % 2), false),
                    2 | 3 => (32 + 16 * (g % 2), false),
                    4 | 5 => (16 * (g % 2), true),
                    _ => (32 + 16 * (g % 2), true),
                };
                let qh_off = 16 * (g % 2);
                let hshift = match g {
                    0 | 1 => 0u32,
                    2 | 3 => 2,
                    4 | 5 => 4,
                    _ => 6,
                };
                let mut dot = 0i32;
                for j in 0..16 {
                    let lo = if high {
                        (ql[ql_off + j] >> 4) as i32
                    } else {
                        (ql[ql_off + j] & 0xF) as i32
                    };
                    let hi = (((qh[qh_off + j] >> hshift) & 3) << 4) as i32;
                    dot += (lo | hi) * q.qs[hf * 128 + g * 16 + j] as i32;
                }
                int_acc += dot * scales[hf * 8 + g] as i32;
            }
        }
        int_acc -= bias;
        let sb_scale = f16_at(w, 208) * q.d;
        acc_f32 += (int_acc as f32) * sb_scale;
    }
    acc_f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The NEON K-quant dots must be bit-equal to the scalar reference on
    /// random and degenerate rows (same op sequence, vectorized integer dots).
    #[test]
    fn neon_kquant_dots_bit_equal_scalar() {
        if !dotprod_available() {
            eprintln!("skipping: host has no DotProd support");
            return;
        }
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for case in 0..64usize {
            let nb = 1 + case % 6;
            let mut w4 = vec![0u8; nb * Q4_K_SIZE];
            let mut w6 = vec![0u8; nb * Q6_K_SIZE];
            match case % 4 {
                0 => {}
                1 => {
                    for b in w4.iter_mut().chain(w6.iter_mut()) {
                        *b = next() as u8;
                    }
                }
                2 => {
                    for b in w4.iter_mut().chain(w6.iter_mut()) {
                        *b = 0xFF;
                    }
                }
                _ => {
                    for b in w4.iter_mut().chain(w6.iter_mut()) {
                        *b = 0xA5;
                    }
                }
            }
            let x: Vec<f32> = (0..QK_K * nb)
                .map(|_| ((next() % 16_384) as i32 - 8192) as f32 / 8192.0)
                .collect();
            let q8s = quantize_q8_k_blocks(&x).expect("quantize");
            let neon4 = dot_q4_k_q8_k_repack_blocks(&w4, &q8s).unwrap();
            let ref4 = dot_q4_k_q8_k_repack_blocks_scalar(&w4, &q8s);
            assert_eq!(neon4.to_bits(), ref4.to_bits(), "q4k case {case}");
            let neon6 = dot_q6_k_q8_k_repack_blocks(&w6, &q8s).unwrap();
            let ref6 = dot_q6_k_q8_k_repack_blocks_scalar(&w6, &q8s);
            assert_eq!(neon6.to_bits(), ref6.to_bits(), "q6k case {case}");
        }
    }

    /// Serialize in ggml's in-memory layout: f32 `d` (LE), `qs`, `bsums` (LE).
    fn bytes(q: &Q8K) -> [u8; 4 + QK_K + 2 * (QK_K / 16)] {
        let mut out = [0u8; 4 + QK_K + 2 * (QK_K / 16)];
        out[..4].copy_from_slice(&q.d.to_le_bytes());
        for (i, &q) in q.qs.iter().enumerate() {
            out[4 + i] = q as u8;
        }
        for (i, &b) in q.bsums.iter().enumerate() {
            out[4 + QK_K + 2 * i..4 + QK_K + 2 * i + 2].copy_from_slice(&b.to_le_bytes());
        }
        out
    }

    /// ggml's `nearest_int`: add 2^23 + 2^22 and steal the mantissa bits.
    /// This is round-to-nearest-even, unlike Rust's `f32::round` (ties away).
    #[inline]
    fn nearest_int(fval: f32) -> i32 {
        let val = fval + 12582912.0f32;
        let i = val.to_bits() as i32;
        (i & 0x007fffff) - 0x00400000
    }

    struct Q8KCase {
        name: &'static str,
        seed: u64,
        scale: f32,
        mode: i32,
        q8k: &'static str,
    }

    // Generated from ggml's quantize_row_q8_K_ref by a C harness against the
    // actual ggml/src/ggml-quants.c (-O2, -ffp-contract=off, so none of these
    // hit the fused rounding of `nearest_int_prod`): the raw 292-byte block_q8_K
    // memory. Inputs are deterministic (splitmix64), reproduced by `make_x`.
    const Q8K_GOLDEN: &[Q8KCase] = &[
        Q8KCase {
            name: "random",
            seed: 0x123456789abcdef0,
            scale: 1.0,
            mode: 0,
            q8k: "f4efa0bdea9109ae4f5b53336a77aeac33af0f83b2250a787af8e66b353cd1984c92bd86627cc2c2477fb76d859f4c4ddec12e1c61444c71aa6e88a0b8b42e537ab26f4abae92a7b8ebe3800fbff5103d0d350f18697f45f48cc596d7635ae413ff897c4b603e74e076b5261b2778a2ee0c4c335e4bcc05ca2ddc00dc77ad2ee0bbcd9757b98e90d397677f51b1f5ca3ebd5c4f8a246df0aaa76d5d517438d18e1c4dc5578ad060c31e80481a51d7a447d124a1c1f9a3c2cd9bb8af0c75cce69ee5ac48a135e96e6d33f615ed13c1e379b4b0982cafefa45bf04f4f2e9b521fde8de455ab030ab7a0f0e26a67645a552cdbd49edd099ce011a53a69a4666886a291c8c4511001700f2007401feff760090001effd90070ff4a011fff9100d1ff600099ff",
        },
        Q8KCase {
            name: "zeros",
            seed: 0xdeadbeefcafebabe,
            scale: 1.0,
            mode: 1,
            q8k: "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        },
        Q8KCase {
            name: "negative",
            seed: 0x0123456789abcdef,
            scale: 1.0,
            mode: 2,
            q8k: "abc6a03d91b389ecf5a8b5a684899490e0dced96eebafa9e94c6fae0dafbaf9bf9ae8abfb8fde4d29b9ab3d2aefbd9ccc889afe8e1f7dbe1f9f3d0aafcb594a3e4ff91d28fe599fd94d2ead3b2eaaee9c6f3d286aac8f191abfc82c681b4f7dbe98dad8acb9cc4aafda8dacee9daf49ddcb2a9c2e600fdd68df9d1cd98cfca918b85d3f79cded38cb4d4d1cebcb5d7cbe7fc9bd5aed5b8d7bcc8cea1f2f1dba4b8fbafc8c8c3cdca85ace4abdd93e1a082b7b1b5929398abc8bcd7fade94dadaa79fda8da4dfa8cfd39586e191d5edff8d8793d1b5c9c4e8d7e1acb2d6f3a79397e9cda8a59fe690a4a0a7c7c2cd85ca8bdda7c68fd4c6ed93f5fce0e894c7beecbc8ca021fb83fc5bfc28fd71fc97fb6ffc79fc66fc91fc72fb90fb93fb38fc1ffb4ffc",
        },
        Q8KCase {
            name: "tiny",
            seed: 0xfedcba9876543210,
            scale: 9.99999968e-21,
            mode: 0,
            q8k: "b874699cd4e2a0601c3c0fb8a501bf0f30e470ac8eee6b8e48677c4edf1dd84ab9e31dec5563812a0e41a48255a10f837bc51122606a3ae6db127e8bdb606cf74d2b36ed4fab738e2e97bdaef3b1b09b746d7902fb1b143049045869b245bbe2ce291d48271928c58d3e58835ceabadf48238416bd601b2fcd0da43547974d728fdaacd81a5432d3b0a4cbe1e47e643b32f1cc44120c31c55d0bc3c346b84e43d342a4efcf0c00222a5ec73168ff13ed3eb3cdf7376a9a03de2b9944aa542db476cc55e68654786e039ed1fffcf460cb41a29c91e5400230d5cf4a342235afd8926aa2e81b40e76b794c4023088bc397bea64eba70dbd74e3925e0ec7d656358d2dd8a2979ffb100d3ff190276ff5801b7ffa4ffa7003900990080005cffddff2e009901",
        },
        Q8KCase {
            name: "huge",
            seed: 0xaaaabbbbccccdddd,
            scale: 1.00000002e+20,
            mode: 0,
            q8k: "d124d8de6e6dfe970c832f05fe8456d8ba89ebc89814b60c340e345e42336e82332704a16133c20ccc7e0b45b3709103b602f0f3b04f0c04314dc33b2508bd307e8ec1e64ddc927d3c9c6bf1a84ddf4c41ef8578c74eca03d3b3e728c5857b239862fb1a5c753e97ecb18e65ebcc290e3247aa40e893a826d711905cc1b9a4b7d176ec0e6bd05c58efe8e0032ce722b895207ef44996ba5893a0fb877279a29f4867c916c2461c1b9191a70aa2b93572d87ed3d5f684b7acc0e01df6afeb523501f465331006370a888601b73e7e3b7653ccc7dcac7289d196645e54fb5f608955812400492b020b4de1daf147cb250c32291f436d000629c64bb80ecff73bf48b90ef68d9fea6004e005800b9006eff870033febd0060ff12ff3eff4c0061007a01daff",
        },
        Q8KCase {
            name: "ties",
            seed: 0x5555666677778888,
            scale: 1.0,
            mode: 3,
            q8k: "000080bf0a08080606040402020000fefefcfcfafaf8f8f6f60a08080606040402020000fefefcfcfafaf8f8f6f60a08080606040402020000fefefcfcfafaf8f8f6f60a08080606040402020000fefefcfcfafaf8f8f6f60a08080606040402020000fefefcfcfafaf8f8f6f60a08080606040402020000fefefcfcfafaf8f8f6f60a08080606040402020000fefefcfcfafaf8f8f6f60a08080606040402020000fefefcfcfafaf8f8f6f60a08080606040402020000fefefcfcfafaf8f8f6f60a08080606040402020000fefefcfcfafaf8f8f6f60a08080606040402020000fefefcfcfafaf8f8f6f60a08080606040402020000fefefcfcfafaf8f8f6f60a08088120000800eeffd6ff10000c00f4ffdaff00001200f8ffe0fff0ff1600feff5fff",
        },
        Q8KCase {
            name: "spike",
            seed: 0x9999aaaabbbbcccc,
            scale: -1.0,
            mode: 4,
            q8k: "0402013c81010000ff0001ff01000001010101ff010101ff00000000ff0000ffff00ff000001ff00ff000100ff01010101010000010000010001ff00ff00ff010101ffff0000000001ffffffff000000ff01010100ff01ff00000001010001ff0000ff000001ff0000ffffff01ff00ff01ffff01ffff0100010100000000000100ffffff00000001ff00010000010100ff010001ff0001ff000100ff01010001ffff000000010101010000ff00ffff01ffff0001ffff0000ff00ffffffffff0100000101ff0100010001ff00ff010000ff010001ff00ff00ff01ffff00ffff000001ff00ff01010100ff00010101000100ff0100ffff000101000000ff01ff000100000085fffeff04000100ffff0000fcffffff040000000100fbff0200faff05000000",
        },
    ];

    fn next_rand(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Identical to `make_x` in the C golden-vector generator.
    fn make_x(seed: u64, scale: f32, mode: i32) -> [f32; QK_K] {
        let mut s = seed;
        let mut x = [0.0f32; QK_K];
        for (i, v) in x.iter_mut().enumerate() {
            let u = next_rand(&mut s);
            let mut val = ((u % 2001) as i32 - 1000) as f32 * 0.01f32;
            if mode == 1 {
                val = 0.0;
            } else if mode == 2 {
                val = -val.abs();
            } else if mode == 3 {
                val = (i as i32 % 21 - 10) as f32 + 0.5;
            } else if mode == 4 {
                val = if i == 0 { 1.0 } else { val * 0.001 };
            }
            *v = val * scale;
        }
        if mode == 3 {
            x[255] = 127.0;
        }
        x
    }

    fn unhex(s: &str) -> Vec<u8> {
        assert_eq!(s.len() % 2, 0);
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn quantize_matches_ggml_ref_byte_for_byte() {
        assert_eq!(std::mem::size_of::<Q8K>(), 292);
        for c in Q8K_GOLDEN {
            let x = make_x(c.seed, c.scale, c.mode);
            let q = quantize_q8_k(&x).unwrap();
            let want = unhex(c.q8k);
            assert_eq!(
                bytes(&q).as_slice(),
                want.as_slice(),
                "block bytes, case {}",
                c.name
            );
        }
    }

    #[test]
    fn nearest_int_is_round_to_nearest_even() {
        assert_eq!(nearest_int(0.5), 0);
        assert_eq!(nearest_int(1.5), 2);
        assert_eq!(nearest_int(-0.5), 0);
        assert_eq!(nearest_int(-1.5), -2);
        assert_eq!(nearest_int(1.4), 1);
        assert_eq!(nearest_int(-1.6), -2);
    }

    #[test]
    fn nearest_int_prod_is_fused_like_the_oracle() {
        // Rounded product is exactly -51.5 (half away from zero would give -52);
        // the exact product is -51.49999899..., which rounds to -51.
        assert_eq!(nearest_int(-51.5), -52);
        assert_eq!(nearest_int_prod(-225.40256f32, 0.2284801f32), -51);
        // Ordinary values are unaffected by the fusion.
        for &(a, b) in &[(1.0f32, 3.4f32), (-0.5, 7.25), (12582912.0, 1.0)] {
            assert_eq!(nearest_int_prod(a, b), nearest_int(a * b));
        }
    }

    #[test]
    fn multi_block_and_validation() {
        let x = make_x(0x1234_5678_9abc_def0, 1.0, 0);
        let mut row = x.to_vec();
        row.extend_from_slice(&make_x(0xfedc_ba98_7654_3210, -2.5, 0));
        let blocks = quantize_q8_k_blocks(&row).unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0], quantize_q8_k(&x).unwrap());
        assert_eq!(blocks[1], quantize_q8_k(&row[256..]).unwrap());

        assert!(quantize_q8_k(&x[..255]).is_err());
        assert!(quantize_q8_k(&x[1..]).is_err());
        assert!(quantize_q8_k_blocks(&x[..255]).is_err());

        let q = blocks[0].clone();
        assert!(dot_q4_k_q8_k_repack_blocks(&[0u8; 143], &[q.clone()]).is_err());
        assert!(dot_q6_k_q8_k_repack_blocks(&[0u8; 209], &[q.clone()]).is_err());
        // Padded Q6_K rows (212 bytes) are accepted by ignoring the padding.
        assert!(dot_q6_k_q8_k_repack_blocks(&[0u8; 212], &[q.clone()]).is_ok());
    }

    // Repacked-gemv arithmetic. Golden data from the actual llama.cpp oracle's
    // ggml_gemv_q4_K_8x8_q8_K / ggml_gemv_q6_K_8x8_q8_K (CPU_REPACK, i8mm build) on
    // an 8-column weight block and one Q8_K activation block; expected values are
    // the gemv outputs for columns 0..7.
    const Q8K_FIX: &str = "068341bc818181818181818181828282828282828383838384848484858585868686878787888889898a8a8b8b8c8c8d8d8e8e8f8f9091919292939494959696979899999a9b9c9c9d9e9fa0a1a1a2a3a4a5a6a7a8a8a9aaabacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbebfc0c1c2c3c4c5c6c8c9cacbcccdced0d1d2d3d4d6d7d8d9dadcdddedfe0e2e3e4e5e7e8e9eaecedeeeff1f2f3f4f6f7f8fafbfcfdff00010204050608090a0b0d0e0f10121314151718191a1c1d1e1f21222324252728292a2b2d2e2f3031333435363738393b3c3d3e3f4041424344464748494a4b4c4d4e4f50515253545556565758595a5b5c5d5e5f5f6061626363646566676768696917f84bf8b0f842f904fae9faf3fb17fd4dfe8effd40012024403610460053c06";
    const W4_FIX: &str = "ae145703e6eaeff200ec000004f90c0fa0c2e527496c8ea0c3e5274a6c8ea1c3f5284a6c8fb1d3f6285a7d9fb1d4f638c4e6385a7c9eb3c5e6485a7c9eb3d5e7496a7c9eb3d5f7496b8dafb3d5f7496be8597b8dafb4d6e85a7b8dafb5d6f85a7c9dafc5d7f86a7c9eafc5d7f96a7c9e6a8b9daec6d7f96a8c9dbfc6d7f97a8c9dbfc6e8f97b8caebfc6e8f97b8caebfc4165815eef2f9fd00e43f3fec5d8d0f9cadbfc7e8f98b9cadbfd7e8fa8b9caebfd7e8fa8b9caecfd7e9fa8b9dbecfd7adbec8d9ea8b9cadbec8d9ea8b9cadbec8d9ea8b9cadbec8d9ea8b9cadbfc8d9ced8e9fa9bacbdced8e9fa9bacbdced8e9fa9bacbdced8e9fa9bacbdced8e9fad9eafb9cadbecfd9eafb9cadbecfd9eafb9cadbecfd9eafb9cadbecfd9eafb9c5218bb13f3f5f7fa0000003f0a0b0d0feafb9cadbecfd9eafb9cadbecfd9eafbacadbecfd9eafbacbdbecfdaeafbacbdfbacbdbecfd9eafbacbdcecfdaeafbacbdcedfdaebfbacbdcedfdaebfcacbdceacbdcecfdaebfbacbdcedfdaebfcacbdcedfdaebfcacbdcedfeaebfcadbdcedfbdcecfdaebfcacbdcecfdaebfcadbdcedfdaebfcadbdcedfdaebfcadbdcedfdafc18df0ef8f7feffc0cc00005cfd0e0fcedfeafbfcbccdcedfeafbfcbdcdcedfeafbfcbdcdcedfeafbfcbdcddedfebfbcedadaebacbcbdcedadbebacbdbdcedadbebacbdbdcedadbebacbdbdcedadbebebecfcbdcecedfebecfcbdcecedfebecfcbdcecedfebfcfcbdcededfebfcfcbdecfcbdcecedfebecfcbdcecedfebecfcbdcecedfebecfcbdcecedfebecfcbdce83190000fafbfcfc000000000d0e0e0ffcbdcecedfebecfcbdcecedfebecfcbdcecedfebecfcbdcecedfebecfcbdcecebdcdcedfebecfcbdcdcedfebecfcbdcecedfebecfcbdcededfebecfcbdcededfcecedfebecfcbdcecedfebecfcbdcecedfebecfcbdcecedfebecfcbdcecedfebcedfebecfcbdcecedfebecfcbdcecedfebecfdbdcecedfebecfdbdcecedfebec211a7f18f8f9ffff0000bf390edf3e5fdfebecfdbdcededfebecfdbdcededfebecfdbdcededfececfdbdcedfdfececfddbececbdcdcededbececbdcdcededbececbdcdcededbececbdcdcededbececbddbecbcbdcdcedbdbecbcbdcdcedbdbecbcbdcdcedbdbecbcbdcdcedbdbecbcbdecbdbdcecedbdcecbdbdcecedbdcecbdbdcecedbdcecbdbdcecedbdcecbdbdce231a761cfefffffe29d5d6277ffe4f09bdcecedfdcecedbdcecedfdcecedbdcecedfdcecedbdcecedfdcecedbdcecedfcddedeebecfccdcddedeebecfccdcddedeebecfccdcddedeebecfccdcddedeebddeeebfbfcccddddeeebfbfcccddddeeebfbfcccddddeeebfbfcccddddeeebfbdfececfdbdcededfececfdbdcededfececfdbdcededfececfdbdcededfececfd9c190000fffefdfd000000000d0c0b0bebecfcbdcededfebecfcbdcededfebecfcbdcededfebecfcbdcecedfebecfcbdecfdbdcededfebecfdbdcededfebecfdbdcededfebecfdbdcecedfebecfdbdcefcbdcecedfebecfcbdcecedfebecfcbdcecedfebecfcbdcecedfebecfcbdcecebdcecedfebecfdbdcecedfebecfdbdcecedfebecfcbdcecedfebecfcbdcecedf";
    const W6_FIX: &str = "602be6915c17a26f1ad5904b06915f1ad5905b16915e19d48f4a05904d08c38e5b16824d08c48f4a06814c08c38e4a05814c07c28e5915703b06c28d4904703aa07c48053106d3af6c38043106c29f6b48153106d2af7b48143105d29e6b37043105d2ae7b47143005d1ae7a471320f4c19e6a370420f4c19d6a370310e4b08d12114145440410111141454404101111414544041011114144440410111141444144040010110140440400101101400404001011014004040010110140040400b4b3aeada8a5a19c9894928f8c868081650c471401e2bf9c69461401d1bf8c693613f1d1ae8c593603f0d1ae7b582603f0c0af8c593704f1c1ae7c592604f1c19e7b583603f0c0ad7b582503e0c09d7a4825e0ceac7a573512e0be9c79573512d0be9c7a573513d0be9c79573512d0be9b79573512d0be9b79573412d0bd9b79563412d0bd9b79573412d0bd9b79563412d000001001000004000010010000040000000100000400000001000004000000010000000000000000000000000000000000000000000000000000000000000000a5a49fa09a9b99979491908e87858380790e9a78563412c0ac8a78563412c0ac8a68563412c0ac8a68563412c0ac8a68462402b09c8a68462402b09c7a68462402b09c8a68462402b09c7a68462402b09b79362402a08b7957351402a08b6957351302a08b7957352402a08b7957352302a08b7a58362403a18b6958361403a18b6957352402a08a7957352302a08a68573500000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000999795938e8d8e8c8b89848686838280ec0f12a08a7856452312a08a7856452311a08a6857352302908a685635230290896857352402918a6857352402918a6857351402917a6847351402917a6847351402897756442311908967564423119089675644231190896756442311908967564423119089675644231190896756442311817968473514028179584635140281790000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000093918e8d8b8c8b8c8a89888382818083b2104634230180785745341301807857453413018078574534130180785745341301807857453413018078574534130180785746341301807857453413018078574522118078665534221180786655342211807867453423118078674534231180785746351302816857463513028168574634231280786745342311807867453423000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000008d8c8b8a898988878886828481818380221181786756352312817867563423128178574625130271685746251302716857463523128178674635231281786746342312817867563523128178675635231281564524120170675645241201706756453423128178674634231281786746342311807766453422118077664534221180685746251302716857462513027168570000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000084838382828682818581848084808084551123120170675645231201706756452312118077664534221180776645342211806756452412017067564524120170675645342211807766453422118077664534118077664534221180776655342211806857462413027168574624130271685745342211807766453422118077664534231281786746342312817867563423120000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000085848484848084808481848181858282551178674634231281786746352312817867463523128178674635231281786746352312817867463423128178675635231281786746352312817867463523128178453412018078564534120180785645341302817857463413028178574635130280785745341301807857453413018078564524120180785645341201807856450000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000080808181828383848885888a898a8b8c3c11";
    const O4_FIX: &str = "b3b746417436634263a8c24202cc0643c4d6244371873843d1bb424353934043";
    const O6_FIX: &str = "70524741a42c61425a39c34230ad06436a162443cba33843ccb7414360b64143";

    #[test]
    fn repacked_gemv_matches_ggml() {
        let q8 = unhex(Q8K_FIX);
        let q = Q8K {
            d: f32::from_le_bytes(q8[0..4].try_into().unwrap()),
            qs: std::array::from_fn(|i| q8[4 + i] as i8),
            bsums: std::array::from_fn(|i| {
                i16::from_le_bytes(q8[4 + 256 + 2 * i..4 + 256 + 2 * i + 2].try_into().unwrap())
            }),
        };
        let w4 = unhex(W4_FIX);
        let w6 = unhex(W6_FIX);
        let o4 = unhex(O4_FIX);
        let o6 = unhex(O6_FIX);
        for c in 0..8 {
            let want4 =
                f32::from_bits(u32::from_le_bytes(o4[4 * c..4 * c + 4].try_into().unwrap()));
            let got4 =
                dot_q4_k_q8_k_repack_blocks(&w4[c * 144..(c + 1) * 144], &[q.clone()]).unwrap();
            assert_eq!(
                got4.to_bits(),
                want4.to_bits(),
                "Q4_K column {c}: {got4} != {want4}"
            );
            let want6 =
                f32::from_bits(u32::from_le_bytes(o6[4 * c..4 * c + 4].try_into().unwrap()));
            let got6 =
                dot_q6_k_q8_k_repack_blocks(&w6[c * 210..(c + 1) * 210], &[q.clone()]).unwrap();
            assert_eq!(
                got6.to_bits(),
                want6.to_bits(),
                "Q6_K column {c}: {got6} != {want6}"
            );
        }
    }
}

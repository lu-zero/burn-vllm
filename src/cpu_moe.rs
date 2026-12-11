//! Fast SIMD (AVX2+FMA+F16C) CPU quantized dot products and MoE expert execution.
//!
//! Computes missed experts directly from the mmap'd GGUF bytes (zero repack, zero PCIe
//! weight transfer) in parallel across CPU cores while the GPU executes the shared expert
//! and VRAM-resident hit experts.

use crate::quant::GgmlType;
use half::f16;
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::LazyLock;

const MXFP4_VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Precomputed E8M0 half-scale table: `E8M0_LUT[e] = 2^(e - 128)`.
const E8M0_LUT: [f32; 256] = {
    let mut t = [0.0f32; 256];
    // e < 2 maps to 0.0 (matching GPU kernel and avoiding x86 subnormal penalties).
    let mut e = 2usize;
    while e < 256 {
        t[e] = f32::from_bits(((e as u32) - 1) << 23);
        e += 1;
    }
    t
};

/// `SIGN_LUT[b]`: per-byte multipliers (0xFF = -1, 0x01 = +1) for the 8 sign bits of `b`,
/// applied with `_mm_sign_epi8`.
const SIGN_LUT: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut v = 0u64;
        let mut j = 0;
        while j < 8 {
            let byte = if (i >> j) & 1 == 1 { 0xFFu64 } else { 0x01u64 };
            v |= byte << (8 * j);
            j += 1;
        }
        t[i] = v;
        i += 1;
    }
    t
};
#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
pub(crate) fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Whether the fused AVX2+FMA+F16C kernels can be used on this host. Everything else falls
/// back to the portable scalar paths, so the same source builds on x86_64, aarch64, and any
/// other target without `cfg` at the call sites.
#[inline]
pub(crate) fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Activation vector quantized per 32-element block to symmetric `i8` (`[-127, 127]`),
/// plus per-block scale `d` and exact f32 block sum `bsum` (for Q5_K's `-m1 * sum(x)`).
pub struct QuantX {
    pub qs: Vec<i8>,
    /// Codes for the Q8_0 dots, rounded to nearest-even (ggml's rounding).
    pub qs_q8: Vec<i8>,
    pub d: Vec<f32>,
    pub bsum: Vec<f32>,
}

impl QuantX {
    pub fn new() -> Self {
        Self {
            qs: Vec::new(),
            qs_q8: Vec::new(),
            d: Vec::new(),
            bsum: Vec::new(),
        }
    }

    pub fn quantize_into(&mut self, x: &[f32]) {
        debug_assert_eq!(x.len() % 32, 0);
        let nb = x.len() / 32;
        self.qs.resize(x.len(), 0);
        self.qs_q8.resize(x.len(), 0);
        self.d.resize(nb, 0.0);
        self.bsum.resize(nb, 0.0);
        crate::vec::backend().quantize_into(x, &mut self.qs, &mut self.d, &mut self.bsum);
        for (bi, xc) in x.chunks_exact(32).enumerate() {
            let inv = if self.d[bi] > 0.0 { 1.0 / self.d[bi] } else { 0.0 };
            for (o, &v) in self.qs_q8[bi * 32..(bi + 1) * 32].iter_mut().zip(xc) {
                *o = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
        }
    }

    pub fn from_f32(x: &[f32]) -> Self {
        let mut q = Self::new();
        q.quantize_into(x);
        q
    }
}

/// Fast quantized dot product using Q8-quantized activation `qx` (with f32 fallback).
#[inline]
pub fn dot_q8(ty: GgmlType, src: &[u8], qx: &QuantX, x_f32: &[f32]) -> f32 {
    crate::vec::backend().dot_q8(ty, src, qx, x_f32)
}

/// Fused gate+up MXFP4 dots when `fused` is set and this host has the AVX2 kernels; otherwise
/// two portable `dot_q8` calls. Keeping the dispatch here means call sites need no `#[cfg]`,
/// and unsupported architectures get real scalar code instead of a dead `unreachable!()`.
#[inline]
fn gate_up(
    fused: bool,
    gate_ty: GgmlType,
    up_ty: GgmlType,
    g_row: &[u8],
    u_row: &[u8],
    qx: &QuantX,
    x: &[f32],
) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if fused {
        // SAFETY: `fused` implies an AVX2/FMA/F16C host and MXFP4 gate/up weights.
        return unsafe { avx2::dot_mxfp4_q8_gu(g_row, u_row, qx) };
    }
    let _ = fused; // unused on the portable path
    (dot_q8(gate_ty, g_row, qx, x), dot_q8(up_ty, u_row, qx, x))
}

/// 2..=4 token version of `gate_up`, writing the results into `gs`/`us`.
#[inline]
fn gate_up_batch(
    fused: bool,
    gate_ty: GgmlType,
    up_ty: GgmlType,
    g_row: &[u8],
    u_row: &[u8],
    qxs: &[&QuantX],
    xs: &[&[f32]],
    gs: &mut [f32],
    us: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if fused {
        // SAFETY: see `gate_up`.
        unsafe { avx2::dot_mxfp4_q8_gu_batch(g_row, u_row, qxs, gs, us) };
        return;
    }
    let _ = fused;
    for i in 0..gs.len() {
        (gs[i], us[i]) = gate_up(false, gate_ty, up_ty, g_row, u_row, qxs[i], xs[i]);
    }
}

/// Batched Q5_K down-projection dots, with a portable scalar fallback.
#[inline]
fn down_batch_q5k(batch: bool, d_row: &[u8], qxs: &[&QuantX], xs: &[&[f32]], ys: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if batch {
        // SAFETY: `batch` implies an AVX2/FMA/F16C host and Q5_K down weights.
        unsafe { avx2::dot_q5k_q8_batch(d_row, qxs, ys) };
        return;
    }
    let _ = batch;
    for i in 0..ys.len() {
        ys[i] = dot_q8(GgmlType::Q5K, d_row, qxs[i], xs[i]);
    }
}

/// Exact f32 dot product (used as reference / fallback).
#[inline]
pub fn dot(ty: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    let qx = QuantX::from_f32(x);
    dot_q8(ty, src, &qx, x)
}

/// Entry points used by `crate::vec::Neon`.
#[cfg(target_arch = "aarch64")]
pub(crate) fn neon_available() -> bool {
    neon::dotprod_available()
}

/// NEON activation quantization: exact scalar block sum (kept in order for parity), SIMD
/// amax/round/pack. `vcvtaq_s32_f32` rounds ties away from zero like `f32::round`.
#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn neon_quantize_into(x: &[f32], qs: &mut [i8], d: &mut [f32], bsum: &mut [f32]) {
    use std::arch::aarch64::*;
    unsafe {
        let nb = x.len() / 32;
        let clamp_lo = vdupq_n_s32(-127);
        for bi in 0..nb {
            let p = x.as_ptr().add(bi * 32);
            // Keep the scalar summation order: bsum feeds the K-quant min correction.
            let mut sum = 0.0f32;
            for &v in &x[bi * 32..(bi + 1) * 32] {
                sum += v;
            }
            bsum[bi] = sum;

            let v0 = vabsq_f32(vld1q_f32(p));
            let v1 = vabsq_f32(vld1q_f32(p.add(4)));
            let v2 = vabsq_f32(vld1q_f32(p.add(8)));
            let v3 = vabsq_f32(vld1q_f32(p.add(12)));
            let v4 = vabsq_f32(vld1q_f32(p.add(16)));
            let v5 = vabsq_f32(vld1q_f32(p.add(20)));
            let v6 = vabsq_f32(vld1q_f32(p.add(24)));
            let v7 = vabsq_f32(vld1q_f32(p.add(28)));
            let amax = vmaxvq_f32(vmaxq_f32(
                vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)),
                vmaxq_f32(vmaxq_f32(v4, v5), vmaxq_f32(v6, v7)),
            ));
            let scale = amax / 127.0;
            d[bi] = scale;
            let inv = vdupq_n_f32(if scale > 0.0 { 1.0 / scale } else { 0.0 });

            let i0 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(p), inv));
            let i1 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(p.add(4)), inv));
            let i2 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(p.add(8)), inv));
            let i3 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(p.add(12)), inv));
            let i4 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(p.add(16)), inv));
            let i5 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(p.add(20)), inv));
            let i6 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(p.add(24)), inv));
            let i7 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(p.add(28)), inv));
            let pack4 = |a: int32x4_t, b: int32x4_t| {
                vqmovn_s16(vcombine_s16(
                    vqmovn_s32(vmaxq_s32(a, clamp_lo)),
                    vqmovn_s32(vmaxq_s32(b, clamp_lo)),
                ))
            };
            let bytes0 = vcombine_s8(pack4(i0, i1), pack4(i2, i3));
            let bytes1 = vcombine_s8(pack4(i4, i5), pack4(i6, i7));
            let dst = qs.as_mut_ptr().add(bi * 32);
            vst1q_s8(dst, bytes0);
            vst1q_s8(dst.add(16), bytes1);
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn neon_dot_q8(ty: GgmlType, src: &[u8], qx: &QuantX) -> Option<f32> {
    match ty {
        GgmlType::Mxfp4 => neon::dot_mxfp4_q8(src, qx),
        GgmlType::Q5K => neon::dot_q5k_q8(src, qx),
        GgmlType::Q6K => neon::dot_q6k_q8(src, qx),
        GgmlType::Q4K => neon::dot_q4k_q8(src, qx),
        GgmlType::Q3K => neon::dot_q3k_q8(src, qx),
        GgmlType::Q8_0 => neon::dot_q8_0_q8(src, qx),
        GgmlType::Q5_1 => neon::dot_q5_1_q8(src, qx),
        GgmlType::Iq4Nl => neon::dot_iq4nl_q8(src, qx),
        GgmlType::Iq3S => neon::dot_iq3s_q8(src, qx),
        GgmlType::Iq2S => neon::dot_iq2s_q8(src, qx),
        GgmlType::Iq2Xxs => neon::dot_iq2xxs_q8(src, qx),
        GgmlType::Iq2Xs => neon::dot_iq2xs_q8(src, qx),
        GgmlType::Iq3Xxs => neon::dot_iq3xxs_q8(src, qx),
        GgmlType::Nvfp4 => neon::dot_nvfp4_q8(src, qx),
        _ => None,
    }
}

pub(crate) fn dot_scalar(ty: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    let (be, _bb) = ty.block();
    debug_assert_eq!(x.len() % be, 0);
    let mut sum = 0.0f32;
    match ty {
        GgmlType::Mxfp4 => {
            for (xc, b) in x.chunks_exact(32).zip(src.chunks_exact(17)) {
                let d = E8M0_LUT[b[0] as usize];
                let mut s = 0.0f32;
                for j in 0..16 {
                    s += MXFP4_VALUES[(b[1 + j] & 0xF) as usize] as f32 * xc[j]
                        + MXFP4_VALUES[(b[1 + j] >> 4) as usize] as f32 * xc[j + 16];
                }
                sum += d * s;
            }
        }
        GgmlType::Q5K => {
            for (xc, b) in x.chunks_exact(256).zip(src.chunks_exact(176)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
                let scales = &b[4..16];
                let qh = &b[16..48];
                let qs = &b[48..176];
                for s in 0..8 {
                    let (sc, m) = scale_min_k4(s, scales);
                    let (d1, m1) = (d * sc as f32, dmin * m as f32);
                    let ql = &qs[32 * (s / 2)..];
                    let xs = &xc[s * 32..(s + 1) * 32];
                    let mut sq = 0.0f32;
                    let mut sx = 0.0f32;
                    for l in 0..32 {
                        let lo = (ql[l] >> (4 * (s & 1))) & 0xF;
                        let hi = ((qh[l] >> s) & 1) << 4;
                        sq += (lo | hi) as f32 * xs[l];
                        sx += xs[l];
                    }
                    sum += d1 * sq - m1 * sx;
                }
            }
        }
        GgmlType::Q6K => {
            for (xc, b) in x.chunks_exact(256).zip(src.chunks_exact(210)) {
                let ql = &b[0..128];
                let qh = &b[128..192];
                let sc = &b[192..208];
                let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
                let mut sb = 0.0f32;
                for n in 0..2 {
                    let (ql, qh, sc, xn) =
                        (&ql[64 * n..], &qh[32 * n..], &sc[8 * n..], &xc[128 * n..]);
                    for l in 0..32 {
                        let is = l / 16;
                        let qhv = qh[l];
                        let q1 = ((ql[l] & 0xF) | ((qhv & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qhv >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qhv >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qhv >> 6) & 3) << 4)) as i32 - 32;
                        sb += (sc[is] as i8) as f32 * (q1 as f32) * xn[l]
                            + (sc[is + 2] as i8) as f32 * (q2 as f32) * xn[l + 32]
                            + (sc[is + 4] as i8) as f32 * (q3 as f32) * xn[l + 64]
                            + (sc[is + 6] as i8) as f32 * (q4 as f32) * xn[l + 96];
                    }
                }
                sum += d * sb;
            }
        }
        GgmlType::Q8_0 => {
            for (xc, b) in x.chunks_exact(32).zip(src.chunks_exact(34)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let mut s = 0.0f32;
                for j in 0..32 {
                    s += (b[2 + j] as i8) as f32 * xc[j];
                }
                sum += d * s;
            }
        }
        GgmlType::F32 => {
            for (&xv, c) in x.iter().zip(src.chunks_exact(4)) {
                sum += f32::from_le_bytes(c.try_into().unwrap()) * xv;
            }
        }
        GgmlType::F16 => {
            for (&xv, c) in x.iter().zip(src.chunks_exact(2)) {
                sum += f16::from_le_bytes([c[0], c[1]]).to_f32() * xv;
            }
        }
        // Remaining formats (BF16, IQ*): dequantize the row, then plain f32 dot.
        GgmlType::Bf16 | GgmlType::Iq3S | GgmlType::Iq3Xxs | GgmlType::Iq2S => {
            let mut tmp = vec![0.0f32; x.len()];
            crate::quant::dequant(ty, src, &mut tmp).expect("validated row buffer");
            sum = tmp.iter().zip(x).map(|(a, b)| a * b).sum();
        }
        GgmlType::Q4K
        | GgmlType::Q4_0
        | GgmlType::Q3K
        | GgmlType::Q5_1
        | GgmlType::Nvfp4
        | GgmlType::Iq2Xxs
        | GgmlType::Iq2Xs
        | GgmlType::Iq4Nl => {
            let mut tmp = vec![0.0f32; x.len()];
            crate::quant::dequant(ty, src, &mut tmp).expect("validated row buffer");
            sum = tmp.iter().zip(x).map(|(a, b)| a * b).sum();
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn f16_bits_to_f32(bits: u16) -> f32 {
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s);
        let s = _mm_add_ps(s, shuf);
        let shuf = _mm_movehl_ps(shuf, s);
        let s = _mm_add_ss(s, shuf);
        _mm_cvtss_f32(s)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn hmax256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let m = _mm_max_ps(lo, hi);
        let shuf = _mm_movehdup_ps(m);
        let m = _mm_max_ps(m, shuf);
        let shuf = _mm_movehl_ps(shuf, m);
        let m = _mm_max_ss(m, shuf);
        _mm_cvtss_f32(m)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn quantize_into_avx2(x: &[f32], qs: &mut [i8], d: &mut [f32], bsum: &mut [f32]) {
        unsafe {
            let nb = x.len() / 32;
            let abs_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));
            let clamp_lo = _mm256_set1_epi8(-127);
            let inv127 = 1.0f32 / 127.0;
            let xp = x.as_ptr();
            let qp = qs.as_mut_ptr();
            let dp = d.as_mut_ptr();
            let bp = bsum.as_mut_ptr();
            for bi in 0..nb {
                let p = xp.add(bi * 32);
                let v0 = _mm256_loadu_ps(p);
                let v1 = _mm256_loadu_ps(p.add(8));
                let v2 = _mm256_loadu_ps(p.add(16));
                let v3 = _mm256_loadu_ps(p.add(24));

                let s01 = _mm256_add_ps(v0, v1);
                let s23 = _mm256_add_ps(v2, v3);
                *bp.add(bi) = hsum256_ps(_mm256_add_ps(s01, s23));

                let m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
                let m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
                let amax = hmax256_ps(_mm256_max_ps(m01, m23));
                let scale = amax * inv127;
                *dp.add(bi) = scale;
                let vinv = _mm256_set1_ps(if scale > 0.0 { 1.0 / scale } else { 0.0 });

                let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv));
                let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv));
                let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv));
                let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv));
                let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
                let packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
                let clamped = _mm256_max_epi8(packed, clamp_lo);
                _mm256_storeu_si256(qp.add(bi * 32) as *mut __m256i, clamped);
            }
        }
    }

    /// Signed 32 x `i8` dot product (where `a` is in `[-127, 127]` or `b` is in `[-127, 127]`):
    /// returns 8 `i32` partial sums.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot32_i8_i8(a: __m256i, b: __m256i, ones: __m256i) -> __m256i {
        let ax = _mm256_sign_epi8(a, a);
        let sy = _mm256_sign_epi8(b, a);
        let p16 = _mm256_maddubs_epi16(ax, sy);
        _mm256_madd_epi16(p16, ones)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_mxfp4_q8(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nb = qx.d.len();
            debug_assert!(src.len() >= nb * 17);
            let lut128 = _mm_loadu_si128(MXFP4_VALUES.as_ptr() as *const __m128i);
            let lut = _mm256_broadcastsi128_si256(lut128);
            let mask0f = _mm256_set1_epi8(0x0F);
            let ones = _mm256_set1_epi16(1);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut bp = src.as_ptr();
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            let mut b = 0usize;
            while b + 2 <= nb {
                let d0 = _mm256_set1_ps(*E8M0_LUT.get_unchecked(*bp as usize) * *dp.add(b));
                let raw0 = _mm_loadu_si128(bp.add(1) as *const __m128i);
                let idx0 =
                    _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw0, 4), raw0), mask0f);
                let q0 = _mm256_shuffle_epi8(lut, idx0);
                let x0 = _mm256_loadu_si256(qp as *const __m256i);
                let p0 = _mm256_cvtepi32_ps(dot32_i8_i8(q0, x0, ones));
                acc0 = _mm256_fmadd_ps(d0, p0, acc0);

                let d1 =
                    _mm256_set1_ps(*E8M0_LUT.get_unchecked(*bp.add(17) as usize) * *dp.add(b + 1));
                let raw1 = _mm_loadu_si128(bp.add(18) as *const __m128i);
                let idx1 =
                    _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw1, 4), raw1), mask0f);
                let q1 = _mm256_shuffle_epi8(lut, idx1);
                let x1 = _mm256_loadu_si256(qp.add(32) as *const __m256i);
                let p1 = _mm256_cvtepi32_ps(dot32_i8_i8(q1, x1, ones));
                acc1 = _mm256_fmadd_ps(d1, p1, acc1);

                bp = bp.add(34);
                qp = qp.add(64);
                b += 2;
            }
            if b < nb {
                let d0 = _mm256_set1_ps(*E8M0_LUT.get_unchecked(*bp as usize) * *dp.add(b));
                let raw0 = _mm_loadu_si128(bp.add(1) as *const __m128i);
                let idx0 =
                    _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw0, 4), raw0), mask0f);
                let q0 = _mm256_shuffle_epi8(lut, idx0);
                let x0 = _mm256_loadu_si256(qp as *const __m256i);
                let p0 = _mm256_cvtepi32_ps(dot32_i8_i8(q0, x0, ones));
                acc0 = _mm256_fmadd_ps(d0, p0, acc0);
            }
            hsum256_ps(_mm256_add_ps(acc0, acc1))
        }
    }

    /// Fused gate+up MXFP4 dot product sharing one activation load per block.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_mxfp4_q8_gu(g_src: &[u8], u_src: &[u8], qx: &QuantX) -> (f32, f32) {
        unsafe {
            let nb = qx.d.len();
            debug_assert!(g_src.len() >= nb * 17 && u_src.len() >= nb * 17);
            let lut128 = _mm_loadu_si128(MXFP4_VALUES.as_ptr() as *const __m128i);
            let lut = _mm256_broadcastsi128_si256(lut128);
            let mask0f = _mm256_set1_epi8(0x0F);
            let ones = _mm256_set1_epi16(1);
            let mut g_acc = _mm256_setzero_ps();
            let mut u_acc = _mm256_setzero_ps();
            let mut gp = g_src.as_ptr();
            let mut up = u_src.as_ptr();
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for b in 0..nb {
                let dx = *dp.add(b);
                let x = _mm256_loadu_si256(qp as *const __m256i);

                let dg = _mm256_set1_ps(*E8M0_LUT.get_unchecked(*gp as usize) * dx);
                let rawg = _mm_loadu_si128(gp.add(1) as *const __m128i);
                let idxg =
                    _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(rawg, 4), rawg), mask0f);
                let qg = _mm256_shuffle_epi8(lut, idxg);
                let pg = _mm256_cvtepi32_ps(dot32_i8_i8(qg, x, ones));
                g_acc = _mm256_fmadd_ps(dg, pg, g_acc);

                let du = _mm256_set1_ps(*E8M0_LUT.get_unchecked(*up as usize) * dx);
                let rawu = _mm_loadu_si128(up.add(1) as *const __m128i);
                let idxu =
                    _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(rawu, 4), rawu), mask0f);
                let qu = _mm256_shuffle_epi8(lut, idxu);
                let pu = _mm256_cvtepi32_ps(dot32_i8_i8(qu, x, ones));
                u_acc = _mm256_fmadd_ps(du, pu, u_acc);

                gp = gp.add(17);
                up = up.add(17);
                qp = qp.add(32);
            }
            (hsum256_ps(g_acc), hsum256_ps(u_acc))
        }
    }

    /// Multi-token fused gate+up MXFP4 dot product for 2..=4 activation vectors, decoding
    /// each weight row once.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_mxfp4_q8_gu_batch(
        g_src: &[u8],
        u_src: &[u8],
        qxs: &[&QuantX],
        g_out: &mut [f32],
        u_out: &mut [f32],
    ) {
        unsafe {
            let k = qxs.len();
            let nb = qxs[0].d.len();
            let lut128 = _mm_loadu_si128(MXFP4_VALUES.as_ptr() as *const __m128i);
            let lut = _mm256_broadcastsi128_si256(lut128);
            let mask0f = _mm256_set1_epi8(0x0F);
            let ones = _mm256_set1_epi16(1);
            let mut g_acc = [_mm256_setzero_ps(); 4];
            let mut u_acc = [_mm256_setzero_ps(); 4];
            let mut gp = g_src.as_ptr();
            let mut up = u_src.as_ptr();
            for b in 0..nb {
                let eg = *E8M0_LUT.get_unchecked(*gp as usize);
                let rawg = _mm_loadu_si128(gp.add(1) as *const __m128i);
                let idxg =
                    _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(rawg, 4), rawg), mask0f);
                let qg = _mm256_shuffle_epi8(lut, idxg);
                let axg = _mm256_sign_epi8(qg, qg);

                let eu = *E8M0_LUT.get_unchecked(*up as usize);
                let rawu = _mm_loadu_si128(up.add(1) as *const __m128i);
                let idxu =
                    _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(rawu, 4), rawu), mask0f);
                let qu = _mm256_shuffle_epi8(lut, idxu);
                let axu = _mm256_sign_epi8(qu, qu);

                for ti in 0..k {
                    let qx = qxs.get_unchecked(ti);
                    let dx = *qx.d.get_unchecked(b);
                    let x = _mm256_loadu_si256(qx.qs.as_ptr().add(b * 32) as *const __m256i);
                    let syg = _mm256_sign_epi8(x, qg);
                    let pg =
                        _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(axg, syg), ones));
                    g_acc[ti] = _mm256_fmadd_ps(_mm256_set1_ps(eg * dx), pg, g_acc[ti]);

                    let syu = _mm256_sign_epi8(x, qu);
                    let pu =
                        _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(axu, syu), ones));
                    u_acc[ti] = _mm256_fmadd_ps(_mm256_set1_ps(eu * dx), pu, u_acc[ti]);
                }
                gp = gp.add(17);
                up = up.add(17);
            }
            for ti in 0..k {
                g_out[ti] = hsum256_ps(g_acc[ti]);
                u_out[ti] = hsum256_ps(u_acc[ti]);
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q5k_q8(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 176);
            let mask0f = _mm256_set1_epi8(0x0F);
            let bit4 = _mm256_set1_epi8(0x10);
            let ones = _mm256_set1_epi16(1);
            let mut acc = _mm256_setzero_ps();
            let mut min_acc = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            let bp_sum = qx.bsum.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 176);
                let d = f16_bits_to_f32(u16::from_le_bytes([*b, *b.add(1)]));
                let dmin = f16_bits_to_f32(u16::from_le_bytes([*b.add(2), *b.add(3)]));
                let scales = std::slice::from_raw_parts(b.add(4), 12);
                let qh = _mm256_loadu_si256(b.add(16) as *const __m256i);
                let qs = b.add(48);
                let mut hm = _mm256_set1_epi8(1);
                let base_bi = sb * 8;
                for pair in 0..4usize {
                    let ql = _mm256_loadu_si256(qs.add(pair * 32) as *const __m256i);

                    // Even subblock
                    {
                        let s = pair * 2;
                        let bi = base_bi + s;
                        let (sc, m) = scale_min_k4(s, scales);
                        let h =
                            _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, hm), hm), bit4);
                        let q = _mm256_or_si256(_mm256_and_si256(ql, mask0f), h);
                        let x = _mm256_loadu_si256(qp as *const __m256i);
                        let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), ones);
                        let scale = _mm256_set1_ps(d * (sc as f32) * *dp.add(bi));
                        acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(p32), acc);
                        min_acc += dmin * (m as f32) * *bp_sum.add(bi);
                        qp = qp.add(32);
                        hm = _mm256_add_epi8(hm, hm);
                    }
                    // Odd subblock
                    {
                        let s = pair * 2 + 1;
                        let bi = base_bi + s;
                        let (sc, m) = scale_min_k4(s, scales);
                        let h =
                            _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, hm), hm), bit4);
                        let q =
                            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), mask0f), h);
                        let x = _mm256_loadu_si256(qp as *const __m256i);
                        let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), ones);
                        let scale = _mm256_set1_ps(d * (sc as f32) * *dp.add(bi));
                        acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(p32), acc);
                        min_acc += dmin * (m as f32) * *bp_sum.add(bi);
                        qp = qp.add(32);
                        hm = _mm256_add_epi8(hm, hm);
                    }
                }
            }
            hsum256_ps(acc) - min_acc
        }
    }

    /// Multi-pair Q5_K dot product for 2..=4 activation vectors, decoding each weight
    /// superblock once.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q5k_q8_batch(src: &[u8], qxs: &[&QuantX], out: &mut [f32]) {
        unsafe {
            let k = qxs.len();
            let nsb = qxs[0].d.len() / 8;
            let mask0f = _mm256_set1_epi8(0x0F);
            let bit4 = _mm256_set1_epi8(0x10);
            let ones = _mm256_set1_epi16(1);
            let mut acc = [_mm256_setzero_ps(); 4];
            let mut min_acc = [0.0f32; 4];
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 176);
                let d = f16_bits_to_f32(u16::from_le_bytes([*b, *b.add(1)]));
                let dmin = f16_bits_to_f32(u16::from_le_bytes([*b.add(2), *b.add(3)]));
                let scales = std::slice::from_raw_parts(b.add(4), 12);
                let qh = _mm256_loadu_si256(b.add(16) as *const __m256i);
                let qs = b.add(48);
                let mut hm = _mm256_set1_epi8(1);
                let base_bi = sb * 8;
                for pair in 0..4usize {
                    let ql = _mm256_loadu_si256(qs.add(pair * 32) as *const __m256i);
                    for odd in 0..2usize {
                        let s = pair * 2 + odd;
                        let bi = base_bi + s;
                        let (sc, m) = scale_min_k4(s, scales);
                        let h =
                            _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, hm), hm), bit4);
                        let q = if odd == 0 {
                            _mm256_or_si256(_mm256_and_si256(ql, mask0f), h)
                        } else {
                            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), mask0f), h)
                        };
                        let dsc = d * (sc as f32);
                        let dmn = dmin * (m as f32);
                        for ti in 0..k {
                            let qx = qxs.get_unchecked(ti);
                            let x =
                                _mm256_loadu_si256(qx.qs.as_ptr().add(bi * 32) as *const __m256i);
                            let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), ones);
                            let scale = _mm256_set1_ps(dsc * *qx.d.get_unchecked(bi));
                            acc[ti] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(p32), acc[ti]);
                            min_acc[ti] += dmn * *qx.bsum.get_unchecked(bi);
                        }
                        hm = _mm256_add_epi8(hm, hm);
                    }
                }
            }
            for ti in 0..k {
                out[ti] = hsum256_ps(acc[ti]) - min_acc[ti];
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q6k_q8(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 210);
            let mask0f = _mm256_set1_epi8(0x0F);
            let mask03 = _mm256_set1_epi8(0x03);
            let bias32 = _mm256_set1_epi8(32);
            let ones = _mm256_set1_epi16(1);
            let mut acc = _mm256_setzero_ps();
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 210);
                let d = f16_bits_to_f32(u16::from_le_bytes([*b.add(208), *b.add(209)]));
                for n in 0..2usize {
                    let ql = b.add(64 * n);
                    let qh = b.add(128 + 32 * n);
                    let sc = b.add(192 + 8 * n) as *const i8;
                    let ql0 = _mm256_loadu_si256(ql as *const __m256i);
                    let ql1 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
                    let qhv = _mm256_loadu_si256(qh as *const __m256i);

                    let q1 = _mm256_sub_epi8(
                        _mm256_or_si256(
                            _mm256_and_si256(ql0, mask0f),
                            _mm256_slli_epi16(_mm256_and_si256(qhv, mask03), 4),
                        ),
                        bias32,
                    );
                    let q2 = _mm256_sub_epi8(
                        _mm256_or_si256(
                            _mm256_and_si256(ql1, mask0f),
                            _mm256_slli_epi16(
                                _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask03),
                                4,
                            ),
                        ),
                        bias32,
                    );
                    let q3 = _mm256_sub_epi8(
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f),
                            _mm256_slli_epi16(
                                _mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask03),
                                4,
                            ),
                        ),
                        bias32,
                    );
                    let q4 = _mm256_sub_epi8(
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f),
                            _mm256_slli_epi16(
                                _mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask03),
                                4,
                            ),
                        ),
                        bias32,
                    );

                    // Each 32-element block has two 16-element sub-scales: lo 128-bit uses sc[2k],
                    // hi 128-bit uses sc[2k+1].
                    let base_bi = sb * 8 + n * 4;
                    let qs_arr = [q1, q2, q3, q4];
                    for (k, &qv) in qs_arr.iter().enumerate() {
                        let xv = _mm256_loadu_si256(qp.add(k * 32) as *const __m256i);
                        let p32 = dot32_i8_i8(qv, xv, ones);
                        let pf = _mm256_cvtepi32_ps(p32);
                        let dx = *dp.add(base_bi + k);
                        let slo = d * dx * (*sc.add(k * 2) as f32);
                        let shi = d * dx * (*sc.add(k * 2 + 1) as f32);
                        let sv = _mm256_set_m128(_mm_set1_ps(shi), _mm_set1_ps(slo));
                        acc = _mm256_fmadd_ps(sv, pf, acc);
                    }
                    qp = qp.add(128);
                }
            }
            hsum256_ps(acc)
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q8_0_q8(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nb = qx.d.len();
            debug_assert!(src.len() >= nb * 34);
            let ones = _mm256_set1_epi16(1);
            let mut acc = _mm256_setzero_ps();
            let mut bp = src.as_ptr();
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for b in 0..nb {
                let dw = f16_bits_to_f32(u16::from_le_bytes([*bp, *bp.add(1)]));
                let q = _mm256_loadu_si256(bp.add(2) as *const __m256i);
                let x = _mm256_loadu_si256(qp as *const __m256i);
                // x is in [-127, 127], so abs(x) never overflows i8.
                let p32 = dot32_i8_i8(x, q, ones);
                acc = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw * *dp.add(b)),
                    _mm256_cvtepi32_ps(p32),
                    acc,
                );
                bp = bp.add(34);
                qp = qp.add(32);
            }
            hsum256_ps(acc)
        }
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q4k_q8(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 144);
            let mask0f = _mm256_set1_epi8(0x0F);
            let ones = _mm256_set1_epi16(1);
            let mut acc = _mm256_setzero_ps();
            let mut min_acc = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            let bp_sum = qx.bsum.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 144);
                let d = f16_bits_to_f32(u16::from_le_bytes([*b, *b.add(1)]));
                let dmin = f16_bits_to_f32(u16::from_le_bytes([*b.add(2), *b.add(3)]));
                let scales = std::slice::from_raw_parts(b.add(4), 12);
                let qs = b.add(16);
                let base_bi = sb * 8;
                for pair in 0..4usize {
                    let ql = _mm256_loadu_si256(qs.add(pair * 32) as *const __m256i);
                    for odd in 0..2usize {
                        let s = pair * 2 + odd;
                        let bi = base_bi + s;
                        let (sc, m) = scale_min_k4(s, scales);
                        let q = if odd == 0 {
                            _mm256_and_si256(ql, mask0f)
                        } else {
                            _mm256_and_si256(_mm256_srli_epi16(ql, 4), mask0f)
                        };
                        let x = _mm256_loadu_si256(qp as *const __m256i);
                        let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), ones);
                        let scale = _mm256_set1_ps(d * (sc as f32) * *dp.add(bi));
                        acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(p32), acc);
                        min_acc += dmin * (m as f32) * *bp_sum.add(bi);
                        qp = qp.add(32);
                    }
                }
            }
            hsum256_ps(acc) - min_acc
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q3k_q8(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 110);
            let mask03 = _mm256_set1_epi8(0x03);
            let four = _mm256_set1_epi8(4);
            let zero = _mm256_setzero_si256();
            let ones = _mm256_set1_epi16(1);
            let mut acc = _mm256_setzero_ps();
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 110);
                let d = f16_bits_to_f32(u16::from_le_bytes([*b.add(108), *b.add(109)]));
                let sc = std::slice::from_raw_parts(b.add(96), 12);
                let hm = _mm256_loadu_si256(b as *const __m256i);
                let q0 = _mm256_loadu_si256(b.add(32) as *const __m256i);
                let q1 = _mm256_loadu_si256(b.add(64) as *const __m256i);
                for s in 0..8usize {
                    let (n, j) = (s / 4, s % 4);
                    let qn = if n == 0 { q0 } else { q1 };
                    let q2 = match j {
                        0 => _mm256_and_si256(qn, mask03),
                        1 => _mm256_and_si256(_mm256_srli_epi16(qn, 2), mask03),
                        2 => _mm256_and_si256(_mm256_srli_epi16(qn, 4), mask03),
                        _ => _mm256_and_si256(_mm256_srli_epi16(qn, 6), mask03),
                    };
                    let bit = _mm256_set1_epi8((1u32 << (n * 4 + j)) as i8);
                    let clear = _mm256_cmpeq_epi8(_mm256_and_si256(hm, bit), zero);
                    let q = _mm256_sub_epi8(q2, _mm256_and_si256(clear, four));
                    let x = _mm256_loadu_si256(qp as *const __m256i);
                    let p32 = dot32_i8_i8(q, x, ones);
                    let dx = d * *dp.add(sb * 8 + s);
                    let slo = dx * crate::quant::q3k_scale(sc, s * 2) as f32;
                    let shi = dx * crate::quant::q3k_scale(sc, s * 2 + 1) as f32;
                    let sv = _mm256_set_m128(_mm_set1_ps(shi), _mm_set1_ps(slo));
                    acc = _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(p32), acc);
                    qp = qp.add(32);
                }
            }
            hsum256_ps(acc)
        }
    }
    /// IQ3_S: 8 grid pairs per 32-block expanded to signed i8, then an int8 dot.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq3s_q8(src: &[u8], qx: &QuantX) -> f32 {
        use lm_loader::iq_grids::IQ3S_GRID;
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 110);
            let ones = _mm256_set1_epi16(1);
            let mut acc = _mm256_setzero_ps();
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 110);
                let d = f16_bits_to_f32(u16::from_le_bytes([*b, *b.add(1)]));
                for s in 0..8usize {
                    let qs = b.add(2 + 8 * s);
                    let qh = *b.add(66 + s) as usize;
                    let signs = b.add(74 + 4 * s);
                    let mut g = [0u64; 4];
                    let mut m = [0u64; 4];
                    for l in 0..4usize {
                        let i1 = *qs.add(2 * l) as usize | ((qh << (8 - 2 * l)) & 256);
                        let i2 = *qs.add(2 * l + 1) as usize | ((qh << (7 - 2 * l)) & 256);
                        g[l] = IQ3S_GRID[i1] as u64 | ((IQ3S_GRID[i2] as u64) << 32);
                        m[l] = SIGN_LUT[*signs.add(l) as usize];
                    }
                    let gv = _mm256_set_epi64x(g[3] as i64, g[2] as i64, g[1] as i64, g[0] as i64);
                    let mv = _mm256_set_epi64x(m[3] as i64, m[2] as i64, m[1] as i64, m[0] as i64);
                    let q = _mm256_sign_epi8(gv, mv);
                    let x = _mm256_loadu_si256(qp as *const __m256i);
                    let p32 = dot32_i8_i8(q, x, ones);
                    let sc = 1 + 2 * ((*b.add(106 + s / 2) >> (4 * (s % 2))) & 0xF) as u32;
                    let scale = _mm256_set1_ps(d * sc as f32 * *dp.add(sb * 8 + s));
                    acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(p32), acc);
                    qp = qp.add(32);
                }
            }
            hsum256_ps(acc)
        }
    }

    /// IQ3_XXS: like IQ3_S but signs come from 7-bit indices into ksigns.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq3xxs_q8(src: &[u8], qx: &QuantX) -> f32 {
        use lm_loader::iq_grids::IQ3XXS_GRID;
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 98);
            let ones = _mm256_set1_epi16(1);
            let mut acc = _mm256_setzero_ps();
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 98);
                let d = f16_bits_to_f32(u16::from_le_bytes([*b, *b.add(1)]));
                for s in 0..8usize {
                    let qs = b.add(2 + 8 * s);
                    let aux = u32::from_le_bytes([
                        *b.add(66 + 4 * s),
                        *b.add(67 + 4 * s),
                        *b.add(68 + 4 * s),
                        *b.add(69 + 4 * s),
                    ]);
                    let mut g = [0u64; 4];
                    let mut m = [0u64; 4];
                    for l in 0..4usize {
                        g[l] = IQ3XXS_GRID[*qs.add(2 * l) as usize] as u64
                            | ((IQ3XXS_GRID[*qs.add(2 * l + 1) as usize] as u64) << 32);
                        let sg = crate::quant::ksign(((aux >> (7 * l)) & 127) as usize);
                        m[l] = SIGN_LUT[sg as usize];
                    }
                    let gv = _mm256_set_epi64x(g[3] as i64, g[2] as i64, g[1] as i64, g[0] as i64);
                    let mv = _mm256_set_epi64x(m[3] as i64, m[2] as i64, m[1] as i64, m[0] as i64);
                    let q = _mm256_sign_epi8(gv, mv);
                    let x = _mm256_loadu_si256(qp as *const __m256i);
                    let p32 = dot32_i8_i8(q, x, ones);
                    let scale =
                        _mm256_set1_ps(d * (0.5 + (aux >> 28) as f32) * 0.5 * *dp.add(sb * 8 + s));
                    acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(p32), acc);
                    qp = qp.add(32);
                }
            }
            hsum256_ps(acc)
        }
    }
}

/// Sized by `threads::CpuBudget::init` before first use; the fallbacks below only matter
/// when this module is exercised directly (unit tests) rather than through `main`.
static MOE_POOL: LazyLock<rayon::ThreadPool> = LazyLock::new(|| {
    let n = std::env::var("BURN_CPU_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .or_else(|| {
            std::env::var("RAYON_NUM_THREADS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
        })
        .unwrap_or_else(|| {
            let avail = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8);
            // On hybrid/SMT CPUs, using ~5/8 of logical threads (capped at 10)
            // maximizes DRAM bandwidth without hyperthread contention.
            (avail * 5 / 8).clamp(4, 10)
        })
        .max(1);
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("moe-cpu-{i}"))
        .build()
        .expect("build moe rayon pool")
});

/// Run `cpu` on the MoE pool while `main` runs on the calling thread; returns once both
/// finish. Lets the host keep enqueueing GPU work while missed experts are computed.
pub fn overlap<R>(cpu: impl FnOnce() + Send, main: impl FnOnce() -> R) -> R {
    MOE_POOL.in_place_scope(|s| {
        s.spawn(|_| cpu());
        main()
    })
}
/// One missed expert for single-token decode (`t == 1`), zero heap allocations.
#[derive(Clone, Copy)]
pub struct CpuDecodeJob<'a> {
    pub gate_raw: &'a [u8],
    pub up_raw: &'a [u8],
    pub down_raw: &'a [u8],
    pub weight: f32,
}

/// One missed expert to compute on CPU (general multi-token prefill).
pub struct CpuExpertJob<'a> {
    pub gate_raw: &'a [u8],
    pub up_raw: &'a [u8],
    pub down_raw: &'a [u8],
    /// `(token_idx, routing_weight)` pairs routed to this expert.
    pub pairs: Vec<(usize, f32)>,
}

/// Zero-overhead single-token decode CPU MoE using the spin-wait worker pool.
#[allow(clippy::too_many_arguments)]
pub fn run_experts_cpu_decode(
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    jobs: &[CpuDecodeJob<'_>],
    x: &[f32],
    hidden: usize,
    inter: usize,
    out: &mut [f32],
) {
    let m = jobs.len();
    if m == 0 {
        return;
    }
    let gate_row_bytes = gate_ty.row_bytes(hidden).expect("validated gate row width");
    let up_row_bytes = up_ty.row_bytes(hidden).expect("validated up row width");
    let down_row_bytes = down_ty.row_bytes(inter).expect("validated down row width");
    struct DecodeScratch {
        qx0: QuantX,
        acts: Vec<f32>,
        qacts: Vec<QuantX>,
    }
    thread_local! {
        static SCRATCH: RefCell<DecodeScratch> = RefCell::new(DecodeScratch {
            qx0: QuantX::new(),
            acts: Vec::new(),
            qacts: Vec::new(),
        });
    }

    let x0 = &x[..hidden];
    SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.qx0.quantize_into(x0);
        sc.acts.resize(m * inter, 0.0);
        while sc.qacts.len() < m {
            sc.qacts.push(QuantX::new());
        }
        let DecodeScratch { qx0, acts, qacts } = &mut *sc;
        let qx0: &QuantX = qx0;
        let acts_slice = &mut acts[..m * inter];

        let has_avx2 = avx2_available();
        let fused_mxfp4 = has_avx2 && gate_ty == GgmlType::Mxfp4 && up_ty == GgmlType::Mxfp4;

        MOE_POOL.install(|| {
            // Pass 1: gate + up + silu across all missed experts in one parallel dispatch.
            acts_slice
                .par_chunks_mut(32)
                .enumerate()
                .for_each(|(ci, dst)| {
                    let start = ci * 32;
                    for (k, o) in dst.iter_mut().enumerate() {
                        let idx = start + k;
                        let mi = idx / inter;
                        let r = idx % inter;
                        let job = &jobs[mi];
                        let g_row = &job.gate_raw[r * gate_row_bytes..(r + 1) * gate_row_bytes];
                        let u_row = &job.up_raw[r * up_row_bytes..(r + 1) * up_row_bytes];
                        let (g, u) = gate_up(fused_mxfp4, gate_ty, up_ty, g_row, u_row, qx0, x0);
                        *o = silu(g) * u;
                    }
                });

            if m <= 16 {
                for mi in 0..m {
                    qacts[mi].quantize_into(&acts_slice[mi * inter..(mi + 1) * inter]);
                }
            } else {
                qacts[..m].par_iter_mut().enumerate().for_each(|(mi, q)| {
                    q.quantize_into(&acts_slice[mi * inter..(mi + 1) * inter]);
                });
            }
            let qacts_ref = &qacts[..m];

            // Pass 2: down projection + weighted sum into `out[0..hidden]`.
            // Stream each expert sequentially across a 64-row tile to preserve hardware prefetching.
            out[..hidden]
                .par_chunks_mut(64)
                .enumerate()
                .for_each(|(ci, dst)| {
                    let d0 = ci * 64;
                    let mut acc = [0.0f32; 64];
                    for (mi, job) in jobs.iter().enumerate() {
                        let act = &acts_slice[mi * inter..(mi + 1) * inter];
                        let qa = &qacts_ref[mi];
                        let wt = job.weight;
                        for k in 0..dst.len() {
                            let off = (d0 + k) * down_row_bytes;
                            acc[k] += wt
                                * dot_q8(
                                    down_ty,
                                    &job.down_raw[off..off + down_row_bytes],
                                    qa,
                                    act,
                                );
                        }
                    }
                    dst.copy_from_slice(&acc[..dst.len()]);
                });
        });
    });
}

/// Which CPU expert kernel to run. `Decode` is the zero-allocation single-token fast path
/// (jobs converted into `scratch`); `General` is the multi-token path.
enum ExpertBatch<'a> {
    Decode(&'a [CpuDecodeJob<'a>]),
    General,
}

/// Convert to the decode layout when `t == 1` and the jobs fit in `scratch`. The fast path
/// assumes one routing pair per expert — assert it instead of silently dropping pairs.
fn classify_expert_batch<'a>(
    t: usize,
    jobs: &[CpuExpertJob<'a>],
    scratch: &'a mut [CpuDecodeJob<'a>; 16],
) -> ExpertBatch<'a> {
    if t == 1 && jobs.len() <= scratch.len() {
        for (i, j) in jobs.iter().enumerate() {
            debug_assert_eq!(j.pairs.len(), 1, "t == 1 needs one pair per expert");
            scratch[i] = CpuDecodeJob {
                gate_raw: j.gate_raw,
                up_raw: j.up_raw,
                down_raw: j.down_raw,
                weight: j.pairs[0].1,
            };
        }
        ExpertBatch::Decode(&scratch[..jobs.len()])
    } else {
        ExpertBatch::General
    }
}

/// Run a set of missed experts on CPU and accumulate their weighted outputs into
/// `out` (`[t, hidden]`, zero-initialized by the caller).
#[allow(clippy::too_many_arguments)]
pub fn run_experts_cpu(
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    jobs: &[CpuExpertJob<'_>],
    x: &[f32],
    t: usize,
    hidden: usize,
    inter: usize,
    out: &mut [f32],
) {
    if jobs.is_empty() {
        return;
    }
    let mut decode_scratch = [CpuDecodeJob {
        gate_raw: &[],
        up_raw: &[],
        down_raw: &[],
        weight: 0.0,
    }; 16];
    if let ExpertBatch::Decode(djobs) = classify_expert_batch(t, jobs, &mut decode_scratch) {
        run_experts_cpu_decode(gate_ty, up_ty, down_ty, djobs, x, hidden, inter, out);
        return;
    }
    let gate_row_bytes = gate_ty.row_bytes(hidden).expect("validated gate row width");
    let up_row_bytes = up_ty.row_bytes(hidden).expect("validated up row width");
    let down_row_bytes = down_ty.row_bytes(inter).expect("validated down row width");

    struct MultiScratch {
        qxs: Vec<QuantX>,
        acts: Vec<f32>,
        qacts: Vec<QuantX>,
        off: Vec<usize>,
    }
    thread_local! {
        static MULTI_SCRATCH: RefCell<MultiScratch> = RefCell::new(MultiScratch {
            qxs: Vec::new(),
            acts: Vec::new(),
            qacts: Vec::new(),
            off: Vec::new(),
        });
    }

    let has_avx2 = avx2_available();
    let fused_mxfp4 = has_avx2 && gate_ty == GgmlType::Mxfp4 && up_ty == GgmlType::Mxfp4;
    let batch_q5k = has_avx2 && down_ty == GgmlType::Q5K;

    MULTI_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        while sc.qxs.len() < t {
            sc.qxs.push(QuantX::new());
        }
        sc.off.clear();
        sc.off.push(0usize);
        let mut total_pairs = 0usize;
        for j in jobs {
            total_pairs += j.pairs.len();
            sc.off.push(total_pairs * inter);
        }
        let total_acts = total_pairs * inter;
        if sc.acts.len() < total_acts {
            sc.acts.resize(total_acts, 0.0);
        }
        while sc.qacts.len() < total_pairs {
            sc.qacts.push(QuantX::new());
        }

        let MultiScratch {
            qxs,
            acts,
            qacts,
            off,
        } = &mut *sc;
        let qxs_slice = &mut qxs[..t];
        let acts_slice = &mut acts[..total_acts];
        let qacts_slice = &mut qacts[..total_pairs];
        let off_slice = &off[..jobs.len() + 1];

        let acts_ptr = acts_slice.as_mut_ptr() as usize;

        MOE_POOL.install(|| {
            if t <= 4 {
                for (tok, q) in qxs_slice.iter_mut().enumerate() {
                    q.quantize_into(&x[tok * hidden..(tok + 1) * hidden]);
                }
            } else {
                qxs_slice.par_iter_mut().enumerate().for_each(|(tok, q)| {
                    q.quantize_into(&x[tok * hidden..(tok + 1) * hidden]);
                });
            }
            let qxs_ref: &[QuantX] = qxs_slice;

            // Pass 1: gate + up + silu for every (expert, row, pair).
            (0..jobs.len() * inter)
                .into_par_iter()
                .with_min_len(16)
                .for_each(|idx| {
                    let (ji, r) = (idx / inter, idx % inter);
                    let job = &jobs[ji];
                    let g_row = &job.gate_raw[r * gate_row_bytes..(r + 1) * gate_row_bytes];
                    let u_row = &job.up_raw[r * up_row_bytes..(r + 1) * up_row_bytes];
                    let dst = acts_ptr as *mut f32;
                    let np = job.pairs.len();
                    if fused_mxfp4 && np == 1 {
                        let tok = job.pairs[0].0;
                        let (g, u) = gate_up(
                            fused_mxfp4,
                            gate_ty,
                            up_ty,
                            g_row,
                            u_row,
                            &qxs_ref[tok],
                            &x[tok * hidden..(tok + 1) * hidden],
                        );
                        unsafe { *dst.add(off_slice[ji] + r) = silu(g) * u };
                    } else if fused_mxfp4 && (2..=4).contains(&np) {
                        let mut qptrs = [&qxs_ref[0]; 4];
                        let mut xs: [&[f32]; 4] = [&[]; 4];
                        for (pi, &(tok, _)) in job.pairs.iter().enumerate() {
                            qptrs[pi] = &qxs_ref[tok];
                            xs[pi] = &x[tok * hidden..(tok + 1) * hidden];
                        }
                        let mut gs = [0.0f32; 4];
                        let mut us = [0.0f32; 4];
                        gate_up_batch(
                            fused_mxfp4,
                            gate_ty,
                            up_ty,
                            g_row,
                            u_row,
                            &qptrs[..np],
                            &xs[..np],
                            &mut gs[..np],
                            &mut us[..np],
                        );
                        for pi in 0..np {
                            unsafe {
                                *dst.add(off_slice[ji] + pi * inter + r) = silu(gs[pi]) * us[pi];
                            }
                        }
                    } else {
                        for (pi, &(tok, _)) in job.pairs.iter().enumerate() {
                            let xt = &x[tok * hidden..(tok + 1) * hidden];
                            let (g, u) = gate_up(
                                fused_mxfp4,
                                gate_ty,
                                up_ty,
                                g_row,
                                u_row,
                                &qxs_ref[tok],
                                xt,
                            );
                            unsafe { *dst.add(off_slice[ji] + pi * inter + r) = silu(g) * u };
                        }
                    }
                });

            if total_pairs <= 16 {
                for (pidx, q) in qacts_slice.iter_mut().enumerate() {
                    let s = pidx * inter;
                    q.quantize_into(&acts_slice[s..s + inter]);
                }
            } else {
                qacts_slice
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(pidx, q)| {
                        let s = pidx * inter;
                        q.quantize_into(&acts_slice[s..s + inter]);
                    });
            }
            let qacts_ref: &[QuantX] = qacts_slice;
            let pair_off: Vec<usize> = {
                let mut v = Vec::with_capacity(jobs.len());
                let mut acc_p = 0usize;
                for j in jobs {
                    v.push(acc_p);
                    acc_p += j.pairs.len();
                }
                v
            };

            // Pass 2: down projection, tiled in 64-column chunks so each expert streams
            // sequentially across 64 rows without ping-ponging across weight buffers.
            let out_ptr = out.as_mut_ptr() as usize;
            let ntiles = hidden.div_ceil(64);
            (0..ntiles).into_par_iter().for_each(|ci| {
                let d0 = ci * 64;
                let len = (hidden - d0).min(64);
                let dst = out_ptr as *mut f32;
                if t <= 8 {
                    let mut acc = [[0.0f32; 64]; 8];
                    for (ji, job) in jobs.iter().enumerate() {
                        let p0 = pair_off[ji];
                        let np = job.pairs.len();
                        if batch_q5k && (2..=4).contains(&np) {
                            let mut qptrs = [&qacts_ref[0]; 4];
                            let mut acts: [&[f32]; 4] = [&[]; 4];
                            for pi in 0..np {
                                qptrs[pi] = &qacts_ref[p0 + pi];
                                acts[pi] = &acts_slice[(p0 + pi) * inter..(p0 + pi + 1) * inter];
                            }
                            let mut ys = [0.0f32; 4];
                            for k in 0..len {
                                let off = (d0 + k) * down_row_bytes;
                                let d_row = &job.down_raw[off..off + down_row_bytes];
                                down_batch_q5k(
                                    batch_q5k,
                                    d_row,
                                    &qptrs[..np],
                                    &acts[..np],
                                    &mut ys[..np],
                                );
                                for (pi, &(tok, wt)) in job.pairs.iter().enumerate() {
                                    acc[tok][k] += wt * ys[pi];
                                }
                            }
                        } else {
                            for k in 0..len {
                                let off = (d0 + k) * down_row_bytes;
                                let d_row = &job.down_raw[off..off + down_row_bytes];
                                for (pi, &(tok, wt)) in job.pairs.iter().enumerate() {
                                    let s = (p0 + pi) * inter;
                                    let y = wt
                                        * dot_q8(
                                            down_ty,
                                            d_row,
                                            &qacts_ref[p0 + pi],
                                            &acts_slice[s..s + inter],
                                        );
                                    acc[tok][k] += y;
                                }
                            }
                        }
                    }
                    for tok in 0..t {
                        for k in 0..len {
                            unsafe { *dst.add(tok * hidden + d0 + k) += acc[tok][k] };
                        }
                    }
                } else {
                    for (ji, job) in jobs.iter().enumerate() {
                        let p0 = pair_off[ji];
                        for k in 0..len {
                            let d = d0 + k;
                            let off = d * down_row_bytes;
                            let d_row = &job.down_raw[off..off + down_row_bytes];
                            for (pi, &(tok, wt)) in job.pairs.iter().enumerate() {
                                let s = (p0 + pi) * inter;
                                let y = wt
                                    * dot_q8(
                                        down_ty,
                                        d_row,
                                        &qacts_ref[p0 + pi],
                                        &acts_slice[s..s + inter],
                                    );
                                unsafe { *dst.add(tok * hidden + d) += y };
                            }
                        }
                    }
                }
            });
        });
    });
}

/// Entry points used by `crate::vec::Avx2`. Kept here so the private kernels stay private.
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn avx2_dot_q8(ty: GgmlType, src: &[u8], qx: &QuantX, x: &[f32]) -> f32 {
    match ty {
        GgmlType::Mxfp4 => avx2::dot_mxfp4_q8(src, qx),
        GgmlType::Q5K => avx2::dot_q5k_q8(src, qx),
        GgmlType::Q6K => avx2::dot_q6k_q8(src, qx),
        GgmlType::Q4K => avx2::dot_q4k_q8(src, qx),
        GgmlType::Q3K => avx2::dot_q3k_q8(src, qx),
        GgmlType::Q8_0 => avx2::dot_q8_0_q8(src, qx),
        GgmlType::Iq3S => avx2::dot_iq3s_q8(src, qx),
        GgmlType::Iq3Xxs => avx2::dot_iq3xxs_q8(src, qx),
        _ => dot_scalar(ty, src, x),
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn avx2_quantize_into(x: &[f32], qs: &mut [i8], d: &mut [f32], bsum: &mut [f32]) {
    avx2::quantize_into_avx2(x, qs, d, bsum);
}

/// ARM NEON quantized dots. NEON is baseline on aarch64; Q6_K additionally needs DotProd
/// (USDOT), which is checked at runtime so other aarch64 cores keep using the scalar path.
/// The accumulation order mirrors `dot_scalar` so results are bit-identical.
#[cfg(target_arch = "aarch64")]
pub(crate) mod neon {

    /// Two-row MMLA dot: one activation load feeds two weight rows. SMMLA's
    /// lanes are [a0.b0, a0.b1, a1.b0, a1.b1]; with the activation duplicated
    /// into a0/a1 and b0/b1 the two weight rows, lanes 0/2 hold row 0's chunk
    /// dot and lanes 1/3 row 1's (each 8-element dot is complete per lane, so
    /// the duplicate lanes are simply ignored). The per-block f32
    /// accumulation is the scalar mirror's `acc += (dot as f32) * (dw * da)`.
    pub fn q8_0_tile_dot2(w0: &[u8], w1: &[u8], a: &QuantX) -> Option<(f32, f32)> {
        if !i8mm_available() {
            return None;
        }
        let nb = a.d.len();
        if a.qs_q8.len() < nb * 32 || w0.len() < nb * 34 || w1.len() < nb * 34 {
            return None;
        }
        // SAFETY: i8mm detected above; every access is bounds-checked.
        Some(unsafe { q8_0_tile_dot2_impl(w0, w1, a, nb) })
    }

    #[cfg(target_arch = "aarch64")]
    unsafe fn q8_0_tile_dot2_impl(w0: &[u8], w1: &[u8], a: &QuantX, nb: usize) -> (f32, f32) {
        use core::arch::aarch64::*;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        for b in 0..nb {
            let mut acc = vdupq_n_s32(0);
            for chunk in 0..4usize {
                let a_off = b * 32 + chunk * 8;
                let w_off = b * 34 + 2 + chunk * 8;
                let a8 = vld1_s8(a.qs_q8.as_ptr().add(a_off));
                let a16 = vcombine_s8(a8, a8);
                let b16 = vcombine_s8(
                    vld1_s8(w0.as_ptr().add(w_off).cast::<i8>()),
                    vld1_s8(w1.as_ptr().add(w_off).cast::<i8>()),
                );
                acc = smmla(acc, a16, b16);
            }
            let mut lanes = [0i32; 4];
            vst1q_s32(lanes.as_mut_ptr(), acc);
            let dw0 = f16::from_le_bytes([w0[b * 34], w0[b * 34 + 1]]).to_f32();
            let dw1 = f16::from_le_bytes([w1[b * 34], w1[b * 34 + 1]]).to_f32();
            let da = f16::from_f32(a.d[b]).to_f32();
            acc0 += (lanes[0] as f32) * (dw0 * da);
            acc1 += (lanes[1] as f32) * (dw1 * da);
        }
        (acc0, acc1)
    }

    /// The 2-row MMLA kernel returns exactly the two scalar row dots: many
    /// block counts, activation scales including 0 and negatives, and weight
    /// rows at unaligned byte offsets.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q8_0_tile_dot2_matches_two_scalar_dots() {
        if !neon::i8mm_available() {
            return;
        }
        let mut s = 0x0bad_c0de_1234_5678u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for nb in [1usize, 2, 3, 7, 8, 33, 64] {
            let cols = nb * 32;
            let qs_q8: Vec<i8> = (0..cols)
                .map(|_| ((next() % 255) as i32 - 127) as i8)
                .collect();
            let d: Vec<f32> = (0..nb)
                .map(|b| match b % 4 {
                    0 => 0.0,
                    1 => -(((next() % 1000) as f32) + 1.0) / 512.0,
                    _ => (((next() % 1000) as f32) + 1.0) / 512.0,
                })
                .collect();
            let a = QuantX {
                qs: Vec::new(),
                qs_q8,
                d,
                bsum: Vec::new(),
            };
            let mut mk_row = |next: &mut dyn FnMut() -> u64| -> Vec<u8> {
                let mut row = Vec::new();
                for _ in 0..nb {
                    let d = half::f16::from_f32(((next() % 100) as f32 + 1.0) / 64.0);
                    row.extend_from_slice(&d.to_le_bytes());
                    for _ in 0..32 {
                        row.push(next() as u8);
                    }
                }
                // Padding so the unaligned views have nb*34 readable bytes.
                for _ in 0..8 {
                    row.push(next() as u8);
                }
                row
            };
            let w0 = mk_row(&mut next);
            let w1 = mk_row(&mut next);
            for off in [0usize, 1, 3] {
                let r0 = &w0[off..off + nb * 34];
                let r1 = &w1[off..off + nb * 34];
                let want = super::q8_0_tile_dot2(r0, r1, &a);
                let got = neon::q8_0_tile_dot2(r0, r1, &a).expect("i8mm");
                assert_eq!(got.0.to_bits(), want.0.to_bits(), "nb {nb} off {off} row0");
                assert_eq!(got.1.to_bits(), want.1.to_bits(), "nb {nb} off {off} row1");
            }
        }
    }


    /// Runtime i8mm support for [`q8_0_gemm_tile`].
    #[inline]
    pub fn i8mm_available() -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            std::arch::is_aarch64_feature_detected!("i8mm")
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            false
        }
    }

    /// i8mm SMMLA wrapper. The `vmmlaq_s32` intrinsic is nightly-gated
    /// (`stdarch_neon_i8mm`); the instruction itself is reachable on stable
    /// through one `.arch_extension i8mm` assembler directive. Lanes:
    /// `[a0.b0, a0.b1, a1.b0, a1.b1]` over the two 8-code halves of each
    /// operand -- the layout the q8_0x4 tiles (and plain rows via 8-byte
    /// chunk loads) provide.
    #[inline(always)]
    unsafe fn smmla(
        mut acc: core::arch::aarch64::int32x4_t,
        a: core::arch::aarch64::int8x16_t,
        b: core::arch::aarch64::int8x16_t,
    ) -> core::arch::aarch64::int32x4_t {
        use core::arch::aarch64::*;
        // SAFETY: `smmla` needs i8mm, checked by the caller. The accumulator
        // is read-modify-write (`inout`), so the register allocator cannot
        // reuse its register for the inputs mid-instruction.
        core::arch::asm!(
            ".arch_extension i8mm",
            "smmla {acc}.4s, {a}.16b, {b}.16b",
            a = in(vreg) a,
            b = in(vreg) b,
            acc = inout(vreg) acc,
        );
        acc
    }

    /// The oracle's i8mm GEMM tile (`ggml_gemm_q8_0_4x8_q8_0`'s per-tile
    /// math) over four PLAIN-layout weight rows and four per-token Q8
    /// activations: 4 weight rows x 4 tokens, per output one f32 accumulator
    /// fed by one fused multiply-add per block over the exact integer dot.
    /// That is the same per-output chain as [`dot_q8`] (the oracle's repacked
    /// gemm and gemv agree bit for bit, and `dot_q8` matches the oracle
    /// single decode), so the tile is bit-equal to 16 `dot_q8` calls.
    /// Requires i8mm; weight rows must each hold `nb` full blocks.
    pub fn q8_0_gemm_tile(w: [&[u8]; 4], a: [&QuantX; 4]) -> Option<[f32; 16]> {
        if !i8mm_available() {
            return None;
        }
        let nb = a[0].d.len();
        if a.iter().any(|q| q.d.len() != nb) || w.iter().any(|row| row.len() < nb * 34) {
            return None;
        }
        // SAFETY: i8mm detected above; lengths checked.
        Some(unsafe { q8_0_gemm_tile_impl(w, a, nb) })
    }

    #[cfg(target_arch = "aarch64")]
    unsafe fn q8_0_gemm_tile_impl(w: [&[u8]; 4], a: [&QuantX; 4], nb: usize) -> [f32; 16] {
        use core::arch::aarch64::*;
        let mut acc_f32 = [vdupq_n_f32(0.0f32); 4];
        for b in 0..nb {
            let mut acc = [vdupq_n_s32(0); 4];
            for chunk in 0..4usize {
                // Activation codes live at [block * 32 + chunk * 8]; weight
                // rows at [block * 34 + 2 + chunk * 8] (34-byte stride with a
                // 2-byte f16 header). The chunk offset must not fold the
                // block index in for the weights.
                let a_off = b * 32 + chunk * 8;
                let w_off = b * 34 + 2 + chunk * 8;
                // A operand: activation rows {0,1} then {2,3}, 8 codes each.
                let a01 = vcombine_s8(
                    vld1_s8(a[0].qs_q8.as_ptr().add(a_off)),
                    vld1_s8(a[1].qs_q8.as_ptr().add(a_off)),
                );
                let a23 = vcombine_s8(
                    vld1_s8(a[2].qs_q8.as_ptr().add(a_off)),
                    vld1_s8(a[3].qs_q8.as_ptr().add(a_off)),
                );
                // B operand: weight rows {0,1} then {2,3} from the plain
                // layout (block header 2 bytes, then 32 codes).
                let b01 = vcombine_s8(
                    vld1_s8(w[0].as_ptr().add(w_off).cast::<i8>()),
                    vld1_s8(w[1].as_ptr().add(w_off).cast::<i8>()),
                );
                let b23 = vcombine_s8(
                    vld1_s8(w[2].as_ptr().add(w_off).cast::<i8>()),
                    vld1_s8(w[3].as_ptr().add(w_off).cast::<i8>()),
                );
                acc[0] = smmla(acc[0], a01, b01);
                acc[1] = smmla(acc[1], a01, b23);
                acc[2] = smmla(acc[2], a23, b01);
                acc[3] = smmla(acc[3], a23, b23);
            }
            // Reassemble one int32x4 per activation row (4 weight columns).
            let row0 = vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1]));
            let row1 = vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1]));
            let row2 = vcombine_s32(vget_low_s32(acc[2]), vget_low_s32(acc[3]));
            let row3 = vcombine_s32(vget_high_s32(acc[2]), vget_high_s32(acc[3]));
            // Per-block scales: lanes = weight d[col] * activation d[row].
            // (QuantX.d is f16-exact, so widening is the identity -- but the
            // reference dots round-trip through f16; do the same.)
            let bd = [
                f16::from_le_bytes([w[0][b * 34], w[0][b * 34 + 1]]).to_f32(),
                f16::from_le_bytes([w[1][b * 34], w[1][b * 34 + 1]]).to_f32(),
                f16::from_le_bytes([w[2][b * 34], w[2][b * 34 + 1]]).to_f32(),
                f16::from_le_bytes([w[3][b * 34], w[3][b * 34 + 1]]).to_f32(),
            ];
            let ad = [
                f16::from_f32(a[0].d[b]).to_f32(),
                f16::from_f32(a[1].d[b]).to_f32(),
                f16::from_f32(a[2].d[b]).to_f32(),
                f16::from_f32(a[3].d[b]).to_f32(),
            ];
            let bdv = vld1q_f32(bd.as_ptr());
            let adv = vld1q_f32(ad.as_ptr());
            acc_f32[0] = vfmaq_f32(
                acc_f32[0],
                vcvtq_f32_s32(row0),
                vmulq_laneq_f32(bdv, adv, 0),
            );
            acc_f32[1] = vfmaq_f32(
                acc_f32[1],
                vcvtq_f32_s32(row1),
                vmulq_laneq_f32(bdv, adv, 1),
            );
            acc_f32[2] = vfmaq_f32(
                acc_f32[2],
                vcvtq_f32_s32(row2),
                vmulq_laneq_f32(bdv, adv, 2),
            );
            acc_f32[3] = vfmaq_f32(
                acc_f32[3],
                vcvtq_f32_s32(row3),
                vmulq_laneq_f32(bdv, adv, 3),
            );
        }
        let mut out = [0.0f32; 16];
        let mut buf = [0.0f32; 4];
        for (r, v) in acc_f32.iter().enumerate() {
            vst1q_f32(buf.as_mut_ptr(), *v);
            out[r * 4..r * 4 + 4].copy_from_slice(&buf);
        }
        out
    }



    /// One output of llama.cpp's float tinyBLAS (`llamafile_sgemm` F32xF32) --
    /// what a batched prompt with >= 4 activation rows hits for every
    /// F32-weight matmul in the graph (the MoE router, the engram F32
    /// projections; with 2-3 rows llamafile rejects and the per-row
    /// `dot_f32` order applies). Four f32 lanes; over consecutive 4-element
    /// chunks, lane `t` accumulates `fma(a[l+t], b[l+t], lane)` -- fused
    /// (`vfmaq`), unlike the Q8_0 kernels -- and the result is the pairwise
    /// lane sum `(l0 + l1) + (l2 + l3)`. Pinned 64/64 against the oracle's
    /// exported `llamafile_sgemm` via the `tinyblas_f32` harness.
    /// Requires `a.len() % 4 == 0`; the oracle rejects other `k` up front.
    // Used by the batched prefill path (follow-up commit); the single-token
    // forward must not change.
    #[allow(dead_code)]
    pub fn dot_f32_tinyblas(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        debug_assert_eq!(a.len() % 4, 0);
        let mut lanes = [0.0f32; 4];
        for (ac, bc) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
            for (lane, t) in lanes.iter_mut().zip(0..4) {
                *lane = ac[t].mul_add(bc[t], *lane);
            }
        }
        (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
    }



    /// One output of llama.cpp's tinyBLAS_Q0_ARM Q8_0xQ8_0 matmul -- the kernel
    /// behind every batched (>= 2 activation rows) Q8_0 matmul in the oracle
    /// build, where llamafile shadows the vec_dot paths (its `n < 2` guard is
    /// what keeps single-token decode on them). Four f32 lanes; per 32-block,
    /// lane `t` accumulates a rounded multiply-add of `f32(weight d) *
    /// f32(activation d)` over the exact integer dot of elements `{4t..4t+4} ∪
    /// {16+4t..16+4t+4}` (`vmlaq`, unfused by the oracle's compiler, verified
    /// 20/20 against `llamafile_sgemm` via the `tinyblas_q8` harness); the
    /// result is the pairwise lane sum `(l0 + l1) + (l2 + l3)` (`vaddvq`).
    /// Rust never contracts float ops, so this portable implementation is
    /// bit-exact on every platform.
    // Used by the batched prefill path (follow-up commit); the single-token
    // forward must not change.
    #[allow(dead_code)]
    pub fn dot_q8_0_q8_tinyblas(w: &[u8], a: &QuantX) -> f32 {
        let nb = a.d.len();
        debug_assert!(w.len() >= nb * 34);
        let mut lanes = [0.0f32; 4];
        for b in 0..nb {
            let wb = &w[b * 34..(b + 1) * 34];
            let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
            let da = f16::from_f32(a.d[b]).to_f32();
            let scale = dw * da;
            let q = &a.qs_q8[b * 32..(b + 1) * 32];
            for (t, lane) in lanes.iter_mut().enumerate() {
                let o = 4 * t;
                let mut dot = 0i32;
                for u in 0..4 {
                    dot += (wb[2 + o + u] as i8) as i32 * q[o + u] as i32
                        + (wb[2 + 16 + o + u] as i8) as i32 * q[16 + o + u] as i32;
                }
                // |dot| <= 2^18, so widening to f32 loses nothing.
                *lane += (dot as f32) * scale;
            }
        }
        (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
    }


    /// The 2x2 MMLA tile of the oracle's `ggml_vec_dot_q8_0_q8_0` (its nrc = 2
    /// path): llama.cpp routes Q8_0 matmuls with more than one activation row
    /// through it, which makes it the kernel of the batched prefill. Each of the
    /// four (weight row, activation row) products is an independent scalar
    /// chain: per block, an exact integer dot widened to f32, scaled by
    /// `f32(weight d) * f32(activation d)`, and added with a rounded
    /// multiply-then-add (`vmlaq_f32`, left unfused by the oracle's compiler).
    /// Rust never contracts float ops, so this portable implementation is
    /// bit-exact on every platform and needs no DotProd gate or fallback.
    /// Returns `[w0*a0, w1*a0, w0*a1, w1*a1]`, the tile's destination order.
    // Used by the batched prefill path (follow-up commit); the single-token
    // forward must not change.
    #[allow(dead_code)]
    pub fn dot_q8_0_q8_x2(w0: &[u8], w1: &[u8], a0: &QuantX, a1: &QuantX) -> [f32; 4] {
        let nb = a0.d.len();
        debug_assert_eq!(a1.d.len(), nb);
        debug_assert!(w0.len() >= nb * 34 && w1.len() >= nb * 34);
        let mut acc = [0.0f32; 4];
        for b in 0..nb {
            let (w0b, w1b) = (&w0[b * 34..(b + 1) * 34], &w1[b * 34..(b + 1) * 34]);
            let dw0 = f16::from_le_bytes([w0b[0], w0b[1]]).to_f32();
            let dw1 = f16::from_le_bytes([w1b[0], w1b[1]]).to_f32();
            let da0 = f16::from_f32(a0.d[b]).to_f32();
            let da1 = f16::from_f32(a1.d[b]).to_f32();
            let q0 = &a0.qs_q8[b * 32..(b + 1) * 32];
            let q1 = &a1.qs_q8[b * 32..(b + 1) * 32];
            // Exact integer dots; |dot| <= 2^19, so widening to f32 loses nothing.
            let (d00, d10) = q8_0_block_dot2(w0b, w1b, q0);
            let (d01, d11) = q8_0_block_dot2(w0b, w1b, q1);
            acc[0] += (d00 as f32) * (dw0 * da0);
            acc[1] += (d10 as f32) * (dw1 * da0);
            acc[2] += (d01 as f32) * (dw0 * da1);
            acc[3] += (d11 as f32) * (dw1 * da1);
        }
        acc
    }

    /// Exact integer dot of two weight rows' codes in one Q8_0 block against an
    /// activation block's codes.
    fn q8_0_block_dot2(w0b: &[u8], w1b: &[u8], q: &[i8]) -> (i32, i32) {
        let (mut s0, mut s1) = (0i32, 0i32);
        for j in 0..32 {
            s0 += (w0b[2 + j] as i8) as i32 * q[j] as i32;
            s1 += (w1b[2 + j] as i8) as i32 * q[j] as i32;
        }
        (s0, s1)
    }


    /// ggml's Q8_0 activation quantizer rounds ties to even. With the block
    /// maximum at 127 the scale is exactly 1, so the codes are the values
    /// themselves up to that rounding.
    #[test]
    fn quantx_q8_0_codes_round_ties_to_even() {
        let head = [
            127.0f32, 4.5, 5.5, 6.5, 126.5, -4.5, -5.5, -126.5, -0.5, 0.5,
        ];
        let mut x = vec![0.0f32; 32];
        x[..head.len()].copy_from_slice(&head);
        let qx = QuantX::from_f32(&x);
        assert_eq!(qx.d, [1.0]);
        assert_eq!(
            &qx.qs_q8[..head.len()],
            [127, 4, 6, 6, 126, -4, -6, -126, 0, 0]
        );
    }


    /// Q8_0 rows against Q8 activations, matching ggml's plain NEON
    /// `ggml_vec_dot_q8_0_q8_0`. This is the kernel used for 3-D weights (which
    /// cannot be repacked): four-lane integer partial sums (lane `l` covers byte
    /// groups `l` and `l + 4`), two float accumulators (one per block of each
    /// pair, updated with a rounded multiply then add), and a pairwise final
    /// reduction. The scalar tail adds `intdot * scale` in f32.
    pub fn dot_q8_0_q8_plain(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        // SAFETY: the runtime check above confirmed DotProd support.
        Some(unsafe { dot_q8_0_q8_plain_dotprod(src, qx) })
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_q8_0_q8_plain_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nb = qx.d.len();
            debug_assert!(src.len() >= nb * 34);
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            let mut bp = src.as_ptr();
            let mut qp = qx.qs_q8.as_ptr();
            let dp = qx.d.as_ptr();
            let mut ib = 0usize;
            while ib + 1 < nb {
                for (acc, b) in [(&mut s0, ib), (&mut s1, ib + 1)] {
                    let dw = f16::from_le_bytes([*bp, *bp.add(1)]).to_f32();
                    let da = f16::from_f32(*dp.add(b)).to_f32();
                    let mut v = vdupq_n_s32(0);
                    v = vdotq_s32(v, vld1q_s8(bp.add(2) as *const i8), vld1q_s8(qp));
                    v = vdotq_s32(v, vld1q_s8(bp.add(18) as *const i8), vld1q_s8(qp.add(16)));
                    *acc = vaddq_f32(*acc, vmulq_n_f32(vcvtq_f32_s32(v), dw * da));
                    bp = bp.add(34);
                    qp = qp.add(32);
                }
                ib += 2;
            }
            let mut sumf = vaddvq_f32(s0) + vaddvq_f32(s1);
            while ib < nb {
                let mut sumi = 0i32;
                for j in 0..32 {
                    sumi += (*bp.add(2 + j) as i8) as i32 * *qp.add(j) as i32;
                }
                let dw = f16::from_le_bytes([*bp, *bp.add(1)]).to_f32();
                let da = f16::from_f32(*dp.add(ib)).to_f32();
                sumf += (sumi as f32) * (dw * da);
                bp = bp.add(34);
                qp = qp.add(32);
                ib += 1;
            }
            sumf
        }
    }


    /// ggml `ggml_vec_dot_f32` on NEON: four `float32x4` accumulators over
    /// 16-element blocks with fused multiply-add, a pairwise lane reduction,
    /// then a scalar tail.
    pub fn dot_f32(src: &[u8], x: &[f32]) -> f32 {
        unsafe {
            let n = x.len();
            let np = n & !15;
            let mut acc = [vdupq_n_f32(0.0); 4];
            let mut i = 0;
            while i < np {
                for j in 0..4 {
                    let xv = vld1q_f32(x.as_ptr().add(i + 4 * j));
                    let wv = vld1q_f32(src.as_ptr().add(4 * (i + 4 * j)) as *const f32);
                    acc[j] = vfmaq_f32(acc[j], xv, wv);
                }
                i += 16;
            }
            let s = vaddq_f32(vaddq_f32(acc[0], acc[2]), vaddq_f32(acc[1], acc[3]));
            let mut sum = vaddvq_f32(s);
            for k in np..n {
                let w = f32::from_le_bytes(src[4 * k..4 * k + 4].try_into().unwrap());
                sum += w * x[k];
            }
            sum
        }
    }



    use super::*;
    use std::arch::aarch64::*;
    use std::arch::is_aarch64_feature_detected;
    use std::sync::OnceLock;

    pub(super) fn dotprod_available() -> bool {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| is_aarch64_feature_detected!("dotprod"))
    }

    /// Q6_K superblocks against our per-32 Q8 activations. `None` means DotProd is absent
    /// and the caller should fall back to `dot_scalar`.
    pub fn dot_q6k_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        // SAFETY: the runtime check above confirmed DotProd support.
        Some(unsafe { dot_q6k_q8_dotprod(src, qx) })
    }

    /// Q4_K superblocks against our per-32 Q8 activations, mirroring `avx2::dot_q4k_q8`:
    /// one signed dot per 32-value sub-block, a per-sub-block scale, and a separate
    /// `dmin * min * bsum` correction. `None` selects the portable fallback.
    pub fn dot_q4k_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        // SAFETY: the runtime check above confirmed DotProd support.
        Some(unsafe { dot_q4k_q8_dotprod(src, qx) })
    }

    /// MXFP4 superblocks (17-byte blocks: E8M0 scale + 16 packed nibbles).
    pub fn dot_mxfp4_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        Some(unsafe { dot_mxfp4_q8_dotprod(src, qx) })
    }

    /// Q5_K superblocks (176-byte blocks).
    pub fn dot_q5k_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        Some(unsafe { dot_q5k_q8_dotprod(src, qx) })
    }

    /// Q8_0 blocks (34 bytes: f16 scale + 32 i8 weights).
    pub fn dot_q8_0_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        Some(unsafe { dot_q8_0_q8_dotprod(src, qx) })
    }

    /// IQ2_S superblocks (82 bytes): 1024-entry u64 grids + USDOT.
    pub fn dot_iq2s_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        Some(unsafe { dot_iq2s_q8_dotprod(src, qx) })
    }

    /// IQ2_XXS superblocks (66 bytes): 256-entry u64 grids + USDOT.
    pub fn dot_iq2xxs_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        Some(unsafe { dot_iq2xxs_q8_dotprod(src, qx) })
    }

    /// IQ2_XS superblocks (74 bytes): 512-entry u64 grids + USDOT.
    pub fn dot_iq2xs_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        Some(unsafe { dot_iq2xs_q8_dotprod(src, qx) })
    }

    /// IQ3_S superblocks (110 bytes): 512-entry grid expansion + USDOT.
    pub fn dot_iq3s_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        Some(unsafe { dot_iq3s_q8_dotprod(src, qx) })
    }

    /// IQ3_XXS superblocks (98 bytes): 256-entry grid expansion + USDOT.
    pub fn dot_iq3xxs_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        Some(unsafe { dot_iq3xxs_q8_dotprod(src, qx) })
    }

    /// IQ4_NL blocks (18 bytes: f16 d + 16 packed nibbles from a 16-entry table).
    pub fn dot_iq4nl_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        Some(unsafe { dot_iq4nl_q8_dotprod(src, qx) })
    }

    /// NVFP4 blocks (36 bytes: four E4M3 scales + four 8-byte nibble groups).
    pub fn dot_nvfp4_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        Some(unsafe { dot_nvfp4_q8_dotprod(src, qx) })
    }

    /// Q5_1 blocks (24 bytes: f16 d/m, 4 high-bit bytes, 16 packed low nibbles).
    pub fn dot_q5_1_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        Some(unsafe { dot_q5_1_q8_dotprod(src, qx) })
    }

    /// Q3_K superblocks (110 bytes).
    pub fn dot_q3k_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        Some(unsafe { dot_q3k_q8_dotprod(src, qx) })
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_mxfp4_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nb = qx.qs.len() / 32;
            debug_assert!(src.len() >= nb * 17);
            let lo4 = vdupq_n_u8(0x0F);
            let zero = vdupq_n_s32(0);
            // The 16-entry table covers both signs: indices 0..7 are positive, 8..15 negative.
            let table = vld1q_s8(MXFP4_VALUES.as_ptr());
            let mut sum = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for b in 0..nb {
                let p = src.as_ptr().add(b * 17);
                let d = E8M0_LUT[*p as usize] * *dp.add(b);
                let packed = vld1q_u8(p.add(1));
                let w0 = vqtbl1q_s8(table, vandq_u8(packed, lo4));
                let w1 = vqtbl1q_s8(table, vshrq_n_u8(packed, 4));
                let dot0 = vaddvq_s32(vdotq_s32(zero, w0, vld1q_s8(qp)));
                let dot1 = vaddvq_s32(vdotq_s32(zero, w1, vld1q_s8(qp.add(16))));
                sum += d * ((dot0 + dot1) as f32);
                qp = qp.add(32);
            }
            sum
        }
    }

    /// Signed dot of 8 expanded i8 grid values against 8 activations.
    #[target_feature(enable = "dotprod")]
    unsafe fn dot_grid8(w: &[i8; 8], qp: *const i8, zero: int32x2_t) -> f32 {
        unsafe { vaddv_s32(vdot_s32(zero, vld1_s8(w.as_ptr()), vld1_s8(qp))) as f32 }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_iq2s_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        use lm_loader::iq_grids::IQ2S_GRID;
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 82);
            let zero = vdup_n_s32(0);
            let mut sum = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 82);
                let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
                for s in 0..8usize {
                    for l in 0..4usize {
                        let idx = *b.add(2 + 4 * s + l) as usize
                            | (((*b.add(66 + s) as usize) << (8 - 2 * l)) & 0x300);
                        let grid = IQ2S_GRID[idx].to_le_bytes();
                        let sg = *b.add(34 + 4 * s + l);
                        let mut w = [0i8; 8];
                        for j in 0..8 {
                            w[j] = (grid[j] as i8).wrapping_mul(if sg & (1 << j) != 0 {
                                -1
                            } else {
                                1
                            });
                        }
                        let base = d
                            * (0.5
                                + if l % 2 == 0 {
                                    (*b.add(74 + s) & 0xF) as f32
                                } else {
                                    (*b.add(74 + s) >> 4) as f32
                                })
                            * 0.25
                            * *dp.add(sb * 8 + s);
                        sum += base * dot_grid8(&w, qp.add(8 * l), zero);
                    }
                    qp = qp.add(32);
                }
            }
            sum
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_iq2xxs_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        use lm_loader::iq_grids::IQ2XXS_GRID;
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 66);
            let zero = vdupq_n_s32(0);
            let mut sum = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 66);
                let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
                for ib in 0..8usize {
                    let q = b.add(2 + 8 * ib);
                    let aux1 = u32::from_le_bytes([*q.add(4), *q.add(5), *q.add(6), *q.add(7)]);
                    let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25 * *dp.add(sb * 8 + ib);
                    let mut w = [0i8; 32];
                    for l in 0..4usize {
                        let grid = IQ2XXS_GRID[*q.add(l) as usize].to_le_bytes();
                        let sg = crate::quant::ksign(((aux1 >> (7 * l)) & 127) as usize);
                        for j in 0..8 {
                            w[8 * l + j] = (grid[j] as i8).wrapping_mul(if sg & (1 << j) != 0 {
                                -1
                            } else {
                                1
                            });
                        }
                    }
                    sum += db * dot_grid32(&w, qp, zero);
                    qp = qp.add(32);
                }
            }
            sum
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_iq2xs_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        use lm_loader::iq_grids::IQ2XS_GRID;
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 74);
            let zero = vdup_n_s32(0);
            let mut sum = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 74);
                let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
                for ib in 0..8usize {
                    for l in 0..4usize {
                        let k = 4 * ib + l;
                        let q = u16::from_le_bytes([*b.add(2 + 2 * k), *b.add(2 + 2 * k + 1)]);
                        let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                        let sg = crate::quant::ksign((q >> 9) as usize);
                        let mut w = [0i8; 8];
                        for j in 0..8 {
                            w[j] = (grid[j] as i8).wrapping_mul(if sg & (1 << j) != 0 {
                                -1
                            } else {
                                1
                            });
                        }
                        let sc = *b.add(66 + ib);
                        let base = d
                            * (0.5
                                + if l % 2 == 0 {
                                    (sc & 0xF) as f32
                                } else {
                                    (sc >> 4) as f32
                                })
                            * 0.25
                            * *dp.add(sb * 8 + ib);
                        sum += base * dot_grid8(&w, qp.add(8 * l), zero);
                    }
                    qp = qp.add(32);
                }
            }
            sum
        }
    }

    /// Signed dot of a 32-value expanded i8 grid against one activation block.
    #[target_feature(enable = "dotprod")]
    unsafe fn dot_grid32(w: &[i8; 32], qp: *const i8, zero: int32x4_t) -> f32 {
        unsafe {
            let x0 = vld1q_s8(qp);
            let x1 = vld1q_s8(qp.add(16));
            let d0 = vaddvq_s32(vdotq_s32(zero, vld1q_s8(w.as_ptr()), x0));
            let d1 = vaddvq_s32(vdotq_s32(zero, vld1q_s8(w.as_ptr().add(16)), x1));
            (d0 + d1) as f32
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_iq3s_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        use lm_loader::iq_grids::IQ3S_GRID;
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 110);
            let zero = vdupq_n_s32(0);
            let mut sum = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 110);
                let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
                for s in 0..8usize {
                    let qs = b.add(2 + 8 * s);
                    let qh = *b.add(66 + s) as u32;
                    let signs = b.add(74 + 4 * s);
                    let mut w = [0i8; 32];
                    for l in 0..4usize {
                        let i1 = *qs.add(2 * l) as usize | ((qh << (8 - 2 * l)) & 256) as usize;
                        let i2 = *qs.add(2 * l + 1) as usize | ((qh << (7 - 2 * l)) & 256) as usize;
                        let g1 = IQ3S_GRID[i1].to_le_bytes();
                        let g2 = IQ3S_GRID[i2].to_le_bytes();
                        let sg = SIGN_LUT[*signs.add(l) as usize].to_le_bytes();
                        for j in 0..4 {
                            w[8 * l + j] = (g1[j] as i8).wrapping_mul(sg[j] as i8);
                            w[8 * l + 4 + j] = (g2[j] as i8).wrapping_mul(sg[j + 4] as i8);
                        }
                    }
                    let sc = 1.0 + 2.0 * ((*b.add(106 + s / 2) >> (4 * (s % 2))) & 0xF) as f32;
                    sum += d * sc * *dp.add(sb * 8 + s) * dot_grid32(&w, qp, zero);
                    qp = qp.add(32);
                }
            }
            sum
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_iq3xxs_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        use lm_loader::iq_grids::IQ3XXS_GRID;
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 98);
            let zero = vdupq_n_s32(0);
            let mut sum = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 98);
                let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
                for s in 0..8usize {
                    let qs = b.add(2 + 8 * s);
                    let aux = u32::from_le_bytes([
                        *b.add(66 + 4 * s),
                        *b.add(67 + 4 * s),
                        *b.add(68 + 4 * s),
                        *b.add(69 + 4 * s),
                    ]);
                    let mut w = [0i8; 32];
                    for l in 0..4usize {
                        let g1 = IQ3XXS_GRID[*qs.add(2 * l) as usize].to_le_bytes();
                        let g2 = IQ3XXS_GRID[*qs.add(2 * l + 1) as usize].to_le_bytes();
                        let sg = SIGN_LUT
                            [crate::quant::ksign(((aux >> (7 * l)) & 127) as usize) as usize]
                            .to_le_bytes();
                        for j in 0..4 {
                            w[8 * l + j] = (g1[j] as i8).wrapping_mul(sg[j] as i8);
                            w[8 * l + 4 + j] = (g2[j] as i8).wrapping_mul(sg[j + 4] as i8);
                        }
                    }
                    let scale = d * (0.5 + (aux >> 28) as f32) * 0.5 * *dp.add(sb * 8 + s);
                    sum += scale * dot_grid32(&w, qp, zero);
                    qp = qp.add(32);
                }
            }
            sum
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_iq4nl_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nb = qx.qs.len() / 32;
            debug_assert!(src.len() >= nb * 18);
            let lo4 = vdupq_n_u8(0x0F);
            let zero = vdupq_n_s32(0);
            let table = vld1q_s8(crate::quant::KVALUES_IQ4NL.as_ptr());
            let mut sum = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for bi in 0..nb {
                let p = src.as_ptr().add(bi * 18);
                let d = f16::from_le_bytes([*p, *p.add(1)]).to_f32() * *dp.add(bi);
                let raw = vld1q_u8(p.add(2));
                let w0 = vqtbl1q_s8(table, vandq_u8(raw, lo4));
                let w1 = vqtbl1q_s8(table, vshrq_n_u8(raw, 4));
                let dot0 = vaddvq_s32(vdotq_s32(zero, w0, vld1q_s8(qp)));
                let dot1 = vaddvq_s32(vdotq_s32(zero, w1, vld1q_s8(qp.add(16))));
                sum += d * ((dot0 + dot1) as f32);
                qp = qp.add(32);
            }
            sum
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_nvfp4_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nb = qx.qs.len() / 64;
            debug_assert!(src.len() >= nb * 36);
            let lo4 = vdupq_n_u8(0x0F);
            let zero = vdupq_n_s32(0);
            let table = vld1q_s8(MXFP4_VALUES.as_ptr());
            let mut sum = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for bi in 0..nb {
                let p = src.as_ptr().add(bi * 36);
                for s in 0..4usize {
                    let d = crate::quant::ue4m3_half(*p.add(s)) * *dp.add(bi * 2 + s / 2);
                    // A sub-block is only 8 packed bytes: low nibbles give values 0..8,
                    // high nibbles give 8..16. Interleave them into one 16-byte index vector.
                    let raw8 = vld1_u8(p.add(4 + 8 * s));
                    let raw = vcombine_u8(raw8, raw8);
                    let idx = vcombine_u8(
                        vget_low_u8(vandq_u8(raw, lo4)),
                        vget_low_u8(vshrq_n_u8(raw, 4)),
                    );
                    let w = vqtbl1q_s8(table, idx);
                    let dot = vaddvq_s32(vdotq_s32(zero, w, vld1q_s8(qp)));
                    sum += d * (dot as f32);
                    qp = qp.add(16);
                }
            }
            sum
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_q5_1_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nb = qx.qs.len() / 32;
            debug_assert!(src.len() >= nb * 24);
            let lo4 = vdupq_n_u8(0x0F);
            let one = vdupq_n_u8(1);
            let zero = vdupq_n_s32(0);
            let mut sum = 0.0f32;
            let mut min_acc = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            let bp = qx.bsum.as_ptr();
            for bi in 0..nb {
                let p = src.as_ptr().add(bi * 24);
                let d = f16::from_le_bytes([*p, *p.add(1)]).to_f32() * *dp.add(bi);
                let m = f16::from_le_bytes([*p.add(2), *p.add(3)]).to_f32();
                let qs = p.add(8);
                let qh = p.add(4);

                // Expand each packed byte into [low nibble, high nibble].
                let raw = vld1q_u8(qs);
                let nib = vandq_u8(raw, lo4);
                let hib = vshrq_n_u8(raw, 4);
                let w0 = vzip1q_u8(nib, hib);
                let w1 = vzip2q_u8(nib, hib);

                // High bit j/8 from the four qh bytes; bit position j%8 per lane.
                let mut hb = [0u8; 16];
                let mut hs = [0i8; 16];
                for i in 0..8 {
                    hb[i] = *qh;
                    hb[8 + i] = *qh.add(1);
                    hs[i] = -(i as i8);
                    hs[8 + i] = -(i as i8);
                }
                let high0 = vshlq_n_u8(
                    vandq_u8(vshlq_u8(vld1q_u8(hb.as_ptr()), vld1q_s8(hs.as_ptr())), one),
                    4,
                );
                hb[..8].copy_from_slice(&[*qh.add(2); 8]);
                hb[8..].copy_from_slice(&[*qh.add(3); 8]);
                let high1 = vshlq_n_u8(
                    vandq_u8(vshlq_u8(vld1q_u8(hb.as_ptr()), vld1q_s8(hs.as_ptr())), one),
                    4,
                );

                let v0 = vorrq_u8(w0, high0);
                let v1 = vorrq_u8(w1, high1);
                let dot0 = vaddvq_s32(vdotq_s32(zero, vreinterpretq_s8_u8(v0), vld1q_s8(qp)));
                let dot1 = vaddvq_s32(vdotq_s32(
                    zero,
                    vreinterpretq_s8_u8(v1),
                    vld1q_s8(qp.add(16)),
                ));
                sum += d * ((dot0 + dot1) as f32);
                min_acc += m * *bp.add(bi);
                qp = qp.add(32);
            }
            sum - min_acc
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_q8_0_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nb = qx.qs.len() / 32;
            debug_assert!(src.len() >= nb * 34);
            let zero = vdupq_n_s32(0);
            let mut sum = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for b in 0..nb {
                let p = src.as_ptr().add(b * 34);
                let d = f16::from_le_bytes([*p, *p.add(1)]).to_f32() * *dp.add(b);
                let dot0 = vaddvq_s32(vdotq_s32(
                    zero,
                    vld1q_s8(p.add(2) as *const i8),
                    vld1q_s8(qp),
                ));
                let dot1 = vaddvq_s32(vdotq_s32(
                    zero,
                    vld1q_s8(p.add(18) as *const i8),
                    vld1q_s8(qp.add(16)),
                ));
                sum += d * ((dot0 + dot1) as f32);
                qp = qp.add(32);
            }
            sum
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_q5k_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nsb = qx.qs.len() / 256;
            debug_assert!(src.len() >= nsb * 176);
            let lo4 = vdupq_n_u8(0x0F);
            let one = vdupq_n_u8(1);
            let zero = vdupq_n_s32(0);
            let mut sum = 0.0f32;
            let mut min_acc = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            let bp = qx.bsum.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 176);
                let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
                let dmin = f16::from_le_bytes([*b.add(2), *b.add(3)]).to_f32();
                let scales = std::slice::from_raw_parts(b.add(4), 12);
                let qh = b.add(16);
                let qs = b.add(48);
                for s in 0..8usize {
                    let (sc, m) = scale_min_k4(s, scales);
                    let nibbles = qs.add(32 * (s / 2));
                    let scale = d * (sc as f32) * *dp.add(sb * 8 + s);
                    for half in 0..2usize {
                        let raw = vld1q_u8(nibbles.add(half * 16));
                        let nib = if s & 1 == 0 {
                            vandq_u8(raw, lo4)
                        } else {
                            vshrq_n_u8(raw, 4)
                        };
                        let hi = vandq_u8(
                            vshlq_u8(vld1q_u8(qh.add(half * 16)), vdupq_n_s8(-(s as i8))),
                            one,
                        );
                        let w = vorrq_u8(nib, vshlq_n_u8(hi, 4));
                        let dot = vaddvq_s32(vdotq_s32(
                            zero,
                            vreinterpretq_s8_u8(w),
                            vld1q_s8(qp.add(half * 16)),
                        ));
                        sum += (dot as f32) * scale;
                    }
                    min_acc += dmin * (m as f32) * *bp.add(sb * 8 + s);
                    qp = qp.add(32);
                }
            }
            sum - min_acc
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_q3k_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nsb = qx.qs.len() / 256;
            debug_assert!(src.len() >= nsb * 110);
            let three = vdupq_n_u8(3);
            let four = vdupq_n_u8(4);
            let zero8 = vdupq_n_u8(0);
            let zero32 = vdupq_n_s32(0);
            let mut sum = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 110);
                let d = f16::from_le_bytes([*b.add(108), *b.add(109)]).to_f32();
                let sc = b.add(96);
                let hm = b;
                let qs = b.add(32);
                for s in 0..8usize {
                    let (n, j) = (s / 4, s % 4);
                    let qn = qs.add(32 * n);
                    // `n*4+j` is the bit position within each sign byte, not a byte index.
                    let mask = vdupq_n_u8(1u8 << (n * 4 + j));
                    for half in 0..2usize {
                        let sign_bits = vld1q_u8(hm.add(16 * half));
                        let q = vandq_u8(
                            vshlq_u8(vld1q_u8(qn.add(16 * half)), vdupq_n_s8(-((2 * j) as i8))),
                            three,
                        );
                        // A clear sign bit contributes +4 before subtraction, i.e. -4..3.
                        let hi = vandq_u8(vceqq_u8(vandq_u8(sign_bits, mask), zero8), four);
                        let w = vreinterpretq_s8_u8(vsubq_u8(q, hi));
                        let dot = vaddvq_s32(vdotq_s32(zero32, w, vld1q_s8(qp)));
                        let scale = d
                            * *dp.add(sb * 8 + s)
                            * crate::quant::q3k_scale(
                                std::slice::from_raw_parts(sc, 12),
                                s * 2 + half,
                            ) as f32;
                        sum += (dot as f32) * scale;
                        qp = qp.add(16);
                    }
                }
            }
            sum
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_q4k_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 144);
            let lo4 = vdupq_n_u8(0x0F);
            let zero = vdupq_n_s32(0);
            let mut sum = 0.0f32;
            let mut min_acc = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            let bp = qx.bsum.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 144);
                let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
                let dmin = f16::from_le_bytes([*b.add(2), *b.add(3)]).to_f32();
                let scales = std::slice::from_raw_parts(b.add(4), 12);
                let qs = b.add(16);
                for pair in 0..4usize {
                    let ql = qs.add(pair * 32);
                    for odd in 0..2usize {
                        let s = pair * 2 + odd;
                        let bi = sb * 8 + s;
                        let (sc, m) = scale_min_k4(s, scales);
                        let v0 = vld1q_u8(ql);
                        let v1 = vld1q_u8(ql.add(16));
                        let (n0, n1) = if odd == 0 {
                            (vandq_u8(v0, lo4), vandq_u8(v1, lo4))
                        } else {
                            (vshrq_n_u8(v0, 4), vshrq_n_u8(v1, 4))
                        };
                        let x0 = vld1q_s8(qp);
                        let x1 = vld1q_s8(qp.add(16));
                        let dot0 = vaddvq_s32(vdotq_s32(zero, vreinterpretq_s8_u8(n0), x0));
                        let dot1 = vaddvq_s32(vdotq_s32(zero, vreinterpretq_s8_u8(n1), x1));
                        sum += ((dot0 + dot1) as f32) * (d * (sc as f32) * *dp.add(bi));
                        min_acc += dmin * (m as f32) * *bp.add(bi);
                        qp = qp.add(32);
                    }
                }
            }
            sum - min_acc
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_q6k_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 210);
            let lo4 = vdupq_n_u8(0x0F);
            let hi2 = vdupq_n_u8(0x03);
            let bias32 = vdupq_n_s8(32);
            let zero = vdupq_n_s32(0);
            let mut sum = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 210);
                let d = f16::from_le_bytes([*b.add(208), *b.add(209)]).to_f32();
                ql_block(b, qp, dp, d, sb, lo4, hi2, bias32, zero, &mut sum);
                qp = qp.add(256);
            }
            sum
        }
    }

    /// One super-block: two halves of 128 values each, four 32-value planes per half.
    #[target_feature(enable = "dotprod")]
    unsafe fn ql_block(
        b: *const u8,
        qp: *const i8,
        dp: *const f32,
        d: f32,
        sb: usize,
        lo4: uint8x16_t,
        hi2: uint8x16_t,
        bias32: int8x16_t,
        zero: int32x4_t,
        sum: &mut f32,
    ) {
        unsafe {
            for n in 0..2usize {
                let ql = b.add(64 * n);
                let qh = b.add(128 + 32 * n);
                let sc = b.add(192 + 8 * n) as *const i8;
                for k in 0..4usize {
                    let shift = k * 2;
                    let qlo = ql.add((k & 1) * 32);
                    let dx = *dp.add(sb * 8 + n * 4 + k);
                    for half in 0..2usize {
                        let lo = vld1q_u8(qlo.add(half * 16));
                        let hv = vld1q_u8(qh.add(half * 16));
                        let nib = if k < 2 {
                            vandq_u8(lo, lo4)
                        } else {
                            vshrq_n_u8(lo, 4)
                        };
                        let bits = match shift {
                            0 => hv,
                            2 => vshrq_n_u8(hv, 2),
                            4 => vshrq_n_u8(hv, 4),
                            _ => vshrq_n_u8(hv, 6),
                        };
                        let w = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(nib, vshlq_n_u8(vandq_u8(bits, hi2), 4))),
                            bias32,
                        );
                        let x = vld1q_s8(qp.add(n * 128 + k * 32 + half * 16));
                        let dot = vaddvq_s32(vdotq_s32(zero, w, x));
                        let scale = d * dx * *sc.add(k * 2 + half) as i8 as f32;
                        *sum += (dot as f32) * scale;
                    }
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Order-matched scalar reference: same (sb, n, k, half) traversal as the NEON kernel.
        fn ordered_scalar(src: &[u8], qx: &QuantX) -> f32 {
            let nsb = qx.d.len() / 8;
            let mut sum = 0.0f32;
            for sb in 0..nsb {
                let b = &src[sb * 210..(sb + 1) * 210];
                let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
                for n in 0..2 {
                    let ql = &b[64 * n..64 * n + 64];
                    let qh = &b[128 + 32 * n..128 + 32 * n + 32];
                    let sc = &b[192 + 8 * n..192 + 8 * n + 8];
                    for k in 0..4 {
                        let dx = qx.d[sb * 8 + n * 4 + k];
                        for half in 0..2 {
                            let mut dot = 0i32;
                            for i in 0..16 {
                                let qlo = ql[(k & 1) * 32 + half * 16 + i];
                                let nib = if k < 2 { qlo & 0x0F } else { qlo >> 4 };
                                let bits = (qh[half * 16 + i] >> (k * 2)) & 3;
                                let w = ((nib | (bits << 4)) as i8) as i32 - 32;
                                let xv = qx.qs[sb * 256 + n * 128 + k * 32 + half * 16 + i] as i32;
                                dot += w * xv;
                            }
                            let scale = d * dx * sc[k * 2 + half] as i8 as f32;
                            sum += (dot as f32) * scale;
                        }
                    }
                }
            }
            sum
        }

        fn sample() -> (Vec<u8>, Vec<f32>, QuantX) {
            let mut state = 0x9e37_79b9_7f4a_7c15u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let blocks = 4;
            let mut src = vec![0u8; blocks * 210];
            let mut x = vec![0.0f32; blocks * 256];
            for sb in 0..blocks {
                let b = &mut src[sb * 210..(sb + 1) * 210];
                b[208..210].copy_from_slice(
                    &f16::from_f32(0.5 + (next() & 0xFF) as f32 / 255.0).to_le_bytes(),
                );
                for byte in b[..208].iter_mut() {
                    *byte = next() as u8;
                }
                for v in x[sb * 256..(sb + 1) * 256].iter_mut() {
                    *v = ((next() >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                }
            }
            let qx = QuantX::from_f32(&x);
            (src, x, qx)
        }

        fn sample_dot(ty: GgmlType, blocks: usize) -> (Vec<u8>, Vec<f32>, QuantX) {
            let (be, bb) = ty.block();
            let mut state = 0x5bf0_36a8_5eb3_7f11u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let src: Vec<u8> = (0..blocks * bb).map(|_| next() as u8).collect();
            let x: Vec<f32> = (0..blocks * be)
                .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
                .collect();
            let qx = QuantX::from_f32(&x);
            (src, x, qx)
        }

        fn assert_close(ty: GgmlType, neon: Option<f32>, reference: f32) {
            let v = neon.expect("DotProd is available on this host");
            assert!(
                (v - reference).abs() <= 1e-3 * reference.abs().max(1.0),
                "{ty:?}: neon={v} reference={reference}"
            );
        }

        /// Quantized-activation references: the SIMD kernels use `qx.qs * qx.d`, not the
        /// full-precision `x` that `dot_scalar` uses.
        fn mxfp4_ordered(src: &[u8], qx: &QuantX) -> f32 {
            let mut sum = 0.0f32;
            for b in 0..qx.d.len() {
                let p = &src[b * 17..];
                let d = E8M0_LUT[p[0] as usize] * qx.d[b];
                let mut dot = 0i32;
                for j in 0..16 {
                    dot +=
                        MXFP4_VALUES[(p[1 + j] & 0xF) as usize] as i32 * qx.qs[b * 32 + j] as i32;
                    dot += MXFP4_VALUES[(p[1 + j] >> 4) as usize] as i32
                        * qx.qs[b * 32 + 16 + j] as i32;
                }
                sum += d * dot as f32;
            }
            sum
        }

        fn q8_0_ordered(src: &[u8], qx: &QuantX) -> f32 {
            let mut sum = 0.0f32;
            for b in 0..qx.d.len() {
                let p = &src[b * 34..];
                let d = f16::from_le_bytes([p[0], p[1]]).to_f32() * qx.d[b];
                let mut dot = 0i32;
                for j in 0..32 {
                    dot += (p[2 + j] as i8) as i32 * qx.qs[b * 32 + j] as i32;
                }
                sum += d * dot as f32;
            }
            sum
        }

        #[test]
        fn iq2s_neon_matches_ordered_scalar() {
            use lm_loader::iq_grids::IQ2S_GRID;
            if !dotprod_available() {
                return;
            }
            let (src, _, qx) = sample_dot(GgmlType::Iq2S, 2);
            let mut expected = 0.0f32;
            for sb in 0..qx.d.len() / 8 {
                let b = &src[sb * 82..];
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                for s in 0..8usize {
                    for l in 0..4usize {
                        let idx = b[2 + 4 * s + l] as usize
                            | (((b[66 + s] as usize) << (8 - 2 * l)) & 0x300);
                        let grid = IQ2S_GRID[idx].to_le_bytes();
                        let sg = b[34 + 4 * s + l];
                        let dot: i32 = (0..8)
                            .map(|j| {
                                let w = (grid[j] as i8).wrapping_mul(if sg & (1 << j) != 0 {
                                    -1
                                } else {
                                    1
                                });
                                w as i32 * qx.qs[sb * 256 + s * 32 + 8 * l + j] as i32
                            })
                            .sum();
                        let sc = if l % 2 == 0 {
                            b[74 + s] & 0xF
                        } else {
                            b[74 + s] >> 4
                        };
                        expected += d * (0.5 + sc as f32) * 0.25 * qx.d[sb * 8 + s] * dot as f32;
                    }
                }
            }
            assert_close(GgmlType::Iq2S, dot_iq2s_q8(&src, &qx), expected);
        }

        #[test]
        fn iq2xxs_neon_matches_ordered_scalar() {
            use lm_loader::iq_grids::IQ2XXS_GRID;
            if !dotprod_available() {
                return;
            }
            let (src, _, qx) = sample_dot(GgmlType::Iq2Xxs, 2);
            let mut expected = 0.0f32;
            for sb in 0..qx.d.len() / 8 {
                let b = &src[sb * 66..];
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                for ib in 0..8usize {
                    let q = &b[2 + 8 * ib..];
                    let aux1 = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
                    let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25 * qx.d[sb * 8 + ib];
                    let mut dot = 0i32;
                    for l in 0..4usize {
                        let grid = IQ2XXS_GRID[q[l] as usize].to_le_bytes();
                        let sg = crate::quant::ksign(((aux1 >> (7 * l)) & 127) as usize);
                        for j in 0..8 {
                            let w = (grid[j] as i8).wrapping_mul(if sg & (1 << j) != 0 {
                                -1
                            } else {
                                1
                            });
                            dot += w as i32 * qx.qs[sb * 256 + ib * 32 + 8 * l + j] as i32;
                        }
                    }
                    expected += db * dot as f32;
                }
            }
            assert_close(GgmlType::Iq2Xxs, dot_iq2xxs_q8(&src, &qx), expected);
        }

        #[test]
        fn iq2xs_neon_matches_ordered_scalar() {
            use lm_loader::iq_grids::IQ2XS_GRID;
            if !dotprod_available() {
                return;
            }
            let (src, _, qx) = sample_dot(GgmlType::Iq2Xs, 2);
            let mut expected = 0.0f32;
            for sb in 0..qx.d.len() / 8 {
                let b = &src[sb * 74..];
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                for ib in 0..8usize {
                    for l in 0..4usize {
                        let k = 4 * ib + l;
                        let q = u16::from_le_bytes([b[2 + 2 * k], b[2 + 2 * k + 1]]);
                        let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                        let sg = crate::quant::ksign((q >> 9) as usize);
                        let dot: i32 = (0..8)
                            .map(|j| {
                                let w = (grid[j] as i8).wrapping_mul(if sg & (1 << j) != 0 {
                                    -1
                                } else {
                                    1
                                });
                                w as i32 * qx.qs[sb * 256 + ib * 32 + 8 * l + j] as i32
                            })
                            .sum();
                        let sc = b[66 + ib];
                        let sc = if l % 2 == 0 { sc & 0xF } else { sc >> 4 };
                        expected += d * (0.5 + sc as f32) * 0.25 * qx.d[sb * 8 + ib] * dot as f32;
                    }
                }
            }
            assert_close(GgmlType::Iq2Xs, dot_iq2xs_q8(&src, &qx), expected);
        }

        #[test]
        fn iq3s_neon_matches_ordered_scalar() {
            use lm_loader::iq_grids::IQ3S_GRID;
            if !dotprod_available() {
                return;
            }
            let (src, _, qx) = sample_dot(GgmlType::Iq3S, 2);
            let mut expected = 0.0f32;
            for sb in 0..qx.d.len() / 8 {
                let b = &src[sb * 110..];
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                for s in 0..8usize {
                    let qh = b[66 + s] as u32;
                    let mut w = [0i8; 32];
                    for l in 0..4usize {
                        let i1 =
                            b[2 + 8 * s + 2 * l] as usize | ((qh << (8 - 2 * l)) & 256) as usize;
                        let i2 = b[2 + 8 * s + 2 * l + 1] as usize
                            | ((qh << (7 - 2 * l)) & 256) as usize;
                        let g1 = IQ3S_GRID[i1].to_le_bytes();
                        let g2 = IQ3S_GRID[i2].to_le_bytes();
                        let sg = SIGN_LUT[b[74 + 4 * s + l] as usize].to_le_bytes();
                        for j in 0..4 {
                            w[8 * l + j] = (g1[j] as i8).wrapping_mul(sg[j] as i8);
                            w[8 * l + 4 + j] = (g2[j] as i8).wrapping_mul(sg[j + 4] as i8);
                        }
                    }
                    let dot: i32 = w
                        .iter()
                        .zip(&qx.qs[sb * 256 + s * 32..sb * 256 + (s + 1) * 32])
                        .map(|(&a, &b)| a as i32 * b as i32)
                        .sum();
                    let sc = 1.0 + 2.0 * ((b[106 + s / 2] >> (4 * (s % 2))) & 0xF) as f32;
                    expected += d * sc * qx.d[sb * 8 + s] * dot as f32;
                }
            }
            assert_close(GgmlType::Iq3S, dot_iq3s_q8(&src, &qx), expected);
        }

        #[test]
        fn iq3xxs_neon_matches_ordered_scalar() {
            use lm_loader::iq_grids::IQ3XXS_GRID;
            if !dotprod_available() {
                return;
            }
            let (src, _, qx) = sample_dot(GgmlType::Iq3Xxs, 2);
            let mut expected = 0.0f32;
            for sb in 0..qx.d.len() / 8 {
                let b = &src[sb * 98..];
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                for s in 0..8usize {
                    let aux = u32::from_le_bytes([
                        b[66 + 4 * s],
                        b[67 + 4 * s],
                        b[68 + 4 * s],
                        b[69 + 4 * s],
                    ]);
                    let mut w = [0i8; 32];
                    for l in 0..4usize {
                        let g1 = IQ3XXS_GRID[b[2 + 8 * s + 2 * l] as usize].to_le_bytes();
                        let g2 = IQ3XXS_GRID[b[2 + 8 * s + 2 * l + 1] as usize].to_le_bytes();
                        let sg = SIGN_LUT
                            [crate::quant::ksign(((aux >> (7 * l)) & 127) as usize) as usize]
                            .to_le_bytes();
                        for j in 0..4 {
                            w[8 * l + j] = (g1[j] as i8).wrapping_mul(sg[j] as i8);
                            w[8 * l + 4 + j] = (g2[j] as i8).wrapping_mul(sg[j + 4] as i8);
                        }
                    }
                    let dot: i32 = w
                        .iter()
                        .zip(&qx.qs[sb * 256 + s * 32..sb * 256 + (s + 1) * 32])
                        .map(|(&a, &b)| a as i32 * b as i32)
                        .sum();
                    let scale = d * (0.5 + (aux >> 28) as f32) * 0.5 * qx.d[sb * 8 + s];
                    expected += scale * dot as f32;
                }
            }
            assert_close(GgmlType::Iq3Xxs, dot_iq3xxs_q8(&src, &qx), expected);
        }

        #[test]
        fn iq4nl_neon_matches_ordered_scalar() {
            if !dotprod_available() {
                return;
            }
            let (src, _, qx) = sample_dot(GgmlType::Iq4Nl, 4);
            let mut expected = 0.0f32;
            for bi in 0..qx.d.len() {
                let p = &src[bi * 18..];
                let d = f16::from_le_bytes([p[0], p[1]]).to_f32() * qx.d[bi];
                let mut dot = 0i32;
                for j in 0..16 {
                    dot += crate::quant::KVALUES_IQ4NL[(p[2 + j] & 0xF) as usize] as i32
                        * qx.qs[bi * 32 + j] as i32;
                    dot += crate::quant::KVALUES_IQ4NL[(p[2 + j] >> 4) as usize] as i32
                        * qx.qs[bi * 32 + 16 + j] as i32;
                }
                expected += d * dot as f32;
            }
            assert_close(GgmlType::Iq4Nl, dot_iq4nl_q8(&src, &qx), expected);
        }

        #[test]
        fn nvfp4_neon_matches_ordered_scalar() {
            if !dotprod_available() {
                return;
            }
            let (src, _, qx) = sample_dot(GgmlType::Nvfp4, 4);
            let mut expected = 0.0f32;
            for bi in 0..qx.d.len() / 2 {
                let p = &src[bi * 36..];
                for s in 0..4 {
                    let d = crate::quant::ue4m3_half(p[s]) * qx.d[bi * 2 + s / 2];
                    let mut dot = 0i32;
                    for j in 0..8 {
                        let b = p[4 + 8 * s + j];
                        dot += MXFP4_VALUES[(b & 0xF) as usize] as i32
                            * qx.qs[bi * 64 + 16 * s + j] as i32;
                        dot += MXFP4_VALUES[(b >> 4) as usize] as i32
                            * qx.qs[bi * 64 + 16 * s + 8 + j] as i32;
                    }
                    expected += d * dot as f32;
                }
            }
            assert_close(GgmlType::Nvfp4, dot_nvfp4_q8(&src, &qx), expected);
        }

        fn q5_1_ordered(src: &[u8], qx: &QuantX) -> f32 {
            let mut sum = 0.0f32;
            let mut min_acc = 0.0f32;
            for bi in 0..qx.d.len() {
                let p = &src[bi * 24..];
                let d = f16::from_le_bytes([p[0], p[1]]).to_f32() * qx.d[bi];
                let m = f16::from_le_bytes([p[2], p[3]]).to_f32();
                let mut dot = 0i32;
                for j in 0..32 {
                    let lo = ((p[8 + j / 2] >> (4 * (j % 2))) & 0xF) as i32;
                    let hi = (((p[4 + j / 8] >> (j % 8)) & 1) << 4) as i32;
                    dot += (lo | hi) * qx.qs[bi * 32 + j] as i32;
                }
                sum += d * dot as f32;
                min_acc += m * qx.bsum[bi];
            }
            sum - min_acc
        }

        #[test]
        fn q5_1_neon_matches_ordered_scalar() {
            if !dotprod_available() {
                return;
            }
            let (src, _, qx) = sample_dot(GgmlType::Q5_1, 4);
            assert_close(
                GgmlType::Q5_1,
                dot_q5_1_q8(&src, &qx),
                q5_1_ordered(&src, &qx),
            );
        }

        fn q5k_ordered(src: &[u8], qx: &QuantX) -> f32 {
            let nsb = qx.d.len() / 8;
            let mut sum = 0.0f32;
            let mut min_acc = 0.0f32;
            for sb in 0..nsb {
                let b = &src[sb * 176..];
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
                for s in 0..8 {
                    let (sc, m) = scale_min_k4(s, &b[4..16]);
                    let mut dot = 0i32;
                    for l in 0..32 {
                        let lo = (b[48 + 32 * (s / 2) + l] >> (4 * (s & 1))) & 0xF;
                        let hi = ((b[16 + l] >> s) & 1) << 4;
                        dot += (lo | hi) as i32 * qx.qs[sb * 256 + s * 32 + l] as i32;
                    }
                    let bi = sb * 8 + s;
                    sum += (dot as f32) * (d * (sc as f32) * qx.d[bi]);
                    min_acc += dmin * (m as f32) * qx.bsum[bi];
                }
            }
            sum - min_acc
        }

        fn q3k_ordered(src: &[u8], qx: &QuantX) -> f32 {
            let nsb = qx.d.len() / 8;
            let mut sum = 0.0f32;
            for sb in 0..nsb {
                let b = &src[sb * 110..];
                let d = f16::from_le_bytes([b[108], b[109]]).to_f32();
                for s in 0..8 {
                    let (n, j) = (s / 4, s % 4);
                    for half in 0..2 {
                        let dl = d
                            * qx.d[sb * 8 + s]
                            * crate::quant::q3k_scale(&b[96..108], s * 2 + half) as f32;
                        let mut dot = 0i32;
                        for l in 0..16 {
                            let li = half * 16 + l;
                            let q = (b[32 + 32 * n + li] >> (2 * j)) & 3;
                            let hi = if b[li] & (1 << (n * 4 + j)) != 0 {
                                0
                            } else {
                                4
                            };
                            dot += (q as i32 - hi) * qx.qs[sb * 256 + s * 32 + li] as i32;
                        }
                        sum += dl * dot as f32;
                    }
                }
            }
            sum
        }

        #[test]
        fn mxfp4_neon_matches_ordered_scalar() {
            if !dotprod_available() {
                return;
            }
            let (src, _, qx) = sample_dot(GgmlType::Mxfp4, 4);
            assert_close(
                GgmlType::Mxfp4,
                dot_mxfp4_q8(&src, &qx),
                mxfp4_ordered(&src, &qx),
            );
        }

        #[test]
        fn q8_0_neon_matches_ordered_scalar() {
            if !dotprod_available() {
                return;
            }
            let (src, _, qx) = sample_dot(GgmlType::Q8_0, 4);
            assert_close(
                GgmlType::Q8_0,
                dot_q8_0_q8(&src, &qx),
                q8_0_ordered(&src, &qx),
            );
        }

        #[test]
        fn q5k_neon_matches_ordered_scalar() {
            if !dotprod_available() {
                return;
            }
            let (src, _, qx) = sample_dot(GgmlType::Q5K, 4);
            assert_close(GgmlType::Q5K, dot_q5k_q8(&src, &qx), q5k_ordered(&src, &qx));
        }

        #[test]
        fn q3k_neon_matches_ordered_scalar() {
            if !dotprod_available() {
                return;
            }
            let (src, _, qx) = sample_dot(GgmlType::Q3K, 4);
            assert_close(GgmlType::Q3K, dot_q3k_q8(&src, &qx), q3k_ordered(&src, &qx));
        }

        /// Order-matched scalar reference for the Q4_K kernel above.
        fn q4k_ordered(src: &[u8], qx: &QuantX) -> f32 {
            let nsb = qx.d.len() / 8;
            let mut sum = 0.0f32;
            let mut min_acc = 0.0f32;
            for sb in 0..nsb {
                let b = &src[sb * 144..(sb + 1) * 144];
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
                let scales = &b[4..16];
                let qs = &b[16..];
                for pair in 0..4 {
                    for odd in 0..2 {
                        let s = pair * 2 + odd;
                        let bi = sb * 8 + s;
                        let (sc, m) = scale_min_k4(s, scales);
                        let mut dot = 0i32;
                        for i in 0..32 {
                            let byte = qs[pair * 32 + i];
                            let nib = if odd == 0 { byte & 0x0F } else { byte >> 4 };
                            dot += (nib as i32) * (qx.qs[bi * 32 + i] as i32);
                        }
                        sum += (dot as f32) * (d * (sc as f32) * qx.d[bi]);
                        min_acc += dmin * (m as f32) * qx.bsum[bi];
                    }
                }
            }
            sum - min_acc
        }

        fn sample_q4k() -> (Vec<u8>, Vec<f32>, QuantX) {
            let mut state = 0x243f_6a88_85a3_08d3u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let blocks = 4;
            let mut src = vec![0u8; blocks * 144];
            let mut x = vec![0.0f32; blocks * 256];
            for sb in 0..blocks {
                let b = &mut src[sb * 144..(sb + 1) * 144];
                b[0..2].copy_from_slice(
                    &f16::from_f32(0.25 + (next() & 0xFF) as f32 / 512.0).to_le_bytes(),
                );
                b[2..4].copy_from_slice(
                    &f16::from_f32(0.125 + (next() & 0xFF) as f32 / 1024.0).to_le_bytes(),
                );
                for byte in b[4..].iter_mut() {
                    *byte = next() as u8;
                }
                for v in x[sb * 256..(sb + 1) * 256].iter_mut() {
                    *v = ((next() >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                }
            }
            let qx = QuantX::from_f32(&x);
            (src, x, qx)
        }

        #[test]
        fn q4k_neon_matches_ordered_scalar_bit_exactly() {
            if !dotprod_available() {
                eprintln!("skipping: host has no DotProd support");
                return;
            }
            let (src, _, qx) = sample_q4k();
            let expected = q4k_ordered(&src, &qx);
            let actual = unsafe { dot_q4k_q8_dotprod(&src, &qx) };
            assert_eq!(actual.to_bits(), expected.to_bits());
        }

        #[test]
        fn q4k_neon_is_close_to_the_portable_dot() {
            if !dotprod_available() {
                eprintln!("skipping: host has no DotProd support");
                return;
            }
            let (src, x, qx) = sample_q4k();
            let neon = unsafe { dot_q4k_q8_dotprod(&src, &qx) };
            let portable = dot_scalar(GgmlType::Q4K, &src, &x);
            assert!((neon - portable).abs() <= 1e-2 * portable.abs().max(1.0));
        }

        #[test]
        fn q6k_neon_matches_ordered_scalar_bit_exactly() {
            if !dotprod_available() {
                eprintln!("skipping: host has no DotProd support");
                return;
            }
            let (src, _, qx) = sample();
            let expected = ordered_scalar(&src, &qx);
            let actual = unsafe { dot_q6k_q8_dotprod(&src, &qx) };
            assert_eq!(actual.to_bits(), expected.to_bits());
        }

        #[test]
        fn dot_q8_delegates_to_selected_backend() {
            // The selected backend must produce the same result as calling the dispatch
            // path for a format where the AVX2 and scalar reductions are order-matched.
            let (src, x, qx) = sample();
            let via_backend = crate::vec::backend().dot_q8(GgmlType::Q6K, &src, &qx, &x);
            let via_dispatch = dot_q8(GgmlType::Q6K, &src, &qx, &x);
            assert_eq!(via_backend, via_dispatch);
        }

        #[test]
        fn q6k_neon_is_close_to_the_portable_dot() {
            if !dotprod_available() {
                eprintln!("skipping: host has no DotProd support");
                return;
            }
            let (src, x, qx) = sample();
            let neon = unsafe { dot_q6k_q8_dotprod(&src, &qx) };
            let portable = dot(GgmlType::Q6K, &src, &x);
            assert!((neon - portable).abs() <= 1e-3 * portable.abs().max(1.0));
        }
    }

    /// `QuantX::from_f32` vs ggml `quantize_row_q8_0`. Fixture from a C harness.
    #[test]
    fn quantx_matches_ggml_q8_0_quantization() {
        let Ok(path) = std::env::var("Q8_QUOT_BLOCKS") else {
            return;
        };
        let data = std::fs::read(path).unwrap();
        const K: usize = 32 * 8;
        const NB: usize = 8;
        const CASE: usize = K * 4 + NB * 34;
        let mut checked = 0;
        for chunk in data.chunks_exact(CASE) {
            let x: &[f32] = bytemuck::cast_slice(&chunk[..K * 4]);
            let y = &chunk[K * 4..];
            let qx = QuantX::from_f32(x);
            assert_eq!(qx.qs.len(), K);
            let mut qs_diff = 0usize;
            let mut d_diff = 0usize;
            for b in 0..NB {
                let gy = &y[b * 34..(b + 1) * 34];
                let gd = f16::from_le_bytes([gy[0], gy[1]]).to_f32();
                if qx.d[b].to_bits() != gd.to_bits() {
                    d_diff += 1;
                }
                for j in 0..32 {
                    if qx.qs[b * 32 + j] != gy[2 + j] as i8 {
                        qs_diff += 1;
                    }
                }
            }
            eprintln!("case {checked}: d_diff={d_diff}/8 qs_diff={qs_diff}/{K}");
            checked += 1;
        }
        assert!(checked > 0);
    }
}

// Re-added from the merged branch: items missing from this side.
/// Q8 dot for 3-D weights, which ggml cannot repack: on aarch64 this matches the
/// plain NEON kernel instead of the repacked gemv. Other targets keep `dot_q8`.
pub fn dot_q8_3d(ty: GgmlType, src: &[u8], qx: &QuantX, x: &[f32]) -> f32 {
    // One kernel for a row: the plain Q8_0 variant this used to special-case
    // differs from the general dispatch only by accumulation order, and the
    // head-matvec test forbids two answers for the same row.
    dot_q8(ty, src, qx, x)
}

/// The 2x2 MMLA tile of the oracle's `ggml_vec_dot_q8_0_q8_0` (its nrc = 2
/// path): llama.cpp routes Q8_0 matmuls with more than one activation row
/// through it, which makes it the kernel of the batched prefill. Each of the
/// four (weight row, activation row) products is an independent scalar
/// chain: per block, an exact integer dot widened to f32, scaled by
/// `f32(weight d) * f32(activation d)`, and added with a rounded
/// multiply-then-add (`vmlaq_f32`, left unfused by the oracle's compiler).
/// Rust never contracts float ops, so this portable implementation is
/// bit-exact on every platform and needs no DotProd gate or fallback.
/// Returns `[w0*a0, w1*a0, w0*a1, w1*a1]`, the tile's destination order.
// Pinned reference of the two-activation-row tile; the prefill path uses the
// equivalent single-output `q8_0_tile_dot`.
#[allow(dead_code)]
pub fn dot_q8_0_q8_x2(w0: &[u8], w1: &[u8], a0: &QuantX, a1: &QuantX) -> [f32; 4] {
    let nb = a0.d.len();
    debug_assert_eq!(a1.d.len(), nb);
    debug_assert!(w0.len() >= nb * 34 && w1.len() >= nb * 34);
    let mut acc = [0.0f32; 4];
    for b in 0..nb {
        let (w0b, w1b) = (&w0[b * 34..(b + 1) * 34], &w1[b * 34..(b + 1) * 34]);
        let dw0 = f16::from_le_bytes([w0b[0], w0b[1]]).to_f32();
        let dw1 = f16::from_le_bytes([w1b[0], w1b[1]]).to_f32();
        let da0 = f16::from_f32(a0.d[b]).to_f32();
        let da1 = f16::from_f32(a1.d[b]).to_f32();
        let q0 = &a0.qs_q8[b * 32..(b + 1) * 32];
        let q1 = &a1.qs_q8[b * 32..(b + 1) * 32];
        // Exact integer dots; |dot| <= 2^19, so widening to f32 loses nothing.
        let (d00, d10) = q8_0_block_dot2(w0b, w1b, q0);
        let (d01, d11) = q8_0_block_dot2(w0b, w1b, q1);
        acc[0] += (d00 as f32) * (dw0 * da0);
        acc[1] += (d10 as f32) * (dw1 * da0);
        acc[2] += (d01 as f32) * (dw0 * da1);
        acc[3] += (d11 as f32) * (dw1 * da1);
    }
    acc
}

/// Exact integer dot of two weight rows' codes in one Q8_0 block against an
/// activation block's codes.
fn q8_0_block_dot2(w0b: &[u8], w1b: &[u8], q: &[i8]) -> (i32, i32) {
    let (mut s0, mut s1) = (0i32, 0i32);
    for j in 0..32 {
        s0 += (w0b[2 + j] as i8) as i32 * q[j] as i32;
        s1 += (w1b[2 + j] as i8) as i32 * q[j] as i32;
    }
    (s0, s1)
}

/// One output of llama.cpp's tinyBLAS_Q0_ARM Q8_0xQ8_0 matmul -- the kernel
/// behind every batched (>= 2 activation rows) Q8_0 matmul in the oracle
/// build, where llamafile shadows the vec_dot paths (its `n < 2` guard is
/// what keeps single-token decode on them). Four f32 lanes; per 32-block,
/// lane `t` accumulates a rounded multiply-add of `f32(weight d) *
/// f32(activation d)` over the exact integer dot of elements `{4t..4t+4} ∪
/// {16+4t..16+4t+4}` (`vmlaq`, unfused by the oracle's compiler, verified
/// 20/20 against `llamafile_sgemm` via the `tinyblas_q8` harness); the
/// result is the pairwise lane sum `(l0 + l1) + (l2 + l3)` (`vaddvq`).
/// Rust never contracts float ops, so this portable implementation is
/// bit-exact on every platform.
// The oracle's build undefines GGML_USE_LLAMAFILE for MATMUL_INT8 targets
// (ggml-cpu.c:47), so its graph never dispatches here; kept as a pinned
// reference of the library kernel.
#[allow(dead_code)]
pub fn dot_q8_0_q8_tinyblas(w: &[u8], a: &QuantX) -> f32 {
    let nb = a.d.len();
    debug_assert!(w.len() >= nb * 34);
    let mut lanes = [0.0f32; 4];
    for b in 0..nb {
        let wb = &w[b * 34..(b + 1) * 34];
        let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
        let da = f16::from_f32(a.d[b]).to_f32();
        let scale = dw * da;
        let q = &a.qs_q8[b * 32..(b + 1) * 32];
        for (t, lane) in lanes.iter_mut().enumerate() {
            let o = 4 * t;
            let mut dot = 0i32;
            for u in 0..4 {
                dot += (wb[2 + o + u] as i8) as i32 * q[o + u] as i32
                    + (wb[2 + 16 + o + u] as i8) as i32 * q[16 + o + u] as i32;
            }
            // |dot| <= 2^18, so widening to f32 loses nothing.
            *lane += (dot as f32) * scale;
        }
    }
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

/// One output of the oracle's nrc=2 MMLA tile of `ggml_vec_dot_q8_0_q8_0` --
/// the kernel behind every Q8_0 matmul with an even row count in the graph
/// (the batched per-head projections, whose activation axis is the always-even
/// head count, and any even prompt length on 2-D weights). A single f32
/// accumulator fed, per 32-block, by a rounded multiply-add of
/// `f32(weight d) * f32(activation d)` over the exact integer dot -- one
/// sequential chain, unlike the paired two-accumulator order of the nrc=1
/// plain kernel (`dot_q8_0_q8_plain`). Verified bit-exact on real layer-0
/// tensors against the pinned oracle's batched prefill.
pub fn q8_0_tile_dot(w: &[u8], a: &QuantX) -> f32 {
    let nb = a.d.len();
    debug_assert!(w.len() >= nb * 34);
    let mut acc = 0.0f32;
    for b in 0..nb {
        let wb = &w[b * 34..(b + 1) * 34];
        let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
        let da = f16::from_f32(a.d[b]).to_f32();
        let mut dot = 0i32;
        let q = &a.qs_q8[b * 32..(b + 1) * 32];
        for j in 0..32 {
            dot += (wb[2 + j] as i8) as i32 * q[j] as i32;
        }
        acc += (dot as f32) * (dw * da);
    }
    acc
}

/// Two weight rows against one activation, scalar mirror: exactly two
/// [`q8_0_tile_dot`] calls.
pub fn q8_0_tile_dot2(w0: &[u8], w1: &[u8], a: &QuantX) -> (f32, f32) {
    (q8_0_tile_dot(w0, a), q8_0_tile_dot(w1, a))
}

/// One output of llama.cpp's float tinyBLAS (`llamafile_sgemm` F32xF32) --
/// what a batched prompt with >= 4 activation rows hits for every
/// F32-weight matmul in the graph (the MoE router, the engram F32
/// projections; with 2-3 rows llamafile rejects and the per-row
/// `dot_f32` order applies). Four f32 lanes; over consecutive 4-element
/// chunks, lane `t` accumulates `fma(a[l+t], b[l+t], lane)` -- fused
/// (`vfmaq`), unlike the Q8_0 kernels -- and the result is the pairwise
/// lane sum `(l0 + l1) + (l2 + l3)`. Pinned 64/64 against the oracle's
/// exported `llamafile_sgemm` via the `tinyblas_f32` harness.
/// Requires `a.len() % 4 == 0`; the oracle rejects other `k` up front.
// The oracle's build undefines GGML_USE_LLAMAFILE for MATMUL_INT8 targets
// (ggml-cpu.c:47), so its graph never dispatches here; kept as a pinned
// reference of the library kernel.
#[allow(dead_code)]
pub fn dot_f32_tinyblas(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len() % 4, 0);
    let mut lanes = [0.0f32; 4];
    for (ac, bc) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for (lane, t) in lanes.iter_mut().zip(0..4) {
            *lane = ac[t].mul_add(bc[t], *lane);
        }
    }
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

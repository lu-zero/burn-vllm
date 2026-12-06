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
    x / (1.0 + crate::hy4_model::expf(-x))
}

#[inline(always)]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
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
    /// Codes for the K-quant and MXFP4 dots, rounded half away from zero.
    pub qs: Vec<i8>,
    /// Codes for the Q8_0 dots, rounded to nearest-even: that is how ggml's own
    /// Q8_0 activation quantizer rounds (`vcvtnq`, `_mm256_cvtps_epi32`).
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
            let inv = if self.d[bi] > 0.0 {
                1.0 / self.d[bi]
            } else {
                0.0
            };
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

#[cfg(target_arch = "aarch64")]
pub(crate) fn neon_dot_q8(ty: GgmlType, src: &[u8], qx: &QuantX) -> Option<f32> {
    match ty {
        GgmlType::Q6K => neon::dot_q6k_q8(src, qx),
        GgmlType::Q4K => neon::dot_q4k_q8(src, qx),
        GgmlType::Q8_0 => neon::dot_q8_0_q8(src, qx),
        _ => None,
    }
}

/// Q8 dot for 3-D weights, which ggml cannot repack: on aarch64 this matches the
/// plain NEON kernel instead of the repacked gemv. Other targets keep `dot_q8`.
pub fn dot_q8_3d(ty: GgmlType, src: &[u8], qx: &QuantX, x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if let Some(v) = match ty {
        GgmlType::Q8_0 => neon::dot_q8_0_q8_plain(src, qx),
        _ => None,
    } {
        return v;
    }
    dot_q8(ty, src, qx, x)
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
            #[cfg(target_arch = "aarch64")]
            {
                sum = neon::dot_f32(src, x);
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                for (&xv, c) in x.iter().zip(src.chunks_exact(4)) {
                    sum += f32::from_le_bytes(c.try_into().unwrap()) * xv;
                }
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
            let mut qp = qx.qs_q8.as_ptr();
            let dp = qx.d.as_ptr();
            for b in 0..nb {
                let dw = f16_bits_to_f32(u16::from_le_bytes([*bp, *bp.add(1)]));
                let q = _mm256_loadu_si256(bp.add(2) as *const __m256i);
                let x = _mm256_loadu_si256(qp as *const __m256i);
                // x is in [-127, 127], so abs(x) never overflows i8.
                let p32 = dot32_i8_i8(x, q, ones);
                // ggml stores a Q8_0 activation scale as ggml_half, so the dot sees the
                // f16-rounded scale even though our QuantX keeps the exact f32 value.
                let da = f16::from_f32(*dp.add(b)).to_f32();
                acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * da), _mm256_cvtepi32_ps(p32), acc);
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
mod neon {
    use super::*;
    use std::arch::aarch64::*;
    use std::arch::is_aarch64_feature_detected;
    use std::sync::OnceLock;

    pub(super) fn dotprod_available() -> bool {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| is_aarch64_feature_detected!("dotprod"))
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

    /// Q8_0 rows against our per-32 Q8 activations, matching the arithmetic of the
    /// repacked MMLA gemv the oracle uses on this class of CPU: a single f32
    /// accumulator per output element, fed by one fused multiply-add per block with
    /// `scale = f16(weight d) * f16(activation d)`. The integer dot is exact, so only
    /// this accumulation order matters for bit-exactness.
    /// `None` means DotProd is absent and the caller falls back to `dot_scalar`.
    ///
    /// This is also the batched kernel: llama.cpp's repacked 4x8 GEMM (`ggml_gemm_
    /// q8_0_4x8_q8_0`, used for >= 4 activation rows of a 2-D repacked weight)
    /// produces bit-identical outputs -- same integer dots, one fused multiply-add
    /// per block, same scales (verified 32/32 via the `gemm_q8` harness), and the
    /// 4x8 interleaved activation quantizer rounds identically to the plain one.
    /// The batched prefill therefore calls this per (weight row, activation row).
    /// (3-D weights are different: batched they go through tinyBLAS, see
    /// `dot_q8_0_q8_tinyblas` below.)
    pub fn dot_q8_0_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        // SAFETY: the runtime check above confirmed DotProd support.
        Some(unsafe { dot_q8_0_q8_dotprod(src, qx) })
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
                // The oracle's compiler contracts `sumf += sumi * (dx * dy)`.
                sumf = (sumi as f32).mul_add(dw * da, sumf);
                bp = bp.add(34);
                qp = qp.add(32);
                ib += 1;
            }
            sumf
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_q8_0_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nb = qx.d.len();
            debug_assert!(src.len() >= nb * 34);
            let zero = vdupq_n_s32(0);
            let mut acc = 0.0f32;
            let mut bp = src.as_ptr();
            let mut qp = qx.qs_q8.as_ptr();
            let dp = qx.d.as_ptr();
            for b in 0..nb {
                let dw = f16::from_le_bytes([*bp, *bp.add(1)]).to_f32();
                let da = f16::from_f32(*dp.add(b)).to_f32();
                let q0 = vld1q_s8(bp.add(2) as *const i8);
                let q0h = vld1q_s8(bp.add(18) as *const i8);
                let x0 = vld1q_s8(qp);
                let x0h = vld1q_s8(qp.add(16));
                let p = vaddvq_s32(vaddq_s32(
                    vdotq_s32(zero, q0, x0),
                    vdotq_s32(zero, q0h, x0h),
                ));
                acc = (dw * da).mul_add(p as f32, acc);
                bp = bp.add(34);
                qp = qp.add(32);
            }
            acc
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

        fn unhex(s: &str) -> Vec<u8> {
            assert_eq!(s.len() % 2, 0);
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
                .collect()
        }

        fn f32s(bytes: &[u8]) -> Vec<f32> {
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        }

        // Four Q8_0 rows of five blocks and a 160-wide activation, with the
        // outputs of the oracle's library for each kernel (gen_kernel_fixtures.py
        // in the hy4-parity tools). The seed is chosen so every wrong variant of
        // either kernel changes some output: an unfused accumulate in the gemv;
        // a fused pair update, an unfused tail or shifted lanes in the plain dot.
        const Q8_0_ROW: usize = 34 * 5;
        const Q8_0_ROWS: &str = "4f2bbef87171c3e08549cb679a74876f2aa5d0aee210147e1f490c83b60bff999665b12940878bbfd1abdcb53ca7ded65328e4e94d2153f064169b27f5e08611c088b847d21c05911e29d2f9b090789fdcce1ba6386ce3aff0c0202dbcc76318f39818dbd8000a28bc96aa7b76fda307d9e86226a2982f19fd677990b1bdf87a373218653d523d85902b14750ba9091563a6bd968ce83fd28bd4403e8237ce3b49e24b28ef0029b8c64a9a28db7063106d6c06e153091d56ecca4e721d6dae52d4ea4a114ebade6727fb184de0286d21696dac107afb11276634b4a416bce208d313b555039995eb15657f58f1b95b1ea133507c2d59769423e8f8916a3f8bc06d3eecf63478d9205c177dd3bc2f6f85502801073143a47e38534fc740c4aa99b7774b891059746ec5242b1241749e516cf7cb2d6077b87c84d97b985e14b9c9afe914b96a58d3b02610376bd8feccb1f929b3c9c82c791a5e6f14def093880229101dd33d8ce7aed908fd9c4678f7ace47572659449052d7d73ef43cec3340c8c2152caa96b76cdb1e17a7d5b7b596aad0039b0131977e5342e6b2d96da4621c254d96d6ac3e4f7de0d4c1a6b1b1e0445f8f0323e2992afc65a23202c3779dad0fea745bc197b68dbe2a42c4c3d73f93e8f628e361b44a439a7f2cad521c76137593798cd60a4ac05fc5e8c07260d7a0179292d934d422ddec624cebefac12ca245b8f59040d1e0ab5e8e1c6015aa61076bfa4ac9e8bc4e90b23d760ca4bcc6fd2d255c2a92abcd1dae76bf163e78c0bb316a162c0a2ccc21aa8766a431665343a5ea2a6685a100040f6740fead5eddfad909d1982a38a35f0bc6adbb8ece3bbfbc4e248a269d9e52f8ea14b084b51a232d487530b3ef35ed07dc2b918f2ae478853bfa6e1bae27a5b496468cf64f9c516ca09ce380875dca2a521d380a331cc1bef88fb6a72654";
        const Q8_0_ACT: &str = "0e4d7a3f78915a3f30fcff3e1eec36bf9c8165bfa4a08abe54091fbfa0bd613d56641e3feec11abf2c84e73e80b765be901f5b3fe003d23d609a8dbe28a76d3eb0f5573fe0d2d63db0666fbe6443e9beea6776bfdadc1fbf1405efbe06ad173fd00a71bfccde7b3fd85cb4be325e5cbfc6cd533f8ebf6dbff83330bf10f5ed3d8c8ed53ea46b87be9803f1beb01f22bef6d94a3f008fe03e385f543ee03fe6be56f65fbfc4d009bf5006123ee62002bfd885abbed806e93e7a8a683ffae93e3ff840403f804872be9865a03ec03b0bbf303af7be9c9a4fbf64c38e3ed00ab43e00c605bc7e773f3f502570be18ededbe4665483fa01077bf7c11f9be54d6103fbc64893efcf67ebf30ab593e64dea43e0ac9003fc0f97d3e58a73ebe58597e3fbc4775bfe87b5ebe4028de3d64f9ec3e86440bbf20bc8d3d40bdb23ea477f4bef667183fec578ebe68b43dbeb6bd72bf803689bef434123f30b6453f54736bbf40db37bfc8f0cfbea85ce33e981ad33eba3a253f4ce5e73ec8c883be680195bea40eb93e4cf4adbeeef80ebf689fa63ea0f5b33d805660bce07a4f3f66fa0f3f40f7c5bcce4776bf30196dbf92bf1abf4ef8063f4c9fc83e1404b8be48c52bbf483f2cbed2f042bfe0a1cfbe26225dbfc81adc3e6a6e49bfec7562bf4608343ffa57083fac8d59bf9a956b3f86fd23bfdca9723f1cfbe53e02376fbf027f513f2c8781be06b026bf8c310cbfdc3a8d3e607e413fd4d8f3be7048d83efc0185be0852483e8e9307bf36aa093f7259523fe63b003fd0f8d83eeab3143f00dd6bbefac11dbf0091babd6c1c95be54b757bfc0d1f1bc541e9b3eb00e6b3e24199d3e38b8d7bea6ed433fac8eeabebc7d5f3f902349be40756a3dccc0293fc8cc01be";
        const Q8_0_GEMV_OUT: &str = "f4cfedc11d631bc2fa665a3f28680c3f";
        const Q8_0_PLAIN_OUT: &str = "f4cfedc11c631bc202675a3f38680c3f";

        #[test]
        fn q8_0_repacked_gemv_matches_ggml() {
            if !dotprod_available() {
                eprintln!("skipping: host has no DotProd support");
                return;
            }
            let rows = unhex(Q8_0_ROWS);
            let qx = QuantX::from_f32(&f32s(&unhex(Q8_0_ACT)));
            for (r, want) in f32s(&unhex(Q8_0_GEMV_OUT)).into_iter().enumerate() {
                let got = dot_q8_0_q8(&rows[r * Q8_0_ROW..(r + 1) * Q8_0_ROW], &qx).unwrap();
                assert_eq!(got.to_bits(), want.to_bits(), "row {r}");
            }
        }

        #[test]
        fn q8_0_plain_neon_dot_matches_ggml() {
            if !dotprod_available() {
                eprintln!("skipping: host has no DotProd support");
                return;
            }
            let rows = unhex(Q8_0_ROWS);
            let qx = QuantX::from_f32(&f32s(&unhex(Q8_0_ACT)));
            for (r, want) in f32s(&unhex(Q8_0_PLAIN_OUT)).into_iter().enumerate() {
                let got = dot_q8_0_q8_plain(&rows[r * Q8_0_ROW..(r + 1) * Q8_0_ROW], &qx).unwrap();
                assert_eq!(got.to_bits(), want.to_bits(), "row {r}");
            }
        }

        const Q8_0_X2_ROW: usize = 34 * 6;
        /// The nrc=2 MMLA tile fixture: two Q8_0 weight rows and two Q8_0
        /// activation rows (6 blocks each), and the four f32 results the
        /// oracle's `ggml_vec_dot_q8_0_q8_0(nrc=2)` wrote for them. Captured
        /// with the `mmla2` harness in `tools/hy4-parity` (seed 11).
        const Q8_0_X2_W: &str = "5a274bff16193587fba5e66c0b910aa14071791e5ddea502f1297dc65aa3d848bf2a0b2f7050550c7a7aa2b4ce0d52fb7ada6c1637bc164c625d76a046f72ec683957864472dbda55a2b93b30f657db71b88acb3f0d839f7d6671f313ed66384cea8817e96f595325a8dfe88b057921585ce6dd0ce9645acff86855581f6eca0243c7bb16b8fa418bd363c86ea4d06b02d973184dbca6f3927fdc95971b7bed0f9c1e779dd6f00d66eef0b2b7e3e5f8a9b9107e779beab57cd3dc90b942869306047106cfaa60d1faca429f098342e64aa41098991db23a90a7ea4a476be5fdb408f215dd622b6a880ff0494ba1b46298189229d570dc022a9d2fe24a3d997a1b9d067e49b68119d9595680f2d75e667cc3252913b4d772efca443f64d8cd84c1b37164d534129c49349d9bf80a389e3cbfe602a081a2b1988bd4a1ecbdb6c3bdfcaa04b20e9300d072b4304e9c1cd79af981dd201303f87fca7124b4c47cb222565314099ccdd245dd6fe3fb1e2b1a7305fa630313d28309d47b1f27310c98fc10d584fb633254cfefeeb60059b005f55de60973e1d82f3";
        const Q8_0_X2_A: &str = "402dc15952a3421dafe9c706a1ff9da25802c95bd5ab658270914df59f78ed8b377ca72f6d9e49ea8db45a36610aa1c9ccc1945d974336ef1fe7063cf577569466a8b5dcee2e40923f8dbeb754e2443c301b5c87298b1ff3785f8f69aedd0862d76ccbe76c3e362c82a7cf125e968e29bd4e1469f2f2469db666a45d3276c5178a2b8ddfd3ae0aca4d33afd2d130380094f2337674aabffcc1a8b86f34fc0dd40caa8f170ee5f4a058889c2c4614af0418650468d66e704b59f96f0516e514e5118a904b5abe848746f6c437642d97dc4427f8a922827a173607d85c85ea3a48bf8479864d1880b9ae9116a0d5dfa12b1b0f0a62b3dd2caece133580e3e2d1d056e2198c430dde1f413f5a7442da4127822d82b6a2626b3ec670bc5143693ba0838478b257e95a2f90ef2a02a5423192b12c9025ddbfdb38ba2e15e79ccbdf5380c63e8713bff785bd4e749f637825b627ced615e52a70e0209a37e31986aeb9a06701c7bec5bd2d0a6152cbd2df5436f1491f1c3aad6a2899418934b664894669eb79a15b63ba313e12892d95e2c4d77c12d6fb36344b6e";
        /// Slot order: `[w0*a0, w1*a0, w0*a1, w1*a1]`.
        const Q8_0_X2_OUT: &str = "f7c4964410e5334474e55f4466562544";

        #[test]
        fn q8_0_x2_mmla_tile_matches_ggml() {
            let w = unhex(Q8_0_X2_W);
            let a = unhex(Q8_0_X2_A);
            let (w0, w1) = w.split_at(Q8_0_X2_ROW);
            let (a0, a1) = a.split_at(Q8_0_X2_ROW);
            let want = f32s(&unhex(Q8_0_X2_OUT));
            let got = dot_q8_0_q8_x2(
                w0,
                w1,
                &quantx_from_q8_0_blocks(a0),
                &quantx_from_q8_0_blocks(a1),
            );
            for (i, (g, r)) in got.into_iter().zip(want).enumerate() {
                assert_eq!(g.to_bits(), r.to_bits(), "slot {i}");
            }
        }

        /// Rebuild the activation state the C harness read from raw Q8_0
        /// blocks: f16 scales widened to f32, codes as i8.
        fn quantx_from_q8_0_blocks(bytes: &[u8]) -> QuantX {
            let nb = bytes.len() / 34;
            let mut qx = QuantX::new();
            qx.d = (0..nb)
                .map(|b| f16::from_le_bytes([bytes[b * 34], bytes[b * 34 + 1]]).to_f32())
                .collect();
            qx.qs_q8 = bytes
                .chunks_exact(34)
                .flat_map(|b| b[2..].iter().map(|&c| c as i8))
                .collect();
            qx
        }

        /// tinyBLAS_Q0_ARM fixture: 5 Q8_0 weight rows and 4 Q8_0 activation
        /// rows (6 blocks each), captured by running the oracle's exported
        /// `llamafile_sgemm` via the `tinyblas_q8` harness in `tools/hy4-parity`
        /// (seed 13). `out[j*5 + i] = row_i(W) . row_j(A)`.
        const TB_W: &str = "0c36515a914e70c2ab934b71191c49805568a17b58c9fa4f659527efd7502fe860041027684f07fed0bfc746e279e109e43bdb7d238772182f76c79d2fb8830c0c38660cf92f908d9b3c64d19592a074a7281cf4f93a4ef9289f6f1a2e3ec23d760ccf6c4671433645de49c46f070526d0a8370e35eff1802eea94e58c75b68d3b6cc567b6182dafad34ffa952d1d029b7ec3af506cd648991db375212533194200d3adad4e5d27b984eea2e80015a69ecdf5d47723a783ca0f4ea2ef55595cb4c4243fa880885f6d8dfb83f9f2c6cae00480de5f4134f7a3c259e0589c8e9341d74f93400443dd1dbcf1adb66faae360ff65cac6f0767c2682280d6737219ef0c148515b0e9f679718aed3d57c3e78f6528a63fe467ab45d8c8cbfe639e13eb1ec1c98877caa36c030710c58c9d6f644a975d25b49c673f3d6e2098a122d526d30659800f30caed436d127ecc22e89d2fd010202f366ceb9cdcf31a035a55b1dc17fc1d79f963db21714a50bda7f8803bc1d3ebdfa9a62b542da73c8c50cc4fd9d2a0077a3c541c1313fa4f76718f64d4c4569e1ec9294c172bb53d0917e17d8b9ef853278b70231a0906beb4c266e22afb58a8e3f05d961affc12fc9e280fdb011f70430aecfb8a3c3b07eccff923421b3cf04ebef7eb3bab700bdc633283dae5d8ad52a043b399b0f3a5b65856c31afa1030352e499f3d043e197158cce3788fb66e8eda66400dc290f6498e304a0594155cd3a36114cdc7566abe5c3f2e2233509ef81ee6c55c79ecb9b0097110292b523dba5fd280632e343a37850d25c6e0f6f2af47e1f9ea460db1f42c24216ad0c9882f6f64f450b2219a12cb58b3117865230992f20e2d4eba9fa1999996cafebb429f69a8060ed31b7c00766e55f88f5dcc78352c32482720575f1949c7030c8f04f635c7cada1d793739d47db3375bb483ac98afbc39c29d58eacf7d6883d7bc8fcd845ab07da9f36f3bf817bcc882160ad736986213986442dab647ac1ed9e94c692fbd0e452be3ef69cfb7032317efe21d693b8a6decc8b6fde256625e3e7f2be03234f413244e6b7c1b1d6b035b805b67805f3d0951d9a77cb496c269570cfe2d2adadbe338e67c858f7329a137662ecbc09c4d08166925a40fbd880e13139d5a1a363f6c339a228c79959688dfa2d672cead367265637892f627d2dbf14bc244021d923a05cdce4698f173bfedd39d3da2b4c8a2a875b78495e3f4c6afb9de377280c88694a1cc09c3fb68fdfbefbed1ae05bb446468592a01bd60f9d05d0ae8a253b339410c414600bf4ee0013aa03c1c8c057f0d7c099041fc25a1d9c9c8772d173c509289ec625ecacb8b20763e8a8e49c9c8c40dd1ea00df7cf9b7e283a71542f0ed71d96327ec735c1264326d03c870af5445bfdeb360fa865cba697ae34845ada29a01112";
        const TB_A: &str = "852b6096b639924045673bdad20a0122625fc2702fd523b70fc6fdc2f7458f1ea69e3e317628cbfd7e3bc292062f878efb5a32082e56c1a588b38e54b6964ad12b473d5aa7272690db20d6b727cb508dbbda694f7b12398768939263e421b3ac241ddd4be952a631efa4ab588b2b4852d4f8265d144c9ad43fa77a1ea6b4a3d79ab93ee319d9ed32ea306cabb826b34042f3ae88444adf388390ffc69941eb21f9a464d7b18b2863d7479829b7ea983d700799998b47c136a685925a96f99d14042d006269ffe6c01be7715e5931d30bba0cfbfcbd6de072a8d7a3816da9d1c0efe93e2c5229bcf9e56bd19bbde9fa343b2d700a69308a81ad35f603175890ad4de5fe78b6cf8a2e656a280904024104ae297602153660fe6fd20ee49b97f380406d0ce049383d2ae4c5b7cd622513fef5266930cff8ea219bf3468f350620714f3d00c41501b39ad72c2fe0c415f677411bc14cc32434d029146db09a0b6ed75cf7ae95ec36aac107d463a905bf7ea5ef7cbe4e603f53263ec0276a0563cdad2117252b3fe98dd4d0c1813573d2e6375f866f08fc6157a0be24013984b0fb0f7e81b9fefde96e845dcaaef314030ed12d27653e569b256804dbdd30046a862fbdec7a40a7d3ed87972b69e30c58a287cc37c5f2a18940e6e34e35616e3152350961ec6f0703ee88cf26968cd8907300d41b2b98fb24f43c866b22f26376d128db1133bccadce9c00c7c1772b0110a93aeb707aa8ccafbf178e38cf2874c9fec3b2f6afaf0c1c516ceab759bf91396314d9ae8ff7d9e4bd65827bf2905eb6e533f5acf28236f0cbd5369b0186970c3d5715649d63c313b3d02529d20b1ef7880b438c112e826353153e14127f2f3164b2639876184612e808e1cef7a8d85f541e9c6c80ecf94b1311f59ce3ef3347862a31090b7fb06d7509dcf77e93050838eb38d8ed77c58249d00303a2b6d8dd95742483086e5f6d5ea1d3dd1860bd7ee8cdf023492024c8dd359809f2a0c08d7b41ba32b4575104c88c42fdc94234a205240c62582f509c60e64d2e8e32225b971239877f3f1c0691d0eb9608ee701adbf80269fca6264d712cbfe1af96911e22fe005b0b0d94410e171bc4a1b33221fdc7333cab2348af7b68e40939e27256910";
        const TB_OUT: &str = "1850ecc3fcd1b045e2e9354545140ac4674eb1c4809301453f7f91456ef521c4f299fd430aef6dc46e1ce142b3e5cfc46ffbc64477286643d5fe6043da3142c402cac9c4ec26df42c89f0343c063ba41";

        #[test]
        fn q8_0_tinyblas_matches_llamafile() {
            let w = unhex(TB_W);
            let a = unhex(TB_A);
            let want = f32s(&unhex(TB_OUT));
            let qxs: Vec<QuantX> = a
                .chunks_exact(34 * 6)
                .map(quantx_from_q8_0_blocks)
                .collect();
            for (k, r) in want.iter().enumerate() {
                let (j, i) = (k / 5, k % 5);
                let got = dot_q8_0_q8_tinyblas(&w[i * 34 * 6..(i + 1) * 34 * 6], &qxs[j]);
                assert_eq!(got.to_bits(), r.to_bits(), "out[{j}*5+{i}]");
            }
        }

        /// `ggml_vec_dot_f32` on NEON, 37 wide so the scalar tail runs. The
        /// fixture is two f32 vectors; the expected value came from a one-row
        /// `ggml_mul_mat` on the oracle's library.
        #[test]
        fn f32_dot_matches_ggml_vec_dot_f32() {
            let bytes = unhex(
                "a8c1ba3e18217f3fe0ddc33e04e5873fe8ee40bf100f1dbf3cc9673f4cd3743f20ae7fbf2814693ff05e24bf00aa7ebe8085643eb03901bf3e2fdd3f24dd97bff88799bfe4060bbf9836fabe266294bf6652e7bf208fe03da8b2f3bef85f2dbf7a17d53fd002763f00bbce3db04af53ec407fabfb8e44bbfb2f9bb3f38d5d33ed8d06ebff4dd20bf3662c43f50c91abf587f62bf4484fabf4edfcd3f20c68dbf280e963f5291a9bfbccafbbff062363f7478ad3f50ae82be3092f53ffcb3b33f5444a6bf60484b3e603aecbd72d3803fbc9a3abf38cfc13ef832cc3ef28a89bf1094c43e7c6113bf0811c8bece79a9bfd45fcb3fbca808bf0e87d13ff0d533bf9415fdbf1026ec3ef04cc73e0450a5bf68e8a63e86cba13f12c081bffeebc1bf808ccf3d1674d13f",
            );
            let (x, y) = bytes.split_at(37 * 4);
            assert_eq!(dot_f32(x, &f32s(y)).to_bits(), 0x4010_f5fe);
        }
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
}

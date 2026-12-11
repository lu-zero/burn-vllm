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
pub fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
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
    /// Codes for the Q8_0 dots, rounded to nearest-even: ggml's own Q8_0
    /// activation quantizer rounds that way (`vcvtnq`, `_mm256_cvtps_epi32`).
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

/// ggml's `nearest_int`: round to nearest, ties to even via the magic-number trick.
/// The oracle's -O3 build fuses the caller's `iscale * x` into the constant add,
/// so the product is taken as one FMA here too.
#[inline]
fn nearest_int_fused(scale: f32, v: f32) -> i32 {
    let val = scale.mul_add(v, 12582912.0);
    ((val.to_bits() & 0x007f_ffff) as i32) - 0x0040_0000
}

/// Per-256 Q8_K activation: `d`, signed codes, and the per-16 sums.
pub(crate) struct Q8K {
    pub(crate) d: Vec<f32>,
    pub(crate) qs: Vec<i8>,
    pub(crate) bsums: Vec<i16>,
}

pub(crate) fn quantize_q8_k(x: &[f32]) -> Q8K {
    let nb = x.len() / 256;
    let mut out = Q8K {
        d: vec![0.0; nb],
        qs: vec![0; nb * 256],
        bsums: vec![0; nb * 16],
    };
    for i in 0..nb {
        let xb = &x[i * 256..(i + 1) * 256];
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &v in xb {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            continue;
        }
        let iscale = -127.0f32 / max;
        let q = &mut out.qs[i * 256..(i + 1) * 256];
        for (o, &v) in q.iter_mut().zip(xb) {
            *o = nearest_int_fused(iscale, v).min(127) as i8;
        }
        for j in 0..16 {
            let mut sum = 0i32;
            for ii in 0..16 {
                sum += q[j * 16 + ii] as i32;
            }
            out.bsums[i * 16 + j] = sum as i16;
        }
        out.d[i] = 1.0 / iscale;
    }
    out
}

/// Per-32 Q8_0 activation (ggml `quantize_row_q8_0_ref`), with `d` kept as the f16
/// value the block actually stores.
pub(crate) struct Q8_0A {
    pub(crate) d: Vec<f32>,
    pub(crate) qs: Vec<i8>,
}

pub(crate) fn quantize_q8_0(x: &[f32]) -> Q8_0A {
    let nb = x.len() / 32;
    let mut out = Q8_0A {
        d: vec![0.0; nb],
        qs: vec![0; nb * 32],
    };
    for i in 0..nb {
        let xb = &x[i * 32..(i + 1) * 32];
        let amax = xb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.d[i] = f16::from_f32(d).to_f32();
        for (o, &v) in out.qs[i * 32..(i + 1) * 32].iter_mut().zip(xb) {
            *o = (v * id).round() as i8;
        }
    }
    out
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

/// NEON f32 dot: `None` on non-aarch64 hosts (callers keep the scalar path).
#[cfg(target_arch = "aarch64")]
pub(crate) fn neon_dot_f32(x: &[f32], y: &[f32]) -> Option<f32> {
    Some(unsafe { neon::dot_f32(x, y) })
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn neon_dot_f32(_x: &[f32], _y: &[f32]) -> Option<f32> {
    None
}

/// NEON `y += x * v`: `None` on non-aarch64 hosts.
#[cfg(target_arch = "aarch64")]
pub(crate) fn neon_mad_f32(y: &mut [f32], x: &[f32], v: f32) -> Option<()> {
    unsafe { neon::mad_f32(y, x, v) };
    Some(())
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn neon_mad_f32(_y: &mut [f32], _x: &[f32], _v: f32) -> Option<()> {
    None
}

/// Repacked 8x8/4x8 GEMV kernels: `None` without DotProd (or off aarch64).
#[cfg(target_arch = "aarch64")]
pub(crate) fn neon_gemv_q4k_8(rep: &[u8], nblocks: usize, q8: &Q8K) -> Option<Vec<f32>> {
    neon::dotprod_available().then(|| unsafe { neon::gemv_q4k_8(rep, nblocks, q8) })
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn neon_gemv_q5k_8(rep: &[u8], nblocks: usize, q8: &Q8K) -> Option<Vec<f32>> {
    neon::dotprod_available().then(|| unsafe { neon::gemv_q5k_8(rep, nblocks, q8) })
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn neon_gemv_q6k_8(rep: &[u8], nblocks: usize, q8: &Q8K) -> Option<Vec<f32>> {
    neon::dotprod_available().then(|| unsafe { neon::gemv_q6k_8(rep, nblocks, q8) })
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn neon_gemv_q8_0_4(rep: &[u8], nblocks: usize, a: &Q8_0A) -> Option<Vec<f32>> {
    neon::dotprod_available().then(|| unsafe { neon::gemv_q8_0_4(rep, nblocks, a) })
}

/// NEON integer sums for the 4-row GEMM's per-row f32 tail: `None` without DotProd.
#[cfg(target_arch = "aarch64")]
pub(crate) fn neon_gemm_row(ty: GgmlType, w: &[u8], q8: &Q8K) -> Option<f32> {
    if !neon::dotprod_available() {
        return None;
    }
    Some(unsafe {
        match ty {
            GgmlType::Q4K => neon::gemm_row_q4k(w, q8),
            GgmlType::Q5K => neon::gemm_row_q5k(w, q8),
            GgmlType::Q6K => neon::gemm_row_q6k(w, q8),
            _ => return None,
        }
    })
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn neon_gemm_row_q8_0(w: &[u8], a: &Q8_0A) -> Option<f32> {
    neon::dotprod_available().then(|| unsafe { neon::gemm_row_q8_0(w, a) })
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn neon_gemm_row(_ty: GgmlType, _w: &[u8], _q8: &Q8K) -> Option<f32> {
    None
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn neon_gemm_row_q8_0(_w: &[u8], _a: &Q8_0A) -> Option<f32> {
    None
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn neon_gemv_q4k_8(_rep: &[u8], _nblocks: usize, _q8: &Q8K) -> Option<Vec<f32>> {
    None
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn neon_gemv_q5k_8(_rep: &[u8], _nblocks: usize, _q8: &Q8K) -> Option<Vec<f32>> {
    None
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn neon_gemv_q6k_8(_rep: &[u8], _nblocks: usize, _q8: &Q8K) -> Option<Vec<f32>> {
    None
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn neon_gemv_q8_0_4(_rep: &[u8], _nblocks: usize, _a: &Q8_0A) -> Option<Vec<f32>> {
    None
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn neon_dot_q8(ty: GgmlType, src: &[u8], qx: &QuantX, x: &[f32]) -> Option<f32> {
    match ty {
        GgmlType::Q6K => neon::dot_q6k_q8(src, qx),
        GgmlType::Q4K => neon::dot_q4k_q8(src, qx),
        GgmlType::Q3K => neon::dot_q3k_q8(src, qx),
        GgmlType::Q8_0 => neon::dot_q8_0_q8(src, qx),
        GgmlType::Q5K => neon::dot_q5k_q8(src, qx),
        GgmlType::Q5_1 => neon::dot_q5_1_q8(src, qx),
        GgmlType::Iq4Xs => neon::dot_iq4xs_q8(src, qx),
        GgmlType::Iq4Nl => neon::dot_iq4nl_q8(src, qx),
        GgmlType::Iq1S => neon::dot_iq1s_q8(src, qx),
        GgmlType::Iq1M => neon::dot_iq1m_q8(src, qx),
        GgmlType::Iq3S => neon::dot_iq3s_q8(src, qx),
        GgmlType::Iq2S => neon::dot_iq2s_q8(src, qx),
        GgmlType::Iq2Xxs => neon::dot_iq2xxs_q8(src, qx),
        GgmlType::Iq2Xs => neon::dot_iq2xs_q8(src, qx),
        GgmlType::Iq3Xxs => neon::dot_iq3xxs_q8(src, qx),
        GgmlType::Nvfp4 => neon::dot_nvfp4_q8(src, qx),
        GgmlType::Bf16 => neon::dot_bf16_f32(src, x),
        GgmlType::F16 => unsafe { neon::dot_f16_f32(src, x) },
        GgmlType::F32 => neon::dot_f32_neon(src, x),
        _ => None,
    }
}

pub(crate) fn dot_scalar(ty: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    let (be, _bb) = ty.block();
    debug_assert_eq!(x.len() % be, 0);
    let mut sum = 0.0f32;
    match ty {
        GgmlType::Iq1S | GgmlType::Iq1M => {
            let mut w = vec![0.0f32; be];
            for (xc, b) in x.chunks_exact(be).zip(src.chunks_exact(_bb)) {
                crate::quant::dequant(ty, b, &mut w).expect("validated row");
                sum += w.iter().zip(xc).map(|(a, b)| a * b).sum::<f32>();
            }
        }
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
        GgmlType::Bf16 | GgmlType::Iq3S | GgmlType::Iq3Xxs | GgmlType::Iq2S | GgmlType::Iq4Xs => {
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
            let qcodes: &[i8] = if qx.qs_q8.len() == qx.qs.len() {
                &qx.qs_q8
            } else {
                &qx.qs
            };
            let mut qp = qcodes.as_ptr();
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
                // The oracle's compiler contracts `sumf += sumi * (dx * dy)`.
                sumf = (sumi as f32).mul_add(dw * da, sumf);
                bp = bp.add(34);
                qp = qp.add(32);
                ib += 1;
            }
            sumf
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


    pub fn dot_iq1s_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        // SAFETY: the runtime check above confirmed DotProd support.
        Some(unsafe { dot_iq1s_q8_dotprod(src, qx) })
    }

    /// IQ1_M superblocks (56 bytes): IQ1_S grids with two 3-bit scales per 32 values.
    pub fn dot_iq1m_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        // SAFETY: the runtime check above confirmed DotProd support.
        Some(unsafe { dot_iq1m_q8_dotprod(src, qx) })
    }

    unsafe fn dot_iq1s_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        use lm_loader::iq_grids::IQ1S_GRID;
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 50);
            let zero = vdup_n_s32(0);
            let mut sum = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 50);
                let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
                for ib in 0..8usize {
                    let h = u16::from_le_bytes([*b.add(34 + 2 * ib), *b.add(35 + 2 * ib)]);
                    let scale =
                        d * (2 * ((h >> 12) & 7) as u32 + 1) as f32 * 0.125 * *dp.add(sb * 8 + ib);
                    let delta = if h & 0x8000 != 0 { -1i8 } else { 1i8 };
                    for l in 0..4usize {
                        let idx =
                            *b.add(2 + 4 * ib + l) as usize | (((h >> (3 * l)) & 7) as usize) << 8;
                        let grid = IQ1S_GRID[idx].to_le_bytes();
                        let mut w = [0i8; 8];
                        for j in 0..8 {
                            w[j] = (grid[j] as i8).wrapping_mul(8).wrapping_add(delta);
                        }
                        sum += scale * dot_grid8(&w, qp.add(8 * l), zero);
                    }
                    qp = qp.add(32);
                }
            }
            sum
        }
    }

    /// IQ1_M superblocks: IQ1_S grids with two 3-bit scales per 32 values and per-group
    /// sign offsets.
    unsafe fn dot_iq1m_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        use lm_loader::iq_grids::IQ1S_GRID;
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 56);
            let zero = vdup_n_s32(0);
            let mut sum = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 56);
                let sc = [
                    u16::from_le_bytes([*b.add(48), *b.add(49)]),
                    u16::from_le_bytes([*b.add(50), *b.add(51)]),
                    u16::from_le_bytes([*b.add(52), *b.add(53)]),
                    u16::from_le_bytes([*b.add(54), *b.add(55)]),
                ];
                let d_bits = (sc[0] >> 12)
                    | ((sc[1] >> 8) & 0x00f0)
                    | ((sc[2] >> 4) & 0x0f00)
                    | (sc[3] & 0xf000);
                let d = f16::from_bits(d_bits).to_f32();
                for ib in 0..8usize {
                    let dx = *dp.add(sb * 8 + ib);
                    let dl1 = d
                        * (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) as u32 + 1) as f32
                        * 0.125
                        * dx;
                    let dl2 = d
                        * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) as u32 + 1) as f32
                        * 0.125
                        * dx;
                    let h0 = *b.add(32 + 2 * ib) as u32;
                    let h1 = *b.add(33 + 2 * ib) as u32;
                    let idx = [
                        *b.add(4 * ib) as usize | ((h0 << 8) & 0x700) as usize,
                        *b.add(4 * ib + 1) as usize | ((h0 << 4) & 0x700) as usize,
                        *b.add(4 * ib + 2) as usize | ((h1 << 8) & 0x700) as usize,
                        *b.add(4 * ib + 3) as usize | ((h1 << 4) & 0x700) as usize,
                    ];
                    let delta = [
                        if h0 & 0x08 != 0 { -1i8 } else { 1i8 },
                        if h0 & 0x80 != 0 { -1i8 } else { 1i8 },
                        if h1 & 0x08 != 0 { -1i8 } else { 1i8 },
                        if h1 & 0x80 != 0 { -1i8 } else { 1i8 },
                    ];
                    for l in 0..4usize {
                        let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                        let mut w = [0i8; 8];
                        for j in 0..8 {
                            w[j] = (grid[j] as i8).wrapping_mul(8).wrapping_add(delta[l]);
                        }
                        let dl = if l < 2 { dl1 } else { dl2 };
                        sum += dl * dot_grid8(&w, qp.add(8 * l), zero);
                    }
                    qp = qp.add(32);
                }
            }
            sum
        }
    }

    pub fn quantize_into(x: &[f32], qs: &mut [i8], d: &mut [f32], bsum: &mut [f32]) {
        // SAFETY: NEON is baseline on aarch64 and every access stays inside the slices.
        unsafe {
            let nb = x.len() / 32;
            debug_assert!(qs.len() >= nb * 32 && d.len() >= nb && bsum.len() >= nb);
            let xp = x.as_ptr();
            let qp = qs.as_mut_ptr();
            let dp = d.as_mut_ptr();
            let bp = bsum.as_mut_ptr();
            let lo = vdupq_n_s32(-127);
            let hi = vdupq_n_s32(127);
            for bi in 0..nb {
                let p = xp.add(bi * 32);
                let mut vs = [vdupq_n_f32(0.0); 8];
                for (k, v) in vs.iter_mut().enumerate() {
                    *v = vld1q_f32(p.add(k * 4));
                }
                // A max tree is exact, so `amax` matches the scalar loop bit-for-bit.
                let mx = vmaxq_f32(
                    vmaxq_f32(
                        vmaxq_f32(vabsq_f32(vs[0]), vabsq_f32(vs[1])),
                        vmaxq_f32(vabsq_f32(vs[2]), vabsq_f32(vs[3])),
                    ),
                    vmaxq_f32(
                        vmaxq_f32(vabsq_f32(vs[4]), vabsq_f32(vs[5])),
                        vmaxq_f32(vabsq_f32(vs[6]), vabsq_f32(vs[7])),
                    ),
                );
                let acc = vaddq_f32(
                    vaddq_f32(vaddq_f32(vs[0], vs[1]), vaddq_f32(vs[2], vs[3])),
                    vaddq_f32(vaddq_f32(vs[4], vs[5]), vaddq_f32(vs[6], vs[7])),
                );
                *bp.add(bi) = vaddvq_f32(acc);
                let amax = vmaxvq_f32(mx);
                let scale = amax / 127.0;
                *dp.add(bi) = scale;
                let vinv = vdupq_n_f32(if scale > 0.0 { 1.0 / scale } else { 0.0 });
                let mut codes: [int8x8_t; 4] = [vdup_n_s8(0); 4];
                for (k, code) in codes.iter_mut().enumerate() {
                    // FCVTAS rounds to nearest with ties away from zero, i.e. exactly
                    // `f32::round`, in one baseline instruction.
                    let r0 = vcvtaq_s32_f32(vmulq_f32(vs[2 * k], vinv));
                    let r1 = vcvtaq_s32_f32(vmulq_f32(vs[2 * k + 1], vinv));
                    let c0 = vqmovn_s32(vminq_s32(vmaxq_s32(r0, lo), hi));
                    let c1 = vqmovn_s32(vminq_s32(vmaxq_s32(r1, lo), hi));
                    *code = vqmovn_s16(vcombine_s16(c0, c1));
                }
                vst1_s8(qp.add(bi * 32), codes[0]);
                vst1_s8(qp.add(bi * 32 + 8), codes[1]);
                vst1_s8(qp.add(bi * 32 + 16), codes[2]);
                vst1_s8(qp.add(bi * 32 + 24), codes[3]);
            }
        }
    }


    pub fn dot_mxfp4_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        Some(unsafe { dot_mxfp4_q8_dotprod(src, qx) })
    }

    /// Q5_K superblocks (176-byte blocks).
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
    unsafe fn dot_grid8(w: &[i8; 8], qp: *const i8, zero: int32x2_t) -> f32 {
        unsafe { vaddv_s32(vdot_s32(zero, vld1_s8(w.as_ptr()), vld1_s8(qp))) as f32 }
    }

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
    unsafe fn dot_grid32(w: &[i8; 32], qp: *const i8, zero: int32x4_t) -> f32 {
        unsafe {
            let x0 = vld1q_s8(qp);
            let x1 = vld1q_s8(qp.add(16));
            let d0 = vaddvq_s32(vdotq_s32(zero, vld1q_s8(w.as_ptr()), x0));
            let d1 = vaddvq_s32(vdotq_s32(zero, vld1q_s8(w.as_ptr().add(16)), x1));
            (d0 + d1) as f32
        }
    }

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

    /// Strict-order BF16 dot: each output accumulates lanes 0..3 as scalar order would.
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

    pub(super) unsafe fn dot_iq4xs_q8_multi(
        src: &[u8],
        qxs: &[QuantX],
        out: &mut [f32],
        stride: usize,
    ) {
        unsafe {
            let n = qxs.len();
            let nsb = qxs[0].d.len() / 8;
            debug_assert!(src.len() >= nsb * 136);
            for ti in 0..n {
                out[ti * stride] = 0.0;
            }
            let values = vld1q_s8(IQ4NL_VALUES.as_ptr());
            let lo4 = vdupq_n_u8(0x0F);
            let zero = vdupq_n_s32(0);
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 136);
                let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
                let scales_h = u16::from_le_bytes([*b.add(2), *b.add(3)]);
                let scales_l = std::slice::from_raw_parts(b.add(4), 4);
                let qs = b.add(8);
                for ib in 0..8usize {
                    let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32
                        | (((scales_h >> (2 * ib)) & 3) as i32) << 4;
                    let q4 = vld1q_u8(qs.add(ib * 16));
                    let q0 = vqtbl1q_s8(values, vandq_u8(q4, lo4));
                    let q1 = vqtbl1q_s8(values, vshrq_n_u8(q4, 4));
                    let mult = d * (ls - 32) as f32;
                    for (ti, qx) in qxs.iter().enumerate() {
                        let off = sb * 256 + ib * 32;
                        let x0 = vld1q_s8(qx.qs.as_ptr().add(off));
                        let x1 = vld1q_s8(qx.qs.as_ptr().add(off + 16));
                        let dot =
                            vaddvq_s32(vaddq_s32(vdotq_s32(zero, q0, x0), vdotq_s32(zero, q1, x1)));
                        out[ti * stride] += dot as f32 * (mult * *qx.d.as_ptr().add(sb * 8 + ib));
                    }
                }
            }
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

    /// Q8_0 blocks against our per-32 Q8 activations. `None` means DotProd is absent
    /// and the caller should fall back to `dot_scalar`.
    pub fn dot_q8_0_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        // SAFETY: the runtime check above confirmed DotProd support.
        Some(unsafe { dot_q8_0_q8_dotprod(src, qx) })
    }

    /// Q5_K superblocks against our per-32 Q8 activations, mirroring `avx2::dot_q5k_q8`:
    /// one signed dot per 32-value sub-block, a per-sub-block scale, and a separate
    /// `dmin * min * bsum` correction.
    pub fn dot_q5k_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        // SAFETY: the runtime check above confirmed DotProd support.
        Some(unsafe { dot_q5k_q8_dotprod(src, qx) })
    }

    /// IQ4_XS superblocks against our per-32 Q8 activations. The 4-bit codes index the
    /// non-linear `kvalues_iq4nl` table before the signed dot.
    pub fn dot_iq4xs_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        // SAFETY: the runtime check above confirmed DotProd support.
        Some(unsafe { dot_iq4xs_q8_dotprod(src, qx) })
    }

    /// IQ4_NL blocks (32 values, one f16 scale) against our per-32 Q8 activations.
    /// Like IQ4_XS but with a single scale per block and no min correction.
    pub fn dot_iq4nl_q8(src: &[u8], qx: &QuantX) -> Option<f32> {
        if !dotprod_available() {
            return None;
        }
        // SAFETY: the runtime check above confirmed DotProd support.
        Some(unsafe { dot_iq4nl_q8_dotprod(src, qx) })
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_q8_0_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nb = qx.d.len();
            debug_assert!(src.len() >= nb * 34);
            let zero = vdupq_n_s32(0);
            let mut sum = 0.0f32;
            let mut bp = src.as_ptr();
            let qcodes: &[i8] = if qx.qs_q8.len() == qx.qs.len() {
                &qx.qs_q8
            } else {
                &qx.qs
            };
            let mut qp = qcodes.as_ptr();
            let dp = qx.d.as_ptr();
            for b in 0..nb {
                let d = f16::from_le_bytes([*bp, *bp.add(1)]).to_f32();
                let q0 = vld1q_s8(bp.add(2) as *const i8);
                let q1 = vld1q_s8(bp.add(18) as *const i8);
                let x0 = vld1q_s8(qp);
                let x1 = vld1q_s8(qp.add(16));
                let dot = vaddvq_s32(vaddq_s32(vdotq_s32(zero, q0, x0), vdotq_s32(zero, q1, x1)));
                sum += dot as f32 * (d * *dp.add(b));
                bp = bp.add(34);
                qp = qp.add(32);
            }
            sum
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_q5k_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 176);
            let lo4 = vdupq_n_u8(0x0F);
            let bit4 = vdupq_n_u8(0x10);
            let one = vdupq_n_u8(1);
            let zero = vdupq_n_s32(0);
            let mut sum = 0.0f32;
            let mut min_acc = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            let bp_sum = qx.bsum.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 176);
                let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
                let dmin = f16::from_le_bytes([*b.add(2), *b.add(3)]).to_f32();
                let scales = std::slice::from_raw_parts(b.add(4), 12);
                let qh0 = vld1q_u8(b.add(16));
                let qh1 = vld1q_u8(b.add(32));
                let qs = b.add(48);
                let mut hm = one;
                for pair in 0..4usize {
                    let ql0 = vld1q_u8(qs.add(pair * 32));
                    let ql1 = vld1q_u8(qs.add(pair * 32 + 16));
                    for odd in 0..2usize {
                        let s = pair * 2 + odd;
                        let bi = sb * 8 + s;
                        let (sc, m) = scale_min_k4(s, scales);
                        let h0 = vandq_u8(vceqq_u8(vandq_u8(qh0, hm), hm), bit4);
                        let h1 = vandq_u8(vceqq_u8(vandq_u8(qh1, hm), hm), bit4);
                        let (n0, n1) = if odd == 0 {
                            (
                                vorrq_u8(vandq_u8(ql0, lo4), h0),
                                vorrq_u8(vandq_u8(ql1, lo4), h1),
                            )
                        } else {
                            (
                                vorrq_u8(vshrq_n_u8(ql0, 4), h0),
                                vorrq_u8(vshrq_n_u8(ql1, 4), h1),
                            )
                        };
                        let x0 = vld1q_s8(qp);
                        let x1 = vld1q_s8(qp.add(16));
                        let dot = vaddvq_s32(vaddq_s32(
                            vdotq_s32(zero, vreinterpretq_s8_u8(n0), x0),
                            vdotq_s32(zero, vreinterpretq_s8_u8(n1), x1),
                        ));
                        sum += dot as f32 * (d * sc as f32 * *dp.add(bi));
                        min_acc += dmin * m as f32 * *bp_sum.add(bi);
                        qp = qp.add(32);
                        hm = vaddq_u8(hm, hm);
                    }
                }
            }
            sum - min_acc
        }
    }

    /// `kvalues_iq4nl` from ggml (also `KVALUES_IQ4NL` in the model-loader crate).
    const IQ4NL_VALUES: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_iq4xs_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nsb = qx.d.len() / 8;
            debug_assert!(src.len() >= nsb * 136);
            let values = vld1q_s8(IQ4NL_VALUES.as_ptr());
            let lo4 = vdupq_n_u8(0x0F);
            let zero = vdupq_n_s32(0);
            let mut sum = 0.0f32;
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for sb in 0..nsb {
                let b = src.as_ptr().add(sb * 136);
                let d = f16::from_le_bytes([*b, *b.add(1)]).to_f32();
                let scales_h = u16::from_le_bytes([*b.add(2), *b.add(3)]);
                let scales_l = std::slice::from_raw_parts(b.add(4), 4);
                let qs = b.add(8);
                for ib in 0..8usize {
                    let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32
                        | (((scales_h >> (2 * ib)) & 3) as i32) << 4;
                    let q4 = vld1q_u8(qs.add(ib * 16));
                    let q0 = vqtbl1q_s8(values, vandq_u8(q4, lo4));
                    let q1 = vqtbl1q_s8(values, vshrq_n_u8(q4, 4));
                    let x0 = vld1q_s8(qp);
                    let x1 = vld1q_s8(qp.add(16));
                    let dot =
                        vaddvq_s32(vaddq_s32(vdotq_s32(zero, q0, x0), vdotq_s32(zero, q1, x1)));
                    sum += dot as f32 * (d * (ls - 32) as f32 * *dp.add(sb * 8 + ib));
                    qp = qp.add(32);
                }
            }
            sum
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dot_iq4nl_q8_dotprod(src: &[u8], qx: &QuantX) -> f32 {
        unsafe {
            let nb = qx.d.len();
            debug_assert!(src.len() >= nb * 18);
            let values = vld1q_s8(IQ4NL_VALUES.as_ptr());
            let lo4 = vdupq_n_u8(0x0F);
            let zero = vdupq_n_s32(0);
            let mut sum = 0.0f32;
            let mut bp = src.as_ptr();
            let mut qp = qx.qs.as_ptr();
            let dp = qx.d.as_ptr();
            for b in 0..nb {
                let d = f16::from_le_bytes([*bp, *bp.add(1)]).to_f32();
                let q4 = vld1q_u8(bp.add(2));
                let q0 = vqtbl1q_s8(values, vandq_u8(q4, lo4));
                let q1 = vqtbl1q_s8(values, vshrq_n_u8(q4, 4));
                let x0 = vld1q_s8(qp);
                let x1 = vld1q_s8(qp.add(16));
                let dot = vaddvq_s32(vaddq_s32(vdotq_s32(zero, q0, x0), vdotq_s32(zero, q1, x1)));
                sum += dot as f32 * (d * *dp.add(b));
                bp = bp.add(18);
                qp = qp.add(32);
            }
            sum
        }
    }

    /// BF16 weights against an f32 activation: widen in-register (`bits << 16`) and FMA.
    pub fn dot_bf16_f32(src: &[u8], x: &[f32]) -> Option<f32> {
        Some(unsafe { dot_bf16_f32_neon(src, x) })
    }

    unsafe fn dot_bf16_f32_neon(src: &[u8], x: &[f32]) -> f32 {
        unsafe {
            let n = x.len().min(src.len() / 2);
            let mut i = 0usize;
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let sp = src.as_ptr();
            let xp = x.as_ptr();
            while i + 8 <= n {
                // GGUF tensor rows are 32-byte aligned, so the u16 load is aligned.
                let h = vld1q_u16(sp.add(2 * i) as *const u16);
                let w0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h)), 16));
                let w1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h)), 16));
                acc0 = vfmaq_f32(acc0, w0, vld1q_f32(xp.add(i)));
                acc1 = vfmaq_f32(acc1, w1, vld1q_f32(xp.add(i + 4)));
                i += 8;
            }
            let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
            while i < n {
                let bits = u16::from_le_bytes([*sp.add(2 * i), *sp.add(2 * i + 1)]);
                sum += f32::from_bits((bits as u32) << 16) * *xp.add(i);
                i += 1;
            }
            sum
        }
    }

    /// F16 weights against an f32 activation. The half is widened with the portable
    /// `half` crate (no FP16 arithmetic extension needed), then FMA'd in f32.
    pub fn dot_f16_f32(src: &[u8], x: &[f32]) -> Option<f32> {
        Some(unsafe { dot_f16_f32_neon(src, x) })
    }

    unsafe fn dot_f16_f32_neon(src: &[u8], x: &[f32]) -> f32 {
        unsafe {
            let n = x.len().min(src.len() / 2);
            let mut i = 0usize;
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let xp = x.as_ptr();
            let sp = src.as_ptr() as *const u16;
            while i + 8 <= n {
                // Widen 8 halves with the NEON conversion instead of the half crate.
                let h = vcombine_f16(
                    vreinterpret_f16_u16(vld1_u16(sp.add(i))),
                    vreinterpret_f16_u16(vld1_u16(sp.add(i + 4))),
                );
                acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(h)), vld1q_f32(xp.add(i)));
                acc1 = vfmaq_f32(acc1, vcvt_high_f32_f16(h), vld1q_f32(xp.add(i + 4)));
                i += 8;
            }
            let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
            while i < n {
                sum += f16::from_le_bytes([src[2 * i], src[2 * i + 1]]).to_f32() * *xp.add(i);
                i += 1;
            }
            sum
        }
    }

    /// F32 weights against an f32 activation.
    pub fn dot_f32_neon(src: &[u8], x: &[f32]) -> Option<f32> {
        Some(unsafe { dot_f32_neon_impl(src, x) })
    }

    unsafe fn dot_f32_neon_impl(src: &[u8], x: &[f32]) -> f32 {
        unsafe {
            let n = x.len().min(src.len() / 4);
            let mut i = 0usize;
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let wp = src.as_ptr();
            let xp = x.as_ptr();
            while i + 8 <= n {
                // vld1q_f32 tolerates unaligned addresses on aarch64.
                let w0 = vld1q_f32(wp.add(4 * i) as *const f32);
                let w1 = vld1q_f32(wp.add(4 * (i + 4)) as *const f32);
                acc0 = vfmaq_f32(acc0, w0, vld1q_f32(xp.add(i)));
                acc1 = vfmaq_f32(acc1, w1, vld1q_f32(xp.add(i + 4)));
                i += 8;
            }
            let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
            while i < n {
                let w = f32::from_le_bytes([
                    *wp.add(4 * i),
                    *wp.add(4 * i + 1),
                    *wp.add(4 * i + 2),
                    *wp.add(4 * i + 3),
                ]);
                sum += w * *xp.add(i);
                i += 1;
            }
            sum
        }
    }

    // ---- f32 vector primitives (ggml vec.cpp, NEON) ----------------------

    /// Widening load of four F16 values as F32 (`vcvt_f32_f16(vld1_f16(..))`;
    /// the F16 load intrinsic is still unstable, the conversion is exact either way).
    #[inline]
    unsafe fn load_f16x4_as_f32(p: *const u8) -> float32x4_t {
        unsafe {
            let mut v = [0.0f32; 4];
            for (i, o) in v.iter_mut().enumerate() {
                *o = f16::from_le_bytes([*p.add(2 * i), *p.add(2 * i + 1)]).to_f32();
            }
            vld1q_f32(v.as_ptr())
        }
    }

    /// `ggml_vec_dot_f32`: four 4-lane FMA accumulators over 16-element steps,
    /// pairwise tree reduction, then scalar leftovers.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot_f32(x: &[f32], y: &[f32]) -> f32 {
        unsafe {
            let n = x.len().min(y.len());
            let mut sum = [vdupq_n_f32(0.0); 4];
            let np = n & !15;
            let mut i = 0;
            while i < np {
                for j in 0..4 {
                    sum[j] = vfmaq_f32(
                        sum[j],
                        vld1q_f32(x.as_ptr().add(i + j * 4)),
                        vld1q_f32(y.as_ptr().add(i + j * 4)),
                    );
                }
                i += 16;
            }
            let a = vaddq_f32(sum[0], sum[2]);
            let b = vaddq_f32(sum[1], sum[3]);
            let c = vaddq_f32(a, b);
            let mut sumf = vaddvq_f32(c);
            for k in np..n {
                sumf += x[k] * y[k];
            }
            sumf
        }
    }

    /// `ggml_vec_mad_f32`: `y += x * v`, fused per element.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn mad_f32(y: &mut [f32], x: &[f32], v: f32) {
        unsafe {
            let n = y.len().min(x.len());
            let vx = vdupq_n_f32(v);
            let np = n & !15;
            let mut i = 0;
            while i < np {
                for j in 0..4 {
                    let p = i + j * 4;
                    let ay = vld1q_f32(y.as_ptr().add(p));
                    let ax = vld1q_f32(x.as_ptr().add(p));
                    vst1q_f32(y.as_mut_ptr().add(p), vfmaq_f32(ay, ax, vx));
                }
                i += 16;
            }
            for k in np..n {
                y[k] += x[k] * v;
            }
        }
    }

    // ---- repack GEMV kernels (8x8 / 4x8 interleaved) ----------------------

    const KM1: u32 = 0x3f3f3f3f;
    const KM2: u32 = 0x0f0f0f0f;
    const KM3: u32 = 0x03030303;

    #[inline]
    fn u32_at(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    }

    #[inline]
    unsafe fn i16x8_arr(v: int16x8_t) -> [i16; 8] {
        unsafe {
            let mut a = [0i16; 8];
            vst1q_s16(a.as_mut_ptr(), v);
            a
        }
    }

    /// Decode one 12-byte K-quant scale/min group of an 8-row interleaved block:
    /// `decode_q_Kx8_6bit_scales` from llama.cpp's repack.cpp.
    #[inline]
    unsafe fn decode_6bit(scales_in: &[u8]) -> (int16x8_t, int16x8_t) {
        unsafe {
            let sm0 = u32_at(scales_in, 0);
            let sm1 = u32_at(scales_in, 4);
            let sm2 = u32_at(scales_in, 8);
            let mins_w = [sm1 & KM1, ((sm2 >> 4) & KM2) | (((sm1 >> 6) & KM3) << 4)];
            let mut mins = [0u8; 8];
            for (j, m) in mins.iter_mut().enumerate() {
                *m = ((mins_w[j / 4] >> (8 * (j % 4))) & 0xff) as u8;
            }
            let scales_w = [sm0 & KM1, (sm2 & KM2) | (((sm0 >> 6) & KM3) << 4)];
            let mut scales = [0i8; 8];
            for (j, s) in scales.iter_mut().enumerate() {
                *s = ((scales_w[j / 4] >> (8 * (j % 4))) & 0xff) as u8 as i8;
            }
            (
                vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mins.as_ptr()))),
                vmovl_s8(vld1_s8(scales.as_ptr())),
            )
        }
    }

    #[inline]
    fn f16_at(b: &[u8], off: usize) -> f32 {
        f16::from_le_bytes([b[off], b[off + 1]]).to_f32()
    }

    /// Exact 32-element dot of 4-bit codes (low or high nibbles) with signed
    /// bytes, as the GEMM tiles' integer vdots reduce to per row.
    #[inline]
    unsafe fn vdot32_nib(a: *const u8, b: *const i8, high: bool) -> i32 {
        unsafe {
            let m4b = vdupq_n_u8(0x0f);
            let a0 = vld1q_u8(a);
            let a1 = vld1q_u8(a.add(16));
            let (x0, x1) = if high {
                (vshrq_n_u8::<4>(a0), vshrq_n_u8::<4>(a1))
            } else {
                (vandq_u8(a0, m4b), vandq_u8(a1, m4b))
            };
            let acc = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(x0), vld1q_s8(b)),
                vreinterpretq_s8_u8(x1),
                vld1q_s8(b.add(16)),
            );
            vaddvq_s32(acc)
        }
    }

    /// Exact 16-element dot of unsigned bytes with signed bytes.
    #[inline]
    unsafe fn vdot16_u8(a: *const u8, b: *const i8) -> i32 {
        unsafe {
            vaddvq_s32(vdotq_s32(
                vdupq_n_s32(0),
                vreinterpretq_s8_u8(vld1q_u8(a)),
                vld1q_s8(b),
            ))
        }
    }

    /// Exact 32-element dot of unsigned bytes with signed bytes.
    #[inline]
    unsafe fn vdot32_u8(a: *const u8, b: *const i8) -> i32 {
        unsafe {
            let acc = vdotq_s32(
                vdotq_s32(
                    vdupq_n_s32(0),
                    vreinterpretq_s8_u8(vld1q_u8(a)),
                    vld1q_s8(b),
                ),
                vreinterpretq_s8_u8(vld1q_u8(a.add(16))),
                vld1q_s8(b.add(16)),
            );
            vaddvq_s32(acc)
        }
    }

    /// Q4_K row through the 4-row GEMM's f32 tail with NEON integer sums.
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn gemm_row_q4k(w: &[u8], y: &Q8K) -> f32 {
        unsafe {
            let mut acc = 0.0f32;
            for i in 0..y.d.len() {
                let b = &w[i * 144..];
                let q8 = y.qs.as_ptr().add(i * 256) as *const i8;
                let (ut0, ut1, ut2) = (
                    u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                    u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
                    u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
                );
                let km1 = 0x3f3f3f3fu32;
                let km2 = 0x0f0f0f0fu32;
                let km3 = 0x03030303u32;
                let mins = [ut1 & km1, ((ut2 >> 4) & km2) | (((ut1 >> 6) & km3) << 4)];
                let sc = [ut0 & km1, (ut2 & km2) | (((ut0 >> 6) & km3) << 4)];
                let mut ia = 0i32;
                for j in 0..4 {
                    let q4 = b.as_ptr().add(16 + 32 * j);
                    let lo = vdot32_nib(q4, q8.add(64 * j), false);
                    let hi = vdot32_nib(q4, q8.add(64 * j + 32), true);
                    ia += lo * (((sc[j / 2] >> (16 * (j % 2))) & 0xff) as i32);
                    ia += hi * (((sc[j / 2] >> (16 * (j % 2) + 8)) & 0xff) as i32);
                }
                let mut bias = 0i32;
                for g in 0..8 {
                    let m = ((mins[g / 4] >> (8 * (g % 4))) & 0xff) as i32;
                    let pair = (y.bsums[i * 16 + 2 * g] as i32)
                        .wrapping_add(y.bsums[i * 16 + 2 * g + 1] as i32);
                    bias = bias.wrapping_add(pair.wrapping_mul(m));
                }
                let d = y.d[i] * f16_at(b, 0);
                let dmin = y.d[i] * f16_at(b, 2);
                acc -= (bias as f32) * dmin;
                acc += (ia as f32) * d;
            }
            acc
        }
    }

    /// Q5_K row through the 4-row GEMM's f32 tail with NEON integer sums.
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn gemm_row_q5k(w: &[u8], y: &Q8K) -> f32 {
        unsafe {
            let mut acc = 0.0f32;
            for i in 0..y.d.len() {
                let b = &w[i * 176..];
                let q8 = y.qs.as_ptr().add(i * 256) as *const i8;
                let (ut0, ut1, ut2) = (
                    u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                    u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
                    u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
                );
                let km1 = 0x3f3f3f3fu32;
                let km2 = 0x0f0f0f0fu32;
                let km3 = 0x03030303u32;
                let mins = [ut1 & km1, ((ut2 >> 4) & km2) | (((ut1 >> 6) & km3) << 4)];
                let sc = [ut0 & km1, (ut2 & km2) | (((ut0 >> 6) & km3) << 4)];
                let qh = b.as_ptr().add(16);
                let one = vdupq_n_u8(1);
                let two = vdupq_n_u8(2);
                let m4b = vdupq_n_u8(0x0f);
                let mut ia = 0i32;
                for j in 0..4 {
                    let q5 = b.as_ptr().add(48 + 32 * j);
                    // group 2j takes qh bit 2j, group 2j+1 takes bit 2j+1
                    let sh_lo = vdupq_n_s8(-(2 * j as i8));
                    let sh_hi = vdupq_n_s8(-(2 * j as i8 + 1));
                    for k in 0..2 {
                        let qhv = vld1q_u8(qh.add(16 * k));
                        let qhb_lo = vshlq_u8(qhv, sh_lo);
                        let qhb_hi = vshlq_u8(qhv, sh_hi);
                        let qv = vld1q_u8(q5.add(16 * k));
                        let lo =
                            vorrq_u8(vandq_u8(qv, m4b), vshlq_n_u8::<4>(vandq_u8(qhb_lo, one)));
                        let hi =
                            vorrq_u8(vshrq_n_u8::<4>(qv), vshlq_n_u8::<4>(vandq_u8(qhb_hi, one)));
                        let bl = q8.add(64 * j + 16 * k) as *const i8;
                        let bh = q8.add(64 * j + 32 + 16 * k) as *const i8;
                        let dl = vaddvq_s32(vdotq_s32(
                            vdupq_n_s32(0),
                            vreinterpretq_s8_u8(lo),
                            vld1q_s8(bl),
                        ));
                        let dh = vaddvq_s32(vdotq_s32(
                            vdupq_n_s32(0),
                            vreinterpretq_s8_u8(hi),
                            vld1q_s8(bh),
                        ));
                        ia += dl * (((sc[j / 2] >> (16 * (j % 2))) & 0xff) as i32);
                        ia += dh * (((sc[j / 2] >> (16 * (j % 2) + 8)) & 0xff) as i32);
                    }
                }
                let mut bias = 0i32;
                for g in 0..8 {
                    let m = ((mins[g / 4] >> (8 * (g % 4))) & 0xff) as i32;
                    let pair = (y.bsums[i * 16 + 2 * g] as i32)
                        .wrapping_add(y.bsums[i * 16 + 2 * g + 1] as i32);
                    bias = bias.wrapping_add(pair.wrapping_mul(m));
                }
                let d = y.d[i] * f16_at(b, 0);
                let dmin = y.d[i] * f16_at(b, 2);
                acc -= (bias as f32) * dmin;
                acc += (ia as f32) * d;
            }
            acc
        }
    }

    /// Q6_K row through the 4-row GEMM's f32 tail with NEON integer sums.
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn gemm_row_q6k(w: &[u8], y: &Q8K) -> f32 {
        unsafe {
            let mut sum = 0.0f32;
            for i in 0..y.d.len() {
                let b = &w[i * 210..];
                let q8 = y.qs.as_ptr().add(i * 256) as *const i8;
                let mut isum = 0i32;
                let mut si = 0usize;
                for j in 0..2 {
                    let qh = b.as_ptr().add(128 + 32 * j);
                    let q6 = b.as_ptr().add(64 * j);
                    for half in 0..2 {
                        // four 16-value groups per half
                        for t in 0..4 {
                            let mut bytes = [0u8; 16];
                            for k in 0..16 {
                                let qhb = *qh.add(k + 16 * (t % 2));
                                let low = if half == 0 {
                                    *q6.add(16 * t + k) & 0xf
                                } else {
                                    *q6.add(16 * t + k) >> 4
                                };
                                bytes[k] = low | (((qhb >> (2 * (t / 2) + 4 * half)) & 3) << 4);
                            }
                            let h = vdot16_u8(bytes.as_ptr(), q8.add(128 * j + 64 * half + 16 * t));
                            isum +=
                                h * (bytemuck::cast_slice::<u8, i8>(&b[192..208])[si + t] as i32);
                        }
                        si += 4;
                    }
                }
                let mut isum_mins = 0i32;
                for (j, sc) in bytemuck::cast_slice::<u8, i8>(&b[192..208])
                    .iter()
                    .enumerate()
                {
                    isum_mins += (y.bsums[i * 16 + j] as i32) * (*sc as i32);
                }
                let scale = f16_at(b, 208) * y.d[i];
                sum += ((isum - 32 * isum_mins) as f32) * scale;
            }
            sum
        }
    }

    /// Q8_0 row through the 4-row GEMM's f32 tail with NEON integer sums.
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn gemm_row_q8_0(w: &[u8], a: &Q8_0A) -> f32 {
        unsafe {
            let mut acc = 0.0f32;
            for b in 0..a.d.len() {
                let wb = &w[b * 34..];
                let ap = a.qs.as_ptr().add(b * 32) as *const i8;
                let sumi = vdot32_u8(wb.as_ptr().add(2), ap);
                acc = (sumi as f32).mul_add(f16_at(wb, 0) * a.d[b], acc);
            }
            acc
        }
    }

    /// `ggml_gemv_q4_K_8x8_q8_K` (aarch64 DotProd path).
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn gemv_q4k_8(rep: &[u8], nblocks: usize, q8: &Q8K) -> Vec<f32> {
        unsafe {
            let groups = rep.len() / (nblocks * 1152);
            let mut out = vec![0.0f32; groups * 8];
            let m4b = vdupq_n_u8(0x0f);
            for x in 0..groups {
                let q4p = &rep[x * nblocks * 1152..(x + 1) * nblocks * 1152];
                let mut acc_f32 = [vdupq_n_f32(0.0); 2];
                for b in 0..nblocks {
                    let blk = &q4p[b * 1152..(b + 1) * 1152];
                    let q8d = vdupq_n_f32(q8.d[b]);
                    let d_lo = load_f16x4_as_f32(blk.as_ptr());
                    let d_hi = load_f16x4_as_f32(blk.as_ptr().add(8));
                    let m_lo = load_f16x4_as_f32(blk.as_ptr().add(16));
                    let m_hi = load_f16x4_as_f32(blk.as_ptr().add(24));
                    let sb_scale = [vmulq_f32(d_lo, q8d), vmulq_f32(d_hi, q8d)];
                    let sb_min = [vmulq_f32(m_lo, q8d), vmulq_f32(m_hi, q8d)];
                    let bsums = i16x8_arr(vpaddq_s16(
                        vld1q_s16(q8.bsums.as_ptr().add(b * 16)),
                        vld1q_s16(q8.bsums.as_ptr().add(b * 16 + 8)),
                    ));
                    let mut bias_acc = [vdupq_n_s32(0); 2];
                    for sb in 0..4 {
                        let mut acc_lo = [vdupq_n_s32(0); 4];
                        let mut acc_hi = [vdupq_n_s32(0); 4];
                        let mut q4sb_mins = [vdupq_n_s16(0); 2];
                        let mut q4sb_scales = [vdupq_n_s16(0); 2];
                        for i in 0..2 {
                            let (mins, scales) = decode_6bit(&blk[32 + sb * 24 + i * 12..]);
                            q4sb_mins[i] = mins;
                            q4sb_scales[i] = scales;
                        }
                        let q4_base = blk.as_ptr().add(128 + sb * 256);
                        let q8_base = q8.qs.as_ptr().add(b * 256 + sb * 64);
                        let mut q8_qs = [vdupq_n_s8(0); 8];
                        for i in 0..8 {
                            q8_qs[i] = vreinterpretq_s8_s64(vld1q_dup_s64(
                                q8_base.add(i * 8) as *const i64
                            ));
                        }
                        for cp in 0..4 {
                            for k in 0..4 {
                                let q4v = vld1q_u8(q4_base.add(16 * cp + 64 * k));
                                acc_lo[cp] = vdotq_s32(
                                    acc_lo[cp],
                                    vreinterpretq_s8_u8(vandq_u8(q4v, m4b)),
                                    q8_qs[k],
                                );
                                acc_hi[cp] = vdotq_s32(
                                    acc_hi[cp],
                                    vreinterpretq_s8_u8(vshrq_n_u8(q4v, 4)),
                                    q8_qs[4 + k],
                                );
                            }
                        }
                        for (i, p) in [(0usize, 0usize), (1, 2)] {
                            let gs_lo = if p == 0 {
                                vget_low_s16(q4sb_scales[0])
                            } else {
                                vget_high_s16(q4sb_scales[0])
                            };
                            let gs_hi = if p == 0 {
                                vget_low_s16(q4sb_scales[1])
                            } else {
                                vget_high_s16(q4sb_scales[1])
                            };
                            let sumf0 = vcvtq_f32_s32(vmulq_s32(
                                vmovl_s16(gs_lo),
                                vpaddq_s32(acc_lo[p], acc_lo[p + 1]),
                            ));
                            acc_f32[i] = vfmaq_f32(acc_f32[i], sb_scale[i], sumf0);
                            let sumf1 = vcvtq_f32_s32(vmulq_s32(
                                vmovl_s16(gs_hi),
                                vpaddq_s32(acc_hi[p], acc_hi[p + 1]),
                            ));
                            acc_f32[i] = vfmaq_f32(acc_f32[i], sb_scale[i], sumf1);
                        }
                        for i in 0..2 {
                            let mins_lo = if i == 0 {
                                vget_low_s16(q4sb_mins[0])
                            } else {
                                vget_high_s16(q4sb_mins[0])
                            };
                            let mins_hi = if i == 0 {
                                vget_low_s16(q4sb_mins[1])
                            } else {
                                vget_high_s16(q4sb_mins[1])
                            };
                            bias_acc[i] =
                                vmlal_s16(bias_acc[i], vdup_n_s16(bsums[2 * sb]), mins_lo);
                            bias_acc[i] =
                                vmlal_s16(bias_acc[i], vdup_n_s16(bsums[2 * sb + 1]), mins_hi);
                        }
                    }
                    for i in 0..2 {
                        // The oracle binary rounds the product and the subtraction
                        // separately here (no FMLS), so do not fuse.
                        acc_f32[i] =
                            vsubq_f32(acc_f32[i], vmulq_f32(vcvtq_f32_s32(bias_acc[i]), sb_min[i]));
                    }
                }
                for r in 0..8 {
                    let mut lane = [0.0f32; 4];
                    vst1q_f32(lane.as_mut_ptr(), acc_f32[r / 4]);
                    out[x * 8 + r] = lane[r % 4];
                }
            }
            out
        }
    }

    /// `ggml_gemv_q5_K_8x8_q8_K` (aarch64 DotProd path).
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn gemv_q5k_8(rep: &[u8], nblocks: usize, q8: &Q8K) -> Vec<f32> {
        unsafe {
            let groups = rep.len() / (nblocks * 1408);
            let mut out = vec![0.0f32; groups * 8];
            let m4b = vdupq_n_u8(0x0f);
            let mone = vdupq_n_u8(1);
            let mtwo = vdupq_n_u8(2);
            for x in 0..groups {
                let q5p = &rep[x * nblocks * 1408..(x + 1) * nblocks * 1408];
                let mut acc_f32 = [vdupq_n_f32(0.0); 2];
                for b in 0..nblocks {
                    let blk = &q5p[b * 1408..(b + 1) * 1408];
                    let q8d = vdupq_n_f32(q8.d[b]);
                    let d_lo = load_f16x4_as_f32(blk.as_ptr());
                    let d_hi = load_f16x4_as_f32(blk.as_ptr().add(8));
                    let m_lo = load_f16x4_as_f32(blk.as_ptr().add(16));
                    let m_hi = load_f16x4_as_f32(blk.as_ptr().add(24));
                    let sb_scale = [vmulq_f32(d_lo, q8d), vmulq_f32(d_hi, q8d)];
                    let sb_min = [vmulq_f32(m_lo, q8d), vmulq_f32(m_hi, q8d)];
                    let bsums = i16x8_arr(vpaddq_s16(
                        vld1q_s16(q8.bsums.as_ptr().add(b * 16)),
                        vld1q_s16(q8.bsums.as_ptr().add(b * 16 + 8)),
                    ));
                    // qh vectors per column pair, shifted by two bits per subblock
                    let mut qh = [[vdupq_n_u8(0); 4]; 4];
                    for (cp, v) in qh.iter_mut().enumerate() {
                        for (k, o) in v.iter_mut().enumerate() {
                            *o = vld1q_u8(blk.as_ptr().add(128 + 16 * cp + 64 * k));
                        }
                    }
                    for sb in 0..4 {
                        let mut acc_lo = [vdupq_n_s32(0); 4];
                        let mut acc_hi = [vdupq_n_s32(0); 4];
                        let mut q5sb_mins = [vdupq_n_s16(0); 2];
                        let mut q5sb_scales = [vdupq_n_s16(0); 2];
                        for i in 0..2 {
                            let (mins, scales) = decode_6bit(&blk[32 + sb * 24 + i * 12..]);
                            q5sb_mins[i] = mins;
                            q5sb_scales[i] = scales;
                        }
                        let qs_base = blk.as_ptr().add(384 + sb * 256);
                        let q8_base = q8.qs.as_ptr().add(b * 256 + sb * 64);
                        let mut q8_qs = [vdupq_n_s8(0); 8];
                        for i in 0..8 {
                            q8_qs[i] = vreinterpretq_s8_s64(vld1q_dup_s64(
                                q8_base.add(i * 8) as *const i64
                            ));
                        }
                        for cp in 0..4 {
                            for k in 0..4 {
                                let qsv = vld1q_u8(qs_base.add(16 * cp + 64 * k));
                                let hbit_lo = vandq_u8(qh[cp][k], mone);
                                let hbit_hi = vshlq_n_u8::<3>(vandq_u8(qh[cp][k], mtwo));
                                acc_lo[cp] = vdotq_s32(
                                    acc_lo[cp],
                                    vreinterpretq_s8_u8(vsliq_n_u8::<4>(
                                        vandq_u8(qsv, m4b),
                                        hbit_lo,
                                    )),
                                    q8_qs[k],
                                );
                                acc_hi[cp] = vdotq_s32(
                                    acc_hi[cp],
                                    vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qsv, 4), hbit_hi)),
                                    q8_qs[4 + k],
                                );
                            }
                        }
                        for v in qh.iter_mut() {
                            for x in v.iter_mut() {
                                *x = vshrq_n_u8::<2>(*x);
                            }
                        }
                        for (i, p) in [(0usize, 0usize), (1, 2)] {
                            let gs_lo = if p == 0 {
                                vget_low_s16(q5sb_scales[0])
                            } else {
                                vget_high_s16(q5sb_scales[0])
                            };
                            let gs_hi = if p == 0 {
                                vget_low_s16(q5sb_scales[1])
                            } else {
                                vget_high_s16(q5sb_scales[1])
                            };
                            let sumf0 = vcvtq_f32_s32(vmulq_s32(
                                vmovl_s16(gs_lo),
                                vpaddq_s32(acc_lo[p], acc_lo[p + 1]),
                            ));
                            acc_f32[i] = vfmaq_f32(acc_f32[i], sb_scale[i], sumf0);
                            let sumf1 = vcvtq_f32_s32(vmulq_s32(
                                vmovl_s16(gs_hi),
                                vpaddq_s32(acc_hi[p], acc_hi[p + 1]),
                            ));
                            acc_f32[i] = vfmaq_f32(acc_f32[i], sb_scale[i], sumf1);
                            let mut bias = [0i32; 4];
                            let mut bl = [0i16; 4];
                            let mut bh = [0i16; 4];
                            vst1_s16(
                                bl.as_mut_ptr(),
                                if p == 0 {
                                    vget_low_s16(q5sb_mins[0])
                                } else {
                                    vget_high_s16(q5sb_mins[0])
                                },
                            );
                            vst1_s16(
                                bh.as_mut_ptr(),
                                if p == 0 {
                                    vget_low_s16(q5sb_mins[1])
                                } else {
                                    vget_high_s16(q5sb_mins[1])
                                },
                            );
                            for l in 0..4 {
                                bias[l] = (bsums[2 * sb] as i32) * (bl[l] as i32)
                                    + (bsums[2 * sb + 1] as i32) * (bh[l] as i32);
                            }
                            let bias_v = vld1q_s32(bias.as_ptr());
                            acc_f32[i] =
                                vsubq_f32(acc_f32[i], vmulq_f32(sb_min[i], vcvtq_f32_s32(bias_v)));
                        }
                    }
                }
                for r in 0..8 {
                    let mut lane = [0.0f32; 4];
                    vst1q_f32(lane.as_mut_ptr(), acc_f32[r / 4]);
                    out[x * 8 + r] = lane[r % 4];
                }
            }
            out
        }
    }

    /// `ggml_gemv_q6_K_8x8_q8_K` (aarch64 DotProd path).
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn gemv_q6k_8(rep: &[u8], nblocks: usize, q8: &Q8K) -> Vec<f32> {
        unsafe {
            let groups = rep.len() / (nblocks * 1680);
            let mut out = vec![0.0f32; groups * 8];
            let m4b = vdupq_n_u8(0x0f);
            let mask_lo = vdupq_n_u8(0x03);
            let mask_hi = vdupq_n_u8(0x30);
            for x in 0..groups {
                let q6p = &rep[x * nblocks * 1680..(x + 1) * nblocks * 1680];
                let mut acc_f32 = [vdupq_n_f32(0.0); 2];
                for b in 0..nblocks {
                    let blk = &q6p[b * 1680..(b + 1) * 1680];
                    let q8d = vdupq_n_f32(q8.d[b]);
                    let d_lo = load_f16x4_as_f32(blk.as_ptr());
                    let d_hi = load_f16x4_as_f32(blk.as_ptr().add(8));
                    let sb_scale = [vmulq_f32(d_lo, q8d), vmulq_f32(d_hi, q8d)];
                    let mut acc = [vdup_n_s32(0); 4];
                    let mut q6_scales = [vdupq_n_s16(0); 16];
                    for (i, s) in q6_scales.iter_mut().enumerate() {
                        *s = vmovl_s8(vld1_s8(blk.as_ptr().add(16 + i * 8) as *const i8));
                    }
                    let mut bias_lo = vdupq_n_s32(0);
                    let mut bias_hi = vdupq_n_s32(0);
                    for i in (0..16).step_by(4) {
                        let bsums_vec = vld1_s16(q8.bsums.as_ptr().add(b * 16 + i));
                        for k in 0..4 {
                            let sl = vget_low_s16(q6_scales[i + k]);
                            let sh = vget_high_s16(q6_scales[i + k]);
                            bias_lo = match k {
                                0 => vmlal_lane_s16::<0>(bias_lo, sl, bsums_vec),
                                1 => vmlal_lane_s16::<1>(bias_lo, sl, bsums_vec),
                                2 => vmlal_lane_s16::<2>(bias_lo, sl, bsums_vec),
                                _ => vmlal_lane_s16::<3>(bias_lo, sl, bsums_vec),
                            };
                            bias_hi = match k {
                                0 => vmlal_lane_s16::<0>(bias_hi, sh, bsums_vec),
                                1 => vmlal_lane_s16::<1>(bias_hi, sh, bsums_vec),
                                2 => vmlal_lane_s16::<2>(bias_hi, sh, bsums_vec),
                                _ => vmlal_lane_s16::<3>(bias_hi, sh, bsums_vec),
                            };
                        }
                    }
                    bias_lo = vshlq_n_s32::<5>(bias_lo);
                    bias_hi = vshlq_n_s32::<5>(bias_hi);
                    for half in 0..2 {
                        let ql_base = blk.as_ptr().add(144 + half * 512);
                        let qh_base = blk.as_ptr().add(1168 + half * 256);
                        for sb in 0..4 {
                            let q8_base_l = q8.qs.as_ptr().add(b * 256 + half * 128 + sb * 16);
                            let q8_base_h = q8_base_l.add(64);
                            let mut q8_l = [vdupq_n_s8(0); 2];
                            let mut q8_h = [vdupq_n_s8(0); 2];
                            for i in 0..2 {
                                q8_l[i] = vreinterpretq_s8_s64(vld1q_dup_s64(
                                    q8_base_l.add(i * 8) as *const i64
                                ));
                                q8_h[i] = vreinterpretq_s8_s64(vld1q_dup_s64(
                                    q8_base_h.add(i * 8) as *const i64
                                ));
                            }
                            let ql_off = sb * 128;
                            let qh_off = ql_off & 255;
                            let mut ql0 = [vdupq_n_u8(0); 4];
                            let mut ql1 = [vdupq_n_u8(0); 4];
                            let mut qh0 = [vdupq_n_u8(0); 4];
                            let mut qh1 = [vdupq_n_u8(0); 4];
                            for v in 0..4 {
                                ql0[v] = vld1q_u8(ql_base.add(ql_off + 16 * v));
                                ql1[v] = vld1q_u8(ql_base.add(ql_off + 64 + 16 * v));
                                qh0[v] = vld1q_u8(qh_base.add(qh_off + 16 * v));
                                qh1[v] = vld1q_u8(qh_base.add(qh_off + 64 + 16 * v));
                            }
                            if sb > 1 {
                                for v in 0..4 {
                                    qh0[v] = vshrq_n_u8::<2>(qh0[v]);
                                    qh1[v] = vshrq_n_u8::<2>(qh1[v]);
                                }
                            }
                            for cp in 0..4 {
                                let q6_l0 = vreinterpretq_s8_u8(vsliq_n_u8::<4>(
                                    vandq_u8(ql0[cp], m4b),
                                    vandq_u8(qh0[cp], mask_lo),
                                ));
                                let q6_l1 = vreinterpretq_s8_u8(vsliq_n_u8::<4>(
                                    vandq_u8(ql1[cp], m4b),
                                    vandq_u8(qh1[cp], mask_lo),
                                ));
                                let q6_h0 = vreinterpretq_s8_u8(vorrq_u8(
                                    vshrq_n_u8::<4>(ql0[cp]),
                                    vandq_u8(qh0[cp], mask_hi),
                                ));
                                let q6_h1 = vreinterpretq_s8_u8(vorrq_u8(
                                    vshrq_n_u8::<4>(ql1[cp]),
                                    vandq_u8(qh1[cp], mask_hi),
                                ));
                                let sb_acc_l = vdotq_s32(
                                    vdotq_s32(vdupq_n_s32(0), q6_l0, q8_l[0]),
                                    q6_l1,
                                    q8_l[1],
                                );
                                let sb_acc_h = vdotq_s32(
                                    vdotq_s32(vdupq_n_s32(0), q6_h0, q8_h[0]),
                                    q6_h1,
                                    q8_h[1],
                                );
                                let sum_l =
                                    vpadd_s32(vget_low_s32(sb_acc_l), vget_high_s32(sb_acc_l));
                                let sum_h =
                                    vpadd_s32(vget_low_s32(sb_acc_h), vget_high_s32(sb_acc_h));
                                let scale_idx_l = half * 8 + sb;
                                let scale_idx_h = scale_idx_l + 4;
                                let mut sl = [0i16; 8];
                                let mut sh = [0i16; 8];
                                vst1q_s16(sl.as_mut_ptr(), q6_scales[scale_idx_l]);
                                vst1q_s16(sh.as_mut_ptr(), q6_scales[scale_idx_h]);
                                let scale_l =
                                    vld1_s32([sl[cp * 2] as i32, sl[cp * 2 + 1] as i32].as_ptr());
                                let scale_h =
                                    vld1_s32([sh[cp * 2] as i32, sh[cp * 2 + 1] as i32].as_ptr());
                                acc[cp] = vmla_s32(acc[cp], sum_l, scale_l);
                                acc[cp] = vmla_s32(acc[cp], sum_h, scale_h);
                            }
                        }
                    }
                    let mut alo = [0i32; 4];
                    let mut ahi = [0i32; 4];
                    vst1q_s32(alo.as_mut_ptr(), bias_lo);
                    vst1q_s32(ahi.as_mut_ptr(), bias_hi);
                    // acc[cp] holds rows (2cp, 2cp+1); subtract the -32 bias and apply
                    // the superblock scale (multiply, then add: no fusion in the oracle).
                    let mut af0 = [0.0f32; 4];
                    let mut af1 = [0.0f32; 4];
                    vst1q_f32(af0.as_mut_ptr(), acc_f32[0]);
                    vst1q_f32(af1.as_mut_ptr(), acc_f32[1]);
                    let mut sc0 = [0.0f32; 4];
                    let mut sc1 = [0.0f32; 4];
                    vst1q_f32(sc0.as_mut_ptr(), sb_scale[0]);
                    vst1q_f32(sc1.as_mut_ptr(), sb_scale[1]);
                    for (cp, a) in acc.iter().enumerate() {
                        let mut pair = [0i32; 2];
                        vst1_s32(pair.as_mut_ptr(), *a);
                        for (l, &iv) in pair.iter().enumerate() {
                            let r = cp * 2 + l;
                            let (bias, scale) = if r < 4 {
                                (alo[r], sc0[r])
                            } else {
                                (ahi[r - 4], sc1[r - 4])
                            };
                            let w = ((iv.wrapping_sub(bias)) as f32) * scale;
                            if r < 4 {
                                af0[r] += w;
                            } else {
                                af1[r - 4] += w;
                            }
                        }
                    }
                    acc_f32[0] = vld1q_f32(af0.as_ptr());
                    acc_f32[1] = vld1q_f32(af1.as_ptr());
                }
                for r in 0..8 {
                    let mut lane = [0.0f32; 4];
                    vst1q_f32(lane.as_mut_ptr(), acc_f32[r / 4]);
                    out[x * 8 + r] = lane[r % 4];
                }
            }
            out
        }
    }

    /// `ggml_gemv_q8_0_4x8_q8_0` (aarch64 DotProd path).
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn gemv_q8_0_4(rep: &[u8], nblocks: usize, a: &Q8_0A) -> Vec<f32> {
        unsafe {
            let groups = rep.len() / (nblocks * 136);
            let mut out = vec![0.0f32; groups * 4];
            for x in 0..groups {
                let bp = &rep[x * nblocks * 136..(x + 1) * nblocks * 136];
                let mut acc = vdupq_n_f32(0.0);
                for b in 0..nblocks {
                    let blk = &bp[b * 136..(b + 1) * 136];
                    let qs = blk.as_ptr().add(8);
                    let b_low = vld1q_s8_x4(qs as *const i8);
                    let b_high = vld1q_s8_x4(qs.add(64) as *const i8);
                    let bd = load_f16x4_as_f32(blk.as_ptr());
                    let a_chunks = vld1_s8_x4(a.qs.as_ptr().add(b * 32));
                    let a0 = vcombine_s8(a_chunks.0, a_chunks.0);
                    let a1 = vcombine_s8(a_chunks.1, a_chunks.1);
                    let a2 = vcombine_s8(a_chunks.2, a_chunks.2);
                    let a3 = vcombine_s8(a_chunks.3, a_chunks.3);
                    let ad = vdupq_n_f32(a.d[b]);
                    let mut ret0 = vdupq_n_s32(0);
                    let mut ret1 = vdupq_n_s32(0);
                    ret0 = vdotq_s32(ret0, b_low.0, a0);
                    ret1 = vdotq_s32(ret1, b_low.1, a0);
                    ret0 = vdotq_s32(ret0, b_low.2, a1);
                    ret1 = vdotq_s32(ret1, b_low.3, a1);
                    ret0 = vdotq_s32(ret0, b_high.0, a2);
                    ret1 = vdotq_s32(ret1, b_high.1, a2);
                    ret0 = vdotq_s32(ret0, b_high.2, a3);
                    ret1 = vdotq_s32(ret1, b_high.3, a3);
                    let ret = vpaddq_s32(ret0, ret1);
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(ret), vmulq_f32(ad, bd));
                }
                vst1q_f32(out.as_mut_ptr().add(x * 4), acc);
            }
            out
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
    }
}

/// Multi-token Q8 dot: one weight row against `n` activation columns, writing
/// `out[ti * stride]`. Each token's result matches [`dot_q8`] bit for bit; the
/// IQ4_XS kernel shares the weight unpack across the columns.
#[inline]

/// Multi-token Q8 dot: one weight row against `n` activation columns, writing
/// `out[ti * stride]`. Each token's result matches [`dot_q8`] bit for bit; the
/// IQ4_XS kernel shares the weight unpack across the columns.
#[inline]
pub fn dot_q8_multi(
    ty: GgmlType,
    src: &[u8],
    qxs: &[QuantX],
    xs: &[f32],
    out: &mut [f32],
    stride: usize,
) {
    let n = qxs.len();
    #[cfg(target_arch = "aarch64")]
    if ty == GgmlType::Iq4Xs && neon::dotprod_available() {
        // SAFETY: the runtime check above confirmed DotProd support.
        unsafe { neon::dot_iq4xs_q8_multi(src, qxs, out, stride) };
        return;
    }
    let cols = xs.len() / n.max(1);
    for ti in 0..n {
        out[ti * stride] = dot_q8(ty, src, &qxs[ti], &xs[ti * cols..(ti + 1) * cols]);
    }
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

/// Portable per-32-block activation quantization: the reference the SIMD paths match.
pub(crate) fn quantize_scalar(x: &[f32], qs: &mut [i8], d: &mut [f32], bsum: &mut [f32]) {
    for (bi, xc) in x.chunks_exact(32).enumerate() {
        let mut amax = 0.0f32;
        let mut sum = 0.0f32;
        for &v in xc {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
            sum += v;
        }
        let scale = amax / 127.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        d[bi] = scale;
        bsum[bi] = sum;
        for (o, &v) in qs[bi * 32..(bi + 1) * 32].iter_mut().zip(xc.iter()) {
            *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

// Re-added from the merged branch: items missing from this side.
/// Q8 dot for 3-D weights, which ggml cannot repack: on aarch64 this matches the
/// plain NEON kernel instead of the repacked gemv. Other targets keep `dot_q8`.
pub fn dot_q8_3d(ty: GgmlType, src: &[u8], qx: &QuantX, x: &[f32]) -> f32 {
    // One kernel for a row: the plain Q8_0 variant this used to special-case
    // differs from the general dispatch only by accumulation order, and two
    // answers for the same row is exactly what the head-matvec test forbids.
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

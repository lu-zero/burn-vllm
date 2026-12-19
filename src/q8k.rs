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
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

pub const QK_K: usize = 256;
const K_SCALE_SIZE: usize = 12;
const Q4_K_SIZE: usize = 144;
const Q5_K_SIZE: usize = 176;
const Q6_K_SIZE: usize = 210;

/// One ggml `block_q8_K`: f32 scale `d`, 256 signed quants and 16 per-16 sums.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Q8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
}

impl Q8K {
    /// Serialize in ggml's in-memory layout: f32 `d` (LE), `qs`, `bsums` (LE).
    pub fn to_bytes(self) -> [u8; 4 + QK_K + 2 * (QK_K / 16)] {
        let mut out = [0u8; 4 + QK_K + 2 * (QK_K / 16)];
        out[..4].copy_from_slice(&self.d.to_le_bytes());
        for (i, &q) in self.qs.iter().enumerate() {
            out[4 + i] = q as u8;
        }
        for (i, &b) in self.bsums.iter().enumerate() {
            out[4 + QK_K + 2 * i..4 + QK_K + 2 * i + 2].copy_from_slice(&b.to_le_bytes());
        }
        out
    }

    /// Dequantize to 256 f32 values (`dequantize_row_q8_K` reference).
    pub fn dequantize(&self) -> [f32; QK_K] {
        let mut out = [0.0f32; QK_K];
        for (o, &q) in out.iter_mut().zip(self.qs.iter()) {
            *o = self.d * (q as f32);
        }
        out
    }
}

/// ggml's `nearest_int`: add 2^23 + 2^22 and steal the mantissa bits.
/// This is round-to-nearest-even, unlike Rust's `f32::round` (ties away).
#[inline]
fn nearest_int(fval: f32) -> i32 {
    let val = fval + 12582912.0f32;
    let i = val.to_bits() as i32;
    (i & 0x007fffff) - 0x00400000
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
    if !x.len().is_multiple_of(QK_K) {
        bail!(
            "quantize_q8_k_blocks expects a multiple of {}, got {}",
            QK_K,
            x.len()
        );
    }
    x.as_chunks::<QK_K>()
        .0
        .iter()
        .map(|b| quantize_q8_k(b))
        .collect()
}

#[inline]
fn f16_at(b: &[u8], off: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
}

#[inline]
fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// The `sum(bsums[j] * mins[j/2])` correction term shared by Q4_K and Q5_K.
#[inline]
fn bsum_min_term(q: &Q8K, mins: &[u8; 8]) -> i32 {
    let mut sumi = 0i32;
    for j in 0..QK_K / 16 {
        sumi += q.bsums[j] as i32 * mins[j / 2] as i32;
    }
    sumi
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

/// Unpack Q4_K/Q5_K's 12 bytes of interleaved 6-bit scales and mins the same
/// way as ggml's generic vec-dot kernels (12 bytes copied into `u32[4]`, then
/// shuffled into 8 scale bytes + 8 min bytes).
#[inline]
fn unpack_scales(scales: &[u8]) -> ([u8; 16], [u8; 8]) {
    // ggml memcpy-s only 12 bytes into u32[4] and overwrites u[3] below.
    let mut u = [0u32; 4];
    for (i, v) in u.iter_mut().take(3).enumerate() {
        *v = u32_at(scales, 4 * i);
    }
    u[3] = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
    let uaux = u[1] & 0x3f3f3f3f;
    u[1] = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
    u[2] = uaux;
    u[0] &= 0x3f3f3f3f;

    let mut sc = [0u8; 16];
    let mut mn = [0u8; 8]; // ggml's `mins` starts at byte 8 of utmp
    for (i, v) in sc.iter_mut().enumerate() {
        *v = (u[i / 4] >> (8 * (i % 4))) as u8;
    }
    for (i, v) in mn.iter_mut().enumerate() {
        *v = (u[2 + i / 4] >> (8 * (i % 4))) as u8;
    }
    (sc, mn)
}

/// Accumulate `q8_quant * unpacked q` into eight i32 lanes, 8 elements per lane
/// at a time, exactly as ggml's generic kernels do.
#[inline]
fn accumulate(q8: &[i8], a: &[i8], scales: &[u8; 16], aux32: &mut [i32; 8], groups: usize) {
    for (group, &sc) in scales.iter().take(groups).enumerate() {
        let base = 32 * group;
        let scale = sc as i32;
        for l in 0..8 {
            aux32[l] += scale * (q8[base + l] as i32 * a[base + l] as i32);
        }
        for l in 0..8 {
            aux32[l] += scale * (q8[base + 8 + l] as i32 * a[base + 8 + l] as i32);
        }
        for l in 0..8 {
            aux32[l] += scale * (q8[base + 16 + l] as i32 * a[base + 16 + l] as i32);
        }
        for l in 0..8 {
            aux32[l] += scale * (q8[base + 24 + l] as i32 * a[base + 24 + l] as i32);
        }
    }
}

/// The per-block integer lanes, the `sum(bsums*mins)` term and the two block
/// scales shared by the Q4_K and Q5_K kernels.
fn q45_k_terms(w: &[u8], q: &Q8K, a: &[i8; QK_K]) -> ([i32; 8], i32, f32, f32) {
    let (scales, mins) = unpack_scales(&w[4..4 + K_SCALE_SIZE]);
    let sumi = bsum_min_term(q, &mins);
    let mut aux32 = [0i32; 8];
    accumulate(&q.qs, a, &scales, &mut aux32, QK_K / 32);
    let d = f16_at(w, 0) * q.d;
    let dmin = f16_at(w, 2) * q.d;
    (aux32, sumi, d, dmin)
}

fn q4_k_terms(w: &[u8], q: &Q8K) -> ([i32; 8], i32, f32, f32) {
    let w = &w[..Q4_K_SIZE];
    let mut a = [0i8; QK_K];
    for j in 0..QK_K / 64 {
        for l in 0..32 {
            a[64 * j + l] = (w[16 + 32 * j + l] & 0x0f) as i8;
        }
        for l in 0..32 {
            a[64 * j + 32 + l] = (w[16 + 32 * j + l] >> 4) as i8;
        }
    }
    q45_k_terms(w, q, &a)
}

#[inline]
fn q4_k_terms_impl(w: &[u8], q: &Q8K) -> ([i32; 8], i32, f32, f32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64.
        unsafe { neon::q4_k_terms(w, q) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        q4_k_terms(w, q)
    }
}

#[inline]
fn q5_k_terms_impl(w: &[u8], q: &Q8K) -> ([i32; 8], i32, f32, f32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64.
        unsafe { neon::q5_k_terms(w, q) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        q5_k_terms(w, q)
    }
}

#[inline]
fn q6_k_terms_impl(w: &[u8], q: &Q8K) -> ([i32; 8], f32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64.
        unsafe { neon::q6_k_terms(w, q) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        q6_k_terms(w, q)
    }
}

/// Q4_K (256 weights) × Q8_K (256 activations), one K-block.
///
/// `w` must hold at least 144 raw ggml block bytes (extra padding is ignored).
pub fn dot_q4_k_q8_k(w: &[u8], q: &Q8K) -> Result<f32> {
    if w.len() < Q4_K_SIZE {
        bail!("Q4_K block needs {} bytes, got {}", Q4_K_SIZE, w.len());
    }
    let (aux32, sumi, d, dmin) = q4_k_terms_impl(w, q);
    let mut sumf = -dmin * sumi as f32;
    for &v in &aux32 {
        sumf += d * v as f32;
    }
    Ok(sumf)
}

/// A whole Q4_K row against its Q8_K blocks, with ggml's eight f32 lane
/// accumulators kept across blocks (and reduced only at the end).
pub fn dot_q4_k_q8_k_row(w: &[u8], q: &[Q8K]) -> Result<f32> {
    if w.len() < q.len() * Q4_K_SIZE {
        bail!(
            "Q4_K row needs {} bytes, got {}",
            q.len() * Q4_K_SIZE,
            w.len()
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64.
        Ok(unsafe { neon::q4_k_row(w, q) })
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut sums = [0f32; 8];
        let mut sumf = 0f32;
        for (i, qb) in q.iter().enumerate() {
            let (aux32, sumi, d, dmin) = q4_k_terms(&w[i * Q4_K_SIZE..], qb);
            for l in 0..8 {
                sums[l] += d * aux32[l] as f32;
            }
            sumf -= dmin * sumi as f32;
        }
        for &s in &sums {
            sumf += s;
        }
        Ok(sumf)
    }
}

fn q5_k_terms(w: &[u8], q: &Q8K) -> ([i32; 8], i32, f32, f32) {
    let w = &w[..Q5_K_SIZE];
    let mut a = [0i8; QK_K];
    let mut m = 1u8;
    for j in 0..QK_K / 64 {
        for l in 0..32 {
            a[64 * j + l] = (w[48 + 32 * j + l] & 0x0f) as i8;
        }
        for l in 0..32 {
            let v = &mut a[64 * j + l];
            if w[16 + l] & m != 0 {
                *v += 16;
            }
        }
        m <<= 1;
        for l in 0..32 {
            a[64 * j + 32 + l] = (w[48 + 32 * j + l] >> 4) as i8;
        }
        for l in 0..32 {
            let v = &mut a[64 * j + 32 + l];
            if w[16 + l] & m != 0 {
                *v += 16;
            }
        }
        m <<= 1;
    }
    q45_k_terms(w, q, &a)
}

/// Q5_K (256 weights) × Q8_K (256 activations), one K-block.
///
/// `w` must hold at least 176 raw ggml block bytes (extra padding is ignored).
pub fn dot_q5_k_q8_k(w: &[u8], q: &Q8K) -> Result<f32> {
    if w.len() < Q5_K_SIZE {
        bail!("Q5_K block needs {} bytes, got {}", Q5_K_SIZE, w.len());
    }
    let (aux32, sumi, d, dmin) = q5_k_terms_impl(w, q);
    let mut sumf = -dmin * sumi as f32;
    for &v in &aux32 {
        sumf += d * v as f32;
    }
    Ok(sumf)
}

/// A whole Q5_K row against its Q8_K blocks, with ggml's eight f32 lane
/// accumulators kept across blocks (and reduced only at the end).
pub fn dot_q5_k_q8_k_row(w: &[u8], q: &[Q8K]) -> Result<f32> {
    if w.len() < q.len() * Q5_K_SIZE {
        bail!(
            "Q5_K row needs {} bytes, got {}",
            q.len() * Q5_K_SIZE,
            w.len()
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64.
        Ok(unsafe { neon::q5_k_row(w, q) })
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut sums = [0f32; 8];
        let mut sumf = 0f32;
        for (i, qb) in q.iter().enumerate() {
            let (aux32, sumi, d, dmin) = q5_k_terms(&w[i * Q5_K_SIZE..], qb);
            for l in 0..8 {
                sums[l] += d * aux32[l] as f32;
            }
            sumf -= dmin * sumi as f32;
        }
        for &s in &sums {
            sumf += s;
        }
        Ok(sumf)
    }
}

fn q6_k_terms(w: &[u8], q: &Q8K) -> ([i32; 8], f32) {
    let w = &w[..Q6_K_SIZE];
    let mut a = [0i8; QK_K];
    for j in (0..QK_K).step_by(128) {
        for l in 0..32 {
            let ql = w[j / 2 + l];
            let ql2 = w[j / 2 + 32 + l];
            let qh = w[128 + j / 4 + l];
            a[j + l] = ((ql & 0x0f) | ((qh & 0x03) << 4)) as i8 - 32;
            a[j + 32 + l] = ((ql2 & 0x0f) | (((qh >> 2) & 0x03) << 4)) as i8 - 32;
            a[j + 64 + l] = ((ql >> 4) | (((qh >> 4) & 0x03) << 4)) as i8 - 32;
            a[j + 96 + l] = ((ql2 >> 4) | (((qh >> 6) & 0x03) << 4)) as i8 - 32;
        }
    }

    // Q6_K scales are signed i8 (unlike the 6-bit unsigned Q4_K/Q5_K scales).
    let mut scales = [0i8; 16];
    for (s, &b) in scales.iter_mut().zip(&w[192..208]) {
        *s = b as i8;
    }
    let mut aux32 = [0i32; 8];
    for (j, &scale) in scales.iter().enumerate() {
        for l in 0..8 {
            aux32[l] += scale as i32 * (q.qs[16 * j + l] as i32 * a[16 * j + l] as i32);
        }
        for l in 0..8 {
            aux32[l] += scale as i32 * (q.qs[16 * j + 8 + l] as i32 * a[16 * j + 8 + l] as i32);
        }
    }
    (aux32, f16_at(w, 208) * q.d)
}

/// Hand-written NEON (AArch64) versions of the K-quant integer dots.
///
/// Only the *integer* part is vectorized: the eight i32 lanes are exactly the
/// scalar ones, so the f32 scale accumulation (kept scalar in the callers) is
/// bit-identical. NEON is baseline on AArch64, so no runtime detection is
/// needed and the same code runs everywhere.
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    /// Add `scale * p16` (an 8-lane i16 partial dot) into the two 8-lane i32
    /// accumulators, preserving the scalar lane order.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn acc_scale(
        aux_lo: &mut int32x4_t,
        aux_hi: &mut int32x4_t,
        p16: int16x8_t,
        scale: i32,
    ) {
        // Widening multiply-accumulate straight from i16: same exact integer
        // result as widening first and then multiplying by `scale`.
        let s = scale as i16;
        *aux_lo = vmlal_n_s16(*aux_lo, vget_low_s16(p16), s);
        *aux_hi = vmlal_n_s16(*aux_hi, vget_high_s16(p16), s);
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store(aux_lo: int32x4_t, aux_hi: int32x4_t) -> [i32; 8] {
        let mut out = [0i32; 8];
        unsafe {
            vst1q_s32(out.as_mut_ptr(), aux_lo);
            vst1q_s32(out.as_mut_ptr().add(4), aux_hi);
        }
        out
    }

    /// `sc[0..8] += dq * aux[0..8]` as two f32 vectors: exactly the scalar
    /// per-lane multiply-add, just without eight separate converts.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn accum8(sc: *mut f32, aux_lo: int32x4_t, aux_hi: int32x4_t, dq: f32) {
        unsafe {
            let dqv = vdupq_n_f32(dq);
            vst1q_f32(
                sc,
                vaddq_f32(vld1q_f32(sc), vmulq_f32(dqv, vcvtq_f32_s32(aux_lo))),
            );
            vst1q_f32(
                sc.add(4),
                vaddq_f32(vld1q_f32(sc.add(4)), vmulq_f32(dqv, vcvtq_f32_s32(aux_hi))),
            );
        }
    }

    /// Q6_K block: unpack the 6-bit weights into 16 groups of 16 and dot each
    /// group with the matching Q8_K quants, scaled by Q6_K's signed i8 scales.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn q6_k_terms(w: &[u8], q: &Q8K) -> ([i32; 8], f32) {
        unsafe {
            let wp = w.as_ptr();
            let qp = q.qs.as_ptr();
            let lo4 = vdupq_n_u8(0x0f);
            let hi2 = vdupq_n_u8(0x03);
            let bias = vdupq_n_s8(32);
            let mut aux_lo = vdupq_n_s32(0);
            let mut aux_hi = vdupq_n_s32(0);
            let mut aux_lo1 = vdupq_n_s32(0);
            let mut aux_hi1 = vdupq_n_s32(0);
            let mut aux_lo2 = vdupq_n_s32(0);
            let mut aux_hi2 = vdupq_n_s32(0);
            let mut aux_lo3 = vdupq_n_s32(0);
            let mut aux_hi3 = vdupq_n_s32(0);
            // Four accumulator sets break the serial vmlaq chain; integer adds
            // are exact, so folding them at the end gives the same lanes.
            macro_rules! group {
                ($j:expr, $lo:ident, $hi:ident, $av:expr) => {{
                    let j = $j;
                    let scale = *wp.add(192 + j) as i8 as i32;
                    let qv = vld1q_s8(qp.add(16 * j));
                    // lane l = a[l]*qs[l] + a[8+l]*qs[8+l]
                    let p16 = vmlal_s8(
                        vmull_s8(vget_low_s8($av), vget_low_s8(qv)),
                        vget_high_s8($av),
                        vget_high_s8(qv),
                    );
                    acc_scale(&mut $lo, &mut $hi, p16, scale);
                }};
            }
            // n selects the 128-value half, h the 16-byte chunk inside it.
            for n in 0..2usize {
                for h in 0..2usize {
                    let ql = vld1q_u8(wp.add(n * 64 + h * 16));
                    let ql2 = vld1q_u8(wp.add(n * 64 + 32 + h * 16));
                    let qh = vld1q_u8(wp.add(128 + n * 32 + h * 16));
                    let av = [
                        vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(ql, lo4),
                                vshlq_n_u8(vandq_u8(qh, hi2), 4),
                            )),
                            bias,
                        ),
                        vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(ql2, lo4),
                                vshlq_n_u8(vandq_u8(vshrq_n_u8(qh, 2), hi2), 4),
                            )),
                            bias,
                        ),
                        vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8(ql, 4),
                                vshlq_n_u8(vandq_u8(vshrq_n_u8(qh, 4), hi2), 4),
                            )),
                            bias,
                        ),
                        vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8(ql2, 4),
                                vshlq_n_u8(vandq_u8(vshrq_n_u8(qh, 6), hi2), 4),
                            )),
                            bias,
                        ),
                    ];
                    group!(8 * n + h, aux_lo, aux_hi, av[0]);
                    group!(8 * n + 2 + h, aux_lo1, aux_hi1, av[1]);
                    group!(8 * n + 4 + h, aux_lo2, aux_hi2, av[2]);
                    group!(8 * n + 6 + h, aux_lo3, aux_hi3, av[3]);
                }
            }
            (
                store(
                    vaddq_s32(vaddq_s32(aux_lo, aux_lo1), vaddq_s32(aux_lo2, aux_lo3)),
                    vaddq_s32(vaddq_s32(aux_hi, aux_hi1), vaddq_s32(aux_hi2, aux_hi3)),
                ),
                f16_at(w, 208) * q.d,
            )
        }
    }

    /// Q4_K/Q5_K integer part: 8 groups of 32 values, one 6-bit scale each.
    /// `a0`/`a1` are the two 16-byte halves of the group's 32 unpacked weights.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn acc_group(
        aux_lo: &mut int32x4_t,
        aux_hi: &mut int32x4_t,
        a0: uint8x16_t,
        a1: uint8x16_t,
        x0: int8x16_t,
        x1: int8x16_t,
        scale: i32,
    ) {
        unsafe {
            let w0 = vreinterpretq_s8_u8(a0);
            let w1 = vreinterpretq_s8_u8(a1);
            // Four 8-value sub-blocks fold into the same eight lanes.
            let mut p16 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
            p16 = vmlal_s8(p16, vget_high_s8(w0), vget_high_s8(x0));
            p16 = vmlal_s8(p16, vget_low_s8(w1), vget_low_s8(x1));
            p16 = vmlal_s8(p16, vget_high_s8(w1), vget_high_s8(x1));
            acc_scale(aux_lo, aux_hi, p16, scale);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn q4_k_terms(w: &[u8], q: &Q8K) -> ([i32; 8], i32, f32, f32) {
        unsafe {
            let wp = w.as_ptr();
            let qp = q.qs.as_ptr();
            let (scales, mins) = unpack_scales(&w[4..4 + K_SCALE_SIZE]);
            let sumi = bsum_min_term(q, &mins);
            let lo4 = vdupq_n_u8(0x0f);
            let mut aux_lo = vdupq_n_s32(0);
            let mut aux_hi = vdupq_n_s32(0);
            for j in 0..QK_K / 64 {
                let v0 = vld1q_u8(wp.add(16 + 32 * j));
                let v1 = vld1q_u8(wp.add(16 + 32 * j + 16));
                let x0 = vld1q_s8(qp.add(64 * j));
                let x1 = vld1q_s8(qp.add(64 * j + 16));
                acc_group(
                    &mut aux_lo,
                    &mut aux_hi,
                    vandq_u8(v0, lo4),
                    vandq_u8(v1, lo4),
                    x0,
                    x1,
                    scales[2 * j] as i32,
                );
                let x0 = vld1q_s8(qp.add(64 * j + 32));
                let x1 = vld1q_s8(qp.add(64 * j + 48));
                acc_group(
                    &mut aux_lo,
                    &mut aux_hi,
                    vshrq_n_u8(v0, 4),
                    vshrq_n_u8(v1, 4),
                    x0,
                    x1,
                    scales[2 * j + 1] as i32,
                );
            }
            (
                store(aux_lo, aux_hi),
                sumi,
                f16_at(w, 0) * q.d,
                f16_at(w, 2) * q.d,
            )
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn q5_k_terms(w: &[u8], q: &Q8K) -> ([i32; 8], i32, f32, f32) {
        unsafe {
            let wp = w.as_ptr();
            let qp = q.qs.as_ptr();
            let (scales, mins) = unpack_scales(&w[4..4 + K_SCALE_SIZE]);
            let sumi = bsum_min_term(q, &mins);
            let lo4 = vdupq_n_u8(0x0f);
            let sixteen = vdupq_n_u8(16);
            let mut aux_lo = vdupq_n_s32(0);
            let mut aux_hi = vdupq_n_s32(0);
            for j in 0..QK_K / 64 {
                let v0 = vld1q_u8(wp.add(48 + 32 * j));
                let v1 = vld1q_u8(wp.add(48 + 32 * j + 16));
                let h0 = vld1q_u8(wp.add(16));
                let h1 = vld1q_u8(wp.add(32));
                // group 2j: high bit (1 << 2j) of the 5th bit-plane
                let bit = vdupq_n_u8(1u8 << (2 * j));
                let a0 = vaddq_u8(vandq_u8(v0, lo4), vandq_u8(vtstq_u8(h0, bit), sixteen));
                let a1 = vaddq_u8(vandq_u8(v1, lo4), vandq_u8(vtstq_u8(h1, bit), sixteen));
                acc_group(
                    &mut aux_lo,
                    &mut aux_hi,
                    a0,
                    a1,
                    vld1q_s8(qp.add(64 * j)),
                    vld1q_s8(qp.add(64 * j + 16)),
                    scales[2 * j] as i32,
                );
                // group 2j+1
                let bit = vdupq_n_u8(1u8 << (2 * j + 1));
                let a0 = vaddq_u8(vshrq_n_u8(v0, 4), vandq_u8(vtstq_u8(h0, bit), sixteen));
                let a1 = vaddq_u8(vshrq_n_u8(v1, 4), vandq_u8(vtstq_u8(h1, bit), sixteen));
                acc_group(
                    &mut aux_lo,
                    &mut aux_hi,
                    a0,
                    a1,
                    vld1q_s8(qp.add(64 * j + 32)),
                    vld1q_s8(qp.add(64 * j + 48)),
                    scales[2 * j + 1] as i32,
                );
            }
            (
                store(aux_lo, aux_hi),
                sumi,
                f16_at(w, 0) * q.d,
                f16_at(w, 2) * q.d,
            )
        }
    }

    // Row loops live under the same `neon` feature so the per-block kernels
    // inline. The f32 lane accumulation keeps the scalar order exactly.

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn q4_k_row(w: &[u8], q: &[Q8K]) -> f32 {
        unsafe {
            let mut sums = [0f32; 8];
            let mut sumf = 0f32;
            for (i, qb) in q.iter().enumerate() {
                let (aux32, sumi, d, dmin) = q4_k_terms(&w[i * Q4_K_SIZE..], qb);
                for l in 0..8 {
                    sums[l] += d * aux32[l] as f32;
                }
                sumf -= dmin * sumi as f32;
            }
            for &s in &sums {
                sumf += s;
            }
            sumf
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn q5_k_row(w: &[u8], q: &[Q8K]) -> f32 {
        unsafe {
            let mut sums = [0f32; 8];
            let mut sumf = 0f32;
            for (i, qb) in q.iter().enumerate() {
                let (aux32, sumi, d, dmin) = q5_k_terms(&w[i * Q5_K_SIZE..], qb);
                for l in 0..8 {
                    sums[l] += d * aux32[l] as f32;
                }
                sumf -= dmin * sumi as f32;
            }
            for &s in &sums {
                sumf += s;
            }
            sumf
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn q6_k_row(w: &[u8], q: &[Q8K]) -> f32 {
        unsafe {
            let mut sums = [0f32; 8];
            for (i, qb) in q.iter().enumerate() {
                let (aux32, d) = q6_k_terms(&w[i * Q6_K_SIZE..], qb);
                for l in 0..8 {
                    sums[l] += d * aux32[l] as f32;
                }
            }
            let mut sumf = 0f32;
            for &s in &sums {
                sumf += s;
            }
            sumf
        }
    }

    // -- multi-token rows ---------------------------------------------------
    //
    // One weight row is unpacked once, then dotted against every token's Q8_K
    // block. Each token keeps the exact accumulation order of its single-token
    // kernel, so its result is bit-identical.

    /// Unpack one Q6_K block into `a` (weight-32, 256 i8).
    #[target_feature(enable = "neon")]
    unsafe fn q6_k_unpack(wp: *const u8, a: &mut [i8; QK_K]) {
        unsafe {
            let lo4 = vdupq_n_u8(0x0f);
            let hi2 = vdupq_n_u8(0x03);
            let bias = vdupq_n_s8(32);
            for nn in 0..2usize {
                for h in 0..2usize {
                    let ql = vld1q_u8(wp.add(nn * 64 + h * 16));
                    let ql2 = vld1q_u8(wp.add(nn * 64 + 32 + h * 16));
                    let qh = vld1q_u8(wp.add(128 + nn * 32 + h * 16));
                    let av = [
                        vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(ql, lo4),
                                vshlq_n_u8(vandq_u8(qh, hi2), 4),
                            )),
                            bias,
                        ),
                        vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(ql2, lo4),
                                vshlq_n_u8(vandq_u8(vshrq_n_u8(qh, 2), hi2), 4),
                            )),
                            bias,
                        ),
                        vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8(ql, 4),
                                vshlq_n_u8(vandq_u8(vshrq_n_u8(qh, 4), hi2), 4),
                            )),
                            bias,
                        ),
                        vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8(ql2, 4),
                                vshlq_n_u8(vandq_u8(vshrq_n_u8(qh, 6), hi2), 4),
                            )),
                            bias,
                        ),
                    ];
                    for (p, &avp) in av.iter().enumerate() {
                        let j = 8 * nn + 2 * p + h;
                        vst1q_s8(a.as_mut_ptr().add(16 * j), avp);
                    }
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn q6_k_row_multi(
        w: &[u8],
        q: &[Q8K],
        n: usize,
        out: &mut [f32],
        scratch: &mut [f32],
    ) {
        unsafe {
            let nb = q.len() / n;
            scratch[..n * 8].fill(0.0);
            let mut a = [0i8; QK_K];
            for i in 0..nb {
                let wp = w.as_ptr().add(i * Q6_K_SIZE);
                q6_k_unpack(wp, &mut a);
                let d = f16_at(w, i * Q6_K_SIZE + 208);
                for ti in 0..n {
                    let qb = &q[ti * nb + i];
                    // Four independent accumulator sets, named so the j order is
                    // static: integer adds are exact, so any j-to-set assignment
                    // gives the same eight lanes.
                    let mut lo0 = vdupq_n_s32(0);
                    let mut hi0 = vdupq_n_s32(0);
                    let mut lo1 = vdupq_n_s32(0);
                    let mut hi1 = vdupq_n_s32(0);
                    let mut lo2 = vdupq_n_s32(0);
                    let mut hi2 = vdupq_n_s32(0);
                    let mut lo3 = vdupq_n_s32(0);
                    let mut hi3 = vdupq_n_s32(0);
                    macro_rules! dot {
                        ($j:expr, $lo:ident, $hi:ident) => {{
                            let a16 = vld1q_s8(a.as_ptr().add(16 * $j));
                            let qv = vld1q_s8(qb.qs.as_ptr().add(16 * $j));
                            let p16 = vmlal_s8(
                                vmull_s8(vget_low_s8(a16), vget_low_s8(qv)),
                                vget_high_s8(a16),
                                vget_high_s8(qv),
                            );
                            acc_scale(&mut $lo, &mut $hi, p16, *wp.add(192 + $j) as i8 as i32);
                        }};
                    }
                    dot!(0, lo0, hi0);
                    dot!(1, lo0, hi0);
                    dot!(2, lo1, hi1);
                    dot!(3, lo1, hi1);
                    dot!(4, lo2, hi2);
                    dot!(5, lo2, hi2);
                    dot!(6, lo3, hi3);
                    dot!(7, lo3, hi3);
                    dot!(8, lo0, hi0);
                    dot!(9, lo0, hi0);
                    dot!(10, lo1, hi1);
                    dot!(11, lo1, hi1);
                    dot!(12, lo2, hi2);
                    dot!(13, lo2, hi2);
                    dot!(14, lo3, hi3);
                    dot!(15, lo3, hi3);
                    let alo = vaddq_s32(vaddq_s32(lo0, lo1), vaddq_s32(lo2, lo3));
                    let ahi = vaddq_s32(vaddq_s32(hi0, hi1), vaddq_s32(hi2, hi3));
                    accum8(scratch.as_mut_ptr().add(ti * 8), alo, ahi, d * qb.d);
                }
            }
            for ti in 0..n {
                let mut sumf = 0.0f32;
                for l in 0..8 {
                    sumf += scratch[ti * 8 + l];
                }
                out[ti] = sumf;
            }
        }
    }

    /// i8mm support for [`q6_k_tile8`].
    #[inline]
    pub(super) fn i8mm_available() -> bool {
        std::arch::is_aarch64_feature_detected!("i8mm")
    }

    /// SMMLA wrapper (the `vmmlaq_s32` intrinsic is nightly-gated).
    #[inline(always)]
    unsafe fn smmla(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        unsafe {
            std::arch::asm!(
                ".arch_extension i8mm",
                "smmla {acc}.4s, {a}.16b, {b}.16b",
                a = in(vreg) a,
                b = in(vreg) b,
                acc = inout(vreg) acc,
            );
        }
        acc
    }

    /// Eight Q6_K rows against `n` tokens (a multiple of 8) as 8x8 SMMLA
    /// tiles; `out` is row-major `[8][n]` and must be zeroed by the caller.
    ///
    /// The integer products and their sums are exact. The f32 tail is one
    /// `d * qd * total` per block and output, where [`q6_k_row_multi`] splits
    /// the block into eight per-residue lanes and multiplies each by `d * qd`
    /// before summing - so the outputs are close but not bit-identical.
    pub(super) unsafe fn q6_k_tile8(w: &[u8], q: &[Q8K], n: usize, out: &mut [f32]) {
        unsafe {
            let nb = q.len() / n;
            let rb = nb * Q6_K_SIZE;
            let mut wi = [[0i8; QK_K]; 8];
            for bi in 0..nb {
                for (r, row) in wi.iter_mut().enumerate() {
                    q6_k_unpack(w.as_ptr().add(r * rb + bi * Q6_K_SIZE), row);
                }
                let d: [f32; 8] = std::array::from_fn(|r| f16_at(w, r * rb + bi * Q6_K_SIZE + 208));
                for tt in 0..n / 8 {
                    // Column addresses of this (bi, tt) step, resolved once
                    // instead of a multiply per 8-byte load.
                    let qp: [*const i8; 8] =
                        std::array::from_fn(|t| q[(tt * 8 + t) * nb + bi].qs.as_ptr());
                    let scp: [*const u8; 8] =
                        std::array::from_fn(|r| w.as_ptr().add(r * rb + bi * Q6_K_SIZE + 192));
                    let qd: [f32; 8] = std::array::from_fn(|t| q[(tt * 8 + t) * nb + bi].d);
                    let mut acc = [vdupq_n_s32(0); 16];
                    for grp in 0..16 {
                        let mut tile = [vdupq_n_s32(0); 16];
                        for half in 0..2 {
                            let k0 = grp * 16 + half * 8;
                            let ap: [int8x16_t; 4] = std::array::from_fn(|tp| {
                                vcombine_s8(
                                    vld1_s8(qp[2 * tp].add(k0)),
                                    vld1_s8(qp[2 * tp + 1].add(k0)),
                                )
                            });
                            let bp: [int8x16_t; 4] = std::array::from_fn(|rp| {
                                vcombine_s8(
                                    vld1_s8(wi[2 * rp].as_ptr().add(k0)),
                                    vld1_s8(wi[2 * rp + 1].as_ptr().add(k0)),
                                )
                            });
                            tile[0] = smmla(tile[0], ap[0], bp[0]);
                            tile[1] = smmla(tile[1], ap[1], bp[0]);
                            tile[2] = smmla(tile[2], ap[2], bp[0]);
                            tile[3] = smmla(tile[3], ap[3], bp[0]);
                            tile[4] = smmla(tile[4], ap[0], bp[1]);
                            tile[5] = smmla(tile[5], ap[1], bp[1]);
                            tile[6] = smmla(tile[6], ap[2], bp[1]);
                            tile[7] = smmla(tile[7], ap[3], bp[1]);
                            tile[8] = smmla(tile[8], ap[0], bp[2]);
                            tile[9] = smmla(tile[9], ap[1], bp[2]);
                            tile[10] = smmla(tile[10], ap[2], bp[2]);
                            tile[11] = smmla(tile[11], ap[3], bp[2]);
                            tile[12] = smmla(tile[12], ap[0], bp[3]);
                            tile[13] = smmla(tile[13], ap[1], bp[3]);
                            tile[14] = smmla(tile[14], ap[2], bp[3]);
                            tile[15] = smmla(tile[15], ap[3], bp[3]);
                        }
                        let scv: [int32x4_t; 4] = std::array::from_fn(|rp| {
                            let s0 = *scp[2 * rp].add(grp) as i8 as i32;
                            let s1 = *scp[2 * rp + 1].add(grp) as i8 as i32;
                            vld1q_s32([s0, s1, s0, s1].as_ptr())
                        });
                        acc[0] = vmlaq_s32(acc[0], tile[0], scv[0]);
                        acc[1] = vmlaq_s32(acc[1], tile[1], scv[0]);
                        acc[2] = vmlaq_s32(acc[2], tile[2], scv[0]);
                        acc[3] = vmlaq_s32(acc[3], tile[3], scv[0]);
                        acc[4] = vmlaq_s32(acc[4], tile[4], scv[1]);
                        acc[5] = vmlaq_s32(acc[5], tile[5], scv[1]);
                        acc[6] = vmlaq_s32(acc[6], tile[6], scv[1]);
                        acc[7] = vmlaq_s32(acc[7], tile[7], scv[1]);
                        acc[8] = vmlaq_s32(acc[8], tile[8], scv[2]);
                        acc[9] = vmlaq_s32(acc[9], tile[9], scv[2]);
                        acc[10] = vmlaq_s32(acc[10], tile[10], scv[2]);
                        acc[11] = vmlaq_s32(acc[11], tile[11], scv[2]);
                        acc[12] = vmlaq_s32(acc[12], tile[12], scv[3]);
                        acc[13] = vmlaq_s32(acc[13], tile[13], scv[3]);
                        acc[14] = vmlaq_s32(acc[14], tile[14], scv[3]);
                        acc[15] = vmlaq_s32(acc[15], tile[15], scv[3]);
                    }
                    for rp in 0..4 {
                        for tp in 0..4 {
                            let mut lanes = [0i32; 4];
                            vst1q_s32(lanes.as_mut_ptr(), acc[rp * 4 + tp]);
                            for (l, &v) in lanes.iter().enumerate() {
                                let r = 2 * rp + l % 2;
                                let t = tt * 8 + 2 * tp + l / 2;
                                let dq =
                                    f16_at(w, r * rb + bi * Q6_K_SIZE + 208) * q[t * nb + bi].d;
                                *out.get_unchecked_mut(r * n + t) += dq * v as f32;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Unpack one Q4_K block's 4-bit weights (8 groups of 32, `a[g]`) and
    /// scales/mins.
    #[target_feature(enable = "neon")]
    unsafe fn q4_k_unpack(
        wp: *const u8,
        a: &mut [u8; QK_K],
        scales: &mut [u8; 16],
        mins: &mut [u8; 8],
    ) {
        unsafe {
            let (sc, mn) = unpack_scales(std::slice::from_raw_parts(wp.add(4), K_SCALE_SIZE));
            *scales = sc;
            *mins = mn;
            let lo4 = vdupq_n_u8(0x0f);
            for j in 0..4usize {
                let v0 = vld1q_u8(wp.add(16 + 32 * j));
                let v1 = vld1q_u8(wp.add(16 + 32 * j + 16));
                vst1q_u8(a.as_mut_ptr().add((2 * j) * 32), vandq_u8(v0, lo4));
                vst1q_u8(a.as_mut_ptr().add((2 * j) * 32 + 16), vandq_u8(v1, lo4));
                vst1q_u8(a.as_mut_ptr().add((2 * j + 1) * 32), vshrq_n_u8(v0, 4));
                vst1q_u8(a.as_mut_ptr().add((2 * j + 1) * 32 + 16), vshrq_n_u8(v1, 4));
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn q4_k_row_multi(
        w: &[u8],
        q: &[Q8K],
        n: usize,
        out: &mut [f32],
        scratch: &mut [f32],
    ) {
        unsafe {
            let nb = q.len() / n;
            scratch[..n * 8].fill(0.0);
            out[..n].fill(0.0);
            let mut a = [0u8; QK_K];
            let mut scales = [0u8; 16];
            let mut mins = [0u8; 8];
            for i in 0..nb {
                let wp = w.as_ptr().add(i * Q4_K_SIZE);
                q4_k_unpack(wp, &mut a, &mut scales, &mut mins);
                let d = f16_at(w, i * Q4_K_SIZE);
                let dmin = f16_at(w, i * Q4_K_SIZE + 2);
                for ti in 0..n {
                    let qb = &q[ti * nb + i];
                    let sumi = bsum_min_term(qb, &mins);
                    let mut aux_lo = vdupq_n_s32(0);
                    let mut aux_hi = vdupq_n_s32(0);
                    let mut aux_lo1 = vdupq_n_s32(0);
                    let mut aux_hi1 = vdupq_n_s32(0);
                    // Two chains over the eight groups halve the dependency
                    // depth; integer adds are exact, so the lanes are unchanged.
                    for t in 0..4usize {
                        let off = 64 * t;
                        acc_group(
                            &mut aux_lo,
                            &mut aux_hi,
                            vld1q_u8(a.as_ptr().add(off)),
                            vld1q_u8(a.as_ptr().add(off + 16)),
                            vld1q_s8(qb.qs.as_ptr().add(off)),
                            vld1q_s8(qb.qs.as_ptr().add(off + 16)),
                            scales[2 * t] as i32,
                        );
                        acc_group(
                            &mut aux_lo1,
                            &mut aux_hi1,
                            vld1q_u8(a.as_ptr().add(off + 32)),
                            vld1q_u8(a.as_ptr().add(off + 48)),
                            vld1q_s8(qb.qs.as_ptr().add(off + 32)),
                            vld1q_s8(qb.qs.as_ptr().add(off + 48)),
                            scales[2 * t + 1] as i32,
                        );
                    }
                    accum8(
                        scratch.as_mut_ptr().add(ti * 8),
                        vaddq_s32(aux_lo, aux_lo1),
                        vaddq_s32(aux_hi, aux_hi1),
                        d * qb.d,
                    );
                    out[ti] -= dmin * qb.d * sumi as f32;
                }
            }
            for ti in 0..n {
                for l in 0..8 {
                    out[ti] += scratch[ti * 8 + l];
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn q5_k_row_multi(
        w: &[u8],
        q: &[Q8K],
        n: usize,
        out: &mut [f32],
        scratch: &mut [f32],
    ) {
        unsafe {
            let nb = q.len() / n;
            scratch[..n * 8].fill(0.0);
            out[..n].fill(0.0);
            let lo4 = vdupq_n_u8(0x0f);
            let sixteen = vdupq_n_u8(16);
            let mut a = [0u8; QK_K];
            for i in 0..nb {
                let wp = w.as_ptr().add(i * Q5_K_SIZE);
                let (scales, mins) =
                    unpack_scales(std::slice::from_raw_parts(wp.add(4), K_SCALE_SIZE));
                let h0 = vld1q_u8(wp.add(16));
                let h1 = vld1q_u8(wp.add(32));
                for j in 0..4usize {
                    let v0 = vld1q_u8(wp.add(48 + 32 * j));
                    let v1 = vld1q_u8(wp.add(48 + 32 * j + 16));
                    let bit = vdupq_n_u8(1u8 << (2 * j));
                    let a0 = vaddq_u8(vandq_u8(v0, lo4), vandq_u8(vtstq_u8(h0, bit), sixteen));
                    let a1 = vaddq_u8(vandq_u8(v1, lo4), vandq_u8(vtstq_u8(h1, bit), sixteen));
                    vst1q_u8(a.as_mut_ptr().add((2 * j) * 32), a0);
                    vst1q_u8(a.as_mut_ptr().add((2 * j) * 32 + 16), a1);
                    let bit = vdupq_n_u8(1u8 << (2 * j + 1));
                    let a0 = vaddq_u8(vshrq_n_u8(v0, 4), vandq_u8(vtstq_u8(h0, bit), sixteen));
                    let a1 = vaddq_u8(vshrq_n_u8(v1, 4), vandq_u8(vtstq_u8(h1, bit), sixteen));
                    vst1q_u8(a.as_mut_ptr().add((2 * j + 1) * 32), a0);
                    vst1q_u8(a.as_mut_ptr().add((2 * j + 1) * 32 + 16), a1);
                }
                let d = f16_at(w, i * Q5_K_SIZE);
                let dmin = f16_at(w, i * Q5_K_SIZE + 2);
                for ti in 0..n {
                    let qb = &q[ti * nb + i];
                    let sumi = bsum_min_term(qb, &mins);
                    let mut aux_lo = vdupq_n_s32(0);
                    let mut aux_hi = vdupq_n_s32(0);
                    let mut aux_lo1 = vdupq_n_s32(0);
                    let mut aux_hi1 = vdupq_n_s32(0);
                    // Two chains over the eight groups halve the dependency
                    // depth; integer adds are exact, so the lanes are unchanged.
                    for t in 0..4usize {
                        let off = 64 * t;
                        acc_group(
                            &mut aux_lo,
                            &mut aux_hi,
                            vld1q_u8(a.as_ptr().add(off)),
                            vld1q_u8(a.as_ptr().add(off + 16)),
                            vld1q_s8(qb.qs.as_ptr().add(off)),
                            vld1q_s8(qb.qs.as_ptr().add(off + 16)),
                            scales[2 * t] as i32,
                        );
                        acc_group(
                            &mut aux_lo1,
                            &mut aux_hi1,
                            vld1q_u8(a.as_ptr().add(off + 32)),
                            vld1q_u8(a.as_ptr().add(off + 48)),
                            vld1q_s8(qb.qs.as_ptr().add(off + 32)),
                            vld1q_s8(qb.qs.as_ptr().add(off + 48)),
                            scales[2 * t + 1] as i32,
                        );
                    }
                    accum8(
                        scratch.as_mut_ptr().add(ti * 8),
                        vaddq_s32(aux_lo, aux_lo1),
                        vaddq_s32(aux_hi, aux_hi1),
                        d * qb.d,
                    );
                    out[ti] -= dmin * qb.d * sumi as f32;
                }
            }
            for ti in 0..n {
                for l in 0..8 {
                    out[ti] += scratch[ti * 8 + l];
                }
            }
        }
    }

    /// Unpack one Q5_K block to `a` (0..31 per element) with its 8 sub-block
    /// scales and mins.
    unsafe fn q5_k_unpack(
        wp: *const u8,
        a: &mut [i8; QK_K],
        scales: &mut [u8; 8],
        mins: &mut [u8; 8],
    ) {
        unsafe {
            let (sc, mn) = unpack_scales(std::slice::from_raw_parts(wp.add(4), K_SCALE_SIZE));
            scales.copy_from_slice(&sc[..8]);
            *mins = mn;
            let lo4 = vdupq_n_u8(0x0f);
            let sixteen = vdupq_n_u8(16);
            let h0 = vld1q_u8(wp.add(16));
            let h1 = vld1q_u8(wp.add(32));
            for j in 0..4usize {
                let v0 = vld1q_u8(wp.add(48 + 32 * j));
                let v1 = vld1q_u8(wp.add(48 + 32 * j + 16));
                let bit = vdupq_n_u8(1u8 << (2 * j));
                let a0 = vaddq_u8(vandq_u8(v0, lo4), vandq_u8(vtstq_u8(h0, bit), sixteen));
                let a1 = vaddq_u8(vandq_u8(v1, lo4), vandq_u8(vtstq_u8(h1, bit), sixteen));
                vst1q_s8(a.as_mut_ptr().add((2 * j) * 32), vreinterpretq_s8_u8(a0));
                vst1q_s8(
                    a.as_mut_ptr().add((2 * j) * 32 + 16),
                    vreinterpretq_s8_u8(a1),
                );
                let bit = vdupq_n_u8(1u8 << (2 * j + 1));
                let a0 = vaddq_u8(vshrq_n_u8(v0, 4), vandq_u8(vtstq_u8(h0, bit), sixteen));
                let a1 = vaddq_u8(vshrq_n_u8(v1, 4), vandq_u8(vtstq_u8(h1, bit), sixteen));
                vst1q_s8(
                    a.as_mut_ptr().add((2 * j + 1) * 32),
                    vreinterpretq_s8_u8(a0),
                );
                vst1q_s8(
                    a.as_mut_ptr().add((2 * j + 1) * 32 + 16),
                    vreinterpretq_s8_u8(a1),
                );
            }
        }
    }

    /// Eight Q5_K rows against `n` tokens (a multiple of 8) as 8x8 SMMLA
    /// tiles; `out` is row-major `[8][n]`, zeroed by the caller.
    ///
    /// The integer main dot is exact; the f32 tail is one `d * qd * total`
    /// per block and output (the row kernel splits it into eight per-residue
    /// lanes), and the `-dmin * qd * sum(mins * bsums)` term is the same
    /// expression as the row kernel's.
    pub(super) unsafe fn q5_k_tile8(w: &[u8], q: &[Q8K], n: usize, out: &mut [f32]) {
        unsafe {
            let nb = q.len() / n;
            let rb = nb * Q5_K_SIZE;
            let mut wi = [[0i8; QK_K]; 8];
            let mut scales = [[0u8; 8]; 8];
            let mut mins = [[0u8; 8]; 8];
            for bi in 0..nb {
                for r in 0..8 {
                    q5_k_unpack(
                        w.as_ptr().add(r * rb + bi * Q5_K_SIZE),
                        &mut wi[r],
                        &mut scales[r],
                        &mut mins[r],
                    );
                }
                let d: [f32; 8] = std::array::from_fn(|r| f16_at(w, r * rb + bi * Q5_K_SIZE));
                let dmin: [f32; 8] =
                    std::array::from_fn(|r| f16_at(w, r * rb + bi * Q5_K_SIZE + 2));
                for tt in 0..n / 8 {
                    // The 8 token blocks and the row scale bytes of this
                    // (bi, tt) step are column addresses: resolve them once
                    // instead of a multiply per 8-byte load.
                    let qp: [*const i8; 8] =
                        std::array::from_fn(|t| q[(tt * 8 + t) * nb + bi].qs.as_ptr());
                    let qd: [f32; 8] = std::array::from_fn(|t| q[(tt * 8 + t) * nb + bi].d);
                    let mut acc = [vdupq_n_s32(0); 16];
                    for sg in 0..8 {
                        let mut tile = [vdupq_n_s32(0); 16];
                        for chunk in 0..4 {
                            let k0 = sg * 32 + chunk * 8;
                            let ap: [int8x16_t; 4] = std::array::from_fn(|tp| {
                                vcombine_s8(
                                    vld1_s8(qp[2 * tp].add(k0)),
                                    vld1_s8(qp[2 * tp + 1].add(k0)),
                                )
                            });
                            let bp: [int8x16_t; 4] = std::array::from_fn(|rp| {
                                vcombine_s8(
                                    vld1_s8(wi[2 * rp].as_ptr().add(k0)),
                                    vld1_s8(wi[2 * rp + 1].as_ptr().add(k0)),
                                )
                            });
                            tile[0] = smmla(tile[0], ap[0], bp[0]);
                            tile[1] = smmla(tile[1], ap[1], bp[0]);
                            tile[2] = smmla(tile[2], ap[2], bp[0]);
                            tile[3] = smmla(tile[3], ap[3], bp[0]);
                            tile[4] = smmla(tile[4], ap[0], bp[1]);
                            tile[5] = smmla(tile[5], ap[1], bp[1]);
                            tile[6] = smmla(tile[6], ap[2], bp[1]);
                            tile[7] = smmla(tile[7], ap[3], bp[1]);
                            tile[8] = smmla(tile[8], ap[0], bp[2]);
                            tile[9] = smmla(tile[9], ap[1], bp[2]);
                            tile[10] = smmla(tile[10], ap[2], bp[2]);
                            tile[11] = smmla(tile[11], ap[3], bp[2]);
                            tile[12] = smmla(tile[12], ap[0], bp[3]);
                            tile[13] = smmla(tile[13], ap[1], bp[3]);
                            tile[14] = smmla(tile[14], ap[2], bp[3]);
                            tile[15] = smmla(tile[15], ap[3], bp[3]);
                        }
                        let scv: [int32x4_t; 4] = std::array::from_fn(|rp| {
                            let s0 = scales[2 * rp][sg] as i32;
                            let s1 = scales[2 * rp + 1][sg] as i32;
                            vld1q_s32([s0, s1, s0, s1].as_ptr())
                        });
                        acc[0] = vmlaq_s32(acc[0], tile[0], scv[0]);
                        acc[1] = vmlaq_s32(acc[1], tile[1], scv[0]);
                        acc[2] = vmlaq_s32(acc[2], tile[2], scv[0]);
                        acc[3] = vmlaq_s32(acc[3], tile[3], scv[0]);
                        acc[4] = vmlaq_s32(acc[4], tile[4], scv[1]);
                        acc[5] = vmlaq_s32(acc[5], tile[5], scv[1]);
                        acc[6] = vmlaq_s32(acc[6], tile[6], scv[1]);
                        acc[7] = vmlaq_s32(acc[7], tile[7], scv[1]);
                        acc[8] = vmlaq_s32(acc[8], tile[8], scv[2]);
                        acc[9] = vmlaq_s32(acc[9], tile[9], scv[2]);
                        acc[10] = vmlaq_s32(acc[10], tile[10], scv[2]);
                        acc[11] = vmlaq_s32(acc[11], tile[11], scv[2]);
                        acc[12] = vmlaq_s32(acc[12], tile[12], scv[3]);
                        acc[13] = vmlaq_s32(acc[13], tile[13], scv[3]);
                        acc[14] = vmlaq_s32(acc[14], tile[14], scv[3]);
                        acc[15] = vmlaq_s32(acc[15], tile[15], scv[3]);
                    }
                    // Min term: sum(mins[r] * bsum) per row and token, once.
                    let bt: [[i32; 8]; 8] = std::array::from_fn(|t| {
                        let qb = &q[(tt * 8 + t) * nb + bi];
                        std::array::from_fn(|g| (qb.bsums[2 * g] + qb.bsums[2 * g + 1]) as i32)
                    });
                    for rp in 0..4 {
                        for tp in 0..4 {
                            let mut lanes = [0i32; 4];
                            vst1q_s32(lanes.as_mut_ptr(), acc[rp * 4 + tp]);
                            for (l, &v) in lanes.iter().enumerate() {
                                let r = 2 * rp + l % 2;
                                let tl = 2 * tp + l / 2;
                                let t = tt * 8 + tl;
                                let sumi: i32 = mins[r]
                                    .iter()
                                    .zip(&bt[tl])
                                    .map(|(&m, &b)| m as i32 * b)
                                    .sum();
                                *out.get_unchecked_mut(r * n + t) +=
                                    d[r] * qd[tl] * v as f32 - dmin[r] * qd[tl] * sumi as f32;
                            }
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn q5_k_row_multi_vdot(w: &[u8], q: &[Q8K], n: usize, out: &mut [f32]) {
        unsafe {
            let nb = q.len() / n;
            out[..n].fill(0.0);
            let lo4 = vdupq_n_u8(0x0f);
            let sixteen = vdupq_n_u8(16);
            let zero = vdupq_n_s32(0);
            let mut a = [0i8; QK_K];
            for i in 0..nb {
                let wp = w.as_ptr().add(i * Q5_K_SIZE);
                let (scales, mins) =
                    unpack_scales(std::slice::from_raw_parts(wp.add(4), K_SCALE_SIZE));
                let h0 = vld1q_u8(wp.add(16));
                let h1 = vld1q_u8(wp.add(32));
                for j in 0..4usize {
                    let v0 = vld1q_u8(wp.add(48 + 32 * j));
                    let v1 = vld1q_u8(wp.add(48 + 32 * j + 16));
                    let bit = vdupq_n_u8(1u8 << (2 * j));
                    let a0 = vaddq_u8(vandq_u8(v0, lo4), vandq_u8(vtstq_u8(h0, bit), sixteen));
                    let a1 = vaddq_u8(vandq_u8(v1, lo4), vandq_u8(vtstq_u8(h1, bit), sixteen));
                    vst1q_s8(a.as_mut_ptr().add(64 * j), vreinterpretq_s8_u8(a0));
                    vst1q_s8(a.as_mut_ptr().add(64 * j + 16), vreinterpretq_s8_u8(a1));
                    let bit = vdupq_n_u8(1u8 << (2 * j + 1));
                    let a0 = vaddq_u8(vshrq_n_u8(v0, 4), vandq_u8(vtstq_u8(h0, bit), sixteen));
                    let a1 = vaddq_u8(vshrq_n_u8(v1, 4), vandq_u8(vtstq_u8(h1, bit), sixteen));
                    vst1q_s8(a.as_mut_ptr().add(64 * j + 32), vreinterpretq_s8_u8(a0));
                    vst1q_s8(a.as_mut_ptr().add(64 * j + 48), vreinterpretq_s8_u8(a1));
                }
                let d = f16_at(w, i * Q5_K_SIZE);
                let dmin = f16_at(w, i * Q5_K_SIZE + 2);
                for ti in 0..n {
                    let qb = &q[ti * nb + i];
                    let dx = qb.d;
                    // The 6-bit scales are small integers, so weight them in
                    // exact i32 lanes (two chains for ILP) and convert once.
                    let mut l0 = vdupq_n_s32(0);
                    let mut l1 = vdupq_n_s32(0);
                    let mut sumi = 0i32;
                    for s in 0..8usize {
                        let av0 = vld1q_s8(a.as_ptr().add(32 * s));
                        let av1 = vld1q_s8(a.as_ptr().add(32 * s + 16));
                        let x0 = vld1q_s8(qb.qs.as_ptr().add(32 * s));
                        let x1 = vld1q_s8(qb.qs.as_ptr().add(32 * s + 16));
                        let is = vaddq_s32(vdotq_s32(zero, av0, x0), vdotq_s32(zero, av1, x1));
                        if s % 2 == 0 {
                            l0 = vmlaq_n_s32(l0, is, scales[s] as i32);
                        } else {
                            l1 = vmlaq_n_s32(l1, is, scales[s] as i32);
                        }
                        sumi +=
                            (qb.bsums[2 * s] as i32 + qb.bsums[2 * s + 1] as i32) * mins[s] as i32;
                    }
                    let lanes = vaddq_s32(l0, l1);
                    out[ti] += vaddvq_f32(vcvtq_f32_s32(lanes)) * (d * dx);
                    out[ti] -= dmin * dx * sumi as f32;
                }
            }
        }
    }
}

/// Q6_K (256 weights) × Q8_K (256 activations), one K-block.
///
/// `w` must hold at least 210 raw ggml block bytes (212-byte padded rows are
/// accepted; the two trailing bytes are ignored).
pub fn dot_q6_k_q8_k(w: &[u8], q: &Q8K) -> Result<f32> {
    if w.len() < Q6_K_SIZE {
        bail!("Q6_K block needs {} bytes, got {}", Q6_K_SIZE, w.len());
    }
    let (aux32, d) = q6_k_terms_impl(w, q);
    let mut sumf = 0.0f32;
    for &v in &aux32 {
        sumf += d * v as f32;
    }
    Ok(sumf)
}

/// A whole Q6_K row against its Q8_K blocks, with ggml's eight f32 lane
/// accumulators kept across blocks (and reduced only at the end).
pub fn dot_q6_k_q8_k_row(w: &[u8], q: &[Q8K]) -> Result<f32> {
    if w.len() < q.len() * Q6_K_SIZE {
        bail!(
            "Q6_K row needs {} bytes, got {}",
            q.len() * Q6_K_SIZE,
            w.len()
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64.
        Ok(unsafe { neon::q6_k_row(w, q) })
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut sums = [0f32; 8];
        for (i, qb) in q.iter().enumerate() {
            let (aux32, d) = q6_k_terms(&w[i * Q6_K_SIZE..], qb);
            for l in 0..8 {
                sums[l] += d * aux32[l] as f32;
            }
        }
        let mut sumf = 0.0f32;
        for &s in &sums {
            sumf += s;
        }
        Ok(sumf)
    }
}

/// Multi-token Q6_K row: one weight row dotted against `n` activation columns.
///
/// `q` holds `n` token-major runs of `nb` blocks; `out[ti]` is bit-identical to
/// [`dot_q6_k_q8_k_row`] on token `ti`'s blocks. `scratch` needs `8 * n` floats.
pub fn dot_q6_k_q8_k_row_multi(
    w: &[u8],
    q: &[Q8K],
    n: usize,
    out: &mut [f32],
    scratch: &mut [f32],
) -> Result<()> {
    ensure_multi(w, q, n, out, scratch, Q6_K_SIZE, "Q6_K")?;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64.
        unsafe { neon::q6_k_row_multi(w, q, n, out, scratch) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = scratch;
        let nb = q.len() / n;
        for ti in 0..n {
            out[ti] = dot_q6_k_q8_k_row(w, &q[ti * nb..(ti + 1) * nb])?;
        }
    }
    Ok(())
}

/// Whether the SMMLA tile is used for the packed Q8_K dense rows
/// (`NEMO_SMMLA=1`, an approximate opt-in stage).
pub fn smmla_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NEMO_SMMLA").as_deref() == Ok("1"))
}

/// Eight Q6_K rows against `n` tokens (a multiple of 8) through an i8mm
/// SMMLA tile; `out` is row-major `[8][n]`.
///
/// Approximate: the integer sums are exact but the f32 tail is grouped per
/// block instead of per eight k-residue lanes. Falls back to the per-row
/// kernel off aarch64 or without i8mm.
pub fn dot_q6_k_q8_k_tile8(w: &[u8], q: &[Q8K], n: usize, out: &mut [f32]) -> Result<()> {
    if n == 0 || n % 8 != 0 || !q.len().is_multiple_of(n) || out.len() < 8 * n {
        bail!("bad Q6_K tile shape");
    }
    let nb = q.len() / n;
    if w.len() < 8 * nb * Q6_K_SIZE {
        bail!(
            "Q6_K tile needs {} bytes, got {}",
            8 * nb * Q6_K_SIZE,
            w.len()
        );
    }
    out[..8 * n].fill(0.0);
    #[cfg(target_arch = "aarch64")]
    {
        if neon::i8mm_available() {
            // SAFETY: i8mm was detected and the shapes were checked above.
            unsafe { neon::q6_k_tile8(w, q, n, out) };
            return Ok(());
        }
    }
    let mut scratch = vec![0.0f32; 8 * n];
    let mut row = vec![0.0f32; n];
    for r in 0..8 {
        dot_q6_k_q8_k_row_multi(&w[r * nb * Q6_K_SIZE..], q, n, &mut row, &mut scratch)?;
        for (t, &v) in row.iter().enumerate() {
            out[r * n + t] = v;
        }
    }
    Ok(())
}

/// Eight Q5_K rows against `n` tokens (a multiple of 8) through an i8mm
/// SMMLA tile; `out` is row-major `[8][n]`.
///
/// Approximate: the integer main dot is exact but the f32 tail is grouped per
/// block instead of per eight k-residue lanes. Falls back to the per-row
/// kernel off aarch64 or without i8mm.
pub fn dot_q5_k_q8_k_tile8(w: &[u8], q: &[Q8K], n: usize, out: &mut [f32]) -> Result<()> {
    if n == 0 || n % 8 != 0 || !q.len().is_multiple_of(n) || out.len() < 8 * n {
        bail!("bad Q5_K tile shape");
    }
    let nb = q.len() / n;
    if w.len() < 8 * nb * Q5_K_SIZE {
        bail!(
            "Q5_K tile needs {} bytes, got {}",
            8 * nb * Q5_K_SIZE,
            w.len()
        );
    }
    out[..8 * n].fill(0.0);
    #[cfg(target_arch = "aarch64")]
    {
        if neon::i8mm_available() {
            // SAFETY: i8mm was detected and the shapes were checked above.
            unsafe { neon::q5_k_tile8(w, q, n, out) };
            return Ok(());
        }
    }
    let mut scratch = vec![0.0f32; 8 * n];
    let mut row = vec![0.0f32; n];
    for r in 0..8 {
        dot_q5_k_q8_k_row_multi(&w[r * nb * Q5_K_SIZE..], q, n, &mut row, &mut scratch)?;
        for (t, &v) in row.iter().enumerate() {
            out[r * n + t] = v;
        }
    }
    Ok(())
}

/// Multi-token Q4_K row; see [`dot_q6_k_q8_k_row_multi`].
pub fn dot_q4_k_q8_k_row_multi(
    w: &[u8],
    q: &[Q8K],
    n: usize,
    out: &mut [f32],
    scratch: &mut [f32],
) -> Result<()> {
    ensure_multi(w, q, n, out, scratch, Q4_K_SIZE, "Q4_K")?;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64.
        unsafe { neon::q4_k_row_multi(w, q, n, out, scratch) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = scratch;
        let nb = q.len() / n;
        for ti in 0..n {
            out[ti] = dot_q4_k_q8_k_row(w, &q[ti * nb..(ti + 1) * nb])?;
        }
    }
    Ok(())
}

/// Multi-token Q5_K row; see [`dot_q6_k_q8_k_row_multi`].
pub fn dot_q5_k_q8_k_row_multi(
    w: &[u8],
    q: &[Q8K],
    n: usize,
    out: &mut [f32],
    scratch: &mut [f32],
) -> Result<()> {
    ensure_multi(w, q, n, out, scratch, Q5_K_SIZE, "Q5_K")?;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64.
        unsafe { neon::q5_k_row_multi(w, q, n, out, scratch) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = scratch;
        let nb = q.len() / n;
        for ti in 0..n {
            out[ti] = dot_q5_k_q8_k_row(w, &q[ti * nb..(ti + 1) * nb])?;
        }
    }
    Ok(())
}

/// [`dot_q5_k_q8_k_row_multi`] with a `vdotq_s32` inner loop and one f32
/// accumulator per output (ascending 32-value groups, exact integer dots).
pub fn dot_q5_k_q8_k_row_multi_vdot(w: &[u8], q: &[Q8K], n: usize, out: &mut [f32]) -> Result<()> {
    if n == 0 || !q.len().is_multiple_of(n) || out.len() < n {
        bail!("bad Q5_K multi-row shape");
    }
    let nb = q.len() / n;
    if w.len() < nb * Q5_K_SIZE {
        bail!("Q5_K row needs {} bytes, got {}", nb * Q5_K_SIZE, w.len());
    }
    #[cfg(target_arch = "aarch64")]
    {
        if dotprod_available() {
            // SAFETY: dotprod was detected; shapes were checked above.
            unsafe { neon::q5_k_row_multi_vdot(w, q, n, out) };
            return Ok(());
        }
    }
    for ti in 0..n {
        out[ti] = dot_q5_k_q8_k_row(w, &q[ti * nb..(ti + 1) * nb])?;
    }
    Ok(())
}

fn ensure_multi(
    w: &[u8],
    q: &[Q8K],
    n: usize,
    out: &[f32],
    scratch: &[f32],
    block: usize,
    name: &str,
) -> Result<()> {
    if n == 0 || !q.len().is_multiple_of(n) || out.len() < n || scratch.len() < n * 8 {
        bail!("bad {name} multi-row shape");
    }
    let nb = q.len() / n;
    if w.len() < nb * block {
        bail!("{name} row needs {} bytes, got {}", nb * block, w.len());
    }
    Ok(())
}

/// generic kernel's eight f32 lanes). Used by the Olala q8-dot path.
pub fn dot_q6_k_q8_k_scalar(w: &[u8], q: &Q8K) -> Result<f32> {
    if w.len() < Q6_K_SIZE {
        bail!("Q6_K block needs {} bytes, got {}", Q6_K_SIZE, w.len());
    }
    let w = &w[..Q6_K_SIZE];
    let mut a = [0i8; QK_K];
    for j in (0..QK_K).step_by(128) {
        for l in 0..32 {
            let ql = w[j / 2 + l];
            let ql2 = w[j / 2 + 32 + l];
            let qh = w[128 + j / 4 + l];
            a[j + l] = ((ql & 0x0f) | ((qh & 0x03) << 4)) as i8 - 32;
            a[j + 32 + l] = ((ql2 & 0x0f) | (((qh >> 2) & 0x03) << 4)) as i8 - 32;
            a[j + 64 + l] = ((ql >> 4) | (((qh >> 4) & 0x03) << 4)) as i8 - 32;
            a[j + 96 + l] = ((ql2 >> 4) | (((qh >> 6) & 0x03) << 4)) as i8 - 32;
        }
    }
    let mut isum = 0i32;
    for j in 0..QK_K / 16 {
        let scale = w[192 + j] as i8 as i32;
        for l in 0..16 {
            isum += scale * (q.qs[16 * j + l] as i32 * a[16 * j + l] as i32);
        }
    }
    let d = f16_at(w, 208) * q.d;
    Ok(d * isum as f32)
}

/// ggml's aarch64 nrc=1 Q6_K x Q8_K kernel: one scalar f32 accumulator, with
/// each 16-element scale group accumulated by an int8 dot-product instruction.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q6_k_q8_k_neon_block(w: &[u8], q: &Q8K) -> Result<f32> {
    if w.len() < Q6_K_SIZE {
        bail!("Q6_K block needs {} bytes, got {}", Q6_K_SIZE, w.len());
    }
    let w = &w[..Q6_K_SIZE];
    let mut a = [0i8; QK_K];
    for j in (0..QK_K).step_by(128) {
        for l in 0..32 {
            let ql = w[j / 2 + l];
            let ql2 = w[j / 2 + 32 + l];
            let qh = w[128 + j / 4 + l];
            a[j + l] = ((ql & 0x0f) | ((qh & 0x03) << 4)) as i8 - 32;
            a[j + 32 + l] = ((ql2 & 0x0f) | (((qh >> 2) & 0x03) << 4)) as i8 - 32;
            a[j + 64 + l] = ((ql >> 4) | (((qh >> 4) & 0x03) << 4)) as i8 - 32;
            a[j + 96 + l] = ((ql2 >> 4) | (((qh >> 6) & 0x03) << 4)) as i8 - 32;
        }
    }
    let zero = vdupq_n_s32(0);
    let mut isum = 0i32;
    for j in 0..QK_K / 16 {
        let av = vld1q_s8(a[j * 16..].as_ptr());
        let qv = vld1q_s8(q.qs[j * 16..].as_ptr());
        let dot = vaddvq_s32(vdotq_s32(zero, av, qv));
        isum += dot * (w[192 + j] as i8 as i32);
    }
    let d = f16_at(w, 208) * q.d;
    Ok(d * isum as f32)
}

/// Public wrapper: NEON dotprod on aarch64, exact scalar fallback elsewhere.
pub fn dot_q6_k_q8_k_neon(w: &[u8], q: &Q8K) -> Result<f32> {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { dot_q6_k_q8_k_neon_block(w, q) };
        }
    }
    dot_q6_k_q8_k_scalar(w, q)
}

/// ggml `get_scale_min_k4`: unpack one 6-bit scale/min pair from a K-quant header.
fn scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

/// Q4_K × Q8_K with the arithmetic of ggml's repacked 8×8 gemv (one column).
///
/// Verified bit-exact against `ggml_gemv_q4_K_8x8_q8_K` on this host. The
/// integer dots and scale products are exact; only the f32 operation order
/// matters: two fused multiply-adds per 64-value group, then a
/// multiply-subtract for the min correction.
pub fn dot_q4_k_q8_k_repack(w: &[u8], q: &Q8K) -> Result<f32> {
    dot_q4_k_q8_k_repack_blocks(w, std::slice::from_ref(q))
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

    fn close(got: f32, want: f32, rel: f32) -> bool {
        (got - want).abs() <= rel * want.abs().max(1.0)
    }

    fn dequant4(w: &[u8]) -> [f32; QK_K] {
        let d = f16_at(w, 0);
        let min = f16_at(w, 2);
        let mut out = [0.0f32; QK_K];
        let mut is = 0;
        for g in 0..QK_K / 64 {
            let (sc, m) = get_scale_min_k4(is, &w[4..16]);
            let (d1, m1) = (d * sc as f32, min * m as f32);
            let (sc, m) = get_scale_min_k4(is + 1, &w[4..16]);
            let (d2, m2) = (d * sc as f32, min * m as f32);
            for l in 0..32 {
                out[64 * g + l] = d1 * (w[16 + 32 * g + l] & 0x0f) as f32 - m1;
            }
            for l in 0..32 {
                out[64 * g + 32 + l] = d2 * (w[16 + 32 * g + l] >> 4) as f32 - m2;
            }
            is += 2;
        }
        out
    }

    fn dequant5(w: &[u8]) -> [f32; QK_K] {
        let d = f16_at(w, 0);
        let min = f16_at(w, 2);
        let mut out = [0.0f32; QK_K];
        let mut is = 0;
        let (mut u1, mut u2) = (1u8, 2u8);
        for g in 0..QK_K / 64 {
            let (sc, m) = get_scale_min_k4(is, &w[4..16]);
            let (d1, m1) = (d * sc as f32, min * m as f32);
            let (sc, m) = get_scale_min_k4(is + 1, &w[4..16]);
            let (d2, m2) = (d * sc as f32, min * m as f32);
            for l in 0..32 {
                let q = (w[48 + 32 * g + l] & 0x0f) as f32
                    + if w[16 + l] & u1 != 0 { 16.0 } else { 0.0 };
                out[64 * g + l] = d1 * q - m1;
            }
            for l in 0..32 {
                let q =
                    (w[48 + 32 * g + l] >> 4) as f32 + if w[16 + l] & u2 != 0 { 16.0 } else { 0.0 };
                out[64 * g + 32 + l] = d2 * q - m2;
            }
            u1 <<= 2;
            u2 <<= 2;
            is += 2;
        }
        out
    }

    fn dequant6(w: &[u8]) -> [f32; QK_K] {
        let d = f16_at(w, 208);
        let mut out = [0.0f32; QK_K];
        for n in (0..QK_K).step_by(128) {
            for l in 0..32 {
                let qh = w[128 + n / 4 + l];
                let ql = w[n / 2 + l];
                let ql2 = w[n / 2 + 32 + l];
                let sc = |i: usize| w[192 + n / 16 + i] as i8 as f32;
                out[n + l] =
                    d * sc(l / 16) * (((ql & 0x0f) | ((qh & 0x03) << 4)) as i8 - 32) as f32;
                out[n + 32 + l] = d
                    * sc(l / 16 + 2)
                    * (((ql2 & 0x0f) | (((qh >> 2) & 0x03) << 4)) as i8 - 32) as f32;
                out[n + 64 + l] = d
                    * sc(l / 16 + 4)
                    * (((ql >> 4) | (((qh >> 4) & 0x03) << 4)) as i8 - 32) as f32;
                out[n + 96 + l] = d
                    * sc(l / 16 + 6)
                    * (((ql2 >> 4) | (((qh >> 6) & 0x03) << 4)) as i8 - 32) as f32;
            }
        }
        out
    }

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

    /// The multi-token row kernels must reproduce each token's single-token
    /// result bit for bit.
    #[test]
    fn multi_row_matches_single_row() {
        fn check(n: usize, nb: usize, w4: &[u8], w5: &[u8], w6: &[u8], q: &[Q8K]) {
            let q = &q[..n * nb];
            let mut out = vec![0f32; n];
            let mut scratch = vec![0f32; n * 8];
            out.fill(0.0);
            dot_q4_k_q8_k_row_multi(w4, q, n, &mut out, &mut scratch).unwrap();
            for ti in 0..n {
                let want = dot_q4_k_q8_k_row(w4, &q[ti * nb..(ti + 1) * nb]).unwrap();
                assert_eq!(out[ti].to_bits(), want.to_bits(), "q4 n {n} token {ti}");
            }
            out.fill(0.0);
            dot_q5_k_q8_k_row_multi(w5, q, n, &mut out, &mut scratch).unwrap();
            for ti in 0..n {
                let want = dot_q5_k_q8_k_row(w5, &q[ti * nb..(ti + 1) * nb]).unwrap();
                assert_eq!(out[ti].to_bits(), want.to_bits(), "q5 n {n} token {ti}");
            }
            out.fill(0.0);
            dot_q6_k_q8_k_row_multi(w6, q, n, &mut out, &mut scratch).unwrap();
            for ti in 0..n {
                let want = dot_q6_k_q8_k_row(w6, &q[ti * nb..(ti + 1) * nb]).unwrap();
                assert_eq!(out[ti].to_bits(), want.to_bits(), "q6 n {n} token {ti}");
            }
        }

        let mut s = 0x2468_ace0_1357_9bdfu64;
        for _ in 0..4 {
            let nb = 2usize;
            let mut q = Vec::with_capacity(181 * nb);
            for ti in 0..181usize {
                let mode = ((next_rand(&mut s) % 5) as i32 + ti as i32) % 5;
                let sign = if next_rand(&mut s) & 1 == 0 {
                    1.0
                } else {
                    -1.0
                };
                for _ in 0..nb {
                    q.push(quantize_q8_k(&make_x(next_rand(&mut s), sign, mode)).unwrap());
                }
            }
            let mut w4 = vec![0u8; nb * 144];
            let mut w5 = vec![0u8; nb * 176];
            let mut w6 = vec![0u8; nb * Q6_K_SIZE];
            for w in [&mut w4[..], &mut w5[..], &mut w6[..]] {
                for b in w.iter_mut() {
                    *b = (next_rand(&mut s) >> 24) as u8;
                }
            }
            for blk in 0..nb {
                for w in [&mut w4[..], &mut w5[..]] {
                    let d = f16::from_f32(0.02 + (next_rand(&mut s) % 100) as f32 * 0.01)
                        .to_bits()
                        .to_le_bytes();
                    let m = f16::from_f32(0.01 + (next_rand(&mut s) % 100) as f32 * 0.005)
                        .to_bits()
                        .to_le_bytes();
                    w[blk * 144..blk * 144 + 2].copy_from_slice(&d);
                    w[blk * 144 + 2..blk * 144 + 4].copy_from_slice(&m);
                }
                let d = f16::from_f32(0.02 + (next_rand(&mut s) % 100) as f32 * 0.01)
                    .to_bits()
                    .to_le_bytes();
                w6[blk * Q6_K_SIZE + 208..blk * Q6_K_SIZE + 210].copy_from_slice(&d);
            }
            for n in [1usize, 2, 3, 17, 181] {
                check(n, nb, &w4, &w5, &w6, &q);
            }
        }
    }

    #[test]
    fn randomized_dots_vs_scalar_oracle() {
        let mut s = 0x1357_9bdf_2468_ace0u64;
        for _ in 0..64 {
            let mode = (next_rand(&mut s) % 5) as i32;
            let sign = if next_rand(&mut s) & 1 == 0 {
                1.0
            } else {
                -1.0
            };
            let q = quantize_q8_k(&make_x(next_rand(&mut s), sign, mode)).unwrap();
            let deqx = q.dequantize();

            let mut w4 = [0u8; 144];
            let mut w5 = [0u8; 176];
            let mut w6 = [0u8; 212]; // padded row, like GGUF Q6_K tensors
            for w in [&mut w4[..], &mut w5[..], &mut w6[..]] {
                for b in w {
                    *b = (next_rand(&mut s) >> 24) as u8;
                }
            }
            for w in [&mut w4[..], &mut w5[..]] {
                let d = f16::from_f32(0.02 + (next_rand(&mut s) % 100) as f32 * 0.01)
                    .to_bits()
                    .to_le_bytes();
                let m = f16::from_f32(0.01 + (next_rand(&mut s) % 100) as f32 * 0.005)
                    .to_bits()
                    .to_le_bytes();
                w[..2].copy_from_slice(&d);
                w[2..4].copy_from_slice(&m);
            }
            let d6 = f16::from_f32(0.02 + (next_rand(&mut s) % 100) as f32 * 0.01)
                .to_bits()
                .to_le_bytes();
            w6[208..210].copy_from_slice(&d6);

            let pairs = [
                ("q4_K", dequant4(&w4), dot_q4_k_q8_k(&w4, &q).unwrap()),
                ("q5_K", dequant5(&w5), dot_q5_k_q8_k(&w5, &q).unwrap()),
                ("q6_K", dequant6(&w6), dot_q6_k_q8_k(&w6, &q).unwrap()),
            ];
            for (name, wf, got) in pairs {
                let want = wf.iter().zip(deqx.iter()).map(|(a, b)| a * b).sum::<f32>();
                assert!(
                    close(got, want, 1e-4),
                    "{name}: generic {got:?}, scalar dequant+dot {want:?}"
                );
            }
        }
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

    // NEON is a baseline AArch64 feature, so these run on every aarch64 host.
    #[cfg(target_arch = "aarch64")]
    mod neon_parity {
        use super::*;

        fn scalar_dot4(w: &[u8], q: &Q8K) -> f32 {
            let (aux32, sumi, d, dmin) = q4_k_terms(w, q);
            let mut sumf = -dmin * sumi as f32;
            for &v in &aux32 {
                sumf += d * v as f32;
            }
            sumf
        }

        fn scalar_dot5(w: &[u8], q: &Q8K) -> f32 {
            let (aux32, sumi, d, dmin) = q5_k_terms(w, q);
            let mut sumf = -dmin * sumi as f32;
            for &v in &aux32 {
                sumf += d * v as f32;
            }
            sumf
        }

        fn scalar_dot6(w: &[u8], q: &Q8K) -> f32 {
            let (aux32, d) = q6_k_terms(w, q);
            let mut sumf = 0.0f32;
            for &v in &aux32 {
                sumf += d * v as f32;
            }
            sumf
        }

        fn scalar_row4(w: &[u8], q: &[Q8K]) -> f32 {
            let mut sums = [0f32; 8];
            let mut sumf = 0f32;
            for (i, qb) in q.iter().enumerate() {
                let (aux32, sumi, d, dmin) = q4_k_terms(&w[i * Q4_K_SIZE..], qb);
                for l in 0..8 {
                    sums[l] += d * aux32[l] as f32;
                }
                sumf -= dmin * sumi as f32;
            }
            for &s in &sums {
                sumf += s;
            }
            sumf
        }

        fn scalar_row5(w: &[u8], q: &[Q8K]) -> f32 {
            let mut sums = [0f32; 8];
            let mut sumf = 0f32;
            for (i, qb) in q.iter().enumerate() {
                let (aux32, sumi, d, dmin) = q5_k_terms(&w[i * Q5_K_SIZE..], qb);
                for l in 0..8 {
                    sums[l] += d * aux32[l] as f32;
                }
                sumf -= dmin * sumi as f32;
            }
            for &s in &sums {
                sumf += s;
            }
            sumf
        }

        fn scalar_row6(w: &[u8], q: &[Q8K]) -> f32 {
            let mut sums = [0f32; 8];
            for (i, qb) in q.iter().enumerate() {
                let (aux32, d) = q6_k_terms(&w[i * Q6_K_SIZE..], qb);
                for l in 0..8 {
                    sums[l] += d * aux32[l] as f32;
                }
            }
            let mut sumf = 0f32;
            for &s in &sums {
                sumf += s;
            }
            sumf
        }

        /// Fill `w` with random quant bytes (the scale fields are overwritten
        /// with sane f16 values afterwards by the caller).
        fn fill(w: &mut [u8], s: &mut u64) {
            for b in w.iter_mut() {
                *b = (next_rand(s) >> 24) as u8;
            }
        }

        fn f16_bytes(v: f32) -> [u8; 2] {
            f16::from_f32(v).to_bits().to_le_bytes()
        }

        #[test]
        fn neon_matches_scalar_bit_exact_on_random_blocks() {
            let mut s = 0x0bad_cafe_dead_beefu64;
            for _ in 0..96 {
                let mode = (next_rand(&mut s) % 5) as i32;
                let sign = if next_rand(&mut s) & 1 == 0 {
                    1.0
                } else {
                    -1.0
                };
                let q = quantize_q8_k(&make_x(next_rand(&mut s), sign, mode)).unwrap();

                let mut w4 = [0u8; Q4_K_SIZE];
                let mut w5 = [0u8; Q5_K_SIZE];
                let mut w6 = [0u8; Q6_K_SIZE];
                fill(&mut w4, &mut s);
                fill(&mut w5, &mut s);
                fill(&mut w6, &mut s);
                for w in [&mut w4[..], &mut w5[..]] {
                    w[..2].copy_from_slice(&f16_bytes(
                        0.02 + (next_rand(&mut s) % 100) as f32 * 0.01,
                    ));
                    w[2..4].copy_from_slice(&f16_bytes(
                        0.01 + (next_rand(&mut s) % 100) as f32 * 0.005,
                    ));
                }
                w6[208..210]
                    .copy_from_slice(&f16_bytes(0.02 + (next_rand(&mut s) % 100) as f32 * 0.01));

                assert_eq!(
                    dot_q4_k_q8_k(&w4, &q).unwrap().to_bits(),
                    scalar_dot4(&w4, &q).to_bits(),
                    "q4_K single block"
                );
                assert_eq!(
                    dot_q5_k_q8_k(&w5, &q).unwrap().to_bits(),
                    scalar_dot5(&w5, &q).to_bits(),
                    "q5_K single block"
                );
                assert_eq!(
                    dot_q6_k_q8_k(&w6, &q).unwrap().to_bits(),
                    scalar_dot6(&w6, &q).to_bits(),
                    "q6_K single block"
                );

                // Multi-block rows keep the eight f32 lanes across blocks.
                let mut qs = Vec::new();
                for _ in 0..8 {
                    let mode = (next_rand(&mut s) % 5) as i32;
                    qs.push(quantize_q8_k(&make_x(next_rand(&mut s), 1.0, mode)).unwrap());
                }
                let mut r4 = Vec::new();
                let mut r5 = Vec::new();
                let mut r6 = Vec::new();
                for _ in 0..qs.len() {
                    let mut b4 = [0u8; Q4_K_SIZE];
                    let mut b5 = [0u8; Q5_K_SIZE];
                    let mut b6 = [0u8; Q6_K_SIZE];
                    fill(&mut b4, &mut s);
                    fill(&mut b5, &mut s);
                    fill(&mut b6, &mut s);
                    for w in [&mut b4[..], &mut b5[..]] {
                        w[..2].copy_from_slice(&f16_bytes(
                            0.02 + (next_rand(&mut s) % 100) as f32 * 0.01,
                        ));
                        w[2..4].copy_from_slice(&f16_bytes(
                            0.01 + (next_rand(&mut s) % 100) as f32 * 0.005,
                        ));
                    }
                    b6[208..210].copy_from_slice(&f16_bytes(
                        0.02 + (next_rand(&mut s) % 100) as f32 * 0.01,
                    ));
                    r4.extend_from_slice(&b4);
                    r5.extend_from_slice(&b5);
                    r6.extend_from_slice(&b6);
                }
                assert_eq!(
                    dot_q4_k_q8_k_row(&r4, &qs).unwrap().to_bits(),
                    scalar_row4(&r4, &qs).to_bits(),
                    "q4_K row"
                );
                assert_eq!(
                    dot_q5_k_q8_k_row(&r5, &qs).unwrap().to_bits(),
                    scalar_row5(&r5, &qs).to_bits(),
                    "q5_K row"
                );
                assert_eq!(
                    dot_q6_k_q8_k_row(&r6, &qs).unwrap().to_bits(),
                    scalar_row6(&r6, &qs).to_bits(),
                    "q6_K row"
                );
            }
        }

        fn check_tensor<N, S, NR, SR>(
            bytes: &[u8],
            stride: usize,
            neon_dot: N,
            scalar_dot: S,
            neon_row: NR,
            scalar_row: SR,
            s: &mut u64,
        ) -> usize
        where
            N: Fn(&[u8], &Q8K) -> f32,
            S: Fn(&[u8], &Q8K) -> f32,
            NR: Fn(&[u8], &[Q8K]) -> f32,
            SR: Fn(&[u8], &[Q8K]) -> f32,
        {
            let nblocks = bytes.len() / stride;
            if nblocks < 8 {
                return 0;
            }
            let mut checked = 0;
            for _ in 0..4 {
                let mut qs = Vec::new();
                for _ in 0..8 {
                    let mode = (next_rand(s) % 5) as i32;
                    qs.push(quantize_q8_k(&make_x(next_rand(s), 1.0, mode)).unwrap());
                }
                let start = (next_rand(s) as usize) % (nblocks - 8);
                let w = &bytes[start * stride..(start + 8) * stride];
                assert_eq!(
                    neon_dot(&w[..stride], &qs[0]).to_bits(),
                    scalar_dot(&w[..stride], &qs[0]).to_bits(),
                    "single block at {start}"
                );
                assert_eq!(
                    neon_row(w, &qs).to_bits(),
                    scalar_row(w, &qs).to_bits(),
                    "row at {start}"
                );
                checked += 1;
            }
            checked
        }

        /// Real GGUF rows: every sampled K-quant block must give the same bits
        /// through the NEON dispatch as through the scalar reference.
        #[test]
        fn neon_matches_scalar_bit_exact_on_gguf_rows() {
            let path =
                "/mnt/models/mudler-Qwen4-35B-A3B-APEX-GGUF/Qwen4-35B-A3B-APEX-I-Quality.gguf";
            if !std::path::Path::new(path).exists() {
                eprintln!("skipping: Qwen4 GGUF not present");
                return;
            }
            let g = lm_loader::Gguf::open(path).unwrap();
            let mut s = 0xfeed_face_1234_5678u64;
            let mut counts = [0usize; 3];
            for info in g.tensors.values() {
                let bytes = g.bytes(info);
                match info.ty {
                    // Cap the sampling: the file is 35 GB and blocks are read
                    // from random pages of the mmap.
                    lm_loader::GgmlType::Q4K if counts[0] < 24 => {
                        counts[0] += check_tensor(
                            bytes,
                            Q4_K_SIZE,
                            |w, q| dot_q4_k_q8_k(w, q).unwrap(),
                            scalar_dot4,
                            |w, q| dot_q4_k_q8_k_row(w, q).unwrap(),
                            scalar_row4,
                            &mut s,
                        );
                    }
                    lm_loader::GgmlType::Q5K if counts[1] < 24 => {
                        counts[1] += check_tensor(
                            bytes,
                            Q5_K_SIZE,
                            |w, q| dot_q5_k_q8_k(w, q).unwrap(),
                            scalar_dot5,
                            |w, q| dot_q5_k_q8_k_row(w, q).unwrap(),
                            scalar_row5,
                            &mut s,
                        );
                    }
                    lm_loader::GgmlType::Q6K if counts[2] < 24 => {
                        counts[2] += check_tensor(
                            bytes,
                            Q6_K_SIZE,
                            |w, q| dot_q6_k_q8_k(w, q).unwrap(),
                            scalar_dot6,
                            |w, q| dot_q6_k_q8_k_row(w, q).unwrap(),
                            scalar_row6,
                            &mut s,
                        );
                    }
                    _ => {}
                }
            }
            // This APEX file carries Q5_K and Q6_K rows (Q4_K may be absent).
            assert!(
                counts[1] > 0 && counts[2] > 0,
                "K-quant tensors not sampled: {counts:?}"
            );
        }
    }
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

    /// The vdotq Q5_K rows keep the exact integer products and differ from the
    /// established per-token kernel only in f32 reduction order.
    #[test]
    fn q5_k_vdot_row_multi_matches_per_token() {
        if !dotprod_available() {
            eprintln!("skipping: host has no DotProd support");
            return;
        }
        let mut s = 0x0bad_c0de_1234_5678u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for case in 0..16usize {
            let nb = 1 + case % 3;
            let n = 1 + case % 8;
            let w: Vec<u8> = (0..nb * Q5_K_SIZE).map(|_| next() as u8).collect();
            let q: Vec<Q8K> = (0..n * nb)
                .map(|_| {
                    let x: Vec<f32> = (0..QK_K)
                        .map(|_| (next() % 2001) as f32 * 0.01 - 10.0)
                        .collect();
                    quantize_q8_k(&x).unwrap()
                })
                .collect();
            let mut out = vec![0.0f32; n];
            dot_q5_k_q8_k_row_multi_vdot(&w, &q, n, &mut out).unwrap();
            for ti in 0..n {
                let want = dot_q5_k_q8_k_row(&w, &q[ti * nb..(ti + 1) * nb]).unwrap();
                let ok = (out[ti].is_nan() && want.is_nan())
                    || (out[ti] - want).abs() <= 1e-4 * want.abs().max(1.0);
                assert!(ok, "case {case} token {ti}: {} vs {want}", out[ti]);
            }
        }
    }
    #[test]
    fn q6k_tile8_is_close_to_row_multi() {
        let mut st = 13u64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            (st >> 33) as u8
        };
        let rows: Vec<Vec<u8>> = (0..8)
            .map(|_| {
                let mut row: Vec<u8> = (0..Q6_K_SIZE).map(|_| next()).collect();
                row[208..210].copy_from_slice(&f16::from_f32(0.013).to_le_bytes());
                row
            })
            .collect();
        let acts: Vec<Q8K> = (0..8)
            .map(|_| {
                let x: Vec<f32> = (0..QK_K).map(|_| next() as f32 / 255.0 - 0.5).collect();
                quantize_q8_k_blocks(&x).unwrap()[0]
            })
            .collect();
        let mut want = [[0f32; 8]; 8];
        for r in 0..8 {
            let mut out = [0f32; 8];
            let mut scratch = [0f32; 64];
            dot_q6_k_q8_k_row_multi(&rows[r], &acts, 8, &mut out, &mut scratch).unwrap();
            want[r] = out;
        }
        let flat: Vec<u8> = rows.concat();
        let mut got = vec![0f32; 64];
        dot_q6_k_q8_k_tile8(&flat, &acts, 8, &mut got).unwrap();
        for r in 0..8 {
            for t in 0..8 {
                let g = got[r * 8 + t];
                let rel = (g - want[r][t]).abs() / want[r][t].abs().max(1e-3);
                assert!(rel < 1e-3, "r{r} t{t}: {g} vs {} ({rel})", want[r][t]);
            }
        }
    }
    #[test]
    fn q5k_tile8_is_close_to_row_multi() {
        let mut st = 17u64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            (st >> 33) as u8
        };
        let rows: Vec<Vec<u8>> = (0..8)
            .map(|_| {
                let mut row: Vec<u8> = (0..Q5_K_SIZE).map(|_| next()).collect();
                row[0..2].copy_from_slice(&f16::from_f32(0.013).to_le_bytes());
                row[2..4].copy_from_slice(&f16::from_f32(0.007).to_le_bytes());
                row
            })
            .collect();
        let acts: Vec<Q8K> = (0..8)
            .map(|_| {
                let x: Vec<f32> = (0..QK_K).map(|_| next() as f32 / 255.0 - 0.5).collect();
                quantize_q8_k_blocks(&x).unwrap()[0]
            })
            .collect();
        let mut want = [[0f32; 8]; 8];
        for r in 0..8 {
            let mut out = [0f32; 8];
            let mut scratch = [0f32; 64];
            dot_q5_k_q8_k_row_multi(&rows[r], &acts, 8, &mut out, &mut scratch).unwrap();
            want[r] = out;
        }
        let flat: Vec<u8> = rows.concat();
        let mut got = vec![0f32; 64];
        dot_q5_k_q8_k_tile8(&flat, &acts, 8, &mut got).unwrap();
        for r in 0..8 {
            for t in 0..8 {
                let g = got[r * 8 + t];
                let rel = (g - want[r][t]).abs() / want[r][t].abs().max(1e-3);
                assert!(rel < 1e-3, "r{r} t{t}: {g} vs {} ({rel})", want[r][t]);
            }
        }
    }
}

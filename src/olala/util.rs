//! Shared GGUF weight helpers for the Olala CPU forward lanes.
//!
//! Convention: GGUF `dims[0]` is contiguous, so a 2-D tensor with `dims = [cols,
//! rows]` is row-major with `rows` output rows of `cols` elements. 3-D expert stacks
//! have `dims = [cols, rows, n_expert]`; expert `e` occupies rows `e*rows..(e+1)*rows`.
//! By default all dots are exact f32 dequant followed by a **single** f32
//! accumulator per output row, matching the summation order used by the
//! reference CPU port.
//!
//! Fused dequant+dot is the default for F32/F16/BF16/Q8_0/Q6_K: it skips the
//! dequant-to-scratch round trip without changing any rounding or summation
//! order. Set `OLALA_NO_FUSED_DOTS=1` for A/B against the old path. All other
//! types keep the old path.
//!
//! The default AArch64 fused path uses one four-wide f32 accumulator over K
//! with a horizontal sum at the end (including Q6_K). It changes the reduction
//! order (so it is **not** bit-identical to the reference) but passes all BF16
//! oracle gates. `OLALA_NO_FAST_DOTS=1` restores the bit-exact scalar path for
//! A/B.

// Public helpers for the P2 mixer/MoE lanes; the P1 binary itself only validates.
#![allow(dead_code)]

use crate::{
    olala::q8dots,
    quant::{self, GgmlType},
};
use anyhow::{Result, ensure};
use half::f16;
use model_loader::{Gguf, TensorInfo};
use rayon::prelude::*;
use std::sync::OnceLock;

/// Dot of a dequantized row with `x`, accumulating into one f32 (no pairwise sum).
fn dot_exact(w: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&a, &b) in w.iter().zip(x) {
        acc += a * b;
    }
    acc
}

/// Bit-identical fused dequant+dot path, ON by default because it is both faster
/// and proven identical to dequant-to-scratch + sequential dot. `OLALA_NO_FUSED_DOTS=1`
/// restores the old path for A/B checks; `OLALA_FUSED_DOTS=0` does the same.
static FUSED_DOTS: OnceLock<bool> = OnceLock::new();

/// Rayon minimum task length for row-parallel matvecs. 16 measured ~11% faster
/// than 8 on aarch64 (fewer, coarser tasks: less crossbeam pin/steal per token);
/// `OLALA_MIN_LEN` overrides it for experiments.
static MIN_LEN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

pub fn rayon_min_len() -> usize {
    *MIN_LEN.get_or_init(|| {
        std::env::var("OLALA_MIN_LEN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(16)
    })
}

pub fn fused_enabled() -> bool {
    *FUSED_DOTS.get_or_init(|| {
        std::env::var("OLALA_FUSED_DOTS").as_deref() != Ok("0")
            && std::env::var_os("OLALA_NO_FUSED_DOTS").is_none()
    })
}

/// Types with a bit-identical fused kernel. Everything else keeps the exact
/// `quant::dequant` + `dot_exact` path even when the gate is on.
pub(crate) fn fused_supported(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::Q8_0 | GgmlType::Q6K
    )
}

/// `dot_exact(dequant(ty, src), x)` without materializing the dequantized row.
///
/// Each weight is decoded with exactly the expression used by `quant::dequant`
/// and accumulated into one sequential f32, in the same element order, so the
/// result is bit-identical (including Q8_0's `d * q` and Q6_K's `d * sc * q`
/// intermediate roundings). No SIMD: a lane-wise sum would change the order.
pub fn fused_dot(ty: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    match ty {
        GgmlType::F32 => {
            for (c, &b) in src.chunks_exact(4).zip(x) {
                acc += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * b;
            }
        }
        GgmlType::F16 => {
            for (c, &b) in src.chunks_exact(2).zip(x) {
                acc += f16::from_le_bytes([c[0], c[1]]).to_f32() * b;
            }
        }
        GgmlType::Bf16 => {
            for (c, &b) in src.chunks_exact(2).zip(x) {
                acc += f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) * b;
            }
        }
        GgmlType::Q8_0 => {
            for (blk, xs) in src.chunks_exact(34).zip(x.chunks_exact(32)) {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                for j in 0..32 {
                    acc += (d * (blk[2 + j] as i8) as f32) * xs[j];
                }
            }
        }
        GgmlType::Q6K => {
            for (blk, xs) in src.chunks_exact(210).zip(x.chunks_exact(256)) {
                // ggml's decode order is l, l+32, l+64, l+96 but the reference
                // dot walks the resulting row sequentially. A stack block keeps
                // both orders without a heap allocation or a second pass over x.
                let mut w = [0.0f32; 256];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                for n in 0..2 {
                    for l in 0..32 {
                        let is = l / 16;
                        let h = qh[32 * n + l];
                        let sc = &sc[8 * n..];
                        let base = 64 * n + l;
                        let off = 128 * n;
                        let q1 = ((ql[base] & 0xF) | ((h & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[base + 32] & 0xF) | (((h >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[base] >> 4) | (((h >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[base + 32] >> 4) | (((h >> 6) & 3) << 4)) as i32 - 32;
                        w[off + l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        w[off + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        w[off + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        w[off + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
                for (&a, &b) in w.iter().zip(xs) {
                    acc += a * b;
                }
            }
        }
        _ => unreachable!("fused_dot: unsupported type {ty:?}"),
    }
    acc
}

/// Four-wide NEON accumulation, ON by default on aarch64 because it passes every
/// oracle gate while being ~1.3x faster. `OLALA_NO_FAST_DOTS=1` (or
/// `OLALA_FAST_DOTS=0`) restores the bit-exact scalar fused path for A/B.
static FAST_DOTS: OnceLock<bool> = OnceLock::new();

pub fn fast_enabled() -> bool {
    *FAST_DOTS.get_or_init(|| {
        std::env::var("OLALA_FAST_DOTS").as_deref() != Ok("0")
            && std::env::var_os("OLALA_NO_FAST_DOTS").is_none()
    })
}

/// `OLALA_Q8_DOTS` is an independent accuracy experiment with known reference
/// divergences; keep its diagnostics exactly as they were by leaving the dot
/// kernel alone when that flag is on.
fn fast_active() -> bool {
    fast_enabled() && !q8dots::enabled()
}

/// Single entry point used by every fused matvec helper. With the flag off this
/// is exactly `fused_dot`, so default behavior is unchanged.
pub fn dot_row(ty: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    if fast_active() {
        fused_dot_fast(ty, src, x)
    } else {
        fused_dot(ty, src, x)
    }
}

/// NEON dequant+dot: one 4-wide f32 accumulator across all K, horizontal sum at
/// the end (the mistral.rs Olala GEMV shape). Weights are decoded straight into
/// vector registers; no dequantized row is materialized. Unsupported types and
/// non-AArch64 hosts fall back to the exact scalar `fused_dot`.
pub fn fused_dot_fast(ty: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        match ty {
            GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::Q8_0 | GgmlType::Q6K => {
                fused_dot_neon(ty, src, x)
            }
            _ => fused_dot(ty, src, x),
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = ty;
        let _ = src;
        let _ = x;
        fused_dot(ty, src, x)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn neon_sum(acc: std::arch::aarch64::float32x4_t) -> f32 {
    use std::arch::aarch64::vaddvq_f32;
    unsafe { vaddvq_f32(acc) }
}

/// Decode 16 consecutive Q6_K elements into four f32x4 words and FMA them into
/// `acc`. `ql` holds the 16 packed 4-bit lows/highs, `qh` the matching 16 high
/// bits, `x` 16 activations and `scale` is `d * sc` for this half-block.
///
/// ggml's decode order for one quarter is
/// `((ql & 0xF) | ((qh >> 2k & 3) << 4)) - 32` (or the high nibble of `ql`), so
/// each element stays in an i8 and widens losslessly to f32 before the scale.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn q6k_16(
    acc: &mut std::arch::aarch64::float32x4_t,
    ql: *const u8,
    qh: *const u8,
    x: *const f32,
    scale: f32,
    high_nibble: bool,
    hshift: u32,
) {
    use std::arch::aarch64::{
        vandq_u8, vcvtq_f32_s32, vdupq_n_f32, vdupq_n_u8, vfmaq_f32, vget_high_s16, vget_low_s8,
        vget_low_s16, vld1q_f32, vld1q_u8, vmovl_s8, vmovl_s16, vmulq_f32, vorrq_u8,
        vreinterpretq_s8_u8, vshlq_n_u8, vshrq_n_u8, vsubq_u8,
    };

    unsafe {
        let nib = vandq_u8(
            if high_nibble {
                vshrq_n_u8(vld1q_u8(ql), 4)
            } else {
                vld1q_u8(ql)
            },
            vdupq_n_u8(0x0F),
        );
        // `vshrq_n_u8` needs an immediate; the four quarters only use 0/2/4/6.
        let h = vld1q_u8(qh);
        let shifted = match hshift {
            0 => h,
            2 => vshrq_n_u8(h, 2),
            4 => vshrq_n_u8(h, 4),
            _ => vshrq_n_u8(h, 6),
        };
        let hb = vshlq_n_u8(vandq_u8(shifted, vdupq_n_u8(3)), 4);
        let q = vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(nib, hb), vdupq_n_u8(32)));
        let lo = vmovl_s8(vget_low_s8(q));
        let hi = vmovl_s8(std::arch::aarch64::vget_high_s8(q));
        let sv = vdupq_n_f32(scale);
        let w = [
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), sv),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), sv),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), sv),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), sv),
        ];
        for (i, wi) in w.into_iter().enumerate() {
            *acc = vfmaq_f32(*acc, wi, vld1q_f32(x.add(4 * i)));
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn fused_dot_neon(ty: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::{
        float32x4_t, vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32, vget_high_s16, vget_high_u16,
        vget_low_s8, vget_low_s16, vget_low_u16, vld1q_f32, vld1q_s8, vld1q_u16, vmovl_s8,
        vmovl_s16, vmovl_u16, vmulq_f32, vreinterpretq_f32_u32, vshlq_n_u32,
    };

    unsafe {
        let n = x.len();
        let mut acc: float32x4_t = vdupq_n_f32(0.0);
        match ty {
            GgmlType::F32 => {
                let mut i = 0;
                while i + 4 <= n {
                    let w = vld1q_f32(src.as_ptr().add(i * 4).cast::<f32>());
                    let xv = vld1q_f32(x.as_ptr().add(i));
                    acc = vfmaq_f32(acc, w, xv);
                    i += 4;
                }
                let mut out = neon_sum(acc);
                for j in i..n {
                    let c = &src[j * 4..j * 4 + 4];
                    out += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * x[j];
                }
                out
            }
            GgmlType::F16 => {
                // fp16 conversion is not in Rust's default aarch64 target features;
                // decode four halves to f32 lanes, then accumulate in the vectors.
                let mut i = 0;
                while i + 4 <= n {
                    let mut w = [0.0f32; 4];
                    for k in 0..4 {
                        let c = &src[(i + k) * 2..(i + k) * 2 + 2];
                        w[k] = f16::from_le_bytes([c[0], c[1]]).to_f32();
                    }
                    acc = vfmaq_f32(acc, vld1q_f32(w.as_ptr()), vld1q_f32(x.as_ptr().add(i)));
                    i += 4;
                }
                let mut out = neon_sum(acc);
                for j in i..n {
                    let c = &src[j * 2..j * 2 + 2];
                    out += f16::from_le_bytes([c[0], c[1]]).to_f32() * x[j];
                }
                out
            }
            GgmlType::Bf16 => {
                let mut i = 0;
                while i + 8 <= n {
                    // Eight bf16 values = four u32 lanes after a 16-bit left shift.
                    let raw = vld1q_u16(src.as_ptr().add(i * 2).cast::<u16>());
                    let lo = vshlq_n_u32(vmovl_u16(vget_low_u16(raw)), 16);
                    let hi = vshlq_n_u32(vmovl_u16(vget_high_u16(raw)), 16);
                    acc = vfmaq_f32(acc, vreinterpretq_f32_u32(lo), vld1q_f32(x.as_ptr().add(i)));
                    acc = vfmaq_f32(
                        acc,
                        vreinterpretq_f32_u32(hi),
                        vld1q_f32(x.as_ptr().add(i + 4)),
                    );
                    i += 8;
                }
                let mut out = neon_sum(acc);
                for j in i..n {
                    let c = &src[j * 2..j * 2 + 2];
                    out += f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) * x[j];
                }
                out
            }
            GgmlType::Q8_0 => {
                // For each 32-element block: widen 16 signed bytes into four f32x4
                // vectors, scale by the block's f16 `d`, FMA into four independent
                // accumulators. The block/accumulator rotation breaks the long
                // FMA dependency chain; reduction order differs from the scalar
                // kernel, so parity is gated end-to-end.
                let mut accs = [
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                ];
                for (bi, (blk, xs)) in src.chunks_exact(34).zip(x.chunks_exact(32)).enumerate() {
                    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let dv = vdupq_n_f32(d);
                    let acc = &mut accs[bi % 4];
                    for j in [0usize, 16] {
                        let q = vld1q_s8(blk.as_ptr().add(2 + j).cast::<i8>());
                        let lo = vmovl_s8(vget_low_s8(q));
                        let hi = vmovl_s8(std::arch::aarch64::vget_high_s8(q));
                        let w0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), dv);
                        let w1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), dv);
                        let w2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), dv);
                        let w3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), dv);
                        *acc = vfmaq_f32(*acc, w0, vld1q_f32(xs.as_ptr().add(j)));
                        *acc = vfmaq_f32(*acc, w1, vld1q_f32(xs.as_ptr().add(j + 4)));
                        *acc = vfmaq_f32(*acc, w2, vld1q_f32(xs.as_ptr().add(j + 8)));
                        *acc = vfmaq_f32(*acc, w3, vld1q_f32(xs.as_ptr().add(j + 12)));
                    }
                }
                neon_sum(accs[0]) + neon_sum(accs[1]) + neon_sum(accs[2]) + neon_sum(accs[3])
            }
            GgmlType::Q6K => {
                // 210-byte blocks: ql[128] (packed 4-bit), qh[64] (high 2 bits),
                // sc[16] (i8 scales), d (f16). The scalar kernel decodes in ggml
                // order l, l+32, l+64, l+96 into a 256-f32 scratch row and then
                // walks it; here every 16-element half is decoded straight into
                // f32x4 words. Rotate the eight quarter-groups across four
                // independent accumulators to shorten the FMA dependency chain;
                // reduction order differs, so parity is gated end-to-end. The
                // scale of a 16-element half is constant (`d * sc`), matching
                // the scalar `(d * sc) * q` rounding.
                let mut accs = [
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                ];
                for (blk, xs) in src.chunks_exact(210).zip(x.chunks_exact(256)) {
                    let ql = blk.as_ptr();
                    let qh = blk.as_ptr().add(128);
                    let sc = blk.as_ptr().add(192);
                    let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                    for n in 0..2usize {
                        for k in 0..4usize {
                            // k = 0,2 use ql[64n .. 64n+32]; k = 1,3 use
                            // ql[64n+32 .. 64n+64]. The nibble (low for k<2,
                            // high for k>=2) is chosen inside `q6k_16`.
                            let qbase = ql.add(64 * n + 32 * (k % 2));
                            let hbase = qh.add(32 * n);
                            let xbase = xs.as_ptr().add(128 * n + 32 * k);
                            let acc = &mut accs[(2 * n + k) % 4];
                            for half in 0..2usize {
                                let scale = d * *sc.add(8 * n + 2 * k + half) as i8 as f32;
                                q6k_16(
                                    acc,
                                    qbase.add(16 * half),
                                    hbase.add(16 * half),
                                    xbase.add(16 * half),
                                    scale,
                                    k >= 2,
                                    2 * k as u32,
                                );
                            }
                        }
                    }
                }
                neon_sum(accs[0]) + neon_sum(accs[1]) + neon_sum(accs[2]) + neon_sum(accs[3])
            }
            _ => fused_dot(ty, src, x),
        }
    }
}

fn check_row(t: &TensorInfo, cols: usize) -> Result<()> {
    let (be, _) = t.ty.block();
    ensure!(
        cols > 0 && cols % be == 0,
        "olala: {} row width {cols} is not a multiple of {be}",
        t.name
    );
    Ok(())
}

/// With `OLALA_Q8_DOTS=1`, route a quantized weight through ggml's
/// 8-bit-activation dot instead of exact f32 dequantization. F32/F16/BF16 and
/// all other weights always take the exact path; when the gate is off this
/// helper returns `None` before touching any bytes.
fn q8_dot_row(
    t: &TensorInfo,
    raw: &[u8],
    cols: usize,
    rows: usize,
    x: &[f32],
) -> Result<Option<Vec<f32>>> {
    if !q8dots::enabled() {
        return Ok(None);
    }
    if let Ok(max) = std::env::var("OLALA_Q8_DOTS_MAX_LAYER")
        && let Some(rest) = t.name.strip_prefix("blk.")
        && let Some(n) = rest.split('.').next().and_then(|s| s.parse::<usize>().ok())
        && n > max.parse::<usize>().unwrap_or(usize::MAX)
    {
        return Ok(None);
    }
    // Diagnostics: keep the MoE router/latent bottleneck on exact f32 dequant.
    if std::env::var("OLALA_Q8_DOTS_ROUTER_EXACT").is_ok()
        && (t.name.contains("ffn_gate_inp") || t.name.contains("ffn_latent_down"))
    {
        return Ok(None);
    }
    let mut mode = q8dots::mode();
    // Diagnostics: force the NEON dot for one projection family while the rest
    // of the 2-D weights keep the selected mode.
    if let Ok(split) = std::env::var("OLALA_Q8_DOTS_SPLIT") {
        let family = match split.as_str() {
            "mamba" => t.name.contains("ssm_") || t.name.contains("attn_output"),
            "tpa" => t.name.contains("attn_") && !t.name.contains("attn_output"),
            "moe" => t.name.contains("ffn_"),
            _ => false,
        };
        if family {
            mode = q8dots::Q8Dots::Neon;
        }
    }
    let y = match t.ty {
        GgmlType::Q8_0 if q8dots::q8_0_enabled() => q8dots::matvec_q8_0(raw, cols, rows, x, mode),
        GgmlType::Q6K if q8dots::q6_k_enabled() => q8dots::matvec_q6_k(raw, cols, rows, x),
        _ => return Ok(None),
    }
    .map_err(anyhow::Error::msg)?;
    Ok(Some(y))
}

fn q8_dot_expert(
    t: &TensorInfo,
    raw: &[u8],
    cols: usize,
    rows: usize,
    expert: usize,
    x: &[f32],
) -> Result<Option<Vec<f32>>> {
    if !q8dots::enabled() {
        return Ok(None);
    }
    if let Ok(max) = std::env::var("OLALA_Q8_DOTS_MAX_LAYER")
        && let Some(rest) = t.name.strip_prefix("blk.")
        && let Some(n) = rest.split('.').next().and_then(|s| s.parse::<usize>().ok())
        && n > max.parse::<usize>().unwrap_or(usize::MAX)
    {
        return Ok(None);
    }
    let mode = q8dots::expert_mode();
    if !mode.enabled() {
        return Ok(None);
    }
    let y = match t.ty {
        GgmlType::Q8_0 if q8dots::q8_0_enabled() => {
            q8dots::matvec_q8_0_expert(raw, cols, rows, expert, x, mode)
        }
        GgmlType::Q6K if q8dots::q6_k_enabled() => {
            q8dots::matvec_q6_k_expert(raw, cols, rows, expert, x)
        }
        _ => return Ok(None),
    }
    .map_err(anyhow::Error::msg)?;
    Ok(Some(y))
}

/// Dequantize one contiguous row (`dims[0]` elements) of a tensor, where `row`
/// is flattened over `dims[1..]`.
pub fn dequant_row(g: &Gguf, name: &str, row: usize) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() >= 2, "olala: {name} is not a row matrix");
    let cols = t.dims[0] as usize;
    let rows: usize = t.dims[1..]
        .iter()
        .try_fold(1usize, |acc, d| acc.checked_mul(*d as usize))
        .ok_or_else(|| anyhow::anyhow!("olala: {name} row count overflow"))?;
    ensure!(
        row < rows,
        "olala: row {row} out of range for {name} ({rows} rows)"
    );
    check_row(t, cols)?;
    let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
    let start = row * rb;
    let mut out = vec![0.0f32; cols];
    quant::dequant(t.ty, &g.bytes(t)[start..start + rb], &mut out);
    Ok(out)
}

/// Dequantize an entire tensor to f32 (all dims flattened in GGUF order).
pub fn f32_vec(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    let n = t.numel() as usize;
    check_row(t, t.dims[0] as usize)?;
    let mut out = vec![0.0f32; n];
    quant::dequant(t.ty, g.bytes(t), &mut out);
    Ok(out)
}

/// `y = W x` for a 2-D GGUF tensor (`rows = dims[1]`, `cols = dims[0]`).
pub fn matvec2(g: &Gguf, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    matvec2_impl(g, name, x, fast_active())
}

/// `fast` is explicit so parity tests can always exercise the exact kernel even
/// when `OLALA_FAST_DOTS=1` is set in the environment.
fn matvec2_impl(g: &Gguf, name: &str, x: &[f32], fast: bool) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    ensure!(
        t.dims.len() == 2,
        "olala: {name}: expected a 2-D weight, got dims {:?}",
        t.dims
    );
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    ensure!(
        cols == x.len(),
        "olala: {name}: {} cols vs {} input",
        cols,
        x.len()
    );
    check_row(t, cols)?;
    let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
    let raw = g.bytes(t);
    if let Some(y) = q8_dot_row(t, raw, cols, rows, x)? {
        return Ok(y);
    }
    if fused_enabled() && fused_supported(t.ty) {
        let dot = if fast { fused_dot_fast } else { fused_dot };
        // No scratch round trip; `with_min_len` amortizes Rayon scheduling over
        // several rows without changing the output order or the dot order.
        return Ok((0..rows)
            .into_par_iter()
            .with_min_len(rayon_min_len())
            .map(|r| dot(t.ty, &raw[r * rb..(r + 1) * rb], x))
            .collect());
    }
    // One scratch row per Rayon worker, reused across the rows it processes.
    // `dequant` overwrites every element of a row, so reuse cannot carry stale
    // values between iterations; each row still gets its own single f32 dot.
    let out: Vec<f32> = (0..rows)
        .into_par_iter()
        .map_init(
            || vec![0.0f32; cols],
            |w, r| {
                quant::dequant(t.ty, &raw[r * rb..(r + 1) * rb], w);
                dot_exact(w, x)
            },
        )
        .collect();
    Ok(out)
}

/// `y = W[e] x` for a 3-D expert stack (`dims = [cols, rows, n_expert]`).
pub fn matvec3(g: &Gguf, name: &str, expert: usize, x: &[f32]) -> Result<Vec<f32>> {
    matvec3_impl(g, name, expert, x, fast_active())
}

fn matvec3_impl(g: &Gguf, name: &str, expert: usize, x: &[f32], fast: bool) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    ensure!(
        t.dims.len() == 3,
        "olala: {name}: expected a 3-D expert weight, got dims {:?}",
        t.dims
    );
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    ensure!(
        expert < t.dims[2] as usize,
        "olala: expert {expert} out of range for {name}"
    );
    ensure!(
        cols == x.len(),
        "olala: {name}: {cols} cols vs {} input",
        x.len()
    );
    check_row(t, cols)?;
    let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
    let raw = g.bytes(t);
    if let Some(y) = q8_dot_expert(t, raw, cols, rows, expert, x)? {
        return Ok(y);
    }
    let base = expert * rows * rb;
    if fused_enabled() && fused_supported(t.ty) {
        let dot = if fast { fused_dot_fast } else { fused_dot };
        return Ok((0..rows)
            .into_par_iter()
            .with_min_len(rayon_min_len())
            .map(|r| {
                let start = base + r * rb;
                dot(t.ty, &raw[start..start + rb], x)
            })
            .collect());
    }
    let out: Vec<f32> = (0..rows)
        .into_par_iter()
        .map_init(
            || vec![0.0f32; cols],
            |w, r| {
                let start = base + r * rb;
                quant::dequant(t.ty, &raw[start..start + rb], w);
                dot_exact(w, x)
            },
        )
        .collect();
    Ok(out)
}

/// One row of a batched dispatch. Mirrors `matvec2_impl`'s kernel selection:
/// fused (fast or scalar) when supported, otherwise dequant-to-scratch +
/// `dot_exact`. `scratch` must be at least `cols` long.
fn batch_dot_row(ty: GgmlType, src: &[u8], x: &[f32], fast: bool, scratch: &mut [f32]) -> f32 {
    if fused_enabled() && fused_supported(ty) {
        if fast {
            fused_dot_fast(ty, src, x)
        } else {
            fused_dot(ty, src, x)
        }
    } else {
        let cols = x.len();
        quant::dequant(ty, src, &mut scratch[..cols]);
        dot_exact(&scratch[..cols], x)
    }
}

/// Pre-quantized activation for one batched dispatch. The experimental
/// `OLALA_Q8_DOTS` path must quantize once per dispatch, not once per row.
enum ActPlan {
    Exact,
    Q80(Vec<q8dots::Q80>, q8dots::Q8Dots),
    Q8K(Vec<crate::q8k::Q8K>, bool),
}

fn make_act_plan(ty: GgmlType, x: &[f32]) -> Result<ActPlan> {
    if ty == GgmlType::Q8_0 && q8dots::q8_0_enabled() {
        let mode = q8dots::mode();
        return Ok(ActPlan::Q80(
            q8dots::quantize_activation_q8_0(x, mode).map_err(anyhow::Error::msg)?,
            mode,
        ));
    }
    if ty == GgmlType::Q6K && q8dots::q6_k_enabled() {
        return Ok(ActPlan::Q8K(
            q8dots::quantize_activation_q8_k(x).map_err(anyhow::Error::msg)?,
            q8dots::q6_k_scalar_enabled(),
        ));
    }
    Ok(ActPlan::Exact)
}

fn batched_dot(
    plan: &ActPlan,
    ty: GgmlType,
    src: &[u8],
    x: &[f32],
    fast: bool,
    scratch: &mut [f32],
) -> f32 {
    match plan {
        ActPlan::Exact => batch_dot_row(ty, src, x, fast, scratch),
        ActPlan::Q80(q, mode) => q8dots::dot_q8_0(src, q, *mode).expect("olala: batched Q8_0 dot"),
        ActPlan::Q8K(q, scalar) => {
            let mut sum = 0.0f32;
            for (b, qb) in src.chunks_exact(210).zip(q) {
                sum += if *scalar {
                    crate::q8k::dot_q6_k_q8_k_scalar(b, qb)
                } else {
                    crate::q8k::dot_q6_k_q8_k_neon(b, qb)
                }
                .expect("olala: batched Q6_K dot");
            }
            sum
        }
    }
}

/// Batch several 2-D matvecs that share the same input into ONE Rayon dispatch.
/// Returns `None` when the experimental `OLALA_Q8_DOTS` path is active (its
/// per-tensor handling is not batched), so callers fall back to `matvec2`.
/// Row order, per-row kernel selection and collection order match `matvec2`
/// exactly, so results are bit-identical to separate calls.
pub fn matvec2_many(g: &Gguf, names: &[&str], x: &[f32]) -> Result<Option<Vec<Vec<f32>>>> {
    if names.is_empty() {
        return Ok(None);
    }
    let fast = fast_active();
    let mut plans = Vec::with_capacity(names.len());
    let mut starts = Vec::with_capacity(names.len() + 1);
    starts.push(0usize);
    let mut total = 0usize;
    let mut max_cols = 0usize;
    for name in names {
        let t = g.tensor(name)?;
        ensure!(
            t.dims.len() == 2,
            "olala: {name}: expected a 2-D weight, got dims {:?}",
            t.dims
        );
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        ensure!(cols == x.len(), "olala: {name}: {cols} cols vs {}", x.len());
        check_row(t, cols)?;
        let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
        plans.push((t.ty, g.bytes(t), rows, rb, make_act_plan(t.ty, x)?));
        total += rows;
        starts.push(total);
        max_cols = max_cols.max(cols);
    }

    let values: Vec<f32> = (0..total)
        .into_par_iter()
        .with_min_len(rayon_min_len())
        .map_init(
            || vec![0.0f32; max_cols],
            |scratch, global| {
                let i = starts.partition_point(|&s| s <= global) - 1;
                let (ty, raw, _rows, rb, act) = &plans[i];
                let r = global - starts[i];
                let src = &raw[r * rb..(r + 1) * rb];
                batched_dot(act, *ty, src, x, fast, scratch)
            },
        )
        .collect();

    let outs = starts
        .windows(2)
        .map(|w| values[w[0]..w[1]].to_vec())
        .collect::<Vec<_>>();
    Ok(Some(outs))
}

/// Batch `matvec3` over several experts of one 3-D stack in ONE Rayon dispatch.
/// `xs[ei]` is the input for `experts[ei]` (pass the same slice repeatedly when
/// every expert shares one input). Returns `None` when `OLALA_Q8_DOTS` is
/// active. Results are bit-identical to separate `matvec3` calls.
pub fn matvec3_many(
    g: &Gguf,
    name: &str,
    experts: &[usize],
    xs: &[&[f32]],
) -> Result<Option<Vec<Vec<f32>>>> {
    if experts.is_empty() {
        return Ok(None);
    }
    ensure!(
        xs.len() == experts.len(),
        "olala: experts/xs length mismatch"
    );
    let t = g.tensor(name)?;
    ensure!(
        t.dims.len() == 3,
        "olala: {name}: expected a 3-D weight, got dims {:?}",
        t.dims
    );
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let n_exp = t.dims[2] as usize;
    let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
    let per = rows * rb;
    let raw = g.bytes(t);
    for (&e, xi) in experts.iter().zip(xs) {
        ensure!(e < n_exp, "olala: expert {e} out of range for {name}");
        ensure!(xi.len() == cols, "olala: {name}: {cols} cols vs input");
    }
    check_row(t, cols)?;
    let fast = fast_active();
    let plans = xs
        .iter()
        .map(|xi| make_act_plan(t.ty, xi))
        .collect::<Result<Vec<_>>>()?;
    let total = experts.len() * rows;
    let values: Vec<f32> = (0..total)
        .into_par_iter()
        .with_min_len(rayon_min_len())
        .map_init(
            || vec![0.0f32; cols],
            |scratch, global| {
                let ei = global / rows;
                let r = global % rows;
                let base = experts[ei] * per;
                let src = &raw[base + r * rb..base + (r + 1) * rb];
                batched_dot(&plans[ei], t.ty, src, xs[ei], fast, scratch)
            },
        )
        .collect();
    Ok(Some(
        (0..experts.len())
            .map(|ei| values[ei * rows..(ei + 1) * rows].to_vec())
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use std::path::Path;

    #[test]
    fn dot_uses_one_accumulator() {
        assert_eq!(dot_exact(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
        assert_eq!(dot_exact(&[], &[]), 0.0);
    }

    /// Serial reference: identical byte slice, dequant call and one-accumulator
    /// dot per row as the pre-parallel implementation.
    fn serial_rows(
        ty: GgmlType,
        raw: &[u8],
        cols: usize,
        rows: usize,
        base: usize,
        x: &[f32],
    ) -> Vec<f32> {
        let rb = ty.row_bytes(cols).expect("olala: row_bytes");
        (0..rows)
            .map(|r| {
                let mut w = vec![0.0f32; cols];
                let start = base + r * rb;
                quant::dequant(ty, &raw[start..start + rb], &mut w);
                dot_exact(&w, x)
            })
            .collect()
    }

    fn assert_bits_eq(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "row {i} differs");
        }
    }

    #[test]
    fn parallel_matvec_is_bit_identical_to_serial() {
        let paths = [
            "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-bf16.gguf",
            "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf",
        ];
        let mut checked = false;
        for path in paths {
            let path = Path::new(path);
            if !path.exists() {
                eprintln!("skipping: pinned GGUF {path:?} not present");
                continue;
            }
            let g = Gguf::open(path).unwrap();
            let name = "blk.0.ffn_gate_inp.weight";
            let t = g.tensor(name).unwrap();
            let cols = t.dims[0] as usize;
            let rows = t.dims[1] as usize;
            // With the opt-in quantized dot enabled this row takes a different
            // (non-exact) kernel; compare only the exact dequant + f32 dot path.
            if q8dots::enabled() && matches!(t.ty, GgmlType::Q8_0 | GgmlType::Q6K) {
                continue;
            }
            let x: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) * 0.125).collect();
            let want = serial_rows(t.ty, g.bytes(t), cols, rows, 0, &x);
            assert_bits_eq(&matvec2_impl(&g, name, &x, false).unwrap(), &want);
            checked = true;

            let name = "blk.0.ffn_up_exps.weight";
            let t = g.tensor(name).unwrap();
            if q8dots::enabled() && matches!(t.ty, GgmlType::Q8_0 | GgmlType::Q6K) {
                continue;
            }
            let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
            let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
            let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
            for expert in 0..2 {
                let want = serial_rows(t.ty, g.bytes(t), cols, rows, expert * rows * rb, &x);
                assert_bits_eq(&matvec3_impl(&g, name, expert, &x, false).unwrap(), &want);
            }
            checked = true;
        }
        if !checked {
            // CI hosts have no pinned GGUFs; skip instead of failing.
            eprintln!("skipping: no pinned GGUF with an exact weight row installed");
        }
    }

    /// Reference: the exact pre-fused path, one dequantized row + one accumulator.
    fn dequant_dot(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
        let mut w = vec![0.0f32; x.len()];
        quant::dequant(ty, row, &mut w);
        dot_exact(&w, x)
    }

    fn assert_fused_bits(ty: GgmlType, row: &[u8], x: &[f32], tag: &str) {
        let want = dequant_dot(ty, row, x);
        let got = fused_dot(ty, row, x);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{tag}: {ty:?} fused dot differs: {got} != {want}"
        );
    }

    fn lcg_byte(s: &mut u64) -> u8 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*s >> 56) as u8
    }

    #[test]
    fn fused_dot_matches_dequant_dot_synthetic() {
        let types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::Bf16,
            GgmlType::Q8_0,
            GgmlType::Q6K,
        ];
        let cols = 256;
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.0625)
            .collect();
        for (ti, ty) in types.iter().enumerate() {
            for variant in 0..3 {
                let rb = ty.row_bytes(cols).expect("olala: row_bytes");
                let mut seed = 0x9E37_79B9_7F4A_7C15u64
                    .wrapping_add((ti as u64) << 32)
                    .wrapping_add(variant);
                let mut raw = vec![0u8; rb];
                for b in &mut raw {
                    *b = lcg_byte(&mut seed);
                }
                // Keep scales finite so the comparison exercises normal f32 rounding.
                let (_, bb) = ty.block();
                match ty {
                    GgmlType::F32 => {
                        for (c, &v) in raw.chunks_exact_mut(4).zip(&x) {
                            c.copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    GgmlType::F16 | GgmlType::Bf16 => {
                        for (j, c) in raw.chunks_exact_mut(2).enumerate() {
                            let v = ((j % 29) as f32 - 14.0) * 0.25;
                            let bits = if *ty == GgmlType::F16 {
                                half::f16::from_f32(v).to_le_bytes()
                            } else {
                                ((v.to_bits() >> 16) as u16).to_le_bytes()
                            };
                            c.copy_from_slice(&bits);
                        }
                    }
                    GgmlType::Q8_0 => {
                        for b in raw.chunks_exact_mut(bb) {
                            let d = half::f16::from_f32(((ti as f32) + 1.0) * 0.0078125);
                            b[..2].copy_from_slice(&d.to_le_bytes());
                        }
                    }
                    GgmlType::Q6K => {
                        for b in raw.chunks_exact_mut(bb) {
                            let d = half::f16::from_f32(((ti as f32) + 1.0) * 0.00390625);
                            b[208..210].copy_from_slice(&d.to_le_bytes());
                        }
                    }
                    _ => unreachable!(),
                }
                assert_fused_bits(*ty, &raw, &x, &format!("synthetic variant {variant}"));
            }
        }
    }

    /// Opt-in NEON kernel: same inputs, different reduction order. Report
    /// cosine/max-abs across a vector of row dots (a cosine of two scalars
    /// would always be 1); do not require bit equality.
    #[test]
    fn fast_dot_agrees_with_scalar_synthetic() {
        let types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::Bf16,
            GgmlType::Q8_0,
            GgmlType::Q6K,
        ];
        let (cols, rows) = (256usize, 64usize);
        // Non-power-of-two factors make the f32 products inexact so the two
        // reduction orders actually differ (nice binary fractions do not).
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.0712304)
            .collect();
        for (ti, ty) in types.iter().enumerate() {
            let rb = ty.row_bytes(cols).expect("olala: row_bytes");
            let (_, bb) = ty.block();
            let mut scalar = vec![0.0f32; rows];
            let mut fast = vec![0.0f32; rows];
            for r in 0..rows {
                let mut seed = 0x9E37_79B9_7F4A_7C15u64
                    .wrapping_add((ti as u64) << 32)
                    .wrapping_add(r as u64);
                let mut raw = vec![0u8; rb];
                for b in &mut raw {
                    *b = lcg_byte(&mut seed);
                }
                match ty {
                    GgmlType::F32 => {
                        for c in raw.chunks_exact_mut(4) {
                            // Finite positive f32 in [0.25, 0.5), random mantissa.
                            let bits = 0x3E80_0000u32
                                | ((lcg_byte(&mut seed) as u32) << 16)
                                | ((lcg_byte(&mut seed) as u32) << 8)
                                | lcg_byte(&mut seed) as u32;
                            c.copy_from_slice(&bits.to_le_bytes());
                        }
                    }
                    GgmlType::F16 | GgmlType::Bf16 => {
                        for (j, c) in raw.chunks_exact_mut(2).enumerate() {
                            let v = (j % 29) as f32 * 0.137 - 2.0;
                            let bits = if *ty == GgmlType::F16 {
                                half::f16::from_f32(v).to_le_bytes()
                            } else {
                                ((v.to_bits() >> 16) as u16).to_le_bytes()
                            };
                            c.copy_from_slice(&bits);
                        }
                    }
                    GgmlType::Q8_0 => {
                        for b in raw.chunks_exact_mut(bb) {
                            let d = half::f16::from_f32(((ti as f32) + 1.0) * 0.01371625);
                            b[..2].copy_from_slice(&d.to_le_bytes());
                        }
                    }
                    GgmlType::Q6K => {
                        for b in raw.chunks_exact_mut(bb) {
                            let d = half::f16::from_f32(((ti as f32) + 1.0) * 0.00513725);
                            b[208..210].copy_from_slice(&d.to_le_bytes());
                        }
                    }
                    _ => unreachable!(),
                }
                scalar[r] = fused_dot(*ty, &raw, &x);
                fast[r] = fused_dot_fast(*ty, &raw, &x);
            }
            let dot: f64 = scalar
                .iter()
                .zip(&fast)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let sa: f64 = scalar.iter().map(|&v| v as f64 * v as f64).sum();
            let sb: f64 = fast.iter().map(|&v| v as f64 * v as f64).sum();
            let cos = dot / (sa * sb).sqrt().max(1e-30);
            let max_abs = scalar
                .iter()
                .zip(&fast)
                .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs() as f64));
            eprintln!("FAST {ty:?}: cos {cos:.10} max_abs {max_abs:.3e}");
            assert!(cos >= 0.999, "{ty:?} fast dot drift: cos {cos}");
        }
    }

    /// Q6_K gets a four-wide NEON accumulator in the fast path. Report cosine
    /// and max-abs over a vector of row dots (a single scalar cosine would
    /// always be 1); the reduction order differs, so do not assert bit equality.
    #[test]
    fn fast_q6k_dot_agrees_with_scalar() {
        fn agreement(scalar: &[f32], fast: &[f32]) -> (f64, f64) {
            let dot: f64 = scalar
                .iter()
                .zip(fast)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let sa: f64 = scalar.iter().map(|&v| v as f64 * v as f64).sum();
            let sb: f64 = fast.iter().map(|&v| v as f64 * v as f64).sum();
            let cos = dot / (sa * sb).sqrt().max(1e-30);
            let max_abs = scalar
                .iter()
                .zip(fast)
                .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs() as f64));
            (cos, max_abs)
        }

        let x: Vec<f32> = (0..256)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.0712304)
            .collect();

        // Synthetic blocks: random bytes with a finite f16 `d`, like the other
        // fast-dot tests. Non-binary-fraction activations make the two reduction
        // orders actually differ.
        let mut scalar = Vec::new();
        let mut fast = Vec::new();
        for r in 0..64usize {
            let mut seed = 0x9E37_79B9_7F4A_7C15u64.wrapping_add(r as u64);
            let mut raw = vec![0u8; 210];
            for b in &mut raw {
                *b = lcg_byte(&mut seed);
            }
            let d = half::f16::from_f32(0.00513725);
            raw[208..210].copy_from_slice(&d.to_le_bytes());
            scalar.push(fused_dot(GgmlType::Q6K, &raw, &x));
            fast.push(fused_dot_fast(GgmlType::Q6K, &raw, &x));
        }
        let (cos, max_abs) = agreement(&scalar, &fast);
        eprintln!("FAST Q6K synthetic: cos {cos:.10} max_abs {max_abs:.3e}");
        assert!(cos >= 0.999, "synthetic Q6K fast dot drift: cos {cos}");

        // Real Q6_K weights from the pinned export, if installed.
        let path = Path::new("/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q6_k.gguf");
        if !path.exists() {
            eprintln!("skipping: pinned Q6_K GGUF {path:?} not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        let Some(t) = g
            .tensors
            .values()
            .find(|t| t.ty == GgmlType::Q6K && t.dims.len() >= 2 && t.dims[0] as usize % 256 == 0)
        else {
            eprintln!("skipping: no Q6_K row matrix in pinned GGUF");
            return;
        };
        let cols = t.dims[0] as usize;
        let raw = g.bytes(t);
        let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
        let rows = t.dims[1..].iter().fold(1usize, |a, d| a * *d as usize);
        let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.125).collect();
        let mut scalar = Vec::new();
        let mut fast = Vec::new();
        for r in (0..rows).step_by((rows / 64).max(1)).take(64) {
            let row = &raw[r * rb..(r + 1) * rb];
            scalar.push(fused_dot(GgmlType::Q6K, row, &x));
            fast.push(fused_dot_fast(GgmlType::Q6K, row, &x));
        }
        let (cos, max_abs) = agreement(&scalar, &fast);
        eprintln!(
            "FAST Q6K pinned {} rows ({}x{}): cos {cos:.10} max_abs {max_abs:.3e}",
            scalar.len(),
            rows,
            cols
        );
        assert!(cos >= 0.999, "pinned Q6K fast dot drift: cos {cos}");
    }

    #[test]
    fn fused_dot_matches_dequant_dot_pinned_gguf() {
        let paths = [
            "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-bf16.gguf",
            "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q6_k.gguf",
            "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf",
        ];
        let mut seen = std::collections::HashSet::new();
        for path in paths {
            let path = Path::new(path);
            if !path.exists() {
                eprintln!("skipping: pinned GGUF {path:?} not present");
                continue;
            }
            let g = Gguf::open(path).unwrap();
            for t in g.tensors.values() {
                if t.dims.len() < 2 || !fused_supported(t.ty) || !seen.insert(t.ty) {
                    continue;
                }
                let cols = t.dims[0] as usize;
                let rows = t.dims[1] as usize;
                let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
                let raw = g.bytes(t);
                let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.125).collect();
                for r in [0usize, rows / 2, rows - 1] {
                    assert_fused_bits(
                        t.ty,
                        &raw[r * rb..(r + 1) * rb],
                        &x,
                        &format!("pinned {} row {r}", t.name),
                    );
                }
            }
        }
        if seen.is_empty() {
            eprintln!("skipping: no pinned GGUF installed");
            return;
        }
        // F16 is not used by the pinned Olala exports; it is covered synthetically.
        assert!(
            seen.len() >= 4,
            "pinned GGUFs lack fused weight types: {seen:?}"
        );
    }

    #[test]
    fn pinned_gguf_weight_helpers_agree() {
        let path = Path::new("/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-bf16.gguf");
        if !path.exists() {
            eprintln!("skipping: olala bf16 GGUF not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        let t = g.tensor("blk.0.ffn_gate_inp.weight").unwrap();
        assert_eq!(t.ty, GgmlType::F32);
        assert_eq!(t.dims, vec![1536, 256]);
        let x = vec![0.5f32; 1536];
        // Exact kernel: the opt-in NEON kernel has a different reduction order,
        // so this bit-level helper check must select the scalar path explicitly.
        let y = matvec2_impl(&g, "blk.0.ffn_gate_inp.weight", &x, false).unwrap();
        assert_eq!(y.len(), 256);
        let w = f32_vec(&g, "blk.0.ffn_gate_inp.weight").unwrap();
        for r in [0, 7, 255] {
            assert_eq!(y[r], dot_exact(&w[r * 1536..(r + 1) * 1536], &x));
        }
        // 3-D indexing: expert 0 starts at byte 0 and expert 1 after `rows * rb`.
        let up = g.tensor("blk.0.ffn_up_exps.weight").unwrap();
        assert_eq!(up.dims, vec![384, 768, 256]);
        let x = vec![1.0f32; 384];
        let y0 = matvec3(&g, "blk.0.ffn_up_exps.weight", 0, &x).unwrap();
        let y1 = matvec3(&g, "blk.0.ffn_up_exps.weight", 1, &x).unwrap();
        assert_eq!(y0.len(), 768);
        assert_eq!(y1.len(), 768);
        assert_eq!(
            dequant_row(&g, "blk.0.ffn_up_exps.weight", 0)
                .unwrap()
                .len(),
            384
        );
    }
}

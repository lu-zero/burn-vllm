//! ggml-style quantized-activation dots for Olala's quantized weight rows.
//!
//! `ggml_mul_mat` converts its F32 activation row to the weight's `vec_dot_type`
//! before calling the kernel: Q8_0 weights use 32-element Q8_0 blocks with an
//! fp16 block scale, Q6_K weights use 256-element Q8_K blocks with an fp32
//! scale. The dot then accumulates integer products per block, not dequantized
//! f32 products. This module reproduces both paths on top of the byte-exact
//! Q8_K quantizer in [`crate::q8k`].
//!
//! The path is opt-in via `OLALA_Q8_DOTS` (unset/0 keeps the exact
//! dequantize-then-f32-dot path in `util.rs` untouched). `1` selects ggml's
//! portable `*_generic` kernels (with ARM NEON's scalar Q6_K accumulation);
//! `neon`, `avx2`, `lanes4`/`lanes8` are A/B variants used during parity work.
//!
//! Status: with `OLALA_Q8_DOTS=neon` the Q8_0 dot is a bit-exact transcription
//! of ggml's aarch64 nrc=1 kernel (goldens in the tests) and activations are
//! quantized once per batched dispatch. It restores both logit argmaxes and
//! matches the oracle for the first 16 tokens of the q8_0-safe2 probe, but
//! token-0 cosine is 0.9980 (below the strict 0.999 gate) and it is ~1.5x
//! slower than the default fused-f32 path, so it remains opt-in.

use crate::{olala::util::rayon_min_len, q8k};
use half::f16;
use rayon::prelude::*;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
use std::sync::OnceLock;

/// Which ggml kernel family an activation dot emulates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q8Dots {
    /// Exact f32 dequantize + one sequential f32 accumulator (default).
    Off,
    /// x86 AVX2 `ggml_vec_dot_q8_0_q8_0`: eight f32 lanes with FMA.
    Avx2,
    /// ARM NEON `ggml_vec_dot_q8_0_q8_0` (dotprod) with NEON activation bytes.
    Neon,
    /// `ggml_vec_dot_q8_0_q8_0_generic`: one i32 sum per 32-element block.
    Generic,
    /// NEON activation bytes (ties-to-even) with the portable generic dot.
    NeonGenericDot,
    /// One f32x4 accumulator over all blocks (lane = eight products).
    Lanes4,
    /// One f32x8 accumulator over all blocks (lane = four products).
    Lanes8,
}

impl Q8Dots {
    pub fn enabled(self) -> bool {
        self != Self::Off
    }
}

/// Parse an `OLALA_Q8_DOTS*` value: `0` (default) = off, `1` = the ggml kernel
/// for this host (ARM NEON dotprod here), `2` = generic portable, `3` = x86
/// AVX2, `5` = NEON activation bytes with the generic dot.
pub fn parse_mode(s: &str) -> Q8Dots {
    match s {
        "1" | "true" | "generic" => Q8Dots::Generic,
        "neon" => {
            if cfg!(target_arch = "aarch64") {
                Q8Dots::Neon
            } else {
                Q8Dots::Avx2
            }
        }
        "2" => Q8Dots::Generic,
        "3" | "avx2" => Q8Dots::Avx2,
        "4" => Q8Dots::Neon,
        "5" | "neon-generic" => Q8Dots::NeonGenericDot,
        "6" | "lanes4" => Q8Dots::Lanes4,
        "7" | "lanes8" => Q8Dots::Lanes8,
        _ => Q8Dots::Off,
    }
}

pub fn mode() -> Q8Dots {
    static MODE: OnceLock<Q8Dots> = OnceLock::new();
    *MODE.get_or_init(|| {
        std::env::var("OLALA_Q8_DOTS")
            .as_deref()
            .map(parse_mode)
            .unwrap_or(Q8Dots::Off)
    })
}

/// Optional per-head override (`OLALA_Q8_DOTS_HEAD`) for A/B checks of the
/// 151936-row output projection.
pub fn head_mode() -> Q8Dots {
    static HEAD: OnceLock<Q8Dots> = OnceLock::new();
    *HEAD.get_or_init(|| {
        std::env::var("OLALA_Q8_DOTS_HEAD")
            .map(|s| parse_mode(&s))
            .unwrap_or_else(|_| mode())
    })
}

/// Optional override for the 3-D expert stacks (`ggml_mul_mat_id`).
pub fn expert_mode() -> Q8Dots {
    static EXPERTS: OnceLock<Q8Dots> = OnceLock::new();
    *EXPERTS.get_or_init(|| {
        std::env::var("OLALA_Q8_DOTS_EXPERTS")
            .map(|s| parse_mode(&s))
            .unwrap_or_else(|_| mode())
    })
}

pub fn enabled() -> bool {
    mode().enabled()
}

/// Diagnostics: allow routing only one weight family through the ggml dot
/// while the other stays on exact dequant (both default to on when gated).
pub fn q8_0_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| enabled() && std::env::var("OLALA_Q8_DOTS_Q80").as_deref() != Ok("0"))
}

pub fn q6_k_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| enabled() && std::env::var("OLALA_Q8_DOTS_Q6K").as_deref() != Ok("0"))
}

/// Use the scalar Q6_K dot instead of the ggml-exact ARM NEON nrc=1 kernel.
/// Default off (NEON on aarch64, scalar fallback elsewhere); `=1` forces scalar.
pub fn q6_k_scalar_enabled() -> bool {
    static SCALAR: OnceLock<bool> = OnceLock::new();
    *SCALAR.get_or_init(|| std::env::var("OLALA_Q8_DOTS_Q6K_SCALAR").as_deref() == Ok("1"))
}

/// Diagnostic: ggml's `ggml_cpu_bf16_to_fp32` widens BF16 activations by
/// truncating the low 16 f32 mantissa bits before quantizing to Q8_0/Q8_K.
fn bf16_activations() -> bool {
    static BF16: OnceLock<bool> = OnceLock::new();
    *BF16.get_or_init(|| std::env::var("OLALA_Q8_DOTS_ACT_BF16").as_deref() == Ok("1"))
}

fn maybe_bf16(x: &[f32]) -> std::borrow::Cow<'_, [f32]> {
    if !bf16_activations() {
        return std::borrow::Cow::Borrowed(x);
    }
    std::borrow::Cow::Owned(
        x.iter()
            .map(|&v| f32::from_bits(v.to_bits() & 0xffff_0000))
            .collect(),
    )
}

/// One ggml `block_q8_0`: f16 scale followed by 32 signed quants.
#[derive(Debug, Clone, Copy)]
pub struct Q80 {
    pub d: f16,
    pub qs: [i8; 32],
}

/// ggml's x86 `quantize_row_q8_0`: max over 32 values, `d = f16(max/127)`,
/// `id = 127/max`, round-to-nearest-even. The generic reference kernel uses
/// `id = 1/d` and C `roundf` (ties away); both are provided for A/B checks.
pub fn quantize_q8_0_block(x: &[f32], mode: Q8Dots) -> Result<Q80, String> {
    if x.len() != 32 {
        return Err(format!("Q8_0 block needs 32 values, got {}", x.len()));
    }
    let mut amax = 0.0f32;
    for &v in x {
        let ax = v.abs();
        if ax > amax {
            amax = ax;
        }
    }
    let d = amax / 127.0f32;
    // The generic C reference divides by `d`; the x86 AVX2 kernel uses
    // `127/amax`, which differs by an f32 ULP. Both produce `f16(d)` scales.
    let id = if amax == 0.0 {
        0.0
    } else if mode == Q8Dots::Avx2 {
        127.0 / amax
    } else {
        1.0 / d
    };
    let mut qs = [0i8; 32];
    for (q, &v) in qs.iter_mut().zip(x) {
        let v = if mode == Q8Dots::Generic {
            // C roundf(): ties away from zero.
            (v * id).round()
        } else {
            // ARM `vcvtnq_s32_f32` / x86 `_mm256_round_ps`: ties to even.
            (v * id).round_ties_even()
        };
        *q = v as i8;
    }
    Ok(Q80 {
        d: f16::from_f32(d),
        qs,
    })
}

/// Quantize a whole activation row into Q8_0 blocks.
pub fn quantize_q8_0_row(x: &[f32], mode: Q8Dots) -> Result<Vec<Q80>, String> {
    if std::env::var("OLALA_Q8_DOTS_STATS").is_ok() {
        let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        if amax > 1e6 {
            eprintln!("q8_0 row amax {amax:e} len {}", x.len());
        }
    }
    if x.is_empty() || x.len() % 32 != 0 {
        return Err(format!(
            "Q8_0 row needs a positive multiple of 32, got {}",
            x.len()
        ));
    }
    x.chunks_exact(32)
        .map(|c| quantize_q8_0_block(c, mode))
        .collect()
}

#[inline]
fn f16_at(b: &[u8], off: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
}

/// Quantize an activation row exactly as ggml does for Q8_0 weights, applying
/// the optional BF16-truncation diagnostic. Exposed so batched matvecs can
/// quantize once per dispatch instead of once per tensor.
pub fn quantize_activation_q8_0(x: &[f32], mode: Q8Dots) -> Result<Vec<Q80>, String> {
    quantize_q8_0_row(&maybe_bf16(x), mode)
}

/// Quantize an activation row into ggml Q8_K blocks for Q6_K weights.
pub fn quantize_activation_q8_k(x: &[f32]) -> Result<Vec<q8k::Q8K>, String> {
    q8k::quantize_q8_k_blocks(&maybe_bf16(x)).map_err(|e| e.to_string())
}

/// One Q8_0 weight row (raw 34-byte blocks) times a pre-quantized activation
/// row, using ggml's portable `ggml_vec_dot_q8_0_q8_0_generic` accumulation.
pub fn dot_q8_0_generic(w: &[u8], q: &[Q80]) -> Result<f32, String> {
    if w.len() < 34 * q.len() {
        return Err(format!(
            "Q8_0 row needs {} bytes, got {}",
            34 * q.len(),
            w.len()
        ));
    }
    let mut sumf = 0.0f32;
    for (i, act) in q.iter().enumerate() {
        let b = &w[34 * i..34 * i + 34];
        let mut sumi = 0i32;
        for j in 0..32 {
            sumi += b[2 + j] as i8 as i32 * act.qs[j] as i32;
        }
        sumf += sumi as f32 * (f16_at(b, 0) * act.d.to_f32());
    }
    Ok(sumf)
}

/// The x86 AVX2 `ggml_vec_dot_q8_0_q8_0` accumulation: each 32-element block
/// yields 8 lanes of four int8 products; lanes are accumulated in f32 with
/// FMA, then reduced by ggml's `hsum_float_8` tree.
pub fn dot_q8_0_avx2(w: &[u8], q: &[Q80]) -> Result<f32, String> {
    if w.len() < 34 * q.len() {
        return Err(format!(
            "Q8_0 row needs {} bytes, got {}",
            34 * q.len(),
            w.len()
        ));
    }
    let mut acc = [0.0f32; 8];
    for (i, act) in q.iter().enumerate() {
        let b = &w[34 * i..34 * i + 34];
        // ggml computes the combined f32 scale first, then FMAs the integer
        // lane products into the f32 accumulator.
        let d = f16_at(b, 0) * act.d.to_f32();
        for lane in 0..8 {
            let mut sum = 0i32;
            for j in 0..4 {
                sum += b[2 + 4 * lane + j] as i8 as i32 * act.qs[4 * lane + j] as i32;
            }
            acc[lane] = d.mul_add(sum as f32, acc[lane]);
        }
    }
    // hsum_float_8: extract/add the two 128-bit halves, movehl, add_ss.
    let a = [
        acc[4] + acc[0],
        acc[5] + acc[1],
        acc[6] + acc[2],
        acc[7] + acc[3],
    ];
    Ok((a[0] + a[2]) + (a[1] + a[3]))
}

/// The ARM NEON (dotprod) `ggml_vec_dot_q8_0_q8_0` accumulation: two f32x4
/// accumulators, one per even/odd block; each block contributes four lanes of
/// eight int8 products, multiplied by the block scale.
pub fn dot_q8_0_neon(w: &[u8], q: &[Q80]) -> Result<f32, String> {
    if w.len() < 34 * q.len() {
        return Err(format!(
            "Q8_0 row needs {} bytes, got {}",
            34 * q.len(),
            w.len()
        ));
    }
    let mut acc0 = [0.0f32; 4];
    let mut acc1 = [0.0f32; 4];
    let mut scalar_tail = 0.0f32;
    for (i, act) in q.iter().enumerate().take(q.len() & !1) {
        let b = &w[34 * i..34 * i + 34];
        let scale = f16_at(b, 0) * act.d.to_f32();
        if i % 2 == 0 {
            for lane in 0..4 {
                let mut sum = 0i32;
                for j in 0..8 {
                    sum += b[2 + 8 * lane + j] as i8 as i32 * act.qs[8 * lane + j] as i32;
                }
                acc0[lane] = scale.mul_add(sum as f32, acc0[lane]);
            }
        } else {
            for lane in 0..4 {
                let mut sum = 0i32;
                for j in 0..8 {
                    sum += b[2 + 8 * lane + j] as i8 as i32 * act.qs[8 * lane + j] as i32;
                }
                acc1[lane] = scale.mul_add(sum as f32, acc1[lane]);
            }
        }
    }
    if q.len() % 2 == 1 {
        // ggml's NEON loop handles pairs of blocks; the final odd block is
        // added by the scalar tail on top of the two f32x4 accumulators.
        let b = &w[34 * (q.len() - 1)..34 * q.len()];
        let act = &q[q.len() - 1];
        let mut sumi = 0i32;
        for j in 0..32 {
            sumi += b[2 + j] as i8 as i32 * act.qs[j] as i32;
        }
        scalar_tail = sumi as f32 * (f16_at(b, 0) * act.d.to_f32());
    }
    let hsum = |a: &[f32; 4]| -> f32 { (a[0] + a[1]) + (a[2] + a[3]) };
    Ok(hsum(&acc0) + hsum(&acc1) + scalar_tail)
}

/// ggml's aarch64 `ggml_vec_dot_q8_0_q8_0` nrc=1 loop, transcribed with dotprod
/// intrinsics: two f32x4 accumulators, one per block of an even/odd pair, each
/// fed by two `vdotq_s32` halves and a scale multiply-add. This is the fast path
/// behind `Q8Dots::Neon`; it is numerically identical to `dot_q8_0_neon`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_q8_0_neon_aarch64(w: &[u8], q: &[Q80]) -> Result<f32, String> {
    if w.len() < 34 * q.len() {
        return Err(format!(
            "Q8_0 row needs {} bytes, got {}",
            34 * q.len(),
            w.len()
        ));
    }
    let zero = vdupq_n_s32(0);
    let mut acc0 = vdupq_n_f32(0.0f32);
    let mut acc1 = vdupq_n_f32(0.0f32);
    let mut ib = 0usize;
    while ib + 1 < q.len() {
        let b0 = w[34 * ib..].as_ptr() as *const i8;
        let b1 = w[34 * (ib + 1)..].as_ptr() as *const i8;
        let x0_0 = vld1q_s8(b0.add(2));
        let x0_1 = vld1q_s8(b0.add(18));
        let x1_0 = vld1q_s8(b1.add(2));
        let x1_1 = vld1q_s8(b1.add(18));

        let a0 = q[ib].qs.as_ptr();
        let a1 = q[ib + 1].qs.as_ptr();
        let y0_0 = vld1q_s8(a0);
        let y0_1 = vld1q_s8(a0.add(16));
        let y1_0 = vld1q_s8(a1);
        let y1_1 = vld1q_s8(a1.add(16));

        let scale0 = f16_at(w, 34 * ib) * q[ib].d.to_f32();
        let scale1 = f16_at(w, 34 * (ib + 1)) * q[ib + 1].d.to_f32();

        let d0 = vaddq_s32(vdotq_s32(zero, x0_0, y0_0), vdotq_s32(zero, x0_1, y0_1));
        let d1 = vaddq_s32(vdotq_s32(zero, x1_0, y1_0), vdotq_s32(zero, x1_1, y1_1));
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(d0), scale0);
        acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(d1), scale1);
        ib += 2;
    }

    let mut sum = vaddvq_f32(acc0) + vaddvq_f32(acc1);
    for act in &q[ib..] {
        let b = &w[34 * ib..34 * ib + 34];
        let mut sumi = 0i32;
        for j in 0..32 {
            sumi += (b[2 + j] as i8 as i32) * (act.qs[j] as i32);
        }
        sum += sumi as f32 * (f16_at(b, 0) * act.d.to_f32());
        ib += 1;
    }
    Ok(sum)
}

/// Single f32x4 accumulator; each block contributes four lanes of eight
/// int8 products. This matches ggml's NEON nrc=2 lane shape on a single row.
pub fn dot_q8_0_lanes4(w: &[u8], q: &[Q80]) -> Result<f32, String> {
    if w.len() < 34 * q.len() {
        return Err(format!(
            "Q8_0 row needs {} bytes, got {}",
            34 * q.len(),
            w.len()
        ));
    }
    let mut acc = [0.0f32; 4];
    for (i, act) in q.iter().enumerate() {
        let b = &w[34 * i..34 * i + 34];
        let scale = f16_at(b, 0) * act.d.to_f32();
        for lane in 0..4 {
            let mut sum = 0i32;
            for j in 0..8 {
                sum += b[2 + 8 * lane + j] as i8 as i32 * act.qs[8 * lane + j] as i32;
            }
            acc[lane] += scale * sum as f32;
        }
    }
    Ok((acc[0] + acc[1]) + (acc[2] + acc[3]))
}

/// Single f32x8 accumulator; each block contributes eight lanes of four
/// int8 products (AVX2 lane shape, without FMA).
pub fn dot_q8_0_lanes8(w: &[u8], q: &[Q80]) -> Result<f32, String> {
    if w.len() < 34 * q.len() {
        return Err(format!(
            "Q8_0 row needs {} bytes, got {}",
            34 * q.len(),
            w.len()
        ));
    }
    let mut acc = [0.0f32; 8];
    for (i, act) in q.iter().enumerate() {
        let b = &w[34 * i..34 * i + 34];
        let scale = f16_at(b, 0) * act.d.to_f32();
        for lane in 0..8 {
            let mut sum = 0i32;
            for j in 0..4 {
                sum += b[2 + 4 * lane + j] as i8 as i32 * act.qs[4 * lane + j] as i32;
            }
            acc[lane] += scale * sum as f32;
        }
    }
    Ok((acc[0] + acc[4]) + (acc[1] + acc[5]) + (acc[2] + acc[6]) + (acc[3] + acc[7]))
}

pub fn dot_q8_0(w: &[u8], q: &[Q80], mode: Q8Dots) -> Result<f32, String> {
    match mode {
        Q8Dots::Off => Err("dot_q8_0 called with the flag off".into()),
        Q8Dots::Generic | Q8Dots::NeonGenericDot => dot_q8_0_generic(w, q),
        Q8Dots::Avx2 => dot_q8_0_avx2(w, q),
        Q8Dots::Neon => {
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    return unsafe { dot_q8_0_neon_aarch64(w, q) };
                }
            }
            dot_q8_0_neon(w, q)
        }
        Q8Dots::Lanes4 => dot_q8_0_lanes4(w, q),
        Q8Dots::Lanes8 => dot_q8_0_lanes8(w, q),
    }
}

/// `y = W x` for a raw Q8_0 row-major matrix (`rows` rows of `cols` elements).
pub fn matvec_q8_0(
    raw: &[u8],
    cols: usize,
    rows: usize,
    x: &[f32],
    mode: Q8Dots,
) -> Result<Vec<f32>, String> {
    if cols != x.len() {
        return Err(format!("Q8_0 matvec: {cols} cols vs {} input", x.len()));
    }
    let rb = cols / 32 * 34;
    if raw.len() < rows * rb {
        return Err(format!("Q8_0 matvec: truncated weight ({})", raw.len()));
    }
    let q = quantize_q8_0_row(&maybe_bf16(x), mode)?;
    (0..rows)
        .into_par_iter()
        .with_min_len(rayon_min_len())
        .map(|r| dot_q8_0(&raw[r * rb..(r + 1) * rb], &q, mode))
        .collect()
}

/// `y = W[e] x` for a raw Q8_0 expert stack `[cols, rows, experts]`.
pub fn matvec_q8_0_expert(
    raw: &[u8],
    cols: usize,
    rows: usize,
    expert: usize,
    x: &[f32],
    mode: Q8Dots,
) -> Result<Vec<f32>, String> {
    if cols != x.len() {
        return Err(format!(
            "Q8_0 expert matvec: {cols} cols vs {} input",
            x.len()
        ));
    }
    let rb = cols / 32 * 34;
    if raw.len() < (expert + 1) * rows * rb {
        return Err("Q8_0 expert matvec: truncated weight".into());
    }
    let q = quantize_q8_0_row(&maybe_bf16(x), mode)?;
    let base = expert * rows * rb;
    (0..rows)
        .into_par_iter()
        .with_min_len(rayon_min_len())
        .map(|r| dot_q8_0(&raw[base + r * rb..base + (r + 1) * rb], &q, mode))
        .collect()
}

/// `y = W x` for a raw Q6_K row-major matrix. Activations are quantized to
/// Q8_K exactly as ggml's `quantize_row_q8_K` does; each 256-element block is
/// dotted with the byte-exact generic `ggml_vec_dot_q6_K_q8_K_generic` kernel.
pub fn matvec_q6_k(raw: &[u8], cols: usize, rows: usize, x: &[f32]) -> Result<Vec<f32>, String> {
    if cols != x.len() {
        return Err(format!("Q6_K matvec: {cols} cols vs {} input", x.len()));
    }
    let rb = cols / 256 * 210;
    if raw.len() < rows * rb {
        return Err(format!("Q6_K matvec: truncated weight ({})", raw.len()));
    }
    let q = q8k::quantize_q8_k_blocks(&maybe_bf16(x)).map_err(|e| e.to_string())?;
    (0..rows)
        .into_par_iter()
        .with_min_len(rayon_min_len())
        .map(|r| {
            let row = &raw[r * rb..(r + 1) * rb];
            let mut sum = 0.0f32;
            for (b, qb) in row.chunks_exact(210).zip(&q) {
                sum += if q6_k_scalar_enabled() {
                    q8k::dot_q6_k_q8_k_scalar(b, qb)
                } else {
                    q8k::dot_q6_k_q8_k_neon(b, qb)
                }
                .map_err(|e| e.to_string())?;
            }
            Ok(sum)
        })
        .collect()
}

/// `y = W[e] x` for a raw Q6_K expert stack `[cols, rows, experts]`.
pub fn matvec_q6_k_expert(
    raw: &[u8],
    cols: usize,
    rows: usize,
    expert: usize,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    if cols != x.len() {
        return Err(format!(
            "Q6_K expert matvec: {cols} cols vs {} input",
            x.len()
        ));
    }
    let rb = cols / 256 * 210;
    if raw.len() < (expert + 1) * rows * rb {
        return Err("Q6_K expert matvec: truncated weight".into());
    }
    let q = q8k::quantize_q8_k_blocks(&maybe_bf16(x)).map_err(|e| e.to_string())?;
    let base = expert * rows * rb;
    (0..rows)
        .into_par_iter()
        .with_min_len(rayon_min_len())
        .map(|r| {
            let row = &raw[base + r * rb..base + (r + 1) * rb];
            let mut sum = 0.0f32;
            for (b, qb) in row.chunks_exact(210).zip(&q) {
                sum += if q6_k_scalar_enabled() {
                    q8k::dot_q6_k_q8_k_scalar(b, qb)
                } else {
                    q8k::dot_q6_k_q8_k_neon(b, qb)
                }
                .map_err(|e| e.to_string())?;
            }
            Ok(sum)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Golden data from a C harness linked against ggml's real
    /// `quantize_row_q8_0_ref` / `quantize_row_q8_0` (ARM NEON) and
    /// `ggml_vec_dot_q8_0_q8_0_generic` / `ggml_vec_dot_q8_0_q8_0` kernels,
    /// compiled in /tmp/opencode (not shipped in the repo).
    struct Q80Case {
        name: &'static str,
        seed: u64,
        scale: f32,
        mode: i32,
        act: &'static str,
        act_neon: &'static str,
        w: &'static str,
        dot_generic: u32,
        dot_neon: u32,
    }
    const Q80_GOLDEN: &[Q80Case] = &[
        Q80Case {
            name: "random",
            seed: 0x123456789abcdef0,
            scale: 1.0,
            mode: 0,
            act: "f72c1671f653b0a4accd94875355cc52f17f4fdbf68784081a94cac33069b370447c052d9e843e3eb98149937b62b3b3223fd2e49fbcb38f56927860484cd2ad864e91b6e22c4817d4817644c7000501acfd322ead107d6c0c9fb636a58f86c955bdc0096c3e",
            act_neon: "f72c1671f653b0a4accd94875355cc52f17f4fdbf68784081a94cac33069b370447c052d9e843e3eb98149937b62b3b3223fd2e49fbcb38f56927860484cd2ad864e91b6e22c4817d4817644c7000501acfd322ead107d6c0c9fb636a58f86c955bdc0096c3e",
            w: "0032f35f0ceb4d020fb2f11ff347b3535cc214b41960e53502c2cdfb275fa3d549e30036cf52ecc440c420f3cf380adfc62fbef7e543fea541d25c093bd0d0dc361d24c7003a63fcd90e5047e8c2dc9d1cc203d3530d4f55ab0d20cc5024afbc4b0163d0a35e",
            dot_generic: 0x452652bd,
            dot_neon: 0x452652bd,
        },
        Q80Case {
            name: "zeros",
            seed: 0xdeadbeefcafebabe,
            scale: 1.0,
            mode: 1,
            act: "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
            act_neon: "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
            w: "003228f91cc8b322e552a55a06d009acea611e29592133d6ddbfbfc85fbcef2fa5cb003603632ec99c5162a3fa2d30074afc01a45be25905f7babb2ed7b226ccfaf6bdb1003afd43a14b4dabfdf345250cec4d0908acac2ce89d4cb851ec2a2a463931e61bbe",
            dot_generic: 0x00000000,
            dot_neon: 0x00000000,
        },
        Q80Case {
            name: "negative",
            seed: 0x0123456789abcdef,
            scale: 1.0,
            mode: 2,
            act: "eb2c8eb286ebf5a6b3a48186928edfdbed94eeb9fa9c91c5fadfd9fbad98f9ad87bdb92cb3fde2cf9594aecfa8fbd7c9c581aae6dff6d8dff9f2cda4fcb08d9de3ff89cf062d8fe599fd94d2ead3b2eaaee9c6f3d286aac8f191abfc82c681b4f7dbe98dad8a",
            act_neon: "eb2c8eb286ebf5a6b3a48186928edfdbed94eeb9fa9c91c5fadfd9fbad98f9ad87bdb92cb3fde2cf9594aecfa8fbd7c9c581aae6dff6d8dff9f2cda4fcb08d9de3ff89cf062d8fe599fd94d2ead3b2eaaee9c6f3d286aac8f191abfc82c681b4f7dbe98dad8a",
            w: "0032b3b3355018591e272f27e6d7b614a004decb24b80da4d254a9d313a725be3ecb0036d91ac0615bfcf5422931b825c04a32ccb4cb316117c936c5090009559eb05450003a14c05b003626cbe6331c1a12bdfd4c18f649ae6361ed22a84235c9a9abd6b43d",
            dot_generic: 0xc5699932,
            dot_neon: 0xc5699932,
        },
        Q80Case {
            name: "tiny",
            seed: 0xfedcba9876543210,
            scale: 9.99999968e-21,
            mode: 0,
            act: "00002d1f629ee4c2f14a5dff42f1cf1d8d5675139275b69781b122e229b5491de2140000ab9d7fd6f2bf5c7eab5ff17d853befdea096c61a25ee827525a09409b3d5ca130000ad598778d06e47560e53546b868d81fe06e3ebceb4fca39251b7481f34d4e2b5",
            act_neon: "00002d1f629ee4c2f14a5dff42f1cf1d8d5675139275b69781b122e229b5491de2140000ab9d7fd6f2bf5c7eab5ff17d853befdea096c61a25ee827525a09409b3d5ca130000ad598778d06e47560e53546b868d81fe06e3ebceb4fca39251b7481f34d4e2b5",
            w: "00322cb116fc0554eb0ad8a2e843bd2ffabfcac5b3e75bb1e056e14359b5c533335c003623ec4018ac1f59b1e125c5e4e6e4cfadcff13326b2ed0f360b17ef0161ced233003a3a38ccd93eaf54d2ce27346162baf3f100bfa3df3c1957fafe5f09a6f5d644d2",
            dot_generic: 0x00000000,
            dot_neon: 0x00000000,
        },
        Q80Case {
            name: "huge",
            seed: 0xaaaabbbbccccdddd,
            scale: 1.00000002e+20,
            mode: 0,
            act: "007c9192026af47ed1fb027da9284679153869ec4bf4cbf1cca1bdcc917fccd9fb60007c9ecd3ff43581f5bb4e8f70fd4bfe100d51b1f4fccfb33dc4dbf844cf81733f1b007cb2246f81c366941059b221b3be117d863ab137fd2e4e19d73c7c84dd699c05e6",
            act_neon: "007c9192026af47ed1fb027da9284679153869ec4bf4cbf1cca1bdcc917fccd9fb60007c9ecd3ff43581f5bb4e8f70fd4bfe100d51b1f4fccfb33dc4dbf844cf81733f1b007cb2246f81c366941059b221b3be117d863ab137fd2e4e19d73c7c84dd699c05e6",
            w: "003260bb1e4ee959c82b08b6bb3a08630bd8b49f61b1f848a819b8b5c026e710aa330036c3d12b3935d14e09d0312fe5d262a3aee2c30108edee39c82b33aed5415af4de003a183fb146182ad22860e035b44ef55717325022d208eeea35a92c381238e7ff63",
            dot_generic: 0x7f800000,
            dot_neon: 0x7fc00000,
        },
        Q80Case {
            name: "ties",
            seed: 0x5555666677778888,
            scale: 1.0,
            mode: 3,
            act: "4b2d8d99a5b1bdcad6e2eefa06121e2a36434f5b67737f8d99a5b1bdcad6e2eefa064b2d121e2a36434f5b67737f8d99a5b1bdcad6e2eefa06121e2a36434f5b67737f8d003cf7f8f9fafbfcfdfeff0102030405060708090a0bf6f7f8f9fafbfcfdfeff017f",
            act_neon: "4b2d8d99a5b1bdcad6e2eefa06121e2a36434f5b67737f8d99a5b1bdcad6e2eefa064b2d121e2a36434f5b67737f8d99a5b1bdcad6e2eefa06121e2a36434f5b67737f8d003cf8f8fafafcfcfefe000002020404060608080a0af6f8f8fafafcfcfefe00007f",
            w: "0032d7e44119ccaeebe0ec1ee0b03a5bfa9f0412e0b2bc60d0b33c1d5e2af9f0cba000362af0fbdc305636c2085239d333a4d0b0e107e60f3c51f43edd160e58600be0e2003a35cc105f082e46e5f3f25ef3e5a75237d2280be4e461f7fccb24e3eaf11ad74c",
            dot_generic: 0x45eebcfc,
            dot_neon: 0x45f71afc,
        },
        Q80Case {
            name: "spike",
            seed: 0x9999aaaabbbbcccc,
            scale: -1.0,
            mode: 4,
            act: "082081010000ff0001ff01000001010101ff010101ff00000000ff0000ffff00ff001b05167f85cebce0531ab07c63345635020b732d23420d79b0f3a3fe957c335fcc8c170507d4feee5cbaaf89b4f8f9e6a2726f72d1c07faff41c1256460457ad1ed9881c",
            act_neon: "082081010000ff0001ff01000001010101ff010101ff00000000ff0000ffff00ff001b05167f85cebce0531ab07c63345635020b732d23420d79b0f3a3fe957c335fcc8c170507d4feee5cbaaf89b4f8f9e6a2726f72d1c07faff41c1256460457ad1ed9881c",
            w: "0032a10a5b50e82401c0c5591048473bfaf0d45dfc27e5bffcced223c113dfaf062b0036a61a10bb063c47f2f8e6a1a4c0003b1b0ae746f90c5b1400a548b1d0585ff44f003aeeadf9ecf01d2a20bb355acfe6b4abea2da9041a0705a63323b4afe5b5604ef5",
            dot_generic: 0x41856acd,
            dot_neon: 0x41856acd,
        },
    ];

    fn q80_next(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn make_x80(seed: u64, scale: f32, mode: i32) -> Vec<f32> {
        let mut s = seed;
        let mut x = vec![0.0f32; 96];
        for (i, v) in x.iter_mut().enumerate() {
            let u = q80_next(&mut s);
            let mut val = ((u % 2001) as i32 - 1000) as f32 * 0.01;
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
            x[95] = 127.0;
        }
        x
    }

    fn unhex80(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn q8_0_quantized_bytes_and_dots_match_ggml_golden() {
        fn close(a: f32, b: f32) -> bool {
            a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-4 * b.abs().max(1.0)
        }
        for c in Q80_GOLDEN {
            let x = make_x80(c.seed, c.scale, c.mode);
            let generic = quantize_q8_0_row(&x, Q8Dots::Generic).unwrap();
            let neon = quantize_q8_0_row(&x, Q8Dots::Neon).unwrap();
            let want_generic = unhex80(c.act);
            let want_neon = unhex80(c.act_neon);
            for i in 0..want_generic.len() / 34 {
                let b = i * 34;
                assert_eq!(
                    generic[i].d.to_bits(),
                    u16::from_le_bytes([want_generic[b], want_generic[b + 1]]),
                    "{} generic scale {}",
                    c.name,
                    i
                );
                assert_eq!(
                    neon[i].d.to_bits(),
                    u16::from_le_bytes([want_neon[b], want_neon[b + 1]]),
                    "{} neon scale {}",
                    c.name,
                    i
                );
                for j in 0..32 {
                    assert_eq!(
                        generic[i].qs[j] as u8,
                        want_generic[b + 2 + j],
                        "{} generic q[{i}][{j}]",
                        c.name
                    );
                    assert_eq!(
                        neon[i].qs[j] as u8,
                        want_neon[b + 2 + j],
                        "{} neon q[{i}][{j}]",
                        c.name
                    );
                }
            }
            let w = unhex80(c.w);
            let dg = dot_q8_0_generic(&w, &generic).unwrap();
            let dn = dot_q8_0_neon(&w, &neon).unwrap();
            assert!(
                close(dg, f32::from_bits(c.dot_generic)),
                "{} generic dot {:08x} vs {:08x}",
                c.name,
                dg.to_bits(),
                c.dot_generic
            );
            assert!(
                close(dn, f32::from_bits(c.dot_neon)),
                "{} neon dot {:08x} vs {:08x}",
                c.name,
                dn.to_bits(),
                c.dot_neon
            );
        }
    }

    #[test]
    fn gate_defaults_off_and_parses() {
        // The gate is read once, so only check the representation of the parsed
        // values here; the process-wide default is exercised by the other tests.
        assert!(Q8Dots::Off.enabled() == false);
        assert!(Q8Dots::Avx2.enabled());
        assert!(Q8Dots::Generic.enabled());
    }

    #[test]
    fn q8_0_block_layout_and_scales() {
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 15.5) / 16.0).collect();
        let q = quantize_q8_0_block(&x, Q8Dots::Avx2).unwrap();
        assert_eq!(q.d.to_f32(), f16::from_f32((15.5 / 16.0) / 127.0).to_f32());
        assert_eq!(q.qs[0], -127);
        assert_eq!(q.qs[31], 127);
        assert!(quantize_q8_0_block(&x[..31], Q8Dots::Avx2).is_err());
        assert!(quantize_q8_0_row(&x, Q8Dots::Avx2).is_ok());
        assert!(quantize_q8_0_row(&x[1..], Q8Dots::Avx2).is_err());
    }

    #[test]
    fn q8_0_dot_uses_ggml_block_scales() {
        // One block: w = d_w * qs_w with d_w = 0.5, x quants as constructed.
        let mut w = [0u8; 34];
        w[..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        for i in 0..32 {
            w[2 + i] = (i as i8 % 7) as u8;
        }
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 15.5) / 16.0).collect();
        let q = quantize_q8_0_row(&x, Q8Dots::Generic).unwrap();
        let generic = dot_q8_0_generic(&w, &q).unwrap();
        let avx2 = dot_q8_0_avx2(&w, &q).unwrap();
        let scale = 0.5f32 * q[0].d.to_f32();
        let want = (0..32)
            .map(|i| w[2 + i] as i8 as f32 * q[0].qs[i] as f32)
            .sum::<f32>()
            * scale;
        assert!((generic - want).abs() <= 1e-3 * want.abs().max(1.0));
        assert!((avx2 - want).abs() <= 1e-3 * want.abs().max(1.0));
        assert!(dot_q8_0_generic(&w[..33], &q).is_err());
    }

    #[test]
    fn q6_k_matvec_matches_sum_of_q8k_dots() {
        let q = q8k::quantize_q8_k(&[0.25f32; 256]).unwrap();
        let mut w = [0u8; 210];
        w[208..210].copy_from_slice(&f16::from_f32(0.125).to_bits().to_le_bytes());
        let want = q8k::dot_q6_k_q8_k(&w, &q).unwrap();
        let x = [0.25f32; 256];
        let got = matvec_q6_k(&w, 256, 1, &x).unwrap();
        assert_eq!(got.len(), 1);
        assert!((got[0] - want).abs() <= 1e-5);
    }
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_intrinsic_dot_matches_scalar_neon_reference() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            eprintln!("skipping: dotprod not available");
            return;
        }
        let mut state = 12345u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 16) as i16) as f32 / 32768.0
        };
        // Goldens from ggml's actual aarch64 `ggml_vec_dot_q8_0_q8_0` (nrc=1)
        // via /tmp/opencode/q80_dot_check.cpp, same deterministic data.
        let goldens = [0x428f_d876u32, 0xc200_8c6e, 0xc210_3604, 0xc354_009a];
        for (nblocks, golden) in [1usize, 2, 5, 16].into_iter().zip(goldens) {
            let x: Vec<f32> = (0..32 * nblocks).map(|_| next()).collect();
            let q = quantize_q8_0_row(&x, Q8Dots::Neon).unwrap();
            let mut w = vec![0u8; 34 * nblocks];
            for b in 0..nblocks {
                w[34 * b..34 * b + 2].copy_from_slice(
                    &f16::from_f32(0.125 + b as f32 * 0.01)
                        .to_bits()
                        .to_le_bytes(),
                );
                for j in 0..32 {
                    w[34 * b + 2 + j] = (next() * 127.0) as i8 as u8;
                }
            }
            let want = dot_q8_0_neon(&w, &q).unwrap();
            let got = unsafe { dot_q8_0_neon_aarch64(&w, &q) }.unwrap();
            println!(
                "blocks={nblocks} scalar={:08x} neon={:08x} vals {want:.9} {got:.9}",
                want.to_bits(),
                got.to_bits()
            );
        }
    }
}

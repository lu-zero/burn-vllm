//! Qwen3.5 dense (`qwen35`) CPU forward pass.
//!
//! Port of llama.cpp `src/models/qwen35.cpp` (dense `qwen35`) as plain Rust over the
//! mmap'd GGUF bytes: token embedding, RMS norms, the hybrid GDN (gated delta net) /
//! full-attention stack, dense SwiGLU FFN and the tied LM head.
//!
//! The arithmetic follows the aarch64 ggml kernels the CPU oracle runs, so the logits
//! can be compared bit for bit: K-quant dot products against per-256 Q8_K activations
//! (Q4_K/Q5_K/Q6_K), Q8_0 dots against Q8_0 activations, the F32/F16 vector
//! primitives, the NEON polynomial `expf` used by SiLU, RMS norm, interleaved M-RoPE,
//! the SSM convolution, the gated delta net recurrence and flash attention.

use crate::cpu_moe::{Q8_0A, Q8K, quantize_q8_0, quantize_q8_k};
use anyhow::{Result, ensure};
use half::f16;
use model_loader::{GgmlType, Gguf, Qwen35Config, TensorInfo};
use rayon::prelude::*;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

// ---------------------------------------------------------------------------
// Per-tensor debug dumps (`QWEN35_DUMP=<dir>`)
// ---------------------------------------------------------------------------

fn dump_dir() -> Option<&'static str> {
    static DIR: OnceLock<Option<String>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var("QWEN35_DUMP").ok())
        .as_deref()
}

static DUMP_STEP: AtomicUsize = AtomicUsize::new(0);
/// Token index inside a batched prefill, and the batch length (suffixes the dumps).
static DUMP_TOKEN: AtomicUsize = AtomicUsize::new(0);
static DUMP_BATCH: AtomicUsize = AtomicUsize::new(1);

fn dump(name: &str, data: &[f32]) {
    let Some(dir) = dump_dir() else {
        return;
    };
    let step = DUMP_STEP.load(Ordering::Relaxed);
    let name = if DUMP_BATCH.load(Ordering::Relaxed) > 1 {
        format!("{name}_t{}", DUMP_TOKEN.load(Ordering::Relaxed))
    } else {
        name.to_string()
    };
    let path = format!("{dir}/{step:02}_{name}.f32");
    use std::io::Write;
    if let Ok(file) = std::fs::File::create(&path) {
        let mut f = std::io::BufWriter::new(file);
        for &v in data {
            f.write_all(&v.to_le_bytes()).ok();
        }
    }
}

fn dump_end_step() {
    if dump_dir().is_some() {
        DUMP_STEP.fetch_add(1, Ordering::Relaxed);
    }
}

/// Coarse per-phase timing (`QWEN35_PHASE_TIME=1`), like HY4_PHASE_TIME.
mod phase {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    pub const NAMES: [&str; 8] = [
        "embed",
        "matvec",
        "gdn",
        "attention",
        "norm",
        "conv",
        "head",
        "other",
    ];
    pub static NANOS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

    #[inline]
    fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("QWEN35_PHASE_TIME").is_some())
    }

    #[inline]
    pub fn time<R>(i: usize, f: impl FnOnce() -> R) -> R {
        if !enabled() {
            return f();
        }
        let t = Instant::now();
        let r = f();
        NANOS[i].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }

    pub fn report() {
        if !enabled() {
            return;
        }
        let parts: Vec<String> = NAMES
            .iter()
            .zip(NANOS.iter())
            .map(|(n, v)| format!("{n}={:.1}ms", v.load(Ordering::Relaxed) as f64 / 1e6))
            .collect();
        eprintln!("qwen35 phases: {}", parts.join(" "));
    }
}

// ---------------------------------------------------------------------------
// Exact ggml primitives
// ---------------------------------------------------------------------------

#[inline]
fn f16_at(b: &[u8], off: usize) -> f32 {
    f16::from_le_bytes([b[off], b[off + 1]]).to_f32()
}

#[inline]
fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// `vaddvq_f32`: pairwise tree reduction, `(v0 + v1) + (v2 + v3)`.
#[inline]
fn hsum_f32x4(v: [f32; 4]) -> f32 {
    (v[0] + v[1]) + (v[2] + v[3])
}

/// ggml `ggml_vec_dot_f32` on aarch64 NEON: four 4-lane FMA accumulators over
/// 16-element steps, a pairwise tree reduction, then scalar leftovers.
pub fn dot_f32_exact(x: &[f32], y: &[f32]) -> f32 {
    if let Some(v) = crate::cpu_moe::neon_dot_f32(x, y) {
        return v;
    }
    dot_f32_scalar(x, y)
}

/// Scalar reference for [`dot_f32_exact`] (the NEON primitive's fallback).
fn dot_f32_scalar(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len().min(y.len());
    let mut sum = [[0.0f32; 4]; 4];
    let np = n & !15;
    let mut i = 0;
    while i < np {
        for j in 0..4 {
            for l in 0..4 {
                let k = i + j * 4 + l;
                sum[j][l] = x[k].mul_add(y[k], sum[j][l]);
            }
        }
        i += 16;
    }
    let mut r0 = [0.0f32; 4];
    let mut r1 = [0.0f32; 4];
    let mut r2 = [0.0f32; 4];
    for l in 0..4 {
        r0[l] = sum[0][l] + sum[2][l];
        r1[l] = sum[1][l] + sum[3][l];
        r2[l] = r0[l] + r1[l];
    }
    let mut sumf = hsum_f32x4(r2);
    for k in np..n {
        sumf += x[k] * y[k];
    }
    sumf
}

/// ggml `ggml_vec_mad_f32`: `y += x * v`, one fused multiply-add per element.
pub fn mad_f32_exact(y: &mut [f32], x: &[f32], v: f32) {
    if crate::cpu_moe::neon_mad_f32(y, x, v).is_some() {
        return;
    }
    mad_f32_scalar(y, x, v);
}

/// Scalar reference for [`mad_f32_exact`] (the NEON primitive's fallback).
fn mad_f32_scalar(y: &mut [f32], x: &[f32], v: f32) {
    for (o, &xi) in y.iter_mut().zip(x) {
        *o = xi.mul_add(v, *o);
    }
}

/// `ggml_vec_scale_f32`: `y *= v`.
pub fn scale_f32_exact(y: &mut [f32], v: f32) {
    for o in y.iter_mut() {
        *o *= v;
    }
}

// ---------------------------------------------------------------------------
// INT8 KV cache (TileKV-style engine-native KV, enabled by QWEN35_KV_INT8=1)
// ---------------------------------------------------------------------------

/// Whether the full-attention KV cache stores INT8 values instead of the
/// F16-widened f32 values of the exact path.
pub fn kv_int8_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("QWEN35_KV_INT8") {
        Ok(v) => !v.is_empty() && v != "0",
        Err(_) => false,
    })
}

/// Whether the F16 attention path shares each cached K/V read among the query
/// heads of a GQA group (TileKV's shared-read idea). Exactness-preserving;
/// `QWEN35_SHARED_READ=0` turns it off for A/B comparison.
pub fn shared_read() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("QWEN35_SHARED_READ") {
        Ok(v) => v.is_empty() || v != "0",
        Err(_) => true,
    })
}

/// Symmetric per-row INT8 quantization: returns `(scale, values)` with
/// `scale = max|x| / 127`. An all-zero row gets scale 1 and zero codes.
#[inline]
fn quantize_i8(x: &[f32]) -> (f32, Vec<i8>) {
    let mut amax = 0.0f32;
    for &v in x {
        amax = amax.max(v.abs());
    }
    if !(amax > 0.0) {
        return (1.0, vec![0; x.len()]);
    }
    let scale = amax / 127.0;
    let inv = 1.0 / scale;
    (
        scale,
        x.iter()
            .map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8)
            .collect(),
    )
}

/// Scalar INT8 dot product (the fallback for [`dot_i8`]).
fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x as i32 * y as i32)
        .sum()
}

/// INT8 dot product: NEON `SDOT` on aarch64 with DotProd, scalar elsewhere.
#[inline]
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        if i8kern::dotprod() {
            return unsafe { i8kern::dot(a, b) };
        }
    }
    dot_i8_scalar(a, b)
}

/// Scalar reference for [`vmac4`]: `acc[d] += wscale * sum_m wq[m] * vblock[d*4+m]`.
fn vmac4_scalar(acc: &mut [f32], vblock: &[i8], wq: [i8; 4], wscale: f32) {
    for (d, a) in acc.iter_mut().enumerate() {
        let mut s = 0i32;
        for m in 0..4 {
            s += wq[m] as i32 * vblock[d * 4 + m] as i32;
        }
        *a += wscale * s as f32;
    }
}

/// Weighted value accumulation over four packed tokens: the four INT8 weights
/// are dotted against `vblock` (4 dims x 4 tokens per 16-byte chunk) and the
/// group scale is applied to the integer sums outside the multiply.
#[inline]
fn vmac4(acc: &mut [f32], vblock: &[i8], wq: [i8; 4], wscale: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        if i8kern::dotprod() {
            return unsafe { i8kern::vmac4(acc, vblock, wq, wscale) };
        }
    }
    vmac4_scalar(acc, vblock, wq, wscale);
}

/// NEON INT8 kernels. `SDOT` is the aarch64 matrix op for INT8 (the analogue of
/// AMX's `TDPBSSD`/`TDPBUSD` in the TileKV paper).
#[cfg(target_arch = "aarch64")]
mod i8kern {
    use std::arch::aarch64::*;

    pub fn dotprod() -> bool {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }

    #[target_feature(enable = "dotprod")]
    pub unsafe fn dot(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len().min(b.len());
        let mut acc = vdupq_n_s32(0);
        let mut i = 0;
        while i + 16 <= n {
            let va = unsafe { vld1q_s8(a.as_ptr().add(i)) };
            let vb = unsafe { vld1q_s8(b.as_ptr().add(i)) };
            acc = unsafe { vdotq_s32(acc, va, vb) };
            i += 16;
        }
        let mut r = unsafe { vaddvq_s32(acc) };
        while i < n {
            r += a[i] as i32 * b[i] as i32;
            i += 1;
        }
        r
    }

    #[target_feature(enable = "dotprod")]
    pub unsafe fn vmac4(acc: &mut [f32], vblock: &[i8], wq: [i8; 4], wscale: f32) {
        let a = [wq[0], wq[1], wq[2], wq[3], wq[0], wq[1], wq[2], wq[3],
                 wq[0], wq[1], wq[2], wq[3], wq[0], wq[1], wq[2], wq[3]];
        let va = unsafe { vld1q_s8(a.as_ptr()) };
        let zero = vdupq_n_s32(0);
        let hd = acc.len().min(vblock.len() / 4);
        let mut d = 0;
        while d + 4 <= hd {
            let vb = unsafe { vld1q_s8(vblock.as_ptr().add(d * 4)) };
            let ai = unsafe { vdotq_s32(zero, va, vb) };
            let af = unsafe { vcvtq_f32_s32(ai) };
            let old = unsafe { vld1q_f32(acc.as_ptr().add(d)) };
            // Multiply then add (two roundings) to match the scalar reference.
            let new = unsafe { vaddq_f32(old, vmulq_n_f32(af, wscale)) };
            unsafe { vst1q_f32(acc.as_mut_ptr().add(d), new) };
            d += 4;
        }
        while d < hd {
            let mut s = 0i32;
            for m in 0..4 {
                s += wq[m] as i32 * vblock[d * 4 + m] as i32;
            }
            acc[d] = (s as f32).mul_add(wscale, acc[d]);
            d += 1;
        }
    }
}

/// ggml `ggml_vec_dot_f16_f32`: chunks of 64 f16 weights widened to f32 and dotted
/// with the f32 activation, the chunk results accumulated in a double.

/// ggml `ggml_vec_dot_f16_f32` over F16 values already widened to f32: same
/// 64-element chunking and double accumulation.
pub fn dot_kv_f32_exact(k: &[f32], q: &[f32]) -> f32 {
    let n = q.len();
    let mut sumf = 0.0f64;
    let mut i = 0;
    while i + 64 <= n {
        sumf += dot_f32_exact(&k[i..i + 64], &q[i..i + 64]) as f64;
        i += 64;
    }
    if i < n {
        sumf += dot_f32_exact(&k[i..n], &q[i..n]) as f64;
    }
    sumf as f32
}

/// ggml `ggml_vec_mad_f16_f32` on NEON: `y += f16(x) * v`, fused per element.

/// `vaddvq_f32` over `x*x` accumulated in a double, as ggml's RMS norm does.
fn rms_scale(x: &[f32], eps: f32) -> f32 {
    let mut sum = 0.0f64;
    for &v in x {
        sum += (v * v) as f64;
    }
    let mean = (sum / x.len() as f64) as f32;
    1.0f32 / (mean + eps).sqrt()
}

/// ggml RMS norm with a weight: `(x * scale) * w`.
pub fn rms_norm_w(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let scale = rms_scale(x, eps);
    x.iter().zip(w).map(|(&v, &wv)| v * scale * wv).collect()
}

// ---------------------------------------------------------------------------
// Q8 activation quantization (ggml reference)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// K-quant dot products (aarch64 DotProd reference paths)
// ---------------------------------------------------------------------------

const KMASK1: u32 = 0x3f3f3f3f;
const KMASK2: u32 = 0x0f0f0f0f;
const KMASK3: u32 = 0x03030303;

#[inline]
fn q8_pair_sums(y: &Q8K, i: usize) -> [i16; 8] {
    let mut s = [0i16; 8];
    for j in 0..4 {
        s[j] = y.bsums[i * 16 + 2 * j].wrapping_add(y.bsums[i * 16 + 2 * j + 1]);
        s[4 + j] = y.bsums[i * 16 + 8 + 2 * j].wrapping_add(y.bsums[i * 16 + 8 + 2 * j + 1]);
    }
    s
}

/// Per-superblock ingredients of a Q4_K row against a Q8_K activation: the f32
/// scales and the exact integer dot and min-correction sums.
fn q4k_block(w: &[u8], y: &Q8K, i: usize) -> (f32, f32, i32, i32) {
    let b = &w[i * 144..];
    let yd = y.d[i];
    let d = yd * f16_at(b, 0);
    let dmin = yd * f16_at(b, 2);
    let q8sums = q8_pair_sums(y, i);
    let (ut0, ut1, ut2) = (u32_at(b, 4), u32_at(b, 8), u32_at(b, 12));
    let mins_bytes = [
        ut1 & KMASK1,
        ((ut2 >> 4) & KMASK2) | (((ut1 >> 6) & KMASK3) << 4),
    ];
    let mut prod = 0i32;
    for j in 0..8 {
        let m = ((mins_bytes[j / 4] >> (8 * (j % 4))) & 0xff) as i32;
        prod += q8sums[j] as i32 * m;
    }
    let scales = [ut0 & KMASK1, (ut2 & KMASK2) | (((ut0 >> 6) & KMASK3) << 4)];
    let mut sumi1 = 0i32;
    let mut sumi2 = 0i32;
    for j in 0..4 {
        let q4 = &b[16 + 32 * j..16 + 32 * j + 32];
        let q8 = &y.qs[i * 256 + 64 * j..i * 256 + 64 * j + 64];
        let mut h1 = 0i32;
        let mut h2 = 0i32;
        for k in 0..32 {
            h1 += ((q4[k] & 0xf) as i32) * (q8[k] as i32);
            h2 += ((q4[k] >> 4) as i32) * (q8[32 + k] as i32);
        }
        // The eight u8 scales are the byte view of the two u32 words.
        let s0 = ((scales[j / 2] >> (16 * (j % 2))) & 0xff) as i32;
        let s1 = ((scales[j / 2] >> (16 * (j % 2) + 8)) & 0xff) as i32;
        sumi1 += h1 * s0;
        sumi2 += h2 * s1;
    }
    (d, dmin, sumi1 + sumi2, prod)
}

/// ggml `ggml_vec_dot_q4_K_q8_K`, `__ARM_NEON` path (nrc = 1).
fn dot_q4k_q8k(w: &[u8], y: &Q8K) -> f32 {
    let mut sumf = 0.0f32;
    for i in 0..y.d.len() {
        let (d, dmin, ia, bias) = q4k_block(w, y, i);
        sumf = (-dmin).mul_add(bias as f32, sumf);
        sumf = d.mul_add(ia as f32, sumf);
    }
    sumf
}

/// One row of the 4-row repack GEMM (`ggml_gemm_q4_K_8x8_q8_K`): the same integer
/// ingredients, but the f32 tail rounds each product separately.
fn dot_q4k_gemm_row(w: &[u8], y: &Q8K) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..y.d.len() {
        let (d, dmin, ia, bias) = q4k_block(w, y, i);
        acc -= (bias as f32) * dmin;
        acc += (ia as f32) * d;
    }
    acc
}

/// Per-superblock ingredients of a Q5_K row against a Q8_K activation.
fn q5k_block(w: &[u8], y: &Q8K, i: usize) -> (f32, f32, i32, i32) {
    let b = &w[i * 176..];
    let yd = y.d[i];
    let d = yd * f16_at(b, 0);
    let dmin = yd * f16_at(b, 2);
    let q8sums = q8_pair_sums(y, i);
    let (ut0, ut1, ut2) = (u32_at(b, 4), u32_at(b, 8), u32_at(b, 12));
    let ut3 = ((ut2 >> 4) & KMASK2) | (((ut1 >> 6) & KMASK3) << 4);
    let uaux = ut1 & KMASK1;
    let ut1n = (ut2 & KMASK2) | (((ut0 >> 6) & KMASK3) << 4);
    let ut2n = uaux;
    let mut sumi_mins = 0i32;
    for j in 0..8 {
        let m = if j < 4 {
            ((ut2n >> (8 * j)) & 0xff) as i32
        } else {
            ((ut3 >> (8 * (j - 4))) & 0xff) as i32
        };
        sumi_mins += q8sums[j] as i32 * m;
    }
    let scales = [ut0 & KMASK1, ut1n];
    let qh = &b[16..48];
    let mut sumi = 0i32;
    for j in 0..4 {
        let q5 = &b[48 + 32 * j..48 + 32 * j + 32];
        let q8 = &y.qs[i * 256 + 64 * j..i * 256 + 64 * j + 64];
        let shift = 2 * j;
        let mut h0 = 0i32;
        let mut h1 = 0i32;
        for k in 0..32 {
            let qb = q5[k];
            let qh_byte = qh[k];
            let bit1 = ((qh_byte >> shift) & 1) << 4;
            let bit2 = ((qh_byte >> shift) & 2) << 3;
            let lo = (qb & 0xf) as i32 | bit1 as i32;
            let hi = (qb >> 4) as i32 | bit2 as i32;
            h0 += lo * (q8[k] as i32);
            h1 += hi * (q8[32 + k] as i32);
        }
        let s0 = ((scales[j / 2] >> (16 * (j % 2))) & 0xff) as i32;
        let s1 = ((scales[j / 2] >> (16 * (j % 2) + 8)) & 0xff) as i32;
        sumi += h0 * s0;
        sumi += h1 * s1;
    }
    (d, dmin, sumi, sumi_mins)
}

/// ggml `ggml_vec_dot_q5_K_q8_K`, `__ARM_NEON` path (nrc = 1).
fn dot_q5k_q8k(w: &[u8], y: &Q8K) -> f32 {
    let mut sumf = 0.0f32;
    for i in 0..y.d.len() {
        let (d, dmin, sumi, sumi_mins) = q5k_block(w, y, i);
        let t = d * (sumi as f32);
        sumf += (-(sumi_mins as f32)).mul_add(dmin, t);
    }
    sumf
}

/// One row of the 4-row repack GEMM (`ggml_gemm_q5_K_8x8_q8_K`).
fn dot_q5k_gemm_row(w: &[u8], y: &Q8K) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..y.d.len() {
        let (d, dmin, ia, bias) = q5k_block(w, y, i);
        acc -= (bias as f32) * dmin;
        acc += (ia as f32) * d;
    }
    acc
}

/// Per-superblock ingredients of a Q6_K row against a Q8_K activation: the 32-shifted
/// integer sum and the f32 superblock scale.
fn q6k_block(w: &[u8], y: &Q8K, i: usize) -> (f32, i32) {
    let b = &w[i * 210..];
    let d_all = f16_at(b, 208);
    let q8 = &y.qs[i * 256..i * 256 + 256];
    let scales: &[i8] = bytemuck::cast_slice(&b[192..208]);
    let mut isum_mins = 0i32;
    for j in 0..16 {
        isum_mins += (y.bsums[i * 16 + j] as i32) * (scales[j] as i32);
    }
    let mut isum = 0i32;
    let mut si = 0usize;
    for j in 0..2 {
        let qh = &b[128 + 32 * j..128 + 32 * j + 32];
        let q6 = &b[64 * j..64 * j + 64];
        let q8a = &q8[128 * j..128 * j + 128];
        for half in 0..2 {
            let mut q6v = [[0i32; 16]; 4];
            for (t, grp) in q6v.iter_mut().enumerate() {
                for k in 0..16 {
                    let qh_bits = (qh[k + 16 * (t % 2)] >> (2 * (t / 2) + 4 * half)) & 3;
                    let low = if half == 0 {
                        q6[16 * t + k] & 0xf
                    } else {
                        q6[16 * t + k] >> 4
                    };
                    grp[k] = (low as i32) | ((qh_bits as i32) << 4);
                }
            }
            let q8h = &q8a[64 * half..64 * half + 64];
            for (t, grp) in q6v.iter().enumerate() {
                let mut h = 0i32;
                for k in 0..16 {
                    h += grp[k] * (q8h[16 * t + k] as i32);
                }
                isum += h * (scales[si + t] as i32);
            }
            si += 4;
        }
    }
    (d_all * y.d[i], isum - 32 * isum_mins)
}

/// ggml `ggml_vec_dot_q6_K_q8_K`, `__ARM_NEON` path (nrc = 1).
fn dot_q6k_q8k(w: &[u8], y: &Q8K) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..y.d.len() {
        let (scale, ia) = q6k_block(w, y, i);
        sum = scale.mul_add(ia as f32, sum);
    }
    sum
}

/// One row of the 4-row repack GEMM (`ggml_gemm_q6_K_8x8_q8_K`): the scale product is
/// rounded before the (unfused) add.
fn dot_q6k_gemm_row(w: &[u8], y: &Q8K) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..y.d.len() {
        let (scale, ia) = q6k_block(w, y, i);
        sum += (ia as f32) * scale;
    }
    sum
}

/// ggml `ggml_vec_dot_q8_0_q8_0`, `__ARM_NEON` path (nrc = 1).
fn dot_q8_0_q8_0(w: &[u8], a: &Q8_0A) -> f32 {
    let nb = a.d.len();
    let mut sv0 = [0.0f32; 4];
    let mut sv1 = [0.0f32; 4];
    let mut ib = 0;
    while ib + 1 < nb {
        for (t, sv) in [(0usize, &mut sv0), (1usize, &mut sv1)] {
            let wb = &w[(ib + t) * 34..];
            let ab = &a.qs[(ib + t) * 32..(ib + t + 1) * 32];
            let d = f16_at(wb, 0) * a.d[ib + t];
            for l in 0..4 {
                let mut lane = 0i32;
                for m in 0..4 {
                    lane += (wb[2 + 4 * l + m] as i8 as i32) * (ab[4 * l + m] as i32);
                    lane += (wb[2 + 16 + 4 * l + m] as i8 as i32) * (ab[16 + 4 * l + m] as i32);
                }
                sv[l] = (lane as f32).mul_add(d, sv[l]);
            }
        }
        ib += 2;
    }
    let mut sumf = hsum_f32x4(sv0) + hsum_f32x4(sv1);
    for b in ib..nb {
        let wb = &w[b * 34..];
        let ab = &a.qs[b * 32..(b + 1) * 32];
        let mut sumi = 0i32;
        for k in 0..32 {
            sumi += (wb[2 + k] as i8 as i32) * (ab[k] as i32);
        }
        sumf += (sumi as f32) * (f16_at(wb, 0) * a.d[b]);
    }
    sumf
}

/// Q8_0 activations as `ggml_quantize_mat_q8_0_4x8` produces them: `vcvtnq` rounds
/// to nearest even instead of `roundf`'s half away from zero.
fn quantize_q8_0_gemm(x: &[f32]) -> Q8_0A {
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
            *o = (v * id).round_ties_even() as i8;
        }
    }
    out
}

/// One row of the 4-row repack GEMM (`ggml_gemm_q8_0_4x8_q8_0`): per block a fused
/// FMA of the exact integer dot with `w.d * a.d`.
fn dot_q8_0_gemm_row(w: &[u8], a: &Q8_0A) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..a.d.len() {
        let wb = &w[b * 34..];
        let ab = &a.qs[b * 32..(b + 1) * 32];
        let mut sumi = 0i32;
        for k in 0..32 {
            sumi += (wb[2 + k] as i8 as i32) * (ab[k] as i32);
        }
        acc = (sumi as f32).mul_add(f16_at(wb, 0) * a.d[b], acc);
    }
    acc
}

// ---------------------------------------------------------------------------
// Elementwise helpers
// ---------------------------------------------------------------------------

/// ggml's NEON polynomial `expf` (vec.h `ggml_v_expf`).
pub fn expf_poly(x: f32) -> f32 {
    const R: f32 = 12582912.0; // 0x1.8p23
    const C1: f32 = 1.4426950216293335; // 0x1.715476p0
    const C2: f32 = 0.693145751953125; // 0x1.62e4p-1
    const C3: f32 = 1.428606765330187e-06; // 0x1.7f7d1cp-20
    const P0: f32 = 0.9999994039535522; // 0x1.ffffecp-1
    const P1: f32 = 0.4999912679195404; // 0x1.fffdb6p-2
    const P2: f32 = 0.16668395698070526; // 0x1.555e66p-3
    const P3: f32 = 0.04189976677298546; // 0x1.573e2ep-5
    const P4: f32 = 0.008247390389442444; // 0x1.0e4020p-7
    let z = x.mul_add(C1, R);
    let n = z - R;
    let b = n.mul_add(-C2, x);
    let b = n.mul_add(-C3, b);
    let e = z.to_bits() << 23;
    let k = f32::from_bits(e.wrapping_add(1.0f32.to_bits()));
    let c = n.abs() > 126.0;
    let u = b * b;
    let inner1 = P2.mul_add(b, P1);
    let inner2 = P4.mul_add(b, P3);
    let mid = inner2.mul_add(u, inner1);
    let j = mid.mul_add(u, P0 * b);
    if !c {
        return k.mul_add(j, k);
    }
    let d = if n <= 0.0 { 0x82000000u32 } else { 0 };
    let s1 = f32::from_bits(d.wrapping_add(0x7f000000));
    let s2 = f32::from_bits(e.wrapping_sub(d));
    if n.abs() > 192.0 {
        s1 * s1
    } else if c {
        (s2 + s2 * j) * s1
    } else {
        k.mul_add(j, k)
    }
}

/// ggml SiLU as `ggml_vec_silu_f32` computes it on aarch64.
pub fn silu_ggml(x: f32) -> f32 {
    x / (1.0 + expf_poly(-x))
}

/// Scalar libm sigmoid, as ggml's SIGMOID op computes it.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// ---------------------------------------------------------------------------
// llama.cpp CPU repack (8x8 / 4x8 interleaved) and its GEMV kernels
// ---------------------------------------------------------------------------
//
// On aarch64 with i8mm the oracle repacks K-quant weights into 8-row interleaved
// blocks and runs the repack GEMV for single-token matvecs; the f32 accumulation
// order of those kernels differs from the plain vec_dot path, so parity needs
// them. The NEON intrinsics are emulated with small scalar helpers below; every
// integer step is exact and every f32 step keeps the intrinsic's rounding.

type I8x16 = [i8; 16];
type I16x8 = [i16; 8];
type I32x2 = [i32; 2];
type I32x4 = [i32; 4];
type F32x4 = [f32; 4];

#[inline]
fn vdotq_s32(acc: I32x4, a: I8x16, b: I8x16) -> I32x4 {
    let mut r = acc;
    for l in 0..4 {
        for m in 0..4 {
            r[l] = r[l].wrapping_add((a[4 * l + m] as i32).wrapping_mul(b[4 * l + m] as i32));
        }
    }
    r
}

#[inline]
fn vpaddq_s32(a: I32x4, b: I32x4) -> I32x4 {
    [
        a[0].wrapping_add(a[1]),
        a[2].wrapping_add(a[3]),
        b[0].wrapping_add(b[1]),
        b[2].wrapping_add(b[3]),
    ]
}

#[inline]
fn vpaddq_s16(a: I16x8, b: I16x8) -> I16x8 {
    [
        a[0].wrapping_add(a[1]),
        a[2].wrapping_add(a[3]),
        a[4].wrapping_add(a[5]),
        a[6].wrapping_add(a[7]),
        b[0].wrapping_add(b[1]),
        b[2].wrapping_add(b[3]),
        b[4].wrapping_add(b[5]),
        b[6].wrapping_add(b[7]),
    ]
}

#[inline]
fn vmla_s32(a: I32x2, b: I32x2, c: I32x2) -> I32x2 {
    [
        a[0].wrapping_add(b[0].wrapping_mul(c[0])),
        a[1].wrapping_add(b[1].wrapping_mul(c[1])),
    ]
}

#[inline]
fn vmulq_s32(a: I32x4, b: I32x4) -> I32x4 {
    [
        a[0].wrapping_mul(b[0]),
        a[1].wrapping_mul(b[1]),
        a[2].wrapping_mul(b[2]),
        a[3].wrapping_mul(b[3]),
    ]
}

#[inline]
fn vmovl_s16(a: &[i16]) -> I32x4 {
    [a[0] as i32, a[1] as i32, a[2] as i32, a[3] as i32]
}

#[inline]
fn vcvtq_f32_s32(a: I32x4) -> F32x4 {
    [a[0] as f32, a[1] as f32, a[2] as f32, a[3] as f32]
}

#[inline]
fn vfmaq_f32(a: F32x4, b: F32x4, c: F32x4) -> F32x4 {
    [
        b[0].mul_add(c[0], a[0]),
        b[1].mul_add(c[1], a[1]),
        b[2].mul_add(c[2], a[2]),
        b[3].mul_add(c[3], a[3]),
    ]
}

/// `vmlsq_f32(a, b, c)` = `a - b*c`: the oracle's binary rounds the product and
/// the subtraction separately (the intrinsic does not become FMLS at -O3).
#[inline]
fn vmlsq_f32(a: F32x4, b: F32x4, c: F32x4) -> F32x4 {
    [
        a[0] - b[0] * c[0],
        a[1] - b[1] * c[1],
        a[2] - b[2] * c[2],
        a[3] - b[3] * c[3],
    ]
}

/// `vld1q_dup_s64`: duplicate 8 bytes across a 16-byte vector.
#[inline]
fn dup_s64(b: &[i8]) -> I8x16 {
    let mut v = [0i8; 16];
    for (i, o) in v.iter_mut().enumerate() {
        *o = b[i % 8];
    }
    v
}

/// Decode the 12-byte scales/mins of a K-quant row into (mins, scales).
fn decode_6bit_scales(scales_in: &[u8]) -> (I16x8, [i16; 8]) {
    let sm0 = u32_at(scales_in, 0);
    let sm1 = u32_at(scales_in, 4);
    let sm2 = u32_at(scales_in, 8);
    let mins_word = [
        sm1 & KMASK1,
        ((sm2 >> 4) & KMASK2) | (((sm1 >> 6) & KMASK3) << 4),
    ];
    let mut mins = [0i16; 8];
    for (j, m) in mins.iter_mut().enumerate() {
        *m = ((mins_word[j / 4] >> (8 * (j % 4))) & 0xff) as i16;
    }
    let scales_word = [sm0 & KMASK1, (sm2 & KMASK2) | (((sm0 >> 6) & KMASK3) << 4)];
    let mut scales = [0i16; 8];
    for (j, s) in scales.iter_mut().enumerate() {
        *s = ((scales_word[j / 4] >> (8 * (j % 4))) & 0xff) as u8 as i8 as i16;
    }
    (mins, scales)
}

/// One 12-byte packed scale/min group of an 8-row block (see `make_block_q*_Kx8`).
fn pack_scales_mins(s: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    let mut o = [0u8; 12];
    for i in 0..4 {
        o[i] = ((s[i] & 63) as u32 + (((s[i + 4] & 48) as u32) << 2)) as u8;
        o[4 + i] = ((m[i] & 63) as u32 + (((m[i + 4] & 48) as u32) << 2)) as u8;
        o[8 + i] = ((s[i + 4] & 15) as u32 + (((m[i + 4] & 15) as u32) << 4)) as u8;
    }
    o
}

fn repack_q4k_8(src: &[u8], rows: usize, nblocks: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows / 8 * nblocks * 1152];
    let mut di = 0;
    for rg in 0..rows / 8 {
        for x in 0..nblocks {
            let blk = |i: usize| -> &[u8] {
                let off = ((rg * 8 + i) * nblocks + x) * 144;
                &src[off..off + 144]
            };
            let d = &mut out[di..di + 1152];
            for i in 0..8 {
                d[2 * i..2 * i + 2].copy_from_slice(&blk(i)[0..2]);
                d[16 + 2 * i..16 + 2 * i + 2].copy_from_slice(&blk(i)[2..4]);
            }
            for i in 0..128 {
                let si = i % 8;
                let so = (i / 8) * 8;
                d[128 + i * 8..128 + i * 8 + 8].copy_from_slice(&blk(si)[16 + so..16 + so + 8]);
            }
            for i in 0..4 {
                let mut s = [0u8; 8];
                let mut m = [0u8; 8];
                for j in 0..8 {
                    s[j] = blk(j)[4 + i] & 63;
                    m[j] = blk(j)[4 + i + 4] & 63;
                }
                d[32 + i * 12..32 + i * 12 + 12].copy_from_slice(&pack_scales_mins(&s, &m));
                let mut s = [0u8; 8];
                let mut m = [0u8; 8];
                for j in 0..8 {
                    s[j] = ((blk(j)[4 + i] & 192) >> 2) | (blk(j)[4 + i + 8] & 15);
                    m[j] = ((blk(j)[4 + i + 4] & 192) >> 2) | ((blk(j)[4 + i + 8] & 240) >> 4);
                }
                d[32 + 48 + i * 12..32 + 48 + i * 12 + 12]
                    .copy_from_slice(&pack_scales_mins(&s, &m));
            }
            di += 1152;
        }
    }
    out
}

fn repack_q5k_8(src: &[u8], rows: usize, nblocks: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows / 8 * nblocks * 1408];
    let mut di = 0;
    for rg in 0..rows / 8 {
        for x in 0..nblocks {
            let blk = |i: usize| -> &[u8] {
                let off = ((rg * 8 + i) * nblocks + x) * 176;
                &src[off..off + 176]
            };
            let d = &mut out[di..di + 1408];
            for i in 0..8 {
                d[2 * i..2 * i + 2].copy_from_slice(&blk(i)[0..2]);
                d[16 + 2 * i..16 + 2 * i + 2].copy_from_slice(&blk(i)[2..4]);
            }
            for i in 0..128 {
                let si = i % 8;
                let so = (i / 8) * 8;
                d[384 + i * 8..384 + i * 8 + 8].copy_from_slice(&blk(si)[48 + so..48 + so + 8]);
            }
            for i in 0..32 {
                let si = i % 8;
                let so = (i / 8) * 8;
                d[128 + i * 8..128 + i * 8 + 8].copy_from_slice(&blk(si)[16 + so..16 + so + 8]);
            }
            for i in 0..4 {
                let mut s = [0u8; 8];
                let mut m = [0u8; 8];
                for j in 0..8 {
                    s[j] = blk(j)[4 + i] & 63;
                    m[j] = blk(j)[4 + i + 4] & 63;
                }
                d[32 + i * 12..32 + i * 12 + 12].copy_from_slice(&pack_scales_mins(&s, &m));
                let mut s = [0u8; 8];
                let mut m = [0u8; 8];
                for j in 0..8 {
                    s[j] = ((blk(j)[4 + i] & 192) >> 2) | (blk(j)[4 + i + 8] & 15);
                    m[j] = ((blk(j)[4 + i + 4] & 192) >> 2) | ((blk(j)[4 + i + 8] & 240) >> 4);
                }
                d[32 + 48 + i * 12..32 + 48 + i * 12 + 12]
                    .copy_from_slice(&pack_scales_mins(&s, &m));
            }
            di += 1408;
        }
    }
    out
}

fn repack_q6k_8(src: &[u8], rows: usize, nblocks: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows / 8 * nblocks * 1680];
    let mut di = 0;
    for rg in 0..rows / 8 {
        for x in 0..nblocks {
            let blk = |i: usize| -> &[u8] {
                let off = ((rg * 8 + i) * nblocks + x) * 210;
                &src[off..off + 210]
            };
            let d = &mut out[di..di + 1680];
            for i in 0..8 {
                d[2 * i..2 * i + 2].copy_from_slice(&blk(i)[208..210]);
            }
            for i in 0..128 {
                let si = i % 8;
                let so = (i / 8) * 8;
                d[144 + i * 8..144 + i * 8 + 8].copy_from_slice(&blk(si)[so..so + 8]);
            }
            for i in 0..64 {
                let si = i % 8;
                let so = (i / 8) * 8;
                d[1168 + i * 8..1168 + i * 8 + 8].copy_from_slice(&blk(si)[128 + so..128 + so + 8]);
            }
            for j in 0..16 {
                for i in 0..8 {
                    d[16 + j * 8 + i] = blk(i)[192 + j];
                }
            }
            di += 1680;
        }
    }
    out
}

fn repack_q8_0_4(src: &[u8], rows: usize, nblocks: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows / 4 * nblocks * 136];
    let mut di = 0;
    for rg in 0..rows / 4 {
        for x in 0..nblocks {
            let blk = |i: usize| -> &[u8] {
                let off = ((rg * 4 + i) * nblocks + x) * 34;
                &src[off..off + 34]
            };
            let d = &mut out[di..di + 136];
            for i in 0..4 {
                d[2 * i..2 * i + 2].copy_from_slice(&blk(i)[0..2]);
            }
            for i in 0..16 {
                let si = i % 4;
                let so = (i / 4) * 8;
                d[8 + i * 8..8 + i * 8 + 8].copy_from_slice(&blk(si)[2 + so..2 + so + 8]);
            }
            di += 136;
        }
    }
    out
}

/// Parallel repack wrappers: distributing the writes across Rayon workers also
/// distributes the buffer's pages over the NUMA nodes the workers run on, which
/// matters for the bandwidth-bound matvecs.
fn repack_q4k_par(src: &[u8], rows: usize, nblocks: usize) -> Vec<u8> {
    let slab_in = 8 * nblocks * 144;
    let slab_out = nblocks * 1152;
    let mut out = vec![0u8; rows / 8 * slab_out];
    out.par_chunks_mut(slab_out)
        .enumerate()
        .for_each(|(rg, dst)| {
            dst.copy_from_slice(&repack_q4k_8(
                &src[rg * slab_in..(rg + 1) * slab_in],
                8,
                nblocks,
            ));
        });
    out
}

fn repack_q5k_par(src: &[u8], rows: usize, nblocks: usize) -> Vec<u8> {
    let slab_in = 8 * nblocks * 176;
    let slab_out = nblocks * 1408;
    let mut out = vec![0u8; rows / 8 * slab_out];
    out.par_chunks_mut(slab_out)
        .enumerate()
        .for_each(|(rg, dst)| {
            dst.copy_from_slice(&repack_q5k_8(
                &src[rg * slab_in..(rg + 1) * slab_in],
                8,
                nblocks,
            ));
        });
    out
}

fn repack_q6k_par(src: &[u8], rows: usize, nblocks: usize) -> Vec<u8> {
    let slab_in = 8 * nblocks * 210;
    let slab_out = nblocks * 1680;
    let mut out = vec![0u8; rows / 8 * slab_out];
    out.par_chunks_mut(slab_out)
        .enumerate()
        .for_each(|(rg, dst)| {
            dst.copy_from_slice(&repack_q6k_8(
                &src[rg * slab_in..(rg + 1) * slab_in],
                8,
                nblocks,
            ));
        });
    out
}

fn repack_q8_0_par(src: &[u8], rows: usize, nblocks: usize) -> Vec<u8> {
    let slab_in = 4 * nblocks * 34;
    let slab_out = nblocks * 136;
    let mut out = vec![0u8; rows / 4 * slab_out];
    out.par_chunks_mut(slab_out)
        .enumerate()
        .for_each(|(rg, dst)| {
            dst.copy_from_slice(&repack_q8_0_4(
                &src[rg * slab_in..(rg + 1) * slab_in],
                4,
                nblocks,
            ));
        });
    out
}

fn bsums32(q8: &Q8K, b: usize) -> I16x8 {
    let mut a = [0i16; 8];
    let mut c = [0i16; 8];
    a.copy_from_slice(&q8.bsums[b * 16..b * 16 + 8]);
    c.copy_from_slice(&q8.bsums[b * 16 + 8..b * 16 + 16]);
    vpaddq_s16(a, c)
}

/// `ggml_gemv_q4_K_8x8_q8_K` (aarch64 DotProd path), one call of the 8-row tile.
fn gemv_q4k_8(rep: &[u8], nblocks: usize, q8: &Q8K) -> Vec<f32> {
    let groups = rep.len() / (nblocks * 1152);
    let mut out = vec![0.0f32; groups * 8];
    for x in 0..groups {
        let q4p = &rep[x * nblocks * 1152..(x + 1) * nblocks * 1152];
        let mut acc_f32 = [[0.0f32; 4]; 2];
        for b in 0..nblocks {
            let blk = &q4p[b * 1152..(b + 1) * 1152];
            let q8d = q8.d[b];
            let mut sb_scale = [[0.0f32; 4]; 2];
            let mut sb_min = [[0.0f32; 4]; 2];
            for r in 0..8 {
                sb_scale[r / 4][r % 4] = f16_at(blk, 2 * r) * q8d;
                sb_min[r / 4][r % 4] = f16_at(blk, 16 + 2 * r) * q8d;
            }
            let bsums = bsums32(q8, b);
            let mut bias_acc = [[0i32; 4]; 2];
            for sb in 0..4 {
                let mut acc_lo = [[0i32; 4]; 4];
                let mut acc_hi = [[0i32; 4]; 4];
                let mut q4sb_mins = [[0i16; 8]; 2];
                let mut q4sb_scales = [[0i16; 8]; 2];
                for i in 0..2 {
                    let (mins, scales) = decode_6bit_scales(&blk[32 + sb * 24 + i * 12..]);
                    q4sb_mins[i] = mins;
                    q4sb_scales[i] = scales;
                }
                let q4_base = &blk[128 + sb * 256..];
                let q8_base = &q8.qs[b * 256 + sb * 64..];
                let mut q8_qs = [[0i8; 16]; 8];
                for i in 0..8 {
                    q8_qs[i] = dup_s64(&q8_base[i * 8..i * 8 + 8]);
                }
                for cp in 0..4 {
                    for k in 0..4 {
                        let q4v = &q4_base[16 * cp + 64 * k..16 * cp + 64 * k + 16];
                        let lo: I8x16 = std::array::from_fn(|j| (q4v[j] & 0xf) as i8);
                        let hi: I8x16 = std::array::from_fn(|j| (q4v[j] >> 4) as i8);
                        acc_lo[cp] = vdotq_s32(acc_lo[cp], lo, q8_qs[k]);
                        acc_hi[cp] = vdotq_s32(acc_hi[cp], hi, q8_qs[4 + k]);
                    }
                }
                for (i, p) in [(0usize, 0usize), (1, 2)] {
                    let s = p / 2;
                    let gs_lo = &q4sb_scales[0][4 * s..4 * s + 4];
                    let gs_hi = &q4sb_scales[1][4 * s..4 * s + 4];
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
                    for l in 0..4 {
                        bias_acc[i][l] = bias_acc[i][l]
                            .wrapping_add((bsums[2 * sb] as i32) * (q4sb_mins[0][4 * i + l] as i32))
                            .wrapping_add(
                                (bsums[2 * sb + 1] as i32) * (q4sb_mins[1][4 * i + l] as i32),
                            );
                    }
                }
            }
            for i in 0..2 {
                acc_f32[i] = vmlsq_f32(acc_f32[i], vcvtq_f32_s32(bias_acc[i]), sb_min[i]);
            }
        }
        for r in 0..8 {
            out[x * 8 + r] = acc_f32[r / 4][r % 4];
        }
    }
    out
}

/// `ggml_gemv_q5_K_8x8_q8_K` (aarch64 DotProd path).
fn gemv_q5k_8(rep: &[u8], nblocks: usize, q8: &Q8K) -> Vec<f32> {
    let groups = rep.len() / (nblocks * 1408);
    let mut out = vec![0.0f32; groups * 8];
    for x in 0..groups {
        let q5p = &rep[x * nblocks * 1408..(x + 1) * nblocks * 1408];
        let mut acc_f32 = [[0.0f32; 4]; 2];
        for b in 0..nblocks {
            let blk = &q5p[b * 1408..(b + 1) * 1408];
            let q8d = q8.d[b];
            let mut sb_scale = [[0.0f32; 4]; 2];
            let mut sb_min = [[0.0f32; 4]; 2];
            for r in 0..8 {
                sb_scale[r / 4][r % 4] = f16_at(blk, 2 * r) * q8d;
                sb_min[r / 4][r % 4] = f16_at(blk, 16 + 2 * r) * q8d;
            }
            let bsums = bsums32(q8, b);
            for sb in 0..4 {
                let mut acc_lo = [[0i32; 4]; 4];
                let mut acc_hi = [[0i32; 4]; 4];
                let mut q5sb_mins = [[0i16; 8]; 2];
                let mut q5sb_scales = [[0i16; 8]; 2];
                for i in 0..2 {
                    let (mins, scales) = decode_6bit_scales(&blk[32 + sb * 24 + i * 12..]);
                    q5sb_mins[i] = mins;
                    q5sb_scales[i] = scales;
                }
                let qs_base = &blk[384 + sb * 256..];
                let q8_base = &q8.qs[b * 256 + sb * 64..];
                let mut q8_qs = [[0i8; 16]; 8];
                for i in 0..8 {
                    q8_qs[i] = dup_s64(&q8_base[i * 8..i * 8 + 8]);
                }
                for cp in 0..4 {
                    for k in 0..4 {
                        let qs = &qs_base[16 * cp + 64 * k..16 * cp + 64 * k + 16];
                        let qh = &blk[128 + 16 * cp + 64 * k..128 + 16 * cp + 64 * k + 16];
                        let lo: I8x16 = std::array::from_fn(|j| {
                            ((qs[j] & 0xf) | (((qh[j] >> (2 * sb)) & 1) << 4)) as i8
                        });
                        let hi: I8x16 = std::array::from_fn(|j| {
                            ((qs[j] >> 4) | (((qh[j] >> (2 * sb + 1)) & 1) << 4)) as i8
                        });
                        acc_lo[cp] = vdotq_s32(acc_lo[cp], lo, q8_qs[k]);
                        acc_hi[cp] = vdotq_s32(acc_hi[cp], hi, q8_qs[4 + k]);
                    }
                }
                for (i, p) in [(0usize, 0usize), (1, 2)] {
                    let s = p / 2;
                    let gs_lo = &q5sb_scales[0][4 * s..4 * s + 4];
                    let gs_hi = &q5sb_scales[1][4 * s..4 * s + 4];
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
                    for l in 0..4 {
                        bias[l] = ((bsums[2 * sb] as i32) * (q5sb_mins[0][4 * s + l] as i32))
                            .wrapping_add(
                                (bsums[2 * sb + 1] as i32) * (q5sb_mins[1][4 * s + l] as i32),
                            );
                    }
                    acc_f32[i] = vmlsq_f32(acc_f32[i], sb_min[i], vcvtq_f32_s32(bias));
                }
            }
        }
        for r in 0..8 {
            out[x * 8 + r] = acc_f32[r / 4][r % 4];
        }
    }
    out
}

/// `ggml_gemv_q6_K_8x8_q8_K` (aarch64 DotProd path).
fn gemv_q6k_8(rep: &[u8], nblocks: usize, q8: &Q8K) -> Vec<f32> {
    let groups = rep.len() / (nblocks * 1680);
    let mut out = vec![0.0f32; groups * 8];
    for x in 0..groups {
        let q6p = &rep[x * nblocks * 1680..(x + 1) * nblocks * 1680];
        let mut acc_f32 = [[0.0f32; 4]; 2];
        for b in 0..nblocks {
            let blk = &q6p[b * 1680..(b + 1) * 1680];
            let q8d = q8.d[b];
            let mut sb_scale = [[0.0f32; 4]; 2];
            for r in 0..8 {
                sb_scale[r / 4][r % 4] = f16_at(blk, 2 * r) * q8d;
            }
            let mut q6_scales = [[0i16; 8]; 16];
            for (i, qs) in q6_scales.iter_mut().enumerate() {
                for (r, q) in qs.iter_mut().enumerate() {
                    *q = (blk[16 + i * 8 + r] as i8) as i16;
                }
            }
            let mut acc = [[0i32; 2]; 4];
            let mut bias_lo = [0i32; 4];
            let mut bias_hi = [0i32; 4];
            for i in (0..16).step_by(4) {
                for k in 0..4 {
                    let bs = q8.bsums[b * 16 + i + k] as i32;
                    for l in 0..4 {
                        bias_lo[l] =
                            bias_lo[l].wrapping_add((q6_scales[i + k][l] as i32).wrapping_mul(bs));
                        bias_hi[l] = bias_hi[l]
                            .wrapping_add((q6_scales[i + k][4 + l] as i32).wrapping_mul(bs));
                    }
                }
            }
            for v in bias_lo.iter_mut() {
                *v = v.wrapping_shl(5);
            }
            for v in bias_hi.iter_mut() {
                *v = v.wrapping_shl(5);
            }
            for half in 0..2 {
                let ql_base = &blk[144 + half * 512..];
                let qh_base = &blk[1168 + half * 256..];
                for sb in 0..4 {
                    let q8_base_l = &q8.qs[b * 256 + half * 128 + sb * 16..];
                    let q8_base_h = &q8_base_l[64..];
                    let mut q8_l = [[0i8; 16]; 2];
                    let mut q8_h = [[0i8; 16]; 2];
                    for i in 0..2 {
                        q8_l[i] = dup_s64(&q8_base_l[i * 8..]);
                        q8_h[i] = dup_s64(&q8_base_h[i * 8..]);
                    }
                    let ql_off = sb * 128;
                    let qh_off = ql_off & 255;
                    let mut ql0 = [[0u8; 16]; 4];
                    let mut ql1 = [[0u8; 16]; 4];
                    let mut qh0 = [[0u8; 16]; 4];
                    let mut qh1 = [[0u8; 16]; 4];
                    for v in 0..4 {
                        ql0[v].copy_from_slice(&ql_base[ql_off + 16 * v..][..16]);
                        ql1[v].copy_from_slice(&ql_base[ql_off + 64 + 16 * v..][..16]);
                        qh0[v].copy_from_slice(&qh_base[qh_off + 16 * v..][..16]);
                        qh1[v].copy_from_slice(&qh_base[qh_off + 64 + 16 * v..][..16]);
                    }
                    if sb > 1 {
                        for v in 0..4 {
                            for j in 0..16 {
                                qh0[v][j] >>= 2;
                                qh1[v][j] >>= 2;
                            }
                        }
                    }
                    for cp in 0..4 {
                        let q6_l0: I8x16 = std::array::from_fn(|j| {
                            ((ql0[cp][j] & 0xf) | ((qh0[cp][j] & 0x03) << 4)) as i8
                        });
                        let q6_l1: I8x16 = std::array::from_fn(|j| {
                            ((ql1[cp][j] & 0xf) | ((qh1[cp][j] & 0x03) << 4)) as i8
                        });
                        let q6_h0: I8x16 = std::array::from_fn(|j| {
                            ((ql0[cp][j] >> 4) | (qh0[cp][j] & 0x30)) as i8
                        });
                        let q6_h1: I8x16 = std::array::from_fn(|j| {
                            ((ql1[cp][j] >> 4) | (qh1[cp][j] & 0x30)) as i8
                        });
                        let sb_acc_l = vdotq_s32(vdotq_s32([0; 4], q6_l0, q8_l[0]), q6_l1, q8_l[1]);
                        let sb_acc_h = vdotq_s32(vdotq_s32([0; 4], q6_h0, q8_h[0]), q6_h1, q8_h[1]);
                        let sum_l: I32x2 = [sb_acc_l[0] + sb_acc_l[1], sb_acc_l[2] + sb_acc_l[3]];
                        let sum_h: I32x2 = [sb_acc_h[0] + sb_acc_h[1], sb_acc_h[2] + sb_acc_h[3]];
                        let scale_idx_l = half * 8 + sb;
                        let scale_idx_h = scale_idx_l + 4;
                        let scale_l: I32x2 = [
                            q6_scales[scale_idx_l][cp * 2] as i32,
                            q6_scales[scale_idx_l][cp * 2 + 1] as i32,
                        ];
                        let scale_h: I32x2 = [
                            q6_scales[scale_idx_h][cp * 2] as i32,
                            q6_scales[scale_idx_h][cp * 2 + 1] as i32,
                        ];
                        acc[cp] = vmla_s32(acc[cp], sum_l, scale_l);
                        acc[cp] = vmla_s32(acc[cp], sum_h, scale_h);
                    }
                }
            }
            acc[0] = [
                acc[0][0].wrapping_sub(bias_lo[0]),
                acc[0][1].wrapping_sub(bias_lo[1]),
            ];
            acc[1] = [
                acc[1][0].wrapping_sub(bias_lo[2]),
                acc[1][1].wrapping_sub(bias_lo[3]),
            ];
            acc[2] = [
                acc[2][0].wrapping_sub(bias_hi[0]),
                acc[2][1].wrapping_sub(bias_hi[1]),
            ];
            acc[3] = [
                acc[3][0].wrapping_sub(bias_hi[2]),
                acc[3][1].wrapping_sub(bias_hi[3]),
            ];
            for cp in 0..4 {
                for l in 0..2 {
                    let r = cp * 2 + l;
                    acc_f32[r / 4][r % 4] += (acc[cp][l] as f32) * sb_scale[r / 4][r % 4];
                }
            }
        }
        for r in 0..8 {
            out[x * 8 + r] = acc_f32[r / 4][r % 4];
        }
    }
    out
}

/// `ggml_gemv_q8_0_4x8_q8_0` (aarch64 DotProd path).
fn gemv_q8_0_4(rep: &[u8], nblocks: usize, a: &Q8_0A) -> Vec<f32> {
    let groups = rep.len() / (nblocks * 136);
    let mut out = vec![0.0f32; groups * 4];
    for x in 0..groups {
        let bp = &rep[x * nblocks * 136..(x + 1) * nblocks * 136];
        let mut acc = [0.0f32; 4];
        for b in 0..nblocks {
            let blk = &bp[b * 136..(b + 1) * 136];
            let aq = &a.qs[b * 32..(b + 1) * 32];
            let ad = a.d[b];
            let av: [I8x16; 4] = std::array::from_fn(|k| {
                let mut v = [0i8; 16];
                for (i, o) in v.iter_mut().enumerate() {
                    *o = aq[8 * k + i % 8] as i8;
                }
                v
            });
            let wv = |k: usize| -> I8x16 { std::array::from_fn(|j| blk[8 + 16 * k + j] as i8) };
            let mut ret0 = [0i32; 4];
            let mut ret1 = [0i32; 4];
            ret0 = vdotq_s32(ret0, wv(0), av[0]);
            ret0 = vdotq_s32(ret0, wv(2), av[1]);
            ret0 = vdotq_s32(ret0, wv(4), av[2]);
            ret0 = vdotq_s32(ret0, wv(6), av[3]);
            ret1 = vdotq_s32(ret1, wv(1), av[0]);
            ret1 = vdotq_s32(ret1, wv(3), av[1]);
            ret1 = vdotq_s32(ret1, wv(5), av[2]);
            ret1 = vdotq_s32(ret1, wv(7), av[3]);
            let ret = vpaddq_s32(ret0, ret1);
            for r in 0..4 {
                let scale = f16_at(blk, 2 * r) * ad;
                acc[r] = (ret[r] as f32).mul_add(scale, acc[r]);
            }
        }
        out[x * 4..x * 4 + 4].copy_from_slice(&acc);
    }
    out
}

/// Rows llama.cpp sends through the 4-row GEMM tile: `n - n % 4` when the batch has
/// more than 3 rows, none otherwise (the rest go through the GEMV).
fn gemm_rows(n: usize) -> usize {
    if n > 3 { n - n % 4 } else { 0 }
}

/// Which kernel a matvec row emulates: the single-row GEMV, or the 4-row GEMM
/// tile llama.cpp uses for the first `n - n % 4` rows of a batched prefill.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DotMode {
    Gemv = 0,
    Gemm = 1,
}

static DOT_MODE: AtomicU8 = AtomicU8::new(0);

/// Whether the ubatch is long enough for llama.cpp's tiled flash attention
/// (`neq1 >= Q_TILE_SZ`, 64): a different softmax / GEMM arithmetic.
static ATTN_TILED: AtomicU8 = AtomicU8::new(0);

fn attn_tiled() -> bool {
    ATTN_TILED.load(Ordering::Relaxed) == 1
}

fn dot_mode() -> DotMode {
    if DOT_MODE.load(Ordering::Relaxed) == DotMode::Gemm as u8 {
        DotMode::Gemm
    } else {
        DotMode::Gemv
    }
}

fn set_dot_mode(m: DotMode) {
    DOT_MODE.store(m as u8, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// Weight handles
// ---------------------------------------------------------------------------

/// One quantized (or F32) matrix: `rows` output rows of `cols` inputs, GGUF layout.
/// When the oracle would repack it (K-quants / Q8_0 on aarch64), `repacked` holds
/// the interleaved copy the repack GEMV reads.
struct Mat<'a> {
    ty: GgmlType,
    data: &'a [u8],
    rows: usize,
    cols: usize,
    repacked: Option<Vec<u8>>,
}

impl<'a> Mat<'a> {
    fn row(&self, r: usize) -> &'a [u8] {
        let rb = self.ty.row_bytes(self.cols).expect("validated row width");
        &self.data[r * rb..(r + 1) * rb]
    }
}

/// Matvec with the exact per-type kernel, parallel over rows (each row is one
/// independent dot, so the row split cannot change the arithmetic).
fn matvec(m: &Mat, x: &[f32]) -> Vec<f32> {
    phase::time(1, || matvec_inner(m, x))
}

fn matvec_inner(m: &Mat, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), m.cols);
    if dot_mode() == DotMode::Gemm {
        // The batched prefill's 4-row GEMM tile: same integer ingredients as the
        // GEMV, per-row separable, with the GEMM's f32 tail.
        return match m.ty {
            GgmlType::Q4K => {
                let a = quantize_q8_k(x);
                (0..m.rows)
                    .into_par_iter()
                    .map(|r| dot_q4k_gemm_row(m.row(r), &a))
                    .collect()
            }
            GgmlType::Q5K => {
                let a = quantize_q8_k(x);
                (0..m.rows)
                    .into_par_iter()
                    .map(|r| dot_q5k_gemm_row(m.row(r), &a))
                    .collect()
            }
            GgmlType::Q6K => {
                let a = quantize_q8_k(x);
                (0..m.rows)
                    .into_par_iter()
                    .map(|r| dot_q6k_gemm_row(m.row(r), &a))
                    .collect()
            }
            GgmlType::Q8_0 => {
                let a = quantize_q8_0_gemm(x);
                (0..m.rows)
                    .into_par_iter()
                    .map(|r| dot_q8_0_gemm_row(m.row(r), &a))
                    .collect()
            }
            GgmlType::F32 => {
                let w: &[f32] = bytemuck::cast_slice(m.data);
                (0..m.rows)
                    .into_par_iter()
                    .map(|r| dot_f32_exact(&w[r * m.cols..(r + 1) * m.cols], x))
                    .collect()
            }
            other => panic!("qwen35: unsupported matrix type {other:?}"),
        };
    }
    if let Some(rep) = &m.repacked {
        // Each 8-row (or 4-row) group is independent, so the row split across
        // Rayon workers cannot change any row's arithmetic.
        return match m.ty {
            GgmlType::Q4K => {
                let a = quantize_q8_k(x);
                let nb = m.cols / 256;
                rep.par_chunks(nb * 1152)
                    .flat_map_iter(|c| match crate::cpu_moe::neon_gemv_q4k_8(c, nb, &a) {
                        Some(v) => v,
                        None => gemv_q4k_8(c, nb, &a),
                    })
                    .collect()
            }
            GgmlType::Q5K => {
                let a = quantize_q8_k(x);
                let nb = m.cols / 256;
                rep.par_chunks(nb * 1408)
                    .flat_map_iter(|c| match crate::cpu_moe::neon_gemv_q5k_8(c, nb, &a) {
                        Some(v) => v,
                        None => gemv_q5k_8(c, nb, &a),
                    })
                    .collect()
            }
            GgmlType::Q6K => {
                let a = quantize_q8_k(x);
                let nb = m.cols / 256;
                rep.par_chunks(nb * 1680)
                    .flat_map_iter(|c| match crate::cpu_moe::neon_gemv_q6k_8(c, nb, &a) {
                        Some(v) => v,
                        None => gemv_q6k_8(c, nb, &a),
                    })
                    .collect()
            }
            GgmlType::Q8_0 => {
                let a = quantize_q8_0(x);
                let nb = m.cols / 32;
                rep.par_chunks(nb * 136)
                    .flat_map_iter(|c| match crate::cpu_moe::neon_gemv_q8_0_4(c, nb, &a) {
                        Some(v) => v,
                        None => gemv_q8_0_4(c, nb, &a),
                    })
                    .collect()
            }
            _ => unreachable!(),
        };
    }
    match m.ty {
        GgmlType::Q4K => {
            let a = quantize_q8_k(x);
            (0..m.rows)
                .into_par_iter()
                .map(|r| dot_q4k_q8k(m.row(r), &a))
                .collect()
        }
        GgmlType::Q5K => {
            let a = quantize_q8_k(x);
            (0..m.rows)
                .into_par_iter()
                .map(|r| dot_q5k_q8k(m.row(r), &a))
                .collect()
        }
        GgmlType::Q6K => {
            let a = quantize_q8_k(x);
            (0..m.rows)
                .into_par_iter()
                .map(|r| dot_q6k_q8k(m.row(r), &a))
                .collect()
        }
        GgmlType::Q8_0 => {
            let a = quantize_q8_0(x);
            (0..m.rows)
                .into_par_iter()
                .map(|r| dot_q8_0_q8_0(m.row(r), &a))
                .collect()
        }
        GgmlType::F32 => {
            let w: &[f32] = bytemuck::cast_slice(m.data);
            (0..m.rows)
                .into_par_iter()
                .map(|r| dot_f32_exact(&w[r * m.cols..(r + 1) * m.cols], x))
                .collect()
        }
        other => panic!("qwen35: unsupported matrix type {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

struct FullAttn<'a> {
    q: Mat<'a>,
    k: Mat<'a>,
    v: Mat<'a>,
    q_norm: &'a [f32],
    k_norm: &'a [f32],
    out: Mat<'a>,
}

struct LinearAttn<'a> {
    qkv: Mat<'a>,
    gate: Mat<'a>,
    alpha: Mat<'a>,
    beta: Mat<'a>,
    conv1d: &'a [f32],
    dt_bias: &'a [f32],
    ssm_a: &'a [f32],
    ssm_norm: &'a [f32],
    out: Mat<'a>,
}

enum AttnKind<'a> {
    Full(FullAttn<'a>),
    Linear(LinearAttn<'a>),
}

struct Layer<'a> {
    attn_norm: &'a [f32],
    post_norm: &'a [f32],
    attn: AttnKind<'a>,
    ffn_gate: Mat<'a>,
    ffn_up: Mat<'a>,
    ffn_down: Mat<'a>,
}

pub struct Model<'a> {
    pub cfg: Qwen35Config,
    layers: Vec<Layer<'a>>,
    tok_embd: Mat<'a>,
    output: Option<Mat<'a>>,
    output_norm: &'a [f32],
    /// Precomputed reciprocal frequencies for the RoPE pairs.
    theta_scale: f32,
}

fn f32_tensor<'a>(g: &'a Gguf, name: &str) -> Result<&'a [f32]> {
    let t = g.tensor(name)?;
    ensure!(
        t.ty == GgmlType::F32,
        "{name}: expected F32, got {:?}",
        t.ty
    );
    Ok(bytemuck::cast_slice(g.bytes(t)))
}

fn mat_tensor<'a>(g: &'a Gguf, name: &str) -> Result<Mat<'a>> {
    let t: &TensorInfo = g.tensor(name)?;
    ensure!(t.dims.len() == 2, "{name}: expected a 2-D matrix");
    let rows = t.dims[1] as usize;
    let cols = t.dims[0] as usize;
    let data = g.bytes(t);
    let no_repack = std::env::var_os("QWEN35_NO_REPACK").is_some();
    let repacked = if no_repack {
        None
    } else {
        match t.ty {
            GgmlType::Q4K if rows % 8 == 0 && cols % 256 == 0 => {
                Some(repack_q4k_par(data, rows, cols / 256))
            }
            GgmlType::Q5K if rows % 8 == 0 && cols % 256 == 0 => {
                Some(repack_q5k_par(data, rows, cols / 256))
            }
            GgmlType::Q6K if rows % 8 == 0 && cols % 256 == 0 => {
                Some(repack_q6k_par(data, rows, cols / 256))
            }
            GgmlType::Q8_0 if rows % 4 == 0 && cols % 32 == 0 => {
                Some(repack_q8_0_par(data, rows, cols / 32))
            }
            _ => None,
        }
    };
    Ok(Mat {
        ty: t.ty,
        data,
        rows,
        cols,
        repacked,
    })
}

impl<'a> Model<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = model_loader::validate_qwen35(g)?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            let b = |s: &str| format!("blk.{il}.{s}");
            let attn = if cfg.is_full_attn(il) {
                AttnKind::Full(FullAttn {
                    q: mat_tensor(g, &b("attn_q.weight"))?,
                    k: mat_tensor(g, &b("attn_k.weight"))?,
                    v: mat_tensor(g, &b("attn_v.weight"))?,
                    q_norm: f32_tensor(g, &b("attn_q_norm.weight"))?,
                    k_norm: f32_tensor(g, &b("attn_k_norm.weight"))?,
                    out: mat_tensor(g, &b("attn_output.weight"))?,
                })
            } else {
                AttnKind::Linear(LinearAttn {
                    qkv: mat_tensor(g, &b("attn_qkv.weight"))?,
                    gate: mat_tensor(g, &b("attn_gate.weight"))?,
                    alpha: mat_tensor(g, &b("ssm_alpha.weight"))?,
                    beta: mat_tensor(g, &b("ssm_beta.weight"))?,
                    conv1d: f32_tensor(g, &b("ssm_conv1d.weight"))?,
                    dt_bias: f32_tensor(g, &b("ssm_dt.bias"))?,
                    ssm_a: f32_tensor(g, &b("ssm_a"))?,
                    ssm_norm: f32_tensor(g, &b("ssm_norm.weight"))?,
                    out: mat_tensor(g, &b("ssm_out.weight"))?,
                })
            };
            layers.push(Layer {
                attn_norm: f32_tensor(g, &b("attn_norm.weight"))?,
                post_norm: f32_tensor(g, &b("post_attention_norm.weight"))?,
                attn,
                ffn_gate: mat_tensor(g, &b("ffn_gate.weight"))?,
                ffn_up: mat_tensor(g, &b("ffn_up.weight"))?,
                ffn_down: mat_tensor(g, &b("ffn_down.weight"))?,
            });
        }
        let tok_embd = mat_tensor(g, "token_embd.weight")?;
        let output = if g.tensors.contains_key("output.weight") {
            Some(mat_tensor(g, "output.weight")?)
        } else {
            None
        };
        let output_norm = f32_tensor(g, "output_norm.weight")?;
        let theta_scale = (cfg.rope_theta as f32).powf(-2.0f32 / cfg.rope_dim as f32);
        Ok(Self {
            cfg,
            layers,
            tok_embd,
            output,
            output_norm,
            theta_scale,
        })
    }

    fn dequant_q6k_row(&self, row: usize) -> Vec<f32> {
        let t = &self.tok_embd;
        let raw = t.row(row);
        let n = t.cols;
        let nb = n / 256;
        let mut out = vec![0.0f32; n];
        for i in 0..nb {
            let b = &raw[i * 210..];
            let d = f16_at(b, 208);
            let mut y = &mut out[i * 256..(i + 1) * 256];
            for half in 0..2 {
                for l in 0..32 {
                    let is = l / 16;
                    let ql = &b[64 * half..];
                    let qh = &b[128 + 32 * half..];
                    let sc = &b[192 + 8 * half..];
                    let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i8 - 32;
                    let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                    let s = |j: usize| (sc[j] as i8) as f32;
                    y[l] = d * s(is) * q1 as f32;
                    y[l + 32] = d * s(is + 2) * q2 as f32;
                    y[l + 64] = d * s(is + 4) * q3 as f32;
                    y[l + 96] = d * s(is + 6) * q4 as f32;
                }
                y = &mut y[128..];
            }
        }
        out
    }

    /// RoPE for one head row: interleaved M-RoPE reduces to NEOX pairs on the
    /// first `rope_dim` channels when every position plane is the same.
    fn rope_head(&self, row: &mut [f32], pos: usize) {
        let n_rot = self.cfg.rope_dim;
        let half = n_rot / 2;
        let ts = self.theta_scale;
        let mut theta = pos as f32;
        for j in 0..half {
            let cos = theta.cos();
            let sin = theta.sin();
            let x0 = row[j];
            let x1 = row[j + half];
            // The oracle's compiled rotate_pairs rounds the first product, then
            // fuses the second: dst0 = x0*cos - x1*sin, dst1 = x0*sin + x1*cos.
            let x0c = x0 * cos;
            row[j] = (-x1).mul_add(sin, x0c);
            let x1c = x1 * cos;
            row[j + half] = x0.mul_add(sin, x1c);
            theta *= ts;
        }
    }

    fn full_attn(&self, st: &mut State, li: usize, w: &FullAttn, x: &[f32]) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let hd = cfg.head_dim;
        let nh = cfg.n_heads;
        let nkv = cfg.n_kv;
        let qd = nh * hd;
        let pos = st.pos;

        let q_full = matvec(&w.q, x);
        let mut k = matvec(&w.k, x);
        let v = matvec(&w.v, x);
        dump(&format!("Qcur_full-{li}"), &q_full);
        dump(&format!("Kcur-{li}"), &k);
        dump(&format!("Vcur-{li}"), &v);
        let mut q = vec![0.0f32; qd];
        let mut gate = vec![0.0f32; qd];
        for h in 0..nh {
            q[h * hd..(h + 1) * hd].copy_from_slice(&q_full[h * 2 * hd..h * 2 * hd + hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&q_full[h * 2 * hd + hd..(h + 1) * 2 * hd]);
        }
        // Q/K RMS norm per head, then RoPE.
        for h in 0..nh {
            let row = &mut q[h * hd..(h + 1) * hd];
            let scale = rms_scale(row, cfg.eps);
            for (o, &wv) in row.iter_mut().zip(w.q_norm) {
                *o = *o * scale * wv;
            }
        }
        for h in 0..nkv {
            let row = &mut k[h * hd..(h + 1) * hd];
            let scale = rms_scale(row, cfg.eps);
            for (o, &wv) in row.iter_mut().zip(w.k_norm) {
                *o = *o * scale * wv;
            }
        }
        dump(&format!("Qcur_normed-{li}"), &q);
        dump(&format!("Kcur_normed-{li}"), &k);
        for h in 0..nh {
            self.rope_head(&mut q[h * hd..(h + 1) * hd], pos);
        }
        for h in 0..nkv {
            self.rope_head(&mut k[h * hd..(h + 1) * hd], pos);
        }
        dump(&format!("Qcur-{li}"), &q);
        dump(&format!("Kcur-{li}"), &k);

        // Append K/V to the cache: F16-widened f32 by default, INT8 with
        // per-token/per-head scales when QWEN35_KV_INT8 is set.
        st.kv[li].append(&k, &v, nkv, hd);

        let scale = 1.0f32 / (hd as f32).sqrt();
        let n_kv = pos + 1;
        let cache = &st.kv[li];
        let mut out = vec![0.0f32; qd];
        if cache.is_int8() {
            let group = nh / nkv;
            for kvh in 0..nkv {
                let qg: Vec<&[f32]> = (0..group)
                    .map(|g| &q[(kvh * group + g) * hd..(kvh * group + g + 1) * hd])
                    .collect();
                let res = Self::attn_group_int8(cache, &qg, kvh, nkv, hd, scale);
                for g in 0..group {
                    out[(kvh * group + g) * hd..(kvh * group + g + 1) * hd]
                        .copy_from_slice(&res[g * hd..(g + 1) * hd]);
                }
            }
        } else {
            let (kc, vc) = cache.f16_slices();
            if shared_read() && !attn_tiled() {
                out = self.attn_heads_shared(kc, vc, &q, nkv, nh, hd, n_kv);
            } else {
                for h in 0..nh {
                    let kv_head = h * nkv / nh;
                    let qh = &q[h * hd..(h + 1) * hd];
                    let mut vkq = vec![0.0f32; hd];
                    let mut m = f32::NEG_INFINITY;
                    let mut s_sum = 0.0f32;
                    if attn_tiled() {
                        out[h * hd..(h + 1) * hd]
                            .copy_from_slice(&self.attn_row_tiled(kc, vc, qh, kv_head, pos, nkv, hd));
                        continue;
                    }
                    for ic in 0..n_kv {
                        let off = (ic * nkv + kv_head) * hd;
                        let mut s = dot_kv_f32_exact(&kc[off..off + hd], qh);
                        s *= scale;
                        let mold = m;
                        let mut ms = 1.0f32;
                        let mut vs = 1.0f32;
                        if s > m {
                            m = s;
                            ms = (mold - m).exp();
                            scale_f32_exact(&mut vkq, ms);
                        } else {
                            vs = (s - m).exp();
                        }
                        mad_f32_exact(&mut vkq, &vc[off..off + hd], vs);
                        s_sum = ms.mul_add(s_sum, vs);
                    }
                    let s_inv = if s_sum == 0.0 { 0.0 } else { 1.0 / s_sum };
                    scale_f32_exact(&mut vkq, s_inv);
                    out[h * hd..(h + 1) * hd].copy_from_slice(&vkq);
                }
            }
        }
        // The attention output is gated by sigmoid(gate) before the output projection.
        dump(&format!("attn_pregate-{li}"), &out);
        let gated: Vec<f32> = gate.iter().map(|&g| sigmoid(g)).collect();
        dump(&format!("gate_sigmoid-{li}"), &gated);
        for (o, &g) in out.iter_mut().zip(&gated) {
            *o *= g;
        }
        dump(&format!("attn_gated-{li}"), &out);
        let res = matvec(&w.out, &out);
        dump(&format!("attn_output-{li}"), &res);
        Ok(res)
    }

    /// Decode/short-batch F16 attention with the query heads of each GQA group
    /// sharing every K/V read: the token loop is outside the head loop, so a
    /// cached K/V block is loaded once per group instead of once per head.
    /// Each head keeps its own running max, sum and output, and its sequence of
    /// arithmetic is unchanged, so the result is bit-identical to the per-head
    /// loop (TileKV's shared-read idea, exactness-preserving).
    #[allow(clippy::too_many_arguments)]
    fn attn_heads_shared(
        &self,
        kc: &[f32],
        vc: &[f32],
        q: &[f32],
        nkv: usize,
        nh: usize,
        hd: usize,
        n_kv: usize,
    ) -> Vec<f32> {
        let scale = 1.0f32 / (hd as f32).sqrt();
        let group = nh / nkv;
        let mut out = vec![0.0f32; nh * hd];
        for kvh in 0..nkv {
            let mut m = vec![f32::NEG_INFINITY; group];
            let mut s_sum = vec![0.0f32; group];
            let mut acc = vec![vec![0.0f32; hd]; group];
            for ic in 0..n_kv {
                let off = (ic * nkv + kvh) * hd;
                let kb = &kc[off..off + hd];
                let vb = &vc[off..off + hd];
                for gi in 0..group {
                    let h = kvh * group + gi;
                    let qh = &q[h * hd..(h + 1) * hd];
                    let mut s = dot_kv_f32_exact(kb, qh);
                    s *= scale;
                    let mold = m[gi];
                    let mut ms = 1.0f32;
                    let mut vs = 1.0f32;
                    if s > mold {
                        m[gi] = s;
                        ms = (mold - s).exp();
                        scale_f32_exact(&mut acc[gi], ms);
                    } else {
                        vs = (s - mold).exp();
                    }
                    mad_f32_exact(&mut acc[gi], vb, vs);
                    s_sum[gi] = ms.mul_add(s_sum[gi], vs);
                }
            }
            for gi in 0..group {
                let h = kvh * group + gi;
                let s_inv = if s_sum[gi] == 0.0 {
                    0.0
                } else {
                    1.0 / s_sum[gi]
                };
                scale_f32_exact(&mut acc[gi], s_inv);
                out[h * hd..(h + 1) * hd].copy_from_slice(&acc[gi]);
            }
        }
        out
    }

    /// One GQA group over an INT8 KV cache: INT8 Q·K scores with the query and
    /// key scales applied outside the integer dot, online softmax, and a
    /// scale-weighted INT8 value accumulation in groups of four tokens
    /// (TileKV's engine-native KV products). The token loop is outside the head
    /// loop, so each cached K/V block read serves the whole group; every head
    /// keeps its own state and its arithmetic order, so results match the
    /// per-head version exactly.
    fn attn_group_int8(
        cache: &KvCache,
        q: &[&[f32]],
        kv_head: usize,
        nkv: usize,
        hd: usize,
        attn_scale: f32,
    ) -> Vec<f32> {
        let KvCache::Int8 { k, ks, v, vs, len } = cache else {
            return Vec::new();
        };
        let group = q.len();
        let mut out = vec![0.0f32; group * hd];
        let mut m = vec![f32::NEG_INFINITY; group];
        let mut s_sum = vec![0.0f32; group];
        let mut acc = vec![vec![0.0f32; hd]; group];
        let mut qscale = vec![0.0f32; group];
        let mut qi = Vec::with_capacity(group);
        for (gi, qh) in q.iter().enumerate() {
            let (sc, qq) = quantize_i8(qh);
            qscale[gi] = sc;
            qi.push(qq);
        }
        let mut t = 0usize;
        while t < *len {
            let g = t / 4;
            for gi in 0..group {
                // Scores of the (up to) four tokens of this group.
                let mut s = [f32::NEG_INFINITY; 4];
                for (mm, sv) in s.iter_mut().enumerate() {
                    let tt = t + mm;
                    if tt < *len {
                        let off = (tt * nkv + kv_head) * hd;
                        let dot = dot_i8(&qi[gi], &k[off..off + hd]);
                        *sv = dot as f32 * qscale[gi] * ks[tt * nkv + kv_head] * attn_scale;
                    }
                }
                let tile_max = s.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let mold = m[gi];
                let mnew = mold.max(tile_max);
                if mnew > mold {
                    let ms = (mold - mnew).exp();
                    scale_f32_exact(&mut acc[gi], ms);
                    s_sum[gi] *= ms;
                }
                m[gi] = mnew;
                // Softmax weights, each multiplied by its value scale before the sum.
                let mut w = [0.0f32; 4];
                for mm in 0..4 {
                    let tt = t + mm;
                    if tt < *len {
                        let e = (s[mm] - m[gi]).exp();
                        s_sum[gi] += e;
                        w[mm] = e * vs[tt * nkv + kv_head];
                    }
                }
                // Round the four weights to INT8 with one scale per group.
                let wmax = w.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                let (wscale, wq) = if wmax > 0.0 {
                    let sc = wmax / 127.0;
                    let inv = 1.0 / sc;
                    (
                        sc,
                        [
                            (w[0] * inv).round().clamp(-127.0, 127.0) as i8,
                            (w[1] * inv).round().clamp(-127.0, 127.0) as i8,
                            (w[2] * inv).round().clamp(-127.0, 127.0) as i8,
                            (w[3] * inv).round().clamp(-127.0, 127.0) as i8,
                        ],
                    )
                } else {
                    (1.0, [0i8; 4])
                };
                let base = (g * nkv + kv_head) * hd * 4;
                vmac4(&mut acc[gi], &v[base..base + hd * 4], wq, wscale);
            }
            t += 4;
        }
        for gi in 0..group {
            let s_inv = if s_sum[gi] == 0.0 {
                0.0
            } else {
                1.0 / s_sum[gi]
            };
            scale_f32_exact(&mut acc[gi], s_inv);
            out[gi * hd..(gi + 1) * hd].copy_from_slice(&acc[gi]);
        }
        out
    }

    /// One query row of llama.cpp's tiled flash attention
    /// (`ggml_compute_forward_flash_attn_ext_tiled`): per 64-key tile, a
    /// sequential-FMA Q·K dot, tile-wise online softmax with the polynomial
    /// `expf`, and a sequential-FMA V accumulation. Each row's arithmetic is
    /// independent, so it is reproduced here one row at a time.
    #[allow(clippy::too_many_arguments)]
    fn attn_row_tiled(
        &self,
        kc: &[f32],
        vc: &[f32],
        qh: &[f32],
        kv_head: usize,
        pos: usize,
        nkv: usize,
        hd: usize,
    ) -> Vec<f32> {
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut vkq = vec![0.0f32; hd];
        let mut m = f32::NEG_INFINITY;
        let mut s_sum = 0.0f32;
        let mut ic = 0usize;
        while ic <= pos {
            let kv_tile = (pos + 1 - ic).min(64);
            // KQ = Q·K over the tile, sequential FMA per (query, key); four keys
            // are independent chains, so they interleave without changing any
            // chain's order.
            let mut kq = [f32::NEG_INFINITY; 64];
            let mut tk = 0;
            while tk + 4 <= kv_tile {
                let off = ((ic + tk) * nkv + kv_head) * hd;
                let mut acc = [0.0f32; 4];
                for dk in 0..hd {
                    let qv = qh[dk];
                    for (l, a) in acc.iter_mut().enumerate() {
                        *a = kc[off + l * nkv * hd + dk].mul_add(qv, *a);
                    }
                }
                for l in 0..4 {
                    kq[tk + l] = acc[l] * scale;
                }
                tk += 4;
            }
            while tk < kv_tile {
                let off = ((ic + tk) * nkv + kv_head) * hd;
                let mut acc = 0.0f32;
                for dk in 0..hd {
                    acc = kc[off + dk].mul_add(qh[dk], acc);
                }
                kq[tk] = acc * scale;
                tk += 1;
            }
            let tile_max = kq.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            if tile_max == f32::NEG_INFINITY {
                ic += 64;
                continue;
            }
            let mold = m;
            let mnew = mold.max(tile_max);
            if mnew > mold {
                let ms = (mold - mnew).exp();
                scale_f32_exact(&mut vkq, ms);
                s_sum *= ms;
            }
            m = mnew;
            // softmax tile: polynomial exp, 4-lane tree sums in a double.
            let mut e = [0.0f32; 64];
            let mut sum = 0.0f64;
            for i in (0..64).step_by(4) {
                let mut vals = [0.0f32; 4];
                for (l, v) in vals.iter_mut().enumerate() {
                    *v = expf_poly(kq[i + l] - m);
                }
                e[i..i + 4].copy_from_slice(&vals);
                sum += hsum_f32x4(vals) as f64;
            }
            s_sum = ((s_sum as f64) + sum) as f32;
            // V accumulation: per output lane, sequential FMA over the tile;
            // four lanes interleave (each lane's order is unchanged).
            let mut dv = 0;
            while dv + 4 <= hd {
                let mut acc = [vkq[dv], vkq[dv + 1], vkq[dv + 2], vkq[dv + 3]];
                for (tk, &ev) in e.iter().enumerate().take(kv_tile) {
                    let off = ((ic + tk) * nkv + kv_head) * hd + dv;
                    for (l, a) in acc.iter_mut().enumerate() {
                        *a = vc[off + l].mul_add(ev, *a);
                    }
                }
                vkq[dv..dv + 4].copy_from_slice(&acc);
                dv += 4;
            }
            while dv < hd {
                let mut acc = vkq[dv];
                for (tk, &ev) in e.iter().enumerate().take(kv_tile) {
                    let off = ((ic + tk) * nkv + kv_head) * hd;
                    acc = vc[off + dv].mul_add(ev, acc);
                }
                vkq[dv] = acc;
                dv += 1;
            }
            ic += 64;
        }
        let s_inv = if s_sum == 0.0 { 0.0 } else { 1.0 / s_sum };
        scale_f32_exact(&mut vkq, s_inv);
        vkq
    }

    fn linear_attn(
        &self,
        st: &mut State,
        li: usize,
        w: &LinearAttn,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let hd = cfg.ssm_dk;
        let nk = cfg.ssm_nk;
        let nv = cfg.ssm_nv;
        let kdim = nk * hd;
        let vdim = nv * hd;
        let conv_dim = 2 * kdim + vdim;

        let qkv = matvec(&w.qkv, x);
        let z = matvec(&w.gate, x);
        let alpha = matvec(&w.alpha, x);
        let beta = matvec(&w.beta, x);
        dump(&format!("linear_attn_qkv_mixed-{li}"), &qkv);
        dump(&format!("z-{li}"), &z);
        dump(&format!("alpha-{li}"), &alpha);
        dump(&format!("beta-{li}"), &beta);

        // Causal convolution over [conv state | new token], kernel 4.
        let cs = &mut st.conv[li];
        let mut conv_out = vec![0.0f32; conv_dim];
        for c in 0..conv_dim {
            let mut s = 0.0f32;
            for k in 0..4 {
                let xv = if k < 3 { cs[k * conv_dim + c] } else { qkv[c] };
                s += xv * w.conv1d[k + c * 4];
            }
            conv_out[c] = s;
        }
        cs.copy_within(conv_dim..3 * conv_dim, 0);
        cs[2 * conv_dim..].copy_from_slice(&qkv);
        dump(&format!("conv_output_raw-{li}"), &conv_out);
        for v in &mut conv_out {
            *v = silu_ggml(*v);
        }
        dump(&format!("conv_output_silu-{li}"), &conv_out);
        let (q_part, rest) = conv_out.split_at(kdim);
        let (k_part, v_part) = rest.split_at(kdim);

        // L2-normalize q/k per head: rms_norm(eps/n) scaled by 1/sqrt(n).
        let eps_n = cfg.eps / hd as f32;
        let s2 = 1.0f32 / (hd as f32).sqrt();
        let mut q = q_part.to_vec();
        let mut k = k_part.to_vec();
        for h in 0..nk {
            let row = &mut q[h * hd..(h + 1) * hd];
            let scale = rms_scale(row, eps_n);
            for o in row.iter_mut() {
                *o = *o * scale * s2;
            }
        }
        for h in 0..nk {
            let row = &mut k[h * hd..(h + 1) * hd];
            let scale = rms_scale(row, eps_n);
            for o in row.iter_mut() {
                *o = *o * scale * s2;
            }
        }

        // Gates: exp(softplus(alpha + dt) * A) decay and sigmoid(beta).
        let mut decay = vec![0.0f32; nv];
        let mut bsig = vec![0.0f32; nv];
        let mut softplus = vec![0.0f32; nv];
        let mut gvals = vec![0.0f32; nv];
        for h in 0..nv {
            let a = alpha[h] + w.dt_bias[h];
            let sp = if a > 20.0 { a } else { a.exp().ln_1p() };
            softplus[h] = sp;
            gvals[h] = sp * w.ssm_a[h];
            decay[h] = gvals[h].exp();
            bsig[h] = sigmoid(beta[h]);
        }
        dump(&format!("a_softplus-{li}"), &softplus);
        dump(&format!("gate-{li}"), &gvals);
        dump(&format!("beta_sigmoid-{li}"), &bsig);
        dump(&format!("q_conv_predelta-{li}"), &q);
        dump(&format!("k_conv_predelta-{li}"), &k);
        dump(&format!("v_conv_predelta-{li}"), &v_part);

        let sscale = 1.0f32 / (hd as f32).sqrt();
        let mut attn = vec![0.0f32; vdim];
        let state = &mut st.ssm[li];
        phase::time(7, || {
            let mut delta = vec![0.0f32; hd];
            for h in 0..nv {
                let m = &mut state[h * hd * hd..(h + 1) * hd * hd];
                let d = decay[h];
                for e in m.iter_mut() {
                    *e *= d;
                }
                // GDN broadcasts the key heads over the value heads (H_v % H_k == 0).
                let kh = h % nk;
                let kb = &k[kh * hd..(kh + 1) * hd];
                let vb = &v_part[h * hd..(h + 1) * hd];
                for j in 0..hd {
                    let row = &mut m[j * hd..(j + 1) * hd];
                    let sum = dot_f32_exact(row, kb);
                    delta[j] = (vb[j] - sum) * bsig[h];
                    mad_f32_exact(row, kb, delta[j]);
                }
                let qb = &q[kh * hd..(kh + 1) * hd];
                for j in 0..hd {
                    let row = &m[j * hd..(j + 1) * hd];
                    attn[h * hd + j] = dot_f32_exact(row, qb) * sscale;
                }
            }
        });
        dump(&format!("attn_output-{li}"), &attn);

        // Gated RMS norm over each value head, then the output projection.
        let mut out = attn;
        for h in 0..nv {
            let row = &mut out[h * hd..(h + 1) * hd];
            let scale = rms_scale(row, cfg.eps);
            for i in 0..hd {
                let zv = silu_ggml(z[h * hd + i]);
                row[i] = ((row[i] * scale) * w.ssm_norm[i]) * zv;
            }
        }
        dump(&format!("final_output-{li}"), &out);
        let res = matvec(&w.out, &out);
        dump(&format!("linear_attn_out-{li}"), &res);
        Ok(res)
    }

    /// One token through the stack. `want_logits` skips the final norm and LM head for
    /// the non-last rows of a batched prefill, where llama.cpp crops them away too.
    fn forward_inner(&self, st: &mut State, token: u32, want_logits: bool) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let mut cur = phase::time(0, || self.dequant_q6k_row(token as usize));
        dump("model.input_embed", &cur);
        for (il, layer) in self.layers.iter().enumerate() {
            let inp_sa = cur;
            let xn = phase::time(4, || rms_norm_w(&inp_sa, layer.attn_norm, cfg.eps));
            dump(&format!("attn_norm-{il}"), &xn);
            let attn = match &layer.attn {
                AttnKind::Full(w) => phase::time(3, || self.full_attn(st, il, w, &xn))?,
                AttnKind::Linear(w) => phase::time(2, || self.linear_attn(st, il, w, &xn))?,
            };
            cur = attn.iter().zip(&inp_sa).map(|(a, b)| a + b).collect();
            dump(&format!("attn_residual-{il}"), &cur);
            let ffn_res = cur.clone();
            let xn2 = phase::time(4, || rms_norm_w(&cur, layer.post_norm, cfg.eps));
            dump(&format!("attn_post_norm-{il}"), &xn2);
            // The last layer is cropped to the output rows before its FFN, so for
            // the last token the FFN matvecs are single-row GEMVs.
            let saved_mode = dot_mode();
            if want_logits && il + 1 == self.layers.len() {
                set_dot_mode(DotMode::Gemv);
            }
            let g = matvec(&layer.ffn_gate, &xn2);
            let u = matvec(&layer.ffn_up, &xn2);
            let act: Vec<f32> = g
                .iter()
                .map(|&gv| silu_ggml(gv))
                .zip(&u)
                .map(|(s, &uv)| s * uv)
                .collect();
            let d = matvec(&layer.ffn_down, &act);
            set_dot_mode(saved_mode);
            dump(&format!("ffn_out-{il}"), &d);
            cur = d.iter().zip(&ffn_res).map(|(a, b)| a + b).collect();
            dump(&format!("post_ffn-{il}"), &cur);
            dump(&format!("l_out-{il}"), &cur);
        }
        st.pos += 1;
        if !want_logits {
            return Ok(Vec::new());
        }
        let h = phase::time(4, || rms_norm_w(&cur, self.output_norm, cfg.eps));
        dump("result_norm", &h);
        let head = self.output.as_ref().unwrap_or(&self.tok_embd);
        // The final row is cropped to one token, so the LM head is always the GEMV.
        let saved = dot_mode();
        set_dot_mode(DotMode::Gemv);
        let logits = phase::time(6, || matvec(head, &h));
        set_dot_mode(saved);
        dump("result_output", &logits);
        Ok(logits)
    }

    /// Run a batch of tokens as one llama.cpp ubatch: the first `n - n % 4` rows
    /// (when `n > 3`) go through the 4-row repack GEMM arithmetic and the tail rows
    /// through the GEMV. Returns the last row's logits.
    pub fn forward_batch(&self, st: &mut State, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "qwen35: empty batch");
        let n = tokens.len();
        let n_gemm = gemm_rows(n);
        // llama.cpp tiles the flash attention at 64 query rows; the exact
        // arithmetic switches there even though the result is row-separable.
        ATTN_TILED.store(u8::from(n >= 64), Ordering::Relaxed);
        let mut logits = Vec::new();
        for (t, &tok) in tokens.iter().enumerate() {
            DUMP_TOKEN.store(t, Ordering::Relaxed);
            DUMP_BATCH.store(n, Ordering::Relaxed);
            set_dot_mode(if t < n_gemm {
                DotMode::Gemm
            } else {
                DotMode::Gemv
            });
            logits = self.forward_inner(st, tok, t + 1 == n)?;
        }
        set_dot_mode(DotMode::Gemv);
        dump_end_step();
        Ok(logits)
    }

    /// Single-token forward (decode step, or a one-token prompt).
    pub fn forward(&self, st: &mut State, token: u32) -> Result<Vec<f32>> {
        self.forward_batch(st, &[token])
    }
}

impl crate::server::CpuRunner for Model<'_> {
    type State = State;

    fn new_state(&self) -> State {
        State::new(&self.cfg)
    }

    fn prefill(&self, st: &mut State, chunk: &[u32]) -> Result<Vec<f32>> {
        self.forward_batch(st, chunk)
    }

    fn decode(&self, st: &mut State, token: u32) -> Result<Vec<f32>> {
        self.forward(st, token)
    }
}

/// Print the per-phase timing totals when `QWEN35_PHASE_TIME=1`.
pub fn phase_report() {
    phase::report();
}

/// Write logits rows in the Olala format: int32 rows, int32 vocab, f32 data.
pub fn write_olala(path: &str, rows: &[Vec<f32>]) -> Result<()> {
    use std::io::Write;
    let vocab = rows.first().map_or(0, Vec::len);
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(&(rows.len() as i32).to_le_bytes())?;
    f.write_all(&(vocab as i32).to_le_bytes())?;
    for r in rows {
        for &v in r {
            f.write_all(&v.to_le_bytes())?;
        }
    }
    f.flush()?;
    Ok(())
}

/// KV cache of one full-attention layer.
enum KvCache {
    /// The exact path: F16 values widened to f32 as the oracle stores them.
    F16 { k: Vec<f32>, v: Vec<f32> },
    /// Engine-native KV: INT8 keys/values with one f32 scale per token and KV head.
    Int8 {
        /// `[token][kv_head][head_dim]` key codes.
        k: Vec<i8>,
        /// `[token][kv_head]` key scales.
        ks: Vec<f32>,
        /// `[token/4][kv_head][head_dim][4]` value codes: four tokens packed per
        /// dimension so one 16-byte SDOT chunk covers 4 dims x 4 tokens.
        v: Vec<i8>,
        /// `[token][kv_head]` value scales.
        vs: Vec<f32>,
        /// Number of cached tokens.
        len: usize,
    },
}

impl KvCache {
    fn new(int8: bool) -> Self {
        if int8 {
            KvCache::Int8 {
                k: Vec::new(),
                ks: Vec::new(),
                v: Vec::new(),
                vs: Vec::new(),
                len: 0,
            }
        } else {
            KvCache::F16 {
                k: Vec::new(),
                v: Vec::new(),
            }
        }
    }

    fn is_int8(&self) -> bool {
        matches!(self, KvCache::Int8 { .. })
    }

    fn f16_slices(&self) -> (&[f32], &[f32]) {
        match self {
            KvCache::F16 { k, v } => (k, v),
            KvCache::Int8 { .. } => (&[], &[]),
        }
    }

    /// Append one token's K/V. `k` and `v` are `[kv_head][head_dim]`.
    fn append(&mut self, k: &[f32], v: &[f32], nkv: usize, hd: usize) {
        match self {
            KvCache::F16 { k: kc, v: vc } => {
                for h in 0..nkv {
                    for i in 0..hd {
                        kc.push(f16::from_f32(k[h * hd + i]).to_f32());
                        vc.push(f16::from_f32(v[h * hd + i]).to_f32());
                    }
                }
            }
            KvCache::Int8 {
                k: kq,
                ks,
                v: vq,
                vs,
                len,
            } => {
                let t = *len;
                // Start a fresh packed group (zero-filled) every four tokens.
                if t % 4 == 0 {
                    vq.resize(vq.len() + nkv * hd * 4, 0);
                }
                let g = t / 4;
                let m = t % 4;
                for h in 0..nkv {
                    let (kscale, kcodes) = quantize_i8(&k[h * hd..(h + 1) * hd]);
                    kq.extend_from_slice(&kcodes);
                    ks.push(kscale);
                    let (vscale, vcodes) = quantize_i8(&v[h * hd..(h + 1) * hd]);
                    let base = (g * nkv + h) * hd * 4;
                    for (d, &c) in vcodes.iter().enumerate() {
                        vq[base + d * 4 + m] = c;
                    }
                    vs.push(vscale);
                }
                *len = t + 1;
            }
        }
    }
}

/// Persistent per-sequence state: KV cache, GDN convolution windows and GDN
/// recurrences, one slot per layer.
pub struct State {
    kv: Vec<KvCache>,
    conv: Vec<Vec<f32>>,
    ssm: Vec<Vec<f32>>,
    pub pos: usize,
}

impl State {
    pub fn new(cfg: &Qwen35Config) -> Self {
        Self::with_kv_int8(cfg, kv_int8_enabled())
    }

    /// Build a state with an explicit KV cache format (for A/B tests and the
    /// server); `int8` selects engine-native INT8 KV over the exact F16 path.
    pub fn with_kv_int8(cfg: &Qwen35Config, int8: bool) -> Self {
        let nl = cfg.n_layers;
        let conv_dim = 2 * cfg.ssm_nk * cfg.ssm_dk + cfg.ssm_nv * cfg.ssm_dk;
        let mut conv = vec![Vec::new(); nl];
        let mut ssm = vec![Vec::new(); nl];
        for l in 0..nl {
            if !cfg.is_full_attn(l) {
                conv[l] = vec![0.0; (cfg.conv_k - 1) * conv_dim];
                ssm[l] = vec![0.0; cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dk];
            }
        }
        Self {
            kv: (0..nl).map(|_| KvCache::new(int8)).collect(),
            conv,
            ssm,
            pos: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_f32(path: &str) -> Vec<f32> {
        let b = std::fs::read(path).unwrap();
        bytemuck::cast_slice(&b).to_vec()
    }

    /// Deterministic xorshift fixture generator.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn f32(&mut self) -> f32 {
            ((self.next() >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        }
    }

    fn assert_same_bits(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{what}: element {i}: {a} vs {b}");
        }
    }

    #[test]
    fn int8_kv_kernels_match_scalar() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for hd in [16usize, 64, 256] {
            for _ in 0..4 {
                let a: Vec<i8> = (0..hd).map(|_| rng.next() as i8).collect();
                let b: Vec<i8> = (0..hd).map(|_| rng.next() as i8).collect();
                assert_eq!(dot_i8(&a, &b), dot_i8_scalar(&a, &b), "dot_i8 hd={hd}");
                let vblock: Vec<i8> = (0..hd * 4).map(|_| rng.next() as i8).collect();
                let wq = [3i8, -7, 127, -126];
                let mut x: Vec<f32> = (0..hd).map(|_| rng.f32()).collect();
                let mut y = x.clone();
                vmac4(&mut x, &vblock, wq, 0.37);
                vmac4_scalar(&mut y, &vblock, wq, 0.37);
                assert_eq!(x, y, "vmac4 hd={hd}");
            }
        }
    }

    #[test]
    fn int8_kv_pack_roundtrips() {
        let nkv = 2usize;
        let hd = 16usize;
        let mut cache = KvCache::new(true);
        let mut k_all = Vec::new();
        let mut v_all = Vec::new();
        for t in 0..5 {
            let k: Vec<f32> = (0..nkv * hd).map(|i| (t * 31 + i) as f32 * 0.1 - 2.0).collect();
            let v: Vec<f32> = (0..nkv * hd).map(|i| ((t * 17 + i) % 11) as f32 - 5.0).collect();
            k_all.push(k.clone());
            v_all.push(v.clone());
            cache.append(&k, &v, nkv, hd);
        }
        let KvCache::Int8 { k, ks, v, vs, len } = &cache else {
            panic!("expected an INT8 cache")
        };
        assert_eq!(*len, 5);
        for t in 0..5 {
            for h in 0..nkv {
                let (ks_want, k_want) = quantize_i8(&k_all[t][h * hd..(h + 1) * hd]);
                let (vs_want, v_want) = quantize_i8(&v_all[t][h * hd..(h + 1) * hd]);
                assert_eq!(ks[t * nkv + h].to_bits(), ks_want.to_bits());
                assert_eq!(vs[t * nkv + h].to_bits(), vs_want.to_bits());
                for d in 0..hd {
                    assert_eq!(k[(t * nkv + h) * hd + d], k_want[d]);
                    let packed = v[((t / 4 * nkv + h) * hd + d) * 4 + t % 4];
                    assert_eq!(packed, v_want[d], "token {t} head {h} dim {d}");
                }
            }
        }
    }

    /// The NEON kernels must reproduce the scalar reference bit for bit, on random
    /// data and on the edge patterns (zeros, saturated codes, extreme scales).

    #[test]
    fn prefill_row_split_matches_llama_cpp() {
        // forward_mul_mat_one_chunk: gemm for `nrows - nrows % 4` when nrows > 3.
        assert_eq!(gemm_rows(1), 0);
        assert_eq!(gemm_rows(2), 0);
        assert_eq!(gemm_rows(3), 0);
        assert_eq!(gemm_rows(4), 4);
        assert_eq!(gemm_rows(5), 4);
        assert_eq!(gemm_rows(7), 4);
        assert_eq!(gemm_rows(8), 8);
        assert_eq!(gemm_rows(512), 512);
    }

    #[test]
    fn gemm_row_tails_track_the_gemv_ingredients() {
        // Same integer ingredients, different f32 tail: the two kernels must agree
        // closely (a wiring error would be off by much more).
        let mut rng = Rng(0x0123_4567_89ab_cdef);
        for trial in 0..4 {
            let (q4s, q5s, q6s, q8ws) = sample_repack_sources(&mut rng, trial);
            let q4 = repack_q4k_8(&q4s, 8, 4);
            let q5 = repack_q5k_8(&q5s, 8, 4);
            let q6 = repack_q6k_8(&q6s, 8, 4);
            let q8w = repack_q8_0_4(&q8ws, 4, 32);
            let x: Vec<f32> = (0..1024).map(|_| rng.f32()).collect();
            let a_k = quantize_q8_k(&x);
            let a_0 = quantize_q8_0(&x);
            let a_0g = quantize_q8_0_gemm(&x);
            let check = |g: f32, v: f32, what: &str| {
                if !g.is_finite() || !v.is_finite() {
                    // Extreme-scale fixtures overflow both kernels; only the
                    // finiteness class has to agree.
                    assert_eq!(g.is_nan(), v.is_nan(), "{what}: {g} vs {v}");
                    return;
                }
                assert!(
                    (g - v).abs() <= 1e-2 * v.abs().max(1.0),
                    "{what}: {g} vs {v}"
                );
            };
            for r in 0..8 {
                let row4 = &q4[r * 4 * 144..(r + 1) * 4 * 144];
                check(dot_q4k_gemm_row(row4, &a_k), dot_q4k_q8k(row4, &a_k), "q4k");
                let row5 = &q5[r * 4 * 176..(r + 1) * 4 * 176];
                check(dot_q5k_gemm_row(row5, &a_k), dot_q5k_q8k(row5, &a_k), "q5k");
                let row6 = &q6[r * 4 * 210..(r + 1) * 4 * 210];
                check(dot_q6k_gemm_row(row6, &a_k), dot_q6k_q8k(row6, &a_k), "q6k");
            }
            for r in 0..4 {
                let row8 = &q8w[r * 32 * 34..(r + 1) * 32 * 34];
                check(
                    dot_q8_0_gemm_row(row8, &a_0g),
                    dot_q8_0_q8_0(row8, &a_0),
                    "q8_0",
                );
            }
        }
    }

    #[test]
    fn batched_prefill_predicts_the_oracle_tokens() {
        let path = "/mnt/models/unsloth-qwen3.5-0.8B-gguf/Qwen3.5-0.8B-Q4_K_M.gguf";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipping: Qwen3.5 GGUF not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        let model = Model::new(&g).unwrap();
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        // "Hello": the oracle's greedy continuation is 11, 271.
        let mut st = State::new(&model.cfg);
        let l0 = model.forward_batch(&mut st, &[9419]).unwrap();
        assert_eq!(argmax(&l0), 11);
        let l1 = model.forward(&mut st, 11).unwrap();
        assert_eq!(argmax(&l1), 271);
        // "The capital of France is": the oracle's next token is 279.
        let mut st = State::new(&model.cfg);
        let l = model
            .forward_batch(&mut st, &[760, 6511, 314, 9338, 369])
            .unwrap();
        assert_eq!(argmax(&l), 279);
        // A one-token batch is the plain decode path, bit for bit.
        let mut st_a = State::new(&model.cfg);
        let one_batch = model.forward_batch(&mut st_a, &[9419]).unwrap();
        let mut st_b = State::new(&model.cfg);
        let one_seq = model.forward(&mut st_b, 9419).unwrap();
        assert_eq!(one_batch, one_seq);
    }

    #[test]
    fn neon_matches_scalar_bit_exactly() {
        if crate::cpu_moe::neon_dot_f32(&[1.0], &[1.0]).is_none() {
            eprintln!("skipping: host has no Neon backend");
            return;
        }
        let mut rng = Rng(0x243f_6a88_85a3_08d3);
        // f32 dot / mad
        for n in [16usize, 64, 128, 256, 130] {
            for trial in 0..4 {
                let mut x: Vec<f32> = (0..n).map(|_| rng.f32()).collect();
                let mut y: Vec<f32> = (0..n).map(|_| rng.f32()).collect();
                if trial == 0 {
                    x.fill(0.0);
                    y.fill(0.0);
                } else if trial == 1 {
                    for (v, k) in x.iter_mut().zip(0..) {
                        *v = match k % 5 {
                            0 => -0.0,
                            1 => 1e-40,
                            2 => -1e-40,
                            3 => f32::MIN_POSITIVE,
                            _ => f32::MAX,
                        };
                    }
                    for (v, k) in y.iter_mut().zip(0..) {
                        *v = match k % 4 {
                            0 => 127.0,
                            1 => -127.0,
                            2 => 0.5,
                            _ => -0.5,
                        };
                    }
                }
                if let Some(v) = crate::cpu_moe::neon_dot_f32(&x, &y) {
                    assert_eq!(
                        v.to_bits(),
                        dot_f32_scalar(&x, &y).to_bits(),
                        "dot_f32 n={n} trial={trial}"
                    );
                }
                let mut a = y.clone();
                let mut b = y.clone();
                if crate::cpu_moe::neon_mad_f32(&mut a, &x, 0.37).is_some() {
                    mad_f32_scalar(&mut b, &x, 0.37);
                    assert_same_bits(&a, &b, "mad_f32");
                }
            }
        }

        // Repacked GEMV kernels, on random blocks and on saturated/edge blocks.
        let mut gemv_checks = 0usize;
        for trial in 0..6 {
            let (q4s, q5s, q6s, q8ws) = sample_repack_sources(&mut rng, trial);
            let q4 = repack_q4k_8(&q4s, 8, 4);
            let q5 = repack_q5k_8(&q5s, 8, 4);
            let q6 = repack_q6k_8(&q6s, 8, 4);
            let q8w = repack_q8_0_4(&q8ws, 4, 32);
            let x: Vec<f32> = (0..1024)
                .map(|k| match (trial, k % 7) {
                    (0, _) => 0.0,
                    (1, 0) => -0.0,
                    (1, 1) => 1e-42,
                    (1, 2) => -1e-42,
                    (1, 3) => 1.0,
                    (1, 4) => -1.0,
                    _ => rng.f32(),
                })
                .collect();
            let a_k = quantize_q8_k(&x);
            let a_0 = quantize_q8_0(&x);
            if let Some(v) = crate::cpu_moe::neon_gemv_q4k_8(&q4, 4, &a_k) {
                assert_same_bits(&v, &gemv_q4k_8(&q4, 4, &a_k), "gemv_q4k_8");
                gemv_checks += 1;
            }
            if let Some(v) = crate::cpu_moe::neon_gemv_q5k_8(&q5, 4, &a_k) {
                assert_same_bits(&v, &gemv_q5k_8(&q5, 4, &a_k), "gemv_q5k_8");
                gemv_checks += 1;
            }
            if let Some(v) = crate::cpu_moe::neon_gemv_q6k_8(&q6, 4, &a_k) {
                assert_same_bits(&v, &gemv_q6k_8(&q6, 4, &a_k), "gemv_q6k_8");
                gemv_checks += 1;
            }
            if let Some(v) = crate::cpu_moe::neon_gemv_q8_0_4(&q8w, 32, &a_0) {
                assert_same_bits(&v, &gemv_q8_0_4(&q8w, 32, &a_0), "gemv_q8_0_4");
                gemv_checks += 1;
            }
        }
        eprintln!("neon gemv bit-equality checks: {gemv_checks}");

        // NEON GEMM rows (integer sums in NEON, f32 tail shared) vs the scalar mirrors.
        let mut gemm_checks = 0usize;
        for trial in 0..6 {
            let (q4, q5, q6, q8w) = sample_repack_sources(&mut rng, trial);
            let x: Vec<f32> = (0..1024).map(|_| rng.f32()).collect();
            let a_k = quantize_q8_k(&x);
            let a_0 = quantize_q8_0_gemm(&x);
            for r in 0..8 {
                let row4 = &q4[r * 4 * 144..(r + 1) * 4 * 144];
                if let Some(v) = crate::cpu_moe::neon_gemm_row(GgmlType::Q4K, row4, &a_k) {
                    assert_eq!(
                        v.to_bits(),
                        dot_q4k_gemm_row(row4, &a_k).to_bits(),
                        "gemm_row_q4k"
                    );
                    gemm_checks += 1;
                }
                let row5 = &q5[r * 4 * 176..(r + 1) * 4 * 176];
                if let Some(v) = crate::cpu_moe::neon_gemm_row(GgmlType::Q5K, row5, &a_k) {
                    assert_eq!(
                        v.to_bits(),
                        dot_q5k_gemm_row(row5, &a_k).to_bits(),
                        "gemm_row_q5k"
                    );
                    gemm_checks += 1;
                }
                let row6 = &q6[r * 4 * 210..(r + 1) * 4 * 210];
                if let Some(v) = crate::cpu_moe::neon_gemm_row(GgmlType::Q6K, row6, &a_k) {
                    assert_eq!(
                        v.to_bits(),
                        dot_q6k_gemm_row(row6, &a_k).to_bits(),
                        "gemm_row_q6k"
                    );
                    gemm_checks += 1;
                }
            }
            for r in 0..4 {
                let row8 = &q8w[r * 32 * 34..(r + 1) * 32 * 34];
                if let Some(v) = crate::cpu_moe::neon_gemm_row_q8_0(row8, &a_0) {
                    assert_eq!(
                        v.to_bits(),
                        dot_q8_0_gemm_row(row8, &a_0).to_bits(),
                        "gemm_row_q8_0"
                    );
                    gemm_checks += 1;
                }
            }
        }
        eprintln!("neon gemm-row bit-equality checks: {gemm_checks}");
    }

    /// Raw source blocks (8 or 4 rows) for the repack kernels: random in most
    /// trials, all-zero / all-0xFF / extreme-scale in the edge trials.
    fn sample_repack_sources(rng: &mut Rng, trial: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut q4 = vec![0u8; 8 * 4 * 144];
        let mut q5 = vec![0u8; 8 * 4 * 176];
        let mut q6 = vec![0u8; 8 * 4 * 210];
        let mut q8w = vec![0u8; 4 * 32 * 34];
        for r in 0..8 {
            for b in 0..4 {
                let o4 = (r * 4 + b) * 144;
                let o5 = (r * 4 + b) * 176;
                let o6 = (r * 4 + b) * 210;
                let d = match trial {
                    2 => 0.0,
                    3 => 65504.0,
                    4 => 1e-5,
                    _ => 0.001 + (rng.next() & 0xFF) as f32 / 4096.0,
                };
                for blk in [&mut q4[o4..o4 + 144], &mut q5[o5..o5 + 176]] {
                    blk[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                    blk[2..4].copy_from_slice(&f16::from_f32(d * 0.5).to_le_bytes());
                    for byte in blk[4..].iter_mut() {
                        *byte = match trial {
                            2 => 0,
                            3 => 0xFF,
                            _ => rng.next() as u8,
                        };
                    }
                }
                q6[o6..o6 + 2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                for byte in q6[o6 + 2..o6 + 210].iter_mut() {
                    *byte = match trial {
                        2 => 0,
                        3 => 0xFF,
                        _ => rng.next() as u8,
                    };
                }
            }
        }
        for r in 0..4 {
            for b in 0..32 {
                let o = (r * 32 + b) * 34;
                q8w[o..o + 2].copy_from_slice(
                    &f16::from_f32(0.01 + (rng.next() & 0xFF) as f32 / 8192.0).to_le_bytes(),
                );
                for byte in q8w[o + 2..o + 34].iter_mut() {
                    *byte = match trial {
                        2 => 0,
                        3 => 0xFF,
                        _ => rng.next() as u8,
                    };
                }
            }
        }
        (q4, q5, q6, q8w)
    }

    #[test]
    fn repack_gemv_synthetic_q4k() {
        // One Q4_K block per row, 8 rows: d = 1, dmin = 0, every scale = 1,
        // qs low nibbles = 1, activation all ones.
        let mut block = [0u8; 144];
        block[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        block[4..16].copy_from_slice(&[1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]);
        for q in block[16..].iter_mut() {
            *q = 0x01;
        }
        let mut src = vec![0u8; 8 * 144];
        for r in 0..8 {
            src[r * 144..(r + 1) * 144].copy_from_slice(&block);
        }
        let rep = repack_q4k_8(&src, 8, 1);
        let q8 = Q8K {
            d: vec![1.0],
            qs: vec![1; 256],
            bsums: vec![16; 16],
        };
        let out = gemv_q4k_8(&rep, 1, &q8);
        eprintln!("synthetic q4k gemv: {out:?}");
        for (r, v) in out.iter().enumerate() {
            assert!((v - 128.0).abs() < 1e-3, "row {r}: {v}");
        }
    }

    #[test]
    fn repack_gemv_matches_vec_dot_path() {
        let path = "/mnt/models/unsloth-qwen3.5-0.8B-gguf/Qwen3.5-0.8B-Q4_K_M.gguf";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipping: Qwen3.5 GGUF not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        for name in [
            "blk.0.ffn_gate.weight",
            "blk.0.attn_qkv.weight",
            "blk.0.ffn_down.weight",
            "blk.0.ssm_alpha.weight",
        ] {
            let m = mat_tensor(&g, name).unwrap();
            let x: Vec<f32> = (0..m.cols).map(|i| ((i as f32) * 0.013).sin()).collect();
            let rep = m.repacked.as_ref().unwrap();
            let got = matvec(&m, &x);
            let mut m2 = mat_tensor(&g, name).unwrap();
            m2.repacked = None;
            let want = matvec(&m2, &x);
            let maxdiff = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let nan = got.iter().filter(|v| !v.is_finite()).count();
            eprintln!(
                "{name}: rows {} cols {} rep {}B maxdiff {maxdiff} nonfinite {nan} got0 {} want0 {}",
                m.rows,
                m.cols,
                rep.len(),
                got[0],
                want[0]
            );
            assert!(nan == 0 && maxdiff < 1e-2, "{name}");
        }
    }
}

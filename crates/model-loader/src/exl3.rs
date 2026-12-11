//! EXL3 trellis weight decoding.
//!
//! This follows exllamav3's MIT format and the CPU reference in vllm.cpp
//! (`src/vt/cpu/cpu_exl3_dequant.cpp`). The stored trellis is a tail-biting
//! rate-1 stream of 16-bit codewords over 16x16 tiles; each codeword is decoded
//! through a codebook and scattered with the tensor-core permutation.

use half::f16;

use crate::error::{Exl3Error, Result};
use crate::safetensors::SafeTensors;

const HAD_DIM: usize = 128;

/// EXL3 codebook selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codebook {
    Inst3,
    Mcg,
    Mul1,
}

impl Codebook {
    /// Select from the marker tensors: `.mul1` wins over `.mcg`, and neither
    /// means the default 3INST codebook.
    pub fn from_markers(mul1: bool, mcg: bool) -> Result<Self> {
        match (mul1, mcg) {
            (true, true) => {
                Err(Exl3Error("both .mul1 and .mcg codebook markers are present".into()).into())
            }
            (true, false) => Ok(Self::Mul1),
            (false, true) => Ok(Self::Mcg),
            (false, false) => Ok(Self::Inst3),
        }
    }
}

/// One EXL3-quantized linear, borrowing its trellis from a safetensors shard.
#[derive(Debug, Clone)]
pub struct Exl3Tensor<'a> {
    pub trellis: &'a [u8],
    pub suh: Vec<u16>,
    pub svh: Vec<u16>,
    pub k: usize,
    pub n: usize,
    pub bits: usize,
    pub codebook: Codebook,
}

impl<'a> Exl3Tensor<'a> {
    /// Build from `<prefix>.trellis`, `.suh`, `.svh` and an optional codebook
    /// marker in one safetensors shard.
    pub fn from_shard(shard: &'a SafeTensors, prefix: &str) -> Result<Self> {
        let trellis = shard
            .tensor(&format!("{prefix}.trellis"))
            .ok_or_else(|| Exl3Error(format!("missing {prefix}.trellis")))?;
        if trellis.shape.len() != 3 {
            return Err(Exl3Error(format!(
                "{prefix}.trellis must be rank 3, got {:?}",
                trellis.shape
            ))
            .into());
        }
        let k = trellis.shape[0] * 16;
        let n = trellis.shape[1] * 16;
        let bits = trellis.shape[2] / 16;
        if bits == 0 || bits > 8 || trellis.shape[2] != 16 * bits {
            return Err(Exl3Error(format!(
                "{prefix}.trellis has invalid last dim {}",
                trellis.shape[2]
            ))
            .into());
        }
        let suh = f16_bits(shard, &format!("{prefix}.suh"))?;
        let svh = f16_bits(shard, &format!("{prefix}.svh"))?;
        if suh.len() != k || svh.len() != n {
            return Err(Exl3Error(format!(
                "{prefix}: suh/svh lengths ({}, {}) do not match trellis ({k}, {n})",
                suh.len(),
                svh.len()
            ))
            .into());
        }
        let mul1 = shard.tensor(&format!("{prefix}.mul1")).is_some();
        let mcg = shard.tensor(&format!("{prefix}.mcg")).is_some();
        Ok(Self {
            trellis: trellis.data,
            suh,
            svh,
            k,
            n,
            bits,
            codebook: Codebook::from_markers(mul1, mcg)?,
        })
    }

    /// Dequantize the full linear weight into row-major `[k, n]` f32.
    pub fn dequantize(&self, out: &mut [f32]) -> Result<()> {
        dequantize_linear(
            self.trellis,
            &self.suh,
            &self.svh,
            self.k,
            self.n,
            self.bits,
            self.codebook,
            out,
        )
    }
}

fn f16_bits(shard: &SafeTensors, name: &str) -> Result<Vec<u16>> {
    let tensor = shard
        .tensor(name)
        .ok_or_else(|| Exl3Error(format!("missing {name}")))?;
    if tensor.dtype != crate::safetensors::Dtype::F16 {
        return Err(Exl3Error(format!("{name} must be F16, got {:?}", tensor.dtype)).into());
    }
    Ok(tensor
        .data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect())
}

/// One uint32 from the trellis byte view, assembled from two unaligned u16s.
fn tile_word32(tile: &[u8], index: usize) -> u32 {
    let b = &tile[index * 4..index * 4 + 4];
    u32::from(u16::from_le_bytes([b[0], b[1]]))
        | (u32::from(u16::from_le_bytes([b[2], b[3]])) << 16)
}

/// Tail-biting 16-bit codeword for weight `t` in a tile.
pub fn tile_codeword(tile: &[u8], bits: usize, t: usize) -> u16 {
    let words32 = (bits * 256 / 32) as i64;
    let b0 = (t * bits) as i64 + bits as i64 - 16 + 256 * bits as i64;
    let b1 = b0 + 16;
    let i0 = b0 / 32;
    let i1 = (b1 - 1) / 32;
    let s0 = (i1 + 1) * 32 - b1;
    let a = tile_word32(tile, (i0 % words32) as usize);
    let b = tile_word32(tile, (i1 % words32) as usize);
    (((u64::from(a) << 32) | u64::from(b)) >> s0) as u16
}

pub(crate) fn round_half(value: f32) -> f32 {
    f16::from_f32(value).to_f32()
}

/// Decode one 16-bit codeword through the selected codebook.
pub fn decode_codeword(codeword: u16, codebook: Codebook) -> f32 {
    let mut x = u32::from(codeword);
    if codebook == Codebook::Mul1 {
        x = x.wrapping_mul(0x83DC_D12D);
        let byte_sum = (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + ((x >> 24) & 0xff);
        let h = f16::from_bits((0x6400 + byte_sum) as u16).to_f32();
        let k_inv = f16::from_bits(0x1eee).to_f32();
        let k_bias = f16::from_bits(0xc931).to_f32();
        return round_half(h * k_inv + k_bias);
    }
    x = match codebook {
        Codebook::Inst3 => x.wrapping_mul(89_226_354).wrapping_add(64_248_484),
        Codebook::Mcg => x.wrapping_mul(0xCBAC_1FED),
        Codebook::Mul1 => unreachable!(),
    };
    x = (x & 0x8fff_8fff) ^ 0x3b60_3b60;
    let lo = f16::from_bits((x & 0xffff) as u16).to_f32();
    let hi = f16::from_bits((x >> 16) as u16).to_f32();
    round_half(lo + hi)
}

/// Map codeword index `t` to its row-major position inside a 16x16 tile.
pub fn tile_row_major_index(t: usize) -> usize {
    let lane = t >> 3;
    let sub = t & 7;
    const ROW_OFFSET: [usize; 8] = [0, 1, 8, 9, 0, 1, 8, 9];
    let r = (lane % 4) * 2 + ROW_OFFSET[sub];
    let c = lane / 4 + if sub < 4 { 0 } else { 8 };
    r * 16 + c
}

/// Decode one tile into row-major 16x16 weights.
pub fn decode_tile(tile: &[u8], bits: usize, codebook: Codebook, out: &mut [f32; 256]) {
    for t in 0..256 {
        out[tile_row_major_index(t)] = decode_codeword(tile_codeword(tile, bits, t), codebook);
    }
}

/// Whether the aarch64 NEON fast paths can run on this CPU.
fn use_neon() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        crate::exl3_neon::available()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Reconstruct the raw trellis into row-major `[k, n]` f32 before Hadamards.
pub fn reconstruct_inner(
    trellis: &[u8],
    k: usize,
    n: usize,
    bits: usize,
    codebook: Codebook,
    out: &mut [f32],
) -> Result<()> {
    reconstruct_inner_impl(trellis, k, n, bits, codebook, out, use_neon())
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_inner_impl(
    trellis: &[u8],
    k: usize,
    n: usize,
    bits: usize,
    codebook: Codebook,
    out: &mut [f32],
    use_neon: bool,
) -> Result<()> {
    if !(1..=8).contains(&bits) {
        return Err(Exl3Error(format!("bits must be in [1, 8], got {bits}")).into());
    }
    if k == 0 || n == 0 || !k.is_multiple_of(16) || !n.is_multiple_of(16) {
        return Err(Exl3Error(format!(
            "k and n must be positive multiples of 16, got {k} and {n}"
        ))
        .into());
    }
    if out.len() != k * n {
        return Err(Exl3Error(format!(
            "output has {} values, expected {}",
            out.len(),
            k * n
        ))
        .into());
    }
    let tiles_k = k / 16;
    let tiles_n = n / 16;
    let tile_bytes = 16 * bits * 2;
    if trellis.len() < tiles_k * tiles_n * tile_bytes {
        return Err(Exl3Error(format!(
            "trellis has {} bytes, expected {}",
            trellis.len(),
            tiles_k * tiles_n * tile_bytes
        ))
        .into());
    }
    #[cfg(target_arch = "aarch64")]
    let plan = if use_neon && codebook == Codebook::Mul1 {
        Some(crate::exl3_neon::CodewordPlan::new(bits))
    } else {
        None
    };
    #[cfg(not(target_arch = "aarch64"))]
    let _ = use_neon;
    let mut tile_out = [0.0f32; 256];
    for i in 0..tiles_k {
        for j in 0..tiles_n {
            let start = (i * tiles_n + j) * tile_bytes;
            let tile = &trellis[start..start + tile_bytes];
            #[cfg(target_arch = "aarch64")]
            {
                if let Some(plan) = &plan {
                    // SAFETY: `use_neon` only came back true after the fp16
                    // conversion instructions were detected at runtime.
                    unsafe { crate::exl3_neon::decode_tile_mul1(tile, plan, &mut tile_out) };
                } else {
                    decode_tile(tile, bits, codebook, &mut tile_out);
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            decode_tile(tile, bits, codebook, &mut tile_out);
            for r in 0..16 {
                let dst = (i * 16 + r) * n + j * 16;
                out[dst..dst + 16].copy_from_slice(&tile_out[r * 16..r * 16 + 16]);
            }
        }
    }
    Ok(())
}

fn fwht128(out: &mut [f32], base: usize, stride: usize, lanes: usize) {
    let mut len = 1;
    while len < HAD_DIM {
        for i in (0..HAD_DIM).step_by(2 * len) {
            for j in 0..len {
                for c in 0..lanes {
                    let a = base + (i + j) * stride + c;
                    let b = base + (i + j + len) * stride + c;
                    let u = out[a];
                    let v = out[b];
                    out[a] = u + v;
                    out[b] = u - v;
                }
            }
        }
        len <<= 1;
    }
}

/// Full weight-side EXL3 dequantization: trellis, Hadamard-128 on both axes,
/// and the per-channel `suh`/`svh` scales, with fp16 rounding after each stage.
#[allow(clippy::too_many_arguments)]
pub fn dequantize_linear(
    trellis: &[u8],
    suh: &[u16],
    svh: &[u16],
    k: usize,
    n: usize,
    bits: usize,
    codebook: Codebook,
    out: &mut [f32],
) -> Result<()> {
    validate_linear(k, n, suh, svh)?;
    dequantize_validated(trellis, suh, svh, k, n, bits, codebook, out, use_neon())
}

/// Fully scalar variant of [`dequantize_linear`], the parity oracle for the
/// NEON tests.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn dequantize_linear_scalar(
    trellis: &[u8],
    suh: &[u16],
    svh: &[u16],
    k: usize,
    n: usize,
    bits: usize,
    codebook: Codebook,
    out: &mut [f32],
) -> Result<()> {
    validate_linear(k, n, suh, svh)?;
    dequantize_validated(trellis, suh, svh, k, n, bits, codebook, out, false)
}

fn validate_linear(k: usize, n: usize, suh: &[u16], svh: &[u16]) -> Result<()> {
    if !k.is_multiple_of(HAD_DIM) || !n.is_multiple_of(HAD_DIM) {
        return Err(Exl3Error(format!(
            "k and n must be multiples of {HAD_DIM}, got {k} and {n}"
        ))
        .into());
    }
    if suh.len() != k || svh.len() != n {
        return Err(Exl3Error(format!(
            "suh/svh lengths ({}, {}) must match k/n ({k}, {n})",
            suh.len(),
            svh.len()
        ))
        .into());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dequantize_validated(
    trellis: &[u8],
    suh: &[u16],
    svh: &[u16],
    k: usize,
    n: usize,
    bits: usize,
    codebook: Codebook,
    out: &mut [f32],
    use_neon: bool,
) -> Result<()> {
    reconstruct_inner_impl(trellis, k, n, bits, codebook, out, use_neon)?;
    let scale = 1.0f32 / (HAD_DIM as f32).sqrt();

    #[cfg(target_arch = "aarch64")]
    if use_neon {
        dequantize_tail_neon(out, k, n, suh, svh, scale);
        return Ok(());
    }
    dequantize_tail_scalar(out, k, n, suh, svh, scale);
    Ok(())
}

fn dequantize_tail_scalar(
    out: &mut [f32],
    k: usize,
    n: usize,
    suh: &[u16],
    svh: &[u16],
    scale: f32,
) {
    hadamard_rows_scalar(out, k, n, scale);
    suh_scale_scalar(out, n, suh);
    hadamard_cols_scalar(out, k, n, scale);
    svh_scale_scalar(out, k, n, svh);
}

fn hadamard_rows_scalar(out: &mut [f32], k: usize, n: usize, scale: f32) {
    for b in (0..k).step_by(HAD_DIM) {
        fwht128(out, b * n, n, n);
        for i in 0..HAD_DIM {
            let row = (b + i) * n;
            for value in &mut out[row..row + n] {
                *value = round_half(*value * scale);
            }
        }
    }
}

fn suh_scale_scalar(out: &mut [f32], n: usize, suh: &[u16]) {
    for (i, suh) in suh.iter().enumerate() {
        let s = f16::from_bits(*suh).to_f32();
        let row = i * n;
        for value in &mut out[row..row + n] {
            *value = round_half(*value * s);
        }
    }
}

fn hadamard_cols_scalar(out: &mut [f32], k: usize, n: usize, scale: f32) {
    for i in 0..k {
        let row = i * n;
        for b in (0..n).step_by(HAD_DIM) {
            fwht128(out, row + b, 1, 1);
            for j in 0..HAD_DIM {
                out[row + b + j] = round_half(out[row + b + j] * scale);
            }
        }
    }
}

fn svh_scale_scalar(out: &mut [f32], k: usize, n: usize, svh: &[u16]) {
    for i in 0..k {
        let row = i * n;
        for (j, scale) in svh.iter().enumerate() {
            out[row + j] = round_half(out[row + j] * f16::from_bits(*scale).to_f32());
        }
    }
}

/// NEON twins of the scalar stages. Each loop keeps the scalar order of
/// operations and rounding points; only the element loop is vectorized.
#[cfg(target_arch = "aarch64")]
fn dequantize_tail_neon(out: &mut [f32], k: usize, n: usize, suh: &[u16], svh: &[u16], scale: f32) {
    hadamard_rows_neon(out, k, n, scale);
    suh_scale_neon(out, n, suh);
    hadamard_cols_neon(out, k, n, scale);
    svh_scale_neon(out, k, n, svh);
}

// SAFETY (all `*_neon` stages): aarch64 baseline includes NEON, and the fp16
// rounding is only reached when the caller detected the fp16 extension.
#[cfg(target_arch = "aarch64")]
fn hadamard_rows_neon(out: &mut [f32], k: usize, n: usize, scale: f32) {
    for b in (0..k).step_by(HAD_DIM) {
        unsafe { crate::exl3_neon::fwht128(out, b * n, n, n) };
        for i in 0..HAD_DIM {
            let row = (b + i) * n;
            unsafe { crate::exl3_neon::scale_round(&mut out[row..row + n], scale) };
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn suh_scale_neon(out: &mut [f32], n: usize, suh: &[u16]) {
    for (i, suh) in suh.iter().enumerate() {
        let row = i * n;
        let s = f16::from_bits(*suh).to_f32();
        unsafe { crate::exl3_neon::scale_round(&mut out[row..row + n], s) };
    }
}

#[cfg(target_arch = "aarch64")]
fn hadamard_cols_neon(out: &mut [f32], k: usize, n: usize, scale: f32) {
    for i in 0..k {
        let row = i * n;
        for b in (0..n).step_by(HAD_DIM) {
            let block = &mut out[row + b..row + b + HAD_DIM];
            unsafe {
                crate::exl3_neon::fwht128_block(block);
                crate::exl3_neon::scale_round(block, scale);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn svh_scale_neon(out: &mut [f32], k: usize, n: usize, svh: &[u16]) {
    for i in 0..k {
        let row = i * n;
        unsafe { crate::exl3_neon::mul_svh_round(&mut out[row..row + n], svh) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permutation_is_a_bijection() {
        let mut seen = [false; 256];
        for t in 0..256 {
            let index = tile_row_major_index(t);
            assert!(!seen[index]);
            seen[index] = true;
        }
        assert!(seen.iter().all(|v| *v));
    }

    #[test]
    fn mul1_known_codewords() {
        assert_eq!(decode_codeword(0, Codebook::Mul1), -3.453125);
        assert!((decode_codeword(1, Codebook::Mul1) - 0.6411133).abs() < 1e-6);
    }

    #[test]
    fn zero_trellis_reconstructs_constant() {
        let k = 32;
        let n = 16;
        let bits = 3;
        let trellis = vec![0u8; k / 16 * n / 16 * 16 * bits * 2];
        let mut out = vec![0.0f32; k * n];
        reconstruct_inner(&trellis, k, n, bits, Codebook::Mul1, &mut out).unwrap();
        let expected = decode_codeword(0, Codebook::Mul1);
        for value in out {
            assert_eq!(value, expected);
        }
    }

    // -----------------------------------------------------------------------
    // NEON parity
    // -----------------------------------------------------------------------

    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 33) as u32
    }

    /// Finite values spanning roughly 2^-27 to 2^33, so the fp16 rounding
    /// points see both subnormals and overflow to infinity.
    fn random_f32(state: &mut u64) -> f32 {
        let bits = lcg(state);
        let sign = bits & 1;
        let exponent = 100 + ((bits >> 1) % 60);
        let mantissa = (bits >> 8) & 0x007F_FFFF;
        f32::from_bits((sign << 31) | (exponent << 23) | mantissa)
    }

    fn assert_bits_eq(expected: &[f32], actual: &[f32], what: &str) {
        assert_eq!(expected.len(), actual.len());
        for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{what}: mismatch at {i}: scalar {a:e} ({:08x}) neon {b:e} ({:08x})",
                a.to_bits(),
                b.to_bits()
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_mul1_matches_scalar_for_every_codeword() {
        if !crate::exl3_neon::available() {
            eprintln!("skipping: fp16 conversion instructions are not available");
            return;
        }
        for base in (0..=u32::from(u16::MAX)).step_by(4) {
            let codewords = [
                base as u16,
                (base + 1) as u16,
                (base + 2) as u16,
                (base + 3) as u16,
            ];
            let got = crate::exl3_neon::decode_mul1x4_for_test(codewords);
            for (q, codeword) in codewords.iter().enumerate() {
                let want = decode_codeword(*codeword, Codebook::Mul1);
                assert_eq!(
                    got[q].to_bits(),
                    want.to_bits(),
                    "codeword {codeword}: scalar {want:e} neon {:e}",
                    got[q]
                );
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_hadamard_rows_match_scalar() {
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let (k, n) = (256, 256);
        let mut data = vec![0.0f32; k * n];
        for value in &mut data {
            *value = random_f32(&mut state);
        }
        let mut scalar = data.clone();
        let mut neon = data;
        for b in (0..k).step_by(HAD_DIM) {
            fwht128(&mut scalar, b * n, n, n);
            // SAFETY: aarch64 baseline includes NEON.
            unsafe { crate::exl3_neon::fwht128(&mut neon, b * n, n, n) };
        }
        assert_bits_eq(&scalar, &neon, "row-block Hadamard");
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_hadamard_block_matches_scalar() {
        let mut state = 0x0BAD_F00D_DEAD_BEEFu64;
        for _ in 0..16 {
            let mut data = [0.0f32; HAD_DIM];
            for value in &mut data {
                *value = random_f32(&mut state);
            }
            let mut scalar = data;
            let mut neon = data;
            fwht128(&mut scalar, 0, 1, 1);
            // SAFETY: aarch64 baseline includes NEON.
            unsafe { crate::exl3_neon::fwht128_block(&mut neon) };
            assert_bits_eq(&scalar, &neon, "column-block Hadamard");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_scale_round_matches_scalar() {
        if !crate::exl3_neon::available() {
            eprintln!("skipping: fp16 conversion instructions are not available");
            return;
        }
        let mut state = 0xFEED_FACE_CAFE_BEEFu64;
        let scale = 1.0f32 / (HAD_DIM as f32).sqrt();
        for _ in 0..64 {
            let mut data = vec![0.0f32; 132];
            for value in &mut data {
                *value = random_f32(&mut state);
            }
            let expected: Vec<f32> = data.iter().map(|value| round_half(value * scale)).collect();
            let mut actual = data;
            // SAFETY: fp16 availability checked above.
            unsafe { crate::exl3_neon::scale_round(&mut actual, scale) };
            assert_bits_eq(&expected, &actual, "scale + round");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_svh_round_matches_scalar() {
        if !crate::exl3_neon::available() {
            eprintln!("skipping: fp16 conversion instructions are not available");
            return;
        }
        let mut state = 0xDEAD_10CC_5EED_1234u64;
        let n = 260;
        // Finite fp16 bit patterns, as a real svh vector would be.
        let svh: Vec<u16> = (0..n)
            .map(|_| {
                loop {
                    let bits = lcg(&mut state) as u16;
                    if (bits >> 10) & 0x1f != 0x1f {
                        break bits;
                    }
                }
            })
            .collect();
        let mut data = vec![0.0f32; n];
        for value in &mut data {
            *value = random_f32(&mut state);
        }
        let expected: Vec<f32> = data
            .iter()
            .zip(&svh)
            .map(|(value, bits)| round_half(value * f16::from_bits(*bits).to_f32()))
            .collect();
        let mut actual = data;
        // SAFETY: fp16 availability checked above.
        unsafe { crate::exl3_neon::mul_svh_round(&mut actual, &svh) };
        assert_bits_eq(&expected, &actual, "svh multiply + round");
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_reconstruct_matches_scalar_for_every_bit_width() {
        if !crate::exl3_neon::available() {
            eprintln!("skipping: fp16 conversion instructions are not available");
            return;
        }
        let mut state = 0x5555_AAAA_3333_CCCCu64;
        let (k, n) = (32, 32);
        for bits in 1..=8 {
            let mut trellis = vec![0u8; k / 16 * n / 16 * 16 * bits * 2];
            for byte in &mut trellis {
                *byte = lcg(&mut state) as u8;
            }
            let mut scalar = vec![0.0f32; k * n];
            let mut neon = vec![0.0f32; k * n];
            reconstruct_inner_impl(
                trellis.as_slice(),
                k,
                n,
                bits,
                Codebook::Mul1,
                &mut scalar,
                false,
            )
            .unwrap();
            reconstruct_inner(trellis.as_slice(), k, n, bits, Codebook::Mul1, &mut neon).unwrap();
            assert_bits_eq(&scalar, &neon, &format!("reconstruct bits={bits}"));
        }
    }

    /// Full-chain parity of the scalar oracle against the dispatched (NEON)
    /// path, bit for bit.
    #[allow(clippy::too_many_arguments)]
    fn assert_parity_core(
        label: &str,
        trellis: &[u8],
        suh: &[u16],
        svh: &[u16],
        k: usize,
        n: usize,
        bits: usize,
        codebook: Codebook,
    ) {
        let len = k * n;
        let mut scalar = vec![0.0f32; len];
        let mut neon = vec![0.0f32; len];
        dequantize_linear_scalar(trellis, suh, svh, k, n, bits, codebook, &mut scalar).unwrap();
        dequantize_linear(trellis, suh, svh, k, n, bits, codebook, &mut neon).unwrap();
        let mut mismatches = 0usize;
        let mut max_diff = 0.0f32;
        let mut first: Option<(usize, f32, f32)> = None;
        for (i, (a, b)) in scalar.iter().zip(&neon).enumerate() {
            if a.to_bits() != b.to_bits() {
                mismatches += 1;
                max_diff = max_diff.max((a - b).abs());
                first.get_or_insert((i, *a, *b));
            }
        }
        assert!(
            mismatches == 0,
            "{label}: {mismatches}/{len} mismatches, first at flat index {}: scalar {} neon {}, max |diff| {max_diff:e}",
            first.unwrap().0,
            first.unwrap().1,
            first.unwrap().2
        );
        eprintln!("{label}: bits={bits} k={k} n={n} elements={len} bit-exact");
    }

    /// Runs `f` on a real checkpoint tensor, or returns quietly when the
    /// checkpoint or the fp16 instructions are unavailable.
    fn with_checkpoint_tensor(prefix: &str, f: impl FnOnce(&Exl3Tensor<'_>)) {
        let Ok(directory) = std::env::var("EXL3_CHECKPOINT") else {
            eprintln!("skipping {prefix}: EXL3_CHECKPOINT is not set");
            return;
        };
        if !use_neon() {
            eprintln!("skipping {prefix}: fp16 conversion instructions are not available");
            return;
        }
        let checkpoint =
            crate::safetensors::ShardedSafeTensors::open(std::path::Path::new(&directory)).unwrap();
        let shard = checkpoint
            .shards()
            .iter()
            .find(|shard| shard.tensor(&format!("{prefix}.trellis")).is_some())
            .unwrap_or_else(|| panic!("no shard holds {prefix}.trellis"));
        let tensor = Exl3Tensor::from_shard(shard, prefix).unwrap();
        f(&tensor);
    }

    fn full_parity(prefix: &str) {
        with_checkpoint_tensor(prefix, |tensor| {
            assert_parity_core(
                prefix,
                tensor.trellis,
                &tensor.suh,
                &tensor.svh,
                tensor.k,
                tensor.n,
                tensor.bits,
                tensor.codebook,
            );
        });
    }

    /// Parity on the top-left `tile_rows x tile_cols` sub-block of a real
    /// tensor. Tiles are independent (each is its own tail-biting stream), and
    /// 16 divides both Hadamard block sizes, so whole 128-blocks of the real
    /// tensor can be tested without dequantizing all of it.
    fn sub_block_parity(prefix: &str, tile_rows: usize, tile_cols: usize) {
        with_checkpoint_tensor(prefix, |tensor| {
            let tile_bytes = 16 * tensor.bits * 2;
            let tiles_n = tensor.n / 16;
            let mut trellis = Vec::with_capacity(tile_rows * tile_cols * tile_bytes);
            for i in 0..tile_rows {
                for j in 0..tile_cols {
                    let start = (i * tiles_n + j) * tile_bytes;
                    trellis.extend_from_slice(&tensor.trellis[start..start + tile_bytes]);
                }
            }
            let k = tile_rows * 16;
            let n = tile_cols * 16;
            assert_parity_core(
                &format!("{prefix} [0..{k}, 0..{n}]"),
                &trellis,
                &tensor.suh[..k],
                &tensor.svh[..n],
                k,
                n,
                tensor.bits,
                tensor.codebook,
            );
        });
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_checkpoint_parity_bits4() {
        full_parity("model.language_model.layers.39.self_attn.k_proj");
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_checkpoint_parity_bits3() {
        full_parity("model.language_model.layers.9.mlp.gate_proj");
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_checkpoint_parity_bits5() {
        full_parity("model.language_model.layers.63.self_attn.o_proj");
    }

    /// lm_head is 5120x248320 at 6 bits: a 128x128 sub-block of real data
    /// covers every stage without a 5 GiB allocation and a ~100 s scalar pass.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_checkpoint_parity_bits6() {
        sub_block_parity("lm_head", 8, 8);
    }

    /// The whole 6-bit lm_head, for the record. Slow (about 100 s in the dev
    /// profile), so it is opt-in: `--ignored`.
    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "decodes 1.27 Gi elements twice"]
    fn neon_checkpoint_parity_bits6_full() {
        full_parity("lm_head");
    }

    // -----------------------------------------------------------------------
    // Benchmark
    // -----------------------------------------------------------------------

    fn time_best(reps: usize, mut f: impl FnMut()) -> std::time::Duration {
        let mut best = std::time::Duration::MAX;
        for _ in 0..reps {
            let start = std::time::Instant::now();
            f();
            best = best.min(start.elapsed());
        }
        best
    }

    fn per_element_ns(duration: std::time::Duration, elements: usize) -> f64 {
        duration.as_nanos() as f64 / elements as f64
    }

    /// Scalar vs NEON dequantize on real tensors, warm-up then best of three,
    /// with a per-stage breakdown. Run with:
    /// `EXL3_CHECKPOINT=... cargo test -p model-loader --release --lib \
    ///  bench_exl3_neon -- --ignored --nocapture`
    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "benchmark; needs EXL3_CHECKPOINT"]
    fn bench_exl3_neon() {
        const REPS: usize = 3;
        for prefix in [
            "model.language_model.layers.39.self_attn.k_proj",
            "model.language_model.layers.63.self_attn.o_proj",
            "model.language_model.layers.9.mlp.gate_proj",
        ] {
            with_checkpoint_tensor(prefix, |tensor| {
                let (k, n, bits, codebook) = (tensor.k, tensor.n, tensor.bits, tensor.codebook);
                let elements = k * n;
                let scale = 1.0f32 / (HAD_DIM as f32).sqrt();
                let mut out = vec![0.0f32; elements];

                // Warm-up.
                dequantize_linear(
                    tensor.trellis,
                    &tensor.suh,
                    &tensor.svh,
                    k,
                    n,
                    bits,
                    codebook,
                    &mut out,
                )
                .unwrap();

                let total_scalar = time_best(REPS, || {
                    dequantize_linear_scalar(
                        tensor.trellis,
                        &tensor.suh,
                        &tensor.svh,
                        k,
                        n,
                        bits,
                        codebook,
                        &mut out,
                    )
                    .unwrap();
                });
                let total_neon = time_best(REPS, || {
                    dequantize_linear(
                        tensor.trellis,
                        &tensor.suh,
                        &tensor.svh,
                        k,
                        n,
                        bits,
                        codebook,
                        &mut out,
                    )
                    .unwrap();
                });

                let reconstruct_scalar = time_best(REPS, || {
                    reconstruct_inner_impl(tensor.trellis, k, n, bits, codebook, &mut out, false)
                        .unwrap();
                });
                let reconstruct_neon = time_best(REPS, || {
                    reconstruct_inner(tensor.trellis, k, n, bits, codebook, &mut out).unwrap();
                });
                let row_scalar = time_best(REPS, || hadamard_rows_scalar(&mut out, k, n, scale));
                let row_neon = time_best(REPS, || hadamard_rows_neon(&mut out, k, n, scale));
                let suh_scalar = time_best(REPS, || suh_scale_scalar(&mut out, n, &tensor.suh));
                let suh_neon = time_best(REPS, || suh_scale_neon(&mut out, n, &tensor.suh));
                let col_scalar = time_best(REPS, || hadamard_cols_scalar(&mut out, k, n, scale));
                let col_neon = time_best(REPS, || hadamard_cols_neon(&mut out, k, n, scale));
                let svh_scalar = time_best(REPS, || svh_scale_scalar(&mut out, k, n, &tensor.svh));
                let svh_neon = time_best(REPS, || svh_scale_neon(&mut out, k, n, &tensor.svh));

                eprintln!("\n=== {prefix}: bits={bits} k={k} n={n} elements={elements} ===");
                let line = |stage: &str, scalar: std::time::Duration, neon: std::time::Duration| {
                    eprintln!(
                        "{stage:<14} scalar {:>10.3} ms ({:>5.2} ns/elem)   neon {:>10.3} ms ({:>5.2} ns/elem)   {:>5.2}x",
                        scalar.as_secs_f64() * 1e3,
                        per_element_ns(scalar, elements),
                        neon.as_secs_f64() * 1e3,
                        per_element_ns(neon, elements),
                        scalar.as_secs_f64() / neon.as_secs_f64(),
                    );
                };
                line("total", total_scalar, total_neon);
                line("reconstruct", reconstruct_scalar, reconstruct_neon);
                line("hadamard rows", row_scalar, row_neon);
                line("suh scale", suh_scalar, suh_neon);
                line("hadamard cols", col_scalar, col_neon);
                line("svh scale", svh_scalar, svh_neon);
            });
        }
    }
}

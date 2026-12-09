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

fn round_half(value: f32) -> f32 {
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

/// Reconstruct the raw trellis into row-major `[k, n]` f32 before Hadamards.
pub fn reconstruct_inner(
    trellis: &[u8],
    k: usize,
    n: usize,
    bits: usize,
    codebook: Codebook,
    out: &mut [f32],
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
    let mut tile_out = [0.0f32; 256];
    for i in 0..tiles_k {
        for j in 0..tiles_n {
            let start = (i * tiles_n + j) * tile_bytes;
            decode_tile(
                &trellis[start..start + tile_bytes],
                bits,
                codebook,
                &mut tile_out,
            );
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
    reconstruct_inner(trellis, k, n, bits, codebook, out)?;
    let scale = 1.0f32 / (HAD_DIM as f32).sqrt();

    for b in (0..k).step_by(HAD_DIM) {
        fwht128(out, b * n, n, n);
        for i in 0..HAD_DIM {
            let row = (b + i) * n;
            for value in &mut out[row..row + n] {
                *value = round_half(*value * scale);
            }
        }
    }

    for (i, scale) in suh.iter().enumerate() {
        let s = f16::from_bits(*scale).to_f32();
        let row = i * n;
        for value in &mut out[row..row + n] {
            *value = round_half(*value * s);
        }
    }

    for i in 0..k {
        let row = i * n;
        for b in (0..n).step_by(HAD_DIM) {
            fwht128(out, row + b, 1, 1);
            for j in 0..HAD_DIM {
                out[row + b + j] = round_half(out[row + b + j] * scale);
            }
        }
    }

    for i in 0..k {
        let row = i * n;
        for (j, scale) in svh.iter().enumerate() {
            out[row + j] = round_half(out[row + j] * f16::from_bits(*scale).to_f32());
        }
    }
    Ok(())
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
}

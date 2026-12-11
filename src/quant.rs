//! CubeCL GPU repacking for GGML quant types: repacks raw GGML blocks into the
//! 4-byte-aligned layouts the GPU kernels read.
//!
//! GPU layouts (all indexed by the global 32-element block index `b`):
//! - `F32`:   w0 = raw f32 bits.
//! - `Q8_0`:  w0 = int8 quants, 8 words per block; w1 = f16 scales, 2 per word.
//! - `MXFP4`: w0 = packed nibbles, 4 words per block; w1 = E8M0 exponents, 4 per word.
//! - `Q5_K`:  w0 = raw 176-byte superblocks (44 words), w1 unused.
//! - `Q6_K`:  w0 = raw 210-byte superblocks padded to 212 bytes (53 words), w1 unused.
//! - `BF16`:  w0 = raw bf16 pairs (2 per word), w1 unused.
//! - `Q4_K`:  w0 = raw 144-byte superblocks (36 words), w1 unused.
//! - `Q3_K`:  w0 = raw 110-byte superblocks padded to 112 bytes (28 words), w1 unused.
//! - `IQ3_S`: w0 = raw 110-byte superblocks padded to 112 bytes (28 words), w1 = codebook.
//! - `IQ2_S`: w0 = raw 82-byte superblocks padded to 84 bytes (21 words), w1 = codebook.
//! - `NVFP4`, `IQ2_XXS`, `IQ2_XS`, `IQ4_NL`: host-dequantized into F32 words like `Q5_1`.

use half::f16;
use lm_loader::iq_grids::{IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID};
pub use lm_loader::{GgmlType, dequant, ksign, q3k_scale};
use rayon::prelude::*;

// These two GGML helpers moved into model-loader but are private there. The
// NEON IQ4_NL/NVFP4 kernels need them locally; keep the values in sync.
pub(crate) const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub(crate) fn ue4m3_half(e: u8) -> f32 {
    if e == 0 || e == 0x7F {
        return 0.0;
    }
    let (exp, man) = ((e >> 3) as i32 & 0xF, (e & 7) as f32);
    let raw = if exp == 0 {
        man * (-9f32).exp2()
    } else {
        (1.0 + man / 8.0) * ((exp - 7) as f32).exp2()
    };
    raw * 0.5
}

/// The comptime format id the CubeCL kernels dispatch on.
pub fn gpu_fmt(ty: GgmlType) -> u32 {
    match ty {
        GgmlType::F32 | GgmlType::F16 => fmt::F32,
        // Host-dequantized into F32 words by `repack`; no dedicated GPU kernel.
        GgmlType::Q4_0
        | GgmlType::Q5_1
        | GgmlType::Nvfp4
        | GgmlType::Iq2Xxs
        | GgmlType::Iq2Xs
        | GgmlType::Iq4Nl
        | GgmlType::Iq4Xs => fmt::F32,
        | GgmlType::Iq1S
        | GgmlType::Iq1M => fmt::F32,
        GgmlType::Q8_0 => fmt::Q8_0,
        GgmlType::Mxfp4 => fmt::MXFP4,
        GgmlType::Q5K => fmt::Q5K,
        GgmlType::Q6K => fmt::Q6K,
        GgmlType::Bf16 => fmt::BF16,
        GgmlType::Q4K => fmt::Q4K,
        GgmlType::Q3K => fmt::Q3K,
        GgmlType::Iq3S => fmt::IQ3S,
        GgmlType::Iq3Xxs => fmt::IQ3XXS,
        GgmlType::Iq2S => fmt::IQ2S,
    }
}

/// Whether the GPU layout keeps a per-tensor codebook in w1 (not poolable per expert).
#[allow(dead_code)]
pub fn has_codebook(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Iq3S | GgmlType::Iq3Xxs | GgmlType::Iq2S)
}

/// The per-tensor codebook (GPU w1 contents) of a codebook format.
pub fn codebook(ty: GgmlType) -> Option<Vec<u32>> {
    match ty {
        GgmlType::Iq3S => Some(IQ3S_GRID.to_vec()),
        GgmlType::Iq3Xxs => Some(IQ3XXS_GRID.to_vec()),
        GgmlType::Iq2S => Some(
            IQ2S_GRID
                .iter()
                .flat_map(|g| [*g as u32, (*g >> 32) as u32])
                .collect(),
        ),
        _ => None,
    }
}

/// Kernel format ids.
pub mod fmt {
    pub const F32: u32 = 0;
    pub const Q8_0: u32 = 1;
    pub const MXFP4: u32 = 2;
    pub const Q5K: u32 = 3;
    pub const Q6K: u32 = 4;
    pub const BF16: u32 = 5;
    pub const Q4K: u32 = 6;
    pub const Q3K: u32 = 7;
    pub const IQ3S: u32 = 8;
    pub const IQ2S: u32 = 9;
    pub const IQ3XXS: u32 = 10;
    /// u32 words of w0 per 32-element block (K-quants: per 256-element superblock).
    pub fn w0_words(f: u32, numel: usize) -> usize {
        match f {
            F32 => numel,
            Q8_0 => numel / 32 * 8,
            MXFP4 => numel / 32 * 4,
            Q5K => numel / 256 * 44,
            Q6K => numel / 256 * 53,
            BF16 => numel / 2,
            Q4K => numel / 256 * 36,
            Q3K | IQ3S => numel / 256 * 28,
            IQ2S => numel / 256 * 21,
            IQ3XXS => numel / 256 * 25,
            _ => unreachable!(),
        }
    }

    pub fn w1_words(f: u32, numel: usize) -> usize {
        match f {
            Q8_0 => (numel / 32).div_ceil(2),
            MXFP4 => (numel / 32).div_ceil(4),
            IQ3S => 512,
            IQ2S => 2048,
            IQ3XXS => 256,
            _ => 1,
        }
    }
}

/// A tensor repacked into the GPU layout described in the module docs.
pub struct Packed {
    pub fmt: u32,
    pub w0: Vec<u32>,
    pub w1: Vec<u32>,
}

const PAR_CHUNK_BLOCKS: usize = 1 << 14;

/// Repack raw ggml bytes (a whole number of blocks) into the GPU layout.
pub fn repack(ty: GgmlType, src: &[u8]) -> Packed {
    let (be, bb) = ty.block();
    let nblocks = src.len() / bb;
    let numel = nblocks * be;
    let f = gpu_fmt(ty);
    let mut w0 = vec![0u32; fmt::w0_words(f, numel)];
    let mut w1 = vec![0u32; fmt::w1_words(f, numel)];
    match ty {
        GgmlType::F32 | GgmlType::Q5K => copy_words(&mut w0, src),
        GgmlType::Q4_0
        | GgmlType::Q5_1
        | GgmlType::Nvfp4
        | GgmlType::Iq2Xxs
        | GgmlType::Iq2Xs
        | GgmlType::Iq4Nl
        | GgmlType::Iq4Xs
        | GgmlType::Iq1S
        | GgmlType::Iq1M => {
            // Rare in practice (14 tensors in Inkling-2 APEX Balanced): dequantize on the
            // host and reuse the F32 GPU path instead of adding a dedicated kernel.
            let mut f = vec![0f32; numel];
            dequant(ty, src, &mut f).expect("repack: invalid quantized buffer");
            for (o, v) in w0.iter_mut().zip(f) {
                *o = v.to_bits();
            }
        }
        GgmlType::F16 => {
            for (o, c) in w0.iter_mut().zip(src.chunks_exact(2)) {
                *o = f16::from_le_bytes([c[0], c[1]]).to_f32().to_bits();
            }
        }
        GgmlType::Q8_0 => {
            let w0b: &mut [u8] = bytemuck::cast_slice_mut(&mut w0);
            let w1h: &mut [u16] = bytemuck::cast_slice_mut(&mut w1);
            if nblocks >= PAR_CHUNK_BLOCKS * 2 {
                w0b.par_chunks_mut(32 * PAR_CHUNK_BLOCKS)
                    .zip(w1h.par_chunks_mut(PAR_CHUNK_BLOCKS))
                    .zip(src.par_chunks(34 * PAR_CHUNK_BLOCKS))
                    .for_each(|((dst0, dst1), s)| {
                        for ((d0, d1), b) in dst0
                            .chunks_exact_mut(32)
                            .zip(dst1.iter_mut())
                            .zip(s.chunks_exact(34))
                        {
                            *d1 = u16::from_le_bytes([b[0], b[1]]);
                            d0.copy_from_slice(&b[2..34]);
                        }
                    });
            } else {
                for ((d0, d1), b) in w0b
                    .chunks_exact_mut(32)
                    .zip(w1h.iter_mut())
                    .zip(src.chunks_exact(34))
                {
                    *d1 = u16::from_le_bytes([b[0], b[1]]);
                    d0.copy_from_slice(&b[2..34]);
                }
            }
        }
        GgmlType::Mxfp4 => {
            let w0b: &mut [u8] = bytemuck::cast_slice_mut(&mut w0);
            let w1b: &mut [u8] = bytemuck::cast_slice_mut(&mut w1);
            if nblocks >= PAR_CHUNK_BLOCKS * 2 {
                w0b.par_chunks_mut(16 * PAR_CHUNK_BLOCKS)
                    .zip(w1b.par_chunks_mut(PAR_CHUNK_BLOCKS))
                    .zip(src.par_chunks(17 * PAR_CHUNK_BLOCKS))
                    .for_each(|((dst0, dst1), s)| {
                        for ((d0, d1), b) in dst0
                            .chunks_exact_mut(16)
                            .zip(dst1.iter_mut())
                            .zip(s.chunks_exact(17))
                        {
                            *d1 = b[0];
                            d0.copy_from_slice(&b[1..17]);
                        }
                    });
            } else {
                for ((d0, d1), b) in w0b
                    .chunks_exact_mut(16)
                    .zip(w1b.iter_mut())
                    .zip(src.chunks_exact(17))
                {
                    *d1 = b[0];
                    d0.copy_from_slice(&b[1..17]);
                }
            }
        }
        GgmlType::Q6K => {
            let w0b: &mut [u8] = bytemuck::cast_slice_mut(&mut w0);
            for (d, b) in w0b.chunks_exact_mut(212).zip(src.chunks_exact(210)) {
                d[..210].copy_from_slice(b);
            }
        }
        GgmlType::Bf16 | GgmlType::Q4K => copy_words(&mut w0, src),
        GgmlType::Q3K | GgmlType::Iq3S => {
            let w0b: &mut [u8] = bytemuck::cast_slice_mut(&mut w0);
            for (d, b) in w0b.chunks_exact_mut(112).zip(src.chunks_exact(110)) {
                d[..110].copy_from_slice(b);
            }
            if ty == GgmlType::Iq3S {
                w1.copy_from_slice(&IQ3S_GRID);
            }
        }
        GgmlType::Iq2S => {
            let w0b: &mut [u8] = bytemuck::cast_slice_mut(&mut w0);
            for (d, b) in w0b.chunks_exact_mut(84).zip(src.chunks_exact(82)) {
                d[..82].copy_from_slice(b);
            }
            for (i, g) in IQ2S_GRID.iter().enumerate() {
                w1[2 * i] = *g as u32;
                w1[2 * i + 1] = (*g >> 32) as u32;
            }
        }
        GgmlType::Iq3Xxs => {
            let w0b: &mut [u8] = bytemuck::cast_slice_mut(&mut w0);
            for (d, b) in w0b.chunks_exact_mut(100).zip(src.chunks_exact(98)) {
                d[..98].copy_from_slice(b);
            }
            w1.copy_from_slice(&IQ3XXS_GRID);
        }
    }
    Packed { fmt: f, w0, w1 }
}

fn copy_words(dst: &mut [u32], src: &[u8]) {
    #[cfg(target_endian = "little")]
    {
        let dst_b: &mut [u8] = bytemuck::cast_slice_mut(dst);
        dst_b.copy_from_slice(&src[..dst_b.len()]);
    }
    #[cfg(not(target_endian = "little"))]
    {
        dst.par_chunks_mut(1 << 16)
            .zip(src.par_chunks(4 << 16))
            .for_each(|(d, s)| {
                for (o, c) in d.iter_mut().zip(s.chunks_exact(4)) {
                    *o = u32::from_le_bytes(c.try_into().unwrap());
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repack_q8_0() {
        let mut block = [0u8; 34];
        let scale = f16::from_f32(0.5).to_bits();
        block[0..2].copy_from_slice(&scale.to_le_bytes());
        for i in 0..32u8 {
            block[2 + i as usize] = i;
        }
        let p = repack(GgmlType::Q8_0, &block);
        assert_eq!(p.fmt, fmt::Q8_0);
        assert_eq!(p.w0.len(), 8);
        assert_eq!(p.w1.len(), 1);
        assert_eq!(p.w1[0] as u16, scale);
        assert_eq!(bytemuck::cast_slice::<u32, u8>(&p.w0), &block[2..34]);
    }

    #[test]
    fn repack_q5_1_falls_back_to_f32() {
        let mut block = [0u8; 24];
        block[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        block[8] = 0x10;
        let p = repack(GgmlType::Q5_1, &block);
        assert_eq!(p.fmt, fmt::F32);
        assert_eq!(p.w0.len(), 32);
        // ggml: y[j] = d * x + m, value j+16 from the high nibble of qs[j].
        assert_eq!(f32::from_bits(p.w0[0]), 1.0);
        assert_eq!(f32::from_bits(p.w0[1]), 1.0);
        assert_eq!(f32::from_bits(p.w0[16]), 1.5);
    }

    #[test]
    fn repack_iq3s_populates_codebook() {
        let block = [0u8; 110];
        let p = repack(GgmlType::Iq3S, &block);
        assert_eq!(p.fmt, fmt::IQ3S);
        assert_eq!(p.w0.len(), 28);
        assert_eq!(p.w1, IQ3S_GRID);
    }
}

//! GGML tensor types, validated block layouts, and host-side f32 dequantization.

use std::fmt;

use half::f16;

use crate::error::LayoutError;
use crate::iq_grids::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};

/// Storage block geometry for a [`GgmlType`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockLayout {
    /// Number of scalar elements represented by one block.
    pub block_size: usize,
    /// Encoded byte size of one block.
    pub type_size: usize,
}

/// Supported GGML quantization and scalar element formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    Q5_1,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq3S,
    Iq3Xxs,
    Iq2S,
    Bf16,
    Mxfp4,
    Nvfp4,
    Iq2Xxs,
    Iq2Xs,
    Iq4Nl,
    Iq1S,
    Iq1M,
    Iq4Xs,
}

impl GgmlType {
    /// Every [`GgmlType`] variant supported by this crate.
    pub const ALL: &'static [Self] = &[
        Self::F32,
        Self::F16,
        Self::Q4_0,
        Self::Q5_1,
        Self::Q8_0,
        Self::Q3K,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Iq2Xxs,
        Self::Iq2Xs,
        Self::Iq3Xxs,
        Self::Iq4Nl,
        Self::Iq4Xs,
        Self::Iq3S,
        Self::Iq2S,
        Self::Bf16,
        Self::Mxfp4,
        Self::Nvfp4,
        Self::Iq1S,
        Self::Iq1M,
        Self::Iq4Xs,
    ];

    /// Decode a raw `ggml_type` u32 discriminant.
    pub fn from_u32(v: u32) -> Result<Self, LayoutError> {
        Ok(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            29 => Self::Iq1M,
            23 => Self::Iq4Xs,
            30 => Self::Bf16,
            39 => Self::Mxfp4,
            40 => Self::Nvfp4,
            _ => return Err(LayoutError::UnsupportedGgmlType { raw: v }),
        })
    }

    /// Encode this type as its raw `ggml_type` u32 discriminant.
    pub const fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq1M => 29,
            Self::Iq4Xs => 23,
            Self::Bf16 => 30,
            Self::Mxfp4 => 39,
            Self::Nvfp4 => 40,
        }
    }

    /// Canonical GGML type name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q8_0 => "Q8_0",
            Self::Q5_1 => "Q5_1",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Iq3S => "IQ3_S",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq2S => "IQ2_S",
            Self::Bf16 => "BF16",
            Self::Mxfp4 => "MXFP4",
            Self::Nvfp4 => "NVFP4",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq1S => "IQ1_S",
            Self::Iq1M => "IQ1_M",
            Self::Iq4Xs => "IQ4_XS",
        }
    }

    /// Block geometry `(block_size, type_size)`.
    pub const fn layout(self) -> BlockLayout {
        let (block_size, type_size) = match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q8_0 => (32, 34),
            Self::Q5_1 => (32, 24),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Iq3S => (256, 110),
            Self::Iq3Xxs => (256, 98),
            Self::Iq2S => (256, 82),
            Self::Mxfp4 => (32, 17),
            Self::Nvfp4 => (64, 36),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq4Nl => (32, 18),
            Self::Iq1S => (256, 50),
            Self::Iq1M => (256, 56),
            Self::Iq4Xs => (256, 136),
        };
        BlockLayout {
            block_size,
            type_size,
        }
    }

    /// Number of scalar elements per block.
    pub const fn block_size(self) -> usize {
        self.layout().block_size
    }

    /// Encoded bytes per block.
    pub const fn type_size(self) -> usize {
        self.layout().type_size
    }

    /// `(elements per block, bytes per block)` tuple.
    pub const fn block(self) -> (usize, usize) {
        let l = self.layout();
        (l.block_size, l.type_size)
    }

    /// Byte size of a row containing `elements` scalars, validating block alignment and overflow.
    pub fn row_bytes(self, elements: usize) -> Result<usize, LayoutError> {
        let layout = self.layout();
        if !elements.is_multiple_of(layout.block_size) {
            return Err(LayoutError::BlockAlignment {
                ty: self,
                elements: elements as u64,
                block_size: layout.block_size,
            });
        }
        (elements / layout.block_size)
            .checked_mul(layout.type_size)
            .ok_or(LayoutError::Overflow {
                ty: self,
                context: "row byte size",
            })
    }

    /// Total encoded byte size for a tensor of shape `dims` (`dims[0]` is contiguous).
    pub fn tensor_bytes(self, dims: &[u64]) -> Result<usize, LayoutError> {
        let (&row_elements, rest) = dims.split_first().ok_or(LayoutError::EmptyShape)?;
        let row_elems_usize = usize::try_from(row_elements).map_err(|_| LayoutError::Overflow {
            ty: self,
            context: "tensor row element count",
        })?;
        let mut total = self.row_bytes(row_elems_usize)?;
        for &d in rest {
            let d_usize = usize::try_from(d).map_err(|_| LayoutError::Overflow {
                ty: self,
                context: "tensor dimension",
            })?;
            total = total.checked_mul(d_usize).ok_or(LayoutError::Overflow {
                ty: self,
                context: "tensor byte size",
            })?;
        }
        Ok(total)
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Doubled E2M1 values (so an E8M0-half scale is exact): code 8 is `-0`, as in
/// OCP MX, and codes 9..15 are the negatives of 1..7.
const MXFP4_VALUES: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, -0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];

fn e8m0_half(e: u8) -> f32 {
    // 2^(e - 128), matching ggml's GGML_E8M0_TO_FP32_HALF. 0xFF is NaN in OCP
    // MX (as in the NemoChonk MXFP4 path), not 2^127.
    if e == 0xFF {
        f32::NAN
    } else if e < 2 {
        (e as f32 - 128.0).exp2()
    } else {
        f32::from_bits(((e as u32) - 1) << 23)
    }
}

/// UE4M3 scale (4 exponent bits, bias 7, 3 mantissa bits), halved to match the doubled
/// E2M1 table, as in ggml's `ggml_ue4m3_to_fp32`.
fn ue4m3_half(e: u8) -> f32 {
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

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Scalar Q5_K row dequant, the reference for the NEON version.
#[cfg(any(not(target_arch = "aarch64"), test))]
fn dequant_q5k_scalar(src: &[u8], out: &mut [f32]) {
    for (y, b) in out.chunks_exact_mut(256).zip(src.chunks_exact(176)) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let scales = &b[4..16];
        let qh = &b[16..48];
        let qs = &b[48..176];
        for s in 0..8 {
            let (sc, m) = scale_min_k4(s, scales);
            let (d1, m1) = (d * sc as f32, dmin * m as f32);
            let ql = &qs[32 * (s / 2)..];
            for l in 0..32 {
                let lo = (ql[l] >> (4 * (s & 1))) & 0xF;
                let hi = ((qh[l] >> s) & 1) << 4;
                y[s * 32 + l] = d1 * (lo | hi) as f32 - m1;
            }
        }
    }
}

/// NEON Q5_K row dequant: the same `d1 * q - m1` per element, with `q` built
/// from the same nibbles and high bit. Integer extraction is vectorized; the
/// multiply and subtract are separate (no FMA), so every value is bit-identical
/// to [`dequant_q5k_scalar`].
#[cfg(target_arch = "aarch64")]
fn dequant_q5k_neon(src: &[u8], out: &mut [f32]) {
    use std::arch::aarch64::*;
    for (y, b) in out.chunks_exact_mut(256).zip(src.chunks_exact(176)) {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let scales = &b[4..16];
        let qh = &b[16..48];
        let qs = &b[48..176];
        for s in 0..8 {
            let (sc, m) = scale_min_k4(s, scales);
            let (d1, m1) = (d * sc as f32, dmin * m as f32);
            let ql = &qs[32 * (s / 2)..][..32];
            // SAFETY: NEON is baseline on aarch64; every load/store touches
            // 16 in-bounds lanes of `ql`/`qh` (32 bytes each) or `y`.
            unsafe {
                let d1v = vdupq_n_f32(d1);
                let m1v = vdupq_n_f32(m1);
                let qhv = vdupq_n_s8(-(s as i8));
                for h in 0..2 {
                    let qlv = vld1q_u8(ql[16 * h..].as_ptr());
                    let qhi = vld1q_u8(qh[16 * h..].as_ptr());
                    let nib = if s & 1 == 0 {
                        qlv
                    } else {
                        vshrq_n_u8::<4>(qlv)
                    };
                    let lo = vandq_u8(nib, vdupq_n_u8(0xF));
                    let hi = vshlq_n_u8(vandq_u8(vshlq_u8(qhi, qhv), vdupq_n_u8(1)), 4);
                    let q = vorrq_u8(lo, hi);
                    let lo16 = vmovl_u8(vget_low_u8(q));
                    let hi16 = vmovl_u8(vget_high_u8(q));
                    let base = s * 32 + 16 * h;
                    for (i, half) in [lo16, hi16].into_iter().enumerate() {
                        let f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(half)));
                        let f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(half)));
                        vst1q_f32(
                            y[base + 8 * i..].as_mut_ptr(),
                            vsubq_f32(vmulq_f32(d1v, f0), m1v),
                        );
                        vst1q_f32(
                            y[base + 8 * i + 4..].as_mut_ptr(),
                            vsubq_f32(vmulq_f32(d1v, f1), m1v),
                        );
                    }
                }
            }
        }
    }
}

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

/// ksigns_iq2xs: 7 sign bits plus an odd-parity bit in bit 7.
pub fn ksign(i: usize) -> u8 {
    (i | (((i.count_ones() as usize) & 1) << 7)) as u8
}

/// Q3_K 6-bit scale `i` (0..16) with the -32 bias applied.
pub fn q3k_scale(sc: &[u8], i: usize) -> i32 {
    let (g, k) = (i / 4, i % 4);
    let low = (sc[(g % 2) * 4 + k] >> ((g / 2) * 4)) & 0xF;
    let hi = (sc[8 + k] >> (2 * g)) & 3;
    (low | (hi << 4)) as i32 - 32
}

/// Dequantize `out.len()` elements from `src` (which starts on a block boundary) into `out`.
pub fn dequant(ty: GgmlType, src: &[u8], out: &mut [f32]) -> Result<(), LayoutError> {
    let expected_bytes = ty.row_bytes(out.len())?;
    if src.len() != expected_bytes {
        return Err(LayoutError::BufferLengthMismatch {
            ty,
            expected_bytes,
            actual_bytes: src.len(),
        });
    }
    let (be, bb) = ty.block();
    match ty {
        GgmlType::F32 => {
            for (o, c) in out.iter_mut().zip(src.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
        }
        GgmlType::F16 => {
            for (o, c) in out.iter_mut().zip(src.as_chunks::<2>().0) {
                *o = f16::from_le_bytes(*c).to_f32();
            }
        }
        GgmlType::Q8_0 => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                for j in 0..32 {
                    y[j] = d * (b[2 + j] as i8) as f32;
                }
            }
        }
        GgmlType::Q4_0 => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                for j in 0..16 {
                    let q = b[2 + j];
                    y[j] = d * ((q & 0xF) as i32 - 8) as f32;
                    y[j + 16] = d * ((q >> 4) as i32 - 8) as f32;
                }
            }
        }
        GgmlType::Q5_1 => {
            // ggml dequantize_row_q5_1: y[j] and y[j+16] come from the low and high
            // nibbles of qs[j], with the fifth bit j and j+16 of qh, then `d*x + m`.
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let m = f16::from_le_bytes([b[2], b[3]]).to_f32();
                // ggml's block_q5_1 keeps a 32-bit high-bit word: bit j for
                // the first 16 values, bit j+12 for the second 16, and m is
                // -min, so dequantization ADDS it.
                let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                let qs = &b[8..24];
                for j in 0..16 {
                    let lo = ((qs[j] & 0x0F) as u32) | (((qh >> j) & 1) << 4);
                    let hi = ((qs[j] >> 4) as u32) | (((qh >> (j + 12)) & 1) << 4);
                    y[j] = d * lo as f32 + m;
                    y[j + 16] = d * hi as f32 + m;
                }
            }
        }
        GgmlType::Mxfp4 => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                let d = e8m0_half(b[0]);
                for j in 0..16 {
                    y[j] = d * MXFP4_VALUES[(b[1 + j] & 0xF) as usize];
                    y[j + 16] = d * MXFP4_VALUES[(b[1 + j] >> 4) as usize];
                }
            }
        }
        GgmlType::Nvfp4 => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                for s in 0..4 {
                    let d = ue4m3_half(b[s]);
                    let qs = &b[4 + 8 * s..4 + 8 * s + 8];
                    let ys = &mut y[16 * s..16 * s + 16];
                    for j in 0..8 {
                        ys[j] = d * MXFP4_VALUES[(qs[j] & 0xF) as usize];
                        ys[j + 8] = d * MXFP4_VALUES[(qs[j] >> 4) as usize];
                    }
                }
            }
        }
        GgmlType::Iq4Nl => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                for j in 0..16 {
                    y[j] = d * KVALUES_IQ4NL[(b[2 + j] & 0xF) as usize] as f32;
                    y[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::Iq4Xs => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let scales_h = u16::from_le_bytes([b[2], b[3]]);
                let scales_l = &b[4..8];
                let qs = &b[8..136];
                for ib in 0..8 {
                    let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32
                        | (((scales_h >> (2 * ib)) & 3) as i32) << 4;
                    let dl = d * (ls - 32) as f32;
                    for j in 0..16 {
                        y[ib * 32 + j] =
                            dl * KVALUES_IQ4NL[(qs[ib * 16 + j] & 0xF) as usize] as f32;
                        y[ib * 32 + 16 + j] =
                            dl * KVALUES_IQ4NL[(qs[ib * 16 + j] >> 4) as usize] as f32;
                    }
                }
            }
        }
        GgmlType::Iq2Xxs => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                iq2xxs_block(b, y);
            }
        }
        GgmlType::Iq2Xs => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                iq2xs_block(b, y);
            }
        }
        GgmlType::Iq1S => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                iq1s_block(b, y);
            }
        }
        GgmlType::Iq1M => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                iq1m_block(b, y);
            }
        }
        GgmlType::Q5K => {
            #[cfg(target_arch = "aarch64")]
            {
                dequant_q5k_neon(src, out);
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                dequant_q5k_scalar(src, out);
            }
        }
        GgmlType::Q6K => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                let ql = &b[0..128];
                let qh = &b[128..192];
                let sc = &b[192..208];
                let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
                for n in 0..2 {
                    for l in 0..32 {
                        let is = l / 16;
                        let (ql, qh, sc) = (&ql[64 * n..], qh[32 * n + l], &sc[8 * n..]);
                        let q1 = ((ql[l] & 0xF) | ((qh & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh >> 6) & 3) << 4)) as i32 - 32;
                        let y = &mut y[128 * n..];
                        y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        GgmlType::Bf16 => {
            for (o, c) in out.iter_mut().zip(src.as_chunks::<2>().0) {
                *o = f32::from_bits((u16::from_le_bytes(*c) as u32) << 16);
            }
        }
        GgmlType::Q4K => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
                let scales = &b[4..16];
                let qs = &b[16..144];
                for s in 0..8 {
                    let (sc, m) = scale_min_k4(s, scales);
                    let (d1, m1) = (d * sc as f32, dmin * m as f32);
                    let ql = &qs[32 * (s / 2)..];
                    for l in 0..32 {
                        let lo = (ql[l] >> (4 * (s & 1))) & 0xF;
                        y[s * 32 + l] = d1 * lo as f32 - m1;
                    }
                }
            }
        }
        GgmlType::Q3K => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                let hm = &b[0..32];
                let qs = &b[32..96];
                let sc = &b[96..108];
                let d = f16::from_le_bytes([b[108], b[109]]).to_f32();
                for s in 0..8 {
                    let (n, j) = (s / 4, s % 4);
                    for half in 0..2 {
                        let dl = d * q3k_scale(sc, s * 2 + half) as f32;
                        for l in 0..16 {
                            let li = half * 16 + l;
                            let q = (qs[32 * n + li] >> (2 * j)) & 3;
                            let hi = if hm[li] & (1 << (n * 4 + j)) != 0 {
                                0
                            } else {
                                4
                            };
                            y[s * 32 + li] = dl * (q as i32 - hi) as f32;
                        }
                    }
                }
            }
        }
        GgmlType::Iq3S => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                iq3s_block(b, y);
            }
        }
        GgmlType::Iq3Xxs => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                iq3xxs_block(b, y);
            }
        }
        GgmlType::Iq2S => {
            for (y, b) in out.chunks_exact_mut(be).zip(src.chunks_exact(bb)) {
                iq2s_block(b, y);
            }
        }
    }
    Ok(())
}

/// Allocate and dequantize `numel` elements from `src` into a `Vec<f32>`.
pub fn dequant_to_vec(ty: GgmlType, src: &[u8], numel: usize) -> Result<Vec<f32>, LayoutError> {
    let expected_bytes = ty.row_bytes(numel)?;
    if src.len() != expected_bytes {
        return Err(LayoutError::BufferLengthMismatch {
            ty,
            expected_bytes,
            actual_bytes: src.len(),
        });
    }
    let mut out = vec![0.0f32; numel];
    dequant(ty, src, &mut out)?;
    Ok(out)
}

fn iq3xxs_block(b: &[u8], y: &mut [f32]) {
    let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
    let (qs, gas) = (&b[2..66], &b[66..98]);
    for s in 0..8 {
        let aux = u32::from_le_bytes([gas[4 * s], gas[4 * s + 1], gas[4 * s + 2], gas[4 * s + 3]]);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for l in 0..4 {
            let sg = ksign(((aux >> (7 * l)) & 127) as usize);
            let g1 = IQ3XXS_GRID[qs[8 * s + 2 * l] as usize];
            let g2 = IQ3XXS_GRID[qs[8 * s + 2 * l + 1] as usize];
            for j in 0..4 {
                let s1 = if sg & (1 << j) != 0 { -1.0 } else { 1.0 };
                let s2 = if sg & (1 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                y[s * 32 + l * 8 + j] = db * ((g1 >> (8 * j)) & 0xFF) as f32 * s1;
                y[s * 32 + l * 8 + 4 + j] = db * ((g2 >> (8 * j)) & 0xFF) as f32 * s2;
            }
        }
    }
}

fn iq3s_block(b: &[u8], y: &mut [f32]) {
    let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
    let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
    for s in 0..8 {
        let db = d * (1 + 2 * ((scales[s / 2] >> (4 * (s % 2))) & 0xF) as u32) as f32;
        for l in 0..4 {
            let g1 =
                IQ3S_GRID[qs[8 * s + 2 * l] as usize | (((qh[s] as usize) << (8 - 2 * l)) & 256)];
            let g2 = IQ3S_GRID
                [qs[8 * s + 2 * l + 1] as usize | (((qh[s] as usize) << (7 - 2 * l)) & 256)];
            let sg = signs[4 * s + l];
            for j in 0..4 {
                let s1 = if sg & (1 << j) != 0 { -1.0 } else { 1.0 };
                let s2 = if sg & (1 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                y[s * 32 + l * 8 + j] = db * ((g1 >> (8 * j)) & 0xFF) as f32 * s1;
                y[s * 32 + l * 8 + 4 + j] = db * ((g2 >> (8 * j)) & 0xFF) as f32 * s2;
            }
        }
    }
}

fn iq2s_block(b: &[u8], y: &mut [f32]) {
    let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
    let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
    for s in 0..8 {
        let db = [
            d * (0.5 + (scales[s] & 0xF) as f32) * 0.25,
            d * (0.5 + (scales[s] >> 4) as f32) * 0.25,
        ];
        for l in 0..4 {
            let g = IQ2S_GRID[qs[4 * s + l] as usize | (((qh[s] as usize) << (8 - 2 * l)) & 0x300)];
            let sg = signs[4 * s + l];
            for j in 0..8 {
                let sgn = if sg & (1 << j) != 0 { -1.0 } else { 1.0 };
                y[s * 32 + l * 8 + j] = db[l / 2] * ((g >> (8 * j)) & 0xFF) as f32 * sgn;
            }
        }
    }
}

fn iq2xxs_block(b: &[u8], y: &mut [f32]) {
    let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
    let qs = &b[2..66];
    for ib in 0..8 {
        let q = &qs[8 * ib..8 * ib + 8];
        let aux1 = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[q[l] as usize].to_le_bytes();
            let sg = ksign(((aux1 >> (7 * l)) & 127) as usize);
            for j in 0..8 {
                let s = if sg & (1 << j) != 0 { -1.0 } else { 1.0 };
                y[ib * 32 + l * 8 + j] = db * grid[j] as f32 * s;
            }
        }
    }
}

fn iq2xs_block(b: &[u8], y: &mut [f32]) {
    let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
    let (qs, scales) = (&b[2..66], &b[66..74]);
    for ib in 0..8 {
        let db = [
            d * (0.5 + (scales[ib] & 0xF) as f32) * 0.25,
            d * (0.5 + (scales[ib] >> 4) as f32) * 0.25,
        ];
        for l in 0..4 {
            let k = 4 * ib + l;
            let q = u16::from_le_bytes([qs[2 * k], qs[2 * k + 1]]);
            let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
            let sg = ksign((q >> 9) as usize);
            for j in 0..8 {
                let s = if sg & (1 << j) != 0 { -1.0 } else { 1.0 };
                y[ib * 32 + l * 8 + j] = db[l / 2] * grid[j] as f32 * s;
            }
        }
    }
}

/// IQ1_S: 50-byte block (f16 d, 32 grid-index bytes, 8 u16 high bits/scale/delta).
fn iq1s_block(b: &[u8], y: &mut [f32]) {
    let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
    let (qs, qh) = (&b[2..34], &b[34..50]);
    for ib in 0..8 {
        let h = u16::from_le_bytes([qh[2 * ib], qh[2 * ib + 1]]);
        let dl = d * (2 * ((h >> 12) & 7) as u32 + 1) as f32;
        let delta = if h & 0x8000 != 0 { -0.125 } else { 0.125 };
        for l in 0..4 {
            let idx = qs[4 * ib + l] as usize | (((h >> (3 * l)) & 7) as usize) << 8;
            let grid = IQ1S_GRID[idx].to_le_bytes();
            for j in 0..8 {
                y[ib * 32 + l * 8 + j] = dl * (grid[j] as i8 as f32 + delta);
            }
        }
    }
}

/// IQ1_M: 56-byte block (32 grid-index bytes, 16 high-bit bytes, 8 scale bytes).
fn iq1m_block(b: &[u8], y: &mut [f32]) {
    let (qs, qh, scales) = (&b[0..32], &b[32..48], &b[48..56]);
    let sc = [
        u16::from_le_bytes([scales[0], scales[1]]),
        u16::from_le_bytes([scales[2], scales[3]]),
        u16::from_le_bytes([scales[4], scales[5]]),
        u16::from_le_bytes([scales[6], scales[7]]),
    ];
    let d_bits =
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = f16::from_bits(d_bits).to_f32();
    for ib in 0..8 {
        let dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 0x7) as u32 + 1) as f32;
        let dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) as u32 + 1) as f32;
        let h0 = qh[2 * ib] as u32;
        let h1 = qh[2 * ib + 1] as u32;
        let idx = [
            qs[4 * ib] as usize | ((h0 << 8) & 0x700) as usize,
            qs[4 * ib + 1] as usize | ((h0 << 4) & 0x700) as usize,
            qs[4 * ib + 2] as usize | ((h1 << 8) & 0x700) as usize,
            qs[4 * ib + 3] as usize | ((h1 << 4) & 0x700) as usize,
        ];
        let delta = [
            if h0 & 0x08 != 0 { -0.125 } else { 0.125 },
            if h0 & 0x80 != 0 { -0.125 } else { 0.125 },
            if h1 & 0x08 != 0 { -0.125 } else { 0.125 },
            if h1 & 0x80 != 0 { -0.125 } else { 0.125 },
        ];
        for l in 0..4 {
            let grid = IQ1S_GRID[idx[l]].to_le_bytes();
            let dl = if l < 2 { dl1 } else { dl2 };
            for j in 0..8 {
                y[ib * 32 + l * 8 + j] = dl * (grid[j] as i8 as f32 + delta[l]);
            }
        }
    }
}

/// IQ4_XS: f16 `d`, u16 high scale bits, 4 low-scale bytes, then 128 nibble bytes
/// (256 values over eight 32-value sub-blocks, each with a 6-bit biased scale).
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_id_roundtrip_and_unknown() {
        for &ty in GgmlType::ALL {
            let raw = ty.to_u32();
            assert_eq!(GgmlType::from_u32(raw).unwrap(), ty);
            assert!(!ty.as_str().is_empty());
        }
        assert_eq!(
            GgmlType::from_u32(999).unwrap_err(),
            LayoutError::UnsupportedGgmlType { raw: 999 }
        );
    }

    #[test]
    fn block_layout_validation() {
        assert_eq!(GgmlType::Q8_0.row_bytes(32).unwrap(), 34);
        assert_eq!(GgmlType::Q8_0.tensor_bytes(&[32, 4]).unwrap(), 136);
        assert_eq!(GgmlType::EmptyShape_check(), LayoutError::EmptyShape);

        // Even though 16 * 2 == 32, dims[0] (16) is not divisible by Q8_0's block size 32.
        assert_eq!(
            GgmlType::Q8_0.tensor_bytes(&[16, 2]).unwrap_err(),
            LayoutError::BlockAlignment {
                ty: GgmlType::Q8_0,
                elements: 16,
                block_size: 32,
            }
        );

        assert!(matches!(
            GgmlType::F32.tensor_bytes(&[u64::MAX / 2, 2]).unwrap_err(),
            LayoutError::Overflow {
                ty: GgmlType::F32,
                ..
            }
        ));
    }

    trait EmptyShapeHelper {
        #[allow(non_snake_case)]
        fn EmptyShape_check() -> LayoutError;
    }

    impl EmptyShapeHelper for GgmlType {
        fn EmptyShape_check() -> LayoutError {
            GgmlType::F32.tensor_bytes(&[]).unwrap_err()
        }
    }

    #[test]
    fn dequant_error_checks() {
        let mut out = [0.0f32; 16];
        assert_eq!(
            dequant(GgmlType::Q8_0, &[0u8; 34], &mut out).unwrap_err(),
            LayoutError::BlockAlignment {
                ty: GgmlType::Q8_0,
                elements: 16,
                block_size: 32,
            }
        );
        let mut out32 = [0.0f32; 32];
        assert_eq!(
            dequant(GgmlType::Q8_0, &[0u8; 10], &mut out32).unwrap_err(),
            LayoutError::BufferLengthMismatch {
                ty: GgmlType::Q8_0,
                expected_bytes: 34,
                actual_bytes: 10,
            }
        );
        assert_eq!(
            dequant_to_vec(GgmlType::F32, &[0u8; 4], 2).unwrap_err(),
            LayoutError::BufferLengthMismatch {
                ty: GgmlType::F32,
                expected_bytes: 8,
                actual_bytes: 4,
            }
        );
    }

    #[test]
    fn f32_f16_bf16_q8_0_mxfp4_nvfp4_iq4nl_dequant() {
        // F32
        let f32_src = [1.5f32.to_le_bytes(), (-2.25f32).to_le_bytes()].concat();
        assert_eq!(
            dequant_to_vec(GgmlType::F32, &f32_src, 2).unwrap(),
            vec![1.5, -2.25]
        );

        // F16
        let f16_src = [
            f16::from_f32(0.5).to_le_bytes(),
            f16::from_f32(-3.0).to_le_bytes(),
        ]
        .concat();
        assert_eq!(
            dequant_to_vec(GgmlType::F16, &f16_src, 2).unwrap(),
            vec![0.5, -3.0]
        );

        // BF16
        let bf16_bits = 1.5f32.to_bits() >> 16;
        let bf16_src = (bf16_bits as u16).to_le_bytes();
        assert_eq!(
            dequant_to_vec(GgmlType::Bf16, &bf16_src, 1).unwrap(),
            vec![1.5]
        );

        // Q8_0
        let mut q8 = [0u8; 34];
        q8[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q8[2] = (-4i8) as u8;
        q8[33] = 6i8 as u8;
        let q8_out = dequant_to_vec(GgmlType::Q8_0, &q8, 32).unwrap();
        assert_eq!(q8_out[0], -2.0);
        assert_eq!(q8_out[31], 3.0);

        // Q4_0: f16 scale, then 16 nibble bytes; byte j covers elements j and j+16
        // (low and high nibble), each an unsigned 4-bit code biased by 8.
        let mut q4 = [0u8; 18];
        q4[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q4[2] = (0x2 << 4) | 0x1; // val[0] = 1 - 8 = -7, val[16] = 2 - 8 = -6
        q4[17] = (0x1 << 4) | 0x2; // val[15] = 2 - 8 = -6, val[31] = 1 - 8 = -7
        let q4_out = dequant_to_vec(GgmlType::Q4_0, &q4, 32).unwrap();
        assert_eq!(q4_out[0], -7.0);
        assert_eq!(q4_out[16], -6.0);
        assert_eq!(q4_out[15], -6.0);
        assert_eq!(q4_out[31], -7.0);

        // MXFP4
        let mut mx = [0u8; 17];
        mx[0] = 128; // e8m0_half(128) == 1.0
        mx[1] = (9 << 4) | 2; // val[0] = MXFP4_VALUES[2] = 2, val[16] = MXFP4_VALUES[9] = -1
        let mx_out = dequant_to_vec(GgmlType::Mxfp4, &mx, 32).unwrap();
        assert_eq!(mx_out[0], 2.0);
        assert_eq!(mx_out[16], -1.0);

        // NVFP4
        let mut nv = [0u8; 36];
        nv[0] = 0x38; // exp=7, man=0 => raw=1.0, ue4m3_half=0.5
        nv[4] = (10 << 4) | 3; // val[0]=0.5*3=1.5, val[8]=0.5*(-2)=-1.0
        let nv_out = dequant_to_vec(GgmlType::Nvfp4, &nv, 64).unwrap();
        assert_eq!(nv_out[0], 1.5);
        assert_eq!(nv_out[8], -1.0);

        // IQ4_NL
        let mut iq4 = [0u8; 18];
        iq4[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        iq4[2] = 8 << 4; // val[0]=-127, val[16]=1
        let iq4_out = dequant_to_vec(GgmlType::Iq4Nl, &iq4, 32).unwrap();
        assert_eq!(iq4_out[0], -127.0);
        assert_eq!(iq4_out[16], 1.0);
    }

    /// Q5_1 block = f16 d, f16 m, 4 high-bit bytes, 16 low-nibble bytes (24 bytes / 32 values).
    /// Values j and j+16 share qs[j]; the fifth bit is qh bit j and j+16; y = d*x + m.
    #[test]
    fn q5_1_dequant() {
        let mut block = [0u8; 24];
        block[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        block[4] = 0b1010_0100; // qh bits 2, 5 and 7 set
        block[8] = 0x10; // value 0 low nibble 0, value 16 high nibble 1
        let mut out = [0f32; 32];
        dequant(GgmlType::Q5_1, &block, &mut out).unwrap();
        assert_eq!(out[0], 1.0); // low nibble 0, high bit 0, m added
        assert_eq!(out[1], 1.0); // low nibble 0 (value 1 uses block[9]), m added
        assert_eq!(out[2], 9.0); // low nibble 0, high bit 2 set -> 16
        assert_eq!(out[3], 1.0);
        assert_eq!(out[5], 9.0);
        assert_eq!(out[7], 9.0);
        assert_eq!(out[16], 1.5); // value 16 low nibble 1, m added
        assert_eq!(GgmlType::from_u32(7).unwrap(), GgmlType::Q5_1);
        assert_eq!(GgmlType::Q5_1.block(), (32, 24));
    }

    #[test]
    fn iq4_xs_dequant() {
        // block_iq4_xs: f16 d, u16 scales_h, 4 bytes scales_l, 128 bytes qs.
        let mut b = [0u8; 136];
        b[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        b[2..4].copy_from_slice(&1u16.to_le_bytes()); // ib 0 high scale bits = 1
        b[4] = 0x2; // ib 0 low scale nibble = 2 => ls = 18, dl = -14
        b[8] = (11 << 4) | 8; // element 0 -> kvalues[8] = 1, element 16 -> kvalues[11] = 38
        let out = dequant_to_vec(GgmlType::Iq4Xs, &b, 256).unwrap();
        assert_eq!(out[0], -14.0);
        assert_eq!(out[16], -14.0 * 38.0);
        assert_eq!(GgmlType::from_u32(23).unwrap(), GgmlType::Iq4Xs);
        assert_eq!(GgmlType::Iq4Xs.block(), (256, 136));
    }

    #[test]
    fn k_and_iq_superblocks_dequant() {
        // Q4_K
        let mut q4k = [0u8; 144];
        q4k[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q4k[2..4].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q4k[4] = 2; // scale[0] = 2
        q4k[8] = 1; // min[0] = 1
        q4k[16] = 0x35; // s=0,l=0 -> lo=5; s=1,l=0 -> lo=3
        let q4k_out = dequant_to_vec(GgmlType::Q4K, &q4k, 256).unwrap();
        assert_eq!(q4k_out[0], 2.0 * 5.0 - 0.5);

        // Q5_K
        let mut q5k = [0u8; 176];
        q5k[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q5k[4] = 1; // scale[0] = 1
        q5k[16] = 1; // hi bit for s=0,l=0
        q5k[48] = 2; // lo nibble for s=0,l=0 => 18
        let q5k_out = dequant_to_vec(GgmlType::Q5K, &q5k, 256).unwrap();
        assert_eq!(q5k_out[0], 18.0);

        // Q6_K
        let mut q6k = [0u8; 210];
        q6k[208..210].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q6k[192] = 2; // sc[0] = 2
        q6k[0] = 3; // ql[0] low = 3
        q6k[128] = 2; // qh[0] bits 0..2 = 2 => q1 = (3 | 32) - 32 = 3
        let q6k_out = dequant_to_vec(GgmlType::Q6K, &q6k, 256).unwrap();
        assert_eq!(q6k_out[0], 0.5 * 2.0 * 3.0);

        // Q3_K
        let mut q3k = [0u8; 110];
        q3k[108..110].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q3k[96] = 1; // low = 1, hi = 0 => scale = 1 - 32 = -31
        q3k[0] = 1; // hm[0] bit 0 set => hi = 0
        q3k[32] = 2; // q = 2
        let q3k_out = dequant_to_vec(GgmlType::Q3K, &q3k, 256).unwrap();
        assert_eq!(q3k_out[0], -31.0 * 2.0);

        // IQ3_S, IQ3_XXS, IQ2_S, IQ2_XXS, IQ2_XS smoke & first-element checks
        let mut iq3s = [0u8; 110];
        iq3s[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        let iq3s_out = dequant_to_vec(GgmlType::Iq3S, &iq3s, 256).unwrap();
        assert_eq!(iq3s_out[0], (IQ3S_GRID[0] & 0xFF) as f32);

        let mut iq3xxs = [0u8; 98];
        iq3xxs[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        let iq3xxs_out = dequant_to_vec(GgmlType::Iq3Xxs, &iq3xxs, 256).unwrap();
        assert_eq!(iq3xxs_out[0], 0.25 * (IQ3XXS_GRID[0] & 0xFF) as f32);

        let mut iq2s = [0u8; 82];
        iq2s[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        let iq2s_out = dequant_to_vec(GgmlType::Iq2S, &iq2s, 256).unwrap();
        assert_eq!(iq2s_out[0], 0.125 * (IQ2S_GRID[0] & 0xFF) as f32);

        let mut iq2xxs = [0u8; 66];
        iq2xxs[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        let iq2xxs_out = dequant_to_vec(GgmlType::Iq2Xxs, &iq2xxs, 256).unwrap();
        assert_eq!(
            iq2xxs_out[0],
            0.125 * (IQ2XXS_GRID[0].to_le_bytes()[0]) as f32
        );

        let mut iq2xs = [0u8; 74];
        iq2xs[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        let iq2xs_out = dequant_to_vec(GgmlType::Iq2Xs, &iq2xs, 256).unwrap();
        assert_eq!(
            iq2xs_out[0],
            0.125 * (IQ2XS_GRID[0].to_le_bytes()[0]) as f32
        );
    }

    /// Golden values from llama.cpp's `dequantize_row_iq1_s` / `_m` (ggml-quants.c) on the
    /// first block of real Kolibri-1.1 tensors.
    #[test]
    fn iq1_dequant_matches_llama_cpp() {
        let iq1s: [u8; 50] = [
            0x97, 0x0f, 0xfc, 0xef, 0xfd, 0x05, 0x3d, 0x04, 0x05, 0x24, 0x06, 0xcf, 0x04, 0x3a,
            0x17, 0x86, 0xfe, 0xcf, 0x8e, 0x00, 0x1a, 0x05, 0x98, 0xf0, 0xd8, 0xfd, 0x10, 0x5b,
            0x44, 0x89, 0xa2, 0x00, 0xd0, 0x1d, 0xda, 0x78, 0x21, 0x6b, 0x1c, 0x33, 0xa1, 0x36,
            0x23, 0xc9, 0x19, 0x37, 0x0c, 0x99, 0xe2, 0xa8,
        ];
        let mut y = [0.0f32; 256];
        iq1s_block(&iq1s, &mut y);
        for (i, expected) in [
            (0usize, 0.000868588686f32),
            (32, 0.000752776861),
            (100, -0.00283738971),
            (127, 0.000405341387),
            (128, -0.000521153212),
            (200, 0.00121602416),
            (255, -0.000289529562),
        ] {
            assert!(
                (y[i] - expected).abs() < 1e-6,
                "IQ1_S[{i}]: {} != {expected}",
                y[i]
            );
        }
        let sum: f64 = y.iter().map(|&v| v as f64).sum();
        let sumsq: f64 = y.iter().map(|&v| (v as f64) * (v as f64)).sum();
        assert!((sum - 0.015287160813999999).abs() < 1e-5, "IQ1_S sum {sum}");
        assert!(
            (sumsq - 0.0007692803961503027).abs() < 1e-8,
            "IQ1_S sumsq {sumsq}"
        );

        let iq1m: [u8; 56] = [
            0x37, 0x85, 0xa9, 0xd3, 0x95, 0xa9, 0x98, 0xaf, 0xe4, 0xcf, 0x1d, 0x2f, 0xe9, 0xdd,
            0x24, 0x76, 0x1f, 0xae, 0x29, 0x27, 0x70, 0x2f, 0x4f, 0xa4, 0xf4, 0x0c, 0xd9, 0x5b,
            0xd3, 0x0b, 0xb6, 0x67, 0xaa, 0x0e, 0xe2, 0xc1, 0x6b, 0x1c, 0xda, 0x39, 0xff, 0x32,
            0xb3, 0xe6, 0x5d, 0x63, 0xbe, 0x1b, 0x6c, 0x5b, 0x3e, 0x07, 0xdd, 0x46, 0x9d, 0x1d,
        ];
        let mut y = [0.0f32; 256];
        iq1m_block(&iq1m, &mut y);
        for (i, expected) in [
            (0usize, -0.00993597507f32),
            (31, -0.00944530964),
            (32, 0.00134932995),
            (100, -0.00110399723),
            (127, 0.000858664513),
            (128, 0.00944530964),
            (200, -0.00944530964),
            (255, -0.0111626387),
        ] {
            assert!(
                (y[i] - expected).abs() < 1e-6,
                "IQ1_M[{i}]: {} != {expected}",
                y[i]
            );
        }
        let sum: f64 = y.iter().map(|&v| v as f64).sum();
        let sumsq: f64 = y.iter().map(|&v| (v as f64) * (v as f64)).sum();
        assert!((sum + 0.12561035118900002).abs() < 1e-5, "IQ1_M sum {sum}");
        assert!(
            (sumsq - 0.012165708859249311).abs() < 1e-7,
            "IQ1_M sumsq {sumsq}"
        );
    }

    #[test]
    fn iq4_xs_dequant_scales() {
        assert_eq!(GgmlType::from_u32(23).unwrap(), GgmlType::Iq4Xs);
        assert_eq!(GgmlType::Iq4Xs.block(), (256, 136));

        let mut block = [0u8; 136];
        block[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        block[4] = 2; // sub-block 0 low scale = 2 -> dl = (2 - 32) = -30
        block[8] = 0x10; // element 0 low nibble 0 -> -127, element 16 high nibble 1 -> -104
        let out = dequant_to_vec(GgmlType::Iq4Xs, &block, 256).unwrap();
        assert_eq!(out[0], -30.0 * -127.0);
        assert_eq!(out[16], -30.0 * -104.0);
        // sub-block 1 has a zero scale -> dl = -32, and a zero nibble -> -127
        assert_eq!(out[32], -32.0 * -127.0);
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn q5k_neon_is_bit_identical_to_scalar() {
        // Deterministic blocks with finite f16 super-scales and random
        // scales/quants/high bits.
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        let blocks = 8;
        let mut src = vec![0u8; blocks * 176];
        for b in src.chunks_exact_mut(176) {
            b[0..2].copy_from_slice(&f16::from_f32(0.0137).to_le_bytes());
            b[2..4].copy_from_slice(&f16::from_f32(0.0071).to_le_bytes());
            for x in &mut b[4..] {
                *x = next();
            }
        }
        let mut want = vec![0.0f32; blocks * 256];
        dequant_q5k_scalar(&src, &mut want);
        let mut got = vec![0.0f32; blocks * 256];
        dequant_q5k_neon(&src, &mut got);
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "element {i}: {a} vs {b}");
        }
    }

    #[test]
    fn e8m0() {
        assert_eq!(e8m0_half(128), 1.0);
        assert_eq!(e8m0_half(127), 0.5);
        assert_eq!(e8m0_half(130), 4.0);
        // OCP MX reserves 0xFF for NaN; it is not 2^127.
        assert!(e8m0_half(0xFF).is_nan());
    }

    #[test]
    fn mxfp4_sign_and_nan_scale() {
        // One block, scale 128 (1.0): codes 8 (low nibble) and 0 (high) are
        // both zero, but code 8 is negative zero.
        let mut block = [0u8; 17];
        block[0] = 128;
        block[1] = 0x08;
        let out = dequant_to_vec(GgmlType::Mxfp4, &block, 32).unwrap();
        assert_eq!(out[0], 0.0);
        assert!(out[0].is_sign_negative());
        assert_eq!(out[16], 0.0);
        assert!(out[16].is_sign_positive());

        // A 0xFF scale makes the whole 32-value group NaN, not 2^127 * value.
        block[0] = 0xFF;
        let out = dequant_to_vec(GgmlType::Mxfp4, &block, 32).unwrap();
        assert!(out.iter().all(|v| v.is_nan()));
    }
}

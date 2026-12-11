//! NEON fast paths for EXL3 dequantization (aarch64).
//!
//! Every routine here replaces a scalar block in `exl3.rs` and must produce
//! bit-identical f32 output. The fp16 round trips are rounding points of the
//! EXL3 format, not an optimization choice, so the vector code keeps the same
//! operations in the same order: plain `vadd`/`vsub`/`vmul` (never a fused
//! multiply-add), and a `f32 -> f16 -> f32` conversion wherever the scalar
//! path calls `round_half`.
//!
//! The fp16 conversion instructions need the ARMv8.2 FP16 extension, which is
//! not part of the aarch64 baseline; `available()` gates them at runtime. The
//! Hadamard butterflies themselves are plain f32 NEON, in the baseline.

use core::arch::aarch64::*;

use half::f16;

/// True when the fp16 conversion instructions used by the codebook decode and
/// every rounding point are present.
pub(crate) fn available() -> bool {
    std::arch::is_aarch64_feature_detected!("fp16")
}

/// fp16 `0x1eee` widened to f32: 887/131072. Exact f32 bit pattern, so the
/// constant is not a rounded decimal.
const K_INV: f32 = f32::from_bits(0x3bdd_c000);
/// fp16 `0xc931` widened to f32: -1329/128.
const K_BIAS: f32 = f32::from_bits(0xc126_2000);

/// Round an f32 vector to fp16 and back, matching `round_half`.
#[inline]
unsafe fn round_f16(v: float32x4_t) -> float32x4_t {
    unsafe { vcvt_f32_f16(vcvt_f16_f32(v)) }
}

// ---------------------------------------------------------------------------
// Tensor-core permutation
// ---------------------------------------------------------------------------

/// Row-major position of codeword `t` inside a 16x16 tile. Mirrors
/// `exl3::tile_row_major_index`; kept local because it is also needed in const
/// context to build the inverse table below.
const fn row_major_index(t: usize) -> usize {
    let lane = t >> 3;
    let sub = t & 7;
    const ROW_OFFSET: [usize; 8] = [0, 1, 8, 9, 0, 1, 8, 9];
    let r = (lane % 4) * 2 + ROW_OFFSET[sub];
    let c = lane / 4 + if sub < 4 { 0 } else { 8 };
    r * 16 + c
}

const fn inverse_permutation() -> [u8; 256] {
    let mut inverse = [0u8; 256];
    let mut t = 0;
    while t < 256 {
        inverse[row_major_index(t)] = t as u8;
        t += 1;
    }
    inverse
}

/// `INV_PERM[p]` is the codeword index that lands at row-major position `p`.
///
/// NEON has no scatter store, so the permutation is applied in the opposite
/// direction: walk the tile in row-major order, gather the four codewords that
/// belong there, decode them as one vector and store them contiguously. The
/// permutation becomes an index table instead of 256 scattered scalar stores.
const INV_PERM: [u8; 256] = inverse_permutation();

// ---------------------------------------------------------------------------
// Window read + mul1 codebook
// ---------------------------------------------------------------------------

/// One codeword's position in the tile word stream, resolved once per
/// `(bits, permutation)` instead of on every tile.
#[derive(Clone, Copy)]
struct Codeword {
    word0: u16,
    word1: u16,
    shift: u8,
}

/// Precomputed window-read indices for one `bits` value, in row-major output
/// order.
pub(crate) struct CodewordPlan {
    entries: [Codeword; 256],
}

impl CodewordPlan {
    pub(crate) fn new(bits: usize) -> Self {
        let words32 = (bits * 256 / 32) as i64;
        let mut entries = [Codeword {
            word0: 0,
            word1: 0,
            shift: 0,
        }; 256];
        for (p, entry) in entries.iter_mut().enumerate() {
            let t = i64::from(INV_PERM[p]);
            let b0 = t * bits as i64 + bits as i64 - 16 + 256 * bits as i64;
            let b1 = b0 + 16;
            let i0 = b0 / 32;
            let i1 = (b1 - 1) / 32;
            let s0 = (i1 + 1) * 32 - b1;
            *entry = Codeword {
                word0: (i0 % words32) as u16,
                word1: (i1 % words32) as u16,
                shift: s0 as u8,
            };
        }
        Self { entries }
    }
}

/// One little-endian u32 from the trellis byte view. The safetensors payload
/// can sit at any byte offset, hence the unaligned read.
#[inline]
unsafe fn tile_word32(tile: &[u8], index: usize) -> u32 {
    unsafe {
        let ptr = tile.as_ptr().add(index * 4) as *const u32;
        u32::from_le(ptr.read_unaligned())
    }
}

/// Decode four mul1 codewords at once.
///
/// Scalar chain: `x = codeword * 0x83DCD12D`; sum the four bytes of `x`;
/// reinterpret `0x6400 + sum` as fp16 (exact: the sum is <= 1020 and that
/// binade has an ULP of 1.0); fp16 affine map; one rounding to fp16.
#[inline]
unsafe fn decode_mul1x4(codewords: [u16; 4]) -> float32x4_t {
    unsafe {
        let cw = vld1_u16(codewords.as_ptr());
        let x = vmulq_u32(vmovl_u16(cw), vdupq_n_u32(0x83DC_D12D));

        // Sum the four unsigned bytes of each 32-bit lane: first pair adjacent
        // bytes in 16-bit lanes, then the two 16-bit halves.
        let mask16 = vdupq_n_u32(0x00FF_00FF);
        let pairs = vaddq_u32(vandq_u32(x, mask16), vandq_u32(vshrq_n_u32::<8>(x), mask16));
        let sum = vaddq_u32(
            vandq_u32(pairs, vdupq_n_u32(0x0000_FFFF)),
            vshrq_n_u32::<16>(pairs),
        );

        let h = vcvt_f32_f16(vreinterpret_f16_u16(vmovn_u32(vaddq_u32(
            sum,
            vdupq_n_u32(0x6400),
        ))));
        // Two fp32 operations, not a fused multiply-add: the scalar path rounds
        // the product before the addition.
        let affine = vaddq_f32(vmulq_f32(h, vdupq_n_f32(K_INV)), vdupq_n_f32(K_BIAS));
        round_f16(affine)
    }
}

/// Decode one 16x16 mul1 tile into row-major order.
pub(crate) unsafe fn decode_tile_mul1(tile: &[u8], plan: &CodewordPlan, out: &mut [f32; 256]) {
    unsafe {
        for (group, entries) in plan.entries.as_chunks::<8>().0.iter().enumerate() {
            let codeword = |entry: &Codeword| {
                let a = tile_word32(tile, entry.word0 as usize);
                let b = tile_word32(tile, entry.word1 as usize);
                (((u64::from(a) << 32) | u64::from(b)) >> entry.shift) as u16
            };
            let lo = decode_mul1x4([
                codeword(&entries[0]),
                codeword(&entries[1]),
                codeword(&entries[2]),
                codeword(&entries[3]),
            ]);
            let hi = decode_mul1x4([
                codeword(&entries[4]),
                codeword(&entries[5]),
                codeword(&entries[6]),
                codeword(&entries[7]),
            ]);
            vst1q_f32(out.as_mut_ptr().add(group * 8), lo);
            vst1q_f32(out.as_mut_ptr().add(group * 8 + 4), hi);
        }
    }
}

/// Decode four codewords through the mul1 codebook (test seam for parity with
/// `exl3::decode_codeword`).
#[cfg(test)]
pub(crate) fn decode_mul1x4_for_test(codewords: [u16; 4]) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    if available() {
        unsafe { vst1q_f32(out.as_mut_ptr(), decode_mul1x4(codewords)) };
    }
    out
}

// ---------------------------------------------------------------------------
// Hadamard-128
// ---------------------------------------------------------------------------

/// `H @ x` over 128 elements strided by `stride` floats, with `lanes`
/// contiguous lanes per element. Same butterfly order as `exl3::fwht128`.
pub(crate) unsafe fn fwht128(out: &mut [f32], base: usize, stride: usize, lanes: usize) {
    unsafe {
        let ptr = out.as_mut_ptr();
        let vec_lanes = lanes & !3;
        let mut len = 1;
        while len < 128 {
            let mut i = 0;
            while i < 128 {
                for j in 0..len {
                    let a = base + (i + j) * stride;
                    let b = base + (i + j + len) * stride;
                    let mut c = 0;
                    while c + 8 <= vec_lanes {
                        let u0 = vld1q_f32(ptr.add(a + c));
                        let v0 = vld1q_f32(ptr.add(b + c));
                        let u1 = vld1q_f32(ptr.add(a + c + 4));
                        let v1 = vld1q_f32(ptr.add(b + c + 4));
                        vst1q_f32(ptr.add(a + c), vaddq_f32(u0, v0));
                        vst1q_f32(ptr.add(b + c), vsubq_f32(u0, v0));
                        vst1q_f32(ptr.add(a + c + 4), vaddq_f32(u1, v1));
                        vst1q_f32(ptr.add(b + c + 4), vsubq_f32(u1, v1));
                        c += 8;
                    }
                    while c + 4 <= vec_lanes {
                        let u = vld1q_f32(ptr.add(a + c));
                        let v = vld1q_f32(ptr.add(b + c));
                        vst1q_f32(ptr.add(a + c), vaddq_f32(u, v));
                        vst1q_f32(ptr.add(b + c), vsubq_f32(u, v));
                        c += 4;
                    }
                    while c < lanes {
                        let u = *ptr.add(a + c);
                        let v = *ptr.add(b + c);
                        *ptr.add(a + c) = u + v;
                        *ptr.add(b + c) = u - v;
                        c += 1;
                    }
                }
                i += 2 * len;
            }
            len <<= 1;
        }
    }
}

/// `H @ x` over one contiguous 128-element block. The first two butterfly
/// stages need lanes exchanged inside a vector (`len` 1 and 2 are below the
/// 4-float vector width); the remaining five are plain vector adds and subs.
pub(crate) unsafe fn fwht128_block(block: &mut [f32]) {
    debug_assert!(block.len() >= 128);
    unsafe {
        let ptr = block.as_mut_ptr();

        // len == 1: within each vector, (x0,x1) and (x2,x3).
        let mut i = 0;
        while i < 128 {
            let v = vld1q_f32(ptr.add(i));
            let r = vrev64q_f32(v);
            let sum = vaddq_f32(v, r);
            let diff = vsubq_f32(v, r);
            vst1q_f32(ptr.add(i), vtrn1q_f32(sum, diff));
            i += 4;
        }

        // len == 2: pairs two apart, across the two halves of each 4-float group.
        i = 0;
        while i < 128 {
            let a = vld1q_f32(ptr.add(i));
            let b = vld1q_f32(ptr.add(i + 4));
            let ar = vextq_f32::<2>(a, a);
            let br = vextq_f32::<2>(b, b);
            let ra = vcombine_f32(
                vget_low_f32(vaddq_f32(a, ar)),
                vget_low_f32(vsubq_f32(a, ar)),
            );
            let rb = vcombine_f32(
                vget_low_f32(vaddq_f32(b, br)),
                vget_low_f32(vsubq_f32(b, br)),
            );
            vst1q_f32(ptr.add(i), ra);
            vst1q_f32(ptr.add(i + 4), rb);
            i += 8;
        }

        // len >= 4: whole vectors at a time.
        let mut len = 4;
        while len < 128 {
            let mut i = 0;
            while i < 128 {
                let mut j = 0;
                while j < len {
                    let a = vld1q_f32(ptr.add(i + j));
                    let b = vld1q_f32(ptr.add(i + j + len));
                    vst1q_f32(ptr.add(i + j), vaddq_f32(a, b));
                    vst1q_f32(ptr.add(i + j + len), vsubq_f32(a, b));
                    j += 4;
                }
                i += 2 * len;
            }
            len <<= 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Rounding points
// ---------------------------------------------------------------------------

/// `values[i] = round_half(values[i] * scale)`.
pub(crate) unsafe fn scale_round(values: &mut [f32], scale: f32) {
    unsafe {
        let ptr = values.as_mut_ptr();
        let s = vdupq_n_f32(scale);
        let mut i = 0;
        while i + 4 <= values.len() {
            let v = vmulq_f32(vld1q_f32(ptr.add(i)), s);
            vst1q_f32(ptr.add(i), round_f16(v));
            i += 4;
        }
        while i < values.len() {
            values[i] = crate::exl3::round_half(values[i] * scale);
            i += 1;
        }
    }
}

/// `row[j] = round_half(row[j] * f16(svh[j]))`.
pub(crate) unsafe fn mul_svh_round(row: &mut [f32], svh: &[u16]) {
    unsafe {
        let ptr = row.as_mut_ptr();
        let mut j = 0;
        while j + 4 <= row.len() {
            let h = vreinterpret_f16_u16(vld1_u16(svh.as_ptr().add(j)));
            let s = vcvt_f32_f16(h);
            let v = vmulq_f32(vld1q_f32(ptr.add(j)), s);
            vst1q_f32(ptr.add(j), round_f16(v));
            j += 4;
        }
        while j < row.len() {
            row[j] = crate::exl3::round_half(row[j] * f16::from_bits(svh[j]).to_f32());
            j += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_permutation_matches_scalar() {
        for t in 0..256 {
            assert_eq!(
                usize::from(INV_PERM[crate::exl3::tile_row_major_index(t)]),
                t
            );
        }
    }
}

//! Grouped-expert K-quant tile kernels: q4_K/q6_K 8-row tiles with 4-token
//! GEMM groups and single-token GEMVs, bit-exact against the oracle's ARM
//! NEON kernels (`ggml_gemv/gemm_q4_K_8x8_q8_K`, `ggml_gemv/gemm_q6_K_8x8_q8_K`,
//! `ggml_quantize_mat_q8_K_4x8`).
//!
//! Scalar mirrors first (each NEON intrinsic emulated lane-for-lane); the
//! 8-row GEMV hot paths also have NEON forms, dispatched at runtime when the
//! CPU has DotProd, held bit-equal to the mirrors by tests.
//!
//! Tile layouts (per superblock, `nb` superblocks per 8-row tile):
//! - `q4_Kx8`: `d[8] f16 | dmin[8] f16 | scales[96] | qs[1024]` = 1152 B
//! - `q6_Kx8`: `d[8] f16 | scales[128] (transposed i8) | ql[1024] | qh[512]` = 1680 B
//! - `q8_Kx4` (activations): `d[4] f32 | qs[1024] | bsums[64] i16` = 1168 B
//!
//! The oracle's grouped-expert dispatch: 4-token groups through the GEMM,
//! 1-3 row tails through the per-row GEMV (values differ in the last bits
//! between the two — both are ported so either dispatch stays bit-exact).

use crate::q8k::{Q8K, nearest_int_prod};

pub const QK_K: usize = 256;
/// Bytes of one q4_Kx8 superblock tile.
pub const Q4_KX8_TILE: usize = 1152;
/// Bytes of one q6_Kx8 superblock tile.
pub const Q6_KX8_TILE: usize = 1680;
/// Bytes of one q8_Kx4 superblock (4 activation rows).
pub const Q8_KX4_TILE: usize = 1168;

// ---------------------------------------------------------------------------
// repacking
// ---------------------------------------------------------------------------

/// Interleave an 8-row plain q4_K weight matrix into q4_Kx8 tiles.
///
/// `rows` is row-major plain q4_K bytes (8 rows × `nb` × 144 B); output is
/// `nb` consecutive tiles of [`Q4_KX8_TILE`] bytes.
pub fn repack_q4_k_8x8(rows: &[u8], nb: usize) -> Vec<u8> {
    let row = nb * 144;
    assert_eq!(rows.len(), 8 * row, "repack q4_K: 8 plain rows expected");
    let mut tile = vec![0u8; nb * Q4_KX8_TILE];
    for sb in 0..nb {
        let t = &mut tile[sb * Q4_KX8_TILE..][..Q4_KX8_TILE];
        for r in 0..8 {
            let base = r * row + sb * 144;
            t[r * 2..r * 2 + 2].copy_from_slice(&rows[base..base + 2]);
            t[16 + r * 2..16 + r * 2 + 2].copy_from_slice(&rows[base + 2..base + 4]);
        }
        // scales: two 48-byte halves — sub-blocks 0..3, then 4..7
        for i in 0..4usize {
            let s = |j: usize| rows[j * row + sb * 144 + 4 + i];
            let m = |j: usize| rows[j * row + sb * 144 + 4 + 4 + i];
            let s0: [u8; 8] = core::array::from_fn(|j| s(j) & 63);
            let m0: [u8; 8] = core::array::from_fn(|j| m(j) & 63);
            pack_scales_6bit(&mut t[32 + i * 12..32 + i * 12 + 12], &s0, &m0);
            let s1: [u8; 8] = core::array::from_fn(|j| {
                ((s(j) & 192) >> 2) | (rows[j * row + sb * 144 + 4 + 8 + i] & 15)
            });
            let m1: [u8; 8] = core::array::from_fn(|j| {
                ((m(j) & 192) >> 2) | ((rows[j * row + sb * 144 + 4 + 8 + i] & 240) >> 4)
            });
            pack_scales_6bit(&mut t[32 + 48 + i * 12..32 + 48 + i * 12 + 12], &s1, &m1);
        }
        // qs: 128 chunks of 8 B; chunk i from row i%8, row bytes (i/8)*8
        for i in 0..128usize {
            let src = (i % 8) * row + sb * 144 + 16 + (i / 8) * 8;
            t[128 + i * 8..128 + i * 8 + 8].copy_from_slice(&rows[src..src + 8]);
        }
    }
    tile
}

/// Interleave an 8-row plain q6_K weight matrix into q6_Kx8 tiles.
pub fn repack_q6_k_8x8(rows: &[u8], nb: usize) -> Vec<u8> {
    let row = nb * 210;
    assert_eq!(rows.len(), 8 * row, "repack q6_K: 8 plain rows expected");
    let mut tile = vec![0u8; nb * Q6_KX8_TILE];
    for sb in 0..nb {
        let t = &mut tile[sb * Q6_KX8_TILE..][..Q6_KX8_TILE];
        for r in 0..8 {
            let base = r * row + sb * 210 + 208; // plain d at the end of the block
            t[r * 2..r * 2 + 2].copy_from_slice(&rows[base..base + 2]);
        }
        // scales: transposed — out[j*8 + i] = in[i].scales[j] (plain at +192)
        for i in 0..8usize {
            for j in 0..16usize {
                t[16 + j * 8 + i] = rows[i * row + sb * 210 + 192 + j];
            }
        }
        // ql: 128 chunks of 8 B (row i%8, plain ql at +0)
        for i in 0..128usize {
            let src = (i % 8) * row + sb * 210 + (i / 8) * 8;
            t[144 + i * 8..144 + i * 8 + 8].copy_from_slice(&rows[src..src + 8]);
        }
        // qh: 64 chunks of 8 B (plain qh at +128)
        for i in 0..64usize {
            let src = (i % 8) * row + sb * 210 + 128 + (i / 8) * 8;
            t[1168 + i * 8..1168 + i * 8 + 8].copy_from_slice(&rows[src..src + 8]);
        }
    }
    tile
}

/// Pack 8 six-bit scales + 8 six-bit mins into one 12-byte ggml group.
#[inline]
fn pack_scales_6bit(out: &mut [u8], s: &[u8; 8], m: &[u8; 8]) {
    assert_eq!(out.len(), 12);
    for i in 0..4 {
        out[i] = s[i] + ((s[i + 4] & 48) << 2);
        out[i + 4] = m[i] + ((m[i + 4] & 48) << 2);
        out[i + 8] = (s[i + 4] & 15) + ((m[i + 4] & 15) << 4);
    }
}

/// `decode_q_Kx8_6bit_scales`: 12 bytes -> 8 scales + 8 mins (6-bit each).
/// Scales are read as signed i8 (all <= 63 here); mins zero-extended.
#[inline]
fn decode_scales_6bit(s: &[u8]) -> ([i16; 8], [i16; 8]) {
    let u32le = |i: usize| u32::from_le_bytes([s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]]);
    let sm0 = u32le(0);
    let sm1 = u32le(1);
    let sm2 = u32le(2);
    let mins: [u8; 8] = [
        (sm1 & 0x3f) as u8,
        ((sm1 >> 8) & 0x3f) as u8,
        ((sm1 >> 16) & 0x3f) as u8,
        ((sm1 >> 24) & 0x3f) as u8,
        (((sm2 >> 4) & 0x0f) | (((sm1 >> 6) & 0x03) << 4)) as u8,
        (((sm2 >> 12) & 0x0f) | (((sm1 >> 14) & 0x03) << 4)) as u8,
        (((sm2 >> 20) & 0x0f) | (((sm1 >> 22) & 0x03) << 4)) as u8,
        (((sm2 >> 28) & 0x0f) | (((sm1 >> 30) & 0x03) << 4)) as u8,
    ];
    let scales: [u8; 8] = [
        (sm0 & 0x3f) as u8,
        ((sm0 >> 8) & 0x3f) as u8,
        ((sm0 >> 16) & 0x3f) as u8,
        ((sm0 >> 24) & 0x3f) as u8,
        ((sm2 & 0x0f) | (((sm0 >> 6) & 0x03) << 4)) as u8,
        (((sm2 >> 8) & 0x0f) | (((sm0 >> 14) & 0x03) << 4)) as u8,
        (((sm2 >> 16) & 0x0f) | (((sm0 >> 22) & 0x03) << 4)) as u8,
        (((sm2 >> 24) & 0x0f) | (((sm0 >> 30) & 0x03) << 4)) as u8,
    ];
    (scales.map(|v| i16::from(v as i8)), mins.map(i16::from))
}

/// NEON form of [`decode_scales_6bit`]: same masks and byte re-assembly with
/// vector ops; exact integer output, so bit-equal to the scalar decode.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn decode_scales_6bit_neon(
    s: &[u8],
) -> (
    core::arch::aarch64::int16x8_t,
    core::arch::aarch64::int16x8_t,
) {
    use core::arch::aarch64::*;
    let w = |i: usize| u32::from_le_bytes([s[i], s[i + 1], s[i + 2], s[i + 3]]);
    let sm0 = vdupq_n_u32(w(0));
    let sm1 = vdupq_n_u32(w(4));
    let sm2 = vdupq_n_u32(w(8));
    let kmask1 = vdupq_n_u32(0x3f3f_3f3f);
    let kmask2 = vdupq_n_u32(0x0f0f_0f0f);
    let kmask3 = vdupq_n_u32(0x0303_0303);
    let mins_0_3 = vandq_u32(sm1, kmask1);
    let mins_4_7 = vorrq_u32(
        vandq_u32(vshrq_n_u32(sm2, 4), kmask2),
        vshlq_n_u32(vandq_u32(vshrq_n_u32(sm1, 6), kmask3), 4),
    );
    let mins_u8 = vreinterpret_u8_u32(vld1_u32(
        [vgetq_lane_u32(mins_0_3, 0), vgetq_lane_u32(mins_4_7, 0)].as_ptr(),
    ));
    let mins = vreinterpretq_s16_u16(vmovl_u8(mins_u8));
    let scales_0_3 = vandq_u32(sm0, kmask1);
    let scales_4_7 = vorrq_u32(
        vandq_u32(sm2, kmask2),
        vshlq_n_u32(vandq_u32(vshrq_n_u32(sm0, 6), kmask3), 4),
    );
    let scales_u8 = vreinterpret_u8_u32(vld1_u32(
        [vgetq_lane_u32(scales_0_3, 0), vgetq_lane_u32(scales_4_7, 0)].as_ptr(),
    ));
    let scales = vmovl_s8(vreinterpret_s8_u8(scales_u8));
    (scales, mins)
}

// ---------------------------------------------------------------------------
// NEON intrinsic lane emulation
// ---------------------------------------------------------------------------

#[inline]
fn f16x8(b: &[u8]) -> [f32; 8] {
    let mut out = [0f32; 8];
    for (i, v) in out.iter_mut().enumerate() {
        *v = half::f16::from_le_bytes([b[i * 2], b[i * 2 + 1]]).to_f32();
    }
    out
}

/// `vdotq_s32`: lane L = acc[L] + 4 signed i8 products.
#[inline]
fn vdot4(acc: [i32; 4], b: &[i8], c: &[i8]) -> [i32; 4] {
    let mut r = acc;
    for lane in 0..4 {
        let mut s = 0i32;
        for k in 0..4 {
            s += i32::from(b[lane * 4 + k]) * i32::from(c[lane * 4 + k]);
        }
        r[lane] += s;
    }
    r
}

/// `vmmlaq_s32`: lanes = [a0·b0, a0·b1, a1·b0, a1·b1] with a0 = a[0..8],
/// a1 = a[8..16], b0 = b[0..8], b1 = b[8..16].
#[inline]
fn vmmla(acc: [i32; 4], a: &[i8], b: &[i8]) -> [i32; 4] {
    let mut r = acc;
    for (ar, br) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)] {
        let mut s = 0i32;
        for k in 0..8 {
            s += i32::from(a[ar * 8 + k]) * i32::from(b[br * 8 + k]);
        }
        r[ar * 2 + br] += s;
    }
    r
}

// ---------------------------------------------------------------------------
// q8_Kx4 activation quantizer
// ---------------------------------------------------------------------------

/// One q8_Kx4 superblock: 4 interleaved activation rows.
#[derive(Clone)]
pub struct Q8Kx4 {
    pub d: [f32; 4],
    pub qs: [i8; QK_K * 4],
    pub bsums: [i16; QK_K / 4],
}

/// Mirror of `ggml_quantize_mat_q8_K_4x8_generic`: quantize 4 activation rows
/// (each n f32, n a multiple of 256) into interleaved q8_Kx4 blocks.
pub fn quantize_mat_q8_k_4x8(x: &[&[f32]; 4]) -> Vec<Q8Kx4> {
    let n = x[0].len();
    assert!(
        n % QK_K == 0,
        "quantize_mat_q8_k_4x8: n must be a multiple of 256"
    );
    let nb = n / QK_K;
    let mut out = Vec::with_capacity(nb);
    for i in 0..nb {
        let mut blk = Q8Kx4 {
            d: [0.0; 4],
            qs: [0; QK_K * 4],
            bsums: [0; QK_K / 4],
        };
        let srcv: [[f32; QK_K]; 4] = core::array::from_fn(|r| {
            let mut v = [0f32; QK_K];
            v.copy_from_slice(&x[r][i * QK_K..(i + 1) * QK_K]);
            v
        });
        let mut iscale = [0f32; 4];
        for r in 0..4 {
            let mut amax = 0f32;
            let mut max = 0f32;
            for &v in &srcv[r] {
                let ax = v.abs();
                if ax > amax {
                    amax = ax;
                    max = v;
                }
            }
            iscale[r] = if amax != 0.0 { -127.0f32 / max } else { 0.0 };
            blk.d[r] = if amax != 0.0 { 1.0 / iscale[r] } else { 0.0 };
        }
        for j in 0..QK_K * 4 {
            let src_id = (j % 32) / 8;
            let src_offset = (j / 32) * 8 + (j % 8);
            let q = nearest_int_prod(srcv[src_id][src_offset], iscale[src_id]) as i8;
            blk.qs[j] = q;
            let index = (((j & 31) >> 3) << 2) + ((j >> 8) << 4) + ((j >> 6) & 3);
            blk.bsums[index] = blk.bsums[index].wrapping_add(i16::from(q));
        }
        out.push(blk);
    }
    out
}

// ---------------------------------------------------------------------------
// q4_K gemv + gemm
// ---------------------------------------------------------------------------

/// Mirror of `ggml_gemv_q4_K_8x8_q8_K`: one activation row against an 8-row
/// tile. Dispatches to the NEON form when the CPU has DotProd, else the
/// scalar mirror.
pub fn gemv_q4_k_8x8(tile: &[u8], q8: &[Q8K]) -> [f32; 8] {
    #[cfg(target_arch = "aarch64")]
    if crate::q8k::dotprod_available() {
        // SAFETY: DotProd support was detected at runtime.
        return unsafe { gemv_q4_k_8x8_neon(tile, q8) };
    }
    gemv_q4_k_8x8_scalar(tile, q8)
}

/// Scalar mirror of `ggml_gemv_q4_K_8x8_q8_K` (ARM dotprod variant), one
/// intrinsic at a time; the bit-exact reference for the NEON form.
fn gemv_q4_k_8x8_scalar(tile: &[u8], q8: &[Q8K]) -> [f32; 8] {
    let nb = q8.len();
    assert_eq!(tile.len(), nb * Q4_KX8_TILE, "gemv q4_K tile size");
    let mut acc_f32 = [[0f32; 4]; 2];
    for b in 0..nb {
        let t = &tile[b * Q4_KX8_TILE..][..Q4_KX8_TILE];
        let d = f16x8(&t[0..16]);
        let dmin = f16x8(&t[16..32]);
        let q8d = q8[b].d;
        let sb_scale: [[f32; 4]; 2] = [
            [d[0] * q8d, d[1] * q8d, d[2] * q8d, d[3] * q8d],
            [d[4] * q8d, d[5] * q8d, d[6] * q8d, d[7] * q8d],
        ];
        let sb_min: [[f32; 4]; 2] = [
            [dmin[0] * q8d, dmin[1] * q8d, dmin[2] * q8d, dmin[3] * q8d],
            [dmin[4] * q8d, dmin[5] * q8d, dmin[6] * q8d, dmin[7] * q8d],
        ];
        // bsums_arr[k] = bsums[2k] + bsums[2k+1] (vpaddq pairing)
        let bs = &q8[b].bsums;
        let bsums_arr: [i16; 8] = core::array::from_fn(|k| bs[2 * k].wrapping_add(bs[2 * k + 1]));
        let mut bias_acc = [[0i32; 4]; 2];
        for sb in 0..4usize {
            let (sc0, mn0) = decode_scales_6bit(&t[32 + sb * 24..32 + sb * 24 + 12]);
            let (sc1, mn1) = decode_scales_6bit(&t[32 + sb * 24 + 12..32 + sb * 24 + 24]);
            // q8_qs[i]: 16-byte vector = 8-byte q8 group i duplicated (vld1q_dup_s64)
            let q8q: [[i8; 16]; 8] = core::array::from_fn(|i| {
                core::array::from_fn(|k| q8[b].qs[64 * sb + i * 8 + (k % 8)])
            });
            let mut acc_lo = [[0i32; 4]; 4];
            let mut acc_hi = [[0i32; 4]; 4];
            for cp in 0..4usize {
                for m in 0..4usize {
                    let base = 128 + sb * 256 + 16 * cp + 64 * m;
                    let a_lo: [i8; 16] = core::array::from_fn(|k| (t[base + k] & 0x0f) as i8);
                    let a_hi: [i8; 16] = core::array::from_fn(|k| (t[base + k] >> 4) as i8);
                    acc_lo[cp] = vdot4(acc_lo[cp], &a_lo, &q8q[m]);
                    acc_hi[cp] = vdot4(acc_hi[cp], &a_hi, &q8q[4 + m]);
                }
            }
            // vpaddq pairing + group scales + fused fma into f32 accumulators
            for (i, p) in [(0usize, 0usize), (1, 2)] {
                let gs_lo: [i32; 4] = if p == 0 {
                    [
                        i32::from(sc0[0]),
                        i32::from(sc0[1]),
                        i32::from(sc0[2]),
                        i32::from(sc0[3]),
                    ]
                } else {
                    [
                        i32::from(sc0[4]),
                        i32::from(sc0[5]),
                        i32::from(sc0[6]),
                        i32::from(sc0[7]),
                    ]
                };
                let gs_hi: [i32; 4] = if p == 0 {
                    [
                        i32::from(sc1[0]),
                        i32::from(sc1[1]),
                        i32::from(sc1[2]),
                        i32::from(sc1[3]),
                    ]
                } else {
                    [
                        i32::from(sc1[4]),
                        i32::from(sc1[5]),
                        i32::from(sc1[6]),
                        i32::from(sc1[7]),
                    ]
                };
                let scale = sb_scale[i];
                let sum0 = [
                    acc_lo[p][0] + acc_lo[p][1],
                    acc_lo[p][2] + acc_lo[p][3],
                    acc_lo[p + 1][0] + acc_lo[p + 1][1],
                    acc_lo[p + 1][2] + acc_lo[p + 1][3],
                ];
                let sum1 = [
                    acc_hi[p][0] + acc_hi[p][1],
                    acc_hi[p][2] + acc_hi[p][3],
                    acc_hi[p + 1][0] + acc_hi[p + 1][1],
                    acc_hi[p + 1][2] + acc_hi[p + 1][3],
                ];
                for j in 0..4 {
                    acc_f32[i][j] = scale[j].mul_add((gs_lo[j] * sum0[j]) as f32, acc_f32[i][j]);
                    acc_f32[i][j] = scale[j].mul_add((gs_hi[j] * sum1[j]) as f32, acc_f32[i][j]);
                }
            }
            // bias: bsums x mins, accumulated over the 4 subblocks in i32
            for i in 0..2usize {
                let hs = i * 4;
                for j in 0..4 {
                    bias_acc[i][j] += i32::from(bsums_arr[2 * sb]) * i32::from(mn0[hs + j]);
                    bias_acc[i][j] += i32::from(bsums_arr[2 * sb + 1]) * i32::from(mn1[hs + j]);
                }
            }
        }
        // unfused multiply-subtract of the bias per superblock
        for i in 0..2 {
            for j in 0..4 {
                acc_f32[i][j] -= (bias_acc[i][j] as f32) * sb_min[i][j];
            }
        }
    }
    [
        acc_f32[0][0],
        acc_f32[0][1],
        acc_f32[0][2],
        acc_f32[0][3],
        acc_f32[1][0],
        acc_f32[1][1],
        acc_f32[1][2],
        acc_f32[1][3],
    ]
}

/// NEON form of [`gemv_q4_k_8x8_scalar`]: the oracle's SDOT loop, 6-bit scale
/// decode, integer group-scale products and f32 fma/vmlsq sequence in
/// intrinsics. Bit-equal to the scalar mirror.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn gemv_q4_k_8x8_neon(tile: &[u8], q8: &[Q8K]) -> [f32; 8] {
    use core::arch::aarch64::*;
    let nb = q8.len();
    assert_eq!(tile.len(), nb * Q4_KX8_TILE, "gemv q4_K tile size");
    let m4b = vdupq_n_u8(0x0f);
    let mut acc_f32 = [vdupq_n_f32(0.0); 2];
    for b in 0..nb {
        let t = &tile[b * Q4_KX8_TILE..][..Q4_KX8_TILE];
        let d = f16x8(&t[0..16]);
        let dmin = f16x8(&t[16..32]);
        let q8d = vdupq_n_f32(q8[b].d);
        let sb_scale = [
            vmulq_f32(vld1q_f32(d.as_ptr()), q8d),
            vmulq_f32(vld1q_f32(d.as_ptr().add(4)), q8d),
        ];
        let sb_min = [
            vmulq_f32(vld1q_f32(dmin.as_ptr()), q8d),
            vmulq_f32(vld1q_f32(dmin.as_ptr().add(4)), q8d),
        ];
        let bs = &q8[b].bsums;
        let bsums_arr: [i16; 8] = core::array::from_fn(|k| bs[2 * k].wrapping_add(bs[2 * k + 1]));
        let mut bias_acc = [vdupq_n_s32(0); 2];
        for sb in 0..4usize {
            let (sc0, mn0) = decode_scales_6bit_neon(&t[32 + sb * 24..][..12]);
            let (sc1, mn1) = decode_scales_6bit_neon(&t[32 + sb * 24 + 12..][..12]);
            let q8base = q8[b].qs.as_ptr().add(64 * sb);
            let q8_lo: [int8x16_t; 4] = core::array::from_fn(|m| {
                vreinterpretq_s8_s64(vld1q_dup_s64(q8base.add(8 * m) as *const i64))
            });
            let q8_hi: [int8x16_t; 4] = core::array::from_fn(|m| {
                vreinterpretq_s8_s64(vld1q_dup_s64(q8base.add(8 * (4 + m)) as *const i64))
            });
            let mut acc_lo = [vdupq_n_s32(0); 4];
            let mut acc_hi = [vdupq_n_s32(0); 4];
            for cp in 0..4usize {
                for m in 0..4usize {
                    let p = t.as_ptr().add(128 + sb * 256 + 16 * cp + 64 * m);
                    let v = vld1q_u8(p);
                    acc_lo[cp] =
                        vdotq_s32(acc_lo[cp], vreinterpretq_s8_u8(vandq_u8(v, m4b)), q8_lo[m]);
                    acc_hi[cp] =
                        vdotq_s32(acc_hi[cp], vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), q8_hi[m]);
                }
            }
            // p = 0 -> columns 0-3, p = 2 -> columns 4-7
            for (i, p) in [(0usize, 0usize), (1, 2)] {
                let gs_lo = if p == 0 {
                    vget_low_s16(sc0)
                } else {
                    vget_high_s16(sc0)
                };
                let gs_hi = if p == 0 {
                    vget_low_s16(sc1)
                } else {
                    vget_high_s16(sc1)
                };
                let sums0 = vpaddq_s32(acc_lo[p], acc_lo[p + 1]);
                let sums1 = vpaddq_s32(acc_hi[p], acc_hi[p + 1]);
                let prod0 = vcvtq_f32_s32(vmulq_s32(vmovl_s16(gs_lo), sums0));
                let prod1 = vcvtq_f32_s32(vmulq_s32(vmovl_s16(gs_hi), sums1));
                let scale = sb_scale[i];
                acc_f32[i] = vfmaq_f32(acc_f32[i], scale, prod0);
                acc_f32[i] = vfmaq_f32(acc_f32[i], scale, prod1);
            }
            // bias: bsums x mins
            let b0 = vdup_n_s16(bsums_arr[2 * sb]);
            let b1 = vdup_n_s16(bsums_arr[2 * sb + 1]);
            bias_acc[0] = vmlal_s16(bias_acc[0], b0, vget_low_s16(mn0));
            bias_acc[0] = vmlal_s16(bias_acc[0], b1, vget_low_s16(mn1));
            bias_acc[1] = vmlal_s16(bias_acc[1], b0, vget_high_s16(mn0));
            bias_acc[1] = vmlal_s16(bias_acc[1], b1, vget_high_s16(mn1));
        }
        // vmlsq as the oracle binary compiles it: multiply, then subtract.
        acc_f32[0] = vsubq_f32(acc_f32[0], vmulq_f32(vcvtq_f32_s32(bias_acc[0]), sb_min[0]));
        acc_f32[1] = vsubq_f32(acc_f32[1], vmulq_f32(vcvtq_f32_s32(bias_acc[1]), sb_min[1]));
    }
    let mut out = [0f32; 8];
    vst1q_f32(out.as_mut_ptr(), acc_f32[0]);
    vst1q_f32(out.as_mut_ptr().add(4), acc_f32[1]);
    out
}

/// Mirror of `ggml_gemm_q4_K_8x8_q8_K` (ARM i8mm variant): a 4-token group
/// against an 8-row tile; returns 4 rows x 8 cols.
pub fn gemm_q4_k_8x8(tile: &[u8], mat: &[Q8Kx4]) -> [[f32; 8]; 4] {
    let nb = mat.len();
    assert_eq!(tile.len(), nb * Q4_KX8_TILE, "gemm q4_K tile size");
    let mut acc_f32 = [[0f32; 4]; 8]; // [2*token + colgroup]
    for b in 0..nb {
        let t = &tile[b * Q4_KX8_TILE..][..Q4_KX8_TILE];
        let m = &mat[b];
        let mut acc = [[0i32; 4]; 8]; // [cp] rows 01 cols 0-3/4-7 pattern, [cp+4] rows 23
        let mut bias_acc = [[0i32; 4]; 8]; // [2*row + colgroup]
        for g in 0..4usize {
            let (sc0, mn0) = decode_scales_6bit(&t[32 + g * 24..32 + g * 24 + 12]);
            let (sc1, mn1) = decode_scales_6bit(&t[32 + g * 24 + 12..32 + g * 24 + 24]);
            let q4 = &t[128 + 256 * g..128 + 256 * g + 256];
            let q8base = g * 256;
            let q8_01: [[i8; 16]; 8] =
                core::array::from_fn(|i| core::array::from_fn(|k| m.qs[q8base + i * 32 + k]));
            let q8_23: [[i8; 16]; 8] =
                core::array::from_fn(|i| core::array::from_fn(|k| m.qs[q8base + i * 32 + 16 + k]));
            for cp in 0..4usize {
                let mut sb_acc = [[0i32; 4]; 4];
                let mut nib_lo = [[0i8; 16]; 4];
                let mut nib_hi = [[0i8; 16]; 4];
                for (idx, off) in [(0usize, 0usize), (1, 64), (2, 128), (3, 192)] {
                    let base = 16 * cp + off;
                    for k in 0..16 {
                        nib_lo[idx][k] = (q4[base + k] & 0x0f) as i8;
                        nib_hi[idx][k] = (q4[base + k] >> 4) as i8;
                    }
                }
                for rp in 0..2usize {
                    for blk in 0..2usize {
                        let q4n = if blk == 0 { &nib_lo } else { &nib_hi };
                        let q8s = if rp == 0 { &q8_01 } else { &q8_23 };
                        let mut a = sb_acc[2 * rp + blk];
                        for qs_offset in 0..4usize {
                            a = vmmla(a, &q4n[qs_offset], &q8s[4 * blk + qs_offset]);
                        }
                        sb_acc[2 * rp + blk] = a;
                    }
                }
                let bsc0 = [
                    i32::from(sc0[2 * cp]),
                    i32::from(sc0[2 * cp]),
                    i32::from(sc0[2 * cp + 1]),
                    i32::from(sc0[2 * cp + 1]),
                ];
                let bsc1 = [
                    i32::from(sc1[2 * cp]),
                    i32::from(sc1[2 * cp]),
                    i32::from(sc1[2 * cp + 1]),
                    i32::from(sc1[2 * cp + 1]),
                ];
                for j in 0..4 {
                    acc[cp][j] += sb_acc[0][j] * bsc0[j];
                    acc[cp + 4][j] += sb_acc[2][j] * bsc0[j];
                    acc[cp][j] += sb_acc[1][j] * bsc1[j];
                    acc[cp + 4][j] += sb_acc[3][j] * bsc1[j];
                }
            }
            // bias: bsums x mins, bsums layout [quarter][row][32-pair]
            for row in 0..4usize {
                let lo = i32::from(
                    m.bsums[g * 16 + row * 4].wrapping_add(m.bsums[g * 16 + row * 4 + 1]),
                );
                let hi = i32::from(
                    m.bsums[g * 16 + row * 4 + 2].wrapping_add(m.bsums[g * 16 + row * 4 + 3]),
                );
                for j in 0..4 {
                    bias_acc[2 * row][j] += lo * i32::from(mn0[j]);
                    bias_acc[2 * row][j] += hi * i32::from(mn1[j]);
                    bias_acc[2 * row + 1][j] += lo * i32::from(mn0[4 + j]);
                    bias_acc[2 * row + 1][j] += hi * i32::from(mn1[4 + j]);
                }
            }
        }
        // transpose lanes: [l0, h0, l1, h1] per acc vector
        let mut z = [[0i32; 4]; 8];
        for i in 0..8 {
            z[i] = [acc[i][0], acc[i][2], acc[i][1], acc[i][3]];
        }
        let reorder: [[i32; 4]; 8] = [
            [z[0][0], z[0][1], z[1][0], z[1][1]],
            [z[2][0], z[2][1], z[3][0], z[3][1]],
            [z[0][2], z[0][3], z[1][2], z[1][3]],
            [z[2][2], z[2][3], z[3][2], z[3][3]],
            [z[4][0], z[4][1], z[5][0], z[5][1]],
            [z[6][0], z[6][1], z[7][0], z[7][1]],
            [z[4][2], z[4][3], z[5][2], z[5][3]],
            [z[6][2], z[6][3], z[7][2], z[7][3]],
        ];
        let d8 = f16x8(&t[0..16]);
        let dmin8 = f16x8(&t[16..32]);
        for i in 0..4usize {
            for j in 0..2usize {
                let q8d = m.d[i];
                let (q4d, q4dmin) = if j == 0 {
                    (
                        [d8[0], d8[1], d8[2], d8[3]],
                        [dmin8[0], dmin8[1], dmin8[2], dmin8[3]],
                    )
                } else {
                    (
                        [d8[4], d8[5], d8[6], d8[7]],
                        [dmin8[4], dmin8[5], dmin8[6], dmin8[7]],
                    )
                };
                for lane in 0..4 {
                    // vmlsq as compiled (unfused): acc -= f32(bias) * dmins
                    let dmins = q4dmin[lane] * q8d;
                    acc_f32[2 * i + j][lane] -= (bias_acc[2 * i + j][lane] as f32) * dmins;
                    // vmla as compiled (unfused): acc += f32(prod) * scale
                    let scale = q4d[lane] * q8d;
                    acc_f32[2 * i + j][lane] += (reorder[2 * i + j][lane] as f32) * scale;
                }
            }
        }
    }
    let mut out = [[0f32; 8]; 4];
    for row in 0..4 {
        out[row][0..4].copy_from_slice(&acc_f32[2 * row]);
        out[row][4..8].copy_from_slice(&acc_f32[2 * row + 1]);
    }
    out
}

/// Mirror of `ggml_gemv_q6_K_8x8_q8_K`: one activation row against an 8-row
/// tile. Dispatches to the NEON form when the CPU has DotProd, else the
/// scalar mirror.
pub fn gemv_q6_k_8x8(tile: &[u8], q8: &[Q8K]) -> [f32; 8] {
    #[cfg(target_arch = "aarch64")]
    if crate::q8k::dotprod_available() {
        // SAFETY: DotProd support was detected at runtime.
        return unsafe { gemv_q6_k_8x8_neon(tile, q8) };
    }
    gemv_q6_k_8x8_scalar(tile, q8)
}

/// Scalar mirror of `ggml_gemv_q6_K_8x8_q8_K` (ARM dotprod variant), one
/// intrinsic at a time; the bit-exact reference for the NEON form.
fn gemv_q6_k_8x8_scalar(tile: &[u8], q8: &[Q8K]) -> [f32; 8] {
    let nb = q8.len();
    assert_eq!(tile.len(), nb * Q6_KX8_TILE, "gemv q6_K tile size");
    const M4B: u8 = 0x0f;
    const MASK_LO: u8 = 0x03;
    const MASK_HI: u8 = 0x30;
    let mut acc_f32 = [[0f32; 4]; 2];
    for b in 0..nb {
        let t = &tile[b * Q6_KX8_TILE..][..Q6_KX8_TILE];
        let d = f16x8(&t[0..16]);
        let q8d = q8[b].d;
        let sb_scale: [[f32; 4]; 2] = [
            [d[0] * q8d, d[1] * q8d, d[2] * q8d, d[3] * q8d],
            [d[4] * q8d, d[5] * q8d, d[6] * q8d, d[7] * q8d],
        ];
        // q6_scales[16][8] = sign-extended i8
        let mut q6s = [[0i16; 8]; 16];
        for i in 0..16 {
            for j in 0..8 {
                q6s[i][j] = i16::from(t[16 + i * 8 + j] as i8);
            }
        }
        let mut acc: [[i32; 2]; 4] = [[0; 2]; 4];
        // bias: 16 groups x 8 cols, shifted left 5 at the end
        let mut bias = [[0i32; 4]; 2]; // [cols 0-3], [cols 4-7]
        let bs = &q8[b].bsums;
        for (gi, i) in (0usize..16usize).step_by(4).enumerate() {
            let _ = gi;
            for k in 0..4usize {
                let bsum = i32::from(bs[i + k]);
                for j in 0..4usize {
                    bias[0][j] += i32::from(q6s[i + k][j]) * bsum;
                    bias[1][j] += i32::from(q6s[i + k][4 + j]) * bsum;
                }
            }
        }
        for (i, bi) in bias.iter_mut().enumerate() {
            let _ = i;
            for j in 0..4 {
                bi[j] <<= 5;
            }
        }
        for half in 0..2usize {
            let ql_base = 144 + half * 512;
            let qh_base = 1168 + half * 256;
            for sb in 0..4usize {
                let q8l_off = half * 128 + sb * 16;
                let q8h_off = q8l_off + 64;
                // q8_l[0]/[1]: two dup'd vectors (8 values each), per the C
                let q8_l0: [i8; 16] = core::array::from_fn(|k| q8[b].qs[q8l_off + (k % 8)]);
                let q8_l1: [i8; 16] = core::array::from_fn(|k| q8[b].qs[q8l_off + 8 + (k % 8)]);
                let q8_h0: [i8; 16] = core::array::from_fn(|k| q8[b].qs[q8h_off + (k % 8)]);
                let q8_h1: [i8; 16] = core::array::from_fn(|k| q8[b].qs[q8h_off + 8 + (k % 8)]);
                let ql_off = sb * 128;
                let qh_off = ql_off & 255;
                // vld1q_u8_x4: four 16-byte lanes each
                let mut ql0 = [[0u8; 16]; 4];
                let mut ql1 = [[0u8; 16]; 4];
                let mut qh0 = [[0u8; 16]; 4];
                let mut qh1 = [[0u8; 16]; 4];
                for k4 in 0..4usize {
                    for k in 0..16 {
                        ql0[k4][k] = t[ql_base + ql_off + 16 * k4 + k];
                        ql1[k4][k] = t[ql_base + ql_off + 64 + 16 * k4 + k];
                        qh0[k4][k] = t[qh_base + qh_off + 16 * k4 + k];
                        qh1[k4][k] = t[qh_base + qh_off + 64 + 16 * k4 + k];
                    }
                }
                if sb > 1 {
                    for k4 in 0..4usize {
                        for k in 0..16 {
                            qh0[k4][k] >>= 2;
                            qh1[k4][k] >>= 2;
                        }
                    }
                }
                for cp in 0..4usize {
                    let assemble = |ql: &[u8; 16], qh: &[u8; 16], hi: bool| -> [i8; 16] {
                        core::array::from_fn(|k| {
                            if hi {
                                ((ql[k] >> 4) | (qh[k] & MASK_HI)) as i8
                            } else {
                                ((ql[k] & M4B) | ((qh[k] & MASK_LO) << 4)) as i8
                            }
                        })
                    };
                    let l0 = assemble(&ql0[cp], &qh0[cp], false);
                    let l1 = assemble(&ql1[cp], &qh1[cp], false);
                    let h0 = assemble(&ql0[cp], &qh0[cp], true);
                    let h1 = assemble(&ql1[cp], &qh1[cp], true);
                    let mut sb_acc_l = [0i32; 4];
                    sb_acc_l = vdot4(sb_acc_l, &l0, &q8_l0);
                    sb_acc_l = vdot4(sb_acc_l, &l1, &q8_l1);
                    let mut sb_acc_h = [0i32; 4];
                    sb_acc_h = vdot4(sb_acc_h, &h0, &q8_h0);
                    sb_acc_h = vdot4(sb_acc_h, &h1, &q8_h1);
                    let sum_l = [sb_acc_l[0] + sb_acc_l[1], sb_acc_l[2] + sb_acc_l[3]];
                    let sum_h = [sb_acc_h[0] + sb_acc_h[1], sb_acc_h[2] + sb_acc_h[3]];
                    let idx_l = half * 8 + sb;
                    let idx_h = idx_l + 4;
                    let sv_l = [
                        i32::from(q6s[idx_l][2 * cp]),
                        i32::from(q6s[idx_l][2 * cp + 1]),
                    ];
                    let sv_h = [
                        i32::from(q6s[idx_h][2 * cp]),
                        i32::from(q6s[idx_h][2 * cp + 1]),
                    ];
                    for j in 0..2 {
                        acc[cp][j] += sum_l[j] * sv_l[j];
                        acc[cp][j] += sum_h[j] * sv_h[j];
                    }
                }
            }
        }
        // bias subtract on the i32 accumulators (col pairs)
        for cp in 0..4usize {
            let bq = cp / 2; // bias[0] = cols 0-3, bias[1] = cols 4-7
            let j0 = (cp % 2) * 2;
            for j in 0..2 {
                acc[cp][j] -= bias[bq][j0 + j];
            }
        }
        // w_01/23/45/67 f32 accumulation
        for cp in 0..4usize {
            let half = cp / 2;
            let j0 = (cp % 2) * 2;
            for j in 0..2 {
                acc_f32[half][j0 + j] += (acc[cp][j] as f32) * sb_scale[half][j0 + j];
            }
        }
    }
    [
        acc_f32[0][0],
        acc_f32[0][1],
        acc_f32[0][2],
        acc_f32[0][3],
        acc_f32[1][0],
        acc_f32[1][1],
        acc_f32[1][2],
        acc_f32[1][3],
    ]
}

/// NEON form of [`gemv_q6_k_8x8_scalar`]: the oracle's SDOT loop, 6-bit
/// unpack, bias product and unfused f32 scale/add in intrinsics. Bit-equal
/// to the scalar mirror.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn gemv_q6_k_8x8_neon(tile: &[u8], q8: &[Q8K]) -> [f32; 8] {
    use core::arch::aarch64::*;
    let nb = q8.len();
    assert_eq!(tile.len(), nb * Q6_KX8_TILE, "gemv q6_K tile size");
    let m4b = vdupq_n_u8(0x0f);
    let mask_lo = vdupq_n_u8(0x03);
    let mask_hi = vdupq_n_u8(0x30);
    let mut acc_f32 = [vdupq_n_f32(0.0); 2];
    for b in 0..nb {
        let t = &tile[b * Q6_KX8_TILE..][..Q6_KX8_TILE];
        let d = f16x8(&t[0..16]);
        let q8d = vdupq_n_f32(q8[b].d);
        let sb_scale = [
            vmulq_f32(vld1q_f32(d.as_ptr()), q8d),
            vmulq_f32(vld1q_f32(d.as_ptr().add(4)), q8d),
        ];
        // q6 scales, sign-extended i8 -> i16
        let mut q6s = [vdupq_n_s16(0); 16];
        for i in 0..16 {
            q6s[i] = vmovl_s8(vld1_s8(t.as_ptr().add(16 + i * 8) as *const i8));
        }
        let mut acc = [vdup_n_s32(0); 4];
        // bias: 16 groups x 8 cols, shifted left 5 at the end
        let mut bias_lo = vdupq_n_s32(0);
        let mut bias_hi = vdupq_n_s32(0);
        for i in (0..16usize).step_by(4) {
            for k in 0..4usize {
                let bsum = vdup_n_s16(q8[b].bsums[i + k]);
                bias_lo = vmlal_s16(bias_lo, vget_low_s16(q6s[i + k]), bsum);
                bias_hi = vmlal_s16(bias_hi, vget_high_s16(q6s[i + k]), bsum);
            }
        }
        bias_lo = vshlq_n_s32(bias_lo, 5);
        bias_hi = vshlq_n_s32(bias_hi, 5);
        for half in 0..2usize {
            let ql_base = 144 + half * 512;
            let qh_base = 1168 + half * 256;
            for sb in 0..4usize {
                let q8l = q8[b].qs.as_ptr().add(half * 128 + sb * 16);
                let q8h = q8l.add(64);
                let q8_l = [
                    vreinterpretq_s8_s64(vld1q_dup_s64(q8l as *const i64)),
                    vreinterpretq_s8_s64(vld1q_dup_s64(q8l.add(8) as *const i64)),
                ];
                let q8_h = [
                    vreinterpretq_s8_s64(vld1q_dup_s64(q8h as *const i64)),
                    vreinterpretq_s8_s64(vld1q_dup_s64(q8h.add(8) as *const i64)),
                ];
                let ql_off = sb * 128;
                let qh_off = ql_off & 255;
                let mut ql0 = [vdupq_n_u8(0); 4];
                let mut ql1 = [vdupq_n_u8(0); 4];
                let mut qh0 = [vdupq_n_u8(0); 4];
                let mut qh1 = [vdupq_n_u8(0); 4];
                for k4 in 0..4usize {
                    ql0[k4] = vld1q_u8(t.as_ptr().add(ql_base + ql_off + 16 * k4));
                    ql1[k4] = vld1q_u8(t.as_ptr().add(ql_base + ql_off + 64 + 16 * k4));
                    qh0[k4] = vld1q_u8(t.as_ptr().add(qh_base + qh_off + 16 * k4));
                    qh1[k4] = vld1q_u8(t.as_ptr().add(qh_base + qh_off + 64 + 16 * k4));
                }
                if sb > 1 {
                    for k4 in 0..4usize {
                        qh0[k4] = vshrq_n_u8(qh0[k4], 2);
                        qh1[k4] = vshrq_n_u8(qh1[k4], 2);
                    }
                }
                let idx_l = half * 8 + sb;
                let idx_h = idx_l + 4;
                for cp in 0..4usize {
                    let l0 = vreinterpretq_s8_u8(vsliq_n_u8::<4>(
                        vandq_u8(ql0[cp], m4b),
                        vandq_u8(qh0[cp], mask_lo),
                    ));
                    let l1 = vreinterpretq_s8_u8(vsliq_n_u8::<4>(
                        vandq_u8(ql1[cp], m4b),
                        vandq_u8(qh1[cp], mask_lo),
                    ));
                    let h0 = vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(ql0[cp], 4),
                        vandq_u8(qh0[cp], mask_hi),
                    ));
                    let h1 = vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(ql1[cp], 4),
                        vandq_u8(qh1[cp], mask_hi),
                    ));
                    let mut sb_l = vdupq_n_s32(0);
                    sb_l = vdotq_s32(sb_l, l0, q8_l[0]);
                    sb_l = vdotq_s32(sb_l, l1, q8_l[1]);
                    let mut sb_h = vdupq_n_s32(0);
                    sb_h = vdotq_s32(sb_h, h0, q8_h[0]);
                    sb_h = vdotq_s32(sb_h, h1, q8_h[1]);
                    let sum_l = vpadd_s32(vget_low_s32(sb_l), vget_high_s32(sb_l));
                    let sum_h = vpadd_s32(vget_low_s32(sb_h), vget_high_s32(sb_h));
                    let scale_l = vld1_s32(
                        [
                            i32::from(t[16 + idx_l * 8 + 2 * cp] as i8),
                            i32::from(t[16 + idx_l * 8 + 2 * cp + 1] as i8),
                        ]
                        .as_ptr(),
                    );
                    let scale_h = vld1_s32(
                        [
                            i32::from(t[16 + idx_h * 8 + 2 * cp] as i8),
                            i32::from(t[16 + idx_h * 8 + 2 * cp + 1] as i8),
                        ]
                        .as_ptr(),
                    );
                    acc[cp] = vmla_s32(acc[cp], sum_l, scale_l);
                    acc[cp] = vmla_s32(acc[cp], sum_h, scale_h);
                }
            }
        }
        // bias subtract on the i32 accumulators (col pairs)
        acc[0] = vsub_s32(acc[0], vget_low_s32(bias_lo));
        acc[1] = vsub_s32(acc[1], vget_high_s32(bias_lo));
        acc[2] = vsub_s32(acc[2], vget_low_s32(bias_hi));
        acc[3] = vsub_s32(acc[3], vget_high_s32(bias_hi));
        // per-column f32 scale, then unfused add into the accumulators
        let w01 = vmul_f32(vcvt_f32_s32(acc[0]), vget_low_f32(sb_scale[0]));
        let w23 = vmul_f32(vcvt_f32_s32(acc[1]), vget_high_f32(sb_scale[0]));
        let w45 = vmul_f32(vcvt_f32_s32(acc[2]), vget_low_f32(sb_scale[1]));
        let w67 = vmul_f32(vcvt_f32_s32(acc[3]), vget_high_f32(sb_scale[1]));
        acc_f32[0] = vaddq_f32(acc_f32[0], vcombine_f32(w01, w23));
        acc_f32[1] = vaddq_f32(acc_f32[1], vcombine_f32(w45, w67));
    }
    let mut out = [0f32; 8];
    vst1q_f32(out.as_mut_ptr(), acc_f32[0]);
    vst1q_f32(out.as_mut_ptr().add(4), acc_f32[1]);
    out
}

/// Mirror of `ggml_gemm_q6_K_8x8_q8_K` (ARM i8mm variant): 4-token group
/// against an 8-row tile.
pub fn gemm_q6_k_8x8(tile: &[u8], mat: &[Q8Kx4]) -> [[f32; 8]; 4] {
    let nb = mat.len();
    assert_eq!(tile.len(), nb * Q6_KX8_TILE, "gemm q6_K tile size");
    const M4B: u8 = 0x0f;
    const MASK_LO: u8 = 0x03;
    const MASK_HI: u8 = 0x30;
    const M32: i8 = 32;
    let mut acc_f32 = [[0f32; 4]; 8];
    for b in 0..nb {
        let t = &tile[b * Q6_KX8_TILE..][..Q6_KX8_TILE];
        let m = &mat[b];
        let mut acc = [[0i32; 4]; 8];
        let mut q6s = [[0i16; 8]; 16];
        for i in 0..16 {
            for j in 0..8 {
                q6s[i][j] = i16::from(t[16 + i * 8 + j] as i8);
            }
        }
        for half in 0..2usize {
            let ql_base = 144 + half * 512;
            let qh_base = 1168 + half * 256;
            for sb in 0..4usize {
                let q8base = half * 512 + sb * 64;
                // q8 rows: l = values in the low 64 of the half, h = high 64
                let q8_l_01: [[i8; 16]; 2] =
                    core::array::from_fn(|i| core::array::from_fn(|k| m.qs[q8base + i * 32 + k]));
                let q8_l_23: [[i8; 16]; 2] = core::array::from_fn(|i| {
                    core::array::from_fn(|k| m.qs[q8base + i * 32 + 16 + k])
                });
                let q8_h_01: [[i8; 16]; 2] = core::array::from_fn(|i| {
                    core::array::from_fn(|k| m.qs[q8base + 256 + i * 32 + k])
                });
                let q8_h_23: [[i8; 16]; 2] = core::array::from_fn(|i| {
                    core::array::from_fn(|k| m.qs[q8base + 256 + i * 32 + 16 + k])
                });
                let ql_off = sb * 128;
                let qh_off = ql_off & 255;
                let mut ql0 = [[0u8; 16]; 4];
                let mut ql1 = [[0u8; 16]; 4];
                let mut qh0 = [[0u8; 16]; 4];
                let mut qh1 = [[0u8; 16]; 4];
                for k4 in 0..4usize {
                    for k in 0..16 {
                        ql0[k4][k] = t[ql_base + ql_off + 16 * k4 + k];
                        ql1[k4][k] = t[ql_base + ql_off + 64 + 16 * k4 + k];
                        qh0[k4][k] = t[qh_base + qh_off + 16 * k4 + k];
                        qh1[k4][k] = t[qh_base + qh_off + 64 + 16 * k4 + k];
                    }
                }
                if sb > 1 {
                    for k4 in 0..4usize {
                        for k in 0..16 {
                            qh0[k4][k] >>= 2;
                            qh1[k4][k] >>= 2;
                        }
                    }
                }
                for cp in 0..4usize {
                    let assemble = |ql: &[u8; 16], qh: &[u8; 16], hi: bool| -> [i8; 16] {
                        core::array::from_fn(|k| {
                            if hi {
                                (((ql[k] >> 4) | (qh[k] & MASK_HI)) as i8).wrapping_sub(M32)
                            } else {
                                (((ql[k] & M4B) | ((qh[k] & MASK_LO) << 4)) as i8).wrapping_sub(M32)
                            }
                        })
                    };
                    let l0 = assemble(&ql0[cp], &qh0[cp], false);
                    let l1 = assemble(&ql1[cp], &qh1[cp], false);
                    let h0 = assemble(&ql0[cp], &qh0[cp], true);
                    let h1 = assemble(&ql1[cp], &qh1[cp], true);
                    let mut s0l = vmmla([0; 4], &l0, &q8_l_01[0]);
                    s0l = vmmla(s0l, &l1, &q8_l_01[1]);
                    let mut s0h = vmmla([0; 4], &h0, &q8_h_01[0]);
                    s0h = vmmla(s0h, &h1, &q8_h_01[1]);
                    let mut s1l = vmmla([0; 4], &l0, &q8_l_23[0]);
                    s1l = vmmla(s1l, &l1, &q8_l_23[1]);
                    let mut s1h = vmmla([0; 4], &h0, &q8_h_23[0]);
                    s1h = vmmla(s1h, &h1, &q8_h_23[1]);
                    let idx_l = half * 8 + sb;
                    let idx_h = idx_l + 4;
                    let sv_l = [
                        i32::from(q6s[idx_l][2 * cp]),
                        i32::from(q6s[idx_l][2 * cp]),
                        i32::from(q6s[idx_l][2 * cp + 1]),
                        i32::from(q6s[idx_l][2 * cp + 1]),
                    ];
                    let sv_h = [
                        i32::from(q6s[idx_h][2 * cp]),
                        i32::from(q6s[idx_h][2 * cp]),
                        i32::from(q6s[idx_h][2 * cp + 1]),
                        i32::from(q6s[idx_h][2 * cp + 1]),
                    ];
                    for j in 0..4 {
                        acc[cp][j] += s0l[j] * sv_l[j];
                        acc[cp][j] += s0h[j] * sv_h[j];
                        acc[cp + 4][j] += s1l[j] * sv_l[j];
                        acc[cp + 4][j] += s1h[j] * sv_h[j];
                    }
                }
            }
        }
        let mut z = [[0i32; 4]; 8];
        for i in 0..8 {
            z[i] = [acc[i][0], acc[i][2], acc[i][1], acc[i][3]];
        }
        let reorder: [[i32; 4]; 8] = [
            [z[0][0], z[0][1], z[1][0], z[1][1]],
            [z[2][0], z[2][1], z[3][0], z[3][1]],
            [z[0][2], z[0][3], z[1][2], z[1][3]],
            [z[2][2], z[2][3], z[3][2], z[3][3]],
            [z[4][0], z[4][1], z[5][0], z[5][1]],
            [z[6][0], z[6][1], z[7][0], z[7][1]],
            [z[4][2], z[4][3], z[5][2], z[5][3]],
            [z[6][2], z[6][3], z[7][2], z[7][3]],
        ];
        let d8 = f16x8(&t[0..16]);
        for i in 0..4usize {
            for j in 0..2usize {
                let q8d = m.d[i];
                let q4d = if j == 0 {
                    [d8[0], d8[1], d8[2], d8[3]]
                } else {
                    [d8[4], d8[5], d8[6], d8[7]]
                };
                for lane in 0..4 {
                    acc_f32[2 * i + j][lane] +=
                        (reorder[2 * i + j][lane] as f32) * (q4d[lane] * q8d);
                }
            }
        }
    }
    let mut out = [[0f32; 8]; 4];
    for row in 0..4 {
        out[row][0..4].copy_from_slice(&acc_f32[2 * row]);
        out[row][4..8].copy_from_slice(&acc_f32[2 * row + 1]);
    }
    out
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic fixture generator (xorshift64) matching the Python that
    /// produced the oracle goldens in `/tmp/opencode/syn-goldens.txt`.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut s = self.0;
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            self.0 = s;
            s
        }
    }

    /// 8 plain q4_K rows (nb superblocks each) with plausible d/dmin.
    pub(super) fn fixture_q4(nb: usize) -> Vec<u8> {
        let mut rng = Rng(0x243F_6A88_85A3_08D3);
        let mut rows = Vec::with_capacity(8 * nb * 144);
        for _ in 0..8 {
            for _ in 0..nb {
                let d = half::f16::to_bits(half::f16::from_f32(
                    0.001 * (1.0 + (rng.next() % 1000) as f32),
                ));
                let dmin = half::f16::to_bits(half::f16::from_f32(
                    0.0001 * (1.0 + (rng.next() % 1000) as f32),
                ));
                rows.extend_from_slice(&d.to_le_bytes());
                rows.extend_from_slice(&dmin.to_le_bytes());
                for _ in 0..12 {
                    rows.push(rng.next() as u8);
                }
                for _ in 0..128 {
                    rows.push(rng.next() as u8);
                }
            }
        }
        rows
    }

    /// 8 plain q6_K rows (nb superblocks each). The python generator drew
    /// q4 rows first, then q6 rows, from ONE stream — replay the q4 draws
    /// here so the streams line up.
    pub(super) fn fixture_q6(nb: usize) -> Vec<u8> {
        let mut rng = Rng(0x243F_6A88_85A3_08D3);
        {
            // replay q4 stream draws (8 rows x nb superblocks x 142 draws)
            let mut burn = Rng(0x243F_6A88_85A3_08D3);
            let _ = std::mem::replace(&mut burn, Rng(0)); // silence unused
            let mut replay = Rng(0x243F_6A88_85A3_08D3);
            for _ in 0..(8 * nb * 142) {
                replay.next();
            }
            // advance the main rng identically
            for _ in 0..(8 * nb * 142) {
                rng.next();
            }
        }
        let mut rows = Vec::with_capacity(8 * nb * 210);
        for _ in 0..8 {
            for _ in 0..nb {
                for _ in 0..128 {
                    rows.push(rng.next() as u8);
                }
                for _ in 0..64 {
                    rows.push(rng.next() as u8);
                }
                for _ in 0..16 {
                    rows.push(rng.next() as u8);
                }
                let d = half::f16::to_bits(half::f16::from_f32(
                    0.001 * (1.0 + (rng.next() % 1000) as f32),
                ));
                rows.extend_from_slice(&d.to_le_bytes());
            }
        }
        rows
    }

    /// The deterministic activations (matches exp-acts.bin).
    pub(super) fn fixture_acts(tokens: usize, cols: usize) -> Vec<Vec<f32>> {
        (0..tokens)
            .map(|t| {
                (0..cols)
                    .map(|j| (((j * 7 + t * 13) % 251) as f32 - 125.5) / 251.0)
                    .collect()
            })
            .collect()
    }

    fn q8_row_quant(x: &[f32]) -> Vec<Q8K> {
        let mut out = Vec::new();
        for blk in x.chunks_exact(QK_K) {
            out.push(crate::q8k::quantize_q8_k(blk).expect("quantize"));
        }
        out
    }

    pub(super) const COLS: usize = 1536;
    pub(super) const NB: usize = COLS / QK_K;

    // Golden bits captured by /tmp/opencode/kq_gold against the oracle's
    // exported ARM kernels on the synthetic fixture above.
    const GEMV_Q4_T0: [u32; 8] = [
        0xc3ff3dc3, 0xc51878ad, 0xc4bb274f, 0x42b665e9, 0xc3c19e63, 0xc4474d47, 0x4426a339,
        0xc51753a4,
    ];
    const GEMV_Q6_T0: [u32; 8] = [
        0xc5ec4e64, 0x44f3dc2b, 0xc6812830, 0x463fd5da, 0x456017bd, 0x41b131c8, 0xc62e1988,
        0xc4dfa076,
    ];
    const GEMM_Q4_G0: [u32; 32] = [
        0xc3ff3dc5, 0xc51878ae, 0xc4bb274f, 0x42b665ec, 0xc3c19e70, 0xc4474d45, 0x4426a339,
        0xc51753a2, 0xc4108ab8, 0xc50bfe15, 0xc48c98bd, 0xc418c9af, 0x44203519, 0xc4069d5a,
        0x44829e7d, 0xc486764c, 0xc444edca, 0xc50376d2, 0x435aa934, 0x410c8640, 0x44ab351d,
        0xc3d9ea8a, 0x43d95d3a, 0xc2ec1ceb, 0xc42bddc5, 0xc4cf006c, 0x441318f8, 0x42aa1366,
        0x4476884d, 0xc4cea07e, 0xc480de57, 0xc38ad20c,
    ];
    const GEMM_Q6_G0: [u32; 32] = [
        0xc5ec4e64, 0x44f3dc2b, 0xc6812830, 0x463fd5da, 0x456017bd, 0x41b131c8, 0xc62e1988,
        0xc4dfa076, 0xc5d39d6d, 0x45b4f306, 0xc670679f, 0x45ec5cd5, 0x407e3b66, 0x461501c5,
        0xc5c7c8fc, 0xc574154a, 0x450364a5, 0x452a1dc2, 0xc61649e3, 0xc3aa4198, 0xc54ea93f,
        0x45b820dd, 0x461d4394, 0xc651a456, 0x460b9d02, 0x46940744, 0xc5d13783, 0xc639b54a,
        0xc578fd37, 0x45988157, 0x44cdcc20, 0xc4e174ba,
    ];
    const GEMM_Q4_G1: [u32; 32] = [
        0xc412f43f, 0xc479ee70, 0x4499a4de, 0x41df929c, 0xc39c4765, 0xc28dd4f8, 0x42e7405a,
        0xc43ea897, 0xc2184c0f, 0xc3dd5140, 0x4502e5f4, 0xc357a08c, 0x43a12600, 0x42c7b0b8,
        0x4509ecce, 0x442bb6b9, 0x441cb5a9, 0xc3b08078, 0x44d05ce4, 0xc40ffd37, 0xc2bb307e,
        0xc3cdd0e5, 0x443f99ec, 0x442eaf86, 0xc1ce9f7e, 0x42c94f0c, 0x45009532, 0xc3f2a8fc,
        0xc4abd9b0, 0x4482b7d7, 0x44a54c7a, 0x4407c1f5,
    ];
    const GEMM_Q6_G1: [u32; 32] = [
        0xc4be021f, 0x46419a9d, 0x4584860f, 0xc698e42f, 0xc60b831c, 0x44f04986, 0xc44c3bc0,
        0x45f7c86e, 0xc5190915, 0x4629178f, 0x4617f888, 0xc6b06f22, 0xc6103883, 0xc3805ed2,
        0x442ea1b0, 0x467aa53e, 0x45412563, 0x464903e6, 0x45fc2fbb, 0xc480b488, 0xc5b97a65,
        0xc4afedc4, 0x45cc46f1, 0x44db34b2, 0x4638f91e, 0x43cdad10, 0x4607325b, 0xc3bb3f28,
        0xc5eba52e, 0x459d6535, 0x46191b57, 0x44047962,
    ];

    #[test]
    fn gemv_matches_oracle_goldens() {
        let q4 = fixture_q4(NB);
        let tile4 = repack_q4_k_8x8(&q4, NB);
        let acts = fixture_acts(8, COLS);
        let q8 = q8_row_quant(&acts[0]);
        let out = gemv_q4_k_8x8(&tile4, &q8);
        for (j, v) in out.iter().enumerate() {
            assert_eq!(
                v.to_bits(),
                GEMV_Q4_T0[j],
                "gemv q4 col {j}: {} vs golden {:08x}",
                v,
                GEMV_Q4_T0[j]
            );
        }
        let q6 = fixture_q6(NB);
        let tile6 = repack_q6_k_8x8(&q6, NB);
        let out = gemv_q6_k_8x8(&tile6, &q8);
        for (j, v) in out.iter().enumerate() {
            assert_eq!(v.to_bits(), GEMV_Q6_T0[j], "gemv q6 col {j}");
        }
    }

    #[test]
    fn gemm_matches_oracle_goldens() {
        let q4 = fixture_q4(NB);
        let tile4 = repack_q4_k_8x8(&q4, NB);
        let acts = fixture_acts(8, COLS);
        let refs: [&[f32]; 4] = [&acts[0], &acts[1], &acts[2], &acts[3]];
        let mats = quantize_mat_q8_k_4x8(&refs);
        let out = gemm_q4_k_8x8(&tile4, &mats);
        for row in 0..4 {
            for col in 0..8 {
                assert_eq!(
                    out[row][col].to_bits(),
                    GEMM_Q4_G0[row * 8 + col],
                    "gemm q4 [{row}][{col}]"
                );
            }
        }
        let q6 = fixture_q6(NB);
        let tile6 = repack_q6_k_8x8(&q6, NB);
        let out = gemm_q6_k_8x8(&tile6, &mats);
        for row in 0..4 {
            for col in 0..8 {
                assert_eq!(
                    out[row][col].to_bits(),
                    GEMM_Q6_G0[row * 8 + col],
                    "gemm q6 [{row}][{col}]"
                );
            }
        }
    }

    /// The NEON gemv forms must be bit-equal to the scalar mirrors (which the
    /// golden tests above pin to the oracle) across block counts, activation
    /// rows, K-pool sizes and degenerate inputs; NEON is also pinned directly
    /// to the embedded oracle bits.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_gemv_bit_equal_scalar() {
        if !crate::q8k::dotprod_available() {
            eprintln!("skipping: host has no DotProd support");
            return;
        }
        let acts = fixture_acts(8, COLS);
        let check = |tile4: &[u8], tile6: &[u8], q8: &[Q8K], tag: &str| {
            let s4 = gemv_q4_k_8x8_scalar(tile4, q8);
            let n4 = unsafe { gemv_q4_k_8x8_neon(tile4, q8) };
            assert_eq!(n4.map(f32::to_bits), s4.map(f32::to_bits), "q4 {tag}");
            let s6 = gemv_q6_k_8x8_scalar(tile6, q8);
            let n6 = unsafe { gemv_q6_k_8x8_neon(tile6, q8) };
            assert_eq!(n6.map(f32::to_bits), s6.map(f32::to_bits), "q6 {tag}");
        };
        // random fixtures over nb = 1..=6, every activation row
        for nb in 1..=NB {
            let tile4 = repack_q4_k_8x8(&fixture_q4(nb), nb);
            let tile6 = repack_q6_k_8x8(&fixture_q6(nb), nb);
            for row in 0..8 {
                let q8 = q8_row_quant(&acts[row][..nb * QK_K]);
                check(&tile4, &tile6, &q8, &format!("nb={nb} row={row}"));
            }
        }
        // K-pool shapes beyond the golden fixture: longer pools (nb = 8, 12)
        // and the same tile reached through an unaligned slice.
        for nb in [8usize, 12] {
            let tile4 = repack_q4_k_8x8(&fixture_q4(nb), nb);
            let tile6 = repack_q6_k_8x8(&fixture_q6(nb), nb);
            let q8 = q8_row_quant(&fixture_acts(1, nb * QK_K)[0]);
            check(&tile4, &tile6, &q8, &format!("pool nb={nb}"));
            let mut buf4 = vec![0u8; tile4.len() + 1];
            buf4[1..].copy_from_slice(&tile4);
            let mut buf6 = vec![0u8; tile6.len() + 1];
            buf6[1..].copy_from_slice(&tile6);
            check(&buf4[1..], &buf6[1..], &q8, &format!("unaligned nb={nb}"));
        }
        // degenerate activations: full i8 sweep, negative and zero scales.
        let q8_sweep: Vec<Q8K> = (0..3)
            .map(|b| Q8K {
                d: if b % 2 == 0 { 0.0039 } else { -0.011 },
                qs: core::array::from_fn(|i| ((i * 37 + b * 11) % 256) as u8 as i8),
                bsums: core::array::from_fn(|j| (j as i16 - 8) * 23),
            })
            .collect();
        check(
            &repack_q4_k_8x8(&fixture_q4(3), 3),
            &repack_q6_k_8x8(&fixture_q6(3), 3),
            &q8_sweep,
            "q8 sweep",
        );
        let q8_zero = vec![
            Q8K {
                d: 0.0,
                qs: [0; QK_K],
                bsums: [0; QK_K / 16],
            };
            2
        ];
        check(
            &repack_q4_k_8x8(&fixture_q4(2), 2),
            &repack_q6_k_8x8(&fixture_q6(2), 2),
            &q8_zero,
            "q8 zero",
        );
        // saturated codes with maximal finite f16 scales.
        let mut t4 = repack_q4_k_8x8(&fixture_q4(2), 2);
        let mut t6 = repack_q6_k_8x8(&fixture_q6(2), 2);
        for sb in 0..2 {
            for r in 0..8 {
                t4[sb * Q4_KX8_TILE + 2 * r..][..2].copy_from_slice(&0x7bffu16.to_le_bytes());
                t4[sb * Q4_KX8_TILE + 16 + 2 * r..][..2].copy_from_slice(&0x7bffu16.to_le_bytes());
                t6[sb * Q6_KX8_TILE + 2 * r..][..2].copy_from_slice(&0x7bffu16.to_le_bytes());
            }
            for q in &mut t4[sb * Q4_KX8_TILE + 128..][..1024] {
                *q = 0xff;
            }
            for q in &mut t6[sb * Q6_KX8_TILE + 144..][..1536] {
                *q = 0xff;
            }
        }
        check(&t4, &t6, &q8_sweep[..2], "saturated");
        // pin NEON to the embedded oracle goldens directly.
        let q8 = q8_row_quant(&acts[0]);
        let n4 = unsafe { gemv_q4_k_8x8_neon(&repack_q4_k_8x8(&fixture_q4(NB), NB), &q8) };
        assert_eq!(n4.map(f32::to_bits), GEMV_Q4_T0, "q4 neon vs oracle");
        let n6 = unsafe { gemv_q6_k_8x8_neon(&repack_q6_k_8x8(&fixture_q6(NB), NB), &q8) };
        assert_eq!(n6.map(f32::to_bits), GEMV_Q6_T0, "q6 neon vs oracle");
    }

    #[test]
    fn gemm_matches_oracle_goldens_group1() {
        let q4 = fixture_q4(NB);
        let tile4 = repack_q4_k_8x8(&q4, NB);
        let acts = fixture_acts(8, COLS);
        let refs: [&[f32]; 4] = [&acts[4], &acts[5], &acts[6], &acts[7]];
        let mats = quantize_mat_q8_k_4x8(&refs);
        let out = gemm_q4_k_8x8(&tile4, &mats);
        for row in 0..4 {
            for col in 0..8 {
                assert_eq!(
                    out[row][col].to_bits(),
                    GEMM_Q4_G1[row * 8 + col],
                    "gemm q4 g1 [{row}][{col}]"
                );
            }
        }
        let q6 = fixture_q6(NB);
        let tile6 = repack_q6_k_8x8(&q6, NB);
        let out = gemm_q6_k_8x8(&tile6, &mats);
        for row in 0..4 {
            for col in 0..8 {
                assert_eq!(
                    out[row][col].to_bits(),
                    GEMM_Q6_G1[row * 8 + col],
                    "gemm q6 g1 [{row}][{col}]"
                );
            }
        }
    }
}

#[cfg(test)]
mod fixture_check {
    use super::tests::{NB, fixture_q4, fixture_q6};
    #[test]
    fn fixtures_match_python_bytes() {
        let q4 = fixture_q4(NB);
        // first 32 bytes of syn-gate-plain8.bin (python xorshift fixture)
        let expect: [u8; 32] = [
            0x44, 0x33, 0x45, 0x1f, 0x53, 0x1d, 0x63, 0x8f, 0x5c, 0x9c, 0x21, 0x65, 0x51, 0x3b,
            0x47, 0x97, 0xf6, 0x4f, 0xe7, 0xfa, 0x37, 0xf5, 0x76, 0xe0, 0x75, 0x6d, 0xd5, 0xaa,
            0xa3, 0x0a, 0x2e, 0xbc,
        ];
        assert_eq!(&q4[..32], &expect[..], "q4 fixture diverges from python");
    }
}

#[cfg(test)]
mod repack_check {
    use super::tests::{NB, fixture_q4, fixture_q6};
    use super::*;

    /// Reference tiles produced by the python mirror of the ggml K-quant repack.
    const SYN_GATE_TILE: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/kq_tile/syn-gate-tile.bin"
    ));
    const SYN_DOWN_TILE: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/kq_tile/syn-down-tile.bin"
    ));

    #[test]
    fn repack_matches_python_bytes() {
        let tile = repack_q4_k_8x8(&fixture_q4(NB), NB);
        let expect = SYN_GATE_TILE;
        assert_eq!(tile.len(), expect.len());
        let bad = tile.iter().zip(expect).filter(|(a, b)| a != b).count();
        assert_eq!(bad, 0, "q4 repack differs from python tile in {bad} bytes");
        let tile6 = repack_q6_k_8x8(&fixture_q6(NB), NB);
        let expect6 = SYN_DOWN_TILE;
        let bad6 = tile6.iter().zip(expect6).filter(|(a, b)| a != b).count();
        assert_eq!(bad6, 0, "q6 repack differs in {bad6} bytes");
    }
}

#[cfg(test)]
mod q6fixture_check {
    use super::tests::{NB, fixture_q6};

    /// Reference plain q6_K bytes produced by the python mirror.
    const SYN_DOWN_PLAIN8: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/kq_tile/syn-down-plain8.bin"
    ));

    #[test]
    fn q6_fixture_matches_python() {
        let f = fixture_q6(NB);
        let expect = SYN_DOWN_PLAIN8;
        println!(
            "first 32 rust: {}",
            f[..32]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
        println!(
            "first 32 py  : {}",
            expect[..32]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
        let bad = f.iter().zip(expect).filter(|(a, b)| a != b).count();
        println!("mismatched bytes: {bad} / {}", expect.len());
        assert_eq!(bad, 0);
    }
}

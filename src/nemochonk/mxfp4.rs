//! HF-layout MXFP4 (F6 owner): E2M1 values packed two per U8, a separate U8
//! E8M0 scale per 32 inputs, decoded and repacked into the GPU MXFP4 layout of
//! [`crate::quant`] (`w0` nibbles, `w1` scale bytes).
//!
//! The checkpoint stores routed experts as `w [R, K/2]` + `s [R, K/32]`; the
//! kernels read GGML-style blocks, where byte `i` holds element `i` in the low
//! nibble and element `i + 16` in the high nibble. The numeric contract is
//! `docs/kernel-specs.md` §7.1.

use anyhow::{Result, ensure};

use super::Mxfp4Op;

/// E2M1 code -> value: three magnitude bits `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` and
/// bit 3 as the sign, so code 8 is `-0`.
const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// E8M0 scale byte -> `2^(e - 127)`. `e == 0` is `2^-127`, a subnormal and the
/// legal encoding of zero; `e == 255` is NaN per OCP MX, not `2^128`.
pub const fn e8m0_to_f32(e: u8) -> f32 {
    match e {
        // 2^-127 = 0.5 * 2^-126, i.e. the subnormal with mantissa 0x400000.
        0 => f32::from_bits(0x0040_0000),
        0xFF => f32::NAN,
        _ => f32::from_bits((e as u32) << 23),
    }
}

/// `0.5 * e8m0_to_f32(e)`: exactly representable (a power of two, or the
/// subnormal 2^-128 / NaN), so `E8M0_HALF[e] * d` rounds exactly like the
/// reference `0.5 * e8m0_to_f32(e) * d`.
const E8M0_HALF: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut e = 0;
    while e < 256 {
        t[e] = 0.5 * e8m0_to_f32(e as u8);
        e += 1;
    }
    t
};

/// Element `j` of a packed row: the low nibble of byte `j / 2` for even `j`, the
/// high nibble for odd `j`.
fn nibble(row: &[u8], j: usize) -> u8 {
    let byte = row[j >> 1];
    if j & 1 == 0 { byte & 0xF } else { byte >> 4 }
}

/// Panics unless `w` is `[rows, cols/2]`, `s` is `[rows, cols/32]` and `cols` is a
/// multiple of the MX group size.
fn check_shape(w: &[u8], s: &[u8], rows: usize, cols: usize) {
    assert!(
        cols.is_multiple_of(32),
        "nemochonk: MXFP4 columns {cols} are not a multiple of 32"
    );
    assert_eq!(
        w.len(),
        rows * cols / 2,
        "nemochonk: MXFP4 weight bytes {} != {rows}x{cols}/2",
        w.len()
    );
    assert_eq!(
        s.len(),
        rows * cols / 32,
        "nemochonk: MXFP4 scale bytes {} != {rows}x{cols}/32",
        s.len()
    );
}

/// Decodes `[rows, cols]` HF-layout MXFP4 weights to f32, row-major.
pub fn dequant_mxfp4_hf(w: &[u8], s: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    check_shape(w, s, rows, cols);
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let wr = &w[r * cols / 2..][..cols / 2];
        let sr = &s[r * cols / 32..][..cols / 32];
        for (j, o) in out[r * cols..][..cols].iter_mut().enumerate() {
            *o = E2M1[nibble(wr, j) as usize] * e8m0_to_f32(sr[j >> 5]);
        }
    }
    out
}

/// One MXFP4 row dot in the §7.1 reference order: one f32 accumulator, ascending
/// `j`, each product `wq[r, j] * x[j]` with `wq` the dequantized weight.
pub fn mxfp4_hf_dot(w: &[u8], s: &[u8], x: &[f32]) -> f32 {
    check_shape(w, s, 1, x.len());
    let mut acc = 0.0f32;
    for (block, &scale_byte) in s.iter().enumerate() {
        let scale = e8m0_to_f32(scale_byte);
        let bytes = &w[block * 16..][..16];
        let xs = &x[block * 32..][..32];
        for (i, &byte) in bytes.iter().enumerate() {
            // Ascending j: low nibble (j = 2i) then high nibble (j = 2i + 1).
            acc += E2M1[(byte & 0xF) as usize] * scale * xs[2 * i];
            acc += E2M1[(byte >> 4) as usize] * scale * xs[2 * i + 1];
        }
    }
    acc
}

/// E2M1 code -> integer value; the true value is half of it
/// (`{0, 1, 2, 3, 4, 6, 8, 12}` magnitudes, bit 3 the sign).
pub const E2M1_INT: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Whether the routed experts dot against a Q8-quantized activation
/// (`NEMO_EXPERT_Q8=1`): the MXFP4 weight codes become int8 and the 32-value
/// block dot is an integer product, with the block scale applied in f32.
pub fn expert_q8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NEMO_EXPERT_Q8").as_deref() == Ok("1"))
}

/// Four MXFP4 row dots against one Q8-quantized activation: per 32-value
/// block an exact integer dot of the weight codes with the Q8 codes, then
/// `acc += idot as f32 * (0.5 * w_scale * x_scale)` in ascending block order.
pub fn mxfp4_q8_dot4(w: &[u8], s: &[u8], qs: &[i8], ds: &[f32], cols: usize) -> [f32; 4] {
    assert!(
        cols.is_multiple_of(32),
        "nemochonk: MXFP4 columns {cols} are not a multiple of 32"
    );
    assert!(w.len() >= 2 * cols, "nemochonk: MXFP4 rows too short");
    assert!(s.len() >= cols / 8, "nemochonk: MXFP4 scales too short");
    assert!(qs.len() >= cols && ds.len() >= cols / 32);
    #[cfg(target_arch = "aarch64")]
    {
        if crate::q8k::dotprod_available() {
            // SAFETY: dotprod was detected and the bounds were checked above.
            return unsafe { mxfp4_q8_dot4_vdot(w, s, qs, ds, cols) };
        }
    }
    mxfp4_q8_dot4_scalar(w, s, qs, ds, cols)
}

/// Four MXFP4 row dots for up to four Q8-quantized activations at once: the
/// weight bytes are loaded and decoded once per block and reused by every
/// token, which is the instruction-bound part of the expert dots. Each
/// `(token, row)` keeps its own ascending-block f32 chain, so every output is
/// bit-identical to [`mxfp4_q8_dot4`].
pub fn mxfp4_q8_dot4_quad(
    w: &[u8],
    s: &[u8],
    qs: [&[i8]; 4],
    ds: [&[f32]; 4],
    cols: usize,
) -> [[f32; 4]; 4] {
    assert!(
        cols.is_multiple_of(32),
        "nemochonk: MXFP4 columns {cols} are not a multiple of 32"
    );
    let (wb, sb) = (cols / 2, cols / 32);
    assert!(w.len() >= 4 * wb, "nemochonk: MXFP4 rows too short");
    assert!(s.len() >= 4 * sb, "nemochonk: MXFP4 scales too short");
    for t in 0..4 {
        assert!(qs[t].len() >= cols && ds[t].len() >= sb);
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::q8k::dotprod_available() {
            // SAFETY: dotprod was detected and the bounds were checked above.
            return unsafe { mxfp4_q8_dot4_quad_vdot(w, s, qs, ds, cols) };
        }
    }
    std::array::from_fn(|t| mxfp4_q8_dot4(w, s, qs[t], ds[t], cols))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn mxfp4_q8_dot4_quad_vdot(
    w: &[u8],
    s: &[u8],
    qs: [&[i8]; 4],
    ds: [&[f32]; 4],
    cols: usize,
) -> [[f32; 4]; 4] {
    use std::arch::aarch64::*;
    let wb = cols / 2;
    let sb = cols / 32;
    let table = vld1q_u8(E2M1_INT.as_ptr() as *const u8);
    let mask = vdupq_n_u8(0xF);
    let zero = vdupq_n_s32(0);
    let mut acc = [vdupq_n_f32(0.0); 4];
    for b in 0..sb {
        // Activation streams deinterleaved once per token and block.
        let mut qe = [vdupq_n_s8(0); 4];
        let mut qo = [vdupq_n_s8(0); 4];
        for (t, qst) in qs.iter().enumerate() {
            let q0 = vld1q_s8(qst.as_ptr().add(b * 32));
            let q1 = vld1q_s8(qst.as_ptr().add(b * 32 + 16));
            qe[t] = vuzp1q_s8(q0, q1);
            qo[t] = vuzp2q_s8(q0, q1);
        }
        // Weight bytes: one load, one nibble split, shared by the four tokens.
        let mut lo = [vdupq_n_s8(0); 4];
        let mut hi = [vdupq_n_s8(0); 4];
        for r in 0..4 {
            let bytes = vld1q_u8(w.as_ptr().add(r * wb + b * 16));
            lo[r] = vreinterpretq_s8_u8(vqtbl1q_u8(table, vandq_u8(bytes, mask)));
            hi[r] = vreinterpretq_s8_u8(vqtbl1q_u8(table, vshrq_n_u8::<4>(bytes)));
        }
        for t in 0..4 {
            let d = *ds[t].get_unchecked(b);
            let e: [f32; 4] = std::array::from_fn(|r| {
                *E8M0_HALF.get_unchecked(*s.get_unchecked(r * sb + b) as usize) * d
            });
            let v0 = vdotq_s32(zero, lo[0], qe[t]);
            let v1 = vdotq_s32(zero, lo[1], qe[t]);
            let v2 = vdotq_s32(zero, lo[2], qe[t]);
            let v3 = vdotq_s32(zero, lo[3], qe[t]);
            let v0 = vdotq_s32(v0, hi[0], qo[t]);
            let v1 = vdotq_s32(v1, hi[1], qo[t]);
            let v2 = vdotq_s32(v2, hi[2], qo[t]);
            let v3 = vdotq_s32(v3, hi[3], qo[t]);
            let idot = vpaddq_s32(vpaddq_s32(v0, v1), vpaddq_s32(v2, v3));
            acc[t] = vaddq_f32(
                acc[t],
                vmulq_f32(vcvtq_f32_s32(idot), vld1q_f32(e.as_ptr())),
            );
        }
    }
    let mut out = [[0.0f32; 4]; 4];
    for t in 0..4 {
        vst1q_f32(out[t].as_mut_ptr(), acc[t]);
    }
    out
}

fn mxfp4_q8_dot4_scalar(w: &[u8], s: &[u8], qs: &[i8], ds: &[f32], cols: usize) -> [f32; 4] {
    let wb = cols / 2;
    let sb = cols / 32;
    let mut acc = [0.0f32; 4];
    for b in 0..sb {
        let mut idot = [0i32; 4];
        for j in 0..32 {
            let q = qs[b * 32 + j] as i32;
            let byte_i = b * 16 + j / 2;
            for (r, id) in idot.iter_mut().enumerate() {
                let byte = w[r * wb + byte_i];
                let code = if j % 2 == 0 { byte & 0xF } else { byte >> 4 };
                *id += E2M1_INT[code as usize] as i32 * q;
            }
        }
        for (r, id) in idot.iter().enumerate() {
            let scale = 0.5 * e8m0_to_f32(s[r * sb + b]) * ds[b];
            acc[r] += *id as f32 * scale;
        }
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn mxfp4_q8_dot4_vdot(w: &[u8], s: &[u8], qs: &[i8], ds: &[f32], cols: usize) -> [f32; 4] {
    use std::arch::aarch64::*;
    let wb = cols / 2;
    let sb = cols / 32;
    let table = vld1q_u8(E2M1_INT.as_ptr() as *const u8);
    let mask = vdupq_n_u8(0xF);
    let zero = vdupq_n_s32(0);
    // One f32 accumulator per row, as four lanes: lane `r` is updated once per
    // block in ascending block order, so it is bit-identical to the scalar
    // reference's per-row chain.
    let mut acc = vdupq_n_f32(0.0);
    for b in 0..sb {
        let q0 = vld1q_s8(qs.as_ptr().add(b * 32));
        let q1 = vld1q_s8(qs.as_ptr().add(b * 32 + 16));
        // The low/high nibble streams are the even/odd elements, so the
        // activation is deinterleaved once per block instead of zipping every
        // row's decode.
        let qe = vuzp1q_s8(q0, q1);
        let qo = vuzp2q_s8(q0, q1);
        let d = *ds.get_unchecked(b);
        let e0 = *E8M0_HALF.get_unchecked(*s.get_unchecked(b) as usize) * d;
        let e1 = *E8M0_HALF.get_unchecked(*s.get_unchecked(sb + b) as usize) * d;
        let e2 = *E8M0_HALF.get_unchecked(*s.get_unchecked(2 * sb + b) as usize) * d;
        let e3 = *E8M0_HALF.get_unchecked(*s.get_unchecked(3 * sb + b) as usize) * d;

        let dec = |px: *const u8| {
            let bytes = vld1q_u8(px);
            let lo = vreinterpretq_s8_u8(vqtbl1q_u8(table, vandq_u8(bytes, mask)));
            let hi = vreinterpretq_s8_u8(vqtbl1q_u8(table, vshrq_n_u8::<4>(bytes)));
            vdotq_s32(vdotq_s32(zero, lo, qe), hi, qo)
        };
        let v0 = dec(w.as_ptr().add(b * 16));
        let v1 = dec(w.as_ptr().add(wb + b * 16));
        let v2 = dec(w.as_ptr().add(2 * wb + b * 16));
        let v3 = dec(w.as_ptr().add(3 * wb + b * 16));
        let idot = vpaddq_s32(vpaddq_s32(v0, v1), vpaddq_s32(v2, v3));
        let scale = vld1q_f32([e0, e1, e2, e3].as_ptr());
        acc = vaddq_f32(acc, vmulq_f32(vcvtq_f32_s32(idot), scale));
    }
    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), acc);
    out
}

/// Four independent MXFP4 row dots interleaved, one accumulator chain per row.
/// Each row is exactly [`mxfp4_hf_dot`]; only the scheduling changes.
pub fn mxfp4_hf_dot4(w: [&[u8]; 4], s: [&[u8]; 4], x: &[f32]) -> [f32; 4] {
    let cols = x.len();
    for r in 0..4 {
        check_shape(w[r], s[r], 1, cols);
    }
    let mut acc = [0.0f32; 4];
    for block in 0..cols / 32 {
        let sc = [
            e8m0_to_f32(s[0][block]),
            e8m0_to_f32(s[1][block]),
            e8m0_to_f32(s[2][block]),
            e8m0_to_f32(s[3][block]),
        ];
        let xs = &x[block * 32..][..32];
        for i in 0..16 {
            let (b0, b1, b2, b3) = (
                w[0][block * 16 + i],
                w[1][block * 16 + i],
                w[2][block * 16 + i],
                w[3][block * 16 + i],
            );
            let (x0, x1) = (xs[2 * i], xs[2 * i + 1]);
            acc[0] += E2M1[(b0 & 0xF) as usize] * sc[0] * x0;
            acc[1] += E2M1[(b1 & 0xF) as usize] * sc[1] * x0;
            acc[2] += E2M1[(b2 & 0xF) as usize] * sc[2] * x0;
            acc[3] += E2M1[(b3 & 0xF) as usize] * sc[3] * x0;
            acc[0] += E2M1[(b0 >> 4) as usize] * sc[0] * x1;
            acc[1] += E2M1[(b1 >> 4) as usize] * sc[1] * x1;
            acc[2] += E2M1[(b2 >> 4) as usize] * sc[2] * x1;
            acc[3] += E2M1[(b3 >> 4) as usize] * sc[3] * x1;
        }
    }
    acc
}

/// Number of E8M0 scale bytes equal to 0 (`2^-127`): legal per OCP MX, but the
/// spec requires callers to report it.
pub fn count_zero_scales(s: &[u8]) -> usize {
    s.iter().filter(|&&e| e == 0).count()
}

/// An HF-layout MXFP4 tensor repacked into the GPU layout of [`crate::quant`].
///
/// `w0` packs the nibbles in GGML block order (byte `i` = element `i` low,
/// element `i + 16` high) and `w1` packs the E8M0 scale bytes four per word,
/// exactly what [`crate::quant::repack`] produces for an equivalent GGML tensor.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Packed {
    pub w0: Vec<u32>,
    pub w1: Vec<u32>,
}

/// Repacks `[rows, cols]` HF-layout MXFP4 weights into the GPU MXFP4 layout.
pub fn pack_mxfp4_hf_to_gpu(w: &[u8], s: &[u8], rows: usize, cols: usize) -> Packed {
    check_shape(w, s, rows, cols);
    let nblocks = rows * cols / 32;
    let mut w0 = vec![0u32; nblocks * 4];
    let mut w1 = vec![0u32; nblocks.div_ceil(4)];
    let w0b: &mut [u8] = bytemuck::cast_slice_mut(&mut w0);
    let w1b: &mut [u8] = bytemuck::cast_slice_mut(&mut w1);
    let blocks_per_row = cols / 32;
    for (block, (dst, scale)) in w0b.chunks_exact_mut(16).zip(w1b.iter_mut()).enumerate() {
        let (r, b) = (block / blocks_per_row, block % blocks_per_row);
        let src = &w[r * cols / 2 + b * 16..][..16];
        for i in 0..8 {
            // Element i goes to the low nibble, element i + 16 to the high one.
            dst[2 * i] = (src[i] & 0xF) | ((src[8 + i] & 0xF) << 4);
            dst[2 * i + 1] = (src[i] >> 4) | (src[8 + i] & 0xF0);
        }
        *scale = s[r * blocks_per_row + b];
    }
    Packed { w0, w1 }
}

/// Converts GGML `block_mxfp4` rows into the HF layout used by [`Mxfp4Tensor`].
///
/// A GGML block is `[E8M0 scale, 16 nibble bytes]` with byte `i` holding
/// element `i` in the low nibble and element `i + 16` in the high one; the HF
/// layout packs even elements low and odd elements high, with the scales in a
/// separate array. `src` is `rows` rows of `cols` values, `cols` a multiple of
/// 32, in GGML block order.
pub fn unpack_ggml_mxfp4(src: &[u8], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    assert!(
        cols.is_multiple_of(32),
        "nemochonk: MXFP4 columns {cols} are not a multiple of 32"
    );
    let blocks_per_row = cols / 32;
    assert_eq!(
        src.len(),
        rows * blocks_per_row * 17,
        "nemochonk: MXFP4 GGML bytes {} != {rows}x{cols}/32 blocks",
        src.len()
    );
    let mut w = vec![0u8; rows * cols / 2];
    let mut s = vec![0u8; rows * blocks_per_row];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let block = &src[(r * blocks_per_row + b) * 17..][..17];
            s[r * blocks_per_row + b] = block[0];
            let q = &block[1..];
            let dst = &mut w[r * cols / 2 + b * 16..][..16];
            for t in 0..8 {
                dst[t] = (q[2 * t] & 0xF) | ((q[2 * t + 1] & 0xF) << 4);
                dst[t + 8] = (q[2 * t] >> 4) | (q[2 * t + 1] & 0xF0);
            }
        }
    }
    (w, s)
}

/// An MXFP4-quantized weight matrix `[rows, cols]` in HF layout, usable as a
/// [`Mxfp4Op`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Mxfp4Tensor {
    rows: usize,
    cols: usize,
    w: Vec<u8>,
    s: Vec<u8>,
}

impl Mxfp4Tensor {
    /// Validates the HF layout: `w` is `[rows, cols/2]`, `s` is `[rows, cols/32]`.
    pub fn new(rows: usize, cols: usize, w: Vec<u8>, s: Vec<u8>) -> Result<Self> {
        ensure!(
            cols.is_multiple_of(32),
            "nemochonk: MXFP4 columns {cols} are not a multiple of 32"
        );
        ensure!(
            w.len() == rows * cols / 2,
            "nemochonk: MXFP4 weight bytes {} != {rows}x{cols}/2",
            w.len()
        );
        ensure!(
            s.len() == rows * cols / 32,
            "nemochonk: MXFP4 scale bytes {} != {rows}x{cols}/32",
            s.len()
        );
        Ok(Self { rows, cols, w, s })
    }

    pub fn weights(&self) -> &[u8] {
        &self.w
    }

    pub fn scales(&self) -> &[u8] {
        &self.s
    }

    /// The whole tensor dequantized to f32, row-major.
    pub fn dequant(&self) -> Vec<f32> {
        dequant_mxfp4_hf(&self.w, &self.s, self.rows, self.cols)
    }

    /// The tensor repacked into the GPU MXFP4 layout.
    pub fn pack_gpu(&self) -> Packed {
        pack_mxfp4_hf_to_gpu(&self.w, &self.s, self.rows, self.cols)
    }
}

impl Mxfp4Op for Mxfp4Tensor {
    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    fn dot(&self, row: usize, x: &[f32]) -> Result<f32> {
        ensure!(
            row < self.rows,
            "nemochonk: MXFP4 row {row} out of range {}",
            self.rows
        );
        ensure!(
            x.len() == self.cols,
            "nemochonk: MXFP4 input has {} values, expected {}",
            x.len(),
            self.cols
        );
        Ok(mxfp4_hf_dot(
            &self.w[row * self.cols / 2..][..self.cols / 2],
            &self.s[row * self.cols / 32..][..self.cols / 32],
            x,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{self, GgmlType, fmt};

    /// Deterministic byte source (no rand dependency).
    fn lcg(state: &mut u64) -> u8 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) as u8
    }

    fn random_weights(rows: usize, cols: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
        let mut st = seed;
        let w = (0..rows * cols / 2).map(|_| lcg(&mut st)).collect();
        // Normal-range E8M0 exponents so every scale is a finite power of two.
        let s = (0..rows * cols / 32)
            .map(|_| 100 + (lcg(&mut st) % 60))
            .collect();
        (w, s)
    }

    fn row_w(w: &[u8], cols: usize, r: usize) -> &[u8] {
        &w[r * cols / 2..][..cols / 2]
    }

    fn row_s<'a>(s: &'a [u8], cols: usize, r: usize) -> &'a [u8] {
        &s[r * cols / 32..][..cols / 32]
    }

    /// The same logical values in GGML `block_mxfp4` order: `[E8M0, 16 bytes]`
    /// with byte `i` holding element `i` low and element `i + 16` high.
    fn ggml_bytes(w: &[u8], s: &[u8], rows: usize, cols: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * cols / 32 * 17);
        for r in 0..rows {
            for b in 0..cols / 32 {
                out.push(row_s(s, cols, r)[b]);
                for i in 0..16 {
                    let lo = nibble(row_w(w, cols, r), b * 32 + i);
                    let hi = nibble(row_w(w, cols, r), b * 32 + i + 16);
                    out.push(lo | (hi << 4));
                }
            }
        }
        out
    }

    /// Inverse of `pack_mxfp4_hf_to_gpu`: recovers the HF nibble order and scales.
    fn hf_from_gpu(p: &Packed, rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
        let w0b: &[u8] = bytemuck::cast_slice(&p.w0);
        let w1b: &[u8] = bytemuck::cast_slice(&p.w1);
        let mut w = vec![0u8; rows * cols / 2];
        let mut s = vec![0u8; rows * cols / 32];
        for r in 0..rows {
            for b in 0..cols / 32 {
                let gb = r * (cols / 32) + b;
                let dst = &mut w[r * cols / 2 + b * 16..][..16];
                for i in 0..16 {
                    let byte = w0b[gb * 16 + i];
                    dst[i / 2] |= (byte & 0xF) << (4 * (i & 1));
                    dst[8 + i / 2] |= (byte >> 4) << (4 * (i & 1));
                }
                s[gb] = w1b[gb];
            }
        }
        (w, s)
    }

    /// Zero mantissa (normal) or a single mantissa bit (subnormal).
    fn is_power_of_two(v: f32) -> bool {
        let bits = v.to_bits();
        v > 0.0 && (bits & 0x7F_FFFF == 0 || bits.count_ones() == 1)
    }

    #[test]
    fn e2m1_codes_decode_to_the_table() {
        // 32 values, scale 1.0: codes 0..=15 twice.
        let mut w = vec![0u8; 16];
        for (i, byte) in w.iter_mut().enumerate() {
            *byte = (2 * i as u8 % 16) | (((2 * i as u8 + 1) % 16) << 4);
        }
        let out = dequant_mxfp4_hf(&w, &[127], 1, 32);
        let table = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for (j, v) in out.iter().enumerate() {
            assert_eq!(*v, table[j % 16], "element {j}");
        }
        // Code 8 is -0 and must compare equal to 0.
        assert_eq!(out[8], 0.0);
        assert!(out[8].is_sign_negative());
    }

    #[test]
    fn e8m0_scales_are_powers_of_two() {
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(126), 0.5);
        assert_eq!(e8m0_to_f32(0), 2f32.powi(-127));
        assert!(e8m0_to_f32(0).is_subnormal());
        // OCP MX reserves 0xFF for NaN; it is not 2^128.
        assert!(e8m0_to_f32(0xFF).is_nan());
        for e in 0..=254u8 {
            let v = e8m0_to_f32(e);
            assert!(v > 0.0 && v.is_finite(), "e {e}: {v}");
            assert!(is_power_of_two(v), "e {e}: {v} is not a power of two");
            assert_eq!(v, 2f32.powi(e as i32 - 127), "e {e}");
        }
    }

    #[test]
    fn nan_scale_propagates_and_is_not_a_zero_scale() {
        // Two rows of 64: row 1 has a 0xFF scale over its second group.
        let w = vec![0x11u8; 64];
        let s = [127u8, 127, 0xFF, 127];
        assert_eq!(count_zero_scales(&s), 0);

        let out = dequant_mxfp4_hf(&w, &s, 2, 64);
        assert!(out[..64].iter().all(|&v| v == 0.5));
        assert!(out[64..96].iter().all(|v| v.is_nan()));
        assert!(out[96..].iter().all(|&v| v == 0.5));

        let x = vec![1.0f32; 64];
        let t = Mxfp4Tensor::new(2, 64, w, s.to_vec()).unwrap();
        assert!((t.dot(0, &x).unwrap() - 32.0).abs() < 1e-6);
        assert!(t.dot(1, &x).unwrap().is_nan());
        let mut y = vec![0f32; 2];
        t.matvec(&x, &mut y).unwrap();
        assert_eq!((y[0], y[1].is_nan()), (32.0, true));
    }

    #[test]
    fn one_scale_covers_each_group_of_32() {
        // 2 rows x 64 cols, all codes 1 (element even) / 2 (element odd) = 0.5 / 1.
        let w = vec![0x21u8; 64];
        let s = [127u8, 128, 126, 129];
        let out = dequant_mxfp4_hf(&w, &s, 2, 64);
        for r in 0..2 {
            for j in 0..64 {
                let want =
                    if j % 2 == 0 { 0.5 } else { 1.0 } * 2f32.powi(s[r * 2 + j / 32] as i32 - 127);
                assert_eq!(out[r * 64 + j], want, "row {r} element {j}");
            }
        }
        // The group boundary flips the scale exactly at j = 32.
        assert_eq!((out[0], out[31]), (0.5, 1.0));
        assert_eq!((out[32], out[33]), (1.0, 2.0));
    }

    #[test]
    fn ggml_blocks_unpack_back_to_hf() {
        let (rows, cols) = (4, 128);
        let (w, s) = random_weights(rows, cols, 17);
        let ggml = ggml_bytes(&w, &s, rows, cols);
        let (w2, s2) = unpack_ggml_mxfp4(&ggml, rows, cols);
        assert_eq!(w2, w);
        assert_eq!(s2, s);
        // Same logical values as the GGML reference dequant.
        let mut ggml_out = vec![0f32; rows * cols];
        quant::dequant(GgmlType::Mxfp4, &ggml, &mut ggml_out).unwrap();
        assert_eq!(ggml_out, dequant_mxfp4_hf(&w2, &s2, rows, cols));
    }

    #[test]
    fn pack_round_trips_bit_exactly() {
        let (rows, cols) = (4, 128);
        let (w, s) = random_weights(rows, cols, 11);
        let packed = pack_mxfp4_hf_to_gpu(&w, &s, rows, cols);
        assert_eq!(packed.w0.len(), rows * cols / 8);
        assert_eq!(packed.w1.len(), (rows * cols / 32).div_ceil(4));
        let (w2, s2) = hf_from_gpu(&packed, rows, cols);
        assert_eq!(w2, w);
        assert_eq!(s2, s);
    }

    #[test]
    fn packed_layout_matches_the_ggml_gpu_repack() {
        let (rows, cols) = (5, 96);
        let (w, s) = random_weights(rows, cols, 23);
        let ggml = ggml_bytes(&w, &s, rows, cols);
        let repacked = quant::repack(GgmlType::Mxfp4, &ggml);
        assert_eq!(repacked.fmt, fmt::MXFP4);
        let packed = pack_mxfp4_hf_to_gpu(&w, &s, rows, cols);
        assert_eq!(packed.w0, repacked.w0);
        assert_eq!(packed.w1, repacked.w1);
    }

    /// Nibble-order probe against ggml's `dequantize_row_mxfp4` (llama.cpp
    /// `ggml/src/ggml-quants.c`: byte `j` low nibble is element `j`, high nibble
    /// is element `j + 16`), through the model-loader reference dequant.
    ///
    /// The HF order (low nibble = even element) is what vLLM's MXFP4 packer
    /// emits (`_compute_quant_and_scale`: `evens | odds << 4`); mistral.rs is
    /// not available offline, so it is not probed here.
    #[test]
    fn ggml_dequant_probe_agrees() {
        let (rows, cols) = (3, 64);
        let (w, s) = random_weights(rows, cols, 5);
        let ggml = ggml_bytes(&w, &s, rows, cols);
        let mut ggml_out = vec![0f32; rows * cols];
        quant::dequant(GgmlType::Mxfp4, &ggml, &mut ggml_out).unwrap();
        assert_eq!(ggml_out, dequant_mxfp4_hf(&w, &s, rows, cols));
    }

    #[test]
    fn dot_matches_dequant_then_dot_bit_exactly() {
        let (rows, cols) = (3, 96);
        let (w, s) = random_weights(rows, cols, 31);
        let mut st = 99u64;
        let x: Vec<f32> = (0..cols)
            .map(|_| (lcg(&mut st) as f32 - 64.0) / 32.0)
            .collect();
        let d = dequant_mxfp4_hf(&w, &s, rows, cols);
        for r in 0..rows {
            let got = mxfp4_hf_dot(row_w(&w, cols, r), row_s(&s, cols, r), &x);
            let want: f32 = (0..cols).map(|j| d[r * cols + j] * x[j]).sum();
            assert_eq!(got, want, "row {r}");
        }
    }

    #[test]
    fn dot_and_dequant_match_an_f64_reference() {
        let (rows, cols) = (3, 96);
        let (w, s) = random_weights(rows, cols, 41);
        let mut st = 7u64;
        let x: Vec<f32> = (0..cols)
            .map(|_| (lcg(&mut st) as f32 - 64.0) / 32.0)
            .collect();
        let d = dequant_mxfp4_hf(&w, &s, rows, cols);
        for r in 0..rows {
            let mut want = 0f64;
            for j in 0..cols {
                let val = E2M1[nibble(row_w(&w, cols, r), j) as usize] as f64;
                let scale = 2f64.powi(row_s(&s, cols, r)[j / 32] as i32 - 127);
                want += val * scale * x[j] as f64;
                let got = d[r * cols + j] as f64;
                let one = val * scale;
                assert!(
                    (got - one).abs() <= 1e-4 * one.abs() + 1e-6,
                    "row {r} element {j}: {got} vs {one}"
                );
            }
            let got = mxfp4_hf_dot(row_w(&w, cols, r), row_s(&s, cols, r), &x) as f64;
            assert!(
                (got - want).abs() <= 1e-4 * want.abs() + 1e-6,
                "row {r} dot: {got} vs {want}"
            );
        }
    }

    #[test]
    fn nan_in_x_propagates_to_every_row() {
        let (rows, cols) = (2, 32);
        let w = vec![0x11u8; rows * 16];
        let s = vec![127u8; rows];
        let mut x = vec![1.0f32; cols];
        x[5] = f32::NAN;
        for r in 0..rows {
            assert!(mxfp4_hf_dot(row_w(&w, cols, r), row_s(&s, cols, r), &x).is_nan());
        }
    }

    #[test]
    fn zero_scales_are_counted_and_decode_to_2_pow_minus_127() {
        let s = [0u8, 127];
        assert_eq!(count_zero_scales(&s), 1);
        let out = dequant_mxfp4_hf(&[0xFF; 32], &s, 1, 64);
        assert_eq!(out[0], -6.0 * 2f32.powi(-127));
        assert_eq!(out[32], -6.0);
    }

    #[test]
    fn empty_tensor_is_a_no_op() {
        assert!(dequant_mxfp4_hf(&[], &[], 0, 32).is_empty());
        assert!(dequant_mxfp4_hf(&[], &[], 4, 0).is_empty());
        let p = pack_mxfp4_hf_to_gpu(&[], &[], 0, 32);
        assert!(p.w0.is_empty() && p.w1.is_empty());
        assert_eq!(mxfp4_hf_dot(&[], &[], &[]), 0.0);
    }

    #[test]
    #[should_panic(expected = "multiple of 32")]
    fn rejects_non_multiple_of_32() {
        dequant_mxfp4_hf(&[0; 1], &[127], 1, 31);
    }

    #[test]
    #[should_panic(expected = "weight bytes")]
    fn rejects_short_weights() {
        dequant_mxfp4_hf(&[0; 15], &[127], 1, 32);
    }

    #[test]
    #[should_panic(expected = "scale bytes")]
    fn rejects_short_scales() {
        pack_mxfp4_hf_to_gpu(&[0; 16], &[], 1, 32);
    }

    /// The vdot path must reproduce the scalar reference bit for bit: same
    /// exact integer block sums, same scale, same ascending-block f32 chain.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q8_dot4_vdot_matches_the_ordered_scalar_bit_exactly() {
        if !crate::q8k::dotprod_available() {
            return;
        }
        let (rows, cols) = (4, 256);
        let mut st = 7u64;
        let w: Vec<u8> = (0..rows * cols / 2).map(|_| lcg(&mut st)).collect();
        let mut s: Vec<u8> = (0..rows * cols / 32)
            .map(|_| 100 + (lcg(&mut st) % 60))
            .collect();
        // The two special E8M0 encodings: zero (subnormal) and NaN.
        s[0] = 0;
        s[1] = 0xFF;
        s[cols / 32] = 0;
        let qs: Vec<i8> = (0..cols).map(|_| lcg(&mut st) as i8).collect();
        let ds: Vec<f32> = (0..cols / 32).map(|i| 0.001 * (i as f32 + 1.0)).collect();
        let got = mxfp4_q8_dot4(&w, &s, &qs, &ds, cols);
        let want = mxfp4_q8_dot4_scalar(&w, &s, &qs, &ds, cols);
        for r in 0..4 {
            if want[r].is_nan() {
                assert!(got[r].is_nan(), "row {r}");
            } else {
                assert_eq!(got[r].to_bits(), want[r].to_bits(), "row {r}");
            }
        }
    }

    #[test]
    fn tensor_implements_mxfp4_op() {
        let (rows, cols) = (2, 64);
        let (w, s) = random_weights(rows, cols, 3);
        let t = Mxfp4Tensor::new(rows, cols, w, s).unwrap();
        assert_eq!(t.shape(), (rows, cols));
        let mut st = 13u64;
        let x: Vec<f32> = (0..cols)
            .map(|_| (lcg(&mut st) as f32 - 64.0) / 32.0)
            .collect();
        let mut out = vec![0f32; rows];
        t.matvec(&x, &mut out).unwrap();
        for r in 0..rows {
            assert_eq!(out[r], t.dot(r, &x).unwrap());
            assert_eq!(
                out[r],
                mxfp4_hf_dot(
                    &t.weights()[r * cols / 2..][..cols / 2],
                    &t.scales()[r * cols / 32..][..cols / 32],
                    &x
                )
            );
        }
        assert_eq!(t.dequant().len(), rows * cols);
        assert_eq!(
            t.pack_gpu(),
            pack_mxfp4_hf_to_gpu(t.weights(), t.scales(), rows, cols)
        );
        assert!(t.dot(rows, &x).is_err());
        assert!(t.dot(0, &x[..cols - 1]).is_err());
        assert!(Mxfp4Tensor::new(1, 33, vec![0; 16], vec![127]).is_err());
        assert!(Mxfp4Tensor::new(1, 32, vec![0; 15], vec![127]).is_err());
        assert!(Mxfp4Tensor::new(1, 32, vec![0; 16], vec![]).is_err());
    }
}

//! Exact port of ggml's CPU flash-attention kernels.
//!
//! Transcribed from the pinned oracle build (aarch64, `-mcpu=ampere1a` with
//! fp16 arithmetic, DotProd and i8mm, SVE disabled):
//!
//! - `ggml_compute_forward_flash_attn_ext_f16_one_chunk` (ops.cpp)
//! - `ggml_flash_attn_ext_reduce_partials` (ops.cpp)
//! - `ggml_compute_forward_flash_attn_ext_f16`'s one-chunk driver
//! - `ggml_compute_forward_flash_attn_ext_tiled` (ops.cpp), the path the
//!   oracle takes once a query tile has 64 rows
//!
//! Per query row `(token, head)`:
//!
//! - `KQ = ggml_vec_dot_f16_f32(k_row, q)`: this fork's F16 CPU traits have
//!   `vec_dot_type = F32`, so Q is *not* narrowed to f16; K is widened and the
//!   dot runs in 64-wide chunks through `ggml_vec_dot_f32` (4 `f32x4`
//!   accumulators, `vstep` 16, pairwise reduce), chunk sums carried in a f64.
//! - `s = s*scale`, then `s += slope*mask` (plus the indexed bias); a key whose
//!   mask is exactly `-INFINITY` is skipped.
//! - online softmax in key order: on a new maximum `M` the value accumulator is
//!   rescaled by `expf(Mold-M)`; otherwise `vs = expf(s-M)`. The running sum is
//!   `S = fma(S, ms, vs)` (the oracle's compiler contracts it).
//! - `V += v*vs` is `ggml_vec_mad_f16_f32`: widen V from f16, `vfmaq_f32`.
//! - sinks run after the key loop: the same branch, but the sum update is the
//!   plain `S = S*ms + vs` (the oracle's compiler left this one unfused).
//! - `V /= S` (`S_inv = S == 0 ? 0 : 1/S`, `ggml_vec_scale_f32`).
//!
//! The split-KV path hands `(M, S, VKQ)` partials per KV chunk to
//! [`reduce_partials`], which merges them in chunk order.

use crate::hy4_model::{dot_f16_f32_ggml_slices, expf, flash_accum, flash_rescale};
use rayon::prelude::*;
use std::sync::OnceLock;

/// Attention rows through this module instead of the legacy online-softmax
/// loop in `hy4_model::layer_scores`. **On by default**; `HY4_NO_FA_EXACT=1`
/// opts out.
///
/// The oracle's per-element arithmetic is a function of the graph shape (its
/// mul_mat picks different kernels for a one-token decode and a multi-token
/// prefill), so exact mode also feeds the prompt through the batched prefill
/// path in oracle-sized ubatches of at most [`UBATCH`] tokens -- mirroring the
/// graph the oracle would run. Without that, the Q/K/V the attention sees are
/// already not the oracle's at even prompt lengths (the projections, not the
/// attention, diverge).
/// The oracle's default `n_ubatch`: a prompt is split into ubatches of at
/// most this many tokens, and each ubatch is one flash-attention graph.
pub(crate) const UBATCH: usize = 512;

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HY4_NO_FA_EXACT").is_none())
}

/// One query row of `ggml_compute_forward_flash_attn_ext_f16_one_chunk`.
///
/// `keys[ic]` is the full DK-wide K row, `values[ic]` the DV-wide V row (in
/// this model a view of the K row), `masks[ic]` the f16-rounded mask value
/// (plus indexed bias) before the slope. `scale` is `kq_scale`; the oracle's
/// `slope` is 1 here (`max_bias == 0`).
pub(crate) fn flash_row(
    q: &[f32],
    keys: &[&[f32]],
    values: &[&[f32]],
    masks: Option<&[f32]>,
    vdim: usize,
    sink: f32,
    scale: f32,
) -> Vec<f32> {
    debug_assert_eq!(q.len(), keys[0].len());
    let mut vkq = vec![0.0f32; vdim];
    let mut m = f32::NEG_INFINITY;
    let mut s_sum = 0.0f32;
    for ic in 0..keys.len() {
        let mv = masks.map_or(0.0f32, |m| m[ic]);
        if mv == f32::NEG_INFINITY {
            continue;
        }
        let s = dot_f16_f32_ggml_slices(keys[ic], q) * scale;
        let s = s + mv;
        let mold = m;
        let mut ms = 1.0f32;
        let mut vs = 1.0f32;
        if s > m {
            m = s;
            ms = expf(mold - m);
            flash_rescale(&mut vkq, ms);
        } else {
            vs = expf(s - m);
        }
        flash_accum(&mut vkq, values[ic], vs);
        s_sum = s_sum.mul_add(ms, vs);
    }
    let mut ms = 1.0f32;
    let mut vs = 1.0f32;
    if sink > m {
        ms = expf(m - sink);
        flash_rescale(&mut vkq, ms);
    } else {
        vs = expf(sink - m);
    }
    // Plain multiply-add: this is the sink's copy of the sum, which the
    // oracle's compiler left unfused (unlike the in-loop update above).
    s_sum = s_sum * ms + vs;
    let inv = if s_sum == 0.0 { 0.0 } else { 1.0 / s_sum };
    for x in &mut vkq {
        *x *= inv;
    }
    vkq
}

/// The per-chunk partial of the split-KV path: `[M, S, VKQ[DV]]`.
#[derive(Debug, Clone)]
pub(crate) struct Partial {
    pub m: f32,
    pub s: f32,
    pub vkq: Vec<f32>,
}

impl Partial {
    /// An empty chunk (the thread had no KV cells): the driver writes
    /// `M = -INFINITY, S = 0` and leaves VKQ unset.
    pub fn empty(vdim: usize) -> Self {
        Self {
            m: f32::NEG_INFINITY,
            s: 0.0,
            vkq: vec![0.0; vdim],
        }
    }
}

/// One query row over `[ic_start, ic_end)` of the key range, writing the
/// partial the split-KV path reduces. Sinks apply only on the first chunk
/// (`ic_start == 0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_row_partial(
    q: &[f32],
    keys: &[&[f32]],
    values: &[&[f32]],
    masks: Option<&[f32]>,
    vdim: usize,
    sink: Option<f32>,
    scale: f32,
    ic_start: usize,
    ic_end: usize,
) -> Partial {
    let mut vkq = vec![0.0f32; vdim];
    let mut m = f32::NEG_INFINITY;
    let mut s_sum = 0.0f32;
    for ic in ic_start..ic_end {
        let mv = masks.map_or(0.0f32, |m| m[ic]);
        if mv == f32::NEG_INFINITY {
            continue;
        }
        let s = dot_f16_f32_ggml_slices(keys[ic], q) * scale;
        let s = s + mv;
        let mold = m;
        let mut ms = 1.0f32;
        let mut vs = 1.0f32;
        if s > m {
            m = s;
            ms = expf(mold - m);
            flash_rescale(&mut vkq, ms);
        } else {
            vs = expf(s - m);
        }
        flash_accum(&mut vkq, values[ic], vs);
        s_sum = s_sum.mul_add(ms, vs);
    }
    if let Some(sink) = sink {
        if ic_start == 0 {
            let mut ms = 1.0f32;
            let mut vs = 1.0f32;
            if sink > m {
                ms = expf(m - sink);
                m = sink;
                flash_rescale(&mut vkq, ms);
            } else {
                vs = expf(sink - m);
            }
            // Same source line as the in-loop update, but inside the sink
            // branch the oracle's compiler left it unfused.
            s_sum = s_sum * ms + vs;
        }
    }
    Partial { m, s: s_sum, vkq }
}

/// `ggml_flash_attn_ext_reduce_partials`: merge per-chunk partials in chunk
/// order, then normalise. With one chunk this is the identity (up to the
/// final `V /= S`), which is the shape our engine produces (heads are the
/// parallel axis, the key range is never split).
pub(crate) fn reduce_partials(partials: &[Partial], vdim: usize) -> Vec<f32> {
    let mut m_final = f32::NEG_INFINITY;
    let mut s_final = 0.0f32;
    let mut vkq_final = vec![0.0f32; vdim];
    for p in partials {
        if p.s == 0.0 {
            continue;
        }
        let m_new = m_final.max(p.m);
        let scale_old = expf(m_final - m_new);
        let scale_new = expf(p.m - m_new);
        for d in 0..vdim {
            // `VKQ_final[d] * scale_old + VKQ_chunk[d] * scale_new` as written;
            // the oracle's compiler emits one multiply and one fused add.
            vkq_final[d] = vkq_final[d].mul_add(scale_old, p.vkq[d] * scale_new);
        }
        s_final = s_final * scale_old + p.s * scale_new;
        m_final = m_new;
    }
    if s_final != 0.0 {
        let inv = 1.0 / s_final;
        for x in &mut vkq_final {
            *x *= inv;
        }
    }
    vkq_final
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16v(x: f32) -> f32 {
        half::f16::from_f32(x).to_f32()
    }

    /// The split-KV merge with one chunk must equal the unsplit row: the
    /// partial carries the same M/S/VKQ and the reduce's first merge is
    /// `0*0 + V*1`.
    #[test]
    fn single_chunk_partial_reduces_to_the_row() {
        let q: Vec<f32> = (0..64).map(|i| (i as f32 - 30.0) / 64.0).collect();
        let keys: Vec<Vec<f32>> = (0..3)
            .map(|c| {
                (0..64)
                    .map(|i| f16v(((i * 7 + c * 13) as f32).sin()))
                    .collect()
            })
            .collect();
        let key_refs: Vec<&[f32]> = keys.iter().map(|k| k.as_slice()).collect();
        let vals: Vec<&[f32]> = keys.iter().map(|k| &k[..8]).collect();
        let sink = 0.25f32;
        let want = flash_row(&q, &key_refs, &vals, None, 8, sink, 0.0625);
        let part = flash_row_partial(
            &q,
            &key_refs,
            &vals,
            None,
            8,
            Some(sink),
            0.0625,
            0,
            keys.len(),
        );
        let got = reduce_partials(&[part], 8);
        assert_eq!(got, want);
    }

    /// `ggml_v_expf` (NEON polynomial) against the oracle library's own output
    /// bits, including the special-case branches (denormal/underflow range).
    #[test]
    fn v_expf_matches_ggml_bits() {
        let cases: [(u32, u32); 8] = [
            (0xbf00_0000, 0x3f1b_4597), // -0.5
            (0xc081_eb88, 0x3c8d_4dc3), // -4.06000137
            (0xc124_0000, 0x3814_4cd3), // -10.25
            (0xc220_0000, 0x229c_bc92), // -40.0
            (0x3f00_0000, 0x3fd3_094c), // 0.5
            (0x4040_0000, 0x41a0_af2e), // 3.0
            (0xc2fc_0000, 0x0000_0000), // -126.0 (underflows to zero)
            (0xc340_8000, 0x0000_0000), // -192.5
        ];
        for (inp, want) in cases {
            let got = v_expf_lane(f32::from_bits(inp));
            assert_eq!(got.to_bits(), want, "v_expf({:?})", f32::from_bits(inp));
        }
    }

    /// With a single visible key the tiled sequence collapses to the one-chunk
    /// one (tile max = s, ms = expf(-inf) = 0, one softmax term = 1).
    #[test]
    fn tiled_single_key_equals_one_chunk() {
        let q: Vec<f32> = (0..64).map(|i| (i as f32 - 20.0) / 32.0).collect();
        let key: Vec<f32> = (0..64).map(|i| f16v((i as f32 * 0.37).sin())).collect();
        let keys = [key.as_slice()];
        let vals = [&key[..8]];
        for sink in [-1.0f32, 0.0, 2.0] {
            let a = flash_row(&q, &keys, &vals, None, 8, sink, 0.0625);
            let b = flash_tiled_row(&q, &keys, &vals, None, 8, sink, 0.0625);
            assert_eq!(a, b, "sink {sink}");
        }
    }

    /// Masked keys are skipped before touching K, exactly `== -INFINITY`.
    #[test]
    fn masked_keys_are_skipped() {
        let q: Vec<f32> = (0..64).map(|i| i as f32 / 64.0).collect();
        let keys: Vec<Vec<f32>> = (0..3)
            .map(|c| (0..64).map(|i| f16v((i + c) as f32 / 32.0)).collect())
            .collect();
        let key_refs: Vec<&[f32]> = keys.iter().map(|k| k.as_slice()).collect();
        let vals: Vec<&[f32]> = keys.iter().map(|k| &k[..8]).collect();
        let masks = [0.0f32, f32::NEG_INFINITY, 0.0];
        let with_mask = flash_row(&q, &key_refs, &vals, Some(&masks), 8, 0.0, 0.0625);
        let kept: Vec<&[f32]> = vec![key_refs[0], key_refs[2]];
        let kept_v: Vec<&[f32]> = vec![vals[0], vals[2]];
        let without = flash_row(&q, &kept, &kept_v, None, 8, 0.0, 0.0625);
        assert_eq!(with_mask, without);
    }
}

// ---------------------------------------------------------------------------
// Tiled path (ggml_compute_forward_flash_attn_ext_tiled, ops.cpp)
//
// Used by the oracle when the query tile has at least Q_TILE_SZ (64) rows,
// i.e. a prompt of 64+ tokens. Q stays f32; K/V are packed to f32; the KQ and
// V products are f32 GEMMs whose per-element accumulation is one sequential
// fma chain over the reduction index (NEON microkernel GEMM_RM=GEMM_RN=4,
// KN=4); the softmax uses the NEON polynomial exp (ggml_v_expf) with group
// sums carried in a double; the tile max/rescale sequence runs per q row in
// KV tiles of 64. Sinks run after the tile loop and their sum update is
// fused here (the one_chunk path's stayed unfused).
// ---------------------------------------------------------------------------

/// `ggml_v_expf` for one lane: the NEON polynomial from vec.h. Each vector op
/// is per lane, so scalar fma equals the `vfmaq` lane exactly.
#[inline]
fn v_expf_lane(x: f32) -> f32 {
    const R: f32 = f32::from_bits(0x4b40_0000); // 0x1.8p23
    const LOG2E: f32 = f32::from_bits(0x3fb8_aa3b); // 0x1.715476p+0
    const C1: f32 = f32::from_bits(0x3f31_7200); // 0x1.62e4p-1
    const C2: f32 = f32::from_bits(0x35bf_be8e); // 0x1.7f7d1cp-20
    const P0: f32 = f32::from_bits(0x3d2b_9f17); // 0x1.573e2ep-5
    const P1: f32 = f32::from_bits(0x3c07_2010); // 0x1.0e4020p-7
    const P2: f32 = f32::from_bits(0x3eff_fedb); // 0x1.fffdb6p-2
    const P3: f32 = f32::from_bits(0x3e2a_af33); // 0x1.555e66p-3
    const P4: f32 = f32::from_bits(0x3f7f_fff6); // 0x1.ffffecp-1

    let z = x.mul_add(LOG2E, R);
    let n = z - R;
    let b = n.mul_add(-C1, x); // vfmsq(x, n, C1)
    let b = n.mul_add(-C2, b);
    let e = z.to_bits() << 23;
    let k = f32::from_bits(e.wrapping_add(1f32.to_bits()));
    let c = n.abs() > 126.0;
    let u = b * b;
    let t1 = P1.mul_add(b, P0);
    let t2 = P3.mul_add(b, P2);
    let t3 = t1.mul_add(u, t2);
    let j = t3.mul_add(u, P4 * b);
    let res = j.mul_add(k, k); // vfmaq(k, j, k)
    if !c {
        return res;
    }
    let d = if n <= 0.0 { 0x8200_0000u32 } else { 0 };
    let s1 = f32::from_bits(d.wrapping_add(0x7f00_0000));
    let s2 = f32::from_bits(e.wrapping_sub(d));
    let inner = s2.mul_add(j, s2) * s1; // vmulq(vfmaq(s2, s2, j), s1)
    if n.abs() > 192.0 { s1 * s1 } else { inner }
}

/// `ggml_vec_soft_max_f32` over one 64-wide KV tile, in place; returns the
/// double sum. Groups of 4 go through the polynomial exp, the group sum is
/// `vaddvq_f32` = `(v0+v1)+(v2+v3)`, widened and added in a double.
fn softmax_tile(row: &mut [f32; 64], max: f32) -> f64 {
    let mut sum = 0f64;
    for i in (0..64).step_by(4) {
        let g = [
            v_expf_lane(row[i] - max),
            v_expf_lane(row[i + 1] - max),
            v_expf_lane(row[i + 2] - max),
            v_expf_lane(row[i + 3] - max),
        ];
        row[i..i + 4].copy_from_slice(&g);
        sum += f64::from((g[0] + g[1]) + (g[2] + g[3]));
    }
    sum
}

/// One query row of `ggml_compute_forward_flash_attn_ext_tiled`, scalar
/// mirror: the reference the NEON version must equal bit for bit.
///
/// `keys`/`values` are the KV cells in index order (in this model V is a view
/// of K), `masks` the per-cell mask value before the slope (slope is 1 here).
/// The KV tiles are 64-wide chunks of the cell range, as the oracle's loop
/// over `n_kv` columns; tiles whose mask is all `-INFINITY` are skipped.
#[cfg_attr(all(target_arch = "aarch64", not(test)), allow(dead_code))]
pub(crate) fn flash_tiled_row_scalar(
    q: &[f32],
    keys: &[&[f32]],
    values: &[&[f32]],
    masks: Option<&[f32]>,
    vdim: usize,
    sink: f32,
    scale: f32,
) -> Vec<f32> {
    let mut vkq = vec![0.0f32; vdim];
    let mut m = f32::NEG_INFINITY;
    let mut s_sum = 0.0f32;
    let mut kq = [0.0f32; 64];
    let mut ic = 0usize;
    while ic < keys.len() {
        let kv_tile = (keys.len() - ic).min(64);
        for j in 0..kv_tile {
            let k = keys[ic + j];
            let mut acc = 0.0f32;
            for (&qv, &kv) in q.iter().zip(k) {
                acc = qv.mul_add(kv, acc);
            }
            kq[j] = acc * scale;
        }
        for slot in kq.iter_mut().skip(kv_tile) {
            *slot = f32::NEG_INFINITY;
        }
        if let Some(mv) = masks {
            for j in 0..kv_tile {
                kq[j] += mv[ic + j];
            }
        }
        let tile_max = kq.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if tile_max == f32::NEG_INFINITY {
            ic += 64;
            continue;
        }
        let mold = m;
        let mnew = mold.max(tile_max);
        if mnew > mold {
            let ms = expf(mold - mnew);
            flash_rescale(&mut vkq, ms);
            s_sum *= ms;
        }
        m = mnew;
        let tot = softmax_tile(&mut kq, mnew);
        s_sum = (f64::from(s_sum) + tot) as f32;
        for j in 0..kv_tile {
            flash_accum(&mut vkq, values[ic + j], kq[j]);
        }
        ic += 64;
    }
    let mut ms = 1.0f32;
    let mut vs = 1.0f32;
    if sink > m {
        ms = expf(m - sink);
        flash_rescale(&mut vkq, ms);
    } else {
        vs = expf(sink - m);
    }
    // Fused here: the tiled function's compiler contracted this update.
    s_sum = s_sum.mul_add(ms, vs);
    let inv = if s_sum == 0.0 { 0.0 } else { 1.0 / s_sum };
    for x in &mut vkq {
        *x *= inv;
    }
    vkq
}

// ---------------------------------------------------------------------------
// NEON versions of the tiled hot loops. Each vector op is exactly the per-lane
// op the scalar mirror spells out (same fma, same order over the reduction
// index), so the results are bit-identical; the tests compare the two
// implementations over randomized and edge-case inputs.
// ---------------------------------------------------------------------------

/// `ggml_v_expf` for four lanes: the NEON polynomial from vec.h, op for op.
#[cfg(target_arch = "aarch64")]
#[inline]
fn v_expf4(x: core::arch::aarch64::float32x4_t) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::*;
    // SAFETY: NEON is baseline on aarch64.
    unsafe {
        let r = vdupq_n_f32(f32::from_bits(0x4b40_0000)); // 0x1.8p23
        let z = vfmaq_f32(r, x, vdupq_n_f32(f32::from_bits(0x3fb8_aa3b))); // 0x1.715476p+0
        let n = vsubq_f32(z, r);
        let b = vfmsq_f32(x, n, vdupq_n_f32(f32::from_bits(0x3f31_7200))); // 0x1.62e4p-1
        let b = vfmsq_f32(b, n, vdupq_n_f32(f32::from_bits(0x35bf_be8e))); // 0x1.7f7d1cp-20
        let e = vshlq_n_u32::<23>(vreinterpretq_u32_f32(z));
        let k = vreinterpretq_f32_u32(vaddq_u32(e, vdupq_n_u32(1f32.to_bits())));
        let c = vcagtq_f32(n, vdupq_n_f32(126.0));
        let u = vmulq_f32(b, b);
        let t1 = vfmaq_f32(
            vdupq_n_f32(f32::from_bits(0x3d2b_9f17)), // 0x1.573e2ep-5
            vdupq_n_f32(f32::from_bits(0x3c07_2010)), // 0x1.0e4020p-7
            b,
        );
        let t2 = vfmaq_f32(
            vdupq_n_f32(f32::from_bits(0x3eff_fedb)), // 0x1.fffdb6p-2
            vdupq_n_f32(f32::from_bits(0x3e2a_af33)), // 0x1.555e66p-3
            b,
        );
        let t3 = vfmaq_f32(t2, t1, u);
        let j = vfmaq_f32(
            vmulq_f32(vdupq_n_f32(f32::from_bits(0x3f7f_fff6)), b), // 0x1.ffffecp-1
            t3,
            u,
        );
        let res = vfmaq_f32(k, j, k);
        if vpaddd_u64(vreinterpretq_u64_u32(c)) == 0 {
            return res;
        }
        let d = vandq_u32(vclezq_f32(n), vdupq_n_u32(0x8200_0000));
        let s1 = vreinterpretq_f32_u32(vaddq_u32(d, vdupq_n_u32(0x7f00_0000)));
        let s2 = vreinterpretq_f32_u32(vsubq_u32(e, d));
        let inner = vmulq_f32(vfmaq_f32(s2, s2, j), s1);
        vbslq_f32(
            vcagtq_f32(n, vdupq_n_f32(192.0)),
            vmulq_f32(s1, s1),
            vbslq_f32(c, inner, res),
        )
    }
}

/// The oracle's `ggml_vec_soft_max_f32` over one 64-wide KV tile: the NEON
/// polynomial exp per 4 lanes, `vaddvq_f32` group sums in a double.
#[cfg(target_arch = "aarch64")]
fn softmax_tile_neon(row: &mut [f32; 64], max: f32) -> f64 {
    use core::arch::aarch64::*;
    let mut sum = 0f64;
    // SAFETY: NEON is baseline on aarch64.
    unsafe {
        let vmax = vdupq_n_f32(max);
        for i in (0..64).step_by(4) {
            let val = v_expf4(vsubq_f32(vld1q_f32(row.as_ptr().add(i)), vmax));
            vst1q_f32(row.as_mut_ptr().add(i), val);
            sum += f64::from(vaddvq_f32(val));
        }
    }
    sum
}

/// KQ for one 64-wide KV tile: the simd_gemm fma chain per output element,
/// four keys per vector lane (Bv[r] = four keys' values at one reduction
/// index, p = the query scalar), so each lane keeps the scalar chain's order.
#[cfg(target_arch = "aarch64")]
fn kq_tile_neon(
    q: &[f32],
    keys: &[&[f32]],
    ic: usize,
    kv_tile: usize,
    scale: f32,
    kq: &mut [f32; 64],
) {
    use core::arch::aarch64::*;
    let qlen = q.len();
    let nfull = kv_tile & !3;
    // SAFETY: NEON is baseline on aarch64; every load reads qlen f32 from a key
    // row (the caller's cells are all qlen wide).
    unsafe {
        // 16 independent 4-key chains hide the fma latency.
        let mut acc = [vdupq_n_f32(0.0); 16];
        let mut d = 0usize;
        while d + 4 <= qlen {
            let q0 = *q.get_unchecked(d);
            let q1 = *q.get_unchecked(d + 1);
            let q2 = *q.get_unchecked(d + 2);
            let q3 = *q.get_unchecked(d + 3);
            for g in 0..nfull / 4 {
                let a0 = vld1q_f32(keys[ic + 4 * g].as_ptr().add(d));
                let a1 = vld1q_f32(keys[ic + 4 * g + 1].as_ptr().add(d));
                let a2 = vld1q_f32(keys[ic + 4 * g + 2].as_ptr().add(d));
                let a3 = vld1q_f32(keys[ic + 4 * g + 3].as_ptr().add(d));
                // 4x4 transpose: r0..r3 hold one reduction index across keys.
                let t0 = vtrn1q_f32(a0, a1);
                let t1 = vtrn2q_f32(a0, a1);
                let t2 = vtrn1q_f32(a2, a3);
                let t3 = vtrn2q_f32(a2, a3);
                let r0 = vreinterpretq_f32_f64(vtrn1q_f64(
                    vreinterpretq_f64_f32(t0),
                    vreinterpretq_f64_f32(t2),
                ));
                let r1 = vreinterpretq_f32_f64(vtrn2q_f64(
                    vreinterpretq_f64_f32(t0),
                    vreinterpretq_f64_f32(t2),
                ));
                let r2 = vreinterpretq_f32_f64(vtrn1q_f64(
                    vreinterpretq_f64_f32(t1),
                    vreinterpretq_f64_f32(t3),
                ));
                let r3 = vreinterpretq_f32_f64(vtrn2q_f64(
                    vreinterpretq_f64_f32(t1),
                    vreinterpretq_f64_f32(t3),
                ));
                // The f64 trn order yields d0, d2, d1, d3 -- apply in d order.
                acc[g] = vfmaq_n_f32(acc[g], r0, q0);
                acc[g] = vfmaq_n_f32(acc[g], r2, q1);
                acc[g] = vfmaq_n_f32(acc[g], r1, q2);
                acc[g] = vfmaq_n_f32(acc[g], r3, q3);
            }
            d += 4;
        }
        for g in 0..nfull / 4 {
            let mut lanes = [0.0f32; 4];
            vst1q_f32(lanes.as_mut_ptr(), acc[g]);
            for (l, lane) in lanes.iter_mut().enumerate() {
                for d in d..qlen {
                    *lane = q[d].mul_add(keys[ic + 4 * g + l][d], *lane);
                }
                kq[4 * g + l] = *lane * scale;
            }
        }
        // Keys that do not fill a vector run the scalar chain.
        for j in nfull..kv_tile {
            let mut acc = 0.0f32;
            for (&qv, &kv) in q.iter().zip(keys[ic + j]) {
                acc = qv.mul_add(kv, acc);
            }
            kq[j] = acc * scale;
        }
    }
}

/// NEON [`flash_tiled_row_scalar`]: same tile sequence, vector KQ and softmax.
#[cfg(target_arch = "aarch64")]
pub(crate) fn flash_tiled_row_neon(
    q: &[f32],
    keys: &[&[f32]],
    values: &[&[f32]],
    masks: Option<&[f32]>,
    vdim: usize,
    sink: f32,
    scale: f32,
) -> Vec<f32> {
    let mut vkq = vec![0.0f32; vdim];
    let mut m = f32::NEG_INFINITY;
    let mut s_sum = 0.0f32;
    let mut kq = [0.0f32; 64];
    let mut ic = 0usize;
    while ic < keys.len() {
        let kv_tile = (keys.len() - ic).min(64);
        kq_tile_neon(q, keys, ic, kv_tile, scale, &mut kq);
        for slot in kq.iter_mut().skip(kv_tile) {
            *slot = f32::NEG_INFINITY;
        }
        if let Some(mv) = masks {
            for j in 0..kv_tile {
                kq[j] += mv[ic + j];
            }
        }
        let tile_max = kq.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if tile_max == f32::NEG_INFINITY {
            ic += 64;
            continue;
        }
        let mold = m;
        let mnew = mold.max(tile_max);
        if mnew > mold {
            let ms = expf(mold - mnew);
            flash_rescale(&mut vkq, ms);
            s_sum *= ms;
        }
        m = mnew;
        let tot = softmax_tile_neon(&mut kq, mnew);
        s_sum = (f64::from(s_sum) + tot) as f32;
        for j in 0..kv_tile {
            flash_accum(&mut vkq, values[ic + j], kq[j]);
        }
        ic += 64;
    }
    let mut ms = 1.0f32;
    let mut vs = 1.0f32;
    if sink > m {
        ms = expf(m - sink);
        flash_rescale(&mut vkq, ms);
    } else {
        vs = expf(sink - m);
    }
    // Fused here: the tiled function's compiler contracted this update.
    s_sum = s_sum.mul_add(ms, vs);
    let inv = if s_sum == 0.0 { 0.0 } else { 1.0 / s_sum };
    for x in &mut vkq {
        *x *= inv;
    }
    vkq
}

/// One query row of `ggml_compute_forward_flash_attn_ext_tiled`: the NEON
/// implementation on aarch64, the scalar mirror elsewhere.
pub(crate) fn flash_tiled_row(
    q: &[f32],
    keys: &[&[f32]],
    values: &[&[f32]],
    masks: Option<&[f32]>,
    vdim: usize,
    sink: f32,
    scale: f32,
) -> Vec<f32> {
    #[cfg(target_arch = "aarch64")]
    {
        flash_tiled_row_neon(q, keys, values, masks, vdim, sink, scale)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        flash_tiled_row_scalar(q, keys, values, masks, vdim, sink, scale)
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod neon_tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// Uniform in [0, 1).
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
        fn sym(&mut self, a: f32) -> f32 {
            (self.unit() * 2.0 - 1.0) * a
        }
    }

    fn bits(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "lane {i}: {x:?} vs {y:?}");
        }
    }

    /// The 4-lane polynomial against the scalar mirror, including the special
    /// branches (overflow/underflow, denormal range, huge negatives, -inf).
    #[test]
    fn neon_v_expf_matches_scalar_lanes() {
        use core::arch::aarch64::*;
        let mut rng = Rng(0x5eed_1234_9876_4321);
        let mut cases: Vec<f32> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            -126.0,
            -127.0,
            -192.0,
            -193.0,
            -104.0,
            -103.9,
            88.0,
            88.4,
            1e30,
            -1e30,
            f32::NEG_INFINITY,
        ];
        for i in 0..512 {
            cases.push(-(i as f32) * 0.37);
            cases.push(rng.sym(90.0));
            cases.push(rng.sym(130.0));
            cases.push(rng.sym(2.0));
        }
        for c in cases.chunks_exact(4) {
            let mut want = [0.0f32; 4];
            for (w, &x) in want.iter_mut().zip(c) {
                *w = v_expf_lane(x);
            }
            let mut got = [0.0f32; 4];
            // SAFETY: NEON is baseline on aarch64.
            unsafe {
                vst1q_f32(got.as_mut_ptr(), v_expf4(vld1q_f32(c.as_ptr())));
            }
            bits(&got, &want);
        }
    }

    /// Softmax over one tile: random rows plus ties in the max, -inf columns,
    /// and rows whose tails sit in the exp underflow range.
    #[test]
    fn neon_softmax_matches_scalar() {
        let mut rng = Rng(0xdead_beef_cafe_0001);
        for case in 0..64 {
            let mut row = [0.0f32; 64];
            for (i, x) in row.iter_mut().enumerate() {
                *x = match case % 4 {
                    0 => rng.sym(20.0),
                    1 => (i % 7) as f32 - 3.0, // many exact ties
                    2 => rng.sym(1.0) - 120.0, // exp underflow range
                    _ => {
                        if i % 5 == 0 {
                            f32::NEG_INFINITY
                        } else {
                            rng.sym(200.0)
                        }
                    }
                };
            }
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if max == f32::NEG_INFINITY {
                continue;
            }
            let mut a = row;
            let mut b = row;
            let want = softmax_tile(&mut a, max);
            let got = softmax_tile_neon(&mut b, max);
            assert_eq!(want.to_bits(), got.to_bits(), "case {case} sum");
            bits(&b, &a);
        }
    }

    /// The whole tiled row: NEON against the scalar mirror on random KV cells
    /// and masks, with denormal-range logits and fully masked tiles.
    #[test]
    fn neon_tiled_row_matches_scalar() {
        let mut rng = Rng(0x0123_4567_89ab_cdef);
        let qlens = [576usize, 576, 576, 574, 128];
        let vdims = [512usize, 8, 512, 512, 64];
        let n_kvs = [1usize, 3, 64, 65, 130];
        for case in 0..qlens.len() {
            let qlen = qlens[case];
            let vdim = vdims[case].min(qlen);
            let n_kv = n_kvs[case];
            let amp = if case == 2 { 1e10f32 } else { 1.0 };
            let q: Vec<f32> = (0..qlen).map(|_| rng.sym(amp)).collect();
            let keys: Vec<Vec<f32>> = (0..n_kv)
                .map(|_| (0..qlen).map(|_| rng.sym(amp)).collect())
                .collect();
            let key_refs: Vec<&[f32]> = keys.iter().map(|k| k.as_slice()).collect();
            let value_refs: Vec<&[f32]> = keys.iter().map(|k| &k[..vdim]).collect();
            let masks: Option<Vec<f32>> = (case != 1).then(|| {
                (0..n_kv)
                    .map(|j| {
                        if case == 4 && j % 64 >= 3 {
                            f32::NEG_INFINITY // fully masked tiles
                        } else if j % 9 == 0 {
                            f32::NEG_INFINITY
                        } else {
                            0.0
                        }
                    })
                    .collect()
            });
            let mask_ref = masks.as_deref();
            let sink = rng.sym(2.0);
            let want =
                flash_tiled_row_scalar(&q, &key_refs, &value_refs, mask_ref, vdim, sink, 0.0625);
            let got =
                flash_tiled_row_neon(&q, &key_refs, &value_refs, mask_ref, vdim, sink, 0.0625);
            assert_eq!(got.len(), want.len(), "case {case}");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "case {case} lane {i}: {g:?} vs {w:?}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Row-grouped tiled attention: a whole Q tile (up to 64 rows of one head) per
// call, so each K/V tile is read once for the rows instead of once per row.
// Every per-row quantity is still the scalar mirror's: the KQ chain over d is
// one fused chain per (row, key) in d order, the softmax sequence is per row,
// and the V chain over keys is per (row, d) in key order. Only the blocked
// register reuse across rows is new.
// ---------------------------------------------------------------------------

fn kt_pool() -> &'static std::sync::Mutex<Vec<f32>> {
    static POOL: OnceLock<std::sync::Mutex<Vec<f32>>> = OnceLock::new();
    POOL.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

/// Transposed K tiles shared by every row and head: `[tile][d][64]`.
pub(crate) struct KTiles {
    data: Vec<f32>,
    dk: usize,
    n: usize,
}

impl KTiles {
    pub(crate) fn new(dk: usize) -> Self {
        let mut pooled = kt_pool()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let data = std::mem::take(&mut *pooled);
        drop(pooled);
        Self { data, dk, n: 0 }
    }

    /// Rewrite every tile from the key list in one parallel pass.
    pub(crate) fn fill(&mut self, keys: &[&[f32]]) {
        let n_tiles = keys.len().div_ceil(64);
        let total = n_tiles * self.dk * 64;
        if self.data.len() < total {
            self.data.resize(total, 0.0);
        }
        self.n = keys.len();
        self.data[..total]
            .par_chunks_mut(self.dk * 64)
            .enumerate()
            .for_each(|(tile, slab)| {
                let n = (keys.len() - tile * 64).min(64);
                slab.par_chunks_mut(64).enumerate().for_each(|(d, row)| {
                    for (tk, r) in row.iter_mut().enumerate().take(n) {
                        *r = keys[tile * 64 + tk][d];
                    }
                });
            });
    }

    #[inline]
    fn tile(&self, ic: usize) -> &[f32] {
        &self.data[(ic / 64) * self.dk * 64..][..self.dk * 64]
    }
}

impl Drop for KTiles {
    fn drop(&mut self) {
        if let Ok(mut p) = kt_pool().lock() {
            *p = std::mem::take(&mut self.data);
        }
    }
}

/// Row-grouped tiled attention for one head with the shared transposed K.
/// `vis[i]` is the number of KV cells visible to row i (causal, non-decreasing).
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_tiled_head_kt(
    qs: &[&[f32]],
    kt: &KTiles,
    keys: &[&[f32]],
    values: &[&[f32]],
    vis: &[usize],
    vdim: usize,
    sinks: &[f32],
    scale: f32,
) -> Vec<Vec<f32>> {
    #[cfg(target_arch = "aarch64")]
    {
        flash_tiled_head_kt_neon(qs, kt, values, vis, vdim, sinks, scale)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (kt, keys);
        flash_tiled_head_scalar(qs, keys, values, vis, vdim, sinks, scale)
    }
}

/// Scalar reference: every row through [`flash_tiled_row_scalar`] over its
/// visible prefix.
pub(crate) fn flash_tiled_head_scalar(
    qs: &[&[f32]],
    keys: &[&[f32]],
    values: &[&[f32]],
    vis: &[usize],
    vdim: usize,
    sinks: &[f32],
    scale: f32,
) -> Vec<Vec<f32>> {
    (0..qs.len())
        .map(|i| {
            flash_tiled_row_scalar(
                qs[i],
                &keys[..vis[i]],
                &values[..vis[i]],
                None,
                vdim,
                sinks[i],
                scale,
            )
        })
        .collect()
}

/// KQ for `rows` rows against one transposed KV tile: 4 rows x 4 key-groups per
/// block, one fused chain per (row, key) over d in order.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn kq_rows_neon(qs: &[&[f32]], kt_tile: &[f32], rows: usize, dk: usize, kq: &mut [f32]) {
    use core::arch::aarch64::*;
    let mut rb = 0usize;
    while rb + 4 <= rows {
        for gb in (0..64).step_by(16) {
            // SAFETY: NEON is baseline; kt_tile is dk*64 f32 and each q row dk.
            unsafe {
                let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
                for d in 0..dk {
                    let krow = kt_tile.as_ptr().add(d * 64 + gb);
                    let k0 = vld1q_f32(krow);
                    let k1 = vld1q_f32(krow.add(4));
                    let k2 = vld1q_f32(krow.add(8));
                    let k3 = vld1q_f32(krow.add(12));
                    for i in 0..4 {
                        let qi = *qs[rb + i].get_unchecked(d);
                        acc[i][0] = vfmaq_n_f32(acc[i][0], k0, qi);
                        acc[i][1] = vfmaq_n_f32(acc[i][1], k1, qi);
                        acc[i][2] = vfmaq_n_f32(acc[i][2], k2, qi);
                        acc[i][3] = vfmaq_n_f32(acc[i][3], k3, qi);
                    }
                }
                for i in 0..4 {
                    for g in 0..4 {
                        vst1q_f32(kq[(rb + i) * 64 + gb + 4 * g..].as_mut_ptr(), acc[i][g]);
                    }
                }
            }
        }
        rb += 4;
    }
    // Row tail, same chain.
    for r in rb..rows {
        for j in 0..64 {
            let mut acc = 0.0f32;
            for d in 0..dk {
                acc = qs[r][d].mul_add(kt_tile[d * 64 + j], acc);
            }
            kq[r * 64 + j] = acc;
        }
    }
}

/// V accumulation for `rows` rows: `vkq[i][d] += sum_j kq[i][j] * V[j][d]`,
/// 4 rows x 16 value lanes per block, chain over j in order (fused).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn v_rows_neon(
    kq: &[f32],
    values: &[&[f32]],
    ic: usize,
    kv_tile: usize,
    rows: usize,
    vdim: usize,
    vkq: &mut [f32],
) {
    use core::arch::aarch64::*;
    let mut rb = 0usize;
    while rb + 4 <= rows {
        let mut vb = 0usize;
        while vb + 16 <= vdim {
            // SAFETY: NEON is baseline; vdim lanes exist, kq rows are 64 wide.
            unsafe {
                let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
                for i in 0..4 {
                    for r in 0..4 {
                        acc[i][r] = vld1q_f32(vkq[(rb + i) * vdim + vb + 4 * r..].as_ptr());
                    }
                }
                for j in 0..kv_tile {
                    let v = values[ic + j].as_ptr().add(vb);
                    let v0 = vld1q_f32(v);
                    let v1 = vld1q_f32(v.add(4));
                    let v2 = vld1q_f32(v.add(8));
                    let v3 = vld1q_f32(v.add(12));
                    for i in 0..4 {
                        let ki = *kq.get_unchecked((rb + i) * 64 + j);
                        acc[i][0] = vfmaq_n_f32(acc[i][0], v0, ki);
                        acc[i][1] = vfmaq_n_f32(acc[i][1], v1, ki);
                        acc[i][2] = vfmaq_n_f32(acc[i][2], v2, ki);
                        acc[i][3] = vfmaq_n_f32(acc[i][3], v3, ki);
                    }
                }
                for i in 0..4 {
                    for r in 0..4 {
                        vst1q_f32(vkq[(rb + i) * vdim + vb + 4 * r..].as_mut_ptr(), acc[i][r]);
                    }
                }
            }
            vb += 16;
        }
        // Value-lane tail, same chain.
        for i in 0..4 {
            for j in 0..kv_tile {
                let ki = kq[(rb + i) * 64 + j];
                let v = &values[ic + j];
                for d in vb..vdim {
                    let o = &mut vkq[(rb + i) * vdim + d];
                    *o = v[d].mul_add(ki, *o);
                }
            }
        }
        rb += 4;
    }
    // Row tail.
    for i in rb..rows {
        for j in 0..kv_tile {
            let ki = kq[i * 64 + j];
            let v = &values[ic + j];
            for d in 0..vdim {
                vkq[i * vdim + d] = v[d].mul_add(ki, vkq[i * vdim + d]);
            }
        }
    }
}

/// NEON row-grouped kernel behind [`flash_tiled_head_kt`].
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn flash_tiled_head_kt_neon(
    qs: &[&[f32]],
    kt: &KTiles,
    values: &[&[f32]],
    vis: &[usize],
    vdim: usize,
    sinks: &[f32],
    scale: f32,
) -> Vec<Vec<f32>> {
    let nr = qs.len();
    let dk = qs[0].len();
    let n = kt.n;
    let mut m = vec![f32::NEG_INFINITY; nr];
    let mut s_sum = vec![0.0f32; nr];
    let mut vkq = vec![0.0f32; nr * vdim];
    let mut kq = vec![0.0f32; nr * 64];
    let max_vis = vis.iter().copied().max().unwrap_or(0).min(n);
    let mut ic = 0usize;
    while ic < max_vis {
        let kv_tile = (n - ic).min(64);
        // Rows are ordered by causal bound, so the active ones are the LAST
        // `act` rows of the group. `partition_point` needs a true-prefix
        // predicate: count the inactive prefix instead.
        let act = nr - vis.partition_point(|&vv| vv <= ic);
        let r0 = nr - act;
        if act > 0 {
            kq_rows_neon(&qs[r0..], kt.tile(ic), act, dk, &mut kq[r0 * 64..]);
            for r in r0..nr {
                let nvis = vis[r].saturating_sub(ic).min(kv_tile);
                let row = &mut kq[r * 64..(r + 1) * 64];
                for x in row.iter_mut() {
                    *x *= scale;
                }
                for slot in row.iter_mut().take(64).skip(nvis) {
                    *slot = f32::NEG_INFINITY;
                }
                let tile_max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mold = m[r];
                let mnew = mold.max(tile_max);
                if mnew > mold {
                    let ms = expf(mold - mnew);
                    flash_rescale(&mut vkq[r * vdim..(r + 1) * vdim], ms);
                    s_sum[r] *= ms;
                }
                m[r] = mnew;
                let arr: &mut [f32; 64] = row.try_into().unwrap();
                let tot = softmax_tile_neon(arr, mnew);
                s_sum[r] = (f64::from(s_sum[r]) + tot) as f32;
            }
            v_rows_neon(
                &kq[r0 * 64..],
                values,
                ic,
                kv_tile,
                act,
                vdim,
                &mut vkq[r0 * vdim..],
            );
        }
        ic += 64;
    }
    let mut out = Vec::with_capacity(nr);
    for r in 0..nr {
        let v = &mut vkq[r * vdim..(r + 1) * vdim];
        let mut ms = 1.0f32;
        let mut vs = 1.0f32;
        if sinks[r] > m[r] {
            ms = expf(m[r] - sinks[r]);
            flash_rescale(v, ms);
        } else {
            vs = expf(sinks[r] - m[r]);
        }
        s_sum[r] = s_sum[r].mul_add(ms, vs);
        let inv = if s_sum[r] == 0.0 { 0.0 } else { 1.0 / s_sum[r] };
        flash_rescale(v, inv);
        out.push(v.to_vec());
    }
    out
}

#[cfg(all(test, target_arch = "aarch64"))]
mod grouped_tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn sym(&mut self, a: f32) -> f32 {
            ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
        }
    }

    fn f16v(x: f32) -> f32 {
        half::f16::from_f32(x).to_f32()
    }

    /// The row-grouped kernel equals the per-row scalar mirror for every row,
    /// across row counts (1, 3, 5, 8, 64), KV counts (1..192, partial tiles),
    /// q lengths with and without a d tail, value tails, and different causal
    /// bounds per row.
    #[test]
    fn grouped_head_matches_scalar_rows() {
        let mut rng = Rng(0xfeed_face_cafe_1234);
        let cases = [
            (1usize, 1usize, 576usize, 8usize),
            (3, 63, 576, 512),
            (8, 64, 576, 512),
            (5, 65, 574, 512),
            (64, 130, 576, 512),
            (64, 192, 576, 64),
            (5, 64, 576, 512),
            (5, 65, 576, 512),
            (6, 65, 576, 512),
            (7, 130, 576, 512),
            (5, 130, 574, 512),
            (5, 65, 574, 8),
        ];
        for (case, (nrows, n_kv, qlen, vdim)) in cases.into_iter().enumerate() {
            let qs: Vec<Vec<f32>> = (0..nrows)
                .map(|_| (0..qlen).map(|_| rng.sym(1.0)).collect())
                .collect();
            let keys: Vec<Vec<f32>> = (0..n_kv)
                .map(|_| (0..qlen).map(|_| f16v(rng.sym(1.0))).collect())
                .collect();
            let key_refs: Vec<&[f32]> = keys.iter().map(|k| k.as_slice()).collect();
            let values: Vec<&[f32]> = keys.iter().map(|k| &k[..vdim]).collect();
            let qrefs: Vec<&[f32]> = qs.iter().map(|q| q.as_slice()).collect();
            // Increasing causal bounds: rows have different visible prefixes.
            let vis: Vec<usize> = (0..nrows)
                .map(|i| (((i + 1) * n_kv) / nrows).max(1))
                .collect();
            let sinks: Vec<f32> = (0..nrows).map(|i| (i % 3) as f32 * 0.5 - 0.5).collect();
            let want =
                flash_tiled_head_scalar(&qrefs, &key_refs, &values, &vis, vdim, &sinks, 0.0625);
            let mut kt = KTiles::new(qlen);
            kt.fill(&key_refs);
            let got =
                flash_tiled_head_kt(&qrefs, &kt, &key_refs, &values, &vis, vdim, &sinks, 0.0625);
            for r in 0..nrows {
                for d in 0..vdim {
                    assert_eq!(
                        got[r][d].to_bits(),
                        want[r][d].to_bits(),
                        "case {case} ({nrows} rows, {n_kv} kv, qlen {qlen}, vdim {vdim}) row {r} lane {d}"
                    );
                }
            }
        }
    }
}

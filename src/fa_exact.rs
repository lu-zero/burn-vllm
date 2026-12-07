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

/// One query row of `ggml_compute_forward_flash_attn_ext_tiled`.
///
/// `keys`/`values` are the KV cells in index order (in this model V is a view
/// of K), `masks` the per-cell mask value before the slope (slope is 1 here).
/// The KV tiles are 64-wide chunks of the cell range, as the oracle's loop
/// over `n_kv` columns; tiles whose mask is all `-INFINITY` are skipped.
pub(crate) fn flash_tiled_row(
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

//! Exact port of ggml's CPU flash-attention kernel, `one_chunk` path.
//!
//! Transcribed from the pinned oracle build (aarch64, `-mcpu=ampere1a` with
//! fp16 arithmetic, DotProd and i8mm, SVE disabled):
//!
//! - `ggml_compute_forward_flash_attn_ext_f16_one_chunk` (ops.cpp)
//! - `ggml_flash_attn_ext_reduce_partials` (ops.cpp)
//! - `ggml_compute_forward_flash_attn_ext_f16`'s one-chunk driver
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

/// `HY4_FA_EXACT=1`: route attention rows through this module instead of the
/// default online-softmax loop in `hy4_model::layer_scores`.
///
/// The oracle's per-element arithmetic is a function of the graph shape (its
/// mul_mat picks different kernels for a one-token decode and a multi-token
/// prefill), so exact mode also feeds a prompt shorter than one Q tile
/// (`< 64` tokens) through the batched prefill path as a single batch --
/// mirroring the ubatch the oracle would run. Without that, the Q/K/V the
/// attention sees are already not the oracle's at even prompt lengths (the
/// projections, not the attention, diverge).
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HY4_FA_EXACT").is_some())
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

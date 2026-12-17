//! DSA indexer (C2 owner): top-2048 key selection on the 8 sparse layers
//! (wk, wq_b + qscale, weights_proj, q_input_norm, k_norm, FP8).
//!
//! The public shape is frozen by `super`; C2 adds the weight fields and the
//! selection here.

use anyhow::{Result, bail};

use super::NemoConfig;

/// Indexer weights for one sparse block.
#[derive(Debug, Default)]
pub struct IndexerW;

/// Fills `out` with the selected key positions and returns how many were written.
///
/// `k_cache` is the attention KV cache in the layout C1 fixes; `pos` is the
/// current token position. `out` is sized by the caller and holds at most
/// `cfg.dsa_topk` entries.
pub fn select(
    _cfg: &NemoConfig,
    _w: &IndexerW,
    _x: &[f32],
    _k_cache: &[f32],
    _pos: usize,
    _out: &mut [u32],
) -> Result<usize> {
    bail!("nemochonk: DSA indexer is not implemented yet")
}

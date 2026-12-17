//! Attention blocks (C1 owner): 16 query heads x 256, one KV head, RoPE theta 1e4.
//!
//! The public shape is frozen by `super`; C1 adds the weight fields and the
//! dense/DSA forward here.

use anyhow::{Result, bail};

use super::NemoConfig;

/// Attention weights for one block.
#[derive(Debug, Default)]
pub struct AttnW;

/// Attention decode state: the contiguous KV cache and its position.
#[derive(Debug, Default)]
pub struct AttnState {
    /// Cached keys followed by values; C1 fixes the exact layout.
    pub kv: Vec<f32>,
    /// Number of cached positions (the next write position).
    pub pos: usize,
}

/// One attention block over `x` (`[dim]`), appending position `pos` to `st`.
///
/// `sel` restricts a sparse (DSA) block to the selected key positions; `None`
/// attends to every cached position.
pub fn forward(
    _cfg: &NemoConfig,
    _w: &AttnW,
    _x: &[f32],
    _st: &mut AttnState,
    _pos: usize,
    _sel: Option<&[u32]>,
) -> Result<Vec<f32>> {
    bail!("nemochonk: attention is not implemented yet")
}

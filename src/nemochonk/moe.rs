//! Shortcut/latent MoE blocks (C4 owner): score-space router bias, normalized
//! sigmoid, top-10 of 512 experts, routed scale 3.16, latent up/down and one
//! shared expert.
//!
//! The public shape is frozen by `super`; C4 adds the weight fields and the
//! routing/forward here.

use anyhow::{Result, bail};

use super::NemoConfig;

/// MoE weights for one block.
#[derive(Debug, Default)]
pub struct MoeW;

/// Picks the routed experts for `x` (`[dim]`): ids and normalized weights.
pub fn route(_cfg: &NemoConfig, _x: &[f32]) -> Result<([u32; 10], [f32; 10])> {
    bail!("nemochonk: MoE routing is not implemented yet")
}

/// One MoE block applied to `x` (`[dim]`).
pub fn forward(_cfg: &NemoConfig, _w: &MoeW, _x: &[f32]) -> Result<Vec<f32>> {
    bail!("nemochonk: MoE block is not implemented yet")
}

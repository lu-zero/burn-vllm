//! Dense squared-ReLU FFN (C5 owner) with the tanh clamp at scale 16.
//!
//! The public shape is frozen by `super`; C5 adds the weight fields and the
//! forward here.

use anyhow::{Result, bail};

use super::NemoConfig;

/// Dense FFN weights for one block.
#[derive(Debug, Default)]
pub struct FfnW;

/// One squared-ReLU FFN applied to `x` (`[dim]`).
pub fn forward(_cfg: &NemoConfig, _w: &FfnW, _x: &[f32]) -> Result<Vec<f32>> {
    bail!("nemochonk: dense FFN is not implemented yet")
}

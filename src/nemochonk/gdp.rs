//! GDP delta-product mixer (C3 owner): conv1d, softplus decay, beta and three
//! Householder factors, 24 QK heads x 128 / 24 V heads x 64, Mamba2 output gate.
//!
//! The public shape is frozen by `super`; C3 adds the weight fields and the
//! recurrence here.

use anyhow::{Result, bail};

use super::NemoConfig;

/// GDP mixer weights for one block.
#[derive(Debug, Default)]
pub struct GdpW;

/// GDP recurrent state.
#[derive(Debug, Default)]
pub struct GdpState {
    /// Recurrent SSM state.
    pub ssm: Vec<f32>,
    /// Short-convolution ring buffer (kernel 4).
    pub conv: Vec<f32>,
}

/// One GDP mixer applied to `x` (`[dim]`), advancing `st`.
pub fn forward(_cfg: &NemoConfig, _w: &GdpW, _x: &[f32], _st: &mut GdpState) -> Result<Vec<f32>> {
    bail!("nemochonk: GDP mixer is not implemented yet")
}

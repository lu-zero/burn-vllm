//! Wide residual streams (C6 owner): three streams with read/write/discount
//! logits, retention initialized at 0.999 and max forget 0.1.
//!
//! The public shape is frozen by `super`; C6 adds the stream fields here.

use anyhow::{Result, bail};

/// Wide-residual mixer state.
#[derive(Debug, Default)]
pub struct WideResidual;

impl WideResidual {
    /// Reads the residual handed to the next block.
    pub fn read(&self) -> Result<Vec<f32>> {
        bail!("nemochonk: wide residual is not implemented yet")
    }

    /// Writes `x` into the streams and returns the discounted mix.
    pub fn write(&mut self, _x: &[f32]) -> Result<Vec<f32>> {
        bail!("nemochonk: wide residual is not implemented yet")
    }
}

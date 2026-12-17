//! Decoder assembly (C8 owner): checkpoint loading, the 72-slot walk, the final
//! norm and the untied head.
//!
//! The public surface (`NemoModel`, `forward`, `forward_hidden`) is frozen and
//! re-exported by `super`; this file owns the implementation.

use std::path::Path;

use anyhow::{Result, bail};

use super::{NemoConfig, NemoState};

/// The assembled NemoChonk decoder.
#[derive(Debug, Default)]
pub struct NemoModel {
    /// Runtime hyperparameters shared with every component.
    pub cfg: NemoConfig,
}

impl NemoModel {
    pub fn new(cfg: NemoConfig) -> Self {
        Self { cfg }
    }

    /// Opens a checkpoint directory.
    pub fn load(_dir: &Path) -> Result<Self> {
        bail!("nemochonk: checkpoint loading is not implemented yet")
    }

    /// Runs `tokens` and returns the logits of the last position, `[vocab]`.
    pub fn forward(&mut self, st: &mut NemoState, tokens: &[u32]) -> Result<Vec<f32>> {
        let hidden = self.forward_hidden(st, tokens)?;
        bail!(
            "nemochonk: language-model head is not implemented yet (hidden len {})",
            hidden.len()
        )
    }

    /// Runs `tokens` and returns the last hidden state, `[dim]`.
    pub fn forward_hidden(&mut self, _st: &mut NemoState, _tokens: &[u32]) -> Result<Vec<f32>> {
        bail!("nemochonk: decoder layers are not implemented yet")
    }
}

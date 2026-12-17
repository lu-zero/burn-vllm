//! MTP head (C7 owner): one MoE layer, depth 3, Megatron norms, `mtp_linear`
//! (`eh_proj`), `mtp_norm{,_e,_h}` and its own DSA indexer (no sharing).
//!
//! The public shape is frozen by `super`; C7 adds the weight fields and the
//! draft here.

use anyhow::{Result, bail};

/// MTP head weights.
#[derive(Debug, Default)]
pub struct MtpW;

/// MTP decode state.
#[derive(Debug, Default)]
pub struct MtpState {
    /// Position the drafts are anchored at.
    pub pos: usize,
}

impl MtpState {
    /// Drafts up to `cfg.mtp_depth` tokens from hidden state `h` and the next token.
    pub fn draft(&mut self, _h: &[f32], _next_tok: u32) -> Result<Vec<u32>> {
        bail!("nemochonk: MTP head is not implemented yet")
    }
}

//! Per-sequence state (C8 owner): mixer caches, recurrence and wide-residual streams.
//!
//! The public type is frozen and re-exported by `super`; this file owns the
//! fields. A state is a plain value: `clone` snapshots every cache and
//! recurrence, so restoring the clone rewinds them together (the KV rewind of
//! `docs/kernel-specs.md` §7.9 and the MTP negative control of §7.8).
//!
//! MTP drafting state is not carried here: `MtpState` belongs to the MTP head
//! hook (`super::mtp`) and is advanced by the speculative loop, not by one
//! decoder pass.

use anyhow::Result;

use super::{AttnState, GdpState, NemoConfig, WideResidual};

/// Everything one sequence carries between tokens.
#[derive(Debug, Default)]
pub struct NemoState {
    /// Tokens already fed; the next position to write.
    pub pos: usize,
    /// Per-slot mixer state, indexed like the layer plan (72 slots on NemoChonk).
    pub blocks: Vec<BlockState>,
    /// The wide-residual streams and the logits of the current sublayer.
    pub wide: WideResidual,
}

/// Mixer state of one slot; FFN-only slots leave it at its default.
#[derive(Debug, Default)]
pub struct BlockState {
    /// Attention KV cache (every attention slot, DSA or not).
    pub attn: AttnState,
    /// DSA indexer key cache, position-major `[pos + 1, dsa_head_dim]`.
    pub indexer_keys: Vec<f32>,
    /// GDP recurrence and convolution history.
    pub gdp: GdpState,
}

impl NemoState {
    /// A fresh state for `cfg`: zeroed streams and no cached positions.
    pub fn new(cfg: &NemoConfig) -> Result<Self> {
        Ok(Self {
            pos: 0,
            blocks: (0..cfg.n_layers).map(|_| BlockState::default()).collect(),
            wide: WideResidual::new(cfg)?,
        })
    }
}

impl Clone for NemoState {
    fn clone(&self) -> Self {
        Self {
            pos: self.pos,
            blocks: self.blocks.clone(),
            wide: self.wide.clone(),
        }
    }
}

impl Clone for BlockState {
    fn clone(&self) -> Self {
        Self {
            attn: AttnState {
                kv: self.attn.kv.clone(),
                pos: self.attn.pos,
            },
            indexer_keys: self.indexer_keys.clone(),
            gdp: self.gdp.clone(),
        }
    }
}

//! Per-sequence state (C8 owner): KV caches, GDP recurrence, wide-residual
//! streams and MTP state.
//!
//! The public type is frozen and re-exported by `super`; this file owns the
//! fields.

/// Everything one sequence carries between tokens.
#[derive(Debug, Default)]
pub struct NemoState {
    /// Tokens already fed; the next position to write.
    pub pos: usize,
}

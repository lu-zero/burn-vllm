//! Per-sequence recurrent state for the Olala CPU forward pass.
//!
//! A `MambaState` is kept for every Mamba3-MIMO (M) block and a `TpaState` for
//! every differential-TPA (V) block. `pos` is the absolute 0-based token
//! position and `tokens` records the ids consumed so far (useful when dumping
//! or debugging a generation). All recurrent buffers are zeroed when a new
//! sequence starts at `pos == 0`.

use crate::olala::{config::OlalaConfig, mamba::MambaState, tpa::TpaState};

/// State of one Olala sequence.
pub struct OlalaState {
    /// Mamba recurrent state, indexed by M-layer slot (not physical layer id).
    pub m: Vec<MambaState>,
    /// TPA cache state, indexed by V-layer slot (not physical layer id).
    pub v: Vec<TpaState>,
    /// Next absolute token position.
    pub pos: usize,
    /// Token ids consumed by this state, in order.
    pub tokens: Vec<u32>,
}

impl OlalaState {
    /// Allocate zeroed state for the block layout in `cfg`.
    pub fn new(cfg: &OlalaConfig) -> Self {
        let mut m = Vec::new();
        let mut v = Vec::new();
        for &is_v in &cfg.layer_types {
            if is_v {
                v.push(TpaState::new(cfg));
            } else {
                m.push(MambaState::new(cfg));
            }
        }
        Self {
            m,
            v,
            pos: 0,
            tokens: Vec::new(),
        }
    }

    /// Zero every recurrent buffer and rewind the sequence.
    pub fn reset(&mut self, cfg: &OlalaConfig) {
        for s in &mut self.m {
            *s = MambaState::new(cfg);
        }
        for s in &mut self.v {
            *s = TpaState::new(cfg);
        }
        self.pos = 0;
        self.tokens.clear();
    }

    /// Physical layer id -> `(is_v, slot_in_v_or_m_vec)`.
    ///
    /// The two mixer state vectors are dense (29 M / 7 V for the pinned GGUF),
    /// so a physical layer id cannot be used directly as an index.
    pub fn layer_slot(cfg: &OlalaConfig, layer: usize) -> Option<(bool, usize)> {
        let &is_v = cfg.layer_types.get(layer)?;
        let slot = cfg.layer_types[..layer]
            .iter()
            .filter(|&&other| other == is_v)
            .count();
        Some((is_v, slot))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> OlalaConfig {
        // 6 layers: M M V M V M  -> 4 M slots, 2 V slots.
        OlalaConfig {
            n_layers: 6,
            hidden: 4,
            layer_types: vec![false, false, true, false, true, false],
            ssm_inner: 8,
            ssm_state: 4,
            ssm_dtrank: 2,
            ssm_mimo_r: 2,
            ssm_headdim: 2,
            ssm_n_ang: 1,
            attn_n_heads: 4,
            attn_n_heads_kv: 2,
            ..Default::default()
        }
    }

    #[test]
    fn state_shape_follows_layer_types() {
        let cfg = cfg();
        let st = OlalaState::new(&cfg);
        assert_eq!(st.m.len(), 4);
        assert_eq!(st.v.len(), 2);
        assert_eq!(st.pos, 0);
        assert!(st.tokens.is_empty());
        assert_eq!(
            st.v[0].shift.len(),
            2 * cfg.attn_n_heads_kv * cfg.n_embd_head
        );
        assert!(st.v[0].keys.is_empty() && st.v[0].vals.is_empty());
    }

    #[test]
    fn layer_slot_maps_physical_layers_to_dense_slots() {
        let cfg = cfg();
        let expect = [
            (false, 0),
            (false, 1),
            (true, 0),
            (false, 2),
            (true, 1),
            (false, 3),
        ];
        for (layer, want) in expect.into_iter().enumerate() {
            assert_eq!(OlalaState::layer_slot(&cfg, layer), Some(want));
        }
        assert_eq!(OlalaState::layer_slot(&cfg, 6), None);
    }

    #[test]
    fn reset_rewinds_position_and_tokens() {
        let cfg = cfg();
        let mut st = OlalaState::new(&cfg);
        st.pos = 7;
        st.tokens.extend([1, 2, 3]);
        st.v[0].keys.push(vec![0.0; 2 * cfg.n_embd_head]);
        st.reset(&cfg);
        assert_eq!(st.pos, 0);
        assert!(st.tokens.is_empty());
        assert_eq!(st.m.len(), 4);
        assert_eq!(st.v.len(), 2);
        assert!(st.v[0].keys.is_empty());
    }
}

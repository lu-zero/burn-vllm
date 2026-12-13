//! Olala (`olala` GGUF) configuration parsing and layer-type helpers (P1).
//!
//! Infrastructure only: this module describes the architecture; it does not run a
//! forward pass. The `olala` GGUF has no `vocab_size` KV, so the vocabulary is read
//! from the `token_embd.weight` shape (see `SPEC-weight-mapping.md`).

use anyhow::{Result, bail, ensure};
use lm_loader::gguf::Gguf;

/// Parse `olala.layer_types`: `M` = Mamba3-MIMO, `V` = Differential-TPA attention.
/// The public config stores `true` for V, `false` for M (see `OlalaConfig`).
pub fn parse_layer_types(s: &str, n_layers: usize) -> Result<Vec<bool>> {
    ensure!(
        s.chars().count() == n_layers,
        "olala.layer_types length {} != block_count {n_layers}",
        s.chars().count()
    );
    s.chars()
        .map(|c| match c {
            'M' => Ok(false),
            'V' => Ok(true),
            other => bail!("olala.layer_types: expected 'M' or 'V', got {other:?}"),
        })
        .collect()
}

// Most fields are consumed by the P2 forward lanes, not by the P1 dispatch.
#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub struct OlalaConfig {
    pub n_layers: usize,
    pub hidden: usize,
    /// Fallback: `token_embd.weight` has dims `[hidden, vocab]`.
    pub vocab: usize,
    pub ctx: usize,
    /// Zero on the pinned GGUF: every block has a MoE, never a dense FFN.
    pub dense_ff: usize,
    pub eps: f32,
    /// Query/key/value head dimension (128).
    pub n_embd_head: usize,
    pub slw_wsize: usize,
    pub softcap: f32,
    /// `true` = attention (V) layer, `false` = Mamba (M) layer.
    pub layer_types: Vec<bool>,

    pub attn_n_heads: usize,
    pub attn_n_heads_kv: usize,
    pub attn_n_signal: usize,
    pub attn_n_noise: usize,
    pub attn_rank: usize,

    pub ssm_inner: usize,
    pub ssm_state: usize,
    pub ssm_group: usize,
    pub ssm_dtrank: usize,
    pub ssm_mimo_r: usize,
    pub ssm_headdim: usize,
    pub ssm_n_ang: usize,

    pub moe_n_exp: usize,
    pub moe_topk: usize,
    pub moe_latent: usize,
    pub moe_ff_exp: usize,
    pub moe_ff_shexp: usize,
    pub moe_n_shared: usize,
    pub moe_w_scale: f32,
    /// 2 = sigmoid(logit) + expert bias for gating.
    pub moe_gating: u64,

    pub gate_bias: f32,
    pub zero_centered_gamma: bool,
    pub gate_attn: bool,
    pub gate_gdn: bool,
    pub geodesic_update: bool,
    pub final_norm: bool,
}

impl OlalaConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let p = "olala.";
        let u = |s: &str| g.meta_u64(&format!("{p}{s}")).map(|v| v as usize);
        let f = |s: &str| g.meta_f64(&format!("{p}{s}")).map(|v| v as f32);
        // GGUF bools are stored as u8, which `as_u64` accepts.
        let b = |s: &str| g.meta_u64(&format!("{p}{s}")).map(|v| v != 0);

        let n_layers = u("block_count")?;
        let hidden = u("embedding_length")?;
        let vocab = match g.meta.get(&format!("{p}vocab_size")) {
            Some(_) => u("vocab_size")?,
            None => {
                let embd = g.tensor("token_embd.weight")?;
                ensure!(
                    embd.dims.len() == 2 && embd.dims[0] == hidden as u64,
                    "olala: unexpected token_embd.weight dims {:?}",
                    embd.dims
                );
                embd.dims[1] as usize
            }
        };

        let cfg = Self {
            n_layers,
            hidden,
            vocab,
            ctx: u("context_length")?,
            dense_ff: u("feed_forward_length")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            n_embd_head: u("attention.key_length")?,
            slw_wsize: u("attention.sliding_window")?,
            softcap: f("attn_logit_softcapping")?,
            layer_types: parse_layer_types(g.meta_str(&format!("{p}layer_types"))?, n_layers)?,
            attn_n_heads: u("attention.head_count")?,
            attn_n_heads_kv: u("attention.head_count_kv")?,
            attn_n_signal: u("num_signal_heads")?,
            attn_n_noise: u("num_noise_heads")?,
            attn_rank: u("tpa_rank")?,
            ssm_inner: u("ssm.inner_size")?,
            ssm_state: u("ssm.state_size")?,
            ssm_group: u("ssm.group_count")?,
            ssm_dtrank: u("ssm.time_step_rank")?,
            ssm_mimo_r: u("mamba_mimo_dim")?,
            ssm_headdim: u("mamba_headdim")?,
            ssm_n_ang: u("num_rope_angles")?,
            moe_n_exp: u("expert_count")?,
            moe_topk: u("expert_used_count")?,
            moe_latent: u("moe_latent_size")?,
            moe_ff_exp: u("expert_feed_forward_length")?,
            moe_ff_shexp: u("expert_shared_feed_forward_length")?,
            moe_n_shared: u("expert_shared_count")?,
            moe_w_scale: f("expert_weights_scale")?,
            moe_gating: g.meta_u64(&format!("{p}expert_gating_func"))?,
            gate_bias: f("gate_bias")?,
            zero_centered_gamma: b("zero_centered_gamma")?,
            gate_attn: b("gate_attn")?,
            gate_gdn: b("gate_gdn")?,
            geodesic_update: b("geodesic_update")?,
            final_norm: b("final_norm")?,
        };
        cfg.check()?;
        Ok(cfg)
    }

    fn check(&self) -> Result<()> {
        ensure!(self.n_layers > 0, "olala: empty block_count");
        ensure!(
            self.layer_types.len() == self.n_layers,
            "olala.layer_types len {} != block_count {}",
            self.layer_types.len(),
            self.n_layers
        );
        ensure!(
            self.attn_n_heads == self.attn_n_signal + self.attn_n_noise,
            "olala: head_count {} != signal {} + noise {}",
            self.attn_n_heads,
            self.attn_n_signal,
            self.attn_n_noise
        );
        ensure!(
            self.attn_n_heads_kv == self.attn_n_noise,
            "olala: head_count_kv {} != num_noise_heads {}",
            self.attn_n_heads_kv,
            self.attn_n_noise
        );
        ensure!(
            self.n_embd_head > 0,
            "olala: invalid head dimension {}",
            self.n_embd_head
        );
        ensure!(
            self.ssm_dtrank > 0
                && self.ssm_inner % self.ssm_dtrank == 0
                && self.ssm_dtrank == self.ssm_headdim,
            "olala: invalid SSM head geometry (inner {}, rank {}, headdim {})",
            self.ssm_inner,
            self.ssm_dtrank,
            self.ssm_headdim
        );
        ensure!(
            self.moe_topk > 0 && self.moe_topk <= self.moe_n_exp,
            "olala: invalid expert top-k {}/{}",
            self.moe_topk,
            self.moe_n_exp
        );
        ensure!(
            self.moe_n_shared == 1 && self.moe_latent > 0 && self.attn_rank > 0,
            "olala: unsupported MoE/TPA geometry"
        );
        Ok(())
    }

    /// `true` for Mamba (M) blocks; `layer_types` stores `true` for attention (V).
    #[allow(dead_code)]
    pub fn is_mamba_layer(&self, il: usize) -> Result<bool> {
        ensure!(il < self.n_layers, "olala: layer index {il} out of range");
        Ok(!self.layer_types[il])
    }

    /// Mamba3-MIMO head count: `ssm_inner / ssm_headdim` (48 for the pinned GGUF).
    pub fn ssm_n_heads(&self) -> usize {
        self.ssm_inner / self.ssm_dtrank
    }

    pub fn summary(&self) -> String {
        let v = self.layer_types.iter().filter(|is_v| **is_v).count();
        let m = self.n_layers - v;
        let types: String = self
            .layer_types
            .iter()
            .map(|is_v| if *is_v { 'V' } else { 'M' })
            .collect();
        format!(
            "olala: {} layers ({m} Mamba-MIMO / {v} attention), hidden {}, vocab {}, \
             ctx {}, heads {}/kv{} (signal {}/noise {}), head_dim {}, swa {}, softcap {:.1}, \
             experts {}/{} (+{} shared, ff {}/{}, latent {}), mamba R{} d_state{} H{}, \
             layer_types {}",
            self.n_layers,
            self.hidden,
            self.vocab,
            self.ctx,
            self.attn_n_heads,
            self.attn_n_heads_kv,
            self.attn_n_signal,
            self.attn_n_noise,
            self.n_embd_head,
            self.slw_wsize,
            self.softcap,
            self.moe_topk,
            self.moe_n_exp,
            self.moe_n_shared,
            self.moe_ff_exp,
            self.moe_ff_shexp,
            self.moe_latent,
            self.ssm_mimo_r,
            self.ssm_state,
            self.ssm_n_heads(),
            types
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_types_parse_known_pattern() {
        let kinds = parse_layer_types("MMMMVMMMVM", 10).unwrap();
        assert_eq!(kinds.len(), 10);
        assert_eq!(kinds.iter().filter(|is_v| !**is_v).count(), 8);
        assert_eq!(kinds.iter().filter(|is_v| **is_v).count(), 2);
        let cfg = OlalaConfig {
            n_layers: 10,
            layer_types: kinds,
            ..Default::default()
        };
        assert!(cfg.is_mamba_layer(0).unwrap());
        assert!(!cfg.is_mamba_layer(4).unwrap());
        assert!(cfg.is_mamba_layer(9).unwrap());
        assert!(cfg.is_mamba_layer(10).is_err());
    }

    #[test]
    fn layer_types_reject_bad_input() {
        assert!(parse_layer_types("MMMV", 3).is_err());
        assert!(parse_layer_types("MMMX", 4).is_err());
        assert!(parse_layer_types("mmm", 3).is_err());
        assert!(parse_layer_types("", 1).is_err());
    }
}

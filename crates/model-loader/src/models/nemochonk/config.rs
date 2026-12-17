//! `params.json` of a NemoChonk (Mistral/Megatron-format hybrid decoder) checkpoint.

use std::path::Path;

use serde::Deserialize;

use crate::{Error, Result};

use super::range_err;

/// Top-level model configuration (`params.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkConfig {
    /// Decoder hidden width.
    pub dim: usize,
    /// Number of Megatron tensor slots; mixer and FFN sub-layers share them.
    pub n_layers: usize,
    /// Per-head width; `n_heads * head_dim` is the query width.
    pub head_dim: usize,
    /// Dense FFN / MoE hidden width.
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub vocab_size: usize,
    #[serde(default)]
    pub tied_embeddings: bool,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub ragged_attention: Option<serde_json::Value>,
    #[serde(default)]
    pub nope: Option<String>,
    #[serde(default)]
    pub softmax_tanh_gating: Option<serde_json::Value>,
    #[serde(default)]
    pub llama_4_scaling: Option<serde_json::Value>,
    #[serde(default)]
    pub q_lora_rank: Option<usize>,
    #[serde(default)]
    pub qk_rope_head_dim: Option<usize>,
    #[serde(default)]
    pub qk_nope_head_dim: Option<usize>,
    #[serde(default)]
    pub kv_lora_rank: Option<usize>,
    #[serde(default)]
    pub v_head_dim: Option<usize>,
    #[serde(default)]
    pub ssmax_scaling: bool,
    #[serde(default)]
    pub lerope: bool,
    /// Sparse-attention (DSA) settings of the decoder.
    pub dsa: DsaConfig,
    #[serde(default)]
    pub yarn: Option<serde_json::Value>,
    #[serde(default)]
    pub kv_sharing: Option<serde_json::Value>,
    /// Mixture-of-experts settings.
    pub moe: MoeConfig,
    /// Vision tower settings; the tower is deferred for text-only support.
    pub vision_encoder: VisionEncoderConfig,
    /// Multi-token-prediction head settings.
    pub mtp: MtpConfig,
    /// One character per slot: `M` GDP, `E` MoE, `*` attention, `-` dense FFN.
    pub hybrid_layer_pattern: String,
    pub layer_naming_convention: String,
    pub ffn_type: String,
    pub squared_relu_tanh_clamp_scale: f32,
    #[serde(default)]
    pub unemb_logits_in_fp32: bool,
    /// Gated delta-product mixer settings.
    pub gdp: GdpConfig,
    /// Residual-stream settings.
    pub residual: ResidualConfig,
    /// Block quantization settings.
    pub quantization: QuantizationConfig,
    /// Checkpoint conversion flags.
    pub converted: ConvertedConfig,
}

/// DeepSeek-style sparse attention (DSA) settings.
#[derive(Debug, Clone, Deserialize)]
pub struct DsaConfig {
    /// Number of keys selected per query.
    pub topk: usize,
    /// Indexer head count.
    pub n_heads: usize,
    /// Indexer head width.
    pub head_dim: usize,
    #[serde(default)]
    pub rope_head_dim: usize,
    #[serde(default)]
    pub match_nope: bool,
    #[serde(default)]
    pub ssmax_scaling: bool,
    #[serde(default)]
    pub norm_eps: f32,
    /// One `off`/`full` entry per slot: which layers share the indexer state.
    #[serde(default)]
    pub sharing: Option<String>,
    #[serde(default)]
    pub fp8_indexer: bool,
    #[serde(default)]
    pub fp8_kv_cache: bool,
}

/// Mixture-of-experts settings.
#[derive(Debug, Clone, Deserialize)]
pub struct MoeConfig {
    #[serde(default)]
    pub expert_parallel: usize,
    #[serde(default)]
    pub expert_model_parallel: usize,
    #[serde(default)]
    pub route_every_n: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub num_expert_groups: usize,
    #[serde(default)]
    pub num_expert_groups_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    #[serde(default)]
    pub expert_latent_rms_norm: bool,
    #[serde(default)]
    pub shortcut_moe_pos1: bool,
    #[serde(default)]
    pub experts_fake_quant: Option<String>,
    #[serde(default)]
    pub renorm_strategy: Option<String>,
    #[serde(default)]
    pub use_load_balancing_bias: bool,
    #[serde(default)]
    pub router_bias_space: Option<String>,
}

/// Vision encoder settings (deferred for text-only support).
#[derive(Debug, Clone, Deserialize)]
pub struct VisionEncoderConfig {
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub mm_projector_id: String,
    pub spatial_merge_size: usize,
    pub hidden_size: usize,
    pub num_channels: usize,
    pub image_size: usize,
    pub max_image_size: usize,
    pub patch_size: usize,
    pub rope_theta: f32,
    #[serde(default)]
    pub add_pre_mm_projector_layer_norm: bool,
    #[serde(default)]
    pub adapter_bias: bool,
    #[serde(default)]
    pub projector_gelu_tanh_approximate: bool,
}

/// Multi-token-prediction head settings.
#[derive(Debug, Clone, Deserialize)]
pub struct MtpConfig {
    pub n_layers: usize,
    pub depth: usize,
    #[serde(default)]
    pub ragged_attention: Option<serde_json::Value>,
    #[serde(default)]
    pub target_activation_layers: Option<String>,
    pub norm_strategy: String,
    #[serde(default)]
    pub dspark: Option<serde_json::Value>,
    #[serde(default)]
    pub is_moe: bool,
    #[serde(default)]
    pub nope: Option<String>,
    #[serde(default)]
    pub shortcut_moe: bool,
    pub dsa: DsaConfig,
}

/// Gated delta-product (Householder DeltaNet) mixer settings.
#[derive(Debug, Clone, Deserialize)]
pub struct GdpConfig {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub output_gate: String,
    pub decay: GdpDecayConfig,
    pub num_householder: usize,
}

/// Decay parameterization of the GDP mixer.
#[derive(Debug, Clone, Deserialize)]
pub struct GdpDecayConfig {
    pub activation: String,
    #[serde(default)]
    pub lower_bound: Option<f32>,
}

/// Residual-stream settings.
#[derive(Debug, Clone, Deserialize)]
pub struct ResidualConfig {
    #[serde(default)]
    pub residual_discount: Option<serde_json::Value>,
    pub wide_residual: WideResidualConfig,
}

/// Multi-stream (wide) residual settings.
#[derive(Debug, Clone, Deserialize)]
pub struct WideResidualConfig {
    pub num_residuals: usize,
    #[serde(default)]
    pub wide_embedding: bool,
    pub write_init_scale: f32,
    pub retention: RetentionConfig,
}

/// Per-stream retention bounds of the wide residual.
#[derive(Debug, Clone, Deserialize)]
pub struct RetentionConfig {
    pub init: f32,
    pub max_forget: f32,
}

/// Block quantization settings (FP8 E4M3 weights with UE8M0 scales, MXFP4 experts).
#[derive(Debug, Clone, Deserialize)]
pub struct QuantizationConfig {
    pub qscheme_act: String,
    pub qformat_weight: String,
    #[serde(default)]
    pub qdynamic_act: bool,
    pub qscheme_weight: String,
    #[serde(default)]
    pub use_ue8m0_for_qscales: bool,
    pub block_size_out: usize,
    pub block_size_in: usize,
    #[serde(default)]
    pub quantize_kv_a: bool,
    pub qformat_act: String,
    #[serde(default)]
    pub quantize_attn_projections: bool,
    #[serde(default)]
    pub quantize_indexer_q_projection: bool,
}

/// Checkpoint conversion flags.
#[derive(Debug, Clone, Deserialize)]
pub struct ConvertedConfig {
    #[serde(rename = "PackMxfp4RoutedExperts")]
    pub pack_mxfp4_routed_experts: bool,
}

impl NemoChonkConfig {
    /// Parse `params.json` from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self> {
        serde_json::from_str(json).map_err(|err| super::invalid_json(None, err))
    }

    /// Read and parse a `params.json` file.
    pub fn from_path(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|err| Error::io(Some(path.to_path_buf()), err))?;
        serde_json::from_slice(&bytes).map_err(|err| super::invalid_json(Some(path), err))
    }

    /// Query width (`n_heads * head_dim`).
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Key/value width (`n_kv_heads * head_dim`).
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Slot positions whose DSA indexer sharing entry is `full`.
    pub fn dsa_shared_layers(&self) -> Result<Vec<usize>> {
        let Some(sharing) = &self.dsa.sharing else {
            return Ok(Vec::new());
        };
        let entries: Vec<&str> = sharing.split(',').collect();
        if entries.len() != self.n_layers {
            return Err(range_err(
                "dsa.sharing",
                "one off/full entry per layer slot",
            ));
        }
        let mut shared = Vec::new();
        for (i, entry) in entries.iter().enumerate() {
            match *entry {
                "off" => {}
                "full" => shared.push(i),
                _ => return Err(range_err("dsa.sharing", "only off or full entries")),
            }
        }
        Ok(shared)
    }

    /// Structural range checks; tensor presence is checked by `validate_nemochonk`.
    pub fn validate(&self) -> Result<()> {
        let check = |cond: bool, key: &str, expected: &'static str| -> Result<()> {
            if cond {
                Ok(())
            } else {
                Err(range_err(key, expected))
            }
        };

        check(self.n_layers > 0, "n_layers", "a positive slot count")?;
        check(self.dim > 0, "dim", "a positive hidden width")?;
        check(self.head_dim > 0, "head_dim", "a positive head width")?;
        check(self.n_heads > 0, "n_heads", "a positive head count")?;
        check(
            self.n_kv_heads > 0,
            "n_kv_heads",
            "a positive KV head count",
        )?;
        check(
            self.n_heads.is_multiple_of(self.n_kv_heads),
            "n_heads",
            "a multiple of n_kv_heads",
        )?;
        check(self.hidden_dim > 0, "hidden_dim", "a positive FFN width")?;
        check(
            self.vocab_size > 0,
            "vocab_size",
            "a positive vocabulary size",
        )?;
        check(
            self.max_position_embeddings > 0,
            "max_position_embeddings",
            "a positive context length",
        )?;
        check(
            self.rope_theta.is_finite() && self.rope_theta > 0.0,
            "rope_theta",
            "a positive finite value",
        )?;
        check(
            self.norm_eps.is_finite() && self.norm_eps > 0.0,
            "norm_eps",
            "a positive finite value",
        )?;

        check(self.dsa.topk > 0, "dsa.topk", "a positive top-k")?;
        check(
            self.dsa.topk <= self.max_position_embeddings,
            "dsa.topk",
            "at most max_position_embeddings",
        )?;
        check(self.dsa.n_heads > 0, "dsa.n_heads", "a positive head count")?;
        check(
            self.dsa.head_dim > 0,
            "dsa.head_dim",
            "a positive head width",
        )?;
        self.dsa_shared_layers()?;

        check(
            self.moe.num_experts > 0,
            "moe.num_experts",
            "a positive expert count",
        )?;
        check(
            self.moe.num_experts_per_tok > 0
                && self.moe.num_experts_per_tok <= self.moe.num_experts,
            "moe.num_experts_per_tok",
            "between 1 and num_experts",
        )?;
        check(
            self.moe.num_expert_groups > 0,
            "moe.num_expert_groups",
            "a positive group count",
        )?;
        check(
            self.moe.num_expert_groups_per_tok > 0
                && self.moe.num_expert_groups_per_tok <= self.moe.num_expert_groups,
            "moe.num_expert_groups_per_tok",
            "between 1 and num_expert_groups",
        )?;
        check(
            self.moe.routed_scale.is_finite() && self.moe.routed_scale > 0.0,
            "moe.routed_scale",
            "a positive finite value",
        )?;
        check(
            self.moe.expert_hidden_dim > 0,
            "moe.expert_hidden_dim",
            "a positive width",
        )?;
        check(
            self.moe.expert_latent_dim > 0,
            "moe.expert_latent_dim",
            "a positive width",
        )?;

        check(
            self.gdp.n_qk_heads > 0,
            "gdp.n_qk_heads",
            "a positive head count",
        )?;
        check(
            self.gdp.n_v_heads > 0,
            "gdp.n_v_heads",
            "a positive head count",
        )?;
        check(
            self.gdp.qk_head_dim > 0,
            "gdp.qk_head_dim",
            "a positive head width",
        )?;
        check(
            self.gdp.v_head_dim > 0,
            "gdp.v_head_dim",
            "a positive head width",
        )?;
        check(
            self.gdp.conv_kernel_size > 0,
            "gdp.conv_kernel_size",
            "a positive kernel width",
        )?;
        check(
            self.gdp.num_householder > 0,
            "gdp.num_householder",
            "a positive factor count",
        )?;

        let wide = &self.residual.wide_residual;
        check(
            wide.num_residuals > 0,
            "residual.wide_residual.num_residuals",
            "a positive stream count",
        )?;
        check(
            wide.retention.max_forget > 0.0 && wide.retention.max_forget <= 1.0,
            "residual.wide_residual.retention.max_forget",
            "a value in (0, 1]",
        )?;
        check(
            wide.retention.init > 1.0 - wide.retention.max_forget && wide.retention.init <= 1.0,
            "residual.wide_residual.retention.init",
            "a value in (1 - max_forget, 1]",
        )?;

        check(
            self.quantization.block_size_in > 0,
            "quantization.block_size_in",
            "a positive block width",
        )?;
        check(
            self.quantization.block_size_out > 0,
            "quantization.block_size_out",
            "a positive block width",
        )?;

        let vision = &self.vision_encoder;
        check(
            vision.num_hidden_layers > 0,
            "vision_encoder.num_hidden_layers",
            "a positive layer count",
        )?;
        check(
            vision.hidden_size > 0,
            "vision_encoder.hidden_size",
            "a positive width",
        )?;
        check(
            vision.num_attention_heads > 0
                && vision
                    .hidden_size
                    .is_multiple_of(vision.num_attention_heads),
            "vision_encoder.num_attention_heads",
            "a non-zero divisor of hidden_size",
        )?;
        check(
            vision.intermediate_size > 0,
            "vision_encoder.intermediate_size",
            "a positive width",
        )?;
        check(
            vision.patch_size > 0 && vision.image_size.is_multiple_of(vision.patch_size),
            "vision_encoder.image_size",
            "a multiple of patch_size",
        )?;
        check(
            vision.spatial_merge_size > 0
                && vision
                    .image_size
                    .is_multiple_of(vision.patch_size * vision.spatial_merge_size),
            "vision_encoder.spatial_merge_size",
            "a merge size dividing image_size / patch_size",
        )?;
        check(
            vision.max_image_size >= vision.image_size,
            "vision_encoder.max_image_size",
            "at least image_size",
        )?;
        check(
            vision.num_channels > 0,
            "vision_encoder.num_channels",
            "a positive channel count",
        )?;
        let ids = [
            vision.image_token_id,
            vision.image_break_token_id,
            vision.image_end_token_id,
        ];
        check(
            ids.iter().all(|id| (*id as usize) < self.vocab_size),
            "vision_encoder.image_token_id",
            "below vocab_size",
        )?;
        check(
            ids[0] != ids[1] && ids[0] != ids[2] && ids[1] != ids[2],
            "vision_encoder.image_token_id",
            "distinct image, break and end ids",
        )?;

        if self.mtp.n_layers > 0 {
            check(self.mtp.depth > 0, "mtp.depth", "a positive depth")?;
            check(self.mtp.dsa.topk > 0, "mtp.dsa.topk", "a positive top-k")?;
        }

        check(
            self.hybrid_layer_pattern.chars().count() == self.n_layers,
            "hybrid_layer_pattern",
            "one entry per layer slot",
        )?;
        check(
            self.hybrid_layer_pattern
                .chars()
                .all(|c| matches!(c, 'M' | 'E' | '*' | '-')),
            "hybrid_layer_pattern",
            "only M, E, * and - entries",
        )?;
        check(self.ffn_type == "squared_relu", "ffn_type", "squared_relu")?;
        check(
            self.layer_naming_convention == "megatron",
            "layer_naming_convention",
            "megatron",
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::nemochonk::test_support;

    #[test]
    fn parses_fixture_and_derives_geometry() {
        let cfg = test_support::config();
        cfg.validate().unwrap();
        assert_eq!(cfg.q_dim(), 64);
        assert_eq!(cfg.kv_dim(), 8);
        assert_eq!(cfg.dsa_shared_layers().unwrap(), vec![2]);
        assert_eq!(cfg.moe.num_experts, 2);
        assert!(cfg.converted.pack_mxfp4_routed_experts);
    }

    #[test]
    fn rejects_inconsistent_geometry() {
        let mut cfg = test_support::config();
        cfg.n_kv_heads = 3;
        let err = cfg.validate().unwrap_err();
        assert!(matches!(
            err,
            crate::Error::Validation(crate::ValidationError::MetadataOutOfRange { ref key, .. })
                if key == "n_heads"
        ));

        let mut cfg = test_support::config();
        cfg.hybrid_layer_pattern = "M-*".to_owned();
        let err = cfg.validate().unwrap_err();
        assert!(matches!(
            err,
            crate::Error::Validation(crate::ValidationError::MetadataOutOfRange { ref key, .. })
                if key == "hybrid_layer_pattern"
        ));

        let mut cfg = test_support::config();
        cfg.dsa.sharing = Some("off,full".to_owned());
        assert!(cfg.validate().is_err());

        let mut cfg = test_support::config();
        cfg.moe.num_experts = 0;
        assert!(cfg.validate().is_err());

        // The runtime needs max_forget in (0, 1] and init in (1 - max_forget, 1].
        let mut cfg = test_support::config();
        cfg.residual.wide_residual.retention.max_forget = 0.0;
        assert!(cfg.validate().is_err());
        let mut cfg = test_support::config();
        cfg.residual.wide_residual.retention.init = 0.9;
        assert!(cfg.validate().is_err());
        let mut cfg = test_support::config();
        cfg.residual.wide_residual.retention.init = 0.91;
        cfg.validate().unwrap();
    }

    #[test]
    fn rejects_malformed_json() {
        let err = NemoChonkConfig::from_json_str("{\"dim\": 1}").unwrap_err();
        assert!(matches!(err, crate::Error::Io { .. }));
    }

    /// `NEMOCHONK_DIR` (or the local download) validates the real `params.json`.
    #[test]
    fn real_params_json() {
        let path = test_support::checkpoint_dir().join("params.json");
        if !path.exists() {
            return;
        }
        let cfg = NemoChonkConfig::from_path(&path).unwrap();
        cfg.validate().unwrap();

        assert_eq!(cfg.dim, 3072);
        assert_eq!(cfg.n_layers, 72);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.n_heads, 16);
        assert_eq!(cfg.n_kv_heads, 1);
        assert_eq!(cfg.q_dim(), 4096);
        assert_eq!(cfg.kv_dim(), 256);
        assert_eq!(cfg.vocab_size, 262_144);
        assert_eq!(cfg.dsa.topk, 2048);
        assert_eq!(
            cfg.dsa_shared_layers().unwrap(),
            vec![5, 12, 21, 30, 39, 48, 57, 64]
        );
        assert_eq!(cfg.moe.num_experts, 512);
        assert_eq!(cfg.moe.num_experts_per_tok, 10);
        assert_eq!(cfg.gdp.n_qk_heads, 24);
        assert_eq!(cfg.gdp.num_householder, 3);
        assert_eq!(cfg.vision_encoder.num_hidden_layers, 30);
        assert_eq!(cfg.mtp.depth, 3);
        let pattern = &cfg.hybrid_layer_pattern;
        assert_eq!(pattern.chars().count(), 72);
        assert_eq!(pattern.matches('M').count(), 32);
        assert_eq!(pattern.matches('E').count(), 28);
        assert_eq!(pattern.matches('*').count(), 8);
        assert_eq!(pattern.matches('-').count(), 4);
    }
}

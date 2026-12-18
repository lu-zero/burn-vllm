//! NemoChonk (Mistral/Megatron-format hybrid decoder): `params.json` configuration,
//! the 72-slot layer plan and strict consolidated-index inventory validation.

mod config;
mod gguf;
mod inventory;

pub use config::{
    ConvertedConfig, DsaConfig, GdpConfig, GdpDecayConfig, MoeConfig, MtpConfig, NemoChonkConfig,
    QuantizationConfig, ResidualConfig, RetentionConfig, VisionEncoderConfig, WideResidualConfig,
};
pub use gguf::{GGUF_ARCH, GgufBlockSlot, NemoChonkGguf, NemoChonkGgufConfig};
pub use inventory::{
    INDEX_FILE, IndexMetadata, LayerPlan, LayerSlot, SlotKind, TensorIndex, ValidationMode,
    validate_nemochonk,
};

/// A `MetadataOutOfRange` validation error.
pub(crate) fn range_err(key: impl Into<String>, expected: &'static str) -> crate::Error {
    crate::ValidationError::MetadataOutOfRange {
        key: key.into(),
        expected,
    }
    .into()
}

/// A JSON parse failure attributed to an optional file path.
pub(crate) fn invalid_json(path: Option<&std::path::Path>, err: serde_json::Error) -> crate::Error {
    let source = std::io::Error::new(std::io::ErrorKind::InvalidData, err);
    crate::Error::io(path.map(std::path::Path::to_path_buf), source)
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::path::PathBuf;

    /// Downloaded NemoChonk metadata used by the guarded integration tests.
    pub const REAL_CHECKPOINT_DIR: &str =
        "/mnt/models-3/NemoChonk-Nano/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL";

    /// `NEMOCHONK_DIR` or the local download location.
    pub fn checkpoint_dir() -> PathBuf {
        std::env::var("NEMOCHONK_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(REAL_CHECKPOINT_DIR))
    }

    /// A small synthetic `params.json`: 8 slots, pattern `M-*EMEM-`.
    pub fn config() -> super::NemoChonkConfig {
        super::NemoChonkConfig::from_json_str(FIXTURE_JSON).unwrap()
    }

    const FIXTURE_JSON: &str = r#"{
        "dim": 64,
        "n_layers": 8,
        "head_dim": 8,
        "hidden_dim": 128,
        "n_heads": 8,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 32,
        "tied_embeddings": false,
        "max_position_embeddings": 1024,
        "ragged_attention": null,
        "nope": "nope",
        "softmax_tanh_gating": null,
        "llama_4_scaling": null,
        "q_lora_rank": null,
        "qk_rope_head_dim": null,
        "qk_nope_head_dim": null,
        "kv_lora_rank": null,
        "v_head_dim": null,
        "ssmax_scaling": false,
        "lerope": false,
        "dsa": {
            "topk": 8,
            "n_heads": 2,
            "head_dim": 4,
            "rope_head_dim": 0,
            "match_nope": true,
            "ssmax_scaling": false,
            "norm_eps": 1e-6,
            "sharing": "off,off,full,off,off,off,off,off",
            "fp8_indexer": true,
            "fp8_kv_cache": true
        },
        "yarn": null,
        "kv_sharing": null,
        "moe": {
            "expert_parallel": 1,
            "expert_model_parallel": 1,
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 16,
            "num_shared_experts": 1,
            "expert_latent_dim": 8,
            "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true,
            "router_bias_space": "score"
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "hidden_size": 16,
            "num_channels": 3,
            "image_size": 28,
            "max_image_size": 28,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": true,
            "adapter_bias": false,
            "projector_gelu_tanh_approximate": true
        },
        "mtp": {
            "n_layers": 0,
            "depth": 1,
            "ragged_attention": null,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "dspark": null,
            "is_moe": true,
            "nope": "nope",
            "shortcut_moe": true,
            "dsa": {
                "topk": 8,
                "n_heads": 2,
                "head_dim": 4,
                "rope_head_dim": 0,
                "match_nope": true,
                "ssmax_scaling": false,
                "norm_eps": 1e-6,
                "sharing": null,
                "fp8_indexer": true,
                "fp8_kv_cache": false
            }
        },
        "hybrid_layer_pattern": "M-*EMEM-",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": true,
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 4,
            "v_head_dim": 2,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {
                "activation": "softplus",
                "lower_bound": null
            },
            "num_householder": 3
        },
        "residual": {
            "residual_discount": null,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": false,
                "write_init_scale": 0.01,
                "retention": {
                    "init": 0.999,
                    "max_forget": 0.1
                }
            }
        },
        "quantization": {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": true,
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": true,
            "block_size_out": 1,
            "block_size_in": 32,
            "quantize_kv_a": false,
            "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": true,
            "quantize_indexer_q_projection": true
        },
        "converted": {
            "PackMxfp4RoutedExperts": true
        }
    }"#;
}

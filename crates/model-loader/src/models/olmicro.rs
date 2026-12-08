//! Olmicro (`olmicro`) HuggingFace checkpoint configuration and strict tensor inventory
//! validation.
//!
//! Olmicro is Ai2's hybrid Gated DeltaNet / NoPE attention family. Unlike the GGUF
//! architectures next door, the released checkpoints are HF safetensors with a
//! `config.json`, so this module parses that config and validates the tensor directory of a
//! [`Safetensors`] file.

use std::path::Path;

use crate::error::{Result, SafetensorsError};
use crate::safetensors::Safetensors;

/// Kind of sequence mixer in one Olmicro layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OlmicroLayer {
    /// Gated DeltaNet linear attention.
    Linear,
    /// Causal softmax attention without positional encoding (NoPE).
    Full,
}

/// The architecture-defining fields of an Olmicro checkpoint's `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct OlmicroConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub eps: f32,
    pub embed_norm_eps: f32,
    pub embed_scale: f32,
    pub layer_types: Vec<OlmicroLayer>,
    pub linear_n_k_heads: usize,
    pub linear_n_v_heads: usize,
    pub linear_k_head_dim: usize,
    pub linear_v_head_dim: usize,
    pub linear_conv_kernel: usize,
    pub linear_allow_neg_eigval: bool,
    pub use_attention_gate: bool,
    pub use_head_qk_norm: bool,
    pub tie_word_embeddings: bool,
    pub eos: Option<u32>,
}

impl OlmicroConfig {
    /// Key (and query) width of a GDN layer's projections.
    pub fn key_dim(&self) -> usize {
        self.linear_n_k_heads * self.linear_k_head_dim
    }

    /// Value width of a GDN layer's projections (also the gate and output-norm width).
    pub fn value_dim(&self) -> usize {
        self.linear_n_v_heads * self.linear_v_head_dim
    }

    /// Attention query width of a full-attention layer.
    pub fn attn_q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Attention key/value width of a full-attention layer.
    pub fn attn_kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let text = std::fs::read_to_string(path.as_ref())
            .map_err(|e| crate::error::Error::io(Some(path.as_ref().to_path_buf()), e))?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| SafetensorsError::InvalidHeader(format!("config.json: {e}")))?;
        let what = "config.json".to_owned();
        let invalid =
            |field: &'static str, val: &serde_json::Value| SafetensorsError::InvalidField {
                what: what.clone(),
                field,
                value: val.to_string(),
            };
        let req_usize = |field: &'static str| -> Result<usize> {
            let val = v.get(field).ok_or_else(|| SafetensorsError::MissingField {
                what: what.clone(),
                field,
            })?;
            val.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| invalid(field, val).into())
        };
        let opt_usize = |field: &'static str| -> Result<Option<usize>> {
            v.get(field)
                .map(|val| {
                    val.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| invalid(field, val).into())
                })
                .transpose()
        };
        let opt_f32 = |field: &'static str| -> Result<Option<f32>> {
            v.get(field)
                .map(|val| {
                    val.as_f64()
                        .map(|x| x as f32)
                        .ok_or_else(|| invalid(field, val).into())
                })
                .transpose()
        };
        let opt_bool = |field: &'static str| -> Result<Option<bool>> {
            v.get(field)
                .map(|val| val.as_bool().ok_or_else(|| invalid(field, val).into()))
                .transpose()
        };

        let hidden = req_usize("hidden_size")?;
        let n_heads = req_usize("num_attention_heads")?;
        if n_heads == 0 {
            return Err(SafetensorsError::InvalidField {
                what: what.clone(),
                field: "num_attention_heads",
                value: "0".into(),
            }
            .into());
        }
        let head_dim = opt_usize("head_dim")?.unwrap_or(hidden / n_heads);
        let n_layers = req_usize("num_hidden_layers")?;
        let layer_types: Vec<OlmicroLayer> = match v.get("layer_types") {
            Some(serde_json::Value::Array(types)) => types
                .iter()
                .map(|t| match t.as_str() {
                    Some("linear_attention") => Ok(OlmicroLayer::Linear),
                    Some("full_attention") => Ok(OlmicroLayer::Full),
                    other => Err(SafetensorsError::InvalidField {
                        what: what.clone(),
                        field: "layer_types",
                        value: format!("{other:?}"),
                    }),
                })
                .collect::<std::result::Result<_, _>>()?,
            Some(other) => {
                return Err(SafetensorsError::InvalidField {
                    what: what.clone(),
                    field: "layer_types",
                    value: other.to_string(),
                }
                .into());
            }
            // Same default as the upstream config: every fifth layer is full attention.
            None => (0..n_layers)
                .map(|i| {
                    if i % 5 == 4 {
                        OlmicroLayer::Full
                    } else {
                        OlmicroLayer::Linear
                    }
                })
                .collect(),
        };
        if layer_types.len() != n_layers {
            return Err(SafetensorsError::InvalidField {
                what: what.clone(),
                field: "layer_types",
                value: format!("{} entries for {n_layers} layers", layer_types.len()),
            }
            .into());
        }
        if !layer_types.contains(&OlmicroLayer::Linear)
            || !layer_types.contains(&OlmicroLayer::Full)
        {
            return Err(SafetensorsError::InvalidField {
                what: what.clone(),
                field: "layer_types",
                value: "needs both linear_attention and full_attention layers".into(),
            }
            .into());
        }
        let n_kv_heads = opt_usize("num_key_value_heads")?.unwrap_or(n_heads);
        let linear_k_head_dim = opt_usize("linear_key_head_dim")?.unwrap_or(head_dim);
        let linear_n_k_heads = opt_usize("linear_num_key_heads")?.unwrap_or(n_heads);
        let linear_n_v_heads = opt_usize("linear_num_value_heads")?.unwrap_or(n_heads);
        let linear_v_head_dim =
            opt_usize("linear_value_head_dim")?.unwrap_or(2 * linear_k_head_dim);
        let linear_conv_kernel = opt_usize("linear_conv_kernel_dim")?.unwrap_or(4);
        if n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
            return Err(SafetensorsError::InvalidField {
                what: what.clone(),
                field: "num_key_value_heads",
                value: n_kv_heads.to_string(),
            }
            .into());
        }
        if linear_n_k_heads == 0
            || linear_n_v_heads == 0
            || linear_k_head_dim == 0
            || linear_v_head_dim == 0
            || linear_conv_kernel == 0
        {
            return Err(SafetensorsError::InvalidField {
                what: what.clone(),
                field: "linear_*",
                value: "head counts, head dims and conv kernel must be non-zero".into(),
            }
            .into());
        }
        Ok(Self {
            hidden,
            intermediate: req_usize("intermediate_size")?,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab: req_usize("vocab_size")?,
            eps: opt_f32("rms_norm_eps")?.unwrap_or(1e-6),
            embed_norm_eps: opt_f32("embedding_norm_eps")?.unwrap_or(1e-6),
            embed_scale: opt_f32("embed_scale")?.unwrap_or((hidden as f32).sqrt()),
            layer_types,
            linear_n_k_heads,
            linear_n_v_heads,
            linear_k_head_dim,
            linear_v_head_dim,
            linear_conv_kernel,
            linear_allow_neg_eigval: opt_bool("linear_allow_neg_eigval")?.unwrap_or(true),
            use_attention_gate: opt_bool("use_attention_gate")?.unwrap_or(true),
            use_head_qk_norm: opt_bool("use_head_qk_norm")?.unwrap_or(true),
            tie_word_embeddings: opt_bool("tie_word_embeddings")?.unwrap_or(false),
            // Some configs list several stop ids; the first is the end-of-text one.
            eos: match v.get("eos_token_id") {
                Some(serde_json::Value::Array(ids)) => {
                    ids.first().and_then(|x| x.as_u64()).map(|x| x as u32)
                }
                Some(serde_json::Value::Number(n)) => n.as_u64().map(|x| x as u32),
                _ => None,
            },
        })
    }
}

/// The complete tensor inventory of an Olmicro checkpoint: HF names and shapes.
pub fn olmicro_tensor_inventory(cfg: &OlmicroConfig) -> Vec<(String, Vec<usize>)> {
    let mut expected: Vec<(String, Vec<usize>)> = Vec::new();
    let hidden = cfg.hidden;
    let q_dim = cfg.attn_q_dim();
    let kv_dim = cfg.attn_kv_dim();
    let key_dim = cfg.key_dim();
    let value_dim = cfg.value_dim();
    let inter = cfg.intermediate;

    expected.push(("model.embed_tokens.weight".into(), vec![cfg.vocab, hidden]));
    expected.push(("model.embed_norm.weight".into(), vec![hidden]));
    expected.push(("model.norm.weight".into(), vec![hidden]));
    if !cfg.tie_word_embeddings {
        expected.push(("lm_head.weight".into(), vec![cfg.vocab, hidden]));
    }
    for (i, kind) in cfg.layer_types.iter().enumerate() {
        let b = format!("model.layers.{i}.");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "ffn_layernorm",
            "post_feedforward_layernorm",
        ] {
            expected.push((format!("{b}{norm}.weight"), vec![hidden]));
        }
        expected.push((format!("{b}mlp.gate_proj.weight"), vec![inter, hidden]));
        expected.push((format!("{b}mlp.up_proj.weight"), vec![inter, hidden]));
        expected.push((format!("{b}mlp.down_proj.weight"), vec![hidden, inter]));
        match kind {
            OlmicroLayer::Linear => {
                let p = format!("{b}linear_attn.");
                expected.push((format!("{p}q_proj.weight"), vec![key_dim, hidden]));
                expected.push((format!("{p}k_proj.weight"), vec![key_dim, hidden]));
                expected.push((format!("{p}v_proj.weight"), vec![value_dim, hidden]));
                expected.push((
                    format!("{p}a_proj.weight"),
                    vec![cfg.linear_n_v_heads, hidden],
                ));
                expected.push((
                    format!("{p}b_proj.weight"),
                    vec![cfg.linear_n_v_heads, hidden],
                ));
                expected.push((format!("{p}g_proj.weight"), vec![value_dim, hidden]));
                expected.push((format!("{p}o_proj.weight"), vec![hidden, value_dim]));
                expected.push((format!("{p}o_norm.weight"), vec![cfg.linear_v_head_dim]));
                expected.push((format!("{p}A_log"), vec![cfg.linear_n_v_heads]));
                expected.push((format!("{p}dt_bias"), vec![cfg.linear_n_v_heads]));
                expected.push((
                    format!("{p}q_conv1d.weight"),
                    vec![key_dim, 1, cfg.linear_conv_kernel],
                ));
                expected.push((
                    format!("{p}k_conv1d.weight"),
                    vec![key_dim, 1, cfg.linear_conv_kernel],
                ));
                expected.push((
                    format!("{p}v_conv1d.weight"),
                    vec![value_dim, 1, cfg.linear_conv_kernel],
                ));
            }
            OlmicroLayer::Full => {
                let p = format!("{b}self_attn.");
                expected.push((format!("{p}q_proj.weight"), vec![q_dim, hidden]));
                expected.push((format!("{p}k_proj.weight"), vec![kv_dim, hidden]));
                expected.push((format!("{p}v_proj.weight"), vec![kv_dim, hidden]));
                expected.push((format!("{p}o_proj.weight"), vec![hidden, q_dim]));
                let norm_dim = if cfg.use_head_qk_norm {
                    cfg.head_dim
                } else {
                    q_dim
                };
                expected.push((format!("{p}q_norm.weight"), vec![norm_dim]));
                expected.push((
                    format!("{p}k_norm.weight"),
                    vec![if cfg.use_head_qk_norm {
                        cfg.head_dim
                    } else {
                        kv_dim
                    }],
                ));
                if cfg.use_attention_gate {
                    expected.push((format!("{p}attn_gate.weight"), vec![q_dim, hidden]));
                }
            }
        }
    }
    expected
}

/// Validate the tensor directory of an Olmicro checkpoint against its config.
///
/// Every expected tensor must be present with the exact HF shape, and any tensor the
/// architecture does not name is rejected, mirroring the strict GGUF inventory checks.
pub fn validate_olmicro(st: &Safetensors, cfg: &OlmicroConfig) -> Result<()> {
    let expected = olmicro_tensor_inventory(cfg);
    for (name, shape) in &expected {
        let t = st.tensor(name)?;
        if &t.shape != shape {
            return Err(SafetensorsError::ShapeMismatch {
                name: name.clone(),
                expected: shape.clone(),
                actual: t.shape.clone(),
            }
            .into());
        }
    }
    let mut allowed: std::collections::BTreeSet<&str> =
        expected.iter().map(|(n, _)| n.as_str()).collect();
    // Tied checkpoints may still ship an lm_head copy; accept it either way.
    allowed.insert("lm_head.weight");
    for name in st.names() {
        if !allowed.contains(name) {
            return Err(SafetensorsError::UnexpectedTensor {
                name: name.to_owned(),
            }
            .into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = r#"{
        "hidden_size": 640,
        "intermediate_size": 5120,
        "num_hidden_layers": 10,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 100352,
        "rms_norm_eps": 1e-6,
        "embedding_norm_eps": 1e-6,
        "embed_scale": 25.298221281347036,
        "layer_types": ["linear_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","linear_attention","full_attention"],
        "linear_num_key_heads": 8,
        "linear_num_value_heads": 8,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 256,
        "linear_conv_kernel_dim": 4,
        "linear_allow_neg_eigval": true,
        "use_attention_gate": true,
        "use_head_qk_norm": true,
        "tie_word_embeddings": false,
        "eos_token_id": 100257
    }"#;

    #[test]
    fn parses_the_275m_config() {
        let cfg = OlmicroConfig::from_json_str(CONFIG).unwrap();
        assert_eq!(cfg.hidden, 640);
        assert_eq!(cfg.n_layers, 10);
        assert_eq!(cfg.key_dim(), 1024);
        assert_eq!(cfg.value_dim(), 2048);
        assert_eq!(cfg.layer_types[4], OlmicroLayer::Full);
        assert_eq!(cfg.layer_types[0], OlmicroLayer::Linear);
        assert_eq!(cfg.eos, Some(100257));
    }

    #[test]
    fn defaults_match_upstream() {
        let json = r#"{"hidden_size":640,"intermediate_size":5120,"num_hidden_layers":10,
            "num_attention_heads":8,"vocab_size":100352}"#;
        let cfg = OlmicroConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.head_dim, 80);
        assert_eq!(cfg.linear_v_head_dim, 160);
        assert_eq!(cfg.layer_types[4], OlmicroLayer::Full);
        assert_eq!(cfg.embed_scale, (640f32).sqrt());
        assert!(cfg.linear_allow_neg_eigval);
    }

    #[test]
    fn rejects_a_bad_layer_mix() {
        let json = r#"{"hidden_size":8,"intermediate_size":8,"num_hidden_layers":2,
            "num_attention_heads":1,"vocab_size":8,
            "layer_types":["full_attention","full_attention"]}"#;
        assert!(OlmicroConfig::from_json_str(json).is_err());
    }

    #[test]
    fn rejects_missing_fields() {
        assert!(OlmicroConfig::from_json_str(r#"{"hidden_size":8}"#).is_err());
    }
}

//! Bienenelfe-1 (`bienenelfe1`) configuration and strict GGUF inventory validation.
//!
//! Bienenelfe-1 is a sparse mixture-of-experts decoder with hybrid attention:
//! four sliding-window layers followed by one full-attention layer. Sliding
//! layers apply RoPE; full-attention layers are NoPE. Each layer routes to
//! `expert_used_count` of `expert_count` sigmoid-gated experts and adds one
//! shared expert.

use crate::{GgmlType, Gguf, Result, ValidationError};

/// Expert-router activation selected by `bienenelfe1.expert_gating_func`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertGating {
    /// `1`: softmax over the router logits.
    Softmax,
    /// `2`: sigmoid over the router logits (Bienenelfe-1).
    Sigmoid,
    /// `3`: softmax applied to the router weights instead of the logits.
    SoftmaxWeight,
    /// `4`: `sqrt(softplus(x))`.
    SqrtSoftplus,
}

impl ExpertGating {
    fn from_u64(value: u64) -> Option<Self> {
        match value {
            1 => Some(Self::Softmax),
            2 => Some(Self::Sigmoid),
            3 => Some(Self::SoftmaxWeight),
            4 => Some(Self::SqrtSoftplus),
            _ => None,
        }
    }
}

/// Parsed `bienenelfe1.*` GGUF metadata.
#[derive(Debug, Clone)]
pub struct BienenelfeConfig {
    // Model dimensions.
    /// Number of transformer layers (`block_count`).
    pub n_layers: usize,
    /// Residual-stream width (`embedding_length`).
    pub hidden: usize,
    /// Padded token-embedding rows (`vocab_size`).
    pub vocab: usize,
    /// Dense feed-forward width (`feed_forward_length`). The sparse graph uses
    /// [`Self::expert_ff`] and [`Self::shared_expert_ff`] instead.
    pub ff: usize,
    /// Maximum trained context length (`context_length`).
    pub context_length: usize,

    // Attention.
    /// Query heads (`attention.head_count`).
    pub n_heads: usize,
    /// Key/value heads (`attention.head_count_kv`).
    pub n_kv_heads: usize,
    /// Per-head key/query width (`attention.key_length`).
    pub head_dim: usize,
    /// Per-head value width (`attention.value_length`).
    pub value_dim: usize,
    /// Rotary width (`rope.dimension_count`).
    pub rope_dim: usize,
    /// RoPE base frequency (`rope.freq_base`).
    pub rope_theta: f32,
    /// Sliding-window width (`attention.sliding_window`).
    pub sliding_window: usize,
    /// Per-layer sliding-window mask (`attention.sliding_window_pattern`):
    /// `true` = sliding-window attention with RoPE, `false` = full attention (NoPE).
    pub sliding_window_pattern: Vec<bool>,
    /// RMS-norm epsilon (`attention.layer_norm_rms_epsilon`).
    pub eps: f32,

    // Sparse mixture of experts.
    /// Total routed experts per layer (`expert_count`).
    pub n_experts: usize,
    /// Experts selected per token (`expert_used_count`).
    pub n_expert_used: usize,
    /// Always-on shared experts per layer (`expert_shared_count`).
    pub n_expert_shared: usize,
    /// Per-expert feed-forward width (`expert_feed_forward_length`).
    pub expert_ff: usize,
    /// Shared-expert feed-forward width (`expert_shared_feed_forward_length`).
    pub shared_expert_ff: usize,
    /// Whether selected expert weights are renormalized (`expert_weights_norm`).
    pub expert_weights_norm: bool,
    /// Router activation (`expert_gating_func`).
    pub expert_gating: ExpertGating,
}

impl BienenelfeConfig {
    /// Parse the `bienenelfe1.*` metadata and check its internal consistency.
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let p = "bienenelfe1.";
        let u = |s: &str| g.meta_usize(&format!("{p}{s}"));
        let f = |s: &str| g.meta_f64(&format!("{p}{s}")).map(|v| v as f32);

        let pattern_key = format!("{p}attention.sliding_window_pattern");
        let sliding_window_pattern = g
            .meta_array(&pattern_key)?
            .iter()
            .map(|v| {
                v.as_bool()
                    .ok_or_else(|| ValidationError::MetadataTypeMismatch {
                        key: pattern_key.clone(),
                        expected: "bool array",
                        actual: v.kind(),
                    })
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let gating_raw = u("expert_gating_func")? as u64;
        let expert_gating = ExpertGating::from_u64(gating_raw).ok_or_else(|| {
            ValidationError::MetadataOutOfRange {
                key: format!("{p}expert_gating_func"),
                expected: "1 (softmax), 2 (sigmoid), 3 (softmax weight) or 4 (sqrt softplus)",
            }
        })?;

        let cfg = Self {
            n_layers: u("block_count")?,
            hidden: u("embedding_length")?,
            vocab: u("vocab_size")?,
            ff: u("feed_forward_length")?,
            context_length: u("context_length")?,
            n_heads: u("attention.head_count")?,
            n_kv_heads: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            value_dim: u("attention.value_length")?,
            rope_dim: u("rope.dimension_count")?,
            rope_theta: f("rope.freq_base")?,
            sliding_window: u("attention.sliding_window")?,
            sliding_window_pattern,
            eps: f("attention.layer_norm_rms_epsilon")?,
            n_experts: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            n_expert_shared: u("expert_shared_count")?,
            expert_ff: u("expert_feed_forward_length")?,
            shared_expert_ff: u("expert_shared_feed_forward_length")?,
            expert_weights_norm: g.meta_bool(&format!("{p}expert_weights_norm"))?,
            expert_gating,
        };

        let out_of_range = |key: &str, expected: &'static str| -> Result<()> {
            Err(ValidationError::MetadataOutOfRange {
                key: format!("{p}{key}"),
                expected,
            }
            .into())
        };

        if cfg.n_layers == 0 {
            out_of_range("block_count", "a non-zero layer count")?;
        }
        if cfg.hidden == 0 || cfg.vocab == 0 {
            out_of_range(
                "embedding_length",
                "non-zero embedding and vocabulary sizes",
            )?;
        }
        if cfg.n_heads == 0 || cfg.n_kv_heads == 0 || !cfg.n_heads.is_multiple_of(cfg.n_kv_heads) {
            out_of_range(
                "attention.head_count",
                "a multiple of attention.head_count_kv",
            )?;
        }
        if cfg.head_dim == 0 || cfg.value_dim == 0 {
            out_of_range(
                "attention.key_length",
                "non-zero attention.key_length/value_length",
            )?;
        }
        if cfg.rope_dim == 0 || cfg.rope_dim > cfg.head_dim || !cfg.rope_dim.is_multiple_of(2) {
            out_of_range(
                "rope.dimension_count",
                "an even value no larger than head_dim",
            )?;
        }
        if cfg.sliding_window == 0 {
            out_of_range("attention.sliding_window", "a non-zero sliding window")?;
        }
        if cfg.sliding_window_pattern.len() != cfg.n_layers {
            out_of_range(
                "attention.sliding_window_pattern",
                "one entry per layer (block_count)",
            )?;
        }
        if cfg.n_experts == 0 || cfg.n_expert_used == 0 || cfg.n_expert_used > cfg.n_experts {
            out_of_range("expert_used_count", "between 1 and expert_count")?;
        }
        if cfg.n_expert_shared != 1 {
            out_of_range("expert_shared_count", "exactly one shared expert")?;
        }
        if cfg.expert_ff == 0 || cfg.shared_expert_ff == 0 {
            out_of_range(
                "expert_feed_forward_length",
                "non-zero expert and shared-expert feed-forward widths",
            )?;
        }

        Ok(cfg)
    }

    /// Query width of the attention projection (`n_heads * head_dim`).
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Key width of the attention projection (`n_kv_heads * head_dim`).
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Value width of the attention projection (`n_kv_heads * value_dim`).
    pub fn v_dim(&self) -> usize {
        self.n_kv_heads * self.value_dim
    }

    /// Whether `layer` uses sliding-window attention.
    ///
    /// Bienenelfe-1 alternates four sliding-window layers with one full-attention
    /// layer, as encoded in `attention.sliding_window_pattern`. Sliding layers
    /// also apply RoPE; full-attention layers are NoPE.
    pub fn is_swa(&self, layer: usize) -> bool {
        self.sliding_window_pattern
            .get(layer)
            .copied()
            .unwrap_or(false)
    }
}

/// Validate the global and per-layer tensor inventory of a Bienenelfe-1 checkpoint.
pub fn validate_bienenelfe(g: &Gguf) -> Result<BienenelfeConfig> {
    g.require_model_file()?;
    g.require_architecture(&["bienenelfe1"])?;
    let cfg = BienenelfeConfig::from_gguf(g)?;
    let mut session = g.session();

    let hidden = cfg.hidden as u64;
    let vocab = cfg.vocab as u64;
    let q_dim = cfg.q_dim() as u64;
    let k_dim = cfg.kv_dim() as u64;
    let v_dim = cfg.v_dim() as u64;
    let head_dim = cfg.head_dim as u64;
    let n_experts = cfg.n_experts as u64;
    let expert_ff = cfg.expert_ff as u64;
    let shared_ff = cfg.shared_expert_ff as u64;

    // Embedding and output head (`tie_word_embeddings` is false).
    session.take_with_shape("token_embd.weight", &[hidden, vocab])?;
    session.take_expect("output_norm.weight", &[hidden], &[GgmlType::F32])?;
    session.take_with_shape("output.weight", &[hidden, vocab])?;

    for i in 0..cfg.n_layers {
        let b = format!("blk.{i}.");

        // Attention: QKV projections, output projection, QK-norm.
        session.take_expect(&format!("{b}attn_norm.weight"), &[hidden], &[GgmlType::F32])?;
        session.take_with_shape(&format!("{b}attn_q.weight"), &[hidden, q_dim])?;
        session.take_with_shape(&format!("{b}attn_k.weight"), &[hidden, k_dim])?;
        session.take_with_shape(&format!("{b}attn_v.weight"), &[hidden, v_dim])?;
        session.take_with_shape(&format!("{b}attn_output.weight"), &[q_dim, hidden])?;
        session.take_expect(
            &format!("{b}attn_q_norm.weight"),
            &[head_dim],
            &[GgmlType::F32],
        )?;
        session.take_expect(
            &format!("{b}attn_k_norm.weight"),
            &[head_dim],
            &[GgmlType::F32],
        )?;
        session.take_expect(
            &format!("{b}post_attention_norm.weight"),
            &[hidden],
            &[GgmlType::F32],
        )?;

        // Mixture of experts: router, selection bias, routed and shared experts.
        session.take_expect(&format!("{b}ffn_norm.weight"), &[hidden], &[GgmlType::F32])?;
        session.take_expect(
            &format!("{b}ffn_gate_inp.weight"),
            &[hidden, n_experts],
            &[GgmlType::F32],
        )?;
        session.take_expect(
            &format!("{b}exp_probs_b.bias"),
            &[n_experts],
            &[GgmlType::F32],
        )?;
        session.take_with_shape(
            &format!("{b}ffn_gate_exps.weight"),
            &[hidden, expert_ff, n_experts],
        )?;
        session.take_with_shape(
            &format!("{b}ffn_up_exps.weight"),
            &[hidden, expert_ff, n_experts],
        )?;
        session.take_with_shape(
            &format!("{b}ffn_down_exps.weight"),
            &[expert_ff, hidden, n_experts],
        )?;
        session.take_with_shape(&format!("{b}ffn_gate_shexp.weight"), &[hidden, shared_ff])?;
        session.take_with_shape(&format!("{b}ffn_up_shexp.weight"), &[hidden, shared_ff])?;
        session.take_with_shape(&format!("{b}ffn_down_shexp.weight"), &[shared_ff, hidden])?;
        session.take_expect(
            &format!("{b}post_ffw_norm.weight"),
            &[hidden],
            &[GgmlType::F32],
        )?;
    }

    session.finish()?;
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const ARTIFACT: &str =
        "/mnt/models/Aleph-Alpha-Bienenelfe-Mini-GGUF/Bienenelfe-Mini-IQ3_XXS.gguf";

    /// Build a tiny valid Bienenelfe-1 GGUF (5 layers, every tensor F32).
    fn build_minimal_bienenelfe(extra_tensor: Option<(&str, &[u64])>) -> Vec<u8> {
        fn push_str(out: &mut Vec<u8>, s: &str) {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }

        let mut arch = Vec::new();
        push_str(&mut arch, "bienenelfe1");
        let mut meta: Vec<(&str, u32, Vec<u8>)> = vec![
            ("general.architecture", 8, arch),
            ("bienenelfe1.block_count", 4, 5u32.to_le_bytes().to_vec()),
            (
                "bienenelfe1.context_length",
                4,
                128u32.to_le_bytes().to_vec(),
            ),
            (
                "bienenelfe1.embedding_length",
                4,
                32u32.to_le_bytes().to_vec(),
            ),
            (
                "bienenelfe1.feed_forward_length",
                4,
                64u32.to_le_bytes().to_vec(),
            ),
            (
                "bienenelfe1.attention.head_count",
                4,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "bienenelfe1.attention.head_count_kv",
                4,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "bienenelfe1.attention.key_length",
                4,
                8u32.to_le_bytes().to_vec(),
            ),
            (
                "bienenelfe1.attention.value_length",
                4,
                8u32.to_le_bytes().to_vec(),
            ),
            ("bienenelfe1.vocab_size", 4, 16u32.to_le_bytes().to_vec()),
            (
                "bienenelfe1.rope.dimension_count",
                4,
                8u32.to_le_bytes().to_vec(),
            ),
            (
                "bienenelfe1.rope.freq_base",
                6,
                10_000.0f32.to_le_bytes().to_vec(),
            ),
            (
                "bienenelfe1.attention.layer_norm_rms_epsilon",
                6,
                1e-6f32.to_le_bytes().to_vec(),
            ),
            ("bienenelfe1.expert_count", 4, 4u32.to_le_bytes().to_vec()),
            (
                "bienenelfe1.expert_used_count",
                4,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "bienenelfe1.expert_shared_count",
                4,
                1u32.to_le_bytes().to_vec(),
            ),
            (
                "bienenelfe1.expert_feed_forward_length",
                4,
                16u32.to_le_bytes().to_vec(),
            ),
            (
                "bienenelfe1.expert_shared_feed_forward_length",
                4,
                16u32.to_le_bytes().to_vec(),
            ),
            ("bienenelfe1.expert_weights_norm", 7, vec![0]),
            (
                "bienenelfe1.attention.sliding_window",
                4,
                8u32.to_le_bytes().to_vec(),
            ),
            (
                "bienenelfe1.expert_gating_func",
                4,
                2u32.to_le_bytes().to_vec(),
            ),
        ];
        // 4 sliding-window layers followed by 1 full-attention layer.
        let pattern = [true, true, true, true, false];
        let mut payload = Vec::new();
        payload.extend_from_slice(&7u32.to_le_bytes()); // bool array
        payload.extend_from_slice(&(pattern.len() as u64).to_le_bytes());
        payload.extend(pattern.iter().map(|&b| b as u8));
        meta.push(("bienenelfe1.attention.sliding_window_pattern", 9, payload));

        let mut tensors: Vec<(String, Vec<u64>)> = vec![
            ("token_embd.weight".into(), vec![32, 16]),
            ("output_norm.weight".into(), vec![32]),
            ("output.weight".into(), vec![32, 16]),
        ];
        for i in 0..5u64 {
            let b = format!("blk.{i}.");
            let per_layer: Vec<(String, Vec<u64>)> = vec![
                (format!("{b}attn_norm.weight"), vec![32]),
                (format!("{b}attn_q.weight"), vec![32, 32]),
                (format!("{b}attn_k.weight"), vec![32, 16]),
                (format!("{b}attn_v.weight"), vec![32, 16]),
                (format!("{b}attn_output.weight"), vec![32, 32]),
                (format!("{b}attn_q_norm.weight"), vec![8]),
                (format!("{b}attn_k_norm.weight"), vec![8]),
                (format!("{b}post_attention_norm.weight"), vec![32]),
                (format!("{b}ffn_norm.weight"), vec![32]),
                (format!("{b}ffn_gate_inp.weight"), vec![32, 4]),
                (format!("{b}exp_probs_b.bias"), vec![4]),
                (format!("{b}ffn_gate_exps.weight"), vec![32, 16, 4]),
                (format!("{b}ffn_up_exps.weight"), vec![32, 16, 4]),
                (format!("{b}ffn_down_exps.weight"), vec![16, 32, 4]),
                (format!("{b}ffn_gate_shexp.weight"), vec![32, 16]),
                (format!("{b}ffn_up_shexp.weight"), vec![32, 16]),
                (format!("{b}ffn_down_shexp.weight"), vec![16, 32]),
                (format!("{b}post_ffw_norm.weight"), vec![32]),
            ];
            tensors.extend(per_layer);
        }
        if let Some((name, dims)) = extra_tensor {
            tensors.push((name.to_owned(), dims.to_vec()));
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (k, tag, payload) in &meta {
            push_str(&mut out, k);
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(payload);
        }
        let mut off = 0u64;
        for (name, dims) in &tensors {
            push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&GgmlType::F32.to_u32().to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            let nbytes = dims.iter().product::<u64>() * 4;
            let rem = nbytes % 32;
            off += if rem == 0 {
                nbytes
            } else {
                nbytes + (32 - rem)
            };
        }
        let rem = out.len() % 32;
        if rem != 0 {
            out.resize(out.len() + (32 - rem), 0);
        }
        out.resize(out.len() + off as usize, 0);
        out
    }

    #[test]
    fn parses_config_and_sliding_window_pattern() {
        let g = Gguf::from_bytes(build_minimal_bienenelfe(None)).unwrap();
        let cfg = BienenelfeConfig::from_gguf(&g).unwrap();

        assert_eq!(cfg.n_layers, 5);
        assert_eq!(cfg.hidden, 32);
        assert_eq!(cfg.vocab, 16);
        assert_eq!(cfg.n_heads, 4);
        assert_eq!(cfg.n_kv_heads, 2);
        assert_eq!(cfg.head_dim, 8);
        assert_eq!(cfg.value_dim, 8);
        assert_eq!(cfg.n_experts, 4);
        assert_eq!(cfg.n_expert_used, 2);
        assert_eq!(cfg.n_expert_shared, 1);
        assert_eq!(cfg.expert_ff, 16);
        assert_eq!(cfg.shared_expert_ff, 16);
        assert!(!cfg.expert_weights_norm);
        assert_eq!(cfg.expert_gating, ExpertGating::Sigmoid);
        assert_eq!(cfg.q_dim(), 32);
        assert_eq!(cfg.kv_dim(), 16);
        assert_eq!(cfg.v_dim(), 16);

        for layer in 0..4 {
            assert!(cfg.is_swa(layer), "layer {layer} should be sliding-window");
        }
        assert!(!cfg.is_swa(4), "layer 4 should be full attention");
        assert!(
            !cfg.is_swa(5),
            "out-of-range layers default to full attention"
        );
    }

    #[test]
    fn validates_full_inventory_and_rejects_strays() {
        let g = Gguf::from_bytes(build_minimal_bienenelfe(None)).unwrap();
        let cfg = validate_bienenelfe(&g).unwrap();
        assert_eq!(cfg.n_experts, 4);

        let g_extra =
            Gguf::from_bytes(build_minimal_bienenelfe(Some(("stray.weight", &[32])))).unwrap();
        let err = validate_bienenelfe(&g_extra).unwrap_err();
        assert!(matches!(
            err,
            crate::Error::Validation(ValidationError::UnconsumedTensors { ref tensors })
                if tensors == &vec!["stray.weight".to_owned()]
        ));
    }

    #[test]
    fn bienenelfe_mini_iq3_xxs_validates() {
        let path = Path::new(ARTIFACT);
        if !path.exists() {
            eprintln!(
                "skipping: Bienenelfe-Mini GGUF not present at {}",
                path.display()
            );
            return;
        }
        let g = Gguf::open(path).unwrap();
        let cfg = validate_bienenelfe(&g).unwrap();
        println!("{cfg:#?}");

        assert_eq!(cfg.n_layers, 50);
        assert_eq!(cfg.hidden, 1024);
        assert_eq!(cfg.vocab, 128000);
        assert_eq!(cfg.n_heads, 20);
        assert_eq!(cfg.n_kv_heads, 2);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.n_experts, 384);
        assert_eq!(cfg.n_expert_used, 6);
        assert_eq!(cfg.n_expert_shared, 1);
        assert_eq!(cfg.expert_ff, 192);
        assert_eq!(cfg.shared_expert_ff, 192);
        assert_eq!(cfg.sliding_window, 513);
        assert_eq!(cfg.sliding_window_pattern.len(), 50);
        assert!(cfg.is_swa(0));
        assert!(!cfg.is_swa(4));
    }
}

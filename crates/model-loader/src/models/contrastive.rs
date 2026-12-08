//! Mistral Multimodal Embed (Clipstral, `mistral_contrastive`): dual text/vision encoder
//! configuration and strict tensor inventory validation.
//!
//! The published GGUF carries no `mistral_contrastive.*` hyperparameter metadata (only
//! `general.*` entries), so structural fields — layer counts, widths, vocabulary,
//! intermediate sizes, patch geometry — are inferred from tensor shapes, and the head
//! geometry / RoPE bases come from the upstream `config.json` values, each cross-checked
//! against those shapes (every mismatch is a hard error).

use crate::{Gguf, Result, ValidationError};

/// Configuration of the three towers and the shared projection space.
///
/// - Text tower: causal Llama-style encoder (RoPE, SwiGLU), EOS-token pooling.
/// - Vision tower: ViT with 2D RoPE, 2x2 patch merging, amax pooling over merged tokens.
/// - Temporal encoder: pre-norm LayerNorm blocks attending across all frames' merged
///   tokens jointly (video path); absent when `temporal_layers == 0`.
#[derive(Debug, Clone)]
pub struct ContrastiveConfig {
    // Text tower (`text_model.*`).
    pub text_layers: usize,
    pub text_hidden: usize,
    pub text_heads: usize,
    pub text_head_dim: usize,
    pub text_inter: usize,
    pub vocab: usize,
    pub text_rope_theta: f32,
    /// Token whose hidden state is pooled into the text embedding.
    pub eos_token: u32,
    /// Shared embedding width (both towers' `*_projection` output).
    pub proj_dim: usize,
    // Vision tower (`vision_model.*`).
    pub vision_layers: usize,
    pub vision_dim: usize,
    pub vision_heads: usize,
    pub vision_head_dim: usize,
    pub vision_inter: usize,
    /// Patch convolution kernel (and stride) in pixels.
    pub patch: usize,
    /// Patch-merging factor per axis (2 -> 2x2 patches per merged token).
    pub spatial_merge: usize,
    pub vision_rope_theta: f32,
    /// RMSNorm epsilon, shared by text and vision towers.
    pub eps: f32,
    // Temporal encoder (`temporal_encoder.*`), zero when the checkpoint has none.
    pub temporal_layers: usize,
    pub temporal_heads: usize,
    pub temporal_rope_theta: f32,
}

// Upstream `config.json` values tensor shapes cannot pin down; the head splits are
// re-checked against the inferred widths in `from_gguf`.
const TEXT_HEAD_DIM: usize = 128;
const VISION_HEAD_DIM: usize = 128;
const TEMPORAL_HEADS: usize = 8;
const TEXT_ROPE_THETA: f32 = 1_000_000.0;
const VISION_ROPE_THETA: f32 = 10_000.0;
const TEMPORAL_ROPE_THETA: f32 = 10_000.0;
const NORM_EPS: f32 = 1e-5;
const EOS_TOKEN: u32 = 2;

/// Highest `{prefix}{i}.` layer index present in the file.
fn max_layer(g: &Gguf, prefix: &str) -> Option<usize> {
    let mut max = None;
    for name in g.tensors.keys() {
        let Some(rest) = name.strip_prefix(prefix) else {
            continue;
        };
        let Some((head, _)) = rest.split_once('.') else {
            continue;
        };
        if let Ok(i) = head.parse::<usize>() {
            max = Some(max.map_or(i, |m: usize| m.max(i)));
        }
    }
    max
}

/// Rank-2 `[k, n]` dimensions of a tensor (k contiguous, n rows).
fn dims2(g: &Gguf, name: &str) -> Result<(usize, usize)> {
    let t = g.tensor_with_rank(name, 2)?;
    Ok((t.dims[0] as usize, t.dims[1] as usize))
}

impl ContrastiveConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        g.require_model_file()?;
        g.require_architecture(&["mistral_contrastive"])?;

        let text_layers = max_layer(g, "text_model.layers.").map(|m| m + 1).ok_or(
            ValidationError::MissingTensor {
                name: "text_model.layers.0.input_layernorm.weight".to_owned(),
            },
        )?;
        let vision_layers = max_layer(g, "vision_model.layers.").map(|m| m + 1).ok_or(
            ValidationError::MissingTensor {
                name: "vision_model.layers.0.input_layernorm.weight".to_owned(),
            },
        )?;
        let temporal_layers = max_layer(g, "temporal_encoder.blocks.").map_or(0, |m| m + 1);

        let (text_hidden, vocab) = dims2(g, "text_model.embed_tokens.weight")?;
        let (proj_k, proj_dim) = dims2(g, "text_model.text_projection.weight")?;
        if proj_k != text_hidden {
            return Err(ValidationError::ShapeMismatch {
                name: "text_model.text_projection.weight".to_owned(),
                expected: vec![text_hidden as u64, proj_dim as u64],
                actual: vec![proj_k as u64, proj_dim as u64],
            }
            .into());
        }
        // Text attention is plain MHA (q/k/v/o all [hidden, hidden]), so the head split
        // only needs the upstream head_dim to divide the hidden width.
        if text_hidden % TEXT_HEAD_DIM != 0 {
            return Err(ValidationError::MetadataOutOfRange {
                key: "text_model.hidden_size".to_owned(),
                expected: "a multiple of the text head dim 128",
            }
            .into());
        }
        let (_, text_inter) = dims2(g, "text_model.layers.0.mlp.gate_proj.weight")?;

        let conv = g.tensor_with_rank("vision_model.patch_conv.weight", 4)?;
        let (ph, pw, ch, vision_dim) = (
            conv.dims[0] as usize,
            conv.dims[1] as usize,
            conv.dims[2] as usize,
            conv.dims[3] as usize,
        );
        if ph != pw || ch != 3 {
            return Err(ValidationError::ShapeMismatch {
                name: "vision_model.patch_conv.weight".to_owned(),
                expected: vec![ph as u64, ph as u64, 3, vision_dim as u64],
                actual: conv.dims.clone(),
            }
            .into());
        }
        if vision_dim % VISION_HEAD_DIM != 0 {
            return Err(ValidationError::MetadataOutOfRange {
                key: "vision_model.hidden_size".to_owned(),
                expected: "a multiple of the vision head dim 128",
            }
            .into());
        }
        let (merge_k, merge_dim) = dims2(g, "vision_model.patch_merger.merging_layer.weight")?;
        if merge_dim != vision_dim || merge_k % vision_dim != 0 {
            return Err(ValidationError::MetadataOutOfRange {
                key: "vision_model.patch_merger".to_owned(),
                expected: "a square multiple of the vision width",
            }
            .into());
        }
        let merged = merge_k / vision_dim;
        let spatial_merge = (merged as f64).sqrt().round() as usize;
        if spatial_merge * spatial_merge != merged {
            return Err(ValidationError::MetadataOutOfRange {
                key: "vision_model.patch_merger".to_owned(),
                expected: "a square multiple of the vision width",
            }
            .into());
        }
        let (_, vision_inter) = dims2(g, "vision_model.layers.0.mlp.gate_proj.weight")?;

        if temporal_layers > 0 && vision_dim % TEMPORAL_HEADS != 0 {
            return Err(ValidationError::MetadataOutOfRange {
                key: "temporal_encoder.hidden_size".to_owned(),
                expected: "the vision width divided by the temporal head count",
            }
            .into());
        }

        Ok(Self {
            text_layers,
            text_hidden,
            text_heads: text_hidden / TEXT_HEAD_DIM,
            text_head_dim: TEXT_HEAD_DIM,
            text_inter,
            vocab,
            text_rope_theta: TEXT_ROPE_THETA,
            eos_token: EOS_TOKEN,
            proj_dim,
            vision_layers,
            vision_dim,
            vision_heads: vision_dim / VISION_HEAD_DIM,
            vision_head_dim: VISION_HEAD_DIM,
            vision_inter,
            patch: ph,
            spatial_merge,
            vision_rope_theta: VISION_ROPE_THETA,
            eps: NORM_EPS,
            temporal_layers,
            temporal_heads: if temporal_layers > 0 {
                TEMPORAL_HEADS
            } else {
                0
            },
            temporal_rope_theta: TEMPORAL_ROPE_THETA,
        })
    }
}

/// Validate the full tensor inventory of a `mistral_contrastive` GGUF checkpoint.
pub fn validate_contrastive(g: &Gguf) -> Result<ContrastiveConfig> {
    let cfg = ContrastiveConfig::from_gguf(g)?;
    let mut s = g.session();

    let h = cfg.text_hidden as u64;
    let d = cfg.vision_dim as u64;
    let p = cfg.proj_dim as u64;

    s.take_with_shape("logit_scale", &[1])?;
    s.take_with_shape("text_model.embed_tokens.weight", &[h, cfg.vocab as u64])?;
    s.take_with_shape("text_model.norm.weight", &[h])?;
    s.take_with_shape("text_model.text_projection.weight", &[h, p])?;
    for i in 0..cfg.text_layers {
        let b = format!("text_model.layers.{i}.");
        let ti = cfg.text_inter as u64;
        s.take_with_shape(&format!("{b}input_layernorm.weight"), &[h])?;
        s.take_with_shape(&format!("{b}post_attention_layernorm.weight"), &[h])?;
        s.take_with_shape(&format!("{b}self_attn.q_proj.weight"), &[h, h])?;
        s.take_with_shape(&format!("{b}self_attn.k_proj.weight"), &[h, h])?;
        s.take_with_shape(&format!("{b}self_attn.v_proj.weight"), &[h, h])?;
        s.take_with_shape(&format!("{b}self_attn.o_proj.weight"), &[h, h])?;
        s.take_with_shape(&format!("{b}mlp.gate_proj.weight"), &[h, ti])?;
        s.take_with_shape(&format!("{b}mlp.up_proj.weight"), &[h, ti])?;
        s.take_with_shape(&format!("{b}mlp.down_proj.weight"), &[ti, h])?;
    }

    s.take_with_shape(
        "vision_model.patch_conv.weight",
        &[cfg.patch as u64, cfg.patch as u64, 3, d],
    )?;
    s.take_with_shape("vision_model.ln_pre.weight", &[d])?;
    for i in 0..cfg.vision_layers {
        let b = format!("vision_model.layers.{i}.");
        let vi = cfg.vision_inter as u64;
        s.take_with_shape(&format!("{b}input_layernorm.weight"), &[d])?;
        s.take_with_shape(&format!("{b}post_attention_layernorm.weight"), &[d])?;
        s.take_with_shape(&format!("{b}self_attn.q_proj.weight"), &[d, d])?;
        s.take_with_shape(&format!("{b}self_attn.k_proj.weight"), &[d, d])?;
        s.take_with_shape(&format!("{b}self_attn.v_proj.weight"), &[d, d])?;
        s.take_with_shape(&format!("{b}self_attn.o_proj.weight"), &[d, d])?;
        s.take_with_shape(&format!("{b}mlp.gate_proj.weight"), &[d, vi])?;
        s.take_with_shape(&format!("{b}mlp.up_proj.weight"), &[d, vi])?;
        s.take_with_shape(&format!("{b}mlp.down_proj.weight"), &[vi, d])?;
    }
    s.take_with_shape("vision_model.pre_mm_projector_norm.weight", &[d])?;
    s.take_with_shape(
        "vision_model.patch_merger.merging_layer.weight",
        &[d * cfg.spatial_merge as u64 * cfg.spatial_merge as u64, d],
    )?;
    s.take_with_shape("vision_model.contrastive_pre_norm.weight", &[d])?;
    s.take_with_shape("vision_model.visual_projection.weight", &[d, p])?;

    let tinter = 4 * cfg.vision_dim as u64;
    for i in 0..cfg.temporal_layers {
        let b = format!("temporal_encoder.blocks.{i}.");
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            s.take_with_shape(&format!("{b}{proj}.weight"), &[d, d])?;
            s.take_with_shape(&format!("{b}{proj}.bias"), &[d])?;
        }
        for norm in ["norm1", "norm2"] {
            s.take_with_shape(&format!("{b}{norm}.weight"), &[d])?;
            s.take_with_shape(&format!("{b}{norm}.bias"), &[d])?;
        }
        s.take_with_shape(&format!("{b}mlp.c_fc.weight"), &[d, tinter])?;
        s.take_with_shape(&format!("{b}mlp.c_fc.bias"), &[tinter])?;
        s.take_with_shape(&format!("{b}mlp.c_proj.weight"), &[tinter, d])?;
        s.take_with_shape(&format!("{b}mlp.c_proj.bias"), &[d])?;
    }
    if cfg.temporal_layers > 0 {
        s.take_with_shape("temporal_encoder.norm.weight", &[d])?;
        s.take_with_shape("temporal_encoder.norm.bias", &[d])?;
    }
    s.finish()?;
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GgmlType;

    /// Minimal coherent Clipstral: hidden 128 (= one 128-wide head per tower), vocab 8,
    /// patch 2, 2x2 merge, one text layer, one vision layer, one temporal block.
    fn build(extra_tensor: Option<(&str, &[u64])>) -> Vec<u8> {
        let arch = {
            let mut v = Vec::new();
            v.extend_from_slice(&(b"mistral_contrastive".len() as u64).to_le_bytes());
            v.extend_from_slice(b"mistral_contrastive");
            v
        };
        let meta: Vec<(&str, u32, Vec<u8>)> = vec![("general.architecture", 8, arch)];
        let h = 128u64;
        let ti = 256u64;
        let mut tensors: Vec<(&str, Vec<u64>)> = vec![
            ("logit_scale", vec![1]),
            ("text_model.embed_tokens.weight", vec![h, 8]),
            ("text_model.norm.weight", vec![h]),
            ("text_model.text_projection.weight", vec![h, 128]),
            ("text_model.layers.0.input_layernorm.weight", vec![h]),
            (
                "text_model.layers.0.post_attention_layernorm.weight",
                vec![h],
            ),
            ("text_model.layers.0.self_attn.q_proj.weight", vec![h, h]),
            ("text_model.layers.0.self_attn.k_proj.weight", vec![h, h]),
            ("text_model.layers.0.self_attn.v_proj.weight", vec![h, h]),
            ("text_model.layers.0.self_attn.o_proj.weight", vec![h, h]),
            ("text_model.layers.0.mlp.gate_proj.weight", vec![h, ti]),
            ("text_model.layers.0.mlp.up_proj.weight", vec![h, ti]),
            ("text_model.layers.0.mlp.down_proj.weight", vec![ti, h]),
            ("vision_model.patch_conv.weight", vec![2, 2, 3, h]),
            ("vision_model.ln_pre.weight", vec![h]),
            ("vision_model.layers.0.input_layernorm.weight", vec![h]),
            (
                "vision_model.layers.0.post_attention_layernorm.weight",
                vec![h],
            ),
            ("vision_model.layers.0.self_attn.q_proj.weight", vec![h, h]),
            ("vision_model.layers.0.self_attn.k_proj.weight", vec![h, h]),
            ("vision_model.layers.0.self_attn.v_proj.weight", vec![h, h]),
            ("vision_model.layers.0.self_attn.o_proj.weight", vec![h, h]),
            ("vision_model.layers.0.mlp.gate_proj.weight", vec![h, ti]),
            ("vision_model.layers.0.mlp.up_proj.weight", vec![h, ti]),
            ("vision_model.layers.0.mlp.down_proj.weight", vec![ti, h]),
            ("vision_model.pre_mm_projector_norm.weight", vec![h]),
            (
                "vision_model.patch_merger.merging_layer.weight",
                vec![4 * h, h],
            ),
            ("vision_model.contrastive_pre_norm.weight", vec![h]),
            ("vision_model.visual_projection.weight", vec![h, 128]),
            ("temporal_encoder.blocks.0.q_proj.weight", vec![h, h]),
            ("temporal_encoder.blocks.0.q_proj.bias", vec![h]),
            ("temporal_encoder.blocks.0.k_proj.weight", vec![h, h]),
            ("temporal_encoder.blocks.0.k_proj.bias", vec![h]),
            ("temporal_encoder.blocks.0.v_proj.weight", vec![h, h]),
            ("temporal_encoder.blocks.0.v_proj.bias", vec![h]),
            ("temporal_encoder.blocks.0.out_proj.weight", vec![h, h]),
            ("temporal_encoder.blocks.0.out_proj.bias", vec![h]),
            ("temporal_encoder.blocks.0.norm1.weight", vec![h]),
            ("temporal_encoder.blocks.0.norm1.bias", vec![h]),
            ("temporal_encoder.blocks.0.norm2.weight", vec![h]),
            ("temporal_encoder.blocks.0.norm2.bias", vec![h]),
            ("temporal_encoder.blocks.0.mlp.c_fc.weight", vec![h, 4 * h]),
            ("temporal_encoder.blocks.0.mlp.c_fc.bias", vec![4 * h]),
            (
                "temporal_encoder.blocks.0.mlp.c_proj.weight",
                vec![4 * h, h],
            ),
            ("temporal_encoder.blocks.0.mlp.c_proj.bias", vec![h]),
            ("temporal_encoder.norm.weight", vec![h]),
            ("temporal_encoder.norm.bias", vec![h]),
        ];
        if let Some((name, dims)) = extra_tensor {
            tensors.push((name, dims.to_vec()));
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (k, tag, payload) in &meta {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(payload);
        }
        let mut off = 0u64;
        for (name, dims) in &tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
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
    fn infers_geometry_and_rejects_strays() {
        let g = Gguf::from_bytes(build(None)).unwrap();
        let cfg = validate_contrastive(&g).unwrap();
        assert_eq!(cfg.text_layers, 1);
        assert_eq!(cfg.text_hidden, 128);
        assert_eq!(cfg.text_heads, 1);
        assert_eq!(cfg.text_head_dim, 128);
        assert_eq!(cfg.text_inter, 256);
        assert_eq!(cfg.vocab, 8);
        assert_eq!(cfg.proj_dim, 128);
        assert_eq!(cfg.vision_layers, 1);
        assert_eq!(cfg.vision_dim, 128);
        assert_eq!(cfg.vision_heads, 1);
        assert_eq!(cfg.patch, 2);
        assert_eq!(cfg.spatial_merge, 2);
        assert_eq!(cfg.temporal_layers, 1);
        assert_eq!(cfg.temporal_heads, 8);
        assert_eq!(cfg.text_rope_theta, 1_000_000.0);

        let g = Gguf::from_bytes(build(Some(("stray.weight", &[128])))).unwrap();
        let err = validate_contrastive(&g).unwrap_err();
        assert!(matches!(
            err,
            crate::Error::Validation(ValidationError::UnconsumedTensors { ref tensors })
                if tensors == &vec!["stray.weight".to_owned()]
        ));
    }

    /// `BURN_TEST_GGUF=path/to/Clipstral.gguf` validates the real checkpoint end to end.
    #[test]
    fn real_checkpoint_geometry() {
        let Ok(path) = std::env::var("BURN_TEST_GGUF") else {
            return;
        };
        let g = Gguf::open(path).unwrap();
        let cfg = validate_contrastive(&g).unwrap();
        assert_eq!(cfg.text_layers, 14);
        assert_eq!(cfg.text_hidden, 1792);
        assert_eq!(cfg.text_heads, 14);
        assert_eq!(cfg.text_inter, 4864);
        assert_eq!(cfg.vocab, 131_072);
        assert_eq!(cfg.proj_dim, 1024);
        assert_eq!(cfg.vision_layers, 24);
        assert_eq!(cfg.vision_dim, 1024);
        assert_eq!(cfg.vision_heads, 8);
        assert_eq!(cfg.patch, 14);
        assert_eq!(cfg.spatial_merge, 2);
        assert_eq!(cfg.vision_inter, 4096);
        assert_eq!(cfg.temporal_layers, 4);
        assert_eq!(cfg.temporal_heads, 8);
    }
}

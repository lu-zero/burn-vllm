//! Generic Llama-family (`llama`) GGUF configuration and strict inventory validation.

use crate::{Gguf, Result, ValidationError};

#[derive(Debug, Clone)]
pub struct LlamaConfig {
    pub n_layers: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub intermediate: usize,
}

impl LlamaConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        g.require_model_file()?;
        g.require_architecture(&["llama"])?;
        let k = |s: &str| g.meta_usize(&format!("llama.{s}"));
        let hidden = k("embedding_length")?;
        let n_heads = k("attention.head_count")?;
        if n_heads == 0 || hidden % n_heads != 0 {
            return Err(ValidationError::MetadataOutOfRange {
                key: "llama.attention.head_count".to_owned(),
                expected: "non-zero divisor of llama.embedding_length",
            }
            .into());
        }
        let head_dim = k("attention.key_length").unwrap_or(hidden / n_heads);
        let vocab = g.tensor_with_rank("token_embd.weight", 2)?.dims[1] as usize;
        Ok(Self {
            n_layers: k("block_count")?,
            hidden,
            vocab,
            n_heads,
            n_kv: k("attention.head_count_kv").unwrap_or(n_heads),
            head_dim,
            rope_dim: k("rope.dimension_count").unwrap_or(head_dim),
            rope_theta: g
                .meta_f64("llama.rope.freq_base")
                .map(|v| v as f32)
                .unwrap_or(10_000.0),
            eps: g.meta_f64("llama.attention.layer_norm_rms_epsilon")? as f32,
            intermediate: k("feed_forward_length")?,
        })
    }
}

/// Validate the global and per-layer tensor inventory of a `llama` GGUF checkpoint.
pub fn validate_llama(g: &Gguf) -> Result<LlamaConfig> {
    let cfg = LlamaConfig::from_gguf(g)?;
    let mut session = g.session();

    let hidden = cfg.hidden as u64;
    let vocab = cfg.vocab as u64;
    let q_dim = (cfg.n_heads * cfg.head_dim) as u64;
    let kv_dim = (cfg.n_kv * cfg.head_dim) as u64;
    let inter = cfg.intermediate as u64;

    session.take_with_shape("token_embd.weight", &[hidden, vocab])?;
    session.take_with_shape("output_norm.weight", &[hidden])?;
    if let Some(t) = session.take_optional("output.weight") {
        t.check_shape(&[hidden, vocab])?;
    }
    let _ = session.take_optional("rope_freqs.weight");

    for i in 0..cfg.n_layers {
        let b = format!("blk.{i}.");
        session.take_with_shape(&format!("{b}attn_norm.weight"), &[hidden])?;
        session.take_with_shape(&format!("{b}attn_q.weight"), &[hidden, q_dim])?;
        session.take_with_shape(&format!("{b}attn_k.weight"), &[hidden, kv_dim])?;
        session.take_with_shape(&format!("{b}attn_v.weight"), &[hidden, kv_dim])?;
        session.take_with_shape(&format!("{b}attn_output.weight"), &[q_dim, hidden])?;
        session.take_with_shape(&format!("{b}ffn_norm.weight"), &[hidden])?;
        session.take_with_shape(&format!("{b}ffn_gate.weight"), &[hidden, inter])?;
        session.take_with_shape(&format!("{b}ffn_up.weight"), &[hidden, inter])?;
        session.take_with_shape(&format!("{b}ffn_down.weight"), &[inter, hidden])?;
    }

    session.finish()?;
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GgmlType;

    fn build_minimal_llama(extra_tensor: Option<(&str, &[u64])>) -> Vec<u8> {
        let mut out = Vec::new();
        let meta: Vec<(&str, u32, Vec<u8>)> = vec![
            ("general.architecture", 8, {
                let mut v = Vec::new();
                v.extend_from_slice(&5u64.to_le_bytes());
                v.extend_from_slice(b"llama");
                v
            }),
            ("llama.block_count", 4, 1u32.to_le_bytes().to_vec()),
            ("llama.embedding_length", 4, 32u32.to_le_bytes().to_vec()),
            ("llama.attention.head_count", 4, 4u32.to_le_bytes().to_vec()),
            (
                "llama.attention.head_count_kv",
                4,
                2u32.to_le_bytes().to_vec(),
            ),
            ("llama.feed_forward_length", 4, 64u32.to_le_bytes().to_vec()),
            (
                "llama.attention.layer_norm_rms_epsilon",
                6,
                1e-5f32.to_le_bytes().to_vec(),
            ),
        ];

        let mut tensors: Vec<(&str, &[u64])> = vec![
            ("token_embd.weight", &[32, 16]),
            ("output_norm.weight", &[32]),
            ("output.weight", &[32, 16]),
            ("blk.0.attn_norm.weight", &[32]),
            ("blk.0.attn_q.weight", &[32, 32]),
            ("blk.0.attn_k.weight", &[32, 16]),
            ("blk.0.attn_v.weight", &[32, 16]),
            ("blk.0.attn_output.weight", &[32, 32]),
            ("blk.0.ffn_norm.weight", &[32]),
            ("blk.0.ffn_gate.weight", &[32, 64]),
            ("blk.0.ffn_up.weight", &[32, 64]),
            ("blk.0.ffn_down.weight", &[64, 32]),
        ];
        if let Some(t) = extra_tensor {
            tensors.push(t);
        }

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
            for &d in *dims {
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
    fn llama_validates_and_rejects_unconsumed() {
        let g = Gguf::from_bytes(build_minimal_llama(None)).unwrap();
        let cfg = validate_llama(&g).unwrap();
        assert_eq!(cfg.n_layers, 1);
        assert_eq!(cfg.head_dim, 8);

        let g_extra = Gguf::from_bytes(build_minimal_llama(Some(("stray.weight", &[32])))).unwrap();
        let err = validate_llama(&g_extra).unwrap_err();
        assert!(matches!(
            err,
            crate::Error::Validation(ValidationError::UnconsumedTensors { ref tensors })
                if tensors == &vec!["stray.weight".to_owned()]
        ));
    }
}

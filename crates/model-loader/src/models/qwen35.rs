//! Qwen3.5 (`qwen35` dense and `qwen35moe` hybrid GDN/attention MoE) configuration and
//! strict GGUF inventory validation.

use crate::{Gguf, Result, ValidationError, Value};

#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub n_layers: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub n_experts: usize,
    pub topk: usize,
    pub expert_inter: usize,
    pub shared_inter: usize,
    pub conv_k: usize,
    /// Key/value head dim of the linear-attention layers.
    pub ssm_dk: usize,
    /// Number of key heads (`ssm.group_count`).
    pub ssm_nk: usize,
    /// Number of value heads (`ssm.time_step_rank`).
    pub ssm_nv: usize,
    pub full_attn_interval: usize,
    /// FFN width of dense (non-MoE) models; 0 for MoE.
    pub dense_inter: usize,
    /// Trailing multi-token-prediction (NextN) blocks, excluded from `n_layers`.
    pub n_mtp: usize,
}

impl Qwen35Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        g.require_model_file()?;
        let arch = g.require_architecture(&["qwen35", "qwen35moe", "inkling2_loop"])?;
        let moe = arch == "qwen35moe";
        let inkling2 = arch == "inkling2_loop";
        let k = |s: &str| g.meta_usize(&format!("{arch}.{s}"));
        let head_count = |s: &str| -> Result<usize> {
            if !inkling2 {
                return Ok(k(s)?);
            }
            let key = format!("{arch}.{s}");
            let v = g
                .meta_array(&key)?
                .first()
                .and_then(Value::as_u64)
                .ok_or_else(|| ValidationError::MissingMetadata {
                    key: format!("{key}[0]"),
                })?;
            Ok(v as usize)
        };
        let vocab = g.tensor_with_rank("token_embd.weight", 2)?.dims[1] as usize;
        let c = Self {
            n_layers: k("block_count")? - k("nextn_predict_layers").unwrap_or(0),
            hidden: k("embedding_length")?,
            vocab,
            n_heads: head_count("attention.head_count")?,
            n_kv: head_count("attention.head_count_kv")?,
            head_dim: k("attention.key_length")?,
            rope_dim: k("rope.dimension_count")?,
            rope_theta: if inkling2 {
                10_000.0
            } else {
                g.meta_f64(&format!("{arch}.rope.freq_base"))? as f32
            },
            eps: g.meta_f64(&format!("{arch}.attention.layer_norm_rms_epsilon"))? as f32,
            n_experts: if moe || inkling2 {
                k("expert_count")?
            } else {
                0
            },
            topk: if moe || inkling2 {
                k("expert_used_count")?
            } else {
                0
            },
            expert_inter: if moe || inkling2 {
                k("expert_feed_forward_length")?
            } else {
                0
            },
            shared_inter: if moe {
                k("expert_shared_feed_forward_length")?
            } else {
                0
            },
            conv_k: if inkling2 { 4 } else { k("ssm.conv_kernel")? },
            ssm_dk: if inkling2 { 0 } else { k("ssm.state_size")? },
            ssm_nk: if inkling2 { 0 } else { k("ssm.group_count")? },
            ssm_nv: if inkling2 {
                0
            } else {
                k("ssm.time_step_rank")?
            },
            full_attn_interval: if inkling2 {
                k("attn_res.block_size")?
            } else {
                k("full_attention_interval")?
            },
            dense_inter: if moe || inkling2 {
                0
            } else {
                k("feed_forward_length")?
            },
            n_mtp: k("nextn_predict_layers").unwrap_or(0),
        };
        if c.conv_k != 4 {
            return Err(ValidationError::MetadataOutOfRange {
                key: format!("{arch}.ssm.conv_kernel"),
                expected: "4",
            }
            .into());
        }
        if !inkling2 && k("ssm.inner_size")? != c.ssm_nv * c.ssm_dk {
            return Err(ValidationError::MetadataOutOfRange {
                key: format!("{arch}.ssm.inner_size"),
                expected: "ssm.time_step_rank * ssm.state_size",
            }
            .into());
        }
        Ok(c)
    }

    pub fn is_full_attn(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.full_attn_interval)
    }

    pub fn conv_dim(&self) -> usize {
        2 * self.ssm_nk * self.ssm_dk + self.ssm_nv * self.ssm_dk
    }
}

/// Validate the global and per-layer tensor inventory of a `qwen35` or `qwen35moe` checkpoint.
pub fn validate_qwen35(g: &Gguf) -> Result<Qwen35Config> {
    g.require_model_file()?;
    g.require_architecture(&["qwen35", "qwen35moe"])?;
    let cfg = Qwen35Config::from_gguf(g)?;
    let mut session = g.session();

    let hidden = cfg.hidden as u64;
    let vocab = cfg.vocab as u64;
    let q_dim = (cfg.n_heads * cfg.head_dim) as u64;
    let kv_dim = (cfg.n_kv * cfg.head_dim) as u64;

    session.take_with_shape("token_embd.weight", &[hidden, vocab])?;
    session.take_with_shape("output_norm.weight", &[hidden])?;
    if let Some(t) = session.take_optional("output.weight") {
        t.check_shape(&[hidden, vocab])?;
    }

    for i in 0..cfg.n_layers + cfg.n_mtp {
        let is_mtp = i >= cfg.n_layers;
        let b = format!("blk.{i}.");
        session.take_with_shape(&format!("{b}attn_norm.weight"), &[hidden])?;
        session.take_with_shape(&format!("{b}post_attention_norm.weight"), &[hidden])?;

        if cfg.is_full_attn(i) || is_mtp {
            session.take_with_shape(&format!("{b}attn_q.weight"), &[hidden, 2 * q_dim])?;
            session.take_with_shape(&format!("{b}attn_k.weight"), &[hidden, kv_dim])?;
            session.take_with_shape(&format!("{b}attn_v.weight"), &[hidden, kv_dim])?;
            session.take_with_shape(&format!("{b}attn_output.weight"), &[q_dim, hidden])?;
            session.take_with_shape(&format!("{b}attn_q_norm.weight"), &[cfg.head_dim as u64])?;
            session.take_with_shape(&format!("{b}attn_k_norm.weight"), &[cfg.head_dim as u64])?;
        } else {
            let conv_dim = cfg.conv_dim() as u64;
            let ssm_out_in = (cfg.ssm_nv * cfg.ssm_dk) as u64;
            session.take_with_shape(&format!("{b}attn_qkv.weight"), &[hidden, conv_dim])?;
            session.take_with_shape(&format!("{b}attn_gate.weight"), &[hidden, ssm_out_in])?;
            session.take_with_shape(
                &format!("{b}ssm_alpha.weight"),
                &[hidden, cfg.ssm_nv as u64],
            )?;
            session
                .take_with_shape(&format!("{b}ssm_beta.weight"), &[hidden, cfg.ssm_nv as u64])?;
            session.take_with_shape(&format!("{b}ssm_out.weight"), &[ssm_out_in, hidden])?;
            session.take_with_shape(
                &format!("{b}ssm_conv1d.weight"),
                &[cfg.conv_k as u64, conv_dim],
            )?;
            session.take_with_shape(&format!("{b}ssm_a"), &[cfg.ssm_nv as u64])?;
            session.take_with_shape(&format!("{b}ssm_dt.bias"), &[cfg.ssm_nv as u64])?;
            session.take_with_shape(&format!("{b}ssm_norm.weight"), &[cfg.ssm_dk as u64])?;
        }

        if cfg.n_experts == 0 {
            let inter = cfg.dense_inter as u64;
            session.take_with_shape(&format!("{b}ffn_gate.weight"), &[hidden, inter])?;
            session.take_with_shape(&format!("{b}ffn_up.weight"), &[hidden, inter])?;
            session.take_with_shape(&format!("{b}ffn_down.weight"), &[inter, hidden])?;
        } else {
            let ne = cfg.n_experts as u64;
            let inter = cfg.expert_inter as u64;
            let sh_inter = cfg.shared_inter as u64;
            session.take_with_shape(&format!("{b}ffn_gate_inp.weight"), &[hidden, ne])?;
            session.take_with_shape(&format!("{b}ffn_gate_inp_shexp.weight"), &[hidden])?;
            let gate_t = session
                .take_with_shape(&format!("{b}ffn_gate_exps.weight"), &[hidden, inter, ne])?;
            let up_name = format!("{b}ffn_up_exps.weight");
            let up_t = session.take_with_shape(&up_name, &[hidden, inter, ne])?;
            if gate_t.ty != up_t.ty {
                return Err(ValidationError::DtypeMismatch {
                    name: up_name,
                    expected: vec![gate_t.ty],
                    actual: up_t.ty,
                }
                .into());
            }
            session.take_with_shape(&format!("{b}ffn_down_exps.weight"), &[inter, hidden, ne])?;
            session.take_with_shape(&format!("{b}ffn_gate_shexp.weight"), &[hidden, sh_inter])?;
            session.take_with_shape(&format!("{b}ffn_up_shexp.weight"), &[hidden, sh_inter])?;
            session.take_with_shape(&format!("{b}ffn_down_shexp.weight"), &[sh_inter, hidden])?;
        }

        if is_mtp {
            session.take_with_shape(&format!("{b}nextn.eh_proj.weight"), &[2 * hidden, hidden])?;
            session.take_with_shape(&format!("{b}nextn.enorm.weight"), &[hidden])?;
            session.take_with_shape(&format!("{b}nextn.hnorm.weight"), &[hidden])?;
            session.take_with_shape(&format!("{b}nextn.shared_head_norm.weight"), &[hidden])?;
        }
    }

    session.finish()?;
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn qwen35_local_inventory_validates() {
        let path = Path::new(
            "/home/theo/.cache/huggingface/hub/models--unsloth--Qwen3.5-35B-A3B-GGUF/snapshots/bc014a17be43adabd7066b7a86075ff935c6a4e2/Qwen3.5-35B-A3B-MXFP4_MOE.gguf",
        );
        if !path.exists() {
            eprintln!("skipping: local Qwen3.5 GGUF not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        let cfg = validate_qwen35(&g).unwrap();
        assert_eq!(cfg.n_layers, 40);
        assert_eq!(cfg.n_experts, 256);
    }
}

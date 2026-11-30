//! Inkling-2 (`inkling2_loop`) configuration and strict GGUF inventory validation.

use crate::{GgmlType, Gguf, Result, Value};

#[derive(Debug, Clone)]
pub struct Inkling2Config {
    pub n_layers: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub vocab_unpadded: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub ff_exp: usize,
    pub n_experts: usize,
    pub n_expert_used: usize,
    pub eps: f32,
    pub qk_clip: f32,
    pub rel_len: usize,
    pub rel_extent: usize,
    pub rel_clip: f32,
    pub log_floor: usize,
    pub log_alpha: f32,
    pub situ_beta: f32,
    pub situ_lb: f32,
    pub expert_scale: f32,
    pub softcap: f32,
    pub swa: usize,
    pub conv: usize,
    pub block: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_passes: usize,
    pub gate_rank: usize,
}

impl Inkling2Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let p = "inkling2_loop.";
        let u = |s: &str| g.meta_usize(&format!("{p}{s}"));
        let f = |s: &str| g.meta_f64(&format!("{p}{s}")).map(|v| v as f32);
        Ok(Self {
            n_layers: u("block_count")?,
            hidden: u("embedding_length")?,
            vocab: u("vocab_size")?,
            vocab_unpadded: u("vocab_size_unpadded")?,
            n_head: g
                .meta_array(&format!("{p}attention.head_count"))?
                .first()
                .and_then(Value::as_u64)
                .unwrap_or(24) as usize,
            n_head_kv: g
                .meta_array(&format!("{p}attention.head_count_kv"))?
                .first()
                .and_then(Value::as_u64)
                .unwrap_or(8) as usize,
            head_dim: u("attention.key_length")?,
            ff_exp: u("expert_feed_forward_length")?,
            n_experts: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            qk_clip: f("attention.qk_clip")?,
            rel_len: u("attention.relative_length")?,
            rel_extent: u("attention.relative_extent")?,
            rel_clip: f("attention.relative_clip")?,
            log_floor: u("attention.log_scale_floor")?,
            log_alpha: f("attention.log_scale_alpha")?,
            situ_beta: f("activation.situ_beta")?,
            situ_lb: f("activation.situ_linear_beta")?,
            expert_scale: f("expert_weights_scale").unwrap_or(1.0),
            softcap: f("final_logit_softcapping").unwrap_or(0.0),
            swa: u("attention.sliding_window")?,
            conv: u("shortconv.l_cache")?,
            block: u("attn_res.block_size")?,
            loop_start: u("loop.start")?,
            loop_end: u("loop.end")?,
            loop_passes: u("loop.count")?,
            gate_rank: u("loop.gate_rank")?,
        })
    }

    /// `sliding_window_pattern` is `[T,T,T,T,T,F] x4`: `T` = sliding-window attention,
    /// `F` (layers 5, 11, 17, 23) = full attention with separate Q/K/V input norms.
    pub fn is_swa(&self, layer: usize) -> bool {
        layer % self.block != self.block - 1
    }
}

/// Validate the global and per-layer tensor inventory of an Inkling-2 checkpoint.
pub fn validate_inkling2(g: &Gguf) -> Result<Inkling2Config> {
    g.require_model_file()?;
    g.require_architecture(&["inkling2_loop"])?;
    let cfg = Inkling2Config::from_gguf(g)?;
    let mut session = g.session();

    let hidden = cfg.hidden as u64;
    let vocab = cfg.vocab as u64;
    let n_experts = cfg.n_experts as u64;
    let q_dim = (cfg.n_head * cfg.head_dim) as u64;
    let kv_dim = (cfg.n_head_kv * cfg.head_dim) as u64;
    let rel_dim = (cfg.n_head * cfg.rel_len) as u64;
    let conv = cfg.conv as u64;
    let ff_exp = cfg.ff_exp as u64;
    let conv_proj_dim = (cfg.n_head_kv * cfg.conv) as u64;

    session.take_with_shape("token_embd.weight", &[hidden, vocab])?;
    session.take_expect("token_embd_norm.weight", &[hidden], &[GgmlType::F32])?;
    session.take_with_shape("output.weight", &[hidden, vocab])?;
    session.take_expect("output_norm.weight", &[hidden], &[GgmlType::F32])?;
    session.take_expect("output_res_query.weight", &[hidden], &[GgmlType::F32])?;

    for i in 0..cfg.n_layers {
        let b = format!("blk.{i}.");
        session.take_with_shape(&format!("{b}attn_q.weight"), &[hidden, q_dim])?;
        session.take_with_shape(&format!("{b}attn_gate.weight"), &[hidden, q_dim])?;
        session.take_with_shape(&format!("{b}attn_k.weight"), &[hidden, kv_dim])?;
        session.take_with_shape(&format!("{b}attn_v.weight"), &[hidden, kv_dim])?;
        session.take_with_shape(&format!("{b}attn_output.weight"), &[q_dim, hidden])?;
        session.take_with_shape(&format!("{b}attn_rel.weight"), &[hidden, rel_dim])?;
        session.take_expect(
            &format!("{b}attn_rel_bias.weight"),
            &[cfg.rel_len as u64, cfg.rel_extent as u64],
            &[GgmlType::F32],
        )?;
        session.take_expect(
            &format!("{b}attn_rel_clip.weight"),
            &[cfg.rel_len as u64, cfg.n_head as u64],
            &[GgmlType::F32],
        )?;
        session.take_with_shape(
            &format!("{b}attn_sink_proj.weight"),
            &[hidden, cfg.n_head as u64],
        )?;
        session.take_expect(
            &format!("{b}attn_q_clip.weight"),
            &[cfg.head_dim as u64, cfg.n_head as u64],
            &[GgmlType::F32],
        )?;
        session.take_expect(
            &format!("{b}attn_k_conv.weight"),
            &[conv, kv_dim],
            &[GgmlType::F32],
        )?;
        session.take_expect(
            &format!("{b}attn_v_conv.weight"),
            &[conv, kv_dim],
            &[GgmlType::F32],
        )?;
        session.take_expect(
            &format!("{b}attn_post_conv.weight"),
            &[conv, hidden],
            &[GgmlType::F32],
        )?;
        session.take_expect(
            &format!("{b}ffn_post_conv.weight"),
            &[conv, hidden],
            &[GgmlType::F32],
        )?;
        session.take_with_shape(&format!("{b}ffn_gate_inp.weight"), &[hidden, n_experts])?;
        session.take_expect(
            &format!("{b}exp_probs_b.bias"),
            &[n_experts],
            &[GgmlType::F32],
        )?;
        session.take_expect(&format!("{b}ffn_norm.weight"), &[hidden], &[GgmlType::F32])?;
        session.take_with_shape(
            &format!("{b}ffn_gate_up_exps.weight"),
            &[hidden, 2 * ff_exp, n_experts],
        )?;
        session.take_with_shape(
            &format!("{b}ffn_down_exps.weight"),
            &[ff_exp, hidden, n_experts],
        )?;
        for scale_name in [
            format!("{b}ffn_gate_up_exps.scale"),
            format!("{b}ffn_down_exps.scale"),
        ] {
            if let Some(t) = session.take_optional(&scale_name) {
                t.check_shape(&[n_experts])?;
                t.check_dtype(GgmlType::F32)?;
            }
        }
        if cfg.is_swa(i) {
            session.take_expect(&format!("{b}attn_norm.weight"), &[hidden], &[GgmlType::F32])?;
        } else {
            for stream in ["q", "k", "v"] {
                session.take_expect(
                    &format!("{b}attn_{stream}_inp_norm.weight"),
                    &[hidden],
                    &[GgmlType::F32],
                )?;
            }
            session.take_with_shape(
                &format!("{b}attn_k_conv_proj.weight"),
                &[hidden, conv_proj_dim],
            )?;
            session.take_with_shape(
                &format!("{b}attn_v_conv_proj.weight"),
                &[hidden, conv_proj_dim],
            )?;
        }
        if i == 0 {
            session.forbid(&format!("{b}attn_res_query.weight"))?;
        } else if i % cfg.block == cfg.block - 1 {
            session.take_expect(
                &format!("{b}attn_res_query.weight"),
                &[hidden, 3],
                &[GgmlType::F32],
            )?;
        } else {
            session.take_expect(
                &format!("{b}attn_res_query.weight"),
                &[hidden],
                &[GgmlType::F32],
            )?;
        }
        session.take_expect(
            &format!("{b}ffn_res_query.weight"),
            &[hidden],
            &[GgmlType::F32],
        )?;
        if (cfg.loop_start..cfg.loop_end).contains(&i) {
            for stream in ["q", "k", "v", "ffn"] {
                session.take_expect(
                    &format!("{b}loop_{stream}_ctrl_down.weight"),
                    &[2 * hidden, cfg.gate_rank as u64],
                    &[GgmlType::F32],
                )?;
                session.take_expect(
                    &format!("{b}loop_{stream}_ctrl_forget.weight"),
                    &[cfg.gate_rank as u64, hidden],
                    &[GgmlType::F32],
                )?;
                session.take_expect(
                    &format!("{b}loop_{stream}_ctrl_gain.weight"),
                    &[cfg.gate_rank as u64, hidden],
                    &[GgmlType::F32],
                )?;
            }
            session.take_expect(
                &format!("{b}loop_msg_query.weight"),
                &[hidden, 4],
                &[GgmlType::F32],
            )?;
        } else {
            session.forbid(&format!("{b}loop_msg_query.weight"))?;
        }
    }
    session.finish()?;
    Ok(cfg)
}

//! NemoChonk in llama.cpp GGUF format: the `nemochonk` architecture metadata,
//! the 72-slot layer plan reconstructed from it, and the tensor inventory.
//!
//! llama.cpp describes the hybrid schedule with per-block arrays instead of the
//! `params.json` `hybrid_layer_pattern`: `head_count_kv` is zero on GDP blocks,
//! `feed_forward_length` is non-zero on dense FFN blocks and
//! `expert_feed_forward_length` on MoE blocks. Concatenating one
//! `[M*][-E]?` entry per block rebuilds the same pattern string, so the plan is
//! the same 72-slot schedule the safetensors path validates against the
//! consolidated index.

use std::collections::BTreeSet;

use crate::ggml::GgmlType;
use crate::{Gguf, Result, ValidationError, Value};

use super::{LayerPlan, LayerSlot, SlotKind};

/// `general.architecture` of a NemoChonk GGUF.
pub const GGUF_ARCH: &str = "nemochonk";

const KEY: &str = "nemochonk.";

/// Decoder geometry of a `nemochonk` GGUF, without the fields llama.cpp does
/// not carry (vision tower, FP8 flags, MTP head, wide-residual retention
/// bounds, which are folded into the stored connection matrices).
#[derive(Debug, Clone, PartialEq)]
pub struct NemoChonkGgufConfig {
    /// Decoder width (`embedding_length`).
    pub dim: usize,
    /// Per-head width (`attention.key_length`).
    pub head_dim: usize,
    /// Dense FFN width; zero when the model has no dense FFN block.
    pub hidden_dim: usize,
    /// Query heads (`attention.head_count`).
    pub n_heads: usize,
    /// KV heads of an attention block (`attention.head_count_kv`).
    pub n_kv_heads: usize,
    pub rope_theta: f32,
    /// Decoder RMSNorm epsilon.
    pub norm_eps: f32,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    /// DSA top-k (`attention.indexer.top_k`).
    pub dsa_topk: usize,
    /// DSA indexer heads (`attention.indexer.head_count`).
    pub dsa_heads: usize,
    /// DSA indexer head width (`attention.indexer.key_length`).
    pub dsa_head_dim: usize,
    /// DSA LayerNorm epsilon (`attention.layer_norm_epsilon`).
    pub dsa_norm_eps: f32,
    /// Routed experts per MoE block (`expert_count`).
    pub n_experts: usize,
    /// Experts per token (`expert_used_count`).
    pub experts_per_tok: usize,
    /// Expert intermediate width (`expert_feed_forward_length`).
    pub expert_hidden: usize,
    /// Expert latent width (`moe_latent_size`).
    pub expert_latent: usize,
    /// Shared experts per MoE block (`expert_shared_count`).
    pub n_shared_experts: usize,
    /// Router scale after normalization (`expert_weights_scale`).
    pub routed_scale: f32,
    /// GDP QK heads (`ssm.group_count`).
    pub gdp_qk_heads: usize,
    /// GDP value heads (`ssm.time_step_rank`).
    pub gdp_v_heads: usize,
    /// GDP QK head width (`ssm.state_size`).
    pub gdp_qk_dim: usize,
    /// GDP value head width (`ssm.inner_size / ssm.group_count`).
    pub gdp_v_dim: usize,
    /// GDP short-convolution kernel (`ssm.conv_kernel`).
    pub gdp_conv_kernel: usize,
    /// Householder factors per GDP block: fixed at 3 by the llama.cpp
    /// implementation, which has no metadata key for it.
    pub gdp_householder: usize,
    /// Log-decay floor (`ssm.decay_min`) when llama.cpp applies it.
    pub gdp_decay_lower_bound: Option<f32>,
    /// Wide-residual streams (`hyper_connection.count`).
    pub wide_streams: usize,
}

/// Plan slots of one GGUF block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufBlockSlot {
    /// Slot holding the mixer.
    pub mixer: usize,
    /// Slot holding the FFN. MoE shares its mixer's slot; a dense FFN is its
    /// own Megatron slot right after the mixer, as in the `params.json` plan.
    /// `None` when the block has no FFN.
    pub ffn: Option<usize>,
}

/// A NemoChonk GGUF: decoded geometry, the 72-slot plan and the slot of every
/// GGUF block.
#[derive(Debug, Clone, PartialEq)]
pub struct NemoChonkGguf {
    pub cfg: NemoChonkGgufConfig,
    pub plan: LayerPlan,
    /// `block_slots[blk]` locates GGUF block `blk` in the plan.
    pub block_slots: Vec<GgufBlockSlot>,
}

/// One metadata entry per GGUF block: a scalar is broadcast to every block.
fn per_block(g: &Gguf, key: &str, blocks: usize) -> Result<Vec<u64>> {
    let val = g.meta_value(key)?;
    let one = |v: &Value| -> Result<u64> {
        v.as_u64().ok_or_else(|| {
            ValidationError::MetadataTypeMismatch {
                key: key.to_owned(),
                expected: "u64",
                actual: v.kind(),
            }
            .into()
        })
    };
    match val {
        Value::Array(values) => {
            if values.len() != blocks {
                return Err(ValidationError::MetadataOutOfRange {
                    key: key.to_owned(),
                    expected: "one entry per block",
                }
                .into());
            }
            values.iter().map(one).collect()
        }
        v => {
            let v = one(v)?;
            Ok(vec![v; blocks])
        }
    }
}

fn meta_usize(g: &Gguf, key: &str) -> Result<usize> {
    Ok(g.meta_usize(key)?)
}

fn meta_f32(g: &Gguf, key: &str) -> Result<f32> {
    Ok(g.meta_f64(key)? as f32)
}

fn meta_opt_f32(g: &Gguf, key: &str) -> Result<Option<f32>> {
    match g.meta.get(key) {
        None => Ok(None),
        Some(Value::F32(v)) => Ok(Some(*v)),
        Some(Value::F64(v)) => Ok(Some(*v as f32)),
        Some(v) => Err(ValidationError::MetadataTypeMismatch {
            key: key.to_owned(),
            expected: "f32",
            actual: v.kind(),
        }
        .into()),
    }
}

impl NemoChonkGgufConfig {
    /// Reads the `nemochonk.*` metadata of `g` (`general.architecture` is
    /// checked by [`NemoChonkGguf::open`]).
    pub fn from_gguf(g: &Gguf, blocks: usize) -> Result<Self> {
        let dim = meta_usize(g, &format!("{KEY}embedding_length"))?;
        let n_heads = meta_usize(g, &format!("{KEY}attention.head_count"))?;
        let head_dim = meta_usize(g, &format!("{KEY}attention.key_length"))?;
        if let Some(v) = g.meta.get(&format!("{KEY}attention.value_length"))
            && v.as_u64() != Some(head_dim as u64)
        {
            return Err(ValidationError::MetadataOutOfRange {
                key: format!("{KEY}attention.value_length"),
                expected: "attention.key_length",
            }
            .into());
        }

        let head_count_kv = per_block(g, &format!("{KEY}attention.head_count_kv"), blocks)?;
        let mut n_kv_heads = None;
        for (blk, &n) in head_count_kv.iter().enumerate() {
            if n == 0 {
                continue;
            }
            match n_kv_heads {
                None => n_kv_heads = Some(n),
                Some(prev) if prev == n => {}
                Some(_) => {
                    return Err(ValidationError::MetadataOutOfRange {
                        key: format!("{KEY}attention.head_count_kv"),
                        expected: "one KV head count for every attention block",
                    }
                    .into());
                }
            }
            if n > n_heads as u64 {
                return Err(ValidationError::MetadataOutOfRange {
                    key: format!("{KEY}attention.head_count_kv[{blk}]"),
                    expected: "at most attention.head_count",
                }
                .into());
            }
        }
        let n_kv_heads = n_kv_heads.ok_or(ValidationError::MetadataOutOfRange {
            key: format!("{KEY}attention.head_count_kv"),
            expected: "at least one attention block",
        })? as usize;
        if !n_heads.is_multiple_of(n_kv_heads) {
            return Err(ValidationError::MetadataOutOfRange {
                key: format!("{KEY}attention.head_count"),
                expected: "a multiple of attention.head_count_kv",
            }
            .into());
        }

        let ffn = per_block(g, &format!("{KEY}feed_forward_length"), blocks)?;
        let expert_ffn = per_block(g, &format!("{KEY}expert_feed_forward_length"), blocks)?;
        let mut hidden_dim = 0u64;
        let mut expert_hidden = 0u64;
        for blk in 0..blocks {
            if ffn[blk] > 0 && expert_ffn[blk] > 0 {
                return Err(ValidationError::MetadataOutOfRange {
                    key: format!("{KEY}feed_forward_length[{blk}]"),
                    expected: "a dense or an expert FFN, not both",
                }
                .into());
            }
            hidden_dim = hidden_dim.max(ffn[blk]);
            expert_hidden = expert_hidden.max(expert_ffn[blk]);
        }

        let vocab_size = match g.meta.get(&format!("{KEY}vocab_size")) {
            Some(v) => v
                .as_u64()
                .ok_or_else(|| ValidationError::MetadataTypeMismatch {
                    key: format!("{KEY}vocab_size"),
                    expected: "u64",
                    actual: v.kind(),
                })? as usize,
            None => g
                .meta
                .get("tokenizer.ggml.tokens")
                .and_then(Value::as_array)
                .map(<[Value]>::len)
                .ok_or(ValidationError::MissingMetadata {
                    key: format!("{KEY}vocab_size"),
                })?,
        };

        let group = meta_usize(g, &format!("{KEY}ssm.group_count"))?;
        let time_step = meta_usize(g, &format!("{KEY}ssm.time_step_rank"))?;
        let state = meta_usize(g, &format!("{KEY}ssm.state_size"))?;
        let inner = meta_usize(g, &format!("{KEY}ssm.inner_size"))?;
        if time_step != group || group == 0 || !inner.is_multiple_of(group) {
            return Err(ValidationError::MetadataOutOfRange {
                key: format!("{KEY}ssm.group_count"),
                expected: "a positive count equal to ssm.time_step_rank, dividing ssm.inner_size",
            }
            .into());
        }
        // llama.cpp clamps the log-decay only for a negative bound; a
        // non-negative one is ignored there, so it must not tighten us either.
        let decay_min = meta_opt_f32(g, &format!("{KEY}ssm.decay_min"))?.filter(|v| *v < 0.0);

        let gating = meta_usize(g, &format!("{KEY}expert_gating_func"))?;
        if gating != 2 {
            return Err(ValidationError::MetadataOutOfRange {
                key: format!("{KEY}expert_gating_func"),
                expected: "2 (sigmoid)",
            }
            .into());
        }
        if !g.meta_bool(&format!("{KEY}expert_weights_norm"))? {
            return Err(ValidationError::MetadataOutOfRange {
                key: format!("{KEY}expert_weights_norm"),
                expected: "true (the router normalizes the selected scores)",
            }
            .into());
        }
        if g.meta_str(&format!("{KEY}router_bias_space"))? != "score" {
            return Err(ValidationError::MetadataOutOfRange {
                key: format!("{KEY}router_bias_space"),
                expected: "score",
            }
            .into());
        }

        let cfg = Self {
            dim,
            head_dim,
            hidden_dim: hidden_dim as usize,
            n_heads,
            n_kv_heads,
            rope_theta: meta_f32(g, &format!("{KEY}rope.freq_base"))?,
            norm_eps: meta_f32(g, &format!("{KEY}attention.layer_norm_rms_epsilon"))?,
            vocab_size,
            max_position_embeddings: meta_usize(g, &format!("{KEY}context_length"))?,
            dsa_topk: meta_usize(g, &format!("{KEY}attention.indexer.top_k"))?,
            dsa_heads: meta_usize(g, &format!("{KEY}attention.indexer.head_count"))?,
            dsa_head_dim: meta_usize(g, &format!("{KEY}attention.indexer.key_length"))?,
            dsa_norm_eps: meta_f32(g, &format!("{KEY}attention.layer_norm_epsilon"))?,
            n_experts: meta_usize(g, &format!("{KEY}expert_count"))?,
            experts_per_tok: meta_usize(g, &format!("{KEY}expert_used_count"))?,
            expert_hidden: expert_hidden as usize,
            expert_latent: meta_usize(g, &format!("{KEY}moe_latent_size"))?,
            n_shared_experts: meta_usize(g, &format!("{KEY}expert_shared_count"))?,
            routed_scale: meta_f32(g, &format!("{KEY}expert_weights_scale"))?,
            gdp_qk_heads: group,
            gdp_v_heads: time_step,
            gdp_qk_dim: state,
            gdp_v_dim: inner / group,
            gdp_conv_kernel: meta_usize(g, &format!("{KEY}ssm.conv_kernel"))?,
            gdp_householder: 3,
            gdp_decay_lower_bound: decay_min,
            wide_streams: meta_usize(g, &format!("{KEY}hyper_connection.count"))?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Structural checks the runtime relies on.
    pub fn validate(&self) -> Result<()> {
        let check = |cond: bool, key: &str, expected: &'static str| -> Result<()> {
            if cond {
                Ok(())
            } else {
                Err(ValidationError::MetadataOutOfRange {
                    key: key.to_owned(),
                    expected,
                }
                .into())
            }
        };
        check(
            self.dim > 0,
            &format!("{KEY}embedding_length"),
            "a positive width",
        )?;
        check(
            self.head_dim > 0,
            &format!("{KEY}attention.key_length"),
            "a positive width",
        )?;
        check(
            self.n_heads > 0,
            &format!("{KEY}attention.head_count"),
            "a positive count",
        )?;
        check(
            self.dim.is_multiple_of(32),
            &format!("{KEY}embedding_length"),
            "a multiple of 32 (FP8 block width)",
        )?;
        check(
            self.dsa_topk > 0 && self.dsa_topk <= self.max_position_embeddings,
            &format!("{KEY}attention.indexer.top_k"),
            "between 1 and context_length",
        )?;
        check(
            self.dsa_heads > 0,
            &format!("{KEY}attention.indexer.head_count"),
            "a positive count",
        )?;
        check(
            self.dsa_head_dim > 0,
            &format!("{KEY}attention.indexer.key_length"),
            "a positive width",
        )?;
        check(
            self.dsa_norm_eps.is_finite() && self.dsa_norm_eps > 0.0,
            &format!("{KEY}attention.layer_norm_epsilon"),
            "a positive finite value",
        )?;
        check(
            self.norm_eps.is_finite() && self.norm_eps > 0.0,
            &format!("{KEY}attention.layer_norm_rms_epsilon"),
            "a positive finite value",
        )?;
        check(
            self.rope_theta.is_finite() && self.rope_theta > 0.0,
            &format!("{KEY}rope.freq_base"),
            "a positive finite value",
        )?;
        check(
            self.n_experts > 0,
            &format!("{KEY}expert_count"),
            "a positive count",
        )?;
        check(
            self.experts_per_tok > 0 && self.experts_per_tok <= self.n_experts,
            &format!("{KEY}expert_used_count"),
            "between 1 and expert_count",
        )?;
        check(
            self.expert_hidden > 0 && self.expert_hidden.is_multiple_of(32),
            &format!("{KEY}expert_feed_forward_length"),
            "a positive multiple of 32",
        )?;
        check(
            self.expert_latent > 0 && self.expert_latent.is_multiple_of(32),
            &format!("{KEY}moe_latent_size"),
            "a positive multiple of 32",
        )?;
        check(
            self.n_shared_experts > 0,
            &format!("{KEY}expert_shared_count"),
            "a positive count",
        )?;
        check(
            self.routed_scale.is_finite() && self.routed_scale > 0.0,
            &format!("{KEY}expert_weights_scale"),
            "a positive finite value",
        )?;
        check(
            self.gdp_qk_heads > 0 && self.gdp_v_heads > 0,
            &format!("{KEY}ssm.group_count"),
            "positive head counts",
        )?;
        check(
            self.gdp_v_heads.is_multiple_of(self.gdp_qk_heads),
            &format!("{KEY}ssm.time_step_rank"),
            "a multiple of ssm.group_count",
        )?;
        check(
            self.gdp_qk_dim > 0,
            &format!("{KEY}ssm.state_size"),
            "a positive width",
        )?;
        check(
            self.gdp_v_dim > 0,
            &format!("{KEY}ssm.inner_size"),
            "a positive width",
        )?;
        check(
            self.gdp_conv_kernel > 1,
            &format!("{KEY}ssm.conv_kernel"),
            "at least 2",
        )?;
        check(
            self.wide_streams > 0,
            &format!("{KEY}hyper_connection.count"),
            "a positive count",
        )?;
        Ok(())
    }
}

impl NemoChonkGguf {
    /// Requires the `nemochonk` architecture, reads its metadata, rebuilds the
    /// layer plan and validates the whole tensor inventory.
    pub fn open(g: &Gguf) -> Result<Self> {
        g.require_model_file()?;
        g.require_architecture(&[GGUF_ARCH])?;
        if let Some(v) = g.meta.get(&format!("{KEY}nextn_predict_layers"))
            && v.as_u64().unwrap_or(0) > 0
        {
            return Err(ValidationError::MetadataOutOfRange {
                key: format!("{KEY}nextn_predict_layers"),
                expected: "0 in the main model file (the MTP head is a separate draft GGUF)",
            }
            .into());
        }
        let blocks = meta_usize(g, &format!("{KEY}block_count"))?;
        let cfg = NemoChonkGgufConfig::from_gguf(g, blocks)?;
        let (plan, block_slots) = layer_plan(g, blocks)?;
        validate_inventory(g, &cfg, &plan, &block_slots)?;
        Ok(Self {
            cfg,
            plan,
            block_slots,
        })
    }
}

/// Rebuilds the pattern `M-*EMEM-...` from the per-block metadata and the
/// indexer tensors, then lays it out as slots with each FFN on its mixer slot.
fn layer_plan(g: &Gguf, blocks: usize) -> Result<(LayerPlan, Vec<GgufBlockSlot>)> {
    let head_count_kv = per_block(g, &format!("{KEY}attention.head_count_kv"), blocks)?;
    let ffn = per_block(g, &format!("{KEY}feed_forward_length"), blocks)?;
    let expert_ffn = per_block(g, &format!("{KEY}expert_feed_forward_length"), blocks)?;

    let mut pattern = String::new();
    let mut dsa = Vec::with_capacity(blocks);
    for blk in 0..blocks {
        let is_gdp = head_count_kv[blk] == 0;
        pattern.push(if is_gdp { 'M' } else { '*' });
        dsa.push(!is_gdp && g.contains_tensor(&format!("blk.{blk}.indexer.attn_k.weight")));
        if ffn[blk] > 0 {
            pattern.push('-');
        } else if expert_ffn[blk] > 0 {
            pattern.push('E');
        }
    }

    let mut slots = vec![LayerSlot::default(); pattern.len()];
    let mut block_slots = Vec::with_capacity(blocks);
    let mut blk = 0usize;
    for (pos, ch) in pattern.chars().enumerate() {
        match ch {
            'M' | '*' => {
                let mixer = if ch == 'M' {
                    SlotKind::Gdp
                } else {
                    SlotKind::Attn { dsa: dsa[blk] }
                };
                slots[pos] = LayerSlot::from_kinds(&[mixer]);
                block_slots.push(GgufBlockSlot {
                    mixer: pos,
                    ffn: None,
                });
                blk += 1;
            }
            '-' => {
                slots[pos] = LayerSlot::from_kinds(&[SlotKind::DenseFfn]);
                block_slots.last_mut().expect("a FFN follows a mixer").ffn = Some(pos);
            }
            'E' => {
                let mixer = slots[pos - 1].mixer().expect("a FFN follows a mixer");
                slots[pos - 1] = LayerSlot::from_kinds(&[mixer, SlotKind::Moe]);
                block_slots.last_mut().expect("a FFN follows a mixer").ffn = Some(pos - 1);
            }
            _ => unreachable!("only M, *, - and E are pushed"),
        }
    }
    Ok((LayerPlan::from_slots(slots), block_slots))
}

/// Compares shapes ignoring trailing singleton dimensions, which GGUF writers
/// add freely (`[3072]` is commonly stored as `[3072, 1, 1, 1]`).
fn same_shape(actual: &[u64], expected: &[u64]) -> bool {
    fn trim(dims: &[u64]) -> &[u64] {
        let mut end = dims.len();
        while end > 1 && dims[end - 1] == 1 {
            end -= 1;
        }
        &dims[..end]
    }
    trim(actual) == trim(expected)
}

fn expect(g: &Gguf, expected: &mut BTreeSet<String>, name: &str, dims: &[u64]) -> Result<()> {
    let t = g.tensor(name)?;
    if !same_shape(&t.dims, dims) {
        return Err(ValidationError::ShapeMismatch {
            name: name.to_owned(),
            expected: dims.to_vec(),
            actual: t.dims.clone(),
        }
        .into());
    }
    expected.insert(name.to_owned());
    Ok(())
}

fn expect_mxfp4(g: &Gguf, expected: &mut BTreeSet<String>, name: &str, dims: &[u64]) -> Result<()> {
    expect(g, expected, name, dims)?;
    let t = g.tensor(name)?;
    if t.ty != GgmlType::Mxfp4 {
        return Err(ValidationError::DtypeMismatch {
            name: name.to_owned(),
            expected: vec![GgmlType::Mxfp4],
            actual: t.ty,
        }
        .into());
    }
    Ok(())
}

/// Every tensor the `nemochonk` metadata and plan imply, with exact shapes,
/// and nothing else.
fn validate_inventory(
    g: &Gguf,
    cfg: &NemoChonkGgufConfig,
    plan: &LayerPlan,
    block_slots: &[GgufBlockSlot],
) -> Result<()> {
    let dim = cfg.dim as u64;
    let streams = cfg.wide_streams as u64;
    let qw = (cfg.gdp_qk_heads * cfg.gdp_qk_dim) as u64;
    let kw = qw * cfg.gdp_householder as u64;
    let vw = (cfg.gdp_householder * cfg.gdp_v_heads * cfg.gdp_v_dim) as u64;
    let ow = (cfg.gdp_v_heads * cfg.gdp_v_dim) as u64;
    let q_dim = (cfg.n_heads * cfg.head_dim) as u64;
    let kv_dim = (cfg.n_kv_heads * cfg.head_dim) as u64;

    let mut expected = BTreeSet::new();
    expect(
        g,
        &mut expected,
        "token_embd.weight",
        &[dim, cfg.vocab_size as u64],
    )?;
    expect(g, &mut expected, "output_norm.weight", &[dim])?;
    expect(g, &mut expected, "hc_head_read.weight", &[streams])?;
    if g.contains_tensor("output.weight") {
        expect(
            g,
            &mut expected,
            "output.weight",
            &[dim, cfg.vocab_size as u64],
        )?;
    }

    for (blk, slot) in block_slots.iter().enumerate() {
        let s = plan.slot(slot.mixer);
        let p = format!("blk.{blk}.");
        let t = |name: &str| format!("{p}{name}");
        expect(g, &mut expected, &t("attn_norm.weight"), &[dim])?;
        expect(g, &mut expected, &t("hc_attn_read.weight"), &[streams])?;
        expect(g, &mut expected, &t("hc_attn_write.weight"), &[streams])?;
        expect(
            g,
            &mut expected,
            &t("hc_attn_mix.weight"),
            &[streams, streams],
        )?;
        match s.mixer().expect("every GGUF block has a mixer") {
            SlotKind::Gdp => {
                expect(g, &mut expected, &t("attn_q.weight"), &[dim, qw])?;
                expect(g, &mut expected, &t("attn_k.weight"), &[dim, kw])?;
                expect(g, &mut expected, &t("attn_v.weight"), &[dim, vw])?;
                expect(g, &mut expected, &t("attn_output.weight"), &[ow, dim])?;
                expect(g, &mut expected, &t("attn_gate.weight"), &[dim, ow])?;
                expect(
                    g,
                    &mut expected,
                    &t("ssm_conv1d.weight"),
                    &[cfg.gdp_conv_kernel as u64, qw + kw + vw],
                )?;
                expect(
                    g,
                    &mut expected,
                    &t("ssm_alpha.weight"),
                    &[dim, cfg.gdp_qk_heads as u64],
                )?;
                expect(
                    g,
                    &mut expected,
                    &t("ssm_beta.weight"),
                    &[dim, (cfg.gdp_qk_heads * cfg.gdp_householder) as u64],
                )?;
                expect(
                    g,
                    &mut expected,
                    &t("ssm_a.weight"),
                    &[cfg.gdp_qk_heads as u64],
                )?;
                expect(
                    g,
                    &mut expected,
                    &t("ssm_dt.bias"),
                    &[cfg.gdp_qk_heads as u64],
                )?;
                expect(g, &mut expected, &t("ssm_norm.weight"), &[ow])?;
            }
            SlotKind::Attn { dsa } => {
                expect(g, &mut expected, &t("attn_q.weight"), &[dim, q_dim])?;
                expect(g, &mut expected, &t("attn_k.weight"), &[dim, kv_dim])?;
                expect(g, &mut expected, &t("attn_v.weight"), &[dim, kv_dim])?;
                expect(g, &mut expected, &t("attn_output.weight"), &[q_dim, dim])?;
                if dsa {
                    let n = cfg.dsa_head_dim as u64;
                    let h = cfg.dsa_heads as u64;
                    expect(g, &mut expected, &t("indexer.attn_k.weight"), &[dim, n])?;
                    expect(
                        g,
                        &mut expected,
                        &t("indexer.attn_q_b.weight"),
                        &[dim, h * n],
                    )?;
                    expect(g, &mut expected, &t("indexer.proj.weight"), &[dim, h])?;
                    expect(g, &mut expected, &t("indexer.q_norm.weight"), &[dim])?;
                    expect(g, &mut expected, &t("indexer.q_norm.bias"), &[dim])?;
                    expect(g, &mut expected, &t("indexer.k_norm.weight"), &[n])?;
                    expect(g, &mut expected, &t("indexer.k_norm.bias"), &[n])?;
                }
            }
            other => unreachable!("mixer() returns only mixer kinds, got {other}"),
        }

        let ffn = slot.ffn.map(|ffn| plan.slot(ffn));
        if ffn.is_some_and(|ffn| ffn.has(SlotKind::Moe)) {
            let latent = cfg.expert_latent as u64;
            let hidden = cfg.expert_hidden as u64;
            let n = cfg.n_experts as u64;
            expect(g, &mut expected, &t("ffn_norm.weight"), &[dim])?;
            expect(g, &mut expected, &t("hc_ffn_read.weight"), &[streams])?;
            expect(g, &mut expected, &t("hc_ffn_write.weight"), &[streams])?;
            expect(
                g,
                &mut expected,
                &t("hc_ffn_mix.weight"),
                &[streams, streams],
            )?;
            expect(g, &mut expected, &t("hc_moe_read.weight"), &[streams])?;
            expect(g, &mut expected, &t("ffn_pre_exp_norm.weight"), &[dim])?;
            expect(g, &mut expected, &t("ffn_gate_inp.weight"), &[dim, n])?;
            expect(g, &mut expected, &t("exp_probs_b.bias"), &[n])?;
            expect(
                g,
                &mut expected,
                &t("ffn_latent_down.weight"),
                &[dim, latent],
            )?;
            expect(g, &mut expected, &t("ffn_latent_up.weight"), &[latent, dim])?;
            expect(g, &mut expected, &t("ffn_routed_norm.weight"), &[latent])?;
            expect_mxfp4(
                g,
                &mut expected,
                &t("ffn_up_exps.weight"),
                &[latent, hidden, n],
            )?;
            expect_mxfp4(
                g,
                &mut expected,
                &t("ffn_down_exps.weight"),
                &[hidden, latent, n],
            )?;
            expect(g, &mut expected, &t("ffn_up_shexp.weight"), &[dim, hidden])?;
            expect(
                g,
                &mut expected,
                &t("ffn_down_shexp.weight"),
                &[hidden, dim],
            )?;
        } else if ffn.is_some_and(|ffn| ffn.has(SlotKind::DenseFfn)) {
            let hidden = cfg.hidden_dim as u64;
            expect(g, &mut expected, &t("ffn_norm.weight"), &[dim])?;
            expect(g, &mut expected, &t("hc_ffn_read.weight"), &[streams])?;
            expect(g, &mut expected, &t("hc_ffn_write.weight"), &[streams])?;
            expect(
                g,
                &mut expected,
                &t("hc_ffn_mix.weight"),
                &[streams, streams],
            )?;
            expect(g, &mut expected, &t("ffn_up.weight"), &[dim, hidden])?;
            expect(g, &mut expected, &t("ffn_down.weight"), &[hidden, dim])?;
        }
    }

    let present: BTreeSet<String> = g.tensors.keys().cloned().collect();
    if let Some(missing) = expected.difference(&present).next() {
        return Err(ValidationError::MissingTensor {
            name: missing.clone(),
        }
        .into());
    }
    let unexpected: Vec<String> = present.difference(&expected).cloned().collect();
    if !unexpected.is_empty() {
        return Err(ValidationError::UnconsumedTensors {
            tensors: unexpected,
        }
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::test_gguf::GgufBuilder;

    /// Small but structurally complete: block 0 is GDP + dense FFN, block 1 is
    /// DSA attention + MoE.
    const DIM: u64 = 64;
    const VOCAB: u64 = 128;
    const STREAMS: u64 = 1;
    const HEADS: u64 = 4;
    const HEAD_DIM: u64 = 16;
    const KV_HEADS: u64 = 1;
    const DENSE: u64 = 32;
    const EXPERTS: u64 = 10;
    const LATENT: u64 = 32;
    const EXPERT_HIDDEN: u64 = 32;
    const DSA_HEADS: u64 = 2;
    const DSA_DIM: u64 = 8;
    const GDP_HEADS: u64 = 1;
    const GDP_STATE: u64 = 8;
    const GDP_INNER: u64 = 8;
    const GDP_CONV: u64 = 2;
    const HOUSEHOLDER: u64 = 3;

    fn qw() -> u64 {
        GDP_HEADS * GDP_STATE
    }
    fn vw() -> u64 {
        HOUSEHOLDER * GDP_HEADS * (GDP_INNER / GDP_HEADS)
    }

    /// Every tensor of the fixture with its GGUF dims (`dims[0]` contiguous).
    fn inventory() -> Vec<(String, Vec<u64>)> {
        let mut out = vec![
            ("token_embd.weight".to_owned(), vec![DIM, VOCAB]),
            ("output.weight".to_owned(), vec![DIM, VOCAB]),
            ("output_norm.weight".to_owned(), vec![DIM]),
            ("hc_head_read.weight".to_owned(), vec![STREAMS]),
        ];
        // Block 0: GDP mixer + dense FFN.
        let b = "blk.0.";
        let mut push = |name: &str, dims: Vec<u64>| out.push((format!("{b}{name}"), dims));
        push("attn_norm.weight", vec![DIM]);
        push("hc_attn_read.weight", vec![STREAMS]);
        push("hc_attn_write.weight", vec![STREAMS]);
        push("hc_attn_mix.weight", vec![STREAMS, STREAMS]);
        push("attn_q.weight", vec![DIM, qw()]);
        push("attn_k.weight", vec![DIM, HOUSEHOLDER * qw()]);
        push("attn_v.weight", vec![DIM, vw()]);
        push(
            "attn_output.weight",
            vec![GDP_HEADS * (GDP_INNER / GDP_HEADS), DIM],
        );
        push(
            "attn_gate.weight",
            vec![DIM, GDP_HEADS * (GDP_INNER / GDP_HEADS)],
        );
        push(
            "ssm_conv1d.weight",
            vec![GDP_CONV, qw() + HOUSEHOLDER * qw() + vw()],
        );
        push("ssm_alpha.weight", vec![DIM, GDP_HEADS]);
        push("ssm_beta.weight", vec![DIM, HOUSEHOLDER * GDP_HEADS]);
        push("ssm_a.weight", vec![GDP_HEADS]);
        push("ssm_dt.bias", vec![GDP_HEADS]);
        push("ssm_norm.weight", vec![GDP_HEADS * (GDP_INNER / GDP_HEADS)]);
        push("ffn_norm.weight", vec![DIM]);
        push("hc_ffn_read.weight", vec![STREAMS]);
        push("hc_ffn_write.weight", vec![STREAMS]);
        push("hc_ffn_mix.weight", vec![STREAMS, STREAMS]);
        push("ffn_up.weight", vec![DIM, DENSE]);
        push("ffn_down.weight", vec![DENSE, DIM]);
        // Block 1: DSA attention + MoE.
        let b = "blk.1.";
        let mut push = |name: &str, dims: Vec<u64>| out.push((format!("{b}{name}"), dims));
        push("attn_norm.weight", vec![DIM]);
        push("hc_attn_read.weight", vec![STREAMS]);
        push("hc_attn_write.weight", vec![STREAMS]);
        push("hc_attn_mix.weight", vec![STREAMS, STREAMS]);
        push("attn_q.weight", vec![DIM, HEADS * HEAD_DIM]);
        push("attn_k.weight", vec![DIM, KV_HEADS * HEAD_DIM]);
        push("attn_v.weight", vec![DIM, KV_HEADS * HEAD_DIM]);
        push("attn_output.weight", vec![HEADS * HEAD_DIM, DIM]);
        push("indexer.attn_k.weight", vec![DIM, DSA_DIM]);
        push("indexer.attn_q_b.weight", vec![DIM, DSA_HEADS * DSA_DIM]);
        push("indexer.proj.weight", vec![DIM, DSA_HEADS]);
        push("indexer.q_norm.weight", vec![DIM]);
        push("indexer.q_norm.bias", vec![DIM]);
        push("indexer.k_norm.weight", vec![DSA_DIM]);
        push("indexer.k_norm.bias", vec![DSA_DIM]);
        push("ffn_norm.weight", vec![DIM]);
        push("hc_ffn_read.weight", vec![STREAMS]);
        push("hc_ffn_write.weight", vec![STREAMS]);
        push("hc_ffn_mix.weight", vec![STREAMS, STREAMS]);
        push("hc_moe_read.weight", vec![STREAMS]);
        push("ffn_pre_exp_norm.weight", vec![DIM]);
        push("ffn_gate_inp.weight", vec![DIM, EXPERTS]);
        push("exp_probs_b.bias", vec![EXPERTS]);
        push("ffn_latent_down.weight", vec![DIM, LATENT]);
        push("ffn_latent_up.weight", vec![LATENT, DIM]);
        push("ffn_routed_norm.weight", vec![LATENT]);
        push("ffn_up_exps.weight", vec![LATENT, EXPERT_HIDDEN, EXPERTS]);
        push("ffn_down_exps.weight", vec![EXPERT_HIDDEN, LATENT, EXPERTS]);
        push("ffn_up_shexp.weight", vec![DIM, EXPERT_HIDDEN]);
        push("ffn_down_shexp.weight", vec![EXPERT_HIDDEN, DIM]);
        out
    }

    /// Fixture overrides for the negative tests.
    #[derive(Default)]
    struct Variant {
        skip: Option<String>,
        extra: Option<(String, Vec<u64>)>,
        reshape: Option<(String, Vec<u64>)>,
        experts_f32: bool,
        arch: Option<String>,
    }

    fn data_len(dims: &[u64], ty: GgmlType) -> usize {
        let numel: u64 = dims.iter().product();
        match ty {
            GgmlType::F32 => numel as usize * 4,
            GgmlType::Mxfp4 => numel as usize / 32 * 17,
            other => panic!("fixture has no data for {other}"),
        }
    }

    fn build(v: Variant) -> Vec<u8> {
        let mut b = GgufBuilder::new(3);
        b.add_meta_str(
            "general.architecture",
            v.arch.as_deref().unwrap_or("nemochonk"),
        );
        b.add_meta_str("general.type", "model");
        b.add_meta_u32("nemochonk.block_count", 2);
        b.add_meta_u32("nemochonk.context_length", 128);
        b.add_meta_u32("nemochonk.embedding_length", DIM as u32);
        b.add_meta_array_u32("nemochonk.feed_forward_length", &[DENSE as u32, 0]);
        b.add_meta_u32("nemochonk.attention.head_count", HEADS as u32);
        b.add_meta_array_u32("nemochonk.attention.head_count_kv", &[0, KV_HEADS as u32]);
        b.add_meta_u32("nemochonk.attention.key_length", HEAD_DIM as u32);
        b.add_meta_u32("nemochonk.attention.value_length", HEAD_DIM as u32);
        b.add_meta_f32("nemochonk.rope.freq_base", 10_000.0);
        b.add_meta_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
        b.add_meta_f32("nemochonk.attention.layer_norm_epsilon", 1e-6);
        b.add_meta_u32("nemochonk.expert_count", EXPERTS as u32);
        b.add_meta_u32("nemochonk.expert_used_count", EXPERTS as u32);
        b.add_meta_u32("nemochonk.expert_shared_count", 1);
        b.add_meta_array_u32(
            "nemochonk.expert_feed_forward_length",
            &[0, EXPERT_HIDDEN as u32],
        );
        b.add_meta_f32("nemochonk.expert_weights_scale", 3.16);
        b.add_meta_bool("nemochonk.expert_weights_norm", true);
        b.add_meta_u32("nemochonk.expert_gating_func", 2);
        b.add_meta_u32("nemochonk.moe_latent_size", LATENT as u32);
        b.add_meta_u32("nemochonk.attention.indexer.head_count", DSA_HEADS as u32);
        b.add_meta_u32("nemochonk.attention.indexer.key_length", DSA_DIM as u32);
        b.add_meta_u32("nemochonk.attention.indexer.top_k", 8);
        b.add_meta_u32("nemochonk.ssm.conv_kernel", GDP_CONV as u32);
        b.add_meta_u32("nemochonk.ssm.group_count", GDP_HEADS as u32);
        b.add_meta_u32("nemochonk.ssm.state_size", GDP_STATE as u32);
        b.add_meta_u32("nemochonk.ssm.time_step_rank", GDP_HEADS as u32);
        b.add_meta_u32("nemochonk.ssm.inner_size", GDP_INNER as u32);
        b.add_meta_str("nemochonk.router_bias_space", "score");
        b.add_meta_u32("nemochonk.hyper_connection.count", STREAMS as u32);
        b.add_meta_u32("nemochonk.vocab_size", VOCAB as u32);

        for (name, dims) in inventory() {
            if v.skip.as_deref() == Some(name.as_str()) {
                continue;
            }
            let dims = match &v.reshape {
                Some((n, d)) if *n == name => d.clone(),
                _ => dims,
            };
            let ty = if v.experts_f32 && name.ends_with("_exps.weight") {
                GgmlType::F32
            } else if name.ends_with("_exps.weight") {
                GgmlType::Mxfp4
            } else {
                GgmlType::F32
            };
            let data = vec![0u8; data_len(&dims, ty)];
            b.add_tensor(name.as_bytes(), &dims, ty, data);
        }
        if let Some((name, dims)) = &v.extra {
            let data = vec![0u8; data_len(dims, GgmlType::F32)];
            b.add_tensor(name.as_bytes(), dims, GgmlType::F32, data);
        }
        b.build()
    }

    fn open(v: Variant) -> Result<NemoChonkGguf> {
        NemoChonkGguf::open(&Gguf::from_bytes(build(v))?)
    }

    #[test]
    fn reads_metadata_and_rebuilds_the_plan() {
        let ng = open(Variant::default()).unwrap();
        let cfg = &ng.cfg;
        assert_eq!(cfg.dim, DIM as usize);
        assert_eq!(cfg.head_dim, HEAD_DIM as usize);
        assert_eq!(cfg.hidden_dim, DENSE as usize);
        assert_eq!(cfg.n_heads, HEADS as usize);
        assert_eq!(cfg.n_kv_heads, KV_HEADS as usize);
        assert_eq!(cfg.vocab_size, VOCAB as usize);
        assert_eq!(cfg.max_position_embeddings, 128);
        assert_eq!(cfg.dsa_heads, DSA_HEADS as usize);
        assert_eq!(cfg.dsa_head_dim, DSA_DIM as usize);
        assert_eq!(cfg.n_experts, EXPERTS as usize);
        assert_eq!(cfg.expert_hidden, EXPERT_HIDDEN as usize);
        assert_eq!(cfg.expert_latent, LATENT as usize);
        assert_eq!(cfg.gdp_qk_heads, GDP_HEADS as usize);
        assert_eq!(cfg.gdp_qk_dim, GDP_STATE as usize);
        assert_eq!(cfg.gdp_v_dim, (GDP_INNER / GDP_HEADS) as usize);
        assert_eq!(cfg.gdp_householder, 3);
        assert_eq!(cfg.gdp_decay_lower_bound, None);

        // "M-" + "*E": four slots. A dense FFN is its own slot after the
        // mixer, MoE shares its mixer's slot (the Megatron layout).
        assert_eq!(
            ng.block_slots,
            vec![
                GgufBlockSlot {
                    mixer: 0,
                    ffn: Some(1)
                },
                GgufBlockSlot {
                    mixer: 2,
                    ffn: Some(2)
                },
            ]
        );
        assert_eq!(ng.plan.len(), 4);
        assert_eq!(ng.plan.populated(), 3);
        assert_eq!(ng.plan.gdp(), 1);
        assert_eq!(ng.plan.attention(), 1);
        assert_eq!(ng.plan.dsa(), 1);
        assert_eq!(ng.plan.moe(), 1);
        assert_eq!(ng.plan.dense_ffn(), 1);
        assert_eq!(ng.plan.slot(0).kinds(), &[SlotKind::Gdp]);
        assert_eq!(ng.plan.slot(1).kinds(), &[SlotKind::DenseFfn]);
        assert_eq!(
            ng.plan.slot(2).kinds(),
            &[SlotKind::Attn { dsa: true }, SlotKind::Moe]
        );
        assert!(ng.plan.slot(3).is_empty());
    }

    /// `NEMOCHONK_GGUF=<file>` validates a real NemoChonk GGUF.
    #[test]
    fn real_gguf_inventory() {
        let Ok(path) = std::env::var("NEMOCHONK_GGUF") else {
            return;
        };
        let g = Gguf::open(path).unwrap();
        let ng = NemoChonkGguf::open(&g).unwrap();
        let c = &ng.cfg;
        assert_eq!(c.dim, 3072);
        assert_eq!(c.head_dim, 256);
        assert_eq!(c.hidden_dim, 12288);
        assert_eq!(c.n_heads, 16);
        assert_eq!(c.n_kv_heads, 1);
        assert_eq!(c.vocab_size, 262_144);
        assert_eq!(c.max_position_embeddings, 1_048_576);
        assert_eq!(c.dsa_topk, 2048);
        assert_eq!((c.dsa_heads, c.dsa_head_dim), (4, 128));
        assert_eq!(c.n_experts, 512);
        assert_eq!(c.experts_per_tok, 10);
        assert_eq!((c.expert_hidden, c.expert_latent), (4096, 768));
        assert_eq!(c.gdp_qk_heads, 24);
        assert_eq!(c.gdp_v_heads, 24);
        assert_eq!((c.gdp_qk_dim, c.gdp_v_dim), (128, 64));
        assert_eq!(c.gdp_conv_kernel, 4);
        assert_eq!(c.gdp_decay_lower_bound, None);
        assert_eq!(c.wide_streams, 3);
        assert_eq!(ng.block_slots.len(), 40);
        assert_eq!(ng.plan.len(), 72);
        assert_eq!(ng.plan.populated(), 44);
        assert_eq!(ng.plan.mixers(), 40);
        assert_eq!(ng.plan.gdp(), 32);
        assert_eq!(ng.plan.attention(), 8);
        assert_eq!(ng.plan.dsa(), 8);
        assert_eq!(ng.plan.moe(), 28);
        assert_eq!(ng.plan.dense_ffn(), 4);
    }

    #[test]
    fn rejects_the_wrong_architecture() {
        let err = open(Variant {
            arch: Some("mistral4".to_owned()),
            ..Variant::default()
        })
        .unwrap_err();
        assert!(matches!(
            err,
            crate::Error::Validation(ValidationError::UnsupportedArchitecture { ref actual, .. })
                if actual == "mistral4"
        ));
    }

    #[test]
    fn rejects_missing_and_stray_tensors() {
        let err = open(Variant {
            skip: Some("blk.1.attn_q.weight".to_owned()),
            ..Variant::default()
        })
        .unwrap_err();
        assert!(matches!(
            err,
            crate::Error::Validation(ValidationError::MissingTensor { ref name })
                if name == "blk.1.attn_q.weight"
        ));

        let err = open(Variant {
            extra: Some(("stray.weight".to_owned(), vec![4])),
            ..Variant::default()
        })
        .unwrap_err();
        assert!(matches!(
            err,
            crate::Error::Validation(ValidationError::UnconsumedTensors { ref tensors })
                if tensors == &vec!["stray.weight".to_owned()]
        ));
    }

    #[test]
    fn rejects_wrong_shapes_and_expert_dtypes() {
        let err = open(Variant {
            reshape: Some(("blk.0.attn_q.weight".to_owned(), vec![DIM, qw() + 1])),
            ..Variant::default()
        })
        .unwrap_err();
        assert!(matches!(
            err,
            crate::Error::Validation(ValidationError::ShapeMismatch { ref name, .. })
                if name == "blk.0.attn_q.weight"
        ));

        let err = open(Variant {
            experts_f32: true,
            ..Variant::default()
        })
        .unwrap_err();
        assert!(matches!(
            err,
            crate::Error::Validation(ValidationError::DtypeMismatch { ref name, .. })
                if name == "blk.1.ffn_up_exps.weight"
        ));
    }
}

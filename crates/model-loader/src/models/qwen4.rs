//! Qwen4 (`qwen4exp`) configuration and strict GGUF inventory validation.
//!
//! `qwen4exp` is a hybrid MoE. Most blocks are gated delta-net linear-attention
//! (recurrent) blocks; every `full_attention_interval`-th block is full GQA
//! attention with QSA (block-sparse) selection, and a trailing NextN/MTP block
//! carries the draft head. Hyper-connections replace the residual stream with
//! `hc` parallel streams of width `hidden`, and one optional PLE layer adds
//! n-gram hash embeddings.

use crate::{GgmlType, Gguf, Result, TensorSession, ValidationError, Value};

/// Maximum PLE head count the reference graph supports (`LLAMA_MAX_PLE_HEADS`).
const MAX_PLE_HEADS: usize = 64;
/// Maximum PLE n-gram size (`LLAMA_MAX_PLE_NGRAM`).
const MAX_PLE_NGRAM: usize = 8;

/// Parsed `qwen4exp` hyperparameters.
///
/// Grouped by the part of the forward pass that consumes them: model geometry,
/// attention, the QSA indexer, linear attention, MoE/FFN, hyper-connections and
/// PLE. Every per-layer vector is indexed by block and has `n_layer_all`
/// entries, so the trailing MTP block(s) are addressable too.
#[derive(Debug, Clone)]
pub struct Qwen4Config {
    // ---- model geometry ---------------------------------------------------
    /// Trunk blocks: `block_count - nextn_predict_layers`.
    pub n_layers: usize,
    /// All blocks in the file, including the trailing MTP block(s).
    pub n_layer_all: usize,
    /// Trailing multi-token-prediction (NextN) blocks.
    pub n_mtp: usize,
    /// Residual-stream width (`embedding_length`).
    pub hidden: usize,
    /// Vocabulary size, from the token-embedding row count.
    pub vocab: usize,
    /// Maximum context length (`context_length`).
    pub context_length: usize,
    /// RMSNorm epsilon shared by every norm in the graph.
    pub eps: f32,

    // ---- full attention ----------------------------------------------------
    /// Query heads (`attention.head_count`).
    pub n_heads: usize,
    /// Key/value heads (`attention.head_count_kv`).
    pub n_heads_kv: usize,
    /// Key/query head width (`attention.key_length`).
    pub head_dim_k: usize,
    /// Value head width (`attention.value_length`, defaults to `head_dim_k`).
    pub head_dim_v: usize,
    /// Rotary dimensions (`rope.dimension_count`).
    pub rope_dim: usize,
    /// IMRoPE section split (`rope.dimension_sections`), summing to `rope_dim / 2`.
    pub rope_sections: [usize; 4],
    /// RoPE frequency base (`rope.freq_base`).
    pub rope_theta: f32,
    /// Interval used to derive the layer types when the recurrent mask is absent.
    pub full_attn_interval: usize,
    /// `attention.recurrent_layers`: `true` = linear attention, `false` = full attention.
    pub recurrent: Vec<bool>,
    /// `attention.compress_ratios`: QSA cell-pooling ratio per layer, `0` = dense attention.
    pub compress_ratios: Vec<usize>,

    // ---- QSA indexer -------------------------------------------------------
    /// Lightning-indexer heads (`attention.indexer.head_count`).
    pub indexer_heads: usize,
    /// Indexer key width (`attention.indexer.key_length`).
    pub indexer_head_dim: usize,
    /// Token budget the QSA selection keeps (`attention.indexer.top_k`).
    pub indexer_top_k: usize,
    /// Shared compress ratio of every QSA layer (derived), `0` = no QSA layers.
    pub indexer_kpool: usize,

    // ---- linear attention (gated delta net) --------------------------------
    /// Depthwise conv kernel (`ssm.conv_kernel`).
    pub ssm_conv_kernel: usize,
    /// Value width (`ssm.inner_size`), equal to `ssm_state * ssm_time_step_rank`.
    pub ssm_inner: usize,
    /// Per-head state width (`ssm.state_size`), shared by keys and values.
    pub ssm_state: usize,
    /// Value heads (`ssm.time_step_rank`).
    pub ssm_time_step_rank: usize,
    /// Key heads (`ssm.group_count`).
    pub ssm_group_count: usize,

    // ---- MoE / FFN ---------------------------------------------------------
    /// Routed experts per block (`expert_count`).
    pub n_experts: usize,
    /// Experts activated per token (`expert_used_count`).
    pub n_expert_used: usize,
    /// Routed-expert FFN width per block (`expert_feed_forward_length`, scalar or array).
    pub expert_ff: Vec<usize>,
    /// Shared-expert FFN width (`expert_shared_feed_forward_length`).
    pub shared_expert_ff: usize,

    // ---- hyper-connections ------------------------------------------------
    /// Parallel residual streams per block (`hyper_connection.count`).
    pub hc: usize,
    /// Rank of the hyper-connection mixer (`hyper_connection.low_rank`).
    pub hc_low_rank: usize,

    // ---- PLE (per-layer embedding) ----------------------------------------
    /// Blocks carrying a PLE module (`ple.layers`).
    pub ple_layers: Vec<usize>,
    /// Hash n-gram size (`ple.ngram_size`), `0` when there is no PLE layer.
    pub ple_ngram: usize,
    /// Heads per n-gram (`ple.heads_per_ngram`).
    pub ple_heads_per_ngram: usize,
    /// Total hash heads, `(ple_ngram - 1) * ple_heads_per_ngram` (derived).
    pub ple_heads: usize,
    /// Depthwise conv kernel (`ple.conv_kernel`).
    pub ple_conv_kernel: usize,
    /// Token id that resets the hash window (`ple.eos_token_id`).
    pub ple_eos_token: u32,
    /// Token id hashed for image embeddings (`ple.image_token_id`), if present.
    pub ple_image_token: Option<u32>,
    /// Width of one PLE head (`embedding_length_per_layer_input`).
    pub ple_head_dim: usize,
    /// Per-position hash multipliers (`ple.layer_multipliers`), `ple_ngram` entries.
    pub ple_layer_multipliers: Vec<u64>,
    /// Row offset of each hash head in the shared table (`ple.head_offsets`).
    pub ple_head_offsets: Vec<u64>,
    /// Row count of each hash head (`ple.head_vocab_sizes`).
    pub ple_head_vocab_sizes: Vec<u64>,
}

impl Qwen4Config {
    /// Parse the `qwen4exp.*` metadata of an already-opened GGUF.
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        g.require_model_file()?;
        g.require_architecture(&["qwen4exp"])?;
        let p = "qwen4exp.";
        let key = |s: &str| format!("{p}{s}");
        let u = |s: &str| g.meta_usize(&key(s));
        let f = |s: &str| g.meta_f64(&key(s)).map(|v| v as f32);

        let n_layer_all = u("block_count")?;
        let n_mtp = u("nextn_predict_layers").unwrap_or(0);
        if n_mtp > n_layer_all {
            return Err(ValidationError::MetadataOutOfRange {
                key: key("nextn_predict_layers"),
                expected: "<= block_count",
            }
            .into());
        }
        let n_layers = n_layer_all - n_mtp;

        let token_embd = g.tensor_with_rank("token_embd.weight", 2)?;
        let vocab = token_embd.dims[1] as usize;

        let n_heads = u("attention.head_count")?;
        let n_heads_kv = u("attention.head_count_kv")?;
        let head_dim_k = u("attention.key_length")?;
        let head_dim_v = u("attention.value_length").unwrap_or(head_dim_k);
        let rope_dim = u("rope.dimension_count")?;
        let sections = meta_u64_array(g, &key("rope.dimension_sections"))?;
        if sections.len() != 4 {
            return Err(ValidationError::MetadataOutOfRange {
                key: key("rope.dimension_sections"),
                expected: "4 entries",
            }
            .into());
        }
        let rope_sections = [
            sections[0] as usize,
            sections[1] as usize,
            sections[2] as usize,
            sections[3] as usize,
        ];
        if rope_sections.iter().sum::<usize>() != rope_dim / 2 {
            return Err(ValidationError::MetadataOutOfRange {
                key: key("rope.dimension_sections"),
                expected: "sections summing to rope.dimension_count / 2",
            }
            .into());
        }
        let rope_theta = f("rope.freq_base")?;
        let full_attn_interval = u("full_attention_interval").unwrap_or(4);
        if full_attn_interval == 0 {
            return Err(ValidationError::MetadataOutOfRange {
                key: key("full_attention_interval"),
                expected: "> 0",
            }
            .into());
        }

        // Layer types: explicit per-layer mask when present, else the interval
        // pattern (the MTP block is always full attention).
        let recurrent = if g.meta.contains_key(&key("attention.recurrent_layers")) {
            let r = meta_bool_array(g, &key("attention.recurrent_layers"))?;
            if r.len() != n_layer_all {
                return Err(ValidationError::MetadataOutOfRange {
                    key: key("attention.recurrent_layers"),
                    expected: "block_count entries",
                }
                .into());
            }
            r
        } else {
            (0..n_layer_all)
                .map(|i| i < n_layers && (i + 1) % full_attn_interval != 0)
                .collect()
        };
        let compress_ratios = if g.meta.contains_key(&key("attention.compress_ratios")) {
            let r: Vec<usize> = meta_u64_array(g, &key("attention.compress_ratios"))?
                .into_iter()
                .map(|v| v as usize)
                .collect();
            if r.len() != n_layer_all {
                return Err(ValidationError::MetadataOutOfRange {
                    key: key("attention.compress_ratios"),
                    expected: "block_count entries",
                }
                .into());
            }
            r
        } else {
            vec![0; n_layer_all]
        };

        let indexer_heads = u("attention.indexer.head_count")?;
        let indexer_head_dim = u("attention.indexer.key_length")?;
        let indexer_top_k = u("attention.indexer.top_k")?;
        if indexer_heads == 0 || indexer_head_dim == 0 || indexer_top_k == 0 {
            return Err(ValidationError::MetadataOutOfRange {
                key: key("attention.indexer"),
                expected: "head_count, key_length and top_k > 0",
            }
            .into());
        }
        // QSA pools the indexer keys of compress-ratio cells; the whole model
        // shares one pool size that must divide the selection budget.
        let mut indexer_kpool = 0usize;
        for &r in &compress_ratios {
            if r == 0 {
                continue;
            }
            if indexer_kpool != 0 && r != indexer_kpool {
                return Err(ValidationError::MetadataOutOfRange {
                    key: key("attention.compress_ratios"),
                    expected: "one shared ratio across QSA layers",
                }
                .into());
            }
            indexer_kpool = r;
        }
        if indexer_kpool == 1 || (indexer_kpool > 0 && !indexer_top_k.is_multiple_of(indexer_kpool))
        {
            return Err(ValidationError::MetadataOutOfRange {
                key: key("attention.compress_ratios"),
                expected: "a ratio above 1 dividing indexer.top_k",
            }
            .into());
        }

        // ---- linear attention ----
        let ssm_conv_kernel = u("ssm.conv_kernel")?;
        let ssm_inner = u("ssm.inner_size")?;
        let ssm_state = u("ssm.state_size")?;
        let ssm_time_step_rank = u("ssm.time_step_rank")?;
        let ssm_group_count = u("ssm.group_count")?;
        if ssm_conv_kernel == 0
            || ssm_inner == 0
            || ssm_state == 0
            || ssm_time_step_rank == 0
            || ssm_group_count == 0
        {
            return Err(ValidationError::MetadataOutOfRange {
                key: key("ssm"),
                expected: "conv_kernel, inner_size, state_size, time_step_rank and group_count > 0",
            }
            .into());
        }
        if ssm_inner != ssm_state * ssm_time_step_rank {
            return Err(ValidationError::MetadataOutOfRange {
                key: key("ssm.inner_size"),
                expected: "ssm.state_size * ssm.time_step_rank",
            }
            .into());
        }

        // ---- MoE / FFN ----
        let n_experts = u("expert_count")?;
        let n_expert_used = u("expert_used_count")?;
        let shared_expert_ff = u("expert_shared_feed_forward_length")?;
        if n_experts == 0 || n_expert_used == 0 {
            return Err(ValidationError::MetadataOutOfRange {
                key: key("expert_count"),
                expected: "expert_count and expert_used_count > 0",
            }
            .into());
        }
        let expert_ff = match g.meta_value(&key("expert_feed_forward_length"))? {
            Value::Array(a) => {
                let mut v = Vec::with_capacity(a.len());
                for e in a {
                    v.push(
                        e.as_u64()
                            .ok_or_else(|| ValidationError::MetadataOutOfRange {
                                key: key("expert_feed_forward_length"),
                                expected: "integer array element",
                            })? as usize,
                    );
                }
                v
            }
            other => {
                let n = other
                    .as_u64()
                    .ok_or_else(|| ValidationError::MetadataOutOfRange {
                        key: key("expert_feed_forward_length"),
                        expected: "integer or integer array",
                    })? as usize;
                vec![n; n_layer_all]
            }
        };
        if expert_ff.len() != n_layer_all {
            return Err(ValidationError::MetadataOutOfRange {
                key: key("expert_feed_forward_length"),
                expected: "block_count entries",
            }
            .into());
        }

        // ---- hyper-connections ----
        let hc = u("hyper_connection.count")?;
        let hc_low_rank = u("hyper_connection.low_rank")?;
        if hc <= 1 || hc_low_rank == 0 {
            return Err(ValidationError::MetadataOutOfRange {
                key: key("hyper_connection"),
                expected: "count > 1 and low_rank > 0",
            }
            .into());
        }

        // ---- PLE ----
        let ple_layers: Vec<usize> = if g.meta.contains_key(&key("ple.layers")) {
            meta_u64_array(g, &key("ple.layers"))?
                .into_iter()
                .map(|v| v as usize)
                .collect()
        } else {
            Vec::new()
        };
        for &l in &ple_layers {
            if l >= n_layer_all {
                return Err(ValidationError::MetadataOutOfRange {
                    key: key("ple.layers"),
                    expected: "layer index < block_count",
                }
                .into());
            }
            // the PLE conv history lives in a recurrent-cache row
            if !recurrent[l] {
                return Err(ValidationError::MetadataOutOfRange {
                    key: key("ple.layers"),
                    expected: "PLE layers are linear-attention layers",
                }
                .into());
            }
        }
        let has_ple = !ple_layers.is_empty();
        let ple_ngram = if has_ple { u("ple.ngram_size")? } else { 0 };
        let ple_heads_per_ngram = if has_ple {
            u("ple.heads_per_ngram")?
        } else {
            0
        };
        let ple_conv_kernel = if has_ple { u("ple.conv_kernel")? } else { 0 };
        let ple_eos_token = if has_ple {
            u("ple.eos_token_id")? as u32
        } else {
            0
        };
        let ple_image_token = if has_ple && g.meta.contains_key(&key("ple.image_token_id")) {
            Some(u("ple.image_token_id")? as u32)
        } else {
            None
        };
        let ple_head_dim = if has_ple {
            u("embedding_length_per_layer_input")?
        } else {
            0
        };
        let ple_heads = if has_ple {
            if !(2..=MAX_PLE_NGRAM).contains(&ple_ngram) {
                return Err(ValidationError::MetadataOutOfRange {
                    key: key("ple.ngram_size"),
                    expected: "2..=8",
                }
                .into());
            }
            if ple_conv_kernel == 0 || ple_head_dim == 0 {
                return Err(ValidationError::MetadataOutOfRange {
                    key: key("ple"),
                    expected: "conv_kernel and embedding_length_per_layer_input > 0",
                }
                .into());
            }
            let heads = (ple_ngram - 1) * ple_heads_per_ngram;
            if heads == 0 || heads > MAX_PLE_HEADS {
                return Err(ValidationError::MetadataOutOfRange {
                    key: key("ple.heads_per_ngram"),
                    expected: "1..=64 derived heads",
                }
                .into());
            }
            heads
        } else {
            0
        };
        let (ple_layer_multipliers, ple_head_offsets, ple_head_vocab_sizes) = if has_ple {
            let mut mult = meta_u64_array(g, &key("ple.layer_multipliers"))?;
            let mut offsets = meta_u64_array(g, &key("ple.head_offsets"))?;
            let mut sizes = meta_u64_array(g, &key("ple.head_vocab_sizes"))?;
            if mult.len() < ple_ngram || offsets.len() < ple_heads || sizes.len() < ple_heads {
                return Err(ValidationError::MetadataOutOfRange {
                    key: key("ple"),
                    expected: "multipliers >= ngram, head offsets/sizes >= heads",
                }
                .into());
            }
            mult.truncate(ple_ngram);
            offsets.truncate(ple_heads);
            sizes.truncate(ple_heads);
            for h in 0..ple_heads {
                if sizes[h] == 0
                    || offsets[h] > i32::MAX as u64
                    || sizes[h] > i32::MAX as u64
                    || offsets[h] + sizes[h] > i32::MAX as u64
                {
                    return Err(ValidationError::MetadataOutOfRange {
                        key: key("ple.head_offsets"),
                        expected: "head range fitting the int32 row index",
                    }
                    .into());
                }
            }
            (mult, offsets, sizes)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        Ok(Self {
            n_layers,
            n_layer_all,
            n_mtp,
            hidden: u("embedding_length")?,
            vocab,
            context_length: u("context_length")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            n_heads,
            n_heads_kv,
            head_dim_k,
            head_dim_v,
            rope_dim,
            rope_sections,
            rope_theta,
            full_attn_interval,
            recurrent,
            compress_ratios,
            indexer_heads,
            indexer_head_dim,
            indexer_top_k,
            indexer_kpool,
            ssm_conv_kernel,
            ssm_inner,
            ssm_state,
            ssm_time_step_rank,
            ssm_group_count,
            n_experts,
            n_expert_used,
            expert_ff,
            shared_expert_ff,
            hc,
            hc_low_rank,
            ple_layers,
            ple_ngram,
            ple_heads_per_ngram,
            ple_heads,
            ple_conv_kernel,
            ple_eos_token,
            ple_image_token,
            ple_head_dim,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        })
    }

    /// `true` when `layer` is a linear-attention (gated delta net) block.
    pub fn is_recurrent(&self, layer: usize) -> bool {
        self.recurrent[layer]
    }

    /// QSA cell-pooling ratio of `layer` (`0` = dense full attention).
    pub fn compress_ratio(&self, layer: usize) -> usize {
        self.compress_ratios[layer]
    }

    /// `true` when `layer` carries a PLE module.
    pub fn is_ple(&self, layer: usize) -> bool {
        self.ple_layers.contains(&layer)
    }

    /// `true` when `layer` is a trailing MTP (NextN) block.
    pub fn is_mtp(&self, layer: usize) -> bool {
        layer >= self.n_layers
    }

    /// Routed-expert FFN width of `layer`.
    pub fn expert_ff(&self, layer: usize) -> usize {
        self.expert_ff[layer]
    }

    /// Width of the hyper-connected residual: `hc * hidden`.
    pub fn hc_dim(&self) -> usize {
        self.hc * self.hidden
    }

    /// Width of one full-attention query projection (query + gate halves).
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim_k
    }

    /// Width of one full-attention key/value projection.
    pub fn kv_dim(&self) -> usize {
        self.n_heads_kv * self.head_dim_k
    }

    /// Key width of the linear-attention path (`state_size * group_count`).
    pub fn ssm_key_dim(&self) -> usize {
        self.ssm_state * self.ssm_group_count
    }

    /// Value width of the linear-attention path (`state_size * time_step_rank`).
    pub fn ssm_value_dim(&self) -> usize {
        self.ssm_state * self.ssm_time_step_rank
    }

    /// Conv channels of the linear-attention path (`2 * key + value`).
    pub fn ssm_conv_dim(&self) -> usize {
        2 * self.ssm_key_dim() + self.ssm_value_dim()
    }

    /// Minimum row count of the shared PLE hash table: the largest head range.
    pub fn ple_rows_min(&self) -> u64 {
        (0..self.ple_heads)
            .map(|h| self.ple_head_offsets[h] + self.ple_head_vocab_sizes[h])
            .max()
            .unwrap_or(0)
    }
}

fn meta_u64_array(g: &Gguf, key: &str) -> Result<Vec<u64>> {
    let mut out = Vec::new();
    for v in g.meta_array(key)? {
        out.push(
            v.as_u64()
                .ok_or_else(|| ValidationError::MetadataOutOfRange {
                    key: key.to_owned(),
                    expected: "integer array element",
                })?,
        );
    }
    Ok(out)
}

fn meta_bool_array(g: &Gguf, key: &str) -> Result<Vec<bool>> {
    let mut out = Vec::new();
    for v in g.meta_array(key)? {
        out.push(
            v.as_bool()
                .ok_or_else(|| ValidationError::MetadataOutOfRange {
                    key: key.to_owned(),
                    expected: "boolean array element",
                })?,
        );
    }
    Ok(out)
}

/// Take a tensor of any dtype with an exact shape.
fn take_w(s: &mut TensorSession<'_>, name: &str, shape: &[u64]) -> Result<()> {
    s.take_with_shape(name, shape)?;
    Ok(())
}

/// Take an F32 tensor with an exact shape.
fn take_f32(s: &mut TensorSession<'_>, name: &str, shape: &[u64]) -> Result<()> {
    s.take_expect(name, shape, &[GgmlType::F32])?;
    Ok(())
}

/// Take an optional tensor of any dtype, checking its shape when present.
fn take_opt_w(s: &mut TensorSession<'_>, name: &str, shape: &[u64]) -> Result<()> {
    if let Some(t) = s.take_optional(name) {
        t.check_shape(shape)?;
    }
    Ok(())
}

/// Take the fused `[a | b]` projection the converter writes, or `a` and `b`
/// separately when the fused tensor is absent.
fn take_merged(
    s: &mut TensorSession<'_>,
    merged: &str,
    merged_shape: &[u64],
    a: &str,
    a_shape: &[u64],
    b: &str,
    b_shape: &[u64],
) -> Result<()> {
    if let Some(t) = s.take_optional(merged) {
        t.check_shape(merged_shape)?;
    } else {
        s.take_with_shape(a, a_shape)?;
        s.take_with_shape(b, b_shape)?;
    }
    Ok(())
}

/// Validate the global and per-layer tensor inventory of a `qwen4exp` checkpoint.
///
/// Every tensor of the file must be consumed exactly once: missing, unexpected,
/// mis-shaped or mis-typed tensors all fail.
pub fn validate_qwen4(g: &Gguf) -> Result<Qwen4Config> {
    validate_qwen4_with_ple(g, None)
}

/// [`validate_qwen4`] with the PLE n-gram table allowed in its own GGUF: the
/// GSQ-RCO releases ship it as shard 2 of the split (`--ple` in llama.cpp), so
/// the main file does not carry `per_layer_token_embd.weight`.
pub fn validate_qwen4_with_ple(g: &Gguf, ple: Option<&Gguf>) -> Result<Qwen4Config> {
    g.require_model_file()?;
    g.require_architecture(&["qwen4exp"])?;
    let cfg = Qwen4Config::from_gguf(g)?;
    let mut session = g.session();

    let hidden = cfg.hidden as u64;
    let vocab = cfg.vocab as u64;
    let hc = cfg.hc as u64;
    let hc_dim = cfg.hc_dim() as u64;
    let hc_lr = cfg.hc_low_rank as u64;
    let n_experts = cfg.n_experts as u64;
    let q_dim = cfg.q_dim() as u64;
    let kv_dim = cfg.kv_dim() as u64;
    let idx_dim = cfg.indexer_head_dim as u64;
    let idx_q_dim = (cfg.indexer_heads * cfg.indexer_head_dim) as u64;
    let key_dim = cfg.ssm_key_dim() as u64;
    let value_dim = cfg.ssm_value_dim() as u64;
    let conv_dim = cfg.ssm_conv_dim() as u64;
    let n_v_heads = cfg.ssm_time_step_rank as u64;

    // ---- global tensors ----
    take_w(&mut session, "token_embd.weight", &[hidden, vocab])?;
    // the output projection may be tied to the token embedding
    take_opt_w(&mut session, "output.weight", &[hidden, vocab])?;
    // there is no output_norm: the final hyper-connection mixer carries it
    take_f32(&mut session, "output_hc_norm.weight", &[hc_dim])?;
    take_w(&mut session, "output_hc_down.weight", &[hc_dim, hc_lr])?;
    take_w(&mut session, "output_hc_up.weight", &[hc_lr, hc_dim])?;
    if cfg.ple_heads > 0 {
        // flat [ple_head_dim, n_rows] gather target; the converter pads the rows.
        // The table may live in its own shard, so read it from there when the
        // main file does not carry it (the last arm keeps the original error).
        let dims = if g.tensors.contains_key("per_layer_token_embd.weight") {
            session
                .take_with_rank("per_layer_token_embd.weight", 2)?
                .dims
                .clone()
        } else if let Some(pl) = ple {
            pl.tensor("per_layer_token_embd.weight")?.dims.to_vec()
        } else {
            session
                .take_with_rank("per_layer_token_embd.weight", 2)?
                .dims
                .clone()
        };
        if dims[0] != cfg.ple_head_dim as u64 || dims[1] < cfg.ple_rows_min() {
            return Err(ValidationError::ShapeMismatch {
                name: "per_layer_token_embd.weight".into(),
                expected: vec![cfg.ple_head_dim as u64, cfg.ple_rows_min()],
                actual: dims,
            }
            .into());
        }
        // an FP8 table keeps its checkpoint bytes and applies a per-tensor scale
        take_opt_w(&mut session, "per_layer_token_embd.scale", &[1])?;
    }

    for i in 0..cfg.n_layer_all {
        let b = format!("blk.{i}.");

        // ---- hyper-connection mixers (two per block) ----
        take_f32(&mut session, &format!("{b}hc_attn_norm.weight"), &[hc_dim])?;
        take_w(
            &mut session,
            &format!("{b}hc_attn_up.weight"),
            &[hc_lr, hc_dim],
        )?;
        take_merged(
            &mut session,
            &format!("{b}hc_attn_down_inject.weight"),
            &[hc_dim, hc_lr + hc],
            &format!("{b}hc_attn_down.weight"),
            &[hc_dim, hc_lr],
            &format!("{b}hc_attn_inject.weight"),
            &[hc_dim, hc],
        )?;
        take_f32(&mut session, &format!("{b}hc_ffn_norm.weight"), &[hc_dim])?;
        take_w(
            &mut session,
            &format!("{b}hc_ffn_up.weight"),
            &[hc_lr, hc_dim],
        )?;
        take_merged(
            &mut session,
            &format!("{b}hc_ffn_down_inject.weight"),
            &[hc_dim, hc_lr + hc],
            &format!("{b}hc_ffn_down.weight"),
            &[hc_dim, hc_lr],
            &format!("{b}hc_ffn_inject.weight"),
            &[hc_dim, hc],
        )?;

        // ---- token mixer ----
        if cfg.is_recurrent(i) {
            // fused [qkv | z] and [beta | alpha] weights, row-split later
            take_merged(
                &mut session,
                &format!("{b}attn_qkv_gate.weight"),
                &[hidden, 2 * key_dim + 2 * value_dim],
                &format!("{b}attn_qkv.weight"),
                &[hidden, 2 * key_dim + value_dim],
                &format!("{b}attn_gate.weight"),
                &[hidden, value_dim],
            )?;
            take_w(
                &mut session,
                &format!("{b}ssm_conv1d.weight"),
                &[cfg.ssm_conv_kernel as u64, conv_dim],
            )?;
            take_w(&mut session, &format!("{b}ssm_dt.bias"), &[n_v_heads])?;
            take_w(&mut session, &format!("{b}ssm_a"), &[n_v_heads])?;
            take_merged(
                &mut session,
                &format!("{b}ssm_beta_alpha.weight"),
                &[hidden, 2 * n_v_heads],
                &format!("{b}ssm_beta.weight"),
                &[hidden, n_v_heads],
                &format!("{b}ssm_alpha.weight"),
                &[hidden, n_v_heads],
            )?;
            take_w(
                &mut session,
                &format!("{b}ssm_norm.weight"),
                &[cfg.ssm_state as u64],
            )?;
            take_w(
                &mut session,
                &format!("{b}ssm_out.weight"),
                &[value_dim, hidden],
            )?;
        } else {
            // fused qkv (query holds [q | gate] interleaved per head) or separate q/k/v
            let fused = g.contains_tensor(&format!("{b}attn_qkv.weight"));
            if fused {
                let t = session.take(&format!("{b}attn_qkv.weight"))?;
                t.check_shape(&[hidden, 2 * q_dim + 2 * kv_dim])?;
            } else {
                take_w(
                    &mut session,
                    &format!("{b}attn_q.weight"),
                    &[hidden, 2 * q_dim],
                )?;
                take_w(
                    &mut session,
                    &format!("{b}attn_k.weight"),
                    &[hidden, kv_dim],
                )?;
                take_w(
                    &mut session,
                    &format!("{b}attn_v.weight"),
                    &[hidden, kv_dim],
                )?;
            }
            // a fused bias replaces the per-stream ones; either may be absent
            take_opt_w(
                &mut session,
                &format!("{b}attn_qkv.bias"),
                &[2 * q_dim + 2 * kv_dim],
            )?;
            if !fused || !g.contains_tensor(&format!("{b}attn_qkv.bias")) {
                take_opt_w(&mut session, &format!("{b}attn_q.bias"), &[2 * q_dim])?;
                take_opt_w(&mut session, &format!("{b}attn_k.bias"), &[kv_dim])?;
                take_opt_w(&mut session, &format!("{b}attn_v.bias"), &[kv_dim])?;
            }
            take_w(
                &mut session,
                &format!("{b}attn_output.weight"),
                &[q_dim, hidden],
            )?;
            take_f32(
                &mut session,
                &format!("{b}attn_q_norm.weight"),
                &[cfg.head_dim_k as u64],
            )?;
            take_f32(
                &mut session,
                &format!("{b}attn_k_norm.weight"),
                &[cfg.head_dim_k as u64],
            )?;
            // QSA lightning indexer
            take_w(
                &mut session,
                &format!("{b}indexer.q_proj.weight"),
                &[hidden, idx_q_dim],
            )?;
            take_w(
                &mut session,
                &format!("{b}indexer.k_proj.weight"),
                &[hidden, idx_dim],
            )?;
            take_f32(
                &mut session,
                &format!("{b}indexer.q_norm.weight"),
                &[idx_dim],
            )?;
            take_f32(
                &mut session,
                &format!("{b}indexer.k_norm.weight"),
                &[idx_dim],
            )?;
        }

        // ---- PLE ----
        if cfg.is_ple(i) {
            take_w(
                &mut session,
                &format!("{b}ple_key.weight"),
                &[hidden, hc_dim],
            )?;
            take_w(
                &mut session,
                &format!("{b}ple_value.weight"),
                &[hidden, hidden],
            )?;
            take_f32(&mut session, &format!("{b}ple_norm_key.weight"), &[hc_dim])?;
            take_f32(
                &mut session,
                &format!("{b}ple_norm_query.weight"),
                &[hc_dim],
            )?;
            take_f32(&mut session, &format!("{b}ple_norm_conv.weight"), &[hc_dim])?;
            take_w(
                &mut session,
                &format!("{b}ple_conv1d.weight"),
                &[cfg.ple_conv_kernel as u64, hc_dim],
            )?;
        }

        // ---- MoE / shared expert ----
        let ff_exp = cfg.expert_ff(i) as u64;
        let shexp = cfg.shared_expert_ff as u64;
        take_w(
            &mut session,
            &format!("{b}ffn_gate_inp.weight"),
            &[hidden, n_experts],
        )?;
        take_w(
            &mut session,
            &format!("{b}ffn_gate_inp_shexp.weight"),
            &[hidden],
        )?;
        if let Some(t) = session.take_optional(&format!("{b}ffn_gate_up_exps.weight")) {
            t.check_shape(&[hidden, 2 * ff_exp, n_experts])?;
        } else {
            let gate = session.take_with_shape(
                &format!("{b}ffn_gate_exps.weight"),
                &[hidden, ff_exp, n_experts],
            )?;
            let up_name = format!("{b}ffn_up_exps.weight");
            let up = session.take_with_shape(&up_name, &[hidden, ff_exp, n_experts])?;
            if gate.ty != up.ty {
                return Err(ValidationError::DtypeMismatch {
                    name: up_name,
                    expected: vec![gate.ty],
                    actual: up.ty,
                }
                .into());
            }
        }
        take_w(
            &mut session,
            &format!("{b}ffn_down_exps.weight"),
            &[ff_exp, hidden, n_experts],
        )?;
        take_w(
            &mut session,
            &format!("{b}ffn_gate_shexp.weight"),
            &[hidden, shexp],
        )?;
        take_w(
            &mut session,
            &format!("{b}ffn_up_shexp.weight"),
            &[hidden, shexp],
        )?;
        take_w(
            &mut session,
            &format!("{b}ffn_down_shexp.weight"),
            &[shexp, hidden],
        )?;

        // ---- MTP (NextN) block extras ----
        if cfg.is_mtp(i) {
            take_w(
                &mut session,
                &format!("{b}nextn.eh_proj.weight"),
                &[2 * hidden, hidden],
            )?;
            take_f32(&mut session, &format!("{b}nextn.enorm.weight"), &[hidden])?;
            take_f32(&mut session, &format!("{b}nextn.hnorm.weight"), &[hc_dim])?;
            take_f32(
                &mut session,
                &format!("{b}nextn.hc_head_norm.weight"),
                &[hc_dim],
            )?;
            take_w(
                &mut session,
                &format!("{b}nextn.hc_head_down.weight"),
                &[hc_dim, hc_lr],
            )?;
            take_w(
                &mut session,
                &format!("{b}nextn.hc_head_up.weight"),
                &[hc_lr, hc_dim],
            )?;
        }
    }

    session.finish()?;
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use std::path::Path;

    /// Minimal GGUF v3 writer for synthetic `qwen4exp` inventories: every
    /// metadata value and tensor is explicit, and all tensors are F32.
    struct Builder {
        meta: Vec<(String, u32, Vec<u8>)>,
        tensors: Vec<(String, Vec<u64>, Vec<u8>)>,
    }

    impl Builder {
        fn new() -> Self {
            Self {
                meta: Vec::new(),
                tensors: Vec::new(),
            }
        }

        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }

        fn meta_raw(&mut self, key: &str, tag: u32, payload: Vec<u8>) {
            self.meta.push((key.to_owned(), tag, payload));
        }

        fn meta_u32(&mut self, key: &str, v: u32) {
            self.meta_raw(key, 4, v.to_le_bytes().to_vec());
        }

        fn meta_f32(&mut self, key: &str, v: f32) {
            self.meta_raw(key, 6, v.to_le_bytes().to_vec());
        }

        fn meta_str(&mut self, key: &str, v: &str) {
            let mut b = Vec::new();
            Self::push_str(&mut b, v);
            self.meta_raw(key, 8, b);
        }

        fn meta_u32_array(&mut self, key: &str, vs: &[u32]) {
            let mut b = Vec::new();
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&(vs.len() as u64).to_le_bytes());
            for v in vs {
                b.extend_from_slice(&v.to_le_bytes());
            }
            self.meta_raw(key, 9, b);
        }

        fn meta_u64_array(&mut self, key: &str, vs: &[u64]) {
            let mut b = Vec::new();
            b.extend_from_slice(&10u32.to_le_bytes());
            b.extend_from_slice(&(vs.len() as u64).to_le_bytes());
            for v in vs {
                b.extend_from_slice(&v.to_le_bytes());
            }
            self.meta_raw(key, 9, b);
        }

        fn meta_bool_array(&mut self, key: &str, vs: &[bool]) {
            let mut b = Vec::new();
            b.extend_from_slice(&7u32.to_le_bytes());
            b.extend_from_slice(&(vs.len() as u64).to_le_bytes());
            for v in vs {
                b.push(*v as u8);
            }
            self.meta_raw(key, 9, b);
        }

        fn tensor_f32(&mut self, name: &str, dims: &[u64]) {
            let numel: u64 = dims.iter().product();
            self.tensors.push((
                name.to_owned(),
                dims.to_vec(),
                vec![0u8; numel as usize * 4],
            ));
        }

        fn build(&self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&(self.meta.len() as u64).to_le_bytes());
            for (k, tag, payload) in &self.meta {
                Self::push_str(&mut out, k);
                out.extend_from_slice(&tag.to_le_bytes());
                out.extend_from_slice(payload);
            }
            let mut off = 0u64;
            for (name, dims, data) in &self.tensors {
                Self::push_str(&mut out, name);
                out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for d in dims {
                    out.extend_from_slice(&d.to_le_bytes());
                }
                out.extend_from_slice(&0u32.to_le_bytes()); // F32
                out.extend_from_slice(&off.to_le_bytes());
                off += (data.len() as u64).div_ceil(32) * 32;
            }
            while out.len() % 32 != 0 {
                out.push(0);
            }
            let mut data = vec![0u8; off as usize];
            let mut pos = 0usize;
            for (_, _, d) in &self.tensors {
                data[pos..pos + d.len()].copy_from_slice(d);
                pos += d.len().div_ceil(32) * 32;
            }
            out.extend_from_slice(&data);
            out
        }
    }

    /// One recurrent PLE block plus one dense MTP block, sized to exercise every
    /// shape formula of the inventory.
    fn synthetic_qwen4(b: &mut Builder) {
        b.meta_str("general.architecture", "qwen4exp");
        b.meta_str("general.type", "model");
        b.meta_u32("qwen4exp.block_count", 2);
        b.meta_u32("qwen4exp.nextn_predict_layers", 1);
        b.meta_u32("qwen4exp.embedding_length", 8);
        b.meta_u32("qwen4exp.context_length", 128);
        b.meta_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
        b.meta_u32("qwen4exp.attention.head_count", 2);
        b.meta_u32("qwen4exp.attention.head_count_kv", 1);
        b.meta_u32("qwen4exp.attention.key_length", 4);
        b.meta_u32("qwen4exp.attention.value_length", 4);
        b.meta_u32("qwen4exp.rope.dimension_count", 8);
        b.meta_u32_array("qwen4exp.rope.dimension_sections", &[2, 2, 0, 0]);
        b.meta_f32("qwen4exp.rope.freq_base", 10000.0);
        b.meta_u32("qwen4exp.full_attention_interval", 4);
        b.meta_u32("qwen4exp.ssm.conv_kernel", 4);
        b.meta_u32("qwen4exp.ssm.inner_size", 8);
        b.meta_u32("qwen4exp.ssm.state_size", 2);
        b.meta_u32("qwen4exp.ssm.time_step_rank", 4);
        b.meta_u32("qwen4exp.ssm.group_count", 2);
        b.meta_u32("qwen4exp.expert_count", 2);
        b.meta_u32("qwen4exp.expert_used_count", 1);
        b.meta_u32("qwen4exp.expert_feed_forward_length", 4);
        b.meta_u32("qwen4exp.expert_shared_feed_forward_length", 4);
        b.meta_u32("qwen4exp.hyper_connection.count", 2);
        b.meta_u32("qwen4exp.hyper_connection.low_rank", 2);
        b.meta_u32("qwen4exp.attention.indexer.head_count", 1);
        b.meta_u32("qwen4exp.attention.indexer.key_length", 4);
        b.meta_u32("qwen4exp.attention.indexer.top_k", 8);
        b.meta_u32_array("qwen4exp.attention.compress_ratios", &[0, 4]);
        b.meta_bool_array("qwen4exp.attention.recurrent_layers", &[true, false]);
        b.meta_u32_array("qwen4exp.ple.layers", &[0]);
        b.meta_u32("qwen4exp.ple.ngram_size", 2);
        b.meta_u32("qwen4exp.ple.heads_per_ngram", 2);
        b.meta_u32("qwen4exp.ple.conv_kernel", 2);
        b.meta_u32("qwen4exp.ple.eos_token_id", 99);
        b.meta_u32("qwen4exp.ple.image_token_id", 98);
        b.meta_u32("qwen4exp.embedding_length_per_layer_input", 4);
        b.meta_u64_array("qwen4exp.ple.layer_multipliers", &[3, 5]);
        b.meta_u64_array("qwen4exp.ple.head_offsets", &[0, 16]);
        b.meta_u64_array("qwen4exp.ple.head_vocab_sizes", &[8, 12]);

        // globals
        b.tensor_f32("token_embd.weight", &[8, 32]);
        b.tensor_f32("output.weight", &[8, 32]);
        b.tensor_f32("output_hc_norm.weight", &[16]);
        b.tensor_f32("output_hc_down.weight", &[16, 2]);
        b.tensor_f32("output_hc_up.weight", &[2, 16]);
        b.tensor_f32("per_layer_token_embd.weight", &[4, 32]);

        for i in 0..2u64 {
            let n = |s: &str| format!("blk.{i}.{s}");
            for s in ["hc_attn_norm.weight", "hc_ffn_norm.weight"] {
                b.tensor_f32(&n(s), &[16]);
            }
            for s in ["hc_attn_up.weight", "hc_ffn_up.weight"] {
                b.tensor_f32(&n(s), &[2, 16]);
            }
            for s in ["hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"] {
                b.tensor_f32(&n(s), &[16, 4]);
            }
            b.tensor_f32(&n("ffn_gate_inp.weight"), &[8, 2]);
            b.tensor_f32(&n("ffn_gate_inp_shexp.weight"), &[8]);
            b.tensor_f32(&n("ffn_gate_exps.weight"), &[8, 4, 2]);
            b.tensor_f32(&n("ffn_up_exps.weight"), &[8, 4, 2]);
            b.tensor_f32(&n("ffn_down_exps.weight"), &[4, 8, 2]);
            b.tensor_f32(&n("ffn_gate_shexp.weight"), &[8, 4]);
            b.tensor_f32(&n("ffn_up_shexp.weight"), &[8, 4]);
            b.tensor_f32(&n("ffn_down_shexp.weight"), &[4, 8]);
        }

        // block 0: recurrent linear attention + PLE
        b.tensor_f32("blk.0.attn_qkv_gate.weight", &[8, 24]);
        b.tensor_f32("blk.0.ssm_conv1d.weight", &[4, 16]);
        b.tensor_f32("blk.0.ssm_dt.bias", &[4]);
        b.tensor_f32("blk.0.ssm_a", &[4]);
        b.tensor_f32("blk.0.ssm_beta_alpha.weight", &[8, 8]);
        b.tensor_f32("blk.0.ssm_norm.weight", &[2]);
        b.tensor_f32("blk.0.ssm_out.weight", &[8, 8]);
        b.tensor_f32("blk.0.ple_key.weight", &[8, 16]);
        b.tensor_f32("blk.0.ple_value.weight", &[8, 8]);
        for s in [
            "ple_norm_key.weight",
            "ple_norm_query.weight",
            "ple_norm_conv.weight",
        ] {
            b.tensor_f32(&format!("blk.0.{s}"), &[16]);
        }
        b.tensor_f32("blk.0.ple_conv1d.weight", &[2, 16]);

        // block 1: full attention (QSA) + MTP head
        b.tensor_f32("blk.1.attn_q.weight", &[8, 16]);
        b.tensor_f32("blk.1.attn_k.weight", &[8, 4]);
        b.tensor_f32("blk.1.attn_v.weight", &[8, 4]);
        b.tensor_f32("blk.1.attn_output.weight", &[8, 8]);
        b.tensor_f32("blk.1.attn_q_norm.weight", &[4]);
        b.tensor_f32("blk.1.attn_k_norm.weight", &[4]);
        b.tensor_f32("blk.1.indexer.q_proj.weight", &[8, 4]);
        b.tensor_f32("blk.1.indexer.k_proj.weight", &[8, 4]);
        b.tensor_f32("blk.1.indexer.q_norm.weight", &[4]);
        b.tensor_f32("blk.1.indexer.k_norm.weight", &[4]);
        b.tensor_f32("blk.1.nextn.eh_proj.weight", &[16, 8]);
        b.tensor_f32("blk.1.nextn.enorm.weight", &[8]);
        b.tensor_f32("blk.1.nextn.hnorm.weight", &[16]);
        b.tensor_f32("blk.1.nextn.hc_head_norm.weight", &[16]);
        b.tensor_f32("blk.1.nextn.hc_head_down.weight", &[16, 2]);
        b.tensor_f32("blk.1.nextn.hc_head_up.weight", &[2, 16]);
    }

    #[test]
    fn synthetic_inventory_parses_and_validates() {
        let mut b = Builder::new();
        synthetic_qwen4(&mut b);
        let g = Gguf::from_bytes(b.build()).unwrap();
        let cfg = validate_qwen4(&g).unwrap();

        assert_eq!(cfg.n_layers, 1);
        assert_eq!(cfg.n_layer_all, 2);
        assert_eq!(cfg.n_mtp, 1);
        assert_eq!(cfg.vocab, 32);
        assert!(cfg.is_recurrent(0));
        assert!(!cfg.is_recurrent(1));
        assert!(cfg.is_mtp(1));
        assert!(cfg.is_ple(0) && !cfg.is_ple(1));
        assert_eq!(cfg.compress_ratio(0), 0);
        assert_eq!(cfg.compress_ratio(1), 4);
        assert_eq!(cfg.indexer_kpool, 4);
        assert_eq!(cfg.expert_ff(0), 4);
        assert_eq!(cfg.hc_dim(), 16);
        assert_eq!(cfg.q_dim(), 8);
        assert_eq!(cfg.kv_dim(), 4);
        assert_eq!(cfg.ssm_key_dim(), 4);
        assert_eq!(cfg.ssm_value_dim(), 8);
        assert_eq!(cfg.ssm_conv_dim(), 16);
        assert_eq!(cfg.ple_heads, 2);
        assert_eq!(cfg.ple_rows_min(), 28);
    }

    #[test]
    fn missing_tensor_is_rejected() {
        let mut b = Builder::new();
        synthetic_qwen4(&mut b);
        b.tensors
            .retain(|(n, _, _)| n != "blk.1.nextn.hnorm.weight");
        let g = Gguf::from_bytes(b.build()).unwrap();
        let err = validate_qwen4(&g).unwrap_err();
        assert!(
            matches!(
                err,
                Error::Validation(ValidationError::MissingTensor { ref name })
                    if name == "blk.1.nextn.hnorm.weight"
            ),
            "{err}"
        );
    }

    #[test]
    fn unexpected_tensor_is_rejected() {
        let mut b = Builder::new();
        synthetic_qwen4(&mut b);
        b.tensor_f32("blk.0.bogus.weight", &[8]);
        let g = Gguf::from_bytes(b.build()).unwrap();
        let err = validate_qwen4(&g).unwrap_err();
        assert!(
            matches!(
                err,
                Error::Validation(ValidationError::UnconsumedTensors { ref tensors })
                    if tensors == &["blk.0.bogus.weight".to_owned()]
            ),
            "{err}"
        );
    }

    #[test]
    fn wrong_shape_is_rejected() {
        let mut b = Builder::new();
        synthetic_qwen4(&mut b);
        b.tensors.retain(|(n, _, _)| n != "blk.0.ssm_conv1d.weight");
        b.tensor_f32("blk.0.ssm_conv1d.weight", &[4, 8]);
        let g = Gguf::from_bytes(b.build()).unwrap();
        let err = validate_qwen4(&g).unwrap_err();
        assert!(
            matches!(
                err,
                Error::Validation(ValidationError::ShapeMismatch { ref name, .. })
                    if name == "blk.0.ssm_conv1d.weight"
            ),
            "{err}"
        );
    }

    /// The staged APEX artifact: all 912 tensors must be consumed by the inventory.
    #[test]
    fn apex_inventory_validates() {
        let path = Path::new(
            "/mnt/models/mudler-Qwen4-35B-A3B-APEX-GGUF/Qwen4-35B-A3B-APEX-I-Quality.gguf",
        );
        if !path.exists() {
            eprintln!(
                "skipping: Qwen4 APEX GGUF not present at {}",
                path.display()
            );
            return;
        }
        let g = Gguf::open(path).unwrap();
        assert_eq!(g.tensors.len(), 912);
        let cfg = validate_qwen4(&g).unwrap();
        println!("Qwen4 APEX config: {cfg:#?}");
        assert_eq!(cfg.n_layers, 40);
        assert_eq!(cfg.n_layer_all, 41);
        assert_eq!(cfg.n_mtp, 1);
        assert_eq!(cfg.hidden, 2048);
        assert_eq!(cfg.vocab, 248320);
        assert_eq!(cfg.n_experts, 256);
        assert_eq!(cfg.n_expert_used, 8);
        assert_eq!(cfg.hc, 4);
        assert_eq!(cfg.hc_low_rank, 256);
        assert_eq!(cfg.indexer_kpool, 4);
        assert!(cfg.is_recurrent(0));
        assert!(!cfg.is_recurrent(3));
        assert!(!cfg.is_recurrent(40));
        assert_eq!(cfg.compress_ratio(40), 4);
        assert!(cfg.is_ple(1));
        assert_eq!(cfg.ple_heads, 16);
    }
}

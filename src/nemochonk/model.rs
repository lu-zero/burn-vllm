//! Decoder assembly (C8 owner): checkpoint loading, the 72-slot walk, the
//! final norm and the untied head.
//!
//! The public surface (`NemoModel`, `forward`, `forward_hidden`) is frozen and
//! re-exported by `super`; this file owns the implementation.
//!
//! Assembly readings (`docs/kernel-specs.md` §7.9, `docs/nemochonk-oracle.md`
//! Q9/Q10/Q12/Q14; no NemoChonk oracle exists, so these are readings):
//!
//! - tokens run one at a time, so a prefill is bit-identical to the same
//!   tokens fed one by one;
//! - the wide-residual streams restart from the token embedding each token:
//!   every stream is the embedding (Q10), with no `sqrt(dim)` scale (Q14);
//! - every Megatron slot runs its mixer then its FFN, each sublayer as
//!   `h = connect.read(); y = op(norm(h)); connect.write(y)` with its own
//!   connection logits (Q12);
//! - DSA slots append the indexer key and restrict the attention softmax to the
//!   selected keys; GDP slots advance the delta-product recurrence;
//! - MoE slots read the routed path through the shortcut reader and its
//!   pre-norm (Q9) and the shared expert through `ffn_norm` on the FFN stream,
//!   like the reference's `shared_experts(ffn_input)`; dense slots read
//!   `ffn_norm` and run the squared-ReLU FFN;
//! - the head is untied and the final `norm` applies before it (§7.9).
//!
//! Dumps (`NEMO_DUMP`): each token writes `embed`, then `l<slot>_mixer` /
//! `l<slot>_ffn` for every executed sublayer and `hidden`, and advances the
//! step; a prefill dump therefore equals the same tokens run one by one.
//!
//! The loader keeps the checkpoint's encodings: MXFP4 experts stay packed U8
//! (never dequantized to f32), FP8 projections keep their BF16 bits until the
//! block scale is applied into the effective f32 matrix a component consumes.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use lm_loader::models::nemochonk::INDEX_FILE;
use lm_loader::safetensors::{Dtype, ShardedSafeTensors, TensorView};
use lm_loader::{
    LayerSlot, NemoChonkConfig, SlotKind, TensorIndex, ValidationMode, validate_nemochonk,
};
use rayon::prelude::*;

use super::moe::ExpertW;
use super::{
    AttnW, FfnW, GdpW, IndexerW, MoeW, MtpW, NemoConfig, NemoState, WideResidual, attention, dump,
    dump_end_step, ffn, fp8, gdp, indexer, moe, mxfp4,
};

/// The assembled NemoChonk decoder.
#[derive(Debug, Default)]
pub struct NemoModel {
    /// Runtime hyperparameters shared with every component.
    pub cfg: NemoConfig,
    /// Token embedding `[vocab, dim]`.
    embed: Vec<f32>,
    /// Final RMSNorm before the head `[dim]`.
    final_norm: Vec<f32>,
    /// Untied output head `[vocab, dim]`.
    head: Vec<f32>,
    /// Model-level wide-residual readout logits `[streams]`.
    wide_readout: Vec<f32>,
    /// One entry per Megatron slot, in plan order.
    blocks: Vec<Block>,
    /// MTP head hook; C7 fills it (`super::mtp` owns the tensors and the draft).
    pub mtp: MtpW,
}

/// Wide-residual connection logits of one sublayer.
#[derive(Debug, Default)]
struct Connection {
    read: Vec<f32>,
    write: Vec<f32>,
    retention: Vec<f32>,
}

/// One Megatron slot: an optional mixer and an optional FFN, each with its own
/// pre-norm and wide-residual connection group (§7.9, Q12).
#[derive(Debug, Default)]
struct Block {
    mixer: Option<Mixer>,
    mixer_norm: Vec<f32>,
    mixer_conn: Connection,
    ffn: Option<Ffn>,
    ffn_norm: Vec<f32>,
    ffn_conn: Connection,
}

/// The attention-family mixer of a slot.
#[derive(Debug)]
enum Mixer {
    /// Multi-head attention; `indexer` is the DSA selector on sparse slots.
    Attn { w: AttnW, indexer: Option<IndexerW> },
    /// Gated delta-product mixer.
    Gdp(GdpW),
}

/// The feed-forward sub-block of a slot.
#[derive(Debug)]
enum Ffn {
    /// Shortcut/latent mixture of experts.
    Moe(MoeW),
    /// Dense squared-ReLU FFN.
    Dense(FfnW),
}

impl NemoModel {
    pub fn new(cfg: NemoConfig) -> Self {
        Self {
            blocks: (0..cfg.n_layers).map(|_| Block::default()).collect(),
            cfg,
            ..Self::default()
        }
    }

    /// Opens a checkpoint directory: `params.json`, the consolidated index and
    /// its shards.
    ///
    /// The index is validated against `params.json` first (`validate_nemochonk`,
    /// text-only mode: vision tensors are a deferred group), then the shards are
    /// mapped and every decoder tensor is loaded into its component.
    pub fn load(dir: &Path) -> Result<Self> {
        let params_path = dir.join("params.json");
        let params = NemoChonkConfig::from_path(&params_path)
            .with_context(|| format!("nemochonk: reading {}", params_path.display()))?;
        let index = TensorIndex::open(dir)?;
        let plan = validate_nemochonk(&index, &params, ValidationMode::TextOnly)?;
        let reader = ShardedSafeTensors::open_with_index(dir, INDEX_FILE)?;
        let cfg = runtime_config(&params);

        let embed = f32_tensor(&reader, "tok_embeddings.weight", cfg.vocab * cfg.dim)?;
        let final_norm = f32_tensor(&reader, "norm.weight", cfg.dim)?;
        let wide_readout = f32_tensor(
            &reader,
            "wide_residual_readout.read_logit",
            cfg.wide_streams,
        )?;
        let head = if params.tied_embeddings {
            embed.clone()
        } else {
            f32_tensor(&reader, "output.weight", cfg.vocab * cfg.dim)?
        };

        let mut blocks = Vec::with_capacity(plan.len());
        for (slot_index, slot) in plan.slots().iter().enumerate() {
            blocks.push(load_block(&reader, &cfg, slot, slot_index)?);
        }

        Ok(Self {
            cfg,
            embed,
            final_norm,
            head,
            wide_readout,
            blocks,
            mtp: MtpW::default(),
        })
    }

    /// Runs `tokens` and returns the logits of the last position, `[vocab]`.
    pub fn forward(&mut self, st: &mut NemoState, tokens: &[u32]) -> Result<Vec<f32>> {
        let hidden = self.forward_hidden(st, tokens)?;
        let cfg = &self.cfg;
        let h = rms_norm(&hidden, &self.final_norm, cfg.norm_eps)?;
        let mut logits = vec![0.0f32; cfg.vocab];
        logits.par_iter_mut().enumerate().for_each(|(row, out)| {
            *out = dot(&self.head[row * cfg.dim..(row + 1) * cfg.dim], &h);
        });
        Ok(logits)
    }

    /// Runs `tokens` and returns the last hidden state, `[dim]`, before the
    /// final norm and the head (the state the MTP head consumes).
    pub fn forward_hidden(&mut self, st: &mut NemoState, tokens: &[u32]) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        ensure!(
            !tokens.is_empty(),
            "nemochonk: forward needs at least one token"
        );
        ensure!(
            cfg.dim > 0 && cfg.vocab > 0,
            "nemochonk: the model has no embedding (dim {}, vocab {})",
            cfg.dim,
            cfg.vocab
        );
        ensure!(
            self.embed.len() == cfg.vocab * cfg.dim,
            "nemochonk: embedding has {} values, expected {}x{}",
            self.embed.len(),
            cfg.vocab,
            cfg.dim
        );
        ensure!(
            self.final_norm.len() == cfg.dim,
            "nemochonk: final norm has {} weights, expected {}",
            self.final_norm.len(),
            cfg.dim
        );
        ensure!(
            self.head.len() == cfg.vocab * cfg.dim,
            "nemochonk: output head has {} values, expected {}x{}",
            self.head.len(),
            cfg.vocab,
            cfg.dim
        );
        ensure!(
            self.blocks.len() == cfg.n_layers,
            "nemochonk: model has {} slots, config says {}",
            self.blocks.len(),
            cfg.n_layers
        );
        ensure!(
            st.blocks.len() == cfg.n_layers,
            "nemochonk: state has {} slots, model has {}",
            st.blocks.len(),
            cfg.n_layers
        );
        ensure!(
            st.wide.streams.len() == cfg.wide_streams,
            "nemochonk: state has {} wide streams, model has {}",
            st.wide.streams.len(),
            cfg.wide_streams
        );
        ensure!(
            self.wide_readout.len() == cfg.wide_streams,
            "nemochonk: readout has {} logits, expected {}",
            self.wide_readout.len(),
            cfg.wide_streams
        );

        let mut last = vec![0.0f32; cfg.dim];
        for &tok in tokens {
            let pos = st.pos;
            ensure!(
                (tok as usize) < cfg.vocab,
                "nemochonk: token {tok} is outside the vocabulary of {}",
                cfg.vocab
            );
            ensure!(
                pos < cfg.max_pos,
                "nemochonk: position {pos} is beyond max_position_embeddings {}",
                cfg.max_pos
            );
            let emb = &self.embed[tok as usize * cfg.dim..(tok as usize + 1) * cfg.dim];
            init_streams(&mut st.wide, emb)?;
            st.wide.readout_logit.clone_from(&self.wide_readout);
            dump("embed", emb);

            {
                let NemoState { blocks, wide, .. } = st;
                for (slot, block) in self.blocks.iter().enumerate() {
                    run_block(cfg, block, &mut blocks[slot], wide, pos, slot)?;
                }
            }

            st.pos = pos + 1;
            last = st.wide.readout()?;
            dump("hidden", &last);
            dump_end_step();
        }
        Ok(last)
    }
}

/// Runs one Megatron slot: mixer then FFN, each as read / op(norm) / write.
fn run_block(
    cfg: &NemoConfig,
    block: &Block,
    bs: &mut super::state::BlockState,
    wide: &mut WideResidual,
    pos: usize,
    slot: usize,
) -> Result<()> {
    if let Some(mixer) = &block.mixer {
        wide.read_logit.clone_from(&block.mixer_conn.read);
        let h = wide.read()?;
        let xn = rms_norm(&h, &block.mixer_norm, cfg.norm_eps)?;
        let y = match mixer {
            Mixer::Attn { w, indexer } => {
                let sel = match indexer {
                    Some(iw) => {
                        let n = cfg.dsa_head_dim;
                        let key = iw.key(cfg, &xn)?;
                        bs.indexer_keys.truncate(pos * n);
                        bs.indexer_keys.extend_from_slice(&key);
                        let mut sel = vec![0u32; cfg.dsa_topk];
                        let count = indexer::select(cfg, iw, &xn, &bs.indexer_keys, pos, &mut sel)?;
                        sel.truncate(count);
                        Some(sel)
                    }
                    None => None,
                };
                attention::forward(cfg, w, &xn, &mut bs.attn, pos, sel.as_deref())?
            }
            Mixer::Gdp(w) => gdp::forward(cfg, w, &xn, &mut bs.gdp)?,
        };
        wide.write_logit.clone_from(&block.mixer_conn.write);
        wide.retention_logit.clone_from(&block.mixer_conn.retention);
        wide.write(&y)?;
        dump(&format!("l{slot}_mixer"), &y);
    }

    if let Some(kind) = &block.ffn {
        wide.read_logit.clone_from(&block.ffn_conn.read);
        let h = wide.read()?;
        let y = match kind {
            Ffn::Moe(w) => {
                let streams: Vec<f32> = wide.streams.concat();
                let routed = w.shortcut_input(cfg, &streams)?;
                let shared = rms_norm(&h, &block.ffn_norm, cfg.norm_eps)?;
                moe::forward_split(cfg, w, &routed, &shared)?
            }
            Ffn::Dense(w) => {
                let xn = rms_norm(&h, &block.ffn_norm, cfg.norm_eps)?;
                ffn::forward(cfg, w, &xn)?
            }
        };
        wide.write_logit.clone_from(&block.ffn_conn.write);
        wide.retention_logit.clone_from(&block.ffn_conn.retention);
        wide.write(&y)?;
        dump(&format!("l{slot}_ffn"), &y);
    }
    Ok(())
}

/// Restarts the wide-residual streams from one token embedding (Q10): every
/// stream starts as the embedding (`hidden_states.repeat(1, num_streams)`).
fn init_streams(wide: &mut WideResidual, emb: &[f32]) -> Result<()> {
    ensure!(
        !wide.streams.is_empty(),
        "nemochonk: wide residual has no streams"
    );
    for (stream, values) in wide.streams.iter_mut().enumerate() {
        ensure!(
            values.len() == emb.len(),
            "nemochonk: wide stream {stream} has {} values, embedding has {}",
            values.len(),
            emb.len()
        );
        values.copy_from_slice(emb);
    }
    Ok(())
}

/// RMSNorm `x * rsqrt(mean(x^2) + eps) * w`.
fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>> {
    ensure!(!x.is_empty(), "nemochonk: RMSNorm of an empty vector");
    ensure!(
        x.len() == w.len(),
        "nemochonk: RMSNorm has {} weights for {} values",
        w.len(),
        x.len()
    );
    let sum: f32 = x.iter().map(|v| v * v).sum();
    let scale = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    Ok(x.iter().zip(w).map(|(&v, &w)| v * scale * w).collect())
}

/// Ascending-order f32 dot product.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        sum += x * y;
    }
    sum
}

/// The runtime hyperparameters of a checkpoint.
fn runtime_config(c: &NemoChonkConfig) -> NemoConfig {
    NemoConfig {
        dim: c.dim,
        n_layers: c.n_layers,
        vocab: c.vocab_size,
        max_pos: c.max_position_embeddings,
        n_heads: c.n_heads,
        n_kv_heads: c.n_kv_heads,
        head_dim: c.head_dim,
        rope_theta: c.rope_theta,
        norm_eps: c.norm_eps,
        ffn_hidden: c.hidden_dim,
        n_experts: c.moe.num_experts,
        experts_per_tok: c.moe.num_experts_per_tok,
        expert_hidden: c.moe.expert_hidden_dim,
        expert_latent: c.moe.expert_latent_dim,
        n_shared_experts: c.moe.num_shared_experts,
        routed_scale: c.moe.routed_scale,
        dsa_topk: c.dsa.topk,
        dsa_heads: c.dsa.n_heads,
        dsa_head_dim: c.dsa.head_dim,
        gdp_qk_heads: c.gdp.n_qk_heads,
        gdp_v_heads: c.gdp.n_v_heads,
        gdp_qk_dim: c.gdp.qk_head_dim,
        gdp_v_dim: c.gdp.v_head_dim,
        gdp_conv_kernel: c.gdp.conv_kernel_size,
        gdp_householder: c.gdp.num_householder,
        gdp_decay_lower_bound: c.gdp.decay.lower_bound,
        wide_streams: c.residual.wide_residual.num_residuals,
        wide_retention: c.residual.wide_residual.retention.init,
        wide_max_forget: c.residual.wide_residual.retention.max_forget,
        mtp_depth: c.mtp.depth,
    }
}

fn load_block(
    reader: &ShardedSafeTensors,
    cfg: &NemoConfig,
    slot: &LayerSlot,
    layer: usize,
) -> Result<Block> {
    let p = format!("layers.{layer}.");
    let mut block = Block::default();

    if let Some(kind) = slot.mixer() {
        block.mixer_norm = f32_tensor(reader, &format!("{p}attention_norm.weight"), cfg.dim)?;
        block.mixer_conn = load_connection(reader, &p, "attention_connection", cfg.wide_streams)?;
        block.mixer = Some(match kind {
            SlotKind::Gdp => Mixer::Gdp(load_gdp(reader, cfg, &p)?),
            SlotKind::Attn { dsa } => Mixer::Attn {
                w: load_attn(reader, cfg, &p, dsa)?,
                indexer: if dsa {
                    Some(load_indexer(reader, cfg, &p)?)
                } else {
                    None
                },
            },
            other => bail!("nemochonk: {p} is a {other} mixer, not attention or GDP"),
        });
    }

    if slot.has(SlotKind::Moe) {
        block.ffn_norm = f32_tensor(reader, &format!("{p}ffn_norm.weight"), cfg.dim)?;
        block.ffn_conn = load_connection(reader, &p, "ffn_connection", cfg.wide_streams)?;
        block.ffn = Some(Ffn::Moe(load_moe(reader, cfg, &p)?));
    } else if slot.has(SlotKind::DenseFfn) {
        block.ffn_norm = f32_tensor(reader, &format!("{p}ffn_norm.weight"), cfg.dim)?;
        block.ffn_conn = load_connection(reader, &p, "ffn_connection", cfg.wide_streams)?;
        block.ffn = Some(Ffn::Dense(load_dense_ffn(reader, cfg, &p)?));
    }

    Ok(block)
}

fn load_connection(
    reader: &ShardedSafeTensors,
    p: &str,
    name: &str,
    streams: usize,
) -> Result<Connection> {
    Ok(Connection {
        read: f32_tensor(reader, &format!("{p}{name}.reader.read_logit"), streams)?,
        write: f32_tensor(reader, &format!("{p}{name}.writer.write_logit"), streams)?,
        retention: f32_tensor(
            reader,
            &format!("{p}{name}.writer.discount.retention_logit"),
            streams,
        )?,
    })
}

fn load_attn(reader: &ShardedSafeTensors, cfg: &NemoConfig, p: &str, dsa: bool) -> Result<AttnW> {
    let q = cfg.n_heads * cfg.head_dim;
    let kv = cfg.n_kv_heads * cfg.head_dim;
    let load = |name: &str, rows: usize, cols: usize| -> Result<Vec<f32>> {
        let w = format!("{p}attention.{name}.weight");
        if dsa {
            fp8_effective(
                reader,
                &w,
                &format!("{p}attention.{name}.qscale_weight"),
                rows,
                cols,
            )
        } else {
            f32_tensor(reader, &w, rows * cols)
        }
    };
    Ok(AttnW {
        wq: load("wq", q, cfg.dim)?,
        wk: load("wk", kv, cfg.dim)?,
        wv: load("wv", kv, cfg.dim)?,
        wo: load("wo", cfg.dim, q)?,
    })
}

fn load_indexer(reader: &ShardedSafeTensors, cfg: &NemoConfig, p: &str) -> Result<IndexerW> {
    let (h, n, d) = (cfg.dsa_heads, cfg.dsa_head_dim, cfg.dim);
    Ok(IndexerW {
        wq_b: bf16_tensor(
            reader,
            &format!("{p}attention.indexer.wq_b.weight"),
            h * n * d,
        )?,
        wq_b_qscale: f32_tensor(
            reader,
            &format!("{p}attention.indexer.wq_b.qscale_weight"),
            h * n * (d / fp8::BLOCK),
        )?,
        wk: f32_tensor(reader, &format!("{p}attention.indexer.wk.weight"), n * d)?,
        weights_proj: f32_tensor(
            reader,
            &format!("{p}attention.indexer.weights_proj.weight"),
            h * d,
        )?,
        q_norm: f32_tensor(
            reader,
            &format!("{p}attention.indexer.q_input_norm.weight"),
            d,
        )?,
        q_norm_bias: f32_tensor(
            reader,
            &format!("{p}attention.indexer.q_input_norm.bias"),
            d,
        )?,
        k_norm: f32_tensor(reader, &format!("{p}attention.indexer.k_norm.weight"), n)?,
        k_norm_bias: f32_tensor(reader, &format!("{p}attention.indexer.k_norm.bias"), n)?,
    })
}

fn load_gdp(reader: &ShardedSafeTensors, cfg: &NemoConfig, p: &str) -> Result<GdpW> {
    let nk = cfg.gdp_qk_heads;
    let nh = cfg.gdp_v_heads;
    let dk = cfg.gdp_qk_dim;
    let dv = cfg.gdp_v_dim;
    let hh = cfg.gdp_householder;
    let k = cfg.gdp_conv_kernel;
    let d = cfg.dim;
    let qw = nk * dk;
    let kw = hh * nk * dk;
    let vw = hh * nh * dv;
    let ow = nh * dv;
    Ok(GdpW {
        wq: f32_tensor(reader, &format!("{p}attention.wq.weight"), qw * d)?,
        wk: f32_tensor(reader, &format!("{p}attention.wk.weight"), kw * d)?,
        wv: f32_tensor(reader, &format!("{p}attention.wv.weight"), vw * d)?,
        conv_q: f32_tensor(reader, &format!("{p}attention.q_conv1d.weight"), qw * k)?,
        conv_k: f32_tensor(reader, &format!("{p}attention.k_conv1d.weight"), kw * k)?,
        conv_v: f32_tensor(reader, &format!("{p}attention.v_conv1d.weight"), vw * k)?,
        w_decay: f32_tensor(reader, &format!("{p}attention.w_decay.weight"), nh * d)?,
        a_log: f32_tensor(reader, &format!("{p}attention.decay.A_log"), nh)?,
        dt_bias: f32_tensor(reader, &format!("{p}attention.decay.dt_bias"), nh)?,
        w_beta: f32_tensor(reader, &format!("{p}attention.w_beta.weight"), hh * nh * d)?,
        o_norm: f32_tensor(reader, &format!("{p}attention.o_norm.weight"), ow)?,
        wo_gate: f32_tensor(reader, &format!("{p}attention.wo_gate.weight"), ow * d)?,
        wo: f32_tensor(reader, &format!("{p}attention.wo.weight"), d * ow)?,
    })
}

fn load_moe(reader: &ShardedSafeTensors, cfg: &NemoConfig, p: &str) -> Result<MoeW> {
    let n = cfg.n_experts;
    let hidden = cfg.expert_hidden;
    let latent = cfg.expert_latent;
    let d = cfg.dim;

    let mut experts = Vec::with_capacity(n);
    let mut zero_scales = 0;
    for e in 0..n {
        let ep = format!("{p}experts.{e}.");
        let s1 = u8_tensor(
            reader,
            &format!("{ep}w1.weight_scale"),
            hidden * latent / 32,
        )?;
        let s2 = u8_tensor(
            reader,
            &format!("{ep}w2.weight_scale"),
            latent * hidden / 32,
        )?;
        zero_scales += mxfp4::count_zero_scales(&s1) + mxfp4::count_zero_scales(&s2);
        experts.push(ExpertW {
            w1: u8_tensor(reader, &format!("{ep}w1.weight"), hidden * latent / 2)?,
            s1,
            w2: u8_tensor(reader, &format!("{ep}w2.weight"), latent * hidden / 2)?,
            s2,
        });
    }
    if zero_scales > 0 {
        eprintln!(
            "nemochonk: {p} has {zero_scales} zero MXFP4 scales (2^-127); legal but unexpected"
        );
    }

    Ok(MoeW {
        gate: f32_tensor(reader, &format!("{p}gate.weight"), n * d)?,
        router_biases: f32_tensor(reader, &format!("{p}router_biases"), n)?,
        down: f32_tensor(
            reader,
            &format!("{p}routed_expert_down_proj.weight"),
            latent * d,
        )?,
        routed_norm: f32_tensor(reader, &format!("{p}routed_expert_norm.weight"), latent)?,
        up: f32_tensor(
            reader,
            &format!("{p}routed_expert_up_proj.weight"),
            d * latent,
        )?,
        experts,
        shared_w1: bf16_tensor(reader, &format!("{p}shared_experts.w1.weight"), hidden * d)?,
        shared_qs1: f32_tensor(
            reader,
            &format!("{p}shared_experts.w1.qscale_weight"),
            hidden * (d / fp8::BLOCK),
        )?,
        shared_w2: bf16_tensor(reader, &format!("{p}shared_experts.w2.weight"), d * hidden)?,
        shared_qs2: f32_tensor(
            reader,
            &format!("{p}shared_experts.w2.qscale_weight"),
            d * (hidden / fp8::BLOCK),
        )?,
        shortcut_pre_norm: f32_tensor(reader, &format!("{p}shortcut_moe_pre_norm.weight"), d)?,
        shortcut_reader: f32_tensor(
            reader,
            &format!("{p}shortcut_moe_reader.read_logit"),
            cfg.wide_streams,
        )?,
    })
}

fn load_dense_ffn(reader: &ShardedSafeTensors, cfg: &NemoConfig, p: &str) -> Result<FfnW> {
    let (d, h) = (cfg.dim, cfg.ffn_hidden);
    Ok(FfnW {
        w1: bf16_tensor(reader, &format!("{p}ffn.ffn.w1.weight"), h * d)?,
        qs1: f32_tensor(
            reader,
            &format!("{p}ffn.ffn.w1.qscale_weight"),
            h * (d / fp8::BLOCK),
        )?,
        w2: bf16_tensor(reader, &format!("{p}ffn.ffn.w2.weight"), d * h)?,
        qs2: f32_tensor(
            reader,
            &format!("{p}ffn.ffn.w2.qscale_weight"),
            d * (h / fp8::BLOCK),
        )?,
    })
}

/// `bf16(w) * qscale` of one block-scaled projection `[rows, cols]` into its
/// effective f32 matrix (§7.2).
fn fp8_effective(
    reader: &ShardedSafeTensors,
    name: &str,
    scale_name: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    ensure!(
        cols.is_multiple_of(fp8::BLOCK),
        "nemochonk: {name} has {cols} input columns, not a multiple of {}",
        fp8::BLOCK
    );
    let w = bf16_tensor(reader, name, rows * cols)?;
    let nb = cols / fp8::BLOCK;
    let qs = f32_tensor(reader, scale_name, rows * nb)?;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for b in 0..nb {
            let scale = qs[r * nb + b];
            ensure!(
                fp8::is_ue8m0_scale(scale),
                "nemochonk: {scale_name}[{}] = {scale} is not a positive power of two",
                r * nb + b
            );
            for j in b * fp8::BLOCK..(b + 1) * fp8::BLOCK {
                out[r * cols + j] = fp8::bf16_to_f32(w[r * cols + j]) * scale;
            }
        }
    }
    Ok(out)
}

/// One tensor by name, checked to hold `expect` elements.
fn tensor<'a>(reader: &'a ShardedSafeTensors, name: &str, expect: usize) -> Result<TensorView<'a>> {
    let t = reader
        .tensor_required(name)
        .with_context(|| format!("nemochonk: reading {name}"))?;
    let numel: usize = t.shape.iter().product();
    ensure!(
        numel == expect,
        "nemochonk: {name} has {numel} values, expected {expect}"
    );
    ensure!(
        t.data.len() == numel * t.dtype.size(),
        "nemochonk: {name} stores {} bytes for {numel} values of {:?}",
        t.data.len(),
        t.dtype
    );
    Ok(t)
}

/// A float tensor as f32 (F32, BF16, F16 or F8_E4M3).
fn f32_tensor(reader: &ShardedSafeTensors, name: &str, expect: usize) -> Result<Vec<f32>> {
    let t = tensor(reader, name, expect)?;
    Ok(match t.dtype {
        Dtype::F32 => t
            .data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        Dtype::BF16 => t
            .data
            .chunks_exact(2)
            .map(|b| fp8::bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        Dtype::F16 => t
            .data
            .chunks_exact(2)
            .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        Dtype::F8E4M3 => t.data.iter().map(|&b| fp8::e4m3_to_f32(b)).collect(),
        other => bail!("nemochonk: {name} has dtype {other:?}, expected a float type"),
    })
}

/// A BF16 tensor as raw bits (the encoding the FP8/MXFP4 consumers take).
fn bf16_tensor(reader: &ShardedSafeTensors, name: &str, expect: usize) -> Result<Vec<u16>> {
    let t = tensor(reader, name, expect)?;
    ensure!(
        t.dtype == Dtype::BF16,
        "nemochonk: {name} has dtype {:?}, expected BF16",
        t.dtype
    );
    Ok(t.data
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect())
}

/// A U8 tensor (packed MXFP4 weights and E8M0 scales).
fn u8_tensor(reader: &ShardedSafeTensors, name: &str, expect: usize) -> Result<Vec<u8>> {
    let t = tensor(reader, name, expect)?;
    ensure!(
        t.dtype == Dtype::U8,
        "nemochonk: {name} has dtype {:?}, expected U8",
        t.dtype
    );
    Ok(t.data.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::selftest::{self, Tolerance};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "nemo-assembly-{label}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Deterministic values without a rand dependency.
    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }

        /// Uniform in `[-1, 1)`.
        fn f32(&mut self) -> f32 {
            (self.next_u32() as f64 / u32::MAX as f64) as f32 * 2.0 - 1.0
        }

        fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| self.next_u32() as u8).collect()
        }
    }

    fn to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    /// One tensor: name, safetensors dtype, shape and raw little-endian bytes.
    type Entry = (String, &'static str, Vec<usize>, Vec<u8>);

    fn f32_entry(name: impl Into<String>, n: usize, rng: &mut Lcg) -> Entry {
        let values: Vec<f32> = (0..n).map(|_| rng.f32()).collect();
        (
            name.into(),
            "F32",
            vec![n],
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    }

    fn norm_entry(name: impl Into<String>, n: usize, rng: &mut Lcg) -> Entry {
        let values: Vec<f32> = (0..n).map(|_| 1.0 + 0.1 * rng.f32()).collect();
        (
            name.into(),
            "F32",
            vec![n],
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    }

    fn bf16_entry(name: impl Into<String>, n: usize, rng: &mut Lcg) -> Entry {
        let values: Vec<u16> = (0..n).map(|_| to_bf16(rng.f32())).collect();
        (
            name.into(),
            "BF16",
            vec![n],
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    }

    fn u8_entry(name: impl Into<String>, n: usize, rng: &mut Lcg) -> Entry {
        (name.into(), "U8", vec![n], rng.bytes(n))
    }

    /// E8M0 scale bytes in a normal exponent range (2^-3..2^4).
    fn scale_entry(name: impl Into<String>, n: usize, rng: &mut Lcg) -> Entry {
        let bytes: Vec<u8> = (0..n).map(|_| 124 + (rng.next_u32() % 8) as u8).collect();
        (name.into(), "U8", vec![n], bytes)
    }

    /// UE8M0 block scales as f32: positive powers of two.
    fn qscale_entry(name: impl Into<String>, n: usize, rng: &mut Lcg) -> Entry {
        let values: Vec<f32> = (0..n)
            .map(|_| 2f32.powi(-((rng.next_u32() % 8) as i32)))
            .collect();
        (
            name.into(),
            "F32",
            vec![n],
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    }

    const TINY_PARAMS: &str = r#"{
        "dim": 32,
        "n_layers": 8,
        "head_dim": 16,
        "hidden_dim": 32,
        "n_heads": 2,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 16,
        "tied_embeddings": false,
        "max_position_embeddings": 16,
        "dsa": {
            "topk": 4, "n_heads": 1, "head_dim": 4, "rope_head_dim": 0, "match_nope": true,
            "norm_eps": 1e-6, "sharing": "off,off,full,off,off,full,off,off",
            "fp8_indexer": true, "fp8_kv_cache": true
        },
        "moe": {
            "expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1,
            "first_k_dense_replace": 0, "num_experts": 10, "num_experts_per_tok": 10,
            "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 3.16,
            "expert_hidden_dim": 32, "num_shared_experts": 1, "expert_latent_dim": 32,
            "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
            "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true, "router_bias_space": "score"
        },
        "vision_encoder": {
            "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
            "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
            "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 16,
            "num_channels": 3, "image_size": 28, "max_image_size": 28, "patch_size": 14,
            "rope_theta": 10000.0
        },
        "mtp": {
            "n_layers": 0, "depth": 0, "norm_strategy": "megatron", "is_moe": true,
            "dsa": { "topk": 4, "n_heads": 1, "head_dim": 4, "rope_head_dim": 0, "match_nope": true }
        },
        "hybrid_layer_pattern": "M-*EM*--",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {
            "n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 4, "v_head_dim": 2,
            "conv_kernel_size": 4, "output_gate": "mamba2",
            "decay": { "activation": "softplus" }, "num_householder": 3
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3, "wide_embedding": false, "write_init_scale": 0.01,
                "retention": { "init": 0.999, "max_forget": 0.1 }
            }
        },
        "quantization": {
            "qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": true,
            "qscheme_weight": "BLOCK", "use_ue8m0_for_qscales": true, "block_size_out": 1,
            "block_size_in": 32, "quantize_kv_a": false, "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": true, "quantize_indexer_q_projection": true
        },
        "converted": { "PackMxfp4RoutedExperts": true }
    }"#;

    #[derive(Clone, Copy)]
    enum MixerKind {
        Gdp,
        Dsa,
    }

    #[derive(Clone, Copy)]
    enum FfnKind {
        Moe,
        Dense,
    }

    #[derive(Clone, Copy)]
    struct SlotSpec {
        mixer: Option<MixerKind>,
        ffn: Option<FfnKind>,
    }

    /// The slots `validate_nemochonk` derives from `TINY_PARAMS`'s pattern
    /// `M-*EM*--`: GDP, dense, DSA+MoE, empty, GDP, DSA, dense, dense.
    fn tiny_slots() -> [SlotSpec; 8] {
        let none = SlotSpec {
            mixer: None,
            ffn: None,
        };
        [
            SlotSpec {
                mixer: Some(MixerKind::Gdp),
                ffn: None,
            },
            SlotSpec {
                mixer: None,
                ffn: Some(FfnKind::Dense),
            },
            SlotSpec {
                mixer: Some(MixerKind::Dsa),
                ffn: Some(FfnKind::Moe),
            },
            none,
            SlotSpec {
                mixer: Some(MixerKind::Gdp),
                ffn: None,
            },
            SlotSpec {
                mixer: Some(MixerKind::Dsa),
                ffn: None,
            },
            SlotSpec {
                mixer: None,
                ffn: Some(FfnKind::Dense),
            },
            SlotSpec {
                mixer: None,
                ffn: Some(FfnKind::Dense),
            },
        ]
    }

    fn push_attn_common(
        entries: &mut Vec<Entry>,
        p: &str,
        cfg: &NemoConfig,
        rng: &mut Lcg,
        kind: MixerKind,
    ) {
        // GDP stores its own projections under the attention names.
        let (wq, wk, wv, wo) = match kind {
            MixerKind::Gdp => (
                cfg.gdp_qk_heads * cfg.gdp_qk_dim,
                cfg.gdp_householder * cfg.gdp_qk_heads * cfg.gdp_qk_dim,
                cfg.gdp_householder * cfg.gdp_v_heads * cfg.gdp_v_dim,
                cfg.gdp_v_heads * cfg.gdp_v_dim,
            ),
            MixerKind::Dsa => {
                let q = cfg.n_heads * cfg.head_dim;
                let kv = cfg.n_kv_heads * cfg.head_dim;
                (q, kv, kv, q)
            }
        };
        entries.push(norm_entry(
            format!("{p}attention_norm.weight"),
            cfg.dim,
            rng,
        ));
        entries.push(bf16_entry(
            format!("{p}attention.wq.weight"),
            wq * cfg.dim,
            rng,
        ));
        entries.push(bf16_entry(
            format!("{p}attention.wk.weight"),
            wk * cfg.dim,
            rng,
        ));
        entries.push(bf16_entry(
            format!("{p}attention.wv.weight"),
            wv * cfg.dim,
            rng,
        ));
        entries.push(bf16_entry(
            format!("{p}attention.wo.weight"),
            cfg.dim * wo,
            rng,
        ));
        entries.push(f32_entry(
            format!("{p}attention_connection.reader.read_logit"),
            cfg.wide_streams,
            rng,
        ));
        entries.push(f32_entry(
            format!("{p}attention_connection.writer.write_logit"),
            cfg.wide_streams,
            rng,
        ));
        entries.push(f32_entry(
            format!("{p}attention_connection.writer.discount.retention_logit"),
            cfg.wide_streams,
            rng,
        ));
        if matches!(kind, MixerKind::Dsa) {
            for (name, rows, cols) in [
                ("wq", wq, cfg.dim),
                ("wk", wk, cfg.dim),
                ("wv", wv, cfg.dim),
                ("wo", cfg.dim, wo),
            ] {
                entries.push(qscale_entry(
                    format!("{p}attention.{name}.qscale_weight"),
                    rows * (cols / fp8::BLOCK),
                    rng,
                ));
            }
        }
    }

    fn push_indexer(entries: &mut Vec<Entry>, p: &str, cfg: &NemoConfig, rng: &mut Lcg) {
        let (h, n, d) = (cfg.dsa_heads, cfg.dsa_head_dim, cfg.dim);
        entries.push(bf16_entry(
            format!("{p}attention.indexer.wq_b.weight"),
            h * n * d,
            rng,
        ));
        entries.push(qscale_entry(
            format!("{p}attention.indexer.wq_b.qscale_weight"),
            h * n * (d / fp8::BLOCK),
            rng,
        ));
        entries.push(f32_entry(
            format!("{p}attention.indexer.wk.weight"),
            n * d,
            rng,
        ));
        entries.push(f32_entry(
            format!("{p}attention.indexer.weights_proj.weight"),
            h * d,
            rng,
        ));
        entries.push(norm_entry(
            format!("{p}attention.indexer.q_input_norm.weight"),
            d,
            rng,
        ));
        entries.push(f32_entry(
            format!("{p}attention.indexer.q_input_norm.bias"),
            d,
            rng,
        ));
        entries.push(norm_entry(
            format!("{p}attention.indexer.k_norm.weight"),
            n,
            rng,
        ));
        entries.push(f32_entry(
            format!("{p}attention.indexer.k_norm.bias"),
            n,
            rng,
        ));
    }

    fn push_gdp(entries: &mut Vec<Entry>, p: &str, cfg: &NemoConfig, rng: &mut Lcg) {
        let nk = cfg.gdp_qk_heads;
        let nh = cfg.gdp_v_heads;
        let dk = cfg.gdp_qk_dim;
        let dv = cfg.gdp_v_dim;
        let hh = cfg.gdp_householder;
        let k = cfg.gdp_conv_kernel;
        let d = cfg.dim;
        let qw = nk * dk;
        let kw = hh * nk * dk;
        let vw = hh * nh * dv;
        let ow = nh * dv;
        let shapes = [
            ("q_conv1d", qw * k),
            ("k_conv1d", kw * k),
            ("v_conv1d", vw * k),
        ];
        for (name, n) in shapes {
            entries.push(bf16_entry(format!("{p}attention.{name}.weight"), n, rng));
        }
        entries.push(bf16_entry(format!("{p}attention.decay.A_log"), nh, rng));
        entries.push(bf16_entry(format!("{p}attention.decay.dt_bias"), nh, rng));
        entries.push(bf16_entry(
            format!("{p}attention.w_beta.weight"),
            hh * nh * d,
            rng,
        ));
        entries.push(bf16_entry(
            format!("{p}attention.w_decay.weight"),
            nh * d,
            rng,
        ));
        entries.push(bf16_entry(format!("{p}attention.o_norm.weight"), ow, rng));
        entries.push(bf16_entry(
            format!("{p}attention.wo_gate.weight"),
            ow * d,
            rng,
        ));
    }

    fn push_moe(entries: &mut Vec<Entry>, p: &str, cfg: &NemoConfig, rng: &mut Lcg) {
        let d = cfg.dim;
        entries.push(norm_entry(format!("{p}ffn_norm.weight"), d, rng));
        entries.push(f32_entry(
            format!("{p}ffn_connection.reader.read_logit"),
            cfg.wide_streams,
            rng,
        ));
        entries.push(f32_entry(
            format!("{p}ffn_connection.writer.write_logit"),
            cfg.wide_streams,
            rng,
        ));
        entries.push(f32_entry(
            format!("{p}ffn_connection.writer.discount.retention_logit"),
            cfg.wide_streams,
            rng,
        ));
        entries.push(f32_entry(format!("{p}gate.weight"), cfg.n_experts * d, rng));
        entries.push(f32_entry(format!("{p}router_biases"), cfg.n_experts, rng));
        entries.push(f32_entry(
            format!("{p}routed_expert_down_proj.weight"),
            cfg.expert_latent * d,
            rng,
        ));
        entries.push(f32_entry(
            format!("{p}routed_expert_up_proj.weight"),
            d * cfg.expert_latent,
            rng,
        ));
        entries.push(norm_entry(
            format!("{p}routed_expert_norm.weight"),
            cfg.expert_latent,
            rng,
        ));
        entries.push(norm_entry(
            format!("{p}shortcut_moe_pre_norm.weight"),
            d,
            rng,
        ));
        entries.push(f32_entry(
            format!("{p}shortcut_moe_reader.read_logit"),
            cfg.wide_streams,
            rng,
        ));
        entries.push(bf16_entry(
            format!("{p}shared_experts.w1.weight"),
            cfg.expert_hidden * d,
            rng,
        ));
        entries.push(qscale_entry(
            format!("{p}shared_experts.w1.qscale_weight"),
            cfg.expert_hidden * (d / fp8::BLOCK),
            rng,
        ));
        entries.push(bf16_entry(
            format!("{p}shared_experts.w2.weight"),
            d * cfg.expert_hidden,
            rng,
        ));
        entries.push(qscale_entry(
            format!("{p}shared_experts.w2.qscale_weight"),
            d * (cfg.expert_hidden / fp8::BLOCK),
            rng,
        ));
        for e in 0..cfg.n_experts {
            let ep = format!("{p}experts.{e}.");
            entries.push(u8_entry(
                format!("{ep}w1.weight"),
                cfg.expert_hidden * cfg.expert_latent / 2,
                rng,
            ));
            entries.push(scale_entry(
                format!("{ep}w1.weight_scale"),
                cfg.expert_hidden * cfg.expert_latent / 32,
                rng,
            ));
            entries.push(u8_entry(
                format!("{ep}w2.weight"),
                cfg.expert_latent * cfg.expert_hidden / 2,
                rng,
            ));
            entries.push(scale_entry(
                format!("{ep}w2.weight_scale"),
                cfg.expert_latent * cfg.expert_hidden / 32,
                rng,
            ));
        }
    }

    fn push_dense(entries: &mut Vec<Entry>, p: &str, cfg: &NemoConfig, rng: &mut Lcg) {
        let (d, h) = (cfg.dim, cfg.ffn_hidden);
        entries.push(norm_entry(format!("{p}ffn_norm.weight"), d, rng));
        entries.push(f32_entry(
            format!("{p}ffn_connection.reader.read_logit"),
            cfg.wide_streams,
            rng,
        ));
        entries.push(f32_entry(
            format!("{p}ffn_connection.writer.write_logit"),
            cfg.wide_streams,
            rng,
        ));
        entries.push(f32_entry(
            format!("{p}ffn_connection.writer.discount.retention_logit"),
            cfg.wide_streams,
            rng,
        ));
        entries.push(bf16_entry(format!("{p}ffn.ffn.w1.weight"), h * d, rng));
        entries.push(qscale_entry(
            format!("{p}ffn.ffn.w1.qscale_weight"),
            h * (d / fp8::BLOCK),
            rng,
        ));
        entries.push(bf16_entry(format!("{p}ffn.ffn.w2.weight"), d * h, rng));
        entries.push(qscale_entry(
            format!("{p}ffn.ffn.w2.qscale_weight"),
            d * (h / fp8::BLOCK),
            rng,
        ));
    }

    /// Every tensor the plan and `TINY_PARAMS` imply, with checkpoint encodings.
    fn tiny_fixture() -> (NemoConfig, Vec<Entry>) {
        let params = NemoChonkConfig::from_json_str(TINY_PARAMS).unwrap();
        let cfg = runtime_config(&params);
        let mut rng = Lcg::new(7);
        let mut entries = Vec::new();
        entries.push(f32_entry(
            "tok_embeddings.weight",
            cfg.vocab * cfg.dim,
            &mut rng,
        ));
        entries.push(norm_entry("norm.weight", cfg.dim, &mut rng));
        entries.push(f32_entry(
            "wide_residual_readout.read_logit",
            cfg.wide_streams,
            &mut rng,
        ));
        entries.push(f32_entry("output.weight", cfg.vocab * cfg.dim, &mut rng));

        for (slot, spec) in tiny_slots().iter().enumerate() {
            let p = format!("layers.{slot}.");
            match spec.mixer {
                Some(MixerKind::Gdp) => {
                    push_attn_common(&mut entries, &p, &cfg, &mut rng, MixerKind::Gdp);
                    push_gdp(&mut entries, &p, &cfg, &mut rng);
                }
                Some(MixerKind::Dsa) => {
                    push_attn_common(&mut entries, &p, &cfg, &mut rng, MixerKind::Dsa);
                    push_indexer(&mut entries, &p, &cfg, &mut rng);
                }
                None => {}
            }
            match spec.ffn {
                Some(FfnKind::Moe) => push_moe(&mut entries, &p, &cfg, &mut rng),
                Some(FfnKind::Dense) => push_dense(&mut entries, &p, &cfg, &mut rng),
                None => {}
            }
        }
        (cfg, entries)
    }

    fn st_bytes(entries: &[Entry]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, raw) in entries {
            let start = data.len();
            data.extend_from_slice(raw);
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, data.len()],
                }),
            );
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header);
        file.extend_from_slice(&data);
        file
    }

    const SHARDS: [&str; 2] = ["tiny-00001.safetensors", "tiny-00002.safetensors"];

    fn write_checkpoint(dir: &Path, params_json: &str, entries: Vec<Entry>) {
        fs::write(dir.join("params.json"), params_json).unwrap();
        let total: usize = entries.iter().map(|e| e.3.len()).sum();
        let half = entries.len() / 2;
        let (a, b) = entries.split_at(half);
        fs::write(dir.join(SHARDS[0]), st_bytes(a)).unwrap();
        fs::write(dir.join(SHARDS[1]), st_bytes(b)).unwrap();
        let mut map = serde_json::Map::new();
        for (name, ..) in a {
            map.insert(name.clone(), serde_json::json!(SHARDS[0]));
        }
        for (name, ..) in b {
            map.insert(name.clone(), serde_json::json!(SHARDS[1]));
        }
        let index = serde_json::json!({
            "metadata": { "total_size": total },
            "weight_map": map,
        });
        fs::write(
            dir.join("consolidated.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();
    }

    /// Writes the tiny checkpoint and returns its runtime config.
    fn tiny_checkpoint(dir: &Path) -> NemoConfig {
        let (cfg, entries) = tiny_fixture();
        write_checkpoint(dir, TINY_PARAMS, entries);
        cfg
    }

    fn load_tiny() -> (TempDir, NemoModel) {
        let dir = TempDir::new("ckpt");
        let cfg = tiny_checkpoint(dir.path());
        let model = NemoModel::load(dir.path()).unwrap();
        assert_eq!(model.cfg, cfg);
        (dir, model)
    }

    fn tokens() -> [u32; 4] {
        [3, 7, 1, 5]
    }

    #[test]
    fn tiny_forward_is_finite_and_shaped() {
        let (_dir, mut model) = load_tiny();
        let mut st = NemoState::new(&model.cfg).unwrap();
        let hidden = model.forward_hidden(&mut st, &tokens()).unwrap();
        assert_eq!(hidden.len(), model.cfg.dim);
        assert!(hidden.iter().all(|v| v.is_finite()), "{hidden:?}");

        let mut st = NemoState::new(&model.cfg).unwrap();
        let logits = model.forward(&mut st, &tokens()).unwrap();
        assert_eq!(logits.len(), model.cfg.vocab);
        assert!(logits.iter().all(|v| v.is_finite()), "{logits:?}");
        assert_eq!(st.pos, tokens().len());
    }

    #[test]
    fn prefill_equals_per_token_bit_exact() {
        let (_dir, mut model) = load_tiny();

        let mut prefill = NemoState::new(&model.cfg).unwrap();
        let hidden = model.forward_hidden(&mut prefill, &tokens()).unwrap();
        let mut step = NemoState::new(&model.cfg).unwrap();
        let mut step_hidden = Vec::new();
        for &t in &tokens() {
            step_hidden = model.forward_hidden(&mut step, &[t]).unwrap();
        }
        assert_eq!(prefill.pos, step.pos);
        assert_eq!(hidden, step_hidden, "hidden state differs");

        let mut prefill = NemoState::new(&model.cfg).unwrap();
        let logits = model.forward(&mut prefill, &tokens()).unwrap();
        let mut step = NemoState::new(&model.cfg).unwrap();
        let mut step_logits = Vec::new();
        for &t in &tokens() {
            step_logits = model.forward(&mut step, &[t]).unwrap();
        }
        assert_eq!(prefill.pos, step.pos);
        assert_eq!(logits, step_logits, "logits differ");
    }

    #[test]
    fn two_runs_are_identical() {
        let (_dir, mut model) = load_tiny();
        let run = |model: &mut NemoModel| {
            let mut st = NemoState::new(&model.cfg).unwrap();
            model.forward(&mut st, &tokens()).unwrap()
        };
        let a = run(&mut model);
        let b = run(&mut model);
        assert_eq!(a, b);
    }

    #[test]
    fn kv_rewind_restores_the_whole_state() {
        let (_dir, mut model) = load_tiny();
        let mut st = NemoState::new(&model.cfg).unwrap();
        model.forward(&mut st, &tokens()[..2]).unwrap();
        let snapshot = st.clone();
        let next = model.forward(&mut st, &tokens()[2..3]).unwrap();

        st = snapshot;
        assert_eq!(st.pos, 2);
        let again = model.forward(&mut st, &tokens()[2..3]).unwrap();
        assert_eq!(next, again);
        for block in &st.blocks {
            assert!(block.attn.kv.len() <= st.pos * 2 * model.cfg.n_kv_heads * model.cfg.head_dim);
        }
    }

    #[test]
    fn every_planned_block_kind_runs() {
        let (_dir, mut model) = load_tiny();
        let mut st = NemoState::new(&model.cfg).unwrap();
        model.forward(&mut st, &tokens()).unwrap();

        let mut dsa = 0;
        let mut gdp = 0;
        let mut moe = 0;
        let mut dense = 0;
        for (slot, block) in model.blocks.iter().enumerate() {
            match &block.mixer {
                Some(Mixer::Attn { indexer, .. }) => {
                    assert_eq!(st.blocks[slot].attn.pos, tokens().len());
                    if indexer.is_some() {
                        dsa += 1;
                        assert_eq!(
                            st.blocks[slot].indexer_keys.len(),
                            tokens().len() * model.cfg.dsa_head_dim
                        );
                    }
                }
                Some(Mixer::Gdp(_)) => {
                    gdp += 1;
                    assert!(!st.blocks[slot].gdp.ssm.is_empty());
                }
                None => {}
            }
            match &block.ffn {
                Some(Ffn::Moe(_)) => moe += 1,
                Some(Ffn::Dense(_)) => dense += 1,
                None => {}
            }
        }
        assert_eq!((dsa, gdp, moe, dense), (2, 2, 1, 3));
    }

    #[test]
    fn streams_start_from_the_embedding_in_every_stream() {
        let cfg = NemoConfig {
            dim: 4,
            wide_streams: 3,
            wide_retention: 0.999,
            wide_max_forget: 0.1,
            ..NemoConfig::default()
        };
        let mut wide = WideResidual::new(&cfg).unwrap();
        let emb = [0.5f32, -1.0, 2.0, -3.0];
        init_streams(&mut wide, &emb).unwrap();
        assert_eq!(wide.streams, vec![emb.to_vec(); cfg.wide_streams]);

        // A restart overwrites whatever the streams held.
        wide.streams[1] = vec![9.0; cfg.dim];
        init_streams(&mut wide, &emb).unwrap();
        assert!(wide.streams.iter().all(|s| s == &emb));
        // Every stream must have the embedding's width.
        wide.streams[2] = vec![0.0; cfg.dim - 1];
        assert!(init_streams(&mut wide, &emb).is_err());
    }

    #[test]
    fn nan_propagates_instead_of_being_skipped() {
        let (_dir, mut model) = load_tiny();
        model.final_norm[0] = f32::NAN;
        let mut st = NemoState::new(&model.cfg).unwrap();
        let logits = model.forward(&mut st, &[1]).unwrap();
        assert!(logits.iter().all(|v| v.is_nan()), "{logits:?}");
    }

    #[test]
    fn rejects_bad_forward_inputs() {
        let (_dir, mut model) = load_tiny();
        let mut st = NemoState::new(&model.cfg).unwrap();
        assert!(model.forward(&mut st, &[]).is_err());
        assert!(model.forward(&mut st, &[model.cfg.vocab as u32]).is_err());

        let mut st = NemoState::new(&model.cfg).unwrap();
        st.pos = model.cfg.max_pos;
        assert!(model.forward(&mut st, &[1]).is_err());

        // A state from a different (empty) configuration is rejected, not indexed.
        let mut empty = NemoState::default();
        assert!(model.forward(&mut empty, &[1]).is_err());

        // The scaffold model has no weights at all.
        let mut scaffold = NemoModel::new(NemoConfig::default());
        let mut st = NemoState::default();
        assert!(scaffold.forward(&mut st, &[1]).is_err());
        assert!(scaffold.forward_hidden(&mut st, &[1]).is_err());
    }

    #[test]
    fn load_rejects_broken_checkpoints() {
        // No params.json.
        let dir = TempDir::new("broken");
        assert!(NemoModel::load(dir.path()).is_err());

        // params.json without an index.
        let dir = TempDir::new("broken");
        fs::write(dir.path().join("params.json"), TINY_PARAMS).unwrap();
        assert!(NemoModel::load(dir.path()).is_err());

        // A tensor that the pattern does not allow at that slot.
        let dir = TempDir::new("broken");
        tiny_checkpoint(dir.path());
        let path = dir.path().join("consolidated.safetensors.index.json");
        let mut index: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        index["weight_map"]["layers.0.ffn.ffn.w1.weight"] =
            serde_json::json!("tiny-00001.safetensors");
        fs::write(&path, serde_json::to_vec(&index).unwrap()).unwrap();
        assert!(NemoModel::load(dir.path()).is_err());

        // A config whose DSA sharing disagrees with the plan.
        let dir = TempDir::new("broken");
        let (_, entries) = tiny_fixture();
        let params = TINY_PARAMS.replace(
            "off,off,full,off,off,full,off,off",
            "off,off,off,off,off,off,off,off",
        );
        write_checkpoint(dir.path(), &params, entries);
        assert!(NemoModel::load(dir.path()).is_err());

        // A tensor with the wrong number of values.
        let dir = TempDir::new("broken");
        let (_, mut entries) = tiny_fixture();
        let embed = entries
            .iter_mut()
            .find(|e| e.0 == "tok_embeddings.weight")
            .unwrap();
        embed.2 = vec![8];
        embed.3.truncate(8 * 4);
        write_checkpoint(dir.path(), TINY_PARAMS, entries);
        let err = NemoModel::load(dir.path()).unwrap_err();
        assert!(
            format!("{err:#}").contains("tok_embeddings.weight"),
            "{err:#}"
        );
    }

    // The dump writer is process-global (env once, shared step counter), so the
    // dump test runs its scenarios in child processes with NEMO_DUMP set from
    // the start; the parent compares the directories afterwards.
    const DUMP_TEST: &str = "nemochonk::model::tests::dump_files_follow_the_frozen_format";

    fn run_dump_child(checkpoint: &Path, dumps: &Path, scenario: &str) {
        let exe = std::env::current_exe().unwrap();
        let status = std::process::Command::new(exe)
            .args(["--exact", DUMP_TEST])
            .env("NEMO_TEST_CKPT", checkpoint)
            .env("NEMO_TEST_SCENARIO", scenario)
            .env("NEMO_DUMP", dumps)
            .status()
            .unwrap();
        assert!(status.success(), "dump child {scenario} failed: {status}");
    }

    #[test]
    fn dump_files_follow_the_frozen_format() {
        if let Ok(scenario) = std::env::var("NEMO_TEST_SCENARIO") {
            let checkpoint = PathBuf::from(std::env::var("NEMO_TEST_CKPT").unwrap());
            let mut model = NemoModel::load(&checkpoint).unwrap();
            let mut st = NemoState::new(&model.cfg).unwrap();
            let toks = [3u32, 7, 1];
            match scenario.as_str() {
                "prefill" => {
                    model.forward(&mut st, &toks).unwrap();
                }
                "per_token" => {
                    for t in toks {
                        model.forward(&mut st, &[t]).unwrap();
                    }
                }
                other => panic!("unknown dump scenario {other}"),
            }
            return;
        }

        let checkpoint = TempDir::new("dump-ckpt");
        let cfg = tiny_checkpoint(checkpoint.path());
        let out = TempDir::new("dump-out");
        let prefill = out.path().join("prefill");
        let per_token = out.path().join("per_token");
        fs::create_dir_all(&prefill).unwrap();
        fs::create_dir_all(&per_token).unwrap();
        run_dump_child(checkpoint.path(), &prefill, "prefill");
        run_dump_child(checkpoint.path(), &per_token, "per_token");

        // The same tokens one by one produce byte-identical dumps.
        let report = selftest::compare_dirs(&prefill, &per_token, Tolerance::EXACT).unwrap();
        assert!(report.ok(), "{report}");

        // Documented names: `<step>_<name>.f32`, step per token.
        let dumps = selftest::load_dir(&prefill).unwrap();
        let names: Vec<(u32, &str)> = dumps.iter().map(|d| (d.step, d.name.as_str())).collect();
        let per_step = [
            "embed", "hidden", "l0_mixer", "l1_ffn", "l2_ffn", "l2_mixer", "l4_mixer", "l5_mixer",
            "l6_ffn", "l7_ffn",
        ];
        let expected: Vec<(u32, &str)> = (0..3u32)
            .flat_map(|step| per_step.iter().map(move |name| (step, *name)))
            .collect();
        assert_eq!(names, expected);
        assert!(prefill.join("00_embed.f32").is_file());
        assert!(prefill.join("02_hidden.f32").is_file());
        for d in &dumps {
            // Every dumped tensor is one model-width vector.
            assert_eq!(d.data.len(), cfg.dim, "{}_{}", d.step, d.name);
        }
    }
}

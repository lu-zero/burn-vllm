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
use std::sync::Arc;

mod gguf_load;

use anyhow::{Context, Result, bail, ensure};
use lm_loader::models::nemochonk::INDEX_FILE;
use lm_loader::safetensors::{Dtype, ShardedSafeTensors, TensorView};
use lm_loader::{
    LayerSlot, NemoChonkConfig, SlotKind, TensorIndex, ValidationMode, validate_nemochonk,
};

use super::attention::AttnProj;
use super::ffn::Fp8Proj;
use super::gdp::{Proj, Rows4};
use super::moe::ExpertW;
use super::mtp::{MtpState, SpecTarget, Verify};
use super::{
    AttnW, FfnW, GdpW, IndexerW, MoeW, MtpW, NemoConfig, NemoState, WideResidual, attention, dump,
    dump_enabled, dump_end_step, ffn, fp8, gdp, indexer, moe,
};

/// Tokens processed together by the grouped prefill walk. Each token keeps its
/// own accumulator chains; grouping only lets a weight row serve several
/// tokens per read.
const GROUP_TOKENS: usize = 16;

/// The assembled NemoChonk decoder.
#[derive(Debug, Default)]
pub struct NemoModel {
    /// Runtime hyperparameters shared with every component.
    pub cfg: NemoConfig,
    /// Token embedding `[vocab, dim]`, shared with the MTP head.
    embed: Arc<Vec<f32>>,
    /// Final RMSNorm before the head `[dim]`.
    final_norm: Vec<f32>,
    /// Untied output head `[vocab, dim]`, shared with the MTP head.
    head: Arc<Vec<f32>>,
    /// Model-level wide-residual readout logits `[streams]`.
    wide_readout: Vec<f32>,
    /// One entry per Megatron slot, in plan order.
    blocks: Vec<Block>,
    /// MTP head (`super::mtp` owns the tensors and the draft); `None` when the
    /// checkpoint has no MTP layers. `Arc` so every `MtpState` shares it.
    mtp: Option<Arc<MtpW>>,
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

        let embed = Arc::new(f32_tensor(
            &reader,
            "tok_embeddings.weight",
            cfg.vocab * cfg.dim,
        )?);
        let final_norm = f32_tensor(&reader, "norm.weight", cfg.dim)?;
        let wide_readout = f32_tensor(
            &reader,
            "wide_residual_readout.read_logit",
            cfg.wide_streams,
        )?;
        let head = if params.tied_embeddings {
            Arc::clone(&embed)
        } else {
            Arc::new(f32_tensor(&reader, "output.weight", cfg.vocab * cfg.dim)?)
        };
        let mtp = load_mtp(&reader, &cfg, &params, &embed, &head)?;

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
            mtp,
        })
    }

    /// Runs `tokens` and returns the logits of the last position, `[vocab]`.
    pub fn forward(&mut self, st: &mut NemoState, tokens: &[u32]) -> Result<Vec<f32>> {
        let hidden = self.forward_hidden(st, tokens)?;
        self.logits(&hidden)
    }

    /// Logits of one hidden state, `[vocab]`: the final norm and the untied head.
    pub fn logits(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        ensure!(
            hidden.len() == cfg.dim,
            "nemochonk: hidden has {} values, expected {}",
            hidden.len(),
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
        let h = rms_norm(hidden, &self.final_norm, cfg.norm_eps)?;
        let mut logits = vec![0.0f32; cfg.vocab];
        crate::core::stage("head", || {
            crate::core::for_each_chunk_mut(&mut logits, 4, |g, o| {
                let w = &self.head[g * 4 * cfg.dim..];
                if o.len() == 4 {
                    o.copy_from_slice(&dot4(w, cfg.dim, &h));
                } else {
                    for (row, v) in o.iter_mut().enumerate() {
                        *v = dot(&w[row * cfg.dim..(row + 1) * cfg.dim], &h);
                    }
                }
            });
        });
        Ok(logits)
    }

    /// Runs `tokens` and returns the last hidden state, `[dim]`, before the
    /// final norm and the head (the state the MTP head consumes).
    pub fn forward_hidden(&mut self, st: &mut NemoState, tokens: &[u32]) -> Result<Vec<f32>> {
        self.run_tokens(st, tokens, None)
    }

    /// Runs `tokens` and returns every hidden state, `[tokens.len(), dim]`,
    /// token-major (the rows the MTP catch-up pairs with the next tokens).
    pub fn forward_hidden_all(&mut self, st: &mut NemoState, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut all = Vec::new();
        self.run_tokens(st, tokens, Some(&mut all))?;
        Ok(all)
    }

    fn run_tokens(
        &mut self,
        st: &mut NemoState,
        tokens: &[u32],
        mut all_hidden: Option<&mut Vec<f32>>,
    ) -> Result<Vec<f32>> {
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

        if tokens.len() > 1 && !dump_enabled() {
            if let Some(width) = layer_major_width() {
                return self.run_layer_major(st, tokens, &mut all_hidden, width);
            }
            let mut last = vec![0.0f32; cfg.dim];
            for group in tokens.chunks(GROUP_TOKENS) {
                last = self.run_group(st, group, &mut all_hidden)?;
            }
            return Ok(last);
        }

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
            if let Some(all) = &mut all_hidden {
                all.extend_from_slice(&last);
            }
        }
        Ok(last)
    }

    /// Runs a group of tokens slot-major: slot `l` for every token of the group
    /// before slot `l + 1`. Each token has its own wide-residual streams; the
    /// mixer caches in `st` are shared and updated in token order, which is
    /// exactly the order a per-token walk would use them in.
    fn run_group(
        &self,
        st: &mut NemoState,
        tokens: &[u32],
        all_hidden: &mut Option<&mut Vec<f32>>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let base = st.pos;
        let mut wides = Vec::with_capacity(tokens.len());
        crate::core::stage("glue.init", || -> Result<()> {
            for (i, &tok) in tokens.iter().enumerate() {
                ensure!(
                    (tok as usize) < cfg.vocab,
                    "nemochonk: token {tok} is outside the vocabulary of {}",
                    cfg.vocab
                );
                ensure!(
                    base + i < cfg.max_pos,
                    "nemochonk: position {} is beyond max_position_embeddings {}",
                    base + i,
                    cfg.max_pos
                );
                let emb = &self.embed[tok as usize * cfg.dim..(tok as usize + 1) * cfg.dim];
                let mut wide = WideResidual::new(cfg)?;
                init_streams(&mut wide, emb)?;
                wide.readout_logit.clone_from(&self.wide_readout);
                wides.push(wide);
            }
            Ok(())
        })?;

        for (slot, block) in self.blocks.iter().enumerate() {
            let bs = &mut st.blocks[slot];
            match (&block.mixer, wides.len()) {
                (Some(Mixer::Gdp(w)), 4) => run_gdp_group::<4>(cfg, block, w, bs, &mut wides)?,
                (Some(Mixer::Gdp(w)), 8) => run_gdp_group::<8>(cfg, block, w, bs, &mut wides)?,
                (Some(Mixer::Gdp(w)), 16) => run_gdp_group::<16>(cfg, block, w, bs, &mut wides)?,
                (Some(Mixer::Attn { w, indexer }), 4) => {
                    run_attn_group::<4>(cfg, block, w, indexer.as_ref(), bs, &mut wides, base)?
                }
                (Some(Mixer::Attn { w, indexer }), 8) => {
                    run_attn_group::<8>(cfg, block, w, indexer.as_ref(), bs, &mut wides, base)?
                }
                (Some(Mixer::Attn { w, indexer }), 16) => {
                    run_attn_group::<16>(cfg, block, w, indexer.as_ref(), bs, &mut wides, base)?
                }
                _ => {
                    for (i, wide) in wides.iter_mut().enumerate() {
                        run_mixer(cfg, block, bs, wide, base + i, slot)?;
                    }
                }
            }
            match (block.ffn.is_some(), wides.len()) {
                (true, 4) => run_ffn_group::<4>(cfg, block, &mut wides)?,
                (true, 8) => run_ffn_group::<8>(cfg, block, &mut wides)?,
                (true, 16) => run_ffn_group::<16>(cfg, block, &mut wides)?,
                _ => {
                    for wide in wides.iter_mut() {
                        run_ffn(cfg, block, bs, wide, slot)?;
                    }
                }
            }
        }

        let mut last = vec![0.0f32; cfg.dim];
        for wide in &wides {
            last = wide.readout()?;
            if let Some(all) = all_hidden.as_deref_mut() {
                all.extend_from_slice(&last);
            }
        }
        st.pos = base + tokens.len();
        st.wide = wides.pop().expect("a group has at least one token");
        Ok(last)
    }

    /// Runs `tokens` layer-major: every token goes through slot `l` before
    /// slot `l + 1`, so a layer's weights are swept over the whole prompt once
    /// instead of once per 16-token group.
    ///
    /// The mixer still walks 16-token groups in token order (its GDP scan and
    /// KV writes are sequential state), while the FFN half - where the routed
    /// experts dominate the weight traffic - runs `width` tokens per call.
    /// Per-token arithmetic is the group path's: the same batch functions on
    /// the same per-token inputs.
    fn run_layer_major(
        &self,
        st: &mut NemoState,
        tokens: &[u32],
        all_hidden: &mut Option<&mut Vec<f32>>,
        width: usize,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let n = tokens.len();
        let base = st.pos;
        let mut wides: Vec<WideResidual> = Vec::with_capacity(n);
        crate::core::stage("glue.init", || -> Result<()> {
            for (i, &tok) in tokens.iter().enumerate() {
                ensure!(
                    (tok as usize) < cfg.vocab,
                    "nemochonk: token {tok} is outside the vocabulary of {}",
                    cfg.vocab
                );
                ensure!(
                    base + i < cfg.max_pos,
                    "nemochonk: position {} is beyond max_position_embeddings {}",
                    base + i,
                    cfg.max_pos
                );
                let emb = &self.embed[tok as usize * cfg.dim..(tok as usize + 1) * cfg.dim];
                let mut wide = WideResidual::new(cfg)?;
                init_streams(&mut wide, emb)?;
                wide.readout_logit.clone_from(&self.wide_readout);
                wides.push(wide);
            }
            Ok(())
        })?;

        for (slot, block) in self.blocks.iter().enumerate() {
            let NemoState { blocks, pos, .. } = st;
            let bs = &mut blocks[slot];
            // Mixer: 16-token groups in token order; the batch state is a scan.
            let mut g0 = 0;
            while g0 < n {
                let len = (n - g0).min(GROUP_TOKENS);
                *pos = base + g0;
                let group = &mut wides[g0..g0 + len];
                match (&block.mixer, len) {
                    (Some(Mixer::Gdp(w)), 4) => run_gdp_group::<4>(cfg, block, w, bs, group)?,
                    (Some(Mixer::Gdp(w)), 8) => run_gdp_group::<8>(cfg, block, w, bs, group)?,
                    (Some(Mixer::Gdp(w)), 16) => run_gdp_group::<16>(cfg, block, w, bs, group)?,
                    (Some(Mixer::Attn { w, indexer }), 4) => {
                        run_attn_group::<4>(cfg, block, w, indexer.as_ref(), bs, group, base + g0)?
                    }
                    (Some(Mixer::Attn { w, indexer }), 8) => {
                        run_attn_group::<8>(cfg, block, w, indexer.as_ref(), bs, group, base + g0)?
                    }
                    (Some(Mixer::Attn { w, indexer }), 16) => {
                        run_attn_group::<16>(cfg, block, w, indexer.as_ref(), bs, group, base + g0)?
                    }
                    _ => {
                        for (i, wide) in group.iter_mut().enumerate() {
                            run_mixer(cfg, block, bs, wide, base + g0 + i, slot)?;
                        }
                    }
                }
                g0 += len;
            }
            *pos = base + n;

            // FFN: the whole prompt (in `width` blocks) before the next layer.
            let mut g0 = 0;
            while g0 < n {
                let len = (n - g0).min(width);
                let group = &mut wides[g0..g0 + len];
                run_ffn_pass(cfg, block, bs, group, slot)?;
                g0 += len;
            }
        }

        st.pos = base + n;
        let mut last = vec![0.0f32; cfg.dim];
        for wide in &wides {
            last = wide.readout()?;
            if let Some(all) = all_hidden.as_deref_mut() {
                all.extend_from_slice(&last);
            }
        }
        st.wide = wides.pop().expect("a prompt has at least one token");
        Ok(last)
    }

    /// Whether the checkpoint carries a usable MTP head.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some() && self.cfg.mtp_depth > 0
    }

    /// A fresh MTP drafting state at the checkpoint's depth, capped at
    /// `max_depth`; `None` without MTP weights or with a zero depth.
    pub fn mtp_state(&self, max_depth: usize) -> Option<MtpState> {
        let w = self.mtp.as_ref()?;
        let depth = self.cfg.mtp_depth.min(max_depth);
        if depth == 0 {
            return None;
        }
        let mut cfg = self.cfg.clone();
        cfg.mtp_depth = depth;
        Some(MtpState::new(cfg, Arc::clone(w)))
    }

    /// Prefills `prompt` in chunks of `chunk`, filling the MTP caches for every
    /// position but the last, and returns the last hidden state and its logits.
    ///
    /// The MTP entry at position `q` pairs the main hidden at `q` with the
    /// token at `q + 1`, so the last prompt token's entry is left to the first
    /// draft (the anchor after this is `prompt.len() - 1`).
    pub fn prefill_spec(
        &mut self,
        st: &mut NemoState,
        mtp: &mut MtpState,
        prompt: &[u32],
        chunk: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(
            !prompt.is_empty(),
            "nemochonk: speculative prefill needs at least one token"
        );
        let dim = self.cfg.dim;
        let mut carry: Option<Vec<f32>> = None;
        for part in prompt.chunks(chunk.max(1)) {
            let rows = self.forward_hidden_all(st, part)?;
            if let Some(prev) = carry.take() {
                mtp.catch_up(&prev, &part[..1])?;
            }
            if part.len() > 1 {
                mtp.catch_up(&rows[..(part.len() - 1) * dim], &part[1..])?;
            }
            carry = Some(rows[(part.len() - 1) * dim..].to_vec());
        }
        let hidden = carry.expect("non-empty prompt");
        let logits = self.logits(&hidden)?;
        Ok((hidden, logits))
    }
}

/// The assembled decoder with one decode state: the [`SpecTarget`] the MTP
/// speculative loop (`super::mtp::spec_greedy`) drafts against.
///
/// A rewind restores a snapshot and replays the tokens after it, so the KV and
/// indexer caches, the GDP recurrence and convolution history and the
/// wide-residual streams end up exactly as in a decode that never fed the
/// dropped tokens. The snapshot is refreshed at the start of every verify; a
/// rewind before it replays the whole timeline from position 0.
pub struct NemoSpec<'a> {
    model: &'a mut NemoModel,
    state: NemoState,
    hidden: Vec<f32>,
    /// Every token fed on the current timeline, from position 0.
    history: Vec<u32>,
    /// `(position, state, hidden)` snapshot for cheap recent rewinds.
    baseline: Option<(usize, NemoState, Vec<f32>)>,
}

impl<'a> NemoSpec<'a> {
    /// Wraps `model` and the state after prefill of `history` (`state.pos ==
    /// history.len()`), with the hidden state of the last fed position.
    pub fn new(
        model: &'a mut NemoModel,
        state: NemoState,
        hidden: Vec<f32>,
        history: &[u32],
    ) -> Result<Self> {
        ensure!(
            state.pos == history.len(),
            "nemochonk spec: the state is at position {} but the history has {} tokens",
            state.pos,
            history.len()
        );
        if state.pos > 0 {
            ensure!(
                hidden.len() == model.cfg.dim,
                "nemochonk spec: hidden has {} values, expected {}",
                hidden.len(),
                model.cfg.dim
            );
        }
        Ok(Self {
            model,
            state,
            hidden,
            history: history.to_vec(),
            baseline: None,
        })
    }
}

impl SpecTarget for NemoSpec<'_> {
    fn pos(&self) -> usize {
        self.state.pos
    }

    fn hidden(&self) -> &[f32] {
        &self.hidden
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<Verify> {
        let dim = self.model.cfg.dim;
        self.baseline = Some((self.state.pos, self.state.clone(), self.hidden.clone()));
        let mut greedy = Vec::with_capacity(tokens.len());
        let mut hidden = Vec::with_capacity(tokens.len() * dim);
        for &tok in tokens {
            let h = self.model.forward_hidden(&mut self.state, &[tok])?;
            let logits = self.model.logits(&h)?;
            // The sampler's greedy rule, so a speculative decode emits exactly
            // the plain greedy tokens (ties keep the last maximum).
            greedy.push(crate::vec::backend().argmax(&logits) as u32);
            hidden.extend_from_slice(&h);
            self.hidden = h;
            self.history.push(tok);
        }
        Ok(Verify { greedy, hidden })
    }

    fn rewind(&mut self, pos: usize) -> Result<()> {
        ensure!(
            pos <= self.state.pos,
            "nemochonk spec: cannot rewind from {} to {pos}",
            self.state.pos
        );
        if pos == self.state.pos {
            self.baseline = Some((pos, self.state.clone(), self.hidden.clone()));
            return Ok(());
        }
        let cfg = self.model.cfg.clone();
        let base = self
            .baseline
            .as_ref()
            .filter(|(bp, ..)| *bp <= pos)
            .map(|(bp, state, hidden)| (*bp, state.clone(), hidden.clone()));
        let replay = match base {
            Some((bp, state, hidden)) => {
                self.state = state;
                self.hidden = hidden;
                self.history[bp..pos].to_vec()
            }
            None => {
                self.state = NemoState::new(&cfg)?;
                self.hidden = Vec::new();
                self.history[..pos].to_vec()
            }
        };
        for tok in replay {
            self.hidden = self.model.forward_hidden(&mut self.state, &[tok])?;
        }
        ensure!(
            self.state.pos == pos,
            "nemochonk spec: replay reached {} instead of {pos}",
            self.state.pos
        );
        self.history.truncate(pos);
        // Leave the caches a decode at `pos` would have: no stale tail from
        // the dropped tokens.
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let block_pos = self.state.pos;
        for block in &mut self.state.blocks {
            block.attn.kv.truncate(block.attn.pos * 2 * kv_dim);
            block.indexer_keys.truncate(block_pos * cfg.dsa_head_dim);
        }
        self.baseline = Some((pos, self.state.clone(), self.hidden.clone()));
        Ok(())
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
    run_mixer(cfg, block, bs, wide, pos, slot)?;
    run_ffn(cfg, block, bs, wide, slot)
}

/// The mixer half of [`run_block`].
fn run_mixer(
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
                        let key = crate::core::stage("indexer.key", || iw.key(cfg, &xn))?;
                        bs.indexer_keys.truncate(pos * n);
                        bs.indexer_keys.extend_from_slice(&key);
                        let mut sel = vec![0u32; cfg.dsa_topk];
                        let count = crate::core::stage("indexer.select", || {
                            indexer::select(cfg, iw, &xn, &bs.indexer_keys, pos, &mut sel)
                        })?;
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
    Ok(())
}

/// The FFN half of [`run_block`].
fn run_ffn(
    cfg: &NemoConfig,
    block: &Block,
    _bs: &mut super::state::BlockState,
    wide: &mut WideResidual,
    slot: usize,
) -> Result<()> {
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

/// The mixer half of [`run_group`] for `T` tokens of one GDP slot: the
/// projections are shared across tokens, the recurrence runs in token order.
fn run_gdp_group<const T: usize>(
    cfg: &NemoConfig,
    block: &Block,
    w: &GdpW,
    bs: &mut super::state::BlockState,
    wides: &mut [WideResidual],
) -> Result<()> {
    debug_assert_eq!(wides.len(), T);
    let mut xs: Vec<Vec<f32>> = vec![vec![0.0f32; cfg.dim]; T];
    read_norm_group(
        &block.mixer_conn,
        &block.mixer_norm,
        cfg.norm_eps,
        wides,
        &mut xs,
    );
    let refs: [&[f32]; T] = std::array::from_fn(|t| xs[t].as_slice());
    let ys = gdp::forward_batch::<T>(cfg, w, &refs, &mut bs.gdp)?;
    write_group(&block.mixer_conn, wides, &ys);
    Ok(())
}

/// The per-token read + RMSNorm glue between two GEMMs, one pool dispatch over
/// the token block: every token's chain is independent and keeps its order.
fn read_norm_group(
    conn: &Connection,
    norm: &[f32],
    eps: f32,
    wides: &mut [WideResidual],
    xs: &mut [Vec<f32>],
) {
    crate::core::stage("glue.read_norm", || {
        let mut jobs: Vec<(&mut WideResidual, &mut [f32])> = wides
            .iter_mut()
            .zip(xs.iter_mut().map(|x| x.as_mut_slice()))
            .collect();
        crate::core::for_each_row_mut(&mut jobs, |_, (wide, x)| {
            wide.read_logit.clone_from(&conn.read);
            let h = wide.read().expect("validated wide residual");
            x.copy_from_slice(&rms_norm(&h, norm, eps).expect("validated norm"));
        });
    });
}

/// The per-token wide-residual write of a sublayer output.
fn write_group(conn: &Connection, wides: &mut [WideResidual], ys: &[Vec<f32>]) {
    crate::core::stage("glue.write", || {
        let mut jobs: Vec<(&mut WideResidual, &[f32])> = wides
            .iter_mut()
            .zip(ys.iter().map(|y| y.as_slice()))
            .collect();
        crate::core::for_each_row_mut(&mut jobs, |_, (wide, y)| {
            wide.write_logit.clone_from(&conn.write);
            wide.retention_logit.clone_from(&conn.retention);
            wide.write(y).expect("validated wide residual");
        });
    });
}

/// The mixer half of [`run_group`] for `T` tokens of one attention slot: the
/// indexer keys are appended in token order, the projections are shared.
#[allow(clippy::too_many_arguments)]
fn run_attn_group<const T: usize>(
    cfg: &NemoConfig,
    block: &Block,
    w: &AttnW,
    indexer: Option<&IndexerW>,
    bs: &mut super::state::BlockState,
    wides: &mut [WideResidual],
    base: usize,
) -> Result<()> {
    debug_assert_eq!(wides.len(), T);
    let mut xs: Vec<Vec<f32>> = Vec::with_capacity(T);
    for wide in wides.iter_mut() {
        wide.read_logit.clone_from(&block.mixer_conn.read);
        let h = wide.read()?;
        xs.push(rms_norm(&h, &block.mixer_norm, cfg.norm_eps)?);
    }
    let mut sels: Vec<Option<Vec<u32>>> = Vec::with_capacity(T);
    match indexer {
        Some(iw) => {
            let n = cfg.dsa_head_dim;
            let xrefs: [&[f32]; T] = std::array::from_fn(|t| xs[t].as_slice());
            let mut keys: Vec<Vec<f32>> = vec![vec![0.0f32; n]; T];
            indexer::keys_batch::<T>(cfg, iw, &xrefs, &mut keys)?;
            for (t, key) in keys.iter().enumerate() {
                let pos = base + t;
                bs.indexer_keys.truncate(pos * n);
                bs.indexer_keys.extend_from_slice(key);
            }
            // Each token's selection reads only its own causal prefix, which
            // is complete once every key of the group is appended.
            let mut sel: Vec<Vec<u32>> = (0..T)
                .map(|t| vec![0u32; cfg.dsa_topk.min(base + t + 1)])
                .collect();
            crate::core::stage("indexer.select", || {
                crate::core::for_each_row_mut(&mut sel, |t, out| {
                    let _ = indexer::select(cfg, iw, &xs[t], &bs.indexer_keys, base + t, out)
                        .expect("validated indexer shapes");
                });
            });
            sels.extend(sel.into_iter().map(Some));
        }
        None => sels.extend((0..T).map(|_| None)),
    }
    let sel_refs: [Option<&[u32]>; T] = std::array::from_fn(|t| sels[t].as_deref());
    let refs: [&[f32]; T] = std::array::from_fn(|t| xs[t].as_slice());
    let ys = attention::forward_batch::<T>(cfg, w, &refs, &mut bs.attn, base, &sel_refs)?;
    write_group(&block.mixer_conn, wides, &ys);
    Ok(())
}

/// The FFN half of [`run_group`] for `T` tokens: the projections read each
/// weight row once for all tokens, each token's chain is unchanged.
fn run_ffn_group<const T: usize>(
    cfg: &NemoConfig,
    block: &Block,
    wides: &mut [WideResidual],
) -> Result<()> {
    debug_assert_eq!(wides.len(), T);
    match &block.ffn {
        Some(Ffn::Dense(w)) => {
            let mut xs: Vec<Vec<f32>> = Vec::with_capacity(T);
            for wide in wides.iter_mut() {
                wide.read_logit.clone_from(&block.ffn_conn.read);
                let h = wide.read()?;
                xs.push(rms_norm(&h, &block.ffn_norm, cfg.norm_eps)?);
            }
            let refs: [&[f32]; T] = std::array::from_fn(|t| xs[t].as_slice());
            let ys = ffn::forward_batch::<T>(cfg, w, &refs)?;
            write_group(&block.ffn_conn, wides, &ys);
            Ok(())
        }
        Some(Ffn::Moe(w)) => {
            let mut routeds: Vec<Vec<f32>> = vec![vec![0.0f32; cfg.dim]; T];
            let mut shareds: Vec<Vec<f32>> = vec![vec![0.0f32; cfg.dim]; T];
            crate::core::stage("glue.moe_in", || {
                let mut jobs: Vec<(&mut WideResidual, &mut [f32], &mut [f32])> = wides
                    .iter_mut()
                    .zip(routeds.iter_mut().map(|x| x.as_mut_slice()))
                    .zip(shareds.iter_mut().map(|x| x.as_mut_slice()))
                    .map(|((wide, r), s)| (wide, r, s))
                    .collect();
                crate::core::for_each_row_mut(&mut jobs, |_, (wide, routed, shared)| {
                    wide.read_logit.clone_from(&block.ffn_conn.read);
                    let h = wide.read().expect("validated wide residual");
                    let streams = wide.streams.concat();
                    routed.copy_from_slice(
                        &w.shortcut_input(cfg, &streams).expect("validated shortcut"),
                    );
                    shared.copy_from_slice(
                        &rms_norm(&h, &block.ffn_norm, cfg.norm_eps).expect("validated norm"),
                    );
                });
            });
            let rrefs: [&[f32]; T] = std::array::from_fn(|t| routeds[t].as_slice());
            let srefs: [&[f32]; T] = std::array::from_fn(|t| shareds[t].as_slice());
            let ys = moe::forward_split_batch::<T>(cfg, w, &rrefs, &srefs)?;
            write_group(&block.ffn_conn, wides, &ys);
            Ok(())
        }
        None => Ok(()),
    }
}

/// FFN half of the layer-major pass over one token block; blocks without a
/// monomorphized width fall back to the per-token path.
fn run_ffn_pass(
    cfg: &NemoConfig,
    block: &Block,
    bs: &mut super::state::BlockState,
    wides: &mut [WideResidual],
    slot: usize,
) -> Result<()> {
    match wides.len() {
        4 => run_ffn_group::<4>(cfg, block, wides),
        8 => run_ffn_group::<8>(cfg, block, wides),
        16 => run_ffn_group::<16>(cfg, block, wides),
        32 => run_ffn_group::<32>(cfg, block, wides),
        64 => run_ffn_group::<64>(cfg, block, wides),
        128 => run_ffn_group::<128>(cfg, block, wides),
        256 => run_ffn_group::<256>(cfg, block, wides),
        512 => run_ffn_group::<512>(cfg, block, wides),
        _ => {
            for wide in wides.iter_mut() {
                run_ffn(cfg, block, bs, wide, slot)?;
            }
            Ok(())
        }
    }
}

/// Layer-major FFN width from `NEMO_LAYER_MAJOR` (tokens per FFN call).
/// Unset or 0 keeps the group-major order.
pub(crate) fn layer_major_width() -> Option<usize> {
    static WIDTH: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *WIDTH.get_or_init(|| {
        std::env::var("NEMO_LAYER_MAJOR")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
    })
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
    crate::core::stage("glue.norm", || rms_norm_inner(x, w, eps))
}

fn rms_norm_inner(x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>> {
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

/// Four independent [`dot`] chains interleaved against one activation.
#[inline]
fn dot4(w: &[f32], cols: usize, x: &[f32]) -> [f32; 4] {
    let (w0, w1, w2, w3) = (
        &w[..cols],
        &w[cols..2 * cols],
        &w[2 * cols..3 * cols],
        &w[3 * cols..4 * cols],
    );
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (j, &xj) in x.iter().enumerate() {
        a0 += w0[j] * xj;
        a1 += w1[j] * xj;
        a2 += w2[j] * xj;
        a3 += w3[j] * xj;
    }
    [a0, a1, a2, a3]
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
        wide_streams: c.residual.wide_residual.num_residuals,
        wide_retention: c.residual.wide_residual.retention.init,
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
        block.ffn = Some(Ffn::Moe(load_moe(reader, cfg, &p, true)?));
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
        wq: AttnProj::F32(load("wq", q, cfg.dim)?),
        wk: AttnProj::F32(load("wk", kv, cfg.dim)?),
        wv: AttnProj::F32(load("wv", kv, cfg.dim)?),
        wo: AttnProj::F32(load("wo", cfg.dim, q)?),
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
        wq: Proj::F32(Rows4::from_rows(
            qw,
            d,
            f32_tensor(reader, &format!("{p}attention.wq.weight"), qw * d)?,
        )),
        wk: Proj::F32(Rows4::from_rows(
            kw,
            d,
            f32_tensor(reader, &format!("{p}attention.wk.weight"), kw * d)?,
        )),
        wv: Proj::F32(Rows4::from_rows(
            vw,
            d,
            f32_tensor(reader, &format!("{p}attention.wv.weight"), vw * d)?,
        )),
        conv_q: f32_tensor(reader, &format!("{p}attention.q_conv1d.weight"), qw * k)?,
        conv_k: f32_tensor(reader, &format!("{p}attention.k_conv1d.weight"), kw * k)?,
        conv_v: f32_tensor(reader, &format!("{p}attention.v_conv1d.weight"), vw * k)?,
        w_decay: f32_tensor(reader, &format!("{p}attention.w_decay.weight"), nh * d)?,
        a_log: f32_tensor(reader, &format!("{p}attention.decay.A_log"), nh)?,
        dt_bias: f32_tensor(reader, &format!("{p}attention.decay.dt_bias"), nh)?,
        w_beta: f32_tensor(reader, &format!("{p}attention.w_beta.weight"), hh * nh * d)?,
        o_norm: f32_tensor(reader, &format!("{p}attention.o_norm.weight"), ow)?,
        wo_gate: Proj::F32(Rows4::from_rows(
            ow,
            d,
            f32_tensor(reader, &format!("{p}attention.wo_gate.weight"), ow * d)?,
        )),
        wo: Proj::F32(Rows4::from_rows(
            d,
            ow,
            f32_tensor(reader, &format!("{p}attention.wo.weight"), d * ow)?,
        )),
    })
}

fn load_moe(
    reader: &ShardedSafeTensors,
    cfg: &NemoConfig,
    p: &str,
    shortcut_reader: bool,
) -> Result<MoeW> {
    let n = cfg.n_experts;
    let hidden = cfg.expert_hidden;
    let latent = cfg.expert_latent;
    let d = cfg.dim;

    let mut experts = Vec::with_capacity(n);
    for e in 0..n {
        let ep = format!("{p}experts.{e}.");
        experts.push(ExpertW {
            w1: u8_tensor(reader, &format!("{ep}w1.weight"), hidden * latent / 2)?,
            s1: u8_tensor(
                reader,
                &format!("{ep}w1.weight_scale"),
                hidden * latent / 32,
            )?,
            w2: u8_tensor(reader, &format!("{ep}w2.weight"), latent * hidden / 2)?,
            s2: u8_tensor(
                reader,
                &format!("{ep}w2.weight_scale"),
                latent * hidden / 32,
            )?,
        });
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
        shared_w1: Fp8Proj::f32(
            bf16_tensor(reader, &format!("{p}shared_experts.w1.weight"), hidden * d)?,
            f32_tensor(
                reader,
                &format!("{p}shared_experts.w1.qscale_weight"),
                hidden * (d / fp8::BLOCK),
            )?,
        ),
        shared_w2: Fp8Proj::f32(
            bf16_tensor(reader, &format!("{p}shared_experts.w2.weight"), d * hidden)?,
            f32_tensor(
                reader,
                &format!("{p}shared_experts.w2.qscale_weight"),
                d * (hidden / fp8::BLOCK),
            )?,
        ),
        shortcut_pre_norm: f32_tensor(reader, &format!("{p}shortcut_moe_pre_norm.weight"), d)?,
        shortcut_reader: if shortcut_reader {
            f32_tensor(
                reader,
                &format!("{p}shortcut_moe_reader.read_logit"),
                cfg.wide_streams,
            )?
        } else {
            // The MTP block has no wide residual, so no shortcut reader.
            Vec::new()
        },
    })
}

/// Loads the MTP head (C7's `MtpW`): the global norms and `mtp_linear`, the one
/// reused DSA+MoE block at `mtp_layers.0`, and the model's own embedding and
/// output tables (shared, never copied).
fn load_mtp(
    reader: &ShardedSafeTensors,
    cfg: &NemoConfig,
    params: &NemoChonkConfig,
    embed: &Arc<Vec<f32>>,
    head: &Arc<Vec<f32>>,
) -> Result<Option<Arc<MtpW>>> {
    if params.mtp.n_layers == 0 {
        return Ok(None);
    }
    ensure!(
        params.mtp.n_layers == 1,
        "nemochonk: mtp.n_layers is {}, but the MTP head is one reused layer",
        params.mtp.n_layers
    );
    let d = cfg.dim;
    let p = "mtp_layers.0.";
    Ok(Some(Arc::new(MtpW {
        norm_e: f32_tensor(reader, "mtp_norm_e.weight", d)?,
        norm_h: f32_tensor(reader, "mtp_norm_h.weight", d)?,
        linear: bf16_tensor(reader, "mtp_linear.weight", d * 2 * d)?,
        linear_qscale: f32_tensor(reader, "mtp_linear.qscale_weight", d * (2 * d / fp8::BLOCK))?,
        norm: f32_tensor(reader, "mtp_norm.weight", d)?,
        attn_norm: f32_tensor(reader, &format!("{p}attention_norm.weight"), d)?,
        attn: load_attn(reader, cfg, p, true)?,
        indexer: load_indexer(reader, cfg, p)?,
        ffn_norm: f32_tensor(reader, &format!("{p}ffn_norm.weight"), d)?,
        moe: load_moe(reader, cfg, p, false)?,
        embed: Arc::clone(embed),
        head: Arc::clone(head),
    })))
}

fn load_dense_ffn(reader: &ShardedSafeTensors, cfg: &NemoConfig, p: &str) -> Result<FfnW> {
    let (d, h) = (cfg.dim, cfg.ffn_hidden);
    Ok(FfnW {
        w1: Fp8Proj::f32(
            bf16_tensor(reader, &format!("{p}ffn.ffn.w1.weight"), h * d)?,
            f32_tensor(
                reader,
                &format!("{p}ffn.ffn.w1.qscale_weight"),
                h * (d / fp8::BLOCK),
            )?,
        ),
        w2: Fp8Proj::f32(
            bf16_tensor(reader, &format!("{p}ffn.ffn.w2.weight"), d * h)?,
            f32_tensor(
                reader,
                &format!("{p}ffn.ffn.w2.qscale_weight"),
                d * (h / fp8::BLOCK),
            )?,
        ),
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
        "max_position_embeddings": 64,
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
            "n_layers": 1, "depth": 3, "norm_strategy": "megatron", "is_moe": true,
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
        connections: bool,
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
        if connections {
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
        }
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

    fn push_moe(
        entries: &mut Vec<Entry>,
        p: &str,
        cfg: &NemoConfig,
        rng: &mut Lcg,
        connections: bool,
        shortcut_reader: bool,
    ) {
        let d = cfg.dim;
        entries.push(norm_entry(format!("{p}ffn_norm.weight"), d, rng));
        if connections {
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
        }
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
        if shortcut_reader {
            entries.push(f32_entry(
                format!("{p}shortcut_moe_reader.read_logit"),
                cfg.wide_streams,
                rng,
            ));
        }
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
                    push_attn_common(&mut entries, &p, &cfg, &mut rng, MixerKind::Gdp, true);
                    push_gdp(&mut entries, &p, &cfg, &mut rng);
                }
                Some(MixerKind::Dsa) => {
                    push_attn_common(&mut entries, &p, &cfg, &mut rng, MixerKind::Dsa, true);
                    push_indexer(&mut entries, &p, &cfg, &mut rng);
                }
                None => {}
            }
            match spec.ffn {
                Some(FfnKind::Moe) => push_moe(&mut entries, &p, &cfg, &mut rng, true, true),
                Some(FfnKind::Dense) => push_dense(&mut entries, &p, &cfg, &mut rng),
                None => {}
            }
        }

        // The MTP head: global norms and `mtp_linear`, then the one reused
        // DSA+MoE block (no wide residual: no connection tensors, no shortcut
        // reader).
        let d = cfg.dim;
        entries.push(norm_entry("mtp_norm.weight", d, &mut rng));
        entries.push(norm_entry("mtp_norm_e.weight", d, &mut rng));
        entries.push(norm_entry("mtp_norm_h.weight", d, &mut rng));
        entries.push(bf16_entry("mtp_linear.weight", d * 2 * d, &mut rng));
        entries.push(qscale_entry(
            "mtp_linear.qscale_weight",
            d * (2 * d / fp8::BLOCK),
            &mut rng,
        ));
        let p = "mtp_layers.0.";
        push_attn_common(&mut entries, p, &cfg, &mut rng, MixerKind::Dsa, false);
        push_indexer(&mut entries, p, &cfg, &mut rng);
        push_moe(&mut entries, p, &cfg, &mut rng, false, false);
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

    fn assert_state_eq(got: &NemoState, want: &NemoState) {
        assert_eq!(got.pos, want.pos, "position");
        assert_eq!(got.blocks.len(), want.blocks.len(), "slots");
        for (i, (g, w)) in got.blocks.iter().zip(&want.blocks).enumerate() {
            assert_eq!(g.attn.pos, w.attn.pos, "slot {i} attention position");
            assert_eq!(g.attn.kv, w.attn.kv, "slot {i} KV cache");
            assert_eq!(g.indexer_keys, w.indexer_keys, "slot {i} indexer keys");
            assert_eq!(g.gdp.ssm, w.gdp.ssm, "slot {i} GDP recurrence");
            assert_eq!(g.gdp.conv, w.gdp.conv, "slot {i} GDP convolution");
        }
        assert_eq!(got.wide.streams, want.wide.streams, "wide streams");
        assert_eq!(got.wide.read_logit, want.wide.read_logit);
        assert_eq!(got.wide.write_logit, want.wide.write_logit);
        assert_eq!(got.wide.retention_logit, want.wide.retention_logit);
        assert_eq!(got.wide.readout_logit, want.wide.readout_logit);
        assert_eq!(got.wide.max_forget, want.wide.max_forget);
    }

    /// Plain greedy decode from the pending token `first`.
    fn plain_greedy(model: &mut NemoModel, st: &mut NemoState, first: u32, n: usize) -> Vec<u32> {
        let mut out = vec![first];
        let mut tok = first;
        while out.len() < n {
            let logits = model.forward(st, &[tok]).unwrap();
            tok = crate::vec::backend().argmax(&logits) as u32;
            out.push(tok);
        }
        out
    }

    /// One speculative greedy run at `depth` over the tiny checkpoint.
    fn spec_greedy_run(model: &mut NemoModel, prompt: &[u32], depth: usize, n: usize) -> Vec<u32> {
        let cfg = model.cfg.clone();
        let mut st = NemoState::new(&cfg).unwrap();
        let mut mtp = if depth == 0 {
            let mut zero = cfg.clone();
            zero.mtp_depth = 0;
            MtpState::new(zero, Arc::clone(model.mtp.as_ref().unwrap()))
        } else {
            model.mtp_state(depth).unwrap()
        };
        let (hidden, logits) = model.prefill_spec(&mut st, &mut mtp, prompt, 2).unwrap();
        let first = crate::vec::backend().argmax(&logits) as u32;
        let mut spec = NemoSpec::new(model, st, hidden, prompt).unwrap();
        crate::nemochonk::mtp::spec_greedy(&mut spec, &mut mtp, first, n).unwrap()
    }

    #[test]
    fn mtp_head_loads_and_shares_the_tables() {
        let (_dir, model) = load_tiny();
        assert!(model.has_mtp());
        let w = model.mtp.as_ref().unwrap();
        assert_eq!(w.embed.as_slice(), model.embed.as_slice());
        assert_eq!(w.head.as_slice(), model.head.as_slice());
        assert_eq!(w.linear.len(), model.cfg.dim * 2 * model.cfg.dim);
        assert!(w.moe.shortcut_reader.is_empty());
        assert!(w.moe.gate.len() == model.cfg.n_experts * model.cfg.dim);
        let st = model.mtp_state(3).unwrap();
        assert_eq!(st.pos, 0);
        assert!(model.mtp_state(0).is_none());
    }

    #[test]
    fn checkpoint_without_mtp_loads_none() {
        let dir = TempDir::new("no-mtp");
        let (_, entries) = tiny_fixture();
        let mut params: serde_json::Value = serde_json::from_str(TINY_PARAMS).unwrap();
        params["mtp"]["n_layers"] = serde_json::json!(0);
        let entries: Vec<Entry> = entries
            .into_iter()
            .filter(|e| !e.0.starts_with("mtp"))
            .collect();
        write_checkpoint(dir.path(), &params.to_string(), entries);
        let model = NemoModel::load(dir.path()).unwrap();
        assert!(!model.has_mtp());
        assert!(model.mtp.is_none());
    }

    #[test]
    fn speculative_greedy_equals_plain_greedy_at_depth_0_1_3() {
        let (_dir, mut model) = load_tiny();
        let prompt = tokens();
        let n = 8;

        let mut st = NemoState::new(&model.cfg).unwrap();
        let mut logits = Vec::new();
        for chunk in prompt.chunks(2) {
            logits = model.forward(&mut st, chunk).unwrap();
        }
        let first = crate::vec::backend().argmax(&logits) as u32;
        let want = plain_greedy(&mut model, &mut st, first, n);

        for depth in [0usize, 1, 3] {
            let got = spec_greedy_run(&mut model, &prompt, depth, n);
            assert_eq!(got, want, "depth {depth}");
        }
    }

    #[test]
    fn rewind_restores_the_state_exactly() {
        let (_dir, mut model) = load_tiny();
        let cfg = model.cfg.clone();
        let prompt = tokens();
        let mut st = NemoState::new(&cfg).unwrap();
        let mut mtp = model.mtp_state(3).unwrap();
        let (hidden, _) = model.prefill_spec(&mut st, &mut mtp, &prompt, 2).unwrap();
        let mut spec = NemoSpec::new(&mut model, st, hidden, &prompt).unwrap();

        let p = spec.pos();
        let before = spec.state.clone();
        let v = spec.verify(&[6, 2, 9]).unwrap();
        assert_eq!(spec.pos(), p + 3);

        // Inside the verified window, the hidden state is the verified row.
        spec.rewind(p + 1).unwrap();
        assert_eq!(spec.pos(), p + 1);
        assert_eq!(spec.hidden, v.hidden[..cfg.dim]);

        // Back to the window start: bit-identical to the snapshot.
        spec.rewind(p).unwrap();
        assert_state_eq(&spec.state, &before);

        // Before every baseline: the whole timeline is replayed from zero.
        spec.rewind(0).unwrap();
        assert_eq!(spec.pos(), 0);
        assert!(
            spec.state
                .blocks
                .iter()
                .all(|b| b.attn.kv.is_empty() && b.indexer_keys.is_empty())
        );
    }

    #[test]
    fn rejected_draft_rewinds_to_the_committed_state() {
        let (_dir, mut model) = load_tiny();
        let cfg = model.cfg.clone();
        let dim = cfg.dim;
        let prompt = tokens();
        let mut st = NemoState::new(&cfg).unwrap();
        let mut mtp = model.mtp_state(3).unwrap();
        let (hidden, _) = model.prefill_spec(&mut st, &mut mtp, &prompt, 2).unwrap();
        let mut spec = NemoSpec::new(&mut model, st, hidden, &prompt).unwrap();

        // Find a pending token whose first cycle rejects a draft.
        let mut found = None;
        for cand in 0..cfg.vocab as u32 {
            let p = spec.pos();
            let before_state = spec.state.clone();
            let before_hidden = spec.hidden.clone();
            let cycle = crate::nemochonk::mtp::spec_cycle(&mut spec, &mut mtp, cand).unwrap();
            if cycle.accepted < cycle.drafted {
                found = Some((cand, cycle, before_state, before_hidden));
                break;
            }
            spec.rewind(p).unwrap();
            mtp.rewind(p - 1).unwrap();
        }
        let (pending, cycle, before_state, before_hidden) =
            found.expect("no pending token rejected a draft");

        // The committed sequence: the pending token plus the accepted drafts.
        let committed: Vec<u32> = std::iter::once(pending)
            .chain(cycle.tokens[1..cycle.tokens.len() - 1].iter().copied())
            .collect();
        assert!(cycle.accepted < cycle.drafted);

        // The target state equals a decode that never fed the rejected tail.
        let NemoSpec {
            state: got_state,
            hidden: got_hidden,
            ..
        } = spec;
        let mut want_state = before_state;
        let mut want_hidden = before_hidden;
        for &t in &committed {
            want_hidden = model.forward_hidden(&mut want_state, &[t]).unwrap();
        }
        assert_state_eq(&got_state, &want_state);
        assert_eq!(got_hidden, want_hidden);

        // And the MTP caches equal a fresh catch-up over the true positions.
        let seq: Vec<u32> = prompt.iter().chain(&committed).copied().collect();
        let mut fresh_state = NemoState::new(&cfg).unwrap();
        let rows = model.forward_hidden_all(&mut fresh_state, &seq).unwrap();
        let mut fresh_mtp = model.mtp_state(3).unwrap();
        fresh_mtp
            .catch_up(&rows[..(seq.len() - 1) * dim], &seq[1..])
            .unwrap();
        assert_eq!(fresh_mtp.pos, mtp.pos);
        assert_eq!(fresh_mtp.cached_kv(), mtp.cached_kv());
        assert_eq!(fresh_mtp.cached_indexer_keys(), mtp.cached_indexer_keys());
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

    /// Real-checkpoint smoke test (the L1 "runs" claim): ignored because it
    /// needs the ~59 GiB NemoChonk weights, which are not part of the test setup.
    ///
    /// `NEMOCHONK_DIR=<checkpoint> cargo test --release nemochonk_runs_on_the_real_checkpoint -- --ignored --nocapture`
    #[test]
    #[ignore = "needs the real NemoChonk checkpoint in NEMOCHONK_DIR"]
    fn nemochonk_runs_on_the_real_checkpoint() {
        let Ok(dir) = std::env::var("NEMOCHONK_DIR") else {
            eprintln!("NEMOCHONK_DIR is unset; skipping the real-checkpoint test");
            return;
        };
        let started = std::time::Instant::now();
        let mut model = NemoModel::load(Path::new(&dir)).expect("load the real checkpoint");
        let loaded = started.elapsed();
        let cfg = model.cfg.clone();

        // Short: a few ids that exist in the real vocabulary, a handful of
        // token passes. No timing is claimed beyond what is printed.
        let tokens = [1u32, 2, 3];
        let mut st = NemoState::new(&cfg).unwrap();
        let forward = std::time::Instant::now();
        let logits = model.forward(&mut st, &tokens).unwrap();
        let forward_time = forward.elapsed();
        assert_eq!(logits.len(), cfg.vocab, "logits shape");
        assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
        let lo = logits.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let top = crate::vec::backend().argmax(&logits);
        eprintln!(
            "real checkpoint: loaded in {:.1}s; {} tokens in {:.1}s; \
             logits [{}] min {lo:.4} max {hi:.4} top-1 {top} ({:.4})",
            loaded.as_secs_f64(),
            tokens.len(),
            forward_time.as_secs_f64(),
            cfg.vocab,
            logits[top],
        );

        // Determinism: a fresh run on the same tokens gives the same logits.
        let mut st = NemoState::new(&cfg).unwrap();
        let again = model.forward(&mut st, &tokens).unwrap();
        assert_eq!(logits, again, "two runs differ");

        // Prefill == per-token, bit exact.
        let mut st = NemoState::new(&cfg).unwrap();
        let mut step = Vec::new();
        for &tok in &tokens {
            step = model.forward(&mut st, &[tok]).unwrap();
        }
        assert_eq!(st.pos, tokens.len());
        assert_eq!(logits, step, "prefill and per-token logits differ");
        eprintln!("real checkpoint: deterministic and prefill == per-token (bit exact)");
    }
}

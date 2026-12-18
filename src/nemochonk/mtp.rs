//! MTP head (C7 owner): one MoE layer, depth 3, Megatron norms, `mtp_linear`
//! (`eh_proj`), `mtp_norm{,_e,_h}` and its own DSA indexer (no sharing).
//!
//! The numeric contract is `docs/kernel-specs.md` §7.8 (reading Q11 of
//! `docs/nemochonk-oracle.md`):
//!
//! 1. `z = mtp_linear([mtp_norm_e(embed(tok)); mtp_norm_h(h)])`, the embedded
//!    token first (the concatenation order is a reading);
//! 2. the MTP block runs like a decoder layer with a plain residual (no wide
//!    residual, no connection tensors, §7.9): norm, DSA attention with its own
//!    KV and indexer caches, norm, MoE;
//! 3. `z = mtp_norm(z)` and `draft = argmax(output_head(z))`; the draft becomes
//!    the next token and `z` the next hidden, `cfg.mtp_depth` times.
//!
//! The norms are RMSNorm at `cfg.norm_eps` (the model's norm; "Megatron norm"
//! names their placement, not a different kind).
//!
//! The correctness contract is not a tolerance: a greedy decode driven by
//! these drafts must emit exactly the plain greedy tokens (§7.8), which is what
//! [`spec_greedy`] does over any [`SpecTarget`].
//!
//! The shared embedding and output head are the main model's `tok_embeddings`
//! and untied `output` tables. The frozen `draft(&mut self, h, next_tok)`
//! signature has no model argument, so [`MtpW`] carries them and the assembly
//! (C8) hands in the same tables it uses for its own head.

use std::sync::Arc;

use anyhow::{Result, anyhow, ensure};

use super::attention::{self, AttnW};
use super::indexer::{self, IndexerW};
use super::moe::{self, MoeW};
use super::{NemoConfig, fp8};

/// MTP head weights.
///
/// Every matrix is row-major `[rows, cols]` with `out = W x`. Checkpoint
/// encodings are kept as stored: BF16 bits plus UE8M0 block scales for
/// `mtp_linear`, effective f32 elsewhere.
#[derive(Debug, Default)]
pub struct MtpW {
    /// `mtp_norm_e`: RMSNorm over the embedded token `[dim]`.
    pub norm_e: Vec<f32>,
    /// `mtp_norm_h`: RMSNorm over the main hidden state `[dim]`.
    pub norm_h: Vec<f32>,
    /// `mtp_linear` (`eh_proj`) BF16 bits `[dim, 2 * dim]`.
    pub linear: Vec<u16>,
    /// `mtp_linear` UE8M0 block scales `[dim, 2 * dim / 32]`.
    pub linear_qscale: Vec<f32>,
    /// `mtp_norm`: RMSNorm after the MTP block `[dim]`.
    pub norm: Vec<f32>,
    /// Attention pre-norm of the MTP block `[dim]`.
    pub attn_norm: Vec<f32>,
    /// The MTP block's DSA attention.
    pub attn: AttnW,
    /// The MTP block's own DSA indexer (no sharing with the main layers).
    pub indexer: IndexerW,
    /// MoE pre-norm of the MTP block `[dim]`.
    pub ffn_norm: Vec<f32>,
    /// The MTP block's MoE.
    pub moe: MoeW,
    /// Shared token embedding `[vocab, dim]` (`tok_embeddings`), the same
    /// table the assembled model stores (an `Arc`, never a copy).
    pub embed: Arc<Vec<f32>>,
    /// Shared output head `[vocab, dim]` (the untied `output`), shared the
    /// same way.
    pub head: Arc<Vec<f32>>,
}

/// MTP decode state: the block's own caches plus the draft anchor.
#[derive(Debug, Default)]
pub struct MtpState {
    /// Position the drafts are anchored at: the next MTP cache position to
    /// write, which is the main model position of the hidden state minus one.
    pub pos: usize,
    cfg: NemoConfig,
    w: Option<Arc<MtpW>>,
    /// The MTP block's own attention KV cache.
    kv: attention::AttnState,
    /// The MTP block's own indexer key cache, `[pos, dsa_head_dim]`.
    idx_k: Vec<f32>,
}

impl MtpState {
    /// A state for `cfg` with the MTP weights attached.
    pub fn new(cfg: NemoConfig, w: Arc<MtpW>) -> Self {
        Self {
            pos: 0,
            cfg,
            w: Some(w),
            kv: attention::AttnState::default(),
            idx_k: Vec::new(),
        }
    }

    /// The cached MTP KV values (tests compare a rewound cache exactly).
    #[cfg(test)]
    pub(crate) fn cached_kv(&self) -> &[f32] {
        &self.kv.kv
    }

    /// The cached MTP indexer keys.
    #[cfg(test)]
    pub(crate) fn cached_indexer_keys(&self) -> &[f32] {
        &self.idx_k
    }

    fn weights(&self) -> Result<Arc<MtpW>> {
        self.w
            .clone()
            .ok_or_else(|| anyhow!("nemochonk MTP: weights are not attached"))
    }

    /// Anchors the next draft at `pos`: the MTP caches must already hold
    /// exactly `pos` positions.
    pub fn set_pos(&mut self, pos: usize) -> Result<()> {
        ensure!(
            pos == self.kv.pos,
            "nemochonk MTP: anchor {pos} does not match the cache position {}",
            self.kv.pos
        );
        self.pos = pos;
        Ok(())
    }

    /// Drops every MTP cache entry after `pos`: the KV tail is stale as in
    /// [`attention::AttnState`], the indexer rows are truncated.
    pub fn rewind(&mut self, pos: usize) -> Result<()> {
        ensure!(
            pos <= self.kv.pos,
            "nemochonk MTP: cannot rewind from {} to {pos}",
            self.kv.pos
        );
        let rows = pos
            .checked_mul(self.cfg.dsa_head_dim)
            .ok_or_else(|| anyhow!("nemochonk MTP: rewind position overflows"))?;
        ensure!(
            self.idx_k.len() >= rows,
            "nemochonk MTP: indexer cache has {} values, needs {rows} for position {pos}",
            self.idx_k.len()
        );
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        self.kv.kv.truncate(pos * 2 * kv_dim);
        self.kv.pos = pos;
        self.pos = pos;
        self.idx_k.truncate(rows);
        Ok(())
    }

    /// Drafts up to `cfg.mtp_depth` tokens from hidden state `h` and the next token.
    ///
    /// The first draft runs the MTP block at `self.pos` and every following one
    /// one position later, so the caches advance by the number of drafts.
    pub fn draft(&mut self, h: &[f32], next_tok: u32) -> Result<Vec<u32>> {
        let w = self.weights()?;
        let dim = self.cfg.dim;
        ensure!(
            h.len() == dim,
            "nemochonk MTP: hidden has {} values, expected {dim}",
            h.len()
        );
        ensure!(
            (next_tok as usize) < self.cfg.vocab,
            "nemochonk MTP: token {next_tok} is outside the vocabulary {}",
            self.cfg.vocab
        );
        if self.cfg.mtp_depth == 0 {
            return Ok(Vec::new());
        }
        check_weights(&self.cfg, &w)?;
        ensure!(
            self.pos == self.kv.pos,
            "nemochonk MTP: position {} does not match the cache position {}",
            self.pos,
            self.kv.pos
        );

        let mut out = Vec::with_capacity(self.cfg.mtp_depth);
        let mut cur = h.to_vec();
        let mut tok = next_tok;
        let mut logits = vec![0.0f32; self.cfg.vocab];
        for _ in 0..self.cfg.mtp_depth {
            let z = self.step(&w, &cur, tok, true)?;
            let z = rms_norm(&z, &w.norm, self.cfg.norm_eps)?;
            matvec(w.head.as_slice(), dim, &z, &mut logits);
            tok = argmax(&logits)?;
            out.push(tok);
            cur = z;
        }
        Ok(out)
    }

    /// Writes the MTP block's KV and indexer entries for committed positions
    /// without drafting: `hidden[i]` is the main hidden at `self.pos + i` and
    /// `next_toks[i]` the token at `self.pos + i + 1`.
    ///
    /// This is the catch-up after a verified speculative window: accepted
    /// positions must be cached from the true hidden states, not from the
    /// drafts that were chained on predicted ones. The block output is
    /// discarded, so the MoE does not run.
    pub fn catch_up(&mut self, hidden: &[f32], next_toks: &[u32]) -> Result<()> {
        let w = self.weights()?;
        let dim = self.cfg.dim;
        ensure!(
            hidden.len() == next_toks.len() * dim,
            "nemochonk MTP: catch-up has {} hidden values for {} tokens of width {dim}",
            hidden.len(),
            next_toks.len()
        );
        if next_toks.is_empty() {
            return Ok(());
        }
        check_weights(&self.cfg, &w)?;
        for (i, &tok) in next_toks.iter().enumerate() {
            self.step(&w, &hidden[i * dim..(i + 1) * dim], tok, false)?;
        }
        Ok(())
    }

    /// One MTP block step at `self.pos`: `mtp_linear` over the normed concat,
    /// then DSA attention and (optionally) the MoE, each on a plain residual.
    /// Returns the block output before `mtp_norm`.
    fn step(&mut self, w: &MtpW, h: &[f32], tok: u32, with_moe: bool) -> Result<Vec<f32>> {
        let dim = self.cfg.dim;
        ensure!(
            h.len() == dim,
            "nemochonk MTP: hidden has {} values, expected {dim}",
            h.len()
        );
        ensure!(
            (tok as usize) < self.cfg.vocab,
            "nemochonk MTP: token {tok} is outside the vocabulary {}",
            self.cfg.vocab
        );
        ensure!(
            self.pos == self.kv.pos,
            "nemochonk MTP: position {} does not match the cache position {}",
            self.pos,
            self.kv.pos
        );
        let pos = self.pos;
        let eps = self.cfg.norm_eps;

        let e = rms_norm(&w.embed[tok as usize * dim..][..dim], &w.norm_e, eps)?;
        let hn = rms_norm(h, &w.norm_h, eps)?;
        let mut cat = Vec::with_capacity(2 * dim);
        cat.extend_from_slice(&e);
        cat.extend_from_slice(&hn);
        let mut z = vec![0.0f32; dim];
        fp8::block_matvec(&w.linear, &w.linear_qscale, dim, 2 * dim, &cat, &mut z)?;

        let xn = rms_norm(&z, &w.attn_norm, eps)?;
        let key = w.indexer.key(&self.cfg, &xn)?;
        self.idx_k.extend_from_slice(&key);
        let mut sel = vec![0u32; self.cfg.dsa_topk];
        let count = indexer::select(&self.cfg, &w.indexer, &xn, &self.idx_k, pos, &mut sel)?;
        let attn = attention::forward(
            &self.cfg,
            &w.attn,
            &xn,
            &mut self.kv,
            pos,
            Some(&sel[..count]),
        )?;
        for (a, b) in z.iter_mut().zip(&attn) {
            *a += b;
        }

        if with_moe {
            let mn = rms_norm(&z, &w.ffn_norm, eps)?;
            let y = moe::forward(&self.cfg, &w.moe, &mn)?;
            for (a, b) in z.iter_mut().zip(&y) {
                *a += b;
            }
        }
        self.pos = self.kv.pos;
        Ok(z)
    }
}

/// What the speculative decode loop needs from the decoder it drafts for.
///
/// Implemented by the assembled model (C8) and, in the tests here, by a tiny
/// deterministic decoder. Every method must be exact: the loop's guarantee
/// (speculative greedy == plain greedy) relies on `verify` returning the
/// greedy tokens a plain decode would and on `rewind` restoring the state
/// bit-for-bit.
pub trait SpecTarget {
    /// Number of tokens already fed.
    ///
    /// A speculative caller can feed past what it emits: [`spec_greedy`] cuts
    /// the last cycle at `n`, leaving the target one verify batch ahead of the
    /// returned tokens. Reusing the target after such a cut requires
    /// [`Self::rewind`] to the emitted prefix first.
    fn pos(&self) -> usize;

    /// Hidden state at the last fed position (`[dim]`).
    fn hidden(&self) -> &[f32];

    /// Feeds `tokens` at consecutive positions, returning for each the greedy
    /// next token and the hidden state after it.
    fn verify(&mut self, tokens: &[u32]) -> Result<Verify>;

    /// Drops all state after `pos`: KV, indexer cache, GDP recurrence, conv
    /// history and wide-residual streams must be bit-identical to the state a
    /// decode reaching `pos` without the dropped tokens would have.
    fn rewind(&mut self, pos: usize) -> Result<()>;
}

/// One verification pass: per fed position, the greedy next token and the
/// hidden state after it (`[dim]` each, row-major).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Verify {
    /// Greedy token after each fed position.
    pub greedy: Vec<u32>,
    /// Hidden state after each fed position, `[rows, dim]`.
    pub hidden: Vec<f32>,
}

/// One greedy speculative cycle.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Cycle {
    /// Emitted tokens in order: the pending token, the accepted drafts, and
    /// the target's token at the first mismatch (the next pending, not fed).
    pub tokens: Vec<u32>,
    /// Drafts accepted this cycle.
    pub accepted: usize,
    /// Drafts made this cycle (`cfg.mtp_depth`).
    pub drafted: usize,
}

/// Drafts from `pending` and verifies against `target`: one speculative cycle.
///
/// The MTP state must be anchored at `target.pos() - 1`; filling the MTP
/// caches for a prompt is the assembly's prefill job. On return both states sit
/// at the committed end: the target has fed every emitted token but the last,
/// and the MTP anchor is `target.pos() - 1` again.
pub fn spec_cycle<T: SpecTarget>(
    target: &mut T,
    mtp: &mut MtpState,
    pending: u32,
) -> Result<Cycle> {
    let p = target.pos();
    let drafts = if mtp.cfg.mtp_depth == 0 {
        Vec::new()
    } else {
        ensure!(
            p > 0,
            "nemochonk MTP: speculative decode needs one fed position to draft from"
        );
        mtp.set_pos(p - 1)?;
        mtp.draft(target.hidden(), pending)?
    };
    let k = drafts.len();

    let mut batch = Vec::with_capacity(k + 1);
    batch.push(pending);
    batch.extend_from_slice(&drafts);
    let v = target.verify(&batch)?;
    let dim = target.hidden().len();
    ensure!(
        v.greedy.len() == batch.len() && v.hidden.len() == batch.len() * dim,
        "nemochonk MTP: verifier returned {} tokens and {} hidden values for {} positions of width {dim}",
        v.greedy.len(),
        v.hidden.len(),
        batch.len()
    );

    let mut accepted = 0;
    while accepted < k && v.greedy[accepted] == drafts[accepted] {
        accepted += 1;
    }

    if k > 0 {
        // The chained drafts cached predicted hidden states: keep only the
        // entries that the verify pass made true, rewritten from its hidden.
        mtp.rewind(p)?;
        if accepted > 0 {
            mtp.catch_up(&v.hidden[..accepted * dim], &drafts[..accepted])?;
        }
    }
    if accepted < k {
        target.rewind(p + accepted + 1)?;
    }

    let mut tokens = Vec::with_capacity(accepted + 2);
    tokens.push(pending);
    tokens.extend_from_slice(&drafts[..accepted]);
    tokens.push(v.greedy[accepted]);
    Ok(Cycle {
        tokens,
        accepted,
        drafted: k,
    })
}

/// Greedy speculative decoding of `n` tokens: emits `first` (the pending token,
/// already sampled but not fed) and then the verified tokens.
///
/// By construction the result is exactly the plain greedy sequence; the MTP
/// only changes how many target passes it takes to get there.
///
/// When `n` cuts a cycle, the target has already verified the rest of that
/// batch, so it is fed past the returned tokens: only a caller that stops here
/// (the CLI) may ignore that. See [`SpecTarget::pos`].
pub fn spec_greedy<T: SpecTarget>(
    target: &mut T,
    mtp: &mut MtpState,
    first: u32,
    n: usize,
) -> Result<Vec<u32>> {
    let mut out = Vec::with_capacity(n);
    let mut pending = first;
    while out.len() < n {
        let cycle = spec_cycle(target, mtp, pending)?;
        let last = cycle.tokens.len() - 1;
        pending = cycle.tokens[last];
        for &tok in &cycle.tokens[..last] {
            if out.len() < n {
                out.push(tok);
            }
        }
    }
    Ok(out)
}

/// Validates every MTP tensor against the geometry in `cfg`.
fn check_weights(cfg: &NemoConfig, w: &MtpW) -> Result<()> {
    let dim = cfg.dim;
    ensure!(
        dim > 0 && cfg.vocab > 0,
        "nemochonk MTP: weights need a non-zero dim and vocabulary"
    );
    expect_len("mtp_norm_e", w.norm_e.len(), dim)?;
    expect_len("mtp_norm_h", w.norm_h.len(), dim)?;
    expect_len("mtp_linear", w.linear.len(), dim * 2 * dim)?;
    expect_len(
        "mtp_linear qscale",
        w.linear_qscale.len(),
        dim * (2 * dim / fp8::BLOCK),
    )?;
    expect_len("mtp_norm", w.norm.len(), dim)?;
    expect_len("attention norm", w.attn_norm.len(), dim)?;
    expect_len("MoE norm", w.ffn_norm.len(), dim)?;
    expect_len("shared embedding", w.embed.len(), cfg.vocab * dim)?;
    expect_len("output head", w.head.len(), cfg.vocab * dim)
}

fn expect_len(name: &str, got: usize, want: usize) -> Result<()> {
    ensure!(
        got == want,
        "nemochonk MTP: {name} has {got} values, expected {want}"
    );
    Ok(())
}

/// RMSNorm at `eps`, ascending accumulation.
fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    ensure!(
        x.len() == weight.len(),
        "nemochonk MTP: norm has {} weights for {} values",
        weight.len(),
        x.len()
    );
    ensure!(!x.is_empty(), "nemochonk MTP: norm of an empty vector");
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    Ok(x.iter().zip(weight).map(|(&v, &w)| v * scale * w).collect())
}

/// Row-major `[rows, cols]` times `x`; one f32 accumulator per row, ascending `j`.
fn matvec(w: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), out.len() * cols);
    debug_assert_eq!(x.len(), cols);
    for (r, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (w, x) in w[r * cols..(r + 1) * cols].iter().zip(x) {
            acc += w * x;
        }
        *o = acc;
    }
}

/// Index of the largest value; ties keep the lower index. NaN is an error, not
/// a silent last place.
fn argmax(x: &[f32]) -> Result<u32> {
    ensure!(!x.is_empty(), "nemochonk MTP: argmax of an empty vector");
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        ensure!(
            v.is_finite(),
            "nemochonk MTP: logit {v} at {i} is not finite"
        );
        if v > x[best] {
            best = i;
        }
    }
    Ok(best as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::attention::AttnProj;
    use crate::nemochonk::ffn::Fp8Proj;
    use crate::nemochonk::moe::{ExpertW, TOPK};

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

        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32() * scale).collect()
        }

        fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| self.next_u32() as u8).collect()
        }

        /// A modest E8M0 exponent, so scales stay near 1.
        fn scale_byte(&mut self) -> u8 {
            124 + (self.next_u32() % 8) as u8
        }
    }

    /// Round to nearest even, for BF16 weight fixtures.
    fn to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    /// Small but non-degenerate: width 32, 2 q heads of 8, 2 indexer heads of
    /// 4, top-3, 12 experts, vocabulary 16.
    fn tiny_cfg(depth: usize) -> NemoConfig {
        NemoConfig {
            dim: 32,
            vocab: 16,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 8,
            rope_theta: 1e4,
            norm_eps: 1e-5,
            n_experts: 12,
            experts_per_tok: TOPK,
            expert_hidden: 32,
            expert_latent: 32,
            n_shared_experts: 1,
            routed_scale: 3.16,
            dsa_topk: 3,
            dsa_heads: 2,
            dsa_head_dim: 4,
            wide_streams: 3,
            mtp_depth: depth,
            ..NemoConfig::default()
        }
    }

    fn random_attn(cfg: &NemoConfig, rng: &mut Lcg) -> AttnW {
        let q = cfg.n_heads * cfg.head_dim;
        let kv = cfg.n_kv_heads * cfg.head_dim;
        AttnW {
            wq: AttnProj::F32(rng.vec(q * cfg.dim, 0.3)),
            wk: AttnProj::F32(rng.vec(kv * cfg.dim, 0.3)),
            wv: AttnProj::F32(rng.vec(kv * cfg.dim, 0.3)),
            wo: AttnProj::F32(rng.vec(cfg.dim * q, 0.3)),
        }
    }

    fn random_indexer(cfg: &NemoConfig, rng: &mut Lcg) -> IndexerW {
        let (dim, h, n) = (cfg.dim, cfg.dsa_heads, cfg.dsa_head_dim);
        IndexerW {
            wq_b: (0..h * n * dim).map(|_| to_bf16(rng.f32() * 0.3)).collect(),
            wq_b_qscale: (0..h * n * (dim / fp8::BLOCK))
                .map(|i| 2f32.powi(-((i % 3) as i32)))
                .collect(),
            wk: rng.vec(n * dim, 0.3),
            weights_proj: rng.vec(h * dim, 0.3),
            q_norm: (0..dim).map(|_| 1.0 + 0.1 * rng.f32()).collect(),
            q_norm_bias: rng.vec(dim, 0.1),
            k_norm: (0..n).map(|_| 1.0 + 0.1 * rng.f32()).collect(),
            k_norm_bias: rng.vec(n, 0.1),
        }
    }

    fn random_moe(cfg: &NemoConfig, rng: &mut Lcg) -> MoeW {
        let (dim, n, hidden, latent) =
            (cfg.dim, cfg.n_experts, cfg.expert_hidden, cfg.expert_latent);
        let experts = (0..n)
            .map(|_| ExpertW {
                w1: rng.bytes(hidden * latent / 2),
                s1: (0..hidden * latent / 32)
                    .map(|_| rng.scale_byte())
                    .collect(),
                w2: rng.bytes(latent * hidden / 2),
                s2: (0..latent * hidden / 32)
                    .map(|_| rng.scale_byte())
                    .collect(),
            })
            .collect();
        MoeW {
            gate: rng.vec(n * dim, 0.3),
            router_biases: rng.vec(n, 0.1),
            down: rng.vec(latent * dim, 0.3),
            routed_norm: (0..latent).map(|_| 1.0 + 0.1 * rng.f32()).collect(),
            up: rng.vec(dim * latent, 0.3),
            experts,
            shared_w1: Fp8Proj::f32(
                (0..hidden * dim)
                    .map(|_| to_bf16(rng.f32() * 0.3))
                    .collect(),
                (0..hidden * (dim / fp8::BLOCK))
                    .map(|i| 2f32.powi(-((i % 3) as i32)))
                    .collect(),
            ),
            shared_w2: Fp8Proj::f32(
                (0..dim * hidden)
                    .map(|_| to_bf16(rng.f32() * 0.3))
                    .collect(),
                (0..dim * (hidden / fp8::BLOCK))
                    .map(|i| 2f32.powi(-((i % 3) as i32)))
                    .collect(),
            ),
            shortcut_pre_norm: vec![1.0; dim],
            shortcut_reader: vec![0.0; cfg.wide_streams],
        }
    }

    /// A valid random MTP head, including the shared embedding and head tables.
    fn random_mtp(cfg: &NemoConfig, seed: u64) -> MtpW {
        let mut rng = Lcg::new(seed);
        let dim = cfg.dim;
        MtpW {
            norm_e: (0..dim).map(|_| 1.0 + 0.1 * rng.f32()).collect(),
            norm_h: (0..dim).map(|_| 1.0 + 0.1 * rng.f32()).collect(),
            linear: (0..dim * 2 * dim)
                .map(|_| to_bf16(rng.f32() * 0.3))
                .collect(),
            linear_qscale: (0..dim * (2 * dim / fp8::BLOCK))
                .map(|i| 2f32.powi(-((i % 3) as i32)))
                .collect(),
            norm: (0..dim).map(|_| 1.0 + 0.1 * rng.f32()).collect(),
            attn_norm: (0..dim).map(|_| 1.0 + 0.1 * rng.f32()).collect(),
            attn: random_attn(cfg, &mut rng),
            indexer: random_indexer(cfg, &mut rng),
            ffn_norm: (0..dim).map(|_| 1.0 + 0.1 * rng.f32()).collect(),
            moe: random_moe(cfg, &mut rng),
            embed: Arc::new(rng.vec(cfg.vocab * dim, 0.5)),
            head: Arc::new(rng.vec(cfg.vocab * dim, 0.5)),
        }
    }

    fn hidden(cfg: &NemoConfig, seed: u64) -> Vec<f32> {
        Lcg::new(seed).vec(cfg.dim, 0.5)
    }

    /// MTP head with attention and MoE zeroed: the block output is exactly
    /// `mtp_linear` over the normed concat.
    fn head_only_mtp(cfg: &NemoConfig, seed: u64) -> MtpW {
        let mut w = random_mtp(cfg, seed);
        let (dim, q) = (cfg.dim, cfg.n_heads * cfg.head_dim);
        let kv = cfg.n_kv_heads * cfg.head_dim;
        w.attn = AttnW {
            wq: AttnProj::F32(vec![0.0; q * dim]),
            wk: AttnProj::F32(vec![0.0; kv * dim]),
            wv: AttnProj::F32(vec![0.0; kv * dim]),
            wo: AttnProj::F32(vec![0.0; dim * q]),
        };
        w.indexer = IndexerW {
            wq_b: vec![0; cfg.dsa_heads * cfg.dsa_head_dim * dim],
            wq_b_qscale: vec![1.0; cfg.dsa_heads * cfg.dsa_head_dim * (dim / fp8::BLOCK)],
            wk: vec![0.0; cfg.dsa_head_dim * dim],
            weights_proj: vec![0.0; cfg.dsa_heads * dim],
            q_norm: vec![1.0; dim],
            q_norm_bias: vec![0.0; dim],
            k_norm: vec![1.0; cfg.dsa_head_dim],
            k_norm_bias: vec![0.0; cfg.dsa_head_dim],
        };
        w.moe = MoeW {
            gate: vec![0.0; cfg.n_experts * dim],
            router_biases: vec![0.0; cfg.n_experts],
            down: vec![0.0; cfg.expert_latent * dim],
            routed_norm: vec![1.0; cfg.expert_latent],
            up: vec![0.0; dim * cfg.expert_latent],
            experts: (0..cfg.n_experts)
                .map(|_| ExpertW {
                    w1: vec![0; cfg.expert_hidden * cfg.expert_latent / 2],
                    s1: vec![127; cfg.expert_hidden * cfg.expert_latent / 32],
                    w2: vec![0; cfg.expert_latent * cfg.expert_hidden / 2],
                    s2: vec![127; cfg.expert_latent * cfg.expert_hidden / 32],
                })
                .collect(),
            shared_w1: Fp8Proj::f32(
                vec![0; cfg.expert_hidden * dim],
                vec![1.0; cfg.expert_hidden * (dim / fp8::BLOCK)],
            ),
            shared_w2: Fp8Proj::f32(
                vec![0; dim * cfg.expert_hidden],
                vec![1.0; dim * (cfg.expert_hidden / fp8::BLOCK)],
            ),
            shortcut_pre_norm: vec![1.0; dim],
            shortcut_reader: vec![0.0; cfg.wide_streams],
        };
        w
    }

    /// f64 reference of one head-only MTP step: both norms, the concat in the
    /// given order, `mtp_linear` with its block scales, `mtp_norm`, head argmax.
    fn head_reference(cfg: &NemoConfig, w: &MtpW, h: &[f32], tok: u32, token_first: bool) -> u32 {
        let dim = cfg.dim;
        let eps = f64::from(cfg.norm_eps);
        let f = |v: f32| f64::from(v);
        let rms = |x: &[f64], g: &[f32]| -> Vec<f64> {
            let ss: f64 = x.iter().map(|v| v * v).sum();
            let scale = 1.0 / (ss / x.len() as f64 + eps).sqrt();
            x.iter().zip(g).map(|(v, g)| v * scale * f(*g)).collect()
        };
        let e: Vec<f64> = rms(
            &w.embed[tok as usize * dim..][..dim]
                .iter()
                .map(|&v| f(v))
                .collect::<Vec<_>>(),
            &w.norm_e,
        );
        let hh: Vec<f64> = rms(&h.iter().map(|&v| f(v)).collect::<Vec<_>>(), &w.norm_h);
        let cat: Vec<f64> = if token_first {
            e.iter().chain(&hh).copied().collect()
        } else {
            hh.iter().chain(&e).copied().collect()
        };
        let nb = 2 * dim / fp8::BLOCK;
        let z: Vec<f64> = (0..dim)
            .map(|r| {
                (0..2 * dim)
                    .map(|j| {
                        f(fp8::bf16_to_f32(w.linear[r * 2 * dim + j]))
                            * f(w.linear_qscale[r * nb + j / fp8::BLOCK])
                            * cat[j]
                    })
                    .sum()
            })
            .collect();
        let z = rms(&z, &w.norm);
        let logits: Vec<f64> = (0..cfg.vocab)
            .map(|r| (0..dim).map(|j| f(w.head[r * dim + j]) * z[j]).sum())
            .collect();
        let mut best = 0;
        for i in 1..cfg.vocab {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        best as u32
    }

    /// A tiny deterministic autoregressive decoder for the speculative loop:
    /// one linear-vector recurrence with an embedding table and a head.
    #[derive(Clone)]
    struct TinyTarget {
        dim: usize,
        vocab: usize,
        embed: Vec<f32>,
        mix: Vec<f32>,
        head: Vec<f32>,
        state: Vec<f32>,
        hist: Vec<Vec<f32>>,
        /// When set, every greedy token is this one (an exactly predictable
        /// or exactly unpredictable target).
        forced: Option<u32>,
        /// When set, the greedy token at fed position `p` is `cycle[p % len]`.
        forced_cycle: Option<Vec<u32>>,
    }

    impl TinyTarget {
        fn new(dim: usize, vocab: usize, seed: u64) -> Self {
            let mut rng = Lcg::new(seed);
            Self {
                dim,
                vocab,
                embed: rng.vec(vocab * dim, 0.5),
                mix: rng.vec(dim * dim, 0.3),
                head: rng.vec(vocab * dim, 0.5),
                state: vec![0.0; dim],
                hist: Vec::new(),
                forced: None,
                forced_cycle: None,
            }
        }

        fn logits(&self, h: &[f32]) -> Vec<f32> {
            (0..self.vocab)
                .map(|r| {
                    let mut acc = 0.0f32;
                    for (w, x) in self.head[r * self.dim..(r + 1) * self.dim].iter().zip(h) {
                        acc += w * x;
                    }
                    acc
                })
                .collect()
        }

        fn feed(&mut self, tok: u32) -> Vec<f32> {
            let mut x = self.state.clone();
            for (v, &e) in x
                .iter_mut()
                .zip(&self.embed[tok as usize * self.dim..][..self.dim])
            {
                *v += e;
            }
            let mut h = x.clone();
            for r in 0..self.dim {
                let mut acc = 0.0f32;
                for j in 0..self.dim {
                    acc += self.mix[r * self.dim + j] * x[j];
                }
                h[r] += acc;
            }
            self.state = h.clone();
            self.hist.push(h.clone());
            h
        }
    }

    impl SpecTarget for TinyTarget {
        fn pos(&self) -> usize {
            self.hist.len()
        }

        fn hidden(&self) -> &[f32] {
            &self.state
        }

        fn verify(&mut self, tokens: &[u32]) -> Result<Verify> {
            let mut greedy = Vec::with_capacity(tokens.len());
            let mut hidden = Vec::with_capacity(tokens.len() * self.dim);
            for &t in tokens {
                let p = self.hist.len();
                let h = self.feed(t);
                greedy.push(match (&self.forced_cycle, self.forced) {
                    (Some(cycle), _) => cycle[p % cycle.len()],
                    (None, Some(t)) => t,
                    (None, None) => argmax(&self.logits(&h))?,
                });
                hidden.extend_from_slice(&h);
            }
            Ok(Verify { greedy, hidden })
        }

        fn rewind(&mut self, pos: usize) -> Result<()> {
            ensure!(pos <= self.hist.len(), "tiny target cannot rewind forward");
            self.hist.truncate(pos);
            self.state = if pos == 0 {
                vec![0.0; self.dim]
            } else {
                self.hist[pos - 1].clone()
            };
            Ok(())
        }
    }

    /// Plain greedy decode of `n` tokens from the pending token `first`: the
    /// reference the speculative path must match exactly.
    fn plain_greedy(t: &mut TinyTarget, first: u32, n: usize) -> Vec<u32> {
        let mut out = vec![first];
        let mut pending = first;
        while out.len() < n {
            let v = t.verify(&[pending]).unwrap();
            pending = v.greedy[0];
            out.push(pending);
        }
        out
    }

    #[test]
    fn draft_is_deterministic_and_depth_limited() {
        let cfg = tiny_cfg(3);
        let w = Arc::new(random_mtp(&cfg, 1));
        let h = hidden(&cfg, 2);

        let mut st = MtpState::new(cfg.clone(), w.clone());
        let first = st.draft(&h, 5).unwrap();
        assert_eq!(first.len(), cfg.mtp_depth);
        assert_eq!(st.pos, cfg.mtp_depth);
        // The same call from the same state repeats exactly.
        st.rewind(0).unwrap();
        assert_eq!(st.draft(&h, 5).unwrap(), first);
        // And a fresh state agrees.
        let mut fresh = MtpState::new(cfg.clone(), w.clone());
        assert_eq!(fresh.draft(&h, 5).unwrap(), first);

        let mut one = MtpState::new(tiny_cfg(1), w.clone());
        assert_eq!(one.draft(&h, 5).unwrap().len(), 1);
        assert_eq!(one.pos, 1);

        let mut zero = MtpState::new(tiny_cfg(0), w);
        assert!(zero.draft(&h, 5).unwrap().is_empty());
        assert_eq!(zero.pos, 0);
        assert!(zero.kv.kv.is_empty() && zero.idx_k.is_empty());
    }

    #[test]
    fn draft_head_matches_f64_reference() {
        let cfg = tiny_cfg(1);
        let mut raw = head_only_mtp(&cfg, 3);
        // The head reads z directly, so the argmax is as sensitive to the
        // concat order as z itself.
        let mut head = vec![0.0; cfg.vocab * cfg.dim];
        for r in 0..cfg.vocab {
            head[r * cfg.dim + r] = 1.0;
        }
        raw.head = Arc::new(head);
        let w = Arc::new(raw);
        let h = hidden(&cfg, 4);
        let tok = 7;

        let mut st = MtpState::new(cfg.clone(), w.clone());
        let mut differing = 0;
        for tok in 0..cfg.vocab as u32 {
            for seed in [4u64, 5, 6] {
                let h = hidden(&cfg, seed);
                st.rewind(0).unwrap();
                let got = st.draft(&h, tok).unwrap();
                assert_eq!(got, [head_reference(&cfg, &w, &h, tok, true)]);
                // The concat order is a reading: hidden-first must not be
                // indistinguishable from it on the whole fixture.
                if got[0] != head_reference(&cfg, &w, &h, tok, false) {
                    differing += 1;
                }
            }
        }
        assert!(differing > 0, "the concat order is indistinguishable here");
    }

    #[test]
    fn speculative_greedy_equals_plain_greedy() {
        for depth in [0usize, 1, 3] {
            let cfg = tiny_cfg(depth);
            let mut mtp = MtpState::new(cfg.clone(), Arc::new(random_mtp(&cfg, 7)));
            let mut spec = TinyTarget::new(cfg.dim, cfg.vocab, 11);
            let mut plain = TinyTarget::new(cfg.dim, cfg.vocab, 11);
            // One fed position: the MTP anchors at 0.
            let first = spec.verify(&[3]).unwrap().greedy[0];
            plain.verify(&[3]).unwrap();

            let want = plain_greedy(&mut plain, first, 32);
            let got = spec_greedy(&mut spec, &mut mtp, first, 32).unwrap();
            assert_eq!(got, want, "depth {depth}");
        }
    }

    #[test]
    fn speculative_greedy_accepts_and_rejects() {
        let cfg = tiny_cfg(3);
        // A zero head drafts token 0 every time; the target alternates 0 and 1
        // by position, so some cycles accept and some reject a draft.
        let mut w = random_mtp(&cfg, 7);
        w.head = Arc::new(vec![0.0; cfg.vocab * cfg.dim]);
        let mut mtp = MtpState::new(cfg.clone(), Arc::new(w));
        let mut spec = TinyTarget::new(cfg.dim, cfg.vocab, 11);
        spec.forced_cycle = Some(vec![0, 1]);
        let mut plain = spec.clone();
        let first = spec.verify(&[3]).unwrap().greedy[0];
        plain.verify(&[3]).unwrap();
        let want = plain_greedy(&mut plain, first, 32);

        let mut got = Vec::new();
        let mut pending = first;
        let (mut accepted_total, mut rejected_cycles) = (0, 0);
        while got.len() < 32 {
            let cycle = spec_cycle(&mut spec, &mut mtp, pending).unwrap();
            accepted_total += cycle.accepted;
            if cycle.accepted < cycle.drafted {
                rejected_cycles += 1;
            }
            let last = cycle.tokens.len() - 1;
            pending = cycle.tokens[last];
            for &t in &cycle.tokens[..last] {
                if got.len() < 32 {
                    got.push(t);
                }
            }
        }
        assert_eq!(got, want);
        // Both paths must actually have run.
        assert!(accepted_total > 0, "no draft was ever accepted");
        assert!(rejected_cycles > 0, "no draft was ever rejected");
    }

    #[test]
    fn rejection_rewinds_the_target_and_the_draft_cache() {
        let cfg = tiny_cfg(3);
        // A zero head drafts token 0 every time; a target forced to 1 rejects
        // every draft.
        let mut w = random_mtp(&cfg, 3);
        w.head = Arc::new(vec![0.0; cfg.vocab * cfg.dim]);
        let w = Arc::new(w);
        let mut mtp = MtpState::new(cfg.clone(), w.clone());
        let mut t = TinyTarget::new(cfg.dim, cfg.vocab, 5);
        t.forced = Some(1);
        t.verify(&[4]).unwrap();
        let before = t.clone();
        let pending = 2;

        // The same weights and inputs with depth 1: the first draft entry.
        let mut one = MtpState::new(tiny_cfg(1), w);
        one.draft(before.hidden(), pending).unwrap();

        let cycle = spec_cycle(&mut t, &mut mtp, pending).unwrap();
        assert_eq!(cycle.drafted, 3);
        assert_eq!(cycle.accepted, 0);
        assert_eq!(cycle.tokens, [pending, 1]);

        // The target is exactly as if only the pending token had been fed.
        let mut reference = before.clone();
        reference.verify(&[pending]).unwrap();
        assert_eq!(t.state, reference.state);
        assert_eq!(t.hist, reference.hist);
        assert_eq!(t.pos(), reference.pos());

        // The MTP kept the one true entry and ignores the rejected tail.
        assert_eq!(mtp.pos, before.pos());
        assert_eq!(mtp.kv.pos, before.pos());
        let kv = 2 * cfg.n_kv_heads * cfg.head_dim;
        assert_eq!(mtp.idx_k.len(), cfg.dsa_head_dim);
        assert_eq!(mtp.kv.kv[..kv], one.kv.kv[..kv]);
        assert_eq!(mtp.idx_k, one.idx_k);
    }

    #[test]
    fn full_acceptance_catches_up_from_verified_hidden() {
        let cfg = tiny_cfg(3);
        // A zero head drafts token 0 every time; a target forced to 0 accepts
        // every draft.
        let mut w = random_mtp(&cfg, 3);
        w.head = Arc::new(vec![0.0; cfg.vocab * cfg.dim]);
        let w = Arc::new(w);
        let mut mtp = MtpState::new(cfg.clone(), w.clone());
        let mut t = TinyTarget::new(cfg.dim, cfg.vocab, 5);
        t.forced = Some(0);
        t.verify(&[4]).unwrap();
        let before = t.clone();
        let pending = 2;

        let cycle = spec_cycle(&mut t, &mut mtp, pending).unwrap();
        assert_eq!(cycle.drafted, 3);
        assert_eq!(cycle.accepted, 3);
        assert_eq!(cycle.tokens, [pending, 0, 0, 0, 0]);
        assert_eq!(t.pos(), before.pos() + 4);

        // Rewriting the committed entries from the verified hidden states is
        // exactly what a straight catch-up from the anchor produces.
        let mut reference = MtpState::new(cfg.clone(), w);
        let v = before.clone().verify(&[pending, 0, 0, 0]).unwrap();
        // Entry 0 pairs the pre-cycle hidden with the pending token; entries
        // 1..4 are the first three verified positions.
        let mut rows = before.hidden().to_vec();
        rows.extend_from_slice(&v.hidden[..3 * cfg.dim]);
        reference.catch_up(&rows, &[pending, 0, 0, 0]).unwrap();
        assert_eq!(reference.pos, mtp.pos);
        assert_eq!(reference.kv.kv, mtp.kv.kv);
        assert_eq!(reference.idx_k, mtp.idx_k);
    }

    #[test]
    fn rejects_bad_shapes_and_missing_weights() {
        let cfg = tiny_cfg(1);
        let h = hidden(&cfg, 6);
        // No weights attached.
        assert!(MtpState::default().draft(&[], 0).is_err());
        // Wrong hidden width and token id.
        let mut st = MtpState::new(cfg.clone(), Arc::new(random_mtp(&cfg, 1)));
        assert!(st.draft(&h[..cfg.dim - 1], 0).is_err());
        assert!(st.draft(&h, cfg.vocab as u32).is_err());
        // A head table that does not cover the vocabulary.
        let mut w = random_mtp(&cfg, 1);
        Arc::make_mut(&mut w.head).pop();
        let mut st = MtpState::new(cfg.clone(), Arc::new(w));
        assert!(st.draft(&h, 0).is_err());
        // Missing norm weights.
        let mut w = random_mtp(&cfg, 1);
        w.norm_e.pop();
        let mut st = MtpState::new(cfg.clone(), Arc::new(w));
        assert!(st.draft(&h, 0).is_err());
        // A `mtp_linear` scale that is not a power of two.
        let mut w = random_mtp(&cfg, 1);
        w.linear_qscale[0] = 3.0;
        let mut st = MtpState::new(cfg, Arc::new(w));
        assert!(st.draft(&h, 0).is_err());
        // Rewind past the cache and a forward anchor.
        let mut st = MtpState::new(tiny_cfg(1), Arc::new(random_mtp(&tiny_cfg(1), 1)));
        assert!(st.rewind(1).is_err());
        assert!(st.set_pos(1).is_err());
    }
}

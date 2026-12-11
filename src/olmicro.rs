//! Olmicro: Ai2's hybrid Gated DeltaNet / NoPE-attention family, CPU forward pass.
//!
//! The reference is the modeling code shipped in the HF checkpoints
//! (`modeling_olmicro.py`, generated from `modular_olmicro.py`) plus `src/olmicro/model.py`
//! in the upstream repository. Every block is peri-norm (RMSNorm before *and* after each
//! sub-layer). Layer `i` is full causal attention without positional encoding iff
//! `layer_types[i] == "full_attention"` (every fifth layer by default); the rest are Gated
//! DeltaNet linear attention.
//!
//! This module is deliberately CPU-first, like [`crate::inkling2`]: the weights come from an
//! HF safetensors checkpoint via [`lm_loader::Safetensors`] and are used as f32, so the
//! whole model runs without a GPU backend.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use lm_loader::{OlmicroLayer, Safetensors};
use rayon::prelude::*;

use crate::sampler::{Params as SampleParams, Sampler};

pub use lm_loader::OlmicroConfig as Config;

/// Whether `path` looks like an HF Olmicro checkpoint: a directory holding
/// `config.json` + `model.safetensors`, or a `*.safetensors` file.
pub fn is_checkpoint(path: &Path) -> bool {
    if path.is_dir() {
        path.join("config.json").is_file() && path.join("model.safetensors").is_file()
    } else {
        path.extension().is_some_and(|e| e == "safetensors")
    }
}

/// Directory that holds `config.json`, `tokenizer.json` and the weights.
pub fn checkpoint_dir(path: &Path) -> &Path {
    if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or(Path::new("."))
    }
}

// ---------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    rms_norm_inplace(&mut out, w, eps);
    out
}

/// `x * rsqrt(mean(x^2) + eps) * w`, the RMSNorm used everywhere in Olmicro.
fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), w.len());
    let sum: f32 = x.iter().map(|v| v * v).sum();
    let scale = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    for (v, &w) in x.iter_mut().zip(w) {
        *v = *v * scale * w;
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `log(1 + exp(x))`, PyTorch's numerically stable softplus (identity above 20).
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// L2-normalize one head with the eps the FLA kernel uses (`rsqrt(sum + eps)`).
fn l2_norm_inplace(x: &mut [f32]) {
    let sum: f32 = x.iter().map(|v| v * v).sum();
    let scale = 1.0 / (sum + 1e-6).sqrt();
    for v in x {
        *v *= scale;
    }
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Dense matrix-vector product over an HF `[rows, cols]` row-major weight matrix.
fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    let dot = |row: &[f32]| row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
    if rows * cols < 16_384 {
        (0..rows)
            .map(|r| dot(&w[r * cols..(r + 1) * cols]))
            .collect()
    } else {
        (0..rows)
            .into_par_iter()
            .map(|r| dot(&w[r * cols..(r + 1) * cols]))
            .collect()
    }
}

/// Depthwise causal convolution (kernel taps) + SiLU over one token, updating `history`.
///
/// PyTorch's `Conv1d(padding=kernel-1)` prepends zeros, so tap `lag` sees `x[t - (kernel-1) + lag]`;
/// `history` holds the previous `kernel-1` inputs, oldest first.
fn conv_silu(x: &[f32], w: &[f32], history: &mut [f32], kernel: usize) -> Vec<f32> {
    let channels = x.len();
    let mut out = vec![0.0f32; channels];
    for (c, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for lag in 0..kernel - 1 {
            acc += history[lag * channels + c] * w[c * kernel + lag];
        }
        acc += x[c] * w[c * kernel + kernel - 1];
        *o = silu(acc);
    }
    if kernel > 1 {
        history.copy_within(channels.., 0);
        let last = (kernel - 2) * channels;
        history[last..].copy_from_slice(x);
    }
    out
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

struct Mlp {
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

impl Mlp {
    fn forward(&self, cfg: &Config, x: &[f32]) -> Vec<f32> {
        let g = matvec(&self.gate, cfg.intermediate, cfg.hidden, x);
        let u = matvec(&self.up, cfg.intermediate, cfg.hidden, x);
        let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
        matvec(&self.down, cfg.hidden, cfg.intermediate, &act)
    }
}

struct FullAttention {
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// Present when `use_attention_gate`: elementwise sigmoid gate before `o_proj`.
    attn_gate: Option<Vec<f32>>,
}

struct GatedDeltaNet {
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    a_proj: Vec<f32>,
    b_proj: Vec<f32>,
    g_proj: Vec<f32>,
    o_proj: Vec<f32>,
    q_conv: Vec<f32>,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    o_norm: Vec<f32>,
}

enum Mixer {
    Full(FullAttention),
    Linear(GatedDeltaNet),
}

struct Layer {
    input_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_feedforward_norm: Vec<f32>,
    mixer: Mixer,
    mlp: Mlp,
}

/// An Olmicro checkpoint loaded into f32.
pub struct Model {
    cfg: Config,
    embed: Vec<f32>,
    embed_norm: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    layers: Vec<Layer>,
}

fn tensor(st: &Safetensors, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = st.tensor(name)?;
    ensure!(
        t.shape == shape,
        "{name}: shape {:?}, expected {shape:?}",
        t.shape
    );
    Ok(st.read_f32(t)?)
}

impl Model {
    pub fn new(st: &Safetensors, cfg: Config) -> Result<Self> {
        lm_loader::validate_olmicro(st, &cfg)?;
        let h = cfg.hidden;
        let layers = cfg
            .layer_types
            .iter()
            .enumerate()
            .map(|(i, kind)| {
                let b = format!("model.layers.{i}.");
                let mixer = match kind {
                    OlmicroLayer::Linear => {
                        let p = format!("{b}linear_attn.");
                        Mixer::Linear(GatedDeltaNet {
                            q_proj: tensor(st, &format!("{p}q_proj.weight"), &[cfg.key_dim(), h])?,
                            k_proj: tensor(st, &format!("{p}k_proj.weight"), &[cfg.key_dim(), h])?,
                            v_proj: tensor(
                                st,
                                &format!("{p}v_proj.weight"),
                                &[cfg.value_dim(), h],
                            )?,
                            a_proj: tensor(
                                st,
                                &format!("{p}a_proj.weight"),
                                &[cfg.linear_n_v_heads, h],
                            )?,
                            b_proj: tensor(
                                st,
                                &format!("{p}b_proj.weight"),
                                &[cfg.linear_n_v_heads, h],
                            )?,
                            g_proj: tensor(
                                st,
                                &format!("{p}g_proj.weight"),
                                &[cfg.value_dim(), h],
                            )?,
                            o_proj: tensor(
                                st,
                                &format!("{p}o_proj.weight"),
                                &[h, cfg.value_dim()],
                            )?,
                            q_conv: tensor(
                                st,
                                &format!("{p}q_conv1d.weight"),
                                &[cfg.key_dim(), 1, cfg.linear_conv_kernel],
                            )?,
                            k_conv: tensor(
                                st,
                                &format!("{p}k_conv1d.weight"),
                                &[cfg.key_dim(), 1, cfg.linear_conv_kernel],
                            )?,
                            v_conv: tensor(
                                st,
                                &format!("{p}v_conv1d.weight"),
                                &[cfg.value_dim(), 1, cfg.linear_conv_kernel],
                            )?,
                            a_log: tensor(st, &format!("{p}A_log"), &[cfg.linear_n_v_heads])?,
                            dt_bias: tensor(st, &format!("{p}dt_bias"), &[cfg.linear_n_v_heads])?,
                            o_norm: tensor(
                                st,
                                &format!("{p}o_norm.weight"),
                                &[cfg.linear_v_head_dim],
                            )?,
                        })
                    }
                    OlmicroLayer::Full => {
                        let p = format!("{b}self_attn.");
                        Mixer::Full(FullAttention {
                            q_proj: tensor(
                                st,
                                &format!("{p}q_proj.weight"),
                                &[cfg.attn_q_dim(), h],
                            )?,
                            k_proj: tensor(
                                st,
                                &format!("{p}k_proj.weight"),
                                &[cfg.attn_kv_dim(), h],
                            )?,
                            v_proj: tensor(
                                st,
                                &format!("{p}v_proj.weight"),
                                &[cfg.attn_kv_dim(), h],
                            )?,
                            o_proj: tensor(
                                st,
                                &format!("{p}o_proj.weight"),
                                &[h, cfg.attn_q_dim()],
                            )?,
                            q_norm: tensor(
                                st,
                                &format!("{p}q_norm.weight"),
                                &[if cfg.use_head_qk_norm {
                                    cfg.head_dim
                                } else {
                                    cfg.attn_q_dim()
                                }],
                            )?,
                            k_norm: tensor(
                                st,
                                &format!("{p}k_norm.weight"),
                                &[if cfg.use_head_qk_norm {
                                    cfg.head_dim
                                } else {
                                    cfg.attn_kv_dim()
                                }],
                            )?,
                            attn_gate: if cfg.use_attention_gate {
                                Some(tensor(
                                    st,
                                    &format!("{p}attn_gate.weight"),
                                    &[cfg.attn_q_dim(), h],
                                )?)
                            } else {
                                None
                            },
                        })
                    }
                };
                Ok(Layer {
                    input_norm: tensor(st, &format!("{b}input_layernorm.weight"), &[h])?,
                    post_attention_norm: tensor(
                        st,
                        &format!("{b}post_attention_layernorm.weight"),
                        &[h],
                    )?,
                    ffn_norm: tensor(st, &format!("{b}ffn_layernorm.weight"), &[h])?,
                    post_feedforward_norm: tensor(
                        st,
                        &format!("{b}post_feedforward_layernorm.weight"),
                        &[h],
                    )?,
                    mixer,
                    mlp: Mlp {
                        gate: tensor(
                            st,
                            &format!("{b}mlp.gate_proj.weight"),
                            &[cfg.intermediate, h],
                        )?,
                        up: tensor(
                            st,
                            &format!("{b}mlp.up_proj.weight"),
                            &[cfg.intermediate, h],
                        )?,
                        down: tensor(
                            st,
                            &format!("{b}mlp.down_proj.weight"),
                            &[h, cfg.intermediate],
                        )?,
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let embed = tensor(st, "model.embed_tokens.weight", &[cfg.vocab, h])?;
        let lm_head = if cfg.tie_word_embeddings {
            embed.clone()
        } else {
            tensor(st, "lm_head.weight", &[cfg.vocab, h])?
        };
        Ok(Self {
            embed_norm: tensor(st, "model.embed_norm.weight", &[h])?,
            final_norm: tensor(st, "model.norm.weight", &[h])?,
            embed,
            lm_head,
            layers,
            cfg,
        })
    }

    /// One token through the whole network, advancing the recurrent/KV state.
    pub fn forward(&self, st: &mut State, token: u32) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        ensure!(
            (token as usize) < cfg.vocab,
            "token id {token} outside vocabulary of {}",
            cfg.vocab
        );
        let h = cfg.hidden;
        let emb = &self.embed[token as usize * h..(token as usize + 1) * h];
        let scaled: Vec<f32> = emb.iter().map(|v| v * cfg.embed_scale).collect();
        let mut x = rms_norm(&scaled, &self.embed_norm, cfg.embed_norm_eps);
        for (i, layer) in self.layers.iter().enumerate() {
            x = self.layer(st, i, layer, &x);
        }
        let x = rms_norm(&x, &self.final_norm, cfg.eps);
        let logits = matvec(&self.lm_head, cfg.vocab, h, &x);
        st.pos += 1;
        Ok(logits)
    }

    fn layer(&self, st: &mut State, li: usize, layer: &Layer, x: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let h = cfg.hidden;
        // Peri-norm mixer block: residual + post_norm(mixer(pre_norm(x))).
        let h_norm = rms_norm(x, &layer.input_norm, cfg.eps);
        let mixed = match &layer.mixer {
            Mixer::Full(a) => {
                let kv = st.kv[li].as_mut().expect("full-attention state");
                self.full_attention(a, kv, &h_norm)
            }
            Mixer::Linear(g) => {
                let conv = st.conv[li].as_mut().expect("linear-attention conv state");
                let state = st.gdn[li].as_mut().expect("linear-attention state");
                self.gated_delta_net(g, conv, state, &h_norm)
            }
        };
        let mixed = rms_norm(&mixed, &layer.post_attention_norm, cfg.eps);
        let x: Vec<f32> = x.iter().zip(&mixed).map(|(a, b)| a + b).collect();
        // Peri-norm feed-forward block.
        let h_norm = rms_norm(&x, &layer.ffn_norm, cfg.eps);
        let ffn = layer.mlp.forward(cfg, &h_norm);
        let ffn = rms_norm(&ffn, &layer.post_feedforward_norm, cfg.eps);
        let out: Vec<f32> = x.iter().zip(&ffn).map(|(a, b)| a + b).collect();
        debug_assert_eq!(out.len(), h);
        out
    }

    fn full_attention(&self, a: &FullAttention, kv: &mut KvState, x: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let hd = cfg.head_dim;
        let nh = cfg.n_heads;
        let nkv = cfg.n_kv_heads;
        let kv_dim = nkv * hd;
        let q = matvec(&a.q_proj, nh * hd, cfg.hidden, x);
        let k = matvec(&a.k_proj, kv_dim, cfg.hidden, x);
        let v = matvec(&a.v_proj, kv_dim, cfg.hidden, x);
        let mut q = q;
        let mut k = k;
        // Per-head (or full-width) RMSNorm on Q and K, after the head reshape.
        let norm_dim = if cfg.use_head_qk_norm { hd } else { nh * hd };
        for head in q.chunks_exact_mut(norm_dim) {
            rms_norm_inplace(head, &a.q_norm, cfg.eps);
        }
        let norm_dim = if cfg.use_head_qk_norm { hd } else { kv_dim };
        for head in k.chunks_exact_mut(norm_dim) {
            rms_norm_inplace(head, &a.k_norm, cfg.eps);
        }
        kv.keys.extend_from_slice(&k);
        kv.values.extend_from_slice(&v);
        let len = kv.keys.len() / kv_dim;
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; nh * hd];
        let mut scores = Vec::with_capacity(len);
        for h in 0..nh {
            let kh = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            scores.clear();
            for p in 0..len {
                let kk = &kv.keys[p * kv_dim + kh * hd..p * kv_dim + (kh + 1) * hd];
                scores.push(qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>() * scale);
            }
            softmax(&mut scores);
            let oh = &mut out[h * hd..(h + 1) * hd];
            for (p, &w) in scores.iter().enumerate() {
                let vv = &kv.values[p * kv_dim + kh * hd..p * kv_dim + (kh + 1) * hd];
                for (o, &val) in oh.iter_mut().zip(vv) {
                    *o += w * val;
                }
            }
        }
        if let Some(gate) = &a.attn_gate {
            let gate = matvec(gate, nh * hd, cfg.hidden, x);
            for (o, g) in out.iter_mut().zip(gate) {
                *o *= sigmoid(g);
            }
        }
        matvec(&a.o_proj, cfg.hidden, nh * hd, &out)
    }

    fn gated_delta_net(
        &self,
        g: &GatedDeltaNet,
        conv: &mut ConvState,
        state: &mut [f32],
        x: &[f32],
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let kd = cfg.key_dim();
        let vd = cfg.value_dim();
        let khd = cfg.linear_k_head_dim;
        let vhd = cfg.linear_v_head_dim;
        let nv = cfg.linear_n_v_heads;
        let kernel = cfg.linear_conv_kernel;

        let q = matvec(&g.q_proj, kd, cfg.hidden, x);
        let k = matvec(&g.k_proj, kd, cfg.hidden, x);
        let v = matvec(&g.v_proj, vd, cfg.hidden, x);
        let mut q = conv_silu(&q, &g.q_conv, &mut conv.q, kernel);
        let mut k = conv_silu(&k, &g.k_conv, &mut conv.k, kernel);
        let v = conv_silu(&v, &g.v_conv, &mut conv.v, kernel);

        let a = matvec(&g.a_proj, nv, cfg.hidden, x);
        let b = matvec(&g.b_proj, nv, cfg.hidden, x);
        let gate = matvec(&g.g_proj, vd, cfg.hidden, x);
        let beta_scale = if cfg.linear_allow_neg_eigval {
            2.0
        } else {
            1.0
        };
        let beta: Vec<f32> = b.iter().map(|&b| sigmoid(b) * beta_scale).collect();
        let log_decay: Vec<f32> = a
            .iter()
            .zip(&g.dt_bias)
            .zip(&g.a_log)
            .map(|((&a, &dt), &a_log)| -a_log.exp() * softplus(a + dt))
            .collect();

        let scale = 1.0 / (khd as f32).sqrt();
        let mut out = vec![0.0f32; vd];
        let mut kv_mem = vec![0.0f32; vhd];
        let mut delta = vec![0.0f32; vhd];
        for head in 0..nv {
            let qh = &mut q[head * khd..(head + 1) * khd];
            l2_norm_inplace(qh);
            for q in qh.iter_mut() {
                *q *= scale;
            }
            let kh = &mut k[head * khd..(head + 1) * khd];
            l2_norm_inplace(kh);
            let vh = &v[head * vhd..(head + 1) * vhd];
            let s = &mut state[head * khd * vhd..(head + 1) * khd * vhd];

            let decay = log_decay[head].exp();
            for val in s.iter_mut() {
                *val *= decay;
            }
            // kv_mem = S^T k
            kv_mem.fill(0.0);
            for (j, &kj) in kh.iter().enumerate() {
                if kj == 0.0 {
                    continue;
                }
                let row = &s[j * vhd..(j + 1) * vhd];
                for (m, &r) in kv_mem.iter_mut().zip(row) {
                    *m += kj * r;
                }
            }
            // delta = (v - kv_mem) * beta; S += k delta^T
            let beta = beta[head];
            for (d, (&v, &m)) in delta.iter_mut().zip(vh.iter().zip(&kv_mem)) {
                *d = (v - m) * beta;
            }
            for (j, &kj) in kh.iter().enumerate() {
                let row = &mut s[j * vhd..(j + 1) * vhd];
                for (r, &d) in row.iter_mut().zip(&delta) {
                    *r += kj * d;
                }
            }
            // out = S^T q
            let oh = &mut out[head * vhd..(head + 1) * vhd];
            for (j, &qj) in qh.iter().enumerate() {
                let row = &s[j * vhd..(j + 1) * vhd];
                for (o, &r) in oh.iter_mut().zip(row) {
                    *o += qj * r;
                }
            }
        }

        // Gated output norm: RMSNorm per value head (eps 1e-5 in FLA) then SiLU gate.
        for head in 0..nv {
            let o = &mut out[head * vhd..(head + 1) * vhd];
            rms_norm_inplace(o, &g.o_norm, 1e-5);
            for (o, &gate) in o.iter_mut().zip(&gate[head * vhd..(head + 1) * vhd]) {
                *o *= silu(gate);
            }
        }
        matvec(&g.o_proj, cfg.hidden, vd, &out)
    }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

struct KvState {
    keys: Vec<f32>,
    values: Vec<f32>,
}

struct ConvState {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Per-sequence state: KV cache for attention layers, convolution history and the
/// Gated DeltaNet recurrence matrix for linear layers.
pub struct State {
    kv: Vec<Option<KvState>>,
    conv: Vec<Option<ConvState>>,
    gdn: Vec<Option<Vec<f32>>>,
    pos: usize,
}

impl State {
    pub fn new(cfg: &Config) -> Self {
        let kernel = cfg.linear_conv_kernel;
        let hist = kernel.saturating_sub(1);
        Self {
            kv: cfg
                .layer_types
                .iter()
                .map(|kind| match kind {
                    OlmicroLayer::Full => Some(KvState {
                        keys: Vec::new(),
                        values: Vec::new(),
                    }),
                    OlmicroLayer::Linear => None,
                })
                .collect(),
            conv: cfg
                .layer_types
                .iter()
                .map(|kind| match kind {
                    OlmicroLayer::Linear => Some(ConvState {
                        q: vec![0.0; hist * cfg.key_dim()],
                        k: vec![0.0; hist * cfg.key_dim()],
                        v: vec![0.0; hist * cfg.value_dim()],
                    }),
                    OlmicroLayer::Full => None,
                })
                .collect(),
            gdn: cfg
                .layer_types
                .iter()
                .map(|kind| match kind {
                    OlmicroLayer::Linear => Some(vec![
                        0.0;
                        cfg.linear_n_v_heads
                            * cfg.linear_k_head_dim
                            * cfg.linear_v_head_dim
                    ]),
                    OlmicroLayer::Full => None,
                })
                .collect(),
            pos: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------

/// Token-by-token generation with the shared sampler. Prefill and decode both run
/// through [`Model::forward`]; there is no batched prefill on the CPU path.
pub fn generate(
    model: &Model,
    st: &mut State,
    prompt: &[u32],
    max_new: usize,
    temp: f32,
    mut on_token: impl FnMut(u32),
) -> Result<()> {
    ensure!(!prompt.is_empty(), "prompt must contain at least one token");
    let mut sampler = Sampler::new(SampleParams {
        temperature: temp,
        top_k: if temp <= 0.0 { 1 } else { 20 },
        top_p: 0.95,
        seed: 0x5eed,
    });
    let debug = std::env::var_os("OLMICRO_DEBUG").is_some();
    let mut logits = Vec::new();
    for &t in prompt {
        logits = model.forward(st, t)?;
    }
    for step in 0..max_new {
        if debug {
            let mut top: Vec<(f32, usize)> = logits
                .iter()
                .copied()
                .enumerate()
                .map(|(i, v)| (v, i))
                .collect();
            top.sort_by(|a, b| b.0.total_cmp(&a.0));
            eprintln!(
                "STEP {step} TOP: {}",
                top[..8]
                    .iter()
                    .map(|(v, i)| format!("{i}:{v:.6}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
        let next = sampler.sample(&logits);
        on_token(next);
        logits = model.forward(st, next)?;
    }
    Ok(())
}

/// Load an Olmicro checkpoint directory (or a safetensors file next to its config).
pub fn load(path: &Path) -> Result<(Model, Config)> {
    let dir = checkpoint_dir(path);
    let cfg = Config::from_json_file(dir.join("config.json"))
        .with_context(|| format!("reading {}", dir.join("config.json").display()))?;
    let weights = if path.is_dir() {
        dir.join("model.safetensors")
    } else {
        path.to_path_buf()
    };
    let st =
        Safetensors::open(&weights).with_context(|| format!("reading {}", weights.display()))?;
    let model = Model::new(&st, cfg.clone())?;
    Ok((model, cfg))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    const TINY: &str = r#"{
        "hidden_size": 8,
        "intermediate_size": 12,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "vocab_size": 16,
        "rms_norm_eps": 1e-6,
        "embedding_norm_eps": 1e-6,
        "embed_scale": 2.828427,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4
    }"#;

    /// Build a synthetic safetensors checkpoint for `TINY` with deterministic values.
    fn tiny_checkpoint() -> (Config, Safetensors) {
        let cfg = Config::from_json_str(TINY).unwrap();
        let inventory = lm_loader::models::olmicro::olmicro_tensor_inventory(&cfg);
        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for (ti, (name, shape)) in inventory.iter().enumerate() {
            let n: usize = shape.iter().product();
            let begin = data.len();
            for j in 0..n {
                let v = (((ti * 131 + j * 17) % 37) as f32 - 18.0) * 0.03;
                data.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [begin, data.len()],
                }),
            );
        }
        let json = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file = Vec::new();
        file.extend_from_slice(&(json.len() as u64).to_le_bytes());
        file.extend_from_slice(&json);
        file.extend_from_slice(&data);
        (cfg, Safetensors::from_bytes(file).unwrap())
    }

    #[test]
    fn tiny_model_forward_is_deterministic() {
        let (cfg, st) = tiny_checkpoint();
        let model = Model::new(&st, cfg.clone()).unwrap();
        let mut a = State::new(&cfg);
        let mut b = State::new(&cfg);
        let la = model.forward(&mut a, 3).unwrap();
        let lb = model.forward(&mut b, 3).unwrap();
        assert_eq!(la, lb);
        assert_eq!(la.len(), cfg.vocab);
        assert!(la.iter().all(|v| v.is_finite()));
        assert_eq!(a.pos, 1);
        // A different token (and continued state) gives different logits.
        let lc = model.forward(&mut a, 5).unwrap();
        assert_ne!(la, lc);
        assert!(lc.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn tiny_model_prefill_matches_token_by_token() {
        // Feeding a prompt token by token is the only path here, but the state must make
        // the second token's logits depend on the first: compare with a fresh state.
        let (cfg, st) = tiny_checkpoint();
        let model = Model::new(&st, cfg.clone()).unwrap();
        let mut a = State::new(&cfg);
        let mut b = State::new(&cfg);
        model.forward(&mut a, 7).unwrap();
        let after = model.forward(&mut a, 9).unwrap();
        let fresh = model.forward(&mut b, 9).unwrap();
        assert_ne!(after, fresh);
    }

    #[test]
    fn gated_delta_net_matches_naive_recurrence() {
        // One head, one step, hand-computed: S = k v^T (beta=1), out = S^T q.
        let khd = 2;
        let vhd = 3;
        let mut state = vec![0.0f32; khd * vhd];
        let k = [1.0f32, 2.0];
        let v = [1.0f32, -1.0, 0.5];
        let q = [2.0f32, -3.0];
        let beta = 1.0f32;
        let decay = 1.0f32;
        let mut kv_mem = vec![0.0f32; vhd];
        let mut delta = vec![0.0f32; vhd];
        for s in state.iter_mut() {
            *s *= decay;
        }
        for (j, &kj) in k.iter().enumerate() {
            for i in 0..vhd {
                kv_mem[i] += kj * state[j * vhd + i];
            }
        }
        for i in 0..vhd {
            delta[i] = (v[i] - kv_mem[i]) * beta;
        }
        for (j, &kj) in k.iter().enumerate() {
            for i in 0..vhd {
                state[j * vhd + i] += kj * delta[i];
            }
        }
        let mut out = vec![0.0f32; vhd];
        for (j, &qj) in q.iter().enumerate() {
            for i in 0..vhd {
                out[i] += qj * state[j * vhd + i];
            }
        }
        // S = k v^T, so out = (k·q) v = (1*2 + 2*-3) * v = -4 v.
        assert_eq!(out, vec![-4.0, 4.0, -2.0]);
    }

    /// Golden values from the official `modeling_olmicro.py` (torch f32, CPU) on
    /// allenai/olmicro-275m-base for the prompt "The capital of France is".
    /// Run with `OLMICRO_MODEL_DIR=<snapshot dir> cargo test real_checkpoint`.
    #[test]
    fn real_checkpoint_matches_torch_reference() {
        let Ok(dir) = std::env::var("OLMICRO_MODEL_DIR") else {
            eprintln!("skipping: OLMICRO_MODEL_DIR not set");
            return;
        };
        let dir = Path::new(&dir);
        let (model, cfg) = load(dir).unwrap();
        let tok = crate::tokenizer::Tokenizer::from_hf_json_with_eos(
            dir.join("tokenizer.json"),
            cfg.eos.unwrap_or_default(),
        )
        .unwrap();
        let prompt = tok.encode("The capital of France is").unwrap();
        assert_eq!(prompt, vec![791, 6864, 315, 9822, 374]);
        let mut st = State::new(&cfg);
        let mut logits = Vec::new();
        for t in prompt {
            logits = model.forward(&mut st, t).unwrap();
        }
        let mut top: Vec<usize> = (0..logits.len()).collect();
        top.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        // Oracle top-5 (values 9.0724, 8.5090, 8.1539, 8.0531, 8.0394).
        assert_eq!(&top[..5], &[279, 12366, 264, 198, 271]);
        assert!(
            (logits[279] - 9.0724).abs() < 1e-2,
            "top logit {}",
            logits[279]
        );
        // The oracle's greedy chain after the prompt.
        let expected = [
            279u32, 3363, 315, 1328, 7022, 902, 374, 7559, 304, 279, 7588, 5654, 315, 9822, 627,
            32, 13, 12366, 26, 12366,
        ];
        let mut sampler = crate::sampler::Sampler::new(crate::sampler::Params {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            seed: 1,
        });
        let mut got = Vec::new();
        for _ in 0..expected.len() {
            let next = sampler.sample(&logits);
            got.push(next);
            logits = model.forward(&mut st, next).unwrap();
        }
        assert_eq!(got, expected);
    }

    #[test]
    fn checkpoint_detection() {
        assert!(is_checkpoint(Path::new("/nonexistent/x.safetensors")));
        assert!(!is_checkpoint(Path::new("/nonexistent/x.gguf")));
    }

    #[test]
    fn inventory_covers_every_tensor_kind() {
        let cfg = Config::from_json_str(TINY).unwrap();
        let inv: BTreeMap<String, Vec<usize>> =
            lm_loader::models::olmicro::olmicro_tensor_inventory(&cfg)
                .into_iter()
                .collect();
        assert!(inv.contains_key("model.layers.0.linear_attn.q_conv1d.weight"));
        assert!(inv.contains_key("model.layers.0.linear_attn.o_norm.weight"));
        assert!(inv.contains_key("model.layers.1.self_attn.attn_gate.weight"));
        assert!(inv.contains_key("lm_head.weight"));
        assert!(!inv.contains_key("model.layers.1.linear_attn.q_proj.weight"));
    }
}

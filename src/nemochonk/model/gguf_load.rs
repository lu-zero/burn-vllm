//! llama.cpp-format GGUF loading for the NemoChonk decoder.
//!
//! The GGUF counterpart of [`super::NemoModel::load`]: `lm_loader` reads the
//! `nemochonk` metadata and validates the inventory ([`NemoChonkGguf`]), this
//! file maps every GGUF tensor into the same components the safetensors path
//! fills.
//!
//! llama.cpp's converter does not store the checkpoint verbatim:
//!
//! - the wide-residual connection logits are pre-activated, so `read`,
//!   `write` and the retention diagonal are inverted back to logits here
//!   (`p = sigmoid(z)`, `u = 2 sigmoid(z)`, `r = 1 - max_forget sigmoid(-z)`);
//! - `ssm_a` is `-exp(A_log)`, so `a_log = ln(-ssm_a)` recovers the runtime's
//!   `exp(a_log)` decay factor;
//! - GDP key/value/beta rows are reordered from `[update][head]` to
//!   `[head][update]` (the inverse of the converter's `_reorder_updates`);
//! - dense projections may be quantized (Q5_K/Q6_K/...): they are dequantized
//!   to f32, and the BF16+UE8M0 consumers get BF16-rounded values with a unit
//!   scale, since a GGUF carries no FP8 block scales;
//! - routed experts are MXFP4 in GGML block order, unpacked to the HF layout
//!   the expert kernels take ([`mxfp4::unpack_ggml_mxfp4`]).

use anyhow::{Result, ensure};
use lm_loader::gguf::TensorSession;
use lm_loader::{Gguf, LayerSlot, NemoChonkGguf, SlotKind};

use crate::nemochonk::attention::AttnProj;
use crate::nemochonk::ffn::Fp8Proj;
use crate::nemochonk::gdp::{self, PackedMode, PackedW, Proj, Rows4};
use crate::nemochonk::moe::ExpertW;
use crate::nemochonk::{AttnW, FfnW, GdpW, IndexerW, MoeW, NemoConfig, fp8, moe, mxfp4};

use super::{Block, Connection, Ffn, Mixer, NemoModel};

/// Forget bound used to invert the stored retention diagonal: the GGUF already
/// holds `1 - max_forget * sigmoid(-z)`, and any bound in `(0, 1]` recovers an
/// equivalent logit, so the widest one covers every stored value.
const GGUF_MAX_FORGET: f32 = 1.0;

impl NemoModel {
    /// Loads a `nemochonk` GGUF into the decoder.
    pub fn load_gguf(g: &Gguf) -> Result<Self> {
        let ng = NemoChonkGguf::open(g)?;
        let cfg = gguf_runtime_config(&ng);
        ensure!(
            cfg.experts_per_tok == moe::TOPK,
            "nemochonk: the frozen MoE interface is top-{}, GGUF says {}",
            moe::TOPK,
            cfg.experts_per_tok
        );
        ensure!(
            cfg.n_shared_experts == 1,
            "nemochonk: expected one shared expert, GGUF says {}",
            cfg.n_shared_experts
        );

        let mut s = g.session();
        let embed = std::sync::Arc::new(f32_tensor(
            &mut s,
            "token_embd.weight",
            cfg.vocab * cfg.dim,
        )?);
        let final_norm = f32_tensor(&mut s, "output_norm.weight", cfg.dim)?;
        let wide_readout = probits(&f32_tensor(
            &mut s,
            "hc_head_read.weight",
            cfg.wide_streams,
        )?)?;
        let head = if g.contains_tensor("output.weight") {
            std::sync::Arc::new(f32_tensor(&mut s, "output.weight", cfg.vocab * cfg.dim)?)
        } else {
            std::sync::Arc::clone(&embed)
        };

        let mut blocks: Vec<Block> = (0..ng.plan.len()).map(|_| Block::default()).collect();
        for (blk, slot) in ng.block_slots.iter().enumerate() {
            let p = format!("blk.{blk}.");
            load_mixer(
                &mut s,
                &p,
                &cfg,
                &mut blocks[slot.mixer],
                ng.plan.slot(slot.mixer),
            )?;
            if let Some(ffn) = slot.ffn {
                load_ffn(&mut s, &p, &cfg, &mut blocks[ffn], ng.plan.slot(ffn))?;
            }
        }
        s.finish()?;

        Ok(Self {
            cfg,
            embed,
            final_norm,
            head,
            wide_readout,
            blocks,
            // The MTP head ships as a separate draft GGUF, which this path
            // does not load yet.
            mtp: None,
        })
    }
}

/// Runtime hyperparameters of a NemoChonk GGUF.
fn gguf_runtime_config(ng: &NemoChonkGguf) -> NemoConfig {
    let c = &ng.cfg;
    NemoConfig {
        dim: c.dim,
        n_layers: ng.plan.len(),
        vocab: c.vocab_size,
        max_pos: c.max_position_embeddings,
        n_heads: c.n_heads,
        n_kv_heads: c.n_kv_heads,
        head_dim: c.head_dim,
        rope_theta: c.rope_theta,
        norm_eps: c.norm_eps,
        ffn_hidden: c.hidden_dim,
        n_experts: c.n_experts,
        experts_per_tok: c.experts_per_tok,
        expert_hidden: c.expert_hidden,
        expert_latent: c.expert_latent,
        n_shared_experts: c.n_shared_experts,
        routed_scale: c.routed_scale,
        dsa_topk: c.dsa_topk,
        dsa_heads: c.dsa_heads,
        dsa_head_dim: c.dsa_head_dim,
        gdp_qk_heads: c.gdp_qk_heads,
        gdp_v_heads: c.gdp_v_heads,
        gdp_qk_dim: c.gdp_qk_dim,
        gdp_v_dim: c.gdp_v_dim,
        gdp_conv_kernel: c.gdp_conv_kernel,
        gdp_householder: c.gdp_householder,
        gdp_decay_lower_bound: c.gdp_decay_lower_bound,
        wide_streams: c.wide_streams,
        wide_retention: 0.999,
        wide_max_forget: GGUF_MAX_FORGET,
        mtp_depth: 0,
    }
}

fn load_mixer(
    s: &mut TensorSession<'_>,
    p: &str,
    cfg: &NemoConfig,
    block: &mut Block,
    slot: &LayerSlot,
) -> Result<()> {
    let Some(kind) = slot.mixer() else {
        return Ok(());
    };
    block.mixer_norm = f32_tensor(s, &format!("{p}attn_norm.weight"), cfg.dim)?;
    block.mixer_conn = load_connection(s, p, "hc_attn", cfg)?;
    block.mixer = Some(match kind {
        SlotKind::Gdp => Mixer::Gdp(load_gdp(s, p, cfg)?),
        SlotKind::Attn { dsa } => Mixer::Attn {
            w: load_attn(s, p, cfg)?,
            indexer: if dsa {
                Some(load_indexer(s, p, cfg)?)
            } else {
                None
            },
        },
        other => anyhow::bail!("nemochonk: {p} is a {other} mixer"),
    });
    Ok(())
}

fn load_ffn(
    s: &mut TensorSession<'_>,
    p: &str,
    cfg: &NemoConfig,
    block: &mut Block,
    slot: &LayerSlot,
) -> Result<()> {
    block.ffn_norm = f32_tensor(s, &format!("{p}ffn_norm.weight"), cfg.dim)?;
    block.ffn_conn = load_connection(s, p, "hc_ffn", cfg)?;
    block.ffn = Some(if slot.has(SlotKind::Moe) {
        Ffn::Moe(load_moe(s, p, cfg)?)
    } else {
        Ffn::Dense(load_dense_ffn(s, p, cfg)?)
    });
    Ok(())
}

/// Wide-residual connection logits, inverted from the converter's baked
/// sigmoid (and the retention diagonal).
fn load_connection(
    s: &mut TensorSession<'_>,
    p: &str,
    base: &str,
    cfg: &NemoConfig,
) -> Result<Connection> {
    let streams = cfg.wide_streams;
    let read = f32_tensor(s, &format!("{p}{base}_read.weight"), streams)?;
    let write = f32_tensor(s, &format!("{p}{base}_write.weight"), streams)?;
    let mix = f32_tensor(s, &format!("{p}{base}_mix.weight"), streams * streams)?;
    let mut retention = Vec::with_capacity(streams);
    for i in 0..streams {
        retention.push(retention_logit(mix[i * streams + i])?);
    }
    Ok(Connection {
        read: probits(&read)?,
        write: write
            .iter()
            .map(|&u| probit(u * 0.5))
            .collect::<Result<Vec<_>>>()?,
        retention,
    })
}

fn load_attn(s: &mut TensorSession<'_>, p: &str, cfg: &NemoConfig) -> Result<AttnW> {
    let q = cfg.n_heads * cfg.head_dim;
    let kv = cfg.n_kv_heads * cfg.head_dim;
    Ok(AttnW {
        wq: attn_proj(s, &format!("{p}attn_q.weight"), q, cfg.dim)?,
        wk: attn_proj(s, &format!("{p}attn_k.weight"), kv, cfg.dim)?,
        wv: attn_proj(s, &format!("{p}attn_v.weight"), kv, cfg.dim)?,
        wo: attn_proj(s, &format!("{p}attn_output.weight"), cfg.dim, q)?,
    })
}

/// One attention projection: packed blocks when the scope asks for it.
fn attn_proj(s: &mut TensorSession<'_>, name: &str, rows: usize, cols: usize) -> Result<AttnProj> {
    match gdp::packed_mode().filter(|_| gdp::packed_scope().attn) {
        Some(mode) => {
            let info = s.take(name)?;
            let data = s.gguf().read_tensor_all(info)?.into_owned();
            Ok(AttnProj::Packed(PackedW::new(
                info.ty, data, rows, cols, mode,
            )))
        }
        None => Ok(AttnProj::F32(f32_tensor(s, name, rows * cols)?)),
    }
}

fn load_indexer(s: &mut TensorSession<'_>, p: &str, cfg: &NemoConfig) -> Result<IndexerW> {
    let (h, n, d) = (cfg.dsa_heads, cfg.dsa_head_dim, cfg.dim);
    let (wq_b, wq_b_qscale) = bf16_block(s, &format!("{p}indexer.attn_q_b.weight"), h * n, d)?;
    Ok(IndexerW {
        wq_b,
        wq_b_qscale,
        wk: f32_tensor(s, &format!("{p}indexer.attn_k.weight"), n * d)?,
        weights_proj: f32_tensor(s, &format!("{p}indexer.proj.weight"), h * d)?,
        q_norm: f32_tensor(s, &format!("{p}indexer.q_norm.weight"), d)?,
        q_norm_bias: f32_tensor(s, &format!("{p}indexer.q_norm.bias"), d)?,
        k_norm: f32_tensor(s, &format!("{p}indexer.k_norm.weight"), n)?,
        k_norm_bias: f32_tensor(s, &format!("{p}indexer.k_norm.bias"), n)?,
    })
}

fn load_gdp(s: &mut TensorSession<'_>, p: &str, cfg: &NemoConfig) -> Result<GdpW> {
    let nk = cfg.gdp_qk_heads;
    let nh = cfg.gdp_v_heads;
    let dk = cfg.gdp_qk_dim;
    let dv = cfg.gdp_v_dim;
    let hh = cfg.gdp_householder;
    let k = cfg.gdp_conv_kernel;
    let dim = cfg.dim;
    let qw = nk * dk;
    let kw = hh * nk * dk;
    let vw = hh * nh * dv;
    let ow = nh * dv;

    let wq = proj(s, &format!("{p}attn_q.weight"), qw, dim, None)?;
    let wk = proj(s, &format!("{p}attn_k.weight"), kw, dim, Some((dk, nk, hh)))?;
    let wv = proj(s, &format!("{p}attn_v.weight"), vw, dim, Some((dv, nh, hh)))?;

    let conv = f32_tensor(s, &format!("{p}ssm_conv1d.weight"), (qw + kw + vw) * k)?;
    let conv_q = conv[..qw * k].to_vec();
    let conv_k = head_major(conv[qw * k..(qw + kw) * k].to_vec(), dk, nk, hh, k);
    let conv_v = head_major(conv[(qw + kw) * k..].to_vec(), dv, nh, hh, k);

    let ssm_a = f32_tensor(s, &format!("{p}ssm_a.weight"), nk)?;
    let mut a_log = Vec::with_capacity(nk);
    for (i, &a) in ssm_a.iter().enumerate() {
        ensure!(a <= 0.0, "nemochonk: ssm_a[{i}] = {a} is positive");
        // `ssm_a` is `-exp(A_log)`; a saturated zero is the A_log -> -inf limit.
        a_log.push(if a == 0.0 {
            f32::NEG_INFINITY
        } else {
            (-a).ln()
        });
    }
    Ok(GdpW {
        wq,
        wk,
        wv,
        conv_q,
        conv_k,
        conv_v,
        w_decay: f32_tensor(s, &format!("{p}ssm_alpha.weight"), nh * dim)?,
        a_log,
        dt_bias: f32_tensor(s, &format!("{p}ssm_dt.bias"), nh)?,
        w_beta: head_major(
            f32_tensor(s, &format!("{p}ssm_beta.weight"), hh * nh * dim)?,
            1,
            nh,
            hh,
            dim,
        ),
        o_norm: f32_tensor(s, &format!("{p}ssm_norm.weight"), ow)?,
        wo_gate: proj(s, &format!("{p}attn_gate.weight"), ow, dim, None)?,
        wo: proj(s, &format!("{p}attn_output.weight"), dim, ow, None)?,
    })
}

/// One large GDP projection: packed GGUF blocks under `NEMO_PACKED=1`, exact
/// f32 rows otherwise. `permute` is the converter's head-major block order
/// `(rows_per_head, heads, householder)`.
fn proj(
    s: &mut TensorSession<'_>,
    name: &str,
    rows: usize,
    cols: usize,
    permute: Option<(usize, usize, usize)>,
) -> Result<Proj> {
    if let Some(mode) = gdp::packed_mode().filter(|_| gdp::packed_scope().gdp) {
        let info = s.take(name)?;
        let data = s.gguf().read_tensor_all(info)?.into_owned();
        let mut w = PackedW::new(info.ty, data, rows, cols, mode);
        if let Some((rows_per_head, heads, hh)) = permute {
            w = w.permute_blocks(rows_per_head, heads, hh);
        }
        Ok(Proj::Packed(w))
    } else {
        let mut data = f32_tensor(s, name, rows * cols)?;
        if let Some((rows_per_head, heads, hh)) = permute {
            data = head_major(data, rows_per_head, heads, hh, cols);
        }
        Ok(Proj::F32(Rows4::from_rows(rows, cols, data)))
    }
}

fn load_moe(s: &mut TensorSession<'_>, p: &str, cfg: &NemoConfig) -> Result<MoeW> {
    let n = cfg.n_experts;
    let hidden = cfg.expert_hidden;
    let latent = cfg.expert_latent;
    let dim = cfg.dim;
    let streams = cfg.wide_streams;

    let up = raw_tensor(s, &format!("{p}ffn_up_exps.weight"), latent * hidden * n)?;
    let down = raw_tensor(s, &format!("{p}ffn_down_exps.weight"), hidden * latent * n)?;
    let up_expert = hidden * latent / 32 * 17;
    let down_expert = latent * hidden / 32 * 17;
    let mut experts = Vec::with_capacity(n);
    for e in 0..n {
        let (w1, s1) = mxfp4::unpack_ggml_mxfp4(&up[e * up_expert..][..up_expert], hidden, latent);
        let (w2, s2) =
            mxfp4::unpack_ggml_mxfp4(&down[e * down_expert..][..down_expert], latent, hidden);
        experts.push(ExpertW { w1, s1, w2, s2 });
    }

    let shared_w1 = fp8_proj(s, &format!("{p}ffn_up_shexp.weight"), hidden, dim)?;
    let shared_w2 = fp8_proj(s, &format!("{p}ffn_down_shexp.weight"), dim, hidden)?;
    Ok(MoeW {
        gate: f32_tensor(s, &format!("{p}ffn_gate_inp.weight"), n * dim)?,
        router_biases: f32_tensor(s, &format!("{p}exp_probs_b.bias"), n)?,
        down: f32_tensor(s, &format!("{p}ffn_latent_down.weight"), latent * dim)?,
        routed_norm: f32_tensor(s, &format!("{p}ffn_routed_norm.weight"), latent)?,
        up: f32_tensor(s, &format!("{p}ffn_latent_up.weight"), dim * latent)?,
        experts,
        shared_w1,
        shared_w2,
        shortcut_pre_norm: f32_tensor(s, &format!("{p}ffn_pre_exp_norm.weight"), dim)?,
        shortcut_reader: probits(&f32_tensor(s, &format!("{p}hc_moe_read.weight"), streams)?)?,
    })
}

fn load_dense_ffn(s: &mut TensorSession<'_>, p: &str, cfg: &NemoConfig) -> Result<FfnW> {
    let (dim, hidden) = (cfg.dim, cfg.ffn_hidden);
    Ok(FfnW {
        w1: fp8_proj(s, &format!("{p}ffn_up.weight"), hidden, dim)?,
        w2: fp8_proj(s, &format!("{p}ffn_down.weight"), dim, hidden)?,
    })
}

/// One FP8-block-scaled projection: packed blocks when the scope asks for
/// them, BF16 bits plus unit scales otherwise (a GGUF carries no FP8 scales).
fn fp8_proj(s: &mut TensorSession<'_>, name: &str, rows: usize, cols: usize) -> Result<Fp8Proj> {
    match gdp::packed_mode().filter(|m| *m == PackedMode::Q8 && gdp::packed_scope().ffn) {
        Some(mode) => {
            let info = s.take(name)?;
            let data = s.gguf().read_tensor_all(info)?.into_owned();
            Ok(Fp8Proj::Packed(PackedW::new(
                info.ty, data, rows, cols, mode,
            )))
        }
        None => {
            let (w, qs) = bf16_block(s, name, rows, cols)?;
            Ok(Fp8Proj::f32(w, qs))
        }
    }
}

/// One tensor dequantized to f32, checked to hold `expect` elements.
fn f32_tensor(s: &mut TensorSession<'_>, name: &str, expect: usize) -> Result<Vec<f32>> {
    let info = s.take(name)?;
    ensure!(
        info.numel() as usize == expect,
        "nemochonk: {name} has {} values, expected {expect}",
        info.numel()
    );
    Ok(s.gguf().dequant_tensor(info)?)
}

/// One tensor's raw encoded bytes (MXFP4 experts keep their blocks packed).
fn raw_tensor<'a>(s: &mut TensorSession<'a>, name: &str, expect: usize) -> Result<&'a [u8]> {
    let gguf = s.gguf();
    let info = s.take(name)?;
    ensure!(
        info.numel() as usize == expect,
        "nemochonk: {name} has {} values, expected {expect}",
        info.numel()
    );
    let bytes = gguf.read_tensor_all(info)?;
    Ok(match bytes {
        std::borrow::Cow::Borrowed(b) => b,
        std::borrow::Cow::Owned(_) => {
            anyhow::bail!("nemochonk: {name} is not memory-backed; open the GGUF without streaming")
        }
    })
}

/// A quantized `[rows, cols]` matrix as BF16 bits plus a unit UE8M0 scale per
/// 32 inputs (a GGUF has no FP8 block scales, so the dequantized value is the
/// whole weight).
fn bf16_block(
    s: &mut TensorSession<'_>,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<(Vec<u16>, Vec<f32>)> {
    ensure!(
        cols.is_multiple_of(fp8::BLOCK),
        "nemochonk: {name} has {cols} input columns, not a multiple of {}",
        fp8::BLOCK
    );
    let values = f32_tensor(s, name, rows * cols)?;
    Ok((
        values.iter().map(|&v| to_bf16(v)).collect(),
        vec![1.0; rows * (cols / fp8::BLOCK)],
    ))
}

/// Round-to-nearest-even f32 to BF16 bits (NaN stays NaN).
fn to_bf16(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7FC0;
    }
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

/// Inverse of the converter's `_reorder_updates`: GGUF rows are
/// `[update][head]`, the runtime indexes `[head][update]`.
fn head_major(
    src: Vec<f32>,
    rows_per_head: usize,
    heads: usize,
    hh: usize,
    cols: usize,
) -> Vec<f32> {
    let block = rows_per_head * cols;
    assert_eq!(src.len(), hh * heads * block, "head_major shape");
    let mut out = vec![0.0f32; src.len()];
    for i in 0..hh {
        for h in 0..heads {
            let s = (i * heads + h) * block;
            let d = (h * hh + i) * block;
            out[d..d + block].copy_from_slice(&src[s..s + block]);
        }
    }
    out
}

/// Logit of a stored sigmoid factor (`p = sigmoid(z)`).
fn probit(p: f32) -> Result<f32> {
    ensure!(
        (0.0..=1.0).contains(&p),
        "nemochonk: stored mix factor {p} is outside [0, 1]"
    );
    Ok(if p <= 0.0 {
        f32::NEG_INFINITY
    } else if p >= 1.0 {
        f32::INFINITY
    } else {
        (p / (1.0 - p)).ln()
    })
}

fn probits(values: &[f32]) -> Result<Vec<f32>> {
    values.iter().map(|&v| probit(v)).collect()
}

/// Logit of a stored retention `r = 1 - max_forget * sigmoid(-z)`.
fn retention_logit(r: f32) -> Result<f32> {
    ensure!(
        (0.0..=1.0).contains(&r),
        "nemochonk: stored retention {r} is outside [0, 1]"
    );
    let forget = (1.0 - r) / GGUF_MAX_FORGET;
    Ok(if forget <= 0.0 {
        f32::INFINITY
    } else if forget >= 1.0 {
        f32::NEG_INFINITY
    } else {
        ((1.0 - forget) / forget).ln()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::NemoState;
    use lm_loader::Gguf;
    use lm_loader::ggml::GgmlType;

    const DIM: u64 = 32;
    const VOCAB: u64 = 32;
    const HEADS: u64 = 2;
    const HEAD_DIM: u64 = 32;
    const KV_HEADS: u64 = 1;
    const DENSE: u64 = 32;
    const EXPERTS: u64 = 10;
    const LATENT: u64 = 32;
    const EXPERT_HIDDEN: u64 = 32;
    const DSA_HEADS: u64 = 1;
    const DSA_DIM: u64 = 32;
    const GDP_HEADS: u64 = 1;
    const GDP_STATE: u64 = 32;
    const GDP_INNER: u64 = 32;
    const GDP_CONV: u64 = 2;
    const HOUSEHOLDER: u64 = 3;

    fn qw() -> u64 {
        GDP_HEADS * GDP_STATE
    }
    fn vw() -> u64 {
        HOUSEHOLDER * GDP_HEADS * (GDP_INNER / GDP_HEADS)
    }

    /// The same two-block schedule as the loader fixture: GDP + dense, then
    /// DSA attention + MoE.
    fn inventory() -> Vec<(String, Vec<u64>)> {
        let mut out = vec![
            ("token_embd.weight".to_owned(), vec![DIM, VOCAB]),
            ("output.weight".to_owned(), vec![DIM, VOCAB]),
            ("output_norm.weight".to_owned(), vec![DIM]),
            ("hc_head_read.weight".to_owned(), vec![1]),
        ];
        let mut push = |b: &str, name: &str, dims: Vec<u64>| out.push((format!("{b}{name}"), dims));
        let b = "blk.0.";
        push(b, "attn_norm.weight", vec![DIM]);
        push(b, "hc_attn_read.weight", vec![1]);
        push(b, "hc_attn_write.weight", vec![1]);
        push(b, "hc_attn_mix.weight", vec![1, 1]);
        push(b, "attn_q.weight", vec![DIM, qw()]);
        push(b, "attn_k.weight", vec![DIM, HOUSEHOLDER * qw()]);
        push(b, "attn_v.weight", vec![DIM, vw()]);
        push(b, "attn_output.weight", vec![GDP_INNER, DIM]);
        push(b, "attn_gate.weight", vec![DIM, GDP_INNER]);
        push(
            b,
            "ssm_conv1d.weight",
            vec![GDP_CONV, qw() + HOUSEHOLDER * qw() + vw()],
        );
        push(b, "ssm_alpha.weight", vec![DIM, GDP_HEADS]);
        push(b, "ssm_beta.weight", vec![DIM, HOUSEHOLDER * GDP_HEADS]);
        push(b, "ssm_a.weight", vec![GDP_HEADS]);
        push(b, "ssm_dt.bias", vec![GDP_HEADS]);
        push(b, "ssm_norm.weight", vec![GDP_INNER]);
        push(b, "ffn_norm.weight", vec![DIM]);
        push(b, "hc_ffn_read.weight", vec![1]);
        push(b, "hc_ffn_write.weight", vec![1]);
        push(b, "hc_ffn_mix.weight", vec![1, 1]);
        push(b, "ffn_up.weight", vec![DIM, DENSE]);
        push(b, "ffn_down.weight", vec![DENSE, DIM]);
        let b = "blk.1.";
        push(b, "attn_norm.weight", vec![DIM]);
        push(b, "hc_attn_read.weight", vec![1]);
        push(b, "hc_attn_write.weight", vec![1]);
        push(b, "hc_attn_mix.weight", vec![1, 1]);
        push(b, "attn_q.weight", vec![DIM, HEADS * HEAD_DIM]);
        push(b, "attn_k.weight", vec![DIM, KV_HEADS * HEAD_DIM]);
        push(b, "attn_v.weight", vec![DIM, KV_HEADS * HEAD_DIM]);
        push(b, "attn_output.weight", vec![HEADS * HEAD_DIM, DIM]);
        push(b, "indexer.attn_k.weight", vec![DIM, DSA_DIM]);
        push(b, "indexer.attn_q_b.weight", vec![DIM, DSA_HEADS * DSA_DIM]);
        push(b, "indexer.proj.weight", vec![DIM, DSA_HEADS]);
        push(b, "indexer.q_norm.weight", vec![DIM]);
        push(b, "indexer.q_norm.bias", vec![DIM]);
        push(b, "indexer.k_norm.weight", vec![DSA_DIM]);
        push(b, "indexer.k_norm.bias", vec![DSA_DIM]);
        push(b, "ffn_norm.weight", vec![DIM]);
        push(b, "hc_ffn_read.weight", vec![1]);
        push(b, "hc_ffn_write.weight", vec![1]);
        push(b, "hc_ffn_mix.weight", vec![1, 1]);
        push(b, "hc_moe_read.weight", vec![1]);
        push(b, "ffn_pre_exp_norm.weight", vec![DIM]);
        push(b, "ffn_gate_inp.weight", vec![DIM, EXPERTS]);
        push(b, "exp_probs_b.bias", vec![EXPERTS]);
        push(b, "ffn_latent_down.weight", vec![DIM, LATENT]);
        push(b, "ffn_latent_up.weight", vec![LATENT, DIM]);
        push(b, "ffn_routed_norm.weight", vec![LATENT]);
        push(
            b,
            "ffn_up_exps.weight",
            vec![LATENT, EXPERT_HIDDEN, EXPERTS],
        );
        push(
            b,
            "ffn_down_exps.weight",
            vec![EXPERT_HIDDEN, LATENT, EXPERTS],
        );
        push(b, "ffn_up_shexp.weight", vec![DIM, EXPERT_HIDDEN]);
        push(b, "ffn_down_shexp.weight", vec![EXPERT_HIDDEN, DIM]);
        out
    }

    /// A compact GGUF v3 writer (the model-loader tests own the full one).
    struct Builder {
        meta: Vec<(Vec<u8>, u32, Vec<u8>)>,
        tensors: Vec<Tensor>,
    }

    type Tensor = (Vec<u8>, Vec<u64>, u32, u64, Vec<u8>);

    impl Builder {
        fn new() -> Self {
            Self {
                meta: Vec::new(),
                tensors: Vec::new(),
            }
        }

        fn string(buf: &mut Vec<u8>, s: &[u8]) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s);
        }

        fn str(&mut self, key: &str, val: &str) {
            let mut v = Vec::new();
            Self::string(&mut v, val.as_bytes());
            self.meta.push((key.as_bytes().to_vec(), 8, v));
        }

        fn u32(&mut self, key: &str, val: u32) {
            self.meta
                .push((key.as_bytes().to_vec(), 4, val.to_le_bytes().to_vec()));
        }

        fn f32(&mut self, key: &str, val: f32) {
            self.meta
                .push((key.as_bytes().to_vec(), 6, val.to_le_bytes().to_vec()));
        }

        fn bool(&mut self, key: &str, val: bool) {
            self.meta
                .push((key.as_bytes().to_vec(), 7, vec![val as u8]));
        }

        fn u32_array(&mut self, key: &str, vals: &[u32]) {
            let mut p = Vec::new();
            p.extend_from_slice(&4u32.to_le_bytes());
            p.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for v in vals {
                p.extend_from_slice(&v.to_le_bytes());
            }
            self.meta.push((key.as_bytes().to_vec(), 9, p));
        }

        fn tensor(&mut self, name: &str, dims: &[u64], ty: GgmlType, data: Vec<u8>) {
            let offset = self
                .tensors
                .last()
                .map(|(_, _, _, off, prev)| {
                    let end = (*off as usize) + prev.len();
                    end.next_multiple_of(32) as u64
                })
                .unwrap_or(0);
            self.tensors.push((
                name.as_bytes().to_vec(),
                dims.to_vec(),
                ty.to_u32(),
                offset,
                data,
            ));
        }

        fn build(mut self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&(self.meta.len() as u64).to_le_bytes());
            for (k, tag, payload) in &self.meta {
                Self::string(&mut out, k);
                out.extend_from_slice(&tag.to_le_bytes());
                out.extend_from_slice(payload);
            }
            for (name, dims, ty, off, _) in &self.tensors {
                Self::string(&mut out, name);
                out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    out.extend_from_slice(&d.to_le_bytes());
                }
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(&off.to_le_bytes());
            }
            let rem = out.len() % 32;
            if rem != 0 {
                out.resize(out.len() + (32 - rem), 0);
            }
            let data_start = out.len();
            for (_, _, _, off, data) in std::mem::take(&mut self.tensors) {
                let start = data_start + off as usize;
                if start + data.len() > out.len() {
                    out.resize(start + data.len(), 0);
                }
                out[start..start + data.len()].copy_from_slice(&data);
            }
            out
        }
    }

    fn tensor_data(name: &str, dims: &[u64]) -> (GgmlType, Vec<u8>) {
        let n: u64 = dims.iter().product();
        if name.ends_with("_exps.weight") {
            let mut data = Vec::with_capacity((n / 32) as usize * 17);
            for _ in 0..n / 32 {
                data.push(127);
                data.extend_from_slice(&[0x11; 16]);
            }
            return (GgmlType::Mxfp4, data);
        }
        let v: f32 = if name.ends_with("ssm_a.weight") {
            -1.0
        } else if name.ends_with("_read.weight") {
            0.5
        } else if name.ends_with("_write.weight") {
            1.0
        } else if name.ends_with("_mix.weight") {
            0.9
        } else if name.contains("norm") {
            1.0
        } else {
            0.02
        };
        (
            GgmlType::F32,
            (0..n).flat_map(|_| v.to_le_bytes()).collect(),
        )
    }

    fn build(arch: &str) -> Vec<u8> {
        let mut b = Builder::new();
        b.str("general.architecture", arch);
        b.str("general.type", "model");
        b.u32("nemochonk.block_count", 2);
        b.u32("nemochonk.context_length", 128);
        b.u32("nemochonk.embedding_length", DIM as u32);
        b.u32_array("nemochonk.feed_forward_length", &[DENSE as u32, 0]);
        b.u32("nemochonk.attention.head_count", HEADS as u32);
        b.u32_array("nemochonk.attention.head_count_kv", &[0, KV_HEADS as u32]);
        b.u32("nemochonk.attention.key_length", HEAD_DIM as u32);
        b.f32("nemochonk.rope.freq_base", 10_000.0);
        b.f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
        b.f32("nemochonk.attention.layer_norm_epsilon", 1e-6);
        b.u32("nemochonk.expert_count", EXPERTS as u32);
        b.u32("nemochonk.expert_used_count", EXPERTS as u32);
        b.u32("nemochonk.expert_shared_count", 1);
        b.u32_array(
            "nemochonk.expert_feed_forward_length",
            &[0, EXPERT_HIDDEN as u32],
        );
        b.f32("nemochonk.expert_weights_scale", 3.16);
        b.bool("nemochonk.expert_weights_norm", true);
        b.u32("nemochonk.expert_gating_func", 2);
        b.u32("nemochonk.moe_latent_size", LATENT as u32);
        b.u32("nemochonk.attention.indexer.head_count", DSA_HEADS as u32);
        b.u32("nemochonk.attention.indexer.key_length", DSA_DIM as u32);
        b.u32("nemochonk.attention.indexer.top_k", 8);
        b.u32("nemochonk.ssm.conv_kernel", GDP_CONV as u32);
        b.u32("nemochonk.ssm.group_count", GDP_HEADS as u32);
        b.u32("nemochonk.ssm.state_size", GDP_STATE as u32);
        b.u32("nemochonk.ssm.time_step_rank", GDP_HEADS as u32);
        b.u32("nemochonk.ssm.inner_size", GDP_INNER as u32);
        b.str("nemochonk.router_bias_space", "score");
        b.u32("nemochonk.hyper_connection.count", 1);
        b.u32("nemochonk.vocab_size", VOCAB as u32);
        for (name, dims) in inventory() {
            let (ty, data) = tensor_data(&name, &dims);
            b.tensor(&name, &dims, ty, data);
        }
        b.build()
    }

    #[test]
    fn loads_a_synthetic_nemochonk_gguf_and_runs_a_token() {
        let g = Gguf::from_bytes(build("nemochonk")).unwrap();
        assert!(crate::nemochonk::is_gguf_checkpoint(&g).unwrap());
        let mut model = NemoModel::load_gguf(&g).unwrap();
        assert_eq!(model.cfg.n_layers, 4);
        assert_eq!(model.cfg.dim, DIM as usize);
        assert_eq!(model.cfg.wide_max_forget, GGUF_MAX_FORGET);
        // The stored mix factors are inverted back to logits.
        let conn = &model.blocks[0].mixer_conn;
        assert!(conn.read[0].abs() < 1e-6, "sigmoid(0) = 0.5");
        assert!(conn.write[0].abs() < 1e-6, "2 sigmoid(0) = 1");
        assert!((conn.retention[0] - 9f32.ln()).abs() < 1e-6);

        let mut st = NemoState::new(&model.cfg).unwrap();
        let logits = model.forward(&mut st, &[1]).unwrap();
        assert_eq!(logits.len(), VOCAB as usize);
        assert!(logits.iter().all(|v| v.is_finite()), "{logits:?}");
    }

    #[test]
    fn rejects_other_architectures() {
        let g = Gguf::from_bytes(build("mistral4")).unwrap();
        assert!(!crate::nemochonk::is_gguf_checkpoint(&g).unwrap());
        assert!(NemoModel::load_gguf(&g).is_err());
    }

    #[test]
    fn inverts_the_converter_transforms() {
        assert_eq!(probit(0.5).unwrap(), 0.0);
        assert_eq!(probit(0.0).unwrap(), f32::NEG_INFINITY);
        assert_eq!(probit(1.0).unwrap(), f32::INFINITY);
        assert!(probit(-0.1).is_err());
        assert!((retention_logit(0.9).unwrap() - 9f32.ln()).abs() < 1e-6);
        assert_eq!(retention_logit(1.0).unwrap(), f32::INFINITY);

        // [update][head] rows come back as [head][update].
        let src = vec![0.0, 1.0, 2.0, 3.0];
        assert_eq!(head_major(src, 1, 2, 2, 1), vec![0.0, 2.0, 1.0, 3.0]);

        assert_eq!(to_bf16(1.0), 0x3F80);
        assert_eq!(to_bf16(f32::NAN), 0x7FC0);
        assert_eq!(to_bf16(-2.5), ((-2.5f32).to_bits() >> 16) as u16);
    }
}

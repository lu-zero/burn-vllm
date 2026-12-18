//! NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL: scaffold and frozen interfaces.
//!
//! The decoder is a Mistral/Megatron hybrid: 72 slots mixing sparse attention
//! (DSA), GDP delta-product mixers and MoE blocks over three wide-residual
//! streams, plus an MTP head and a (deferred) ViT. This module is the contract
//! every component implements against; the numeric contract lives in
//! `docs/kernel-specs.md` §7 and the oracle ledger in `docs/nemochonk-oracle.md`.
//!
//! Ownership: `mod.rs` is the frozen surface. Each submodule belongs to one
//! later work package, which may add private items and fields but must keep the
//! public names and signatures below stable. `NemoModel`/`NemoState` live in
//! `model.rs`/`state.rs` and are re-exported here, so `nemochonk::NemoModel` is
//! the stable path regardless of which file holds the definition.
//!
//! Dumps: with `NEMO_DUMP=<dir>` set, tagged tensors are written as
//! `<dir>/<step>_<name>.f32` (raw little-endian f32), with `step` advanced by
//! [`dump_end_step`] after each forward.

// The CLI dispatch (C9) is the first real consumer of this surface; the
// per-component placeholders keep the scaffold compiling until every package
// lands.
#![allow(dead_code, unused_imports)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, ensure};

pub mod attention;
pub mod cli;
pub mod ffn;
pub mod fp8;
pub mod gdp;
pub mod indexer;
pub mod l2;
pub mod model;
pub mod moe;
pub mod mtp;
pub mod mxfp4;
pub mod residual;
pub mod selftest;
pub mod state;
pub mod vision;

pub use attention::{AttnState, AttnW};
pub use cli::{is_checkpoint, is_gguf_checkpoint, run, run_gguf};
pub use ffn::FfnW;
pub use gdp::{GdpState, GdpW};
pub use indexer::IndexerW;
pub use model::NemoModel;
pub use moe::MoeW;
pub use mtp::{MtpState, MtpW};
pub use residual::WideResidual;
pub use state::NemoState;
pub use vision::VisionW;

/// Runtime view of the checkpoint's hyperparameters, shared by every component.
///
/// F2 owns the on-disk contract (`lm_loader::NemoChonkConfig`, serde over
/// `params.json`) and C8 builds this view from it; nothing here parses a file or
/// depends on the loader crate. Values are the ones documented for
/// NemoChonk.2026.Nano unless a checkpoint says otherwise.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NemoConfig {
    /// Decoder width (`dim`, 3072).
    pub dim: usize,
    /// Megatron slots (`n_layers`, 72; 44 carry tensors).
    pub n_layers: usize,
    /// Embedding and head width (`vocab_size`, 262144).
    pub vocab: usize,
    /// Maximum context (`max_position_embeddings`, 1048576).
    pub max_pos: usize,
    /// Attention query heads (`n_heads`, 16).
    pub n_heads: usize,
    /// Attention KV heads (`n_kv_heads`, 1).
    pub n_kv_heads: usize,
    /// Attention head width (`head_dim`, 256).
    pub head_dim: usize,
    /// RoPE base (`rope_theta`, 1e4).
    pub rope_theta: f32,
    /// RMS norm epsilon (`norm_eps`, 1e-5).
    pub norm_eps: f32,
    /// Dense FFN width (`hidden_dim`, 12288).
    pub ffn_hidden: usize,
    /// Routed experts per MoE block (`num_experts`, 512).
    pub n_experts: usize,
    /// Experts per token (`num_experts_per_tok`, 10).
    pub experts_per_tok: usize,
    /// Expert intermediate width (`expert_hidden_dim`, 4096).
    pub expert_hidden: usize,
    /// Latent expert width (`expert_latent_dim`, 768).
    pub expert_latent: usize,
    /// Shared experts per MoE block (1).
    pub n_shared_experts: usize,
    /// Router scale applied after normalization (`routed_scale`, 3.16).
    pub routed_scale: f32,
    /// Key positions kept by a DSA attention block (`topk`, 2048).
    pub dsa_topk: usize,
    /// DSA indexer heads (4).
    pub dsa_heads: usize,
    /// DSA indexer head width (128).
    pub dsa_head_dim: usize,
    /// GDP QK heads (24).
    pub gdp_qk_heads: usize,
    /// GDP value heads (24).
    pub gdp_v_heads: usize,
    /// GDP QK head width (128).
    pub gdp_qk_dim: usize,
    /// GDP value head width (64).
    pub gdp_v_dim: usize,
    /// GDP short-convolution kernel (4).
    pub gdp_conv_kernel: usize,
    /// Householder factors per GDP block (`num_householder`, 3).
    pub gdp_householder: usize,
    /// Minimum GDP log-decay (`gdp.decay.lower_bound`); `None` leaves the
    /// reference's `clamp_min` off.
    pub gdp_decay_lower_bound: Option<f32>,
    /// Wide-residual streams (3).
    pub wide_streams: usize,
    /// Initial wide-residual retention (0.999).
    pub wide_retention: f32,
    /// Upper bound on the per-write forget fraction
    /// (`residual.wide_residual.retention.max_forget`, 0.1).
    pub wide_max_forget: f32,
    /// MTP depth (3).
    pub mtp_depth: usize,
}

/// A dense linear projection (`y = W x`), possibly block-scaled.
///
/// F7's `fp8.rs` provides the first real implementation (FP8 weights with a
/// UE8M0 scale per 32 inputs); the MXFP4 experts implement [`Mxfp4Op`].
pub trait LinearOp {
    /// `(rows, cols)`: output width and input width.
    fn shape(&self) -> (usize, usize);

    /// Dot product of weight row `row` with `x` (`[cols]`).
    fn dot(&self, row: usize, x: &[f32]) -> Result<f32>;

    /// `out[row] = dot(row, x)` for every row.
    fn matvec(&self, x: &[f32], out: &mut [f32]) -> Result<()> {
        let (rows, cols) = self.shape();
        check_matvec(rows, cols, x, out)?;
        for (row, o) in out.iter_mut().enumerate() {
            *o = self.dot(row, x)?;
        }
        Ok(())
    }
}

/// An MXFP4-quantized projection: E2M1 values with an E8M0 scale per 32 inputs.
///
/// F6 owns the HF-layout dequantization and repacking (`mxfp4.rs`); C4's routed
/// experts are the first consumer.
pub trait Mxfp4Op {
    /// `(rows, cols)`: output width and input width.
    fn shape(&self) -> (usize, usize);

    /// Dot product of weight row `row` with `x` (`[cols]`).
    fn dot(&self, row: usize, x: &[f32]) -> Result<f32>;

    /// `out[row] = dot(row, x)` for every row.
    fn matvec(&self, x: &[f32], out: &mut [f32]) -> Result<()> {
        let (rows, cols) = self.shape();
        check_matvec(rows, cols, x, out)?;
        for (row, o) in out.iter_mut().enumerate() {
            *o = self.dot(row, x)?;
        }
        Ok(())
    }
}

fn check_matvec(rows: usize, cols: usize, x: &[f32], out: &[f32]) -> Result<()> {
    ensure!(
        x.len() == cols,
        "nemochonk: matvec input has {} values, expected {cols}",
        x.len()
    );
    ensure!(
        out.len() == rows,
        "nemochonk: matvec output has {} slots, expected {rows}",
        out.len()
    );
    Ok(())
}

/// Environment variable naming the directory dumped tensors are written to.
pub const NEMO_DUMP_ENV: &str = "NEMO_DUMP";

fn dump_dir() -> Option<&'static str> {
    static DIR: OnceLock<Option<String>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var(NEMO_DUMP_ENV).ok())
        .as_deref()
}

static DUMP_STEP: AtomicUsize = AtomicUsize::new(0);

/// Whether `NEMO_DUMP` is set.
pub fn dump_enabled() -> bool {
    dump_dir().is_some()
}

/// The frozen dump file name: `<step>_<name>.f32`, step zero-padded to two digits.
pub fn dump_file_name(step: usize, name: &str) -> String {
    format!("{step:02}_{name}.f32")
}

/// Current dump step; [`dump_end_step`] advances it.
pub fn dump_step() -> usize {
    DUMP_STEP.load(Ordering::Relaxed)
}

/// Writes `data` as little-endian f32 to `$NEMO_DUMP/<step>_<name>.f32`.
///
/// A no-op when `NEMO_DUMP` is unset; I/O errors are ignored, like the other
/// per-tensor debug dumps in this crate.
pub fn dump(name: &str, data: &[f32]) {
    let Some(dir) = dump_dir() else {
        return;
    };
    let path = std::path::Path::new(dir).join(dump_file_name(dump_step(), name));
    let Ok(file) = std::fs::File::create(&path) else {
        return;
    };
    let mut f = std::io::BufWriter::new(file);
    for v in data {
        std::io::Write::write_all(&mut f, &v.to_le_bytes()).ok();
    }
}

/// Advances the dump step after one token or forward.
pub fn dump_end_step() {
    if dump_enabled() {
        DUMP_STEP.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compile-level check of the frozen surface: every type and entry point
    /// exists with the agreed shape and fails honestly until implemented.
    #[test]
    fn scaffold_interfaces_are_usable() {
        let cfg = NemoConfig::default();
        let mut model = NemoModel::new(cfg.clone());
        let mut st = NemoState::default();
        assert!(model.forward(&mut st, &[1, 2, 3]).is_err());
        assert!(model.forward_hidden(&mut st, &[1]).is_err());
        assert!(NemoModel::load(std::path::Path::new(".")).is_err());

        let x = vec![0.0f32; cfg.dim];
        let mut attn = AttnState::default();
        assert!(attention::forward(&cfg, &AttnW::default(), &x, &mut attn, 0, None).is_err());
        assert!(attention::forward(&cfg, &AttnW::default(), &x, &mut attn, 0, Some(&[0])).is_err());

        let mut gdp = GdpState::default();
        assert!(gdp::forward(&cfg, &GdpW::default(), &x, &mut gdp).is_err());

        let mut sel = [0u32; 8];
        assert!(indexer::select(&cfg, &IndexerW::default(), &x, &[], 0, &mut sel).is_err());

        assert!(moe::route(&cfg, &x).is_err());
        assert!(moe::forward(&cfg, &MoeW::default(), &x).is_err());
        assert!(ffn::forward(&cfg, &FfnW::default(), &x).is_err());

        let mut wide = WideResidual::default();
        assert!(wide.read().is_err());
        assert!(wide.write(&x).is_err());

        let mut mtp = MtpState::default();
        assert!(mtp.draft(&x, 0).is_err());
        let _: MtpW = MtpW::default();

        assert!(vision::embed_images(&cfg, &VisionW, &[], 0, 0).is_err());
    }

    #[test]
    fn dump_names_follow_the_frozen_format() {
        assert_eq!(dump_file_name(0, "embed"), "00_embed.f32");
        assert_eq!(dump_file_name(12, "attn_out"), "12_attn_out.f32");
    }

    #[test]
    fn traits_have_working_defaults() {
        struct Rows(Vec<Vec<f32>>);
        impl LinearOp for Rows {
            fn shape(&self) -> (usize, usize) {
                (self.0.len(), self.0.first().map_or(0, Vec::len))
            }
            fn dot(&self, row: usize, x: &[f32]) -> Result<f32> {
                Ok(self.0[row].iter().zip(x).map(|(w, x)| w * x).sum())
            }
        }
        let op = Rows(vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
        let mut out = [0.0f32; 2];
        op.matvec(&[1.0, 1.0], &mut out).unwrap();
        assert_eq!(out, [3.0, 7.0]);
        assert!(op.matvec(&[1.0], &mut out).is_err());
        assert!(op.matvec(&[1.0, 1.0], &mut out[..1]).is_err());
    }
}

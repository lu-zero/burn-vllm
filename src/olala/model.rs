//! End-to-end Olala CPU forward pass.
//!
//! One token is: L2-normalized embedding -> 36 blocks
//! (mixer -> geodesic -> MoE -> geodesic) -> output-head matvec. All arithmetic
//! is f32 with a single f32 accumulator per dot, matching the llama.cpp oracle.
//!
//! `OLALA_DUMP` (or `OLALA_DUMP_DIR`) enables oracle-compatible per-block dumps:
//! `block_XX_in.bin` and `final_hidden.bin`, each `int32[4] = (hidden, 2, 1, 1)`
//! followed by the f32 hidden of the first two tokens.
//!
//! Parity status: BF16 is strict-oracle-exact (logit cos >= 0.9998, argmax
//! [11, 0], 32/32 greedy tokens). Q8_0-safe2 drifts on the exact-dequant path
//! because ggml quantizes activations into 8-bit blocks before the dot.
//! `OLALA_Q8_DOTS=1` enables ggml-style activation quantization + integer dots
//! (default OFF, so the exact path stays byte-identical): worst hidden cosine
//! improves from 0.9952 to 0.9992 and token-0 logit cosine from 0.9947 to
//! 0.9993, but the near-tied token-1 argmax still flips 0 -> 1, so the q8
//! greedy chain is not yet exact. See `olala::q8dots` for A/B variants.

use crate::{
    olala::{
        OlalaConfig, geodesic::geodesic, mamba::mamba_forward, moe::moe_forward, q8dots,
        state::OlalaState, tpa::tpa_forward, util,
    },
    quant::{self, GgmlType},
};
use anyhow::{Result, ensure};
use model_loader::{Gguf, TensorInfo};
use rayon::prelude::*;
use std::{
    fs::{File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

/// The pinned GGUFs and their model-specific oracle files. The q8_0-safe2 and
/// bf16 greedy chains agree for the first 17 tokens and then diverge, so each
/// variant must be compared against its own reference.
pub const PINNED_Q8: &str = "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf";
pub const PINNED_BF16: &str = "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-bf16.gguf";
pub const REF_LOGITS_Q8: &str = "/tmp/opencode/olala-ref-logits-q8.bin";
pub const REF_LOGITS_BF16: &str = "/tmp/opencode/olala-ref-logits-bf16.bin";
pub const GREEDY_Q8: &str = "/tmp/opencode/olala-greedy-prefill-ids.txt";
pub const GREEDY_BF16: &str = "/tmp/opencode/olala-greedy-bf16-ids.txt";

/// Olala model bound to a memory-mapped GGUF.
pub struct Model<'a> {
    gguf: &'a Gguf,
    cfg: OlalaConfig,
    dump_dir: Option<PathBuf>,
}

impl<'a> Model<'a> {
    /// Load config from the GGUF and pick up the optional dump directory.
    pub fn new(gguf: &'a Gguf) -> Result<Self> {
        let cfg = OlalaConfig::from_gguf(gguf)?;
        Ok(Self::from_cfg(gguf, cfg))
    }

    /// Construct from an already parsed config (used by tests/tooling).
    pub fn from_cfg(gguf: &'a Gguf, cfg: OlalaConfig) -> Self {
        let dump_dir = std::env::var_os("OLALA_DUMP")
            .or_else(|| std::env::var_os("OLALA_DUMP_DIR"))
            .map(PathBuf::from);
        Self {
            gguf,
            cfg,
            dump_dir,
        }
    }

    pub fn config(&self) -> &OlalaConfig {
        &self.cfg
    }

    /// Run one token and return the (unnormalized, unpadded) logits.
    pub fn forward(&self, state: &mut OlalaState, token: u32) -> Result<Vec<f32>> {
        self.forward_dump(state, token, self.dump_dir.as_deref())
    }

    /// Like [`Model::forward`], but with an explicit dump directory. The oracle
    /// dumps hold the first two tokens of a sequence; later tokens are ignored.
    pub fn forward_dump(
        &self,
        state: &mut OlalaState,
        token: u32,
        dump_dir: Option<&Path>,
    ) -> Result<Vec<f32>> {
        ensure!(
            (token as usize) < self.cfg.vocab,
            "olala: token {token} >= vocab {}",
            self.cfg.vocab
        );
        if state.pos == 0 {
            state.reset(&self.cfg);
        }
        let pos = state.pos;
        let cfg = &self.cfg;
        let g = self.gguf;
        let all_dumps = std::env::var_os("OLALA_DUMP_ALL").is_some();

        // Embedding: llama.cpp's ggml_l2_norm, with NO sqrt(n) and no final norm.
        let emb = util::dequant_row(g, "token_embd.weight", token as usize)?;
        let sum_sq: f32 = emb.iter().map(|&v| v * v).sum();
        let norm = sum_sq.sqrt().max(1e-12);
        let mut x: Vec<f32> = emb.iter().map(|&v| v / norm).collect();

        let mut m_slot = 0usize;
        let mut v_slot = 0usize;
        for (layer, &is_v) in cfg.layer_types.iter().enumerate() {
            self.dump_hidden(dump_dir, pos, &format!("block_{layer:02}_in.bin"), &x)?;

            let mixer = if is_v {
                let out = tpa_forward(g, layer, &x, pos, &mut state.v[v_slot], cfg)?;
                v_slot += 1;
                out
            } else {
                let out = mamba_forward(g, layer, &x, &mut state.m[m_slot], cfg)?;
                m_slot += 1;
                out
            };
            if all_dumps {
                self.dump_hidden(
                    dump_dir,
                    pos,
                    &format!("q8d_mixer_out_{layer:02}.bin"),
                    &mixer,
                )?;
            }

            let p = format!("blk.{layer}.");
            let mix_scale = scalar(g, &format!("{p}geo_mixer_scale"))?;
            let mix_bias = scalar(g, &format!("{p}geo_mixer_bias"))?;
            let cur = geodesic(&x, &mixer, mix_scale, mix_bias, layer);
            if all_dumps {
                self.dump_hidden(
                    dump_dir,
                    pos,
                    &format!("q8d_geo_mix_out_{layer:02}.bin"),
                    &cur,
                )?;
            }

            if let Some(dir) = dump_dir {
                let sel = topk_ids(g, layer, &cur, cfg)?;
                self.dump_f32(
                    dir,
                    pos,
                    &format!("moe_topk_blk{layer:02}.bin"),
                    &sel,
                    cfg.moe_topk,
                )?;
            }
            let mlp = moe_forward(g, layer, &cur, cfg)?;
            if all_dumps {
                self.dump_hidden(dump_dir, pos, &format!("q8d_mlp_out_{layer:02}.bin"), &mlp)?;
            }
            let mlp_scale = scalar(g, &format!("{p}geo_mlp_scale"))?;
            let mlp_bias = scalar(g, &format!("{p}geo_mlp_bias"))?;
            x = geodesic(&cur, &mlp, mlp_scale, mlp_bias, layer);
            if all_dumps {
                self.dump_hidden(dump_dir, pos, &format!("q8d_l_out_{layer:02}.bin"), &x)?;
            }
        }
        debug_assert_eq!(m_slot, state.m.len());
        debug_assert_eq!(v_slot, state.v.len());

        self.dump_hidden(dump_dir, pos, "final_hidden.bin", &x)?;
        let logits = self.output_head(&x)?;
        state.pos = pos + 1;
        state.tokens.push(token);
        Ok(logits)
    }

    /// `output.weight @ x`, with one reusable dequant buffer. Numerically
    /// identical to `util::matvec2`, without 151936 temporary allocations/token.
    fn output_head(&self, x: &[f32]) -> Result<Vec<f32>> {
        let t = self.gguf.tensor("output.weight")?;
        matvec2_reuse(t, self.gguf.bytes(t), x)
    }

    fn dump_hidden(
        &self,
        dir: Option<&Path>,
        pos: usize,
        name: &str,
        hidden: &[f32],
    ) -> Result<()> {
        let Some(dir) = dir else { return Ok(()) };
        if pos > 1 {
            return Ok(());
        }
        self.dump_f32(dir, pos, name, hidden, self.cfg.hidden)
    }

    fn dump_f32(&self, dir: &Path, pos: usize, name: &str, vals: &[f32], n0: usize) -> Result<()> {
        if pos > 1 {
            return Ok(());
        }
        std::fs::create_dir_all(dir)?;
        let path = dir.join(name);
        let mut f = if pos == 0 {
            let mut f = File::create(&path)?;
            let dims = [n0 as i32, 2i32, 1i32, 1i32];
            f.write_all(bytemuck::cast_slice(&dims))?;
            f
        } else {
            OpenOptions::new().append(true).open(&path)?
        };
        f.write_all(bytemuck::cast_slice(vals))?;
        Ok(())
    }
}

/// Selected expert ids for this layer/token, in oracle dump format. Used for
/// diagnostics only: the production router lives in `olala::moe`.
fn topk_ids(g: &Gguf, layer: usize, x: &[f32], cfg: &OlalaConfig) -> Result<Vec<f32>> {
    let logits = util::matvec2(g, &format!("blk.{layer}.ffn_gate_inp.weight"), x)?;
    let bias = util::f32_vec(g, &format!("blk.{layer}.exp_probs_b"))?;
    let scores: Vec<f32> = logits
        .iter()
        .zip(&bias)
        .map(|(&l, &b)| 1.0 / (1.0 + (-l).exp()) + b)
        .collect();
    let mut used = vec![false; scores.len()];
    let mut out = Vec::with_capacity(cfg.moe_topk);
    for _ in 0..cfg.moe_topk {
        let mut best = None;
        let mut best_score = f32::NEG_INFINITY;
        for (e, &s) in scores.iter().enumerate() {
            if !used[e] && s > best_score {
                best = Some(e);
                best_score = s;
            }
        }
        let e = best.unwrap_or(0);
        used[e] = true;
        out.push(e as f32);
    }
    Ok(out)
}

fn scalar(g: &Gguf, name: &str) -> Result<f32> {
    let v = util::f32_vec(g, name)?;
    ensure!(!v.is_empty(), "olala: {name} has no values");
    Ok(v[0])
}

fn matvec2_reuse(t: &TensorInfo, raw: &[u8], x: &[f32]) -> Result<Vec<f32>> {
    ensure!(t.dims.len() == 2, "olala: output.weight dims {:?}", t.dims);
    let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
    ensure!(
        cols == x.len(),
        "olala: output.weight cols {cols} vs {}",
        x.len()
    );
    let (be, _) = t.ty.block();
    ensure!(cols % be == 0, "olala: output.weight row width {cols}");
    let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
    ensure!(raw.len() >= rows * rb, "olala: output.weight truncated");
    if q8dots::enabled() && q8dots::head_mode().enabled() {
        let y = match t.ty {
            GgmlType::Q8_0 if q8dots::q8_0_enabled() => {
                Some(q8dots::matvec_q8_0(raw, cols, rows, x, q8dots::head_mode()))
            }
            GgmlType::Q6K if q8dots::q6_k_enabled() => {
                Some(q8dots::matvec_q6_k(raw, cols, rows, x))
            }
            _ => None,
        };
        if let Some(y) = y {
            return Ok(y.map_err(anyhow::Error::msg)?);
        }
    }
    if util::fused_enabled() && util::fused_supported(t.ty) {
        return Ok((0..rows)
            .into_par_iter()
            .with_min_len(crate::olala::util::rayon_min_len())
            .map(|r| util::dot_row(t.ty, &raw[r * rb..(r + 1) * rb], x))
            .collect());
    }
    // 151936 output rows per token: parallelize with one reusable scratch row per
    // worker. Per-row dequant and single-accumulator dot order are unchanged.
    Ok((0..rows)
        .into_par_iter()
        .map_init(
            || vec![0.0f32; cols],
            |w, r| {
                quant::dequant(t.ty, &raw[r * rb..(r + 1) * rb], w);
                let mut acc = 0.0f32;
                for (&a, &b) in w.iter().zip(x) {
                    acc += a * b;
                }
                acc
            },
        )
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn cfg(n_layers: usize) -> OlalaConfig {
        OlalaConfig {
            n_layers,
            hidden: 8,
            vocab: 16,
            layer_types: (0..n_layers).map(|i| i % 4 == 3).collect(),
            ssm_inner: 8,
            ssm_state: 4,
            ssm_dtrank: 2,
            ssm_headdim: 2,
            ssm_mimo_r: 2,
            ssm_n_ang: 1,
            ..Default::default()
        }
    }

    /// Read an oracle binary: `int32 n, int32 v, f32[n*v]` or
    /// `int32[4] dims, f32[...]`.
    fn read_dump(path: &Path, want: Option<[i32; 4]>) -> Option<(Vec<i32>, Vec<f32>)> {
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() < 16 {
            return None;
        }
        let mut head = Vec::new();
        for i in 0..4 {
            head.push(i32::from_le_bytes(
                bytes[4 * i..4 * i + 4].try_into().unwrap(),
            ));
        }
        if let Some(want) = want {
            if head.as_slice() != want {
                eprintln!("skipping {}: header {head:?} != {want:?}", path.display());
                return None;
            }
        }
        let vals = bytes[16..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        Some((head, vals))
    }

    /// Logit binary: `int32 n_tokens, int32 n_vocab, f32[n*v]`.
    fn read_logits(path: &Path) -> Option<(usize, usize, Vec<f32>)> {
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() < 8 {
            return None;
        }
        let n = i32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let v = i32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let vals = bytes[8..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        Some((n, v, vals))
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    #[test]
    fn layer_slot_covers_every_block_of_the_pinned_pattern() {
        // MMMM V MMMM V ... : 29 M + 7 V, V at 4,9,...,34.
        let types: Vec<bool> = (0..36).map(|i| i >= 4 && (i - 4) % 5 == 0).collect();
        let cfg = OlalaConfig {
            n_layers: 36,
            layer_types: types.clone(),
            ssm_inner: 8,
            ssm_dtrank: 2,
            ssm_state: 4,
            ssm_headdim: 2,
            ssm_mimo_r: 2,
            ssm_n_ang: 1,
            ..Default::default()
        };
        let st = OlalaState::new(&cfg);
        assert_eq!(st.m.len(), 29);
        assert_eq!(st.v.len(), 7);
        for (i, &is_v) in types.iter().enumerate() {
            let (got_v, slot) = OlalaState::layer_slot(&cfg, i).unwrap();
            assert_eq!(got_v, is_v, "layer {i}");
            if is_v {
                assert!(slot < st.v.len());
            } else {
                assert!(slot < st.m.len());
            }
        }
    }

    #[test]
    fn model_state_mapping_without_a_model_file() {
        // `Model::new` needs a GGUF, but the forward's layer-to-state mapping
        // is pure config data and can be checked independently.
        let cfg = cfg(8);
        let st = OlalaState::new(&cfg);
        assert_eq!(st.m.len(), 6);
        assert_eq!(st.v.len(), 2);
        assert_eq!(OlalaState::layer_slot(&cfg, 3), Some((true, 0)));
        assert_eq!(OlalaState::layer_slot(&cfg, 7), Some((true, 1)));
        assert_eq!(OlalaState::layer_slot(&cfg, 8), None);
    }

    fn check_logits(model_path: &str, ref_path: &str, strict: bool) -> bool {
        let variants = [(model_path, ref_path)];
        let mut checked = false;
        for (model_path, ref_path) in variants {
            let path = Path::new(model_path);
            let r = Path::new(ref_path);
            if !path.exists() || !r.exists() {
                eprintln!("skipping: {model_path} or {ref_path} not installed");
                continue;
            }
            let Some((n, v, want)) = read_logits(r) else {
                eprintln!("skipping malformed reference {ref_path}");
                continue;
            };
            let g = Gguf::open(path).unwrap();
            let model = Model::new(&g).unwrap();
            assert_eq!((n, v), (2, model.config().vocab), "{ref_path} header");
            assert_eq!(want.len(), n * v);
            let mut st = OlalaState::new(model.config());
            let mut ours = Vec::new();
            for &t in &[9707u32, 1879] {
                ours.push(model.forward(&mut st, t).unwrap());
            }
            assert_eq!(st.pos, 2);
            assert_eq!(st.tokens, vec![9707, 1879]);
            if let Ok(path) = std::env::var("OLALA_LOGITS_OUT") {
                let mut bytes =
                    Vec::with_capacity(8 + 4 * ours.iter().map(Vec::len).sum::<usize>());
                bytes.extend_from_slice(&(ours.len() as i32).to_le_bytes());
                bytes.extend_from_slice(&(v as i32).to_le_bytes());
                for row in &ours {
                    for &v in row {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
                std::fs::write(path, bytes).unwrap();
            }
            let mut bad = Vec::new();
            for t in 0..n {
                let a = &want[t * v..(t + 1) * v];
                let b = &ours[t];
                let cos = cosine(a, b);
                println!(
                    "{ref_path} token {t}: cos {cos:.7} argmax {} / {}",
                    argmax(a),
                    argmax(b)
                );
                if strict || q8dots::enabled() {
                    if cos < 0.999 {
                        bad.push(format!("{ref_path} token {t} cos {cos} < 0.999"));
                    }
                    if argmax(a) != argmax(b) {
                        bad.push(format!("{ref_path} token {t} argmax mismatch"));
                    }
                    if argmax(b) != if t == 0 { 11 } else { 0 } {
                        bad.push(format!(
                            "{ref_path} token {t} unexpected argmax {}",
                            argmax(b)
                        ));
                    }
                } else {
                    // Diagnostic only: exact-dequant q8_0 dots drift; with
                    // OLALA_Q8_DOTS=1 this becomes a strict parity gate.
                    eprintln!(
                        "known q8 divergence at token {t}: cos {cos:.7} argmax {} / {}",
                        argmax(a),
                        argmax(b)
                    );
                }
            }
            assert!(bad.is_empty(), "{}", bad.join("; "));
            checked = true;
        }
        checked
    }

    #[test]
    fn pinned_bf16_logits_match_reference() {
        // Skip cleanly on hosts without the pinned GGUF/oracle files (e.g. CI).
        if !check_logits(PINNED_BF16, REF_LOGITS_BF16, true) {
            eprintln!("skipping: bf16 GGUF or logits reference not installed");
        }
    }

    /// Diagnostic, not a parity gate: see module docs for the q8_0 drift investigation.
    #[test]
    fn pinned_q8_logits_known_divergence() {
        if !check_logits(PINNED_Q8, REF_LOGITS_Q8, false) {
            eprintln!("skipping: q8 GGUF or logits reference not installed");
        }
    }

    fn check_hidden(model_path: &str, dump_ref: &str, tag: &str, strict: bool) -> bool {
        let path = Path::new(model_path);
        let dump_ref = Path::new(dump_ref);
        if !path.exists() || !dump_ref.exists() {
            eprintln!("skipping: olala GGUF or oracle block dumps not installed");
            return false;
        }
        let dir = PathBuf::from(format!(
            "/tmp/opencode/olala-dump-ours-{}-{}",
            tag,
            std::process::id()
        ));
        let g = Gguf::open(path).unwrap();
        let model = Model::new(&g).unwrap();
        let mut st = OlalaState::new(model.config());
        for &t in &[9707u32, 1879] {
            model.forward_dump(&mut st, t, Some(&dir)).unwrap();
        }
        let hidden = model.config().hidden;
        let mut worst = (1.0f64, 0usize, 0usize);
        for layer in 0..model.config().n_layers {
            let name = format!("block_{layer:02}_in.bin");
            let Some((_, want)) = read_dump(&dump_ref.join(&name), Some([hidden as i32, 2, 1, 1]))
            else {
                continue;
            };
            let Some((_, got)) = read_dump(&dir.join(&name), Some([hidden as i32, 2, 1, 1])) else {
                panic!("missing our dump {}", dir.join(&name).display());
            };
            assert_eq!(want.len(), 2 * hidden);
            assert_eq!(got.len(), 2 * hidden);
            for t in 0..2 {
                let cos = cosine(
                    &want[t * hidden..(t + 1) * hidden],
                    &got[t * hidden..(t + 1) * hidden],
                );
                if cos < worst.0 {
                    worst = (cos, layer, t);
                }
                println!("{tag} block {layer:02} token {t}: cos {cos:.7}");
            }
        }
        eprintln!(
            "{tag} worst block hidden cos {:.7} at block {} token {}",
            worst.0, worst.1, worst.2
        );
        if strict || q8dots::enabled() {
            assert!(worst.0 >= 0.997, "{tag} block hidden cos {worst:?} < 0.997");
        } else {
            eprintln!("known q8 hidden divergence: worst cos {:.7}", worst.0);
        }
        true
    }

    /// `/tmp/opencode/olala-dump-ref` was captured from the bf16 GGUF; the q8
    /// reference was regenerated with `OLALA_DUMP_DIR` on the q8_0-safe2 GGUF.
    const DUMP_REF_BF16: &str = "/tmp/opencode/olala-dump-ref";
    const DUMP_REF_Q8: &str = "/tmp/opencode/olala-dump-q8ref";

    #[test]
    fn pinned_bf16_block_hidden_match_oracle_dump() {
        if !check_hidden(PINNED_BF16, DUMP_REF_BF16, "bf16", true) {
            eprintln!("skipping: bf16 GGUF or oracle block dumps not installed");
        }
    }

    /// Diagnostic, not a parity gate: see module docs for the q8_0 drift investigation.
    #[test]
    fn pinned_q8_block_hidden_known_divergence() {
        if !check_hidden(PINNED_Q8, DUMP_REF_Q8, "q8", false) {
            eprintln!("skipping: q8 GGUF or oracle block dumps not installed");
        }
    }

    /// Slow state-carry check; run with `OLALA_GREEDY_TEST=1 cargo test`.
    #[test]
    fn pinned_greedy_chains_match_repeated_prefill_oracles() {
        if std::env::var_os("OLALA_GREEDY_TEST").is_none() {
            eprintln!("skipping slow greedy chain (set OLALA_GREEDY_TEST=1)");
            return;
        }
        let variants = [(PINNED_Q8, GREEDY_Q8), (PINNED_BF16, GREEDY_BF16)];
        let mut checked = false;
        for (model_path, golden_path) in variants {
            let path = Path::new(model_path);
            let golden = Path::new(golden_path);
            if !path.exists() || !golden.exists() {
                eprintln!("skipping: {model_path} or {golden_path} not installed");
                continue;
            }
            let want: Vec<u32> = std::fs::read_to_string(golden)
                .unwrap()
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            let g = Gguf::open(path).unwrap();
            let model = Model::new(&g).unwrap();
            let mut st = OlalaState::new(model.config());
            let mut logits = Vec::new();
            for &t in &[9707u32, 1879] {
                logits = model.forward(&mut st, t).unwrap();
            }
            for (i, &expect) in want.iter().enumerate() {
                let next = argmax(&logits) as u32;
                assert_eq!(
                    next, expect,
                    "{model_path}: first divergent token at step {i}: {next} != {expect}"
                );
                if i + 1 < want.len() {
                    logits = model.forward(&mut st, next).unwrap();
                }
            }
            checked = true;
        }
        assert!(checked, "skipping: no olala GGUF/greedy oracles installed");
    }
}

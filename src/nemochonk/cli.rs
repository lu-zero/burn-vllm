//! Command-line entry point for NemoChonk checkpoint directories (C9 owner).
//!
//! A NemoChonk checkpoint is a directory (`params.json` plus the consolidated
//! safetensors index), not a GGUF, so `main` checks [`is_checkpoint`] before
//! opening the GGUF and routes the directory here. Generation reuses the shared
//! CLI flags: `--prompt`, `-n`, `--ctx`, `--chunk`, the sampling flags and
//! `--serve`.
//!
//! The checkpoint's `tekken.json` cannot be read in this branch: Tekken
//! tokenizers live on `tekken-tokenizer` (PR #119). Until that lands, a prompt
//! is either token ids from `NEMO_PROMPT_IDS`, or text encoded with a Hugging
//! Face `tokenizer.json` passed via `--tokenizer`; with neither, the model still
//! runs end to end and prints token ids.

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use lm_loader::models::nemochonk::INDEX_FILE;

use crate::{Cli, CpuAdapter, cpu_options, generate, sampler, server, tokenizer};

use super::{NemoModel, NemoState};

/// Whether `path` is a NemoChonk checkpoint directory: `params.json` plus the
/// consolidated safetensors index. `main` checks this before any GGUF open, so
/// a checkpoint directory never reaches the GGUF loader.
pub fn is_checkpoint(path: &Path) -> bool {
    path.is_dir() && path.join("params.json").is_file() && path.join(INDEX_FILE).is_file()
}

/// The checkpoint tokenizer, when this build can read one.
fn load_tokenizer(dir: &Path, args: &Cli) -> Result<Option<tokenizer::Tokenizer>> {
    if let Some(path) = &args.tokenizer {
        return Ok(Some(tokenizer::Tokenizer::from_hf_json(path)?));
    }
    let tekken = dir.join("tekken.json");
    if tekken.is_file() {
        eprintln!(
            "nemochonk: {} is a Tekken tokenizer, which this build cannot read (branch \
             tekken-tokenizer, PR #119); pass --tokenizer <tokenizer.json> or set NEMO_PROMPT_IDS",
            tekken.display()
        );
    }
    Ok(None)
}

/// Prompt token ids: `NEMO_PROMPT_IDS` wins (the other CPU paths' escape hatch),
/// otherwise the text is encoded with the loaded tokenizer.
fn prompt_ids(tok: Option<&tokenizer::Tokenizer>, text: &str) -> Result<Vec<u32>> {
    let env = std::env::var("NEMO_PROMPT_IDS").ok();
    prompt_ids_from(env.as_deref(), tok, text)
}

fn prompt_ids_from(
    ids: Option<&str>,
    tok: Option<&tokenizer::Tokenizer>,
    text: &str,
) -> Result<Vec<u32>> {
    if let Some(ids) = ids {
        return Ok(ids
            .split(',')
            .filter_map(|t| t.trim().parse::<u32>().ok())
            .collect());
    }
    let tok = tok.context(
        "nemochonk: no tokenizer; pass --tokenizer <tokenizer.json> or set NEMO_PROMPT_IDS",
    )?;
    tok.encode(text)
}

/// Runs a NemoChonk checkpoint directory: prefill then sampled decode, or the
/// OpenAI-compatible server with `--serve`.
pub fn run(args: &Cli) -> Result<()> {
    let dir = args
        .model
        .as_deref()
        .context("nemochonk: --model <checkpoint dir> is required")?;
    let mut model = NemoModel::load(dir)?;
    let cfg = model.cfg.clone();
    eprintln!(
        "nemochonk CPU: {} slots, dim {}, {} heads x {}, vocab {}",
        cfg.n_layers, cfg.dim, cfg.n_heads, cfg.head_dim, cfg.vocab
    );
    let tok = load_tokenizer(dir, args)?;

    // The MTP head is a C7 hook the C8 assembly leaves empty, and the
    // speculative loop needs its weights in an MtpState; like the GPU path for
    // a GGUF without an MTP block, the flag is accepted but decodes plainly.
    if args.mtp > 0 {
        eprintln!(
            "warning: --mtp needs the checkpoint's MTP head, which is not loaded; \
             decoding plainly"
        );
    }

    if let Some(addr) = args.serve {
        let tok =
            tok.context("nemochonk: --serve needs a tokenizer; pass --tokenizer <tokenizer.json>")?;
        // The server calls the runner through `&self`; the decoder needs
        // `&mut`, so the model is interior-mutable on the one engine thread.
        return server::serve_cpu(
            CpuAdapter {
                model: std::cell::RefCell::new(model),
                new_state: |m: &std::cell::RefCell<NemoModel>| {
                    NemoState::new(&m.borrow().cfg).expect("nemochonk: state for a loaded model")
                },
                prefill: |m, st, chunk| m.borrow_mut().forward(st, chunk),
                decode: |m, st, t| m.borrow_mut().forward(st, &[t]),
            },
            tok,
            cpu_options(args, addr, "burn-vllm-nemochonk"),
        );
    }

    let mut sampler = sampler::Sampler::new(args.sampling());
    let stop: Vec<u32> = tok.iter().map(|t| t.eos).collect();
    for raw_prompt in &args.prompts {
        let prompt = prompt_ids(tok.as_ref(), raw_prompt)?;
        ensure!(!prompt.is_empty(), "nemochonk: empty prompt");
        let mut st = NemoState::new(&cfg)?;

        let started = Instant::now();
        let mut logits = Vec::new();
        for chunk in prompt.chunks(args.chunk.max(1)) {
            logits = model.forward(&mut st, chunk)?;
        }
        let prefill = started.elapsed();

        let mut printer = generate::TokenPrinter::default();
        let decode = Instant::now();
        let mut generated = 0usize;
        for _ in 0..args.n {
            if st.pos >= args.ctx {
                eprintln!("nemochonk: context limit {} reached", args.ctx);
                break;
            }
            let next = sampler.sample(&logits);
            if stop.contains(&next) {
                break;
            }
            match tok.as_ref() {
                Some(t) => printer.push(&t.token_bytes(next), &mut std::io::stdout())?,
                None => {
                    print!("{next} ");
                    std::io::stdout().flush()?;
                }
            }
            generated += 1;
            logits = model.forward(&mut st, &[next])?;
        }
        println!();
        let decode_secs = decode.elapsed().as_secs_f64();
        eprintln!(
            "prefill: {} tok in {:.2}s ({:.1} tok/s) | decode: {} tok in {:.2}s ({:.2} tok/s)",
            prompt.len(),
            prefill.as_secs_f64(),
            prompt.len() as f64 / prefill.as_secs_f64().max(1e-9),
            generated,
            decode_secs,
            generated as f64 / decode_secs.max(1e-9),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_checkpoint_directories() {
        let dir = std::env::temp_dir().join(format!(
            "nemochonk-cli-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(
            !is_checkpoint(&dir),
            "an empty directory is not a checkpoint"
        );
        std::fs::write(dir.join("params.json"), "{}").unwrap();
        assert!(
            !is_checkpoint(&dir),
            "params.json alone is not a checkpoint"
        );
        std::fs::write(dir.join(INDEX_FILE), "{}").unwrap();
        assert!(is_checkpoint(&dir), "params.json + index is a checkpoint");
        assert!(
            !is_checkpoint(&dir.join("params.json")),
            "a file is never a checkpoint"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn prompt_ids_prefer_the_environment() {
        assert_eq!(
            prompt_ids_from(Some("1, 2,3"), None, "ignored").unwrap(),
            [1, 2, 3]
        );
        assert!(prompt_ids_from(None, None, "text").is_err());
    }
}

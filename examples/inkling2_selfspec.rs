//! Inkling-2 self-speculative decoding experiment.
//!
//! Reproduces `spec_decode` from TarunTomar122/inkling-selfspec
//! (`code/inkling2_specdec.py`, arm `specp1:12:3.0:look2x15`) on this port: the draft
//! is the same checkpoint at **1 loop** with the `inkling-selfspec-p1-draft` LoRA
//! adapter (plus free copy spans from the prompt/answer), the verifier is the
//! untouched **3-loop** model, and a whole draft block is checked in ONE batched
//! forward that keeps the longest matching prefix plus the verifier's own token.
//! Every committed token is one the 3-loop model would have chosen greedily, so the
//! output must match plain decoding token for token.
//!
//! Runs on the CPU; benchmarks on this host use at most 32 Rayon threads:
//! `RAYON_NUM_THREADS=32 cargo run --release --example inkling2_selfspec -- ...`.
//!
//! ```sh
//! cargo run --release --example inkling2_selfspec -- \
//!     --model /mnt/models/inkling2-mini-apex-gguf/Inkling-2-Mini-APEX-Balanced.gguf \
//!     --lora /mnt/models/tarat122-inkling-selfspec-p1-draft --n 24
//! ```

#[path = "../src/cpu_moe.rs"]
mod cpu_moe;
#[path = "../src/fused.rs"]
mod fused;
#[path = "../src/inkling2.rs"]
mod inkling2;
#[path = "../src/inkling2_lora.rs"]
mod inkling2_lora;
#[path = "../src/quant.rs"]
mod quant;
#[path = "../src/sampler.rs"]
mod sampler;
#[path = "../src/tokenizer.rs"]
mod tokenizer;
#[path = "../src/vec.rs"]
mod vec;

use anyhow::{Context, Result, bail};
use inkling2::{Model, State};
use inkling2_lora::Lora;
use lm_loader::Gguf;
use std::path::PathBuf;
use std::time::{Duration, Instant};

struct Opts {
    model: PathBuf,
    lora: Option<PathBuf>,
    prompt: String,
    n: usize,
    max_draft: usize,
    margin: f32,
    copy_max: usize,
    look_min: usize,
    debug: bool,
    raw: bool,
    parity: usize,
    ids_only: bool,
    baseline_only: bool,
}

impl Opts {
    fn parse() -> Result<Self> {
        let mut o = Self {
            model: PathBuf::from(
                "/mnt/models/inkling2-mini-apex-gguf/Inkling-2-Mini-APEX-Balanced.gguf",
            ),
            lora: None,
            prompt: "The capital of France is".into(),
            n: 16,
            max_draft: 12,
            margin: 3.0,
            copy_max: 15,
            look_min: 2,
            debug: false,
            raw: false,
            parity: 4,
            ids_only: false,
            baseline_only: false,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut val = || args.next().context(format!("{arg} needs a value"));
            match arg.as_str() {
                "--model" => o.model = val()?.into(),
                "--lora" => o.lora = Some(val()?.into()),
                "--prompt" => o.prompt = val()?,
                "--n" => o.n = val()?.parse()?,
                "--max-draft" => o.max_draft = val()?.parse()?,
                "--margin" => o.margin = val()?.parse()?,
                "--copy-max" => o.copy_max = val()?.parse()?,
                "--look-min" => o.look_min = val()?.parse()?,
                "--debug" => o.debug = true,
                "--raw" => o.raw = true,
                "--parity" => o.parity = val()?.parse()?,
                "--ids-only" => o.ids_only = true,
                "--baseline-only" => o.baseline_only = true,
                other => bail!("unknown argument {other}"),
            }
        }
        Ok(o)
    }
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap()
}

/// top-1 minus top-2 logit.
/// Longest suffix match (4, 3, then 2 tokens, but at least `min_n`) in the earlier text, up
/// to `max` following tokens: the "free copy" proposal of the router arm.
fn copy_span(history: &[u32], min_n: usize, max: usize) -> Vec<u32> {
    for n in [4usize, 3, 2] {
        if n < min_n || history.len() < n + 1 {
            continue;
        }
        let suffix = &history[history.len() - n..];
        for p in (0..history.len() - n).rev() {
            if history[p..p + n] == suffix[..] {
                let end = (p + n + max).min(history.len());
                return history[p + n..end].to_vec();
            }
        }
    }
    Vec::new()
}

fn top1_margin(v: &[f32]) -> (u32, f32) {
    let (mut i1, mut v1, mut v2) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() {
        if x > v1 {
            v2 = v1;
            v1 = x;
            i1 = i;
        } else if x > v2 {
            v2 = x;
        }
    }
    (i1 as u32, v1 - v2)
}

#[derive(Default)]
struct Stats {
    rounds: usize,
    draft_rounds: usize,
    lookup_rounds: usize,
    drafted: usize,
    draft_accepted: usize,
    lookup_proposed: usize,
    lookup_accepted: usize,
    emitted: usize,
    verify_calls: usize,
    verify_tokens: usize,
    draft_forwards: usize,
    catchup_forwards: usize,
    draft_time: Duration,
    verify_time: Duration,
    prefill_time: Duration,
}

fn main() -> Result<()> {
    let o = Opts::parse()?;
    let g = Gguf::open(&o.model).with_context(|| format!("open {}", o.model.display()))?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let text = if o.raw {
        o.prompt.clone()
    } else {
        format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            o.prompt
        )
    };
    let prompt = tok.encode(&text)?;
    if o.ids_only {
        println!("{prompt:?}");
        return Ok(());
    }
    if o.debug {
        eprintln!("prompt ids: {prompt:?}");
    }
    if prompt.is_empty() {
        bail!("empty prompt");
    }

    let lora = match &o.lora {
        Some(dir) => Some(Lora::load(dir)?),
        None => None,
    };
    let adapter = lora
        .as_ref()
        .map(|l| format!("{} modules, scale {}", l.modules(), l.scale()))
        .unwrap_or_else(|| "none".into());
    let has_lora = lora.is_some();
    let model = match lora {
        Some(l) => Model::new(&g)?.with_lora(l),
        None => Model::new(&g)?,
    };
    let cfg = model.config().clone();
    eprintln!(
        "inkling2: {} layers, loops {}..{} x{}, adapter {}",
        cfg.n_layers, cfg.loop_start, cfg.loop_end, cfg.loop_passes, adapter,
    );

    // Parity: the batched forward must reproduce the sequential path token by token.
    {
        let check = &prompt[..prompt.len().min(o.parity)];
        let mut seq_state = State::new(&cfg);
        let mut seq = Vec::new();
        for &t in check {
            seq.push(model.forward(&mut seq_state, t)?);
        }
        let mut bat_state = State::new(&cfg);
        let t0 = Instant::now();
        let bat = model.forward_batch(&mut bat_state, check)?;
        let bat_s = t0.elapsed();
        let max_diff = seq
            .iter()
            .zip(&bat)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
            .fold(0.0f32, f32::max);
        let top1 = seq
            .iter()
            .zip(&bat)
            .filter(|(a, b)| argmax(a) == argmax(b))
            .count();
        eprintln!(
            "batch parity on {} tokens: max |diff| {max_diff:.3e}, top-1 {top1}/{}, \
             batch {:.2}s",
            check.len(),
            seq.len(),
            bat_s.as_secs_f64(),
        );
    }

    // --- Plain 3-loop greedy decoding (baseline) ---
    let mut base_state = State::new(&cfg);
    let t0 = Instant::now();
    let mut logits = model
        .forward_batch(&mut base_state, &prompt)?
        .pop()
        .unwrap();
    let prefill = t0.elapsed();
    let decode_start = Instant::now();
    let mut baseline = Vec::with_capacity(o.n);
    for _ in 0..o.n {
        let t = argmax(&logits);
        baseline.push(t);
        logits = model.forward(&mut base_state, t)?;
    }
    let baseline_time = decode_start.elapsed();
    let text_out: String = baseline
        .iter()
        .map(|&t| String::from_utf8_lossy(&tok.token_bytes(t)).into_owned())
        .collect();
    eprintln!(
        "baseline: prompt {} tokens in {:.2}s; {} tokens in {:.2}s ({:.2} tok/s)",
        prompt.len(),
        prefill.as_secs_f64(),
        o.n,
        baseline_time.as_secs_f64(),
        o.n as f64 / baseline_time.as_secs_f64().max(1e-9),
    );
    eprintln!("  text: {text_out:?}");
    println!("{text_out}");
    if o.baseline_only {
        return Ok(());
    }

    // --- Their algorithm: 1-loop + LoRA draft cache, batched 3-loop verify ---
    // Mirrors code/inkling2_specdec.py: spec_decode with SpecArm(K=12, tau=3.0,
    // look2-4x15). The verifier checks a whole block in one forward and keeps the
    // longest matching prefix plus its own next token.
    let max_new = o.n + 1; // `toks` includes the first token, like their max_new
    let mut st_v = State::new(&cfg);
    let logits = model.forward_batch(&mut st_v, &prompt)?.pop().unwrap();
    let mut toks = vec![argmax(&logits)];
    let mut pending: Vec<u32> = prompt.clone();
    pending.push(toks[0]);
    let mut st_d = State::new(&cfg);
    let mut history = prompt.clone();
    history.push(toks[0]);
    let mut stats = Stats::default();
    let t_spec = Instant::now();
    while toks.len() < max_new {
        let room = max_new - toks.len() - 1;
        let kmax = o.max_draft.min(room);
        let mut props: Vec<u32> = Vec::new();
        let mut is_look = false;
        let hit = copy_span(&history, o.look_min, o.copy_max);
        if !hit.is_empty() && room > 0 {
            is_look = true;
            props.extend_from_slice(&hit[..hit.len().min(room)]);
            stats.lookup_rounds += 1;
        }
        let mut marks: Vec<inkling2::Mark> = Vec::new();
        if !is_look && kmax > 0 {
            stats.draft_rounds += 1;
            let first = stats.draft_rounds == 1;
            // Catch the draft cache up on every pending token in one batched forward;
            // its last row is the distribution d_1 comes from.
            let c0 = Instant::now();
            let rows = model.forward_batch_opts(&mut st_d, &pending, 1, has_lora)?;
            let catch = c0.elapsed();
            stats.catchup_forwards += pending.len();
            pending.clear();
            if first {
                stats.prefill_time += catch;
            } else {
                stats.draft_time += catch;
            }
            let mut dl = rows.into_iter().last().unwrap();
            marks.push(st_d.mark());
            let d0 = Instant::now();
            for _ in 0..kmax {
                let (d, margin) = top1_margin(&dl);
                props.push(d);
                if margin < o.margin || props.len() == kmax {
                    break;
                }
                dl = model.forward_opts(&mut st_d, d, 1, has_lora)?;
                stats.draft_forwards += 1;
                marks.push(st_d.mark());
            }
            stats.drafted += props.len();
            stats.draft_time += d0.elapsed();
        }
        let kk = props.len();
        stats.rounds += 1;

        // Verify the block in one forward: row i decides toks[i] / props[i-1].
        let v0 = Instant::now();
        let vmark = st_v.mark();
        let mut input = Vec::with_capacity(kk + 1);
        input.push(toks[toks.len() - 1]);
        input.extend_from_slice(&props);
        let rows = model.forward_batch(&mut st_v, &input)?;
        stats.verify_calls += 1;
        stats.verify_tokens += rows.len();
        let target: Vec<u32> = rows.iter().map(|r| argmax(r)).collect();
        let mut a = 0;
        while a < kk && props[a] == target[a] {
            a += 1;
        }
        let mut emitted = props[..a].to_vec();
        emitted.push(target[a]);
        stats.emitted += emitted.len();
        st_v.rewind_to(vmark, a + 1);
        if kk > 0 && !is_look {
            stats.draft_accepted += a;
            let keep = if a < kk { a } else { marks.len() - 1 };
            let m = marks.swap_remove(keep);
            st_d.rewind(m);
            pending = if a < kk {
                vec![target[a]]
            } else {
                vec![props[kk - 1], target[a]]
            };
        } else {
            if is_look {
                stats.lookup_proposed += kk;
                stats.lookup_accepted += a;
            }
            pending.extend_from_slice(&emitted);
        }
        stats.verify_time += v0.elapsed();
        if o.debug {
            eprintln!(
                "round {} {}: {} props, {} accepted, emitted [{}]",
                stats.rounds - 1,
                if is_look { "look" } else { "draft" },
                kk,
                a,
                emitted
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(" "),
            );
        }
        for &t in &emitted {
            toks.push(t);
            history.push(t);
        }
        st_v.forget_marks();
        st_d.forget_marks();
    }
    let spec_time = t_spec.elapsed();

    let same = toks[..o.n] == baseline[..];
    if o.debug {
        eprintln!("baseline ids: {baseline:?}");
        eprintln!("spec ids:     {:?} (toks[0] = {})", &toks[..o.n], toks[0]);
    }
    eprintln!(
        "spec:     {} tokens in {:.2}s ({:.2} tok/s), matches plain decoding: {}",
        o.n,
        spec_time.as_secs_f64(),
        o.n as f64 / spec_time.as_secs_f64().max(1e-9),
        same,
    );
    eprintln!(
        "  rounds {} ({} draft, {} lookup): drafted {:.2}/round ({:.0}% accepted), \
         lookup {:.2}/round ({:.0}% accepted), emitted {:.2}/round",
        stats.rounds,
        stats.draft_rounds,
        stats.lookup_rounds,
        stats.drafted as f64 / stats.draft_rounds.max(1) as f64,
        100.0 * stats.draft_accepted as f64 / stats.drafted.max(1) as f64,
        stats.lookup_proposed as f64 / stats.lookup_rounds.max(1) as f64,
        100.0 * stats.lookup_accepted as f64 / stats.lookup_proposed.max(1) as f64,
        stats.emitted as f64 / stats.rounds as f64,
    );
    eprintln!(
        "  time: draft {:.2}s ({} fwd), verify {:.2}s ({} calls, {:.2} tokens/call); \
         {:.0} ms/draft fwd, {:.0} ms/verify token; draft prefill {:.2}s",
        stats.draft_time.as_secs_f64(),
        stats.draft_forwards,
        stats.verify_time.as_secs_f64(),
        stats.verify_calls,
        stats.verify_tokens as f64 / stats.verify_calls.max(1) as f64,
        1e3 * stats.draft_time.as_secs_f64() / stats.draft_forwards.max(1) as f64,
        1e3 * stats.verify_time.as_secs_f64() / stats.verify_tokens.max(1) as f64,
        stats.prefill_time.as_secs_f64(),
    );
    Ok(())
}

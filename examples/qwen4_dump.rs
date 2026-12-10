//! Qwen4 (`qwen4exp`) CPU forward dump for oracle comparison.
//!
//! Runs the 5-token prompt through the CPU port and writes the traced tensors
//! in the same compact JSON shape as `/tmp/opencode/qwen4-oracle/oracle.json`
//! (sum + first 3 + last 3 values per tensor), so `compare.py` can diff it.
//!
//! ```sh
//! RAYON_NUM_THREADS=32 cargo run --release --example qwen4_dump -- \
//!     --model /mnt/models/mudler-Qwen4-35B-A3B-APEX-GGUF/Qwen4-35B-A3B-APEX-I-Quality.gguf \
//!     --out /tmp/qwen4-port.json
//! ```
//!
//! The main binary pulls in the CubeCL backends, which do not build in this
//! environment, so the example includes the CPU modules it needs directly.

#[path = "../src/cpu_moe.rs"]
#[allow(dead_code, clippy::all)]
mod cpu_moe;
#[path = "../src/qwen4.rs"]
mod qwen4;
#[path = "../src/quant.rs"]
#[allow(dead_code, unused_imports, clippy::all)]
mod quant;
#[path = "../src/vec.rs"]
#[allow(dead_code, clippy::all)]
mod vec;

use lm_loader::Gguf;
use qwen4::{Model, State};
use std::path::PathBuf;

const DEFAULT_MODEL: &str =
    "/mnt/models/mudler-Qwen4-35B-A3B-APEX-GGUF/Qwen4-35B-A3B-APEX-I-Quality.gguf";
const PROMPT_IDS: [u32; 5] = [760, 6511, 314, 9338, 369];

struct Opts {
    model: PathBuf,
    out: Option<PathBuf>,
    only: Option<PathBuf>,
    top: usize,
    split: Option<usize>,
}

impl Opts {
    fn parse() -> Self {
        let mut o = Self {
            model: PathBuf::from(DEFAULT_MODEL),
            out: None,
            only: None,
            top: 8,
            split: None,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut val = || args.next().unwrap_or_else(|| panic!("{arg} needs a value"));
            match arg.as_str() {
                "--model" => o.model = PathBuf::from(val()),
                "--out" => o.out = Some(PathBuf::from(val())),
                "--only" => o.only = Some(PathBuf::from(val())),
                "--top" => o.top = val().parse().unwrap(),
                "--split" => o.split = Some(val().parse().unwrap()),
                other => panic!("unknown argument {other}"),
            }
        }
        o
    }
}

fn main() {
    let opts = Opts::parse();
    let g = Gguf::open(&opts.model).expect("open GGUF");
    let model = Model::new(&g).expect("load Qwen4 model");
    let mut st = State::new(model.config());
    let mut trace = qwen4::Trace::default();
    let logits = model
        .forward_traced(&mut st, &PROMPT_IDS, &mut trace)
        .expect("forward");

    // chunked prefill must match the single-shot run: KV, delta-net state, conv
    // and PLE histories all live in `State` across calls
    if let Some(at) = opts.split {
        let mut st2 = State::new(model.config());
        let mut l2 = Vec::new();
        for chunk in [&PROMPT_IDS[..at], &PROMPT_IDS[at..]] {
            l2 = model.forward(&mut st2, chunk).expect("chunked forward");
        }
        let max_diff = logits
            .iter()
            .zip(&l2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let a1 = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let a2 = l2
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        println!("split at {at}: max |logit diff| = {max_diff:.3e}, argmax {a1} vs {a2}");

        // reset must return the state to a fresh prefill
        st2.reset();
        let l3 = model.forward(&mut st2, &PROMPT_IDS).expect("reset forward");
        let reset_diff = logits
            .iter()
            .zip(&l3)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("after reset: max |logit diff| = {reset_diff:.3e}, pos = {}", st2.pos);
    }

    // greedy token
    let mut top: Vec<(f32, usize)> = logits
        .iter()
        .copied()
        .enumerate()
        .map(|(i, v)| (v, i))
        .collect();
    top.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!(
        "greedy next token: {} (top: {})",
        top[0].1,
        top[..opts.top.min(top.len())]
            .iter()
            .map(|(v, i)| format!("{i}:{v:.3}"))
            .collect::<Vec<_>>()
            .join(" ")
    );

    // optional filter: only dump the names of an oracle JSON
    let keep: Option<std::collections::HashSet<String>> = opts.only.map(|p| {
        let data: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        let tensors = data.get("tensors").cloned().unwrap_or(data);
        tensors.as_object().unwrap().keys().cloned().collect()
    });

    let mut entries = serde_json::Map::new();
    for (name, data) in trace.entries() {
        if keep.as_ref().is_some_and(|k| !k.contains(name)) {
            continue;
        }
        let sum: f64 = data.iter().map(|&v| v as f64).sum();
        let first: Vec<f32> = data.iter().take(3).copied().collect();
        let last: Vec<f32> = data.iter().rev().take(3).rev().copied().collect();
        entries.insert(
            name.clone(),
            serde_json::json!({ "sum": sum, "first": first, "last": last }),
        );
    }
    let doc = serde_json::json!({
        "meta": { "prompt_ids": PROMPT_IDS, "model": opts.model.display().to_string() },
        "tensors": entries,
    });
    match opts.out {
        Some(path) => {
            std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
            println!("wrote {} ({} tensors)", path.display(), doc["tensors"].as_object().unwrap().len());
        }
        None => println!("{}", serde_json::to_string_pretty(&doc).unwrap()),
    }
}

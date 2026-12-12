//! Bienenelfe-1 (`bienenelfe1`) CPU forward dump for oracle comparison.
//!
//! Runs the 5-token prompt through the CPU port and writes the traced tensors
//! in the same compact JSON shape as
//! `/tmp/opencode/bienenelfe-oracle/oracle.json` (sum + first + last value per
//! tensor), so `compare.py` can diff it. Supports greedy continuation with
//! `--gen N`.
//!
//! ```sh
//! RAYON_NUM_THREADS=32 cargo run --release --example bienenelfe_dump -- \
//!     --out /tmp/bienenelfe-port.json --gen 8
//! ```
//!
//! The main binary pulls in the CubeCL backends, which do not build in this
//! environment, so the example includes the CPU modules it needs directly.

#[path = "../src/bienenelfe.rs"]
#[allow(dead_code)]
mod bienenelfe;
#[path = "../src/cpu_moe.rs"]
#[allow(dead_code, clippy::all)]
mod cpu_moe;
#[path = "../src/quant.rs"]
#[allow(dead_code, unused_imports, clippy::all)]
mod quant;
#[path = "../src/tokenizer.rs"]
#[allow(dead_code, clippy::all)]
mod tokenizer;
#[path = "../src/vec.rs"]
#[allow(dead_code, clippy::all)]
mod vec;

use bienenelfe::{Model, State, Trace, argmax};
use lm_loader::Gguf;
use std::path::PathBuf;

const DEFAULT_MODEL: &str =
    "/mnt/models/Aleph-Alpha-Bienenelfe-Mini-GGUF/Bienenelfe-Mini-IQ3_XXS.gguf";
const PROMPT_IDS: [u32; 5] = [325, 9255, 279, 6619, 735];

struct Opts {
    model: PathBuf,
    out: Option<PathBuf>,
    n_gen: usize,
    prompt_ids: Vec<u32>,
}

impl Opts {
    fn parse() -> Self {
        let mut o = Self {
            model: PathBuf::from(DEFAULT_MODEL),
            out: None,
            n_gen: 0,
            prompt_ids: PROMPT_IDS.to_vec(),
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut val = || args.next().unwrap_or_else(|| panic!("{arg} needs a value"));
            match arg.as_str() {
                "--model" => o.model = PathBuf::from(val()),
                "--out" => o.out = Some(PathBuf::from(val())),
                "--gen" => o.n_gen = val().parse().unwrap(),
                "--prompt-ids" => {
                    o.prompt_ids = val()
                        .split(',')
                        .filter_map(|s| s.trim().parse().ok())
                        .collect()
                }
                other => panic!("unknown argument {other}"),
            }
        }
        o
    }
}

fn main() {
    let opts = Opts::parse();
    let g = Gguf::open(&opts.model).expect("open GGUF");
    let model = Model::new(&g).expect("load Bienenelfe model");
    let mut st = State::new(model.config());

    println!(
        "bienenelfe1: {} layers, {} experts ({} used + {} shared), hidden {}, heads {}/{}",
        model.config().n_layers,
        model.config().n_experts,
        model.config().n_expert_used,
        model.config().n_expert_shared,
        model.config().hidden,
        model.config().n_heads,
        model.config().n_kv_heads,
    );

    let mut trace = Trace::enabled();
    let t0 = std::time::Instant::now();
    let logits = model
        .forward_traced(&mut st, &opts.prompt_ids, &mut trace)
        .expect("forward");
    let prefill_s = t0.elapsed().as_secs_f64();

    let next = argmax(&logits);
    let mut top: Vec<(f32, usize)> = logits
        .iter()
        .copied()
        .enumerate()
        .map(|(i, v)| (v, i))
        .collect();
    top.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!(
        "greedy next token: {next} (top: {})",
        top[..8]
            .iter()
            .map(|(v, i)| format!("{i}:{v:.3}"))
            .collect::<Vec<_>>()
            .join(" ")
    );

    if opts.n_gen > 0 {
        let tok = tokenizer::Tokenizer::from_gguf(&g).expect("tokenizer");
        let mut ids = Vec::new();
        let mut text = Vec::new();
        let mut cur = next as u32;
        let t1 = std::time::Instant::now();
        for _ in 0..opts.n_gen {
            ids.push(cur);
            text.extend_from_slice(&tok.token_bytes(cur));
            let l = model.forward(&mut st, &[cur]).expect("decode");
            let mut t5: Vec<(f32, usize)> =
                l.iter().copied().enumerate().map(|(i, v)| (v, i)).collect();
            t5.sort_by(|a, b| b.0.total_cmp(&a.0));
            println!(
                "  step {} top5: {}",
                ids.len(),
                t5[..5]
                    .iter()
                    .map(|(v, i)| format!("{i}:{v:.3}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            cur = t5[0].1 as u32;
        }
        let decode_s = t1.elapsed().as_secs_f64();
        println!(
            "prefill: {} tokens in {prefill_s:.2}s ({:.2} tok/s); decode: {} tokens in {decode_s:.2}s ({:.2} tok/s)",
            opts.prompt_ids.len(),
            opts.prompt_ids.len() as f64 / prefill_s.max(1e-9),
            ids.len(),
            ids.len() as f64 / decode_s.max(1e-9)
        );
        println!("continuation ids: {ids:?}");
        println!("continuation text: {:?}", String::from_utf8_lossy(&text));
    }

    let mut entries = serde_json::Map::new();
    for (name, data) in trace.entries() {
        let sum: f64 = data.iter().map(|&v| v as f64).sum();
        entries.insert(
            name.to_owned(),
            serde_json::json!({
                "sum": sum,
                "first": data.first().copied().unwrap_or(0.0),
                "last": data.last().copied().unwrap_or(0.0),
            }),
        );
    }
    let doc = serde_json::to_string_pretty(&entries).unwrap();
    match opts.out {
        Some(path) => {
            std::fs::write(&path, doc).unwrap();
            println!("wrote {} ({} tensors)", path.display(), entries.len());
        }
        None => println!("{doc}"),
    }
}

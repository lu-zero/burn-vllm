//! Run the PHOTON reference model from a burn-vllm checkout.
//!
//! This is a small bridge, not an inference server: it builds a tiny PHOTON
//! model (or loads a bundle) on Burn's pure-Rust `flex` backend, runs one
//! forward pass, and prints the result. It lives in its own Cargo workspace so
//! PHOTON's Burn pre-release does not change burn-vllm's dependency graph.

use std::env;
use std::fs;

use anyhow::{Context, Result, bail};
use photon_core::bundle::PhotonBundle;
use photon_core::burn_tensor::{Device, Int, Tensor};
use photon_core::config::PhotonConfig;
use photon_core::model::Photon;

const USAGE: &str = "\
usage: photon-bridge [--bundle <file.json|file.photon>] [--strict]
                     [--tokens <id,id,...>] [--dump-logits <path>]
                     [--debug-recon] [--oracle-prefix]

  no arguments       run a randomly initialized tiny PHOTON forward pass
  --bundle PATH      load a PHOTON bundle before running
  --strict           require every tensor when loading a bundle
  --tokens IDS       run this comma-separated token sequence
  --dump-logits PATH write all logits rows in Olala format, ids to PATH.ids
  --debug-recon      print cosine of Xhat^0 rows against token embeddings
  --oracle-prefix    condition chunks on true encoder latents (diagnostic)
";

fn main() -> Result<()> {
    let mut bundle_path = None;
    let mut strict = false;
    let mut tokens = None;
    let mut logits_dump = None;
    let mut debug_recon = false;
    let mut oracle_prefix = false;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bundle" => {
                bundle_path = Some(args.next().context("--bundle needs a path")?);
            }
            "--strict" => strict = true,
            "--tokens" => {
                tokens = Some(parse_ids(&args.next().context("--tokens needs a list")?)?);
            }
            "--dump-logits" => {
                logits_dump = Some(args.next().context("--dump-logits needs a path")?);
            }
            "--debug-recon" => debug_recon = true,
            "--oracle-prefix" => oracle_prefix = true,
            "--help" | "-h" => {
                print!("{USAGE}");
                return Ok(());
            }
            other => bail!("unknown argument {other:?}\n\n{USAGE}"),
        }
    }

    let device = Device::flex();
    let model = match bundle_path {
        Some(path) => {
            let bytes = fs::read(&path).with_context(|| format!("reading {path}"))?;
            let bundle: PhotonBundle = if path.ends_with(".json") {
                serde_json::from_slice(&bytes).with_context(|| format!("parsing {path} as JSON"))?
            } else {
                PhotonBundle::from_bytes(&bytes).with_context(|| format!("parsing {path}"))?
            };
            println!(
                "bundle: {} tensors, vocab={}, d_model={}, levels={}",
                bundle.tensors.len(),
                bundle.config.vocab,
                bundle.config.d_model,
                bundle.config.levels()
            );
            Photon::apply_bundle(&bundle, &device, strict).context("loading bundle")?
        }
        None => Photon::new(PhotonConfig::tiny(), &device),
    };

    let compression: usize = model.chunk_lens().iter().product();
    let mut ids = match tokens {
        Some(ids) => ids,
        None => (0..compression)
            .map(|i| (i % model.config.vocab) as i32)
            .collect(),
    };
    for id in &ids {
        if *id < 0 || *id as usize >= model.config.vocab {
            bail!(
                "token id {id} is outside the vocabulary (0..{})",
                model.config.vocab
            );
        }
    }
    let prompt_len = ids.len();
    let padded_len = prompt_len.div_ceil(compression) * compression;
    ids.resize(padded_len, 0);

    let tokens = Tensor::<1, Int>::from_ints(ids.as_slice(), &device);
    let output = if oracle_prefix {
        model.forward_oracle(tokens)
    } else {
        model.forward(tokens)
    };
    let [rows, vocab] = output.reconstruction_logits.dims();
    let logits: Vec<f32> = output
        .reconstruction_logits
        .clone()
        .into_data()
        .try_to_vec()
        .map_err(|err| anyhow::anyhow!("cannot read logits: {err}"))?;

    if let Some(path) = logits_dump {
        dump_logits(&path, rows, vocab, &logits)?;
        let ids: Vec<String> = ids.iter().map(i32::to_string).collect();
        fs::write(format!("{path}.ids"), ids.join(","))?;
    }

    if debug_recon {
        let dim = model.config.d_model;
        let embed: Vec<f32> = model
            .embed
            .clone()
            .into_data()
            .try_to_vec()
            .map_err(|err| anyhow::anyhow!("cannot read embedding: {err}"))?;
        let recon: Vec<f32> = output.reconstructions[0]
            .clone()
            .into_data()
            .try_to_vec()
            .map_err(|err| anyhow::anyhow!("cannot read reconstruction: {err}"))?;
        let [recon_rows, recon_dim] = output.reconstructions[0].dims();
        assert_eq!(recon_dim, dim);
        for j in 0..recon_rows {
            let row = &recon[j * dim..(j + 1) * dim];
            let cur = ids[j].max(0) as usize;
            let prev = ids[j.saturating_sub(1)].max(0) as usize;
            println!(
                "recon {j:2}: token {cur:6} cos_cur {:+.3} cos_prev {:+.3} norm {:.3}",
                cosine(row, &embed[cur * dim..(cur + 1) * dim]),
                cosine(row, &embed[prev * dim..(prev + 1) * dim]),
                row.iter().map(|v| v * v).sum::<f32>().sqrt()
            );
        }
    }

    println!(
        "forward: {prompt_len} prompt tokens ({padded_len} padded), logits {:?}, {} reconstructions",
        output.reconstruction_logits.dims(),
        output.reconstructions.len()
    );
    println!("first logits: {:?}", &logits[..logits.len().min(8)]);
    Ok(())
}

fn parse_ids(text: &str) -> Result<Vec<i32>> {
    let ids: Vec<i32> = text
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| {
            part.trim()
                .parse()
                .with_context(|| format!("bad token id {part:?}"))
        })
        .collect::<Result<_>>()?;
    if ids.is_empty() {
        bail!("empty token list");
    }
    Ok(ids)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-12)
}

fn dump_logits(path: &str, rows: usize, vocab: usize, logits: &[f32]) -> Result<()> {
    use std::io::Write as _;

    let mut file = fs::File::create(path)?;
    file.write_all(&(rows as i32).to_le_bytes())?;
    file.write_all(&(vocab as i32).to_le_bytes())?;
    for value in logits {
        file.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

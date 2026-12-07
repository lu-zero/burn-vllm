//! Kolibri-1.1 NEON quantized-dot verification.
//!
//! The main binary does not link in this environment, so this example declares the CPU
//! modules directly (the same pattern as `inkling2_selfspec`) and drives them from a real
//! GGUF: for every quantized type present, read real tensor rows, quantize a deterministic
//! activation, and compare the selected vector backend (NEON on aarch64) against
//! `dot_scalar`.
//!
//! References reported per type:
//! - `scalar`: `dot_scalar` on the original f32 activation, i.e. the full quantization
//!   error of the Q8 activation as well as the kernel's own.
//! - `qx`: `dot_scalar` on the *dequantized* activation (`qx.qs * qx.d`), which is the same
//!   math the SIMD kernels perform, so it isolates kernel error from activation error.
//! - `f64`: an independent reference, the dequantized weight row dotted with the
//!   dequantized activation in f64, normalized by `sum |w_i * x_i|`. Both the NEON kernel
//!   and `dot_scalar` are compared against it, which separates a kernel bug from f32
//!   cancellation in either reference.
//!
//! Run with `RAYON_NUM_THREADS=32`:
//! `cargo run --release --example kolibri11_neon -- <gguf>...`

#[path = "../src/cpu_moe.rs"]
mod cpu_moe;
#[path = "../src/quant.rs"]
mod quant;
#[path = "../src/vec.rs"]
mod vec;

use model_loader::{Gguf, TensorInfo};
use quant::GgmlType;
use std::time::Instant;

const TYPES: &[GgmlType] = &[
    GgmlType::Q8_0,
    GgmlType::Q5K,
    GgmlType::Iq1S,
    GgmlType::Iq2Xxs,
    GgmlType::Iq2Xs,
    GgmlType::Iq3Xxs,
    GgmlType::Iq1M,
    GgmlType::Iq2S,
    GgmlType::Iq3S,
    GgmlType::Q4K,
    GgmlType::Q6K,
];

const MAX_TENSORS: usize = 3;
const MAX_ROWS: usize = 4;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}
/// Normalized error against the f64 reference above which the kernel is considered wrong.
const F64_TOL: f64 = 1e-5;
/// Q4_K / Q5_K apply the min correction with `bsum` (the exact f32 activation sum) instead
/// of the quantized activation's sum, exactly like the AVX2 kernels; that approximation is
/// worth up to ~1e-3 of the result over a large sweep, so those two types get a looser bound.
const F64_TOL_KQUANT: f64 = 5e-3;

struct Stats {
    tensors: usize,
    rows: usize,
    max_rel_scalar: f32,
    max_rel_qx: f32,
    /// `|neon - f64| / sum|w*x|`
    max_nrm_neon: f64,
    /// `|dot_scalar - f64| / sum|w*x|`
    max_nrm_scalar: f64,
    worst: String,
}

/// Deterministic activation in `[-1, 1]`.
fn activation(len: usize, seed: u64) -> Vec<f32> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ seed;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        })
        .collect()
}

fn rel_err(a: f32, b: f32) -> f32 {
    (a - b).abs() / b.abs().max(1.0)
}

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    assert!(!paths.is_empty(), "usage: kolibri11_neon <gguf>...");

    let backend = vec::backend();
    let max_tensors = env_usize("KOLIBRI11_MAX_TENSORS", MAX_TENSORS);
    let max_rows = env_usize("KOLIBRI11_MAX_ROWS", MAX_ROWS);

    let mut failures = 0usize;
    for path in &paths {
        let t0 = Instant::now();
        let g = Gguf::open(path).unwrap_or_else(|e| panic!("open {path}: {e}"));
        println!(
            "\n== {} ({:.1}s)",
            path.rsplit('/').next().unwrap(),
            t0.elapsed().as_secs_f32()
        );

        for &ty in TYPES {
            let mut tensors: Vec<&TensorInfo> = g.tensors.values().filter(|t| t.ty == ty).collect();
            if tensors.is_empty() {
                continue;
            }
            tensors.sort_by_key(|t| t.name.clone());
            let mut stats = Stats {
                tensors: 0,
                rows: 0,
                max_rel_scalar: 0.0,
                max_rel_qx: 0.0,
                max_nrm_neon: 0.0,
                max_nrm_scalar: 0.0,
                worst: String::new(),
            };
            for t in tensors.iter().take(max_tensors) {
                let raw = g.bytes(t);
                let cols = t.dims[0] as usize;
                let rows: usize = t.dims[1..].iter().map(|&d| d as usize).product();
                let rb = t.ty.row_bytes(cols).expect("row bytes");
                stats.tensors += 1;
                for k in 0..max_rows.min(rows) {
                    // Spread the sampled rows over the tensor.
                    let r = if max_rows > 1 {
                        k * (rows - 1) / (max_rows - 1)
                    } else {
                        0
                    };
                    let row = &raw[r * rb..(r + 1) * rb];
                    let x = activation(cols, (r as u64) << 32 | cols as u64);
                    let qx = cpu_moe::QuantX::from_f32(&x);
                    let xq: Vec<f32> = (0..cols).map(|i| qx.qs[i] as f32 * qx.d[i / 32]).collect();
                    let got = backend.dot_q8(ty, row, &qx, &x);
                    let scalar = cpu_moe::dot_scalar(ty, row, &x);
                    let scalar_qx = cpu_moe::dot_scalar(ty, row, &xq);
                    #[cfg(target_arch = "aarch64")]
                    {
                        let direct = cpu_moe::neon_dot_q8(ty, row, &qx)
                            .unwrap_or_else(|| panic!("{ty:?}: no NEON kernel"));
                        assert_eq!(
                            direct.to_bits(),
                            got.to_bits(),
                            "{ty:?}: dispatch != direct"
                        );
                    }
                    let mut w = vec![0f32; cols];
                    quant::dequant(ty, row, &mut w).expect("dequant");
                    let (f64_ref, sum_abs): (f64, f64) =
                        w.iter().zip(&xq).fold((0.0, 0.0), |(s, a), (&w, &xv)| {
                            let p = w as f64 * xv as f64;
                            (s + p, a + p.abs())
                        });
                    let nrm_neon = (got as f64 - f64_ref).abs() / sum_abs.max(1.0);
                    let nrm_scalar = (scalar_qx as f64 - f64_ref).abs() / sum_abs.max(1.0);
                    stats.rows += 1;
                    stats.max_rel_scalar = stats.max_rel_scalar.max(rel_err(got, scalar));
                    stats.max_rel_qx = stats.max_rel_qx.max(rel_err(got, scalar_qx));
                    if nrm_neon > stats.max_nrm_neon {
                        stats.worst = format!("{} row {r}", t.name);
                    }
                    stats.max_nrm_neon = stats.max_nrm_neon.max(nrm_neon);
                    stats.max_nrm_scalar = stats.max_nrm_scalar.max(nrm_scalar);
                }
            }
            let ok = stats.max_nrm_neon
                < if matches!(ty, GgmlType::Q4K | GgmlType::Q5K) {
                    F64_TOL_KQUANT
                } else {
                    F64_TOL
                };
            if !ok {
                failures += 1;
            }
            println!(
                "{:<6} tensors={} rows={} max_rel(scalar)={:.3e} max_rel(qx)={:.3e} \
                 nrm_err(f64) neon={:.2e} scalar={:.2e} {}",
                format!("{ty:?}"),
                stats.tensors,
                stats.rows,
                stats.max_rel_scalar,
                stats.max_rel_qx,
                stats.max_nrm_neon,
                stats.max_nrm_scalar,
                if ok {
                    String::new()
                } else {
                    format!("FAIL worst={}", stats.worst)
                }
            );
        }
    }
    if failures > 0 {
        eprintln!("{failures} type(s) above the normalized kernel-error threshold");
        std::process::exit(1);
    }
    println!("\nall checked types within the normalized kernel-error threshold");
}

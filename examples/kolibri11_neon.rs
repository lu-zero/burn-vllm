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
//! Activation quantization is checked against `quantize_scalar` on every sampled row: the
//! Q8 codes and block scales must match bit-for-bit (only the block sum may differ, by its
//! f32 reduction order), and the dequantized round-trip must stay within half a block scale.
//!
//! Types that pass also get benchmarked on up to `BENCH_ROWS` real rows (spread over every
//! tensor of the type) x `BENCH_REPS` repetitions after a warm-up: `ns/row`, effective GB/s
//! and NEON-vs-scalar speedup. A final `quant` line benchmarks activation quantization the
//! same way over all benchmarked activations. Knobs: `KOLIBRI11_MAX_TENSORS`,
//! `KOLIBRI11_MAX_ROWS`, `KOLIBRI11_BENCH_ROWS`, `KOLIBRI11_BENCH_REPS`.
//!
//! Run with `RAYON_NUM_THREADS=32`:
//! `cargo run --release --example kolibri11_neon -- <gguf>...`

#[path = "../src/cpu_moe.rs"]
mod cpu_moe;
#[path = "../src/quant.rs"]
mod quant;
#[path = "../src/vec.rs"]
mod vec;

use lm_loader::{Gguf, TensorInfo};
use quant::GgmlType;
use std::hint::black_box;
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

/// Rows per type used by the benchmark; spread over all tensors of that type.
const BENCH_ROWS: usize = 64;
/// Benchmark repetitions per row (the scalar path may use fewer, see `bench_dot`).
const BENCH_REPS: usize = 200;
/// Target duration of one timed side of the dot benchmark, in seconds.
const BENCH_TARGET_S: f64 = 0.1;
/// Repetitions of the activation-quantization benchmark.
const QUANT_REPS: usize = 500;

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
    /// Max `|NEON bsum - scalar bsum| / max(1, |scalar bsum|)`: only the f32 summation
    /// order may differ, the codes and scales are required to be bit-identical.
    max_bsum: f64,
    /// Max `|x - q*d| / d` over the Q8 round-trip (0.5 is the theoretical bound).
    max_rt: f32,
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

/// One real tensor row, copied out of the (mmapped) GGUF so page faults do not land in
/// the timed region, plus its activation and the Q8 quantization of that activation.
struct BenchRow {
    row: Vec<u8>,
    x: Vec<f32>,
    qx: cpu_moe::QuantX,
}

/// Up to `n` rows of `ty`, spread over every tensor of that type and over each tensor.
fn bench_rows(g: &Gguf, ty: GgmlType, n: usize) -> Vec<BenchRow> {
    let mut tensors: Vec<&TensorInfo> = g.tensors.values().filter(|t| t.ty == ty).collect();
    tensors.sort_by_key(|t| t.name.clone());
    let mut out = Vec::with_capacity(n);
    for t in &tensors {
        if out.len() == n {
            break;
        }
        let raw = g.bytes(t);
        let cols = t.dims[0] as usize;
        let rows: usize = t.dims[1..].iter().map(|&d| d as usize).product();
        let rb = t.ty.row_bytes(cols).expect("row bytes");
        let take = n.div_ceil(tensors.len()).min(rows).min(n - out.len());
        for k in 0..take {
            let r = if take > 1 {
                k * (rows - 1) / (take - 1)
            } else {
                0
            };
            let x = activation(cols, ((r as u64) << 32) | cols as u64);
            let qx = cpu_moe::QuantX::from_f32(&x);
            out.push(BenchRow {
                row: raw[r * rb..(r + 1) * rb].to_vec(),
                x,
                qx,
            });
        }
    }
    out
}

fn time_dot<F: Fn(&BenchRow) -> f32>(rows: &[BenchRow], reps: usize, f: F) -> f64 {
    let mut acc = 0.0f32;
    let t = Instant::now();
    for _ in 0..reps {
        for r in rows {
            acc += black_box(f(r));
        }
    }
    black_box(acc);
    t.elapsed().as_secs_f64() * 1e9 / (reps * rows.len()) as f64
}

/// NEON vs scalar on the same rows, in ns per row. The scalar side is calibrated to
/// `BENCH_TARGET_S` so slow scalar kernels cannot dominate the run; both sides then use
/// the same repetition count.
fn bench_dot(ty: GgmlType, rows: &[BenchRow], max_reps: usize) -> (f64, f64, usize) {
    let backend = vec::backend();
    for r in rows {
        black_box(backend.dot_q8(ty, &r.row, &r.qx, &r.x));
        black_box(cpu_moe::dot_scalar(ty, &r.row, &r.x));
    }
    let one = time_dot(rows, 1, |r| cpu_moe::dot_scalar(ty, &r.row, &r.x));
    let reps = ((BENCH_TARGET_S * 1e9 / (one * rows.len() as f64)) as usize).clamp(1, max_reps);
    let scalar = time_dot(rows, reps, |r| cpu_moe::dot_scalar(ty, &r.row, &r.x));
    let neon = time_dot(rows, reps, |r| backend.dot_q8(ty, &r.row, &r.qx, &r.x));
    (neon, scalar, reps)
}

fn time_quant<F: Fn(&[f32], &mut [i8], &mut [f32], &mut [f32])>(
    xs: &[&[f32]],
    qs: &mut [i8],
    d: &mut [f32],
    bsum: &mut [f32],
    blocks: usize,
    f: F,
) -> f64 {
    let t = Instant::now();
    for _ in 0..QUANT_REPS {
        for x in xs {
            let n = x.len();
            f(x, &mut qs[..n], &mut d[..n / 32], &mut bsum[..n / 32]);
        }
    }
    t.elapsed().as_secs_f64() * 1e9 / (QUANT_REPS * blocks) as f64
}

/// NEON vs scalar activation quantization over every benchmark activation, ns per
/// 32-value block.
fn bench_quantize(xs: &[&[f32]]) -> (f64, f64) {
    let max_len = xs.iter().map(|x| x.len()).max().unwrap_or(0);
    let blocks: usize = xs.iter().map(|x| x.len() / 32).sum();
    if blocks == 0 {
        return (0.0, 0.0);
    }
    let mut qs = vec![0i8; max_len];
    let mut d = vec![0f32; max_len / 32];
    let mut bsum = vec![0f32; max_len / 32];
    for x in xs {
        let n = x.len();
        cpu_moe::quantize_scalar(x, &mut qs[..n], &mut d[..n / 32], &mut bsum[..n / 32]);
        vec::backend().quantize_into(x, &mut qs[..n], &mut d[..n / 32], &mut bsum[..n / 32]);
    }
    let scalar = time_quant(
        xs,
        &mut qs,
        &mut d,
        &mut bsum,
        blocks,
        cpu_moe::quantize_scalar,
    );
    let neon = time_quant(xs, &mut qs, &mut d, &mut bsum, blocks, |x, q, d, b| {
        vec::backend().quantize_into(x, q, d, b)
    });
    (neon, scalar)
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

        let mut quant_xs: Vec<Vec<f32>> = Vec::new();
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
                max_bsum: 0.0,
                max_rt: 0.0,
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
                    // The NEON quantizer must reproduce the scalar codes and scales
                    // bit-exactly; only the block-sum reduction order may differ.
                    let mut qs_s = vec![0i8; cols];
                    let mut d_s = vec![0f32; cols / 32];
                    let mut bsum_s = vec![0f32; cols / 32];
                    cpu_moe::quantize_scalar(&x, &mut qs_s, &mut d_s, &mut bsum_s);
                    assert_eq!(qx.qs, qs_s, "{ty:?}: NEON q8 codes differ from scalar");
                    assert_eq!(qx.d, d_s, "{ty:?}: NEON q8 scales differ from scalar");
                    for (&a, &b) in qx.bsum.iter().zip(&bsum_s) {
                        stats.max_bsum = stats
                            .max_bsum
                            .max((a - b).abs() as f64 / b.abs().max(1.0) as f64);
                    }
                    for (i, &v) in x.iter().enumerate() {
                        let dd = qx.d[i / 32];
                        if dd > 0.0 {
                            let deq = qx.qs[i] as f32 * dd;
                            stats.max_rt = stats.max_rt.max((v - deq).abs() / dd);
                        }
                    }
                    assert!(
                        stats.max_rt <= 0.5001,
                        "{ty:?}: Q8 round-trip error {}",
                        stats.max_rt
                    );
                    let xq: Vec<f32> = (0..cols).map(|i| qx.qs[i] as f32 * qx.d[i / 32]).collect();
                    let got = backend.dot_q8(ty, row, &qx, &x);
                    let scalar = cpu_moe::dot_scalar(ty, row, &x);
                    let scalar_qx = cpu_moe::dot_scalar(ty, row, &xq);
                    #[cfg(target_arch = "aarch64")]
                    {
                        let direct = cpu_moe::neon_dot_q8(ty, row, &qx, &x)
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
                 nrm_err(f64) neon={:.2e} scalar={:.2e} q8=exact bsum={:.1e} rt={:.3} {}",
                format!("{ty:?}"),
                stats.tensors,
                stats.rows,
                stats.max_rel_scalar,
                stats.max_rel_qx,
                stats.max_nrm_neon,
                stats.max_nrm_scalar,
                stats.max_bsum,
                stats.max_rt,
                if ok {
                    String::new()
                } else {
                    format!("FAIL worst={}", stats.worst)
                }
            );
            // Benchmark only the types that passed the correctness gate above.
            if ok {
                let rows = bench_rows(&g, ty, env_usize("KOLIBRI11_BENCH_ROWS", BENCH_ROWS));
                if !rows.is_empty() {
                    let (neon, scalar, reps) =
                        bench_dot(ty, &rows, env_usize("KOLIBRI11_BENCH_REPS", BENCH_REPS));
                    let avg =
                        rows.iter().map(|r| r.row.len()).sum::<usize>() as f64 / rows.len() as f64;
                    println!(
                        "{:<6} bench rows={} reps={} neon={:.1} ns/row ({:.1} GB/s) \
                         scalar={:.1} ns/row ({:.1} GB/s) speedup={:.2}x",
                        format!("{ty:?}"),
                        rows.len(),
                        reps,
                        neon,
                        avg / neon,
                        scalar,
                        avg / scalar,
                        scalar / neon
                    );
                    quant_xs.extend(rows.into_iter().map(|r| r.x));
                }
            }
        }
        if !quant_xs.is_empty() {
            let xs: Vec<&[f32]> = quant_xs.iter().map(|x| x.as_slice()).collect();
            let blocks: usize = xs.iter().map(|x| x.len() / 32).sum();
            let (neon, scalar) = bench_quantize(&xs);
            println!(
                "quant  blocks={} neon={:.2} ns/blk ({:.1} GB/s) scalar={:.2} ns/blk \
                 ({:.1} GB/s) speedup={:.2}x",
                blocks,
                neon,
                128.0 / neon,
                scalar,
                128.0 / scalar,
                scalar / neon
            );
        }
    }
    if failures > 0 {
        eprintln!("{failures} type(s) above the normalized kernel-error threshold");
        std::process::exit(1);
    }
    println!("\nall checked types within the normalized kernel-error threshold");
}

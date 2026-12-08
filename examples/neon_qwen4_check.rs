//! Verify the NEON quantized dot products against the portable scalar path on real
//! Qwen4 GGUF tensors, then benchmark them per type.
//!
//! Meaningful on aarch64 only: elsewhere `neon_dot_q8` is a stub returning `None`
//! and the NEON comparisons are skipped (the benchmark's NEON timings panic if run).
//!
//! The main binary cannot be linked in this environment, so this example declares the
//! three modules it needs directly and exercises `neon_dot_q8` (the kernel behind
//! `VecBackend::dot_q8`) end to end.
//!
//! Run with:
//!   RAYON_NUM_THREADS=32 cargo run --release --no-default-features \
//!       --example neon_qwen4_check -- [path/to/model.gguf]
//!
//! The activation is quantized to per-32-block i8 (as the real MoE path does), while
//! `dot_scalar` consumes the exact f32 activation, so the comparison also includes the
//! activation quantization error (~1/127 per element). Tolerances below are relative to
//! `max(|scalar|, 1)` and documented per type; the f32-weight types only differ by the
//! NEON kernels' reassociated accumulation.
//!
//! The benchmark times each kernel over 64 real tensor rows x 200 reps (after a warm-up,
//! best of 3 runs) and reports ns/row, effective GB/s of streamed weight bytes, and the
//! NEON speedup. Only types whose correctness check passed are benchmarked.

#[path = "../src/cpu_moe.rs"]
mod cpu_moe;
#[path = "../src/quant.rs"]
mod quant;
#[path = "../src/vec.rs"]
mod vec;

#[cfg(target_arch = "aarch64")]
use cpu_moe::neon_dot_q8;
use cpu_moe::{QuantX, dot_scalar};

/// Non-aarch64 hosts have no NEON kernels: the example still compiles and
/// runs its scalar reference, with every NEON comparison skipped.
#[cfg(not(target_arch = "aarch64"))]
fn neon_dot_q8(_ty: GgmlType, _src: &[u8], _qx: &QuantX, _x: &[f32]) -> Option<f32> {
    None
}
use model_loader::Gguf;
use quant::GgmlType;
use std::hint::black_box;
use std::time::Instant;

const DEFAULT_PATH: &str =
    "/mnt/models/unsloth-Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";

const BENCH_ROWS: usize = 64;
const BENCH_REPS: usize = 200;
const BENCH_WARMUP: usize = 10;
const BENCH_RUNS: usize = 3;

/// Deterministic activation in [-1, 1): xorshift64, same generator style as the unit tests.
fn activation(n: usize) -> Vec<f32> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

struct Bench {
    ns_neon: f64,
    ns_scalar: f64,
    gbps_neon: f64,
    gbps_scalar: f64,
}

/// Time both kernels over `BENCH_ROWS` rows of `row_bytes` bytes, `BENCH_REPS` times,
/// keeping the best of `BENCH_RUNS` runs. The weight rows are cycled if the tensor has
/// fewer than `BENCH_ROWS` of them (only the block-less F16/F32 types, whose "row" is a
/// contiguous span). GB/s counts streamed weight bytes only; the activation stays hot.
fn bench(ty: GgmlType, src: &[u8], x: &[f32], qx: &QuantX, row_bytes: usize) -> Bench {
    let rows_avail = (src.len() / row_bytes).max(1);
    let row = |r: usize| {
        let i = r % rows_avail;
        &src[i * row_bytes..(i + 1) * row_bytes]
    };

    let mut sink = 0.0f32;
    for _ in 0..BENCH_WARMUP {
        for r in 0..BENCH_ROWS {
            sink += neon_dot_q8(ty, row(r), qx, x).expect("NEON kernel");
            sink += dot_scalar(ty, row(r), x);
        }
    }

    let mut best_neon = f64::INFINITY;
    let mut best_scalar = f64::INFINITY;
    for _ in 0..BENCH_RUNS {
        let t = Instant::now();
        for _ in 0..BENCH_REPS {
            for r in 0..BENCH_ROWS {
                sink += neon_dot_q8(ty, row(r), qx, x).expect("NEON kernel");
            }
        }
        best_neon = best_neon.min(t.elapsed().as_secs_f64());

        let t = Instant::now();
        for _ in 0..BENCH_REPS {
            for r in 0..BENCH_ROWS {
                sink += dot_scalar(ty, row(r), x);
            }
        }
        best_scalar = best_scalar.min(t.elapsed().as_secs_f64());
    }
    black_box(sink);

    let calls = (BENCH_ROWS * BENCH_REPS) as f64;
    let bytes = calls * row_bytes as f64;
    Bench {
        ns_neon: best_neon * 1e9 / calls,
        ns_scalar: best_scalar * 1e9 / calls,
        gbps_neon: bytes / best_neon / 1e9,
        gbps_scalar: bytes / best_scalar / 1e9,
    }
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_PATH.into());
    let g = Gguf::open_allow_split(&path).expect("open GGUF");

    // (type, relative tolerance). Q8_0/Q5_K/IQ4_XS/IQ4_NL compare an integer weight dot
    // against the f32-activation scalar path, so the activation quantization dominates.
    // The block-less types only differ by f32 accumulation order.
    let cases = [
        (GgmlType::Q8_0, 2e-2),
        (GgmlType::Q5K, 2e-2),
        (GgmlType::Iq4Xs, 2e-2),
        (GgmlType::Iq4Nl, 2e-2),
        (GgmlType::Bf16, 1e-3),
        (GgmlType::F16, 1e-3),
        // Reassociated f32 accumulation (4-lane FMA) over long rows: ~1e-5 observed.
        (GgmlType::F32, 1e-4),
        (GgmlType::Q4K, 2e-2),
        (GgmlType::Q6K, 2e-2),
    ];

    let mut failures = 0usize;
    let mut checks = Vec::new();
    for (ty, tol) in cases {
        // Largest row of this type, with a name tie-break so the choice is deterministic
        // despite HashMap iteration order.
        let mut cands: Vec<_> = g.tensors.values().filter(|t| t.ty == ty).collect();
        cands.sort_by(|a, b| b.dims[0].cmp(&a.dims[0]).then_with(|| a.name.cmp(&b.name)));
        let Some(&info) = cands.first() else {
            eprintln!("{ty:?}   not present in {path}, skipped");
            continue;
        };
        let (be, _bb) = ty.block();
        let row_elems = info.dims[0] as usize;
        // Block types: one full row. Block-size-1 types (F16/BF16/F32): the row may be
        // tiny (e.g. the 4-element ple_conv1d), so take a contiguous span instead.
        let n = if be == 1 {
            ((info.numel() as usize).min(8192) / 32) * 32
        } else {
            row_elems
        };
        let row_bytes = ty.row_bytes(n).expect("valid row width");
        let src = &g.bytes(info)[..row_bytes];
        let x = activation(n);
        let qx = QuantX::from_f32(&x);

        let Some(got) = neon_dot_q8(ty, src, &qx, &x) else {
            eprintln!("{ty:?}   no NEON kernel, skipped");
            continue;
        };
        let want = dot_scalar(ty, src, &x);
        let rel = (got - want).abs() / want.abs().max(1.0);
        let ok = rel <= tol;
        if !ok {
            failures += 1;
        }
        println!(
            "{:<6} n={:<6} tensor={:<40} neon={:+.6e} scalar={:+.6e} rel={:.3e} tol={:.0e} {}",
            ty.as_str(),
            n,
            info.name,
            got,
            want,
            rel,
            tol,
            if ok { "PASS" } else { "FAIL" }
        );
        if ok {
            checks.push((ty, info.name.clone(), n, row_bytes));
        }
    }

    println!(
        "\n{:<6} {:>12} {:>14} {:>9} {:>11} {:>12}  {}",
        "type", "ns/row neon", "ns/row scalar", "speedup", "GB/s neon", "GB/s scalar", "tensor"
    );
    for (ty, name, n, row_bytes) in checks {
        let info = &g.tensors[&name];
        let x = activation(n);
        let qx = QuantX::from_f32(&x);
        let b = bench(ty, g.bytes(info), &x, &qx, row_bytes);
        println!(
            "{:<6} {:>12.1} {:>14.1} {:>8.2}x {:>11.2} {:>12.2}  {}",
            ty.as_str(),
            b.ns_neon,
            b.ns_scalar,
            b.ns_scalar / b.ns_neon,
            b.gbps_neon,
            b.gbps_scalar,
            name
        );
    }

    assert_eq!(failures, 0, "{failures} type(s) exceeded tolerance");
    println!("all types passed");
}

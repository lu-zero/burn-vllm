//! Verify the NEON quantized dot products against the portable scalar path on real
//! Qwen4 GGUF tensors.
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

#[path = "../src/cpu_moe.rs"]
mod cpu_moe;
#[path = "../src/quant.rs"]
mod quant;
#[path = "../src/vec.rs"]
mod vec;

use cpu_moe::{QuantX, dot_scalar, neon_dot_q8};
use model_loader::Gguf;
use quant::GgmlType;

const DEFAULT_PATH: &str =
    "/mnt/models/unsloth-Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";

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

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| DEFAULT_PATH.into());
    let g = Gguf::open_allow_split(&path).expect("open GGUF");

    // (type, relative tolerance). Q8_0/Q5_K/IQ4_XS compare an integer weight dot against
    // the f32-activation scalar path, so the activation quantization dominates. The
    // block-less types only differ by f32 accumulation order.
    let cases = [
        (GgmlType::Q8_0, 2e-2),
        (GgmlType::Q5K, 2e-2),
        (GgmlType::Iq4Xs, 2e-2),
        (GgmlType::Bf16, 1e-3),
        (GgmlType::F16, 1e-3),
        // Reassociated f32 accumulation (4-lane FMA) over long rows: ~1e-5 observed.
        (GgmlType::F32, 1e-4),
        (GgmlType::Q4K, 2e-2),
        (GgmlType::Q6K, 2e-2),
    ];

    let mut failures = 0usize;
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
        let nbytes = ty.row_bytes(n).expect("valid row width");
        let src = &g.bytes(info)[..nbytes];
        let x = activation(n);
        let qx = QuantX::from_f32(&x);

        let got = neon_dot_q8(ty, src, &qx, &x).unwrap_or_else(|| panic!("no NEON kernel for {ty}"));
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
    }

    assert_eq!(failures, 0, "{failures} type(s) exceeded tolerance");
    println!("all types passed");
}

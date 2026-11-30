//! Shared GGUF weight helpers for the Olala CPU forward lanes.
//!
//! Convention: GGUF `dims[0]` is contiguous, so a 2-D tensor with `dims = [cols,
//! rows]` is row-major with `rows` output rows of `cols` elements. 3-D expert stacks
//! have `dims = [cols, rows, n_expert]`; expert `e` occupies rows `e*rows..(e+1)*rows`.
//! All dots are exact f32 dequant followed by a **single** f32 accumulator per output
//! row, matching the summation order used by the reference CPU port.

// Public helpers for the P2 mixer/MoE lanes; the P1 binary itself only validates.
#![allow(dead_code)]

use crate::{
    olala::q8dots,
    quant::{self, GgmlType},
};
use anyhow::{Result, ensure};
use lm_loader::{Gguf, TensorInfo};
use rayon::prelude::*;

/// Dot of a dequantized row with `x`, accumulating into one f32 (no pairwise sum).
fn dot_exact(w: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&a, &b) in w.iter().zip(x) {
        acc += a * b;
    }
    acc
}

fn check_row(t: &TensorInfo, cols: usize) -> Result<()> {
    let (be, _) = t.ty.block();
    ensure!(
        cols > 0 && cols % be == 0,
        "olala: {} row width {cols} is not a multiple of {be}",
        t.name
    );
    Ok(())
}

/// With `OLALA_Q8_DOTS=1`, route a quantized weight through ggml's
/// 8-bit-activation dot instead of exact f32 dequantization. F32/F16/BF16 and
/// all other weights always take the exact path; when the gate is off this
/// helper returns `None` before touching any bytes.
fn q8_dot_row(
    t: &TensorInfo,
    raw: &[u8],
    cols: usize,
    rows: usize,
    x: &[f32],
) -> Result<Option<Vec<f32>>> {
    if !q8dots::enabled() {
        return Ok(None);
    }
    if let Ok(max) = std::env::var("OLALA_Q8_DOTS_MAX_LAYER")
        && let Some(rest) = t.name.strip_prefix("blk.")
        && let Some(n) = rest.split('.').next().and_then(|s| s.parse::<usize>().ok())
        && n > max.parse::<usize>().unwrap_or(usize::MAX)
    {
        return Ok(None);
    }
    // Diagnostics: keep the MoE router/latent bottleneck on exact f32 dequant.
    if std::env::var("OLALA_Q8_DOTS_ROUTER_EXACT").is_ok()
        && (t.name.contains("ffn_gate_inp") || t.name.contains("ffn_latent_down"))
    {
        return Ok(None);
    }
    let mut mode = q8dots::mode();
    // Diagnostics: force the NEON dot for one projection family while the rest
    // of the 2-D weights keep the selected mode.
    if let Ok(split) = std::env::var("OLALA_Q8_DOTS_SPLIT") {
        let family = match split.as_str() {
            "mamba" => t.name.contains("ssm_") || t.name.contains("attn_output"),
            "tpa" => t.name.contains("attn_") && !t.name.contains("attn_output"),
            "moe" => t.name.contains("ffn_"),
            _ => false,
        };
        if family {
            mode = q8dots::Q8Dots::Neon;
        }
    }
    let y = match t.ty {
        GgmlType::Q8_0 if q8dots::q8_0_enabled() => q8dots::matvec_q8_0(raw, cols, rows, x, mode),
        GgmlType::Q6K if q8dots::q6_k_enabled() => q8dots::matvec_q6_k(raw, cols, rows, x),
        _ => return Ok(None),
    }
    .map_err(anyhow::Error::msg)?;
    Ok(Some(y))
}

fn q8_dot_expert(
    t: &TensorInfo,
    raw: &[u8],
    cols: usize,
    rows: usize,
    expert: usize,
    x: &[f32],
) -> Result<Option<Vec<f32>>> {
    if !q8dots::enabled() {
        return Ok(None);
    }
    if let Ok(max) = std::env::var("OLALA_Q8_DOTS_MAX_LAYER")
        && let Some(rest) = t.name.strip_prefix("blk.")
        && let Some(n) = rest.split('.').next().and_then(|s| s.parse::<usize>().ok())
        && n > max.parse::<usize>().unwrap_or(usize::MAX)
    {
        return Ok(None);
    }
    let mode = q8dots::expert_mode();
    if !mode.enabled() {
        return Ok(None);
    }
    let y = match t.ty {
        GgmlType::Q8_0 if q8dots::q8_0_enabled() => {
            q8dots::matvec_q8_0_expert(raw, cols, rows, expert, x, mode)
        }
        GgmlType::Q6K if q8dots::q6_k_enabled() => {
            q8dots::matvec_q6_k_expert(raw, cols, rows, expert, x)
        }
        _ => return Ok(None),
    }
    .map_err(anyhow::Error::msg)?;
    Ok(Some(y))
}

/// Dequantize one contiguous row (`dims[0]` elements) of a tensor, where `row`
/// is flattened over `dims[1..]`.
pub fn dequant_row(g: &Gguf, name: &str, row: usize) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() >= 2, "olala: {name} is not a row matrix");
    let cols = t.dims[0] as usize;
    let rows: usize = t.dims[1..]
        .iter()
        .try_fold(1usize, |acc, d| acc.checked_mul(*d as usize))
        .ok_or_else(|| anyhow::anyhow!("olala: {name} row count overflow"))?;
    ensure!(
        row < rows,
        "olala: row {row} out of range for {name} ({rows} rows)"
    );
    check_row(t, cols)?;
    let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
    let start = row * rb;
    let mut out = vec![0.0f32; cols];
    quant::dequant(t.ty, &g.bytes(t)[start..start + rb], &mut out);
    Ok(out)
}

/// Dequantize an entire tensor to f32 (all dims flattened in GGUF order).
pub fn f32_vec(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    let n = t.numel() as usize;
    check_row(t, t.dims[0] as usize)?;
    let mut out = vec![0.0f32; n];
    quant::dequant(t.ty, g.bytes(t), &mut out);
    Ok(out)
}

/// `y = W x` for a 2-D GGUF tensor (`rows = dims[1]`, `cols = dims[0]`).
pub fn matvec2(g: &Gguf, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    ensure!(
        t.dims.len() == 2,
        "olala: {name}: expected a 2-D weight, got dims {:?}",
        t.dims
    );
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    ensure!(
        cols == x.len(),
        "olala: {name}: {} cols vs {} input",
        cols,
        x.len()
    );
    check_row(t, cols)?;
    let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
    let raw = g.bytes(t);
    if let Some(y) = q8_dot_row(t, raw, cols, rows, x)? {
        return Ok(y);
    }
    // One scratch row per Rayon worker, reused across the rows it processes.
    // `dequant` overwrites every element of a row, so reuse cannot carry stale
    // values between iterations; each row still gets its own single f32 dot.
    let out: Vec<f32> = (0..rows)
        .into_par_iter()
        .map_init(
            || vec![0.0f32; cols],
            |w, r| {
                quant::dequant(t.ty, &raw[r * rb..(r + 1) * rb], w);
                dot_exact(w, x)
            },
        )
        .collect();
    Ok(out)
}

/// `y = W[e] x` for a 3-D expert stack (`dims = [cols, rows, n_expert]`).
pub fn matvec3(g: &Gguf, name: &str, expert: usize, x: &[f32]) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    ensure!(
        t.dims.len() == 3,
        "olala: {name}: expected a 3-D expert weight, got dims {:?}",
        t.dims
    );
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    ensure!(
        expert < t.dims[2] as usize,
        "olala: expert {expert} out of range for {name}"
    );
    ensure!(
        cols == x.len(),
        "olala: {name}: {cols} cols vs {} input",
        x.len()
    );
    check_row(t, cols)?;
    let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
    let raw = g.bytes(t);
    if let Some(y) = q8_dot_expert(t, raw, cols, rows, expert, x)? {
        return Ok(y);
    }
    let base = expert * rows * rb;
    let out: Vec<f32> = (0..rows)
        .into_par_iter()
        .map_init(
            || vec![0.0f32; cols],
            |w, r| {
                let start = base + r * rb;
                quant::dequant(t.ty, &raw[start..start + rb], w);
                dot_exact(w, x)
            },
        )
        .collect();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use std::path::Path;

    #[test]
    fn dot_uses_one_accumulator() {
        assert_eq!(dot_exact(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
        assert_eq!(dot_exact(&[], &[]), 0.0);
    }

    /// Serial reference: identical byte slice, dequant call and one-accumulator
    /// dot per row as the pre-parallel implementation.
    fn serial_rows(
        ty: GgmlType,
        raw: &[u8],
        cols: usize,
        rows: usize,
        base: usize,
        x: &[f32],
    ) -> Vec<f32> {
        let rb = ty.row_bytes(cols);
        (0..rows)
            .map(|r| {
                let mut w = vec![0.0f32; cols];
                let start = base + r * rb;
                quant::dequant(ty, &raw[start..start + rb], &mut w);
                dot_exact(&w, x)
            })
            .collect()
    }

    fn assert_bits_eq(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "row {i} differs");
        }
    }

    #[test]
    fn parallel_matvec_is_bit_identical_to_serial() {
        let paths = [
            "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-bf16.gguf",
            "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf",
        ];
        let mut checked = false;
        for path in paths {
            let path = Path::new(path);
            if !path.exists() {
                eprintln!("skipping: pinned GGUF {path:?} not present");
                continue;
            }
            let g = Gguf::open(path).unwrap();
            let name = "blk.0.ffn_gate_inp.weight";
            let t = g.tensor(name).unwrap();
            let cols = t.dims[0] as usize;
            let rows = t.dims[1] as usize;
            // With the opt-in quantized dot enabled this row takes a different
            // (non-exact) kernel; compare only the exact dequant + f32 dot path.
            if q8dots::enabled() && matches!(t.ty, GgmlType::Q8_0 | GgmlType::Q6K) {
                continue;
            }
            let x: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) * 0.125).collect();
            let want = serial_rows(t.ty, g.bytes(t), cols, rows, 0, &x);
            assert_bits_eq(&matvec2(&g, name, &x).unwrap(), &want);
            checked = true;

            let name = "blk.0.ffn_up_exps.weight";
            let t = g.tensor(name).unwrap();
            if q8dots::enabled() && matches!(t.ty, GgmlType::Q8_0 | GgmlType::Q6K) {
                continue;
            }
            let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
            let rb = t.ty.row_bytes(cols);
            let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
            for expert in 0..2 {
                let want = serial_rows(t.ty, g.bytes(t), cols, rows, expert * rows * rb, &x);
                assert_bits_eq(&matvec3(&g, name, expert, &x).unwrap(), &want);
            }
            checked = true;
        }
        assert!(checked, "no pinned GGUF with an exact weight row installed");
    }

    #[test]
    fn pinned_gguf_weight_helpers_agree() {
        let path = Path::new("/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-bf16.gguf");
        if !path.exists() {
            eprintln!("skipping: olala bf16 GGUF not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        let t = g.tensor("blk.0.ffn_gate_inp.weight").unwrap();
        assert_eq!(t.ty, GgmlType::F32);
        assert_eq!(t.dims, vec![1536, 256]);
        let x = vec![0.5f32; 1536];
        let y = matvec2(&g, "blk.0.ffn_gate_inp.weight", &x).unwrap();
        assert_eq!(y.len(), 256);
        let w = f32_vec(&g, "blk.0.ffn_gate_inp.weight").unwrap();
        for r in [0, 7, 255] {
            assert_eq!(y[r], dot_exact(&w[r * 1536..(r + 1) * 1536], &x));
        }
        // 3-D indexing: expert 0 starts at byte 0 and expert 1 after `rows * rb`.
        let up = g.tensor("blk.0.ffn_up_exps.weight").unwrap();
        assert_eq!(up.dims, vec![384, 768, 256]);
        let x = vec![1.0f32; 384];
        let y0 = matvec3(&g, "blk.0.ffn_up_exps.weight", 0, &x).unwrap();
        let y1 = matvec3(&g, "blk.0.ffn_up_exps.weight", 1, &x).unwrap();
        assert_eq!(y0.len(), 768);
        assert_eq!(y1.len(), 768);
        assert_eq!(
            dequant_row(&g, "blk.0.ffn_up_exps.weight", 0)
                .unwrap()
                .len(),
            384
        );
    }
}

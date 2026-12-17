//! `NEMO_DUMP` conformance harness: compare two dump directories tensor by tensor.
//!
//! A dump directory holds one raw little-endian `f32` file per tensor, named
//! `{step:02}_{name}.f32` (written when `NEMO_DUMP=<dir>` is set). The format and the
//! tolerance classes are specified in `docs/nemochonk-oracle.md` §3 and §6; this module
//! is the consumer used by the nemochonk self-tests and by `--selftest`.
//!
//! Intended comparisons:
//! - prefill dump vs per-token dump (`Tolerance::EXACT` or `SELF_CONSISTENCY`),
//! - two runs of the same prompt (`Tolerance::EXACT`, determinism),
//! - a run vs the pinned golden (`Tolerance::EXACT`),
//! - a layer dump vs an oracle dump once one exists (`Tolerance::PER_OP`).
//!
//! Declared by `src/nemochonk/mod.rs`; no dependency on the model types so it can be
//! tested on its own.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::Path;

/// One dumped tensor: `step`, name and raw `f32` payload.
#[derive(Debug, Clone, PartialEq)]
pub struct Dump {
    pub step: u32,
    pub name: String,
    pub data: Vec<f32>,
}

/// Elementwise comparison tolerance: `|a - r| <= rel * |r| + abs`.
///
/// The classes mirror `docs/nemochonk-oracle.md` §3.2. `rel = abs = 0` means exact
/// bit equality.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerance {
    pub rel: f32,
    pub abs: f32,
}

impl Tolerance {
    /// Per-op check against an f64 reference (kernel-specs §7).
    pub const PER_OP: Self = Self {
        rel: 1e-4,
        abs: 1e-6,
    };
    /// Quantized dot vs dequant-then-dot.
    pub const QUANTIZED_DOT: Self = Self {
        rel: 1e-5,
        abs: 1e-6,
    };
    /// Prefill vs per-token when the batched path reassociates reductions.
    pub const SELF_CONSISTENCY: Self = Self {
        rel: 1e-5,
        abs: 1e-6,
    };
    /// Determinism, KV rewind and golden regression: bit-identical.
    pub const EXACT: Self = Self { rel: 0.0, abs: 0.0 };
}

impl Default for Tolerance {
    fn default() -> Self {
        Self::PER_OP
    }
}

/// Per-tensor comparison result.
#[derive(Debug, Clone)]
pub struct TensorDiff {
    pub step: u32,
    pub name: String,
    pub len: usize,
    pub max_abs: f32,
    pub max_rel: f32,
    /// Cosine similarity; `1.0` when both tensors are zero, `0.0` if only one is.
    pub cosine: f32,
    /// `None` if the tensor passed, otherwise why it failed.
    pub failed: Option<String>,
}

/// Result of comparing two dumps.
#[derive(Debug, Default)]
pub struct Report {
    pub diffs: Vec<TensorDiff>,
    /// `(step, name)` present in the reference but not in ours.
    pub missing: Vec<(u32, String)>,
    /// `(step, name)` present in ours but not in the reference.
    pub extra: Vec<(u32, String)>,
}

impl Report {
    pub fn ok(&self) -> bool {
        self.missing.is_empty()
            && self.extra.is_empty()
            && self.diffs.iter().all(|d| d.failed.is_none())
    }

    /// Tensors that failed, including missing/extra ones.
    pub fn failures(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (step, name) in &self.missing {
            out.push(format!("{step:02}_{name}: missing"));
        }
        for (step, name) in &self.extra {
            out.push(format!("{step:02}_{name}: unexpected"));
        }
        for d in &self.diffs {
            if let Some(why) = &d.failed {
                out.push(format!("{:02}_{}: {why}", d.step, d.name));
            }
        }
        out
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let failed = self.diffs.iter().filter(|d| d.failed.is_some()).count();
        writeln!(
            f,
            "{} tensors compared, {} failed, {} missing, {} extra",
            self.diffs.len(),
            failed,
            self.missing.len(),
            self.extra.len()
        )?;
        for d in &self.diffs {
            writeln!(
                f,
                "{:02}_{:<40} len {:>6} max_abs {:.3e} max_rel {:.3e} cos {:.6}{}",
                d.step,
                d.name,
                d.len,
                d.max_abs,
                d.max_rel,
                d.cosine,
                d.failed
                    .as_ref()
                    .map(|w| format!("  FAIL: {w}"))
                    .unwrap_or_default()
            )?;
        }
        for line in self.failures() {
            writeln!(f, "{line}")?;
        }
        Ok(())
    }
}

/// Load every `*.f32` dump in `dir`, sorted by `(step, name)`.
///
/// Files whose name does not end in `.f32` are ignored; a `.f32` file whose name does
/// not parse, a truncated payload (length not a multiple of 4), or a duplicate
/// `(step, name)` is an error.
pub fn load_dir(dir: &Path) -> io::Result<Vec<Dump>> {
    let mut out = Vec::new();
    let mut seen = BTreeMap::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let fname = entry.file_name();
        let Some(fname) = fname.to_str() else {
            continue;
        };
        let Some(stem) = fname.strip_suffix(".f32") else {
            continue;
        };
        let (step, name) = parse_stem(stem).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{fname}: expected {{step}}_{{name}}.f32"),
            )
        })?;
        if seen.contains_key(&(step, name.clone())) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{fname}: duplicate dump for step {step} name {name}"),
            ));
        }
        seen.insert((step, name.clone()), ());
        let bytes = fs::read(entry.path())?;
        if bytes.len() % 4 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{fname}: {} bytes is not a multiple of 4", bytes.len()),
            ));
        }
        let data = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        out.push(Dump { step, name, data });
    }
    out.sort_by(|a, b| (a.step, &a.name).cmp(&(b.step, &b.name)));
    Ok(out)
}

fn parse_stem(stem: &str) -> Option<(u32, String)> {
    let (step, name) = stem.split_once('_')?;
    if step.is_empty() || name.is_empty() || !step.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((step.parse().ok()?, name.to_string()))
}

/// Compare `ours` against `reference`, matching tensors by `(step, name)`.
pub fn compare(ours: &[Dump], reference: &[Dump], tol: Tolerance) -> Report {
    let ours: BTreeMap<(u32, &str), &Dump> = ours
        .iter()
        .map(|d| ((d.step, d.name.as_str()), d))
        .collect();
    let reference: BTreeMap<(u32, &str), &Dump> = reference
        .iter()
        .map(|d| ((d.step, d.name.as_str()), d))
        .collect();
    let mut report = Report::default();
    for (key, r) in &reference {
        match ours.get(key) {
            Some(a) => report.diffs.push(diff(a, r, tol)),
            None => report.missing.push((key.0, key.1.to_string())),
        }
    }
    for key in ours.keys() {
        if !reference.contains_key(key) {
            report.extra.push((key.0, key.1.to_string()));
        }
    }
    report
}

/// Compare two dump directories.
pub fn compare_dirs(ours: &Path, reference: &Path, tol: Tolerance) -> io::Result<Report> {
    let a = load_dir(ours)?;
    let b = load_dir(reference)?;
    Ok(compare(&a, &b, tol))
}

fn diff(ours: &Dump, reference: &Dump, tol: Tolerance) -> TensorDiff {
    let mut out = TensorDiff {
        step: reference.step,
        name: reference.name.clone(),
        len: reference.data.len(),
        max_abs: 0.0,
        max_rel: 0.0,
        cosine: 0.0,
        failed: None,
    };
    if ours.data.len() != reference.data.len() {
        out.failed = Some(format!(
            "length {} != {}",
            ours.data.len(),
            reference.data.len()
        ));
        return out;
    }
    if ours.data.is_empty() {
        out.cosine = 1.0;
        return out;
    }
    let exact = tol.rel == 0.0 && tol.abs == 0.0;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nr = 0.0f64;
    let mut nonzero_ref = false;
    for (i, (&a, &r)) in ours.data.iter().zip(&reference.data).enumerate() {
        if !a.is_finite() || !r.is_finite() {
            out.failed = Some(format!("non-finite at {i}: ours {a} reference {r}"));
        } else if exact {
            if a.to_bits() != r.to_bits() {
                out.failed.get_or_insert_with(|| {
                    format!("not bit-identical at {i}: ours {a} reference {r}")
                });
            }
        } else {
            let abs = (a - r).abs();
            let rel = abs / r.abs().max(a.abs()).max(1e-12);
            out.max_abs = out.max_abs.max(abs);
            out.max_rel = out.max_rel.max(rel);
            if abs > tol.rel * r.abs() + tol.abs {
                out.failed
                    .get_or_insert_with(|| format!("|{a} - {r}| = {abs} at {i}"));
            }
        }
        nonzero_ref |= r != 0.0;
        dot += f64::from(a) * f64::from(r);
        na += f64::from(a) * f64::from(a);
        nr += f64::from(r) * f64::from(r);
    }
    if !exact && !nonzero_ref && ours.data.iter().any(|&a| a != 0.0) {
        out.failed
            .get_or_insert_with(|| "reference is zero but ours is not".to_string());
    }
    out.cosine = if na == 0.0 && nr == 0.0 {
        1.0
    } else if na == 0.0 || nr == 0.0 {
        0.0
    } else {
        (dot / (na.sqrt() * nr.sqrt())) as f32
    };
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "nemo-selftest-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write(dir: &Path, step: u32, name: &str, data: &[f32]) {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(dir.join(format!("{step:02}_{name}.f32")), bytes).unwrap();
    }

    #[test]
    fn roundtrip_and_exact_compare() {
        let dir = TempDir::new();
        write(dir.path(), 0, "model.input_embed", &[1.0, -2.0, 0.5]);
        write(dir.path(), 1, "attn_norm-0_t0", &[3.0]);
        let dumps = load_dir(dir.path()).unwrap();
        assert_eq!(dumps.len(), 2);
        assert_eq!(dumps[0].name, "model.input_embed");
        assert_eq!(dumps[0].data, vec![1.0, -2.0, 0.5]);
        assert_eq!(dumps[1].step, 1);
        assert_eq!(dumps[1].name, "attn_norm-0_t0");
        assert!(compare(&dumps, &dumps, Tolerance::EXACT).ok());
    }

    #[test]
    fn exact_distinguishes_signed_zero() {
        let a = Dump {
            step: 0,
            name: "x".into(),
            data: vec![0.0],
        };
        let b = Dump {
            step: 0,
            name: "x".into(),
            data: vec![-0.0],
        };
        assert!(!compare(&[a.clone()], &[b.clone()], Tolerance::EXACT).ok());
        assert!(compare(&[a], &[b], Tolerance::PER_OP).ok());
    }

    #[test]
    fn tolerance_and_zero_reference() {
        let reference = [Dump {
            step: 0,
            name: "x".into(),
            data: vec![1.0, 0.0],
        }];
        let close = [Dump {
            step: 0,
            name: "x".into(),
            data: vec![1.0 + 1e-6, 1e-9],
        }];
        assert!(compare(&close, &reference, Tolerance::PER_OP).ok());
        let far = [Dump {
            step: 0,
            name: "x".into(),
            data: vec![1.1, 0.0],
        }];
        let report = compare(&far, &reference, Tolerance::PER_OP);
        assert!(!report.ok());
        assert!(report.diffs[0].max_rel > 0.09);
    }

    #[test]
    fn zero_reference_rejects_small_nonzero() {
        let reference = [Dump {
            step: 0,
            name: "x".into(),
            data: vec![0.0],
        }];
        let ours = [Dump {
            step: 0,
            name: "x".into(),
            data: vec![1e-9],
        }];
        assert!(!compare(&ours, &reference, Tolerance::PER_OP).ok());
    }

    #[test]
    fn nan_and_length_mismatch_fail() {
        let reference = [Dump {
            step: 0,
            name: "x".into(),
            data: vec![1.0, 2.0],
        }];
        let nan = [Dump {
            step: 0,
            name: "x".into(),
            data: vec![1.0, f32::NAN],
        }];
        assert!(!compare(&nan, &reference, Tolerance::PER_OP).ok());
        let short = [Dump {
            step: 0,
            name: "x".into(),
            data: vec![1.0],
        }];
        let report = compare(&short, &reference, Tolerance::PER_OP);
        assert!(!report.ok());
        assert!(report.failures()[0].contains("length"));
    }

    #[test]
    fn missing_and_extra_are_failures() {
        let a = [Dump {
            step: 0,
            name: "a".into(),
            data: vec![1.0],
        }];
        let b = [Dump {
            step: 0,
            name: "b".into(),
            data: vec![1.0],
        }];
        let report = compare(&a, &b, Tolerance::EXACT);
        assert!(!report.ok());
        assert_eq!(report.missing, vec![(0, "b".to_string())]);
        assert_eq!(report.extra, vec![(0, "a".to_string())]);
    }

    #[test]
    fn truncated_and_duplicate_files_error() {
        let dir = TempDir::new();
        fs::write(dir.path().join("00_x.f32"), [0u8; 3]).unwrap();
        assert!(load_dir(dir.path()).is_err());
        fs::remove_file(dir.path().join("00_x.f32")).unwrap();
        write(dir.path(), 0, "x", &[1.0]);
        fs::write(dir.path().join("0_x.f32"), 1.0f32.to_le_bytes()).unwrap();
        assert!(load_dir(dir.path()).is_err());
    }

    #[test]
    fn unparseable_name_errors_but_other_files_are_ignored() {
        let dir = TempDir::new();
        fs::write(dir.path().join("README"), b"hello").unwrap();
        fs::write(dir.path().join("x.f32"), 0u32.to_le_bytes()).unwrap();
        assert!(load_dir(dir.path()).is_err());
    }
}

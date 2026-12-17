//! L2 logits comparison harness: read two logits dumps and gate them on a band.
//!
//! A dump is raw little-endian logits: `u32 rows`, `u32 vocab`, then
//! `rows * vocab` f32 pre-softmax values, row-major. Row 0 is the last prompt
//! position after prefill; row `i + 1` is the logits after generated token `i`
//! was fed back. An optional all-position companion, `<path>.allpos`, has the
//! same format with one row per prompt position.
//!
//! [`compare`] pairs the rows of two dumps with the same shape and reports,
//! per row, the maximum absolute difference, cosine similarity, top-1
//! agreement and the symmetric KL divergence. [`DumpDiff::passes`] gates those
//! rows on a recorded [`Band`], so a future reference dump becomes a
//! pass/fail test without changing this code.

use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Suffix of the all-position companion of a dump.
pub const ALLPOS_SUFFIX: &str = ".allpos";

/// One logits dump: `rows` rows of `vocab` pre-softmax values.
#[derive(Debug, Clone, PartialEq)]
pub struct LogitsDump {
    pub rows: usize,
    pub vocab: usize,
    /// Row-major `[rows, vocab]`.
    pub data: Vec<f32>,
}

impl LogitsDump {
    /// Reads one dump file.
    pub fn read(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let (rows, vocab, data) = parse(&bytes).map_err(|why| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: {why}", path.display()),
            )
        })?;
        Ok(Self { rows, vocab, data })
    }

    /// Reads the `.allpos` companion of `path`.
    pub fn read_allpos(path: &Path) -> io::Result<Self> {
        Self::read(&allpos_path(path))
    }

    /// Row `i`, `[vocab]`.
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.vocab..(i + 1) * self.vocab]
    }
}

/// The all-position companion path: `path` with [`ALLPOS_SUFFIX`] appended.
pub fn allpos_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(ALLPOS_SUFFIX);
    PathBuf::from(name)
}

/// Parses `u32 rows`, `u32 vocab`, then `rows * vocab` f32.
fn parse(bytes: &[u8]) -> Result<(usize, usize, Vec<f32>), String> {
    if bytes.len() < 8 {
        return Err(format!(
            "{} bytes is shorter than the 8-byte header",
            bytes.len()
        ));
    }
    let rows = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let vocab = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if rows == 0 || vocab == 0 {
        return Err(format!("empty dump: {rows} rows x {vocab} values"));
    }
    let want = rows
        .checked_mul(vocab)
        .and_then(|n| n.checked_mul(4))
        .and_then(|n| n.checked_add(8))
        .ok_or_else(|| format!("header {rows} x {vocab} overflows"))?;
    if bytes.len() != want {
        return Err(format!(
            "header says {rows} rows x {vocab} values = {want} bytes, file has {}",
            bytes.len()
        ));
    }
    let data = bytes[8..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok((rows, vocab, data))
}

/// The two dumps do not have the same header shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeMismatch {
    pub field: &'static str,
    pub ours: usize,
    pub reference: usize,
}

impl fmt::Display for ShapeMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} mismatch: ours {} vs reference {}",
            self.field, self.ours, self.reference
        )
    }
}

impl std::error::Error for ShapeMismatch {}

/// One row of `ours` compared against the same row of the reference.
#[derive(Debug, Clone)]
pub struct RowDiff {
    pub row: usize,
    pub max_abs: f32,
    pub cosine: f32,
    /// Top-1 of `ours` (ties keep the lower index).
    pub top1: u32,
    /// Top-1 of the reference.
    pub reference_top1: u32,
    /// `KL(ours || reference)`, nats, softmax at temperature 1.
    pub kl_ours_reference: f64,
    /// `KL(reference || ours)`.
    pub kl_reference_ours: f64,
    /// Whether every value in both rows is finite.
    pub finite: bool,
}

impl RowDiff {
    pub fn top1_agrees(&self) -> bool {
        self.top1 == self.reference_top1
    }

    /// The symmetric divergence: the larger of the two directions.
    pub fn kl(&self) -> f64 {
        self.kl_ours_reference.max(self.kl_reference_ours)
    }
}

/// Two dumps compared row by row.
#[derive(Debug, Clone)]
pub struct DumpDiff {
    pub rows: usize,
    pub vocab: usize,
    pub per_row: Vec<RowDiff>,
}

impl DumpDiff {
    /// Rows whose top-1 matches the reference.
    pub fn top1_agreements(&self) -> usize {
        self.per_row.iter().filter(|r| r.top1_agrees()).count()
    }

    /// Why the comparison is outside `band`; empty means it passes.
    pub fn failures(&self, band: &Band) -> Vec<String> {
        let mut out = Vec::new();
        for r in &self.per_row {
            if !r.finite {
                out.push(format!("row {}: non-finite logits", r.row));
                continue;
            }
            if !(r.max_abs <= band.max_abs) {
                out.push(format!(
                    "row {}: max abs diff {} > {}",
                    r.row, r.max_abs, band.max_abs
                ));
            }
            if !(r.cosine >= band.min_cosine) {
                out.push(format!(
                    "row {}: cosine {} < {}",
                    r.row, r.cosine, band.min_cosine
                ));
            }
            if !(r.kl() <= band.max_kl) {
                out.push(format!(
                    "row {}: symmetric KL {} > {}",
                    r.row,
                    r.kl(),
                    band.max_kl
                ));
            }
        }
        out
    }

    /// Whether every row is inside `band`.
    pub fn passes(&self, band: &Band) -> bool {
        self.failures(band).is_empty()
    }
}

impl fmt::Display for DumpDiff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "{} rows x {} logits, {}/{} top-1 agree",
            self.rows,
            self.vocab,
            self.top1_agreements(),
            self.rows
        )?;
        for r in &self.per_row {
            writeln!(
                f,
                "row {:>3}  maxabs {:.3e}  cosine {:.6}  top-1 {} ({})  KL {:.3e}",
                r.row,
                r.max_abs,
                r.cosine,
                r.top1,
                if r.top1_agrees() { "ok" } else { "MISMATCH" },
                r.kl(),
            )?;
        }
        Ok(())
    }
}

/// A recorded pass band for an L2 comparison; every row must satisfy it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Band {
    /// Maximum absolute logit difference.
    pub max_abs: f32,
    /// Minimum cosine similarity.
    pub min_cosine: f32,
    /// Maximum symmetric KL divergence, in nats.
    pub max_kl: f64,
}

/// Compares `ours` against `reference`; the header shapes must match exactly.
pub fn compare(ours: &LogitsDump, reference: &LogitsDump) -> Result<DumpDiff, ShapeMismatch> {
    if ours.rows != reference.rows {
        return Err(ShapeMismatch {
            field: "rows",
            ours: ours.rows,
            reference: reference.rows,
        });
    }
    if ours.vocab != reference.vocab {
        return Err(ShapeMismatch {
            field: "vocab",
            ours: ours.vocab,
            reference: reference.vocab,
        });
    }
    let per_row = (0..ours.rows)
        .map(|i| row_diff(i, ours.row(i), reference.row(i)))
        .collect();
    Ok(DumpDiff {
        rows: ours.rows,
        vocab: ours.vocab,
        per_row,
    })
}

fn row_diff(row: usize, ours: &[f32], reference: &[f32]) -> RowDiff {
    let mut max_abs = 0.0f32;
    let mut finite = true;
    let mut dot = 0.0f64;
    let mut norm_ours = 0.0f64;
    let mut norm_reference = 0.0f64;
    for (&a, &r) in ours.iter().zip(reference) {
        finite &= a.is_finite() && r.is_finite();
        max_abs = max_abs.max((a - r).abs());
        dot += f64::from(a) * f64::from(r);
        norm_ours += f64::from(a) * f64::from(a);
        norm_reference += f64::from(r) * f64::from(r);
    }
    let cosine = if norm_ours == 0.0 && norm_reference == 0.0 {
        1.0
    } else if norm_ours == 0.0 || norm_reference == 0.0 {
        0.0
    } else {
        (dot / (norm_ours.sqrt() * norm_reference.sqrt())) as f32
    };
    RowDiff {
        row,
        max_abs,
        cosine,
        top1: argmax(ours),
        reference_top1: argmax(reference),
        kl_ours_reference: kl(ours, reference),
        kl_reference_ours: kl(reference, ours),
        finite,
    }
}

/// Index of the first maximum; ties keep the lower index.
fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

/// `KL(p || q)` of two logit rows in nats, softmax at temperature 1.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let log_p = log_softmax(p);
    let log_q = log_softmax(q);
    let mut sum = 0.0f64;
    for (&lp, &lq) in log_p.iter().zip(&log_q) {
        let p = lp.exp();
        if p > 0.0 {
            sum += p * (lp - lq);
        }
    }
    sum
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let max = x
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = x.iter().map(|&v| (f64::from(v) - max).exp()).sum();
    let log_sum_exp = max + sum.ln();
    x.iter().map(|&v| f64::from(v) - log_sum_exp).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "nemo-l2-{}-{}",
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

    /// Writes a dump: LE `u32 rows`, `u32 vocab`, then the row-major f32 values.
    fn write(path: &Path, rows: usize, vocab: usize, data: &[f32]) {
        assert_eq!(data.len(), rows * vocab);
        let mut bytes = Vec::with_capacity(8 + data.len() * 4);
        bytes.extend_from_slice(&(rows as u32).to_le_bytes());
        bytes.extend_from_slice(&(vocab as u32).to_le_bytes());
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(path, bytes).unwrap();
    }

    fn dump(rows: usize, vocab: usize, data: Vec<f32>) -> LogitsDump {
        LogitsDump { rows, vocab, data }
    }

    #[test]
    fn reads_the_documented_header_and_rows() {
        let dir = TempDir::new();
        let path = dir.path().join("logits.bin");
        write(&path, 2, 3, &[1.0, 2.0, 3.0, -1.0, -2.0, -3.0]);
        let d = LogitsDump::read(&path).unwrap();
        assert_eq!((d.rows, d.vocab), (2, 3));
        assert_eq!(d.row(0), &[1.0, 2.0, 3.0]);
        assert_eq!(d.row(1), &[-1.0, -2.0, -3.0]);
    }

    #[test]
    fn allpos_companion_appends_the_suffix() {
        let dir = TempDir::new();
        let main = dir.path().join("logits.bin");
        write(&main, 1, 2, &[5.0, 6.0]);
        let allpos = allpos_path(&main);
        assert_eq!(allpos, dir.path().join("logits.bin.allpos"));
        write(&allpos, 2, 2, &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(LogitsDump::read(&main).unwrap().rows, 1);
        let d = LogitsDump::read_allpos(&main).unwrap();
        assert_eq!(d.rows, 2);
        assert_eq!(d.row(1), &[3.0, 4.0]);
        assert!(
            LogitsDump::read_allpos(&dir.path().join("absent.bin")).is_err(),
            "a missing companion is an error, not an empty dump"
        );
    }

    #[test]
    fn truncated_overlong_and_empty_dumps_are_rejected() {
        let dir = TempDir::new();
        let path = dir.path().join("bad.bin");
        // Shorter than the header.
        fs::write(&path, [0u8; 4]).unwrap();
        assert!(LogitsDump::read(&path).is_err());
        // Header says 1 row x 4 values, payload has 3.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&4u32.to_le_bytes());
        for v in [1.0f32, 2.0, 3.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(&path, bytes).unwrap();
        assert!(LogitsDump::read(&path).is_err());
        // Zero rows or zero values is not a dump.
        write(&path, 0, 4, &[]);
        assert!(LogitsDump::read(&path).is_err());
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        fs::write(&path, bytes).unwrap();
        assert!(LogitsDump::read(&path).is_err());
    }

    #[test]
    fn identical_dumps_pass_a_tight_band() {
        let a = dump(2, 4, vec![0.5, -1.0, 2.0, 0.0, 1.0, 1.5, -2.5, 3.0]);
        let diff = compare(&a, &a).unwrap();
        assert_eq!(diff.top1_agreements(), 2);
        for r in &diff.per_row {
            assert_eq!(r.max_abs, 0.0);
            assert_eq!(r.cosine, 1.0);
            assert!(r.top1_agrees());
            assert_eq!(r.kl(), 0.0);
        }
        let band = Band {
            max_abs: 0.0,
            min_cosine: 1.0,
            max_kl: 0.0,
        };
        assert!(diff.passes(&band), "{:?}", diff.failures(&band));
    }

    #[test]
    fn small_perturbations_are_measured() {
        let reference = dump(1, 5, vec![1.0, 2.0, 3.0, 0.5, -1.0]);
        let ours = dump(1, 5, vec![1.0, 2.0, 3.1, 0.5, -1.0]);
        let diff = compare(&ours, &reference).unwrap();
        let r = &diff.per_row[0];
        assert!((r.max_abs - 0.1).abs() < 1e-6, "{}", r.max_abs);
        assert!(r.cosine > 0.999, "{}", r.cosine);
        assert!(r.top1_agrees(), "3.1 is still the maximum");
        assert!(r.kl() > 0.0 && r.kl() < 0.05, "{}", r.kl());
        // A band that allows the observed perturbation...
        let loose = Band {
            max_abs: 0.11,
            min_cosine: 0.999,
            max_kl: 0.05,
        };
        assert!(diff.passes(&loose), "{:?}", diff.failures(&loose));
        // ...and one that does not.
        let tight = Band {
            max_abs: 0.01,
            min_cosine: 1.0,
            max_kl: 0.0,
        };
        let failures = diff.failures(&tight);
        assert_eq!(failures.len(), 3, "{failures:?}");
    }

    #[test]
    fn top1_disagreement_is_reported() {
        let reference = dump(1, 3, vec![1.0, 2.0, 1.5]);
        let ours = dump(1, 3, vec![1.0, 1.9, 2.5]);
        let diff = compare(&ours, &reference).unwrap();
        let r = &diff.per_row[0];
        assert_eq!((r.top1, r.reference_top1), (2, 1));
        assert!(!r.top1_agrees());
        assert_eq!(diff.top1_agreements(), 0);
        assert!(diff.to_string().contains("MISMATCH"));
    }

    #[test]
    fn wrong_shape_is_an_error() {
        let a = dump(2, 3, vec![0.0; 6]);
        let b = dump(1, 3, vec![0.0; 3]);
        assert_eq!(
            compare(&a, &b).unwrap_err(),
            ShapeMismatch {
                field: "rows",
                ours: 2,
                reference: 1
            }
        );
        let c = dump(2, 4, vec![0.0; 8]);
        assert_eq!(
            compare(&a, &c).unwrap_err(),
            ShapeMismatch {
                field: "vocab",
                ours: 3,
                reference: 4
            }
        );
    }

    #[test]
    fn kl_reports_both_directions() {
        // Peaked vs uniform: the two directions are not equal.
        let a = dump(1, 2, vec![10.0, 0.0]);
        let b = dump(1, 2, vec![0.0, 0.0]);
        let diff = compare(&a, &b).unwrap();
        let r = &diff.per_row[0];
        assert!(r.kl_ours_reference > 0.0 && r.kl_reference_ours > 0.0);
        assert_ne!(r.kl_ours_reference, r.kl_reference_ours);
        assert_eq!(r.kl(), r.kl_ours_reference.max(r.kl_reference_ours));
        // Swapping the arguments swaps the directions.
        let back = compare(&b, &a).unwrap();
        assert_eq!(back.per_row[0].kl_ours_reference, r.kl_reference_ours);
        assert_eq!(back.per_row[0].kl_reference_ours, r.kl_ours_reference);
    }

    #[test]
    fn non_finite_values_fail_even_a_generous_band() {
        let reference = dump(1, 2, vec![1.0, 2.0]);
        let ours = dump(1, 2, vec![1.0, f32::NAN]);
        let diff = compare(&ours, &reference).unwrap();
        assert!(!diff.per_row[0].finite);
        let generous = Band {
            max_abs: f32::INFINITY,
            min_cosine: -1.0,
            max_kl: f64::INFINITY,
        };
        assert!(!diff.passes(&generous));
        assert!(diff.failures(&generous)[0].contains("non-finite"));
    }
}

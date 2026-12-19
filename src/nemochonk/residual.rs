//! Wide residual streams (C6 owner): three streams with read/write/discount
//! logits, retention initialized at 0.999 and max forget 0.1.
//!
//! The numeric contract is `docs/kernel-specs.md` §7.6: for each output one f32
//! accumulator sums the streams in ascending stream order,
//! `h = sum_s p_s S_s` with `p_s = sigmoid(read_logit_s)`, and a write is
//! `S_s <- r_s S_s + u_s y` with `u_s = 2 * sigmoid(write_logit_s)` and
//! `r_s = 1 - max_forget * sigmoid(-retention_logit_s)`. The final readout uses
//! the same sigmoid mix. Every stream starts as the token embedding.
//!
//! The public shape is frozen by `super`; C6 adds the stream fields here.

use anyhow::{Result, ensure};

use super::NemoConfig;

/// `max_forget` from `params.json` (`residual.wide_residual.retention.max_forget`,
/// §7.6): no stream forgets more than this fraction per write.
pub const MAX_FORGET: f32 = 0.1;

/// Wide-residual mixer state.
///
/// `streams[s]` is stream `s` over the model width, so the model state is
/// `[3, 3072]`. The logits are the per-sublayer connection tensors
/// (`*_connection.{reader.read_logit, writer.write_logit,
/// writer.discount.retention_logit}`) plus the global readout logits.
#[derive(Debug, Clone)]
pub struct WideResidual {
    /// Residual streams, `[streams][dim]`.
    pub streams: Vec<Vec<f32>>,
    /// Read-mix logits `[streams]`; `sigmoid` gives the read factors `p`.
    pub read_logit: Vec<f32>,
    /// Write-mix logits `[streams]`; `2 * sigmoid` gives the write factors `u`.
    pub write_logit: Vec<f32>,
    /// Discount logits `[streams]`: `r_s = 1 - max_forget * sigmoid(-z_s)`.
    pub retention_logit: Vec<f32>,
    /// Final readout logits `[streams]` (`wide_residual_readout.read_logit`).
    pub readout_logit: Vec<f32>,
    /// Upper bound on the per-write forget fraction (0.1).
    pub max_forget: f32,
}

impl Default for WideResidual {
    /// Empty streams (so `read`/`write` fail until initialized), with the
    /// documented `max_forget`.
    fn default() -> Self {
        Self {
            streams: Vec::new(),
            read_logit: Vec::new(),
            write_logit: Vec::new(),
            retention_logit: Vec::new(),
            readout_logit: Vec::new(),
            max_forget: MAX_FORGET,
        }
    }
}

impl WideResidual {
    /// Creates zeroed streams with uniform mix logits, retention initialized
    /// from `cfg.wide_retention` (0.999 for NemoChonk, `r = 1` for 1.0) and the
    /// documented `max_forget`.
    ///
    /// Embedding initialization is the caller's: §7.6 (Q10) starts every
    /// stream with the same token embedding, `S_s = embed` for all `s`
    /// (`wide_embedding` repeats it into all streams); `streams` is public so
    /// the assembly does that without another constructor.
    pub fn new(cfg: &NemoConfig) -> Result<Self> {
        let n = cfg.wide_streams;
        let dim = cfg.dim;
        ensure!(n > 0, "nemochonk: wide residual needs at least one stream");
        ensure!(dim > 0, "nemochonk: wide residual needs a non-zero width");
        let z = retention_logit(cfg.wide_retention, MAX_FORGET)?;
        Ok(Self {
            streams: vec![vec![0.0; dim]; n],
            read_logit: vec![0.0; n],
            write_logit: vec![0.0; n],
            retention_logit: vec![z; n],
            readout_logit: vec![0.0; n],
            max_forget: MAX_FORGET,
        })
    }

    /// Reads the residual handed to the next block: `sum_s p_s S_s`.
    pub fn read(&self) -> Result<Vec<f32>> {
        self.read_with(&self.read_logit)
    }

    /// Reads the final residual with the model-level readout logits (§7.6).
    pub fn readout(&self) -> Result<Vec<f32>> {
        self.read_with(&self.readout_logit)
    }

    /// Writes `x` into the streams and returns the discounted mix.
    ///
    /// §7.6 defines `write(y)` without a return value; the frozen Rust
    /// signature returns `Vec<f32>`, so the reading here is `read()` after the
    /// update - the mix a following sublayer sees, and the only value that can
    /// be returned without inventing a second meaning for the streams.
    pub fn write(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        let dim = self.dim()?;
        ensure!(
            x.len() == dim,
            "nemochonk: wide residual write has {} values, expected {dim}",
            x.len()
        );
        ensure!(
            self.write_logit.len() == self.streams.len(),
            "nemochonk: wide residual has {} write logits for {} streams",
            self.write_logit.len(),
            self.streams.len()
        );
        ensure!(
            self.retention_logit.len() == self.streams.len(),
            "nemochonk: wide residual has {} retention logits for {} streams",
            self.retention_logit.len(),
            self.streams.len()
        );

        ensure!(
            self.read_logit.len() == self.streams.len(),
            "nemochonk: wide residual has {} read logits for {} streams",
            self.read_logit.len(),
            self.streams.len()
        );
        let u: Vec<f32> = self.write_logit.iter().map(|&z| 2.0 * sigmoid(z)).collect();
        let p: Vec<f32> = self.read_logit.iter().map(|&z| sigmoid(z)).collect();
        let max_forget = self.max_forget;
        // Fused update and read: stream `s` is updated then mixed into `h` in
        // ascending `s`, the same order `read()` uses, so `h` is bit-identical
        // to update-all-then-read.
        let mut h = vec![0.0f32; dim];
        for (((stream, &us), &z), &ps) in self
            .streams
            .iter_mut()
            .zip(&u)
            .zip(&self.retention_logit)
            .zip(&p)
        {
            let r = 1.0 - max_forget * sigmoid(-z);
            for ((s, acc), &v) in stream.iter_mut().zip(h.iter_mut()).zip(x) {
                *s = r * *s + us * v;
                *acc += ps * *s;
            }
        }
        Ok(h)
    }

    /// Per-stream retention `r_s = 1 - max_forget * sigmoid(-retention_logit_s)`.
    pub fn retention(&self) -> Vec<f32> {
        self.retention_logit
            .iter()
            .map(|&z| 1.0 - self.max_forget * sigmoid(-z))
            .collect()
    }

    fn read_with(&self, logits: &[f32]) -> Result<Vec<f32>> {
        let dim = self.dim()?;
        ensure!(
            logits.len() == self.streams.len(),
            "nemochonk: wide residual has {} read logits for {} streams",
            logits.len(),
            self.streams.len()
        );
        let p: Vec<f32> = logits.iter().map(|&z| sigmoid(z)).collect();
        let mut h = vec![0.0f32; dim];
        for (stream, &ps) in self.streams.iter().zip(&p) {
            for (acc, &v) in h.iter_mut().zip(stream) {
                *acc += ps * v;
            }
        }
        Ok(h)
    }

    /// Validates the stream block and returns the model width.
    fn dim(&self) -> Result<usize> {
        ensure!(
            !self.streams.is_empty(),
            "nemochonk: wide residual has no streams"
        );
        let dim = self.streams[0].len();
        ensure!(dim > 0, "nemochonk: wide residual has zero width");
        ensure!(
            self.streams.iter().all(|s| s.len() == dim),
            "nemochonk: wide residual streams have different widths"
        );
        Ok(dim)
    }
}

/// `z` such that `1 - max_forget * sigmoid(-z) == retention`.
///
/// `sigmoid(-z) = (1 - r) / max_forget`, so `z = ln((1 - a) / a)` with
/// `a = (1 - r) / max_forget`; `r == 1` is `z = +inf`.
fn retention_logit(retention: f32, max_forget: f32) -> Result<f32> {
    ensure!(
        max_forget > 0.0 && max_forget <= 1.0,
        "nemochonk: max_forget {max_forget} is not in (0, 1]"
    );
    ensure!(
        retention > 1.0 - max_forget && retention <= 1.0,
        "nemochonk: retention {retention} is not in ({}, 1]",
        1.0 - max_forget
    );
    if retention == 1.0 {
        return Ok(f32::INFINITY);
    }
    let forget = (1.0 - retention) / max_forget;
    Ok(((1.0 - forget) / forget).ln())
}

/// Sigmoid, the read/write/discount factor of §7.6.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values in `[-scale, scale]` without a rand dependency.
    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        }

        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32() * scale).collect()
        }
    }

    fn cfg(streams: usize, dim: usize) -> NemoConfig {
        NemoConfig {
            dim,
            wide_streams: streams,
            wide_retention: 0.999,
            ..Default::default()
        }
    }

    fn assert_close(got: &[f32], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let err = (*g as f64 - w).abs();
            assert!(
                err <= 1e-4 * w.abs() + 1e-6,
                "{what}[{i}]: {g} vs {w} (err {err})"
            );
        }
    }

    fn norm(x: &[f32]) -> f32 {
        x.iter().map(|v| v * v).sum::<f32>().sqrt()
    }

    fn sigmoid64(x: f32) -> f64 {
        1.0 / (1.0 + (-(x as f64)).exp())
    }

    /// Independent f64 transcription of §7.6.
    struct Reference {
        streams: Vec<Vec<f64>>,
    }

    impl Reference {
        fn new(w: &WideResidual) -> Self {
            Self {
                streams: w
                    .streams
                    .iter()
                    .map(|s| s.iter().map(|&v| v as f64).collect())
                    .collect(),
            }
        }

        fn read(&self, logits: &[f32]) -> Vec<f64> {
            let p: Vec<f64> = logits.iter().map(|&z| sigmoid64(z)).collect();
            let dim = self.streams[0].len();
            let mut h = vec![0.0f64; dim];
            for (stream, &ps) in self.streams.iter().zip(&p) {
                for (acc, &v) in h.iter_mut().zip(stream) {
                    *acc += ps * v;
                }
            }
            h
        }

        fn write(&mut self, logits: &[f32], retention: &[f32], max_forget: f64, y: &[f32]) {
            let u: Vec<f64> = logits.iter().map(|&z| 2.0 * sigmoid64(z)).collect();
            for (s, stream) in self.streams.iter_mut().enumerate() {
                // sigmoid(-z) = 1 / (1 + exp(z)).
                let z = retention[s] as f64;
                let r = 1.0 - max_forget / (1.0 + z.exp());
                for (v, &x) in stream.iter_mut().zip(y) {
                    *v = r * *v + u[s] * x as f64;
                }
            }
        }
    }

    #[test]
    fn read_and_write_match_f64_reference() {
        for &n in &[1usize, 2, 3, 5] {
            let dim = 4;
            let mut rng = Lcg::new(11 + n as u64);
            let mut w = WideResidual::new(&cfg(n, dim)).unwrap();
            w.read_logit = rng.vec(n, 2.0);
            w.write_logit = rng.vec(n, 2.0);
            w.retention_logit = rng.vec(n, 4.0);
            w.readout_logit = rng.vec(n, 2.0);
            w.streams = (0..n).map(|_| rng.vec(dim, 1.0)).collect();
            let mut reference = Reference::new(&w);
            for _ in 0..6 {
                assert_close(&w.read().unwrap(), &reference.read(&w.read_logit), "read");
                assert_close(
                    &w.readout().unwrap(),
                    &reference.read(&w.readout_logit),
                    "readout",
                );

                let y = rng.vec(dim, 1.0);
                let got = w.write(&y).unwrap();
                reference.write(&w.write_logit, &w.retention_logit, w.max_forget as f64, &y);
                assert_close(&got, &reference.read(&w.read_logit), "write");
                for s in 0..n {
                    assert_close(&w.streams[s], &reference.streams[s], "stream");
                }
            }
        }
    }

    #[test]
    fn mix_factors_are_sigmoid_bounded() {
        let cases: [&[f32]; 4] = [
            &[0.0, 0.0, 0.0],
            &[1.0, -2.0, 0.5],
            &[-100.0, 0.0, 100.0],
            &[1e30, -1e30, 0.0],
        ];
        for logits in cases {
            let n = logits.len();

            // Basis streams turn the read mix into the factors themselves.
            let mut w = WideResidual::new(&cfg(n, n)).unwrap();
            w.read_logit = logits.to_vec();
            for s in 0..n {
                w.streams[s][s] = 1.0;
            }
            let p = w.read().unwrap();
            for (s, &ps) in p.iter().enumerate() {
                let want = sigmoid(logits[s]);
                assert!((ps - want).abs() <= 1e-6, "read factor {s}: {ps} vs {want}");
                // The open bounds are real-arithmetic; f32 saturates at the
                // endpoints for extreme logits.
                assert!((0.0..=1.0).contains(&want), "read factor {s} outside [0,1]");
                if logits[s].abs() <= 10.0 {
                    assert!(want > 0.0 && want < 1.0, "read factor {s} not open");
                }
            }
            assert!(
                p.iter().sum::<f32>() < n as f32,
                "read factors exceed one per stream"
            );

            // From zero streams, one write leaves `S_s = u_s y` with `y = 1`.
            w.streams = vec![vec![0.0; n]; n];
            w.write_logit = logits.to_vec();
            w.write(&vec![1.0; n]).unwrap();
            let u: Vec<f32> = w.streams.iter().map(|s| s[0]).collect();
            for (s, &us) in u.iter().enumerate() {
                let want = 2.0 * sigmoid(logits[s]);
                assert!(
                    (us - want).abs() <= 1e-6,
                    "write factor {s}: {us} vs {want}"
                );
                assert!(
                    (0.0..=2.0).contains(&want),
                    "write factor {s} outside [0,2]"
                );
                if logits[s].abs() <= 10.0 {
                    assert!(want > 0.0 && want < 2.0, "write factor {s} not open");
                }
            }
        }
    }

    #[test]
    fn retention_stays_inside_the_bound() {
        let mut w = WideResidual::new(&cfg(3, 2)).unwrap();
        for z in [-1000.0f32, -10.0, -1.0, 0.0, 1.0, 10.0, 1000.0] {
            w.retention_logit = vec![z; 3];
            for r in w.retention() {
                // The spec's open bound is a real-arithmetic invariant; f32
                // saturation at extreme logits rounds it to the endpoints.
                assert!(r >= 0.9 && r <= 1.0, "retention {r} for logit {z}");
                if z.abs() <= 10.0 {
                    assert!(r > 0.9 && r < 1.0, "retention {r} for logit {z}");
                }
            }
        }
        // The identity reading (`r = 1`) is the +inf logit used by the
        // plain-residual test.
        w.retention_logit = vec![f32::INFINITY; 3];
        assert!(w.retention().iter().all(|&r| r == 1.0));
        // The configured 0.999 init comes back out for `new`.
        let w = WideResidual::new(&cfg(3, 2)).unwrap();
        for r in w.retention() {
            assert!((r - 0.999).abs() < 1e-6, "retention init {r}");
        }
    }

    #[test]
    fn thousand_steps_do_not_blow_up() {
        let (n, dim) = (3, 8);
        let mut rng = Lcg::new(3);
        let mut w = WideResidual::new(&cfg(n, dim)).unwrap();
        w.read_logit = rng.vec(n, 1.0);
        w.write_logit = rng.vec(n, 1.0);
        w.retention_logit = rng.vec(n, 2.0);
        w.streams = (0..n).map(|_| rng.vec(dim, 0.5)).collect();
        let start: Vec<f32> = w.streams.iter().map(|s| norm(s)).collect();
        let ys: Vec<Vec<f32>> = (0..1000)
            .map(|_| {
                let mut y = rng.vec(dim, 1.0);
                let len = norm(&y);
                if len > 0.0 {
                    for v in &mut y {
                        *v /= len;
                    }
                }
                y
            })
            .collect();
        for y in &ys {
            w.write(y).unwrap();
        }
        for (s, stream) in w.streams.iter().enumerate() {
            let got = norm(stream);
            assert!(got.is_finite(), "stream {s} is not finite");
            // Each step adds at most `u_s <= 2` of a unit-norm update.
            assert!(got <= start[s] + 2000.0, "stream {s} grew to {got}");
        }

        // Non-vacuity: `r > 1` must break the same bound, so the assertion
        // above is not trivially true.
        let mut bad = WideResidual::new(&cfg(n, dim)).unwrap();
        bad.read_logit = w.read_logit.clone();
        bad.write_logit = w.write_logit.clone();
        bad.retention_logit = vec![-10.0; n];
        bad.max_forget = -0.01;
        let mut worst = 0.0f32;
        for y in &ys {
            bad.write(y).unwrap();
            worst = worst.max(bad.streams.iter().map(|s| norm(s)).fold(0.0, f32::max));
        }
        assert!(worst > 1000.0, "r > 1 did not blow up: {worst}");
    }

    #[test]
    fn one_stream_is_a_plain_residual() {
        let dim = 3;
        let ys = [
            vec![1.0, -2.0, 0.5],
            vec![0.25, 0.5, -1.0],
            vec![-1.0, 0.0, 2.0],
        ];

        let mut w = WideResidual::new(&cfg(1, dim)).unwrap();
        w.read_logit = vec![f32::INFINITY];
        w.write_logit = vec![0.0];
        w.readout_logit = vec![f32::INFINITY];
        w.retention_logit = vec![f32::INFINITY];
        let mut sum = vec![0.0f32; dim];
        for y in &ys {
            for (s, v) in sum.iter_mut().zip(y) {
                *s += v;
            }
            assert_eq!(w.write(y).unwrap(), sum);
            assert_eq!(w.read().unwrap(), sum);
            assert_eq!(w.readout().unwrap(), sum);
            assert_eq!(w.retention(), vec![1.0]);
        }

        // Three streams with read = e_0, write = e_0 and r_0 = 1: stream 0 is
        // the plain residual, streams 1-2 stay exactly zero.
        let mut w = WideResidual::new(&cfg(3, dim)).unwrap();
        w.read_logit = vec![f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        w.write_logit = vec![0.0, f32::NEG_INFINITY, f32::NEG_INFINITY];
        w.retention_logit = vec![f32::INFINITY, 0.0, 0.0];
        let mut sum = vec![0.0f32; dim];
        for y in &ys {
            for (s, v) in sum.iter_mut().zip(y) {
                *s += v;
            }
            assert_eq!(w.write(y).unwrap(), sum);
            assert_eq!(w.streams[0], sum);
            assert_eq!(w.streams[1], vec![0.0; dim]);
            assert_eq!(w.streams[2], vec![0.0; dim]);
        }
    }

    #[test]
    fn dormant_streams_do_not_change_active_ones() {
        let dim = 4;
        let logits = [0.5f32, -1.0, 2.0];
        let retention = [0.3f32, -0.7, 1.5];
        let ys = [
            vec![0.1, -0.4, 0.7, 0.2],
            vec![-0.3, 0.2, 0.5, -0.6],
            vec![0.8, 0.1, -0.2, 0.4],
        ];
        let run = |n: usize| {
            let mut w = WideResidual::new(&cfg(n, dim)).unwrap();
            w.read_logit = pad(&logits, n, f32::NEG_INFINITY);
            w.write_logit = pad(&logits, n, f32::NEG_INFINITY);
            w.retention_logit = pad(&retention, n, 0.0);
            for y in &ys {
                w.write(y).unwrap();
            }
            (w.read().unwrap(), w.streams[..3].to_vec())
        };
        let base = run(3);
        for n in [4usize, 5, 8] {
            let got = run(n);
            assert_eq!(got.0, base.0, "read changed with {n} streams");
            assert_eq!(got.1, base.1, "active streams changed with {n} streams");
        }
    }

    fn pad(v: &[f32], n: usize, fill: f32) -> Vec<f32> {
        v.iter()
            .copied()
            .chain(std::iter::repeat(fill))
            .take(n)
            .collect()
    }

    #[test]
    fn embedding_is_repeated_into_every_stream() {
        let embed = [0.5f32, -1.0, 2.0];
        let mut w = WideResidual::new(&cfg(3, 3)).unwrap();
        for s in &mut w.streams {
            s.copy_from_slice(&embed);
        }
        let h = w.read().unwrap();
        let mix: f32 = w.read_logit.iter().map(|&z| sigmoid(z)).sum();
        for (j, &e) in embed.iter().enumerate() {
            assert!((h[j] - mix * e).abs() <= 1e-6, "read[{j}] = {}", h[j]);
        }
        // Equal write factors keep the three streams equal after a write.
        w.write(&[1.0, -0.5, 0.25]).unwrap();
        assert_eq!(w.streams[0], w.streams[1]);
        assert_eq!(w.streams[1], w.streams[2]);
    }

    #[test]
    fn degenerate_inputs() {
        let mut d = WideResidual::default();
        assert!(d.read().is_err());
        assert!(d.write(&[1.0]).is_err());
        assert!(d.readout().is_err());

        // Width mismatch and wrong input length are rejected.
        let mut w = WideResidual::new(&cfg(2, 3)).unwrap();
        w.streams[1] = vec![0.0; 2];
        assert!(w.read().is_err());
        let mut w = WideResidual::new(&cfg(2, 3)).unwrap();
        assert!(w.write(&[1.0, 2.0]).is_err());
        w.write_logit.pop();
        assert!(w.write(&[1.0, 2.0, 3.0]).is_err());

        // A zero output only decays the streams.
        let mut w = WideResidual::new(&cfg(2, 2)).unwrap();
        w.streams = vec![vec![1.0, -2.0], vec![3.0, 4.0]];
        w.retention_logit = vec![0.0, 0.0];
        let before = w.streams.clone();
        let r = w.retention();
        w.write(&[0.0, 0.0]).unwrap();
        for s in 0..2 {
            for j in 0..2 {
                assert_eq!(w.streams[s][j], r[s] * before[s][j]);
            }
        }

        // All-equal logits give equal factors.
        let mut w = WideResidual::new(&cfg(3, 3)).unwrap();
        w.read_logit = vec![2.0; 3];
        for s in 0..3 {
            w.streams[s][s] = 1.0;
        }
        for v in w.read().unwrap() {
            assert!((v - sigmoid(2.0)).abs() < 1e-6);
        }

        // NaN logits propagate instead of being silently skipped.
        w.read_logit = vec![f32::NAN, 0.0, 1.0];
        assert!(w.read().unwrap().iter().all(|v| v.is_nan()));

        // `new` rejects an unset or out-of-range retention.
        assert!(WideResidual::new(&NemoConfig::default()).is_err());
        let mut c = cfg(3, 3);
        c.wide_retention = 0.0;
        assert!(WideResidual::new(&c).is_err());
    }
}

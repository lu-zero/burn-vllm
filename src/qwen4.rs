//! Qwen4 (`qwen4exp`) tensor inventory and CPU forward pass.
//!
//! The reference is llama.cpp `src/models/qwen4exp.cpp` (plus `delta-net-base.cpp`,
//! `llama-graph.cpp` and the ggml CPU kernels it lowers to). This is a CPU-first
//! port like [`crate::inkling2`]: it reads mmap'd GGUF bytes directly and uses
//! `cpu_moe::dot_q8` / `quant::dequant` for the matrix products, so it runs
//! without the CubeCL backend.
//!
//! Architecture summary:
//! - hyper-connections: `hc` parallel residual streams of width `hidden`, each
//!   block mixing them twice (before the token mixer and before the MoE);
//! - hybrid attention: gated delta-net linear attention on most blocks, full
//!   GQA + QSA (block-sparse indexer) every `full_attention_interval`-th block;
//! - MoE with a softmax router (top-k) plus a sigmoid-gated shared expert;
//! - one PLE block: n-gram hash embeddings added into the residual streams.

use anyhow::{Result, ensure};
use half::f16;
use lm_loader::{GgmlType, Gguf, TensorInfo};
use rayon::prelude::*;

pub use lm_loader::Qwen4Config as Config;

/// Validate the global and per-layer tensor inventory of a Qwen4 checkpoint.
pub fn validate(g: &Gguf) -> Result<()> {
    validate_with_ple(g, None)
}

/// [`validate`] with the PLE n-gram table allowed in its own GGUF shard.
pub fn validate_with_ple(g: &Gguf, ple: Option<&Gguf>) -> Result<()> {
    lm_loader::validate_qwen4_with_ple(g, ple)?;
    Ok(())
}

#[allow(dead_code)]
fn validate_main_only(g: &Gguf) -> Result<()> {
    lm_loader::validate_qwen4(g)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Small f32 helpers mirroring the ggml CPU kernels
// ---------------------------------------------------------------------------

/// RMSNorm with a per-channel weight, summing squares in f64 like ggml's
/// `ggml_compute_forward_rms_norm_f32` (`ggml_float` is double).
fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut sum = 0.0f64;
    for &v in x {
        sum += (v * v) as f64;
    }
    let scale = 1.0 / ((sum / x.len() as f64) as f32 + eps).sqrt();
    x.iter().zip(w).map(|(&v, &s)| v * scale * s).collect()
}

/// Grouped RMSNorm over each `hidden`-wide stream of `hc` streams, with the
/// `[hidden, hc]` gamma stored flat (`s * hidden + i`).
fn grouped_norm(x: &[f32], w: &[f32], hidden: usize, hc: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for s in 0..hc {
        let src = &x[s * hidden..(s + 1) * hidden];
        let dst = &mut out[s * hidden..(s + 1) * hidden];
        dst.copy_from_slice(&rms_norm(src, &w[s * hidden..(s + 1) * hidden], eps));
    }
    out
}

/// `build_gdn_l2_norm`: RMSNorm with `eps / n` and no weight, then `1/sqrt(n)`.
fn gdn_l2_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mut sum = 0.0f64;
    for &v in x {
        sum += (v * v) as f64;
    }
    let scale = 1.0 / ((sum / x.len() as f64) as f32 + eps / n).sqrt() / n.sqrt();
    x.iter().map(|&v| v * scale).collect()
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// One matrix-vector product in a batched dispatch: `rows` output rows of
/// `cols` weights each, dotted against `x` (`[cols, n]`, token-major).
struct MatSpec<'a> {
    ty: GgmlType,
    raw: &'a [u8],
    rows: usize,
    cols: usize,
    x: &'a [f32],
}

/// The exact per-row dot: dequantized weights times activations, summed in f64.
#[inline]
fn row_dot_exact(w: &[f32], x: &[f32]) -> f32 {
    w.iter()
        .zip(x)
        .map(|(a, b)| (*a as f64) * (*b as f64))
        .sum::<f64>() as f32
}

/// `QWEN4_F64=1` forces the old whole-row f64 accumulation for an A/B check.
fn use_f64_path() -> bool {
    static F64: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F64.get_or_init(|| std::env::var_os("QWEN4_F64").is_some())
}

/// How one spec's activations are prepared for its row dots.
enum Act {
    /// Dequantized activations; rows are dequantized and reduced in f64.
    Exact(Vec<f32>),
    /// Q8_K blocks for ggml's K-quant integer dots.
    K(Vec<crate::q8k::Q8K>),
    /// Per-32 Q8 blocks (f16 scale, i8 quants) for Q8_0.
    Q8_0(Vec<(f32, [i8; 32])>),
    /// cpu_moe's quantized-activation kernel (host SIMD when available).
    DotQ8(Vec<crate::cpu_moe::QuantX>, Vec<f32>),
}

/// Quantize activations to Q8_0 blocks the way `quantize_row_q8_0_ref` does:
/// quants from the unrounded scale, the stored scale rounded through f16.
fn quantize_q8_0_blocks(x: &[f32]) -> Vec<(f32, [i8; 32])> {
    x.as_chunks::<32>()
        .0
        .iter()
        .map(|src| {
            let amax = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            let mut q = [0i8; 32];
            for (o, &v) in q.iter_mut().zip(src) {
                *o = (v * id).round() as i8;
            }
            (f16::from_f32(d).to_f32(), q)
        })
        .collect()
}

/// Map a per-token function over `x` (`[cols, n]` token-major), in parallel when
/// there is enough work: each token's quantization is independent and its
/// result is unchanged, so the concatenation is identical.
fn par_map_cols<T: Send>(x: &[f32], cols: usize, f: impl Fn(&[f32]) -> T + Sync + Send) -> Vec<T> {
    if x.len() >= (1 << 15) && x.len() / cols > 1 {
        x.par_chunks_exact(cols).map(f).collect()
    } else {
        x.chunks_exact(cols).map(f).collect()
    }
}

fn prepare_act(ty: GgmlType, x: &[f32], cols: usize) -> Act {
    if !use_f64_path() {
        match ty {
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => {
                let per = par_map_cols(x, cols, |xt| {
                    crate::q8k::quantize_q8_k_blocks(xt).expect("K-quant row width")
                });
                return Act::K(per.into_iter().flatten().collect());
            }
            GgmlType::Q8_0 => {
                return Act::Q8_0(
                    par_map_cols(x, cols, quantize_q8_0_blocks)
                        .into_iter()
                        .flatten()
                        .collect(),
                );
            }
            // IQ4_XS keeps the existing fast kernel (host SIMD when available).
            GgmlType::Iq4Xs => {
                let per: Vec<(crate::cpu_moe::QuantX, Vec<f32>)> = par_map_cols(x, cols, |xt| {
                    (crate::cpu_moe::QuantX::from_f32(xt), xt.to_vec())
                });
                let (qx, xa): (Vec<_>, Vec<_>) = per.into_iter().unzip();
                return Act::DotQ8(qx, xa.concat());
            }
            _ => {}
        }
    }
    Act::Exact(par_map_cols(x, cols, |xt| quantize_act(ty, xt)).concat())
}

/// ggml's block-wise K-quant row dot: integer dot per 256-weight block, scaled
/// by the block scale, with the eight f32 lane accumulators kept across blocks.
#[inline]
fn dot_kquant_row(ty: GgmlType, w: &[u8], q: &[crate::q8k::Q8K]) -> f32 {
    match ty {
        GgmlType::Q4K => crate::q8k::dot_q4_k_q8_k_row(w, q).expect("Q4_K row"),
        GgmlType::Q5K => crate::q8k::dot_q5_k_q8_k_row(w, q).expect("Q5_K row"),
        GgmlType::Q6K => crate::q8k::dot_q6_k_q8_k_row(w, q).expect("Q6_K row"),
        _ => unreachable!("not a K-quant"),
    }
}

/// Multi-token K-quant row: one weight row, `n` activation columns.
#[inline]
fn dot_kquant_row_multi(
    ty: GgmlType,
    w: &[u8],
    q: &[crate::q8k::Q8K],
    n: usize,
    out: &mut [f32],
    scratch: &mut [f32],
) {
    let r = match ty {
        GgmlType::Q4K => crate::q8k::dot_q4_k_q8_k_row_multi(w, q, n, out, scratch),
        GgmlType::Q5K => crate::q8k::dot_q5_k_q8_k_row_multi(w, q, n, out, scratch),
        GgmlType::Q6K => crate::q8k::dot_q6_k_q8_k_row_multi(w, q, n, out, scratch),
        _ => unreachable!("not a K-quant"),
    };
    r.expect("K-quant multi row");
}

/// Multi-token Q8_0 row: each weight block is loaded once and dotted against
/// every token's Q8 block. Per-token accumulation order is unchanged, so each
/// token's result matches the single-token loop bit for bit.
#[inline]
fn q8_0_row_multi(
    raw: &[u8],
    blocks: &[(f32, [i8; 32])],
    n: usize,
    out: &mut [f32],
    acc: &mut [f32],
) {
    let nb = blocks.len() / n;
    acc[..n].fill(0.0);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        for j in 0..nb {
            let wb = &raw[j * 34..];
            let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
            let w0 = vld1q_s8(wb.as_ptr().add(2) as *const i8);
            let w1 = vld1q_s8(wb.as_ptr().add(18) as *const i8);
            for ti in 0..n {
                let (dx, qx) = &blocks[ti * nb + j];
                let x0 = vld1q_s8(qx.as_ptr());
                let x1 = vld1q_s8(qx.as_ptr().add(16));
                let p0 = vmlal_s8(
                    vmull_s8(vget_low_s8(w0), vget_low_s8(x0)),
                    vget_high_s8(w0),
                    vget_high_s8(x0),
                );
                let p1 = vmlal_s8(
                    vmull_s8(vget_low_s8(w1), vget_low_s8(x1)),
                    vget_high_s8(w1),
                    vget_high_s8(x1),
                );
                let sumi = vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
                acc[ti] += dw * dx * sumi as f32;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for j in 0..nb {
            let wb = &raw[j * 34..];
            let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
            for ti in 0..n {
                let (dx, qx) = &blocks[ti * nb + j];
                let mut sumi = 0i32;
                for l in 0..32 {
                    sumi += wb[2 + l] as i8 as i32 * qx[l] as i32;
                }
                acc[ti] += dw * dx * sumi as f32;
            }
        }
    }
    out[..n].copy_from_slice(&acc[..n]);
}

struct SpecMeta {
    rb: usize,
    n: usize,
    act: Act,
}

/// Fixed worker pool for the row-parallel matvec batches.
///
/// rayon re-enters its scheduler (and crossbeam-epoch's reclamation domain) for
/// every split and steal, and a batch dispatch happens hundreds of times per
/// token, so that bookkeeping ends up a large fraction of the profile. Here the
/// workers stay alive across dispatches: the caller publishes one job, bumps a
/// generation counter, and everybody (caller included) pulls row batches from a
/// shared atomic cursor until it is exhausted.
mod rowpool {
    use std::any::Any;
    use std::cell::RefCell;
    use std::panic::{self, AssertUnwindSafe};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::thread::{self, JoinHandle};

    use super::{
        Act, MatSpec, SpecMeta, dot_kquant_row, dot_kquant_row_multi, q8_0_row_multi, row_dot_exact,
    };

    /// Never exceed this many threads, however many CPUs the host reports.
    const MAX_THREADS: usize = 32;

    pub(super) struct RowJob<'a> {
        pub specs: &'a [MatSpec<'a>],
        pub meta: &'a [SpecMeta],
        /// `(spec, row_start, row_end)` work units, most expensive first.
        pub units: &'a [(usize, usize, usize)],
        /// One token-major output buffer per spec.
        pub outs: &'a [*mut f32],
        pub max_cols: usize,
        pub max_n: usize,
    }

    // Rows write disjoint elements of the per-spec token-major buffers, so no
    // two workers ever touch the same element even though they share pointers.
    unsafe impl Sync for RowJob<'_> {}
    unsafe impl Send for RowJob<'_> {}

    impl RowJob<'_> {
        /// Rows `start..end` all belong to spec `si`: the activation match and
        /// the per-spec constants are hoisted out of the row loop.
        #[inline]
        fn segment(&self, si: usize, start: usize, end: usize, w: &mut [f32]) {
            let s = &self.specs[si];
            let m = &self.meta[si];
            let stride = s.rows;
            let base = self.outs[si];
            // The buffer is token-major `[rows, n]`: row r of token ti lives at
            // `ti * stride + r`. Writes go through the raw base pointer so the
            // per-row ranges never form overlapping `&mut` slices; each element
            // is written by exactly one row.
            match &m.act {
                Act::Exact(xa) => {
                    for row in start..end {
                        crate::quant::dequant(
                            s.ty,
                            &s.raw[row * m.rb..(row + 1) * m.rb],
                            &mut w[..s.cols],
                        )
                        .expect("validated matrix row");
                        for ti in 0..m.n {
                            let v =
                                row_dot_exact(&w[..s.cols], &xa[ti * s.cols..(ti + 1) * s.cols]);
                            unsafe { *base.add(ti * stride + row) = v };
                        }
                    }
                }
                Act::K(blocks) => {
                    let nb = s.cols / 256;
                    for row in start..end {
                        let row_raw = &s.raw[row * m.rb..(row + 1) * m.rb];
                        if m.n == 1 {
                            let v = dot_kquant_row(s.ty, row_raw, &blocks[..nb]);
                            unsafe { *base.add(row) = v };
                        } else {
                            let (lanes, rest) = w.split_at_mut(m.n * 8);
                            let obuf = &mut rest[..m.n];
                            dot_kquant_row_multi(s.ty, row_raw, blocks, m.n, obuf, lanes);
                            for (ti, &v) in obuf.iter().enumerate() {
                                unsafe { *base.add(ti * stride + row) = v };
                            }
                        }
                    }
                }
                Act::Q8_0(blocks) => {
                    for row in start..end {
                        let row_raw = &s.raw[row * m.rb..(row + 1) * m.rb];
                        let (lanes, rest) = w.split_at_mut(m.n * 8);
                        let obuf = &mut rest[..m.n];
                        q8_0_row_multi(row_raw, blocks, m.n, obuf, lanes);
                        for (ti, &v) in obuf.iter().enumerate() {
                            unsafe { *base.add(ti * stride + row) = v };
                        }
                    }
                }
                Act::DotQ8(qx, xa) => {
                    for row in start..end {
                        let row_raw = &s.raw[row * m.rb..(row + 1) * m.rb];
                        let obuf = &mut w[..m.n];
                        crate::cpu_moe::dot_q8_multi(s.ty, row_raw, qx, xa, obuf, 1);
                        for (ti, &v) in obuf.iter().enumerate() {
                            unsafe { *base.add(ti * stride + row) = v };
                        }
                    }
                }
            }
        }

        fn run(&self, w: &mut Vec<f32>, next: &AtomicUsize, _threads: usize) {
            let need = self.max_cols.max(self.max_n * 9);
            if w.len() < need {
                w.resize(need, 0.0);
            }
            loop {
                let u = next.fetch_add(1, Ordering::Relaxed);
                if u >= self.units.len() {
                    break;
                }
                let (si, start, end) = self.units[u];
                self.segment(si, start, end, w);
            }
        }
    }

    struct Inner {
        generation: Padded<AtomicU64>,
        next_row: Padded<AtomicUsize>,
        done: Padded<AtomicUsize>,
        /// `*const RowJob` as a usize; valid until `done` reaches `workers`.
        job: Padded<AtomicUsize>,
        /// Thread waiting for the current dispatch, tagged with its generation
        /// so a straggler from the previous dispatch cannot consume it.
        caller: Mutex<Option<(u64, thread::Thread)>>,
        panic: Mutex<Option<Box<dyn Any + Send>>>,
        workers: usize,
    }

    /// Keep each hot atomic on its own cache line: the caller polls `done`
    /// while every worker hammers `next_row`, and sharing a line turns those
    /// loads into a coherence storm.
    #[repr(align(64))]
    struct Padded<T>(T);

    impl<T> std::ops::Deref for Padded<T> {
        type Target = T;
        fn deref(&self) -> &T {
            &self.0
        }
    }

    struct Pool {
        inner: Arc<Inner>,
        handles: Vec<JoinHandle<()>>,
    }

    fn thread_count() -> usize {
        std::env::var("BURN_CPU_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .or_else(|| {
                std::env::var("RAYON_NUM_THREADS")
                    .ok()
                    .and_then(|s| s.parse().ok())
            })
            .or_else(|| thread::available_parallelism().ok().map(|n| n.get()))
            .unwrap_or(8)
            .clamp(1, MAX_THREADS)
    }

    static POOL: OnceLock<Pool> = OnceLock::new();
    /// Serializes dispatches: there is one published job at a time.
    static GATE: Mutex<()> = Mutex::new(());

    thread_local! {
        static CALLER_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    }

    struct DoneGuard<'a> {
        inner: &'a Inner,
        generation: u64,
    }
    impl Drop for DoneGuard<'_> {
        fn drop(&mut self) {
            if self.inner.done.fetch_add(1, Ordering::Release) + 1 != self.inner.workers {
                return;
            }
            let mut slot = self.inner.caller.lock().unwrap();
            if slot.as_ref().is_some_and(|(g, _)| *g == self.generation) {
                let (_, t) = slot.take().unwrap();
                drop(slot);
                t.unpark();
            }
        }
    }

    impl Pool {
        fn new(threads: usize) -> Self {
            // The caller participates, so only `threads - 1` extra threads.
            let workers = threads - 1;
            let inner = Arc::new(Inner {
                generation: Padded(AtomicU64::new(0)),
                next_row: Padded(AtomicUsize::new(0)),
                done: Padded(AtomicUsize::new(0)),
                job: Padded(AtomicUsize::new(0)),
                caller: Mutex::new(None),
                panic: Mutex::new(None),
                workers,
            });
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                let inner = Arc::clone(&inner);
                handles.push(
                    thread::Builder::new()
                        .name("qwen4-row".into())
                        .spawn(move || worker(inner))
                        .expect("spawn row worker"),
                );
            }
            Pool { inner, handles }
        }

        fn run(&self, job: &RowJob<'_>) {
            let _gate = GATE.lock().unwrap();
            let inner = &*self.inner;
            inner.next_row.store(0, Ordering::Relaxed);
            inner.done.store(0, Ordering::Relaxed);
            inner
                .job
                .store(std::ptr::from_ref(job) as usize, Ordering::Release);
            let generation = inner.generation.load(Ordering::Relaxed) + 1;
            *inner.caller.lock().unwrap() = Some((generation, thread::current()));
            inner.generation.fetch_add(1, Ordering::Release);
            for h in &self.handles {
                h.thread().unpark();
            }
            let result = CALLER_SCRATCH.with(|s| {
                let mut w = s.borrow_mut();
                panic::catch_unwind(AssertUnwindSafe(|| {
                    job.run(&mut w, &inner.next_row, inner.workers + 1)
                }))
            });
            let mut spins = 0u32;
            while inner.done.load(Ordering::Acquire) < inner.workers {
                if spins < 1024 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    thread::park();
                    spins = 0;
                }
            }
            // Every worker has stopped touching `job`, so it may be dropped.
            std::hint::black_box(job);
            let worker_panic = inner.panic.lock().unwrap().take();
            if let Some(p) = worker_panic {
                panic::resume_unwind(p);
            }
            if let Err(p) = result {
                panic::resume_unwind(p);
            }
        }
    }

    fn worker(inner: Arc<Inner>) {
        let mut w: Vec<f32> = Vec::new();
        let mut seen = 0u64;
        loop {
            let mut spins = 0u32;
            loop {
                let g = inner.generation.load(Ordering::Acquire);
                if g != seen {
                    seen = g;
                    break;
                }
                if spins < 64 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    thread::park();
                    spins = 0;
                }
            }
            let job = unsafe { &*(inner.job.load(Ordering::Acquire) as *const RowJob<'_>) };
            let guard = DoneGuard {
                inner: &inner,
                generation: seen,
            };
            let res = panic::catch_unwind(AssertUnwindSafe(|| {
                job.run(&mut w, &inner.next_row, inner.workers + 1)
            }));
            if let Err(p) = res
                && let Ok(mut slot) = inner.panic.lock()
            {
                slot.get_or_insert(p);
            }
            drop(guard);
        }
    }

    pub(super) fn run(job: &RowJob<'_>) {
        POOL.get_or_init(|| Pool::new(thread_count())).run(job);
    }
}

/// Run a batch of matrix-vector products in one rayon dispatch.
///
/// Every row of every spec is an independent dot product, so batching changes
/// only who computes a row, never how: each row is still dotted exactly as a
/// single-spec dispatch did.
///
/// K-quant rows (Q4_K/Q5_K/Q6_K) and Q8_0 rows use ggml's own block-wise form
/// (integer dot, block scale, f32 accumulation); everything else dequantizes
/// and reduces in f64. `QWEN4_F64=1` restores the f64 path for all types.
fn dispatch_specs(specs: &[MatSpec<'_>]) -> Result<Vec<Vec<f32>>> {
    ensure!(!specs.is_empty(), "empty matvec batch");
    let mut meta = Vec::with_capacity(specs.len());
    let mut max_cols = 0usize;
    let mut max_n = 0usize;
    for s in specs {
        ensure!(
            s.cols > 0 && s.x.len().is_multiple_of(s.cols),
            "input {} is not a multiple of {}",
            s.x.len(),
            s.cols
        );
        let n = s.x.len() / s.cols;
        let rb = s.ty.row_bytes(s.cols)?;
        ensure!(
            s.raw.len() >= s.rows * rb,
            "{} bytes for {} rows of {} bytes ({:?})",
            s.raw.len(),
            s.rows,
            rb,
            s.ty
        );
        let act = prepare_act(s.ty, s.x, s.cols);
        meta.push(SpecMeta { rb, n, act });
        max_cols = max_cols.max(s.cols);
        max_n = max_n.max(n);
    }
    // Split every spec into row chunks and hand the most expensive chunks out
    // first: a thread that draws a heavy chunk starts it early while the others
    // drain the cheap ones, instead of everybody idling behind one straggler.
    // The chunk count follows each spec's share of the total work, so a batch
    // has a bounded number of units (few enough that the shared cursor stays
    // cheap, many enough for balance).
    let total_cost: f64 = specs
        .iter()
        .enumerate()
        .map(|(si, s)| (s.rows * s.cols * meta[si].n) as f64)
        .sum();
    let mut units: Vec<(usize, usize, usize)> = Vec::new();
    for (si, s) in specs.iter().enumerate() {
        let cost = (s.rows * s.cols * meta[si].n) as f64;
        let target = 128.0 * cost / total_cost.max(1.0);
        let u = (target.round() as usize).clamp(1, s.rows);
        let chunk = s.rows.div_ceil(u).max(1);
        let mut r = 0;
        while r < s.rows {
            let e = (r + chunk).min(s.rows);
            units.push((si, r, e));
            r = e;
        }
    }
    if max_n > 1 {
        // Unequal per-row cost only exists once a spec carries several
        // activation columns; a decode dispatch is small enough that sorting
        // costs more than the straggler it removes.
        let cost = |&(si, a, b): &(usize, usize, usize)| {
            std::cmp::Reverse((b - a) * specs[si].cols * meta[si].n)
        };
        units.sort_by_key(cost);
    }
    let mut outs: Vec<Vec<f32>> = specs
        .iter()
        .enumerate()
        .map(|(si, s)| vec![0.0f32; s.rows * meta[si].n])
        .collect();
    let ptrs: Vec<*mut f32> = outs.iter_mut().map(|v| v.as_mut_ptr()).collect();
    let job = rowpool::RowJob {
        specs,
        meta: &meta,
        units: &units,
        outs: &ptrs,
        max_cols,
        max_n,
    };
    rowpool::run(&job);
    Ok(outs)
}

/// One row of a GGUF tensor, dequantized into `out`.
fn dequant_row(ty: GgmlType, raw: &[u8], out: &mut [f32]) {
    crate::quant::dequant(ty, raw, out).expect("validated tensor row");
}

/// Round to bf16, as `ggml_compute_fp32_to_bf16` does (round to nearest even).
fn bf16_round(v: f32) -> f32 {
    let bits = v.to_bits();
    if bits & 0x7fff_ffff > 0x7f80_0000 {
        return f32::from_bits((bits >> 16) | 64);
    }
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// The activation rounding llama.cpp applies before a quantized dot: the
/// activation is quantized to the weight's `vec_dot_type` and used dequantized.
/// Reproducing it keeps the port's error at accumulation-order level instead of
/// activation-quantization level.
fn quantize_act(ty: GgmlType, x: &[f32]) -> Vec<f32> {
    match ty {
        // F32 and F16 weights dot against raw f32 activations
        GgmlType::F32 | GgmlType::F16 => x.to_vec(),
        GgmlType::Bf16 => x.iter().map(|&v| bf16_round(v)).collect(),
        // Q8_0: per-32 scale stored as f16
        GgmlType::Q8_0 | GgmlType::Iq4Nl => {
            let mut out = vec![0.0f32; x.len()];
            for (dst, src) in out
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(x.as_chunks::<32>().0)
            {
                let amax = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                let d16 = f16::from_f32(d).to_f32();
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                for (o, &v) in dst.iter_mut().zip(src) {
                    *o = d16 * (v * id).round();
                }
            }
            out
        }
        // Q8_K: per-256 block, scale from the signed value of largest magnitude
        _ => {
            let mut out = vec![0.0f32; x.len()];
            for (dst, src) in out
                .as_chunks_mut::<256>()
                .0
                .iter_mut()
                .zip(x.as_chunks::<256>().0)
            {
                let mut amax = 0.0f32;
                let mut max = 0.0f32;
                for &v in src {
                    if v.abs() > amax {
                        amax = v.abs();
                        max = v;
                    }
                }
                if amax == 0.0 {
                    dst.fill(0.0);
                    continue;
                }
                let iscale = -127.0 / max;
                let d = 1.0 / iscale;
                for (o, &v) in dst.iter_mut().zip(src) {
                    let q = (iscale * v).round_ties_even().min(127.0);
                    *o = d * q;
                }
            }
            out
        }
    }
}

/// In-place IMRoPE of one head, mirroring `ggml_mrope_cache_init` +
/// `rotate_pairs` for `GGML_ROPE_TYPE_IMROPE`: NeoX pairs `(j, j + n_rot/2)`,
/// frequency `base^(-2j/n_rot)` and the interleaved M-RoPE section layout.
fn rope_im(x: &mut [f32], n_rot: usize, pos: [usize; 4], sections: [usize; 4], freq_base: f32) {
    if n_rot == 0 {
        return;
    }
    let half = n_rot / 2;
    let theta_scale = freq_base.powf(-2.0 / n_rot as f32);
    let sect_dims = sections.iter().sum::<usize>();
    assert!(sect_dims > 0 && sect_dims <= half, "bad rope sections");
    let mut theta = [pos[0] as f32, pos[1] as f32, pos[2] as f32, pos[3] as f32];
    for j in 0..half {
        let sector = j % sect_dims;
        let theta_pos = if sector % 3 == 1 && sector < 3 * sections[1] {
            theta[1]
        } else if sector % 3 == 2 && sector < 3 * sections[2] {
            theta[2]
        } else if sector % 3 == 0 && sector < 3 * sections[0] {
            theta[0]
        } else {
            theta[3]
        };
        let (sin, cos) = theta_pos.sin_cos();
        let x0 = x[j];
        let x1 = x[j + half];
        x[j] = x0 * cos - x1 * sin;
        x[j + half] = x0 * sin + x1 * cos;
        for t in &mut theta {
            *t *= theta_scale;
        }
    }
}

/// Round through f16, like the f16 KV cache the reference stores K/V in.
#[inline]
fn via_f16(v: f32) -> f32 {
    f16::from_f32(v).to_f32()
}

// ---------------------------------------------------------------------------
// Trace
// ---------------------------------------------------------------------------

/// Named tensors captured during a forward pass, flat in ggml memory order
/// (`ne0` fastest), for comparison against a `llama-eval-callback` oracle.
#[derive(Default)]
pub struct Trace {
    entries: Vec<(String, Vec<f32>)>,
}

impl Trace {
    pub fn push(&mut self, name: impl Into<String>, data: &[f32]) {
        self.entries.push((name.into(), data.to_vec()));
    }

    pub fn entries(&self) -> &[(String, Vec<f32>)] {
        &self.entries
    }
}

type TraceRef<'t> = Option<&'t mut Trace>;

fn trace_push(trace: &mut TraceRef<'_>, name: impl Into<String>, data: &[f32]) {
    if let Some(tr) = trace.as_mut() {
        tr.push(name, data);
    }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// Full-attention KV cache of one full-attention block (single sequence).
#[derive(Default)]
struct KvSlot {
    /// Keys, `pos * kv_dim` f32 (already rounded through f16).
    keys: Vec<f32>,
    /// Values, `pos * kv_dim`.
    values: Vec<f32>,
    /// Raw QSA indexer keys, `pos * indexer_key_dim` (pre-norm, pre-RoPE).
    idx_keys: Vec<f32>,
}

/// Recurrent decode state: KV rows, delta-net state, conv histories, position.
pub struct State {
    kv: Vec<KvSlot>,
    /// GDN depthwise conv history per block: `(conv - 1) * conv_channels`.
    conv: Vec<Vec<f32>>,
    /// GDN state per block: `time_step_rank` heads of `state * state` rows
    /// stored transposed (`row j` is column j of S).
    ssm: Vec<Vec<f32>>,
    /// PLE conv history per PLE block: `(ple_conv - 1) * ple_ngram * hc_dim`.
    ple_conv: Vec<Vec<f32>>,
    /// Every token of the sequence so far, for the PLE n-gram predecessors.
    tokens: Vec<u32>,
    /// Number of processed tokens.
    pub pos: usize,
}

impl State {
    pub fn new(cfg: &Config) -> Self {
        Self {
            kv: (0..cfg.n_layer_all).map(|_| KvSlot::default()).collect(),
            conv: (0..cfg.n_layer_all)
                .map(|_| vec![0.0; (cfg.ssm_conv_kernel - 1) * cfg.ssm_conv_dim()])
                .collect(),
            ssm: (0..cfg.n_layer_all)
                .map(|_| vec![0.0; cfg.ssm_time_step_rank * cfg.ssm_state * cfg.ssm_state])
                .collect(),
            ple_conv: (0..cfg.n_layer_all)
                .map(|_| {
                    vec![0.0; cfg.ple_conv_kernel.saturating_sub(1) * cfg.ple_ngram * cfg.hc_dim()]
                })
                .collect(),
            tokens: Vec::new(),
            pos: 0,
        }
    }

    /// Forget the cached KV and recurrent state (keeps the allocations).
    pub fn reset(&mut self) {
        for kv in &mut self.kv {
            kv.keys.clear();
            kv.values.clear();
            kv.idx_keys.clear();
        }
        for c in &mut self.conv {
            c.fill(0.0);
        }
        for s in &mut self.ssm {
            s.fill(0.0);
        }
        for p in &mut self.ple_conv {
            p.fill(0.0);
        }
        self.tokens.clear();
        self.pos = 0;
    }
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

pub struct Model<'a> {
    g: &'a Gguf,
    // The PLE n-gram table may sit in its own GGUF shard (llama.cpp --ple).
    ple: Option<&'a Gguf>,
    cfg: Config,
}

impl<'a> Model<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        Self::new_with_ple(g, None)
    }

    /// [`Self::new`] with the PLE n-gram table read from its own GGUF shard.
    pub fn new_with_ple(g: &'a Gguf, ple: Option<&'a Gguf>) -> Result<Self> {
        validate_with_ple(g, ple)?;
        Ok(Self {
            g,
            ple,
            cfg: Config::from_gguf(g)?,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    fn tensor(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let t = self.g.tensor(name)?;
        Ok((t, self.g.bytes(t)))
    }

    /// Matvec over a 2-D weight tensor: `x` is `[cols, n]` token-major and the
    /// result is `[rows, n]` token-major. ggml stores weights [input, output],
    /// so each output row is an independent dot product.
    fn mat(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let (t, raw) = self.tensor(name)?;
        ensure!(t.dims.len() == 2, "{name}: expected a 2-D weight");
        let spec = MatSpec {
            ty: t.ty,
            raw,
            rows: t.dims[1] as usize,
            cols: t.dims[0] as usize,
            x,
        };
        Ok(dispatch_specs(&[spec])?.pop().expect("one output"))
    }

    /// Several 2-D matvecs over one rayon dispatch. Each entry is a tensor name
    /// and its own input; the outputs come back in the same order.
    fn mat_many(&self, items: &[(&str, &[f32])]) -> Result<Vec<Vec<f32>>> {
        let mut specs = Vec::with_capacity(items.len());
        for &(name, x) in items {
            let (t, raw) = self.tensor(name)?;
            ensure!(t.dims.len() == 2, "{name}: expected a 2-D weight");
            specs.push(MatSpec {
                ty: t.ty,
                raw,
                rows: t.dims[1] as usize,
                cols: t.dims[0] as usize,
                x,
            });
        }
        dispatch_specs(&specs)
    }

    /// A 1-D tensor as f32 values (F32/F16/quantized).
    fn f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.g.read_f32(name)?)
    }

    /// One expert's slice of a 3-D [cols, rows, experts] tensor.
    fn expert(&self, name: &str, e: usize) -> Result<(GgmlType, &[u8], usize, usize)> {
        let (t, raw) = self.tensor(name)?;
        ensure!(t.dims.len() == 3, "{name}: expected a 3-D expert tensor");
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        let rb = t.ty.row_bytes(cols)?;
        ensure!(
            raw.len() >= (e + 1) * rows * rb,
            "{name}: expert {e} out of bounds ({} bytes, need {})",
            raw.len(),
            (e + 1) * rows * rb
        );
        Ok((t.ty, &raw[e * rows * rb..(e + 1) * rows * rb], rows, cols))
    }

    /// Token embedding rows as `[hidden, n]`.
    fn embed_tokens(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let (t, raw) = self.tensor("token_embd.weight")?;
        let cols = t.dims[0] as usize;
        let rb = t.ty.row_bytes(cols)?;
        let mut out = vec![0.0f32; cols * tokens.len()];
        for (ti, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            ensure!(tok < t.dims[1] as usize, "token {tok} out of range");
            dequant_row(
                t.ty,
                &raw[tok * rb..(tok + 1) * rb],
                &mut out[ti * cols..(ti + 1) * cols],
            );
        }
        Ok(out)
    }

    /// PLE n-gram hash rows (`ple_heads` per token), from the token history.
    fn ple_rows(&self, st: &State, tokens: &[u32]) -> Vec<i32> {
        let cfg = &self.cfg;
        let ngram = cfg.ple_ngram;
        let per_gram = cfg.ple_heads_per_ngram;
        let eos = cfg.ple_eos_token;
        let base = st.tokens.len();
        let mut idx = vec![0i32; cfg.ple_heads * tokens.len()];
        let tok_at = |abs: usize| -> Option<u32> {
            if abs < base {
                st.tokens.get(abs).copied()
            } else {
                tokens.get(abs - base).copied()
            }
        };
        for (i, &tok) in tokens.iter().enumerate() {
            let abs = base + i;
            let mut ctx = vec![0u32; ngram];
            ctx[0] = tok;
            let mut cut = false;
            for (s, slot) in ctx.iter_mut().enumerate().skip(1) {
                let t = if cut {
                    None
                } else {
                    abs.checked_sub(s).and_then(tok_at)
                };
                cut = cut || t.is_none() || t == Some(eos);
                *slot = if cut { eos } else { t.unwrap() };
            }
            for n in 2..=ngram {
                let mut mixed = (ctx[0] as u64).wrapping_mul(cfg.ple_layer_multipliers[0]);
                for j in 1..n {
                    mixed ^= (ctx[j] as u64).wrapping_mul(cfg.ple_layer_multipliers[j]);
                }
                let hbase = (n - 2) * per_gram;
                for g in 0..per_gram {
                    let h = hbase + g;
                    idx[i * cfg.ple_heads + h] =
                        (mixed % cfg.ple_head_vocab_sizes[h] + cfg.ple_head_offsets[h]) as i32;
                }
            }
        }
        idx
    }

    /// Gather PLE table rows into `[hidden, n]` (`head_dim * heads` per token).
    fn gather_ple(&self, rows: &[i32], n: usize) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let src = if self.g.tensors.contains_key("per_layer_token_embd.weight") {
            self.g
        } else {
            self.ple.unwrap_or(self.g)
        };
        let t = src.tensor("per_layer_token_embd.weight")?;
        let raw = src.bytes(t);
        let hd = cfg.ple_head_dim;
        let width = hd * cfg.ple_heads;
        ensure!(t.dims[0] as usize == hd, "PLE table head width mismatch");
        let rb = t.ty.row_bytes(hd)?;
        let mut out = vec![0.0f32; width * n];
        for ti in 0..n {
            for h in 0..cfg.ple_heads {
                let row = rows[ti * cfg.ple_heads + h] as usize;
                ensure!(row < t.dims[1] as usize, "PLE row {row} out of range");
                let dst = &mut out[ti * width + h * hd..ti * width + (h + 1) * hd];
                dequant_row(t.ty, &raw[row * rb..(row + 1) * rb], dst);
            }
        }
        Ok(out)
    }

    // -- hyper-connections --------------------------------------------------

    /// `build_hc_mix`: returns the mixed `[hidden, n]` stream and the
    /// `[hc, n]` scatter weights (None when the mixer has no inject).
    #[allow(clippy::too_many_arguments)]
    fn hc_mix(
        &self,
        w_norm: &str,
        w_down_inject: Option<&str>,
        w_down: &str,
        w_up: &str,
        x: &[f32],
        n: usize,
        il: usize,
        occ: &str,
        trace: &mut TraceRef<'_>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let cfg = &self.cfg;
        let (hidden, hc, hc_dim, hc_lr) = (cfg.hidden, cfg.hc, cfg.hc_dim(), cfg.hc_low_rank);
        let w_norm = self.f32_vec(w_norm)?;
        let mut xn = vec![0.0f32; hc_dim * n];
        for t in 0..n {
            for s in 0..hc {
                let src = &x[t * hc_dim + s * hidden..t * hc_dim + (s + 1) * hidden];
                let w = &w_norm[s * hidden..(s + 1) * hidden];
                xn[t * hc_dim + s * hidden..t * hc_dim + (s + 1) * hidden]
                    .copy_from_slice(&rms_norm(src, w, cfg.eps));
            }
        }
        trace_push(trace, format!("hc_norm-{il}{occ}"), &xn);
        let scale = 1.0 / hc as f32;
        let (mut lo, inject) = match w_down_inject {
            Some(name) => {
                let mut li = self.mat(name, &xn)?;
                li.iter_mut().for_each(|v| *v *= scale);
                // li is [hc_lr + hc, n] token-major
                let stride = hc_lr + hc;
                let mut lo = vec![0.0f32; hc_lr * n];
                for t in 0..n {
                    lo[t * hc_lr..(t + 1) * hc_lr]
                        .copy_from_slice(&li[t * stride..t * stride + hc_lr]);
                }
                let mut inject = vec![0.0f32; hc * n];
                for t in 0..n {
                    for s in 0..hc {
                        inject[t * hc + s] = li[t * stride + hc_lr + s];
                    }
                }
                (lo, Some(inject))
            }
            None => {
                let mut lo = self.mat(w_down, &xn)?;
                lo.iter_mut().for_each(|v| *v *= scale);
                (lo, None)
            }
        };
        lo.iter_mut().for_each(|v| *v = silu(*v));
        let gate = self.mat(w_up, &lo)?;
        trace_push(trace, format!("hc_gate-{il}{occ}"), &gate);
        if let Some(inj) = &inject {
            trace_push(trace, format!("hc_inject-{il}{occ}"), inj);
        }
        let mut mixed = vec![0.0f32; hidden * n];
        for t in 0..n {
            for s in 0..hc {
                for i in 0..hidden {
                    let g = sigmoid(gate[t * hc_dim + s * hidden + i]);
                    mixed[t * hidden + i] += xn[t * hc_dim + s * hidden + i] * g;
                }
            }
            for i in 0..hidden {
                mixed[t * hidden + i] *= scale;
            }
        }
        trace_push(trace, format!("hc_mixed-{il}{occ}"), &mixed);
        Ok((mixed, inject))
    }

    /// `build_hc_combine`: `res += block_out * (2 * sigmoid(inject))` per stream.
    #[allow(clippy::too_many_arguments)]
    fn hc_combine(
        res: &mut [f32],
        block_out: &[f32],
        inject: &[f32],
        hidden: usize,
        hc: usize,
        n: usize,
        il: usize,
        occ: &str,
        trace: &mut TraceRef<'_>,
    ) {
        for t in 0..n {
            for s in 0..hc {
                let w = 2.0 * sigmoid(inject[t * hc + s]);
                for i in 0..hidden {
                    res[t * hc * hidden + i + s * hidden] += block_out[t * hidden + i] * w;
                }
            }
        }
        trace_push(trace, format!("hc_combine-{il}{occ}"), res);
    }

    // -- PLE ----------------------------------------------------------------

    /// `build_ple`: n-gram embedding added into every residual stream.
    fn ple_layer(
        &self,
        st: &mut State,
        li: usize,
        x: &[f32],
        emb: &[f32],
        n: usize,
        trace: &mut TraceRef<'_>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let (hidden, hc, hc_dim) = (cfg.hidden, cfg.hc, cfg.hc_dim());
        let b = format!("blk.{li}.");
        let eps = cfg.eps;

        let key_name = format!("{b}ple_key.weight");
        let value_name = format!("{b}ple_value.weight");
        // both read the PLE embedding: one dispatch
        let kv = self.mat_many(&[(&key_name, emb), (&value_name, emb)])?;
        let key = &kv[0]; // [hc_dim, n]
        let value = &kv[1]; // [hidden, n]
        let w_key = self.f32_vec(&format!("{b}ple_norm_key.weight"))?;
        let w_query = self.f32_vec(&format!("{b}ple_norm_query.weight"))?;
        let w_conv = self.f32_vec(&format!("{b}ple_norm_conv.weight"))?;

        let mut gated = vec![0.0f32; hc_dim * n];
        let mut gsum = vec![0.0f32; hc * n];
        let mut sall = vec![0.0f32; hc * n];
        for t in 0..n {
            let key_n = grouped_norm(&key[t * hc_dim..(t + 1) * hc_dim], &w_key, hidden, hc, eps);
            let query_n = grouped_norm(&x[t * hc_dim..(t + 1) * hc_dim], &w_query, hidden, hc, eps);
            let inv = 1.0 / (hidden as f32).sqrt();
            for s in 0..hc {
                let k = &key_n[s * hidden..(s + 1) * hidden];
                let q = &query_n[s * hidden..(s + 1) * hidden];
                let dot: f32 = (k
                    .iter()
                    .zip(q)
                    .map(|(a, b)| (*a as f64) * (*b as f64))
                    .sum::<f64>() as f32)
                    * inv;
                sall[t * hc + s] = dot;
                let mag = dot.abs().max(1e-6).sqrt();
                let g = sigmoid(dot.signum() * mag);
                gsum[t * hc + s] = g;
                for i in 0..hidden {
                    gated[t * hc_dim + s * hidden + i] = value[t * hidden + i] * g;
                }
            }
        }
        trace_push(trace, format!("ple_value-{li}"), value);
        trace_push(trace, format!("ple_s-{li}"), &sall);
        trace_push(trace, format!("ple_gate-{li}"), &gsum);
        trace_push(trace, format!("ple_gated_value-{li}"), &gated);

        // grouped norm over the gated value, then a dilated depthwise causal conv
        let mut normalized = vec![0.0f32; hc_dim * n];
        for t in 0..n {
            let seg = grouped_norm(
                &gated[t * hc_dim..(t + 1) * hc_dim],
                &w_conv,
                hidden,
                hc,
                eps,
            );
            normalized[t * hc_dim..(t + 1) * hc_dim].copy_from_slice(&seg);
        }
        let kern = cfg.ple_conv_kernel;
        let dil = cfg.ple_ngram;
        let hist_rows = (kern - 1) * dil;
        let w = self.f32_vec(&format!("{b}ple_conv1d.weight"))?; // [kern, hc_dim]
        let hist = &mut st.ple_conv[li];
        ensure!(hist.len() == hist_rows * hc_dim, "PLE conv history size");
        trace_push(trace, format!("ple_normalized-{li}"), &normalized);
        let mut out = x.to_vec();
        let mut conv_out = vec![0.0f32; hc_dim * n];
        for t in 0..n {
            let xt = &normalized[t * hc_dim..(t + 1) * hc_dim];
            for c in 0..hc_dim {
                let mut acc = 0.0f32;
                for kw in 0..kern {
                    let idx = kw * dil;
                    let v = if idx < hist_rows {
                        hist[idx * hc_dim + c]
                    } else {
                        xt[c]
                    };
                    // weights are [kern, channel] with the kernel index contiguous
                    acc += w[c * kern + kw] * v;
                }
                conv_out[t * hc_dim + c] = silu(acc);
                out[t * hc_dim + c] += gated[t * hc_dim + c] + conv_out[t * hc_dim + c];
            }
            hist.copy_within(hc_dim.., 0);
            hist[(hist_rows - 1) * hc_dim..].copy_from_slice(xt);
        }
        trace_push(trace, format!("ple_conv_out-{li}"), &conv_out);
        Ok(out)
    }

    // -- linear attention (gated delta net) ---------------------------------

    fn attn_linear(
        &self,
        st: &mut State,
        li: usize,
        x: &[f32],
        n: usize,
        trace: &mut TraceRef<'_>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let b = format!("blk.{li}.");
        let key_dim = cfg.ssm_key_dim();
        let value_dim = cfg.ssm_value_dim();
        let n_k = cfg.ssm_group_count;
        let n_v = cfg.ssm_time_step_rank;
        let hd = cfg.ssm_state;
        let conv = cfg.ssm_conv_kernel;
        let conv_dim = cfg.ssm_conv_dim();
        let eps = cfg.eps;

        let qkv_name = format!("{b}attn_qkv_gate.weight");
        let ba_name = format!("{b}ssm_beta_alpha.weight");
        // both projections read the same input: one dispatch
        let proj = self.mat_many(&[(&qkv_name, x), (&ba_name, x)])?;
        let qkvz = &proj[0]; // [2k+v+z, n]
        let qkv_width = 2 * key_dim + value_dim;
        let qkvz_width = qkv_width + value_dim;
        let ba = &proj[1]; // [2*n_v, n]
        let conv_w = self.f32_vec(&format!("{b}ssm_conv1d.weight"))?; // [conv, conv_dim]
        let dt = self.f32_vec(&format!("{b}ssm_dt.bias"))?;
        let ssm_a = self.f32_vec(&format!("{b}ssm_a"))?;

        let mut qkv_mixed = vec![0.0f32; qkv_width * n];
        let mut z = vec![0.0f32; value_dim * n];
        for t in 0..n {
            let row = &qkvz[t * qkvz_width..t * qkvz_width + qkv_width];
            qkv_mixed[t * qkv_width..(t + 1) * qkv_width].copy_from_slice(row);
            z[t * value_dim..(t + 1) * value_dim]
                .copy_from_slice(&qkvz[t * qkvz_width + qkv_width..(t + 1) * qkvz_width]);
        }
        trace_push(trace, format!("linear_attn_qkvz-{li}"), qkvz);
        trace_push(trace, format!("linear_attn_qkv_mixed-{li}"), &qkv_mixed);
        trace_push(trace, format!("z-{li}"), &z);
        trace_push(trace, format!("beta_alpha-{li}"), ba);

        let mut q_conv = vec![0.0f32; key_dim * n];
        let mut k_conv = vec![0.0f32; key_dim * n];
        let mut v_conv = vec![0.0f32; value_dim * n];
        let mut gate = vec![0.0f32; n_v * n];
        let mut beta = vec![0.0f32; n_v * n];
        let mut alpha = vec![0.0f32; n_v * n];
        let mut beta_sigmoid = vec![0.0f32; n_v * n];
        let mut a_softplus = vec![0.0f32; n_v * n];
        let mut conv_raw = vec![0.0f32; conv_dim * n];
        let mut conv_silu = vec![0.0f32; conv_dim * n];
        let hist = &mut st.conv[li];
        ensure!(hist.len() == (conv - 1) * conv_dim, "conv history size");
        for t in 0..n {
            let row = &qkvz[t * qkvz_width..t * qkvz_width + qkv_width];
            let mut conv_out = vec![0.0f32; conv_dim];
            for c in 0..conv_dim {
                let mut acc = 0.0f32;
                for lag in 0..conv {
                    let v = if lag < conv - 1 {
                        hist[lag * conv_dim + c]
                    } else {
                        row[c]
                    };
                    // weights are [lag, channel] with lag contiguous
                    acc += conv_w[c * conv + lag] * v;
                }
                conv_raw[t * conv_dim + c] = acc;
                conv_out[c] = silu(acc);
                conv_silu[t * conv_dim + c] = conv_out[c];
            }
            for lag in 0..conv - 2 {
                let (dst, src) = hist.split_at_mut((lag + 1) * conv_dim);
                dst[lag * conv_dim..(lag + 1) * conv_dim].copy_from_slice(&src[..conv_dim]);
            }
            hist[(conv - 2) * conv_dim..].copy_from_slice(row);

            q_conv[t * key_dim..(t + 1) * key_dim].copy_from_slice(&conv_out[..key_dim]);
            k_conv[t * key_dim..(t + 1) * key_dim].copy_from_slice(&conv_out[key_dim..2 * key_dim]);
            v_conv[t * value_dim..(t + 1) * value_dim].copy_from_slice(&conv_out[2 * key_dim..]);

            for h in 0..n_v {
                alpha[t * n_v + h] = ba[t * 2 * n_v + n_v + h];
                beta[t * n_v + h] = ba[t * 2 * n_v + h];
                let alpha_biased = alpha[t * n_v + h] + dt[h];
                a_softplus[t * n_v + h] = softplus(alpha_biased);
                gate[t * n_v + h] = a_softplus[t * n_v + h] * ssm_a[h];
                beta_sigmoid[t * n_v + h] = sigmoid(beta[t * n_v + h]);
            }
        }
        trace_push(trace, format!("conv_output_raw-{li}"), &conv_raw);
        trace_push(trace, format!("conv_output_silu-{li}"), &conv_silu);
        trace_push(trace, format!("q_conv-{li}"), &q_conv);
        trace_push(trace, format!("k_conv-{li}"), &k_conv);
        trace_push(trace, format!("v_conv-{li}"), &v_conv);
        trace_push(trace, format!("beta-{li}"), &beta);
        trace_push(trace, format!("alpha-{li}"), &alpha);
        trace_push(trace, format!("beta_sigmoid-{li}"), &beta_sigmoid);
        trace_push(trace, format!("a_softplus-{li}"), &a_softplus);
        trace_push(trace, format!("gate-{li}"), &gate);

        // per-head L2 norm of q/k
        for t in 0..n {
            for h in 0..n_k {
                let seg = &mut q_conv[t * key_dim + h * hd..t * key_dim + (h + 1) * hd];
                let normed = gdn_l2_norm(seg, eps);
                seg.copy_from_slice(&normed);
                let seg = &mut k_conv[t * key_dim + h * hd..t * key_dim + (h + 1) * hd];
                let normed = gdn_l2_norm(seg, eps);
                seg.copy_from_slice(&normed);
            }
        }
        trace_push(trace, format!("q_conv_predelta-{li}"), &q_conv);
        trace_push(trace, format!("k_conv_predelta-{li}"), &k_conv);
        trace_push(trace, format!("v_conv_predelta-{li}"), &v_conv);

        // delta-rule recurrence, one state matrix per value head
        let state = &mut st.ssm[li];
        let mut out = vec![0.0f32; value_dim * n];
        let scale = 1.0 / (hd as f32).sqrt();
        let hd2 = hd * hd;
        // Each value head owns its state matrix and its slice of `out`, so the
        // heads are independent: the per-head inner loop is untouched and the
        // result is bit-identical whether heads run one after another or in
        // parallel.
        let run_head = |hv: usize, s: &mut [f32], dst: &mut [f32]| {
            let kh = hv % n_k;
            let mut delta = vec![0.0f32; hd];
            for t in 0..n {
                let decay = gate[t * n_v + hv].exp();
                for v in s.iter_mut() {
                    *v *= decay;
                }
                let k = &k_conv[t * key_dim + kh * hd..t * key_dim + (kh + 1) * hd];
                let q = &q_conv[t * key_dim + kh * hd..t * key_dim + (kh + 1) * hd];
                let v = &v_conv[t * value_dim + hv * hd..t * value_dim + (hv + 1) * hd];
                let b = beta_sigmoid[t * n_v + hv];
                for j in 0..hd {
                    let row = &s[j * hd..(j + 1) * hd];
                    let sum: f32 = row.iter().zip(k).map(|(a, b)| a * b).sum();
                    delta[j] = (v[j] - sum) * b;
                }
                for j in 0..hd {
                    let row = &mut s[j * hd..(j + 1) * hd];
                    for (i, r) in row.iter_mut().enumerate() {
                        *r += k[i] * delta[j];
                    }
                }
                for j in 0..hd {
                    let row = &s[j * hd..(j + 1) * hd];
                    let sum: f32 = row.iter().zip(q).map(|(a, b)| a * b).sum();
                    dst[t * hd + j] = sum * scale;
                }
            }
        };
        let scatter = |out: &mut [f32], hv: usize, part: &[f32]| {
            for t in 0..n {
                out[t * value_dim + hv * hd..t * value_dim + (hv + 1) * hd]
                    .copy_from_slice(&part[t * hd..(t + 1) * hd]);
            }
        };
        if n >= 8 && n_v > 1 {
            let parts: Vec<Vec<f32>> = state
                .par_chunks_mut(hd2)
                .enumerate()
                .map(|(hv, s)| {
                    let mut o = vec![0.0f32; n * hd];
                    run_head(hv, s, &mut o);
                    o
                })
                .collect();
            for (hv, part) in parts.iter().enumerate() {
                scatter(&mut out, hv, part);
            }
        } else {
            let mut buf = vec![0.0f32; n * hd];
            for (hv, s) in state.chunks_mut(hd2).enumerate() {
                run_head(hv, s, &mut buf);
                scatter(&mut out, hv, &buf);
            }
        }
        trace_push(trace, format!("attn_output-{li}"), &out);

        // gated normalization: RMSNorm over the state width, times sigmoid(z)
        let ssm_norm = self.f32_vec(&format!("{b}ssm_norm.weight"))?;
        let mut final_out = vec![0.0f32; value_dim * n];
        for t in 0..n {
            for hv in 0..n_v {
                let zt = &z[t * value_dim + hv * hd..t * value_dim + (hv + 1) * hd];
                let seg = &out[t * value_dim + hv * hd..t * value_dim + (hv + 1) * hd];
                let normed = rms_norm(seg, &ssm_norm, eps);
                for i in 0..hd {
                    final_out[t * value_dim + hv * hd + i] = normed[i] * sigmoid(zt[i]);
                }
            }
        }
        trace_push(trace, format!("final_output-{li}"), &final_out);
        let o = self.mat(&format!("{b}ssm_out.weight"), &final_out)?;
        trace_push(trace, format!("linear_attn_out-{li}"), &o);
        Ok(o)
    }

    // -- full attention -----------------------------------------------------

    /// Causal attention over the per-layer KV cache, with the QSA indexer
    /// selection (which keeps everything for a short prompt).
    fn attn_full(
        &self,
        st: &mut State,
        li: usize,
        x: &[f32],
        n: usize,
        trace: &mut TraceRef<'_>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let b = format!("blk.{li}.");
        let hd = cfg.head_dim_k;
        let nh = cfg.n_heads;
        let nkv = cfg.n_heads_kv;
        let kv_dim = cfg.kv_dim();
        let q_width = nh * hd;
        let eps = cfg.eps;
        let pos0 = st.pos;

        // q/k/v (and the indexer projections when QSA runs) all read `x`
        let q_name = format!("{b}attn_q.weight");
        let k_name = format!("{b}attn_k.weight");
        let v_name = format!("{b}attn_v.weight");
        let iq_name = format!("{b}indexer.q_proj.weight");
        let ik_name = format!("{b}indexer.k_proj.weight");
        let ratio = cfg.compress_ratio(li);
        let use_qsa = cfg.indexer_kpool > 0 && ratio > 0;
        let mut items: Vec<(&str, &[f32])> = vec![(&q_name, x), (&k_name, x), (&v_name, x)];
        if use_qsa {
            items.push((&iq_name, x));
            items.push((&ik_name, x));
        }
        let proj = self.mat_many(&items)?;
        let qf = &proj[0]; // [(q|gate)*nh, n]
        let kp = &proj[1]; // [kv_dim, n]
        let vp = &proj[2];
        trace_push(trace, format!("Qcur_full-{li}"), qf);
        trace_push(trace, format!("Kcur-{li}"), kp);
        trace_push(trace, format!("Vcur-{li}"), vp);
        trace_push(trace, format!("Vcur-{li}@2"), vp);
        let q_norm = self.f32_vec(&format!("{b}attn_q_norm.weight"))?;
        let k_norm = self.f32_vec(&format!("{b}attn_k_norm.weight"))?;

        let mut q = vec![0.0f32; q_width * n]; // [hd, nh, n]
        let mut gate = vec![0.0f32; q_width * n];
        for t in 0..n {
            for h in 0..nh {
                let base = t * 2 * q_width + h * 2 * hd;
                let dst = (t * nh + h) * hd;
                let normed = rms_norm(&qf[base..base + hd], &q_norm, eps);
                q[dst..dst + hd].copy_from_slice(&normed);
                gate[dst..dst + hd].copy_from_slice(&qf[base + hd..base + 2 * hd]);
            }
        }
        let mut k = vec![0.0f32; kv_dim * n]; // [hd, nkv, n]
        for t in 0..n {
            for h in 0..nkv {
                let src = &kp[t * kv_dim + h * hd..t * kv_dim + (h + 1) * hd];
                let dst = (t * nkv + h) * hd;
                let normed = rms_norm(src, &k_norm, eps);
                k[dst..dst + hd].copy_from_slice(&normed);
            }
        }
        trace_push(trace, format!("Qcur_normed-{li}"), &q);
        trace_push(trace, format!("Kcur_normed-{li}"), &k);
        trace_push(trace, format!("gate_reshaped-{li}"), &gate);
        // IMRoPE; text positions repeat on every M-RoPE axis
        for t in 0..n {
            let pos = [pos0 + t, pos0 + t, pos0 + t, pos0 + t];
            for h in 0..nh {
                let off = (t * nh + h) * hd;
                rope_im(
                    &mut q[off..off + hd],
                    cfg.rope_dim,
                    pos,
                    cfg.rope_sections,
                    cfg.rope_theta,
                );
            }
            for h in 0..nkv {
                let off = (t * nkv + h) * hd;
                rope_im(
                    &mut k[off..off + hd],
                    cfg.rope_dim,
                    pos,
                    cfg.rope_sections,
                    cfg.rope_theta,
                );
            }
        }
        trace_push(trace, format!("Qcur-{li}"), &q);
        trace_push(trace, format!("Kcur-{li}@2"), &k);

        // QSA indexer: raw keys, pooled keys and the per-token selection mask
        let mut sel = vec![0.0f32; 0];
        if use_qsa {
            sel = self.qsa_mask(st, li, &proj[3], &proj[4], n, &b)?;
        }

        // store K/V (rounded through the f16 cache) and run the attention
        let slot = &mut st.kv[li];
        for t in 0..n {
            for h in 0..nkv {
                for i in 0..hd {
                    slot.keys.push(via_f16(k[(t * nkv + h) * hd + i]));
                    slot.values.push(via_f16(vp[t * kv_dim + h * hd + i]));
                }
            }
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let mut attn = vec![0.0f32; q_width * n];
        let keys = &slot.keys;
        let values = &slot.values;
        // Token t only reads KV positions <= t, so tokens are independent
        // (their output slices are disjoint) and the inner loop is unchanged.
        let run_t = |t: usize, dst: &mut [f32]| {
            let cur = pos0 + t; // inclusive
            for h in 0..nh {
                let kh = h / (nh / nkv);
                let qh = &q[(t * nh + h) * hd..(t * nh + h) * hd + hd];
                let mut scores = Vec::with_capacity(cur + 1);
                for p in 0..=cur {
                    if !sel.is_empty() && sel[p * n + t] == f32::NEG_INFINITY {
                        continue;
                    }
                    let kk = &keys[p * kv_dim + kh * hd..p * kv_dim + (kh + 1) * hd];
                    let dot: f32 = qh.iter().zip(kk).map(|(a, b)| a * b).sum();
                    scores.push((p, dot * scale));
                }
                let max = scores.iter().map(|s| s.1).fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s.1 - max).exp()).collect();
                let sum: f64 = exps.iter().map(|&e| e as f64).sum();
                let inv = 1.0 / sum as f32;
                let out = &mut dst[h * hd..h * hd + hd];
                for ((p, _), e) in scores.iter().zip(&exps) {
                    let w = e * inv;
                    let vv = &values[p * kv_dim + kh * hd..p * kv_dim + (kh + 1) * hd];
                    for (o, &v) in out.iter_mut().zip(vv) {
                        *o += w * v;
                    }
                }
            }
        };
        if n >= 8 && nh > 1 {
            attn.par_chunks_mut(nh * hd)
                .enumerate()
                .for_each(|(t, dst)| run_t(t, dst));
        } else {
            for (t, dst) in attn.chunks_mut(nh * hd).enumerate() {
                run_t(t, dst);
            }
        }
        trace_push(trace, format!("kqv_out-{li}"), &attn);
        for (a, &g) in attn.iter_mut().zip(&gate) {
            *a *= sigmoid(g);
        }
        trace_push(trace, format!("attn_gated-{li}"), &attn);
        let o = self.mat(&format!("{b}attn_output.weight"), &attn)?;
        trace_push(trace, format!("attn_output-{li}"), &o);
        Ok(o)
    }

    /// QSA selection mask `[n_kv, n]` (0 = keep, -inf = drop), following
    /// `build_qsa_sel`: pooled key per complete block, lightning-indexer score,
    /// top-k blocks plus the incomplete tail.
    fn qsa_mask(
        &self,
        st: &mut State,
        li: usize,
        iq: &[f32],
        ik: &[f32],
        n: usize,
        b: &str,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let idx_dim = cfg.indexer_head_dim;
        let n_idx = cfg.indexer_heads;
        let ratio = cfg.indexer_kpool;
        let pos0 = st.pos;

        let q_norm = self.f32_vec(&format!("{b}indexer.q_norm.weight"))?;
        let k_norm = self.f32_vec(&format!("{b}indexer.k_norm.weight"))?;

        // raw indexer keys are stored untouched (no norm, no rope)
        let slot = &mut st.kv[li];
        for t in 0..n {
            slot.idx_keys
                .extend_from_slice(&ik[t * idx_dim..(t + 1) * idx_dim]);
        }
        let n_kv = slot.idx_keys.len() / idx_dim;
        let n_pool = n_kv.div_ceil(ratio);

        // pooled keys: mean of a complete block, then norm and rope at its first member
        let mut pooled = vec![0.0f32; idx_dim * n_pool];
        for p in 0..n_pool {
            let start = p * ratio;
            if n_kv - start < ratio {
                continue; // incomplete block: its pooled slot is still zero
            }
            let mut acc = vec![0.0f32; idx_dim];
            for c in start..start + ratio {
                for i in 0..idx_dim {
                    acc[i] += slot.idx_keys[c * idx_dim + i];
                }
            }
            acc.iter_mut().for_each(|v| *v /= ratio as f32);
            let mut normed = rms_norm(&acc, &k_norm, cfg.eps);
            let p0 = [start, start, start, start];
            rope_im(
                &mut normed,
                cfg.rope_dim,
                p0,
                cfg.rope_sections,
                cfg.rope_theta,
            );
            pooled[p * idx_dim..(p + 1) * idx_dim].copy_from_slice(&normed);
        }

        // indexer query: per-head norm and rope
        let mut q = vec![0.0f32; idx_dim * n_idx * n];
        for t in 0..n {
            let pos = [pos0 + t, pos0 + t, pos0 + t, pos0 + t];
            for h in 0..n_idx {
                let src =
                    &iq[t * n_idx * idx_dim + h * idx_dim..t * n_idx * idx_dim + (h + 1) * idx_dim];
                let mut normed = rms_norm(src, &q_norm, cfg.eps);
                rope_im(
                    &mut normed,
                    cfg.rope_dim,
                    pos,
                    cfg.rope_sections,
                    cfg.rope_theta,
                );
                q[(t * n_idx + h) * idx_dim..(t * n_idx + h + 1) * idx_dim]
                    .copy_from_slice(&normed);
            }
        }

        // scores and per-token selection
        let w = 1.0 / (idx_dim as f32).sqrt();
        let n_top_pool = (cfg.indexer_top_k / ratio).min(n_pool);
        let mut sel = vec![f32::NEG_INFINITY; n_kv * n];
        for t in 0..n {
            let rank = pos0 + t;
            let nv = ((rank + 1) / ratio).min(n_pool); // complete blocks visible
            let mut scores = vec![f32::NEG_INFINITY; n_pool];
            for (p, score) in scores.iter_mut().enumerate().take(nv) {
                let mut acc = 0.0f32;
                for h in 0..n_idx {
                    let qh = &q[(t * n_idx + h) * idx_dim..(t * n_idx + h + 1) * idx_dim];
                    let kk = &pooled[p * idx_dim..(p + 1) * idx_dim];
                    let dot: f32 = qh.iter().zip(kk).map(|(a, b)| a * b).sum();
                    acc += dot.max(0.0) * w;
                }
                *score = acc;
            }
            // top-k blocks, highest score first (ties: lower block index)
            let mut order: Vec<usize> = (0..n_pool).collect();
            order.sort_by(|&a, &bb| scores[bb].total_cmp(&scores[a]).then(a.cmp(&bb)));
            for &p in order.iter().take(n_top_pool) {
                if scores[p] == f32::NEG_INFINITY {
                    continue;
                }
                for c in p * ratio..((p + 1) * ratio).min(n_kv) {
                    sel[c * n + t] = 0.0;
                }
            }
            // the incomplete tail is always kept
            let n_tail = (rank + 1) % ratio;
            for k in 0..n_tail {
                sel[(rank - k) * n + t] = 0.0;
            }
        }
        Ok(sel)
    }

    // -- MoE / FFN ----------------------------------------------------------

    fn ffn(&self, li: usize, x: &[f32], n: usize, trace: &mut TraceRef<'_>) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let b = format!("blk.{li}.");
        let hidden = cfg.hidden;
        let n_exp = cfg.n_experts;
        let n_used = cfg.n_expert_used;
        let inter = cfg.expert_ff(li);
        let gate_shexp_inp = self.f32_vec(&format!("{b}ffn_gate_inp_shexp.weight"))?;
        let mut out = vec![0.0f32; hidden * n];
        let mut topk = vec![0.0f32; n_used * n];
        let mut topw = vec![0.0f32; n_used * n];
        // Router over the whole prompt block in one matvec batch; the per-token
        // softmax / top-k below is unchanged.
        let router = self.mat(&format!("{b}ffn_gate_inp.weight"), x)?;
        let mut order = vec![0usize; n * n_used];
        let mut weights = vec![0.0f32; n * n_used];
        for t in 0..n {
            let logits = &router[t * n_exp..(t + 1) * n_exp];
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
            let sum: f64 = exps.iter().map(|&e| e as f64).sum();
            let probs: Vec<f32> = exps.iter().map(|&e| e / sum as f32).collect();
            let mut ord: Vec<usize> = (0..n_exp).collect();
            ord.sort_by(|&a, &bb| probs[bb].total_cmp(&probs[a]).then(a.cmp(&bb)));
            ord.truncate(n_used);
            let wsum: f32 = ord.iter().map(|&e| probs[e]).sum::<f32>().max(6.103_52e-5); // f16 smallest normal, as llama's clamp
            for (r, &e) in ord.iter().enumerate() {
                order[t * n_used + r] = e;
                topk[t * n_used + r] = e as f32;
                topw[t * n_used + r] = probs[e] / wsum;
                weights[t * n_used + r] = probs[e] / wsum;
            }
        }
        // Bucket the (token, slot) pairs by expert so each expert's weight rows
        // are read once for every token that uses it.
        let mut buckets: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_exp];
        for t in 0..n {
            for r in 0..n_used {
                buckets[order[t * n_used + r]].push((t, r));
            }
        }
        let mut used: Vec<usize> = Vec::new();
        let mut gx: Vec<Vec<f32>> = Vec::new();
        for (e, slots) in buckets.iter().enumerate() {
            if slots.is_empty() {
                continue;
            }
            let mut xs = Vec::with_capacity(hidden * slots.len());
            for &(t, _) in slots {
                xs.extend_from_slice(&x[t * hidden..(t + 1) * hidden]);
            }
            used.push(e);
            gx.push(xs);
        }
        // gate/up of every selected expert (grouped across tokens) and of the
        // shared expert: one dispatch.
        let mut gu = Vec::new();
        for (i, &e) in used.iter().enumerate() {
            let (g_ty, g_raw, g_rows, g_cols) =
                self.expert(&format!("{b}ffn_gate_exps.weight"), e)?;
            let (u_ty, u_raw, u_rows, u_cols) =
                self.expert(&format!("{b}ffn_up_exps.weight"), e)?;
            ensure!(g_rows == u_rows && g_cols == u_cols && g_rows == inter);
            gu.push(MatSpec {
                ty: g_ty,
                raw: g_raw,
                rows: g_rows,
                cols: g_cols,
                x: &gx[i],
            });
            gu.push(MatSpec {
                ty: u_ty,
                raw: u_raw,
                rows: u_rows,
                cols: u_cols,
                x: &gx[i],
            });
        }
        for name in [
            format!("{b}ffn_gate_shexp.weight"),
            format!("{b}ffn_up_shexp.weight"),
        ] {
            let (t, raw) = self.tensor(&name)?;
            ensure!(t.dims.len() == 2, "{name}: expected a 2-D weight");
            gu.push(MatSpec {
                ty: t.ty,
                raw,
                rows: t.dims[1] as usize,
                cols: t.dims[0] as usize,
                x,
            });
        }
        let gu = dispatch_specs(&gu)?;
        // One activation block per expert ([inter, count]) plus the mapping
        // from (token, slot) to (spec, column).
        let mut dact: Vec<Vec<f32>> = Vec::with_capacity(used.len());
        let mut place = vec![(0usize, 0usize); n * n_used];
        for (i, &e) in used.iter().enumerate() {
            let slots = &buckets[e];
            let g = &gu[2 * i];
            let u = &gu[2 * i + 1];
            let mut act = vec![0.0f32; inter * slots.len()];
            for (c, &(t, r)) in slots.iter().enumerate() {
                for j in 0..inter {
                    act[c * inter + j] = silu(g[c * inter + j]) * u[c * inter + j];
                }
                place[t * n_used + r] = (i, c);
            }
            dact.push(act);
        }
        let sact: Vec<f32> = gu[2 * used.len()]
            .iter()
            .zip(&gu[2 * used.len() + 1])
            .map(|(&g, &u)| silu(g) * u)
            .collect();
        // every expert down projection plus the shared one: one dispatch
        let mut down = Vec::with_capacity(used.len() + 1);
        for (i, &e) in used.iter().enumerate() {
            let (d_ty, d_raw, d_rows, d_cols) =
                self.expert(&format!("{b}ffn_down_exps.weight"), e)?;
            ensure!(d_rows == hidden && d_cols == inter);
            down.push(MatSpec {
                ty: d_ty,
                raw: d_raw,
                rows: d_rows,
                cols: d_cols,
                x: &dact[i],
            });
        }
        let (dt, draw) = self.tensor(&format!("{b}ffn_down_shexp.weight"))?;
        ensure!(dt.dims.len() == 2, "ffn_down_shexp: expected a 2-D weight");
        down.push(MatSpec {
            ty: dt.ty,
            raw: draw,
            rows: dt.dims[1] as usize,
            cols: dt.dims[0] as usize,
            x: &sact,
        });
        let down = dispatch_specs(&down)?;
        for t in 0..n {
            let mut acc = vec![0.0f32; hidden];
            // accumulate the selected experts in top-k order, as before
            for r in 0..n_used {
                let (si, c) = place[t * n_used + r];
                let w = weights[t * n_used + r];
                for (a, &d) in acc.iter_mut().zip(&down[si][c * hidden..(c + 1) * hidden]) {
                    *a += w * d;
                }
            }
            let sdown = &down[used.len()][t * hidden..(t + 1) * hidden];
            let xt = &x[t * hidden..(t + 1) * hidden];
            let sgate = sigmoid(
                gate_shexp_inp
                    .iter()
                    .zip(xt)
                    .map(|(a, b)| (*a as f64) * (*b as f64))
                    .sum::<f64>() as f32,
            );
            for i in 0..hidden {
                out[t * hidden + i] = acc[i] + sdown[i] * sgate;
            }
        }
        trace_push(trace, format!("ffn_moe_topk-{li}"), &topk);
        trace_push(trace, format!("ffn_moe_weights-{li}"), &topw);
        trace_push(trace, format!("ffn_out-{li}"), &out);
        Ok(out)
    }

    // -- forward ------------------------------------------------------------

    /// Run `tokens` through the network, returning the last position's logits.
    pub fn forward(&self, st: &mut State, tokens: &[u32]) -> Result<Vec<f32>> {
        self.forward_impl(st, tokens, &mut None)
    }

    /// Same as [`Model::forward`] but records named tensors into `trace`.
    pub fn forward_traced(
        &self,
        st: &mut State,
        tokens: &[u32],
        trace: &mut Trace,
    ) -> Result<Vec<f32>> {
        self.forward_impl(st, tokens, &mut Some(trace))
    }

    fn forward_impl(
        &self,
        st: &mut State,
        tokens: &[u32],
        trace: &mut TraceRef<'_>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        ensure!(!tokens.is_empty(), "empty prompt");
        let n = tokens.len();
        let hidden = cfg.hidden;
        let hc = cfg.hc;
        let hc_dim = cfg.hc_dim();

        let emb = self.embed_tokens(tokens)?;
        trace_push(trace, "model.input_embed", &emb);
        let ple_emb = if cfg.ple_heads > 0 {
            let rows = self.ple_rows(st, tokens);
            let e = self.gather_ple(&rows, n)?;
            trace_push(trace, "ple_embd", &e);
            Some(e)
        } else {
            None
        };

        let mut res = vec![0.0f32; hc_dim * n];
        for t in 0..n {
            for s in 0..hc {
                res[t * hc_dim + s * hidden..t * hc_dim + (s + 1) * hidden]
                    .copy_from_slice(&emb[t * hidden..(t + 1) * hidden]);
            }
        }
        trace_push(trace, "hc_init", &res);

        let mut n_eff = n;
        for il in 0..cfg.n_layers {
            let b = format!("blk.{il}.");
            if cfg.is_ple(il) {
                res = self.ple_layer(st, il, &res, ple_emb.as_ref().unwrap(), n_eff, trace)?;
            }
            let (cur, inject) = self.hc_mix(
                &format!("{b}hc_attn_norm.weight"),
                Some(&format!("{b}hc_attn_down_inject.weight")),
                &format!("{b}hc_attn_down.weight"),
                &format!("{b}hc_attn_up.weight"),
                &res,
                n_eff,
                il,
                "",
                trace,
            )?;
            let mut cur = if cfg.is_recurrent(il) {
                self.attn_linear(st, il, &cur, n_eff, trace)?
            } else {
                self.attn_full(st, il, &cur, n_eff, trace)?
            };
            let mut inject = inject.expect("down_inject present");
            let mut res_eff = res;
            if il + 1 == cfg.n_layers && n_eff > 1 {
                // crop to the last token after attention, like llama.cpp's inp_out_ids
                cur = cur[(n_eff - 1) * hidden..].to_vec();
                inject = inject[(n_eff - 1) * hc..].to_vec();
                res_eff = res_eff[(n_eff - 1) * hc_dim..].to_vec();
                n_eff = 1;
            }
            Self::hc_combine(
                &mut res_eff,
                &cur,
                &inject,
                hidden,
                hc,
                n_eff,
                il,
                "",
                trace,
            );
            let (cur, inject) = self.hc_mix(
                &format!("{b}hc_ffn_norm.weight"),
                Some(&format!("{b}hc_ffn_down_inject.weight")),
                &format!("{b}hc_ffn_down.weight"),
                &format!("{b}hc_ffn_up.weight"),
                &res_eff,
                n_eff,
                il,
                "@2",
                trace,
            )?;
            let cur = self.ffn(il, &cur, n_eff, trace)?;
            Self::hc_combine(
                &mut res_eff,
                &cur,
                &inject.expect("down_inject present"),
                hidden,
                hc,
                n_eff,
                il,
                "@2",
                trace,
            );
            res = res_eff;
            trace_push(trace, format!("l_last-{il}"), &res);
        }

        // the final hyper-connection mixer is the output norm
        let (mixed, _) = self.hc_mix(
            "output_hc_norm.weight",
            None,
            "output_hc_down.weight",
            "output_hc_up.weight",
            &res,
            n_eff,
            cfg.n_layers,
            "",
            trace,
        )?;
        trace_push(trace, "result_norm", &mixed);
        let out_w = if self.g.contains_tensor("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let logits = self.mat(out_w, &mixed)?;
        trace_push(trace, "result_output", &logits);
        st.tokens.extend_from_slice(tokens);
        st.pos += n;
        Ok(logits[..cfg.vocab].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// The fused multi-token IQ4_XS dot must reproduce each token's
    /// single-token result bit for bit.
    #[test]
    fn iq4xs_multi_matches_single() {
        use crate::cpu_moe::{QuantX, dot_q8, dot_q8_multi};
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as f32 / (1u64 << 31) as f32 - 1.0
        };
        let n = 3;
        let cols = 512;
        let xs: Vec<f32> = (0..n * cols).map(|_| rnd()).collect();
        let qxs: Vec<QuantX> = (0..n)
            .map(|ti| QuantX::from_f32(&xs[ti * cols..(ti + 1) * cols]))
            .collect();
        let mut src = vec![0u8; 2 * 136];
        for b in src.iter_mut() {
            *b = (s >> 24) as u8;
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        }
        for sb in 0..2 {
            let d = half::f16::from_f32(0.01 + (sb as f32) * 0.02)
                .to_bits()
                .to_le_bytes();
            src[sb * 136..sb * 136 + 2].copy_from_slice(&d);
        }
        let mut out = [0f32; 3];
        dot_q8_multi(GgmlType::Iq4Xs, &src, &qxs, &xs, &mut out, 1);
        for ti in 0..n {
            let want = dot_q8(
                GgmlType::Iq4Xs,
                &src,
                &qxs[ti],
                &xs[ti * cols..(ti + 1) * cols],
            );
            assert_eq!(out[ti].to_bits(), want.to_bits(), "token {ti}");
        }
    }

    #[test]
    fn qwen4_apex_inventory() {
        let path = Path::new(
            "/mnt/models/mudler-Qwen4-35B-A3B-APEX-GGUF/Qwen4-35B-A3B-APEX-I-Quality.gguf",
        );
        if !path.exists() {
            eprintln!("skipping: Qwen4 GGUF not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        validate(&g).unwrap();
    }
}

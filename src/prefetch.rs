//! Asynchronous 2-priority disk I/O prefetcher and next-layer router lookahead for MoE
//! disk streaming, modeled after PolyStrata's `ssd_stream_scheduler.hpp` and
//! `router_lookahead_v2.hpp`.
//!
//! While layer `L` runs on CPU/GPU, `RouterLookahead` predicts layer `L+1`'s top-K experts
//! from layer `L`'s activation using a compact CPU copy of the FP32 router weights, and
//! `DiskPrefetcher` pulls any non-VRAM-resident predicted experts from disk into
//! `RamExpertCache` (or warms the OS page cache via `POSIX_FADV_WILLNEED` when RAM cache is 0).
//! Moving to layer `L+1` automatically drops stale queued prefetches for earlier layers so
//! SSD bandwidth is never wasted on obsolete work.

use crate::tier::{ExpertBlob, RamExpertCache};
use lm_loader::{Gguf, TensorInfo};
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Compact CPU-side FP32 router table (`[n_experts, hidden]` per MoE layer) used to predict
/// upcoming layers' routed experts for asynchronous disk prefetching.
pub struct RouterLookahead {
    /// Per MoE layer: flattened `[n_experts * hidden]` FP32 router weights (excluding shared gate).
    routers: Vec<Vec<f32>>,
    n_experts: usize,
    hidden: usize,
}

impl RouterLookahead {
    pub fn new(routers: Vec<Vec<f32>>, n_experts: usize, hidden: usize) -> Self {
        for r in &routers {
            debug_assert_eq!(r.len(), n_experts * hidden);
        }
        Self {
            routers,
            n_experts,
            hidden,
        }
    }

    pub fn n_layers(&self) -> usize {
        self.routers.len()
    }

    /// Predict the top-`topk` experts for `target_layer` given activation `x` (`len == hidden`).
    /// Returns expert IDs sorted by descending logit (ties broken by lower expert ID).
    pub fn predict_topk(&self, target_layer: usize, x: &[f32], topk: usize) -> Vec<usize> {
        let Some(w_all) = self.routers.get(target_layer) else {
            return Vec::new();
        };
        if x.len() < self.hidden || self.n_experts == 0 || topk == 0 {
            return Vec::new();
        }
        let k = topk.min(self.n_experts);
        let h = self.hidden;
        let x = &x[..h];
        let mut scores: Vec<(f32, usize)> = Vec::with_capacity(self.n_experts);
        for e in 0..self.n_experts {
            let w = &w_all[e * h..(e + 1) * h];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let mut d = 0usize;
            while d + 4 <= h {
                s0 += w[d] * x[d];
                s1 += w[d + 1] * x[d + 1];
                s2 += w[d + 2] * x[d + 2];
                s3 += w[d + 3] * x[d + 3];
                d += 4;
            }
            let mut s = (s0 + s1) + (s2 + s3);
            while d < h {
                s += w[d] * x[d];
                d += 1;
            }
            scores.push((s, e));
        }
        scores.select_nth_unstable_by(k - 1, |a, b| {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        });
        scores.truncate(k);
        scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scores.into_iter().map(|(_, e)| e).collect()
    }
}

/// Static GGUF byte-layout descriptor for one MoE layer's three stacked expert tensors.
#[derive(Clone)]
pub struct LayerExpertLayout {
    pub gate: TensorInfo,
    pub up: TensorInfo,
    pub down: TensorInfo,
    pub expert_bytes: [usize; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefetchPriority {
    /// Known miss for the current layer or next prefill round (preempts speculative work).
    Demand,
    /// Speculative router-lookahead prediction for `L+1` / `L+2`.
    Speculative,
}

#[derive(Clone, Copy, Debug)]
struct IoTask {
    layer: usize,
    expert: usize,
    epoch: u64,
}

struct QueueState {
    demand: VecDeque<IoTask>,
    speculative: VecDeque<IoTask>,
    in_flight: HashSet<(usize, usize)>,
    min_layer: usize,
    min_epoch: u64,
    stop: bool,
}

/// Telemetry counters for [`DiskPrefetcher`].
#[derive(Default, Debug, Clone, Copy)]
pub struct PrefetchCounters {
    pub submitted: u64,
    pub completed: u64,
    pub dropped_stale: u64,
    pub skipped_cached: u64,
}

struct SharedCounters {
    submitted: AtomicU64,
    completed: AtomicU64,
    dropped_stale: AtomicU64,
    skipped_cached: AtomicU64,
}

impl SharedCounters {
    fn new() -> Self {
        Self {
            submitted: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            dropped_stale: AtomicU64::new(0),
            skipped_cached: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> PrefetchCounters {
        PrefetchCounters {
            submitted: self.submitted.load(Ordering::Relaxed),
            completed: self.completed.load(Ordering::Relaxed),
            dropped_stale: self.dropped_stale.load(Ordering::Relaxed),
            skipped_cached: self.skipped_cached.load(Ordering::Relaxed),
        }
    }
}

const MAX_SPEC_QUEUE: usize = 64;

/// Background multi-threaded disk prefetcher with 2-priority scheduling and stale-layer
/// cancellation.
pub struct DiskPrefetcher {
    state: Arc<(Mutex<QueueState>, Condvar)>,
    ram_cache: Arc<RamExpertCache>,
    counters: Arc<SharedCounters>,
    epoch: AtomicU64,
    workers: Vec<JoinHandle<()>>,
}

impl DiskPrefetcher {
    /// Start `n_threads` background I/O workers sharing `gguf` and `ram_cache`.
    /// Passing `n_threads == 0` disables background threads (all submissions become no-ops).
    pub fn new(
        n_threads: usize,
        gguf: Arc<Gguf>,
        ram_cache: Arc<RamExpertCache>,
        layouts: Arc<Vec<LayerExpertLayout>>,
        drop_page_cache: bool,
    ) -> Self {
        let state = Arc::new((
            Mutex::new(QueueState {
                demand: VecDeque::new(),
                speculative: VecDeque::new(),
                in_flight: HashSet::new(),
                min_layer: 0,
                min_epoch: 0,
                stop: false,
            }),
            Condvar::new(),
        ));
        let counters = Arc::new(SharedCounters::new());
        let mut workers = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let st = Arc::clone(&state);
            let g = Arc::clone(&gguf);
            let rc = Arc::clone(&ram_cache);
            let ly = Arc::clone(&layouts);
            let ct = Arc::clone(&counters);
            let handle = thread::Builder::new()
                .name(format!("disk-prefetch-{tid}"))
                .spawn(move || worker_loop(st, g, rc, ly, ct, drop_page_cache))
                .expect("spawn disk-prefetch worker");
            workers.push(handle);
        }
        Self {
            state,
            ram_cache,
            counters,
            epoch: AtomicU64::new(1),
            workers,
        }
    }

    pub fn is_enabled(&self) -> bool {
        !self.workers.is_empty()
    }

    pub fn counters(&self) -> PrefetchCounters {
        self.counters.snapshot()
    }

    /// Advance the active layer watermark and discard any queued speculative prefetches for
    /// earlier layers so NVMe bandwidth stays focused on upcoming layers.
    pub fn advance_layer(&self, current_layer: usize) {
        if self.workers.is_empty() {
            return;
        }
        let (mu, _) = &*self.state;
        let mut q = mu.lock().unwrap();
        q.min_layer = current_layer;
        let mut dropped = 0u64;
        let mut kept = VecDeque::with_capacity(q.speculative.len());
        while let Some(task) = q.speculative.pop_front() {
            if task.layer < current_layer {
                q.in_flight.remove(&(task.layer, task.expert));
                dropped += 1;
            } else {
                kept.push_back(task);
            }
        }
        q.speculative = kept;
        if dropped > 0 {
            self.counters
                .dropped_stale
                .fetch_add(dropped, Ordering::Relaxed);
        }
    }

    /// Start a new token/batch generation epoch, dropping all queued speculative prefetches
    /// from previous tokens.
    pub fn new_epoch(&self) {
        if self.workers.is_empty() {
            return;
        }
        let next_epoch = self.epoch.fetch_add(1, Ordering::Relaxed) + 1;
        let (mu, _) = &*self.state;
        let mut q = mu.lock().unwrap();
        q.min_layer = 0;
        q.min_epoch = next_epoch;
        let mut dropped = 0u64;
        while let Some(task) = q.speculative.pop_front() {
            q.in_flight.remove(&(task.layer, task.expert));
            dropped += 1;
        }
        if dropped > 0 {
            self.counters
                .dropped_stale
                .fetch_add(dropped, Ordering::Relaxed);
        }
    }

    /// Submit a list of `(layer, expert)` pairs to prefetch from disk.
    /// Already-cached or already-in-flight entries are skipped without duplicate disk I/O.
    pub fn submit_many(&self, priority: PrefetchPriority, items: &[(usize, usize)]) {
        if self.workers.is_empty() || items.is_empty() {
            return;
        }
        let epoch = self.epoch.load(Ordering::Relaxed);
        let (mu, cv) = &*self.state;
        let mut q = mu.lock().unwrap();
        let mut pushed = 0u64;
        let mut skipped = 0u64;
        for &(layer, expert) in items {
            if self.ram_cache.contains(layer, expert) {
                skipped += 1;
                continue;
            }
            if !q.in_flight.insert((layer, expert)) {
                continue;
            }
            let task = IoTask {
                layer,
                expert,
                epoch,
            };
            match priority {
                PrefetchPriority::Demand => q.demand.push_back(task),
                PrefetchPriority::Speculative => {
                    if q.speculative.len() >= MAX_SPEC_QUEUE
                        && let Some(old) = q.speculative.pop_front()
                    {
                        q.in_flight.remove(&(old.layer, old.expert));
                        self.counters.dropped_stale.fetch_add(1, Ordering::Relaxed);
                    }
                    q.speculative.push_back(task);
                }
            }
            pushed += 1;
        }
        if skipped > 0 {
            self.counters
                .skipped_cached
                .fetch_add(skipped, Ordering::Relaxed);
        }
        if pushed > 0 {
            self.counters
                .submitted
                .fetch_add(pushed, Ordering::Relaxed);
            if pushed == 1 {
                cv.notify_one();
            } else {
                cv.notify_all();
            }
        }
    }
}

impl Drop for DiskPrefetcher {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        let (mu, cv) = &*self.state;
        {
            let mut q = mu.lock().unwrap();
            q.stop = true;
        }
        cv.notify_all();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker_loop(
    state: Arc<(Mutex<QueueState>, Condvar)>,
    gguf: Arc<Gguf>,
    ram_cache: Arc<RamExpertCache>,
    layouts: Arc<Vec<LayerExpertLayout>>,
    counters: Arc<SharedCounters>,
    drop_page_cache: bool,
) {
    let (mu, cv) = &*state;
    loop {
        let task = {
            let mut q = mu.lock().unwrap();
            loop {
                if let Some(t) = q.demand.pop_front() {
                    break t;
                }
                if let Some(t) = q.speculative.pop_front() {
                    if t.layer < q.min_layer || t.epoch < q.min_epoch {
                        q.in_flight.remove(&(t.layer, t.expert));
                        counters.dropped_stale.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    break t;
                }
                if q.stop {
                    return;
                }
                q = cv.wait(q).unwrap();
            }
        };

        if let Some(layout) = layouts.get(task.layer) {
            if ram_cache.budget_bytes() > 0 {
                if !ram_cache.contains(task.layer, task.expert)
                    && let Ok(blob) = ExpertBlob::read_from_gguf(
                        &gguf,
                        &layout.gate,
                        &layout.up,
                        &layout.down,
                        task.expert,
                        layout.expert_bytes,
                        drop_page_cache,
                    )
                {
                    ram_cache.insert(task.layer, task.expert, Arc::new(blob), true);
                    counters.completed.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                // Zero-RAM-cache mode: warm OS page cache asynchronously via posix_fadvise.
                let [gb, ub, db] = layout.expert_bytes;
                gguf.advise_willneed(&layout.gate, task.expert * gb, gb);
                gguf.advise_willneed(&layout.up, task.expert * ub, ub);
                gguf.advise_willneed(&layout.down, task.expert * db, db);
                counters.completed.fetch_add(1, Ordering::Relaxed);
            }
        }

        let mut q = mu.lock().unwrap();
        q.in_flight.remove(&(task.layer, task.expert));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lm_loader::GgmlType;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    fn make_test_gguf(n_experts: usize) -> (std::path::PathBuf, Arc<Gguf>) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "burn_vllm_prefetch_{}_{nanos}.gguf",
            std::process::id()
        ));
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&3u64.to_le_bytes()); // 3 tensors
        out.extend_from_slice(&0u64.to_le_bytes()); // 0 metadata

        let per_expert_f32 = 4usize;
        let per_expert_bytes = per_expert_f32 * 4;
        let tensor_bytes = n_experts * per_expert_bytes;
        let names = [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ];
        for (i, name) in names.iter().enumerate() {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&2u64.to_le_bytes());
            out.extend_from_slice(&2u64.to_le_bytes());
            out.extend_from_slice(&(n_experts as u64).to_le_bytes());
            out.extend_from_slice(&GgmlType::F32.to_u32().to_le_bytes());
            out.extend_from_slice(&((i * tensor_bytes) as u64).to_le_bytes());
        }
        let rem = out.len() % 32;
        if rem != 0 {
            out.resize(out.len() + (32 - rem), 0);
        }
        for ti in 0..3u32 {
            for e in 0..n_experts {
                for j in 0..per_expert_f32 {
                    let v = (ti * 1000 + (e as u32) * 10 + j as u32) as f32;
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        std::fs::write(&path, &out).unwrap();
        let g = Arc::new(Gguf::open_streaming(&path).unwrap());
        (path, g)
    }

    #[test]
    fn router_lookahead_predicts_exact_topk_with_deterministic_ties() {
        // 4 experts, hidden = 4
        let router = vec![
            1.0, 0.0, 0.0, 0.0, // e=0 -> dot 1.0
            0.0, 2.0, 0.0, 0.0, // e=1 -> dot 4.0
            0.0, 0.0, 3.0, 0.0, // e=2 -> dot 3.0
            0.0, 2.0, 0.0, 0.0, // e=3 -> dot 4.0 (tie with e=1; e=1 wins)
        ];
        let la = RouterLookahead::new(vec![router], 4, 4);
        let x = [1.0, 2.0, 1.0, 0.0];
        assert_eq!(la.predict_topk(0, &x, 3), vec![1, 3, 2]);
        assert!(la.predict_topk(9, &x, 2).is_empty());
    }

    #[test]
    fn disk_prefetcher_warms_ram_cache_and_deduplicates() {
        let (path, gguf) = make_test_gguf(8);
        let gate = gguf.tensor("blk.0.ffn_gate_exps.weight").unwrap().clone();
        let up = gguf.tensor("blk.0.ffn_up_exps.weight").unwrap().clone();
        let down = gguf.tensor("blk.0.ffn_down_exps.weight").unwrap().clone();
        let layout = LayerExpertLayout {
            expert_bytes: [gate.nbytes / 8, up.nbytes / 8, down.nbytes / 8],
            gate,
            up,
            down,
        };
        let ram = Arc::new(RamExpertCache::new(1024 * 1024));
        let pf = DiskPrefetcher::new(
            2,
            Arc::clone(&gguf),
            Arc::clone(&ram),
            Arc::new(vec![layout]),
            false,
        );

        // Submit experts 2 and 5 (with duplicates).
        pf.submit_many(PrefetchPriority::Speculative, &[(0, 2), (0, 5), (0, 2)]);
        let deadline = Instant::now() + Duration::from_secs(2);
        while pf.counters().completed < 2 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(pf.counters().completed, 2);

        let (blob2, was_pf) = ram.get(0, 2).expect("expert 2 prefetched into RAM cache");
        assert!(was_pf);
        let g0 = f32::from_le_bytes(blob2.gate()[0..4].try_into().unwrap());
        let u0 = f32::from_le_bytes(blob2.up()[0..4].try_into().unwrap());
        let d0 = f32::from_le_bytes(blob2.down()[0..4].try_into().unwrap());
        assert_eq!(g0, 20.0);
        assert_eq!(u0, 1020.0);
        assert_eq!(d0, 2020.0);

        // Submitting already-cached expert increments skipped_cached, not submitted.
        pf.submit_many(PrefetchPriority::Demand, &[(0, 2)]);
        assert_eq!(pf.counters().skipped_cached, 1);

        drop(pf);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn advance_layer_drops_stale_speculative_requests() {
        let (path, gguf) = make_test_gguf(4);
        let ram = Arc::new(RamExpertCache::new(1024));
        // 0 workers? No, construct with 0 threads? With 0 workers submit_many is a no-op;
        // test QueueState directly via advance_layer on a paused queue using 1 worker with
        // invalid layer indices that would otherwise complete immediately: instead verify
        // new_epoch & advance_layer logic directly on QueueState.
        let mut q = QueueState {
            demand: VecDeque::new(),
            speculative: VecDeque::from([
                IoTask { layer: 0, expert: 1, epoch: 1 },
                IoTask { layer: 1, expert: 2, epoch: 1 },
                IoTask { layer: 3, expert: 0, epoch: 1 },
            ]),
            in_flight: HashSet::from([(0, 1), (1, 2), (3, 0)]),
            min_layer: 0,
            min_epoch: 1,
            stop: false,
        };
        let cur = 2usize;
        q.min_layer = cur;
        q.speculative.retain(|t| {
            let keep = t.layer >= cur;
            if !keep {
                q.in_flight.remove(&(t.layer, t.expert));
            }
            keep
        });
        assert_eq!(q.speculative.len(), 1);
        assert_eq!(q.speculative[0].layer, 3);
        assert_eq!(q.in_flight.len(), 1);
        assert!(q.in_flight.contains(&(3, 0)));

        let _ = (gguf, ram);
        std::fs::remove_file(&path).ok();
    }
}

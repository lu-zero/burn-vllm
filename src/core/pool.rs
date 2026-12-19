//! Persistent barrier pool for wide, frequent CPU stages.
//!
//! One pool of `N` threads stays alive for the whole process. A dispatch
//! publishes a job under a generation counter; every participant runs the
//! contiguous row range [`Partition`] gave it and arrives at the barrier, and
//! the caller returns only when all participants have arrived. Workers spin for
//! a bounded budget on a stage boundary and then park on a condition variable,
//! so a dispatch pays no thread spawn but an idle worker does not burn a core.
//!
//! Every worker arrives at every dispatch, even with an empty range. That is
//! what lets the job slot be recycled safely: the caller cannot publish the
//! next generation until every worker has finished the current one, so a
//! worker that reads generation `g` can never observe job state from `g + 1`.
//!
//! Only one dispatch runs at a time (the caller gate). A dispatch nested inside
//! a job - a worker calling back into the pool - runs serially on that thread
//! instead of deadlocking.

use std::any::Any;
use std::cell::Cell;
use std::hint;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use super::work::Partition;

/// How long a worker spins for the next generation before parking. Long enough
/// to ride out the serial work between two stages of one walk, short enough
/// that an idle worker stops burning its core. `CORE_POOL_SPIN_US` overrides it.
fn spin_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let us = std::env::var("CORE_POOL_SPIN_US")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(200);
        Duration::from_micros(us)
    })
}

/// Spins on `ready` until it returns true or the budget is spent; returns
/// whether it became ready. Checks the clock every 1024 hints, so the spin
/// stays cheap while its length is wall time, not a hardware-dependent count.
fn spin_until(ready: impl Fn() -> bool) -> bool {
    let budget = spin_budget();
    let start = Instant::now();
    let mut spins = 0u32;
    loop {
        if ready() {
            return true;
        }
        hint::spin_loop();
        spins += 1;
        if spins.is_multiple_of(1024) && start.elapsed() >= budget {
            return ready();
        }
    }
}

#[repr(align(64))]
struct Padded<T>(T);

impl<T> std::ops::Deref for Padded<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

struct Sleep {
    generation: u64,
}

struct Inner {
    /// Guards the sleep/wake protocol: a worker checks the generation under
    /// this lock before waiting, and the caller bumps it under the same lock,
    /// so a wakeup can never be lost.
    sleep: Mutex<Sleep>,
    phase_cv: Condvar,
    finish_cv: Condvar,
    /// Fast-path mirror of `sleep.generation`, read by spinning workers.
    generation: Padded<AtomicU64>,
    /// Threads that have arrived at the current barrier.
    done: Padded<AtomicUsize>,
    /// Current job, published before `generation`.
    job: Padded<AtomicUsize>,
    width: usize,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

struct Pool {
    inner: Arc<Inner>,
}

static POOL: OnceLock<Pool> = OnceLock::new();
/// Serializes dispatches: there is one published job at a time.
static GATE: Mutex<()> = Mutex::new(());

thread_local! {
    /// Nesting depth inside a pool job.
    static DEPTH: Cell<usize> = const { Cell::new(0) };
}

struct DepthGuard;

impl DepthGuard {
    fn enter() -> Self {
        DEPTH.with(|d| d.set(d.get() + 1));
        Self
    }
}

impl Drop for DepthGuard {
    fn drop(&mut self) {
        DEPTH.with(|d| d.set(d.get() - 1));
    }
}

fn nested() -> bool {
    DEPTH.with(|d| d.get() > 0)
}

/// A type-erased dispatch: `run` is monomorphized for the concrete job and
/// recovers it from `ptr`.
struct ErasedJob {
    ptr: *const (),
    run: unsafe fn(*const (), usize),
}

// The job lives on the dispatching thread's stack for the whole dispatch and
// the concrete types behind it are `Sync`; `ptr` is only dereferenced by
// participants while the caller is still inside `run`.
unsafe impl Sync for ErasedJob {}
unsafe impl Send for ErasedJob {}

/// Arrival at the barrier, including on panic: the caller must never wait for
/// a participant that died. The last arrival wakes the caller.
struct Arrive<'a> {
    inner: &'a Inner,
}

impl Drop for Arrive<'_> {
    fn drop(&mut self) {
        if self.inner.done.fetch_add(1, Ordering::AcqRel) + 1 == self.inner.width {
            let _sleep = self.inner.sleep.lock().unwrap();
            self.inner.finish_cv.notify_one();
        }
    }
}

impl Pool {
    fn new(threads: usize) -> Self {
        let threads = threads.clamp(1, super::work::MAX_WIDTH);
        // The caller participates, so only `threads - 1` extra threads.
        let inner = Arc::new(Inner {
            sleep: Mutex::new(Sleep { generation: 0 }),
            phase_cv: Condvar::new(),
            finish_cv: Condvar::new(),
            generation: Padded(AtomicU64::new(0)),
            done: Padded(AtomicUsize::new(0)),
            job: Padded(AtomicUsize::new(0)),
            width: threads,
            panic: Mutex::new(None),
        });
        for w in 0..threads - 1 {
            let inner = Arc::clone(&inner);
            thread::Builder::new()
                .name("core-pool".into())
                .spawn(move || worker(inner, w + 1))
                .expect("spawn core worker");
        }
        Pool { inner }
    }

    fn run(&self, job: &ErasedJob) {
        let inner = &*self.inner;
        inner.done.store(0, Ordering::Relaxed);
        inner
            .job
            .store(job as *const ErasedJob as usize, Ordering::Relaxed);
        {
            let mut sleep = inner.sleep.lock().unwrap();
            sleep.generation += 1;
            inner.generation.store(sleep.generation, Ordering::Release);
        }
        inner.phase_cv.notify_all();

        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            let _depth = DepthGuard::enter();
            unsafe { (job.run)(job.ptr, 0) }
        }));
        // The caller is participant 0 and arrives before waiting for the rest.
        drop(Arrive { inner });
        if !spin_until(|| inner.done.load(Ordering::Acquire) >= inner.width) {
            let mut sleep = inner.sleep.lock().unwrap();
            while inner.done.load(Ordering::Acquire) < inner.width {
                sleep = inner.finish_cv.wait(sleep).unwrap();
            }
        }
        // Every participant has stopped touching `job`, so it may be dropped.
        hint::black_box(job);
        super::pmu::charge_dispatch();
        let worker_panic = inner.panic.lock().unwrap().take();
        if let Some(p) = worker_panic {
            panic::resume_unwind(p);
        }
        if let Err(p) = result {
            panic::resume_unwind(p);
        }
    }
}

fn worker(inner: Arc<Inner>, p: usize) {
    let pmu = super::pmu::register();
    let mut seen = 0u64;
    loop {
        // Wait for the next generation, spinning for a bounded time first.
        if inner.generation.load(Ordering::Acquire) == seen
            && !spin_until(|| inner.generation.load(Ordering::Acquire) != seen)
        {
            let mut sleep = inner.sleep.lock().unwrap();
            while sleep.generation == seen {
                sleep = inner.phase_cv.wait(sleep).unwrap();
            }
        }
        seen = inner.generation.load(Ordering::Acquire);
        // Safe to read: this worker has arrived at every earlier dispatch, so
        // the caller cannot have published past the generation just observed.
        let job = inner.job.load(Ordering::Relaxed) as *const ErasedJob;
        let guard = Arrive { inner: &inner };
        let job = unsafe { &*job };
        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            let _depth = DepthGuard::enter();
            unsafe { (job.run)(job.ptr, p) }
        }));
        if let Err(payload) = res
            && let Ok(mut slot) = inner.panic.lock()
        {
            slot.get_or_insert(payload);
        }
        if let Some(slot) = &pmu {
            super::pmu::read_slot(slot);
        }
        drop(guard);
    }
}

fn pool() -> &'static Pool {
    POOL.get_or_init(|| Pool::new(super::width()))
}

/// Participant count of the shared pool, caller included.
pub fn width() -> usize {
    pool().inner.width
}

struct MutJobData<T, F> {
    out: *mut T,
    f: F,
    part: Partition,
}

// SAFETY: the participant ranges are disjoint, so no two participants touch the
// same output element, and `f` is only called through a shared reference.
unsafe impl<T: Send, F: Sync> Sync for MutJobData<T, F> {}

unsafe fn drain_mut<T: Send, F: Fn(usize, &mut T) + Sync>(ptr: *const (), p: usize) {
    let job = unsafe { &*(ptr as *const MutJobData<T, F>) };
    for i in job.part.range(p) {
        // SAFETY: range(p) is disjoint from every other participant's range and
        // `out` stays valid for the whole dispatch.
        let slot = unsafe { &mut *job.out.add(i) };
        (job.f)(i, slot);
    }
}

/// Run `f(i, slot)` for every row, each participant owning a contiguous range of
/// `out` and writing only its own slots.
pub fn for_each_mut<T, F>(out: &mut [T], f: F)
where
    T: Send,
    F: Fn(usize, &mut T) + Sync,
{
    if out.is_empty() || nested() {
        for (i, slot) in out.iter_mut().enumerate() {
            f(i, slot);
        }
        return;
    }
    let job = MutJobData {
        out: out.as_mut_ptr(),
        f,
        part: Partition::equal(out.len(), width()),
    };
    let erased = ErasedJob {
        ptr: std::ptr::from_ref(&job) as *const (),
        run: drain_mut::<T, F>,
    };
    let _gate = GATE.lock().unwrap_or_else(|e| e.into_inner());
    pool().run(&erased);
}

struct ChunkJobData<T, F> {
    out: *mut T,
    len: usize,
    chunk: usize,
    f: F,
    part: Partition,
}

// SAFETY: the participant chunk ranges are disjoint, so no two participants
// touch the same output element, and `f` is only called through a shared
// reference.
unsafe impl<T: Send, F: Sync> Sync for ChunkJobData<T, F> {}

unsafe fn drain_chunks<T: Send, F: Fn(usize, &mut [T]) + Sync>(ptr: *const (), p: usize) {
    let job = unsafe { &*(ptr as *const ChunkJobData<T, F>) };
    for c in job.part.range(p) {
        let start = c * job.chunk;
        let end = (start + job.chunk).min(job.len);
        // SAFETY: this chunk is disjoint from every other participant's and
        // `out` stays valid for the whole dispatch.
        let slot = unsafe { std::slice::from_raw_parts_mut(job.out.add(start), end - start) };
        (job.f)(c, slot);
    }
}

/// Run `f(chunk_index, chunk)` for every fixed-size chunk of `out`, each
/// participant owning a contiguous range of chunk indices. The last chunk may
/// be shorter.
pub fn for_each_chunk_mut<T, F>(out: &mut [T], chunk: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    assert!(chunk > 0, "chunk size must be non-zero");
    if out.is_empty() || nested() {
        for (c, slot) in out.chunks_mut(chunk).enumerate() {
            f(c, slot);
        }
        return;
    }
    let job = ChunkJobData {
        out: out.as_mut_ptr(),
        len: out.len(),
        chunk,
        f,
        part: Partition::equal(out.len().div_ceil(chunk), width()),
    };
    let erased = ErasedJob {
        ptr: std::ptr::from_ref(&job) as *const (),
        run: drain_chunks::<T, F>,
    };
    let _gate = GATE.lock().unwrap_or_else(|e| e.into_inner());
    pool().run(&erased);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn concurrent_dispatches_keep_their_own_outputs() {
        let threads: Vec<_> = (0..8)
            .map(|t| {
                thread::spawn(move || {
                    for round in 0..40 {
                        let len = 1 + (t * 37 + round * 11) % 1000;
                        let mut out = vec![0u32; len];
                        for_each_mut(&mut out, |i, slot| {
                            *slot = (i as u32).wrapping_mul(31).wrapping_add(t as u32);
                        });
                        for (i, v) in out.iter().enumerate() {
                            assert_eq!(*v, (i as u32).wrapping_mul(31).wrapping_add(t as u32));
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
    }

    #[test]
    fn chunk_dispatch_covers_every_element_once() {
        let mut out = vec![0u32; 1000];
        for_each_chunk_mut(&mut out, 7, |c, slot| {
            for (i, v) in slot.iter_mut().enumerate() {
                *v = (c * 7 + i) as u32;
            }
        });
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, i as u32);
        }
    }

    #[test]
    fn empty_and_nested_dispatches_run_every_row() {
        for_each_mut(&mut [], |_, _: &mut u32| panic!("no rows"));
        let hits = AtomicUsize::new(0);
        let mut out = vec![0u32; 5];
        for_each_mut(&mut out, |_, _| {
            let mut inner = vec![0u32; 3];
            for_each_mut(&mut inner, |_, _| {
                hits.fetch_add(1, Ordering::Relaxed);
            });
        });
        assert_eq!(hits.load(Ordering::Relaxed), 15);
    }
}

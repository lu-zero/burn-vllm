//! Stage accounting and thread-state sampling for the CPU core.
//!
//! All CPU measurements of the core come from here: per-stage wall time (the
//! caller drives every dispatch, so one thread-local map is enough), and a
//! sampler thread that reads `/proc/self/task/*/stat` while the walk runs.
//! Park is `S` (parked on a condition variable), running is `R`; on Linux a
//! thread blocked on a futex reports `S`, a spinning or preempted one `R`.
//!
//! Sampling costs one open+read per thread per period, so it perturbs the run
//! it measures; both A/B sides pay the same cost and the period is tunable
//! (`CORE_SAMPLE_US`). `CORE_STATS=1` records stage events for attribution,
//! `CORE_SAMPLE=1` starts the sampler; both are off by default.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Process-wide clock origin shared by stage events and samples.
fn origin() -> Instant {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    *ORIGIN.get_or_init(Instant::now)
}

fn now_ns() -> u64 {
    origin().elapsed().as_nanos() as u64
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v != "0" && !v.is_empty())
}

fn env_us(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

fn stage_timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_flag("CORE_STATS"))
}

fn sampling_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_flag("CORE_SAMPLE"))
}

thread_local! {
    static STAGES: RefCell<HashMap<&'static str, (u64, u64)>> = RefCell::new(HashMap::new());
    static EVENTS: RefCell<Vec<StageEvent>> = const { RefCell::new(Vec::new()) };
}

/// One completed stage: name, start and end on the shared clock.
#[derive(Clone, Copy)]
struct StageEvent {
    name: &'static str,
    start: u64,
    end: u64,
}

/// Cap on recorded stage events: attribution needs a representative run, and a
/// 512-token walk would otherwise hold millions of intervals.
const MAX_EVENTS: usize = 4_000_000;

/// Times one stage and attributes it to `name` when `CORE_STATS` is set.
pub fn stage<T>(name: &'static str, f: impl FnOnce() -> T) -> T {
    if !stage_timing() && !super::pmu::enabled() {
        return f();
    }
    let _pmu = super::pmu::scope(name);
    let start = stage_timing().then(now_ns);
    let out = f();
    if let Some(start) = start {
        let end = now_ns();
        STAGES.with(|s| {
            let mut map = s.borrow_mut();
            let entry = map.entry(name).or_insert((0, 0));
            entry.0 += end - start;
            entry.1 += 1;
        });
        EVENTS.with(|e| {
            let mut events = e.borrow_mut();
            if events.len() < MAX_EVENTS {
                events.push(StageEvent { name, start, end });
            }
        });
    }
    out
}

fn take_stages() -> HashMap<&'static str, (u64, u64)> {
    STAGES.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

fn take_events() -> Vec<StageEvent> {
    EVENTS.with(|e| std::mem::take(&mut *e.borrow_mut()))
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Sample {
    t: u64,
    tid: u32,
    running: bool,
    parked: bool,
}

struct Shared {
    samples: Mutex<Vec<Sample>>,
    names: Mutex<HashMap<u32, String>>,
    numa: Mutex<Option<String>>,
    stop: AtomicBool,
}

/// Sampler lifetime guard: [`Sampling::finish`] stops and joins the sampler.
pub struct Sampling {
    shared: Arc<Shared>,
    handle: Option<JoinHandle<()>>,
}

impl Sampling {
    fn finish(mut self) -> Sampled {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let samples = std::mem::take(&mut *self.shared.samples.lock().unwrap());
        let names = self.shared.names.lock().unwrap().clone();
        let numa = self.shared.numa.lock().unwrap().clone();
        Sampled {
            samples,
            names,
            numa,
        }
    }
}

/// Samples and the per-thread names they were taken from.
struct Sampled {
    samples: Vec<Sample>,
    names: HashMap<u32, String>,
    numa: Option<String>,
}

/// Starts the sampler when `CORE_SAMPLE` is set; `None` otherwise.
pub fn sampling() -> Option<Sampling> {
    if !sampling_enabled() {
        return None;
    }
    let shared = Arc::new(Shared {
        samples: Mutex::new(Vec::new()),
        names: Mutex::new(HashMap::new()),
        numa: Mutex::new(None),
        stop: AtomicBool::new(false),
    });
    let period = Duration::from_micros(env_us("CORE_SAMPLE_US", 1000));
    let sampler = Arc::clone(&shared);
    let handle = thread::Builder::new()
        .name("core-sampler".into())
        .spawn(move || sample_loop(&sampler, period))
        .expect("spawn core sampler");
    Some(Sampling {
        shared,
        handle: Some(handle),
    })
}

fn sample_loop(shared: &Shared, period: Duration) {
    let mut ticks = 0u64;
    while !shared.stop.load(Ordering::Acquire) {
        let t = now_ns();
        let mut batch = Vec::new();
        let mut new_names = Vec::new();
        for entry in std::fs::read_dir("/proc/self/task").into_iter().flatten() {
            let Ok(entry) = entry else { continue };
            let tid: u32 = entry.file_name().to_string_lossy().parse().unwrap_or(0);
            if tid == 0 {
                continue;
            }
            let Some(state) = thread_state(tid) else {
                continue;
            };
            if !shared.names.lock().unwrap().contains_key(&tid) {
                let comm = std::fs::read_to_string(format!("/proc/self/task/{tid}/comm"))
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                new_names.push((tid, comm));
            }
            batch.push(Sample {
                t,
                tid,
                running: state == 'R',
                parked: state == 'S',
            });
        }
        shared.samples.lock().unwrap().extend(batch);
        let mut names = shared.names.lock().unwrap();
        for (tid, comm) in new_names {
            names.insert(tid, comm);
        }
        drop(names);
        ticks += 1;
        if ticks == 500
            && let Ok(maps) = std::fs::read_to_string("/proc/self/numa_maps")
        {
            *shared.numa.lock().unwrap() = Some(summarize_numa(&maps));
        }
        thread::sleep(period);
    }
}

/// State character of one thread, the field after the parenthesized name.
fn thread_state(tid: u32) -> Option<char> {
    let stat = std::fs::read_to_string(format!("/proc/self/task/{tid}/stat")).ok()?;
    let rest = &stat[stat.rfind(')')? + 1..];
    rest.trim_start().chars().next()
}

/// Per-node page counts and policy counts over a `numa_maps` file.
fn summarize_numa(maps: &str) -> String {
    let mut nodes = [0u64; 8];
    let mut policies: HashMap<&str, u64> = HashMap::new();
    for line in maps.lines() {
        let mut fields = line.split_whitespace();
        let _addr = fields.next();
        if let Some(policy) = fields.next() {
            *policies.entry(policy).or_insert(0) += 1;
        }
        for f in fields {
            if let Some((k, v)) = f.split_once('=')
                && let Some(node) = k.strip_prefix('N')
                && let Ok(n) = node.parse::<usize>()
                && n < nodes.len()
                && let Ok(pages) = v.parse::<u64>()
            {
                nodes[n] += pages;
            }
        }
    }
    let total: u64 = nodes.iter().sum::<u64>().max(1);
    let mut policies: Vec<(&&str, &u64)> = policies.iter().collect();
    policies.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    let policies: Vec<String> = policies
        .iter()
        .take(3)
        .map(|(p, n)| format!("{p} {n}"))
        .collect();
    let nodes: Vec<String> = nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, n)| format!("N{i} {:.1}%", *n as f64 * 100.0 / total as f64))
        .collect();
    format!(
        "nodes [{}] policies [{}] pages {}",
        nodes.join(" "),
        policies.join(", "),
        total
    )
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

/// Slice classes for the 1 ms buckets: how many distinct threads were running.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Slices {
    /// No participant was running: the whole pool slept between ops.
    pub sleep: u64,
    /// Exactly one ran: a serial section.
    pub serial: u64,
    /// Some ran, some parked: imbalance.
    pub imbalance: u64,
    /// Every participant ran.
    pub full: u64,
}

impl Slices {
    pub fn total(&self) -> u64 {
        self.sleep + self.serial + self.imbalance + self.full
    }

    pub fn percent(&self, part: u64) -> f64 {
        part as f64 * 100.0 / self.total().max(1) as f64
    }
}

/// Classifies 1 ms slices from `(t_ns, tid, running)` observations. A slice's
/// running count is the number of distinct threads with a running sample in it.
pub fn classify_slices(
    samples: impl Iterator<Item = (u64, u32, bool)>,
    participants: usize,
) -> Slices {
    let mut per_slice: HashMap<u64, Vec<u32>> = HashMap::new();
    for (t, tid, running) in samples {
        if running {
            let entry = per_slice.entry(t / 1_000_000).or_default();
            if !entry.contains(&tid) {
                entry.push(tid);
            }
        } else {
            per_slice.entry(t / 1_000_000).or_default();
        }
    }
    let mut out = Slices::default();
    for tids in per_slice.values() {
        match tids.len() {
            0 => out.sleep += 1,
            1 => out.serial += 1,
            n if n >= participants => out.full += 1,
            _ => out.imbalance += 1,
        }
    }
    out
}

/// Prints the collected stage and sampling data for one run and resets the
/// stage events. `sampling` is the guard the run started with, if any.
pub fn report(window: Duration, sampling: Option<Sampling>) {
    if !stage_timing() && !sampling_enabled() && !super::pmu::enabled() {
        return;
    }
    let sampled = sampling.and_then(|s| {
        // An empty sample set means the run was too short to observe.
        let sampled = s.finish();
        (!sampled.samples.is_empty()).then_some(sampled)
    });
    let events = take_events();
    let stages = take_stages();
    let secs = window.as_secs_f64().max(1e-9);
    let total_stage: u64 = stages.values().map(|(ns, _)| *ns).sum();

    eprintln!(
        "core stats: window {:.3}s, {} stage calls, {:.1}% of wall in stages",
        secs,
        stages.values().map(|(_, n)| *n).sum::<u64>(),
        total_stage as f64 / (secs * 1e9) * 100.0
    );
    let mut rows: Vec<(&str, (u64, u64))> = stages.into_iter().collect();
    rows.sort_by_key(|(_, (ns, _))| std::cmp::Reverse(*ns));
    for (name, (ns, calls)) in rows.iter().take(24) {
        eprintln!(
            "  {name:<28} {:>9.1} ms {:>6.1}% {:>9} calls {:>8.1} us/call",
            *ns as f64 / 1e6,
            *ns as f64 / total_stage.max(1) as f64 * 100.0,
            calls,
            *ns as f64 / *calls as f64 / 1e3,
        );
    }

    let Some(sampled) = sampled else {
        super::pmu::report();
        return;
    };
    let Sampled {
        samples,
        names,
        numa,
    } = sampled;

    // Thread classes from the kernel comm and the thread id: Rayon workers
    // inherit the process name, so only the group leader (tid == pid) is main.
    let pid = std::process::id();
    let class = |tid: u32| -> &'static str {
        let comm = names.get(&tid).map(String::as_str).unwrap_or("");
        if comm.starts_with("core-pool") {
            "core-pool"
        } else if comm.starts_with("core-sampler") {
            "sampler"
        } else if tid == pid {
            "main"
        } else {
            "other"
        }
    };
    let mut classes: HashMap<&str, (u64, u64, u64)> = HashMap::new(); // (R, S, other)
    for s in &samples {
        let e = classes.entry(class(s.tid)).or_insert((0, 0, 0));
        if s.running {
            e.0 += 1;
        } else if s.parked {
            e.1 += 1;
        } else {
            e.2 += 1;
        }
    }
    let mut class_rows: Vec<(&str, (u64, u64, u64))> = classes.into_iter().collect();
    class_rows.sort_by_key(|(_, (r, s, _))| std::cmp::Reverse(r + s));
    eprint!("  thread state:");
    for (class, (r, s, d)) in &class_rows {
        let tot = (r + s + d).max(1) as f64;
        eprint!(
            " {class} R {:.1}% S {:.1}% D {:.1}% |",
            *r as f64 / tot * 100.0,
            *s as f64 / tot * 100.0,
            *d as f64 / tot * 100.0
        );
    }
    eprintln!();

    // One pool is active per run; the other pool's idle threads must not count
    // as park. The barrier pool keeps the caller as a participant, Rayon does not.
    let active = |c: &str| {
        if crate::core::use_pool() {
            c == "main" || c == "core-pool"
        } else {
            c == "other"
        }
    };
    let mut active_tids: Vec<u32> = samples
        .iter()
        .filter(|s| active(class(s.tid)))
        .map(|s| s.tid)
        .collect();
    active_tids.sort_unstable();
    active_tids.dedup();
    let participants = active_tids.len().max(1);
    let (parked, observed) = class_rows
        .iter()
        .filter(|(c, _)| active(c))
        .fold((0u64, 0u64), |(p, o), (_, (r, s, d))| {
            (p + s, o + r + s + d)
        });
    let pool_samples: Vec<Sample> = samples
        .iter()
        .copied()
        .filter(|s| active(class(s.tid)))
        .collect();
    eprintln!(
        "  park {:.1}%  cores-busy {:.1}/{} (mean running threads per 1ms slice)",
        parked as f64 * 100.0 / observed.max(1) as f64,
        cores_busy(&pool_samples),
        participants
    );

    let slices = classify_slices(
        pool_samples.iter().map(|s| (s.t, s.tid, s.running)),
        participants,
    );
    eprintln!(
        "  slices(1ms): full {:.1}%  imbalance {:.1}%  serial {:.1}%  pool-sleep {:.1}%  ({} slices)",
        slices.percent(slices.full),
        slices.percent(slices.imbalance),
        slices.percent(slices.serial),
        slices.percent(slices.sleep),
        slices.total()
    );

    if !events.is_empty() {
        let mut by_stage: HashMap<&'static str, (u64, u64)> = HashMap::new(); // (parked, running)
        let mut cursor = 0usize;
        let mut ordered = samples.iter().collect::<Vec<_>>();
        ordered.sort_by_key(|s| s.t);
        for s in ordered {
            if !active(class(s.tid)) {
                continue;
            }
            while cursor < events.len() && events[cursor].end < s.t {
                cursor += 1;
            }
            let Some(ev) = events.get(cursor) else { break };
            if ev.start > s.t {
                continue;
            }
            let e = by_stage.entry(ev.name).or_insert((0, 0));
            if s.parked {
                e.0 += 1;
            } else if s.running {
                e.1 += 1;
            }
        }
        let mut rows: Vec<(&str, (u64, u64))> = by_stage.into_iter().collect();
        rows.sort_by_key(|(_, (p, _))| std::cmp::Reverse(*p));
        let parked_total: u64 = rows.iter().map(|(_, (p, _))| *p).sum();
        if parked_total > 0 {
            eprint!("  parked thread-time by stage:");
            for (name, (p, _)) in rows.iter().take(10) {
                eprint!(" {name} {:.1}%", *p as f64 * 100.0 / parked_total as f64);
            }
            eprintln!();
        }
    }

    if let Some(numa) = numa {
        eprintln!("  numa_maps: {numa}");
    }
    super::pmu::report();
}

/// Mean number of distinct running threads per 1 ms slice.
fn cores_busy(samples: &[Sample]) -> f64 {
    let mut per_slice: HashMap<u64, Vec<u32>> = HashMap::new();
    for s in samples {
        if s.running {
            let e = per_slice.entry(s.t / 1_000_000).or_default();
            if !e.contains(&s.tid) {
                e.push(s.tid);
            }
        }
    }
    per_slice.values().map(|v| v.len() as f64).sum::<f64>() / per_slice.len().max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_separate_serial_imbalance_and_sleep() {
        let mut samples = Vec::new();
        for ms in 0..4u64 {
            for step in 0..2u64 {
                let t = ms * 1_000_000 + step * 500_000;
                let running = match ms {
                    0 => 1,  // serial section
                    1 => 16, // half the pool
                    2 => 32, // full pool
                    _ => 0,  // everything parked
                };
                for tid in 0..running {
                    samples.push((t, tid, true));
                }
                if running == 0 {
                    samples.push((t, 0, false));
                }
            }
        }
        let s = classify_slices(samples.into_iter(), 32);
        assert_eq!(
            s,
            Slices {
                serial: 1,
                imbalance: 1,
                full: 1,
                sleep: 1
            }
        );
    }

    #[test]
    fn numa_summary_sums_nodes_and_policies() {
        let maps = "\
55f00 default anon=100 dirty=100 N0=60 N1=40
7f00 interleave anon=50 N1=25 N2=25
";
        let out = summarize_numa(maps);
        assert!(out.contains("N0"), "{out}");
        assert!(out.contains("N1"), "{out}");
        assert!(out.contains("N2"), "{out}");
        assert!(out.contains("default 1"), "{out}");
    }

    #[test]
    fn stages_pass_through_when_timing_is_off() {
        assert_eq!(stage("test.stage", || 42), 42);
    }
}

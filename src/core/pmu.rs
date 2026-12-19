//! Per-stage PMU accounting: L2D refill counts for the CPU core.
//!
//! Every pool participant opens its own `l2d_cache_refill_rd` event and
//! re-reads it at each barrier, so one dispatch knows exactly how many refills
//! it caused across the pool without ever reading another CPU's counter (a
//! cross-CPU perf read would IPI the owner). The driver thread additionally
//! reads its own counter at every stage boundary, which attributes serial
//! sections. `CORE_PMU=1` enables the whole thing; it is diagnostic only.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_int, c_long, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

unsafe extern "C" {
    fn syscall(num: c_long, ...) -> c_long;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
}

/// `perf_event_open` syscall number (aarch64; elsewhere the open just fails).
const SYS_PERF_EVENT_OPEN: c_long = 241;
/// `gettid` syscall number (aarch64).
const SYS_GETTID: c_long = 178;
/// PMU type of `armv8_pmuv3_0` (its sysfs `type`).
const PERF_TYPE_ARMV8_PMUV3: u32 = 10;
/// `L2D_CACHE_REFILL` (`l2d_cache_refill_rd`, sysfs `event=0x0017`).
const L2D_CACHE_REFILL: u64 = 0x17;
/// `exclude_kernel | exclude_hv`: paranoid 1 counts user space only.
const EXCLUDE_KERNEL_HV: u64 = (1 << 5) | (1 << 6);

/// `struct perf_event_attr` up to the fields this module sets.
#[repr(C)]
#[derive(Clone, Copy)]
struct Attr {
    ty: u32,
    size: u32,
    config: u64,
    sample_period: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    wakeup: u32,
    bp_type: u32,
    config1: u64,
    config2: u64,
    branch_sample_type: u64,
    sample_regs_user: u64,
    sample_stack_user: u32,
    clockid: i32,
    sample_regs_intr: u64,
    aux_watermark: u32,
    sample_max_stack: u16,
    reserved_2: u16,
    aux_sample_size: u32,
    reserved_3: u32,
    sig_data: u64,
}

/// One PMU event counter, owned by the thread that opened it.
pub struct Counter {
    fd: c_int,
}

impl Counter {
    /// Opens `l2d_cache_refill_rd` on the calling thread.
    pub fn open() -> Option<Self> {
        Self::open_event(L2D_CACHE_REFILL)
    }

    /// Opens PMU `event` (a `armv8_pmuv3` event code) on the calling thread.
    pub fn open_event(event: u64) -> Option<Self> {
        open_event(event).map(|fd| Self { fd })
    }

    /// Current count of the event.
    pub fn read(&self) -> u64 {
        let mut value: u64 = 0;
        let n = unsafe { read(self.fd, std::ptr::from_mut(&mut value).cast(), 8) };
        if n == 8 { value } else { 0 }
    }
}

/// One participant's event and its last reported count.
pub struct Slot {
    counter: Counter,
    last: AtomicU64,
}

static SLOTS: OnceLock<Mutex<Vec<Arc<Slot>>>> = OnceLock::new();
static CHARGES: OnceLock<Mutex<HashMap<&'static str, u64>>> = OnceLock::new();

fn slots() -> &'static Mutex<Vec<Arc<Slot>>> {
    SLOTS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Whether `CORE_PMU=1` asked for per-stage refill counts.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CORE_PMU").is_ok_and(|v| v == "1"))
}

fn open_refill_event() -> Option<c_int> {
    open_event(L2D_CACHE_REFILL)
}

fn open_event(event: u64) -> Option<c_int> {
    let mut attr = Attr {
        ty: PERF_TYPE_ARMV8_PMUV3,
        size: std::mem::size_of::<Attr>() as u32,
        config: event,
        sample_period: 0,
        sample_type: 0,
        read_format: 0,
        flags: EXCLUDE_KERNEL_HV,
        wakeup: 0,
        bp_type: 0,
        config1: 0,
        config2: 0,
        branch_sample_type: 0,
        sample_regs_user: 0,
        sample_stack_user: 0,
        clockid: 0,
        sample_regs_intr: 0,
        aux_watermark: 0,
        sample_max_stack: 0,
        reserved_2: 0,
        aux_sample_size: 0,
        reserved_3: 0,
        sig_data: 0,
    };
    // pid 0 = the calling thread, cpu -1 = follow it, no group.
    let fd = unsafe {
        syscall(
            SYS_PERF_EVENT_OPEN,
            std::ptr::from_mut(&mut attr),
            0 as c_long,
            -1 as c_long,
            -1 as c_long,
            0 as c_long,
        )
    };
    (fd >= 0).then_some(fd as c_int)
}

/// Opens this thread's event and adds it to the registry; `None` when the
/// counter is off or the kernel refuses it.
pub fn register() -> Option<Arc<Slot>> {
    if !enabled() {
        return None;
    }
    let counter = Counter::open()?;
    let slot = Arc::new(Slot {
        counter,
        last: AtomicU64::new(0),
    });
    slots().lock().unwrap().push(Arc::clone(&slot));
    Some(slot)
}

/// Reads `slot`'s counter into its shared last value; returns the count.
pub fn read_slot(slot: &Slot) -> u64 {
    let value = slot.counter.read();
    slot.last.store(value, Ordering::Relaxed);
    value
}

/// Sum of every participant's last reported count.
pub fn total() -> u64 {
    slots()
        .lock()
        .unwrap()
        .iter()
        .map(|s| s.last.load(Ordering::Relaxed))
        .sum()
}

thread_local! {
    /// The driver thread's own event, opened on first use.
    static CALLER: RefCell<Option<Arc<Slot>>> = const { RefCell::new(None) };
    /// Driver-thread refill total at the last charge.
    static LAST: RefCell<u64> = const { RefCell::new(0) };
    /// Stage names of the calls in progress on this thread.
    static STACK: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
}

thread_local! {
    /// Whether this thread is the process's main thread (tid == pid).
    static DRIVER: bool = unsafe {
        syscall(SYS_GETTID) as u32 == std::process::id()
    };
}

/// The main thread drives every stage and is the only one allowed to charge:
/// worker threads run nested dispatches serially and their counts are already
/// inside the next driver charge.
fn is_driver() -> bool {
    DRIVER.with(|d| *d)
}

/// Reads the driver's own counter (registering it on first use).
fn read_caller() -> u64 {
    CALLER.with(|c| {
        let mut c = c.borrow_mut();
        let slot = c.get_or_insert_with(|| {
            register().unwrap_or_else(|| {
                Arc::new(Slot {
                    counter: Counter { fd: -1 },
                    last: AtomicU64::new(0),
                })
            })
        });
        read_slot(slot)
    })
}

fn charge(name: &'static str, delta: u64) {
    if delta == 0 {
        return;
    }
    let charges = CHARGES.get_or_init(|| Mutex::new(HashMap::new()));
    *charges.lock().unwrap().entry(name).or_insert(0) += delta;
}

/// Adds the refills since the last charge to `name`.
fn charge_delta(name: &'static str) {
    let now = total();
    let delta = LAST.with(|l| {
        let mut last = l.borrow_mut();
        let delta = now.saturating_sub(*last);
        *last = now;
        delta
    });
    charge(name, delta);
}

/// Name of the innermost stage in progress, or `"unlabelled"`.
fn current() -> &'static str {
    STACK.with(|s| *s.borrow().last().unwrap_or(&"unlabelled"))
}

/// Charges a whole dispatch: called by the pool after the barrier with the
/// summed per-thread counts already read at the barrier.
pub fn charge_dispatch() {
    if !enabled() || !is_driver() {
        return;
    }
    // The driver's share of the dispatch is read here, after its own work.
    read_caller();
    charge_delta(current());
}

/// Guard for one stage call: pushes the name and charges the driver's serial
/// refills when it closes.
pub struct Scope {
    on: bool,
    name: &'static str,
}

impl Drop for Scope {
    fn drop(&mut self) {
        if !self.on {
            return;
        }
        if is_driver() {
            read_caller();
            charge_delta(self.name);
        }
        STACK.with(|s| {
            s.borrow_mut().pop();
        });
    }
}

/// Enters stage `name` for the guard's lifetime; a no-op unless `CORE_PMU=1`.
pub fn scope(name: &'static str) -> Scope {
    let on = enabled();
    if on {
        STACK.with(|s| s.borrow_mut().push(name));
    }
    Scope { on, name }
}

/// Prints per-stage refill counts and resets them.
pub fn report() {
    if !enabled() {
        return;
    }
    read_caller();
    charge_delta(current());
    let charges = std::mem::take(
        &mut *CHARGES
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .unwrap(),
    );
    let total: u64 = charges.values().sum();
    let mut rows: Vec<(&str, u64)> = charges.into_iter().collect();
    rows.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    eprintln!(
        "pmu: L2D refill samples ({} total, {:.1} GB at 64 B/line)",
        total,
        total as f64 * 64.0 / 1e9
    );
    for (name, n) in rows.iter().take(40) {
        eprintln!(
            "  {name:<28} {:>14} {:>6.1}% {:>8.2} GB",
            n,
            *n as f64 * 100.0 / total.max(1) as f64,
            *n as f64 * 64.0 / 1e9
        );
    }
}

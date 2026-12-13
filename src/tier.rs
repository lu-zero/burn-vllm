//! 3-tier memory hierarchy (VRAM / Host RAM / Disk) and low-VRAM budgeting rules,
//! modeled after PolyStrata (`HOW_IT_WORKS.md` and `low_vram_rules.hpp`).
//!
//! - **VRAM (Tier 0):** active trunk weights, KV cache, and an adaptive LRU/LFU expert cache
//!   with exponential frequency decay and tiny-cache anti-thrashing.
//! - **Host RAM (Tier 1):** a bounded LRU cache of raw GGUF expert blobs (`RamExpertCache`)
//!   sized automatically from available host RAM (respecting Linux cgroup v2 limits) minus
//!   safety headroom, or pinned to a user-specified `--ram-gb` budget (`0` = pure disk streaming).
//! - **Disk / SSD (Tier 2):** lock-free positional `pread` reads directly from single or
//!   multi-shard GGUF files, with optional `POSIX_FADV_DONTNEED` page-cache drop so models
//!   larger than system RAM do not exhaust host memory.

use crate::quant::{self, GgmlType, fmt};
use anyhow::Result;
use lm_loader::{Gguf, TensorInfo};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// How model weight files are read from disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DiskIoMode {
    /// Use `Pread` streaming when total model size exceeds available host RAM (minus headroom),
    /// otherwise `Mmap` with OS read-ahead hints.
    #[default]
    Auto,
    /// Memory-mapped GGUF with OS page-cache advice.
    Mmap,
    /// Pure positional `pread` streaming without mapping the entire model into virtual memory.
    Pread,
}

/// Which memory tier served a missed (non-VRAM) expert lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TierSource {
    /// Served directly from the bounded host-RAM expert cache (zero disk I/O).
    Ram,
    /// Served from a background prefetch that had already warmed the RAM cache.
    Prefetch,
    /// Read synchronously from disk via `pread` or uncached mmap slice.
    Disk,
}

/// Exact GPU buffer size in bytes for a tensor after `quant::repack`.
/// Unlike raw `info.nbytes`, this accounts for formats (`IQ4_NL`, `F16`, `Q5_1`, `IQ2_XS`, …)
/// that expand to F32 on the GPU.
pub fn gpu_tensor_bytes(ty: GgmlType, numel: usize) -> usize {
    let f = quant::gpu_fmt(ty);
    (fmt::w0_words(f, numel) + fmt::w1_words(f, numel)) * 4
}

/// Exact GPU buffer size in bytes for one expert slice of a stacked 3-D expert tensor
/// (`[k, n, n_experts]`), excluding shared codebooks.
pub fn gpu_expert_slice_bytes(ty: GgmlType, per_numel: usize) -> usize {
    let f = quant::gpu_fmt(ty);
    let w0 = fmt::w0_words(f, per_numel);
    let w1 = if matches!(f, fmt::Q8_0 | fmt::MXFP4) {
        fmt::w1_words(f, per_numel)
    } else {
        0
    };
    (w0 + w1) * 4
}

/// Adaptive VRAM reserve (in bytes) scaled to total card VRAM, matching PolyStrata's
/// `low_vram_rules.hpp` so 4–12 GiB cards keep more slots for experts without starving scratch.
pub fn auto_vram_reserve(total_vram_bytes: u64) -> u64 {
    if total_vram_bytes <= (5 * GIB + 512 * MIB) {
        256 * MIB
    } else if total_vram_bytes <= (8 * GIB + 512 * MIB) {
        384 * MIB
    } else if total_vram_bytes <= (12 * GIB + 512 * MIB) {
        512 * MIB
    } else {
        640 * MIB
    }
}

/// Result of planning which dense layers and whether `lm_head` stay resident in VRAM vs
/// stream from disk on demand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseResidencyPlan {
    /// Layers `0..resident_layers` stay permanently in VRAM; `resident_layers..n_layers` stream.
    pub resident_layers: usize,
    /// `true` when `lm_head` fits permanently in VRAM; `false` streams `lm_head` in row chunks.
    pub lm_head_resident: bool,
    /// Total GPU bytes consumed by resident dense weights + resident `lm_head` (plus one
    /// streaming layer scratch allowance if any layer streams).
    pub resident_bytes: usize,
}

/// Plan dense-layer and `lm_head` residency within `vram_for_dense` bytes.
///
/// - When `explicit_gpu_layers` is `Some(k)`, at most `k` layers stay resident (clamped to
///   `layer_bytes.len()`).
/// - When any layer streams, reserves 1 layer's max GPU footprint as transient streaming scratch
///   so streamed uploads never OOM.
/// - `lm_head` stays resident only if it fits alongside all resident layers (or when
///   `stream_lm_head` is not forced); otherwise it streams in <=64 MiB row chunks.
pub fn plan_dense_residency(
    vram_for_dense: usize,
    layer_bytes: &[usize],
    lm_head_bytes: usize,
    explicit_gpu_layers: Option<usize>,
    force_stream_lm_head: bool,
) -> DenseResidencyPlan {
    let n_layers = layer_bytes.len();
    let cap_layers = explicit_gpu_layers.map_or(n_layers, |k| k.min(n_layers));
    let all_layers_sum: usize = layer_bytes.iter().sum();

    // Fast path: everything fits and no explicit cap/stream override was requested.
    if cap_layers == n_layers
        && !force_stream_lm_head
        && all_layers_sum.saturating_add(lm_head_bytes) <= vram_for_dense
    {
        return DenseResidencyPlan {
            resident_layers: n_layers,
            lm_head_resident: true,
            resident_bytes: all_layers_sum + lm_head_bytes,
        };
    }

    // Streaming path: reserve room for at least one transient streamed layer (if any layer streams)
    // and one <=64 MiB lm_head chunk if lm_head streams.
    let max_layer = layer_bytes.iter().copied().max().unwrap_or(0);
    let lm_chunk_reserve: usize = (64 * MIB) as usize;

    // First try keeping lm_head resident if not forced to stream and it leaves room for streaming.
    let try_plan = |keep_lm: bool| -> DenseResidencyPlan {
        let lm_cost = if keep_lm {
            lm_head_bytes
        } else {
            lm_chunk_reserve.min(lm_head_bytes)
        };
        let mut budget = vram_for_dense.saturating_sub(lm_cost);
        // Reserve one transient layer slot unless all layers will fit resident.
        let need_stream_scratch =
            cap_layers < n_layers || all_layers_sum > budget;
        if need_stream_scratch {
            budget = budget.saturating_sub(max_layer);
        }
        let mut used = 0usize;
        let mut count = 0usize;
        for &lb in layer_bytes.iter().take(cap_layers) {
            if used.saturating_add(lb) <= budget {
                used += lb;
                count += 1;
            } else {
                break;
            }
        }
        let transient = if count < n_layers { max_layer } else { 0 };
        DenseResidencyPlan {
            resident_layers: count,
            lm_head_resident: keep_lm,
            resident_bytes: used + lm_cost + transient,
        }
    };

    if force_stream_lm_head {
        return try_plan(false);
    }
    let with_lm = try_plan(true);
    let without_lm = try_plan(false);
    // Keep lm_head resident only if it fits cleanly AND doesn't force streaming when all layers
    // would otherwise stay resident (or if it fits with >=1 resident layer or 0 layers fit either way).
    if lm_head_bytes <= vram_for_dense.saturating_sub(max_layer)
        && (with_lm.resident_layers == without_lm.resident_layers
            || with_lm.resident_layers * 4 >= n_layers * 3)
    {
        with_lm
    } else {
        without_lm
    }
}

/// Choose per-layer VRAM expert slots. Unlike legacy `clamp(topk, n_experts)`, this permits
/// `0` slots when VRAM can only fit the dense trunk and KV cache.
pub fn choose_expert_slots(
    avail_vram: usize,
    per_slot_all_layers: usize,
    n_experts: usize,
    explicit: Option<usize>,
) -> usize {
    if n_experts == 0 {
        return 0;
    }
    match explicit {
        Some(s) => s.min(n_experts),
        None => {
            if per_slot_all_layers == 0 {
                return 0;
            }
            (avail_vram / per_slot_all_layers).min(n_experts)
        }
    }
}

/// Adaptive VRAM expert-cache replacement policy (exponential decay + low-VRAM anti-thrashing).
#[derive(Clone, Copy, Debug)]
pub struct AdaptPolicy {
    /// Multiply all per-expert frequencies by `decay` every `decay_every` token lookups.
    pub decay: f32,
    pub decay_every: u64,
    /// Minimum decayed frequency before a missed expert is eligible for promotion.
    pub min_promo_freq: f32,
    /// Candidate must beat victim by `candidate >= victim * ratio + bonus`.
    pub hysteresis_ratio: f32,
    pub hysteresis_bonus: f32,
    /// Number of hottest resident slots protected from eviction on tiny caches (< 25% resident).
    pub pin_top_slots: usize,
}

impl AdaptPolicy {
    pub fn for_residency(slots: usize, n_experts: usize) -> Self {
        if slots == 0 || n_experts == 0 {
            return Self {
                decay: 0.85,
                decay_every: 16,
                min_promo_freq: f32::INFINITY,
                hysteresis_ratio: 2.0,
                hysteresis_bonus: 8.0,
                pin_top_slots: 0,
            };
        }
        // Tiny-cache (< 25% of routed experts) anti-thrashing: dampen swaps and protect the
        // Zipf-head quartile so a small VRAM cache does not thrash PCIe every few tokens.
        if slots * 4 < n_experts {
            Self {
                decay: 0.90,
                decay_every: 24,
                min_promo_freq: 3.0,
                hysteresis_ratio: 2.5,
                hysteresis_bonus: 4.0,
                pin_top_slots: (slots / 4).max(1).min(slots.saturating_sub(1)),
            }
        } else {
            Self {
                decay: 0.85,
                decay_every: 16,
                min_promo_freq: 2.0,
                hysteresis_ratio: 2.0,
                hysteresis_bonus: 2.0,
                pin_top_slots: 0,
            }
        }
    }
}

/// Parse `<key>:` (e.g. `"MemAvailable"`) from `/proc/meminfo` text in bytes (`0` if absent).
pub fn parse_meminfo_bytes(meminfo: &str, key: &str) -> u64 {
    for line in meminfo.lines() {
        let Some((k, rest)) = line.split_once(':') else {
            continue;
        };
        if k.trim() != key {
            continue;
        }
        let mut parts = rest.split_whitespace();
        let Some(val) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
            continue;
        };
        return match parts.next() {
            Some("kB") => val.saturating_mul(1024),
            Some("mB") => val.saturating_mul(MIB),
            _ => val,
        };
    }
    0
}

/// Clean-page-cache reclaimable headroom under a finite cgroup v2 limit, matching PolyStrata's
/// `cgroup_available_bytes` in `expert_source.cpp`.
pub fn cgroup_available_bytes(
    limit: u64,
    current: u64,
    file: u64,
    inactive_file: u64,
    dirty: u64,
    writeback: u64,
) -> u64 {
    let mut reclaimable = file.max(inactive_file).min(current);
    reclaimable = reclaimable.saturating_sub(dirty);
    reclaimable = reclaimable.saturating_sub(writeback);
    let low_watermark = (reclaimable / 2).min(limit / 64);
    reclaimable = reclaimable.saturating_sub(low_watermark);
    let effective = current.saturating_sub(reclaimable);
    limit.saturating_sub(effective)
}

/// Detect available host RAM in bytes (Linux `/proc/meminfo` clamped by cgroup v2 limit).
pub fn host_available_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut avail = parse_meminfo_bytes(&text, "MemAvailable");
        if avail == 0 {
            avail = parse_meminfo_bytes(&text, "MemFree");
        }
        if avail == 0 {
            return None;
        }
        if let Some(cg_avail) = read_linux_cgroup_v2_available() {
            avail = avail.min(cg_avail);
        }
        Some(avail)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(target_os = "linux")]
fn read_linux_cgroup_v2_available() -> Option<u64> {
    let cg = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let rel = cg
        .lines()
        .find_map(|l| l.strip_prefix("0::"))
        .map(|s| s.trim().trim_start_matches('/'))?;
    let root = std::path::Path::new("/sys/fs/cgroup");
    let mut cur = if rel.is_empty() {
        root.to_path_buf()
    } else {
        let p = root.join(rel);
        if p.exists() { p } else { root.to_path_buf() }
    };
    let mut best: Option<u64> = None;
    loop {
        if let Ok(max_str) = std::fs::read_to_string(cur.join("memory.max")) {
            let trimmed = max_str.trim();
            if trimmed != "max"
                && let Ok(limit) = trimmed.parse::<u64>()
                && let Ok(cur_str) = std::fs::read_to_string(cur.join("memory.current"))
                && let Ok(current) = cur_str.trim().parse::<u64>()
            {
                let stat_txt = std::fs::read_to_string(cur.join("memory.stat")).unwrap_or_default();
                let stat_val = |name: &str| -> u64 {
                    stat_txt
                        .lines()
                        .find_map(|l| {
                            let mut it = l.split_whitespace();
                            (it.next()? == name)
                                .then(|| it.next()?.parse::<u64>().ok())
                                .flatten()
                        })
                        .unwrap_or(0)
                };
                let room = cgroup_available_bytes(
                    limit,
                    current,
                    stat_val("file"),
                    stat_val("inactive_file"),
                    stat_val("file_dirty"),
                    stat_val("file_writeback"),
                );
                best = Some(best.map_or(room, |b| b.min(room)));
            }
        }
        if cur == root {
            break;
        }
        if !cur.pop() {
            break;
        }
    }
    best
}

/// Decide whether to open the GGUF in pure `pread` streaming mode (no full-file `mmap`).
pub fn resolve_disk_streaming(
    mode: DiskIoMode,
    total_file_bytes: u64,
    available_ram: Option<u64>,
) -> bool {
    match mode {
        DiskIoMode::Pread => true,
        DiskIoMode::Mmap => false,
        DiskIoMode::Auto => match available_ram {
            Some(avail) => {
                // Keep 4 GiB (or 25% of RAM on <=16 GiB hosts) free for OS + KV + runtime.
                let headroom = (4 * GIB).min(avail / 4);
                total_file_bytes > avail.saturating_sub(headroom)
            }
            None => false,
        },
    }
}

/// Decide whether streamed disk reads should issue `POSIX_FADV_DONTNEED` behind themselves
/// so OS page cache does not bloat when the model exceeds available RAM.
pub fn should_drop_page_cache(
    explicit_drop: bool,
    total_file_bytes: u64,
    available_ram: Option<u64>,
) -> bool {
    if explicit_drop {
        return true;
    }
    match available_ram {
        Some(avail) => total_file_bytes.saturating_mul(5) > avail.saturating_mul(4),
        None => false,
    }
}

/// Plan the host-RAM expert cache budget in bytes.
/// - `requested = Some(0)` forces pure disk streaming (0-byte RAM cache).
/// - `requested = None` automatically budgets available RAM minus safety headroom, clamped
///   to the non-VRAM expert complement.
pub fn plan_ram_expert_budget(
    requested: Option<u64>,
    available_ram: Option<u64>,
    total_expert_bytes: u64,
    vram_expert_bytes: u64,
) -> usize {
    let complement = total_expert_bytes.saturating_sub(vram_expert_bytes);
    if complement == 0 {
        return 0;
    }
    let raw = match requested {
        Some(req) => {
            if let Some(avail) = available_ram {
                let headroom = (2 * GIB).min(avail / 4);
                req.min(avail.saturating_sub(headroom))
            } else {
                req
            }
        }
        None => match available_ram {
            Some(avail) => {
                // Leave 4 GiB headroom (or 25% on <=16 GiB hosts) for OS, runtime, and page cache.
                let headroom = (4 * GIB).min(avail / 4);
                let room = avail.saturating_sub(headroom);
                // When the whole complement easily fits with headroom, allow caching it;
                // when tight, use up to 65% of remaining room so page cache still breathes.
                if complement <= room {
                    complement
                } else {
                    (room * 65) / 100
                }
            }
            None => 0,
        },
    };
    raw.min(complement).min(usize::MAX as u64) as usize
}

/// Contiguous raw GGUF bytes of one routed expert's three matrices `(gate, up, down)`.
pub struct ExpertBlob {
    data: Vec<u8>,
    up_off: usize,
    down_off: usize,
}

impl ExpertBlob {
    /// Read one expert's `(gate, up, down)` slices from `gguf` via positional `pread`
    /// (or slice copy when mmap'd/owned).
    pub fn read_from_gguf(
        gguf: &Gguf,
        gate: &TensorInfo,
        up: &TensorInfo,
        down: &TensorInfo,
        e: usize,
        expert_bytes: [usize; 3],
        drop_page_cache: bool,
    ) -> Result<Self> {
        let [gb, ub, db] = expert_bytes;
        let total = gb + ub + db;
        let mut data = vec![0u8; total];
        let g_off = e * gb;
        let u_off = e * ub;
        let d_off = e * db;
        gguf.read_range_into(gate, g_off, &mut data[..gb])?;
        gguf.read_range_into(up, u_off, &mut data[gb..gb + ub])?;
        gguf.read_range_into(down, d_off, &mut data[gb + ub..])?;
        if drop_page_cache {
            gguf.advise_dontneed(gate, g_off, gb);
            gguf.advise_dontneed(up, u_off, ub);
            gguf.advise_dontneed(down, d_off, db);
        }
        Ok(Self {
            data,
            up_off: gb,
            down_off: gb + ub,
        })
    }

    pub fn from_parts(gate: &[u8], up: &[u8], down: &[u8]) -> Self {
        let mut data = Vec::with_capacity(gate.len() + up.len() + down.len());
        data.extend_from_slice(gate);
        let up_off = data.len();
        data.extend_from_slice(up);
        let down_off = data.len();
        data.extend_from_slice(down);
        Self {
            data,
            up_off,
            down_off,
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn gate(&self) -> &[u8] {
        &self.data[..self.up_off]
    }

    #[inline]
    pub fn up(&self) -> &[u8] {
        &self.data[self.up_off..self.down_off]
    }

    #[inline]
    pub fn down(&self) -> &[u8] {
        &self.data[self.down_off..]
    }
}

/// Zero-copy view of one expert's `(gate, up, down)` raw GGUF bytes: either borrowed straight
/// from an `mmap` mapping or owned via an `Arc<ExpertBlob>` from the RAM cache / disk read.
pub enum ExpertBytes<'a> {
    Borrowed {
        gate: &'a [u8],
        up: &'a [u8],
        down: &'a [u8],
    },
    Owned(Arc<ExpertBlob>),
}

impl<'a> ExpertBytes<'a> {
    #[inline]
    pub fn gate(&self) -> &[u8] {
        match self {
            Self::Borrowed { gate, .. } => gate,
            Self::Owned(b) => b.gate(),
        }
    }

    #[inline]
    pub fn up(&self) -> &[u8] {
        match self {
            Self::Borrowed { up, .. } => up,
            Self::Owned(b) => b.up(),
        }
    }

    #[inline]
    pub fn down(&self) -> &[u8] {
        match self {
            Self::Borrowed { down, .. } => down,
            Self::Owned(b) => b.down(),
        }
    }
}

struct CacheEntry {
    blob: Arc<ExpertBlob>,
    last_used: u64,
    /// `true` if inserted by background prefetch and not yet consumed by compute.
    prefetched: bool,
}

struct RamCacheInner {
    entries: HashMap<(usize, usize), CacheEntry>,
    used_bytes: usize,
    clock: u64,
    evictions: u64,
}

/// Thread-safe, byte-bounded host-RAM LRU cache for non-VRAM experts (Tier 1).
/// Shared across all MoE layers and safe for concurrent access from compute and I/O threads.
pub struct RamExpertCache {
    budget_bytes: usize,
    inner: Mutex<RamCacheInner>,
}

impl RamExpertCache {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            inner: Mutex::new(RamCacheInner {
                entries: HashMap::new(),
                used_bytes: 0,
                clock: 0,
                evictions: 0,
            }),
        }
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.inner.lock().unwrap().used_bytes
    }

    pub fn len(&self) -> usize {
        self.inner.lock().unwrap().entries.len()
    }

    pub fn evictions(&self) -> u64 {
        self.inner.lock().unwrap().evictions
    }

    pub fn contains(&self, layer: usize, expert: usize) -> bool {
        if self.budget_bytes == 0 {
            return false;
        }
        self.inner.lock().unwrap().entries.contains_key(&(layer, expert))
    }

    /// Look up `(layer, expert)` in RAM cache. Returns `(blob, was_prefetch_hit)` on hit.
    pub fn get(&self, layer: usize, expert: usize) -> Option<(Arc<ExpertBlob>, bool)> {
        if self.budget_bytes == 0 {
            return None;
        }
        let mut g = self.inner.lock().unwrap();
        g.clock += 1;
        let now = g.clock;
        let entry = g.entries.get_mut(&(layer, expert))?;
        entry.last_used = now;
        let was_pf = entry.prefetched;
        entry.prefetched = false;
        Some((Arc::clone(&entry.blob), was_pf))
    }

    /// Insert `blob` into the RAM cache, evicting LRU entries as needed to stay within
    /// `budget_bytes`. Returns `false` if `budget_bytes == 0` or `blob` exceeds the budget.
    pub fn insert(&self, layer: usize, expert: usize, blob: Arc<ExpertBlob>, prefetched: bool) -> bool {
        let size = blob.byte_len();
        if self.budget_bytes == 0 || size > self.budget_bytes {
            return false;
        }
        let mut g = self.inner.lock().unwrap();
        g.clock += 1;
        let now = g.clock;
        if let Some(existing) = g.entries.get_mut(&(layer, expert)) {
            existing.last_used = now;
            return true;
        }
        while g.used_bytes + size > self.budget_bytes {
            let victim = g
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(&k, _)| k);
            let Some(vk) = victim else {
                break;
            };
            if let Some(removed) = g.entries.remove(&vk) {
                g.used_bytes = g.used_bytes.saturating_sub(removed.blob.byte_len());
                g.evictions += 1;
            }
        }
        g.used_bytes += size;
        g.entries.insert(
            (layer, expert),
            CacheEntry {
                blob,
                last_used: now,
                prefetched,
            },
        );
        true
    }

    /// Fetch `(layer, expert)` from the RAM cache, or stream from `gguf` on miss (caching
    /// into RAM when `budget_bytes > 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_read<'a>(
        &self,
        gguf: &'a Gguf,
        layer: usize,
        expert: usize,
        gate: &TensorInfo,
        up: &TensorInfo,
        down: &TensorInfo,
        expert_bytes: [usize; 3],
        drop_page_cache: bool,
    ) -> Result<(ExpertBytes<'a>, TierSource, usize)> {
        if let Some((blob, was_pf)) = self.get(layer, expert) {
            let src = if was_pf {
                TierSource::Prefetch
            } else {
                TierSource::Ram
            };
            return Ok((ExpertBytes::Owned(blob), src, 0));
        }
        // Fast zero-copy path when mmap'd with no RAM cache and no page-cache drop requested.
        if self.budget_bytes == 0
            && !drop_page_cache
            && let (Some(gs), Some(us), Some(ds)) = (
                gguf.bytes_slice(gate),
                gguf.bytes_slice(up),
                gguf.bytes_slice(down),
            )
        {
            let [gb, ub, db] = expert_bytes;
            return Ok((
                ExpertBytes::Borrowed {
                    gate: &gs[expert * gb..(expert + 1) * gb],
                    up: &us[expert * ub..(expert + 1) * ub],
                    down: &ds[expert * db..(expert + 1) * db],
                },
                TierSource::Disk,
                gb + ub + db,
            ));
        }
        let blob = Arc::new(ExpertBlob::read_from_gguf(
            gguf,
            gate,
            up,
            down,
            expert,
            expert_bytes,
            drop_page_cache,
        )?);
        let read_bytes = blob.byte_len();
        self.insert(layer, expert, Arc::clone(&blob), false);
        Ok((ExpertBytes::Owned(blob), TierSource::Disk, read_bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meminfo_and_cgroup_parsing() {
        let sample = "\
MemTotal:       32768000 kB
MemFree:         2048000 kB
MemAvailable:   24576000 kB
Buffers:          512000 kB
";
        assert_eq!(parse_meminfo_bytes(sample, "MemAvailable"), 24_576_000 * 1024);
        assert_eq!(parse_meminfo_bytes(sample, "MemFree"), 2_048_000 * 1024);
        assert_eq!(parse_meminfo_bytes(sample, "MissingKey"), 0);

        // 16 GiB cgroup limit, 12 GiB current, 8 GiB clean file cache -> ~11.75 GiB available.
        let limit = 16 * GIB;
        let avail = cgroup_available_bytes(limit, 12 * GIB, 8 * GIB, 4 * GIB, 0, 0);
        assert!(avail > 11 * GIB && avail <= 12 * GIB, "avail={avail}");

        // Dirty/writeback pages are not reclaimable.
        let avail_dirty = cgroup_available_bytes(limit, 12 * GIB, 8 * GIB, 4 * GIB, 8 * GIB, 0);
        assert_eq!(avail_dirty, 4 * GIB);
    }

    #[test]
    fn low_vram_rules_allow_zero_slots_and_scale_reserve() {
        assert_eq!(auto_vram_reserve(4 * GIB), 256 * MIB);
        assert_eq!(auto_vram_reserve(8 * GIB), 384 * MIB);
        assert_eq!(auto_vram_reserve(12 * GIB), 512 * MIB);
        assert_eq!(auto_vram_reserve(24 * GIB), 640 * MIB);

        // Tight VRAM lands cleanly on 0 slots instead of forcing topk slots and OOMing.
        assert_eq!(choose_expert_slots(100 * MIB as usize, 200 * MIB as usize, 256, None), 0);
        assert_eq!(choose_expert_slots(100 * MIB as usize, 200 * MIB as usize, 256, Some(0)), 0);
        assert_eq!(choose_expert_slots(1000, 100, 256, None), 10);
        assert_eq!(choose_expert_slots(1000, 100, 256, Some(300)), 256);

        // Tiny cache (< 25% resident) enables anti-thrashing pin protection.
        let tiny = AdaptPolicy::for_residency(16, 256);
        assert!(tiny.pin_top_slots >= 4);
        assert!(tiny.hysteresis_ratio > 2.0);

        let large = AdaptPolicy::for_residency(128, 256);
        assert_eq!(large.pin_top_slots, 0);
    }

    #[test]
    fn disk_streaming_and_ram_budget_decisions() {
        // 35 GiB model on 28 GiB available RAM -> auto selects pread + page-cache drop.
        assert!(resolve_disk_streaming(DiskIoMode::Auto, 35 * GIB, Some(28 * GIB)));
        assert!(should_drop_page_cache(false, 35 * GIB, Some(28 * GIB)));

        // 6 GiB model on 28 GiB available RAM -> auto keeps mmap, no drop.
        assert!(!resolve_disk_streaming(DiskIoMode::Auto, 6 * GIB, Some(28 * GIB)));
        assert!(!should_drop_page_cache(false, 6 * GIB, Some(28 * GIB)));

        // Explicit overrides always win.
        assert!(resolve_disk_streaming(DiskIoMode::Pread, 1 * GIB, Some(64 * GIB)));
        assert!(!resolve_disk_streaming(DiskIoMode::Mmap, 100 * GIB, Some(16 * GIB)));

        // RAM budget leaves headroom and respects explicit 0.
        assert_eq!(plan_ram_expert_budget(Some(0), Some(32 * GIB), 30 * GIB, 2 * GIB), 0);
        let auto = plan_ram_expert_budget(None, Some(32 * GIB), 40 * GIB, 4 * GIB);
        assert!(auto > 0 && auto <= (28 * GIB) as usize);
    }

    #[test]
    fn ram_expert_cache_lru_and_prefetch_accounting() {
        let cache = RamExpertCache::new(60);
        let b0 = Arc::new(ExpertBlob::from_parts(&[1; 10], &[2; 10], &[3; 10])); // 30 bytes
        let b1 = Arc::new(ExpertBlob::from_parts(&[4; 10], &[5; 10], &[6; 10])); // 30 bytes
        let b2 = Arc::new(ExpertBlob::from_parts(&[7; 10], &[8; 10], &[9; 10])); // 30 bytes

        assert!(cache.insert(0, 0, b0, true));
        assert!(cache.insert(0, 1, b1, false));
        assert_eq!(cache.used_bytes(), 60);

        // Touch (0, 0) so (0, 1) becomes LRU; first hit reports prefetched=true, second=false.
        let (hit, was_pf) = cache.get(0, 0).unwrap();
        assert!(was_pf);
        assert_eq!(hit.gate(), &[1; 10]);
        assert_eq!(hit.up(), &[2; 10]);
        assert_eq!(hit.down(), &[3; 10]);
        assert!(!cache.get(0, 0).unwrap().1);

        // Inserting (0, 2) must evict LRU (0, 1), keeping (0, 0).
        assert!(cache.insert(0, 2, b2, false));
        assert_eq!(cache.evictions(), 1);
        assert!(cache.contains(0, 0));
        assert!(!cache.contains(0, 1));
        assert!(cache.contains(0, 2));
        assert_eq!(cache.used_bytes(), 60);
    }

    #[test]
    fn gpu_tensor_bytes_accounts_for_f32_expansion() {
        // IQ4_NL expands to F32 on GPU (4 bytes/elem), much larger than ~0.56 bytes/elem on disk.
        assert_eq!(gpu_tensor_bytes(GgmlType::Iq4Nl, 1024), 1024 * 4 + 4);
        // MXFP4 stays compact on GPU (4 words w0 + 1/4 word w1 per 32 elems).
        let mxfp4 = gpu_tensor_bytes(GgmlType::Mxfp4, 1024);
        assert!(mxfp4 < 1024);
    }

    #[test]
    fn dense_residency_planner_streams_overflow_layers_and_lm_head() {
        // 32 layers x 1 GiB + 2 GiB lm_head = 34 GiB model on 6 GiB VRAM budget:
        let layers = vec![GIB as usize; 32];
        let plan = plan_dense_residency(6 * GIB as usize, &layers, 2 * GIB as usize, None, false);
        assert!(!plan.lm_head_resident);
        // 6 GiB - 64 MiB lm chunk - 1 GiB transient layer = ~4.9 GiB -> 4 resident layers.
        assert_eq!(plan.resident_layers, 4);
        assert!(plan.resident_bytes <= 6 * GIB as usize);

        // Model fits entirely in VRAM -> all resident, lm_head resident.
        let small = vec![100 * MIB as usize; 10];
        let full = plan_dense_residency(4 * GIB as usize, &small, 500 * MIB as usize, None, false);
        assert_eq!(full.resident_layers, 10);
        assert!(full.lm_head_resident);

        // Explicit --gpu-layers 0 streams every layer.
        let zero = plan_dense_residency(4 * GIB as usize, &small, 500 * MIB as usize, Some(0), true);
        assert_eq!(zero.resident_layers, 0);
        assert!(!zero.lm_head_resident);
    }
}

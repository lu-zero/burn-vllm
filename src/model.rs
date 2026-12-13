//! Qwen3.5 MoE (hybrid Gated-DeltaNet / gated full attention) forward pass.

/// Opt-in (`BURN_PROF=1`) per-phase device-synchronized timing of `forward`.
pub struct Prof {
    on: bool,
    t: Instant,
    acc: [f64; PROF_N],
}

const PROF_N: usize = 10;
const PROF_NAMES: [&str; PROF_N] = [
    "gdn",
    "attn",
    "ffn/route",
    "shared",
    "experts",
    "upload",
    "cpu",
    "head",
    "draft",
    "catchup",
];

impl Prof {
    fn new() -> Self {
        Self {
            on: std::env::var_os("BURN_PROF").is_some(),
            t: Instant::now(),
            acc: [0.0; PROF_N],
        }
    }

    /// Wait for the device, then charge the time since the previous tick to `cat`.
    fn tick(&mut self, gpu: &Gpu, cat: usize) {
        if self.on {
            gpu.sync();
            self.acc[cat] += self.t.elapsed().as_secs_f64();
            self.t = Instant::now();
        }
    }

    pub fn summary(&self) -> Option<String> {
        self.on.then(|| {
            let total: f64 = self.acc.iter().sum();
            let mut s = format!("profile (total {total:.2}s):");
            for (n, a) in PROF_NAMES.iter().zip(self.acc) {
                s += &format!(" {n} {a:.2}s");
            }
            s
        })
    }
}

use crate::cpu_moe::{self, CpuDecodeJob, CpuExpertJob};
use crate::gpu::{Buf, Gpu, QWeight};
use crate::kernels::{MOE_DESC, MOE_MAXM};
use crate::prefetch::{DiskPrefetcher, LayerExpertLayout, PrefetchPriority, RouterLookahead};
use crate::quant::{self, fmt};
use crate::radix::{GdnCheckpoint, KV_PAGE_SIZE, KvPool, KvQuant, KvQuantMode, RadixTree};
use crate::tier::{
    self, AdaptPolicy, ExpertBytes, RamExpertCache, TierSource, auto_vram_reserve,
    choose_expert_slots, gpu_expert_slice_bytes, gpu_tensor_bytes, host_available_ram,
    plan_dense_residency, plan_ram_expert_budget, should_drop_page_cache,
};
use anyhow::{Context, Result, bail, ensure};
use lm_loader::{Gguf, TensorInfo, TensorSession, ValidationError};
use rayon::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub use lm_loader::Qwen35Config as Config;

/// Kolibri 1.1 GGUFs report `general.architecture=kolibri1` (the converter uses
/// no distinct 1.1 arch string), but carry 1.1-only metadata. Refuse them by
/// name so a 1.1 file is never silently treated as 1.0.
pub fn reject_kolibri_1_1(g: &Gguf) -> Result<()> {
    if g.architecture()? == "kolibri1"
        && [
            "kolibri1.attention.indexer.top_k",
            "kolibri1.attention.indexer.types",
            "kolibri1.attention.kv_source_map",
            "kolibri1.attention.indexer.candidate_block_size",
            "kolibri1.attention.indexer.candidate_top_k_blocks",
            "kolibri1.leading_dense_block_count",
        ]
        .iter()
        .any(|k| g.meta.contains_key(*k))
    {
        bail!("kolibri1_1 is not supported (GGUF reports arch kolibri1; detected 1.1 marker KVs)");
    }
    Ok(())
}

enum GdnProj {
    /// Concatenated `[qkv | z | alpha | beta]` projection in a single weight matrix.
    Fused(QWeight),
    Split {
        qkv: QWeight,
        z: QWeight,
        alpha: QWeight,
        beta: QWeight,
    },
}

/// Host-side repacked 2-D quantized weight ready for transient GPU upload.
struct PackedWeight {
    fmt: u32,
    n: usize,
    k: usize,
    w0: Vec<u32>,
    w1: Vec<u32>,
}

impl PackedWeight {
    fn from_gguf(g: &Gguf, info: &TensorInfo, drop_pc: bool) -> Result<Self> {
        let raw = g.read_tensor_all(info)?;
        let p = quant::repack(info.ty, &raw);
        if drop_pc {
            g.advise_dontneed(info, 0, info.nbytes);
        }
        Ok(Self {
            fmt: p.fmt,
            k: info.dims[0] as usize,
            n: info.dims[1] as usize,
            w0: p.w0,
            w1: p.w1,
        })
    }

    fn try_concat_from_gguf(
        g: &Gguf,
        infos: &[&TensorInfo],
        drop_pc: bool,
    ) -> Result<Option<Self>> {
        let ty = infos[0].ty;
        let k = infos[0].dims[0] as usize;
        let f = quant::gpu_fmt(ty);
        if infos.iter().any(|t| t.ty != ty || t.dims[0] as usize != k) {
            return Ok(None);
        }
        let align = match f {
            fmt::Q8_0 => 2,
            fmt::MXFP4 => 4,
            _ => 1,
        };
        if infos
            .iter()
            .any(|t| ((t.dims[1] as usize * k) / 32) % align != 0)
        {
            return Ok(None);
        }
        let mut w0 = Vec::new();
        let mut w1 = Vec::new();
        let mut total_n = 0usize;
        let has_per_block_w1 = matches!(f, fmt::Q8_0 | fmt::MXFP4);
        for &t in infos {
            let raw = g.read_tensor_all(t)?;
            let p = quant::repack(t.ty, &raw);
            if drop_pc {
                g.advise_dontneed(t, 0, t.nbytes);
            }
            w0.extend_from_slice(&p.w0);
            if has_per_block_w1 {
                w1.extend_from_slice(&p.w1);
            } else if w1.is_empty() {
                w1 = p.w1;
            }
            total_n += t.dims[1] as usize;
        }
        Ok(Some(Self {
            fmt: f,
            k,
            n: total_n,
            w0,
            w1,
        }))
    }

    fn upload(self, gpu: &Gpu) -> QWeight {
        QWeight {
            fmt: self.fmt,
            n: self.n,
            k: self.k,
            w0: gpu.upload_u32(&self.w0),
            w1: gpu.upload_u32(&self.w1),
        }
    }
}

enum GdnWeights {
    Resident {
        proj: GdnProj,
        out: QWeight,
    },
    Streamed {
        qkv: TensorInfo,
        z: TensorInfo,
        alpha: TensorInfo,
        beta: TensorInfo,
        out: TensorInfo,
    },
}

struct GdnW {
    w: GdnWeights,
    conv_w: Buf,
    ssm_a: Buf,
    dt_bias: Buf,
    norm: Buf,
}

enum AttnProj {
    /// Concatenated `[q | k | v]` projection in a single weight matrix.
    Fused(QWeight),
    Split {
        q: QWeight,
        k: QWeight,
        v: QWeight,
    },
}

enum AttnWeights {
    Resident {
        proj: AttnProj,
        o: QWeight,
    },
    Streamed {
        q: TensorInfo,
        k: TensorInfo,
        v: TensorInfo,
        o: TensorInfo,
    },
}

struct AttnW {
    w: AttnWeights,
    q_norm: Buf,
    k_norm: Buf,
}

enum Mixer {
    Gdn(GdnW),
    Attn(AttnW),
}

enum PreparedAttnProj {
    Fused(PackedWeight),
    Split {
        q: PackedWeight,
        k: PackedWeight,
        v: PackedWeight,
    },
}

impl PreparedAttnProj {
    fn upload(self, gpu: &Gpu) -> AttnProj {
        match self {
            Self::Fused(p) => AttnProj::Fused(p.upload(gpu)),
            Self::Split { q, k, v } => AttnProj::Split {
                q: q.upload(gpu),
                k: k.upload(gpu),
                v: v.upload(gpu),
            },
        }
    }
}

enum PreparedGdnProj {
    Fused(PackedWeight),
    Split {
        qkv: PackedWeight,
        z: PackedWeight,
        alpha: PackedWeight,
        beta: PackedWeight,
    },
}

impl PreparedGdnProj {
    fn upload(self, gpu: &Gpu) -> GdnProj {
        match self {
            Self::Fused(p) => GdnProj::Fused(p.upload(gpu)),
            Self::Split {
                qkv,
                z,
                alpha,
                beta,
            } => GdnProj::Split {
                qkv: qkv.upload(gpu),
                z: z.upload(gpu),
                alpha: alpha.upload(gpu),
                beta: beta.upload(gpu),
            },
        }
    }
}

enum PreparedMixer {
    Attn {
        proj: PreparedAttnProj,
        o: PackedWeight,
    },
    Gdn {
        proj: PreparedGdnProj,
        out: PackedWeight,
    },
}

struct PreparedDense {
    gate: PackedWeight,
    up: PackedWeight,
    down: PackedWeight,
}

impl PreparedDense {
    fn upload(self, gpu: &Gpu) -> DenseW {
        DenseW {
            gate: self.gate.upload(gpu),
            up: self.up.upload(gpu),
            down: self.down.upload(gpu),
        }
    }
}

/// Spec cloned onto a background thread to stream and repack one non-resident layer while
/// the previous layer runs on the GPU.
#[derive(Clone)]
struct StreamLayerSpec {
    mixer: Option<StreamMixerSpec>,
    dense: Option<[TensorInfo; 3]>,
    shared: Option<[TensorInfo; 3]>,
}

#[derive(Clone)]
enum StreamMixerSpec {
    Attn {
        q: TensorInfo,
        k: TensorInfo,
        v: TensorInfo,
        o: TensorInfo,
    },
    Gdn {
        qkv: TensorInfo,
        z: TensorInfo,
        alpha: TensorInfo,
        beta: TensorInfo,
        out: TensorInfo,
    },
}

struct PreparedLayer {
    mixer: Option<PreparedMixer>,
    dense: Option<PreparedDense>,
    shared: Option<PreparedDense>,
}

impl StreamLayerSpec {
    fn prepare(&self, g: &Gguf, drop_pc: bool) -> Result<PreparedLayer> {
        let mixer = match &self.mixer {
            None => None,
            Some(StreamMixerSpec::Attn { q, k, v, o }) => {
                let proj = match PackedWeight::try_concat_from_gguf(g, &[q, k, v], drop_pc)? {
                    Some(p) => PreparedAttnProj::Fused(p),
                    None => PreparedAttnProj::Split {
                        q: PackedWeight::from_gguf(g, q, drop_pc)?,
                        k: PackedWeight::from_gguf(g, k, drop_pc)?,
                        v: PackedWeight::from_gguf(g, v, drop_pc)?,
                    },
                };
                Some(PreparedMixer::Attn {
                    proj,
                    o: PackedWeight::from_gguf(g, o, drop_pc)?,
                })
            }
            Some(StreamMixerSpec::Gdn {
                qkv,
                z,
                alpha,
                beta,
                out,
            }) => {
                let proj =
                    match PackedWeight::try_concat_from_gguf(g, &[qkv, z, alpha, beta], drop_pc)? {
                        Some(p) => PreparedGdnProj::Fused(p),
                        None => PreparedGdnProj::Split {
                            qkv: PackedWeight::from_gguf(g, qkv, drop_pc)?,
                            z: PackedWeight::from_gguf(g, z, drop_pc)?,
                            alpha: PackedWeight::from_gguf(g, alpha, drop_pc)?,
                            beta: PackedWeight::from_gguf(g, beta, drop_pc)?,
                        },
                    };
                Some(PreparedMixer::Gdn {
                    proj,
                    out: PackedWeight::from_gguf(g, out, drop_pc)?,
                })
            }
        };
        let dense = match &self.dense {
            None => None,
            Some([gate, up, down]) => Some(PreparedDense {
                gate: PackedWeight::from_gguf(g, gate, drop_pc)?,
                up: PackedWeight::from_gguf(g, up, drop_pc)?,
                down: PackedWeight::from_gguf(g, down, drop_pc)?,
            }),
        };
        let shared = match &self.shared {
            None => None,
            Some([gate, up, down]) => Some(PreparedDense {
                gate: PackedWeight::from_gguf(g, gate, drop_pc)?,
                up: PackedWeight::from_gguf(g, up, drop_pc)?,
                down: PackedWeight::from_gguf(g, down, drop_pc)?,
            }),
        };
        Ok(PreparedLayer {
            mixer,
            dense,
            shared,
        })
    }
}

/// One expert tensor stack ([n_experts, rows, k]) mapped to a slot pool on the device.
struct ExpertTensor {
    info: TensorInfo,
    fmt: u32,
    expert_bytes: usize,
    w0_per: usize,
    w1_per: usize,
    w0: Buf,
    w1: Buf,
}

impl ExpertTensor {
    fn new(gpu: &Gpu, info: &TensorInfo, n_experts: usize, slots: usize) -> Self {
        // Codebook formats keep one shared codebook in w1 (indexed absolutely by the
        // kernels), so w1 is not slot-pooled.
        let codebook = quant::codebook(info.ty);
        let per_numel = (info.numel() as usize) / n_experts;
        let f = quant::gpu_fmt(info.ty);
        let w0_per = fmt::w0_words(f, per_numel);
        let w1_per = if matches!(f, fmt::Q8_0 | fmt::MXFP4) {
            fmt::w1_words(f, per_numel)
        } else {
            0
        };
        let (w0, w1) = gpu.client.memory_persistent_allocation((), |_| {
            (
                gpu.alloc(w0_per * slots),
                match &codebook {
                    Some(cb) => gpu.upload_u32(cb),
                    None => gpu.alloc((w1_per * slots).max(1)),
                },
            )
        });
        Self {
            info: info.clone(),
            fmt: f,
            expert_bytes: info.nbytes / n_experts,
            w0_per,
            w1_per,
            w0,
            w1,
        }
    }

    fn arg(&self) -> (&Buf, &Buf) {
        (&self.w0, &self.w1)
    }
}

/// Lock-free tier telemetry counters updated from overlapped CPU/host threads and folded
/// into [`Stats`] on read/sync.
#[derive(Default)]
struct TierCounters {
    ram_hits: AtomicU64,
    prefetch_hits: AtomicU64,
    disk_reads: AtomicU64,
    disk_bytes: AtomicU64,
}

impl TierCounters {
    fn record(&self, src: TierSource, bytes: usize) {
        match src {
            TierSource::Ram => {
                self.ram_hits.fetch_add(1, Ordering::Relaxed);
            }
            TierSource::Prefetch => {
                self.ram_hits.fetch_add(1, Ordering::Relaxed);
                self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
            }
            TierSource::Disk => {
                self.disk_reads.fetch_add(1, Ordering::Relaxed);
                self.disk_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
            }
        }
    }

    fn flush_into(&self, stats: &mut Stats) {
        stats.ram_hits += self.ram_hits.swap(0, Ordering::Relaxed);
        stats.prefetch_hits += self.prefetch_hits.swap(0, Ordering::Relaxed);
        stats.disk_reads += self.disk_reads.swap(0, Ordering::Relaxed);
        stats.disk_bytes += self.disk_bytes.swap(0, Ordering::Relaxed);
    }
}

/// One shared transient GPU buffer set for streaming missed experts during large-batch
/// prefill without evicting hot cached decode experts (and enabling `slots == 0`).
struct StageBufSet {
    gate_w0: Buf,
    gate_w1: Buf,
    up_w0: Buf,
    up_w1: Buf,
    down_w0: Buf,
    down_w1: Buf,
}

/// Double-buffered ping-pong staging ring shared across all MoE layers for prefill.
struct PrefillStage {
    slots: usize,
    sets: [StageBufSet; 2],
}

impl PrefillStage {
    fn new(gpu: &Gpu, moes: &[MoeW], slots: usize) -> Self {
        let mut max_g0 = 1usize;
        let mut max_g1 = 1usize;
        let mut max_u0 = 1usize;
        let mut max_u1 = 1usize;
        let mut max_d0 = 1usize;
        let mut max_d1 = 1usize;
        for m in moes {
            let e = &m.experts;
            max_g0 = max_g0.max(e.gate.w0_per);
            max_g1 = max_g1.max(e.gate.w1_per);
            max_u0 = max_u0.max(e.up.w0_per);
            max_u1 = max_u1.max(e.up.w1_per);
            max_d0 = max_d0.max(e.down.w0_per);
            max_d1 = max_d1.max(e.down.w1_per);
        }
        let alloc_set = || StageBufSet {
            gate_w0: gpu.alloc(max_g0 * slots),
            gate_w1: gpu.alloc((max_g1 * slots).max(1)),
            up_w0: gpu.alloc(max_u0 * slots),
            up_w1: gpu.alloc((max_u1 * slots).max(1)),
            down_w0: gpu.alloc(max_d0 * slots),
            down_w1: gpu.alloc((max_d1 * slots).max(1)),
        };
        let sets = gpu
            .client
            .memory_persistent_allocation((), |_| [alloc_set(), alloc_set()]);
        Self { slots, sets }
    }
}

/// Expert residency for one layer: either all experts resident (slot = expert id), an
/// adaptive decayed-frequency LRU/LFU cache of `slots` experts, or `0` slots (100% CPU/streamed).
struct ExpertStore {
    gate: ExpertTensor,
    up: ExpertTensor,
    down: ExpertTensor,
    slots: usize,
    slot_of: Vec<i32>,
    expert_in: Vec<i32>,
    stamp: Vec<u64>,
    freq: Vec<f32>,
    decay_ticks: u64,
}

impl ExpertStore {
    fn resident(&self, n_experts: usize) -> bool {
        self.slots == n_experts
    }

    fn expert_bytes(&self) -> [usize; 3] {
        [
            self.gate.expert_bytes,
            self.up.expert_bytes,
            self.down.expert_bytes,
        ]
    }

    fn record_use(&mut self, e: usize, count: usize, policy: &AdaptPolicy) {
        self.freq[e] += count as f32;
        self.decay_ticks += 1;
        if policy.decay_every > 0 && self.decay_ticks >= policy.decay_every {
            self.decay_ticks = 0;
            let d = policy.decay;
            for f in &mut self.freq {
                *f *= d;
            }
        }
    }

    fn read_expert<'a>(
        &self,
        li: usize,
        e: usize,
        gguf: &'a Gguf,
        ram_cache: &RamExpertCache,
        drop_page_cache: bool,
        counters: &TierCounters,
    ) -> Result<ExpertBytes<'a>> {
        let (bytes, src, disk_b) = ram_cache.get_or_read(
            gguf,
            li,
            e,
            &self.gate.info,
            &self.up.info,
            &self.down.info,
            self.expert_bytes(),
            drop_page_cache,
        )?;
        counters.record(src, disk_b);
        Ok(bytes)
    }

    fn advise_willneed_experts(&self, g: &Gguf, count: usize) {
        if count == 0 {
            return;
        }
        g.advise_willneed(&self.gate.info, 0, count * self.gate.expert_bytes);
        g.advise_willneed(&self.up.info, 0, count * self.up.expert_bytes);
        g.advise_willneed(&self.down.info, 0, count * self.down.expert_bytes);
    }

    /// Update both directions of the residency map in one place. The previous occupant of
    /// `slot` (if any) becomes non-resident before the new expert takes it.
    fn occupy(&mut self, e: usize, slot: usize) {
        if self.expert_in[slot] >= 0 {
            self.slot_of[self.expert_in[slot] as usize] = -1;
        }
        self.expert_in[slot] = e as i32;
        self.slot_of[e] = slot as i32;
        debug_assert_eq!(self.slot_of[e], slot as i32);
        debug_assert_eq!(self.expert_in[slot], e as i32);
    }

    /// `slot_of[e] == s` and `expert_in[s] == e` must always agree; both are maintained by
    /// `occupy`, so a mismatch means some other path edited one side by hand.
    fn debug_assert_residency(&self) {
        debug_assert!((0..self.slot_of.len()).all(|e| {
            let s = self.slot_of[e];
            s < 0 || ((s as usize) < self.slots && self.expert_in[s as usize] == e as i32)
        }));
        debug_assert!((0..self.slots).all(|s| {
            let e = self.expert_in[s];
            e < 0 || ((e as usize) < self.slot_of.len() && self.slot_of[e as usize] == s as i32)
        }));
    }

    /// Load experts `(expert, slot)` into their slots: read from disk/RAM and repack in
    /// parallel on the host, then enqueue the device writes (stream-ordered with earlier
    /// kernels). Batches are bounded so the staging memory stays small.
    /// Load experts `(expert, slot)` directly from disk/mmap into VRAM without polluting
    /// the host-RAM complement cache (`RamExpertCache` is reserved for non-VRAM experts).
    fn load_many_direct(
        &mut self,
        gpu: &Gpu,
        g: &Gguf,
        drop_page_cache: bool,
        list: &[(usize, usize)],
    ) -> Result<()> {
        if list.is_empty() {
            return Ok(());
        }
        let tensors = [&self.gate, &self.up, &self.down];
        let eb = self.expert_bytes();
        for batch in list.chunks(16) {
            let packed: Result<Vec<(usize, [quant::Packed; 3])>> = batch
                .par_iter()
                .map(|&(e, slot)| {
                    if !drop_page_cache
                        && let (Some(gs), Some(us), Some(ds)) = (
                            g.bytes_slice(&self.gate.info),
                            g.bytes_slice(&self.up.info),
                            g.bytes_slice(&self.down.info),
                        )
                    {
                        return Ok((
                            slot,
                            [
                                quant::repack(self.gate.info.ty, &gs[e * eb[0]..(e + 1) * eb[0]]),
                                quant::repack(self.up.info.ty, &us[e * eb[1]..(e + 1) * eb[1]]),
                                quant::repack(self.down.info.ty, &ds[e * eb[2]..(e + 1) * eb[2]]),
                            ],
                        ));
                    }
                    let blob = tier::ExpertBlob::read_from_gguf(
                        g,
                        &self.gate.info,
                        &self.up.info,
                        &self.down.info,
                        e,
                        eb,
                        drop_page_cache,
                    )?;
                    Ok((
                        slot,
                        [
                            quant::repack(self.gate.info.ty, blob.gate()),
                            quant::repack(self.up.info.ty, blob.up()),
                            quant::repack(self.down.info.ty, blob.down()),
                        ],
                    ))
                })
                .collect();
            let packed = packed?;
            let mut writes = Vec::with_capacity(packed.len() * 6);
            for (slot, ps) in packed {
                for (ti, p) in ps.into_iter().enumerate() {
                    let t = tensors[ti];
                    writes.push((&t.w0, slot * t.w0_per, p.w0));
                    if t.w1_per > 0 {
                        writes.push((&t.w1, slot * t.w1_per, p.w1));
                    }
                }
            }
            gpu.write_many(writes);
        }
        for &(e, slot) in list {
            self.occupy(e, slot);
        }
        self.debug_assert_residency();
        Ok(())
    }

    /// Repack a single expert on the host (for overlapped promotion before enqueueing DMA).
    fn repack_one(
        &self,
        li: usize,
        g: &Gguf,
        ram_cache: &RamExpertCache,
        drop_page_cache: bool,
        counters: &TierCounters,
        e: usize,
    ) -> Result<[quant::Packed; 3]> {
        let raw = self.read_expert(li, e, g, ram_cache, drop_page_cache, counters)?;
        Ok([
            quant::repack(self.gate.info.ty, raw.gate()),
            quant::repack(self.up.info.ty, raw.up()),
            quant::repack(self.down.info.ty, raw.down()),
        ])
    }

    /// Enqueue device writes for a pre-repacked expert and update slot residency tables.
    fn commit_one(&mut self, gpu: &Gpu, e: usize, slot: usize, packed: [quant::Packed; 3]) {
        let tensors = [&self.gate, &self.up, &self.down];
        let mut writes = Vec::with_capacity(6);
        for (ti, p) in packed.into_iter().enumerate() {
            let t = tensors[ti];
            writes.push((&t.w0, slot * t.w0_per, p.w0));
            if t.w1_per > 0 {
                writes.push((&t.w1, slot * t.w1_per, p.w1));
            }
        }
        gpu.write_many(writes);
        self.occupy(e, slot);
        self.debug_assert_residency();
    }
}

/// Weights of the MTP (NextN) draft head beyond its decoder block (stored as the last
/// entry of `layers` / `moes`): the [embedding | hidden] projection and the norms.
pub struct MtpW {
    eh_proj: QWeight,
    enorm: Buf,
    hnorm: Buf,
    head_norm: Buf,
}

enum SharedMoeSlot {
    Resident(DenseW),
    Streamed([TensorInfo; 3]),
}

struct MoeW {
    /// Router [n_experts + 1, hidden] in f32; the last row is the shared-expert gate.
    router: QWeight,
    shared: SharedMoeSlot,
    experts: ExpertStore,
}

struct DenseW {
    gate: QWeight,
    up: QWeight,
    down: QWeight,
}

enum DenseSlot {
    Resident(DenseW),
    Streamed([TensorInfo; 3]),
}

enum LmHead {
    Resident(QWeight),
    Streamed(TensorInfo),
}

struct Layer {
    attn_norm: Buf,
    post_norm: Buf,
    mixer: Mixer,
}

pub struct Model {
    pub cfg: Config,
    pub gpu: Gpu,
    gguf: Arc<Gguf>,
    layers: Vec<Layer>,
    /// Per-layer routed-MoE weights (empty for dense models).
    moes: Vec<MoeW>,
    /// Per-layer dense FFN weights (empty for MoE models).
    denses: Vec<DenseSlot>,
    /// `true` when every transformer layer's dense weights reside in VRAM.
    all_dense_resident: bool,
    mtp: Option<MtpW>,
    out_norm: Buf,
    lm_head: LmHead,
    embd: TensorInfo,
    pub kv_pool: KvPool,
    pub radix: RadixTree,
    attn_idx: Vec<Option<usize>>,
    /// Bounded host-RAM expert cache (Tier 1) shared with the background disk prefetcher.
    ram_cache: Arc<RamExpertCache>,
    /// Background 2-priority disk I/O prefetcher (Tier 2 -> Tier 1 / OS page cache).
    prefetcher: DiskPrefetcher,
    /// CPU-side FP32 router weights for next-layer lookahead prediction.
    lookahead: RouterLookahead,
    /// Adaptive VRAM expert replacement policy (exponential decay + anti-thrashing).
    adapt_policy: AdaptPolicy,
    /// Shared double-buffered GPU staging ring for large-batch prefill expert streaming.
    prefill_stage: Option<PrefillStage>,
    /// Advise `POSIX_FADV_DONTNEED` after streaming disk reads so OS page cache stays bounded.
    drop_page_cache: bool,
    /// Lock-free tier counters merged into `self.stats`.
    tier_counters: TierCounters,
    /// Rows at or above which dense layers dequantize + use the tiled GEMM.
    pub gemm_min_m: usize,
    clock: u64,
    pub stats: Stats,
    pub prof: Prof,
}
/// Where a micro-batch writes its GDN rollback snapshots: token offset in the window, and
/// whether its last token's state is needed (another micro-batch follows).
#[derive(Clone, Copy)]
struct Snap {
    off: usize,
    save_last: bool,
}

/// Router output for one batch, before the host readback.
struct Routed {
    logits: Buf,
    wts: Buf,
    pack: Buf,
}

/// A multi-token MoE step between its routing sync and its combine: shared + hit experts
/// are enqueued on the GPU, `misses` still need the CPU.
struct MoeJob {
    li: usize,
    t: usize,
    logits: Buf,
    wts: Buf,
    sh: Buf,
    y: Buf,
    /// Missed experts with their (token row, routing weight) pairs.
    misses: Vec<(usize, Vec<(usize, f32)>)>,
    h2_host: Vec<f32>,
    /// [hit weights (t*topk) | CPU expert sum (t*hidden)], uploaded for the combine.
    pack: Vec<f32>,
}

#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub expert_hits: u64,
    pub expert_misses: u64,
    pub ram_hits: u64,
    pub prefetch_hits: u64,
    pub disk_reads: u64,
    pub disk_bytes: u64,
    pub promotions: u64,
    /// Host time spent repacking + enqueueing expert uploads.
    pub upload_secs: f64,
    /// Host time blocked reading routing decisions back from the device.
    pub route_sync_secs: f64,
    /// Host time computing missed experts on CPU (overlapped with GPU).
    pub cpu_secs: f64,
}

impl Stats {
    pub fn since(&self, earlier: &Stats) -> Stats {
        Stats {
            expert_hits: self.expert_hits - earlier.expert_hits,
            expert_misses: self.expert_misses - earlier.expert_misses,
            ram_hits: self.ram_hits - earlier.ram_hits,
            prefetch_hits: self.prefetch_hits - earlier.prefetch_hits,
            disk_reads: self.disk_reads - earlier.disk_reads,
            disk_bytes: self.disk_bytes - earlier.disk_bytes,
            promotions: self.promotions - earlier.promotions,
            upload_secs: self.upload_secs - earlier.upload_secs,
            route_sync_secs: self.route_sync_secs - earlier.route_sync_secs,
            cpu_secs: self.cpu_secs - earlier.cpu_secs,
        }
    }

    /// One-line summary; `None` when no host-routed expert lookups happened.
    pub fn summary(&self) -> Option<String> {
        let lookups = self.expert_hits + self.expert_misses;
        (lookups > 0).then(|| {
            let mut s = format!(
                "{} lookups, vram {:.1}%",
                lookups,
                100.0 * self.expert_hits as f64 / lookups as f64,
            );
            if self.ram_hits > 0 || self.disk_reads > 0 {
                s += &format!(
                    ", ram {} (pf {}), disk {} ({:.1} MiB)",
                    self.ram_hits,
                    self.prefetch_hits,
                    self.disk_reads,
                    self.disk_bytes as f64 / (1u64 << 20) as f64,
                );
            }
            s += &format!(
                ", cpu {:.2}s, upload {:.2}s ({} promos), routing sync {:.2}s",
                self.cpu_secs, self.upload_secs, self.promotions, self.route_sync_secs
            );
            s
        })
    }
}

pub struct LoadOptions {
    /// Expert slots per layer; `None` = fit to the VRAM budget (`0` allowed on low VRAM).
    pub expert_slots: Option<usize>,
    /// VRAM budget in bytes for weights + cache (None = device-reported total).
    pub vram_budget: Option<u64>,
    /// Cap the number of dense/trunk layers kept permanently in VRAM (`None` = auto-fit;
    /// remaining layers stream from disk on demand with overlapped background repack).
    pub gpu_layers: Option<usize>,
    /// Force chunked disk streaming of `lm_head` (<=64 MiB transient VRAM).
    pub stream_lm_head: bool,
    /// Host RAM budget in bytes for the RAM expert cache (`None` = auto from available RAM;
    /// `Some(0)` = pure disk streaming).
    pub ram_budget: Option<u64>,
    /// Drop clean OS page cache behind streamed disk reads (`None` = auto when model > RAM).
    pub drop_page_cache: Option<bool>,
    /// Background disk I/O prefetcher threads (`0` disables async prefetch & router lookahead).
    pub prefetch_threads: usize,
    /// Skip eager startup preload of VRAM expert slots (fill lazily on demand).
    pub lazy_experts: bool,
    /// KV cache storage precision (`Auto`, `F16`, or `Q8`).
    pub kv_quant: KvQuantMode,
    /// Host-RAM budget for offloaded RadixAttention KV pages (`0` disables host offload).
    pub kv_host_offload_bytes: usize,
    pub max_ctx: usize,
    /// Draft tokens per speculative step (0 = no speculative decoding); sizes the
    /// rollback snapshots reserved in VRAM.
    pub spec_k: usize,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            expert_slots: None,
            vram_budget: None,
            gpu_layers: None,
            stream_lm_head: false,
            ram_budget: None,
            drop_page_cache: None,
            prefetch_threads: 4,
            lazy_experts: false,
            kv_quant: KvQuantMode::Auto,
            kv_host_offload_bytes: 512 << 20,
            max_ctx: 8192,
            spec_k: 0,
        }
    }
}

#[derive(Default, Clone, Copy)]
pub struct FwdOpts {
    /// Logits for every input row (default: the last row only).
    pub all_rows: bool,
    /// Return the out-normed hidden state of every row.
    pub keep_hidden: bool,
    /// Save per-token GDN snapshots so a verify window can be rolled back.
    pub snap: bool,
    /// Return GPU-computed argmax token IDs instead of reading full logits back to host.
    pub greedy: bool,
}

pub struct FwdOut {
    /// `rows * vocab` logits (empty when `FwdOpts::greedy` is set).
    pub logits: Vec<f32>,
    /// `rows` argmax token IDs (populated when `FwdOpts::greedy` is set).
    pub tokens: Vec<u32>,
    /// `[t, hidden]` out-normed hidden states, when requested.
    pub hidden: Option<Buf>,
}

mod mtp;

pub struct State {
    pub pos: usize,
    pub max_ctx: usize,
    pub page_table: Vec<u32>,
    page_table_buf: Buf,
    pub tokens: Vec<u32>,
    conv: Vec<Option<Buf>>,
    ssm: Vec<Option<Buf>>,
    /// Per-GDN-layer snapshots of the recurrent / conv state after each token of a
    /// verify window but the last ([spec_k, ...]), for rollback on rejection.
    ssm_snap: Vec<Option<Buf>>,
    conv_snap: Vec<Option<Buf>>,
}

fn upload_weight(gpu: &Gpu, session: &mut TensorSession<'_>, name: &str) -> Result<QWeight> {
    let t = session.take_with_rank(name, 2)?;
    let raw = session.gguf().read_tensor_all(t)?;
    let p = quant::repack(t.ty, &raw);
    Ok(QWeight {
        fmt: p.fmt,
        k: t.dims[0] as usize,
        n: t.dims[1] as usize,
        w0: gpu.upload_u32(&p.w0),
        w1: gpu.upload_u32(&p.w1),
    })
}

/// Concatenate multiple `[n_i, k]` weights vertically into a single `[sum(n_i), k]` `QWeight`
/// when they share the same quant type, `k`, and scale-word alignment.
fn try_upload_concat_weights(
    gpu: &Gpu,
    session: &mut TensorSession<'_>,
    names: &[&str],
) -> Result<Option<QWeight>> {
    let mut infos = Vec::with_capacity(names.len());
    for &name in names {
        infos.push(session.take_with_rank(name, 2)?);
    }
    let ty = infos[0].ty;
    let k = infos[0].dims[0] as usize;
    let f = quant::gpu_fmt(ty);
    if infos.iter().any(|t| t.ty != ty || t.dims[0] as usize != k) {
        return Ok(None);
    }
    let align = match f {
        fmt::Q8_0 => 2,
        fmt::MXFP4 => 4,
        _ => 1,
    };
    if infos
        .iter()
        .any(|t| ((t.dims[1] as usize * k) / 32) % align != 0)
    {
        return Ok(None);
    }
    let mut w0 = Vec::new();
    let mut w1 = Vec::new();
    let mut total_n = 0usize;
    let has_per_block_w1 = matches!(f, fmt::Q8_0 | fmt::MXFP4);
    for t in infos {
        let raw = session.gguf().read_tensor_all(t)?;
        let p = quant::repack(t.ty, &raw);
        w0.extend_from_slice(&p.w0);
        if has_per_block_w1 {
            w1.extend_from_slice(&p.w1);
        } else if w1.is_empty() {
            w1 = p.w1;
        }
        total_n += t.dims[1] as usize;
    }
    Ok(Some(QWeight {
        fmt: f,
        k,
        n: total_n,
        w0: gpu.upload_u32(&w0),
        w1: gpu.upload_u32(&w1),
    }))
}

fn f32_tensor(session: &mut TensorSession<'_>, name: &str) -> Result<Vec<f32>> {
    Ok(session.take_f32(name)?)
}

fn upload_f32(gpu: &Gpu, session: &mut TensorSession<'_>, name: &str) -> Result<Buf> {
    Ok(gpu.upload_f32(&f32_tensor(session, name)?))
}

impl Model {
    pub fn load(gpu: Gpu, gguf: Gguf, opts: &LoadOptions) -> Result<Self> {
        reject_kolibri_1_1(&gguf)?;
        let cfg = Config::from_gguf(&gguf)?;
        ensure!(cfg.topk <= MOE_MAXM, "topk {} > {MOE_MAXM}", cfg.topk);
        let t0 = Instant::now();
        let g = &gguf;
        let blk = |i: usize, s: &str| format!("blk.{i}.{s}");

        // Size dense layers, lm_head, expert pools, and RAM/disk tiers using exact GPU-layout bytes.
        let head_name = if g.contains_tensor("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let lm_head_gpu_bytes = g
            .tensor(head_name)
            .map(|t| gpu_tensor_bytes(t.ty, t.numel() as usize))
            .unwrap_or(0);
        let mut expert_gpu_bytes_all = 0usize;
        let mut expert_raw_bytes_all = 0u64;
        let mut layer_dense_gpu_bytes = vec![0usize; cfg.n_layers];
        let mut fixed_misc_gpu_bytes = 0usize;
        let mtp_prefix = format!("blk.{}.", cfg.n_layers);
        for t in g.tensors.values() {
            let is_mtp = cfg.n_mtp > 0 && t.name.starts_with(&mtp_prefix);
            if t.name.contains("_exps.") {
                expert_raw_bytes_all += t.nbytes as u64;
                // The MTP block's experts stay in RAM/disk (CPU-computed), never on the card.
                if !is_mtp && cfg.n_experts > 0 {
                    let per_numel = (t.numel() as usize) / cfg.n_experts;
                    expert_gpu_bytes_all += gpu_expert_slice_bytes(t.ty, per_numel) * cfg.n_experts;
                }
            } else if t.name == "token_embd.weight" || t.name == "output.weight" {
                // Handled separately as `lm_head_gpu_bytes` (embeddings stay on host/disk).
            } else {
                let gb = gpu_tensor_bytes(t.ty, t.numel() as usize);
                if let Some(rest) = t.name.strip_prefix("blk.")
                    && let Some((idx_s, _)) = rest.split_once('.')
                    && let Ok(li) = idx_s.parse::<usize>()
                    && li < cfg.n_layers
                {
                    layer_dense_gpu_bytes[li] += gb;
                } else {
                    fixed_misc_gpu_bytes += gb;
                }
            }
        }
        let expert_gpu_per_slot_all_layers = if cfg.n_experts > 0 {
            expert_gpu_bytes_all / cfg.n_experts
        } else {
            0
        };
        let num_pages = opts.max_ctx.div_ceil(KV_PAGE_SIZE);
        let n_attn_layers = cfg.n_layers / cfg.full_attn_interval + cfg.n_mtp;
        let is_wgpu = gpu.client.name().starts_with("wgpu");
        let total_vram = opts
            .vram_budget
            .or(gpu.client.properties().memory.max_memory())
            .unwrap_or(8 << 30) as usize;
        // wgpu reports raw physical VRAM and allocates staging/driver buffers out of it.
        let effective_vram = if opts.vram_budget.is_none() && is_wgpu {
            (total_vram as f64 * 0.80) as usize
        } else {
            total_vram
        };
        let kv_quant =
            opts.kv_quant
                .resolve(effective_vram, n_attn_layers, num_pages, cfg.n_kv, cfg.head_dim);
        let kv_bytes =
            KvPool::bytes_for(n_attn_layers, num_pages, cfg.n_kv, cfg.head_dim, kv_quant);
        // Speculative decoding keeps per-token GDN state snapshots for rollback.
        let gdn_layers = cfg.n_layers - cfg.n_layers / cfg.full_attn_interval;
        let snap_bytes = opts.spec_k
            * gdn_layers
            * (cfg.ssm_nv * cfg.ssm_dk * cfg.ssm_dk + (cfg.conv_k - 1) * cfg.conv_dim())
            * 4;
        let scratch_reserve = auto_vram_reserve(total_vram as u64) as usize;
        let vram_for_dense = effective_vram
            .saturating_sub(kv_bytes + snap_bytes + fixed_misc_gpu_bytes + scratch_reserve);
        let dense_plan = plan_dense_residency(
            vram_for_dense,
            &layer_dense_gpu_bytes,
            lm_head_gpu_bytes,
            opts.gpu_layers,
            opts.stream_lm_head,
        );
        let resident_layers = dense_plan.resident_layers;
        let lm_head_resident = dense_plan.lm_head_resident;
        let all_dense_resident = resident_layers == cfg.n_layers;

        // Reserve room for the shared 2x8 prefill staging ring when not all experts fit.
        let stage_slots = if cfg.n_experts > 0 {
            8usize.min(cfg.n_experts)
        } else {
            0
        };
        let stage_bytes = if cfg.n_experts > 0 && cfg.n_layers > 0 {
            (expert_gpu_per_slot_all_layers / cfg.n_layers) * stage_slots * 2
        } else {
            0
        };
        let base_reserve = (dense_plan.resident_bytes as f64 * 1.03) as usize
            + kv_bytes
            + snap_bytes
            + fixed_misc_gpu_bytes
            + scratch_reserve;
        let slots = if cfg.n_experts == 0 {
            0
        } else {
            let full_avail = effective_vram.saturating_sub(base_reserve);
            let tentative = choose_expert_slots(
                full_avail,
                expert_gpu_per_slot_all_layers,
                cfg.n_experts,
                opts.expert_slots,
            );
            if tentative < cfg.n_experts && opts.expert_slots.is_none() {
                let avail_with_stage = effective_vram.saturating_sub(base_reserve + stage_bytes);
                choose_expert_slots(
                    avail_with_stage,
                    expert_gpu_per_slot_all_layers,
                    cfg.n_experts,
                    None,
                )
            } else {
                tentative
            }
        };
        let avail_ram = host_available_ram();
        let vram_expert_raw_bytes = if cfg.n_experts > 0 {
            (expert_raw_bytes_all * slots as u64) / cfg.n_experts as u64
        } else {
            0
        };
        let ram_budget = if slots < cfg.n_experts {
            plan_ram_expert_budget(
                opts.ram_budget,
                avail_ram,
                expert_raw_bytes_all,
                vram_expert_raw_bytes,
            )
        } else {
            0
        };
        let drop_page_cache = should_drop_page_cache(
            opts.drop_page_cache.unwrap_or(false),
            g.total_file_bytes(),
            avail_ram,
        );
        let drop_page_cache = opts.drop_page_cache.unwrap_or(drop_page_cache);
        if drop_page_cache || g.is_streaming() {
            g.advise_sequential();
        }
        eprintln!(
            "vram budget {:.2} GiB: dense {}/{} layers + lm_head {} ({:.2} GiB), kv {:?} {:.2} GiB, experts {}/{} slots/layer ({:.2} GiB), ram cache {:.2} GiB, io {} (drop_pc={})",
            total_vram as f64 / (1u64 << 30) as f64,
            resident_layers,
            cfg.n_layers,
            if lm_head_resident { "vram" } else { "stream" },
            dense_plan.resident_bytes as f64 / (1u64 << 30) as f64,
            kv_quant,
            kv_bytes as f64 / (1u64 << 30) as f64,
            slots,
            cfg.n_experts,
            (slots * expert_gpu_per_slot_all_layers) as f64 / (1u64 << 30) as f64,
            ram_budget as f64 / (1u64 << 30) as f64,
            if g.is_streaming() { "pread" } else { "mmap" },
            drop_page_cache,
        );

        let gpu_ref = &gpu;
        let mut session = g.session();
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut moes = Vec::new();
        let mut denses = Vec::new();
        let mut mtp = None;
        let mut cpu_routers: Vec<Vec<f32>> = Vec::new();
        let mut expert_layouts: Vec<LayerExpertLayout> = Vec::new();
        gpu.client
            .memory_persistent_allocation((), |_| -> Result<()> {
                for i in 0..cfg.n_layers + cfg.n_mtp {
                    let is_mtp = i >= cfg.n_layers;
                    let keep_resident = is_mtp || i < resident_layers;
                    let mixer = if cfg.is_full_attn(i) || is_mtp {
                        let qn = blk(i, "attn_q.weight");
                        let kn = blk(i, "attn_k.weight");
                        let vn = blk(i, "attn_v.weight");
                        let on = blk(i, "attn_output.weight");
                        let w = if keep_resident {
                            let proj = match try_upload_concat_weights(
                                gpu_ref,
                                &mut session,
                                &[&qn, &kn, &vn],
                            )? {
                                Some(fused) => AttnProj::Fused(fused),
                                None => AttnProj::Split {
                                    q: upload_weight(gpu_ref, &mut session, &qn)?,
                                    k: upload_weight(gpu_ref, &mut session, &kn)?,
                                    v: upload_weight(gpu_ref, &mut session, &vn)?,
                                },
                            };
                            AttnWeights::Resident {
                                proj,
                                o: upload_weight(gpu_ref, &mut session, &on)?,
                            }
                        } else {
                            AttnWeights::Streamed {
                                q: session.take_with_rank(&qn, 2)?.clone(),
                                k: session.take_with_rank(&kn, 2)?.clone(),
                                v: session.take_with_rank(&vn, 2)?.clone(),
                                o: session.take_with_rank(&on, 2)?.clone(),
                            }
                        };
                        Mixer::Attn(AttnW {
                            w,
                            q_norm: upload_f32(
                                gpu_ref,
                                &mut session,
                                &blk(i, "attn_q_norm.weight"),
                            )?,
                            k_norm: upload_f32(
                                gpu_ref,
                                &mut session,
                                &blk(i, "attn_k_norm.weight"),
                            )?,
                        })
                    } else {
                        let qkvn = blk(i, "attn_qkv.weight");
                        let zn = blk(i, "attn_gate.weight");
                        let an = blk(i, "ssm_alpha.weight");
                        let bn = blk(i, "ssm_beta.weight");
                        let on = blk(i, "ssm_out.weight");
                        let w = if keep_resident {
                            let proj = match try_upload_concat_weights(
                                gpu_ref,
                                &mut session,
                                &[&qkvn, &zn, &an, &bn],
                            )? {
                                Some(fused) => GdnProj::Fused(fused),
                                None => GdnProj::Split {
                                    qkv: upload_weight(gpu_ref, &mut session, &qkvn)?,
                                    z: upload_weight(gpu_ref, &mut session, &zn)?,
                                    alpha: upload_weight(gpu_ref, &mut session, &an)?,
                                    beta: upload_weight(gpu_ref, &mut session, &bn)?,
                                },
                            };
                            GdnWeights::Resident {
                                proj,
                                out: upload_weight(gpu_ref, &mut session, &on)?,
                            }
                        } else {
                            GdnWeights::Streamed {
                                qkv: session.take_with_rank(&qkvn, 2)?.clone(),
                                z: session.take_with_rank(&zn, 2)?.clone(),
                                alpha: session.take_with_rank(&an, 2)?.clone(),
                                beta: session.take_with_rank(&bn, 2)?.clone(),
                                out: session.take_with_rank(&on, 2)?.clone(),
                            }
                        };
                        Mixer::Gdn(GdnW {
                            w,
                            conv_w: upload_f32(
                                gpu_ref,
                                &mut session,
                                &blk(i, "ssm_conv1d.weight"),
                            )?,
                            ssm_a: upload_f32(gpu_ref, &mut session, &blk(i, "ssm_a"))?,
                            dt_bias: upload_f32(gpu_ref, &mut session, &blk(i, "ssm_dt.bias"))?,
                            norm: upload_f32(gpu_ref, &mut session, &blk(i, "ssm_norm.weight"))?,
                        })
                    };
                    if cfg.n_experts == 0 {
                        let gn = blk(i, "ffn_gate.weight");
                        let un = blk(i, "ffn_up.weight");
                        let dn = blk(i, "ffn_down.weight");
                        let slot = if keep_resident {
                            DenseSlot::Resident(DenseW {
                                gate: upload_weight(gpu_ref, &mut session, &gn)?,
                                up: upload_weight(gpu_ref, &mut session, &un)?,
                                down: upload_weight(gpu_ref, &mut session, &dn)?,
                            })
                        } else {
                            DenseSlot::Streamed([
                                session.take_with_rank(&gn, 2)?.clone(),
                                session.take_with_rank(&un, 2)?.clone(),
                                session.take_with_rank(&dn, 2)?.clone(),
                            ])
                        };
                        denses.push(slot);
                    } else {
                        let router_only = f32_tensor(&mut session, &blk(i, "ffn_gate_inp.weight"))?;
                        let mut router = router_only.clone();
                        router.extend(f32_tensor(
                            &mut session,
                            &blk(i, "ffn_gate_inp_shexp.weight"),
                        )?);
                        ensure!(
                            router.len() == (cfg.n_experts + 1) * cfg.hidden,
                            "router shape"
                        );
                        if !is_mtp && slots < cfg.n_experts && opts.prefetch_threads > 0 {
                            cpu_routers.push(router_only);
                        }
                        let router = QWeight {
                            fmt: fmt::F32,
                            n: cfg.n_experts + 1,
                            k: cfg.hidden,
                            w0: gpu_ref.upload_u32(bytemuck::cast_slice(&router)),
                            w1: gpu_ref.upload_u32(&[0]),
                        };
                        let gate_t = session.take_with_rank(&blk(i, "ffn_gate_exps.weight"), 3)?;
                        let up_name = blk(i, "ffn_up_exps.weight");
                        let up_t = session.take_with_rank(&up_name, 3)?;
                        let down_t = session.take_with_rank(&blk(i, "ffn_down_exps.weight"), 3)?;
                        if gate_t.ty != up_t.ty {
                            return Err(ValidationError::DtypeMismatch {
                                name: up_name,
                                expected: vec![gate_t.ty],
                                actual: up_t.ty,
                            }
                            .into());
                        }
                        let ne = cfg.n_experts;
                        let sl = if is_mtp { 0 } else { slots };
                        let gate_e = ExpertTensor::new(gpu_ref, gate_t, ne, sl);
                        let up_e = ExpertTensor::new(gpu_ref, up_t, ne, sl);
                        let down_e = ExpertTensor::new(gpu_ref, down_t, ne, sl);
                        expert_layouts.push(LayerExpertLayout {
                            expert_bytes: [
                                gate_e.expert_bytes,
                                up_e.expert_bytes,
                                down_e.expert_bytes,
                            ],
                            gate: gate_t.clone(),
                            up: up_t.clone(),
                            down: down_t.clone(),
                        });
                        let experts = ExpertStore {
                            gate: gate_e,
                            up: up_e,
                            down: down_e,
                            slots: sl,
                            slot_of: vec![-1; ne],
                            expert_in: vec![-1; sl],
                            stamp: vec![0; sl],
                            freq: vec![0.0; ne],
                            decay_ticks: 0,
                        };
                        let gsn = blk(i, "ffn_gate_shexp.weight");
                        let usn = blk(i, "ffn_up_shexp.weight");
                        let dsn = blk(i, "ffn_down_shexp.weight");
                        let shared = if keep_resident {
                            SharedMoeSlot::Resident(DenseW {
                                gate: upload_weight(gpu_ref, &mut session, &gsn)?,
                                up: upload_weight(gpu_ref, &mut session, &usn)?,
                                down: upload_weight(gpu_ref, &mut session, &dsn)?,
                            })
                        } else {
                            SharedMoeSlot::Streamed([
                                session.take_with_rank(&gsn, 2)?.clone(),
                                session.take_with_rank(&usn, 2)?.clone(),
                                session.take_with_rank(&dsn, 2)?.clone(),
                            ])
                        };
                        moes.push(MoeW {
                            router,
                            shared,
                            experts,
                        });
                    }
                    layers.push(Layer {
                        attn_norm: upload_f32(gpu_ref, &mut session, &blk(i, "attn_norm.weight"))?,
                        post_norm: upload_f32(
                            gpu_ref,
                            &mut session,
                            &blk(i, "post_attention_norm.weight"),
                        )?,
                        mixer,
                    });
                    if is_mtp {
                        mtp = Some(MtpW {
                            eh_proj: upload_weight(
                                gpu_ref,
                                &mut session,
                                &blk(i, "nextn.eh_proj.weight"),
                            )?,
                            enorm: upload_f32(
                                gpu_ref,
                                &mut session,
                                &blk(i, "nextn.enorm.weight"),
                            )?,
                            hnorm: upload_f32(
                                gpu_ref,
                                &mut session,
                                &blk(i, "nextn.hnorm.weight"),
                            )?,
                            head_norm: upload_f32(
                                gpu_ref,
                                &mut session,
                                &blk(i, "nextn.shared_head_norm.weight"),
                            )?,
                        });
                    }
                }
                Ok(())
            })?;
        let (out_norm, lm_head) =
            gpu.client
                .memory_persistent_allocation((), |_| -> Result<_> {
                    let on = upload_f32(gpu_ref, &mut session, "output_norm.weight")?;
                    let lh = if lm_head_resident {
                        LmHead::Resident(upload_weight(gpu_ref, &mut session, head_name)?)
                    } else {
                        LmHead::Streamed(session.take_with_rank(head_name, 2)?.clone())
                    };
                    Ok((on, lh))
                })?;
        let embd = session.take_with_rank("token_embd.weight", 2)?.clone();
        session.finish()?;
        let mut attn_idx = Vec::with_capacity(cfg.n_layers + cfg.n_mtp);
        let mut next_ai = 0usize;
        for i in 0..cfg.n_layers + cfg.n_mtp {
            let is_mtp = i >= cfg.n_layers;
            if cfg.is_full_attn(i) || is_mtp {
                attn_idx.push(Some(next_ai));
                next_ai += 1;
            } else {
                attn_idx.push(None);
            }
        }
        let kv_pool =
            KvPool::new_with_quant(&gpu, n_attn_layers, num_pages, cfg.n_kv, cfg.head_dim, kv_quant);
        let radix = RadixTree::with_host_offload(8, opts.kv_host_offload_bytes);
        let gguf = Arc::new(gguf);
        let ram_cache = Arc::new(RamExpertCache::new(ram_budget));
        let pf_threads = if cfg.n_experts > 0 && slots < cfg.n_experts {
            opts.prefetch_threads
        } else {
            0
        };
        let prefetcher = DiskPrefetcher::new(
            pf_threads,
            Arc::clone(&gguf),
            Arc::clone(&ram_cache),
            Arc::new(expert_layouts),
            drop_page_cache,
        );
        let lookahead = RouterLookahead::new(cpu_routers, cfg.n_experts, cfg.hidden);
        let adapt_policy = AdaptPolicy::for_residency(slots, cfg.n_experts);
        let prefill_stage = (cfg.n_experts > 0 && slots < cfg.n_experts && stage_slots > 0)
            .then(|| PrefillStage::new(&gpu, &moes, stage_slots));
        let mut model = Self {
            cfg,
            gpu,
            gguf,
            layers,
            moes,
            denses,
            all_dense_resident,
            mtp,
            out_norm,
            lm_head,
            embd,
            kv_pool,
            radix,
            attn_idx,
            ram_cache,
            prefetcher,
            lookahead,
            adapt_policy,
            prefill_stage,
            drop_page_cache,
            tier_counters: TierCounters::default(),
            // Measured crossover (`--bench`, RTX 5050): qmatmul is ~18 us per token on
            // 8192x2048 Q8_0, dequant + GEMM ~1.3 ms flat.
            gemm_min_m: 80,
            clock: 0,
            stats: Stats::default(),
            prof: Prof::new(),
        };
        // Pre-populate VRAM expert slots (skipped when `--lazy-experts` or `slots == 0`).
        if !opts.lazy_experts && slots > 0 {
            let n_moe = model.moes.len();
            for li in 0..n_moe {
                if li + 1 < n_moe {
                    let next_slots = model.moes[li + 1].experts.slots;
                    model.moes[li + 1]
                        .experts
                        .advise_willneed_experts(&model.gguf, next_slots);
                }
                let sl = model.moes[li].experts.slots;
                if sl == 0 {
                    continue;
                }
                let all: Vec<(usize, usize)> = (0..sl).map(|s| (s, s)).collect();
                model.moes[li].experts.load_many_direct(
                    &model.gpu,
                    &model.gguf,
                    model.drop_page_cache,
                    &all,
                )?;
                if (li + 1) % 4 == 0 || li + 1 == n_moe {
                    model.gpu.sync();
                }
                eprint!(
                    "\rloading experts: layer {}/{}",
                    (li + 1).min(model.cfg.n_layers),
                    model.cfg.n_layers
                );
            }
            eprintln!();
        }
        if model.drop_page_cache {
            model.gguf.advise_drop_all();
        }
        model.tier_counters.flush_into(&mut model.stats);
        eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
        Ok(model)
    }

    pub fn new_state(&self, max_ctx: usize, spec_k: usize) -> State {
        let c = &self.cfg;
        let max_pages = max_ctx.div_ceil(KV_PAGE_SIZE).max(1);
        let mut st = State {
            pos: 0,
            max_ctx,
            page_table: Vec::new(),
            page_table_buf: self.gpu.zeros(max_pages),
            tokens: Vec::new(),
            conv: vec![],
            ssm: vec![],
            ssm_snap: vec![],
            conv_snap: vec![],
        };
        for i in 0..c.n_layers {
            if c.is_full_attn(i) {
                st.conv.push(None);
                st.ssm.push(None);
                st.conv_snap.push(None);
                st.ssm_snap.push(None);
            } else {
                st.conv
                    .push(Some(self.gpu.zeros((c.conv_k - 1) * c.conv_dim())));
                st.ssm
                    .push(Some(self.gpu.zeros(c.ssm_nv * c.ssm_dk * c.ssm_dk)));
                if spec_k > 0 {
                    st.conv_snap
                        .push(Some(self.gpu.alloc(spec_k * (c.conv_k - 1) * c.conv_dim())));
                    st.ssm_snap.push(Some(
                        self.gpu.alloc(spec_k * c.ssm_nv * c.ssm_dk * c.ssm_dk),
                    ));
                } else {
                    st.conv_snap.push(None);
                    st.ssm_snap.push(None);
                }
            }
        }
        st
    }

    /// Ensure physical KV pages are allocated and synced to GPU for `target_tokens`.
    pub fn ensure_pages(&mut self, st: &mut State, target_tokens: usize) -> Result<()> {
        let need = target_tokens.div_ceil(KV_PAGE_SIZE);
        let start = st.page_table.len();
        if need <= start {
            return Ok(());
        }
        let mut added = Vec::with_capacity(need - start);
        for _ in start..need {
            let p = self
                .kv_pool
                .alloc_page_with_offload(&self.gpu, &mut self.radix)
                .context("paged KV pool exhausted")?;
            st.page_table.push(p);
            added.push(p);
        }
        self.gpu.write_at(&st.page_table_buf, start, added);
        Ok(())
    }

    /// Unpin all KV pages held by `st` (pages saved in `self.radix` remain cached until evicted).
    pub fn release_state(&mut self, st: State) {
        for p in st.page_table {
            self.kv_pool.unpin(p);
        }
    }

    fn has_gdn(&self) -> bool {
        self.cfg.n_layers > self.cfg.n_layers / self.cfg.full_attn_interval
    }

    fn save_gdn_checkpoint(&self, st: &State, last_hidden: Option<&Buf>) -> GdnCheckpoint {
        let conv = st
            .conv
            .iter()
            .map(|b| b.as_ref().map(|buf| self.gpu.read_f32(buf)))
            .collect();
        let ssm = st
            .ssm
            .iter()
            .map(|b| b.as_ref().map(|buf| self.gpu.read_f32(buf)))
            .collect();
        let last_hidden = last_hidden.map(|buf| self.gpu.read_f32(buf));
        GdnCheckpoint {
            conv,
            ssm,
            last_hidden,
        }
    }

    fn restore_gdn_checkpoint(&self, st: &State, ckpt: &GdnCheckpoint) {
        let mut writes = Vec::new();
        for (dst, src) in st.conv.iter().zip(&ckpt.conv) {
            if let (Some(d), Some(s)) = (dst, src) {
                let words: Vec<u32> = bytemuck::cast_slice::<f32, u32>(s).to_vec();
                writes.push((d, 0usize, words));
            }
        }
        for (dst, src) in st.ssm.iter().zip(&ckpt.ssm) {
            if let (Some(d), Some(s)) = (dst, src) {
                let words: Vec<u32> = bytemuck::cast_slice::<f32, u32>(s).to_vec();
                writes.push((d, 0usize, words));
            }
        }
        self.gpu.write_many(writes);
    }

    /// Cache the `KV_PAGE_SIZE`-aligned prefix of `st` in the RadixTree (without GDN
    /// checkpoint if `st.pos` is not at the checkpointed position, or with GDN checkpoint
    /// if `st.pos % KV_PAGE_SIZE == 0`).
    pub fn cache_sequence(&mut self, st: &State) {
        let aligned = (st.pos / KV_PAGE_SIZE) * KV_PAGE_SIZE;
        if aligned == 0 || st.tokens.len() < aligned {
            return;
        }
        let nblocks = aligned / KV_PAGE_SIZE;
        let ckpt = (st.pos == aligned).then(|| Arc::new(self.save_gdn_checkpoint(st, None)));
        self.radix.insert_prefix(
            &st.tokens[..aligned],
            &st.page_table[..nblocks],
            ckpt,
            &mut self.kv_pool,
        );
    }

    /// Prefill `prompt` using RadixAttention prefix matching + chunked prefill.
    /// Returns `(last_token_logits, matched_prefix_tokens)`.
    pub fn prefill_radix(
        &mut self,
        prompt: &[u32],
        chunk: usize,
        st: &mut State,
    ) -> Result<(Vec<f32>, usize)> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let require_gdn = self.has_gdn();
        let m = self.radix.match_prefix_with_restore(
            prompt,
            &mut self.kv_pool,
            &self.gpu,
            require_gdn,
            true,
        );
        let matched = m.matched_tokens;
        if matched > 0 {
            st.page_table.extend_from_slice(&m.pages);
            self.gpu.write_at(&st.page_table_buf, 0, m.pages);
            if let Some(ckpt) = &m.gdn_ckpt {
                self.restore_gdn_checkpoint(st, ckpt);
            }
            st.pos = matched;
            st.tokens.extend_from_slice(&prompt[..matched]);
        }
        let aligned_end = ((prompt.len() - 1) / KV_PAGE_SIZE) * KV_PAGE_SIZE;
        let step = (chunk / KV_PAGE_SIZE).max(1) * KV_PAGE_SIZE;
        let mut logits = Vec::new();
        if matched == 0 && aligned_end > KV_PAGE_SIZE {
            logits = self.forward(&prompt[..KV_PAGE_SIZE], st)?;
            let ckpt = Arc::new(self.save_gdn_checkpoint(st, None));
            self.radix.insert_prefix(
                &prompt[..KV_PAGE_SIZE],
                &st.page_table[..1],
                Some(ckpt),
                &mut self.kv_pool,
            );
        }
        let start_pos = st.pos;
        if start_pos < aligned_end {
            for ch in prompt[start_pos..aligned_end].chunks(step) {
                logits = self.forward(ch, st)?;
                let cur_end = st.pos;
                let ckpt = Arc::new(self.save_gdn_checkpoint(st, None));
                let nblocks = cur_end / KV_PAGE_SIZE;
                self.radix.insert_prefix(
                    &prompt[..cur_end],
                    &st.page_table[..nblocks],
                    Some(ckpt),
                    &mut self.kv_pool,
                );
            }
        }
        let tail_start = matched.max(aligned_end);
        for ch in prompt[tail_start..].chunks(chunk.max(1)) {
            logits = self.forward(ch, st)?;
        }
        Ok((logits, matched))
    }

    fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.cfg.hidden;
        let row_bytes = self
            .embd
            .ty
            .row_bytes(h)
            .expect("validated embedding row width");
        let mut x = vec![0f32; tokens.len() * h];
        if let Some(all) = self.gguf.bytes_slice(&self.embd) {
            for (i, &t) in tokens.iter().enumerate() {
                let src = &all[t as usize * row_bytes..(t as usize + 1) * row_bytes];
                quant::dequant(self.embd.ty, src, &mut x[i * h..(i + 1) * h])
                    .expect("validated embedding row");
            }
        } else {
            let mut row_buf = vec![0u8; row_bytes];
            for (i, &t) in tokens.iter().enumerate() {
                self.gguf
                    .read_range_into(&self.embd, t as usize * row_bytes, &mut row_buf)
                    .expect("read embedding row from disk");
                quant::dequant(self.embd.ty, &row_buf, &mut x[i * h..(i + 1) * h])
                    .expect("validated embedding row");
            }
        }
        x
    }

    /// Run `tokens` through the model, appending to `state`; returns last-token logits.
    pub fn forward(&mut self, tokens: &[u32], st: &mut State) -> Result<Vec<f32>> {
        Ok(self.forward_ext(tokens, st, FwdOpts::default())?.logits)
    }

    /// Run `tokens` through the model, appending to `state`; returns last-token argmax.
    pub fn forward_greedy(&mut self, tokens: &[u32], st: &mut State) -> Result<u32> {
        let out = self.forward_ext(
            tokens,
            st,
            FwdOpts {
                greedy: true,
                ..Default::default()
            },
        )?;
        Ok(out.tokens[0])
    }

    /// [`Self::forward`] with optional all-row logits, the normed hidden states of every
    /// row (the MTP head's input) and GDN rollback snapshots.
    pub fn forward_ext(&mut self, tokens: &[u32], st: &mut State, opts: FwdOpts) -> Result<FwdOut> {
        let t = tokens.len();
        ensure!(t > 0, "empty input");
        if st.pos + t > st.max_ctx {
            bail!("context overflow: {} + {} > {}", st.pos, t, st.max_ctx);
        }
        self.ensure_pages(st, st.pos + t)?;
        st.tokens.extend_from_slice(tokens);
        let c = self.cfg.clone();
        let gm = self.gemm_min_m;
        self.prefetcher.new_epoch();
        let x = self.gpu.upload_f32(&self.embed(tokens));
        let pipelined = self.all_dense_resident
            && c.n_experts > 0
            && (2..=64).contains(&t)
            && std::env::var_os("BURN_NO_PIPE").is_none();
        let mut pending_promo: Option<(usize, usize, usize)> = None;
        if pipelined {
            self.layers_pipelined(&x, t, st, opts.snap, &mut pending_promo)?;
        } else {
            let snap = opts.snap.then_some(Snap {
                off: 0,
                save_last: false,
            });
            let mut next_prep: Option<std::thread::JoinHandle<Result<PreparedLayer>>> =
                self.spawn_layer_prep(0);
            for li in 0..c.n_layers {
                let prepared = next_prep
                    .take()
                    .map(|h| h.join().expect("layer stream prep thread"))
                    .transpose()?;
                // Kick off disk read + repack for layer `li + 1` in the background while
                // the GPU executes layer `li`.
                if li + 1 < c.n_layers {
                    next_prep = self.spawn_layer_prep(li + 1);
                }
                let (prep_mixer, prep_dense, prep_shared) = match prepared {
                    Some(p) => (p.mixer, p.dense, p.shared),
                    None => (None, None, None),
                };
                self.mix_with(li, &x, t, st.pos, st, snap, prep_mixer);
                self.prof.tick(
                    &self.gpu,
                    if matches!(self.layers[li].mixer, Mixer::Gdn(_)) {
                        0
                    } else {
                        1
                    },
                );
                let h2 = self
                    .gpu
                    .rmsnorm(&x, &self.layers[li].post_norm, t, c.hidden, c.eps);
                if self.cfg.n_experts == 0 {
                    match &self.denses[li] {
                        DenseSlot::Resident(d) => {
                            let a = self.gpu.linear_swiglu(&d.gate, &d.up, &h2, t, gm);
                            self.gpu.linear_acc(&d.down, &a, t, &x, gm);
                        }
                        DenseSlot::Streamed(_) => {
                            let d = prep_dense
                                .expect("prepared dense layer")
                                .upload(&self.gpu);
                            let a = self.gpu.linear_swiglu(&d.gate, &d.up, &h2, t, gm);
                            self.gpu.linear_acc(&d.down, &a, t, &x, gm);
                        }
                    }
                } else {
                    let streamed_sh = prep_shared.map(|p| p.upload(&self.gpu));
                    self.moe_with(li, &h2, &x, t, &mut pending_promo, streamed_sh.as_ref())?;
                }
                if next_prep.is_some() {
                    self.gpu.flush();
                }
                self.prof.tick(&self.gpu, 2);
            }
        }
        st.pos += t;
        let hidden = c.hidden;
        let xn_all = (opts.all_rows || opts.keep_hidden)
            .then(|| self.gpu.rmsnorm(&x, &self.out_norm, t, hidden, c.eps));
        let (xn, rows) = match (&xn_all, opts.all_rows) {
            (Some(a), true) => (a.clone(), t),
            (Some(a), false) => (
                Buf {
                    h: a.h.clone().offset_start(((t - 1) * hidden * 4) as u64),
                    len: hidden,
                },
                1,
            ),
            (None, _) => {
                let last = Buf {
                    h: x.h.clone().offset_start(((t - 1) * hidden * 4) as u64),
                    len: hidden,
                };
                (self.gpu.rmsnorm(&last, &self.out_norm, 1, hidden, c.eps), 1)
            }
        };
        let (logits_out, tokens_out) =
            self.project_lm_head(&xn, rows, opts.greedy, &mut pending_promo)?;
        self.tier_counters.flush_into(&mut self.stats);
        self.prof.tick(&self.gpu, 7);
        Ok(FwdOut {
            logits: logits_out,
            tokens: tokens_out,
            hidden: xn_all,
        })
    }

    /// Build a [`StreamLayerSpec`] if layer `li` has any disk-streamed dense weights,
    /// and spawn a background thread to read + repack them while the GPU runs `li - 1`.
    fn spawn_layer_prep(&self, li: usize) -> Option<std::thread::JoinHandle<Result<PreparedLayer>>> {
        let mixer = match &self.layers[li].mixer {
            Mixer::Attn(AttnW {
                w: AttnWeights::Streamed { q, k, v, o },
                ..
            }) => Some(StreamMixerSpec::Attn {
                q: q.clone(),
                k: k.clone(),
                v: v.clone(),
                o: o.clone(),
            }),
            Mixer::Gdn(GdnW {
                w:
                    GdnWeights::Streamed {
                        qkv,
                        z,
                        alpha,
                        beta,
                        out,
                    },
                ..
            }) => Some(StreamMixerSpec::Gdn {
                qkv: qkv.clone(),
                z: z.clone(),
                alpha: alpha.clone(),
                beta: beta.clone(),
                out: out.clone(),
            }),
            _ => None,
        };
        let dense = if self.cfg.n_experts == 0 {
            match &self.denses[li] {
                DenseSlot::Streamed(s) => Some(s.clone()),
                DenseSlot::Resident(_) => None,
            }
        } else {
            None
        };
        let shared = if self.cfg.n_experts > 0 {
            match &self.moes[li].shared {
                SharedMoeSlot::Streamed(s) => Some(s.clone()),
                SharedMoeSlot::Resident(_) => None,
            }
        } else {
            None
        };
        if mixer.is_none() && dense.is_none() && shared.is_none() {
            return None;
        }
        let spec = StreamLayerSpec {
            mixer,
            dense,
            shared,
        };
        let gguf = Arc::clone(&self.gguf);
        let drop_pc = self.drop_page_cache;
        Some(std::thread::spawn(move || spec.prepare(&gguf, drop_pc)))
    }

    /// Project `xn` (`[rows, hidden]`) through `lm_head` (either resident on GPU or streamed
    /// from disk in <=64 MiB vocabulary row chunks), returning `(logits, greedy_tokens)`.
    fn project_lm_head(
        &mut self,
        xn: &Buf,
        rows: usize,
        greedy: bool,
        pending_promo: &mut Option<(usize, usize, usize)>,
    ) -> Result<(Vec<f32>, Vec<u32>)> {
        let vocab = self.cfg.vocab;
        match &self.lm_head {
            LmHead::Resident(w) => {
                let logits = self.gpu.alloc(rows * vocab);
                self.gpu.qmatmul(w, xn, rows, &logits, false);
                // Overlap any final-layer promotion repack with the ~2 ms lm_head matmul.
                if let Some((prev_li, prev_e, prev_slot)) = pending_promo.take() {
                    self.gpu.flush();
                    let tl = Instant::now();
                    let packed = self.moes[prev_li].experts.repack_one(
                        prev_li,
                        &self.gguf,
                        &self.ram_cache,
                        self.drop_page_cache,
                        &self.tier_counters,
                        prev_e,
                    )?;
                    self.moes[prev_li]
                        .experts
                        .commit_one(&self.gpu, prev_e, prev_slot, packed);
                    self.moes[prev_li].experts.stamp[prev_slot] = self.clock;
                    self.stats.upload_secs += tl.elapsed().as_secs_f64();
                    self.stats.promotions += 1;
                }
                if greedy {
                    Ok((Vec::new(), self.gpu.argmax_rows(&logits, rows, vocab)))
                } else {
                    Ok((self.gpu.read_f32(&logits), Vec::new()))
                }
            }
            LmHead::Streamed(info) => {
                let info = info.clone();
                if let Some((prev_li, prev_e, prev_slot)) = pending_promo.take() {
                    let tl = Instant::now();
                    let packed = self.moes[prev_li].experts.repack_one(
                        prev_li,
                        &self.gguf,
                        &self.ram_cache,
                        self.drop_page_cache,
                        &self.tier_counters,
                        prev_e,
                    )?;
                    self.moes[prev_li]
                        .experts
                        .commit_one(&self.gpu, prev_e, prev_slot, packed);
                    self.moes[prev_li].experts.stamp[prev_slot] = self.clock;
                    self.stats.upload_secs += tl.elapsed().as_secs_f64();
                    self.stats.promotions += 1;
                }
                let k = info.dims[0] as usize;
                let row_bytes = info.ty.row_bytes(k)?;
                let gpu_row_bytes = gpu_tensor_bytes(info.ty, k).max(1);
                let target_chunk_bytes = 64usize << 20;
                let mut chunk_rows = (target_chunk_bytes / gpu_row_bytes).clamp(256, vocab);
                if chunk_rows < vocab {
                    chunk_rows = (chunk_rows / 256).max(1) * 256;
                }
                let mut best_val = if greedy {
                    vec![f32::NEG_INFINITY; rows]
                } else {
                    Vec::new()
                };
                let mut best_tok = if greedy { vec![0u32; rows] } else { Vec::new() };
                let mut all_logits = if greedy {
                    Vec::new()
                } else {
                    vec![0.0f32; rows * vocab]
                };
                let mut r0 = 0usize;
                while r0 < vocab {
                    let r1 = (r0 + chunk_rows).min(vocab);
                    let cn = r1 - r0;
                    let off = r0 * row_bytes;
                    let len = cn * row_bytes;
                    if r1 < vocab {
                        let next_cn = (r1 + chunk_rows).min(vocab) - r1;
                        self.gguf
                            .advise_willneed(&info, r1 * row_bytes, next_cn * row_bytes);
                    }
                    let raw = self.gguf.read_tensor_bytes(&info, off, len)?;
                    let p = quant::repack(info.ty, &raw);
                    if self.drop_page_cache {
                        self.gguf.advise_dontneed(&info, off, len);
                    }
                    let chunk_w = QWeight {
                        fmt: p.fmt,
                        n: cn,
                        k,
                        w0: self.gpu.upload_u32(&p.w0),
                        w1: self.gpu.upload_u32(&p.w1),
                    };
                    let chunk_out = self.gpu.alloc(rows * cn);
                    self.gpu.qmatmul(&chunk_w, xn, rows, &chunk_out, false);
                    let chunk_host = self.gpu.read_f32(&chunk_out);
                    if greedy {
                        for row in 0..rows {
                            let slice = &chunk_host[row * cn..(row + 1) * cn];
                            for (j, &v) in slice.iter().enumerate() {
                                if v > best_val[row] {
                                    best_val[row] = v;
                                    best_tok[row] = (r0 + j) as u32;
                                }
                            }
                        }
                    } else {
                        for row in 0..rows {
                            all_logits[row * vocab + r0..row * vocab + r1]
                                .copy_from_slice(&chunk_host[row * cn..(row + 1) * cn]);
                        }
                    }
                    r0 = r1;
                }
                Ok((all_logits, best_tok))
            }
        }
    }

    /// Project Q/K/V and run `attn_prep_paged`; returns `(q, qg_buf, qg_stride)`.
    #[allow(clippy::too_many_arguments)]
    fn attn_proj_prep(
        &self,
        proj: &AttnProj,
        q_norm: &Buf,
        k_norm: &Buf,
        h: &Buf,
        t: usize,
        ai: usize,
        pos: usize,
        st: &State,
    ) -> (Buf, Buf, usize) {
        let c = &self.cfg;
        let gm = self.gemm_min_m;
        let gpu = &self.gpu;
        let (kp, vp) = (&self.kv_pool.k_pools[ai], &self.kv_pool.v_pools[ai]);
        let (ks, vs) = (&self.kv_pool.k_scales[ai], &self.kv_pool.v_scales[ai]);
        match proj {
            AttnProj::Fused(w_qkv) => {
                let qkv = gpu.linear(w_qkv, h, t, gm);
                let qg_w = c.n_heads * 2 * c.head_dim;
                let kv_w = c.n_kv * c.head_dim;
                let stride = qg_w + 2 * kv_w;
                let q = match self.kv_pool.quant {
                    KvQuant::F16 => gpu.attn_prep_paged_strided(
                        &qkv,
                        stride,
                        &qkv,
                        stride,
                        qg_w,
                        &qkv,
                        stride,
                        qg_w + kv_w,
                        q_norm,
                        k_norm,
                        kp,
                        vp,
                        &st.page_table_buf,
                        t,
                        c.n_heads,
                        c.n_kv,
                        c.head_dim,
                        pos,
                        KV_PAGE_SIZE,
                        c.rope_dim,
                        c.rope_theta,
                        c.eps,
                    ),
                    KvQuant::Q8 => gpu.attn_prep_paged_q8_strided(
                        &qkv,
                        stride,
                        &qkv,
                        stride,
                        qg_w,
                        &qkv,
                        stride,
                        qg_w + kv_w,
                        q_norm,
                        k_norm,
                        kp,
                        vp,
                        ks,
                        vs,
                        &st.page_table_buf,
                        t,
                        c.n_heads,
                        c.n_kv,
                        c.head_dim,
                        pos,
                        KV_PAGE_SIZE,
                        c.rope_dim,
                        c.rope_theta,
                        c.eps,
                    ),
                };
                (q, qkv, stride)
            }
            AttnProj::Split {
                q: wq,
                k: wk,
                v: wv,
            } => {
                let qg = gpu.linear(wq, h, t, gm);
                let k = gpu.linear(wk, h, t, gm);
                let v = gpu.linear(wv, h, t, gm);
                let q = match self.kv_pool.quant {
                    KvQuant::F16 => gpu.attn_prep_paged(
                        &qg,
                        &k,
                        &v,
                        q_norm,
                        k_norm,
                        kp,
                        vp,
                        &st.page_table_buf,
                        t,
                        c.n_heads,
                        c.n_kv,
                        c.head_dim,
                        pos,
                        KV_PAGE_SIZE,
                        c.rope_dim,
                        c.rope_theta,
                        c.eps,
                    ),
                    KvQuant::Q8 => gpu.attn_prep_paged_q8_strided(
                        &qg,
                        c.n_heads * 2 * c.head_dim,
                        &k,
                        c.n_kv * c.head_dim,
                        0,
                        &v,
                        c.n_kv * c.head_dim,
                        0,
                        q_norm,
                        k_norm,
                        kp,
                        vp,
                        ks,
                        vs,
                        &st.page_table_buf,
                        t,
                        c.n_heads,
                        c.n_kv,
                        c.head_dim,
                        pos,
                        KV_PAGE_SIZE,
                        c.rope_dim,
                        c.rope_theta,
                        c.eps,
                    ),
                };
                (q, qg, c.n_heads * 2 * c.head_dim)
            }
        }
    }

    /// Dispatch paged causal attention using the pool's configured KV precision (`F16` or `Q8`).
    #[allow(clippy::too_many_arguments)]
    fn run_paged_attention(
        &self,
        q: &Buf,
        qg: &Buf,
        qg_stride: usize,
        ai: usize,
        t: usize,
        pos: usize,
        st: &State,
    ) -> Buf {
        let c = &self.cfg;
        let (kp, vp) = (&self.kv_pool.k_pools[ai], &self.kv_pool.v_pools[ai]);
        match self.kv_pool.quant {
            KvQuant::F16 => self.gpu.attention_paged_strided(
                q,
                qg,
                qg_stride,
                kp,
                vp,
                &st.page_table_buf,
                t,
                c.n_heads,
                c.n_kv,
                c.head_dim,
                pos,
                KV_PAGE_SIZE,
            ),
            KvQuant::Q8 => self.gpu.attention_paged_q8_strided(
                q,
                qg,
                qg_stride,
                kp,
                vp,
                &self.kv_pool.k_scales[ai],
                &self.kv_pool.v_scales[ai],
                &st.page_table_buf,
                t,
                c.n_heads,
                c.n_kv,
                c.head_dim,
                pos,
                KV_PAGE_SIZE,
            ),
        }
    }

    /// Enqueue layer `li`'s token mixer (resident path).
    fn mix(&self, li: usize, x: &Buf, t: usize, pos: usize, st: &State, snap: Option<Snap>) {
        self.mix_with(li, x, t, pos, st, snap, None);
    }

    /// Enqueue layer `li`'s token mixer for the `t` rows of `x` (absolute position `pos`),
    /// uploading `prepared` transient GPU weights when layer `li` is disk-streamed.
    #[allow(clippy::too_many_arguments)]
    fn mix_with(
        &self,
        li: usize,
        x: &Buf,
        t: usize,
        pos: usize,
        st: &State,
        snap: Option<Snap>,
        prepared: Option<PreparedMixer>,
    ) {
        let c = &self.cfg;
        let gm = self.gemm_min_m;
        let gpu = &self.gpu;
        let h = gpu.rmsnorm(x, &self.layers[li].attn_norm, t, c.hidden, c.eps);
        match &self.layers[li].mixer {
            Mixer::Gdn(w) => {
                let owned_tmp = match (&w.w, prepared) {
                    (GdnWeights::Resident { .. }, _) => None,
                    (GdnWeights::Streamed { .. }, Some(PreparedMixer::Gdn { proj, out })) => {
                        Some((proj.upload(gpu), out.upload(gpu)))
                    }
                    _ => unreachable!("missing prepared GDN weights for streamed layer"),
                };
                let (proj, out_w) = match (&w.w, &owned_tmp) {
                    (GdnWeights::Resident { proj, out }, _) => (proj, out),
                    (_, Some((proj, out))) => (proj, out),
                    _ => unreachable!(),
                };
                let ssm_sz = c.ssm_nv * c.ssm_dk * c.ssm_dk;
                let conv_sz = (c.conv_k - 1) * c.conv_dim();
                // Snapshot views starting at this micro-batch's first token.
                let view = |b: &Option<Buf>, sz: usize, s: Snap| {
                    b.as_ref().map(|b| Buf {
                        h: b.h.clone().offset_start((s.off * sz * 4) as u64),
                        len: b.len - s.off * sz,
                    })
                };
                let snaps = snap.map(|s| {
                    (
                        view(&st.conv_snap[li], conv_sz, s),
                        view(&st.ssm_snap[li], ssm_sz, s),
                    )
                });
                let (conv_snap, ssm_snap) = snaps.unwrap_or((None, None));
                let snap_cnt = snap.map_or(0, |s| if s.save_last { t } else { t - 1 });
                let state_conv = st.conv[li].as_ref().unwrap();
                let state_ssm = st.ssm[li].as_ref().unwrap();
                let o = match proj {
                    GdnProj::Fused(w_all) => {
                        let all = gpu.linear(w_all, &h, t, gm);
                        let cdim = c.conv_dim();
                        let z_dim = c.ssm_nv * c.ssm_dk;
                        let stride = cdim + z_dim + 2 * c.ssm_nv;
                        let conv = gpu.gdn_conv_strided(
                            &all,
                            &w.conv_w,
                            state_conv,
                            conv_snap.as_ref().map(|b| (b, snap_cnt)),
                            cdim,
                            stride,
                            t,
                        );
                        gpu.gdn_recurrent_strided(
                            &conv,
                            &all,
                            stride,
                            cdim + z_dim,
                            &all,
                            stride,
                            cdim + z_dim + c.ssm_nv,
                            &all,
                            stride,
                            cdim,
                            &w.ssm_a,
                            &w.dt_bias,
                            &w.norm,
                            state_ssm,
                            ssm_snap.as_ref().map(|b| (b, snap_cnt)),
                            t,
                            c.ssm_nk,
                            c.ssm_nv,
                            c.ssm_dk,
                            c.eps,
                        )
                    }
                    GdnProj::Split {
                        qkv,
                        z,
                        alpha,
                        beta,
                    } => {
                        let qkv = gpu.linear(qkv, &h, t, gm);
                        let z = gpu.linear(z, &h, t, gm);
                        let a = gpu.linear(alpha, &h, t, gm);
                        let b = gpu.linear(beta, &h, t, gm);
                        let conv = gpu.gdn_conv(
                            &qkv,
                            &w.conv_w,
                            state_conv,
                            conv_snap.as_ref().map(|b| (b, snap_cnt)),
                            c.conv_dim(),
                            t,
                        );
                        gpu.gdn_recurrent(
                            &conv,
                            &a,
                            &b,
                            &z,
                            &w.ssm_a,
                            &w.dt_bias,
                            &w.norm,
                            state_ssm,
                            ssm_snap.as_ref().map(|b| (b, snap_cnt)),
                            t,
                            c.ssm_nk,
                            c.ssm_nv,
                            c.ssm_dk,
                            c.eps,
                        )
                    }
                };
                gpu.linear_acc(out_w, &o, t, x, gm);
            }
            Mixer::Attn(w) => {
                let owned_tmp = match (&w.w, prepared) {
                    (AttnWeights::Resident { .. }, _) => None,
                    (AttnWeights::Streamed { .. }, Some(PreparedMixer::Attn { proj, o })) => {
                        Some((proj.upload(gpu), o.upload(gpu)))
                    }
                    _ => unreachable!("missing prepared Attn weights for streamed layer"),
                };
                let (proj, o_w) = match (&w.w, &owned_tmp) {
                    (AttnWeights::Resident { proj, o }, _) => (proj, o),
                    (_, Some((proj, o))) => (proj, o),
                    _ => unreachable!(),
                };
                let ai = self.attn_idx[li].expect("full-attn layer index");
                let (q, qg, qg_stride) =
                    self.attn_proj_prep(proj, &w.q_norm, &w.k_norm, &h, t, ai, pos, st);
                let o = self.run_paged_attention(&q, &qg, qg_stride, ai, t, pos, st);
                gpu.linear_acc(o_w, &o, t, x, gm);
            }
        }
    }

    /// Mixer + post-norm + router for one micro-batch; returns (h2, routing).
    fn mix_route(
        &self,
        li: usize,
        x: &Buf,
        t: usize,
        pos: usize,
        st: &State,
        snap: Option<Snap>,
    ) -> (Buf, Routed) {
        let c = &self.cfg;
        self.mix(li, x, t, pos, st, snap);
        let h2 = self
            .gpu
            .rmsnorm(x, &self.layers[li].post_norm, t, c.hidden, c.eps);
        let r = self.moe_route_enqueue(li, &h2, t);
        (h2, r)
    }

    /// Two micro-batches in flight so one batch's CPU experts overlap the other batch's
    /// GPU mixer: per layer, A's CPU experts run while B's mixer is enqueued, and B's
    /// CPU experts run while A's next-layer mixer is enqueued. B only depends on A
    /// through the per-layer GDN state / KV cache, which the stream order preserves.
    /// Advance the disk prefetcher watermark to `li` and submit router-lookahead predictions
    /// for `li + 1`'s non-VRAM-resident experts.
    fn prefetch_next_layer(&self, li: usize, h2_row: &[f32]) {
        self.prefetcher.advance_layer(li);
        let next = li + 1;
        if next >= self.cfg.n_layers
            || !self.prefetcher.is_enabled()
            || self.lookahead.n_layers() <= next
            || self.moes[next].experts.resident(self.cfg.n_experts)
        {
            return;
        }
        let preds = self.lookahead.predict_topk(next, h2_row, self.cfg.topk);
        let next_st = &self.moes[next].experts;
        let to_fetch: Vec<(usize, usize)> = preds
            .into_iter()
            .filter(|&e| next_st.slot_of[e] < 0)
            .map(|e| (next, e))
            .collect();
        if !to_fetch.is_empty() {
            self.prefetcher
                .submit_many(PrefetchPriority::Speculative, &to_fetch);
        }
    }

    fn layers_pipelined(
        &mut self,
        x: &Buf,
        t: usize,
        st: &State,
        snap: bool,
        pending: &mut Option<(usize, usize, usize)>,
    ) -> Result<()> {
        let n_layers = self.cfg.n_layers;
        let hd = self.cfg.hidden;
        let ta = t / 2;
        let mb = [(0usize, ta), (ta, t - ta)];
        let xs = mb.map(|(r0, n)| Buf {
            h: x.h.clone().offset_start((r0 * hd * 4) as u64),
            len: n * hd,
        });
        let snaps = [
            snap.then_some(Snap {
                off: 0,
                save_last: true,
            }),
            snap.then_some(Snap {
                off: ta,
                save_last: false,
            }),
        ];
        let pos = st.pos;
        let read_client = self.gpu.client.clone();
        let r0 = self.mix_route(0, &xs[0], ta, pos, st, snaps[0]);
        let f0 = Gpu::read_u32_async(&read_client, &r0.1.pack);
        let mut routed = [Some((r0.0, r0.1, f0)), None];
        let mut ready_promo: Option<(usize, usize, usize, [quant::Packed; 3])> = None;
        let mut pending_finish: Option<(usize, MoeJob)> = None;
        for li in 0..n_layers {
            for m in 0..2 {
                let (h2, r, pack_fut) = routed[m].take().expect("micro-batch routed");
                let ts = Instant::now();
                let pack_host = pack_fut.wait();
                self.stats.route_sync_secs += ts.elapsed().as_secs_f64();
                if let Some((prev_li, prev_e, prev_slot, packed)) = ready_promo.take() {
                    let tl = Instant::now();
                    self.moes[prev_li]
                        .experts
                        .commit_one(&self.gpu, prev_e, prev_slot, packed);
                    self.moes[prev_li].experts.stamp[prev_slot] = self.clock;
                    self.stats.upload_secs += tl.elapsed().as_secs_f64();
                    self.stats.promotions += 1;
                }
                let prev_fin = pending_finish.take().map(|(pm, pjob)| {
                    let cpu = (!pjob.misses.is_empty()).then(|| self.gpu.upload_f32(&pjob.pack));
                    (&xs[pm], pjob, cpu)
                });
                let mut job =
                    self.moe_begin_host(li, &h2, mb[m].1, &pack_host, r, pending, prev_fin);
                let promo_req = pending.take();
                let (nli, nm) = if m == 0 { (li, 1) } else { (li + 1, 0) };
                let this = &*self;
                let rc = &read_client;
                let tc = Instant::now();
                let mut cpu_res = Ok(());
                let (next_routed, next_ready_res) = cpu_moe::overlap(
                    || {
                        cpu_res = this.moe_cpu(&mut job);
                    },
                    || {
                        let nr = if nli < n_layers {
                            let (nh2, nr) = this.mix_route(
                                nli,
                                &xs[nm],
                                mb[nm].1,
                                pos + mb[nm].0,
                                st,
                                snaps[nm],
                            );
                            // Issue the async readback immediately so wgpu submits the whole
                            // compute pass + staging copy in one queue.submit() while moe_cpu runs.
                            let nf = Gpu::read_u32_async(rc, &nr.pack);
                            Some((nh2, nr, nf))
                        } else {
                            this.gpu.flush();
                            None
                        };
                        let np = promo_req.map(|(p_li, p_e, p_slot)| {
                            this.moes[p_li]
                                .experts
                                .repack_one(
                                    p_li,
                                    &this.gguf,
                                    &this.ram_cache,
                                    this.drop_page_cache,
                                    &this.tier_counters,
                                    p_e,
                                )
                                .map(|p| (p_li, p_e, p_slot, p))
                        });
                        (nr, np)
                    },
                );
                cpu_res?;
                ready_promo = next_ready_res.transpose()?;
                self.stats.cpu_secs += tc.elapsed().as_secs_f64();
                routed[nm] = next_routed;
                pending_finish = Some((m, job));
            }
        }
        if let Some((pm, pjob)) = pending_finish.take() {
            self.moe_finish(&xs[pm], pjob);
        }
        if let Some((prev_li, prev_e, prev_slot, packed)) = ready_promo.take() {
            let tl = Instant::now();
            self.moes[prev_li]
                .experts
                .commit_one(&self.gpu, prev_e, prev_slot, packed);
            self.moes[prev_li].experts.stamp[prev_slot] = self.clock;
            self.stats.upload_secs += tl.elapsed().as_secs_f64();
            self.stats.promotions += 1;
        }
        Ok(())
    }

    /// Adaptive LFU promotion candidate with exponential decay and tiny-cache pin protection.
    fn pick_promo(&self, li: usize, misses: &[usize]) -> Option<(usize, usize, usize)> {
        let st = &self.moes[li].experts;
        if st.slots == 0 {
            return None;
        }
        let policy = &self.adapt_policy;
        let &best_e = misses
            .iter()
            .max_by(|&&a, &&b| st.freq[a].total_cmp(&st.freq[b]))?;
        let best_f = st.freq[best_e];

        // Fill any empty slot immediately (e.g., under `--lazy-experts`) without eviction.
        if let Some(empty_slot) = (0..st.slots).find(|&s| st.expert_in[s] < 0) {
            return Some((li, best_e, empty_slot));
        }

        // On tiny caches (< 25% resident), protect the hottest `pin_top_slots` Zipf-head slots.
        let mut order: Vec<usize> = (0..st.slots).collect();
        order.sort_unstable_by(|&a, &b| {
            let fa = st.freq[st.expert_in[a] as usize];
            let fb = st.freq[st.expert_in[b] as usize];
            fa.total_cmp(&fb).then_with(|| st.stamp[a].cmp(&st.stamp[b]))
        });
        let evictable = st.slots.saturating_sub(policy.pin_top_slots);
        if evictable == 0 {
            return None;
        }
        let victim = order[0];
        let cur = st.expert_in[victim];
        let cur_f = if cur >= 0 { st.freq[cur as usize] } else { 0.0 };
        let promote = best_f >= policy.min_promo_freq
            && (cur_f == 0.0
                || best_f >= cur_f * policy.hysteresis_ratio + policy.hysteresis_bonus);
        promote.then_some((li, best_e, victim))
    }

    /// Enqueue the router and the packed (ids, weights, h2) readback buffer.
    fn moe_route_enqueue(&self, li: usize, h2: &Buf, t: usize) -> Routed {
        let c = &self.cfg;
        let (ne, topk) = (c.n_experts, c.topk);
        let logits = self
            .gpu
            .linear(&self.moes[li].router, h2, t, self.gemm_min_m);
        let (_ids, wts, pack) = self
            .gpu
            .moe_route_pack(&logits, h2, t, ne, ne + 1, c.hidden, topk);
        Routed { logits, wts, pack }
    }

    /// Read the routing back (the per-layer sync), overlapping the repack of any pending
    /// promotion with the GPU work still in flight, then commit it.
    fn moe_sync(
        &mut self,
        r: &Routed,
        pending_promo: &mut Option<(usize, usize, usize)>,
    ) -> Result<Vec<u32>> {
        let read_client = self.gpu.client.clone();
        let pack_fut = Gpu::read_u32_async(&read_client, &r.pack);
        let ready_promo = pending_promo
            .take()
            .map(|(prev_li, prev_e, prev_slot)| -> Result<_> {
                let tl = Instant::now();
                let packed = self.moes[prev_li].experts.repack_one(
                    prev_li,
                    &self.gguf,
                    &self.ram_cache,
                    self.drop_page_cache,
                    &self.tier_counters,
                    prev_e,
                )?;
                self.stats.upload_secs += tl.elapsed().as_secs_f64();
                Ok((prev_li, prev_e, prev_slot, packed))
            })
            .transpose()?;
        let ts = Instant::now();
        let pack_host = pack_fut.wait();
        self.stats.route_sync_secs += ts.elapsed().as_secs_f64();
        if let Some((prev_li, prev_e, prev_slot, packed)) = ready_promo {
            let tl = Instant::now();
            self.moes[prev_li]
                .experts
                .commit_one(&self.gpu, prev_e, prev_slot, packed);
            self.moes[prev_li].experts.stamp[prev_slot] = self.clock;
            self.stats.upload_secs += tl.elapsed().as_secs_f64();
            self.stats.promotions += 1;
        }
        Ok(pack_host)
    }

    /// Multi-token hybrid MoE, first half: partition routed pairs into VRAM hits and
    /// misses, enqueue the shared expert + hit experts on the GPU, and pick a promotion.
    /// The misses are left for [`Self::moe_cpu`].
    #[allow(clippy::too_many_arguments)]
    fn moe_begin_host(
        &mut self,
        li: usize,
        h2: &Buf,
        t: usize,
        pack_host: &[u32],
        r: Routed,
        pending_promo: &mut Option<(usize, usize, usize)>,
        prev_finish: Option<(&Buf, MoeJob, Option<Buf>)>,
    ) -> MoeJob {
        self.moe_begin_host_with(li, h2, t, pack_host, r, pending_promo, prev_finish, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_begin_host_with(
        &mut self,
        li: usize,
        h2: &Buf,
        t: usize,
        pack_host: &[u32],
        r: Routed,
        pending_promo: &mut Option<(usize, usize, usize)>,
        prev_finish: Option<(&Buf, MoeJob, Option<Buf>)>,
        streamed_sh: Option<&DenseW>,
    ) -> MoeJob {
        let c = &self.cfg;
        let (topk, inter, hidden) = (c.topk, c.expert_inter, c.hidden);
        let npairs = t * topk;
        let ids_host = &pack_host[..npairs];
        let wts_host: &[f32] = bytemuck::cast_slice(&pack_host[npairs..2 * npairs]);
        let h2_host: &[f32] = bytemuck::cast_slice(&pack_host[2 * npairs..2 * npairs + t * hidden]);

        let mut hit_desc = Vec::with_capacity(npairs * MOE_DESC);
        let mut max_cnt = 0usize;
        // Hit weights first; CPU-computed pairs get weight 0 (their sum arrives premixed).
        let mut pack = vec![0.0f32; npairs + t * hidden];
        pack[..npairs].copy_from_slice(wts_host);
        let mut misses = Vec::new();
        if t > 0 {
            self.prefetch_next_layer(li, &h2_host[(t - 1) * hidden..t * hidden]);
        }
        {
            let policy = self.adapt_policy;
            let st = &mut self.moes[li].experts;
            let mut sorted: Vec<(u32, u32)> = ids_host
                .iter()
                .enumerate()
                .map(|(p, &e)| (e, p as u32))
                .collect();
            sorted.sort_unstable_by_key(|&(e, p)| (e, p));
            let mut i = 0usize;
            while i < sorted.len() {
                let e = sorted[i].0 as usize;
                let mut j = i + 1;
                while j < sorted.len() && sorted[j].0 as usize == e {
                    j += 1;
                }
                let cnt = j - i;
                self.clock += 1;
                st.record_use(e, cnt, &policy);
                if st.slot_of[e] >= 0 {
                    let slot = st.slot_of[e] as usize;
                    st.stamp[slot] = self.clock;
                    self.stats.expert_hits += cnt as u64;
                    for chunk in sorted[i..j].chunks(MOE_MAXM) {
                        max_cnt = max_cnt.max(chunk.len());
                        hit_desc.push(slot as u32);
                        hit_desc.push(chunk.len() as u32);
                        hit_desc.extend((0..MOE_MAXM).map(|k| chunk.get(k).map_or(0, |&(_, p)| p)));
                    }
                } else {
                    self.stats.expert_misses += cnt as u64;
                    let rows = sorted[i..j]
                        .iter()
                        .map(|&(_, p)| {
                            pack[p as usize] = 0.0;
                            ((p as usize) / topk, wts_host[p as usize])
                        })
                        .collect();
                    misses.push((e, rows));
                }
                i = j;
            }
        }

        // Upload descriptors BEFORE launching any compute kernels so wgpu emits zero
        // mid-pass queue.submit() flushes between host writes and compute dispatches.
        let desc_buf = (!hit_desc.is_empty()).then(|| self.gpu.upload_u32(&hit_desc));
        if let Some((px, pjob, pcpu)) = prev_finish {
            self.moe_combine_job(px, &pjob, pcpu.as_ref());
        }
        let sh = self.run_shared_expert(li, h2, t, streamed_sh);
        let y = self.gpu.alloc(npairs * hidden);
        if let Some(desc_buf) = desc_buf {
            let act = self.gpu.alloc(npairs * inter);
            let ntiles = hit_desc.len() / MOE_DESC;
            self.run_experts(li, &desc_buf, ntiles, max_cnt, h2, &act, &y);
        }
        if t <= 8 && !misses.is_empty() {
            let ids: Vec<usize> = misses.iter().map(|m| m.0).collect();
            *pending_promo = self.pick_promo(li, &ids);
        }
        MoeJob {
            li,
            t,
            logits: r.logits,
            wts: r.wts,
            sh,
            y,
            misses,
            h2_host: h2_host.to_vec(),
            pack,
        }
    }

    /// Multi-token hybrid MoE, CPU half: fetch missed experts from RAM cache or disk and
    /// compute them into `job.pack`. Touches no GPU or mutable model state, so it can run
    /// alongside GPU enqueueing.
    fn moe_cpu(&self, job: &mut MoeJob) -> Result<()> {
        if job.misses.is_empty() {
            return Ok(());
        }
        let c = &self.cfg;
        let st = &self.moes[job.li].experts;
        let fetched: Vec<ExpertBytes<'_>> = job
            .misses
            .iter()
            .map(|(e, _)| {
                st.read_expert(
                    job.li,
                    *e,
                    &self.gguf,
                    &self.ram_cache,
                    self.drop_page_cache,
                    &self.tier_counters,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let jobs: Vec<CpuExpertJob<'_>> = job
            .misses
            .iter()
            .zip(&fetched)
            .map(|((_, pairs), raw)| CpuExpertJob {
                gate_raw: raw.gate(),
                up_raw: raw.up(),
                down_raw: raw.down(),
                pairs: pairs.clone(),
            })
            .collect();
        let npairs = job.t * c.topk;
        cpu_moe::run_experts_cpu(
            st.gate.info.ty,
            st.up.info.ty,
            st.down.info.ty,
            &jobs,
            &job.h2_host,
            job.t,
            c.hidden,
            c.expert_inter,
            &mut job.pack[npairs..],
        );
        Ok(())
    }

    fn moe_combine_job(&self, x: &Buf, job: &MoeJob, cpu: Option<&Buf>) {
        let c = &self.cfg;
        let (ne, topk) = (c.n_experts, c.topk);
        self.gpu.moe_combine(
            x,
            &job.y,
            &job.wts,
            &job.sh,
            &job.logits,
            cpu,
            job.t,
            c.hidden,
            topk,
            ne + 1,
            ne,
        );
    }

    /// Multi-token hybrid MoE, last half: upload the CPU results and combine into `x`.
    fn moe_finish(&self, x: &Buf, job: MoeJob) {
        let cpu = (!job.misses.is_empty()).then(|| self.gpu.upload_f32(&job.pack));
        self.moe_combine_job(x, &job, cpu.as_ref());
    }

    fn run_shared_expert(
        &self,
        li: usize,
        h2: &Buf,
        t: usize,
        streamed_sh: Option<&DenseW>,
    ) -> Buf {
        let gm = self.gemm_min_m;
        let sh_w = match (&self.moes[li].shared, streamed_sh) {
            (SharedMoeSlot::Resident(d), _) => d,
            (SharedMoeSlot::Streamed(_), Some(d)) => d,
            _ => unreachable!("missing streamed shared expert weights"),
        };
        let a = self.gpu.linear_swiglu(&sh_w.gate, &sh_w.up, h2, t, gm);
        self.gpu.linear(&sh_w.down, &a, t, gm)
    }

    fn moe(
        &mut self,
        li: usize,
        h2: &Buf,
        x: &Buf,
        t: usize,
        pending_promo: &mut Option<(usize, usize, usize)>,
    ) -> Result<()> {
        self.moe_with(li, h2, x, t, pending_promo, None)
    }

    fn moe_with(
        &mut self,
        li: usize,
        h2: &Buf,
        x: &Buf,
        t: usize,
        pending_promo: &mut Option<(usize, usize, usize)>,
        streamed_sh: Option<&DenseW>,
    ) -> Result<()> {
        let c = &self.cfg.clone();
        let (ne, topk, inter, hidden) = (c.n_experts, c.topk, c.expert_inter, c.hidden);
        let gm = self.gemm_min_m;
        let npairs = t * topk;

        if self.moes[li].experts.resident(ne) && t <= 2 {
            // Fully resident: no host round-trip, one tile per (token, k) pair.
            let logits = self.gpu.linear(&self.moes[li].router, h2, t, gm);
            let (ids, wts) = self.gpu.moe_route(&logits, t, ne, ne + 1, topk);
            let sh = self.run_shared_expert(li, h2, t, streamed_sh);
            let gpu = &self.gpu;
            let act = gpu.alloc(npairs * inter);
            let y = gpu.alloc(npairs * hidden);
            let desc = gpu.moe_direct_desc(&ids, npairs);
            self.run_experts(li, &desc, npairs, 1, h2, &act, &y);
            self.gpu
                .moe_combine(x, &y, &wts, &sh, &logits, None, t, hidden, topk, ne + 1, ne);
            return Ok(());
        }

        if t <= 64 {
            // Hybrid GPU + CPU path:
            // 1. Route and pack (ids, wts, h2) in a single device-to-host read BEFORE
            //    launching the shared expert, so the sync returns immediately after routing.
            let r = self.moe_route_enqueue(li, h2, t);
            let pack_host = self.moe_sync(&r, pending_promo)?;
            if t > 1 {
                let mut job = self.moe_begin_host_with(
                    li,
                    h2,
                    t,
                    &pack_host,
                    r,
                    pending_promo,
                    None,
                    streamed_sh,
                );
                if !job.misses.is_empty() {
                    self.gpu.flush();
                }
                let tc = Instant::now();
                self.moe_cpu(&mut job)?;
                self.stats.cpu_secs += tc.elapsed().as_secs_f64();
                self.moe_finish(x, job);
                return Ok(());
            }
            let Routed { logits, wts, .. } = r;

            let ids_host = &pack_host[..npairs];
            let wts_host: &[f32] = bytemuck::cast_slice(&pack_host[npairs..2 * npairs]);
            let h2_host: &[f32] =
                bytemuck::cast_slice(&pack_host[2 * npairs..2 * npairs + t * hidden]);

            // Predict and prefetch layer `li + 1`'s missed experts while layer `li` executes.
            self.prefetch_next_layer(li, h2_host);

            // 2. Partition routed pairs into VRAM-resident hits (GPU) and misses (CPU).
            if t == 1 {
                let mut hit_desc = [0u32; MOE_MAXM * MOE_DESC];
                let mut hit_tiles = 0usize;
                let mut miss_experts = [0usize; MOE_MAXM];
                let mut miss_weights = [0.0f32; MOE_MAXM];
                let mut n_miss = 0usize;
                let mut hit_wts = [0.0f32; MOE_MAXM];

                {
                    let policy = self.adapt_policy;
                    let st = &mut self.moes[li].experts;
                    for (p, &eu) in ids_host.iter().enumerate() {
                        let e = eu as usize;
                        self.clock += 1;
                        st.record_use(e, 1, &policy);
                        if st.slot_of[e] >= 0 {
                            let slot = st.slot_of[e] as usize;
                            st.stamp[slot] = self.clock;
                            self.stats.expert_hits += 1;
                            let off = hit_tiles * MOE_DESC;
                            hit_desc[off] = slot as u32;
                            hit_desc[off + 1] = 1;
                            hit_desc[off + 2] = p as u32;
                            hit_tiles += 1;
                            hit_wts[p] = wts_host[p];
                        } else {
                            self.stats.expert_misses += 1;
                            miss_experts[n_miss] = e;
                            miss_weights[n_miss] = wts_host[p];
                            n_miss += 1;
                        }
                    }
                }

                // 3. Immediately enqueue shared expert + hit experts on the GPU so they run
                //    in parallel with CPU execution of the missed experts. Upload descriptors
                //    first while the wgpu command encoder is empty (zero extra submit).
                let desc_buf =
                    (hit_tiles > 0).then(|| self.gpu.upload_u32(&hit_desc[..hit_tiles * MOE_DESC]));
                let sh = self.run_shared_expert(li, h2, 1, streamed_sh);

                let y = self.gpu.alloc(npairs * hidden);
                if let Some(desc_buf) = desc_buf {
                    let act = self.gpu.alloc(npairs * inter);
                    self.run_experts(li, &desc_buf, hit_tiles, 1, h2, &act, &y);
                }

                // 4. Compute missed experts on CPU (streaming from RAM cache / disk) while
                //    GPU runs shared + hit experts.
                if n_miss > 0 {
                    self.gpu.flush();
                    let st = &self.moes[li].experts;
                    let fetched: Vec<ExpertBytes<'_>> = (0..n_miss)
                        .map(|i| {
                            st.read_expert(
                                li,
                                miss_experts[i],
                                &self.gguf,
                                &self.ram_cache,
                                self.drop_page_cache,
                                &self.tier_counters,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let mut jobs_arr = [CpuDecodeJob {
                        gate_raw: &[],
                        up_raw: &[],
                        down_raw: &[],
                        weight: 0.0,
                    }; MOE_MAXM];
                    for i in 0..n_miss {
                        jobs_arr[i] = CpuDecodeJob {
                            gate_raw: fetched[i].gate(),
                            up_raw: fetched[i].up(),
                            down_raw: fetched[i].down(),
                            weight: miss_weights[i],
                        };
                    }
                    let tc = Instant::now();
                    let mut cpu_pack = vec![0.0f32; topk + hidden];
                    cpu_pack[..topk].copy_from_slice(&hit_wts[..topk]);
                    cpu_moe::run_experts_cpu_decode(
                        st.gate.info.ty,
                        st.up.info.ty,
                        st.down.info.ty,
                        &jobs_arr[..n_miss],
                        h2_host,
                        hidden,
                        inter,
                        &mut cpu_pack[topk..],
                    );
                    self.stats.cpu_secs += tc.elapsed().as_secs_f64();
                    let cpu_pack_buf = self.gpu.upload_f32(&cpu_pack);
                    self.gpu.moe_combine(
                        x,
                        &y,
                        &wts,
                        &sh,
                        &logits,
                        Some(&cpu_pack_buf),
                        1,
                        hidden,
                        topk,
                        ne + 1,
                        ne,
                    );

                    // 5. Adaptive cache promotion: defer repack to next layer's GPU mixer window.
                    *pending_promo = self.pick_promo(li, &miss_experts[..n_miss]);
                } else {
                    self.gpu.moe_combine(
                        x,
                        &y,
                        &wts,
                        &sh,
                        &logits,
                        None,
                        1,
                        hidden,
                        topk,
                        ne + 1,
                        ne,
                    );
                }
                return Ok(());
            }
        }

        // Large-batch prefill (t > 64):
        // 1. Run all VRAM-resident hit experts without evicting any cached decode slots.
        // 2. Stream missed experts through the shared double-buffered `PrefillStage` ring,
        //    overlapping round `r+1`'s disk read + repack with round `r`'s GPU execution.
        self.prof.tick(&self.gpu, 2);
        let logits = self.gpu.linear(&self.moes[li].router, h2, t, gm);
        let (ids, wts) = self.gpu.moe_route(&logits, t, ne, ne + 1, topk);
        self.prof.tick(&self.gpu, 2);
        let sh = self.run_shared_expert(li, h2, t, streamed_sh);
        let gpu = &self.gpu;
        self.prof.tick(gpu, 3);
        let act = gpu.alloc(npairs * inter);
        let y = gpu.alloc(npairs * hidden);

        let ts = Instant::now();
        let ids_host = gpu.read_u32(&ids);
        self.stats.route_sync_secs += ts.elapsed().as_secs_f64();
        let mut by_expert: Vec<Vec<u32>> = vec![Vec::new(); ne];
        for (p, &e) in ids_host.iter().enumerate() {
            by_expert[e as usize].push(p as u32);
        }

        let mut hit_desc = Vec::new();
        let mut hit_max_cnt = 0usize;
        let mut miss_experts = Vec::new();
        {
            let policy = self.adapt_policy;
            let st = &mut self.moes[li].experts;
            for (e, pairs) in by_expert.iter().enumerate() {
                if pairs.is_empty() {
                    continue;
                }
                self.clock += 1;
                st.record_use(e, pairs.len(), &policy);
                if st.slot_of[e] >= 0 {
                    let slot = st.slot_of[e] as usize;
                    st.stamp[slot] = self.clock;
                    self.stats.expert_hits += pairs.len() as u64;
                    for chunk in pairs.chunks(MOE_MAXM) {
                        hit_max_cnt = hit_max_cnt.max(chunk.len());
                        hit_desc.push(slot as u32);
                        hit_desc.push(chunk.len() as u32);
                        hit_desc.extend((0..MOE_MAXM).map(|i| chunk.get(i).copied().unwrap_or(0)));
                    }
                } else {
                    self.stats.expert_misses += pairs.len() as u64;
                    miss_experts.push(e);
                }
            }
        }

        if !hit_desc.is_empty() {
            let ntiles = hit_desc.len() / MOE_DESC;
            let desc = self.gpu.upload_u32(&hit_desc);
            self.run_experts(li, &desc, ntiles, hit_max_cnt, h2, &act, &y);
            self.prof.tick(&self.gpu, 4);
        }

        if !miss_experts.is_empty() {
            let stage_slots = self
                .prefill_stage
                .as_ref()
                .map_or(0, |s| s.slots)
                .max(1);
            let rounds: Vec<&[usize]> = miss_experts.chunks(stage_slots).collect();
            let repack_round = |round: &[usize]| -> Result<Vec<(usize, [quant::Packed; 3])>> {
                let st = &self.moes[li].experts;
                round
                    .par_iter()
                    .enumerate()
                    .map(|(slot, &e)| {
                        let raw = st.read_expert(
                            li,
                            e,
                            &self.gguf,
                            &self.ram_cache,
                            self.drop_page_cache,
                            &self.tier_counters,
                        )?;
                        Ok((
                            slot,
                            [
                                quant::repack(st.gate.info.ty, raw.gate()),
                                quant::repack(st.up.info.ty, raw.up()),
                                quant::repack(st.down.info.ty, raw.down()),
                            ],
                        ))
                    })
                    .collect()
            };

            // Kick off disk prefetch for round 1 before repacking round 0.
            if rounds.len() > 1 {
                let req: Vec<(usize, usize)> = rounds[1].iter().map(|&e| (li, e)).collect();
                self.prefetcher.submit_many(PrefetchPriority::Demand, &req);
            }
            let tl0 = Instant::now();
            let mut cur_packed = repack_round(rounds[0])?;
            self.stats.upload_secs += tl0.elapsed().as_secs_f64();

            for ri in 0..rounds.len() {
                let round = rounds[ri];
                let bi = ri % 2;
                let mut desc = Vec::new();
                let mut max_cnt = 0usize;
                for (slot, &e) in round.iter().enumerate() {
                    for chunk in by_expert[e].chunks(MOE_MAXM) {
                        max_cnt = max_cnt.max(chunk.len());
                        desc.push(slot as u32);
                        desc.push(chunk.len() as u32);
                        desc.extend((0..MOE_MAXM).map(|i| chunk.get(i).copied().unwrap_or(0)));
                    }
                }
                let tl = Instant::now();
                let stage = self
                    .prefill_stage
                    .as_ref()
                    .context("prefill staging ring not allocated")?;
                let set = &stage.sets[bi];
                let st = &self.moes[li].experts;
                let mut writes = Vec::with_capacity(cur_packed.len() * 6);
                for (slot, [pg, pu, pd]) in cur_packed {
                    writes.push((&set.gate_w0, slot * st.gate.w0_per, pg.w0));
                    if st.gate.w1_per > 0 {
                        writes.push((&set.gate_w1, slot * st.gate.w1_per, pg.w1));
                    }
                    writes.push((&set.up_w0, slot * st.up.w0_per, pu.w0));
                    if st.up.w1_per > 0 {
                        writes.push((&set.up_w1, slot * st.up.w1_per, pu.w1));
                    }
                    writes.push((&set.down_w0, slot * st.down.w0_per, pd.w0));
                    if st.down.w1_per > 0 {
                        writes.push((&set.down_w1, slot * st.down.w1_per, pd.w1));
                    }
                }
                self.gpu.write_many(writes);
                self.stats.upload_secs += tl.elapsed().as_secs_f64();
                self.prof.tick(&self.gpu, 5);

                let ntiles = desc.len() / MOE_DESC;
                let desc_buf = self.gpu.upload_u32(&desc);
                self.run_experts_stage(li, bi, &desc_buf, ntiles, max_cnt, h2, &act, &y);
                self.prof.tick(&self.gpu, 4);

                // Overlap next round's disk read + repack while GPU executes current round.
                if ri + 1 < rounds.len() {
                    self.gpu.flush();
                    if ri + 2 < rounds.len() {
                        let req: Vec<(usize, usize)> =
                            rounds[ri + 2].iter().map(|&e| (li, e)).collect();
                        self.prefetcher.submit_many(PrefetchPriority::Demand, &req);
                    }
                    let tln = Instant::now();
                    cur_packed = repack_round(rounds[ri + 1])?;
                    self.stats.upload_secs += tln.elapsed().as_secs_f64();
                } else {
                    cur_packed = Vec::new();
                }
            }
        }
        self.gpu
            .moe_combine(x, &y, &wts, &sh, &logits, None, t, hidden, topk, ne + 1, ne);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_experts(
        &self,
        li: usize,
        desc: &Buf,
        ntiles: usize,
        max_cnt: usize,
        h2: &Buf,
        act: &Buf,
        y: &Buf,
    ) {
        let c = &self.cfg;
        let st = &self.moes[li].experts;
        let (inter, hidden) = (c.expert_inter, c.hidden);
        let (g, u, d) = (st.gate.arg(), st.up.arg(), st.down.arg());
        self.gpu.moe_gate_up(
            g,
            u,
            st.gate.fmt,
            h2,
            desc,
            ntiles,
            act,
            inter,
            hidden,
            c.topk,
            max_cnt,
        );
        self.gpu
            .moe_down(d, st.down.fmt, act, desc, ntiles, y, hidden, inter, max_cnt);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_experts_stage(
        &self,
        li: usize,
        buf_idx: usize,
        desc: &Buf,
        ntiles: usize,
        max_cnt: usize,
        h2: &Buf,
        act: &Buf,
        y: &Buf,
    ) {
        let c = &self.cfg;
        let st = &self.moes[li].experts;
        let set = &self.prefill_stage.as_ref().expect("prefill stage").sets[buf_idx];
        let (inter, hidden) = (c.expert_inter, c.hidden);
        let g_w1 = if quant::has_codebook(st.gate.info.ty) {
            &st.gate.w1
        } else {
            &set.gate_w1
        };
        let u_w1 = if quant::has_codebook(st.up.info.ty) {
            &st.up.w1
        } else {
            &set.up_w1
        };
        let d_w1 = if quant::has_codebook(st.down.info.ty) {
            &st.down.w1
        } else {
            &set.down_w1
        };
        self.gpu.moe_gate_up(
            (&set.gate_w0, g_w1),
            (&set.up_w0, u_w1),
            st.gate.fmt,
            h2,
            desc,
            ntiles,
            act,
            inter,
            hidden,
            c.topk,
            max_cnt,
        );
        self.gpu.moe_down(
            (&set.down_w0, d_w1),
            st.down.fmt,
            act,
            desc,
            ntiles,
            y,
            hidden,
            inter,
            max_cnt,
        );
    }
}

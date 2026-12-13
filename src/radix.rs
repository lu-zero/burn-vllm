//! Paged KV-cache pool and RadixAttention prefix tree with GDN state checkpoints.
//!
//! Full-attention layers store FP16-packed K/V (`u32`, 2x f16 per word) in fixed-size
//! physical pages (`KV_PAGE_SIZE` tokens). A radix tree tracks cached prefix blocks and
//! evicts unreferenced leaf blocks in LRU order when physical pages run low.
//!
//! Because Qwen3.5 is a hybrid Gated-DeltaNet + full-attention architecture, a reusable
//! prefix requires both the full-attention KV pages and a GDN recurrent/conv state
//! checkpoint at or before the matched prefix length.

use crate::gpu::{Buf, Gpu};
use std::collections::HashMap;
use std::sync::Arc;

pub const KV_PAGE_SIZE: usize = 16;

/// Host-RAM snapshot of all GDN layers' recurrent and convolution states at a prefix boundary.
#[derive(Clone)]
pub struct GdnCheckpoint {
    /// Conv rolling state per layer (`None` for full-attention layers).
    pub conv: Vec<Option<Vec<f32>>>,
    /// SSM recurrent state per layer (`None` for full-attention layers).
    pub ssm: Vec<Option<Vec<f32>>>,
    /// Main-model normed hidden state at the last token before the checkpoint (`[hidden]`).
    pub last_hidden: Option<Vec<f32>>,
}
/// KV cache storage precision on the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvQuant {
    /// FP16-packed KV (2 bytes/element).
    #[default]
    F16,
    /// Per-head symmetric INT8 KV + `f32` scale (~1.015 bytes/element, ~49% VRAM savings).
    Q8,
}

/// User-facing KV precision selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvQuantMode {
    /// Automatically choose `Q8` on low-VRAM cards (<=12.5 GiB) with `max_ctx >= 4096`
    /// or whenever FP16 KV would exceed 25% of VRAM; otherwise `F16`.
    #[default]
    Auto,
    F16,
    Q8,
}

impl KvQuantMode {
    pub fn resolve(
        self,
        total_vram_bytes: usize,
        n_attn_layers: usize,
        num_pages: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> KvQuant {
        match self {
            Self::F16 => KvQuant::F16,
            Self::Q8 => KvQuant::Q8,
            Self::Auto => {
                let f16_bytes =
                    KvPool::bytes_for(n_attn_layers, num_pages, n_kv, head_dim, KvQuant::F16);
                let ctx = num_pages * KV_PAGE_SIZE;
                let low_vram = total_vram_bytes <= (12usize << 30) + (512usize << 20);
                if (low_vram && ctx >= 4096) || f16_bytes.saturating_mul(4) > total_vram_bytes {
                    KvQuant::Q8
                } else {
                    KvQuant::F16
                }
            }
        }
    }
}

/// Host-RAM copy of one physical KV page across all full-attention layers.
#[derive(Clone)]
pub struct HostKvPage {
    k_words: Vec<Vec<u32>>,
    v_words: Vec<Vec<u32>>,
    k_scales: Vec<Vec<u32>>,
    v_scales: Vec<Vec<u32>>,
    bytes: usize,
}

impl HostKvPage {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Physical paged KV pool shared across active sequences and cached RadixAttention prefixes.
pub struct KvPool {
    pub num_pages: usize,
    pub page_size: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub quant: KvQuant,
    /// Per full-attention layer (including optional MTP layer):
    /// - `F16`: `[num_pages, page_size, n_kv, hd/2]` u32
    /// - `Q8`:  `[num_pages, page_size, n_kv, hd/4]` u32
    pub k_pools: Vec<Buf>,
    pub v_pools: Vec<Buf>,
    /// Per full-attention layer `f32` per-head scales (`[num_pages, page_size, n_kv]`, Q8 only).
    pub k_scales: Vec<Buf>,
    pub v_scales: Vec<Buf>,
    free_pages: Vec<u32>,
    /// Number of active sequences + radix-tree references holding each page.
    /// When `in_radix[p]` is true, the radix tree holds 1 implicit ownership (not in `ref_counts`);
    /// `ref_counts[p]` tracks active sequence pins so `ref_counts[p] == 0` means evictable.
    ref_counts: Vec<u32>,
    in_radix: Vec<bool>,
}

impl KvPool {
    /// Exact VRAM byte footprint for a `KvPool` with the given geometry and precision.
    pub fn bytes_for(
        n_attn_layers: usize,
        num_pages: usize,
        n_kv: usize,
        head_dim: usize,
        quant: KvQuant,
    ) -> usize {
        let slots = num_pages * KV_PAGE_SIZE * n_kv;
        match quant {
            KvQuant::F16 => n_attn_layers * 2 * slots * (head_dim / 2) * 4,
            KvQuant::Q8 => n_attn_layers * 2 * (slots * (head_dim / 4) * 4 + slots * 4),
        }
    }

    pub fn new(
        gpu: &Gpu,
        n_attn_layers: usize,
        num_pages: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> Self {
        Self::new_with_quant(gpu, n_attn_layers, num_pages, n_kv, head_dim, KvQuant::F16)
    }

    pub fn new_with_quant(
        gpu: &Gpu,
        n_attn_layers: usize,
        num_pages: usize,
        n_kv: usize,
        head_dim: usize,
        quant: KvQuant,
    ) -> Self {
        match quant {
            KvQuant::F16 => assert_eq!(head_dim % 2, 0, "FP16-packed KV requires even head_dim"),
            KvQuant::Q8 => assert_eq!(head_dim % 4, 0, "Q8-packed KV requires head_dim % 4 == 0"),
        }
        let words_per_head = match quant {
            KvQuant::F16 => head_dim / 2,
            KvQuant::Q8 => head_dim / 4,
        };
        let words_per_layer = num_pages * KV_PAGE_SIZE * n_kv * words_per_head;
        let scales_per_layer = match quant {
            KvQuant::F16 => 1,
            KvQuant::Q8 => num_pages * KV_PAGE_SIZE * n_kv,
        };
        let (k_pools, v_pools, k_scales, v_scales) =
            gpu.client.memory_persistent_allocation((), |_| {
                let mut ks = Vec::with_capacity(n_attn_layers);
                let mut vs = Vec::with_capacity(n_attn_layers);
                let mut ksc = Vec::with_capacity(n_attn_layers);
                let mut vsc = Vec::with_capacity(n_attn_layers);
                for _ in 0..n_attn_layers {
                    ks.push(gpu.alloc(words_per_layer));
                    vs.push(gpu.alloc(words_per_layer));
                    ksc.push(gpu.alloc(scales_per_layer));
                    vsc.push(gpu.alloc(scales_per_layer));
                }
                (ks, vs, ksc, vsc)
            });
        let free_pages = (0..num_pages as u32).rev().collect();
        Self {
            num_pages,
            page_size: KV_PAGE_SIZE,
            n_kv,
            head_dim,
            quant,
            k_pools,
            v_pools,
            k_scales,
            v_scales,
            free_pages,
            ref_counts: vec![0; num_pages],
            in_radix: vec![false; num_pages],
        }
    }

    pub fn vram_bytes(&self) -> usize {
        Self::bytes_for(
            self.k_pools.len(),
            self.num_pages,
            self.n_kv,
            self.head_dim,
            self.quant,
        )
    }

    fn words_per_page(&self) -> usize {
        let wph = match self.quant {
            KvQuant::F16 => self.head_dim / 2,
            KvQuant::Q8 => self.head_dim / 4,
        };
        self.page_size * self.n_kv * wph
    }

    fn scales_per_page(&self) -> usize {
        match self.quant {
            KvQuant::F16 => 0,
            KvQuant::Q8 => self.page_size * self.n_kv,
        }
    }

    /// Copy one physical page across all full-attention layers from VRAM to host RAM.
    pub fn read_page_to_host(&self, gpu: &Gpu, page_id: u32) -> HostKvPage {
        let n_layers = self.k_pools.len();
        let wpp = self.words_per_page();
        let spp = self.scales_per_page();
        let w_off = page_id as usize * wpp;
        let s_off = page_id as usize * spp;
        let mut k_words = Vec::with_capacity(n_layers);
        let mut v_words = Vec::with_capacity(n_layers);
        let mut k_scales = Vec::with_capacity(n_layers);
        let mut v_scales = Vec::with_capacity(n_layers);
        let mut bytes = 0usize;
        for ai in 0..n_layers {
            let kw = gpu.read_u32_range(&self.k_pools[ai], w_off, wpp);
            let vw = gpu.read_u32_range(&self.v_pools[ai], w_off, wpp);
            bytes += (kw.len() + vw.len()) * 4;
            k_words.push(kw);
            v_words.push(vw);
            if spp > 0 {
                let ks = gpu.read_u32_range(&self.k_scales[ai], s_off, spp);
                let vs = gpu.read_u32_range(&self.v_scales[ai], s_off, spp);
                bytes += (ks.len() + vs.len()) * 4;
                k_scales.push(ks);
                v_scales.push(vs);
            }
        }
        HostKvPage {
            k_words,
            v_words,
            k_scales,
            v_scales,
            bytes,
        }
    }

    /// Restore a host-RAM [`HostKvPage`] into VRAM physical page `dst_page_id`.
    pub fn write_page_from_host(&self, gpu: &Gpu, dst_page_id: u32, saved: &HostKvPage) {
        let n_layers = self.k_pools.len();
        let wpp = self.words_per_page();
        let spp = self.scales_per_page();
        let w_off = dst_page_id as usize * wpp;
        let s_off = dst_page_id as usize * spp;
        let mut writes = Vec::with_capacity(n_layers * if spp > 0 { 4 } else { 2 });
        for ai in 0..n_layers {
            writes.push((&self.k_pools[ai], w_off, saved.k_words[ai].clone()));
            writes.push((&self.v_pools[ai], w_off, saved.v_words[ai].clone()));
            if spp > 0 {
                writes.push((&self.k_scales[ai], s_off, saved.k_scales[ai].clone()));
                writes.push((&self.v_scales[ai], s_off, saved.v_scales[ai].clone()));
            }
        }
        gpu.write_many(writes);
    }

    pub fn free_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn active_count(&self) -> usize {
        self.ref_counts.iter().filter(|&&c| c > 0).count()
    }

    pub fn cached_count(&self) -> usize {
        self.in_radix.iter().filter(|&&b| b).count()
    }

    /// Allocate one physical page, evicting an unreferenced LRU radix leaf if needed.
    pub fn alloc_page(&mut self, radix: &mut RadixTree) -> Option<u32> {
        self.alloc_page_inner(radix, None)
    }

    /// Allocate one physical page; when VRAM pages are full, offloads the evicted LRU
    /// radix leaf to host RAM (if `radix.host_offload_budget > 0`) instead of discarding it.
    pub fn alloc_page_with_offload(&mut self, gpu: &Gpu, radix: &mut RadixTree) -> Option<u32> {
        self.alloc_page_inner(radix, Some(gpu))
    }

    fn alloc_page_inner(&mut self, radix: &mut RadixTree, gpu: Option<&Gpu>) -> Option<u32> {
        if let Some(p) = self.free_pages.pop() {
            debug_assert_eq!(self.ref_counts[p as usize], 0);
            debug_assert!(!self.in_radix[p as usize]);
            self.ref_counts[p as usize] = 1;
            return Some(p);
        }
        if radix.evict_one_inner(self, gpu)
            && let Some(p) = self.free_pages.pop()
        {
            debug_assert_eq!(self.ref_counts[p as usize], 0);
            debug_assert!(!self.in_radix[p as usize]);
            self.ref_counts[p as usize] = 1;
            return Some(p);
        }
        None
    }

    /// Pin an existing page for an active sequence.
    pub fn pin(&mut self, page_id: u32) {
        self.ref_counts[page_id as usize] += 1;
    }

    /// Unpin a page when a sequence releases it. If not retained in the radix tree,
    /// returns immediately to the free list.
    pub fn unpin(&mut self, page_id: u32) {
        let idx = page_id as usize;
        debug_assert!(self.ref_counts[idx] > 0);
        self.ref_counts[idx] -= 1;
        if self.ref_counts[idx] == 0 && !self.in_radix[idx] {
            // A page must never be on the free list and owned at the same time.
            debug_assert!(!self.free_pages.contains(&page_id));
            self.free_pages.push(page_id);
        }
    }

    /// Mark a page as owned by a radix tree node (if not already marked).
    fn mark_radix(&mut self, page_id: u32) {
        self.in_radix[page_id as usize] = true;
    }
}

type BlockKey = [u32; KV_PAGE_SIZE];

enum NodePages {
    /// Pages live in GPU VRAM (`KvPool`).
    Vram(Vec<u32>),
    /// Pages offloaded to host RAM so prefix reuse survives VRAM KV eviction.
    Host(Vec<HostKvPage>),
}

impl NodePages {
    fn len(&self) -> usize {
        match self {
            Self::Vram(v) => v.len(),
            Self::Host(h) => h.len(),
        }
    }

    fn host_bytes(&self) -> usize {
        match self {
            Self::Vram(_) => 0,
            Self::Host(h) => h.iter().map(HostKvPage::bytes).sum(),
        }
    }
}

struct RadixNode {
    /// Page-aligned token blocks along this incoming edge (`len % KV_PAGE_SIZE == 0`).
    tokens: Vec<u32>,
    /// Physical KV pages (resident in VRAM or offloaded to host RAM) 1:1 with blocks.
    pages: NodePages,
    /// Optional GDN state checkpoint valid right after `tokens` of this node.
    gdn_ckpt: Option<Arc<GdnCheckpoint>>,
    /// Children keyed by their first `KV_PAGE_SIZE`-token block.
    children: HashMap<BlockKey, usize>,
    parent: Option<usize>,
    last_access: u64,
}

pub struct PrefixMatch {
    /// Number of matched tokens (multiple of `KV_PAGE_SIZE`).
    pub matched_tokens: usize,
    /// Pinned physical page IDs for `0..matched_tokens / KV_PAGE_SIZE`.
    pub pages: Vec<u32>,
    /// GDN checkpoint at `matched_tokens` (always `Some` when `matched_tokens > 0` and
    /// `require_gdn` is true).
    pub gdn_ckpt: Option<Arc<GdnCheckpoint>>,
}

/// How a prefix match may end. `Any` accepts the longest block-aligned match; `NeedGdn`
/// only accepts boundaries that have a checkpoint to restore GDN state from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MatchMode {
    Any,
    NeedGdn,
}

/// Radix prefix tree mapping `KV_PAGE_SIZE`-aligned token blocks to physical KV pages
/// and optional GDN state checkpoints.
pub struct RadixTree {
    nodes: Vec<Option<RadixNode>>,
    free_ids: Vec<usize>,
    clock: u64,
    max_gdn_ckpts: usize,
    gdn_ckpt_count: usize,
    host_offload_budget: usize,
    host_offload_used: usize,
    pub host_offloads: u64,
    pub host_restores: u64,
}

impl RadixTree {
    pub fn new(max_gdn_ckpts: usize) -> Self {
        Self::with_host_offload(max_gdn_ckpts, 0)
    }

    pub fn with_host_offload(max_gdn_ckpts: usize, host_offload_budget: usize) -> Self {
        let root = RadixNode {
            tokens: Vec::new(),
            pages: NodePages::Vram(Vec::new()),
            gdn_ckpt: None,
            children: HashMap::new(),
            parent: None,
            last_access: 0,
        };
        Self {
            nodes: vec![Some(root)],
            free_ids: Vec::new(),
            clock: 0,
            max_gdn_ckpts,
            gdn_ckpt_count: 0,
            host_offload_budget,
            host_offload_used: 0,
            host_offloads: 0,
            host_restores: 0,
        }
    }

    pub fn host_offload_used(&self) -> usize {
        self.host_offload_used
    }

    /// Attach a checkpoint to a node. This and `clear_checkpoint` are the only places that
    /// adjust `gdn_ckpt_count`, so the count cannot drift from the tree.
    fn attach_checkpoint(&mut self, id: usize, ckpt: Arc<GdnCheckpoint>) {
        let node = self.nodes[id].as_mut().expect("checkpoint node must exist");
        if node.gdn_ckpt.is_none() {
            self.gdn_ckpt_count += 1;
        }
        node.gdn_ckpt = Some(ckpt);
    }

    fn clear_checkpoint(&mut self, id: usize) {
        if let Some(node) = self.nodes[id].as_mut()
            && node.gdn_ckpt.take().is_some()
        {
            self.gdn_ckpt_count = self.gdn_ckpt_count.saturating_sub(1);
        }
    }

    fn debug_assert_ckpt_count(&self) {
        debug_assert_eq!(
            self.gdn_ckpt_count,
            self.nodes
                .iter()
                .filter(|n| n.as_ref().is_some_and(|n| n.gdn_ckpt.is_some()))
                .count(),
            "gdn_ckpt_count drifted from the tree"
        );
    }

    fn alloc_node(&mut self, node: RadixNode) -> usize {
        if let Some(id) = self.free_ids.pop() {
            self.nodes[id] = Some(node);
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(Some(node));
            id
        }
    }

    fn free_node(&mut self, id: usize) {
        if let Some(node) = self.nodes[id].as_ref() {
            let hb = node.pages.host_bytes();
            self.host_offload_used = self.host_offload_used.saturating_sub(hb);
            self.clear_checkpoint(id);
            self.nodes[id] = None;
            self.free_ids.push(id);
            self.debug_assert_ckpt_count();
        }
    }

    fn block_key(tokens: &[u32]) -> BlockKey {
        tokens[..KV_PAGE_SIZE].try_into().unwrap()
    }

    /// Split node `nid` after `keep_blocks` (`1 <= keep_blocks < node.pages.len()`).
    fn split_node(&mut self, nid: usize, keep_blocks: usize) {
        let orig = self.nodes[nid].take().unwrap();
        debug_assert!(keep_blocks >= 1 && keep_blocks < orig.pages.len());
        let keep_toks = keep_blocks * KV_PAGE_SIZE;
        let child_tokens = orig.tokens[keep_toks..].to_vec();
        let (parent_pages, child_pages) = match orig.pages {
            NodePages::Vram(mut v) => {
                let tail = v.split_off(keep_blocks);
                (NodePages::Vram(v), NodePages::Vram(tail))
            }
            NodePages::Host(mut h) => {
                let tail = h.split_off(keep_blocks);
                (NodePages::Host(h), NodePages::Host(tail))
            }
        };
        let child_key = Self::block_key(&child_tokens);
        let child = RadixNode {
            tokens: child_tokens,
            pages: child_pages,
            gdn_ckpt: orig.gdn_ckpt,
            children: orig.children,
            parent: Some(nid),
            last_access: orig.last_access,
        };
        let child_id = self.alloc_node(child);
        // Reparent grandchildren to `child_id`.
        let grand_ids: Vec<usize> = self.nodes[child_id]
            .as_ref()
            .unwrap()
            .children
            .values()
            .copied()
            .collect();
        for gid in grand_ids {
            if let Some(g) = self.nodes[gid].as_mut() {
                g.parent = Some(child_id);
            }
        }
        let mut parent_children = HashMap::new();
        parent_children.insert(child_key, child_id);
        self.nodes[nid] = Some(RadixNode {
            tokens: orig.tokens[..keep_toks].to_vec(),
            pages: parent_pages,
            gdn_ckpt: None,
            children: parent_children,
            parent: orig.parent,
            last_access: orig.last_access,
        });
        // The checkpoint moved from the old node to the new child. Ownership changed, not
        // the number of checkpoints, so `gdn_ckpt_count` is deliberately untouched here.
        self.debug_assert_ckpt_count();
    }

    /// Find the longest cached `KV_PAGE_SIZE`-aligned prefix of `tokens` resident in VRAM.
    /// When `require_gdn` is true, truncates back to the deepest node on the path that
    /// holds a `GdnCheckpoint` (and leaves at least 1 token unconsumed if `leave_last` so
    /// logits/last-token forward still runs).
    pub fn match_prefix(
        &mut self,
        tokens: &[u32],
        pool: &mut KvPool,
        require_gdn: bool,
        leave_last: bool,
    ) -> PrefixMatch {
        self.match_prefix_inner(
            tokens,
            pool,
            None,
            if require_gdn {
                MatchMode::NeedGdn
            } else {
                MatchMode::Any
            },
            leave_last,
        )
    }

    /// Like [`Self::match_prefix`], and automatically restores any matched nodes whose KV
    /// pages had been offloaded to host RAM back into VRAM.
    pub fn match_prefix_with_restore(
        &mut self,
        tokens: &[u32],
        pool: &mut KvPool,
        gpu: &Gpu,
        require_gdn: bool,
        leave_last: bool,
    ) -> PrefixMatch {
        self.match_prefix_inner(
            tokens,
            pool,
            Some(gpu),
            if require_gdn {
                MatchMode::NeedGdn
            } else {
                MatchMode::Any
            },
            leave_last,
        )
    }

    fn match_prefix_inner(
        &mut self,
        tokens: &[u32],
        pool: &mut KvPool,
        gpu: Option<&Gpu>,
        mode: MatchMode,
        leave_last: bool,
    ) -> PrefixMatch {
        let usable_len = if leave_last {
            tokens.len().saturating_sub(1)
        } else {
            tokens.len()
        };
        let max_blocks = usable_len / KV_PAGE_SIZE;
        if max_blocks == 0 {
            return PrefixMatch {
                matched_tokens: 0,
                pages: Vec::new(),
                gdn_ckpt: None,
            };
        }

        self.clock += 1;
        let now = self.clock;
        let mut cur = 0usize;
        let mut pos_blocks = 0usize;
        // (node_id, blocks_taken, has_ckpt_at_end)
        let mut path_nodes: Vec<(usize, usize, Option<Arc<GdnCheckpoint>>)> = Vec::new();
        let mut best_blocks = 0usize;
        let mut best_ckpt: Option<Arc<GdnCheckpoint>> = None;

        while pos_blocks < max_blocks {
            let key = Self::block_key(&tokens[pos_blocks * KV_PAGE_SIZE..]);
            let next_id = self.nodes[cur]
                .as_ref()
                .and_then(|n| n.children.get(&key).copied());
            let Some(nid) = next_id else {
                break;
            };
            let node = self.nodes[nid].as_mut().unwrap();
            if matches!(node.pages, NodePages::Host(_)) && gpu.is_none() {
                break;
            }
            node.last_access = now;
            let nblocks = node.pages.len();
            let mut matched = 0usize;
            while matched < nblocks && pos_blocks + matched < max_blocks {
                let a = &node.tokens[matched * KV_PAGE_SIZE..(matched + 1) * KV_PAGE_SIZE];
                let b = &tokens[(pos_blocks + matched) * KV_PAGE_SIZE
                    ..(pos_blocks + matched + 1) * KV_PAGE_SIZE];
                if a == b {
                    matched += 1;
                } else {
                    break;
                }
            }
            if matched == 0 {
                break;
            }
            pos_blocks += matched;
            let ckpt_here = if matched == nblocks {
                node.gdn_ckpt.as_ref().map(Arc::clone)
            } else {
                None
            };
            path_nodes.push((nid, matched, ckpt_here.clone()));
            if matched == nblocks {
                if let Some(ckpt) = ckpt_here {
                    best_blocks = pos_blocks;
                    best_ckpt = Some(ckpt);
                } else if mode == MatchMode::Any {
                    best_blocks = pos_blocks;
                }
                cur = nid;
            } else {
                if mode == MatchMode::Any {
                    best_blocks = pos_blocks;
                }
                break;
            }
        }

        let keep_blocks = if mode == MatchMode::NeedGdn {
            best_blocks
        } else {
            pos_blocks
        };
        if keep_blocks == 0 {
            return PrefixMatch {
                matched_tokens: 0,
                pages: Vec::new(),
                gdn_ckpt: None,
            };
        }

        // First pin all already-resident VRAM pages along the kept path so restoring any
        // host-offloaded descendant can never evict an ancestor we need.
        let mut pinned_vram: Vec<u32> = Vec::new();
        let mut rem = keep_blocks;
        for &(nid, take, _) in &path_nodes {
            if rem == 0 {
                break;
            }
            let use_n = take.min(rem);
            if let Some(NodePages::Vram(ps)) = self.nodes[nid].as_ref().map(|n| &n.pages) {
                for &p in &ps[..use_n] {
                    pool.pin(p);
                    pinned_vram.push(p);
                }
            }
            rem -= use_n;
        }

        // Now materialize pages in order, restoring any host-offloaded nodes back to VRAM.
        let mut result_pages = Vec::with_capacity(keep_blocks);
        let mut valid_blocks = 0usize;
        let mut valid_ckpt: Option<Arc<GdnCheckpoint>> = None;
        let mut rem = keep_blocks;
        let mut restored_ok = true;
        for &(nid, take, ref ckpt) in &path_nodes {
            if rem == 0 {
                break;
            }
            let use_n = take.min(rem);
            let is_host = matches!(self.nodes[nid].as_ref().map(|n| &n.pages), Some(NodePages::Host(_)));
            if is_host {
                let Some(gpu) = gpu else {
                    restored_ok = false;
                    break;
                };
                // Take the host pages temporarily while allocating VRAM pages.
                let host_pages = match std::mem::replace(
                    &mut self.nodes[nid].as_mut().unwrap().pages,
                    NodePages::Vram(Vec::new()),
                ) {
                    NodePages::Host(h) => h,
                    _ => unreachable!(),
                };
                let host_bytes: usize = host_pages.iter().map(HostKvPage::bytes).sum();
                let mut new_vram = Vec::with_capacity(host_pages.len());
                for hp in &host_pages {
                    if let Some(pid) = pool.alloc_page_with_offload(gpu, self) {
                        pool.write_page_from_host(gpu, pid, hp);
                        pool.mark_radix(pid);
                        new_vram.push(pid);
                    } else {
                        // Out of VRAM pages: roll back partial allocation and keep node in host RAM.
                        for &p in &new_vram {
                            pool.in_radix[p as usize] = false;
                            pool.unpin(p);
                        }
                        self.nodes[nid].as_mut().unwrap().pages = NodePages::Host(host_pages);
                        restored_ok = false;
                        break;
                    }
                }
                if !restored_ok {
                    break;
                }
                // `alloc_page_with_offload` pinned every allocated page with ref_count = 1;
                // unpin any trailing blocks beyond `use_n` (they remain owned by radix).
                for &p in &new_vram[use_n..] {
                    pool.unpin(p);
                }
                result_pages.extend_from_slice(&new_vram[..use_n]);
                self.nodes[nid].as_mut().unwrap().pages = NodePages::Vram(new_vram);
                self.host_offload_used = self.host_offload_used.saturating_sub(host_bytes);
                self.host_restores += 1;
            } else if let Some(NodePages::Vram(ps)) = self.nodes[nid].as_ref().map(|n| &n.pages) {
                result_pages.extend_from_slice(&ps[..use_n]);
            }
            valid_blocks += use_n;
            if ckpt.is_some() && use_n == take {
                valid_ckpt = ckpt.clone();
            }
            rem -= use_n;
        }

        if !restored_ok {
            // Unpin any pre-pinned VRAM pages beyond `valid_blocks`.
            for &p in &pinned_vram {
                if !result_pages.contains(&p) {
                    pool.unpin(p);
                }
            }
            if mode == MatchMode::NeedGdn && valid_ckpt.is_none() {
                for &p in &result_pages {
                    pool.unpin(p);
                }
                return PrefixMatch {
                    matched_tokens: 0,
                    pages: Vec::new(),
                    gdn_ckpt: None,
                };
            }
        } else {
            valid_ckpt = best_ckpt;
        }

        PrefixMatch {
            matched_tokens: result_pages.len() * KV_PAGE_SIZE,
            pages: result_pages,
            gdn_ckpt: if valid_blocks > 0 { valid_ckpt } else { None },
        }
    }

    /// Insert a `KV_PAGE_SIZE`-aligned prefix (full pages `pages[..nblocks]`) and an
    /// optional GDN checkpoint at the end of those `nblocks * KV_PAGE_SIZE` tokens.
    pub fn insert_prefix(
        &mut self,
        tokens: &[u32],
        pages: &[u32],
        gdn_ckpt: Option<Arc<GdnCheckpoint>>,
        pool: &mut KvPool,
    ) {
        let nblocks = (tokens.len() / KV_PAGE_SIZE).min(pages.len());
        if nblocks == 0 {
            return;
        }
        self.clock += 1;
        let now = self.clock;
        let mut cur = 0usize;
        let mut pos_blocks = 0usize;

        while pos_blocks < nblocks {
            let key = Self::block_key(&tokens[pos_blocks * KV_PAGE_SIZE..]);
            let next_id = self.nodes[cur]
                .as_ref()
                .and_then(|n| n.children.get(&key).copied());
            let Some(nid) = next_id else {
                // Insert new leaf with remaining blocks.
                let rem_toks = tokens[pos_blocks * KV_PAGE_SIZE..nblocks * KV_PAGE_SIZE].to_vec();
                let rem_pages = pages[pos_blocks..nblocks].to_vec();
                for &p in &rem_pages {
                    pool.mark_radix(p);
                }
                let leaf = RadixNode {
                    tokens: rem_toks,
                    pages: NodePages::Vram(rem_pages),
                    gdn_ckpt: None,
                    children: HashMap::new(),
                    parent: Some(cur),
                    last_access: now,
                };
                let leaf_id = self.alloc_node(leaf);
                self.nodes[cur]
                    .as_mut()
                    .unwrap()
                    .children
                    .insert(key, leaf_id);
                if let Some(ckpt) = gdn_ckpt {
                    self.attach_checkpoint(leaf_id, ckpt);
                    self.trim_gdn_ckpts();
                }
                self.debug_assert_ckpt_count();
                return;
            };

            let node_nblocks = self.nodes[nid].as_ref().unwrap().pages.len();
            let mut matched = 0usize;
            {
                let node = self.nodes[nid].as_ref().unwrap();
                while matched < node_nblocks && pos_blocks + matched < nblocks {
                    let a = &node.tokens[matched * KV_PAGE_SIZE..(matched + 1) * KV_PAGE_SIZE];
                    let b = &tokens[(pos_blocks + matched) * KV_PAGE_SIZE
                        ..(pos_blocks + matched + 1) * KV_PAGE_SIZE];
                    if a == b {
                        matched += 1;
                    } else {
                        break;
                    }
                }
            }
            if matched < node_nblocks {
                self.split_node(nid, matched);
            }
            pos_blocks += matched;
            self.nodes[nid].as_mut().unwrap().last_access = now;
            if pos_blocks == nblocks {
                if let Some(ckpt) = gdn_ckpt {
                    self.attach_checkpoint(nid, ckpt);
                    self.trim_gdn_ckpts();
                }
                self.debug_assert_ckpt_count();
                return;
            }
            cur = nid;
        }
    }

    fn trim_gdn_ckpts(&mut self) {
        while self.gdn_ckpt_count > self.max_gdn_ckpts {
            let victim = self
                .nodes
                .iter()
                .enumerate()
                .skip(1)
                .filter_map(|(id, n)| {
                    let n = n.as_ref()?;
                    n.gdn_ckpt.as_ref().map(|_| (id, n.last_access))
                })
                .min_by_key(|&(_, ts)| ts)
                .map(|(id, _)| id);
            let Some(vid) = victim else { break };
            self.clear_checkpoint(vid);
        }
        self.debug_assert_ckpt_count();
    }

    fn trim_host_offload(&mut self, keep_free: usize) {
        while self.host_offload_used.saturating_add(keep_free) > self.host_offload_budget {
            let victim = self
                .nodes
                .iter()
                .enumerate()
                .skip(1)
                .filter_map(|(id, n)| {
                    let n = n.as_ref()?;
                    if !n.children.is_empty() {
                        return None;
                    }
                    matches!(n.pages, NodePages::Host(_)).then_some((id, n.last_access))
                })
                .min_by_key(|&(_, ts)| ts)
                .map(|(id, _)| id);
            let Some(vid) = victim else {
                break;
            };
            let key = Self::block_key(&self.nodes[vid].as_ref().unwrap().tokens);
            let parent = self.nodes[vid].as_ref().unwrap().parent;
            if let Some(pid) = parent
                && let Some(pnode) = self.nodes[pid].as_mut()
            {
                pnode.children.remove(&key);
            }
            self.free_node(vid);
        }
    }

    fn evict_one_inner(&mut self, pool: &mut KvPool, gpu: Option<&Gpu>) -> bool {
        let victim = self
            .nodes
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(id, n)| {
                let n = n.as_ref()?;
                if !n.children.is_empty() {
                    return None;
                }
                let NodePages::Vram(ps) = &n.pages else {
                    return None;
                };
                if ps.iter().any(|&p| pool.ref_counts[p as usize] > 0) {
                    return None;
                }
                Some((id, n.last_access))
            })
            .min_by_key(|&(_, ts)| ts)
            .map(|(id, _)| id);
        let Some(vid) = victim else {
            return false;
        };

        let vram_pages = match &self.nodes[vid].as_ref().unwrap().pages {
            NodePages::Vram(ps) => ps.clone(),
            NodePages::Host(_) => unreachable!(),
        };

        // Try offloading to host RAM before discarding VRAM pages.
        if self.host_offload_budget > 0
            && let Some(gpu) = gpu
        {
            let host_pages: Vec<HostKvPage> = vram_pages
                .iter()
                .map(|&p| pool.read_page_to_host(gpu, p))
                .collect();
            let bytes: usize = host_pages.iter().map(HostKvPage::bytes).sum();
            for &p in &vram_pages {
                debug_assert!(pool.in_radix[p as usize]);
                debug_assert!(!pool.free_pages.contains(&p));
                pool.in_radix[p as usize] = false;
                pool.free_pages.push(p);
            }
            if bytes <= self.host_offload_budget {
                self.trim_host_offload(bytes);
                if self.host_offload_used.saturating_add(bytes) <= self.host_offload_budget {
                    self.nodes[vid].as_mut().unwrap().pages = NodePages::Host(host_pages);
                    self.host_offload_used += bytes;
                    self.host_offloads += 1;
                    return true;
                }
            }
            let key = Self::block_key(&self.nodes[vid].as_ref().unwrap().tokens);
            let parent = self.nodes[vid].as_ref().unwrap().parent;
            if let Some(pid) = parent
                && let Some(pnode) = self.nodes[pid].as_mut()
            {
                pnode.children.remove(&key);
            }
            self.free_node(vid);
            return true;
        }

        let key = Self::block_key(&self.nodes[vid].as_ref().unwrap().tokens);
        let parent = self.nodes[vid].as_ref().unwrap().parent;
        for &p in &vram_pages {
            debug_assert!(pool.in_radix[p as usize]);
            debug_assert!(!pool.free_pages.contains(&p));
            pool.in_radix[p as usize] = false;
            pool.free_pages.push(p);
        }
        if let Some(pid) = parent
            && let Some(pnode) = self.nodes[pid].as_mut()
        {
            pnode.children.remove(&key);
        }
        self.free_node(vid);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_quant_sizing_and_auto_policy() {
        let f16 = KvPool::bytes_for(10, 512, 2, 256, KvQuant::F16);
        let q8 = KvPool::bytes_for(10, 512, 2, 256, KvQuant::Q8);
        // Q8 must save nearly half (~49%) of KV VRAM.
        assert!(q8 * 100 < f16 * 52, "f16={f16}, q8={q8}");

        // 8 GiB VRAM at 8192 ctx -> Auto picks Q8.
        assert_eq!(
            KvQuantMode::Auto.resolve(8 << 30, 10, 512, 2, 256),
            KvQuant::Q8
        );
        // 24 GiB VRAM at 2048 ctx -> Auto keeps F16.
        assert_eq!(
            KvQuantMode::Auto.resolve(24 << 30, 10, 128, 2, 256),
            KvQuant::F16
        );
        // Explicit overrides always win.
        assert_eq!(
            KvQuantMode::F16.resolve(4 << 30, 10, 512, 2, 256),
            KvQuant::F16
        );
        assert_eq!(
            KvQuantMode::Q8.resolve(80 << 30, 10, 64, 2, 256),
            KvQuant::Q8
        );
    }
}

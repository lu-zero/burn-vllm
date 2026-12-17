# NemoChonk oracle ledger, tolerance policy and open questions

Status 2026-12-17: **no pinned reference implementation of NemoChonk exists.** Nothing in
transformers or vLLM is known, no modeling code ships with the weights, and the vllm.cpp
peer has no roadmap row. This document is the ledger that says what the port can prove
without one, what it cannot, and what would unlock end-to-end parity. It is owned by the
oracle-spec package (F5) and must stay current: a claim that moves from "unverified" to
"verified" (or the reverse) changes this file in the same commit.

The per-op numeric contract lives in [`kernel-specs.md`](kernel-specs.md) §7. This file
covers the claims, the tolerances, the open questions and the dump/harness format.

Metadata sources: `params.json`, `consolidated.safetensors.index.json`, `tekken.json` and
the readable header of shard 1 of
`NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL`. Two shards are 0-byte and shard 4 is sparse,
so only shard 1's header is available; no full weights exist locally. No weights or
model data are committed to this repository.

## 1. Claim levels

| level | claim | a pass proves | a pass does not prove |
|---|---|---|---|
| L0 | loads | names, shapes and the 72-slot plan are consistent, every index tensor is consumed exactly once, the tokenizer loads | any numerics |
| L1 | runs | the f32 CPU forward executes on a real checkpoint without NaN/Inf, is deterministic, prefill == per-token, MTP speculative greedy == plain greedy | that the output is what the released model would produce |
| L2-op | per-op parity | each op matches the formula and tolerance written in §7, plus its invariants and negative controls | that the written formula is the model's formula |
| L2-e2e | end-to-end logits parity | the whole model matches a pinned oracle (cosine >= 0.999 on a fixed prompt, then greedy 32/32) | - |

No benchmark or parity claim without the matching level. L1 proves "runs", not "correct".
L2-op proves "matches our spec", not "matches the model": the spec itself is a set of
readings (§5) until an oracle exists.

## 2. The ledger

Status values:

- **VERIFIED** - checked against released metadata (params.json, index, header) and
  recorded here.
- **CHECKABLE** - no external oracle needed; a test we can write today decides it.
- **READING** - only a chosen interpretation can be tested (§5). The test proves the
  implementation matches the reading, not the reading matches the model.
- **BLOCKED** - needs an oracle (§4); do not claim it.

| # | claim | status | evidence today | what unlocks |
|---|---|---|---|---|
| 1 | `hybrid_layer_pattern` is a 72-entry component list; `E` decorates the preceding `M`/`*` slot, so the 44 populated layer ids are the non-`E` positions | VERIFIED | index: the 44 `layers.N` ids equal the 44 non-`E` pattern positions; counts `M=32,E=28,*=8,-=4` equal GDP=32, MoE=28, DSA=8, dense FFN=4 tensor groups | - |
| 2 | The 8 DSA layers are `{5,12,21,30,39,48,57,64}` | VERIFIED | `attention.indexer.*` exists on exactly those layers; they equal the `*` positions and the `full` entries of `dsa.sharing` | - |
| 3 | No KV/indexer sharing is exercised by this checkpoint | VERIFIED | every attention slot is `full`; the 64 `off` entries are non-attention slots | a checkpoint with `off` attention slots |
| 4 | Attention geometry: 16 q heads x 256, 1 KV head x 256, no per-head q/k norm tensors | VERIFIED | shard 1 header: `wq [4096,3072]`, `wk/wv [256,3072]`, `wo [3072,4096]`; no `attention.q_norm`/`k_norm` in the index | - |
| 5 | GDP geometry: 24 heads, qk 128, v 64, conv k=4, 3 Householders, 3 betas | VERIFIED shapes / READING meaning | `wq [3072,3072]`, `wk [9216,3072]`=3x24x128, `wv [4608,3072]`=3x24x64, `w_beta [72,3072]`=3x24, `A_log/dt_bias [24]`, `o_norm [1536]`=24x64, `wo_gate [1536,3072]`, `wo [3072,1536]`, conv `[*,4]` | model code or e2e oracle for the recurrence |
| 6 | MoE geometry: 512 experts, top-10, latent 768, expert hidden 4096, one shared expert, squared-ReLU latent path | VERIFIED shapes / READING semantics | params.json; shard 1: `shared_experts.w1 [4096,3072]`, `routed_expert_up_proj [3072,768]`, `down_proj [768,3072]`, `routed_expert_norm [768]`, `gate [512,3072]`, `router_biases [512]`, `experts.0.w1 U8 [4096,384]` + scale `[4096,24]`, `w2 [768,2048]` + `[768,128]` | e2e oracle |
| 7 | Embeddings `[262144,3072]`, untied output head | VERIFIED (params) | params.json (`vocab_size`, `dim`, `tied_embeddings:false`) + index names; no readable shard header | full shards (header cross-check) |
| 8 | Every index tensor is mapped and consumed exactly once | CHECKABLE | 60,861 index entries; the plan's inventory validator is the test | - |
| 9 | `metadata.total_size` 63,283,851,710 is the real byte count | BLOCKED | index metadata only; two shards are missing | complete shards (sum of headers + data) |
| 10 | MXFP4 experts: U8 E2M1 pairs with a separate U8 E8M0 scale per 32 values | VERIFIED layout | `[4096,384]`=4096x768/2 plus `[4096,24]`=768/32; `[768,2048]`=768x4096/2 plus `[768,128]` | - |
| 11 | Nibble order: low nibble is the even element | READING | none; probe against ggml `dequantize_row_mxfp4` and mistral.rs | e2e oracle (both probes can be wrong) |
| 12 | E8M0 scale is `2^(e-127)` | READING | OCP MX definition; no readable expert scale data yet | e2e oracle |
| 13 | F32 block scales are exact powers of two, positive, stored as the scale (not an exponent) | VERIFIED (sample) | all 8 fully readable `*qscale_weight` tensors: every value an exact power of two, range 2^-71..2^-9, no zeros | complete shards (check all 141 F32 tensors) |
| 14 | Effective weight is `bf16(w) * qscale` | READING | shape `[rows, cols/32]` and the power-of-two property | e2e oracle |
| 15 | The BF16 weights were fake-quantized to E4M3 (low mantissa bits zero, E4M3 exponent range) | CHECKABLE | not yet run: no BF16 weight is fully readable in shard 1 | complete shards |
| 16 | Activation quantization (`qdynamic_act`, E4M3 + UE8M0 per 32) is not part of the f32 reference | READING | params.json; phase 1 is f32 by plan | e2e oracle |
| 17 | KV cache is f32 in phase 1 | READING (contradiction) | `dsa.fp8_kv_cache:true` vs `quantization.quantize_kv_a:false` | model code; see Q13 |
| 18 | Tekken structure: 1000 specials at ids 0..999; 261,144 vocab entries with contiguous raw ranks 0..261143 mapping to ids rank+1000; unique byte strings | VERIFIED | read from tekken.json directly | - |
| 19 | `encode(token_bytes(id)) == id` for all 262,144 ids | CHECKABLE | - | - |
| 20 | Pre-tokenizer regex semantics match Tekken | CHECKABLE (real oracle) | `config.pattern` is in the file; mistral-common implements Tekken independently | - |
| 21 | Tokenizer correctness overall | CHECKABLE (real oracle) | Tekken is a released format with independent implementations (mistral-common, mistral.rs, llama.cpp) - the only component with a non-circular oracle today | - |
| 22 | Each op matches §7 within tolerance | CHECKABLE | f64 references and negative controls | - |
| 23 | Each §7 formula is the model's formula | BLOCKED | readings only (§5) | oracle (§4) |
| 24 | Structural invariants: Householder product contraction, write weights sum to 1, retention bounds, conv causality, KV rewind, `qscale==1` identity, dot == dequant-then-dot | CHECKABLE | - | - |
| 25 | Prefill == per-token decode | CHECKABLE | - | - |
| 26 | Determinism across runs | CHECKABLE | - | - |
| 27 | MTP speculative greedy == plain greedy | CHECKABLE | - | - |
| 28 | MTP acceptance rate | BLOCKED | - | oracle; not a correctness claim |
| 29 | Router formula (normalized sigmoid, bias in score space, top-10, routed scale 3.16) | READING | params.json field names + shapes | e2e oracle |
| 30 | Real-input expert choices | BLOCKED | - | oracle that exposes router ids |
| 31 | DSA indexer formula | READING | prior art only: `src/hy4_indexer.rs`, the kolibri indexer in vllm.cpp | e2e oracle |
| 32 | Real-input DSA selected-key sets | BLOCKED | - | oracle that exposes selected indices |
| 33 | `topk >= context` makes DSA equal dense causal attention | CHECKABLE | - | - |
| 34 | Wide-residual read/write/discount formulas | READING | names + `[3]` logits | e2e oracle |
| 35 | MTP input wiring (eh_proj concat, norms, depth reuse) | READING | shapes only | e2e oracle |
| 36 | Image-text alignment | BLOCKED | ViT inventory/shapes only; deferred by plan | a VLM oracle + preprocessing reference |
| 37 | End-to-end logits | **BLOCKED** | - | §4 |
| 38 | Golden regression against our own reference | CHECKABLE | - | proves consistency only, never correctness |

## 3. Tolerance policy

### 3.1 Quantities

For two f32 tensors `a` (ours) and `r` (reference), same shape:

- `err_i = |a_i - r_i|`, `rel_i = err_i / max(|r_i|, |a_i|, 1e-12)`.
- elementwise pass: `err_i <= rel * |r_i| + atol` for every `i` (`rel`/`atol` are the
  `rel`/`abs` fields of `Tolerance` in the harness).
- reported: `max_abs`, `max_rel`, cosine similarity, and relative L2
  `||a-r|| / max(||r||, 1e-12)`.
- A tensor that is all zero in the reference must be all zero in ours (a small non-zero
  output is not a pass just because the absolute error is small).
- Any NaN or Inf is a failure, in either tensor.

### 3.2 Classes and thresholds

| class | rel | atol | when |
|---|---|---|---|
| per-op f64 reference | 1e-4 | 1e-6 | every new op vs its f64 reference (`kernel-specs.md` §7), short sequences |
| quantized dot | 1e-5 | 1e-6 | MXFP4/FP8 dot vs dequant-then-dot; bit-exact when the accumulation order is identical |
| prefill vs per-token | 0 (exact) | 0 | scalar per-token loop with the same operation order (L1 requirement) |
| prefill vs per-token, batched | 1e-5 | 1e-6 | only when the batched path reassociates reductions; the path must be named in the report |
| determinism | 0 (byte-identical dumps) | - | two runs, same host, same thread count |
| KV rewind | 0 (exact state) | - | snapshot restore |
| MTP vs plain greedy | exact token ids | - | 32 tokens; a mismatch is a failure, not a tolerance |
| golden regression | 0 (byte-identical to the pinned golden) | - | a refactor that must not change results |
| L2-e2e | cosine >= 0.999, then greedy 32/32 | - | only when an oracle is unlocked |

Notes:

- 1e-4 is the frozen contract from the plan (§3.4). It is far above f32 roundoff for a
  3072-term dot (~1e-6), so it catches a wrong formula, not just a different order.
- Recurrences (GDP, wide residual) accumulate error with sequence length. Per-op parity is
  claimed for short sequences (T <= 8) only; long runs are judged by the invariant and
  stability tests (contraction, weights summing to 1, retention bounds, no blow-up over
  1000 steps), not by a 1e-4 parity number.
- No cross-host or cross-thread-count bit-exactness is claimed. The same-host,
  same-thread-count bit-exact rule follows `CONTRIBUTING.md` ("Numerics").
- A tolerance is evidence, not a knob: changing one requires a spec change in §7 of
  `kernel-specs.md`, a reason, and a ledger entry.

### 3.3 What counts as a failure

Any of the following fails a gate:

1. NaN or Inf anywhere in a dump or output.
2. An elementwise tolerance violation, a shape/length mismatch, or a missing/extra dump
   tensor.
3. Nondeterminism between two runs on the same host.
4. An invariant violation: non-power-of-two block scale, write weights not summing to 1,
   retention outside its bound, a selected key outside `[0, pos]`, a duplicate key, a
   conv output depending on a future token, a rewind that does not restore exactly.
5. A golden regression diff that is not explained by an intentional, spec-recorded
   change.
6. A tolerance that was loosened without a spec change.
7. A claimed level without its evidence. **A test that skips because a checkpoint or
   oracle is absent is not a pass** - it is reported as skipped/unverified.

## 4. Oracle unlock criteria

L2-e2e is unlocked only by one of:

1. **Upstream implementation** in transformers or vLLM. Pin the exact commit SHA and the
   weight identity: sha256 of `params.json`, `consolidated.safetensors.index.json` and at
   least one shard header, plus the `metadata.total_size`. A branch name or a "latest" is
   not a pin.
2. **A reference shipped with the weights** in a future checkpoint revision
   (`modeling_*.py`, a conversion script, or a published logits fixture). Pin the file
   hashes.
3. **A community GGUF + llama.cpp path.** Pin the llama.cpp commit and the GGUF sha256;
   compare logits or greedy tokens through the same prompt and tokenizer.

Non-qualifying evidence, on its own: a magnet link or BitTorrent info hash (no pinned
weights, no code); the `.nfo` marketing sheet; model-card claims; another model's outputs;
a paper without released code; a corroborating shape or a second reading of the same
metadata; our own reference implementation (it is circular - it proves consistency, not
correctness).

When unlocked: first cosine >= 0.999 against oracle logits on one fixed prompt, then
greedy 32/32 token match. Per-component comparisons (router ids, selected key sets,
indexer scores, MTP acceptance) come after the logits gate and are recorded in §2.

The tokenizer is the exception: Tekken is a released format with an independent reference
(mistral-common), so it is verified without a model oracle and that result carries no
weight for the rest of the model.

## 5. Open questions and chosen readings

Each entry: the question, the evidence, the chosen reading that the implementing package
must follow, the invariant that stays true if the reading is later corrected, and the
file that owns it. A later correction must stay local to that file.

| id | question | evidence | chosen reading | invariant / test | owner |
|---|---|---|---|---|---|
| Q1 | 72-slot pattern to layer ids | counts and position sets match exactly | `E` decorates the preceding `M`/`*`; layer id = pattern position of the non-`E` component | counts asserted; 1:1 mapping fails at position 6 (empty layer) | F2 |
| Q2 | RoPE presence, placement, dimension | `rope_theta 1e4`, `max_position_embeddings 1M`, `nope:"nope"`, DSA `rope_head_dim:0`, `match_nope:true` | main attention applies NeoX half-split RoPE over all 256 dims at theta 1e4 to q and k; the indexer has no RoPE | rotation preserves q/k norm; pos 0 is identity | C1/C2 |
| Q3 | attention scale and softmax domain | head_dim 256, DSA top-k | softmax over the selected key set only (including self), scale 1/16 | selected set = all keys -> equals dense causal attention bit-exactly | C1 |
| Q4 | indexer norm type and score formula | `q_input_norm` and `k_norm` carry biases; `weights_proj [4,3072]`; prior art | norms are LayerNorm (mean-centered) with eps 1e-6; `q = fp8_block_matvec(wq_b, qscale, xn)`; `k = k_norm(wk @ xn)`; `w_h = weights_proj[h] · x`; `score_j = sum_h w_h * relu(q_h · k_j)`; top-2048, ties to lower index, no forced self | set size `min(topk, pos+1)`, distinct, in range; `topk >= ctx` equals dense | C2 |
| Q5 | GDP recurrence | shapes 3x k/v/beta; GDN/Mamba2 prior art; DeltaProduct | `g = exp(-exp(A_log) * softplus(w_decay x + dt_bias))`; `S <- g S`; then for i=0,1,2 `S <- S(I - beta_i k_i k_i^T) + beta_i k_i v_i^T` with `beta_i = sigmoid(w_beta_i x)`, normalized `k_i`; output `S^T q`, per-head RMSNorm over 64, times `silu(wo_gate x)`, then `wo` | with beta=0, decay only; with v=0 and beta in (0,1), Frobenius norm non-increasing; conv is causal; 1 Householder reduces to the GDN delta rule (§3b); rewind exact | C3 |
| Q6 | router details | `NORMALIZED_SIGMOID`, `router_bias_space:"score"`, `routed_scale 3.16`, `gate [512,3072]`, `router_biases [512]` | `s = sigmoid(gate x)`; selection by `s + bias`; weights = normalize(`s` of the selected) x 3.16 (bias for selection only, DeepSeek style) | zero bias makes both readings equal; weights sum to 3.16; ties to lower id | C4 |
| Q7 | shared-expert gate | `gate` has exactly 512 rows (no `n+1` shared row) | the shared expert is added ungated, weight 1 | row-count assertion; removing the shared expert changes the output | C4 |
| Q8 | latent expert norm placement | `routed_expert_norm [768]`, `expert_latent_rms_norm:true` | RMSNorm over the 768-dim expert output before `up_proj` | norm is applied exactly once; `up_proj` input has unit RMS | C4 |
| Q9 | shortcut MoE reader | `shortcut_moe_reader.read_logit [3]` on main MoE layers only, absent in MTP (which has no wide residual) | the MoE input is read from the wide-residual streams through this second reader after `shortcut_moe_pre_norm`, while `ffn_connection` handles the sublayer write | MTP has no reader; a plain-residual mode reads stream 0 only | C4/C6 |
| Q10 | wide-residual formulas | `[3]` read/write/retention logits, init 0.999, max_forget 0.1 | read p=softmax(read_logit); write u=softmax(write_logit); retention `r_s = 1 - max_forget*sigmoid(-retention_logit_s)`; `S_s <- r_s S_s + u_s y` | p and u sum to 1; r in [0.9,1]; 1000-step stability; one stream reproduces a plain residual; embedding initializes stream 0, streams 1-2 zero (`wide_embedding:false`) | C6 |
| Q11 | MTP wiring | `mtp_linear [3072,6144]`, `mtp_norm{,_e,_h}`, depth 3, n_layers 1, no connection tensors | `z = mtp_linear([mtp_norm_e(embed(tok)); mtp_norm_h(h)])`, then the MTP block, then `mtp_norm`; the same layer runs depth times, each on the previous draft; the main output head is reused | speculative greedy == plain greedy (32/32); hidden-size assertions | C7 |
| Q12 | block order and connection placement | one norm + one connection group per sublayer | pre-norm: `h = conn.read(); y = op(norm(h)); conn.write(y)`; mixer then ffn, each with its own connection | sublayer count == connection group count; removing a connection changes the output | C8 |
| Q13 | KV cache dtype | `dsa.fp8_kv_cache:true` vs `quantize_kv_a:false` | f32 KV in phase 1 (dequantize first, per plan §5); FP8 only after parity | f32 and fp8 paths agree within activation-quant error; contradiction recorded | C1 |
| Q14 | embedding scaling | no field in params.json | no `sqrt(dim)` scaling (Mistral-style), unlike Olmicro | `--dump-config` records the reading; an oracle settles it | C8 |
| Q15 | MXFP4 nibble order | none | low nibble = even element | probe against ggml and mistral.rs; e2e settles | F6 |
| Q16 | FP8 qscale application | sample scales are powers of two | `w_eff = bf16(w) * qscale`, per row per 32-input block | `qscale==1` identity; non-power-of-two rejected | F7 |
| Q17 | vision token ids and image path | ids 10/12/13, patch 14, image 1540, merge 2 | deferred; inventory only | - | C10 |
| Q18 | scope of the squared-ReLU tanh clamp | `ffn_type:"squared_relu"`, `squared_relu_tanh_clamp_scale:16` are model-level; no per-expert field | the clamp applies to every squared-ReLU activation (dense FFN, shared expert, routed experts, MTP) | for `h <= 0` the result is 0, the result is bounded by 256, and the dense boundary values match §7.5 | C5/C4 |

## 6. NEMO_DUMP format and conformance harness

`NEMO_DUMP=<dir>` writes one tensor per file, qwen35 style:

- filename `{step:02}_{name}.f32`, `step` a decimal counter starting at 0, `name` from
  `[a-z0-9_.-]` (an optional `_t<idx>` suffix marks a token inside a batched prefill).
- payload: raw little-endian f32, no header, no shape; length is a multiple of 4.
- a dump directory is a flat set of files; the same `(step, name)` pair must not repeat.
- the writer owns production (`src/nemochonk/mod.rs`, F4); this document fixes the format
  and `src/nemochonk/selftest.rs` (F5) consumes it.

The harness (`src/nemochonk/selftest.rs`) loads two dump directories and compares them
tensor by tensor, matching by `(step, name)`:

- `load_dir(path)` rejects truncated files (length not a multiple of 4) and duplicate
  names;
- `compare(a, b, Tolerance)` reports per tensor `max_abs`, `max_rel`, cosine and the
  pass/fail flag; missing or extra tensors are failures;
- `Tolerance::PER_OP`, `SELF_CONSISTENCY`, `QUANTIZED_DOT` and `EXACT` are the classes of
  §3.2; any NaN/Inf fails;
- the intended uses: `NEMO_DUMP` on a prefill run vs a per-token run (class
  `SELF_CONSISTENCY` or `EXACT`), two runs for determinism (`EXACT`), a run against the
  pinned golden (`EXACT`), and a layer-by-layer diff against an oracle dump when one
  exists (`PER_OP`).

The golden dumps themselves are model-derived data: they are **not committed**. They are
regenerated from a pinned checkpoint into a cache directory and identified by the
checkpoint hash plus the dump manifest (tensor names and file hashes).

## 7. Golden regression policy

Our own f32 reference is the regression oracle until §4 is satisfied. It proves that a
change did not alter the output, not that the output is right. A golden is:
byte-identical dumps from a pinned checkpoint, prompt and thread count; a refactor that
must not change results is compared `EXACT`; an intentional reduction-order change is a
spec change, regenerates the golden in the same commit, and is compared with `PER_OP`
while the reason is recorded. Goldens live outside the repository.

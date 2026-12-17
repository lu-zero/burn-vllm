# NemoChonk oracle ledger, tolerance policy and open questions

Status 2026-12-17: **a reference implementation is pinned.**
`mistral/Mistral5-NemoChonk-Preview` was cloned at commit `16916ca` (the single
"NEMOCHONK!!" commit of a vLLM fork); the pinned wheel commit is
`5443de9e975463966b139b7d0432f074b3f0cfc2` (its README.md:163). It is an oracle for
formulas, layouts and wiring, not for logits: those still need the ~58 GiB checkpoint
and a Blackwell/Hopper GPU with the pinned build, and weight identity still needs the
HF sha256 plus params/index hashes (§4). This document is the ledger that says what the
port can prove, what it cannot, and what would unlock end-to-end parity. It is owned by
the oracle-spec package (F5) and must stay current: a claim that moves between levels
changes this file in the same commit.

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
L2-op proves "matches our spec"; a REFERENCE tag (§2) adds that the spec is the pinned
code's formula, and still not that the released weights produce it.

## 2. The ledger

Status values:

- **VERIFIED** - checked against released metadata (params.json, index, header) and
  recorded here.
- **REFERENCE** - checked against the pinned upstream code
  (`mistral/Mistral5-NemoChonk-Preview@16916ca`, wheel `5443de9e...`). A pass means our
  formula, order, layout or wiring is what that code implements; it does not identify the
  weights or prove logits. On this host the reference is SOURCE-ONLY: its kernels are
  Triton/CUDA for Blackwell SM100/SM103 or Hopper SM90, so nothing runs it on CPU-aarch64.
  The parts that are runnable anywhere are the config and layer-pattern parsers, the
  weight-name/quant mapping, the tokenizer through mistral-common, and in principle the
  PyTorch Pixtral vision tower.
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
| 24 | Structural invariants: Householder product contraction, read factors in `(0,1)` and write factors in `(0,2)`, retention bounds, conv causality, KV rewind, `qscale==1` identity, dot == dequant-then-dot | CHECKABLE | - | - |
| 25 | Prefill == per-token decode | CHECKABLE | - | - |
| 26 | Determinism across runs | CHECKABLE | - | - |
| 27 | MTP speculative greedy == plain greedy | CHECKABLE | - | - |
| 28 | MTP acceptance rate | BLOCKED | - | oracle; not a correctness claim |
| 29 | Router formula (normalized sigmoid, bias in score space, top-10, routed scale 3.16) | READING | params.json field names + shapes | e2e oracle |
| 30 | Real-input expert choices | BLOCKED | - | oracle that exposes router ids |
| 31 | DSA indexer formula | REFERENCE | `indexer.py:606-704` (q normed, K and head weights from the raw input, `(head_dim*n_heads)^-0.5` in the weights) | weight identity (e2e oracle) |
| 32 | Real-input DSA selected-key sets | BLOCKED | - | oracle that exposes selected indices |
| 33 | `topk >= context` makes DSA equal dense causal attention | CHECKABLE | - | - |
| 34 | Wide-residual read/write/discount formulas | REFERENCE | `wide_residual.py:176-202,433-484` (sigmoid read, 2*sigmoid write, sigmoid readout, retention, embedding repeated) | weight identity (e2e oracle) |
| 35 | MTP input wiring (eh_proj concat, norms, depth reuse) | READING | shapes only | e2e oracle |
| 36 | Image-text alignment | BLOCKED | ViT inventory/shapes only; deferred by plan | a VLM oracle + preprocessing reference |
| 37 | End-to-end logits | **BLOCKED** | the pinned reference code, not the weights | §4: weight identity + a GPU logits dump |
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
  stability tests (contraction, factor bounds, retention bounds, no blow-up over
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
4. An invariant violation: non-power-of-two block scale, a read factor outside `(0,1)` or
   a write factor outside `(0,2)`, retention outside its bound, a selected key outside
   `[0, pos]`, a duplicate key, a conv output depending on a future token, a rewind that
   does not restore exactly.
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

Pinned today: `mistral/Mistral5-NemoChonk-Preview` at commit `16916ca`, wheel commit
`5443de9e975463966b139b7d0432f074b3f0cfc2`. It satisfies criterion 1's code pin (the
model lives in `vllm/models/mistral/mistral_large5/`), so code-level questions can be
answered now. It does **not** satisfy the weight-identity pin: the HF sha256 of the
checkpoint, the `params.json`/index hashes and `metadata.total_size` are still needed
before a logits comparison means anything.

What the pin unlocks today:

- every formula, reduction order, layout and wiring question can be checked against
  `[reference]`, not just a reading (§5);
- the CPU-executable pieces can be A/B tested directly: the layer-pattern parser, the
  weight-name mapper, the router torch fallback, clamped-ReLU2, the wide-residual torch
  fallback, MTP TP sharding, and the tokenizer with mistral-common + `tekken.json`;
- a **code-derived f64 oracle** for every §7 op (§4.1).

What it does not unlock: reference logits, selected-key sets, router ids, MTP acceptance
rates or any real-input behaviour. Those need the ~58 GiB checkpoint and a
Blackwell/Hopper GPU running the pinned build. The reference is also not weight evidence:
it is the code that was meant to serve these weights, not a proof that the artifact we
have was built from it.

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

### 4.1 Code-derived f64 oracle

The pinned files specify each op precisely enough to transcribe it in f64 independently
of our Rust: read the reference source, write the formula in plain f64 (or in torch on
CPU for the fallbacks above), run both on the same synthetic inputs, and compare with the
§3.2 `PER_OP` tolerance. This is non-circular with respect to our implementation - a
wrong reading in our code shows up as a mismatch - and it is the strongest oracle
available without weights.

It proves the formula matches the code, not the model: it cannot settle weight identity,
the MXFP4 nibble order, activation quantization, or anything that depends on the
checkpoint's values. Its limits are exactly the reference's own: custom CUDA/Triton kernels
whose math we transcribe by reading (the FP8 indexer path, FlashMLA) are only as good as
that reading, and the FP8 serving path is excluded from the f32 phase 1 contract (§7.2,
§7.9).

## 5. Open questions and chosen readings

Each entry: the question, the evidence, the chosen reading that the implementing package
must follow, the invariant that stays true if the reading is later corrected, and the
file that owns it. A later correction must stay local to that file.

| id | question | evidence | chosen reading | invariant / test | owner |
|---|---|---|---|---|---|
| Q1 | 72-slot pattern to layer ids | counts and position sets match exactly | `E` decorates the preceding `M`/`*`; layer id = pattern position of the non-`E` component | counts asserted; 1:1 mapping fails at position 6 (empty layer) | F2 |
| Q2 | RoPE presence, placement, dimension | `rope_theta 1e4` field; `sparse_mqa.py:719` ("NoPE"); `indexer.py:571` ("NoPE, no SSMax") | NoPE: neither the DSA attention nor the indexer applies RoPE; the `rope_theta` field is unused by NemoChonk | a nonzero `rope_theta` changes nothing; q/k carry no position-dependent transform | C1/C2 |
| Q3 | attention scale and softmax domain | head_dim 256, DSA top-k | softmax over the selected key set only (including self), scale 1/16 | selected set = all keys -> equals dense causal attention bit-exactly | C1 |
| Q4 | indexer norm type and score formula | `q_input_norm` and `k_norm` carry biases; `weights_proj [4,3072]`; `indexer.py:606-704` | norms are LayerNorm (mean-centered) with eps 1e-6; `xn = q_input_norm(x)` feeds only `q = fp8_block_matvec(wq_b, qscale, xn)`; `k = k_norm(wk @ x)` and `w_h = (weights_proj[h] · x) * (head_dim*n_heads)^-0.5` from the **unnormalized** `x`; `score_j = sum_h w_h * relu(q_h · k_j)`; top-2048, ties to lower index, no forced self | set size `min(topk, pos+1)`, distinct, in range; `topk >= ctx` equals dense; changing `q_input_norm` changes q only | C2 |
| Q5 | GDP recurrence | shapes 3x k/v/beta; GDN/Mamba2 prior art; DeltaProduct; `gdp.py:129-203,684-964,1417-1434` | state is `[v_dim, k_dim]` per value head; `g = exp(-exp(A_log) * softplus(w_decay x + dt_bias))`; each token is three consecutive delta-rule steps `i=0,1,2` (ascending): decay by `g` on step 0 only, `S <- S(I - beta_i k_i k_i^T) + beta_i k_i v_i^T` with `beta_i = sigmoid(w_beta_i x)` and `k_i` L2-normalized (eps 1e-6), then `q` (normalized, eps 1e-6, times `1/sqrt(qk_head_dim)`) reads the state on the last step; conv kernel 4 over `x_{t-3..t}`; output `S^T q`, gated first (`o *= silu(wo_gate x)`), then per-head RMSNorm over 64 with `o_norm` (the reference's `norm_before_gate=False`), then `wo` | with beta=0, decay only; with v=0 and beta in (0,1), Frobenius norm non-increasing; conv is causal with window `t-3..t`; 1 Householder reduces to the GDN delta rule (§3b); rewind exact | C3 |
| Q6 | router details | `NORMALIZED_SIGMOID`, `router_bias_space:"score"`, `routed_scale 3.16`, `gate [512,3072]`, `router_biases [512]` | `s = sigmoid(gate x)`; selection by `s + bias`; weights = normalize(`s` of the selected) x 3.16 (bias for selection only, DeepSeek style) | zero bias makes both readings equal; weights sum to 3.16; ties to lower id | C4 |
| Q7 | shared-expert gate | `gate` has exactly 512 rows (no `n+1` shared row) | the shared expert is added ungated, weight 1 | row-count assertion; removing the shared expert changes the output | C4 |
| Q8 | latent expert norm placement | `routed_expert_norm [768]`, `expert_latent_rms_norm:true` | RMSNorm over the 768-dim expert output before `up_proj` | norm is applied exactly once; `up_proj` input has unit RMS | C4 |
| Q9 | shortcut MoE reader | `shortcut_moe_reader.read_logit [3]` on main MoE layers only, absent in MTP (which has no wide residual) | the MoE input is read from the wide-residual streams through this second reader after `shortcut_moe_pre_norm`, while `ffn_connection` handles the sublayer write | MTP has no reader; a plain-residual mode reads stream 0 only | C4/C6 |
| Q10 | wide-residual formulas | `[3]` read/write/retention logits, init 0.999, max_forget 0.1 from `params.json`; `wide_residual.py:176-202,433-484` | read `p_s = sigmoid(read_logit_s)`; write `u_s = 2*sigmoid(write_logit_s)`; retention `r_s = 1 - max_forget*sigmoid(-retention_logit_s)` with the checkpoint's `max_forget`; `S_s <- r_s S_s + u_s y`; readout uses `sigmoid` too | `p_s` in (0,1), `u_s` in (0,2); r in [1-max_forget,1]; 1000-step stability; one stream with read `+inf`, write 0 and r=1 reproduces a plain residual; every stream starts as the embedding (repeated) | C6 |
| Q11 | MTP wiring | `mtp_linear [3072,6144]`, `mtp_norm{,_e,_h}`, depth 3, n_layers 1, no connection tensors | `z = mtp_linear([mtp_norm_e(embed(tok)); mtp_norm_h(h)])`, then the MTP block, then `mtp_norm`; the same layer runs depth times, each on the previous draft; the main output head is reused | speculative greedy == plain greedy (32/32); hidden-size assertions | C7 |
| Q12 | block order and connection placement | one norm + one connection group per sublayer | pre-norm: `h = conn.read(); y = op(norm(h)); conn.write(y)`; mixer then ffn, each with its own connection | sublayer count == connection group count; removing a connection changes the output | C8 |
| Q13 | KV cache dtype | `dsa.fp8_kv_cache:true` vs `quantize_kv_a:false`; `sparse_mqa_fp8_cache.py:5-7,16-18` serves 528-byte rows `[K e4m3 256 \| V e4m3 256 \| 4 fp32 scales]` | f32 KV in phase 1, row `[K 256 \| V 256]` (dequantize first, per plan §5); FP8 only after parity | f32 and fp8 paths agree within activation-quant error; contradiction recorded | C1 |
| Q14 | embedding scaling | no field in params.json | no `sqrt(dim)` scaling (Mistral-style), unlike Olmicro | `--dump-config` records the reading; an oracle settles it | C8 |
| Q15 | MXFP4 nibble order | none | low nibble = even element | probe against ggml and mistral.rs; e2e settles | F6 |
| Q16 | FP8 qscale application | sample scales are powers of two | `w_eff = bf16(w) * qscale`, per row per 32-input block | `qscale==1` identity; non-power-of-two rejected | F7 |
| Q17 | vision token ids and image path | ids 10/12/13, patch 14, image 1540, merge 2 | deferred; inventory only | - | C10 |
| Q18 | scope of the squared-ReLU tanh clamp | `ffn_type:"squared_relu"`, `squared_relu_tanh_clamp_scale:16` are model-level; no per-expert field; `moe.py:195-199,364-365` uses the same clamped activation for routed experts | the clamp applies to every squared-ReLU activation (dense FFN, shared expert, routed experts, MTP) | for `h <= 0` the result is 0, the result is bounded by 256, and the dense boundary values match §7.5 | C5/C4 |

The pinned reference confirms Q1, Q3, Q6, Q7, Q8, Q9, Q11, Q14 and Q18; it corrects Q2,
Q4, Q5 (details), Q10; Q13, Q15, Q16 and Q17 stay open (Q13 is a deliberate phase-1 port
choice, the others are weight- or GPU-dependent).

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

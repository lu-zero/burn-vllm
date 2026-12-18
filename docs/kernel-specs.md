# Backend-Neutral Kernel Specifications

This document specifies the mathematical definitions, tensor shapes, accumulation/reduction orders, numeric contracts, and negative-control cases for the core kernels in `burn-vllm`. It is intended for alternative Burn / CubeCL / native backends (such as Tenstorrent / `metalium-rs` or CPU SIMD backends) that reimplement these operations without copying CubeCL kernel code.

All tensor shapes below use row-major indexing (`[outer, ..., contiguous]`), matching `burn-vllm` device buffers (`src/kernels.rs`, `src/cpu_moe.rs`, `src/inkling2.rs`).

---

## 1. Quantized MatVec / MatMul (`qmatmul`, `qmatmul_swiglu`, `VecBackend::dot_q8`)

### Inputs & Outputs
- Weights `W`: `[N, K]` quantized in GGML block order along `K` (`K` must be a multiple of the format's block size; see `burn_vllm_loader::GgmlType::layout`).
  - Supported formats: `F32`, `F16`, `BF16`, `Q8_0`, `MXFP4`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ3_S`, `IQ3_XXS`, `IQ2_S` (plus host-dequantized `Q5_1`, `NVFP4`, `IQ2_XXS`, `IQ2_XS`, `IQ4_NL`).
- Activations `X`: `[M, K]` in `f32`.
- Output `Y`: `[M, N]` in `f32`.
- For `qmatmul_swiglu`: two weight matrices `G`, `U` of shape `[N, K]`, `X: [M, K]`, output `Y: [M, N]`.

### Math & Reduction Order
- **`qmatmul`**:
  $$Y[m, n] = \sum_{b=0}^{K/B - 1} d_{n,b} \sum_{j=0}^{B-1} q_{n,b,j} \cdot X[m, bB + j]$$
  - Accumulation is performed in `f32`. Each block's scale `d` (and min `m` for asymmetric K-quants) is applied per block, and partial sums across blocks are reduced in `f32` (GPU: lane-strided accumulation followed by `plane_sum`; CPU `VecBackend`: per-architecture SIMD reduction reproducing the scalar/AVX2/NEON order).
  - Supports `accumulate = true` (`Y[m, n] += ...`) or `false` (`Y[m, n] = ...`).
- **`qmatmul_swiglu`**:
  $$Y[m, n] = \operatorname{silu}(X[m, :] \cdot G[n, :]) \cdot (X[m, :] \cdot U[n, :])$$
  where $\operatorname{silu}(z) = \frac{z}{1 + e^{-z}}$.
- **Prefill GEMM crossover**: for large $M$ (e.g. $M \ge 80$), `burn-vllm` dequantizes `W` to `[N, K]` `f32` and runs a tiled `f32` GEMM (`X @ W^T`).

### Numeric Contract
- Reference: `burn_vllm_loader::dequant_to_vec` followed by `f32` dot product (`src/selftest.rs`).
- `qmatmul` vs CPU `f32` reference: max abs diff $\le 10^{-4}$ (tiled `f32` GEMM with TF32 tensor cores: $\le 5 \times 10^{-3}$).
- `VecBackend::dot_q8` (per-32-block symmetric `i8` activation quantization) vs `f32` reference: $\le 10^{-2}$.

### Q8_K dequant reference (`cpu_moe::dot_q8k`)
- Activation: one `Q8_K` block per 256 elements, `iscale = -127 / max`, `d = 1 / iscale`, `q_j = clamp(nearest_int(iscale * x_j), -127, 127)`; an all-zero block gets `d = 0`, `q_j = 0`. (The code applies only `.min(127)`; the lower bound follows from `iscale = -127 / max`.)
- Weight: each GGML block of `src` is dequantized to `f32` (`GgmlType::layout`), then
  $$s = \sum_{k=0}^{K-1} w_k \cdot (d_{\lfloor k/256 \rfloor} \cdot q_k)$$
  in ascending `k` with exactly one `f32` accumulator (no per-block partial sums, no `f32` reassociation).
- Contract: bit-identical to that reference loop; within `Q8_K` activation-quantization error of the full-precision dequant-then-dot (the unit test allows $0.05 \cdot \max(|\text{exact}|, 1)$, i.e. an absolute 0.05 for small values). `K` must be a multiple of 256 (asserted by the caller); block sizes smaller than 256 index the activation block by `k / 256`, which relies on every GGML block size dividing 256.

### Negative-Control Cases
- `K` not divisible by format `block_size` must be rejected at load/layout time (`LayoutError::BlockAlignment`).
- `M == 0` or `N == 0` must be a no-op without out-of-bounds writes.
- Padding lanes when `M % maxm != 0` or `N % rpp != 0` must not write past `M * N`.

---

## 2. RMSNorm & Elementwise (`rmsnorm`, `swiglu`, `add_inplace`)

### Inputs & Outputs
- `rmsnorm`: `x: [R, D]`, `w: [D]`, `out: [R, D]`, `eps: f32`.
- `swiglu`: `g: [N]`, `u: [N]`, `out: [N]`.
- `add_inplace`: `x: [N]`, `y: [N]`.

### Math & Reduction Order
- **`rmsnorm`** (independent per row `r`):
  $$s = \sum_{i=0}^{D-1} x[r, i]^2, \quad \text{inv} = \frac{1}{\sqrt{s / D + \varepsilon}}, \quad \text{out}[r, i] = x[r, i] \cdot \text{inv} \cdot w[i]$$
  Sum-of-squares reduction is in `f32`.
- **`swiglu`**: $\text{out}[i] = \operatorname{silu}(g[i]) \cdot u[i]$.
- **`add_inplace`**: $x[i] \mathrel{+}= y[i]$.

### Numeric Contract
- Exact in `f32` up to floating-point associativity of the row sum-of-squares ($\le 10^{-5}$).

### Negative-Control Cases
- `x[r, :] = 0` with `eps > 0` must produce `0.0` (no `NaN` from `0 / 0`).
- `D == 0` must not divide by zero.

---

## 3. Gated DeltaNet (`gdn_conv`, `gdn_recurrent`)

### 3a. `gdn_conv` (Causal Depthwise Conv1d, Kernel Size 4 + SiLU)

#### Inputs & Outputs
- `x: [T, C]` (strided by `x_stride`), `w: [C, 4]`, `state: [3, C]` (oldest-first rolling history), `out: [T, C]`.
- Optional `snap: [snap_count, 3, C]` storing the post-step `[3, C]` state for speculative-decoding rollback.

#### Math & Reduction Order
For each channel `ch in 0..C` and token `ti in 0..T` sequentially:
$$y = w[ch, 0] h_0 + w[ch, 1] h_1 + w[ch, 2] h_2 + w[ch, 3] x[ti, ch]$$
$$\text{out}[ti, ch] = \operatorname{silu}(y)$$
$$(h_0, h_1, h_2) \leftarrow (h_1, h_2, x[ti, ch])$$
State is updated in-place after all `T` tokens.

### 3b. `gdn_recurrent` (Gated Delta Rule + Gated RMSNorm)

#### Inputs & Outputs
- `conv: [T, 2 * NK * DK + NV * DV]` (`q | k | v` after `gdn_conv`, with `DV = DK`).
- `alpha: [T, NV]` (strided), `beta: [T, NV]` (strided), `z: [T, NV * DV]` (strided).
- `ssm_a: [NV]`, `dt_bias: [NV]`, `norm_w: [DV]`.
- `state: [NV, DK, DV]` (in-place recurrent state), `out: [T, NV * DV]`.
- Optional `snap: [snap_count, NV, DK, DV]`.

#### Math & Reduction Order
For each value head `h in 0..NV` (mapped to key head `kh = h % NK` in GGUF tiled head order) and token `ti in 0..T` sequentially:
1. **L2-normalize `q` and `k`** (in `f32`, with `1e-6` floor):
   $$\hat{q} = \frac{q}{\sqrt{\sum_j q_j^2 + 10^{-6}}} \cdot \frac{1}{\sqrt{D_K}}, \qquad \hat{k} = \frac{k}{\sqrt{\sum_j k_j^2 + 10^{-6}}}$$
2. **Decay and update gates**:
   $$a = \alpha[ti, h] + \text{dt\_bias}[h], \quad \operatorname{sp}(a) = \begin{cases} a & a > 20.0 \\ \ln(1 + e^a) & \text{otherwise} \end{cases}$$
   $$g = \exp(\text{ssm\_a}[h] \cdot \operatorname{sp}(a)), \qquad \beta_t = \sigma(\beta[ti, h])$$
3. **Delta-rule recurrence** (column `j in 0..DV`):
   $$S[:, j] \leftarrow g \cdot S[:, j]$$
   $$\delta_j = \left(v_j - \sum_{i=0}^{D_K-1} S[i, j] \hat{k}_i\right) \cdot \beta_t$$
   $$S[:, j] \leftarrow S[:, j] + \hat{k} \cdot \delta_j, \qquad o_j = \sum_{i=0}^{D_K-1} S[i, j] \hat{q}_i$$
4. **Gated RMSNorm**:
   $$\text{out}[ti, h, j] = \frac{o_j}{\sqrt{\frac{1}{D_V} \sum_d o_d^2 + \varepsilon}} \cdot \text{norm\_w}[j] \cdot \operatorname{silu}(z[ti, h, j])$$

### Numeric Contract & Negative Controls
- All state updates and dot reductions are `f32`; tolerance vs CPU reference is $\le 10^{-4}$ for short sequences.
- Zero `q` or `k` vectors must not produce `NaN` (protected by `+ 1e-6` inside `sqrt`).
- Snapshot rollback for `ti < snap_count` must restore the exact state after token `ti`.

---

## 4. Gated Attention (`attn_prep`, `attention`, `attention_paged`, `attention_combine`)

### Inputs & Outputs
- `qg: [T, NH, 2 * HD]` (`q | gate` interleaved per head), `k: [T, NKV, HD]`, `v: [T, NKV, HD]`.
- `q_norm: [HD]`, `k_norm: [HD]`.
- KV cache: contiguous `[max_ctx, NKV, HD]` or paged `[num_pages, page_size, NKV, HD]` with `page_table`.
- `out: [T, NH, HD]`.

### Math & Reduction Order
1. **Prep (`attn_prep` / `attn_prep_paged`)**:
   - Per-head `rmsnorm` on `q` (using `q_norm`) and `k` (using `k_norm`) with `eps`.
   - Partial NeoX RoPE on indices `d < rope_dim` (`half = rope_dim / 2`, `pos = pos0 + t`):
     $$\text{freq}_i = \exp\!\left(-\ln(\theta) \cdot \frac{2i}{\text{rope\_dim}}\right), \quad i = d \bmod \text{half}$$
     $$y_d = \begin{cases} x_d \cos(\text{pos}\cdot\text{freq}_i) - x_{d+\text{half}} \sin(\text{pos}\cdot\text{freq}_i) & d < \text{half} \\ x_d \cos(\text{pos}\cdot\text{freq}_i) + x_{d-\text{half}} \sin(\text{pos}\cdot\text{freq}_i) & \text{half} \le d < \text{rope\_dim} \end{cases}$$
   - Scatter `k` (after norm + RoPE) and raw `v` into the cache at `pos0 + t`.
2. **Causal GQA Online Softmax (`attention` / `attention_paged`)**:
   - Query head `h` reads KV head `kvh = h / (NH / NKV)`.
   - Causal range for token `t` is keys `0..=(pos0 + t)`.
   - Scores are $s_k = \left(\sum_{d=0}^{HD-1} q_d \cdot k_{k, d}\right) \cdot \text{scale}$ (where $\text{scale} = 1 / \sqrt{HD}$); out-of-range lanes use `-1.0e30`.
   - Online softmax maintains running `(m, l, acc)` in `f32`:
     $$m' = \max(m, \max_i s_i), \quad \text{corr} = e^{m - m'}, \quad l' = l \cdot \text{corr} + \sum_i e^{s_i - m'}, \quad \text{acc}' = \text{acc} \cdot \text{corr} + \sum_i e^{s_i - m'} v_i$$
   - Final output applies the per-element sigmoid gate:
     $$\text{out}[t, h, d] = \frac{\text{acc}_d}{l} \cdot \sigma(\text{gate}[t, h, d])$$
   - Split-K (`partial = true` + `attention_combine`) merges `(m_s, l_s, acc_s)` across splits using $M = \max_s m_s$, $w_s = e^{m_s - M}$, $L = \sum_s l_s w_s$, $\text{out} = \frac{\sum_s \text{acc}_s w_s}{L} \cdot \sigma(\text{gate})$.
3. **Inkling-2 Variant (`src/inkling2.rs`)**:
   - Adds learned relative-position bias minus sink projection (`rel_bias[d.min(extent), h] - sinks[h]`) and appends a virtual `0.0` sink logit to the softmax denominator before normalizing `V`.

### Numeric Contract & Negative Controls
- Reference tolerance vs `f32` CPU attention: $\le 10^{-4}$.
- Future keys (`s > pos0 + t`) must never contribute to scores or softmax denominators.
- `rope_dim` must be even and `<= HD`.

---

## 5. MoE Routing, Grouped Experts & Combine (`moe_route`, `moe_gate_up`, `moe_down`, `moe_combine`)

### Inputs & Outputs
- `logits: [T, stride]` where the first `ne` columns are routed expert logits (and `logits[:, gate_col]` holds the shared-expert gate logit).
- `ids: [T, topk]` (`u32`), `wts: [T, topk]` (`f32`).
- Expert weights: `gate_exps`, `up_exps` `[ne, inter, hidden]`, `down_exps` `[ne, hidden, inter]`.
- `shared: [T, hidden]` (precomputed shared-expert output), `x: [T, hidden]` (residual stream).

### Math & Reduction Order
1. **Routing (`moe_route` / `moe_route_pack`)**:
   - Select top-`topk` indices by descending logit value; strict `>` insertion preserves lower expert index on exact ties.
   - Normalize only the selected top-`topk` logits via softmax:
     $$m = \max_{k} v_k, \quad w_k = \frac{e^{v_k - m}}{\sum_{j=0}^{\text{topk}-1} e^{v_j - m}}$$
2. **Grouped Expert MLP (`moe_gate_up`, `moe_down`)**:
   - Each `(token, k)` pair `p = t * topk + k` runs:
     $$\text{act}[p, :] = \operatorname{silu}(x[t, :] \cdot G_{\text{ids}[p]}) \cdot (x[t, :] \cdot U_{\text{ids}[p]})$$
     $$y[p, :] = \text{act}[p, :] \cdot D_{\text{ids}[p]}$$
3. **Combine (`moe_combine`)**:
   $$x[t, d] \mathrel{+}= y_{\text{cpu}}[t, d] + \sum_{k=0}^{\text{topk}-1} w[t, k] \cdot y[t \cdot \text{topk} + k, d] + \sigma(\text{logits}[t, \text{gate\_col}]) \cdot \text{shared}[t, d]$$
   where $y_{\text{cpu}}$ is zero when all experts run on device, and `w[t, k] == 0.0` skips GPU accumulation for CPU-offloaded pairs.

### Negative-Control Cases
- `topk <= ne` (and `topk <= MOE_MAXM`).
- Offloaded (CPU) vs resident (GPU) split must not double-count or drop any `(token, k)` pair.

---

## 6. Model-Target Notes (GGUF Architecture Quirks)

- **`qwen35` / `qwen35moe`**:
  - Hybrid layers: every `full_attention_interval`-th layer (`(layer + 1) % interval == 0`) is gated full attention; all others are GDN.
  - Trailing MTP (`nextn`) blocks (`blk.{n_layers}` when `nextn_predict_layers > 0`) use full attention and keep experts on CPU (`slots = 0`).
  - Dense checkpoints may omit `output.weight` and tie the LM head to `token_embd.weight`.
- **`inkling2_loop`**:
  - `inkling2_loop.attention.head_count` and `head_count_kv` are stored as GGUF arrays (per-layer) rather than scalars.
  - Some quantized checkpoints encode `ffn_down_exps.weight` as `Q5_1` (type `7`) and may include optional `*.scale` (`F32`) per-expert output scale tensors.
  - `general.alignment` defaults to `32` bytes when omitted.

---

## 7. NemoChonk (`nemochonk`)

A Mistral/Megatron-format hybrid decoder: 72 slots, 44 populated layer groups, hidden 3072,
vocab 262144, 1M positions, 28 MoE layers, 32 gated-delta-product mixers, 8 DSA attention
layers and 4 dense FFN layers. This section is the numeric contract for the new ops
(`src/nemochonk/*`, `crates/model-loader/src/models/nemochonk/*`).

Every statement is tagged:

- `[metadata]` - observed in `params.json`, the consolidated index, or a readable shard
  header.
- `[reading]` - a chosen interpretation of an undocumented behaviour. Alternatives,
  invariants and unlock criteria are in [`nemochonk-oracle.md`](nemochonk-oracle.md) §5.
- `[prior art]` - taken from an existing implementation (named), not from this model.
- `[invariant]` - must hold whichever reading is right, and is what the tests assert.

No statement in this section has been checked against a released NemoChonk reference.
Matching this spec proves that the port is self-consistent, not that it is correct; see
`nemochonk-oracle.md` §1-§2 before claiming any level.

### 7.0 Geometry and layer plan

`[metadata]` Hidden 3072, 16 q heads of 256, 1 KV head of 256, 24 GDP heads with qk 128
and v 64, vocab 262144, untied head, 1M positions, norms eps 1e-5, a `rope_theta` 1e4
field attention does not use (NoPE), DSA top-k 2048 with 4 indexer heads of 128 and eps
1e-6, MoE 512 experts top-10 with
latent 768, expert hidden 4096, one shared expert, routed scale 3.16, squared-ReLU clamp
16, 3 residual streams with retention init 0.999 and max forget 0.1.

Shapes from shard 1's header (a readable subset; the index names the rest):

| tensors | shape | role |
|---|---|---|
| `attention.wq` [4096,3072], `wk`/`wv` [256,3072], `wo` [3072,4096] | DSA layer | 16 q heads x 256, 1 KV head |
| `attention.wq` [3072,3072], `wk` [9216,3072], `wv` [4608,3072], `wo` [3072,1536] | GDP layer | 24 heads; 3 x 128 for k, 3 x 64 for v |
| `q_conv1d` [3072,4], `k_conv1d` [9216,4], `v_conv1d` [4608,4] | GDP layer | depthwise causal conv, k=4 |
| `w_beta` [72,3072], `w_decay` [24,3072], `A_log`/`dt_bias` [24] | GDP layer | 3 betas x 24 heads |
| `o_norm` [1536], `wo_gate` [1536,3072] | GDP layer | 24 x 64 output norm and gate |
| `indexer.wk` [128,3072], `wq_b` [512,3072] + qscale [512,96], `weights_proj` [4,3072], `q_input_norm` [3072] + bias, `k_norm` [128] + bias | DSA layer | |
| `gate` [512,3072], `router_biases` [512] | MoE layer | |
| `routed_expert_down_proj` [768,3072], `up_proj` [3072,768], `norm` [768] | MoE layer | latent path |
| `experts.E.w1` U8 [4096,384] + scale [4096,24], `w2` U8 [768,2048] + scale [768,128] | MoE layer | MXFP4, group 32 |
| `shared_experts.w1` [4096,3072] + qscale [4096,96], `w2` [3072,4096] + qscale [3072,128] | MoE layer | |
| `ffn.ffn.w1` [12288,3072] + qscale [12288,96], `w2` [3072,12288] + qscale [3072,384] | dense FFN layer | |
| `*_connection.{reader.read_logit, writer.write_logit, writer.discount.retention_logit}` [3] | per sublayer | wide residual |
| `shortcut_moe_reader.read_logit` [3], `shortcut_moe_pre_norm` [3072] | MoE layer | |
| `mtp_linear` [3072,6144] + qscale [3072,192], `mtp_norm`/`mtp_norm_e`/`mtp_norm_h` [3072] | MTP | |
| `tok_embeddings` [262144,3072], `output` [262144,3072], `norm` [3072], `wide_residual_readout.read_logit` [3] | global | untied head |

Slot rule `[metadata]`: `hybrid_layer_pattern` is a 72-component list, not a layer list.
`M` = GDP mixer, `*` = DSA attention, `-` = dense FFN, `E` = a MoE block decorating the
nearest preceding non-`E` component. A layer id is the pattern position of a non-`E`
component, which yields exactly the 44 `layers.N` ids in the index. `[invariant]` the
counts are 32/28/8/4, the `*` positions `{5,12,21,30,39,48,57,64}` equal the `full`
entries of `dsa.sharing`, and every `E` maps to a layer that carries `experts.*`.

### 7.1 MXFP4-HF dequant and dot (`mxfp4_hf`)

#### Inputs & Outputs
- `w: [R, K/2]` U8 packed E2M1 pairs, `s: [R, K/32]` U8 E8M0 scales, `x: [K]` f32,
  `y: [R]` f32. `K % 32 == 0`.
- Used by routed experts (`w1 [4096,768]`, `w2 [768,4096]`) `[metadata]`.

#### Math & Reduction Order
- E2M1 code `c` (3 magnitude bits, 1 sign bit) maps to `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`;
  code 8 sets the sign bit.
- `d[r,b] = 2^(s[r,b] - 127)` (E8M0, bias 127).
- `wq[r,j] = e2m1(nibble(w[r, j>>1], j&1)) * d[r, j>>5]`, with `j&1 == 0` the low nibble
  `[reading]` (Q15).
- Dot reference: one f32 accumulator per row, `y[r] = sum_j wq[r,j] * x[j]` in ascending
  `j`. A blocked kernel may accumulate each 32-value block and add `d * partial` in
  ascending block order.

#### Numeric Contract
- The E2M1 values are exact binary fractions and the scale is a power of two, so each
  product is exact except when the result is subnormal in f32.
- Dot vs dequant-then-dot: `<= 1e-5` relative (`<= 1e-6` absolute); bit-identical when the
  accumulation order is the same.
- A scale with `s == 0` (2^-127) is legal per OCP MX but must be counted and reported; on
  real weights it is expected to be absent.

#### Negative-Control Cases
- `K % 32 != 0`, `s` shape mismatch, `R == 0` or `K == 0`: rejected or a no-op, never an
  out-of-bounds read.
- All 16 nibble codes must decode to the table values, including `-0` (code 8) which must
  compare equal to `0`.
- An NaN in `x` must propagate to every affected `y[r]`, not be silently skipped.
- Nibble order is a probe, not an oracle: the test compares against ggml
  `dequantize_row_mxfp4` and mistral.rs and records the result; disagreement is a failure,
  agreement is still not model proof.

### 7.2 FP8 block-scaled matvec (`fp8_block_matvec`)

#### Inputs & Outputs
- `w: [R, K]` BF16, `qs: [R, K/32]` F32 UE8M0, `x: [K]` f32, `y: [R]` f32.
  `K % 32 == 0`.
- Used by DSA `wq/wk/wv/wo`, indexer `wq_b`, shared experts, dense FFN, `mtp_linear`
  `[metadata]`. The GDP projections and the latent `up/down` projections have no qscale
  tensor: they are plain BF16.

#### Math & Reduction Order
- `wq[r,j] = bf16_to_f32(w[r,j]) * qs[r, j>>5]`.
- Reference order: for each block `b` ascending, `partial_b = sum_{j in block} bf16(w[r,j]) * x[j]`
  in ascending `j`, then `y[r] += partial_b * qs[r,b]`.
- Elementwise dequant-then-dot (7.1-style ascending `j` over `wq`) must agree with the
  reference within `1e-5` relative.

#### Numeric Contract
- `qs` must be positive and an exact power of two: the stored F32 is the scale itself,
  not an exponent `[reading]`. Observed: all 8 fully readable qscale tensors are exact
  powers of two in `2^-71..2^-9` with no zeros.
- `qs == 1` reproduces a plain BF16 matvec within `1e-6` relative.
- Activation quantization (`qdynamic_act`, E4M3 + UE8M0 per 32) is **not** part of this
  reference. A separate simulated variant may quantize `x`; the difference between the two
  is activation-quantization error, reported, not a bug.

#### Negative-Control Cases
- A non-power-of-two, zero or negative `qs` is rejected (it would falsify the UE8M0
  reading).
- Perturbing one `x[j]` changes only the partial of its own 32-block.
- `K % 32 != 0` is rejected; `R == 0` is a no-op; NaN in `w` or `x` propagates to
  the affected rows (as in §7.1), it is not silently skipped.
- If the BF16 weights were fake-quantized to E4M3, their low 4 mantissa bits are zero and
  their exponents lie in the E4M3 range; this is checked once the weights are readable
  (not yet).

### 7.3 DSA indexer selection (`dsa_select`)

#### Inputs & Outputs
- `x: [3072]`, `q_in_norm {w,b}: [3072]`, `wq_b: [512,3072]` + `qs: [512,96]`,
  `wk: [128,3072]`, `k_norm {w,b}: [128]`, `weights_proj: [4,3072]`,
  indexer K cache `[pos+1, 128]`, `topk: usize`, `eps = 1e-6`.
- Output: `out: [u32; topk]` (valid prefix) and the selected count.

#### Math & Reduction Order
1. `xn = LayerNorm(x; q_in_norm.w, q_in_norm.b, eps 1e-6)`: the query path only.
2. `q[h,:] = fp8_block_matvec(wq_b, qs, xn)` for `h in 0..4`.
3. `k = LayerNorm(wk @ x; k_norm.w, k_norm.b, eps 1e-6)` from the **unnormalized**
   block input, appended to the indexer K cache at `pos`.
4. `w[h] = (weights_proj[h] · x) * (head_dim * n_heads)^-0.5`, also from the
   unnormalized `x`: the `1/sqrt(head_dim * n_heads)` scale is folded into the head
   weight.
5. `score[j] = sum_h w[h] * relu(q[h] · k[j])`, `relu(s) = max(s, 0)`; no further
   `1/sqrt(d)` scale.
6. Select the `min(topk, pos+1)` highest scores; on exact ties keep the lower index.
   There is no forced inclusion of the current token.

#### Numeric Contract
- Scores are judged against an f64 reference at `1e-4` relative; selection is exact for
  distinct scores and deterministic for ties.
- `[invariant]` `q_input_norm` changes only `q`: the cached key and the head weights are
  independent of it.
- `[invariant]` selected indices are distinct and inside `[0, pos]`; the count is
  `min(topk, pos+1)`.
- `[invariant]` when `pos+1 <= topk` the selection is every key, and the downstream
  attention (iterating selected keys in ascending order) is bit-identical to the dense
  causal path.

#### Negative-Control Cases
- `pos == 0` selects `{0}`; `topk > pos+1` selects all; `topk == 0` is rejected.
- A NaN score is an error, not a silent last place.
- The indexer cache must rewind with the KV cache: after a rejected draft token the set is
  exactly the pre-draft set.
- Sharing: this checkpoint has no `off` attention slots, so cross-layer indexer sharing is
  not exercised. Do not claim it works.

### 7.4 GDP delta-product mixer (`gdp`)

#### Inputs & Outputs
- `x: [3072]`; weights per 7.0; conv state `[3, C]` for `C in {3072, 9216, 4608}`;
  recurrent state `S: [24, 64, 128]` (one `[v_dim, k_dim]` block per value head).
- Output `y: [3072]`.

#### Math & Reduction Order
1. Projections: `q = wq @ x` [3072], `k = wk @ x` [9216], `v = wv @ x` [4608].
2. Causal depthwise conv (kernel 4) and SiLU per channel, as `gdn_conv` (§3a) but with
   independent widths: `q' = silu(conv4(q))`, `k' = silu(conv4(k))`, `v' = silu(conv4(v))`.
   The conv history is oldest-first and updates after each token; the window at `t` is
   `x_{t-3..t}`.
3. Per token, per head `h in 0..24`, with `k'_i` and `v'_i` the `i`-th 128/64 slice:
   - `g = exp(-exp(A_log[h]) * softplus(w_decay[h] · x + dt_bias[h]))`, with the
     log-decay clamped from below when `gdp.decay.lower_bound` is set (it is null
     in NemoChonk-Nano)
   - `beta_i = sigmoid(w_beta[3h+i] · x)`
   - the token is three consecutive delta-rule steps `i = 0,1,2` in increasing order:
     the state is decayed by `g` on step 0 only, and `qhat` reads it after the last step:
     `khat_i = k'_i / sqrt(||k'_i||^2 + 1e-6)`,
     `S_h <- S_h (I - beta_i khat_i khat_i^T) + beta_i khat_i v_i'^T`
   - `o_h = S_h^T qhat_h` with `qhat_h` L2-normalized the same way and then scaled
     by `1/sqrt(128)` (the reference passes `scale=q.shape[-1] ** -0.5`), `o: [1536]`.
4. Gate first: `o = o * silu(wo_gate @ x)` elementwise.
5. `o = rmsnorm(o; o_norm, eps 1e-5)` per head over 64, then `y = wo @ o`. This is
   the reference's `RMSNormGated(norm_before_gate=False)`: `norm(x * silu(z)) *
   weight`, not `norm(x) * weight * silu(z)`.

#### Numeric Contract
- f64 reference of the recurrence: `1e-4` relative for `T <= 8`; longer runs are judged
  by the invariants below and by stability, not parity.
- `[invariant]` with all `beta_i = 0`, `S_h` only decays.
- `[invariant]` with `v = 0` and `beta_i in (0,1)`, `||S_h||_F` is non-increasing (a
  product of `I - beta k k^T` is a contraction for normalized `k`).
- `[invariant]` with one Householder factor the update is exactly the GDN delta rule
  (§3b): `delta = (v - S^T khat) beta`, `S <- S + khat delta`.
- `[invariant]` conv output at `t` depends only on `x_{t-3..t}`; chunked prefill equals
  per-token; rewind restores `S` and the conv history exactly.
- `[invariant]` zero `k` does not produce NaN (the 1e-6 floor).

#### Negative-Control Cases
- `beta = 0`, `beta = 1`, `g = 1`, `g = 0`, `k = 0`, `v = 0` are separate tested cases.
- Householder order (Q5) is 0,1,2: reversing `i` must change the result for distinct
  factors, so the test records which order is implemented rather than accepting either.

### 7.5 Squared-ReLU FFN (`srelu_ffn`)

#### Inputs & Outputs
- `w1: [H, D]` BF16 + `qs1: [H, D/32]`, `w2: [D, H]` + `qs2: [D, H/32]`, `x: [D]`,
  clamp scale `s = 16`; `D = 3072`, `H = 12288` for the dense FFN.

#### Math & Reduction Order
- `h = fp8_block_matvec(w1, qs1, x)` (§7.2).
- `srelu(h) = (s * tanh(relu(h) / s))^2` with `s = 16` `[reading]`: the clamp is applied
  to the pre-square value. Boundary values: `h = 0 -> 0`,
  `h = 16 -> (16 tanh 1)^2 = 148.486...`, `h -> inf -> 256`; `s -> inf` is plain
  squared ReLU.
- `y = fp8_block_matvec(w2, qs2, srelu(h))`.

#### Numeric Contract
- f64 reference `1e-4` relative; the activation is elementwise and monotone on `h >= 0`.
- `[invariant]` `h <= 0` gives exactly `0`; the output is bounded by `s^2 = 256`;
  `srelu` is continuous at `h = 0`.

#### Negative-Control Cases
- `h = -1`, `h = 0`, `h = 16`, `h = 1e6`, NaN.
- `params.json` specifies the clamp at the model level (`ffn_type: squared_relu`,
  `squared_relu_tanh_clamp_scale: 16`), so the same `srelu` is used by the dense FFN, the
  shared expert, the routed experts and the MTP MoE `[reading]`; whether the clamp
  applies to the experts as well is not separately documented (Q18).

### 7.6 Wide residual (`wide_residual`)

#### Inputs & Outputs
- Streams `S: [3, 3072]`, `read_logit/write_logit/retention_logit: [3]`,
  `max_forget` from `params.json` (0.1 for NemoChonk-Nano), sublayer output `y: [3072]`.
- `read() -> [3072]`, `write(y)`, `readout() -> [3072]`.

#### Math & Reduction Order
- `p_s = sigmoid(read_logit_s)`, `h = sum_s p_s S_s`.
- `u_s = 2 * sigmoid(write_logit_s)`,
  `r_s = 1 - max_forget * sigmoid(-retention_logit_s)`, `S_s <- r_s S_s + u_s y`.
- `readout()` reads with `sigmoid(wide_residual_readout.read_logit)`.
- Embedding initialization (Q10): every stream starts as the token embedding,
  `S_s = embed` for all `s` (the embedding is repeated into all 3 streams).

#### Numeric Contract
- f64 reference `1e-4`.
- `[invariant]` each read factor is in `(0, 1)` and each write factor in `(0, 2)`, so
  `sum_s p_s <= 3` and `sum_s u_s <= 6` for 3 streams.
- `[invariant]` `r_s in (1 - max_forget, 1)` (0.9 to 1 for `max_forget = 0.1`).
- `[invariant]` 1000 steps with `||y|| <= 1` keep `||S_s|| <= ||S_0|| + 2000`: each step
  adds at most `u_s <= 2`, linear at worst, never exponential. A test that sets
  `r > 1` must detect blow-up.
- `[invariant]` with `read_logit = +inf` (factor 1), `write_logit = 0` (factor 1) and
  `r_0 = 1`, one stream is a plain residual.

#### Negative-Control Cases
- NaN logits, all-equal logits (equal factors), extreme logits (saturation, finite
  factors), zero `y` (streams only decay).

### 7.7 Shortcut MoE (`moe512`)

#### Inputs & Outputs
- `x: [3072]`; `gate: [512,3072]`, `router_biases: [512]`, `down: [768,3072]`,
  `norm: [768]`, `up: [3072,768]`, expert MXFP4 `w1 [4096,768]`, `w2 [768,4096]`,
  shared `w1 [4096,3072] + qs`, `w2 [3072,4096] + qs`.
- Output `y: [3072]`.

#### Math & Reduction Order
1. `s = sigmoid(gate @ x)`; `sb = s + router_biases`; select top-10 by descending `sb`
   (ties: lower expert id).
2. `w_k = s[sel_k] / sum_j s[sel_j] * 3.16` `[reading]`: the bias drives selection only,
   the weights are normalized raw scores (Q6).
3. `xl = down @ x`; `yk = mxfp4_dot(w2_k, srelu(mxfp4_dot(w1_k, xl)))`;
   `yr = sum_k w_k yk`; `yr = rmsnorm(yr; norm, eps 1e-5)`; `y = up @ yr` (Q8).
4. Shared expert, ungated `[reading]` (Q7):
   `y += fp8_block_matvec(w2s, qs2, srelu(fp8_block_matvec(w1s, qs1, x)))`.
5. The shortcut reader (Q9) and the wide-residual write are model-level wiring; see §7.9.

#### Numeric Contract
- Router against an f64 reference `1e-4`; weights sum to `3.16` within `1e-6`.
- Expert dot == dequant-then-dot (`1e-5`); shared FP8 path == f64 reference (`1e-4`).

#### Negative-Control Cases
- `topk = 10 <= 512`; ties at the cutoff are deterministic; all-zero `x` gives
  `s = 0.5` everywhere and a bias-determined selection with weights `0.1 * 3.16`.
- A zero router weight for an expert must skip it exactly (no NaN from an empty dot).
- Expert weights are MXFP4: an all-zero packed expert is legal and yields zero.

### 7.8 MTP draft (`mtp_draft`)

#### Inputs & Outputs
- `h: [3072]` (last main-layer hidden), `tok: u32`, `mtp_norm_e/h: [3072]`,
  `mtp_linear: [3072,6144] + qs`, the MTP block (DSA attention + MoE, no wide residual,
  no connection tensors `[metadata]`), `mtp_norm: [3072]`, output head.
- Output: drafted token ids.

#### Math & Reduction Order
`[reading]` (Q11):
1. `z = mtp_linear([mtp_norm_e(embed(tok)); mtp_norm_h(h)])` (concatenation order is a
   reading).
2. Run the MTP block; `z = mtp_norm(z)`.
3. `draft = argmax(output_head(z))`; feed the draft back as `tok` with the new hidden for
   `depth = 3` iterations.

#### Numeric Contract
- The correctness contract is not a tolerance: **speculative greedy decoding must
  produce exactly the same tokens as plain greedy decoding** over 32 tokens. A mismatch
  is a failure, independent of the acceptance rate.
- Acceptance rate is a performance statistic only; it is BLOCKED until an oracle
  exists and is never a correctness claim.

#### Negative-Control Cases
- Every draft is rejected: the output must equal plain greedy.
- Every draft is accepted: the output must equal plain greedy.
- A rejected draft must rewind KV, indexer cache, GDP state, conv history and wide
  residual streams exactly (bit-identical state to the pre-draft state).
- `depth = 0` drafts nothing.

### 7.9 Model-level assembly invariants

- `[metadata]` Sub-layer order is mixer then FFN, each with its own norm and wide-residual
  connection group (Q12). The MTP block has no connection tensors.
- `[invariant]` Every index tensor is consumed exactly once; the vision group is an
  explicitly deferred inventory group, never silently unconsumed.
- `[invariant]` `tok_embeddings` and `output` are separate (untied); the final `norm` is
  applied before the head; logits are f32.
- `[invariant]` KV cache row is `[K 256 | V 256]` f32 (512 values per position) in
  phase 1 (Q13). The reference's serving path instead stores 528-byte rows
  `[K e4m3 256 | V e4m3 256 | 4 fp32 scales]`, one power-of-two scale per 128 values;
  FP8 is the post-parity variant, not the phase-1 contract.
- `[invariant]` Prefill equals per-token: bit-exact for the scalar loop, `1e-5` for a
  reassociating batched path, and the path is named in the report.
- `[invariant]` Two runs on the same host and thread count produce byte-identical
  `NEMO_DUMP` output.
- `[invariant]` Experts are streamed from mmap; the loader never materializes all
  expert parameters as f32.

### 7.10 Packed Q8_K multi-token dot and the 8x8 SMMLA tile (`packed_tokens`)

The packed dense projections (`Proj::Packed`, `AttnProj::Packed`, `Fp8Proj::Packed`)
keep their GGML K-quant blocks and quantize the activations per call. `packed_tokens`
is their one multi-token entry point: it returns token-major `[T][R]` f32, or `None`
when the type has no Q8_K kernel (callers then keep the per-32-block `Q8` or the
dequantize-then-dot `Exact` mode).

#### Inputs & Outputs
- `W: [R, K]` GGML Q4_K/Q5_K/Q6_K blocks, `X: [T, K]` f32, `Y: [T, R]` f32 token-major.
  `K % 256 == 0`; one `Q8_K` block per token and per 256-value block.

#### Math & Reduction Order
- Activation: the `Q8_K` reference of §1, `iscale = -127/max`, `d = 1/iscale`,
  `q_j = clamp(nearest_int(iscale * x_j), -127, 127)`; an all-zero block is `d = 0`,
  `q_j = 0`. Blocks are token-major.
- The 8x8 SMMLA tile (Q6_K only, `NEMO_SMMLA=1`, `T % 8 == 0`, `R % 8 == 0`) is the
  primary formulation; the per-row Q8_K kernel covers the remaining shapes and types.
  Both fill the same row-major `[R][T]` buffer, which is transposed to `[T][R]` once at
  the projection boundary.
- Per 8-row x 8-token tile and K-block `b`, with Q6_K row `r` unpacked to 256 int8
  values `w_r[j]` in 16 sub-blocks of 16 (int8 sub-block scale `s_{r,g}`, f16 block
  scale `d_r`) and Q8_K token `t` (`q_t[j]`, `d_{t,b}`):
  1. SMMLA group totals, exact int32: `G_{r,t,g} = sum_{j=16g}^{16g+15} w_r[j] * q_t[j]`.
  2. Exact int32 scale multiply per group: `A_{r,t} = sum_{g=0}^{15} s_{r,g} * G_{r,t,g}`
     (int32; `|A| <= 16 * 16 * 32 * 127 * 128 < 2^31`, no overflow).
  3. One f32 multiply per block and output, in ascending block order:
     `Y[t,r] += (d_r * d_{t,b}) * (A_{r,t} as f32)`.
- The per-row kernel instead keeps eight f32 lane accumulators across blocks, each
  lane carrying two scaled groups: `Y[t,r] = sum_{l=0}^{7} sum_b (d_r * d_{t,b}) *
  A_{l,b}` where `A_{l,b}` is lane `l`'s int32 sum of its two scaled groups, reduced
  over lanes at the end. The integer group products and scale multiplies are the same
  and exact in both; only the grouping of the f32 tail differs.

#### Numeric Contract
- Against the per-row kernel: identical integer group products and scale multiplies;
  the f32 tail is grouped per block instead of per two groups, so the two differ only
  by f32 rounding of the same exact integer totals.
- Against exact (dequantize-then-dot): both the tile and the per-row kernel are
  approximations; neither is bit-identical in general.
- `[invariant]` `Y` does not depend on the tile's SMMLA lane layout: permuting rows or
  tokens permutes `Y` correspondingly.

#### Negative-Control Cases
- `T == 0`, `R == 0`, `K % 256 != 0`: `None`/rejected, never an out-of-bounds read.
- A type without a Q8_K kernel returns `None` (the caller's `Q8`/`Exact` mode owns it).
- `T % 8 != 0` or `R % 8 != 0` with Q6_K: the per-row kernel covers the whole call and
  must stay within the tail-grouping band above.
- The tile is used only when `R % 8 == 0`, so it never reads rows past `R`.

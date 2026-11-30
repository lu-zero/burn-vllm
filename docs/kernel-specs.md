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

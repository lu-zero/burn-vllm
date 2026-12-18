# NemoChonk CPU prefill rewrite - design (phase 1)

Status: proposal. Evidence gathered on the APEX I-Balanced GGUF (48.3 GiB),
32 threads pinned to CPUs 0-63, `--cpu-threads 32`.

Current best (opt-in packed stages + SMMLA): pp512 **13.867** tok/s,
tg128 **5.893** tok/s. llama.cpp reference: **80.21 / 9.75**.
Gaps: **5.78x prefill**, 1.65x decode.

## 1. Where the remaining 5.8x could possibly live

### Evidence base

Profile of the best config (pp256, `perf record -F 199 -g dwarf`), forward
buckets:

| bucket | share |
|---|---:|
| `q5_k_row_multi` / Q5_K SMMLA tile | 15.2% |
| `mxfp4_q8_dot4_vdot` (experts) | 15.1% |
| Rayon fork-join, stealing, epoch bookkeeping | ~23% |
| `q6_k_row_multi` / Q6_K tile | 7.4% |
| GDP recurrence, MoE matvec, router, logits, FP8, misc | ~15% |
| GGUF unpack/dequant (load phase, not prefill) | ~12% |

Weight bytes per token (computed from the GGUF tensor table):

| category | on disk | read per token now | read per token, ubatch-wide |
|---|---:|---:|---:|
| dense projections | 2.28 GiB | 2.28/16 = 0.146 GiB | 2.28/512 = 0.0045 GiB |
| routed experts (MXFP4) | 44.62 GiB | 44.62 x 10/512 = 0.871 GiB | ~44.62/512 = 0.087 GiB |
| embed/head | 1.39 GiB | last token only | last token only |
| **total** | | **~1.02 GiB** | **~0.092 GiB** |

At 13.867 tok/s we move ~14 GiB/s; at 80 tok/s llama.cpp moves ~7 GiB/s. The
host can do far more than either. **Neither engine is bandwidth-bound** - the
traffic difference (11x) is not what separates us, and cutting traffic alone
cannot close the gap.

### H1 - the default path keeps dense weights as f32

True: `f32_tensor` dequantizes every dense tensor at load into `Vec<f32>` (4 B
per value), while the packed stages keep GGML blocks (0.7 B) and dot them with
integer kernels. **Verdict: real but already accounted for** - the 13.867
number is the packed+SMMLA config, not the f32 default. It explains why the
default is slower (9.7), not the 5.8x to llama.cpp.

### H2 - per-token / small-group structure re-reads weights

True: prefill runs groups of 16 tokens, so a prompt re-reads dense weights 32
times (llama.cpp's ubatch reads them once). **Verdict: bounded, not the gap.**
Measured directly: the isolated Q5_K SMMLA tile costs 790 ns/token at T=16,
720 at T=64, 736 at T=128, 749 at T=256, 799 at T=512 - i.e. at most 1.10x
from streaming the whole ubatch, flat afterwards, and worse at 512 when the
activation no longer fits L2. Model-level T=32 vs T=16 was neutral.

### H3 - MoE runs per token instead of grouping experts over the ubatch

True: we run 10 expert dots per token; llama.cpp buckets assignments per
expert and runs one GEMM per expert over its ~10 tokens, reading each expert
matrix once per ubatch (10x less expert traffic). **Verdict: real redundancy,
but again not the limiter** - the expert phase moves ~14 GiB/s, far below the
memory system. Grouping only pays if it raises arithmetic efficiency, e.g. by
letting a tile span tokens (measured potential for SMMLA over vdot: 1.2-1.4x),
not by the traffic itself.

### H4 - kernel instruction mix

- Q5_K SMMLA tile: 80 instructions per 32-k group for 2048 MAC = 25.6
  MAC/instr; measured ~73 MAC/cycle/core = ~57% of the SMMLA issue peak
  (4-wide x 32 MAC). This is good, not the problem.
- MXFP4 Q8 expert dot: after the vector-lane work it is vdot-based with a
  table decode, roughly 10-20 MAC/instr effective.
- llama.cpp repacked kernels: SMMLA with 8-row x 8-token tiles, minimal
  per-group overhead, and batched expert GEMMs.

**Verdict: partially.** The dense tile is within ~2x of the issue peak, and
the whole model only realizes a small fraction of the machine's MAC
capability, so the loss is in aggregate structure (how much work each region
does, and how often we enter one), not in a single kernel.

### H5 - thread balance / occupancy of the actual prefill

Measured 23.6 of 32 cores busy during forward, with ~23% of samples in Rayon
internals. Region count: per slot, GDP 3, attention 5, MoE ~7, dense FFN 2
(statically counted); with 44 populated slots that is ~180 regions per
16-token group, i.e. ~5,800 per 512-token prompt. A ubatch-wide design would
enter Rayon once per projection per layer, on the order of ~70 regions per
prompt - two orders of magnitude fewer.

**Verdict: FALSIFIED.** Grouping 64 tokens per walk (4x fewer regions,
~1,440 per prompt) is bit-identical (64-token prompt logits byte-equal
between group 16 and group 64) but not faster: pp64 over four reps measured
12.375 and 12.700 tok/s at group 16 versus 12.475 and 12.575 at group 64.
The Rayon samples are spin/imbalance that does not cost wall time, matching
every scheduling experiment since round 10. Region amortization is not the
lever.

### Conclusion

After falsifying H5, the surviving explanation is arithmetic efficiency
(H4): the machine's MAC capability is spread over many small stages, each
realizing a small fraction of it. Concretely, the dense SMMLA tile reaches
~57% of the SMMLA issue peak in isolation, the MXFP4 expert dot is vdot-bound
at a lower MAC/instr, and the whole model converts that into only a small
fraction of the machine's throughput because each stage also pays its scale,
tail and dispatch arithmetic. Bandwidth (H1-H3) is ruled out: neither engine
is memory-bound, and the traffic differences between them do not correlate
with the gap. The rewrite should therefore target per-MAC efficiency
(integer kernels at issue peak over larger tiles, experts grouped so a weight
tile serves several tokens), not the region count.

## 2. Rewritten prefill architecture

### Module layout

```
src/nemochonk/prefill/
  mod.rs      phase driver: per-slot gather -> GEMM -> stateful op -> scatter
  gemm.rs     ubatch GEMM over repacked K-quant weights (exact and Q8_K paths)
  experts.rs  grouped expert GEMM (bucket assignments by expert)
  state.rs    per-token state views (KV, indexer keys, GDP ssm/conv, wide streams)
```

`src/nemochonk/model.rs` keeps the dispatch and the frozen public surface; the
old `run_group` walk stays as the reference path.

### Data layout contracts

- **Weights**: repacked at load, per type, into
  `[row_tile][k_block][8 rows][block bytes]` (a permutation of the GGML blocks;
  exact). One inner iteration serves eight rows from one contiguous,
  L1-resident load.
- **Activations**: `Q8_K` per token over K, token-major, quantized once per
  projection per ubatch (not per 16-token group).
- **Outputs**: row-major `[R][T]`, transposed once at the projection boundary.
- **Stateful tensors** (KV cache, indexer keys, GDP `ssm`/`conv`, wide-residual
  streams) keep their per-token layouts; the rewrite only changes how their
  projections are computed.

### Kernel interfaces

```rust
// One projection over the whole ubatch.
fn gemm_tokens<T>(w: &Repacked, q: &[Q8K], out: &mut [[f32; T]]);

// Grouped experts: assignments sorted by expert; each expert's weights are
// decoded once and dotted against every token that selected it.
fn expert_gemm(assign: &[Assign], w: &[ExpertW], q: &[Q8K], out: &mut [[f32; T]]);
```

Accumulation contracts stay as documented in `docs/kernel-specs.md` §7.10:
exact int32 per 8-k chunk, row's int8 sub-block scale as an exact int32
multiply, one f32 multiply per block and output in ascending block order.

### Phase structure

Per prompt: embed all tokens; for each slot in plan order:
1. gather each token's mixer input from its own wide streams;
2. one ubatch GEMM for the projections (q/k/v/o, GDP qkv/gate/out, FFN);
3. stateful ops in token order (attention softmax over the causal prefix,
   KV/indexer appends, GDP recurrence and conv, router top-k);
4. scatter back into each token's streams.

### Dispatch and exactness

Behind `NEMO_PREFILL_REWRITE=1` initially. Two modes share the code:
- exact: dequantize rows into scratch and keep the current ascending f32
  chains (bit-identical to today's default);
- packed: Q8_K integer kernels with the documented §7.10 tails (KL measured).
The old `run_group` path remains the default until parity is demonstrated.

## 3. First target

No isolated kernel prototypes this round. The Q5_K tile curve at T up to 512
(720-799 ns/token flat) shows the per-kernel ceiling is ~1.1x, so an isolated
prototype cannot demonstrate the win - it lives in region amortization and in
grouping experts across tokens, both of which only exist once integrated.
The first integration step should therefore be the dense Q5_K/Q6_K ubatch GEMM
inside `prefill/gemm.rs` with the exact path, validated by `NEMO_DUMP`
byte-identity, then the grouped expert GEMM.

## 4. Risks

- Per-token stateful ops still serialize parts of each layer; the design must
  not accidentally reintroduce a barrier per token.
- The exact path needs a row-dequant scratch per worker; memory is fine but
  the dequant cost must stay amortized (it does at ubatch scale).
- Large-T working sets: T=512 x 3072 f32 per activation stream is ~6 MB per
  buffer; several buffers exceed L2, which the Q5_K curve already showed
  costs a few percent at T=512.

## 5. Peer findings (vb-8)

_To be filled when the peer's design findings arrive._

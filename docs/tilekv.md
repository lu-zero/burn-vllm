# TileKV in burn-vllm

Exploration of [TileKV: Rearchitecting the KV Cache for On-CPU LLM Serving](https://arxiv.org/abs/2612.12029)
(Gyuyeong Kim, Soobin Cho) in the Qwen3.5 CPU path. The paper targets Intel AMX;
this port uses the aarch64 NEON INT8 ops (`SDOT`) that play the same role.

## Paper mechanisms -> this codebase

| TileKV mechanism | Paper's engine concept | Here (NEON) |
|---|---|---|
| Shared-read hit attention | Stack all new tokens and the query heads of one GQA group as tile rows so each cached KV block is read once per row block x key range | `QWEN35_SHARED_READ` (default on, exactness-preserving): decode/short-batch F16 attention groups the query heads of each GQA group over one K/V read. `QWEN35_SHARED_READ=0` restores the per-head loop for A/B. |
| Engine-native KV | INT8 KV with one scale per token per KV head, applied outside the integer multiply; query quantized to INT8 too | `QWEN35_KV_INT8=1`: the full-attention cache stores symmetric per-row INT8 K/V with f32 scales. Scores use the INT8 dot (`SDOT`, scalar fallback) with both scales factored out; the weighted value accumulation multiplies each token's weight by its value scale (4-token packed `vmac4`). |
| Context-aware step formation | Predict step time (decode + row + attention terms) and admit prompts only within the decode requests' TPOT slack | Not implemented (remains). |

## Measured

Accuracy of the INT8 KV mode against the exact oracle references (same prompt ids,
argmax over the full vocab):

| case | max abs | cosine | argmax |
|---|---|---|---|
| "Hello" prefill row | 1.48 | 0.99735 | agrees (11) |
| "Hello" + 1 decode | 1.61 | 0.99685 | flips (353 vs 271) |
| 128-token prompt | 0.48 | 0.99775 | agrees (220) |

Speed (cores 96-127, 64 threads; exact vs INT8 KV):

| case | exact | INT8 KV |
|---|---|---|
| 512-token context, 8 decode steps | 15.05 s | **13.14 s** (1.15x) |
| ~80-token context decode | 40.6 ms/token | 42.6 ms/token (slower) |

The INT8 cache pays off once KV reads dominate (long context); at small contexts the
quantize/dequantize work outweighs the halved bytes -- the paper's own point that
"a smaller KV format is not always faster" on CPUs.

## What remains

- Context-aware step formation (the TPOT-SLO scheduler) in the CPU server.
- Query-side INT8 quantization for the score product (the paper quantizes Q too).
- More accurate INT8 output accumulation (per-group weight scales) and a fused
  value product; the current `vmac4` is a first cut.
- Longer-context accuracy sweep (512+ contexts) against fresh oracle references.

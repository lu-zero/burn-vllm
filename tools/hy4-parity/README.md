# Hy4-flash parity harness

Self-contained parity checks for the Hy4-flash CPU path of `burn-vllm`. The five
greedy chains in `golden.txt` were captured once from the pinned llama.cpp
oracle and are committed here, so the daily check (`check_parity.sh`) runs
offline: **no oracle binary and no llama.cpp checkout are needed at check time**.
The C++ sources in this directory are kept only to regenerate/extend the golden
file or to dump intermediate tensors when investigating a divergence.

## Model and oracle pin

- Model: `/mnt/models/hy4-flash-gguf/Hy4-flash-Q4_K_M-00001-of-00002.gguf`
  plus shard 2 (`...-00002-of-00002.gguf`). The Rust loader finds shard 2 by
  replacing the `-00001-of-00002` suffix in `--model`.
- Oracle: llama.cpp worktree `/tmp/opencode/llama-hy4-oracle`, pinned to upstream
  commit `15fcfc7357f8de73671d39e7d8c594e1beb3052d` (`15fcfc735`). Check with
  `git -C /tmp/opencode/llama-hy4-oracle rev-parse HEAD`.

Build the oracle worktree (CPU-only is enough), then compile these tools against it:

```sh
WORK=/tmp/opencode/llama-hy4-oracle
cmake -S "$WORK" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
cmake --build "$WORK/build" -j

cd tools/hy4-parity
INC="-I$WORK/include -I$WORK/ggml/include"
LIB="-L$WORK/build/bin -lllama -lggml -lggml-cpu -lggml-base -Wl,-rpath,$WORK/build/bin"
for tool in oracle_hy4 tokenize_hy4 dump_oracle_hy4_q8k oracle_single \
            dump_single fa_kernel_one mm_repack dot32_ref rms_ref; do
    g++ -O2 -std=c++17 $INC "$tool.cpp" -o "/tmp/opencode/$tool" $LIB
done
```

| tool | what it is for |
|---|---|
| `oracle_hy4` | greedy chains, prompt decoded as one batch (`golden.txt`) |
| `oracle_single` | greedy chains, every token decoded alone (`golden-single-decode.txt`) |
| `tokenize_hy4` | prompt ids |
| `dump_single` | every tensor of one single-token decode (tensor-level check) |
| `fa_kernel_one`, `gen_flash_fixtures.py` | flash-attention fixture for burn-vllm's unit tests |
| `mm_repack`, `dot32_ref`, `rms_ref`, `gen_kernel_fixtures.py` | Q8_0, f32-dot and RMS-norm fixtures |
| `mmla2` | the 2x2 MMLA Q8_0 dot (nrc=2) llama.cpp uses for batched matmuls; scoping artifact for the batched prefill |
| `tinyblas_q8` | calls the exported `llamafile_sgemm` (tinyBLAS_Q0_ARM) directly -- the kernel behind every batched Q8_0 matmul in the oracle build |
| `gemm_q8` | the repacked 4x8 GEMM path: quantizes 4 activation rows both ways, runs gemm and gemv; proved gemm==gemv bit-exact and the gemm's fused-FMA-per-block arithmetic |
| `f16_probe` | proves llamafile_sgemm rejects F16xF32 at every n, so batched F16-weight matmuls stay on the per-row vec_dot kernels |
| `tinyblas_f32` | calls the exported `llamafile_sgemm` (F32xF32, needs a real threadpool) -- the kernel behind batched (>= 4 rows) F32-weight matmuls like the MoE router |
| `dump_batch` | dumps every tensor of one batched-prompt ubatch from the oracle (the batch counterpart of `dump_single`) |
| `kprobe*` | race the candidate Q8_0 kernels on real layer-0 tensors; established that the graph uses the nrc=2 MMLA tile for even row counts and the per-row dot for odd (llamafile is compiled out of ggml-cpu.c on MATMUL_INT8 targets) |
| `compare_batch.py` | de-interleaves oracle batch dumps per token and compares against burn-vllm's per-position dumps |

Note: the oracle's debug callbacks (`oracle_debug_callbacks.patch`) are applied to the pinned oracle tree for batch dumps; rebuild after applying.
| `dump_oracle_hy4_q8k` | older cb() dumper kept for the Q8_K investigation |

- `oracle_hy4 MODEL N token_ids...` prints `token logit` per greedy step (the
  first column is the token chain; `N` must equal the golden chain length). The
  prompt is decoded as one batch, llama.cpp's default regime.
- `oracle_single MODEL N token_ids...` prints the `N` greedy tokens with every
  token (prompt included) decoded one at a time on a single thread. This is the
  regime burn-vllm's Hy4 CPU path implements; it regenerates
  `golden-single-decode.txt` (ids are whitespace-separated here).
- `dump_single MODEL token_ids...` writes every tensor of the last token's
  single-token decode, one at a time before it (see "Tensor-level check").
- `tokenize_hy4 MODEL "text"` prints the oracle prompt IDs, comma-separated
  (no BOS, special tokens enabled).
- `dump_oracle_hy4_q8k MODEL 1 token_ids...` dumps `cb()` tensors into
  `$HY4_DUMP_DIR` (`HY4_DUMP_LAYER` selects the layer). The Rust mirror is
  `HY4_DUMP=<dir> HY4_DUMP_POS=<prompt token index>`.

## Reproducing the golden chains

Set `MODEL=/mnt/models/hy4-flash-gguf/Hy4-flash-Q4_K_M-00001-of-00002.gguf`
and run the oracle from `/tmp/opencode` (it needs its `LD_LIBRARY_PATH` only if
the rpath above was omitted). The burn-vllm side ignores `--temp` on this path:
it is always greedy argmax. Each `awk` pipeline yields exactly the chain recorded
in `golden.txt`.

```sh
# "Hello, my name is" -> 50108 13 356 3283 292 6788 4746 1792
/tmp/opencode/tokenize_hy4 "$MODEL" "Hello, my name is"
/tmp/opencode/oracle_hy4 "$MODEL" 8 12433 11 1215 2046 341 | awk '{print $1}'
HY4_PROMPT_IDS=12433,11,1215,2046,341 ./target/release/burn-vllm --model "$MODEL" -n 8

# "The capital of France is" -> 5586 23990 15641 341 269 8778
/tmp/opencode/oracle_hy4 "$MODEL" 6 802 8778 299 12749 341 | awk '{print $1}'
HY4_PROMPT_IDS=802,8778,299,12749,341 ./target/release/burn-vllm --model "$MODEL" -n 6

# "2 + 2 = " -> 19 13 1124 341 259 9863
/tmp/opencode/oracle_hy4 "$MODEL" 6 17 803 220 17 416 220 | awk '{print $1}'
HY4_PROMPT_IDS=17,803,220,17,416,220 ./target/release/burn-vllm --model "$MODEL" -n 6

# "The sky is blue because" -> 299 86490 24690 13 9626 1780
/tmp/opencode/oracle_hy4 "$MODEL" 6 802 20663 341 9629 1950 | awk '{print $1}'
HY4_PROMPT_IDS=802,20663,341,9629,1950 ./target/release/burn-vllm --model "$MODEL" -n 6

# "Once upon a time" -> 11 1132 649 259 2589 21294
/tmp/opencode/oracle_hy4 "$MODEL" 6 15875 5790 259 1118 | awk '{print $1}'
HY4_PROMPT_IDS=15875,5790,259,1118 ./target/release/burn-vllm --model "$MODEL" -n 6
```

Example tensor dumps for a divergence investigation:

```sh
HY4_DUMP_DIR=/tmp/opencode/oracle-dumps-hello-token12433 HY4_DUMP_LAYER=0 \
    /tmp/opencode/dump_oracle_hy4_q8k "$MODEL" 1 12433
HY4_DUMP_DIR=/tmp/opencode/oracle-dumps-sky-prompt \
    /tmp/opencode/dump_oracle_hy4_q8k "$MODEL" 1 802 20663 341 9629 1950
HY4_DUMP=/tmp/opencode/rust-dumps HY4_DUMP_POS=0 HY4_PROMPT_IDS=12433 \
    ./target/release/burn-vllm --model "$MODEL" -n 1
```

Q8_K caveat: llama.cpp's `ggml_cpu_bf16_to_vec_dot_type` truncates BF16
(bits `<< 16`) before `quantize_row_q8_K`; our `q8k` module byte-compares
against ggml's reference block memory (including the fp16 `d` representation).
The K-quant dots are currently NOT wired into the batched expert path
(`HY4_Q8K_WIRE` only affects the legacy `expert_matvec`/`emv` helpers), so they
do not influence any chain in this harness.

## Offline check

```sh
BIN=/path/to/burn-vllm MODEL="$MODEL" sh tools/hy4-parity/check_parity.sh
```

`MODEL` defaults to the path above; `TIMEOUT` (seconds, default 600) caps each
of the five runs. The script prints one `MATCH`/`MISMATCH` line per chain and
exits nonzero if any chain differs or a run fails. It accepts `GOLDEN=...` to
check a different chain file.

## Known-divergent regression baselines

`known-divergent.txt` records the current (incorrect) output for five additional
probes that differ from the oracle. A `MATCH` against it means the behavior has
not changed — it does **not** mean parity. Use it to catch regressions across
all 13 known chains:

```sh
GOLDEN=tools/hy4-parity/known-divergent.txt BIN=/path/to/burn-vllm \
    MODEL="$MODEL" sh tools/hy4-parity/check_parity.sh
```

Root cause of those five divergences: the oracle produces different greedy
answers for the same step depending on whether the token is in a prefill batch
or decoded singly; our exact-dequant matvec tracks the batch regime. See PR #21
for the logit-margin evidence.

## Single-token decode regime

burn-vllm decodes every token (prompt included) one at a time, so the apples-to-
apples reference is the oracle doing the same. `golden-single-decode.txt` holds
ten such chains: the five `golden.txt` prompts plus the five probes from
`known-divergent.txt`, which are longer (18-21 token paths).

```sh
GOLDEN=tools/hy4-parity/golden-single-decode.txt BIN=/path/to/burn-vllm \
    MODEL="$MODEL" sh tools/hy4-parity/check_parity.sh
```

Status on the `hy4-oracle-exact` branch (PR #30): **10 of 10 chains match**,
and the match is bit-exact rather than argmax-deep. With the oracle and
burn-vllm decoding the same tokens one at a time, every tensor both sides
expose by name (520 per position: attention, FFN, iHC and Engram intermediates
and outputs for all 43 layers) and every KV cell compare equal bit for bit
along the `Hello, my name is` path for positions 0-12.

Getting there needed the oracle's exact arithmetic, not merely close values:

- Q8_0 activations: codes rounded to nearest-even, scale stored as f16, and
  the product accumulated the way the repacked i8mm gemv does (one fused
  multiply-add per block into a single f32 accumulator). 3-D weights are not
  repacked by llama.cpp and use its plain NEON kernel instead.
- Q8_K activations (routed experts): `nearest_int` is FMA-contracted in the
  oracle's build, which matters for products that land exactly on `.5` after
  rounding. Q4_K/Q6_K experts use the repacked 8x8 gemv arithmetic.
- KV cache cells are f16; attention is llama.cpp's flash kernel with its online
  softmax (fused running sum inside the key loop, unfused for the sink).
- libm `expf`/`cosf`/`sinf`/`powf` where ggml calls them (Rust's own f32
  implementations differ in the last ulp), and ggml's polynomial vector `expf`
  for the dense and shared-expert SiLU.
- Sums that ggml accumulates in double (RMS norm, softmax, router weights).

### Why `golden.txt` can still differ

`golden.txt` was captured with the prompt as one batch. For multi-token
batches llama.cpp routes the prompt positions through gemm kernels whose
rounding differs from the gemv kernels of single-token decode. The two regimes
agree on the greedy chain for four of the five prompts; `2 + 2 = ` picks a
different last token (`9863` batched, `6468` singly). burn-vllm does not
replicate the batched kernels, so it reports `6468`, the same token the oracle
produces when it decodes singly. Replicating llama.cpp's batched prefill
arithmetic is the remaining gap to `golden.txt`.

### Thread count

burn-vllm's Hy4 result does not depend on `--cpu-threads`. The oracle's can:
with 512 or more cached keys its flash-attention kernel splits the key range
across threads and merges partial sums (`use_split_kv_path` in
`ggml-cpu/ops.cpp`). `oracle_single` pins one thread, so the single-decode
golden stays reproducible on any host. Treat `oracle_hy4` chains longer than
512 tokens the same way.

## Tensor-level check

Matching chains only shows the argmax survived. To compare the numbers
themselves, `verify_path.sh` walks a token path one position at a time: the
oracle (`dump_single`) and burn-vllm each decode `tokens[0..P]` a token at a
time on one thread and dump position `P`; `compare_dumps.py` then compares
every tensor both sides dump under the same name and layer, bit for bit.

```sh
BIN=/path/to/burn-vllm DUMP_SINGLE=/tmp/opencode/dump_single \
    sh tools/hy4-parity/verify_path.sh 12433,11,1215,2046,341,50108 0 5
```

It exits nonzero at the first differing position and lists the differing
tensors. burn-vllm side: `HY4_DUMP=<dir>` writes text dumps of the named
tensors for the token at `HY4_DUMP_POS` (all layers with `HY4_DUMP_ALL`), and
`HY4_DUMP_KV_CELLS` adds the KV cache. The oracle side is raw f32, `s0_<name>-<layer>.bin`.

On the `hy4-oracle-exact` branch every compared tensor and KV cell is exact
along the `Hello, my name is` path, positions 0-12: about 605 tensors per
position, all 43 layers.

To include the KV cache cells, the oracle needs to expose the flash-attention
inputs. Apply `oracle_debug_callbacks.patch` in the oracle worktree and rebuild
(it only adds `cb(...)` names; the numerics do not change):

```sh
git -C "$WORK" apply tools/hy4-parity/oracle_debug_callbacks.patch
cmake --build "$WORK/build" -j
```

Without the patch the check covers the named tensors only. `mm_repack` is also
handy when a single weight row is under suspicion: feed it the row's raw block
bytes and an activation to see what the oracle's library returns for that dot
alone.

## Unit-test fixtures

burn-vllm's unit tests embed their golden values, so they run offline. To
regenerate them, build the oracle and the tools above, then:

```sh
python3 tools/hy4-parity/gen_flash_fixtures.py /tmp/opencode/fa_kernel_one
python3 tools/hy4-parity/gen_kernel_fixtures.py \
    /tmp/opencode/mm_repack /tmp/opencode/dot32_ref /tmp/opencode/rms_ref
```

- `gen_flash_fixtures.py` prints the two cases of
  `flash_attention_matches_ggml_kernel` (seed, sink, FNV-1a of the output bits,
  first four outputs). It only keeps inputs where the WRONG contraction of the
  running sum visibly disagrees with the kernel, so each case pins one of them.
- `gen_kernel_fixtures.py` prints the Q8_0 gemv and plain-dot rows, the f32 dot
  and the RMS norm cases of `cpu_moe`'s and `hy4_model`'s tests, likewise chosen
  so that credible rewrites of each kernel change the result.

Both are deterministic. The expert-weight and SiLU cases in `hy4_model`'s tests
were taken from real oracle dumps (layer 8 router weights, layer 4 shared-expert
activations) and have no generator.

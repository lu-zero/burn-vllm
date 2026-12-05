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
for tool in oracle_hy4 tokenize_hy4 dump_oracle_hy4_q8k oracle_single; do
    g++ -O2 -std=c++17 $INC "$tool.cpp" -o "/tmp/opencode/$tool" $LIB
done
```

- `oracle_hy4 MODEL N token_ids...` prints `token logit` per greedy step (the
  first column is the token chain; `N` must equal the golden chain length). The
  prompt is decoded as one batch, llama.cpp's default regime.
- `oracle_single MODEL N token_ids...` prints the `N` greedy tokens with every
  token (prompt included) decoded one at a time on a single thread. This is the
  regime burn-vllm's Hy4 CPU path implements; it regenerates
  `golden-single-decode.txt` (ids are whitespace-separated here).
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

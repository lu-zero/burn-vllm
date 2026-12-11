#!/bin/sh
# Tensor-level parity check along a token path, one position at a time.
#
#   usage: verify_path.sh TOKENS(csv) FIRST_POS LAST_POS
#
# For each position P the oracle (dump_single) and burn-vllm each decode
# tokens[0..P] one token at a time on one thread and dump position P's tensors
# (and KV cells); compare_dumps.py then compares every tensor both sides dump,
# bit for bit. Exits nonzero at the first differing position.
#
# env: DUMP_SINGLE  built tools/hy4-parity/dump_single   (default: ./dump_single)
#      BIN          burn-vllm binary        MODEL  GGUF (shard 1)
#      WORK         scratch dir             (default: ${TMPDIR:-/tmp}/hy4-verify)
# The RUN must use a burn-vllm built from the sources under test.
set -u
tokens=$1; first=$2; last=$3
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
dump=${DUMP_SINGLE:-$here/dump_single}
bin=${BIN:?set BIN to the burn-vllm binary under test}
model=${MODEL:-/mnt/models/hy4-flash-gguf/Hy4-flash-Q4_K_M-00001-of-00002.gguf}
work=${WORK:-${TMPDIR:-/tmp}/hy4-verify}
n=$(echo "$tokens" | tr ',' '\n' | wc -l)
[ -x "$dump" ] || { echo "DUMP_SINGLE is not executable: $dump" >&2; exit 2; }
[ -x "$bin" ] || { echo "BIN is not executable: $bin" >&2; exit 2; }
[ "$last" -lt "$n" ] || { echo "last position $last >= path length $n" >&2; exit 2; }
mkdir -p "$work"
rc=0
P=$first
while [ "$P" -le "$last" ]; do
    ids=$(echo "$tokens" | cut -d',' -f1-$((P + 1)))
    od=$work/o$P
    rd=$work/r$P
    rm -rf "$od" "$rd"
    mkdir -p "$od" "$rd"
    HY4_DUMP_DIR=$od HY4_DUMP_PAT= "$dump" "$model" $(echo "$ids" | tr ',' ' ') >/dev/null 2>&1 || {
        echo "pos $P: oracle dump failed"; exit 2; }
    HY4_DUMP=$rd HY4_DUMP_ALL=1 HY4_DUMP_KV_CELLS=1 HY4_DUMP_POS=$P HY4_PROMPT_IDS=$ids \
        "$bin" --cpu-threads 1 --model "$model" -n 1 >/dev/null 2>/dev/null || {
        echo "pos $P: burn-vllm failed"; exit 2; }
    if out=$(python3 "$here/compare_dumps.py" "$od" "$rd"); then
        :
    else
        rc=$((rc + 1))
    fi
    printf 'pos %2d: %s\n' "$P" "$(printf '%s' "$out" | tr '\n' ' ')"
    P=$((P + 1))
done
if [ "$rc" -eq 0 ]; then
    echo "$work: every compared tensor is bit-exact"
else
    echo "$rc position(s) differ (see $work)" >&2
    exit 1
fi

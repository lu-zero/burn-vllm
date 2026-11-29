#!/bin/sh
# Replay the committed Hy4-flash golden token chains against a burn-vllm binary.
# No oracle binary is needed: golden.txt is the frozen reference.
#
#   BIN=/path/to/burn-vllm [MODEL=/path/to/model.gguf] [TIMEOUT=600] \
#     sh tools/hy4-parity/check_parity.sh
set -u

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
golden=${GOLDEN:-$here/golden.txt}
bin=${BIN:-}
model=${MODEL:-/mnt/models/hy4-flash-gguf/Hy4-flash-Q4_K_M-00001-of-00002.gguf}
limit=${TIMEOUT:-600}

die() { printf 'check_parity: %s\n' "$*" >&2; exit 2; }
trim() { printf '%s' "$1" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//'; }

[ -n "$bin" ] || die 'set BIN to the burn-vllm binary to check'
[ -x "$bin" ] || die "BIN is not executable: $bin"
[ -r "$golden" ] || die "cannot read golden file: $golden"
[ -r "$model" ] || die "cannot read model: $model"
command -v timeout >/dev/null 2>&1 || die 'timeout(1) is required'

tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/hy4-parity.XXXXXX") || die 'mktemp failed'
trap 'rm -rf "$tmpdir"' 0 1 2 3 15

total=$(awk -F'|' '$1 !~ /^[[:space:]]*($|#)/ { n++ } END { print n + 0 }' "$golden")
checked=0
failed=0
while IFS='|' read -r prompt ids expected; do
    prompt=$(trim "$prompt")
    case $prompt in '' | '#'*) continue ;; esac
    ids=$(trim "$ids")
    expected=$(trim "$expected")
    [ -n "$ids" ] && [ -n "$expected" ] || continue

    # The expected chain length is the number of tokens to generate.
    set -- $expected
    n=$#
    checked=$((checked + 1))
    printf '[%d/%d] %s | ids=%s | expecting %d tokens ... ' \
        "$checked" "$total" "$prompt" "$ids" "$n"

    if ! HY4_PROMPT_IDS="$ids" timeout "$limit" "$bin" \
        --model "$model" -n "$n" >"$tmpdir/out" 2>"$tmpdir/err"; then
        printf 'FAIL (binary exited nonzero or timed out)\n'
        tail -n 5 "$tmpdir/err" >&2
        failed=$((failed + 1))
        continue
    fi

    # The Hy4 CLI prints one integer token per space on stdout; stderr holds
    # only diagnostics (config summary, ...). Keep pure integer fields only.
    tr -s '[:space:]' '\n' <"$tmpdir/out" |
        sed -n '/^[0-9][0-9]*$/p' >"$tmpdir/got"
    printf '%s\n' "$expected" | tr ' ' '\n' |
        sed -n '/^[0-9][0-9]*$/p' >"$tmpdir/want"

    if cmp -s "$tmpdir/got" "$tmpdir/want"; then
        printf 'MATCH\n'
    else
        printf 'MISMATCH\n'
        diff -u "$tmpdir/want" "$tmpdir/got" || :
        failed=$((failed + 1))
    fi
done <"$golden"

if [ "$checked" -eq 0 ]; then
    die "no golden chains found in $golden"
fi
if [ "$failed" -ne 0 ]; then
    printf '%d of %d golden chains FAILED\n' "$failed" "$checked" >&2
    exit 1
fi
printf 'All %d golden chains MATCH.\n' "$checked"

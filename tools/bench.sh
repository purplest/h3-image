#!/bin/bash
# SPEC §6: back-to-back benchmark runs of h3-image.
#
# usage: tools/bench.sh WxH RUNS [h3-image opts...]
#
# Runs seeds 1..RUNS with --min-area 1024 --profile, timing each run with
# /usr/bin/time -l. Per-run logs, time reports and PNGs land in the output
# directory; a summary line is appended to summary.txt there.
#
# env: H3I_BENCH_MODEL     model dir (default $H3I_GGUF_DIR or the GGUF set)
#      H3I_BENCH_PROMPT    prompt text (fox prompt by default)
#      H3I_BENCH_OUT       output dir (default outputs/bench-WxH-<stamp>)
#      H3I_BENCH_COOLDOWN  seconds to sleep between runs (default 0)
set -u
cd "$(dirname "$0")/.." || exit 1

usage() {
    echo "usage: tools/bench.sh WxH RUNS [h3-image opts]" >&2
    exit 2
}

[ $# -ge 2 ] || usage
W="${1%%x*}"
H="${1#*x}"
case "$1" in
*[!0-9x]* | "" ) usage ;;
esac
[ -n "$W" ] && [ -n "$H" ] && [ "$W" != "$1" ] || usage
RUNS="$2"
case "$RUNS" in *[!0-9]* | "") usage ;; esac
[ "$RUNS" -ge 1 ] || usage
shift 2

BIN=./h3-image
if [ ! -x "$BIN" ]; then
    echo "skip: build h3-image first (make)"
    exit 0
fi
MODEL="${H3I_BENCH_MODEL:-${H3I_GGUF_DIR:-$HOME/models/MiniMax-H3-Image-GGUF}}"
if [ ! -d "$MODEL" ]; then
    echo "skip: no model dir at $MODEL"
    exit 0
fi
PROMPT="${H3I_BENCH_PROMPT:-a red fox sitting in autumn grass}"
COOLDOWN="${H3I_BENCH_COOLDOWN:-0}"
OUT="${H3I_BENCH_OUT:-outputs/bench-${W}x${H}-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT" || exit 1

: >"$OUT/summary.txt"
for seed in $(seq 1 "$RUNS"); do
    if [ "$seed" -gt 1 ] && [ "$COOLDOWN" -gt 0 ]; then
        sleep "$COOLDOWN"
    fi
    echo "== seed $seed -> $OUT/seed$seed.png"
    /usr/bin/time -l -o "$OUT/seed$seed.time" \
        "$BIN" -m "$MODEL" -p "$PROMPT" -W "$W" -H "$H" \
        --min-area 1024 --profile -s "$seed" -o "$OUT/seed$seed.png" \
        "$@" 2>"$OUT/seed$seed.log"
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "FAIL: seed $seed exited $rc (see $OUT/seed$seed.log)" >&2
        exit 1
    fi
    wall=$(sed -n 's/^wrote .* in \([0-9.]*\) s:.*/\1/p' "$OUT/seed$seed.log" |
        tail -1)
    rss=$(sed -n 's/^ *\([0-9][0-9]*\) *maximum resident set size.*/\1/p' \
        "$OUT/seed$seed.time" | tail -1)
    gib=$(awk -v b="${rss:-0}" 'BEGIN { printf "%.2f", b / 1073741824 }')
    echo "   wall ${wall:-?} s, peak RSS ${gib} GiB" | tee -a "$OUT/summary.txt"
    echo "$seed ${wall:-0} ${rss:-0}" >>"$OUT/summary.txt"
done

awk -v w="$W" -v h="$H" -v n="$RUNS" '
    $1 ~ /^[0-9]+$/ { walls += $2; rss += $3; runs++ }
    END {
        if (runs)
            printf "bench %sx%s: %d runs, mean wall %.1f s, mean peak RSS %.2f GiB\n",
                   w, h, runs, walls / runs, rss / runs / 1073741824
    }' "$OUT/summary.txt" | tee -a "$OUT/summary.txt"
echo "results in $OUT"
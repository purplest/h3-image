#!/bin/bash
# The standard benchmark battery for one machine: one GPU generation, one
# Neural Engine generation and the bench_gpu microbench, then a Markdown
# table row for the README results table so every device is measured the
# same way (M1, M3, M3 Max, ...).
#
# usage: tools/bench_report.sh [WxH]    (default 1024x1024)
#
# Each part is skipped independently and reported as "-" when its inputs
# are missing: ./h3-image plus a model dir (H3I_BENCH_MODEL, else
# $H3I_GGUF_DIR or ~/models/MiniMax-H3-Image-GGUF) for the end-to-end
# runs, build/bench_gpu for the microbench.
set -u
cd "$(dirname "$0")/.." || exit 1
WH="${1:-1024x1024}"

chip="$(sysctl -n machdep.cpu.brand_string)"
ram="$(sysctl -n hw.memsize | awk '{printf "%.0f", $1 / 1073741824}')"
os="$(sw_vers -productVersion)"
day="$(date +%Y-%m-%d)"

# wall + RSS of one bench.sh run, parsed from its summary line.
run_wall_rss() {
    local line
    line=$(./tools/bench.sh "$@" 2>/dev/null |
        sed -n 's/.*mean wall \([0-9.]*\) s, mean peak RSS \([0-9.]*\) GiB.*/\1 \2/p' |
        tail -1)
    if [ -n "$line" ]; then
        echo "$line"
    else
        echo "- -"
    fi
}

if [ -x ./h3-image ] && [ -x ./tools/bench.sh ]; then
    read -r gpu_wall gpu_rss <<<"$(run_wall_rss "$WH" 1)"
    read -r ne_wall ne_rss <<<"$(run_wall_rss "$WH" 1 --neural-engine)"
else
    gpu_wall="-"; gpu_rss="-"; ne_wall="-"; ne_rss="-"
fi

qkv="-"; mlp="-"; sdpa="-"; dec="-"
if [ -x ./build/bench_gpu ]; then
    micro=$(./build/bench_gpu 2>/dev/null)
    qkv=$(awk '/^QKV/ {v = $(NF - 1)} END {print v}' <<<"$micro")
    mlp=$(awk '/^MLP/ {v = $(NF - 1)} END {print v}' <<<"$micro")
    sdpa=$(awk '/^SDPA/ {v = $(NF - 1)} END {print v}' <<<"$micro")
    dec=$(awk '/GB\/s raw/ {v = $(NF - 2)} END {print v}' <<<"$micro")
    [ -n "$qkv" ] || qkv="-"
    [ -n "$mlp" ] || mlp="-"
    [ -n "$sdpa" ] || sdpa="-"
    [ -n "$dec" ] || dec="-"
fi

echo
echo "device: $chip, $ram GiB, macOS $os, $day"
echo "copy into the README results table:"
echo
echo "| $day | $chip, $ram GiB, macOS $os | $gpu_wall s ($gpu_rss GiB) |" \
     "$ne_wall s | $qkv / $mlp / $sdpa TFLOP/s | $dec GB/s |"
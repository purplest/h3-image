#!/bin/bash
# SPEC A13 gate: the Neural Engine DiT path must stay deterministic and
# within ~30 dB PSNR of the GPU path on a typical prompt, with every
# overflow handled (the run completes and prints the §5.8 profile line).
# Skips cleanly without the model dir or a build.
set -u
cd "$(dirname "$0")/.." || exit 1
MODEL="${H3I_MODEL_DIR:-$HOME/models/MiniMax-H3-Image}"
if [ ! -d "$MODEL" ]; then
    echo "skip: no model dir at $MODEL"
    exit 0
fi
BIN=./h3-image
if [ ! -x "$BIN" ]; then
    echo "skip: build h3-image first (make)"
    exit 0
fi
if [ ! -x build/psnr ]; then
    make tools >/dev/null 2>&1 || { echo "skip: cannot build psnr"; exit 0; }
fi
P="a red fox sitting in autumn grass"
WORK=$(mktemp -d) || exit 1
trap 'rm -rf "$WORK"' EXIT
run_ne() {
    "$BIN" -m "$MODEL" --neural-engine -p "$P" -s 7 -W 512 -H 512 \
        --min-area 262144 -q -o "$1" 2>"$2"
}
run_ne "$WORK/a.png" "$WORK/ne.log" || { echo "FAIL: NE run"; exit 1; }
run_ne "$WORK/b.png" /dev/null || { echo "FAIL: NE run 2"; exit 1; }
if ! cmp -s "$WORK/a.png" "$WORK/b.png"; then
    echo "FAIL: NE path not deterministic across runs"
    exit 1
fi
"$BIN" -m "$MODEL" -p "$P" -s 7 -W 512 -H 512 --min-area 262144 -q \
    -o "$WORK/gpu.png" 2>/dev/null || { echo "FAIL: GPU run"; exit 1; }
db=$(build/psnr "$WORK/gpu.png" "$WORK/a.png") || exit 1
if ! awk -v d="$db" 'BEGIN { exit (d >= 30.0) ? 0 : 1 }'; then
    echo "FAIL: NE vs GPU PSNR $db < 30 dB"
    exit 1
fi
if ! grep -q "Neural Engine" "$WORK/ne.log"; then
    echo "FAIL: NE profile line missing"
    exit 1
fi
# In-process repeat gate (PLAN-macos-app.md phase 1): two NE generations
# in ONE process must agree byte-for-byte (the runner keeps one live
# model set per process). Skipped when the test binary is not built.
if [ -x build/test_repeat ]; then
    if ! H3I_REPEAT_ANE=1 H3I_MODEL_DIR="$MODEL" ./build/test_repeat; then
        echo "FAIL: in-process NE repeat"
        exit 1
    fi
else
    echo "note: build/test_repeat absent, skipping in-process NE repeat"
fi
echo "ok: NE deterministic, PSNR $db dB vs GPU"
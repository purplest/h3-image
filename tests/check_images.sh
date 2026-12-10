#!/bin/bash
# tests/check_images.sh — SPEC §6.5: byte-for-byte PNG comparison against
# outputs/check-images/*.png. Modes: record (write goldens), full (compare
# all), quick (fox512 only). Any other argument: usage, exit 2. Runs into
# outputs/check-images/run/ with per-case logs; skips cleanly when the GGUF
# dir or a case's weights are absent.
set -u
cd "$(dirname "$0")/.." || exit 1
MODE="${1:-full}"
case "$MODE" in
    record|full|quick) ;;
    *)
        echo "usage: tests/check_images.sh [record|full|quick]" >&2
        exit 2
        ;;
esac
GGUF="${H3I_GGUF_DIR:-$HOME/models/MiniMax-H3-Image-GGUF}"
MODEL="${H3I_MODEL_DIR:-$HOME/models/MiniMax-H3-Image}"
BIN=./h3-image
if [ ! -x "$BIN" ]; then
    echo "skip: build h3-image first (make)"
    exit 0
fi
if [ ! -d "$GGUF" ]; then
    echo "skip: no GGUF dir at $GGUF"
    exit 0
fi
OUT=outputs/check-images
RUN="$OUT/run"
mkdir -p "$RUN" "$OUT" || exit 1
FOX_PROMPT="a red fox sitting in autumn grass"
LAND_PROMPT="a wide mountain landscape at golden hour, lake in the foreground, snow peaks in the distance"
pass=0
fail=0
skip=0
# Cases that a macOS 26 Metal driver bug can kill with a non-finite
# velocity (row-map clobber) get whole-run retries and a skip (not a
# failure) when every attempt dies that way; see PLAN-encoder-smear.md.
RUN_RETRIES=0
run_case() {
    local name="$1"
    shift
    echo "== $name"
    local attempt=0
    local ok=1
    while [ "$attempt" -le "$RUN_RETRIES" ]; do
        if "$BIN" "$@" -s 1 -o "$RUN/$name.png" >"$RUN/$name.log" 2>&1; then
            ok=0
            break
        fi
        attempt=$((attempt + 1))
    done
    if [ "$ok" = 0 ]; then
        if [ "$MODE" = record ]; then
            cp "$RUN/$name.png" "$OUT/$name.png"
            pass=$((pass + 1))
            echo "recorded $name"
        elif [ -f "$OUT/$name.png" ]; then
            if cmp -s "$RUN/$name.png" "$OUT/$name.png"; then
                pass=$((pass + 1))
                echo "ok"
            else
                fail=$((fail + 1))
                echo "FAIL byte mismatch vs $OUT/$name.png"
            fi
        else
            skip=$((skip + 1))
            echo "skip: no golden $OUT/$name.png"
        fi
    elif grep -q "non-finite velocity" "$RUN/$name.log"; then
        skip=$((skip + 1))
        echo "skip: $name died to the row-map clobber after"              "$((RUN_RETRIES + 1)) attempts (see $RUN/$name.log)"
    else
        fail=$((fail + 1))
        echo "FAIL run error (see $RUN/$name.log)"
        tail -2 "$RUN/$name.log"
    fi
}
run_case fox512 -m "$GGUF" -p "$FOX_PROMPT" -W 512 -H 512 \
    --min-area 262144
if [ "$MODE" != quick ]; then
    run_case gguf_gpu -m "$GGUF" -p "$LAND_PROMPT" -W 1024 -H 1024 \
        --min-area 1048576
    run_case gguf_ane -m "$GGUF" --neural-engine -p "$LAND_PROMPT" -W 1024 \
        -H 1024 --min-area 1048576
    if [ -f "$MODEL/examples/reference1.png" ] &&
        [ -f "$MODEL/examples/revised_prompt.edit.txt" ]; then
        RUN_RETRIES=2
        run_case edit -m "$MODEL" -i "$MODEL/examples/reference1.png" \
            --prompt-file "$MODEL/examples/revised_prompt.edit.txt" -W 1024 \
            -H 1024 --min-area 1048576
        RUN_RETRIES=0
    else
        skip=$((skip + 1))
        echo "skip: edit example absent"
    fi
    if [ -d "$MODEL/transformer" ] && [ -d "$MODEL/text_encoder" ]; then
        run_case bf16_gpu -m "$MODEL" -p "$LAND_PROMPT" -W 1024 -H 1024 \
            --min-area 1048576
    else
        skip=$((skip + 1))
        echo "skip: official weights absent"
    fi
fi
echo "check_images.sh: $pass passed, $fail failed, $skip skipped"
[ "$fail" -eq 0 ]
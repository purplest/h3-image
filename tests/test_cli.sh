#!/bin/bash
# tests/test_cli.sh — CLI gate (SPEC §6.5): every option, message and
# exit code. No weights or GPU generation needed except --info.
set -u
cd "$(dirname "$0")/.." || exit 1
BIN=./h3-image
if [ ! -x "$BIN" ]; then
    echo "skip: build h3-image first (make)"
    exit 0
fi
pass=0
fail=0
expect() { # expect NAME CODE ERE [ARGS...]
    local name="$1" code="$2" ere="$3"
    shift 3
    local out rc
    out=$("$BIN" "$@" 2>&1)
    rc=$?
    if [ "$rc" -ne "$code" ]; then
        echo "FAIL $name: exit $rc, want $code"
        fail=$((fail + 1))
        return
    fi
    if ! printf '%s' "$out" | grep -qE -e "$ere"; then
        echo "FAIL $name: output does not match /$ere/"
        fail=$((fail + 1))
        return
    fi
    pass=$((pass + 1))
}

expect help 0 'Usage:.*-p TEXT|--prompt' --help
expect help-h 0 '--min-area' -h
expect no-prompt 2 'a prompt is required'
expect unknown 2 'unknown option' --bogus
expect w-noval 2 'needs a value' -W
expect w-abc 2 'invalid -W' -p x -W abc
expect w-8 2 'invalid -W' -p x -W 8
expect seed-neg 2 'invalid seed' -p x -s -5
expect minarea-10 2 '--min-area must be within' -p x --min-area 10
expect weights-fast 2 '--weights must be' -p x --weights fast
expect both-prompts 2 'use either --prompt or --prompt-file' -p x \
    --prompt-file /dev/null
expect missing-file 1 'cannot read /nonexistent' \
    --prompt-file /nonexistent-file-xyz
expect missing-model 1 'does not exist' -p x -m /nonexistent-model-dir
EMPTY=$(mktemp -d)
expect empty-dir 1 'no diffusion transformer found' -p x -m "$EMPTY"
rmdir "$EMPTY" 2>/dev/null
expect missing-ref 1 '/nonexistent-ref\.png' -p x -i /nonexistent-ref.png
REFS=()
for i in $(seq 1 17); do REFS+=(-i /nonexistent-ref.png); done
expect too-many-refs 2 'at most 16 reference images' -p x "${REFS[@]}"
expect info 0 'Metal budget:' --info

echo "test_cli.sh: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
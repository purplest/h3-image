#!/bin/bash
# tools/download.sh — fetch h3-image model weights (SPEC part 7).
#
# usage: tools/download.sh STAGE...
#
#   gguf                  GGUF inference set (~24 GiB)   → $H3I_GGUF_DIR
#   official-small        configs/tokenizer/vae/examples → $H3I_MODEL_DIR
#   official-transformer  official DiT shards (~65 GiB)  → $H3I_MODEL_DIR
#   official-text-encoder official TE shards (~53 GiB)   → $H3I_MODEL_DIR
#   official-edit         vision shard (model-00014)     → $H3I_MODEL_DIR
#
# env: H3I_GGUF_DIR   (default ~/models/MiniMax-H3-Image-GGUF)
#      H3I_MODEL_DIR  (default ~/models/MiniMax-H3-Image)
#      H3I_DIT_QUANT  Q3_K_M|Q4_K_M|Q5_K_M|Q8_0   (default Q4_K_M)
#      H3I_TE_QUANT   Q2_K_M|Q4_K_M               (default Q2_K_M)
#      H3I_HUB        huggingface|modelscope      (default huggingface)

set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"

header() {
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
}

fail_usage() {
    header
    exit 2
}

[ $# -ge 1 ] || fail_usage

# uvx (huggingface_hub[hf_xet] runner) — pip3 install --user uv puts it
# under ~/Library/Python/3.9/bin on macOS; ~/.local/bin elsewhere.
if ! command -v uvx >/dev/null 2>&1; then
    for d in "$HOME/Library/Python/3.9/bin" "$HOME/.local/bin"; do
        if [ -x "$d/uvx" ]; then
            PATH="$d:$PATH"
            export PATH
            break
        fi
    done
fi
if ! command -v uvx >/dev/null 2>&1; then
    echo "download.sh: uvx not found — install with: pip3 install --user uv" >&2
    exit 1
fi

GGUF_DIR="${H3I_GGUF_DIR:-$HOME/models/MiniMax-H3-Image-GGUF}"
MODEL_DIR="${H3I_MODEL_DIR:-$HOME/models/MiniMax-H3-Image}"
DIT_QUANT="${H3I_DIT_QUANT:-Q4_K_M}"
TE_QUANT="${H3I_TE_QUANT:-Q2_K_M}"
HUB="${H3I_HUB:-huggingface}"

case "$DIT_QUANT" in
    Q3_K_M|Q4_K_M|Q5_K_M|Q8_0) ;;
    *) echo "download.sh: invalid H3I_DIT_QUANT '$DIT_QUANT'" >&2; exit 2 ;;
esac
case "$TE_QUANT" in
    Q2_K_M|Q4_K_M) ;;
    *) echo "download.sh: invalid H3I_TE_QUANT '$TE_QUANT'" >&2; exit 2 ;;
esac
case "$HUB" in
    huggingface|modelscope) ;;
    *) echo "download.sh: invalid H3I_HUB '$HUB'" >&2; exit 2 ;;
esac

# need_free DIR GIB — SPEC §7 free-space check, exit 1 on failure.
need_free() {
    dir="$1"
    gib="$2"
    mkdir -p "$dir" || exit 1
    avail_kib="$(df -k "$dir" | awk 'NR==2 {print $4}')"
    avail=$(( avail_kib / 1024 / 1024 ))
    if [ "$avail" -lt "$gib" ]; then
        echo "download.sh: need $gib GiB free in $dir, $avail GiB available" >&2
        exit 1
    fi
}

hfget() {
    HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_TELEMETRY=1 \
        uvx --from 'huggingface_hub[hf_xet]' hf download "$@"
}

# official stages: HF repo or ModelScope (via tools/modelscope_get.py).
official_get() {
    dest="$1"
    shift
    if [ "$HUB" = modelscope ]; then
        if [ ! -f "$ROOT/tools/modelscope_get.py" ]; then
            echo "download.sh: H3I_HUB=modelscope needs tools/modelscope_get.py" >&2
            return 1
        fi
        python3 "$ROOT/tools/modelscope_get.py" MiniMax/MiniMax-H3-Image \
            "$dest" "$@" || return 1
    else
        hfget MiniMaxAI/MiniMax-H3-Image "$@" --local-dir "$dest" || return 1
    fi
}

stage_gguf() {
    need_free "$GGUF_DIR" 40
    if [ "$HUB" = modelscope ]; then
        # ModelScope route: small files from the official MS mirror; TE GGUF
        # from leejet; VAE from Comfy-Org; pruned DiT GGUF from unsloth.
        # The spec's canonical DiT source (Hearthscale) is HF-only with no
        # ModelScope mirror; unsloth/MiniMax-H3-Image-GGUF carries the same
        # pruned quantizations under identical names, and every file is
        # sha256-verified against the hub metadata.
        python3 "$ROOT/tools/modelscope_get.py" MiniMax/MiniMax-H3-Image \
            "$GGUF_DIR" tokenizer/tokenizer.json vae/config.json \
            pdd_config.json || return 1
        python3 "$ROOT/tools/modelscope_get.py" leejet/MiniMax-H3-GGUF \
            "$GGUF_DIR" "qwen3vl_32b_minimax_h3-$TE_QUANT.gguf" &
        p1=$!
        python3 "$ROOT/tools/modelscope_get.py" Comfy-Org/MiniMax-H3-Image \
            "$GGUF_DIR" vae/minimax_h3_image_vae_fp16.safetensors &
        p2=$!
        dit_gguf="minimax_h3_image_pruned-$DIT_QUANT.gguf"
        if [ -f "$GGUF_DIR/$dit_gguf" ]; then
            echo "download.sh: $dit_gguf already present"
            p3=""
        else
            python3 "$ROOT/tools/modelscope_get.py" unsloth/MiniMax-H3-Image-GGUF \
                "$GGUF_DIR" "$dit_gguf" &
            p3=$!
        fi
        rc=0
        wait "$p1" || rc=1
        wait "$p2" || rc=1
        if [ -n "$p3" ]; then
            wait "$p3" || rc=1
        fi
        return $rc
    fi
    # Config/tokenizer files from the official repo land in the GGUF dir.
    hfget MiniMaxAI/MiniMax-H3-Image \
        tokenizer/tokenizer.json vae/config.json pdd_config.json \
        --local-dir "$GGUF_DIR" || return 1
    # The three big weight files download in parallel.
    hfget Hearthscale/MiniMax-H3-Image-GGUF \
        "minimax_h3_image_pruned-$DIT_QUANT.gguf" --local-dir "$GGUF_DIR" &
    p1=$!
    hfget leejet/MiniMax-H3-GGUF \
        "qwen3vl_32b_minimax_h3-$TE_QUANT.gguf" --local-dir "$GGUF_DIR" &
    p2=$!
    # The Comfy VAE is always from HF (SPEC §7).
    hfget Comfy-Org/MiniMax-H3-Image \
        vae/minimax_h3_image_vae_fp16.safetensors --local-dir "$GGUF_DIR" &
    p3=$!
    rc=0
    wait "$p1" || rc=1
    wait "$p2" || rc=1
    wait "$p3" || rc=1
    return $rc
}

for stage in "$@"; do
    case "$stage" in
        gguf)
            stage_gguf || { echo "download.sh: stage '$stage' failed" >&2; exit 1; }
            ;;
        official-small)
            need_free "$MODEL_DIR" 5
            official_get "$MODEL_DIR" \
                '*.json' 'tokenizer/*' 'pdd_*' 'vae/*' LICENSE \
                'examples/reference1.png' 'examples/*.txt' \
                || { echo "download.sh: stage '$stage' failed" >&2; exit 1; }
            ;;
        official-transformer)
            need_free "$MODEL_DIR" 65
            official_get "$MODEL_DIR" \
                'transformer/*.json' 'transformer/model-*-of-00012.safetensors' \
                || { echo "download.sh: stage '$stage' failed" >&2; exit 1; }
            ;;
        official-text-encoder)
            need_free "$MODEL_DIR" 53
            official_get "$MODEL_DIR" \
                'text_encoder/*.json' \
                text_encoder/model-000{01,02,03,04,05,06,07,08,09}-of-00014.safetensors \
                text_encoder/model-0001{0,1,2,3}-of-00014.safetensors \
                || { echo "download.sh: stage '$stage' failed" >&2; exit 1; }
            ;;
        official-edit)
            need_free "$MODEL_DIR" 4
            official_get "$MODEL_DIR" \
                'text_encoder/model-00014-of-00014.safetensors' \
                || { echo "download.sh: stage '$stage' failed" >&2; exit 1; }
            ;;
        *)
            fail_usage
            ;;
    esac
    echo "download.sh: stage '$stage' complete"
done

exit 0
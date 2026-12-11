# CLI reference

[README](../README.md) covers setup and quick start; this page is the full
flag and environment reference. `./h3-image -h` prints the same table in
compact form. Exit codes: 0 ok, 1 runtime error, 2 bad arguments.

## Flags

| Flag | Meaning |
|------|---------|
| `-m, --model DIR` | model directory in the official safetensors layout or a GGUF layout; required unless the per-component overrides below are given |
| `--diffusion-model PATH` | override the DiT weights resolved from `-m` |
| `--text-encoder PATH` | override the Qwen3-VL text encoder weights |
| `--vae PATH` | override the VAE weights |
| `--tokenizer PATH` | override `tokenizer.json` |
| `-p, --prompt TEXT` | prompt; the last one wins. Mutually exclusive with `--prompt-file` |
| `--prompt-file FILE` | read the prompt from a file (useful for long edit prompts) |
| `-i, --image FILE` | reference image for editing; repeatable, up to 16. Any `-i` switches to the edit path |
| `-W, --width N` | requested output width, 16..16384 (default 1024) |
| `-H, --height N` | requested output height, 16..16384 (default 1024) |
| `--min-area N` | minimum generation area, 1024..16777216 (default 2048²). The canvas keeps the requested aspect ratio, rounds to a multiple of 32 and never goes below this area — so a bare `-W 1024 -H 1024` run renders at 2048²; pass e.g. `--min-area 262144` to hold 512² |
| `-s, --seed N` | RNG seed; the GPU path is deterministic per seed. Default: random per run |
| `-o, --output FILE` | output PNG (default `h3-image.png`) |
| `--weights MODE` | `auto`, `resident` or `stream` weight loading (default `auto`: resident when it fits, else streamed) |
| `--neural-engine` | master switch of the Neural Engine path: runs the DiT matrix multiplies on the ANE (default off: GPU). Needs `HOME` or a preset `H3I_ANE`; individual ops fall back to the GPU on FP16 overflow. `--neural-split` refines this path and turns it on by itself |
| `--neural-split N` | sub-option of the NE path: percent (0..99) of each DiT matmul's rows computed on the Neural Engine, the remaining rows concurrently on the GPU. Using it turns the NE path on by itself — you do **not** need to pass `--neural-engine` as well; `N=0` means no split. It has no effect at all unless the NE path is active. Default 0. Tune per device with `build/bench_split`; see docs/BENCHMARKS.md |
| `--show` | display the result in the terminal (kitty/Sixel/IT2 protocol detection) |
| `--profile` | print the profiling summary (also the §5.8 Neural Engine line) |
| `-q, --quiet` | no banner, progress or summary |
| `--info` | print device information and exit |
| `-h, --help` | usage |

## Environment variables

Variables that change program behaviour:

| Variable | Meaning |
|----------|---------|
| `H3I_ANE` | Neural Engine model cache directory; `--neural-engine` sets it under `$HOME` when unset, and a non-empty value is what enables the NE path |
| `H3I_SHADERS` | path to the compiled shader bundle (default `build/h3i_shaders.metal`) |
| `H3I_DUMP_DIR` | write pipeline debug dumps here (investigation aid) |
| `H3I_BENCH_*` | benchmark overrides; see [Benchmarks](BENCHMARKS.md) |
| `H3I_GGUF_DIR`, `H3I_MODEL_DIR`, `H3I_SOURCE`, `H3I_DOWNLOAD_WORKERS` | weight download settings; see `tools/download.sh` |

Further `H3I_DEBUG_*` / `H3I_SKIP_*` variables are env-gated diagnostics
used while developing; they are not part of the stable CLI.
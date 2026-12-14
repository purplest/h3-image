# CLI reference

[README](../README.md) covers setup and quick start; this page is the full
flag and environment reference. `./h3-image -h` prints the same table in
compact form. Exit codes: 0 ok, 1 runtime error, 2 bad arguments.

This page covers the CLI only. To embed the engine as a library in your own
C / Objective-C / Swift program, use the public facade instead — see
[Integrating the engine](INTEGRATION.md).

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
| `--neural-split N` | sub-option of the NE path: percent (0..99) of each DiT matmul's rows computed on the Neural Engine, the remaining rows concurrently on the GPU, or `auto` (probe at startup, adapt during the run — see below). Using it turns the NE path on by itself — you do **not** need to pass `--neural-engine` as well; `N=0` means no split. It has no effect at all unless the NE path is active. Default 0. Tune per device with `build/bench_split`; see docs/BENCHMARKS.md |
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

## Neural engine flags in detail

### `--neural-engine` — move the DiT matmuls to the ANE

With the flag, the four matrix multiplies of every DiT block (qkv,
attention output, MLP gate/up+silu, down) run on the Apple Neural
Engine through Core ML models generated at runtime; everything else
(attention, AdaLN modulation, norms, RoPE, gates, the Euler update,
VAE, text encoder) stays on the GPU. The models are cached under
`$HOME/Library/Caches/h3-image/neural-engine` (or `H3I_ANE=DIR`): the
first run at a given row count compiles them (tens of seconds), later
runs reuse the cache.

Matmuls run in FP16 with power-of-two divisors. If a product overflows
FP16 the affected op is redone on the GPU with the divisor raised (or
moved to the GPU for good); this is automatic and reported in the
`--profile` line. Without the flag, everything runs on the GPU.

```
./h3-image -m ~/models/MiniMax-H3-Image-GGUF \
    -p "a red fox sitting in autumn grass" \
    -W 1024 -H 1024 --min-area 1048576 \
    --neural-engine -o fox_ne.png
```

The summary line then reads, e.g.:

```
h3-image: Neural Engine 38.0 s in predictions, GPU phases 5.2 s;
  0 overflowing operations redone on the GPU, 0 divisors raised, ...
```

### `--neural-split N` — split each matmul between the two engines

`N` (0..99) is the percent of each matmul's rows computed on the ANE:
rows `[0,k)` go to the ANE (k = N% rounded to a 64-row multiple), rows
`[k,seq)` go to the GPU concurrently — the GPU half is committed before
the ANE prediction so the engines overlap, and joined at the block's
WAIT point before the two halves are combined. Using the flag turns the
NE path on by itself; `--neural-engine` does not need to be passed too.

- `N=0`: no split (all rows on the ANE when the NE path is on).
- Outside 0..99: usage error, exit 2.
- Runs stay deterministic per seed, and the overflow fallback still
  guards every ANE matmul.

The split pays off on devices whose ANE is relatively stronger than
their GPU (M1, M3, ...). On an M4 Max the GPU-only path is faster at
bench sizes, so treat N as a per-device tuning knob, not a default:

```
# 25% of every matmul on the ANE, 75% on the GPU, overlapping
./h3-image -m ~/models/MiniMax-H3-Image-GGUF --neural-split 25 \
    -p "a red fox sitting in autumn grass" \
    -W 512 -H 512 --min-area 262144 -o fox_split25.png

# the same thing written explicitly (identical output)
./h3-image -m ~/models/MiniMax-H3-Image-GGUF \
    --neural-engine --neural-split 25 ... 
```

The profile line reports the active split:

```
h3-image: Neural Engine 11.0 s in predictions, GPU phases 2.2 s; ...
h3-image: Neural Engine split: 25% of rows on the ANE (128 of 263 rows)
```

### `--neural-split auto` — probe at startup, adapt during the run

`auto` starts from 25% of the rows on the ANE (rounded to a 64-row
multiple), measures the two engines' times per step, and at each step
boundary moves the ANE row count toward whichever engine was less
loaded (bounded: at most three switches per run, 1.5x hysteresis so
timing noise cannot oscillate). The settled row count is cached in
`<H3I_ANE>/auto-<device>-r<seq>.rows`, so later runs on the same
device and shape warm-start from it instead of re-adapting. Each
switch and the settled split are logged, and the profile line carries
an `(auto)` marker.

Caveat: auto mode is **not byte-deterministic across runs** — the split
follows measured timings, and step 0 runs before the first adaptation,
so a cold run can differ from a warm one. For reproducible images (and
for the test gates) use an explicit N; auto is for picking the best N
on a new device. On the M4 Max at 512² it converged to 24% in one
switch, matching `bench_split`'s recommendation.

### Which combination does what

| flags | result |
|-------|--------|
| (neither) | GPU only — the default |
| `--neural-engine` | NE path, all matmul rows on the ANE |
| `--neural-split N` (N>0) | NE path with N% of rows split; implies `--neural-engine` |
| `--neural-engine --neural-split N` | same as the row above |
| `--neural-split 0` | no split; the engine flag decides NE vs GPU |
| invalid N | usage error, exit 2 |

### Picking N for your machine

`tools/bench_split` sweeps 25/50/75% on the local device, charging the
GPU side for the boundary copies a real split pays, and prints the
recommended fraction:

```
make tools
./build/bench_split 4096     # 1024²-scale rows
./build/bench_split 16384    # 2048²-scale rows
```

Pass the recommended N to `--neural-split`. Measured tables and the
verification numbers live in [Benchmarks](BENCHMARKS.md).
# Benchmarks

[README](../README.md) covers setup and quick start; this page documents the
benchmark tools, the per-device results table and how to add a device.

## Tools

- `make bench` (or `tools/bench.sh WxH RUNS [opts]`) runs back-to-back
  generations with `--profile`, timing each with `/usr/bin/time -l`. Per-run
  PNGs, logs, time reports and a summary line land in
  `outputs/bench-WxH-<stamp>/` (gitignored). Defaults are `1024x1024 2`
  via `BENCH_ARGS`; `H3I_BENCH_MODEL`, `H3I_BENCH_PROMPT`, `H3I_BENCH_OUT`
  and `H3I_BENCH_COOLDOWN` override the model dir, prompt, output dir and
  the pause between runs.
- `make tools && ./build/bench_gpu [seq]` reports random-data microbench
  numbers: DiT QKV/MLP BF16 matmuls, attention at 1x/4x token counts and
  Q4_K→BF16 decode speed.
- `tools/bench_report.sh [WxH]` runs the standard battery on whatever
  machine it is on — one GPU generation, one Neural Engine generation
  (see [CLI reference](CLI.md) for `--neural-engine`) and the microbench,
  each skipped independently when its inputs are missing — and prints a
  Markdown row for the table below so every device is measured the same
  way.

To benchmark a new device (M1, M3, M3 Max, ...): clone, `make`,
`tools/download.sh gguf` (or point `H3I_BENCH_MODEL` at an existing
weights dir), then run `tools/bench_report.sh [WxH]`. Paste the printed
row into the table and commit.

## Results per device

| Date       | Device                                 | 1024² GPU        | 1024² NE | QKV / MLP / SDPA@4k    | Q4_K decode |
|------------|----------------------------------------|------------------|----------|------------------------|-------------|
| 2026-12-11 | Apple M4 Max, 64 GiB, macOS 27.2.1     | 28.2 s (1.90 GiB) | 49.5 s  | 14.31 / 14.23 / 13.76 TFLOP/s | 68.6 GB/s |

Rows are single-run wall times from `tools/bench_report.sh`. On this
machine the GPU path wins at 1024² with a short prompt; the Neural
Engine's advantage (SPEC's 4.6 vs 8.5 min) shows at 2048² with the
official BF16 weights and long prompts. The crossover is device-dependent
— NE throughput differs per chip — so fill the table from each machine.

## Row-split ANE+GPU experiment

Question: could a single matmul run partly on the ANE and partly on the
GPU at the same time, stacking the two engines' throughput? Measured with
`make tools && ./build/bench_split ROWS` on the DiT qkv shape
[rows,5376]×[5376,21504], M4 Max, single-shot timings best of three.
The tool sweeps the ANE row fraction and charges the GPU side for the
boundary copies a real pipeline split pays (input slice uploaded, output
slice read back and memcpy'd into the shared buffer suffix):

rows = 4096 (1024²), GPU full 65.0 ms:

| ANE frac | ANE ms | GPU ms (with copies) | concurrent ms | vs GPU full |
|----------|--------|----------------------|---------------|-------------|
| 25%      | 30.9   | 53.4                 | 53.6          | 1.21×       |
| 50%      | 59.5   | 36.0                 | 58.2          | 1.12×       |
| 75%      | 90.0   | 18.0                 | 86.0          | 0.76×       |

rows = 16384 (2048²), GPU full 259.1 ms:

| ANE frac | ANE ms | GPU ms (with copies) | concurrent ms | vs GPU full |
|----------|--------|----------------------|---------------|-------------|
| 25%      | 115.0  | 241.1                | 212.1         | 1.22×       |
| 50%      | 212.7  | 141.6                | 226.1         | 1.15×       |
| 75%      | 343.2  | 71.1                 | 322.6         | 0.80×       |

Findings:

- The concurrency is real: at 50/50 the concurrent wall equals the
  slower half (overlap factor 0.91–0.99), so the two engines truly run
  in parallel with no bandwidth serialization.
- On this M4 Max the best split is ~25% ANE / 75% GPU: the ANE slice
  hides completely under the GPU side, giving ~1.2× on the matmul at
  both scales. Pushing more rows to the ANE (50%) starts to cost; 75%
  ANE is worse than GPU-only.
- The optimum is device-dependent — on M1/M3 the ANE is relatively
  stronger, so the best fraction there will differ. Run `bench_split`
  on each device to pick its number; the tool prints the recommendation.

Status: implemented and wired in as `--neural-split N` (percent of rows
on the ANE; default 0 = the old behaviour exactly). Using the flag turns
the NE path on by itself — the split only exists inside that path, so
`--neural-engine` is not needed alongside it. Per op, the GPU
suffix is encoded and committed ahead of the ANE prediction so the two
engines overlap, then joined at the §5.6 WAIT before the suffix is read
back into the BF16 output buffer; the ANE keeps the row prefix.

Verified on the M4 Max (512² fox seed 7, GGUF weights): split runs are
deterministic across processes, produce 0 overflow redos, and land at
28.86 dB against the GPU-only run where pure NE lands at 28.41 dB — at
or above the NE noise floor, as expected with fewer ANE rows. The A13
gate (official weights, NE only) is unchanged at 31.96 dB and the full
test gate passes. Wall time at 512² GGUF: GPU 12 s, NE 28 s, split-25
25 s — on this machine the GPU still wins outright; the tag exists for
devices whose ANE:GPU ratio favours the split (M1, M3), tuned per
device with `bench_split`.

`--neural-split auto` (probe + runtime adaptation, cached per device
and shape) converged to 24% of rows on the ANE in a single switch at
512² fox seed 7 — the same neighbourhood `bench_split` recommends —
and its output lands at 31.78 dB against the GPU-only run (fewer ANE
rows, less FP16 noise). Auto is not byte-deterministic across runs by
design; the gates keep using explicit N. See docs/CLI.md.
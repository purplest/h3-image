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
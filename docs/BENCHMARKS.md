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
[rows,5376]×[5376,21504], M4 Max, single-shot timings best of three:

| rows | ANE full | GPU full | ANE half | GPU half | concurrent wall | overlap | implied hybrid vs GPU full |
|------|----------|----------|----------|----------|-----------------|---------|----------------------------|
| 4096 (1024²)  | 109.1 ms | 74.5 ms  | 60.4 ms  | 43.4 ms  | 55.1 ms         | 0.91    | 1.23× (1.81× vs ANE full)  |
| 16384 (2048²) | 488.7 ms | 268.9 ms | 230.9 ms | 139.1 ms | 228.6 ms        | 0.99    | 1.16× (2.12× vs ANE full)  |

"Overlap" is concurrent wall divided by the slower half-engine time:
~1.0 means the two engines truly run in parallel (no bandwidth
serialization), which is what the 0.91/0.99 factors show. "Implied
hybrid" is max(ANE half, GPU half) — what a 50/50 row-split would cost
for the full row count, against each single-engine time.

Reading: the concurrency is real, but the hybrid's margin over the GPU
path alone is modest (1.16–1.23× on the matmul, before a tuned split
would shift rows toward the faster engine), and it only applies to the
matmuls — end-to-end gain is bounded by their share of block time
(Amdahl), while integration would add a per-split-size model compile,
an extra two-engine sync per matmul in the §5.6 schedule and split
management. Verdict: not worth integrating now; the `--neural-engine`
switch stays as it is. Revisit if matmuls ever approach ~100% of block
time at the target resolutions.
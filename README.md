# h3-image

[![CI](https://github.com/purplest/h3-image/actions/workflows/ci.yml/badge.svg)](https://github.com/purplest/h3-image/actions/workflows/ci.yml)

MiniMax-H3-Image inference on Apple Silicon: a from-scratch C / Objective-C /
Metal / CoreML implementation of the H3-Image text-to-image and image-editing
models. No Python, no runtime dependencies beyond the macOS system frameworks.

- Text-to-image and editing, with up to 16 reference images.
- Canvas sizes 16..16384 per side (`-W`/`-H`), generation area capped at
  4096² pixels; reference images are auto-resized per path (VAE and vision
  towers take different sizes).
- GPU execution through Metal and MetalPerformanceShaders, with optional
  Metal 4 TensorOps int8/BF16 matrix paths on newer Apple GPUs.
- Optional Neural Engine path (`--neural-engine`): the DiT's four FP16 matrix
  products run on the ANE through Core ML models generated at runtime, with
  per-operation overflow fallback to the GPU and a runtime profile line.
- Weights load from the official safetensors shards or from GGUF quantized
  sets, streamed layer-by-layer or resident in memory (`--weights`).
- The GPU path is deterministic per seed.

## Requirements

- Apple Silicon Mac running macOS (Metal 4 TensorOps paths need a newer OS).
- Xcode command line tools (clang) and GNU make.
- Model weights, fetched with `tools/download.sh` from ModelScope
  (`MiniMax/MiniMax-H3-Image`); the GGUF set is ~24 GiB, the official shards
  considerably more. Weights are never part of this repository.

## Build

```
make             # ./h3-image + build/h3i_shaders.metal
make lib         # library and shaders only
make test        # full gate: every unit test, then the CLI suite
make test-quick  # quick suite (layout, weights, stream, gpu ops, handoff, ane)
make check-images# recorded image goldens under outputs/check-images
make tools       # build/psnr, build/bench_gpu, build/inspect
```

## Using it

1. **Fetch the weights.** `tools/download.sh gguf` pulls the quantized
   inference set (~24 GiB) into `~/models/MiniMax-H3-Image-GGUF`; the
   `official-small` / `official-transformer` / `official-text-encoder` /
   `official-edit` stages pull the full safetensors set into
   `~/models/MiniMax-H3-Image`. Both layouts work with `-m`.
2. **Build.** `make` produces `./h3-image` plus the compiled shader bundle.
3. **Generate.**

   ```
   ./h3-image -m ~/models/MiniMax-H3-Image-GGUF \
       -p "a red fox sitting in autumn grass" -o fox.png
   ```

4. **Edit.** Give a reference image (`-i`, up to 16) plus an instruction
   prompt:

   ```
   ./h3-image -m ~/models/MiniMax-H3-Image \
       -i examples/reference1.png \
       --prompt-file examples/revised_prompt.edit.txt \
       -W 1024 -H 1024 --min-area 1048576 -o out.png
   ```

5. **Knobs.** `-W`/`-H` and `--min-area` set the canvas; `-s` fixes the
   seed (the GPU path is deterministic per seed); `--weights
   resident|stream` trades memory against SSD traffic; `--neural-engine`
   moves the DiT matrix multiplies onto the ANE; `--show` displays the
   result in the terminal; `--profile` prints a timing summary; `--info`
   prints device information. `-m DIR` accepts either weight layout and
   `--diffusion-model`, `--text-encoder`, `--vae`, `--tokenizer` override
   single components. `./h3-image -h` lists everything.

## Benchmarks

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

To benchmark a new device (M1, M3, M3 Max, ...): clone, `make`,
`tools/download.sh gguf` (or point `H3I_BENCH_MODEL` at an existing
weights dir), then run `tools/bench_report.sh [WxH]`. It runs one GPU
generation, one Neural Engine generation and the microbench, then prints
a row for the table below — paste it in and commit.

### Results per device

| Date       | Device                                 | 1024² GPU        | 1024² NE | QKV / MLP / SDPA@4k    | Q4_K decode |
|------------|----------------------------------------|------------------|----------|------------------------|-------------|
| 2026-12-11 | Apple M4 Max, 64 GiB, macOS 27.2.1     | 28.2 s (1.90 GiB) | 49.5 s  | 14.31 / 14.23 / 13.76 TFLOP/s | 68.6 GB/s |

Rows are single-run wall times from `tools/bench_report.sh`. On this
machine the GPU path wins at 1024² with a short prompt; the Neural
Engine's advantage (SPEC's 4.6 vs 8.5 min) shows at 2048² with the
official BF16 weights and long prompts.

## Repository layout

| Path        | Contents                                              |
|-------------|-------------------------------------------------------|
| `src/app`   | CLI, argument handling, generation pipeline            |
| `src/gpu`   | Metal runtime, MPS graphs, shader sources               |
| `src/model` | DiT denoiser, VAE, Qwen3-VL text encoder, vision tower |
| `src/ane`   | Core ML `.mlpackage` writer and Neural Engine runner   |
| `src/weights` | GGUF / safetensors parsing and the weight streamer   |
| `src/io`    | tokenizer, image I/O, terminal presentation             |
| `tests/`    | unit tests, CLI suite, image and Neural Engine gates    |
| `tools/`    | weight downloader, PSNR, GPU benchmark, weight inspector |

## Third-party code

The GPU runtime is derived from h3.c (MIT, Salvatore Sanfilippo) and parts of
the Metal shader design are adapted from ccv (BSD-3-Clause); both notices are
kept in `THIRD_PARTY_NOTICES.md`. Model weights come from MiniMax and are
distributed under their own terms.

## License

MIT — see [LICENSE](LICENSE).
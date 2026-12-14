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
  per-operation overflow fallback to the GPU and a runtime profile line;
  `--neural-split N` additionally runs N% of each matmul's rows on the ANE
  and the rest concurrently on the GPU.
- Weights load from the official safetensors shards or from GGUF quantized
  sets, streamed layer-by-layer or resident in memory (`--weights`).
- The GPU path is deterministic per seed.
- A native macOS app (`app/`, Swift) for end users: in-app weights
  download, drag-and-drop editing, gallery — `make app`; the engine stays
  a pure C/ObjC/Metal library for developers (see below).

## Two ways to use it

**Users — the macOS app.** `app/` is a native SwiftUI client: in-app
weights download, drag-and-drop image editing, a gallery, and no terminal
or build flags to touch.

```
make app         # → build/H3Image.app
```

(Signed, notarized releases land with the distribution phase; until then
build it yourself — the built app runs standalone.)

**Developers — the engine.** The `h3-image` CLI (below), or link
`libh3image.a` into your own C / Objective-C / Swift program. The engine
is pure C / ObjC / Metal with no Swift anywhere in its build graph; its
public integration surface is `src/app/api.h` — see
[docs/INTEGRATION.md](docs/INTEGRATION.md). The macOS app is a separate
Swift client that consumes exactly that facade and nothing else.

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
make app         # build/H3Image.app (the macOS client)
make headers     # stage the public integration headers into build/include
make test        # full gate: every unit test, then the CLI suite
make test-quick  # quick suite (layout, weights, stream, gpu ops, handoff, ane)
make check-images# recorded image goldens under outputs/check-images
make tools       # build/psnr, build/bench_gpu, build/inspect
```

## Using the CLI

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
   result in the terminal; `--profile` prints a timing summary;
   `--neural-split N` splits each matmul's rows between the ANE and the
   GPU and turns the NE path on by itself — no `--neural-engine` needed
   (see [docs/BENCHMARKS.md](docs/BENCHMARKS.md)); `--info`
   prints device information. `-m DIR` accepts either weight layout and
   `--diffusion-model`, `--text-encoder`, `--vae`, `--tokenizer` override
   single components. `./h3-image -h` lists everything.

## Neural Engine: the ANE + GPU hybrid

The DiT's matrix multiplies can run on the Apple Neural Engine instead of,
or alongside, the GPU:

- `--neural-engine` puts all four per-block matmuls on the ANE (FP16, with
  automatic per-op GPU fallback on overflow); the rest of the pipeline
  stays on the GPU. Models are compiled at runtime and cached.
- `--neural-split N` runs N% of each matmul's rows on the ANE and the
  remaining rows concurrently on the GPU; the flag turns the NE path on by
  itself and runs stay deterministic per seed. `--neural-split auto`
  probes at startup and adapts the split during the run (cached per
  device; not byte-deterministic — see docs/CLI.md).
- The best split is device-dependent: on an M4 Max the GPU-only path wins
  at bench sizes, while ANE-favouring chips (M1, M3, ...) gain from the
  split. Measure with `./build/bench_split` and pass the recommended N.

Flag details, examples and the combination matrix are in
[docs/CLI.md](docs/CLI.md); measurements and verification numbers in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Documentation

- [CLI reference](docs/CLI.md) — every flag with its range and default, and
  the environment variables that change behaviour. `./h3-image -h` prints
  the compact form.
- [Integrating the engine](docs/INTEGRATION.md) — the public C API, the
  link contract and a minimal embedding example; the same facade the
  macOS app consumes.
- [Benchmarks](docs/BENCHMARKS.md) — the bench tools, the per-device
  results table and the procedure for adding a machine.

## Repository layout

| Path        | Contents                                              |
|-------------|-------------------------------------------------------|
| `src/app`   | CLI, argument handling, generation pipeline, and the public `h3i_app_*` facade |
| `app`       | macOS SwiftUI client (Swift); links the staged engine library, consumes the public facade only |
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
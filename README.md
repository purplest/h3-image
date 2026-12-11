# h3-image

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

## Usage

```
./h3-image -m ~/models/MiniMax-H3-Image -p "a red fox sitting in autumn grass" -o fox.png
```

Editing (reference image plus an instruction prompt):

```
./h3-image -m ~/models/MiniMax-H3-Image \
    -i examples/reference1.png --prompt-file examples/revised_prompt.edit.txt \
    -W 1024 -H 1024 --min-area 1048576 -o out.png
```

`-m DIR` points at a model directory in either the official safetensors
layout or a GGUF layout; individual components can be overridden with
`--diffusion-model`, `--text-encoder`, `--vae` and `--tokenizer`. Run
`./h3-image -h` for the full flag list and `--info` for device information.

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
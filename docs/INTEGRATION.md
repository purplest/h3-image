# Integrating the engine

[README](../README.md) introduces the project; this page is for developers
who want the pure C / Objective-C / Metal engine — as the CLI, or as a
library inside their own C, Objective-C or Swift program.

The macOS app (`app/`) is a **separate consumer**: a Swift client that
talks to the engine through exactly the public API documented here and
nothing else. The two layers never reach into each other.

## Layers

| Layer | Lives in | Who uses it |
|-------|----------|-------------|
| Engine (C / ObjC / Metal) | `src/` | everyone; builds standalone (`make`, `make lib`) |
| Public C API (the facade) | `src/app/api.h` + the headers it includes | integrators, and the Swift app |
| CLI | `src/app/main.c` → `./h3-image` | terminal users |
| macOS app (SwiftUI) | `app/` | end users; consumes the facade only |

The engine's build graph contains no Swift sources and no references to
`app/`. The app never compiles `src/` directly: it links the library
staged by `make app-lib` (`build/app/`) and imports the public headers
through a bridging header.

## Build the engine

```
make lib        # build/libh3image.a + build/h3i_shaders.metal
make headers    # stage the public headers into build/include/
```

`libh3image.a` is a plain static library. The shader bundle must be
reachable at runtime: set `H3I_SHADERS`, or place `h3i_shaders.metal`
where `h3i_shader_path()` looks (`src/app/paths.h`).

## Link

The Makefile's link contract:

```
cc your.c -I<repo>/src build/libh3image.a \
   -framework Foundation -framework Metal -framework MetalPerformanceShaders \
   -framework MetalPerformanceShadersGraph -framework Accelerate \
   -framework ImageIO -framework CoreGraphics -framework UniformTypeIdentifiers \
   -framework CoreML -licucore -lm
```

After `make headers` you can use `-Ibuild/include` instead of `-I<repo>/src`
for the public-only tree.

## The public API

These headers are the stability contract; everything else under `src/` is
internal and may change:

- `app/api.h` — `h3i_app_create`, `h3i_app_generate`, `h3i_app_free`,
  `h3i_app_validate_weights`; the `h3i_app_config` / `h3i_app_request`
  structs; the engine enum (GPU / ANE / split / split-auto).
- `app/pipeline.h` — `h3i_gen_result` (output pixels + phase timings).
- `app/progress.h` — the progress callback; **returning nonzero cancels
  the run** at the next phase / block / step boundary.
- `app/paths.h`, `h3i.h` — path helpers and device info.

## Minimal example

```c
#include "app/api.h"
#include <stdio.h>
#include <stdlib.h>

int main(void)
{
    h3i_app_config cfg = {0};
    cfg.model_dir = getenv("H3I_MODEL_DIR");  /* weights directory */
    cfg.engine = 3;                           /* split-auto; see api.h */
    char err[512] = {0};
    h3i_app *app = h3i_app_create(&cfg, err, sizeof err);
    if (app == NULL) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }

    h3i_app_request req = {0};
    req.prompt = "a red fox sitting in autumn grass";
    req.width = 1024;
    req.height = 1024;
    req.seed = 7;

    h3i_gen_result result = {0};
    if (!h3i_app_generate(app, &req, &result, err, sizeof err)) {
        fprintf(stderr, "%s\n", err);
        h3i_app_free(app);
        return 1;
    }
    /* result.rgb is [height][width][3] at the requested size */
    h3i_gen_result_free(&result);
    h3i_app_free(app);
    return 0;
}
```

For progress and cancellation, pass `req.progress`: the engine calls it
with a phase name and counters; return nonzero from it to abort. The
macOS app uses exactly this mechanism (its one-popup progress panel and
Cancel button).

## Engine settings

The facade re-applies its engine settings around every `h3i_app_generate`
through the same environment knobs the CLI uses, so a handle always runs
with exactly its configured engine regardless of the host environment:

| Variable | Set when | Meaning |
|----------|----------|---------|
| `H3I_ANE` | engine != GPU | Neural Engine model cache directory |
| `H3I_NEURAL_SPLIT` | split engines | percent of matmul rows on the ANE, or `auto` |
| `H3I_WEIGHTS` | weights_mode != auto | `resident` / `stream` weight loading |

## Swift

Import the C API through a bridging header (`#include "app/api.h"`, as
`app/Resources/Bridging.h` does), or through the staged `module.modulemap`
in `build/app/`. Note that C struct members keep their snake_case names
in Swift (`config.model_dir`, not `modelDir`).

## Not integration points

`src/model/`, `src/gpu/` internals, `tests/` and `tools/` are
implementation details. Integrate through `app/api.h` only.
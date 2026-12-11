/* Public app facade (PLAN-macos-app.md phase 1): one h3i_app handle owns
 * the resolved weight paths, the engine settings and the Metal context, so
 * an embedding app (the macOS GUI) calls h3i_app_generate repeatedly
 * without re-resolving anything or recreating the GPU context.
 *
 * Engine settings are fixed at create time and re-applied around every
 * generate through the same environment plumbing the CLI uses
 * (H3I_ANE / H3I_NEURAL_SPLIT / H3I_WEIGHTS), so a handle always runs
 * with exactly its configured engine regardless of the host process
 * environment. Change settings by creating a new handle.
 *
 * Cancellation: the progress callback returns nonzero to abort; the run
 * stops at the next phase / denoise block / step boundary and
 * h3i_app_generate returns 0 with a "cancelled" error. The text-encoder
 * phase cannot be interrupted mid-call. */
#ifndef H3I_APP_API_H
#define H3I_APP_API_H

#include "app/pipeline.h" /* h3i_gen_request / h3i_gen_result */
#include "app/progress.h" /* h3i_progress (cancelling callback) */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    H3I_APP_ENGINE_GPU = 0,      /* everything on the GPU (default) */
    H3I_APP_ENGINE_ANE,          /* all DiT matmul rows on the ANE */
    H3I_APP_ENGINE_SPLIT,        /* split_percent of rows on the ANE,
                                    the rest concurrently on the GPU */
    H3I_APP_ENGINE_SPLIT_AUTO    /* split probed at startup, adapted at
                                    runtime (not byte-deterministic) */
} h3i_app_engine;

typedef struct {
    const char *model_dir;   /* weights dir (GGUF or safetensors layout);
                                required */
    h3i_app_engine engine;   /* default H3I_APP_ENGINE_GPU */
    int split_percent;       /* H3I_APP_ENGINE_SPLIT only: 0..99 */
    const char *ane_dir;     /* NULL/"" -> $HOME/Library/Caches/h3-image/
                                neural-engine (required by ANE engines) */
    const char *shader_path; /* NULL/"" -> h3i_shader_path() lookup */
    int weights_mode;        /* 0 auto, 1 resident, 2 stream */
} h3i_app_config;

typedef struct h3i_app h3i_app;

typedef struct {
    const char *prompt;
    const char *const *references; /* up to H3I_MAX_REFERENCES paths;
                                      any reference switches to the edit
                                      path */
    size_t reference_count;
    int width, height;             /* requested output size */
    long long min_area;            /* 0 -> H3I_DEFAULT_MIN_AREA */
    uint64_t seed;
    h3i_progress progress;         /* NULL, or return nonzero to cancel */
    void *progress_opaque;
} h3i_app_request;

/* Resolve model_dir, configure the engine and create the Metal context.
 * Returns NULL with `error` filled on failure. */
h3i_app *h3i_app_create(const h3i_app_config *config, char *error,
                        size_t error_size);

/* Cheap weights-folder validation without a GPU context: resolves the
 * directory and checks the required components are present. Returns 1
 * when the folder is usable, 0 with `error` describing what is missing.
 * Used by the app's "pick an existing weights folder" flow. */
int h3i_app_validate_weights(const char *model_dir, char *error,
                             size_t error_size);

/* One generation. result.rgb is [height][width][3] at the REQUESTED size;
 * free it with h3i_gen_result_free. Returns 1 on success, 0 with `error`
 * filled (including cancellation). */
int h3i_app_generate(h3i_app *app, const h3i_app_request *request,
                     h3i_gen_result *result, char *error, size_t error_size);

void h3i_app_free(h3i_app *app);

#ifdef __cplusplus
}
#endif

#endif /* H3I_APP_API_H */
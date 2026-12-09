/* Pipeline orchestration (SPEC §6.2): one h3i_generate call per image,
 * keeping only one heavy component resident at a time (§2.1). */
#ifndef H3I_APP_PIPELINE_H
#define H3I_APP_PIPELINE_H

#include "app/paths.h"
#include "app/progress.h"
#include "gpu/gpu.h"

#include <stddef.h>
#include <stdint.h>

#define H3I_MAX_REFERENCES 16
#define H3I_MAX_TEXT_TOKENS 4096

typedef struct {
    const char *prompt;
    const char *const *references;  /* H3I_MAX_REFERENCES paths */
    size_t reference_count;
    int width, height;              /* requested output size */
    long long min_area;             /* 0 -> H3I_DEFAULT_MIN_AREA */
    uint64_t seed;
    int weight_mode;                /* 0 auto, 1 resident, 2 stream */
    const h3i_paths *paths;         /* resolved component paths */
    h3i_gpu *gpu;                   /* shared context (DiT + VAE) */
    h3i_progress progress;
    void *progress_opaque;
} h3i_gen_request;

typedef struct {
    uint8_t *rgb;                   /* [height][width][3], requested size */
    int width, height;              /* requested */
    int canvas_w, canvas_h;
    size_t text_tokens;
    size_t image_tokens;            /* layout.target_rows */
    size_t reference_tokens;        /* layout.reference_rows */
    int streamed;                   /* DiT big matrices streamed */
    int quantized;                  /* DiT weights stored quantized */
    int neural_engine;
    double seconds_text, seconds_references, seconds_dit, seconds_vae;
    double seconds_total;
} h3i_gen_result;

int h3i_generate(const h3i_gen_request *request, h3i_gen_result *result,
                 char *error, size_t error_size);
void h3i_gen_result_free(h3i_gen_result *result);

#endif /* H3I_APP_PIPELINE_H */
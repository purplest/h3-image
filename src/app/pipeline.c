/* h3i_generate (SPEC §6.2): tokenizer -> Qwen3-VL text encoder -> DiT
 * (six Euler steps) -> VAE decoder -> 8-bit RGB, one heavy component
 * resident at a time (§2.1). The edit path (reference images) lands with
 * the vision tower and VAE encoder (SPEC §4.3-4.4) and is refused here
 * until then. */
#include "app/pipeline.h"

#include "app/clock.h"
#include "app/error.h"
#include "io/host.h"
#include "io/tokenizer.h"
#include "model/dit.h"
#include "model/layout.h"
#include "model/text_encoder.h"
#include "model/vae.h"
#include "weights/gguf.h"
#include "weights/source.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* pdd_config.json: the seven sigmas under "sigmas", or NULL for the
 * built-in released schedule (§3.6). */
static double *pdd_sigmas(const char *path)
{
    if (path == NULL || *path == '\0') {
        return NULL;
    }
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    static char buf[8192];
    size_t n = fread(buf, 1, sizeof buf - 1, file);
    fclose(file);
    buf[n] = '\0';
    const char *key = strstr(buf, "\"sigmas\"");
    if (key == NULL) {
        return NULL;
    }
    const char *p = strchr(key, '[');
    if (p == NULL) {
        return NULL;
    }
    double *sigmas = (double *)malloc(7 * sizeof *sigmas);
    if (sigmas == NULL) {
        return NULL;
    }
    for (int i = 0; i < 7; i++) {
        char *end = NULL;
        while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' ||
               *p == '\t') {
            p++;
        }
        double value = strtod(p, &end);
        if (end == p) {
            free(sigmas);
            return NULL;
        }
        sigmas[i] = value;
        p = end;
    }
    return sigmas;
}

typedef struct {
    h3i_progress callback;
    void *opaque;
} te_progress_box;

static void te_progress(int completed_layers, int total, void *opaque)
{
    te_progress_box *box = (te_progress_box *)opaque;
    if (box->callback != NULL) {
        box->callback("encode prompt", completed_layers, total, box->opaque);
    }
}

static void dump_raw(const char *name, const void *data, size_t bytes)
{
    const char *dump = getenv("H3I_DUMP_DIR");
    if (dump == NULL || *dump == '\0') {
        return;
    }
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", dump, name);
    FILE *file = fopen(path, "wb");
    if (file != NULL) {
        fwrite(data, 1, bytes, file);
        fclose(file);
    }
}

int h3i_generate(const h3i_gen_request *request, h3i_gen_result *result,
                 char *error, size_t error_size)
{
    if (request == NULL || result == NULL || request->prompt == NULL ||
        *request->prompt == '\0' ||
        request->reference_count > H3I_MAX_REFERENCES ||
        (request->reference_count > 0 && request->references == NULL) ||
        request->paths == NULL || request->gpu == NULL) {
        h3i_fail(error, error_size, "invalid generation request");
        return 0;
    }
    if (request->reference_count > 0) {
        h3i_fail(error, error_size,
                 "editing is not implemented yet (vision path pending)");
        return 0;
    }
    memset(result, 0, sizeof *result);
    result->neural_engine =
        getenv("H3I_ANE") != NULL && getenv("H3I_ANE")[0] != '\0';

    /* All stage state lives here so every failure path unwinds through
     * the single cleanup at `done`. */
    h3i_tokenizer *tokenizer = NULL;
    uint32_t *ids = NULL;
    size_t count = 0;
    h3i_text_embedding embedding;
    memset(&embedding, 0, sizeof embedding);
    double *sigmas = NULL;
    h3i_schedule schedule;
    h3i_layout layout;
    memset(&layout, 0, sizeof layout);
    float *latent = NULL;
    float *rows = NULL;
    h3i_source dit_source;
    memset(&dit_source, 0, sizeof dit_source);
    h3i_dit *dit = NULL;
    h3i_source vae_source;
    memset(&vae_source, 0, sizeof vae_source);
    h3i_vae_decoder *decoder = NULL;
    float *pixels = NULL;
    uint8_t *rgb = NULL;
    int ok = 0;
    double total_start = h3i_now();
    double stage_start = total_start;

    h3i_canvas canvas;
    if (!h3i_canvas_resolve(request->width, request->height,
                            request->min_area != 0
                                ? request->min_area
                                : H3I_DEFAULT_MIN_AREA,
                            &canvas, error, error_size)) {
        goto done;
    }
    result->width = request->width;
    result->height = request->height;
    result->canvas_w = canvas.canvas_w;
    result->canvas_h = canvas.canvas_h;
    const int lh = canvas.latent_h;
    const int lw = canvas.latent_w;
    const size_t latent_n = (size_t)H3I_LATENT_CHANNELS * lh * lw;

    /* ---- T1: tokenizer + encode (§2.1) ---- */
    tokenizer =
        h3i_tokenizer_load(request->paths->tokenizer, error, error_size);
    if (tokenizer == NULL) {
        goto done;
    }
    if (!h3i_tokenizer_encode(tokenizer, request->prompt, 1, &ids, &count,
                              error, error_size) ||
        count == 0) {
        if (error != NULL && error_size != 0 && error[0] == '\0') {
            h3i_fail(error, error_size, "cannot encode the prompt");
        }
        goto done;
    }
    if (count > H3I_MAX_TEXT_TOKENS) {
        fprintf(stderr, "h3-image: prompt truncated from %zu to %d tokens\n",
                count, H3I_MAX_TEXT_TOKENS);
        count = H3I_MAX_TEXT_TOKENS;
    }
    result->text_tokens = count;

    /* ---- T2: text encoder (§2.1); TE owns its GPU context ---- */
    char shaders[4096];
    if (h3i_shader_path(shaders, sizeof shaders) == NULL) {
        h3i_fail(error, error_size,
                 "cannot find build/h3i_shaders.metal (run make, or set "
                 "H3I_SHADERS)");
        goto done;
    }
    te_progress_box box = { request->progress, request->progress_opaque };
    if (!h3i_text_encode_bf16(request->paths->text_encoder, shaders, ids,
                              count, te_progress, &box, &embedding,
                              error, error_size)) {
        goto done;
    }
    h3i_tokenizer_free(tokenizer);
    tokenizer = NULL;
    h3i_tokenizer_ids_free(ids);
    ids = NULL;
    dump_raw("text.bf16", embedding.values,
             count * (size_t)H3I_TEXT_HIDDEN_SIZE *
                 sizeof *embedding.values);
    result->seconds_text = h3i_now() - stage_start;

    /* ---- D: schedule, layout, noise, DiT, denoise (§2.1) ---- */
    stage_start = h3i_now();
    sigmas = pdd_sigmas(request->paths->pdd_config);
    if (!h3i_schedule_build(sigmas, &schedule, error, error_size)) {
        goto done;
    }
    if (!h3i_layout_build(count, NULL, 0, NULL, NULL, lh, lw, &layout,
                          error, error_size)) {
        goto done;
    }
    result->image_tokens = layout.target_rows;
    latent = (float *)malloc(latent_n * sizeof *latent);
    rows = (float *)malloc(layout.target_rows * H3I_VIDEO_PATCH *
                           sizeof *rows);
    if (latent == NULL || rows == NULL) {
        h3i_fail(error, error_size, "out of memory preparing the latent");
        goto done;
    }
    h3i_rng rng;
    h3i_rng_seed(&rng, request->seed);
    h3i_rng_fill(&rng, latent, latent_n);
    h3i_patchify(latent, lh, lw, rows);

    if (!h3i_source_add(&dit_source, request->paths->dit, error,
                        error_size)) {
        goto done;
    }
    if (request->paths->dit_heads[0] != '\0' &&
        h3i_source_find(&dit_source, "video_out.weight") == NULL) {
        if (!h3i_source_add(&dit_source, request->paths->dit_heads, error,
                            error_size)) {
            goto done;
        }
    }
    dit = h3i_dit_load(request->gpu, &dit_source, &layout, &schedule,
                       request->progress, request->progress_opaque, error,
                       error_size);
    if (dit == NULL) {
        goto done;
    }
    result->streamed = h3i_dit_streamed(dit);
    for (size_t i = 0; i < dit_source.count; i++) {
        if (dit_source.recs[i].type != H3I_TYPE_BF16 &&
            dit_source.recs[i].type != H3I_TYPE_F32) {
            result->quantized = 1;
            break;
        }
    }
    if (!h3i_dit_denoise(dit, embedding.values, rows, error, error_size)) {
        goto done;
    }
    h3i_dit_free(dit);
    dit = NULL;
    h3i_source_free(&dit_source);
    h3i_unpatchify(rows, lh, lw, latent);
    free(rows);
    rows = NULL;
    h3i_layout_free(&layout);
    dump_raw("latent.f32", latent, latent_n * sizeof *latent);
    result->seconds_dit = h3i_now() - stage_start;
    h3i_text_embedding_free(&embedding);

    /* ---- V: VAE decoder + 8-bit conversion + resize (§2.1) ---- */
    stage_start = h3i_now();
    if (request->progress != NULL) {
        request->progress("decode image", 0, 1, request->progress_opaque);
    }
    if (!h3i_source_add(&vae_source, request->paths->vae, error,
                        error_size)) {
        goto done;
    }
    decoder = h3i_vae_decoder_load(request->gpu, &vae_source,
                                   request->paths->vae_config, error,
                                   error_size);
    if (decoder == NULL) {
        goto done;
    }
    if (!h3i_vae_decoder_decode(decoder, latent, lh, lw, &pixels, error,
                                error_size)) {
        goto done;
    }
    h3i_vae_decoder_free(decoder);
    decoder = NULL;
    h3i_source_free(&vae_source);
    free(latent);
    latent = NULL;

    const size_t canvas_n = (size_t)canvas.canvas_w * canvas.canvas_h;
    rgb = (uint8_t *)malloc(canvas_n * 3);
    if (rgb == NULL) {
        h3i_fail(error, error_size, "out of memory converting the image");
        goto done;
    }
    for (size_t i = 0; i < canvas_n * 3; i++) {
        rgb[i] = h3i_unit_to_u8(pixels[i]);
    }
    free(pixels);
    pixels = NULL;

    if (canvas.canvas_w != request->width || canvas.canvas_h != request->height) {
        uint8_t *resized = NULL;
        if (!h3i_resize_rgb24_high_quality(rgb, 1, canvas.canvas_w,
                                           canvas.canvas_h, request->width,
                                           request->height, &resized)) {
            h3i_fail(error, error_size, "cannot resize %dx%d to %dx%d",
                     canvas.canvas_w, canvas.canvas_h, request->width,
                     request->height);
            goto done;
        }
        free(rgb);
        rgb = resized;
    }
    result->rgb = rgb;
    rgb = NULL;
    result->seconds_vae = h3i_now() - stage_start;
    if (request->progress != NULL) {
        request->progress("decode image", 1, 1, request->progress_opaque);
    }
    ok = 1;

done:
    if (tokenizer != NULL) {
        h3i_tokenizer_free(tokenizer);
    }
    h3i_tokenizer_ids_free(ids);
    h3i_text_embedding_free(&embedding);
    free(sigmas);
    if (dit != NULL) {
        h3i_dit_free(dit);
    }
    h3i_source_free(&dit_source);
    if (decoder != NULL) {
        h3i_vae_decoder_free(decoder);
    }
    h3i_source_free(&vae_source);
    free(latent);
    free(rows);
    free(pixels);
    free(rgb);
    h3i_layout_free(&layout);
    result->seconds_total = h3i_now() - total_start;
    if (!ok) {
        h3i_gen_result_free(result);
    }
    return ok;
}

void h3i_gen_result_free(h3i_gen_result *result)
{
    if (result == NULL) {
        return;
    }
    free(result->rgb);
    memset(result, 0, sizeof *result);
}
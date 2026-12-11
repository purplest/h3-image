/* h3i_generate (SPEC §6.2): tokenizer -> Qwen3-VL text encoder -> DiT
 * (six Euler steps) -> VAE decoder -> 8-bit RGB, one heavy component
 * resident at a time (§2.1). The edit path (reference images) lands with
 * the vision tower and VAE encoder (SPEC §4.3-4.4) and is refused here
 * until then. */
#include "app/pipeline.h"

#include "app/clock.h"
#include "app/error.h"
#include "io/host.h"
#include "io/image.h"
#include "io/tokenizer.h"
#include "model/vision.h"
#include "model/dit.h"
#include "model/layout.h"
#include "model/text_encoder.h"
#include "model/vae.h"
#include "weights/gguf.h"
#include "weights/source.h"

#include <math.h>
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
        /* The text encoder cannot be interrupted mid-call; a cancel
         * request here takes effect at the next checkpoint (DiT load or
         * denoise block), so the return value is deliberately ignored. */
        (void)box->callback("encode prompt", completed_layers, total,
                            box->opaque);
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


/* SPEC §4.4 step 2: bound the short edge into [lo,hi], /32 round-half-even. */
static void bound_short_edge(int w, int h, int lo, int hi, int *ow, int *oh)
{
    int s = w < h ? w : h;
    if (s >= lo && s <= hi) {
        *ow = w;
        *oh = h;
        return;
    }
    double scale = (double)(s < lo ? lo : hi) / (double)s;
    int W = (int)llrint((double)w * scale / 32.0) * 32;
    int H = (int)llrint((double)h * scale / 32.0) * 32;
    if (W < 32) {
        W = 32;
    }
    if (H < 32) {
        H = 32;
    }
    *ow = W;
    *oh = H;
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
    /* Reference images: VAE-size and vision-size copies (SPEC §4.4). */
    uint8_t *vae_rgb[H3I_MAX_REFERENCES] = {0};
    uint8_t *vis_rgb[H3I_MAX_REFERENCES] = {0};
    int vae_w[H3I_MAX_REFERENCES] = {0}, vae_h[H3I_MAX_REFERENCES] = {0};
    int vis_w[H3I_MAX_REFERENCES] = {0}, vis_h[H3I_MAX_REFERENCES] = {0};
    int ref_lh[H3I_MAX_REFERENCES] = {0}, ref_lw[H3I_MAX_REFERENCES] = {0};
    uint16_t *span_emb[H3I_MAX_REFERENCES] = {0};
    uint16_t *span_ds[H3I_MAX_REFERENCES][3] = {{0}};
    uint32_t span_m[H3I_MAX_REFERENCES] = {0};
    float *ref_z[H3I_MAX_REFERENCES] = {0};
    h3i_vision vision;
    memset(&vision, 0, sizeof vision);
    int vision_loaded = 0;
    h3i_vae_encoder *encoder = NULL;
    h3i_source vis_source;
    memset(&vis_source, 0, sizeof vis_source);
    h3i_source enc_source;
    memset(&enc_source, 0, sizeof enc_source);
    uint8_t *tags = NULL;
    uint32_t *positions = NULL;
    h3i_text_vision_span spans[H3I_MAX_REFERENCES];
    memset(spans, 0, sizeof spans);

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

    /* ---- T1: tokenizer; edit path builds the presentation first ---- */
    tokenizer =
        h3i_tokenizer_load(request->paths->tokenizer, error, error_size);
    if (tokenizer == NULL) {
        goto done;
    }
    uint32_t *prompt_ids = NULL;
    size_t prompt_count = 0;
    if (!h3i_tokenizer_encode(tokenizer, request->prompt, 1, &prompt_ids,
                              &prompt_count, error, error_size) ||
        prompt_count == 0) {
        if (error != NULL && error_size != 0 && error[0] == '\0') {
            h3i_fail(error, error_size, "cannot encode the prompt");
        }
        goto done;
    }
    const size_t nrefs = request->reference_count;

    if (nrefs > 0) {
        for (size_t r = 0; r < nrefs; r++) {
            h3i_image img;
            memset(&img, 0, sizeof img);
            if (!h3i_image_read(request->references[r], &img, error,
                                error_size)) {
                goto done;
            }
            if (img.width < 32 || img.height < 32) {
                h3i_fail(error, error_size,
                         "reference %zu is %dx%d (minimum 32px)", r, img.width,
                         img.height);
                h3i_image_free(&img);
                goto done;
            }
            int vw, vh, xw, xh;
            bound_short_edge(img.width, img.height, 1024, 2048, &vw, &vh);
            bound_short_edge(img.width, img.height, 1024, 1024, &xw, &xh);
            if (vw != img.width || vh != img.height) {
                if (!h3i_resize_rgb24_high_quality(img.rgb, 1, img.width,
                                                   img.height, vw, vh,
                                                   &vae_rgb[r])) {
                    h3i_image_free(&img);
                    goto done;
                }
            } else {
                vae_rgb[r] = (uint8_t *)malloc((size_t)img.width *
                                               img.height * 3);
                if (vae_rgb[r] == NULL) {
                    h3i_image_free(&img);
                    goto done;
                }
                memcpy(vae_rgb[r], img.rgb,
                       (size_t)img.width * img.height * 3);
            }
            vae_w[r] = vw;
            vae_h[r] = vh;
            if (xw != img.width || xh != img.height) {
                if (!h3i_resize_rgb24_high_quality(img.rgb, 1, img.width,
                                                   img.height, xw, xh,
                                                   &vis_rgb[r])) {
                    h3i_image_free(&img);
                    goto done;
                }
            } else {
                vis_rgb[r] = (uint8_t *)malloc((size_t)img.width *
                                               img.height * 3);
                if (vis_rgb[r] == NULL) {
                    h3i_image_free(&img);
                    goto done;
                }
                memcpy(vis_rgb[r], img.rgb,
                       (size_t)img.width * img.height * 3);
            }
            vis_w[r] = xw;
            vis_h[r] = xh;
            /* VAE copy crops to /16 with an even latent grid. */
            int w16 = (vw / 16) * 16, h16 = (vh / 16) * 16;
            ref_lh[r] = (h16 / 16) & ~1;
            ref_lw[r] = (w16 / 16) & ~1;
            h3i_image_free(&img);
        }
        if (!h3i_source_add(&vis_source, request->paths->text_encoder, error,
                            error_size)) {
            goto done;
        }
        if (!h3i_vision_load(request->gpu, &vis_source, &vision, error,
                             error_size)) {
            goto done;
        }
        vision_loaded = 1;
        for (size_t r = 0; r < nrefs; r++) {
            h3i_vision_out vout;
            memset(&vout, 0, sizeof vout);
            if (!h3i_vision_encode(&vision, vis_rgb[r], (uint32_t)vis_w[r],
                                   (uint32_t)vis_h[r], &vout, error,
                                   error_size)) {
                goto done;
            }
            span_emb[r] = vout.merged;
            for (int d = 0; d < 3; d++) {
                span_ds[r][d] = vout.deepstack[d];
            }
            span_m[r] = vout.tokens;
            spans[r].start = 0;
            spans[r].tokens = vout.tokens;
            spans[r].embeddings = vout.merged;
            spans[r].deepstack[0] = vout.deepstack[0];
            spans[r].deepstack[1] = vout.deepstack[1];
            spans[r].deepstack[2] = vout.deepstack[2];
        }
        /* Presentation ids: "Picture i: " + vision span per reference, then
         * the prompt (SPEC §4.4). Sized exactly: each reference contributes
         * at most 63 prefix tokens (prefix[64] chars, one token per char at
         * most), vision_start, span_m[r] image pads and vision_end. */
        size_t span_total = 0;
        for (size_t r = 0; r < nrefs; r++) {
            span_total += span_m[r];
        }
        size_t cap = prompt_count + nrefs * 66 + span_total;
        ids = (uint32_t *)malloc(cap * sizeof *ids);
        tags = (uint8_t *)malloc(cap);
        uint32_t *pt = (uint32_t *)malloc(cap * sizeof *pt);
        uint32_t *ph = (uint32_t *)malloc(cap * sizeof *ph);
        uint32_t *pw = (uint32_t *)malloc(cap * sizeof *pw);
        positions = NULL;
        if (ids == NULL || tags == NULL || pt == NULL || ph == NULL ||
            pw == NULL) {
            h3i_fail(error, error_size, "out of memory building presentation");
            goto done;
        }
        size_t n = 0;
        uint32_t next = 0;
        for (size_t r = 0; r < nrefs; r++) {
            char prefix[64];
            snprintf(prefix, sizeof prefix, "Picture %zu: ", r + 1);
            uint32_t *pids = NULL;
            size_t pc = 0;
            if (!h3i_tokenizer_encode(tokenizer, prefix, 0, &pids, &pc, error,
                                      error_size) ||
                pc == 0) {
                goto done;
            }
            for (size_t k = 0; k < pc; k++) {
                ids[n + k] = pids[k];
                tags[n + k] = 1;
                pt[n + k] = next;
                ph[n + k] = next;
                pw[n + k] = next;
                next++;
            }
            h3i_tokenizer_ids_free(pids);
            n += pc;
            ids[n] = 151652; /* <|vision_start|> */
            tags[n] = 0;
            pt[n] = next;
            ph[n] = next;
            pw[n] = next;
            next++;
            n++;
            /* SPEC §4.4: the span starts at the first <|image_pad|> row and
             * those rows carry the (base, base+r, base+c) mRoPE positions
             * in merge order (span_m[r] == (grid_h/2)*(grid_w/2)). */
            spans[r].start = n;
            const size_t pad_start = n;
            uint32_t base = next;
            uint32_t gh = vis_h[r] / 16, gw = vis_w[r] / 16;
            uint32_t mr = gh / 2, mc = gw / 2;
            for (uint32_t k = 0; k < span_m[r]; k++) {
                ids[pad_start + k] = 151655; /* <|image_pad|> */
                tags[pad_start + k] = 0;
                uint32_t rr = k / mc, cc = k % mc;
                pt[pad_start + k] = base;
                ph[pad_start + k] = base + rr;
                pw[pad_start + k] = base + cc;
            }
            n += span_m[r];
            next = base + (mr > mc ? mr : mc);
            ids[n] = 151653; /* <|vision_end|> */
            tags[n] = 0;
            pt[n] = next;
            ph[n] = next;
            pw[n] = next;
            next++;
            n++;
        }
        for (size_t k = 0; k < prompt_count; k++) {
            ids[n + k] = prompt_ids[k];
            tags[n + k] = 1;
            pt[n + k] = next;
            ph[n + k] = next;
            pw[n + k] = next;
            next++;
        }
        n += prompt_count;
        count = n;
        positions = (uint32_t *)malloc(3 * count * sizeof *positions);
        if (positions == NULL) {
            h3i_fail(error, error_size, "out of memory");
            goto done;
        }
        for (size_t i = 0; i < count; i++) {
            positions[i] = pt[i];
            positions[count + i] = ph[i];
            positions[2 * count + i] = pw[i];
        }
        free(pt);
        free(ph);
        free(pw);
        pt = ph = pw = NULL;
        h3i_tokenizer_ids_free(prompt_ids);
        prompt_ids = NULL;
    }
    if (prompt_ids != NULL && count == 0) {
        count = prompt_count;
        ids = prompt_ids;
        prompt_ids = NULL;
        if (count > H3I_MAX_TEXT_TOKENS) {
            count = H3I_MAX_TEXT_TOKENS;
        }
    }
    if (count == 0) {
        h3i_fail(error, error_size, "empty presentation");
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
    if (nrefs > 0) {
        if (!h3i_text_encode_multimodal_bf16(
                request->paths->text_encoder, shaders, ids, count, spans,
                nrefs, positions, tags, te_progress, &box, &embedding, error,
                error_size)) {
            goto done;
        }
    } else if (!h3i_text_encode_bf16(request->paths->text_encoder, shaders,
                                     ids, count, te_progress, &box, &embedding,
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
    if (!h3i_layout_build(count, tags, (int)nrefs, ref_lh, ref_lw, lh, lw,
                          &layout, error, error_size)) {
        goto done;
    }
    result->image_tokens = layout.target_rows;
    result->reference_tokens = layout.reference_rows;
    latent = (float *)malloc(latent_n * sizeof *latent);
    size_t total_rows = layout.reference_rows + layout.target_rows;
    rows = (float *)malloc(total_rows * H3I_VIDEO_PATCH * sizeof *rows);
    if (latent == NULL || rows == NULL) {
        h3i_fail(error, error_size, "out of memory preparing the latent");
        goto done;
    }
    h3i_rng rng;
    h3i_rng_seed(&rng, request->seed);
    if (nrefs > 0) {
        /* Posterior noise per reference, in order (SPEC §4.4 RNG order). */
        float ref_mean[24], ref_std[24];
        if (!h3i_source_add(&enc_source, request->paths->vae, error,
                            error_size)) {
            goto done;
        }
        if (!h3i_gpu_begin(request->gpu)) {
            h3i_fail(error, error_size, "begin encoder: %s",
                     h3i_gpu_error(request->gpu));
            goto done;
        }
        if (!h3i_vae_encoder_load(request->gpu, &enc_source, &encoder, error,
                                  error_size)) {
            goto done;
        }
        if (!h3i_gpu_submit(request->gpu)) {
            h3i_fail(error, error_size, "submit encoder: %s",
                     h3i_gpu_error(request->gpu));
            goto done;
        }
        if (!h3i_vae_config_load(request->paths->vae_config, ref_mean,
                                 ref_std, error, error_size)) {
            goto done;
        }
        for (size_t r = 0; r < nrefs; r++) {
            int w16 = (vae_w[r] / 16) * 16, h16 = (vae_h[r] / 16) * 16;
            int lh_e = ref_lh[r], lw_e = ref_lw[r];
            float *moments =
                (float *)calloc((size_t)48 * (h16 / 16) * (w16 / 16), 4);
            float *noise =
                (float *)malloc((size_t)24 * (h16 / 16) * (w16 / 16) * 4);
            float *z = (float *)malloc((size_t)24 * lh_e * lw_e * 4);
            if (moments == NULL || noise == NULL || z == NULL) {
                free(moments);
                free(noise);
                free(z);
                h3i_fail(error, error_size, "out of memory");
                goto done;
            }
            ok = h3i_vae_encoder_encode(encoder, vae_rgb[r], (uint32_t)w16,
                                        (uint32_t)h16, moments, error,
                                        error_size);
            if (!ok) {
                free(moments);
                free(noise);
                free(z);
                goto done;
            }
            h3i_rng_fill(&rng, noise, (size_t)24 * (h16 / 16) * (w16 / 16));
            for (int c = 0; c < 24; c++) {
                for (int y = 0; y < lh_e; y++) {
                    for (int x = 0; x < lw_e; x++) {
                        float m =
                            moments[(size_t)c * (h16 / 16) * (w16 / 16) +
                                    y * (w16 / 16) + x];
                        float lv =
                            moments[(size_t)(24 + c) * (h16 / 16) *
                                        (w16 / 16) +
                                    y * (w16 / 16) + x];
                        lv = lv < -30.0f ? -30.0f : (lv > 20.0f ? 20.0f : lv);
                        float nz =
                            noise[(size_t)c * (h16 / 16) * (w16 / 16) +
                                  y * (w16 / 16) + x];
                        float sample = h3i_round_f16(
                            m + expf(0.5f * lv) * nz);
                        z[(size_t)c * lh_e * lw_e + y * lw_e + x] =
                            (sample - ref_mean[c]) / ref_std[c];
                    }
                }
            }
            free(moments);
            free(noise);
            /* Reference rows: x = 0.999*z + 0.001*noise after target noise. */
            ref_z[r] = z;
            z = NULL;
        }
    }
    h3i_rng_fill(&rng, latent, latent_n);
    h3i_patchify(latent, lh, lw, rows + (nrefs > 0 ? layout.reference_rows
                                                  : 0) *
                                             H3I_VIDEO_PATCH);
    if (nrefs > 0) {
        size_t row_off = 0;
        for (size_t r = 0; r < nrefs; r++) {
            size_t rn = (size_t)(ref_lh[r] / 2) * (ref_lw[r] / 2);
            float *rn_noise =
                (float *)malloc((size_t)24 * ref_lh[r] * ref_lw[r] * 4);
            if (rn_noise == NULL) {
                h3i_fail(error, error_size, "out of memory");
                goto done;
            }
            h3i_rng_fill(&rng, rn_noise,
                         (size_t)24 * ref_lh[r] * ref_lw[r]);
            float kept = 0.999f;
            float rest = 1.0f - kept;
            for (size_t i = 0; i < (size_t)24 * ref_lh[r] * ref_lw[r]; i++) {
                float x = kept * ref_z[r][i] + rest * rn_noise[i];
                ref_z[r][i] = x;
            }
            free(rn_noise);
            h3i_patchify(ref_z[r], ref_lh[r], ref_lw[r],
                         rows + row_off * H3I_VIDEO_PATCH);
            row_off += rn;
        }
    }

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
    /* The packed sequence is [text | reference rows | target rows]; the
     * denoised target lives at reference_rows * H3I_VIDEO_PATCH, so decode
     * from there — reading rows[0] would decode the (untouched) reference
     * latents and hand back a copy of the reference image. */
    h3i_unpatchify(rows + (nrefs > 0 ? layout.reference_rows : 0) *
                                            H3I_VIDEO_PATCH,
                   lh, lw, latent);
    free(rows);
    rows = NULL;
    h3i_layout_free(&layout);
    dump_raw("latent.f32", latent, latent_n * sizeof *latent);
    result->seconds_dit = h3i_now() - stage_start;
    h3i_text_embedding_free(&embedding);

    /* ---- V: VAE decoder + 8-bit conversion + resize (§2.1) ---- */
    stage_start = h3i_now();
    if (request->progress != NULL &&
        request->progress("decode image", 0, 1,
                          request->progress_opaque) != 0) {
        h3i_fail(error, error_size, "cancelled");
        goto done;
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
    h3i_source_free(&vis_source);
    h3i_source_free(&enc_source);
    if (encoder != NULL) {
        h3i_vae_encoder_free(encoder);
    }
    if (vision_loaded) {
        h3i_vision_free(&vision);
    }
    for (size_t r = 0; r < H3I_MAX_REFERENCES; r++) {
        free(vae_rgb[r]);
        free(vis_rgb[r]);
        free(span_emb[r]);
        for (int d = 0; d < 3; d++) {
            free(span_ds[r][d]);
        }
        free(ref_z[r]);
    }
    free(tags);
    free(positions);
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
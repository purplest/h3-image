/* VAE decoder — 2D ViT (SPEC §4.5). All F32; host math separately rounded.
 * Per tile: un-normalize latent cells → post_quant_conv → x_embedder →
 * [image rows | 4 registers | zero row] → 24 blocks (RMSNorm, grouped QKV +
 * weightless q/k RMS + 2D RoPE, SDPA scale 1/8, per-channel scale1/scale2
 * residuals, SwiGLU FFN) → LayerNorm → proj_out 768 → 16×16 RGB patches.
 * Tiles stitch in normalized pixel space (raw above/left neighbours), then
 * ImageNet un-normalize. */
#include "model/vae.h"

#include "app/error.h"
#include "io/host.h"
#include "model/layout.h"
#include "weights/gguf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#define V_HIDDEN 1024
#define V_LAYERS 24
#define V_HEADS 16
#define V_HEAD_DIM 64
#define V_FFN 4096
#define V_REGISTERS 4
#define V_OUT_PATCH 768
#define V_EPS 1e-5f
#define V_MAX_CELLS 16                 /* 256 px tile / 16 */
#define V_MAX_N (V_MAX_CELLS * V_MAX_CELLS)
#define V_MAX_SEQ (V_MAX_N + V_REGISTERS + 1)

static const float default_mean[H3I_VAE_LATENT_CHANNELS] = {
    0.858090341091156f, -0.9606591463088989f, 1.0661640167236328f,
    -0.5090325474739075f, -0.2727581858634949f, -1.3675414323806763f,
    -0.2553254961967468f, -0.26907554268836975f, -0.5376840829849243f,
    -0.0464097298681736f, 0.6657370328903198f, 0.19690127670764923f,
    -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f,
    0.25928452610969543f, -0.30133944749832153f, 0.211341992020607f,
    -1.1206848621368408f, 0.3581933379173279f, -0.04225143790245056f,
    0.2604829967021942f, 0.22864092886447906f, 0.7056031823158264f,
};

static const float default_std[H3I_VAE_LATENT_CHANNELS] = {
    1.2223774194717407f, 1.2767263650894165f, 1.6831774711608887f,
    1.7549455165863037f, 1.5636216402053833f, 2.194143533706665f,
    0.9653137922286987f, 1.0569885969161987f, 0.841948926448822f,
    0.7729952931404114f, 1.8955937623977661f, 0.946841835975647f,
    0.7996809482574463f, 0.44988900423049927f, 0.7197399735450745f,
    0.6936293244361877f, 2.961095094680786f, 2.7694199085235596f,
    3.0496184825897217f, 2.1088054180145264f, 3.276226282119751f,
    3.1627357006073f, 2.2816812992095947f, 2.6127843856811523f,
};

static const float img_mean[3] = {0.485f, 0.456f, 0.406f};
static const float img_std[3] = {0.229f, 0.224f, 0.225f};

/* ---- config (focused JSON array extraction) ---- */

static int parse_array24(const char *json, const char *key, float *out,
                         char *error, size_t error_size) {
    char needle[64];
    snprintf(needle, sizeof needle, "\"%s\"", key);
    const char *p = strstr(json, needle);
    if (!p) {
        h3i_fail(error, error_size, "vae config is missing %s", key);
        return 0;
    }
    p = strchr(p + strlen(needle), '[');
    if (!p) {
        h3i_fail(error, error_size, "vae config %s is not an array", key);
        return 0;
    }
    p++;
    for (int i = 0; i < H3I_VAE_LATENT_CHANNELS; i++) {
        char *end = NULL;
        double v = strtod(p, &end);
        if (end == p || !isfinite(v)) {
            h3i_fail(error, error_size, "vae config %s has an invalid number",
                     key);
            return 0;
        }
        out[i] = (float)v;
        p = end;
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
        if (i < H3I_VAE_LATENT_CHANNELS - 1) {
            if (*p != ',') {
                h3i_fail(error, error_size, "vae config %s needs 24 values",
                         key);
                return 0;
            }
            p++;
        }
    }
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
    if (*p != ']') {
        h3i_fail(error, error_size, "vae config %s needs exactly 24 values",
                 key);
        return 0;
    }
    return 1;
}

int h3i_vae_config_load(const char *config_path, float *mean, float *std,
                        char *error, size_t error_size) {
    memcpy(mean, default_mean, sizeof(default_mean));
    memcpy(std, default_std, sizeof(default_std));
    if (!config_path) return 1;
    FILE *f = fopen(config_path, "rb");
    if (!f) return 1; /* absent file → built-in defaults */
    char *json = NULL;
    long size;
    if (fseek(f, 0, SEEK_END) != 0 || (size = ftell(f)) < 0 ||
        fseek(f, 0, SEEK_SET) != 0 || size > 1048576) {
        fclose(f);
        h3i_fail(error, error_size, "cannot read vae config %s", config_path);
        return 0;
    }
    json = malloc((size_t)size + 1);
    if (!json || fread(json, 1, (size_t)size, f) != (size_t)size) {
        free(json);
        fclose(f);
        h3i_fail(error, error_size, "cannot read vae config %s", config_path);
        return 0;
    }
    fclose(f);
    json[size] = '\0';
    int ok = parse_array24(json, "latents_mean", mean, error, error_size) &&
             parse_array24(json, "latents_std", std, error, error_size);
    free(json);
    return ok;
}

/* ---- decoder ---- */

typedef struct {
    h3i_gpu_tensor *norm1, *norm2, *scale1, *scale2;
    h3i_gpu_tensor *qkv_w, *qkv_b, *out_w, *out_b;
    h3i_gpu_tensor *w1_w, *w1_b, *w2_w, *w2_b;
} vae_block;

struct h3i_vae_decoder {
    h3i_gpu *gpu;
    float mean[H3I_VAE_LATENT_CHANNELS];
    float std[H3I_VAE_LATENT_CHANNELS];
    h3i_gpu_tensor *post_quant_w, *post_quant_b;
    h3i_gpu_tensor *x_embed_w, *x_embed_b;
    h3i_gpu_tensor *registers;
    h3i_gpu_tensor *norm_out_w, *norm_out_b;
    h3i_gpu_tensor *proj_out_w, *proj_out_b;
    vae_block blocks[V_LAYERS];
    /* scratch, sized for the largest tile (256 px → 256 cells + 5) */
    h3i_gpu_tensor *rows, *p, *seq, *n, *qkv, *q, *k, *v, *a, *ao;
    h3i_gpu_tensor *f, *g, *yo, *o, *y, *rope_cos, *rope_sin;
    /* every allocated tensor, for uniform cleanup */
    h3i_gpu_tensor **owned;
    size_t owned_count, owned_cap;
};

static h3i_gpu_tensor *own(h3i_vae_decoder *d, h3i_gpu_tensor *t) {
    if (!t) return NULL;
    if (d->owned_count == d->owned_cap) {
        size_t cap = d->owned_cap ? d->owned_cap * 2 : 64;
        h3i_gpu_tensor **grown = realloc(d->owned, cap * sizeof(*grown));
        if (!grown) {
            h3i_gpu_tensor_free(t);
            return NULL;
        }
        d->owned = grown;
        d->owned_cap = cap;
    }
    d->owned[d->owned_count++] = t;
    return t;
}

static h3i_gpu_tensor *ld(h3i_vae_decoder *d, const h3i_source *s,
                          const char *name, uint64_t elements,
                          char *error, size_t error_size) {
    h3i_gpu_tensor *t = h3i_source_load(s, d->gpu, name, H3I_TYPE_F32,
                                        elements, error, error_size);
    return own(d, t);
}

static h3i_gpu_tensor *scratch(h3i_vae_decoder *d, size_t elements,
                               char *error, size_t error_size) {
    h3i_gpu_tensor *t = h3i_gpu_tensor_new_f32(d->gpu, elements);
    if (!t) h3i_fail(error, error_size, "%s", h3i_gpu_error(d->gpu));
    return own(d, t);
}

h3i_vae_decoder *h3i_vae_decoder_load(h3i_gpu *gpu, const h3i_source *source,
                                      const char *config_path,
                                      char *error, size_t error_size) {
    if (!gpu || !source) {
        h3i_fail(error, error_size, "invalid VAE load request");
        return NULL;
    }
    h3i_vae_decoder *d = calloc(1, sizeof(*d));
    if (!d) {
        h3i_fail(error, error_size, "out of memory loading the VAE");
        return NULL;
    }
    d->gpu = gpu;
    if (!h3i_vae_config_load(config_path, d->mean, d->std, error, error_size)) {
        goto fail;
    }
    if (!h3i_gpu_begin(gpu)) {
        h3i_fail(error, error_size, "%s", h3i_gpu_error(gpu));
        goto fail;
    }
#define LD(field, name, elements)                                              \
    do {                                                                       \
        d->field = ld(d, source, name, elements, error, error_size);           \
        if (!d->field) goto fail_submit;                                       \
    } while (0)
    LD(post_quant_w, "post_quant_conv.weight", 24 * 24);
    LD(post_quant_b, "post_quant_conv.bias", 24);
    LD(x_embed_w, "decoder.x_embedder.weight", 1024 * 24);
    LD(x_embed_b, "decoder.x_embedder.bias", 1024);
    LD(registers, "decoder.register_tokens", 4 * 1024);
    LD(norm_out_w, "decoder.norm_out.weight", 1024);
    LD(norm_out_b, "decoder.norm_out.bias", 1024);
    LD(proj_out_w, "decoder.proj_out.weight", 768 * 1024);
    LD(proj_out_b, "decoder.proj_out.bias", 768);
    for (int b = 0; b < V_LAYERS; b++) {
        char name[160];
        vae_block *blk = &d->blocks[b];
#define BLK(field, suffix, elements)                                           \
        do {                                                                   \
            snprintf(name, sizeof name,                                        \
                     "decoder.transformer_blocks.%d.%s", b, suffix);           \
            blk->field = ld(d, source, name, elements, error, error_size);     \
            if (!blk->field) goto fail_submit;                                 \
        } while (0)
        BLK(norm1, "norm1.weight", 1024);
        BLK(norm2, "norm2.weight", 1024);
        BLK(scale1, "scale1", 1024);
        BLK(scale2, "scale2", 1024);
        BLK(qkv_w, "attn.to_qkv.weight", 3072 * 1024);
        BLK(qkv_b, "attn.to_qkv.bias", 3072);
        BLK(out_w, "attn.to_out.weight", 1024 * 1024);
        BLK(out_b, "attn.to_out.bias", 1024);
        BLK(w1_w, "ff.w1.weight", 8192 * 1024);
        BLK(w1_b, "ff.w1.bias", 8192);
        BLK(w2_w, "ff.w2.weight", 1024 * 4096);
        BLK(w2_b, "ff.w2.bias", 1024);
#undef BLK
    }
    /* scratch */
    d->rows = scratch(d, V_MAX_N * 24, error, error_size);
    d->p = scratch(d, V_MAX_N * 24, error, error_size);
    d->seq = scratch(d, V_MAX_SEQ * V_HIDDEN, error, error_size);
    d->n = scratch(d, V_MAX_SEQ * V_HIDDEN, error, error_size);
    d->qkv = scratch(d, V_MAX_SEQ * 3 * V_HIDDEN, error, error_size);
    d->q = scratch(d, V_MAX_SEQ * V_HIDDEN, error, error_size);
    d->k = scratch(d, V_MAX_SEQ * V_HIDDEN, error, error_size);
    d->v = scratch(d, V_MAX_SEQ * V_HIDDEN, error, error_size);
    d->a = scratch(d, V_MAX_SEQ * V_HIDDEN, error, error_size);
    d->ao = scratch(d, V_MAX_SEQ * V_HIDDEN, error, error_size);
    d->f = scratch(d, V_MAX_SEQ * 2 * V_FFN, error, error_size);
    d->g = scratch(d, V_MAX_SEQ * V_FFN, error, error_size);
    d->yo = scratch(d, V_MAX_SEQ * V_HIDDEN, error, error_size);
    d->o = scratch(d, V_MAX_SEQ * V_HIDDEN, error, error_size);
    d->y = scratch(d, V_MAX_SEQ * V_OUT_PATCH, error, error_size);
    d->rope_cos = scratch(d, V_MAX_SEQ * 16, error, error_size);
    d->rope_sin = scratch(d, V_MAX_SEQ * 16, error, error_size);
    if (!d->rows || !d->p || !d->seq || !d->n || !d->qkv || !d->q || !d->k ||
        !d->v || !d->a || !d->ao || !d->f || !d->g || !d->yo || !d->o ||
        !d->y || !d->rope_cos || !d->rope_sin) {
        goto fail_submit;
    }
    if (!h3i_gpu_submit(gpu)) {
        h3i_fail(error, error_size, "%s", h3i_gpu_error(gpu));
        goto fail;
    }
#undef LD
    return d;

fail_submit:
    h3i_gpu_submit(gpu); /* drain whatever was encoded; ignore its status */
fail:
    h3i_vae_decoder_free(d);
    return NULL;
}

void h3i_vae_decoder_free(h3i_vae_decoder *d) {
    if (!d) return;
    for (size_t i = 0; i < d->owned_count; i++) {
        h3i_gpu_tensor_free(d->owned[i]);
    }
    free(d->owned);
    free(d);
}

/* ---- decode ---- */

#define OP(call)                                                               \
    do {                                                                       \
        if (!(call)) {                                                         \
            h3i_fail(error, error_size, "%s", h3i_gpu_error(d->gpu));          \
            goto tile_fail;                                                    \
        }                                                                      \
    } while (0)

int h3i_vae_decoder_decode(h3i_vae_decoder *d, const float *latent,
                           int lh, int lw, float **rgb,
                           char *error, size_t error_size) {
    if (rgb) *rgb = NULL;
    if (!d || !latent || !rgb || lh <= 0 || lw <= 0 || (lh & 1) || (lw & 1)) {
        h3i_fail(error, error_size, "invalid VAE decode request");
        return 0;
    }
    int H = lh * 16;
    int W = lw * 16;
    h3i_tile_axis plan_y, plan_x;
    if (!h3i_tile_axis_plan(H, 256, 64, &plan_y) ||
        !h3i_tile_axis_plan(W, 256, 64, &plan_x)) {
        h3i_fail(error, error_size, "cannot plan VAE tiles for %dx%d", W, H);
        return 0;
    }
    float *out = calloc((size_t)H * W * 3, sizeof(float));
    float **prev = calloc((size_t)plan_x.count, sizeof(float *));
    float **cur = calloc((size_t)plan_x.count, sizeof(float *));
    float *rows_host = malloc(V_MAX_N * 24 * sizeof(float));
    float *cos_host = malloc(V_MAX_SEQ * 16 * sizeof(float));
    float *sin_host = malloc(V_MAX_SEQ * 16 * sizeof(float));
    float *y_host = malloc(V_MAX_N * V_OUT_PATCH * sizeof(float));
    if (!out || !prev || !cur || !rows_host || !cos_host || !sin_host ||
        !y_host) {
        h3i_fail(error, error_size, "out of memory decoding the image");
        goto fail;
    }
    for (int ty = 0; ty < plan_y.count; ty++) {
        for (int tx = 0; tx < plan_x.count; tx++) {
            int y0 = plan_y.starts[ty] / 16, x0 = plan_x.starts[tx] / 16;
            int th = plan_y.length / 16, tw = plan_x.length / 16;
            int N = th * tw, seq = N + V_REGISTERS + 1;
            int ph = th * 16, pw = tw * 16;
            float *raw = malloc((size_t)ph * pw * 3 * sizeof(float));
            if (!raw) {
                h3i_fail(error, error_size, "out of memory decoding the image");
                goto tile_fail;
            }
            /* un-normalize latent cells → rows (no FMA) */
            for (int h = 0; h < th; h++) {
                for (int w = 0; w < tw; w++) {
                    float *row = rows_host + (size_t)(h * tw + w) * 24;
                    for (int c = 0; c < 24; c++) {
                        row[c] = latent[((size_t)c * lh + (y0 + h)) * lw +
                                        (x0 + w)] * d->std[c] + d->mean[c];
                    }
                }
            }
            /* RoPE tables: 16 per row (axis·8+f), registers/zero cos=1 sin=0 */
            for (int h = 0; h < th; h++) {
                for (int w = 0; w < tw; w++) {
                    int n = h * tw + w;
                    float ax_h = 2.0f * (((float)h + 0.5f) / (float)th) - 1.0f;
                    float ax_w = 2.0f * (((float)w + 0.5f) / (float)tw) - 1.0f;
                    for (int f = 0; f < 8; f++) {
                        float inv = 1.0f / powf(100.0f, (float)f * 0.125f);
                        float ang_h = 2.0f * 3.14159265358979323846f * ax_h * inv;
                        float ang_w = 2.0f * 3.14159265358979323846f * ax_w * inv;
                        cos_host[n * 16 + f] = cosf(ang_h);
                        sin_host[n * 16 + f] = sinf(ang_h);
                        cos_host[n * 16 + 8 + f] = cosf(ang_w);
                        sin_host[n * 16 + 8 + f] = sinf(ang_w);
                    }
                }
            }
            for (int n = N; n < seq; n++) {
                for (int f = 0; f < 16; f++) {
                    cos_host[n * 16 + f] = 1.0f;
                    sin_host[n * 16 + f] = 0.0f;
                }
            }
            /* seq = [x (N rows) | registers (4) | zero row]; the block chain
             * overwrites seq in place, so reassemble every tile. The zero row
             * is a CPU write into the shared buffer, done before encoding. */
            {
                float zeros[V_HIDDEN] = {0};
                if (!h3i_gpu_tensor_write_f32_range(
                        d->seq, (size_t)(N + V_REGISTERS) * V_HIDDEN, zeros,
                        V_HIDDEN)) {
                    h3i_fail(error, error_size, "cannot zero the VAE token");
                    goto tile_fail;
                }
            }
            if (!h3i_gpu_tensor_write_f32(d->rows, rows_host, (size_t)N * 24) ||
                !h3i_gpu_tensor_write_f32(d->rope_cos, cos_host,
                                          (size_t)seq * 16) ||
                !h3i_gpu_tensor_write_f32(d->rope_sin, sin_host,
                                          (size_t)seq * 16)) {
                h3i_fail(error, error_size, "cannot upload VAE tile inputs");
                goto tile_fail;
            }
            OP(h3i_gpu_begin(d->gpu));
            OP(h3i_gpu_linear_f32(d->gpu, d->p, d->rows, d->post_quant_w,
                                  d->post_quant_b, (uint32_t)N, 24, 24));
            OP(h3i_gpu_linear_f32(d->gpu, d->seq, d->p, d->x_embed_w,
                                  d->x_embed_b, (uint32_t)N, 24, V_HIDDEN));
            OP(h3i_gpu_copy_f32(d->gpu, d->seq, (size_t)N * V_HIDDEN,
                                d->registers, 0, V_REGISTERS * V_HIDDEN));
            for (int b = 0; b < V_LAYERS; b++) {
                vae_block *blk = &d->blocks[b];
                OP(h3i_gpu_rms_norm_f32(d->gpu, d->n, d->seq, blk->norm1,
                                        (uint32_t)seq, V_HIDDEN, V_EPS));
                OP(h3i_gpu_linear_f32(d->gpu, d->qkv, d->n, blk->qkv_w,
                                      blk->qkv_b, (uint32_t)seq, V_HIDDEN,
                                      3 * V_HIDDEN));
                OP(h3i_gpu_video_qkv_rope_f32(d->gpu, d->q, d->k, d->v,
                                              d->qkv, d->rope_cos, d->rope_sin,
                                              (uint32_t)seq, V_HEADS,
                                              V_HEAD_DIM, 16, V_EPS));
                OP(h3i_gpu_sdpa_f32(d->gpu, d->a, d->q, d->k, d->v,
                                    (uint32_t)seq, V_HEADS, V_HEAD_DIM,
                                    0.125f));
                OP(h3i_gpu_linear_f32(d->gpu, d->ao, d->a, blk->out_w,
                                      blk->out_b, (uint32_t)seq, V_HIDDEN,
                                      V_HIDDEN));
                OP(h3i_gpu_scale_add_f32(d->gpu, d->seq, d->seq, d->ao,
                                         blk->scale1, (uint32_t)seq,
                                         V_HIDDEN));
                OP(h3i_gpu_rms_norm_f32(d->gpu, d->n, d->seq, blk->norm2,
                                        (uint32_t)seq, V_HIDDEN, V_EPS));
                OP(h3i_gpu_linear_f32(d->gpu, d->f, d->n, blk->w1_w,
                                      blk->w1_b, (uint32_t)seq, V_HIDDEN,
                                      2 * V_FFN));
                OP(h3i_gpu_swiglu_f32(d->gpu, d->g, d->f, (uint32_t)seq,
                                      V_FFN));
                OP(h3i_gpu_linear_f32(d->gpu, d->yo, d->g, blk->w2_w,
                                      blk->w2_b, (uint32_t)seq, V_FFN,
                                      V_HIDDEN));
                OP(h3i_gpu_scale_add_f32(d->gpu, d->seq, d->seq, d->yo,
                                         blk->scale2, (uint32_t)seq,
                                         V_HIDDEN));
            }
            OP(h3i_gpu_layer_norm_f32(d->gpu, d->o, d->seq, d->norm_out_w,
                                      d->norm_out_b, (uint32_t)seq, V_HIDDEN,
                                      V_EPS));
            OP(h3i_gpu_linear_f32(d->gpu, d->y, d->o, d->proj_out_w,
                                  d->proj_out_b, (uint32_t)seq, V_HIDDEN,
                                  V_OUT_PATCH));
            OP(h3i_gpu_submit(d->gpu));
            if (!h3i_gpu_tensor_read_f32_range(d->y, 0, y_host,
                                               (size_t)N * V_OUT_PATCH)) {
                h3i_fail(error, error_size, "cannot read the VAE tile output");
                goto tile_fail;
            }
            /* unpatchify: pixel(h·16+py, w·16+px, c) =
             * y[h·tw+w][c·256 + py·16 + px] */
            for (int h = 0; h < th; h++) {
                for (int w = 0; w < tw; w++) {
                    const float *yv = y_host + (size_t)(h * tw + w) * V_OUT_PATCH;
                    for (int c = 0; c < 3; c++) {
                        for (int py = 0; py < 16; py++) {
                            for (int px = 0; px < 16; px++) {
                                raw[((size_t)(h * 16 + py) * pw +
                                     (w * 16 + px)) * 3 + c] =
                                    yv[c * 256 + py * 16 + px];
                            }
                        }
                    }
                }
            }
            /* stitch in normalized pixel space against RAW neighbours */
            int oy = ty > 0 ? plan_y.overlaps[ty - 1] : 0;
            int ox = tx > 0 ? plan_x.overlaps[tx - 1] : 0;
            int keep_h = ty < plan_y.count - 1 ? ph - plan_y.overlaps[ty] : ph;
            int keep_w = tx < plan_x.count - 1 ? pw - plan_x.overlaps[tx] : pw;
            const float *above = prev[tx];
            const float *left = tx > 0 ? cur[tx - 1] : NULL;
            for (int y = 0; y < keep_h; y++) {
                for (int x = 0; x < keep_w; x++) {
                    for (int c = 0; c < 3; c++) {
                        size_t idx = ((size_t)y * pw + x) * 3 + c;
                        float v = raw[idx];
                        if (ty > 0 && y < oy) {
                            float a = (float)y / (float)oy;
                            size_t aidx = ((size_t)(ph - oy + y) * pw + x) * 3 + c;
                            v = above[aidx] * (1.0f - a) + v * a;
                        }
                        if (tx > 0 && x < ox) {
                            float a = (float)x / (float)ox;
                            size_t lidx = ((size_t)y * pw + (pw - ox + x)) * 3 + c;
                            v = left[lidx] * (1.0f - a) + v * a;
                        }
                        out[((size_t)(plan_y.starts[ty] + y) * W +
                             (plan_x.starts[tx] + x)) * 3 + c] = v;
                    }
                }
            }
            cur[tx] = raw;
            continue;

        tile_fail:
            free(raw);
            goto fail;
        }
        /* finished row ty: its raw tiles become the next row's "above" */
        for (int tx = 0; tx < plan_x.count; tx++) free(prev[tx]);
        float **swap = prev;
        prev = cur;
        cur = swap;
        memset(cur, 0, (size_t)plan_x.count * sizeof(float *));
    }
    /* ImageNet un-normalize (no FMA); unit_to_u8 clamps downstream */
    for (size_t i = 0; i < (size_t)H * W; i++) {
        for (int c = 0; c < 3; c++) {
            out[i * 3 + c] = out[i * 3 + c] * img_std[c] + img_mean[c];
        }
    }
    for (int tx = 0; tx < plan_x.count; tx++) {
        free(prev[tx]);
        free(cur[tx]);
    }
    free(prev);
    free(cur);
    free(rows_host);
    free(cos_host);
    free(sin_host);
    free(y_host);
    *rgb = out;
    return 1;

fail:
    for (int tx = 0; tx < plan_x.count; tx++) {
        free(prev[tx]);
        free(cur[tx]);
    }
    free(prev);
    free(cur);
    free(out);
    free(rows_host);
    free(cos_host);
    free(sin_host);
    free(y_host);
    return 0;
}

#undef OP

/* ---- VAE encoder (SPEC §4.7): causal 3D CNN reduced to the last temporal
 * tap, channels-last F32, tiled with the §4.5 plan and latent-space
 * stitching. ---- */

typedef struct {
    h3i_gpu_tensor *gn1w, *gn1b, *c1w, *c1b, *gn2w, *gn2b, *c2w, *c2b,
        *skw, *skb;
} enc_resblock;

typedef struct {
    h3i_gpu *gpu;
    h3i_gpu_tensor *conv_in_w, *conv_in_b;
    enc_resblock rb[6][2];
    h3i_gpu_tensor *ds_w[4], *ds_b[4];
    h3i_gpu_tensor *norm_out_w, *norm_out_b, *conv_out_w, *conv_out_b,
        *quant_w, *quant_b;
    int loaded;
} h3i_vae_encoder_impl;

int h3i_vae_encoder_load(h3i_gpu *gpu, const h3i_source *source,
                         h3i_vae_encoder **out, char *error,
                         size_t error_size)
{
    h3i_vae_encoder_impl *e =
        (h3i_vae_encoder_impl *)calloc(1, sizeof *e);
    if (e == NULL) {
        h3i_fail(error, error_size, "out of memory");
        return 0;
    }
    e->gpu = gpu;
    int ok = 1;
    char name[160];
    /* k3 convs keep only the last temporal tap (single frame). */
#define LOAD_K3(field, nm, o, i)                                               \
    do {                                                                       \
        snprintf(name, sizeof name, "%s", (nm));                               \
        float *raw =                                                            \
            h3i_source_read_f32(source, name, (uint64_t)(o) * (i) * 27, error,  \
                                error_size);                                    \
        if (raw == NULL) {                                                     \
            ok = 0;                                                            \
            break;                                                             \
        }                                                                      \
        float *sl = (float *)malloc((size_t)(o) * (i) * 9 * 4);                 \
        if (sl == NULL) {                                                      \
            free(raw);                                                         \
            ok = 0;                                                            \
            break;                                                             \
        }                                                                      \
        for (uint64_t oo = 0; oo < (uint64_t)(o); oo++) {                      \
            for (uint64_t ii = 0; ii < (uint64_t)(i); ii++) {                  \
                for (int kh = 0; kh < 3; kh++) {                               \
                    for (int kw = 0; kw < 3; kw++) {                           \
                        sl[(oo * (i) + ii) * 9 + kh * 3 + kw] =                \
                            raw[((oo * (i) + ii) * 3 + 2) * 9 + kh * 3 + kw];  \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
        free(raw);                                                             \
        e->field = h3i_gpu_tensor_from_f32(gpu, sl, (size_t)(o) * (i) * 9);    \
        free(sl);                                                              \
        if (e->field == NULL) {                                                \
            ok = 0;                                                            \
        }                                                                      \
    } while (0)
#define LOAD_1X1(field, nm, o, i)                                              \
    do {                                                                       \
        snprintf(name, sizeof name, "%s", (nm));                               \
        e->field = h3i_source_load(source, gpu, name, H3I_TYPE_F32,            \
                                   (uint64_t)(o) * (i), error, error_size);    \
        if (e->field == NULL) {                                                \
            ok = 0;                                                            \
        }                                                                      \
    } while (0)
#define LOAD_1D(field, nm, n)                                                  \
    do {                                                                       \
        snprintf(name, sizeof name, "%s", (nm));                               \
        e->field = h3i_source_load(source, gpu, name, H3I_TYPE_F32, (n),       \
                                   error, error_size);                         \
        if (e->field == NULL) {                                                \
            ok = 0;                                                            \
        }                                                                      \
    } while (0)
    LOAD_K3(conv_in_w, "encoder.conv_in.weight", 128, 3);
    LOAD_1D(conv_in_b, "encoder.conv_in.bias", 128);
    static const int CIN[6] = {128, 128, 256, 256, 512, 512};
    static const int COUT[6][2] = {{128, 128}, {256, 256}, {256, 256},
                                    {512, 512}, {512, 512}, {1024, 1024}};
    for (int l = 0; ok && l < 6; l++) {
        for (int b = 0; b < 2; b++) {
            int ci = b == 0 ? CIN[l] : COUT[l][0];
            int co = COUT[l][b];
            snprintf(name, sizeof name, "encoder.down.%d.block.%d.norm1.weight",
                     l, b);
            LOAD_1D(rb[l][b].gn1w, name, ci);
            snprintf(name, sizeof name, "encoder.down.%d.block.%d.norm1.bias",
                     l, b);
            LOAD_1D(rb[l][b].gn1b, name, ci);
            snprintf(name, sizeof name, "encoder.down.%d.block.%d.conv1.weight",
                     l, b);
            LOAD_K3(rb[l][b].c1w, name, co, ci);
            snprintf(name, sizeof name, "encoder.down.%d.block.%d.conv1.bias",
                     l, b);
            LOAD_1D(rb[l][b].c1b, name, co);
            snprintf(name, sizeof name, "encoder.down.%d.block.%d.norm2.weight",
                     l, b);
            LOAD_1D(rb[l][b].gn2w, name, co);
            snprintf(name, sizeof name, "encoder.down.%d.block.%d.norm2.bias",
                     l, b);
            LOAD_1D(rb[l][b].gn2b, name, co);
            snprintf(name, sizeof name, "encoder.down.%d.block.%d.conv2.weight",
                     l, b);
            LOAD_K3(rb[l][b].c2w, name, co, co);
            snprintf(name, sizeof name, "encoder.down.%d.block.%d.conv2.bias",
                     l, b);
            LOAD_1D(rb[l][b].c2b, name, co);
            if (ci != co) {
                snprintf(name, sizeof name,
                         "encoder.down.%d.block.%d.nin_shortcut.weight", l, b);
                LOAD_1X1(rb[l][b].skw, name, co, ci);
                snprintf(name, sizeof name,
                         "encoder.down.%d.block.%d.nin_shortcut.bias", l, b);
                LOAD_1D(rb[l][b].skb, name, co);
            }
        }
        if (l < 4) {
            snprintf(name, sizeof name,
                     "encoder.down.%d.downsample.conv.weight", l);
            LOAD_K3(ds_w[l], name, COUT[l][0], CIN[l + 1] == COUT[l][0]
                                                 ? COUT[l][0]
                                                 : COUT[l][0]);
            snprintf(name, sizeof name,
                     "encoder.down.%d.downsample.conv.bias", l);
            LOAD_1D(ds_b[l], name, COUT[l][0]);
        }
    }
    LOAD_1D(norm_out_w, "encoder.norm_out.weight", 1024);
    LOAD_1D(norm_out_b, "encoder.norm_out.bias", 1024);
    LOAD_K3(conv_out_w, "encoder.conv_out.weight", 48, 1024);
    LOAD_1D(conv_out_b, "encoder.conv_out.bias", 48);
    LOAD_1X1(quant_w, "quant_conv.weight", 48, 48);
    LOAD_1D(quant_b, "quant_conv.bias", 48);
#undef LOAD_K3
#undef LOAD_1X1
#undef LOAD_1D
    if (!ok) {
        h3i_vae_encoder_free((h3i_vae_encoder *)e);
        return 0;
    }
    e->loaded = 1;
    *out = (h3i_vae_encoder *)e;
    return 1;
}

void h3i_vae_encoder_free(h3i_vae_encoder *enc)
{
    if (enc == NULL) {
        return;
    }
    h3i_vae_encoder_impl *e = (h3i_vae_encoder_impl *)enc;
    h3i_gpu_tensor_free(e->conv_in_w);
    h3i_gpu_tensor_free(e->conv_in_b);
    for (int l = 0; l < 6; l++) {
        for (int b = 0; b < 2; b++) {
            h3i_gpu_tensor_free(e->rb[l][b].gn1w);
            h3i_gpu_tensor_free(e->rb[l][b].gn1b);
            h3i_gpu_tensor_free(e->rb[l][b].c1w);
            h3i_gpu_tensor_free(e->rb[l][b].c1b);
            h3i_gpu_tensor_free(e->rb[l][b].gn2w);
            h3i_gpu_tensor_free(e->rb[l][b].gn2b);
            h3i_gpu_tensor_free(e->rb[l][b].c2w);
            h3i_gpu_tensor_free(e->rb[l][b].c2b);
            h3i_gpu_tensor_free(e->rb[l][b].skw);
            h3i_gpu_tensor_free(e->rb[l][b].skb);
        }
    }
    for (int l = 0; l < 4; l++) {
        h3i_gpu_tensor_free(e->ds_w[l]);
        h3i_gpu_tensor_free(e->ds_b[l]);
    }
    h3i_gpu_tensor_free(e->norm_out_w);
    h3i_gpu_tensor_free(e->norm_out_b);
    h3i_gpu_tensor_free(e->conv_out_w);
    h3i_gpu_tensor_free(e->conv_out_b);
    h3i_gpu_tensor_free(e->quant_w);
    h3i_gpu_tensor_free(e->quant_b);
    free(e);
}

#define STAGE_DUMP(tensor, idx, h_, w_, c_)                                   \
    do {                                                                       \
        if (getenv("H3I_EP_STAGES")) {                                         \
            size_t sn_ = (size_t)(h_) * (w_) * (c_);                           \
            float *sb_ = (float *)malloc(sn_ * 4);                             \
            h3i_gpu_submit(gpu);                                               \
            if (sb_ && h3i_gpu_tensor_read_f32(tensor, sb_, sn_)) {            \
                char sp_[64];                                                  \
                snprintf(sp_, sizeof sp_, "/tmp/enc_stage_%02d.f32", (int)(idx)); \
                FILE *sf_ = fopen(sp_, "wb");                                  \
                if (sf_) {                                                     \
                    fwrite(sb_, 4, sn_, sf_);                                  \
                    fclose(sf_);                                               \
                }                                                              \
                fprintf(stderr, "DBG STAGE %d H=%u W=%u C=%u\n", (int)(idx),  \
                        (unsigned)(h_), (unsigned)(w_), (unsigned)(c_));       \
            }                                                                  \
            h3i_gpu_begin(gpu);                                                \
            free(sb_);                                                         \
        }                                                                      \
    } while (0)

/* One tile: full encoder chain over a [th,tw] pixel crop. */
static int enc_tile(h3i_vae_encoder_impl *e, const uint8_t *rgb, uint32_t w,
                    uint32_t sx, uint32_t sy, uint32_t tw, uint32_t th,
                    float *mom, char *error, size_t error_size)
{
    h3i_gpu *gpu = e->gpu;
    int ok = 1;
#define OP(call, label)                                                        \
    do {                                                                       \
        if (ok && !(call)) {                                                   \
            ok = 0;                                                            \
            if (error != NULL && error_size != 0 && error[0] == '\0') {        \
                h3i_fail(error, error_size, "vae encoder %s: %s", (label),     \
                         h3i_gpu_error(gpu));                                  \
            }                                                                  \
        }                                                                      \
    } while (0)
    static const float mean[3] = {0.485f, 0.456f, 0.406f};
    static const float std[3] = {0.229f, 0.224f, 0.225f};
    size_t nin = (size_t)th * tw * 3;
    float *norm = (float *)malloc(nin * 4);
    if (norm == NULL) {
        h3i_fail(error, error_size, "out of memory");
        return 0;
    }
    for (uint32_t y = 0; y < th; y++) {
        for (uint32_t x = 0; x < tw; x++) {
            for (int c = 0; c < 3; c++) {
                norm[(y * tw + x) * 3 + c] =
                    ((float)rgb[((sy + y) * w + (sx + x)) * 3 + c] / 255.0f -
                     mean[c]) /
                    std[c];
            }
        }
    }
    if (getenv("H3I_EP_DUMPIN")) {
        FILE *inf = fopen("/tmp/enc_input.f32", "wb");
        if (inf) {
            fwrite(norm, 4, nin, inf);
            fclose(inf);
        }
    }
    h3i_gpu_tensor *x = h3i_gpu_tensor_from_f32(gpu, norm, nin);
    free(norm);
    static const int CIN[6] = {128, 128, 256, 256, 512, 512};
    static const int COUT[6][2] = {{128, 128}, {256, 256}, {256, 256},
                                   {512, 512}, {512, 512}, {1024, 1024}};
    uint32_t H = th, W = tw;
    h3i_gpu_tensor *tmp = NULL, *ones = NULL, *qo = NULL;
    if (x == NULL) {
        ok = 0;
    }
    OP(h3i_gpu_begin(gpu), "begin");
    /* conv_in: reflect pad 1 spatially, k3 (last tap). */
    if (ok) {
        tmp = h3i_gpu_tensor_new_f32(gpu, (size_t)th * tw * 128);
        /* ones tensor for the residual add. */
        if (ok) {
            ones = NULL;
            float *o1 = (float *)malloc((size_t)th * tw * 128 * 4);
            if (o1 == NULL) {
                ok = 0;
            } else {
                memset(o1, 0, (size_t)th * tw * 128 * 4);
                for (size_t i = 0; i < (size_t)th * tw * 128; i++) {
                    o1[i] = 1.0f;
                }
                h3i_gpu_tensor *ot = h3i_gpu_tensor_from_f32(gpu, o1,
                                                             (size_t)th * tw *
                                                                 128);
                free(o1);
                if (ot == NULL) {
                    ok = 0;
                } else {
                    h3i_gpu_tensor_free(ones);
                    ones = ot;
                }
            }
        }
        OP(tmp != NULL && ones != NULL, "alloc");
    }
    if (ok) {
        h3i_gpu_tensor *padb = h3i_gpu_tensor_new_f32(
            gpu, (size_t)(th + 2) * (tw + 2) * 3);
        if (padb == NULL) {
            ok = 0;
        }
        OP(h3i_gpu_vae_encoder_pad_f32(gpu, padb, x, 1, 1, th, tw, 3, 0, 1, 1,
                                       1, 1),
            "conv_in pad");
        STAGE_DUMP(padb, 20, th + 2, tw + 2, 3);
        /* The conv consumes the PADDED buffer, so its spatial dims are
         * th+2 / tw+2; a 3x3 stride-1 conv then yields th x tw. Passing the
         * unpadded dims made the op compute (th-2)x(tw-2) output and read
         * the pad buffer with the wrong row stride (the encoder-smear bug). */
        OP(h3i_gpu_conv3d_f32(gpu, tmp, padb, e->conv_in_w, e->conv_in_b, 1,
                              1, th + 2, tw + 2, 3, 128, 1, 3, 3, 1, 1, 1),
            "conv_in");
        h3i_gpu_tensor_free(padb);
        h3i_gpu_tensor_free(x);
        x = tmp;
        tmp = NULL;
        STAGE_DUMP(x, 0, th, tw, 128);
    }
    for (int l = 0; ok && l < 6; l++) {
        for (int b = 0; b < 2; b++) {
            int ci = b == 0 ? CIN[l] : COUT[l][0];
            int co = COUT[l][b];
            enc_resblock *rb = &e->rb[l][b];
            h3i_gpu_tensor *g1 = h3i_gpu_tensor_new_f32(gpu, (size_t)H * W * ci);
            h3i_gpu_tensor *c1 = h3i_gpu_tensor_new_f32(gpu, (size_t)H * W * co);
            h3i_gpu_tensor *g2 = h3i_gpu_tensor_new_f32(gpu, (size_t)H * W * co);
            h3i_gpu_tensor *c2 = h3i_gpu_tensor_new_f32(gpu, (size_t)H * W * co);
            h3i_gpu_tensor *skip = NULL;
            if (ci != co) {
                skip = h3i_gpu_tensor_new_f32(gpu, (size_t)H * W * co);
            }
            h3i_gpu_tensor *sum = h3i_gpu_tensor_new_f32(gpu, (size_t)H * W * co);
            if (g1 == NULL || c1 == NULL || g2 == NULL || c2 == NULL ||
                sum == NULL || (ci != co && skip == NULL)) {
                ok = 0;
            }
            if (ok) {
                OP(h3i_gpu_vae_encoder_group_norm_silu_f32(gpu, g1, x,
                                                           rb->gn1w, rb->gn1b,
                                                           1, 1, H, W, ci, 32,
                                                           1e-6f),
                    "gn1");
                h3i_gpu_tensor *padb = h3i_gpu_tensor_new_f32(
                    gpu, (size_t)(H + 2) * (W + 2) * ci);
                if (padb == NULL) {
                    ok = 0;
                }
                OP(h3i_gpu_vae_encoder_pad_f32(gpu, padb, g1, 1, 1, H, W, ci,
                                               0, 1, 1, 1, 1),
                    "conv1 pad");
                OP(h3i_gpu_conv3d_f32(gpu, c1, padb, rb->c1w, rb->c1b, 1, 1,
                                      H + 2, W + 2, ci, co, 1, 3, 3, 1, 1, 1),
                    "conv1");
                h3i_gpu_tensor_free(padb);
                OP(h3i_gpu_vae_encoder_group_norm_silu_f32(gpu, g2, c1,
                                                           rb->gn2w, rb->gn2b,
                                                           1, 1, H, W, co, 32,
                                                           1e-6f),
                    "gn2");
                h3i_gpu_tensor *padb2 = h3i_gpu_tensor_new_f32(
                    gpu, (size_t)(H + 2) * (W + 2) * co);
                if (padb2 == NULL) {
                    ok = 0;
                }
                OP(h3i_gpu_vae_encoder_pad_f32(gpu, padb2, g2, 1, 1, H, W, co,
                                               0, 1, 1, 1, 1),
                    "conv2 pad");
                OP(h3i_gpu_conv3d_f32(gpu, c2, padb2, rb->c2w, rb->c2b, 1, 1,
                                      H + 2, W + 2, co, co, 1, 3, 3, 1, 1, 1),
                    "conv2");
                h3i_gpu_tensor_free(padb2);
                if (ci != co) {
                    OP(h3i_gpu_conv3d_f32(gpu, skip, x, rb->skw, rb->skb, 1,
                                          1, H, W, ci, co, 1, 1, 1, 1, 1,
                                          1),
                        "shortcut");
                    OP(h3i_gpu_scale_add_f32(gpu, sum, skip, c2, ones,
                                             (uint32_t)((size_t)H * W), co),
                        "residual add");
                } else {
                    OP(h3i_gpu_scale_add_f32(gpu, sum, x, c2, ones,
                                             (uint32_t)((size_t)H * W), co),
                        "residual add");
                }
            }
            h3i_gpu_tensor_free(g1);
            h3i_gpu_tensor_free(g2);
            h3i_gpu_tensor_free(c1);
            h3i_gpu_tensor_free(c2);
            h3i_gpu_tensor_free(skip);
            h3i_gpu_tensor_free(x);
            x = sum;
            STAGE_DUMP(x, l * 2 + b + 1, H, W, co);
        }
        if (l < 4 && ok) {
            h3i_gpu_tensor *p = h3i_gpu_tensor_new_f32(
                gpu, (size_t)(H + 2) * (W + 2) * COUT[l][0]);
            h3i_gpu_tensor *d =
                h3i_gpu_tensor_new_f32(gpu,
                                       (size_t)(H / 2) * (W / 2) * COUT[l][0]);
            if (p == NULL || d == NULL) {
                ok = 0;
            }
            if (ok) {
                OP(h3i_gpu_vae_encoder_pad_f32(gpu, p, x, 1, 1, H, W,
                                               COUT[l][0], 0, 0, 1, 0, 1),
                    "ds pad");
                /* ds pad writes (H+1)x(W+1) (official bottom/right pad 1);
                 * the stride-2 3x3 conv must consume those dims to yield
                 * H/2 x W/2. */
                OP(h3i_gpu_conv3d_f32(gpu, d, p, e->ds_w[l], e->ds_b[l], 1,
                                      1, H + 1, W + 1, COUT[l][0],
                                      COUT[l][0], 1, 3, 3, 1, 2, 2),
                    "downsample");
            }
            h3i_gpu_tensor_free(p);
            h3i_gpu_tensor_free(x);
            x = d;
            STAGE_DUMP(x, 13 + l, H / 2, W / 2, COUT[l][0]);
            H /= 2;
            W /= 2;
        }
    }
    if (ok) {
        h3i_gpu_tensor *g = h3i_gpu_tensor_new_f32(gpu, (size_t)H * W * 1024);
        h3i_gpu_tensor *co = h3i_gpu_tensor_new_f32(gpu, (size_t)H * W * 48);
        h3i_gpu_tensor *p =
            h3i_gpu_tensor_new_f32(gpu, (size_t)(H + 2) * (W + 2) * 1024);
        if (g == NULL || co == NULL || p == NULL) {
            ok = 0;
        }
        if (ok) {
            OP(h3i_gpu_vae_encoder_group_norm_silu_f32(gpu, g, x,
                                                       e->norm_out_w,
                                                       e->norm_out_b, 1, 1, H,
                                                       W, 1024, 32, 1e-6f),
                "norm_out");
            OP(h3i_gpu_vae_encoder_pad_f32(gpu, p, g, 1, 1, H, W, 1024, 0, 1,
                                           1, 1, 1),
                "conv_out pad");
            OP(h3i_gpu_conv3d_f32(gpu, co, p, e->conv_out_w, e->conv_out_b,
                                  1, 1, H + 2, W + 2, 1024, 48, 1, 3, 3, 1,
                                  1, 1),
                "conv_out");
            qo = h3i_gpu_tensor_new_f32(gpu, (size_t)H * W * 48);
            if (qo == NULL) {
                ok = 0;
            }
            OP(h3i_gpu_conv3d_f32(gpu, qo, co, e->quant_w, e->quant_b, 1, 1,
                                  H, W, 48, 48, 1, 1, 1, 1, 1, 1),
                "quant");
            STAGE_DUMP(g, 17, H, W, 1024);
            STAGE_DUMP(co, 18, H, W, 48);
            STAGE_DUMP(qo, 19, H, W, 48);
            OP(h3i_gpu_submit(gpu), "submit tile");
            float *raw = (float *)malloc((size_t)48 * H * W * 4);
            if (raw == NULL) {
                ok = 0;
            } else {
                ok = h3i_gpu_tensor_read_f32(qo, raw, (size_t)48 * H * W);
                if (ok) {
                    /* channels-last [H][W][48] → [48][H][W] */
                    for (int c = 0; c < 48; c++) {
                        for (uint32_t y = 0; y < H; y++) {
                            for (uint32_t xx = 0; xx < W; xx++) {
                                mom[c * H * W + y * W + xx] =
                                    raw[(y * W + xx) * 48 + c];
                            }
                        }
                    }
                }
                free(raw);
            }
        }
        h3i_gpu_tensor_free(g);
        h3i_gpu_tensor_free(co);
        h3i_gpu_tensor_free(p);
    }
    h3i_gpu_tensor_free(x);
    h3i_gpu_tensor_free(tmp);
    h3i_gpu_tensor_free(ones);
    h3i_gpu_tensor_free(qo);
#undef OP
    return ok;
}

int h3i_vae_encoder_encode(h3i_vae_encoder *enc, const uint8_t *rgb,
                           uint32_t w, uint32_t h, float *moments,
                           char *error, size_t error_size)
{
    h3i_vae_encoder_impl *e = (h3i_vae_encoder_impl *)enc;
    if (e == NULL || !e->loaded) {
        h3i_fail(error, error_size, "vae encoder not loaded");
        return 0;
    }
    if (w % 16 != 0 || h % 16 != 0 || w < 32 || h < 32) {
        h3i_fail(error, error_size, "encoder size %ux%u not supported", w, h);
        return 0;
    }
    h3i_tile_axis plan_y, plan_x;
    if (!h3i_tile_axis_plan((int)h, 256, 64, &plan_y) ||
        !h3i_tile_axis_plan((int)w, 256, 64, &plan_x)) {
        h3i_fail(error, error_size, "encoder tile plan failed");
        return 0;
    }
    uint32_t LH = h / 16, LW = w / 16;
    /* row-major tiles; keep raw previous-row moments for stitching. */
    float **prev_row = calloc(plan_x.count, sizeof(float *));
    float **cur_row = calloc(plan_x.count, sizeof(float *));
    if (prev_row == NULL || cur_row == NULL) {
        free(prev_row);
        free(cur_row);
        h3i_fail(error, error_size, "out of memory");
        return 0;
    }
    int ok = 1;
    for (uint32_t ty = 0; ok && ty < (uint32_t)plan_y.count; ty++) {
        for (uint32_t tx = 0; tx < (uint32_t)plan_x.count && ok; tx++) {
            uint32_t th = (uint32_t)plan_y.length;
            uint32_t tw = (uint32_t)plan_x.length;
            uint32_t sy = (uint32_t)plan_y.starts[ty];
            uint32_t sx = (uint32_t)plan_x.starts[tx];
            float *tile =
                (float *)calloc((size_t)48 * (th / 16) * (tw / 16), 4);
            if (tile == NULL) {
                ok = 0;
                break;
            }
            ok = enc_tile(e, rgb, w, sx, sy, tw, th, tile, error, error_size);
            if (!ok) {
                free(tile);
                break;
            }
            /* stitch into the global moments buffer. */
            uint32_t oy = ty > 0 ? (uint32_t)plan_y.overlaps[ty - 1] / 16 : 0;
            uint32_t ox = tx > 0 ? (uint32_t)plan_x.overlaps[tx - 1] / 16 : 0;
            uint32_t ly = (uint32_t)plan_y.starts[ty] / 16;
            uint32_t lx = (uint32_t)plan_x.starts[tx] / 16;
            for (int c = 0; c < 48 && ok; c++) {
                for (uint32_t y = 0; y < th / 16; y++) {
                    for (uint32_t x = 0; x < tw / 16; x++) {
                        float v = tile[c * (th / 16) * (tw / 16) +
                                       y * (tw / 16) + x];
                        if (ty > 0 && y < oy && prev_row[tx] != NULL) {
                            float a = (float)y / (float)oy;
                            float av = prev_row[tx][(size_t)c * (th / 16) *
                                                        (tw / 16) +
                                                    (th / 16 - oy + y) *
                                                        (tw / 16) +
                                                    x];
                            v = av * (1.0f - a) + v * a;
                        }
                        if (tx > 0 && x < ox && cur_row[tx - 1] != NULL) {
                            float a = (float)x / (float)ox;
                            float lv = cur_row[tx - 1][(size_t)c * (th / 16) *
                                                           (tw / 16) +
                                                       y * (tw / 16) +
                                                       (tw / 16 - ox + x)];
                            v = lv * (1.0f - a) + v * a;
                        }
                        moments[(size_t)c * LH * LW + (ly + y) * LW + (lx + x)] =
                            v;
                    }
                }
            }
            cur_row[tx] = tile;
        }
        for (uint32_t tx = 0; tx < (uint32_t)plan_x.count; tx++) {
            free(prev_row[tx]);
            prev_row[tx] = cur_row[tx] != NULL ? cur_row[tx] : NULL;
            cur_row[tx] = NULL;
        }
    }
    for (uint32_t tx = 0; tx < (uint32_t)plan_x.count; tx++) {
        free(prev_row[tx]);
        free(cur_row[tx]);
    }
    free(prev_row);
    free(cur_row);
    if (!ok && error != NULL && error_size != 0 && error[0] == '\0') {
        h3i_fail(error, error_size, "vae encoder tile failed");
    }
    return ok;
}

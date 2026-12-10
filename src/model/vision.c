/* Qwen3-VL vision tower (SPEC §4.3). Patch rows follow the merge-window
 * order; position embedding is bilinear over the 48×48 table with BF16
 * rounding of every term; blocks are plain pre-norm LayerNorm blocks with
 * 2D rotate-half RoPE (half = 36 of 72); the final merger LayerNorms per
 * patch then views four consecutive rows as one 4608-wide merged row, the
 * deepstack mergers LayerNorm the merged row directly. */
#include "model/vision.h"

#include "app/error.h"
#include "io/host.h"
#include "weights/gguf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VIS_EPS 1e-6f

static int load_bf16(h3i_gpu *gpu, const h3i_source *source, const char *name,
                     uint64_t elements, h3i_gpu_tensor **out, char *error,
                     size_t error_size)
{
    *out = h3i_source_load(source, gpu, name, H3I_TYPE_BF16, elements, error,
                           error_size);
    return *out != NULL;
}

int h3i_vision_load(h3i_gpu *gpu, const h3i_source *source,
                    h3i_vision *vision, char *error, size_t error_size)
{
    memset(vision, 0, sizeof *vision);
    vision->gpu = gpu;
    char name[128];
    int ok = 1;
    ok = load_bf16(gpu, source, "model.visual.patch_embed.proj.weight",
                   1152u * 1536u, &vision->patch_w, error, error_size) && ok;
    ok = load_bf16(gpu, source, "model.visual.patch_embed.proj.bias", 1152u,
                   &vision->patch_b, error, error_size) && ok;
    vision->pos_table =
        h3i_source_read_f32(source, "model.visual.pos_embed.weight",
                            48u * 48u * 1152u, error, error_size);
    ok = vision->pos_table != NULL && ok;
    for (uint32_t l = 0; ok && l < H3I_VISION_LAYERS; l++) {
        snprintf(name, sizeof name,
                 "model.visual.blocks.%u.norm1.weight", l);
        ok = load_bf16(gpu, source, name, 1152u, &vision->norm1w[l], error,
                       error_size);
        snprintf(name, sizeof name,
                 "model.visual.blocks.%u.norm1.bias", l);
        ok = load_bf16(gpu, source, name, 1152u, &vision->norm1b[l], error,
                       error_size) && ok;
        snprintf(name, sizeof name,
                 "model.visual.blocks.%u.norm2.weight", l);
        ok = load_bf16(gpu, source, name, 1152u, &vision->norm2w[l], error,
                       error_size) && ok;
        snprintf(name, sizeof name,
                 "model.visual.blocks.%u.norm2.bias", l);
        ok = load_bf16(gpu, source, name, 1152u, &vision->norm2b[l], error,
                       error_size) && ok;
        snprintf(name, sizeof name,
                 "model.visual.blocks.%u.attn.qkv.weight", l);
        ok = load_bf16(gpu, source, name, 3456u * 1152u, &vision->qkvw[l],
                       error, error_size) && ok;
        snprintf(name, sizeof name,
                 "model.visual.blocks.%u.attn.qkv.bias", l);
        ok = load_bf16(gpu, source, name, 3456u, &vision->qkvb[l], error,
                       error_size) && ok;
        snprintf(name, sizeof name,
                 "model.visual.blocks.%u.attn.proj.weight", l);
        ok = load_bf16(gpu, source, name, 1152u * 1152u, &vision->projw[l],
                       error, error_size) && ok;
        snprintf(name, sizeof name,
                 "model.visual.blocks.%u.attn.proj.bias", l);
        ok = load_bf16(gpu, source, name, 1152u, &vision->projb[l], error,
                       error_size) && ok;
        snprintf(name, sizeof name,
                 "model.visual.blocks.%u.mlp.linear_fc1.weight", l);
        ok = load_bf16(gpu, source, name, 4304u * 1152u, &vision->fc1w[l],
                       error, error_size) && ok;
        snprintf(name, sizeof name,
                 "model.visual.blocks.%u.mlp.linear_fc1.bias", l);
        ok = load_bf16(gpu, source, name, 4304u, &vision->fc1b[l], error,
                       error_size) && ok;
        snprintf(name, sizeof name,
                 "model.visual.blocks.%u.mlp.linear_fc2.weight", l);
        ok = load_bf16(gpu, source, name, 1152u * 4304u, &vision->fc2w[l],
                       error, error_size) && ok;
        snprintf(name, sizeof name,
                 "model.visual.blocks.%u.mlp.linear_fc2.bias", l);
        ok = load_bf16(gpu, source, name, 1152u, &vision->fc2b[l], error,
                       error_size) && ok;
    }
    ok = load_bf16(gpu, source, "model.visual.merger.norm.weight", 1152u,
                   &vision->m_normw, error, error_size) && ok;
    ok = load_bf16(gpu, source, "model.visual.merger.norm.bias", 1152u,
                   &vision->m_normb, error, error_size) && ok;
    ok = load_bf16(gpu, source, "model.visual.merger.linear_fc1.weight",
                   4608u * 4608u, &vision->m_fc1w, error, error_size) && ok;
    ok = load_bf16(gpu, source, "model.visual.merger.linear_fc1.bias", 4608u,
                   &vision->m_fc1b, error, error_size) && ok;
    ok = load_bf16(gpu, source, "model.visual.merger.linear_fc2.weight",
                   5120u * 4608u, &vision->m_fc2w, error, error_size) && ok;
    ok = load_bf16(gpu, source, "model.visual.merger.linear_fc2.bias", 5120u,
                   &vision->m_fc2b, error, error_size) && ok;
    for (uint32_t i = 0; ok && i < 3; i++) {
        snprintf(name, sizeof name,
                 "model.visual.deepstack_merger_list.%u.norm.weight", i);
        ok = load_bf16(gpu, source, name, 4608u, &vision->d_normw[i], error,
                       error_size);
        snprintf(name, sizeof name,
                 "model.visual.deepstack_merger_list.%u.norm.bias", i);
        ok = load_bf16(gpu, source, name, 4608u, &vision->d_normb[i], error,
                       error_size) && ok;
        snprintf(name, sizeof name,
                 "model.visual.deepstack_merger_list.%u.linear_fc1.weight", i);
        ok = load_bf16(gpu, source, name, 4608u * 4608u, &vision->d_fc1w[i],
                       error, error_size) && ok;
        snprintf(name, sizeof name,
                 "model.visual.deepstack_merger_list.%u.linear_fc1.bias", i);
        ok = load_bf16(gpu, source, name, 4608u, &vision->d_fc1b[i], error,
                       error_size) && ok;
        snprintf(name, sizeof name,
                 "model.visual.deepstack_merger_list.%u.linear_fc2.weight", i);
        ok = load_bf16(gpu, source, name, 5120u * 4608u, &vision->d_fc2w[i],
                       error, error_size) && ok;
        snprintf(name, sizeof name,
                 "model.visual.deepstack_merger_list.%u.linear_fc2.bias", i);
        ok = load_bf16(gpu, source, name, 5120u, &vision->d_fc2b[i], error,
                       error_size) && ok;
    }
    if (!ok) {
        h3i_vision_free(vision);
        return 0;
    }
    return 1;
}

void h3i_vision_free(h3i_vision *vision)
{
#define TFREE(field, index)                                                    \
    do {                                                                       \
        for (size_t i_ = 0; i_ < (index); i_++) {                             \
            h3i_gpu_tensor_free(vision->field[i_]);                           \
        }                                                                      \
    } while (0)
    h3i_gpu_tensor_free(vision->patch_w);
    h3i_gpu_tensor_free(vision->patch_b);
    free(vision->pos_table);
    TFREE(norm1w, H3I_VISION_LAYERS);
    TFREE(norm1b, H3I_VISION_LAYERS);
    TFREE(norm2w, H3I_VISION_LAYERS);
    TFREE(norm2b, H3I_VISION_LAYERS);
    TFREE(qkvw, H3I_VISION_LAYERS);
    TFREE(qkvb, H3I_VISION_LAYERS);
    TFREE(projw, H3I_VISION_LAYERS);
    TFREE(projb, H3I_VISION_LAYERS);
    TFREE(fc1w, H3I_VISION_LAYERS);
    TFREE(fc1b, H3I_VISION_LAYERS);
    TFREE(fc2w, H3I_VISION_LAYERS);
    TFREE(fc2b, H3I_VISION_LAYERS);
    h3i_gpu_tensor_free(vision->m_normw);
    h3i_gpu_tensor_free(vision->m_normb);
    h3i_gpu_tensor_free(vision->m_fc1w);
    h3i_gpu_tensor_free(vision->m_fc1b);
    h3i_gpu_tensor_free(vision->m_fc2w);
    h3i_gpu_tensor_free(vision->m_fc2b);
    TFREE(d_normw, 3);
    TFREE(d_normb, 3);
    TFREE(d_fc1w, 3);
    TFREE(d_fc1b, 3);
    TFREE(d_fc2w, 3);
    TFREE(d_fc2b, 3);
    memset(vision, 0, sizeof *vision);
}

void h3i_vision_out_free(h3i_vision_out *out)
{
    free(out->merged);
    for (int i = 0; i < 3; i++) {
        free(out->deepstack[i]);
        out->deepstack[i] = NULL;
    }
    out->merged = NULL;
}

static void bilinear_pos(const h3i_vision *v, uint32_t row, uint32_t col,
                         uint32_t grid_h, uint32_t grid_w, float *out)
{
    double hv = (double)row * 47.0 / (double)(grid_h - 1);
    double wv = (double)col * 47.0 / (double)(grid_w - 1);
    uint32_t h0 = (uint32_t)floor(hv), w0 = (uint32_t)floor(wv);
    uint32_t h1 = h0 + 1 < 48 ? h0 + 1 : 47;
    uint32_t w1 = w0 + 1 < 48 ? w0 + 1 : 47;
    float dh = (float)(hv - (double)h0), dw = (float)(wv - (double)w0);
    float coef[4] = {(1.0f - dh) * (1.0f - dw), (1.0f - dh) * dw,
                     dh * (1.0f - dw), dh * dw};
    uint32_t idx[4] = {h0 * 48 + w0, h0 * 48 + w1, h1 * 48 + w0, h1 * 48 + w1};
    for (uint32_t c = 0; c < H3I_VISION_HIDDEN; c++) {
        float sum = 0.0f;
        for (int k = 0; k < 4; k++) {
            float term = v->pos_table[(size_t)idx[k] * 1152u + c];
            sum += h3i_bf16_to_f32(
                h3i_bf16_bits(term * h3i_bf16_to_f32(h3i_bf16_bits(coef[k]))));
        }
        out[c] = h3i_bf16_bits(sum);
    }
}

int h3i_vision_encode(const h3i_vision *v, const uint8_t *rgb, uint32_t w,
                      uint32_t h, h3i_vision_out *out, char *error,
                      size_t error_size)
{
    h3i_gpu *gpu = v->gpu;
    if (w % 32 != 0 || h % 32 != 0 || w < 32 || h < 32) {
        h3i_fail(error, error_size, "vision size %ux%u not a multiple of 32",
                 w, h);
        return 0;
    }
    uint32_t grid_h = h / 16, grid_w = w / 16;
    uint32_t P = grid_h * grid_w, M = P / 4;
    memset(out, 0, sizeof *out);
    out->grid_h = grid_h;
    out->grid_w = grid_w;
    out->tokens = M;

    /* Patch rows in merge-window order: c → temporal → py → px. */
    uint16_t *patches = (uint16_t *)malloc((size_t)P * 1536 * 2);
    uint16_t *pos = (uint16_t *)malloc((size_t)P * 1152 * 2);
    uint16_t *rcos = (uint16_t *)malloc((size_t)P * 36 * 2);
    uint16_t *rsin = (uint16_t *)malloc((size_t)P * 36 * 2);
    if (patches == NULL || pos == NULL || rcos == NULL || rsin == NULL) {
        free(patches);
        free(pos);
        free(rcos);
        free(rsin);
        h3i_fail(error, error_size, "out of memory preparing vision patches");
        return 0;
    }
    size_t pr = 0;
    for (uint32_t bh = 0; bh < grid_h / 2; bh++) {
        for (uint32_t bw = 0; bw < grid_w / 2; bw++) {
            for (uint32_t ih = 0; ih < 2; ih++) {
                for (uint32_t iw = 0; iw < 2; iw++) {
                    uint16_t *row = patches + pr * 1536;
                    float *prow = (float *)pos + (size_t)pr * 1152;
                    bilinear_pos(v, 2 * bh + ih, 2 * bw + iw, grid_h, grid_w,
                                 prow);
                    memcpy(pos + pr * 1152, prow, 1152 * 2);
                    for (uint32_t py = 0; py < 16; py++) {
                        for (uint32_t px = 0; px < 16; px++) {
                            uint32_t y = (2 * bh + ih) * 16 + py;
                            uint32_t x = (2 * bw + iw) * 16 + px;
                            for (uint32_t c = 0; c < 3; c++) {
                                float val =
                                    h3i_bf16_to_f32(h3i_bf16_bits(
                                        ((float)rgb[(y * w + x) * 3 + c] /
                                         255.0f) *
                                        2.0f -
                                        1.0f));
                                uint16_t bits = h3i_bf16_bits(val);
                                for (uint32_t t = 0; t < 2; t++) {
                                    row[(c * 2 + t) * 256 + py * 16 + px] =
                                        bits;
                                }
                            }
                        }
                    }
                    float rf = (float)(2 * bh + ih), cf = (float)(2 * bw + iw);
                    for (uint32_t j = 0; j < 18; j++) {
                        float inv = powf(10000.0f, -(float)(2 * j) / 36.0f);
                        float a = rf * inv;
                        rcos[pr * 36 + j] = h3i_bf16_bits(cosf(a));
                        rsin[pr * 36 + j] = h3i_bf16_bits(sinf(a));
                        float b = cf * inv;
                        rcos[pr * 36 + 18 + j] = h3i_bf16_bits(cosf(b));
                        rsin[pr * 36 + 18 + j] = h3i_bf16_bits(sinf(b));
                    }
                    pr++;
                }
            }
        }
    }
    int ok = 1;
    h3i_gpu_tensor *patches_t = h3i_gpu_tensor_from_bf16(gpu, patches,
                                                         (size_t)P * 1536);
    h3i_gpu_tensor *pos_t =
        h3i_gpu_tensor_from_bf16(gpu, pos, (size_t)P * 1152);
    h3i_gpu_tensor *rcos_t =
        h3i_gpu_tensor_from_bf16(gpu, rcos, (size_t)P * 36);
    h3i_gpu_tensor *rsin_t =
        h3i_gpu_tensor_from_bf16(gpu, rsin, (size_t)P * 36);
    free(patches);
    free(pos);
    free(rcos);
    free(rsin);
    h3i_gpu_tensor *hbuf = h3i_gpu_tensor_new_bf16(gpu, (size_t)P * 1152);
    h3i_gpu_tensor *xbuf = h3i_gpu_tensor_new_bf16(gpu, (size_t)P * 1152);
    h3i_gpu_tensor *qkvbuf = h3i_gpu_tensor_new_bf16(gpu, (size_t)P * 3456);
    h3i_gpu_tensor *q = h3i_gpu_tensor_new_bf16(gpu, (size_t)P * 1152);
    h3i_gpu_tensor *k = h3i_gpu_tensor_new_bf16(gpu, (size_t)P * 1152);
    h3i_gpu_tensor *vv = h3i_gpu_tensor_new_bf16(gpu, (size_t)P * 1152);
    h3i_gpu_tensor *attn = h3i_gpu_tensor_new_bf16(gpu, (size_t)P * 1152);
    h3i_gpu_tensor *branch = h3i_gpu_tensor_new_bf16(gpu, (size_t)P * 1152);
    h3i_gpu_tensor *fc1 = h3i_gpu_tensor_new_bf16(gpu, (size_t)P * 4304);
    h3i_gpu_tensor *act = h3i_gpu_tensor_new_bf16(gpu, (size_t)P * 4304);
    h3i_gpu_tensor *merged_t =
        h3i_gpu_tensor_new_bf16(gpu, (size_t)M * 5120);
    h3i_gpu_tensor *ds[3] = {NULL, NULL, NULL};
    for (int i = 0; i < 3; i++) {
        ds[i] = h3i_gpu_tensor_new_bf16(gpu, (size_t)M * 5120);
    }
    if (patches_t == NULL || pos_t == NULL || rcos_t == NULL ||
        rsin_t == NULL || hbuf == NULL || xbuf == NULL || qkvbuf == NULL ||
        q == NULL ||
        k == NULL || vv == NULL || attn == NULL || branch == NULL ||
        fc1 == NULL || act == NULL || merged_t == NULL || ds[0] == NULL ||
        ds[1] == NULL || ds[2] == NULL) {
        ok = 0;
    }
#define VOP(call, label)                                                       \
    do {                                                                       \
        if (ok && !(call)) {                                                   \
            ok = 0;                                                            \
            if (error != NULL && error_size != 0 && error[0] == '\0') {        \
                h3i_fail(error, error_size, "vision %s: %s", (label),          \
                         h3i_gpu_error(gpu));                                  \
            }                                                                  \
        }                                                                      \
    } while (0)
    if (ok) {
        VOP(h3i_gpu_begin(gpu), "begin");
        VOP(h3i_gpu_linear_bf16(gpu, hbuf, patches_t, v->patch_w,
                                v->patch_b, P, 1536, H3I_VISION_HIDDEN),
            "patch embed");
        VOP(h3i_gpu_add_bf16(gpu, hbuf, hbuf, pos_t,
                             (uint32_t)((size_t)P * 1152)),
            "position add");
        for (uint32_t l = 0; ok && l < H3I_VISION_LAYERS; l++) {
            VOP(h3i_gpu_layer_norm_bf16(gpu, xbuf, hbuf, v->norm1w[l],
                                        v->norm1b[l], P, H3I_VISION_HIDDEN,
                                        VIS_EPS),
                "norm1");
            VOP(h3i_gpu_linear_bf16(gpu, qkvbuf, xbuf, v->qkvw[l],
                                    v->qkvb[l], P, H3I_VISION_HIDDEN,
                                    3456),
                "qkv");
            VOP(h3i_gpu_vision_qkv_rope_bf16(gpu, q, k, vv, qkvbuf, rcos_t,
                                             rsin_t, P, H3I_VISION_HEADS,
                                             H3I_VISION_HEAD_DIM,
                                             H3I_VISION_ROPE_HALF),
                "rope");
            VOP(h3i_gpu_sdpa_bf16(gpu, attn, q, k, vv, P, H3I_VISION_HEADS,
                                  H3I_VISION_HEAD_DIM,
                                  1.0f / sqrtf(72.0f)),
                "sdpa");
            VOP(h3i_gpu_linear_bf16(gpu, branch, attn, v->projw[l],
                                    v->projb[l], P, H3I_VISION_HIDDEN,
                                    H3I_VISION_HIDDEN),
                "proj");
            VOP(h3i_gpu_add_bf16(gpu, hbuf, hbuf, branch,
                                 (uint32_t)((size_t)P * 1152)),
                "attn residual");
            VOP(h3i_gpu_layer_norm_bf16(gpu, xbuf, hbuf, v->norm2w[l],
                                        v->norm2b[l], P, H3I_VISION_HIDDEN,
                                        VIS_EPS),
                "norm2");
            VOP(h3i_gpu_linear_bf16(gpu, fc1, xbuf, v->fc1w[l], v->fc1b[l],
                                    P, H3I_VISION_HIDDEN, 4304),
                "fc1");
            VOP(h3i_gpu_gelu_bf16(gpu, act, fc1,
                                  (uint32_t)((size_t)P * 4304), 1),
                "gelu tanh");
            VOP(h3i_gpu_linear_bf16(gpu, branch, act, v->fc2w[l], v->fc2b[l],
                                    P, 4304, H3I_VISION_HIDDEN),
                "fc2");
            VOP(h3i_gpu_add_bf16(gpu, hbuf, hbuf, branch,
                                 (uint32_t)((size_t)P * 1152)),
                "mlp residual");
            if (l == 8 || l == 16 || l == 24) {
                uint32_t i = l == 8 ? 0 : (l == 16 ? 1 : 2);
                VOP(h3i_gpu_layer_norm_bf16(gpu, xbuf, hbuf, v->d_normw[i],
                                            v->d_normb[i], M,
                                            H3I_VISION_MERGED, VIS_EPS),
                    "deepstack norm");
                VOP(h3i_gpu_linear_bf16(gpu, fc1, xbuf, v->d_fc1w[i],
                                        v->d_fc1b[i], M, H3I_VISION_MERGED,
                                        H3I_VISION_MERGED),
                    "deepstack fc1");
                VOP(h3i_gpu_gelu_bf16(gpu, act, fc1,
                                      (uint32_t)((size_t)M * 4608), 0),
                    "gelu erf");
                VOP(h3i_gpu_linear_bf16(gpu, ds[i], act, v->d_fc2w[i],
                                        v->d_fc2b[i], M, H3I_VISION_MERGED,
                                        H3I_VISION_OUT),
                    "deepstack fc2");
            }
        }
        VOP(h3i_gpu_layer_norm_bf16(gpu, xbuf, hbuf, v->m_normw, v->m_normb,
                                    P, H3I_VISION_HIDDEN, VIS_EPS),
            "merger norm");
        VOP(h3i_gpu_linear_bf16(gpu, fc1, xbuf, v->m_fc1w, v->m_fc1b, M,
                                H3I_VISION_MERGED, H3I_VISION_MERGED),
            "merger fc1");
        VOP(h3i_gpu_gelu_bf16(gpu, act, fc1,
                              (uint32_t)((size_t)M * 4608), 0),
            "merger gelu");
        VOP(h3i_gpu_linear_bf16(gpu, merged_t, act, v->m_fc2w, v->m_fc2b, M,
                                H3I_VISION_MERGED, H3I_VISION_OUT),
            "merger fc2");
        VOP(h3i_gpu_submit(gpu), "submit");
    }
#undef VOP
    if (ok) {
        out->merged = (uint16_t *)malloc((size_t)M * 5120 * 2);
        ok = out->merged != NULL;
        if (ok) {
            ok = h3i_gpu_tensor_read_bf16(merged_t, out->merged,
                                          (size_t)M * 5120);
        }
        for (int i = 0; ok && i < 3; i++) {
            out->deepstack[i] = (uint16_t *)malloc((size_t)M * 5120 * 2);
            if (out->deepstack[i] == NULL) {
                ok = 0;
                break;
            }
            ok = h3i_gpu_tensor_read_bf16(ds[i], out->deepstack[i],
                                          (size_t)M * 5120);
        }
    }
    h3i_gpu_tensor_free(patches_t);
    h3i_gpu_tensor_free(pos_t);
    h3i_gpu_tensor_free(rcos_t);
    h3i_gpu_tensor_free(rsin_t);
    h3i_gpu_tensor_free(hbuf);
    h3i_gpu_tensor_free(xbuf);
    h3i_gpu_tensor_free(qkvbuf);
    h3i_gpu_tensor_free(q);
    h3i_gpu_tensor_free(k);
    h3i_gpu_tensor_free(vv);
    h3i_gpu_tensor_free(attn);
    h3i_gpu_tensor_free(branch);
    h3i_gpu_tensor_free(fc1);
    h3i_gpu_tensor_free(act);
    h3i_gpu_tensor_free(merged_t);
    for (int i = 0; i < 3; i++) {
        h3i_gpu_tensor_free(ds[i]);
    }
    if (!ok) {
        h3i_vision_out_free(out);
    }
    return ok;
}
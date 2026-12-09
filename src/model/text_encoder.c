/* Qwen3-VL text encoder (SPEC §4.2): the first 50 of the released 64
 * language layers; output = the residual stream after layer 50, with no
 * final norm. Weights load through the spec weight source and the layer
 * streamer (SPEC §2.7: 50 layers x 11 tensors, always streamed), one
 * layer per command buffer so streamed runs satisfy the acquire ordering
 * contract. */
#include "model/text_encoder.h"

#include "weights/gguf.h"
#include "weights/source.h"
#include "weights/stream.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    TEXT_LAYERS = 50,
    TEXT_VOCAB = 151936,
    TEXT_HIDDEN = 5120,
    TEXT_INTERMEDIATE = 25600,
    TEXT_QUERY_HEADS = 64,
    TEXT_KV_HEADS = 8,
    TEXT_HEAD_DIM = 128,
    TEXT_QUERY_DIM = TEXT_QUERY_HEADS * TEXT_HEAD_DIM,
    TEXT_KV_DIM = TEXT_KV_HEADS * TEXT_HEAD_DIM,
    TEXT_ROPE_HALF = TEXT_HEAD_DIM / 2,
    TEXT_MAX_TOKENS = 65536,
    TEXT_LAYER_WEIGHTS = 11
};

static const float TEXT_RMS_EPSILON = 1e-6f;
static const float TEXT_ROPE_THETA = 5000000.0f;

/* Per-layer weight names, layer-major for the streamer (SPEC §2.7). */
static const char *TEXT_LAYER_SUFFIXES[TEXT_LAYER_WEIGHTS] = {
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "self_attn.o_proj.weight",
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
};

static float round_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    bits &= UINT32_C(0xffff0000);
    memcpy(&value, &bits, sizeof(value));
    return value;
}

typedef struct {
    h3i_gpu_tensor *input_norm;
    h3i_gpu_tensor *query;
    h3i_gpu_tensor *key;
    h3i_gpu_tensor *value;
    h3i_gpu_tensor *query_norm;
    h3i_gpu_tensor *key_norm;
    h3i_gpu_tensor *attention_output;
    h3i_gpu_tensor *post_norm;
    h3i_gpu_tensor *gate;
    h3i_gpu_tensor *up;
    h3i_gpu_tensor *down;
} text_layer_weights;

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int gpu_operation(h3i_gpu *gpu, int ok, char *error,
                         size_t error_size, const char *operation, int layer) {
    if (ok) return 1;
    if (layer >= 0) {
        fail(error, error_size, "Qwen layer %d %s failed: %s", layer,
             operation, h3i_gpu_error(gpu));
    } else {
        fail(error, error_size, "Qwen %s failed: %s", operation,
             h3i_gpu_error(gpu));
    }
    return 0;
}


static void te_probe_row0(h3i_gpu *gpu, h3i_gpu_tensor *t, int layer,
                          const char *label)
{
    if (layer != 6 || getenv("H3I_DEBUG_TE6") == NULL) {
        return;
    }
    uint16_t *row = (uint16_t *)malloc((size_t)TEXT_HIDDEN * sizeof *row);
    if (row == NULL) {
        return;
    }
    double s = 0.0;
    if (h3i_gpu_tensor_read_bf16(t, row, TEXT_HIDDEN)) {
        for (size_t j = 0; j < TEXT_HIDDEN; j++) {
            uint32_t bits = (uint32_t)row[j] << 16;
            float fv;
            memcpy(&fv, &bits, sizeof fv);
            s += (double)fv * fv;
        }
        fprintf(stderr, "DBG L%d %-28s row0 rms %.3f\n", layer, label,
                sqrt(s / (double)TEXT_HIDDEN));
    }
    free(row);
}

static int encode_layer(h3i_gpu *gpu, const text_layer_weights *weight,
                        uint32_t tokens, h3i_gpu_tensor *hidden,
                        h3i_gpu_tensor *norm, h3i_gpu_tensor *query,
                        h3i_gpu_tensor *key, h3i_gpu_tensor *value,
                        h3i_gpu_tensor *attention_heads,
                        h3i_gpu_tensor *attention_output,
                        h3i_gpu_tensor *gate, h3i_gpu_tensor *up,
                        h3i_gpu_tensor *mlp_output,
                        h3i_gpu_tensor *rope_cos, h3i_gpu_tensor *rope_sin,
                        int layer, char *error, size_t error_size) {
#define OP(call, label) do {                                                    \
    if (!gpu_operation(gpu, (call), error, error_size, label, layer)) return 0; \
} while (0)
    OP(h3i_gpu_rms_norm_bf16(gpu, norm, hidden, weight->input_norm,
                             tokens, TEXT_HIDDEN, TEXT_RMS_EPSILON),
       "input RMSNorm");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        te_probe_row0(gpu, norm, 6, "norm");
        h3i_gpu_begin(gpu);
    }
    OP(h3i_gpu_linear_bf16(gpu, query, norm, weight->query, NULL, tokens,
                           TEXT_HIDDEN, TEXT_QUERY_DIM), "query projection");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        te_probe_row0(gpu, query, 6, "q");
        h3i_gpu_begin(gpu);
    }
    OP(h3i_gpu_linear_bf16(gpu, key, norm, weight->key, NULL, tokens,
                           TEXT_HIDDEN, TEXT_KV_DIM), "key projection");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        te_probe_row0(gpu, key, 6, "k");
        h3i_gpu_begin(gpu);
    }
    OP(h3i_gpu_linear_bf16(gpu, value, norm, weight->value, NULL, tokens,
                           TEXT_HIDDEN, TEXT_KV_DIM), "value projection");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        te_probe_row0(gpu, value, 6, "v");
        h3i_gpu_begin(gpu);
    }
    OP(h3i_gpu_head_rms_norm_bf16(gpu, query, weight->query_norm, tokens,
                                  TEXT_QUERY_HEADS, TEXT_HEAD_DIM,
                                  TEXT_RMS_EPSILON), "query RMSNorm");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        te_probe_row0(gpu, query, 6, "qnorm");
        h3i_gpu_begin(gpu);
    }
    OP(h3i_gpu_head_rms_norm_bf16(gpu, key, weight->key_norm, tokens,
                                  TEXT_KV_HEADS, TEXT_HEAD_DIM,
                                  TEXT_RMS_EPSILON), "key RMSNorm");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        te_probe_row0(gpu, key, 6, "knorm");
        h3i_gpu_begin(gpu);
    }
    OP(h3i_gpu_rope_text_bf16(gpu, query, key, rope_cos, rope_sin, tokens,
                              TEXT_QUERY_HEADS, TEXT_KV_HEADS, TEXT_HEAD_DIM),
       "RoPE");
    OP(h3i_gpu_gqa_causal_bf16(gpu, attention_heads, query, key, value, tokens,
                               TEXT_QUERY_HEADS, TEXT_KV_HEADS, TEXT_HEAD_DIM,
                               1.0f / sqrtf((float)TEXT_HEAD_DIM)),
       "causal GQA");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        te_probe_row0(gpu, attention_heads, 6, "gqa");
        h3i_gpu_begin(gpu);
    }
    OP(h3i_gpu_linear_bf16(gpu, attention_output, attention_heads,
                           weight->attention_output, NULL, tokens,
                           TEXT_QUERY_DIM, TEXT_HIDDEN),
       "attention output projection");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        te_probe_row0(gpu, attention_output, 6, "o_proj");
        h3i_gpu_begin(gpu);
    }
    OP(h3i_gpu_add_bf16(gpu, hidden, hidden, attention_output,
                        tokens * TEXT_HIDDEN), "attention residual");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        te_probe_row0(gpu, hidden, 6, "res1");
        h3i_gpu_begin(gpu);
    }
    OP(h3i_gpu_rms_norm_bf16(gpu, norm, hidden, weight->post_norm, tokens,
                             TEXT_HIDDEN, TEXT_RMS_EPSILON),
       "post-attention RMSNorm");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        te_probe_row0(gpu, norm, 6, "postnorm");
        h3i_gpu_begin(gpu);
    }
    OP(h3i_gpu_linear_bf16(gpu, gate, norm, weight->gate, NULL, tokens,
                           TEXT_HIDDEN, TEXT_INTERMEDIATE), "MLP gate");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        te_probe_row0(gpu, gate, 6, "gate");
        h3i_gpu_begin(gpu);
    }
    OP(h3i_gpu_linear_bf16(gpu, up, norm, weight->up, NULL, tokens,
                           TEXT_HIDDEN, TEXT_INTERMEDIATE), "MLP up");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        for (int wk = 0; wk < 2; wk++) {
            h3i_gpu_tensor *t = wk == 0 ? gate : up;
            uint16_t *buf = (uint16_t *)malloc(
                (size_t)tokens * TEXT_INTERMEDIATE * 2);
            if (buf != NULL && h3i_gpu_tensor_read_bf16(
                    t, buf, (size_t)tokens * TEXT_INTERMEDIATE)) {
                double mx = 0; uint64_t mi = 0;
                for (uint64_t j = 0; j < TEXT_INTERMEDIATE; j++) {
                    uint32_t b = (uint32_t)buf[j] << 16;
                    float f; memcpy(&f, &b, sizeof f);
                    if (fabs((double)f) > mx) { mx = fabs((double)f); mi = j; }
                }
                fprintf(stderr, "DBG L6 %s row0 full max %.4g at %llu\n",
                        wk == 0 ? "gate" : "up", mx,
                        (unsigned long long)mi);
            }
            free(buf);
        }
        h3i_gpu_begin(gpu);
    }
    OP(h3i_gpu_silu_mul_bf16(gpu, gate, gate, up,
                             tokens * TEXT_INTERMEDIATE), "fused SwiGLU");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        te_probe_row0(gpu, gate, 6, "swiglu");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        uint16_t *rw = (uint16_t *)malloc(
            (size_t)tokens * TEXT_INTERMEDIATE * 2);
        if (rw != NULL && h3i_gpu_tensor_read_bf16(gate, rw,
                                                   (size_t)tokens * TEXT_INTERMEDIATE)) {
            double mx = 0; uint64_t mi = 0;
            for (uint64_t j = 0; j < TEXT_INTERMEDIATE; j++) {
                uint32_t b = (uint32_t)rw[j] << 16;
                float f; memcpy(&f, &b, sizeof f);
                if (fabs((double)f) > mx) { mx = fabs((double)f); mi = j; }
            }
            fprintf(stderr, "DBG L6 swiglu row0 max %.4g at %llu\n", mx,
                    (unsigned long long)mi);
            {
                double r0 = 0, r4 = 0;
                for (uint64_t j = 0; j < TEXT_INTERMEDIATE; j++) {
                    uint32_t b = (uint32_t)rw[j] << 16;
                    float f; memcpy(&f, &b, sizeof f);
                    r0 += (double)f * f;
                }
                for (uint64_t j = 0; j < TEXT_INTERMEDIATE; j++) {
                    uint32_t b = (uint32_t)rw[(uint64_t)4 * TEXT_INTERMEDIATE + j] << 16;
                    float f; memcpy(&f, &b, sizeof f);
                    r4 += (double)f * f;
                }
                fprintf(stderr, "DBG L6 gate row0 rms %.4f row4 rms %.4f tail:",
                        sqrt(r0 / TEXT_INTERMEDIATE), sqrt(r4 / TEXT_INTERMEDIATE));
                for (uint64_t j = 24376; j < 24386; j++) {
                    uint32_t b = (uint32_t)rw[j] << 16;
                    float f; memcpy(&f, &b, sizeof f);
                    fprintf(stderr, " %.4g", (double)f);
                }
                fputc('\n', stderr);
            }
        }
        free(rw);
        uint16_t *ro = (uint16_t *)malloc(
            (size_t)TEXT_HIDDEN * 2);
        if (ro != NULL && h3i_gpu_tensor_read_bf16(mlp_output, ro,
                                                   TEXT_HIDDEN)) {
            double mx = 0; uint64_t mi = 0;
            for (uint64_t j = 0; j < TEXT_HIDDEN; j++) {
                uint32_t b = (uint32_t)ro[j] << 16;
                float f; memcpy(&f, &b, sizeof f);
                if (fabs((double)f) > mx) { mx = fabs((double)f); mi = j; }
            }
            fprintf(stderr, "DBG L6 down row0 max %.4g at %llu\n", mx,
                    (unsigned long long)mi);
        }
        free(ro);
    }
        h3i_gpu_begin(gpu);
    }
    OP(h3i_gpu_linear_bf16(gpu, mlp_output, gate, weight->down, NULL, tokens,
                           TEXT_INTERMEDIATE, TEXT_HIDDEN), "MLP down");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        te_probe_row0(gpu, mlp_output, 6, "down");
        h3i_gpu_begin(gpu);
    }
    OP(h3i_gpu_add_bf16(gpu, hidden, hidden, mlp_output,
                        tokens * TEXT_HIDDEN), "MLP residual");
    if (layer == 6 && getenv("H3I_DEBUG_TE6")) {
        h3i_gpu_submit(gpu);
        te_probe_row0(gpu, hidden, 6, "res2");
        h3i_gpu_begin(gpu);
    }
#undef OP
    return 1;
}

void h3i_text_embedding_free(h3i_text_embedding *embedding) {
    if (!embedding) return;
    free(embedding->values);
    free(embedding->tags);
    memset(embedding, 0, sizeof(*embedding));
}

static int text_encode_bf16_impl(
                        const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        const h3i_text_vision_span *spans, size_t span_count,
                        const uint32_t *position_ids, const uint8_t *tags,
                        int layer_count,
                        h3i_text_progress progress, void *progress_opaque,
                        h3i_text_embedding *output,
                        char *error, size_t error_size) {
    if (!weight_directory || !shader_source_path || !token_ids ||
        token_count == 0 || token_count > TEXT_MAX_TOKENS ||
        layer_count < 1 || layer_count > TEXT_LAYERS) {
        fail(error, error_size, "invalid Qwen encode request");
        return 0;
    }
    size_t span_cursor = 0;
    for (size_t index = 0; index < span_count; index++) {
        const h3i_text_vision_span *span = &spans[index];
        if (!span->tokens || span->start < span_cursor ||
            span->start > token_count || span->tokens > token_count - span->start ||
            !span->embeddings || !span->deepstack[0] || !span->deepstack[1] ||
            !span->deepstack[2]) {
            fail(error, error_size, "invalid Qwen vision presentation span");
            return 0;
        }
        span_cursor = span->start + span->tokens;
    }

    h3i_source source;
    memset(&source, 0, sizeof source);
    if (!h3i_source_add(&source, weight_directory, error, error_size)) {
        return 0;
    }
    h3i_gpu *gpu = h3i_gpu_create(shader_source_path, error, error_size);
    if (!gpu) {
        h3i_source_free(&source);
        return 0;
    }
    h3i_gpu_profile_set_label(gpu, "Qwen text encoder");
    uint32_t tokens = (uint32_t)token_count;
    size_t hidden_count = token_count * TEXT_HIDDEN;
    size_t query_count = token_count * TEXT_QUERY_DIM;
    size_t kv_count = token_count * TEXT_KV_DIM;
    size_t intermediate_count = token_count * TEXT_INTERMEDIATE;

    float *cosines = malloc(token_count * TEXT_ROPE_HALF * sizeof(*cosines));
    float *sines = malloc(token_count * TEXT_ROPE_HALF * sizeof(*sines));
    if (!cosines || !sines) {
        fail(error, error_size, "out of memory allocating Qwen RoPE tables");
        free(cosines);
        free(sines);
        h3i_gpu_free(gpu);
        h3i_source_free(&source);
        return 0;
    }
    float inverse_frequency[TEXT_ROPE_HALF];
    for (size_t index = 0; index < TEXT_ROPE_HALF; index++) {
        inverse_frequency[index] = 1.0f /
            powf(TEXT_ROPE_THETA,
                 (float)(index * 2) / (float)TEXT_HEAD_DIM);
    }
    for (size_t position = 0; position < token_count; position++) {
        for (size_t index = 0; index < TEXT_ROPE_HALF; index++) {
            size_t axis = 0;
            if (position_ids && index < 60 && index % 3 == 1) axis = 1;
            else if (position_ids && index < 60 && index % 3 == 2) axis = 2;
            float coordinate = position_ids ?
                (float)position_ids[axis * token_count + position] :
                (float)position;
            float angle = coordinate * inverse_frequency[index];
            float cosine = cosf(angle);
            float sine = sinf(angle);
            /* The explicit Qwen mRoPE path casts its tables to the BF16
             * embedding dtype. Keep F32 storage for the fused Metal kernel,
             * but pin the values to that same operation boundary. */
            cosines[position * TEXT_ROPE_HALF + index] =
                position_ids ? round_bf16(cosine) : cosine;
            sines[position * TEXT_ROPE_HALF + index] =
                position_ids ? round_bf16(sine) : sine;
        }
    }

    h3i_gpu_tensor *ids = h3i_gpu_tensor_from_u32(gpu, token_ids, token_count);
    h3i_gpu_tensor *rope_cos = h3i_gpu_tensor_from_f32(
        gpu, cosines, token_count * TEXT_ROPE_HALF);
    h3i_gpu_tensor *rope_sin = h3i_gpu_tensor_from_f32(
        gpu, sines, token_count * TEXT_ROPE_HALF);
    free(cosines);
    free(sines);
    h3i_gpu_tensor *hidden = h3i_gpu_tensor_new_bf16(gpu, hidden_count);
    h3i_gpu_tensor *norm = h3i_gpu_tensor_new_bf16(gpu, hidden_count);
    h3i_gpu_tensor *query = h3i_gpu_tensor_new_bf16(gpu, query_count);
    h3i_gpu_tensor *key = h3i_gpu_tensor_new_bf16(gpu, kv_count);
    h3i_gpu_tensor *value = h3i_gpu_tensor_new_bf16(gpu, kv_count);
    h3i_gpu_tensor *attention_heads = h3i_gpu_tensor_new_bf16(gpu, query_count);
    h3i_gpu_tensor *attention_output = h3i_gpu_tensor_new_bf16(gpu, hidden_count);
    h3i_gpu_tensor *gate = h3i_gpu_tensor_new_bf16(gpu, intermediate_count);
    h3i_gpu_tensor *up = h3i_gpu_tensor_new_bf16(gpu, intermediate_count);
    h3i_gpu_tensor *mlp_output = h3i_gpu_tensor_new_bf16(gpu, hidden_count);
    h3i_gpu_tensor *deepstack[3] = {NULL, NULL, NULL};
    if (span_count) {
        uint16_t *values = calloc(hidden_count, sizeof(*values));
        if (!values) {
            fail(error, error_size, "out of memory packing Qwen deepstack rows");
            goto cleanup;
        }
        for (size_t layer = 0; layer < 3; layer++) {
            memset(values, 0, hidden_count * sizeof(*values));
            for (size_t index = 0; index < span_count; index++) {
                const h3i_text_vision_span *span = &spans[index];
                memcpy(values + span->start * TEXT_HIDDEN,
                       span->deepstack[layer],
                       span->tokens * TEXT_HIDDEN * sizeof(*values));
            }
            deepstack[layer] = h3i_gpu_tensor_from_bf16(gpu, values,
                                                        hidden_count);
        }
        free(values);
    }
    h3i_gpu_tensor *activations[] = {
        ids, rope_cos, rope_sin, hidden, norm, query, key, value,
        attention_heads, attention_output, gate, up, mlp_output,
        deepstack[0], deepstack[1], deepstack[2]
    };
    int ok = 1;
    for (size_t index = 0; index < sizeof(activations) / sizeof(*activations);
         index++) {
        if (!activations[index] && (index < 13 || span_count)) ok = 0;
    }
    if (!ok) {
        fail(error, error_size, "cannot allocate Qwen activations: %s",
             h3i_gpu_error(gpu));
        goto cleanup;
    }

    /* Embedding gather: conversion-capable load inside an open command
     * buffer (SPEC §4.4), then the lookup. */
    h3i_gpu_tensor *embedding_weight = NULL;
    ok = gpu_operation(gpu, h3i_gpu_begin(gpu), error, error_size,
                       "embedding begin", -1);
    if (ok) {
        embedding_weight = h3i_source_load(
            &source, gpu, "model.language_model.embed_tokens.weight",
            H3I_TYPE_BF16, (uint64_t)TEXT_VOCAB * TEXT_HIDDEN,
            error, error_size);
        if (!embedding_weight) ok = 0;
    }
    if (ok) {
        ok = gpu_operation(
            gpu, h3i_gpu_embedding_bf16(gpu, hidden, embedding_weight, ids,
                                         tokens, TEXT_VOCAB, TEXT_HIDDEN),
            error, error_size, "embedding lookup", -1);
    }
    if (ok) {
        ok = gpu_operation(gpu, h3i_gpu_submit(gpu), error, error_size,
                           "embedding stream submit", -1);
    }
    h3i_gpu_tensor_free(embedding_weight);
    if (ok) {
        for (size_t index = 0; index < span_count; index++) {
            const h3i_text_vision_span *span = &spans[index];
            if (!h3i_gpu_tensor_write_bf16_range(
                    hidden, span->start * TEXT_HIDDEN, span->embeddings,
                    span->tokens * TEXT_HIDDEN)) {
                fail(error, error_size, "cannot splice Qwen vision embeddings");
                ok = 0;
                break;
            }
        }
    }

    /* Layer streamer: 50 x 11 tensors, always streamed (SPEC §2.7). */
    static char names_buf[TEXT_LAYERS][TEXT_LAYER_WEIGHTS][160];
    const char *names[TEXT_LAYERS * TEXT_LAYER_WEIGHTS];
    for (int l = 0; l < TEXT_LAYERS; l++) {
        for (int k = 0; k < TEXT_LAYER_WEIGHTS; k++) {
            snprintf(names_buf[l][k], sizeof names_buf[l][k],
                     "model.language_model.layers.%d.%s", l,
                     TEXT_LAYER_SUFFIXES[k]);
            names[l * TEXT_LAYER_WEIGHTS + k] = names_buf[l][k];
        }
    }
    int te_resident = getenv("H3I_TE_RESIDENT") != NULL;
    h3i_stream *stream = h3i_stream_create(gpu, &source, names, TEXT_LAYERS,
                                           TEXT_LAYER_WEIGHTS, te_resident,
                                           0, error, error_size);
    if (!stream) {
        ok = 0;
        goto cleanup;
    }
    for (int layer = 0; layer < layer_count && ok; layer++) {
        h3i_gpu_tensor *w[TEXT_LAYER_WEIGHTS] = {NULL};
        text_layer_weights weight;
        ok = gpu_operation(gpu, h3i_gpu_begin(gpu), error, error_size,
                           "layer stream begin", layer);
        if (ok) {
            ok = h3i_stream_acquire(stream, (size_t)layer, w, error,
                                    error_size);
        }
        if (ok && layer == 6 && getenv("H3I_DEBUG_TE6_FULL")) {
            {
                const h3i_tensor_rec *rec =
                    h3i_source_find(&source, "model.language_model.layers.6.mlp.down_proj.weight");
                uint64_t n = rec ? rec->elements : 0;
                uint16_t *bu = (uint16_t *)malloc(n * 2);
                float *cpu = h3i_source_read_f32(
                    &source, "model.language_model.layers.6.mlp.down_proj.weight",
                    0, error, error_size);
                if (bu && cpu && rec && h3i_gpu_tensor_read_bf16(w[10], bu, n)) {
                    uint64_t rows = n / 25600;
                    double worst_gpu = 0, worst_cpu = 0;
                    uint64_t worst_row = 0;
                    for (uint64_t r = 0; r < rows; r++) {
                        double mg = 0, mc = 0;
                        for (uint64_t j = 0; j < 25600; j++) {
                            uint32_t bits = (uint32_t)bu[r * 25600 + j] << 16;
                            float fv;
                            memcpy(&fv, &bits, sizeof fv);
                            double a = fabs((double)fv);
                            double b = fabs((double)cpu[r * 25600 + j]);
                            if (a > mg) mg = a;
                            if (b > mc) mc = b;
                        }
                        if (mg > worst_gpu) { worst_gpu = mg; worst_row = r; }
                        if (mc > worst_cpu) worst_cpu = mc;
                    }
                    fprintf(stderr, "DBG L6 down slot vs cpu: worst row max gpu %.4f (row %llu) cpu %.4f\n",
                            worst_gpu, (unsigned long long)worst_row, worst_cpu);
                    double m0 = 0, m1 = 0;
                    uint64_t ndiff = 0, first = n;
                    for (uint64_t j = 0; j < n; j++) {
                        uint32_t bits = (uint32_t)bu[j] << 16;
                        float fv;
                        memcpy(&fv, &bits, sizeof fv);
                        double a = fabs((double)fv);
                        if (j < n / 2) { if (a > m0) m0 = a; }
                        else { if (a > m1) m1 = a; }
                        uint32_t cb;
                        float cf = cpu[j];
                        uint32_t fb;
                        memcpy(&fb, &cf, sizeof fb);
                        uint16_t want = (uint16_t)((fb + 0x7FFFu + ((fb >> 16) & 1u)) >> 16);
                        if (bu[j] != want) {
                            if (first == n) first = j;
                            ndiff++;
                        }
                    }
                    fprintf(stderr, "DBG L6 down halves max %.4f / %.4f  ndiff %llu first %llu\n",
                            m0, m1, (unsigned long long)ndiff,
                            (unsigned long long)first);
                    {
                        float *cpu5 = h3i_source_read_f32(
                            &source,
                            "model.language_model.layers.5.mlp.down_proj.weight",
                            0, error, error_size);
                        if (cpu5) {
                            uint64_t d5 = 0, d5first = n;
                            for (uint64_t j = 0; j < n; j++) {
                                float cf = cpu5[j];
                                uint32_t fb;
                                memcpy(&fb, &cf, sizeof fb);
                                uint16_t want =
                                    (uint16_t)((fb + 0x7FFFu +
                                                ((fb >> 16) & 1u)) >> 16);
                                if (bu[j] != want) {
                                    if (d5first == n) d5first = j;
                                    d5++;
                                }
                            }
                            fprintf(stderr,
                                    "DBG L6 slot vs L5 cpu: ndiff %llu first %llu\n",
                                    (unsigned long long)d5,
                                    (unsigned long long)d5first);
                        }
                        free(cpu5);
                    }
                }
                free(bu);
                free(cpu);
            }
        }
        if (ok && layer == 6 && getenv("H3I_DEBUG_TE6")) {
            /* Compare the streamed slot contents against sane stats. */
            for (int wk = 8; wk <= 10; wk++) {
                uint16_t *buf = (uint16_t *)malloc(4096 * 2);
                if (buf != NULL && h3i_gpu_tensor_read_bf16(w[wk], buf, 4096)) {
                    double s = 0.0, m = 0.0;
                    for (int j = 0; j < 4096; j++) {
                        uint32_t bits = (uint32_t)buf[j] << 16;
                        float fv;
                        memcpy(&fv, &bits, sizeof fv);
                        s += (double)fv * fv;
                        if (fabs(fv) > m) m = fabs(fv);
                    }
                    fprintf(stderr, "DBG L6 slot[%d] first4096 rms %.4f max %.4f\n",
                            wk, sqrt(s / 4096), m);
                }
                free(buf);
            }
        }
        if (ok) {
            weight.input_norm = w[0];
            weight.query = w[1];
            weight.key = w[2];
            weight.value = w[3];
            weight.query_norm = w[4];
            weight.key_norm = w[5];
            weight.attention_output = w[6];
            weight.post_norm = w[7];
            weight.gate = w[8];
            weight.up = w[9];
            weight.down = w[10];
            ok = encode_layer(gpu, &weight, tokens, hidden, norm, query,
                              key, value, attention_heads, attention_output,
                              gate, up, mlp_output, rope_cos, rope_sin,
                              layer, error, error_size);
        }
        if (ok && layer < 3 && span_count) {
            ok = gpu_operation(gpu, h3i_gpu_add_bf16(
                                   gpu, hidden, hidden, deepstack[layer],
                                   tokens * TEXT_HIDDEN),
                               error, error_size, "deepstack residual",
                               layer);
        }
        if (ok) {
            ok = gpu_operation(gpu, h3i_gpu_submit(gpu), error, error_size,
                               "layer stream submit", layer);
        }
        if (ok && layer == 6 && getenv("H3I_DEBUG_TE")) {
            /* post-submit: decode commands have executed; compare the
             * MLP weight slots against CPU decodes element-wise. */
            for (int wk = 8; wk <= 10; wk++) {
                const char *nm[3] = {
                    "model.language_model.layers.6.mlp.gate_proj.weight",
                    "model.language_model.layers.6.mlp.up_proj.weight",
                    "model.language_model.layers.6.mlp.down_proj.weight"};
                const h3i_tensor_rec *rec = h3i_source_find(&source, nm[wk - 8]);
                uint64_t n = rec ? rec->elements : 0;
                uint16_t *bu = (uint16_t *)malloc(n * 2);
                float *cpu = h3i_source_read_f32(&source, nm[wk - 8], 0,
                                                 error, error_size);
                if (bu && cpu && rec &&
                    h3i_gpu_tensor_read_bf16(w[wk], bu, n)) {
                    uint64_t nd = 0, first = n;
                    double mx = 0;
                    for (uint64_t j = 0; j < n; j++) {
                        uint32_t b = (uint32_t)bu[j] << 16;
                        float fv;
                        memcpy(&fv, &b, sizeof fv);
                        if (fabs((double)fv) > mx) mx = fabs((double)fv);
                        float cf = cpu[j];
                        uint32_t fb;
                        memcpy(&fb, &cf, sizeof fb);
                        uint16_t want = (uint16_t)((fb + 0x7FFFu +
                                                    ((fb >> 16) & 1u)) >> 16);
                        if (bu[j] != want) {
                            if (first == n) first = j;
                            nd++;
                        }
                    }
                    fprintf(stderr, "DBG L6 post-submit slot[%d] vs cpu: ndiff %llu first %llu max %.4g\n",
                            wk, (unsigned long long)nd,
                            (unsigned long long)first, mx);
                }
                free(bu);
                free(cpu);
            }
        }
        if (ok && getenv("H3I_DEBUG_TE")) {
            uint16_t *row = (uint16_t *)malloc(
                (size_t)TEXT_HIDDEN * sizeof *row);
            if (row != NULL &&
                h3i_gpu_tensor_read_bf16(hidden, row, TEXT_HIDDEN)) {
                double s = 0.0;
                for (size_t j = 0; j < TEXT_HIDDEN; j++) {
                    uint32_t bits = (uint32_t)row[j] << 16;
                    float fv;
                    memcpy(&fv, &bits, sizeof fv);
                    s += (double)fv * fv;
                }
                fprintf(stderr, "DBG TE layer %d row0 rms %.3f\n", layer,
                        sqrt(s / (double)TEXT_HIDDEN));
            }
            free(row);
        }
        if (ok && progress) progress(layer + 1, TEXT_LAYERS, progress_opaque);
    }
    h3i_stream_free(stream);

    if (ok) {
        output->values = malloc(hidden_count * sizeof(*output->values));
        if (!output->values) {
            fail(error, error_size, "out of memory reading Qwen output");
            ok = 0;
            goto cleanup;
        }
        if (!h3i_gpu_tensor_read_bf16(hidden, output->values, hidden_count) ||
            !h3i_gpu_get_stats(gpu, &output->gpu_stats)) {
            h3i_text_embedding_free(output);
            fail(error, error_size, "cannot read completed Qwen output");
            ok = 0;
            goto cleanup;
        }
        output->tokens = token_count;
        output->width = TEXT_HIDDEN;
        if (tags) {
            output->tags = malloc(token_count * sizeof(*output->tags));
            if (!output->tags) {
                h3i_text_embedding_free(output);
                fail(error, error_size, "out of memory reading Qwen tags");
                ok = 0;
                goto cleanup;
            }
            memcpy(output->tags, tags, token_count * sizeof(*output->tags));
        }
    }

cleanup:
    for (size_t index = 0; index < sizeof(activations) / sizeof(*activations);
         index++) {
        h3i_gpu_tensor_free(activations[index]);
    }
    h3i_gpu_free(gpu);
    h3i_source_free(&source);
    return ok;
}

int h3i_text_encode_bf16(const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        h3i_text_progress progress, void *progress_opaque,
                        h3i_text_embedding *output,
                        char *error, size_t error_size) {
    return text_encode_bf16_impl(
        weight_directory, shader_source_path, token_ids, token_count,
        NULL, 0, NULL, NULL, TEXT_LAYERS, progress, progress_opaque,
        output, error, error_size);
}

int h3i_text_encode_multimodal_bf16(
                        const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        const h3i_text_vision_span *spans, size_t span_count,
                        const uint32_t *position_ids, const uint8_t *tags,
                        h3i_text_progress progress, void *progress_opaque,
                        h3i_text_embedding *output,
                        char *error, size_t error_size) {
    if (!spans || !span_count || !position_ids || !tags) {
        if (output) memset(output, 0, sizeof(*output));
        fail(error, error_size, "multimodal Qwen presentation is incomplete");
        return 0;
    }
    return text_encode_bf16_impl(
        weight_directory, shader_source_path, token_ids, token_count,
        spans, span_count, position_ids, tags, TEXT_LAYERS,
        progress, progress_opaque, output, error, error_size);
}

int h3i_text_encode_multimodal_layers_bf16(
                        const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        const h3i_text_vision_span *spans, size_t span_count,
                        const uint32_t *position_ids, const uint8_t *tags,
                        int layer_count,
                        h3i_text_progress progress, void *progress_opaque,
                        h3i_text_embedding *output,
                        char *error, size_t error_size) {
    if (!spans || !span_count || !position_ids || !tags) {
        if (output) memset(output, 0, sizeof(*output));
        fail(error, error_size, "multimodal Qwen presentation is incomplete");
        return 0;
    }
    return text_encode_bf16_impl(
        weight_directory, shader_source_path, token_ids, token_count,
        spans, span_count, position_ids, tags, layer_count,
        progress, progress_opaque, output, error, error_size);
}
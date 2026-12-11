/* Internal DiT state (SPEC part 3 "Source of truth" lists this header). */
#ifndef H3I_MODEL_DIT_INTERNAL_H
#define H3I_MODEL_DIT_INTERNAL_H

#include "gpu/gpu.h"
#include "model/layout.h"
#include "model/modulation.h"
#include "weights/source.h"
#include "weights/stream.h"

#include <stddef.h>
#include <stdint.h>

/* Model constants (SPEC §3.1). modulation.h/layout.h already define
 * H3I_DIT_HIDDEN, H3I_DIT_BLOCKS, H3I_STEPS, H3I_VIDEO_PATCH. */
#define DIT_TEXT_DIM 5120u        /* Qwen3-VL hidden (DiT input width) */
#define DIT_VIDEO_PATCH H3I_VIDEO_PATCH   /* 96 = 24 latent channels x 2x2 */
#define DIT_HEADS 56u
#define DIT_HEAD_DIM 128u
#define DIT_INNER (DIT_HEADS * DIT_HEAD_DIM)   /* 7168 */
#define DIT_FFN 14336u
#define DIT_ROPE_HALF 48u         /* 3 axes x 16 freqs; 96 of 128 rotated */
#define DIT_SLOTS 6u              /* AdaLN slots per block */
#define DIT_FINAL_SLOTS 2u        /* final-layer slots (no modality axis) */
#define DIT_EPS 1e-5f             /* norm eps everywhere in the DiT */
#define DIT_ATTN_SCALE (1.0f / sqrtf((float)DIT_HEAD_DIM))
#define DIT_REFINER_BLOCKS 2u

/* Per-block resident small weights (SPEC §8.1). The four big matrices
 * (qkv_proj, out_proj, fc1, fc2) come from the streamer. */
typedef struct {
    h3i_gpu_tensor *norm1;        /* [5376] BF16 */
    h3i_gpu_tensor *norm2;        /* [5376] BF16 */
    h3i_gpu_tensor *q_norm;       /* [128] BF16 */
    h3i_gpu_tensor *k_norm;       /* [128] BF16 */
} h3i_dit_small;

struct h3i_ane_ctx; /* SPEC §5 Neural Engine path (NULL = GPU) */

typedef struct h3i_dit {
    h3i_gpu *gpu;
    const h3i_source *source;
    const h3i_layout *layout;
    const h3i_schedule *schedule;
    int has_references;
    int qkv_grouped;              /* SPEC §3.9: official grouped / GGUF chunked */
    int streamed;

    uint32_t *maps_host;          /* canonical row/final maps for repair */
    uint32_t *maps_final_host;
    h3i_modulation *mod;          /* owns the GPU modulation tables */
    h3i_heads heads;              /* host F32 [6][96][5376] + bias [6][96] */
    h3i_stream *stream;           /* 50 layers x 4 big matrices */

    h3i_gpu_tensor *rope_cos, *rope_sin;       /* [sequence][48] BF16 */
    h3i_gpu_tensor *row_maps[H3I_STEPS];       /* [sequence] u32 per step */
    h3i_gpu_tensor *final_maps[H3I_STEPS];     /* [target_rows] u32 per step */

    h3i_dit_small blocks[H3I_DIT_BLOCKS];

    h3i_gpu_tensor *condition_w, *condition_b; /* [5376,5120] / [5376] BF16 */
    h3i_gpu_tensor *patch_w, *patch_b;         /* [5376,96] / [5376] F32 */
    h3i_gpu_tensor *final_norm;                /* [5376] BF16 */

    /* activations, sized at load from the layout */
    h3i_gpu_tensor *hidden;       /* [sequence][5376] BF16 */
    h3i_gpu_tensor *mod_att, *mod_mlp;         /* [sequence][5376] BF16 */
    h3i_gpu_tensor *qkv;          /* [sequence][3*7168] BF16 */
    h3i_gpu_tensor *query, *key, *value, *attn;/* [sequence][7168] BF16 */
    h3i_gpu_tensor *branch, *mlp_out;          /* [sequence][5376] BF16 */
    h3i_gpu_tensor *fc1_out;      /* [sequence][2*14336] BF16 */
    h3i_gpu_tensor *activated;    /* [sequence][14336] BF16 */
    h3i_gpu_tensor *img;          /* [ref+target rows][96] F32 */
    h3i_gpu_tensor *refined;      /* [text_rows][5376] BF16 */
    h3i_gpu_tensor *refiner_norm;   /* token_refiner.final_norm.weight */
    h3i_gpu_tensor *final_out;    /* [target_rows][5376] BF16 */
    h3i_gpu_tensor *final_f32;    /* [target_rows][5376] F32 */
    h3i_gpu_tensor *v_out;        /* [target_rows][96] F32 */

    /* token-refiner scratch (SPEC §3.8; block weights load per refine) */
    h3i_gpu_tensor *r_norm, *r_qkv;
    h3i_gpu_tensor *r_query, *r_key, *r_value, *r_attn;
    h3i_gpu_tensor *r_branch, *r_fc1, *r_act;

    struct h3i_ane_ctx *ane;      /* SPEC §5: NE ctx or NULL */

    h3i_dit_progress progress;
    void *progress_opaque;
} h3i_dit;

#endif /* H3I_MODEL_DIT_INTERNAL_H */
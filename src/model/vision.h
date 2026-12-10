/* h3-image — Qwen3-VL vision tower (SPEC §4.3): patchify, bilinear position
 * embedding, 2D vision RoPE, 27 pre-norm blocks and the 2×2 mergers that
 * produce merged text-width embeddings plus three deepstack taps. */
#ifndef H3I_MODEL_VISION_H
#define H3I_MODEL_VISION_H

#include "gpu/gpu.h"
#include "weights/source.h"

#include <stddef.h>
#include <stdint.h>

#define H3I_VISION_HIDDEN 1152u
#define H3I_VISION_LAYERS 27u
#define H3I_VISION_HEADS 16u
#define H3I_VISION_HEAD_DIM 72u
#define H3I_VISION_ROPE_HALF 36u
#define H3I_VISION_FFN 4304u
#define H3I_VISION_MERGED 4608u
#define H3I_VISION_OUT 5120u

typedef struct {
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t tokens; /* merged token count M */
    uint16_t *merged;            /* [M, 5120] BF16 */
    uint16_t *deepstack[3];      /* [M, 5120] BF16 each */
} h3i_vision_out;

typedef struct {
    h3i_gpu *gpu;
    /* patch embed + position table (host F32 copy for bilinear) */
    h3i_gpu_tensor *patch_w, *patch_b;
    float *pos_table; /* [48*48, 1152] F32 */
    /* per-block weights */
    h3i_gpu_tensor *norm1w[H3I_VISION_LAYERS], *norm1b[H3I_VISION_LAYERS],
        *norm2w[H3I_VISION_LAYERS], *norm2b[H3I_VISION_LAYERS],
        *qkvw[H3I_VISION_LAYERS], *qkvb[H3I_VISION_LAYERS],
        *projw[H3I_VISION_LAYERS], *projb[H3I_VISION_LAYERS],
        *fc1w[H3I_VISION_LAYERS], *fc1b[H3I_VISION_LAYERS],
        *fc2w[H3I_VISION_LAYERS], *fc2b[H3I_VISION_LAYERS];
    /* mergers */
    h3i_gpu_tensor *m_normw, *m_normb, *m_fc1w, *m_fc1b, *m_fc2w, *m_fc2b;
    h3i_gpu_tensor *d_normw[3], *d_normb[3], *d_fc1w[3], *d_fc1b[3],
        *d_fc2w[3], *d_fc2b[3];
} h3i_vision;

int h3i_vision_load(h3i_gpu *gpu, const h3i_source *source,
                    h3i_vision *vision, char *error, size_t error_size);
/* rgb: [h][w][3] uint8, w and h multiples of 32. */
int h3i_vision_encode(const h3i_vision *vision, const uint8_t *rgb,
                      uint32_t w, uint32_t h, h3i_vision_out *out,
                      char *error, size_t error_size);
void h3i_vision_out_free(h3i_vision_out *out);
void h3i_vision_free(h3i_vision *vision);

#endif /* H3I_MODEL_VISION_H */
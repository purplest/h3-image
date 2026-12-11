/* DiT driver (SPEC part 3). One forward per step: AdaLN → spec-exact
 * QKV + q/k norm + 3-axis RoPE → full bidirectional SDPA → out proj →
 * gated residual → AdaLN → SwiGLU MLP → gated residual (SPEC §3.10).
 * The four big matrices per block come from the layer streamer (50 x 4,
 * resident or SSD); the forward path is identical in both modes, so
 * streamed and resident runs are bit-identical (SPEC §1.4 rule 7, A7).
 *
 * Debug env vars of SPEC §3.15 (H3I_CAPTURE, H3I_RANGE) are not yet
 * implemented; they do not affect the acceptance gates. */
#include "model/dit.h"

#include "app/error.h"
#include "io/host.h"
#include "model/dit_ane.h"
#include "model/dit_internal.h"
#include "weights/gguf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void tfree(h3i_gpu_tensor **t)
{
    if (t != NULL && *t != NULL) {
        h3i_gpu_tensor_free(*t);
        *t = NULL;
    }
}

static h3i_gpu_tensor *load_res(h3i_dit *d, const char *name, int dtype,
                                uint64_t elements, char *error,
                                size_t error_size)
{
    return h3i_source_load(d->source, d->gpu, name, dtype, elements,
                           error, error_size);
}

/* GPU-op wrapper: records the label + GPU error message on failure. */
#define TRY(call, label)                                                      \
    do {                                                                      \
        if (!ok) {                                                            \
            goto done;                                                        \
        }                                                                     \
        ok = (call);                                                          \
        if (!ok) {                                                            \
            if (error != NULL && *error == '\0') {                            \
                h3i_fail(error, error_size, "%s: %s", (label),                \
                         h3i_gpu_error(d->gpu));                              \
            }                                                                 \
            goto done;                                                        \
        }                                                                     \
    } while (0)

/* One token-refiner block (SPEC §3.8): plain pre-norm, no AdaLN, no RoPE
 * (rope_half = 0). The block's weights load per refine and are freed after
 * (SPEC §8.1 "loaded, freed after refining"). Returns 0/1. */
static int refine_one_block(h3i_dit *d, unsigned i, char *error,
                            size_t error_size)
{
    char nm[96];
    h3i_gpu_tensor *wn1 = NULL, *wn2 = NULL, *wqn = NULL, *wkn = NULL;
    h3i_gpu_tensor *wqkv = NULL, *wout = NULL, *wfc1 = NULL, *wfc2 = NULL;
    int ok = 1;

#define TOP(call, label)                                                      \
    do {                                                                      \
        if (!ok) {                                                            \
            goto cleanup;                                                     \
        }                                                                     \
        ok = (call);                                                          \
        if (!ok) {                                                            \
            if (error != NULL && *error == '\0') {                            \
                h3i_fail(error, error_size, "%s: %s", (label),                \
                         h3i_gpu_error(d->gpu));                              \
            }                                                                 \
        }                                                                     \
    } while (0)

    /* Conversion-capable loads encode into the caller's open command
     * buffer (SPEC §4.4), so open it before loading the block weights. */
    ok = h3i_gpu_begin(d->gpu) != 0;
    if (!ok) {
        if (error != NULL && *error == '\0') {
            h3i_fail(error, error_size, "begin refiner block: %s",
                     h3i_gpu_error(d->gpu));
        }
        goto cleanup;
    }
    snprintf(nm, sizeof nm, "token_refiner.blocks.%u.norm1.weight", i);
    wn1 = load_res(d, nm, H3I_TYPE_BF16, H3I_DIT_HIDDEN, error, error_size);
    snprintf(nm, sizeof nm, "token_refiner.blocks.%u.norm2.weight", i);
    wn2 = load_res(d, nm, H3I_TYPE_BF16, H3I_DIT_HIDDEN, error, error_size);
    snprintf(nm, sizeof nm, "token_refiner.blocks.%u.attn.q_norm.weight", i);
    wqn = load_res(d, nm, H3I_TYPE_BF16, 128, error, error_size);
    snprintf(nm, sizeof nm, "token_refiner.blocks.%u.attn.k_norm.weight", i);
    wkn = load_res(d, nm, H3I_TYPE_BF16, 128, error, error_size);
    snprintf(nm, sizeof nm, "token_refiner.blocks.%u.attn.qkv_proj.weight", i);
    wqkv = load_res(d, nm, H3I_TYPE_BF16,
                    (uint64_t)3 * DIT_INNER * H3I_DIT_HIDDEN, error, error_size);
    snprintf(nm, sizeof nm, "token_refiner.blocks.%u.attn.out_proj.weight", i);
    wout = load_res(d, nm, H3I_TYPE_BF16,
                    (uint64_t)H3I_DIT_HIDDEN * DIT_INNER, error, error_size);
    snprintf(nm, sizeof nm, "token_refiner.blocks.%u.mlp.fc1.weight", i);
    wfc1 = load_res(d, nm, H3I_TYPE_BF16,
                    (uint64_t)2 * DIT_FFN * H3I_DIT_HIDDEN, error, error_size);
    snprintf(nm, sizeof nm, "token_refiner.blocks.%u.mlp.fc2.weight", i);
    wfc2 = load_res(d, nm, H3I_TYPE_BF16,
                    (uint64_t)H3I_DIT_HIDDEN * DIT_FFN, error, error_size);
    if (!wn1 || !wn2 || !wqn || !wkn || !wqkv || !wout || !wfc1 || !wfc2) {
        if (error != NULL && *error == '\0') {
            h3i_fail(error, error_size,
                     "DiT denoise: cannot load token_refiner block %u", i);
        }
        ok = 0;
    }

    size_t T = d->layout->text_rows;
    TOP(h3i_gpu_rms_norm_bf16(d->gpu, d->r_norm, d->refined, wn1,
                              (uint32_t)T, H3I_DIT_HIDDEN, DIT_EPS),
        "refiner attention norm");
    TOP(h3i_gpu_linear_bf16(d->gpu, d->r_qkv, d->r_norm, wqkv, NULL,
                            (uint32_t)T, H3I_DIT_HIDDEN, 3u * DIT_INNER),
        "refiner QKV");
    TOP(h3i_gpu_qkv_rope_bf16(d->gpu, d->r_query, d->r_key, d->r_value,
                              d->r_qkv, d->rope_cos, d->rope_sin, wqn, wkn,
                              T, DIT_HEADS, DIT_HEAD_DIM, 0, DIT_EPS,
                              d->qkv_grouped),
        "refiner QK norm");
    TOP(h3i_gpu_sdpa_bf16(d->gpu, d->r_attn, d->r_query, d->r_key, d->r_value,
                          (uint32_t)T, DIT_HEADS, DIT_HEAD_DIM, DIT_ATTN_SCALE),
        "refiner attention");
    TOP(h3i_gpu_linear_bf16(d->gpu, d->r_branch, d->r_attn, wout, NULL,
                            (uint32_t)T, DIT_INNER, H3I_DIT_HIDDEN),
        "refiner attention output");
    TOP(h3i_gpu_add_bf16(d->gpu, d->refined, d->refined, d->r_branch,
                         (uint32_t)(T * H3I_DIT_HIDDEN)),
        "refiner attention residual");
    TOP(h3i_gpu_rms_norm_bf16(d->gpu, d->r_norm, d->refined, wn2,
                              (uint32_t)T, H3I_DIT_HIDDEN, DIT_EPS),
        "refiner MLP norm");
    TOP(h3i_gpu_linear_bf16(d->gpu, d->r_fc1, d->r_norm, wfc1, NULL,
                            (uint32_t)T, H3I_DIT_HIDDEN, 2u * DIT_FFN),
        "refiner MLP input");
    TOP(h3i_gpu_swiglu_bf16(d->gpu, d->r_act, d->r_fc1, (uint32_t)T, DIT_FFN),
        "refiner SwiGLU");
    TOP(h3i_gpu_linear_bf16(d->gpu, d->r_branch, d->r_act, wfc2, NULL,
                            (uint32_t)T, DIT_FFN, H3I_DIT_HIDDEN),
        "refiner MLP output");
    TOP(h3i_gpu_add_bf16(d->gpu, d->refined, d->refined, d->r_branch,
                         (uint32_t)(T * H3I_DIT_HIDDEN)),
        "refiner MLP residual");
    TOP(h3i_gpu_submit(d->gpu), "submit refiner block");
#undef TOP

cleanup:
    tfree(&wn1);
    tfree(&wn2);
    tfree(&wqn);
    tfree(&wkn);
    tfree(&wqkv);
    tfree(&wout);
    tfree(&wfc1);
    tfree(&wfc2);
    return ok;
}

/* Output head for step s (SPEC §3.10-3.11): final AdaLN on the target
 * rows → F32 → head s (5376→96, F32 fma accumulation) → read the velocity
 * into host v. */
static int dit_head_project(h3i_dit *d, int s, float *v, char *error,
                            size_t error_size)
{
    size_t T = d->layout->text_rows;
    size_t R = d->layout->reference_rows;
    size_t N = d->layout->target_rows;
    h3i_gpu_tensor *hw = NULL, *hb = NULL;
    int ok = 1;

#define TOH(call, label)                                                      \
    do {                                                                      \
        if (!ok) {                                                            \
            goto cleanup;                                                     \
        }                                                                     \
        ok = (call);                                                          \
        if (!ok) {                                                            \
            if (error != NULL && *error == '\0') {                            \
                h3i_fail(error, error_size, "%s: %s", (label),                \
                         h3i_gpu_error(d->gpu));                              \
            }                                                                 \
        }                                                                     \
    } while (0)

    const h3i_gpu_tensor *ftab = h3i_modulation_final(d->mod);
    /* The last block's submit closed the command buffer. */
    TOH(h3i_gpu_begin(d->gpu), "begin DiT head");
    TOH(h3i_gpu_adaln_bf16_offset(d->gpu, d->final_out, d->hidden,
                                  (T + R) * H3I_DIT_HIDDEN, d->final_norm,
                                  ftab, d->final_maps[s], (uint32_t)N,
                                  H3I_DIT_HIDDEN, DIT_FINAL_SLOTS, 0, 1,
                                  DIT_EPS),
        "DiT final AdaLN");
    TOH(h3i_gpu_cast_bf16_to_f32(d->gpu, d->final_f32, d->final_out,
                                 (uint32_t)(N * H3I_DIT_HIDDEN)),
        "DiT final cast");
    hw = h3i_gpu_tensor_from_f32(d->gpu,
                                 d->heads.weight + (size_t)s * 96u * H3I_DIT_HIDDEN,
                                 (size_t)96u * H3I_DIT_HIDDEN);
    hb = h3i_gpu_tensor_from_f32(d->gpu, d->heads.bias + (size_t)s * 96u, 96u);
    if (!hw || !hb) {
        if (error != NULL && *error == '\0') {
            h3i_fail(error, error_size, "DiT denoise: cannot upload head %d: %s",
                     s, h3i_gpu_error(d->gpu));
        }
        ok = 0;
    }
    TOH(h3i_gpu_linear_f32(d->gpu, d->v_out, d->final_f32, hw, hb,
                           (uint32_t)N, H3I_DIT_HIDDEN, DIT_VIDEO_PATCH),
        "DiT output head");
    TOH(h3i_gpu_submit(d->gpu), "submit DiT head");
    if (ok) {
        ok = h3i_gpu_tensor_read_f32(d->v_out, v, N * DIT_VIDEO_PATCH);
        if (!ok && error != NULL && *error == '\0') {
            h3i_fail(error, error_size, "DiT denoise: cannot read velocity: %s",
                     h3i_gpu_error(d->gpu));
        }
    }
#undef TOH

cleanup:
    tfree(&hw);
    tfree(&hb);
    return ok;
}

static void dit_release(h3i_dit *d)
{
    if (d == NULL) {
        return;
    }
    free(d->maps_host);
    d->maps_host = NULL;
    free(d->maps_final_host);
    d->maps_final_host = NULL;
    /* The streamer joins its read-ahead thread on free (SPEC §2.7):
     * quiesce before releasing GPU memory. */
    if (d->stream != NULL) {
        h3i_stream_free(d->stream);
        d->stream = NULL;
    }
    if (d->mod != NULL) {
        h3i_modulation_free(d->mod);
        d->mod = NULL;
    }
    h3i_heads_free(&d->heads);
    for (int s = 0; s < H3I_STEPS; s++) {
        tfree(&d->row_maps[s]);
        tfree(&d->final_maps[s]);
    }
    for (unsigned b = 0; b < H3I_DIT_BLOCKS; b++) {
        tfree(&d->blocks[b].norm1);
        tfree(&d->blocks[b].norm2);
        tfree(&d->blocks[b].q_norm);
        tfree(&d->blocks[b].k_norm);
    }
    tfree(&d->rope_cos);
    tfree(&d->rope_sin);
    tfree(&d->condition_w);
    tfree(&d->condition_b);
    tfree(&d->patch_w);
    tfree(&d->patch_b);
    tfree(&d->final_norm);
    tfree(&d->refiner_norm);
    tfree(&d->hidden);
    tfree(&d->mod_att);
    tfree(&d->mod_mlp);
    tfree(&d->qkv);
    tfree(&d->query);
    tfree(&d->key);
    tfree(&d->value);
    tfree(&d->attn);
    tfree(&d->branch);
    tfree(&d->mlp_out);
    tfree(&d->fc1_out);
    tfree(&d->activated);
    tfree(&d->img);
    tfree(&d->refined);
    tfree(&d->final_out);
    tfree(&d->final_f32);
    tfree(&d->v_out);
    tfree(&d->r_norm);
    tfree(&d->r_qkv);
    tfree(&d->r_query);
    tfree(&d->r_key);
    tfree(&d->r_value);
    tfree(&d->r_attn);
    tfree(&d->r_branch);
    tfree(&d->r_fc1);
    tfree(&d->r_act);
}

h3i_dit *h3i_dit_load(h3i_gpu *gpu, const h3i_source *source,
                      const h3i_layout *layout, const h3i_schedule *schedule,
                      h3i_dit_progress progress, void *progress_opaque,
                      char *error, size_t error_size)
{
    if (gpu == NULL || source == NULL || layout == NULL || schedule == NULL) {
        h3i_fail(error, error_size, "h3i_dit_load: NULL argument");
        return NULL;
    }
    h3i_dit *d = (h3i_dit *)calloc(1, sizeof *d);
    if (d == NULL) {
        h3i_fail(error, error_size, "h3i_dit_load: out of memory");
        return NULL;
    }
    d->gpu = gpu;
    d->source = source;
    d->layout = layout;
    d->schedule = schedule;
    d->progress = progress;
    d->progress_opaque = progress_opaque;
    d->has_references = layout->reference_rows > 0;

    /* Modulation tables first: they detect the weight format (SPEC §3.7),
     * which also selects the QKV row layout (§3.9). */
    d->mod = h3i_modulation_build(gpu, source, schedule, d->has_references,
                                  error, error_size);
    if (d->mod == NULL) {
        goto fail;
    }
    const char *qe = getenv("H3I_QKV_LAYOUT");
    if (qe != NULL && strcmp(qe, "grouped") == 0) {
        d->qkv_grouped = 1;
    } else if (qe != NULL && strcmp(qe, "chunked") == 0) {
        d->qkv_grouped = 0;
    } else {
        d->qkv_grouped = !h3i_modulation_is_pruned(d->mod);
    }

    /* RoPE tables (SPEC §3.5): inv_freq from the checkpoint, positions from
     * the layout, BF16 cos/sin [sequence][48]. */
    float inv_freq[16];
    float *freq = h3i_source_read_f32(source, "rope.inv_freq", 16, error,
                                      error_size);
    if (freq == NULL) {
        goto fail;
    }
    memcpy(inv_freq, freq, sizeof inv_freq);
    free(freq);
    size_t seq = layout->sequence;
    size_t rope_n = seq * DIT_ROPE_HALF;
    uint16_t *cb = (uint16_t *)malloc(rope_n * sizeof *cb);
    uint16_t *sb = (uint16_t *)malloc(rope_n * sizeof *sb);
    if (cb == NULL || sb == NULL) {
        h3i_fail(error, error_size, "h3i_dit_load: out of memory");
        free(cb);
        free(sb);
        goto fail;
    }
    h3i_rope_tables(layout->positions, seq, inv_freq, cb, sb);
    /* The spec-exact kernel (kernels.metal h3i_qkv_rope_bf16) indexes its
     * tables with row stride 2*rope_half and reads the first rope_half
     * entries of each row, while h3i_rope_tables yields [rows][rope_half]
     * (SPEC §3.5). Expand to the kernel's stride; the padding halves are
     * never read. */
    size_t rope_stride = 2 * DIT_ROPE_HALF;
    size_t rope_up = seq * rope_stride;
    uint16_t *cosx = (uint16_t *)malloc(rope_up * sizeof *cosx);
    uint16_t *sinx = (uint16_t *)malloc(rope_up * sizeof *sinx);
    if (cosx == NULL || sinx == NULL) {
        h3i_fail(error, error_size, "h3i_dit_load: out of memory");
        free(cosx);
        free(sinx);
        goto fail;
    }
    for (size_t row = 0; row < seq; row++) {
        memcpy(cosx + row * rope_stride, cb + row * DIT_ROPE_HALF,
               DIT_ROPE_HALF * sizeof *cb);
        memset(cosx + row * rope_stride + DIT_ROPE_HALF, 0,
               DIT_ROPE_HALF * sizeof *cb);
        memcpy(sinx + row * rope_stride, sb + row * DIT_ROPE_HALF,
               DIT_ROPE_HALF * sizeof *sb);
        memset(sinx + row * rope_stride + DIT_ROPE_HALF, 0,
               DIT_ROPE_HALF * sizeof *sb);
    }
    d->rope_cos = h3i_gpu_tensor_from_bf16(gpu, cosx, rope_up);
    d->rope_sin = h3i_gpu_tensor_from_bf16(gpu, sinx, rope_up);
    free(cosx);
    free(sinx);
    free(cb);
    free(sb);
    if (d->rope_cos == NULL || d->rope_sin == NULL) {
        goto fail;
    }

    /* Row maps (SPEC §3.7): row_maps[s][row] = time_row*3 + tag;
     * final_maps[s][r] = s. One u32 tensor per step each. */
    uint32_t *rm = (uint32_t *)malloc((size_t)H3I_STEPS * seq * sizeof *rm);
    uint32_t *fm = (uint32_t *)malloc((size_t)H3I_STEPS * layout->target_rows *
                                      sizeof *fm);
    if (rm == NULL || fm == NULL) {
        h3i_fail(error, error_size, "h3i_dit_load: out of memory");
        free(rm);
        free(fm);
        goto fail;
    }
    if (!h3i_dit_prepare_maps(layout, H3I_STEPS, rm, fm, error, error_size)) {
        free(rm);
        free(fm);
        goto fail;
    }
    for (int s = 0; s < H3I_STEPS; s++) {
        d->row_maps[s] = h3i_gpu_tensor_from_u32(gpu, rm + (size_t)s * seq,
                                                 seq);
        d->final_maps[s] = h3i_gpu_tensor_from_u32(gpu,
                                                   fm + (size_t)s * layout->target_rows,
                                                   layout->target_rows);
        if (d->row_maps[s] == NULL || d->final_maps[s] == NULL) {
            free(rm);
            free(fm);
            goto fail;
        }
    }
    if (getenv("H3I_DEBUG_NAN")) {
        /* Verify the uploaded maps byte-for-byte against the host arrays. */
        for (int s = 0; s < H3I_STEPS; s++) {
            uint32_t *chk = (uint32_t *)malloc(seq * sizeof *chk);
            if (chk != NULL &&
                h3i_gpu_tensor_read_u32(d->row_maps[s], chk, seq)) {
                size_t bad = 0;
                for (size_t r = 0; r < seq; r++) {
                    if (chk[r] != rm[(size_t)s * seq + r]) bad++;
                }
                if (bad != 0) {
                    fprintf(stderr, "DBG NAN maps upload mismatch step %d: "
                                    "%zu entries\n",
                            s, bad);
                }
            }
            free(chk);
        }
    }
    d->maps_host = (uint32_t *)malloc((size_t)H3I_STEPS * seq *
                                      sizeof *d->maps_host);
    d->maps_final_host =
        (uint32_t *)malloc((size_t)H3I_STEPS * layout->target_rows *
                           sizeof *d->maps_final_host);
    if (d->maps_host == NULL || d->maps_final_host == NULL) {
        free(rm);
        free(fm);
        goto fail;
    }
    memcpy(d->maps_host, rm, (size_t)H3I_STEPS * seq * sizeof *rm);
    memcpy(d->maps_final_host, fm,
           (size_t)H3I_STEPS * layout->target_rows * sizeof *fm);
    free(rm);
    free(fm);

    /* PDD output heads (SPEC §3.11): six absolute F32 heads on the host. */
    if (!h3i_heads_load(source, &d->heads, error, error_size)) {
        goto fail;
    }

    /* Weight mode (SPEC §2.7 "DiT mode", §3.14): H3I_WEIGHTS forces;
     * auto streams when the 200 big matrices exceed half the recommended
     * working set. The comparison uses decoded BF16 bytes (the GPU cost
     * that residency would incur). */
    uint64_t per_block = ((uint64_t)3 * DIT_INNER * H3I_DIT_HIDDEN
                          + (uint64_t)H3I_DIT_HIDDEN * DIT_INNER
                          + (uint64_t)2 * DIT_FFN * H3I_DIT_HIDDEN
                          + (uint64_t)H3I_DIT_HIDDEN * DIT_FFN) * 2u;
    uint64_t big = (uint64_t)H3I_DIT_BLOCKS * per_block;
    int resident = 0;
    const char *wm = getenv("H3I_WEIGHTS");
    if (wm != NULL && strcmp(wm, "resident") == 0) {
        resident = 1;
    } else if (wm != NULL && strcmp(wm, "stream") == 0) {
        resident = 0;
    } else {
        resident = (big * 2u <= h3i_gpu_recommended_working_set(gpu));
    }
    d->streamed = !resident;

    /* Streamer: 50 layers x 4 big matrices, layer-major names (SPEC §2.7;
     * cyclic — six steps sweep the blocks six times). */
    static char name_buf[H3I_DIT_BLOCKS][4][64];
    const char *names[H3I_DIT_BLOCKS * 4];
    for (unsigned b = 0; b < H3I_DIT_BLOCKS; b++) {
        snprintf(name_buf[b][0], sizeof name_buf[b][0],
                 "blocks.%u.attn.qkv_proj.weight", b);
        snprintf(name_buf[b][1], sizeof name_buf[b][1],
                 "blocks.%u.attn.out_proj.weight", b);
        snprintf(name_buf[b][2], sizeof name_buf[b][2],
                 "blocks.%u.mlp.fc1.weight", b);
        snprintf(name_buf[b][3], sizeof name_buf[b][3],
                 "blocks.%u.mlp.fc2.weight", b);
        names[b * 4u + 0u] = name_buf[b][0];
        names[b * 4u + 1u] = name_buf[b][1];
        names[b * 4u + 2u] = name_buf[b][2];
        names[b * 4u + 3u] = name_buf[b][3];
    }
    if (d->progress && !resident) {
        d->progress("load DiT blocks", 0, 1, d->progress_opaque);
    }
    d->stream = h3i_stream_create(gpu, source, names, H3I_DIT_BLOCKS, 4,
                                  resident, 1, error, error_size);
    if (d->stream == NULL) {
        goto fail;
    }
    if (d->progress && !resident) {
        d->progress("load DiT blocks", 1, 1, d->progress_opaque);
    }

    /* Resident small weights + projections (SPEC §8.1) — one command
     * buffer for all loads; converts encode into it when the stored type
     * differs from the requested one. */
    char nm[96];
    if (!h3i_gpu_begin(gpu)) {
        h3i_fail(error, error_size, "DiT load begin: %s", h3i_gpu_error(gpu));
        goto fail;
    }
    for (unsigned b = 0; b < H3I_DIT_BLOCKS; b++) {
        snprintf(nm, sizeof nm, "blocks.%u.norm1.weight", b);
        d->blocks[b].norm1 = load_res(d, nm, H3I_TYPE_BF16, H3I_DIT_HIDDEN,
                                      error, error_size);
        snprintf(nm, sizeof nm, "blocks.%u.norm2.weight", b);
        d->blocks[b].norm2 = load_res(d, nm, H3I_TYPE_BF16, H3I_DIT_HIDDEN,
                                      error, error_size);
        snprintf(nm, sizeof nm, "blocks.%u.attn.q_norm.weight", b);
        d->blocks[b].q_norm = load_res(d, nm, H3I_TYPE_BF16, 128,
                                       error, error_size);
        snprintf(nm, sizeof nm, "blocks.%u.attn.k_norm.weight", b);
        d->blocks[b].k_norm = load_res(d, nm, H3I_TYPE_BF16, 128,
                                       error, error_size);
        if (d->blocks[b].norm1 == NULL || d->blocks[b].norm2 == NULL ||
            d->blocks[b].q_norm == NULL || d->blocks[b].k_norm == NULL) {
            goto fail;
        }
    }
    d->condition_w = load_res(d, "condition_proj.weight", H3I_TYPE_BF16,
                              (uint64_t)H3I_DIT_HIDDEN * DIT_TEXT_DIM,
                              error, error_size);
    d->condition_b = load_res(d, "condition_proj.bias", H3I_TYPE_BF16,
                              H3I_DIT_HIDDEN, error, error_size);
    d->patch_w = load_res(d, "video_patch_proj.weight", H3I_TYPE_F32,
                          (uint64_t)H3I_DIT_HIDDEN * DIT_VIDEO_PATCH,
                          error, error_size);
    d->patch_b = load_res(d, "video_patch_proj.bias", H3I_TYPE_F32,
                          H3I_DIT_HIDDEN, error, error_size);
    d->final_norm = load_res(d, "final_layer.norm.weight", H3I_TYPE_BF16,
                             H3I_DIT_HIDDEN, error, error_size);
    d->refiner_norm = load_res(d, "token_refiner.final_norm.weight",
                               H3I_TYPE_BF16, H3I_DIT_HIDDEN, error,
                               error_size);
    if (d->condition_w == NULL || d->condition_b == NULL ||
        d->patch_w == NULL || d->patch_b == NULL || d->final_norm == NULL ||
        d->refiner_norm == NULL) {
        goto fail;
    }
    if (!h3i_gpu_submit(gpu)) {
        h3i_fail(error, error_size, "DiT load submit: %s",
                 h3i_gpu_error(gpu));
        goto fail;
    }

    /* Activations, sized from the layout (SPEC §3.4). */
    size_t T = layout->text_rows;
    size_t img_rows = layout->reference_rows + layout->target_rows;
    d->hidden = h3i_gpu_tensor_new_bf16(gpu, seq * H3I_DIT_HIDDEN);
    d->mod_att = h3i_gpu_tensor_new_bf16(gpu, seq * H3I_DIT_HIDDEN);
    d->mod_mlp = h3i_gpu_tensor_new_bf16(gpu, seq * H3I_DIT_HIDDEN);
    d->qkv = h3i_gpu_tensor_new_bf16(gpu, seq * 3u * DIT_INNER);
    d->query = h3i_gpu_tensor_new_bf16(gpu, seq * DIT_INNER);
    d->key = h3i_gpu_tensor_new_bf16(gpu, seq * DIT_INNER);
    d->value = h3i_gpu_tensor_new_bf16(gpu, seq * DIT_INNER);
    d->attn = h3i_gpu_tensor_new_bf16(gpu, seq * DIT_INNER);
    d->branch = h3i_gpu_tensor_new_bf16(gpu, seq * H3I_DIT_HIDDEN);
    d->mlp_out = h3i_gpu_tensor_new_bf16(gpu, seq * H3I_DIT_HIDDEN);
    d->fc1_out = h3i_gpu_tensor_new_bf16(gpu, seq * 2u * DIT_FFN);
    d->activated = h3i_gpu_tensor_new_bf16(gpu, seq * DIT_FFN);
    d->img = h3i_gpu_tensor_new_f32(gpu, img_rows * DIT_VIDEO_PATCH);
    d->refined = h3i_gpu_tensor_new_bf16(gpu, T * H3I_DIT_HIDDEN);
    d->final_out = h3i_gpu_tensor_new_bf16(gpu,
                                           layout->target_rows * H3I_DIT_HIDDEN);
    d->final_f32 = h3i_gpu_tensor_new_f32(gpu,
                                          layout->target_rows * H3I_DIT_HIDDEN);
    d->v_out = h3i_gpu_tensor_new_f32(gpu,
                                      layout->target_rows * DIT_VIDEO_PATCH);
    d->r_norm = h3i_gpu_tensor_new_bf16(gpu, T * H3I_DIT_HIDDEN);
    d->r_qkv = h3i_gpu_tensor_new_bf16(gpu, T * 3u * DIT_INNER);
    d->r_query = h3i_gpu_tensor_new_bf16(gpu, T * DIT_INNER);
    d->r_key = h3i_gpu_tensor_new_bf16(gpu, T * DIT_INNER);
    d->r_value = h3i_gpu_tensor_new_bf16(gpu, T * DIT_INNER);
    d->r_attn = h3i_gpu_tensor_new_bf16(gpu, T * DIT_INNER);
    d->r_branch = h3i_gpu_tensor_new_bf16(gpu, T * H3I_DIT_HIDDEN);
    d->r_fc1 = h3i_gpu_tensor_new_bf16(gpu, T * 2u * DIT_FFN);
    d->r_act = h3i_gpu_tensor_new_bf16(gpu, T * DIT_FFN);
    if (d->hidden == NULL || d->mod_att == NULL || d->mod_mlp == NULL ||
        d->qkv == NULL || d->query == NULL || d->key == NULL ||
        d->value == NULL || d->attn == NULL || d->branch == NULL ||
        d->mlp_out == NULL || d->fc1_out == NULL || d->activated == NULL ||
        d->img == NULL || d->refined == NULL || d->final_out == NULL ||
        d->final_f32 == NULL || d->v_out == NULL || d->r_norm == NULL ||
        d->r_qkv == NULL || d->r_query == NULL || d->r_key == NULL ||
        d->r_value == NULL || d->r_attn == NULL || d->r_branch == NULL ||
        d->r_fc1 == NULL || d->r_act == NULL) {
        h3i_fail(error, error_size,
                 "h3i_dit_load: cannot allocate activations: %s",
                 h3i_gpu_error(gpu));
        goto fail;
    }
    return d;

fail:
    dit_release(d);
    free(d);
    return NULL;
}

int h3i_dit_streamed(const h3i_dit *dit)
{
    return dit ? dit->streamed : 0;
}

void h3i_dit_free(h3i_dit *dit)
{
    dit_release(dit);
    free(dit);
}

/* Debug aid (H3I_DEBUG_NAN): report which rows of a BF16 tensor went
 * non-finite, to localize NaN production inside the DiT block loop. The
 * tensor must have been submitted before the call (reads shared contents). */
static void h3i_dbg_scan_bf16(const h3i_gpu_tensor *tensor, size_t elems,
                              int step, int block, const char *name)
{
    static int printed = 0;
    if (printed >= 60) return;
    uint16_t *buf = (uint16_t *)malloc(elems * sizeof *buf);
    if (buf == NULL) return;
    if (h3i_gpu_tensor_read_bf16(tensor, buf, elems)) {
        size_t bad = 0, first = (size_t)-1;
        for (size_t i = 0; i < elems; i++) {
            if ((buf[i] & 0x7F80u) == 0x7F80u) {
                bad++;
                if (first == (size_t)-1) first = i;
            }
        }
        if (bad) {
            printed++;
            fprintf(stderr,
                    "DBG NAN step %d block %d %s: %zu/%zu nonfinite "
                    "first %zu",
                    step, block, name, bad, elems, first);
            size_t shown = 0;
            for (size_t i = first; i < elems && shown < 40; i++) {
                if ((buf[i] & 0x7F80u) == 0x7F80u) {
                    fprintf(stderr, " %zu", i);
                    shown++;
                }
            }
            fprintf(stderr, "\n");
        }
    }
    free(buf);
}

/* The macOS 26 Metal stack occasionally clobbers the small u32 row-map
 * buffers mid-run (random small ints; manifests as a non-finite velocity).
 * The clobber recurs, so mitigation checks every step's map at step start
 * and rebuilds from the deterministic map whenever any entry is out of
 * range. Returns 1 when healthy (or rebuilt), 0 on allocation/prepare
 * failure. */
static int h3i_dit_refresh_maps(h3i_dit *d, int at_step, char *error,
                                 size_t error_size)
{
    const size_t seq = d->layout->sequence;
    const size_t N = d->layout->target_rows;
    const uint32_t limit =
        h3i_modulation_time_rows(d->mod) > 6 ? 20u : 17u;
    /* Slack on the rebuilt buffers: the allocator tends to hand a freed
     * buffer straight back, so an identically-sized rebuild lands on the
     * same address and the clobber (which follows heap adjacency) hits
     * again; a different size class escapes it. */
    const size_t rm_slack = seq + 64;
    const size_t fm_slack = N + 64;
    uint32_t *rm =
        (uint32_t *)malloc((size_t)H3I_STEPS * rm_slack * sizeof *rm);
    uint32_t *fm =
        (uint32_t *)malloc((size_t)H3I_STEPS * fm_slack * sizeof *fm);
    int rebuilt = 0;
    if (rm == NULL || fm == NULL) goto fail;
    for (int s = 0; s < H3I_STEPS; s++) {
        uint32_t *buf = (uint32_t *)malloc(seq * sizeof *buf);
        if (buf == NULL ||
            !h3i_gpu_tensor_read_u32(d->row_maps[s], buf, seq)) {
            free(buf);
            continue;
        }
        for (size_t r = 0; r < seq; r++) {
            if (buf[r] > limit) {
                rebuilt = 1;
                break;
            }
        }
        free(buf);
        if (rebuilt) break;
    }
    if (rebuilt) {
        fprintf(stderr, "h3: row maps were clobbered (found at step %d);\n"
                            "h3: rebuilding them\n", at_step);
    }
    if (!rebuilt) {
        free(rm);
        free(fm);
        return 1;
    }
    {
        uint32_t *tmp =
            (uint32_t *)malloc((size_t)H3I_STEPS * seq * sizeof *tmp);
        uint32_t *tmp2 =
            (uint32_t *)malloc((size_t)H3I_STEPS * N * sizeof *tmp2);
        if (tmp == NULL || tmp2 == NULL ||
            !h3i_dit_prepare_maps(d->layout, H3I_STEPS, tmp, tmp2, error,
                                  error_size)) {
            free(tmp);
            free(tmp2);
            free(rm);
            free(fm);
            return 0;
        }
        for (int s = 0; s < H3I_STEPS; s++) {
            memcpy(rm + (size_t)s * rm_slack, tmp + (size_t)s * seq,
                   seq * sizeof *tmp);
            memset(rm + (size_t)s * rm_slack + seq, 0,
                   64 * sizeof *tmp);
            memcpy(fm + (size_t)s * fm_slack, tmp2 + (size_t)s * N,
                   N * sizeof *tmp2);
            memset(fm + (size_t)s * fm_slack + N, 0,
                   64 * sizeof *tmp2);
        }
        free(tmp);
        free(tmp2);
    }
    for (int s = 0; s < H3I_STEPS; s++) {
        tfree(&d->row_maps[s]);
        tfree(&d->final_maps[s]);
        d->row_maps[s] = h3i_gpu_tensor_from_u32(
            d->gpu, rm + (size_t)s * rm_slack, rm_slack);
        d->final_maps[s] = h3i_gpu_tensor_from_u32(
            d->gpu, fm + (size_t)s * fm_slack, fm_slack);
        if (d->row_maps[s] == NULL || d->final_maps[s] == NULL) {
            h3i_fail(error, error_size, "DiT: cannot rebuild row maps: %s",
                     h3i_gpu_error(d->gpu));
            free(rm);
            free(fm);
            return 0;
        }
    }
    free(rm);
    free(fm);
    return 1;
fail:
    free(rm);
    free(fm);
    if (error != NULL && *error == '\0') {
        h3i_fail(error, error_size, "DiT: row-map refresh OOM");
    }
    return 0;
}

/* Diagnostic (H3I_NAN_PEROP): commit and rescan the row map after every op
 * of the block loop to bisect which op corrupts it. */
static int h3i_dbg_perop(const h3i_dit *d, int s, int b, int op, uint32_t seq)
{
    static int printed = 0;
    if (!getenv("H3I_NAN_PEROP")) return 1;
    if (!h3i_gpu_submit(d->gpu)) return 0;
    if (!h3i_gpu_begin(d->gpu)) return 0;
    if (printed < 10) {
        uint32_t *rm = (uint32_t *)malloc(seq * sizeof *rm);
        if (rm && h3i_gpu_tensor_read_u32(d->row_maps[s], rm, seq)) {
            for (uint32_t r = 0; r < seq; r++) {
                if (rm[r] > 20u) {
                    printed++;
                    fprintf(stderr, "DBG NAN perop step %d block %d op %d "
                                    "row %u = %u\n",
                            s, b, op, r, rm[r]);
                    break;
                }
            }
        }
        free(rm);
    }
    return 1;
}

int h3i_dit_denoise(h3i_dit *d, const uint16_t *text_bf16, float *image_rows,
                    char *error, size_t error_size)
{
    if (d == NULL || text_bf16 == NULL || image_rows == NULL) {
        h3i_fail(error, error_size, "h3i_dit_denoise: NULL argument");
        return 0;
    }
    const h3i_layout *L = d->layout;
    const h3i_schedule *sch = d->schedule;
    size_t T = L->text_rows;
    size_t R = L->reference_rows;
    size_t N = L->target_rows;
    size_t seq = L->sequence;
    size_t img_rows = R + N;
    int ok = 1;
    h3i_gpu_tensor *text = NULL;
    float *v = (float *)malloc(N * DIT_VIDEO_PATCH * sizeof *v);
    float *rows_snap = NULL;
    if (v == NULL) {
        h3i_fail(error, error_size, "DiT denoise: out of memory");
        return 0;
    }

    /* ---- text refinement, once per request (SPEC §3.8) ---- */
    if (d->progress) {
        d->progress("refine text", 0, 1, d->progress_opaque);
    }
    text = h3i_gpu_tensor_from_bf16(d->gpu, text_bf16, T * DIT_TEXT_DIM);
    if (text == NULL) {
        h3i_fail(error, error_size, "DiT denoise: cannot upload text: %s",
                 h3i_gpu_error(d->gpu));
        ok = 0;
        goto done;
    }
    TRY(h3i_gpu_begin(d->gpu), "begin condition projection");
    TRY(h3i_gpu_linear_bf16(d->gpu, d->refined, text, d->condition_w,
                            d->condition_b, (uint32_t)T, DIT_TEXT_DIM,
                            H3I_DIT_HIDDEN),
        "condition projection");
    TRY(h3i_gpu_submit(d->gpu), "submit condition projection");
    tfree(&text);
    for (unsigned i = 0; i < DIT_REFINER_BLOCKS && ok; i++) {
        ok = refine_one_block(d, i, error, error_size);
    }
    if (ok) {
        TRY(h3i_gpu_begin(d->gpu), "begin refiner final norm");
        TRY(h3i_gpu_rms_norm_bf16(d->gpu, d->refined, d->refined,
                                  d->refiner_norm, (uint32_t)T, H3I_DIT_HIDDEN,
                                  DIT_EPS),
            "refiner final norm");
        TRY(h3i_gpu_submit(d->gpu), "submit refiner final norm");
    }

    if (ok && d->progress) {
        d->progress("refine text", 1, 1, d->progress_opaque);
    }
    /* ---- six Euler steps (SPEC §3.10-3.12) ---- */
    if (ok && getenv("H3I_SKIP_SDPA")) {
        /* Diagnostic: exercise the loop without MPS attention. */
        uint16_t *zero = (uint16_t *)calloc(seq * DIT_INNER, sizeof *zero);
        if (zero == NULL ||
            !h3i_gpu_tensor_write_bf16(d->attn, zero, seq * DIT_INNER)) {
            ok = 0;
        }
        free(zero);
    }
    if (ok) {
        ok = h3i_gpu_tensor_write_f32(d->img, image_rows,
                                      img_rows * DIT_VIDEO_PATCH);
        if (!ok && error != NULL && *error == '\0') {
            h3i_fail(error, error_size, "DiT denoise: cannot upload image rows");
        }
    }
    /* Transient GPU memory corruption (seen on macOS 26: a small shared
     * buffer gets clobbered mid-run, surfacing as a non-finite velocity on
     * the edit path) is not persistent: snapshot the target rows at the
     * start of each step and, on a non-finite velocity, restore the
     * snapshot and retry that step. */
    rows_snap =
        (float *)malloc((size_t)N * DIT_VIDEO_PATCH * sizeof *rows_snap);
    if (rows_snap == NULL) {
        h3i_fail(error, error_size, "DiT denoise: out of memory");
        ok = 0;
    }
    if (ok && getenv("H3I_SKIP_ADALN")) {
        uint16_t *z = (uint16_t *)calloc(seq * H3I_DIT_HIDDEN, sizeof *z);
        if (z == NULL ||
            !h3i_gpu_tensor_write_bf16(d->mod_att, z,
                                       (size_t)seq * H3I_DIT_HIDDEN) ||
            !h3i_gpu_tensor_write_bf16(d->mod_mlp, z,
                                       (size_t)seq * H3I_DIT_HIDDEN)) {
            ok = 0;
        }
        free(z);
    }
    /* SPEC §5: H3I_ANE=DIR enables the Neural Engine DiT path. The stream
     * needs its second slot set so block b+1 can decode while block b
     * runs (SPEC §5.7). */
    const char *ane_dir = getenv("H3I_ANE");
    if (ok && ane_dir != NULL && *ane_dir != '\0') {
        if (!h3i_stream_double_slots(d->stream, error, error_size)) {
            ok = 0;
        }
    }
    if (ok && ane_dir != NULL && *ane_dir != '\0') {
        d->ane = h3i_ane_ctx_create(d, (uint32_t)seq, error, error_size);
        if (d->ane == NULL) {
            ok = 0;
        }
    }
    for (int s = 0, step_retries = 0; ok && s < H3I_STEPS;) {
        memcpy(rows_snap, image_rows + R * DIT_VIDEO_PATCH,
               (size_t)N * DIT_VIDEO_PATCH * sizeof *rows_snap);
        /* Repair any mid-run clobber of the row maps before this step's
         * ops read them (cheap: six small read-backs per step). The
         * canonical host copies are re-uploaded at every step/block so a
         * clobber that lands between checks cannot reach a kernel. */
        if (!h3i_dit_refresh_maps(d, s, error, error_size)) {
            ok = 0;
            break;
        }
        if (d->maps_final_host != NULL &&
            !h3i_gpu_tensor_write_u32(d->final_maps[s],
                                      d->maps_final_host + (size_t)s * N,
                                      N)) {
            h3i_fail(error, error_size, "DiT denoise: cannot repair maps");
            ok = 0;
            break;
        }
        if (s > 0) {
            /* only the target rows changed since the last step */
            ok = h3i_gpu_tensor_write_f32_range(
                d->img, R * DIT_VIDEO_PATCH, image_rows + R * DIT_VIDEO_PATCH,
                N * DIT_VIDEO_PATCH);
            if (!ok && error != NULL && *error == '\0') {
                h3i_fail(error, error_size,
                         "DiT denoise: cannot write back image rows");
            }
            if (!ok) {
                break;
            }
        }
        /* embedding (SPEC §3.10) */
        TRY(h3i_gpu_begin(d->gpu), "begin step");
        TRY(h3i_gpu_copy_bf16(d->gpu, d->hidden, 0, d->refined, 0,
                              T * H3I_DIT_HIDDEN),
            "copy refined text");
        TRY(h3i_gpu_patch_linear_bf16_offset(
                d->gpu, d->hidden, T * H3I_DIT_HIDDEN, d->img, 0, d->patch_w,
                d->patch_b, (uint32_t)img_rows, DIT_VIDEO_PATCH,
                H3I_DIT_HIDDEN),
            "patch projection");
        for (unsigned b = 0; b < H3I_DIT_BLOCKS && ok; b++) {
            if (d->progress) {
                d->progress("denoise block", (int)b + 1,
                            (int)H3I_DIT_BLOCKS, d->progress_opaque);
            }
            if (d->maps_host != NULL &&
                !h3i_gpu_tensor_write_u32(d->row_maps[s],
                                          d->maps_host + (size_t)s * seq,
                                          seq)) {
                h3i_fail(error, error_size,
                         "DiT denoise: cannot repair row map");
                ok = 0;
                break;
            }
            const h3i_gpu_tensor *mtab = h3i_modulation_block(d->mod, (int)b);
            if (d->ane != NULL) {
                /* SPEC §5.6 schedule lives in dit_ane.c; it acquires the
                 * block weights and submits per block itself. */
                ok = h3i_ane_block(d->ane, d, b, s, (uint32_t)seq, mtab,
                                   d->row_maps[s], 1, error, error_size);
                if (!ok) {
                    break;
                }
                continue;
            }
            h3i_gpu_tensor *w[4] = { NULL, NULL, NULL, NULL };
            TRY(h3i_stream_acquire(d->stream, b, w, error, error_size),
                "acquire block weights");
            if (getenv("H3I_SKIP_ADALN")) {
                /* Diagnostic: skip AdaLN writes to test writer identity. */
            } else {
                TRY(h3i_gpu_adaln_bf16(d->gpu, d->mod_att, d->hidden,
                                       d->blocks[b].norm1, mtab,
                                       d->row_maps[s], (uint32_t)seq,
                                       H3I_DIT_HIDDEN, DIT_SLOTS, 0, 1,
                                       DIT_EPS),
                    "DiT attention AdaLN");
            }
            TRY(h3i_dbg_perop(d, s, (int)b + 1, 1, (uint32_t)seq), "perop 1");
            TRY(h3i_gpu_linear_bf16(d->gpu, d->qkv, d->mod_att, w[0], NULL,
                                    (uint32_t)seq, H3I_DIT_HIDDEN,
                                    3u * DIT_INNER),
                "DiT QKV projection");
            TRY(h3i_dbg_perop(d, s, (int)b + 1, 2, (uint32_t)seq), "perop 2");
            TRY(h3i_gpu_qkv_rope_bf16(d->gpu, d->query, d->key, d->value,
                                      d->qkv, d->rope_cos, d->rope_sin,
                                      d->blocks[b].q_norm, d->blocks[b].k_norm,
                                      seq, DIT_HEADS, DIT_HEAD_DIM,
                                      DIT_ROPE_HALF, DIT_EPS, d->qkv_grouped),
                "DiT QK norm/RoPE");
            TRY(h3i_dbg_perop(d, s, (int)b + 1, 3, (uint32_t)seq), "perop 3");
            if (!getenv("H3I_SKIP_SDPA")) {
                TRY(h3i_gpu_sdpa_bf16(d->gpu, d->attn, d->query, d->key,
                                      d->value, (uint32_t)seq, DIT_HEADS,
                                      DIT_HEAD_DIM, DIT_ATTN_SCALE),
                    "DiT full attention");
            
            TRY(h3i_dbg_perop(d, s, (int)b + 1, 4, (uint32_t)seq), "perop 4");}
            TRY(h3i_gpu_linear_bf16(d->gpu, d->branch, d->attn, w[1], NULL,
                                    (uint32_t)seq, DIT_INNER, H3I_DIT_HIDDEN),
                "DiT attention output");
            TRY(h3i_dbg_perop(d, s, (int)b + 1, 5, (uint32_t)seq), "perop 5");
            TRY(h3i_gpu_gate_bf16(d->gpu, d->hidden, d->hidden, d->branch,
                                  mtab, d->row_maps[s], (uint32_t)seq,
                                  H3I_DIT_HIDDEN, DIT_SLOTS, 2),
                "DiT attention gate");
            TRY(h3i_dbg_perop(d, s, (int)b + 1, 6, (uint32_t)seq), "perop 6");
            if (!getenv("H3I_SKIP_ADALN")) {
                TRY(h3i_gpu_adaln_bf16(d->gpu, d->mod_mlp, d->hidden,
                                       d->blocks[b].norm2, mtab,
                                       d->row_maps[s], (uint32_t)seq,
                                       H3I_DIT_HIDDEN, DIT_SLOTS, 3, 4,
                                       DIT_EPS),
                    "DiT MLP AdaLN");
            }
            TRY(h3i_dbg_perop(d, s, (int)b + 1, 7, (uint32_t)seq), "perop 7");
            TRY(h3i_gpu_linear_bf16(d->gpu, d->fc1_out, d->mod_mlp, w[2], NULL,
                                    (uint32_t)seq, H3I_DIT_HIDDEN,
                                    2u * DIT_FFN),
                "DiT MLP input");
            TRY(h3i_dbg_perop(d, s, (int)b + 1, 8, (uint32_t)seq), "perop 8");
            TRY(h3i_gpu_swiglu_bf16(d->gpu, d->activated, d->fc1_out,
                                    (uint32_t)seq, DIT_FFN),
                "DiT SwiGLU");
            TRY(h3i_dbg_perop(d, s, (int)b + 1, 9, (uint32_t)seq), "perop 9");
            TRY(h3i_gpu_linear_bf16(d->gpu, d->mlp_out, d->activated, w[3],
                                    NULL, (uint32_t)seq, DIT_FFN,
                                    H3I_DIT_HIDDEN),
                "DiT MLP output");
            TRY(h3i_dbg_perop(d, s, (int)b + 1, 10, (uint32_t)seq), "perop 10");
            TRY(h3i_gpu_gate_bf16(d->gpu, d->hidden, d->hidden, d->mlp_out,
                                  mtab, d->row_maps[s], (uint32_t)seq,
                                  H3I_DIT_HIDDEN, DIT_SLOTS, 5),
                "DiT MLP gate");
            TRY(h3i_dbg_perop(d, s, (int)b + 1, 11, (uint32_t)seq), "perop 11");
            /* Per-block submit: the streamer's ordering contract (SPEC
             * §2.7) — layer L+1's decode overwrites layer L's slots. The
             * slot sets alternate by layer parity, so submitting once per
             * two blocks still guarantees no pending read of a slot that
             * the next decode overwrites (H3I_SUBMIT_EVERY, default 1). */
            int submit_now = 1;
            {
                const char *se = getenv("H3I_SUBMIT_EVERY");
                if (se != NULL && *se != '\0') {
                    int every = atoi(se);
                    if (every > 1) submit_now = ((b & 1u) == 1u);
                }
            }
            if (submit_now) TRY(h3i_gpu_submit(d->gpu), "submit DiT block");
            if (getenv("H3I_DEBUG_CHAIN")) {
                const struct {
                    const h3i_gpu_tensor *t;
                    size_t elems;
                    const char *name;
                } chain[] = {
                    { d->mod_att, (size_t)seq * H3I_DIT_HIDDEN, "mod_att" },
                    { d->qkv, (size_t)seq * 3u * DIT_INNER, "qkv" },
                    { d->query, (size_t)seq * DIT_INNER, "query" },
                    { d->key, (size_t)seq * DIT_INNER, "key" },
                    { d->value, (size_t)seq * DIT_INNER, "value" },
                    { d->attn, (size_t)seq * DIT_INNER, "attn" },
                    { d->branch, (size_t)seq * H3I_DIT_HIDDEN, "branch" },
                    { d->mod_mlp, (size_t)seq * H3I_DIT_HIDDEN, "mod_mlp" },
                    { d->fc1_out, (size_t)seq * 2u * DIT_FFN, "fc1_out" },
                    { d->activated, (size_t)seq * DIT_FFN, "activated" },
                    { d->mlp_out, (size_t)seq * H3I_DIT_HIDDEN, "mlp_out" },
                    { d->hidden, (size_t)seq * H3I_DIT_HIDDEN, "hidden" },
                };
                for (size_t ci = 0; ci < sizeof chain / sizeof *chain;
                     ci++) {
                    h3i_dbg_scan_bf16(chain[ci].t, chain[ci].elems, s,
                                      (int)b + 1, chain[ci].name);
                }
            }
            if (getenv("H3I_DEBUG_NAN")) {
                {
                    uint32_t *rm = malloc(seq * sizeof *rm);
                    if (rm && h3i_gpu_tensor_read_u32(d->row_maps[s], rm,
                                                      seq)) {
                        uint32_t limit =
                            (d->mod != NULL &&
                             h3i_modulation_time_rows(d->mod) > 6)
                                ? 20u
                                : 17u;
                        for (uint32_t r = 0; r < seq; r++) {
                            if (rm[r] > limit) {
                                fprintf(stderr, "DBG NAN row_map step %d "
                                                "block %d row %u: %u > %u\n",
                                        s, (int)b + 1, r, rm[r], limit);
                                break;
                            }
                        }
                    }
                    free(rm);
                }
            }
            if (b + 1 < H3I_DIT_BLOCKS) {
                if (submit_now) {
                    TRY(h3i_gpu_begin(d->gpu), "begin DiT block");
                }
            } else if (!submit_now) {
                TRY(h3i_gpu_submit(d->gpu), "submit DiT block");
            }
        }
        if (!ok) {
            break;
        }
        ok = dit_head_project(d, s, v, error, error_size);
        if (!ok) {
            break;
        }
        if (getenv("H3I_DEBUG_V")) {
            double sv = 0.0, sx = 0.0;
            for (size_t i = 0; i < N * DIT_VIDEO_PATCH; i++) {
                sv += (double)v[i] * v[i];
                sx += (double)image_rows[R * DIT_VIDEO_PATCH + i] *
                      (double)image_rows[R * DIT_VIDEO_PATCH + i];
            }
            fprintf(stderr, "DBG step %d: v rms %.6f  x rms %.6f\n", s,
                    sqrt(sv / (double)(N * DIT_VIDEO_PATCH)),
                    sqrt(sx / (double)(N * DIT_VIDEO_PATCH)));
        }
        int bad_v = 0;
        for (size_t i = 0; i < (size_t)N * DIT_VIDEO_PATCH; i++) {
            if (!isfinite(v[i])) {
                bad_v = 1;
                break;
            }
        }
        if (bad_v) {
            if (step_retries >= 8) {
                h3i_fail(error, error_size,
                         "DiT denoise: non-finite velocity at step %d after "
                         "8 retries (transient GPU memory corruption?)",
                         s);
                ok = 0;
                break;
            }
            step_retries++;
            fprintf(stderr, "h3: denoise hit a non-finite velocity at step "
                            "%d; restoring the step input and retrying "
                            "(%d/8)\n",
                    s, step_retries);
            memcpy(image_rows + R * DIT_VIDEO_PATCH, rows_snap,
                   (size_t)N * DIT_VIDEO_PATCH * sizeof *rows_snap);
            /* The clobber behind a non-finite velocity persists in the
             * row-map tensors, so retrying alone just re-reads the corrupt
             * maps: rebuild them from the deterministic map first (the GPU
             * is idle between steps). */
            if (!h3i_dit_refresh_maps(d, s, error, error_size)) {
                ok = 0;
                break;
            }
            continue;
        }
        step_retries = 0;
        /* Euler velocity update (SPEC §3.12): two separately rounded
         * F32 ops; the reference rows are never touched. */
        if (!h3i_euler_velocity_step(image_rows + R * DIT_VIDEO_PATCH, v,
                                     N * DIT_VIDEO_PATCH, sch->sigma[s],
                                     sch->sigma[s + 1])) {
            if (error != NULL && *error == '\0') {
                h3i_fail(error, error_size, "DiT denoise: Euler update");
            }
            ok = 0;
            break;
        }
        s++;
        if (d->progress != NULL) {
            d->progress("denoise step", s + 1, H3I_STEPS,
                        d->progress_opaque);
        }
    }

done:
    if (d->ane != NULL) {
        h3i_ane_profile(d->ane);
        h3i_ane_ctx_free(d->ane);
        d->ane = NULL;
    }
    tfree(&text);
    free(v);
    free(rows_snap);
    return ok;
}
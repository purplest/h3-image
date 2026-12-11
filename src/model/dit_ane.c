/* Neural Engine DiT path (SPEC §5.5-§5.8). The four matmuls of every
 * block run on the Neural Engine in FP16 with power-of-two divisors; the
 * residual stream, AdaLN, norms, RoPE, attention and gates stay on the
 * GPU in BF16/F32. Overflow raises a divisor (or moves the op to the GPU
 * for good) and the affected step is redone with the BF16 weights. */
#include "model/dit_ane.h"

#include "ane/ane.h"
#include "ane/spec.h"
#include "app/error.h"
#include "gpu/metal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ANE_OP_QKV 0
#define ANE_OP_OUT 1
#define ANE_OP_MLP 2
#define ANE_FLAG_QKV 1u
#define ANE_FLAG_OUT 2u
#define ANE_FLAG_MLP 4u
#define ANE_EXP_STEP 2
#define ANE_EXP_MAX 14
/* auto mode (--neural-split auto): initial fraction before the first
 * measurement, and the cap on runtime row-count switches per run. */
#define ANE_AUTO_PCT 25
#define ANE_AUTO_SWITCHES 3

/* weight-set slots */
#define ANE_RUN_QKV 0
#define ANE_RUN_OUT 1
#define ANE_RUN_MLPIN 2
#define ANE_RUN_DOWN 3
#define ANE_W_QKV 0
#define ANE_W_OUT 1
#define ANE_W_GATE 2
#define ANE_W_UP 3
#define ANE_W_DOWN 4
#define ANE_W_COUNT 5

struct h3i_ane_ctx {
    h3i_ane_runner *runner;
    uint32_t seq;
    uint32_t rows;
    int exponent[H3I_DIT_BLOCKS][3];
    int initial[H3I_DIT_BLOCKS][3];
    h3i_gpu_tensor *w16[2][ANE_W_COUNT];
    int w16_block[2];
    int w16_up_exp[2];
    h3i_gpu_tensor *x16, *qkv16, *heads16, *h16, *y16;
    h3i_gpu_tensor *flag;
    /* Row split (H3I_NEURAL_SPLIT): krows of every matmul run on the ANE,
     * the grows-row GPU suffix runs on the GPU and is committed ahead of
     * the ANE prediction so the two engines overlap. 0 = off. */
    int split_pct;
    uint32_t krows, grows;
    h3i_gpu_tensor *tA, *tB; /* GPU scratch for the GPU-side slices */
    void *host;              /* host scratch for the slice read-backs */
    /* auto mode: warm-start fraction cache per device+shape, runtime
     * adaptation counters and the step-boundary timing snapshots */
    int auto_mode;
    int switches;
    double last_ne, last_gpu;
    char dir[1024];
    char cache_path[1024];
    double gpu_seconds;
    uint64_t redone;
    int raised;
    int moved;
};

static const int ANE_INIT_EXP[3] = {0, 2, 4};
static const struct {
    unsigned b;
    int op;
    int e;
} ANE_OVERRIDE[] = {{39, ANE_OP_MLP, 8}, {45, ANE_OP_MLP, 8},
                    {43, ANE_OP_MLP, 6}};

static double ane_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Auto-mode warm-start cache: the row count the previous run settled
 * on, keyed by device and sequence length in the ANE cache dir. */
static int ane_read_rows(const char *path)
{
    FILE *f = path[0] != '\0' ? fopen(path, "r") : NULL;
    if (f == NULL) {
        return 0;
    }
    unsigned v = 0;
    int ok = fscanf(f, "%u", &v) == 1 && v > 0;
    fclose(f);
    return ok ? (int)v : 0;
}

static void ane_write_rows(const char *path, uint32_t rows)
{
    FILE *f = path[0] != '\0' ? fopen(path, "w") : NULL;
    if (f == NULL) {
        return;
    }
    fprintf(f, "%u\n", rows);
    fclose(f);
}

/* (Re)allocate the split-mode scratch for the current grows. */
static int ane_alloc_scratch(h3i_ane_ctx *c, h3i_gpu *gpu)
{
    if (c->tA != NULL) {
        h3i_gpu_tensor_free(c->tA);
        c->tA = NULL;
    }
    if (c->tB != NULL) {
        h3i_gpu_tensor_free(c->tB);
        c->tB = NULL;
    }
    free(c->host);
    c->host = NULL;
    if (c->krows == 0) {
        return 1;
    }
    size_t a = (size_t)c->grows *
               (H3I_DIT_HIDDEN > DIT_FFN ? H3I_DIT_HIDDEN : DIT_FFN);
    size_t b = (size_t)c->grows *
               (3u * DIT_INNER > 2u * DIT_FFN ? 3u * DIT_INNER : 2u * DIT_FFN);
    c->tA = h3i_gpu_tensor_new_bf16(gpu, a);
    c->tB = h3i_gpu_tensor_new_bf16(gpu, b);
    c->host = malloc((b + 1) * 2);
    return c->tA != NULL && c->tB != NULL && c->host != NULL;
}

static h3i_gpu_tensor *ane_f16(h3i_gpu *gpu, size_t bytes)
{
    h3i_gpu_tensor *t = h3i_gpu_tensor_new_i8(gpu, bytes);
    if (t != NULL) {
        memset(h3i_gpu_tensor_contents(t), 0, bytes);
    }
    return t;
}

h3i_ane_ctx *h3i_ane_ctx_create(h3i_dit *d, uint32_t seq, char *error,
                                size_t error_size)
{
    h3i_ane_ctx *c = (h3i_ane_ctx *)calloc(1, sizeof *c);
    if (c == NULL) {
        h3i_fail(error, error_size, "ANE: out of memory");
        return NULL;
    }
    c->seq = seq;
    c->rows = h3i_ane_rows_for(seq);
    if (c->rows == 0) {
        h3i_fail(error, error_size, "ANE: empty sequence");
        free(c);
        return NULL;
    }
    for (unsigned b = 0; b < H3I_DIT_BLOCKS; b++) {
        for (int o = 0; o < 3; o++) {
            c->initial[b][o] = ANE_INIT_EXP[o];
            c->exponent[b][o] = ANE_INIT_EXP[o];
        }
    }
    for (size_t i = 0; i < sizeof ANE_OVERRIDE / sizeof *ANE_OVERRIDE;
         i++) {
        c->initial[ANE_OVERRIDE[i].b][ANE_OVERRIDE[i].op] =
            ANE_OVERRIDE[i].e;
        c->exponent[ANE_OVERRIDE[i].b][ANE_OVERRIDE[i].op] =
            ANE_OVERRIDE[i].e;
    }
    const char *dir = getenv("H3I_ANE");
    const char *split_env = getenv("H3I_NEURAL_SPLIT");
    c->auto_mode = split_env != NULL && strcmp(split_env, "auto") == 0;
    uint32_t ane_rows = c->rows;
    if (c->auto_mode) {
        /* Warm start from the previous run's decision, else 25%; the
         * runtime adaptation refines it from step 1 onwards. */
        h3i_device_info di;
        char dev[128] = "unknown";
        if (h3i_metal_probe(&di, NULL, 0)) {
            size_t i = 0;
            for (; di.name[i] != '\0' && i + 1 < sizeof dev; i++) {
                dev[i] = di.name[i] == ' ' ? '_' : di.name[i];
            }
            dev[i] = '\0';
        }
        snprintf(c->cache_path, sizeof c->cache_path, "%s/auto-%s-r%u.rows",
                 dir != NULL ? dir : "", dev, c->seq);
        int cached = ane_read_rows(c->cache_path);
        uint32_t k = cached > 0 ? (uint32_t)cached : 0;
        if (k == 0 || k % H3I_ANE_ROW_ALIGN != 0 || k >= c->seq) {
            k = (c->seq * ANE_AUTO_PCT / 100 + H3I_ANE_ROW_ALIGN - 1) /
                H3I_ANE_ROW_ALIGN * H3I_ANE_ROW_ALIGN;
        }
        c->krows = k;
        c->grows = c->seq - k;
        c->split_pct = (int)(100ULL * k / c->seq + 0.5);
        ane_rows = k;
    } else if (split_env != NULL && *split_env != '\0') {
        c->split_pct = atoi(split_env);
        if (c->split_pct > 0) {
            /* k covers rows [0,k) on the ANE; the GPU takes [k,seq) —
             * the true sequence length, not the row-aligned ANE count,
             * because the BF16 activation buffers are sized by seq. */
            uint32_t k = (c->seq * (uint32_t)c->split_pct / 100 +
                          H3I_ANE_ROW_ALIGN - 1) /
                         H3I_ANE_ROW_ALIGN * H3I_ANE_ROW_ALIGN;
            if (k == 0 || k >= c->seq) {
                h3i_fail(error, error_size,
                         "ANE: split %d%% leaves no rows for one engine",
                         c->split_pct);
                free(c);
                return NULL;
            }
            c->krows = k;
            c->grows = c->seq - k;
            ane_rows = k;
        }
    }
    snprintf(c->dir, sizeof c->dir, "%s", dir != NULL ? dir : "");
    c->runner = h3i_ane_runner_create(dir, ane_rows, error, error_size);
    if (c->runner == NULL) {
        free(c);
        return NULL;
    }
    h3i_gpu *gpu = d->gpu;
    size_t R = c->rows;
    c->x16 = ane_f16(gpu, R * H3I_DIT_HIDDEN * 2);
    c->qkv16 = ane_f16(gpu, R * 3u * DIT_INNER * 2);
    c->heads16 = ane_f16(gpu, R * DIT_INNER * 2);
    c->h16 = ane_f16(gpu, R * DIT_FFN * 2);
    c->y16 = ane_f16(gpu, R * H3I_DIT_HIDDEN * 2);
    c->flag = h3i_gpu_tensor_new_u32(gpu, 1);
    static const size_t WBYTES[ANE_W_COUNT] = {
        (size_t)5376 * 21504 * 2, (size_t)7168 * 5376 * 2,
        (size_t)14336 * 5376 * 2, (size_t)14336 * 5376 * 2,
        (size_t)14336 * 5376 * 2};
    if (c->krows > 0 && !ane_alloc_scratch(c, gpu)) {
        h3i_fail(error, error_size, "ANE: cannot allocate split scratch");
        h3i_ane_ctx_free(c);
        return NULL;
    }
    int ok = c->x16 != NULL && c->qkv16 != NULL && c->heads16 != NULL &&
             c->h16 != NULL && c->y16 != NULL && c->flag != NULL;
    for (int s = 0; ok && s < 2; s++) {
        for (int i = 0; i < ANE_W_COUNT; i++) {
            c->w16[s][i] = ane_f16(gpu, WBYTES[i]);
            ok = ok && c->w16[s][i] != NULL;
        }
        c->w16_block[s] = -1;
    }
    if (!ok) {
        h3i_fail(error, error_size, "ANE: cannot allocate buffers: %s",
                 h3i_gpu_error(gpu));
        h3i_ane_ctx_free(c);
        return NULL;
    }
    return c;
}

void h3i_ane_ctx_free(h3i_ane_ctx *ctx)
{
    if (ctx == NULL) {
        return;
    }
    h3i_ane_runner_free(ctx->runner);
    free(ctx->host);
    h3i_gpu_tensor *own[] = {ctx->x16,   ctx->qkv16,  ctx->heads16,
                             ctx->h16,   ctx->y16,    ctx->flag,
                             ctx->tA,    ctx->tB,     NULL};
    for (size_t i = 0; i < sizeof own / sizeof *own; i++) {
        if (own[i] != NULL) {
            h3i_gpu_tensor_free(own[i]);
        }
    }
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < ANE_W_COUNT; i++) {
            if (ctx->w16[s][i] != NULL) {
                h3i_gpu_tensor_free(ctx->w16[s][i]);
            }
        }
    }
    free(ctx);
}

/* Transpose the four BF16 weight matrices into the set's FP16 slots
 * (SPEC §5.4); the MLP up projection carries the current divisor. */
static int ane_layout(h3i_ane_ctx *c, h3i_dit *d, unsigned b,
                      h3i_gpu_tensor **w, char *error, size_t error_size)
{
    int set = (int)(b & 1u);
    int up = c->exponent[b][ANE_OP_MLP];
    if (up < 0) {
        up = 0;
    }
    c->w16_up_exp[set] = up;
    float scale_up = ldexpf(1.0f, -up);
    h3i_gpu *gpu = d->gpu;
    int ok = h3i_gpu_transpose_bf16_f16(gpu, c->w16[set][ANE_W_QKV], w[0],
                                        0, 21504, 5376, 1.0f);
    ok = ok && h3i_gpu_transpose_bf16_f16(gpu, c->w16[set][ANE_W_OUT], w[1],
                                          0, 5376, 7168, 1.0f);
    ok = ok && h3i_gpu_transpose_bf16_f16(gpu, c->w16[set][ANE_W_GATE],
                                          w[2], 0, 14336, 5376, 1.0f);
    ok = ok && h3i_gpu_transpose_bf16_f16(gpu, c->w16[set][ANE_W_UP], w[2],
                                          14336, 14336, 5376, scale_up);
    ok = ok && h3i_gpu_transpose_bf16_f16(gpu, c->w16[set][ANE_W_DOWN],
                                          w[3], 0, 5376, 14336, 1.0f);
    if (!ok) {
        h3i_fail(error, error_size, "ANE: weight layout: %s",
                 h3i_gpu_error(d->gpu));
        return 0;
    }
    c->w16_block[set] = (int)b;
    return 1;
}

/* Split mode, GPU half of one linear op, encode half: upload the input
 * slice into tA and matmul it into tB inside the current command buffer;
 * the caller commits it so it runs while the ANE predicts the prefix. */
static int ane_slice_encode(h3i_ane_ctx *c, h3i_dit *d, const void *src,
                            uint32_t in_cols, h3i_gpu_tensor *wt,
                            uint32_t out_cols, char *error,
                            size_t error_size)
{
    h3i_gpu *gpu = d->gpu;
    if (!h3i_gpu_tensor_write_bf16_range(
            c->tA, 0, src, (size_t)c->grows * in_cols)) {
        h3i_fail(error, error_size, "ANE: split slice upload");
        return 0;
    }
    if (!h3i_gpu_linear_bf16(gpu, c->tB, c->tA, wt, NULL, c->grows, in_cols,
                             out_cols)) {
        h3i_fail(error, error_size, "ANE: split slice linear: %s",
                 h3i_gpu_error(gpu));
        return 0;
    }
    return 1;
}

/* Split mode, GPU half, finish half: run after the WAIT that joins the
 * committed slice — read tB back and write it into the BF16 output's row
 * suffix (the ANE wrote the prefix). */
static int ane_slice_finish(h3i_ane_ctx *c, h3i_dit *d, uint32_t out_cols,
                            h3i_gpu_tensor *dst, uint32_t dst_row_off,
                            char *error, size_t error_size)
{
    (void)d;
    if (!h3i_gpu_tensor_read_bf16(c->tB, c->host,
                                  (size_t)c->grows * out_cols)) {
        h3i_fail(error, error_size, "ANE: split slice read-back");
        return 0;
    }
    if (!h3i_gpu_tensor_write_bf16_range(
            dst, (size_t)dst_row_off * out_cols, c->host,
            (size_t)c->grows * out_cols)) {
        h3i_fail(error, error_size, "ANE: split slice write-out");
        return 0;
    }
    return 1;
}

/* Split mode, GPU half of the MLP op (fc1, swiglu, down): tA carries the
 * input slice and then the activated rows; the down result lands in tB
 * for ane_slice_finish. */
static int ane_slice_mlp_encode(h3i_ane_ctx *c, h3i_dit *d, const void *src,
                                h3i_gpu_tensor *w2, h3i_gpu_tensor *w3,
                                char *error, size_t error_size)
{
    h3i_gpu *gpu = d->gpu;
    if (!h3i_gpu_tensor_write_bf16_range(
            c->tA, 0, src, (size_t)c->grows * H3I_DIT_HIDDEN) ||
        !h3i_gpu_linear_bf16(gpu, c->tB, c->tA, w2, NULL, c->grows,
                             H3I_DIT_HIDDEN, 2u * DIT_FFN) ||
        !h3i_gpu_swiglu_bf16(gpu, c->tA, c->tB, c->grows, DIT_FFN) ||
        !h3i_gpu_linear_bf16(gpu, c->tB, c->tA, w3, NULL, c->grows, DIT_FFN,
                             H3I_DIT_HIDDEN)) {
        h3i_fail(error, error_size, "ANE: split gpu mlp: %s",
                 h3i_gpu_error(gpu));
        return 0;
    }
    return 1;
}

/* Auto mode, runtime adaptation: at a step boundary compare the
 * previous step's ANE prediction time against its GPU wait time and
 * nudge the ANE row count toward whichever engine was less loaded.
 * Bounded (ANE_AUTO_SWITCHES per run) with 1.5x hysteresis so noise
 * cannot oscillate it. The new runner is loaded from (or compiled
 * into) the cache, so a switch costs a cache hit after the first
 * run at that row count. */
static int ane_adapt(h3i_ane_ctx *c, h3i_dit *d, unsigned s, char *error,
                     size_t error_size)
{
    if (!c->auto_mode || c->switches >= ANE_AUTO_SWITCHES) {
        return 1;
    }
    double ne = h3i_ane_seconds(c->runner);
    double gpu = c->gpu_seconds;
    double d_ne = ne - c->last_ne;
    double d_gpu = gpu - c->last_gpu;
    c->last_ne = ne;
    c->last_gpu = gpu;
    uint32_t k = c->krows;
    uint32_t k2 = k;
    if (d_ne > 1.5 * d_gpu && k > 64) {
        /* shrink rounds DOWN to the row alignment (rounding up would
         * make a shrink a no-op and deadlock the controller) */
        k2 = (k * 3 / 4 / H3I_ANE_ROW_ALIGN) * H3I_ANE_ROW_ALIGN;
        if (k2 < 64) {
            k2 = 64;
        }
    } else if (d_gpu > 1.5 * d_ne && k + 64 < c->seq) {
        k2 = (k * 4 / 3 + H3I_ANE_ROW_ALIGN - 1) / H3I_ANE_ROW_ALIGN *
             H3I_ANE_ROW_ALIGN;
        if (k2 > c->seq - 64) {
            k2 = c->seq - 64;
        }
    } else {
        return 1;
    }
    if (k2 == k) {
        return 1;
    }
    h3i_ane_runner *next =
        h3i_ane_runner_create(c->dir, k2, error, error_size);
    if (next == NULL) {
        return 0;
    }
    h3i_ane_runner_free(c->runner);
    c->runner = next;
    /* the new runner's prediction clock starts at zero; rebase the
     * adaptation baseline or the next delta goes negative */
    c->last_ne = h3i_ane_seconds(c->runner);
    c->krows = k2;
    c->grows = c->seq - k2;
    if (!ane_alloc_scratch(c, d->gpu)) {
        h3i_fail(error, error_size, "ANE: auto scratch realloc failed");
        return 0;
    }
    c->switches++;
    fprintf(stderr,
            "h3-image: Neural Engine auto: step %u: ANE %.2fs vs GPU %.2fs "
            "-> %u rows on the ANE (%d%% of %u)\n",
            s, d_ne, d_gpu, k2, (int)(100ULL * k2 / c->seq + 0.5), c->seq);
    return 1;
}

/* submit + wait + time, then reopen a command buffer (SPEC §5.6 WAIT). */
static int ane_wait(h3i_ane_ctx *c, h3i_dit *d, char *error,
                    size_t error_size)
{
    double t0 = ane_now();
    if (!h3i_gpu_submit(d->gpu)) {
        h3i_fail(error, error_size, "ANE: wait: %s", h3i_gpu_error(d->gpu));
        return 0;
    }
    c->gpu_seconds += ane_now() - t0;
    if (!h3i_gpu_begin(d->gpu)) {
        h3i_fail(error, error_size, "ANE: begin after wait: %s",
                 h3i_gpu_error(d->gpu));
        return 0;
    }
    return 1;
}

/* Read and clear the overflow flag through shared memory. */
static int ane_flag(h3i_ane_ctx *c, h3i_dit *d, uint32_t *bits,
                    char *error, size_t error_size)
{
    uint32_t zero = 0;
    if (!h3i_gpu_tensor_read_u32(c->flag, bits, 1)) {
        h3i_fail(error, error_size, "ANE: flag read: %s",
                 h3i_gpu_error(d->gpu));
        return 0;
    }
    if (!h3i_gpu_tensor_write_u32(c->flag, &zero, 1)) {
        h3i_fail(error, error_size, "ANE: flag clear: %s",
                 h3i_gpu_error(d->gpu));
        return 0;
    }
    return 1;
}

static void ane_overflow(h3i_ane_ctx *c, unsigned b, int op)
{
    c->redone++;
    int e = c->exponent[b][op];
    if (e >= 0) {
        int next = e + ANE_EXP_STEP;
        if (next > ANE_EXP_MAX) {
            c->exponent[b][op] = -1;
            c->moved++;
        } else {
            c->exponent[b][op] = next;
            c->raised++;
        }
    }
}

int h3i_ane_block(h3i_ane_ctx *c, h3i_dit *d, unsigned b, unsigned s,
                  uint32_t seq, const h3i_gpu_tensor *mtab,
                  const h3i_gpu_tensor *row_map, char *error,
                  size_t error_size)
{
    (void)s;
    h3i_gpu *gpu = d->gpu;
    int set = (int)(b & 1u);
    int *e = c->exponent[b];
    int prefetch = (b + 1 < H3I_DIT_BLOCKS);
    /* Auto mode: at each step boundary, adapt the row split from the
     * previous step's engine timings (no-op unless --neural-split auto). */
    if (b == 0 && s > 0 && !ane_adapt(c, d, s, error, error_size)) {
        return 0;
    }
    if (!h3i_gpu_has_command(gpu) && !h3i_gpu_begin(gpu)) {
        h3i_fail(error, error_size, "ANE: begin: %s",
                 h3i_gpu_error(gpu));
        return 0;
    }
    h3i_gpu_tensor *w[4] = {NULL, NULL, NULL, NULL};
    if (!h3i_stream_acquire(d->stream, b, w, error, error_size)) {
        return 0;
    }
    if (c->w16_block[set] != (int)b) {
        if (!ane_layout(c, d, b, w, error, error_size)) {
            return 0;
        }
    }
    /* AdaLN (attention) + FP16 handoff of its output. */
    if (!h3i_gpu_adaln_bf16(gpu, d->mod_att, d->hidden, d->blocks[b].norm1,
                            mtab, row_map, seq, H3I_DIT_HIDDEN, DIT_SLOTS,
                            0, 1, DIT_EPS)) {
        h3i_fail(error, error_size, "ANE: adaln att: %s",
                 h3i_gpu_error(gpu));
        return 0;
    }
    if (e[ANE_OP_QKV] >= 0) {
        if (!h3i_gpu_bf16_to_f16(gpu, c->x16, d->mod_att,
                                 (size_t)seq * H3I_DIT_HIDDEN,
                                 ldexpf(1.0f, -e[ANE_OP_QKV]))) {
            h3i_fail(error, error_size, "ANE: x16: %s",
                     h3i_gpu_error(gpu));
            return 0;
        }
    }
    if (!ane_wait(c, d, error, error_size)) {
        return 0;
    }
    if (prefetch) {
        /* Decode + lay out block b+1 into the other set and commit it:
         * the GPU runs it while this thread calls the NE (SPEC §5.7). */
        h3i_gpu_tensor *wn[4] = {NULL, NULL, NULL, NULL};
        if (!h3i_stream_acquire(d->stream, b + 1, wn, error,
                                error_size)) {
            return 0;
        }
        if (!ane_layout(c, d, b + 1, wn, error, error_size)) {
            return 0;
        }
        if (!h3i_gpu_commit(gpu)) {
            h3i_fail(error, error_size, "ANE: commit: %s",
                     h3i_gpu_error(gpu));
            return 0;
        }
    }
    if (e[ANE_OP_QKV] >= 0) {
        void *io[3];
        io[0] = h3i_gpu_tensor_contents(c->x16);
        io[1] = h3i_gpu_tensor_contents(c->w16[set][ANE_W_QKV]);
        io[2] = h3i_gpu_tensor_contents(c->qkv16);
        size_t qkv_rows = seq;
        if (c->split_pct > 0) {
            qkv_rows = c->krows;
            if (!ane_slice_encode(
                    c, d,
                    (const char *)h3i_gpu_tensor_contents(d->mod_att) +
                        (size_t)c->krows * H3I_DIT_HIDDEN * 2,
                    H3I_DIT_HIDDEN, w[0], 3u * DIT_INNER, error,
                    error_size) ||
                !h3i_gpu_commit(gpu)) {
                return 0;
            }
            /* the ANE model takes the row prefix [0,k); the GPU slice
             * covers the suffix [k,seq) and is joined below */
        }
        if (!h3i_ane_predict(c->runner, ANE_RUN_QKV, io, error,
                             error_size)) {
            return 0;
        }
        if (c->split_pct > 0 &&
            (!ane_wait(c, d, error, error_size) ||
             !ane_slice_finish(c, d, 3u * DIT_INNER, d->qkv, c->krows,
                               error, error_size))) {
            return 0;
        }
        if (!h3i_gpu_f16_to_bf16_checked(
                gpu, d->qkv, c->qkv16, qkv_rows * 3u * DIT_INNER,
                ldexpf(1.0f, e[ANE_OP_QKV]), c->flag, ANE_FLAG_QKV)) {
            h3i_fail(error, error_size, "ANE: qkv back: %s",
                     h3i_gpu_error(gpu));
            return 0;
        }
    } else {
        if (!h3i_gpu_linear_bf16(gpu, d->qkv, d->mod_att, w[0], NULL, seq,
                                 H3I_DIT_HIDDEN, 3u * DIT_INNER)) {
            h3i_fail(error, error_size, "ANE: qkv gpu: %s",
                     h3i_gpu_error(gpu));
            return 0;
        }
    }
    if (!h3i_gpu_qkv_rope_bf16(gpu, d->query, d->key, d->value, d->qkv,
                               d->rope_cos, d->rope_sin, d->blocks[b].q_norm,
                               d->blocks[b].k_norm, seq, DIT_HEADS,
                               DIT_HEAD_DIM, DIT_ROPE_HALF, DIT_EPS,
                               d->qkv_grouped)) {
        h3i_fail(error, error_size, "ANE: rope: %s", h3i_gpu_error(gpu));
        return 0;
    }
    if (!h3i_gpu_sdpa_bf16(gpu, d->attn, d->query, d->key, d->value, seq,
                           DIT_HEADS, DIT_HEAD_DIM, DIT_ATTN_SCALE)) {
        h3i_fail(error, error_size, "ANE: sdpa: %s", h3i_gpu_error(gpu));
        return 0;
    }
    if (e[ANE_OP_OUT] >= 0) {
        if (!h3i_gpu_bf16_to_f16(gpu, c->heads16, d->attn,
                                 (size_t)seq * DIT_INNER,
                                 ldexpf(1.0f, -e[ANE_OP_OUT]))) {
            h3i_fail(error, error_size, "ANE: heads16: %s",
                     h3i_gpu_error(gpu));
            return 0;
        }
    }
    if (!ane_wait(c, d, error, error_size)) {
        return 0;
    }
    uint32_t bits = 0;
    if (!ane_flag(c, d, &bits, error, error_size)) {
        return 0;
    }
    if ((bits & ANE_FLAG_QKV) != 0 && e[ANE_OP_QKV] >= 0) {
        ane_overflow(c, b, ANE_OP_QKV);
        if (!h3i_gpu_linear_bf16(gpu, d->qkv, d->mod_att, w[0], NULL, seq,
                                 H3I_DIT_HIDDEN, 3u * DIT_INNER) ||
            !h3i_gpu_qkv_rope_bf16(gpu, d->query, d->key, d->value, d->qkv,
                                   d->rope_cos, d->rope_sin,
                                   d->blocks[b].q_norm, d->blocks[b].k_norm,
                                   seq, DIT_HEADS, DIT_HEAD_DIM,
                                   DIT_ROPE_HALF, DIT_EPS, d->qkv_grouped) ||
            !h3i_gpu_sdpa_bf16(gpu, d->attn, d->query, d->key, d->value,
                               seq, DIT_HEADS, DIT_HEAD_DIM, DIT_ATTN_SCALE)) {
            h3i_fail(error, error_size, "ANE: qkv redo: %s",
                     h3i_gpu_error(gpu));
            return 0;
        }
        if (e[ANE_OP_OUT] >= 0) {
            if (!h3i_gpu_bf16_to_f16(gpu, c->heads16, d->attn,
                                     (size_t)seq * DIT_INNER,
                                     ldexpf(1.0f, -e[ANE_OP_OUT]))) {
                h3i_fail(error, error_size, "ANE: heads16 redo: %s",
                         h3i_gpu_error(gpu));
                return 0;
            }
        }
        if (!ane_wait(c, d, error, error_size)) {
            return 0;
        }
    }
    int out_gpu = e[ANE_OP_OUT] < 0;
    if (!out_gpu) {
        void *io[3];
        io[0] = h3i_gpu_tensor_contents(c->heads16);
        io[1] = h3i_gpu_tensor_contents(c->w16[set][ANE_W_OUT]);
        io[2] = h3i_gpu_tensor_contents(c->y16);
        size_t out_rows = seq;
        if (c->split_pct > 0) {
            out_rows = c->krows;
            if (!ane_slice_encode(
                    c, d,
                    (const char *)h3i_gpu_tensor_contents(d->attn) +
                        (size_t)c->krows * DIT_INNER * 2,
                    DIT_INNER, w[1], H3I_DIT_HIDDEN, error, error_size) ||
                !h3i_gpu_commit(gpu)) {
                return 0;
            }
        }
        if (!h3i_ane_predict(c->runner, ANE_RUN_OUT, io, error,
                             error_size)) {
            return 0;
        }
        if (c->split_pct > 0 &&
            (!ane_wait(c, d, error, error_size) ||
             !ane_slice_finish(c, d, H3I_DIT_HIDDEN, d->branch, c->krows,
                               error, error_size))) {
            return 0;
        }
        if (!h3i_gpu_f16_to_bf16_checked(
                gpu, d->branch, c->y16, out_rows * H3I_DIT_HIDDEN,
                ldexpf(1.0f, e[ANE_OP_OUT]), c->flag, ANE_FLAG_OUT)) {
            h3i_fail(error, error_size, "ANE: out back: %s",
                     h3i_gpu_error(gpu));
            return 0;
        }
        if (!ane_wait(c, d, error, error_size)) {
            return 0;
        }
        if (!ane_flag(c, d, &bits, error, error_size)) {
            return 0;
        }
        out_gpu = (bits & ANE_FLAG_OUT) != 0;
        if (out_gpu) {
            ane_overflow(c, b, ANE_OP_OUT);
        }
    }
    if (out_gpu) {
        if (!h3i_gpu_linear_bf16(gpu, d->branch, d->attn, w[1], NULL, seq,
                                 DIT_INNER, H3I_DIT_HIDDEN)) {
            h3i_fail(error, error_size, "ANE: out gpu: %s",
                     h3i_gpu_error(gpu));
            return 0;
        }
    }
    if (!h3i_gpu_gate_bf16(gpu, d->hidden, d->hidden, d->branch, mtab,
                           row_map, seq, H3I_DIT_HIDDEN, DIT_SLOTS, 2)) {
        h3i_fail(error, error_size, "ANE: gate att: %s",
                 h3i_gpu_error(gpu));
        return 0;
    }
    if (!h3i_gpu_adaln_bf16(gpu, d->mod_mlp, d->hidden, d->blocks[b].norm2,
                            mtab, row_map, seq, H3I_DIT_HIDDEN, DIT_SLOTS,
                            3, 4, DIT_EPS)) {
        h3i_fail(error, error_size, "ANE: adaln mlp: %s",
                 h3i_gpu_error(gpu));
        return 0;
    }
    if (e[ANE_OP_MLP] >= 0) {
        if (!h3i_gpu_bf16_to_f16(gpu, c->x16, d->mod_mlp,
                                 (size_t)seq * H3I_DIT_HIDDEN, 1.0f)) {
            h3i_fail(error, error_size, "ANE: x16 mlp: %s",
                     h3i_gpu_error(gpu));
            return 0;
        }
    }
    if (!ane_wait(c, d, error, error_size)) {
        return 0;
    }
    int mlp_gpu = e[ANE_OP_MLP] < 0;
    if (!mlp_gpu) {
        /* mlpin: {x, wg, wu, h16}; down: {h16, down, y16}. */
        void *io_mlp[4] = {
            h3i_gpu_tensor_contents(c->x16),
            h3i_gpu_tensor_contents(c->w16[set][ANE_W_GATE]),
            h3i_gpu_tensor_contents(c->w16[set][ANE_W_UP]),
            h3i_gpu_tensor_contents(c->h16)};
        void *io_down[3] = {
            h3i_gpu_tensor_contents(c->h16),
            h3i_gpu_tensor_contents(c->w16[set][ANE_W_DOWN]),
            h3i_gpu_tensor_contents(c->y16)};
        size_t mlp_rows = seq;
        if (c->split_pct > 0) {
            mlp_rows = c->krows;
            if (!ane_slice_mlp_encode(
                    c, d,
                    (const char *)h3i_gpu_tensor_contents(d->mod_mlp) +
                        (size_t)c->krows * H3I_DIT_HIDDEN * 2,
                    w[2], w[3], error, error_size) ||
                !h3i_gpu_commit(gpu)) {
                return 0;
            }
        }
        if (!h3i_ane_predict(c->runner, ANE_RUN_MLPIN, io_mlp, error,
                             error_size) ||
            !h3i_ane_predict(c->runner, ANE_RUN_DOWN, io_down, error,
                             error_size)) {
            return 0;
        }
        if (c->split_pct > 0 &&
            (!ane_wait(c, d, error, error_size) ||
             !ane_slice_finish(c, d, H3I_DIT_HIDDEN, d->mlp_out, c->krows,
                               error, error_size))) {
            return 0;
        }
        float scale = ldexpf(1.0f, c->w16_up_exp[set]);
        if (!h3i_gpu_f16_to_bf16_checked(
                gpu, d->mlp_out, c->y16, mlp_rows * H3I_DIT_HIDDEN,
                scale, c->flag, ANE_FLAG_MLP)) {
            h3i_fail(error, error_size, "ANE: mlp back: %s",
                     h3i_gpu_error(gpu));
            return 0;
        }
        if (!ane_wait(c, d, error, error_size)) {
            return 0;
        }
        if (!ane_flag(c, d, &bits, error, error_size)) {
            return 0;
        }
        mlp_gpu = (bits & ANE_FLAG_MLP) != 0;
        if (mlp_gpu) {
            ane_overflow(c, b, ANE_OP_MLP);
        }
    }
    if (mlp_gpu) {
        if (!h3i_gpu_linear_bf16(gpu, d->fc1_out, d->mod_mlp, w[2], NULL,
                                 seq, H3I_DIT_HIDDEN, 2u * DIT_FFN) ||
            !h3i_gpu_swiglu_bf16(gpu, d->activated, d->fc1_out, seq,
                                 DIT_FFN) ||
            !h3i_gpu_linear_bf16(gpu, d->mlp_out, d->activated, w[3], NULL,
                                 seq, DIT_FFN, H3I_DIT_HIDDEN)) {
            h3i_fail(error, error_size, "ANE: mlp gpu: %s",
                     h3i_gpu_error(gpu));
            return 0;
        }
    }
    if (!h3i_gpu_gate_bf16(gpu, d->hidden, d->hidden, d->mlp_out, mtab,
                           row_map, seq, H3I_DIT_HIDDEN, DIT_SLOTS, 5)) {
        h3i_fail(error, error_size, "ANE: gate mlp: %s",
                 h3i_gpu_error(gpu));
        return 0;
    }
    /* SPEC §5.6: the ANE schedule submits once per block. */
    if (!h3i_gpu_submit(gpu)) {
        h3i_fail(error, error_size, "ANE: submit: %s",
                 h3i_gpu_error(gpu));
        return 0;
    }
    return 1;
}

void h3i_ane_profile(const h3i_ane_ctx *c)
{
    if (c == NULL) {
        return;
    }
    fprintf(stderr,
            "h3-image: Neural Engine %.1f s in predictions, GPU phases "
            "%.1f s; %llu overflowing operations redone on the GPU, %d "
            "divisors raised, %d operations moved to the GPU, %llu output "
            "copies\n",
            h3i_ane_seconds(c->runner), c->gpu_seconds,
            (unsigned long long)c->redone, c->raised, c->moved,
            (unsigned long long)h3i_ane_copies(c->runner));
    if (c->krows > 0) {
        fprintf(stderr,
                "h3-image: Neural Engine split: %d%% of rows on the ANE "
                "(%u of %u rows)%s\n",
                (int)(100ULL * c->krows / c->seq + 0.5), c->krows, c->seq,
                c->auto_mode ? " (auto)" : "");
    }
    if (c->auto_mode && c->krows > 0) {
        ane_write_rows(c->cache_path, c->krows);
    }
    static const char *const OPNAME[3] = {"QKV", "attention output", "MLP"};
    for (unsigned b = 0; b < H3I_DIT_BLOCKS; b++) {
        for (int o = 0; o < 3; o++) {
            if (c->exponent[b][o] < 0) {
                fprintf(stderr, "h3-image:   block %u %s: on the GPU\n", b,
                        OPNAME[o]);
            } else if (c->exponent[b][o] > c->initial[b][o]) {
                fprintf(stderr,
                        "h3-image:   block %u %s: divisor raised from 2^%d "
                        "to 2^%d\n",
                        b, OPNAME[o], c->initial[b][o], c->exponent[b][o]);
            }
        }
    }
}
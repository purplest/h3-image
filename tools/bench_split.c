/* bench_split [rows] — row-split ANE+GPU concurrency experiment.
 *
 * For the DiT qkv matmul shape [rows,5376] x [5376,21504] this sweeps the
 * ANE row fraction (25/50/75%) and, per fraction, measures:
 *   - the ANE prediction on its row slice (zero-copy into the shared
 *     output buffer prefix),
 *   - the GPU matmul on the remaining rows INCLUDING the boundary copies
 *     a real pipeline split would pay (input slice uploaded, output slice
 *     read back and memcpy'd into the shared buffer suffix),
 *   - both halves running concurrently (ANE on a pthread, GPU on the main
 *     thread), which is the hybrid's wall time for the full row count.
 * The fraction with the lowest concurrent wall time is the recommended
 * split for this device; the table also prints each half-engine alone.
 *
 * ANE models come from (or are compiled into) the same cache the
 * --neural-engine path uses: H3I_ANE, else $HOME/Library/Caches/h3-image/
 * neural-engine. The runner API keeps one live model set per process, so
 * fractions are measured one after another. Timings are single-shot, best
 * of three repetitions. */
#include "ane/ane.h"
#include "ane/spec.h"
#include "app/clock.h"
#include "app/paths.h"
#include "gpu/gpu.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CIN 5376u
#define COUT 21504u

static uint16_t rand_bf16_small(void)
{
    /* values in ±[0.5, 1): no overflow in accumulated matmuls */
    return (uint16_t)(0x3F00u | (uint32_t)(rand() & 0x007F) |
                      ((uint32_t)(rand() & 1) << 15));
}

static void fill_bf16(uint16_t *p, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        p[i] = rand_bf16_small();
    }
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n);
    if (p == NULL) {
        fprintf(stderr, "bench_split: out of memory\n");
        exit(1);
    }
    return p;
}

typedef struct {
    h3i_ane_runner *runner;
    void *io[3];
    int ok;
} ane_job;

static void *ane_run(void *arg)
{
    ane_job *j = arg;
    char err[256] = {0};
    j->ok = h3i_ane_predict(j->runner, 0, j->io, err, sizeof err);
    if (!j->ok) {
        fprintf(stderr, "bench_split: ANE predict: %s\n", err);
    }
    return NULL;
}

static double ane_once(h3i_ane_runner *r, void **io)
{
    char err[256] = {0};
    double t0 = h3i_now();
    if (!h3i_ane_predict(r, 0, io, err, sizeof err)) {
        fprintf(stderr, "bench_split: ANE predict: %s\n", err);
        exit(1);
    }
    return h3i_now() - t0;
}

/* GPU side of a split: upload the input slice, matmul it, read the result
 * back and memcpy it into the output buffer suffix — everything a real
 * pipeline split pays, copies included. */
typedef struct {
    h3i_gpu *g;
    h3i_gpu_tensor *tw, *tin, *tout;
    uint16_t *x;   /* full input buffer, GPU rows start at ka */
    uint16_t *y;   /* full output buffer, GPU rows written at ka */
    uint16_t *yout;
    uint32_t ka, kg;
} gpu_slice;

static void gpu_slice_once(void *arg)
{
    gpu_slice *s = arg;
    h3i_gpu *g = s->g;
    if (!h3i_gpu_begin(g) ||
        !h3i_gpu_tensor_write_bf16_range(
            s->tin, 0, s->x + (size_t)s->ka * CIN, (size_t)s->kg * CIN) ||
        !h3i_gpu_linear_bf16(g, s->tout, s->tin, s->tw, NULL, s->kg, CIN,
                             COUT) ||
        !h3i_gpu_submit(g) ||
        !h3i_gpu_tensor_read_bf16(s->tout, s->yout, (size_t)s->kg * COUT)) {
        return;
    }
    memcpy(s->y + (size_t)s->ka * COUT, s->yout, (size_t)s->kg * COUT * 2);
}

int main(int argc, char **argv)
{
    uint32_t rows = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 10) : 4096;
    if (rows % 4 != 0 || rows < 4 * H3I_ANE_ROW_ALIGN) {
        fprintf(stderr, "usage: bench_split ROWS (multiple of 256)\n");
        return 2;
    }

    char dir[1024];
    const char *env = getenv("H3I_ANE");
    const char *home = getenv("HOME");
    if (env != NULL && *env != '\0') {
        snprintf(dir, sizeof dir, "%s", env);
    } else if (home != NULL && *home != '\0') {
        snprintf(dir, sizeof dir,
                 "%s/Library/Caches/h3-image/neural-engine", home);
    } else {
        fprintf(stderr, "bench_split: no HOME and no H3I_ANE\n");
        return 1;
    }

    char err[256] = {0};
    uint16_t *x = (uint16_t *)xmalloc((size_t)rows * CIN * 2);
    uint16_t *y = (uint16_t *)xmalloc((size_t)rows * COUT * 2);
    uint16_t *w = (uint16_t *)xmalloc((size_t)CIN * COUT * 2);
    srand(1);
    fill_bf16(x, (size_t)rows * CIN);
    fill_bf16(w, (size_t)CIN * COUT);

    char shaders[4096];
    if (h3i_shader_path(shaders, sizeof shaders) == NULL) {
        fprintf(stderr, "bench_split: cannot find build/h3i_shaders.metal\n");
        return 1;
    }
    h3i_gpu *g = h3i_gpu_create(shaders, err, sizeof err);
    if (g == NULL) {
        fprintf(stderr, "bench_split: %s\n", err);
        return 1;
    }
    h3i_gpu_tensor *tw = h3i_gpu_tensor_from_bf16(g, w, (size_t)CIN * COUT);
    if (tw == NULL) {
        fprintf(stderr, "bench_split: cannot create weight tensor\n");
        return 1;
    }

    /* GPU-only reference at the full row count */
    double t_gpu_full = 1e30;
    h3i_gpu_tensor *tx = h3i_gpu_tensor_from_bf16(g, x, (size_t)rows * CIN);
    h3i_gpu_tensor *ty = h3i_gpu_tensor_new_bf16(g, (size_t)rows * COUT);
    for (int it = 0; it < 3; it++) {
        double t0 = h3i_now();
        if (!h3i_gpu_begin(g) ||
            !h3i_gpu_linear_bf16(g, ty, tx, tw, NULL, rows, CIN, COUT) ||
            !h3i_gpu_submit(g)) {
            fprintf(stderr, "bench_split: gpu: %s\n", h3i_gpu_error(g));
            return 1;
        }
        double dt = h3i_now() - t0;
        if (dt < t_gpu_full) t_gpu_full = dt;
    }

    printf("bench_split rows=%u, GPU full %6.1f ms\n", rows,
           t_gpu_full * 1e3);
    printf("  frac  ANE ms   GPU ms   concurrent ms   vs GPU full\n");

    static const int fracs[3] = {25, 50, 75};
    double best_par = 1e30;
    int best_frac = -1;
    for (int i = 0; i < 3; i++) {
        uint32_t ka = (rows * (uint32_t)fracs[i] / 100 + H3I_ANE_ROW_ALIGN -
                       1) /
                      H3I_ANE_ROW_ALIGN * H3I_ANE_ROW_ALIGN;
        uint32_t kg = rows - ka;
        if (ka == 0 || kg == 0) {
            continue;
        }
        h3i_ane_runner *r = h3i_ane_runner_create(dir, ka, err, sizeof err);
        if (r == NULL) {
            fprintf(stderr, "bench_split: runner r%u: %s\n", ka, err);
            continue;
        }
        /* per-fraction GPU-side tensors and the slice bookkeeping */
        gpu_slice s;
        s.g = g;
        s.tw = tw;
        s.x = x;
        s.y = y;
        s.ka = ka;
        s.kg = kg;
        s.tin = h3i_gpu_tensor_new_bf16(g, (size_t)kg * CIN);
        s.tout = h3i_gpu_tensor_new_bf16(g, (size_t)kg * COUT);
        s.yout = (uint16_t *)xmalloc((size_t)kg * COUT * 2);
        if (s.tin == NULL || s.tout == NULL) {
            fprintf(stderr, "bench_split: slice tensors\n");
            return 1;
        }

        void *io[3] = {x, w, y};
        double t_ane = 1e30, t_gpu = 1e30, t_par = 1e30;
        for (int it = 0; it < 3; it++) {
            double t = ane_once(r, io);
            if (t < t_ane) t_ane = t;
        }
        for (int it = 0; it < 3; it++) {
            double t0 = h3i_now();
            gpu_slice_once(&s);
            double dt = h3i_now() - t0;
            if (dt < t_gpu) t_gpu = dt;
        }
        ane_job job;
        job.runner = r;
        job.io[0] = x;
        job.io[1] = w;
        job.io[2] = y;
        pthread_t th;
        for (int it = 0; it < 3; it++) {
            job.ok = 0;
            double t0 = h3i_now();
            if (pthread_create(&th, NULL, ane_run, &job) != 0) {
                fprintf(stderr, "bench_split: pthread_create failed\n");
                return 1;
            }
            gpu_slice_once(&s);
            pthread_join(th, NULL);
            double dt = h3i_now() - t0;
            if (!job.ok) {
                return 1;
            }
            if (dt < t_par) t_par = dt;
        }
        printf("  %2d%%  %7.1f  %7.1f  %10.1f  %8.2fx\n", fracs[i],
               t_ane * 1e3, t_gpu * 1e3, t_par * 1e3, t_gpu_full / t_par);
        if (t_par < best_par) {
            best_par = t_par;
            best_frac = fracs[i];
        }
        free(s.yout);
        h3i_gpu_tensor_free(s.tin);
        h3i_gpu_tensor_free(s.tout);
        h3i_ane_runner_free(r);
    }

    if (best_frac > 0) {
        printf("  recommended split on this device: %d%% ANE (%.1f ms, "
               "%.2fx vs GPU full)\n",
               best_frac, best_par * 1e3, t_gpu_full / best_par);
    }
    h3i_gpu_tensor_free(tx);
    h3i_gpu_tensor_free(ty);
    h3i_gpu_tensor_free(tw);
    h3i_gpu_free(g);
    free(x);
    free(y);
    free(w);
    return 0;
}
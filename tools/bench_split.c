/* bench_split [rows] — row-split ANE+GPU concurrency experiment.
 *
 * For the DiT qkv matmul shape [rows,5376] x [5376,21504] this measures:
 *   - ANE prediction of the full row count,
 *   - GPU BF16 linear matmul of the full row count,
 *   - both engines at a half-row split, alone and then concurrently
 *     (ANE half on a pthread, GPU half on the main thread), which is the
 *     question that decides whether a row-split hybrid could stack the
 *     two engines' throughput at all,
 *   - the hybrid time implied for the full row count, max(ANE half,
 *     GPU half), against each single-engine time.
 *
 * ANE models come from (or are compiled into) the same cache the
 * --neural-engine path uses: H3I_ANE, else $HOME/Library/Caches/h3-image/
 * neural-engine. The first run pays for compiling the split-size models.
 * Timings are single-shot, best of three repetitions. */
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

static void gpu_once(h3i_gpu *g, h3i_gpu_tensor *ty, h3i_gpu_tensor *tx,
                     h3i_gpu_tensor *tw, uint32_t rows)
{
    if (!h3i_gpu_begin(g) ||
        !h3i_gpu_linear_bf16(g, ty, tx, tw, NULL, rows, CIN, COUT) ||
        !h3i_gpu_submit(g)) {
        fprintf(stderr, "bench_split: gpu: %s\n", h3i_gpu_error(g));
        exit(1);
    }
}

int main(int argc, char **argv)
{
    uint32_t rows =
        argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 10) : 4096;
    if (rows % (2 * H3I_ANE_ROW_ALIGN) != 0 || rows < 2 * H3I_ANE_ROW_ALIGN) {
        fprintf(stderr,
                "usage: bench_split ROWS (multiple of %u)\n",
                2 * H3I_ANE_ROW_ALIGN);
        return 2;
    }
    uint32_t half = rows / 2;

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
    uint16_t *yh = (uint16_t *)xmalloc((size_t)half * COUT * 2);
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
    h3i_gpu_tensor *tx = h3i_gpu_tensor_from_bf16(g, x, (size_t)rows * CIN);
    h3i_gpu_tensor *tw = h3i_gpu_tensor_from_bf16(g, w, (size_t)CIN * COUT);
    h3i_gpu_tensor *ty = h3i_gpu_tensor_new_bf16(g, (size_t)rows * COUT);
    h3i_gpu_tensor *txh = h3i_gpu_tensor_from_bf16(g, x, (size_t)half * CIN);
    h3i_gpu_tensor *tyh = h3i_gpu_tensor_new_bf16(g, (size_t)half * COUT);
    if (tx == NULL || tw == NULL || ty == NULL || txh == NULL ||
        tyh == NULL) {
        fprintf(stderr, "bench_split: cannot create GPU tensors\n");
        return 1;
    }

    /* The runner API keeps one live model set per process (the loaded
     * MLModels live in file-scope statics, one runner per process), so
     * measure against the half runner first — alone and concurrently —
     * and only then switch the process over to the full-row runner. */
    h3i_ane_runner *r_half = h3i_ane_runner_create(dir, half, err, sizeof err);
    if (r_half == NULL) {
        fprintf(stderr, "bench_split: %s\n", err);
        return 1;
    }
    void *io_h[3] = {x, w, yh};
    double t_ane_half = 1e30, t_gpu_half = 1e30;
    for (int it = 0; it < 3; it++) {
        double t = ane_once(r_half, io_h);
        if (t < t_ane_half) t_ane_half = t;
        double p0 = h3i_now();
        gpu_once(g, tyh, txh, tw, half);
        double dt = h3i_now() - p0;
        if (dt < t_gpu_half) t_gpu_half = dt;
    }

    /* the two engines at once: ANE half on a thread, GPU half here */
    double t_par = 1e30;
    ane_job job;
    job.runner = r_half;
    job.io[0] = x;
    job.io[1] = w;
    job.io[2] = yh;
    pthread_t th;
    for (int it = 0; it < 3; it++) {
        job.ok = 0;
        double p0 = h3i_now();
        if (pthread_create(&th, NULL, ane_run, &job) != 0) {
            fprintf(stderr, "bench_split: pthread_create failed\n");
            return 1;
        }
        gpu_once(g, tyh, txh, tw, half);
        pthread_join(th, NULL);
        double dt = h3i_now() - p0;
        if (!job.ok) {
            return 1;
        }
        if (dt < t_par) t_par = dt;
    }
    h3i_ane_runner_free(r_half);

    h3i_ane_runner *r_full = h3i_ane_runner_create(dir, rows, err, sizeof err);
    if (r_full == NULL) {
        fprintf(stderr, "bench_split: %s\n", err);
        return 1;
    }
    void *io_f[3] = {x, w, y};
    double t_ane_full = 1e30, t_gpu_full = 1e30;
    for (int it = 0; it < 3; it++) {
        double t = ane_once(r_full, io_f);
        if (t < t_ane_full) t_ane_full = t;
        double p0 = h3i_now();
        gpu_once(g, ty, tx, tw, rows);
        double dt = h3i_now() - p0;
        if (dt < t_gpu_full) t_gpu_full = dt;
    }
    h3i_ane_runner_free(r_full);

    double serial = t_ane_half + t_gpu_half;
    double ideal = t_ane_half > t_gpu_half ? t_ane_half : t_gpu_half;
    double overlap = t_par / ideal; /* 1.0 = perfect, 2.0 = serialized */
    double implied = ideal;         /* hybrid for the full row count */

    printf("bench_split rows=%u (half=%u)\n", rows, half);
    printf("  ANE  full %7.1f ms   half %7.1f ms\n", t_ane_full * 1e3,
           t_ane_half * 1e3);
    printf("  GPU  full %7.1f ms   half %7.1f ms\n", t_gpu_full * 1e3,
           t_gpu_half * 1e3);
    printf("  concurrent wall %7.1f ms (serial %7.1f ms, ideal %7.1f ms,"
           " overlap factor %.2f)\n",
           t_par * 1e3, serial * 1e3, ideal * 1e3, overlap);
    printf("  implied hybrid %7.1f ms: %.2fx vs GPU full, %.2fx vs ANE full\n",
           implied * 1e3, t_gpu_full / implied, t_ane_full / implied);

    h3i_gpu_tensor_free(tx);
    h3i_gpu_tensor_free(tw);
    h3i_gpu_tensor_free(ty);
    h3i_gpu_tensor_free(txh);
    h3i_gpu_tensor_free(tyh);
    h3i_gpu_free(g);
    free(x);
    free(y);
    free(yh);
    free(w);
    return 0;
}
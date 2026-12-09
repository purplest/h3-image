/* A7 gate + DiT sanity (SPEC §6.5): 8 text rows + a 16x16 latent through
 * the full six-step denoise twice — streamed and resident — checking
 * bit-identical results (A7), finite outputs, rms in (0.3,5), and the
 * trajectory-mean velocity anti-correlated with the initial noise.
 * Requires the GGUF DiT; skips gracefully when absent.
 *
 * The spec's "cos(v,noise)" is evaluated with the trajectory-mean
 * velocity v̄ = x_final − x_noise (Σ Δσ = σ0 − σ6 = 1), because
 * h3i_dit_denoise updates the rows in place and does not expose the
 * per-step velocities. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "check.h"

#ifdef __APPLE__

#include "bf16_util.h"
#include "gpu_test.h"
#include "io/host.h"
#include "model/dit.h"
#include "model/layout.h"
#include "weights/source.h"

#define T_ROWS 8u
#define LAT 16                            /* latent side; 16/2 = 8 → 64 rows */
#define IMG_ROWS ((size_t)(LAT / 2) * (LAT / 2))
#define LATENT_N ((size_t)24 * LAT * LAT)
#define TEXT_N ((size_t)T_ROWS * 5120)

static const char *dit_gguf_path(void)
{
    const char *env = getenv("H3I_DIT_GGUF");
    if (env != NULL && *env != '\0') {
        return env;
    }
    static char path[4096];
    const char *home = getenv("HOME");
    snprintf(path, sizeof path,
             "%s/models/MiniMax-H3-Image-GGUF/"
             "minimax_h3_image_pruned-Q4_K_M.gguf",
             home != NULL ? home : "");
    return path;
}

/* One full denoise in the requested weight mode. Returns 1 on success,
 * 0 on failure (err filled), -1 when the weights are absent. */
static int run_once(h3i_gpu *gpu, int resident_mode, const uint16_t *text,
                    float *rows, char *err, size_t err_size)
{
    const char *path = dit_gguf_path();
    FILE *probe = fopen(path, "rb");
    if (probe == NULL) {
        return -1;
    }
    fclose(probe);
    setenv("H3I_WEIGHTS", resident_mode ? "resident" : "stream", 1);

    h3i_source source;
    h3i_layout layout;
    h3i_schedule schedule;
    h3i_dit *dit = NULL;
    int result = 0;
    memset(&source, 0, sizeof source);
    memset(&layout, 0, sizeof layout);
    if (!h3i_source_add(&source, path, err, err_size)) {
        goto out;
    }
    if (!h3i_layout_build(T_ROWS, NULL, 0, NULL, NULL, LAT, LAT, &layout,
                          err, err_size)) {
        goto out;
    }
    if (!h3i_schedule_build(NULL, &schedule, err, err_size)) {
        goto out;
    }
    dit = h3i_dit_load(gpu, &source, &layout, &schedule, NULL, NULL,
                       err, err_size);
    if (dit == NULL) {
        goto out;
    }
    result = h3i_dit_denoise(dit, text, rows, err, err_size);
out:
    if (dit != NULL) {
        h3i_dit_free(dit);
    }
    h3i_layout_free(&layout);
    h3i_source_free(&source);
    return result;
}

int main(void)
{
    const char *path = dit_gguf_path();
    FILE *probe = fopen(path, "rb");
    if (probe == NULL) {
        printf("skip: DiT GGUF weights (%s absent)\n", path);
        TEST_RESULT();
    }
    fclose(probe);
    h3i_gpu *gpu = test_gpu_create();
    if (gpu == NULL) {
        TEST_RESULT();
    }

    /* Deterministic synthetic inputs (seeded RNG, SPEC §3.13): a 16x16
     * latent patchified into 64 rows of 96, and 8 rows of BF16 text. */
    h3i_rng rng;
    h3i_rng_seed(&rng, 12345);
    float latent[LATENT_N];
    h3i_rng_fill(&rng, latent, LATENT_N);
    float noise[IMG_ROWS * 96];
    h3i_patchify(latent, LAT, LAT, noise);
    float tf[TEXT_N];
    uint16_t text[TEXT_N];
    h3i_rng_fill(&rng, tf, TEXT_N);
    for (size_t i = 0; i < TEXT_N; i++) {
        text[i] = f_bf16(tf[i]);
    }

    float rows_a[IMG_ROWS * 96], rows_b[IMG_ROWS * 96];
    memcpy(rows_a, noise, sizeof rows_a);
    memcpy(rows_b, noise, sizeof rows_b);

    char err[512];
    err[0] = '\0';
    int ra = run_once(gpu, 0, text, rows_a, err, sizeof err);
    CHECK(ra == 1, "streamed denoise: %s", err);

    /* Intra-mode determinism: a second streamed run guards against
     * nondeterminism hiding inside one mode (mode-pair divergence
     * otherwise has only one comparison to land on). */
    const size_t nelem_dbg = IMG_ROWS * 96;
    float rows_c[IMG_ROWS * 96];
    memcpy(rows_c, noise, sizeof rows_c);
    err[0] = '\0';
    int rc2 = run_once(gpu, 0, text, rows_c, err, sizeof err);
    CHECK(rc2 == 1, "streamed repeat: %s", err);
    {
        size_t nd = 0, fi = nelem_dbg;
        for (size_t i = 0; i < nelem_dbg; i++) {
            if (rows_a[i] != rows_c[i]) { if (fi == nelem_dbg) fi = i; nd++; }
        }
        printf("DBG streamed-vs-streamed: %zu/%zu differ, first %zu\n",
               nd, nelem_dbg, fi);
    }

    err[0] = '\0';
    int rb = run_once(gpu, 1, text, rows_b, err, sizeof err);
    CHECK(rb == 1, "resident denoise: %s", err);

    size_t nelem = IMG_ROWS * 96;
    size_t ndiff = 0, first = nelem;
    for (size_t i = 0; i < nelem; i++) {
        if (rows_a[i] != rows_b[i]) {
            if (first == nelem) {
                first = i;
            }
            ndiff++;
        }
    }
    CHECK(ndiff == 0,
          "A7: streamed == resident bit-identical (%zu/%zu differ; first "
          "%zu: %.9g vs %.9g)",
          ndiff, nelem, first,
          first < nelem ? rows_a[first] : 0.0f,
          first < nelem ? rows_b[first] : 0.0f);

    int finite = 1;
    for (size_t i = 0; i < IMG_ROWS * 96; i++) {
        if (!isfinite(rows_a[i])) {
            finite = 0;
            break;
        }
    }
    CHECK(finite, "final rows finite");

    double ss = 0.0;
    for (size_t i = 0; i < IMG_ROWS * 96; i++) {
        ss += (double)rows_a[i] * rows_a[i];
    }
    double rms = sqrt(ss / (double)(IMG_ROWS * 96));
    CHECK(rms > 0.3 && rms < 5.0, "final rows rms %.3f in (0.3,5)", rms);

    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < IMG_ROWS * 96; i++) {
        double dv = (double)rows_a[i] - (double)noise[i];
        dot += dv * noise[i];
        na += dv * dv;
        nb += (double)noise[i] * noise[i];
    }
    double cosv = dot / sqrt(na * nb);
    CHECK(cosv < -0.3, "cos(mean velocity, noise) %.3f < -0.3", cosv);

    h3i_gpu_free(gpu);
    TEST_RESULT();
}

#else

int main(void)
{
    printf("skip: DiT tests require macOS/Metal\n");
    printf("ok: 0 checks, 0 failures\n");
    return 0;
}

#endif
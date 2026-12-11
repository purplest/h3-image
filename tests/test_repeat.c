/* App facade gate (PLAN-macos-app.md phase 1): two full generations in
 * ONE process must both succeed and agree byte-for-byte (the engine is
 * deterministic per seed), and a progress callback returning nonzero must
 * cancel the run with a "cancelled" error.
 *
 * With H3I_REPEAT_ANE=1 the pair runs on the Neural Engine path instead,
 * exercising the one-live-model-set runner statics across two in-process
 * h3i_app_generate calls (slow: Core ML compile + two NE generations;
 * wired into tests/check_ane.sh, not into `make test`).
 *
 * Weights: H3I_MODEL_DIR or ~/models/MiniMax-H3-Image-GGUF; skips
 * gracefully when absent. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "check.h"

#ifdef __APPLE__

#include "app/api.h"
#include "weights/model.h"

#define W 512
#define H 512
#define MIN_AREA ((long long)W * H)
#define SEED 7
#define PROMPT "a red fox sitting in autumn grass"

static const char *model_dir(void)
{
    const char *env = getenv("H3I_MODEL_DIR");
    if (env != NULL && *env != '\0') {
        return env;
    }
    static char path[4096];
    const char *home = getenv("HOME");
    snprintf(path, sizeof path, "%s/models/MiniMax-H3-Image-GGUF",
             home != NULL ? home : "");
    return path;
}

/* Weights present and resolvable? (skip-vs-fail probe; the facade's own
 * create is then expected to succeed.) */
static int weights_ready(void)
{
    h3i_paths paths;
    char err[512];
    memset(&paths, 0, sizeof paths);
    if (!h3i_model_resolve(model_dir(), &paths, err, sizeof err)) {
        return 0;
    }
    return paths.dit[0] != '\0' && paths.text_encoder[0] != '\0' &&
           paths.vae[0] != '\0' && paths.tokenizer[0] != '\0';
}

typedef struct {
    int cancel_after; /* cancel on the Nth callback call */
    int calls;
} cancel_state;

static int cancel_cb(const char *phase, int completed, int total,
                     void *opaque)
{
    (void)phase;
    (void)completed;
    (void)total;
    cancel_state *state = (cancel_state *)opaque;
    state->calls++;
    return state->calls >= state->cancel_after;
}

int main(void)
{
    if (!weights_ready()) {
        printf("skip: no weights under %s\n", model_dir());
        printf("ok: 0 checks, 0 failures\n");
        return 0;
    }
    const int ane = getenv("H3I_REPEAT_ANE") != NULL;

    char err[512];
    h3i_app_config cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.model_dir = model_dir();
    cfg.engine = ane ? H3I_APP_ENGINE_ANE : H3I_APP_ENGINE_GPU;
    h3i_app *app = h3i_app_create(&cfg, err, sizeof err);
    CHECK(app != NULL, "h3i_app_create (%s): %s", ane ? "ANE" : "GPU", err);
    if (app == NULL) {
        TEST_RESULT();
    }

    h3i_app_request req;
    memset(&req, 0, sizeof req);
    req.prompt = PROMPT;
    req.width = W;
    req.height = H;
    req.min_area = MIN_AREA;
    req.seed = SEED;

    /* Two full generations in one process: identical bytes expected. */
    h3i_gen_result a, b;
    memset(&a, 0, sizeof a);
    memset(&b, 0, sizeof b);
    err[0] = '\0';
    int okr = h3i_app_generate(app, &req, &a, err, sizeof err);
    CHECK(okr, "generate 1: %s", err);
    err[0] = '\0';
    int okb = h3i_app_generate(app, &req, &b, err, sizeof err);
    CHECK(okb, "generate 2: %s", err);
    if (okr && okb && a.rgb != NULL && b.rgb != NULL) {
        CHECK(a.width == W && a.height == H, "result size %dx%d", a.width,
              a.height);
        CHECK(b.width == W && b.height == H, "result size %dx%d", b.width,
              b.height);
        size_t n = (size_t)a.width * (size_t)a.height * 3;
        CHECK(memcmp(a.rgb, b.rgb, n) == 0,
              "in-process repeat is not byte-identical");
    }
    h3i_gen_result_free(&a);
    h3i_gen_result_free(&b);

    /* Cancellation: a callback that returns nonzero stops the run with a
     * "cancelled" error (checked at the first phase/block/step boundary). */
    cancel_state cs = { .cancel_after = 1, .calls = 0 };
    req.progress = cancel_cb;
    req.progress_opaque = &cs;
    h3i_gen_result c;
    memset(&c, 0, sizeof c);
    err[0] = '\0';
    int okc = h3i_app_generate(app, &req, &c, err, sizeof err);
    CHECK(!okc, "cancelled run must fail, got success");
    CHECK(strstr(err, "cancel") != NULL, "cancel error message: %s", err);
    CHECK(cs.calls >= 1, "cancel callback never fired");
    h3i_gen_result_free(&c);

    h3i_app_free(app);
    TEST_RESULT();
}

#else

int main(void)
{
    printf("skip: app facade tests require macOS/Metal\n");
    printf("ok: 0 checks, 0 failures\n");
    return 0;
}

#endif
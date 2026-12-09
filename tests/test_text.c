/* A8 gate + tokenizer smoke (SPEC §6.5, §4.1-4.2): Qwen output finite,
 * rms in (0.05,1000); prefix rows of a longer prompt equal the shorter
 * prompt's rows (causality, rel L2 <0.05 — tolerance because the short
 * and long runs may take different SDPA dispatch paths); repeatable over
 * runs with >32 tokens. Requires the TE GGUF + tokenizer.json; skips
 * gracefully when absent. The tokenizer checks run with tokenizer.json
 * alone. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "check.h"

#ifdef __APPLE__

#include "app/paths.h"
#include "bf16_util.h"
#include "io/tokenizer.h"
#include "model/text_encoder.h"

static const char *te_gguf_path(void)
{
    const char *env = getenv("H3I_TE_GGUF");
    if (env != NULL && *env != '\0') {
        return env;
    }
    static char path[4096];
    const char *home = getenv("HOME");
    snprintf(path, sizeof path,
             "%s/models/MiniMax-H3-Image-GGUF/"
             "qwen3vl_32b_minimax_h3-Q2_K_M.gguf",
             home != NULL ? home : "");
    return path;
}

static const char *tokenizer_path(void)
{
    const char *env = getenv("H3I_TOKENIZER");
    if (env != NULL && *env != '\0') {
        return env;
    }
    static char path[4096];
    const char *home = getenv("HOME");
    snprintf(path, sizeof path,
             "%s/models/MiniMax-H3-Image-GGUF/tokenizer/tokenizer.json",
             home != NULL ? home : "");
    return path;
}

/* The component directory the weight store opens (every .gguf in it;
 * TE tensor names resolve in the TE file only). */
static void te_weight_dir(char *out, size_t out_size)
{
    const char *te = te_gguf_path();
    snprintf(out, out_size, "%s", te);
    char *slash = strrchr(out, '/');
    if (slash != NULL) {
        *slash = '\0';
    }
}

static double rms_of(const h3i_text_embedding *e)
{
    double ss = 0.0;
    size_t n = e->tokens * e->width;
    for (size_t i = 0; i < n; i++) {
        double v = bf16_f(e->values[i]);
        ss += v * v;
    }
    return sqrt(ss / (double)n);
}

static int all_finite(const h3i_text_embedding *e)
{
    size_t n = e->tokens * e->width;
    for (size_t i = 0; i < n; i++) {
        if (bf16_is_nan(e->values[i])) {
            return 0;
        }
    }
    return 1;
}

/* rel L2 between the first n_rows rows of two embeddings */
static double prefix_rel_l2(const h3i_text_embedding *a,
                            const h3i_text_embedding *b, size_t n_rows)
{
    double diff = 0.0, ref = 0.0;
    size_t width = a->width < b->width ? a->width : b->width;
    for (size_t r = 0; r < n_rows && r < a->tokens && r < b->tokens; r++) {
        for (size_t i = 0; i < width; i++) {
            double x = bf16_f(a->values[r * a->width + i]);
            double y = bf16_f(b->values[r * b->width + i]);
            diff += (x - y) * (x - y);
            ref += y * y;
        }
    }
    return sqrt(diff / ref);
}

static void tokenizer_checks(const char *tok_path, char *err, size_t err_size)
{
    h3i_tokenizer *tok = h3i_tokenizer_load(tok_path, err, err_size);
    CHECK(tok != NULL, "load tokenizer: %s", err);
    if (tok == NULL) {
        return;
    }
    static const char prompt[] = "The quick brown fox jumps over the lazy dog";
    uint32_t *ids = NULL;
    size_t count = 0;
    err[0] = '\0';
    CHECK(h3i_tokenizer_encode(tok, prompt, 1, &ids, &count,
                               err, err_size) && ids != NULL && count > 0,
          "encode prompt: %s", err);
    if (ids != NULL && count > 0) {
        char *back = h3i_tokenizer_decode(tok, ids, count, err, err_size);
        CHECK(back != NULL && strcmp(back, prompt) == 0,
              "decode round trip: %s (got '%s')", err, back ? back : "");
        free(back);
        h3i_tokenizer_ids_free(ids);
    }
    err[0] = '\0';
    ids = NULL;
    count = 0;
    CHECK(h3i_tokenizer_encode(tok, "", 1, &ids, &count, err, err_size)
              && count == 1 && ids != NULL && ids[0] == H3I_PAD_TOKEN_ID,
          "empty prompt pads to <|endoftext|>: %s", err);
    h3i_tokenizer_ids_free(ids);
    err[0] = '\0';
    ids = NULL;
    count = 0;
    CHECK(h3i_tokenizer_encode(tok, "", 0, &ids, &count, err, err_size)
              && count == 0,
          "empty prompt without pad yields no ids: %s", err);
    h3i_tokenizer_ids_free(ids);
    h3i_tokenizer_free(tok);
}

int main(void)
{
    char err[512];
    err[0] = '\0';

    const char *tok_path = tokenizer_path();
    FILE *probe = fopen(tok_path, "rb");
    if (probe == NULL) {
        printf("skip: tokenizer.json absent (%s)\n", tok_path);
        TEST_RESULT();
    }
    fclose(probe);
    tokenizer_checks(tok_path, err, sizeof err);

    /* TE gate: needs the TE GGUF. */
    const char *te = te_gguf_path();
    probe = fopen(te, "rb");
    if (probe == NULL) {
        printf("skip: TE weights (%s absent)\n", te);
        TEST_RESULT();
    }
    fclose(probe);

    char dir[4096];
    te_weight_dir(dir, sizeof dir);
    char shaders[4096];
    CHECK(h3i_shader_path(shaders, sizeof shaders) != NULL,
          "shader path: run make first");

    h3i_tokenizer *tok = h3i_tokenizer_load(tok_path, err, sizeof err);
    CHECK(tok != NULL, "load tokenizer: %s", err);
    if (tok == NULL) {
        TEST_RESULT();
    }

    static const char short_prompt[] = "a cat sits on a mat";
    static const char long_suffix[] =
        " in the warm afternoon sun, watching the garden with curious eyes, "
        "while birds sing softly among the leafy branches overhead, and the "
        "wind carries the scent of rain through the open window";
    uint32_t *ids_short = NULL, *ids_extra = NULL;
    size_t n_short = 0, n_extra = 0;
    err[0] = '\0';
    int tok_ok = h3i_tokenizer_encode(tok, short_prompt, 1, &ids_short,
                                      &n_short, err, sizeof err)
                 && n_short > 0;
    CHECK(tok_ok, "encode short prompt: %s", err);
    tok_ok = tok_ok && h3i_tokenizer_encode(tok, long_suffix, 0, &ids_extra,
                                            &n_extra, err, sizeof err)
             && n_extra > 0;
    CHECK(tok_ok, "encode suffix: %s", err);
    CHECK(n_short + n_extra > 32,
          "long prompt exceeds 32 tokens (%zu)", n_short + n_extra);
    if (!tok_ok) {
        h3i_tokenizer_ids_free(ids_short);
        h3i_tokenizer_ids_free(ids_extra);
        h3i_tokenizer_free(tok);
        TEST_RESULT();
    }

    uint32_t *ids_long = (uint32_t *)malloc((n_short + n_extra) * sizeof *ids_long);
    CHECK(ids_long != NULL, "out of memory");
    if (ids_long == NULL) {
        TEST_RESULT();
    }
    memcpy(ids_long, ids_short, n_short * sizeof *ids_short);
    memcpy(ids_long + n_short, ids_extra, n_extra * sizeof *ids_extra);

    /* Short prompt: finite, rms in range. */
    h3i_text_embedding emb_short, emb_long;
    memset(&emb_short, 0, sizeof emb_short);
    memset(&emb_long, 0, sizeof emb_long);
    err[0] = '\0';
    CHECK(h3i_text_encode_bf16(dir, shaders, ids_short, n_short, NULL, NULL,
                               &emb_short, err, sizeof err),
          "TE short: %s", err);
    if (emb_short.values != NULL) {
        CHECK(emb_short.width == H3I_TEXT_HIDDEN_SIZE,
              "hidden width %zu", emb_short.width);
        CHECK(all_finite(&emb_short), "short output finite");
        double rms = rms_of(&emb_short);
        CHECK(rms > 0.05 && rms < 1000.0, "short rms %.4f in (0.05,1000)",
              rms);
    }

    /* Long prompt: run twice — bit-repeatable; prefix rows causal. */
    err[0] = '\0';
    CHECK(h3i_text_encode_bf16(dir, shaders, ids_long, n_short + n_extra,
                               NULL, NULL, &emb_long, err, sizeof err),
          "TE long run 1: %s", err);
    h3i_text_embedding emb_long2;
    memset(&emb_long2, 0, sizeof emb_long2);
    err[0] = '\0';
    CHECK(h3i_text_encode_bf16(dir, shaders, ids_long, n_short + n_extra,
                               NULL, NULL, &emb_long2, err, sizeof err),
          "TE long run 2: %s", err);
    if (emb_long.values != NULL && emb_long2.values != NULL
            && emb_long.tokens == emb_long2.tokens
            && emb_long.tokens * emb_long.width * sizeof *emb_long.values > 0) {
        CHECK(memcmp(emb_long.values, emb_long2.values,
                     emb_long.tokens * emb_long.width * sizeof *emb_long.values)
                      == 0,
              "TE bit-repeatable over runs (>32 tokens)");
        CHECK(all_finite(&emb_long), "long output finite");
        double rms = rms_of(&emb_long);
        CHECK(rms > 0.05 && rms < 1000.0, "long rms %.4f in (0.05,1000)", rms);
        double rel = prefix_rel_l2(&emb_short, &emb_long, n_short);
        CHECK(rel < 0.05, "prefix rel L2 %.4f < 0.05 (causality)", rel);
    }
    h3i_text_embedding_free(&emb_short);
    h3i_text_embedding_free(&emb_long);
    h3i_text_embedding_free(&emb_long2);
    free(ids_short);
    free(ids_extra);
    free(ids_long);
    h3i_tokenizer_free(tok);
    TEST_RESULT();
}

#else

int main(void)
{
    printf("skip: text tests require macOS/Metal\n");
    printf("ok: 0 checks, 0 failures\n");
    return 0;
}

#endif
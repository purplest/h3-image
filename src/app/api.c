/* App facade implementation (see api.h). The handle owns the resolved
 * paths and the GPU context; the engine settings ride on the existing
 * environment plumbing (H3I_ANE / H3I_NEURAL_SPLIT / H3I_WEIGHTS) and are
 * re-applied before every generate so the handle always runs with exactly
 * its configured engine. */
#include "app/api.h"

#include "app/error.h"
#include "app/paths.h"
#include "weights/model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct h3i_app {
    h3i_paths paths;
    h3i_gpu *gpu;
    char ane_dir[H3I_PATH_MAX]; /* "" -> GPU engine (H3I_ANE unset) */
    char split[16];             /* "" -> no split (H3I_NEURAL_SPLIT unset) */
    int weights_mode;           /* 0 auto, 1 resident, 2 stream */
};

static void apply_engine_env(const h3i_app *app)
{
    if (app->ane_dir[0] != '\0') {
        setenv("H3I_ANE", app->ane_dir, 1);
    } else {
        unsetenv("H3I_ANE");
    }
    if (app->split[0] != '\0') {
        setenv("H3I_NEURAL_SPLIT", app->split, 1);
    } else {
        unsetenv("H3I_NEURAL_SPLIT");
    }
    switch (app->weights_mode) {
    case 1:
        setenv("H3I_WEIGHTS", "resident", 1);
        break;
    case 2:
        setenv("H3I_WEIGHTS", "stream", 1);
        break;
    default:
        unsetenv("H3I_WEIGHTS");
        break;
    }
}

int h3i_app_validate_weights(const char *model_dir, char *error,
                             size_t error_size)
{
    if (model_dir == NULL || *model_dir == '\0') {
        h3i_fail(error, error_size, "no weights directory given");
        return 0;
    }
    h3i_paths paths;
    memset(&paths, 0, sizeof paths);
    if (!h3i_model_resolve(model_dir, &paths, error, error_size)) {
        return 0;
    }
    if (paths.dit[0] == '\0' || paths.text_encoder[0] == '\0' ||
        paths.vae[0] == '\0' || paths.tokenizer[0] == '\0') {
        h3i_fail(error, error_size,
                 "weights directory %s is missing required components "
                 "(DiT, text encoder, VAE or tokenizer)",
                 model_dir);
        return 0;
    }
    return 1;
}

h3i_app *h3i_app_create(const h3i_app_config *config, char *error,
                        size_t error_size)
{
    if (config == NULL || config->model_dir == NULL ||
        *config->model_dir == '\0') {
        h3i_fail(error, error_size, "invalid app config: model_dir required");
        return NULL;
    }
    if (config->engine != H3I_APP_ENGINE_GPU &&
        config->engine != H3I_APP_ENGINE_ANE &&
        config->engine != H3I_APP_ENGINE_SPLIT &&
        config->engine != H3I_APP_ENGINE_SPLIT_AUTO) {
        h3i_fail(error, error_size, "invalid app config: engine");
        return NULL;
    }
    if (config->engine == H3I_APP_ENGINE_SPLIT &&
        (config->split_percent < 0 || config->split_percent > 99)) {
        h3i_fail(error, error_size, "split_percent %d out of range 0..99",
                 config->split_percent);
        return NULL;
    }
    if (config->weights_mode < 0 || config->weights_mode > 2) {
        h3i_fail(error, error_size, "invalid app config: weights_mode");
        return NULL;
    }

    h3i_app *app = (h3i_app *)calloc(1, sizeof *app);
    if (app == NULL) {
        h3i_fail(error, error_size, "out of memory");
        return NULL;
    }
    app->weights_mode = config->weights_mode;

    if (!h3i_model_resolve(config->model_dir, &app->paths, error,
                           error_size)) {
        free(app);
        return NULL;
    }
    if (app->paths.dit[0] == '\0' || app->paths.text_encoder[0] == '\0' ||
        app->paths.vae[0] == '\0' || app->paths.tokenizer[0] == '\0') {
        h3i_fail(error, error_size,
                 "weights directory %s is missing required components "
                 "(DiT, text encoder, VAE or tokenizer)",
                 config->model_dir);
        free(app);
        return NULL;
    }

    if (config->engine != H3I_APP_ENGINE_GPU) {
        if (config->ane_dir != NULL && config->ane_dir[0] != '\0') {
            h3i_path_copy(app->ane_dir, sizeof app->ane_dir,
                          config->ane_dir);
        } else {
            const char *home = getenv("HOME");
            if (home == NULL || *home == '\0') {
                h3i_fail(error, error_size,
                         "ANE engine needs HOME or an explicit ane_dir");
                free(app);
                return NULL;
            }
            snprintf(app->ane_dir, sizeof app->ane_dir,
                     "%s/Library/Caches/h3-image/neural-engine", home);
        }
        if (config->engine == H3I_APP_ENGINE_SPLIT) {
            snprintf(app->split, sizeof app->split, "%d",
                     config->split_percent);
        } else if (config->engine == H3I_APP_ENGINE_SPLIT_AUTO) {
            snprintf(app->split, sizeof app->split, "auto");
        }
    }

    char shaders[4096];
    if (config->shader_path != NULL && config->shader_path[0] != '\0') {
        h3i_path_copy(shaders, sizeof shaders, config->shader_path);
    } else if (h3i_shader_path(shaders, sizeof shaders) == NULL) {
        h3i_fail(error, error_size,
                 "cannot find build/h3i_shaders.metal (run make, or set "
                 "H3I_SHADERS)");
        free(app);
        return NULL;
    }
    app->gpu = h3i_gpu_create(shaders, error, error_size);
    if (app->gpu == NULL) {
        free(app);
        return NULL;
    }
    return app;
}

int h3i_app_generate(h3i_app *app, const h3i_app_request *request,
                     h3i_gen_result *result, char *error, size_t error_size)
{
    if (app == NULL || request == NULL || request->prompt == NULL) {
        h3i_fail(error, error_size, "invalid generate request");
        return 0;
    }
    apply_engine_env(app);

    h3i_gen_request gen;
    memset(&gen, 0, sizeof gen);
    gen.prompt = request->prompt;
    gen.references = request->references;
    gen.reference_count = request->reference_count;
    gen.width = request->width;
    gen.height = request->height;
    gen.min_area = request->min_area;
    gen.seed = request->seed;
    gen.weight_mode = app->weights_mode;
    gen.paths = &app->paths;
    gen.gpu = app->gpu;
    gen.progress = request->progress;
    gen.progress_opaque = request->progress_opaque;
    return h3i_generate(&gen, result, error, error_size);
}

void h3i_app_free(h3i_app *app)
{
    if (app == NULL) {
        return;
    }
    if (app->gpu != NULL) {
        h3i_gpu_free(app->gpu);
    }
    free(app);
}
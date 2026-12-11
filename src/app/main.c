/* h3-image command line (SPEC §6.1): parsing model, exact messages,
 * validation order, banner, progress, summary, --info, --show. */
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "app/clock.h"
#include "app/pipeline.h"
#include "app/paths.h"
#include "app/progress.h"
#include "gpu/gpu.h"
#include "gpu/metal.h"
#include "io/image.h"
#include "io/terminal.h"
#include "model/layout.h"
#include "weights/model.h"

#define H3I_VERSION_STRING "0.1.0"

struct options {
    const char *model_dir;
    char dit[H3I_PATH_MAX];
    char dit_heads[H3I_PATH_MAX];
    char text_encoder[H3I_PATH_MAX];
    char vae[H3I_PATH_MAX];
    char tokenizer[H3I_PATH_MAX];
    const char *prompt;
    char *prompt_file_text;
    const char *prompt_file;
    const char *references[H3I_MAX_REFERENCES];
    size_t reference_count;
    int width, height;
    int size_given;
    long long min_area;
    uint64_t seed;
    const char *output;
    int weights_mode;
    int show, profile, quiet, info, neural;
    int neural_split;
};

static void usage(const char *argv0)
{
    fprintf(stderr,
"h3-image %s - MiniMax-H3-Image text-to-image on Apple Silicon (Metal, from h3.c)\n"
"\n"
"Usage: %s -m MODEL_DIR -p PROMPT [options]\n"
"       %s --info\n"
"\n"
"Model:\n"
"  -m, --model DIR        model directory (auto-detects components)\n"
"  --diffusion-model PATH diffusion transformer weights\n"
"  --text-encoder PATH    Qwen3-VL text encoder weights\n"
"  --vae PATH             VAE weights\n"
"  --tokenizer PATH       tokenizer.json\n"
"\n"
"Generation:\n"
"  -p, --prompt TEXT      prompt (last one wins)\n"
"  --prompt-file FILE     read prompt from file\n"
"  -i, --image FILE       reference image (up to 16)\n"
"  -W, --width N          output width, 16..16384 (default 1024)\n"
"  -H, --height N         output height, 16..16384 (default 1024)\n"
"  --min-area N           minimum generation area, 1024..16777216\n"
"  -s, --seed N           RNG seed\n"
"  -o, --output FILE      output PNG (default h3-image.png)\n"
"  --weights MODE         auto, resident, or stream (default auto)\n"
"  --neural-engine        run DiT matrix multiplies on the Neural Engine\n"
"  --neural-split N       percent of each DiT matmul's rows on the Neural\n"
"                         Engine, the rest on the GPU concurrently; this\n"
"                         flag alone enables the NE path (no need to also\n"
"                         pass --neural-engine); N = 0..99 (0 = no split)\n"
"                         or 'auto' to probe at startup and adapt during\n"
"                         the run; tune manually with build/bench_split\n"
"\n"
"Other:\n"
"  --show                 display the result in the terminal\n"
"  --profile              print the profiling summary\n"
"  -q, --quiet            no banner, progress, or summary\n"
"  --info                 print device information and exit\n"
"  -h, --help             this help\n",
        H3I_VERSION_STRING, argv0, argv0);
}

static int print_info(void)
{
    char err[512];
    h3i_device_info info;
    if (!h3i_metal_probe(&info, err, sizeof err)) {
        fprintf(stderr, "h3-image: %s\n", err);
        return 1;
    }
    char shaders[4096];
    if (h3i_shader_path(shaders, sizeof shaders) == NULL) {
        fprintf(stderr, "h3-image: cannot find build/h3i_shaders.metal "
                        "(run make, or set H3I_SHADERS)\n");
        return 1;
    }
    h3i_gpu *gpu = h3i_gpu_create(shaders, err, sizeof err);
    if (gpu == NULL) {
        fprintf(stderr, "h3-image: %s\n", err);
        return 1;
    }
    const double gib = 1024.0 * 1024.0 * 1024.0;
    printf("device:            %s (%s)\n", info.name, info.architecture);
    printf("apple GPU family:  %d%s\n", info.apple_gpu_family,
           info.metal4 ? ", Metal 4" : "");
    printf("unified memory:    %.1f GiB physical\n",
           (double)info.physical_memory / gib);
    printf("Metal budget:      %.2f GiB recommended working set\n",
           (double)info.recommended_working_set / gib);
    printf("max buffer:        %.2f GiB\n",
           (double)info.max_buffer_length / gib);
    printf("shaders:           %s (compiled)\n", shaders);
    h3i_gpu_free(gpu);
    return 0;
}

struct progress_state {
    double start;
    int step, steps;
};

/* Never cancels: the CLI runs to completion (return 0 = continue). */
static int progress_cb(const char *phase, int completed, int total,
                       void *opaque)
{
    struct progress_state *state = (struct progress_state *)opaque;
    char line[160];
    if (strcmp(phase, "denoise step") == 0) {
        state->step = completed;
        state->steps = total;
        if (completed != total) {
            return 0;
        }
        snprintf(line, sizeof line, "denoise: %d/%d steps", state->step,
                 state->steps);
    } else if (strcmp(phase, "denoise block") == 0) {
        snprintf(line, sizeof line, "denoise: step %d/%d, block %2d/%d",
                 state->step + 1, state->steps ? state->steps : 6,
                 completed, total);
    } else {
        snprintf(line, sizeof line, "%s: %d/%d", phase, completed, total);
    }
    fprintf(stderr, "\r[%6.1f s] %-48s", h3i_now() - state->start, line);
    if (completed == total && strcmp(phase, "denoise block") != 0) {
        fputc('\n', stderr);
    }
    return 0;
}

static int parse_int_option(const char *text, long long low, long long high,
                            const char *option, long long *out)
{
    char *end = NULL;
    errno = 0;
    long long value = strtoll(text, &end, 10);
    if (end == text || *end != '\0' || errno != 0 || value < low ||
        value > high) {
        fprintf(stderr, "h3-image: invalid %s %s\n", option, text);
        return 0;
    }
    *out = value;
    return 1;
}

int main(int argc, char **argv)
{
    struct options o;
    memset(&o, 0, sizeof o);
    o.width = 1024;
    o.height = 1024;
    o.output = "h3-image.png";
    o.seed = (uint64_t)time(NULL) ^ ((uint64_t)getpid() << 32);

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define NEED_VALUE()                                                            \
    do {                                                                        \
        if (i + 1 >= argc) {                                                    \
            fprintf(stderr, "h3-image: %s needs a value\n", a);                 \
            return 2;                                                           \
        }                                                                       \
    } while (0)
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else if (strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) {
            NEED_VALUE();
            o.model_dir = argv[++i];
        } else if (strcmp(a, "--diffusion-model") == 0) {
            NEED_VALUE();
            h3i_path_copy(o.dit, sizeof o.dit, argv[++i]);
        } else if (strcmp(a, "--text-encoder") == 0) {
            NEED_VALUE();
            h3i_path_copy(o.text_encoder, sizeof o.text_encoder, argv[++i]);
        } else if (strcmp(a, "--vae") == 0) {
            NEED_VALUE();
            h3i_path_copy(o.vae, sizeof o.vae, argv[++i]);
        } else if (strcmp(a, "--tokenizer") == 0) {
            NEED_VALUE();
            h3i_path_copy(o.tokenizer, sizeof o.tokenizer, argv[++i]);
        } else if (strcmp(a, "-p") == 0 || strcmp(a, "--prompt") == 0) {
            NEED_VALUE();
            o.prompt = argv[++i];
        } else if (strcmp(a, "--prompt-file") == 0) {
            NEED_VALUE();
            o.prompt_file = argv[++i];
        } else if (strcmp(a, "-i") == 0 || strcmp(a, "--image") == 0) {
            NEED_VALUE();
            if (o.reference_count >= H3I_MAX_REFERENCES) {
                fprintf(stderr, "h3-image: at most 16 reference images\n");
                return 2;
            }
            o.references[o.reference_count++] = argv[++i];
        } else if (strcmp(a, "-W") == 0 || strcmp(a, "--width") == 0) {
            NEED_VALUE();
            long long value = 0;
            if (!parse_int_option(argv[i + 1], 16, 16384, a, &value)) {
                return 2;
            }
            o.width = (int)value;
            o.size_given = 1;
            i++;
        } else if (strcmp(a, "-H") == 0 || strcmp(a, "--height") == 0) {
            NEED_VALUE();
            long long value = 0;
            if (!parse_int_option(argv[i + 1], 16, 16384, a, &value)) {
                return 2;
            }
            o.height = (int)value;
            o.size_given = 1;
            i++;
        } else if (strcmp(a, "--min-area") == 0) {
            NEED_VALUE();
            long long value = 0;
            char *end = NULL;
            errno = 0;
            value = strtoll(argv[i + 1], &end, 10);
            if (end == argv[i + 1] || *end != '\0' || errno != 0 ||
                value < 1024 || value > H3I_MAX_AREA) {
                fprintf(stderr, "h3-image: --min-area must be within "
                                "[1024, %lld]\n", H3I_MAX_AREA);
                return 2;
            }
            o.min_area = value;
            i++;
        } else if (strcmp(a, "-s") == 0 || strcmp(a, "--seed") == 0) {
            NEED_VALUE();
            char *end = NULL;
            const char *text = argv[i + 1];
            errno = 0;
            unsigned long long value = 0;
            if (text[0] != '-' && text[0] != '\0') {
                value = strtoull(text, &end, 10);
            }
            if (end == NULL || end == text || *end != '\0' || errno != 0) {
                fprintf(stderr, "h3-image: invalid seed %s\n", text);
                return 2;
            }
            o.seed = (uint64_t)value;
            i++;
        } else if (strcmp(a, "-o") == 0 || strcmp(a, "--output") == 0) {
            NEED_VALUE();
            o.output = argv[++i];
        } else if (strcmp(a, "--weights") == 0) {
            NEED_VALUE();
            const char *mode = argv[++i];
            if (strcmp(mode, "auto") == 0) {
                o.weights_mode = 0;
            } else if (strcmp(mode, "resident") == 0) {
                o.weights_mode = 1;
            } else if (strcmp(mode, "stream") == 0) {
                o.weights_mode = 2;
            } else {
                fprintf(stderr, "h3-image: --weights must be auto, "
                                "resident, or stream\n");
                return 2;
            }
        } else if (strcmp(a, "--neural-split") == 0) {
            NEED_VALUE();
            if (strcmp(argv[++i], "auto") == 0) {
                /* probe at startup (warm-started from cache) and adapt
                 * the split between steps from measured engine times */
                o.neural_split = -1;
            } else {
                char *end = NULL;
                long long v = strtoll(argv[i], &end, 10);
                if (end == NULL || *end != '\0' || v < 0 || v > 99) {
                    fprintf(stderr,
                            "h3-image: --neural-split must be 0..99 or auto\n");
                    return 2;
                }
                o.neural_split = (int)v;
            }
            /* implies --neural-engine; set here so the H3I_ANE setup
             * below (which runs after parsing) sees the NE request */
            if (o.neural_split != 0) {
                o.neural = 1;
            }
        } else if (strcmp(a, "--neural-engine") == 0) {
            o.neural = 1;
        } else if (strcmp(a, "--show") == 0) {
            o.show = 1;
        } else if (strcmp(a, "--profile") == 0) {
            o.profile = 1;
        } else if (strcmp(a, "-q") == 0 || strcmp(a, "--quiet") == 0) {
            o.quiet = 1;
        } else if (strcmp(a, "--info") == 0) {
            o.info = 1;
        } else {
            fprintf(stderr, "h3-image: unknown option %s (see --help)\n", a);
            return 2;
        }
#undef NEED_VALUE
    }

    /* Post-parse validation, in the spec's exact order (§6.1.3). */
    if (o.info) {
        return print_info();
    }
    if (o.prompt_file != NULL) {
        if (o.prompt != NULL) {
            fprintf(stderr, "h3-image: use either --prompt or "
                            "--prompt-file\n");
            return 2;
        }
        FILE *file = fopen(o.prompt_file, "rb");
        if (file == NULL) {
            fprintf(stderr, "h3-image: cannot read %s\n", o.prompt_file);
            return 1;
        }
        fseek(file, 0, SEEK_END);
        long size = ftell(file);
        fseek(file, 0, SEEK_SET);
        if (size < 0) {
            fclose(file);
            fprintf(stderr, "h3-image: cannot read %s\n", o.prompt_file);
            return 1;
        }
        o.prompt_file_text = (char *)malloc((size_t)size + 1);
        if (o.prompt_file_text == NULL) {
            fclose(file);
            fprintf(stderr, "h3-image: cannot read %s\n", o.prompt_file);
            return 1;
        }
        size_t got = fread(o.prompt_file_text, 1, (size_t)size, file);
        fclose(file);
        o.prompt_file_text[got] = '\0';
        while (got > 0 && (o.prompt_file_text[got - 1] == '\n' ||
                           o.prompt_file_text[got - 1] == '\r')) {
            got--;
        }
        o.prompt_file_text[got] = '\0';
        o.prompt = o.prompt_file_text;
    }
    if (o.prompt == NULL || *o.prompt == '\0') {
        fprintf(stderr, "h3-image: a prompt is required (-p or "
                        "--prompt-file)\n\n");
        usage(argv[0]);
        return 2;
    }
    if (o.reference_count > 0) {
        h3i_image image;
        memset(&image, 0, sizeof image);
        char err[512];
        if (!h3i_image_read(o.references[0], &image, err, sizeof err)) {
            fprintf(stderr, "h3-image: %s\n", err);
            free(o.prompt_file_text);
            return 1;
        }
        if (!o.size_given) {
            o.width = image.width;
            o.height = image.height;
        }
        h3i_image_free(&image);
    }

    h3i_paths paths;
    memset(&paths, 0, sizeof paths);
    h3i_path_copy(paths.dit, sizeof paths.dit, o.dit);
    h3i_path_copy(paths.dit_heads, sizeof paths.dit_heads, o.dit_heads);
    h3i_path_copy(paths.text_encoder, sizeof paths.text_encoder,
                  o.text_encoder);
    h3i_path_copy(paths.vae, sizeof paths.vae, o.vae);
    h3i_path_copy(paths.tokenizer, sizeof paths.tokenizer, o.tokenizer);
    {
        char err[512];
        if (!h3i_model_resolve(o.model_dir, &paths, err, sizeof err)) {
            fprintf(stderr, "h3-image: %s\n", err);
            free(o.prompt_file_text);
            return 1;
        }
    }
    if (o.profile) {
        setenv("H3I_PROFILE", "1", 1);
    }
    if (o.neural && getenv("H3I_ANE") == NULL) {
        const char *home = getenv("HOME");
        if (home == NULL || *home == '\0') {
            fprintf(stderr, "h3-image: --neural-engine needs HOME or "
                            "H3I_ANE=DIR\n");
            free(o.prompt_file_text);
            return 2;
        }
        char ane[4096];
        snprintf(ane, sizeof ane,
                 "%s/Library/Caches/h3-image/neural-engine", home);
        setenv("H3I_ANE", ane, 1);
    }
    if (o.neural_split != 0) {
        o.neural = 1;
        char sp[16];
        if (o.neural_split < 0) {
            snprintf(sp, sizeof sp, "auto");
        } else {
            snprintf(sp, sizeof sp, "%d", o.neural_split);
        }
        setenv("H3I_NEURAL_SPLIT", sp, 1);
    }

    h3i_canvas canvas;
    {
        char err[512];
        if (!h3i_canvas_resolve(o.width, o.height,
                                o.min_area != 0 ? o.min_area
                                                : H3I_DEFAULT_MIN_AREA,
                                &canvas, err, sizeof err)) {
            fprintf(stderr, "h3-image: %s\n", err);
            free(o.prompt_file_text);
            return 2;
        }
    }
    if (!o.quiet) {
        fprintf(stderr, "h3-image %s\n", H3I_VERSION_STRING);
        fprintf(stderr, "  diffusion model: %s%s%s\n", paths.dit,
                paths.dit_heads[0] ? " + " : "", paths.dit_heads);
        fprintf(stderr, "  text encoder:    %s\n", paths.text_encoder);
        fprintf(stderr, "  vae:             %s\n", paths.vae);
        for (size_t r = 0; r < o.reference_count; r++) {
            fprintf(stderr, "  <Picture %zu>:     %s\n", r + 1,
                    o.references[r]);
        }
        fprintf(stderr,
                "  image:           %dx%d on a %dx%d canvas (%d image "
                "tokens), seed %" PRIu64 "\n",
                o.width, o.height, canvas.canvas_w, canvas.canvas_h,
                (int)(canvas.latent_w * canvas.latent_h / 4),
                o.seed);
    }

    char shaders[4096];
    if (h3i_shader_path(shaders, sizeof shaders) == NULL) {
        fprintf(stderr, "h3-image: cannot find build/h3i_shaders.metal "
                        "(run make, or set H3I_SHADERS)\n");
        free(o.prompt_file_text);
        return 1;
    }
    char err[512];
    h3i_gpu *gpu = h3i_gpu_create(shaders, err, sizeof err);
    if (gpu == NULL) {
        fprintf(stderr, "h3-image: %s\n", err);
        free(o.prompt_file_text);
        return 1;
    }

    if (o.weights_mode == 1) {
        setenv("H3I_WEIGHTS", "resident", 1);
    } else if (o.weights_mode == 2) {
        setenv("H3I_WEIGHTS", "stream", 1);
    }

    h3i_gen_request request;
    memset(&request, 0, sizeof request);
    request.prompt = o.prompt;
    request.references = o.references;
    request.reference_count = o.reference_count;
    request.width = o.width;
    request.height = o.height;
    request.min_area = o.min_area;
    request.seed = o.seed;
    request.paths = &paths;
    request.gpu = gpu;
    struct progress_state pstate = { h3i_now(), 0, 0 };
    request.progress = o.quiet ? NULL : progress_cb;
    request.progress_opaque = &pstate;

    h3i_gen_result result;
    int ok = h3i_generate(&request, &result, err, sizeof err);
    if (!ok) {
        fprintf(stderr, "h3-image: %s\n", err);
        h3i_gpu_free(gpu);
        free(o.prompt_file_text);
        return 1;
    }
    if (!o.quiet) {
        fputc('\n', stderr);
    }
    if (!h3i_image_write_png(o.output, result.rgb, result.width,
                             result.height, err, sizeof err)) {
        fprintf(stderr, "h3-image: %s\n", err);
        h3i_gen_result_free(&result);
        h3i_gpu_free(gpu);
        free(o.prompt_file_text);
        return 1;
    }
    if (!o.quiet || o.profile) {
        fprintf(stderr,
                "wrote %s (%dx%d) in %.1f s: prompt %.1f s (%zu tokens)%s, "
                "denoise %.1f s (%s %s weights%s), decode %.1f s\n",
                o.output, result.width, result.height,
                result.seconds_total, result.seconds_text,
                result.text_tokens, "", result.seconds_dit,
                result.streamed ? "streamed" : "resident",
                result.quantized ? "quantized" : "BF16",
                result.neural_engine ? ", Neural Engine" : "",
                result.seconds_vae);
    }
    if (o.show) {
        h3i_terminal_protocol protocol = h3i_terminal_detect();
        if (protocol == H3I_TERM_NONE) {
            fprintf(stderr, "h3-image: --show needs a terminal with Kitty "
                            "or iTerm2 graphics\n");
        } else if (!h3i_terminal_display_rgb24(
                       protocol, result.rgb, result.width, result.height,
                       result.width * 3, err, sizeof err)) {
            fprintf(stderr, "h3-image: cannot display the image: %s\n", err);
        }
    }
    h3i_gen_result_free(&result);
    h3i_gpu_free(gpu);
    free(o.prompt_file_text);
    return 0;
}
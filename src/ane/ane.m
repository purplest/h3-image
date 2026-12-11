/* h3-image — Neural Engine runner (SPEC §5.3): generate/compile/cache the
 * four FP16 block models and run them zero-copy on the calling thread. */
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "ane/ane.h"
#include "ane/spec.h"
#include "app/error.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct h3i_ane_runner {
    uint32_t rows;
    double seconds;
    uint64_t generated;
    uint64_t copies;
};

/* One runner per process (the DiT setup); ARC-managed here so the C
 * struct above stays pointer-free. */
static MLModel *g_model[H3I_ANE_OPS];

static const uint32_t H3I_ANE_CIN[H3I_ANE_OPS] = {5376, 7168, 5376, 14336};
static const uint32_t H3I_ANE_COUT[H3I_ANE_OPS] = {21504, 5376, 14336, 5376};
static const char *const H3I_ANE_NAME[H3I_ANE_OPS] = {"qkv", "out", "mlpin",
                                                      "down"};

/* mlpin carries two weight matrices (wg, wu); every other op carries
 * one (w). Input 0 is always the activation "x". */
static int ane_nweights(int op)
{
    return op == 2 ? 3 : 2;
}

static const char *ane_iname(int op, int i)
{
    if (i == 0) {
        return "x";
    }
    return op == 2 ? (i == 1 ? "wg" : "wu") : "w";
}

uint32_t h3i_ane_rows_for(uint32_t seq)
{
    if (seq == 0) {
        return 0;
    }
    return ((seq + H3I_ANE_ROW_ALIGN - 1) / H3I_ANE_ROW_ALIGN) *
           H3I_ANE_ROW_ALIGN;
}

static int tmpdir(char *out, size_t cap)
{
    const char *t = getenv("TMPDIR");
    if (t == NULL || *t == '\0') {
        t = "/tmp";
    }
    size_t n = strlen(t);
    if (n + 1 > cap) {
        return 0;
    }
    memcpy(out, t, n);
    out[n] = '\0';
    if (n > 0 && out[n - 1] == '/') {
        out[n - 1] = '\0';
    }
    return 1;
}

/* Generate + compile one model into the cache (SPEC §5.3). */
static int ane_generate(const char *dir, uint32_t rows, int m,
                        h3i_ane_runner *runner, char *error,
                        size_t error_size)
{
    @autoreleasepool {
        char scratch[1024];
        char td[256];
        if (!tmpdir(td, sizeof td)) {
            h3i_fail(error, error_size, "ANE: TMPDIR too long");
            return 0;
        }
        snprintf(scratch, sizeof scratch, "%s/h3i-ane-%d-%u-%s", td,
                 (int)getpid(), rows, H3I_ANE_NAME[m]);
        [[NSFileManager defaultManager] removeItemAtPath:@(scratch)
                                                    error:nil];
        char pkg[1024];
        snprintf(pkg, sizeof pkg, "%s/model.mlpackage", scratch);
        if (!h3i_ane_spec_write(m, rows, scratch, error, error_size)) {
            [[NSFileManager defaultManager] removeItemAtPath:@(scratch)
                                                        error:nil];
            return 0;
        }
        NSError *e = nil;
        NSURL *compiled =
            [MLModel compileModelAtURL:[NSURL fileURLWithPath:@(pkg)]
                                 error:&e];
        if (compiled == nil) {
            h3i_fail(error, error_size,
                     "ANE: compile %s failed: %s", H3I_ANE_NAME[m],
                     e.localizedDescription.UTF8String);
            [[NSFileManager defaultManager] removeItemAtPath:@(scratch)
                                                        error:nil];
            return 0;
        }
        char dest[1024];
        snprintf(dest, sizeof dest, "%s/%s/r%u", dir, H3I_ANE_MODEL_FORMAT,
                 rows);
        [[NSFileManager defaultManager] createDirectoryAtPath:@(dest)
                                  withIntermediateDirectories:YES
                                                   attributes:nil
                                                        error:nil];
        char target[1024];
        snprintf(target, sizeof target, "%s/%s.mlmodelc", dest,
                 H3I_ANE_NAME[m]);
        NSError *me = nil;
        if (![[NSFileManager defaultManager]
                 moveItemAtPath:compiled.path
                         toPath:@(target)
                          error:&me]) {
            /* Another process may have won the race; accept an existing
             * target, otherwise fail. */
            if (access(target, F_OK) != 0) {
                h3i_fail(error, error_size,
                         "ANE: cannot cache %s: %s", H3I_ANE_NAME[m],
                         me.localizedDescription.UTF8String);
                [[NSFileManager defaultManager] removeItemAtPath:compiled.path
                                                            error:nil];
                [[NSFileManager defaultManager]
                     removeItemAtPath:@(scratch) error:nil];
                return 0;
            }
        }
        if (access(compiled.path.UTF8String, F_OK) == 0) {
            [[NSFileManager defaultManager]
                 removeItemAtPath:compiled.path error:nil];
        }
        [[NSFileManager defaultManager] removeItemAtPath:@(scratch)
                                                    error:nil];
        runner->generated++;
        return 1;
    }
}

/* Validate a loaded model's FP16 shapes (SPEC §5.3). */
static int ane_shape_ok(MLFeatureDescription *fd, uint32_t want_r0,
                        uint32_t want_r1)
{
    if (fd == nil) {
        return 0;
    }
    MLMultiArrayConstraint *at = fd.multiArrayConstraint;
    if (at == nil || at.dataType != MLMultiArrayDataTypeFloat16 ||
        at.shape.count != 2) {
        return 0;
    }
    return [at.shape[0] unsignedIntValue] == want_r0 &&
           [at.shape[1] unsignedIntValue] == want_r1;
}

static int ane_validate(MLModel *model, int m, uint32_t rows,
                        const char *path, char *error, size_t error_size)
{
    @autoreleasepool {
        int ok = 1;
        NSDictionary<NSString *, MLFeatureDescription *> *ins =
            model.modelDescription.inputDescriptionsByName;
        int nw = ane_nweights(m);
        ok = ok && ((int)ins.count == nw);
        for (int i = 0; ok && i < nw; i++) {
            const char *want_name = ane_iname(m, i);
            uint32_t r0 = i == 0 ? rows : H3I_ANE_CIN[m];
            uint32_t r1 = i == 0 ? H3I_ANE_CIN[m] : H3I_ANE_COUT[m];
            ok = ane_shape_ok(ins[@(want_name)], r0, r1);
        }
        if (ok) {
            MLFeatureDescription *fo =
                model.modelDescription.outputDescriptionsByName[@"y"];
            ok = ane_shape_ok(fo, rows, H3I_ANE_COUT[m]);
        }
        if (ok) {
            return 1;
        }
        h3i_fail(error, error_size,
                 "%s does not have the expected FP16 inputs and output "
                 "for %u rows (delete it to have it made again)",
                 path, rows);
        return 0;
    }
}

h3i_ane_runner *h3i_ane_runner_create(const char *dir, uint32_t rows,
                                      char *error, size_t error_size)
{
    @autoreleasepool {
        if (dir == NULL || *dir == '\0' || rows == 0 ||
            rows % H3I_ANE_ROW_ALIGN != 0) {
            h3i_fail(error, error_size,
                     "ANE: cache dir must be non-empty and rows a "
                     "multiple of %u (got %u)",
                     H3I_ANE_ROW_ALIGN, rows);
            return NULL;
        }
        h3i_ane_runner *r =
            (h3i_ane_runner *)calloc(1, sizeof *r);
        if (r == NULL) {
            h3i_fail(error, error_size, "ANE: out of memory");
            return NULL;
        }
        r->rows = rows;
        for (int m = 0; m < H3I_ANE_OPS; m++) {
            char path[1024];
            snprintf(path, sizeof path, "%s/%s/r%u/%s.mlmodelc", dir,
                     H3I_ANE_MODEL_FORMAT, rows, H3I_ANE_NAME[m]);
            if (access(path, F_OK) != 0) {
                if (!ane_generate(dir, rows, m, r, error, error_size)) {
                    h3i_ane_runner_free(r);
                    return NULL;
                }
            }
            NSError *e = nil;
            MLModelConfiguration *cfg = [MLModelConfiguration new];
            cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
            MLModel *model = [MLModel modelWithContentsOfURL:
                                        [NSURL fileURLWithPath:@(path)]
                                               configuration:cfg
                                                       error:&e];
            if (model == nil) {
                h3i_fail(error, error_size, "ANE: cannot load %s: %s", path,
                         e.localizedDescription.UTF8String);
                h3i_ane_runner_free(r);
                return NULL;
            }
            if (!ane_validate(model, m, rows, path, error, error_size)) {
                h3i_ane_runner_free(r);
                return NULL;
            }
            g_model[m] = model;
        }
        return r;
    }
}

void h3i_ane_runner_free(h3i_ane_runner *runner)
{
    if (runner == NULL) {
        return;
    }
    free(runner);
}

static MLMultiArray *ane_wrap(void *buf, uint32_t rows, uint32_t cols,
                              NSError **error)
{
    return [[MLMultiArray alloc] initWithDataPointer:buf
                                               shape:@[@(rows), @(cols)]
                                            dataType:MLMultiArrayDataTypeFloat16
                                             strides:@[@(cols), @(1)]
                                         deallocator:nil
                                               error:error];
}

int h3i_ane_predict(h3i_ane_runner *runner, int op, void **io,
                    char *error, size_t error_size)
{
    if (runner == NULL || io == NULL || op < 0 || op >= H3I_ANE_OPS) {
        h3i_fail(error, error_size, "ANE: bad predict request");
        return 0;
    }
    @autoreleasepool {
        uint32_t cin = H3I_ANE_CIN[op];
        uint32_t cout = H3I_ANE_COUT[op];
        int nw = ane_nweights(op);
        NSMutableDictionary<NSString *, MLMultiArray *> *feats =
            [NSMutableDictionary dictionary];
        NSError *e = nil;
        MLMultiArray *x = ane_wrap(io[0], runner->rows, cin, &e);
        if (x == nil) {
            h3i_fail(error, error_size, "ANE: wrap x: %s",
                     e.localizedDescription.UTF8String);
            return 0;
        }
        feats[@"x"] = x;
        for (int i = 1; i < nw; i++) {
            MLMultiArray *w = ane_wrap(io[i], cin, cout, &e);
            if (w == nil) {
                h3i_fail(error, error_size, "ANE: wrap w%d: %s", i,
                         e.localizedDescription.UTF8String);
                return 0;
            }
            feats[@(ane_iname(op, i))] = w;
        }
        MLMultiArray *y = ane_wrap(io[nw], runner->rows, cout, &e);
        if (y == nil) {
            h3i_fail(error, error_size, "ANE: wrap y: %s",
                     e.localizedDescription.UTF8String);
            return 0;
        }
        MLPredictionOptions *opt = [MLPredictionOptions new];
        opt.outputBackings = @{@"y": y};
        MLDictionaryFeatureProvider *prov =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:feats
                                                              error:&e];
        if (prov == nil) {
            h3i_fail(error, error_size, "ANE: features: %s",
                     e.localizedDescription.UTF8String);
            return 0;
        }
        CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
        id<MLFeatureProvider> out =
            [g_model[op] predictionFromFeatures:prov
                                              options:opt
                                                error:&e];
        runner->seconds += CFAbsoluteTimeGetCurrent() - t0;
        if (out == nil) {
            h3i_fail(error, error_size, "ANE: predict %s: %s",
                     H3I_ANE_NAME[op], e.localizedDescription.UTF8String);
            return 0;
        }
        MLMultiArray *gy = [[out featureValueForName:@"y"] multiArrayValue];
        if (gy == nil || (size_t)gy.count != (size_t)runner->rows * cout) {
            h3i_fail(error, error_size, "ANE: predict %s returned no y",
                     H3I_ANE_NAME[op]);
            return 0;
        }
        if (gy.dataPointer != io[nw]) {
            memcpy(io[nw], gy.dataPointer,
                   (size_t)runner->rows * cout * sizeof(uint16_t));
            runner->copies++;
        }
        return 1;
    }
}

double h3i_ane_seconds(const h3i_ane_runner *runner)
{
    return runner ? runner->seconds : 0.0;
}

uint64_t h3i_ane_generated(const h3i_ane_runner *runner)
{
    return runner ? runner->generated : 0;
}

uint64_t h3i_ane_copies(const h3i_ane_runner *runner)
{
    return runner ? runner->copies : 0;
}
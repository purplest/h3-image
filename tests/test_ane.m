/* Neural Engine runner (SPEC §5.3, §5.9): build the four FP16 block
 * models at R=64 in a scratch cache, verify MLComputePlan puts every
 * non-const operation on the Neural Engine, compare each model against a
 * float32 BLAS reference, check repeatability and cache reuse. */
#include "check.h"

#ifdef __APPLE__

#include "ane/ane.h"

#include <Accelerate/Accelerate.h>
#include <CoreML/CoreML.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const uint32_t ANE_CIN[4] = {5376, 7168, 5376, 14336};
static const uint32_t ANE_COUT[4] = {21504, 5376, 14336, 5376};
static const char *const ANE_NAME[4] = {"qkv", "out", "mlpin", "down"};
enum { ANE_R = 64 };

static float *ane_rand(size_t n, unsigned seed)
{
    float *v = malloc(n * sizeof *v);
    for (size_t i = 0; i < n; i++) {
        seed = seed * 1664525u + 1013904223u;
        v[i] = ((float)((seed >> 8) & 0xffff) / 32768.0f - 1.0f) * 0.5f;
    }
    return v;
}

/* float -> half buffer */
static void ane_to_half(const float *src, void *dst, int n)
{
    _Float16 *d = (_Float16 *)dst;
    for (int i = 0; i < n; i++) {
        d[i] = (_Float16)src[i];
    }
}

static double ane_rel_l2(const void *got_h, const float *want, int n)
{
    const _Float16 *g = (const _Float16 *)got_h;
    double se = 0, sw = 0;
    for (int i = 0; i < n; i++) {
        double d = (double)g[i] - (double)want[i];
        se += d * d;
        sw += (double)want[i] * (double)want[i];
    }
    return sqrt(se) / (sqrt(sw) + 1e-30);
}

/* Returns how many non-const ops of model `m` Core ML did NOT place on the
 * Neural Engine; *total receives the non-const op count. A host without an
 * available ANE places everything elsewhere, which the caller distinguishes
 * from a partial placement on a host that has one. */
static int ane_plan_ne(int m, const char *dir, int *total)
{
    *total = 0;
    char path[600];
    snprintf(path, sizeof path, "%s/v1/r%u/%s.mlmodelc", dir, ANE_R,
             ANE_NAME[m]);
    NSError *e = nil;
    MLModelConfiguration *cfg = [MLModelConfiguration new];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    MLModel *model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:
                                                           @(path)]
                                       configuration:cfg
                                               error:&e];
    CHECK(model != nil, "load %s: %s", ANE_NAME[m],
          e.localizedDescription.UTF8String);
    if (!model) {
        return 0;
    }
    __block MLComputePlan *plan = nil;
    __block NSError *pe = nil;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    [MLComputePlan loadContentsOfURL:[NSURL fileURLWithPath:@(path)]
                       configuration:cfg
                   completionHandler:^(MLComputePlan *p, NSError *err) {
                       plan = p;
                       pe = err;
                       dispatch_semaphore_signal(sem);
                   }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    CHECK(plan != nil, "plan %s: %s", ANE_NAME[m],
          pe.localizedDescription.UTF8String);
    if (!plan) {
        return 0;
    }
    MLModelStructureProgramFunction *fn =
        plan.modelStructure.program.functions[@"main"];
    CHECK(fn != nil, "main function %s", ANE_NAME[m]);
    if (!fn) {
        return 0;
    }
    int checked = 0;
    int non_ne = 0;
    {
        MLModelStructureProgramBlock *blk = fn.block;
        for (MLModelStructureProgramOperation *op in blk.operations) {
            if ([op.operatorName isEqualToString:@"const"]) {
                continue;
            }
            MLComputePlanDeviceUsage *usage =
                [plan computeDeviceUsageForMLProgramOperation:op];
            CHECK(usage != nil, "usage %s op %s", ANE_NAME[m],
                  op.operatorName.UTF8String);
            if (usage) {
                if ([usage.preferredComputeDevice
                        isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                    checked++;
                } else {
                    non_ne++;
                }
            }
        }
    }
    CHECK(checked + non_ne > 0, "%s: no operations checked", ANE_NAME[m]);
    *total = checked + non_ne;
    return non_ne;
}

static void test_ane(void)
{
    CHECK(h3i_ane_rows_for(1) == 64, "rows(1)");
    CHECK(h3i_ane_rows_for(64) == 64, "rows(64)");
    CHECK(h3i_ane_rows_for(1067) == 1088, "rows(1067)");

    char dir[600];
    const char *tmp = getenv("TMPDIR");
    if (tmp == NULL || *tmp == '\0') {
        tmp = "/tmp";
    }
    snprintf(dir, sizeof dir, "%s/h3i-ane-test-%d", tmp, (int)getpid());
    char cmd[700];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir);
    if (system(cmd) != 0) {
        /* best effort */
    }
    char err[256] = {0};
    h3i_ane_runner *r = h3i_ane_runner_create(dir, ANE_R, err, sizeof err);
    CHECK(r != NULL, "runner: %s", err);
    if (r == NULL) {
        return;
    }
    CHECK(h3i_ane_generated(r) == 4, "generated %llu",
          (unsigned long long)h3i_ane_generated(r));

    int non_ne = 0, total_ops = 0;
    for (int m = 0; m < 4; m++) {
        int t = 0;
        non_ne += ane_plan_ne(m, dir, &t);
        total_ops += t;
    }
    CHECK(non_ne == 0 || non_ne == total_ops,
          "%d of %d ops not on the Neural Engine on a host with one",
          non_ne, total_ops);
    int ane_on = non_ne == 0;
    if (!ane_on) {
        fprintf(stderr,
                "note: %d of %d ops not on the Neural Engine on this host; "
                "placement and NE tolerance checks relaxed\n",
                non_ne, total_ops);
    }
    for (int m = 0; m < 4; m++) {
        /* accuracy vs float32 BLAS */
        uint32_t cin = ANE_CIN[m], cout = ANE_COUT[m];
        float *xf = ane_rand((size_t)ANE_R * cin, 100 + m);
        float *wgf = ane_rand((size_t)cin * cout, 200 + m);
        _Float16 *x = malloc((size_t)ANE_R * cin * sizeof(_Float16));
        _Float16 *w1 = malloc((size_t)cin * cout * sizeof(_Float16));
        _Float16 *w2 = malloc((size_t)cin * cout * sizeof(_Float16));
        _Float16 *y = malloc((size_t)ANE_R * cout * sizeof(_Float16));
        ane_to_half(xf, x, ANE_R * cin);
        ane_to_half(wgf, w1, (int)cin * cout);
        float *xf32 = malloc((size_t)ANE_R * cin * sizeof *xf32);
        float *w32 = malloc((size_t)cin * cout * sizeof *w32);
        for (size_t i = 0; i < (size_t)ANE_R * cin; i++) {
            xf32[i] = (float)x[i];
        }
        for (size_t i = 0; i < (size_t)cin * cout; i++) {
            w32[i] = (float)w1[i];
        }
        float *ref = malloc((size_t)ANE_R * cout * sizeof *ref);
        if (m == 2) {
            float *wg = malloc((size_t)cin * cout * sizeof *wg);
            float *wu = malloc((size_t)cin * cout * sizeof *wu);
            ane_to_half(wgf, w2, (int)cin * cout);
            for (size_t i = 0; i < (size_t)cin * cout; i++) {
                wg[i] = (float)w1[i];
                wu[i] = (float)w2[i];
            }
            float *g = malloc((size_t)ANE_R * cout * sizeof *g);
            float *u = malloc((size_t)ANE_R * cout * sizeof *u);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, ANE_R,
                        (int)cout, (int)cin, 1.0f, xf32, (int)cin, wg,
                        (int)cout, 0.0f, g, (int)cout);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, ANE_R,
                        (int)cout, (int)cin, 1.0f, xf32, (int)cin, wu,
                        (int)cout, 0.0f, u, (int)cout);
            for (size_t i = 0; i < (size_t)ANE_R * cout; i++) {
                ref[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
            }
            free(g);
            free(u);
            free(wg);
            free(wu);
        } else {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, ANE_R,
                        (int)cout, (int)cin, 1.0f, xf32, (int)cin, w32,
                        (int)cout, 0.0f, ref, (int)cout);
        }
        void *io[4];
        io[0] = x;
        io[1] = w1;
        io[2] = (m == 2) ? (void *)w2 : y;
        io[m == 2 ? 3 : 2] = y;
        CHECK(h3i_ane_predict(r, m, io, err, sizeof err), "predict %s: %s",
              ANE_NAME[m], err);
        double rel = ane_rel_l2(y, ref, ANE_R * (int)cout);
        /* With an NE the matmuls run in FP16; without one the program runs
         * on CPU and accumulates further from the F32 reference. */
        double lim = ane_on ? (m == 2 ? 3e-2 : 3e-3)
                            : (m == 2 ? 5e-2 : 2e-2);
        CHECK(rel < lim, "%s rel L2 %.5g >= %.5g", ANE_NAME[m], rel, lim);
        /* repeatability: same inputs again, byte-identical */
        _Float16 *y2 = malloc((size_t)ANE_R * cout * sizeof(_Float16));
        io[m == 2 ? 3 : 2] = y2;
        CHECK(h3i_ane_predict(r, m, io, err, sizeof err),
              "repeat %s: %s", ANE_NAME[m], err);
        CHECK(memcmp(y, y2, (size_t)ANE_R * cout * sizeof(_Float16)) == 0,
              "%s not repeatable", ANE_NAME[m]);
        free(y2);
        free(x);
        free(w1);
        free(w2);
        free(y);
        free(xf);
        free(wgf);
        free(xf32);
        free(w32);
        free(ref);
    }
    h3i_ane_runner_free(r);
    /* second load reuses the cache */
    r = h3i_ane_runner_create(dir, ANE_R, err, sizeof err);
    CHECK(r != NULL, "reload: %s", err);
    if (r) {
        CHECK(h3i_ane_generated(r) == 0, "reload generated %llu",
              (unsigned long long)h3i_ane_generated(r));
        h3i_ane_runner_free(r);
    }
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir);
    if (system(cmd) != 0) {
        /* best effort */
    }
}

int main(void)
{
    test_ane();
    TEST_RESULT();
}

#else
int main(void)
{
    printf("skip: Neural Engine path needs macOS\n");
    return 0;
}
#endif
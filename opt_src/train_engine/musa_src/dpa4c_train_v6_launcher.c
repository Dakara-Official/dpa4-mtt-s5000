/* C11, one driver context per process. The current PyTorch stream owns launches. */
#include "dpa4c_train_v6_abi.h"
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>

_Static_assert(B_COUNT == 6 && DPA4C_V6_RAD_CTAS + 9 + 3 + DPA4C_V6_INACTIVE_CTAS <= 47,
               "six stages, single B5 wave");
enum { FN_B0, B1_S4, B1_S8, FN_B2, B3_S4, B3_S8, FN_B4, FN_B5, FN_COUNT };

typedef int (*GetCtx)(void **);
typedef int (*Load)(void **, const char *);
typedef int (*GetFn)(void **, void *, const char *);
typedef int (*Launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned,
                      unsigned, unsigned, void *, void **, void **);

static const char *const names[FN_COUNT] = {
    "dpa4c_v6_b0", "dpa4c_v6_b1_s4", "dpa4c_v6_b1_s8", "dpa4c_v6_b2",
    "dpa4c_v6_b3_s4", "dpa4c_v6_b3_s8", "dpa4c_v6_b4", "dpa4c_v6_b5"
};
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local char error[512];
static void *driver, *module, *context, *fn[FN_COUNT];
static GetCtx current;
static Launch launch;

static int failed(const char *where, int rc) {
    snprintf(error, sizeof(error), "%s failed (rc=%d)", where, rc);
    return rc ? rc : -1;
}

static int load_module(const char *path) {
    if (!driver) driver = dlopen("libmusa.so", RTLD_NOW | RTLD_GLOBAL);
    if (!driver) driver = dlopen("libmusa.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!driver) return failed("dlopen(libmusa.so)", -1);
    current = (GetCtx)dlsym(driver, "muCtxGetCurrent");
    Load load = (Load)dlsym(driver, "muModuleLoad");
    GetFn lookup = (GetFn)dlsym(driver, "muModuleGetFunction");
    launch = (Launch)dlsym(driver, "muLaunchKernel");
    if (!current || !load || !lookup || !launch) return failed("MUSA Driver API", -2);
    void *ctx = NULL;
    int rc = current(&ctx);
    if (rc || !ctx) return failed("muCtxGetCurrent", rc);
    if (context) return context == ctx ? 0 : failed("context mismatch", -3);
    if (!path || !*path) return failed("empty mubin path", -4);
    rc = load(&module, path);
    if (rc || !module) return failed("muModuleLoad", rc);
    for (int k = 0; k < FN_COUNT; ++k) {
        rc = lookup(&fn[k], module, names[k]);
        if (rc || !fn[k]) return failed(names[k], rc);
    }
    context = ctx;
    return 0;
}

int dpa4c_v6_init(const char *path, int abi) {
    if (abi != DPA4C_V6_ABI_VERSION) return failed("ABI mismatch", -5);
    pthread_mutex_lock(&lock);
    int rc = load_module(path);
    pthread_mutex_unlock(&lock);
    return rc;
}

const char *dpa4c_v6_error(void) { return error; }

/* fit_s selects the entry points on the host. The device ABI stays at 32 bytes. */
int dpa4c_v6_launch(const uint64_t *desc, int p0, int p1, int p2, int p3, int p4, int p5,
                  int first, int end, int repeats, int fit_s, void *stream) {
    void *ctx = NULL;
    if (!context || current(&ctx) || ctx != context) return failed("context", -6);
    const int mode = p4;
    if (mode & ~(GRAD_ONLY | CACHE_ONLY | SAVE_GRAD | RAD_ONLY | FIT_ONLY | PAIR_ONLY |
                 STOP_MOM | STOP_RO | STOP_FIT | STOP_REV))
        return failed("unknown launch flags", -7);
    if (!desc || p0 <= 0 || p0 > DPA4C_V6_MAX_N || p1 < 1 || p1 > 3 || p2 < 1 || p3 < 0 ||
        p5 < p1 || p5 > 32*DPA4C_V6_INACTIVE_CTAS || (fit_s != 4 && fit_s != 8) ||
        first < 0 || first >= end || end > B_COUNT || repeats < 1 ||
        ((mode & CACHE_ONLY) && (first != B0 || end != B1 || mode != CACHE_ONLY)))
        return failed("launch arguments", -7);
    const int profile = mode & (RAD_ONLY | FIT_ONLY | PAIR_ONLY);
    if (profile && !((first == B0 && end == B1 && mode == RAD_ONLY) ||
                     ((first == B0 || first == B4) && end == B5 &&
                      (mode == RAD_ONLY || mode == FIT_ONLY || mode == PAIR_ONLY))))
        return failed("invalid family timing", -8);
    const int stop = mode & (STOP_MOM | STOP_RO | STOP_FIT | STOP_REV);
    if (stop && (stop != mode || (stop & (stop - 1)) || first != B0 ||
                 (end != B2 && end != B4)))
        return failed("invalid component prefix", -9);
    const int fit = 96*fit_s;
    const int block[B_COUNT] = {256, fit, 128, fit, 256, 256};
    const int pairs = p1*p1;
    const int g0 = mode == CACHE_ONLY ? pairs :
                   (end == B1 && profile == RAD_ONLY ? p2 : pairs+p2);
    const int g4 = profile == RAD_ONLY ? p2 : profile == FIT_ONLY ? DPA4C_V6_PF_FIRST :
                   profile == PAIR_ONLY ? pairs : DPA4C_V6_PF_FIRST+pairs+p2;
    const int grid[B_COUNT] = {g0, p0, p0+1, p0, g4, DPA4C_V6_RAD_CTAS+9+p1+DPA4C_V6_INACTIVE_CTAS};
    const int kernels[B_COUNT] = {FN_B0, fit_s == 4 ? B1_S4 : B1_S8, FN_B2,
                                  fit_s == 4 ? B3_S4 : B3_S8, FN_B4, FN_B5};
    int flags = mode;
    void *args[7] = {&desc, &p0, &p1, &p2, &p3, &flags, &p5};
    for (int s = 0; s < repeats; ++s) {
        for (int k = first; k < end; ++k) {
            flags = (stop || profile) && k != end-1 ? 0 : mode;
            int kernel = kernels[k];
            int rc = launch(fn[kernel], (unsigned)grid[k], 1, 1, (unsigned)block[k],
                            1, 1, 0, stream, args, NULL);
            if (rc) return failed(names[kernel], rc);
        }
        if (end < B_COUNT && p3 < INT32_MAX) ++p3;
    }
    return 0;
}

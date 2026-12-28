// Pure C11 MUSA Driver API Launcher for DPA4C Nano Phase-2 (:v5.5, ABI 2615) Native Training `.mubin` (mp_31).
//
// Zero dependency on MUSA headers or `libmusart.so`: resolves `muCtxGetCurrent`,
// `muModuleLoadData`, `muModuleLoad`, `muModuleGetFunction`, and `muLaunchKernel`
// dynamically from the host driver's `libmusa.so` via `dlsym`/`dlopen`.
//
// 35 device kernels (uniform 7-arg ABI: desc, N, nat, emax, B, T, mode):
//   - 0..11  : Legacy :v4 0-spill fallback & eval suite
//   - 12..20 : Track 1 :v5.5 pipe per-edge suite (F1/F3a_{768|384|192}, F2_edge_1a, F3b4_mix_atom 256T TILE=32, F4)
//   - 21..22 : Legacy mono provisional dual-bank F45_pb (46/47, 768T) + pb_sync (1, 256T)
//   - 23     : Opt-in guarded release-acquire F45_bar (37/38, 256T; default OFF)
//   - 24..25 : Opt-in guarded N<=16 2-launch F123a_small (FIT_W1) + F3b45_small (TILE=32; default OFF)
//   - 26..31 : ABI 2614 FittingNet arch variants: F1/F3a_w1, F1/F3a_b2, F1/F3a_b4 (explicit opt-in only)
//   - 32     : ABI 2614 F3b4_mix_atom_128 (128T TILE=16 100%-active occ=8)
//   - 33..34 : ABI 2615 PRIMARY disjoint CTA-45 split F45_pb_split (49/50, 384T) + dedicated PF_CACHE_DST (T*T, 64T)

#include "dpa4c_train_abi.h"

#include <dlfcn.h>
#ifndef RTLD_DEFAULT
#define RTLD_DEFAULT ((void *)0)
#endif
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int MUresult;
typedef int MUdevice;
typedef void* MUcontext;
typedef void* MUmodule;
typedef void* MUfunction;
typedef void* MUstream;

#define DPA4C_MU_DEV_ATTR_MULTIPROCESSOR_COUNT  16

typedef MUresult (*pfn_muCtxGetCurrent)(MUcontext* pctx);
typedef MUresult (*pfn_muCtxGetDevice)(MUdevice* dev);
typedef MUresult (*pfn_muDeviceGetAttribute)(int* pi, int attrib, MUdevice dev);
typedef MUresult (*pfn_muModuleLoadData)(MUmodule* module, const void* image);
typedef MUresult (*pfn_muModuleLoad)(MUmodule* module, const char* fname);
typedef MUresult (*pfn_muModuleGetFunction)(MUfunction* hfunc, MUmodule hmod, const char* name);
typedef MUresult (*pfn_muLaunchKernel)(
    MUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    MUstream hStream,
    void** kernelParams,
    void** extra
);

enum {
    TR_K00_INIT_CACHE          = 0,
    TR_F1_FWD_BWD1             = 1,
    TR_F1_SN6_FWD_BWD1         = 2,
    TR_F2_EDGE_FORCE_LOSS      = 3,
    TR_F3A_JVP_RO_FIT_BWD2     = 4,
    TR_F3A_SN6_JVP_RO_FIT_BWD2 = 5,
    TR_F3B_EDGE_BWD2           = 6,
    TR_F3_FULL_JVP_BWD2        = 7,
    TR_F4_WGRAD_REDUCE         = 8,
    TR_F4B_PAIR_FINISH         = 9,
    TR_F5_ADAM_AND_CACHE       = 10,
    TR_EVAL_METRICS            = 11,
    TR_V5_F1_EDGE_768          = 12,
    TR_V5_F1_EDGE_384          = 13,
    TR_V5_F1_EDGE_192          = 14,
    TR_V5_F2_EDGE_1A           = 15,
    TR_V5_F3A_EDGE_768         = 16,
    TR_V5_F3A_EDGE_384         = 17,
    TR_V5_F3A_EDGE_192         = 18,
    TR_V5_F3B4_MIX_ATOM        = 19,
    TR_V5_F4_RAD_PF_ATOM       = 20,
    TR_V5_F45_PB               = 21,
    TR_V5_PB_SYNC              = 22,
    TR_V5_F45_BAR              = 23,
    TR_V5_F123A_SMALL          = 24,
    TR_V5_F3B45_SMALL          = 25,
    TR_V5_F1_W1                = 26,
    TR_V5_F3A_W1               = 27,
    TR_V5_F1_B2                = 28,
    TR_V5_F3A_B2               = 29,
    TR_V5_F1_B4                = 30,
    TR_V5_F3A_B4               = 31,
    TR_V5_F3B4_MIX_ATOM_128    = 32,
    TR_V5_F45_PB_SPLIT         = 33,
    TR_V5_PF_CACHE_DST         = 34
};

static const char* const kTrainKernelNames[DPA4C_TRAIN_KFN_COUNT] = {
    "dpa4c_v3_k00_init_cache",
    "dpa4c_v3_f1_fwd_bwd1",
    "dpa4c_v3_f1_sn6_fwd_bwd1",
    "dpa4c_v3_f2_edge_force_loss",
    "dpa4c_v3_f3a_jvp_ro_fit_bwd2",
    "dpa4c_v3_f3a_sn6_jvp_ro_fit_bwd2",
    "dpa4c_v3_f3b_edge_bwd2",
    "dpa4c_v3_f3_full_jvp_bwd2",
    "dpa4c_v3_f4_wgrad_reduce",
    "dpa4c_v3_f4b_pair_finish",
    "dpa4c_v3_f5_adam_and_cache",
    "dpa4c_v3_eval_metrics",
    "dpa4c_v5_f1_edge_768",
    "dpa4c_v5_f1_edge_384",
    "dpa4c_v5_f1_edge_192",
    "dpa4c_v5_f2_edge_1a",
    "dpa4c_v5_f3a_edge_768",
    "dpa4c_v5_f3a_edge_384",
    "dpa4c_v5_f3a_edge_192",
    "dpa4c_v5_f3b4_mix_atom",
    "dpa4c_v5_f4_rad_pf_atom",
    "dpa4c_v5_f45_pb",
    "dpa4c_v5_pb_sync",
    "dpa4c_v5_f45_bar",
    "dpa4c_v5_f123a_small",
    "dpa4c_v5_f3b45_small",
    "dpa4c_v5_f1_w1",
    "dpa4c_v5_f3a_w1",
    "dpa4c_v5_f1_b2",
    "dpa4c_v5_f3a_b2",
    "dpa4c_v5_f1_b4",
    "dpa4c_v5_f3a_b4",
    "dpa4c_v5_f3b4_mix_atom_128",
    "dpa4c_v5_f45_pb_split",
    "dpa4c_v5_pf_cache_dst"
};

static const unsigned int kTrainMaxBlock[DPA4C_TRAIN_KFN_COUNT] = {
    128u,
    (unsigned int)DPA4C_V3_F1_BLOCK_THREADS,
    (unsigned int)DPA4C_V3_F1_SN6_BLOCK_THREADS,
    128u,
    (unsigned int)DPA4C_V3_F3A_BLOCK_THREADS,
    (unsigned int)DPA4C_V3_F3A_SN6_BLOCK_THREADS,
    (unsigned int)DPA4C_V3_F3B_BLOCK_THREADS,
    (unsigned int)DPA4C_V3_F3_FULL_BLOCK_THREADS,
    (unsigned int)DPA4C_V3_F4_BLOCK_THREADS,
    128u,
    (unsigned int)DPA4C_V3_F5_BLOCK_THREADS,
    (unsigned int)DPA4C_V3_EVAL_METRICS_THREADS,
    (unsigned int)DPA4C_V5_F1_EDGE_768_THREADS,
    (unsigned int)DPA4C_V5_F1_EDGE_384_THREADS,
    (unsigned int)DPA4C_V5_F1_EDGE_192_THREADS,
    (unsigned int)DPA4C_V5_F2_EDGE_1A_THREADS,
    (unsigned int)DPA4C_V5_F3A_EDGE_768_THREADS,
    (unsigned int)DPA4C_V5_F3A_EDGE_384_THREADS,
    (unsigned int)DPA4C_V5_F3A_EDGE_192_THREADS,
    (unsigned int)DPA4C_V5_F3B4_BLOCK_THREADS,
    (unsigned int)DPA4C_V5_F4_RADPF_THREADS,
    (unsigned int)DPA4C_V5_F45_PB_THREADS,
    (unsigned int)DPA4C_V5_PB_SYNC_THREADS,
    (unsigned int)DPA4C_V5_F45_BAR_THREADS,
    (unsigned int)DPA4C_V5_F123A_SMALL_THREADS,
    (unsigned int)DPA4C_V5_F3B45_SMALL_THREADS,
    (unsigned int)DPA4C_V5_F1_W1_THREADS,
    (unsigned int)DPA4C_V5_F3A_W1_THREADS,
    (unsigned int)DPA4C_V5_F1_B2_THREADS,
    (unsigned int)DPA4C_V5_F3A_B2_THREADS,
    (unsigned int)DPA4C_V5_F1_B4_THREADS,
    (unsigned int)DPA4C_V5_F3A_B4_THREADS,
    (unsigned int)DPA4C_V5_F3B4_128_THREADS,
    (unsigned int)DPA4C_V5_F45_PB_SPLIT_THREADS,
    (unsigned int)DPA4C_V5_PF_CACHE_DST_THREADS
};

#define MAX_CTX_SLOTS 16
#define MAX_PATH_LEN  1024
#define MAX_ERR_LEN   512

typedef struct {
    MUcontext ctx;
    MUmodule mod;
    MUfunction fns[DPA4C_TRAIN_KFN_COUNT];
    int mp_count;
} TrainCtxSlot;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static pfn_muCtxGetCurrent g_muCtxGetCurrent = NULL;
static pfn_muCtxGetDevice g_muCtxGetDevice = NULL;
static pfn_muDeviceGetAttribute g_muDeviceGetAttribute = NULL;
static pfn_muModuleLoadData g_muModuleLoadData = NULL;
static pfn_muModuleLoad g_muModuleLoad = NULL;
static pfn_muModuleGetFunction g_muModuleGetFunction = NULL;
static pfn_muLaunchKernel g_muLaunchKernel = NULL;

static unsigned char* g_mubin_bytes = NULL;
static char g_mubin_path[MAX_PATH_LEN] = {0};

static TrainCtxSlot g_slots[MAX_CTX_SLOTS];
static int g_num_slots = 0;

static _Thread_local char g_last_err[MAX_ERR_LEN] = {0};

static void set_err(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_err, sizeof(g_last_err), fmt, ap);
    va_end(ap);
    g_last_err[sizeof(g_last_err) - 1] = '\0';
}

static int bind_driver_from_handle(void* handle) {
    pfn_muCtxGetCurrent fn_ctx = NULL;
    pfn_muCtxGetDevice fn_dev = NULL;
    pfn_muDeviceGetAttribute fn_attr = NULL;
    pfn_muModuleLoadData fn_load_data = NULL;
    pfn_muModuleLoad fn_load = NULL;
    pfn_muModuleGetFunction fn_get_fn = NULL;
    pfn_muLaunchKernel fn_launch = NULL;

    void* sym_ctx = dlsym(handle, "muCtxGetCurrent");
    void* sym_dev = dlsym(handle, "muCtxGetDevice");
    void* sym_attr = dlsym(handle, "muDeviceGetAttribute");
    void* sym_load_data = dlsym(handle, "muModuleLoadData");
    void* sym_load = dlsym(handle, "muModuleLoad");
    void* sym_get_fn = dlsym(handle, "muModuleGetFunction");
    void* sym_launch = dlsym(handle, "muLaunchKernel");

    memcpy(&fn_ctx, &sym_ctx, sizeof(fn_ctx));
    memcpy(&fn_dev, &sym_dev, sizeof(fn_dev));
    memcpy(&fn_attr, &sym_attr, sizeof(fn_attr));
    memcpy(&fn_load_data, &sym_load_data, sizeof(fn_load_data));
    memcpy(&fn_load, &sym_load, sizeof(fn_load));
    memcpy(&fn_get_fn, &sym_get_fn, sizeof(fn_get_fn));
    memcpy(&fn_launch, &sym_launch, sizeof(fn_launch));

    if (!fn_ctx || (!fn_load_data && !fn_load) || !fn_get_fn || !fn_launch) {
        return 0;
    }
    g_muCtxGetCurrent = fn_ctx;
    g_muCtxGetDevice = fn_dev;
    g_muDeviceGetAttribute = fn_attr;
    g_muModuleLoadData = fn_load_data;
    g_muModuleLoad = fn_load;
    g_muModuleGetFunction = fn_get_fn;
    g_muLaunchKernel = fn_launch;
    return 1;
}

static int resolve_libmusa_locked(const char* libmusa_hint) {
    if (g_muLaunchKernel != NULL) {
        return 0;
    }
    if (bind_driver_from_handle(RTLD_DEFAULT)) {
        return 0;
    }

    char env_triton_buf[MAX_PATH_LEN];
    char env_home_buf[MAX_PATH_LEN];
    const char* candidates[12];
    int n_cand = 0;

    if (libmusa_hint != NULL && libmusa_hint[0] != '\0') {
        candidates[n_cand++] = libmusa_hint;
    }
    const char* triton_lib = getenv("TRITON_LIBMUSA_PATH");
    if (triton_lib != NULL && triton_lib[0] != '\0' && strlen(triton_lib) + 16 < sizeof(env_triton_buf)) {
        int n = snprintf(env_triton_buf, sizeof(env_triton_buf), "%s/libmusa.so", triton_lib);
        if (n > 0 && (size_t)n < sizeof(env_triton_buf)) {
            candidates[n_cand++] = env_triton_buf;
        }
    }
    const char* musa_home = getenv("MUSA_HOME");
    if (musa_home != NULL && musa_home[0] != '\0' && strlen(musa_home) + 20 < sizeof(env_home_buf)) {
        int n = snprintf(env_home_buf, sizeof(env_home_buf), "%s/lib/libmusa.so", musa_home);
        if (n > 0 && (size_t)n < sizeof(env_home_buf)) {
            candidates[n_cand++] = env_home_buf;
        }
    }
    candidates[n_cand++] = "libmusa.so";
    candidates[n_cand++] = "libmusa.so.1";
    candidates[n_cand++] = "/usr/local/musa/lib/libmusa.so";
    candidates[n_cand++] = "/opt/dpa-fast/triton-musa-home/lib/libmusa.so";
    candidates[n_cand++] = "/usr/lib/x86_64-linux-gnu/libmusa.so";
    candidates[n_cand++] = "/usr/lib/x86_64-linux-gnu/libmusa.so.1";
    candidates[n_cand++] = "/usr/lib64/libmusa.so";

    for (int i = 0; i < n_cand; ++i) {
        void* h = dlopen(candidates[i], RTLD_LAZY | RTLD_LOCAL);
        if (h != NULL) {
            if (bind_driver_from_handle(h)) {
                return 0;
            }
            dlclose(h);
        }
    }
    const char* dle = dlerror();
    set_err("Failed to resolve MUSA Driver API symbols from libmusa.so (dlerror=%s)", dle ? dle : "none");
    return -2001;
}

static int ensure_ctx_slot(TrainCtxSlot** out_slot) {
    if (g_muCtxGetCurrent == NULL || g_mubin_bytes == NULL) {
        set_err("dpa4c_train_init must be called before launching kernels");
        return -2002;
    }

    MUcontext cur_ctx = NULL;
    MUresult rc = g_muCtxGetCurrent(&cur_ctx);
    if (rc != 0 || cur_ctx == NULL) {
        set_err("muCtxGetCurrent failed (rc=%d, ctx=%p)", rc, cur_ctx);
        return (rc != 0) ? rc : -2003;
    }

    int n_cached = __atomic_load_n(&g_num_slots, __ATOMIC_ACQUIRE);
    for (int s = 0; s < n_cached; ++s) {
        if (g_slots[s].ctx == cur_ctx) {
            *out_slot = &g_slots[s];
            return 0;
        }
    }

    pthread_mutex_lock(&g_lock);
    for (int s = 0; s < g_num_slots; ++s) {
        if (g_slots[s].ctx == cur_ctx) {
            *out_slot = &g_slots[s];
            pthread_mutex_unlock(&g_lock);
            return 0;
        }
    }
    if (g_num_slots >= MAX_CTX_SLOTS) {
        set_err("Exceeded MAX_CTX_SLOTS (%d) MUSA contexts", MAX_CTX_SLOTS);
        pthread_mutex_unlock(&g_lock);
        return -2004;
    }

    MUmodule mod = NULL;
    rc = -1;
    if (g_muModuleLoadData != NULL) {
        rc = g_muModuleLoadData(&mod, g_mubin_bytes);
    }
    if ((rc != 0 || mod == NULL) && g_muModuleLoad != NULL && g_mubin_path[0] != '\0') {
        MUresult rc2 = g_muModuleLoad(&mod, g_mubin_path);
        if (rc2 == 0 && mod != NULL) {
            rc = 0;
        }
    }
    if (rc != 0 || mod == NULL) {
        set_err("muModuleLoadData failed for %.256s (rc=%d)", g_mubin_path, rc);
        pthread_mutex_unlock(&g_lock);
        return (rc != 0) ? rc : -2005;
    }

    int idx = g_num_slots;
    g_slots[idx].ctx = cur_ctx;
    g_slots[idx].mod = mod;
    for (int k = 0; k < DPA4C_TRAIN_KFN_COUNT; ++k) {
        MUfunction fn = NULL;
        rc = g_muModuleGetFunction(&fn, mod, kTrainKernelNames[k]);
        if (rc != 0 || fn == NULL) {
            set_err("muModuleGetFunction('%s') failed (rc=%d)", kTrainKernelNames[k], rc);
            pthread_mutex_unlock(&g_lock);
            return (rc != 0) ? rc : -2006;
        }
        g_slots[idx].fns[k] = fn;
    }

    g_slots[idx].mp_count = 0;
    if (g_muCtxGetDevice != NULL && g_muDeviceGetAttribute != NULL) {
        MUdevice dev = 0;
        int mp_cnt = 0;
        if (g_muCtxGetDevice(&dev) == 0
            && g_muDeviceGetAttribute(&mp_cnt, DPA4C_MU_DEV_ATTR_MULTIPROCESSOR_COUNT, dev) == 0
            && mp_cnt > 0) {
            g_slots[idx].mp_count = mp_cnt;
        }
    }

    __atomic_store_n(&g_num_slots, idx + 1, __ATOMIC_RELEASE);
    *out_slot = &g_slots[idx];
    pthread_mutex_unlock(&g_lock);
    return 0;
}

static inline int launch_one(
    TrainCtxSlot* slot, int kfn, unsigned int gx, unsigned int bx,
    MUstream stream, void** args
) {
    MUresult rc = g_muLaunchKernel(
        slot->fns[kfn], gx, 1u, 1u, bx, 1u, 1u, 0u, stream, args, NULL
    );
    if (rc != 0) {
        set_err("muLaunchKernel(%s, gx=%u, bx=%u) failed (rc=%d)", kTrainKernelNames[kfn], gx, bx, rc);
    }
    return rc;
}

/* ---------------------------------------------------------------------------
 * Public C ABI Lifecycle Functions
 * --------------------------------------------------------------------------- */

int dpa4c_train_abi_version(void) {
    return DPA4C_TRAIN_ABI_VERSION;
}

const char* dpa4c_train_last_error(void) {
    return g_last_err;
}

int dpa4c_train_init(const char* mubin_path, const char* libmusa_hint) {
    if (mubin_path == NULL || mubin_path[0] == '\0') {
        set_err("mubin_path is empty");
        return -2010;
    }
    if (strlen(mubin_path) >= sizeof(g_mubin_path)) {
        set_err("mubin_path exceeds %zu bytes", sizeof(g_mubin_path));
        return -2011;
    }

    pthread_mutex_lock(&g_lock);
    int rc = resolve_libmusa_locked(libmusa_hint);
    if (rc != 0) {
        pthread_mutex_unlock(&g_lock);
        return rc;
    }

    if (g_mubin_bytes != NULL && strcmp(g_mubin_path, mubin_path) == 0) {
        pthread_mutex_unlock(&g_lock);
        return 0;
    }
    if (g_mubin_bytes != NULL && g_num_slots > 0) {
        set_err("Cannot replace loaded training mubin while %d MUSA context(s) are active", g_num_slots);
        pthread_mutex_unlock(&g_lock);
        return -2018;
    }

    FILE* fp = fopen(mubin_path, "rb");
    if (fp == NULL) {
        set_err("Unable to open training mubin file: %s", mubin_path);
        pthread_mutex_unlock(&g_lock);
        return -2012;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        set_err("fseek failed on training mubin file: %s", mubin_path);
        pthread_mutex_unlock(&g_lock);
        return -2013;
    }
    long fsz = ftell(fp);
    if (fsz <= 64 || fsz > (64L * 1024L * 1024L)) {
        fclose(fp);
        set_err("Invalid training mubin size (%ld bytes): %s", fsz, mubin_path);
        pthread_mutex_unlock(&g_lock);
        return -2014;
    }
    rewind(fp);

    unsigned char* buf = (unsigned char*)malloc((size_t)fsz);
    if (buf == NULL) {
        fclose(fp);
        set_err("malloc(%ld) failed reading training mubin", fsz);
        pthread_mutex_unlock(&g_lock);
        return -2015;
    }
    size_t nread = fread(buf, 1, (size_t)fsz, fp);
    fclose(fp);
    if (nread != (size_t)fsz) {
        free(buf);
        set_err("Short read (%zu / %ld) on training mubin: %s", nread, fsz, mubin_path);
        pthread_mutex_unlock(&g_lock);
        return -2016;
    }
    if (!(buf[0] == 0x7f && buf[1] == 'E' && buf[2] == 'L' && buf[3] == 'F')) {
        free(buf);
        set_err("Training mubin is not an ELF binary: %s", mubin_path);
        pthread_mutex_unlock(&g_lock);
        return -2017;
    }

    free(g_mubin_bytes);
    g_mubin_bytes = buf;
    strncpy(g_mubin_path, mubin_path, sizeof(g_mubin_path) - 1);
    g_mubin_path[sizeof(g_mubin_path) - 1] = '\0';
    __atomic_store_n(&g_num_slots, 0, __ATOMIC_RELEASE);
    g_last_err[0] = '\0';

    pthread_mutex_unlock(&g_lock);
    return 0;
}

int dpa4c_train_ensure_loaded(void) {
    TrainCtxSlot* slot = NULL;
    return ensure_ctx_slot(&slot);
}

/* ---------------------------------------------------------------------------
 * Public C ABI Hot Launchers (100% MUSAGraph-capturable)
 * --------------------------------------------------------------------------- */

int dpa4c_train_init_cache(
    const uint64_t* desc,
    int B,
    int T,
    int mode,
    void* raw_stream
) {
    if (desc == NULL) {
        set_err("dpa4c_train_init_cache: desc pointer is NULL");
        return -2019;
    }
    if (B <= 0 || T <= 0 || T > DPA4C_TRAIN_MAX_T_ACT) {
        set_err("Invalid dpa4c_train_init_cache dims: B=%d T=%d", B, T);
        return -2027;
    }
    TrainCtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;

    int dummy_i = 0;
    const unsigned int g_init = (unsigned int)(52 + T * T);
    void* args[7] = {
        (void*)&desc, (void*)&dummy_i, (void*)&dummy_i, (void*)&dummy_i,
        (void*)&B, (void*)&T, (void*)&mode
    };
    return launch_one(slot, TR_K00_INIT_CACHE, g_init, 128u, (MUstream)raw_stream, args);
}

static int validate_split_mode(int mode, int is_fused_f3, int* out_split) {
    const int raw_split = (mode & TR_MODE_K11_SPLIT_MASK) >> TR_MODE_K11_SPLIT_SHIFT;
    const int k11_split = (raw_split == 0) ? 1 : raw_split;
    if (!(k11_split == 1 || k11_split == 2 || k11_split == 4)) {
        set_err("Invalid k11_split=%d encoded in mode=0x%x (expected 1, 2, or 4)", k11_split, mode);
        return -2030;
    }
    if (is_fused_f3 && k11_split != 1) {
        set_err("TR_MODE_FUSE_F3 / F3_full requires k11_split==1 (got %d)", k11_split);
        return -2031;
    }
    *out_split = k11_split;
    return 0;
}

int dpa4c_train_step(
    const uint64_t* desc,
    int N,
    int nat,
    int emax,
    int B,
    int T,
    int n_params,
    int mode,
    int steps,
    int fit_warps_override,
    void* raw_stream
) {
    (void)fit_warps_override;
    if (desc == NULL) {
        set_err("dpa4c_train_step: desc pointer is NULL");
        return -2019;
    }
    if (N <= 0 || nat <= 0 || emax <= 0 || emax > 2147483519 || B <= 0 || T <= 0 || T > DPA4C_TRAIN_MAX_T_ACT || n_params <= 0 || steps <= 0) {
        set_err("Invalid dpa4c_train_step dims: N=%d nat=%d emax=%d B=%d T=%d n_params=%d steps=%d",
                N, nat, emax, B, T, n_params, steps);
        return -2020;
    }
    if ((int64_t)B * (int64_t)nat != (int64_t)N) {
        set_err("dpa4c_train_step requires N == B * nat (N=%d, B=%d, nat=%d)", N, B, nat);
        return -2023;
    }
    if ((mode & TR_MODE_EVAL_ONLY) != 0) {
        set_err("dpa4c_train_step rejects TR_MODE_EVAL_ONLY; use dpa4c_train_eval_ef instead");
        return -2024;
    }
    const int prof_mode = (mode & TR_MODE_V5_PROF_MASK) >> TR_MODE_V5_PROF_SHIFT;
    if (prof_mode != TR_V5_PROF_NONE) {
        set_err("dpa4c_train_step rejects diagnostic TR_MODE_V5_PROF_MASK=%d (use launch_single)", prof_mode);
        return -2067;
    }

    TrainCtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;

    MUstream stream = (MUstream)raw_stream;
    const int run_adam = (mode & TR_MODE_RUN_ADAM) != 0;
    const int use_v5   = (mode & TR_MODE_V5_ENABLE) != 0;

    void* args[7] = {
        (void*)&desc, (void*)&N, (void*)&nat, (void*)&emax,
        (void*)&B, (void*)&T, (void*)&mode
    };

    if (use_v5) {
        if (T > 4) {
            set_err("dpa4c_train_step (:v5.3) requires T <= 4 (got T=%d)", T);
            return -2054;
        }
        if (B > DPA4C_V5_MAX_BATCH) {
            set_err("dpa4c_train_step (:v5.3) requires B <= %d (got B=%d)", DPA4C_V5_MAX_BATCH, B);
            return -2059;
        }
        if ((mode & TR_MODE_FUSE_F3) != 0) {
            set_err("dpa4c_train_step (:v5.3) rejects TR_MODE_FUSE_F3 (mode=0x%x)", mode);
            return -2055;
        }
        if ((int64_t)N + (int64_t)B > 2147483647LL) {
            set_err("dpa4c_train_step (:v5.3) grid overflow: N=%d B=%d", N, B);
            return -2032;
        }

        const int pb_dual       = (mode & TR_MODE_V5_PB_DUAL) != 0;
        const int pb_split      = (mode & TR_MODE_V5_PB_SPLIT) != 0;
        const int f45_bar       = (mode & TR_MODE_V5_F45_BAR) != 0;
        const int small_fuse    = (mode & TR_MODE_V5_SMALL_FUSE) != 0;
        const int blk_192       = (mode & TR_MODE_V5_BLK_192) != 0;
        const int blk_768       = (mode & TR_MODE_V5_BLK_768) != 0;
        const int skip_inact_te = (mode & TR_MODE_V5_SKIP_INACT_TE) != 0;
        const int fit_arch      = (mode & TR_MODE_V5_FIT_MASK) >> TR_MODE_V5_FIT_SHIFT;
        const int f3b4_128      = (mode & TR_MODE_V5_F3B4_128) != 0;

        if ((pb_dual + f45_bar + small_fuse) > 1) {
            set_err("dpa4c_train_step (:v5.5) PB_DUAL / F45_BAR / SMALL_FUSE are mutually exclusive (mode=0x%x)", mode);
            return -2060;
        }
        if (pb_split && !pb_dual) {
            set_err("dpa4c_train_step (:v5.5) TR_MODE_V5_PB_SPLIT requires TR_MODE_V5_PB_DUAL (mode=0x%x)", mode);
            return -2069;
        }
        if (blk_192 && blk_768) {
            set_err("dpa4c_train_step (:v5.4) BLK_192 and BLK_768 are mutually exclusive (mode=0x%x)", mode);
            return -2061;
        }
        if (fit_arch != TR_V5_FIT_PIPE && (blk_192 || blk_768)) {
            set_err("dpa4c_train_step (:v5.4) FIT_ARCH=%d requires 384T (cannot combine with BLK_192/BLK_768)", fit_arch);
            return -2068;
        }

        /* Path A: Opt-in guarded Small-N (N <= 16) 2-launch F123a_small + F3b45_small */
        if (small_fuse) {
            if (fit_arch != TR_V5_FIT_PIPE || f3b4_128) {
                set_err("dpa4c_train_step (:v5.4 SMALL_FUSE) rejects FIT_ARCH/F3B4_128 overrides (mode=0x%x)", mode);
                return -2068;
            }
            int k11_split = 1;
            int vrc = validate_split_mode(mode, 1, &k11_split);
            if (vrc != 0) return vrc;
            if (N > DPA4C_V5_SMALL_MAX_N) {
                set_err("dpa4c_train_step (:v5.4 SMALL_FUSE) requires N <= %d (got N=%d)", DPA4C_V5_SMALL_MAX_N, N);
                return -2062;
            }
            const unsigned int g_f3b45 = (unsigned int)(DPA4C_V5_FIT_RO_CTAS + N);
            if (slot->mp_count <= 0 || N > slot->mp_count || (int)g_f3b45 > slot->mp_count) {
                set_err("dpa4c_train_step (:v5.4 SMALL_FUSE) requires known mp_count>0 and max(N=%d, %u) <= mp_count (%d)",
                        N, g_f3b45, slot->mp_count);
                return -2063;
            }
            for (int s = 0; s < steps; ++s) {
                if ((rc = launch_one(slot, TR_V5_F123A_SMALL, (unsigned int)N, (unsigned int)DPA4C_V5_F123A_SMALL_THREADS, stream, args)) != 0) return rc;
                if ((rc = launch_one(slot, TR_V5_F3B45_SMALL, g_f3b45,         (unsigned int)DPA4C_V5_F3B45_SMALL_THREADS, stream, args)) != 0) return rc;
            }
            return 0;
        }

        int k11_split = 1;
        int vrc = validate_split_mode(mode, 0, &k11_split);
        if (vrc != 0) return vrc;
        const int64_t g_mix_i64 = (int64_t)DPA4C_V5_FIT_RO_CTAS + (int64_t)N * (int64_t)k11_split;
        if (g_mix_i64 > 2147483583LL) {
            set_err("dpa4c_train_step (:v5.4) mix_atom grid overflow: N=%d k11_split=%d", N, k11_split);
            return -2032;
        }

        unsigned int g_f1 = (unsigned int)N;
        int f1_kfn = TR_V5_F1_EDGE_384;
        unsigned int f1_bx = (unsigned int)DPA4C_V5_F1_EDGE_384_THREADS;
        int f3a_kfn = TR_V5_F3A_EDGE_384;
        unsigned int f3a_bx = (unsigned int)DPA4C_V5_F3A_EDGE_384_THREADS;
        if (fit_arch == TR_V5_FIT_W1) {
            f1_kfn  = TR_V5_F1_W1;  f1_bx  = (unsigned int)DPA4C_V5_F1_W1_THREADS;
            f3a_kfn = TR_V5_F3A_W1; f3a_bx = (unsigned int)DPA4C_V5_F3A_W1_THREADS;
        } else if (fit_arch == TR_V5_FIT_B2) {
            g_f1    = (unsigned int)((N + 1) / 2);
            f1_kfn  = TR_V5_F1_B2;  f1_bx  = (unsigned int)DPA4C_V5_F1_B2_THREADS;
            f3a_kfn = TR_V5_F3A_B2; f3a_bx = (unsigned int)DPA4C_V5_F3A_B2_THREADS;
        } else if (fit_arch == TR_V5_FIT_B4) {
            g_f1    = (unsigned int)((N + 3) / 4);
            f1_kfn  = TR_V5_F1_B4;  f1_bx  = (unsigned int)DPA4C_V5_F1_B4_THREADS;
            f3a_kfn = TR_V5_F3A_B4; f3a_bx = (unsigned int)DPA4C_V5_F3A_B4_THREADS;
        } else if (blk_768) {
            f1_kfn  = TR_V5_F1_EDGE_768;  f1_bx  = (unsigned int)DPA4C_V5_F1_EDGE_768_THREADS;
            f3a_kfn = TR_V5_F3A_EDGE_768; f3a_bx = (unsigned int)DPA4C_V5_F3A_EDGE_768_THREADS;
        } else if (blk_192) {
            f1_kfn  = TR_V5_F1_EDGE_192;  f1_bx  = (unsigned int)DPA4C_V5_F1_EDGE_192_THREADS;
            f3a_kfn = TR_V5_F3A_EDGE_192; f3a_bx = (unsigned int)DPA4C_V5_F3A_EDGE_192_THREADS;
        }
        const unsigned int g_f2       = (unsigned int)(N + B);
        const unsigned int g_mix_atom = (unsigned int)g_mix_i64;
        const int f3b4_kfn            = f3b4_128 ? TR_V5_F3B4_MIX_ATOM_128 : TR_V5_F3B4_MIX_ATOM;
        const unsigned int f3b4_bx    = f3b4_128 ? (unsigned int)DPA4C_V5_F3B4_128_THREADS : (unsigned int)DPA4C_V5_F3B4_BLOCK_THREADS;

        /* Path B: Primary ZERO-BARRIER provisional dual-bank F45_pb_split (+ PF_CACHE_DST) or legacy mono F45_pb */
        if (pb_dual) {
            if (pb_split) {
                const unsigned int g_f45_sp = (unsigned int)(skip_inact_te ? (DPA4C_V5_F45_PB_SPLIT_GRID_CTAS - 1) : DPA4C_V5_F45_PB_SPLIT_GRID_CTAS);
                const unsigned int g_pfc    = (unsigned int)(T * T);
                for (int s = 0; s < steps; ++s) {
                    if ((rc = launch_one(slot, f1_kfn,             g_f1,       f1_bx,   stream, args)) != 0) return rc;
                    if ((rc = launch_one(slot, TR_V5_F2_EDGE_1A,   g_f2,       (unsigned int)DPA4C_V5_F2_EDGE_1A_THREADS, stream, args)) != 0) return rc;
                    if ((rc = launch_one(slot, f3a_kfn,            g_f1,       f3a_bx,  stream, args)) != 0) return rc;
                    if ((rc = launch_one(slot, f3b4_kfn,           g_mix_atom, f3b4_bx, stream, args)) != 0) return rc;
                    if ((rc = launch_one(slot, TR_V5_F45_PB_SPLIT, g_f45_sp,   (unsigned int)DPA4C_V5_F45_PB_SPLIT_THREADS, stream, args)) != 0) return rc;
                    if (run_adam) {
                        if ((rc = launch_one(slot, TR_V5_PF_CACHE_DST, g_pfc,  (unsigned int)DPA4C_V5_PF_CACHE_DST_THREADS, stream, args)) != 0) return rc;
                    }
                }
            } else {
                const unsigned int g_f45_pb = (unsigned int)(skip_inact_te ? (DPA4C_V5_F45_PB_GRID_CTAS - 1) : DPA4C_V5_F45_PB_GRID_CTAS);
                for (int s = 0; s < steps; ++s) {
                    if ((rc = launch_one(slot, f1_kfn,           g_f1,       f1_bx,   stream, args)) != 0) return rc;
                    if ((rc = launch_one(slot, TR_V5_F2_EDGE_1A, g_f2,       (unsigned int)DPA4C_V5_F2_EDGE_1A_THREADS, stream, args)) != 0) return rc;
                    if ((rc = launch_one(slot, f3a_kfn,          g_f1,       f3a_bx,  stream, args)) != 0) return rc;
                    if ((rc = launch_one(slot, f3b4_kfn,         g_mix_atom, f3b4_bx, stream, args)) != 0) return rc;
                    if ((rc = launch_one(slot, TR_V5_F45_PB,     g_f45_pb,   (unsigned int)DPA4C_V5_F45_PB_THREADS, stream, args)) != 0) return rc;
                }
            }
            if (run_adam) {
                if ((rc = launch_one(slot, TR_V5_PB_SYNC, 1u, (unsigned int)DPA4C_V5_PB_SYNC_THREADS, stream, args)) != 0) return rc;
            }
            return 0;
        }

        /* Path C: Opt-in guarded release-acquire 5-launch F45_bar */
        if (f45_bar) {
            const unsigned int g_f45_bar = (unsigned int)(skip_inact_te ? (DPA4C_V5_F45_BAR_GRID_CTAS - 1) : DPA4C_V5_F45_BAR_GRID_CTAS);
            if (slot->mp_count <= 0 || (int)g_f45_bar > slot->mp_count) {
                set_err("dpa4c_train_step (:v5.4 F45_BAR) requires known mp_count>0 and %u CTAs <= mp_count (%d)",
                        g_f45_bar, slot->mp_count);
                return -2063;
            }
            for (int s = 0; s < steps; ++s) {
                if ((rc = launch_one(slot, f1_kfn,           g_f1,       f1_bx,   stream, args)) != 0) return rc;
                if ((rc = launch_one(slot, TR_V5_F2_EDGE_1A, g_f2,       (unsigned int)DPA4C_V5_F2_EDGE_1A_THREADS, stream, args)) != 0) return rc;
                if ((rc = launch_one(slot, f3a_kfn,          g_f1,       f3a_bx,  stream, args)) != 0) return rc;
                if ((rc = launch_one(slot, f3b4_kfn,         g_mix_atom, f3b4_bx, stream, args)) != 0) return rc;
                if ((rc = launch_one(slot, TR_V5_F45_BAR,    g_f45_bar,  (unsigned int)DPA4C_V5_F45_BAR_THREADS, stream, args)) != 0) return rc;
            }
            return 0;
        }

        /* Path D: Sequential 6-launch zero-barrier fallback (max_norm > 0 or DPA_TRAIN_V5_F45=seq) */
        const unsigned int g_f5_v5 = (unsigned int)(skip_inact_te ? (DPA4C_V3_F5_GRID_CTAS - 1) : DPA4C_V3_F5_GRID_CTAS);
        for (int s = 0; s < steps; ++s) {
            if ((rc = launch_one(slot, f1_kfn,               g_f1,       f1_bx,   stream, args)) != 0) return rc;
            if ((rc = launch_one(slot, TR_V5_F2_EDGE_1A,     g_f2,       (unsigned int)DPA4C_V5_F2_EDGE_1A_THREADS, stream, args)) != 0) return rc;
            if ((rc = launch_one(slot, f3a_kfn,              g_f1,       f3a_bx,  stream, args)) != 0) return rc;
            if ((rc = launch_one(slot, f3b4_kfn,             g_mix_atom, f3b4_bx, stream, args)) != 0) return rc;
            if ((rc = launch_one(slot, TR_V5_F4_RAD_PF_ATOM, (unsigned int)DPA4C_V5_RAD_PF_CTAS, (unsigned int)DPA4C_V5_F4_RADPF_THREADS, stream, args)) != 0) return rc;
            if (run_adam) {
                if ((rc = launch_one(slot, TR_F5_ADAM_AND_CACHE, g_f5_v5, (unsigned int)DPA4C_V3_F5_BLOCK_THREADS, stream, args)) != 0) return rc;
            }
        }
        return 0;
    }

    /* Legacy :v4 path (exact fallback for T > 4, ungrouped pools, and A/B race) */
    if ((mode & TR_MODE_V5_PB_SPLIT) != 0) {
        set_err("dpa4c_train_step (:v4) rejects TR_MODE_V5_PB_SPLIT (mode=0x%x)", mode);
        return -2069;
    }
    const int fuse_f3 = (mode & TR_MODE_FUSE_F3) != 0;
    int k11_split = 1;
    int vrc = validate_split_mode(mode, fuse_f3, &k11_split);
    if (vrc != 0) return vrc;
    if ((int64_t)N * (int64_t)k11_split > 2147483583LL || (int64_t)N + (int64_t)B > 2147483647LL) {
        set_err("dpa4c_train_step grid overflow: N=%d B=%d k11_split=%d", N, B, k11_split);
        return -2032;
    }

    const int P = T * T;
    const unsigned int g_n     = (unsigned int)N;
    const unsigned int g_f3b   = (unsigned int)((int64_t)N * (int64_t)k11_split);
    const unsigned int g_floss = (unsigned int)(N + B);
    const unsigned int g_f4    = (T <= 4) ? (unsigned int)DPA4C_V3_F4_COMPACT_STATS : (unsigned int)(DPA4C_V3_F4_BASE_FB_STATS + T + P);
    const unsigned int g_f4b   = (unsigned int)(18 + T);
    const unsigned int g_f5    = (unsigned int)DPA4C_V3_F5_GRID_CTAS;
    const int use_sn6          = (mode & TR_MODE_USE_SN6) != 0;
    const int f1_kfn           = use_sn6 ? TR_F1_SN6_FWD_BWD1 : TR_F1_FWD_BWD1;
    const unsigned int f1_bx   = use_sn6 ? (unsigned int)DPA4C_V3_F1_SN6_BLOCK_THREADS : (unsigned int)DPA4C_V3_F1_BLOCK_THREADS;
    const int f3a_kfn          = use_sn6 ? TR_F3A_SN6_JVP_RO_FIT_BWD2 : TR_F3A_JVP_RO_FIT_BWD2;
    const unsigned int f3a_bx  = use_sn6 ? (unsigned int)DPA4C_V3_F3A_SN6_BLOCK_THREADS : (unsigned int)DPA4C_V3_F3A_BLOCK_THREADS;

    for (int s = 0; s < steps; ++s) {
        if ((rc = launch_one(slot, f1_kfn,                g_n,     f1_bx, stream, args)) != 0) return rc;
        if ((rc = launch_one(slot, TR_F2_EDGE_FORCE_LOSS, g_floss, 128u,  stream, args)) != 0) return rc;
        if (fuse_f3) {
            if ((rc = launch_one(slot, TR_F3_FULL_JVP_BWD2, g_n,   (unsigned int)DPA4C_V3_F3_FULL_BLOCK_THREADS, stream, args)) != 0) return rc;
        } else {
            if ((rc = launch_one(slot, f3a_kfn,             g_n,   f3a_bx, stream, args)) != 0) return rc;
            if ((rc = launch_one(slot, TR_F3B_EDGE_BWD2,    g_f3b, (unsigned int)DPA4C_V3_F3B_BLOCK_THREADS, stream, args)) != 0) return rc;
        }
        if ((rc = launch_one(slot, TR_F4_WGRAD_REDUCE, g_f4, (unsigned int)DPA4C_V3_F4_BLOCK_THREADS, stream, args)) != 0) return rc;
        if (T > 4) {
            if ((rc = launch_one(slot, TR_F4B_PAIR_FINISH, g_f4b, 128u, stream, args)) != 0) return rc;
        }
        if (run_adam) {
            if ((rc = launch_one(slot, TR_F5_ADAM_AND_CACHE, g_f5, (unsigned int)DPA4C_V3_F5_BLOCK_THREADS, stream, args)) != 0) return rc;
        }
    }
    return 0;
}

int dpa4c_train_eval_ef_v2(
    const uint64_t* desc,
    int N,
    int nat,
    int emax,
    int B,
    int T,
    int skip_k00,
    int use_sn6,
    void* raw_stream
) {
    if (desc == NULL) {
        set_err("dpa4c_train_eval_ef: desc pointer is NULL");
        return -2019;
    }
    if (N <= 0 || nat <= 0 || emax <= 0 || emax > 2147483519 || B <= 0 || T <= 0 || T > DPA4C_TRAIN_MAX_T_ACT) {
        set_err("Invalid dpa4c_train_eval_ef dims: N=%d nat=%d emax=%d B=%d T=%d", N, nat, emax, B, T);
        return -2021;
    }
    if ((int64_t)B * (int64_t)nat != (int64_t)N) {
        set_err("dpa4c_train_eval_ef requires N == B * nat (N=%d, B=%d, nat=%d)", N, B, nat);
        return -2025;
    }

    TrainCtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;

    MUstream stream = (MUstream)raw_stream;
    int mode = TR_MODE_SAVE_FPRED
             | TR_MODE_EVAL_ONLY
             | (use_sn6 ? TR_MODE_USE_SN6 : 0)
             | (skip_k00 ? TR_MODE_EVAL_SKIP_K00 : 0);
    const unsigned int g_init = (unsigned int)(52 + T * T);
    const int f1_kfn          = use_sn6 ? TR_F1_SN6_FWD_BWD1 : TR_F1_FWD_BWD1;
    const unsigned int f1_bx  = use_sn6 ? (unsigned int)DPA4C_V3_F1_SN6_BLOCK_THREADS : (unsigned int)DPA4C_V3_F1_BLOCK_THREADS;

    void* args[7] = {
        (void*)&desc, (void*)&N, (void*)&nat, (void*)&emax,
        (void*)&B, (void*)&T, (void*)&mode
    };

    if (!skip_k00) {
        if ((rc = launch_one(slot, TR_K00_INIT_CACHE, g_init, 128u, stream, args)) != 0) return rc;
    }
    if ((rc = launch_one(slot, f1_kfn,                (unsigned int)N, f1_bx, stream, args)) != 0) return rc;
    if ((rc = launch_one(slot, TR_F2_EDGE_FORCE_LOSS, (unsigned int)N, 128u,  stream, args)) != 0) return rc;
    return 0;
}

int dpa4c_train_eval_ef_ex(
    const uint64_t* desc,
    int N,
    int nat,
    int emax,
    int B,
    int T,
    int skip_k00,
    void* raw_stream
) {
    return dpa4c_train_eval_ef_v2(desc, N, nat, emax, B, T, skip_k00, 1, raw_stream);
}

int dpa4c_train_eval_ef(
    const uint64_t* desc,
    int N,
    int nat,
    int emax,
    int B,
    int T,
    int fit_warps_override,
    void* raw_stream
) {
    (void)fit_warps_override;
    return dpa4c_train_eval_ef_ex(desc, N, nat, emax, B, T, 0, raw_stream);
}

int dpa4c_train_eval_metrics(
    const uint64_t* desc,
    int N,
    int nat,
    int emax,
    int B,
    int T,
    int skip_k00,
    int out_slot,
    int check_guard,
    int use_sn6,
    void* raw_stream
) {
    if (desc == NULL) {
        set_err("dpa4c_train_eval_metrics: desc pointer is NULL");
        return -2019;
    }
    if (N <= 0 || nat <= 0 || emax <= 0 || emax > 2147483519 || B <= 0 || T <= 0 || T > DPA4C_TRAIN_MAX_T_ACT) {
        set_err("Invalid dpa4c_train_eval_metrics dims: N=%d nat=%d emax=%d B=%d T=%d", N, nat, emax, B, T);
        return -2021;
    }
    if ((int64_t)B * (int64_t)nat != (int64_t)N) {
        set_err("dpa4c_train_eval_metrics requires N == B * nat (N=%d, B=%d, nat=%d)", N, B, nat);
        return -2025;
    }
    if (out_slot < 0 || out_slot >= DPA4C_TRAIN_EVAL_OUT_MAX_SLOTS) {
        set_err("dpa4c_train_eval_metrics out_slot=%d out of range [0, %d)", out_slot, DPA4C_TRAIN_EVAL_OUT_MAX_SLOTS);
        return -2042;
    }

    TrainCtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;

    MUstream stream = (MUstream)raw_stream;
    int mode = TR_MODE_SAVE_FPRED
             | TR_MODE_EVAL_ONLY
             | (skip_k00 ? TR_MODE_EVAL_SKIP_K00 : 0)
             | (use_sn6 ? TR_MODE_USE_SN6 : 0)
             | ((out_slot << TR_MODE_EVAL_SLOT_SHIFT) & TR_MODE_EVAL_SLOT_MASK)
             | (check_guard ? TR_MODE_EVAL_GUARD : 0);
    const unsigned int g_init = (unsigned int)(52 + T * T);
    const int f1_kfn          = use_sn6 ? TR_F1_SN6_FWD_BWD1 : TR_F1_FWD_BWD1;
    const unsigned int f1_bx  = use_sn6 ? (unsigned int)DPA4C_V3_F1_SN6_BLOCK_THREADS : (unsigned int)DPA4C_V3_F1_BLOCK_THREADS;

    void* args[7] = {
        (void*)&desc, (void*)&N, (void*)&nat, (void*)&emax,
        (void*)&B, (void*)&T, (void*)&mode
    };

    if (!skip_k00) {
        if ((rc = launch_one(slot, TR_K00_INIT_CACHE, g_init, 128u, stream, args)) != 0) return rc;
    }
    if ((rc = launch_one(slot, f1_kfn,                (unsigned int)N, f1_bx,                                       stream, args)) != 0) return rc;
    if ((rc = launch_one(slot, TR_F2_EDGE_FORCE_LOSS, (unsigned int)N, 128u,                                        stream, args)) != 0) return rc;
    if ((rc = launch_one(slot, TR_EVAL_METRICS,       1u,              (unsigned int)DPA4C_V3_EVAL_METRICS_THREADS, stream, args)) != 0) return rc;
    return 0;
}

int dpa4c_train_pb_sync(
    const uint64_t* desc,
    int T,
    void* raw_stream
) {
    if (desc == NULL) {
        set_err("dpa4c_train_pb_sync: desc pointer is NULL");
        return -2019;
    }
    if (T <= 0 || T > 4) {
        set_err("dpa4c_train_pb_sync requires 1 <= T <= 4 (got T=%d)", T);
        return -2054;
    }
    TrainCtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;

    int dummy_i = 0;
    int mode = TR_MODE_V5_ENABLE | TR_MODE_V5_PB_DUAL;
    void* args[7] = {
        (void*)&desc, (void*)&dummy_i, (void*)&dummy_i, (void*)&dummy_i,
        (void*)&dummy_i, (void*)&T, (void*)&mode
    };
    return launch_one(slot, TR_V5_PB_SYNC, 1u, (unsigned int)DPA4C_V5_PB_SYNC_THREADS, (MUstream)raw_stream, args);
}

int dpa4c_train_launch_single(
    int kfn_id,
    const uint64_t* desc,
    int N,
    int nat,
    int emax,
    int B,
    int T,
    int mode,
    unsigned int grid_x,
    unsigned int block_x,
    void* raw_stream
) {
    if (kfn_id < 0 || kfn_id >= DPA4C_TRAIN_KFN_COUNT) {
        set_err("Invalid kfn_id=%d (must be 0..%d)", kfn_id, DPA4C_TRAIN_KFN_COUNT - 1);
        return -2022;
    }
    if (desc == NULL || grid_x == 0u || block_x != kTrainMaxBlock[kfn_id]) {
        set_err("Invalid dpa4c_train_launch_single args: kfn=%d desc=%p grid_x=%u block_x=%u (required=%u)",
                kfn_id, (const void*)desc, grid_x, block_x, kTrainMaxBlock[kfn_id]);
        return -2026;
    }
    if (T <= 0 || T > DPA4C_TRAIN_MAX_T_ACT || B <= 0) {
        set_err("Invalid dpa4c_train_launch_single B/T dims: kfn=%d B=%d T=%d", kfn_id, B, T);
        return -2028;
    }
    if (kfn_id != TR_K00_INIT_CACHE
        && kfn_id != TR_F4B_PAIR_FINISH
        && kfn_id != TR_F5_ADAM_AND_CACHE
        && kfn_id != TR_V5_PB_SYNC
        && kfn_id != TR_V5_PF_CACHE_DST) {
        if (N <= 0 || nat <= 0 || emax <= 0 || emax > 2147483519 || (int64_t)B * (int64_t)nat != (int64_t)N) {
            set_err("Invalid dpa4c_train_launch_single N/nat/emax dims: kfn=%d N=%d nat=%d emax=%d B=%d",
                    kfn_id, N, nat, emax, B);
            return -2029;
        }
    }

    const int is_v5_kfn = (kfn_id >= TR_V5_F1_EDGE_768 && kfn_id <= TR_V5_PF_CACHE_DST);
    if (is_v5_kfn) {
        if ((mode & TR_MODE_EVAL_ONLY) != 0) {
            set_err("dpa4c_train_launch_single %s rejects TR_MODE_EVAL_ONLY (mode=0x%x)", kTrainKernelNames[kfn_id], mode);
            return -2024;
        }
        if (T > 4) {
            set_err("dpa4c_train_launch_single %s requires T <= 4 (got T=%d)", kTrainKernelNames[kfn_id], T);
            return -2054;
        }
        if (B > DPA4C_V5_MAX_BATCH) {
            set_err("dpa4c_train_launch_single %s requires B <= %d (got B=%d)",
                    kTrainKernelNames[kfn_id], DPA4C_V5_MAX_BATCH, B);
            return -2059;
        }
        if ((mode & TR_MODE_V5_ENABLE) == 0 || (mode & TR_MODE_FUSE_F3) != 0) {
            set_err("dpa4c_train_launch_single %s requires TR_MODE_V5_ENABLE && !TR_MODE_FUSE_F3 (mode=0x%x)",
                    kTrainKernelNames[kfn_id], mode);
            return -2055;
        }
        if (((mode & TR_MODE_V5_PB_SPLIT) != 0) && ((mode & TR_MODE_V5_PB_DUAL) == 0)) {
            set_err("dpa4c_train_launch_single %s requires TR_MODE_V5_PB_DUAL when TR_MODE_V5_PB_SPLIT is set (mode=0x%x)",
                    kTrainKernelNames[kfn_id], mode);
            return -2069;
        }
        if ((kfn_id == TR_V5_F45_PB || kfn_id == TR_V5_PB_SYNC || kfn_id == TR_V5_F45_PB_SPLIT || kfn_id == TR_V5_PF_CACHE_DST)
            && ((mode & TR_MODE_V5_PB_DUAL) == 0)) {
            set_err("dpa4c_train_launch_single %s requires TR_MODE_V5_PB_DUAL (mode=0x%x)", kTrainKernelNames[kfn_id], mode);
            return -2060;
        }
        if ((kfn_id == TR_V5_F45_PB_SPLIT || kfn_id == TR_V5_PF_CACHE_DST) && ((mode & TR_MODE_V5_PB_SPLIT) == 0)) {
            set_err("dpa4c_train_launch_single %s requires TR_MODE_V5_PB_SPLIT (mode=0x%x)", kTrainKernelNames[kfn_id], mode);
            return -2069;
        }
        if (kfn_id == TR_V5_F45_PB && ((mode & TR_MODE_V5_PB_SPLIT) != 0)) {
            set_err("dpa4c_train_launch_single %s rejects TR_MODE_V5_PB_SPLIT (mode=0x%x)", kTrainKernelNames[kfn_id], mode);
            return -2069;
        }
        if (kfn_id == TR_V5_F45_BAR && ((mode & TR_MODE_V5_F45_BAR) == 0)) {
            set_err("dpa4c_train_launch_single %s requires TR_MODE_V5_F45_BAR (mode=0x%x)", kTrainKernelNames[kfn_id], mode);
            return -2060;
        }
        if ((kfn_id == TR_V5_F123A_SMALL || kfn_id == TR_V5_F3B45_SMALL) && ((mode & TR_MODE_V5_SMALL_FUSE) == 0)) {
            set_err("dpa4c_train_launch_single %s requires TR_MODE_V5_SMALL_FUSE (mode=0x%x)", kTrainKernelNames[kfn_id], mode);
            return -2060;
        }
        const int prof = (mode & TR_MODE_V5_PROF_MASK) >> TR_MODE_V5_PROF_SHIFT;
        if (prof != TR_V5_PROF_NONE) {
            int prof_ok = 0;
            if ((prof == TR_V5_PROF_F3B4_FIT || prof == TR_V5_PROF_F3B4_RAD)
                && (kfn_id == TR_V5_F3B4_MIX_ATOM || kfn_id == TR_V5_F3B4_MIX_ATOM_128)) {
                prof_ok = 1;
            } else if ((prof == TR_V5_PROF_F45_FIT || prof == TR_V5_PROF_F45_RAD || prof == TR_V5_PROF_F45_PF_TE)
                       && (kfn_id == TR_V5_F45_PB || kfn_id == TR_V5_F45_PB_SPLIT)) {
                prof_ok = 1;
            }
            if (!prof_ok) {
                set_err("dpa4c_train_launch_single %s rejects TR_MODE_V5_PROF_MASK=%d", kTrainKernelNames[kfn_id], prof);
                return -2067;
            }
        }
    } else {
        if ((mode & TR_MODE_V5_PB_SPLIT) != 0) {
            set_err("dpa4c_train_launch_single %s (:v4/eval) rejects TR_MODE_V5_PB_SPLIT (mode=0x%x)",
                    kTrainKernelNames[kfn_id], mode);
            return -2069;
        }
        if ((mode & TR_MODE_EVAL_ONLY) != 0
            && (kfn_id >= TR_F3A_JVP_RO_FIT_BWD2 && kfn_id <= TR_F5_ADAM_AND_CACHE)) {
            set_err("dpa4c_train_launch_single %s rejects TR_MODE_EVAL_ONLY (mode=0x%x)",
                    kTrainKernelNames[kfn_id], mode);
            return -2024;
        }
    }

    int k11_split = 1;
    if (!is_v5_kfn
        || kfn_id == TR_V5_F3B4_MIX_ATOM
        || kfn_id == TR_V5_F3B4_MIX_ATOM_128
        || kfn_id == TR_V5_F4_RAD_PF_ATOM
        || kfn_id == TR_V5_F45_PB
        || kfn_id == TR_V5_F45_PB_SPLIT
        || kfn_id == TR_V5_F45_BAR
        || kfn_id == TR_V5_F123A_SMALL
        || kfn_id == TR_V5_F3B45_SMALL) {
        int force_s1 = (kfn_id == TR_F3_FULL_JVP_BWD2)
                    || (kfn_id == TR_V5_F123A_SMALL)
                    || (kfn_id == TR_V5_F3B45_SMALL)
                    || ((!is_v5_kfn) && ((mode & TR_MODE_FUSE_F3) != 0));
        int vrc = validate_split_mode(mode, force_s1, &k11_split);
        if (vrc != 0) return vrc;
    }

    TrainCtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) return rc;

    if (kfn_id == TR_K00_INIT_CACHE) {
        const unsigned int exp_k00 = (unsigned int)(52 + T * T);
        if (grid_x != exp_k00) {
            set_err("dpa4c_train_launch_single K00 requires grid_x==%u for T=%d, got %u", exp_k00, T, grid_x);
            return -2039;
        }
    } else if (
        kfn_id == TR_F1_FWD_BWD1
        || kfn_id == TR_F1_SN6_FWD_BWD1
        || kfn_id == TR_F3A_JVP_RO_FIT_BWD2
        || kfn_id == TR_F3A_SN6_JVP_RO_FIT_BWD2
        || kfn_id == TR_V5_F1_EDGE_768
        || kfn_id == TR_V5_F1_EDGE_384
        || kfn_id == TR_V5_F1_EDGE_192
        || kfn_id == TR_V5_F3A_EDGE_768
        || kfn_id == TR_V5_F3A_EDGE_384
        || kfn_id == TR_V5_F3A_EDGE_192
        || kfn_id == TR_V5_F1_W1
        || kfn_id == TR_V5_F3A_W1
    ) {
        if (grid_x != (unsigned int)N) {
            set_err("dpa4c_train_launch_single %s requires grid_x==N (%d), got %u", kTrainKernelNames[kfn_id], N, grid_x);
            return -2040;
        }
    } else if (kfn_id == TR_V5_F1_B2 || kfn_id == TR_V5_F3A_B2) {
        const unsigned int exp_b2 = (unsigned int)((N + 1) / 2);
        if (grid_x != exp_b2) {
            set_err("dpa4c_train_launch_single %s requires grid_x==ceil(N/2) (%u), got %u", kTrainKernelNames[kfn_id], exp_b2, grid_x);
            return -2040;
        }
    } else if (kfn_id == TR_V5_F1_B4 || kfn_id == TR_V5_F3A_B4) {
        const unsigned int exp_b4 = (unsigned int)((N + 3) / 4);
        if (grid_x != exp_b4) {
            set_err("dpa4c_train_launch_single %s requires grid_x==ceil(N/4) (%u), got %u", kTrainKernelNames[kfn_id], exp_b4, grid_x);
            return -2040;
        }
    } else if (kfn_id == TR_F2_EDGE_FORCE_LOSS || kfn_id == TR_V5_F2_EDGE_1A) {
        const int64_t exp_f2_i64 = ((mode & TR_MODE_EVAL_ONLY) != 0) ? (int64_t)N : ((int64_t)N + (int64_t)B);
        if (exp_f2_i64 > 2147483647LL || (uint64_t)grid_x != (uint64_t)exp_f2_i64) {
            set_err("dpa4c_train_launch_single %s requires grid_x==%lld, got %u", kTrainKernelNames[kfn_id], (long long)exp_f2_i64, grid_x);
            return -2041;
        }
    } else if (kfn_id == TR_F3B_EDGE_BWD2) {
        if ((int64_t)N * (int64_t)k11_split > 2147483583LL || (uint64_t)grid_x != (uint64_t)((int64_t)N * (int64_t)k11_split)) {
            set_err("dpa4c_train_launch_single F3b requires grid_x==N*k11_split (%lld), got %u",
                    (long long)((int64_t)N * (int64_t)k11_split), grid_x);
            return -2033;
        }
    } else if (kfn_id == TR_F3_FULL_JVP_BWD2 && grid_x != (unsigned int)N) {
        set_err("dpa4c_train_launch_single F3_full requires grid_x==N (%d), got %u", N, grid_x);
        return -2034;
    } else if (kfn_id == TR_F4_WGRAD_REDUCE) {
        if ((int64_t)N * (int64_t)k11_split > 2147483583LL) {
            set_err("dpa4c_train_launch_single F4 N*k11_split overflow: N=%d k11_split=%d", N, k11_split);
            return -2038;
        }
        const unsigned int exp_f4 = (T <= 4) ? (unsigned int)DPA4C_V3_F4_COMPACT_STATS
                                             : (unsigned int)(DPA4C_V3_F4_BASE_FB_STATS + T + T * T);
        if (grid_x != exp_f4) {
            set_err("dpa4c_train_launch_single F4 requires grid_x==%u for T=%d, got %u", exp_f4, T, grid_x);
            return -2035;
        }
    } else if (kfn_id == TR_F4B_PAIR_FINISH) {
        const unsigned int exp_f4b = (unsigned int)(18 + T);
        if (T <= 4 || grid_x != exp_f4b) {
            set_err("dpa4c_train_launch_single F4b requires T>4 and grid_x==%u, got T=%d grid_x=%u", exp_f4b, T, grid_x);
            return -2036;
        }
    } else if (kfn_id == TR_F5_ADAM_AND_CACHE) {
        const unsigned int exp_f5 = ((mode & TR_MODE_V5_SKIP_INACT_TE) != 0)
            ? (unsigned int)(DPA4C_V3_F5_GRID_CTAS - 1)
            : (unsigned int)DPA4C_V3_F5_GRID_CTAS;
        if (grid_x != exp_f5 && grid_x != (unsigned int)DPA4C_V3_F5_GRID_CTAS) {
            set_err("dpa4c_train_launch_single F5 requires grid_x==%u, got %u", exp_f5, grid_x);
            return -2037;
        }
    } else if (kfn_id == TR_EVAL_METRICS) {
        const int out_slot = (mode & TR_MODE_EVAL_SLOT_MASK) >> TR_MODE_EVAL_SLOT_SHIFT;
        if (grid_x != 1u || out_slot < 0 || out_slot >= DPA4C_TRAIN_EVAL_OUT_MAX_SLOTS) {
            set_err("dpa4c_train_launch_single eval_metrics requires grid_x==1 and out_slot in [0, %d), got grid_x=%u out_slot=%d",
                    DPA4C_TRAIN_EVAL_OUT_MAX_SLOTS, grid_x, out_slot);
            return -2043;
        }
    } else if (kfn_id == TR_V5_F3B4_MIX_ATOM || kfn_id == TR_V5_F3B4_MIX_ATOM_128) {
        const int64_t exp_ma = (int64_t)DPA4C_V5_FIT_RO_CTAS + (int64_t)N * (int64_t)k11_split;
        if (exp_ma > 2147483583LL || (uint64_t)grid_x != (uint64_t)exp_ma) {
            set_err("dpa4c_train_launch_single %s requires grid_x==%lld, got %u", kTrainKernelNames[kfn_id], (long long)exp_ma, grid_x);
            return -2056;
        }
    } else if (kfn_id == TR_V5_F4_RAD_PF_ATOM) {
        if (grid_x != (unsigned int)DPA4C_V5_RAD_PF_CTAS) {
            set_err("dpa4c_train_launch_single %s requires grid_x==%u, got %u", kTrainKernelNames[kfn_id], (unsigned int)DPA4C_V5_RAD_PF_CTAS, grid_x);
            return -2058;
        }
    } else if (kfn_id == TR_V5_F45_PB) {
        const unsigned int exp_pb = ((mode & TR_MODE_V5_SKIP_INACT_TE) != 0)
            ? (unsigned int)(DPA4C_V5_F45_PB_GRID_CTAS - 1)
            : (unsigned int)DPA4C_V5_F45_PB_GRID_CTAS;
        if (grid_x != exp_pb && grid_x != (unsigned int)DPA4C_V5_F45_PB_GRID_CTAS) {
            set_err("dpa4c_train_launch_single V5_F45_PB requires grid_x==%u, got %u", exp_pb, grid_x);
            return -2064;
        }
    } else if (kfn_id == TR_V5_F45_PB_SPLIT) {
        const unsigned int exp_sp = ((mode & TR_MODE_V5_SKIP_INACT_TE) != 0)
            ? (unsigned int)(DPA4C_V5_F45_PB_SPLIT_GRID_CTAS - 1)
            : (unsigned int)DPA4C_V5_F45_PB_SPLIT_GRID_CTAS;
        if (grid_x != exp_sp && grid_x != (unsigned int)DPA4C_V5_F45_PB_SPLIT_GRID_CTAS) {
            set_err("dpa4c_train_launch_single V5_F45_PB_SPLIT requires grid_x==%u, got %u", exp_sp, grid_x);
            return -2070;
        }
    } else if (kfn_id == TR_V5_PF_CACHE_DST) {
        const unsigned int exp_pfc = (unsigned int)(T * T);
        if (grid_x != exp_pfc) {
            set_err("dpa4c_train_launch_single V5_PF_CACHE_DST requires grid_x==%u (T*T), got %u", exp_pfc, grid_x);
            return -2071;
        }
    } else if (kfn_id == TR_V5_PB_SYNC) {
        if (grid_x != 1u) {
            set_err("dpa4c_train_launch_single V5_PB_SYNC requires grid_x==1, got %u", grid_x);
            return -2065;
        }
    } else if (kfn_id == TR_V5_F45_BAR) {
        const unsigned int exp_bar = ((mode & TR_MODE_V5_SKIP_INACT_TE) != 0)
            ? (unsigned int)(DPA4C_V5_F45_BAR_GRID_CTAS - 1)
            : (unsigned int)DPA4C_V5_F45_BAR_GRID_CTAS;
        if (grid_x != exp_bar) {
            set_err("dpa4c_train_launch_single V5_F45_BAR requires grid_x==%u, got %u", exp_bar, grid_x);
            return -2066;
        }
        if (slot->mp_count <= 0 || (int)grid_x > slot->mp_count) {
            set_err("dpa4c_train_launch_single V5_F45_BAR requires known mp_count>0 and %u CTAs <= mp_count (%d)",
                    grid_x, slot->mp_count);
            return -2063;
        }
    } else if (kfn_id == TR_V5_F123A_SMALL) {
        if (N > DPA4C_V5_SMALL_MAX_N || grid_x != (unsigned int)N) {
            set_err("dpa4c_train_launch_single V5_F123A_SMALL requires N<=%d and grid_x==N, got N=%d grid_x=%u",
                    DPA4C_V5_SMALL_MAX_N, N, grid_x);
            return -2062;
        }
        if (slot->mp_count <= 0 || (int)grid_x > slot->mp_count) {
            set_err("dpa4c_train_launch_single V5_F123A_SMALL requires known mp_count>0 and %u CTAs <= mp_count (%d)",
                    grid_x, slot->mp_count);
            return -2063;
        }
    } else if (kfn_id == TR_V5_F3B45_SMALL) {
        const unsigned int exp_sm = (unsigned int)(DPA4C_V5_FIT_RO_CTAS + N);
        if (N > DPA4C_V5_SMALL_MAX_N || grid_x != exp_sm) {
            set_err("dpa4c_train_launch_single V5_F3B45_SMALL requires N<=%d and grid_x==%u, got N=%d grid_x=%u",
                    DPA4C_V5_SMALL_MAX_N, exp_sm, N, grid_x);
            return -2062;
        }
        if (slot->mp_count <= 0 || (int)grid_x > slot->mp_count) {
            set_err("dpa4c_train_launch_single V5_F3B45_SMALL requires known mp_count>0 and %u CTAs <= mp_count (%d)",
                    grid_x, slot->mp_count);
            return -2063;
        }
    }

    void* args[7] = {
        (void*)&desc, (void*)&N, (void*)&nat, (void*)&emax,
        (void*)&B, (void*)&T, (void*)&mode
    };
    return launch_one(slot, kfn_id, grid_x, block_x, (MUstream)raw_stream, args);
}

/* Preserved C ABI stubs (persistent megakernel retired in ABI 2611 after silicon occupancy verification) */
int dpa4c_train_persistent_max_ctas(void) {
    return 0;
}

int dpa4c_train_persistent_diag(char* out_buf, int buf_sz) {
    if (out_buf == NULL || buf_sz <= 0) return -2019;
    TrainCtxSlot* slot = NULL;
    int rc = ensure_ctx_slot(&slot);
    if (rc != 0) {
        snprintf(out_buf, (size_t)buf_sz, "disabled_abi2615 err=%d", rc);
        return (rc < 0) ? rc : -rc;
    }
    snprintf(out_buf, (size_t)buf_sz, "disabled_abi2615 mp=%d", slot->mp_count);
    return 0;
}

int dpa4c_train_persistent_steps(
    const uint64_t* desc,
    int N,
    int nat,
    int emax,
    int B,
    int T,
    int mode,
    int steps,
    unsigned int grid_ctas,
    void* raw_stream
) {
    (void)desc; (void)N; (void)nat; (void)emax; (void)B; (void)T;
    (void)mode; (void)steps; (void)grid_ctas; (void)raw_stream;
    set_err("dpa4c_train_persistent_steps retired in ABI 2611; use :v5 high-occupancy zero-barrier suite");
    return -2050;
}

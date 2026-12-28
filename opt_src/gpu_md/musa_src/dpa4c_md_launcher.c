// Pure C11 MUSA Driver API Launcher for DPA4C Nano MD Engine `.mubin` (mp_31).
//
// Zero dependency on MUSA headers or `libmusart.so`: dynamically resolves
// `muCtxGetCurrent`, `muModuleLoadData`, `muModuleLoad`, `muModuleGetFunction`,
// and `muLaunchKernel` from the host driver's `libmusa.so` via `dlsym`/`dlopen`
// (identical to Triton 3.6.0 & `infer_engine/cand_musa_src/dpa4c_driver_launcher.c`).
//
// All 36 device kernels have parameter buffers <= 156 B (0 alignment padding,
// >= 100 B headroom below S5000's 256 B limit).
//
// Hot launch path:
//   - Zero host allocations, zero stream synchronizations, lock-free per-MUcontext cache.
//   - 100% `torch.musa.MUSAGraph`-capturable when `dpa4c_md_ensure_loaded()` is called
//     prior to capture.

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

#define DPA4C_MD_ABI_VERSION 2614

typedef int MUresult;
typedef void* MUcontext;
typedef void* MUmodule;
typedef void* MUfunction;
typedef void* MUstream;

typedef MUresult (*pfn_muCtxGetCurrent)(MUcontext* pctx);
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
    KMD_WRAP               = 0,
    KMD_NBLIST_ALLPAIRS    = 1,
    KMD_CELL_COUNT         = 2,
    KMD_CELL_SCATTER       = 3,
    KMD_CELL_NBLIST_FAST   = 4,
    KMD_CELL_NBLIST_GEN    = 5,
    KMD_CHECK_DISP_FLAG    = 6,
    KMD_MORTON_KEYS        = 7,
    KMD_VV_STEP1           = 8,
    KMD_VV_STEP2           = 9,
    KMD_BAOAB_STEP1        = 10,
    KMD_BAOAB_S2S1         = 11,
    KMD_BAOAB_S2_FINAL     = 12,
    KMD_SAVE_CKPT          = 13,
    KMD_CKPT_BAOAB_S1      = 14,
    KMD_WRAP_CLEAR         = 15,
    KMD_NBLIST_UNIQUE      = 16,
    KMD_WRAP_CELL_HIST     = 17,
    KMD_CELL_SCAN_OFF      = 18,
    KMD_CELL_SCATTER_DET   = 19,
    KMD_CELL_NBLIST_V2     = 20,
    KMD_GATHER_STATE_9     = 21,
    KMD_COMMIT_STATE_9     = 22,
    KMD_GATE_REBUILD                 = 23,
    KMD_LATCH_ERR_TO_FLAG            = 24,
    KMD_GATED_REBUILD_BAOAB_S1_SMALL = 25,
    KMD_GATE_AND_WRAP_CLEAR          = 26,
    KMD_BUILD_REV_SLOT               = 27,
    KMD_CELL_NBLIST_V2_RUNS          = 28,
    KMD_CELL_SCATTER_DET_XJ          = 29,
    KMD_CELL_NBLIST_V2_RUNS_F32      = 30,
    KMD_NBLIST_UNIQUE_F32            = 31,
    KMD_CELL_NBLIST_V2_RUNS_F32_OWNER = 32,
    KMD_CELL_NBLIST_V2_RUNS_COOP     = 33,
    KMD_CELL_NBLIST_V2_RUNS_COOP_OWNER = 34,
    KMD_CELL_NBLIST_V2_RUNS_COOP_TYPED = 35,
    KMD_R1_WCOAL                     = 36,
    KMD_R2_SCAN8K                    = 37,
    KMD_R3_WCOAL                     = 38,
    KMD_R4_EPI_OWNER                 = 39,
    KMD_R4_EPI_TYPED                 = 40,
    KMD_R4_EPI_PLAIN                 = 41,
    KMD_COUNT                        = 42
};

static const char* const kMdKernelNames[KMD_COUNT] = {
    "dpa4c_md_wrap_positions",
    "dpa4c_md_nblist_allpairs",
    "dpa4c_md_cell_count",
    "dpa4c_md_cell_scatter",
    "dpa4c_md_cell_nblist_fast",
    "dpa4c_md_cell_nblist_general",
    "dpa4c_md_check_disp_flag",
    "dpa4c_md_morton_keys",
    "dpa4c_md_vv_step1",
    "dpa4c_md_vv_step2",
    "dpa4c_md_baoab_step1",
    "dpa4c_md_baoab_step2_and_step1",
    "dpa4c_md_baoab_step2_final",
    "dpa4c_md_save_ckpt",
    "dpa4c_md_ckpt_and_baoab_step1",
    "dpa4c_md_wrap_and_clear",
    "dpa4c_md_nblist_unique_image",
    "dpa4c_md_wrap_and_cell_hist",
    "dpa4c_md_cell_scan_offsets",
    "dpa4c_md_cell_scatter_det_soa",
    "dpa4c_md_cell_nblist_v2_fast",
    "dpa4c_md_gather_state_9",
    "dpa4c_md_commit_state_9",
    "dpa4c_md_gate_rebuild",
    "dpa4c_md_latch_err_to_flag",
    "dpa4c_md_gated_rebuild_and_baoab_s1_small",
    "dpa4c_md_gate_and_wrap_clear",
    "dpa4c_md_build_rev_slot",
    "dpa4c_md_cell_nblist_v2_runs",
    "dpa4c_md_cell_scatter_det_soa_xj",
    "dpa4c_md_cell_nblist_v2_runs_f32",
    "dpa4c_md_nblist_unique_image_f32",
    "dpa4c_md_cell_nblist_v2_runs_f32_owner",
    "dpa4c_md_cell_nblist_v2_runs_coop",
    "dpa4c_md_cell_nblist_v2_runs_coop_owner",
    "dpa4c_md_cell_nblist_v2_runs_coop_typed",
    "dpa4c_md_r1_wcoal",
    "dpa4c_md_r2_scan8k",
    "dpa4c_md_r3_wcoal",
    "dpa4c_md_r4_epi_owner",
    "dpa4c_md_r4_epi_typed",
    "dpa4c_md_r4_epi_plain",
};

#define MAX_CTX_SLOTS 16
#define MAX_PATH_LEN  1024
#define MAX_ERR_LEN   512

typedef struct {
    MUcontext ctx;
    MUmodule mod;
    MUfunction fns[KMD_COUNT];
} MdCtxSlot;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static pfn_muCtxGetCurrent g_muCtxGetCurrent = NULL;
static pfn_muModuleLoadData g_muModuleLoadData = NULL;
static pfn_muModuleLoad g_muModuleLoad = NULL;
static pfn_muModuleGetFunction g_muModuleGetFunction = NULL;
static pfn_muLaunchKernel g_muLaunchKernel = NULL;

static unsigned char* g_mubin_bytes = NULL;
static char g_mubin_path[MAX_PATH_LEN] = {0};

static MdCtxSlot g_slots[MAX_CTX_SLOTS];
static int g_num_slots = 0;

static _Thread_local char g_last_err[MAX_ERR_LEN] = {0};

static void set_err(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_err, sizeof(g_last_err), fmt, ap);
    va_end(ap);
    g_last_err[sizeof(g_last_err) - 1] = '\0';
}

static unsigned int cdiv_u32(int32_t n, unsigned int b) {
    return (unsigned int)(((uint64_t)(uint32_t)n + (uint64_t)b - 1ULL) / (uint64_t)b);
}

static int bind_driver_from_handle(void* handle) {
    pfn_muCtxGetCurrent fn_ctx = NULL;
    pfn_muModuleLoadData fn_load_data = NULL;
    pfn_muModuleLoad fn_load = NULL;
    pfn_muModuleGetFunction fn_get_fn = NULL;
    pfn_muLaunchKernel fn_launch = NULL;

    void* sym_ctx = dlsym(handle, "muCtxGetCurrent");
    void* sym_load_data = dlsym(handle, "muModuleLoadData");
    void* sym_load = dlsym(handle, "muModuleLoad");
    void* sym_get_fn = dlsym(handle, "muModuleGetFunction");
    void* sym_launch = dlsym(handle, "muLaunchKernel");

    memcpy(&fn_ctx, &sym_ctx, sizeof(fn_ctx));
    memcpy(&fn_load_data, &sym_load_data, sizeof(fn_load_data));
    memcpy(&fn_load, &sym_load, sizeof(fn_load));
    memcpy(&fn_get_fn, &sym_get_fn, sizeof(fn_get_fn));
    memcpy(&fn_launch, &sym_launch, sizeof(fn_launch));

    if (!fn_ctx || (!fn_load_data && !fn_load) || !fn_get_fn || !fn_launch) {
        return 0;
    }
    g_muCtxGetCurrent = fn_ctx;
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

    for (int i = 0; i < n_cand; ++i) {
        void* h = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
        if (h != NULL) {
            if (bind_driver_from_handle(h)) {
                return 0;
            }
            dlclose(h);
        }
    }
    const char* dl_err = dlerror();
    set_err("Failed to resolve libmusa.so Driver API (dlerror=%s)", dl_err ? dl_err : "none");
    return -10;
}

static MdCtxSlot* get_or_load_slot(void) {
    if (g_muCtxGetCurrent == NULL) {
        set_err("dpa4c_md_init() must be called before launching MD kernels");
        return NULL;
    }
    MUcontext ctx = NULL;
    MUresult rc = g_muCtxGetCurrent(&ctx);
    if (rc != 0 || ctx == NULL) {
        set_err("muCtxGetCurrent failed (rc=%d, ctx=%p)", rc, (void*)ctx);
        return NULL;
    }

    int n_cur = __atomic_load_n(&g_num_slots, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n_cur; ++i) {
        if (g_slots[i].ctx == ctx) {
            return &g_slots[i];
        }
    }

    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < g_num_slots; ++i) {
        if (g_slots[i].ctx == ctx) {
            pthread_mutex_unlock(&g_lock);
            return &g_slots[i];
        }
    }
    if (g_num_slots >= MAX_CTX_SLOTS) {
        set_err("Exceeded MAX_CTX_SLOTS (%d) MUSA contexts", MAX_CTX_SLOTS);
        pthread_mutex_unlock(&g_lock);
        return NULL;
    }
    if (g_mubin_bytes == NULL && g_mubin_path[0] == '\0') {
        set_err("No mubin image initialized");
        pthread_mutex_unlock(&g_lock);
        return NULL;
    }

    MUmodule mod = NULL;
    if (g_muModuleLoadData != NULL && g_mubin_bytes != NULL) {
        rc = g_muModuleLoadData(&mod, g_mubin_bytes);
    } else if (g_muModuleLoad != NULL && g_mubin_path[0] != '\0') {
        rc = g_muModuleLoad(&mod, g_mubin_path);
    } else {
        rc = -1;
    }
    if (rc != 0 || mod == NULL) {
        set_err("muModuleLoadData/Load failed for '%s' (rc=%d)", g_mubin_path, rc);
        pthread_mutex_unlock(&g_lock);
        return NULL;
    }

    MdCtxSlot* slot = &g_slots[g_num_slots];
    slot->ctx = ctx;
    slot->mod = mod;
    for (int k = 0; k < KMD_COUNT; ++k) {
        MUfunction fn = NULL;
        rc = g_muModuleGetFunction(&fn, mod, kMdKernelNames[k]);
        if (rc != 0 || fn == NULL) {
            set_err("muModuleGetFunction('%s') failed (rc=%d)", kMdKernelNames[k], rc);
            pthread_mutex_unlock(&g_lock);
            return NULL;
        }
        slot->fns[k] = fn;
    }
    __atomic_store_n(&g_num_slots, g_num_slots + 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_lock);
    return slot;
}

int dpa4c_md_abi_version(void) {
    return DPA4C_MD_ABI_VERSION;
}

const char* dpa4c_md_last_error(void) {
    return g_last_err;
}

int dpa4c_md_init(const char* mubin_path, const char* libmusa_hint) {
    if (mubin_path == NULL || mubin_path[0] == '\0') {
        set_err("dpa4c_md_init: empty mubin_path");
        return -1;
    }
    pthread_mutex_lock(&g_lock);

    if (g_num_slots > 0 && strcmp(g_mubin_path, mubin_path) == 0) {
        pthread_mutex_unlock(&g_lock);
        return 0;
    }
    if (g_num_slots > 0 && strcmp(g_mubin_path, mubin_path) != 0) {
        set_err("dpa4c_md_init: cannot hot-swap mubin while active contexts are loaded");
        pthread_mutex_unlock(&g_lock);
        return -2;
    }

    int rc = resolve_libmusa_locked(libmusa_hint);
    if (rc != 0) {
        pthread_mutex_unlock(&g_lock);
        return rc;
    }

    FILE* fp = fopen(mubin_path, "rb");
    if (fp == NULL) {
        set_err("dpa4c_md_init: failed to open '%s'", mubin_path);
        pthread_mutex_unlock(&g_lock);
        return -3;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        set_err("dpa4c_md_init: fseek failed on '%s'", mubin_path);
        pthread_mutex_unlock(&g_lock);
        return -4;
    }
    long sz = ftell(fp);
    if (sz <= 64 || sz > (64L * 1024L * 1024L)) {
        fclose(fp);
        set_err("dpa4c_md_init: invalid mubin size %ld", sz);
        pthread_mutex_unlock(&g_lock);
        return -5;
    }
    rewind(fp);
    unsigned char* buf = (unsigned char*)malloc((size_t)sz);
    if (buf == NULL) {
        fclose(fp);
        set_err("dpa4c_md_init: malloc(%ld) failed", sz);
        pthread_mutex_unlock(&g_lock);
        return -6;
    }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        set_err("dpa4c_md_init: short read on '%s'", mubin_path);
        pthread_mutex_unlock(&g_lock);
        return -7;
    }
    fclose(fp);

    if (g_mubin_bytes != NULL) {
        free(g_mubin_bytes);
    }
    g_mubin_bytes = buf;
    snprintf(g_mubin_path, sizeof(g_mubin_path), "%s", mubin_path);
    pthread_mutex_unlock(&g_lock);
    return 0;
}

int dpa4c_md_ensure_loaded(void) {
    return (get_or_load_slot() != NULL) ? 0 : -11;
}

static int launch_1d(
    MdCtxSlot* slot, int kfn, unsigned int gx, unsigned int bx,
    uint64_t stream_u64, void** params
) {
    MUstream stream = (MUstream)(uintptr_t)stream_u64;
    MUresult rc = g_muLaunchKernel(
        slot->fns[kfn], gx, 1u, 1u, bx, 1u, 1u, 0u, stream, params, NULL
    );
    if (rc != 0) {
        set_err("muLaunchKernel('%s') failed (rc=%d, gx=%u, bx=%u)", kMdKernelNames[kfn], rc, gx, bx);
        return (int)rc;
    }
    return 0;
}

// 1. wrap_positions (28 B)
int dpa4c_md_launch_wrap_positions(
    uint64_t X, uint64_t CELL, uint64_t INV_CELL, int32_t N, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &X, &CELL, &INV_CELL, &N };
    return launch_1d(slot, KMD_WRAP, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 2. nblist_allpairs (72 B, GATE-capable)
int dpa4c_md_launch_nblist_allpairs(
    uint64_t X, uint64_t SHIFTS, uint64_t R_LIST_SQ,
    uint64_t NBR, uint64_t CNT, uint64_t ERR, uint64_t GATE,
    int32_t N, int32_t NS, int32_t ZERO_SHIFT_ID, int32_t CAP, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (!GATE) {
        set_err("NULL GATE pointer in dpa4c_md_launch_nblist_allpairs");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &X, &SHIFTS, &R_LIST_SQ, &NBR, &CNT, &ERR, &GATE, &N, &NS, &ZERO_SHIFT_ID, &CAP };
    return launch_1d(slot, KMD_NBLIST_ALLPAIRS, (unsigned int)N, 128u, stream_u64, params);
}

// 3. cell_count (48 B)
int dpa4c_md_launch_cell_count(
    uint64_t X, uint64_t INV_CELL, uint64_t ATOM_CELL, uint64_t CELL_CNT,
    int32_t N, int32_t NX, int32_t NY, int32_t NZ, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &X, &INV_CELL, &ATOM_CELL, &CELL_CNT, &N, &NX, &NY, &NZ };
    return launch_1d(slot, KMD_CELL_COUNT, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 4. cell_scatter (44 B)
int dpa4c_md_launch_cell_scatter(
    uint64_t X, uint64_t ATOM_CELL, uint64_t CELL_CUR, uint64_t CELL_ATOMS, uint64_t CELL_X,
    int32_t N, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &X, &ATOM_CELL, &CELL_CUR, &CELL_ATOMS, &CELL_X, &N };
    return launch_1d(slot, KMD_CELL_SCATTER, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 5 & 6. cell_nblist (fast / general, 100 B)
int dpa4c_md_launch_cell_nblist(
    uint64_t X, uint64_t CELL, uint64_t INV_CELL, uint64_t R_LIST_SQ,
    uint64_t CELL_OFF, uint64_t CELL_ATOMS, uint64_t CELL_X,
    uint64_t NBR, uint64_t CNT, uint64_t ERR,
    int32_t N, int32_t NX, int32_t NY, int32_t NZ, int32_t CAP,
    int32_t CELL_SHIFT_FAST, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &CELL, &INV_CELL, &R_LIST_SQ,
        &CELL_OFF, &CELL_ATOMS, &CELL_X,
        &NBR, &CNT, &ERR,
        &N, &NX, &NY, &NZ, &CAP
    };
    int kfn = (CELL_SHIFT_FAST != 0) ? KMD_CELL_NBLIST_FAST : KMD_CELL_NBLIST_GEN;
    return launch_1d(slot, kfn, (unsigned int)N, 32u, stream_u64, params);
}

// 7. check_disp_flag (36 B)
int dpa4c_md_launch_check_disp_flag(
    uint64_t X, uint64_t X_REF, uint64_t THRESH_F64, uint64_t FLAG,
    int32_t N, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &X, &X_REF, &THRESH_F64, &FLAG, &N };
    return launch_1d(slot, KMD_CHECK_DISP_FLAG, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 8. morton_keys (28 B)
int dpa4c_md_launch_morton_keys(
    uint64_t X, uint64_t INV_CELL, uint64_t KEYS, int32_t N, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &X, &INV_CELL, &KEYS, &N };
    return launch_1d(slot, KMD_MORTON_KEYS, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 9. vv_step1 (44 B)
int dpa4c_md_launch_vv_step1(
    uint64_t X, uint64_t V, uint64_t F, uint64_t INV_MASS, uint64_t PARAMS,
    int32_t N, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &X, &V, &F, &INV_MASS, &PARAMS, &N };
    return launch_1d(slot, KMD_VV_STEP1, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 10. vv_step2 (36 B)
int dpa4c_md_launch_vv_step2(
    uint64_t V, uint64_t F, uint64_t INV_MASS, uint64_t PARAMS,
    int32_t N, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &V, &F, &INV_MASS, &PARAMS, &N };
    return launch_1d(slot, KMD_VV_STEP2, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 11. baoab_step1 (108 B)
int dpa4c_md_launch_baoab_step1(
    uint64_t X_IN, uint64_t X_OUT, uint64_t X_REF, uint64_t V, uint64_t F,
    uint64_t INV_MASS, uint64_t SQRT_INVM, uint64_t PERM,
    uint64_t PARAMS, uint64_t SEED_I64, uint64_t RNG_STEP, uint64_t FLAG,
    int32_t N, int32_t SUB_STEP, int32_t CHECK_HALF_SKIN, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X_IN, &X_OUT, &X_REF, &V, &F,
        &INV_MASS, &SQRT_INVM, &PERM,
        &PARAMS, &SEED_I64, &RNG_STEP, &FLAG,
        &N, &SUB_STEP, &CHECK_HALF_SKIN
    };
    return launch_1d(slot, KMD_BAOAB_STEP1, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 12. baoab_step2_and_step1 (116 B)
int dpa4c_md_launch_baoab_step2_and_step1(
    uint64_t X, uint64_t X_REF, uint64_t V, uint64_t F,
    uint64_t MASS, uint64_t INV_MASS, uint64_t SQRT_INVM, uint64_t PERM,
    uint64_t KE_ACCUM, uint64_t PARAMS, uint64_t SEED_I64, uint64_t RNG_STEP, uint64_t FLAG,
    int32_t N, int32_t SUB_STEP, int32_t FLAGS, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &X_REF, &V, &F,
        &MASS, &INV_MASS, &SQRT_INVM, &PERM,
        &KE_ACCUM, &PARAMS, &SEED_I64, &RNG_STEP, &FLAG,
        &N, &SUB_STEP, &FLAGS
    };
    return launch_1d(slot, KMD_BAOAB_S2S1, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 13. baoab_step2_final (92 B)
int dpa4c_md_launch_baoab_step2_final(
    uint64_t X, uint64_t X_REF, uint64_t V, uint64_t F,
    uint64_t MASS, uint64_t INV_MASS, uint64_t KE_ACCUM,
    uint64_t PARAMS, uint64_t RNG_STEP, uint64_t FLAG,
    int32_t N, int32_t ADVANCE_STEPS, int32_t FLAGS, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &X_REF, &V, &F,
        &MASS, &INV_MASS, &KE_ACCUM,
        &PARAMS, &RNG_STEP, &FLAG,
        &N, &ADVANCE_STEPS, &FLAGS
    };
    return launch_1d(slot, KMD_BAOAB_S2_FINAL, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 14. save_ckpt (84 B)
int dpa4c_md_launch_save_ckpt(
    uint64_t X, uint64_t V, uint64_t F, uint64_t KE, uint64_t RNG,
    uint64_t X_CKPT, uint64_t V_CKPT, uint64_t F_CKPT, uint64_t KE_CKPT, uint64_t RNG_CKPT,
    int32_t N, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &V, &F, &KE, &RNG,
        &X_CKPT, &V_CKPT, &F_CKPT, &KE_CKPT, &RNG_CKPT,
        &N
    };
    return launch_1d(slot, KMD_SAVE_CKPT, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 15. ckpt_and_baoab_step1 (156 B)
int dpa4c_md_launch_ckpt_and_baoab_step1(
    uint64_t X_IN, uint64_t X_OUT, uint64_t X_REF, uint64_t V, uint64_t F,
    uint64_t INV_MASS, uint64_t SQRT_INVM, uint64_t PERM, uint64_t KE,
    uint64_t PARAMS, uint64_t SEED_I64, uint64_t RNG_STEP, uint64_t FLAG,
    uint64_t X_CKPT, uint64_t V_CKPT, uint64_t F_CKPT, uint64_t KE_CKPT, uint64_t RNG_CKPT,
    int32_t N, int32_t SUB_STEP, int32_t CHECK_HALF_SKIN, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X_IN, &X_OUT, &X_REF, &V, &F,
        &INV_MASS, &SQRT_INVM, &PERM, &KE,
        &PARAMS, &SEED_I64, &RNG_STEP, &FLAG,
        &X_CKPT, &V_CKPT, &F_CKPT, &KE_CKPT, &RNG_CKPT,
        &N, &SUB_STEP, &CHECK_HALF_SKIN
    };
    return launch_1d(slot, KMD_CKPT_BAOAB_S1, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 16. wrap_and_clear (64 B, GATE-capable)
int dpa4c_md_launch_wrap_and_clear(
    uint64_t X, uint64_t X_REF, uint64_t CELL, uint64_t INV_CELL,
    uint64_t ERR, uint64_t FLAG, uint64_t GATE, int32_t N, int32_t DO_WRAP, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (!GATE) {
        set_err("NULL GATE pointer in dpa4c_md_launch_wrap_and_clear");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &X, &X_REF, &CELL, &INV_CELL, &ERR, &FLAG, &GATE, &N, &DO_WRAP };
    return launch_1d(slot, KMD_WRAP_CLEAR, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 17. nblist_unique_image (72 B, GATE-capable)
int dpa4c_md_launch_nblist_unique_image(
    uint64_t X, uint64_t CELL, uint64_t INV_CELL, uint64_t R_LIST_SQ,
    uint64_t NBR, uint64_t CNT, uint64_t ERR, uint64_t GATE,
    int32_t N, int32_t CAP, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (!GATE) {
        set_err("NULL GATE pointer in dpa4c_md_launch_nblist_unique_image");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &X, &CELL, &INV_CELL, &R_LIST_SQ, &NBR, &CNT, &ERR, &GATE, &N, &CAP };
    return launch_1d(slot, KMD_NBLIST_UNIQUE, (unsigned int)N, 128u, stream_u64, params);
}

// 18. wrap_and_cell_hist (84 B, GATE-capable)
int dpa4c_md_launch_wrap_and_cell_hist(
    uint64_t X, uint64_t X_REF, uint64_t CELL, uint64_t INV_CELL,
    uint64_t ATOM_CELL, uint64_t BLOCK_HIST, uint64_t GATE, uint64_t REB_CNT,
    int32_t N, int32_t NX, int32_t NY, int32_t NZ, int32_t DO_WRAP, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (!GATE) {
        set_err("NULL GATE pointer in dpa4c_md_launch_wrap_and_cell_hist");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &X_REF, &CELL, &INV_CELL, &ATOM_CELL, &BLOCK_HIST, &GATE, &REB_CNT,
        &N, &NX, &NY, &NZ, &DO_WRAP
    };
    return launch_1d(slot, KMD_WRAP_CELL_HIST, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 19. cell_scan_offsets (56 B, GATE-capable)
int dpa4c_md_launch_cell_scan_offsets(
    uint64_t BLOCK_HIST, uint64_t BLOCK_OFF, uint64_t CELL_OFF,
    uint64_t ERR, uint64_t FLAG, uint64_t GATE,
    int32_t NBLOCKS, int32_t NCELLS, uint64_t stream_u64
) {
    if (NCELLS <= 0 || NBLOCKS <= 0) return 0;
    if (!GATE) {
        set_err("NULL GATE pointer in dpa4c_md_launch_cell_scan_offsets");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &BLOCK_HIST, &BLOCK_OFF, &CELL_OFF, &ERR, &FLAG, &GATE, &NBLOCKS, &NCELLS };
    return launch_1d(slot, KMD_CELL_SCAN_OFF, 1u, 256u, stream_u64, params);
}

// 20. cell_scatter_det_soa (68 B, GATE-capable)
int dpa4c_md_launch_cell_scatter_det_soa(
    uint64_t X, uint64_t ATOM_CELL, uint64_t BLOCK_OFF, uint64_t CELL_OFF,
    uint64_t CELL_ATOMS, uint64_t CELL_X_SOA, uint64_t GATE,
    int32_t N, int32_t NCELLS, int32_t N_PAD, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (!GATE || !CELL_OFF || NCELLS < 1 || NCELLS > 16384) {
        set_err("Invalid scatter inputs in dpa4c_md_launch_cell_scatter_det_soa");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &ATOM_CELL, &BLOCK_OFF, &CELL_OFF, &CELL_ATOMS, &CELL_X_SOA, &GATE,
        &N, &NCELLS, &N_PAD
    };
    return launch_1d(slot, KMD_CELL_SCATTER_DET, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 21. cell_nblist_v2_fast (116 B, GATE-capable)
int dpa4c_md_launch_cell_nblist_v2_fast(
    uint64_t X, uint64_t SHIFTS_27, uint64_t R_LIST_SQ,
    uint64_t ATOM_CELL, uint64_t NBR_CELL_TBL, uint64_t NBR_SHIFT_TBL,
    uint64_t CELL_OFF, uint64_t CELL_ATOMS, uint64_t CELL_X_SOA,
    uint64_t NBR, uint64_t CNT, uint64_t ERR, uint64_t GATE,
    int32_t N, int32_t N_PAD, int32_t CAP, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (!GATE) {
        set_err("NULL GATE pointer in dpa4c_md_launch_cell_nblist_v2_fast");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &SHIFTS_27, &R_LIST_SQ,
        &ATOM_CELL, &NBR_CELL_TBL, &NBR_SHIFT_TBL,
        &CELL_OFF, &CELL_ATOMS, &CELL_X_SOA,
        &NBR, &CNT, &ERR, &GATE,
        &N, &N_PAD, &CAP
    };
    return launch_1d(slot, KMD_CELL_NBLIST_V2, cdiv_u32(N, 4u), 128u, stream_u64, params);
}

// 22. gather_state_9 (156 B)
int dpa4c_md_launch_gather_state_9(
    uint64_t ORDER,
    uint64_t X, uint64_t V, uint64_t F, uint64_t ATYPE,
    uint64_t MASS, uint64_t INV_MASS, uint64_t SQRT_INVM, uint64_t PERM, uint64_t KE,
    uint64_t X_TMP, uint64_t V_TMP, uint64_t F_TMP, uint64_t ATYPE_TMP,
    uint64_t MASS_TMP, uint64_t INV_MASS_TMP, uint64_t SQRT_INVM_TMP, uint64_t PERM_TMP, uint64_t KE_TMP,
    int32_t N, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &ORDER,
        &X, &V, &F, &ATYPE, &MASS, &INV_MASS, &SQRT_INVM, &PERM, &KE,
        &X_TMP, &V_TMP, &F_TMP, &ATYPE_TMP, &MASS_TMP, &INV_MASS_TMP, &SQRT_INVM_TMP, &PERM_TMP, &KE_TMP,
        &N
    };
    return launch_1d(slot, KMD_GATHER_STATE_9, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 23. commit_state_9 (148 B)
int dpa4c_md_launch_commit_state_9(
    uint64_t X_TMP, uint64_t V_TMP, uint64_t F_TMP, uint64_t ATYPE_TMP,
    uint64_t MASS_TMP, uint64_t INV_MASS_TMP, uint64_t SQRT_INVM_TMP, uint64_t PERM_TMP, uint64_t KE_TMP,
    uint64_t X, uint64_t V, uint64_t F, uint64_t ATYPE,
    uint64_t MASS, uint64_t INV_MASS, uint64_t SQRT_INVM, uint64_t PERM, uint64_t KE,
    int32_t N, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X_TMP, &V_TMP, &F_TMP, &ATYPE_TMP, &MASS_TMP, &INV_MASS_TMP, &SQRT_INVM_TMP, &PERM_TMP, &KE_TMP,
        &X, &V, &F, &ATYPE, &MASS, &INV_MASS, &SQRT_INVM, &PERM, &KE,
        &N
    };
    return launch_1d(slot, KMD_COMMIT_STATE_9, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 24. gate_rebuild (32 B, 1 CTA x 32T)
int dpa4c_md_launch_gate_rebuild(
    uint64_t FLAG, uint64_t GATE, uint64_t ERR, uint64_t REB_CNT, uint64_t stream_u64
) {
    if (!FLAG || !GATE || !ERR || !REB_CNT) {
        set_err("NULL pointer in dpa4c_md_launch_gate_rebuild");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &FLAG, &GATE, &ERR, &REB_CNT };
    return launch_1d(slot, KMD_GATE_REBUILD, 1u, 32u, stream_u64, params);
}

// 25. latch_err_to_flag (16 B, 1 CTA x 32T)
int dpa4c_md_launch_latch_err_to_flag(
    uint64_t FLAG, uint64_t ERR, uint64_t stream_u64
) {
    if (!FLAG || !ERR) {
        set_err("NULL pointer in dpa4c_md_launch_latch_err_to_flag");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &FLAG, &ERR };
    return launch_1d(slot, KMD_LATCH_ERR_TO_FLAG, 1u, 32u, stream_u64, params);
}

// 26. gated_rebuild_and_baoab_s1_small (144 B, 1 CTA x 256T, 1 <= N <= 256)
int dpa4c_md_launch_gated_rebuild_and_baoab_s1_small(
    uint64_t X_IN, uint64_t X_OUT, uint64_t X_REF, uint64_t V, uint64_t F,
    uint64_t INV_MASS, uint64_t SQRT_INVM, uint64_t PERM,
    uint64_t PARAMS, uint64_t SEED_I64, uint64_t RNG_STEP, uint64_t FLAG,
    uint64_t GEOM_F64, uint64_t NBR, uint64_t CNT, uint64_t ERR, uint64_t REB_CNT,
    int32_t N, int32_t CAP, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (N > 256 || CAP < 1) {
        set_err("Invalid N=%d (must be 1..256) or CAP=%d in gated_rebuild_and_baoab_s1_small", N, CAP);
        return -12;
    }
    if (!X_IN || !X_OUT || !X_REF || !V || !F || !INV_MASS || !SQRT_INVM || !PERM ||
        !PARAMS || !SEED_I64 || !RNG_STEP || !FLAG || !GEOM_F64 || !NBR || !CNT || !ERR || !REB_CNT) {
        set_err("NULL pointer in dpa4c_md_launch_gated_rebuild_and_baoab_s1_small");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X_IN, &X_OUT, &X_REF, &V, &F,
        &INV_MASS, &SQRT_INVM, &PERM,
        &PARAMS, &SEED_I64, &RNG_STEP, &FLAG,
        &GEOM_F64, &NBR, &CNT, &ERR, &REB_CNT,
        &N, &CAP
    };
    return launch_1d(slot, KMD_GATED_REBUILD_BAOAB_S1_SMALL, 1u, 256u, stream_u64, params);
}

// 27. gate_and_wrap_clear (60 B, 1 CTA x 256T strided)
int dpa4c_md_launch_gate_and_wrap_clear(
    uint64_t X, uint64_t X_REF, uint64_t GEOM_F64,
    uint64_t ERR, uint64_t FLAG, uint64_t GATE, uint64_t REB_CNT,
    int32_t N, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (!X || !X_REF || !GEOM_F64 || !ERR || !FLAG || !GATE || !REB_CNT) {
        set_err("NULL pointer in dpa4c_md_launch_gate_and_wrap_clear");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &X, &X_REF, &GEOM_F64, &ERR, &FLAG, &GATE, &REB_CNT, &N };
    return launch_1d(slot, KMD_GATE_AND_WRAP_CLEAR, 1u, 256u, stream_u64, params);
}

// 28. build_rev_slot (60 B, 128T / 4 Wave32 warps, GATE-capable)
int dpa4c_md_launch_build_rev_slot(
    uint64_t NBR, uint64_t CNT, uint64_t OPP_SHIFT,
    uint64_t REV_SLOT, uint64_t ERR, uint64_t GATE,
    int32_t N, int32_t NS, int32_t CAP, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (NS < 1 || NS > 1024 || CAP < 1) {
        set_err("Invalid NS=%d or CAP=%d in dpa4c_md_launch_build_rev_slot", NS, CAP);
        return -12;
    }
    if (!NBR || !CNT || !OPP_SHIFT || !REV_SLOT || !ERR || !GATE) {
        set_err("NULL pointer in dpa4c_md_launch_build_rev_slot");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &NBR, &CNT, &OPP_SHIFT, &REV_SLOT, &ERR, &GATE, &N, &NS, &CAP };
    return launch_1d(slot, KMD_BUILD_REV_SLOT, cdiv_u32(N, 4u), 128u, stream_u64, params);
}

// 29. cell_nblist_v2_runs (116 B, GATE-capable)
int dpa4c_md_launch_cell_nblist_v2_runs(
    uint64_t X, uint64_t SHIFTS_27, uint64_t R_LIST_SQ,
    uint64_t ATOM_CELL, uint64_t RUN_OFF, uint64_t RUNS,
    uint64_t CELL_OFF, uint64_t CELL_ATOMS, uint64_t CELL_X_SOA,
    uint64_t NBR, uint64_t CNT, uint64_t ERR, uint64_t GATE,
    int32_t N, int32_t N_PAD, int32_t CAP, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (!GATE) {
        set_err("NULL GATE pointer in dpa4c_md_launch_cell_nblist_v2_runs");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &SHIFTS_27, &R_LIST_SQ,
        &ATOM_CELL, &RUN_OFF, &RUNS,
        &CELL_OFF, &CELL_ATOMS, &CELL_X_SOA,
        &NBR, &CNT, &ERR, &GATE,
        &N, &N_PAD, &CAP
    };
    return launch_1d(slot, KMD_CELL_NBLIST_V2_RUNS, cdiv_u32(N, 4u), 128u, stream_u64, params);
}

// 30. cell_scatter_det_soa_xj (92 B, GATE-capable)
int dpa4c_md_launch_cell_scatter_det_soa_xj(
    uint64_t X, uint64_t ATOM_CELL, uint64_t BLOCK_OFF, uint64_t CELL_OFF,
    uint64_t CELL_ATOMS, uint64_t CELL_X_SOA, uint64_t CELL_XJ_F32,
    uint64_t IN_CNT, uint64_t SLOT_ERR, uint64_t GATE,
    int32_t N, int32_t NCELLS, int32_t N_PAD, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (!GATE || !CELL_OFF || NCELLS < 1 || NCELLS > 16384 || !CELL_XJ_F32 || (CELL_XJ_F32 & 15u)) {
        set_err("Invalid scatter inputs in dpa4c_md_launch_cell_scatter_det_soa_xj");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &ATOM_CELL, &BLOCK_OFF, &CELL_OFF, &CELL_ATOMS, &CELL_X_SOA, &CELL_XJ_F32,
        &IN_CNT, &SLOT_ERR, &GATE,
        &N, &NCELLS, &N_PAD
    };
    return launch_1d(slot, KMD_CELL_SCATTER_DET_XJ, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 31. cell_nblist_v2_runs_f32 (124 B, GATE-capable)
int dpa4c_md_launch_cell_nblist_v2_runs_f32(
    uint64_t X, uint64_t SHIFTS_27, uint64_t R_LIST_SQ,
    uint64_t ATOM_CELL, uint64_t RUN_OFF, uint64_t RUNS,
    uint64_t CELL_OFF, uint64_t CELL_ATOMS, uint64_t CELL_X_SOA, uint64_t CELL_XJ_F32,
    uint64_t NBR, uint64_t CNT, uint64_t ERR, uint64_t GATE,
    int32_t N, int32_t N_PAD, int32_t CAP, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (!GATE || !CELL_XJ_F32 || (CELL_XJ_F32 & 15u)) {
        set_err("Invalid GATE or packed coordinate pointer in dpa4c_md_launch_cell_nblist_v2_runs_f32");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &SHIFTS_27, &R_LIST_SQ,
        &ATOM_CELL, &RUN_OFF, &RUNS,
        &CELL_OFF, &CELL_ATOMS, &CELL_X_SOA, &CELL_XJ_F32,
        &NBR, &CNT, &ERR, &GATE,
        &N, &N_PAD, &CAP
    };
    return launch_1d(slot, KMD_CELL_NBLIST_V2_RUNS_F32, cdiv_u32(N, 4u), 128u, stream_u64, params);
}

// 32. nblist_unique_image_f32 (72 B, GATE-capable)
int dpa4c_md_launch_nblist_unique_image_f32(
    uint64_t X, uint64_t CELL, uint64_t INV_CELL, uint64_t R_LIST_SQ,
    uint64_t NBR, uint64_t CNT, uint64_t ERR, uint64_t GATE,
    int32_t N, int32_t CAP, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (!GATE) {
        set_err("NULL GATE pointer in dpa4c_md_launch_nblist_unique_image_f32");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &X, &CELL, &INV_CELL, &R_LIST_SQ, &NBR, &CNT, &ERR, &GATE, &N, &CAP };
    return launch_1d(slot, KMD_NBLIST_UNIQUE_F32, cdiv_u32(N, 4u), 128u, stream_u64, params);
}

// 33. cell_nblist_v2_runs_f32_owner (136 B, GATE-capable)
int dpa4c_md_launch_cell_nblist_v2_runs_f32_owner(
    uint64_t X, uint64_t SHIFTS_27, uint64_t R_LIST_SQ,
    uint64_t ATOM_CELL, uint64_t RUN_OFF, uint64_t RUNS,
    uint64_t CELL_OFF, uint64_t CELL_ATOMS, uint64_t CELL_X_SOA, uint64_t CELL_XJ_F32,
    uint64_t NBR, uint64_t CNT, uint64_t NBR_SLOT, uint64_t IN_CNT, uint64_t STATUS,
    int32_t N, int32_t N_PAD, int32_t CAP, int32_t GATED, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (N > 16384 || !NBR_SLOT || !IN_CNT || !STATUS || !CELL_XJ_F32 || (CELL_XJ_F32 & 15u)) {
        set_err("Invalid owner or packed coordinate inputs in dpa4c_md_launch_cell_nblist_v2_runs_f32_owner");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &SHIFTS_27, &R_LIST_SQ,
        &ATOM_CELL, &RUN_OFF, &RUNS,
        &CELL_OFF, &CELL_ATOMS, &CELL_X_SOA, &CELL_XJ_F32,
        &NBR, &CNT, &NBR_SLOT, &IN_CNT, &STATUS,
        &N, &N_PAD, &CAP, &GATED
    };
    return launch_1d(slot, KMD_CELL_NBLIST_V2_RUNS_F32_OWNER, cdiv_u32(N, 4u), 128u, stream_u64, params);
}

// 34. cell_nblist_v2_runs_coop (124 B, GATE-capable)
int dpa4c_md_launch_cell_nblist_v2_runs_coop(
    uint64_t X, uint64_t SHIFTS_27, uint64_t R_LIST_SQ,
    uint64_t ATOM_CELL, uint64_t RUN_OFF, uint64_t RUNS,
    uint64_t CELL_OFF, uint64_t CELL_ATOMS, uint64_t CELL_X_SOA, uint64_t CELL_XJ_F32,
    uint64_t NBR, uint64_t CNT, uint64_t ERR, uint64_t GATE,
    int32_t N, int32_t N_PAD, int32_t CAP, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (!GATE || !CELL_XJ_F32 || (CELL_XJ_F32 & 15u)) {
        set_err("Invalid GATE or packed coordinate pointer in dpa4c_md_launch_cell_nblist_v2_runs_coop");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &SHIFTS_27, &R_LIST_SQ,
        &ATOM_CELL, &RUN_OFF, &RUNS,
        &CELL_OFF, &CELL_ATOMS, &CELL_X_SOA, &CELL_XJ_F32,
        &NBR, &CNT, &ERR, &GATE,
        &N, &N_PAD, &CAP
    };
    return launch_1d(slot, KMD_CELL_NBLIST_V2_RUNS_COOP, cdiv_u32(N, 4u), 128u, stream_u64, params);
}

// 35. cell_nblist_v2_runs_coop_owner (148 B, GATE-capable)
int dpa4c_md_launch_cell_nblist_v2_runs_coop_owner(
    uint64_t X, uint64_t SHIFTS_27, uint64_t R_LIST_SQ,
    uint64_t ATOM_CELL, uint64_t RUN_OFF, uint64_t RUNS,
    uint64_t CELL_OFF, uint64_t CELL_ATOMS, uint64_t CELL_X_SOA, uint64_t CELL_XJ_F32,
    uint64_t NBR, uint64_t CNT, uint64_t NBR_SLOT, uint64_t IN_CNT, uint64_t STATUS,
    int32_t N, int32_t N_PAD, int32_t CAP, int32_t GATED,
    uint64_t TYPE, int32_t NTYPES, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (N > 16384 || !TYPE || NTYPES < 1 || NTYPES > 4 ||
        !NBR_SLOT || !IN_CNT || !STATUS || !CELL_XJ_F32 || (CELL_XJ_F32 & 15u)) {
        set_err("Invalid owner or packed coordinate inputs in dpa4c_md_launch_cell_nblist_v2_runs_coop_owner");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &SHIFTS_27, &R_LIST_SQ,
        &ATOM_CELL, &RUN_OFF, &RUNS,
        &CELL_OFF, &CELL_ATOMS, &CELL_X_SOA, &CELL_XJ_F32,
        &NBR, &CNT, &NBR_SLOT, &IN_CNT, &STATUS,
        &N, &N_PAD, &CAP, &GATED, &TYPE, &NTYPES
    };
    return launch_1d(slot, KMD_CELL_NBLIST_V2_RUNS_COOP_OWNER, cdiv_u32(N, 4u), 128u, stream_u64, params);
}

static int typed_limit(void) {
    const char* enabled = getenv("DPA4C_W2_TYPED_2240");
    return (enabled && !strcmp(enabled, "0")) ? 2016 : 2240;
}

// 36. cell_nblist_v2_runs_coop_typed (144 B, GATE-capable)
int dpa4c_md_launch_cell_nblist_v2_runs_coop_typed(
    uint64_t X, uint64_t SHIFTS_27, uint64_t R_LIST_SQ,
    uint64_t ATOM_CELL, uint64_t RUN_OFF, uint64_t RUNS,
    uint64_t CELL_OFF, uint64_t CELL_ATOMS, uint64_t CELL_X_SOA, uint64_t CELL_XJ_F32,
    uint64_t NBR, uint64_t CNT, uint64_t ERR, uint64_t GATE,
    uint64_t NBR_FAST, uint64_t TYPE,
    int32_t N, int32_t N_PAD, int32_t CAP, int32_t NTYPES, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (!GATE || !CELL_XJ_F32 || (CELL_XJ_F32 & 15u) || !TYPE || !NBR_FAST ||
        NBR_FAST == NBR || N_PAD < N || N > typed_limit() || NTYPES < 1 || NTYPES > 3 || CAP < 1 || CAP > 192) {
        set_err("Invalid typed scan inputs in dpa4c_md_launch_cell_nblist_v2_runs_coop_typed");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &SHIFTS_27, &R_LIST_SQ,
        &ATOM_CELL, &RUN_OFF, &RUNS,
        &CELL_OFF, &CELL_ATOMS, &CELL_X_SOA, &CELL_XJ_F32,
        &NBR, &CNT, &ERR, &GATE, &NBR_FAST, &TYPE,
        &N, &N_PAD, &CAP, &NTYPES
    };
    return launch_1d(slot, KMD_CELL_NBLIST_V2_RUNS_COOP_TYPED, cdiv_u32(N, 4u), 128u, stream_u64, params);
}

// 37. r1_wcoal (84 B, 256T, 0 B LMS, GATE-capable)
int dpa4c_md_launch_r1_wcoal(
    uint64_t X, uint64_t X_REF, uint64_t CELL, uint64_t INV_CELL,
    uint64_t ATOM_CELL, uint64_t CELL_CNT, uint64_t GATE, uint64_t REB_CNT,
    int32_t N, int32_t NX, int32_t NY, int32_t NZ, int32_t DO_WRAP, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    int64_t ncells = (int64_t)NX * (int64_t)NY * (int64_t)NZ;
    if (!GATE || !CELL_CNT || !ATOM_CELL || NX < 1 || NY < 1 || NZ < 1 || ncells < 1 || ncells > 8192) {
        set_err("Invalid inputs in dpa4c_md_launch_r1_wcoal");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &X_REF, &CELL, &INV_CELL, &ATOM_CELL, &CELL_CNT, &GATE, &REB_CNT,
        &N, &NX, &NY, &NZ, &DO_WRAP
    };
    return launch_1d(slot, KMD_R1_WCOAL, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 38. r2_scan8k (60 B, 1 CTA x 256T, NCELLS <= 8192)
int dpa4c_md_launch_r2_scan8k(
    uint64_t CELL_CNT, uint64_t CELL_OFF, uint64_t CELL_CUR,
    uint64_t ERR, uint64_t FLAG, uint64_t SLOT_ERR, uint64_t GATE,
    int32_t NCELLS, uint64_t stream_u64
) {
    if (NCELLS <= 0 || NCELLS > 8192 || !GATE || !CELL_CNT || !CELL_OFF || !CELL_CUR || !ERR || !FLAG) {
        set_err("Invalid inputs in dpa4c_md_launch_r2_scan8k (ncells=%d)", NCELLS);
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = { &CELL_CNT, &CELL_OFF, &CELL_CUR, &ERR, &FLAG, &SLOT_ERR, &GATE, &NCELLS };
    return launch_1d(slot, KMD_R2_SCAN8K, 1u, 256u, stream_u64, params);
}

// 39. r3_wcoal (72 B, 256T, 0 B LMS)
int dpa4c_md_launch_r3_wcoal(
    uint64_t X, uint64_t ATOM_CELL, uint64_t CELL_CUR, uint64_t CELL_ATOMS,
    uint64_t CELL_XJ_F32, uint64_t IN_CNT, uint64_t TYPE, uint64_t GATE,
    int32_t N, int32_t NTYPES, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (N >= (1 << 21) || !GATE || !CELL_CUR || !CELL_ATOMS || !CELL_XJ_F32 || (CELL_XJ_F32 & 15u)) {
        set_err("Invalid inputs in dpa4c_md_launch_r3_wcoal");
        return -12;
    }
    if (TYPE && (NTYPES < 1 || NTYPES > 4)) {
        set_err("Invalid NTYPES=%d in dpa4c_md_launch_r3_wcoal", NTYPES);
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &ATOM_CELL, &CELL_CUR, &CELL_ATOMS, &CELL_XJ_F32, &IN_CNT, &TYPE, &GATE,
        &N, &NTYPES
    };
    return launch_1d(slot, KMD_R3_WCOAL, cdiv_u32(N, 256u), 256u, stream_u64, params);
}

// 40. r4_epi_owner (124 B, 128T)
int dpa4c_md_launch_r4_epi_owner(
    uint64_t X, uint64_t SHIFTS_27, uint64_t R_LIST_SQ, uint64_t ATOM_CELL,
    uint64_t RUN_OFF, uint64_t RUNS, uint64_t CELL_OFF, uint64_t CELL_ATOMS,
    uint64_t CELL_XJ_F32, uint64_t NBR, uint64_t CNT, uint64_t AUX,
    uint64_t IN_CNT, uint64_t STATUS,
    int32_t N, int32_t CAP, int32_t GATED, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (N > 16384 || CAP < 1 || !AUX || !IN_CNT || !STATUS || !CELL_XJ_F32 || (CELL_XJ_F32 & 15u)) {
        set_err("Invalid inputs in dpa4c_md_launch_r4_epi_owner");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &SHIFTS_27, &R_LIST_SQ, &ATOM_CELL, &RUN_OFF, &RUNS, &CELL_OFF, &CELL_ATOMS,
        &CELL_XJ_F32, &NBR, &CNT, &AUX, &IN_CNT, &STATUS, &N, &CAP, &GATED
    };
    return launch_1d(slot, KMD_R4_EPI_OWNER, cdiv_u32(N, 4u), 128u, stream_u64, params);
}

// 41. r4_epi_typed (124 B, 128T)
int dpa4c_md_launch_r4_epi_typed(
    uint64_t X, uint64_t SHIFTS_27, uint64_t R_LIST_SQ, uint64_t ATOM_CELL,
    uint64_t RUN_OFF, uint64_t RUNS, uint64_t CELL_OFF, uint64_t CELL_ATOMS,
    uint64_t CELL_XJ_F32, uint64_t NBR, uint64_t CNT, uint64_t AUX,
    uint64_t IN_CNT, uint64_t STATUS,
    int32_t N, int32_t CAP, int32_t GATED, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (N > 16384 || N > typed_limit() || CAP < 1 || CAP > 192 || !AUX || AUX == NBR ||
        !STATUS || !CELL_XJ_F32 || (CELL_XJ_F32 & 15u)) {
        set_err("Invalid inputs in dpa4c_md_launch_r4_epi_typed");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &SHIFTS_27, &R_LIST_SQ, &ATOM_CELL, &RUN_OFF, &RUNS, &CELL_OFF, &CELL_ATOMS,
        &CELL_XJ_F32, &NBR, &CNT, &AUX, &IN_CNT, &STATUS, &N, &CAP, &GATED
    };
    return launch_1d(slot, KMD_R4_EPI_TYPED, cdiv_u32(N, 4u), 128u, stream_u64, params);
}

// 42. r4_epi_plain (124 B, 128T)
int dpa4c_md_launch_r4_epi_plain(
    uint64_t X, uint64_t SHIFTS_27, uint64_t R_LIST_SQ, uint64_t ATOM_CELL,
    uint64_t RUN_OFF, uint64_t RUNS, uint64_t CELL_OFF, uint64_t CELL_ATOMS,
    uint64_t CELL_XJ_F32, uint64_t NBR, uint64_t CNT, uint64_t AUX,
    uint64_t IN_CNT, uint64_t STATUS,
    int32_t N, int32_t CAP, int32_t GATED, uint64_t stream_u64
) {
    if (N <= 0) return 0;
    if (N >= (1 << 21) || CAP < 1 || !STATUS || !CELL_XJ_F32 || (CELL_XJ_F32 & 15u)) {
        set_err("Invalid inputs in dpa4c_md_launch_r4_epi_plain");
        return -12;
    }
    MdCtxSlot* slot = get_or_load_slot();
    if (!slot) return -11;
    void* params[] = {
        &X, &SHIFTS_27, &R_LIST_SQ, &ATOM_CELL, &RUN_OFF, &RUNS, &CELL_OFF, &CELL_ATOMS,
        &CELL_XJ_F32, &NBR, &CNT, &AUX, &IN_CNT, &STATUS, &N, &CAP, &GATED
    };
    return launch_1d(slot, KMD_R4_EPI_PLAIN, cdiv_u32(N, 4u), 128u, stream_u64, params);
}

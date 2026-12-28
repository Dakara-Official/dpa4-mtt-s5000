/* C11, one driver context per process. The current PyTorch stream owns launches. */
#include "dpa4c_train_v7_abi.h"
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stddef.h>

_Static_assert(DPA4C_V7_ABI_VERSION == 2897 && sizeof(int) == 4 && sizeof(void*) == 8, "ABI 2897");
_Static_assert(sizeof(StepRecord) == 128 && _Alignof(StepRecord) == 128 &&
               offsetof(StepRecord, step_size) == 72 && offsetof(StepRecord, label_e) == 88,
               "immutable schedule layout");
_Static_assert(DPA4C_V7_BANK_STRIDE >= DPA4C_V7_FIXED_PARAMS+128*8 &&
               DPA4C_V7_BANK_STRIDE % 32 == 0, "aligned bank planes");
_Static_assert((BANK_FLOATS-RW0_PACK)*sizeof(float) == 3072 && RW0_PACK % 4 == 0,
               "aligned RW0 pack");
_Static_assert(PARAM_COUNT == 17 && DPA4C_V7_PF_FIRST_1W == DPA4C_V7_FIT_TILES_1W+14, "owners");
_Static_assert(B_COUNT == 6 && DPA4C_V7_RAD_CTAS + 9 + 3 + DPA4C_V7_INACTIVE_CTAS <= 47,
               "six stages, 512-thread B5 grid");
_Static_assert(DPA4C_V7_NRAD == 61*16 && DPA4C_V7_INACTIVE_CTAS == 4, "256-thread B5 grid");

_Static_assert(DPA4C_V7_PF_FIRST + 9 + DPA4C_V7_W24_RAD_CAP == DPA4C_V7_W24_WAVE &&
               DPA4C_V7_B5_COMMIT(3)+1 == 81 && DPA4C_V7_B5_COMMIT(2)+1 == 77 &&
               DPA4C_V7_PF_FIRST_1W+A08_RAD+A08_PAIR == 110, "v11.6 grids");

#define INDEX(tu, name, sig, count, threads) K_##name,
#define SYMBOL(tu, name, sig, count, threads) \
    (K_##name == K_b1_a08_eff_jac || K_##name == K_b1_a08_ord_jz || K_##name == K_b2_a08_eff_jac \
     || K_##name == K_b3_a08_jac_64t || K_##name == K_b3_a08_jac_64t_base \
     || (tu) == 5 || ((tu) == 6 && K_##name >= K_b0_a08_1bar_pack_prod) || (tu) == 8 || ((tu) >= 11 && (tu) <= 13) || (tu) >= 21 \
     ? "dpa4c_train_v7_" #name : "dpa4c_v7_" #name),
#define THREADS(tu, name, sig, count, threads) threads,
#define SLOT(t, key, slot) D_##slot,
#define COUNT(t, key, slot) +1
#define CHECK(tu, name, sig, count, threads) \
    _Static_assert(0 V7_##sig(COUNT) == count && 8*(count)+24 <= DPA4C_V7_MAX_ARGS, "argument budget");
#define SLOTS(tu, name, sig, count, threads) {V7_##sig(SLOT)},
#define SIZE(tu, name, sig, count, threads) count,
V7_KERNELS(CHECK)
enum { V7_KERNELS(INDEX) FN_COUNT };
_Static_assert(K_b0_t3_djet_prod == 62 && K_b0_a08_w27_fact_prod == 73 &&
               K_b3_raw96_s8_djet_eppf_nofence_prod == 81 && K_canonicalize == 83 &&
               K_b4_a08_w6_xor16_prod == 93 && K_b0_g06_w6_p_prod == 94 &&
               K_b4_g06_o_prod == 100 && K_b4_a08_ai_fast_ilp_v2_96_prod == 103 &&
               K_b5_a01_u4_ilp_v2_prod == 114 && K_b23_g06_ilp_v2_prod == 115 &&
               K_b1_a08_rp_v16_prod == 116 && K_b3_a08_rpcache_0bar_ilp_v2_80_prod == 117 &&
               K_b1_g06_rp_ilp_v2_prod == 118 && K_b0_a08_ag4_prod == 119 &&
               K_b4_a08_ag4_prod == 120 && K_b1_a08_ag4_prod == 121 &&
               K_b3_a08_ag4_prod == 122 && K_b5_a01_lead_prod == 128 &&
               K_b0_g06_ag5_prod == 129 && K_b5_g06_ag5_prod == 132 &&
               K_b0_a08_al3_prod == 133 && K_b4_a08_al3_prod == 135 && FN_COUNT == 136 &&
               D_U_REV == 47 && D_ENV_EDGE == 72 && D_AS4_INCIDENCE == 73 &&
               D_AS5_MAIL == 74 && D_AL3_LINK == 77 && D_COUNT == 78, "kernel and slot roster");
static const char *const names[FN_COUNT] = {V7_KERNELS(SYMBOL)};
static const unsigned blocks[FN_COUNT] = {V7_KERNELS(THREADS)};
static const unsigned char order[FN_COUNT][(DPA4C_V7_MAX_ARGS-24)/8] = {V7_KERNELS(SLOTS)};
static const int counts[FN_COUNT] = {V7_KERNELS(SIZE)};

typedef int (*GetCtx)(void **);
typedef int (*Load)(void **, const char *);
typedef int (*GetFn)(void **, void *, const char *);
typedef int (*Launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned,
                      unsigned, unsigned, void *, void **, void **);

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local char error[512];
static void *driver, *module, *context, *fn[FN_COUNT];
static GetCtx current;
static Launch launch;

static int failed(const char *where, int rc) {
    snprintf(error, sizeof(error), "%.400s failed (rc=%d)", where, rc);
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
    if (!path || !*path) return failed("empty mubin path", -4);
    if (context) return context == ctx ? 0 : failed("context mismatch", -3);
    rc = load(&module, path);
    if (rc || !module) return failed("muModuleLoad", rc);
    for (int k = 0; k < FN_COUNT; ++k) {
        rc = lookup(&fn[k], module, names[k]);
        if (rc || !fn[k]) return failed(names[k], rc);
    }
    context = ctx;
    return 0;
}

int dpa4c_v7_init(const char *path, int abi) {
    if (abi != DPA4C_V7_ABI_VERSION) return failed("ABI mismatch", -5);
    pthread_mutex_lock(&lock);
    int rc = load_module(path);
    pthread_mutex_unlock(&lock);
    return rc;
}

const char *dpa4c_v7_error(void) { return error; }

int dpa4c_v7_canonicalize(const uint64_t *slots, int n_params, void *stream) {
    enum { nargs = 0 V7_CANON(COUNT), grid = (DPA4C_V7_CANON_PARAMS+255)/256 };
    _Static_assert(nargs == 11 && grid == 117 && DPA4C_V7_CANON_PARAMS == 29809, "display ABI");
    void *ctx = NULL, *args[nargs];
    if (!context || current(&ctx) || ctx != context) return failed("context", -6);
    if (!slots || ((uintptr_t)slots & 7u) || n_params != DPA4C_V7_CANON_PARAMS)
        return failed("canonicalize arguments", -7);
    for (int j = 0; j < nargs; ++j) {
        const uint64_t *p = &slots[order[K_canonicalize][j]];
        if (!*p || (*p & 3u)) return failed("canonicalize pointer", -10);
        args[j] = (void *)p;
    }
    int rc = launch(fn[K_canonicalize], grid, 1, 1, blocks[K_canonicalize], 1, 1, 0, stream, args, NULL);
    return rc ? failed(names[K_canonicalize], rc) : 0;
}

/* Only the host sees this pointer list. muLaunchKernel copies each argument
 * by value during capture. Prefixes and GRAD_ONLY never change source bank. */
int dpa4c_v7_launch(const uint64_t *slots, int n, int p1, int tiles, int offset, int mode, int p5,
                    int first, int end, int repeats, int slices, int axis3, int cap,
                    int work_tiles, int planned, int limit, int oct8_degree, int pitch,
                    int twinplan, int max_jobs, int use_a08_rad_split, int v11, int edge_plane,
                    int pub_tiles, void *stream) {
    void *ctx = NULL;
    if (!context || current(&ctx) || ctx != context) return failed("context", -6);
    // A diagnostic B4/B5 tail can read gradients from a production B0..B3 snapshot.
    const int grad_tail = first == B4 && mode == (GRAD_ONLY | SAVE_GRAD);
    if (mode & ~(GRAD_ONLY | CACHE_ONLY | SAVE_GRAD | RAD_ONLY | FIT_ONLY | PAIR_ONLY |
                 STOP_MOM | STOP_RO | STOP_FIT | STOP_REV))
        return failed("unknown launch flags", -7);
    if (!slots || ((uintptr_t)slots & 7u) || ((slots[D_RECORDS] | slots[D_SNAP]) & 127u) ||
        n <= 0 || n > DPA4C_V7_MAX_N || p1 < 1 || p1 > 3 ||
        tiles < 1 || tiles > INT32_MAX/(8*DPA4C_V7_TAPE_STRIDE) ||
        work_tiles < tiles || work_tiles > INT32_MAX/DPA4C_V7_PRAD_STRIDE ||
        p5 < p1 || p5 > 32*DPA4C_V7_INACTIVE_CTAS || (slices != 4 && slices != 8) ||
        (cap != 32 && cap != 64 && cap != 96) || (slices == 4 && cap != 32) ||
        (unsigned)axis3 > 1 || (unsigned)planned > 1 || (unsigned)twinplan > 1 ||
        (unsigned)use_a08_rad_split > 1 || (v11 != 0 && v11 != 4 && v11 != 5 && v11 != 6 && v11 != 7 && v11 != 8 && v11 != 9 && v11 != 10 && v11 != 11 && v11 != 21) ||
        (twinplan && (slices != 8 || n <= 16 || p1 < 2)) ||
        (oct8_degree ? (!planned || n <= 16 || oct8_degree <= 32 || oct8_degree > 96 ||
                        pitch < oct8_degree || pitch > INT32_MAX/3 || pitch % 32) : pitch != 0) ||
        (planned ? (slices != 8 || axis3 != (!oct8_degree && cap == 32)) : (slices == 8 && cap != 96)) ||
        first < 0 || first >= end || end > B_COUNT || repeats < 1 ||
        offset < 0 || limit < 0 || offset > INT32_MAX-repeats ||
        (end == B_COUNT && (offset != 0 || (first != B0 && repeats != 1))) ||
        ((mode & (GRAD_ONLY | SAVE_GRAD)) && (end != B_COUNT || (first != B0 && !grad_tail))) ||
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
    const int wide = slices == 8 && n <= 16;
    const int owners = wide ? DPA4C_V7_PF_FIRST_1W : DPA4C_V7_PF_FIRST;
    const int pairs = p1*p1;
    // Split A08 has one B1 job per directed pair. The unsplit fallback
    // retains the certified half-job list and its own grid bound.
    const int jac = max_jobs >= 0;
    const int radial = use_a08_rad_split && jac && work_tiles <= A08_RAD_TILES;
    const int wide_b5 = !wide && work_tiles >= 384;
    const int a08 = jac && radial && wide && !twinplan && !oct8_degree;
    const int g06 = !wide && !wide_b5 && planned && twinplan && cap == 32 && p1 == 2 && !oct8_degree;
    // Keep the original pool maximum for control dispatch and the overflow check.
    const int raw3 = planned && twinplan && cap == 96 && p1 == 3 && oct8_degree > 64;
    const int adaptive = v11 && raw3 && work_tiles <= 2*DPA4C_V7_W24_RAD_CAP;
    const int a01 = raw3 && (wide_b5 || adaptive);
    const int five = v11 && a08;
    const int prod = v11 && !mode;
    // A missing or oversized flat plan must switch the entire G06 graph to v10.4.
    const int flat_plan = g06 && edge_plane >= tiles*8 && edge_plane <= 65535 &&
                     !(edge_plane % 32) && pub_tiles >= tiles && pub_tiles <= DPA4C_V7_FLAT_CTAS &&
                     slots[D_PUBLICATION] && slots[D_PUBLICATION] != slots[D_STEP] &&
                     !(slots[D_PUBLICATION] & 15u);
    if (grad_tail && !(v11 && (adaptive || flat_plan || five)))
        return failed("invalid gradient tail", -15);
    const int flat = prod && flat_plan;
    const int compact = flat || (prod && adaptive);
    // v11 is the minor version. 0=v10.4, 6=frozen v13, 7=frozen v14 0-ULP, 8=frozen v15 0-ULP, 9=v16 0-ULP, 10=frozen v16 (+G06 w7h B0), 11=v17 (+W26 G06 B1->B23 RoF1Persist 0-ULP + A08 B1->B3 RoF1Persist 0-Bar Hoist), 21=A08 Q2 alias.
    const int native = five && prod && v11 >= 5 && slots[D_NAT_PUB] != slots[D_STEP];
    const int v14_a01_g06 = (v11 == 7 || v11 == 8 || v11 == 9 || v11 == 10 || v11 == 11);
    const int v15_a01_g06 = (v11 == 8 || v11 == 9 || v11 == 10 || v11 == 11);
    const int v16_a01_g06 = ((v11 == 9 || v11 == 10 || v11 == 11) && compact && !five && !jac && !mode && first == B0);
    const int v16_g06_w7hb0 = ((v11 == 10 || v11 == 11) && v16_a01_g06 && flat);
    const int v17_g06_b23 = (v11 == 11 && v16_a01_g06 && flat && end >= B4);
    const int v14_a08 = five && (v11 == 7 || v11 == 8 || v11 == 9 || v11 == 10 || v11 == 11 || v11 == 21);
    const int v15_a08 = five && (v11 == 8 || v11 == 9 || v11 == 10 || v11 == 11);
    const int v16_a08 = five && (v11 == 9 || v11 == 10 || v11 == 11);
    const int four = v14_a08 && prod;
    const int v17_a08_rp = (v11 == 11 && native && four && !mode && first == B0 && end >= B4);
    const int v17_a08_ag4 = (v17_a08_rp && end == B_COUNT &&
                             slots[D_AS4_INCIDENCE] && slots[D_AS4_INCIDENCE] != slots[D_STEP] &&
                             !(slots[D_AS4_INCIDENCE] & 15u));
    const int v18_g06_ag5 = (v17_g06_b23 && end == B_COUNT &&
                             slots[D_AS5_MAIL] && slots[D_AS5_MAIL] != slots[D_STEP] &&
                             slots[D_AS5_INCIDENCE] && slots[D_AS5_INCIDENCE] != slots[D_STEP] &&
                             slots[D_AS5_CENTERS] && slots[D_AS5_CENTERS] != slots[D_STEP] &&
                             slots[D_EP_PLAN] && slots[D_EP_PLAN] != slots[D_STEP] &&
                             slots[D_EP_TYPE] && slots[D_EP_TYPE] != slots[D_STEP] &&
                             slots[D_RAD_FACT] && slots[D_RAD_FACT] != slots[D_STEP] &&
                             slots[D_PRAD_BASE] == slots[D_PRAD] &&
                             slots[D_ENERGY] == slots[D_ATOM_E] + 160u * sizeof(double) &&
                             slots[D_GE] == slots[D_ATOM_E] + 162u * sizeof(double) &&
                             slots[D_FORCE] == slots[D_ATOM_E] + 164u * sizeof(double) &&
                             !((slots[D_AS5_MAIL] | slots[D_AS5_INCIDENCE] | slots[D_AS5_CENTERS] |
                                slots[D_EP_PLAN] | slots[D_EP_TYPE] | slots[D_RAD_FACT]) & 15u));
    const int v18_a08_al3 = (v17_a08_ag4 &&
                             slots[D_AL3_LINK] && slots[D_AL3_LINK] != slots[D_STEP] &&
                             !(slots[D_AL3_LINK] & 15u));
    // A01 selects one layout for the whole graph. Preserve the v16 path for
    // probes, incomplete launches and any pool without the optional A01 tables.
    const int lead = v11 == 11 && v16_a01_g06 && adaptive && end == B_COUNT && pitch >= 800 &&
                     pub_tiles >= tiles && pub_tiles <= 2*DPA4C_V7_W24_RAD_CAP &&
                     slots[D_PUBLICATION] && slots[D_PUBLICATION] != slots[D_STEP] &&
                     slots[D_NAT_ROWS] && slots[D_NAT_ROWS] != slots[D_STEP] &&
                     slots[D_NAT_PAIR] && slots[D_NAT_PAIR] != slots[D_STEP] &&
                     slots[D_JET_NAT] && slots[D_JET_NAT] != slots[D_STEP] &&
                     slots[D_JET_NAT] != slots[D_C_TILE] &&
                     slots[D_PRAD_BASE] && slots[D_PRAD_BASE] != slots[D_STEP] &&
                     slots[D_PRAD_BASE] != slots[D_RAD_TAPE] &&
                     !((slots[D_PUBLICATION] | slots[D_NAT_ROWS] | slots[D_NAT_PAIR] |
                        slots[D_JET_NAT] | slots[D_PRAD_BASE]) & 15u);
    const int radial0 = (flat || lead) ? pub_tiles : five ? work_tiles : tiles;
    const int g0 = mode == CACHE_ONLY ? pairs :
                   (end == B1 && profile == RAD_ONLY ? tiles : pairs+radial0);
    // Only a flags=0 production triple shares the edge pitch. Every other
    // B0/B1/B3 sequence, including STOP prefixes, shares the radius pitch.
    if (compact && (edge_plane < tiles*8 || edge_plane < pitch ||
                    edge_plane > 65536 || edge_plane % 32))
        return failed("invalid direct JET pitch", -13);
    if (jac && (!planned || n > A08_PAD || p1 != 2 || cap != 64 || max_jobs > A08_MAX_PAIRS ||
                !slots[a08 ? D_PAIR_ROWS : D_HALF_JOBS] || !slots[D_EFF_STATIC] ||
                !slots[D_EFF_PLAN] || !slots[D_EFF_JAC]))
        return failed("invalid effective Jacobian plan", -10);
    if (five && first == B5) return failed("no separate A08 B5", -11);
    const int extra = jac ? (max_jobs+A08_PAIRS_CTA-1)/A08_PAIRS_CTA : 0;
    // B0 supplies factors even to diagnostic B3/B4. Only B1 STOP needs the
    // generic ordered-Jacobian kernel with its component fences intact.
    if (five) {
        const uint64_t plane = (uint64_t)tiles*8*sizeof(float);
        if (slots[D_RAD_TAPE] != slots[D_JET16]+plane*DPA4C_V7_JET_STRIDE ||
            slots[D_J_Z] != slots[D_RAD_TAPE]+plane*DPA4C_V7_TAPE_STRIDE ||
            slots[D_EFF_JAC] != slots[D_J_Z]+A08_EFF*sizeof(float) ||
            slots[D_RAD_FACT] != slots[D_J_Z]+A08_FACT*sizeof(float))
            return failed("invalid A08 factor arena", -12);
        if (native && (slots[D_JET_NAT] != slots[D_Z]+(A_Q-16*A08_NAT_PLANE)*sizeof(float) ||
                       slots[D_NAT_ROWS] == slots[D_STEP] ||
                       (max_jobs && slots[D_NAT_PAIR] == slots[D_STEP])))
            return failed("invalid A08 native JET layout", -14);
        if (four && (slots[D_ENERGY] != slots[D_ATOM_E]+16*sizeof(double) ||
                     slots[D_GE] != slots[D_ATOM_E]+18*sizeof(double) ||
                     slots[D_FORCE] != slots[D_ATOM_E]+20*sizeof(double)))
            return failed("invalid A08 FP64 output arena", -16);
    }
    if (compact && !g06 && v15_a01_g06 && slots[D_ENV_EDGE] == slots[D_STEP])
        return failed("missing A01 ENV_EDGE buffer", -17);
    const int rad4 = five ? A08_RAD : adaptive ? DPA4C_V7_W24_RAD_CAP : work_tiles;
    const int pair4 = five ? A08_PAIR : pairs;
    const int owners4_eff = (v16_a08 && prod && end == B_COUNT) ? DPA4C_V7_PF_FIRST : owners;
    const int g4 = profile == RAD_ONLY ? rad4 : profile == FIT_ONLY ? owners4_eff :
                   profile == PAIR_ONLY ? pair4 : owners4_eff+pair4+rad4;
    const int b5 = compact ? (g06 ? (v16_a01_g06 ? K_b5_g06_coal61_ilp_v2_prod :
                                     v14_a01_g06 ? K_b5_g06_rw0pack_t2 : K_b5_w25_warp_t2) :
                                    (v16_a01_g06 ? K_b5_a01_u4_ilp_v2_prod : K_b5_w25_coal_t3)) :
                   a08 ? K_b5_1w_t2 : g06 ? (v14_a01_g06 ? K_b5_g06_rw0pack_diag_t2 : K_b5_wide61_64s_t2) :
                   (wide_b5 || adaptive ? K_b5_wide61_64s_t1 : wide ? K_b5_1w_t1 : K_b5_t1) + p1 - 1;
    const int g5 = five ? 0 : compact ? DPA4C_V7_B5_COMMIT(p1)+1 :
                   (wide_b5 || adaptive || g06 ? 61 + 8*p1 : DPA4C_V7_RAD_CTAS + p1)
                   + 9 + DPA4C_V7_INACTIVE_CTAS;
    int grid[B_COUNT] = {g0, n+extra, jac ? 3*n+1 : n+1,
                         n+(radial ? A08_RAD_COMPANIONS : 0), g4, g5};
    const int split = p1 == 2;
    const int plan_id = cap/32-1;
    // Repeated images can make the raw force CSR longer than the folded plan.
    int plan_stride = 8+2*cap;
    const int b1 = oct8_degree ? K_b1_oct8_raw_single_base :
                   planned ? K_b1_plan32_s8+2*plan_id : slices == 4 ? K_b1_s4 : K_b1_s8;
    const int b2 = oct8_degree ? (oct8_degree <= 64 ? K_b2_single64 : K_b2_single96) :
                   planned ? K_b2_axis3_plan32_base+plan_id : axis3 ? K_b2_axis3 : K_b2_w128;
    int kernels[B_COUNT] = {
        native ? (v17_a08_ag4 ? K_b0_a08_ag4_prod :
                  v16_a08 ? K_b0_a08_ilp_v2_60_prod :
                  v14_a08 ? K_b0_a08_1bar_pack_prod : K_b0_a08_w28_nat_prod) :
        compact ? (flat ? ((v16_a01_g06 && !v16_g06_w7hb0) ? K_b0_g06_ilp_v2_prod :
                           v15_a01_g06 ? K_b0_g06_w6_p_prod :
                           v14_a01_g06 ? K_b0_g06_rw0pack_prod : K_b0_t2_flat_djet_prod) :
                          (v14_a01_g06 ? K_b0_a01_1bar_prod : K_b0_t3_djet_prod)) :
        five ? (end == B1 && profile == RAD_ONLY ? K_b0_t2 : K_b0_a08_w27_fact_prod) :
        a08 ? K_b0_t2_clear : K_b0_t1+p1-1,
        native ? (v17_a08_ag4 ? K_b1_a08_ag4_prod :
                  v17_a08_rp ? K_b1_a08_rp_v16_prod : K_b1_a08_w28_nat_prod) :
        five && !(stop && end == B2) ? K_b1_a08_w27_nofact_prod :
        compact ? (g06 ? (v17_g06_b23 ? K_b1_g06_rp_ilp_v2_prod :
                          v16_a01_g06 ? K_b1_g06_ilp_v2_prod :
                          v15_a01_g06 ? K_b1_g06_o_prod : K_b1_plan32_s8_t2_djet_prod) :
                         (v16_a01_g06 ? K_b1_a01_ilp_prod :
                          v15_a01_g06 ? K_b1_a01_pkt_round4_prod :
                          v14_a01_g06 ? K_b1_a01_s6h_prod : K_b1_oct8_raw_single_djet_prod)) :
        a08 ? K_b1_a08_ord_jz : g06 ? K_b1_plan32_s8_t2 : a01 ? K_b1_oct8_raw_single :
        jac ? K_b1_a08_eff_jac : b1+split,
        jac ? K_b2_a08_eff_jac : g06 ? (v16_a01_g06 ? K_b2_g06_ilp_prod : K_b2_axis3_plan32) :
        (v16_a01_g06 ? K_b2_a01_ilp_prod : b2),
        five ? (four ? (v17_a08_ag4 ? K_b3_a08_ag4_prod :
                        v17_a08_rp ? K_b3_a08_rpcache_0bar_ilp_v2_80_prod :
                        v16_a08 ? K_b3_a08_ilp_v2_80_prod : K_b3_a08_4l_q2_prod) :
                prod ? K_b3_a08_w27_combo_prod : K_b3_a08_w26_pre_v4_diag) :
        compact && v11 >= 6 ? (g06 ? (v17_g06_b23 ? K_b23_g06_ilp_v2_prod :
                                      v16_a01_g06 ? K_b3_g06_ilp_v2_prod :
                                      v15_a01_g06 ? K_b3_g06_r64_pre_prod : K_b3_plan32_s8_t2_djet_nofence_prod) :
                                     (v16_a01_g06 ? K_b3_a01_ilp_v2_prod :
                                      v15_a01_g06 ? K_b3_a01_r64_pkt_prod : K_b3_raw96_s8_djet_eppf_nofence_prod)) :
        compact ? (g06 ? K_b3_plan32_s8_t2_djet_prod : K_b3_raw96_s8_djet_eppf_prod) :
        a08 ? K_b3_a08_jac_64t : g06 ? K_b3_plan32_s8_t2 : a01 ? K_b3_raw96_s8 :
        jac ? K_b3_a08_jac_64t_base :
        oct8_degree > 0 && cap == 96 ? K_b3_raw96_s8_base+split :
        (planned ? K_b3_plan32_s8+2*plan_id : slices == 4 ? K_b3_s4 : K_b3_cap96_s8)+split,
        five ? (v17_a08_ag4 ? K_b4_a08_ag4_prod :
                v16_a08 ? (prod && end == B_COUNT ? K_b4_a08_ai_fast_ilp_v2_96_prod : K_b4_a08_w26_pack_diag) :
                v15_a08 ? (prod && end == B_COUNT ? K_b4_a08_w6_xor16_prod : K_b4_a08_w26_pack_diag) :
                v14_a08 ? (prod && end == B_COUNT ? K_b4_a08_w26_pack_prod : K_b4_a08_w26_pack_diag) :
                          (prod && end == B_COUNT ? K_b4_a08_w26_v4_prod : K_b4_a08_w26_v4_diag)) :
        adaptive ? (prod ? (v16_a01_g06 ? K_b4_a01_ilp_v2_prod :
                            v15_a01_g06 ? K_b4_a01_fitpre_prod : K_b4_w24_adapt_8_16_prod) : K_b4_w24_adapt_8_16) :
        flat ? (v16_a01_g06 ? K_b4_g06_ilp_prod :
                v15_a01_g06 ? K_b4_g06_o_prod : K_b4_twin_t2_prod) :
        a08 ? K_b4_s8_1w_rad_split :
        twinplan ? (split ? K_b4_twin_t2 : K_b4_twin_t3) :
        wide ? K_b4_s8_1w : slices == 4 ? K_b4_s4 : K_b4_s8,
        b5
    };
    if (lead) {
        kernels[B0] = K_b0_a01_lead_prod;
        kernels[B1] = K_b1_a01_lead_prod;
        kernels[B2] = K_b2_a01_lead_prod;
        kernels[B3] = K_b3_a01_lead_prod;
        kernels[B4] = K_b4_a01_lead_prod;
        kernels[B5] = K_b5_a01_lead_prod;
    }
    if (v18_g06_ag5) {
        grid[B0] = pairs + n;
        grid[B3] = n + (work_tiles + 2) / 3;
        grid[B4] = 317;
        kernels[B0] = K_b0_g06_ag5_prod;
        kernels[B3] = K_b3_g06_ag5_prod;
        kernels[B4] = K_b4_g06_ag5_prod;
    }
    if (v18_a08_al3) {
        grid[B0] = 2*n + 4 + (work_tiles + 3)/4;
        grid[B3] = n + 16;
        grid[B4] = 164;
        kernels[B0] = K_b0_a08_al3_prod;
        kernels[B3] = K_b3_a08_al3_prod;
        kernels[B4] = K_b4_a08_al3_prod;
    }
    // end==B5 is a non-committing prefix even on the five-launch or G06 3L path.
    const int stop_at = (five || v18_g06_ag5) && end == B_COUNT ? B5 : end;
    // The runtime K stride keeps the two K halves in separate B128 loads.
    int p2, p3, p4, k4 = 4;
    void *args[B_COUNT][(DPA4C_V7_MAX_ARGS-24)/8+6];
    for (int k = first; k < stop_at; ++k) {
        if ((four || v17_g06_b23 || lead) && k == B2) continue;
        if ((v18_g06_ag5 || v18_a08_al3) && k == B1) continue;
        const int id = kernels[k];
        void **a = args[k];
        for (int j = 0; j < counts[id]; ++j) {
            int slot = order[id][j];
            // PRAD_BASE belongs to disjoint A01 and A08 modes. Only a full
            // A01 update binds the larger B0/B4 row in place of RAD_TAPE.
            if (lead && slot == D_RAD_TAPE) slot = D_PRAD_BASE;
            if (planned && !jac && slot == D_REC) slot = D_PLAN;
            if (native && k <= B1) {
                if (slot == D_PUBLICATION) slot = D_NAT_PUB;
                if (slot == D_JET16) slot = D_JET_NAT;
                if (slot == D_TILE_GRP) slot = D_NAT_ROWS;
                if (slot == D_REC) slot = D_NAT_PAIR;
            }
            if (!slots[slot] || (slots[slot] & 15u)) return failed("device pointer", -10);
            *a++ = (void *)&slots[slot];
        }
        *a++ = jac && (k == B1 || k == B3) ? &n :
               oct8_degree && (k == B1 || k == B2) ? &pitch : &limit;
        *a++ = &p1; *a++ = &p2;
        *a++ = (five || v18_g06_ag5) && k == B3 ? &k4 :
               v18_a08_al3 && k == B0 ? &n :
               oct8_degree && k == B1 ? &plan_stride : &p3;
        *a++ = &p4; *a = &p5;
    }
    for (int s = 0; s < repeats; ++s) {
        p3 = offset + (end == B_COUNT ? 0 : s);
        for (int k = first; k < stop_at; ++k) {
            if ((four || v17_g06_b23 || lead) && k == B2) continue;
            if ((v18_g06_ag5 || v18_a08_al3) && k == B1) continue;
            const int id = kernels[k];
            p2 = k == B2 ? n : native && k <= B1 ? A08_NAT_PLANE :
                 compact && k <= B3 ? edge_plane : tiles*8;
            p4 = (stop || profile) && k != end-1 ? 0 : mode;
            if (five && k == B4 && end == B5) p4 |= A08_PREFIX;
            int rc = launch(fn[id], (unsigned)grid[k], 1, 1, blocks[id], 1, 1, 0,
                            stream, args[k], NULL);
            if (rc) return failed(names[id], rc);
        }
    }
    return 0;
}

int dpa4c_v7_launch_g06_3l_dyn(const uint64_t *slots, const int32_t *n_arr,
                               const int32_t *wt_arr, int start_step, int count,
                               int n_pad, int max_wt, int limit, int edge_plane,
                               int p5, void *stream) {
    void *ctx = NULL;
    if (!context || current(&ctx) || ctx != context) return failed("context", -6);
    if (!slots || ((uintptr_t)slots & 7u) || ((slots[D_RECORDS] | slots[D_SNAP]) & 127u) ||
        !n_arr || !wt_arr || count <= 0 || limit < 0 ||
        n_pad <= 0 || n_pad > DPA4C_V7_MAX_N || max_wt <= 0 ||
        edge_plane <= 0 || edge_plane > 65535 || (edge_plane % 32) ||
        p5 < 2 || p5 > 32 * DPA4C_V7_INACTIVE_CTAS ||
        slots[D_PRAD_BASE] != slots[D_PRAD] ||
        slots[D_ENERGY] != slots[D_ATOM_E] + 160u * sizeof(double) ||
        slots[D_GE] != slots[D_ATOM_E] + 162u * sizeof(double) ||
        slots[D_FORCE] != slots[D_ATOM_E] + 164u * sizeof(double))
        return failed("invalid g06 3l dyn arguments", -7);
    const int ids[3] = {K_b0_g06_ag5_prod, K_b3_g06_ag5_prod, K_b4_g06_ag5_prod};
    int p1 = 2, p2 = edge_plane, p3_0 = 0, p3_k4 = 4, p4 = 0;
    void *args[3][(DPA4C_V7_MAX_ARGS-24)/8+6];
    for (int k = 0; k < 3; ++k) {
        const int id = ids[k];
        void **a = args[k];
        for (int j = 0; j < counts[id]; ++j) {
            const int slot = order[id][j];
            if (!slots[slot] || (slots[slot] & 15u)) return failed("device pointer", -10);
            *a++ = (void *)&slots[slot];
        }
        *a++ = &limit;
        *a++ = &p1;
        *a++ = &p2;
        *a++ = (k == 1) ? &p3_k4 : &p3_0;
        *a++ = &p4;
        *a = &p5;
    }
    for (int s = 0; s < count; ++s) {
        int idx = start_step + s;
        if (idx < 0) idx = 0;
        if (idx > limit) idx = limit;
        int nr = (int)n_arr[idx];
        int wt = (int)wt_arr[idx];
        if (nr <= 0 || nr > n_pad) nr = n_pad;
        if (wt <= 0 || wt > max_wt) wt = max_wt;
        const unsigned g[3] = {(unsigned)(4 + nr), (unsigned)(nr + (wt + 2) / 3), 317u};
        for (int k = 0; k < 3; ++k) {
            const int id = ids[k];
            int rc = launch(fn[id], g[k], 1u, 1u, blocks[id], 1u, 1u, 0u,
                            stream, args[k], NULL);
            if (rc) return failed(names[id], rc);
        }
    }
    return 0;
}

int dpa4c_v7_launch_a01_5l_dyn(const uint64_t *slots, const int32_t *n_arr,
                               const int32_t *pub_arr, const int32_t *wt16_arr,
                               int start_step, int count, int n_pad, int max_pub,
                               int max_tiles, int limit, int edge_plane, int p5,
                               void *stream) {
    void *ctx = NULL;
    if (!context || current(&ctx) || ctx != context) return failed("context", -6);
    if (!slots || ((uintptr_t)slots & 7u) || ((slots[D_RECORDS] | slots[D_SNAP]) & 127u) ||
        !n_arr || !pub_arr || !wt16_arr || count <= 0 || limit < 0 ||
        n_pad <= 0 || n_pad > DPA4C_V7_MAX_N ||
        max_tiles < 1 || max_pub < max_tiles || max_pub > 2 * DPA4C_V7_W24_RAD_CAP ||
        edge_plane <= 0 || edge_plane > 65535 || (edge_plane % 32) ||
        p5 < 3 || p5 > 32 * DPA4C_V7_INACTIVE_CTAS ||
        !slots[D_PUBLICATION] || slots[D_PUBLICATION] == slots[D_STEP] ||
        !slots[D_NAT_ROWS] || slots[D_NAT_ROWS] == slots[D_STEP] ||
        !slots[D_NAT_PAIR] || slots[D_NAT_PAIR] == slots[D_STEP] ||
        !slots[D_JET_NAT] || slots[D_JET_NAT] == slots[D_STEP] ||
        slots[D_JET_NAT] == slots[D_C_TILE] ||
        !slots[D_PRAD_BASE] || slots[D_PRAD_BASE] == slots[D_STEP] ||
        slots[D_PRAD_BASE] == slots[D_RAD_TAPE] ||
        ((slots[D_PUBLICATION] | slots[D_NAT_ROWS] | slots[D_NAT_PAIR] |
          slots[D_JET_NAT] | slots[D_PRAD_BASE]) & 15u))
        return failed("invalid a01 5l dyn arguments", -7);
    const int ids[5] = {
        K_b0_a01_lead_prod, K_b1_a01_lead_prod, K_b3_a01_lead_prod,
        K_b4_a01_lead_prod, K_b5_a01_lead_prod,
    };
    int p1 = 3, p2_edge = edge_plane, p2_tile = max_tiles * 8, p3 = 0, p4 = 0;
    void *args[5][(DPA4C_V7_MAX_ARGS-24)/8+6];
    for (int k = 0; k < 5; ++k) {
        const int id = ids[k];
        void **a = args[k];
        for (int j = 0; j < counts[id]; ++j) {
            int slot = order[id][j];
            if (slot == D_RAD_TAPE) slot = D_PRAD_BASE;
            if (!slots[slot] || (slots[slot] & 15u)) return failed("device pointer", -10);
            *a++ = (void *)&slots[slot];
        }
        *a++ = &limit;
        *a++ = &p1;
        *a++ = (k < 3) ? &p2_edge : &p2_tile;
        *a++ = &p3;
        *a++ = &p4;
        *a = &p5;
    }
    const unsigned g5 = (unsigned)(DPA4C_V7_B5_COMMIT(3) + 1);
    for (int s = 0; s < count; ++s) {
        int idx = start_step + s;
        if (idx < 0) idx = 0;
        if (idx > limit) idx = limit;
        int nr = (int)n_arr[idx];
        int pt = (int)pub_arr[idx];
        int wt = (int)wt16_arr[idx];
        if (nr <= 0 || nr > n_pad) nr = n_pad;
        if (pt < 0 || pt > max_pub) pt = max_pub;
        if (wt < 0 || wt > DPA4C_V7_W24_RAD_CAP) wt = DPA4C_V7_W24_RAD_CAP;
        const unsigned g[5] = {
            (unsigned)(9 + pt),
            (unsigned)nr,
            (unsigned)nr,
            (unsigned)(DPA4C_V7_PF_FIRST + 9 + wt),
            g5,
        };
        for (int k = 0; k < 5; ++k) {
            const int id = ids[k];
            int rc = launch(fn[id], g[k], 1u, 1u, blocks[id], 1u, 1u, 0u,
                            stream, args[k], NULL);
            if (rc) return failed(names[id], rc);
        }
    }
    return 0;
}

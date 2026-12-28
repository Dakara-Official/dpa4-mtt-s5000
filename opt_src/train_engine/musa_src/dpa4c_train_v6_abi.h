#ifndef DPA4C_V6_ABI_H
#define DPA4C_V6_ABI_H
#include <stdint.h>

#define DPA4C_V6_ABI_VERSION 2640
#define DPA4C_V6_MAX_N 160
#define DPA4C_V6_INACTIVE_CTAS 4
#define DPA4C_V6_R_TILE 8
#define DPA4C_V6_NRAD 976
#define DPA4C_V6_PRAD_STRIDE 992
#define DPA4C_V6_FIT_TILES 102
#define DPA4C_V6_PF_FIRST 116
#define DPA4C_V6_RAD_CTAS 31
#define DPA4C_V6_FINAL_STATUS 116
#define DPA4C_V6_NSTATUS 117
#define DPA4C_V6_STAGE_STRIDE 112
#define DPA4C_V6_PF_STRIDE 176
#define DPA4C_V6_JET_STRIDE 16
#define DPA4C_V6_TAPE_STRIDE 128
#define DPA4C_V6_PACK_STRIDE 50688

enum DPA4C_V6Kernel {
    B0 = 0, B1 = 1, B2 = 2, B3 = 3, B4 = 4, B5 = 5, B_COUNT = 6
};

/* Seven arguments (32 bytes). p0..p5 = N_pad, T, max_tiles, schedule offset,
 * flags and number of global embedding rows. The offset is for graph prefixes. */
enum DPA4C_V6Flags {
    GRAD_ONLY = 1, CACHE_ONLY = 2, SAVE_GRAD = 4,
    /* B0 radial timing or final B4 family in a diagnostic prefix. */
    RAD_ONLY = 8, FIT_ONLY = 16, PAIR_ONLY = 32,
    /* Inclusive B1/B3 prefix timings. No Adam commit. */
    STOP_MOM = 64, STOP_RO = 128, STOP_FIT = 256, STOP_REV = 512
};

/* Each entry points to one contiguous allocation. All frame-local indices
 * are relative to frame offsets in META. No pointers into temporary tensors. */
enum DPA4C_V6Slot {
    D_P0 = 0, D_P1 = 1, D_M0 = 2, D_M1 = 3, D_V0 = 4, D_V1 = 5,
    D_GRAD = 6, D_PACK0 = 7, D_PACK1 = 8, D_OFF = 9, D_TYPE_IDS = 10,
    D_MEAN = 11, D_INVS = 12, D_BIAS = 13, D_STEP = 14, D_NF = 15,
    D_BANK = 16, D_SNAP = 17, D_STATUS = 18, D_FRAMES = 19,
    D_SCHED = 20, D_META = 21, D_TYPE = 22, D_LABEL_E = 23, D_LABEL_F = 24,
    D_ROWS = 25, D_REC = 26, D_C_TILE = 27, D_KP = 28, D_DIV = 29, D_CS = 30,
    D_GRP_R = 31, D_GRP_PTR = 32, D_JET16 = 33, D_PF = 34,
    D_Z = 35, D_MOM = 36, D_G_RED = 37, D_G_DESC = 38, D_FIT = 39,
    D_ATOM_E = 40, D_ENERGY = 41, D_FORCE = 42, D_GE = 43, D_Q = 44,
    D_TG = 45, D_PRO = 46, D_PPF = 47, D_PRAD = 48, D_RAD_TAPE = 49,
    D_C = 50, D_TILE_GRP = 51, D_TILE_PTR = 52, D_REC_F = 53, D_GRP_EDGE = 54,
    D_PF_STAGE = 55, D_TE_CENTER = 56, D_PF_BETA = 57, D_COUNT = 58
};

enum Param {
    TE, FREQ, RW0, RW1, PW0, PW1, WA1, WA2, WP2,
    W0, BIAS0, W1, BIAS1, W2, BIAS2, HEAD, BIAS3, PARAM_COUNT
};
enum FrameWord { N_REAL, REC_BASE, GRP_BASE, GROUPS, META_WORDS };
enum RecordWord { NEIGHBOR, REC_GRP, REC_SLOT, TWIN, REC_WORDS };
enum SnapshotWord { SRC_BANK, STICKY, RAW_STEP, SCHED_IDX, FID, SNAP_WORDS };
enum ScheduleWord { STEP_SIZE, INV_BC2, PREF_E, PREF_F, SCHED_WORDS };
/* JET16 is four float4 planes (R low/high, derivative low/high). */
enum RadialWord { SC = 0, PRE = 32, DPRE = 80 };
enum PairWord { GAMMA = 0, SHIFT = 8, DERIV = 16, HIDDEN = 32, JG = 80, JV = 128 };
/* Each fitting plane has [N_pad,96] elements. X1=H0, X2=H1.
 * Z0+l caches SiLU', GH0+l caches gh * SiLU''. */
enum FitPlane {
    X0 = 0, H0 = 1, H1 = 2, H2 = 3, Z0 = 4, GH0 = 7, GZ0 = 10,
    DX0 = 13, DH0 = 14, DH2 = 16, TGZ0 = 17, FIT_PLANES = 20
};
#endif

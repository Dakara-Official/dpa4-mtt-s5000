#ifndef DPA4C_V7_ABI_H
#define DPA4C_V7_ABI_H
#include <stdint.h>
#include <stddef.h>

#define DPA4C_TRAIN_V7_ABI_VERSION 2897
#define DPA4C_V7_ABI_VERSION DPA4C_TRAIN_V7_ABI_VERSION
/* Leave four pair CTAs alongside G06's flat publication grid. */
#define DPA4C_V7_FLAT_CTAS (56*8-4)
#define DPA4C_V7_MAX_N 160
#define DPA4C_V7_INACTIVE_CTAS 4
#define DPA4C_V7_R_TILE 8
#define DPA4C_V7_NRAD 976
#define DPA4C_V7_PRAD_STRIDE 992
#define DPA4C_V7_FIT_TILES 102
#define DPA4C_V7_PF_FIRST 116
#define DPA4C_V7_FIT_TILES_1W 51
#define DPA4C_V7_PF_FIRST_1W 65
#define DPA4C_V7_W24_RAD_CAP 323
#define DPA4C_V7_W24_WAVE 448
#define DPA4C_V7_RAD_CTAS 31
#define DPA4C_V7_B5_INACTIVE(t) ((t) == 2 ? 2 : DPA4C_V7_INACTIVE_CTAS)
#define DPA4C_V7_B5_COMMIT(t) (61 + 6 + 3 + 2*(t) + DPA4C_V7_B5_INACTIVE(t))
#define DPA4C_V7_FINAL_STATUS 116
#define DPA4C_V7_NSTATUS 117
#define DPA4C_V7_STAGE_STRIDE 112
#define DPA4C_V7_PF_STRIDE 176
#define DPA4C_V7_JET_STRIDE 16
#define DPA4C_V7_TAPE_STRIDE 128
#define DPA4C_V7_PACK_STRIDE 55296

#define DPA4C_V7_MAX_ARGS 208
#define DPA4C_V7_BANK_STRIDE 29952  /* P/M/V pitch shared with ABI 2836 */
#define DPA4C_V7_FIXED_PARAMS 28857
#define DPA4C_V7_CANON_PARAMS (DPA4C_V7_FIXED_PARAMS + 119*8)

/* FP32 offsets from the bank base. RW0_PACK is [panel][gate][hidden][K4]. */
enum {
    RW0_PACK = 3*DPA4C_V7_BANK_STRIDE + DPA4C_V7_PACK_STRIDE,
    BANK_FLOATS = RW0_PACK + 16*48
};

enum DPA4C_V7Kernel {
    B0 = 0, B1 = 1, B2 = 2, B3 = 3, B4 = 4, B5 = 5, B_COUNT = 6
};

enum DPA4C_V7Flags {
    GRAD_ONLY = 1, CACHE_ONLY = 2, SAVE_GRAD = 4,
    /* B0 radial timing or final B4 family in a diagnostic prefix. */
    RAD_ONLY = 8, FIT_ONLY = 16, PAIR_ONLY = 32,
    /* Inclusive B1/B3 prefix timings. No Adam commit. */
    STOP_MOM = 64, STOP_RO = 128, STOP_FIT = 256, STOP_REV = 512
};

/* Each bank base addresses [P, M, V, PACK, RW0_PACK]. Only the first three planes
 * use BANK_STRIDE. BANK[0] is tentative, BANK[1] is confirmed by B0. */
enum DPA4C_V7Slot {
    D_P0 = 0, D_P1 = 1, D_BANK = 2, D_SNAP = 3, D_STEP = 4,
    D_RECORDS = 5, D_STATUS = 6, D_BAD = 7, D_COMMITTED_STEPS = 8,
    D_GRAD = 9, D_TYPE_IDS = 10, D_MEAN = 11, D_INVS = 12, D_BIAS = 13,
    D_TYPE = 14, D_LABEL_F = 15, D_ROWS = 16, D_REC = 17, D_C_TILE = 18,
    D_KP = 19, D_DIV = 20, D_CS = 21, D_GRP_R = 22, D_JET16 = 23,
    D_PF = 24, D_Z = 25, D_ATOM_E = 26, D_ENERGY = 27, D_FORCE = 28,
    D_PRAD = 29, D_RAD_TAPE = 30, D_C = 31, D_TILE_GRP = 32,
    D_TILE_PTR = 33, D_REC_F = 34, D_GRP_EDGE = 35, D_PF_STAGE = 36,
    D_TE_CENTER = 37, D_RANGE = 38, D_GE = 39, D_PLAN = 40,
    D_U_ROWS = 41, D_U_EDGE_VEC = 42, D_U_GRP_ENV = 43,
    D_DIRECTION = 44, D_ENVIRONMENT = 45, D_METADATA = 46,
    D_U_REV = 47, D_PAIR_ROWS = 48, D_PAIR = 49, D_CS_JAC = 50, D_DIV_JAC = 51,
    D_J_Z = 52, D_EFF_STATIC = 53, D_EFF_PLAN = 54, D_EFF_JAC = 55,
    D_HALF_JOBS = 56, D_RAD_PLAN = 57, D_PRAD_BASE = 58,
    D_EP_PLAN = 59, D_RAD_FACT = 60, D_PUBLICATION = 61, D_EP_TYPE = 62,
    D_JET_NAT = 63, D_NAT_PUB = 64, D_NAT_ROWS = 65, D_NAT_PAIR = 66,
    D_FLAT_P = 67, D_FLAT_M = 68, D_FLAT_V = 69, D_STEP_IDX = 70, D_NONFINITE = 71,
    D_ENV_EDGE = 72, D_AS4_INCIDENCE = 73,
    D_AS5_MAIL = 74, D_AS5_INCIDENCE = 75, D_AS5_CENTERS = 76, D_AL3_LINK = 77,
    D_COUNT = 78
};

enum { A08_PAD = 12, A08_MAX_PAIRS = 132, A08_PAIRS_CTA = 6,
       A08_RAD_COMPANIONS = 16, A08_RAD_TILES = 46 };

/* The last vector in each aligned plane duplicates radius zero for padded lanes. */
enum { A08_NAT_PLANE = 2*A08_PAD*64+32 };
/* B1J derives J_Z from JET16 and RAD_TAPE. B1N binds J_Z directly. */
enum { A08_EFF = A08_MAX_PAIRS*120,
       A08_FACT = (A08_EFF+A08_MAX_PAIRS*126+31)&~31 };
/* Each row holds two 32-float endpoints from B3 plus factors from B0. */
enum { A08_FACTORS = 64+16+16+48+24, A08_RW0 = 16, A08_RW1 = 12,
       A08_RAD = A08_RW0+A08_RW1, A08_PAIR = 6+3+4+DPA4C_V7_INACTIVE_CTAS,
       A08_PREFIX = 1024 };

/* METADATA is [local group, center, neighbor, pair | (reverse << 4) | flags].
 * A directed work row contains exactly one image. */
enum TwinFlags { CERTIFIED = 256, SELF_IMAGE = 512 };

enum Param {
    TE, FREQ, RW0, RW1, PW0, PW1, WA1, WA2, WP2,
    W0, BIAS0, W1, BIAS1, W2, BIAS2, HEAD, BIAS3, PARAM_COUNT
};
enum RecordWord { NEIGHBOR, REC_GRP, REC_SLOT, TWIN, REC_WORDS };
/* JET16 is four float4 planes (R low/high, derivative low/high). */
enum RadialWord { SC = 0, PRE = 32, DPRE = 80 };
enum PairWord { GAMMA = 0, SHIFT = 8, DERIV = 16, HIDDEN = 32, JG = 80, JV = 128 };
/* WORK_META[f] spans METADATA for twin B4 or RANGE for folded B4.
 * Each int4 range holds a physical
 * radius ID, [first, end) in GRP_EDGE, and a certified reverse pair ID or -1.
 * GE is the FP64 energy adjoint. GE_FIT is its FP32 input to fitting.
 * Per-atom FIT layout [N_pad,20,96]. X1=H0, X2=H1.
 * Z0+l caches SiLU', GH0+l caches gh * SiLU''. */
enum FitPlane {
    X0 = 0, H0 = 1, H1 = 2, H2 = 3, Z0 = 4, GH0 = 7, GZ0 = 10,
    DX0 = 13, DH0 = 14, DH2 = 16, TGZ0 = 17, FIT_PLANES = 20
};

/* Only the first four words are dynamic. The first five retain the SNAP ABI.
 * Units for *_off are elements of the named buffer. work_tiles counts
 * PRAD rows produced by the selected B4 for this frame. */
typedef struct __attribute__((aligned(128))) {
    int32_t bank, bad, raw_step, sched_idx;
    int32_t fid, n_real, rec_base, grp_base, groups, work_base, work_count, work_tiles;
    int32_t rows_off, type_off, div_off, cs_off, tile_ptr_off, label_f_off;
    float step_size, inv_bc2, pref_e, pref_f;
    double label_e;
    double loss_e_scale, loss_f_scale;
    int32_t reserved[4];
} StepRecord;
/* Flat B0 alone reads these words, outside the 28 words copied to SNAP. */
enum { PUB_BASE = 0, PUB_COUNT = 1 };

#ifdef __cplusplus
#define V7_ASSERT static_assert
#else
#define V7_ASSERT _Static_assert
#endif
V7_ASSERT(sizeof(StepRecord) == 128 && offsetof(StepRecord, loss_e_scale) == 96 &&
          offsetof(StepRecord, loss_f_scale) == 104 && offsetof(StepRecord, reserved) == 112,
          "step record scales");
#undef V7_ASSERT

/* Z starts the FP32 arena. TE_CENTER and PF_BETA share a separate FP64 arena. */
enum AtomOffset {
    A_Z = 0, A_MOM = A_Z + 160*3*40, A_G_RED = A_MOM + 160*40,
    A_G_DESC = A_G_RED + 160*48, A_FIT = A_G_DESC + 160*70,
    A_Q = A_FIT + 160*20*96, A_TG = A_Q + 160*3,
    A_PRO = A_TG + 160*40, A_PPF = A_PRO + 160*48, A_GE_FIT = A_PPF + 160*3*16,
    A_END = A_GE_FIT + 1, A_PF_BETA = 3*8
};

/* Display is pointer-only. It never changes the replay banks or scheduler. */
#define V7_CANON(X) \
    X(const gfloat, bank0, P0) X(const gfloat, bank1, P1) X(const gint32, bank, BANK) \
    X(const gint32, bad, BAD) X(const gint32, step, STEP) X(const gint32, committed, COMMITTED_STEPS) \
    X(gfloat, flat_p, FLAT_P) X(gfloat, flat_m, FLAT_M) X(gfloat, flat_v, FLAT_V) \
    X(gint32, step_idx, STEP_IDX) X(gint32, nonfinite, NONFINITE)

/* For B0-B5 six trailing int32 values carry record limit, T, stage size, prefix
 * offset, flags and global type count. Octet B1/B2 reuse p0 for the force
 * plane pitch and octet B1 reuses p3 for the folded plan stride in words. */
#define V7_BANKS(X) X(gfloat, bank0, P0) X(gfloat, bank1, P1)
#define V7_INPUT(X) X(const gRecord, row, SNAP)
#define V7_ADAM(X) \
    V7_INPUT(X) V7_BANKS(X) X(gfloat, grad, GRAD) X(gint32, status, STATUS)
#define V7_B0_INPUT(X) \
    V7_BANKS(X) X(gint32, step, STEP) X(gint32, bad, BAD) X(gint32, bank, BANK) \
    X(gint32, committed, COMMITTED_STEPS) X(gint32, snap, SNAP) X(const gRecord, records, RECORDS) \
    X(const gint32, type_ids, TYPE_IDS)
#define V7_B0_OUTPUT(X) \
    X(gfloat, rad_tape, RAD_TAPE) X(gfloat, jet, JET16) X(gfloat, pf, PF)
#define V7_B0(X) V7_B0_INPUT(X) X(const gfloat, grp_r, GRP_R) V7_B0_OUTPUT(X)
#define V7_B0F(X) V7_B0_INPUT(X) X(const guint2, publication, PUBLICATION) V7_B0_OUTPUT(X)
#define V7_B0FC(X) V7_B0F(X) X(gfloat, rec_f, REC_F)
#define V7_B0A(X) V7_B0F(X) X(gfloat, rec_f, RAD_FACT)
#define V7_B0C(X) V7_B0(X) X(gint32, status, STATUS)
/* Twin B4 leaves GRP_EDGE and RANGE free. JET16 aliases the edge arena. */
#define V7_B0D(X) V7_B0(X) X(const gint2, jet_dst, GRP_EDGE) X(const gint32, jet_ovf, RANGE)
#define V7_FIT(X) \
    V7_INPUT(X) V7_BANKS(X) \
    X(const gint32, type, TYPE) X(const gfloat, div, DIV) X(const gfloat, cs, CS) \
    X(gfloat, jet, JET16) X(gfloat, pf, PF) X(const gfloat, invs, INVS) \
    X(const gint32, rows, ROWS) X(const gint32, rec, REC) X(const gfloat, kp, KP) X(gfloat, z, Z)
#define V7_B1(X) \
    V7_FIT(X) X(const gint32, type_ids, TYPE_IDS) X(const gint32, tile_ptr, TILE_PTR) \
    X(const gfloat, c_tile, C_TILE) X(const gfloat, mean, MEAN) X(const gdouble, bias, BIAS) \
    X(gdouble, atom_e, ATOM_E) X(gfloat, rec_f, REC_F) X(const gint32, tile_grp, TILE_GRP)
#define V7_B2(X) \
    V7_INPUT(X) X(gdouble, atom_e, ATOM_E) X(const gint32, rows, ROWS) \
    X(const gint32, rec, REC) X(gfloat, rec_f, REC_F) X(const gdouble, label_f, LABEL_F) \
    X(gdouble, energy, ENERGY) X(gdouble, force, FORCE) X(gdouble, ge, GE) X(gfloat, z, Z)
#define V7_B3(X) V7_FIT(X)
/* Fused G06 B2+B3 (W22-02 0-ULP, 0 extra LMS; 18 ptrs + 6 ints = 168B <= 208B). */
#define V7_B23G(X) \
    V7_INPUT(X) V7_BANKS(X) \
    X(const gint32, type, TYPE) X(const gfloat, div, DIV) X(const gfloat, cs, CS) \
    X(gfloat, jet, JET16) X(gfloat, pf, PF) X(const gfloat, invs, INVS) \
    X(const gint32, rec, PLAN) X(const gfloat, kp, KP) X(gfloat, z, Z) \
    X(gdouble, atom_e, ATOM_E) X(gfloat, rec_f, REC_F) X(const gdouble, label_f, LABEL_F) \
    X(gdouble, energy, ENERGY) X(gdouble, force, FORCE) X(gdouble, ge, GE)
/* Raw B3 swaps ROWS, PLAN and KP for three raw arrays. No folded edge pointer. */
#define V7_B3R(X) \
    V7_INPUT(X) V7_BANKS(X) \
    X(const gint32, type, TYPE) X(const gfloat, div, DIV) X(const gfloat, cs, CS) \
    X(gfloat, jet, JET16) X(gfloat, pf, PF) X(const gfloat, invs, INVS) \
    X(const gint32, u_rows, U_ROWS) X(const gfloat, ev_f, U_EDGE_VEC) \
    X(const gfloat, env_f, U_GRP_ENV) X(gfloat, z, Z)
#define V7_B3RE(X) V7_B3R(X) X(const gfloat, env_edge, ENV_EDGE)
#define V7_B4(X) \
    V7_ADAM(X) X(const gint32, type, TYPE) X(const gfloat, grp_r, GRP_R) \
    X(const gint32, range, RANGE) X(const gint32, grp_edge, GRP_EDGE) X(const gfloat, c, C) \
    X(const gfloat, kp, KP) X(gfloat, pf, PF) X(gfloat, rad_tape, RAD_TAPE) \
    X(gfloat, prad, PRAD) X(gfloat, pf_stage, PF_STAGE) X(gdouble, te_center, TE_CENTER) X(gfloat, z, Z)
#define V7_B5(X) \
    V7_ADAM(X) X(gint32, step, STEP) X(gint32, bank, BANK) X(gint32, bad, BAD) \
    X(gfloat, prad, PRAD) \
    X(const gint32, type_ids, TYPE_IDS) X(gfloat, pf_stage, PF_STAGE) \
    X(gfloat, pf, PF) X(gdouble, te_center, TE_CENTER)

/* Octets use folded moment tiles and raw forces. U_ROWS holds absolute
 * offsets. U_REV values and the three REC_F planes are frame-local. */
#define V7_B1R(X) \
    V7_INPUT(X) V7_BANKS(X) \
    X(const gint32, type, TYPE) X(const gfloat, div, DIV) X(const gfloat, cs, CS) \
    X(gfloat, jet, JET16) X(gfloat, pf, PF) X(const gfloat, invs, INVS) \
    X(gfloat, z, Z) X(const gint32, type_ids, TYPE_IDS) X(const gint32, rec, PLAN) \
    X(const gfloat, c_tile, C_TILE) X(const gfloat, mean, MEAN) X(const gdouble, bias, BIAS) \
    X(gdouble, atom_e, ATOM_E) X(const gint32, tile_grp, TILE_GRP) X(gfloat, rec_f, REC_F) \
    X(const gint32, rows, U_ROWS) X(const gfloat, ev_f, U_EDGE_VEC) X(const gfloat, env_f, U_GRP_ENV)
#define V7_B1RE(X) V7_B1R(X) X(const gfloat, env_edge, ENV_EDGE)
#define V7_B2S(X) \
    V7_INPUT(X) X(gdouble, atom_e, ATOM_E) X(const gint32, rows, U_ROWS) \
    X(gfloat, rec_f, REC_F) X(const gdouble, label_f, LABEL_F) X(gdouble, energy, ENERGY) \
    X(gdouble, force, FORCE) X(gdouble, ge, GE) X(gfloat, z, Z) X(const gint32, rev, U_REV)
/* Three-type compact rows use the A08-only native table slots.
 * B2 consumes the raw frame-local edge pair even for a repeated periodic image. */
#define V7_B3LEAD(X) \
    V7_INPUT(X) V7_BANKS(X) X(const gint32, rec, NAT_ROWS) X(gfloat, jet, JET16) \
    X(gfloat, pf, PF) X(const gfloat, invs, INVS) X(gfloat, z, Z) \
    X(const gfloat, ev_f, U_EDGE_VEC) X(const gfloat, env_edge, ENV_EDGE)
#define V7_B3FSELF(X) \
    V7_B3LEAD(X) \
    X(gdouble, atom_e, ATOM_E) X(gfloat, rec_f, REC_F) X(const gdouble, label_f, LABEL_F) \
    X(gdouble, energy, ENERGY) X(gdouble, force, FORCE) X(gdouble, ge, GE)
/* On the three-type route JET_NAT holds immutable [tile,edge,coefficient] rows. */
#define V7_B1LEAD(X) \
    V7_B3LEAD(X) X(const gint32, type_ids, TYPE_IDS) X(const gfloat, c_tile, JET_NAT) \
    X(const gfloat, mean, MEAN) X(const gdouble, bias, BIAS) \
    X(gdouble, atom_e, ATOM_E) X(gfloat, rec_f, REC_F)
#define V7_B2LEAD(X) \
    V7_INPUT(X) X(gdouble, atom_e, ATOM_E) X(gfloat, rec_f, REC_F) \
    X(const gdouble, label_f, LABEL_F) X(gdouble, energy, ENERGY) \
    X(gdouble, force, FORCE) X(gdouble, ge, GE) X(gfloat, z, Z) X(const gint32, rev, NAT_PAIR)
#define V7_B4T(X) \
    V7_ADAM(X) X(const gint32, type, TYPE) X(const gfloat, direction, DIRECTION) \
    X(const gfloat, environment, ENVIRONMENT) X(const gint32, metadata, METADATA) \
    X(gfloat, pf, PF) X(gfloat, rad_tape, RAD_TAPE) X(gfloat, prad, PRAD) \
    X(gfloat, pf_stage, PF_STAGE) X(gdouble, te_center, TE_CENTER) X(gfloat, z, Z)

/* Companion CTAs use PLAN for tiles and REC for the radius of each
 * contiguous pair member. B1E, B1O and B3S reuse p0 for the padded atom count. */
#define V7_B1E(X) V7_EFFECTIVE(X, half_jobs, HALF_JOBS)
#define V7_B1O(X) V7_EFFECTIVE(X, pair_rows, PAIR_ROWS)
#define V7_EFFECTIVE_INPUTS(X, jobs, slot) \
    V7_INPUT(X) V7_BANKS(X) \
    X(const gint32, type, TYPE) X(const gfloat, div, DIV) X(const gfloat, cs, CS) \
    X(gfloat, jet, JET16) X(gfloat, pf, PF) X(const gfloat, invs, INVS) \
    X(const gint32, rec, PLAN) X(const gfloat, kp, KP) X(gfloat, z, Z) \
    X(const gint32, type_ids, TYPE_IDS) X(const gfloat, c_tile, C_TILE) X(const gfloat, mean, MEAN) \
    X(const gdouble, bias, BIAS) X(gdouble, atom_e, ATOM_E) X(const gint32, tile_grp, TILE_GRP) \
    X(const gint32, jobs, slot) X(const gint32, members, REC)
#define V7_EFFECTIVE(X, jobs, slot) \
    V7_EFFECTIVE_INPUTS(X, jobs, slot) X(gfloat, jz, J_Z) \
    X(const gint32, eff_static, EFF_STATIC) X(gfloat, eff, EFF_JAC)
#define V7_JAC(X) \
    X(const gint32, pair_rows, PAIR_ROWS) X(const gint32, pairs, PAIR) \
    X(const gfloat, cs_jac, CS_JAC) X(const gfloat, div_jac, DIV_JAC) X(gfloat, jz, J_Z)
#define V7_B2E(X) \
    V7_INPUT(X) X(gdouble, atom_e, ATOM_E) X(const gdouble, label_f, LABEL_F) \
    X(gdouble, energy, ENERGY) X(gdouble, force, FORCE) X(gdouble, ge, GE) X(gfloat, z, Z) \
    X(const gint32, eff_plan, EFF_PLAN) X(gfloat, eff, EFF_JAC)
#define V7_B3S(X) V7_B3S_TYPES(X, TYPE)
#define V7_B3S_TYPES(X, types) \
    V7_INPUT(X) V7_BANKS(X) X(const gint32, type, types) X(const gfloat, div, DIV) \
    X(const gfloat, cs, CS) X(gfloat, pf, PF) X(const gfloat, invs, INVS) X(gfloat, z, Z) V7_JAC(X) \
    X(const gfloat, grp_r, GRP_R) X(const gint32, rad_plan, RAD_PLAN) X(const gfloat, kp, KP) \
    X(gfloat, rad_tape, RAD_TAPE) X(gfloat, prad, PRAD_BASE)
#define V7_B4S(X) \
    V7_ADAM(X) X(const gint32, type, TYPE) X(const gfloat, grp_r, GRP_R) \
    X(const gint32, rad_plan, RAD_PLAN) X(const gfloat, c, C) X(const gfloat, base_grad, PRAD_BASE) \
    X(gfloat, pf, PF) X(gfloat, rad_tape, RAD_TAPE) X(gfloat, prad, PRAD) \
    X(gfloat, pf_stage, PF_STAGE) X(gdouble, te_center, TE_CENTER) X(gfloat, z, Z)

#define V7_B1J(X) V7_EFFECTIVE_INPUTS(X, pair_rows, PAIR_ROWS) X(const gint32, eff_static, EFF_STATIC)
#define V7_B1N(X) V7_B1J(X) X(gfloat, jz, J_Z)
/* EP_PLAN carries slot, C0 and angular coefficients. p3 is the K-half stride in floats. */
#define V7_B3P(X) \
    V7_B3S(X) X(const gint32, rec, EP_PLAN) X(gfloat, rec_f, RAD_FACT)
/* Only live projection entries replace TYPE with (active_ep_warps << 1) | type. */
#define V7_B3L(X) \
    V7_B3S_TYPES(X, EP_TYPE) X(const gint32, rec, EP_PLAN) X(gfloat, rec_f, RAD_FACT)
/* 4-launch A08 B3 with inlined B2 (22 ptrs + 6 ints = 200B <= 208B).
 * Derives EFF_JAC, RAD_FACT, RAD_TAPE from J_Z and ENERGY/GE/FORCE from ATOM_E. */
#define V7_B3F(X) \
    V7_INPUT(X) V7_BANKS(X) X(const gint32, type, EP_TYPE) X(const gfloat, div, DIV) \
    X(const gfloat, cs, CS) X(gfloat, pf, PF) X(const gfloat, invs, INVS) X(gfloat, z, Z) \
    V7_JAC(X) \
    X(const gfloat, grp_r, GRP_R) X(const gint32, rad_plan, RAD_PLAN) X(const gfloat, kp, KP) \
    X(gfloat, prad, PRAD_BASE) X(const gint32, rec, EP_PLAN) \
    X(gdouble, atom_e, ATOM_E) X(const gdouble, label_f, LABEL_F) X(const gint32, eff_plan, EFF_PLAN)
#define V7_B3A(X) \
    V7_INPUT(X) V7_BANKS(X) X(const gint32, type, EP_TYPE) X(const gfloat, div, DIV) \
    X(const gfloat, cs, CS) X(gfloat, pf, PF) X(const gfloat, invs, INVS) X(gfloat, z, Z) \
    V7_JAC(X) \
    X(const gfloat, grp_r, GRP_R) X(const gint32, rad_plan, RAD_PLAN) X(const gfloat, kp, KP) \
    X(gfloat, prad, PRAD_BASE) X(const gint32, rec, EP_PLAN) \
    X(gdouble, atom_e, ATOM_E) X(const gdouble, label_f, LABEL_F) X(const gint32, eff_plan, AS4_INCIDENCE)
#define V7_B4N(X) \
    V7_ADAM(X) X(gint32, step, STEP) X(gint32, bank, BANK) X(gint32, bad, BAD) \
    X(const gint32, type_ids, TYPE_IDS) X(const gint32, type, TYPE) X(gfloat, pf, PF) \
    X(gfloat, z, Z) X(const gfloat, base_grad, PRAD_BASE) X(gfloat, rec_f, RAD_FACT)
/* v18 G06 compact 4-launch (21 & 19 ptrs) and A08 3-launch joined B0 (23 ptrs). */
#define V7_B0AG5(X) \
    V7_B0_INPUT(X) V7_B0_OUTPUT(X) X(const gint32, rec, AS5_CENTERS) X(const gfloat, kp, KP) \
    X(gfloat, z, Z) X(const gfloat, c_tile, C_TILE) X(const gfloat, invs, INVS) \
    X(const gfloat, mean, MEAN) X(const gdouble, bias, BIAS) X(gdouble, atom_e, ATOM_E) \
    X(gfloat, rec_f, AS5_MAIL)
#define V7_B3AG5(X) \
    V7_INPUT(X) X(const gint32, rev, AS5_INCIDENCE) V7_BANKS(X) \
    X(const gint32, type, TYPE) X(const gfloat, div, DIV) X(const gfloat, cs, CS) \
    X(gfloat, jet, JET16) X(gfloat, pf, PF) X(const gfloat, invs, INVS) \
    X(const gint32, rec, PLAN) X(const gfloat, kp, KP) X(gfloat, z, Z) \
    X(gdouble, atom_e, ATOM_E) X(gfloat, rec_f, AS5_MAIL) X(const gdouble, label_f, LABEL_F) \
    X(gdouble, energy, ENERGY) X(gdouble, force, FORCE) X(gdouble, ge, GE)
#define V7_B3G06_3L(X) \
    V7_INPUT(X) X(const gint32, rev, AS5_INCIDENCE) V7_BANKS(X) \
    X(const gint32, type, EP_TYPE) X(const gfloat, div, DIV) X(const gfloat, cs, CS) \
    X(gfloat, jet, JET16) X(gfloat, pf, PF) X(const gfloat, invs, INVS) \
    X(const gint32, rec, EP_PLAN) X(const gfloat, kp, KP) X(gfloat, z, Z) \
    X(gdouble, atom_e, ATOM_E) X(gfloat, rec_f, AS5_MAIL) X(const gdouble, label_f, LABEL_F) \
    X(gfloat, rad_tape, RAD_TAPE) X(gfloat, prad, PRAD) X(gfloat, jz, RAD_FACT) \
    X(const gint32, metadata, METADATA) X(const gfloat, direction, DIRECTION) \
    X(const gfloat, environment, ENVIRONMENT)
#define V7_B0AL3(X) \
    V7_B0_INPUT(X) X(const guint2, publication, NAT_PUB) \
    X(gfloat, rad_tape, RAD_TAPE) X(gfloat, jet, Z) X(gfloat, pf, PF) \
    X(gfloat, rec_f, RAD_FACT) \
    X(const gfloat, mean, MEAN) X(const gfloat, invs, INVS) X(const gdouble, bias, BIAS) \
    X(gdouble, atom_e, ATOM_E) X(const gfloat, kp, KP) X(const gfloat, c_tile, C_TILE) \
    X(const gint32, eff_static, EFF_STATIC) X(const gint32, members, NAT_PAIR) \
    X(const gint32, rec, AL3_LINK)

/* X(TU, symbol suffix, signature, pointer count, threads).
 * Keep the generic dispatch ranges contiguous, followed by route specializations. */
#define V7_KERNELS(X) \
    X(3, b0_t1, B0, 13, 256) \
    X(3, b0_t2, B0, 13, 256) \
    X(3, b0_t3, B0, 13, 256) \
    X(0, b1_s4, B1, 21, 384) \
    X(0, b1_s4_t2, B1, 21, 384) \
    X(0, b1_s8, B1, 21, 768) \
    X(0, b1_s8_t2, B1, 21, 768) \
    X(0, b1_plan32_s8, B1, 21, 768) \
    X(0, b1_plan32_s8_t2_base, B1, 21, 768) \
    X(0, b1_plan64_s8, B1, 21, 768) \
    X(0, b1_plan64_s8_t2, B1, 21, 768) \
    X(0, b1_plan96_s8, B1, 21, 768) \
    X(0, b1_plan96_s8_t2, B1, 21, 768) \
    X(0, b2_axis3, B2, 10, 128) \
    X(0, b2_w128, B2, 10, 128) \
    X(0, b2_axis3_plan32_base, B2, 10, 128) \
    X(0, b2_plan64, B2, 10, 192) \
    X(0, b2_plan96, B2, 10, 288) \
    X(3, b1_a08_eff_jac, B1E, 23, 768) \
    X(3, b2_a08_eff_jac, B2E, 9, 768) \
    X(1, b3_s4, B3, 13, 384) \
    X(1, b3_s4_t2, B3, 13, 384) \
    X(1, b3_cap96_s8, B3, 13, 768) \
    X(1, b3_cap96_s8_t2, B3, 13, 768) \
    X(1, b3_plan32_s8, B3, 13, 768) \
    X(1, b3_plan32_s8_t2_base, B3, 13, 768) \
    X(1, b3_plan64_s8, B3, 13, 768) \
    X(1, b3_plan64_s8_t2, B3, 13, 768) \
    X(1, b3_plan96_s8, B3, 13, 768) \
    X(1, b3_plan96_s8_t2, B3, 13, 768) \
    X(1, b3_raw96_s8_base, B3R, 13, 768) \
    X(1, b3_raw96_s8_t2, B3R, 13, 768) \
    X(3, b3_a08_jac_64t_base, B3S, 19, 768) \
    X(3, b4_s8_1w_rad_split, B4S, 16, 256) \
    X(1, b4_s8_1w, B4, 17, 256) \
    X(1, b4_s4, B4, 17, 256) \
    X(1, b4_s8, B4, 17, 256) \
    X(2, b5_1w_t1, B5, 13, 512) \
    X(2, b5_1w_t2_base, B5, 13, 512) \
    X(2, b5_1w_t3, B5, 13, 512) \
    X(2, b5_t1, B5, 13, 512) \
    X(2, b5_t2, B5, 13, 512) \
    X(2, b5_t3, B5, 13, 512) \
    X(2, b5_wide61_64s_t1, B5, 13, 256) \
    X(2, b5_wide61_64s_t2_base, B5, 13, 256) \
    X(2, b5_wide61_64s_t3, B5, 13, 256) \
    X(2, b1_oct8_raw_single_base, B1R, 21, 768) \
    X(2, b1_oct8_raw_single_t2, B1R, 21, 768) \
    X(2, b2_single64, B2S, 10, 192) \
    X(2, b2_single96, B2S, 10, 288) \
    X(2, b4_twin_t2, B4T, 15, 256) \
    X(2, b4_twin_t3, B4T, 15, 256) \
    X(3, b0_t2_clear, B0C, 14, 256) \
    X(3, b1_a08_ord_jz, B1O, 23, 768) \
    X(0, b1_plan32_s8_t2, B1, 21, 768) \
    X(2, b1_oct8_raw_single, B1R, 21, 768) \
    X(0, b2_axis3_plan32, B2, 10, 128) \
    X(1, b3_plan32_s8_t2, B3, 13, 768) \
    X(1, b3_raw96_s8, B3R, 13, 768) \
    X(3, b3_a08_jac_64t, B3S, 19, 768) \
    X(2, b5_1w_t2, B5, 13, 512) \
    X(2, b5_wide61_64s_t2, B5, 13, 256) \
    X(4, b0_t3_djet_prod, B0D, 15, 256) \
    X(4, b1_oct8_raw_single_djet_prod, B1R, 21, 768) \
    X(4, b3_raw96_s8_djet_eppf_prod, B3R, 13, 768) \
    X(4, b4_w24_adapt_8_16, B4T, 15, 256) \
    X(4, b4_w24_adapt_8_16_prod, B4T, 15, 256) \
    X(4, b5_w25_coal_t3, B5, 13, 256) \
    X(4, b0_t2_flat_djet_prod, B0F, 13, 256) \
    X(4, b1_plan32_s8_t2_djet_prod, B1, 21, 768) \
    X(4, b3_plan32_s8_t2_djet_prod, B3, 13, 768) \
    X(4, b4_twin_t2_prod, B4T, 15, 256) \
    X(4, b5_w25_warp_t2, B5, 13, 256) \
    X(5, b0_a08_w27_fact_prod, B0A, 14, 256) \
    X(5, b1_a08_w27_nofact_prod, B1J, 21, 768) \
    X(5, b3_a08_w27_combo_prod, B3L, 21, 768) \
    X(5, b3_a08_w26_pre_v4_diag, B3P, 21, 768) \
    X(5, b4_a08_w26_v4_prod, B4N, 14, 256) \
    X(5, b4_a08_w26_v4_diag, B4N, 14, 256) \
    X(5, b0_a08_w28_nat_prod, B0A, 14, 256) \
    X(5, b1_a08_w28_nat_prod, B1N, 22, 768) \
    X(4, b3_raw96_s8_djet_eppf_nofence_prod, B3R, 13, 768) \
    X(4, b3_plan32_s8_t2_djet_nofence_prod, B3, 13, 768) \
    X(4, canonicalize, CANON, 11, 256) \
    X(6, b0_a01_1bar_prod, B0D, 15, 256) \
    X(6, b1_a01_s6h_prod, B1R, 21, 768) \
    X(6, b0_g06_rw0pack_prod, B0F, 13, 256) \
    X(6, b5_g06_rw0pack_t2, B5, 13, 256) \
    X(6, b5_g06_rw0pack_diag_t2, B5, 13, 256) \
    X(6, b0_a08_1bar_pack_prod, B0A, 14, 256) \
    X(6, b3_a08_4l_q2_prod, B3F, 22, 768) \
    X(6, b4_a08_w26_pack_prod, B4N, 14, 256) \
    X(6, b4_a08_w26_pack_diag, B4N, 14, 256) \
    X(6, b4_a08_w6_xor16_prod, B4N, 14, 256) \
    X(7, b0_g06_w6_p_prod, B0F, 13, 256) \
    X(7, b1_a01_pkt_round4_prod, B1RE, 22, 768) \
    X(7, b1_g06_o_prod, B1, 21, 768) \
    X(7, b3_a01_r64_pkt_prod, B3RE, 14, 768) \
    X(7, b3_g06_r64_pre_prod, B3, 13, 768) \
    X(7, b4_a01_fitpre_prod, B4T, 15, 256) \
    X(7, b4_g06_o_prod, B4T, 15, 256) \
    X(8, b0_a08_ilp_v2_60_prod, B0A, 14, 256) \
    X(8, b3_a08_ilp_v2_80_prod, B3F, 22, 768) \
    X(8, b4_a08_ai_fast_ilp_v2_96_prod, B4N, 14, 256) \
    X(9, b1_a01_ilp_prod, B1RE, 22, 768) \
    X(9, b2_a01_ilp_prod, B2S, 10, 288) \
    X(9, b2_g06_ilp_prod, B2, 10, 128) \
    X(9, b4_g06_ilp_prod, B4T, 15, 256) \
    X(10, b0_g06_ilp_v2_prod, B0F, 13, 256) \
    X(10, b1_g06_ilp_v2_prod, B1, 21, 768) \
    X(10, b3_g06_ilp_v2_prod, B3, 13, 768) \
    X(10, b5_g06_coal61_ilp_v2_prod, B5, 13, 256) \
    X(10, b3_a01_ilp_v2_prod, B3RE, 14, 768) \
    X(10, b4_a01_ilp_v2_prod, B4T, 15, 256) \
    X(10, b5_a01_u4_ilp_v2_prod, B5, 13, 256) \
    X(10, b23_g06_ilp_v2_prod, B23G, 18, 768) \
    X(5, b1_a08_rp_v16_prod, B1N, 22, 768) \
    X(8, b3_a08_rpcache_0bar_ilp_v2_80_prod, B3F, 22, 768) \
    X(10, b1_g06_rp_ilp_v2_prod, B1, 21, 768) \
    X(11, b0_a08_ag4_prod, B0A, 14, 256) \
    X(11, b4_a08_ag4_prod, B4N, 14, 256) \
    X(12, b1_a08_ag4_prod, B1N, 22, 768) \
    X(13, b3_a08_ag4_prod, B3A, 22, 768) \
    X(14, b0_a01_lead_prod, B0FC, 14, 256) \
    X(15, b1_a01_lead_prod, B1LEAD, 16, 768) \
    X(14, b2_a01_lead_prod, B2LEAD, 9, 288) \
    X(16, b3_a01_lead_prod, B3FSELF, 16, 768) \
    X(14, b4_a01_lead_prod, B4T, 15, 256) \
    X(14, b5_a01_lead_prod, B5, 13, 256) \
    X(17, b0_g06_ag5_prod, B0AG5, 21, 768) \
    X(18, b3_g06_ag5_prod, B3G06_3L, 22, 768) \
    X(19, b4_g06_ag5_prod, B4N, 14, 256) \
    X(20, b5_g06_ag5_prod, B5, 13, 256) \
    X(21, b0_a08_al3_prod, B0AL3, 23, 1024) \
    X(22, b3_a08_al3_prod, B3A, 22, 768) \
    X(23, b4_a08_al3_prod, B4N, 14, 256)
#endif

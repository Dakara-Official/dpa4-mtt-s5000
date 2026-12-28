#ifndef DPA4C_TRAIN_ABI_H
#define DPA4C_TRAIN_ABI_H

#include <stdint.h>

#define DPA4C_TRAIN_ABI_VERSION        2615
#define DPA4C_TRAIN_DESC_COUNT         80
#define DPA4C_TRAIN_KFN_COUNT          35
#define DPA4C_TRAIN_MAX_T_ACT          16
#define DPA4C_TRAIN_MAX_STATS          256
#define DPA4C_TRAIN_EVAL_OUT_MAX_SLOTS 64
#define DPA4C_TRAIN_EVAL_OUT_ELEMS     (3 + 2 * DPA4C_TRAIN_EVAL_OUT_MAX_SLOTS)

/* Mode bitmask passed as `int mode` to all native training kernels (ABI 2615) */
enum Dpa4cTrainModeBits {
    TR_MODE_IS_MERGED          = 1 << 0,
    TR_MODE_LOAD_SCHED         = 1 << 1,
    TR_MODE_SAVE_FPRED         = 1 << 2,
    TR_MODE_EVAL_ONLY          = 1 << 3,
    TR_MODE_RUN_ADAM           = 1 << 4,
    TR_MODE_ZERO_GRAD          = 1 << 5,
    TR_MODE_INC_STEP           = 1 << 6,
    TR_MODE_FUSE_F3            = 1 << 7,
    TR_MODE_K11_SPLIT_SHIFT    = 8,
    TR_MODE_K11_SPLIT_MASK     = (7 << 8),
    TR_MODE_EVAL_SKIP_K00      = 1 << 11,
    TR_MODE_USE_SN6            = 1 << 12,
    TR_MODE_EVAL_SLOT_SHIFT    = 13,
    TR_MODE_EVAL_SLOT_MASK     = (63 << 13),
    /* ABI 2614+ diagnostic subgroup profiler mask (bits 13..15; disjoint from EVAL_ONLY, rejected in train_step!) */
    TR_MODE_V5_PROF_SHIFT      = 13,
    TR_MODE_V5_PROF_MASK       = (7 << 13),
    TR_MODE_EVAL_GUARD         = 1 << 19,
    /* ABI 2615 (:v5.5) high-occupancy zero-barrier + provisional dual-bank mode bits (bits 20..30; 100% disjoint from EVAL/v4!) */
    TR_MODE_V5_ENABLE          = 1 << 20,
    TR_MODE_V5_BLK_192         = 1 << 21,  /* 192T 2-way Split-K compact warp-local FittingNet (pipe mode) */
    TR_MODE_V5_PB_SPLIT        = 1 << 22,  /* ABI 2615 disjoint CTA-45 split F45_pb_split + PF_CACHE_DST (replaces retired MIX_F3B4) */
    TR_MODE_V5_SKIP_INACT_TE   = 1 << 23,  /* Skip inactive type_emb when wd==0 & m==v==g==0 provably */
    TR_MODE_V5_PB_DUAL         = 1 << 24,  /* Primary ZERO-BARRIER 5-launch provisional dual-bank F45_pb (max_norm==0) */
    TR_MODE_V5_F45_BAR         = 1 << 25,  /* Opt-in guarded 37-CTA release-acquire F45_bar (experimental) */
    TR_MODE_V5_SMALL_FUSE      = 1 << 26,  /* Opt-in guarded N<=16 2-launch F123a_small+F3b45_small (experimental) */
    TR_MODE_V5_BLK_768         = 1 << 27,  /* 768T 8-way Split-K FittingNet (pipe mode) vs 384T 4-way default */
    TR_MODE_V5_FIT_SHIFT       = 28,       /* 2-bit FittingNet arch selector: 0=pipe, 1=w1, 2=b2, 3=b4 */
    TR_MODE_V5_FIT_MASK        = (3 << 28),
    TR_MODE_V5_F3B4_128        = 1 << 30   /* 128T TILE=16 100%-active occ=8 F3b4_mix_atom_128 (vs 256T TILE=32) */
};

/* ABI 2614 FittingNet architecture codes encoded in TR_MODE_V5_FIT_MASK */
enum Dpa4cV5FitArch {
    TR_V5_FIT_PIPE = 0,
    TR_V5_FIT_W1   = 1,
    TR_V5_FIT_B2   = 2,
    TR_V5_FIT_B4   = 3
};

/* ABI 2614 subgroup profiler codes encoded in TR_MODE_V5_PROF_MASK (launch_single diagnostics ONLY!) */
enum Dpa4cV5ProfMode {
    TR_V5_PROF_NONE         = 0,
    TR_V5_PROF_F3B4_FIT     = 1,  /* F3b4: run CTAs 0..36 (Fit/RO Wgrad) only */
    TR_V5_PROF_F3B4_RAD     = 2,  /* F3b4: run CTAs 37.. (Rad-Edge Bwd2) only */
    TR_V5_PROF_F45_FIT      = 3,  /* F45_pb: run CTAs 0..33 (Fit/RO Adam + K4 repack) only */
    TR_V5_PROF_F45_RAD      = 4,  /* F45_pb: run CTAs 34..44 (Freq/Rad reduce + Adam) only */
    TR_V5_PROF_F45_PF_TE    = 5   /* F45_pb: run CTA 45 (PF/TE reduce + bwd + Adam + PF_CACHE) only */
};

/* 80-entry GPU device-address descriptor table (640 B in HBM; never passed by value) */
enum Dpa4cTrainDescSlot {
    TD_FLAT_P              = 0,
    TD_FLAT_G              = 1,
    TD_FLAT_M              = 2,
    TD_FLAT_V              = 3,
    TD_STEP_IDX            = 4,
    TD_NONFINITE           = 5,
    TD_FRAME_SCHED         = 6,
    TD_PREF_E_SCHED        = 7,
    TD_PREF_F_SCHED        = 8,
    TD_LR_SCHED            = 9,
    TD_STEP_SIZE_SCHED     = 10,
    TD_INV_SQRT_BC2_SCHED  = 11,
    TD_STEP_SNAPSHOT       = 12,
    TD_CONFIG              = 13,

    TD_TYPE_IDS            = 14,
    TD_ATYPE_SRC           = 15,
    TD_ATOM_MASK_SRC       = 16,
    TD_NAT_TRUE_SRC        = 17,
    TD_ROW_PTR             = 18,
    TD_SRC                 = 19,
    TD_PID                 = 20,
    TD_R                   = 21,
    TD_INV_R               = 22,
    TD_U                   = 23,
    TD_ENV                 = 24,
    TD_DENV                = 25,
    TD_DIV0_SRC            = 26,
    TD_DIVP_SRC            = 27,
    TD_ENERGY_LBL          = 28,
    TD_FORCE_LBL           = 29,
    TD_MEAN                = 30,
    TD_INV_STD             = 31,
    TD_OUT_BIAS            = 32,

    TD_BATCH_FIDS          = 33,
    TD_T_ACT_EMB           = 34,
    TD_PF_CACHE            = 35,
    TD_FIT_WT              = 36,   /* K4-packed forward + backward FittingNet weights (50,688 floats) */
    TD_B_ATYPE             = 37,
    TD_B_AMASK             = 38,
    TD_B_DIV0              = 39,
    TD_B_DIVP              = 40,
    TD_M_BUF               = 41,
    TD_DESC                = 42,
    TD_ATOM_E              = 43,
    TD_G_DESC              = 44,
    TD_G_RED               = 45,
    TD_F_PRED              = 46,
    TD_GE                  = 47,
    TD_GF                  = 48,
    TD_GRID_BARRIER        = 49,   /* reserved (unused in zero-grid-barrier ABI 2611) */
    TD_DOT_M               = 50,   /* unused in fused F3a/F3_full (kept in LDS); slot preserved */
    TD_DOT_DESC            = 51,
    TD_TG_DESC             = 52,   /* unused in fused F3a/F3_full (kept in LDS); slot preserved */
    TD_TG_RED              = 53,   /* used by split F3a->F3b; unused by F3_full */
    TD_FIT_PLANES          = 54,
    TD_PARTIAL_RAD         = 55,
    TD_PARTIAL_RO          = 56,
    TD_PARTIAL_PF          = 57,
    TD_CENTER_GRAD         = 58,   /* FP64 center type_emb grad (T>4 fallback only) */
    TD_PF_ADJ              = 59,   /* T>4 fallback only */
    TD_GRAD_STATS          = 60,
    TD_EDGE_JET            = 61,   /* [B * emax, 8, 2] f32 (gvec2{rad, drad_dr}, L2-resident) */
    TD_U_INVR              = 62,   /* [F, emax, 4] f32 (gvec4{ux, uy, uz, inv_r}, single LSU_LD_B128!) */
    TD_EVAL_OUT            = 63,   /* [DPA4C_TRAIN_EVAL_OUT_ELEMS] f64: [nf, pfin, step, (l2_e,l2_f)*64] */

    /* ABI 2611..2613 (:v5) L2 Cache & Provisional Dual-Bank Slots (64..79) */
    TD_V5_HE_GEOM          = 64,   /* reserved (legacy Track-2 retired in ABI 2613) */
    TD_V5_INC_CSR          = 65,   /* reserved */
    TD_V5_GRP_R            = 66,   /* reserved */
    TD_V5_GRP_HE_PTR       = 67,   /* reserved */
    TD_V5_FRAME_META       = 68,   /* reserved */
    TD_V5_GRP_JET          = 69,   /* reserved */
    TD_V5_SC_CACHE         = 70,   /* [B * emax, 16, 2] f32 (gvec2{sin_z, cos_z}, 0 sincosf in F3b!) */
    TD_V5_PARTIAL_PF       = 71,   /* reserved */
    TD_PB_FLAT_P           = 72,   /* Bank-1 flat_p [n_params] f32 (zero-barrier provisional dual-bank) */
    TD_PB_FLAT_M           = 73,   /* Bank-1 flat_m [n_params] f32 */
    TD_PB_FLAT_V           = 74,   /* Bank-1 flat_v [n_params] f32 */
    TD_PB_T_ACT_EMB        = 75,   /* Bank-1 t_act_emb [T * 8] f32 */
    TD_PB_PF_CACHE         = 76,   /* Bank-1 pf_cache [T * T * 192] f32 */
    TD_PB_FIT_WT           = 77,   /* Bank-1 K4-packed fit_wt [50688] f32 */
    TD_PB_STATE            = 78,   /* [4] i32: {committed_bank (0|1), pending_flag (0|1), res0, res1} */
    TD_PB_RESERVED         = 79
};

/* FittingNet 18 plane indices inside TD_FIT_PLANES (18 * N * 96 floats, unchanged size):
 *   - Planes 0..2  : H0, H1, H2
 *   - Planes 3..8  : Packed gvec2 SC0/SC1/SC2 ([N, 96, 2] floats = 2 planes each, 8B-aligned)
 *                    SC_i[atom * 96 + col] = { S_i'(z), gH_i * S_i''(z) }
 *   - Planes 9..17 : GZ0..2, DH0..2, TGZ0..2 */
enum Dpa4cFitPlane {
    FP_H0   = 0,
    FP_H1   = 1,
    FP_H2   = 2,
    FP_SC0  = 3,   /* occupies planes 3..4 as gvec2{S0', gH0*S0''} */
    FP_SC1  = 5,   /* occupies planes 5..6 as gvec2{S1', gH1*S1''} */
    FP_SC2  = 7,   /* occupies planes 7..8 as gvec2{S2', gH2*S2''} */
    FP_GZ0  = 9,
    FP_GZ1  = 10,
    FP_GZ2  = 11,
    FP_DH0  = 12,
    FP_DH1  = 13,
    FP_DH2  = 14,
    FP_TGZ0 = 15,
    FP_TGZ1 = 16,
    FP_TGZ2 = 17,
    FP_COUNT = 18
};

/* K4-packed FittingNet weight offsets inside TD_FIT_WT (50,688 floats = 12,672 float4s, all 16B aligned):
 *   W0_K4  : [18][96][4] (K=70 padded to 72 with rows 70,71 = 0)  -> 6,912 floats
 *   W1_K4  : [24][96][4]                                          -> 9,216 floats
 *   W2_K4  : [24][96][4]                                          -> 9,216 floats
 *   W0T_K4 : [24][72][4] (C=70 padded to 72 with cols 70,71 = 0)  -> 6,912 floats
 *   W1T_K4 : [24][96][4]                                          -> 9,216 floats
 *   W2T_K4 : [24][96][4]                                          -> 9,216 floats
 */
#define FIT_WT_OFF_W0_K4   0
#define FIT_WT_OFF_W1_K4   (18 * 96 * 4)
#define FIT_WT_OFF_W2_K4   (18 * 96 * 4 + 24 * 96 * 4)
#define FIT_WT_OFF_W0T_K4  (18 * 96 * 4 + 24 * 96 * 4 + 24 * 96 * 4)
#define FIT_WT_OFF_W1T_K4  (FIT_WT_OFF_W0T_K4 + 24 * 72 * 4)
#define FIT_WT_OFF_W2T_K4  (FIT_WT_OFF_W1T_K4 + 24 * 96 * 4)
#define FIT_WT_TOTAL       (FIT_WT_OFF_W2T_K4 + 24 * 96 * 4)

/* Launch Dimensions (Legacy :v4 fallback + New :v5 high-occupancy zero-barrier suite) */
#define DPA4C_V3_F1_BLOCK_THREADS      384
#define DPA4C_V3_F1_SN6_BLOCK_THREADS  192
#define DPA4C_V3_F3A_BLOCK_THREADS     384
#define DPA4C_V3_F3A_SN6_BLOCK_THREADS 192
#define DPA4C_V3_F3B_BLOCK_THREADS     128
#define DPA4C_V3_F3_FULL_BLOCK_THREADS 192
#define DPA4C_V3_F4_COMPACT_STATS      90
#define DPA4C_V3_F4_BASE_FB_STATS      86
#define DPA4C_V3_F4_BLOCK_THREADS      256
#define DPA4C_V3_F5_GRID_CTAS          38
#define DPA4C_V3_F5_BLOCK_THREADS      768
#define DPA4C_V3_EVAL_METRICS_THREADS  256

#define DPA4C_V5_F1_EDGE_768_THREADS   768
#define DPA4C_V5_F1_EDGE_384_THREADS   384
#define DPA4C_V5_F1_EDGE_192_THREADS   192
#define DPA4C_V5_F1_W1_THREADS         384
#define DPA4C_V5_F1_B2_THREADS         384
#define DPA4C_V5_F1_B4_THREADS         384
#define DPA4C_V5_F2_EDGE_1A_THREADS    128
#define DPA4C_V5_F3A_EDGE_768_THREADS  768
#define DPA4C_V5_F3A_EDGE_384_THREADS  384
#define DPA4C_V5_F3A_EDGE_192_THREADS  192
#define DPA4C_V5_F3A_W1_THREADS        384
#define DPA4C_V5_F3A_B2_THREADS        384
#define DPA4C_V5_F3A_B4_THREADS        384
#define DPA4C_V5_F3B4_BLOCK_THREADS    256
#define DPA4C_V5_F3B4_128_THREADS      128
#define DPA4C_V5_F4_RADPF_THREADS      256
#define DPA4C_V5_F45_PB_GRID_CTAS      47    /* Legacy mono PB: 33 Fit + 1 Fit/RO + 1 freqs + 10 rad + 1 PF/TE + 1 inact TE */
#define DPA4C_V5_F45_PB_THREADS        768
#define DPA4C_V5_F45_PB_SPLIT_GRID_CTAS 50   /* ABI 2615 split PB: 33 Fit + 1 Fit/RO + 1 freqs + 10 rad + 4 PF/TE + 1 inact TE (<=56 MPs!) */
#define DPA4C_V5_F45_PB_SPLIT_THREADS  384
#define DPA4C_V5_PF_CACHE_DST_THREADS  64    /* ABI 2615 dedicated P=T*T CTA dst-bank PF_CACHE rebuild */
#define DPA4C_V5_PB_SYNC_THREADS       256
#define DPA4C_V5_F45_BAR_GRID_CTAS     38    /* 37 active (or 38 w/ inact TE) <= 56 MPs */
#define DPA4C_V5_F45_BAR_THREADS       256
#define DPA4C_V5_F123A_SMALL_THREADS   384
#define DPA4C_V5_F3B45_SMALL_THREADS   256
#define DPA4C_V5_FIT_RO_CTAS           37    /* 33 (24x32 Fit W0..2) + 3 (Fit W3/b0..3) + 1 (RO 40) */
#define DPA4C_V5_RAD_PF_CTAS           35    /* 1 (freqs) + 30 (rad W0/W1) + 4 (PairFiLM/TE) */
#define DPA4C_V5_COMPACT_STATS         72    /* 37 (Fit/RO) + 35 (Rad/PF/TE) */
#define DPA4C_V5_PB_STATS              52    /* 37 (Fit/RO) + 1 (freqs) + 10 (radW0/W1) + 4 (PF/TE split; mono clears [49..51]) */
#define DPA4C_V5_SMALL_MAX_N           16    /* N <= 16 -> 38 + 16 = 54 < 56 MPs strictly resident */
#define DPA4C_V5_MAX_BATCH             8

/* Immutable per-run flat offsets & optimizer hyperparameters (128 B, 8-byte aligned) */
typedef struct {
    int32_t off_type_emb;
    int32_t off_freqs;
    int32_t off_rad_w0;
    int32_t off_rad_w1;
    int32_t off_pf_w0;
    int32_t off_pf_w1;
    int32_t off_wa1;
    int32_t off_wa2;
    int32_t off_wp2;
    int32_t off_fit_w0;
    int32_t off_fit_b0;
    int32_t off_fit_w1;
    int32_t off_fit_b1;
    int32_t off_fit_w2;
    int32_t off_fit_b2;
    int32_t off_fit_w3;
    int32_t off_fit_b3;
    int32_t n_params;
    int32_t max_step;
    int32_t decoupled_wd;
    float   beta1;
    float   beta2;
    float   eps;
    float   weight_decay;
    float   max_norm;
    float   om_beta1;          /* FP64-precomputed (float)(1.0 - (double)beta1) for bit-exact Adam parity */
    double  beta2_f64;
    int32_t n_type_emb_elems;  /* dynamic ntypes * 8 (e.g. 118 * 8 = 944) */
    int32_t pad_i32;
    double  reserved_f64;
} TrainConfig;

/* Per-step immutable snapshot written once by F0/F1 CTA 0 (or K00) and read by F1..F5 (32 B) */
typedef struct {
    int32_t raw_step;
    int32_t prev_nonfinite;
    float   lr;
    float   step_size;
    float   inv_sqrt_bc2;
    float   pref_e;
    float   pref_f;
    int32_t pad0;
} TrainStepSnapshot;

/* Per-producer-CTA final gradient statistics for atomic-free parallel Adam (16 B) */
typedef struct {
    double   norm_sq;
    uint32_t bad;
    uint32_t pad0;
} TrainGradStats;

#endif /* DPA4C_TRAIN_ABI_H */

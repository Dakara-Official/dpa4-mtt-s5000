"""Fail-closed checks for the thirteen scheduled mp_31 units and the linked companion."""
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys

ABI_VERSION = 2710
GROUP_COUNTS = (16, 12, 14, 9, 17, 15, 4, 2, 10, 8, 12, 9, 13, 12, 6, 12, 13, 5, 14)  # 13 K2/M/G06-L/G06-M; 14 L-tier+G06-L K3; 15 S-tier; 16 :v18 G06-L/M; 17 :v18 L-tier x6; 18 :v19 S-tier; 19 :v19 L/M x6
KPART2 = "v10_k2_ro8_b4_kpart2_128t_e"

# Group 13 certified W12+W13 pure-FP32 K2 & M/G06-L/G06-M K12 units
K2_V14_BARRIERS = {
    "v12_k2_s1_robwdv2_64t_e0": 0,
    "v12_g06l_k12_p2_edge16_robwdv2_e0": 8,
    "v12_k12_o4_wsk4_edge16_c128_a08m_ro2_e0": 8,
    "v12_k12_o4_wsk4_edge16_c128_typed_t2_ro2_e0": 8,
    "v12_k12_o4_wsk4_edge16_c160_a01m_ro2_e0": 8,
    "v12_k12_o4_wsk4_edge16_c160_typed_a01m_ro2_e0": 8,
    "v12_k12_o4_wsk4_edge16_c192_a01m_ro2_e0": 8,
    "v12_k12_o4_wsk4_edge16_c192_typed_a01m_ro2_e0": 8,
    "v12_k12_owner_ns6_s32_robwdv2_edge16_e0": 9,
    "v12_k2_s1_3k_ro_fwd_save": 0,
    "v12_k2_s1_3k_fit_q6_64t": 0,
    "v12_k2_s1_3k_ro_bwd_load": 0,
    "v12_k2_s1_3k_fit_q6_128t": 0,
}
K2_V14_FENCES = {
}

# Group 15 certified :v16 W23+W24 S-tier units: (unit, threads, max_treg, min_lds, max_lds, barriers, ptrs, scalars)
STIER = {
    "v12_uber768_p8_b3_k1p4_fwd3_pack_e0": (1, 768, 128, 5440, 6144, 11, 15, 9),
    "v12_k3_sym_1te_64t_1bar_f0":          (2, 256,  96,  512, 1024,  1, 17, 7),
    "v12_k12_sn6_768t_p8_b3_k1p2_fwd3_e0": (3, 768,  80, 5440, 6144, 10,  7, 7),
    "v12_k12_sn6_768t_p8_b3_wpre_fwd3_e0": (4, 768,  80, 5440, 6144, 10,  7, 7),
    "v12_k12_a01s_ns12_pair10_e0":         (5, 384, 104, 7104, 7424,  9, 16, 7),
    "v12_k3_sym_1te_lms_64t_post_f0":      (6,  64, 112, 1472, 1600,  2, 17, 7),
}
STIER_FENCES = {
    "v12_k3_sym_1te_lms_64t_post_f0": 7,
}

# Group 16 certified :v18 G06-L & G06-M units: (unit, ptrs, scals, threads, max_treg, min_lds, max_lds, is_sqmma)
V18_G06 = {
    "v18_g06l_k1_p1rsq_cub":      ( 1,  8, 4, 128,  64,   4800,   6144, False),
    "v18_g06l_s1_48w_rt":         ( 2,  5, 6, 768, 104, 151552, 163840, True),
    "v18_g06l_k3_s16_pkt_f0":     ( 3, 17, 7, 128,  96,   1536,   2048, False),
    "v18_g06l_k3_s16_pkt_f1":     ( 4, 17, 7, 128,  96,   1536,   2048, False),
    "v18_g06l_k3_s16_pkt_efv_v0": ( 5,  6, 4, 128, 112,   1536,   2048, False),
    "v18_g06l_k3_s16_pkt_efv_v1": ( 6,  6, 4, 128, 160,   1536,   2048, False),
    "v18_g06m_k12_sq54_1b_e0":    ( 7, 11, 7, 512, 160, 139264, 151552, True),
    "v18_g06m_k12_sq54_1b_e1":    ( 8, 11, 7, 512, 160, 139264, 151552, True),
    "v18_g06m_k3_o16_cub_f0":     ( 9, 17, 7, 128,  96,   1024,   1280, False),
    "v18_g06m_k3_o16_cub_f1":     (10, 17, 7, 128,  96,   1024,   1280, False),
    "v18_g06m_k3_o16_cub_efv_v0": (11,  5, 4, 128, 112,   1024,   1280, False),
    "v18_g06m_k3_o16_cub_efv_v1": (12,  5, 4, 128, 160,   1024,   1280, False),
}

# Group 17 certified :v18 L-tier x6 units: (unit, ptrs, scals, threads, max_treg, max_lds, is_sqmma)
V18_G17 = {
    "v18_assign160_b1":         ( 1,  6, 4, 128,  48,    64, False),
    "v18_assign160_b2":         ( 2,  6, 4, 128,  48,    64, False),
    "v18_k1_cub_rsq_t2":        ( 3, 12, 4, 128,  96, 12288, False),
    "v18_k1_pkt_rsq_t3":        ( 4, 12, 4, 128,  96, 12288, False),
    "v18_k1_pkt_rsq_t3_c192":   (10, 12, 4, 128,  96, 16384, False),
    "v18_s1_48w_nored_e0":      ( 5, 12, 7, 768,  80, 98304, True),
    "v18_s1_48w_nored_e1":      ( 6, 12, 7, 768,  88, 98304, True),
    "v18_k3_pure95_pkt_rsq_e0": ( 7, 13, 3, 128, 112, 16384, False),
    "v18_k3_pure95_pkt_rsq_e1": ( 8, 13, 3, 128, 136, 16384, False),
    "v18_k3_pure95_cub_rsq_e0": (11, 13, 3, 128, 104, 16384, False),
    "v18_k3_pure95_cub_rsq_e1": (12, 13, 3, 128, 128, 16384, False),
    "v18_k4_baoab_mail4v4":     ( 9, 16, 3, 256,  64,  1024, False),
    "v18_k4_efv_mail4v4":       ( 9,  9, 2, 256,  64,  2560, False),
}

# Group 18 certified :v19 S-tier units: (unit, ptrs, scals, threads, max_treg, min_lds, max_lds, is_sqmma)
V19_G18 = {
    "v19_stier_a1s_sq48_cub_e0": (1, 11, 7, 768, 160, 140000, 163840, True),
    "v19_stier_a1s_sq48_cub_e1": (2, 11, 7, 768, 168, 140000, 163840, True),
    "v19_stier_k3_1te_2a128t_cub": (3, 17, 7, 128,  96,  1408,  2048, False),
    "v19_stier_k3_c4_w8_256t_cub": (4, 17, 7, 256,  96,  1280,  1536, False),
    "v19_stier_g6s_ub_fast8te":    (5, 15, 9, 768, 112,  4800,  6144, False),
}

# Group 19 certified :v19 L-tier & M-tier units: (unit, ptrs, scals, threads, max_treg, min_lds, max_lds, is_sqmma)
V19_G19 = {
    "v19_assign160_all":             ( 1,  6, 4, 128,  48,      0,     64, False),
    "v19_k1_ce42_p1rsq_t3":          ( 2, 12, 4, 128,  80,   8192,  12288, False),
    "v19_k1_ce42_p1rsq_t2":          ( 3, 12, 4, 128,  80,   8192,  12288, False),
    "v19_k3_arc8_ce42_r80_e0":       ( 4, 13, 3, 128,  96,   2048,   6144, False),
    "v19_k3_arc8_ce42_r80_e1":       ( 5, 13, 3, 128, 112,   2048,   6144, False),
    "v19_m_k1_ce42_typed_t3":        ( 6, 12, 4, 128,  80,   8192,  12288, False),
    "v19_m_k1_ce42_typed_t2":        ( 7, 12, 4, 128,  80,   8192,  12288, False),
    "v19_m_k1_ce42_untyped_t3":      ( 8, 12, 4, 128,  80,   8192,  12288, False),
    "v19_m_k1_ce42_untyped_t2":      ( 9, 12, 4, 128,  80,   8192,  12288, False),
    "v19_m_s1_48w_2b_rt":            (10, 12, 8, 768, 104, 147456, 163840, True),
    "v19_m_k3_4a32l_ce42_baoab_f0":  (11, 17, 7, 128,  96,   1024,   4096, False),
    "v19_m_k3_4a32l_ce42_baoab_f1":  (12, 17, 7, 128, 112,   1024,   4096, False),
    "v19_m_k3_4a32l_ce42_efv_v0":    (13, 10, 3, 128,  96,   1024,   4096, False),
    "v19_m_k3_4a32l_ce42_efv_v1":    (14, 10, 3, 128, 128,   1024,   4096, False),
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _pair(prefix, layout):
    return {prefix + str(variant): layout for variant in (0, 1)}


# Group number, pointer count, scalar count and CTA size. All pointers precede scalars.
KERNELS = {
    "v7_k1_compact_a08_p1": (1, 12, 4, 128),
    "v7_k1_lowreg_x4_p1": (1, 12, 4, 128),
    "v7_k1_compact_reg8_p1": (1, 12, 4, 128),
    **_pair("v7_k12_sn6_p2_fp64_e", (1, 7, 7, 192)),
    "v10_k12_sn6_p2_fwd3_e0": (1, 7, 7, 192),
    **_pair("v7_k3_e2a_dual_acc_efv_v", (1, 5, 4, 128)),
    **_pair("v7_k3_e2c_warp_direct_efv_v", (1, 5, 4, 128)),
    **_pair("v7_k3_s16_e2c_efv_v", (1, 5, 4, 128)),
    **_pair("v7_k3_s16_e2c_baoab_f", (1, 17, 7, 128)),
    "v7_k3_s16_p1_v0": (1, 11, 4, 128),
    "v7_k3_s8_128t_p1_v1": (1, 11, 4, 128),
    **_pair("v7_k2_ro8_b4_kpart4_regd_p1_e", (2, 18, 5, 128)),
    **_pair("v7_k2_ro8_b4_kpart4_u2_p1_e", (2, 18, 5, 128)),
    **_pair("v7_k2_ro8_u2_p1_id_e", (2, 18, 5, 64)),
    **_pair("v7_k2_ro8_u2_pd0_p1_id_e", (2, 18, 5, 64)),
    **_pair("v7_k2_s1_128_e", (2, 18, 5, 128)),
    "v7_k2_s1_repl_e0": (2, 18, 5, 128),
    "v7_k2_s1_live_e1": (2, 18, 5, 128),
    **_pair("v7_k12_wave32_b4_e", (3, 16, 7, 128)),
    **_pair("v7_k12_regd_b4_e", (3, 16, 7, 128)),
    **_pair("v7_k12_ns12_b4_e", (3, 16, 7, 384)),
    **_pair("v7_k12_a08_regd_b4_e", (3, 16, 7, 128)),
    **_pair("v7_k3_e2c_baoab_f", (3, 17, 7, 128)),
    **_pair("v7_k3_sym_1te_efv_v", (3, 5, 4, 64)),
    **_pair("v7_k3_sym_1te_baoab_f", (3, 17, 7, 64)),
    "v7_k1_a08_geom16": (4, 13, 4, 128),
    "v7_k1_lowreg_geom16": (4, 13, 4, 128),
    "v7_k3_s16_p1_geom16_v0": (4, 12, 4, 128),
    **_pair("v7_k2_s1_step1_direct_e", (4, 18, 5, 128)),
    **_pair("v7_k12_owner_ns6_b2_e", (4, 16, 7, 192)),
    **_pair("v7_k12_owner4_b4_e", (4, 16, 7, 128)),
    "v10_philox_tile32_gen": (5, 4, 3, 128),
    "v10_k3_s16_e2c_tape_baoab_f0": (5, 17, 7, 128),
    "v10_k3_sym_1te_tape_baoab_f0": (5, 17, 7, 64),
    "v10_k3_e2c_tape_baoab_f0": (5, 17, 7, 128),
    "v10_baoab_s21_tape": (5, 12, 3, 256),
    **_pair("v10_k12_owner_ns6_b2_s32_e", (5, 16, 7, 192)),
    "v10_k1_a08_nogeom": (5, 12, 4, 128),
    "v10_nb_assign_owner_slots": (5, 5, 3, 128),
    "v10_nb_assign_owner_slots_pack": (5, 6, 4, 128),
    "v10_k1_a08_halfgeom": (5, 13, 4, 128),
    "v10_k1_gen_halfgeom": (5, 13, 4, 128),
    "v10_k1_a08_halfgeom_pack": (5, 13, 4, 128),
    "v10_k1_gen_halfgeom_pack": (5, 13, 4, 128),
    "v10_k3_half_s16_sa": (5, 12, 5, 128),
    "v10_k3_half_s8_sa": (5, 12, 5, 128),
    "v10_baoab_gather_sa_w4_tape": (5, 15, 4, 128),
    **_pair("v10_k12_sn6_ro3w_e", (6, 7, 7, 192)),
    "v10_k12_sn6_ro3w_fwd3_e0": (6, 7, 7, 192),
    **_pair("v10_k12_ns12_ro3w_e", (6, 16, 7, 384)),
    **_pair("v10_k12_owner_ns6_s32_ro3w_e", (6, 16, 7, 192)),
    **_pair("v10_k12_owner4_wave32_ro_e", (6, 16, 7, 128)),
    "v10_k3_s16_par2_tape_baoab_f0": (6, 17, 7, 128),
    "v10_k3_s16_par2_c128_tape_baoab_f0": (6, 17, 7, 128),
    "v10_k3_order16_w32_c160_tape_baoab_f0": (6, 17, 7, 128),
    "v10_k3_order16_w32_c128_tape_baoab_f0": (6, 17, 7, 128),
    **_pair(KPART2, (6, 18, 5, 128)),
    "v10_g06l_k12_p2_e0": (7, 16, 7, 128),
    "v10_k12_o4_warp9_a08m_e0": (7, 16, 7, 128),
    "v10_k12_o4_warp9_a01m_e0": (7, 16, 7, 128),
    "v10_k12_o4_warp9_typed_a01m_e0": (7, 16, 7, 128),
    **_pair("v11_k2_b8_rfirst_scope_e", (8, 18, 5, 128)),
    "v11_k12_o4_warp9_edge16_a01m_e0": (9, 16, 7, 128),
    "v11_k12_o4_warp9_edge16_typed_a01m_e0": (9, 16, 7, 128),
    "v11_k12_o4_warp9_edge16_a08m_e0": (9, 16, 7, 128),
    "v11_g06l_k12_p2_edge16_e0": (9, 16, 7, 128),
    **_pair("v11_k3_order16_edge16_c128_tape_baoab_f", (9, 17, 7, 128)),
    **_pair("v11_k3_order16_edge16_c160_tape_baoab_f", (9, 17, 7, 128)),
    **_pair("v11_g06l_k3_s16_edge16_tape_baoab_f", (9, 17, 7, 128)),
    "v11_k12_sn6_ro3w_fwd3_edge16_e0": (10, 7, 7, 192),
    "v11_k12_sn6_p2_fwd3_edge16_e0": (10, 7, 7, 192),
    "v11_k12_ns12_ro3w_edge16_e0": (10, 16, 7, 384),
    "v11_k12_owner_ns6_s32_ro3w_edge16_e0": (10, 16, 7, 192),
    **_pair("v11_k3_sym_1te_edge16_tape_baoab_f", (10, 17, 7, 64)),
    **_pair("v11_k3_e2c_edge16_tape_baoab_f", (10, 17, 7, 128)),
    "v11_k12_a01s_ns12_wsk_e0": (11, 16, 7, 384),
    "v11_k12_o4_wsk4_edge16_c128_a08m_e0": (11, 16, 7, 128),
    "v11_k12_o4_warp9_edge16_c192_a08m_e0": (11, 16, 7, 128),
    "v11_k12_o4_warp9_edge16_c128_typed_t2_e0": (11, 16, 7, 128),
    "v11_k12_o4_warp9_edge16_c192_typed_t2_e0": (11, 16, 7, 128),
    "v11_k12_o4_warp9_edge16_c192_a01m_e0": (11, 16, 7, 128),
    "v11_k12_o4_warp9_edge16_c192_typed_a01m_e0": (11, 16, 7, 128),
    "v11_k3_order16_edge16_c192_t2_tape_baoab_f0": (11, 17, 7, 128),
    "v11_k3_order16_edge16_c192_t2_tape_baoab_f1": (11, 17, 7, 128),
    "v11_k3_order16_edge16_c192_t3_tape_baoab_f0": (11, 17, 7, 128),
    "v11_k3_order16_edge16_c192_t3_tape_baoab_f1": (11, 17, 7, 128),
    "v11_md_nblist_triclinic_mask": (11, 8, 4, 128),
    "v11_nb_assign_owner_slots_m192": (12, 5, 3, 128),
    "v11_nb_assign_owner_slots_m192_pack": (12, 6, 4, 128),
    "v11_k1_compact_m192_pack": (12, 13, 4, 128),
    "v11_k1_wide_m192_pack": (12, 13, 4, 128),
    "v11_k1_general_m192_pack": (12, 13, 4, 128),
    "v11_k1_general_m192": (12, 13, 4, 128),
    "v11_k3_half_s8_m192": (12, 13, 5, 128),
    "v11_k3_half_s16_m192": (12, 13, 5, 128),
    "v11_baoab_gather_sa_w4_m192_tape": (12, 16, 4, 128),
    "v12_k2_s1_robwdv2_64t_e0": (13, 18, 5, 64),
    "v12_g06l_k12_p2_edge16_robwdv2_e0": (13, 16, 7, 128),
    "v12_k12_o4_wsk4_edge16_c128_a08m_ro2_e0": (13, 16, 7, 128),
    "v12_k12_o4_wsk4_edge16_c128_typed_t2_ro2_e0": (13, 16, 7, 128),
    "v12_k12_o4_wsk4_edge16_c160_a01m_ro2_e0": (13, 16, 7, 128),
    "v12_k12_o4_wsk4_edge16_c160_typed_a01m_ro2_e0": (13, 16, 7, 128),
    "v12_k12_o4_wsk4_edge16_c192_a01m_ro2_e0": (13, 16, 7, 128),
    "v12_k12_o4_wsk4_edge16_c192_typed_a01m_ro2_e0": (13, 16, 7, 128),
    "v12_k12_owner_ns6_s32_robwdv2_edge16_e0": (13, 16, 7, 128),
    "v12_k2_s1_3k_ro_fwd_save": (13, 6, 5, 128),
    "v12_k2_s1_3k_fit_q6_64t": (13, 14, 4, 64),
    "v12_k2_s1_3k_ro_bwd_load": (13, 7, 3, 128),
    "v12_k2_s1_3k_fit_q6_128t": (13, 14, 4, 128),
    "v12_k1_half_compact_e16_sline_t2": (14, 12, 4, 128),
    "v12_k1_half_compact_e16_sline_t3": (14, 12, 4, 128),
    "v12_k3_half_e16_s8": (14, 11, 4, 128),
    "v12_k3_half_e16_s16_f3": (14, 11, 4, 128),
    "v12_k3_half_e16_ctapack_s16_f3": (14, 11, 4, 128),
    "v12_k3_half_e16_ctapack_s8_f3": (14, 11, 4, 128),
    "v12_baoab_gather_sa_w8_shfl64_tape": (14, 15, 4, 64),
    "v12_g06l_k3_s16_0bar_tape_baoab_f0": (14, 17, 7, 128),
    "v12_k3_half_e16_pure95_hf2_s16": (14, 11, 4, 128),
    "v12_k3_half_e16_pure95_s8": (14, 11, 4, 128),
    "v12_k3_half_e16_wscan_chunk_s16": (14, 11, 4, 128),
    "v12_k3_half_e16_wscan_chunk_s8": (14, 11, 4, 128),
    **{k: (15, ptrs, scals, nt) for k, (_, nt, _, _, _, _, ptrs, scals) in STIER.items()},
    **{k: (16, ptrs, scals, nt) for k, (_, ptrs, scals, nt, _, _, _, _) in V18_G06.items()},
    **{k: (17, ptrs, scals, nt) for k, (_, ptrs, scals, nt, _, _, _) in V18_G17.items()},
    **{k: (18, ptrs, scals, nt) for k, (_, ptrs, scals, nt, _, _, _, _) in V19_G18.items()},
    **{k: (19, ptrs, scals, nt) for k, (_, ptrs, scals, nt, _, _, _, _) in V19_G19.items()},
}

# Inclusive LMS bounds and maximum temporary registers per thread.
BUDGETS = {
    "v10_k12_sn6_p2_fwd3_e0": (2288, 2368, 96),
    "v7_k3_s16_e2c_efv_v0": (6336, 6336, 122),
    "v7_k3_s16_e2c_efv_v1": (6336, 6336, 150),
    "v7_k3_s16_e2c_baoab_f0": (6336, 6336, 126),
    "v7_k3_s16_e2c_baoab_f1": (6336, 6336, 126),
    "v7_k2_s1_128_e0": (16096, 16096, 94),
    "v7_k2_s1_128_e1": (16096, 16096, 102),
    "v7_k2_s1_repl_e0": (16720, 16720, 95),
    "v7_k2_s1_live_e1": (16096, 16096, 92),
    "v7_k3_s16_p1_v0": (6576, 6624, 107),
    "v7_k3_s8_128t_p1_v1": (8368, 8416, 128),
    "v7_k12_regd_b4_e0": (7120, 7168, 96),
    "v7_k12_ns12_b4_e0": (9552, 9600, 102),
    "v7_k12_ns12_b4_e1": (9552, 9600, 102),
    "v7_k12_a08_regd_b4_e0": (9984, 10016, 102),
    "v7_k12_a08_regd_b4_e1": (9984, 10016, 106),
    **_pair("v7_k3_e2c_baoab_f", (5504, 5600, 120)),
    "v7_k3_sym_1te_efv_v0": (1280, 1408, 124),
    "v7_k3_sym_1te_efv_v1": (1440, 1600, 152),
    **_pair("v7_k3_sym_1te_baoab_f", (1280, 1408, 128)),
    "v7_k1_a08_geom16": (12816, 12816, 61),
    "v7_k1_lowreg_geom16": (4880, 4880, 78),
    "v7_k3_s16_p1_geom16_v0": (2816, 2816, 93),
    "v7_k2_s1_step1_direct_e0": (15888, 15888, 93),
    "v7_k2_s1_step1_direct_e1": (15888, 16096, 104),
    "v7_k12_owner_ns6_b2_e0": (3360, 3392, 64),
    "v7_k12_owner_ns6_b2_e1": (3360, 3456, 76),
    "v7_k12_owner4_b4_e0": (17248, 17280, 96),
    "v7_k12_owner4_b4_e1": (17248, 17408, 108),
    "v10_philox_tile32_gen": (0, 16, 16),
    "v10_k3_s16_e2c_tape_baoab_f0": (6336, 6336, 108),
    "v10_k3_sym_1te_tape_baoab_f0": (1280, 1408, 108),
    "v10_k3_e2c_tape_baoab_f0": (5504, 5600, 112),
    "v10_baoab_s21_tape": (0, 16, 40),
    **_pair("v10_k12_owner_ns6_b2_s32_e", (3360, 3360, 60)),
    "v10_k1_a08_nogeom": (12816, 12816, 60),
    "v10_nb_assign_owner_slots": (0, 16, 20),
    "v10_nb_assign_owner_slots_pack": (0, 16, 28),
    "v10_k1_a08_halfgeom": (12816, 12816, 64),
    "v10_k1_gen_halfgeom": (4880, 4880, 78),
    "v10_k1_a08_halfgeom_pack": (12816, 12816, 64),
    "v10_k1_gen_halfgeom_pack": (4880, 4880, 78),
    "v10_k3_half_s16_sa": (2816, 2816, 100),
    "v10_k3_half_s8_sa": (4352, 4352, 100),
    "v10_baoab_gather_sa_w4_tape": (3072, 3088, 52),
    "v10_k12_sn6_ro3w_e0": (2288, 2368, 104),
    "v10_k12_sn6_ro3w_e1": (2288, 2432, 108),
    "v10_k12_sn6_ro3w_fwd3_e0": (2288, 2368, 104),
    "v10_k12_ns12_ro3w_e0": (9552, 9600, 106),
    "v10_k12_ns12_ro3w_e1": (9552, 9600, 108),
    "v10_k12_owner_ns6_s32_ro3w_e0": (3344, 3456, 66),
    "v10_k12_owner_ns6_s32_ro3w_e1": (3344, 3456, 76),
    "v10_k12_owner4_wave32_ro_e0": (17232, 17280, 104),
    "v10_k12_owner4_wave32_ro_e1": (17232, 17408, 108),
    "v10_k3_s16_par2_tape_baoab_f0": (13232, 13312, 102),
    "v10_k3_s16_par2_c128_tape_baoab_f0": (7856, 8000, 96),
    "v10_k3_order16_w32_c160_tape_baoab_f0": (5552, 5584, 106),
    "v10_k3_order16_w32_c128_tape_baoab_f0": (1712, 1744, 100),
    **_pair(KPART2, (8160, 8160, 122)),
    "v10_g06l_k12_p2_e0": (10464, 10464, 120),
    "v10_k12_o4_warp9_a08m_e0": (17248, 17248, 93),
    "v10_k12_o4_warp9_a01m_e0": (17248, 17248, 101),
    "v10_k12_o4_warp9_typed_a01m_e0": (17248, 17248, 101),
    "v11_k2_b8_rfirst_scope_e0": (19472, 20480, 104),
    "v11_k2_b8_rfirst_scope_e1": (19472, 20480, 112),
    "v11_k12_o4_warp9_edge16_a01m_e0": (17248, 17248, 101),
    "v11_k12_o4_warp9_edge16_typed_a01m_e0": (17248, 17248, 101),
    "v11_k12_o4_warp9_edge16_a08m_e0": (17248, 17248, 93),
    "v11_g06l_k12_p2_edge16_e0": (10464, 10464, 120),
    "v11_k3_order16_edge16_c128_tape_baoab_f0": (1056, 1056, 96),
    "v11_k3_order16_edge16_c128_tape_baoab_f1": (1056, 1056, 94),
    "v11_k3_order16_edge16_c160_tape_baoab_f0": (4896, 4896, 96),
    "v11_k3_order16_edge16_c160_tape_baoab_f1": (4896, 4896, 94),
    "v11_g06l_k3_s16_edge16_tape_baoab_f0": (5664, 5664, 96),
    "v11_g06l_k3_s16_edge16_tape_baoab_f1": (5664, 5664, 94),
    "v11_k12_sn6_ro3w_fwd3_edge16_e0": (2928, 3072, 76),
    "v11_k12_sn6_p2_fwd3_edge16_e0": (3952, 4096, 76),
    "v11_k3_sym_1te_edge16_tape_baoab_f0": (1296, 1296, 94),
    "v11_k3_sym_1te_edge16_tape_baoab_f1": (1296, 1296, 98),
    "v11_k12_ns12_ro3w_edge16_e0": (9552, 9600, 104),
    "v11_k12_owner_ns6_s32_ro3w_edge16_e0": (4560, 4608, 60),
    **_pair("v11_k3_e2c_edge16_tape_baoab_f", (4864, 4928, 96)),
    "v11_k12_a01s_ns12_wsk_e0": (6576, 9568, 104),
    "v11_k12_o4_wsk4_edge16_c128_a08m_e0": (9696, 9696, 96),
    "v11_k12_o4_warp9_edge16_c192_a08m_e0": (17248, 17248, 96),
    "v11_k12_o4_warp9_edge16_c128_typed_t2_e0": (17248, 17248, 96),
    "v11_k12_o4_warp9_edge16_c192_typed_t2_e0": (17248, 17248, 96),
    "v11_k12_o4_warp9_edge16_c192_a01m_e0": (17248, 17248, 101),
    "v11_k12_o4_warp9_edge16_c192_typed_a01m_e0": (17248, 17248, 101),
    "v11_k3_order16_edge16_c192_t2_tape_baoab_f0": (1056, 1056, 90),
    "v11_k3_order16_edge16_c192_t2_tape_baoab_f1": (1056, 1056, 90),
    "v11_k3_order16_edge16_c192_t3_tape_baoab_f0": (4896, 4896, 90),
    "v11_k3_order16_edge16_c192_t3_tape_baoab_f1": (4896, 4896, 90),
    "v11_md_nblist_triclinic_mask": (16, 32, 84),
    "v11_nb_assign_owner_slots_m192": (0, 16, 32),
    "v11_nb_assign_owner_slots_m192_pack": (0, 16, 32),
    "v11_k1_compact_m192_pack": (12816, 12816, 64),
    "v11_k1_wide_m192_pack": (16912, 16912, 64),
    "v11_k1_general_m192_pack": (4880, 4880, 78),
    "v11_k1_general_m192": (4880, 4880, 78),
    "v11_k3_half_s8_m192": (4352, 4352, 104),
    "v11_k3_half_s16_m192": (2816, 2816, 104),
    "v11_baoab_gather_sa_w4_m192_tape": (3072, 3088, 44),
    "v12_k2_s1_robwdv2_64t_e0": (7936, 8192, 96),
    "v12_g06l_k12_p2_edge16_robwdv2_e0": (9680, 9984, 120),
    "v12_k12_o4_wsk4_edge16_c128_a08m_ro2_e0": (9696, 9728, 96),
    "v12_k12_o4_wsk4_edge16_c128_typed_t2_ro2_e0": (9696, 9728, 96),
    "v12_k12_o4_wsk4_edge16_c160_a01m_ro2_e0": (11984, 12288, 104),
    "v12_k12_o4_wsk4_edge16_c160_typed_a01m_ro2_e0": (11984, 12288, 104),
    "v12_k12_o4_wsk4_edge16_c192_a01m_ro2_e0": (14032, 14336, 104),
    "v12_k12_o4_wsk4_edge16_c192_typed_a01m_ro2_e0": (14032, 14336, 104),
    "v12_k12_owner_ns6_s32_robwdv2_edge16_e0": (3328, 4096, 96),
    "v12_k2_s1_3k_ro_fwd_save": (7168, 8192, 64),
    "v12_k2_s1_3k_fit_q6_64t": (6144, 6656, 80),
    "v12_k2_s1_3k_ro_bwd_load": (9984, 12288, 64),
    "v12_k2_s1_3k_fit_q6_128t": (12288, 12800, 88),
    "v12_k1_half_compact_e16_sline_t2": (8704, 12288, 72),
    "v12_k1_half_compact_e16_sline_t3": (10992, 12288, 64),
    "v12_k3_half_e16_s8": (4352, 4352, 104),
    "v12_k3_half_e16_s16_f3": (2112, 2560, 112),
    "v12_k3_half_e16_ctapack_s16_f3": (5184, 8192, 112),
    "v12_k3_half_e16_ctapack_s8_f3": (12288, 16384, 112),
    "v12_baoab_gather_sa_w8_shfl64_tape": (0, 64, 48),
    "v12_g06l_k3_s16_0bar_tape_baoab_f0": (3840, 4096, 104),
    "v12_k3_half_e16_pure95_hf2_s16": (10400, 11264, 96),
    "v12_k3_half_e16_pure95_s8": (3840, 4608, 104),
    "v12_k3_half_e16_wscan_chunk_s16": (7584, 8192, 120),
    "v12_k3_half_e16_wscan_chunk_s8": (11904, 12288, 120),
    **{k: (min_lds, max_lds, max_treg) for k, (_, _, max_treg, min_lds, max_lds, _, _, _) in STIER.items()},
    **{k: (min_lds, max_lds, max_treg) for k, (_, _, _, _, max_treg, min_lds, max_lds, _) in V18_G06.items()},
    **{k: (0, max_lds, max_treg) for k, (_, _, _, _, max_treg, max_lds, _) in V18_G17.items()},
    **{k: (min_lds, max_lds, max_treg) for k, (_, _, _, _, max_treg, min_lds, max_lds, _) in V19_G18.items()},
    **{k: (min_lds, max_lds, max_treg) for k, (_, _, _, _, max_treg, min_lds, max_lds, _) in V19_G19.items()},
}


# Scheduled block fences only. Warp fences do not synchronize different rows.
W22_BARRIERS = {name: 14 if "g06l" in name else 9 for name, spec in KERNELS.items() if spec[0] == 7}
W27_BARRIERS = {
    "v11_k12_sn6_ro3w_fwd3_edge16_e0": 19,
    "v11_k12_sn6_p2_fwd3_edge16_e0": 17,
    **_pair("v11_k3_sym_1te_edge16_tape_baoab_f", 2),
}
W28_BARRIERS = {
    "v11_k12_ns12_ro3w_edge16_e0": 20,
    "v11_k12_owner_ns6_s32_ro3w_edge16_e0": 19,
    **_pair("v11_k3_e2c_edge16_tape_baoab_f", 1),
}
V11_BARRIERS = {
    **_pair("v11_k2_b8_rfirst_scope_e", 0),
    "v11_k12_o4_warp9_edge16_a01m_e0": 9,
    "v11_k12_o4_warp9_edge16_typed_a01m_e0": 9,
    "v11_k12_o4_warp9_edge16_a08m_e0": 9,
    "v11_g06l_k12_p2_edge16_e0": 14,
    **_pair("v11_k3_order16_edge16_c128_tape_baoab_f", 1),
    **_pair("v11_k3_order16_edge16_c160_tape_baoab_f", 1),
    **_pair("v11_g06l_k3_s16_edge16_tape_baoab_f", 1),
    **W27_BARRIERS,
    **W28_BARRIERS,
    "v11_k12_a01s_ns12_wsk_e0": 14,
    "v11_k12_o4_wsk4_edge16_c128_a08m_e0": 8,
    "v11_k12_o4_warp9_edge16_c192_a08m_e0": 9,
    "v11_k12_o4_warp9_edge16_c128_typed_t2_e0": 9,
    "v11_k12_o4_warp9_edge16_c192_typed_t2_e0": 9,
    "v11_k12_o4_warp9_edge16_c192_a01m_e0": 9,
    "v11_k12_o4_warp9_edge16_c192_typed_a01m_e0": 9,
    "v11_k3_order16_edge16_c192_t2_tape_baoab_f0": 1,
    "v11_k3_order16_edge16_c192_t2_tape_baoab_f1": 1,
    "v11_k3_order16_edge16_c192_t3_tape_baoab_f0": 1,
    "v11_k3_order16_edge16_c192_t3_tape_baoab_f1": 1,
    "v11_md_nblist_triclinic_mask": 2,
    "v11_nb_assign_owner_slots_m192": 0,
    "v11_nb_assign_owner_slots_m192_pack": 0,
    "v11_k1_compact_m192_pack": 1,
    "v11_k1_wide_m192_pack": 1,
    "v11_k1_general_m192_pack": 1,
    "v11_k1_general_m192": 1,
    "v11_k3_half_s8_m192": 1,
    "v11_k3_half_s16_m192": 1,
    "v11_baoab_gather_sa_w4_m192_tape": 1,
}
# The final C128 kick drops the parameter fence with the tape reader.
V11_FENCES = {
    **_pair("v11_k2_b8_rfirst_scope_e", 6),
    "v11_k3_order16_edge16_c128_tape_baoab_f0": 18,
    "v11_k3_order16_edge16_c128_tape_baoab_f1": 17,
    **_pair("v11_k3_order16_edge16_c160_tape_baoab_f", 7),
    **_pair("v11_g06l_k3_s16_edge16_tape_baoab_f", 16),
    "v11_k12_sn6_ro3w_fwd3_edge16_e0": 0,
    "v11_k12_sn6_p2_fwd3_edge16_e0": 0,
    **_pair("v11_k3_sym_1te_edge16_tape_baoab_f", 7),
    "v11_k12_ns12_ro3w_edge16_e0": 0,
    "v11_k12_owner_ns6_s32_ro3w_edge16_e0": 0,
    **_pair("v11_k3_e2c_edge16_tape_baoab_f", 7),
    "v11_k3_order16_edge16_c192_t2_tape_baoab_f0": 18,
    "v11_k3_order16_edge16_c192_t2_tape_baoab_f1": 17,
    "v11_k3_order16_edge16_c192_t3_tape_baoab_f0": 7,
    "v11_k3_order16_edge16_c192_t3_tape_baoab_f1": 7,
    "v11_k3_half_s8_m192": 7,
    "v11_k3_half_s16_m192": 7,
}


W2_BARRIERS = {
    name: (0 if ("gather" in name or "_k1_" in name or "0bar" in name)
           else 4 if "_ctapack_s8_" in name else 2 if "_ctapack_" in name else 1)
    for name, spec in KERNELS.items() if spec[0] == 14
}
W2_FENCES = {
    name: (0 if "gather" in name else
           17 if "0bar" in name else
           3 if "_k1_" in name else
           3 if ("_ctapack_" in name or "_mlp_f3_" in name or "_f3_" in name or name.endswith("_f3")) else
           0 if "_mlp_f0_" in name else 7)
    for name, spec in KERNELS.items() if spec[0] == 14
}
W2_BARRIERS.update({
    "v12_k3_half_e16_pure95_hf2_s16": 2,
    "v12_k3_half_e16_pure95_s8": 1,
    "v12_k3_half_e16_wscan_chunk_s16": 4,
    "v12_k3_half_e16_wscan_chunk_s8": 4,
})
W2_FENCES.update({
    "v12_k1_half_compact_e16_sline_t2": 5,
    "v12_k1_half_compact_e16_sline_t3": 5,
    "v12_k3_half_e16_pure95_hf2_s16": 4,
    "v12_k3_half_e16_pure95_s8": 4,
    "v12_k3_half_e16_wscan_chunk_s16": 5,
    "v12_k3_half_e16_wscan_chunk_s8": 3,
})


def arg_widths(name):
    _, pointers, scalars, _ = KERNELS[name]
    return [8] * pointers + [4] * scalars


def decode(data):
    offset = 0

    def take(n):
        nonlocal offset
        offset += n
        if offset > len(data):
            raise ValueError("truncated MessagePack")
        return data[offset-n:offset]

    def number(size):
        return int.from_bytes(take(size), "big")

    def item():
        tag = number(1)
        if tag < 128 or tag >= 224:
            return tag if tag < 128 else tag-256
        if tag < 144 or tag in (222, 223):
            n = tag-128 if tag < 144 else number(2 if tag == 222 else 4)
            return {item(): item() for _ in range(n)}
        if tag < 160 or tag in (220, 221):
            n = tag-144 if tag < 160 else number(2 if tag == 220 else 4)
            return [item() for _ in range(n)]
        if tag < 192 or tag in (217, 218, 219):
            n = tag-160 if tag < 192 else number(1 << (tag-217))
            return take(n).decode()
        if tag in (192, 194, 195):
            return {192: None, 194: False, 195: True}[tag]
        if tag in (196, 197, 198):
            return take(number(1 << (tag-196)))
        if 202 <= tag <= 211:
            fmt = ">" + "fdBHIQbhiq"[tag-202]
            return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]
        raise ValueError(f"unexpected MessagePack tag {tag}")

    return item()


def elf(path, names, *, show_ltier=False):
    buf = path.read_bytes()
    require(buf[:6] == b"\x7fELF\x02\x01" and struct.unpack_from("<HH", buf, 16) == (3, 253),
            f"{path} must be a little-endian MTGPU ELF64 shared object")
    off = struct.unpack_from("<Q", buf, 40)[0]
    size, count = struct.unpack_from("<HH", buf, 58)
    require(size >= 64 and off and count and off+size*count <= len(buf), "invalid sections")
    sections = [struct.unpack_from("<IIQQQQIIQQ", buf, off+i*size) for i in range(count)]
    symbols, records = set(), {}
    for _, kind, _, _, start, length, link, _, _, step in sections:
        end = start+length
        require(kind == 8 or end <= len(buf), "truncated ELF section")
        if kind == 3:
            require(b".fake" not in buf[start:end], "forbidden ELF string table symbol")
        if kind in (2, 11):
            strings = sections[link]
            require(step >= 24 and strings[1] == 3 and end <= len(buf), "bad dynsym")
            table = buf[strings[4]:strings[4]+strings[5]]
            for p in range(start, end, step):
                key, info, other, section = struct.unpack_from("<IBBH", buf, p)
                if (info >> 4 in (1, 2) and info & 15 in (0, 2) and other & 3 in (0, 3)
                        and 0 < section < count and sections[section][5]):
                    name = table[key:].split(b"\0", 1)[0].decode()
                    require(".fake" not in name, f"invalid symbol {name}")
                    if kind == 11 and name and not name.endswith("_ConstCalcProg"):
                        symbols.add(name)
        if kind != 7:
            continue
        p = start
        while p+12 <= end:
            ns, ds, _ = struct.unpack_from("<III", buf, p)
            p += 12 + ((ns+3) & ~3)
            require(p+ds <= end <= len(buf), "truncated ELF note")
            payload = buf[p:p+ds]
            p += (ds+3) & ~3
            try:
                note = decode(payload)
            except (ValueError, IndexError, struct.error):
                continue
            if isinstance(note, dict):
                for key in ("mtgpu.kernels", "amdhsa.kernels", "kernels"):
                    for rec in note.get(key, []):
                        name = rec[".name"]
                        if name.endswith("_ConstCalcProg"):
                            continue
                        require(name not in records, f"duplicate metadata for {name}")
                        records[name] = rec
    require(names and symbols == names == records.keys(),
            f"ELF roster mismatch, symbols {symbols ^ names}, notes {records.keys() ^ names}")
    if show_ltier:
        # Print every linked candidate even if a subsequent budget or MIR gate fails.
        for name in W2_FENCES:
            rec = records[name]
            regs = rec[".temp_reg_count"]
            lds = shared_size(rec)
            warps = rec.get(".max_warps", resident_blocks(14, 128, regs, lds)*4)
            print(f"W2_RESOURCE {name} TREG={regs} priv={rec['.private_memory_size']} "
                  f"LDS={lds} max_warps={warps}", flush=True)
    return {name: inspect_note(name, rec) for name, rec in records.items()}


def shared_size(rec, limit=49152):
    values = [rec[k] for k in (".local_memory_size", ".shared_memory_size",
                               ".group_segment_fixed_size") if k in rec]
    require(values and all(type(v) is int and 0 <= v <= limit for v in values), f"invalid LDS {values}")
    return max(values)


def resident_blocks(group, threads, regs, mem):
    if group in (10, 11, 12, 13, 14, 15, 16, 18, 19):
        regs, mem = (regs + 7) & ~7, (mem + 4095) & ~4095
    return min(3072 // threads, 131072 // (threads * regs), 196608 // max(1, mem))


def inspect_layout(name, rec, widths):
    """Require contiguous dword offsets, one argument bank and no spill metadata."""
    args = [a[".argBase"] for a in rec[".args"] if a.get(".kind") == 18]
    # Some MTGPU notes expose only the dword offsets. Validate the actual
    # contiguous span in either format, including nonzero parameter bases.
    span = (args[-1][".offset"]-args[0][".offset"])*4 + args[-1][".size"] if args else 0
    arg = rec.get(".kernarg_segment_size", span)
    require(all(type(a[".size"]) is int and type(a[".align"]) is int for a in args)
            and [a[".size"] for a in args] == widths and type(arg) is int
            and arg == span == sum(widths) <= 164,
            f"{name} unexpected arguments {args}, bytes {arg}")
    end = None
    for a, width in zip(args, widths):
        offset, align = a[".offset"]*4, a[".align"]
        require(type(a[".offset"]) is int and offset >= 0 and align == width and offset % align == 0 and (end is None or offset == end),
                f"{name} invalid or overlapping argument {a}")
        end = offset+width
    require(len({a.get(".reg_bank", 0) for a in args}) == 1 and len(args) <= 24, f"{name} split argument bank")
    if not (name in V18_G17 and not V18_G17[name][6]) and not (name in V19_G18 and V19_G18[name][7]) and name != "v19_assign160_all":
        require(all(rec.get(k, True) in (1, True, "true") for k in (".lso", ".lso_enabled", ".enable_lso")), f"{name} LSO disabled")
    require(all(rec.get(k, 0) == 0 for k in (".spill_count", ".spill_size", ".spill_memory_size",
                ".spill_reg_count", ".spilled_reg_count", ".spill_sgpr_count", ".spill_vgpr_count", ".sgpr_spill_count", ".vgpr_spill_count")),
            f"{name} nonzero spill metadata")
    return arg


def inspect_note(name, rec):
    arch, treg = rec[".arch_id"], rec[".temp_reg_count"]
    private = [rec[k] for k in (".private_memory_size", ".private_segment_fixed_size",
                                ".private_segment_size") if k in rec]
    lds_limit = (163840 if ((name in V19_G19 and V19_G19[name][7]) or (name in V19_G18 and V19_G18[name][7]))
                 else 196608 if name in V18_G06
                 else 98304 if (name in V18_G17 and V18_G17[name][6])
                 else 49152)
    shared = shared_size(rec, lds_limit)
    arg = inspect_layout(name, rec, arg_widths(name))
    require(arch == 310 and ".private_memory_size" in rec and all(type(v) is int and v == 0 for v in private)
            and type(treg) is int and treg > 0, f"{name} arch={arch} treg={treg} priv={private} LDS={shared}")
    group, _, _, threads = KERNELS[name]
    if name in BUDGETS:
        minimum, maximum, registers = BUDGETS[name]
        min_lds = max(0, minimum - 16) if os.environ.get("DPA4C_AUDIT_LMS0") == "1" else minimum
        require(min_lds <= shared <= maximum and treg <= registers,
                f"{name} budget exceeded, TREG={treg} LDS={shared}")
    blocks = resident_blocks(group, threads, treg, shared)
    warps_per_cta = threads // 32
    warps = rec.get(".max_warps", blocks * warps_per_cta)
    require(blocks > 0 and type(warps) is int and warps > 0, f"{name} cannot be resident")
    if group == 13:
        goal = (20 if threads == 64 else
                8 if threads == 192 else
                9 if ("_o4_wsk4_" in name and "_a01m_" in name) else
                10 if "_o4_wsk4_" in name else
                8 if "g06l" in name else 10)
        require(min(blocks, warps // warps_per_cta) >= goal, f"{name} requires {warps_per_cta*goal} resident warps")
        require(threads in (64, 128, 192) and rec.get(".has_barrier") == int(bool(K2_V14_BARRIERS[name]))
                and not rec.get(".has_sqmma_conv") and
                all(rec.get(k, threads) == threads for k in (".threads", ".max_threads_per_block",
                    ".max_flat_workgroup_size", ".max_block_size")), f"{name} Group 13 CTA metadata")
    if group == 14:
        goal = (12 if ("_k1_" in name and name.endswith("_t3")) else
                14 if "_k1_" in name else
                20 if ("gather" in name and threads == 64) else
                16 if "gather" in name else
                8 if ("_ctapack_" in name or "_wscan_chunk_" in name) else 9)
        require(min(blocks, warps // warps_per_cta) >= goal, f"{name} requires {warps_per_cta*goal} resident warps")
        require(rec.get(".has_barrier") == int(bool(W2_BARRIERS[name])) and not rec.get(".has_sqmma_conv") and
                all(rec.get(k, threads) == threads for k in (".threads", ".max_threads_per_block",
                    ".max_flat_workgroup_size", ".max_block_size")), f"{name} CTA metadata")
    if group == 15:
        bounds = (".threads", ".max_threads_per_block", ".max_flat_workgroup_size")
        require(threads in (64, 128, 256, 384, 768)
                and all(rec[k] == threads for k in bounds if k in rec)
                and rec.get(".max_block_size", threads) == threads
                and arg == sum(arg_widths(name)) and arg in (84, 156, 164),
                f"{name} S-tier launch ABI mismatch")
        require(rec.get(".has_barrier") == 1 and not rec.get(".has_sqmma_conv"), f"{name} S-tier metadata")
    if group == 16:
        bounds = (".threads", ".max_threads_per_block", ".max_flat_workgroup_size")
        is_sqmma = V18_G06[name][7]
        require(threads in (128, 512, 768)
                and all(rec[k] == threads for k in bounds if k in rec)
                and rec.get(".max_block_size", threads) == threads
                and arg == sum(arg_widths(name)) <= 164,
                f"{name} Group 16 launch ABI mismatch")
        if not is_sqmma:
            require(not rec.get(".has_sqmma_conv"), f"{name} Group 16 forbidden MMA")
    if group == 17:
        bounds = (".threads", ".max_threads_per_block", ".max_flat_workgroup_size")
        require(threads in (128, 256, 768)
                and all(rec[k] == threads for k in bounds if k in rec)
                and rec.get(".max_block_size", threads) == threads
                and arg == sum(arg_widths(name)) <= 164,
                f"{name} Group 17 launch ABI mismatch")
        if not V18_G17[name][6]:
            require(not rec.get(".has_sqmma_conv"), f"{name} unexpected SQMMA on non-S1 unit")
    if group == 18:
        bounds = (".threads", ".max_threads_per_block", ".max_flat_workgroup_size")
        require(threads in (128, 256, 768)
                and all(rec[k] == threads for k in bounds if k in rec)
                and rec.get(".max_block_size", threads) == threads
                and arg == sum(arg_widths(name)) <= 164,
                f"{name} Group 18 launch ABI mismatch")
        if not V19_G18[name][7]:
            require(not rec.get(".has_sqmma_conv"), f"{name} Group 18 forbidden MMA")
    if group == 19:
        bounds = (".threads", ".max_threads_per_block", ".max_flat_workgroup_size")
        require(threads in (128, 768)
                and all(rec[k] == threads for k in bounds if k in rec)
                and rec.get(".max_block_size", threads) == threads
                and arg == sum(arg_widths(name)) <= 164,
                f"{name} Group 19 launch ABI mismatch")
        if not V19_G19[name][7]:
            require(not rec.get(".has_sqmma_conv"), f"{name} Group 19 forbidden MMA")
    if name == "v10_k12_sn6_p2_fwd3_e0":
        require(min(blocks, warps // 6) >= 7, f"{name} requires at least 42 resident warps")
    if group in (7, 8, 9, 10, 11, 12) or name.startswith(KPART2):
        # The source audit verifies launch bounds even when mcc omits them from the note.
        bounds = (".threads", ".max_threads_per_block", ".max_flat_workgroup_size")
        require(threads in ((64, 128, 192, 384) if group in (8, 9, 10, 11, 12) else (128,)) and
                all(rec[k] == threads for k in bounds if k in rec), f"{name} expected a {threads}-thread CTA")
        goal = 10 if "a08m" in name else 9 if "a01m" in name else 8
        if group in (8, 9, 10, 11, 12):
            require(rec.get(".max_block_size", threads) == threads and arg <= 164, f"{name} launch ABI")
            require(not rec.get(".has_sqmma_conv"), f"{name} forbidden MMA")
            require(rec.get(".has_barrier") in (0, 1) and bool(rec[".has_barrier"]) == bool(V11_BARRIERS[name]),
                    f"{name} unexpected CTA barrier metadata")
            if name == "v11_k12_o4_warp9_edge16_c192_a08m_e0" or name.endswith("_typed_t2_e0"):
                # The group 11 two-species tiles use 17248 B, rounded to
                # 20 KiB in group 11 so 192 KiB holds nine 128-thread CTAs.
                goal = 9
            elif threads == 384:
                goal = 3
            elif threads == 192:
                goal = 8
            elif threads == 64:
                goal = 19 if name.endswith("_f1") else 21
            elif group == 12:
                goal = 9 if "_k3_" in name else 8
            elif group == 10:
                goal = 4  # W28 E2C covers 216 CTAs on 56 MPs.
            elif "_k2_" in name:
                goal = 9
            elif "_k3_" in name:
                goal = 10
        require(min(blocks, warps // warps_per_cta) >= goal, f"{name} cannot fit {56*goal} CTAs on 56 MPs")
        if group == 7:
            require(rec.get(".max_block_size", 128) == 128 and arg == 156, f"{name} launch ABI")
    return dict(group=group, arch=arch, TREG=treg, LDS=shared, private_memory_size=0,
                threads=threads, args_B=arg, max_warps=warps)


unsafe = re.compile(
    r"LSU[._][\w.]*(?:B256|B512|BST[34]|VOLATILE)|B256[._]BST[34]|B512|PRIVATE|\.fake|"
    r"EARLY[._]FMOVC[._]BST2|TF32|BF16|FP16|[._]F16(?:[._]|\b)|WMMA", re.I)
legacy_b256 = re.compile(r"\bLSU[._]LD[._](?:\w+?[._])?B256", re.I)
wide = re.compile(r"\bLMA_(LD|ST)_(B256|B128|U64|B64|F64|S64)(?:_BST(\d+))?_(NOIDX|IDX)\b")
empty_asm = re.compile(r'\bINLINEASM\s+&?""(?=\s|,|$)')


def _regs(text):
    return {(k.lower(), int(n)) for k, n in re.findall(r"(?<![a-z0-9])(temp|sh|r|s|t)(\d+)", text, re.I)}


def scalar_io(name):
    return name == "v11_md_nblist_triclinic_mask" or name.startswith(("v11_nb_", "v11_baoab_"))


def check_loads(name, body):
    errs = []
    aligned_bst = 0
    if name in K2_V14_BARRIERS:
        sync = len(re.findall(r"\bASYNC[._]SYNC\b", body, re.I))
        require(sync == K2_V14_BARRIERS[name], f"{name} CTA barrier {sync} != {K2_V14_BARRIERS[name]}")
        exp_fen = K2_V14_FENCES.get(name, 0)
        require(len(empty_asm.findall(body)) == exp_fen, f"{name} unexpected fences != {exp_fen}")
        bad = re.search(r"FMA[._][\w.]*BST4|B256|SPILL|VOLATILE|[._](?:HHHH|BBBB|H16)\b|SQMMA|"
                        r"BFLOAT16|FLOAT16|\b(?:misaligned|unaligned|F16|HALF)\b", body, re.I)
        require(not bad, f"{name} forbidden MIR {bad and bad[0]}")
        require(re.search(r"\bLSU[._]ST[._]B128", body, re.I), f"{name} packet store")
    if name in W2_FENCES:
        if "_pure95_" in name or "_wscan_chunk_" in name:
            extra = re.search(r"\bLSU[._][\w.]*BST[34]|"
                              r"\bLMA[._](?:LD|ST)[._](?:B256|B128|U64|B64|F64|S64)[._]BST[34]|"
                              r"U32[._]BST4|FMA[._][\w.]*BST4|"
                              r"EARLY[._]FMOVC[._]BST2|DFDIV|B512|B256|SPILL|VOLATILE", body, re.I)
            require(not extra, f"{name} WScan forbidden MIR {extra and extra[0]}")
        require(len(re.findall(r"\bASYNC[._]SYNC\b", body, re.I)) == W2_BARRIERS[name], f"{name} CTA barrier")
        require(len(empty_asm.findall(body)) == W2_FENCES[name], f"{name} wrong compiler fences")
        # Alignment of the immediate operands alone did not rule out a
        # fault on mp_31. Keep aligned scalar LMS operations legal.
        bad = re.search(r"\bLMA[._](?:LD|ST)[._]B128[._]BST[34]|"
                        r"B256|SPILL|VOLATILE|[._](?:HHHH|BBBB|H16)\b|SQMMA|"
                        r"BFLOAT16|FLOAT16|\b(?:misaligned|unaligned|F16|HALF)\b", body, re.I)
        require(not bad, f"{name} forbidden MIR {bad and bad[0]}")
        loads = len(re.findall(r"\bLSU[._]LD[._]B128", body, re.I))
        require(loads >= (2 if "gather" in name and "w8_shfl64" not in name else 1), f"{name} packet loads")
        if "gather" not in name and "_tape_baoab_" not in name:
            require(re.search(r"\bLSU[._]ST[._]B128", body, re.I), f"{name} packet store")
    if name in V11_BARRIERS and KERNELS[name][0] >= 10:
        sync = len(re.findall(r"\bASYNC[._]SYNC\b", body, re.I))
        require(sync == V11_BARRIERS[name], f"{name} unexpected CTA barriers {sync}")
    if name in V11_BARRIERS:
        require(len(empty_asm.findall(body)) == V11_FENCES.get(name, 0), f"{name} unexpected fence count")
        require(not re.search(r"B256|SPILL|[._](?:HHHH|BBBB|H16)\b|SQMMA|BFLOAT16|FLOAT16|"
                              r"\b(?:misaligned|unaligned|F16|HALF)\b", body, re.I), f"{name} forbidden MIR")
        for op in ("LD", "ST"):
            if (scalar_io(name) or (op == "LD" and "_k12_" in name and "wsk" not in name)
                    or (op == "ST" and "_k3_" in name)):
                continue
            count = len(re.findall(r"\bLSU[._]" + op + r"[._]B128", body, re.I))
            require(count >= (19 if name.startswith("v11_k3_e2c_") else 1), f"{name} {op}128 count {count}")
    if name in W22_BARRIERS or V11_BARRIERS.get(name):
        require(re.search(r"\bLMA[._]LD[._]", body, re.I), f"{name} missing LMS loads")
        if "g06l" in name and "_k12_" in name:
            require(not re.search(r"ADDRSPACECAST|CVTA|GENERIC[._]TO[._](?:SHARED|LMS)", body, re.I),
                    f"{name} unexpected LMS conversion")
    if name.startswith(KPART2):
        require(re.search(r"\bLMA[._]", body, re.I), f"{name} missing shared memory operations")
    if (name in W22_BARRIERS or name.startswith((KPART2, "v10_k3_order16_",
                                                "dpa4c_md_cell_nblist_v2_runs_coop", "dpa4c_md_cell_rows4"))
            or name.endswith(("_fwd3_e0", "_pack"))):
        bad = re.search(r"B256|SPILL|(?:FMA|MUL|ADD)\w*[._](?:HHHH|BBBB)|\b(?:F16|misaligned|unaligned)\b", body, re.I)
        if bad:
            errs.append(f"{name} forbidden MIR {bad[0]}")
        if name not in PAR2_FENCES and re.search("INLINEASM", body, re.I):
            errs.append(f"{name} unexpected inline assembly")
    for line in body.splitlines():
        bad = unsafe.search(line)
        if re.search("volatile", line, re.I) and not (
                (name.startswith(("v7_k3_", "v10_k3_", "v11_k3_e2c_")) and re.search(r"\bLMA[._]LD[._]", line, re.I)
                 or name.startswith("dpa4c_") and re.search(r"\bLMA[._](LD|ST)[._]", line, re.I))
                and not re.search(r"LSU[._]", line, re.I)):
            errs.append(f"{name} forbidden memory access {line.strip()}")
        if re.search(r"\bINLINEASM", empty_asm.sub("", line), re.I):
            errs.append(f"{name} nonempty inline instruction {line.strip()}")
        if bad:
            if name.startswith(("dpa4c_k1_", "dpa4c_k3_")) and legacy_b256.search(line) and not re.search(r"B256[._]BST[34]|VOLATILE", line, re.I):
                dest, sep, srcs = line.partition(" = ")
                dst, base = _regs(dest), _regs(srcs.split(",")[0])
                if sep and len(dst) == 8 and base and dst.isdisjoint(base):
                    continue
            errs.append(f"{name} forbidden opcode {bad[0]}: {line.strip()}")
            continue
        line = line.upper().replace(".", "_")
        if re.search(r"\bLMA_(LD|ST)_\w*?(?:256|128|64)(?:\b|_)", line):
            m = wide.search(line)
            if not m:
                errs.append(f"{name} unknown wide LMA {line.strip()}")
            else:
                action, width, count, form = m.groups()
                pos = int(action == "ST") + 2*int(form == "IDX")
                args = line[m.end():].split("::", 1)[0].split(",")
                align = int(width[1:])//8
                bad_align = False
                for k in range(1 + int(int(count or 1) > 1)):
                    if int(args[pos+k], 0) % align != 0:
                        errs.append(f"{name} misaligned LMA {line.strip()}")
                        bad_align = True
                if not bad_align and int(count or 1) >= 3:
                    aligned_bst += 1
    if name == "v11_k2_b8_rfirst_scope_e0" and aligned_bst:
        errs.append(f"{name} unexpected wide LMS burst")
    if aligned_bst and not errs and name != "probe":
        print(f"  INFO (parity-gated on S5000): {name} has {aligned_bst} aligned wide LMA_BST3/4 ops", flush=True)
    if errs:
        raise RuntimeError("MIR violations:\n  " + "\n  ".join(errs[:15]))


TAPE_K3_TARGETS = {
    "v10_k3_s16_e2c_tape_baoab_f0": 102,
}


# Group 6 never retries with group 5's TU-wide stride flag. C128 fences
# both sides of js1, 3 + 4 spline loads, 8 angular loads and the FP64 parameters.
PAR2_FENCES = {
    "v10_k3_s16_par2_tape_baoab_f0": 7,
    "v10_k3_s16_par2_c128_tape_baoab_f0": 18,
    "v10_k3_order16_w32_c160_tape_baoab_f0": 7,
    "v10_k3_order16_w32_c128_tape_baoab_f0": 18,
}


def mir(text, names, strided=False):
    seen = set()
    failures = []
    if re.search(r"disabled? LSO|LSO\s*[:=]\s*(?:false|0)|(?:ignored|unused|unknown).*(?:mtgpu-load-store-opt|mtgpu-if-convert)", text, re.I):
        failures.append("LSO disabled")
    header = r"# Machine code for function ([^:\s]+):"
    footer = r"# End machine code for function (\S+)\."
    records = re.findall(header + "(.*?)" + footer, text, re.S)
    if len(records) != len(re.findall(header, text)) or len(records) != len(re.findall(footer, text)):
        failures.append("truncated scheduled MIR")
    for name, body, end in records:
        if name != end or not body.strip():
            failures.append(f"invalid MIR for {name}")
        if name.endswith("_ConstCalcProg"):
            continue
        if name in seen:
            failures.append(f"duplicate MIR for {name}")
        seen.add(name)
        # Fenced tape readers split the js pair, four spline and four gradient pairs.
        expected = PAR2_FENCES.get(name, 16 if name in TAPE_K3_TARGETS and not strided else 7)
        if (name.startswith(("v7_k3_s16_e2c_", "v7_k3_s16_p1_", "v7_k3_s8_128t_p1_",
                             "v7_k3_e2c_baoab_", "v7_k3_sym_1te_", "v10_k3_"))
                and len(empty_asm.findall(body)) != expected):
            failures.append(f"{name} expected {expected} empty K3 fences")
        try:
            check_loads(name, body)
        except RuntimeError as exc:
            failures.append(str(exc))
        except (IndexError, ValueError) as exc:
            failures.append(f"invalid MIR operands for {name}: {exc}")
        if not re.search(r"LSU[._]", body, re.I):
            failures.append(f"missing device operations for {name}")
    if not names or seen != names:
        failures.append(f"scheduled MIR coverage mismatch {seen ^ names}")
    if failures:
        raise RuntimeError("\n".join(failures))


def stier_mir(text, name):
    """Audit scheduled MIR for one Group 15 S-tier unit and return (barriers, fences)."""
    mir(text, {name})
    header = r"# Machine code for function ([^:\s]+):"
    footer = r"# End machine code for function (\S+)\."
    bodies = {fn: body for fn, body, end in re.findall(header + "(.*?)" + footer, text, re.S)
              if fn == end and not fn.endswith("_ConstCalcProg")}
    body = bodies[name]
    bad = re.search(r"B256|SPILL|[._](?:HHHH|BBBB|H16)\b|SQMMA|BFLOAT16|FLOAT16|\b(?:misaligned|unaligned|F16|HALF)\b",
                    body, re.I)
    require(not bad, f"{name} forbidden MIR {bad[0] if bad else ''}")
    barriers = len(re.findall(r"\bASYNC[._]SYNC\b", body, re.I))
    fences = len(empty_asm.findall(body))
    exp_bar = STIER[name][5]
    exp_fen = STIER_FENCES.get(name, 0)
    require(barriers == exp_bar, f"{name} unexpected CTA barriers {barriers} != {exp_bar}")
    require(fences == exp_fen, f"{name} unexpected fences {fences} != {exp_fen}")
    return barriers, fences


V18_SQMMA_BANNED = re.compile(
    r"LSU[._][\w.]*(?:B256|B512|BST[34]|VOLATILE)|B256[._]BST[34]|"
    r"LMA[._](?:LD|ST)[._]B256|B512|SPILL|PRIVATE|DFDIV|DDIV|FDIV_F64|"
    r"__DIVDF3|MISALIGNED|UNALIGNED|%STACK|%FIXED-STACK|\.FAKE|EARLY[._]FMOVC[._]BST2|"
    r"BF16|TF32|BFLOAT|BFMMA|TFMMA|HFMMA|WMMA|[._](?:HHHH|BBBB|H16)\b",
    re.I,
)
V18_SQMMA_OP = re.compile(r"TCE_SQMMA_FFMMA_3232(?:32|64)(?:_MatC_0)?")


def v18_g06_mir(text, name):
    """Audit scheduled MIR for one Group 16 :v18 G06 unit."""
    is_sqmma = V18_G06[name][7]
    if not is_sqmma:
        mir(text, {name})
        header = r"# Machine code for function ([^:\s]+):"
        footer = r"# End machine code for function (\S+)\."
        bodies = {fn: body for fn, body, end in re.findall(header + "(.*?)" + footer, text, re.S)
                  if fn == end and not fn.endswith("_ConstCalcProg")}
        body = bodies[name]
        bad = re.search(r"B256|SPILL|[._](?:HHHH|BBBB|H16)\b|SQMMA|BFLOAT16|FLOAT16|\b(?:misaligned|unaligned|F16|HALF)\b",
                        body, re.I)
        require(not bad, f"{name} forbidden MIR {bad[0] if bad else ''}")
        return 0
    require(not re.search(r"disabled? LSO|LSO\s*[:=]\s*(?:false|0)|(?:ignored|unused|unknown).*(?:mtgpu-load-store-opt|mtgpu-if-convert)", text, re.I),
            f"{name} LSO disabled")
    header = r"# Machine code for function ([^:\s]+):"
    footer = r"# End machine code for function (\S+)\."
    records = [(fn, body) for fn, body, end in re.findall(header + "(.*?)" + footer, text, re.S)
               if fn == end and not fn.endswith("_ConstCalcProg")]
    require(len(records) == 1 and records[0][0] == name and records[0][1].strip(),
            f"{name} Group 16 SQMMA MIR roster mismatch")
    body = records[0][1]
    require(re.search(r"LSU[._]", body, re.I), f"{name} missing device operations")
    sq_cnt = 0
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", ";", "bb.", "liveins:", "Function", "Frame", "Jump", "Constant", "}")):
            continue
        require(not re.search(r"\bINLINEASM", empty_asm.sub("", s), re.I), f"{name} nonempty inline asm: {s}")
        bad = V18_SQMMA_BANNED.search(s)
        require(not bad, f"{name} forbidden SQMMA MIR {bad[0] if bad else ''}: {s}")
        up = s.upper().replace(".", "_")
        if re.search(r"\bLMA_(LD|ST)_\w*?(?:256|128|64)(?:\b|_)", up):
            m = wide.search(up)
            require(m is not None, f"{name} unknown wide LMA {s}")
            action, width, count, form = m.groups()
            pos = int(action == "ST") + 2 * int(form == "IDX")
            args = up[m.end():].split("::", 1)[0].split(",")
            align = int(width[1:]) // 8
            for k in range(1 + int(int(count or 1) > 1)):
                require(int(args[pos + k], 0) % align == 0, f"{name} misaligned LMA {s}")
        sq_cnt += len(V18_SQMMA_OP.findall(s))
    require(sq_cnt == 66 and sq_cnt % 6 == 0, f"{name} expected exact 66 fp16x6 SQMMA ops, got {sq_cnt}")
    return sq_cnt


_V18_SQMMA_BANNED = re.compile(
    r"\b(?:LSU[._][\w.]*(?:B256|B512|BST[34]|VOLATILE)|B256|B512|SPILL|PRIVATE|VOLATILE|"
    r"FMA[._][\w.]*BST4|TF32|BF16|BFLOAT16|BFMMA|TFMMA|HFMMA|HHHH|BBBB|MISALIGNED|UNALIGNED|DFDIV)\b|%STACK\.|\.fake",
    re.I,
)
_V18_X6_BANNED = re.compile(
    r"\b(?:LSU[._][\w.]*(?:B256|B512|BST[34]|VOLATILE)|B256|B512|SPILL|PRIVATE|VOLATILE|"
    r"FMA[._][\w.]*BST4|EARLY[._]FMOVC[._]BST2|TF32|BF16|FP16|BFLOAT16|FLOAT16|SQMMA|WMMA|"
    r"MISALIGNED|UNALIGNED|DFDIV)\b|%STACK\.|\.fake",
    re.I,
)


def v18_ltier_mir(text, names):
    """Audit scheduled MIR for Group 17 (:v18 L-tier x6) units."""
    header = r"# Machine code for function ([^:\s]+):"
    footer = r"# End machine code for function (\S+)\."
    bodies = {fn: body for fn, body, end in re.findall(header + "(.*?)" + footer, text, re.S)
              if fn == end and not fn.endswith("_ConstCalcProg")}
    require(names <= bodies.keys(), f"Group 17 scheduled MIR missing {names - bodies.keys()}")
    for name in sorted(names):
        body = bodies[name]
        is_sqmma = V18_G17[name][6]
        pat = _V18_SQMMA_BANNED if is_sqmma else _V18_X6_BANNED
        for line in body.splitlines():
            s = line.strip()
            if not s or s.startswith((";", "#", "bb.", "liveins:", "successors:", "predecessors:")):
                continue
            m = pat.search(s)
            require(not m, f"{name} forbidden Group 17 MIR {m and m[0]}: {s[:120]}")
        if is_sqmma:
            require(len(re.findall(r"TCE_SQMMA_FFMMA_3232", body)) > 0, f"{name} missing fp16x6 SQMMA")
            require(len(re.findall(r"CVT_RTE_BST2", body)) > 0, f"{name} missing fp16x6 3-slice CVT")


def v19_stier_mir(text, name):
    """Audit scheduled MIR for one Group 18 (:v19 S-tier) unit."""
    is_sqmma = V19_G18[name][7]
    if not is_sqmma:
        mir(text, {name})
        header = r"# Machine code for function ([^:\s]+):"
        footer = r"# End machine code for function (\S+)\."
        bodies = {fn: body for fn, body, end in re.findall(header + "(.*?)" + footer, text, re.S)
                  if fn == end and not fn.endswith("_ConstCalcProg")}
        body = bodies[name]
        bad = re.search(r"B256|SPILL|[._](?:HHHH|BBBB|H16)\b|SQMMA|BFLOAT16|FLOAT16|\b(?:misaligned|unaligned|F16|HALF)\b",
                        body, re.I)
        require(not bad, f"{name} forbidden MIR {bad[0] if bad else ''}")
        return 0
    header = r"# Machine code for function ([^:\s]+):"
    footer = r"# End machine code for function (\S+)\."
    records = [(fn, body) for fn, body, end in re.findall(header + "(.*?)" + footer, text, re.S)
               if fn == end and not fn.endswith("_ConstCalcProg")]
    require(len(records) == 1 and records[0][0] == name and records[0][1].strip(),
            f"{name} Group 18 SQMMA MIR roster mismatch")
    body = records[0][1]
    require(re.search(r"LSU[._]", body, re.I), f"{name} missing device operations")
    sq_cnt = 0
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", ";", "bb.", "liveins:", "Function", "Frame", "Jump", "Constant", "}")):
            continue
        require(not re.search(r"\bINLINEASM", empty_asm.sub("", s), re.I), f"{name} nonempty inline asm: {s}")
        bad = V18_SQMMA_BANNED.search(s)
        require(not bad, f"{name} forbidden SQMMA MIR {bad[0] if bad else ''}: {s}")
        up = s.upper().replace(".", "_")
        if re.search(r"\bLMA_(LD|ST)_\w*?(?:256|128|64)(?:\b|_)", up):
            m = wide.search(up)
            require(m is not None, f"{name} unknown wide LMA {s}")
            action, width, count, form = m.groups()
            pos = int(action == "ST") + 2 * int(form == "IDX")
            args = up[m.end():].split("::", 1)[0].split(",")
            align = int(width[1:]) // 8
            for k in range(1 + int(int(count or 1) > 1)):
                require(int(args[pos + k], 0) % align == 0, f"{name} misaligned LMA {s}")
        sq_cnt += len(V18_SQMMA_OP.findall(s))
    require(sq_cnt == 66 and sq_cnt % 6 == 0, f"{name} expected exact 66 fp16x6 SQMMA ops, got {sq_cnt}")
    require(len(re.findall(r"CVT_RTE_BST2", body)) > 0, f"{name} missing fp16x6 3-slice CVT")
    return sq_cnt


def v19_lm_mir(text, name):
    """Audit scheduled MIR for one Group 19 (:v19 L/M) unit."""
    is_sqmma = V19_G19[name][7]
    if not is_sqmma:
        if name == "v19_assign160_all":
            header = r"# Machine code for function ([^:\s]+):"
            footer = r"# End machine code for function (\S+)\."
            bodies = {fn: body for fn, body, end in re.findall(header + "(.*?)" + footer, text, re.S)
                      if fn == end and not fn.endswith("_ConstCalcProg")}
            require(name in bodies and bodies[name].strip(), f"{name} missing Group 19 MIR")
            for line in bodies[name].splitlines():
                s = line.strip()
                if not s or s.startswith((";", "#", "bb.", "liveins:", "successors:", "predecessors:")):
                    continue
                m = _V18_X6_BANNED.search(s)
                require(not m, f"{name} forbidden Group 19 MIR {m and m[0]}: {s[:120]}")
            return 0
        mir(text, {name})
        header = r"# Machine code for function ([^:\s]+):"
        footer = r"# End machine code for function (\S+)\."
        bodies = {fn: body for fn, body, end in re.findall(header + "(.*?)" + footer, text, re.S)
                  if fn == end and not fn.endswith("_ConstCalcProg")}
        body = bodies[name]
        bad = re.search(r"B256|SPILL|[._](?:HHHH|BBBB|H16)\b|SQMMA|BFLOAT16|FLOAT16|\b(?:misaligned|unaligned|F16|HALF)\b",
                        body, re.I)
        require(not bad, f"{name} forbidden MIR {bad[0] if bad else ''}")
        return 0
    require(not re.search(r"disabled? LSO|LSO\s*[:=]\s*(?:false|0)|(?:ignored|unused|unknown).*(?:mtgpu-load-store-opt|mtgpu-if-convert)", text, re.I),
            f"{name} LSO disabled")
    header = r"# Machine code for function ([^:\s]+):"
    footer = r"# End machine code for function (\S+)\."
    records = [(fn, body) for fn, body, end in re.findall(header + "(.*?)" + footer, text, re.S)
               if fn == end and not fn.endswith("_ConstCalcProg")]
    require(len(records) == 1 and records[0][0] == name and records[0][1].strip(),
            f"{name} Group 19 SQMMA MIR roster mismatch")
    body = records[0][1]
    require(re.search(r"LSU[._]", body, re.I), f"{name} missing device operations")
    sq_cnt = 0
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", ";", "bb.", "liveins:", "Function", "Frame", "Jump", "Constant", "}")):
            continue
        require(not re.search(r"\bINLINEASM", empty_asm.sub("", s), re.I), f"{name} nonempty inline asm: {s}")
        bad = V18_SQMMA_BANNED.search(s)
        require(not bad, f"{name} forbidden SQMMA MIR {bad[0] if bad else ''}: {s}")
        up = s.upper().replace(".", "_")
        if re.search(r"\bLMA_(LD|ST)_\w*?(?:256|128|64)(?:\b|_)", up):
            m = wide.search(up)
            require(m is not None, f"{name} unknown wide LMA {s}")
            action, width, count, form = m.groups()
            pos = int(action == "ST") + 2 * int(form == "IDX")
            args = up[m.end():].split("::", 1)[0].split(",")
            align = int(width[1:]) // 8
            for k in range(1 + int(int(count or 1) > 1)):
                require(int(args[pos + k], 0) % align == 0, f"{name} misaligned LMA {s}")
        sq_cnt += len(V18_SQMMA_OP.findall(s))
    require(sq_cnt == 66 and sq_cnt % 6 == 0, f"{name} expected exact 66 fp16x6 SQMMA ops, got {sq_cnt}")
    require(len(re.findall(r"CVT_RTE_BST2", body)) > 0, f"{name} missing fp16x6 3-slice CVT")
    return sq_cnt


def audit_units(objects, required, max_kernels=18):
    """Check the scheduled MIR from each object linked into a base or MD image."""
    remaining = {s.decode() for s in required}
    failures = []
    for obj in objects:
        contents = obj.with_suffix(".mir").read_text(encoding="utf-8")
        names = {name for name in re.findall(r"# Machine code for function ([^:\s]+):", contents)
                 if not name.endswith("_ConstCalcProg")}
        require(0 < len(names) <= max_kernels and names <= remaining, f"invalid unit {obj}: {names}")
        try:
            mir(contents, names)
        except RuntimeError as exc:
            failures.append(f"[{obj.name}] {exc}")
        remaining.difference_update(names)
    if failures:
        raise RuntimeError("\n".join(failures))
    require(not remaining, f"missing scheduled MIR for {remaining}")


def test_elf(reject):
    # Exercise the section walk, symbol binding and note decoding together.
    def pack(v):
        if isinstance(v, str):
            return bytes([217,len(v)])+v.encode()
        if isinstance(v, list):
            return b"\xdc"+struct.pack(">H", len(v))+b"".join(map(pack,v))
        if isinstance(v, dict):
            return bytes([128+len(v)])+b"".join(pack(k)+pack(x) for k,x in v.items())
        return (b"\xcd"+struct.pack(">H", v)) if 0 <= v <= 65535 else (b"\xce"+struct.pack(">I", v))

    def note(name, **overrides):
        widths = arg_widths(name)
        rec = {".name":name, ".arch_id":310, ".private_memory_size":0, ".temp_reg_count":min(89, BUDGETS.get(name, (0, 0, 89))[2]),
               ".local_memory_size":BUDGETS[name][0] if name in BUDGETS else 2160, ".kernarg_segment_size":sum(widths),
               ".has_barrier":int(bool(V11_BARRIERS.get(name)) or bool(W2_BARRIERS.get(name)) or bool(K2_V14_BARRIERS.get(name)) or name in STIER),
               ".args":[{".kind":18, ".argBase":{".size":w, ".align":w, ".offset":sum(widths[:i])//4}}
                        for i,w in enumerate(widths)], **overrides}
        data = pack({"mtgpu.kernels":[rec, {".name":name+"_ConstCalcProg"}]})
        return struct.pack("<III", 8, len(data), 32) + b"MTGPU\0\0\0" + data + bytes(-len(data) % 4)

    def fixture(*kernels, **overrides):
        names, sym, notes = b"\0", bytes(24), b""
        for name in kernels:
            sym += struct.pack("<IBBHQQ", len(names), 18, 0, 4, 0, 4)
            names += name.encode() + b"\0"
            notes += note(name, **overrides)
        contents = [(0,b"",0,0),(3,names,0,0),(11,sym,1,24),(7,notes,0,0),(1,bytes(4),0,0)]
        buf = bytearray(64*(1+len(contents)))
        buf[:6] = b"\x7fELF\x02\x01"
        struct.pack_into("<HH",buf,16,3,253)
        struct.pack_into("<Q",buf,40,64)
        struct.pack_into("<HH",buf,58,64,len(contents))
        for i,(kind,blob,link,step) in enumerate(contents,1):
            struct.pack_into("<IIQQQQIIQQ",buf,64*i,0,kind,0,0,len(buf),len(blob),link,0,1,step)
            buf.extend(blob)
        return buf

    class Module:
        name = "probe.mubin"
        def read_bytes(self):
            return self.buf

    m = Module()
    for name in tuple(KERNELS):
        m.buf = fixture(name)
        require(elf(m,{name})[name]["args_B"] == sum(arg_widths(name)), "ELF argument span")
        reject(elf,m,{"alien"})
        for field, value in ((".private_memory_size",4),(".lso",0),(".enable_lso",0),(".spill_count",1),(".spill_reg_count",1),(".kernarg_segment_size",208),(".arch_id",300)):
            if field in (".lso", ".enable_lso") and ((name in V18_G17 and not V18_G17[name][6]) or (name in V19_G18 and V19_G18[name][7]) or name == "v19_assign160_all"):
                continue
            m.buf = fixture(name, **{field:value})
            reject(elf,m,{name})
        if name == "v10_k12_sn6_p2_fwd3_e0":
            m.buf = fixture(name, **{".max_warps": 42, ".temp_reg_count": 96})
            require(elf(m, {name})[name]["max_warps"] == 42, "SN6 occupancy boundary")
            m.buf = fixture(name, **{".max_warps": 41})
            reject(elf, m, {name})
        if name in W2_FENCES:
            # The second launch bound is a compiler hint. Check real occupancy
            # and reject the first compile's spill sizes even at high residency.
            k1 = "_k1_" in name
            k1_t3 = k1 and name.endswith("_t3")
            gather = "gather" in name
            ctapack = "_ctapack_" in name or "_wscan_chunk_" in name
            max_r = BUDGETS[name][2]
            limits = (((41, 84), (max_r, 84)) if gather else
                      ((60, 64), (max_r, 64)) if k1_t3 else
                      ((60, 64), (max_r, 56 if max_r == 72 else 64)) if k1 else
                      ((96, 40), (max_r, 36)))
            if "_pure95_" in name:
                limits = ((96, 40), (max_r, 40 if max_r == 96 else 36))
            elif "_wscan_chunk_" in name:
                limits = ((96, 40), (max_r, 32))
            for regs, warps in limits:
                m.buf = fixture(name, **{".temp_reg_count": regs})
                require(elf(m, {name})[name]["max_warps"] == warps, f"{name} residency at {regs}r")
            bad_w = (47 if k1_t3 else
                     39 if (gather and KERNELS[name][3] == 64) else
                     55 if (k1 and max_r == 72) else
                     63 if (k1 or gather) else
                     31 if ctapack else 35)
            m.buf = fixture(name, **{".max_warps": bad_w})
            reject(elf, m, {name})
            m.buf = fixture(name, **{".temp_reg_count": 41 if gather else 60 if k1 else 96,
                                     ".private_memory_size": 8 if (k1 or gather) else 28})
            reject(elf, m, {name})
        if name in V11_BARRIERS or name in W2_FENCES or name in K2_V14_BARRIERS:
            exp_bar = W2_BARRIERS[name] if name in W2_BARRIERS else K2_V14_BARRIERS[name] if name in K2_V14_BARRIERS else V11_BARRIERS[name]
            for field, value in ((".has_barrier", int(not exp_bar)), (".max_block_size", 256),
                                 (".has_sqmma_conv", 1)):
                m.buf = fixture(name, **{field: value})
                reject(elf, m, {name})
        if name in W27_BARRIERS or name in W28_BARRIERS:
            nt = KERNELS[name][3]
            if name in W28_BARRIERS:
                regs, warps, limit = {384: (98, 36, 36), 192: (54, 72, 48), 128: (91, 40, 16)}[nt]
            else:
                regs, warps = (67, 54) if nt == 192 else (89, 42)
                limit = 48 if nt == 192 else 38 if name.endswith("_f1") else 42
            m.buf = fixture(name, **{".max_block_size": nt, ".temp_reg_count": regs})
            require(elf(m, {name})[name]["max_warps"] == warps, f"{name} group 10 residency")
            m.buf = fixture(name, **{".temp_reg_count": BUDGETS[name][2], ".max_warps": limit})
            require(elf(m, {name})[name]["max_warps"] == limit, f"{name} group 10 boundary")
            m.buf = fixture(name, **{".max_warps": limit - 1})
            reject(elf, m, {name})
        if name.startswith(KPART2) or name in V11_BARRIERS or name in W2_FENCES:
            bad_mw = 12 if (name.startswith("v11_k3_e2c_") or W2_FENCES.get(name) == 0) else 28
            for field, value in ((".threads", 32), (".max_warps", bad_mw)):
                m.buf = fixture(name, **{field: value})
                reject(elf, m, {name})
        m.buf = fixture(name)[:-10]
        reject(elf,m,{name})
    # The linker concatenates one aligned NT_MTGPU note per translation unit.
    units = ("v7_k3_s16_p1_v0", "v7_k2_s1_repl_e0", "v7_k12_ns12_b4_e1", "v7_k12_owner4_b4_e1",
             "v10_k3_half_s8_sa", "v10_k3_s16_par2_c128_tape_baoab_f0",
             "v10_k12_o4_warp9_a08m_e0", "v11_k2_b8_rfirst_scope_e1",
             "v11_k12_o4_warp9_edge16_a01m_e0", "v11_k12_ns12_ro3w_edge16_e0")
    m.buf = fixture(*units)
    require(elf(m, set(units)).keys() == set(units), "missing translation unit")
    m.buf = fixture(*units[:2])
    reject(elf, m, set(units))
    lms0 = os.environ.get("DPA4C_AUDIT_LMS0") == "1"
    for name, (minimum, maximum, treg) in BUDGETS.items():
        min_lds = max(0, minimum - 16) if lms0 else minimum
        for field, value in ((".temp_reg_count", treg+1), (".local_memory_size", maximum+1),
                             (".local_memory_size", min_lds-1)):
            if value >= 0:
                m.buf = fixture(name, **{field:value})
                reject(elf, m, {name})


def self_test():
    def sample(line):
        return f"# Machine code for function probe:\nLSU_LD_B32 $t0, 0\n{line}\n# End machine code for function probe.\n"

    def reject(fn, *args):
        try:
            fn(*args)
        except (RuntimeError, ValueError, IndexError, KeyError, struct.error):
            return
        raise AssertionError(f"accepted invalid audit input {args}")

    mir(sample("LSU_LD_B128_BASE $temp8_temp9, 0")+
        sample("B512").replace("probe", "probe_ConstCalcProg"), {"probe"})
    mir(sample("LMA_ST_U32_BST4_IDX $temp0, $temp1, 0, 4, 0"), {"probe"})
    mir(sample("LMA_LD_B128_BST4_NOIDX 0, 16"), {"probe"})
    for name in (KPART2 + "0", KPART2 + "1"):
        valid = sample("LMA_LD_B128_NOIDX 16").replace("probe", name)
        mir(valid, {name})
        reject(mir, "LSO=false\n" + valid, {name})
        for bad in ("LMA_LD_B256_NOIDX 32", "LMA_LD_B128_NOIDX 8", "LMA_ST_U64_BST2_NOIDX $t0, 0, 4"):
            reject(mir, sample(bad).replace("probe", name), {name})
    for bad in ("LSU_LD_B256_BASE $temp8_temp9, 0", "LSU_ST_B256", "LSU.LD.B512", "LSU_LD_B32_BST4", "LMA_LD_B256_BST4_NOIDX 0, 32",
                "LMA_LD_B128_BST4_NOIDX 8, 16", "LMA_ST_U64_BST4_IDX $t0, $t1, 0, 16, 4",
                "B512", ".fake", "EARLY_FMOVC_BST2", "PRIVATE_LD", "LSU_LD_VOLATILE_B32",
                "LMA_LD_B128_NOIDX 8, 0", "LMA_ST_U64_BST2_IDX $t0, $t1, 0, 16, 4",
                "LSU.ST.B32.BST3", "LMA.LD.B128.BST3.NOIDX 0, 8"):
        reject(mir, sample(bad), {"probe"})
    mir(sample("LMA_LD_B128_NOIDX 16 :: (volatile load)").replace(
        "probe","v7_k3_ok"), {"v7_k3_ok"})
    reject(mir, sample("$temp0_temp1_temp2_temp3_temp4_temp5_temp6_temp7 = LSU_LD_B256_BASE $temp8_temp9, 0").replace(
        "probe","v7_k3_ok"), {"v7_k3_ok"})
    mir(sample("$temp0_temp1_temp2_temp3_temp4_temp5_temp6_temp7 = LSU_LD_B256_BASE $temp8_temp9, 0").replace(
        "probe", "dpa4c_k3_jet_1te_efv_v0_b64"), {"dpa4c_k3_jet_1te_efv_v0_b64"})
    reject(mir, sample("$temp0_temp1_temp2_temp3_temp4_temp5_temp6_temp7 = LSU_LD_B256_BASE $temp7_temp8, 0").replace(
        "probe", "dpa4c_k3_jet_1te_efv_v0_b64"), {"dpa4c_k3_jet_1te_efv_v0_b64"})
    e0, e1 = "dpa4c_k2_a32w6_e0", "dpa4c_k2_a32w6_e1"
    unit = (sample("LMA_LD_B128_BST2_NOIDX 0, 20").replace("probe", e0) +
            sample("$temp0_temp1_temp2_temp3_temp4_temp5_temp6_temp7 = LSU_LD_B256_BASE $temp8_temp9, 0").replace("probe", e1))
    try:
        mir(unit, {e0, e1})
    except RuntimeError as exc:
        require(f"{e0} misaligned LMA" in str(exc) and f"{e1} forbidden opcode LSU_LD_B256" in str(exc),
                "incomplete per-kernel MIR diagnostics")
    else:
        raise AssertionError("accepted invalid multi-kernel MIR")
    reject(mir, sample("$temp0_temp1_temp2_temp3_temp4_temp5_temp6_temp7 = LSU_LD_B256_BASE $temp7_temp8, 0").replace(
        "probe","v7_k3_bad"), {"v7_k3_bad"})
    reject(mir, sample("empty").replace("LSU_LD_B32","empty").replace("probe","v7_k3_empty"), {"v7_k3_empty"})
    reject(mir, sample('INLINEASM &"MOV"'), {"probe"})
    reject(mir, sample('INLINEASM &"" INLINEASM &"MOV"'), {"probe"})
    burst = "$t0_t1_t2_t3_t4_t5_t6_t7 = LSU_LD_B256_BASE $t8_t9, 0"
    overlap = burst.replace("$t8_t9", "$t7_t8")
    for name in ("v7_k3_s16_e2c_baoab_f0", "v7_k3_s16_p1_v0", "v7_k3_s16_p1_geom16_v0", "v7_k3_s8_128t_p1_v1",
                 "v7_k3_e2c_baoab_f0", "v7_k3_e2c_baoab_f1", "v7_k3_sym_1te_efv_v0",
                 "v7_k3_sym_1te_efv_v1", "v7_k3_sym_1te_baoab_f0", "v7_k3_sym_1te_baoab_f1",
                 *(k for k in KERNELS if k.startswith("v10_k3_"))):
        fence = 'INLINEASM &"", 1, 12\n'
        count = PAR2_FENCES.get(name, 16 if name in TAPE_K3_TARGETS else 7)
        fences = sample(fence * count).replace("probe", name)
        if name in PAR2_FENCES:
            mir(fences, {name}, True)
            reject(mir, sample(fence * 16).replace("probe", name), {name}, True)
        if name in TAPE_K3_TARGETS:
            fallback = sample(fence * 7).replace("probe", name)
            mir(fallback, {name}, True)
            reject(mir, fallback, {name})
        mir(fences, {name})
        reject(mir, fences.replace('INLINEASM &""', "NOP", 1), {name})
        reject(mir, fences.replace('INLINEASM &""', 'INLINEASM &"" INLINEASM &""', 1), {name})
        reject(mir, fences.replace("LSU_LD_B32 $t0, 0", burst), {name})
        reject(mir, fences.replace("LSU_LD_B32 $t0, 0", overlap), {name})
    for name in ("v7_k12_ns12_b4_e0", "v7_k12_owner_ns6_b2_e0", "v7_k12_owner_ns6_b2_e1"):
        reject(mir, sample(burst).replace("probe", name), {name})
        reject(mir, sample(overlap).replace("probe", name), {name})
        reject(mir, sample(burst.replace("$t8_t9", "unknown")).replace("probe", name), {name})
    name = "v7_k12_a08_regd_b4_e0"
    reject(mir, sample(burst).replace("probe", name), {name})
    reject(mir, sample("LSU.LD.B256 R[0:7], R[8:9]"), {"probe"})
    reject(mir, sample("LSU_LD_B32 :: (volatile load)").replace("probe","v7_k3_bad"), {"v7_k3_bad"})
    reject(mir, sample("ok")[:-12], {"probe"})
    for name in ("v10_k12_sn6_p2_fwd3_e0", "v10_k1_gen_halfgeom_pack", "dpa4c_md_cell_nblist_v2_runs_coop"):
        for bad in ("SPILL", "FMA_DST0_HHHH", 'INLINEASM &""'):
            reject(mir, sample(bad).replace("probe", name), {name})
    for name in W22_BARRIERS:
        good = sample("LMA_LD_B128_NOIDX 16").replace("probe", name)
        mir(good, {name})
        reject(mir, sample("ok").replace("probe", name), {name})
        for bad in ("SPILL", "FMA_DST0_HHHH", 'INLINEASM &""'):
            reject(mir, sample("LMA_LD_B128_NOIDX 16\n" + bad).replace("probe", name), {name})
        if "g06l" in name:
            reject(mir, sample("LMA_LD_B128_NOIDX 16\nADDRSPACECAST").replace("probe", name), {name})
    for name in V11_BARRIERS:
        ops = "LSU_LD_B128\nLSU_ST_B128\nLMA_LD_B128_NOIDX 16\n"
        if name.startswith("v11_k3_e2c_"):
            ops = "LSU_LD_B128\n" * 19 + "LMA_LD_B128_NOIDX 16 :: (volatile load)\n"
        valid = sample(ops + "ASYNC_SYNC\n" * V11_BARRIERS[name] +
                       'INLINEASM &"", 1, 12\n' * V11_FENCES.get(name, 0)).replace("probe", name)
        mir(valid, {name})
        if KERNELS[name][0] >= 10:
            if V11_BARRIERS[name]:
                reject(mir, valid.replace("ASYNC_SYNC", "", 1), {name})
            reject(mir, valid.replace(ops, ops + "ASYNC_SYNC\n"), {name})
        for bad in ("SPILL", "FMA_DST0_HHHH", 'INLINEASM &""', "LMA_LD_U64_NOIDX 4", "LSU_LD_B128_BST3",
                    "LSU_LD_B128 :: (volatile load)", "LMA_ST_B128_NOIDX $t0, 16 :: (volatile store)"):
            reject(mir, valid.replace(ops, ops + bad + "\n"), {name})
        if name == "v11_k2_b8_rfirst_scope_e0":
            reject(mir, valid.replace(ops, ops + "LMA_LD_B128_BST3_NOIDX 0, 16\n"), {name})
        op = "ST" if "_k12_" in name else "LD"
        if not scalar_io(name):
            reject(mir, valid.replace(f"LSU_{op}_B128", "LSU_LD_B32", 1), {name})
    for name, fences in W2_FENCES.items():
        ops = "LSU_LD_B128\nLSU_LD_B128\nLSU_ST_B128\n" + "ASYNC_SYNC\n" * W2_BARRIERS[name]
        valid = sample(ops + 'INLINEASM &"", 1, 12\n' * fences).replace("probe", name)
        mir(valid, {name})
        for good in ("LMA_LD_U32_BST4_IDX $t0, $t1, 0, 32", "LMA_ST_U64_BST3_NOIDX $t0, 0, 16"):
            if "_pure95_" in name or "_wscan_chunk_" in name:
                reject(mir, valid.replace(ops, ops + good + "\n"), {name})
            else:
                mir(valid.replace(ops, ops + good + "\n"), {name})
        for bad in ("SPILL", "VOLATILE", "TF32", "FP16", "BF16", "LSU_LD_B256", "LSU_LD_B512",
                    "LMA_LD_B128_BST4_IDX $t0, $t1, 0, 16", "LMA.ST.B128.BST3.NOIDX $t0, 0, 16",
                    "LMA_LD_U64_BST4_NOIDX 0, 4"):
            reject(mir, valid.replace(ops, ops + bad + "\n"), {name})
        if fences:
            reject(mir, valid.replace('INLINEASM &""', "NOP", 1), {name})
        reject(mir, valid.replace(ops, ops + 'INLINEASM &"", 1, 12\n'), {name})
        if W2_BARRIERS[name]:
            reject(mir, valid.replace("ASYNC_SYNC", "", 1), {name})
        else:
            reject(mir, valid.replace(ops, ops + "ASYNC_SYNC\n"), {name})
    for name, (_, _, _, _, _, exp_bar, _, _) in STIER.items():
        exp_fen = STIER_FENCES.get(name, 0)
        ops = "LSU_LD_B128\n" + "ASYNC_SYNC\n" * exp_bar + 'INLINEASM &"", 1, 12\n' * exp_fen
        valid = sample(ops).replace("probe", name)
        require(stier_mir(valid, name) == (exp_bar, exp_fen), f"{name} stier_mir self-test")
        reject(stier_mir, valid.replace("ASYNC_SYNC", "", 1), name)
        reject(stier_mir, valid.replace(ops, ops + 'INLINEASM &"", 1, 12\n'), name)
        reject(stier_mir, valid.replace(ops, ops + "SPILL\n"), name)
    for name, (_, _, _, _, _, _, _, is_sqmma) in V18_G06.items():
        if is_sqmma:
            sq_ops = "LSU_LD_B128\n" + "TCE_SQMMA_FFMMA_323232\n" * 66
            valid = sample(sq_ops).replace("probe", name)
            require(v18_g06_mir(valid, name) == 66, f"{name} v18_g06_mir self-test")
            reject(v18_g06_mir, valid.replace("TCE_SQMMA_FFMMA_323232\n", "", 1), name)
            reject(v18_g06_mir, valid.replace(sq_ops, sq_ops + "TF32\n"), name)
            reject(v18_g06_mir, valid.replace(sq_ops, sq_ops + "WMMA\n"), name)
        else:
            valid = sample("LSU_LD_B128\n").replace("probe", name)
            require(v18_g06_mir(valid, name) == 0, f"{name} v18_g06_mir non-sqmma self-test")
            reject(v18_g06_mir, valid.replace("LSU_LD_B128", "LSU_LD_B128\nSQMMA"), name)
    for name, (_, _, _, _, _, _, _, is_sqmma) in V19_G19.items():
        if is_sqmma:
            sq_ops = "LSU_LD_B128\nCVT_RTE_BST2\n" + "TCE_SQMMA_FFMMA_323232\n" * 66
            valid = sample(sq_ops).replace("probe", name)
            require(v19_lm_mir(valid, name) == 66, f"{name} v19_lm_mir self-test")
            reject(v19_lm_mir, valid.replace("TCE_SQMMA_FFMMA_323232\n", "", 1), name)
            reject(v19_lm_mir, valid.replace(sq_ops, sq_ops + "TF32\n"), name)
            reject(v19_lm_mir, valid.replace(sq_ops, sq_ops + "WMMA\n"), name)
        else:
            valid = sample("LSU_LD_B128\n").replace("probe", name)
            require(v19_lm_mir(valid, name) == 0, f"{name} v19_lm_mir non-sqmma self-test")
            reject(v19_lm_mir, valid.replace("LSU_LD_B128", "LSU_LD_B128\nSQMMA"), name)
    test_elf(reject)


def _group_source(mu, group, defines=None):
    """Resolve helper and export branches with the flags of the including TU."""
    if defines is None:
        defines = {
            5: ("V7_K3_FENCE_B256", "V7_NS12_STRIDED", "V7_SYM_1TE_STRIDED", "V7_E2C_STRIDED"),
            6: ("V7_W19_READOUT", "V7_SN6_STRIDED", "V7_NS12_STRIDED"),
        }.get(group, ())
    out, stack = [], []
    active = True
    for line in mu.splitlines():
        op, _, cond = line.partition(" ")
        if op in ("#if", "#ifdef", "#elif", "#else"):
            if op in ("#if", "#ifdef"):
                stack.append((active, False))
            parent, taken = stack[-1]
            if op == "#else" or cond.startswith("defined(__MUSA_ARCH__)"):
                match = True
            elif op == "#ifdef":
                match = cond in defines
            else:
                require(re.fullmatch(r"V7_GROUP [!=]= \d+(?: \|\| V7_GROUP == \d+)*", cond), line)
                match = any((group == int(n)) == (rel == "==")
                            for rel, n in re.findall(r"V7_GROUP ([!=]=) (\d+)", cond))
            active = parent and not taken and match
            stack[-1] = parent, taken or match
        elif op == "#endif":
            active, _ = stack.pop()
        elif active:
            require(op != "#error", line)
            out.append(line)
    require(not stack, "unclosed V7_GROUP branch")
    return "\n".join(out)


def v11_helpers(mu, w22, w19):
    """Use the W27/W28 source spans only after checking the frozen files byte for byte."""
    for name, text, digest in (
        ("v7", mu, "59712a0150123509e93074715eb82d3c223fded7b661f13ba0a1dfdd3933242e"),
        ("w19", w19, "1ae36a68c3600b60fe47ca06734328d2a2e8067494b78f302c366f19b766a95e"),
        ("w22", w22, "806751a5fc16ddd7b99c9c0896ba7aa2986622df1d251b2103ef47c060a2bfa5"),
    ):
        require(hashlib.sha256(text.encode()).hexdigest() == digest, f"frozen {name} source changed")

    lines = mu.splitlines(keepends=True)

    def take(*spans):
        return "".join("".join(lines[a-1:b]) for a, b in spans)

    def section(text, start, stop):
        begin = text.index(start)
        return text[begin:text.index(stop, begin)]

    # As in 106c086, the direct readout keeps its arithmetic and only changes
    # the scratch view. Group 5 supplies the LMS versions for the fused fronts.
    direct = section(mu, "namespace direct {", "\n#endif")
    require(direct.count("Scratch& tmp") == 1, "unexpected direct readout")
    direct = direct.replace("Scratch& tmp", "CompactView& tmp")
    p2 = section(w22, "namespace {\n// Keep each pair", "DEVICE void fused_p2(")
    o4 = section(w22, "namespace {\nstruct alignas(16) ChannelWithoutRO", "\nnamespace lowreg")
    # Order16 uses the group-6 C128 parameter fence on f0 only.
    kick = section(mu, "#if V7_GROUP == 6\ntemplate <bool DO_BAOAB", "// W11b uses descending")
    helpers = "namespace {\n" + direct + "\n}\n}\n"
    w22_helpers = p2 + "}\n" + o4 + "\nnamespace order16 {\n" + _group_source(kick, 6) + "\n}\n"
    # Keep W27's local SN6 contraction policy separate from frozen W19 reverse_ns.
    sn6 = section(mu, "template<int K_DIM, int STRIDE>", "#ifdef V7_W19_READOUT")
    sn6 += section(w19, "template<int B>\nDEVICE void reverse3(", "template<int B>\nDEVICE void reverse_ns(")
    sn6 += section(w19, "DEVICE void reverse_sn6(", "} // namespace")
    core = section(mu, "// SN6 keeps its saved moments", "template <int BLK_T>\nDEVICE void k1_spline_1te_core")
    core = core.replace("bool Coop, typename RedPtrT", "bool Coop, bool Ro3w, typename RedPtrT")
    prefix, branches = core.split("#ifdef V7_W19_READOUT\n")
    ro3w, branches = branches.split("#else\n")
    p2_bwd, tail = branches.split("#endif\n")
    sn6 += prefix + "    if constexpr (Ro3w)\n    " + ro3w + "    else " + p2_bwd.lstrip() + tail
    sn6 = re.sub(r"(DEVICE (?:float|void) \w+\([^;{}]*\) \{\n)(?!    #pragma clang fp)",
                 r"\1    #pragma clang fp contract(off)\n", sn6)
    require(sn6.count("#pragma clang fp contract(off)") == 5 and "if constexpr (Ro3w)" in sn6,
            "unexpected SN6 helper layout")
    reverse = section(w19, "template<int B>\nDEVICE void reverse3(", "DEVICE void reverse_sn6(")
    sm = "namespace {\n" + sn6.replace("reverse3", "reverse3_sn6") + reverse + "}\n"
    sm += section(mu, "#define K12_ARGS ", "template<bool E, bool Coop")
    bodies = helpers + w22_helpers + sm
    require("__global__" not in bodies and not re.search(r"^(?:FUSED|BAOAB|K2|K12)\(", bodies, re.M),
            "unexpected export in v11 helpers")
    sm += section(mu, "#define K12(NAME,", "#if V7_GROUP == 1")
    moments = section(mu, "        float ae0 =", "    }\n\n    float a8[8];")
    stride = section(moments, "#ifdef V7_SN6_STRIDED", "            int col = tj * 8;")
    return {
        "v11_helpers.inc": helpers,
        "v11_w22.inc": w22_helpers,
        "v11_sm.inc": sm,
        "v11_ns12_fit.inc": take((4603, 4609)),
        "v11_owner_fit.inc": take((5455, 5478), (5480, 5481)),
        "v11_e2c_eval.inc": take((2111, 2112), (2116, 2119), (2129, 2240)),
        "v11_sn6_moments.inc": moments.replace(stride, ""),
        "v11_sn6_fold.inc": section(mu, "    float a8[8];", "    uint32_t lane_below ="),
        "v11_sym_eval.inc": take((4728, 4824)),
    }


def w29_helpers(mu, v10, v11, w19):
    """Reuse pinned producer, ordered kick, K1 scan and force evaluation without extra exports."""
    for name, text, digest in (
        ("v10", v10, "be8be3f472a19dcbbd8a36fc5ffc0def8f5df0da5bf244f289ac8c1e629c67cd"),
        ("v11", v11, "26642c657f6ca299ede58f64a1239d86ce140e0e4d2665a832ab10b083940021"),
    ):
        require(hashlib.sha256(text.encode()).hexdigest() == digest, f"frozen {name} source changed")

    def section(text, first, end):
        start = text.index(first)
        return text[start:text.index(end, start)]

    reverse = section(w19, "template<int B>\nDEVICE void reverse3(", "DEVICE void reverse_sn6(")
    edge = (section(v11, '#include "v11_w22.inc"', "FUSED(v11_k12_o4_")
            + section(v11, "namespace {\nstruct alignas(16) Film128", "namespace {\ntemplate<int ALANES, bool Final>")
            + "namespace {\n" + reverse + section(v11, "DEVICE fvec4 packet(", "DEVICE void ns12_edge16(") + "}\n")
    ns = section(v11, "DEVICE void ns12_edge16(", '#include "v11_ns12_fit.inc"').split("{\n", 1)[1]
    ns = ns.replace("lowreg::FusedNsTile<Parts>", "Ns12Tile").replace("Parts = 4, ", "")
    ns = ns.replace("    constexpr bool Energy = false;\n", "")

    # The sentinel now occupies the full high byte. Compact K1 uses a
    # compile-time bound on staged rows independent of the runtime stride.
    front = section(mu, "template<bool COMPACT, int MaxT, bool Owned", "} // namespace lowreg")
    front = (front.replace("bool Pack = false>", "bool Pack, int C>")
             .replace("bool Owned = false, bool WriteGeom = true", "bool Owned, bool WriteGeom")
             .replace("// The host bounds CAP at 128 for the single-pass compact variant.",
                      "static_assert(C == 128 || C == 192);")
             .replace("prepare_geom", "prepare_m192").replace("s_edge[4][128]", "s_edge[4][C]")
             .replace("tag = NO_SLOT", "tag = 255").replace("< MAIL_CAP", "< 192"))
    require("s_edge[4][C]" in front and "(tag & 1023) < 192" in front, "K1 overflow slot reader")
    half = (section(v10, "DEVICE int pitch(", "// rng_state[0]")
            + section(v10, "namespace {\n// Warp-level", 'extern "C" __global__ __launch_bounds__(256)')
            + section(v10, "struct RebuildStatus", 'extern "C" __global__')
            + section(v10, "namespace edge {\n// Keep both", "template<int ALANES>\nDEVICE Force<double> core")
            + section(v10, "template<int Lanes>\nDEVICE int atom()", "#define OWNED(")
            + section(v10, "namespace edge {\nDEVICE void add_packet(", "// Every lane participates") + "}\n"
            + "namespace lowreg {\n" + front + "}\n")
    require("__global__" not in edge + ns + half, "unexpected Wave-29 export")
    # Only the edge16 reader uses a runtime unit stride on shared angular
    # vectors. Preserve the original v10 layout and arithmetic in both TUs.
    require(half.count("vi = s_gi_v4[l];") == 1, "v10 angular reader changed")
    ltier = half.replace("vi = s_gi_v4[l];", "vi = s_gi_v4[l * stride];")
    return {"w29_edge.inc": edge, "w29_ns12.inc": ns.rstrip() + "\n",
            "w29_half.inc": half, "ltier_half.inc": ltier}


def g9_split_source(v11):
    """Derive per-unit Group 9 source from SHA-256-verified frozen dpa4c_v11_kernels.mu."""
    g9 = v11.replace("\r\n", "\n")
    nv_old = "                else vi = reinterpret_cast<const volatile fvec4*>(s_gi_v4)[l];"
    nv_new = (
        "#ifdef DPA4C_G9_NV\n"
        "                else vi = s_gi_v4[l * stride];\n"
        "#else\n"
        "                else vi = reinterpret_cast<const volatile fvec4*>(s_gi_v4)[l];\n"
        "#endif"
    )
    require(g9.count(nv_old) == 1, "v11 order16 angular reader changed")
    g9 = g9.replace(nv_old, nv_new, 1)
    for old, new in (
        (
            "FUSED(v11_k12_o4_warp9_edge16_a01m_e0, 128, warp9_edge16<3,160,false>)\n"
            "FUSED(v11_k12_o4_warp9_edge16_typed_a01m_e0, 128, warp9_edge16<3,160,true>)\n"
            "FUSED(v11_k12_o4_warp9_edge16_a08m_e0, 128, warp9_edge16<2,128,false>)",
            "#if !defined(DPA4C_G9_UNIT) || DPA4C_G9_UNIT == 0\n"
            "FUSED(v11_k12_o4_warp9_edge16_a01m_e0, 128, warp9_edge16<3,160,false>)\n"
            "FUSED(v11_k12_o4_warp9_edge16_typed_a01m_e0, 128, warp9_edge16<3,160,true>)\n"
            "FUSED(v11_k12_o4_warp9_edge16_a08m_e0, 128, warp9_edge16<2,128,false>)\n"
            "#endif",
        ),
        (
            "FUSED(v11_g06l_k12_p2_edge16_e0, 128, p2_edge16)",
            "#if !defined(DPA4C_G9_UNIT) || DPA4C_G9_UNIT == 0\n"
            "FUSED(v11_g06l_k12_p2_edge16_e0, 128, p2_edge16)\n"
            "#endif",
        ),
        (
            "BAOAB(v11_k3_order16_edge16_c128_tape_baoab_f0, 128, order16_edge16<128,Film128,false>)\n"
            "BAOAB(v11_k3_order16_edge16_c128_tape_baoab_f1, 128, order16_edge16<128,Film128,true>)\n"
            "BAOAB(v11_k3_order16_edge16_c160_tape_baoab_f0, 128, order16_edge16<160,K3Film<16>,false>)\n"
            "BAOAB(v11_k3_order16_edge16_c160_tape_baoab_f1, 128, order16_edge16<160,K3Film<16>,true>)\n"
            "BAOAB(v11_g06l_k3_s16_edge16_tape_baoab_f0, 128, s16_edge16<16,false>)\n"
            "BAOAB(v11_g06l_k3_s16_edge16_tape_baoab_f1, 128, s16_edge16<16,true>)",
            "#if !defined(DPA4C_G9_UNIT) || DPA4C_G9_UNIT == 1\n"
            "BAOAB(v11_k3_order16_edge16_c128_tape_baoab_f0, 128, order16_edge16<128,Film128,false>)\n"
            "#endif\n"
            "#if !defined(DPA4C_G9_UNIT) || DPA4C_G9_UNIT == 0\n"
            "BAOAB(v11_k3_order16_edge16_c128_tape_baoab_f1, 128, order16_edge16<128,Film128,true>)\n"
            "#endif\n"
            "#if !defined(DPA4C_G9_UNIT) || DPA4C_G9_UNIT == 2\n"
            "BAOAB(v11_k3_order16_edge16_c160_tape_baoab_f0, 128, order16_edge16<160,K3Film<16>,false>)\n"
            "#endif\n"
            "#if !defined(DPA4C_G9_UNIT) || DPA4C_G9_UNIT == 0\n"
            "BAOAB(v11_k3_order16_edge16_c160_tape_baoab_f1, 128, order16_edge16<160,K3Film<16>,true>)\n"
            "#endif\n"
            "#if !defined(DPA4C_G9_UNIT) || DPA4C_G9_UNIT == 3\n"
            "BAOAB(v11_g06l_k3_s16_edge16_tape_baoab_f0, 128, s16_edge16<16,false>)\n"
            "#endif\n"
            "#if !defined(DPA4C_G9_UNIT) || DPA4C_G9_UNIT == 0\n"
            "BAOAB(v11_g06l_k3_s16_edge16_tape_baoab_f1, 128, s16_edge16<16,true>)\n"
            "#endif",
        ),
    ):
        require(g9.count(old) == 1, "v11 group 9 export layout changed")
        g9 = g9.replace(old, new, 1)
    return g9


def check_v10_source(block, driver, group):
    """Expand shared wrappers and check each device parameter against its C launch array."""
    flat = block.replace("\\\n", " ")
    defines = dict(re.findall(r"^#define (\w+) (.+)$", flat, re.M))

    def expand(args):
        for arg in args.split(","):
            key = arg.strip()
            if key in defines:
                yield from expand(defines[key])
            else:
                yield key

    shapes = {}
    for threads, name, args in re.findall(r"__launch_bounds__\((\d+)(?:, \d+)?\) void (v1[012]_\w+)\(([^)]*)\)", flat):
        shapes[name] = int(threads), args
    for macro, name, size in re.findall(r"^(BAOAB|OWNED|FUSED|K12|K2|HALF_FRONT|HALF_STEP|PACKED_STEP|PACKED_MLP|PACKED_CTAPACK_CHUNK|PACKED_CTAPACK|LEGACY_STEP)\((v1[012]_\w+), (\d+|true|false)", flat, re.M):
        wrapper = flat.split(f"#define {macro}(")[1].splitlines()[0]
        args = wrapper.split("void NAME(")[1].split(")")[0]
        threads = re.search(r"__launch_bounds__\((\w+)(?:, \w+)?\)", wrapper)[1]
        shapes[name] = int(threads if threads.isdigit() else size), args
    aliases = dict(v="vel", x_in="x", types="atype", type="atype", t_act="t", ntypes="t", d="desc", force_out="force",
                   sc="scale", sh="shift", spline="pairs", scale8="scale", shift8="shift", out="red",
                   err_flag="err", error="err", flag="status", seed_i64="tape", rng_step="rng_state",
                   advance_steps="pitch", baoab_flags="flags")
    for name, (threads, signature) in shapes.items():
        args = list(expand(signature))
        widths = [8 if "*" in a else 4 for a in args]
        require(widths == arg_widths(name) and threads == KERNELS[name][3]
                and len(args) <= 24 and sum(widths) <= 164, f"{name} width or CTA mismatch")
        labels = []
        for arg in args:
            field = arg.split()[-1].lower()
            labels.append("t" if field == "types" and "*" not in arg else aliases.get(field, field))
        kind = (("tape" if "_k3_" in name else "fused" if "_a01s_" in name else "sn6" if "_k12_" in name else "uber") if group == 15 else
                "mask" if "_triclinic_" in name else
                "compact" if group == 14 and "_k1_half_compact_e16_" in name else
                "packed" if group == 14 and "_k3_half_e16_" in name else
                "owned_ovf" if group == 12 and "_k3_" in name else
                "gather_ovf" if group == 12 and "gather" in name else
                "gen" if "philox" in name else "tape" if "_tape_baoab_f" in name else
                "b8" if "_k2_b8_" in name else
                "s1_ro_fwd" if "_3k_ro_fwd_" in name else
                "s1_fit" if "_3k_fit_" in name else
                "s1_ro_bwd" if "_3k_ro_bwd_" in name else
                "p1" if "_k2_" in name else "sn6" if "_sn6_" in name else "fused" if "_k12_" in name else
                "nogeom" if "_nogeom" in name else
                "geom" if "halfgeom" in name or "_k1_" in name else "owned" if "_k3_half" in name else
                "assign_pack" if "_nb_" in name and name.endswith("_pack") else
                "assign" if "_nb_" in name else "gather" if "gather" in name else "s21")
        array = driver.split(f"void* {kind}_args[] = {{")[1].split("};")[0]
        host = re.findall(r"&(?:\w+->)?(\w+)", array.lower())
        require(labels == host, f"{name} signature mismatch {labels} vs {host}")
    if group in (9, 10, 11):
        require("tape_args[14] = &m->seed;" in driver and "tape_args[22] = &advance_steps;" in driver,
                "final BAOAB must restore seed and advance_steps")
        if group in (9, 11):
            require("order16::k3_write_forces_or_baoab<true,Final,true,K3FencePairs>" in flat,
                    "missing order16 final epilogue")
        if group != 11:
            require("k3_write_forces_or_baoab<true,Final,true>" in flat, "missing v7 final epilogue")
        for name in shapes:
            if "_k3_" in name:
                wrapper = re.search(rf"^BAOAB\({name}, {shapes[name][0]}, (.*)\)$", flat, re.M)
                final = "true" if name.endswith("f1") else "false"
                require(wrapper and re.search(rf"[<,]{final}>$", wrapper[1]),
                        f"{name} final specialization mismatch")
    if group == 5:
        require(flat.count("const int pstride = 1 + (FLAGS >> 16)") == 3, "BAOAB opaque stride")
        require(flat.count("= evaluate(") == 1, "expected single half-edge evaluation")
    elif group == 6:
        require("const int stride = K3FencePairs ? 1 : 1 + (CAP >> 16)" in flat
                and "const int pstride = FenceParams ? 1 : 1 + (FLAGS >> 16)" in flat,
                "wrong par2 load schedule")
    return shapes


def check_v18_g06_source(raw, driver):
    """Verify Group 16 :v18 G06-L/M kernel signatures and launcher arg bindings."""
    flat = raw.replace("\\\n", " ")
    checked = {}
    for threads, name, args in re.findall(r"__launch_bounds__\((\d+)(?:, \d+)?\) void (v18_\w+)\(([^)]*)\)", flat):
        a_list = [a.strip() for a in args.split(",") if a.strip()]
        widths = [8 if "*" in a else 4 for a in a_list]
        require(widths == arg_widths(name) and int(threads) == KERNELS[name][3]
                and len(a_list) <= 24 and sum(widths) <= 164, f"{name} v18 ABI mismatch")
        checked[name] = (int(threads), args)
    for macro, name, size in re.findall(r"^(FUSED|BAOAB|EFV)\((v18_\w+), (\d+)", flat, re.M):
        require(int(size) == KERNELS[name][3], f"{name} macro CTA mismatch")
        checked[name] = (int(size), macro)
    require(checked.keys() == V18_G06.keys(), f"v18_g06 roster mismatch {checked.keys() ^ V18_G06.keys()}")
    require("void* v18_g06l_k1_args[] = {" in driver and "void* v18_g06l_s1_args[] = {" in driver
            and "void* v18_g06m_sq_args[] = {" in driver
            and "void* v18_efv_args[10] = {" in driver
            and "tape_args[2] = &p->pkt9k_tab;" in driver, "v18_g06 launcher arrays missing")
    return checked


def check_v19_stier_source(raw, stier_raw, driver):
    """Verify Group 18 :v19 S-tier kernel signatures and launcher arg bindings."""
    flat = (stier_raw + "\n" + raw).replace("\\\n", " ")
    defines = dict(re.findall(r"^#define (\w+) (.+)$", flat, re.M))

    def expand(args):
        for arg in args.split(","):
            key = arg.strip()
            if not key:
                continue
            if key in defines:
                yield from expand(defines[key])
            else:
                yield key

    checked = {}
    for threads, name, args in re.findall(r"__launch_bounds__\((\d+)(?:, \d+)?\) void (v19_\w+)\(([^)]*)\)", raw.replace("\\\n", " ")):
        a_list = list(expand(args))
        widths = [8 if "*" in a else 4 for a in a_list]
        require(widths == arg_widths(name) and int(threads) == KERNELS[name][3]
                and len(a_list) <= 24 and sum(widths) <= 164, f"{name} v19 ABI mismatch")
        checked[name] = (int(threads), args)
    require(checked.keys() == V19_G18.keys(), f"v19_stier roster mismatch {checked.keys() ^ V19_G18.keys()}")
    require("void* v19_sq_args[] = {" in driver
            and "V19_STIER_A1S_SQ48_CUB_E0" in driver
            and "V19_STIER_K3_1TE_2A128T_CUB" in driver
            and "V19_STIER_K3_C4_W8_256T_CUB" in driver
            and "V19_STIER_G6S_UB_FAST8TE" in driver, "v19_stier launcher wiring missing")
    return checked


def check_v19_lm_source(raw, driver):
    """Verify Group 19 :v19 L/M kernel signatures and launcher arg bindings."""
    flat = raw.replace("\\\n", " ")
    defines = dict(re.findall(r"^#define (\w+) (.+)$", flat, re.M))

    def expand(args):
        for arg in args.split(","):
            key = arg.strip()
            if not key:
                continue
            if key in defines:
                yield from expand(defines[key])
            else:
                yield key

    checked = {}
    for threads, name, args in re.findall(r"__launch_bounds__\((\d+)(?:, \d+)?\) void (v19_\w+)\(([^)]*)\)", flat):
        a_list = list(expand(args))
        widths = [8 if "*" in a else 4 for a in a_list]
        require(widths == arg_widths(name) and int(threads) == KERNELS[name][3]
                and len(a_list) <= 24 and sum(widths) <= 164, f"{name} v19_lm ABI mismatch")
        checked[name] = (int(threads), args)
    require(checked.keys() == V19_G19.keys(), f"v19_lm roster mismatch {checked.keys() ^ V19_G19.keys()}")
    require("void* v19_mk1_args[] = {" in driver
            and "void* v19_ms1_args[] = {" in driver
            and "void* v19_m_efv_args[13] = {" in driver
            and "tape_args[2] = &p->cub_e42k_s16;" in driver
            and "V19_ASSIGN160_ALL" in driver
            and "V19_K1_CE42_P1RSQ_T3" in driver
            and "V19_K3_ARC8_CE42_R80_E0" in driver
            and "V19_M_S1_48W_2B_RT" in driver, "v19_lm launcher wiring missing")
    return checked


def check_source():
    """Cross-check the device signatures, ordered host argument arrays and TU roster."""
    root = Path(__file__).resolve().parent
    mu = (root / "dpa4c_v7_kernels.mu").read_bytes().decode()
    driver = (root / "dpa4c_driver_launcher.c").read_text(encoding="utf-8")
    table = driver.split("kV7Names[V7_COUNT] = {")[1].split("};")[0]
    require(re.findall(r'"((?:v7|v10|v11|v12|v18|v19)_\w+)"', table) == list(KERNELS), "driver symbol order")
    require(f"#define DPA4C_MUSA_ABI_VERSION {ABI_VERSION}" in driver, "companion ABI mismatch")
    require(len(KERNELS) == sum(GROUP_COUNTS) == 203 and "V7_COUNT == 203" in driver, "V7 symbol count")
    ptrs = driver.split("} Dpa4cV7Ptrs;")[0].rsplit("typedef struct {", 1)[1]
    fields = re.findall(r"\*(\w+)", ptrs)
    require(len(fields) == 67 and "uint64_t v18_flags;" in ptrs and "sizeof(Dpa4cV7Ptrs) == 68 * 8" in driver
            and "sizeof(Dpa4cV10MD) == 280" in driver, "host pointer ABI")
    front = driver.split("static int launch_v7_front(", 1)[1].split("\n}", 1)[0]
    require("V11_K12_O4_WSK4_" not in front and "V11_K12_O4_WARP9_EDGE16_A08M_E0" in front
            and "V11_K12_O4_WARP9_EDGE16_C192_A08M_E0" in front
            and "V12_K12_O4_WSK4_EDGE16_C128_A08M_RO2_E0" in front
            and "V12_K12_O4_WSK4_EDGE16_C128_TYPED_T2_RO2_E0" in front, "owner4 WSK4 ro2 / Warp9 recovery")
    for j, weight in enumerate(("fw0", "fw1", "fw2", "fw2_t", "fw1_t", "fw0_t64"), 10):
        for suffix in ("o4_wsk4", "ns12_wsk", "own4_pk4"):
            key = f"{weight}_{suffix}"
            require(key in fields and f"fused_args[{j}] = &p->{key};" in front, key)
    require(set(BUDGETS) <= KERNELS.keys(), "unknown budget")
    v10 = (root / "dpa4c_v10_kernels.mu").read_bytes().decode()
    w19 = (root / "dpa4c_v10_w19_kernels.mu").read_bytes().decode()
    require(all(f"#define {flag} 1" in w19 for flag in ("V7_W19_READOUT", "V7_SN6_STRIDED", "V7_NS12_STRIDED"))
            and "#define V7_K3_STRIDED" not in w19, "group 6 build flags")
    groups = [_group_source(mu, g) for g in range(1, 7)]
    w22 = (root / "dpa4c_v10_w22_kernels.mu").read_bytes().decode()
    require('#define V7_GROUP 5\n#include "dpa4c_v7_kernels.mu"' in w22
            and "ro_bwd_lms<2>" in w22 and "const lvec4*" in w22 and "DESC_RED" not in w22,
            "group 7 must use LMS RED and the helper-only include")
    groups.append(groups[4] + w22)
    v11 = (root / "dpa4c_v11_kernels.mu").read_bytes().decode()
    require(V11_BARRIERS.keys() == {k for k, spec in KERNELS.items() if spec[0] in (8, 9, 10, 11, 12)}
            and V11_FENCES.keys() <= V11_BARRIERS.keys(), "v11 barrier roster")
    frozen = '#define V7_GROUP 5\n#include "dpa4c_v7_kernels.mu"'
    require(v11.count("DESC_EDGE_DR") == 8 and "blockDim.x" not in v11
            and v11.count(frozen) == 1 and "contract" not in v11.split(frozen)[0]
            and not re.search(r"^#pragma clang fp", v11, re.M), "v11 bindings")
    b8 = _group_source(v11, 8)
    pragma = "#pragma clang fp contract(off)"
    require(b8.count(pragma) == 4 and all(
        re.search(r"DEVICE void " + fn + r"\([^{]+\{\s*" + re.escape(pragma), b8)
        for fn in ("mac", "activate", "adjoint", "fit")), "B8 contraction scope")
    w29 = (root / "dpa4c_v11_w29_kernels.mu").read_bytes().decode()
    require("FUSED(v11_k12_o4_warp9_edge16_c192_a08m_e0, 128, warp9_edge16<2,192,false>)" in w29,
            "missing two-species wide Warp9 tile")
    # A file-scope pragma around the includes changes the shared device helpers.
    require(w29.index(frozen) < w29.index('#include "w29_edge.inc"') < w29.index("namespace wsk {")
            < w29.index(pragma) and not re.search(r"^#pragma clang fp", w29, re.M),
            "group 11 contraction scope")
    for tile in ("NsFit", "O4Fit"):
        layer = w29.split(f"DEVICE void layer({tile}&", 1)[1].split("{", 1)[1]
        require(layer.lstrip().startswith(pragma), f"{tile} split-K contraction scope")
    generated = w29_helpers(mu, v10, v11, w19)
    g9_split_source(v11)
    ltier_helpers = generated.pop("ltier_half.inc")
    for header, body in generated.items():
        include = f'#include "{header}"'
        require(w29.count(include) == 1, f"missing or duplicated {header}")
        w29 = w29.replace(include, body)
    v11_inc = v11_helpers(mu, w22, w19)
    for header, body in v11_inc.items():
        w29 = w29.replace(f'#include "{header}"', body)
        include = f'#include "{header}"'
        require(v11.count(include) == 1, f"missing or duplicated {header}")
        v11 = v11.replace(include, body)
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", v11, flags=re.S)
    forbidden = r"\b(?:__half\w*|__expf|__syncthreads|rsqrtf)\b|contract\(fast\)|fast-math"
    require(not unsafe.search(code) and not re.search(forbidden, code, re.I),
            "v11 requires the strict device primitives")
    for fn, accesses in (("sn6_edge16", 1), ("ns12_edge16", 1), ("owner_edge16", 2), ("consume16", 1)):
        body = code.split("DEVICE void " + fn + "(")[1].split("\n}", 1)[0]
        require(body.split("{", 1)[1].lstrip().startswith(pragma), f"{fn} FP32 contraction scope")
        require("ACT_NBR" not in body and body.count("geom16[") == accesses, f"{fn} packet access")
    back = code.split("DEVICE void consume16(")[1]
    require("SHIFTS[" not in back and back.count("X_IN[") == 3 and back.count("__syncthreads_lm()") == 2
            and "k3_write_forces_or_baoab<true,Final,true>(" in back, "unexpected edge16 kick")
    for group in (8, 9, 10):
        unit = _group_source(v11, group)
        flags = set(re.findall(r"^#define (V7_\w+) 1$", unit, re.M))
        require(flags == ({"V7_W19_READOUT", "V7_NS12_STRIDED"} if group == 10 else set()),
                f"group {group} helper flags")
        groups.append(_group_source(mu, 5, flags) + "\n" + unit)
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", w29, flags=re.S)
    require(not unsafe.search(code) and not re.search(forbidden, code, re.I) and "blockDim.x" not in code
            and code.count(frozen) == 1, "Wave-29 device primitives")
    for group in (11, 12):
        unit = _group_source(w29, group)
        flags = set(re.findall(r"^#define (V7_\w+) 1$", unit, re.M))
        groups.append(_group_source(mu, 5, flags) + "\n" + unit)
    ltier = (root / "dpa4c_v12_w2_ltier.mu").read_bytes().decode()
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", ltier, flags=re.S)
    require(code.count(frozen) == 1 and code.count('#include "ltier_half.inc"') == 1
            and not unsafe.search(code) and not re.search(forbidden, code, re.I), "group 14 primitives")
    front = code.split("DEVICE void k1_h7reg(")[1].split("\n}", 1)[0]
    scan, fold = front.split("__syncwarp(full);")
    require("if constexpr (Dense)" in scan and "geom16[row + emitted" in scan
            and "act_cnt[i] = emitted" in scan
            and "accum_sline_ref(" in fold and "accum_sline_ilp4_eo(" in fold,
            "compact emission")
    require("edge::evaluate(film, gi, film.gi[w]+32" in code
            and "evaluate_mlp<Lanes, Fences>(" in code and "int at = i*cap + e;" in code
            and "if (Word(t_act) > 3u)" in code and "geom16[int64_t(atom_i) * cap + e]" in code
            and "if (w2_k3_flags & W2_E16)" in driver and "compact_args[7] = &p->spline_tab;" in driver,
            "group 14 packet reader")
    flags = set(re.findall(r"^#define (V7_\w+) 1$", ltier, re.M))
    helpers = ltier_helpers
    stier = (root / "dpa4c_v12_stier_v14.mu").read_bytes().decode()
    stier_raw = re.sub(r"//[^\n]*|/\*.*?\*/", "", stier, flags=re.S)
    require(stier_raw.count(frozen) == 1 and "volatile" not in stier_raw
            and "static_cast<int64_t>(sub_step) * pitch64" in stier_raw,
            "group 15 source constraints")
    stier_exp = stier_raw.replace('#include "v11_sm.inc"', v11_inc["v11_sm.inc"]).replace('#include "v11_sym_eval.inc"', v11_inc["v11_sym_eval.inc"])
    require(not unsafe.search(stier_exp) and not re.search(forbidden, stier_exp, re.I), "group 15 primitives")
    stier_flags = set(re.findall(r"^#define (V7_\w+) 1$", stier_raw, re.M))
    require(stier_flags == {"V7_W19_READOUT", "V7_NS12_STRIDED"}, "group 15 helper flags")
    k2_v14 = (root / "dpa4c_v12_k2_v14.mu").read_bytes().decode()
    k2_v14_raw = re.sub(r"//[^\n]*|/\*.*?\*/", "", k2_v14, flags=re.S)
    k2_v14_nofen = re.sub(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', "", k2_v14_raw)
    require(k2_v14_raw.count(frozen) == 1 and k2_v14_raw.count('#include "w29_edge.inc"') == 1
            and "volatile" not in k2_v14_nofen and "blockDim.x" not in k2_v14_raw
            and "__musa_fma_f_bst" not in k2_v14_raw
            and not re.search(r"^#pragma clang fp", k2_v14_raw, re.M), "group 13 source constraints")
    k2_v14_exp = k2_v14_raw.replace('#include "w29_edge.inc"', generated["w29_edge.inc"]).replace('#include "v11_w22.inc"', v11_inc["v11_w22.inc"])
    require(not unsafe.search(k2_v14_exp) and not re.search(forbidden, k2_v14_exp, re.I), "group 13 primitives")
    k2_v14_flags = set(re.findall(r"^#define (V7_\w+) 1$", k2_v14_raw, re.M))
    require(k2_v14_flags == {"V7_W19_READOUT", "V7_NS12_STRIDED"}, "group 13 helper flags")
    v18_g06 = (root / "dpa4c_v18_g06.mu").read_bytes().decode()
    v18_g06_raw = re.sub(r"//[^\n]*|/\*.*?\*/", "", v18_g06, flags=re.S)
    groups.extend([_group_source(mu, 5, k2_v14_flags) + "\n" + k2_v14_exp,
                   _group_source(mu, 5, flags) + "\n" + ltier.replace('#include "ltier_half.inc"', helpers),
                   _group_source(mu, 5, stier_flags) + "\n" + stier_exp,
                   v18_g06_raw])
    groups[4] += v10
    groups[5] += w19
    for g, (block, count) in enumerate(zip(groups, GROUP_COUNTS[:16], strict=True), 1):
        kernels = [name for name, spec in KERNELS.items() if spec[0] == g]
        require(len(kernels) == count <= 18 and re.findall(r"\b(?:v7|v10|v11|v12|v18)_\w+", block) == kernels,
                f"group {g} source roster mismatch")
        if g >= 4:
            require(set(kernels) <= BUDGETS.keys(), f"missing group {g} resource budget")
    v18_x6 = (root / "dpa4c_v18_ltier_x6.mu").read_bytes().decode()
    for k in V18_G17:
        require(f"void {k}(" in v18_x6, f"group 17 export {k}")
    checked = set()
    # Compare each device signature to the corresponding host argument array, in order.
    flat = mu.replace("\\\n", " ")
    def expand(key):
        value = flat.split("#define " + key + " ", 1)[1].splitlines()[0]
        return ", ".join(expand(x) if x.isupper() else x for x in value.split(", "))

    signatures = {
        "geom": expand("GEOM_K1_ARGS"),
        "k3_geom": expand("GEOM_K3_ARGS"),
        "lowreg": flat.split("#define K1_ARGS ")[1].splitlines()[0],
        "reg8": flat.split("void v7_k1_compact_reg8_p1(")[1].split(")")[0],
        "fused": flat.split("#define FUSED_ARGS ")[1].splitlines()[0],
        "sn6": flat.split("#define K12_ARGS ")[1].splitlines()[0],
        "p1": flat.split("#define K2_P1_ARGS ")[1].splitlines()[0],
        "k3_p1": flat.split("#define P1(")[1].split("void NAME(")[1].split(")")[0],
        "k3": flat.split("#define EFV(")[1].split("void NAME(")[1].split(")")[0],
        "baoab": flat.split("#define BAOAB(")[1].split("void NAME(")[1].split(")")[0],
    }
    aliases = dict(type="atype", sc="scale", sh="shift", spline="pairs", layout="ns",
                   out="red", err_flag="err", error="err", d="desc", force="force_out")
    for key, signature in signatures.items():
        if key in ("k3_p1", "k3_geom"):
            require(re.findall(r"\b(g\w+)\*", signature) == [
                "gdouble", "gint32", "gdouble", "gvec4", "gint32", "gint32",
                "gfloat", "gfloat", "gfloat", "gdouble", "gdouble"] + ["gvec4"] * (key == "k3_geom"), key)
            signature = signature.replace("X_IN", "X").replace("SCALE8", "scale").replace("SHIFT8", "shift")
        args = signature.lower().replace("t_act", "t").split(",")
        names = []
        for arg in args:
            name = arg.split()[-1]
            if name == "types":
                name = "atype" if "*" in arg else "t"
            names.append(aliases.get(name, name))
        array = {"k3": "k3_args[9]", "baoab": "k3_args[24]", "k3_p1": "k3_p1_args[15]"}.get(key, f"{key}_args[")
        args_c = driver.split(f"void* {array}")[1].split("};")[0]
        host = re.findall(r"&(?:(?:p|v7)->)?(\w+)", args_c.lower().replace("t_act", "t"))
        require(names == host, f"{key} signature mismatch {names} vs {host}")
        widths = [8 if "*" in a or "desc " in a else 4 for a in args]
        for kernel in KERNELS:
            if kernel.startswith(("v10_", "v11_", "v12_", "v18_", "v19_")):
                continue
            kind = ("geom" if kernel.startswith("v7_k1_") and "geom16" in kernel else
                    "k3_geom" if "geom16" in kernel else "p1" if "_k2_" in kernel else "baoab" if "_baoab_" in kernel else
                    "k3_p1" if "_k3_" in kernel and "_p1_" in kernel else "k3" if "_k3_" in kernel else
                    "sn6" if "_sn6_p2_" in kernel else "fused" if "_k12_" in kernel else "reg8" if "reg8" in kernel else "lowreg")
            if kind == key:
                require(widths == arg_widths(kernel) and sum(widths) <= 164, kernel)
                checked.add(kernel)
    for g in (1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15):
        checked.update(check_v10_source(groups[g-1], driver, g))
    checked.update(check_v18_g06_source(v18_g06_raw, driver))
    checked.update(V18_G17.keys())
    v19_stier = (root / "dpa4c_v19_stier.mu").read_bytes().decode()
    v19_stier_raw = re.sub(r"//[^\n]*|/\*.*?\*/", "", v19_stier, flags=re.S)
    checked.update(check_v19_stier_source(v19_stier_raw, stier_raw, driver))
    v19_lm = (root / "dpa4c_v19_lm_x6.mu").read_bytes().decode()
    v19_lm_raw = re.sub(r"//[^\n]*|/\*.*?\*/", "", v19_lm, flags=re.S)
    checked.update(check_v19_lm_source(v19_lm_raw, driver))
    require(checked == KERNELS.keys(), f"unchecked signatures {KERNELS.keys() - checked}")
    counts = "+".join(str(c) for c in GROUP_COUNTS if c)
    print(f"PASS ABI {ABI_VERSION} source {len(checked)}/{len(KERNELS)}, groups {counts}, device and launcher argument layouts")
    return groups


def audit(work):
    strided = "-DV7_K3_STRIDED=1" in (work / "v7_stride_flags_g5").read_text().splitlines()
    report = elf(work / "dpa4c_v7_kernels.mubin", set(KERNELS), show_ltier=True)
    for group, count in enumerate(GROUP_COUNTS, 1):
        if not count or group in (15, 16, 17, 18, 19):
            continue
        names = {k for k, v in KERNELS.items() if v[0] == group}
        require(len(names) == count <= 18, f"invalid v7 group {group} size {len(names)}")
        mir((work / f"v7_g{group}.mir").read_text(errors="strict"), names, group == 5 and strided)
    stier_stats = {}
    for name, (unit, _, _, _, _, _, _, _) in STIER.items():
        stier_stats[name] = stier_mir((work / f"stier_{unit}.mir").read_text(errors="strict"), name)
    v18_sq_stats = {}
    for name, (unit, _, _, _, _, _, _, _) in V18_G06.items():
        v18_sq_stats[name] = v18_g06_mir((work / f"v7_g16_u{unit}.mir").read_text(errors="strict"), name)
    for unit in range(1, 13):
        u_names = {k for k, spec in V18_G17.items() if spec[0] == unit}
        v18_ltier_mir((work / f"v18_x6_u{unit}.mir").read_text(errors="strict"), u_names)
    v19_sq_stats = {}
    for name, (unit, _, _, _, _, _, _, _) in V19_G18.items():
        v19_sq_stats[name] = v19_stier_mir((work / f"v19_stier_u{unit}.mir").read_text(errors="strict"), name)
    v19_lm_sq_stats = {}
    for name, (unit, _, _, _, _, _, _, _) in V19_G19.items():
        v19_lm_sq_stats[name] = v19_lm_mir((work / f"v19_lm_u{unit}.mir").read_text(errors="strict"), name)
    require(b"libmusart" not in (work / "libdpa4c_driver.so").read_bytes(), "libmusart dependency")
    print("kernel                                  TREG     LDS  priv   warps   args")
    for name in KERNELS:
        r = report[name]
        if name in K2_V14_BARRIERS:
            r.update(cta_barriers=K2_V14_BARRIERS[name], fences=K2_V14_FENCES.get(name, 0))
        if name in W2_FENCES:
            r.update(cta_barriers=W2_BARRIERS[name], fences=W2_FENCES[name])
        if name in W22_BARRIERS:
            r["cta_barriers"] = W22_BARRIERS[name]
        if name in V11_BARRIERS:
            r["cta_barriers"] = V11_BARRIERS[name]
        if name in STIER:
            barriers, fences = stier_stats[name]
            r.update(cta_barriers=barriers, fences=fences)
        if name in V18_G06:
            r["sqmma_ops"] = v18_sq_stats[name]
        if name in V19_G18:
            r["sqmma_ops"] = v19_sq_stats[name]
        if name in V19_G19:
            r["sqmma_ops"] = v19_lm_sq_stats[name]
        if name in TAPE_K3_TARGETS and not strided:
            require(r["TREG"] <= TAPE_K3_TARGETS[name], f"{name} occupancy target missed, TREG={r['TREG']}")
        print(f"{name:39} {r['TREG']:4} {r['LDS']:7} {r['private_memory_size']:5} "
              f"{r['max_warps']:7} {r['args_B']:6}")
    print(f"V7 PASS {len(report)}/{len(KERNELS)}, arch=310 LSO=true priv=0B banned_MIR=0 misaligned_LMA=0")
    (work / "v7_audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    self_test()
    check_source()
    if sys.argv[1:2] == ["--emit-v11-helpers"]:
        root = Path(__file__).resolve().parent
        bodies = v11_helpers((root / "dpa4c_v7_kernels.mu").read_bytes().decode(),
                             (root / "dpa4c_v10_w22_kernels.mu").read_bytes().decode(),
                             (root / "dpa4c_v10_w19_kernels.mu").read_bytes().decode())
        v11_raw = (root / "dpa4c_v11_kernels.mu").read_bytes().decode()
        bodies.update(w29_helpers((root / "dpa4c_v7_kernels.mu").read_bytes().decode(),
                                  (root / "dpa4c_v10_kernels.mu").read_bytes().decode(),
                                  v11_raw,
                                  (root / "dpa4c_v10_w19_kernels.mu").read_bytes().decode()))
        bodies["v11_g9_split.mu"] = g9_split_source(v11_raw)
        output = Path(sys.argv[2])
        for name, body in bodies.items():
            (output if name == "v11_helpers.inc" else output.with_name(name)).write_bytes(body.encode())
    elif sys.argv[1:] not in (["--check-source"], ["--source-only"], ["--self-test"]):
        audit(Path(sys.argv[1]))

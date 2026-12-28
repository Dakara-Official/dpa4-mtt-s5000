"""Neon Candidate A: Ultra-fused Triton/MUSA inference engine for DPA4C Nano on MTT S5000.

Two specialized execution paths sharing the same exact FP32/FP64 mathematics:
  1. `cand_a_2k` (2-Kernel Ultra-Fused, target S/M launch-bound systems):
     - Kernel 1 (`_cand_a_mega_2k_fwd_kernel`, grid=(N,)):
       Fuses EdgeFwd + active-edge compaction + scalar ReadoutFwd + exact 3x32 GEMV
       4-layer SiLU ResNet FittingNet (fwd+bwd) + ReadoutBwd into ONE launch!
       Zero `reduced`/`desc`/`g_desc` HBM intermediates.
     - Kernel 2 (`_cand_a_edge_bwd_kernel`, grid=(N,)):
       Dual-direction atomic-free edge backward over compacted active edges (`r <= 6.0`),
       using transposed 4x8 `G_ANG_T` loads and 3-dot harmonic gradients, FP64 force & virial.
  2. `cand_a_3k` / `cand_a_lean` (Zero-OOM Hybrid Lean Path, target M/L & fallback):
     - Kernel 1 (`_cand_a_edge_fwd_kernel`, grid=(N,)):
       EdgeFwd + active-edge compaction (`act_nbr`) + aligned `RED_SCAL[N,16]`/`RED_ANG[N,32]`.
     - Node Stage (`_run_cand_a_lean_node`):
       Lean 0-`tl.dot` `_cand_a_readout_fwd_kernel` + 6 exact-width native muBLAS
       `torch.mm(..., out=...)` GEMMs + 5 tiny fused SiLU-ResNet elementwise kernels +
       lean 0-`tl.dot` `_cand_a_readout_bwd_kernel` (0 LLVM OOM, <2s compile, 100% MUSAGraph).
     - Kernel 3 (`_cand_a_edge_bwd_kernel`, grid=(N,)):
       Shared dual-direction edge backward over compacted active edges.
  3. Optional Kernel (`_cand_a_reduce_ev_fp64_kernel`):
     - Launched ONLY when `compute_energy=True` or `compute_virial=True`.
     - Deterministic coalesced FP64 reduction (no FP64 atomicAdd), 100% MUSAGraph-capturable.

Strict compliance:
  - TF32 disabled everywhere (`allow_tf32=False`).
  - Zero dynamic GPU allocations and zero host sync inside `compute_efv_inplace`.
  - Global energy and virial reductions in FP64.
  - Positive pure-configurational virial (`stress_GPa = +virial_eV / |det(cell)| * 160.2176634`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import torch
import triton
import triton.language as tl

from .baoab_epilogue import _baoab_epilogue_atom
from .weights import ActiveTypeTables, DPA4CWeights


# ==============================================================================
# Default S/M/L Tuning Tables (overridable via `tuning` dict for S5000 sweep)
# ==============================================================================

DEFAULT_TUNING_2K: Dict[str, Dict[str, int]] = {
    "S": {"bn_fwd": 32, "warps_fwd": 4, "stages_fwd": 1, "bn_bwd": 32, "warps_bwd": 4, "stages_bwd": 1},
    "M": {"bn_fwd": 32, "warps_fwd": 4, "stages_fwd": 1, "bn_bwd": 32, "warps_bwd": 4, "stages_bwd": 1},
    "L": {"bn_fwd": 32, "warps_fwd": 4, "stages_fwd": 1, "bn_bwd": 32, "warps_bwd": 4, "stages_bwd": 1},
}

DEFAULT_TUNING_3K: Dict[str, Dict[str, int]] = {
    "S": {"bn_fwd": 32, "warps_fwd": 4, "stages_fwd": 1, "bm_node": 32, "warps_node": 4, "bn_bwd": 32, "warps_bwd": 4, "stages_bwd": 1},
    "M": {"bn_fwd": 32, "warps_fwd": 4, "stages_fwd": 1, "bm_node": 64, "warps_node": 4, "bn_bwd": 32, "warps_bwd": 4, "stages_bwd": 1},
    "L": {"bn_fwd": 32, "warps_fwd": 4, "stages_fwd": 1, "bm_node": 64, "warps_node": 4, "bn_bwd": 32, "warps_bwd": 4, "stages_bwd": 1},
}


def _scale_bucket(n_atoms: int) -> str:
    if n_atoms <= 640:
        return "S"
    if n_atoms <= 4096:
        return "M"
    return "L"


# ==============================================================================
# Deterministic Coalesced FP64 Energy + Virial Reduction Kernel
# ==============================================================================

@triton.jit
def _cand_a_reduce_ev_fp64_kernel(
    ATOM_E_ptr,    # [N] float64
    VIR_SOA_ptr,   # [9, N] float64 (row k = virial component k)
    E_OUT_ptr,     # [1] float64
    V_OUT_ptr,     # [9] float64
    N,
    DO_ENERGY: tl.constexpr,
    DO_VIRIAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)

    if DO_ENERGY and (pid == 0):
        acc = tl.zeros([BLOCK], dtype=tl.float64)
        for base in range(0, N, BLOCK):
            idx = base + offs
            m = idx < N
            acc += tl.load(ATOM_E_ptr + idx, mask=m, other=0.0)
        tl.store(E_OUT_ptr, tl.sum(acc, axis=0))
        return

    if DO_VIRIAL:
        comp = pid - 1 if DO_ENERGY else pid
        if comp >= 0 and comp < 9:
            row_ptr = VIR_SOA_ptr + comp * N
            acc = tl.zeros([BLOCK], dtype=tl.float64)
            for base in range(0, N, BLOCK):
                idx = base + offs
                m = idx < N
                acc += tl.load(row_ptr + idx, mask=m, other=0.0)
            tl.store(V_OUT_ptr + comp, tl.sum(acc, axis=0))


# ==============================================================================
# Path 1 (`cand_a_2k`): Single-Launch Mega-Forward Kernel (EdgeFwd + Readout + Fitting + ReadoutBwd)
# ==============================================================================

@triton.jit
def _cand_a_mega_2k_fwd_kernel(
    X_ptr,          # [N, 3] float64
    ATYPE_ptr,      # [N] int32 (0..T_ACT-1)
    NBR_ptr,        # [N, CAP] int32 (packed: (j << 10) | s_id)
    CNT_ptr,        # [N] int32
    SHIFTS_ptr,     # [NS, 3] float64
    FREQS_ptr,      # [16] float32
    W1_G_ptr,       # [16, 32] float32
    W1_V_ptr,       # [16, 32] float32
    W2_ptr,         # [32, 16] float32
    SCALE16_ptr,    # [T_ACT*T_ACT, 16] float32
    SHIFT16_ptr,    # [T_ACT*T_ACT, 16] float32
    A1_ptr,         # [4, 4] float32 (WA1 + I)
    A2_ptr,         # [4, 4] float32 (WA2 + I)
    WP2_ptr,        # [4, 2] float32
    FW0_S96_ptr,    # [64, 96] float32 (fw0[:62] * inv_std[:62, None])
    B0_TYPE_ptr,    # [T_ACT, 96] float32 (folded fb0 + mean[:60] + type_emb)
    FW1_96_ptr,     # [96, 96] float32
    FB1_96_ptr,     # [96] float32
    FW2_96_ptr,     # [96, 96] float32
    FB2_96_ptr,     # [96] float32
    FW3_96_ptr,     # [96] float32
    FB3_val,        # scalar float32
    MEAN_DIV0,      # scalar float32
    MEAN_DIVP,      # scalar float32
    OUT_BIAS_ptr,   # [T_ACT] float64
    ACT_NBR_ptr,    # [N, CAP] int32 OUTPUT (compacted r <= 6.0)
    ACT_CNT_ptr,    # [N] int32 OUTPUT
    G_SCAL_ptr,     # [N, 16] float32 OUTPUT ([g_d0, g_dp, g_s0[0..7], 0..0])
    G_ANG_T_ptr,    # [N, 32] float32 OUTPUT ([4 channels x 8 harmonics])
    ATOM_E_ptr,     # [N] float64 OUTPUT (written if COMPUTE_ENERGY)
    N,
    T_ACT,
    CAP,
    BN: tl.constexpr,
    COMPUTE_ENERGY: tl.constexpr,
):
    i = tl.program_id(0)
    if i >= N:
        return
    i64 = i.to(tl.int64)

    xi = tl.load(X_ptr + i * 3 + 0)
    yi = tl.load(X_ptr + i * 3 + 1)
    zi = tl.load(X_ptr + i * 3 + 2)
    ti = tl.load(ATYPE_ptr + i)
    cnt = tl.minimum(tl.load(CNT_ptr + i), CAP)

    r16 = tl.arange(0, 16)
    r32 = tl.arange(0, 32)
    freqs = tl.load(FREQS_ptr + r16)
    w1_g = tl.load(W1_G_ptr + r16[:, None] * 32 + r32[None, :])
    w1_v = tl.load(W1_V_ptr + r16[:, None] * 32 + r32[None, :])
    w2 = tl.load(W2_ptr + r32[:, None] * 16 + r16[None, :])

    # Explicit typed accumulators (no loop-carried dtype promotion)
    acc_d0 = tl.zeros([BN], dtype=tl.float32)
    acc_dp = tl.zeros([BN], dtype=tl.float32)
    acc_s0 = tl.zeros([16], dtype=tl.float32)
    acc_ang = tl.zeros([16, 16], dtype=tl.float32)
    act_cnt = tl.full((), 0, dtype=tl.int32)

    sqrt3 = 1.7320508075688772
    half_sqrt3 = 0.8660254037844386
    lane = tl.arange(0, BN)

    for base in range(0, cnt, BN):
        p = base + lane
        m = p < cnt
        packed = tl.load(NBR_ptr + i64 * CAP + p, mask=m, other=0)
        j = packed >> 10
        sid = packed & 1023

        xj = tl.load(X_ptr + j * 3 + 0, mask=m, other=0.0)
        yj = tl.load(X_ptr + j * 3 + 1, mask=m, other=0.0)
        zj = tl.load(X_ptr + j * 3 + 2, mask=m, other=0.0)
        sx = tl.load(SHIFTS_ptr + sid * 3 + 0, mask=m, other=0.0)
        sy = tl.load(SHIFTS_ptr + sid * 3 + 1, mask=m, other=0.0)
        sz = tl.load(SHIFTS_ptr + sid * 3 + 2, mask=m, other=0.0)

        dx64 = (xj - xi) + sx
        dy64 = (yj - yi) + sy
        dz64 = (zj - zi) + sz
        r2_64 = dx64 * dx64 + dy64 * dy64 + dz64 * dz64
        valid = m & (r2_64 > 0.0) & (r2_64 <= 36.0)
        v_i32 = valid.to(tl.int32)
        n_val = tl.sum(v_i32, axis=0)

        if n_val > 0:
            pos = tl.cumsum(v_i32, axis=0) - 1 + act_cnt
            tl.store(ACT_NBR_ptr + i64 * CAP + pos, packed, mask=valid & (pos < CAP))
            act_cnt = act_cnt + n_val

            dx = dx64.to(tl.float32)
            dy = dy64.to(tl.float32)
            dz = dz64.to(tl.float32)
            r2 = dx * dx + dy * dy + dz * dz
            r = tl.sqrt(r2 + 1.0e-14)
            inv_r = 1.0 / r
            ux = dx * inv_r
            uy = dy * inv_r
            uz = dz * inv_r

            u = tl.minimum(tl.maximum((6.0 - r) * (1.0 / 6.0), 0.0), 1.0)
            xx = 1.0 - u
            u2 = u * u
            u4 = u2 * u2
            env = tl.where(valid, u4 * (1.0 + xx * (4.0 + xx * (10.0 + xx * (20.0 + xx * 35.0)))), 0.0)

            z = r[:, None] * freqs[None, :]
            small_z = tl.abs(z) < 0.25
            safe_z = tl.where(small_z, 1.0, z)
            z2 = z * z
            rbf_taylor = 1.0 + z2 * (-1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 * (-1.0 / 5040.0 + z2 * (1.0 / 362880.0))))
            rbf = freqs[None, :] * tl.where(small_z, rbf_taylor, tl.sin(safe_z) / safe_z)

            gate = tl.dot(rbf, w1_g, allow_tf32=False)
            val = tl.dot(rbf, w1_v, allow_tf32=False)
            hid = (gate * tl.sigmoid(gate)) * val
            rad = tl.dot(hid, w2, allow_tf32=False)

            tj = tl.load(ATYPE_ptr + j, mask=m, other=0)
            pair_id = ti * T_ACT + tj
            sc = tl.load(SCALE16_ptr + pair_id[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
            sh = tl.load(SHIFT16_ptr + pair_id[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
            amp = (rad * sc + sh) * env[:, None]

            e2 = env * env
            acc_d0 = acc_d0 + e2
            acc_dp = acc_dp + e2 * e2
            acc_s0 = acc_s0 + tl.sum(amp, axis=0)

            snorm = ux * ux + uy * uy + uz * uz
            b1 = ux
            b2 = uy
            b3 = uz
            b4 = sqrt3 * ux * uy
            b5 = sqrt3 * uy * uz
            b6 = 0.5 * (3.0 * uz * uz - snorm)
            b7 = sqrt3 * ux * uz
            b8 = half_sqrt3 * (ux * ux - uy * uy)

            h_t = tl.where(r16[:, None] == 0, b1[None, :],
                  tl.where(r16[:, None] == 1, b2[None, :],
                  tl.where(r16[:, None] == 2, b3[None, :],
                  tl.where(r16[:, None] == 3, b4[None, :],
                  tl.where(r16[:, None] == 4, b5[None, :],
                  tl.where(r16[:, None] == 5, b6[None, :],
                  tl.where(r16[:, None] == 6, b7[None, :],
                  tl.where(r16[:, None] == 7, b8[None, :], 0.0))))))))
            amp_e = amp * env[:, None]
            acc_ang = acc_ang + tl.dot(h_t, amp_e, allow_tf32=False)

    tl.store(ACT_CNT_ptr + i, act_cnt)

    # ------------------------------------------------------------------
    # Stage 2: Scalar Readout Forward + Folded Layer-0 Accumulation (3x32)
    # ------------------------------------------------------------------
    d0 = tl.sum(acc_d0, axis=0)
    dp = tl.sum(acc_dp, axis=0)
    div0 = tl.sqrt(d0 + 0.25)
    divp = tl.sqrt(dp + 0.25)
    inv_d0 = 1.0 / div0
    inv_dp = 1.0 / divp

    # Initialize z0 = [z0_0, z0_1, z0_2] (3 x [32] = exact 96 neurons) with folded type bias
    b0_base = B0_TYPE_ptr + ti * 96
    z0_0 = tl.load(b0_base + 0 + r32)
    z0_1 = tl.load(b0_base + 32 + r32)
    z0_2 = tl.load(b0_base + 64 + r32)

    # Scalar moments m0[0..7] -> accumulate directly into z0 using acc_s0 [16]
    m0_vec = acc_s0 * inv_d0  # [16], valid 0..7
    z0_0 = z0_0 + tl.sum(m0_vec[:, None] * tl.load(FW0_S96_ptr + r16[:, None] * 96 + 0 + r32[None, :], mask=r16[:, None] < 8, other=0.0), axis=0)
    z0_1 = z0_1 + tl.sum(m0_vec[:, None] * tl.load(FW0_S96_ptr + r16[:, None] * 96 + 32 + r32[None, :], mask=r16[:, None] < 8, other=0.0), axis=0)
    z0_2 = z0_2 + tl.sum(m0_vec[:, None] * tl.load(FW0_S96_ptr + r16[:, None] * 96 + 64 + r32[None, :], mask=r16[:, None] < 8, other=0.0), axis=0)

    # Normalize angular moments: acc_ang [16, 16], rows 0..2 = l=1, rows 3..7 = l=2, cols 0..3 = channels
    m_ang = acc_ang * inv_dp
    # Extract 3x4 l=1 and 5x4 l=2 by row reduction on [16, 16] -> first collapse cols with A1/A2!
    # A1_16 [16, 16] has A1[4, 4] in top-left, 0 elsewhere; A2_16 has A2[4, 4] in top-left.
    m4x4 = (r16[:, None] < 4) & (r16[None, :] < 4)
    a1_16 = tl.load(A1_ptr + r16[:, None] * 4 + r16[None, :], mask=m4x4, other=0.0)
    a2_16 = tl.load(A2_ptr + r16[:, None] * 4 + r16[None, :], mask=m4x4, other=0.0)

    # V_all = m_ang @ A1 (rows 0..2 valid); T_all = m_ang @ A2 (rows 3..7 valid)
    v_mat = tl.dot(m_ang, a1_16, allow_tf32=False)  # [16, 16], rows 0..2, cols 0..3
    t_mat = tl.dot(m_ang, a2_16, allow_tf32=False)  # [16, 16], rows 3..7, cols 0..3

    # Extract scalar components of V (3x4 = 12 scalars) via masked sums on rows 0..2
    v_x = tl.sum(tl.where(r16[:, None] == 0, v_mat, 0.0), axis=0)  # [16], cols 0..3
    v_y = tl.sum(tl.where(r16[:, None] == 1, v_mat, 0.0), axis=0)
    v_z = tl.sum(tl.where(r16[:, None] == 2, v_mat, 0.0), axis=0)

    v0x = tl.sum(tl.where(r16 == 0, v_x, 0.0), axis=0); v1x = tl.sum(tl.where(r16 == 1, v_x, 0.0), axis=0)
    v2x = tl.sum(tl.where(r16 == 2, v_x, 0.0), axis=0); v3x = tl.sum(tl.where(r16 == 3, v_x, 0.0), axis=0)
    v0y = tl.sum(tl.where(r16 == 0, v_y, 0.0), axis=0); v1y = tl.sum(tl.where(r16 == 1, v_y, 0.0), axis=0)
    v2y = tl.sum(tl.where(r16 == 2, v_y, 0.0), axis=0); v3y = tl.sum(tl.where(r16 == 3, v_y, 0.0), axis=0)
    v0z = tl.sum(tl.where(r16 == 0, v_z, 0.0), axis=0); v1z = tl.sum(tl.where(r16 == 1, v_z, 0.0), axis=0)
    v2z = tl.sum(tl.where(r16 == 2, v_z, 0.0), axis=0); v3z = tl.sum(tl.where(r16 == 3, v_z, 0.0), axis=0)

    # Extract T (5x4) -> G2 (4x4 symmetric) and Tp (5x2) using matrix ops!
    # Mask t_mat to rows 3..7 only so G2 = t_mat^T @ t_mat is exact!
    m_l2 = (r16[:, None] >= 3) & (r16[:, None] < 8) & (r16[None, :] < 4)
    t_clean = tl.where(m_l2, t_mat, 0.0)
    g2_mat = tl.dot(tl.trans(t_clean), t_clean, allow_tf32=False)  # [16, 16], top-left 4x4

    wp2_16 = tl.load(WP2_ptr + r16[:, None] * 2 + r16[None, :], mask=(r16[:, None] < 4) & (r16[None, :] < 2), other=0.0)
    tp_mat = tl.dot(t_clean, wp2_16, allow_tf32=False)  # [16, 16], rows 3..7, cols 0..1
    p_col = tl.sum(tl.where(r16[None, :] == 0, tp_mat, 0.0), axis=1)  # [16], entries 3..7
    q_col = tl.sum(tl.where(r16[None, :] == 1, tp_mat, 0.0), axis=1)
    p0 = tl.sum(tl.where(r16 == 3, p_col, 0.0), axis=0); p1 = tl.sum(tl.where(r16 == 4, p_col, 0.0), axis=0)
    p2 = tl.sum(tl.where(r16 == 5, p_col, 0.0), axis=0); p3 = tl.sum(tl.where(r16 == 6, p_col, 0.0), axis=0)
    p4 = tl.sum(tl.where(r16 == 7, p_col, 0.0), axis=0)
    q0 = tl.sum(tl.where(r16 == 3, q_col, 0.0), axis=0); q1 = tl.sum(tl.where(r16 == 4, q_col, 0.0), axis=0)
    q2 = tl.sum(tl.where(r16 == 5, q_col, 0.0), axis=0); q3 = tl.sum(tl.where(r16 == 6, q_col, 0.0), axis=0)
    q4 = tl.sum(tl.where(r16 == 7, q_col, 0.0), axis=0)

    # G1 (features 8..17)
    sqrt2 = 1.4142135623730951
    g1_00 = v0x * v0x + v0y * v0y + v0z * v0z
    g1_01 = (v0x * v1x + v0y * v1y + v0z * v1z) * sqrt2
    g1_02 = (v0x * v2x + v0y * v2y + v0z * v2z) * sqrt2
    g1_03 = (v0x * v3x + v0y * v3y + v0z * v3z) * sqrt2
    g1_11 = v1x * v1x + v1y * v1y + v1z * v1z
    g1_12 = (v1x * v2x + v1y * v2y + v1z * v2z) * sqrt2
    g1_13 = (v1x * v3x + v1y * v3y + v1z * v3z) * sqrt2
    g1_22 = v2x * v2x + v2y * v2y + v2z * v2z
    g1_23 = (v2x * v3x + v2y * v3y + v2z * v3z) * sqrt2
    g1_33 = v3x * v3x + v3y * v3y + v3z * v3z

    # Pack G1 (10) into [16] vector for single batched reduction with W0[8..17]
    f_g1 = tl.where(r16 == 0, g1_00, tl.where(r16 == 1, g1_01, tl.where(r16 == 2, g1_02,
           tl.where(r16 == 3, g1_03, tl.where(r16 == 4, g1_11, tl.where(r16 == 5, g1_12,
           tl.where(r16 == 6, g1_13, tl.where(r16 == 7, g1_22, tl.where(r16 == 8, g1_23,
           tl.where(r16 == 9, g1_33, 0.0))))))))))
    z0_0 = z0_0 + tl.sum(f_g1[:, None] * tl.load(FW0_S96_ptr + (8 + r16[:, None]) * 96 + 0 + r32[None, :], mask=r16[:, None] < 10, other=0.0), axis=0)
    z0_1 = z0_1 + tl.sum(f_g1[:, None] * tl.load(FW0_S96_ptr + (8 + r16[:, None]) * 96 + 32 + r32[None, :], mask=r16[:, None] < 10, other=0.0), axis=0)
    z0_2 = z0_2 + tl.sum(f_g1[:, None] * tl.load(FW0_S96_ptr + (8 + r16[:, None]) * 96 + 64 + r32[None, :], mask=r16[:, None] < 10, other=0.0), axis=0)

    # G2 (features 18..27) from g2_mat [16, 16]
    g2_r0 = tl.sum(tl.where(r16[:, None] == 0, g2_mat, 0.0), axis=0)
    g2_r1 = tl.sum(tl.where(r16[:, None] == 1, g2_mat, 0.0), axis=0)
    g2_r2 = tl.sum(tl.where(r16[:, None] == 2, g2_mat, 0.0), axis=0)
    g2_r3 = tl.sum(tl.where(r16[:, None] == 3, g2_mat, 0.0), axis=0)
    g2_00 = tl.sum(tl.where(r16 == 0, g2_r0, 0.0), axis=0)
    g2_01 = tl.sum(tl.where(r16 == 1, g2_r0, 0.0), axis=0) * sqrt2
    g2_02 = tl.sum(tl.where(r16 == 2, g2_r0, 0.0), axis=0) * sqrt2
    g2_03 = tl.sum(tl.where(r16 == 3, g2_r0, 0.0), axis=0) * sqrt2
    g2_11 = tl.sum(tl.where(r16 == 1, g2_r1, 0.0), axis=0)
    g2_12 = tl.sum(tl.where(r16 == 2, g2_r1, 0.0), axis=0) * sqrt2
    g2_13 = tl.sum(tl.where(r16 == 3, g2_r1, 0.0), axis=0) * sqrt2
    g2_22 = tl.sum(tl.where(r16 == 2, g2_r2, 0.0), axis=0)
    g2_23 = tl.sum(tl.where(r16 == 3, g2_r2, 0.0), axis=0) * sqrt2
    g2_33 = tl.sum(tl.where(r16 == 3, g2_r3, 0.0), axis=0)

    f_g2 = tl.where(r16 == 0, g2_00, tl.where(r16 == 1, g2_01, tl.where(r16 == 2, g2_02,
           tl.where(r16 == 3, g2_03, tl.where(r16 == 4, g2_11, tl.where(r16 == 5, g2_12,
           tl.where(r16 == 6, g2_13, tl.where(r16 == 7, g2_22, tl.where(r16 == 8, g2_23,
           tl.where(r16 == 9, g2_33, 0.0))))))))))
    z0_0 = z0_0 + tl.sum(f_g2[:, None] * tl.load(FW0_S96_ptr + (18 + r16[:, None]) * 96 + 0 + r32[None, :], mask=r16[:, None] < 10, other=0.0), axis=0)
    z0_1 = z0_1 + tl.sum(f_g2[:, None] * tl.load(FW0_S96_ptr + (18 + r16[:, None]) * 96 + 32 + r32[None, :], mask=r16[:, None] < 10, other=0.0), axis=0)
    z0_2 = z0_2 + tl.sum(f_g2[:, None] * tl.load(FW0_S96_ptr + (18 + r16[:, None]) * 96 + 64 + r32[None, :], mask=r16[:, None] < 10, other=0.0), axis=0)

    # STF Q0, Q1 and u0a, u1a
    inv_s2 = 0.7071067811865475
    inv_s6 = 0.4082482904638631
    Q0_xy = p0 * inv_s2; Q0_yz = p1 * inv_s2; Q0_xz = p3 * inv_s2
    Q0_xx = -p2 * inv_s6 + p4 * inv_s2; Q0_yy = -p2 * inv_s6 - p4 * inv_s2; Q0_zz = 2.0 * p2 * inv_s6
    Q1_xy = q0 * inv_s2; Q1_yz = q1 * inv_s2; Q1_xz = q3 * inv_s2
    Q1_xx = -q2 * inv_s6 + q4 * inv_s2; Q1_yy = -q2 * inv_s6 - q4 * inv_s2; Q1_zz = 2.0 * q2 * inv_s6

    u00x = Q0_xx * v0x + Q0_xy * v0y + Q0_xz * v0z; u00y = Q0_xy * v0x + Q0_yy * v0y + Q0_yz * v0z; u00z = Q0_xz * v0x + Q0_yz * v0y + Q0_zz * v0z
    u01x = Q0_xx * v1x + Q0_xy * v1y + Q0_xz * v1z; u01y = Q0_xy * v1x + Q0_yy * v1y + Q0_yz * v1z; u01z = Q0_xz * v1x + Q0_yz * v1y + Q0_zz * v1z
    u02x = Q0_xx * v2x + Q0_xy * v2y + Q0_xz * v2z; u02y = Q0_xy * v2x + Q0_yy * v2y + Q0_yz * v2z; u02z = Q0_xz * v2x + Q0_yz * v2y + Q0_zz * v2z
    u03x = Q0_xx * v3x + Q0_xy * v3y + Q0_xz * v3z; u03y = Q0_xy * v3x + Q0_yy * v3y + Q0_yz * v3z; u03z = Q0_xz * v3x + Q0_yz * v3y + Q0_zz * v3z

    u10x = Q1_xx * v0x + Q1_xy * v0y + Q1_xz * v0z; u10y = Q1_xy * v0x + Q1_yy * v0y + Q1_yz * v0z; u10z = Q1_xz * v0x + Q1_yz * v0y + Q1_zz * v0z
    u11x = Q1_xx * v1x + Q1_xy * v1y + Q1_xz * v1z; u11y = Q1_xy * v1x + Q1_yy * v1y + Q1_yz * v1z; u11z = Q1_xz * v1x + Q1_yz * v1y + Q1_zz * v1z
    u12x = Q1_xx * v2x + Q1_xy * v2y + Q1_xz * v2z; u12y = Q1_xy * v2x + Q1_yy * v2y + Q1_yz * v2z; u12z = Q1_xz * v2x + Q1_yz * v2y + Q1_zz * v2z
    u13x = Q1_xx * v3x + Q1_xy * v3y + Q1_xz * v3z; u13y = Q1_xy * v3x + Q1_yy * v3y + Q1_yz * v3z; u13z = Q1_xz * v3x + Q1_yz * v3y + Q1_zz * v3z

    # B112 (28..47): split into [28..43] (16) and [44..47] + B222[48..51] + Quartic[52..59] (16)
    c112 = -0.4472135954999579
    c112_s2 = -0.6324555320336759
    f_b1 = tl.where(r16 == 0,  (v0x * u00x + v0y * u00y + v0z * u00z) * c112,
           tl.where(r16 == 1,  (v0x * u10x + v0y * u10y + v0z * u10z) * c112,
           tl.where(r16 == 2,  (v0x * u01x + v0y * u01y + v0z * u01z) * c112_s2,
           tl.where(r16 == 3,  (v0x * u11x + v0y * u11y + v0z * u11z) * c112_s2,
           tl.where(r16 == 4,  (v0x * u02x + v0y * u02y + v0z * u02z) * c112_s2,
           tl.where(r16 == 5,  (v0x * u12x + v0y * u12y + v0z * u12z) * c112_s2,
           tl.where(r16 == 6,  (v0x * u03x + v0y * u03y + v0z * u03z) * c112_s2,
           tl.where(r16 == 7,  (v0x * u13x + v0y * u13y + v0z * u13z) * c112_s2,
           tl.where(r16 == 8,  (v1x * u01x + v1y * u01y + v1z * u01z) * c112,
           tl.where(r16 == 9,  (v1x * u11x + v1y * u11y + v1z * u11z) * c112,
           tl.where(r16 == 10, (v1x * u02x + v1y * u02y + v1z * u02z) * c112_s2,
           tl.where(r16 == 11, (v1x * u12x + v1y * u12y + v1z * u12z) * c112_s2,
           tl.where(r16 == 12, (v1x * u03x + v1y * u03y + v1z * u03z) * c112_s2,
           tl.where(r16 == 13, (v1x * u13x + v1y * u13y + v1z * u13z) * c112_s2,
           tl.where(r16 == 14, (v2x * u02x + v2y * u02y + v2z * u02z) * c112,
                               (v2x * u12x + v2y * u12y + v2z * u12z) * c112)))))))))))))))
    z0_0 = z0_0 + tl.sum(f_b1[:, None] * tl.load(FW0_S96_ptr + (28 + r16[:, None]) * 96 + 0 + r32[None, :]), axis=0)
    z0_1 = z0_1 + tl.sum(f_b1[:, None] * tl.load(FW0_S96_ptr + (28 + r16[:, None]) * 96 + 32 + r32[None, :]), axis=0)
    z0_2 = z0_2 + tl.sum(f_b1[:, None] * tl.load(FW0_S96_ptr + (28 + r16[:, None]) * 96 + 64 + r32[None, :]), axis=0)

    c1 = 0.23904572186687872
    c2 = 0.20701966780270625
    b222_0 = c1 * (3.0 * (p0 * p0 + p4 * p4 - 0.5 * (p1 * p1 + p3 * p3)) * p2 - p2 * p2 * p2) + c2 * (3.0 * (p1 * p1 - p3 * p3) * p4 - 6.0 * p0 * p1 * p3)
    b222_1 = (c1 * ((p0 * p0 + p4 * p4 - 0.5 * (p1 * p1 + p3 * p3)) * q2 + 2.0 * (p0 * q0 + p4 * q4 - 0.5 * (p1 * q1 + p3 * q3)) * p2 - p2 * p2 * q2)
            + c2 * ((p1 * p1 - p3 * p3) * q4 + 2.0 * (p1 * q1 - p3 * q3) * p4 - 2.0 * (p0 * (p1 * q3 + p3 * q1) + q0 * p1 * p3))) * sqrt3
    b222_2 = (c1 * ((q0 * q0 + q4 * q4 - 0.5 * (q1 * q1 + q3 * q3)) * p2 + 2.0 * (q0 * p0 + q4 * p4 - 0.5 * (q1 * p1 + q3 * p3)) * q2 - q2 * q2 * p2)
            + c2 * ((q1 * q1 - q3 * q3) * p4 + 2.0 * (q1 * p1 - q3 * p3) * q4 - 2.0 * (q0 * (q1 * p3 + q3 * p1) + p0 * q1 * q3))) * sqrt3
    b222_3 = c1 * (3.0 * (q0 * q0 + q4 * q4 - 0.5 * (q1 * q1 + q3 * q3)) * q2 - q2 * q2 * q2) + c2 * (3.0 * (q1 * q1 - q3 * q3) * q4 - 6.0 * q0 * q1 * q3)

    f_b2 = tl.where(r16 == 0,  (v2x * u03x + v2y * u03y + v2z * u03z) * c112_s2,
           tl.where(r16 == 1,  (v2x * u13x + v2y * u13y + v2z * u13z) * c112_s2,
           tl.where(r16 == 2,  (v3x * u03x + v3y * u03y + v3z * u03z) * c112,
           tl.where(r16 == 3,  (v3x * u13x + v3y * u13y + v3z * u13z) * c112,
           tl.where(r16 == 4,  b222_0,
           tl.where(r16 == 5,  b222_1,
           tl.where(r16 == 6,  b222_2,
           tl.where(r16 == 7,  b222_3,
           tl.where(r16 == 8,  u00x * u00x + u00y * u00y + u00z * u00z,
           tl.where(r16 == 9,  u01x * u01x + u01y * u01y + u01z * u01z,
           tl.where(r16 == 10, u02x * u02x + u02y * u02y + u02z * u02z,
           tl.where(r16 == 11, u03x * u03x + u03y * u03y + u03z * u03z,
           tl.where(r16 == 12, u10x * u10x + u10y * u10y + u10z * u10z,
           tl.where(r16 == 13, u11x * u11x + u11y * u11y + u11z * u11z,
           tl.where(r16 == 14, u12x * u12x + u12y * u12y + u12z * u12z,
                               u13x * u13x + u13y * u13y + u13z * u13z)))))))))))))))
    z0_0 = z0_0 + tl.sum(f_b2[:, None] * tl.load(FW0_S96_ptr + (44 + r16[:, None]) * 96 + 0 + r32[None, :]), axis=0)
    z0_1 = z0_1 + tl.sum(f_b2[:, None] * tl.load(FW0_S96_ptr + (44 + r16[:, None]) * 96 + 32 + r32[None, :]), axis=0)
    z0_2 = z0_2 + tl.sum(f_b2[:, None] * tl.load(FW0_S96_ptr + (44 + r16[:, None]) * 96 + 64 + r32[None, :]), axis=0)

    # Divisors (60..61): subtract MEAN_DIV0, MEAN_DIVP inline (zero cancellation)
    d0_c = div0 - MEAN_DIV0
    dp_c = divp - MEAN_DIVP
    z0_0 = z0_0 + d0_c * tl.load(FW0_S96_ptr + 60 * 96 + 0 + r32) + dp_c * tl.load(FW0_S96_ptr + 61 * 96 + 0 + r32)
    z0_1 = z0_1 + d0_c * tl.load(FW0_S96_ptr + 60 * 96 + 32 + r32) + dp_c * tl.load(FW0_S96_ptr + 61 * 96 + 32 + r32)
    z0_2 = z0_2 + d0_c * tl.load(FW0_S96_ptr + 60 * 96 + 64 + r32) + dp_c * tl.load(FW0_S96_ptr + 61 * 96 + 64 + r32)

    # ------------------------------------------------------------------
    # Stage 3: Exact 3x32 GEMV 4-Layer SiLU ResNet FittingNet Fwd + Bwd
    # ------------------------------------------------------------------
    s0_0 = tl.sigmoid(z0_0); h0_0 = z0_0 * s0_0
    s0_1 = tl.sigmoid(z0_1); h0_1 = z0_1 * s0_1
    s0_2 = tl.sigmoid(z0_2); h0_2 = z0_2 * s0_2

    # Layer 1: z1 = h0 @ FW1 + FB1; h1 = silu(z1) + h0 (sequential single-tile loads to cut GPR peak 3x)
    r32_r = r32[:, None]
    r32_c = r32[None, :]
    z1_0 = tl.load(FB1_96_ptr + 0 + r32) + tl.sum(h0_0[:, None] * tl.load(FW1_96_ptr + (0 + r32_r) * 96 + 0 + r32_c), axis=0)
    z1_0 = z1_0 + tl.sum(h0_1[:, None] * tl.load(FW1_96_ptr + (32 + r32_r) * 96 + 0 + r32_c), axis=0)
    z1_0 = z1_0 + tl.sum(h0_2[:, None] * tl.load(FW1_96_ptr + (64 + r32_r) * 96 + 0 + r32_c), axis=0)

    z1_1 = tl.load(FB1_96_ptr + 32 + r32) + tl.sum(h0_0[:, None] * tl.load(FW1_96_ptr + (0 + r32_r) * 96 + 32 + r32_c), axis=0)
    z1_1 = z1_1 + tl.sum(h0_1[:, None] * tl.load(FW1_96_ptr + (32 + r32_r) * 96 + 32 + r32_c), axis=0)
    z1_1 = z1_1 + tl.sum(h0_2[:, None] * tl.load(FW1_96_ptr + (64 + r32_r) * 96 + 32 + r32_c), axis=0)

    z1_2 = tl.load(FB1_96_ptr + 64 + r32) + tl.sum(h0_0[:, None] * tl.load(FW1_96_ptr + (0 + r32_r) * 96 + 64 + r32_c), axis=0)
    z1_2 = z1_2 + tl.sum(h0_1[:, None] * tl.load(FW1_96_ptr + (32 + r32_r) * 96 + 64 + r32_c), axis=0)
    z1_2 = z1_2 + tl.sum(h0_2[:, None] * tl.load(FW1_96_ptr + (64 + r32_r) * 96 + 64 + r32_c), axis=0)

    s1_0 = tl.sigmoid(z1_0); h1_0 = z1_0 * s1_0 + h0_0
    s1_1 = tl.sigmoid(z1_1); h1_1 = z1_1 * s1_1 + h0_1
    s1_2 = tl.sigmoid(z1_2); h1_2 = z1_2 * s1_2 + h0_2

    # Layer 2: z2 = h1 @ FW2 + FB2; h2 = silu(z2) + h1
    z2_0 = tl.load(FB2_96_ptr + 0 + r32) + tl.sum(h1_0[:, None] * tl.load(FW2_96_ptr + (0 + r32_r) * 96 + 0 + r32_c), axis=0)
    z2_0 = z2_0 + tl.sum(h1_1[:, None] * tl.load(FW2_96_ptr + (32 + r32_r) * 96 + 0 + r32_c), axis=0)
    z2_0 = z2_0 + tl.sum(h1_2[:, None] * tl.load(FW2_96_ptr + (64 + r32_r) * 96 + 0 + r32_c), axis=0)

    z2_1 = tl.load(FB2_96_ptr + 32 + r32) + tl.sum(h1_0[:, None] * tl.load(FW2_96_ptr + (0 + r32_r) * 96 + 32 + r32_c), axis=0)
    z2_1 = z2_1 + tl.sum(h1_1[:, None] * tl.load(FW2_96_ptr + (32 + r32_r) * 96 + 32 + r32_c), axis=0)
    z2_1 = z2_1 + tl.sum(h1_2[:, None] * tl.load(FW2_96_ptr + (64 + r32_r) * 96 + 32 + r32_c), axis=0)

    z2_2 = tl.load(FB2_96_ptr + 64 + r32) + tl.sum(h1_0[:, None] * tl.load(FW2_96_ptr + (0 + r32_r) * 96 + 64 + r32_c), axis=0)
    z2_2 = z2_2 + tl.sum(h1_1[:, None] * tl.load(FW2_96_ptr + (32 + r32_r) * 96 + 64 + r32_c), axis=0)
    z2_2 = z2_2 + tl.sum(h1_2[:, None] * tl.load(FW2_96_ptr + (64 + r32_r) * 96 + 64 + r32_c), axis=0)

    s2_0 = tl.sigmoid(z2_0); h2_0 = z2_0 * s2_0 + h1_0
    s2_1 = tl.sigmoid(z2_1); h2_1 = z2_1 * s2_1 + h1_1
    s2_2 = tl.sigmoid(z2_2); h2_2 = z2_2 * s2_2 + h1_2

    # Layer 3: y = h2 @ FW3 + FB3
    w3_0 = tl.load(FW3_96_ptr + 0 + r32)
    w3_1 = tl.load(FW3_96_ptr + 32 + r32)
    w3_2 = tl.load(FW3_96_ptr + 64 + r32)
    if COMPUTE_ENERGY:
        y = tl.sum(h2_0 * w3_0 + h2_1 * w3_1 + h2_2 * w3_2, axis=0) + FB3_val
        ob = tl.load(OUT_BIAS_ptr + ti)
        tl.store(ATOM_E_ptr + i, y.to(tl.float64) + ob)

    # Backward Layer 2
    gz2_0 = w3_0 * (s2_0 * (1.0 + z2_0 * (1.0 - s2_0)))
    gz2_1 = w3_1 * (s2_1 * (1.0 + z2_1 * (1.0 - s2_1)))
    gz2_2 = w3_2 * (s2_2 * (1.0 + z2_2 * (1.0 - s2_2)))

    gh1_0 = w3_0 + tl.sum(tl.load(FW2_96_ptr + (0 + r32_r) * 96 + 0 + r32_c) * gz2_0[None, :], axis=1)
    gh1_0 = gh1_0 + tl.sum(tl.load(FW2_96_ptr + (0 + r32_r) * 96 + 32 + r32_c) * gz2_1[None, :], axis=1)
    gh1_0 = gh1_0 + tl.sum(tl.load(FW2_96_ptr + (0 + r32_r) * 96 + 64 + r32_c) * gz2_2[None, :], axis=1)

    gh1_1 = w3_1 + tl.sum(tl.load(FW2_96_ptr + (32 + r32_r) * 96 + 0 + r32_c) * gz2_0[None, :], axis=1)
    gh1_1 = gh1_1 + tl.sum(tl.load(FW2_96_ptr + (32 + r32_r) * 96 + 32 + r32_c) * gz2_1[None, :], axis=1)
    gh1_1 = gh1_1 + tl.sum(tl.load(FW2_96_ptr + (32 + r32_r) * 96 + 64 + r32_c) * gz2_2[None, :], axis=1)

    gh1_2 = w3_2 + tl.sum(tl.load(FW2_96_ptr + (64 + r32_r) * 96 + 0 + r32_c) * gz2_0[None, :], axis=1)
    gh1_2 = gh1_2 + tl.sum(tl.load(FW2_96_ptr + (64 + r32_r) * 96 + 32 + r32_c) * gz2_1[None, :], axis=1)
    gh1_2 = gh1_2 + tl.sum(tl.load(FW2_96_ptr + (64 + r32_r) * 96 + 64 + r32_c) * gz2_2[None, :], axis=1)

    # Backward Layer 1
    gz1_0 = gh1_0 * (s1_0 * (1.0 + z1_0 * (1.0 - s1_0)))
    gz1_1 = gh1_1 * (s1_1 * (1.0 + z1_1 * (1.0 - s1_1)))
    gz1_2 = gh1_2 * (s1_2 * (1.0 + z1_2 * (1.0 - s1_2)))

    gh0_0 = gh1_0 + tl.sum(tl.load(FW1_96_ptr + (0 + r32_r) * 96 + 0 + r32_c) * gz1_0[None, :], axis=1)
    gh0_0 = gh0_0 + tl.sum(tl.load(FW1_96_ptr + (0 + r32_r) * 96 + 32 + r32_c) * gz1_1[None, :], axis=1)
    gh0_0 = gh0_0 + tl.sum(tl.load(FW1_96_ptr + (0 + r32_r) * 96 + 64 + r32_c) * gz1_2[None, :], axis=1)

    gh0_1 = gh1_1 + tl.sum(tl.load(FW1_96_ptr + (32 + r32_r) * 96 + 0 + r32_c) * gz1_0[None, :], axis=1)
    gh0_1 = gh0_1 + tl.sum(tl.load(FW1_96_ptr + (32 + r32_r) * 96 + 32 + r32_c) * gz1_1[None, :], axis=1)
    gh0_1 = gh0_1 + tl.sum(tl.load(FW1_96_ptr + (32 + r32_r) * 96 + 64 + r32_c) * gz1_2[None, :], axis=1)

    gh0_2 = gh1_2 + tl.sum(tl.load(FW1_96_ptr + (64 + r32_r) * 96 + 0 + r32_c) * gz1_0[None, :], axis=1)
    gh0_2 = gh0_2 + tl.sum(tl.load(FW1_96_ptr + (64 + r32_r) * 96 + 32 + r32_c) * gz1_1[None, :], axis=1)
    gh0_2 = gh0_2 + tl.sum(tl.load(FW1_96_ptr + (64 + r32_r) * 96 + 64 + r32_c) * gz1_2[None, :], axis=1)

    # Backward Layer 0 -> gz0 [3 x 32]
    gz0_0 = gh0_0 * (s0_0 * (1.0 + z0_0 * (1.0 - s0_0)))
    gz0_1 = gh0_1 * (s0_1 * (1.0 + z0_1 * (1.0 - s0_1)))
    gz0_2 = gh0_2 * (s0_2 * (1.0 + z0_2 * (1.0 - s0_2)))

    # ------------------------------------------------------------------
    # Stage 4: Layer-0 Backward + Scalar Readout Backward -> G_SCAL, G_ANG_T
    # (Reload FW0_S96 from L1 cache to keep peak register count low across FittingNet)
    # ------------------------------------------------------------------
    gm0_vec = tl.sum(
        tl.load(FW0_S96_ptr + r16[:, None] * 96 + 0 + r32[None, :], mask=r16[:, None] < 8, other=0.0) * gz0_0[None, :]
        + tl.load(FW0_S96_ptr + r16[:, None] * 96 + 32 + r32[None, :], mask=r16[:, None] < 8, other=0.0) * gz0_1[None, :]
        + tl.load(FW0_S96_ptr + r16[:, None] * 96 + 64 + r32[None, :], mask=r16[:, None] < 8, other=0.0) * gz0_2[None, :],
        axis=1,
    )
    gs_base = G_SCAL_ptr + i * 16
    tl.store(gs_base + 2 + r16, gm0_vec * inv_d0, mask=r16 < 8)
    tl.store(gs_base + 10 + r16, tl.zeros([16], dtype=tl.float32), mask=r16 < 6)
    g_d0_from_m0 = tl.sum(gm0_vec * m0_vec, axis=0)

    g_div0 = tl.sum(
        tl.load(FW0_S96_ptr + 60 * 96 + 0 + r32) * gz0_0
        + tl.load(FW0_S96_ptr + 60 * 96 + 32 + r32) * gz0_1
        + tl.load(FW0_S96_ptr + 60 * 96 + 64 + r32) * gz0_2,
        axis=0,
    )
    g_divp = tl.sum(
        tl.load(FW0_S96_ptr + 61 * 96 + 0 + r32) * gz0_0
        + tl.load(FW0_S96_ptr + 61 * 96 + 32 + r32) * gz0_1
        + tl.load(FW0_S96_ptr + 61 * 96 + 64 + r32) * gz0_2,
        axis=0,
    )
    tl.store(gs_base + 0, (g_div0 - g_d0_from_m0 * inv_d0) * (0.5 * inv_d0))

    # Feature gradients for G1 (10), G2 (10), B112_part1 (16), B112_part2+B222+Q (16)
    gg1_vec = tl.sum(
        tl.load(FW0_S96_ptr + (8 + r16[:, None]) * 96 + 0 + r32[None, :], mask=r16[:, None] < 10, other=0.0) * gz0_0[None, :]
        + tl.load(FW0_S96_ptr + (8 + r16[:, None]) * 96 + 32 + r32[None, :], mask=r16[:, None] < 10, other=0.0) * gz0_1[None, :]
        + tl.load(FW0_S96_ptr + (8 + r16[:, None]) * 96 + 64 + r32[None, :], mask=r16[:, None] < 10, other=0.0) * gz0_2[None, :],
        axis=1,
    )
    gg2_vec = tl.sum(
        tl.load(FW0_S96_ptr + (18 + r16[:, None]) * 96 + 0 + r32[None, :], mask=r16[:, None] < 10, other=0.0) * gz0_0[None, :]
        + tl.load(FW0_S96_ptr + (18 + r16[:, None]) * 96 + 32 + r32[None, :], mask=r16[:, None] < 10, other=0.0) * gz0_1[None, :]
        + tl.load(FW0_S96_ptr + (18 + r16[:, None]) * 96 + 64 + r32[None, :], mask=r16[:, None] < 10, other=0.0) * gz0_2[None, :],
        axis=1,
    )
    gb1_vec = tl.sum(
        tl.load(FW0_S96_ptr + (28 + r16[:, None]) * 96 + 0 + r32[None, :]) * gz0_0[None, :]
        + tl.load(FW0_S96_ptr + (28 + r16[:, None]) * 96 + 32 + r32[None, :]) * gz0_1[None, :]
        + tl.load(FW0_S96_ptr + (28 + r16[:, None]) * 96 + 64 + r32[None, :]) * gz0_2[None, :],
        axis=1,
    )
    gb2_vec = tl.sum(
        tl.load(FW0_S96_ptr + (44 + r16[:, None]) * 96 + 0 + r32[None, :]) * gz0_0[None, :]
        + tl.load(FW0_S96_ptr + (44 + r16[:, None]) * 96 + 32 + r32[None, :]) * gz0_1[None, :]
        + tl.load(FW0_S96_ptr + (44 + r16[:, None]) * 96 + 64 + r32[None, :]) * gz0_2[None, :],
        axis=1,
    )

    # Unpack B112 + Quartic gradients
    s0_00 = tl.sum(tl.where(r16 == 0,  gb1_vec, 0.0), axis=0) * c112
    s1_00 = tl.sum(tl.where(r16 == 1,  gb1_vec, 0.0), axis=0) * c112
    s0_01 = tl.sum(tl.where(r16 == 2,  gb1_vec, 0.0), axis=0) * c112_s2
    s1_01 = tl.sum(tl.where(r16 == 3,  gb1_vec, 0.0), axis=0) * c112_s2
    s0_02 = tl.sum(tl.where(r16 == 4,  gb1_vec, 0.0), axis=0) * c112_s2
    s1_02 = tl.sum(tl.where(r16 == 5,  gb1_vec, 0.0), axis=0) * c112_s2
    s0_03 = tl.sum(tl.where(r16 == 6,  gb1_vec, 0.0), axis=0) * c112_s2
    s1_03 = tl.sum(tl.where(r16 == 7,  gb1_vec, 0.0), axis=0) * c112_s2
    s0_11 = tl.sum(tl.where(r16 == 8,  gb1_vec, 0.0), axis=0) * c112
    s1_11 = tl.sum(tl.where(r16 == 9,  gb1_vec, 0.0), axis=0) * c112
    s0_12 = tl.sum(tl.where(r16 == 10, gb1_vec, 0.0), axis=0) * c112_s2
    s1_12 = tl.sum(tl.where(r16 == 11, gb1_vec, 0.0), axis=0) * c112_s2
    s0_13 = tl.sum(tl.where(r16 == 12, gb1_vec, 0.0), axis=0) * c112_s2
    s1_13 = tl.sum(tl.where(r16 == 13, gb1_vec, 0.0), axis=0) * c112_s2
    s0_22 = tl.sum(tl.where(r16 == 14, gb1_vec, 0.0), axis=0) * c112
    s1_22 = tl.sum(tl.where(r16 == 15, gb1_vec, 0.0), axis=0) * c112
    s0_23 = tl.sum(tl.where(r16 == 0,  gb2_vec, 0.0), axis=0) * c112_s2
    s1_23 = tl.sum(tl.where(r16 == 1,  gb2_vec, 0.0), axis=0) * c112_s2
    s0_33 = tl.sum(tl.where(r16 == 2,  gb2_vec, 0.0), axis=0) * c112
    s1_33 = tl.sum(tl.where(r16 == 3,  gb2_vec, 0.0), axis=0) * c112

    gb222_0 = tl.sum(tl.where(r16 == 4, gb2_vec, 0.0), axis=0)
    gb222_1 = tl.sum(tl.where(r16 == 5, gb2_vec, 0.0), axis=0) * sqrt3
    gb222_2 = tl.sum(tl.where(r16 == 6, gb2_vec, 0.0), axis=0) * sqrt3
    gb222_3 = tl.sum(tl.where(r16 == 7, gb2_vec, 0.0), axis=0)

    gq00 = 2.0 * tl.sum(tl.where(r16 == 8,  gb2_vec, 0.0), axis=0)
    gq01 = 2.0 * tl.sum(tl.where(r16 == 9,  gb2_vec, 0.0), axis=0)
    gq02 = 2.0 * tl.sum(tl.where(r16 == 10, gb2_vec, 0.0), axis=0)
    gq03 = 2.0 * tl.sum(tl.where(r16 == 11, gb2_vec, 0.0), axis=0)
    gq10 = 2.0 * tl.sum(tl.where(r16 == 12, gb2_vec, 0.0), axis=0)
    gq11 = 2.0 * tl.sum(tl.where(r16 == 13, gb2_vec, 0.0), axis=0)
    gq12 = 2.0 * tl.sum(tl.where(r16 == 14, gb2_vec, 0.0), axis=0)
    gq13 = 2.0 * tl.sum(tl.where(r16 == 15, gb2_vec, 0.0), axis=0)

    gu00x = s0_00 * v0x + gq00 * u00x; gu00y = s0_00 * v0y + gq00 * u00y; gu00z = s0_00 * v0z + gq00 * u00z
    gu01x = s0_01 * v0x + s0_11 * v1x + gq01 * u01x; gu01y = s0_01 * v0y + s0_11 * v1y + gq01 * u01y; gu01z = s0_01 * v0z + s0_11 * v1z + gq01 * u01z
    gu02x = s0_02 * v0x + s0_12 * v1x + s0_22 * v2x + gq02 * u02x; gu02y = s0_02 * v0y + s0_12 * v1y + s0_22 * v2y + gq02 * u02y; gu02z = s0_02 * v0z + s0_12 * v1z + s0_22 * v2z + gq02 * u02z
    gu03x = s0_03 * v0x + s0_13 * v1x + s0_23 * v2x + s0_33 * v3x + gq03 * u03x; gu03y = s0_03 * v0y + s0_13 * v1y + s0_23 * v2y + s0_33 * v3y + gq03 * u03y; gu03z = s0_03 * v0z + s0_13 * v1z + s0_23 * v2z + s0_33 * v3z + gq03 * u03z

    gu10x = s1_00 * v0x + gq10 * u10x; gu10y = s1_00 * v0y + gq10 * u10y; gu10z = s1_00 * v0z + gq10 * u10z
    gu11x = s1_01 * v0x + s1_11 * v1x + gq11 * u11x; gu11y = s1_01 * v0y + s1_11 * v1y + gq11 * u11y; gu11z = s1_01 * v0z + s1_11 * v1z + gq11 * u11z
    gu12x = s1_02 * v0x + s1_12 * v1x + s1_22 * v2x + gq12 * u12x; gu12y = s1_02 * v0y + s1_12 * v1y + s1_22 * v2y + gq12 * u12y; gu12z = s1_02 * v0z + s1_12 * v1z + s1_22 * v2z + gq12 * u12z
    gu13x = s1_03 * v0x + s1_13 * v1x + s1_23 * v2x + s1_33 * v3x + gq13 * u13x; gu13y = s1_03 * v0y + s1_13 * v1y + s1_23 * v2y + s1_33 * v3y + gq13 * u13y; gu13z = s1_03 * v0z + s1_13 * v1z + s1_23 * v2z + s1_33 * v3z + gq13 * u13z

    gg1_00 = 2.0 * tl.sum(tl.where(r16 == 0, gg1_vec, 0.0), axis=0)
    gg1_01 = sqrt2 * tl.sum(tl.where(r16 == 1, gg1_vec, 0.0), axis=0)
    gg1_02 = sqrt2 * tl.sum(tl.where(r16 == 2, gg1_vec, 0.0), axis=0)
    gg1_03 = sqrt2 * tl.sum(tl.where(r16 == 3, gg1_vec, 0.0), axis=0)
    gg1_11 = 2.0 * tl.sum(tl.where(r16 == 4, gg1_vec, 0.0), axis=0)
    gg1_12 = sqrt2 * tl.sum(tl.where(r16 == 5, gg1_vec, 0.0), axis=0)
    gg1_13 = sqrt2 * tl.sum(tl.where(r16 == 6, gg1_vec, 0.0), axis=0)
    gg1_22 = 2.0 * tl.sum(tl.where(r16 == 7, gg1_vec, 0.0), axis=0)
    gg1_23 = sqrt2 * tl.sum(tl.where(r16 == 8, gg1_vec, 0.0), axis=0)
    gg1_33 = 2.0 * tl.sum(tl.where(r16 == 9, gg1_vec, 0.0), axis=0)

    gv0x = (gg1_00 * v0x + gg1_01 * v1x + gg1_02 * v2x + gg1_03 * v3x
          + s0_00 * u00x + s0_01 * u01x + s0_02 * u02x + s0_03 * u03x
          + s1_00 * u10x + s1_01 * u11x + s1_02 * u12x + s1_03 * u13x
          + Q0_xx * gu00x + Q0_xy * gu00y + Q0_xz * gu00z + Q1_xx * gu10x + Q1_xy * gu10y + Q1_xz * gu10z)
    gv0y = (gg1_00 * v0y + gg1_01 * v1y + gg1_02 * v2y + gg1_03 * v3y
          + s0_00 * u00y + s0_01 * u01y + s0_02 * u02y + s0_03 * u03y
          + s1_00 * u10y + s1_01 * u11y + s1_02 * u12y + s1_03 * u13y
          + Q0_xy * gu00x + Q0_yy * gu00y + Q0_yz * gu00z + Q1_xy * gu10x + Q1_yy * gu10y + Q1_yz * gu10z)
    gv0z = (gg1_00 * v0z + gg1_01 * v1z + gg1_02 * v2z + gg1_03 * v3z
          + s0_00 * u00z + s0_01 * u01z + s0_02 * u02z + s0_03 * u03z
          + s1_00 * u10z + s1_01 * u11z + s1_02 * u12z + s1_03 * u13z
          + Q0_xz * gu00x + Q0_yz * gu00y + Q0_zz * gu00z + Q1_xz * gu10x + Q1_yz * gu10y + Q1_zz * gu10z)

    gv1x = (gg1_01 * v0x + gg1_11 * v1x + gg1_12 * v2x + gg1_13 * v3x
          + s0_11 * u01x + s0_12 * u02x + s0_13 * u03x
          + s1_11 * u11x + s1_12 * u12x + s1_13 * u13x
          + Q0_xx * gu01x + Q0_xy * gu01y + Q0_xz * gu01z + Q1_xx * gu11x + Q1_xy * gu11y + Q1_xz * gu11z)
    gv1y = (gg1_01 * v0y + gg1_11 * v1y + gg1_12 * v2y + gg1_13 * v3y
          + s0_11 * u01y + s0_12 * u02y + s0_13 * u03y
          + s1_11 * u11y + s1_12 * u12y + s1_13 * u13y
          + Q0_xy * gu01x + Q0_yy * gu01y + Q0_yz * gu01z + Q1_xy * gu11x + Q1_yy * gu11y + Q1_yz * gu11z)
    gv1z = (gg1_01 * v0z + gg1_11 * v1z + gg1_12 * v2z + gg1_13 * v3z
          + s0_11 * u01z + s0_12 * u02z + s0_13 * u03z
          + s1_11 * u11z + s1_12 * u12z + s1_13 * u13z
          + Q0_xz * gu01x + Q0_yz * gu01y + Q0_zz * gu01z + Q1_xz * gu11x + Q1_yz * gu11y + Q1_zz * gu11z)

    gv2x = (gg1_02 * v0x + gg1_12 * v1x + gg1_22 * v2x + gg1_23 * v3x
          + s0_22 * u02x + s0_23 * u03x
          + s1_22 * u12x + s1_23 * u13x
          + Q0_xx * gu02x + Q0_xy * gu02y + Q0_xz * gu02z + Q1_xx * gu12x + Q1_xy * gu12y + Q1_xz * gu12z)
    gv2y = (gg1_02 * v0y + gg1_12 * v1y + gg1_22 * v2y + gg1_23 * v3y
          + s0_22 * u02y + s0_23 * u03y
          + s1_22 * u12y + s1_23 * u13y
          + Q0_xy * gu02x + Q0_yy * gu02y + Q0_yz * gu02z + Q1_xy * gu12x + Q1_yy * gu12y + Q1_yz * gu12z)
    gv2z = (gg1_02 * v0z + gg1_12 * v1z + gg1_22 * v2z + gg1_23 * v3z
          + s0_22 * u02z + s0_23 * u03z
          + s1_22 * u12z + s1_23 * u13z
          + Q0_xz * gu02x + Q0_yz * gu02y + Q0_zz * gu02z + Q1_xz * gu12x + Q1_yz * gu12y + Q1_zz * gu12z)

    gv3x = (gg1_03 * v0x + gg1_13 * v1x + gg1_23 * v2x + gg1_33 * v3x
          + s0_33 * u03x + s1_33 * u13x
          + Q0_xx * gu03x + Q0_xy * gu03y + Q0_xz * gu03z + Q1_xx * gu13x + Q1_xy * gu13y + Q1_xz * gu13z)
    gv3y = (gg1_03 * v0y + gg1_13 * v1y + gg1_23 * v2y + gg1_33 * v3y
          + s0_33 * u03y + s1_33 * u13y
          + Q0_xy * gu03x + Q0_yy * gu03y + Q0_yz * gu03z + Q1_xy * gu13x + Q1_yy * gu13y + Q1_yz * gu13z)
    gv3z = (gg1_03 * v0z + gg1_13 * v1z + gg1_23 * v2z + gg1_33 * v3z
          + s0_33 * u03z + s1_33 * u13z
          + Q0_xz * gu03x + Q0_yz * gu03y + Q0_zz * gu03z + Q1_xz * gu13x + Q1_yz * gu13y + Q1_zz * gu13z)

    # Assemble gv_mat [16, 16] (rows 0..2, cols 0..3) -> gm1_mat = gv_mat @ A1^T
    gv_r0 = tl.where(r16 == 0, gv0x, tl.where(r16 == 1, gv1x, tl.where(r16 == 2, gv2x, tl.where(r16 == 3, gv3x, 0.0))))
    gv_r1 = tl.where(r16 == 0, gv0y, tl.where(r16 == 1, gv1y, tl.where(r16 == 2, gv2y, tl.where(r16 == 3, gv3y, 0.0))))
    gv_r2 = tl.where(r16 == 0, gv0z, tl.where(r16 == 1, gv1z, tl.where(r16 == 2, gv2z, tl.where(r16 == 3, gv3z, 0.0))))
    gv_mat = tl.where(r16[:, None] == 0, gv_r0[None, :],
             tl.where(r16[:, None] == 1, gv_r1[None, :],
             tl.where(r16[:, None] == 2, gv_r2[None, :], 0.0)))
    gm1_mat = tl.dot(gv_mat, tl.trans(a1_16), allow_tf32=False)  # [16, 16], rows 0..2, cols 0..3

    # Backward of Q0, Q1 + B222 -> gp[0..4], gq[0..4]
    gQ0_xx = gu00x * v0x + gu01x * v1x + gu02x * v2x + gu03x * v3x
    gQ0_yy = gu00y * v0y + gu01y * v1y + gu02y * v2y + gu03y * v3y
    gQ0_zz = gu00z * v0z + gu01z * v1z + gu02z * v2z + gu03z * v3z
    gQ0_xy = (gu00x * v0y + gu00y * v0x) + (gu01x * v1y + gu01y * v1x) + (gu02x * v2y + gu02y * v2x) + (gu03x * v3y + gu03y * v3x)
    gQ0_yz = (gu00y * v0z + gu00z * v0y) + (gu01y * v1z + gu01z * v1y) + (gu02y * v2z + gu02z * v2y) + (gu03y * v3z + gu03z * v3y)
    gQ0_xz = (gu00x * v0z + gu00z * v0x) + (gu01x * v1z + gu01z * v1x) + (gu02x * v2z + gu02z * v2x) + (gu03x * v3z + gu03z * v3x)

    gQ1_xx = gu10x * v0x + gu11x * v1x + gu12x * v2x + gu13x * v3x
    gQ1_yy = gu10y * v0y + gu11y * v1y + gu12y * v2y + gu13y * v3y
    gQ1_zz = gu10z * v0z + gu11z * v1z + gu12z * v2z + gu13z * v3z
    gQ1_xy = (gu10x * v0y + gu10y * v0x) + (gu11x * v1y + gu11y * v1x) + (gu12x * v2y + gu12y * v2x) + (gu13x * v3y + gu13y * v3x)
    gQ1_yz = (gu10y * v0z + gu10z * v0y) + (gu11y * v1z + gu11z * v1y) + (gu12y * v2z + gu12z * v2y) + (gu13y * v3z + gu13z * v3y)
    gQ1_xz = (gu10x * v0z + gu10z * v0x) + (gu11x * v1z + gu11z * v1x) + (gu12x * v2z + gu12z * v2x) + (gu13x * v3z + gu13z * v3x)

    pp0 = 2.0 * (c1 * p0 * p2 - c2 * p1 * p3)
    pp1 = -c1 * p1 * p2 + 2.0 * c2 * (p1 * p4 - p0 * p3)
    pp2 = c1 * (p0 * p0 + p4 * p4 - 0.5 * (p1 * p1 + p3 * p3) - p2 * p2)
    pp3 = -c1 * p3 * p2 - 2.0 * c2 * (p3 * p4 + p0 * p1)
    pp4 = 2.0 * c1 * p4 * p2 + c2 * (p1 * p1 - p3 * p3)

    pq0 = c1 * (p0 * q2 + q0 * p2) - c2 * (p1 * q3 + p3 * q1)
    pq1 = -0.5 * c1 * (p1 * q2 + q1 * p2) + c2 * (p1 * q4 + q1 * p4 - p0 * q3 - q0 * p3)
    pq2 = c1 * (p0 * q0 + p4 * q4 - 0.5 * (p1 * q1 + p3 * q3) - p2 * q2)
    pq3 = -0.5 * c1 * (p3 * q2 + q3 * p2) + c2 * (-p3 * q4 - q3 * p4 - p0 * q1 - q0 * p1)
    pq4 = c1 * (p4 * q2 + q4 * p2) + c2 * (p1 * q1 - p3 * q3)

    qq0 = 2.0 * (c1 * q0 * q2 - c2 * q1 * q3)
    qq1 = -c1 * q1 * q2 + 2.0 * c2 * (q1 * q4 - q0 * q3)
    qq2 = c1 * (q0 * q0 + q4 * q4 - 0.5 * (q1 * q1 + q3 * q3) - q2 * q2)
    qq3 = -c1 * q3 * q2 - 2.0 * c2 * (q3 * q4 + q0 * q1)
    qq4 = 2.0 * c1 * q4 * q2 + c2 * (q1 * q1 - q3 * q3)

    gp0 = gQ0_xy * inv_s2 + 3.0 * gb222_0 * pp0 + 2.0 * gb222_1 * pq0 + gb222_2 * qq0
    gp1 = gQ0_yz * inv_s2 + 3.0 * gb222_0 * pp1 + 2.0 * gb222_1 * pq1 + gb222_2 * qq1
    gp2 = (-gQ0_xx - gQ0_yy + 2.0 * gQ0_zz) * inv_s6 + 3.0 * gb222_0 * pp2 + 2.0 * gb222_1 * pq2 + gb222_2 * qq2
    gp3 = gQ0_xz * inv_s2 + 3.0 * gb222_0 * pp3 + 2.0 * gb222_1 * pq3 + gb222_2 * qq3
    gp4 = (gQ0_xx - gQ0_yy) * inv_s2 + 3.0 * gb222_0 * pp4 + 2.0 * gb222_1 * pq4 + gb222_2 * qq4

    gq0 = gQ1_xy * inv_s2 + gb222_1 * pp0 + 2.0 * gb222_2 * pq0 + 3.0 * gb222_3 * qq0
    gq1 = gQ1_yz * inv_s2 + gb222_1 * pp1 + 2.0 * gb222_2 * pq1 + 3.0 * gb222_3 * qq1
    gq2 = (-gQ1_xx - gQ1_yy + 2.0 * gQ1_zz) * inv_s6 + gb222_1 * pp2 + 2.0 * gb222_2 * pq2 + 3.0 * gb222_3 * qq2
    gq3 = gQ1_xz * inv_s2 + gb222_1 * pp3 + 2.0 * gb222_2 * pq3 + 3.0 * gb222_3 * qq3
    gq4 = (gQ1_xx - gQ1_yy) * inv_s2 + gb222_1 * pp4 + 2.0 * gb222_2 * pq4 + 3.0 * gb222_3 * qq4

    # Build GG2 symmetric 4x4 in [16, 16] and gTp [16, 16] (rows 3..7, cols 0..1)
    gg2_00 = 2.0 * tl.sum(tl.where(r16 == 0, gg2_vec, 0.0), axis=0)
    gg2_01 = sqrt2 * tl.sum(tl.where(r16 == 1, gg2_vec, 0.0), axis=0)
    gg2_02 = sqrt2 * tl.sum(tl.where(r16 == 2, gg2_vec, 0.0), axis=0)
    gg2_03 = sqrt2 * tl.sum(tl.where(r16 == 3, gg2_vec, 0.0), axis=0)
    gg2_11 = 2.0 * tl.sum(tl.where(r16 == 4, gg2_vec, 0.0), axis=0)
    gg2_12 = sqrt2 * tl.sum(tl.where(r16 == 5, gg2_vec, 0.0), axis=0)
    gg2_13 = sqrt2 * tl.sum(tl.where(r16 == 6, gg2_vec, 0.0), axis=0)
    gg2_22 = 2.0 * tl.sum(tl.where(r16 == 7, gg2_vec, 0.0), axis=0)
    gg2_23 = sqrt2 * tl.sum(tl.where(r16 == 8, gg2_vec, 0.0), axis=0)
    gg2_33 = 2.0 * tl.sum(tl.where(r16 == 9, gg2_vec, 0.0), axis=0)

    gg2_r0 = tl.where(r16 == 0, gg2_00, tl.where(r16 == 1, gg2_01, tl.where(r16 == 2, gg2_02, tl.where(r16 == 3, gg2_03, 0.0))))
    gg2_r1 = tl.where(r16 == 0, gg2_01, tl.where(r16 == 1, gg2_11, tl.where(r16 == 2, gg2_12, tl.where(r16 == 3, gg2_13, 0.0))))
    gg2_r2 = tl.where(r16 == 0, gg2_02, tl.where(r16 == 1, gg2_12, tl.where(r16 == 2, gg2_22, tl.where(r16 == 3, gg2_23, 0.0))))
    gg2_r3 = tl.where(r16 == 0, gg2_03, tl.where(r16 == 1, gg2_13, tl.where(r16 == 2, gg2_23, tl.where(r16 == 3, gg2_33, 0.0))))
    gg2_mat = tl.where(r16[:, None] == 0, gg2_r0[None, :],
              tl.where(r16[:, None] == 1, gg2_r1[None, :],
              tl.where(r16[:, None] == 2, gg2_r2[None, :],
              tl.where(r16[:, None] == 3, gg2_r3[None, :], 0.0))))

    gp_col = tl.where(r16 == 3, gp0, tl.where(r16 == 4, gp1, tl.where(r16 == 5, gp2, tl.where(r16 == 6, gp3, tl.where(r16 == 7, gp4, 0.0)))))
    gq_col = tl.where(r16 == 3, gq0, tl.where(r16 == 4, gq1, tl.where(r16 == 5, gq2, tl.where(r16 == 6, gq3, tl.where(r16 == 7, gq4, 0.0)))))
    gtp_mat = tl.where(r16[None, :] == 0, gp_col[:, None], tl.where(r16[None, :] == 1, gq_col[:, None], 0.0))

    # gT = t_clean @ GG2 + gTp @ WP2^T; gm2 = gT @ A2^T (rows 3..7, cols 0..3)
    gt_mat = tl.dot(t_clean, gg2_mat, allow_tf32=False) + tl.dot(gtp_mat, tl.trans(wp2_16), allow_tf32=False)
    gm2_mat = tl.dot(gt_mat, tl.trans(a2_16), allow_tf32=False)

    # Combine gm_all [16, 16]: rows 0..2 from gm1_mat, rows 3..7 from gm2_mat
    gm_all = tl.where(r16[:, None] < 3, gm1_mat, tl.where(r16[:, None] < 8, gm2_mat, 0.0))
    m_valid_ang = (r16[:, None] < 8) & (r16[None, :] < 4)
    g_dp_from_m = tl.sum(tl.sum(tl.where(m_valid_ang, gm_all * m_ang, 0.0), axis=0), axis=0)
    tl.store(gs_base + 1, (g_divp - g_dp_from_m * inv_dp) * (0.5 * inv_dp))

    # Store transposed G_ANG_T[i, c=0..3, m=0..7] = gm_all[m, c] * inv_dp
    # col_idx = c (0..3), row_idx = m (0..7) -> offset = c * 8 + m
    tl.store(G_ANG_T_ptr + i * 32 + r16[None, :] * 8 + r16[:, None], gm_all * inv_dp, mask=m_valid_ang)


# ==============================================================================
# Path 2 (`cand_a_3k` / `cand_a_lean`): Zero-OOM, 2-Second-Compile Lean Hybrid
#   - EdgeFwd (exact 8x4 angular register accumulation, ZERO 16x16 angular tl.dot)
#   - ReadoutFwd (0 tl.dot, <1s compile) -> Native muBLAS torch.mm FittingNet +
#     5 tiny fused SiLU-ResNet Triton kernels -> ReadoutBwd (0 tl.dot, <1s compile)
# ==============================================================================

@triton.jit
def _cand_a_edge_fwd_kernel(
    X_ptr,          # [N, 3] float64
    ATYPE_ptr,      # [N] int32 (0..T_ACT-1)
    NBR_ptr,        # [N, CAP] int32
    CNT_ptr,        # [N] int32
    SHIFTS_ptr,     # [NS, 3] float64
    FREQS_ptr,      # [16] float32
    W1_G_ptr,       # [16, 32] float32
    W1_V_ptr,       # [16, 32] float32
    W2_ptr,         # [32, 16] float32
    SCALE16_ptr,    # [T_ACT*T_ACT, 16] float32
    SHIFT16_ptr,    # [T_ACT*T_ACT, 16] float32
    RED_SCAL_ptr,   # [N, 16] float32 OUTPUT ([d0, dp, s0[0..7], 0..0])
    RED_ANG_ptr,    # [N, 32] float32 OUTPUT ([4 channels x 8 harmonics], coalesced)
    ACT_NBR_ptr,    # [N, CAP] int32 OUTPUT
    ACT_CNT_ptr,    # [N] int32 OUTPUT
    N,
    T_ACT,
    CAP,
    BN: tl.constexpr,
):
    i = tl.program_id(0)
    if i >= N:
        return
    i64 = i.to(tl.int64)
    xi = tl.load(X_ptr + i * 3 + 0)
    yi = tl.load(X_ptr + i * 3 + 1)
    zi = tl.load(X_ptr + i * 3 + 2)
    ti = tl.load(ATYPE_ptr + i)
    cnt = tl.minimum(tl.load(CNT_ptr + i), CAP)

    r8 = tl.arange(0, 8)
    r16 = tl.arange(0, 16)
    r32 = tl.arange(0, 32)
    freqs = tl.load(FREQS_ptr + r16)
    w1_g = tl.load(W1_G_ptr + r16[:, None] * 32 + r32[None, :])
    w1_v = tl.load(W1_V_ptr + r16[:, None] * 32 + r32[None, :])
    w2 = tl.load(W2_ptr + r32[:, None] * 16 + r16[None, :])

    acc_d0 = tl.zeros([BN], dtype=tl.float32)
    acc_dp = tl.zeros([BN], dtype=tl.float32)
    acc_s0 = tl.zeros([16], dtype=tl.float32)
    ang_c0 = tl.zeros([8], dtype=tl.float32)
    ang_c1 = tl.zeros([8], dtype=tl.float32)
    ang_c2 = tl.zeros([8], dtype=tl.float32)
    ang_c3 = tl.zeros([8], dtype=tl.float32)
    act_cnt = tl.full((), 0, dtype=tl.int32)

    sqrt3 = 1.7320508075688772
    half_sqrt3 = 0.8660254037844386
    lane = tl.arange(0, BN)

    for base in range(0, cnt, BN):
        p = base + lane
        m = p < cnt
        packed = tl.load(NBR_ptr + i64 * CAP + p, mask=m, other=0)
        j = packed >> 10
        sid = packed & 1023

        xj = tl.load(X_ptr + j * 3 + 0, mask=m, other=0.0)
        yj = tl.load(X_ptr + j * 3 + 1, mask=m, other=0.0)
        zj = tl.load(X_ptr + j * 3 + 2, mask=m, other=0.0)
        sx = tl.load(SHIFTS_ptr + sid * 3 + 0, mask=m, other=0.0)
        sy = tl.load(SHIFTS_ptr + sid * 3 + 1, mask=m, other=0.0)
        sz = tl.load(SHIFTS_ptr + sid * 3 + 2, mask=m, other=0.0)

        dx64 = (xj - xi) + sx
        dy64 = (yj - yi) + sy
        dz64 = (zj - zi) + sz
        r2_64 = dx64 * dx64 + dy64 * dy64 + dz64 * dz64
        valid = m & (r2_64 > 0.0) & (r2_64 <= 36.0)
        v_i32 = valid.to(tl.int32)
        n_val = tl.sum(v_i32, axis=0)

        if n_val > 0:
            pos = tl.cumsum(v_i32, axis=0) - 1 + act_cnt
            tl.store(ACT_NBR_ptr + i64 * CAP + pos, packed, mask=valid & (pos < CAP))
            act_cnt = act_cnt + n_val

            dx = dx64.to(tl.float32)
            dy = dy64.to(tl.float32)
            dz = dz64.to(tl.float32)
            r2 = dx * dx + dy * dy + dz * dz
            r = tl.sqrt(r2 + 1.0e-14)
            inv_r = 1.0 / r
            ux = dx * inv_r
            uy = dy * inv_r
            uz = dz * inv_r

            u = tl.minimum(tl.maximum((6.0 - r) * (1.0 / 6.0), 0.0), 1.0)
            xx = 1.0 - u
            u2 = u * u
            u4 = u2 * u2
            env = tl.where(valid, u4 * (1.0 + xx * (4.0 + xx * (10.0 + xx * (20.0 + xx * 35.0)))), 0.0)

            z = r[:, None] * freqs[None, :]
            small_z = tl.abs(z) < 0.25
            safe_z = tl.where(small_z, 1.0, z)
            z2 = z * z
            rbf_taylor = 1.0 + z2 * (-1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 * (-1.0 / 5040.0 + z2 * (1.0 / 362880.0))))
            rbf = freqs[None, :] * tl.where(small_z, rbf_taylor, tl.sin(safe_z) / safe_z)

            gate = tl.dot(rbf, w1_g, allow_tf32=False)
            val = tl.dot(rbf, w1_v, allow_tf32=False)
            hid = (gate * tl.sigmoid(gate)) * val
            rad = tl.dot(hid, w2, allow_tf32=False)

            tj = tl.load(ATYPE_ptr + j, mask=m, other=0)
            pair_id = ti * T_ACT + tj
            sc = tl.load(SCALE16_ptr + pair_id[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
            sh = tl.load(SHIFT16_ptr + pair_id[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
            amp = (rad * sc + sh) * env[:, None]

            e2 = env * env
            acc_d0 = acc_d0 + e2
            acc_dp = acc_dp + e2 * e2
            acc_s0 = acc_s0 + tl.sum(amp, axis=0)

            # Exact 8x4 angular moment accumulation (eliminates 8x wasted 16x16 tl.dot!)
            snorm = ux * ux + uy * uy + uz * uz
            b1 = ux
            b2 = uy
            b3 = uz
            b4 = sqrt3 * ux * uy
            b5 = sqrt3 * uy * uz
            b6 = 0.5 * (3.0 * uz * uz - snorm)
            b7 = sqrt3 * ux * uz
            b8 = half_sqrt3 * (ux * ux - uy * uy)

            h_mat8 = tl.where(r8[None, :] == 0, b1[:, None],
                     tl.where(r8[None, :] == 1, b2[:, None],
                     tl.where(r8[None, :] == 2, b3[:, None],
                     tl.where(r8[None, :] == 3, b4[:, None],
                     tl.where(r8[None, :] == 4, b5[:, None],
                     tl.where(r8[None, :] == 5, b6[:, None],
                     tl.where(r8[None, :] == 6, b7[:, None], b8[:, None])))))))
            amp_e = amp * env[:, None]
            ae0 = tl.sum(tl.where(r16[None, :] == 0, amp_e, 0.0), axis=1)
            ae1 = tl.sum(tl.where(r16[None, :] == 1, amp_e, 0.0), axis=1)
            ae2 = tl.sum(tl.where(r16[None, :] == 2, amp_e, 0.0), axis=1)
            ae3 = tl.sum(tl.where(r16[None, :] == 3, amp_e, 0.0), axis=1)
            ang_c0 = ang_c0 + tl.sum(h_mat8 * ae0[:, None], axis=0)
            ang_c1 = ang_c1 + tl.sum(h_mat8 * ae1[:, None], axis=0)
            ang_c2 = ang_c2 + tl.sum(h_mat8 * ae2[:, None], axis=0)
            ang_c3 = ang_c3 + tl.sum(h_mat8 * ae3[:, None], axis=0)

    tl.store(ACT_CNT_ptr + i, act_cnt)
    rs_base = RED_SCAL_ptr + i * 16
    tl.store(rs_base + 0, tl.sum(acc_d0, axis=0))
    tl.store(rs_base + 1, tl.sum(acc_dp, axis=0))
    tl.store(rs_base + 2 + r16, acc_s0, mask=r16 < 8)
    ra_base = RED_ANG_ptr + i * 32
    tl.store(ra_base + 0 + r8, ang_c0)
    tl.store(ra_base + 8 + r8, ang_c1)
    tl.store(ra_base + 16 + r8, ang_c2)
    tl.store(ra_base + 24 + r8, ang_c3)


def _readout_fwd_torch(
    red_scal: torch.Tensor,
    red_ang: torch.Tensor,
    a1: torch.Tensor,
    a2: torch.Tensor,
    wp2: torch.Tensor,
    mean_div0: float,
    mean_divp: float,
    desc62_out: torch.Tensor,
    n_atoms: int,
):
    """Zero-compile, zero-bmm, MUSAGraph-capturable exact FP32 DPA4C ReadoutFwd."""
    n = int(n_atoms)
    rs = red_scal[:n]
    ra = red_ang[:n].view(n, 4, 8)

    d0 = rs[:, 0]
    dp = rs[:, 1]
    div0 = torch.sqrt(d0 + 0.25)
    divp = torch.sqrt(dp + 0.25)
    inv_d0 = 1.0 / div0
    inv_dp = 1.0 / divp

    m0 = rs[:, 2:10] * inv_d0[:, None]
    desc62_out[:n, 0:8] = m0

    # l=1 -> m1[N, 3, 4], V = m1 @ A1 -> G1[10]
    m1 = (ra[:, :, 0:3] * inv_dp[:, None, None]).transpose(1, 2).contiguous()  # [N, 3, 4]
    V = torch.mm(m1.view(n * 3, 4), a1).view(n, 3, 4)
    v0, v1, v2, v3 = V[:, :, 0], V[:, :, 1], V[:, :, 2], V[:, :, 3]
    sqrt2 = 1.4142135623730951
    desc62_out[:n, 8] = (v0 * v0).sum(dim=1)
    desc62_out[:n, 9] = (v0 * v1).sum(dim=1) * sqrt2
    desc62_out[:n, 10] = (v0 * v2).sum(dim=1) * sqrt2
    desc62_out[:n, 11] = (v0 * v3).sum(dim=1) * sqrt2
    desc62_out[:n, 12] = (v1 * v1).sum(dim=1)
    desc62_out[:n, 13] = (v1 * v2).sum(dim=1) * sqrt2
    desc62_out[:n, 14] = (v1 * v3).sum(dim=1) * sqrt2
    desc62_out[:n, 15] = (v2 * v2).sum(dim=1)
    desc62_out[:n, 16] = (v2 * v3).sum(dim=1) * sqrt2
    desc62_out[:n, 17] = (v3 * v3).sum(dim=1)

    # l=2 -> m2[N, 5, 4], T = m2 @ A2 -> G2[10], PQ = T @ WP2
    m2 = (ra[:, :, 3:8] * inv_dp[:, None, None]).transpose(1, 2).contiguous()  # [N, 5, 4]
    T = torch.mm(m2.view(n * 5, 4), a2).view(n, 5, 4)
    t0, t1, t2, t3 = T[:, :, 0], T[:, :, 1], T[:, :, 2], T[:, :, 3]
    desc62_out[:n, 18] = (t0 * t0).sum(dim=1)
    desc62_out[:n, 19] = (t0 * t1).sum(dim=1) * sqrt2
    desc62_out[:n, 20] = (t0 * t2).sum(dim=1) * sqrt2
    desc62_out[:n, 21] = (t0 * t3).sum(dim=1) * sqrt2
    desc62_out[:n, 22] = (t1 * t1).sum(dim=1)
    desc62_out[:n, 23] = (t1 * t2).sum(dim=1) * sqrt2
    desc62_out[:n, 24] = (t1 * t3).sum(dim=1) * sqrt2
    desc62_out[:n, 25] = (t2 * t2).sum(dim=1)
    desc62_out[:n, 26] = (t2 * t3).sum(dim=1) * sqrt2
    desc62_out[:n, 27] = (t3 * t3).sum(dim=1)

    PQ = torch.mm(T.view(n * 5, 4), wp2).view(n, 5, 2)
    p0, p1, p2, p3, p4 = PQ[:, 0, 0], PQ[:, 1, 0], PQ[:, 2, 0], PQ[:, 3, 0], PQ[:, 4, 0]
    q0, q1, q2, q3, q4 = PQ[:, 0, 1], PQ[:, 1, 1], PQ[:, 2, 1], PQ[:, 3, 1], PQ[:, 4, 1]

    inv_s2 = 0.7071067811865475
    inv_s6 = 0.4082482904638631
    Q0_xy, Q0_yz, Q0_xz = p0 * inv_s2, p1 * inv_s2, p3 * inv_s2
    Q0_xx = -p2 * inv_s6 + p4 * inv_s2
    Q0_yy = -p2 * inv_s6 - p4 * inv_s2
    Q0_zz = 2.0 * p2 * inv_s6

    Q1_xy, Q1_yz, Q1_xz = q0 * inv_s2, q1 * inv_s2, q3 * inv_s2
    Q1_xx = -q2 * inv_s6 + q4 * inv_s2
    Q1_yy = -q2 * inv_s6 - q4 * inv_s2
    Q1_zz = 2.0 * q2 * inv_s6

    vx, vy, vz = V[:, 0, :], V[:, 1, :], V[:, 2, :]  # [N, 4]
    U0x = Q0_xx[:, None] * vx + Q0_xy[:, None] * vy + Q0_xz[:, None] * vz
    U0y = Q0_xy[:, None] * vx + Q0_yy[:, None] * vy + Q0_yz[:, None] * vz
    U0z = Q0_xz[:, None] * vx + Q0_yz[:, None] * vy + Q0_zz[:, None] * vz
    U1x = Q1_xx[:, None] * vx + Q1_xy[:, None] * vy + Q1_xz[:, None] * vz
    U1y = Q1_xy[:, None] * vx + Q1_yy[:, None] * vy + Q1_yz[:, None] * vz
    U1z = Q1_xz[:, None] * vx + Q1_yz[:, None] * vy + Q1_zz[:, None] * vz

    c112 = -0.4472135954999579
    c112_s2 = -0.6324555320336759
    idx = 28
    for a in range(4):
        va_x, va_y, va_z = vx[:, a], vy[:, a], vz[:, a]
        for b in range(a, 4):
            sc = c112 if a == b else c112_s2
            desc62_out[:n, idx] = (va_x * U0x[:, b] + va_y * U0y[:, b] + va_z * U0z[:, b]) * sc
            desc62_out[:n, idx + 1] = (va_x * U1x[:, b] + va_y * U1y[:, b] + va_z * U1z[:, b]) * sc
            idx += 2

    c1 = 0.23904572186687872
    c2 = 0.20701966780270625
    sqrt3 = 1.7320508075688772
    desc62_out[:n, 48] = c1 * (3.0 * (p0 * p0 + p4 * p4 - 0.5 * (p1 * p1 + p3 * p3)) * p2 - p2 * p2 * p2) + c2 * (3.0 * (p1 * p1 - p3 * p3) * p4 - 6.0 * p0 * p1 * p3)
    desc62_out[:n, 49] = (c1 * ((p0 * p0 + p4 * p4 - 0.5 * (p1 * p1 + p3 * p3)) * q2 + 2.0 * (p0 * q0 + p4 * q4 - 0.5 * (p1 * q1 + p3 * q3)) * p2 - p2 * p2 * q2)
                        + c2 * ((p1 * p1 - p3 * p3) * q4 + 2.0 * (p1 * q1 - p3 * q3) * p4 - 2.0 * (p0 * (p1 * q3 + p3 * q1) + q0 * p1 * p3))) * sqrt3
    desc62_out[:n, 50] = (c1 * ((q0 * q0 + q4 * q4 - 0.5 * (q1 * q1 + q3 * q3)) * p2 + 2.0 * (q0 * p0 + q4 * p4 - 0.5 * (q1 * p1 + q3 * p3)) * q2 - q2 * q2 * p2)
                        + c2 * ((q1 * q1 - q3 * q3) * p4 + 2.0 * (q1 * p1 - q3 * p3) * q4 - 2.0 * (q0 * (q1 * p3 + q3 * p1) + p0 * q1 * q3))) * sqrt3
    desc62_out[:n, 51] = c1 * (3.0 * (q0 * q0 + q4 * q4 - 0.5 * (q1 * q1 + q3 * q3)) * q2 - q2 * q2 * q2) + c2 * (3.0 * (q1 * q1 - q3 * q3) * q4 - 6.0 * q0 * q1 * q3)

    desc62_out[:n, 52:56] = U0x * U0x + U0y * U0y + U0z * U0z
    desc62_out[:n, 56:60] = U1x * U1x + U1y * U1y + U1z * U1z
    desc62_out[:n, 60] = div0 - mean_div0
    desc62_out[:n, 61] = divp - mean_divp

    return (
        inv_d0, inv_dp, m0, m1, m2, V, T,
        (p0, p1, p2, p3, p4), (q0, q1, q2, q3, q4),
        (Q0_xx, Q0_yy, Q0_zz, Q0_xy, Q0_yz, Q0_xz),
        (Q1_xx, Q1_yy, Q1_zz, Q1_xy, Q1_yz, Q1_xz),
        (U0x, U0y, U0z), (U1x, U1y, U1z),
    )


def _readout_bwd_torch(
    cache,
    g_desc62: torch.Tensor,
    a1_t: torch.Tensor,
    a2_t: torch.Tensor,
    wp2_t: torch.Tensor,
    g_scal_out: torch.Tensor,
    g_ang_t_out: torch.Tensor,
    n_atoms: int,
) -> None:
    """Zero-compile, zero-bmm, MUSAGraph-capturable exact FP32 DPA4C ReadoutBwd."""
    n = int(n_atoms)
    (
        inv_d0, inv_dp, m0, m1, m2, V, T,
        (p0, p1, p2, p3, p4), (q0, q1, q2, q3, q4),
        (Q0_xx, Q0_yy, Q0_zz, Q0_xy, Q0_yz, Q0_xz),
        (Q1_xx, Q1_yy, Q1_zz, Q1_xy, Q1_yz, Q1_xz),
        (U0x, U0y, U0z), (U1x, U1y, U1z),
    ) = cache
    gd = g_desc62[:n]

    # 1) Scalar moments & d0
    gm0 = gd[:, 0:8]
    g_scal_out[:n, 2:10] = gm0 * inv_d0[:, None]
    g_scal_out[:n, 10:16].zero_()
    g_d0_from_m0 = (gm0 * m0).sum(dim=1)
    g_scal_out[:n, 0] = (gd[:, 60] - g_d0_from_m0 * inv_d0) * (0.5 * inv_d0)

    sqrt2 = 1.4142135623730951
    sqrt3 = 1.7320508075688772
    inv_s2 = 0.7071067811865475
    inv_s6 = 0.4082482904638631
    c112 = -0.4472135954999579
    c112_s2 = -0.6324555320336759
    c1 = 0.23904572186687872
    c2 = 0.20701966780270625

    vx, vy, vz = V[:, 0, :], V[:, 1, :], V[:, 2, :]  # [N, 4]

    # B112 coefficients s0_ab, s1_ab (upper triangle)
    s0_00 = gd[:, 28] * c112;    s1_00 = gd[:, 29] * c112
    s0_01 = gd[:, 30] * c112_s2; s1_01 = gd[:, 31] * c112_s2
    s0_02 = gd[:, 32] * c112_s2; s1_02 = gd[:, 33] * c112_s2
    s0_03 = gd[:, 34] * c112_s2; s1_03 = gd[:, 35] * c112_s2
    s0_11 = gd[:, 36] * c112;    s1_11 = gd[:, 37] * c112
    s0_12 = gd[:, 38] * c112_s2; s1_12 = gd[:, 39] * c112_s2
    s0_13 = gd[:, 40] * c112_s2; s1_13 = gd[:, 41] * c112_s2
    s0_22 = gd[:, 42] * c112;    s1_22 = gd[:, 43] * c112
    s0_23 = gd[:, 44] * c112_s2; s1_23 = gd[:, 45] * c112_s2
    s0_33 = gd[:, 46] * c112;    s1_33 = gd[:, 47] * c112

    gq0 = 2.0 * gd[:, 52:56]  # [N, 4]
    gq1 = 2.0 * gd[:, 56:60]  # [N, 4]

    def _build_gu(s00, s01, s02, s03, s11, s12, s13, s22, s23, s33, gq, Ux, Uy, Uz):
        g0x = s00 * vx[:, 0] + gq[:, 0] * Ux[:, 0]
        g1x = s01 * vx[:, 0] + s11 * vx[:, 1] + gq[:, 1] * Ux[:, 1]
        g2x = s02 * vx[:, 0] + s12 * vx[:, 1] + s22 * vx[:, 2] + gq[:, 2] * Ux[:, 2]
        g3x = s03 * vx[:, 0] + s13 * vx[:, 1] + s23 * vx[:, 2] + s33 * vx[:, 3] + gq[:, 3] * Ux[:, 3]

        g0y = s00 * vy[:, 0] + gq[:, 0] * Uy[:, 0]
        g1y = s01 * vy[:, 0] + s11 * vy[:, 1] + gq[:, 1] * Uy[:, 1]
        g2y = s02 * vy[:, 0] + s12 * vy[:, 1] + s22 * vy[:, 2] + gq[:, 2] * Uy[:, 2]
        g3y = s03 * vy[:, 0] + s13 * vy[:, 1] + s23 * vy[:, 2] + s33 * vy[:, 3] + gq[:, 3] * Uy[:, 3]

        g0z = s00 * vz[:, 0] + gq[:, 0] * Uz[:, 0]
        g1z = s01 * vz[:, 0] + s11 * vz[:, 1] + gq[:, 1] * Uz[:, 1]
        g2z = s02 * vz[:, 0] + s12 * vz[:, 1] + s22 * vz[:, 2] + gq[:, 2] * Uz[:, 2]
        g3z = s03 * vz[:, 0] + s13 * vz[:, 1] + s23 * vz[:, 2] + s33 * vz[:, 3] + gq[:, 3] * Uz[:, 3]
        return (
            torch.stack((g0x, g1x, g2x, g3x), dim=1),
            torch.stack((g0y, g1y, g2y, g3y), dim=1),
            torch.stack((g0z, g1z, g2z, g3z), dim=1),
        )

    gU0x, gU0y, gU0z = _build_gu(s0_00, s0_01, s0_02, s0_03, s0_11, s0_12, s0_13, s0_22, s0_23, s0_33, gq0, U0x, U0y, U0z)
    gU1x, gU1y, gU1z = _build_gu(s1_00, s1_01, s1_02, s1_03, s1_11, s1_12, s1_13, s1_22, s1_23, s1_33, gq1, U1x, U1y, U1z)

    gg1_00 = 2.0 * gd[:, 8];  gg1_01 = sqrt2 * gd[:, 9];  gg1_02 = sqrt2 * gd[:, 10]; gg1_03 = sqrt2 * gd[:, 11]
    gg1_11 = 2.0 * gd[:, 12]; gg1_12 = sqrt2 * gd[:, 13]; gg1_13 = sqrt2 * gd[:, 14]
    gg1_22 = 2.0 * gd[:, 15]; gg1_23 = sqrt2 * gd[:, 16]; gg1_33 = 2.0 * gd[:, 17]

    def _build_gv_comp(v_c, u0_c, u1_c, q0_r0, q0_r1, q0_r2, q1_r0, q1_r1, q1_r2):
        t_q = (
            q0_r0[:, None] * gU0x + q0_r1[:, None] * gU0y + q0_r2[:, None] * gU0z
            + q1_r0[:, None] * gU1x + q1_r1[:, None] * gU1y + q1_r2[:, None] * gU1z
        )
        c0 = (gg1_00 * v_c[:, 0] + gg1_01 * v_c[:, 1] + gg1_02 * v_c[:, 2] + gg1_03 * v_c[:, 3]
            + s0_00 * u0_c[:, 0] + s0_01 * u0_c[:, 1] + s0_02 * u0_c[:, 2] + s0_03 * u0_c[:, 3]
            + s1_00 * u1_c[:, 0] + s1_01 * u1_c[:, 1] + s1_02 * u1_c[:, 2] + s1_03 * u1_c[:, 3] + t_q[:, 0])
        c1 = (gg1_01 * v_c[:, 0] + gg1_11 * v_c[:, 1] + gg1_12 * v_c[:, 2] + gg1_13 * v_c[:, 3]
            + s0_11 * u0_c[:, 1] + s0_12 * u0_c[:, 2] + s0_13 * u0_c[:, 3]
            + s1_11 * u1_c[:, 1] + s1_12 * u1_c[:, 2] + s1_13 * u1_c[:, 3] + t_q[:, 1])
        c2 = (gg1_02 * v_c[:, 0] + gg1_12 * v_c[:, 1] + gg1_22 * v_c[:, 2] + gg1_23 * v_c[:, 3]
            + s0_22 * u0_c[:, 2] + s0_23 * u0_c[:, 3]
            + s1_22 * u1_c[:, 2] + s1_23 * u1_c[:, 3] + t_q[:, 2])
        c3 = (gg1_03 * v_c[:, 0] + gg1_13 * v_c[:, 1] + gg1_23 * v_c[:, 2] + gg1_33 * v_c[:, 3]
            + s0_33 * u0_c[:, 3] + s1_33 * u1_c[:, 3] + t_q[:, 3])
        return torch.stack((c0, c1, c2, c3), dim=1)

    gVx = _build_gv_comp(vx, U0x, U1x, Q0_xx, Q0_xy, Q0_xz, Q1_xx, Q1_xy, Q1_xz)
    gVy = _build_gv_comp(vy, U0y, U1y, Q0_xy, Q0_yy, Q0_yz, Q1_xy, Q1_yy, Q1_yz)
    gVz = _build_gv_comp(vz, U0z, U1z, Q0_xz, Q0_yz, Q0_zz, Q1_xz, Q1_yz, Q1_zz)
    gV = torch.stack((gVx, gVy, gVz), dim=1)  # [N, 3, 4]
    gm1 = torch.mm(gV.view(n * 3, 4), a1_t).view(n, 3, 4)
    g_dp_from_m = (gm1 * m1).sum(dim=(1, 2))

    # gQ0, gQ1 from gU @ V^T
    gQ0_xx = (gU0x * vx).sum(dim=1); gQ0_yy = (gU0y * vy).sum(dim=1); gQ0_zz = (gU0z * vz).sum(dim=1)
    gQ0_xy = (gU0x * vy + gU0y * vx).sum(dim=1); gQ0_yz = (gU0y * vz + gU0z * vy).sum(dim=1); gQ0_xz = (gU0x * vz + gU0z * vx).sum(dim=1)

    gQ1_xx = (gU1x * vx).sum(dim=1); gQ1_yy = (gU1y * vy).sum(dim=1); gQ1_zz = (gU1z * vz).sum(dim=1)
    gQ1_xy = (gU1x * vy + gU1y * vx).sum(dim=1); gQ1_yz = (gU1y * vz + gU1z * vy).sum(dim=1); gQ1_xz = (gU1x * vz + gU1z * vx).sum(dim=1)

    gb0 = gd[:, 48]; gb1 = gd[:, 49] * sqrt3; gb2 = gd[:, 50] * sqrt3; gb3 = gd[:, 51]
    pp0 = 2.0 * (c1 * p0 * p2 - c2 * p1 * p3)
    pp1 = -c1 * p1 * p2 + 2.0 * c2 * (p1 * p4 - p0 * p3)
    pp2 = c1 * (p0 * p0 + p4 * p4 - 0.5 * (p1 * p1 + p3 * p3) - p2 * p2)
    pp3 = -c1 * p3 * p2 - 2.0 * c2 * (p3 * p4 + p0 * p1)
    pp4 = 2.0 * c1 * p4 * p2 + c2 * (p1 * p1 - p3 * p3)

    pq0 = c1 * (p0 * q2 + q0 * p2) - c2 * (p1 * q3 + p3 * q1)
    pq1 = -0.5 * c1 * (p1 * q2 + q1 * p2) + c2 * (p1 * q4 + q1 * p4 - p0 * q3 - q0 * p3)
    pq2 = c1 * (p0 * q0 + p4 * q4 - 0.5 * (p1 * q1 + p3 * q3) - p2 * q2)
    pq3 = -0.5 * c1 * (p3 * q2 + q3 * p2) + c2 * (-p3 * q4 - q3 * p4 - p0 * q1 - q0 * p1)
    pq4 = c1 * (p4 * q2 + q4 * p2) + c2 * (p1 * q1 - p3 * q3)

    qq0 = 2.0 * (c1 * q0 * q2 - c2 * q1 * q3)
    qq1 = -c1 * q1 * q2 + 2.0 * c2 * (q1 * q4 - q0 * q3)
    qq2 = c1 * (q0 * q0 + q4 * q4 - 0.5 * (q1 * q1 + q3 * q3) - q2 * q2)
    qq3 = -c1 * q3 * q2 - 2.0 * c2 * (q3 * q4 + q0 * q1)
    qq4 = 2.0 * c1 * q4 * q2 + c2 * (q1 * q1 - q3 * q3)

    gp = torch.stack((
        gQ0_xy * inv_s2 + 3.0 * gb0 * pp0 + 2.0 * gb1 * pq0 + gb2 * qq0,
        gQ0_yz * inv_s2 + 3.0 * gb0 * pp1 + 2.0 * gb1 * pq1 + gb2 * qq1,
        (-gQ0_xx - gQ0_yy + 2.0 * gQ0_zz) * inv_s6 + 3.0 * gb0 * pp2 + 2.0 * gb1 * pq2 + gb2 * qq2,
        gQ0_xz * inv_s2 + 3.0 * gb0 * pp3 + 2.0 * gb1 * pq3 + gb2 * qq3,
        (gQ0_xx - gQ0_yy) * inv_s2 + 3.0 * gb0 * pp4 + 2.0 * gb1 * pq4 + gb2 * qq4,
    ), dim=1)  # [N, 5]
    gq = torch.stack((
        gQ1_xy * inv_s2 + gb1 * pp0 + 2.0 * gb2 * pq0 + 3.0 * gb3 * qq0,
        gQ1_yz * inv_s2 + gb1 * pp1 + 2.0 * gb2 * pq1 + 3.0 * gb3 * qq1,
        (-gQ1_xx - gQ1_yy + 2.0 * gQ1_zz) * inv_s6 + gb1 * pp2 + 2.0 * gb2 * pq2 + 3.0 * gb3 * qq2,
        gQ1_xz * inv_s2 + gb1 * pp3 + 2.0 * gb2 * pq3 + 3.0 * gb3 * qq3,
        (gQ1_xx - gQ1_yy) * inv_s2 + gb1 * pp4 + 2.0 * gb2 * pq4 + 3.0 * gb3 * qq4,
    ), dim=1)  # [N, 5]

    gg2_00 = 2.0 * gd[:, 18]; gg2_01 = sqrt2 * gd[:, 19]; gg2_02 = sqrt2 * gd[:, 20]; gg2_03 = sqrt2 * gd[:, 21]
    gg2_11 = 2.0 * gd[:, 22]; gg2_12 = sqrt2 * gd[:, 23]; gg2_13 = sqrt2 * gd[:, 24]
    gg2_22 = 2.0 * gd[:, 25]; gg2_23 = sqrt2 * gd[:, 26]; gg2_33 = 2.0 * gd[:, 27]

    T0, T1, T2, T3 = T[:, :, 0], T[:, :, 1], T[:, :, 2], T[:, :, 3]  # [N, 5]
    gPQ = torch.stack((gp, gq), dim=2)  # [N, 5, 2]
    gT_pq = torch.mm(gPQ.view(n * 5, 2), wp2_t).view(n, 5, 4)
    gT0 = gg2_00[:, None] * T0 + gg2_01[:, None] * T1 + gg2_02[:, None] * T2 + gg2_03[:, None] * T3
    gT1 = gg2_01[:, None] * T0 + gg2_11[:, None] * T1 + gg2_12[:, None] * T2 + gg2_13[:, None] * T3
    gT2 = gg2_02[:, None] * T0 + gg2_12[:, None] * T1 + gg2_22[:, None] * T2 + gg2_23[:, None] * T3
    gT3 = gg2_03[:, None] * T0 + gg2_13[:, None] * T1 + gg2_23[:, None] * T2 + gg2_33[:, None] * T3
    gT = torch.stack((gT0, gT1, gT2, gT3), dim=2) + gT_pq  # [N, 5, 4]
    gm2 = torch.mm(gT.view(n * 5, 4), a2_t).view(n, 5, 4)
    g_dp_from_m = g_dp_from_m + (gm2 * m2).sum(dim=(1, 2))

    # Write transposed G_ANG_T[N, 4, 8] and g_dp
    ga = g_ang_t_out[:n].view(n, 4, 8)
    ga[:, :, 0:3] = gm1.transpose(1, 2) * inv_dp[:, None, None]
    ga[:, :, 3:8] = gm2.transpose(1, 2) * inv_dp[:, None, None]
    g_scal_out[:n, 1] = (gd[:, 61] - g_dp_from_m * inv_dp) * (0.5 * inv_dp)


@triton.jit
def _cand_a_fit_act0_kernel(
    Z_ptr,           # [N, 96] float32 (input from mm)
    ATYPE_ptr,       # [N] int32
    B0_TYPE_ptr,     # [T_ACT, 96] float32
    H0_ptr,          # [N, 96] float32 OUTPUT
    DS0_ptr,         # [N, 96] float32 OUTPUT
    N,
    BM: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    m = rows < N
    c32 = tl.arange(0, 32)
    ti = tl.load(ATYPE_ptr + rows, mask=m, other=0)
    m2d = m[:, None]
    for grp in tl.static_range(3):
        off = rows[:, None] * 96 + grp * 32 + c32[None, :]
        b = tl.load(B0_TYPE_ptr + ti[:, None] * 96 + grp * 32 + c32[None, :], mask=m2d, other=0.0)
        z = tl.load(Z_ptr + off, mask=m2d, other=0.0) + b
        s = tl.sigmoid(z)
        tl.store(H0_ptr + off, z * s, mask=m2d)
        tl.store(DS0_ptr + off, s * (1.0 + z * (1.0 - s)), mask=m2d)


@triton.jit
def _cand_a_fit_act_res_kernel(
    Z_ptr,           # [N, 96] float32 (input from mm)
    H_PREV_ptr,      # [N, 96] float32
    B_ptr,           # [96] float32
    H_OUT_ptr,       # [N, 96] float32 OUTPUT
    DS_OUT_ptr,      # [N, 96] float32 OUTPUT
    N,
    BM: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    m = rows < N
    c32 = tl.arange(0, 32)
    m2d = m[:, None]
    for grp in tl.static_range(3):
        off = rows[:, None] * 96 + grp * 32 + c32[None, :]
        b = tl.load(B_ptr + grp * 32 + c32)
        z = tl.load(Z_ptr + off, mask=m2d, other=0.0) + b[None, :]
        hp = tl.load(H_PREV_ptr + off, mask=m2d, other=0.0)
        s = tl.sigmoid(z)
        tl.store(H_OUT_ptr + off, z * s + hp, mask=m2d)
        tl.store(DS_OUT_ptr + off, s * (1.0 + z * (1.0 - s)), mask=m2d)


@triton.jit
def _cand_a_fit_l2_l3_bwd2_kernel(
    Z2_ptr,          # [N, 96] float32
    H1_ptr,          # [N, 96] float32
    FB2_ptr,         # [96] float32
    FW3_ptr,         # [96] float32
    FB3_val,         # scalar float32
    ATYPE_ptr,       # [N] int32
    OUT_BIAS_ptr,    # [T_ACT] float64
    GZ2_ptr,         # [N, 96] float32 OUTPUT
    ATOM_E_ptr,      # [N] float64 OUTPUT
    N,
    BM: tl.constexpr,
    COMPUTE_ENERGY: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    m = rows < N
    c32 = tl.arange(0, 32)
    m2d = m[:, None]
    y_acc = tl.zeros([BM], dtype=tl.float32)
    for grp in tl.static_range(3):
        off = rows[:, None] * 96 + grp * 32 + c32[None, :]
        b2 = tl.load(FB2_ptr + grp * 32 + c32)
        w3 = tl.load(FW3_ptr + grp * 32 + c32)
        z2 = tl.load(Z2_ptr + off, mask=m2d, other=0.0) + b2[None, :]
        s2 = tl.sigmoid(z2)
        if COMPUTE_ENERGY:
            h1 = tl.load(H1_ptr + off, mask=m2d, other=0.0)
            y_acc = y_acc + tl.sum((z2 * s2 + h1) * w3[None, :], axis=1)
        gz2 = w3[None, :] * (s2 * (1.0 + z2 * (1.0 - s2)))
        tl.store(GZ2_ptr + off, gz2, mask=m2d)
    if COMPUTE_ENERGY:
        ti = tl.load(ATYPE_ptr + rows, mask=m, other=0)
        ob = tl.load(OUT_BIAS_ptr + ti, mask=m, other=0.0)
        tl.store(ATOM_E_ptr + rows, (y_acc + FB3_val).to(tl.float64) + ob, mask=m)


@triton.jit
def _cand_a_fit_bwd_res_kernel(
    TMP_ptr,         # [N, 96] float32 (gz2 @ FW2^T)
    FW3_ptr,         # [96] float32
    DS1_ptr,         # [N, 96] float32
    GH1_ptr,         # [N, 96] float32 OUTPUT
    GZ1_ptr,         # [N, 96] float32 OUTPUT
    N,
    BM: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    m = rows < N
    c32 = tl.arange(0, 32)
    m2d = m[:, None]
    for grp in tl.static_range(3):
        off = rows[:, None] * 96 + grp * 32 + c32[None, :]
        w3 = tl.load(FW3_ptr + grp * 32 + c32)
        gh1 = tl.load(TMP_ptr + off, mask=m2d, other=0.0) + w3[None, :]
        ds1 = tl.load(DS1_ptr + off, mask=m2d, other=0.0)
        tl.store(GH1_ptr + off, gh1, mask=m2d)
        tl.store(GZ1_ptr + off, gh1 * ds1, mask=m2d)


@triton.jit
def _cand_a_fit_bwd0_kernel(
    TMP_ptr,         # [N, 96] float32 (gz1 @ FW1^T)
    GH1_ptr,         # [N, 96] float32
    DS0_ptr,         # [N, 96] float32
    GZ0_ptr,         # [N, 96] float32 OUTPUT
    N,
    BM: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    m = rows < N
    c32 = tl.arange(0, 32)
    m2d = m[:, None]
    for grp in tl.static_range(3):
        off = rows[:, None] * 96 + grp * 32 + c32[None, :]
        gh0 = tl.load(TMP_ptr + off, mask=m2d, other=0.0) + tl.load(GH1_ptr + off, mask=m2d, other=0.0)
        ds0 = tl.load(DS0_ptr + off, mask=m2d, other=0.0)
        tl.store(GZ0_ptr + off, gh0 * ds0, mask=m2d)


# ==============================================================================
# Shared Final Kernel: Dual-Direction Active-Edge Backward + FP64 Force & Virial
# ==============================================================================

@triton.jit
def _cand_a_edge_bwd_kernel(
    X_ptr,         # [N, 3] float64
    ATYPE_ptr,     # [N] int32
    ACT_NBR_ptr,   # [N, CAP] int32 (compacted r <= 6.0 from forward kernel!)
    ACT_CNT_ptr,   # [N] int32
    SHIFTS_ptr,    # [NS, 3] float64
    FREQS_ptr,     # [16] float32
    W1_G_ptr,      # [16, 32] float32
    W1_V_ptr,      # [16, 32] float32
    W2_ptr,        # [32, 16] float32
    SCALE16_ptr,   # [T_ACT*T_ACT, 16] float32
    SHIFT16_ptr,   # [T_ACT*T_ACT, 16] float32
    G_SCAL_ptr,    # [N, 16] float32 ([g_d0, g_dp, g_s0[0..7], 0..0])
    G_ANG_T_ptr,   # [N, 32] float32 ([4 channels x 8 harmonics])
    FORCE_ptr,     # [N, 3] float64 OUTPUT
    VIR_SOA_ptr,   # [9, N] float64 OUTPUT (SoA per-atom virial, reduced in FP64)
    N,
    T_ACT,
    CAP,
    BN: tl.constexpr,
    COMPUTE_VIRIAL: tl.constexpr,
):
    i = tl.program_id(0)
    if i >= N:
        return
    i64 = i.to(tl.int64)

    xi = tl.load(X_ptr + i * 3 + 0)
    yi = tl.load(X_ptr + i * 3 + 1)
    zi = tl.load(X_ptr + i * 3 + 2)
    ti = tl.load(ATYPE_ptr + i)
    cnt = tl.minimum(tl.load(ACT_CNT_ptr + i), CAP)

    r8 = tl.arange(0, 8)
    r16 = tl.arange(0, 16)
    r32 = tl.arange(0, 32)
    freqs = tl.load(FREQS_ptr + r16)
    w1_g = tl.load(W1_G_ptr + r16[:, None] * 32 + r32[None, :])
    w1_v = tl.load(W1_V_ptr + r16[:, None] * 32 + r32[None, :])
    w2 = tl.load(W2_ptr + r32[:, None] * 16 + r16[None, :])

    # Preload atom i's g_scal and g_ang_T (4 x [8]) ONCE into registers
    gis = G_SCAL_ptr + i * 16
    gi_d0 = tl.load(gis + 0)
    gi_dp = tl.load(gis + 1)
    gi_s0 = tl.load(gis + 2 + r16, mask=r16 < 8, other=0.0)

    gia = G_ANG_T_ptr + i * 32
    gi_c0 = tl.load(gia + 0 + r8)
    gi_c1 = tl.load(gia + 8 + r8)
    gi_c2 = tl.load(gia + 16 + r8)
    gi_c3 = tl.load(gia + 24 + r8)

    sgn8 = tl.where(r8 < 3, -1.0, 1.0)

    # Explicit FP64 [BN] vector accumulators (zero loop-carried dtype bugs + single final sum!)
    fx_vec = tl.zeros([BN], dtype=tl.float64)
    fy_vec = tl.zeros([BN], dtype=tl.float64)
    fz_vec = tl.zeros([BN], dtype=tl.float64)
    w00_v = tl.zeros([BN], dtype=tl.float64)
    w01_v = tl.zeros([BN], dtype=tl.float64)
    w02_v = tl.zeros([BN], dtype=tl.float64)
    w10_v = tl.zeros([BN], dtype=tl.float64)
    w11_v = tl.zeros([BN], dtype=tl.float64)
    w12_v = tl.zeros([BN], dtype=tl.float64)
    w20_v = tl.zeros([BN], dtype=tl.float64)
    w21_v = tl.zeros([BN], dtype=tl.float64)
    w22_v = tl.zeros([BN], dtype=tl.float64)

    sqrt3 = 1.7320508075688772
    half_sqrt3 = 0.8660254037844386
    lane = tl.arange(0, BN)

    for base in range(0, cnt, BN):
        p = base + lane
        m = p < cnt
        packed = tl.load(ACT_NBR_ptr + i64 * CAP + p, mask=m, other=0)
        j = packed >> 10
        sid = packed & 1023

        xj = tl.load(X_ptr + j * 3 + 0, mask=m, other=0.0)
        yj = tl.load(X_ptr + j * 3 + 1, mask=m, other=0.0)
        zj = tl.load(X_ptr + j * 3 + 2, mask=m, other=0.0)
        sx = tl.load(SHIFTS_ptr + sid * 3 + 0, mask=m, other=0.0)
        sy = tl.load(SHIFTS_ptr + sid * 3 + 1, mask=m, other=0.0)
        sz = tl.load(SHIFTS_ptr + sid * 3 + 2, mask=m, other=0.0)

        dx64 = (xj - xi) + sx
        dy64 = (yj - yi) + sy
        dz64 = (zj - zi) + sz
        r2_64 = dx64 * dx64 + dy64 * dy64 + dz64 * dz64
        valid = m & (r2_64 > 0.0) & (r2_64 <= 36.0)

        dx = dx64.to(tl.float32)
        dy = dy64.to(tl.float32)
        dz = dz64.to(tl.float32)
        r2 = dx * dx + dy * dy + dz * dz
        r = tl.sqrt(r2 + 1.0e-14)
        inv_r = 1.0 / r
        ux = dx * inv_r
        uy = dy * inv_r
        uz = dz * inv_r

        # C3 cutoff envelope & exact derivative d(env)/dr = (-280/6) * u^3 * x^4
        u = tl.minimum(tl.maximum((6.0 - r) * (1.0 / 6.0), 0.0), 1.0)
        xx = 1.0 - u
        u2 = u * u
        u3 = u2 * u
        u4 = u2 * u2
        xx2 = xx * xx
        xx4 = xx2 * xx2
        env = tl.where(valid, u4 * (1.0 + xx * (4.0 + xx * (10.0 + xx * (20.0 + xx * 35.0)))), 0.0)
        denv_dr = tl.where(valid & (r < 6.0), (-280.0 / 6.0) * u3 * xx4, 0.0)

        # Bessel basis & derivative (matched 5/4-term Taylor for |z| < 0.25 avoids FP32 cancellation)
        z = r[:, None] * freqs[None, :]
        small_z = tl.abs(z) < 0.25
        safe_z = tl.where(small_z, 1.0, z)
        sin_z = tl.sin(safe_z)
        cos_z = tl.cos(safe_z)
        inv_sz = 1.0 / safe_z
        z2 = z * z
        rbf_taylor = 1.0 + z2 * (-1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 * (-1.0 / 5040.0 + z2 * (1.0 / 362880.0))))
        drbf_taylor = z * (-1.0 / 3.0 + z2 * (1.0 / 30.0 + z2 * (-1.0 / 840.0 + z2 * (1.0 / 45360.0))))
        rbf = freqs[None, :] * tl.where(small_z, rbf_taylor, sin_z * inv_sz)
        drbf_dr = (freqs[None, :] * freqs[None, :]) * tl.where(
            small_z,
            drbf_taylor,
            (safe_z * cos_z - sin_z) * (inv_sz * inv_sz),
        )

        # Shared radial SwiGLU MLP forward
        gate = tl.dot(rbf, w1_g, allow_tf32=False)
        val = tl.dot(rbf, w1_v, allow_tf32=False)
        sig_g = tl.sigmoid(gate)
        silu_g = gate * sig_g
        hid = silu_g * val
        rad = tl.dot(hid, w2, allow_tf32=False)  # [BN, 16], cols 0..7 valid

        # Extract shared rad_0..3 ONCE for both directions
        rad_0 = tl.sum(tl.where(r16[None, :] == 0, rad, 0.0), axis=1)
        rad_1 = tl.sum(tl.where(r16[None, :] == 1, rad, 0.0), axis=1)
        rad_2 = tl.sum(tl.where(r16[None, :] == 2, rad, 0.0), axis=1)
        rad_3 = tl.sum(tl.where(r16[None, :] == 3, rad, 0.0), axis=1)

        # Harmonics B1..B8 in exact [BN, 8] (no padding!)
        snorm = ux * ux + uy * uy + uz * uz
        b1 = ux; b2 = uy; b3 = uz
        b4 = sqrt3 * ux * uy
        b5 = sqrt3 * uy * uz
        b6 = 0.5 * (3.0 * uz * uz - snorm)
        b7 = sqrt3 * ux * uz
        b8 = half_sqrt3 * (ux * ux - uy * uy)

        h_mat8 = tl.where(r8[None, :] == 0, b1[:, None],
                 tl.where(r8[None, :] == 1, b2[:, None],
                 tl.where(r8[None, :] == 2, b3[:, None],
                 tl.where(r8[None, :] == 3, b4[:, None],
                 tl.where(r8[None, :] == 4, b5[:, None],
                 tl.where(r8[None, :] == 5, b6[:, None],
                 tl.where(r8[None, :] == 6, b7[:, None], b8[:, None])))))))
        h_sgn8 = h_mat8 * sgn8[None, :]

        tj = tl.load(ATYPE_ptr + j, mask=m, other=0)

        # === Direction 1 (j -> i, center i, vec = xj + s - xi) ===
        pid_ij = ti * T_ACT + tj
        sc_ij = tl.load(SCALE16_ptr + pid_ij[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
        sh_ij = tl.load(SHIFT16_ptr + pid_ij[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
        raw1 = rad * sc_ij + sh_ij

        sc1_0 = tl.load(SCALE16_ptr + pid_ij * 16 + 0, mask=m, other=0.0); sh1_0 = tl.load(SHIFT16_ptr + pid_ij * 16 + 0, mask=m, other=0.0)
        sc1_1 = tl.load(SCALE16_ptr + pid_ij * 16 + 1, mask=m, other=0.0); sh1_1 = tl.load(SHIFT16_ptr + pid_ij * 16 + 1, mask=m, other=0.0)
        sc1_2 = tl.load(SCALE16_ptr + pid_ij * 16 + 2, mask=m, other=0.0); sh1_2 = tl.load(SHIFT16_ptr + pid_ij * 16 + 2, mask=m, other=0.0)
        sc1_3 = tl.load(SCALE16_ptr + pid_ij * 16 + 3, mask=m, other=0.0); sh1_3 = tl.load(SHIFT16_ptr + pid_ij * 16 + 3, mask=m, other=0.0)
        amp1_0 = (rad_0 * sc1_0 + sh1_0) * env
        amp1_1 = (rad_1 * sc1_1 + sh1_1) * env
        amp1_2 = (rad_2 * sc1_2 + sh1_2) * env
        amp1_3 = (rad_3 * sc1_3 + sh1_3) * env

        h_gi_0 = tl.sum(h_mat8 * gi_c0[None, :], axis=1)
        h_gi_1 = tl.sum(h_mat8 * gi_c1[None, :], axis=1)
        h_gi_2 = tl.sum(h_mat8 * gi_c2[None, :], axis=1)
        h_gi_3 = tl.sum(h_mat8 * gi_c3[None, :], axis=1)

        h_gi_16 = tl.where(r16[None, :] == 0, h_gi_0[:, None],
                  tl.where(r16[None, :] == 1, h_gi_1[:, None],
                  tl.where(r16[None, :] == 2, h_gi_2[:, None],
                  tl.where(r16[None, :] == 3, h_gi_3[:, None], 0.0))))
        g_amp1 = gi_s0[None, :] + env[:, None] * h_gi_16
        dot_ang1 = amp1_0 * h_gi_0 + amp1_1 * h_gi_1 + amp1_2 * h_gi_2 + amp1_3 * h_gi_3
        g_env1 = (2.0 * env * gi_d0 + 4.0 * env * env * env * gi_dp
                + tl.sum(g_amp1 * raw1, axis=1) + dot_ang1)
        g_rad1 = g_amp1 * env[:, None] * sc_ij

        gb1_8 = env[:, None] * (
            amp1_0[:, None] * gi_c0[None, :]
            + amp1_1[:, None] * gi_c1[None, :]
            + amp1_2[:, None] * gi_c2[None, :]
            + amp1_3[:, None] * gi_c3[None, :]
        )

        # === Direction 2 (i -> j, center j, vec' = -vec) ===
        pid_ji = tj * T_ACT + ti
        sc_ji = tl.load(SCALE16_ptr + pid_ji[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
        sh_ji = tl.load(SHIFT16_ptr + pid_ji[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
        raw2 = rad * sc_ji + sh_ji

        sc2_0 = tl.load(SCALE16_ptr + pid_ji * 16 + 0, mask=m, other=0.0); sh2_0 = tl.load(SHIFT16_ptr + pid_ji * 16 + 0, mask=m, other=0.0)
        sc2_1 = tl.load(SCALE16_ptr + pid_ji * 16 + 1, mask=m, other=0.0); sh2_1 = tl.load(SHIFT16_ptr + pid_ji * 16 + 1, mask=m, other=0.0)
        sc2_2 = tl.load(SCALE16_ptr + pid_ji * 16 + 2, mask=m, other=0.0); sh2_2 = tl.load(SHIFT16_ptr + pid_ji * 16 + 2, mask=m, other=0.0)
        sc2_3 = tl.load(SCALE16_ptr + pid_ji * 16 + 3, mask=m, other=0.0); sh2_3 = tl.load(SHIFT16_ptr + pid_ji * 16 + 3, mask=m, other=0.0)
        amp2_0 = (rad_0 * sc2_0 + sh2_0) * env
        amp2_1 = (rad_1 * sc2_1 + sh2_1) * env
        amp2_2 = (rad_2 * sc2_2 + sh2_2) * env
        amp2_3 = (rad_3 * sc2_3 + sh2_3) * env

        gjs = G_SCAL_ptr + j * 16
        gj_d0 = tl.load(gjs + 0, mask=m, other=0.0)
        gj_dp = tl.load(gjs + 1, mask=m, other=0.0)
        gj_s0 = tl.load(gjs[:, None] + 2 + r16[None, :], mask=m[:, None] & (r16[None, :] < 8), other=0.0)

        gja = G_ANG_T_ptr + j * 32
        gj_c0 = tl.load(gja[:, None] + 0 + r8[None, :], mask=m[:, None], other=0.0)
        gj_c1 = tl.load(gja[:, None] + 8 + r8[None, :], mask=m[:, None], other=0.0)
        gj_c2 = tl.load(gja[:, None] + 16 + r8[None, :], mask=m[:, None], other=0.0)
        gj_c3 = tl.load(gja[:, None] + 24 + r8[None, :], mask=m[:, None], other=0.0)

        h_gj_0 = tl.sum(h_sgn8 * gj_c0, axis=1)
        h_gj_1 = tl.sum(h_sgn8 * gj_c1, axis=1)
        h_gj_2 = tl.sum(h_sgn8 * gj_c2, axis=1)
        h_gj_3 = tl.sum(h_sgn8 * gj_c3, axis=1)

        h_gj_16 = tl.where(r16[None, :] == 0, h_gj_0[:, None],
                  tl.where(r16[None, :] == 1, h_gj_1[:, None],
                  tl.where(r16[None, :] == 2, h_gj_2[:, None],
                  tl.where(r16[None, :] == 3, h_gj_3[:, None], 0.0))))
        g_amp2 = gj_s0 + env[:, None] * h_gj_16
        dot_ang2 = amp2_0 * h_gj_0 + amp2_1 * h_gj_1 + amp2_2 * h_gj_2 + amp2_3 * h_gj_3
        g_env2 = (2.0 * env * gj_d0 + 4.0 * env * env * env * gj_dp
                + tl.sum(g_amp2 * raw2, axis=1) + dot_ang2)
        g_rad2 = g_amp2 * env[:, None] * sc_ji

        gb2_8 = env[:, None] * (
            amp2_0[:, None] * gj_c0
            + amp2_1[:, None] * gj_c1
            + amp2_2[:, None] * gj_c2
            + amp2_3[:, None] * gj_c3
        )

        # === Combined Radial Backward ONCE for both directions ===
        g_rad_comb = g_rad1 + g_rad2
        g_hid = tl.dot(g_rad_comb, tl.trans(w2), allow_tf32=False)
        g_val = g_hid * silu_g
        g_gate = g_hid * val * (sig_g * (1.0 + gate * (1.0 - sig_g)))
        g_rbf = tl.dot(g_gate, tl.trans(w1_g), allow_tf32=False) + tl.dot(g_val, tl.trans(w1_v), allow_tf32=False)
        g_r_comb = (g_env1 + g_env2) * denv_dr + tl.sum(g_rbf * drbf_dr, axis=1)

        # === Combined Angular Backward (exact 3 dots over [BN, 8]) ===
        cb8 = gb1_8 + sgn8[None, :] * gb2_8
        ones_bn = tl.full([BN, 1], 1.0, dtype=tl.float32)
        zeros_bn = tl.full([BN, 1], 0.0, dtype=tl.float32)
        dB_dux = tl.where(r8[None, :] == 0, ones_bn,
                 tl.where(r8[None, :] == 3, sqrt3 * uy[:, None],
                 tl.where(r8[None, :] == 5, -ux[:, None],
                 tl.where(r8[None, :] == 6, sqrt3 * uz[:, None],
                 tl.where(r8[None, :] == 7, sqrt3 * ux[:, None], zeros_bn)))))
        dB_duy = tl.where(r8[None, :] == 1, ones_bn,
                 tl.where(r8[None, :] == 3, sqrt3 * ux[:, None],
                 tl.where(r8[None, :] == 4, sqrt3 * uz[:, None],
                 tl.where(r8[None, :] == 5, -uy[:, None],
                 tl.where(r8[None, :] == 7, -sqrt3 * uy[:, None], zeros_bn)))))
        dB_duz = tl.where(r8[None, :] == 2, ones_bn,
                 tl.where(r8[None, :] == 4, sqrt3 * uy[:, None],
                 tl.where(r8[None, :] == 5, 2.0 * uz[:, None],
                 tl.where(r8[None, :] == 6, sqrt3 * ux[:, None], zeros_bn))))

        gux = tl.sum(cb8 * dB_dux, axis=1)
        guy = tl.sum(cb8 * dB_duy, axis=1)
        guz = tl.sum(cb8 * dB_duz, axis=1)

        g_dot_u = gux * ux + guy * uy + guz * uz
        fx_e = tl.where(valid, g_r_comb * ux + (gux - g_dot_u * ux) * inv_r, 0.0)
        fy_e = tl.where(valid, g_r_comb * uy + (guy - g_dot_u * uy) * inv_r, 0.0)
        fz_e = tl.where(valid, g_r_comb * uz + (guz - g_dot_u * uz) * inv_r, 0.0)

        fx64 = fx_e.to(tl.float64)
        fy64 = fy_e.to(tl.float64)
        fz64 = fz_e.to(tl.float64)
        fx_vec = fx_vec + fx64
        fy_vec = fy_vec + fy64
        fz_vec = fz_vec + fz64

        if COMPUTE_VIRIAL:
            w00_v = w00_v + dx64 * fx64
            w01_v = w01_v + dx64 * fy64
            w02_v = w02_v + dx64 * fz64
            w10_v = w10_v + dy64 * fx64
            w11_v = w11_v + dy64 * fy64
            w12_v = w12_v + dy64 * fz64
            w20_v = w20_v + dz64 * fx64
            w21_v = w21_v + dz64 * fy64
            w22_v = w22_v + dz64 * fz64

    tl.store(FORCE_ptr + i * 3 + 0, tl.sum(fx_vec, axis=0))
    tl.store(FORCE_ptr + i * 3 + 1, tl.sum(fy_vec, axis=0))
    tl.store(FORCE_ptr + i * 3 + 2, tl.sum(fz_vec, axis=0))

    if COMPUTE_VIRIAL:
        tl.store(VIR_SOA_ptr + 0 * N + i, -0.5 * tl.sum(w00_v, axis=0))
        tl.store(VIR_SOA_ptr + 1 * N + i, -0.5 * tl.sum(w01_v, axis=0))
        tl.store(VIR_SOA_ptr + 2 * N + i, -0.5 * tl.sum(w02_v, axis=0))
        tl.store(VIR_SOA_ptr + 3 * N + i, -0.5 * tl.sum(w10_v, axis=0))
        tl.store(VIR_SOA_ptr + 4 * N + i, -0.5 * tl.sum(w11_v, axis=0))
        tl.store(VIR_SOA_ptr + 5 * N + i, -0.5 * tl.sum(w12_v, axis=0))
        tl.store(VIR_SOA_ptr + 6 * N + i, -0.5 * tl.sum(w20_v, axis=0))
        tl.store(VIR_SOA_ptr + 7 * N + i, -0.5 * tl.sum(w21_v, axis=0))
        tl.store(VIR_SOA_ptr + 8 * N + i, -0.5 * tl.sum(w22_v, axis=0))


@triton.jit
def _cand_a_edge_bwd_baoab_kernel(
    X_IN_ptr,          # [N, 3] float64 (READ-ONLY)
    X_OUT_ptr,         # [N, 3] float64 (WRITE-ONLY in step2_and_step1; unused in step2_final)
    X_REF_ptr,         # [N, 3] float64
    V_ptr,             # [N, 3] float64 (IN/OUT)
    FORCE_ptr,         # [N, 3] float64 (WRITE-ONLY if WRITE_FORCES)
    ATYPE_ptr,         # [N] int32
    ACT_NBR_ptr,       # [N, CAP] int32
    ACT_CNT_ptr,       # [N] int32
    SHIFTS_ptr,        # [NS, 3] float64
    FREQS_ptr,         # [16] float32
    W1_G_ptr,          # [16, 32] float32
    W1_V_ptr,          # [16, 32] float32
    W2_ptr,            # [32, 16] float32
    SCALE16_ptr,       # [T_ACT*T_ACT, 16] float32
    SHIFT16_ptr,       # [T_ACT*T_ACT, 16] float32
    G_SCAL_ptr,        # [N, 16] float32
    G_ANG_T_ptr,       # [N, 32] float32
    MASS_ptr,          # [N] float64
    INV_MASS_ptr,      # [N] float64
    SQRT_INV_MASS_ptr, # [N] float64
    PERM_ptr,          # [N] int64
    KE_ACCUM_ptr,      # [N] float64
    PARAMS_ptr,        # [7] float64
    SEED_I64_ptr,      # [2] int64
    RNG_STEP_ptr,      # [1] int32
    FLAG_ptr,          # [1] int32
    N,
    T_ACT,
    CAP,
    SUB_STEP,          # runtime int32
    ADVANCE_STEPS,     # runtime int32
    BN: tl.constexpr,
    IS_FINAL: tl.constexpr,
    ACCUM_KE: tl.constexpr,
    CHECK_DISP: tl.constexpr,
    WRITE_FORCES: tl.constexpr,
):
    """Fused EdgeBwd + FP64 BAOAB epilogue (ping-pong X_IN -> X_OUT eliminates all WAR races)."""
    i = tl.program_id(0)
    if i >= N:
        return
    i64 = i.to(tl.int64)

    xi = tl.load(X_IN_ptr + i64 * 3 + 0)
    yi = tl.load(X_IN_ptr + i64 * 3 + 1)
    zi = tl.load(X_IN_ptr + i64 * 3 + 2)
    ti = tl.load(ATYPE_ptr + i)
    cnt = tl.minimum(tl.load(ACT_CNT_ptr + i), CAP)

    r8 = tl.arange(0, 8)
    r16 = tl.arange(0, 16)
    r32 = tl.arange(0, 32)
    freqs = tl.load(FREQS_ptr + r16)
    w1_g = tl.load(W1_G_ptr + r16[:, None] * 32 + r32[None, :])
    w1_v = tl.load(W1_V_ptr + r16[:, None] * 32 + r32[None, :])
    w2 = tl.load(W2_ptr + r32[:, None] * 16 + r16[None, :])

    gis = G_SCAL_ptr + i64 * 16
    gi_d0 = tl.load(gis + 0)
    gi_dp = tl.load(gis + 1)
    gi_s0 = tl.load(gis + 2 + r16, mask=r16 < 8, other=0.0)

    gia = G_ANG_T_ptr + i64 * 32
    gi_c0 = tl.load(gia + 0 + r8)
    gi_c1 = tl.load(gia + 8 + r8)
    gi_c2 = tl.load(gia + 16 + r8)
    gi_c3 = tl.load(gia + 24 + r8)

    sgn8 = tl.where(r8 < 3, -1.0, 1.0)
    fx_vec = tl.zeros([BN], dtype=tl.float64)
    fy_vec = tl.zeros([BN], dtype=tl.float64)
    fz_vec = tl.zeros([BN], dtype=tl.float64)

    sqrt3 = 1.7320508075688772
    half_sqrt3 = 0.8660254037844386
    lane = tl.arange(0, BN)

    for base in range(0, cnt, BN):
        p = base + lane
        m = p < cnt
        packed = tl.load(ACT_NBR_ptr + i64 * CAP + p, mask=m, other=0)
        j = packed >> 10
        sid = packed & 1023

        xj = tl.load(X_IN_ptr + j * 3 + 0, mask=m, other=0.0)
        yj = tl.load(X_IN_ptr + j * 3 + 1, mask=m, other=0.0)
        zj = tl.load(X_IN_ptr + j * 3 + 2, mask=m, other=0.0)
        sx = tl.load(SHIFTS_ptr + sid * 3 + 0, mask=m, other=0.0)
        sy = tl.load(SHIFTS_ptr + sid * 3 + 1, mask=m, other=0.0)
        sz = tl.load(SHIFTS_ptr + sid * 3 + 2, mask=m, other=0.0)

        dx64 = (xj - xi) + sx
        dy64 = (yj - yi) + sy
        dz64 = (zj - zi) + sz
        r2_64 = dx64 * dx64 + dy64 * dy64 + dz64 * dz64
        valid = m & (r2_64 > 0.0) & (r2_64 <= 36.0)

        dx = dx64.to(tl.float32)
        dy = dy64.to(tl.float32)
        dz = dz64.to(tl.float32)
        r2 = dx * dx + dy * dy + dz * dz
        r = tl.sqrt(r2 + 1.0e-14)
        inv_r = 1.0 / r
        ux = dx * inv_r
        uy = dy * inv_r
        uz = dz * inv_r

        u = tl.minimum(tl.maximum((6.0 - r) * (1.0 / 6.0), 0.0), 1.0)
        xx = 1.0 - u
        u2 = u * u
        u3 = u2 * u
        u4 = u2 * u2
        xx2 = xx * xx
        xx4 = xx2 * xx2
        env = tl.where(valid, u4 * (1.0 + xx * (4.0 + xx * (10.0 + xx * (20.0 + xx * 35.0)))), 0.0)
        denv_dr = tl.where(valid & (r < 6.0), (-280.0 / 6.0) * u3 * xx4, 0.0)

        z = r[:, None] * freqs[None, :]
        small_z = tl.abs(z) < 0.25
        safe_z = tl.where(small_z, 1.0, z)
        sin_z = tl.sin(safe_z)
        cos_z = tl.cos(safe_z)
        inv_sz = 1.0 / safe_z
        z2 = z * z
        rbf_taylor = 1.0 + z2 * (-1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 * (-1.0 / 5040.0 + z2 * (1.0 / 362880.0))))
        drbf_taylor = z * (-1.0 / 3.0 + z2 * (1.0 / 30.0 + z2 * (-1.0 / 840.0 + z2 * (1.0 / 45360.0))))
        rbf = freqs[None, :] * tl.where(small_z, rbf_taylor, sin_z * inv_sz)
        drbf_dr = (freqs[None, :] * freqs[None, :]) * tl.where(
            small_z,
            drbf_taylor,
            (safe_z * cos_z - sin_z) * (inv_sz * inv_sz),
        )

        gate = tl.dot(rbf, w1_g, allow_tf32=False)
        val = tl.dot(rbf, w1_v, allow_tf32=False)
        sig_g = tl.sigmoid(gate)
        silu_g = gate * sig_g
        hid = silu_g * val
        rad = tl.dot(hid, w2, allow_tf32=False)

        rad_0 = tl.sum(tl.where(r16[None, :] == 0, rad, 0.0), axis=1)
        rad_1 = tl.sum(tl.where(r16[None, :] == 1, rad, 0.0), axis=1)
        rad_2 = tl.sum(tl.where(r16[None, :] == 2, rad, 0.0), axis=1)
        rad_3 = tl.sum(tl.where(r16[None, :] == 3, rad, 0.0), axis=1)

        snorm = ux * ux + uy * uy + uz * uz
        b1 = ux; b2 = uy; b3 = uz
        b4 = sqrt3 * ux * uy
        b5 = sqrt3 * uy * uz
        b6 = 0.5 * (3.0 * uz * uz - snorm)
        b7 = sqrt3 * ux * uz
        b8 = half_sqrt3 * (ux * ux - uy * uy)

        h_mat8 = tl.where(r8[None, :] == 0, b1[:, None],
                 tl.where(r8[None, :] == 1, b2[:, None],
                 tl.where(r8[None, :] == 2, b3[:, None],
                 tl.where(r8[None, :] == 3, b4[:, None],
                 tl.where(r8[None, :] == 4, b5[:, None],
                 tl.where(r8[None, :] == 5, b6[:, None],
                 tl.where(r8[None, :] == 6, b7[:, None], b8[:, None])))))))
        h_sgn8 = h_mat8 * sgn8[None, :]

        tj = tl.load(ATYPE_ptr + j, mask=m, other=0)

        pid_ij = ti * T_ACT + tj
        sc_ij = tl.load(SCALE16_ptr + pid_ij[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
        sh_ij = tl.load(SHIFT16_ptr + pid_ij[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
        raw1 = rad * sc_ij + sh_ij

        sc1_0 = tl.load(SCALE16_ptr + pid_ij * 16 + 0, mask=m, other=0.0); sh1_0 = tl.load(SHIFT16_ptr + pid_ij * 16 + 0, mask=m, other=0.0)
        sc1_1 = tl.load(SCALE16_ptr + pid_ij * 16 + 1, mask=m, other=0.0); sh1_1 = tl.load(SHIFT16_ptr + pid_ij * 16 + 1, mask=m, other=0.0)
        sc1_2 = tl.load(SCALE16_ptr + pid_ij * 16 + 2, mask=m, other=0.0); sh1_2 = tl.load(SHIFT16_ptr + pid_ij * 16 + 2, mask=m, other=0.0)
        sc1_3 = tl.load(SCALE16_ptr + pid_ij * 16 + 3, mask=m, other=0.0); sh1_3 = tl.load(SHIFT16_ptr + pid_ij * 16 + 3, mask=m, other=0.0)
        amp1_0 = (rad_0 * sc1_0 + sh1_0) * env
        amp1_1 = (rad_1 * sc1_1 + sh1_1) * env
        amp1_2 = (rad_2 * sc1_2 + sh1_2) * env
        amp1_3 = (rad_3 * sc1_3 + sh1_3) * env

        h_gi_0 = tl.sum(h_mat8 * gi_c0[None, :], axis=1)
        h_gi_1 = tl.sum(h_mat8 * gi_c1[None, :], axis=1)
        h_gi_2 = tl.sum(h_mat8 * gi_c2[None, :], axis=1)
        h_gi_3 = tl.sum(h_mat8 * gi_c3[None, :], axis=1)

        h_gi_16 = tl.where(r16[None, :] == 0, h_gi_0[:, None],
                  tl.where(r16[None, :] == 1, h_gi_1[:, None],
                  tl.where(r16[None, :] == 2, h_gi_2[:, None],
                  tl.where(r16[None, :] == 3, h_gi_3[:, None], 0.0))))
        g_amp1 = gi_s0[None, :] + env[:, None] * h_gi_16
        dot_ang1 = amp1_0 * h_gi_0 + amp1_1 * h_gi_1 + amp1_2 * h_gi_2 + amp1_3 * h_gi_3
        g_env1 = (2.0 * env * gi_d0 + 4.0 * env * env * env * gi_dp
                + tl.sum(g_amp1 * raw1, axis=1) + dot_ang1)
        g_rad1 = g_amp1 * env[:, None] * sc_ij

        gb1_8 = env[:, None] * (
            amp1_0[:, None] * gi_c0[None, :]
            + amp1_1[:, None] * gi_c1[None, :]
            + amp1_2[:, None] * gi_c2[None, :]
            + amp1_3[:, None] * gi_c3[None, :]
        )

        pid_ji = tj * T_ACT + ti
        sc_ji = tl.load(SCALE16_ptr + pid_ji[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
        sh_ji = tl.load(SHIFT16_ptr + pid_ji[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
        raw2 = rad * sc_ji + sh_ji

        sc2_0 = tl.load(SCALE16_ptr + pid_ji * 16 + 0, mask=m, other=0.0); sh2_0 = tl.load(SHIFT16_ptr + pid_ji * 16 + 0, mask=m, other=0.0)
        sc2_1 = tl.load(SCALE16_ptr + pid_ji * 16 + 1, mask=m, other=0.0); sh2_1 = tl.load(SHIFT16_ptr + pid_ji * 16 + 1, mask=m, other=0.0)
        sc2_2 = tl.load(SCALE16_ptr + pid_ji * 16 + 2, mask=m, other=0.0); sh2_2 = tl.load(SHIFT16_ptr + pid_ji * 16 + 2, mask=m, other=0.0)
        sc2_3 = tl.load(SCALE16_ptr + pid_ji * 16 + 3, mask=m, other=0.0); sh2_3 = tl.load(SHIFT16_ptr + pid_ji * 16 + 3, mask=m, other=0.0)
        amp2_0 = (rad_0 * sc2_0 + sh2_0) * env
        amp2_1 = (rad_1 * sc2_1 + sh2_1) * env
        amp2_2 = (rad_2 * sc2_2 + sh2_2) * env
        amp2_3 = (rad_3 * sc2_3 + sh2_3) * env

        gjs = G_SCAL_ptr + j * 16
        gj_d0 = tl.load(gjs + 0, mask=m, other=0.0)
        gj_dp = tl.load(gjs + 1, mask=m, other=0.0)
        gj_s0 = tl.load(gjs[:, None] + 2 + r16[None, :], mask=m[:, None] & (r16[None, :] < 8), other=0.0)

        gja = G_ANG_T_ptr + j * 32
        gj_c0 = tl.load(gja[:, None] + 0 + r8[None, :], mask=m[:, None], other=0.0)
        gj_c1 = tl.load(gja[:, None] + 8 + r8[None, :], mask=m[:, None], other=0.0)
        gj_c2 = tl.load(gja[:, None] + 16 + r8[None, :], mask=m[:, None], other=0.0)
        gj_c3 = tl.load(gja[:, None] + 24 + r8[None, :], mask=m[:, None], other=0.0)

        h_gj_0 = tl.sum(h_sgn8 * gj_c0, axis=1)
        h_gj_1 = tl.sum(h_sgn8 * gj_c1, axis=1)
        h_gj_2 = tl.sum(h_sgn8 * gj_c2, axis=1)
        h_gj_3 = tl.sum(h_sgn8 * gj_c3, axis=1)

        h_gj_16 = tl.where(r16[None, :] == 0, h_gj_0[:, None],
                  tl.where(r16[None, :] == 1, h_gj_1[:, None],
                  tl.where(r16[None, :] == 2, h_gj_2[:, None],
                  tl.where(r16[None, :] == 3, h_gj_3[:, None], 0.0))))
        g_amp2 = gj_s0 + env[:, None] * h_gj_16
        dot_ang2 = amp2_0 * h_gj_0 + amp2_1 * h_gj_1 + amp2_2 * h_gj_2 + amp2_3 * h_gj_3
        g_env2 = (2.0 * env * gj_d0 + 4.0 * env * env * env * gj_dp
                + tl.sum(g_amp2 * raw2, axis=1) + dot_ang2)
        g_rad2 = g_amp2 * env[:, None] * sc_ji

        gb2_8 = env[:, None] * (
            amp2_0[:, None] * gj_c0
            + amp2_1[:, None] * gj_c1
            + amp2_2[:, None] * gj_c2
            + amp2_3[:, None] * gj_c3
        )

        g_rad_comb = g_rad1 + g_rad2
        g_hid = tl.dot(g_rad_comb, tl.trans(w2), allow_tf32=False)
        g_val = g_hid * silu_g
        g_gate = g_hid * val * (sig_g * (1.0 + gate * (1.0 - sig_g)))
        g_rbf = tl.dot(g_gate, tl.trans(w1_g), allow_tf32=False) + tl.dot(g_val, tl.trans(w1_v), allow_tf32=False)
        g_r_comb = (g_env1 + g_env2) * denv_dr + tl.sum(g_rbf * drbf_dr, axis=1)

        cb8 = gb1_8 + sgn8[None, :] * gb2_8
        ones_bn = tl.full([BN, 1], 1.0, dtype=tl.float32)
        zeros_bn = tl.full([BN, 1], 0.0, dtype=tl.float32)
        dB_dux = tl.where(r8[None, :] == 0, ones_bn,
                 tl.where(r8[None, :] == 3, sqrt3 * uy[:, None],
                 tl.where(r8[None, :] == 5, -ux[:, None],
                 tl.where(r8[None, :] == 6, sqrt3 * uz[:, None],
                 tl.where(r8[None, :] == 7, sqrt3 * ux[:, None], zeros_bn)))))
        dB_duy = tl.where(r8[None, :] == 1, ones_bn,
                 tl.where(r8[None, :] == 3, sqrt3 * ux[:, None],
                 tl.where(r8[None, :] == 4, sqrt3 * uz[:, None],
                 tl.where(r8[None, :] == 5, -uy[:, None],
                 tl.where(r8[None, :] == 7, -sqrt3 * uy[:, None], zeros_bn)))))
        dB_duz = tl.where(r8[None, :] == 2, ones_bn,
                 tl.where(r8[None, :] == 4, sqrt3 * uy[:, None],
                 tl.where(r8[None, :] == 5, 2.0 * uz[:, None],
                 tl.where(r8[None, :] == 6, sqrt3 * ux[:, None], zeros_bn))))

        gux = tl.sum(cb8 * dB_dux, axis=1)
        guy = tl.sum(cb8 * dB_duy, axis=1)
        guz = tl.sum(cb8 * dB_duz, axis=1)

        g_dot_u = gux * ux + guy * uy + guz * uz
        fx_e = tl.where(valid, g_r_comb * ux + (gux - g_dot_u * ux) * inv_r, 0.0)
        fy_e = tl.where(valid, g_r_comb * uy + (guy - g_dot_u * uy) * inv_r, 0.0)
        fz_e = tl.where(valid, g_r_comb * uz + (guz - g_dot_u * uz) * inv_r, 0.0)

        fx_vec = fx_vec + fx_e.to(tl.float64)
        fy_vec = fy_vec + fy_e.to(tl.float64)
        fz_vec = fz_vec + fz_e.to(tl.float64)

    fx_tot = tl.sum(fx_vec, axis=0)
    fy_tot = tl.sum(fy_vec, axis=0)
    fz_tot = tl.sum(fz_vec, axis=0)
    _baoab_epilogue_atom(
        i, xi, yi, zi, fx_tot, fy_tot, fz_tot,
        X_OUT_ptr, V_ptr, FORCE_ptr,
        MASS_ptr, INV_MASS_ptr, SQRT_INV_MASS_ptr, PERM_ptr,
        KE_ACCUM_ptr, X_REF_ptr, PARAMS_ptr, SEED_I64_ptr, RNG_STEP_ptr, FLAG_ptr,
        SUB_STEP, ADVANCE_STEPS,
        IS_FINAL, ACCUM_KE, CHECK_DISP, WRITE_FORCES, BN,
    )


# ==============================================================================
# Candidate A Context & Zero-Alloc MUSAGraph-Capturable Dispatch
# ==============================================================================

@dataclass
class CandAContext:
    weights: DPA4CWeights
    tables: ActiveTypeTables
    n_atoms: int
    cap: int
    mode: str                    # "cand_a_2k" or "cand_a_3k"
    tune: Dict[str, int]
    # Pre-allocated GPU workspaces (zero allocations during compute_efv_inplace)
    act_nbr: torch.Tensor        # [N, CAP] int32
    act_cnt: torch.Tensor        # [N] int32
    g_scal: torch.Tensor         # [N, 16] float32
    g_ang_t: torch.Tensor        # [N, 32] float32
    atom_e: torch.Tensor         # [N] float64
    vir_soa: torch.Tensor        # [9, N] float64
    red_scal: Optional[torch.Tensor]  # [N, 16] float32 (only for cand_a_3k)
    red_ang: Optional[torch.Tensor]   # [N, 32] float32 (only for cand_a_3k)
    desc62: Optional[torch.Tensor]    # [N, 62] float32 (only for cand_a_3k)
    g_desc62: Optional[torch.Tensor]  # [N, 62] float32 (only for cand_a_3k)
    fit_tmp: Optional[torch.Tensor]   # [N, 96] float32 (only for cand_a_3k)
    fit_h0: Optional[torch.Tensor]    # [N, 96] float32 (only for cand_a_3k)
    fit_h1: Optional[torch.Tensor]    # [N, 96] float32 (only for cand_a_3k)
    fit_gz2: Optional[torch.Tensor]   # [N, 96] float32 (only for cand_a_3k)
    fit_ds0: Optional[torch.Tensor]   # [N, 96] float32 (only for cand_a_3k)
    fit_ds1: Optional[torch.Tensor]   # [N, 96] float32 (only for cand_a_3k)
    dummy_e: torch.Tensor        # [1] float64
    dummy_v: torch.Tensor        # [9] float64


def prepare_context(
    weights: DPA4CWeights,
    n_atoms: int,
    unique_type_ids: Sequence[int],
    cap: int,
    mode: str = "cand_a_3k",
    tuning: Optional[Dict[str, Any]] = None,
) -> CandAContext:
    """Pre-allocate all GPU buffers and resolve tuning parameters for Candidate A."""
    if mode not in ("cand_a_2k", "cand_a_3k"):
        raise ValueError(f"Unknown Candidate A mode: {mode!r}")
    tables = weights.get_active_tables(unique_type_ids)
    dev = weights.device
    bucket = _scale_bucket(n_atoms)
    base_tbl = DEFAULT_TUNING_2K if mode == "cand_a_2k" else DEFAULT_TUNING_3K
    tune = dict(base_tbl[bucket])
    if tuning:
        for k, v in tuning.items():
            if k in tune:
                tune[k] = int(v)
    for k in ("bn_fwd", "bn_bwd", "bm_node"):
        if k in tune:
            v = tune[k]
            if v < 16 or (v & (v - 1)) != 0:
                raise ValueError(f"Candidate A tuning {k}={v} must be a power of 2 >= 16")
    for k in ("warps_fwd", "warps_bwd", "warps_node"):
        if k in tune:
            v = tune[k]
            if v < 1 or (v & (v - 1)) != 0:
                raise ValueError(f"Candidate A tuning {k}={v} must be a power of 2 >= 1")
    for k in ("stages_fwd", "stages_bwd"):
        if k in tune and tune[k] < 1:
            raise ValueError(f"Candidate A tuning {k}={tune[k]} must be >= 1")

    n = int(n_atoms)
    if n >= (1 << 21):
        raise ValueError(f"Atom count {n} exceeds 10-bit packed int32 limit (2^21)")
    c = int(cap)
    act_nbr = torch.empty((n, c), dtype=torch.int32, device=dev)
    act_cnt = torch.empty((n,), dtype=torch.int32, device=dev)
    g_scal = torch.empty((n, 16), dtype=torch.float32, device=dev)
    g_ang_t = torch.empty((n, 32), dtype=torch.float32, device=dev)
    atom_e = torch.empty((n,), dtype=torch.float64, device=dev)
    vir_soa = torch.empty((9, n), dtype=torch.float64, device=dev)
    is_3k = mode == "cand_a_3k"
    red_scal = torch.empty((n, 16), dtype=torch.float32, device=dev) if is_3k else None
    red_ang = torch.empty((n, 32), dtype=torch.float32, device=dev) if is_3k else None
    desc62 = torch.empty((n, 62), dtype=torch.float32, device=dev) if is_3k else None
    g_desc62 = torch.empty((n, 62), dtype=torch.float32, device=dev) if is_3k else None
    fit_tmp = torch.empty((n, 96), dtype=torch.float32, device=dev) if is_3k else None
    fit_h0 = torch.empty((n, 96), dtype=torch.float32, device=dev) if is_3k else None
    fit_h1 = torch.empty((n, 96), dtype=torch.float32, device=dev) if is_3k else None
    fit_gz2 = torch.empty((n, 96), dtype=torch.float32, device=dev) if is_3k else None
    fit_ds0 = torch.empty((n, 96), dtype=torch.float32, device=dev) if is_3k else None
    fit_ds1 = torch.empty((n, 96), dtype=torch.float32, device=dev) if is_3k else None
    dummy_e = torch.zeros((1,), dtype=torch.float64, device=dev)
    dummy_v = torch.zeros((9,), dtype=torch.float64, device=dev)

    return CandAContext(
        weights=weights,
        tables=tables,
        n_atoms=n,
        cap=c,
        mode=mode,
        tune=tune,
        act_nbr=act_nbr,
        act_cnt=act_cnt,
        g_scal=g_scal,
        g_ang_t=g_ang_t,
        atom_e=atom_e,
        vir_soa=vir_soa,
        red_scal=red_scal,
        red_ang=red_ang,
        desc62=desc62,
        g_desc62=g_desc62,
        fit_tmp=fit_tmp,
        fit_h0=fit_h0,
        fit_h1=fit_h1,
        fit_gz2=fit_gz2,
        fit_ds0=fit_ds0,
        fit_ds1=fit_ds1,
        dummy_e=dummy_e,
        dummy_v=dummy_v,
    )


def _run_cand_a_lean_node(ctx: CandAContext, atype_act_i32: torch.Tensor, do_e: bool) -> None:
    """Zero-OOM, zero-alloc hybrid ReadoutFwd + native muBLAS FittingNet + ReadoutBwd."""
    assert (
        ctx.red_scal is not None
        and ctx.red_ang is not None
        and ctx.desc62 is not None
        and ctx.g_desc62 is not None
        and ctx.fit_tmp is not None
        and ctx.fit_h0 is not None
        and ctx.fit_h1 is not None
        and ctx.fit_gz2 is not None
        and ctx.fit_ds0 is not None
        and ctx.fit_ds1 is not None
    )
    n = ctx.n_atoms
    w = ctx.weights
    t = ctx.tables
    bm_fit = 4 if n <= 640 else 16
    grid_fit = (triton.cdiv(n, bm_fit),)

    ro_cache = _readout_fwd_torch(
        ctx.red_scal,
        ctx.red_ang,
        w.a1,
        w.a2,
        w.wp2,
        w.mean_div0,
        w.mean_divp,
        ctx.desc62,
        n,
    )

    torch.mm(ctx.desc62, w.fw0_scaled_62, out=ctx.fit_tmp)
    _cand_a_fit_act0_kernel[grid_fit](
        ctx.fit_tmp,
        atype_act_i32,
        t.b0_by_type_96,
        ctx.fit_h0,
        ctx.fit_ds0,
        n,
        bm_fit,
        num_warps=4,
    )

    torch.mm(ctx.fit_h0, w.fw1_raw, out=ctx.fit_tmp)
    _cand_a_fit_act_res_kernel[grid_fit](
        ctx.fit_tmp,
        ctx.fit_h0,
        w.fb1_raw,
        ctx.fit_h1,
        ctx.fit_ds1,
        n,
        bm_fit,
        num_warps=4,
    )

    torch.mm(ctx.fit_h1, w.fw2_raw, out=ctx.fit_tmp)
    _cand_a_fit_l2_l3_bwd2_kernel[grid_fit](
        ctx.fit_tmp,
        ctx.fit_h1,
        w.fb2_raw,
        w.fw3_raw,
        w.fb3_val,
        atype_act_i32,
        t.out_bias,
        ctx.fit_gz2,
        ctx.atom_e,
        n,
        bm_fit,
        do_e,
        num_warps=4,
    )

    torch.mm(ctx.fit_gz2, w.fw2_t, out=ctx.fit_tmp)
    _cand_a_fit_bwd_res_kernel[grid_fit](
        ctx.fit_tmp,
        w.fw3_raw,
        ctx.fit_ds1,
        ctx.fit_h1,
        ctx.fit_h0,
        n,
        bm_fit,
        num_warps=4,
    )

    torch.mm(ctx.fit_h0, w.fw1_t, out=ctx.fit_tmp)
    _cand_a_fit_bwd0_kernel[grid_fit](
        ctx.fit_tmp,
        ctx.fit_h1,
        ctx.fit_ds0,
        ctx.fit_gz2,
        n,
        bm_fit,
        num_warps=4,
    )

    torch.mm(ctx.fit_gz2, w.fw0_scaled_62_t, out=ctx.g_desc62)
    _readout_bwd_torch(
        ro_cache,
        ctx.g_desc62,
        w.a1_t,
        w.a2_t,
        w.wp2_t,
        ctx.g_scal,
        ctx.g_ang_t,
        n,
    )


def compute_efv_inplace(
    ctx: CandAContext,
    coords_f64: torch.Tensor,
    atype_act_i32: torch.Tensor,
    nbr_packed_i32: torch.Tensor,
    nbr_cnt_i32: torch.Tensor,
    shifts_f64: torch.Tensor,
    forces_out_f64: torch.Tensor,
    energy_out_f64: Optional[torch.Tensor] = None,
    virial_out_f64: Optional[torch.Tensor] = None,
    compute_energy: bool = True,
    compute_virial: bool = True,
) -> None:
    """Zero-allocation, zero-host-sync, MUSAGraph-capturable DPA4C evaluation (Candidate A)."""
    n = ctx.n_atoms
    if n == 0:
        if compute_energy and energy_out_f64 is not None:
            energy_out_f64.zero_()
        if compute_virial and virial_out_f64 is not None:
            virial_out_f64.zero_()
        return

    w = ctx.weights
    t = ctx.tables
    cap = ctx.cap
    tune = ctx.tune
    do_e = bool(compute_energy and energy_out_f64 is not None)
    do_v = bool(compute_virial and virial_out_f64 is not None)

    if ctx.mode == "cand_a_2k":
        _cand_a_mega_2k_fwd_kernel[(n,)](
            coords_f64,
            atype_act_i32,
            nbr_packed_i32,
            nbr_cnt_i32,
            shifts_f64,
            w.freqs,
            w.w1_g_pad,
            w.w1_v_pad,
            w.w2_pad,
            t.scale16,
            t.shift16,
            w.a1,
            w.a2,
            w.wp2,
            w.fw0_scaled_96,
            t.b0_by_type_96,
            w.fw1_raw,
            w.fb1_raw,
            w.fw2_raw,
            w.fb2_raw,
            w.fw3_raw,
            w.fb3_val,
            w.mean_div0,
            w.mean_divp,
            t.out_bias,
            ctx.act_nbr,
            ctx.act_cnt,
            ctx.g_scal,
            ctx.g_ang_t,
            ctx.atom_e,
            n,
            t.t_act,
            cap,
            tune["bn_fwd"],
            do_e,
            num_warps=tune["warps_fwd"],
            num_stages=tune["stages_fwd"],
        )
    else:
        assert ctx.red_scal is not None and ctx.red_ang is not None
        _cand_a_edge_fwd_kernel[(n,)](
            coords_f64,
            atype_act_i32,
            nbr_packed_i32,
            nbr_cnt_i32,
            shifts_f64,
            w.freqs,
            w.w1_g_pad,
            w.w1_v_pad,
            w.w2_pad,
            t.scale16,
            t.shift16,
            ctx.red_scal,
            ctx.red_ang,
            ctx.act_nbr,
            ctx.act_cnt,
            n,
            t.t_act,
            cap,
            tune["bn_fwd"],
            num_warps=tune["warps_fwd"],
            num_stages=tune["stages_fwd"],
        )
        _run_cand_a_lean_node(ctx, atype_act_i32, do_e)

    _cand_a_edge_bwd_kernel[(n,)](
        coords_f64,
        atype_act_i32,
        ctx.act_nbr,
        ctx.act_cnt,
        shifts_f64,
        w.freqs,
        w.w1_g_pad,
        w.w1_v_pad,
        w.w2_pad,
        t.scale16,
        t.shift16,
        ctx.g_scal,
        ctx.g_ang_t,
        forces_out_f64,
        ctx.vir_soa,
        n,
        t.t_act,
        cap,
        tune["bn_bwd"],
        do_v,
        num_warps=tune["warps_bwd"],
        num_stages=tune["stages_bwd"],
    )

    if do_e or do_v:
        grid_red = (1 if do_e else 0) + (9 if do_v else 0)
        e_ptr = energy_out_f64 if do_e else ctx.dummy_e
        v_ptr = virial_out_f64 if do_v else ctx.dummy_v
        _cand_a_reduce_ev_fp64_kernel[(grid_red,)](
            ctx.atom_e,
            ctx.vir_soa,
            e_ptr,
            v_ptr,
            n,
            do_e,
            do_v,
            1024,
            num_warps=4,
        )


def compute_force_and_baoab_inplace(
    ctx: CandAContext,
    coords_in_f64: torch.Tensor,
    coords_out_f64: Optional[torch.Tensor],
    x_ref_f64: torch.Tensor,
    vel_f64: torch.Tensor,
    forces_out_f64: torch.Tensor,
    atype_act_i32: torch.Tensor,
    nbr_packed_i32: torch.Tensor,
    nbr_cnt_i32: torch.Tensor,
    shifts_f64: torch.Tensor,
    mass_f64: torch.Tensor,
    inv_mass_f64: torch.Tensor,
    sqrt_inv_mass_f64: torch.Tensor,
    perm_to_orig_i64: torch.Tensor,
    ke_accum_f64: torch.Tensor,
    params_f64: torch.Tensor,
    seed_i64_buf: torch.Tensor,
    rng_step_buf: torch.Tensor,
    flag_i32_buf: torch.Tensor,
    mode: str = "step2_and_step1",
    sub_step: int = 0,
    advance_steps: int = 1,
    accum_ke: bool = True,
    check_disp: bool = True,
    write_forces: bool = True,
) -> None:
    """Fused DPA4C force + FP64 BAOAB epilogue (zero alloc / zero sync / MUSAGraph)."""
    if mode == "step2_and_step1":
        is_final = False
        if coords_out_f64 is None:
            raise ValueError("coords_out_f64 is required when mode='step2_and_step1'")
        in_start = coords_in_f64.data_ptr()
        in_end = in_start + coords_in_f64.numel() * coords_in_f64.element_size()
        out_start = coords_out_f64.data_ptr()
        out_end = out_start + coords_out_f64.numel() * coords_out_f64.element_size()
        if in_start < out_end and out_start < in_end:
            raise ValueError("coords_in_f64 and coords_out_f64 must not alias or overlap in mode='step2_and_step1'")
        x_out_ptr = coords_out_f64
    elif mode == "step2_final":
        is_final = True
        x_out_ptr = coords_in_f64 if coords_out_f64 is None else coords_out_f64
    else:
        raise ValueError(f"Unknown fused BAOAB mode: {mode!r}")

    n = ctx.n_atoms
    if n == 0:
        return

    w = ctx.weights
    t = ctx.tables
    cap = ctx.cap
    tune = ctx.tune

    if ctx.mode == "cand_a_2k":
        _cand_a_mega_2k_fwd_kernel[(n,)](
            coords_in_f64,
            atype_act_i32,
            nbr_packed_i32,
            nbr_cnt_i32,
            shifts_f64,
            w.freqs,
            w.w1_g_pad,
            w.w1_v_pad,
            w.w2_pad,
            t.scale16,
            t.shift16,
            w.a1,
            w.a2,
            w.wp2,
            w.fw0_scaled_96,
            t.b0_by_type_96,
            w.fw1_raw,
            w.fb1_raw,
            w.fw2_raw,
            w.fb2_raw,
            w.fw3_raw,
            w.fb3_val,
            w.mean_div0,
            w.mean_divp,
            t.out_bias,
            ctx.act_nbr,
            ctx.act_cnt,
            ctx.g_scal,
            ctx.g_ang_t,
            ctx.atom_e,
            n,
            t.t_act,
            cap,
            tune["bn_fwd"],
            False,
            num_warps=tune["warps_fwd"],
            num_stages=tune["stages_fwd"],
        )
    else:
        assert ctx.red_scal is not None and ctx.red_ang is not None
        _cand_a_edge_fwd_kernel[(n,)](
            coords_in_f64,
            atype_act_i32,
            nbr_packed_i32,
            nbr_cnt_i32,
            shifts_f64,
            w.freqs,
            w.w1_g_pad,
            w.w1_v_pad,
            w.w2_pad,
            t.scale16,
            t.shift16,
            ctx.red_scal,
            ctx.red_ang,
            ctx.act_nbr,
            ctx.act_cnt,
            n,
            t.t_act,
            cap,
            tune["bn_fwd"],
            num_warps=tune["warps_fwd"],
            num_stages=tune["stages_fwd"],
        )
        _run_cand_a_lean_node(ctx, atype_act_i32, False)

    _cand_a_edge_bwd_baoab_kernel[(n,)](
        coords_in_f64,
        x_out_ptr,
        x_ref_f64,
        vel_f64,
        forces_out_f64,
        atype_act_i32,
        ctx.act_nbr,
        ctx.act_cnt,
        shifts_f64,
        w.freqs,
        w.w1_g_pad,
        w.w1_v_pad,
        w.w2_pad,
        t.scale16,
        t.shift16,
        ctx.g_scal,
        ctx.g_ang_t,
        mass_f64,
        inv_mass_f64,
        sqrt_inv_mass_f64,
        perm_to_orig_i64,
        ke_accum_f64,
        params_f64,
        seed_i64_buf,
        rng_step_buf,
        flag_i32_buf,
        n,
        t.t_act,
        cap,
        int(sub_step),
        int(advance_steps),
        tune["bn_bwd"],
        is_final,
        bool(accum_ke),
        bool(check_disp),
        bool(write_forces),
        num_warps=tune["warps_bwd"],
        num_stages=tune["stages_bwd"],
    )

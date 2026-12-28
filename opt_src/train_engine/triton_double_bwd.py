"""Phase B: Zero-Atomic Fused Triton Analytic Double-Backward + MUSAGraph Engine for DPA4C Nano.

Implements Forward-over-Reverse Dual-Number Analytic Double-Backward across all 17 trainable
parameter tensors of DPA4C Nano, eliminating PyTorch's 1,059-node second-order autograd graph
and capturing the entire training step (Forward -> Force -> EnergyLoss -> JVP -> Double-Backward
-> Single-Kernel FusedAdam) into a single `torch.musa.MUSAGraph` replay!

Design invariants (verified against central FP64 FD to < 1.35e-9 and PyTorch autograd to < 1e-5):
  - ZERO `tl.atomic_add` in every kernel (100% deterministic, race-free).
  - ZERO TF32 (`allow_tf32=False` on every `tl.dot`).
  - Explicit dtype initialization on every loop-carried accumulator (Triton 3.6.0 MUSA safe).
  - Taylor expansion for Bessel `rbf` and `drbf_dr` at `|z| < 1e-3` (zero cancellation).
  - Exact self-image periodic edge handling (`j == i` masked in force kernel, kept in energy/param grads).
  - Exact merged padded pool support (`atom_mask`, `nat_true`) for A08 (all 24 systems in 1 MUSAGraph).
  - Zero host-device sync and zero H2D copies during training step replay.
"""

from __future__ import annotations

import math
import os
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

if "/opt/dpa-fast/triton" not in sys.path and Path("/opt/dpa-fast/triton").is_dir():
    sys.path.insert(0, "/opt/dpa-fast/triton")

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

from .dataset import GPUMergedPaddedPool, GPUStaticDataset, GPUStaticSystem
from .dpa4c_fast_torch import (
    DPA4CModelState,
    SHORT_NAMES,
    compute_ener_loss,
    forward_ef_autograd,
)
from .fused_adam import FlatFusedAdam, HAS_TRITON as _ADAM_HAS_TRITON
if HAS_TRITON and _ADAM_HAS_TRITON:
    from .fused_adam import _dev_fused_adam_body


if HAS_TRITON:
    # ==========================================================================
    # Kernel 1: Pack flat_p -> padded weight buffers + OrderedPairFiLM Forward
    # ==========================================================================
    @triton.jit
    def _prep_weights_and_pair_film_fwd_kernel(
        FLAT_P_ptr,           # [N_PARAMS] fp32
        TYPE_IDS_ptr,         # [T_ACT] int64/int32
        STEP_IDX_ptr,         # [1] int32
        FRAME_IDS_SCHED_ptr,  # [NUM_STEPS * B] int32
        BATCH_FIDS_ptr,       # [B] int32 OUTPUT (if LOAD_SCHED)
        T_ACT_ptr,            # [T_ACT, 8] fp32 OUTPUT
        W1_G_ptr,             # [16, 32] fp32 OUTPUT
        W1_V_ptr,             # [16, 32] fp32 OUTPUT
        W2_ptr,               # [32, 16] fp32 OUTPUT
        FIT_W0_ptr,           # [128, 128] fp32 OUTPUT
        FIT_B0_ptr,           # [128] fp32 OUTPUT
        FIT_W1_ptr,           # [128, 128] fp32 OUTPUT
        FIT_B1_ptr,           # [128] fp32 OUTPUT
        FIT_W2_ptr,           # [128, 128] fp32 OUTPUT
        FIT_B2_ptr,           # [128] fp32 OUTPUT
        FIT_W3_ptr,           # [128] fp32 OUTPUT
        FIT_B3_ptr,           # [1] fp32 OUTPUT
        GAMMA_ptr,            # [N_PAIRS, 16] fp32 OUTPUT
        BETA_ptr,             # [N_PAIRS, 16] fp32 OUTPUT
        PF_Z_ptr,             # [N_PAIRS, 16] fp32 OUTPUT
        PF_G_ptr,             # [N_PAIRS, 48] fp32 OUTPUT
        PF_V_ptr,             # [N_PAIRS, 48] fp32 OUTPUT
        PF_H_ptr,             # [N_PAIRS, 48] fp32 OUTPUT
        PF_TH_S_ptr,          # [N_PAIRS, 8] fp32 OUTPUT
        PF_TH_D_ptr,          # [N_PAIRS, 8] fp32 OUTPUT
        MAX_STEP,             # runtime int32 clamp for schedule bounds
        B: tl.constexpr,
        T_ACT: tl.constexpr,
        LOAD_SCHED: tl.constexpr,
        PACK_FIT: tl.constexpr,
        OFF_TYPE_EMB: tl.constexpr,
        OFF_RAD_W0: tl.constexpr,
        OFF_RAD_W1: tl.constexpr,
        OFF_PF_W0: tl.constexpr,
        OFF_PF_W1: tl.constexpr,
        OFF_FIT_W0: tl.constexpr,
        OFF_FIT_B0: tl.constexpr,
        OFF_FIT_W1: tl.constexpr,
        OFF_FIT_B1: tl.constexpr,
        OFF_FIT_W2: tl.constexpr,
        OFF_FIT_B2: tl.constexpr,
        OFF_FIT_W3: tl.constexpr,
        OFF_FIT_B3: tl.constexpr,
    ):
        # 1) Load batch frame IDs from GPU step schedule (zero H2D sync!)
        if LOAD_SCHED:
            step_idx = tl.minimum(tl.maximum(tl.load(STEP_IDX_ptr), 0), MAX_STEP)
            for batch_lane in tl.static_range(B):
                fid = tl.load(FRAME_IDS_SCHED_ptr + step_idx * B + batch_lane)
                tl.store(BATCH_FIDS_ptr + batch_lane, fid)

        r8 = tl.arange(0, 8)
        r16 = tl.arange(0, 16)
        r32 = tl.arange(0, 32)
        r64 = tl.arange(0, 64)
        r128 = tl.arange(0, 128)

        # 2) Pack active type embeddings [T_ACT, 8]
        for a in range(0, T_ACT):
            ga = tl.load(TYPE_IDS_ptr + a)
            ta = tl.load(FLAT_P_ptr + OFF_TYPE_EMB + ga * 8 + r8)
            tl.store(T_ACT_ptr + a * 8 + r8, ta)

        # 3) Pack radial MLP weights into power-of-2 padded buffers
        m24 = r32 < 24
        for row in range(0, 16):
            wg = tl.load(FLAT_P_ptr + OFF_RAD_W0 + row * 48 + r32, mask=m24, other=0.0)
            wv = tl.load(FLAT_P_ptr + OFF_RAD_W0 + row * 48 + 24 + r32, mask=m24, other=0.0)
            tl.store(W1_G_ptr + row * 32 + r32, wg)
            tl.store(W1_V_ptr + row * 32 + r32, wv)

        m8 = r16 < 8
        for row in range(0, 32):
            val_w2 = tl.load(
                FLAT_P_ptr + OFF_RAD_W1 + row * 8 + r16,
                mask=(row < 24) & m8,
                other=0.0,
            )
            tl.store(W2_ptr + row * 16 + r16, val_w2)

        # 4) Pack FittingNet weights & biases into 128-padded buffers (skipped in lean muBLAS mode!)
        if PACK_FIT:
            m96 = r128 < 96
            for row in range(0, 128):
                w0_row = tl.load(
                    FLAT_P_ptr + OFF_FIT_W0 + row * 96 + r128,
                    mask=(row < 70) & m96,
                    other=0.0,
                )
                tl.store(FIT_W0_ptr + row * 128 + r128, w0_row)

                w1_row = tl.load(
                    FLAT_P_ptr + OFF_FIT_W1 + row * 96 + r128,
                    mask=(row < 96) & m96,
                    other=0.0,
                )
                tl.store(FIT_W1_ptr + row * 128 + r128, w1_row)

                w2_row = tl.load(
                    FLAT_P_ptr + OFF_FIT_W2 + row * 96 + r128,
                    mask=(row < 96) & m96,
                    other=0.0,
                )
                tl.store(FIT_W2_ptr + row * 128 + r128, w2_row)

            tl.store(FIT_B0_ptr + r128, tl.load(FLAT_P_ptr + OFF_FIT_B0 + r128, mask=m96, other=0.0))
            tl.store(FIT_B1_ptr + r128, tl.load(FLAT_P_ptr + OFF_FIT_B1 + r128, mask=m96, other=0.0))
            tl.store(FIT_B2_ptr + r128, tl.load(FLAT_P_ptr + OFF_FIT_B2 + r128, mask=m96, other=0.0))
            tl.store(FIT_W3_ptr + r128, tl.load(FLAT_P_ptr + OFF_FIT_W3 + r128, mask=m96, other=0.0))
            tl.store(FIT_B3_ptr, tl.load(FLAT_P_ptr + OFF_FIT_B3))

        # 5) OrderedPairFiLM Forward over all T_ACT x T_ACT pairs
        m48 = r64 < 48
        w0_g = tl.load(
            FLAT_P_ptr + OFF_PF_W0 + r16[:, None] * 96 + r64[None, :],
            mask=m48[None, :],
            other=0.0,
        )  # [16, 64]
        w0_v = tl.load(
            FLAT_P_ptr + OFF_PF_W0 + r16[:, None] * 96 + 48 + r64[None, :],
            mask=m48[None, :],
            other=0.0,
        )  # [16, 64]
        w1_s = tl.load(
            FLAT_P_ptr + OFF_PF_W1 + r64[:, None] * 16 + r8[None, :],
            mask=m48[:, None],
            other=0.0,
        )  # [64, 8]
        w1_d = tl.load(
            FLAT_P_ptr + OFF_PF_W1 + r64[:, None] * 16 + 8 + r8[None, :],
            mask=m48[:, None],
            other=0.0,
        )  # [64, 8]

        is_lo = r16 < 8
        zeros8 = tl.zeros([8], dtype=tl.float32)
        for a in range(0, T_ACT):
            ga = tl.load(TYPE_IDS_ptr + a)
            ta = tl.load(FLAT_P_ptr + OFF_TYPE_EMB + ga * 8 + r8)
            for b in range(0, T_ACT):
                gb = tl.load(TYPE_IDS_ptr + b)
                tb = tl.load(FLAT_P_ptr + OFF_TYPE_EMB + gb * 8 + r8)
                pid = a * T_ACT + b
                off_z = tl.where(
                    is_lo,
                    OFF_TYPE_EMB + ga * 8 + r16,
                    OFF_TYPE_EMB + gb * 8 + (r16 - 8),
                )
                z = tl.load(FLAT_P_ptr + off_z)
                tl.store(PF_Z_ptr + pid * 16 + r16, z)

                g = tl.sum(z[:, None] * w0_g, axis=0)
                v = tl.sum(z[:, None] * w0_v, axis=0)
                h = tl.where(m48, (g * tl.sigmoid(g)) * v, 0.0)
                tl.store(PF_G_ptr + pid * 48 + r64, g, mask=m48)
                tl.store(PF_V_ptr + pid * 48 + r64, v, mask=m48)
                tl.store(PF_H_ptr + pid * 48 + r64, h, mask=m48)

                # tanh(0.1 * x) == 2 * sigmoid(0.2 * x) - 1
                th_s = 2.0 * tl.sigmoid(0.2 * tl.sum(h[:, None] * w1_s, axis=0)) - 1.0
                th_d = 2.0 * tl.sigmoid(0.2 * tl.sum(h[:, None] * w1_d, axis=0)) - 1.0
                tl.store(PF_TH_S_ptr + pid * 8 + r8, th_s)
                tl.store(PF_TH_D_ptr + pid * 8 + r8, th_d)

                tl.store(GAMMA_ptr + pid * 16 + r8, 1.0 + th_s)
                tl.store(GAMMA_ptr + pid * 16 + 8 + r8, zeros8)
                tl.store(BETA_ptr + pid * 16 + r8, ta + tb + th_d)
                tl.store(BETA_ptr + pid * 16 + 8 + r8, zeros8)

    @triton.jit
    def _prep_lean_parallel_kernel(
        FLAT_P_ptr,           # [N_PARAMS] fp32
        TYPE_IDS_ptr,         # [T_ACT] int64/int32
        STEP_IDX_ptr,         # [1] int32
        FRAME_IDS_SCHED_ptr,  # [NUM_STEPS * B] int32
        BATCH_FIDS_ptr,       # [B] int32 OUTPUT (if LOAD_SCHED)
        T_ACT_ptr,            # [T_ACT, 8] fp32 OUTPUT
        W1_G_ptr,             # [16, 32] fp32 OUTPUT
        W1_V_ptr,             # [16, 32] fp32 OUTPUT
        W2_ptr,               # [32, 16] fp32 OUTPUT
        GAMMA_ptr,            # [N_PAIRS, 16] fp32 OUTPUT
        BETA_ptr,             # [N_PAIRS, 16] fp32 OUTPUT
        PF_Z_ptr,             # [N_PAIRS, 16] fp32 OUTPUT
        PF_G_ptr,             # [N_PAIRS, 48] fp32 OUTPUT
        PF_V_ptr,             # [N_PAIRS, 48] fp32 OUTPUT
        PF_H_ptr,             # [N_PAIRS, 48] fp32 OUTPUT
        PF_TH_S_ptr,          # [N_PAIRS, 8] fp32 OUTPUT
        PF_TH_D_ptr,          # [N_PAIRS, 8] fp32 OUTPUT
        MAX_STEP,             # runtime int32 clamp for schedule bounds
        B: tl.constexpr,
        T_ACT: tl.constexpr,
        LOAD_SCHED: tl.constexpr,
        OFF_TYPE_EMB: tl.constexpr,
        OFF_RAD_W0: tl.constexpr,
        OFF_RAD_W1: tl.constexpr,
        OFF_PF_W0: tl.constexpr,
        OFF_PF_W1: tl.constexpr,
    ):
        """K1_par: 17-ptr (156B) parallel Prep + PairFiLM Forward (grid=(T_ACT^2 + 1,))."""
        pid_cta = tl.program_id(0)
        r8 = tl.arange(0, 8)
        r16 = tl.arange(0, 16)
        r32 = tl.arange(0, 32)
        if pid_cta == 0:
            if LOAD_SCHED:
                step_idx = tl.minimum(tl.maximum(tl.load(STEP_IDX_ptr), 0), MAX_STEP)
                for batch_lane in tl.static_range(B):
                    fid = tl.load(FRAME_IDS_SCHED_ptr + step_idx.to(tl.int64) * B + batch_lane)
                    tl.store(BATCH_FIDS_ptr + batch_lane, fid)
            for a in range(0, T_ACT):
                ga = tl.load(TYPE_IDS_ptr + a)
                ta = tl.load(FLAT_P_ptr + OFF_TYPE_EMB + ga * 8 + r8)
                tl.store(T_ACT_ptr + a * 8 + r8, ta)
            # Vectorized 2D radial weight packing (zero serial row loops!)
            m24 = r32[None, :] < 24
            wg = tl.load(FLAT_P_ptr + OFF_RAD_W0 + r16[:, None] * 48 + r32[None, :], mask=m24, other=0.0)
            wv = tl.load(FLAT_P_ptr + OFF_RAD_W0 + r16[:, None] * 48 + 24 + r32[None, :], mask=m24, other=0.0)
            tl.store(W1_G_ptr + r16[:, None] * 32 + r32[None, :], wg)
            tl.store(W1_V_ptr + r16[:, None] * 32 + r32[None, :], wv)
            m_w2 = (r32[:, None] < 24) & (r16[None, :] < 8)
            w2 = tl.load(FLAT_P_ptr + OFF_RAD_W1 + r32[:, None] * 8 + r16[None, :], mask=m_w2, other=0.0)
            tl.store(W2_ptr + r32[:, None] * 16 + r16[None, :], w2)
        else:
            pair_id = pid_cta - 1
            if pair_id >= T_ACT * T_ACT:
                return
            a = pair_id // T_ACT
            b = pair_id - a * T_ACT
            r64 = tl.arange(0, 64)
            m48 = r64 < 48
            w0_g = tl.load(FLAT_P_ptr + OFF_PF_W0 + r16[:, None] * 96 + r64[None, :], mask=m48[None, :], other=0.0)
            w0_v = tl.load(FLAT_P_ptr + OFF_PF_W0 + r16[:, None] * 96 + 48 + r64[None, :], mask=m48[None, :], other=0.0)
            w1_s = tl.load(FLAT_P_ptr + OFF_PF_W1 + r64[:, None] * 16 + r8[None, :], mask=m48[:, None], other=0.0)
            w1_d = tl.load(FLAT_P_ptr + OFF_PF_W1 + r64[:, None] * 16 + 8 + r8[None, :], mask=m48[:, None], other=0.0)
            ga = tl.load(TYPE_IDS_ptr + a)
            gb = tl.load(TYPE_IDS_ptr + b)
            ta = tl.load(FLAT_P_ptr + OFF_TYPE_EMB + ga * 8 + r8)
            tb = tl.load(FLAT_P_ptr + OFF_TYPE_EMB + gb * 8 + r8)
            off_z = tl.where(r16 < 8, OFF_TYPE_EMB + ga * 8 + r16, OFF_TYPE_EMB + gb * 8 + (r16 - 8))
            z = tl.load(FLAT_P_ptr + off_z)
            tl.store(PF_Z_ptr + pair_id * 16 + r16, z)
            g = tl.sum(z[:, None] * w0_g, axis=0)
            v = tl.sum(z[:, None] * w0_v, axis=0)
            h = tl.where(m48, (g * tl.sigmoid(g)) * v, 0.0)
            tl.store(PF_G_ptr + pair_id * 48 + r64, g, mask=m48)
            tl.store(PF_V_ptr + pair_id * 48 + r64, v, mask=m48)
            tl.store(PF_H_ptr + pair_id * 48 + r64, h, mask=m48)
            th_s = 2.0 * tl.sigmoid(0.2 * tl.sum(h[:, None] * w1_s, axis=0)) - 1.0
            th_d = 2.0 * tl.sigmoid(0.2 * tl.sum(h[:, None] * w1_d, axis=0)) - 1.0
            tl.store(PF_TH_S_ptr + pair_id * 8 + r8, th_s)
            tl.store(PF_TH_D_ptr + pair_id * 8 + r8, th_d)
            zeros8 = tl.zeros([8], dtype=tl.float32)
            tl.store(GAMMA_ptr + pair_id * 16 + r8, 1.0 + th_s)
            tl.store(GAMMA_ptr + pair_id * 16 + 8 + r8, zeros8)
            tl.store(BETA_ptr + pair_id * 16 + r8, ta + tb + th_d)
            tl.store(BETA_ptr + pair_id * 16 + 8 + r8, zeros8)

    # ==========================================================================
    # Kernel 2: Static-CSR Edge Forward -> Normalized M_BUF [N, 40] + Batch Meta
    # ==========================================================================
    @triton.jit
    def _train_edge_fwd_kernel(
        BATCH_FIDS_ptr,  # [B] int32
        ATYPE_ptr,       # [NAT] (unmerged) or [F, NAT] (merged) int32
        ATOM_MASK_ptr,   # [F, NAT] fp32 (only read when IS_MERGED=True)
        ROW_PTR_ptr,     # [F, NAT+1] int32
        PID_ptr,         # [F, E_MAX] int32
        R_ptr,           # [F, E_MAX] fp32
        U_ptr,           # [F, E_MAX, 3] fp32
        ENV_ptr,         # [F, E_MAX] fp32
        DIV0_ptr,        # [F, NAT] fp32
        DIVP_ptr,        # [F, NAT] fp32
        FREQS_ptr,       # [16] fp32
        W1_G_ptr,        # [16, 32] fp32
        W1_V_ptr,        # [16, 32] fp32
        W2_ptr,          # [32, 16] fp32
        GAMMA_ptr,       # [N_PAIRS, 16] fp32
        BETA_ptr,        # [N_PAIRS, 16] fp32
        B_ATYPE_ptr,     # [N] int32 OUTPUT
        B_AMASK_ptr,     # [N] fp32 OUTPUT
        B_DIV0_ptr,      # [N] fp32 OUTPUT
        B_DIVP_ptr,      # [N] fp32 OUTPUT
        M_BUF_ptr,       # [N, 40] fp32 OUTPUT (M0[8], M1[12], M2[20])
        STEP_IDX_ptr,    # [1] int32 (read when LOAD_SCHED=True)
        FRAME_IDS_SCHED_ptr,  # [NUM_STEPS * B] int32 (read when LOAD_SCHED=True)
        EDGE_FWD_CACHE_ptr,   # [176 * E_tot] fp32 OUTPUT (written when CACHE_EDGE=True)
        N,
        NAT,             # runtime int32 (avoids per-system cold JIT across A08)
        E_MAX,           # runtime int32
        MAX_STEP,        # runtime int32 clamp for schedule bounds
        B: tl.constexpr,
        IS_MERGED: tl.constexpr,
        LOAD_SCHED: tl.constexpr,
        BN: tl.constexpr,
        CACHE_EDGE: tl.constexpr = False,
    ):
        idx = tl.program_id(0)
        if idx >= N:
            return
        b = idx // NAT
        a = idx - b * NAT
        if LOAD_SCHED:
            s_idx = tl.minimum(tl.maximum(tl.load(STEP_IDX_ptr), 0), MAX_STEP)
            fid = tl.load(FRAME_IDS_SCHED_ptr + s_idx.to(tl.int64) * B + b.to(tl.int64))
            if a == 0:
                tl.store(BATCH_FIDS_ptr + b, fid)
        else:
            fid = tl.load(BATCH_FIDS_ptr + b)

        nat_i64 = tl.full((), 0, dtype=tl.int64) + NAT
        f_atom_off = fid.to(tl.int64) * nat_i64 + a.to(tl.int64)

        if IS_MERGED:
            ti = tl.load(ATYPE_ptr + f_atom_off)
            amask = tl.load(ATOM_MASK_ptr + f_atom_off)
        else:
            ti = tl.load(ATYPE_ptr + a)
            amask = tl.full((), 1.0, dtype=tl.float32)

        div0 = tl.load(DIV0_ptr + f_atom_off)
        divp = tl.load(DIVP_ptr + f_atom_off)
        tl.store(B_ATYPE_ptr + idx, ti)
        tl.store(B_AMASK_ptr + idx, amask)
        tl.store(B_DIV0_ptr + idx, div0)
        tl.store(B_DIVP_ptr + idx, divp)

        row_off = fid.to(tl.int64) * (nat_i64 + 1) + a.to(tl.int64)
        lo = tl.load(ROW_PTR_ptr + row_off)
        hi = tl.load(ROW_PTR_ptr + row_off + 1)

        r16 = tl.arange(0, 16)
        r32 = tl.arange(0, 32)
        m24 = r32[None, :] < 24
        freqs = tl.load(FREQS_ptr + r16)
        w1_g = tl.load(W1_G_ptr + r16[:, None] * 32 + r32[None, :])
        w1_v = tl.load(W1_V_ptr + r16[:, None] * 32 + r32[None, :])
        w2 = tl.load(W2_ptr + r32[:, None] * 16 + r16[None, :])

        acc_s0 = tl.zeros([16], dtype=tl.float32)
        acc_ang = tl.zeros([16, 16], dtype=tl.float32)

        sqrt3 = 1.7320508075688772
        half_sqrt3 = 0.8660254037844386
        lane = tl.arange(0, BN)
        e_max_i64 = tl.full((), 0, dtype=tl.int64) + E_MAX
        e_tot_i64 = e_max_i64 * B
        e_base = fid.to(tl.int64) * e_max_i64
        out_base = b.to(tl.int64) * e_max_i64

        for base in range(lo, hi, BN):
            p = base + lane
            m = p < hi
            ep = e_base + p.to(tl.int64)
            env = tl.load(ENV_ptr + ep, mask=m, other=0.0)
            valid = m & (env > 0.0)
            r = tl.load(R_ptr + ep, mask=valid, other=1.0)
            ux = tl.load(U_ptr + ep * 3 + 0, mask=valid, other=0.0)
            uy = tl.load(U_ptr + ep * 3 + 1, mask=valid, other=0.0)
            uz = tl.load(U_ptr + ep * 3 + 2, mask=valid, other=0.0)
            pid = tl.load(PID_ptr + ep, mask=valid, other=0)

            # Bessel with widened |z| < 0.05 4-term Taylor expansion (computed ONCE per step when CACHE_EDGE=True!)
            z = r[:, None] * freqs[None, :]
            is_small = tl.abs(z) < 0.05
            safe_z = tl.where(is_small, 1.0, z)
            sin_z = tl.sin(z)
            inv_sz = 1.0 / safe_z
            z2 = z * z
            z4 = z2 * z2
            rbf = tl.where(
                valid[:, None],
                freqs[None, :] * tl.where(
                    is_small,
                    1.0 - z2 * (1.0 / 6.0) + z4 * (1.0 / 120.0) - (z4 * z2) * (1.0 / 5040.0),
                    sin_z * inv_sz,
                ),
                0.0,
            )

            gate = tl.dot(rbf, w1_g, allow_tf32=False)
            val = tl.dot(rbf, w1_v, allow_tf32=False)
            hid = tl.where(m24, (gate * tl.sigmoid(gate)) * val, 0.0)
            rad = tl.dot(hid, w2, allow_tf32=False)

            if CACHE_EDGE:
                cos_z = tl.cos(z)
                drbf_dr = tl.where(
                    valid[:, None],
                    (freqs[None, :] * freqs[None, :]) * tl.where(
                        is_small,
                        z * (-1.0 / 3.0 + z2 * (1.0 / 30.0) - z4 * (1.0 / 840.0)),
                        (safe_z * cos_z - sin_z) * (inv_sz * inv_sz),
                    ),
                    0.0,
                )
                out_ep = out_base + p.to(tl.int64)
                off16 = out_ep[:, None] * 16 + r16[None, :]
                off32 = out_ep[:, None] * 32 + r32[None, :]
                tl.store(EDGE_FWD_CACHE_ptr + off16, rbf, mask=m[:, None])
                tl.store(EDGE_FWD_CACHE_ptr + 16 * e_tot_i64 + off16, drbf_dr, mask=m[:, None])
                tl.store(EDGE_FWD_CACHE_ptr + 32 * e_tot_i64 + off16, tl.where(valid[:, None], cos_z, 0.0), mask=m[:, None])
                tl.store(EDGE_FWD_CACHE_ptr + 48 * e_tot_i64 + off16, tl.where(valid[:, None], freqs[None, :] * sin_z, 0.0), mask=m[:, None])
                tl.store(EDGE_FWD_CACHE_ptr + 64 * e_tot_i64 + off16, tl.where(valid[:, None], rad, 0.0), mask=m[:, None])
                tl.store(EDGE_FWD_CACHE_ptr + 80 * e_tot_i64 + off32, tl.where(valid[:, None] & m24, gate, 0.0), mask=m[:, None])
                tl.store(EDGE_FWD_CACHE_ptr + 112 * e_tot_i64 + off32, tl.where(valid[:, None] & m24, val, 0.0), mask=m[:, None])
                tl.store(EDGE_FWD_CACHE_ptr + 144 * e_tot_i64 + off32, tl.where(valid[:, None] & m24, hid, 0.0), mask=m[:, None])

            sc = tl.load(GAMMA_ptr + pid[:, None] * 16 + r16[None, :], mask=valid[:, None], other=0.0)
            sh = tl.load(BETA_ptr + pid[:, None] * 16 + r16[None, :], mask=valid[:, None], other=0.0)
            phi = (rad * sc + sh) * env[:, None]

            acc_s0 += tl.sum(phi, axis=0)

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
            acc_ang += tl.dot(h_t, phi * env[:, None], allow_tf32=False)

        inv_d0 = 1.0 / div0
        inv_dp = 1.0 / divp
        out_base = M_BUF_ptr + idx * 40
        tl.store(out_base + r16, acc_s0 * inv_d0, mask=r16 < 8)
        row_idx = r16[:, None]
        col_idx = r16[None, :]
        m_ang = (row_idx < 8) & (col_idx < 4)
        tl.store(out_base + 8 + row_idx * 4 + col_idx, acc_ang * inv_dp, mask=m_ang)

    # ==========================================================================
    # Kernel 3: InvariantReadout + Calibration Forward -> DESC [N, 70]
    # ==========================================================================
    @triton.jit
    def _train_readout_fwd_kernel(
        M_BUF_ptr,    # [N, 40] fp32 (normalized M0[8], M1[12], M2[20])
        B_DIV0_ptr,   # [N] fp32
        B_DIVP_ptr,   # [N] fp32
        B_ATYPE_ptr,  # [N] int32
        WA1_ptr,      # [4, 4] fp32
        WA2_ptr,      # [4, 4] fp32
        WP2_ptr,      # [4, 2] fp32
        T_ACT_ptr,    # [T_ACT, 8] fp32
        MEAN_ptr,     # [70] fp32
        INVSTD_ptr,   # [70] fp32
        DESC_ptr,     # [N, 70] fp32 OUTPUT
        N,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        mb = M_BUF_ptr + idx * 40
        div0 = tl.load(B_DIV0_ptr + idx, mask=m, other=0.5)
        divp = tl.load(B_DIVP_ptr + idx, mask=m, other=0.5)

        for c in tl.static_range(8):
            s_val = tl.load(mb + c, mask=m, other=0.0)
            tl.store(DESC_ptr + idx * 70 + c, (s_val - tl.load(MEAN_ptr + c)) * tl.load(INVSTD_ptr + c), mask=m)

        # M1 (3 x 4) -> V = M1 @ (WA1 + I)
        m1_00 = tl.load(mb + 8, mask=m, other=0.0);  m1_01 = tl.load(mb + 9, mask=m, other=0.0)
        m1_02 = tl.load(mb + 10, mask=m, other=0.0); m1_03 = tl.load(mb + 11, mask=m, other=0.0)
        m1_10 = tl.load(mb + 12, mask=m, other=0.0); m1_11 = tl.load(mb + 13, mask=m, other=0.0)
        m1_12 = tl.load(mb + 14, mask=m, other=0.0); m1_13 = tl.load(mb + 15, mask=m, other=0.0)
        m1_20 = tl.load(mb + 16, mask=m, other=0.0); m1_21 = tl.load(mb + 17, mask=m, other=0.0)
        m1_22 = tl.load(mb + 18, mask=m, other=0.0); m1_23 = tl.load(mb + 19, mask=m, other=0.0)

        a1_00 = tl.load(WA1_ptr + 0) + 1.0; a1_01 = tl.load(WA1_ptr + 1); a1_02 = tl.load(WA1_ptr + 2); a1_03 = tl.load(WA1_ptr + 3)
        a1_10 = tl.load(WA1_ptr + 4); a1_11 = tl.load(WA1_ptr + 5) + 1.0; a1_12 = tl.load(WA1_ptr + 6); a1_13 = tl.load(WA1_ptr + 7)
        a1_20 = tl.load(WA1_ptr + 8); a1_21 = tl.load(WA1_ptr + 9); a1_22 = tl.load(WA1_ptr + 10) + 1.0; a1_23 = tl.load(WA1_ptr + 11)
        a1_30 = tl.load(WA1_ptr + 12); a1_31 = tl.load(WA1_ptr + 13); a1_32 = tl.load(WA1_ptr + 14); a1_33 = tl.load(WA1_ptr + 15) + 1.0

        v0x = m1_00*a1_00 + m1_01*a1_10 + m1_02*a1_20 + m1_03*a1_30
        v1x = m1_00*a1_01 + m1_01*a1_11 + m1_02*a1_21 + m1_03*a1_31
        v2x = m1_00*a1_02 + m1_01*a1_12 + m1_02*a1_22 + m1_03*a1_32
        v3x = m1_00*a1_03 + m1_01*a1_13 + m1_02*a1_23 + m1_03*a1_33

        v0y = m1_10*a1_00 + m1_11*a1_10 + m1_12*a1_20 + m1_13*a1_30
        v1y = m1_10*a1_01 + m1_11*a1_11 + m1_12*a1_21 + m1_13*a1_31
        v2y = m1_10*a1_02 + m1_11*a1_12 + m1_12*a1_22 + m1_13*a1_32
        v3y = m1_10*a1_03 + m1_11*a1_13 + m1_12*a1_23 + m1_13*a1_33

        v0z = m1_20*a1_00 + m1_21*a1_10 + m1_22*a1_20 + m1_23*a1_30
        v1z = m1_20*a1_01 + m1_21*a1_11 + m1_22*a1_21 + m1_23*a1_31
        v2z = m1_20*a1_02 + m1_21*a1_12 + m1_22*a1_22 + m1_23*a1_32
        v3z = m1_20*a1_03 + m1_21*a1_13 + m1_22*a1_23 + m1_23*a1_33

        sqrt2 = 1.4142135623730951
        tl.store(DESC_ptr + idx * 70 + 8,  (v0x*v0x + v0y*v0y + v0z*v0z - tl.load(MEAN_ptr + 8))  * tl.load(INVSTD_ptr + 8),  mask=m)
        tl.store(DESC_ptr + idx * 70 + 9,  ((v0x*v1x + v0y*v1y + v0z*v1z)*sqrt2 - tl.load(MEAN_ptr + 9))  * tl.load(INVSTD_ptr + 9),  mask=m)
        tl.store(DESC_ptr + idx * 70 + 10, ((v0x*v2x + v0y*v2y + v0z*v2z)*sqrt2 - tl.load(MEAN_ptr + 10)) * tl.load(INVSTD_ptr + 10), mask=m)
        tl.store(DESC_ptr + idx * 70 + 11, ((v0x*v3x + v0y*v3y + v0z*v3z)*sqrt2 - tl.load(MEAN_ptr + 11)) * tl.load(INVSTD_ptr + 11), mask=m)
        tl.store(DESC_ptr + idx * 70 + 12, (v1x*v1x + v1y*v1y + v1z*v1z - tl.load(MEAN_ptr + 12)) * tl.load(INVSTD_ptr + 12), mask=m)
        tl.store(DESC_ptr + idx * 70 + 13, ((v1x*v2x + v1y*v2y + v1z*v2z)*sqrt2 - tl.load(MEAN_ptr + 13)) * tl.load(INVSTD_ptr + 13), mask=m)
        tl.store(DESC_ptr + idx * 70 + 14, ((v1x*v3x + v1y*v3y + v1z*v3z)*sqrt2 - tl.load(MEAN_ptr + 14)) * tl.load(INVSTD_ptr + 14), mask=m)
        tl.store(DESC_ptr + idx * 70 + 15, (v2x*v2x + v2y*v2y + v2z*v2z - tl.load(MEAN_ptr + 15)) * tl.load(INVSTD_ptr + 15), mask=m)
        tl.store(DESC_ptr + idx * 70 + 16, ((v2x*v3x + v2y*v3y + v2z*v3z)*sqrt2 - tl.load(MEAN_ptr + 16)) * tl.load(INVSTD_ptr + 16), mask=m)
        tl.store(DESC_ptr + idx * 70 + 17, (v3x*v3x + v3y*v3y + v3z*v3z - tl.load(MEAN_ptr + 17)) * tl.load(INVSTD_ptr + 17), mask=m)

        # M2 (5 x 4) -> T2 = M2 @ (WA2 + I), p,q = T2 @ WP2
        a2_00 = tl.load(WA2_ptr + 0) + 1.0; a2_01 = tl.load(WA2_ptr + 1); a2_02 = tl.load(WA2_ptr + 2); a2_03 = tl.load(WA2_ptr + 3)
        a2_10 = tl.load(WA2_ptr + 4); a2_11 = tl.load(WA2_ptr + 5) + 1.0; a2_12 = tl.load(WA2_ptr + 6); a2_13 = tl.load(WA2_ptr + 7)
        a2_20 = tl.load(WA2_ptr + 8); a2_21 = tl.load(WA2_ptr + 9); a2_22 = tl.load(WA2_ptr + 10) + 1.0; a2_23 = tl.load(WA2_ptr + 11)
        a2_30 = tl.load(WA2_ptr + 12); a2_31 = tl.load(WA2_ptr + 13); a2_32 = tl.load(WA2_ptr + 14); a2_33 = tl.load(WA2_ptr + 15) + 1.0

        wp_00 = tl.load(WP2_ptr + 0); wp_01 = tl.load(WP2_ptr + 1)
        wp_10 = tl.load(WP2_ptr + 2); wp_11 = tl.load(WP2_ptr + 3)
        wp_20 = tl.load(WP2_ptr + 4); wp_21 = tl.load(WP2_ptr + 5)
        wp_30 = tl.load(WP2_ptr + 6); wp_31 = tl.load(WP2_ptr + 7)

        g2_00 = tl.zeros([BLOCK], dtype=tl.float32); g2_01 = tl.zeros([BLOCK], dtype=tl.float32)
        g2_02 = tl.zeros([BLOCK], dtype=tl.float32); g2_03 = tl.zeros([BLOCK], dtype=tl.float32)
        g2_11 = tl.zeros([BLOCK], dtype=tl.float32); g2_12 = tl.zeros([BLOCK], dtype=tl.float32)
        g2_13 = tl.zeros([BLOCK], dtype=tl.float32); g2_22 = tl.zeros([BLOCK], dtype=tl.float32)
        g2_23 = tl.zeros([BLOCK], dtype=tl.float32); g2_33 = tl.zeros([BLOCK], dtype=tl.float32)

        r0 = tl.load(mb+20, mask=m, other=0.0); r1 = tl.load(mb+21, mask=m, other=0.0); r2 = tl.load(mb+22, mask=m, other=0.0); r3 = tl.load(mb+23, mask=m, other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        g2_00 += t0*t0; g2_01 += t0*t1; g2_02 += t0*t2; g2_03 += t0*t3; g2_11 += t1*t1; g2_12 += t1*t2; g2_13 += t1*t3; g2_22 += t2*t2; g2_23 += t2*t3; g2_33 += t3*t3
        p0 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q0 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31

        r0 = tl.load(mb+24, mask=m, other=0.0); r1 = tl.load(mb+25, mask=m, other=0.0); r2 = tl.load(mb+26, mask=m, other=0.0); r3 = tl.load(mb+27, mask=m, other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        g2_00 += t0*t0; g2_01 += t0*t1; g2_02 += t0*t2; g2_03 += t0*t3; g2_11 += t1*t1; g2_12 += t1*t2; g2_13 += t1*t3; g2_22 += t2*t2; g2_23 += t2*t3; g2_33 += t3*t3
        p1 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q1 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31

        r0 = tl.load(mb+28, mask=m, other=0.0); r1 = tl.load(mb+29, mask=m, other=0.0); r2 = tl.load(mb+30, mask=m, other=0.0); r3 = tl.load(mb+31, mask=m, other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        g2_00 += t0*t0; g2_01 += t0*t1; g2_02 += t0*t2; g2_03 += t0*t3; g2_11 += t1*t1; g2_12 += t1*t2; g2_13 += t1*t3; g2_22 += t2*t2; g2_23 += t2*t3; g2_33 += t3*t3
        p2 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q2 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31

        r0 = tl.load(mb+32, mask=m, other=0.0); r1 = tl.load(mb+33, mask=m, other=0.0); r2 = tl.load(mb+34, mask=m, other=0.0); r3 = tl.load(mb+35, mask=m, other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        g2_00 += t0*t0; g2_01 += t0*t1; g2_02 += t0*t2; g2_03 += t0*t3; g2_11 += t1*t1; g2_12 += t1*t2; g2_13 += t1*t3; g2_22 += t2*t2; g2_23 += t2*t3; g2_33 += t3*t3
        p3 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q3 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31

        r0 = tl.load(mb+36, mask=m, other=0.0); r1 = tl.load(mb+37, mask=m, other=0.0); r2 = tl.load(mb+38, mask=m, other=0.0); r3 = tl.load(mb+39, mask=m, other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        g2_00 += t0*t0; g2_01 += t0*t1; g2_02 += t0*t2; g2_03 += t0*t3; g2_11 += t1*t1; g2_12 += t1*t2; g2_13 += t1*t3; g2_22 += t2*t2; g2_23 += t2*t3; g2_33 += t3*t3
        p4 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q4 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31

        tl.store(DESC_ptr + idx * 70 + 18, (g2_00 - tl.load(MEAN_ptr + 18)) * tl.load(INVSTD_ptr + 18), mask=m)
        tl.store(DESC_ptr + idx * 70 + 19, (g2_01*sqrt2 - tl.load(MEAN_ptr + 19)) * tl.load(INVSTD_ptr + 19), mask=m)
        tl.store(DESC_ptr + idx * 70 + 20, (g2_02*sqrt2 - tl.load(MEAN_ptr + 20)) * tl.load(INVSTD_ptr + 20), mask=m)
        tl.store(DESC_ptr + idx * 70 + 21, (g2_03*sqrt2 - tl.load(MEAN_ptr + 21)) * tl.load(INVSTD_ptr + 21), mask=m)
        tl.store(DESC_ptr + idx * 70 + 22, (g2_11 - tl.load(MEAN_ptr + 22)) * tl.load(INVSTD_ptr + 22), mask=m)
        tl.store(DESC_ptr + idx * 70 + 23, (g2_12*sqrt2 - tl.load(MEAN_ptr + 23)) * tl.load(INVSTD_ptr + 23), mask=m)
        tl.store(DESC_ptr + idx * 70 + 24, (g2_13*sqrt2 - tl.load(MEAN_ptr + 24)) * tl.load(INVSTD_ptr + 24), mask=m)
        tl.store(DESC_ptr + idx * 70 + 25, (g2_22 - tl.load(MEAN_ptr + 25)) * tl.load(INVSTD_ptr + 25), mask=m)
        tl.store(DESC_ptr + idx * 70 + 26, (g2_23*sqrt2 - tl.load(MEAN_ptr + 26)) * tl.load(INVSTD_ptr + 26), mask=m)
        tl.store(DESC_ptr + idx * 70 + 27, (g2_33 - tl.load(MEAN_ptr + 27)) * tl.load(INVSTD_ptr + 27), mask=m)

        inv_s2 = 0.7071067811865475
        inv_s6 = 0.4082482904638631
        Q0_xy = p0*inv_s2; Q0_yz = p1*inv_s2; Q0_xz = p3*inv_s2
        Q0_xx = -p2*inv_s6 + p4*inv_s2; Q0_yy = -p2*inv_s6 - p4*inv_s2; Q0_zz = 2.0*p2*inv_s6
        Q1_xy = q0*inv_s2; Q1_yz = q1*inv_s2; Q1_xz = q3*inv_s2
        Q1_xx = -q2*inv_s6 + q4*inv_s2; Q1_yy = -q2*inv_s6 - q4*inv_s2; Q1_zz = 2.0*q2*inv_s6

        u00x = Q0_xx*v0x+Q0_xy*v0y+Q0_xz*v0z; u00y = Q0_xy*v0x+Q0_yy*v0y+Q0_yz*v0z; u00z = Q0_xz*v0x+Q0_yz*v0y+Q0_zz*v0z
        u01x = Q0_xx*v1x+Q0_xy*v1y+Q0_xz*v1z; u01y = Q0_xy*v1x+Q0_yy*v1y+Q0_yz*v1z; u01z = Q0_xz*v1x+Q0_yz*v1y+Q0_zz*v1z
        u02x = Q0_xx*v2x+Q0_xy*v2y+Q0_xz*v2z; u02y = Q0_xy*v2x+Q0_yy*v2y+Q0_yz*v2z; u02z = Q0_xz*v2x+Q0_yz*v2y+Q0_zz*v2z
        u03x = Q0_xx*v3x+Q0_xy*v3y+Q0_xz*v3z; u03y = Q0_xy*v3x+Q0_yy*v3y+Q0_yz*v3z; u03z = Q0_xz*v3x+Q0_yz*v3y+Q0_zz*v3z

        u10x = Q1_xx*v0x+Q1_xy*v0y+Q1_xz*v0z; u10y = Q1_xy*v0x+Q1_yy*v0y+Q1_yz*v0z; u10z = Q1_xz*v0x+Q1_yz*v0y+Q1_zz*v0z
        u11x = Q1_xx*v1x+Q1_xy*v1y+Q1_xz*v1z; u11y = Q1_xy*v1x+Q1_yy*v1y+Q1_yz*v1z; u11z = Q1_xz*v1x+Q1_yz*v1y+Q1_zz*v1z
        u12x = Q1_xx*v2x+Q1_xy*v2y+Q1_xz*v2z; u12y = Q1_xy*v2x+Q1_yy*v2y+Q1_yz*v2z; u12z = Q1_xz*v2x+Q1_yz*v2y+Q1_zz*v2z
        u13x = Q1_xx*v3x+Q1_xy*v3y+Q1_xz*v3z; u13y = Q1_xy*v3x+Q1_yy*v3y+Q1_yz*v3z; u13z = Q1_xz*v3x+Q1_yz*v3y+Q1_zz*v3z

        c112 = -0.4472135954999579
        c112_s2 = -0.6324555320336759
        tl.store(DESC_ptr + idx * 70 + 28, ((v0x*u00x + v0y*u00y + v0z*u00z)*c112    - tl.load(MEAN_ptr + 28)) * tl.load(INVSTD_ptr + 28), mask=m)
        tl.store(DESC_ptr + idx * 70 + 29, ((v0x*u10x + v0y*u10y + v0z*u10z)*c112    - tl.load(MEAN_ptr + 29)) * tl.load(INVSTD_ptr + 29), mask=m)
        tl.store(DESC_ptr + idx * 70 + 30, ((v0x*u01x + v0y*u01y + v0z*u01z)*c112_s2 - tl.load(MEAN_ptr + 30)) * tl.load(INVSTD_ptr + 30), mask=m)
        tl.store(DESC_ptr + idx * 70 + 31, ((v0x*u11x + v0y*u11y + v0z*u11z)*c112_s2 - tl.load(MEAN_ptr + 31)) * tl.load(INVSTD_ptr + 31), mask=m)
        tl.store(DESC_ptr + idx * 70 + 32, ((v0x*u02x + v0y*u02y + v0z*u02z)*c112_s2 - tl.load(MEAN_ptr + 32)) * tl.load(INVSTD_ptr + 32), mask=m)
        tl.store(DESC_ptr + idx * 70 + 33, ((v0x*u12x + v0y*u12y + v0z*u12z)*c112_s2 - tl.load(MEAN_ptr + 33)) * tl.load(INVSTD_ptr + 33), mask=m)
        tl.store(DESC_ptr + idx * 70 + 34, ((v0x*u03x + v0y*u03y + v0z*u03z)*c112_s2 - tl.load(MEAN_ptr + 34)) * tl.load(INVSTD_ptr + 34), mask=m)
        tl.store(DESC_ptr + idx * 70 + 35, ((v0x*u13x + v0y*u13y + v0z*u13z)*c112_s2 - tl.load(MEAN_ptr + 35)) * tl.load(INVSTD_ptr + 35), mask=m)
        tl.store(DESC_ptr + idx * 70 + 36, ((v1x*u01x + v1y*u01y + v1z*u01z)*c112    - tl.load(MEAN_ptr + 36)) * tl.load(INVSTD_ptr + 36), mask=m)
        tl.store(DESC_ptr + idx * 70 + 37, ((v1x*u11x + v1y*u11y + v1z*u11z)*c112    - tl.load(MEAN_ptr + 37)) * tl.load(INVSTD_ptr + 37), mask=m)
        tl.store(DESC_ptr + idx * 70 + 38, ((v1x*u02x + v1y*u02y + v1z*u02z)*c112_s2 - tl.load(MEAN_ptr + 38)) * tl.load(INVSTD_ptr + 38), mask=m)
        tl.store(DESC_ptr + idx * 70 + 39, ((v1x*u12x + v1y*u12y + v1z*u12z)*c112_s2 - tl.load(MEAN_ptr + 39)) * tl.load(INVSTD_ptr + 39), mask=m)
        tl.store(DESC_ptr + idx * 70 + 40, ((v1x*u03x + v1y*u03y + v1z*u03z)*c112_s2 - tl.load(MEAN_ptr + 40)) * tl.load(INVSTD_ptr + 40), mask=m)
        tl.store(DESC_ptr + idx * 70 + 41, ((v1x*u13x + v1y*u13y + v1z*u13z)*c112_s2 - tl.load(MEAN_ptr + 41)) * tl.load(INVSTD_ptr + 41), mask=m)
        tl.store(DESC_ptr + idx * 70 + 42, ((v2x*u02x + v2y*u02y + v2z*u02z)*c112    - tl.load(MEAN_ptr + 42)) * tl.load(INVSTD_ptr + 42), mask=m)
        tl.store(DESC_ptr + idx * 70 + 43, ((v2x*u12x + v2y*u12y + v2z*u12z)*c112    - tl.load(MEAN_ptr + 43)) * tl.load(INVSTD_ptr + 43), mask=m)
        tl.store(DESC_ptr + idx * 70 + 44, ((v2x*u03x + v2y*u03y + v2z*u03z)*c112_s2 - tl.load(MEAN_ptr + 44)) * tl.load(INVSTD_ptr + 44), mask=m)
        tl.store(DESC_ptr + idx * 70 + 45, ((v2x*u13x + v2y*u13y + v2z*u13z)*c112_s2 - tl.load(MEAN_ptr + 45)) * tl.load(INVSTD_ptr + 45), mask=m)
        tl.store(DESC_ptr + idx * 70 + 46, ((v3x*u03x + v3y*u03y + v3z*u03z)*c112    - tl.load(MEAN_ptr + 46)) * tl.load(INVSTD_ptr + 46), mask=m)
        tl.store(DESC_ptr + idx * 70 + 47, ((v3x*u13x + v3y*u13y + v3z*u13z)*c112    - tl.load(MEAN_ptr + 47)) * tl.load(INVSTD_ptr + 47), mask=m)

        c1 = 0.23904572186687872
        c2 = 0.20701966780270625
        sqrt3 = 1.7320508075688772
        b222_0 = c1 * (3.0*(p0*p0 + p4*p4 - 0.5*(p1*p1 + p3*p3))*p2 - p2*p2*p2) + c2 * (3.0*(p1*p1 - p3*p3)*p4 - 6.0*p0*p1*p3)
        b222_1 = (c1 * ((p0*p0 + p4*p4 - 0.5*(p1*p1 + p3*p3))*q2 + 2.0*(p0*q0 + p4*q4 - 0.5*(p1*q1 + p3*q3))*p2 - p2*p2*q2)
                + c2 * ((p1*p1 - p3*p3)*q4 + 2.0*(p1*q1 - p3*q3)*p4 - 2.0*(p0*(p1*q3 + p3*q1) + q0*p1*p3))) * sqrt3
        b222_2 = (c1 * ((q0*q0 + q4*q4 - 0.5*(q1*q1 + q3*q3))*p2 + 2.0*(q0*p0 + q4*p4 - 0.5*(q1*p1 + q3*p3))*q2 - q2*q2*p2)
                + c2 * ((q1*q1 - q3*q3)*p4 + 2.0*(q1*p1 - q3*p3)*q4 - 2.0*(q0*(q1*p3 + q3*p1) + p0*q1*q3))) * sqrt3
        b222_3 = c1 * (3.0*(q0*q0 + q4*q4 - 0.5*(q1*q1 + q3*q3))*q2 - q2*q2*q2) + c2 * (3.0*(q1*q1 - q3*q3)*q4 - 6.0*q0*q1*q3)

        tl.store(DESC_ptr + idx * 70 + 48, (b222_0 - tl.load(MEAN_ptr + 48)) * tl.load(INVSTD_ptr + 48), mask=m)
        tl.store(DESC_ptr + idx * 70 + 49, (b222_1 - tl.load(MEAN_ptr + 49)) * tl.load(INVSTD_ptr + 49), mask=m)
        tl.store(DESC_ptr + idx * 70 + 50, (b222_2 - tl.load(MEAN_ptr + 50)) * tl.load(INVSTD_ptr + 50), mask=m)
        tl.store(DESC_ptr + idx * 70 + 51, (b222_3 - tl.load(MEAN_ptr + 51)) * tl.load(INVSTD_ptr + 51), mask=m)

        tl.store(DESC_ptr + idx * 70 + 52, (u00x*u00x + u00y*u00y + u00z*u00z - tl.load(MEAN_ptr + 52)) * tl.load(INVSTD_ptr + 52), mask=m)
        tl.store(DESC_ptr + idx * 70 + 53, (u01x*u01x + u01y*u01y + u01z*u01z - tl.load(MEAN_ptr + 53)) * tl.load(INVSTD_ptr + 53), mask=m)
        tl.store(DESC_ptr + idx * 70 + 54, (u02x*u02x + u02y*u02y + u02z*u02z - tl.load(MEAN_ptr + 54)) * tl.load(INVSTD_ptr + 54), mask=m)
        tl.store(DESC_ptr + idx * 70 + 55, (u03x*u03x + u03y*u03y + u03z*u03z - tl.load(MEAN_ptr + 55)) * tl.load(INVSTD_ptr + 55), mask=m)
        tl.store(DESC_ptr + idx * 70 + 56, (u10x*u10x + u10y*u10y + u10z*u10z - tl.load(MEAN_ptr + 56)) * tl.load(INVSTD_ptr + 56), mask=m)
        tl.store(DESC_ptr + idx * 70 + 57, (u11x*u11x + u11y*u11y + u11z*u11z - tl.load(MEAN_ptr + 57)) * tl.load(INVSTD_ptr + 57), mask=m)
        tl.store(DESC_ptr + idx * 70 + 58, (u12x*u12x + u12y*u12y + u12z*u12z - tl.load(MEAN_ptr + 58)) * tl.load(INVSTD_ptr + 58), mask=m)
        tl.store(DESC_ptr + idx * 70 + 59, (u13x*u13x + u13y*u13y + u13z*u13z - tl.load(MEAN_ptr + 59)) * tl.load(INVSTD_ptr + 59), mask=m)

        tl.store(DESC_ptr + idx * 70 + 60, (div0 - tl.load(MEAN_ptr + 60)) * tl.load(INVSTD_ptr + 60), mask=m)
        tl.store(DESC_ptr + idx * 70 + 61, (divp - tl.load(MEAN_ptr + 61)) * tl.load(INVSTD_ptr + 61), mask=m)
        ti = tl.load(B_ATYPE_ptr + idx, mask=m, other=0)
        for c in tl.static_range(8):
            te = tl.load(T_ACT_ptr + ti * 8 + c, mask=m, other=0.0)
            tl.store(DESC_ptr + idx * 70 + 62 + c, (te - tl.load(MEAN_ptr + 62 + c)) * tl.load(INVSTD_ptr + 62 + c), mask=m)

    # ==========================================================================
    # Kernel 4: FittingNet Forward + 1st-Order Backward + Save Z0, Z1, Z2
    # ==========================================================================
    @triton.jit
    def _train_fitting_fwd_bwd1_kernel(
        DESC_ptr,      # [N, 70] fp32
        B_ATYPE_ptr,   # [N] int32
        B_AMASK_ptr,   # [N] fp32
        W0_ptr,        # [128, 128] fp32
        B0_ptr,        # [128] fp32
        W1_ptr,        # [128, 128] fp32
        B1_ptr,        # [128] fp32
        W2_ptr,        # [128, 128] fp32
        B2_ptr,        # [128] fp32
        W3_ptr,        # [128] fp32
        B3_ptr,        # [1] fp32
        OUT_BIAS_ptr,  # [T_ACT] fp64
        ATOM_E_ptr,    # [N] fp64 OUTPUT
        G_DESC1_ptr,   # [N, 70] fp32 OUTPUT
        Z0_ptr,        # [N, 96] fp32 OUTPUT (if SAVE_CACHE)
        Z1_ptr,        # [N, 96] fp32 OUTPUT (if SAVE_CACHE)
        Z2_ptr,        # [N, 96] fp32 OUTPUT (if SAVE_CACHE)
        N,
        BM: tl.constexpr,
        SAVE_CACHE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        m_row = rows < N
        c128 = tl.arange(0, 128)
        m70 = c128 < 70
        m96 = c128 < 96

        amask = tl.load(B_AMASK_ptr + rows, mask=m_row, other=0.0)
        x0 = tl.load(DESC_ptr + rows[:, None] * 70 + c128[None, :], mask=m_row[:, None] & m70[None, :], other=0.0)

        w0 = tl.load(W0_ptr + c128[:, None] * 128 + c128[None, :])
        b0 = tl.load(B0_ptr + c128)
        z0 = tl.dot(x0, w0, allow_tf32=False) + b0[None, :]
        s0 = tl.sigmoid(z0)
        h0 = tl.where(m96[None, :], z0 * s0, 0.0)

        w1 = tl.load(W1_ptr + c128[:, None] * 128 + c128[None, :])
        b1 = tl.load(B1_ptr + c128)
        z1 = tl.dot(h0, w1, allow_tf32=False) + b1[None, :]
        s1 = tl.sigmoid(z1)
        h1 = tl.where(m96[None, :], z1 * s1 + h0, 0.0)

        w2 = tl.load(W2_ptr + c128[:, None] * 128 + c128[None, :])
        b2 = tl.load(B2_ptr + c128)
        z2 = tl.dot(h1, w2, allow_tf32=False) + b2[None, :]
        s2 = tl.sigmoid(z2)
        h2 = tl.where(m96[None, :], z2 * s2 + h1, 0.0)

        if SAVE_CACHE:
            tl.store(Z0_ptr + rows[:, None] * 96 + c128[None, :], z0, mask=m_row[:, None] & m96[None, :])
            tl.store(Z1_ptr + rows[:, None] * 96 + c128[None, :], z1, mask=m_row[:, None] & m96[None, :])
            tl.store(Z2_ptr + rows[:, None] * 96 + c128[None, :], z2, mask=m_row[:, None] & m96[None, :])

        w3 = tl.load(W3_ptr + c128)
        b3 = tl.load(B3_ptr)
        y = tl.sum(h2 * w3[None, :], axis=1) + b3
        ti = tl.load(B_ATYPE_ptr + rows, mask=m_row, other=0)
        ob = tl.load(OUT_BIAS_ptr + ti, mask=m_row, other=0.0)
        tl.store(ATOM_E_ptr + rows, (y.to(tl.float64) + ob) * amask.to(tl.float64), mask=m_row)

        gh2 = tl.where(m_row[:, None] & m96[None, :], w3[None, :] * amask[:, None], 0.0)
        gz2 = gh2 * (s2 * (1.0 + z2 * (1.0 - s2)))
        gh1 = tl.where(m96[None, :], tl.dot(gz2, tl.trans(w2), allow_tf32=False) + gh2, 0.0)

        gz1 = gh1 * (s1 * (1.0 + z1 * (1.0 - s1)))
        gh0 = tl.where(m96[None, :], tl.dot(gz1, tl.trans(w1), allow_tf32=False) + gh1, 0.0)

        gz0 = gh0 * (s0 * (1.0 + z0 * (1.0 - s0)))
        gx0 = tl.dot(gz0, tl.trans(w0), allow_tf32=False)
        tl.store(G_DESC1_ptr + rows[:, None] * 70 + c128[None, :], gx0, mask=m_row[:, None] & m70[None, :])

    # ==========================================================================
    # Kernel 5: Readout 1st-Order Backward -> G_RED1 [N, 42]
    # ==========================================================================
    @triton.jit
    def _train_readout_bwd1_kernel(
        M_BUF_ptr,    # [N, 40] fp32
        B_DIV0_ptr,   # [N] fp32
        B_DIVP_ptr,   # [N] fp32
        B_AMASK_ptr,  # [N] fp32
        G_DESC1_ptr,  # [N, 70] fp32
        WA1_ptr,      # [4, 4] fp32
        WA2_ptr,      # [4, 4] fp32
        WP2_ptr,      # [4, 2] fp32
        INVSTD_ptr,   # [70] fp32
        G_RED1_ptr,   # [N, 42] fp32 OUTPUT (g_d0, g_dp, g_R0[8], g_Rang[32])
        N,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        mb = M_BUF_ptr + idx * 40
        gb = G_DESC1_ptr + idx * 70
        ob = G_RED1_ptr + idx * 42

        amask = tl.load(B_AMASK_ptr + idx, mask=m, other=0.0)
        inv_d0 = 1.0 / tl.load(B_DIV0_ptr + idx, mask=m, other=0.5)
        inv_dp = 1.0 / tl.load(B_DIVP_ptr + idx, mask=m, other=0.5)

        g_d0_from_m0 = tl.zeros([BLOCK], dtype=tl.float32)
        for c in tl.static_range(8):
            m0_c = tl.load(mb + c, mask=m, other=0.0)
            gm0_c = tl.load(gb + c, mask=m, other=0.0) * tl.load(INVSTD_ptr + c) * amask
            tl.store(ob + 2 + c, gm0_c * inv_d0, mask=m)
            g_d0_from_m0 += gm0_c * m0_c

        g_div0 = tl.load(gb + 60, mask=m, other=0.0) * tl.load(INVSTD_ptr + 60) * amask
        g_divp = tl.load(gb + 61, mask=m, other=0.0) * tl.load(INVSTD_ptr + 61) * amask
        tl.store(ob + 0, (g_div0 - g_d0_from_m0 * inv_d0) * (0.5 * inv_d0), mask=m)

        m1_00 = tl.load(mb + 8, mask=m, other=0.0);  m1_01 = tl.load(mb + 9, mask=m, other=0.0)
        m1_02 = tl.load(mb + 10, mask=m, other=0.0); m1_03 = tl.load(mb + 11, mask=m, other=0.0)
        m1_10 = tl.load(mb + 12, mask=m, other=0.0); m1_11 = tl.load(mb + 13, mask=m, other=0.0)
        m1_12 = tl.load(mb + 14, mask=m, other=0.0); m1_13 = tl.load(mb + 15, mask=m, other=0.0)
        m1_20 = tl.load(mb + 16, mask=m, other=0.0); m1_21 = tl.load(mb + 17, mask=m, other=0.0)
        m1_22 = tl.load(mb + 18, mask=m, other=0.0); m1_23 = tl.load(mb + 19, mask=m, other=0.0)

        a1_00 = tl.load(WA1_ptr + 0) + 1.0; a1_01 = tl.load(WA1_ptr + 1); a1_02 = tl.load(WA1_ptr + 2); a1_03 = tl.load(WA1_ptr + 3)
        a1_10 = tl.load(WA1_ptr + 4); a1_11 = tl.load(WA1_ptr + 5) + 1.0; a1_12 = tl.load(WA1_ptr + 6); a1_13 = tl.load(WA1_ptr + 7)
        a1_20 = tl.load(WA1_ptr + 8); a1_21 = tl.load(WA1_ptr + 9); a1_22 = tl.load(WA1_ptr + 10) + 1.0; a1_23 = tl.load(WA1_ptr + 11)
        a1_30 = tl.load(WA1_ptr + 12); a1_31 = tl.load(WA1_ptr + 13); a1_32 = tl.load(WA1_ptr + 14); a1_33 = tl.load(WA1_ptr + 15) + 1.0

        v0x = m1_00*a1_00+m1_01*a1_10+m1_02*a1_20+m1_03*a1_30
        v1x = m1_00*a1_01+m1_01*a1_11+m1_02*a1_21+m1_03*a1_31
        v2x = m1_00*a1_02+m1_01*a1_12+m1_02*a1_22+m1_03*a1_32
        v3x = m1_00*a1_03+m1_01*a1_13+m1_02*a1_23+m1_03*a1_33
        v0y = m1_10*a1_00+m1_11*a1_10+m1_12*a1_20+m1_13*a1_30
        v1y = m1_10*a1_01+m1_11*a1_11+m1_12*a1_21+m1_13*a1_31
        v2y = m1_10*a1_02+m1_11*a1_12+m1_12*a1_22+m1_13*a1_32
        v3y = m1_10*a1_03+m1_11*a1_13+m1_12*a1_23+m1_13*a1_33
        v0z = m1_20*a1_00+m1_21*a1_10+m1_22*a1_20+m1_23*a1_30
        v1z = m1_20*a1_01+m1_21*a1_11+m1_22*a1_21+m1_23*a1_31
        v2z = m1_20*a1_02+m1_21*a1_12+m1_22*a1_22+m1_23*a1_32
        v3z = m1_20*a1_03+m1_21*a1_13+m1_22*a1_23+m1_23*a1_33

        a2_00 = tl.load(WA2_ptr + 0) + 1.0; a2_01 = tl.load(WA2_ptr + 1); a2_02 = tl.load(WA2_ptr + 2); a2_03 = tl.load(WA2_ptr + 3)
        a2_10 = tl.load(WA2_ptr + 4); a2_11 = tl.load(WA2_ptr + 5) + 1.0; a2_12 = tl.load(WA2_ptr + 6); a2_13 = tl.load(WA2_ptr + 7)
        a2_20 = tl.load(WA2_ptr + 8); a2_21 = tl.load(WA2_ptr + 9); a2_22 = tl.load(WA2_ptr + 10) + 1.0; a2_23 = tl.load(WA2_ptr + 11)
        a2_30 = tl.load(WA2_ptr + 12); a2_31 = tl.load(WA2_ptr + 13); a2_32 = tl.load(WA2_ptr + 14); a2_33 = tl.load(WA2_ptr + 15) + 1.0

        wp_00 = tl.load(WP2_ptr + 0); wp_01 = tl.load(WP2_ptr + 1)
        wp_10 = tl.load(WP2_ptr + 2); wp_11 = tl.load(WP2_ptr + 3)
        wp_20 = tl.load(WP2_ptr + 4); wp_21 = tl.load(WP2_ptr + 5)
        wp_30 = tl.load(WP2_ptr + 6); wp_31 = tl.load(WP2_ptr + 7)

        r0 = tl.load(mb+20, mask=m, other=0.0); r1 = tl.load(mb+21, mask=m, other=0.0); r2 = tl.load(mb+22, mask=m, other=0.0); r3 = tl.load(mb+23, mask=m, other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        p0 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q0 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31

        r0 = tl.load(mb+24, mask=m, other=0.0); r1 = tl.load(mb+25, mask=m, other=0.0); r2 = tl.load(mb+26, mask=m, other=0.0); r3 = tl.load(mb+27, mask=m, other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        p1 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q1 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31

        r0 = tl.load(mb+28, mask=m, other=0.0); r1 = tl.load(mb+29, mask=m, other=0.0); r2 = tl.load(mb+30, mask=m, other=0.0); r3 = tl.load(mb+31, mask=m, other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        p2 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q2 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31

        r0 = tl.load(mb+32, mask=m, other=0.0); r1 = tl.load(mb+33, mask=m, other=0.0); r2 = tl.load(mb+34, mask=m, other=0.0); r3 = tl.load(mb+35, mask=m, other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        p3 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q3 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31

        r0 = tl.load(mb+36, mask=m, other=0.0); r1 = tl.load(mb+37, mask=m, other=0.0); r2 = tl.load(mb+38, mask=m, other=0.0); r3 = tl.load(mb+39, mask=m, other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        p4 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q4 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31

        inv_s2 = 0.7071067811865475
        inv_s6 = 0.4082482904638631
        Q0_xy = p0*inv_s2; Q0_yz = p1*inv_s2; Q0_xz = p3*inv_s2
        Q0_xx = -p2*inv_s6 + p4*inv_s2; Q0_yy = -p2*inv_s6 - p4*inv_s2; Q0_zz = 2.0*p2*inv_s6
        Q1_xy = q0*inv_s2; Q1_yz = q1*inv_s2; Q1_xz = q3*inv_s2
        Q1_xx = -q2*inv_s6 + q4*inv_s2; Q1_yy = -q2*inv_s6 - q4*inv_s2; Q1_zz = 2.0*q2*inv_s6

        u00x = Q0_xx*v0x+Q0_xy*v0y+Q0_xz*v0z; u00y = Q0_xy*v0x+Q0_yy*v0y+Q0_yz*v0z; u00z = Q0_xz*v0x+Q0_yz*v0y+Q0_zz*v0z
        u01x = Q0_xx*v1x+Q0_xy*v1y+Q0_xz*v1z; u01y = Q0_xy*v1x+Q0_yy*v1y+Q0_yz*v1z; u01z = Q0_xz*v1x+Q0_yz*v1y+Q0_zz*v1z
        u02x = Q0_xx*v2x+Q0_xy*v2y+Q0_xz*v2z; u02y = Q0_xy*v2x+Q0_yy*v2y+Q0_yz*v2z; u02z = Q0_xz*v2x+Q0_yz*v2y+Q0_zz*v2z
        u03x = Q0_xx*v3x+Q0_xy*v3y+Q0_xz*v3z; u03y = Q0_xy*v3x+Q0_yy*v3y+Q0_yz*v3z; u03z = Q0_xz*v3x+Q0_yz*v3y+Q0_zz*v3z

        u10x = Q1_xx*v0x+Q1_xy*v0y+Q1_xz*v0z; u10y = Q1_xy*v0x+Q1_yy*v0y+Q1_yz*v0z; u10z = Q1_xz*v0x+Q1_yz*v0y+Q1_zz*v0z
        u11x = Q1_xx*v1x+Q1_xy*v1y+Q1_xz*v1z; u11y = Q1_xy*v1x+Q1_yy*v1y+Q1_yz*v1z; u11z = Q1_xz*v1x+Q1_yz*v1y+Q1_zz*v1z
        u12x = Q1_xx*v2x+Q1_xy*v2y+Q1_xz*v2z; u12y = Q1_xy*v2x+Q1_yy*v2y+Q1_yz*v2z; u12z = Q1_xz*v2x+Q1_yz*v2y+Q1_zz*v2z
        u13x = Q1_xx*v3x+Q1_xy*v3y+Q1_xz*v3z; u13y = Q1_xy*v3x+Q1_yy*v3y+Q1_yz*v3z; u13z = Q1_xz*v3x+Q1_yz*v3y+Q1_zz*v3z

        c112 = -0.4472135954999579
        c112_s2 = -0.6324555320336759
        s0_00 = tl.load(gb+28,mask=m,other=0.0)*tl.load(INVSTD_ptr+28)*c112*amask
        s1_00 = tl.load(gb+29,mask=m,other=0.0)*tl.load(INVSTD_ptr+29)*c112*amask
        s0_01 = tl.load(gb+30,mask=m,other=0.0)*tl.load(INVSTD_ptr+30)*c112_s2*amask
        s1_01 = tl.load(gb+31,mask=m,other=0.0)*tl.load(INVSTD_ptr+31)*c112_s2*amask
        s0_02 = tl.load(gb+32,mask=m,other=0.0)*tl.load(INVSTD_ptr+32)*c112_s2*amask
        s1_02 = tl.load(gb+33,mask=m,other=0.0)*tl.load(INVSTD_ptr+33)*c112_s2*amask
        s0_03 = tl.load(gb+34,mask=m,other=0.0)*tl.load(INVSTD_ptr+34)*c112_s2*amask
        s1_03 = tl.load(gb+35,mask=m,other=0.0)*tl.load(INVSTD_ptr+35)*c112_s2*amask
        s0_11 = tl.load(gb+36,mask=m,other=0.0)*tl.load(INVSTD_ptr+36)*c112*amask
        s1_11 = tl.load(gb+37,mask=m,other=0.0)*tl.load(INVSTD_ptr+37)*c112*amask
        s0_12 = tl.load(gb+38,mask=m,other=0.0)*tl.load(INVSTD_ptr+38)*c112_s2*amask
        s1_12 = tl.load(gb+39,mask=m,other=0.0)*tl.load(INVSTD_ptr+39)*c112_s2*amask
        s0_13 = tl.load(gb+40,mask=m,other=0.0)*tl.load(INVSTD_ptr+40)*c112_s2*amask
        s1_13 = tl.load(gb+41,mask=m,other=0.0)*tl.load(INVSTD_ptr+41)*c112_s2*amask
        s0_22 = tl.load(gb+42,mask=m,other=0.0)*tl.load(INVSTD_ptr+42)*c112*amask
        s1_22 = tl.load(gb+43,mask=m,other=0.0)*tl.load(INVSTD_ptr+43)*c112*amask
        s0_23 = tl.load(gb+44,mask=m,other=0.0)*tl.load(INVSTD_ptr+44)*c112_s2*amask
        s1_23 = tl.load(gb+45,mask=m,other=0.0)*tl.load(INVSTD_ptr+45)*c112_s2*amask
        s0_33 = tl.load(gb+46,mask=m,other=0.0)*tl.load(INVSTD_ptr+46)*c112*amask
        s1_33 = tl.load(gb+47,mask=m,other=0.0)*tl.load(INVSTD_ptr+47)*c112*amask

        gq00 = 2.0*tl.load(gb+52,mask=m,other=0.0)*tl.load(INVSTD_ptr+52)*amask
        gq01 = 2.0*tl.load(gb+53,mask=m,other=0.0)*tl.load(INVSTD_ptr+53)*amask
        gq02 = 2.0*tl.load(gb+54,mask=m,other=0.0)*tl.load(INVSTD_ptr+54)*amask
        gq03 = 2.0*tl.load(gb+55,mask=m,other=0.0)*tl.load(INVSTD_ptr+55)*amask
        gq10 = 2.0*tl.load(gb+56,mask=m,other=0.0)*tl.load(INVSTD_ptr+56)*amask
        gq11 = 2.0*tl.load(gb+57,mask=m,other=0.0)*tl.load(INVSTD_ptr+57)*amask
        gq12 = 2.0*tl.load(gb+58,mask=m,other=0.0)*tl.load(INVSTD_ptr+58)*amask
        gq13 = 2.0*tl.load(gb+59,mask=m,other=0.0)*tl.load(INVSTD_ptr+59)*amask

        gu00x = s0_00*v0x + gq00*u00x; gu00y = s0_00*v0y + gq00*u00y; gu00z = s0_00*v0z + gq00*u00z
        gu01x = s0_01*v0x + s0_11*v1x + gq01*u01x; gu01y = s0_01*v0y + s0_11*v1y + gq01*u01y; gu01z = s0_01*v0z + s0_11*v1z + gq01*u01z
        gu02x = s0_02*v0x + s0_12*v1x + s0_22*v2x + gq02*u02x; gu02y = s0_02*v0y + s0_12*v1y + s0_22*v2y + gq02*u02y; gu02z = s0_02*v0z + s0_12*v1z + s0_22*v2z + gq02*u02z
        gu03x = s0_03*v0x + s0_13*v1x + s0_23*v2x + s0_33*v3x + gq03*u03x; gu03y = s0_03*v0y + s0_13*v1y + s0_23*v2y + s0_33*v3y + gq03*u03y; gu03z = s0_03*v0z + s0_13*v1z + s0_23*v2z + s0_33*v3z + gq03*u03z

        gu10x = s1_00*v0x + gq10*u10x; gu10y = s1_00*v0y + gq10*u10y; gu10z = s1_00*v0z + gq10*u10z
        gu11x = s1_01*v0x + s1_11*v1x + gq11*u11x; gu11y = s1_01*v0y + s1_11*v1y + gq11*u11y; gu11z = s1_01*v0z + s1_11*v1z + gq11*u11z
        gu12x = s1_02*v0x + s1_12*v1x + s1_22*v2x + gq12*u12x; gu12y = s1_02*v0y + s1_12*v1y + s1_22*v2y + gq12*u12y; gu12z = s1_02*v0z + s1_12*v1z + s1_22*v2z + gq12*u12z
        gu13x = s1_03*v0x + s1_13*v1x + s1_23*v2x + s1_33*v3x + gq13*u13x; gu13y = s1_03*v0y + s1_13*v1y + s1_23*v2y + s1_33*v3y + gq13*u13y; gu13z = s1_03*v0z + s1_13*v1z + s1_23*v2z + s1_33*v3z + gq13*u13z

        sqrt2 = 1.4142135623730951
        gg1_00 = 2.0*tl.load(gb+8,mask=m,other=0.0)*tl.load(INVSTD_ptr+8)*amask
        gg1_01 = sqrt2*tl.load(gb+9,mask=m,other=0.0)*tl.load(INVSTD_ptr+9)*amask
        gg1_02 = sqrt2*tl.load(gb+10,mask=m,other=0.0)*tl.load(INVSTD_ptr+10)*amask
        gg1_03 = sqrt2*tl.load(gb+11,mask=m,other=0.0)*tl.load(INVSTD_ptr+11)*amask
        gg1_11 = 2.0*tl.load(gb+12,mask=m,other=0.0)*tl.load(INVSTD_ptr+12)*amask
        gg1_12 = sqrt2*tl.load(gb+13,mask=m,other=0.0)*tl.load(INVSTD_ptr+13)*amask
        gg1_13 = sqrt2*tl.load(gb+14,mask=m,other=0.0)*tl.load(INVSTD_ptr+14)*amask
        gg1_22 = 2.0*tl.load(gb+15,mask=m,other=0.0)*tl.load(INVSTD_ptr+15)*amask
        gg1_23 = sqrt2*tl.load(gb+16,mask=m,other=0.0)*tl.load(INVSTD_ptr+16)*amask
        gg1_33 = 2.0*tl.load(gb+17,mask=m,other=0.0)*tl.load(INVSTD_ptr+17)*amask

        gv0x = (gg1_00*v0x+gg1_01*v1x+gg1_02*v2x+gg1_03*v3x + s0_00*u00x+s0_01*u01x+s0_02*u02x+s0_03*u03x
              + s1_00*u10x+s1_01*u11x+s1_02*u12x+s1_03*u13x + Q0_xx*gu00x+Q0_xy*gu00y+Q0_xz*gu00z + Q1_xx*gu10x+Q1_xy*gu10y+Q1_xz*gu10z)
        gv0y = (gg1_00*v0y+gg1_01*v1y+gg1_02*v2y+gg1_03*v3y + s0_00*u00y+s0_01*u01y+s0_02*u02y+s0_03*u03y
              + s1_00*u10y+s1_01*u11y+s1_02*u12y+s1_03*u13y + Q0_xy*gu00x+Q0_yy*gu00y+Q0_yz*gu00z + Q1_xy*gu10x+Q1_yy*gu10y+Q1_yz*gu10z)
        gv0z = (gg1_00*v0z+gg1_01*v1z+gg1_02*v2z+gg1_03*v3z + s0_00*u00z+s0_01*u01z+s0_02*u02z+s0_03*u03z
              + s1_00*u10z+s1_01*u11z+s1_02*u12z+s1_03*u13z + Q0_xz*gu00x+Q0_yz*gu00y+Q0_zz*gu00z + Q1_xz*gu10x+Q1_yz*gu10y+Q1_zz*gu10z)

        gv1x = (gg1_01*v0x+gg1_11*v1x+gg1_12*v2x+gg1_13*v3x + s0_11*u01x+s0_12*u02x+s0_13*u03x
              + s1_11*u11x+s1_12*u12x+s1_13*u13x + Q0_xx*gu01x+Q0_xy*gu01y+Q0_xz*gu01z + Q1_xx*gu11x+Q1_xy*gu11y+Q1_xz*gu11z)
        gv1y = (gg1_01*v0y+gg1_11*v1y+gg1_12*v2y+gg1_13*v3y + s0_11*u01y+s0_12*u02y+s0_13*u03y
              + s1_11*u11y+s1_12*u12y+s1_13*u13y + Q0_xy*gu01x+Q0_yy*gu01y+Q0_yz*gu01z + Q1_xy*gu11x+Q1_yy*gu11y+Q1_yz*gu11z)
        gv1z = (gg1_01*v0z+gg1_11*v1z+gg1_12*v2z+gg1_13*v3z + s0_11*u01z+s0_12*u02z+s0_13*u03z
              + s1_11*u11z+s1_12*u12z+s1_13*u13z + Q0_xz*gu01x+Q0_yz*gu01y+Q0_zz*gu01z + Q1_xz*gu11x+Q1_yz*gu11y+Q1_zz*gu11z)

        gv2x = (gg1_02*v0x+gg1_12*v1x+gg1_22*v2x+gg1_23*v3x + s0_22*u02x+s0_23*u03x
              + s1_22*u12x+s1_23*u13x + Q0_xx*gu02x+Q0_xy*gu02y+Q0_xz*gu02z + Q1_xx*gu12x+Q1_xy*gu12y+Q1_xz*gu12z)
        gv2y = (gg1_02*v0y+gg1_12*v1y+gg1_22*v2y+gg1_23*v3y + s0_22*u02y+s0_23*u03y
              + s1_22*u12y+s1_23*u13y + Q0_xy*gu02x+Q0_yy*gu02y+Q0_yz*gu02z + Q1_xy*gu12x+Q1_yy*gu12y+Q1_yz*gu12z)
        gv2z = (gg1_02*v0z+gg1_12*v1z+gg1_22*v2z+gg1_23*v3z + s0_22*u02z+s0_23*u03z
              + s1_22*u12z+s1_23*u13z + Q0_xz*gu02x+Q0_yz*gu02y+Q0_zz*gu02z + Q1_xz*gu12x+Q1_yz*gu12y+Q1_zz*gu12z)

        gv3x = (gg1_03*v0x+gg1_13*v1x+gg1_23*v2x+gg1_33*v3x + s0_33*u03x + s1_33*u13x
              + Q0_xx*gu03x+Q0_xy*gu03y+Q0_xz*gu03z + Q1_xx*gu13x+Q1_xy*gu13y+Q1_xz*gu13z)
        gv3y = (gg1_03*v0y+gg1_13*v1y+gg1_23*v2y+gg1_33*v3y + s0_33*u03y + s1_33*u13y
              + Q0_xy*gu03x+Q0_yy*gu03y+Q0_yz*gu03z + Q1_xy*gu13x+Q1_yy*gu13y+Q1_yz*gu13z)
        gv3z = (gg1_03*v0z+gg1_13*v1z+gg1_23*v2z+gg1_33*v3z + s0_33*u03z + s1_33*u13z
              + Q0_xz*gu03x+Q0_yz*gu03y+Q0_zz*gu03z + Q1_xz*gu13x+Q1_yz*gu13y+Q1_zz*gu13z)

        gm1_00 = gv0x*a1_00+gv1x*a1_01+gv2x*a1_02+gv3x*a1_03; gm1_01 = gv0x*a1_10+gv1x*a1_11+gv2x*a1_12+gv3x*a1_13
        gm1_02 = gv0x*a1_20+gv1x*a1_21+gv2x*a1_22+gv3x*a1_23; gm1_03 = gv0x*a1_30+gv1x*a1_31+gv2x*a1_32+gv3x*a1_33
        gm1_10 = gv0y*a1_00+gv1y*a1_01+gv2y*a1_02+gv3y*a1_03; gm1_11 = gv0y*a1_10+gv1y*a1_11+gv2y*a1_12+gv3y*a1_13
        gm1_12 = gv0y*a1_20+gv1y*a1_21+gv2y*a1_22+gv3y*a1_23; gm1_13 = gv0y*a1_30+gv1y*a1_31+gv2y*a1_32+gv3y*a1_33
        gm1_20 = gv0z*a1_00+gv1z*a1_01+gv2z*a1_02+gv3z*a1_03; gm1_21 = gv0z*a1_10+gv1z*a1_11+gv2z*a1_12+gv3z*a1_13
        gm1_22 = gv0z*a1_20+gv1z*a1_21+gv2z*a1_22+gv3z*a1_23; gm1_23 = gv0z*a1_30+gv1z*a1_31+gv2z*a1_32+gv3z*a1_33

        tl.store(ob+10, gm1_00*inv_dp, mask=m); tl.store(ob+11, gm1_01*inv_dp, mask=m); tl.store(ob+12, gm1_02*inv_dp, mask=m); tl.store(ob+13, gm1_03*inv_dp, mask=m)
        tl.store(ob+14, gm1_10*inv_dp, mask=m); tl.store(ob+15, gm1_11*inv_dp, mask=m); tl.store(ob+16, gm1_12*inv_dp, mask=m); tl.store(ob+17, gm1_13*inv_dp, mask=m)
        tl.store(ob+18, gm1_20*inv_dp, mask=m); tl.store(ob+19, gm1_21*inv_dp, mask=m); tl.store(ob+20, gm1_22*inv_dp, mask=m); tl.store(ob+21, gm1_23*inv_dp, mask=m)

        g_dp_from_m = (gm1_00*m1_00+gm1_01*m1_01+gm1_02*m1_02+gm1_03*m1_03
                     + gm1_10*m1_10+gm1_11*m1_11+gm1_12*m1_12+gm1_13*m1_13
                     + gm1_20*m1_20+gm1_21*m1_21+gm1_22*m1_22+gm1_23*m1_23)

        gQ0_xx = gu00x*v0x+gu01x*v1x+gu02x*v2x+gu03x*v3x
        gQ0_yy = gu00y*v0y+gu01y*v1y+gu02y*v2y+gu03y*v3y
        gQ0_zz = gu00z*v0z+gu01z*v1z+gu02z*v2z+gu03z*v3z
        gQ0_xy = (gu00x*v0y+gu00y*v0x)+(gu01x*v1y+gu01y*v1x)+(gu02x*v2y+gu02y*v2x)+(gu03x*v3y+gu03y*v3x)
        gQ0_yz = (gu00y*v0z+gu00z*v0y)+(gu01y*v1z+gu01z*v1y)+(gu02y*v2z+gu02z*v2y)+(gu03y*v3z+gu03z*v3y)
        gQ0_xz = (gu00x*v0z+gu00z*v0x)+(gu01x*v1z+gu01z*v1x)+(gu02x*v2z+gu02z*v2x)+(gu03x*v3z+gu03z*v3x)

        gQ1_xx = gu10x*v0x+gu11x*v1x+gu12x*v2x+gu13x*v3x
        gQ1_yy = gu10y*v0y+gu11y*v1y+gu12y*v2y+gu13y*v3y
        gQ1_zz = gu10z*v0z+gu11z*v1z+gu12z*v2z+gu13z*v3z
        gQ1_xy = (gu10x*v0y+gu10y*v0x)+(gu11x*v1y+gu11y*v1x)+(gu12x*v2y+gu12y*v2x)+(gu13x*v3y+gu13y*v3x)
        gQ1_yz = (gu10y*v0z+gu10z*v0y)+(gu11y*v1z+gu11z*v1y)+(gu12y*v2z+gu12z*v2y)+(gu13y*v3z+gu13z*v3y)
        gQ1_xz = (gu10x*v0z+gu10z*v0x)+(gu11x*v1z+gu11z*v1x)+(gu12x*v2z+gu12z*v2x)+(gu13x*v3z+gu13z*v3x)

        gp0 = gQ0_xy*inv_s2; gp1 = gQ0_yz*inv_s2; gp2 = (-gQ0_xx-gQ0_yy+2.0*gQ0_zz)*inv_s6; gp3 = gQ0_xz*inv_s2; gp4 = (gQ0_xx-gQ0_yy)*inv_s2
        gq0 = gQ1_xy*inv_s2; gq1 = gQ1_yz*inv_s2; gq2 = (-gQ1_xx-gQ1_yy+2.0*gQ1_zz)*inv_s6; gq3 = gQ1_xz*inv_s2; gq4 = (gQ1_xx-gQ1_yy)*inv_s2

        c1 = 0.23904572186687872; c2 = 0.20701966780270625; sqrt3 = 1.7320508075688772
        gb222_0 = tl.load(gb+48,mask=m,other=0.0)*tl.load(INVSTD_ptr+48)*amask
        gb222_1 = tl.load(gb+49,mask=m,other=0.0)*tl.load(INVSTD_ptr+49)*sqrt3*amask
        gb222_2 = tl.load(gb+50,mask=m,other=0.0)*tl.load(INVSTD_ptr+50)*sqrt3*amask
        gb222_3 = tl.load(gb+51,mask=m,other=0.0)*tl.load(INVSTD_ptr+51)*amask

        pp0 = 2.0*(c1*p0*p2 - c2*p1*p3); pp1 = -c1*p1*p2 + 2.0*c2*(p1*p4 - p0*p3)
        pp2 = c1*(p0*p0 + p4*p4 - 0.5*(p1*p1 + p3*p3) - p2*p2)
        pp3 = -c1*p3*p2 - 2.0*c2*(p3*p4 + p0*p1); pp4 = 2.0*c1*p4*p2 + c2*(p1*p1 - p3*p3)

        pq0 = c1*(p0*q2 + q0*p2) - c2*(p1*q3 + p3*q1)
        pq1 = -0.5*c1*(p1*q2 + q1*p2) + c2*(p1*q4 + q1*p4 - p0*q3 - q0*p3)
        pq2 = c1*(p0*q0 + p4*q4 - 0.5*(p1*q1 + p3*q3) - p2*q2)
        pq3 = -0.5*c1*(p3*q2 + q3*p2) + c2*(-p3*q4 - q3*p4 - p0*q1 - q0*p1)
        pq4 = c1*(p4*q2 + q4*p2) + c2*(p1*q1 - p3*q3)

        qq0 = 2.0*(c1*q0*q2 - c2*q1*q3); qq1 = -c1*q1*q2 + 2.0*c2*(q1*q4 - q0*q3)
        qq2 = c1*(q0*q0 + q4*q4 - 0.5*(q1*q1 + q3*q3) - q2*q2)
        qq3 = -c1*q3*q2 - 2.0*c2*(q3*q4 + q0*q1); qq4 = 2.0*c1*q4*q2 + c2*(q1*q1 - q3*q3)

        gp0 += 3.0*gb222_0*pp0 + 2.0*gb222_1*pq0 + gb222_2*qq0
        gp1 += 3.0*gb222_0*pp1 + 2.0*gb222_1*pq1 + gb222_2*qq1
        gp2 += 3.0*gb222_0*pp2 + 2.0*gb222_1*pq2 + gb222_2*qq2
        gp3 += 3.0*gb222_0*pp3 + 2.0*gb222_1*pq3 + gb222_2*qq3
        gp4 += 3.0*gb222_0*pp4 + 2.0*gb222_1*pq4 + gb222_2*qq4

        gq0 += gb222_1*pp0 + 2.0*gb222_2*pq0 + 3.0*gb222_3*qq0
        gq1 += gb222_1*pp1 + 2.0*gb222_2*pq1 + 3.0*gb222_3*qq1
        gq2 += gb222_1*pp2 + 2.0*gb222_2*pq2 + 3.0*gb222_3*qq2
        gq3 += gb222_1*pp3 + 2.0*gb222_2*pq3 + 3.0*gb222_3*qq3
        gq4 += gb222_1*pp4 + 2.0*gb222_2*pq4 + 3.0*gb222_3*qq4

        gg2_00 = 2.0*tl.load(gb+18,mask=m,other=0.0)*tl.load(INVSTD_ptr+18)*amask
        gg2_01 = sqrt2*tl.load(gb+19,mask=m,other=0.0)*tl.load(INVSTD_ptr+19)*amask
        gg2_02 = sqrt2*tl.load(gb+20,mask=m,other=0.0)*tl.load(INVSTD_ptr+20)*amask
        gg2_03 = sqrt2*tl.load(gb+21,mask=m,other=0.0)*tl.load(INVSTD_ptr+21)*amask
        gg2_11 = 2.0*tl.load(gb+22,mask=m,other=0.0)*tl.load(INVSTD_ptr+22)*amask
        gg2_12 = sqrt2*tl.load(gb+23,mask=m,other=0.0)*tl.load(INVSTD_ptr+23)*amask
        gg2_13 = sqrt2*tl.load(gb+24,mask=m,other=0.0)*tl.load(INVSTD_ptr+24)*amask
        gg2_22 = 2.0*tl.load(gb+25,mask=m,other=0.0)*tl.load(INVSTD_ptr+25)*amask
        gg2_23 = sqrt2*tl.load(gb+26,mask=m,other=0.0)*tl.load(INVSTD_ptr+26)*amask
        gg2_33 = 2.0*tl.load(gb+27,mask=m,other=0.0)*tl.load(INVSTD_ptr+27)*amask

        # Components 0..4 of M2
        r0 = tl.load(mb+20,mask=m,other=0.0); r1 = tl.load(mb+21,mask=m,other=0.0); r2 = tl.load(mb+22,mask=m,other=0.0); r3 = tl.load(mb+23,mask=m,other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        gt0 = gg2_00*t0+gg2_01*t1+gg2_02*t2+gg2_03*t3 + gp0*wp_00+gq0*wp_01; gt1 = gg2_01*t0+gg2_11*t1+gg2_12*t2+gg2_13*t3 + gp0*wp_10+gq0*wp_11
        gt2 = gg2_02*t0+gg2_12*t1+gg2_22*t2+gg2_23*t3 + gp0*wp_20+gq0*wp_21; gt3 = gg2_03*t0+gg2_13*t1+gg2_23*t2+gg2_33*t3 + gp0*wp_30+gq0*wp_31
        gm0 = gt0*a2_00+gt1*a2_01+gt2*a2_02+gt3*a2_03; gm1 = gt0*a2_10+gt1*a2_11+gt2*a2_12+gt3*a2_13
        gm2 = gt0*a2_20+gt1*a2_21+gt2*a2_22+gt3*a2_23; gm3 = gt0*a2_30+gt1*a2_31+gt2*a2_32+gt3*a2_33
        tl.store(ob+22, gm0*inv_dp, mask=m); tl.store(ob+23, gm1*inv_dp, mask=m); tl.store(ob+24, gm2*inv_dp, mask=m); tl.store(ob+25, gm3*inv_dp, mask=m)
        g_dp_from_m += gm0*r0 + gm1*r1 + gm2*r2 + gm3*r3

        r0 = tl.load(mb+24,mask=m,other=0.0); r1 = tl.load(mb+25,mask=m,other=0.0); r2 = tl.load(mb+26,mask=m,other=0.0); r3 = tl.load(mb+27,mask=m,other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        gt0 = gg2_00*t0+gg2_01*t1+gg2_02*t2+gg2_03*t3 + gp1*wp_00+gq1*wp_01; gt1 = gg2_01*t0+gg2_11*t1+gg2_12*t2+gg2_13*t3 + gp1*wp_10+gq1*wp_11
        gt2 = gg2_02*t0+gg2_12*t1+gg2_22*t2+gg2_23*t3 + gp1*wp_20+gq1*wp_21; gt3 = gg2_03*t0+gg2_13*t1+gg2_23*t2+gg2_33*t3 + gp1*wp_30+gq1*wp_31
        gm0 = gt0*a2_00+gt1*a2_01+gt2*a2_02+gt3*a2_03; gm1 = gt0*a2_10+gt1*a2_11+gt2*a2_12+gt3*a2_13
        gm2 = gt0*a2_20+gt1*a2_21+gt2*a2_22+gt3*a2_23; gm3 = gt0*a2_30+gt1*a2_31+gt2*a2_32+gt3*a2_33
        tl.store(ob+26, gm0*inv_dp, mask=m); tl.store(ob+27, gm1*inv_dp, mask=m); tl.store(ob+28, gm2*inv_dp, mask=m); tl.store(ob+29, gm3*inv_dp, mask=m)
        g_dp_from_m += gm0*r0 + gm1*r1 + gm2*r2 + gm3*r3

        r0 = tl.load(mb+28,mask=m,other=0.0); r1 = tl.load(mb+29,mask=m,other=0.0); r2 = tl.load(mb+30,mask=m,other=0.0); r3 = tl.load(mb+31,mask=m,other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        gt0 = gg2_00*t0+gg2_01*t1+gg2_02*t2+gg2_03*t3 + gp2*wp_00+gq2*wp_01; gt1 = gg2_01*t0+gg2_11*t1+gg2_12*t2+gg2_13*t3 + gp2*wp_10+gq2*wp_11
        gt2 = gg2_02*t0+gg2_12*t1+gg2_22*t2+gg2_23*t3 + gp2*wp_20+gq2*wp_21; gt3 = gg2_03*t0+gg2_13*t1+gg2_23*t2+gg2_33*t3 + gp2*wp_30+gq2*wp_31
        gm0 = gt0*a2_00+gt1*a2_01+gt2*a2_02+gt3*a2_03; gm1 = gt0*a2_10+gt1*a2_11+gt2*a2_12+gt3*a2_13
        gm2 = gt0*a2_20+gt1*a2_21+gt2*a2_22+gt3*a2_23; gm3 = gt0*a2_30+gt1*a2_31+gt2*a2_32+gt3*a2_33
        tl.store(ob+30, gm0*inv_dp, mask=m); tl.store(ob+31, gm1*inv_dp, mask=m); tl.store(ob+32, gm2*inv_dp, mask=m); tl.store(ob+33, gm3*inv_dp, mask=m)
        g_dp_from_m += gm0*r0 + gm1*r1 + gm2*r2 + gm3*r3

        r0 = tl.load(mb+32,mask=m,other=0.0); r1 = tl.load(mb+33,mask=m,other=0.0); r2 = tl.load(mb+34,mask=m,other=0.0); r3 = tl.load(mb+35,mask=m,other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        gt0 = gg2_00*t0+gg2_01*t1+gg2_02*t2+gg2_03*t3 + gp3*wp_00+gq3*wp_01; gt1 = gg2_01*t0+gg2_11*t1+gg2_12*t2+gg2_13*t3 + gp3*wp_10+gq3*wp_11
        gt2 = gg2_02*t0+gg2_12*t1+gg2_22*t2+gg2_23*t3 + gp3*wp_20+gq3*wp_21; gt3 = gg2_03*t0+gg2_13*t1+gg2_23*t2+gg2_33*t3 + gp3*wp_30+gq3*wp_31
        gm0 = gt0*a2_00+gt1*a2_01+gt2*a2_02+gt3*a2_03; gm1 = gt0*a2_10+gt1*a2_11+gt2*a2_12+gt3*a2_13
        gm2 = gt0*a2_20+gt1*a2_21+gt2*a2_22+gt3*a2_23; gm3 = gt0*a2_30+gt1*a2_31+gt2*a2_32+gt3*a2_33
        tl.store(ob+34, gm0*inv_dp, mask=m); tl.store(ob+35, gm1*inv_dp, mask=m); tl.store(ob+36, gm2*inv_dp, mask=m); tl.store(ob+37, gm3*inv_dp, mask=m)
        g_dp_from_m += gm0*r0 + gm1*r1 + gm2*r2 + gm3*r3

        r0 = tl.load(mb+36,mask=m,other=0.0); r1 = tl.load(mb+37,mask=m,other=0.0); r2 = tl.load(mb+38,mask=m,other=0.0); r3 = tl.load(mb+39,mask=m,other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        gt0 = gg2_00*t0+gg2_01*t1+gg2_02*t2+gg2_03*t3 + gp4*wp_00+gq4*wp_01; gt1 = gg2_01*t0+gg2_11*t1+gg2_12*t2+gg2_13*t3 + gp4*wp_10+gq4*wp_11
        gt2 = gg2_02*t0+gg2_12*t1+gg2_22*t2+gg2_23*t3 + gp4*wp_20+gq4*wp_21; gt3 = gg2_03*t0+gg2_13*t1+gg2_23*t2+gg2_33*t3 + gp4*wp_30+gq4*wp_31
        gm0 = gt0*a2_00+gt1*a2_01+gt2*a2_02+gt3*a2_03; gm1 = gt0*a2_10+gt1*a2_11+gt2*a2_12+gt3*a2_13
        gm2 = gt0*a2_20+gt1*a2_21+gt2*a2_22+gt3*a2_23; gm3 = gt0*a2_30+gt1*a2_31+gt2*a2_32+gt3*a2_33
        tl.store(ob+38, gm0*inv_dp, mask=m); tl.store(ob+39, gm1*inv_dp, mask=m); tl.store(ob+40, gm2*inv_dp, mask=m); tl.store(ob+41, gm3*inv_dp, mask=m)
        g_dp_from_m += gm0*r0 + gm1*r1 + gm2*r2 + gm3*r3

        tl.store(ob + 1, (g_divp - g_dp_from_m * inv_dp) * (0.5 * inv_dp), mask=m)

    # ==========================================================================
    # Kernel 6 (+ shared device helper): Zero-Atomic Dual-Direction Edge Bwd1
    # ==========================================================================
    @triton.jit
    def _dev_edge_bwd1_force(
        idx,
        b,
        a,
        fid,
        ti,
        B_ATYPE_ptr,
        ROW_PTR_ptr,
        SRC_ptr,
        PID_ptr,
        R_ptr,
        INV_R_ptr,
        U_ptr,
        ENV_ptr,
        DENV_ptr,
        FREQS_ptr,
        W1_G_ptr,
        W1_V_ptr,
        W2_ptr,
        GAMMA_ptr,
        BETA_ptr,
        G_RED1_ptr,
        EDGE_FWD_CACHE_ptr,
        NAT,
        E_MAX,
        B: tl.constexpr,
        T_ACT: tl.constexpr,
        BN: tl.constexpr,
        USE_EDGE_CACHE: tl.constexpr = False,
    ):
        atom_base = b * NAT
        nat_p1_i64 = tl.full((), 0, dtype=tl.int64) + (NAT + 1)
        row_off = fid.to(tl.int64) * nat_p1_i64 + a.to(tl.int64)
        lo = tl.load(ROW_PTR_ptr + row_off)
        hi = tl.load(ROW_PTR_ptr + row_off + 1)

        r16 = tl.arange(0, 16)
        r32 = tl.arange(0, 32)
        m24 = r32[None, :] < 24
        if not USE_EDGE_CACHE:
            freqs = tl.load(FREQS_ptr + r16)
        w1_g = tl.load(W1_G_ptr + r16[:, None] * 32 + r32[None, :])
        w1_v = tl.load(W1_V_ptr + r16[:, None] * 32 + r32[None, :])
        w2 = tl.load(W2_ptr + r32[:, None] * 16 + r16[None, :])

        gi_base = G_RED1_ptr + idx * 42
        gi_d0 = tl.load(gi_base + 0)
        gi_dp = tl.load(gi_base + 1)
        gi_s0 = tl.load(gi_base + 2 + r16, mask=r16 < 8, other=0.0)
        m_ang = (r16[:, None] < 8) & (r16[None, :] < 4)
        gi_ang = tl.load(gi_base + 10 + r16[:, None] * 4 + r16[None, :], mask=m_ang, other=0.0)

        fx_acc = tl.full((), 0.0, dtype=tl.float32)
        fy_acc = tl.full((), 0.0, dtype=tl.float32)
        fz_acc = tl.full((), 0.0, dtype=tl.float32)

        sqrt3 = 1.7320508075688772
        half_sqrt3 = 0.8660254037844386
        lane = tl.arange(0, BN)
        e_max_i64 = tl.full((), 0, dtype=tl.int64) + E_MAX
        e_tot_i64 = e_max_i64 * B
        e_base = fid.to(tl.int64) * e_max_i64
        out_base = b.to(tl.int64) * e_max_i64
        m4 = r16[None, :] < 4

        for base in range(lo, hi, BN):
            p = base + lane
            m = p < hi
            ep = e_base + p.to(tl.int64)
            env = tl.load(ENV_ptr + ep, mask=m, other=0.0)
            valid_e = m & (env > 0.0)
            j_local = tl.load(SRC_ptr + ep, mask=valid_e, other=0)
            j = atom_base + j_local
            pid_ij = tl.load(PID_ptr + ep, mask=valid_e, other=0)

            inv_r = tl.load(INV_R_ptr + ep, mask=valid_e, other=1.0)
            ux = tl.load(U_ptr + ep * 3 + 0, mask=valid_e, other=0.0)
            uy = tl.load(U_ptr + ep * 3 + 1, mask=valid_e, other=0.0)
            uz = tl.load(U_ptr + ep * 3 + 2, mask=valid_e, other=0.0)
            denv_dr = tl.load(DENV_ptr + ep, mask=valid_e, other=0.0)

            # Self-image edges (j_local == a) cancel +g_vec - g_vec = 0 identically!
            valid_f = valid_e & (j_local != a)

            if USE_EDGE_CACHE:
                out_ep = out_base + p.to(tl.int64)
                off16 = out_ep[:, None] * 16 + r16[None, :]
                off32 = out_ep[:, None] * 32 + r32[None, :]
                drbf_dr = tl.load(EDGE_FWD_CACHE_ptr + 16 * e_tot_i64 + off16, mask=valid_f[:, None], other=0.0)
                rad = tl.load(EDGE_FWD_CACHE_ptr + 64 * e_tot_i64 + off16, mask=valid_f[:, None], other=0.0)
                gate = tl.load(EDGE_FWD_CACHE_ptr + 80 * e_tot_i64 + off32, mask=valid_f[:, None], other=0.0)
                val = tl.load(EDGE_FWD_CACHE_ptr + 112 * e_tot_i64 + off32, mask=valid_f[:, None], other=0.0)
                sig_g = tl.sigmoid(gate)
                silu_g = tl.where(m24, gate * sig_g, 0.0)
            else:
                r = tl.load(R_ptr + ep, mask=valid_e, other=1.0)
                z = r[:, None] * freqs[None, :]
                is_small = tl.abs(z) < 0.05
                safe_z = tl.where(is_small, 1.0, z)
                sin_z = tl.sin(z)
                cos_z = tl.cos(z)
                inv_sz = 1.0 / safe_z
                z2 = z * z
                z4 = z2 * z2
                rbf = freqs[None, :] * tl.where(
                    is_small,
                    1.0 - z2 * (1.0 / 6.0) + z4 * (1.0 / 120.0) - (z4 * z2) * (1.0 / 5040.0),
                    sin_z * inv_sz,
                )
                drbf_dr = (freqs[None, :] * freqs[None, :]) * tl.where(
                    is_small,
                    z * (-1.0 / 3.0 + z2 * (1.0 / 30.0) - z4 * (1.0 / 840.0)),
                    (safe_z * cos_z - sin_z) * (inv_sz * inv_sz),
                )
                gate = tl.dot(rbf, w1_g, allow_tf32=False)
                val = tl.dot(rbf, w1_v, allow_tf32=False)
                sig_g = tl.sigmoid(gate)
                silu_g = tl.where(m24, gate * sig_g, 0.0)
                hid = silu_g * val
                rad = tl.dot(hid, w2, allow_tf32=False)

            snorm = ux * ux + uy * uy + uz * uz
            b1 = ux
            b2 = uy
            b3 = uz
            b4 = sqrt3 * ux * uy
            b5 = sqrt3 * uy * uz
            b6 = 0.5 * (3.0 * uz * uz - snorm)
            b7 = sqrt3 * ux * uz
            b8 = half_sqrt3 * (ux * ux - uy * uy)

            h_mat = tl.where(r16[None, :] == 0, b1[:, None],
                    tl.where(r16[None, :] == 1, b2[:, None],
                    tl.where(r16[None, :] == 2, b3[:, None],
                    tl.where(r16[None, :] == 3, b4[:, None],
                    tl.where(r16[None, :] == 4, b5[:, None],
                    tl.where(r16[None, :] == 5, b6[:, None],
                    tl.where(r16[None, :] == 6, b7[:, None],
                    tl.where(r16[None, :] == 7, b8[:, None], 0.0))))))))

            # Direction 1 (j -> i, +u)
            sc_ij = tl.load(GAMMA_ptr + pid_ij[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
            sh_ij = tl.load(BETA_ptr + pid_ij[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
            raw1 = rad * sc_ij + sh_ij
            amp1 = raw1 * env[:, None]

            h_gi = tl.dot(h_mat, gi_ang, allow_tf32=False)
            g_amp1 = gi_s0[None, :] + env[:, None] * h_gi
            dot_ang1 = tl.sum(amp1 * h_gi, axis=1)
            g_env1 = (2.0 * env * gi_d0 + 4.0 * env * env * env * gi_dp
                      + tl.sum(g_amp1 * raw1, axis=1) + dot_ang1)
            g_rad1 = g_amp1 * env[:, None] * sc_ij
            g_B1 = env[:, None] * tl.dot(amp1, tl.trans(gi_ang), allow_tf32=False)

            # Direction 2 (i -> j, -u)
            tj = tl.load(B_ATYPE_ptr + j, mask=m, other=0)
            pid_ji = tj * T_ACT + ti
            sc_ji = tl.load(GAMMA_ptr + pid_ji[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
            sh_ji = tl.load(BETA_ptr + pid_ji[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
            raw2 = rad * sc_ji + sh_ji
            amp2 = raw2 * env[:, None]

            gj_base = G_RED1_ptr + j * 42
            gj_d0 = tl.load(gj_base + 0, mask=m, other=0.0)
            gj_dp = tl.load(gj_base + 1, mask=m, other=0.0)
            gj_s0 = tl.load(gj_base[:, None] + 2 + r16[None, :], mask=m[:, None] & (r16[None, :] < 8), other=0.0)

            g_ang2_m0 = tl.load(gj_base[:, None] + 10 + r16[None, :], mask=m[:, None] & m4, other=0.0)
            g_ang2_m1 = tl.load(gj_base[:, None] + 14 + r16[None, :], mask=m[:, None] & m4, other=0.0)
            g_ang2_m2 = tl.load(gj_base[:, None] + 18 + r16[None, :], mask=m[:, None] & m4, other=0.0)
            g_ang2_m3 = tl.load(gj_base[:, None] + 22 + r16[None, :], mask=m[:, None] & m4, other=0.0)
            g_ang2_m4 = tl.load(gj_base[:, None] + 26 + r16[None, :], mask=m[:, None] & m4, other=0.0)
            g_ang2_m5 = tl.load(gj_base[:, None] + 30 + r16[None, :], mask=m[:, None] & m4, other=0.0)
            g_ang2_m6 = tl.load(gj_base[:, None] + 34 + r16[None, :], mask=m[:, None] & m4, other=0.0)
            g_ang2_m7 = tl.load(gj_base[:, None] + 38 + r16[None, :], mask=m[:, None] & m4, other=0.0)

            h_gj = (-b1[:, None] * g_ang2_m0 - b2[:, None] * g_ang2_m1 - b3[:, None] * g_ang2_m2
                    + b4[:, None] * g_ang2_m3 + b5[:, None] * g_ang2_m4 + b6[:, None] * g_ang2_m5
                    + b7[:, None] * g_ang2_m6 + b8[:, None] * g_ang2_m7)
            g_amp2 = gj_s0 + env[:, None] * h_gj
            dot_ang2 = tl.sum(amp2 * h_gj, axis=1)
            g_env2 = (2.0 * env * gj_d0 + 4.0 * env * env * env * gj_dp
                      + tl.sum(g_amp2 * raw2, axis=1) + dot_ang2)
            g_rad2 = g_amp2 * env[:, None] * sc_ji

            gb2_0 = env * tl.sum(amp2 * g_ang2_m0, axis=1)
            gb2_1 = env * tl.sum(amp2 * g_ang2_m1, axis=1)
            gb2_2 = env * tl.sum(amp2 * g_ang2_m2, axis=1)
            gb2_3 = env * tl.sum(amp2 * g_ang2_m3, axis=1)
            gb2_4 = env * tl.sum(amp2 * g_ang2_m4, axis=1)
            gb2_5 = env * tl.sum(amp2 * g_ang2_m5, axis=1)
            gb2_6 = env * tl.sum(amp2 * g_ang2_m6, axis=1)
            gb2_7 = env * tl.sum(amp2 * g_ang2_m7, axis=1)

            # Combined Radial Backward ONCE
            g_rad_comb = g_rad1 + g_rad2
            g_hid = tl.dot(g_rad_comb, tl.trans(w2), allow_tf32=False)
            g_val = g_hid * silu_g
            g_gate = g_hid * val * (sig_g * (1.0 + gate * (1.0 - sig_g)))
            g_rbf = tl.dot(g_gate, tl.trans(w1_g), allow_tf32=False) + tl.dot(g_val, tl.trans(w1_v), allow_tf32=False)
            g_r_comb = (g_env1 + g_env2) * denv_dr + tl.sum(g_rbf * drbf_dr, axis=1)

            # Combined Angular Backward
            gb1_0 = tl.sum(tl.where(r16[None, :] == 0, g_B1, 0.0), axis=1)
            gb1_1 = tl.sum(tl.where(r16[None, :] == 1, g_B1, 0.0), axis=1)
            gb1_2 = tl.sum(tl.where(r16[None, :] == 2, g_B1, 0.0), axis=1)
            gb1_3 = tl.sum(tl.where(r16[None, :] == 3, g_B1, 0.0), axis=1)
            gb1_4 = tl.sum(tl.where(r16[None, :] == 4, g_B1, 0.0), axis=1)
            gb1_5 = tl.sum(tl.where(r16[None, :] == 5, g_B1, 0.0), axis=1)
            gb1_6 = tl.sum(tl.where(r16[None, :] == 6, g_B1, 0.0), axis=1)
            gb1_7 = tl.sum(tl.where(r16[None, :] == 7, g_B1, 0.0), axis=1)

            cb1 = gb1_0 - gb2_0; cb2 = gb1_1 - gb2_1; cb3 = gb1_2 - gb2_2
            cb4 = gb1_3 + gb2_3; cb5 = gb1_4 + gb2_4; cb6 = gb1_5 + gb2_5
            cb7 = gb1_6 + gb2_6; cb8 = gb1_7 + gb2_7

            gux = cb1 + sqrt3 * uy * cb4 - ux * cb6 + sqrt3 * uz * cb7 + sqrt3 * ux * cb8
            guy = cb2 + sqrt3 * ux * cb4 + sqrt3 * uz * cb5 - uy * cb6 - sqrt3 * uy * cb8
            guz = cb3 + sqrt3 * uy * cb5 + 2.0 * uz * cb6 + sqrt3 * ux * cb7

            g_dot_u = gux * ux + guy * uy + guz * uz
            fx_e = tl.where(valid_f, g_r_comb * ux + (gux - g_dot_u * ux) * inv_r, 0.0)
            fy_e = tl.where(valid_f, g_r_comb * uy + (guy - g_dot_u * uy) * inv_r, 0.0)
            fz_e = tl.where(valid_f, g_r_comb * uz + (guz - g_dot_u * uz) * inv_r, 0.0)

            fx_acc += tl.sum(fx_e, axis=0)
            fy_acc += tl.sum(fy_e, axis=0)
            fz_acc += tl.sum(fz_e, axis=0)

        return fx_acc, fy_acc, fz_acc

    @triton.jit
    def _train_edge_bwd1_kernel(
        BATCH_FIDS_ptr,  # [B] int32
        B_ATYPE_ptr,     # [N] int32
        B_AMASK_ptr,     # [N] fp32
        ROW_PTR_ptr,     # [F, NAT+1] int32
        SRC_ptr,         # [F, E_MAX] int32
        PID_ptr,         # [F, E_MAX] int32
        R_ptr,           # [F, E_MAX] fp32
        INV_R_ptr,       # [F, E_MAX] fp32
        U_ptr,           # [F, E_MAX, 3] fp32
        ENV_ptr,         # [F, E_MAX] fp32
        DENV_ptr,        # [F, E_MAX] fp32
        FREQS_ptr,       # [16] fp32
        W1_G_ptr,        # [16, 32] fp32
        W1_V_ptr,        # [16, 32] fp32
        W2_ptr,          # [32, 16] fp32
        GAMMA_ptr,       # [N_PAIRS, 16] fp32
        BETA_ptr,        # [N_PAIRS, 16] fp32
        G_RED1_ptr,      # [N, 42] fp32
        F_PRED_ptr,      # [N, 3] fp32 OUTPUT
        EDGE_FWD_CACHE_ptr,  # [176 * E_tot] fp32 (read when USE_EDGE_CACHE=True)
        N,
        NAT,             # runtime int32
        E_MAX,           # runtime int32
        B: tl.constexpr,
        T_ACT: tl.constexpr,
        BN: tl.constexpr,
        USE_EDGE_CACHE: tl.constexpr = False,
    ):
        idx = tl.program_id(0)
        if idx >= N:
            return
        b = idx // NAT
        a = idx - b * NAT
        fid = tl.load(BATCH_FIDS_ptr + b)
        ti = tl.load(B_ATYPE_ptr + idx)
        amask_i = tl.load(B_AMASK_ptr + idx)
        fx_acc, fy_acc, fz_acc = _dev_edge_bwd1_force(
            idx, b, a, fid, ti,
            B_ATYPE_ptr, ROW_PTR_ptr, SRC_ptr, PID_ptr,
            R_ptr, INV_R_ptr, U_ptr, ENV_ptr, DENV_ptr,
            FREQS_ptr, W1_G_ptr, W1_V_ptr, W2_ptr, GAMMA_ptr, BETA_ptr,
            G_RED1_ptr, EDGE_FWD_CACHE_ptr, NAT, E_MAX,
            B=B, T_ACT=T_ACT, BN=BN, USE_EDGE_CACHE=USE_EDGE_CACHE,
        )
        tl.store(F_PRED_ptr + idx * 3 + 0, fx_acc * amask_i)
        tl.store(F_PRED_ptr + idx * 3 + 1, fy_acc * amask_i)
        tl.store(F_PRED_ptr + idx * 3 + 2, fz_acc * amask_i)

    # ==========================================================================
    # Kernel 7: Exact DeepMD EnergyLoss Upstream Derivatives gE [B], gF [N, 3]
    # ==========================================================================
    @triton.jit
    def _train_loss_and_upstream_kernel(
        BATCH_FIDS_ptr,    # [B] int32
        B_AMASK_ptr,       # [N] fp32
        ATOM_E_ptr,        # [N] fp64
        F_PRED_ptr,        # [N, 3] fp32
        ENERGY_LBL_ptr,    # [F] fp64
        FORCE_LBL_ptr,     # [F, NAT, 3] fp64 or fp32
        NAT_TRUE_ptr,      # [F] fp32 (only read when IS_MERGED=True)
        STEP_IDX_ptr,      # [1] int32
        PREF_E_SCHED_ptr,  # [NUM_STEPS] fp32
        PREF_F_SCHED_ptr,  # [NUM_STEPS] fp32
        GE_ptr,            # [B] fp32 OUTPUT
        GF_ptr,            # [N, 3] fp32 OUTPUT
        NAT,               # runtime int32
        MAX_STEP,          # runtime int32 clamp for schedule bounds
        B: tl.constexpr,
        IS_MERGED: tl.constexpr,
        LOAD_SCHED: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        if LOAD_SCHED:
            s = tl.minimum(tl.maximum(tl.load(STEP_IDX_ptr), 0), MAX_STEP)
            pe = tl.load(PREF_E_SCHED_ptr + s).to(tl.float64)
            pf = tl.load(PREF_F_SCHED_ptr + s).to(tl.float64)
        else:
            pe = tl.load(PREF_E_SCHED_ptr + 0).to(tl.float64)
            pf = tl.load(PREF_F_SCHED_ptr + 0).to(tl.float64)

        b_f64 = tl.full((), float(B), dtype=tl.float64)
        lane = tl.arange(0, BLOCK)

        for b in tl.static_range(B):
            fid = tl.load(BATCH_FIDS_ptr + b)
            if IS_MERGED:
                nat_f = tl.load(NAT_TRUE_ptr + fid).to(tl.float64)
            else:
                nat_f = tl.full((), 0.0, dtype=tl.float64) + NAT

            e_acc = tl.full((), 0.0, dtype=tl.float64)
            for a0 in range(0, NAT, BLOCK):
                a = a0 + lane
                ma = a < NAT
                e_val = tl.load(ATOM_E_ptr + b * NAT + a, mask=ma, other=0.0)
                e_acc += tl.sum(e_val, axis=0)

            e_lbl = tl.load(ENERGY_LBL_ptr + fid).to(tl.float64)
            gE_b = ((2.0 * pe) / (b_f64 * nat_f)) * (e_acc - e_lbl)
            tl.store(GE_ptr + b, gE_b.to(tl.float32))

            f_coef = (2.0 * pf) / (3.0 * b_f64 * nat_f)
            for a0 in range(0, NAT, BLOCK):
                a = a0 + lane
                ma = a < NAT
                idx = b * NAT + a
                amask = tl.load(B_AMASK_ptr + idx, mask=ma, other=0.0).to(tl.float64)
                l_idx = fid * NAT + a
                for c in tl.static_range(3):
                    fp = tl.load(F_PRED_ptr + idx * 3 + c, mask=ma, other=0.0).to(tl.float64)
                    fl = tl.load(FORCE_LBL_ptr + l_idx * 3 + c, mask=ma, other=0.0).to(tl.float64)
                    gf = (f_coef * (fp - fl) * amask).to(tl.float32)
                    tl.store(GF_ptr + idx * 3 + c, gf, mask=ma)

    # ==========================================================================
    # Kernel 8: Zero-Atomic Edge Tangent (JVP) Forward -> DOT_DIV [N,2], DOT_M [N,40]
    # ==========================================================================
    @triton.jit
    def _train_edge_jvp_kernel(
        BATCH_FIDS_ptr,  # [B] int32
        B_AMASK_ptr,     # [N] fp32
        B_DIV0_ptr,      # [N] fp32
        B_DIVP_ptr,      # [N] fp32
        M_BUF_ptr,       # [N, 40] fp32
        GF_ptr,          # [N, 3] fp32
        ROW_PTR_ptr,     # [F, NAT+1] int32
        SRC_ptr,         # [F, E_MAX] int32
        PID_ptr,         # [F, E_MAX] int32
        R_ptr,           # [F, E_MAX] fp32
        INV_R_ptr,       # [F, E_MAX] fp32
        U_ptr,           # [F, E_MAX, 3] fp32
        ENV_ptr,         # [F, E_MAX] fp32
        DENV_ptr,        # [F, E_MAX] fp32
        FREQS_ptr,       # [16] fp32
        W1_G_ptr,        # [16, 32] fp32
        W1_V_ptr,        # [16, 32] fp32
        W2_ptr,          # [32, 16] fp32
        GAMMA_ptr,       # [N_PAIRS, 16] fp32
        BETA_ptr,        # [N_PAIRS, 16] fp32
        DOT_DIV_ptr,     # [N, 2] fp32 OUTPUT
        DOT_M_ptr,       # [N, 40] fp32 OUTPUT
        EDGE_FWD_CACHE_ptr,  # [176 * E_tot] fp32 (read when USE_EDGE_CACHE=True)
        N,
        NAT,             # runtime int32
        E_MAX,           # runtime int32
        B: tl.constexpr,
        BN: tl.constexpr,
        USE_EDGE_CACHE: tl.constexpr = False,
    ):
        idx = tl.program_id(0)
        if idx >= N:
            return
        b = idx // NAT
        a = idx - b * NAT
        atom_base = b * NAT
        fid = tl.load(BATCH_FIDS_ptr + b)
        amask_i = tl.load(B_AMASK_ptr + idx)
        inv_d0 = 1.0 / tl.load(B_DIV0_ptr + idx)
        inv_dp = 1.0 / tl.load(B_DIVP_ptr + idx)

        gfi_x = tl.load(GF_ptr + idx * 3 + 0)
        gfi_y = tl.load(GF_ptr + idx * 3 + 1)
        gfi_z = tl.load(GF_ptr + idx * 3 + 2)

        nat_p1_i64 = tl.full((), 0, dtype=tl.int64) + (NAT + 1)
        row_off = fid.to(tl.int64) * nat_p1_i64 + a.to(tl.int64)
        lo = tl.load(ROW_PTR_ptr + row_off)
        hi = tl.load(ROW_PTR_ptr + row_off + 1)

        r16 = tl.arange(0, 16)
        r32 = tl.arange(0, 32)
        m24 = r32[None, :] < 24
        if not USE_EDGE_CACHE:
            freqs = tl.load(FREQS_ptr + r16)
        w1_g = tl.load(W1_G_ptr + r16[:, None] * 32 + r32[None, :])
        w1_v = tl.load(W1_V_ptr + r16[:, None] * 32 + r32[None, :])
        w2 = tl.load(W2_ptr + r32[:, None] * 16 + r16[None, :])

        acc_dot_d0 = tl.full((), 0.0, dtype=tl.float32)
        acc_dot_dp = tl.full((), 0.0, dtype=tl.float32)
        acc_dot_r0 = tl.zeros([16], dtype=tl.float32)
        acc_dot_ang = tl.zeros([16, 16], dtype=tl.float32)

        sqrt3 = 1.7320508075688772
        half_sqrt3 = 0.8660254037844386
        lane = tl.arange(0, BN)
        e_max_i64 = tl.full((), 0, dtype=tl.int64) + E_MAX
        e_tot_i64 = e_max_i64 * B
        e_base = fid.to(tl.int64) * e_max_i64
        out_base = b.to(tl.int64) * e_max_i64

        for base in range(lo, hi, BN):
            p = base + lane
            m = p < hi
            ep = e_base + p.to(tl.int64)
            env = tl.load(ENV_ptr + ep, mask=m, other=0.0)
            valid = m & (env > 0.0)
            j_local = tl.load(SRC_ptr + ep, mask=valid, other=0)
            j = atom_base + j_local
            pid = tl.load(PID_ptr + ep, mask=valid, other=0)

            inv_r = tl.load(INV_R_ptr + ep, mask=valid, other=1.0)
            ux = tl.load(U_ptr + ep * 3 + 0, mask=valid, other=0.0)
            uy = tl.load(U_ptr + ep * 3 + 1, mask=valid, other=0.0)
            uz = tl.load(U_ptr + ep * 3 + 2, mask=valid, other=0.0)
            denv_dr = tl.load(DENV_ptr + ep, mask=valid, other=0.0)

            gfj_x = tl.load(GF_ptr + j * 3 + 0, mask=valid, other=0.0)
            gfj_y = tl.load(GF_ptr + j * 3 + 1, mask=valid, other=0.0)
            gfj_z = tl.load(GF_ptr + j * 3 + 2, mask=valid, other=0.0)
            drx = gfi_x - gfj_x
            dry = gfi_y - gfj_y
            drz = gfi_z - gfj_z

            dot_r = tl.where(valid, ux * drx + uy * dry + uz * drz, 0.0)
            dux = tl.where(valid, (drx - dot_r * ux) * inv_r, 0.0)
            duy = tl.where(valid, (dry - dot_r * uy) * inv_r, 0.0)
            duz = tl.where(valid, (drz - dot_r * uz) * inv_r, 0.0)
            dot_env = denv_dr * dot_r

            if USE_EDGE_CACHE:
                out_ep = out_base + p.to(tl.int64)
                off16 = out_ep[:, None] * 16 + r16[None, :]
                off32 = out_ep[:, None] * 32 + r32[None, :]
                drbf_dr = tl.load(EDGE_FWD_CACHE_ptr + 16 * e_tot_i64 + off16, mask=valid[:, None], other=0.0)
                rad = tl.load(EDGE_FWD_CACHE_ptr + 64 * e_tot_i64 + off16, mask=valid[:, None], other=0.0)
                gate = tl.load(EDGE_FWD_CACHE_ptr + 80 * e_tot_i64 + off32, mask=valid[:, None], other=0.0)
                val = tl.load(EDGE_FWD_CACHE_ptr + 112 * e_tot_i64 + off32, mask=valid[:, None], other=0.0)
                dot_rbf = drbf_dr * dot_r[:, None]
                sig_g = tl.sigmoid(gate)
                psi0 = tl.where(m24, gate * sig_g, 0.0)
                psi1 = tl.where(m24, sig_g * (1.0 + gate * (1.0 - sig_g)), 0.0)
            else:
                r = tl.load(R_ptr + ep, mask=valid, other=1.0)
                z = r[:, None] * freqs[None, :]
                is_small = tl.abs(z) < 0.05
                safe_z = tl.where(is_small, 1.0, z)
                sin_z = tl.sin(z)
                cos_z = tl.cos(z)
                inv_sz = 1.0 / safe_z
                z2 = z * z
                z4 = z2 * z2
                rbf = tl.where(
                    valid[:, None],
                    freqs[None, :] * tl.where(
                        is_small,
                        1.0 - z2 * (1.0 / 6.0) + z4 * (1.0 / 120.0) - (z4 * z2) * (1.0 / 5040.0),
                        sin_z * inv_sz,
                    ),
                    0.0,
                )
                drbf_dr = (freqs[None, :] * freqs[None, :]) * tl.where(
                    is_small,
                    z * (-1.0 / 3.0 + z2 * (1.0 / 30.0) - z4 * (1.0 / 840.0)),
                    (safe_z * cos_z - sin_z) * (inv_sz * inv_sz),
                )
                dot_rbf = tl.where(valid[:, None], drbf_dr * dot_r[:, None], 0.0)
                gate = tl.dot(rbf, w1_g, allow_tf32=False)
                val = tl.dot(rbf, w1_v, allow_tf32=False)
                sig_g = tl.sigmoid(gate)
                psi0 = tl.where(m24, gate * sig_g, 0.0)
                psi1 = tl.where(m24, sig_g * (1.0 + gate * (1.0 - sig_g)), 0.0)
                hid = psi0 * val
                rad = tl.dot(hid, w2, allow_tf32=False)

            dot_g = tl.dot(dot_rbf, w1_g, allow_tf32=False)
            dot_v = tl.dot(dot_rbf, w1_v, allow_tf32=False)
            dot_h = psi1 * val * dot_g + psi0 * dot_v
            dot_rad = tl.dot(dot_h, w2, allow_tf32=False)

            sc = tl.load(GAMMA_ptr + pid[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
            sh = tl.load(BETA_ptr + pid[:, None] * 16 + r16[None, :], mask=m[:, None], other=0.0)
            raw = rad * sc + sh
            phi = raw * env[:, None]
            dot_phi = dot_env[:, None] * raw + (env[:, None] * sc) * dot_rad

            acc_dot_d0 += tl.sum(2.0 * env * dot_env, axis=0)
            acc_dot_dp += tl.sum(4.0 * env * env * env * dot_env, axis=0)
            acc_dot_r0 += tl.sum(dot_phi, axis=0)

            snorm = ux * ux + uy * uy + uz * uz
            b1 = ux; b2 = uy; b3 = uz
            b4 = sqrt3 * ux * uy; b5 = sqrt3 * uy * uz
            b6 = 0.5 * (3.0 * uz * uz - snorm)
            b7 = sqrt3 * ux * uz; b8 = half_sqrt3 * (ux * ux - uy * uy)

            db1 = dux; db2 = duy; db3 = duz
            db4 = sqrt3 * (dux * uy + ux * duy)
            db5 = sqrt3 * (duy * uz + uy * duz)
            db6 = 2.0 * uz * duz - ux * dux - uy * duy
            db7 = sqrt3 * (dux * uz + ux * duz)
            db8 = sqrt3 * (ux * dux - uy * duy)

            h_t = tl.where(r16[:, None] == 0, b1[None, :],
                  tl.where(r16[:, None] == 1, b2[None, :],
                  tl.where(r16[:, None] == 2, b3[None, :],
                  tl.where(r16[:, None] == 3, b4[None, :],
                  tl.where(r16[:, None] == 4, b5[None, :],
                  tl.where(r16[:, None] == 5, b6[None, :],
                  tl.where(r16[:, None] == 6, b7[None, :],
                  tl.where(r16[:, None] == 7, b8[None, :], 0.0))))))))
            dh_t = tl.where(r16[:, None] == 0, db1[None, :],
                   tl.where(r16[:, None] == 1, db2[None, :],
                   tl.where(r16[:, None] == 2, db3[None, :],
                   tl.where(r16[:, None] == 3, db4[None, :],
                   tl.where(r16[:, None] == 4, db5[None, :],
                   tl.where(r16[:, None] == 5, db6[None, :],
                   tl.where(r16[:, None] == 6, db7[None, :],
                   tl.where(r16[:, None] == 7, db8[None, :], 0.0))))))))

            w1_ang = dot_env[:, None] * phi + env[:, None] * dot_phi
            w2_ang = env[:, None] * phi
            acc_dot_ang += tl.dot(h_t, w1_ang, allow_tf32=False) + tl.dot(dh_t, w2_ang, allow_tf32=False)

        dot_div0 = acc_dot_d0 * (0.5 * inv_d0) * amask_i
        dot_divp = acc_dot_dp * (0.5 * inv_dp) * amask_i
        tl.store(DOT_DIV_ptr + idx * 2 + 0, dot_div0)
        tl.store(DOT_DIV_ptr + idx * 2 + 1, dot_divp)

        m_base = M_BUF_ptr + idx * 40
        dm_base = DOT_M_ptr + idx * 40
        m0 = tl.load(m_base + r16, mask=r16 < 8, other=0.0)
        tl.store(dm_base + r16, (acc_dot_r0 - m0 * dot_div0) * inv_d0 * amask_i, mask=r16 < 8)

        row_idx = r16[:, None]
        col_idx = r16[None, :]
        m_ang = (row_idx < 8) & (col_idx < 4)
        m_ang_val = tl.load(m_base + 8 + row_idx * 4 + col_idx, mask=m_ang, other=0.0)
        dot_m_ang = (acc_dot_ang - m_ang_val * dot_divp) * inv_dp * amask_i
        tl.store(dm_base + 8 + row_idx * 4 + col_idx, dot_m_ang, mask=m_ang)

    # ==========================================================================
    # Kernel 9: Readout Tangent (JVP) Forward -> DOT_DESC [N, 70]
    # ==========================================================================
    @triton.jit
    def _train_readout_jvp_kernel(
        M_BUF_ptr,     # [N, 40] fp32
        DOT_M_ptr,     # [N, 40] fp32
        DOT_DIV_ptr,   # [N, 2] fp32
        WA1_ptr,       # [4, 4] fp32
        WA2_ptr,       # [4, 4] fp32
        WP2_ptr,       # [4, 2] fp32
        INVSTD_ptr,    # [70] fp32
        DOT_DESC_ptr,  # [N, 70] fp32 OUTPUT
        N,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        mb = M_BUF_ptr + idx * 40
        dmb = DOT_M_ptr + idx * 40
        ob = DOT_DESC_ptr + idx * 70

        for c in tl.static_range(8):
            tl.store(ob + c, tl.load(dmb + c, mask=m, other=0.0) * tl.load(INVSTD_ptr + c), mask=m)

        # M1 & dot_M1 -> V & dV
        a1_00 = tl.load(WA1_ptr + 0) + 1.0; a1_01 = tl.load(WA1_ptr + 1); a1_02 = tl.load(WA1_ptr + 2); a1_03 = tl.load(WA1_ptr + 3)
        a1_10 = tl.load(WA1_ptr + 4); a1_11 = tl.load(WA1_ptr + 5) + 1.0; a1_12 = tl.load(WA1_ptr + 6); a1_13 = tl.load(WA1_ptr + 7)
        a1_20 = tl.load(WA1_ptr + 8); a1_21 = tl.load(WA1_ptr + 9); a1_22 = tl.load(WA1_ptr + 10) + 1.0; a1_23 = tl.load(WA1_ptr + 11)
        a1_30 = tl.load(WA1_ptr + 12); a1_31 = tl.load(WA1_ptr + 13); a1_32 = tl.load(WA1_ptr + 14); a1_33 = tl.load(WA1_ptr + 15) + 1.0

        r0 = tl.load(mb+8,mask=m,other=0.0); r1 = tl.load(mb+9,mask=m,other=0.0); r2 = tl.load(mb+10,mask=m,other=0.0); r3 = tl.load(mb+11,mask=m,other=0.0)
        v0x = r0*a1_00+r1*a1_10+r2*a1_20+r3*a1_30; v1x = r0*a1_01+r1*a1_11+r2*a1_21+r3*a1_31; v2x = r0*a1_02+r1*a1_12+r2*a1_22+r3*a1_32; v3x = r0*a1_03+r1*a1_13+r2*a1_23+r3*a1_33
        r0 = tl.load(mb+12,mask=m,other=0.0); r1 = tl.load(mb+13,mask=m,other=0.0); r2 = tl.load(mb+14,mask=m,other=0.0); r3 = tl.load(mb+15,mask=m,other=0.0)
        v0y = r0*a1_00+r1*a1_10+r2*a1_20+r3*a1_30; v1y = r0*a1_01+r1*a1_11+r2*a1_21+r3*a1_31; v2y = r0*a1_02+r1*a1_12+r2*a1_22+r3*a1_32; v3y = r0*a1_03+r1*a1_13+r2*a1_23+r3*a1_33
        r0 = tl.load(mb+16,mask=m,other=0.0); r1 = tl.load(mb+17,mask=m,other=0.0); r2 = tl.load(mb+18,mask=m,other=0.0); r3 = tl.load(mb+19,mask=m,other=0.0)
        v0z = r0*a1_00+r1*a1_10+r2*a1_20+r3*a1_30; v1z = r0*a1_01+r1*a1_11+r2*a1_21+r3*a1_31; v2z = r0*a1_02+r1*a1_12+r2*a1_22+r3*a1_32; v3z = r0*a1_03+r1*a1_13+r2*a1_23+r3*a1_33

        r0 = tl.load(dmb+8,mask=m,other=0.0); r1 = tl.load(dmb+9,mask=m,other=0.0); r2 = tl.load(dmb+10,mask=m,other=0.0); r3 = tl.load(dmb+11,mask=m,other=0.0)
        dv0x = r0*a1_00+r1*a1_10+r2*a1_20+r3*a1_30; dv1x = r0*a1_01+r1*a1_11+r2*a1_21+r3*a1_31; dv2x = r0*a1_02+r1*a1_12+r2*a1_22+r3*a1_32; dv3x = r0*a1_03+r1*a1_13+r2*a1_23+r3*a1_33
        r0 = tl.load(dmb+12,mask=m,other=0.0); r1 = tl.load(dmb+13,mask=m,other=0.0); r2 = tl.load(dmb+14,mask=m,other=0.0); r3 = tl.load(dmb+15,mask=m,other=0.0)
        dv0y = r0*a1_00+r1*a1_10+r2*a1_20+r3*a1_30; dv1y = r0*a1_01+r1*a1_11+r2*a1_21+r3*a1_31; dv2y = r0*a1_02+r1*a1_12+r2*a1_22+r3*a1_32; dv3y = r0*a1_03+r1*a1_13+r2*a1_23+r3*a1_33
        r0 = tl.load(dmb+16,mask=m,other=0.0); r1 = tl.load(dmb+17,mask=m,other=0.0); r2 = tl.load(dmb+18,mask=m,other=0.0); r3 = tl.load(dmb+19,mask=m,other=0.0)
        dv0z = r0*a1_00+r1*a1_10+r2*a1_20+r3*a1_30; dv1z = r0*a1_01+r1*a1_11+r2*a1_21+r3*a1_31; dv2z = r0*a1_02+r1*a1_12+r2*a1_22+r3*a1_32; dv3z = r0*a1_03+r1*a1_13+r2*a1_23+r3*a1_33

        sqrt2 = 1.4142135623730951
        tl.store(ob+8,  (2.0*(dv0x*v0x+dv0y*v0y+dv0z*v0z)) * tl.load(INVSTD_ptr+8), mask=m)
        tl.store(ob+9,  sqrt2*(dv0x*v1x+dv0y*v1y+dv0z*v1z + v0x*dv1x+v0y*dv1y+v0z*dv1z) * tl.load(INVSTD_ptr+9), mask=m)
        tl.store(ob+10, sqrt2*(dv0x*v2x+dv0y*v2y+dv0z*v2z + v0x*dv2x+v0y*dv2y+v0z*dv2z) * tl.load(INVSTD_ptr+10), mask=m)
        tl.store(ob+11, sqrt2*(dv0x*v3x+dv0y*v3y+dv0z*v3z + v0x*dv3x+v0y*dv3y+v0z*dv3z) * tl.load(INVSTD_ptr+11), mask=m)
        tl.store(ob+12, (2.0*(dv1x*v1x+dv1y*v1y+dv1z*v1z)) * tl.load(INVSTD_ptr+12), mask=m)
        tl.store(ob+13, sqrt2*(dv1x*v2x+dv1y*v2y+dv1z*v2z + v1x*dv2x+v1y*dv2y+v1z*dv2z) * tl.load(INVSTD_ptr+13), mask=m)
        tl.store(ob+14, sqrt2*(dv1x*v3x+dv1y*v3y+dv1z*v3z + v1x*dv3x+v1y*dv3y+v1z*dv3z) * tl.load(INVSTD_ptr+14), mask=m)
        tl.store(ob+15, (2.0*(dv2x*v2x+dv2y*v2y+dv2z*v2z)) * tl.load(INVSTD_ptr+15), mask=m)
        tl.store(ob+16, sqrt2*(dv2x*v3x+dv2y*v3y+dv2z*v3z + v2x*dv3x+v2y*dv3y+v2z*dv3z) * tl.load(INVSTD_ptr+16), mask=m)
        tl.store(ob+17, (2.0*(dv3x*v3x+dv3y*v3y+dv3z*v3z)) * tl.load(INVSTD_ptr+17), mask=m)

        # M2 & dot_M2 -> G2 JVP, p,q, dp,dq
        a2_00 = tl.load(WA2_ptr + 0) + 1.0; a2_01 = tl.load(WA2_ptr + 1); a2_02 = tl.load(WA2_ptr + 2); a2_03 = tl.load(WA2_ptr + 3)
        a2_10 = tl.load(WA2_ptr + 4); a2_11 = tl.load(WA2_ptr + 5) + 1.0; a2_12 = tl.load(WA2_ptr + 6); a2_13 = tl.load(WA2_ptr + 7)
        a2_20 = tl.load(WA2_ptr + 8); a2_21 = tl.load(WA2_ptr + 9); a2_22 = tl.load(WA2_ptr + 10) + 1.0; a2_23 = tl.load(WA2_ptr + 11)
        a2_30 = tl.load(WA2_ptr + 12); a2_31 = tl.load(WA2_ptr + 13); a2_32 = tl.load(WA2_ptr + 14); a2_33 = tl.load(WA2_ptr + 15) + 1.0

        wp_00 = tl.load(WP2_ptr + 0); wp_01 = tl.load(WP2_ptr + 1)
        wp_10 = tl.load(WP2_ptr + 2); wp_11 = tl.load(WP2_ptr + 3)
        wp_20 = tl.load(WP2_ptr + 4); wp_21 = tl.load(WP2_ptr + 5)
        wp_30 = tl.load(WP2_ptr + 6); wp_31 = tl.load(WP2_ptr + 7)

        dg2_00 = tl.zeros([BLOCK], dtype=tl.float32); dg2_01 = tl.zeros([BLOCK], dtype=tl.float32)
        dg2_02 = tl.zeros([BLOCK], dtype=tl.float32); dg2_03 = tl.zeros([BLOCK], dtype=tl.float32)
        dg2_11 = tl.zeros([BLOCK], dtype=tl.float32); dg2_12 = tl.zeros([BLOCK], dtype=tl.float32)
        dg2_13 = tl.zeros([BLOCK], dtype=tl.float32); dg2_22 = tl.zeros([BLOCK], dtype=tl.float32)
        dg2_23 = tl.zeros([BLOCK], dtype=tl.float32); dg2_33 = tl.zeros([BLOCK], dtype=tl.float32)

        # Component 0
        r0 = tl.load(mb+20,mask=m,other=0.0); r1 = tl.load(mb+21,mask=m,other=0.0); r2 = tl.load(mb+22,mask=m,other=0.0); r3 = tl.load(mb+23,mask=m,other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        dr0 = tl.load(dmb+20,mask=m,other=0.0); dr1 = tl.load(dmb+21,mask=m,other=0.0); dr2 = tl.load(dmb+22,mask=m,other=0.0); dr3 = tl.load(dmb+23,mask=m,other=0.0)
        dt0 = dr0*a2_00+dr1*a2_10+dr2*a2_20+dr3*a2_30; dt1 = dr0*a2_01+dr1*a2_11+dr2*a2_21+dr3*a2_31; dt2 = dr0*a2_02+dr1*a2_12+dr2*a2_22+dr3*a2_32; dt3 = dr0*a2_03+dr1*a2_13+dr2*a2_23+dr3*a2_33
        dg2_00 += 2.0*dt0*t0; dg2_01 += dt0*t1+t0*dt1; dg2_02 += dt0*t2+t0*dt2; dg2_03 += dt0*t3+t0*dt3
        dg2_11 += 2.0*dt1*t1; dg2_12 += dt1*t2+t1*dt2; dg2_13 += dt1*t3+t1*dt3; dg2_22 += 2.0*dt2*t2; dg2_23 += dt2*t3+t2*dt3; dg2_33 += 2.0*dt3*t3
        p0 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q0 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31
        dp0 = dt0*wp_00+dt1*wp_10+dt2*wp_20+dt3*wp_30; dq0 = dt0*wp_01+dt1*wp_11+dt2*wp_21+dt3*wp_31

        # Component 1
        r0 = tl.load(mb+24,mask=m,other=0.0); r1 = tl.load(mb+25,mask=m,other=0.0); r2 = tl.load(mb+26,mask=m,other=0.0); r3 = tl.load(mb+27,mask=m,other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        dr0 = tl.load(dmb+24,mask=m,other=0.0); dr1 = tl.load(dmb+25,mask=m,other=0.0); dr2 = tl.load(dmb+26,mask=m,other=0.0); dr3 = tl.load(dmb+27,mask=m,other=0.0)
        dt0 = dr0*a2_00+dr1*a2_10+dr2*a2_20+dr3*a2_30; dt1 = dr0*a2_01+dr1*a2_11+dr2*a2_21+dr3*a2_31; dt2 = dr0*a2_02+dr1*a2_12+dr2*a2_22+dr3*a2_32; dt3 = dr0*a2_03+dr1*a2_13+dr2*a2_23+dr3*a2_33
        dg2_00 += 2.0*dt0*t0; dg2_01 += dt0*t1+t0*dt1; dg2_02 += dt0*t2+t0*dt2; dg2_03 += dt0*t3+t0*dt3
        dg2_11 += 2.0*dt1*t1; dg2_12 += dt1*t2+t1*dt2; dg2_13 += dt1*t3+t1*dt3; dg2_22 += 2.0*dt2*t2; dg2_23 += dt2*t3+t2*dt3; dg2_33 += 2.0*dt3*t3
        p1 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q1 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31
        dp1 = dt0*wp_00+dt1*wp_10+dt2*wp_20+dt3*wp_30; dq1 = dt0*wp_01+dt1*wp_11+dt2*wp_21+dt3*wp_31

        # Component 2
        r0 = tl.load(mb+28,mask=m,other=0.0); r1 = tl.load(mb+29,mask=m,other=0.0); r2 = tl.load(mb+30,mask=m,other=0.0); r3 = tl.load(mb+31,mask=m,other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        dr0 = tl.load(dmb+28,mask=m,other=0.0); dr1 = tl.load(dmb+29,mask=m,other=0.0); dr2 = tl.load(dmb+30,mask=m,other=0.0); dr3 = tl.load(dmb+31,mask=m,other=0.0)
        dt0 = dr0*a2_00+dr1*a2_10+dr2*a2_20+dr3*a2_30; dt1 = dr0*a2_01+dr1*a2_11+dr2*a2_21+dr3*a2_31; dt2 = dr0*a2_02+dr1*a2_12+dr2*a2_22+dr3*a2_32; dt3 = dr0*a2_03+dr1*a2_13+dr2*a2_23+dr3*a2_33
        dg2_00 += 2.0*dt0*t0; dg2_01 += dt0*t1+t0*dt1; dg2_02 += dt0*t2+t0*dt2; dg2_03 += dt0*t3+t0*dt3
        dg2_11 += 2.0*dt1*t1; dg2_12 += dt1*t2+t1*dt2; dg2_13 += dt1*t3+t1*dt3; dg2_22 += 2.0*dt2*t2; dg2_23 += dt2*t3+t2*dt3; dg2_33 += 2.0*dt3*t3
        p2 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q2 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31
        dp2 = dt0*wp_00+dt1*wp_10+dt2*wp_20+dt3*wp_30; dq2 = dt0*wp_01+dt1*wp_11+dt2*wp_21+dt3*wp_31

        # Component 3
        r0 = tl.load(mb+32,mask=m,other=0.0); r1 = tl.load(mb+33,mask=m,other=0.0); r2 = tl.load(mb+34,mask=m,other=0.0); r3 = tl.load(mb+35,mask=m,other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        dr0 = tl.load(dmb+32,mask=m,other=0.0); dr1 = tl.load(dmb+33,mask=m,other=0.0); dr2 = tl.load(dmb+34,mask=m,other=0.0); dr3 = tl.load(dmb+35,mask=m,other=0.0)
        dt0 = dr0*a2_00+dr1*a2_10+dr2*a2_20+dr3*a2_30; dt1 = dr0*a2_01+dr1*a2_11+dr2*a2_21+dr3*a2_31; dt2 = dr0*a2_02+dr1*a2_12+dr2*a2_22+dr3*a2_32; dt3 = dr0*a2_03+dr1*a2_13+dr2*a2_23+dr3*a2_33
        dg2_00 += 2.0*dt0*t0; dg2_01 += dt0*t1+t0*dt1; dg2_02 += dt0*t2+t0*dt2; dg2_03 += dt0*t3+t0*dt3
        dg2_11 += 2.0*dt1*t1; dg2_12 += dt1*t2+t1*dt2; dg2_13 += dt1*t3+t1*dt3; dg2_22 += 2.0*dt2*t2; dg2_23 += dt2*t3+t2*dt3; dg2_33 += 2.0*dt3*t3
        p3 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q3 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31
        dp3 = dt0*wp_00+dt1*wp_10+dt2*wp_20+dt3*wp_30; dq3 = dt0*wp_01+dt1*wp_11+dt2*wp_21+dt3*wp_31

        # Component 4
        r0 = tl.load(mb+36,mask=m,other=0.0); r1 = tl.load(mb+37,mask=m,other=0.0); r2 = tl.load(mb+38,mask=m,other=0.0); r3 = tl.load(mb+39,mask=m,other=0.0)
        t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31; t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
        dr0 = tl.load(dmb+36,mask=m,other=0.0); dr1 = tl.load(dmb+37,mask=m,other=0.0); dr2 = tl.load(dmb+38,mask=m,other=0.0); dr3 = tl.load(dmb+39,mask=m,other=0.0)
        dt0 = dr0*a2_00+dr1*a2_10+dr2*a2_20+dr3*a2_30; dt1 = dr0*a2_01+dr1*a2_11+dr2*a2_21+dr3*a2_31; dt2 = dr0*a2_02+dr1*a2_12+dr2*a2_22+dr3*a2_32; dt3 = dr0*a2_03+dr1*a2_13+dr2*a2_23+dr3*a2_33
        dg2_00 += 2.0*dt0*t0; dg2_01 += dt0*t1+t0*dt1; dg2_02 += dt0*t2+t0*dt2; dg2_03 += dt0*t3+t0*dt3
        dg2_11 += 2.0*dt1*t1; dg2_12 += dt1*t2+t1*dt2; dg2_13 += dt1*t3+t1*dt3; dg2_22 += 2.0*dt2*t2; dg2_23 += dt2*t3+t2*dt3; dg2_33 += 2.0*dt3*t3
        p4 = t0*wp_00+t1*wp_10+t2*wp_20+t3*wp_30; q4 = t0*wp_01+t1*wp_11+t2*wp_21+t3*wp_31
        dp4 = dt0*wp_00+dt1*wp_10+dt2*wp_20+dt3*wp_30; dq4 = dt0*wp_01+dt1*wp_11+dt2*wp_21+dt3*wp_31

        tl.store(ob+18, dg2_00 * tl.load(INVSTD_ptr+18), mask=m)
        tl.store(ob+19, dg2_01 * sqrt2 * tl.load(INVSTD_ptr+19), mask=m)
        tl.store(ob+20, dg2_02 * sqrt2 * tl.load(INVSTD_ptr+20), mask=m)
        tl.store(ob+21, dg2_03 * sqrt2 * tl.load(INVSTD_ptr+21), mask=m)
        tl.store(ob+22, dg2_11 * tl.load(INVSTD_ptr+22), mask=m)
        tl.store(ob+23, dg2_12 * sqrt2 * tl.load(INVSTD_ptr+23), mask=m)
        tl.store(ob+24, dg2_13 * sqrt2 * tl.load(INVSTD_ptr+24), mask=m)
        tl.store(ob+25, dg2_22 * tl.load(INVSTD_ptr+25), mask=m)
        tl.store(ob+26, dg2_23 * sqrt2 * tl.load(INVSTD_ptr+26), mask=m)
        tl.store(ob+27, dg2_33 * tl.load(INVSTD_ptr+27), mask=m)

        # Q0, Q1, dQ0, dQ1 -> u0, u1, du0, du1
        inv_s2 = 0.7071067811865475; inv_s6 = 0.4082482904638631
        Q0_xy = p0*inv_s2; Q0_yz = p1*inv_s2; Q0_xz = p3*inv_s2
        Q0_xx = -p2*inv_s6 + p4*inv_s2; Q0_yy = -p2*inv_s6 - p4*inv_s2; Q0_zz = 2.0*p2*inv_s6
        Q1_xy = q0*inv_s2; Q1_yz = q1*inv_s2; Q1_xz = q3*inv_s2
        Q1_xx = -q2*inv_s6 + q4*inv_s2; Q1_yy = -q2*inv_s6 - q4*inv_s2; Q1_zz = 2.0*q2*inv_s6

        dQ0_xy = dp0*inv_s2; dQ0_yz = dp1*inv_s2; dQ0_xz = dp3*inv_s2
        dQ0_xx = -dp2*inv_s6 + dp4*inv_s2; dQ0_yy = -dp2*inv_s6 - dp4*inv_s2; dQ0_zz = 2.0*dp2*inv_s6
        dQ1_xy = dq0*inv_s2; dQ1_yz = dq1*inv_s2; dQ1_xz = dq3*inv_s2
        dQ1_xx = -dq2*inv_s6 + dq4*inv_s2; dQ1_yy = -dq2*inv_s6 - dq4*inv_s2; dQ1_zz = 2.0*dq2*inv_s6

        u00x = Q0_xx*v0x+Q0_xy*v0y+Q0_xz*v0z; u00y = Q0_xy*v0x+Q0_yy*v0y+Q0_yz*v0z; u00z = Q0_xz*v0x+Q0_yz*v0y+Q0_zz*v0z
        u01x = Q0_xx*v1x+Q0_xy*v1y+Q0_xz*v1z; u01y = Q0_xy*v1x+Q0_yy*v1y+Q0_yz*v1z; u01z = Q0_xz*v1x+Q0_yz*v1y+Q0_zz*v1z
        u02x = Q0_xx*v2x+Q0_xy*v2y+Q0_xz*v2z; u02y = Q0_xy*v2x+Q0_yy*v2y+Q0_yz*v2z; u02z = Q0_xz*v2x+Q0_yz*v2y+Q0_zz*v2z
        u03x = Q0_xx*v3x+Q0_xy*v3y+Q0_xz*v3z; u03y = Q0_xy*v3x+Q0_yy*v3y+Q0_yz*v3z; u03z = Q0_xz*v3x+Q0_yz*v3y+Q0_zz*v3z

        u10x = Q1_xx*v0x+Q1_xy*v0y+Q1_xz*v0z; u10y = Q1_xy*v0x+Q1_yy*v0y+Q1_yz*v0z; u10z = Q1_xz*v0x+Q1_yz*v0y+Q1_zz*v0z
        u11x = Q1_xx*v1x+Q1_xy*v1y+Q1_xz*v1z; u11y = Q1_xy*v1x+Q1_yy*v1y+Q1_yz*v1z; u11z = Q1_xz*v1x+Q1_yz*v1y+Q1_zz*v1z
        u12x = Q1_xx*v2x+Q1_xy*v2y+Q1_xz*v2z; u12y = Q1_xy*v2x+Q1_yy*v2y+Q1_yz*v2z; u12z = Q1_xz*v2x+Q1_yz*v2y+Q1_zz*v2z
        u13x = Q1_xx*v3x+Q1_xy*v3y+Q1_xz*v3z; u13y = Q1_xy*v3x+Q1_yy*v3y+Q1_yz*v3z; u13z = Q1_xz*v3x+Q1_yz*v3y+Q1_zz*v3z

        du00x = dQ0_xx*v0x+dQ0_xy*v0y+dQ0_xz*v0z + Q0_xx*dv0x+Q0_xy*dv0y+Q0_xz*dv0z
        du00y = dQ0_xy*v0x+dQ0_yy*v0y+dQ0_yz*v0z + Q0_xy*dv0x+Q0_yy*dv0y+Q0_yz*dv0z
        du00z = dQ0_xz*v0x+dQ0_yz*v0y+dQ0_zz*v0z + Q0_xz*dv0x+Q0_yz*dv0y+Q0_zz*dv0z
        du01x = dQ0_xx*v1x+dQ0_xy*v1y+dQ0_xz*v1z + Q0_xx*dv1x+Q0_xy*dv1y+Q0_xz*dv1z
        du01y = dQ0_xy*v1x+dQ0_yy*v1y+dQ0_yz*v1z + Q0_xy*dv1x+Q0_yy*dv1y+Q0_yz*dv1z
        du01z = dQ0_xz*v1x+dQ0_yz*v1y+dQ0_zz*v1z + Q0_xz*dv1x+Q0_yz*dv1y+Q0_zz*dv1z
        du02x = dQ0_xx*v2x+dQ0_xy*v2y+dQ0_xz*v2z + Q0_xx*dv2x+Q0_xy*dv2y+Q0_xz*dv2z
        du02y = dQ0_xy*v2x+dQ0_yy*v2y+dQ0_yz*v2z + Q0_xy*dv2x+Q0_yy*dv2y+Q0_yz*dv2z
        du02z = dQ0_xz*v2x+dQ0_yz*v2y+dQ0_zz*v2z + Q0_xz*dv2x+Q0_yz*dv2y+Q0_zz*dv2z
        du03x = dQ0_xx*v3x+dQ0_xy*v3y+dQ0_xz*v3z + Q0_xx*dv3x+Q0_xy*dv3y+Q0_xz*dv3z
        du03y = dQ0_xy*v3x+dQ0_yy*v3y+dQ0_yz*v3z + Q0_xy*dv3x+Q0_yy*dv3y+Q0_yz*dv3z
        du03z = dQ0_xz*v3x+dQ0_yz*v3y+dQ0_zz*v3z + Q0_xz*dv3x+Q0_yz*dv3y+Q0_zz*dv3z

        du10x = dQ1_xx*v0x+dQ1_xy*v0y+dQ1_xz*v0z + Q1_xx*dv0x+Q1_xy*dv0y+Q1_xz*dv0z
        du10y = dQ1_xy*v0x+dQ1_yy*v0y+dQ1_yz*v0z + Q1_xy*dv0x+Q1_yy*dv0y+Q1_yz*dv0z
        du10z = dQ1_xz*v0x+dQ1_yz*v0y+dQ1_zz*v0z + Q1_xz*dv0x+Q1_yz*dv0y+Q1_zz*dv0z
        du11x = dQ1_xx*v1x+dQ1_xy*v1y+dQ1_xz*v1z + Q1_xx*dv1x+Q1_xy*dv1y+Q1_xz*dv1z
        du11y = dQ1_xy*v1x+dQ1_yy*v1y+dQ1_yz*v1z + Q1_xy*dv1x+Q1_yy*dv1y+Q1_yz*dv1z
        du11z = dQ1_xz*v1x+dQ1_yz*v1y+dQ1_zz*v1z + Q1_xz*dv1x+Q1_yz*dv1y+Q1_zz*dv1z
        du12x = dQ1_xx*v2x+dQ1_xy*v2y+dQ1_xz*v2z + Q1_xx*dv2x+Q1_xy*dv2y+Q1_xz*dv2z
        du12y = dQ1_xy*v2x+dQ1_yy*v2y+dQ1_yz*v2z + Q1_xy*dv2x+Q1_yy*dv2y+Q1_yz*dv2z
        du12z = dQ1_xz*v2x+dQ1_yz*v2y+dQ1_zz*v2z + Q1_xz*dv2x+Q1_yz*dv2y+Q1_zz*dv2z
        du13x = dQ1_xx*v3x+dQ1_xy*v3y+dQ1_xz*v3z + Q1_xx*dv3x+Q1_xy*dv3y+Q1_xz*dv3z
        du13y = dQ1_xy*v3x+dQ1_yy*v3y+dQ1_yz*v3z + Q1_xy*dv3x+Q1_yy*dv3y+Q1_yz*dv3z
        du13z = dQ1_xz*v3x+dQ1_yz*v3y+dQ1_zz*v3z + Q1_xz*dv3x+Q1_yz*dv3y+Q1_zz*dv3z

        c112 = -0.4472135954999579; c112_s2 = -0.6324555320336759
        tl.store(ob+28, c112*(dv0x*u00x+dv0y*u00y+dv0z*u00z + v0x*du00x+v0y*du00y+v0z*du00z)*tl.load(INVSTD_ptr+28), mask=m)
        tl.store(ob+29, c112*(dv0x*u10x+dv0y*u10y+dv0z*u10z + v0x*du10x+v0y*du10y+v0z*du10z)*tl.load(INVSTD_ptr+29), mask=m)
        tl.store(ob+30, c112_s2*(dv0x*u01x+dv0y*u01y+dv0z*u01z + v0x*du01x+v0y*du01y+v0z*du01z)*tl.load(INVSTD_ptr+30), mask=m)
        tl.store(ob+31, c112_s2*(dv0x*u11x+dv0y*u11y+dv0z*u11z + v0x*du11x+v0y*du11y+v0z*du11z)*tl.load(INVSTD_ptr+31), mask=m)
        tl.store(ob+32, c112_s2*(dv0x*u02x+dv0y*u02y+dv0z*u02z + v0x*du02x+v0y*du02y+v0z*du02z)*tl.load(INVSTD_ptr+32), mask=m)
        tl.store(ob+33, c112_s2*(dv0x*u12x+dv0y*u12y+dv0z*u12z + v0x*du12x+v0y*du12y+v0z*du12z)*tl.load(INVSTD_ptr+33), mask=m)
        tl.store(ob+34, c112_s2*(dv0x*u03x+dv0y*u03y+dv0z*u03z + v0x*du03x+v0y*du03y+v0z*du03z)*tl.load(INVSTD_ptr+34), mask=m)
        tl.store(ob+35, c112_s2*(dv0x*u13x+dv0y*u13y+dv0z*u13z + v0x*du13x+v0y*du13y+v0z*du13z)*tl.load(INVSTD_ptr+35), mask=m)
        tl.store(ob+36, c112*(dv1x*u01x+dv1y*u01y+dv1z*u01z + v1x*du01x+v1y*du01y+v1z*du01z)*tl.load(INVSTD_ptr+36), mask=m)
        tl.store(ob+37, c112*(dv1x*u11x+dv1y*u11y+dv1z*u11z + v1x*du11x+v1y*du11y+v1z*du11z)*tl.load(INVSTD_ptr+37), mask=m)
        tl.store(ob+38, c112_s2*(dv1x*u02x+dv1y*u02y+dv1z*u02z + v1x*du02x+v1y*du02y+v1z*du02z)*tl.load(INVSTD_ptr+38), mask=m)
        tl.store(ob+39, c112_s2*(dv1x*u12x+dv1y*u12y+dv1z*u12z + v1x*du12x+v1y*du12y+v1z*du12z)*tl.load(INVSTD_ptr+39), mask=m)
        tl.store(ob+40, c112_s2*(dv1x*u03x+dv1y*u03y+dv1z*u03z + v1x*du03x+v1y*du03y+v1z*du03z)*tl.load(INVSTD_ptr+40), mask=m)
        tl.store(ob+41, c112_s2*(dv1x*u13x+dv1y*u13y+dv1z*u13z + v1x*du13x+v1y*du13y+v1z*du13z)*tl.load(INVSTD_ptr+41), mask=m)
        tl.store(ob+42, c112*(dv2x*u02x+dv2y*u02y+dv2z*u02z + v2x*du02x+v2y*du02y+v2z*du02z)*tl.load(INVSTD_ptr+42), mask=m)
        tl.store(ob+43, c112*(dv2x*u12x+dv2y*u12y+dv2z*u12z + v2x*du12x+v2y*du12y+v2z*du12z)*tl.load(INVSTD_ptr+43), mask=m)
        tl.store(ob+44, c112_s2*(dv2x*u03x+dv2y*u03y+dv2z*u03z + v2x*du03x+v2y*du03y+v2z*du03z)*tl.load(INVSTD_ptr+44), mask=m)
        tl.store(ob+45, c112_s2*(dv2x*u13x+dv2y*u13y+dv2z*u13z + v2x*du13x+v2y*du13y+v2z*du13z)*tl.load(INVSTD_ptr+45), mask=m)
        tl.store(ob+46, c112*(dv3x*u03x+dv3y*u03y+dv3z*u03z + v3x*du03x+v3y*du03y+v3z*du03z)*tl.load(INVSTD_ptr+46), mask=m)
        tl.store(ob+47, c112*(dv3x*u13x+dv3y*u13y+dv3z*u13z + v3x*du13x+v3y*du13y+v3z*du13z)*tl.load(INVSTD_ptr+47), mask=m)

        # B222 JVP
        c1 = 0.23904572186687872; c2 = 0.20701966780270625; sqrt3 = 1.7320508075688772
        pp0 = 2.0*(c1*p0*p2 - c2*p1*p3); pp1 = -c1*p1*p2 + 2.0*c2*(p1*p4 - p0*p3)
        pp2 = c1*(p0*p0 + p4*p4 - 0.5*(p1*p1 + p3*p3) - p2*p2)
        pp3 = -c1*p3*p2 - 2.0*c2*(p3*p4 + p0*p1); pp4 = 2.0*c1*p4*p2 + c2*(p1*p1 - p3*p3)

        pq0 = c1*(p0*q2 + q0*p2) - c2*(p1*q3 + p3*q1)
        pq1 = -0.5*c1*(p1*q2 + q1*p2) + c2*(p1*q4 + q1*p4 - p0*q3 - q0*p3)
        pq2 = c1*(p0*q0 + p4*q4 - 0.5*(p1*q1 + p3*q3) - p2*q2)
        pq3 = -0.5*c1*(p3*q2 + q3*p2) + c2*(-p3*q4 - q3*p4 - p0*q1 - q0*p1)
        pq4 = c1*(p4*q2 + q4*p2) + c2*(p1*q1 - p3*q3)

        qq0 = 2.0*(c1*q0*q2 - c2*q1*q3); qq1 = -c1*q1*q2 + 2.0*c2*(q1*q4 - q0*q3)
        qq2 = c1*(q0*q0 + q4*q4 - 0.5*(q1*q1 + q3*q3) - q2*q2)
        qq3 = -c1*q3*q2 - 2.0*c2*(q3*q4 + q0*q1); qq4 = 2.0*c1*q4*q2 + c2*(q1*q1 - q3*q3)

        dot_pp_dp = pp0*dp0 + pp1*dp1 + pp2*dp2 + pp3*dp3 + pp4*dp4
        dot_pp_dq = pp0*dq0 + pp1*dq1 + pp2*dq2 + pp3*dq3 + pp4*dq4
        dot_pq_dp = pq0*dp0 + pq1*dp1 + pq2*dp2 + pq3*dp3 + pq4*dp4
        dot_pq_dq = pq0*dq0 + pq1*dq1 + pq2*dq2 + pq3*dq3 + pq4*dq4
        dot_qq_dp = qq0*dp0 + qq1*dp1 + qq2*dp2 + qq3*dp3 + qq4*dp4
        dot_qq_dq = qq0*dq0 + qq1*dq1 + qq2*dq2 + qq3*dq3 + qq4*dq4

        tl.store(ob+48, 3.0*dot_pp_dp * tl.load(INVSTD_ptr+48), mask=m)
        tl.store(ob+49, sqrt3*(2.0*dot_pq_dp + dot_pp_dq) * tl.load(INVSTD_ptr+49), mask=m)
        tl.store(ob+50, sqrt3*(dot_qq_dp + 2.0*dot_pq_dq) * tl.load(INVSTD_ptr+50), mask=m)
        tl.store(ob+51, 3.0*dot_qq_dq * tl.load(INVSTD_ptr+51), mask=m)

        # Quartic JVP
        tl.store(ob+52, 2.0*(u00x*du00x+u00y*du00y+u00z*du00z)*tl.load(INVSTD_ptr+52), mask=m)
        tl.store(ob+53, 2.0*(u01x*du01x+u01y*du01y+u01z*du01z)*tl.load(INVSTD_ptr+53), mask=m)
        tl.store(ob+54, 2.0*(u02x*du02x+u02y*du02y+u02z*du02z)*tl.load(INVSTD_ptr+54), mask=m)
        tl.store(ob+55, 2.0*(u03x*du03x+u03y*du03y+u03z*du03z)*tl.load(INVSTD_ptr+55), mask=m)
        tl.store(ob+56, 2.0*(u10x*du10x+u10y*du10y+u10z*du10z)*tl.load(INVSTD_ptr+56), mask=m)
        tl.store(ob+57, 2.0*(u11x*du11x+u11y*du11y+u11z*du11z)*tl.load(INVSTD_ptr+57), mask=m)
        tl.store(ob+58, 2.0*(u12x*du12x+u12y*du12y+u12z*du12z)*tl.load(INVSTD_ptr+58), mask=m)
        tl.store(ob+59, 2.0*(u13x*du13x+u13y*du13y+u13z*du13z)*tl.load(INVSTD_ptr+59), mask=m)

        # Divisors JVP + zero tail for center type embedding
        tl.store(ob+60, tl.load(DOT_DIV_ptr + idx*2 + 0, mask=m, other=0.0) * tl.load(INVSTD_ptr+60), mask=m)
        tl.store(ob+61, tl.load(DOT_DIV_ptr + idx*2 + 1, mask=m, other=0.0) * tl.load(INVSTD_ptr+61), mask=m)
        z_blk = tl.zeros([BLOCK], dtype=tl.float32)
        for c in tl.static_range(8):
            tl.store(ob + 62 + c, z_blk, mask=m)

    # ==========================================================================
    # Kernel 10a: FittingNet Tangent Forward + 2nd-Order Backward (Atom-Parallel)
    # ==========================================================================
    @triton.jit
    def _train_fitting_bwd2_atoms_kernel(
        DOT_DESC_ptr,  # [N, 70] fp32
        Z0_ptr,        # [N, 96] fp32
        Z1_ptr,        # [N, 96] fp32
        Z2_ptr,        # [N, 96] fp32
        B_AMASK_ptr,   # [N] fp32
        GE_ptr,        # [B] fp32
        W0_ptr,        # [128, 128] fp32
        W1_ptr,        # [128, 128] fp32
        W2_ptr,        # [128, 128] fp32
        W3_ptr,        # [128] fp32
        TG_DESC_ptr,   # [N, 70] fp32 OUTPUT
        H0_ptr,        # [N, 96] fp32 OUTPUT
        H1_ptr,        # [N, 96] fp32 OUTPUT
        H2_ptr,        # [N, 96] fp32 OUTPUT
        DH0_ptr,       # [N, 96] fp32 OUTPUT
        DH1_ptr,       # [N, 96] fp32 OUTPUT
        DH2_ptr,       # [N, 96] fp32 OUTPUT
        GZ0_ptr,       # [N, 96] fp32 OUTPUT
        GZ1_ptr,       # [N, 96] fp32 OUTPUT
        GZ2_ptr,       # [N, 96] fp32 OUTPUT
        TGZ0_ptr,      # [N, 96] fp32 OUTPUT
        TGZ1_ptr,      # [N, 96] fp32 OUTPUT
        TGZ2_ptr,      # [N, 96] fp32 OUTPUT
        N,
        NAT,           # runtime int32
        BM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        m_row = rows < N
        c128 = tl.arange(0, 128)
        m70 = c128 < 70
        m96 = c128 < 96

        amask = tl.load(B_AMASK_ptr + rows, mask=m_row, other=0.0)
        b_idx = rows // NAT
        gE_i = tl.load(GE_ptr + b_idx, mask=m_row, other=0.0) * amask

        dx0 = tl.load(DOT_DESC_ptr + rows[:, None] * 70 + c128[None, :], mask=m_row[:, None] & m70[None, :], other=0.0) * amask[:, None]
        z0 = tl.load(Z0_ptr + rows[:, None] * 96 + c128[None, :], mask=m_row[:, None] & m96[None, :], other=0.0)
        z1 = tl.load(Z1_ptr + rows[:, None] * 96 + c128[None, :], mask=m_row[:, None] & m96[None, :], other=0.0)
        z2 = tl.load(Z2_ptr + rows[:, None] * 96 + c128[None, :], mask=m_row[:, None] & m96[None, :], other=0.0)

        s0 = tl.sigmoid(z0)
        s0_1 = tl.where(m96[None, :], s0 * (1.0 + z0 * (1.0 - s0)), 0.0)
        s0_2 = tl.where(m96[None, :], s0 * (1.0 - s0) * (2.0 + z0 * (1.0 - 2.0 * s0)), 0.0)
        h0 = tl.where(m96[None, :], (z0 * s0) * amask[:, None], 0.0)

        s1 = tl.sigmoid(z1)
        s1_1 = tl.where(m96[None, :], s1 * (1.0 + z1 * (1.0 - s1)), 0.0)
        s1_2 = tl.where(m96[None, :], s1 * (1.0 - s1) * (2.0 + z1 * (1.0 - 2.0 * s1)), 0.0)
        h1 = tl.where(m96[None, :], (z1 * s1) * amask[:, None] + h0, 0.0)

        s2 = tl.sigmoid(z2)
        s2_1 = tl.where(m96[None, :], s2 * (1.0 + z2 * (1.0 - s2)), 0.0)
        s2_2 = tl.where(m96[None, :], s2 * (1.0 - s2) * (2.0 + z2 * (1.0 - 2.0 * s2)), 0.0)
        h2 = tl.where(m96[None, :], (z2 * s2) * amask[:, None] + h1, 0.0)

        # Tangent forward
        w0 = tl.load(W0_ptr + c128[:, None] * 128 + c128[None, :])
        dz0 = tl.dot(dx0, w0, allow_tf32=False)
        dh0 = s0_1 * dz0

        w1 = tl.load(W1_ptr + c128[:, None] * 128 + c128[None, :])
        dz1 = tl.dot(dh0, w1, allow_tf32=False)
        dh1 = s1_1 * dz1 + dh0

        w2 = tl.load(W2_ptr + c128[:, None] * 128 + c128[None, :])
        dz2 = tl.dot(dh1, w2, allow_tf32=False)
        dh2 = s2_1 * dz2 + dh1

        # 1st-order & 2nd-order reverse
        w3 = tl.load(W3_ptr + c128)
        gh2_1 = tl.where(m_row[:, None] & m96[None, :], w3[None, :] * amask[:, None], 0.0)
        gz2_1 = gh2_1 * s2_1
        tgh2 = tl.where(m_row[:, None] & m96[None, :], w3[None, :] * gE_i[:, None], 0.0)
        tgz2 = tgh2 * s2_1 + gh2_1 * s2_2 * dz2

        w2_t = tl.trans(w2)
        gh1_1 = tl.where(m96[None, :], tl.dot(gz2_1, w2_t, allow_tf32=False) + gh2_1, 0.0)
        gz1_1 = gh1_1 * s1_1
        tgh1 = tl.where(m96[None, :], tl.dot(tgz2, w2_t, allow_tf32=False) + tgh2, 0.0)
        tgz1 = tgh1 * s1_1 + gh1_1 * s1_2 * dz1

        w1_t = tl.trans(w1)
        gh0_1 = tl.where(m96[None, :], tl.dot(gz1_1, w1_t, allow_tf32=False) + gh1_1, 0.0)
        gz0_1 = gh0_1 * s0_1
        tgh0 = tl.where(m96[None, :], tl.dot(tgz1, w1_t, allow_tf32=False) + tgh1, 0.0)
        tgz0 = tgh0 * s0_1 + gh0_1 * s0_2 * dz0

        tg_x0 = tl.dot(tgz0, tl.trans(w0), allow_tf32=False)

        m_out96 = m_row[:, None] & m96[None, :]
        tl.store(TG_DESC_ptr + rows[:, None] * 70 + c128[None, :], tg_x0, mask=m_row[:, None] & m70[None, :])
        tl.store(H0_ptr + rows[:, None] * 96 + c128[None, :], h0, mask=m_out96)
        tl.store(H1_ptr + rows[:, None] * 96 + c128[None, :], h1, mask=m_out96)
        tl.store(H2_ptr + rows[:, None] * 96 + c128[None, :], h2, mask=m_out96)
        tl.store(DH0_ptr + rows[:, None] * 96 + c128[None, :], dh0, mask=m_out96)
        tl.store(DH1_ptr + rows[:, None] * 96 + c128[None, :], dh1, mask=m_out96)
        tl.store(DH2_ptr + rows[:, None] * 96 + c128[None, :], dh2, mask=m_out96)
        tl.store(GZ0_ptr + rows[:, None] * 96 + c128[None, :], gz0_1, mask=m_out96)
        tl.store(GZ1_ptr + rows[:, None] * 96 + c128[None, :], gz1_1, mask=m_out96)
        tl.store(GZ2_ptr + rows[:, None] * 96 + c128[None, :], gz2_1, mask=m_out96)
        tl.store(TGZ0_ptr + rows[:, None] * 96 + c128[None, :], tgz0, mask=m_out96)
        tl.store(TGZ1_ptr + rows[:, None] * 96 + c128[None, :], tgz1, mask=m_out96)
        tl.store(TGZ2_ptr + rows[:, None] * 96 + c128[None, :], tgz2, mask=m_out96)

    # ==========================================================================
    # Kernel 10b: Zero-Atomic 28-CTA FittingNet Weight & Bias Gradients -> FLAT_G
    # ==========================================================================
    @triton.jit
    def _train_fitting_wgrad_kernel(
        DESC_ptr,      # [N, 70] fp32
        DOT_DESC_ptr,  # [N, 70] fp32
        H0_ptr,        # [N, 96] fp32
        H1_ptr,        # [N, 96] fp32
        H2_ptr,        # [N, 96] fp32
        DH0_ptr,       # [N, 96] fp32
        DH1_ptr,       # [N, 96] fp32
        DH2_ptr,       # [N, 96] fp32
        GZ0_ptr,       # [N, 96] fp32
        GZ1_ptr,       # [N, 96] fp32
        GZ2_ptr,       # [N, 96] fp32
        TGZ0_ptr,      # [N, 96] fp32
        TGZ1_ptr,      # [N, 96] fp32
        TGZ2_ptr,      # [N, 96] fp32
        B_AMASK_ptr,   # [N] fp32
        GE_ptr,        # [B] fp32
        FLAT_G_ptr,    # [N_PARAMS] fp32 OUTPUT
        N,
        NAT,           # runtime int32
        OFF_FIT_W0: tl.constexpr,
        OFF_FIT_B0: tl.constexpr,
        OFF_FIT_W1: tl.constexpr,
        OFF_FIT_B1: tl.constexpr,
        OFF_FIT_W2: tl.constexpr,
        OFF_FIT_B2: tl.constexpr,
        OFF_FIT_W3: tl.constexpr,
        OFF_FIT_B3: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid < 27:
            layer = pid // 9
            rem = pid - layer * 9
            tr = rem // 3
            tc = rem - tr * 3
            r = tr * 32 + tl.arange(0, 32)
            c = tc * 32 + tl.arange(0, 32)
            mc = c < 96
            acc = tl.zeros([32, 32], dtype=tl.float32)

            if layer == 0:
                mr = r < 70
                for k0 in range(0, N, 32):
                    k = k0 + tl.arange(0, 32)
                    mk = k < N
                    amask_k = tl.load(B_AMASK_ptr + k, mask=mk, other=0.0)
                    k64 = k.to(tl.int64)
                    a = tl.load(DESC_ptr + k64[:, None] * 70 + r[None, :], mask=mk[:, None] & mr[None, :], other=0.0)
                    da = tl.load(DOT_DESC_ptr + k64[:, None] * 70 + r[None, :], mask=mk[:, None] & mr[None, :], other=0.0) * amask_k[:, None]
                    b = tl.load(TGZ0_ptr + k64[:, None] * 96 + c[None, :], mask=mk[:, None] & mc[None, :], other=0.0)
                    gb = tl.load(GZ0_ptr + k64[:, None] * 96 + c[None, :], mask=mk[:, None] & mc[None, :], other=0.0)
                    acc += tl.dot(tl.trans(a), b, allow_tf32=False) + tl.dot(tl.trans(da), gb, allow_tf32=False)
                tl.store(FLAT_G_ptr + OFF_FIT_W0 + r[:, None] * 96 + c[None, :], acc, mask=mr[:, None] & mc[None, :])
            elif layer == 1:
                mr = r < 96
                for k0 in range(0, N, 32):
                    k = k0 + tl.arange(0, 32)
                    mk = k < N
                    k64 = k.to(tl.int64)
                    a = tl.load(H0_ptr + k64[:, None] * 96 + r[None, :], mask=mk[:, None] & mr[None, :], other=0.0)
                    da = tl.load(DH0_ptr + k64[:, None] * 96 + r[None, :], mask=mk[:, None] & mr[None, :], other=0.0)
                    b = tl.load(TGZ1_ptr + k64[:, None] * 96 + c[None, :], mask=mk[:, None] & mc[None, :], other=0.0)
                    gb = tl.load(GZ1_ptr + k64[:, None] * 96 + c[None, :], mask=mk[:, None] & mc[None, :], other=0.0)
                    acc += tl.dot(tl.trans(a), b, allow_tf32=False) + tl.dot(tl.trans(da), gb, allow_tf32=False)
                tl.store(FLAT_G_ptr + OFF_FIT_W1 + r[:, None] * 96 + c[None, :], acc, mask=mr[:, None] & mc[None, :])
            else:
                mr = r < 96
                for k0 in range(0, N, 32):
                    k = k0 + tl.arange(0, 32)
                    mk = k < N
                    k64 = k.to(tl.int64)
                    a = tl.load(H1_ptr + k64[:, None] * 96 + r[None, :], mask=mk[:, None] & mr[None, :], other=0.0)
                    da = tl.load(DH1_ptr + k64[:, None] * 96 + r[None, :], mask=mk[:, None] & mr[None, :], other=0.0)
                    b = tl.load(TGZ2_ptr + k64[:, None] * 96 + c[None, :], mask=mk[:, None] & mc[None, :], other=0.0)
                    gb = tl.load(GZ2_ptr + k64[:, None] * 96 + c[None, :], mask=mk[:, None] & mc[None, :], other=0.0)
                    acc += tl.dot(tl.trans(a), b, allow_tf32=False) + tl.dot(tl.trans(da), gb, allow_tf32=False)
                tl.store(FLAT_G_ptr + OFF_FIT_W2 + r[:, None] * 96 + c[None, :], acc, mask=mr[:, None] & mc[None, :])
        else:
            # pid in {27, 28, 29}: 3 parallel 32-ch CTAs for dW3[96], db0..2[96] in exact FP64 + pid 27 owns db3[1]
            c_blk = pid - 27
            if c_blk >= 3:
                return
            c32 = c_blk * 32 + tl.arange(0, 32)
            acc_w3 = tl.zeros([32], dtype=tl.float64)
            acc_b0 = tl.zeros([32], dtype=tl.float64)
            acc_b1 = tl.zeros([32], dtype=tl.float64)
            acc_b2 = tl.zeros([32], dtype=tl.float64)
            acc_b3 = tl.full((), 0.0, dtype=tl.float64)

            for k0 in range(0, N, 32):
                k = k0 + tl.arange(0, 32)
                mk = k < N
                k64 = k.to(tl.int64)
                amask = tl.load(B_AMASK_ptr + k, mask=mk, other=0.0)
                gE_k = tl.load(GE_ptr + (k // NAT), mask=mk, other=0.0) * amask
                if c_blk == 0:
                    acc_b3 += tl.sum(gE_k.to(tl.float64), axis=0)

                off_kc = k64[:, None] * 96 + c32[None, :]
                h2_k = tl.load(H2_ptr + off_kc, mask=mk[:, None], other=0.0).to(tl.float64)
                dh2_k = tl.load(DH2_ptr + off_kc, mask=mk[:, None], other=0.0).to(tl.float64)
                acc_w3 += tl.sum(gE_k.to(tl.float64)[:, None] * h2_k + dh2_k, axis=0)
                acc_b0 += tl.sum(tl.load(TGZ0_ptr + off_kc, mask=mk[:, None], other=0.0).to(tl.float64), axis=0)
                acc_b1 += tl.sum(tl.load(TGZ1_ptr + off_kc, mask=mk[:, None], other=0.0).to(tl.float64), axis=0)
                acc_b2 += tl.sum(tl.load(TGZ2_ptr + off_kc, mask=mk[:, None], other=0.0).to(tl.float64), axis=0)

            tl.store(FLAT_G_ptr + OFF_FIT_W3 + c32, acc_w3.to(tl.float32))
            tl.store(FLAT_G_ptr + OFF_FIT_B0 + c32, acc_b0.to(tl.float32))
            tl.store(FLAT_G_ptr + OFF_FIT_B1 + c32, acc_b1.to(tl.float32))
            tl.store(FLAT_G_ptr + OFF_FIT_B2 + c32, acc_b2.to(tl.float32))
            if c_blk == 0:
                tl.store(FLAT_G_ptr + OFF_FIT_B3, acc_b3.to(tl.float32))

    # ==========================================================================
    # Kernel 11: Readout 2nd-Order Backward -> TG_RED [N, 40], PARTIAL_RO_G [N, 48]
    # ==========================================================================
    @triton.jit
    def _train_readout_bwd2_kernel(
        M_BUF_ptr,         # [N, 40] fp32
        DOT_M_ptr,         # [N, 40] fp32
        B_DIV0_ptr,        # [N] fp32
        B_DIVP_ptr,        # [N] fp32
        DOT_DIV_ptr,       # [N, 2] fp32
        B_AMASK_ptr,       # [N] fp32
        G_DESC1_ptr,       # [N, 70] fp32
        TG_DESC_ptr,       # [N, 70] fp32
        G_RED1_ptr,        # [N, 42] fp32
        WA1_ptr,           # [4, 4] fp32
        WA2_ptr,           # [4, 4] fp32
        WP2_ptr,           # [4, 2] fp32
        INVSTD_ptr,        # [70] fp32
        TG_RED_ptr,        # [N, 40] fp32 OUTPUT (tg_R0[8], tg_Rang[32])
        PARTIAL_RO_G_ptr,  # [N, 48] fp32 OUTPUT (dWa1[16], dWa2[16], dWp2[8], dT_center[8])
        N,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        mb = M_BUF_ptr + idx * 40
        dmb = DOT_M_ptr + idx * 40
        gb1 = G_DESC1_ptr + idx * 70
        tgb = TG_DESC_ptr + idx * 70
        gr1 = G_RED1_ptr + idx * 42
        tgo = TG_RED_ptr + idx * 40
        po = PARTIAL_RO_G_ptr + idx * 48

        amask = tl.load(B_AMASK_ptr + idx, mask=m, other=0.0)
        inv_d0 = 1.0 / tl.load(B_DIV0_ptr + idx, mask=m, other=0.5)
        inv_dp = 1.0 / tl.load(B_DIVP_ptr + idx, mask=m, other=0.5)
        dot_div0 = tl.load(DOT_DIV_ptr + idx * 2 + 0, mask=m, other=0.0)
        dot_divp = tl.load(DOT_DIV_ptr + idx * 2 + 1, mask=m, other=0.0)

        # 1) Center type tail (62..69) -> PARTIAL_RO_G[40..47]
        for c in tl.static_range(8):
            tg_c = tl.load(tgb + 62 + c, mask=m, other=0.0) * tl.load(INVSTD_ptr + 62 + c) * amask
            tl.store(po + 40 + c, tg_c, mask=m)

        # 2) Scalar moments M0 -> R0 (MUST include -g_R0_1 * dot_div0 / div0!)
        for c in tl.static_range(8):
            tg_m0 = tl.load(tgb + c, mask=m, other=0.0) * tl.load(INVSTD_ptr + c) * amask
            g_r0_1 = tl.load(gr1 + 2 + c, mask=m, other=0.0)
            tl.store(tgo + c, (tg_m0 - g_r0_1 * dot_div0) * inv_d0, mask=m)

        # 3) l=1: M1, dot_M1 -> V, dV
        a1_00 = tl.load(WA1_ptr + 0) + 1.0; a1_01 = tl.load(WA1_ptr + 1); a1_02 = tl.load(WA1_ptr + 2); a1_03 = tl.load(WA1_ptr + 3)
        a1_10 = tl.load(WA1_ptr + 4); a1_11 = tl.load(WA1_ptr + 5) + 1.0; a1_12 = tl.load(WA1_ptr + 6); a1_13 = tl.load(WA1_ptr + 7)
        a1_20 = tl.load(WA1_ptr + 8); a1_21 = tl.load(WA1_ptr + 9); a1_22 = tl.load(WA1_ptr + 10) + 1.0; a1_23 = tl.load(WA1_ptr + 11)
        a1_30 = tl.load(WA1_ptr + 12); a1_31 = tl.load(WA1_ptr + 13); a1_32 = tl.load(WA1_ptr + 14); a1_33 = tl.load(WA1_ptr + 15) + 1.0

        m1_00 = tl.load(mb+8,mask=m,other=0.0);  m1_01 = tl.load(mb+9,mask=m,other=0.0);  m1_02 = tl.load(mb+10,mask=m,other=0.0); m1_03 = tl.load(mb+11,mask=m,other=0.0)
        m1_10 = tl.load(mb+12,mask=m,other=0.0); m1_11 = tl.load(mb+13,mask=m,other=0.0); m1_12 = tl.load(mb+14,mask=m,other=0.0); m1_13 = tl.load(mb+15,mask=m,other=0.0)
        m1_20 = tl.load(mb+16,mask=m,other=0.0); m1_21 = tl.load(mb+17,mask=m,other=0.0); m1_22 = tl.load(mb+18,mask=m,other=0.0); m1_23 = tl.load(mb+19,mask=m,other=0.0)

        dm1_00 = tl.load(dmb+8,mask=m,other=0.0);  dm1_01 = tl.load(dmb+9,mask=m,other=0.0);  dm1_02 = tl.load(dmb+10,mask=m,other=0.0); dm1_03 = tl.load(dmb+11,mask=m,other=0.0)
        dm1_10 = tl.load(dmb+12,mask=m,other=0.0); dm1_11 = tl.load(dmb+13,mask=m,other=0.0); dm1_12 = tl.load(dmb+14,mask=m,other=0.0); dm1_13 = tl.load(dmb+15,mask=m,other=0.0)
        dm1_20 = tl.load(dmb+16,mask=m,other=0.0); dm1_21 = tl.load(dmb+17,mask=m,other=0.0); dm1_22 = tl.load(dmb+18,mask=m,other=0.0); dm1_23 = tl.load(dmb+19,mask=m,other=0.0)

        v0x = m1_00*a1_00+m1_01*a1_10+m1_02*a1_20+m1_03*a1_30; v1x = m1_00*a1_01+m1_01*a1_11+m1_02*a1_21+m1_03*a1_31
        v2x = m1_00*a1_02+m1_01*a1_12+m1_02*a1_22+m1_03*a1_32; v3x = m1_00*a1_03+m1_01*a1_13+m1_02*a1_23+m1_03*a1_33
        v0y = m1_10*a1_00+m1_11*a1_10+m1_12*a1_20+m1_13*a1_30; v1y = m1_10*a1_01+m1_11*a1_11+m1_12*a1_21+m1_13*a1_31
        v2y = m1_10*a1_02+m1_11*a1_12+m1_12*a1_22+m1_13*a1_32; v3y = m1_10*a1_03+m1_11*a1_13+m1_12*a1_23+m1_13*a1_33
        v0z = m1_20*a1_00+m1_21*a1_10+m1_22*a1_20+m1_23*a1_30; v1z = m1_20*a1_01+m1_21*a1_11+m1_22*a1_21+m1_23*a1_31
        v2z = m1_20*a1_02+m1_21*a1_12+m1_22*a1_22+m1_23*a1_32; v3z = m1_20*a1_03+m1_21*a1_13+m1_22*a1_23+m1_23*a1_33

        dv0x = dm1_00*a1_00+dm1_01*a1_10+dm1_02*a1_20+dm1_03*a1_30; dv1x = dm1_00*a1_01+dm1_01*a1_11+dm1_02*a1_21+dm1_03*a1_31
        dv2x = dm1_00*a1_02+dm1_01*a1_12+dm1_02*a1_22+dm1_03*a1_32; dv3x = dm1_00*a1_03+dm1_01*a1_13+dm1_02*a1_23+dm1_03*a1_33
        dv0y = dm1_10*a1_00+dm1_11*a1_10+dm1_12*a1_20+dm1_13*a1_30; dv1y = dm1_10*a1_01+dm1_11*a1_11+dm1_12*a1_21+dm1_13*a1_31
        dv2y = dm1_10*a1_02+dm1_11*a1_12+dm1_12*a1_22+dm1_13*a1_32; dv3y = dm1_10*a1_03+dm1_11*a1_13+dm1_12*a1_23+dm1_13*a1_33
        dv0z = dm1_20*a1_00+dm1_21*a1_10+dm1_22*a1_20+dm1_23*a1_30; dv1z = dm1_20*a1_01+dm1_21*a1_11+dm1_22*a1_21+dm1_23*a1_31
        dv2z = dm1_20*a1_02+dm1_21*a1_12+dm1_22*a1_22+dm1_23*a1_32; dv3z = dm1_20*a1_03+dm1_21*a1_13+dm1_22*a1_23+dm1_23*a1_33

        # 4) l=2 probes p, q, dp, dq
        a2_00 = tl.load(WA2_ptr + 0) + 1.0; a2_01 = tl.load(WA2_ptr + 1); a2_02 = tl.load(WA2_ptr + 2); a2_03 = tl.load(WA2_ptr + 3)
        a2_10 = tl.load(WA2_ptr + 4); a2_11 = tl.load(WA2_ptr + 5) + 1.0; a2_12 = tl.load(WA2_ptr + 6); a2_13 = tl.load(WA2_ptr + 7)
        a2_20 = tl.load(WA2_ptr + 8); a2_21 = tl.load(WA2_ptr + 9); a2_22 = tl.load(WA2_ptr + 10) + 1.0; a2_23 = tl.load(WA2_ptr + 11)
        a2_30 = tl.load(WA2_ptr + 12); a2_31 = tl.load(WA2_ptr + 13); a2_32 = tl.load(WA2_ptr + 14); a2_33 = tl.load(WA2_ptr + 15) + 1.0

        wp_00 = tl.load(WP2_ptr + 0); wp_01 = tl.load(WP2_ptr + 1)
        wp_10 = tl.load(WP2_ptr + 2); wp_11 = tl.load(WP2_ptr + 3)
        wp_20 = tl.load(WP2_ptr + 4); wp_21 = tl.load(WP2_ptr + 5)
        wp_30 = tl.load(WP2_ptr + 6); wp_31 = tl.load(WP2_ptr + 7)

        # Combined A2P = A2 @ WP2 (4x2) for compact p, q, dp, dq
        ap_00 = a2_00*wp_00+a2_01*wp_10+a2_02*wp_20+a2_03*wp_30; ap_01 = a2_00*wp_01+a2_01*wp_11+a2_02*wp_21+a2_03*wp_31
        ap_10 = a2_10*wp_00+a2_11*wp_10+a2_12*wp_20+a2_13*wp_30; ap_11 = a2_10*wp_01+a2_11*wp_11+a2_12*wp_21+a2_13*wp_31
        ap_20 = a2_20*wp_00+a2_21*wp_10+a2_22*wp_20+a2_23*wp_30; ap_21 = a2_20*wp_01+a2_21*wp_11+a2_22*wp_21+a2_23*wp_31
        ap_30 = a2_30*wp_00+a2_31*wp_10+a2_32*wp_20+a2_33*wp_30; ap_31 = a2_30*wp_01+a2_31*wp_11+a2_32*wp_21+a2_33*wp_31

        r0 = tl.load(mb+20,mask=m,other=0.0); r1 = tl.load(mb+21,mask=m,other=0.0); r2 = tl.load(mb+22,mask=m,other=0.0); r3 = tl.load(mb+23,mask=m,other=0.0)
        p0 = r0*ap_00+r1*ap_10+r2*ap_20+r3*ap_30; q0 = r0*ap_01+r1*ap_11+r2*ap_21+r3*ap_31
        r0 = tl.load(mb+24,mask=m,other=0.0); r1 = tl.load(mb+25,mask=m,other=0.0); r2 = tl.load(mb+26,mask=m,other=0.0); r3 = tl.load(mb+27,mask=m,other=0.0)
        p1 = r0*ap_00+r1*ap_10+r2*ap_20+r3*ap_30; q1 = r0*ap_01+r1*ap_11+r2*ap_21+r3*ap_31
        r0 = tl.load(mb+28,mask=m,other=0.0); r1 = tl.load(mb+29,mask=m,other=0.0); r2 = tl.load(mb+30,mask=m,other=0.0); r3 = tl.load(mb+31,mask=m,other=0.0)
        p2 = r0*ap_00+r1*ap_10+r2*ap_20+r3*ap_30; q2 = r0*ap_01+r1*ap_11+r2*ap_21+r3*ap_31
        r0 = tl.load(mb+32,mask=m,other=0.0); r1 = tl.load(mb+33,mask=m,other=0.0); r2 = tl.load(mb+34,mask=m,other=0.0); r3 = tl.load(mb+35,mask=m,other=0.0)
        p3 = r0*ap_00+r1*ap_10+r2*ap_20+r3*ap_30; q3 = r0*ap_01+r1*ap_11+r2*ap_21+r3*ap_31
        r0 = tl.load(mb+36,mask=m,other=0.0); r1 = tl.load(mb+37,mask=m,other=0.0); r2 = tl.load(mb+38,mask=m,other=0.0); r3 = tl.load(mb+39,mask=m,other=0.0)
        p4 = r0*ap_00+r1*ap_10+r2*ap_20+r3*ap_30; q4 = r0*ap_01+r1*ap_11+r2*ap_21+r3*ap_31

        r0 = tl.load(dmb+20,mask=m,other=0.0); r1 = tl.load(dmb+21,mask=m,other=0.0); r2 = tl.load(dmb+22,mask=m,other=0.0); r3 = tl.load(dmb+23,mask=m,other=0.0)
        dp0 = r0*ap_00+r1*ap_10+r2*ap_20+r3*ap_30; dq0 = r0*ap_01+r1*ap_11+r2*ap_21+r3*ap_31
        r0 = tl.load(dmb+24,mask=m,other=0.0); r1 = tl.load(dmb+25,mask=m,other=0.0); r2 = tl.load(dmb+26,mask=m,other=0.0); r3 = tl.load(dmb+27,mask=m,other=0.0)
        dp1 = r0*ap_00+r1*ap_10+r2*ap_20+r3*ap_30; dq1 = r0*ap_01+r1*ap_11+r2*ap_21+r3*ap_31
        r0 = tl.load(dmb+28,mask=m,other=0.0); r1 = tl.load(dmb+29,mask=m,other=0.0); r2 = tl.load(dmb+30,mask=m,other=0.0); r3 = tl.load(dmb+31,mask=m,other=0.0)
        dp2 = r0*ap_00+r1*ap_10+r2*ap_20+r3*ap_30; dq2 = r0*ap_01+r1*ap_11+r2*ap_21+r3*ap_31
        r0 = tl.load(dmb+32,mask=m,other=0.0); r1 = tl.load(dmb+33,mask=m,other=0.0); r2 = tl.load(dmb+34,mask=m,other=0.0); r3 = tl.load(dmb+35,mask=m,other=0.0)
        dp3 = r0*ap_00+r1*ap_10+r2*ap_20+r3*ap_30; dq3 = r0*ap_01+r1*ap_11+r2*ap_21+r3*ap_31
        r0 = tl.load(dmb+36,mask=m,other=0.0); r1 = tl.load(dmb+37,mask=m,other=0.0); r2 = tl.load(dmb+38,mask=m,other=0.0); r3 = tl.load(dmb+39,mask=m,other=0.0)
        dp4 = r0*ap_00+r1*ap_10+r2*ap_20+r3*ap_30; dq4 = r0*ap_01+r1*ap_11+r2*ap_21+r3*ap_31

        # Q0, Q1, dQ0, dQ1 and u0, u1, du0, du1
        inv_s2 = 0.7071067811865475; inv_s6 = 0.4082482904638631
        Q0_xy = p0*inv_s2; Q0_yz = p1*inv_s2; Q0_xz = p3*inv_s2
        Q0_xx = -p2*inv_s6 + p4*inv_s2; Q0_yy = -p2*inv_s6 - p4*inv_s2; Q0_zz = 2.0*p2*inv_s6
        Q1_xy = q0*inv_s2; Q1_yz = q1*inv_s2; Q1_xz = q3*inv_s2
        Q1_xx = -q2*inv_s6 + q4*inv_s2; Q1_yy = -q2*inv_s6 - q4*inv_s2; Q1_zz = 2.0*q2*inv_s6

        dQ0_xy = dp0*inv_s2; dQ0_yz = dp1*inv_s2; dQ0_xz = dp3*inv_s2
        dQ0_xx = -dp2*inv_s6 + dp4*inv_s2; dQ0_yy = -dp2*inv_s6 - dp4*inv_s2; dQ0_zz = 2.0*dp2*inv_s6
        dQ1_xy = dq0*inv_s2; dQ1_yz = dq1*inv_s2; dQ1_xz = dq3*inv_s2
        dQ1_xx = -dq2*inv_s6 + dq4*inv_s2; dQ1_yy = -dq2*inv_s6 - dq4*inv_s2; dQ1_zz = 2.0*dq2*inv_s6

        u00x = Q0_xx*v0x+Q0_xy*v0y+Q0_xz*v0z; u00y = Q0_xy*v0x+Q0_yy*v0y+Q0_yz*v0z; u00z = Q0_xz*v0x+Q0_yz*v0y+Q0_zz*v0z
        u01x = Q0_xx*v1x+Q0_xy*v1y+Q0_xz*v1z; u01y = Q0_xy*v1x+Q0_yy*v1y+Q0_yz*v1z; u01z = Q0_xz*v1x+Q0_yz*v1y+Q0_zz*v1z
        u02x = Q0_xx*v2x+Q0_xy*v2y+Q0_xz*v2z; u02y = Q0_xy*v2x+Q0_yy*v2y+Q0_yz*v2z; u02z = Q0_xz*v2x+Q0_yz*v2y+Q0_zz*v2z
        u03x = Q0_xx*v3x+Q0_xy*v3y+Q0_xz*v3z; u03y = Q0_xy*v3x+Q0_yy*v3y+Q0_yz*v3z; u03z = Q0_xz*v3x+Q0_yz*v3y+Q0_zz*v3z

        u10x = Q1_xx*v0x+Q1_xy*v0y+Q1_xz*v0z; u10y = Q1_xy*v0x+Q1_yy*v0y+Q1_yz*v0z; u10z = Q1_xz*v0x+Q1_yz*v0y+Q1_zz*v0z
        u11x = Q1_xx*v1x+Q1_xy*v1y+Q1_xz*v1z; u11y = Q1_xy*v1x+Q1_yy*v1y+Q1_yz*v1z; u11z = Q1_xz*v1x+Q1_yz*v1y+Q1_zz*v1z
        u12x = Q1_xx*v2x+Q1_xy*v2y+Q1_xz*v2z; u12y = Q1_xy*v2x+Q1_yy*v2y+Q1_yz*v2z; u12z = Q1_xz*v2x+Q1_yz*v2y+Q1_zz*v2z
        u13x = Q1_xx*v3x+Q1_xy*v3y+Q1_xz*v3z; u13y = Q1_xy*v3x+Q1_yy*v3y+Q1_yz*v3z; u13z = Q1_xz*v3x+Q1_yz*v3y+Q1_zz*v3z

        du00x = dQ0_xx*v0x+dQ0_xy*v0y+dQ0_xz*v0z + Q0_xx*dv0x+Q0_xy*dv0y+Q0_xz*dv0z
        du00y = dQ0_xy*v0x+dQ0_yy*v0y+dQ0_yz*v0z + Q0_xy*dv0x+Q0_yy*dv0y+Q0_yz*dv0z
        du00z = dQ0_xz*v0x+dQ0_yz*v0y+dQ0_zz*v0z + Q0_xz*dv0x+Q0_yz*dv0y+Q0_zz*dv0z
        du01x = dQ0_xx*v1x+dQ0_xy*v1y+dQ0_xz*v1z + Q0_xx*dv1x+Q0_xy*dv1y+Q0_xz*dv1z
        du01y = dQ0_xy*v1x+dQ0_yy*v1y+dQ0_yz*v1z + Q0_xy*dv1x+Q0_yy*dv1y+Q0_yz*dv1z
        du01z = dQ0_xz*v1x+dQ0_yz*v1y+dQ0_zz*v1z + Q0_xz*dv1x+Q0_yz*dv1y+Q0_zz*dv1z
        du02x = dQ0_xx*v2x+dQ0_xy*v2y+dQ0_xz*v2z + Q0_xx*dv2x+Q0_xy*dv2y+Q0_xz*dv2z
        du02y = dQ0_xy*v2x+dQ0_yy*v2y+dQ0_yz*v2z + Q0_xy*dv2x+Q0_yy*dv2y+Q0_yz*dv2z
        du02z = dQ0_xz*v2x+dQ0_yz*v2y+dQ0_zz*v2z + Q0_xz*dv2x+Q0_yz*dv2y+Q0_zz*dv2z
        du03x = dQ0_xx*v3x+dQ0_xy*v3y+dQ0_xz*v3z + Q0_xx*dv3x+Q0_xy*dv3y+Q0_xz*dv3z
        du03y = dQ0_xy*v3x+dQ0_yy*v3y+dQ0_yz*v3z + Q0_xy*dv3x+Q0_yy*dv3y+Q0_yz*dv3z
        du03z = dQ0_xz*v3x+dQ0_yz*v3y+dQ0_zz*v3z + Q0_xz*dv3x+Q0_yz*dv3y+Q0_zz*dv3z

        du10x = dQ1_xx*v0x+dQ1_xy*v0y+dQ1_xz*v0z + Q1_xx*dv0x+Q1_xy*dv0y+Q1_xz*dv0z
        du10y = dQ1_xy*v0x+dQ1_yy*v0y+dQ1_yz*v0z + Q1_xy*dv0x+Q1_yy*dv0y+Q1_yz*dv0z
        du10z = dQ1_xz*v0x+dQ1_yz*v0y+dQ1_zz*v0z + Q1_xz*dv0x+Q1_yz*dv0y+Q1_zz*dv0z
        du11x = dQ1_xx*v1x+dQ1_xy*v1y+dQ1_xz*v1z + Q1_xx*dv1x+Q1_xy*dv1y+Q1_xz*dv1z
        du11y = dQ1_xy*v1x+dQ1_yy*v1y+dQ1_yz*v1z + Q1_xy*dv1x+Q1_yy*dv1y+Q1_yz*dv1z
        du11z = dQ1_xz*v1x+dQ1_yz*v1y+dQ1_zz*v1z + Q1_xz*dv1x+Q1_yz*dv1y+Q1_zz*dv1z
        du12x = dQ1_xx*v2x+dQ1_xy*v2y+dQ1_xz*v2z + Q1_xx*dv2x+Q1_xy*dv2y+Q1_xz*dv2z
        du12y = dQ1_xy*v2x+dQ1_yy*v2y+dQ1_yz*v2z + Q1_xy*dv2x+Q1_yy*dv2y+Q1_yz*dv2z
        du12z = dQ1_xz*v2x+dQ1_yz*v2y+dQ1_zz*v2z + Q1_xz*dv2x+Q1_yz*dv2y+Q1_zz*dv2z
        du13x = dQ1_xx*v3x+dQ1_xy*v3y+dQ1_xz*v3z + Q1_xx*dv3x+Q1_xy*dv3y+Q1_xz*dv3z
        du13y = dQ1_xy*v3x+dQ1_yy*v3y+dQ1_yz*v3z + Q1_xy*dv3x+Q1_yy*dv3y+Q1_yz*dv3z
        du13z = dQ1_xz*v3x+dQ1_yz*v3y+dQ1_zz*v3z + Q1_xz*dv3x+Q1_yz*dv3y+Q1_zz*dv3z

        # B112 + Quartic weights (1st-order s0, s1, gq and 2nd-order ts0, ts1, tgq)
        c112 = -0.4472135954999579; c112_s2 = -0.6324555320336759
        w28 = tl.load(INVSTD_ptr+28)*c112*amask;    s0_00 = tl.load(gb1+28,mask=m,other=0.0)*w28; ts0_00 = tl.load(tgb+28,mask=m,other=0.0)*w28
        w29 = tl.load(INVSTD_ptr+29)*c112*amask;    s1_00 = tl.load(gb1+29,mask=m,other=0.0)*w29; ts1_00 = tl.load(tgb+29,mask=m,other=0.0)*w29
        w30 = tl.load(INVSTD_ptr+30)*c112_s2*amask; s0_01 = tl.load(gb1+30,mask=m,other=0.0)*w30; ts0_01 = tl.load(tgb+30,mask=m,other=0.0)*w30
        w31 = tl.load(INVSTD_ptr+31)*c112_s2*amask; s1_01 = tl.load(gb1+31,mask=m,other=0.0)*w31; ts1_01 = tl.load(tgb+31,mask=m,other=0.0)*w31
        w32 = tl.load(INVSTD_ptr+32)*c112_s2*amask; s0_02 = tl.load(gb1+32,mask=m,other=0.0)*w32; ts0_02 = tl.load(tgb+32,mask=m,other=0.0)*w32
        w33 = tl.load(INVSTD_ptr+33)*c112_s2*amask; s1_02 = tl.load(gb1+33,mask=m,other=0.0)*w33; ts1_02 = tl.load(tgb+33,mask=m,other=0.0)*w33
        w34 = tl.load(INVSTD_ptr+34)*c112_s2*amask; s0_03 = tl.load(gb1+34,mask=m,other=0.0)*w34; ts0_03 = tl.load(tgb+34,mask=m,other=0.0)*w34
        w35 = tl.load(INVSTD_ptr+35)*c112_s2*amask; s1_03 = tl.load(gb1+35,mask=m,other=0.0)*w35; ts1_03 = tl.load(tgb+35,mask=m,other=0.0)*w35
        w36 = tl.load(INVSTD_ptr+36)*c112*amask;    s0_11 = tl.load(gb1+36,mask=m,other=0.0)*w36; ts0_11 = tl.load(tgb+36,mask=m,other=0.0)*w36
        w37 = tl.load(INVSTD_ptr+37)*c112*amask;    s1_11 = tl.load(gb1+37,mask=m,other=0.0)*w37; ts1_11 = tl.load(tgb+37,mask=m,other=0.0)*w37
        w38 = tl.load(INVSTD_ptr+38)*c112_s2*amask; s0_12 = tl.load(gb1+38,mask=m,other=0.0)*w38; ts0_12 = tl.load(tgb+38,mask=m,other=0.0)*w38
        w39 = tl.load(INVSTD_ptr+39)*c112_s2*amask; s1_12 = tl.load(gb1+39,mask=m,other=0.0)*w39; ts1_12 = tl.load(tgb+39,mask=m,other=0.0)*w39
        w40 = tl.load(INVSTD_ptr+40)*c112_s2*amask; s0_13 = tl.load(gb1+40,mask=m,other=0.0)*w40; ts0_13 = tl.load(tgb+40,mask=m,other=0.0)*w40
        w41 = tl.load(INVSTD_ptr+41)*c112_s2*amask; s1_13 = tl.load(gb1+41,mask=m,other=0.0)*w41; ts1_13 = tl.load(tgb+41,mask=m,other=0.0)*w41
        w42 = tl.load(INVSTD_ptr+42)*c112*amask;    s0_22 = tl.load(gb1+42,mask=m,other=0.0)*w42; ts0_22 = tl.load(tgb+42,mask=m,other=0.0)*w42
        w43 = tl.load(INVSTD_ptr+43)*c112*amask;    s1_22 = tl.load(gb1+43,mask=m,other=0.0)*w43; ts1_22 = tl.load(tgb+43,mask=m,other=0.0)*w43
        w44 = tl.load(INVSTD_ptr+44)*c112_s2*amask; s0_23 = tl.load(gb1+44,mask=m,other=0.0)*w44; ts0_23 = tl.load(tgb+44,mask=m,other=0.0)*w44
        w45 = tl.load(INVSTD_ptr+45)*c112_s2*amask; s1_23 = tl.load(gb1+45,mask=m,other=0.0)*w45; ts1_23 = tl.load(tgb+45,mask=m,other=0.0)*w45
        w46 = tl.load(INVSTD_ptr+46)*c112*amask;    s0_33 = tl.load(gb1+46,mask=m,other=0.0)*w46; ts0_33 = tl.load(tgb+46,mask=m,other=0.0)*w46
        w47 = tl.load(INVSTD_ptr+47)*c112*amask;    s1_33 = tl.load(gb1+47,mask=m,other=0.0)*w47; ts1_33 = tl.load(tgb+47,mask=m,other=0.0)*w47

        wq00 = 2.0*tl.load(INVSTD_ptr+52)*amask; gq00 = tl.load(gb1+52,mask=m,other=0.0)*wq00; tgq00 = tl.load(tgb+52,mask=m,other=0.0)*wq00
        wq01 = 2.0*tl.load(INVSTD_ptr+53)*amask; gq01 = tl.load(gb1+53,mask=m,other=0.0)*wq01; tgq01 = tl.load(tgb+53,mask=m,other=0.0)*wq01
        wq02 = 2.0*tl.load(INVSTD_ptr+54)*amask; gq02 = tl.load(gb1+54,mask=m,other=0.0)*wq02; tgq02 = tl.load(tgb+54,mask=m,other=0.0)*wq02
        wq03 = 2.0*tl.load(INVSTD_ptr+55)*amask; gq03 = tl.load(gb1+55,mask=m,other=0.0)*wq03; tgq03 = tl.load(tgb+55,mask=m,other=0.0)*wq03
        wq10 = 2.0*tl.load(INVSTD_ptr+56)*amask; gq10 = tl.load(gb1+56,mask=m,other=0.0)*wq10; tgq10 = tl.load(tgb+56,mask=m,other=0.0)*wq10
        wq11 = 2.0*tl.load(INVSTD_ptr+57)*amask; gq11 = tl.load(gb1+57,mask=m,other=0.0)*wq11; tgq11 = tl.load(tgb+57,mask=m,other=0.0)*wq11
        wq12 = 2.0*tl.load(INVSTD_ptr+58)*amask; gq12 = tl.load(gb1+58,mask=m,other=0.0)*wq12; tgq12 = tl.load(tgb+58,mask=m,other=0.0)*wq12
        wq13 = 2.0*tl.load(INVSTD_ptr+59)*amask; gq13 = tl.load(gb1+59,mask=m,other=0.0)*wq13; tgq13 = tl.load(tgb+59,mask=m,other=0.0)*wq13

        # 1st-order gu0, gu1 and 2nd-order tgu0, tgu1
        gu00x = s0_00*v0x + gq00*u00x; gu00y = s0_00*v0y + gq00*u00y; gu00z = s0_00*v0z + gq00*u00z
        gu01x = s0_01*v0x+s0_11*v1x + gq01*u01x; gu01y = s0_01*v0y+s0_11*v1y + gq01*u01y; gu01z = s0_01*v0z+s0_11*v1z + gq01*u01z
        gu02x = s0_02*v0x+s0_12*v1x+s0_22*v2x + gq02*u02x; gu02y = s0_02*v0y+s0_12*v1y+s0_22*v2y + gq02*u02y; gu02z = s0_02*v0z+s0_12*v1z+s0_22*v2z + gq02*u02z
        gu03x = s0_03*v0x+s0_13*v1x+s0_23*v2x+s0_33*v3x + gq03*u03x; gu03y = s0_03*v0y+s0_13*v1y+s0_23*v2y+s0_33*v3y + gq03*u03y; gu03z = s0_03*v0z+s0_13*v1z+s0_23*v2z+s0_33*v3z + gq03*u03z

        gu10x = s1_00*v0x + gq10*u10x; gu10y = s1_00*v0y + gq10*u10y; gu10z = s1_00*v0z + gq10*u10z
        gu11x = s1_01*v0x+s1_11*v1x + gq11*u11x; gu11y = s1_01*v0y+s1_11*v1y + gq11*u11y; gu11z = s1_01*v0z+s1_11*v1z + gq11*u11z
        gu12x = s1_02*v0x+s1_12*v1x+s1_22*v2x + gq12*u12x; gu12y = s1_02*v0y+s1_12*v1y+s1_22*v2y + gq12*u12y; gu12z = s1_02*v0z+s1_12*v1z+s1_22*v2z + gq12*u12z
        gu13x = s1_03*v0x+s1_13*v1x+s1_23*v2x+s1_33*v3x + gq13*u13x; gu13y = s1_03*v0y+s1_13*v1y+s1_23*v2y+s1_33*v3y + gq13*u13y; gu13z = s1_03*v0z+s1_13*v1z+s1_23*v2z+s1_33*v3z + gq13*u13z

        tgu00x = ts0_00*v0x+s0_00*dv0x + tgq00*u00x+gq00*du00x
        tgu00y = ts0_00*v0y+s0_00*dv0y + tgq00*u00y+gq00*du00y
        tgu00z = ts0_00*v0z+s0_00*dv0z + tgq00*u00z+gq00*du00z
        tgu01x = ts0_01*v0x+s0_01*dv0x+ts0_11*v1x+s0_11*dv1x + tgq01*u01x+gq01*du01x
        tgu01y = ts0_01*v0y+s0_01*dv0y+ts0_11*v1y+s0_11*dv1y + tgq01*u01y+gq01*du01y
        tgu01z = ts0_01*v0z+s0_01*dv0z+ts0_11*v1z+s0_11*dv1z + tgq01*u01z+gq01*du01z
        tgu02x = ts0_02*v0x+s0_02*dv0x+ts0_12*v1x+s0_12*dv1x+ts0_22*v2x+s0_22*dv2x + tgq02*u02x+gq02*du02x
        tgu02y = ts0_02*v0y+s0_02*dv0y+ts0_12*v1y+s0_12*dv1y+ts0_22*v2y+s0_22*dv2y + tgq02*u02y+gq02*du02y
        tgu02z = ts0_02*v0z+s0_02*dv0z+ts0_12*v1z+s0_12*dv1z+ts0_22*v2z+s0_22*dv2z + tgq02*u02z+gq02*du02z
        tgu03x = ts0_03*v0x+s0_03*dv0x+ts0_13*v1x+s0_13*dv1x+ts0_23*v2x+s0_23*dv2x+ts0_33*v3x+s0_33*dv3x + tgq03*u03x+gq03*du03x
        tgu03y = ts0_03*v0y+s0_03*dv0y+ts0_13*v1y+s0_13*dv1y+ts0_23*v2y+s0_23*dv2y+ts0_33*v3y+s0_33*dv3y + tgq03*u03y+gq03*du03y
        tgu03z = ts0_03*v0z+s0_03*dv0z+ts0_13*v1z+s0_13*dv1z+ts0_23*v2z+s0_23*dv2z+ts0_33*v3z+s0_33*dv3z + tgq03*u03z+gq03*du03z

        tgu10x = ts1_00*v0x+s1_00*dv0x + tgq10*u10x+gq10*du10x
        tgu10y = ts1_00*v0y+s1_00*dv0y + tgq10*u10y+gq10*du10y
        tgu10z = ts1_00*v0z+s1_00*dv0z + tgq10*u10z+gq10*du10z
        tgu11x = ts1_01*v0x+s1_01*dv0x+ts1_11*v1x+s1_11*dv1x + tgq11*u11x+gq11*du11x
        tgu11y = ts1_01*v0y+s1_01*dv0y+ts1_11*v1y+s1_11*dv1y + tgq11*u11y+gq11*du11y
        tgu11z = ts1_01*v0z+s1_01*dv0z+ts1_11*v1z+s1_11*dv1z + tgq11*u11z+gq11*du11z
        tgu12x = ts1_02*v0x+s1_02*dv0x+ts1_12*v1x+s1_12*dv1x+ts1_22*v2x+s1_22*dv2x + tgq12*u12x+gq12*du12x
        tgu12y = ts1_02*v0y+s1_02*dv0y+ts1_12*v1y+s1_12*dv1y+ts1_22*v2y+s1_22*dv2y + tgq12*u12y+gq12*du12y
        tgu12z = ts1_02*v0z+s1_02*dv0z+ts1_12*v1z+s1_12*dv1z+ts1_22*v2z+s1_22*dv2z + tgq12*u12z+gq12*du12z
        tgu13x = ts1_03*v0x+s1_03*dv0x+ts1_13*v1x+s1_13*dv1x+ts1_23*v2x+s1_23*dv2x+ts1_33*v3x+s1_33*dv3x + tgq13*u13x+gq13*du13x
        tgu13y = ts1_03*v0y+s1_03*dv0y+ts1_13*v1y+s1_13*dv1y+ts1_23*v2y+s1_23*dv2y+ts1_33*v3y+s1_33*dv3y + tgq13*u13y+gq13*du13y
        tgu13z = ts1_03*v0z+s1_03*dv0z+ts1_13*v1z+s1_13*dv1z+ts1_23*v2z+s1_23*dv2z+ts1_33*v3z+s1_33*dv3z + tgq13*u13z+gq13*du13z

        # G1 weights (1st & 2nd order)
        sqrt2 = 1.4142135623730951
        w8  = 2.0*tl.load(INVSTD_ptr+8)*amask;    gg1_00 = tl.load(gb1+8,mask=m,other=0.0)*w8;   tgg1_00 = tl.load(tgb+8,mask=m,other=0.0)*w8
        w9  = sqrt2*tl.load(INVSTD_ptr+9)*amask;  gg1_01 = tl.load(gb1+9,mask=m,other=0.0)*w9;   tgg1_01 = tl.load(tgb+9,mask=m,other=0.0)*w9
        w10 = sqrt2*tl.load(INVSTD_ptr+10)*amask; gg1_02 = tl.load(gb1+10,mask=m,other=0.0)*w10; tgg1_02 = tl.load(tgb+10,mask=m,other=0.0)*w10
        w11 = sqrt2*tl.load(INVSTD_ptr+11)*amask; gg1_03 = tl.load(gb1+11,mask=m,other=0.0)*w11; tgg1_03 = tl.load(tgb+11,mask=m,other=0.0)*w11
        w12 = 2.0*tl.load(INVSTD_ptr+12)*amask;   gg1_11 = tl.load(gb1+12,mask=m,other=0.0)*w12; tgg1_11 = tl.load(tgb+12,mask=m,other=0.0)*w12
        w13 = sqrt2*tl.load(INVSTD_ptr+13)*amask; gg1_12 = tl.load(gb1+13,mask=m,other=0.0)*w13; tgg1_12 = tl.load(tgb+13,mask=m,other=0.0)*w13
        w14 = sqrt2*tl.load(INVSTD_ptr+14)*amask; gg1_13 = tl.load(gb1+14,mask=m,other=0.0)*w14; tgg1_13 = tl.load(tgb+14,mask=m,other=0.0)*w14
        w15 = 2.0*tl.load(INVSTD_ptr+15)*amask;   gg1_22 = tl.load(gb1+15,mask=m,other=0.0)*w15; tgg1_22 = tl.load(tgb+15,mask=m,other=0.0)*w15
        w16 = sqrt2*tl.load(INVSTD_ptr+16)*amask; gg1_23 = tl.load(gb1+16,mask=m,other=0.0)*w16; tgg1_23 = tl.load(tgb+16,mask=m,other=0.0)*w16
        w17 = 2.0*tl.load(INVSTD_ptr+17)*amask;   gg1_33 = tl.load(gb1+17,mask=m,other=0.0)*w17; tgg1_33 = tl.load(tgb+17,mask=m,other=0.0)*w17

        # gV_1 and tgV
        gv0x = (gg1_00*v0x+gg1_01*v1x+gg1_02*v2x+gg1_03*v3x + s0_00*u00x+s0_01*u01x+s0_02*u02x+s0_03*u03x
              + s1_00*u10x+s1_01*u11x+s1_02*u12x+s1_03*u13x + Q0_xx*gu00x+Q0_xy*gu00y+Q0_xz*gu00z + Q1_xx*gu10x+Q1_xy*gu10y+Q1_xz*gu10z)
        gv0y = (gg1_00*v0y+gg1_01*v1y+gg1_02*v2y+gg1_03*v3y + s0_00*u00y+s0_01*u01y+s0_02*u02y+s0_03*u03y
              + s1_00*u10y+s1_01*u11y+s1_02*u12y+s1_03*u13y + Q0_xy*gu00x+Q0_yy*gu00y+Q0_yz*gu00z + Q1_xy*gu10x+Q1_yy*gu10y+Q1_yz*gu10z)
        gv0z = (gg1_00*v0z+gg1_01*v1z+gg1_02*v2z+gg1_03*v3z + s0_00*u00z+s0_01*u01z+s0_02*u02z+s0_03*u03z
              + s1_00*u10z+s1_01*u11z+s1_02*u12z+s1_03*u13z + Q0_xz*gu00x+Q0_yz*gu00y+Q0_zz*gu00z + Q1_xz*gu10x+Q1_yz*gu10y+Q1_zz*gu10z)

        gv1x = (gg1_01*v0x+gg1_11*v1x+gg1_12*v2x+gg1_13*v3x + s0_11*u01x+s0_12*u02x+s0_13*u03x
              + s1_11*u11x+s1_12*u12x+s1_13*u13x + Q0_xx*gu01x+Q0_xy*gu01y+Q0_xz*gu01z + Q1_xx*gu11x+Q1_xy*gu11y+Q1_xz*gu11z)
        gv1y = (gg1_01*v0y+gg1_11*v1y+gg1_12*v2y+gg1_13*v3y + s0_11*u01y+s0_12*u02y+s0_13*u03y
              + s1_11*u11y+s1_12*u12y+s1_13*u13y + Q0_xy*gu01x+Q0_yy*gu01y+Q0_yz*gu01z + Q1_xy*gu11x+Q1_yy*gu11y+Q1_yz*gu11z)
        gv1z = (gg1_01*v0z+gg1_11*v1z+gg1_12*v2z+gg1_13*v3z + s0_11*u01z+s0_12*u02z+s0_13*u03z
              + s1_11*u11z+s1_12*u12z+s1_13*u13z + Q0_xz*gu01x+Q0_yz*gu01y+Q0_zz*gu01z + Q1_xz*gu11x+Q1_yz*gu11y+Q1_zz*gu11z)

        gv2x = (gg1_02*v0x+gg1_12*v1x+gg1_22*v2x+gg1_23*v3x + s0_22*u02x+s0_23*u03x
              + s1_22*u12x+s1_23*u13x + Q0_xx*gu02x+Q0_xy*gu02y+Q0_xz*gu02z + Q1_xx*gu12x+Q1_xy*gu12y+Q1_xz*gu12z)
        gv2y = (gg1_02*v0y+gg1_12*v1y+gg1_22*v2y+gg1_23*v3y + s0_22*u02y+s0_23*u03y
              + s1_22*u12y+s1_23*u13y + Q0_xy*gu02x+Q0_yy*gu02y+Q0_yz*gu02z + Q1_xy*gu12x+Q1_yy*gu12y+Q1_yz*gu12z)
        gv2z = (gg1_02*v0z+gg1_12*v1z+gg1_22*v2z+gg1_23*v3z + s0_22*u02z+s0_23*u03z
              + s1_22*u12z+s1_23*u13z + Q0_xz*gu02x+Q0_yz*gu02y+Q0_zz*gu02z + Q1_xz*gu12x+Q1_yz*gu12y+Q1_zz*gu12z)

        gv3x = (gg1_03*v0x+gg1_13*v1x+gg1_23*v2x+gg1_33*v3x + s0_33*u03x + s1_33*u13x
              + Q0_xx*gu03x+Q0_xy*gu03y+Q0_xz*gu03z + Q1_xx*gu13x+Q1_xy*gu13y+Q1_xz*gu13z)
        gv3y = (gg1_03*v0y+gg1_13*v1y+gg1_23*v2y+gg1_33*v3y + s0_33*u03y + s1_33*u13y
              + Q0_xy*gu03x+Q0_yy*gu03y+Q0_yz*gu03z + Q1_xy*gu13x+Q1_yy*gu13y+Q1_yz*gu13z)
        gv3z = (gg1_03*v0z+gg1_13*v1z+gg1_23*v2z+gg1_33*v3z + s0_33*u03z + s1_33*u13z
              + Q0_xz*gu03x+Q0_yz*gu03y+Q0_zz*gu03z + Q1_xz*gu13x+Q1_yz*gu13y+Q1_zz*gu13z)

        tgv0x = (tgg1_00*v0x+gg1_00*dv0x + tgg1_01*v1x+gg1_01*dv1x + tgg1_02*v2x+gg1_02*dv2x + tgg1_03*v3x+gg1_03*dv3x
               + ts0_00*u00x+s0_00*du00x + ts0_01*u01x+s0_01*du01x + ts0_02*u02x+s0_02*du02x + ts0_03*u03x+s0_03*du03x
               + ts1_00*u10x+s1_00*du10x + ts1_01*u11x+s1_01*du11x + ts1_02*u12x+s1_02*du12x + ts1_03*u13x+s1_03*du13x
               + Q0_xx*tgu00x+Q0_xy*tgu00y+Q0_xz*tgu00z + dQ0_xx*gu00x+dQ0_xy*gu00y+dQ0_xz*gu00z
               + Q1_xx*tgu10x+Q1_xy*tgu10y+Q1_xz*tgu10z + dQ1_xx*gu10x+dQ1_xy*gu10y+dQ1_xz*gu10z)
        tgv0y = (tgg1_00*v0y+gg1_00*dv0y + tgg1_01*v1y+gg1_01*dv1y + tgg1_02*v2y+gg1_02*dv2y + tgg1_03*v3y+gg1_03*dv3y
               + ts0_00*u00y+s0_00*du00y + ts0_01*u01y+s0_01*du01y + ts0_02*u02y+s0_02*du02y + ts0_03*u03y+s0_03*du03y
               + ts1_00*u10y+s1_00*du10y + ts1_01*u11y+s1_01*du11y + ts1_02*u12y+s1_02*du12y + ts1_03*u13y+s1_03*du13y
               + Q0_xy*tgu00x+Q0_yy*tgu00y+Q0_yz*tgu00z + dQ0_xy*gu00x+dQ0_yy*gu00y+dQ0_yz*gu00z
               + Q1_xy*tgu10x+Q1_yy*tgu10y+Q1_yz*tgu10z + dQ1_xy*gu10x+dQ1_yy*gu10y+dQ1_yz*gu10z)
        tgv0z = (tgg1_00*v0z+gg1_00*dv0z + tgg1_01*v1z+gg1_01*dv1z + tgg1_02*v2z+gg1_02*dv2z + tgg1_03*v3z+gg1_03*dv3z
               + ts0_00*u00z+s0_00*du00z + ts0_01*u01z+s0_01*du01z + ts0_02*u02z+s0_02*du02z + ts0_03*u03z+s0_03*du03z
               + ts1_00*u10z+s1_00*du10z + ts1_01*u11z+s1_01*du11z + ts1_02*u12z+s1_02*du12z + ts1_03*u13z+s1_03*du13z
               + Q0_xz*tgu00x+Q0_yz*tgu00y+Q0_zz*tgu00z + dQ0_xz*gu00x+dQ0_yz*gu00y+dQ0_zz*gu00z
               + Q1_xz*tgu10x+Q1_yz*tgu10y+Q1_zz*tgu10z + dQ1_xz*gu10x+dQ1_yz*gu10y+dQ1_zz*gu10z)

        tgv1x = (tgg1_01*v0x+gg1_01*dv0x + tgg1_11*v1x+gg1_11*dv1x + tgg1_12*v2x+gg1_12*dv2x + tgg1_13*v3x+gg1_13*dv3x
               + ts0_11*u01x+s0_11*du01x + ts0_12*u02x+s0_12*du02x + ts0_13*u03x+s0_13*du03x
               + ts1_11*u11x+s1_11*du11x + ts1_12*u12x+s1_12*du12x + ts1_13*u13x+s1_13*du13x
               + Q0_xx*tgu01x+Q0_xy*tgu01y+Q0_xz*tgu01z + dQ0_xx*gu01x+dQ0_xy*gu01y+dQ0_xz*gu01z
               + Q1_xx*tgu11x+Q1_xy*tgu11y+Q1_xz*tgu11z + dQ1_xx*gu11x+dQ1_xy*gu11y+dQ1_xz*gu11z)
        tgv1y = (tgg1_01*v0y+gg1_01*dv0y + tgg1_11*v1y+gg1_11*dv1y + tgg1_12*v2y+gg1_12*dv2y + tgg1_13*v3y+gg1_13*dv3y
               + ts0_11*u01y+s0_11*du01y + ts0_12*u02y+s0_12*du02y + ts0_13*u03y+s0_13*du03y
               + ts1_11*u11y+s1_11*du11y + ts1_12*u12y+s1_12*du12y + ts1_13*u13y+s1_13*du13y
               + Q0_xy*tgu01x+Q0_yy*tgu01y+Q0_yz*tgu01z + dQ0_xy*gu01x+dQ0_yy*gu01y+dQ0_yz*gu01z
               + Q1_xy*tgu11x+Q1_yy*tgu11y+Q1_yz*tgu11z + dQ1_xy*gu11x+dQ1_yy*gu11y+dQ1_yz*gu11z)
        tgv1z = (tgg1_01*v0z+gg1_01*dv0z + tgg1_11*v1z+gg1_11*dv1z + tgg1_12*v2z+gg1_12*dv2z + tgg1_13*v3z+gg1_13*dv3z
               + ts0_11*u01z+s0_11*du01z + ts0_12*u02z+s0_12*du02z + ts0_13*u03z+s0_13*du03z
               + ts1_11*u11z+s1_11*du11z + ts1_12*u12z+s1_12*du12z + ts1_13*u13z+s1_13*du13z
               + Q0_xz*tgu01x+Q0_yz*tgu01y+Q0_zz*tgu01z + dQ0_xz*gu01x+dQ0_yz*gu01y+dQ0_zz*gu01z
               + Q1_xz*tgu11x+Q1_yz*tgu11y+Q1_zz*tgu11z + dQ1_xz*gu11x+dQ1_yz*gu11y+dQ1_zz*gu11z)

        tgv2x = (tgg1_02*v0x+gg1_02*dv0x + tgg1_12*v1x+gg1_12*dv1x + tgg1_22*v2x+gg1_22*dv2x + tgg1_23*v3x+gg1_23*dv3x
               + ts0_22*u02x+s0_22*du02x + ts0_23*u03x+s0_23*du03x
               + ts1_22*u12x+s1_22*du12x + ts1_23*u13x+s1_23*du13x
               + Q0_xx*tgu02x+Q0_xy*tgu02y+Q0_xz*tgu02z + dQ0_xx*gu02x+dQ0_xy*gu02y+dQ0_xz*gu02z
               + Q1_xx*tgu12x+Q1_xy*tgu12y+Q1_xz*tgu12z + dQ1_xx*gu12x+dQ1_xy*gu12y+dQ1_xz*gu12z)
        tgv2y = (tgg1_02*v0y+gg1_02*dv0y + tgg1_12*v1y+gg1_12*dv1y + tgg1_22*v2y+gg1_22*dv2y + tgg1_23*v3y+gg1_23*dv3y
               + ts0_22*u02y+s0_22*du02y + ts0_23*u03y+s0_23*du03y
               + ts1_22*u12y+s1_22*du12y + ts1_23*u13y+s1_23*du13y
               + Q0_xy*tgu02x+Q0_yy*tgu02y+Q0_yz*tgu02z + dQ0_xy*gu02x+dQ0_yy*gu02y+dQ0_yz*gu02z
               + Q1_xy*tgu12x+Q1_yy*tgu12y+Q1_yz*tgu12z + dQ1_xy*gu12x+dQ1_yy*gu12y+dQ1_yz*gu12z)
        tgv2z = (tgg1_02*v0z+gg1_02*dv0z + tgg1_12*v1z+gg1_12*dv1z + tgg1_22*v2z+gg1_22*dv2z + tgg1_23*v3z+gg1_23*dv3z
               + ts0_22*u02z+s0_22*du02z + ts0_23*u03z+s0_23*du03z
               + ts1_22*u12z+s1_22*du12z + ts1_23*u13z+s1_23*du13z
               + Q0_xz*tgu02x+Q0_yz*tgu02y+Q0_zz*tgu02z + dQ0_xz*gu02x+dQ0_yz*gu02y+dQ0_zz*gu02z
               + Q1_xz*tgu12x+Q1_yz*tgu12y+Q1_zz*tgu12z + dQ1_xz*gu12x+dQ1_yz*gu12y+dQ1_zz*gu12z)

        tgv3x = (tgg1_03*v0x+gg1_03*dv0x + tgg1_13*v1x+gg1_13*dv1x + tgg1_23*v2x+gg1_23*dv2x + tgg1_33*v3x+gg1_33*dv3x
               + ts0_33*u03x+s0_33*du03x + ts1_33*u13x+s1_33*du13x
               + Q0_xx*tgu03x+Q0_xy*tgu03y+Q0_xz*tgu03z + dQ0_xx*gu03x+dQ0_xy*gu03y+dQ0_xz*gu03z
               + Q1_xx*tgu13x+Q1_xy*tgu13y+Q1_xz*tgu13z + dQ1_xx*gu13x+dQ1_xy*gu13y+dQ1_xz*gu13z)
        tgv3y = (tgg1_03*v0y+gg1_03*dv0y + tgg1_13*v1y+gg1_13*dv1y + tgg1_23*v2y+gg1_23*dv2y + tgg1_33*v3y+gg1_33*dv3y
               + ts0_33*u03y+s0_33*du03y + ts1_33*u13y+s1_33*du13y
               + Q0_xy*tgu03x+Q0_yy*tgu03y+Q0_yz*tgu03z + dQ0_xy*gu03x+dQ0_yy*gu03y+dQ0_yz*gu03z
               + Q1_xy*tgu13x+Q1_yy*tgu13y+Q1_yz*tgu13z + dQ1_xy*gu13x+dQ1_yy*gu13y+dQ1_yz*gu13z)
        tgv3z = (tgg1_03*v0z+gg1_03*dv0z + tgg1_13*v1z+gg1_13*dv1z + tgg1_23*v2z+gg1_23*dv2z + tgg1_33*v3z+gg1_33*dv3z
               + ts0_33*u03z+s0_33*du03z + ts1_33*u13z+s1_33*du13z
               + Q0_xz*tgu03x+Q0_yz*tgu03y+Q0_zz*tgu03z + dQ0_xz*gu03x+dQ0_yz*gu03y+dQ0_zz*gu03z
               + Q1_xz*tgu13x+Q1_yz*tgu13y+Q1_zz*tgu13z + dQ1_xz*gu13x+dQ1_yz*gu13y+dQ1_zz*gu13z)

        # Store per-atom dWa1[4, 4] -> PARTIAL_RO_G[0..15]
        tl.store(po+0,  m1_00*tgv0x+m1_10*tgv0y+m1_20*tgv0z + dm1_00*gv0x+dm1_10*gv0y+dm1_20*gv0z, mask=m)
        tl.store(po+1,  m1_00*tgv1x+m1_10*tgv1y+m1_20*tgv1z + dm1_00*gv1x+dm1_10*gv1y+dm1_20*gv1z, mask=m)
        tl.store(po+2,  m1_00*tgv2x+m1_10*tgv2y+m1_20*tgv2z + dm1_00*gv2x+dm1_10*gv2y+dm1_20*gv2z, mask=m)
        tl.store(po+3,  m1_00*tgv3x+m1_10*tgv3y+m1_20*tgv3z + dm1_00*gv3x+dm1_10*gv3y+dm1_20*gv3z, mask=m)
        tl.store(po+4,  m1_01*tgv0x+m1_11*tgv0y+m1_21*tgv0z + dm1_01*gv0x+dm1_11*gv0y+dm1_21*gv0z, mask=m)
        tl.store(po+5,  m1_01*tgv1x+m1_11*tgv1y+m1_21*tgv1z + dm1_01*gv1x+dm1_11*gv1y+dm1_21*gv1z, mask=m)
        tl.store(po+6,  m1_01*tgv2x+m1_11*tgv2y+m1_21*tgv2z + dm1_01*gv2x+dm1_11*gv2y+dm1_21*gv2z, mask=m)
        tl.store(po+7,  m1_01*tgv3x+m1_11*tgv3y+m1_21*tgv3z + dm1_01*gv3x+dm1_11*gv3y+dm1_21*gv3z, mask=m)
        tl.store(po+8,  m1_02*tgv0x+m1_12*tgv0y+m1_22*tgv0z + dm1_02*gv0x+dm1_12*gv0y+dm1_22*gv0z, mask=m)
        tl.store(po+9,  m1_02*tgv1x+m1_12*tgv1y+m1_22*tgv1z + dm1_02*gv1x+dm1_12*gv1y+dm1_22*gv1z, mask=m)
        tl.store(po+10, m1_02*tgv2x+m1_12*tgv2y+m1_22*tgv2z + dm1_02*gv2x+dm1_12*gv2y+dm1_22*gv2z, mask=m)
        tl.store(po+11, m1_02*tgv3x+m1_12*tgv3y+m1_22*tgv3z + dm1_02*gv3x+dm1_12*gv3y+dm1_22*gv3z, mask=m)
        tl.store(po+12, m1_03*tgv0x+m1_13*tgv0y+m1_23*tgv0z + dm1_03*gv0x+dm1_13*gv0y+dm1_23*gv0z, mask=m)
        tl.store(po+13, m1_03*tgv1x+m1_13*tgv1y+m1_23*tgv1z + dm1_03*gv1x+dm1_13*gv1y+dm1_23*gv1z, mask=m)
        tl.store(po+14, m1_03*tgv2x+m1_13*tgv2y+m1_23*tgv2z + dm1_03*gv2x+dm1_13*gv2y+dm1_23*gv2z, mask=m)
        tl.store(po+15, m1_03*tgv3x+m1_13*tgv3y+m1_23*tgv3z + dm1_03*gv3x+dm1_13*gv3y+dm1_23*gv3z, mask=m)

        # tgM1 = tgV @ A1^T -> TG_RED[8..19] = (tgM1 - g_Rang_1[:3] * dot_divp) * inv_dp
        tgm1_00 = tgv0x*a1_00+tgv1x*a1_01+tgv2x*a1_02+tgv3x*a1_03; tgm1_01 = tgv0x*a1_10+tgv1x*a1_11+tgv2x*a1_12+tgv3x*a1_13
        tgm1_02 = tgv0x*a1_20+tgv1x*a1_21+tgv2x*a1_22+tgv3x*a1_23; tgm1_03 = tgv0x*a1_30+tgv1x*a1_31+tgv2x*a1_32+tgv3x*a1_33
        tgm1_10 = tgv0y*a1_00+tgv1y*a1_01+tgv2y*a1_02+tgv3y*a1_03; tgm1_11 = tgv0y*a1_10+tgv1y*a1_11+tgv2y*a1_12+tgv3y*a1_13
        tgm1_12 = tgv0y*a1_20+tgv1y*a1_21+tgv2y*a1_22+tgv3y*a1_23; tgm1_13 = tgv0y*a1_30+tgv1y*a1_31+tgv2y*a1_32+tgv3y*a1_33
        tgm1_20 = tgv0z*a1_00+tgv1z*a1_01+tgv2z*a1_02+tgv3z*a1_03; tgm1_21 = tgv0z*a1_10+tgv1z*a1_11+tgv2z*a1_12+tgv3z*a1_13
        tgm1_22 = tgv0z*a1_20+tgv1z*a1_21+tgv2z*a1_22+tgv3z*a1_23; tgm1_23 = tgv0z*a1_30+tgv1z*a1_31+tgv2z*a1_32+tgv3z*a1_33

        tl.store(tgo+8,  (tgm1_00 - tl.load(gr1+10,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+9,  (tgm1_01 - tl.load(gr1+11,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+10, (tgm1_02 - tl.load(gr1+12,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+11, (tgm1_03 - tl.load(gr1+13,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+12, (tgm1_10 - tl.load(gr1+14,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+13, (tgm1_11 - tl.load(gr1+15,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+14, (tgm1_12 - tl.load(gr1+16,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+15, (tgm1_13 - tl.load(gr1+17,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+16, (tgm1_20 - tl.load(gr1+18,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+17, (tgm1_21 - tl.load(gr1+19,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+18, (tgm1_22 - tl.load(gr1+20,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+19, (tgm1_23 - tl.load(gr1+21,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)

        # gQ0_1, gQ1_1 -> gp_1, gq_1; tgQ0, tgQ1 -> tgp, tgq
        gQ0_xx = gu00x*v0x+gu01x*v1x+gu02x*v2x+gu03x*v3x
        gQ0_yy = gu00y*v0y+gu01y*v1y+gu02y*v2y+gu03y*v3y
        gQ0_zz = gu00z*v0z+gu01z*v1z+gu02z*v2z+gu03z*v3z
        gQ0_xy = (gu00x*v0y+gu00y*v0x)+(gu01x*v1y+gu01y*v1x)+(gu02x*v2y+gu02y*v2x)+(gu03x*v3y+gu03y*v3x)
        gQ0_yz = (gu00y*v0z+gu00z*v0y)+(gu01y*v1z+gu01z*v1y)+(gu02y*v2z+gu02z*v2y)+(gu03y*v3z+gu03z*v3y)
        gQ0_xz = (gu00x*v0z+gu00z*v0x)+(gu01x*v1z+gu01z*v1x)+(gu02x*v2z+gu02z*v2x)+(gu03x*v3z+gu03z*v3x)

        gQ1_xx = gu10x*v0x+gu11x*v1x+gu12x*v2x+gu13x*v3x
        gQ1_yy = gu10y*v0y+gu11y*v1y+gu12y*v2y+gu13y*v3y
        gQ1_zz = gu10z*v0z+gu11z*v1z+gu12z*v2z+gu13z*v3z
        gQ1_xy = (gu10x*v0y+gu10y*v0x)+(gu11x*v1y+gu11y*v1x)+(gu12x*v2y+gu12y*v2x)+(gu13x*v3y+gu13y*v3x)
        gQ1_yz = (gu10y*v0z+gu10z*v0y)+(gu11y*v1z+gu11z*v1y)+(gu12y*v2z+gu12z*v2y)+(gu13y*v3z+gu13z*v3y)
        gQ1_xz = (gu10x*v0z+gu10z*v0x)+(gu11x*v1z+gu11z*v1x)+(gu12x*v2z+gu12z*v2x)+(gu13x*v3z+gu13z*v3x)

        tgQ0_xx = (tgu00x*v0x+gu00x*dv0x)+(tgu01x*v1x+gu01x*dv1x)+(tgu02x*v2x+gu02x*dv2x)+(tgu03x*v3x+gu03x*dv3x)
        tgQ0_yy = (tgu00y*v0y+gu00y*dv0y)+(tgu01y*v1y+gu01y*dv1y)+(tgu02y*v2y+gu02y*dv2y)+(tgu03y*v3y+gu03y*dv3y)
        tgQ0_zz = (tgu00z*v0z+gu00z*dv0z)+(tgu01z*v1z+gu01z*dv1z)+(tgu02z*v2z+gu02z*dv2z)+(tgu03z*v3z+gu03z*dv3z)
        tgQ0_xy = ((tgu00x*v0y+gu00x*dv0y+tgu00y*v0x+gu00y*dv0x)+(tgu01x*v1y+gu01x*dv1y+tgu01y*v1x+gu01y*dv1x)
                 + (tgu02x*v2y+gu02x*dv2y+tgu02y*v2x+gu02y*dv2x)+(tgu03x*v3y+gu03x*dv3y+tgu03y*v3x+gu03y*dv3x))
        tgQ0_yz = ((tgu00y*v0z+gu00y*dv0z+tgu00z*v0y+gu00z*dv0y)+(tgu01y*v1z+gu01y*dv1z+tgu01z*v1y+gu01z*dv1y)
                 + (tgu02y*v2z+gu02y*dv2z+tgu02z*v2y+gu02z*dv2y)+(tgu03y*v3z+gu03y*dv3z+tgu03z*v3y+gu03z*dv3y))
        tgQ0_xz = ((tgu00x*v0z+gu00x*dv0z+tgu00z*v0x+gu00z*dv0x)+(tgu01x*v1z+gu01x*dv1z+tgu01z*v1x+gu01z*dv1x)
                 + (tgu02x*v2z+gu02x*dv2z+tgu02z*v2x+gu02z*dv2x)+(tgu03x*v3z+gu03x*dv3z+tgu03z*v3x+gu03z*dv3x))

        tgQ1_xx = (tgu10x*v0x+gu10x*dv0x)+(tgu11x*v1x+gu11x*dv1x)+(tgu12x*v2x+gu12x*dv2x)+(tgu13x*v3x+gu13x*dv3x)
        tgQ1_yy = (tgu10y*v0y+gu10y*dv0y)+(tgu11y*v1y+gu11y*dv1y)+(tgu12y*v2y+gu12y*dv2y)+(tgu13y*v3y+gu13y*dv3y)
        tgQ1_zz = (tgu10z*v0z+gu10z*dv0z)+(tgu11z*v1z+gu11z*dv1z)+(tgu12z*v2z+gu12z*dv2z)+(tgu13z*v3z+gu13z*dv3z)
        tgQ1_xy = ((tgu10x*v0y+gu10x*dv0y+tgu10y*v0x+gu10y*dv0x)+(tgu11x*v1y+gu11x*dv1y+tgu11y*v1x+gu11y*dv1x)
                 + (tgu12x*v2y+gu12x*dv2y+tgu12y*v2x+gu12y*dv2x)+(tgu13x*v3y+gu13x*dv3y+tgu13y*v3x+gu13y*dv3x))
        tgQ1_yz = ((tgu10y*v0z+gu10y*dv0z+tgu10z*v0y+gu10z*dv0y)+(tgu11y*v1z+gu11y*dv1z+tgu11z*v1y+gu11z*dv1y)
                 + (tgu12y*v2z+gu12y*dv2z+tgu12z*v2y+gu12z*dv2y)+(tgu13y*v3z+gu13y*dv3z+tgu13z*v3y+gu13z*dv3y))
        tgQ1_xz = ((tgu10x*v0z+gu10x*dv0z+tgu10z*v0x+gu10z*dv0x)+(tgu11x*v1z+gu11x*dv1z+tgu11z*v1x+gu11z*dv1x)
                 + (tgu12x*v2z+gu12x*dv2z+tgu12z*v2x+gu12z*dv2x)+(tgu13x*v3z+gu13x*dv3z+tgu13z*v3x+gu13z*dv3x))

        gp0 = gQ0_xy*inv_s2; gp1 = gQ0_yz*inv_s2; gp2 = (-gQ0_xx-gQ0_yy+2.0*gQ0_zz)*inv_s6; gp3 = gQ0_xz*inv_s2; gp4 = (gQ0_xx-gQ0_yy)*inv_s2
        gq0 = gQ1_xy*inv_s2; gq1 = gQ1_yz*inv_s2; gq2 = (-gQ1_xx-gQ1_yy+2.0*gQ1_zz)*inv_s6; gq3 = gQ1_xz*inv_s2; gq4 = (gQ1_xx-gQ1_yy)*inv_s2
        tgp0 = tgQ0_xy*inv_s2; tgp1 = tgQ0_yz*inv_s2; tgp2 = (-tgQ0_xx-tgQ0_yy+2.0*tgQ0_zz)*inv_s6; tgp3 = tgQ0_xz*inv_s2; tgp4 = (tgQ0_xx-tgQ0_yy)*inv_s2
        tgq0 = tgQ1_xy*inv_s2; tgq1 = tgQ1_yz*inv_s2; tgq2 = (-tgQ1_xx-tgQ1_yy+2.0*tgQ1_zz)*inv_s6; tgq3 = tgQ1_xz*inv_s2; tgq4 = (tgQ1_xx-tgQ1_yy)*inv_s2

        # B222 1st-order & 2nd-order terms
        c1 = 0.23904572186687872; c2 = 0.20701966780270625; sqrt3 = 1.7320508075688772
        w48 = tl.load(INVSTD_ptr+48)*amask;       a0_1 = tl.load(gb1+48,mask=m,other=0.0)*w48; ta0 = tl.load(tgb+48,mask=m,other=0.0)*w48
        w49 = tl.load(INVSTD_ptr+49)*sqrt3*amask; a1_1 = tl.load(gb1+49,mask=m,other=0.0)*w49; ta1 = tl.load(tgb+49,mask=m,other=0.0)*w49
        w50 = tl.load(INVSTD_ptr+50)*sqrt3*amask; a2_1 = tl.load(gb1+50,mask=m,other=0.0)*w50; ta2 = tl.load(tgb+50,mask=m,other=0.0)*w50
        w51 = tl.load(INVSTD_ptr+51)*amask;       a3_1 = tl.load(gb1+51,mask=m,other=0.0)*w51; ta3 = tl.load(tgb+51,mask=m,other=0.0)*w51

        pp0 = 2.0*(c1*p0*p2 - c2*p1*p3); pp1 = -c1*p1*p2 + 2.0*c2*(p1*p4 - p0*p3)
        pp2 = c1*(p0*p0 + p4*p4 - 0.5*(p1*p1 + p3*p3) - p2*p2)
        pp3 = -c1*p3*p2 - 2.0*c2*(p3*p4 + p0*p1); pp4 = 2.0*c1*p4*p2 + c2*(p1*p1 - p3*p3)

        pq0 = c1*(p0*q2 + q0*p2) - c2*(p1*q3 + p3*q1)
        pq1 = -0.5*c1*(p1*q2 + q1*p2) + c2*(p1*q4 + q1*p4 - p0*q3 - q0*p3)
        pq2 = c1*(p0*q0 + p4*q4 - 0.5*(p1*q1 + p3*q3) - p2*q2)
        pq3 = -0.5*c1*(p3*q2 + q3*p2) + c2*(-p3*q4 - q3*p4 - p0*q1 - q0*p1)
        pq4 = c1*(p4*q2 + q4*p2) + c2*(p1*q1 - p3*q3)

        qq0 = 2.0*(c1*q0*q2 - c2*q1*q3); qq1 = -c1*q1*q2 + 2.0*c2*(q1*q4 - q0*q3)
        qq2 = c1*(q0*q0 + q4*q4 - 0.5*(q1*q1 + q3*q3) - q2*q2)
        qq3 = -c1*q3*q2 - 2.0*c2*(q3*q4 + q0*q1); qq4 = 2.0*c1*q4*q2 + c2*(q1*q1 - q3*q3)

        # Tangent bilinear helpers: h(p, dp), h(q, dp) + h(p, dq), h(q, dq)
        pdp0 = c1*(p0*dp2 + dp0*p2) - c2*(p1*dp3 + p3*dp1)
        pdp1 = -0.5*c1*(p1*dp2 + dp1*p2) + c2*(p1*dp4 + dp1*p4 - p0*dp3 - dp0*p3)
        pdp2 = c1*(p0*dp0 + p4*dp4 - 0.5*(p1*dp1 + p3*dp3) - p2*dp2)
        pdp3 = -0.5*c1*(p3*dp2 + dp3*p2) + c2*(-p3*dp4 - dp3*p4 - p0*dp1 - dp0*p1)
        pdp4 = c1*(p4*dp2 + dp4*p2) + c2*(p1*dp1 - p3*dp3)

        qdp_pdq0 = c1*(q0*dp2 + dp0*q2 + p0*dq2 + dq0*p2) - c2*(q1*dp3 + q3*dp1 + p1*dq3 + p3*dq1)
        qdp_pdq1 = -0.5*c1*(q1*dp2 + dp1*q2 + p1*dq2 + dq1*p2) + c2*(q1*dp4 + dp1*q4 - q0*dp3 - dp0*q3 + p1*dq4 + dq1*p4 - p0*dq3 - dq0*p3)
        qdp_pdq2 = c1*(q0*dp0 + q4*dp4 - 0.5*(q1*dp1 + q3*dp3) - q2*dp2 + p0*dq0 + p4*dq4 - 0.5*(p1*dq1 + p3*dq3) - p2*dq2)
        qdp_pdq3 = -0.5*c1*(q3*dp2 + dp3*q2 + p3*dq2 + dq3*p2) + c2*(-q3*dp4 - dp3*q4 - q0*dp1 - dp0*q1 - p3*dq4 - dq3*p4 - p0*dq1 - dq0*p1)
        qdp_pdq4 = c1*(q4*dp2 + dp4*q2 + p4*dq2 + dq4*p2) + c2*(q1*dp1 - q3*dp3 + p1*dq1 - p3*dq3)

        qdq0 = c1*(q0*dq2 + dq0*q2) - c2*(q1*dq3 + q3*dq1)
        qdq1 = -0.5*c1*(q1*dq2 + dq1*q2) + c2*(q1*dq4 + dq1*q4 - q0*dq3 - dq0*q3)
        qdq2 = c1*(q0*dq0 + q4*dq4 - 0.5*(q1*dq1 + q3*dq3) - q2*dq2)
        qdq3 = -0.5*c1*(q3*dq2 + dq3*q2) + c2*(-q3*dq4 - dq3*q4 - q0*dq1 - dq0*q1)
        qdq4 = c1*(q4*dq2 + dq4*q2) + c2*(q1*dq1 - q3*dq3)

        gp0 += 3.0*a0_1*pp0 + 2.0*a1_1*pq0 + a2_1*qq0
        gp1 += 3.0*a0_1*pp1 + 2.0*a1_1*pq1 + a2_1*qq1
        gp2 += 3.0*a0_1*pp2 + 2.0*a1_1*pq2 + a2_1*qq2
        gp3 += 3.0*a0_1*pp3 + 2.0*a1_1*pq3 + a2_1*qq3
        gp4 += 3.0*a0_1*pp4 + 2.0*a1_1*pq4 + a2_1*qq4

        gq0 += a1_1*pp0 + 2.0*a2_1*pq0 + 3.0*a3_1*qq0
        gq1 += a1_1*pp1 + 2.0*a2_1*pq1 + 3.0*a3_1*qq1
        gq2 += a1_1*pp2 + 2.0*a2_1*pq2 + 3.0*a3_1*qq2
        gq3 += a1_1*pp3 + 2.0*a2_1*pq3 + 3.0*a3_1*qq3
        gq4 += a1_1*pp4 + 2.0*a2_1*pq4 + 3.0*a3_1*qq4

        tgp0 += 3.0*ta0*pp0 + 2.0*ta1*pq0 + ta2*qq0 + 6.0*a0_1*pdp0 + 2.0*a1_1*qdp_pdq0 + 2.0*a2_1*qdq0
        tgp1 += 3.0*ta0*pp1 + 2.0*ta1*pq1 + ta2*qq1 + 6.0*a0_1*pdp1 + 2.0*a1_1*qdp_pdq1 + 2.0*a2_1*qdq1
        tgp2 += 3.0*ta0*pp2 + 2.0*ta1*pq2 + ta2*qq2 + 6.0*a0_1*pdp2 + 2.0*a1_1*qdp_pdq2 + 2.0*a2_1*qdq2
        tgp3 += 3.0*ta0*pp3 + 2.0*ta1*pq3 + ta2*qq3 + 6.0*a0_1*pdp3 + 2.0*a1_1*qdp_pdq3 + 2.0*a2_1*qdq3
        tgp4 += 3.0*ta0*pp4 + 2.0*ta1*pq4 + ta2*qq4 + 6.0*a0_1*pdp4 + 2.0*a1_1*qdp_pdq4 + 2.0*a2_1*qdq4

        tgq0 += ta1*pp0 + 2.0*ta2*pq0 + 3.0*ta3*qq0 + 2.0*a1_1*pdp0 + 2.0*a2_1*qdp_pdq0 + 6.0*a3_1*qdq0
        tgq1 += ta1*pp1 + 2.0*ta2*pq1 + 3.0*ta3*qq1 + 2.0*a1_1*pdp1 + 2.0*a2_1*qdp_pdq1 + 6.0*a3_1*qdq1
        tgq2 += ta1*pp2 + 2.0*ta2*pq2 + 3.0*ta3*qq2 + 2.0*a1_1*pdp2 + 2.0*a2_1*qdp_pdq2 + 6.0*a3_1*qdq2
        tgq3 += ta1*pp3 + 2.0*ta2*pq3 + 3.0*ta3*qq3 + 2.0*a1_1*pdp3 + 2.0*a2_1*qdp_pdq3 + 6.0*a3_1*qdq3
        tgq4 += ta1*pp4 + 2.0*ta2*pq4 + 3.0*ta3*qq4 + 2.0*a1_1*pdp4 + 2.0*a2_1*qdp_pdq4 + 6.0*a3_1*qdq4

        # G2 weights (1st & 2nd order)
        w18 = 2.0*tl.load(INVSTD_ptr+18)*amask;   gg2_00 = tl.load(gb1+18,mask=m,other=0.0)*w18; tgg2_00 = tl.load(tgb+18,mask=m,other=0.0)*w18
        w19 = sqrt2*tl.load(INVSTD_ptr+19)*amask; gg2_01 = tl.load(gb1+19,mask=m,other=0.0)*w19; tgg2_01 = tl.load(tgb+19,mask=m,other=0.0)*w19
        w20 = sqrt2*tl.load(INVSTD_ptr+20)*amask; gg2_02 = tl.load(gb1+20,mask=m,other=0.0)*w20; tgg2_02 = tl.load(tgb+20,mask=m,other=0.0)*w20
        w21 = sqrt2*tl.load(INVSTD_ptr+21)*amask; gg2_03 = tl.load(gb1+21,mask=m,other=0.0)*w21; tgg2_03 = tl.load(tgb+21,mask=m,other=0.0)*w21
        w22 = 2.0*tl.load(INVSTD_ptr+22)*amask;   gg2_11 = tl.load(gb1+22,mask=m,other=0.0)*w22; tgg2_11 = tl.load(tgb+22,mask=m,other=0.0)*w22
        w23 = sqrt2*tl.load(INVSTD_ptr+23)*amask; gg2_12 = tl.load(gb1+23,mask=m,other=0.0)*w23; tgg2_12 = tl.load(tgb+23,mask=m,other=0.0)*w23
        w24 = sqrt2*tl.load(INVSTD_ptr+24)*amask; gg2_13 = tl.load(gb1+24,mask=m,other=0.0)*w24; tgg2_13 = tl.load(tgb+24,mask=m,other=0.0)*w24
        w25 = 2.0*tl.load(INVSTD_ptr+25)*amask;   gg2_22 = tl.load(gb1+25,mask=m,other=0.0)*w25; tgg2_22 = tl.load(tgb+25,mask=m,other=0.0)*w25
        w26 = sqrt2*tl.load(INVSTD_ptr+26)*amask; gg2_23 = tl.load(gb1+26,mask=m,other=0.0)*w26; tgg2_23 = tl.load(tgb+26,mask=m,other=0.0)*w26
        w27 = 2.0*tl.load(INVSTD_ptr+27)*amask;   gg2_33 = tl.load(gb1+27,mask=m,other=0.0)*w27; tgg2_33 = tl.load(tgb+27,mask=m,other=0.0)*w27

        # Accumulators for dWp2[4, 2] and dWa2[4, 4] over m = 0..4
        dwp00 = tl.zeros([BLOCK], dtype=tl.float32); dwp01 = tl.zeros([BLOCK], dtype=tl.float32)
        dwp10 = tl.zeros([BLOCK], dtype=tl.float32); dwp11 = tl.zeros([BLOCK], dtype=tl.float32)
        dwp20 = tl.zeros([BLOCK], dtype=tl.float32); dwp21 = tl.zeros([BLOCK], dtype=tl.float32)
        dwp30 = tl.zeros([BLOCK], dtype=tl.float32); dwp31 = tl.zeros([BLOCK], dtype=tl.float32)

        da2_00 = tl.zeros([BLOCK], dtype=tl.float32); da2_01 = tl.zeros([BLOCK], dtype=tl.float32); da2_02 = tl.zeros([BLOCK], dtype=tl.float32); da2_03 = tl.zeros([BLOCK], dtype=tl.float32)
        da2_10 = tl.zeros([BLOCK], dtype=tl.float32); da2_11 = tl.zeros([BLOCK], dtype=tl.float32); da2_12 = tl.zeros([BLOCK], dtype=tl.float32); da2_13 = tl.zeros([BLOCK], dtype=tl.float32)
        da2_20 = tl.zeros([BLOCK], dtype=tl.float32); da2_21 = tl.zeros([BLOCK], dtype=tl.float32); da2_22 = tl.zeros([BLOCK], dtype=tl.float32); da2_23 = tl.zeros([BLOCK], dtype=tl.float32)
        da2_30 = tl.zeros([BLOCK], dtype=tl.float32); da2_31 = tl.zeros([BLOCK], dtype=tl.float32); da2_32 = tl.zeros([BLOCK], dtype=tl.float32); da2_33 = tl.zeros([BLOCK], dtype=tl.float32)

        # Unroll l=2 components m_c = 0..4
        for mc in tl.static_range(5):
            off_m = 20 + mc * 4
            off_gr = 22 + mc * 4
            if mc == 0:
                gp_m = gp0; gq_m = gq0; tgp_m = tgp0; tgq_m = tgq0
            elif mc == 1:
                gp_m = gp1; gq_m = gq1; tgp_m = tgp1; tgq_m = tgq1
            elif mc == 2:
                gp_m = gp2; gq_m = gq2; tgp_m = tgp2; tgq_m = tgq2
            elif mc == 3:
                gp_m = gp3; gq_m = gq3; tgp_m = tgp3; tgq_m = tgq3
            else:
                gp_m = gp4; gq_m = gq4; tgp_m = tgp4; tgq_m = tgq4

            r0 = tl.load(mb+off_m+0,mask=m,other=0.0); r1 = tl.load(mb+off_m+1,mask=m,other=0.0); r2 = tl.load(mb+off_m+2,mask=m,other=0.0); r3 = tl.load(mb+off_m+3,mask=m,other=0.0)
            dr0 = tl.load(dmb+off_m+0,mask=m,other=0.0); dr1 = tl.load(dmb+off_m+1,mask=m,other=0.0); dr2 = tl.load(dmb+off_m+2,mask=m,other=0.0); dr3 = tl.load(dmb+off_m+3,mask=m,other=0.0)

            t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31
            t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
            dt0 = dr0*a2_00+dr1*a2_10+dr2*a2_20+dr3*a2_30; dt1 = dr0*a2_01+dr1*a2_11+dr2*a2_21+dr3*a2_31
            dt2 = dr0*a2_02+dr1*a2_12+dr2*a2_22+dr3*a2_32; dt3 = dr0*a2_03+dr1*a2_13+dr2*a2_23+dr3*a2_33

            dwp00 += t0*tgp_m + dt0*gp_m; dwp01 += t0*tgq_m + dt0*gq_m
            dwp10 += t1*tgp_m + dt1*gp_m; dwp11 += t1*tgq_m + dt1*gq_m
            dwp20 += t2*tgp_m + dt2*gp_m; dwp21 += t2*tgq_m + dt2*gq_m
            dwp30 += t3*tgp_m + dt3*gp_m; dwp31 += t3*tgq_m + dt3*gq_m

            gt0 = gg2_00*t0+gg2_01*t1+gg2_02*t2+gg2_03*t3 + gp_m*wp_00+gq_m*wp_01
            gt1 = gg2_01*t0+gg2_11*t1+gg2_12*t2+gg2_13*t3 + gp_m*wp_10+gq_m*wp_11
            gt2 = gg2_02*t0+gg2_12*t1+gg2_22*t2+gg2_23*t3 + gp_m*wp_20+gq_m*wp_21
            gt3 = gg2_03*t0+gg2_13*t1+gg2_23*t2+gg2_33*t3 + gp_m*wp_30+gq_m*wp_31

            tgt0 = (tgg2_00*t0+gg2_00*dt0 + tgg2_01*t1+gg2_01*dt1 + tgg2_02*t2+gg2_02*dt2 + tgg2_03*t3+gg2_03*dt3 + tgp_m*wp_00+tgq_m*wp_01)
            tgt1 = (tgg2_01*t0+gg2_01*dt0 + tgg2_11*t1+gg2_11*dt1 + tgg2_12*t2+gg2_12*dt2 + tgg2_13*t3+gg2_13*dt3 + tgp_m*wp_10+tgq_m*wp_11)
            tgt2 = (tgg2_02*t0+gg2_02*dt0 + tgg2_12*t1+gg2_12*dt1 + tgg2_22*t2+gg2_22*dt2 + tgg2_23*t3+gg2_23*dt3 + tgp_m*wp_20+tgq_m*wp_21)
            tgt3 = (tgg2_03*t0+gg2_03*dt0 + tgg2_13*t1+gg2_13*dt1 + tgg2_23*t2+gg2_23*dt2 + tgg2_33*t3+gg2_33*dt3 + tgp_m*wp_30+tgq_m*wp_31)

            da2_00 += r0*tgt0 + dr0*gt0; da2_01 += r0*tgt1 + dr0*gt1; da2_02 += r0*tgt2 + dr0*gt2; da2_03 += r0*tgt3 + dr0*gt3
            da2_10 += r1*tgt0 + dr1*gt0; da2_11 += r1*tgt1 + dr1*gt1; da2_12 += r1*tgt2 + dr1*gt2; da2_13 += r1*tgt3 + dr1*gt3
            da2_20 += r2*tgt0 + dr2*gt0; da2_21 += r2*tgt1 + dr2*gt1; da2_22 += r2*tgt2 + dr2*gt2; da2_23 += r2*tgt3 + dr2*gt3
            da2_30 += r3*tgt0 + dr3*gt0; da2_31 += r3*tgt1 + dr3*gt1; da2_32 += r3*tgt2 + dr3*gt2; da2_33 += r3*tgt3 + dr3*gt3

            tgm2_0 = tgt0*a2_00+tgt1*a2_01+tgt2*a2_02+tgt3*a2_03; tgm2_1 = tgt0*a2_10+tgt1*a2_11+tgt2*a2_12+tgt3*a2_13
            tgm2_2 = tgt0*a2_20+tgt1*a2_21+tgt2*a2_22+tgt3*a2_23; tgm2_3 = tgt0*a2_30+tgt1*a2_31+tgt2*a2_32+tgt3*a2_33
            tl.store(tgo+off_m+0, (tgm2_0 - tl.load(gr1+off_gr+0,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
            tl.store(tgo+off_m+1, (tgm2_1 - tl.load(gr1+off_gr+1,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
            tl.store(tgo+off_m+2, (tgm2_2 - tl.load(gr1+off_gr+2,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
            tl.store(tgo+off_m+3, (tgm2_3 - tl.load(gr1+off_gr+3,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)

        tl.store(po+16, da2_00, mask=m); tl.store(po+17, da2_01, mask=m); tl.store(po+18, da2_02, mask=m); tl.store(po+19, da2_03, mask=m)
        tl.store(po+20, da2_10, mask=m); tl.store(po+21, da2_11, mask=m); tl.store(po+22, da2_12, mask=m); tl.store(po+23, da2_13, mask=m)
        tl.store(po+24, da2_20, mask=m); tl.store(po+25, da2_21, mask=m); tl.store(po+26, da2_22, mask=m); tl.store(po+27, da2_23, mask=m)
        tl.store(po+28, da2_30, mask=m); tl.store(po+29, da2_31, mask=m); tl.store(po+30, da2_32, mask=m); tl.store(po+31, da2_33, mask=m)

        tl.store(po+32, dwp00, mask=m); tl.store(po+33, dwp01, mask=m)
        tl.store(po+34, dwp10, mask=m); tl.store(po+35, dwp11, mask=m)
        tl.store(po+36, dwp20, mask=m); tl.store(po+37, dwp21, mask=m)
        tl.store(po+38, dwp30, mask=m); tl.store(po+39, dwp31, mask=m)

    # ==========================================================================
    # Kernel 12: Zero-Atomic Edge 2nd-Order Backward -> PARTIAL_RAD_G, PARTIAL_PF_G
    # ==========================================================================
    @triton.jit
    def _train_edge_bwd2_kernel(
        BATCH_FIDS_ptr,     # [B] int32
        B_ATYPE_ptr,        # [N] int32
        GF_ptr,             # [N, 3] fp32
        G_RED1_ptr,         # [N, 42] fp32
        TG_RED_ptr,         # [N, 40] fp32
        ROW_PTR_ptr,        # [F, NAT+1] int32
        SRC_ptr,            # [F, E_MAX] int32
        PID_ptr,            # [F, E_MAX] int32
        R_ptr,              # [F, E_MAX] fp32
        INV_R_ptr,          # [F, E_MAX] fp32
        U_ptr,              # [F, E_MAX, 3] fp32
        ENV_ptr,            # [F, E_MAX] fp32
        DENV_ptr,           # [F, E_MAX] fp32
        FREQS_ptr,          # [16] fp32
        W1_G_ptr,           # [16, 32] fp32
        W1_V_ptr,           # [16, 32] fp32
        W2_ptr,             # [32, 16] fp32
        GAMMA_ptr,          # [N_PAIRS, 16] fp32
        PARTIAL_RAD_G_ptr,  # [N, 1552] fp32 OUTPUT (dfreqs[16], dWr1_g[16,32], dWr1_v[16,32], dWr2[32,16])
        PARTIAL_PF_G_ptr,   # [N, T_ACT, 16] fp32 OUTPUT (dGamma[8], dBeta[8] per neighbor type tj)
        N,
        NAT,                # runtime int32
        E_MAX,              # runtime int32
        T_ACT: tl.constexpr,
        BN: tl.constexpr,
    ):
        tl.static_assert(T_ACT <= 16)
        idx = tl.program_id(0)
        if idx >= N:
            return
        b = idx // NAT
        a = idx - b * NAT
        atom_base = b * NAT
        fid = tl.load(BATCH_FIDS_ptr + b)

        gfi_x = tl.load(GF_ptr + idx * 3 + 0)
        gfi_y = tl.load(GF_ptr + idx * 3 + 1)
        gfi_z = tl.load(GF_ptr + idx * 3 + 2)

        nat_p1_i64 = tl.full((), 0, dtype=tl.int64) + (NAT + 1)
        row_off = fid.to(tl.int64) * nat_p1_i64 + a.to(tl.int64)
        lo = tl.load(ROW_PTR_ptr + row_off)
        hi = tl.load(ROW_PTR_ptr + row_off + 1)

        r8 = tl.arange(0, 8)
        r16 = tl.arange(0, 16)
        r32 = tl.arange(0, 32)
        m24 = r32[None, :] < 24
        m_ang = (r16[:, None] < 8) & (r16[None, :] < 4)

        freqs = tl.load(FREQS_ptr + r16)
        w1_g = tl.load(W1_G_ptr + r16[:, None] * 32 + r32[None, :])
        w1_v = tl.load(W1_V_ptr + r16[:, None] * 32 + r32[None, :])
        w2 = tl.load(W2_ptr + r32[:, None] * 16 + r16[None, :])
        w1_g_t = tl.trans(w1_g)
        w1_v_t = tl.trans(w1_v)
        w2_t = tl.trans(w2)

        gr1_base = G_RED1_ptr + idx * 42
        g_r0_1 = tl.load(gr1_base + 2 + r16, mask=r16 < 8, other=0.0)
        g_rang_1 = tl.load(gr1_base + 10 + r16[:, None] * 4 + r16[None, :], mask=m_ang, other=0.0)

        tgr_base = TG_RED_ptr + idx * 40
        tg_r0 = tl.load(tgr_base + r16, mask=r16 < 8, other=0.0)
        tg_rang = tl.load(tgr_base + 8 + r16[:, None] * 4 + r16[None, :], mask=m_ang, other=0.0)

        acc_dfreqs = tl.zeros([16], dtype=tl.float64)
        acc_dWr1_g = tl.zeros([16, 32], dtype=tl.float32)
        acc_dWr1_v = tl.zeros([16, 32], dtype=tl.float32)
        acc_dWr2 = tl.zeros([32, 16], dtype=tl.float32)
        acc_dGamma = tl.zeros([16, 16], dtype=tl.float32)
        acc_dBeta = tl.zeros([16, 16], dtype=tl.float32)

        sqrt3 = 1.7320508075688772
        half_sqrt3 = 0.8660254037844386
        lane = tl.arange(0, BN)
        e_base = fid.to(tl.int64) * (tl.full((), 0, dtype=tl.int64) + E_MAX)

        for base in range(lo, hi, BN):
            p = base + lane
            m = p < hi
            ep = e_base + p.to(tl.int64)
            env = tl.load(ENV_ptr + ep, mask=m, other=0.0)
            valid = m & (env > 0.0)

            j_local = tl.load(SRC_ptr + ep, mask=valid, other=0)
            j = atom_base + j_local
            pid = tl.load(PID_ptr + ep, mask=valid, other=0)
            tj = tl.load(B_ATYPE_ptr + j, mask=valid, other=0)

            r = tl.load(R_ptr + ep, mask=valid, other=1.0)
            inv_r = tl.load(INV_R_ptr + ep, mask=valid, other=1.0)
            ux = tl.load(U_ptr + ep * 3 + 0, mask=valid, other=0.0)
            uy = tl.load(U_ptr + ep * 3 + 1, mask=valid, other=0.0)
            uz = tl.load(U_ptr + ep * 3 + 2, mask=valid, other=0.0)
            denv_dr = tl.load(DENV_ptr + ep, mask=valid, other=0.0)

            gfj_x = tl.load(GF_ptr + j * 3 + 0, mask=valid, other=0.0)
            gfj_y = tl.load(GF_ptr + j * 3 + 1, mask=valid, other=0.0)
            gfj_z = tl.load(GF_ptr + j * 3 + 2, mask=valid, other=0.0)
            drx = gfi_x - gfj_x
            dry = gfi_y - gfj_y
            drz = gfi_z - gfj_z

            dot_r = tl.where(valid, ux * drx + uy * dry + uz * drz, 0.0)
            dux = tl.where(valid, (drx - dot_r * ux) * inv_r, 0.0)
            duy = tl.where(valid, (dry - dot_r * uy) * inv_r, 0.0)
            duz = tl.where(valid, (drz - dot_r * uz) * inv_r, 0.0)
            dot_env = denv_dr * dot_r

            # Bessel primal + deriv + exact mixed deriv cos(z), -freqs*sin(z)
            z = r[:, None] * freqs[None, :]
            is_small = tl.abs(z) < 0.05
            safe_z = tl.where(is_small, 1.0, z)
            sin_z = tl.sin(z)
            cos_z = tl.cos(z)
            inv_sz = 1.0 / safe_z
            z2 = z * z
            z4 = z2 * z2
            rbf = tl.where(
                valid[:, None],
                freqs[None, :] * tl.where(
                    is_small,
                    1.0 - z2 * (1.0 / 6.0) + z4 * (1.0 / 120.0) - (z4 * z2) * (1.0 / 5040.0),
                    sin_z * inv_sz,
                ),
                0.0,
            )
            drbf_dr = (freqs[None, :] * freqs[None, :]) * tl.where(
                is_small,
                z * (-1.0 / 3.0 + z2 * (1.0 / 30.0) - z4 * (1.0 / 840.0)),
                (safe_z * cos_z - sin_z) * (inv_sz * inv_sz),
            )
            dot_rbf = tl.where(valid[:, None], drbf_dr * dot_r[:, None], 0.0)

            gate = tl.dot(rbf, w1_g, allow_tf32=False)
            val = tl.dot(rbf, w1_v, allow_tf32=False)
            sig_g = tl.sigmoid(gate)
            psi0 = tl.where(m24, gate * sig_g, 0.0)
            psi1 = tl.where(m24, sig_g * (1.0 + gate * (1.0 - sig_g)), 0.0)
            psi2 = tl.where(m24, sig_g * (1.0 - sig_g) * (2.0 + gate * (1.0 - 2.0 * sig_g)), 0.0)
            hid = psi0 * val
            rad = tl.dot(hid, w2, allow_tf32=False)

            dot_g = tl.dot(dot_rbf, w1_g, allow_tf32=False)
            dot_v = tl.dot(dot_rbf, w1_v, allow_tf32=False)
            dot_h = psi1 * val * dot_g + psi0 * dot_v
            dot_rad = tl.dot(dot_h, w2, allow_tf32=False)

            snorm = ux * ux + uy * uy + uz * uz
            b1 = ux; b2 = uy; b3 = uz
            b4 = sqrt3 * ux * uy; b5 = sqrt3 * uy * uz
            b6 = 0.5 * (3.0 * uz * uz - snorm)
            b7 = sqrt3 * ux * uz; b8 = half_sqrt3 * (ux * ux - uy * uy)

            db1 = dux; db2 = duy; db3 = duz
            db4 = sqrt3 * (dux * uy + ux * duy)
            db5 = sqrt3 * (duy * uz + uy * duz)
            db6 = 2.0 * uz * duz - ux * dux - uy * duy
            db7 = sqrt3 * (dux * uz + ux * duz)
            db8 = sqrt3 * (ux * dux - uy * duy)

            h_mat = tl.where(r16[None, :] == 0, b1[:, None],
                    tl.where(r16[None, :] == 1, b2[:, None],
                    tl.where(r16[None, :] == 2, b3[:, None],
                    tl.where(r16[None, :] == 3, b4[:, None],
                    tl.where(r16[None, :] == 4, b5[:, None],
                    tl.where(r16[None, :] == 5, b6[:, None],
                    tl.where(r16[None, :] == 6, b7[:, None],
                    tl.where(r16[None, :] == 7, b8[:, None], 0.0))))))))
            dh_mat = tl.where(r16[None, :] == 0, db1[:, None],
                     tl.where(r16[None, :] == 1, db2[:, None],
                     tl.where(r16[None, :] == 2, db3[:, None],
                     tl.where(r16[None, :] == 3, db4[:, None],
                     tl.where(r16[None, :] == 4, db5[:, None],
                     tl.where(r16[None, :] == 5, db6[:, None],
                     tl.where(r16[None, :] == 6, db7[:, None],
                     tl.where(r16[None, :] == 7, db8[:, None], 0.0))))))))

            h_ang1 = tl.dot(h_mat, g_rang_1, allow_tf32=False)
            g_phi1 = tl.where(valid[:, None], g_r0_1[None, :] + env[:, None] * h_ang1, 0.0)

            h_ang_tg = tl.dot(h_mat, tg_rang, allow_tf32=False)
            h_ang_dot = dot_env[:, None] * h_ang1 + env[:, None] * tl.dot(dh_mat, g_rang_1, allow_tf32=False)
            tg_phi = tl.where(valid[:, None], tg_r0[None, :] + env[:, None] * h_ang_tg + h_ang_dot, 0.0)

            # Accumulate dGamma and dBeta grouped by neighbor type tj (exact masked reductions, no one-hot dot)
            dg_edge = tg_phi * (env[:, None] * rad) + g_phi1 * (dot_env[:, None] * rad + env[:, None] * dot_rad)
            db_edge = tg_phi * env[:, None] + g_phi1 * dot_env[:, None]
            for t_idx in range(0, T_ACT):
                sel_t = valid & (tj == t_idx)
                dg_t = tl.sum(tl.where(sel_t[:, None], dg_edge, 0.0), axis=0)
                db_t = tl.sum(tl.where(sel_t[:, None], db_edge, 0.0), axis=0)
                row_m = r16[:, None] == t_idx
                acc_dGamma = tl.where(row_m, acc_dGamma + dg_t[None, :], acc_dGamma)
                acc_dBeta = tl.where(row_m, acc_dBeta + db_t[None, :], acc_dBeta)

            sc = tl.load(GAMMA_ptr + pid[:, None] * 16 + r16[None, :], mask=valid[:, None], other=0.0)
            g_rad1 = tl.where(valid[:, None], (env[:, None] * sc) * g_phi1, 0.0)
            tg_rad = tl.where(valid[:, None], sc * (env[:, None] * tg_phi + dot_env[:, None] * g_phi1), 0.0)

            acc_dWr2 += tl.dot(tl.trans(hid), tg_rad, allow_tf32=False) + tl.dot(tl.trans(dot_h), g_rad1, allow_tf32=False)
            g_h1 = tl.dot(g_rad1, w2_t, allow_tf32=False)
            tg_h = tl.dot(tg_rad, w2_t, allow_tf32=False)

            g_v1 = tl.where(valid[:, None], g_h1 * psi0, 0.0)
            g_g1 = tl.where(valid[:, None], g_h1 * val * psi1, 0.0)
            tg_v = tl.where(valid[:, None], tg_h * psi0 + g_h1 * psi1 * dot_g, 0.0)
            tg_g = tl.where(valid[:, None], tg_h * val * psi1 + g_h1 * (psi2 * val * dot_g + psi1 * dot_v), 0.0)

            acc_dWr1_g += tl.dot(tl.trans(rbf), tg_g, allow_tf32=False) + tl.dot(tl.trans(dot_rbf), g_g1, allow_tf32=False)
            acc_dWr1_v += tl.dot(tl.trans(rbf), tg_v, allow_tf32=False) + tl.dot(tl.trans(dot_rbf), g_v1, allow_tf32=False)

            g_rbf1 = tl.dot(g_g1, w1_g_t, allow_tf32=False) + tl.dot(g_v1, w1_v_t, allow_tf32=False)
            tg_rbf = tl.dot(tg_g, w1_g_t, allow_tf32=False) + tl.dot(tg_v, w1_v_t, allow_tf32=False)
            tg64 = tg_rbf.to(tl.float64)
            cz64 = cos_z.to(tl.float64)
            gr64 = g_rbf1.to(tl.float64)
            fr64 = freqs[None, :].to(tl.float64)
            sz64 = sin_z.to(tl.float64)
            dr64 = dot_r[:, None].to(tl.float64)
            acc_dfreqs += tl.sum(tl.where(valid[:, None], tg64 * cz64 - gr64 * (fr64 * sz64 * dr64), 0.0), axis=0)

        # Store per-atom partial grads into padded full-width power-of-2 layout (zero column masking / aliasing!)
        pr = PARTIAL_RAD_G_ptr + idx.to(tl.int64) * 1552
        tl.store(pr + r16, acc_dfreqs.to(tl.float32))
        tl.store(pr + 16 + r16[:, None] * 32 + r32[None, :], acc_dWr1_g)
        tl.store(pr + 528 + r16[:, None] * 32 + r32[None, :], acc_dWr1_v)
        tl.store(pr + 1040 + r32[:, None] * 16 + r16[None, :], acc_dWr2)

        pf_base = PARTIAL_PF_G_ptr + idx * (T_ACT * 16)
        for t_idx in range(0, T_ACT):
            dg_row16 = tl.sum(tl.where(r16[:, None] == t_idx, acc_dGamma, 0.0), axis=0)
            db_row16 = tl.sum(tl.where(r16[:, None] == t_idx, acc_dBeta, 0.0), axis=0)
            dg8 = tl.sum(tl.where(r16[:, None] == r8[None, :], dg_row16[:, None], 0.0), axis=0)
            db8 = tl.sum(tl.where(r16[:, None] == r8[None, :], db_row16[:, None], 0.0), axis=0)
            tl.store(pf_base + t_idx * 16 + r8, dg8)
            tl.store(pf_base + t_idx * 16 + 8 + r8, db8)

    # ==========================================================================
    # Kernel 13A: 41-CTA Parallel Vectorized FP64 Radial Partial Reducer (2 ptrs!)
    # ==========================================================================
    @triton.jit
    def _reduce_rad_partials_parallel_kernel(
        PARTIAL_RAD_G_ptr,  # [N, 1552] fp32
        FLAT_G_ptr,         # [N_PARAMS] fp32 OUTPUT
        N,
        OFF_FREQS: tl.constexpr,
        OFF_RAD_W0: tl.constexpr,
        OFF_RAD_W1: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """K13A: 41-CTA exact FP64 reduction for freqs[16], rad_w0[16,48], rad_w1[24,8] (2 ptrs / 36B)."""
        pid = tl.program_id(0)
        lane = tl.arange(0, BLOCK)
        if pid == 0:
            r16 = tl.arange(0, 16)
            acc_f = tl.zeros([16], dtype=tl.float64)
            for i0 in range(0, N, BLOCK):
                iv = i0 + lane
                mi = iv < N
                offs = iv.to(tl.int64)[:, None] * 1552 + r16[None, :]
                acc_f += tl.sum(tl.load(PARTIAL_RAD_G_ptr + offs, mask=mi[:, None], other=0.0).to(tl.float64), axis=0)
            tl.store(FLAT_G_ptr + OFF_FREQS + r16, acc_f.to(tl.float32))
        elif pid <= 16:
            row = pid - 1
            r32 = tl.arange(0, 32)
            m24 = r32 < 24
            off_g = 16 + row * 32
            off_v = 528 + row * 32
            acc_wg = tl.zeros([32], dtype=tl.float64)
            acc_wv = tl.zeros([32], dtype=tl.float64)
            for i0 in range(0, N, BLOCK):
                iv = i0 + lane
                mi = iv < N
                m2d = mi[:, None] & m24[None, :]
                base = iv.to(tl.int64)[:, None] * 1552
                acc_wg += tl.sum(tl.load(PARTIAL_RAD_G_ptr + base + off_g + r32[None, :], mask=m2d, other=0.0).to(tl.float64), axis=0)
                acc_wv += tl.sum(tl.load(PARTIAL_RAD_G_ptr + base + off_v + r32[None, :], mask=m2d, other=0.0).to(tl.float64), axis=0)
            tl.store(FLAT_G_ptr + OFF_RAD_W0 + row * 48 + r32, acc_wg.to(tl.float32), mask=m24)
            tl.store(FLAT_G_ptr + OFF_RAD_W0 + row * 48 + 24 + r32, acc_wv.to(tl.float32), mask=m24)
        else:
            row = pid - 17
            if row >= 24:
                return
            r8 = tl.arange(0, 8)
            off_w2 = 1040 + row * 16
            acc_w2 = tl.zeros([8], dtype=tl.float64)
            for i0 in range(0, N, BLOCK):
                iv = i0 + lane
                mi = iv < N
                offs = iv.to(tl.int64)[:, None] * 1552 + off_w2 + r8[None, :]
                acc_w2 += tl.sum(tl.load(PARTIAL_RAD_G_ptr + offs, mask=mi[:, None], other=0.0).to(tl.float64), axis=0)
            tl.store(FLAT_G_ptr + OFF_RAD_W1 + row * 8 + r8, acc_w2.to(tl.float32))

    # ==========================================================================
    # Kernel 13: Zero-Atomic 1-CTA Partial Reducer + OrderedPairFiLM Backward -> FLAT_G
    # ==========================================================================
    @triton.jit
    def _reduce_partials_and_pair_film_bwd_kernel(
        PARTIAL_RAD_G_ptr,  # [N, 1552] fp32
        PARTIAL_RO_G_ptr,   # [N, 48] fp32
        PARTIAL_PF_G_ptr,   # [N, T_ACT, 16] fp32
        B_ATYPE_ptr,        # [N] int32
        TYPE_IDS_ptr,       # [T_ACT] int64/int32
        PF_Z_ptr,           # [N_PAIRS, 16] fp32
        PF_G_ptr,           # [N_PAIRS, 48] fp32
        PF_V_ptr,           # [N_PAIRS, 48] fp32
        PF_H_ptr,           # [N_PAIRS, 48] fp32
        PF_TH_S_ptr,        # [N_PAIRS, 8] fp32
        PF_TH_D_ptr,        # [N_PAIRS, 8] fp32
        FLAT_P_ptr,         # [N_PARAMS] fp32
        FLAT_G_ptr,         # [N_PARAMS] fp32 OUTPUT
        N,
        T_ACT: tl.constexpr,
        OFF_TYPE_EMB: tl.constexpr,
        OFF_FREQS: tl.constexpr,
        OFF_RAD_W0: tl.constexpr,
        OFF_RAD_W1: tl.constexpr,
        OFF_PF_W0: tl.constexpr,
        OFF_PF_W1: tl.constexpr,
        OFF_WA1: tl.constexpr,
        OFF_WA2: tl.constexpr,
        OFF_WP2: tl.constexpr,
        BLOCK: tl.constexpr,
        REDUCE_RAD: tl.constexpr = True,
    ):
        tl.static_assert(T_ACT <= 16)
        r8 = tl.arange(0, 8)
        r16 = tl.arange(0, 16)
        r64 = tl.arange(0, 64)
        m48 = r64 < 48
        lane = tl.arange(0, BLOCK)

        # 1) Reduce PARTIAL_RAD_G [N, 1552] -> FLAT_G in vectorized exact FP64 (skipped when K13A already ran!)
        if REDUCE_RAD:
            acc_f = tl.zeros([16], dtype=tl.float64)
            for i0 in range(0, N, BLOCK):
                iv = i0 + lane
                mi = iv < N
                offs = iv.to(tl.int64)[:, None] * 1552 + r16[None, :]
                acc_f += tl.sum(tl.load(PARTIAL_RAD_G_ptr + offs, mask=mi[:, None], other=0.0).to(tl.float64), axis=0)
            tl.store(FLAT_G_ptr + OFF_FREQS + r16, acc_f.to(tl.float32))

            r32 = tl.arange(0, 32)
            m24 = r32 < 24
            for row in range(0, 16):
                acc_wg = tl.zeros([32], dtype=tl.float64)
                acc_wv = tl.zeros([32], dtype=tl.float64)
                off_g = 16 + row * 32
                off_v = 528 + row * 32
                for i0 in range(0, N, BLOCK):
                    iv = i0 + lane
                    mi = iv < N
                    m2d = mi[:, None] & m24[None, :]
                    base_i = iv.to(tl.int64)[:, None] * 1552
                    acc_wg += tl.sum(tl.load(PARTIAL_RAD_G_ptr + base_i + off_g + r32[None, :], mask=m2d, other=0.0).to(tl.float64), axis=0)
                    acc_wv += tl.sum(tl.load(PARTIAL_RAD_G_ptr + base_i + off_v + r32[None, :], mask=m2d, other=0.0).to(tl.float64), axis=0)
                tl.store(FLAT_G_ptr + OFF_RAD_W0 + row * 48 + r32, acc_wg.to(tl.float32), mask=m24)
                tl.store(FLAT_G_ptr + OFF_RAD_W0 + row * 48 + 24 + r32, acc_wv.to(tl.float32), mask=m24)

            for row in range(0, 24):
                acc_w2 = tl.zeros([8], dtype=tl.float64)
                off_w2 = 1040 + row * 16
                for i0 in range(0, N, BLOCK):
                    iv = i0 + lane
                    mi = iv < N
                    offs = iv.to(tl.int64)[:, None] * 1552 + off_w2 + r8[None, :]
                    acc_w2 += tl.sum(tl.load(PARTIAL_RAD_G_ptr + offs, mask=mi[:, None], other=0.0).to(tl.float64), axis=0)
                tl.store(FLAT_G_ptr + OFF_RAD_W1 + row * 8 + r8, acc_w2.to(tl.float32))

        # 2) Reduce PARTIAL_RO_G [N, 0..39] -> FLAT_G (wa1[16], wa2[16], wp2[8]) in vectorized exact FP64
        acc_wa1 = tl.zeros([16], dtype=tl.float64)
        acc_wa2 = tl.zeros([16], dtype=tl.float64)
        acc_wp2 = tl.zeros([8], dtype=tl.float64)
        for i0 in range(0, N, BLOCK):
            iv = i0 + lane
            mi = iv < N
            ro_base = iv.to(tl.int64)[:, None] * 48
            acc_wa1 += tl.sum(tl.load(PARTIAL_RO_G_ptr + ro_base + r16[None, :], mask=mi[:, None], other=0.0).to(tl.float64), axis=0)
            acc_wa2 += tl.sum(tl.load(PARTIAL_RO_G_ptr + ro_base + 16 + r16[None, :], mask=mi[:, None], other=0.0).to(tl.float64), axis=0)
            acc_wp2 += tl.sum(tl.load(PARTIAL_RO_G_ptr + ro_base + 32 + r8[None, :], mask=mi[:, None], other=0.0).to(tl.float64), axis=0)
        tl.store(FLAT_G_ptr + OFF_WA1 + r16, acc_wa1.to(tl.float32))
        tl.store(FLAT_G_ptr + OFF_WA2 + r16, acc_wa2.to(tl.float32))
        tl.store(FLAT_G_ptr + OFF_WP2 + r8, acc_wp2.to(tl.float32))

        # 3) Load PairFiLM weights ONCE and run 1st-order OrderedPairFiLM Backward
        w0_g = tl.load(FLAT_P_ptr + OFF_PF_W0 + r16[:, None] * 96 + r64[None, :], mask=m48[None, :], other=0.0)
        w0_v = tl.load(FLAT_P_ptr + OFF_PF_W0 + r16[:, None] * 96 + 48 + r64[None, :], mask=m48[None, :], other=0.0)
        w1_s = tl.load(FLAT_P_ptr + OFF_PF_W1 + r64[:, None] * 16 + r8[None, :], mask=m48[:, None], other=0.0)
        w1_d = tl.load(FLAT_P_ptr + OFF_PF_W1 + r64[:, None] * 16 + 8 + r8[None, :], mask=m48[:, None], other=0.0)

        acc_dWp1_g = tl.zeros([16, 64], dtype=tl.float32)
        acc_dWp1_v = tl.zeros([16, 64], dtype=tl.float32)
        acc_dWp2_s = tl.zeros([64, 8], dtype=tl.float32)
        acc_dWp2_d = tl.zeros([64, 8], dtype=tl.float32)
        dT_acc = tl.zeros([16, 8], dtype=tl.float32)

        for a in range(0, T_ACT):
            # Sum center-atom dT_center[a, 0..7] over atoms with B_ATYPE == a in exact FP64
            dT_ctr64 = tl.zeros([8], dtype=tl.float64)
            for i0 in range(0, N, BLOCK):
                atom_ids = i0 + lane
                m_atom = atom_ids < N
                t_atom = tl.load(B_ATYPE_ptr + atom_ids, mask=m_atom, other=-1)
                m_type = m_atom & (t_atom == a)
                vals = tl.load(
                    PARTIAL_RO_G_ptr + atom_ids[:, None] * 48 + 40 + r8[None, :],
                    mask=m_type[:, None],
                    other=0.0,
                ).to(tl.float64)
                dT_ctr64 += tl.sum(vals, axis=0)
            dT_ctr = dT_ctr64.to(tl.float32)
            dT_acc = tl.where(r16[:, None] == a, dT_acc + dT_ctr[None, :], dT_acc)

            for b in range(0, T_ACT):
                pid = a * T_ACT + b
                dGam64 = tl.zeros([8], dtype=tl.float64)
                dBet64 = tl.zeros([8], dtype=tl.float64)
                for i0 in range(0, N, BLOCK):
                    atom_ids = i0 + lane
                    m_atom = atom_ids < N
                    t_atom = tl.load(B_ATYPE_ptr + atom_ids, mask=m_atom, other=-1)
                    m_type = m_atom & (t_atom == a)
                    base_pf = PARTIAL_PF_G_ptr + atom_ids[:, None] * (T_ACT * 16) + b * 16
                    dGam64 += tl.sum(tl.load(base_pf + r8[None, :], mask=m_type[:, None], other=0.0).to(tl.float64), axis=0)
                    dBet64 += tl.sum(tl.load(base_pf + 8 + r8[None, :], mask=m_type[:, None], other=0.0).to(tl.float64), axis=0)
                dGam = dGam64.to(tl.float32)
                dBet = dBet64.to(tl.float32)

                z = tl.load(PF_Z_ptr + pid * 16 + r16)
                g = tl.load(PF_G_ptr + pid * 48 + r64, mask=m48, other=0.0)
                v = tl.load(PF_V_ptr + pid * 48 + r64, mask=m48, other=0.0)
                h = tl.load(PF_H_ptr + pid * 48 + r64, mask=m48, other=0.0)
                th_s = tl.load(PF_TH_S_ptr + pid * 8 + r8)
                th_d = tl.load(PF_TH_D_ptr + pid * 8 + r8)

                g_log_s = 0.1 * dGam * (1.0 - th_s * th_s)  # [8]
                g_log_d = 0.1 * dBet * (1.0 - th_d * th_d)  # [8]

                acc_dWp2_s += h[:, None] * g_log_s[None, :]
                acc_dWp2_d += h[:, None] * g_log_d[None, :]

                gh = tl.sum(w1_s * g_log_s[None, :], axis=1) + tl.sum(w1_d * g_log_d[None, :], axis=1)  # [64]
                sig = tl.sigmoid(g)
                silu_g = tl.where(m48, g * sig, 0.0)
                silu1_g = tl.where(m48, sig * (1.0 + g * (1.0 - sig)), 0.0)
                gg = gh * v * silu1_g
                gv = gh * silu_g

                acc_dWp1_g += z[:, None] * gg[None, :]
                acc_dWp1_v += z[:, None] * gv[None, :]

                gz = tl.sum(w0_g * gg[None, :], axis=1) + tl.sum(w0_v * gv[None, :], axis=1)  # [16]
                gz_a = tl.sum(tl.where(r16[:, None] == r8[None, :], gz[:, None], 0.0), axis=0)
                gz_b = tl.sum(tl.where(r16[:, None] == (8 + r8[None, :]), gz[:, None], 0.0), axis=0)

                dT_acc = tl.where(r16[:, None] == a, dT_acc + (dBet + gz_a)[None, :], dT_acc)
                dT_acc = tl.where(r16[:, None] == b, dT_acc + (dBet + gz_b)[None, :], dT_acc)

        # Store pf_w0 [16, 96] and pf_w1 [48, 16]
        tl.store(FLAT_G_ptr + OFF_PF_W0 + r16[:, None] * 96 + r64[None, :], acc_dWp1_g, mask=m48[None, :])
        tl.store(FLAT_G_ptr + OFF_PF_W0 + r16[:, None] * 96 + 48 + r64[None, :], acc_dWp1_v, mask=m48[None, :])
        tl.store(FLAT_G_ptr + OFF_PF_W1 + r64[:, None] * 16 + r8[None, :], acc_dWp2_s, mask=m48[:, None])
        tl.store(FLAT_G_ptr + OFF_PF_W1 + r64[:, None] * 16 + 8 + r8[None, :], acc_dWp2_d, mask=m48[:, None])

        # Scatter active rows of dT_acc into FLAT_G[OFF_TYPE_EMB + TYPE_IDS[t]*8 + 0..7]
        for t in range(0, T_ACT):
            gt = tl.load(TYPE_IDS_ptr + t)
            row_t = tl.sum(tl.where(r16[:, None] == t, dT_acc, 0.0), axis=0)
            tl.store(FLAT_G_ptr + OFF_TYPE_EMB + gt * 8 + r8, row_t)

    # ==========================================================================
    # Phase C Fused Kernels (15 -> 8 kernels/step, zero duplicated math!)
    # ==========================================================================

    @triton.jit
    def _train_fused_readout_fitting_fwd_bwd1_kernel(
        M_BUF_ptr,
        B_DIV0_ptr,
        B_DIVP_ptr,
        B_ATYPE_ptr,
        B_AMASK_ptr,
        WA1_ptr,
        WA2_ptr,
        WP2_ptr,
        T_ACT_ptr,
        MEAN_ptr,
        INVSTD_ptr,
        W0_ptr,
        B0_ptr,
        W1_ptr,
        B1_ptr,
        W2_ptr,
        B2_ptr,
        W3_ptr,
        B3_ptr,
        OUT_BIAS_ptr,
        DESC_ptr,
        ATOM_E_ptr,
        G_DESC1_ptr,
        Z0_ptr,
        Z1_ptr,
        Z2_ptr,
        G_RED1_ptr,
        N,
        BM: tl.constexpr,
    ):
        """Phase C F345: Fuses ReadoutFwd (K3) + FittingFwdBwd1 (K4) + ReadoutBwd1 (K5)."""
        _train_readout_fwd_kernel(
            M_BUF_ptr, B_DIV0_ptr, B_DIVP_ptr, B_ATYPE_ptr,
            WA1_ptr, WA2_ptr, WP2_ptr, T_ACT_ptr, MEAN_ptr, INVSTD_ptr,
            DESC_ptr, N, BLOCK=BM,
        )
        tl.debug_barrier()
        _train_fitting_fwd_bwd1_kernel(
            DESC_ptr, B_ATYPE_ptr, B_AMASK_ptr,
            W0_ptr, B0_ptr, W1_ptr, B1_ptr, W2_ptr, B2_ptr, W3_ptr, B3_ptr,
            OUT_BIAS_ptr, ATOM_E_ptr, G_DESC1_ptr, Z0_ptr, Z1_ptr, Z2_ptr,
            N, BM=BM, SAVE_CACHE=True,
        )
        tl.debug_barrier()
        _train_readout_bwd1_kernel(
            M_BUF_ptr, B_DIV0_ptr, B_DIVP_ptr, B_AMASK_ptr, G_DESC1_ptr,
            WA1_ptr, WA2_ptr, WP2_ptr, INVSTD_ptr, G_RED1_ptr, N, BLOCK=BM,
        )

    @triton.jit
    def _train_fused_edge_bwd1_loss_kernel(
        BATCH_FIDS_ptr,
        B_ATYPE_ptr,
        B_AMASK_ptr,
        ROW_PTR_ptr,
        SRC_ptr,
        PID_ptr,
        R_ptr,
        INV_R_ptr,
        U_ptr,
        ENV_ptr,
        DENV_ptr,
        FREQS_ptr,
        W1_G_ptr,
        W1_V_ptr,
        W2_ptr,
        GAMMA_ptr,
        BETA_ptr,
        G_RED1_ptr,
        ATOM_E_ptr,
        ENERGY_LBL_ptr,
        FORCE_LBL_ptr,
        NAT_TRUE_ptr,
        STEP_IDX_ptr,
        PREF_E_SCHED_ptr,
        PREF_F_SCHED_ptr,
        F_PRED_ptr,
        GE_ptr,
        GF_ptr,
        N,
        NAT,
        E_MAX,
        MAX_STEP,
        B: tl.constexpr,
        T_ACT: tl.constexpr,
        IS_MERGED: tl.constexpr,
        LOAD_SCHED: tl.constexpr,
        SAVE_FPRED: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Phase C F67: Fuses EdgeBwd1 (K6) + EnergyLoss gE (CTAs < B) + ForceLoss gF (all CTAs)."""
        idx = tl.program_id(0)
        if idx >= N:
            return

        b_f64 = tl.full((), float(B), dtype=tl.float64)
        nat_i64 = tl.full((), 0, dtype=tl.int64) + NAT

        # 1) CTAs 0..B-1 reduce ATOM_E -> GE[idx] in exact FP64 (zero race, single writer per frame)
        if idx < B:
            if LOAD_SCHED:
                s_e = tl.minimum(tl.maximum(tl.load(STEP_IDX_ptr), 0), MAX_STEP)
                pe = tl.load(PREF_E_SCHED_ptr + s_e).to(tl.float64)
            else:
                pe = tl.load(PREF_E_SCHED_ptr + 0).to(tl.float64)
            fid_e = tl.load(BATCH_FIDS_ptr + idx)
            if IS_MERGED:
                nat_fe = tl.load(NAT_TRUE_ptr + fid_e).to(tl.float64)
            else:
                nat_fe = tl.full((), 0.0, dtype=tl.float64) + NAT
            lane_e = tl.arange(0, 64)
            e_acc = tl.full((), 0.0, dtype=tl.float64)
            for a0_e in range(0, NAT, 64):
                a_e = a0_e + lane_e
                ma_e = a_e < NAT
                e_val = tl.load(ATOM_E_ptr + idx * NAT + a_e, mask=ma_e, other=0.0).to(tl.float64)
                e_acc += tl.sum(e_val, axis=0)
            e_lbl = tl.load(ENERGY_LBL_ptr + fid_e).to(tl.float64)
            gE_val = ((2.0 * pe) / (b_f64 * nat_fe)) * (e_acc - e_lbl)
            tl.store(GE_ptr + idx, gE_val.to(tl.float32))

        # 2) All CTAs 0..N-1 compute exact dual-direction force -> optional F_PRED -> GF in FP64
        b = idx // NAT
        a = idx - b * NAT
        fid = tl.load(BATCH_FIDS_ptr + b)
        ti = tl.load(B_ATYPE_ptr + idx)
        amask_i = tl.load(B_AMASK_ptr + idx)
        fx_acc, fy_acc, fz_acc = _dev_edge_bwd1_force(
            idx, b, a, fid, ti,
            B_ATYPE_ptr, ROW_PTR_ptr, SRC_ptr, PID_ptr,
            R_ptr, INV_R_ptr, U_ptr, ENV_ptr, DENV_ptr,
            FREQS_ptr, W1_G_ptr, W1_V_ptr, W2_ptr, GAMMA_ptr, BETA_ptr,
            G_RED1_ptr, F_PRED_ptr, NAT, E_MAX,
            B=B, T_ACT=T_ACT, BN=BN, USE_EDGE_CACHE=False,
        )
        fp_x = fx_acc * amask_i
        fp_y = fy_acc * amask_i
        fp_z = fz_acc * amask_i
        if SAVE_FPRED:
            tl.store(F_PRED_ptr + idx * 3 + 0, fp_x)
            tl.store(F_PRED_ptr + idx * 3 + 1, fp_y)
            tl.store(F_PRED_ptr + idx * 3 + 2, fp_z)

        if LOAD_SCHED:
            s_f = tl.minimum(tl.maximum(tl.load(STEP_IDX_ptr), 0), MAX_STEP)
            pf = tl.load(PREF_F_SCHED_ptr + s_f).to(tl.float64)
        else:
            pf = tl.load(PREF_F_SCHED_ptr + 0).to(tl.float64)
        if IS_MERGED:
            nat_ff = tl.load(NAT_TRUE_ptr + fid).to(tl.float64)
        else:
            nat_ff = tl.full((), 0.0, dtype=tl.float64) + NAT
        f_coef = (2.0 * pf) / (3.0 * b_f64 * nat_ff)
        amask_f64 = amask_i.to(tl.float64)
        l_base = (fid.to(tl.int64) * nat_i64 + a.to(tl.int64)) * 3
        fl_x = tl.load(FORCE_LBL_ptr + l_base + 0).to(tl.float64)
        fl_y = tl.load(FORCE_LBL_ptr + l_base + 1).to(tl.float64)
        fl_z = tl.load(FORCE_LBL_ptr + l_base + 2).to(tl.float64)
        tl.store(GF_ptr + idx * 3 + 0, (f_coef * (fp_x.to(tl.float64) - fl_x) * amask_f64).to(tl.float32))
        tl.store(GF_ptr + idx * 3 + 1, (f_coef * (fp_y.to(tl.float64) - fl_y) * amask_f64).to(tl.float32))
        tl.store(GF_ptr + idx * 3 + 2, (f_coef * (fp_z.to(tl.float64) - fl_z) * amask_f64).to(tl.float32))

    @triton.jit
    def _train_fused_readout_fitting_bwd2_kernel(
        M_BUF_ptr,
        DOT_M_ptr,
        B_DIV0_ptr,
        B_DIVP_ptr,
        DOT_DIV_ptr,
        B_AMASK_ptr,
        GE_ptr,
        Z0_ptr,
        Z1_ptr,
        Z2_ptr,
        G_DESC1_ptr,
        G_RED1_ptr,
        WA1_ptr,
        WA2_ptr,
        WP2_ptr,
        INVSTD_ptr,
        W0_ptr,
        W1_ptr,
        W2_ptr,
        W3_ptr,
        DOT_DESC_ptr,
        TG_DESC_ptr,
        H0_ptr,
        H1_ptr,
        H2_ptr,
        DH0_ptr,
        DH1_ptr,
        DH2_ptr,
        GZ0_ptr,
        GZ1_ptr,
        GZ2_ptr,
        TGZ0_ptr,
        TGZ1_ptr,
        TGZ2_ptr,
        TG_RED_ptr,
        PARTIAL_RO_G_ptr,
        N,
        NAT,
        BM: tl.constexpr,
    ):
        """Phase C F91011: Fuses ReadoutJVP (K9) + FittingBwd2Atoms (K10a) + ReadoutBwd2 (K11)."""
        _train_readout_jvp_kernel(
            M_BUF_ptr, DOT_M_ptr, DOT_DIV_ptr,
            WA1_ptr, WA2_ptr, WP2_ptr, INVSTD_ptr, DOT_DESC_ptr, N, BLOCK=BM,
        )
        tl.debug_barrier()
        _train_fitting_bwd2_atoms_kernel(
            DOT_DESC_ptr, Z0_ptr, Z1_ptr, Z2_ptr, B_AMASK_ptr, GE_ptr,
            W0_ptr, W1_ptr, W2_ptr, W3_ptr, TG_DESC_ptr,
            H0_ptr, H1_ptr, H2_ptr, DH0_ptr, DH1_ptr, DH2_ptr,
            GZ0_ptr, GZ1_ptr, GZ2_ptr, TGZ0_ptr, TGZ1_ptr, TGZ2_ptr,
            N, NAT, BM=BM,
        )
        tl.debug_barrier()
        _train_readout_bwd2_kernel(
            M_BUF_ptr, DOT_M_ptr, B_DIV0_ptr, B_DIVP_ptr, DOT_DIV_ptr,
            B_AMASK_ptr, G_DESC1_ptr, TG_DESC_ptr, G_RED1_ptr,
            WA1_ptr, WA2_ptr, WP2_ptr, INVSTD_ptr,
            TG_RED_ptr, PARTIAL_RO_G_ptr, N, BLOCK=BM,
        )

    @triton.jit
    def _train_fused_reduce_adam_prep_kernel(
        PARTIAL_RAD_G_ptr,
        PARTIAL_RO_G_ptr,
        PARTIAL_PF_G_ptr,
        B_ATYPE_ptr,
        TYPE_IDS_ptr,
        PF_Z_ptr,
        PF_G_ptr,
        PF_V_ptr,
        PF_H_ptr,
        PF_TH_S_ptr,
        PF_TH_D_ptr,
        FLAT_P_ptr,
        FLAT_G_ptr,
        FLAT_M_ptr,
        FLAT_V_ptr,
        STEP_IDX_ptr,
        LR_SCHED_ptr,
        STEP_SIZE_SCHED_ptr,
        INV_SQRT_BC2_ptr,
        NONFINITE_FLAG_ptr,
        DUMMY_I32_ptr,
        T_ACT_ptr,
        W1_G_ptr,
        W1_V_ptr,
        W2_ptr,
        FIT_W0_ptr,
        FIT_B0_ptr,
        FIT_W1_ptr,
        FIT_B1_ptr,
        FIT_W2_ptr,
        FIT_B2_ptr,
        FIT_W3_ptr,
        FIT_B3_ptr,
        GAMMA_ptr,
        BETA_ptr,
        N,
        MAX_STEP,
        T_ACT: tl.constexpr,
        OFF_TYPE_EMB: tl.constexpr,
        OFF_FREQS: tl.constexpr,
        OFF_RAD_W0: tl.constexpr,
        OFF_RAD_W1: tl.constexpr,
        OFF_PF_W0: tl.constexpr,
        OFF_PF_W1: tl.constexpr,
        OFF_WA1: tl.constexpr,
        OFF_WA2: tl.constexpr,
        OFF_WP2: tl.constexpr,
        OFF_FIT_W0: tl.constexpr,
        OFF_FIT_B0: tl.constexpr,
        OFF_FIT_W1: tl.constexpr,
        OFF_FIT_B1: tl.constexpr,
        OFF_FIT_W2: tl.constexpr,
        OFF_FIT_B2: tl.constexpr,
        OFF_FIT_W3: tl.constexpr,
        OFF_FIT_B3: tl.constexpr,
        MAX_NORM: tl.constexpr,
        N_PARAMS: tl.constexpr,
        BETA1: tl.constexpr,
        BETA2: tl.constexpr,
        EPS: tl.constexpr,
        WEIGHT_DECAY: tl.constexpr,
        DECOUPLED_WD: tl.constexpr,
        RUN_ADAM: tl.constexpr,
        PREP_NEXT: tl.constexpr,
        PACK_FIT: tl.constexpr,
        REDUCE_BLOCK: tl.constexpr,
        ADAM_BLOCK: tl.constexpr,
        REDUCE_RAD: tl.constexpr = True,
    ):
        """Phase C F1314: Fuses ReducePartials+PairFiLMBwd (K13) + FusedAdam (K14) + PrepNext (K1)."""
        _reduce_partials_and_pair_film_bwd_kernel(
            PARTIAL_RAD_G_ptr, PARTIAL_RO_G_ptr, PARTIAL_PF_G_ptr,
            B_ATYPE_ptr, TYPE_IDS_ptr,
            PF_Z_ptr, PF_G_ptr, PF_V_ptr, PF_H_ptr, PF_TH_S_ptr, PF_TH_D_ptr,
            FLAT_P_ptr, FLAT_G_ptr,
            N, T_ACT=T_ACT,
            OFF_TYPE_EMB=OFF_TYPE_EMB, OFF_FREQS=OFF_FREQS,
            OFF_RAD_W0=OFF_RAD_W0, OFF_RAD_W1=OFF_RAD_W1,
            OFF_PF_W0=OFF_PF_W0, OFF_PF_W1=OFF_PF_W1,
            OFF_WA1=OFF_WA1, OFF_WA2=OFF_WA2, OFF_WP2=OFF_WP2,
            BLOCK=REDUCE_BLOCK, REDUCE_RAD=REDUCE_RAD,
        )
        if RUN_ADAM:
            tl.debug_barrier()
            _dev_fused_adam_body(
                FLAT_P_ptr, FLAT_G_ptr, FLAT_M_ptr, FLAT_V_ptr, STEP_IDX_ptr,
                LR_SCHED_ptr, STEP_SIZE_SCHED_ptr, INV_SQRT_BC2_ptr, NONFINITE_FLAG_ptr,
                MAX_STEP,
                MAX_NORM=MAX_NORM, N_PARAMS=N_PARAMS, BETA1=BETA1, BETA2=BETA2, EPS=EPS,
                WEIGHT_DECAY=WEIGHT_DECAY, DECOUPLED_WD=DECOUPLED_WD,
                ZERO_GRAD=True, INC_STEP=True, BLOCK=ADAM_BLOCK,
            )
            if PREP_NEXT:
                tl.debug_barrier()
                _prep_weights_and_pair_film_fwd_kernel(
                    FLAT_P_ptr, TYPE_IDS_ptr, STEP_IDX_ptr, DUMMY_I32_ptr, DUMMY_I32_ptr,
                    T_ACT_ptr, W1_G_ptr, W1_V_ptr, W2_ptr,
                    FIT_W0_ptr, FIT_B0_ptr, FIT_W1_ptr, FIT_B1_ptr,
                    FIT_W2_ptr, FIT_B2_ptr, FIT_W3_ptr, FIT_B3_ptr,
                    GAMMA_ptr, BETA_ptr,
                    PF_Z_ptr, PF_G_ptr, PF_V_ptr, PF_H_ptr, PF_TH_S_ptr, PF_TH_D_ptr,
                    MAX_STEP, B=1, T_ACT=T_ACT, LOAD_SCHED=False, PACK_FIT=PACK_FIT,
                    OFF_TYPE_EMB=OFF_TYPE_EMB,
                    OFF_RAD_W0=OFF_RAD_W0, OFF_RAD_W1=OFF_RAD_W1,
                    OFF_PF_W0=OFF_PF_W0, OFF_PF_W1=OFF_PF_W1,
                    OFF_FIT_W0=OFF_FIT_W0, OFF_FIT_B0=OFF_FIT_B0,
                    OFF_FIT_W1=OFF_FIT_W1, OFF_FIT_B1=OFF_FIT_B1,
                    OFF_FIT_W2=OFF_FIT_W2, OFF_FIT_B2=OFF_FIT_B2,
                    OFF_FIT_W3=OFF_FIT_W3, OFF_FIT_B3=OFF_FIT_B3,
                )

    # ==========================================================================
    # Phase B-Lean Zero-Dot Elementwise FittingNet Helpers (0.2s compile, 0 OOM!)
    # ==========================================================================

    @triton.jit
    def _train_silu_fwd_kernel(
        Z_ptr,       # [N, 96] fp32
        H_PREV_ptr,  # [N, 96] fp32 (read when HAS_RES=True)
        B_AMASK_ptr, # [N] fp32
        H_ptr,       # [N, 96] fp32 OUTPUT
        S1_ptr,      # [N, 96] fp32 OUTPUT (silu'(z))
        S2_ptr,      # [N, 96] fp32 OUTPUT (silu''(z), written if SAVE_S2=True)
        N,
        HAS_RES: tl.constexpr,
        SAVE_S2: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        total = N * 96
        m = idx < total
        row = idx // 96
        z = tl.load(Z_ptr + idx, mask=m, other=0.0)
        amask = tl.load(B_AMASK_ptr + row, mask=m, other=0.0)
        s = tl.sigmoid(z)
        s1 = s * (1.0 + z * (1.0 - s))
        h = (z * s) * amask
        if HAS_RES:
            h = h + tl.load(H_PREV_ptr + idx, mask=m, other=0.0)
        tl.store(H_ptr + idx, h, mask=m)
        tl.store(S1_ptr + idx, s1, mask=m)
        if SAVE_S2:
            s2 = s * (1.0 - s) * (2.0 + z * (1.0 - 2.0 * s))
            tl.store(S2_ptr + idx, s2, mask=m)

    @triton.jit
    def _train_fitting_top_bwd1_kernel(
        Y_RAW_ptr,    # [N] fp32
        B3_ptr,       # [1] fp32
        B_ATYPE_ptr,  # [N] int32
        B_AMASK_ptr,  # [N] fp32
        OUT_BIAS_ptr, # [T_ACT] fp64
        W3_ptr,       # [96] fp32
        S2_1_ptr,     # [N, 96] fp32
        ATOM_E_ptr,   # [N] fp64 OUTPUT
        GH2_ptr,      # [N, 96] fp32 OUTPUT
        GZ2_ptr,      # [N, 96] fp32 OUTPUT
        N,
        BM: tl.constexpr,
    ):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        m_row = rows < N
        c128 = tl.arange(0, 128)
        m96 = c128 < 96
        b3 = tl.load(B3_ptr)
        y = tl.load(Y_RAW_ptr + rows, mask=m_row, other=0.0) + b3
        ti = tl.load(B_ATYPE_ptr + rows, mask=m_row, other=0)
        amask = tl.load(B_AMASK_ptr + rows, mask=m_row, other=0.0)
        ob = tl.load(OUT_BIAS_ptr + ti, mask=m_row & (amask > 0.0), other=0.0)
        tl.store(ATOM_E_ptr + rows, (y.to(tl.float64) + ob) * amask.to(tl.float64), mask=m_row)

        w3 = tl.load(W3_ptr + c128, mask=m96, other=0.0)
        m_rc = m_row[:, None] & m96[None, :]
        s2_1 = tl.load(S2_1_ptr + rows[:, None] * 96 + c128[None, :], mask=m_rc, other=0.0)
        gh2 = w3[None, :] * amask[:, None]
        gz2 = gh2 * s2_1
        tl.store(GH2_ptr + rows[:, None] * 96 + c128[None, :], gh2, mask=m_rc)
        tl.store(GZ2_ptr + rows[:, None] * 96 + c128[None, :], gz2, mask=m_rc)

    @triton.jit
    def _train_jvp_res_kernel(
        S1_ptr,      # [N, 96] fp32
        DZ_ptr,      # [N, 96] fp32
        DH_PREV_ptr, # [N, 96] fp32
        DH_ptr,      # [N, 96] fp32 OUTPUT
        TOTAL,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < TOTAL
        s1 = tl.load(S1_ptr + idx, mask=m, other=0.0)
        dz = tl.load(DZ_ptr + idx, mask=m, other=0.0)
        dp = tl.load(DH_PREV_ptr + idx, mask=m, other=0.0)
        tl.store(DH_ptr + idx, s1 * dz + dp, mask=m)

    @triton.jit
    def _train_fitting_tgz2_kernel(
        B_AMASK_ptr, # [N] fp32
        GE_ptr,      # [B] fp32
        W3_ptr,      # [96] fp32
        GH2_ptr,     # [N, 96] fp32
        S2_1_ptr,    # [N, 96] fp32
        S2_2_ptr,    # [N, 96] fp32
        DZ2_ptr,     # [N, 96] fp32
        TGH2_ptr,    # [N, 96] fp32 OUTPUT
        TGZ2_ptr,    # [N, 96] fp32 OUTPUT
        N,
        NAT,
        BM: tl.constexpr,
    ):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        m_row = rows < N
        c128 = tl.arange(0, 128)
        m96 = c128 < 96
        m_rc = m_row[:, None] & m96[None, :]
        amask = tl.load(B_AMASK_ptr + rows, mask=m_row, other=0.0)
        gE_i = tl.load(GE_ptr + (rows // NAT), mask=m_row, other=0.0) * amask
        w3 = tl.load(W3_ptr + c128, mask=m96, other=0.0)
        tgh2 = w3[None, :] * gE_i[:, None]
        gh2 = tl.load(GH2_ptr + rows[:, None] * 96 + c128[None, :], mask=m_rc, other=0.0)
        s2_1 = tl.load(S2_1_ptr + rows[:, None] * 96 + c128[None, :], mask=m_rc, other=0.0)
        s2_2 = tl.load(S2_2_ptr + rows[:, None] * 96 + c128[None, :], mask=m_rc, other=0.0)
        dz2 = tl.load(DZ2_ptr + rows[:, None] * 96 + c128[None, :], mask=m_rc, other=0.0)
        tgz2 = tgh2 * s2_1 + gh2 * s2_2 * dz2
        tl.store(TGH2_ptr + rows[:, None] * 96 + c128[None, :], tgh2, mask=m_rc)
        tl.store(TGZ2_ptr + rows[:, None] * 96 + c128[None, :], tgz2, mask=m_rc)

    @triton.jit
    def _train_fitting_tgz_kernel(
        TGH_ptr, # [N, 96] fp32
        GH_ptr,  # [N, 96] fp32
        S1_ptr,  # [N, 96] fp32
        S2_ptr,  # [N, 96] fp32
        DZ_ptr,  # [N, 96] fp32
        TGZ_ptr, # [N, 96] fp32 OUTPUT
        TOTAL,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < TOTAL
        tgh = tl.load(TGH_ptr + idx, mask=m, other=0.0)
        gh = tl.load(GH_ptr + idx, mask=m, other=0.0)
        s1 = tl.load(S1_ptr + idx, mask=m, other=0.0)
        s2 = tl.load(S2_ptr + idx, mask=m, other=0.0)
        dz = tl.load(DZ_ptr + idx, mask=m, other=0.0)
        tl.store(TGZ_ptr + idx, tgh * s1 + gh * s2 * dz, mask=m)

    @triton.jit
    def _train_fitting_bgrad_kernel(
        H2_ptr,      # [N, 96] fp32
        DH2_ptr,     # [N, 96] fp32
        TGZ0_ptr,    # [N, 96] fp32
        TGZ1_ptr,    # [N, 96] fp32
        TGZ2_ptr,    # [N, 96] fp32
        B_AMASK_ptr, # [N] fp32
        GE_ptr,      # [B] fp32
        FLAT_G_ptr,  # [N_PARAMS] fp32 OUTPUT
        N,
        NAT,
        OFF_FIT_B0: tl.constexpr,
        OFF_FIT_B1: tl.constexpr,
        OFF_FIT_B2: tl.constexpr,
        OFF_FIT_W3: tl.constexpr,
        OFF_FIT_B3: tl.constexpr,
    ):
        """1-CTA zero-dot reduction for FittingNet dW3[96], db0[96], db1[96], db2[96], db3[1]."""
        c128 = tl.arange(0, 128)
        m96 = c128 < 96
        acc_w3 = tl.zeros([128], dtype=tl.float32)
        acc_b0 = tl.zeros([128], dtype=tl.float32)
        acc_b1 = tl.zeros([128], dtype=tl.float32)
        acc_b2 = tl.zeros([128], dtype=tl.float32)
        acc_b3 = tl.full((), 0.0, dtype=tl.float32)

        for k0 in range(0, N, 32):
            k = k0 + tl.arange(0, 32)
            mk = k < N
            amask = tl.load(B_AMASK_ptr + k, mask=mk, other=0.0)
            gE_k = tl.load(GE_ptr + (k // NAT), mask=mk, other=0.0) * amask
            acc_b3 += tl.sum(gE_k, axis=0)

            m_kc = mk[:, None] & m96[None, :]
            h2_k = tl.load(H2_ptr + k[:, None] * 96 + c128[None, :], mask=m_kc, other=0.0)
            dh2_k = tl.load(DH2_ptr + k[:, None] * 96 + c128[None, :], mask=m_kc, other=0.0)
            acc_w3 += tl.sum(gE_k[:, None] * h2_k + dh2_k, axis=0)

            acc_b0 += tl.sum(tl.load(TGZ0_ptr + k[:, None] * 96 + c128[None, :], mask=m_kc, other=0.0), axis=0)
            acc_b1 += tl.sum(tl.load(TGZ1_ptr + k[:, None] * 96 + c128[None, :], mask=m_kc, other=0.0), axis=0)
            acc_b2 += tl.sum(tl.load(TGZ2_ptr + k[:, None] * 96 + c128[None, :], mask=m_kc, other=0.0), axis=0)

        tl.store(FLAT_G_ptr + OFF_FIT_W3 + c128, acc_w3, mask=m96)
        tl.store(FLAT_G_ptr + OFF_FIT_B0 + c128, acc_b0, mask=m96)
        tl.store(FLAT_G_ptr + OFF_FIT_B1 + c128, acc_b1, mask=m96)
        tl.store(FLAT_G_ptr + OFF_FIT_B2 + c128, acc_b2, mask=m96)
        tl.store(FLAT_G_ptr + OFF_FIT_B3, acc_b3)

    # ==========================================================================
    # Phase B-Lean Split ReadoutBwd2 (K11a/b/c/d) + Split EdgeBwd2 (K12a + muBLAS)
    # Eliminates giant basic-block LLVM register-allocator compile hangs on MUSA 3.6!
    # ==========================================================================

    @triton.jit
    def _train_readout_bwd2_probe_kernel(
        M_BUF_ptr,       # [N, 40] fp32
        DOT_M_ptr,       # [N, 40] fp32
        B_AMASK_ptr,     # [N] fp32
        G_DESC1_ptr,     # [N, 70] fp32
        TG_DESC_ptr,     # [N, 70] fp32
        WA1_ptr,         # [4, 4] fp32
        WA2_ptr,         # [4, 4] fp32
        WP2_ptr,         # [4, 2] fp32
        INVSTD_ptr,      # [70] fp32
        RO_PQ_ptr,       # [N, 20] fp32 OUTPUT (k*10 + 0..4: p/q, +5..9: dp/dq)
        RO_GPQ_ptr,      # [N, 20] fp32 OUTPUT (k*10 + 0..4: gp/gq, +5..9: tgp/tgq)
        RO_GV_PART_ptr,  # [N, 48] fp32 OUTPUT (k*24 + 0..11: gv_p, +12..23: tgv_p)
        N,
        BLOCK: tl.constexpr,
    ):
        """K11a: 2D-grid (cdiv(N,32), 2) per-probe STF/B112/Quartic 2nd-order backward (<80 live vars)."""
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        k = tl.program_id(1)
        m = idx < N
        mb = M_BUF_ptr + idx * 40
        dmb = DOT_M_ptr + idx * 40
        gb1 = G_DESC1_ptr + idx * 70
        tgb = TG_DESC_ptr + idx * 70
        pq_o = RO_PQ_ptr + idx * 20 + k * 10
        gpq_o = RO_GPQ_ptr + idx * 20 + k * 10
        gvp_o = RO_GV_PART_ptr + idx * 48 + k * 24

        amask = tl.load(B_AMASK_ptr + idx, mask=m, other=0.0)

        # 1) Probe k (p if k==0 else q) and tangent dp/dq -> store to RO_PQ
        a2_00 = tl.load(WA2_ptr + 0) + 1.0; a2_01 = tl.load(WA2_ptr + 1); a2_02 = tl.load(WA2_ptr + 2); a2_03 = tl.load(WA2_ptr + 3)
        a2_10 = tl.load(WA2_ptr + 4); a2_11 = tl.load(WA2_ptr + 5) + 1.0; a2_12 = tl.load(WA2_ptr + 6); a2_13 = tl.load(WA2_ptr + 7)
        a2_20 = tl.load(WA2_ptr + 8); a2_21 = tl.load(WA2_ptr + 9); a2_22 = tl.load(WA2_ptr + 10) + 1.0; a2_23 = tl.load(WA2_ptr + 11)
        a2_30 = tl.load(WA2_ptr + 12); a2_31 = tl.load(WA2_ptr + 13); a2_32 = tl.load(WA2_ptr + 14); a2_33 = tl.load(WA2_ptr + 15) + 1.0
        wp0 = tl.load(WP2_ptr + 0 + k); wp1 = tl.load(WP2_ptr + 2 + k)
        wp2 = tl.load(WP2_ptr + 4 + k); wp3 = tl.load(WP2_ptr + 6 + k)
        ap0 = a2_00*wp0 + a2_01*wp1 + a2_02*wp2 + a2_03*wp3
        ap1 = a2_10*wp0 + a2_11*wp1 + a2_12*wp2 + a2_13*wp3
        ap2 = a2_20*wp0 + a2_21*wp1 + a2_22*wp2 + a2_23*wp3
        ap3 = a2_30*wp0 + a2_31*wp1 + a2_32*wp2 + a2_33*wp3

        r0 = tl.load(mb+20,mask=m,other=0.0); r1 = tl.load(mb+21,mask=m,other=0.0); r2 = tl.load(mb+22,mask=m,other=0.0); r3 = tl.load(mb+23,mask=m,other=0.0)
        p0 = r0*ap0+r1*ap1+r2*ap2+r3*ap3; tl.store(pq_o+0, p0, mask=m)
        r0 = tl.load(mb+24,mask=m,other=0.0); r1 = tl.load(mb+25,mask=m,other=0.0); r2 = tl.load(mb+26,mask=m,other=0.0); r3 = tl.load(mb+27,mask=m,other=0.0)
        p1 = r0*ap0+r1*ap1+r2*ap2+r3*ap3; tl.store(pq_o+1, p1, mask=m)
        r0 = tl.load(mb+28,mask=m,other=0.0); r1 = tl.load(mb+29,mask=m,other=0.0); r2 = tl.load(mb+30,mask=m,other=0.0); r3 = tl.load(mb+31,mask=m,other=0.0)
        p2 = r0*ap0+r1*ap1+r2*ap2+r3*ap3; tl.store(pq_o+2, p2, mask=m)
        r0 = tl.load(mb+32,mask=m,other=0.0); r1 = tl.load(mb+33,mask=m,other=0.0); r2 = tl.load(mb+34,mask=m,other=0.0); r3 = tl.load(mb+35,mask=m,other=0.0)
        p3 = r0*ap0+r1*ap1+r2*ap2+r3*ap3; tl.store(pq_o+3, p3, mask=m)
        r0 = tl.load(mb+36,mask=m,other=0.0); r1 = tl.load(mb+37,mask=m,other=0.0); r2 = tl.load(mb+38,mask=m,other=0.0); r3 = tl.load(mb+39,mask=m,other=0.0)
        p4 = r0*ap0+r1*ap1+r2*ap2+r3*ap3; tl.store(pq_o+4, p4, mask=m)

        r0 = tl.load(dmb+20,mask=m,other=0.0); r1 = tl.load(dmb+21,mask=m,other=0.0); r2 = tl.load(dmb+22,mask=m,other=0.0); r3 = tl.load(dmb+23,mask=m,other=0.0)
        dp0 = r0*ap0+r1*ap1+r2*ap2+r3*ap3; tl.store(pq_o+5, dp0, mask=m)
        r0 = tl.load(dmb+24,mask=m,other=0.0); r1 = tl.load(dmb+25,mask=m,other=0.0); r2 = tl.load(dmb+26,mask=m,other=0.0); r3 = tl.load(dmb+27,mask=m,other=0.0)
        dp1 = r0*ap0+r1*ap1+r2*ap2+r3*ap3; tl.store(pq_o+6, dp1, mask=m)
        r0 = tl.load(dmb+28,mask=m,other=0.0); r1 = tl.load(dmb+29,mask=m,other=0.0); r2 = tl.load(dmb+30,mask=m,other=0.0); r3 = tl.load(dmb+31,mask=m,other=0.0)
        dp2 = r0*ap0+r1*ap1+r2*ap2+r3*ap3; tl.store(pq_o+7, dp2, mask=m)
        r0 = tl.load(dmb+32,mask=m,other=0.0); r1 = tl.load(dmb+33,mask=m,other=0.0); r2 = tl.load(dmb+34,mask=m,other=0.0); r3 = tl.load(dmb+35,mask=m,other=0.0)
        dp3 = r0*ap0+r1*ap1+r2*ap2+r3*ap3; tl.store(pq_o+8, dp3, mask=m)
        r0 = tl.load(dmb+36,mask=m,other=0.0); r1 = tl.load(dmb+37,mask=m,other=0.0); r2 = tl.load(dmb+38,mask=m,other=0.0); r3 = tl.load(dmb+39,mask=m,other=0.0)
        dp4 = r0*ap0+r1*ap1+r2*ap2+r3*ap3; tl.store(pq_o+9, dp4, mask=m)

        inv_s2 = 0.7071067811865475; inv_s6 = 0.4082482904638631
        Q_xy = p0*inv_s2; Q_yz = p1*inv_s2; Q_xz = p3*inv_s2
        Q_xx = -p2*inv_s6 + p4*inv_s2; Q_yy = -p2*inv_s6 - p4*inv_s2; Q_zz = 2.0*p2*inv_s6
        dQ_xy = dp0*inv_s2; dQ_yz = dp1*inv_s2; dQ_xz = dp3*inv_s2
        dQ_xx = -dp2*inv_s6 + dp4*inv_s2; dQ_yy = -dp2*inv_s6 - dp4*inv_s2; dQ_zz = 2.0*dp2*inv_s6

        # 2) l=1 V, dV
        a1_00 = tl.load(WA1_ptr + 0) + 1.0; a1_01 = tl.load(WA1_ptr + 1); a1_02 = tl.load(WA1_ptr + 2); a1_03 = tl.load(WA1_ptr + 3)
        a1_10 = tl.load(WA1_ptr + 4); a1_11 = tl.load(WA1_ptr + 5) + 1.0; a1_12 = tl.load(WA1_ptr + 6); a1_13 = tl.load(WA1_ptr + 7)
        a1_20 = tl.load(WA1_ptr + 8); a1_21 = tl.load(WA1_ptr + 9); a1_22 = tl.load(WA1_ptr + 10) + 1.0; a1_23 = tl.load(WA1_ptr + 11)
        a1_30 = tl.load(WA1_ptr + 12); a1_31 = tl.load(WA1_ptr + 13); a1_32 = tl.load(WA1_ptr + 14); a1_33 = tl.load(WA1_ptr + 15) + 1.0

        r0 = tl.load(mb+8,mask=m,other=0.0); r1 = tl.load(mb+9,mask=m,other=0.0); r2 = tl.load(mb+10,mask=m,other=0.0); r3 = tl.load(mb+11,mask=m,other=0.0)
        v0x = r0*a1_00+r1*a1_10+r2*a1_20+r3*a1_30; v1x = r0*a1_01+r1*a1_11+r2*a1_21+r3*a1_31; v2x = r0*a1_02+r1*a1_12+r2*a1_22+r3*a1_32; v3x = r0*a1_03+r1*a1_13+r2*a1_23+r3*a1_33
        r0 = tl.load(mb+12,mask=m,other=0.0); r1 = tl.load(mb+13,mask=m,other=0.0); r2 = tl.load(mb+14,mask=m,other=0.0); r3 = tl.load(mb+15,mask=m,other=0.0)
        v0y = r0*a1_00+r1*a1_10+r2*a1_20+r3*a1_30; v1y = r0*a1_01+r1*a1_11+r2*a1_21+r3*a1_31; v2y = r0*a1_02+r1*a1_12+r2*a1_22+r3*a1_32; v3y = r0*a1_03+r1*a1_13+r2*a1_23+r3*a1_33
        r0 = tl.load(mb+16,mask=m,other=0.0); r1 = tl.load(mb+17,mask=m,other=0.0); r2 = tl.load(mb+18,mask=m,other=0.0); r3 = tl.load(mb+19,mask=m,other=0.0)
        v0z = r0*a1_00+r1*a1_10+r2*a1_20+r3*a1_30; v1z = r0*a1_01+r1*a1_11+r2*a1_21+r3*a1_31; v2z = r0*a1_02+r1*a1_12+r2*a1_22+r3*a1_32; v3z = r0*a1_03+r1*a1_13+r2*a1_23+r3*a1_33

        r0 = tl.load(dmb+8,mask=m,other=0.0); r1 = tl.load(dmb+9,mask=m,other=0.0); r2 = tl.load(dmb+10,mask=m,other=0.0); r3 = tl.load(dmb+11,mask=m,other=0.0)
        dv0x = r0*a1_00+r1*a1_10+r2*a1_20+r3*a1_30; dv1x = r0*a1_01+r1*a1_11+r2*a1_21+r3*a1_31; dv2x = r0*a1_02+r1*a1_12+r2*a1_22+r3*a1_32; dv3x = r0*a1_03+r1*a1_13+r2*a1_23+r3*a1_33
        r0 = tl.load(dmb+12,mask=m,other=0.0); r1 = tl.load(dmb+13,mask=m,other=0.0); r2 = tl.load(dmb+14,mask=m,other=0.0); r3 = tl.load(dmb+15,mask=m,other=0.0)
        dv0y = r0*a1_00+r1*a1_10+r2*a1_20+r3*a1_30; dv1y = r0*a1_01+r1*a1_11+r2*a1_21+r3*a1_31; dv2y = r0*a1_02+r1*a1_12+r2*a1_22+r3*a1_32; dv3y = r0*a1_03+r1*a1_13+r2*a1_23+r3*a1_33
        r0 = tl.load(dmb+16,mask=m,other=0.0); r1 = tl.load(dmb+17,mask=m,other=0.0); r2 = tl.load(dmb+18,mask=m,other=0.0); r3 = tl.load(dmb+19,mask=m,other=0.0)
        dv0z = r0*a1_00+r1*a1_10+r2*a1_20+r3*a1_30; dv1z = r0*a1_01+r1*a1_11+r2*a1_21+r3*a1_31; dv2z = r0*a1_02+r1*a1_12+r2*a1_22+r3*a1_32; dv3z = r0*a1_03+r1*a1_13+r2*a1_23+r3*a1_33

        c112 = -0.4472135954999579; c112_s2 = -0.6324555320336759
        qb = 52 + k * 4

        # Column j=0
        ux = Q_xx*v0x+Q_xy*v0y+Q_xz*v0z; uy = Q_xy*v0x+Q_yy*v0y+Q_yz*v0z; uz = Q_xz*v0x+Q_yz*v0y+Q_zz*v0z
        dux = dQ_xx*v0x+dQ_xy*v0y+dQ_xz*v0z + Q_xx*dv0x+Q_xy*dv0y+Q_xz*dv0z
        duy = dQ_xy*v0x+dQ_yy*v0y+dQ_yz*v0z + Q_xy*dv0x+Q_yy*dv0y+Q_yz*dv0z
        duz = dQ_xz*v0x+dQ_yz*v0y+dQ_zz*v0z + Q_xz*dv0x+Q_yz*dv0y+Q_zz*dv0z
        w = tl.load(INVSTD_ptr+28+k)*c112*amask; s00 = tl.load(gb1+28+k,mask=m,other=0.0)*w; ts00 = tl.load(tgb+28+k,mask=m,other=0.0)*w
        wq = 2.0*tl.load(INVSTD_ptr+qb+0)*amask; gq = tl.load(gb1+qb+0,mask=m,other=0.0)*wq; tgq = tl.load(tgb+qb+0,mask=m,other=0.0)*wq
        gux = s00*v0x+gq*ux; guy = s00*v0y+gq*uy; guz = s00*v0z+gq*uz
        tgux = ts00*v0x+s00*dv0x+tgq*ux+gq*dux; tguy = ts00*v0y+s00*dv0y+tgq*uy+gq*duy; tguz = ts00*v0z+s00*dv0z+tgq*uz+gq*duz
        gQ_xx = gux*v0x; gQ_yy = guy*v0y; gQ_zz = guz*v0z
        gQ_xy = gux*v0y+guy*v0x; gQ_yz = guy*v0z+guz*v0y; gQ_xz = gux*v0z+guz*v0x
        tgQ_xx = tgux*v0x+gux*dv0x; tgQ_yy = tguy*v0y+guy*dv0y; tgQ_zz = tguz*v0z+guz*dv0z
        tgQ_xy = tgux*v0y+gux*dv0y+tguy*v0x+guy*dv0x
        tgQ_yz = tguy*v0z+guy*dv0z+tguz*v0y+guz*dv0y
        tgQ_xz = tgux*v0z+gux*dv0z+tguz*v0x+guz*dv0x
        gv0x = s00*ux + Q_xx*gux+Q_xy*guy+Q_xz*guz; gv0y = s00*uy + Q_xy*gux+Q_yy*guy+Q_yz*guz; gv0z = s00*uz + Q_xz*gux+Q_yz*guy+Q_zz*guz
        tgv0x = ts00*ux+s00*dux + Q_xx*tgux+Q_xy*tguy+Q_xz*tguz + dQ_xx*gux+dQ_xy*guy+dQ_xz*guz
        tgv0y = ts00*uy+s00*duy + Q_xy*tgux+Q_yy*tguy+Q_yz*tguz + dQ_xy*gux+dQ_yy*guy+dQ_yz*guz
        tgv0z = ts00*uz+s00*duz + Q_xz*tgux+Q_yz*tguy+Q_zz*tguz + dQ_xz*gux+dQ_yz*guy+dQ_zz*guz

        # Column j=1
        ux = Q_xx*v1x+Q_xy*v1y+Q_xz*v1z; uy = Q_xy*v1x+Q_yy*v1y+Q_yz*v1z; uz = Q_xz*v1x+Q_yz*v1y+Q_zz*v1z
        dux = dQ_xx*v1x+dQ_xy*v1y+dQ_xz*v1z + Q_xx*dv1x+Q_xy*dv1y+Q_xz*dv1z
        duy = dQ_xy*v1x+dQ_yy*v1y+dQ_yz*v1z + Q_xy*dv1x+Q_yy*dv1y+Q_yz*dv1z
        duz = dQ_xz*v1x+dQ_yz*v1y+dQ_zz*v1z + Q_xz*dv1x+Q_yz*dv1y+Q_zz*dv1z
        w = tl.load(INVSTD_ptr+30+k)*c112_s2*amask; s01 = tl.load(gb1+30+k,mask=m,other=0.0)*w; ts01 = tl.load(tgb+30+k,mask=m,other=0.0)*w
        w = tl.load(INVSTD_ptr+36+k)*c112*amask;    s11 = tl.load(gb1+36+k,mask=m,other=0.0)*w; ts11 = tl.load(tgb+36+k,mask=m,other=0.0)*w
        wq = 2.0*tl.load(INVSTD_ptr+qb+1)*amask; gq = tl.load(gb1+qb+1,mask=m,other=0.0)*wq; tgq = tl.load(tgb+qb+1,mask=m,other=0.0)*wq
        gux = s01*v0x+s11*v1x+gq*ux; guy = s01*v0y+s11*v1y+gq*uy; guz = s01*v0z+s11*v1z+gq*uz
        tgux = ts01*v0x+s01*dv0x+ts11*v1x+s11*dv1x+tgq*ux+gq*dux
        tguy = ts01*v0y+s01*dv0y+ts11*v1y+s11*dv1y+tgq*uy+gq*duy
        tguz = ts01*v0z+s01*dv0z+ts11*v1z+s11*dv1z+tgq*uz+gq*duz
        gQ_xx += gux*v1x; gQ_yy += guy*v1y; gQ_zz += guz*v1z
        gQ_xy += gux*v1y+guy*v1x; gQ_yz += guy*v1z+guz*v1y; gQ_xz += gux*v1z+guz*v1x
        tgQ_xx += tgux*v1x+gux*dv1x; tgQ_yy += tguy*v1y+guy*dv1y; tgQ_zz += tguz*v1z+guz*dv1z
        tgQ_xy += tgux*v1y+gux*dv1y+tguy*v1x+guy*dv1x
        tgQ_yz += tguy*v1z+guy*dv1z+tguz*v1y+guz*dv1y
        tgQ_xz += tgux*v1z+gux*dv1z+tguz*v1x+guz*dv1x
        gv0x += s01*ux; gv0y += s01*uy; gv0z += s01*uz
        tgv0x += ts01*ux+s01*dux; tgv0y += ts01*uy+s01*duy; tgv0z += ts01*uz+s01*duz
        gv1x = s11*ux + Q_xx*gux+Q_xy*guy+Q_xz*guz; gv1y = s11*uy + Q_xy*gux+Q_yy*guy+Q_yz*guz; gv1z = s11*uz + Q_xz*gux+Q_yz*guy+Q_zz*guz
        tgv1x = ts11*ux+s11*dux + Q_xx*tgux+Q_xy*tguy+Q_xz*tguz + dQ_xx*gux+dQ_xy*guy+dQ_xz*guz
        tgv1y = ts11*uy+s11*duy + Q_xy*tgux+Q_yy*tguy+Q_yz*tguz + dQ_xy*gux+dQ_yy*guy+dQ_yz*guz
        tgv1z = ts11*uz+s11*duz + Q_xz*tgux+Q_yz*tguy+Q_zz*tguz + dQ_xz*gux+dQ_yz*guy+dQ_zz*guz

        # Column j=2
        ux = Q_xx*v2x+Q_xy*v2y+Q_xz*v2z; uy = Q_xy*v2x+Q_yy*v2y+Q_yz*v2z; uz = Q_xz*v2x+Q_yz*v2y+Q_zz*v2z
        dux = dQ_xx*v2x+dQ_xy*v2y+dQ_xz*v2z + Q_xx*dv2x+Q_xy*dv2y+Q_xz*dv2z
        duy = dQ_xy*v2x+dQ_yy*v2y+dQ_yz*v2z + Q_xy*dv2x+Q_yy*dv2y+Q_yz*dv2z
        duz = dQ_xz*v2x+dQ_yz*v2y+dQ_zz*v2z + Q_xz*dv2x+Q_yz*dv2y+Q_zz*dv2z
        w = tl.load(INVSTD_ptr+32+k)*c112_s2*amask; s02 = tl.load(gb1+32+k,mask=m,other=0.0)*w; ts02 = tl.load(tgb+32+k,mask=m,other=0.0)*w
        w = tl.load(INVSTD_ptr+38+k)*c112_s2*amask; s12 = tl.load(gb1+38+k,mask=m,other=0.0)*w; ts12 = tl.load(tgb+38+k,mask=m,other=0.0)*w
        w = tl.load(INVSTD_ptr+42+k)*c112*amask;    s22 = tl.load(gb1+42+k,mask=m,other=0.0)*w; ts22 = tl.load(tgb+42+k,mask=m,other=0.0)*w
        wq = 2.0*tl.load(INVSTD_ptr+qb+2)*amask; gq = tl.load(gb1+qb+2,mask=m,other=0.0)*wq; tgq = tl.load(tgb+qb+2,mask=m,other=0.0)*wq
        gux = s02*v0x+s12*v1x+s22*v2x+gq*ux; guy = s02*v0y+s12*v1y+s22*v2y+gq*uy; guz = s02*v0z+s12*v1z+s22*v2z+gq*uz
        tgux = ts02*v0x+s02*dv0x+ts12*v1x+s12*dv1x+ts22*v2x+s22*dv2x+tgq*ux+gq*dux
        tguy = ts02*v0y+s02*dv0y+ts12*v1y+s12*dv1y+ts22*v2y+s22*dv2y+tgq*uy+gq*duy
        tguz = ts02*v0z+s02*dv0z+ts12*v1z+s12*dv1z+ts22*v2z+s22*dv2z+tgq*uz+gq*duz
        gQ_xx += gux*v2x; gQ_yy += guy*v2y; gQ_zz += guz*v2z
        gQ_xy += gux*v2y+guy*v2x; gQ_yz += guy*v2z+guz*v2y; gQ_xz += gux*v2z+guz*v2x
        tgQ_xx += tgux*v2x+gux*dv2x; tgQ_yy += tguy*v2y+guy*dv2y; tgQ_zz += tguz*v2z+guz*dv2z
        tgQ_xy += tgux*v2y+gux*dv2y+tguy*v2x+guy*dv2x
        tgQ_yz += tguy*v2z+guy*dv2z+tguz*v2y+guz*dv2y
        tgQ_xz += tgux*v2z+gux*dv2z+tguz*v2x+guz*dv2x
        gv0x += s02*ux; gv0y += s02*uy; gv0z += s02*uz
        gv1x += s12*ux; gv1y += s12*uy; gv1z += s12*uz
        tgv0x += ts02*ux+s02*dux; tgv0y += ts02*uy+s02*duy; tgv0z += ts02*uz+s02*duz
        tgv1x += ts12*ux+s12*dux; tgv1y += ts12*uy+s12*duy; tgv1z += ts12*uz+s12*duz
        gv2x = s22*ux + Q_xx*gux+Q_xy*guy+Q_xz*guz; gv2y = s22*uy + Q_xy*gux+Q_yy*guy+Q_yz*guz; gv2z = s22*uz + Q_xz*gux+Q_yz*guy+Q_zz*guz
        tgv2x = ts22*ux+s22*dux + Q_xx*tgux+Q_xy*tguy+Q_xz*tguz + dQ_xx*gux+dQ_xy*guy+dQ_xz*guz
        tgv2y = ts22*uy+s22*duy + Q_xy*tgux+Q_yy*tguy+Q_yz*tguz + dQ_xy*gux+dQ_yy*guy+dQ_yz*guz
        tgv2z = ts22*uz+s22*duz + Q_xz*tgux+Q_yz*tguy+Q_zz*tguz + dQ_xz*gux+dQ_yz*guy+dQ_zz*guz

        # Column j=3
        ux = Q_xx*v3x+Q_xy*v3y+Q_xz*v3z; uy = Q_xy*v3x+Q_yy*v3y+Q_yz*v3z; uz = Q_xz*v3x+Q_yz*v3y+Q_zz*v3z
        dux = dQ_xx*v3x+dQ_xy*v3y+dQ_xz*v3z + Q_xx*dv3x+Q_xy*dv3y+Q_xz*dv3z
        duy = dQ_xy*v3x+dQ_yy*v3y+dQ_yz*v3z + Q_xy*dv3x+Q_yy*dv3y+Q_yz*dv3z
        duz = dQ_xz*v3x+dQ_yz*v3y+dQ_zz*v3z + Q_xz*dv3x+Q_yz*dv3y+Q_zz*dv3z
        w = tl.load(INVSTD_ptr+34+k)*c112_s2*amask; s03 = tl.load(gb1+34+k,mask=m,other=0.0)*w; ts03 = tl.load(tgb+34+k,mask=m,other=0.0)*w
        w = tl.load(INVSTD_ptr+40+k)*c112_s2*amask; s13 = tl.load(gb1+40+k,mask=m,other=0.0)*w; ts13 = tl.load(tgb+40+k,mask=m,other=0.0)*w
        w = tl.load(INVSTD_ptr+44+k)*c112_s2*amask; s23 = tl.load(gb1+44+k,mask=m,other=0.0)*w; ts23 = tl.load(tgb+44+k,mask=m,other=0.0)*w
        w = tl.load(INVSTD_ptr+46+k)*c112*amask;    s33 = tl.load(gb1+46+k,mask=m,other=0.0)*w; ts33 = tl.load(tgb+46+k,mask=m,other=0.0)*w
        wq = 2.0*tl.load(INVSTD_ptr+qb+3)*amask; gq = tl.load(gb1+qb+3,mask=m,other=0.0)*wq; tgq = tl.load(tgb+qb+3,mask=m,other=0.0)*wq
        gux = s03*v0x+s13*v1x+s23*v2x+s33*v3x+gq*ux; guy = s03*v0y+s13*v1y+s23*v2y+s33*v3y+gq*uy; guz = s03*v0z+s13*v1z+s23*v2z+s33*v3z+gq*uz
        tgux = ts03*v0x+s03*dv0x+ts13*v1x+s13*dv1x+ts23*v2x+s23*dv2x+ts33*v3x+s33*dv3x+tgq*ux+gq*dux
        tguy = ts03*v0y+s03*dv0y+ts13*v1y+s13*dv1y+ts23*v2y+s23*dv2y+ts33*v3y+s33*dv3y+tgq*uy+gq*duy
        tguz = ts03*v0z+s03*dv0z+ts13*v1z+s13*dv1z+ts23*v2z+s23*dv2z+ts33*v3z+s33*dv3z+tgq*uz+gq*duz
        gQ_xx += gux*v3x; gQ_yy += guy*v3y; gQ_zz += guz*v3z
        gQ_xy += gux*v3y+guy*v3x; gQ_yz += guy*v3z+guz*v3y; gQ_xz += gux*v3z+guz*v3x
        tgQ_xx += tgux*v3x+gux*dv3x; tgQ_yy += tguy*v3y+guy*dv3y; tgQ_zz += tguz*v3z+guz*dv3z
        tgQ_xy += tgux*v3y+gux*dv3y+tguy*v3x+guy*dv3x
        tgQ_yz += tguy*v3z+guy*dv3z+tguz*v3y+guz*dv3y
        tgQ_xz += tgux*v3z+gux*dv3z+tguz*v3x+guz*dv3x
        gv0x += s03*ux; gv0y += s03*uy; gv0z += s03*uz
        gv1x += s13*ux; gv1y += s13*uy; gv1z += s13*uz
        gv2x += s23*ux; gv2y += s23*uy; gv2z += s23*uz
        tgv0x += ts03*ux+s03*dux; tgv0y += ts03*uy+s03*duy; tgv0z += ts03*uz+s03*duz
        tgv1x += ts13*ux+s13*dux; tgv1y += ts13*uy+s13*duy; tgv1z += ts13*uz+s13*duz
        tgv2x += ts23*ux+s23*dux; tgv2y += ts23*uy+s23*duy; tgv2z += ts23*uz+s23*duz
        gv3x = s33*ux + Q_xx*gux+Q_xy*guy+Q_xz*guz; gv3y = s33*uy + Q_xy*gux+Q_yy*guy+Q_yz*guz; gv3z = s33*uz + Q_xz*gux+Q_yz*guy+Q_zz*guz
        tgv3x = ts33*ux+s33*dux + Q_xx*tgux+Q_xy*tguy+Q_xz*tguz + dQ_xx*gux+dQ_xy*guy+dQ_xz*guz
        tgv3y = ts33*uy+s33*duy + Q_xy*tgux+Q_yy*tguy+Q_yz*tguz + dQ_xy*gux+dQ_yy*guy+dQ_yz*guz
        tgv3z = ts33*uz+s33*duz + Q_xz*tgux+Q_yz*tguy+Q_zz*tguz + dQ_xz*gux+dQ_yz*guy+dQ_zz*guz

        # Store probe GP/TGP (before B222) and GV_PART/TGV_PART
        tl.store(gpq_o+0, gQ_xy*inv_s2, mask=m); tl.store(gpq_o+1, gQ_yz*inv_s2, mask=m)
        tl.store(gpq_o+2, (-gQ_xx-gQ_yy+2.0*gQ_zz)*inv_s6, mask=m); tl.store(gpq_o+3, gQ_xz*inv_s2, mask=m)
        tl.store(gpq_o+4, (gQ_xx-gQ_yy)*inv_s2, mask=m)
        tl.store(gpq_o+5, tgQ_xy*inv_s2, mask=m); tl.store(gpq_o+6, tgQ_yz*inv_s2, mask=m)
        tl.store(gpq_o+7, (-tgQ_xx-tgQ_yy+2.0*tgQ_zz)*inv_s6, mask=m); tl.store(gpq_o+8, tgQ_xz*inv_s2, mask=m)
        tl.store(gpq_o+9, (tgQ_xx-tgQ_yy)*inv_s2, mask=m)

        tl.store(gvp_o+0, gv0x, mask=m); tl.store(gvp_o+1, gv0y, mask=m); tl.store(gvp_o+2, gv0z, mask=m)
        tl.store(gvp_o+3, gv1x, mask=m); tl.store(gvp_o+4, gv1y, mask=m); tl.store(gvp_o+5, gv1z, mask=m)
        tl.store(gvp_o+6, gv2x, mask=m); tl.store(gvp_o+7, gv2y, mask=m); tl.store(gvp_o+8, gv2z, mask=m)
        tl.store(gvp_o+9, gv3x, mask=m); tl.store(gvp_o+10, gv3y, mask=m); tl.store(gvp_o+11, gv3z, mask=m)
        tl.store(gvp_o+12, tgv0x, mask=m); tl.store(gvp_o+13, tgv0y, mask=m); tl.store(gvp_o+14, tgv0z, mask=m)
        tl.store(gvp_o+15, tgv1x, mask=m); tl.store(gvp_o+16, tgv1y, mask=m); tl.store(gvp_o+17, tgv1z, mask=m)
        tl.store(gvp_o+18, tgv2x, mask=m); tl.store(gvp_o+19, tgv2y, mask=m); tl.store(gvp_o+20, tgv2z, mask=m)
        tl.store(gvp_o+21, tgv3x, mask=m); tl.store(gvp_o+22, tgv3y, mask=m); tl.store(gvp_o+23, tgv3z, mask=m)

    @triton.jit
    def _train_readout_bwd2_l1_finish_kernel(
        M_BUF_ptr,        # [N, 40] fp32
        DOT_M_ptr,        # [N, 40] fp32
        B_DIV0_ptr,       # [N] fp32
        B_DIVP_ptr,       # [N] fp32
        DOT_DIV_ptr,      # [N, 2] fp32
        B_AMASK_ptr,      # [N] fp32
        G_DESC1_ptr,      # [N, 70] fp32
        TG_DESC_ptr,      # [N, 70] fp32
        G_RED1_ptr,       # [N, 42] fp32
        WA1_ptr,          # [4, 4] fp32
        INVSTD_ptr,       # [70] fp32
        RO_GV_PART_ptr,   # [N, 48] fp32
        TG_RED_ptr,       # [N, 40] fp32 OUTPUT (writes 0..19)
        PARTIAL_RO_G_ptr, # [N, 48] fp32 OUTPUT (writes 0..15, 40..47)
        N,
        BLOCK: tl.constexpr,
    ):
        """K11b: Center type + M0 + l=1 G1 + dWa1 + tgM1 (zero l=2, ~60 live vars)."""
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        mb = M_BUF_ptr + idx * 40
        dmb = DOT_M_ptr + idx * 40
        gb1 = G_DESC1_ptr + idx * 70
        tgb = TG_DESC_ptr + idx * 70
        gr1 = G_RED1_ptr + idx * 42
        tgo = TG_RED_ptr + idx * 40
        po = PARTIAL_RO_G_ptr + idx * 48
        gvp0 = RO_GV_PART_ptr + idx * 48
        gvp1 = gvp0 + 24

        amask = tl.load(B_AMASK_ptr + idx, mask=m, other=0.0)
        inv_d0 = 1.0 / tl.load(B_DIV0_ptr + idx, mask=m, other=0.5)
        inv_dp = 1.0 / tl.load(B_DIVP_ptr + idx, mask=m, other=0.5)
        dot_div0 = tl.load(DOT_DIV_ptr + idx * 2 + 0, mask=m, other=0.0)
        dot_divp = tl.load(DOT_DIV_ptr + idx * 2 + 1, mask=m, other=0.0)

        for c in tl.static_range(8):
            tg_c = tl.load(tgb + 62 + c, mask=m, other=0.0) * tl.load(INVSTD_ptr + 62 + c) * amask
            tl.store(po + 40 + c, tg_c, mask=m)
            tg_m0 = tl.load(tgb + c, mask=m, other=0.0) * tl.load(INVSTD_ptr + c) * amask
            g_r0_1 = tl.load(gr1 + 2 + c, mask=m, other=0.0)
            tl.store(tgo + c, (tg_m0 - g_r0_1 * dot_div0) * inv_d0, mask=m)

        a1_00 = tl.load(WA1_ptr + 0) + 1.0; a1_01 = tl.load(WA1_ptr + 1); a1_02 = tl.load(WA1_ptr + 2); a1_03 = tl.load(WA1_ptr + 3)
        a1_10 = tl.load(WA1_ptr + 4); a1_11 = tl.load(WA1_ptr + 5) + 1.0; a1_12 = tl.load(WA1_ptr + 6); a1_13 = tl.load(WA1_ptr + 7)
        a1_20 = tl.load(WA1_ptr + 8); a1_21 = tl.load(WA1_ptr + 9); a1_22 = tl.load(WA1_ptr + 10) + 1.0; a1_23 = tl.load(WA1_ptr + 11)
        a1_30 = tl.load(WA1_ptr + 12); a1_31 = tl.load(WA1_ptr + 13); a1_32 = tl.load(WA1_ptr + 14); a1_33 = tl.load(WA1_ptr + 15) + 1.0

        m1_00 = tl.load(mb+8,mask=m,other=0.0);  m1_01 = tl.load(mb+9,mask=m,other=0.0);  m1_02 = tl.load(mb+10,mask=m,other=0.0); m1_03 = tl.load(mb+11,mask=m,other=0.0)
        m1_10 = tl.load(mb+12,mask=m,other=0.0); m1_11 = tl.load(mb+13,mask=m,other=0.0); m1_12 = tl.load(mb+14,mask=m,other=0.0); m1_13 = tl.load(mb+15,mask=m,other=0.0)
        m1_20 = tl.load(mb+16,mask=m,other=0.0); m1_21 = tl.load(mb+17,mask=m,other=0.0); m1_22 = tl.load(mb+18,mask=m,other=0.0); m1_23 = tl.load(mb+19,mask=m,other=0.0)

        dm1_00 = tl.load(dmb+8,mask=m,other=0.0);  dm1_01 = tl.load(dmb+9,mask=m,other=0.0);  dm1_02 = tl.load(dmb+10,mask=m,other=0.0); dm1_03 = tl.load(dmb+11,mask=m,other=0.0)
        dm1_10 = tl.load(dmb+12,mask=m,other=0.0); dm1_11 = tl.load(dmb+13,mask=m,other=0.0); dm1_12 = tl.load(dmb+14,mask=m,other=0.0); dm1_13 = tl.load(dmb+15,mask=m,other=0.0)
        dm1_20 = tl.load(dmb+16,mask=m,other=0.0); dm1_21 = tl.load(dmb+17,mask=m,other=0.0); dm1_22 = tl.load(dmb+18,mask=m,other=0.0); dm1_23 = tl.load(dmb+19,mask=m,other=0.0)

        v0x = m1_00*a1_00+m1_01*a1_10+m1_02*a1_20+m1_03*a1_30; v1x = m1_00*a1_01+m1_01*a1_11+m1_02*a1_21+m1_03*a1_31
        v2x = m1_00*a1_02+m1_01*a1_12+m1_02*a1_22+m1_03*a1_32; v3x = m1_00*a1_03+m1_01*a1_13+m1_02*a1_23+m1_03*a1_33
        v0y = m1_10*a1_00+m1_11*a1_10+m1_12*a1_20+m1_13*a1_30; v1y = m1_10*a1_01+m1_11*a1_11+m1_12*a1_21+m1_13*a1_31
        v2y = m1_10*a1_02+m1_11*a1_12+m1_12*a1_22+m1_13*a1_32; v3y = m1_10*a1_03+m1_11*a1_13+m1_12*a1_23+m1_13*a1_33
        v0z = m1_20*a1_00+m1_21*a1_10+m1_22*a1_20+m1_23*a1_30; v1z = m1_20*a1_01+m1_21*a1_11+m1_22*a1_21+m1_23*a1_31
        v2z = m1_20*a1_02+m1_21*a1_12+m1_22*a1_22+m1_23*a1_32; v3z = m1_20*a1_03+m1_21*a1_13+m1_22*a1_23+m1_23*a1_33

        dv0x = dm1_00*a1_00+dm1_01*a1_10+dm1_02*a1_20+dm1_03*a1_30; dv1x = dm1_00*a1_01+dm1_01*a1_11+dm1_02*a1_21+dm1_03*a1_31
        dv2x = dm1_00*a1_02+dm1_01*a1_12+dm1_02*a1_22+dm1_03*a1_32; dv3x = dm1_00*a1_03+dm1_01*a1_13+dm1_02*a1_23+dm1_03*a1_33
        dv0y = dm1_10*a1_00+dm1_11*a1_10+dm1_12*a1_20+dm1_13*a1_30; dv1y = dm1_10*a1_01+dm1_11*a1_11+dm1_12*a1_21+dm1_13*a1_31
        dv2y = dm1_10*a1_02+dm1_11*a1_12+dm1_12*a1_22+dm1_13*a1_32; dv3y = dm1_10*a1_03+dm1_11*a1_13+dm1_12*a1_23+dm1_13*a1_33
        dv0z = dm1_20*a1_00+dm1_21*a1_10+dm1_22*a1_20+dm1_23*a1_30; dv1z = dm1_20*a1_01+dm1_21*a1_11+dm1_22*a1_21+dm1_23*a1_31
        dv2z = dm1_20*a1_02+dm1_21*a1_12+dm1_22*a1_22+dm1_23*a1_32; dv3z = dm1_20*a1_03+dm1_21*a1_13+dm1_22*a1_23+dm1_23*a1_33

        sqrt2 = 1.4142135623730951
        w8  = 2.0*tl.load(INVSTD_ptr+8)*amask;    gg1_00 = tl.load(gb1+8,mask=m,other=0.0)*w8;   tgg1_00 = tl.load(tgb+8,mask=m,other=0.0)*w8
        w9  = sqrt2*tl.load(INVSTD_ptr+9)*amask;  gg1_01 = tl.load(gb1+9,mask=m,other=0.0)*w9;   tgg1_01 = tl.load(tgb+9,mask=m,other=0.0)*w9
        w10 = sqrt2*tl.load(INVSTD_ptr+10)*amask; gg1_02 = tl.load(gb1+10,mask=m,other=0.0)*w10; tgg1_02 = tl.load(tgb+10,mask=m,other=0.0)*w10
        w11 = sqrt2*tl.load(INVSTD_ptr+11)*amask; gg1_03 = tl.load(gb1+11,mask=m,other=0.0)*w11; tgg1_03 = tl.load(tgb+11,mask=m,other=0.0)*w11
        w12 = 2.0*tl.load(INVSTD_ptr+12)*amask;   gg1_11 = tl.load(gb1+12,mask=m,other=0.0)*w12; tgg1_11 = tl.load(tgb+12,mask=m,other=0.0)*w12
        w13 = sqrt2*tl.load(INVSTD_ptr+13)*amask; gg1_12 = tl.load(gb1+13,mask=m,other=0.0)*w13; tgg1_12 = tl.load(tgb+13,mask=m,other=0.0)*w13
        w14 = sqrt2*tl.load(INVSTD_ptr+14)*amask; gg1_13 = tl.load(gb1+14,mask=m,other=0.0)*w14; tgg1_13 = tl.load(tgb+14,mask=m,other=0.0)*w14
        w15 = 2.0*tl.load(INVSTD_ptr+15)*amask;   gg1_22 = tl.load(gb1+15,mask=m,other=0.0)*w15; tgg1_22 = tl.load(tgb+15,mask=m,other=0.0)*w15
        w16 = sqrt2*tl.load(INVSTD_ptr+16)*amask; gg1_23 = tl.load(gb1+16,mask=m,other=0.0)*w16; tgg1_23 = tl.load(tgb+16,mask=m,other=0.0)*w16
        w17 = 2.0*tl.load(INVSTD_ptr+17)*amask;   gg1_33 = tl.load(gb1+17,mask=m,other=0.0)*w17; tgg1_33 = tl.load(tgb+17,mask=m,other=0.0)*w17

        gv0x = gg1_00*v0x+gg1_01*v1x+gg1_02*v2x+gg1_03*v3x + tl.load(gvp0+0,mask=m,other=0.0) + tl.load(gvp1+0,mask=m,other=0.0)
        gv0y = gg1_00*v0y+gg1_01*v1y+gg1_02*v2y+gg1_03*v3y + tl.load(gvp0+1,mask=m,other=0.0) + tl.load(gvp1+1,mask=m,other=0.0)
        gv0z = gg1_00*v0z+gg1_01*v1z+gg1_02*v2z+gg1_03*v3z + tl.load(gvp0+2,mask=m,other=0.0) + tl.load(gvp1+2,mask=m,other=0.0)
        gv1x = gg1_01*v0x+gg1_11*v1x+gg1_12*v2x+gg1_13*v3x + tl.load(gvp0+3,mask=m,other=0.0) + tl.load(gvp1+3,mask=m,other=0.0)
        gv1y = gg1_01*v0y+gg1_11*v1y+gg1_12*v2y+gg1_13*v3y + tl.load(gvp0+4,mask=m,other=0.0) + tl.load(gvp1+4,mask=m,other=0.0)
        gv1z = gg1_01*v0z+gg1_11*v1z+gg1_12*v2z+gg1_13*v3z + tl.load(gvp0+5,mask=m,other=0.0) + tl.load(gvp1+5,mask=m,other=0.0)
        gv2x = gg1_02*v0x+gg1_12*v1x+gg1_22*v2x+gg1_23*v3x + tl.load(gvp0+6,mask=m,other=0.0) + tl.load(gvp1+6,mask=m,other=0.0)
        gv2y = gg1_02*v0y+gg1_12*v1y+gg1_22*v2y+gg1_23*v3y + tl.load(gvp0+7,mask=m,other=0.0) + tl.load(gvp1+7,mask=m,other=0.0)
        gv2z = gg1_02*v0z+gg1_12*v1z+gg1_22*v2z+gg1_23*v3z + tl.load(gvp0+8,mask=m,other=0.0) + tl.load(gvp1+8,mask=m,other=0.0)
        gv3x = gg1_03*v0x+gg1_13*v1x+gg1_23*v2x+gg1_33*v3x + tl.load(gvp0+9,mask=m,other=0.0) + tl.load(gvp1+9,mask=m,other=0.0)
        gv3y = gg1_03*v0y+gg1_13*v1y+gg1_23*v2y+gg1_33*v3y + tl.load(gvp0+10,mask=m,other=0.0) + tl.load(gvp1+10,mask=m,other=0.0)
        gv3z = gg1_03*v0z+gg1_13*v1z+gg1_23*v2z+gg1_33*v3z + tl.load(gvp0+11,mask=m,other=0.0) + tl.load(gvp1+11,mask=m,other=0.0)

        tgv0x = (tgg1_00*v0x+gg1_00*dv0x+tgg1_01*v1x+gg1_01*dv1x+tgg1_02*v2x+gg1_02*dv2x+tgg1_03*v3x+gg1_03*dv3x
                 + tl.load(gvp0+12,mask=m,other=0.0) + tl.load(gvp1+12,mask=m,other=0.0))
        tgv0y = (tgg1_00*v0y+gg1_00*dv0y+tgg1_01*v1y+gg1_01*dv1y+tgg1_02*v2y+gg1_02*dv2y+tgg1_03*v3y+gg1_03*dv3y
                 + tl.load(gvp0+13,mask=m,other=0.0) + tl.load(gvp1+13,mask=m,other=0.0))
        tgv0z = (tgg1_00*v0z+gg1_00*dv0z+tgg1_01*v1z+gg1_01*dv1z+tgg1_02*v2z+gg1_02*dv2z+tgg1_03*v3z+gg1_03*dv3z
                 + tl.load(gvp0+14,mask=m,other=0.0) + tl.load(gvp1+14,mask=m,other=0.0))
        tgv1x = (tgg1_01*v0x+gg1_01*dv0x+tgg1_11*v1x+gg1_11*dv1x+tgg1_12*v2x+gg1_12*dv2x+tgg1_13*v3x+gg1_13*dv3x
                 + tl.load(gvp0+15,mask=m,other=0.0) + tl.load(gvp1+15,mask=m,other=0.0))
        tgv1y = (tgg1_01*v0y+gg1_01*dv0y+tgg1_11*v1y+gg1_11*dv1y+tgg1_12*v2y+gg1_12*dv2y+tgg1_13*v3y+gg1_13*dv3y
                 + tl.load(gvp0+16,mask=m,other=0.0) + tl.load(gvp1+16,mask=m,other=0.0))
        tgv1z = (tgg1_01*v0z+gg1_01*dv0z+tgg1_11*v1z+gg1_11*dv1z+tgg1_12*v2z+gg1_12*dv2z+tgg1_13*v3z+gg1_13*dv3z
                 + tl.load(gvp0+17,mask=m,other=0.0) + tl.load(gvp1+17,mask=m,other=0.0))
        tgv2x = (tgg1_02*v0x+gg1_02*dv0x+tgg1_12*v1x+gg1_12*dv1x+tgg1_22*v2x+gg1_22*dv2x+tgg1_23*v3x+gg1_23*dv3x
                 + tl.load(gvp0+18,mask=m,other=0.0) + tl.load(gvp1+18,mask=m,other=0.0))
        tgv2y = (tgg1_02*v0y+gg1_02*dv0y+tgg1_12*v1y+gg1_12*dv1y+tgg1_22*v2y+gg1_22*dv2y+tgg1_23*v3y+gg1_23*dv3y
                 + tl.load(gvp0+19,mask=m,other=0.0) + tl.load(gvp1+19,mask=m,other=0.0))
        tgv2z = (tgg1_02*v0z+gg1_02*dv0z+tgg1_12*v1z+gg1_12*dv1z+tgg1_22*v2z+gg1_22*dv2z+tgg1_23*v3z+gg1_23*dv3z
                 + tl.load(gvp0+20,mask=m,other=0.0) + tl.load(gvp1+20,mask=m,other=0.0))
        tgv3x = (tgg1_03*v0x+gg1_03*dv0x+tgg1_13*v1x+gg1_13*dv1x+tgg1_23*v2x+gg1_23*dv2x+tgg1_33*v3x+gg1_33*dv3x
                 + tl.load(gvp0+21,mask=m,other=0.0) + tl.load(gvp1+21,mask=m,other=0.0))
        tgv3y = (tgg1_03*v0y+gg1_03*dv0y+tgg1_13*v1y+gg1_13*dv1y+tgg1_23*v2y+gg1_23*dv2y+tgg1_33*v3y+gg1_33*dv3y
                 + tl.load(gvp0+22,mask=m,other=0.0) + tl.load(gvp1+22,mask=m,other=0.0))
        tgv3z = (tgg1_03*v0z+gg1_03*dv0z+tgg1_13*v1z+gg1_13*dv1z+tgg1_23*v2z+gg1_23*dv2z+tgg1_33*v3z+gg1_33*dv3z
                 + tl.load(gvp0+23,mask=m,other=0.0) + tl.load(gvp1+23,mask=m,other=0.0))

        tl.store(po+0,  m1_00*tgv0x+m1_10*tgv0y+m1_20*tgv0z + dm1_00*gv0x+dm1_10*gv0y+dm1_20*gv0z, mask=m)
        tl.store(po+1,  m1_00*tgv1x+m1_10*tgv1y+m1_20*tgv1z + dm1_00*gv1x+dm1_10*gv1y+dm1_20*gv1z, mask=m)
        tl.store(po+2,  m1_00*tgv2x+m1_10*tgv2y+m1_20*tgv2z + dm1_00*gv2x+dm1_10*gv2y+dm1_20*gv2z, mask=m)
        tl.store(po+3,  m1_00*tgv3x+m1_10*tgv3y+m1_20*tgv3z + dm1_00*gv3x+dm1_10*gv3y+dm1_20*gv3z, mask=m)
        tl.store(po+4,  m1_01*tgv0x+m1_11*tgv0y+m1_21*tgv0z + dm1_01*gv0x+dm1_11*gv0y+dm1_21*gv0z, mask=m)
        tl.store(po+5,  m1_01*tgv1x+m1_11*tgv1y+m1_21*tgv1z + dm1_01*gv1x+dm1_11*gv1y+dm1_21*gv1z, mask=m)
        tl.store(po+6,  m1_01*tgv2x+m1_11*tgv2y+m1_21*tgv2z + dm1_01*gv2x+dm1_11*gv2y+dm1_21*gv2z, mask=m)
        tl.store(po+7,  m1_01*tgv3x+m1_11*tgv3y+m1_21*tgv3z + dm1_01*gv3x+dm1_11*gv3y+dm1_21*gv3z, mask=m)
        tl.store(po+8,  m1_02*tgv0x+m1_12*tgv0y+m1_22*tgv0z + dm1_02*gv0x+dm1_12*gv0y+dm1_22*gv0z, mask=m)
        tl.store(po+9,  m1_02*tgv1x+m1_12*tgv1y+m1_22*tgv1z + dm1_02*gv1x+dm1_12*gv1y+dm1_22*gv1z, mask=m)
        tl.store(po+10, m1_02*tgv2x+m1_12*tgv2y+m1_22*tgv2z + dm1_02*gv2x+dm1_12*gv2y+dm1_22*gv2z, mask=m)
        tl.store(po+11, m1_02*tgv3x+m1_12*tgv3y+m1_22*tgv3z + dm1_02*gv3x+dm1_12*gv3y+dm1_22*gv3z, mask=m)
        tl.store(po+12, m1_03*tgv0x+m1_13*tgv0y+m1_23*tgv0z + dm1_03*gv0x+dm1_13*gv0y+dm1_23*gv0z, mask=m)
        tl.store(po+13, m1_03*tgv1x+m1_13*tgv1y+m1_23*tgv1z + dm1_03*gv1x+dm1_13*gv1y+dm1_23*gv1z, mask=m)
        tl.store(po+14, m1_03*tgv2x+m1_13*tgv2y+m1_23*tgv2z + dm1_03*gv2x+dm1_13*gv2y+dm1_23*gv2z, mask=m)
        tl.store(po+15, m1_03*tgv3x+m1_13*tgv3y+m1_23*tgv3z + dm1_03*gv3x+dm1_13*gv3y+dm1_23*gv3z, mask=m)

        tgm1_00 = tgv0x*a1_00+tgv1x*a1_01+tgv2x*a1_02+tgv3x*a1_03; tgm1_01 = tgv0x*a1_10+tgv1x*a1_11+tgv2x*a1_12+tgv3x*a1_13
        tgm1_02 = tgv0x*a1_20+tgv1x*a1_21+tgv2x*a1_22+tgv3x*a1_23; tgm1_03 = tgv0x*a1_30+tgv1x*a1_31+tgv2x*a1_32+tgv3x*a1_33
        tgm1_10 = tgv0y*a1_00+tgv1y*a1_01+tgv2y*a1_02+tgv3y*a1_03; tgm1_11 = tgv0y*a1_10+tgv1y*a1_11+tgv2y*a1_12+tgv3y*a1_13
        tgm1_12 = tgv0y*a1_20+tgv1y*a1_21+tgv2y*a1_22+tgv3y*a1_23; tgm1_13 = tgv0y*a1_30+tgv1y*a1_31+tgv2y*a1_32+tgv3y*a1_33
        tgm1_20 = tgv0z*a1_00+tgv1z*a1_01+tgv2z*a1_02+tgv3z*a1_03; tgm1_21 = tgv0z*a1_10+tgv1z*a1_11+tgv2z*a1_12+tgv3z*a1_13
        tgm1_22 = tgv0z*a1_20+tgv1z*a1_21+tgv2z*a1_22+tgv3z*a1_23; tgm1_23 = tgv0z*a1_30+tgv1z*a1_31+tgv2z*a1_32+tgv3z*a1_33

        tl.store(tgo+8,  (tgm1_00 - tl.load(gr1+10,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+9,  (tgm1_01 - tl.load(gr1+11,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+10, (tgm1_02 - tl.load(gr1+12,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+11, (tgm1_03 - tl.load(gr1+13,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+12, (tgm1_10 - tl.load(gr1+14,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+13, (tgm1_11 - tl.load(gr1+15,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+14, (tgm1_12 - tl.load(gr1+16,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+15, (tgm1_13 - tl.load(gr1+17,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+16, (tgm1_20 - tl.load(gr1+18,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+17, (tgm1_21 - tl.load(gr1+19,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+18, (tgm1_22 - tl.load(gr1+20,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
        tl.store(tgo+19, (tgm1_23 - tl.load(gr1+21,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)

    @triton.jit
    def _train_readout_bwd2_b222_kernel(
        B_AMASK_ptr, # [N] fp32
        G_DESC1_ptr, # [N, 70] fp32
        TG_DESC_ptr, # [N, 70] fp32
        INVSTD_ptr,  # [70] fp32
        RO_PQ_ptr,   # [N, 20] fp32
        RO_GPQ_ptr,  # [N, 20] fp32 IN/OUT
        N,
        BLOCK: tl.constexpr,
    ):
        """K11c: B222 1st- and 2nd-order backward into RO_GPQ (~45 live vars, <1s compile)."""
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        gb1 = G_DESC1_ptr + idx * 70
        tgb = TG_DESC_ptr + idx * 70
        pq = RO_PQ_ptr + idx * 20
        gpq = RO_GPQ_ptr + idx * 20
        amask = tl.load(B_AMASK_ptr + idx, mask=m, other=0.0)

        p0 = tl.load(pq+0,mask=m,other=0.0); p1 = tl.load(pq+1,mask=m,other=0.0); p2 = tl.load(pq+2,mask=m,other=0.0); p3 = tl.load(pq+3,mask=m,other=0.0); p4 = tl.load(pq+4,mask=m,other=0.0)
        dp0 = tl.load(pq+5,mask=m,other=0.0); dp1 = tl.load(pq+6,mask=m,other=0.0); dp2 = tl.load(pq+7,mask=m,other=0.0); dp3 = tl.load(pq+8,mask=m,other=0.0); dp4 = tl.load(pq+9,mask=m,other=0.0)
        q0 = tl.load(pq+10,mask=m,other=0.0); q1 = tl.load(pq+11,mask=m,other=0.0); q2 = tl.load(pq+12,mask=m,other=0.0); q3 = tl.load(pq+13,mask=m,other=0.0); q4 = tl.load(pq+14,mask=m,other=0.0)
        dq0 = tl.load(pq+15,mask=m,other=0.0); dq1 = tl.load(pq+16,mask=m,other=0.0); dq2 = tl.load(pq+17,mask=m,other=0.0); dq3 = tl.load(pq+18,mask=m,other=0.0); dq4 = tl.load(pq+19,mask=m,other=0.0)

        gp0 = tl.load(gpq+0,mask=m,other=0.0); gp1 = tl.load(gpq+1,mask=m,other=0.0); gp2 = tl.load(gpq+2,mask=m,other=0.0); gp3 = tl.load(gpq+3,mask=m,other=0.0); gp4 = tl.load(gpq+4,mask=m,other=0.0)
        tgp0 = tl.load(gpq+5,mask=m,other=0.0); tgp1 = tl.load(gpq+6,mask=m,other=0.0); tgp2 = tl.load(gpq+7,mask=m,other=0.0); tgp3 = tl.load(gpq+8,mask=m,other=0.0); tgp4 = tl.load(gpq+9,mask=m,other=0.0)
        gq0 = tl.load(gpq+10,mask=m,other=0.0); gq1 = tl.load(gpq+11,mask=m,other=0.0); gq2 = tl.load(gpq+12,mask=m,other=0.0); gq3 = tl.load(gpq+13,mask=m,other=0.0); gq4 = tl.load(gpq+14,mask=m,other=0.0)
        tgq0 = tl.load(gpq+15,mask=m,other=0.0); tgq1 = tl.load(gpq+16,mask=m,other=0.0); tgq2 = tl.load(gpq+17,mask=m,other=0.0); tgq3 = tl.load(gpq+18,mask=m,other=0.0); tgq4 = tl.load(gpq+19,mask=m,other=0.0)

        c1 = 0.23904572186687872; c2 = 0.20701966780270625; sqrt3 = 1.7320508075688772
        w48 = tl.load(INVSTD_ptr+48)*amask;       a0 = tl.load(gb1+48,mask=m,other=0.0)*w48; ta0 = tl.load(tgb+48,mask=m,other=0.0)*w48
        w49 = tl.load(INVSTD_ptr+49)*sqrt3*amask; a1 = tl.load(gb1+49,mask=m,other=0.0)*w49; ta1 = tl.load(tgb+49,mask=m,other=0.0)*w49
        w50 = tl.load(INVSTD_ptr+50)*sqrt3*amask; a2 = tl.load(gb1+50,mask=m,other=0.0)*w50; ta2 = tl.load(tgb+50,mask=m,other=0.0)*w50
        w51 = tl.load(INVSTD_ptr+51)*amask;       a3 = tl.load(gb1+51,mask=m,other=0.0)*w51; ta3 = tl.load(tgb+51,mask=m,other=0.0)*w51

        # h(p, p)
        h0 = 2.0*(c1*p0*p2 - c2*p1*p3); h1 = -c1*p1*p2 + 2.0*c2*(p1*p4 - p0*p3)
        h2 = c1*(p0*p0 + p4*p4 - 0.5*(p1*p1 + p3*p3) - p2*p2)
        h3 = -c1*p3*p2 - 2.0*c2*(p3*p4 + p0*p1); h4 = 2.0*c1*p4*p2 + c2*(p1*p1 - p3*p3)
        gp0 += 3.0*a0*h0; gp1 += 3.0*a0*h1; gp2 += 3.0*a0*h2; gp3 += 3.0*a0*h3; gp4 += 3.0*a0*h4
        gq0 += a1*h0;     gq1 += a1*h1;     gq2 += a1*h2;     gq3 += a1*h3;     gq4 += a1*h4
        tgp0 += 3.0*ta0*h0; tgp1 += 3.0*ta0*h1; tgp2 += 3.0*ta0*h2; tgp3 += 3.0*ta0*h3; tgp4 += 3.0*ta0*h4
        tgq0 += ta1*h0;     tgq1 += ta1*h1;     tgq2 += ta1*h2;     tgq3 += ta1*h3;     tgq4 += ta1*h4

        # h(p, q)
        h0 = c1*(p0*q2 + q0*p2) - c2*(p1*q3 + p3*q1)
        h1 = -0.5*c1*(p1*q2 + q1*p2) + c2*(p1*q4 + q1*p4 - p0*q3 - q0*p3)
        h2 = c1*(p0*q0 + p4*q4 - 0.5*(p1*q1 + p3*q3) - p2*q2)
        h3 = -0.5*c1*(p3*q2 + q3*p2) + c2*(-p3*q4 - q3*p4 - p0*q1 - q0*p1)
        h4 = c1*(p4*q2 + q4*p2) + c2*(p1*q1 - p3*q3)
        gp0 += 2.0*a1*h0; gp1 += 2.0*a1*h1; gp2 += 2.0*a1*h2; gp3 += 2.0*a1*h3; gp4 += 2.0*a1*h4
        gq0 += 2.0*a2*h0; gq1 += 2.0*a2*h1; gq2 += 2.0*a2*h2; gq3 += 2.0*a2*h3; gq4 += 2.0*a2*h4
        tgp0 += 2.0*ta1*h0; tgp1 += 2.0*ta1*h1; tgp2 += 2.0*ta1*h2; tgp3 += 2.0*ta1*h3; tgp4 += 2.0*ta1*h4
        tgq0 += 2.0*ta2*h0; tgq1 += 2.0*ta2*h1; tgq2 += 2.0*ta2*h2; tgq3 += 2.0*ta2*h3; tgq4 += 2.0*ta2*h4

        # h(q, q)
        h0 = 2.0*(c1*q0*q2 - c2*q1*q3); h1 = -c1*q1*q2 + 2.0*c2*(q1*q4 - q0*q3)
        h2 = c1*(q0*q0 + q4*q4 - 0.5*(q1*q1 + q3*q3) - q2*q2)
        h3 = -c1*q3*q2 - 2.0*c2*(q3*q4 + q0*q1); h4 = 2.0*c1*q4*q2 + c2*(q1*q1 - q3*q3)
        gp0 += a2*h0;     gp1 += a2*h1;     gp2 += a2*h2;     gp3 += a2*h3;     gp4 += a2*h4
        gq0 += 3.0*a3*h0; gq1 += 3.0*a3*h1; gq2 += 3.0*a3*h2; gq3 += 3.0*a3*h3; gq4 += 3.0*a3*h4
        tgp0 += ta2*h0;     tgp1 += ta2*h1;     tgp2 += ta2*h2;     tgp3 += ta2*h3;     tgp4 += ta2*h4
        tgq0 += 3.0*ta3*h0; tgq1 += 3.0*ta3*h1; tgq2 += 3.0*ta3*h2; tgq3 += 3.0*ta3*h3; tgq4 += 3.0*ta3*h4

        # h(p, dp)
        h0 = c1*(p0*dp2 + dp0*p2) - c2*(p1*dp3 + p3*dp1)
        h1 = -0.5*c1*(p1*dp2 + dp1*p2) + c2*(p1*dp4 + dp1*p4 - p0*dp3 - dp0*p3)
        h2 = c1*(p0*dp0 + p4*dp4 - 0.5*(p1*dp1 + p3*dp3) - p2*dp2)
        h3 = -0.5*c1*(p3*dp2 + dp3*p2) + c2*(-p3*dp4 - dp3*p4 - p0*dp1 - dp0*p1)
        h4 = c1*(p4*dp2 + dp4*p2) + c2*(p1*dp1 - p3*dp3)
        tgp0 += 6.0*a0*h0; tgp1 += 6.0*a0*h1; tgp2 += 6.0*a0*h2; tgp3 += 6.0*a0*h3; tgp4 += 6.0*a0*h4
        tgq0 += 2.0*a1*h0; tgq1 += 2.0*a1*h1; tgq2 += 2.0*a1*h2; tgq3 += 2.0*a1*h3; tgq4 += 2.0*a1*h4

        # h(q, dp) + h(p, dq)
        h0 = c1*(q0*dp2 + dp0*q2 + p0*dq2 + dq0*p2) - c2*(q1*dp3 + q3*dp1 + p1*dq3 + p3*dq1)
        h1 = -0.5*c1*(q1*dp2 + dp1*q2 + p1*dq2 + dq1*p2) + c2*(q1*dp4 + dp1*q4 - q0*dp3 - dp0*q3 + p1*dq4 + dq1*p4 - p0*dq3 - dq0*p3)
        h2 = c1*(q0*dp0 + q4*dp4 - 0.5*(q1*dp1 + q3*dp3) - q2*dp2 + p0*dq0 + p4*dq4 - 0.5*(p1*dq1 + p3*dq3) - p2*dq2)
        h3 = -0.5*c1*(q3*dp2 + dp3*q2 + p3*dq2 + dq3*p2) + c2*(-q3*dp4 - dp3*q4 - q0*dp1 - dp0*q1 - p3*dq4 - dq3*p4 - p0*dq1 - dq0*p1)
        h4 = c1*(q4*dp2 + dp4*q2 + p4*dq2 + dq4*p2) + c2*(q1*dp1 - q3*dp3 + p1*dq1 - p3*dq3)
        tgp0 += 2.0*a1*h0; tgp1 += 2.0*a1*h1; tgp2 += 2.0*a1*h2; tgp3 += 2.0*a1*h3; tgp4 += 2.0*a1*h4
        tgq0 += 2.0*a2*h0; tgq1 += 2.0*a2*h1; tgq2 += 2.0*a2*h2; tgq3 += 2.0*a2*h3; tgq4 += 2.0*a2*h4

        # h(q, dq)
        h0 = c1*(q0*dq2 + dq0*q2) - c2*(q1*dq3 + q3*dq1)
        h1 = -0.5*c1*(q1*dq2 + dq1*q2) + c2*(q1*dq4 + dq1*q4 - q0*dq3 - dq0*q3)
        h2 = c1*(q0*dq0 + q4*dq4 - 0.5*(q1*dq1 + q3*dq3) - q2*dq2)
        h3 = -0.5*c1*(q3*dq2 + dq3*q2) + c2*(-q3*dq4 - dq3*q4 - q0*dq1 - dq0*q1)
        h4 = c1*(q4*dq2 + dq4*q2) + c2*(q1*dq1 - q3*dq3)
        tgp0 += 2.0*a2*h0; tgp1 += 2.0*a2*h1; tgp2 += 2.0*a2*h2; tgp3 += 2.0*a2*h3; tgp4 += 2.0*a2*h4
        tgq0 += 6.0*a3*h0; tgq1 += 6.0*a3*h1; tgq2 += 6.0*a3*h2; tgq3 += 6.0*a3*h3; tgq4 += 6.0*a3*h4

        tl.store(gpq+0, gp0, mask=m); tl.store(gpq+1, gp1, mask=m); tl.store(gpq+2, gp2, mask=m); tl.store(gpq+3, gp3, mask=m); tl.store(gpq+4, gp4, mask=m)
        tl.store(gpq+5, tgp0, mask=m); tl.store(gpq+6, tgp1, mask=m); tl.store(gpq+7, tgp2, mask=m); tl.store(gpq+8, tgp3, mask=m); tl.store(gpq+9, tgp4, mask=m)
        tl.store(gpq+10, gq0, mask=m); tl.store(gpq+11, gq1, mask=m); tl.store(gpq+12, gq2, mask=m); tl.store(gpq+13, gq3, mask=m); tl.store(gpq+14, gq4, mask=m)
        tl.store(gpq+15, tgq0, mask=m); tl.store(gpq+16, tgq1, mask=m); tl.store(gpq+17, tgq2, mask=m); tl.store(gpq+18, tgq3, mask=m); tl.store(gpq+19, tgq4, mask=m)

    @triton.jit
    def _train_readout_bwd2_l2_finish_kernel(
        M_BUF_ptr,        # [N, 40] fp32
        DOT_M_ptr,        # [N, 40] fp32
        B_DIVP_ptr,       # [N] fp32
        DOT_DIV_ptr,      # [N, 2] fp32
        B_AMASK_ptr,      # [N] fp32
        G_DESC1_ptr,      # [N, 70] fp32
        TG_DESC_ptr,      # [N, 70] fp32
        G_RED1_ptr,       # [N, 42] fp32
        WA2_ptr,          # [4, 4] fp32
        WP2_ptr,          # [4, 2] fp32
        INVSTD_ptr,       # [70] fp32
        RO_GPQ_ptr,       # [N, 20] fp32
        TG_RED_ptr,       # [N, 40] fp32 OUTPUT (writes 20..39)
        PARTIAL_RO_G_ptr, # [N, 48] fp32 OUTPUT (writes 16..39)
        N,
        BLOCK: tl.constexpr,
    ):
        """K11d: Runtime-looped l=2 G2 + dWp2 + dWa2 + tgM2 (<55 live vars, <1s compile)."""
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        mb = M_BUF_ptr + idx * 40
        dmb = DOT_M_ptr + idx * 40
        gb1 = G_DESC1_ptr + idx * 70
        tgb = TG_DESC_ptr + idx * 70
        gr1 = G_RED1_ptr + idx * 42
        tgo = TG_RED_ptr + idx * 40
        po = PARTIAL_RO_G_ptr + idx * 48
        gpq = RO_GPQ_ptr + idx * 20

        amask = tl.load(B_AMASK_ptr + idx, mask=m, other=0.0)
        inv_dp = 1.0 / tl.load(B_DIVP_ptr + idx, mask=m, other=0.5)
        dot_divp = tl.load(DOT_DIV_ptr + idx * 2 + 1, mask=m, other=0.0)

        a2_00 = tl.load(WA2_ptr + 0) + 1.0; a2_01 = tl.load(WA2_ptr + 1); a2_02 = tl.load(WA2_ptr + 2); a2_03 = tl.load(WA2_ptr + 3)
        a2_10 = tl.load(WA2_ptr + 4); a2_11 = tl.load(WA2_ptr + 5) + 1.0; a2_12 = tl.load(WA2_ptr + 6); a2_13 = tl.load(WA2_ptr + 7)
        a2_20 = tl.load(WA2_ptr + 8); a2_21 = tl.load(WA2_ptr + 9); a2_22 = tl.load(WA2_ptr + 10) + 1.0; a2_23 = tl.load(WA2_ptr + 11)
        a2_30 = tl.load(WA2_ptr + 12); a2_31 = tl.load(WA2_ptr + 13); a2_32 = tl.load(WA2_ptr + 14); a2_33 = tl.load(WA2_ptr + 15) + 1.0

        wp_00 = tl.load(WP2_ptr + 0); wp_01 = tl.load(WP2_ptr + 1)
        wp_10 = tl.load(WP2_ptr + 2); wp_11 = tl.load(WP2_ptr + 3)
        wp_20 = tl.load(WP2_ptr + 4); wp_21 = tl.load(WP2_ptr + 5)
        wp_30 = tl.load(WP2_ptr + 6); wp_31 = tl.load(WP2_ptr + 7)

        sqrt2 = 1.4142135623730951
        w18 = 2.0*tl.load(INVSTD_ptr+18)*amask;   gg2_00 = tl.load(gb1+18,mask=m,other=0.0)*w18; tgg2_00 = tl.load(tgb+18,mask=m,other=0.0)*w18
        w19 = sqrt2*tl.load(INVSTD_ptr+19)*amask; gg2_01 = tl.load(gb1+19,mask=m,other=0.0)*w19; tgg2_01 = tl.load(tgb+19,mask=m,other=0.0)*w19
        w20 = sqrt2*tl.load(INVSTD_ptr+20)*amask; gg2_02 = tl.load(gb1+20,mask=m,other=0.0)*w20; tgg2_02 = tl.load(tgb+20,mask=m,other=0.0)*w20
        w21 = sqrt2*tl.load(INVSTD_ptr+21)*amask; gg2_03 = tl.load(gb1+21,mask=m,other=0.0)*w21; tgg2_03 = tl.load(tgb+21,mask=m,other=0.0)*w21
        w22 = 2.0*tl.load(INVSTD_ptr+22)*amask;   gg2_11 = tl.load(gb1+22,mask=m,other=0.0)*w22; tgg2_11 = tl.load(tgb+22,mask=m,other=0.0)*w22
        w23 = sqrt2*tl.load(INVSTD_ptr+23)*amask; gg2_12 = tl.load(gb1+23,mask=m,other=0.0)*w23; tgg2_12 = tl.load(tgb+23,mask=m,other=0.0)*w23
        w24 = sqrt2*tl.load(INVSTD_ptr+24)*amask; gg2_13 = tl.load(gb1+24,mask=m,other=0.0)*w24; tgg2_13 = tl.load(tgb+24,mask=m,other=0.0)*w24
        w25 = 2.0*tl.load(INVSTD_ptr+25)*amask;   gg2_22 = tl.load(gb1+25,mask=m,other=0.0)*w25; tgg2_22 = tl.load(tgb+25,mask=m,other=0.0)*w25
        w26 = sqrt2*tl.load(INVSTD_ptr+26)*amask; gg2_23 = tl.load(gb1+26,mask=m,other=0.0)*w26; tgg2_23 = tl.load(tgb+26,mask=m,other=0.0)*w26
        w27 = 2.0*tl.load(INVSTD_ptr+27)*amask;   gg2_33 = tl.load(gb1+27,mask=m,other=0.0)*w27; tgg2_33 = tl.load(tgb+27,mask=m,other=0.0)*w27

        dwp00 = tl.zeros([BLOCK], dtype=tl.float32); dwp01 = tl.zeros([BLOCK], dtype=tl.float32)
        dwp10 = tl.zeros([BLOCK], dtype=tl.float32); dwp11 = tl.zeros([BLOCK], dtype=tl.float32)
        dwp20 = tl.zeros([BLOCK], dtype=tl.float32); dwp21 = tl.zeros([BLOCK], dtype=tl.float32)
        dwp30 = tl.zeros([BLOCK], dtype=tl.float32); dwp31 = tl.zeros([BLOCK], dtype=tl.float32)

        da2_00 = tl.zeros([BLOCK], dtype=tl.float32); da2_01 = tl.zeros([BLOCK], dtype=tl.float32); da2_02 = tl.zeros([BLOCK], dtype=tl.float32); da2_03 = tl.zeros([BLOCK], dtype=tl.float32)
        da2_10 = tl.zeros([BLOCK], dtype=tl.float32); da2_11 = tl.zeros([BLOCK], dtype=tl.float32); da2_12 = tl.zeros([BLOCK], dtype=tl.float32); da2_13 = tl.zeros([BLOCK], dtype=tl.float32)
        da2_20 = tl.zeros([BLOCK], dtype=tl.float32); da2_21 = tl.zeros([BLOCK], dtype=tl.float32); da2_22 = tl.zeros([BLOCK], dtype=tl.float32); da2_23 = tl.zeros([BLOCK], dtype=tl.float32)
        da2_30 = tl.zeros([BLOCK], dtype=tl.float32); da2_31 = tl.zeros([BLOCK], dtype=tl.float32); da2_32 = tl.zeros([BLOCK], dtype=tl.float32); da2_33 = tl.zeros([BLOCK], dtype=tl.float32)

        for mc in range(5):
            off_m = 20 + mc * 4
            off_gr = 22 + mc * 4
            gp_m = tl.load(gpq + mc, mask=m, other=0.0)
            tgp_m = tl.load(gpq + 5 + mc, mask=m, other=0.0)
            gq_m = tl.load(gpq + 10 + mc, mask=m, other=0.0)
            tgq_m = tl.load(gpq + 15 + mc, mask=m, other=0.0)

            r0 = tl.load(mb+off_m+0,mask=m,other=0.0); r1 = tl.load(mb+off_m+1,mask=m,other=0.0); r2 = tl.load(mb+off_m+2,mask=m,other=0.0); r3 = tl.load(mb+off_m+3,mask=m,other=0.0)
            dr0 = tl.load(dmb+off_m+0,mask=m,other=0.0); dr1 = tl.load(dmb+off_m+1,mask=m,other=0.0); dr2 = tl.load(dmb+off_m+2,mask=m,other=0.0); dr3 = tl.load(dmb+off_m+3,mask=m,other=0.0)

            t0 = r0*a2_00+r1*a2_10+r2*a2_20+r3*a2_30; t1 = r0*a2_01+r1*a2_11+r2*a2_21+r3*a2_31
            t2 = r0*a2_02+r1*a2_12+r2*a2_22+r3*a2_32; t3 = r0*a2_03+r1*a2_13+r2*a2_23+r3*a2_33
            dt0 = dr0*a2_00+dr1*a2_10+dr2*a2_20+dr3*a2_30; dt1 = dr0*a2_01+dr1*a2_11+dr2*a2_21+dr3*a2_31
            dt2 = dr0*a2_02+dr1*a2_12+dr2*a2_22+dr3*a2_32; dt3 = dr0*a2_03+dr1*a2_13+dr2*a2_23+dr3*a2_33

            dwp00 += t0*tgp_m + dt0*gp_m; dwp01 += t0*tgq_m + dt0*gq_m
            dwp10 += t1*tgp_m + dt1*gp_m; dwp11 += t1*tgq_m + dt1*gq_m
            dwp20 += t2*tgp_m + dt2*gp_m; dwp21 += t2*tgq_m + dt2*gq_m
            dwp30 += t3*tgp_m + dt3*gp_m; dwp31 += t3*tgq_m + dt3*gq_m

            gt0 = gg2_00*t0+gg2_01*t1+gg2_02*t2+gg2_03*t3 + gp_m*wp_00+gq_m*wp_01
            gt1 = gg2_01*t0+gg2_11*t1+gg2_12*t2+gg2_13*t3 + gp_m*wp_10+gq_m*wp_11
            gt2 = gg2_02*t0+gg2_12*t1+gg2_22*t2+gg2_23*t3 + gp_m*wp_20+gq_m*wp_21
            gt3 = gg2_03*t0+gg2_13*t1+gg2_23*t2+gg2_33*t3 + gp_m*wp_30+gq_m*wp_31

            tgt0 = tgg2_00*t0+gg2_00*dt0 + tgg2_01*t1+gg2_01*dt1 + tgg2_02*t2+gg2_02*dt2 + tgg2_03*t3+gg2_03*dt3 + tgp_m*wp_00+tgq_m*wp_01
            tgt1 = tgg2_01*t0+gg2_01*dt0 + tgg2_11*t1+gg2_11*dt1 + tgg2_12*t2+gg2_12*dt2 + tgg2_13*t3+gg2_13*dt3 + tgp_m*wp_10+tgq_m*wp_11
            tgt2 = tgg2_02*t0+gg2_02*dt0 + tgg2_12*t1+gg2_12*dt1 + tgg2_22*t2+gg2_22*dt2 + tgg2_23*t3+gg2_23*dt3 + tgp_m*wp_20+tgq_m*wp_21
            tgt3 = tgg2_03*t0+gg2_03*dt0 + tgg2_13*t1+gg2_13*dt1 + tgg2_23*t2+gg2_23*dt2 + tgg2_33*t3+gg2_33*dt3 + tgp_m*wp_30+tgq_m*wp_31

            da2_00 += r0*tgt0 + dr0*gt0; da2_01 += r0*tgt1 + dr0*gt1; da2_02 += r0*tgt2 + dr0*gt2; da2_03 += r0*tgt3 + dr0*gt3
            da2_10 += r1*tgt0 + dr1*gt0; da2_11 += r1*tgt1 + dr1*gt1; da2_12 += r1*tgt2 + dr1*gt2; da2_13 += r1*tgt3 + dr1*gt3
            da2_20 += r2*tgt0 + dr2*gt0; da2_21 += r2*tgt1 + dr2*gt1; da2_22 += r2*tgt2 + dr2*gt2; da2_23 += r2*tgt3 + dr2*gt3
            da2_30 += r3*tgt0 + dr3*gt0; da2_31 += r3*tgt1 + dr3*gt1; da2_32 += r3*tgt2 + dr3*gt2; da2_33 += r3*tgt3 + dr3*gt3

            tgm2_0 = tgt0*a2_00+tgt1*a2_01+tgt2*a2_02+tgt3*a2_03; tgm2_1 = tgt0*a2_10+tgt1*a2_11+tgt2*a2_12+tgt3*a2_13
            tgm2_2 = tgt0*a2_20+tgt1*a2_21+tgt2*a2_22+tgt3*a2_23; tgm2_3 = tgt0*a2_30+tgt1*a2_31+tgt2*a2_32+tgt3*a2_33
            tl.store(tgo+off_m+0, (tgm2_0 - tl.load(gr1+off_gr+0,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
            tl.store(tgo+off_m+1, (tgm2_1 - tl.load(gr1+off_gr+1,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
            tl.store(tgo+off_m+2, (tgm2_2 - tl.load(gr1+off_gr+2,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)
            tl.store(tgo+off_m+3, (tgm2_3 - tl.load(gr1+off_gr+3,mask=m,other=0.0)*dot_divp)*inv_dp, mask=m)

        tl.store(po+16, da2_00, mask=m); tl.store(po+17, da2_01, mask=m); tl.store(po+18, da2_02, mask=m); tl.store(po+19, da2_03, mask=m)
        tl.store(po+20, da2_10, mask=m); tl.store(po+21, da2_11, mask=m); tl.store(po+22, da2_12, mask=m); tl.store(po+23, da2_13, mask=m)
        tl.store(po+24, da2_20, mask=m); tl.store(po+25, da2_21, mask=m); tl.store(po+26, da2_22, mask=m); tl.store(po+27, da2_23, mask=m)
        tl.store(po+28, da2_30, mask=m); tl.store(po+29, da2_31, mask=m); tl.store(po+30, da2_32, mask=m); tl.store(po+31, da2_33, mask=m)
        tl.store(po+32, dwp00, mask=m); tl.store(po+33, dwp01, mask=m)
        tl.store(po+34, dwp10, mask=m); tl.store(po+35, dwp11, mask=m)
        tl.store(po+36, dwp20, mask=m); tl.store(po+37, dwp21, mask=m)
        tl.store(po+38, dwp30, mask=m); tl.store(po+39, dwp31, mask=m)

    @triton.jit
    def _train_edge_bwd2_phi_kernel(
        BATCH_FIDS_ptr,     # [B] int32
        B_ATYPE_ptr,        # [N] int32
        GF_ptr,             # [N, 3] fp32
        G_RED1_ptr,         # [N, 42] fp32
        TG_RED_ptr,         # [N, 40] fp32
        ROW_PTR_ptr,        # [F, NAT+1] int32
        SRC_ptr,            # [F, E_MAX] int32
        PID_ptr,            # [F, E_MAX] int32
        R_ptr,              # [F, E_MAX] fp32
        INV_R_ptr,          # [F, E_MAX] fp32
        U_ptr,              # [F, E_MAX, 3] fp32
        ENV_ptr,            # [F, E_MAX] fp32
        DENV_ptr,           # [F, E_MAX] fp32
        FREQS_ptr,          # [16] fp32
        W1_G_ptr,           # [16, 32] fp32
        W1_V_ptr,           # [16, 32] fp32
        W2_ptr,             # [32, 16] fp32
        GAMMA_ptr,          # [N_PAIRS, 16] fp32
        PARTIAL_PF_G_ptr,   # [N, T_ACT, 16] fp32 OUTPUT
        EDGE_G_RAD1_ptr,    # [E_tot, 16] fp32 OUTPUT (padded full-width, cols 8..15 == 0)
        EDGE_TG_RAD_ptr,    # [E_tot, 16] fp32 OUTPUT (padded full-width, cols 8..15 == 0)
        EDGE_FWD_CACHE_ptr, # [176 * E_tot] fp32 INPUT (read when USE_EDGE_CACHE=True)
        N,
        NAT,
        E_MAX,
        B: tl.constexpr,
        T_ACT: tl.constexpr,
        BN: tl.constexpr,
        USE_EDGE_CACHE: tl.constexpr = False,
    ):
        """K12a_phi: 22-ptr 6-dot (cached) Edge 2nd-Order Phi/PairFiLM kernel (zero oh_tj_t dot, zero narrow-stride 2D store)."""
        tl.static_assert(T_ACT <= 16)
        idx = tl.program_id(0)
        if idx >= N:
            return
        b = idx // NAT
        a = idx - b * NAT
        atom_base = b * NAT
        fid = tl.load(BATCH_FIDS_ptr + b)

        gfi_x = tl.load(GF_ptr + idx * 3 + 0)
        gfi_y = tl.load(GF_ptr + idx * 3 + 1)
        gfi_z = tl.load(GF_ptr + idx * 3 + 2)

        nat_p1_i64 = tl.full((), 0, dtype=tl.int64) + (NAT + 1)
        row_off = fid.to(tl.int64) * nat_p1_i64 + a.to(tl.int64)
        lo = tl.load(ROW_PTR_ptr + row_off)
        hi = tl.load(ROW_PTR_ptr + row_off + 1)

        r8 = tl.arange(0, 8)
        r16 = tl.arange(0, 16)
        r32 = tl.arange(0, 32)
        m24 = r32[None, :] < 24
        m_ang = (r16[:, None] < 8) & (r16[None, :] < 4)

        if not USE_EDGE_CACHE:
            freqs = tl.load(FREQS_ptr + r16)
        w1_g = tl.load(W1_G_ptr + r16[:, None] * 32 + r32[None, :])
        w1_v = tl.load(W1_V_ptr + r16[:, None] * 32 + r32[None, :])
        w2 = tl.load(W2_ptr + r32[:, None] * 16 + r16[None, :])

        gr1_base = G_RED1_ptr + idx * 42
        g_r0_1 = tl.load(gr1_base + 2 + r16, mask=r16 < 8, other=0.0)
        g_rang_1 = tl.load(gr1_base + 10 + r16[:, None] * 4 + r16[None, :], mask=m_ang, other=0.0)

        tgr_base = TG_RED_ptr + idx * 40
        tg_r0 = tl.load(tgr_base + r16, mask=r16 < 8, other=0.0)
        tg_rang = tl.load(tgr_base + 8 + r16[:, None] * 4 + r16[None, :], mask=m_ang, other=0.0)

        acc_dGamma = tl.zeros([16, 16], dtype=tl.float32)
        acc_dBeta = tl.zeros([16, 16], dtype=tl.float32)

        sqrt3 = 1.7320508075688772
        half_sqrt3 = 0.8660254037844386
        lane = tl.arange(0, BN)
        e_max_i64 = tl.full((), 0, dtype=tl.int64) + E_MAX
        e_tot_i64 = e_max_i64 * B
        e_base = fid.to(tl.int64) * e_max_i64
        out_base = b.to(tl.int64) * e_max_i64

        for base in range(lo, hi, BN):
            p = base + lane
            m = p < hi
            ep = e_base + p.to(tl.int64)
            out_ep = out_base + p.to(tl.int64)
            env = tl.load(ENV_ptr + ep, mask=m, other=0.0)
            valid = m & (env > 0.0)

            j_local = tl.load(SRC_ptr + ep, mask=valid, other=0)
            j = atom_base + j_local
            pid = tl.load(PID_ptr + ep, mask=valid, other=0)
            tj = tl.load(B_ATYPE_ptr + j, mask=valid, other=0)

            inv_r = tl.load(INV_R_ptr + ep, mask=valid, other=1.0)
            ux = tl.load(U_ptr + ep * 3 + 0, mask=valid, other=0.0)
            uy = tl.load(U_ptr + ep * 3 + 1, mask=valid, other=0.0)
            uz = tl.load(U_ptr + ep * 3 + 2, mask=valid, other=0.0)
            denv_dr = tl.load(DENV_ptr + ep, mask=valid, other=0.0)

            gfj_x = tl.load(GF_ptr + j * 3 + 0, mask=valid, other=0.0)
            gfj_y = tl.load(GF_ptr + j * 3 + 1, mask=valid, other=0.0)
            gfj_z = tl.load(GF_ptr + j * 3 + 2, mask=valid, other=0.0)
            drx = gfi_x - gfj_x
            dry = gfi_y - gfj_y
            drz = gfi_z - gfj_z

            dot_r = tl.where(valid, ux * drx + uy * dry + uz * drz, 0.0)
            dux = tl.where(valid, (drx - dot_r * ux) * inv_r, 0.0)
            duy = tl.where(valid, (dry - dot_r * uy) * inv_r, 0.0)
            duz = tl.where(valid, (drz - dot_r * uz) * inv_r, 0.0)
            dot_env = denv_dr * dot_r

            off16 = out_ep[:, None] * 16 + r16[None, :]
            if USE_EDGE_CACHE:
                off32 = out_ep[:, None] * 32 + r32[None, :]
                drbf_dr = tl.load(EDGE_FWD_CACHE_ptr + 16 * e_tot_i64 + off16, mask=valid[:, None], other=0.0)
                rad = tl.load(EDGE_FWD_CACHE_ptr + 64 * e_tot_i64 + off16, mask=valid[:, None], other=0.0)
                gate = tl.load(EDGE_FWD_CACHE_ptr + 80 * e_tot_i64 + off32, mask=valid[:, None], other=0.0)
                val = tl.load(EDGE_FWD_CACHE_ptr + 112 * e_tot_i64 + off32, mask=valid[:, None], other=0.0)
                dot_rbf = drbf_dr * dot_r[:, None]
                sig_g = tl.sigmoid(gate)
                psi0 = tl.where(m24, gate * sig_g, 0.0)
                psi1 = tl.where(m24, sig_g * (1.0 + gate * (1.0 - sig_g)), 0.0)
            else:
                r = tl.load(R_ptr + ep, mask=valid, other=1.0)
                z = r[:, None] * freqs[None, :]
                is_small = tl.abs(z) < 0.05
                safe_z = tl.where(is_small, 1.0, z)
                sin_z = tl.sin(z)
                cos_z = tl.cos(z)
                inv_sz = 1.0 / safe_z
                z2 = z * z
                z4 = z2 * z2
                rbf = tl.where(
                    valid[:, None],
                    freqs[None, :] * tl.where(
                        is_small,
                        1.0 - z2 * (1.0 / 6.0) + z4 * (1.0 / 120.0) - (z4 * z2) * (1.0 / 5040.0),
                        sin_z * inv_sz,
                    ),
                    0.0,
                )
                drbf_dr = (freqs[None, :] * freqs[None, :]) * tl.where(
                    is_small,
                    z * (-1.0 / 3.0 + z2 * (1.0 / 30.0) - z4 * (1.0 / 840.0)),
                    (safe_z * cos_z - sin_z) * (inv_sz * inv_sz),
                )
                dot_rbf = tl.where(valid[:, None], drbf_dr * dot_r[:, None], 0.0)
                gate = tl.dot(rbf, w1_g, allow_tf32=False)
                val = tl.dot(rbf, w1_v, allow_tf32=False)
                sig_g = tl.sigmoid(gate)
                psi0 = tl.where(m24, gate * sig_g, 0.0)
                psi1 = tl.where(m24, sig_g * (1.0 + gate * (1.0 - sig_g)), 0.0)
                hid = psi0 * val
                rad = tl.dot(hid, w2, allow_tf32=False)

            dot_g = tl.dot(dot_rbf, w1_g, allow_tf32=False)
            dot_v = tl.dot(dot_rbf, w1_v, allow_tf32=False)
            dot_h = psi1 * val * dot_g + psi0 * dot_v
            dot_rad = tl.dot(dot_h, w2, allow_tf32=False)

            snorm = ux * ux + uy * uy + uz * uz
            b1 = ux; b2 = uy; b3 = uz
            b4 = sqrt3 * ux * uy; b5 = sqrt3 * uy * uz
            b6 = 0.5 * (3.0 * uz * uz - snorm)
            b7 = sqrt3 * ux * uz; b8 = half_sqrt3 * (ux * ux - uy * uy)

            db1 = dux; db2 = duy; db3 = duz
            db4 = sqrt3 * (dux * uy + ux * duy)
            db5 = sqrt3 * (duy * uz + uy * duz)
            db6 = 2.0 * uz * duz - ux * dux - uy * duy
            db7 = sqrt3 * (dux * uz + ux * duz)
            db8 = sqrt3 * (ux * dux - uy * duy)

            h_mat = tl.where(r16[None, :] == 0, b1[:, None],
                    tl.where(r16[None, :] == 1, b2[:, None],
                    tl.where(r16[None, :] == 2, b3[:, None],
                    tl.where(r16[None, :] == 3, b4[:, None],
                    tl.where(r16[None, :] == 4, b5[:, None],
                    tl.where(r16[None, :] == 5, b6[:, None],
                    tl.where(r16[None, :] == 6, b7[:, None],
                    tl.where(r16[None, :] == 7, b8[:, None], 0.0))))))))
            dh_mat = tl.where(r16[None, :] == 0, db1[:, None],
                     tl.where(r16[None, :] == 1, db2[:, None],
                     tl.where(r16[None, :] == 2, db3[:, None],
                     tl.where(r16[None, :] == 3, db4[:, None],
                     tl.where(r16[None, :] == 4, db5[:, None],
                     tl.where(r16[None, :] == 5, db6[:, None],
                     tl.where(r16[None, :] == 6, db7[:, None],
                     tl.where(r16[None, :] == 7, db8[:, None], 0.0))))))))

            h_ang1 = tl.dot(h_mat, g_rang_1, allow_tf32=False)
            g_phi1 = tl.where(valid[:, None], g_r0_1[None, :] + env[:, None] * h_ang1, 0.0)

            h_ang_tg = tl.dot(h_mat, tg_rang, allow_tf32=False)
            h_ang_dot = dot_env[:, None] * h_ang1 + env[:, None] * tl.dot(dh_mat, g_rang_1, allow_tf32=False)
            tg_phi = tl.where(valid[:, None], tg_r0[None, :] + env[:, None] * h_ang_tg + h_ang_dot, 0.0)

            dg_edge = tg_phi * (env[:, None] * rad) + g_phi1 * (dot_env[:, None] * rad + env[:, None] * dot_rad)
            db_edge = tg_phi * env[:, None] + g_phi1 * dot_env[:, None]
            for t_idx in range(0, T_ACT):
                sel_t = valid & (tj == t_idx)
                dg_t = tl.sum(tl.where(sel_t[:, None], dg_edge, 0.0), axis=0)
                db_t = tl.sum(tl.where(sel_t[:, None], db_edge, 0.0), axis=0)
                row_m = r16[:, None] == t_idx
                acc_dGamma = tl.where(row_m, acc_dGamma + dg_t[None, :], acc_dGamma)
                acc_dBeta = tl.where(row_m, acc_dBeta + db_t[None, :], acc_dBeta)

            sc = tl.load(GAMMA_ptr + pid[:, None] * 16 + r16[None, :], mask=valid[:, None], other=0.0)
            g_rad1 = tl.where(valid[:, None], (env[:, None] * sc) * g_phi1, 0.0)
            tg_rad = tl.where(valid[:, None], sc * (env[:, None] * tg_phi + dot_env[:, None] * g_phi1), 0.0)

            # Full-width [BN, 16] stores into [E_tot, 16] (cols 8..15 are 0.0; zero column mask / aliasing!)
            tl.store(EDGE_G_RAD1_ptr + off16, g_rad1, mask=m[:, None])
            tl.store(EDGE_TG_RAD_ptr + off16, tg_rad, mask=m[:, None])

        pf_base = PARTIAL_PF_G_ptr + idx * (T_ACT * 16)
        for t_idx in range(0, T_ACT):
            dg_row16 = tl.sum(tl.where(r16[:, None] == t_idx, acc_dGamma, 0.0), axis=0)
            db_row16 = tl.sum(tl.where(r16[:, None] == t_idx, acc_dBeta, 0.0), axis=0)
            dg8 = tl.sum(tl.where(r16[:, None] == r8[None, :], dg_row16[:, None], 0.0), axis=0)
            db8 = tl.sum(tl.where(r16[:, None] == r8[None, :], db_row16[:, None], 0.0), axis=0)
            tl.store(pf_base + t_idx * 16 + r8, dg8)
            tl.store(pf_base + t_idx * 16 + 8 + r8, db8)

    @triton.jit
    def _train_edge_bwd2_rad_w2_kernel(
        BATCH_FIDS_ptr,     # [B] int32
        GF_ptr,             # [N, 3] fp32
        ROW_PTR_ptr,        # [F, NAT+1] int32
        SRC_ptr,            # [F, E_MAX] int32
        R_ptr,              # [F, E_MAX] fp32
        U_ptr,              # [F, E_MAX, 3] fp32
        ENV_ptr,            # [F, E_MAX] fp32
        FREQS_ptr,          # [16] fp32
        W1_G_ptr,           # [16, 32] fp32
        W1_V_ptr,           # [16, 32] fp32
        W2_ptr,             # [32, 16] fp32
        EDGE_G_RAD1_ptr,    # [E_tot, 16] fp32 INPUT
        EDGE_TG_RAD_ptr,    # [E_tot, 16] fp32 INPUT
        PARTIAL_RAD_G_ptr,  # [N, 1552] fp32 OUTPUT (writes dWr2[32,16] at 1040..1551)
        EDGE_G_PRE_G_ptr,   # [E_tot, 32] fp32 OUTPUT (padded full-width, cols 24..31 == 0)
        EDGE_G_PRE_V_ptr,   # [E_tot, 32] fp32 OUTPUT
        EDGE_TG_PRE_G_ptr,  # [E_tot, 32] fp32 OUTPUT
        EDGE_TG_PRE_V_ptr,  # [E_tot, 32] fp32 OUTPUT
        EDGE_FWD_CACHE_ptr, # [176 * E_tot] fp32 INPUT (read when USE_EDGE_CACHE=True)
        N,
        NAT,
        E_MAX,
        B: tl.constexpr,
        BN: tl.constexpr,
        USE_EDGE_CACHE: tl.constexpr = False,
    ):
        """K12b_w2: 19-ptr 6-dot (cached) Radial Layer-2 + SwiGLU 2nd-Order Backward -> PARTIAL_RAD_G[1040:1552] + EDGE_*_PRE."""
        idx = tl.program_id(0)
        if idx >= N:
            return
        b = idx // NAT
        a = idx - b * NAT
        atom_base = b * NAT
        fid = tl.load(BATCH_FIDS_ptr + b)

        gfi_x = tl.load(GF_ptr + idx * 3 + 0)
        gfi_y = tl.load(GF_ptr + idx * 3 + 1)
        gfi_z = tl.load(GF_ptr + idx * 3 + 2)

        nat_p1_i64 = tl.full((), 0, dtype=tl.int64) + (NAT + 1)
        row_off = fid.to(tl.int64) * nat_p1_i64 + a.to(tl.int64)
        lo = tl.load(ROW_PTR_ptr + row_off)
        hi = tl.load(ROW_PTR_ptr + row_off + 1)

        r16 = tl.arange(0, 16)
        r32 = tl.arange(0, 32)
        m24 = r32[None, :] < 24

        if not USE_EDGE_CACHE:
            freqs = tl.load(FREQS_ptr + r16)
        w1_g = tl.load(W1_G_ptr + r16[:, None] * 32 + r32[None, :])
        w1_v = tl.load(W1_V_ptr + r16[:, None] * 32 + r32[None, :])
        w2_t = tl.trans(tl.load(W2_ptr + r32[:, None] * 16 + r16[None, :]))

        acc_dWr2 = tl.zeros([32, 16], dtype=tl.float32)

        lane = tl.arange(0, BN)
        e_max_i64 = tl.full((), 0, dtype=tl.int64) + E_MAX
        e_tot_i64 = e_max_i64 * B
        e_base = fid.to(tl.int64) * e_max_i64
        out_base = b.to(tl.int64) * e_max_i64

        for base in range(lo, hi, BN):
            p = base + lane
            m = p < hi
            ep = e_base + p.to(tl.int64)
            out_ep = out_base + p.to(tl.int64)
            env = tl.load(ENV_ptr + ep, mask=m, other=0.0)
            valid = m & (env > 0.0)

            j_local = tl.load(SRC_ptr + ep, mask=valid, other=0)
            j = atom_base + j_local
            ux = tl.load(U_ptr + ep * 3 + 0, mask=valid, other=0.0)
            uy = tl.load(U_ptr + ep * 3 + 1, mask=valid, other=0.0)
            uz = tl.load(U_ptr + ep * 3 + 2, mask=valid, other=0.0)
            gfj_x = tl.load(GF_ptr + j * 3 + 0, mask=valid, other=0.0)
            gfj_y = tl.load(GF_ptr + j * 3 + 1, mask=valid, other=0.0)
            gfj_z = tl.load(GF_ptr + j * 3 + 2, mask=valid, other=0.0)
            dot_r = tl.where(valid, ux * (gfi_x - gfj_x) + uy * (gfi_y - gfj_y) + uz * (gfi_z - gfj_z), 0.0)

            off16 = out_ep[:, None] * 16 + r16[None, :]
            off32 = out_ep[:, None] * 32 + r32[None, :]
            if USE_EDGE_CACHE:
                drbf_dr = tl.load(EDGE_FWD_CACHE_ptr + 16 * e_tot_i64 + off16, mask=valid[:, None], other=0.0)
                gate = tl.load(EDGE_FWD_CACHE_ptr + 80 * e_tot_i64 + off32, mask=valid[:, None], other=0.0)
                val = tl.load(EDGE_FWD_CACHE_ptr + 112 * e_tot_i64 + off32, mask=valid[:, None], other=0.0)
                hid = tl.load(EDGE_FWD_CACHE_ptr + 144 * e_tot_i64 + off32, mask=valid[:, None], other=0.0)
                dot_rbf = drbf_dr * dot_r[:, None]
                sig_g = tl.sigmoid(gate)
                psi0 = tl.where(m24, gate * sig_g, 0.0)
                psi1 = tl.where(m24, sig_g * (1.0 + gate * (1.0 - sig_g)), 0.0)
                psi2 = tl.where(m24, sig_g * (1.0 - sig_g) * (2.0 + gate * (1.0 - 2.0 * sig_g)), 0.0)
            else:
                r = tl.load(R_ptr + ep, mask=valid, other=1.0)
                z = r[:, None] * freqs[None, :]
                is_small = tl.abs(z) < 0.05
                safe_z = tl.where(is_small, 1.0, z)
                sin_z = tl.sin(z)
                cos_z = tl.cos(z)
                inv_sz = 1.0 / safe_z
                z2 = z * z
                z4 = z2 * z2
                rbf = tl.where(
                    valid[:, None],
                    freqs[None, :] * tl.where(
                        is_small,
                        1.0 - z2 * (1.0 / 6.0) + z4 * (1.0 / 120.0) - (z4 * z2) * (1.0 / 5040.0),
                        sin_z * inv_sz,
                    ),
                    0.0,
                )
                drbf_dr = (freqs[None, :] * freqs[None, :]) * tl.where(
                    is_small,
                    z * (-1.0 / 3.0 + z2 * (1.0 / 30.0) - z4 * (1.0 / 840.0)),
                    (safe_z * cos_z - sin_z) * (inv_sz * inv_sz),
                )
                dot_rbf = tl.where(valid[:, None], drbf_dr * dot_r[:, None], 0.0)
                gate = tl.dot(rbf, w1_g, allow_tf32=False)
                val = tl.dot(rbf, w1_v, allow_tf32=False)
                sig_g = tl.sigmoid(gate)
                psi0 = tl.where(m24, gate * sig_g, 0.0)
                psi1 = tl.where(m24, sig_g * (1.0 + gate * (1.0 - sig_g)), 0.0)
                psi2 = tl.where(m24, sig_g * (1.0 - sig_g) * (2.0 + gate * (1.0 - 2.0 * sig_g)), 0.0)
                hid = psi0 * val

            dot_g = tl.dot(dot_rbf, w1_g, allow_tf32=False)
            dot_v = tl.dot(dot_rbf, w1_v, allow_tf32=False)
            dot_h = psi1 * val * dot_g + psi0 * dot_v

            g_rad1 = tl.load(EDGE_G_RAD1_ptr + off16, mask=valid[:, None], other=0.0)
            tg_rad = tl.load(EDGE_TG_RAD_ptr + off16, mask=valid[:, None], other=0.0)

            acc_dWr2 += tl.dot(tl.trans(hid), tg_rad, allow_tf32=False) + tl.dot(tl.trans(dot_h), g_rad1, allow_tf32=False)
            g_h1 = tl.dot(g_rad1, w2_t, allow_tf32=False)
            tg_h = tl.dot(tg_rad, w2_t, allow_tf32=False)

            g_v1 = tl.where(valid[:, None], g_h1 * psi0, 0.0)
            g_g1 = tl.where(valid[:, None], g_h1 * val * psi1, 0.0)
            tg_v = tl.where(valid[:, None], tg_h * psi0 + g_h1 * psi1 * dot_g, 0.0)
            tg_g = tl.where(valid[:, None], tg_h * val * psi1 + g_h1 * (psi2 * val * dot_g + psi1 * dot_v), 0.0)

            tl.store(EDGE_G_PRE_G_ptr + off32, g_g1, mask=m[:, None])
            tl.store(EDGE_G_PRE_V_ptr + off32, g_v1, mask=m[:, None])
            tl.store(EDGE_TG_PRE_G_ptr + off32, tg_g, mask=m[:, None])
            tl.store(EDGE_TG_PRE_V_ptr + off32, tg_v, mask=m[:, None])

        pr = PARTIAL_RAD_G_ptr + idx.to(tl.int64) * 1552
        tl.store(pr + 1040 + r32[:, None] * 16 + r16[None, :], acc_dWr2)

    @triton.jit
    def _train_edge_bwd2_rad_w1_freqs_kernel(
        BATCH_FIDS_ptr,     # [B] int32
        GF_ptr,             # [N, 3] fp32
        ROW_PTR_ptr,        # [F, NAT+1] int32
        SRC_ptr,            # [F, E_MAX] int32
        R_ptr,              # [F, E_MAX] fp32
        U_ptr,              # [F, E_MAX, 3] fp32
        ENV_ptr,            # [F, E_MAX] fp32
        FREQS_ptr,          # [16] fp32
        W1_G_ptr,           # [16, 32] fp32
        W1_V_ptr,           # [16, 32] fp32
        EDGE_G_PRE_G_ptr,   # [E_tot, 32] fp32 INPUT
        EDGE_G_PRE_V_ptr,   # [E_tot, 32] fp32 INPUT
        EDGE_TG_PRE_G_ptr,  # [E_tot, 32] fp32 INPUT
        EDGE_TG_PRE_V_ptr,  # [E_tot, 32] fp32 INPUT
        PARTIAL_RAD_G_ptr,  # [N, 1552] fp32 OUTPUT (writes dfreqs[16], dWr1_g[16,32], dWr1_v[16,32])
        EDGE_FWD_CACHE_ptr, # [176 * E_tot] fp32 INPUT (read when USE_EDGE_CACHE=True)
        N,
        NAT,
        E_MAX,
        B: tl.constexpr,
        BN: tl.constexpr,
        USE_EDGE_CACHE: tl.constexpr = False,
    ):
        """K12c_w1_freqs: 16-ptr 8-dot Radial Layer-1 + FP64 dfreqs -> PARTIAL_RAD_G[0:1040]."""
        idx = tl.program_id(0)
        if idx >= N:
            return
        b = idx // NAT
        a = idx - b * NAT
        atom_base = b * NAT
        fid = tl.load(BATCH_FIDS_ptr + b)

        gfi_x = tl.load(GF_ptr + idx * 3 + 0)
        gfi_y = tl.load(GF_ptr + idx * 3 + 1)
        gfi_z = tl.load(GF_ptr + idx * 3 + 2)

        nat_p1_i64 = tl.full((), 0, dtype=tl.int64) + (NAT + 1)
        row_off = fid.to(tl.int64) * nat_p1_i64 + a.to(tl.int64)
        lo = tl.load(ROW_PTR_ptr + row_off)
        hi = tl.load(ROW_PTR_ptr + row_off + 1)

        r16 = tl.arange(0, 16)
        r32 = tl.arange(0, 32)

        if not USE_EDGE_CACHE:
            freqs = tl.load(FREQS_ptr + r16)
        w1_g_t = tl.trans(tl.load(W1_G_ptr + r16[:, None] * 32 + r32[None, :]))
        w1_v_t = tl.trans(tl.load(W1_V_ptr + r16[:, None] * 32 + r32[None, :]))

        acc_dfreqs = tl.zeros([16], dtype=tl.float64)
        acc_dWr1_g = tl.zeros([16, 32], dtype=tl.float32)
        acc_dWr1_v = tl.zeros([16, 32], dtype=tl.float32)

        lane = tl.arange(0, BN)
        e_max_i64 = tl.full((), 0, dtype=tl.int64) + E_MAX
        e_tot_i64 = e_max_i64 * B
        e_base = fid.to(tl.int64) * e_max_i64
        out_base = b.to(tl.int64) * e_max_i64

        for base in range(lo, hi, BN):
            p = base + lane
            m = p < hi
            ep = e_base + p.to(tl.int64)
            out_ep = out_base + p.to(tl.int64)
            env = tl.load(ENV_ptr + ep, mask=m, other=0.0)
            valid = m & (env > 0.0)

            j_local = tl.load(SRC_ptr + ep, mask=valid, other=0)
            j = atom_base + j_local
            ux = tl.load(U_ptr + ep * 3 + 0, mask=valid, other=0.0)
            uy = tl.load(U_ptr + ep * 3 + 1, mask=valid, other=0.0)
            uz = tl.load(U_ptr + ep * 3 + 2, mask=valid, other=0.0)
            gfj_x = tl.load(GF_ptr + j * 3 + 0, mask=valid, other=0.0)
            gfj_y = tl.load(GF_ptr + j * 3 + 1, mask=valid, other=0.0)
            gfj_z = tl.load(GF_ptr + j * 3 + 2, mask=valid, other=0.0)
            dot_r = tl.where(valid, ux * (gfi_x - gfj_x) + uy * (gfi_y - gfj_y) + uz * (gfi_z - gfj_z), 0.0)

            off16 = out_ep[:, None] * 16 + r16[None, :]
            off32 = out_ep[:, None] * 32 + r32[None, :]
            if USE_EDGE_CACHE:
                rbf = tl.load(EDGE_FWD_CACHE_ptr + off16, mask=valid[:, None], other=0.0)
                drbf_dr = tl.load(EDGE_FWD_CACHE_ptr + 16 * e_tot_i64 + off16, mask=valid[:, None], other=0.0)
                cos_z = tl.load(EDGE_FWD_CACHE_ptr + 32 * e_tot_i64 + off16, mask=valid[:, None], other=0.0)
                fsin_z = tl.load(EDGE_FWD_CACHE_ptr + 48 * e_tot_i64 + off16, mask=valid[:, None], other=0.0)
                dot_rbf = drbf_dr * dot_r[:, None]
            else:
                r = tl.load(R_ptr + ep, mask=valid, other=1.0)
                z = r[:, None] * freqs[None, :]
                is_small = tl.abs(z) < 0.05
                safe_z = tl.where(is_small, 1.0, z)
                sin_z = tl.sin(z)
                cos_z = tl.cos(z)
                inv_sz = 1.0 / safe_z
                z2 = z * z
                z4 = z2 * z2
                rbf = tl.where(
                    valid[:, None],
                    freqs[None, :] * tl.where(
                        is_small,
                        1.0 - z2 * (1.0 / 6.0) + z4 * (1.0 / 120.0) - (z4 * z2) * (1.0 / 5040.0),
                        sin_z * inv_sz,
                    ),
                    0.0,
                )
                drbf_dr = (freqs[None, :] * freqs[None, :]) * tl.where(
                    is_small,
                    z * (-1.0 / 3.0 + z2 * (1.0 / 30.0) - z4 * (1.0 / 840.0)),
                    (safe_z * cos_z - sin_z) * (inv_sz * inv_sz),
                )
                dot_rbf = tl.where(valid[:, None], drbf_dr * dot_r[:, None], 0.0)
                fsin_z = freqs[None, :] * sin_z

            g_g1 = tl.load(EDGE_G_PRE_G_ptr + off32, mask=valid[:, None], other=0.0)
            g_v1 = tl.load(EDGE_G_PRE_V_ptr + off32, mask=valid[:, None], other=0.0)
            tg_g = tl.load(EDGE_TG_PRE_G_ptr + off32, mask=valid[:, None], other=0.0)
            tg_v = tl.load(EDGE_TG_PRE_V_ptr + off32, mask=valid[:, None], other=0.0)

            rbf_t = tl.trans(rbf)
            drbf_t = tl.trans(dot_rbf)
            acc_dWr1_g += tl.dot(rbf_t, tg_g, allow_tf32=False) + tl.dot(drbf_t, g_g1, allow_tf32=False)
            acc_dWr1_v += tl.dot(rbf_t, tg_v, allow_tf32=False) + tl.dot(drbf_t, g_v1, allow_tf32=False)

            g_rbf1 = tl.dot(g_g1, w1_g_t, allow_tf32=False) + tl.dot(g_v1, w1_v_t, allow_tf32=False)
            tg_rbf = tl.dot(tg_g, w1_g_t, allow_tf32=False) + tl.dot(tg_v, w1_v_t, allow_tf32=False)

            tg64 = tg_rbf.to(tl.float64)
            cz64 = cos_z.to(tl.float64)
            gr64 = g_rbf1.to(tl.float64)
            fsz64 = fsin_z.to(tl.float64)
            dr64 = dot_r[:, None].to(tl.float64)
            acc_dfreqs += tl.sum(tl.where(valid[:, None], tg64 * cz64 - gr64 * (fsz64 * dr64), 0.0), axis=0)

        pr = PARTIAL_RAD_G_ptr + idx.to(tl.int64) * 1552
        tl.store(pr + r16, acc_dfreqs.to(tl.float32))
        tl.store(pr + 16 + r16[:, None] * 32 + r32[None, :], acc_dWr1_g)
        tl.store(pr + 528 + r16[:, None] * 32 + r32[None, :], acc_dWr1_v)

    # ==========================================================================
    # Track 1 Turbo: 32x32-Tiled Zero-OOM Pure-Triton FittingNet (33 -> 14 launches!)
    # ==========================================================================
    @triton.jit
    def _fit_fwd_tiled32_kernel(
        X_ptr,        # [N, K_DIM] fp32
        W_ptr,        # [K_DIM, 96] fp32
        B_ptr,        # [96] fp32
        H_PREV_ptr,   # [N, 96] fp32 (read when HAS_RES=True)
        B_AMASK_ptr,  # [N] fp32
        H_OUT_ptr,    # [N, 96] fp32 OUTPUT
        S1_OUT_ptr,   # [N, 96] fp32 OUTPUT
        S2_OUT_ptr,   # [N, 96] fp32 OUTPUT (written when SAVE_S2=True)
        N,
        K_DIM: tl.constexpr,
        HAS_RES: tl.constexpr,
        SAVE_S2: tl.constexpr,
    ):
        """F0/F1/F2: 8-ptr 1-dot 32x32-tiled Linear + SiLU (+ Residual), grid=(cdiv(N,32), 3)."""
        pid_m = tl.program_id(0)
        pid_j = tl.program_id(1)
        r32 = tl.arange(0, 32)
        rows = pid_m * 32 + r32
        m_row = rows < N
        cj = pid_j * 32 + r32
        rows64 = rows.to(tl.int64)

        b_vec = tl.load(B_ptr + cj)
        acc = tl.zeros([32, 32], dtype=tl.float32) + b_vec[None, :]
        for k_blk in range(0, 3):
            ck = k_blk * 32 + r32
            mk = ck < K_DIM
            x_tile = tl.load(X_ptr + rows64[:, None] * K_DIM + ck[None, :], mask=m_row[:, None] & mk[None, :], other=0.0)
            w_tile = tl.load(W_ptr + ck[:, None] * 96 + cj[None, :], mask=mk[:, None], other=0.0)
            acc += tl.dot(x_tile, w_tile, allow_tf32=False)

        amask = tl.load(B_AMASK_ptr + rows, mask=m_row, other=0.0)
        sig = tl.sigmoid(acc)
        h = (acc * sig) * amask[:, None]
        off_out = rows64[:, None] * 96 + cj[None, :]
        if HAS_RES:
            h = h + tl.load(H_PREV_ptr + off_out, mask=m_row[:, None], other=0.0)
        s1 = sig * (1.0 + acc * (1.0 - sig))
        tl.store(H_OUT_ptr + off_out, h, mask=m_row[:, None])
        tl.store(S1_OUT_ptr + off_out, s1, mask=m_row[:, None])
        if SAVE_S2:
            s2 = sig * (1.0 - sig) * (2.0 + acc * (1.0 - 2.0 * sig))
            tl.store(S2_OUT_ptr + off_out, s2, mask=m_row[:, None])

    @triton.jit
    def _fit_top_bwd1_fused_kernel(
        H2_ptr,       # [N, 96] fp32
        W3_ptr,       # [96] fp32
        B3_ptr,       # [1] fp32
        B_ATYPE_ptr,  # [N] int32
        B_AMASK_ptr,  # [N] fp32
        OUT_BIAS_ptr, # [T_ACT] fp64
        S2_1_ptr,     # [N, 96] fp32
        ATOM_E_ptr,   # [N] fp64 OUTPUT
        GH2_ptr,      # [N, 96] fp32 OUTPUT
        GZ2_ptr,      # [N, 96] fp32 OUTPUT
        N,
        BM: tl.constexpr,
    ):
        """FH: 10-ptr 0-dot fused H2@W3 + b3 + out_bias -> ATOM_E, GH2, GZ2."""
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        m_row = rows < N
        rows64 = rows.to(tl.int64)
        c128 = tl.arange(0, 128)
        m96 = c128 < 96
        m_rc = m_row[:, None] & m96[None, :]

        w3 = tl.load(W3_ptr + c128, mask=m96, other=0.0)
        b3 = tl.load(B3_ptr)
        h2 = tl.load(H2_ptr + rows64[:, None] * 96 + c128[None, :], mask=m_rc, other=0.0)
        y = tl.sum(h2 * w3[None, :], axis=1) + b3

        ti = tl.load(B_ATYPE_ptr + rows, mask=m_row, other=0)
        amask = tl.load(B_AMASK_ptr + rows, mask=m_row, other=0.0)
        ob = tl.load(OUT_BIAS_ptr + ti, mask=m_row & (amask > 0.0), other=0.0)
        tl.store(ATOM_E_ptr + rows, (y.to(tl.float64) + ob) * amask.to(tl.float64), mask=m_row)

        s2_1 = tl.load(S2_1_ptr + rows64[:, None] * 96 + c128[None, :], mask=m_rc, other=0.0)
        gh2 = w3[None, :] * amask[:, None]
        gz2 = gh2 * s2_1
        tl.store(GH2_ptr + rows64[:, None] * 96 + c128[None, :], gh2, mask=m_rc)
        tl.store(GZ2_ptr + rows64[:, None] * 96 + c128[None, :], gz2, mask=m_rc)

    @triton.jit
    def _fit_bwd1_tiled32_kernel(
        GZ_IN_ptr,    # [N, 96] fp32
        W_ptr,        # [OUT_DIM, 96] fp32
        GH_RES_ptr,   # [N, 96] fp32 (read when not IS_L0)
        S1_ptr,       # [N, 96] fp32 (read when not IS_L0)
        GH_OUT_ptr,   # [N, OUT_DIM] fp32 OUTPUT (G_DESC1 when IS_L0)
        GZ_OUT_ptr,   # [N, 96] fp32 OUTPUT (written when not IS_L0)
        N,
        OUT_DIM: tl.constexpr,
        IS_L0: tl.constexpr,
    ):
        """B2/B1/B0: 6-ptr 1-dot 32x32-tiled Bwd1 GZ@W^T (+ residual + *S1), grid=(cdiv(N,32), 3)."""
        pid_m = tl.program_id(0)
        pid_j = tl.program_id(1)
        r32 = tl.arange(0, 32)
        rows = pid_m * 32 + r32
        m_row = rows < N
        cj = pid_j * 32 + r32
        mj = cj < OUT_DIM
        rows64 = rows.to(tl.int64)

        acc = tl.zeros([32, 32], dtype=tl.float32)
        for k_blk in range(0, 3):
            ck = k_blk * 32 + r32
            gz_tile = tl.load(GZ_IN_ptr + rows64[:, None] * 96 + ck[None, :], mask=m_row[:, None], other=0.0)
            w_tile = tl.load(W_ptr + cj[:, None] * 96 + ck[None, :], mask=mj[:, None], other=0.0)
            acc += tl.dot(gz_tile, tl.trans(w_tile), allow_tf32=False)

        if IS_L0:
            tl.store(GH_OUT_ptr + rows64[:, None] * OUT_DIM + cj[None, :], acc, mask=m_row[:, None] & mj[None, :])
        else:
            off_out = rows64[:, None] * 96 + cj[None, :]
            gh = acc + tl.load(GH_RES_ptr + off_out, mask=m_row[:, None], other=0.0)
            s1 = tl.load(S1_ptr + off_out, mask=m_row[:, None], other=0.0)
            tl.store(GH_OUT_ptr + off_out, gh, mask=m_row[:, None])
            tl.store(GZ_OUT_ptr + off_out, gh * s1, mask=m_row[:, None])

    @triton.jit
    def _fit_jvp_tiled32_kernel(
        DX_ptr,        # [N, K_DIM] fp32
        W_ptr,         # [K_DIM, 96] fp32
        DH_PREV_ptr,   # [N, 96] fp32 (read when HAS_RES=True)
        B_AMASK_ptr,   # [N] fp32 (read when MASK_IN or DO_TGZ2)
        S1_ptr,        # [N, 96] fp32
        S2_ptr,        # [N, 96] fp32 (read when DO_TGZ2=True)
        GE_ptr,        # [B] fp32 (read when DO_TGZ2=True)
        W3_ptr,        # [96] fp32 (read when DO_TGZ2=True)
        GH2_ptr,       # [N, 96] fp32 (read when DO_TGZ2=True)
        DZ_OUT_ptr,    # [N, 96] fp32 OUTPUT (written when not DO_TGZ2)
        DH_OUT_ptr,    # [N, 96] fp32 OUTPUT
        TGH2_OUT_ptr,  # [N, 96] fp32 OUTPUT (written when DO_TGZ2=True)
        TGZ2_OUT_ptr,  # [N, 96] fp32 OUTPUT (written when DO_TGZ2=True)
        N,
        NAT,
        K_DIM: tl.constexpr,
        MASK_IN: tl.constexpr,
        HAS_RES: tl.constexpr,
        DO_TGZ2: tl.constexpr,
    ):
        """J0/J1/J2+TGZ2: 13-ptr 1-dot 32x32-tiled Fitting JVP (+ fused top TGZ2 on L2), grid=(cdiv(N,32), 3)."""
        pid_m = tl.program_id(0)
        pid_j = tl.program_id(1)
        r32 = tl.arange(0, 32)
        rows = pid_m * 32 + r32
        m_row = rows < N
        cj = pid_j * 32 + r32
        rows64 = rows.to(tl.int64)

        if MASK_IN or DO_TGZ2:
            amask = tl.load(B_AMASK_ptr + rows, mask=m_row, other=0.0)

        acc = tl.zeros([32, 32], dtype=tl.float32)
        for k_blk in range(0, 3):
            ck = k_blk * 32 + r32
            mk = ck < K_DIM
            dx_tile = tl.load(DX_ptr + rows64[:, None] * K_DIM + ck[None, :], mask=m_row[:, None] & mk[None, :], other=0.0)
            if MASK_IN:
                dx_tile = dx_tile * amask[:, None]
            w_tile = tl.load(W_ptr + ck[:, None] * 96 + cj[None, :], mask=mk[:, None], other=0.0)
            acc += tl.dot(dx_tile, w_tile, allow_tf32=False)

        off_out = rows64[:, None] * 96 + cj[None, :]
        s1 = tl.load(S1_ptr + off_out, mask=m_row[:, None], other=0.0)
        dh = s1 * acc
        if HAS_RES:
            dh = dh + tl.load(DH_PREV_ptr + off_out, mask=m_row[:, None], other=0.0)
        tl.store(DH_OUT_ptr + off_out, dh, mask=m_row[:, None])

        if DO_TGZ2:
            b_idx = rows // NAT
            gE_i = tl.load(GE_ptr + b_idx, mask=m_row, other=0.0) * amask
            w3 = tl.load(W3_ptr + cj)
            gh2 = tl.load(GH2_ptr + off_out, mask=m_row[:, None], other=0.0)
            s2 = tl.load(S2_ptr + off_out, mask=m_row[:, None], other=0.0)
            tgh2 = gE_i[:, None] * w3[None, :]
            tgz2 = tgh2 * s1 + gh2 * s2 * acc
            tl.store(TGH2_OUT_ptr + off_out, tgh2, mask=m_row[:, None])
            tl.store(TGZ2_OUT_ptr + off_out, tgz2, mask=m_row[:, None])
        else:
            tl.store(DZ_OUT_ptr + off_out, acc, mask=m_row[:, None])

    @triton.jit
    def _fit_bwd2_tiled32_kernel(
        TGZ_IN_ptr,   # [N, 96] fp32
        W_ptr,        # [OUT_DIM, 96] fp32
        TGH_RES_ptr,  # [N, 96] fp32 (read when not IS_L0)
        GH_ptr,       # [N, 96] fp32 (read when not IS_L0)
        S1_ptr,       # [N, 96] fp32 (read when not IS_L0)
        S2_ptr,       # [N, 96] fp32 (read when not IS_L0)
        DZ_ptr,       # [N, 96] fp32 (read when not IS_L0)
        TGH_OUT_ptr,  # [N, OUT_DIM] fp32 OUTPUT (TG_DESC when IS_L0)
        TGZ_OUT_ptr,  # [N, 96] fp32 OUTPUT (written when not IS_L0)
        N,
        OUT_DIM: tl.constexpr,
        IS_L0: tl.constexpr,
    ):
        """T2/T1/T0: 9-ptr 1-dot 32x32-tiled Fitting Bwd2 TGZ@W^T (+ residual + curvature), grid=(cdiv(N,32), 3)."""
        pid_m = tl.program_id(0)
        pid_j = tl.program_id(1)
        r32 = tl.arange(0, 32)
        rows = pid_m * 32 + r32
        m_row = rows < N
        cj = pid_j * 32 + r32
        mj = cj < OUT_DIM
        rows64 = rows.to(tl.int64)

        acc = tl.zeros([32, 32], dtype=tl.float32)
        for k_blk in range(0, 3):
            ck = k_blk * 32 + r32
            tgz_tile = tl.load(TGZ_IN_ptr + rows64[:, None] * 96 + ck[None, :], mask=m_row[:, None], other=0.0)
            w_tile = tl.load(W_ptr + cj[:, None] * 96 + ck[None, :], mask=mj[:, None], other=0.0)
            acc += tl.dot(tgz_tile, tl.trans(w_tile), allow_tf32=False)

        if IS_L0:
            tl.store(TGH_OUT_ptr + rows64[:, None] * OUT_DIM + cj[None, :], acc, mask=m_row[:, None] & mj[None, :])
        else:
            off_out = rows64[:, None] * 96 + cj[None, :]
            tgh = acc + tl.load(TGH_RES_ptr + off_out, mask=m_row[:, None], other=0.0)
            gh = tl.load(GH_ptr + off_out, mask=m_row[:, None], other=0.0)
            s1 = tl.load(S1_ptr + off_out, mask=m_row[:, None], other=0.0)
            s2 = tl.load(S2_ptr + off_out, mask=m_row[:, None], other=0.0)
            dz = tl.load(DZ_ptr + off_out, mask=m_row[:, None], other=0.0)
            tgz = tgh * s1 + gh * s2 * dz
            tl.store(TGH_OUT_ptr + off_out, tgh, mask=m_row[:, None])
            tl.store(TGZ_OUT_ptr + off_out, tgz, mask=m_row[:, None])


# ==============================================================================
# Workspace & Per-System / Merged-Pool MUSAGraph Runner
# ==============================================================================

@dataclass
class _GraphSlot:
    """Static workspace and optional captured MUSAGraph for one system (or merged A08 pool)."""
    is_merged: bool
    source: Union[GPUStaticSystem, GPUMergedPaddedPool]
    B: int
    nat: int
    N: int
    e_max: int
    frame_sched_gpu: torch.Tensor       # [NUM_STEPS, B] int32
    batch_fids: torch.Tensor            # [B] int32
    # Per-atom batch metadata & intermediates
    b_atype: torch.Tensor               # [N] int32
    b_amask: torch.Tensor               # [N] fp32
    b_div0: torch.Tensor                # [N] fp32
    b_divp: torch.Tensor                # [N] fp32
    m_buf: torch.Tensor                 # [N, 40] fp32
    desc: torch.Tensor                  # [N, 70] fp32
    atom_e: torch.Tensor                # [N] fp64
    g_desc1: torch.Tensor               # [N, 70] fp32
    z0: torch.Tensor                    # [N, 96] fp32
    z1: torch.Tensor                    # [N, 96] fp32
    z2: torch.Tensor                    # [N, 96] fp32
    g_red1: torch.Tensor                # [N, 42] fp32
    f_pred: torch.Tensor                # [N, 3] fp32
    gE: torch.Tensor                    # [B] fp32
    gF: torch.Tensor                    # [N, 3] fp32
    dot_div: torch.Tensor               # [N, 2] fp32
    dot_m: torch.Tensor                 # [N, 40] fp32
    dot_desc: torch.Tensor              # [N, 70] fp32
    tg_desc: torch.Tensor               # [N, 70] fp32
    h0: torch.Tensor                    # [N, 96] fp32
    h1: torch.Tensor                    # [N, 96] fp32
    h2: torch.Tensor                    # [N, 96] fp32
    dh0: torch.Tensor                   # [N, 96] fp32
    dh1: torch.Tensor                   # [N, 96] fp32
    dh2: torch.Tensor                   # [N, 96] fp32
    gz0: torch.Tensor                   # [N, 96] fp32
    gz1: torch.Tensor                   # [N, 96] fp32
    gz2: torch.Tensor                   # [N, 96] fp32
    tgz0: torch.Tensor                  # [N, 96] fp32
    tgz1: torch.Tensor                  # [N, 96] fp32
    tgz2: torch.Tensor                  # [N, 96] fp32
    tg_red: torch.Tensor                # [N, 40] fp32
    partial_ro_g: torch.Tensor          # [N, 48] fp32
    partial_rad_g: torch.Tensor         # [N, 1552] fp32 (padded power-of-2 layout)
    partial_pf_g: torch.Tensor          # [N, T_ACT, 16] fp32
    # Lean muBLAS FittingNet static scratch buffers (zero allocation inside MUSAGraph!)
    b_amask_col: torch.Tensor           # [N, 1] fp32 view of b_amask
    y_raw: torch.Tensor                 # [N, 1] fp32
    dot_desc_m: torch.Tensor            # [N, 70] fp32
    s0_1: torch.Tensor                  # [N, 96] fp32
    s1_1: torch.Tensor                  # [N, 96] fp32
    s2_1: torch.Tensor                  # [N, 96] fp32
    s0_2: torch.Tensor                  # [N, 96] fp32
    s1_2: torch.Tensor                  # [N, 96] fp32
    s2_2: torch.Tensor                  # [N, 96] fp32
    gh0: torch.Tensor                   # [N, 96] fp32
    gh1: torch.Tensor                   # [N, 96] fp32
    gh2: torch.Tensor                   # [N, 96] fp32
    dz0: torch.Tensor                   # [N, 96] fp32
    dz1: torch.Tensor                   # [N, 96] fp32
    dz2: torch.Tensor                   # [N, 96] fp32
    tgh0: torch.Tensor                  # [N, 96] fp32
    tgh1: torch.Tensor                  # [N, 96] fp32
    tgh2: torch.Tensor                  # [N, 96] fp32
    # Lean split ReadoutBwd2 scratch buffers (202 KiB total for N=576)
    ro_pq: torch.Tensor                 # [N, 20] fp32
    ro_gpq: torch.Tensor                # [N, 20] fp32
    ro_gv_part: torch.Tensor            # [N, 48] fp32
    # 3-kernel split EdgeBwd2 full-width power-of-2 scratch buffers (zero column masking/aliasing!)
    edge_g_rad1: torch.Tensor           # [E_tot, 16] fp32
    edge_tg_rad: torch.Tensor           # [E_tot, 16] fp32
    edge_g_pre_g: torch.Tensor          # [E_tot, 32] fp32
    edge_g_pre_v: torch.Tensor          # [E_tot, 32] fp32
    edge_tg_pre_g: torch.Tensor         # [E_tot, 32] fp32
    edge_tg_pre_v: torch.Tensor         # [E_tot, 32] fp32
    # Track 1 Turbo: 8-plane full-width edge forward cache [176 * E_tot] fp32 (5.4 MiB on A01, fits in 60 MiB LLC!)
    edge_fwd_cache: torch.Tensor        # [176 * E_tot] fp32
    graph: Optional[Any] = None
    graph_multi: Optional[Any] = None


def _sync_device(device: torch.device) -> None:
    if device.type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


class TritonDoubleBackwardRunner:
    """Executes Phase B zero-atomic Triton analytic double-backward + single-kernel FusedAdam
    inside per-system (or A08 merged-pool) MUSAGraphs."""

    def __init__(
        self,
        dataset: GPUStaticDataset,
        state: DPA4CModelState,
        optimizer: FlatFusedAdam,
        trn_sys_ids: np.ndarray,
        trn_frame_ids_list: Sequence[np.ndarray],
        pref_e_sched: Sequence[float],
        pref_f_sched: Sequence[float],
        *,
        use_musa_graph: bool = True,
        fused_pass: bool = False,
        multi_step: int = 1,
        lean_fitting: bool = True,
        bf16_fit: bool = False,
    ) -> None:
        if not HAS_TRITON:
            raise RuntimeError("Triton is not available for Phase B/C TritonDoubleBackwardRunner")
        if not (1 <= int(dataset.t_act) <= 16):
            raise ValueError(f"Phase B/C supports 1..16 active element types, got {dataset.t_act}")

        def _env_opt_bool(name: str, default: bool) -> bool:
            raw = os.environ.get(name, "").strip().lower()
            if not raw:
                return default
            if raw in ("1", "true", "yes", "on"):
                return True
            if raw in ("0", "false", "no", "off"):
                return False
            raise ValueError(f"Invalid boolean env {name}={raw!r}")

        edge_mode_env = (os.environ.get("DPA_TRAIN_EDGE_BWD_MODE") or "").strip().lower() or "split3"
        if edge_mode_env not in ("split3", "mono"):
            raise ValueError(f"Unsupported DPA_TRAIN_EDGE_BWD_MODE={edge_mode_env!r}; expected 'split3' or 'mono'")

        fit_mode_env = (os.environ.get("DPA_TRAIN_FIT_MODE") or "").strip().lower() or "tiled32"
        if fit_mode_env not in ("tiled32", "mublas"):
            raise ValueError(f"Unsupported DPA_TRAIN_FIT_MODE={fit_mode_env!r}; expected 'tiled32' or 'mublas'")

        edge_bn_raw = os.environ.get("DPA_TRAIN_EDGE_BN", "0").strip()
        edge_bn_override = int(edge_bn_raw) if edge_bn_raw else 0
        if edge_bn_override not in (0, 32, 64):
            raise ValueError(f"Unsupported DPA_TRAIN_EDGE_BN={edge_bn_override!r}; expected 0 (auto), 32, or 64")

        self.dataset = dataset
        self.state = state
        self.optimizer = optimizer
        self.device = dataset.device
        self.t_act = dataset.t_act
        self.n_pairs = self.t_act * self.t_act
        self.use_musa_graph = bool(use_musa_graph)
        self.fused_pass = bool(fused_pass)
        self.lean_fitting = bool(lean_fitting)
        self.edge_bwd_mode = edge_mode_env
        self.bf16_fit = bool(bf16_fit) and self.lean_fitting
        if not self.lean_fitting:
            self.fit_mode = "legacy"
        elif self.bf16_fit:
            self.fit_mode = "mublas"
        else:
            self.fit_mode = fit_mode_env
        self.edge_bn_override = edge_bn_override
        # In lean_fitting mode on MTT S5000, keep 28-ptr F67 and 35-ptr F1314 opt-in so Phase C
        # multi-step (K=20) MUSAGraph runs exclusively on <=24-ptr verified kernels by default.
        self.fuse_edge_loss = _env_opt_bool("DPA_TRAIN_FUSE_EDGE_LOSS", default=not self.lean_fitting)
        self.fuse_reduce_adam = _env_opt_bool("DPA_TRAIN_FUSE_REDUCE_ADAM", default=not self.lean_fitting)
        self._use_f67 = self.fused_pass and self.fuse_edge_loss
        self._use_f1314 = self.fused_pass and self.fuse_reduce_adam
        self.use_edge_cache = _env_opt_bool("DPA_TRAIN_EDGE_CACHE", default=True) and self.lean_fitting
        self.use_par_k1 = _env_opt_bool("DPA_TRAIN_PAR_K1", default=True) and self.lean_fitting
        self.use_par_k13 = _env_opt_bool("DPA_TRAIN_PAR_K13", default=True) and (not self._use_f1314)
        self.debug_sync = _env_opt_bool("DPA_TRAIN_DEBUG_SYNC", default=False)
        if self.device.type == "musa" and not _env_opt_bool("DPA_TRAIN_ALLOW_OVERSIZED_MUSA", default=False):
            if not self.lean_fitting or self._use_f67 or self._use_f1314:
                raise RuntimeError(
                    "Refusing oversized legacy Triton kernels on MTT S5000 "
                    f"(lean_fitting={self.lean_fitting}, f67={self._use_f67}, f1314={self._use_f1314}); "
                    "keep lean_fitting=True and f67=f1314=False (or set DPA_TRAIN_ALLOW_OVERSIZED_MUSA=1 to override)."
                )
        self.requested_multi_step = max(1, int(multi_step))
        self.multi_step_k = 1
        self.trn_sys_ids = trn_sys_ids
        self.trn_frame_ids_list = trn_frame_ids_list
        self.max_step = max(0, len(trn_sys_ids) - 1)

        # Map canonical short parameter names -> flat offsets
        self.off: Dict[str, int] = {
            name: lo for name, (lo, _hi) in zip(optimizer.names, optimizer.offsets)
        }

        # Preloaded GPU prefactor schedules (with 1 guard slot)
        pe_arr = list(pref_e_sched) + [pref_e_sched[-1] if pref_e_sched else 0.02]
        pf_arr = list(pref_f_sched) + [pref_f_sched[-1] if pref_f_sched else 1000.0]
        self.pref_e_sched_gpu = torch.tensor(pe_arr, dtype=torch.float32, device=self.device).contiguous()
        self.pref_f_sched_gpu = torch.tensor(pf_arr, dtype=torch.float32, device=self.device).contiguous()

        # Shared packed-weight & PairFiLM scratch buffers (written in Kernel 1 every step)
        dev = self.device
        self.t_act_buf = torch.empty((self.t_act, 8), dtype=torch.float32, device=dev)
        self.w1_g_pad = torch.zeros((16, 32), dtype=torch.float32, device=dev)
        self.w1_v_pad = torch.zeros((16, 32), dtype=torch.float32, device=dev)
        self.w2_pad = torch.zeros((32, 16), dtype=torch.float32, device=dev)
        self.fit_w0_pad = torch.zeros((128, 128), dtype=torch.float32, device=dev)
        self.fit_b0_pad = torch.zeros((128,), dtype=torch.float32, device=dev)
        self.fit_w1_pad = torch.zeros((128, 128), dtype=torch.float32, device=dev)
        self.fit_b1_pad = torch.zeros((128,), dtype=torch.float32, device=dev)
        self.fit_w2_pad = torch.zeros((128, 128), dtype=torch.float32, device=dev)
        self.fit_b2_pad = torch.zeros((128,), dtype=torch.float32, device=dev)
        self.fit_w3_pad = torch.zeros((128,), dtype=torch.float32, device=dev)
        self.fit_b3_buf = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.gamma_pad = torch.zeros((self.n_pairs, 16), dtype=torch.float32, device=dev)
        self.beta_pad = torch.zeros((self.n_pairs, 16), dtype=torch.float32, device=dev)
        self.pf_z = torch.empty((self.n_pairs, 16), dtype=torch.float32, device=dev)
        self.pf_g = torch.empty((self.n_pairs, 48), dtype=torch.float32, device=dev)
        self.pf_v = torch.empty((self.n_pairs, 48), dtype=torch.float32, device=dev)
        self.pf_h = torch.empty((self.n_pairs, 48), dtype=torch.float32, device=dev)
        self.pf_th_s = torch.empty((self.n_pairs, 8), dtype=torch.float32, device=dev)
        self.pf_th_d = torch.empty((self.n_pairs, 8), dtype=torch.float32, device=dev)

        # Direct views into flat_p / flat_g (no copy needed!)
        self.freqs_view = optimizer.views["freqs"].reshape(16)
        self.wa1_view = optimizer.views["wa1"].reshape(16)
        self.wa2_view = optimizer.views["wa2"].reshape(16)
        self.wp2_view = optimizer.views["wp2"].reshape(8)
        self.fit_w0_v = optimizer.views["fit_w0"]
        self.fit_b0_v = optimizer.views["fit_b0"].reshape(96)
        self.fit_w1_v = optimizer.views["fit_w1"]
        self.fit_b1_v = optimizer.views["fit_b1"].reshape(96)
        self.fit_w2_v = optimizer.views["fit_w2"]
        self.fit_b2_v = optimizer.views["fit_b2"].reshape(96)
        self.fit_w3_v = optimizer.views["fit_w3"].reshape(96, 1)
        self.fit_w3_1d = optimizer.views["fit_w3"].reshape(96)
        self.fit_b3_v = optimizer.views["fit_b3"].reshape(1)
        self.g_fit_w0_v = optimizer.grad_views["fit_w0"]
        self.g_fit_w1_v = optimizer.grad_views["fit_w1"]
        self.g_fit_w2_v = optimizer.grad_views["fit_w2"]

        # Dummy 1-element tensors for unused optional pointers when IS_MERGED=False
        self._dummy_f32 = torch.ones((1,), dtype=torch.float32, device=dev)
        self._dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)

        # Build graph slots: 1 single merged slot (A08 or Phase C unified pool), or 1 per training system
        numb_steps = len(trn_sys_ids)
        self.slots: List[_GraphSlot] = []
        if dataset.merged_trn_pool is not None:
            pool = dataset.merged_trn_pool
            bs = int(pool.batch_size)
            sched_np = np.zeros((numb_steps + 1, bs), dtype=np.int32)
            for s_idx in range(numb_steps):
                sid = int(trn_sys_ids[s_idx])
                sched_np[s_idx] = pool.sys_frame_offsets[sid] + trn_frame_ids_list[s_idx]
            sched_np[numb_steps] = sched_np[max(0, numb_steps - 1)]
            self.slots.append(self._alloc_slot(pool, True, bs, pool.n_pad, pool.e_max, sched_np))
            self.step_slot_id = np.zeros((numb_steps,), dtype=np.int32)
        else:
            for sid, sys_obj in enumerate(dataset.train_systems):
                bs = sys_obj.batch_size
                sched_np = np.zeros((numb_steps + 1, bs), dtype=np.int32)
                for s_idx in range(numb_steps):
                    if int(trn_sys_ids[s_idx]) == sid:
                        sched_np[s_idx] = trn_frame_ids_list[s_idx]
                self.slots.append(self._alloc_slot(sys_obj, False, bs, sys_obj.nat, sys_obj.e_max, sched_np))
            self.step_slot_id = trn_sys_ids.astype(np.int32, copy=True)

        # Enforce schedule tensor bounds against MAX_STEP so GPU schedule loads can never OOB
        sched_lens = [
            int(self.pref_e_sched_gpu.shape[0]),
            int(self.pref_f_sched_gpu.shape[0]),
            int(self.optimizer.lr_sched_gpu.shape[0]),
            int(self.optimizer.step_size_sched_gpu.shape[0]),
            int(self.optimizer.inv_sqrt_bc2_sched_gpu.shape[0]),
        ] + [int(sl.frame_sched_gpu.shape[0]) for sl in self.slots]
        if not (0 <= self.max_step < min(sched_lens)):
            raise ValueError(f"Schedule bounds violated: max_step={self.max_step}, min_len={min(sched_lens)}")

        # Bootstrap prepared weights only when F1314 moves K1 to step end (PREP_NEXT)
        if self._use_f1314:
            self._launch_prep_weights_only()

        # Capture 1-step (and optional K-step) MUSAGraphs with clean state snapshot/restore!
        self.graph_captured = False
        if self.use_musa_graph:
            self._capture_all_graphs()

    def _alloc_slot(
        self,
        source: Union[GPUStaticSystem, GPUMergedPaddedPool],
        is_merged: bool,
        B: int,
        nat: int,
        e_max: int,
        sched_np: np.ndarray,
    ) -> _GraphSlot:
        dev = self.device
        N = B * nat
        E_tot = B * e_max
        b_amask = torch.ones((N,), dtype=torch.float32, device=dev)
        return _GraphSlot(
            is_merged=is_merged,
            source=source,
            B=B,
            nat=nat,
            N=N,
            e_max=e_max,
            frame_sched_gpu=torch.from_numpy(sched_np).to(dev).contiguous(),
            batch_fids=torch.zeros((B,), dtype=torch.int32, device=dev),
            b_atype=torch.zeros((N,), dtype=torch.int32, device=dev),
            b_amask=b_amask,
            b_div0=torch.ones((N,), dtype=torch.float32, device=dev),
            b_divp=torch.ones((N,), dtype=torch.float32, device=dev),
            m_buf=torch.empty((N, 40), dtype=torch.float32, device=dev),
            desc=torch.empty((N, 70), dtype=torch.float32, device=dev),
            atom_e=torch.empty((N,), dtype=torch.float64, device=dev),
            g_desc1=torch.empty((N, 70), dtype=torch.float32, device=dev),
            z0=torch.empty((N, 96), dtype=torch.float32, device=dev),
            z1=torch.empty((N, 96), dtype=torch.float32, device=dev),
            z2=torch.empty((N, 96), dtype=torch.float32, device=dev),
            g_red1=torch.empty((N, 42), dtype=torch.float32, device=dev),
            f_pred=torch.empty((N, 3), dtype=torch.float32, device=dev),
            gE=torch.empty((B,), dtype=torch.float32, device=dev),
            gF=torch.empty((N, 3), dtype=torch.float32, device=dev),
            dot_div=torch.empty((N, 2), dtype=torch.float32, device=dev),
            dot_m=torch.empty((N, 40), dtype=torch.float32, device=dev),
            dot_desc=torch.empty((N, 70), dtype=torch.float32, device=dev),
            tg_desc=torch.empty((N, 70), dtype=torch.float32, device=dev),
            h0=torch.empty((N, 96), dtype=torch.float32, device=dev),
            h1=torch.empty((N, 96), dtype=torch.float32, device=dev),
            h2=torch.empty((N, 96), dtype=torch.float32, device=dev),
            dh0=torch.empty((N, 96), dtype=torch.float32, device=dev),
            dh1=torch.empty((N, 96), dtype=torch.float32, device=dev),
            dh2=torch.empty((N, 96), dtype=torch.float32, device=dev),
            gz0=torch.empty((N, 96), dtype=torch.float32, device=dev),
            gz1=torch.empty((N, 96), dtype=torch.float32, device=dev),
            gz2=torch.empty((N, 96), dtype=torch.float32, device=dev),
            tgz0=torch.empty((N, 96), dtype=torch.float32, device=dev),
            tgz1=torch.empty((N, 96), dtype=torch.float32, device=dev),
            tgz2=torch.empty((N, 96), dtype=torch.float32, device=dev),
            tg_red=torch.empty((N, 40), dtype=torch.float32, device=dev),
            partial_ro_g=torch.empty((N, 48), dtype=torch.float32, device=dev),
            partial_rad_g=torch.zeros((N, 1552), dtype=torch.float32, device=dev),
            partial_pf_g=torch.zeros((N, self.t_act, 16), dtype=torch.float32, device=dev),
            b_amask_col=b_amask.view(N, 1),
            y_raw=torch.empty((N, 1), dtype=torch.float32, device=dev),
            dot_desc_m=torch.empty((N, 70), dtype=torch.float32, device=dev),
            s0_1=torch.empty((N, 96), dtype=torch.float32, device=dev),
            s1_1=torch.empty((N, 96), dtype=torch.float32, device=dev),
            s2_1=torch.empty((N, 96), dtype=torch.float32, device=dev),
            s0_2=torch.empty((N, 96), dtype=torch.float32, device=dev),
            s1_2=torch.empty((N, 96), dtype=torch.float32, device=dev),
            s2_2=torch.empty((N, 96), dtype=torch.float32, device=dev),
            gh0=torch.empty((N, 96), dtype=torch.float32, device=dev),
            gh1=torch.empty((N, 96), dtype=torch.float32, device=dev),
            gh2=torch.empty((N, 96), dtype=torch.float32, device=dev),
            dz0=torch.empty((N, 96), dtype=torch.float32, device=dev),
            dz1=torch.empty((N, 96), dtype=torch.float32, device=dev),
            dz2=torch.empty((N, 96), dtype=torch.float32, device=dev),
            tgh0=torch.empty((N, 96), dtype=torch.float32, device=dev),
            tgh1=torch.empty((N, 96), dtype=torch.float32, device=dev),
            tgh2=torch.empty((N, 96), dtype=torch.float32, device=dev),
            ro_pq=torch.empty((N, 20), dtype=torch.float32, device=dev),
            ro_gpq=torch.empty((N, 20), dtype=torch.float32, device=dev),
            ro_gv_part=torch.empty((N, 48), dtype=torch.float32, device=dev),
            edge_g_rad1=torch.zeros((E_tot, 16), dtype=torch.float32, device=dev),
            edge_tg_rad=torch.zeros((E_tot, 16), dtype=torch.float32, device=dev),
            edge_g_pre_g=torch.zeros((E_tot, 32), dtype=torch.float32, device=dev),
            edge_g_pre_v=torch.zeros((E_tot, 32), dtype=torch.float32, device=dev),
            edge_tg_pre_g=torch.zeros((E_tot, 32), dtype=torch.float32, device=dev),
            edge_tg_pre_v=torch.zeros((E_tot, 32), dtype=torch.float32, device=dev),
            edge_fwd_cache=torch.zeros((max(1, 176 * E_tot) if self.use_edge_cache else 1,), dtype=torch.float32, device=dev),
        )

    def _launch_prep(self, slot_or_none: Optional[_GraphSlot], B: int, load_sched: bool, batch_fids: torch.Tensor) -> None:
        sched_ptr = slot_or_none.frame_sched_gpu if (slot_or_none is not None and load_sched) else self._dummy_i32
        if self.use_par_k1:
            _prep_lean_parallel_kernel[(self.n_pairs + 1,)](
                self.optimizer.flat_p,
                self.state.type_ids_gpu,
                self.optimizer.step_idx_gpu,
                sched_ptr,
                batch_fids,
                self.t_act_buf,
                self.w1_g_pad,
                self.w1_v_pad,
                self.w2_pad,
                self.gamma_pad,
                self.beta_pad,
                self.pf_z,
                self.pf_g,
                self.pf_v,
                self.pf_h,
                self.pf_th_s,
                self.pf_th_d,
                self.max_step,
                B=B,
                T_ACT=self.t_act,
                LOAD_SCHED=load_sched,
                OFF_TYPE_EMB=self.off["type_emb"],
                OFF_RAD_W0=self.off["rad_w0"],
                OFF_RAD_W1=self.off["rad_w1"],
                OFF_PF_W0=self.off["pf_w0"],
                OFF_PF_W1=self.off["pf_w1"],
                num_warps=4,
            )
            return
        _prep_weights_and_pair_film_fwd_kernel[(1,)](
            self.optimizer.flat_p,
            self.state.type_ids_gpu,
            self.optimizer.step_idx_gpu,
            sched_ptr,
            batch_fids,
            self.t_act_buf,
            self.w1_g_pad,
            self.w1_v_pad,
            self.w2_pad,
            self.fit_w0_pad,
            self.fit_b0_pad,
            self.fit_w1_pad,
            self.fit_b1_pad,
            self.fit_w2_pad,
            self.fit_b2_pad,
            self.fit_w3_pad,
            self.fit_b3_buf,
            self.gamma_pad,
            self.beta_pad,
            self.pf_z,
            self.pf_g,
            self.pf_v,
            self.pf_h,
            self.pf_th_s,
            self.pf_th_d,
            self.max_step,
            B=B,
            T_ACT=self.t_act,
            LOAD_SCHED=load_sched,
            PACK_FIT=not self.lean_fitting,
            OFF_TYPE_EMB=self.off["type_emb"],
            OFF_RAD_W0=self.off["rad_w0"],
            OFF_RAD_W1=self.off["rad_w1"],
            OFF_PF_W0=self.off["pf_w0"],
            OFF_PF_W1=self.off["pf_w1"],
            OFF_FIT_W0=self.off["fit_w0"],
            OFF_FIT_B0=self.off["fit_b0"],
            OFF_FIT_W1=self.off["fit_w1"],
            OFF_FIT_B1=self.off["fit_b1"],
            OFF_FIT_W2=self.off["fit_w2"],
            OFF_FIT_B2=self.off["fit_b2"],
            OFF_FIT_W3=self.off["fit_w3"],
            OFF_FIT_B3=self.off["fit_b3"],
            num_warps=4,
        )

    def _launch_prep_weights_only(self) -> None:
        self._launch_prep(None, B=1, load_sched=False, batch_fids=self._dummy_i32)

    def _mm_fit96(self, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
        if self.bf16_fit:
            out.copy_(torch.mm(a.to(torch.bfloat16), b.to(torch.bfloat16)))
        else:
            torch.mm(a, b, out=out)

    def _addmm_fit96(self, c: torch.Tensor, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
        if self.bf16_fit:
            out.copy_(torch.addmm(c.to(torch.bfloat16), a.to(torch.bfloat16), b.to(torch.bfloat16)))
        else:
            torch.addmm(c, a, b, out=out)

    def _addmm_accum_fit96(self, dst: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> None:
        if self.bf16_fit:
            dst.add_(torch.mm(a.to(torch.bfloat16), b.to(torch.bfloat16)).to(torch.float32))
        else:
            dst.addmm_(a, b)

    def _run_fitting_fwd_bwd1_lean(self, slot: _GraphSlot) -> None:
        """Zero-OOM muBLAS FittingNet Forward + 1st-Order Backward (0s compile, 100% MUSAGraph-safe!)."""
        N = slot.N
        grid_el = (triton.cdiv(N * 96, 256),)
        torch.addmm(self.fit_b0_v, slot.desc, self.fit_w0_v, out=slot.z0)
        _train_silu_fwd_kernel[grid_el](
            slot.z0, self._dummy_f32, slot.b_amask, slot.h0, slot.s0_1, slot.s0_2,
            N, HAS_RES=False, SAVE_S2=True, BLOCK=256, num_warps=4,
        )
        self._addmm_fit96(self.fit_b1_v, slot.h0, self.fit_w1_v, slot.z1)
        _train_silu_fwd_kernel[grid_el](
            slot.z1, slot.h0, slot.b_amask, slot.h1, slot.s1_1, slot.s1_2,
            N, HAS_RES=True, SAVE_S2=True, BLOCK=256, num_warps=4,
        )
        self._addmm_fit96(self.fit_b2_v, slot.h1, self.fit_w2_v, slot.z2)
        _train_silu_fwd_kernel[grid_el](
            slot.z2, slot.h1, slot.b_amask, slot.h2, slot.s2_1, slot.s2_2,
            N, HAS_RES=True, SAVE_S2=True, BLOCK=256, num_warps=4,
        )
        torch.mm(slot.h2, self.fit_w3_v, out=slot.y_raw)
        _train_fitting_top_bwd1_kernel[(triton.cdiv(N, 32),)](
            slot.y_raw.view(N), self.fit_b3_v, slot.b_atype, slot.b_amask,
            self.state.out_bias_act, self.fit_w3_1d, slot.s2_1,
            slot.atom_e, slot.gh2, slot.gz2, N, BM=32, num_warps=4,
        )
        self._addmm_fit96(slot.gh2, slot.gz2, self.fit_w2_v.t(), slot.gh1)
        torch.mul(slot.gh1, slot.s1_1, out=slot.gz1)
        self._addmm_fit96(slot.gh1, slot.gz1, self.fit_w1_v.t(), slot.gh0)
        torch.mul(slot.gh0, slot.s0_1, out=slot.gz0)
        torch.mm(slot.gz0, self.fit_w0_v.t(), out=slot.g_desc1)

    def _run_fitting_fwd_bwd1_tiled32(self, slot: _GraphSlot) -> None:
        """Track 1 Turbo: 7-launch 32x32-tiled pure-Triton FittingNet Fwd + Bwd1 (0 muBLAS calls, 0 128x128 dots!)."""
        N = slot.N
        grid_t = (triton.cdiv(N, 32), 3)
        _fit_fwd_tiled32_kernel[grid_t](
            slot.desc, self.fit_w0_v, self.fit_b0_v, self._dummy_f32, slot.b_amask,
            slot.h0, slot.s0_1, slot.s0_2,
            N, K_DIM=70, HAS_RES=False, SAVE_S2=True, num_warps=4,
        )
        _fit_fwd_tiled32_kernel[grid_t](
            slot.h0, self.fit_w1_v, self.fit_b1_v, slot.h0, slot.b_amask,
            slot.h1, slot.s1_1, slot.s1_2,
            N, K_DIM=96, HAS_RES=True, SAVE_S2=True, num_warps=4,
        )
        _fit_fwd_tiled32_kernel[grid_t](
            slot.h1, self.fit_w2_v, self.fit_b2_v, slot.h1, slot.b_amask,
            slot.h2, slot.s2_1, slot.s2_2,
            N, K_DIM=96, HAS_RES=True, SAVE_S2=True, num_warps=4,
        )
        _fit_top_bwd1_fused_kernel[(triton.cdiv(N, 32),)](
            slot.h2, self.fit_w3_1d, self.fit_b3_v, slot.b_atype, slot.b_amask,
            self.state.out_bias_act, slot.s2_1,
            slot.atom_e, slot.gh2, slot.gz2,
            N, BM=32, num_warps=4,
        )
        _fit_bwd1_tiled32_kernel[grid_t](
            slot.gz2, self.fit_w2_v, slot.gh2, slot.s1_1,
            slot.gh1, slot.gz1,
            N, OUT_DIM=96, IS_L0=False, num_warps=4,
        )
        _fit_bwd1_tiled32_kernel[grid_t](
            slot.gz1, self.fit_w1_v, slot.gh1, slot.s0_1,
            slot.gh0, slot.gz0,
            N, OUT_DIM=96, IS_L0=False, num_warps=4,
        )
        _fit_bwd1_tiled32_kernel[grid_t](
            slot.gz0, self.fit_w0_v, self._dummy_f32, self._dummy_f32,
            slot.g_desc1, self._dummy_f32,
            N, OUT_DIM=70, IS_L0=True, num_warps=4,
        )

    def _run_fitting_bwd2_wgrad_tiled32(self, slot: _GraphSlot) -> None:
        """Track 1 Turbo: 7-launch 32x32-tiled pure-Triton FittingNet JVP + Bwd2 + 30-CTA Wgrad (0 muBLAS calls!)."""
        N = slot.N
        nat = slot.nat
        grid_t = (triton.cdiv(N, 32), 3)
        _fit_jvp_tiled32_kernel[grid_t](
            slot.dot_desc, self.fit_w0_v, self._dummy_f32, slot.b_amask, slot.s0_1,
            self._dummy_f32, self._dummy_f32, self._dummy_f32, self._dummy_f32,
            slot.dz0, slot.dh0, self._dummy_f32, self._dummy_f32,
            N, nat, K_DIM=70, MASK_IN=True, HAS_RES=False, DO_TGZ2=False, num_warps=4,
        )
        _fit_jvp_tiled32_kernel[grid_t](
            slot.dh0, self.fit_w1_v, slot.dh0, self._dummy_f32, slot.s1_1,
            self._dummy_f32, self._dummy_f32, self._dummy_f32, self._dummy_f32,
            slot.dz1, slot.dh1, self._dummy_f32, self._dummy_f32,
            N, nat, K_DIM=96, MASK_IN=False, HAS_RES=True, DO_TGZ2=False, num_warps=4,
        )
        _fit_jvp_tiled32_kernel[grid_t](
            slot.dh1, self.fit_w2_v, slot.dh1, slot.b_amask, slot.s2_1,
            slot.s2_2, slot.gE, self.fit_w3_1d, slot.gh2,
            self._dummy_f32, slot.dh2, slot.tgh2, slot.tgz2,
            N, nat, K_DIM=96, MASK_IN=False, HAS_RES=True, DO_TGZ2=True, num_warps=4,
        )
        _fit_bwd2_tiled32_kernel[grid_t](
            slot.tgz2, self.fit_w2_v, slot.tgh2, slot.gh1, slot.s1_1, slot.s1_2, slot.dz1,
            slot.tgh1, slot.tgz1,
            N, OUT_DIM=96, IS_L0=False, num_warps=4,
        )
        _fit_bwd2_tiled32_kernel[grid_t](
            slot.tgz1, self.fit_w1_v, slot.tgh1, slot.gh0, slot.s0_1, slot.s0_2, slot.dz0,
            slot.tgh0, slot.tgz0,
            N, OUT_DIM=96, IS_L0=False, num_warps=4,
        )
        _fit_bwd2_tiled32_kernel[grid_t](
            slot.tgz0, self.fit_w0_v, self._dummy_f32, self._dummy_f32,
            self._dummy_f32, self._dummy_f32, self._dummy_f32,
            slot.tg_desc, self._dummy_f32,
            N, OUT_DIM=70, IS_L0=True, num_warps=4,
        )
        _train_fitting_wgrad_kernel[(30,)](
            slot.desc, slot.dot_desc,
            slot.h0, slot.h1, slot.h2,
            slot.dh0, slot.dh1, slot.dh2,
            slot.gz0, slot.gz1, slot.gz2,
            slot.tgz0, slot.tgz1, slot.tgz2,
            slot.b_amask, slot.gE, self.optimizer.flat_g,
            N, nat,
            OFF_FIT_W0=self.off["fit_w0"], OFF_FIT_B0=self.off["fit_b0"],
            OFF_FIT_W1=self.off["fit_w1"], OFF_FIT_B1=self.off["fit_b1"],
            OFF_FIT_W2=self.off["fit_w2"], OFF_FIT_B2=self.off["fit_b2"],
            OFF_FIT_W3=self.off["fit_w3"], OFF_FIT_B3=self.off["fit_b3"],
            num_warps=4,
        )

    def _run_fitting_bwd2_wgrad_lean(self, slot: _GraphSlot) -> None:
        """Zero-OOM muBLAS FittingNet Tangent Forward + 2nd-Order Backward + Wgrad (reuses s0..s2, h0..h2, gh0..gh2, gz0..gz2!)."""
        N = slot.N
        nat = slot.nat
        total96 = N * 96
        grid_el = (triton.cdiv(total96, 256),)

        torch.mul(slot.dot_desc, slot.b_amask_col, out=slot.dot_desc_m)
        torch.mm(slot.dot_desc_m, self.fit_w0_v, out=slot.dz0)
        torch.mul(slot.s0_1, slot.dz0, out=slot.dh0)
        self._mm_fit96(slot.dh0, self.fit_w1_v, slot.dz1)
        _train_jvp_res_kernel[grid_el](
            slot.s1_1, slot.dz1, slot.dh0, slot.dh1, total96, BLOCK=256, num_warps=4,
        )
        self._mm_fit96(slot.dh1, self.fit_w2_v, slot.dz2)
        _train_jvp_res_kernel[grid_el](
            slot.s2_1, slot.dz2, slot.dh1, slot.dh2, total96, BLOCK=256, num_warps=4,
        )

        _train_fitting_tgz2_kernel[(triton.cdiv(N, 32),)](
            slot.b_amask, slot.gE, self.fit_w3_1d, slot.gh2, slot.s2_1, slot.s2_2, slot.dz2,
            slot.tgh2, slot.tgz2, N, nat, BM=32, num_warps=4,
        )
        self._addmm_fit96(slot.tgh2, slot.tgz2, self.fit_w2_v.t(), slot.tgh1)
        _train_fitting_tgz_kernel[grid_el](
            slot.tgh1, slot.gh1, slot.s1_1, slot.s1_2, slot.dz1, slot.tgz1, total96, BLOCK=256, num_warps=4,
        )
        self._addmm_fit96(slot.tgh1, slot.tgz1, self.fit_w1_v.t(), slot.tgh0)
        _train_fitting_tgz_kernel[grid_el](
            slot.tgh0, slot.gh0, slot.s0_1, slot.s0_2, slot.dz0, slot.tgz0, total96, BLOCK=256, num_warps=4,
        )
        torch.mm(slot.tgz0, self.fit_w0_v.t(), out=slot.tg_desc)

        # Weight gradients directly into flat_g views via native muBLAS GEMM
        torch.mm(slot.desc.t(), slot.tgz0, out=self.g_fit_w0_v)
        self.g_fit_w0_v.addmm_(slot.dot_desc_m.t(), slot.gz0)
        self._mm_fit96(slot.h0.t(), slot.tgz1, self.g_fit_w1_v)
        self._addmm_accum_fit96(self.g_fit_w1_v, slot.dh0.t(), slot.gz1)
        self._mm_fit96(slot.h1.t(), slot.tgz2, self.g_fit_w2_v)
        self._addmm_accum_fit96(self.g_fit_w2_v, slot.dh1.t(), slot.gz2)

        # 1-CTA zero-dot reduction for dW3, db0, db1, db2, db3
        _train_fitting_bgrad_kernel[(1,)](
            slot.h2, slot.dh2, slot.tgz0, slot.tgz1, slot.tgz2,
            slot.b_amask, slot.gE, self.optimizer.flat_g, N, nat,
            OFF_FIT_B0=self.off["fit_b0"], OFF_FIT_B1=self.off["fit_b1"],
            OFF_FIT_B2=self.off["fit_b2"], OFF_FIT_W3=self.off["fit_w3"],
            OFF_FIT_B3=self.off["fit_b3"], num_warps=4,
        )

    def _run_readout_bwd2_lean(self, slot: _GraphSlot) -> None:
        """Zero-hang 4-kernel split Readout 2nd-Order Backward (K11a/b/c/d, <80 live vars each)."""
        N = slot.N
        grid_1d = (triton.cdiv(N, 32),)
        _train_readout_bwd2_probe_kernel[(triton.cdiv(N, 32), 2)](
            slot.m_buf, slot.dot_m, slot.b_amask, slot.g_desc1, slot.tg_desc,
            self.wa1_view, self.wa2_view, self.wp2_view, self.state.inv_std,
            slot.ro_pq, slot.ro_gpq, slot.ro_gv_part,
            N, BLOCK=32, num_warps=4,
        )
        _train_readout_bwd2_l1_finish_kernel[grid_1d](
            slot.m_buf, slot.dot_m, slot.b_div0, slot.b_divp, slot.dot_div, slot.b_amask,
            slot.g_desc1, slot.tg_desc, slot.g_red1,
            self.wa1_view, self.state.inv_std, slot.ro_gv_part,
            slot.tg_red, slot.partial_ro_g,
            N, BLOCK=32, num_warps=4,
        )
        _train_readout_bwd2_b222_kernel[grid_1d](
            slot.b_amask, slot.g_desc1, slot.tg_desc, self.state.inv_std,
            slot.ro_pq, slot.ro_gpq,
            N, BLOCK=32, num_warps=4,
        )
        _train_readout_bwd2_l2_finish_kernel[grid_1d](
            slot.m_buf, slot.dot_m, slot.b_divp, slot.dot_div, slot.b_amask,
            slot.g_desc1, slot.tg_desc, slot.g_red1,
            self.wa2_view, self.wp2_view, self.state.inv_std, slot.ro_gpq,
            slot.tg_red, slot.partial_ro_g,
            N, BLOCK=32, num_warps=4,
        )

    def _run_edge_bwd2_split3(self, slot: _GraphSlot, *, debug_sync: bool = False) -> None:
        """Pure-Triton 3-kernel EdgeBwd2 (K12a_phi -> K12b_w2 -> K12c_w1_freqs): <=22 ptrs, <=8 dots (cached), zero muBLAS."""
        src = slot.source
        N = slot.N
        B = slot.B
        nat = slot.nat
        e_max = slot.e_max
        use_cache = self.use_edge_cache
        if self.edge_bn_override in (32, 64):
            edge_bn = self.edge_bn_override
        else:
            edge_bn = 32 if (e_max <= 256 or not use_cache) else 64

        _train_edge_bwd2_phi_kernel[(N,)](
            slot.batch_fids, slot.b_atype, slot.gF, slot.g_red1, slot.tg_red,
            src.row_ptr, src.src, src.pid,
            src.r, src.inv_r, src.u, src.env, src.denv_dr,
            self.freqs_view, self.w1_g_pad, self.w1_v_pad, self.w2_pad, self.gamma_pad,
            slot.partial_pf_g, slot.edge_g_rad1, slot.edge_tg_rad, slot.edge_fwd_cache,
            N, nat, e_max, B=B, T_ACT=self.t_act, BN=edge_bn, USE_EDGE_CACHE=use_cache, num_warps=4,
        )
        if debug_sync:
            _sync_device(self.device)
            print("[train_engine] debug_sync PASS: K12a_phi", file=sys.stderr, flush=True)

        _train_edge_bwd2_rad_w2_kernel[(N,)](
            slot.batch_fids, slot.gF,
            src.row_ptr, src.src, src.r, src.u, src.env,
            self.freqs_view, self.w1_g_pad, self.w1_v_pad, self.w2_pad,
            slot.edge_g_rad1, slot.edge_tg_rad, slot.partial_rad_g,
            slot.edge_g_pre_g, slot.edge_g_pre_v, slot.edge_tg_pre_g, slot.edge_tg_pre_v,
            slot.edge_fwd_cache,
            N, nat, e_max, B=B, BN=edge_bn, USE_EDGE_CACHE=use_cache, num_warps=4,
        )
        if debug_sync:
            _sync_device(self.device)
            print("[train_engine] debug_sync PASS: K12b_w2", file=sys.stderr, flush=True)

        _train_edge_bwd2_rad_w1_freqs_kernel[(N,)](
            slot.batch_fids, slot.gF,
            src.row_ptr, src.src, src.r, src.u, src.env,
            self.freqs_view, self.w1_g_pad, self.w1_v_pad,
            slot.edge_g_pre_g, slot.edge_g_pre_v, slot.edge_tg_pre_g, slot.edge_tg_pre_v,
            slot.partial_rad_g, slot.edge_fwd_cache,
            N, nat, e_max, B=B, BN=edge_bn, USE_EDGE_CACHE=use_cache, num_warps=4,
        )
        if debug_sync:
            _sync_device(self.device)
            print("[train_engine] debug_sync PASS: K12c_w1_freqs", file=sys.stderr, flush=True)

    def _launch_full_step(
        self,
        slot: _GraphSlot,
        *,
        load_sched: bool = True,
        run_adam: bool = True,
        pref_e_ptr: Optional[torch.Tensor] = None,
        pref_f_ptr: Optional[torch.Tensor] = None,
        save_fpred: bool = False,
        debug_sync: bool = False,
    ) -> None:
        src = slot.source
        N = slot.N
        B = slot.B
        nat = slot.nat
        e_max = slot.e_max
        is_merged = slot.is_merged
        amask_src = src.atom_mask if is_merged else self._dummy_f32
        nat_true_src = src.nat_true if is_merged else self._dummy_f32
        force_lbl_src = src.force if is_merged else src.force64
        pe_ptr = self.pref_e_sched_gpu if pref_e_ptr is None else pref_e_ptr
        pf_ptr = self.pref_f_sched_gpu if pref_f_ptr is None else pref_f_ptr
        use_f67 = self._use_f67
        use_f1314 = self._use_f1314
        use_cache = self.use_edge_cache
        edge_bn_fwd = self.edge_bn_override if self.edge_bn_override in (32, 64) else (32 if e_max <= 256 else 64)

        def _ckpt(tag: str) -> None:
            if debug_sync:
                _sync_device(self.device)
                print(f"[train_engine] debug_sync PASS: {tag}", file=sys.stderr, flush=True)

        # 1) Prep (K1) + Edge Forward (K2)
        if use_f1314:
            if not run_adam:
                self._launch_prep_weights_only()
                _ckpt("K1_prep_only")
            sched_ptr = slot.frame_sched_gpu if load_sched else self._dummy_i32
            _train_edge_fwd_kernel[(N,)](
                slot.batch_fids, src.atype_act, amask_src, src.row_ptr, src.pid,
                src.r, src.u, src.env, src.div0, src.divp,
                self.freqs_view, self.w1_g_pad, self.w1_v_pad, self.w2_pad,
                self.gamma_pad, self.beta_pad,
                slot.b_atype, slot.b_amask, slot.b_div0, slot.b_divp, slot.m_buf,
                self.optimizer.step_idx_gpu, sched_ptr, slot.edge_fwd_cache,
                N, nat, e_max, self.max_step, B=B, IS_MERGED=is_merged, LOAD_SCHED=load_sched,
                BN=edge_bn_fwd, CACHE_EDGE=use_cache, num_warps=4,
            )
            _ckpt("K2_edge_fwd_sched")
        else:
            self._launch_prep(slot, B=B, load_sched=load_sched, batch_fids=slot.batch_fids)
            _ckpt("K1_prep")
            _train_edge_fwd_kernel[(N,)](
                slot.batch_fids, src.atype_act, amask_src, src.row_ptr, src.pid,
                src.r, src.u, src.env, src.div0, src.divp,
                self.freqs_view, self.w1_g_pad, self.w1_v_pad, self.w2_pad,
                self.gamma_pad, self.beta_pad,
                slot.b_atype, slot.b_amask, slot.b_div0, slot.b_divp, slot.m_buf,
                self.optimizer.step_idx_gpu, self._dummy_i32, slot.edge_fwd_cache,
                N, nat, e_max, self.max_step, B=B, IS_MERGED=is_merged, LOAD_SCHED=False,
                BN=edge_bn_fwd, CACHE_EDGE=use_cache, num_warps=4,
            )
            _ckpt("K2_edge_fwd")

        # 2) ReadoutFwd (K3) + FittingFwdBwd1 (K4) + ReadoutBwd1 (K5)
        if self.lean_fitting:
            _train_readout_fwd_kernel[(triton.cdiv(N, 64),)](
                slot.m_buf, slot.b_div0, slot.b_divp, slot.b_atype,
                self.wa1_view, self.wa2_view, self.wp2_view, self.t_act_buf,
                self.state.mean, self.state.inv_std, slot.desc,
                N, BLOCK=64, num_warps=4,
            )
            if self.fit_mode == "tiled32":
                self._run_fitting_fwd_bwd1_tiled32(slot)
            else:
                self._run_fitting_fwd_bwd1_lean(slot)
            _train_readout_bwd1_kernel[(triton.cdiv(N, 64),)](
                slot.m_buf, slot.b_div0, slot.b_divp, slot.b_amask, slot.g_desc1,
                self.wa1_view, self.wa2_view, self.wp2_view, self.state.inv_std,
                slot.g_red1, N, BLOCK=64, num_warps=4,
            )
            _ckpt(f"K3_K4{self.fit_mode}_K5")
        elif self.fused_pass:
            _train_fused_readout_fitting_fwd_bwd1_kernel[(triton.cdiv(N, 16),)](
                slot.m_buf, slot.b_div0, slot.b_divp, slot.b_atype, slot.b_amask,
                self.wa1_view, self.wa2_view, self.wp2_view, self.t_act_buf,
                self.state.mean, self.state.inv_std,
                self.fit_w0_pad, self.fit_b0_pad, self.fit_w1_pad, self.fit_b1_pad,
                self.fit_w2_pad, self.fit_b2_pad, self.fit_w3_pad, self.fit_b3_buf,
                self.state.out_bias_act,
                slot.desc, slot.atom_e, slot.g_desc1, slot.z0, slot.z1, slot.z2, slot.g_red1,
                N, BM=16, num_warps=4,
            )
            _ckpt("F345")
        else:
            _train_readout_fwd_kernel[(triton.cdiv(N, 64),)](
                slot.m_buf, slot.b_div0, slot.b_divp, slot.b_atype,
                self.wa1_view, self.wa2_view, self.wp2_view, self.t_act_buf,
                self.state.mean, self.state.inv_std, slot.desc,
                N, BLOCK=64, num_warps=4,
            )
            _train_fitting_fwd_bwd1_kernel[(triton.cdiv(N, 32),)](
                slot.desc, slot.b_atype, slot.b_amask,
                self.fit_w0_pad, self.fit_b0_pad, self.fit_w1_pad, self.fit_b1_pad,
                self.fit_w2_pad, self.fit_b2_pad, self.fit_w3_pad, self.fit_b3_buf,
                self.state.out_bias_act,
                slot.atom_e, slot.g_desc1, slot.z0, slot.z1, slot.z2,
                N, BM=32, SAVE_CACHE=True, num_warps=4,
            )
            _train_readout_bwd1_kernel[(triton.cdiv(N, 64),)](
                slot.m_buf, slot.b_div0, slot.b_divp, slot.b_amask, slot.g_desc1,
                self.wa1_view, self.wa2_view, self.wp2_view, self.state.inv_std,
                slot.g_red1, N, BLOCK=64, num_warps=4,
            )
            _ckpt("K3_K4_K5")

        # 3) EdgeBwd1 (K6) + EnergyLoss Upstream (K7) or Fused F67
        if use_f67:
            _train_fused_edge_bwd1_loss_kernel[(N,)](
                slot.batch_fids, slot.b_atype, slot.b_amask,
                src.row_ptr, src.src, src.pid,
                src.r, src.inv_r, src.u, src.env, src.denv_dr,
                self.freqs_view, self.w1_g_pad, self.w1_v_pad, self.w2_pad,
                self.gamma_pad, self.beta_pad, slot.g_red1,
                slot.atom_e, src.energy, force_lbl_src, nat_true_src,
                self.optimizer.step_idx_gpu, pe_ptr, pf_ptr,
                slot.f_pred, slot.gE, slot.gF,
                N, nat, e_max, self.max_step,
                B=B, T_ACT=self.t_act, IS_MERGED=is_merged,
                LOAD_SCHED=load_sched, SAVE_FPRED=save_fpred, BN=64, num_warps=4,
            )
            _ckpt("F67")
        else:
            _train_edge_bwd1_kernel[(N,)](
                slot.batch_fids, slot.b_atype, slot.b_amask,
                src.row_ptr, src.src, src.pid,
                src.r, src.inv_r, src.u, src.env, src.denv_dr,
                self.freqs_view, self.w1_g_pad, self.w1_v_pad, self.w2_pad,
                self.gamma_pad, self.beta_pad, slot.g_red1, slot.f_pred, slot.edge_fwd_cache,
                N, nat, e_max, B=B, T_ACT=self.t_act, BN=edge_bn_fwd, USE_EDGE_CACHE=use_cache, num_warps=4,
            )
            _ckpt("K6_edge_bwd1")
            _train_loss_and_upstream_kernel[(1,)](
                slot.batch_fids, slot.b_amask, slot.atom_e, slot.f_pred,
                src.energy, force_lbl_src, nat_true_src,
                self.optimizer.step_idx_gpu, pe_ptr, pf_ptr,
                slot.gE, slot.gF,
                nat, self.max_step, B=B, IS_MERGED=is_merged, LOAD_SCHED=load_sched, BLOCK=64, num_warps=4,
            )
            _ckpt("K7_loss")

        # 4) Edge Tangent (JVP) Forward (K8)
        _train_edge_jvp_kernel[(N,)](
            slot.batch_fids, slot.b_amask, slot.b_div0, slot.b_divp, slot.m_buf, slot.gF,
            src.row_ptr, src.src, src.pid,
            src.r, src.inv_r, src.u, src.env, src.denv_dr,
            self.freqs_view, self.w1_g_pad, self.w1_v_pad, self.w2_pad,
            self.gamma_pad, self.beta_pad, slot.dot_div, slot.dot_m, slot.edge_fwd_cache,
            N, nat, e_max, B=B, BN=edge_bn_fwd, USE_EDGE_CACHE=use_cache, num_warps=4,
        )
        _ckpt("K8_edge_jvp")

        # 5) ReadoutJVP (K9) + FittingBwd2+Wgrad (K10) + ReadoutBwd2 (K11)
        if self.lean_fitting:
            _train_readout_jvp_kernel[(triton.cdiv(N, 64),)](
                slot.m_buf, slot.dot_m, slot.dot_div,
                self.wa1_view, self.wa2_view, self.wp2_view, self.state.inv_std,
                slot.dot_desc, N, BLOCK=64, num_warps=4,
            )
            if self.fit_mode == "tiled32":
                self._run_fitting_bwd2_wgrad_tiled32(slot)
            else:
                self._run_fitting_bwd2_wgrad_lean(slot)
            self._run_readout_bwd2_lean(slot)
            _ckpt(f"K9_K10{self.fit_mode}_K11split")
        elif self.fused_pass:
            _train_fused_readout_fitting_bwd2_kernel[(triton.cdiv(N, 16),)](
                slot.m_buf, slot.dot_m, slot.b_div0, slot.b_divp, slot.dot_div,
                slot.b_amask, slot.gE, slot.z0, slot.z1, slot.z2,
                slot.g_desc1, slot.g_red1,
                self.wa1_view, self.wa2_view, self.wp2_view, self.state.inv_std,
                self.fit_w0_pad, self.fit_w1_pad, self.fit_w2_pad, self.fit_w3_pad,
                slot.dot_desc, slot.tg_desc,
                slot.h0, slot.h1, slot.h2, slot.dh0, slot.dh1, slot.dh2,
                slot.gz0, slot.gz1, slot.gz2, slot.tgz0, slot.tgz1, slot.tgz2,
                slot.tg_red, slot.partial_ro_g,
                N, nat, BM=16, num_warps=4,
            )
            _train_fitting_wgrad_kernel[(30,)](
                slot.desc, slot.dot_desc,
                slot.h0, slot.h1, slot.h2,
                slot.dh0, slot.dh1, slot.dh2,
                slot.gz0, slot.gz1, slot.gz2,
                slot.tgz0, slot.tgz1, slot.tgz2,
                slot.b_amask, slot.gE, self.optimizer.flat_g,
                N, nat,
                OFF_FIT_W0=self.off["fit_w0"], OFF_FIT_B0=self.off["fit_b0"],
                OFF_FIT_W1=self.off["fit_w1"], OFF_FIT_B1=self.off["fit_b1"],
                OFF_FIT_W2=self.off["fit_w2"], OFF_FIT_B2=self.off["fit_b2"],
                OFF_FIT_W3=self.off["fit_w3"], OFF_FIT_B3=self.off["fit_b3"],
                num_warps=4,
            )
            _ckpt("F91011_K10b")
        else:
            _train_readout_jvp_kernel[(triton.cdiv(N, 64),)](
                slot.m_buf, slot.dot_m, slot.dot_div,
                self.wa1_view, self.wa2_view, self.wp2_view, self.state.inv_std,
                slot.dot_desc, N, BLOCK=64, num_warps=4,
            )
            _train_fitting_bwd2_atoms_kernel[(triton.cdiv(N, 32),)](
                slot.dot_desc, slot.z0, slot.z1, slot.z2, slot.b_amask, slot.gE,
                self.fit_w0_pad, self.fit_w1_pad, self.fit_w2_pad, self.fit_w3_pad,
                slot.tg_desc, slot.h0, slot.h1, slot.h2,
                slot.dh0, slot.dh1, slot.dh2,
                slot.gz0, slot.gz1, slot.gz2,
                slot.tgz0, slot.tgz1, slot.tgz2,
                N, nat, BM=32, num_warps=4,
            )
            _train_fitting_wgrad_kernel[(30,)](
                slot.desc, slot.dot_desc,
                slot.h0, slot.h1, slot.h2,
                slot.dh0, slot.dh1, slot.dh2,
                slot.gz0, slot.gz1, slot.gz2,
                slot.tgz0, slot.tgz1, slot.tgz2,
                slot.b_amask, slot.gE, self.optimizer.flat_g,
                N, nat,
                OFF_FIT_W0=self.off["fit_w0"], OFF_FIT_B0=self.off["fit_b0"],
                OFF_FIT_W1=self.off["fit_w1"], OFF_FIT_B1=self.off["fit_b1"],
                OFF_FIT_W2=self.off["fit_w2"], OFF_FIT_B2=self.off["fit_b2"],
                OFF_FIT_W3=self.off["fit_w3"], OFF_FIT_B3=self.off["fit_b3"],
                num_warps=4,
            )
            _train_readout_bwd2_kernel[(triton.cdiv(N, 32),)](
                slot.m_buf, slot.dot_m, slot.b_div0, slot.b_divp, slot.dot_div, slot.b_amask,
                slot.g_desc1, slot.tg_desc, slot.g_red1,
                self.wa1_view, self.wa2_view, self.wp2_view, self.state.inv_std,
                slot.tg_red, slot.partial_ro_g, N, BLOCK=32, num_warps=4,
            )
            _ckpt("K9_K10_K11")

        # 6) Zero-Atomic Edge 2nd-Order Backward (K12: pure-Triton 3-kernel split or monolithic)
        if self.lean_fitting and self.edge_bwd_mode == "split3":
            self._run_edge_bwd2_split3(slot, debug_sync=debug_sync)
        else:
            _train_edge_bwd2_kernel[(N,)](
                slot.batch_fids, slot.b_atype, slot.gF, slot.g_red1, slot.tg_red,
                src.row_ptr, src.src, src.pid,
                src.r, src.inv_r, src.u, src.env, src.denv_dr,
                self.freqs_view, self.w1_g_pad, self.w1_v_pad, self.w2_pad, self.gamma_pad,
                slot.partial_rad_g, slot.partial_pf_g,
                N, nat, e_max, T_ACT=self.t_act, BN=32, num_warps=4,
            )
            _ckpt("K12_mono")

        # 7) Exact FP64 Partial Reducer + PairFiLM Bwd (K13) + Single-Kernel FusedAdam (K14) or F1314
        if use_f1314:
            _train_fused_reduce_adam_prep_kernel[(1,)](
                slot.partial_rad_g, slot.partial_ro_g, slot.partial_pf_g,
                slot.b_atype, self.state.type_ids_gpu,
                self.pf_z, self.pf_g, self.pf_v, self.pf_h, self.pf_th_s, self.pf_th_d,
                self.optimizer.flat_p, self.optimizer.flat_g, self.optimizer.flat_m, self.optimizer.flat_v,
                self.optimizer.step_idx_gpu,
                self.optimizer.lr_sched_gpu, self.optimizer.step_size_sched_gpu,
                self.optimizer.inv_sqrt_bc2_sched_gpu, self.optimizer.nonfinite_flag_gpu,
                self._dummy_i32,
                self.t_act_buf, self.w1_g_pad, self.w1_v_pad, self.w2_pad,
                self.fit_w0_pad, self.fit_b0_pad, self.fit_w1_pad, self.fit_b1_pad,
                self.fit_w2_pad, self.fit_b2_pad, self.fit_w3_pad, self.fit_b3_buf,
                self.gamma_pad, self.beta_pad,
                N, self.max_step, T_ACT=self.t_act,
                OFF_TYPE_EMB=self.off["type_emb"], OFF_FREQS=self.off["freqs"],
                OFF_RAD_W0=self.off["rad_w0"], OFF_RAD_W1=self.off["rad_w1"],
                OFF_PF_W0=self.off["pf_w0"], OFF_PF_W1=self.off["pf_w1"],
                OFF_WA1=self.off["wa1"], OFF_WA2=self.off["wa2"], OFF_WP2=self.off["wp2"],
                OFF_FIT_W0=self.off["fit_w0"], OFF_FIT_B0=self.off["fit_b0"],
                OFF_FIT_W1=self.off["fit_w1"], OFF_FIT_B1=self.off["fit_b1"],
                OFF_FIT_W2=self.off["fit_w2"], OFF_FIT_B2=self.off["fit_b2"],
                OFF_FIT_W3=self.off["fit_w3"], OFF_FIT_B3=self.off["fit_b3"],
                MAX_NORM=self.optimizer.gradient_max_norm,
                N_PARAMS=self.optimizer.n_params,
                BETA1=self.optimizer.beta1,
                BETA2=self.optimizer.beta2,
                EPS=self.optimizer.eps,
                WEIGHT_DECAY=self.optimizer.weight_decay,
                DECOUPLED_WD=self.optimizer.decoupled_weight_decay,
                RUN_ADAM=run_adam,
                PREP_NEXT=run_adam,
                PACK_FIT=not self.lean_fitting,
                REDUCE_BLOCK=64,
                ADAM_BLOCK=1024,
                REDUCE_RAD=True,
                num_warps=4,
            )
            _ckpt("F1314")
        else:
            if self.use_par_k13:
                _reduce_rad_partials_parallel_kernel[(41,)](
                    slot.partial_rad_g, self.optimizer.flat_g, N,
                    OFF_FREQS=self.off["freqs"],
                    OFF_RAD_W0=self.off["rad_w0"],
                    OFF_RAD_W1=self.off["rad_w1"],
                    BLOCK=64, num_warps=4,
                )
                _ckpt("K13A_par_rad")
                _reduce_partials_and_pair_film_bwd_kernel[(1,)](
                    slot.partial_rad_g, slot.partial_ro_g, slot.partial_pf_g,
                    slot.b_atype, self.state.type_ids_gpu,
                    self.pf_z, self.pf_g, self.pf_v, self.pf_h, self.pf_th_s, self.pf_th_d,
                    self.optimizer.flat_p, self.optimizer.flat_g,
                    N, T_ACT=self.t_act,
                    OFF_TYPE_EMB=self.off["type_emb"], OFF_FREQS=self.off["freqs"],
                    OFF_RAD_W0=self.off["rad_w0"], OFF_RAD_W1=self.off["rad_w1"],
                    OFF_PF_W0=self.off["pf_w0"], OFF_PF_W1=self.off["pf_w1"],
                    OFF_WA1=self.off["wa1"], OFF_WA2=self.off["wa2"], OFF_WP2=self.off["wp2"],
                    BLOCK=64, REDUCE_RAD=False, num_warps=4,
                )
                _ckpt("K13B_ro_pf")
            else:
                _reduce_partials_and_pair_film_bwd_kernel[(1,)](
                    slot.partial_rad_g, slot.partial_ro_g, slot.partial_pf_g,
                    slot.b_atype, self.state.type_ids_gpu,
                    self.pf_z, self.pf_g, self.pf_v, self.pf_h, self.pf_th_s, self.pf_th_d,
                    self.optimizer.flat_p, self.optimizer.flat_g,
                    N, T_ACT=self.t_act,
                    OFF_TYPE_EMB=self.off["type_emb"], OFF_FREQS=self.off["freqs"],
                    OFF_RAD_W0=self.off["rad_w0"], OFF_RAD_W1=self.off["rad_w1"],
                    OFF_PF_W0=self.off["pf_w0"], OFF_PF_W1=self.off["pf_w1"],
                    OFF_WA1=self.off["wa1"], OFF_WA2=self.off["wa2"], OFF_WP2=self.off["wp2"],
                    BLOCK=64, REDUCE_RAD=True, num_warps=4,
                )
                _ckpt("K13_reduce")
            if run_adam:
                self.optimizer.step_triton(zero_grad=True, inc_step=True)
                _ckpt("K14_adam")

    def _capture_all_graphs(self) -> None:
        is_musa = self.device.type == "musa" and hasattr(torch, "musa") and hasattr(torch.musa, "MUSAGraph")
        is_cuda = self.device.type == "cuda" and hasattr(torch.cuda, "CUDAGraph")
        if not (is_musa or is_cuda):
            return

        # Snapshot initial optimizer state so warmup & capture leave step 0 bit-exact!
        saved_p = self.optimizer.flat_p.detach().clone()
        saved_m = self.optimizer.flat_m.detach().clone()
        saved_v = self.optimizer.flat_v.detach().clone()
        saved_s = self.optimizer.step_idx_gpu.detach().clone()
        saved_nf = self.optimizer.nonfinite_flag_gpu.detach().clone()
        side_stream = torch.musa.Stream(device=self.device) if is_musa else torch.cuda.Stream(device=self.device)

        def _is_fatal_device_error(exc: BaseException) -> bool:
            msg = str(exc).lower()
            return any(
                tok in msg
                for tok in (
                    "illegal memory access",
                    "device-side assert",
                    "musaerrorillegaladdress",
                    "musaerrorlaunchfailure",
                    "cudaerrorillegaladdress",
                )
            )

        def _reset_state() -> None:
            self.optimizer.flat_p.copy_(saved_p)
            self.optimizer.flat_m.copy_(saved_m)
            self.optimizer.flat_v.copy_(saved_v)
            self.optimizer.step_idx_gpu.zero_()
            self.optimizer.flat_g.zero_()
            self.optimizer.nonfinite_flag_gpu.zero_()
            if self._use_f1314:
                self._launch_prep_weights_only()

        stage = "init"
        device_poisoned = False
        try:
            _sync_device(self.device)
            cur_stream = torch.musa.current_stream(self.device) if is_musa else torch.cuda.current_stream(self.device)
            side_stream.wait_stream(cur_stream)
            stream_ctx = torch.musa.stream(side_stream) if is_musa else torch.cuda.stream(side_stream)

            for s_idx, slot in enumerate(self.slots):
                with stream_ctx:
                    # Reset state before each slot warmup so step_idx always stays in [0, max_step]
                    stage = f"warmup_slot_{s_idx}_iter_0"
                    _reset_state()
                    self._launch_full_step(slot, load_sched=True, run_adam=True, debug_sync=self.debug_sync)
                    side_stream.synchronize()

                    stage = f"warmup_slot_{s_idx}_iter_1"
                    _reset_state()
                    self._launch_full_step(slot, load_sched=True, run_adam=True, debug_sync=False)
                    side_stream.synchronize()

                    stage = f"capture_k1_slot_{s_idx}"
                    _reset_state()
                    if is_musa:
                        g = torch.musa.MUSAGraph()
                        with torch.musa.graph(g, stream=side_stream):
                            self._launch_full_step(slot, load_sched=True, run_adam=True)
                    else:
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=side_stream):
                            self._launch_full_step(slot, load_sched=True, run_adam=True)
                    side_stream.synchronize()
                slot.graph = g

            # Optional Phase C K-step MUSAGraph capture when single unified slot & multi_step > 1
            eff_k = min(self.requested_multi_step, max(1, len(self.trn_sys_ids)))
            if eff_k > 1 and len(self.slots) == 1:
                slot0 = self.slots[0]
                stage = f"capture_k{eff_k}_slot_0"
                try:
                    with stream_ctx:
                        _reset_state()
                        if is_musa:
                            gm = torch.musa.MUSAGraph()
                            with torch.musa.graph(gm, stream=side_stream):
                                for _ in range(eff_k):
                                    self._launch_full_step(slot0, load_sched=True, run_adam=True)
                        else:
                            gm = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(gm, stream=side_stream):
                                for _ in range(eff_k):
                                    self._launch_full_step(slot0, load_sched=True, run_adam=True)
                        side_stream.synchronize()
                    slot0.graph_multi = gm
                    self.multi_step_k = eff_k
                except Exception as exc_m:
                    print(
                        f"[train_engine] Multi-step MUSAGraph ({stage}) failed: {exc_m}\n{traceback.format_exc()}",
                        file=sys.stderr,
                        flush=True,
                    )
                    slot0.graph_multi = None
                    self.multi_step_k = 1
                    if _is_fatal_device_error(exc_m):
                        device_poisoned = True
                        raise

            stage = "final_sync"
            cur_stream.wait_stream(side_stream)
            _sync_device(self.device)
            self.graph_captured = True
        except Exception as exc:
            print(
                f"[train_engine] MUSAGraph capture failed at stage={stage}: {exc}\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            for slot in self.slots:
                slot.graph = None
                slot.graph_multi = None
            self.graph_captured = False
            self.multi_step_k = 1
            if _is_fatal_device_error(exc):
                device_poisoned = True
                raise
        finally:
            if not device_poisoned:
                side_stream.synchronize()
                self.optimizer.flat_p.copy_(saved_p)
                self.optimizer.flat_m.copy_(saved_m)
                self.optimizer.flat_v.copy_(saved_v)
                self.optimizer.step_idx_gpu.copy_(saved_s)
                self.optimizer.nonfinite_flag_gpu.copy_(saved_nf)
                self.optimizer.flat_g.zero_()
                if self._use_f1314:
                    self._launch_prep_weights_only()
                _sync_device(self.device)

    def can_multi_step(self, done_steps: int, next_limit: int) -> bool:
        return (
            self.multi_step_k > 1
            and len(self.slots) == 1
            and self.slots[0].graph_multi is not None
            and (done_steps + self.multi_step_k <= next_limit)
        )

    def step_multi(self) -> int:
        """Replay one captured K-step MUSAGraph (advances K steps on GPU with zero CPU dispatch!)."""
        slot0 = self.slots[0]
        assert slot0.graph_multi is not None
        slot0.graph_multi.replay()
        return self.multi_step_k

    def step(self, step_idx: int) -> None:
        """Run one complete training step (Forward + Force + Loss + Analytic Double-Backward + FusedAdam)."""
        slot = self.slots[int(self.step_slot_id[step_idx])]
        if slot.graph is not None:
            slot.graph.replay()
        else:
            self._launch_full_step(slot, load_sched=True, run_adam=True)

    def eval_ef_no_grad(
        self,
        sys_obj: GPUStaticSystem,
        frame_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast Triton no-grad E & F evaluation for validation and lcurve.out display (Kernels 1-6)."""
        B = int(frame_ids.shape[0])
        nat = sys_obj.nat
        N = B * nat
        dev = self.device
        fids_i32 = frame_ids.to(dtype=torch.int32, device=dev).contiguous()

        b_atype = torch.empty((N,), dtype=torch.int32, device=dev)
        b_amask = torch.ones((N,), dtype=torch.float32, device=dev)
        b_div0 = torch.empty((N,), dtype=torch.float32, device=dev)
        b_divp = torch.empty((N,), dtype=torch.float32, device=dev)
        m_buf = torch.empty((N, 40), dtype=torch.float32, device=dev)
        desc = torch.empty((N, 70), dtype=torch.float32, device=dev)
        atom_e = torch.empty((N,), dtype=torch.float64, device=dev)
        g_desc1 = torch.empty((N, 70), dtype=torch.float32, device=dev)
        g_red1 = torch.empty((N, 42), dtype=torch.float32, device=dev)
        f_pred = torch.empty((N, 3), dtype=torch.float32, device=dev)

        self._launch_prep(None, B=1, load_sched=False, batch_fids=fids_i32)
        eval_bn = self.edge_bn_override if self.edge_bn_override in (32, 64) else (32 if sys_obj.e_max <= 256 else 64)

        _train_edge_fwd_kernel[(N,)](
            fids_i32, sys_obj.atype_act, self._dummy_f32, sys_obj.row_ptr, sys_obj.pid,
            sys_obj.r, sys_obj.u, sys_obj.env, sys_obj.div0, sys_obj.divp,
            self.freqs_view, self.w1_g_pad, self.w1_v_pad, self.w2_pad,
            self.gamma_pad, self.beta_pad,
            b_atype, b_amask, b_div0, b_divp, m_buf,
            self.optimizer.step_idx_gpu, self._dummy_i32, self._dummy_f32,
            N, nat, sys_obj.e_max, self.max_step, B=B, IS_MERGED=False, LOAD_SCHED=False,
            BN=eval_bn, CACHE_EDGE=False, num_warps=4,
        )
        _train_readout_fwd_kernel[(triton.cdiv(N, 64),)](
            m_buf, b_div0, b_divp, b_atype,
            self.wa1_view, self.wa2_view, self.wp2_view, self.t_act_buf,
            self.state.mean, self.state.inv_std, desc,
            N, BLOCK=64, num_warps=4,
        )
        if self.lean_fitting and self.fit_mode == "tiled32":
            grid_t = (triton.cdiv(N, 32), 3)
            h0 = torch.empty((N, 96), dtype=torch.float32, device=dev)
            h1 = torch.empty((N, 96), dtype=torch.float32, device=dev)
            h2 = torch.empty((N, 96), dtype=torch.float32, device=dev)
            s0_1 = torch.empty((N, 96), dtype=torch.float32, device=dev)
            s1_1 = torch.empty((N, 96), dtype=torch.float32, device=dev)
            s2_1 = torch.empty((N, 96), dtype=torch.float32, device=dev)
            gh2 = torch.empty((N, 96), dtype=torch.float32, device=dev)
            gz2 = torch.empty((N, 96), dtype=torch.float32, device=dev)
            gh1 = torch.empty((N, 96), dtype=torch.float32, device=dev)
            gz1 = torch.empty((N, 96), dtype=torch.float32, device=dev)
            gh0 = torch.empty((N, 96), dtype=torch.float32, device=dev)
            gz0 = torch.empty((N, 96), dtype=torch.float32, device=dev)
            _fit_fwd_tiled32_kernel[grid_t](
                desc, self.fit_w0_v, self.fit_b0_v, self._dummy_f32, b_amask,
                h0, s0_1, self._dummy_f32,
                N, K_DIM=70, HAS_RES=False, SAVE_S2=False, num_warps=4,
            )
            _fit_fwd_tiled32_kernel[grid_t](
                h0, self.fit_w1_v, self.fit_b1_v, h0, b_amask,
                h1, s1_1, self._dummy_f32,
                N, K_DIM=96, HAS_RES=True, SAVE_S2=False, num_warps=4,
            )
            _fit_fwd_tiled32_kernel[grid_t](
                h1, self.fit_w2_v, self.fit_b2_v, h1, b_amask,
                h2, s2_1, self._dummy_f32,
                N, K_DIM=96, HAS_RES=True, SAVE_S2=False, num_warps=4,
            )
            _fit_top_bwd1_fused_kernel[(triton.cdiv(N, 32),)](
                h2, self.fit_w3_1d, self.fit_b3_v, b_atype, b_amask,
                self.state.out_bias_act, s2_1,
                atom_e, gh2, gz2,
                N, BM=32, num_warps=4,
            )
            _fit_bwd1_tiled32_kernel[grid_t](
                gz2, self.fit_w2_v, gh2, s1_1,
                gh1, gz1,
                N, OUT_DIM=96, IS_L0=False, num_warps=4,
            )
            _fit_bwd1_tiled32_kernel[grid_t](
                gz1, self.fit_w1_v, gh1, s0_1,
                gh0, gz0,
                N, OUT_DIM=96, IS_L0=False, num_warps=4,
            )
            _fit_bwd1_tiled32_kernel[grid_t](
                gz0, self.fit_w0_v, self._dummy_f32, self._dummy_f32,
                g_desc1, self._dummy_f32,
                N, OUT_DIM=70, IS_L0=True, num_warps=4,
            )
        elif self.lean_fitting:
            grid_el = (triton.cdiv(N * 96, 256),)
            z0 = torch.addmm(self.fit_b0_v, desc, self.fit_w0_v)
            h0 = torch.empty_like(z0); s0_1 = torch.empty_like(z0)
            _train_silu_fwd_kernel[grid_el](
                z0, self._dummy_f32, b_amask, h0, s0_1, self._dummy_f32,
                N, HAS_RES=False, SAVE_S2=False, BLOCK=256, num_warps=4,
            )
            z1 = torch.addmm(self.fit_b1_v, h0, self.fit_w1_v)
            h1 = torch.empty_like(z1); s1_1 = torch.empty_like(z1)
            _train_silu_fwd_kernel[grid_el](
                z1, h0, b_amask, h1, s1_1, self._dummy_f32,
                N, HAS_RES=True, SAVE_S2=False, BLOCK=256, num_warps=4,
            )
            z2 = torch.addmm(self.fit_b2_v, h1, self.fit_w2_v)
            h2 = torch.empty_like(z2); s2_1 = torch.empty_like(z2)
            _train_silu_fwd_kernel[grid_el](
                z2, h1, b_amask, h2, s2_1, self._dummy_f32,
                N, HAS_RES=True, SAVE_S2=False, BLOCK=256, num_warps=4,
            )
            y_raw = torch.mm(h2, self.fit_w3_v).view(N)
            gh2 = torch.empty_like(z2); gz2 = torch.empty_like(z2)
            _train_fitting_top_bwd1_kernel[(triton.cdiv(N, 32),)](
                y_raw, self.fit_b3_v, b_atype, b_amask,
                self.state.out_bias_act, self.fit_w3_1d, s2_1,
                atom_e, gh2, gz2, N, BM=32, num_warps=4,
            )
            gh1 = torch.addmm(gh2, gz2, self.fit_w2_v.t())
            gz1 = gh1 * s1_1
            gh0 = torch.addmm(gh1, gz1, self.fit_w1_v.t())
            gz0 = gh0 * s0_1
            torch.mm(gz0, self.fit_w0_v.t(), out=g_desc1)
        else:
            _train_fitting_fwd_bwd1_kernel[(triton.cdiv(N, 32),)](
                desc, b_atype, b_amask,
                self.fit_w0_pad, self.fit_b0_pad, self.fit_w1_pad, self.fit_b1_pad,
                self.fit_w2_pad, self.fit_b2_pad, self.fit_w3_pad, self.fit_b3_buf,
                self.state.out_bias_act,
                atom_e, g_desc1, self._dummy_f32, self._dummy_f32, self._dummy_f32,
                N, BM=32, SAVE_CACHE=False, num_warps=4,
            )
        _train_readout_bwd1_kernel[(triton.cdiv(N, 64),)](
            m_buf, b_div0, b_divp, b_amask, g_desc1,
            self.wa1_view, self.wa2_view, self.wp2_view, self.state.inv_std,
            g_red1, N, BLOCK=64, num_warps=4,
        )
        _train_edge_bwd1_kernel[(N,)](
            fids_i32, b_atype, b_amask,
            sys_obj.row_ptr, sys_obj.src, sys_obj.pid,
            sys_obj.r, sys_obj.inv_r, sys_obj.u, sys_obj.env, sys_obj.denv_dr,
            self.freqs_view, self.w1_g_pad, self.w1_v_pad, self.w2_pad,
            self.gamma_pad, self.beta_pad, g_red1, f_pred, self._dummy_f32,
            N, nat, sys_obj.e_max, B=B, T_ACT=self.t_act, BN=eval_bn, USE_EDGE_CACHE=False, num_warps=4,
        )
        E_pred = atom_e.reshape(B, nat).sum(dim=1)
        return E_pred, f_pred.reshape(B, nat, 3)

    def verify_against_autograd(
        self,
        pref_e: float = 0.02,
        pref_f: float = 1000.0,
        atol: float = 1.0e-4,
        rtol: float = 1.0e-3,
    ) -> Dict[str, Any]:
        """Compare all 17 analytic double-backward gradients + E/F + 1-step MUSAGraph replay vs exact autograd."""
        dev = self.device
        pe_t = torch.tensor([pref_e], dtype=torch.float32, device=dev)
        pf_t = torch.tensor([pref_f], dtype=torch.float32, device=dev)

        per_slot_reports = []
        all_passed = True
        max_rel_overall = 0.0
        max_abs_overall = 0.0

        # 1) Test every training slot (including merged pool with nat=1, median, max, and B>=1)
        for slot_idx, slot in enumerate(self.slots):
            if slot.is_merged:
                pool = self.dataset.merged_trn_pool
                assert pool is not None
                order = sorted(range(len(self.dataset.train_systems)), key=lambda i: self.dataset.train_systems[i].nat)
                pick_sids = sorted(set([order[0], order[len(order) // 2], order[-1]]))
                test_cases = []
                for sid in pick_sids:
                    s_obj = self.dataset.train_systems[sid]
                    loc = np.arange(min(slot.B, s_obj.nf), dtype=np.int32)
                    if loc.size < slot.B:
                        loc = np.resize(loc, slot.B).astype(np.int32)
                    test_cases.append((s_obj, loc, (pool.sys_frame_offsets[sid] + loc).astype(np.int32)))
            else:
                sys_obj = slot.source
                assert isinstance(sys_obj, GPUStaticSystem)
                fids_np = np.arange(min(slot.B, sys_obj.nf), dtype=np.int32)
                if fids_np.size < slot.B:
                    fids_np = np.resize(fids_np, slot.B).astype(np.int32)
                test_cases = [(sys_obj, fids_np, fids_np)]

            for sys_obj, local_fids_np, slot_fids_np in test_cases:
                self.optimizer.zero_grad()
                slot.batch_fids.copy_(torch.from_numpy(slot_fids_np).to(dev))
                self._launch_full_step(
                    slot, load_sched=False, run_adam=False,
                    pref_e_ptr=pe_t, pref_f_ptr=pf_t, save_fpred=True,
                )
                _sync_device(dev)

                analytic_grads = {
                    name: self.optimizer.grad_views[name].detach().cpu().clone()
                    for name in SHORT_NAMES
                }
                E_tri = slot.atom_e.reshape(slot.B, slot.nat).sum(dim=1).detach().cpu()
                F_tri = slot.f_pred.reshape(slot.B, slot.nat, 3)[:, : sys_obj.nat, :].detach().cpu()

                ref_params = {
                    name: self.optimizer.views[name].detach().clone().requires_grad_(True)
                    for name in SHORT_NAMES
                }
                fids_long = torch.from_numpy(local_fids_np.astype(np.int64)).to(dev)
                E_ref, F_ref = forward_ef_autograd(sys_obj, fids_long, ref_params, self.state, create_graph=True)
                loss_ref, _, _ = compute_ener_loss(
                    E_ref, F_ref, sys_obj.energy[fids_long], sys_obj.force64[fids_long],
                    sys_obj.nat, pref_e, pref_f,
                )
                loss_ref.backward()
                _sync_device(dev)

                E_ref_cpu = E_ref.detach().cpu()
                F_ref_cpu = F_ref.detach().cpu()
                e_finite = bool(torch.isfinite(E_tri).all().item())
                f_finite = bool(torch.isfinite(F_tri).all().item())
                e_err = float(torch.max(torch.abs(E_tri - E_ref_cpu)).item())
                f_err = float(torch.max(torch.abs(F_tri - F_ref_cpu)).item())

                tensor_errs = {}
                case_ok = e_finite and f_finite and (e_err < 1e-4) and (f_err < 1e-4)
                for name in SHORT_NAMES:
                    ga = analytic_grads[name].to(torch.float64)
                    gr = ref_params[name].grad.detach().cpu().to(torch.float64)
                    is_fin = bool(torch.isfinite(ga).all().item())
                    abs_err = float(torch.max(torch.abs(ga - gr)).item())
                    denom = max(float(torch.max(torch.abs(gr)).item()), 1.0)
                    rel_err = abs_err / denom
                    max_abs_overall = max(max_abs_overall, abs_err)
                    max_rel_overall = max(max_rel_overall, rel_err)
                    ok = is_fin
                    if ok:
                        try:
                            torch.testing.assert_close(ga, gr, atol=atol, rtol=rtol)
                        except AssertionError:
                            ok = False
                    if not ok:
                        case_ok = False
                    tensor_errs[name] = {
                        "max_abs": round(abs_err, 9),
                        "rel": round(rel_err, 9),
                        "ok": ok,
                    }

                if not case_ok:
                    all_passed = False

                # Exact FP64 scaling invariants (Invariant I: rad SwiGLU, II: rad vs PairFiLM gamma, III: PairFiLM SwiGLU)
                def _scaling_invariants(
                    g_map: Dict[str, torch.Tensor],
                    *,
                    include_inv2: bool = False,
                ) -> Dict[str, float]:
                    rw0 = self.optimizer.views["rad_w0"].detach().cpu().to(torch.float64).reshape(16, 48)
                    grw0 = g_map["rad_w0"].detach().cpu().to(torch.float64).reshape(16, 48)
                    rw1 = self.optimizer.views["rad_w1"].detach().cpu().to(torch.float64).reshape(24, 8)
                    grw1 = g_map["rad_w1"].detach().cpu().to(torch.float64).reshape(24, 8)
                    lhs1 = (rw0[:, 24:] * grw0[:, 24:]).sum(dim=0)
                    rhs1 = (rw1 * grw1).sum(dim=1)
                    inv1 = float(torch.max(torch.abs(lhs1 - rhs1)).item()) / max(float(torch.max(torch.abs(rhs1)).item()), 1.0)

                    pw0 = self.optimizer.views["pf_w0"].detach().cpu().to(torch.float64).reshape(16, 96)
                    gpw0 = g_map["pf_w0"].detach().cpu().to(torch.float64).reshape(16, 96)
                    pw1 = self.optimizer.views["pf_w1"].detach().cpu().to(torch.float64).reshape(48, 16)
                    gpw1 = g_map["pf_w1"].detach().cpu().to(torch.float64).reshape(48, 16)
                    lhs3 = (pw0[:, 48:] * gpw0[:, 48:]).sum(dim=0)
                    rhs3 = (pw1 * gpw1).sum(dim=1)
                    inv3 = float(torch.max(torch.abs(lhs3 - rhs3)).item()) / max(float(torch.max(torch.abs(rhs3)).item()), 1.0)

                    inv_out = {
                        "inv1_rad_w0_w1": round(inv1, 9),
                        "inv3_pf_w0_w1": round(inv3, 9),
                    }
                    if include_inv2:
                        gam_c = self.gamma_pad.detach().cpu().to(torch.float64).reshape(self.t_act, self.t_act, 16)[:, :, :8]
                        ppf_c = slot.partial_pf_g.detach().cpu().to(torch.float64)
                        at_c = slot.b_atype.detach().cpu().to(torch.int64)
                        dg_ab = torch.zeros((self.t_act, self.t_act, 8), dtype=torch.float64)
                        for a_t in range(self.t_act):
                            m_a = at_c == a_t
                            if bool(m_a.any().item()):
                                dg_ab[a_t] = ppf_c[m_a, :, :8].sum(dim=0)
                        lhs2 = (rw1 * grw1).sum(dim=0)
                        rhs2 = (gam_c * dg_ab).sum(dim=(0, 1))
                        inv2 = float(torch.max(torch.abs(lhs2 - rhs2)).item()) / max(float(torch.max(torch.abs(rhs2)).item()), 1.0)
                        inv_out["inv2_rad_w1_gamma"] = round(inv2, 9)
                    return inv_out

                ref_grads_cpu = {name: ref_params[name].grad.detach().cpu().clone() for name in SHORT_NAMES}
                case_entry: Dict[str, Any] = {
                    "slot": slot_idx,
                    "nat": sys_obj.nat,
                    "B": slot.B,
                    "e_max_abs": round(e_err, 9),
                    "f_max_abs": round(f_err, 9),
                    "passed": case_ok,
                    "worst_tensor": max(tensor_errs.items(), key=lambda kv: kv[1]["rel"])[0],
                    "analytic_invariants": _scaling_invariants(analytic_grads, include_inv2=True),
                    "ref_invariants": _scaling_invariants(ref_grads_cpu, include_inv2=False),
                    "tensor_errs": tensor_errs,
                }

                # On any mismatch, run an immediate CPU FP32 autograd cross-check to separate Triton vs MUSA autograd!
                if not case_ok:
                    try:
                        cpu_dev = torch.device("cpu")
                        fids_cpu = torch.from_numpy(local_fids_np.astype(np.int64)).to(cpu_dev)
                        sys_cpu = SimpleNamespace(
                            nat=sys_obj.nat,
                            src=sys_obj.src.detach().cpu(),
                            dst=sys_obj.dst.detach().cpu(),
                            pid=sys_obj.pid.detach().cpu(),
                            env=sys_obj.env.detach().cpu(),
                            vec=sys_obj.vec.detach().cpu(),
                            atype_act=sys_obj.atype_act.detach().cpu(),
                            energy=sys_obj.energy.detach().cpu(),
                            force64=sys_obj.force64.detach().cpu(),
                        )
                        state_cpu = SimpleNamespace(
                            type_ids_gpu=self.state.type_ids_gpu.detach().cpu(),
                            eye4=self.state.eye4.detach().cpu(),
                            tri_r=self.state.tri_r,
                            tri_c=self.state.tri_c,
                            tri_sc=self.state.tri_sc.detach().cpu(),
                            b112_sc=self.state.b112_sc.detach().cpu(),
                            mean=self.state.mean.detach().cpu(),
                            inv_std=self.state.inv_std.detach().cpu(),
                            out_bias_act=self.state.out_bias_act.detach().cpu(),
                            t_act=self.state.t_act,
                        )
                        cpu_params = {
                            name: self.optimizer.views[name].detach().cpu().clone().requires_grad_(True)
                            for name in SHORT_NAMES
                        }
                        E_cpu, F_cpu = forward_ef_autograd(sys_cpu, fids_cpu, cpu_params, state_cpu, create_graph=True)
                        loss_cpu, _, _ = compute_ener_loss(
                            E_cpu, F_cpu, sys_cpu.energy[fids_cpu], sys_cpu.force64[fids_cpu],
                            sys_cpu.nat, pref_e, pref_f,
                        )
                        loss_cpu.backward()
                        cpu_check = {}
                        for name in SHORT_NAMES:
                            if not tensor_errs[name]["ok"]:
                                gc = cpu_params[name].grad.detach().to(torch.float64)
                                ga = analytic_grads[name].to(torch.float64)
                                gr = ref_grads_cpu[name].to(torch.float64)
                                dc = max(float(torch.max(torch.abs(gc)).item()), 1.0)
                                cpu_check[name] = {
                                    "analytic_vs_cpu_rel": round(float(torch.max(torch.abs(ga - gc)).item()) / dc, 9),
                                    "musa_ref_vs_cpu_rel": round(float(torch.max(torch.abs(gr - gc)).item()) / dc, 9),
                                }
                        case_entry["cpu_crosscheck"] = cpu_check
                    except Exception as exc_cpu:
                        case_entry["cpu_crosscheck_error"] = str(exc_cpu)

                per_slot_reports.append(case_entry)

        # 2) Test 1-step & optional K-step production MUSAGraph replay vs exact Phase A autograd
        graph_step_report: Dict[str, Any] = {"tested": False, "passed": True}
        multi_step_report: Dict[str, Any] = {"tested": False, "passed": True, "k": self.multi_step_k}
        if len(self.trn_sys_ids) > 0:
            saved_p = self.optimizer.flat_p.detach().clone()
            saved_m = self.optimizer.flat_m.detach().clone()
            saved_v = self.optimizer.flat_v.detach().clone()
            saved_s = self.optimizer.step_idx_gpu.detach().clone()
            saved_nf = self.optimizer.nonfinite_flag_gpu.detach().clone()

            def _run_phase_a_steps(n_steps: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                self.optimizer.flat_p.copy_(saved_p)
                self.optimizer.flat_m.copy_(saved_m)
                self.optimizer.flat_v.copy_(saved_v)
                self.optimizer.step_idx_gpu.zero_()
                self.optimizer.flat_g.zero_()
                self.optimizer.nonfinite_flag_gpu.zero_()
                for s_i in range(n_steps):
                    sid_i = int(self.trn_sys_ids[s_i])
                    sys_i = self.dataset.train_systems[sid_i]
                    fids_i = torch.from_numpy(self.trn_frame_ids_list[s_i].astype(np.int64)).to(dev)
                    pe_i = float(self.pref_e_sched_gpu[s_i].item())
                    pf_i = float(self.pref_f_sched_gpu[s_i].item())
                    ref_pi = {
                        name: self.optimizer.views[name].detach().clone().requires_grad_(True)
                        for name in SHORT_NAMES
                    }
                    Ei, Fi = forward_ef_autograd(sys_i, fids_i, ref_pi, self.state, create_graph=True)
                    loss_i, _, _ = compute_ener_loss(
                        Ei, Fi, sys_i.energy[fids_i], sys_i.force64[fids_i], sys_i.nat, pe_i, pf_i
                    )
                    loss_i.backward()
                    self.optimizer.copy_grads_from_params([ref_pi[n] for n in SHORT_NAMES])
                    self.optimizer.step_triton(zero_grad=True, inc_step=True)
                _sync_device(dev)
                return (
                    self.optimizer.flat_p.detach().cpu().clone(),
                    self.optimizer.flat_m.detach().cpu().clone(),
                    self.optimizer.flat_v.detach().cpu().clone(),
                )

            try:
                # 2a) 1-step check
                self.optimizer.flat_p.copy_(saved_p)
                self.optimizer.flat_m.copy_(saved_m)
                self.optimizer.flat_v.copy_(saved_v)
                self.optimizer.step_idx_gpu.zero_()
                self.optimizer.flat_g.zero_()
                self.optimizer.nonfinite_flag_gpu.zero_()
                if self._use_f1314:
                    self._launch_prep_weights_only()
                self.step(0)
                _sync_device(dev)
                p_graph = self.optimizer.flat_p.detach().cpu().clone()
                step_after = int(self.optimizer.step_idx_gpu.item())
                nf_after = int(self.optimizer.nonfinite_flag_gpu.item())

                p_ref, _, _ = _run_phase_a_steps(1)
                p_diff = float(torch.max(torch.abs(p_graph.to(torch.float64) - p_ref.to(torch.float64))).item())
                g_ok = (step_after == 1) and (nf_after == 0) and bool(torch.isfinite(p_graph).all().item())
                if g_ok:
                    try:
                        torch.testing.assert_close(p_graph, p_ref, atol=1.0e-4, rtol=1.0e-3)
                    except AssertionError:
                        g_ok = False
                if not g_ok:
                    all_passed = False
                graph_step_report = {
                    "tested": True,
                    "passed": g_ok,
                    "step_after": step_after,
                    "nonfinite_flag": nf_after,
                    "param_max_abs": round(p_diff, 9),
                }

                # 2b) Multi-step K-replay parity check (including 2 consecutive replays 0->K->2K + m/v state!)
                if self.multi_step_k > 1 and len(self.slots) == 1 and self.slots[0].graph_multi is not None:
                    k_chk = self.multi_step_k
                    n_replays = 2 if len(self.trn_sys_ids) >= 2 * k_chk else 1
                    total_k = n_replays * k_chk
                    self.optimizer.flat_p.copy_(saved_p)
                    self.optimizer.flat_m.copy_(saved_m)
                    self.optimizer.flat_v.copy_(saved_v)
                    self.optimizer.step_idx_gpu.zero_()
                    self.optimizer.flat_g.zero_()
                    self.optimizer.nonfinite_flag_gpu.zero_()
                    if self._use_f1314:
                        self._launch_prep_weights_only()
                    for _ in range(n_replays):
                        self.step_multi()
                    _sync_device(dev)
                    p_multi = self.optimizer.flat_p.detach().cpu().clone()
                    m_multi = self.optimizer.flat_m.detach().cpu().clone()
                    v_multi = self.optimizer.flat_v.detach().cpu().clone()
                    m_step_after = int(self.optimizer.step_idx_gpu.item())
                    m_nf_after = int(self.optimizer.nonfinite_flag_gpu.item())

                    p_mref, m_mref, v_mref = _run_phase_a_steps(total_k)
                    m_diff = float(torch.max(torch.abs(p_multi.to(torch.float64) - p_mref.to(torch.float64))).item())
                    mom_diff = float(torch.max(torch.abs(m_multi.to(torch.float64) - m_mref.to(torch.float64))).item())
                    v_diff = float(torch.max(torch.abs(v_multi.to(torch.float64) - v_mref.to(torch.float64))).item())
                    mom_rel = mom_diff / max(float(torch.max(torch.abs(m_mref.to(torch.float64))).item()), 1.0)
                    v_rel = v_diff / max(float(torch.max(torch.abs(v_mref.to(torch.float64))).item()), 1.0)
                    m_ok = (
                        (m_step_after == total_k)
                        and (m_nf_after == 0)
                        and bool(torch.isfinite(p_multi).all().item())
                        and bool(torch.isfinite(m_multi).all().item())
                        and bool(torch.isfinite(v_multi).all().item())
                    )
                    if m_ok:
                        try:
                            torch.testing.assert_close(p_multi, p_mref, atol=2.0e-4, rtol=2.0e-3)
                            torch.testing.assert_close(m_multi, m_mref, atol=5.0e-4, rtol=5.0e-3)
                            torch.testing.assert_close(v_multi, v_mref, atol=5.0e-4, rtol=5.0e-3)
                        except AssertionError:
                            m_ok = False
                    if not m_ok:
                        all_passed = False
                    multi_step_report = {
                        "tested": True,
                        "passed": m_ok,
                        "k": k_chk,
                        "replays": n_replays,
                        "total_steps": total_k,
                        "step_after": m_step_after,
                        "nonfinite_flag": m_nf_after,
                        "param_max_abs": round(m_diff, 9),
                        "m_max_abs": round(mom_diff, 9),
                        "m_max_rel": round(mom_rel, 9),
                        "v_max_abs": round(v_diff, 9),
                        "v_max_rel": round(v_rel, 9),
                    }
            finally:
                self.optimizer.flat_p.copy_(saved_p)
                self.optimizer.flat_m.copy_(saved_m)
                self.optimizer.flat_v.copy_(saved_v)
                self.optimizer.step_idx_gpu.copy_(saved_s)
                self.optimizer.nonfinite_flag_gpu.copy_(saved_nf)
                self.optimizer.flat_g.zero_()
                if self._use_f1314:
                    self._launch_prep_weights_only()
                _sync_device(dev)

        self.optimizer.zero_grad()
        return {
            "passed": all_passed,
            "lean_fitting": self.lean_fitting,
            "fit_mode": self.fit_mode,
            "edge_bwd_mode": self.edge_bwd_mode,
            "use_edge_cache": self.use_edge_cache,
            "use_par_k1": self.use_par_k1,
            "use_par_k13": self.use_par_k13,
            "edge_bn_override": self.edge_bn_override,
            "bf16_fit": self.bf16_fit,
            "fused_pass": self.fused_pass,
            "use_f67": self._use_f67,
            "use_f1314": self._use_f1314,
            "multi_step_k": self.multi_step_k,
            "graph_captured": self.graph_captured,
            "max_abs": round(max_abs_overall, 9),
            "max_rel": round(max_rel_overall, 9),
            "graph_step0_check": graph_step_report,
            "multi_step_check": multi_step_report,
            "cases": per_slot_reports,
        }

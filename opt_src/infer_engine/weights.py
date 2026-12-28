"""Shared DPA4C Nano weight loader, active-type table builder, and GPU neighbor list.

Strict compliance:
  - TF32 disabled everywhere.
  - TORCH_USE_MUSA_DOUBLE_CAST=0.
  - Exact FP64 out_bias (out_bias + bias_atom_e, NO out_std scaling).
  - Exact 10-bit shift packing: packed = (j << 10) | s_id (supports N <= 2M, NS <= 1024).
  - Supports arbitrary triclinic cells and multi-image PBC.
"""

from __future__ import annotations

import json
import math
import operator
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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

EV_A3_TO_GPA = 160.2176634
PACK_SHIFT_BITS = 10
PACK_SHIFT_MASK = (1 << PACK_SHIFT_BITS) - 1  # 1023
SPLINE_M = 512
SPLINE_FINE_M = 1024
SPLINE_TOTAL_M = SPLINE_M + SPLINE_FINE_M  # 1536 bins (192 KiB; only 48 KiB hot in L1 for r >= 1.5 A)
SPLINE_RCUT = 6.0
SPLINE_FINE_RCUT = 1.0


def _fma32(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Vectorized FP32 FMA matching device `fmaf(a, b, c)` rounding."""
    return (a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64)).astype(np.float32)


def _build_and_verify_radial_spline(
    freqs_cpu: torch.Tensor,
    w1_g_cpu: torch.Tensor,
    w1_v_cpu: torch.Tensor,
    w2_cpu: torch.Tensor,
    num_bins: int = SPLINE_M,
    rcut: float = SPLINE_RCUT,
    fine_bins: int = SPLINE_FINE_M,
    fine_rcut: float = SPLINE_FINE_RCUT,
) -> Tuple[torch.Tensor, bool, Tuple[float, float]]:
    """Build and rigorously self-verify a 2-zone [M + M_fine, 8, 4] FP32 cubic Hermite radial table.

    Layout (128 B/bin = 1 L1 cache line, physical displacement s = r - r_i):
      - Coarse zone [0 .. M-1]:         r in [0, 6.0] A, step h = 6/512 = 3/256 (exact binary float)
      - Fine short-r zone [M .. M+Mf-1]: r in [0, 1.0) A, step h_f = 1/1024 = 2^-10 (exact binary float)
    For all physical edges r >= 1.5 A, kernels touch only coarse bins 128..511 (48 KiB, 100% L1-resident)
    while r < 1.0 A routes to the fine zone for full-domain accuracy down to r -> 0.

    Verification evaluates exact FP32 FMA Horner arithmetic across the ENTIRE [0, rcut] domain at
    11 interior samples/bin (including Gauss-Legendre derivative-error extrema) plus +-1 ULP knot
    neighbors for every reachable bin. Returns (tab_cpu_f32, verified_bool, (max_env_dy, max_env_ddy)).
    """
    total_bins = int(num_bins) + int(fine_bins)
    freqs64 = freqs_cpu.detach().cpu().to(torch.float64).numpy().reshape(16)
    w1g64 = w1_g_cpu.detach().cpu().to(torch.float64).numpy().reshape(16, 24)
    w1v64 = w1_v_cpu.detach().cpu().to(torch.float64).numpy().reshape(16, 24)
    w2_64 = w2_cpu.detach().cpu().to(torch.float64).numpy().reshape(24, 8)

    if not (
        np.all(np.isfinite(freqs64))
        and np.all(np.isfinite(w1g64))
        and np.all(np.isfinite(w1v64))
        and np.all(np.isfinite(w2_64))
    ):
        return torch.zeros((total_bins, 8, 4), dtype=torch.float32), False, (float("inf"), float("inf"))

    # Analytical conditioning & gate-Lipschitz cap (#363/#376 QA P1 + Astra counterexample guard):
    # reject high-frequency or steep-SwiGLU checkpoints that could alias the 512/1024-bin spline grid.
    # For phi_k(r) = f_k * sinc(f_k r), max_{z>=0} |d(sinc z)/dz| = 0.43618... <= 0.44 (at z ~= 2.0816),
    # so L_g = max_j sum_k (0.44 * f_k^2) * |w1g_{k,j}| rigorously upper-bounds max_r |d g_j / dr|.
    lg_bound = float(np.max(np.sum((0.44 * (freqs64[:, None] ** 2)) * np.abs(w1g64), axis=0)))
    if (
        float(np.max(np.abs(freqs64))) > 32.0
        or float(np.max(np.abs(w1g64))) > 64.0
        or float(np.max(np.abs(w1v64))) > 128.0
        or float(np.max(np.abs(w2_64))) > 64.0
        or lg_bound > 2000.0
    ):
        return torch.zeros((total_bins, 8, 4), dtype=torch.float32), False, (float("inf"), float("inf"))

    def _exact_radial_f64(r_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z = r_np[:, None] * freqs64[None, :]
        small = np.abs(z) < 1.0e-6
        zs = np.where(small, 1.0, z)
        sinc_z = np.where(
            small,
            1.0 - (z * z) / 6.0 + (z ** 4) / 120.0 - (z ** 6) / 5040.0,
            np.sin(zs) / zs,
        )
        dsinc_dz = np.where(
            small,
            -z / 3.0 + (z ** 3) / 30.0 - (z ** 5) / 840.0,
            (zs * np.cos(zs) - np.sin(zs)) / (zs * zs),
        )
        # DPA4C Nano radial Bessel basis: phi_k(r) = sin(f_k * r) / r = f_k * sinc(f_k * r)
        b = freqs64[None, :] * sinc_z
        db = (freqs64[None, :] ** 2) * dsinc_dz
        g = b @ w1g64
        dg = db @ w1g64
        v = b @ w1v64
        dv = db @ w1v64
        # Overflow-safe FP64 sigmoid
        pos = g >= 0.0
        g_pos = np.where(pos, g, 0.0)
        g_neg = np.where(pos, 0.0, g)
        eg_neg = np.exp(g_neg)
        sig = np.where(pos, 1.0 / (1.0 + np.exp(-g_pos)), eg_neg / (1.0 + eg_neg))
        silu = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))
        h_act = silu * v
        dh_act = dsilu * dg * v + silu * dv
        return h_act @ w2_64, dh_act @ w2_64

    def _build_zone(m_bins: int, r_max: float) -> Tuple[np.ndarray, float, np.ndarray]:
        h = float(r_max) / float(m_bins)
        knots = np.arange(m_bins + 1, dtype=np.float64) * h
        yk, dyk = _exact_radial_f64(knots)
        y0, y1 = yk[:-1], yk[1:]
        v0, v1 = dyk[:-1], dyk[1:]
        delta = (y1 - y0) / h
        a_c = y0
        b_c = v0
        c_c = (3.0 * delta - 2.0 * v0 - v1) / h
        d_c = (v0 + v1 - 2.0 * delta) / (h * h)
        zone_tab = np.ascontiguousarray(np.stack([a_c, b_c, c_c, d_c], axis=-1), dtype=np.float32)
        return zone_tab, h, knots

    tab_coarse, hc64, kc64 = _build_zone(num_bins, rcut)
    tab_fine, hf64, kf64 = _build_zone(fine_bins, fine_rcut)
    tab_np = np.ascontiguousarray(np.concatenate([tab_coarse, tab_fine], axis=0), dtype=np.float32)

    if not np.all(np.isfinite(tab_np)):
        return torch.zeros((total_bins, 8, 4), dtype=torch.float32), False, (float("inf"), float("inf"))

    # Rigorous full-domain [0, rcut] verification with 11 interior points/bin + +-1 ULP knot neighbors
    # using exact FP32 FMA evaluation order matching device `spline_bin_and_s` + Horner kernels.
    ts = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 1.0, 9, dtype=np.float64),
                np.array([(3.0 - math.sqrt(3.0)) / 6.0, (3.0 + math.sqrt(3.0)) / 6.0], dtype=np.float64),
            ]
        )
    )
    c_start = max(int(math.floor(fine_rcut / hc64)), 0)
    pts_c = ((np.arange(c_start, num_bins, dtype=np.float64)[:, None] + ts[None, :]) * hc64).ravel().astype(np.float32)
    pts_f = ((np.arange(fine_bins, dtype=np.float64)[:, None] + ts[None, :]) * hf64).ravel().astype(np.float32)
    kc32 = kc64[c_start:].astype(np.float32)
    kf32 = kf64.astype(np.float32)
    rcut32 = np.float32(rcut)
    fine_rcut32 = np.float32(fine_rcut)
    pts32 = np.clip(
        np.concatenate(
            [
                pts_c,
                pts_f,
                np.nextafter(kc32[1:], np.float32(0.0)),
                np.nextafter(kc32[:-1], np.float32(rcut + 1.0)),
                np.nextafter(kf32[1:], np.float32(0.0)),
                np.nextafter(kf32[:-1], np.float32(fine_rcut + 1.0)),
                np.array(
                    [
                        np.float32(0.0),
                        np.nextafter(fine_rcut32, np.float32(0.0)),
                        fine_rcut32,
                        np.nextafter(fine_rcut32, np.float32(rcut + 1.0)),
                        rcut32,
                    ],
                    dtype=np.float32,
                ),
            ]
        ),
        np.float32(0.0),
        rcut32,
    )

    hc32 = np.float32(rcut / float(num_bins))
    inv_hc32 = np.float32(float(num_bins) / rcut)
    hf32 = np.float32(fine_rcut / float(fine_bins))
    inv_hf32 = np.float32(float(fine_bins) / fine_rcut)

    rtab = np.minimum(np.maximum(pts32, np.float32(0.0)), rcut32)
    is_fine = rtab < fine_rcut32

    bf = np.clip((rtab * inv_hf32).astype(np.int32), 0, fine_bins - 1)
    sf = _fma32(-bf.astype(np.float32), np.full_like(rtab, hf32), rtab)
    prev_f = sf < np.float32(0.0)
    bf = np.maximum(bf - prev_f.astype(np.int32), 0)
    sf = np.where(prev_f, sf + hf32, sf).astype(np.float32)

    bc = np.minimum((rtab * inv_hc32).astype(np.int32), num_bins - 1)
    sc_c = _fma32(-bc.astype(np.float32), np.full_like(rtab, hc32), rtab)
    prev_c = sc_c < np.float32(0.0)
    bc = np.maximum(bc - prev_c.astype(np.int32), 0)
    sc_c = np.where(prev_c, sc_c + hc32, sc_c).astype(np.float32)

    bidx = np.where(is_fine, num_bins + bf, bc)
    s32 = np.where(is_fine, sf, sc_c).astype(np.float32)

    q = tab_np[bidx]
    sc = s32[:, None]
    s15 = np.float32(1.5) * sc
    s2 = np.float32(2.0) * sc
    y_sp = _fma32(_fma32(_fma32(q[..., 3], sc, q[..., 2]), sc, q[..., 1]), sc, q[..., 0]).astype(np.float64)
    dy_sp = _fma32(_fma32(q[..., 3], s15, q[..., 2]), s2, q[..., 1]).astype(np.float64)
    if not (np.all(np.isfinite(y_sp)) and np.all(np.isfinite(dy_sp))):
        return torch.from_numpy(tab_np), False, (float("inf"), float("inf"))

    pts64 = pts32.astype(np.float64)
    y_ex, dy_ex = _exact_radial_f64(pts64)
    u_env = np.clip((rcut - pts64) / rcut, 0.0, 1.0)
    x_env = 1.0 - u_env
    env = (u_env ** 4) * (1.0 + x_env * (4.0 + x_env * (10.0 + x_env * (20.0 + x_env * 35.0))))

    err_y_w = env[:, None] * np.abs(y_sp - y_ex)
    err_dy_w = env[:, None] * np.abs(dy_sp - dy_ex)
    rel_y_all = err_y_w / np.maximum(env[:, None] * np.abs(y_ex), 1.0)
    rel_dy_all = err_dy_w / np.maximum(env[:, None] * np.abs(dy_ex), 1.0)

    max_rel_y_all = float(np.max(rel_y_all))
    max_edy_all = float(np.max(err_dy_w))
    max_rel_dy_all = float(np.max(rel_dy_all))
    m_10 = pts64 >= 1.0
    m_15 = pts64 >= 1.5
    max_ey_10 = float(np.max(err_y_w[m_10])) if np.any(m_10) else float("inf")
    max_edy_10 = float(np.max(err_dy_w[m_10])) if np.any(m_10) else float("inf")
    max_ey_15 = float(np.max(err_y_w[m_15])) if np.any(m_15) else float("inf")
    max_edy_15 = float(np.max(err_dy_w[m_15])) if np.any(m_15) else float("inf")
    verified = (
        max_rel_y_all <= 1.0e-5
        and max_edy_all <= 1.5e-3
        and max_rel_dy_all <= 5.0e-4
        and max_ey_10 <= 5.0e-5
        and max_edy_10 <= 1.5e-3
        and max_ey_15 <= 1.5e-5
        and max_edy_15 <= 4.0e-4
    )
    tab_t = torch.from_numpy(tab_np)
    if not bool(torch.isfinite(tab_t).all().item()):
        return torch.zeros((total_bins, 8, 4), dtype=torch.float32), False, (float("inf"), float("inf"))
    return tab_t, bool(verified), (max_ey_10, max_edy_all)


def _cell_heights(cell: np.ndarray) -> Tuple[float, List[float]]:
    """Compute |det(cell)| and the three perpendicular face heights for any triclinic cell."""
    cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    vol = abs(float(np.linalg.det(cell)))
    heights: List[float] = []
    for d in range(3):
        area = float(np.linalg.norm(np.cross(cell[(d + 1) % 3], cell[(d + 2) % 3])))
        heights.append(vol / max(area, 1e-12))
    return vol, heights


def build_shift_table(
    cell: np.ndarray,
    r_list: float,
) -> Tuple[np.ndarray, Tuple[int, int, int], List[float]]:
    """Build exact periodic shift vectors covering all images within r_list for any triclinic cell.

    Uses `floor(r_list / h) + 1` (safe at exact divisibility + wrapping boundaries) and
    guarantees NS <= 1024 (10-bit shift id) by pruning unreachable lattice shifts if needed.
    """
    cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    vol, heights = _cell_heights(cell)
    if vol <= 1e-12:
        raise ValueError(f"Degenerate simulation cell with |det(cell)|={vol}")
    nrep = tuple(int(math.floor(r_list / max(h, 1e-6))) + 1 for h in heights)
    total = (2 * nrep[0] + 1) * (2 * nrep[1] + 1) * (2 * nrep[2] + 1)

    if total <= 1024:
        shifts = [
            sx * cell[0] + sy * cell[1] + sz * cell[2]
            for sx in range(-nrep[0], nrep[0] + 1)
            for sy in range(-nrep[1], nrep[1] + 1)
            for sz in range(-nrep[2], nrep[2] + 1)
        ]
        return np.asarray(shifts, dtype=np.float64), nrep, heights

    # Prune lattice shifts whose minimum distance between wrapped [0,1)^3 boxes exceeds r_list.
    # For any x_i, x_j in [0,1)^3, |(x_j - x_i) + S| >= max(0, |S| - diag_max) where
    # diag_max = max_{e in {-1,1}^3} |e_0 a + e_1 b + e_2 c|.
    corners = np.array(
        [
            e0 * cell[0] + e1 * cell[1] + e2 * cell[2]
            for e0 in (-1.0, 1.0)
            for e1 in (-1.0, 1.0)
            for e2 in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    diag_max = float(np.max(np.linalg.norm(corners, axis=1)))
    max_s_norm = r_list + diag_max + 1e-6
    shifts = []
    for sx in range(-nrep[0], nrep[0] + 1):
        for sy in range(-nrep[1], nrep[1] + 1):
            for sz in range(-nrep[2], nrep[2] + 1):
                sv = sx * cell[0] + sy * cell[1] + sz * cell[2]
                if float(np.linalg.norm(sv)) <= max_s_norm:
                    shifts.append(sv)
    if len(shifts) > 1024:
        raise ValueError(
            f"Shift table size {len(shifts)} exceeds 10-bit limit (1024) for cell heights={heights}"
        )
    return np.asarray(shifts, dtype=np.float64), nrep, heights


# ==============================================================================
# Triton neighbor list fallback for single-frame evaluation
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _wrap_positions_kernel(
        X_in_ptr,      # [N, 3] float64
        X_out_ptr,     # [N, 3] float64 (may alias X_in_ptr)
        CELL_ptr,      # [3, 3] float64
        INV_CELL_ptr,  # [3, 3] float64
        N,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        x = tl.load(X_in_ptr + idx * 3 + 0, mask=m, other=0.0)
        y = tl.load(X_in_ptr + idx * 3 + 1, mask=m, other=0.0)
        z = tl.load(X_in_ptr + idx * 3 + 2, mask=m, other=0.0)
        a0 = tl.load(CELL_ptr + 0); a1 = tl.load(CELL_ptr + 1); a2 = tl.load(CELL_ptr + 2)
        b0 = tl.load(CELL_ptr + 3); b1 = tl.load(CELL_ptr + 4); b2 = tl.load(CELL_ptr + 5)
        c0 = tl.load(CELL_ptr + 6); c1 = tl.load(CELL_ptr + 7); c2 = tl.load(CELL_ptr + 8)
        i00 = tl.load(INV_CELL_ptr + 0); i01 = tl.load(INV_CELL_ptr + 1); i02 = tl.load(INV_CELL_ptr + 2)
        i10 = tl.load(INV_CELL_ptr + 3); i11 = tl.load(INV_CELL_ptr + 4); i12 = tl.load(INV_CELL_ptr + 5)
        i20 = tl.load(INV_CELL_ptr + 6); i21 = tl.load(INV_CELL_ptr + 7); i22 = tl.load(INV_CELL_ptr + 8)
        fx = x * i00 + y * i10 + z * i20
        fy = x * i01 + y * i11 + z * i21
        fz = x * i02 + y * i12 + z * i22
        sx = tl.floor(fx)
        sy = tl.floor(fy)
        sz = tl.floor(fz)
        nx = x - (sx * a0 + sy * b0 + sz * c0)
        ny = y - (sx * a1 + sy * b1 + sz * c1)
        nz = z - (sx * a2 + sy * b2 + sz * c2)
        tl.store(X_out_ptr + idx * 3 + 0, nx, mask=m)
        tl.store(X_out_ptr + idx * 3 + 1, ny, mask=m)
        tl.store(X_out_ptr + idx * 3 + 2, nz, mask=m)


    @triton.jit
    def _nblist_allpairs_kernel(
        X_ptr,       # [N, 3] float64 (wrapped)
        SHIFTS_ptr,  # [NS, 3] float64
        NBR_ptr,     # [N, CAP] int32  (packed: (j << 10) | s_id)
        CNT_ptr,     # [N] int32
        ERR_ptr,     # [1] int32
        N,
        NS,
        CAP,
        R_LIST_SQ: tl.constexpr,
        BJ: tl.constexpr,
    ):
        i = tl.program_id(0)
        if i >= N:
            return
        i64 = i.to(tl.int64)
        xi = tl.load(X_ptr + i * 3 + 0)
        yi = tl.load(X_ptr + i * 3 + 1)
        zi = tl.load(X_ptr + i * 3 + 2)

        cnt = tl.full((), 0, dtype=tl.int32)
        for s in range(0, NS):
            sx = tl.load(SHIFTS_ptr + s * 3 + 0)
            sy = tl.load(SHIFTS_ptr + s * 3 + 1)
            sz = tl.load(SHIFTS_ptr + s * 3 + 2)
            is_zero_shift = (sx == 0.0) & (sy == 0.0) & (sz == 0.0)
            for j0 in range(0, N, BJ):
                j = j0 + tl.arange(0, BJ)
                m = j < N
                xj = tl.load(X_ptr + j * 3 + 0, mask=m, other=0.0)
                yj = tl.load(X_ptr + j * 3 + 1, mask=m, other=0.0)
                zj = tl.load(X_ptr + j * 3 + 2, mask=m, other=0.0)
                dx = (xj - xi) + sx
                dy = (yj - yi) + sy
                dz = (zj - zi) + sz
                r2 = dx * dx + dy * dy + dz * dz
                keep = m & (r2 <= R_LIST_SQ) & ((j != i) | (~is_zero_shift))
                k_i32 = keep.to(tl.int32)
                n_hit = tl.sum(k_i32, axis=0)
                if n_hit > 0:
                    pos = tl.cumsum(k_i32, axis=0) - 1 + cnt
                    packed = (j << 10) | s
                    in_cap = keep & (pos < CAP)
                    tl.store(NBR_ptr + i64 * CAP + pos, packed, mask=in_cap)
                    cnt = cnt + n_hit
        if cnt > CAP:
            tl.atomic_max(ERR_ptr, cnt)
            cnt = tl.minimum(cnt, CAP)
        tl.store(CNT_ptr + i, cnt)


    @triton.jit
    def _cell_count_kernel(
        X_ptr,
        INV_CELL_ptr,
        ATOM_CELL_ptr,
        CELL_CNT_ptr,
        N,
        NX,
        NY,
        NZ,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        x = tl.load(X_ptr + idx * 3 + 0, mask=m, other=0.0)
        y = tl.load(X_ptr + idx * 3 + 1, mask=m, other=0.0)
        z = tl.load(X_ptr + idx * 3 + 2, mask=m, other=0.0)
        i00 = tl.load(INV_CELL_ptr + 0); i01 = tl.load(INV_CELL_ptr + 1); i02 = tl.load(INV_CELL_ptr + 2)
        i10 = tl.load(INV_CELL_ptr + 3); i11 = tl.load(INV_CELL_ptr + 4); i12 = tl.load(INV_CELL_ptr + 5)
        i20 = tl.load(INV_CELL_ptr + 6); i21 = tl.load(INV_CELL_ptr + 7); i22 = tl.load(INV_CELL_ptr + 8)
        fx = x * i00 + y * i10 + z * i20
        fy = x * i01 + y * i11 + z * i21
        fz = x * i02 + y * i12 + z * i22
        fx = fx - tl.floor(fx)
        fy = fy - tl.floor(fy)
        fz = fz - tl.floor(fz)
        cx = tl.minimum(tl.maximum(tl.floor(fx * NX).to(tl.int32), 0), NX - 1)
        cy = tl.minimum(tl.maximum(tl.floor(fy * NY).to(tl.int32), 0), NY - 1)
        cz = tl.minimum(tl.maximum(tl.floor(fz * NZ).to(tl.int32), 0), NZ - 1)
        cid = (cx * NY + cy) * NZ + cz
        tl.store(ATOM_CELL_ptr + idx, cid, mask=m)
        tl.atomic_add(CELL_CNT_ptr + cid, 1, mask=m)


    @triton.jit
    def _cell_scatter_kernel(
        ATOM_CELL_ptr,
        CELL_CUR_ptr,
        CELL_ATOMS_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        cid = tl.load(ATOM_CELL_ptr + idx, mask=m, other=0)
        slot = tl.atomic_add(CELL_CUR_ptr + cid, 1, mask=m)
        tl.store(CELL_ATOMS_ptr + slot, idx.to(tl.int32), mask=m)


    @triton.jit
    def _cell_nblist_kernel(
        X_ptr,
        CELL_ptr,
        INV_CELL_ptr,
        CELL_OFF_ptr,
        CELL_ATOMS_ptr,
        NBR_ptr,
        CNT_ptr,
        ERR_ptr,
        N,
        NX,
        NY,
        NZ,
        CAP,
        R_LIST_SQ: tl.constexpr,
        BJ: tl.constexpr,
    ):
        """O(N) 3D fractional cell-list builder for boxes with all heights > 2 * r_list (wrapped X)."""
        i = tl.program_id(0)
        if i >= N:
            return
        i64 = i.to(tl.int64)
        xi = tl.load(X_ptr + i * 3 + 0)
        yi = tl.load(X_ptr + i * 3 + 1)
        zi = tl.load(X_ptr + i * 3 + 2)

        a0 = tl.load(CELL_ptr + 0); a1 = tl.load(CELL_ptr + 1); a2 = tl.load(CELL_ptr + 2)
        b0 = tl.load(CELL_ptr + 3); b1 = tl.load(CELL_ptr + 4); b2 = tl.load(CELL_ptr + 5)
        c0 = tl.load(CELL_ptr + 6); c1 = tl.load(CELL_ptr + 7); c2 = tl.load(CELL_ptr + 8)

        i00 = tl.load(INV_CELL_ptr + 0); i01 = tl.load(INV_CELL_ptr + 1); i02 = tl.load(INV_CELL_ptr + 2)
        i10 = tl.load(INV_CELL_ptr + 3); i11 = tl.load(INV_CELL_ptr + 4); i12 = tl.load(INV_CELL_ptr + 5)
        i20 = tl.load(INV_CELL_ptr + 6); i21 = tl.load(INV_CELL_ptr + 7); i22 = tl.load(INV_CELL_ptr + 8)

        fx = xi * i00 + yi * i10 + zi * i20
        fy = xi * i01 + yi * i11 + zi * i21
        fz = xi * i02 + yi * i12 + zi * i22
        fx = fx - tl.floor(fx)
        fy = fy - tl.floor(fy)
        fz = fz - tl.floor(fz)
        cx0 = tl.minimum(tl.maximum(tl.floor(fx * NX).to(tl.int32), 0), NX - 1)
        cy0 = tl.minimum(tl.maximum(tl.floor(fy * NY).to(tl.int32), 0), NY - 1)
        cz0 = tl.minimum(tl.maximum(tl.floor(fz * NZ).to(tl.int32), 0), NZ - 1)

        cnt = tl.full((), 0, dtype=tl.int32)
        for dx_c in range(-1, 2):
            ncx = cx0 + dx_c
            if ncx < 0:
                ncx += NX
            elif ncx >= NX:
                ncx -= NX
            for dy_c in range(-1, 2):
                ncy = cy0 + dy_c
                if ncy < 0:
                    ncy += NY
                elif ncy >= NY:
                    ncy -= NY
                for dz_c in range(-1, 2):
                    ncz = cz0 + dz_c
                    if ncz < 0:
                        ncz += NZ
                    elif ncz >= NZ:
                        ncz -= NZ
                    cid = (ncx * NY + ncy) * NZ + ncz
                    lo = tl.load(CELL_OFF_ptr + cid)
                    hi = tl.load(CELL_OFF_ptr + cid + 1)
                    for p0 in range(lo, hi, BJ):
                        p = p0 + tl.arange(0, BJ)
                        m = p < hi
                        j = tl.load(CELL_ATOMS_ptr + p, mask=m, other=0)
                        xj = tl.load(X_ptr + j * 3 + 0, mask=m, other=0.0)
                        yj = tl.load(X_ptr + j * 3 + 1, mask=m, other=0.0)
                        zj = tl.load(X_ptr + j * 3 + 2, mask=m, other=0.0)
                        ddx = xj - xi
                        ddy = yj - yi
                        ddz = zj - zi
                        dfx = ddx * i00 + ddy * i10 + ddz * i20
                        dfy = ddx * i01 + ddy * i11 + ddz * i21
                        dfz = ddx * i02 + ddy * i12 + ddz * i22
                        sx = -tl.floor(dfx + 0.5)
                        sy = -tl.floor(dfy + 0.5)
                        sz = -tl.floor(dfz + 0.5)
                        rx = ddx + sx * a0 + sy * b0 + sz * c0
                        ry = ddy + sx * a1 + sy * b1 + sz * c1
                        rz = ddz + sx * a2 + sy * b2 + sz * c2
                        r2 = rx * rx + ry * ry + rz * rz
                        keep = m & (j != i) & (r2 <= R_LIST_SQ)
                        k_i32 = keep.to(tl.int32)
                        n_hit = tl.sum(k_i32, axis=0)
                        if n_hit > 0:
                            pos = tl.cumsum(k_i32, axis=0) - 1 + cnt
                            sxi = sx.to(tl.int32) + 1
                            syi = sy.to(tl.int32) + 1
                            szi = sz.to(tl.int32) + 1
                            sid = (sxi * 3 + syi) * 3 + szi
                            packed = (j << 10) | sid
                            in_cap = keep & (pos < CAP)
                            tl.store(NBR_ptr + i64 * CAP + pos, packed, mask=in_cap)
                            cnt = cnt + n_hit
        if cnt > CAP:
            tl.atomic_max(ERR_ptr, cnt)
            cnt = tl.minimum(cnt, CAP)
        tl.store(CNT_ptr + i, cnt)


def _neighbor_list_class():
    try:
        from gpu_md.neighbor import TriclinicNeighborList
    except ImportError:
        from opt_src.gpu_md.neighbor import TriclinicNeighborList
    return TriclinicNeighborList


def build_neighbor_list_gpu(
    coords_np: np.ndarray,
    cell_np: np.ndarray,
    r_list: float,
    device: torch.device,
    init_cap: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build exact triclinic multi-image neighbor list on GPU for single-point evaluation.

    Returns (x_wrapped_f64, nbr_packed_i32, nbr_cnt_i32, shifts_f64, cap).
    """
    coords_np = np.asarray(coords_np, dtype=np.float64).reshape(-1, 3)
    n = int(coords_np.shape[0])
    if n >= (1 << (31 - PACK_SHIFT_BITS)):
        raise ValueError(f"Atom count {n} exceeds signed 32-bit packing capacity with {PACK_SHIFT_BITS}-bit shift")
    cell_np = np.asarray(cell_np, dtype=np.float64).reshape(3, 3)
    vol, _ = _cell_heights(cell_np)
    if vol <= 1e-12:
        raise ValueError(f"Degenerate cell volume {vol}")
    if isinstance(device, str):
        device = torch.device(device)
    cap = max(64, ((int(init_cap) + 63) // 64) * 64)
    x_gpu = torch.tensor(coords_np, dtype=torch.float64, device=device).contiguous()
    if n == 0:
        # TriclinicNeighborList requires at least one atom.
        shifts_np, _, _ = build_shift_table(cell_np, r_list)
        nbr = torch.empty((0, cap), dtype=torch.int32, device=device)
        cnt = torch.empty((0,), dtype=torch.int32, device=device)
        shifts = torch.tensor(shifts_np, dtype=torch.float64, device=device).contiguous()
        return x_gpu, nbr, cnt, shifts, cap

    # The native MD library only supports MUSA. Never let its internal
    # Triton fallback run when the caller requires precompiled kernels.
    if device.type == "musa":
        backend = os.environ.get("DPA_MD_BACKEND", "auto").strip().lower()
        require_native = backend == "native" or os.environ.get("TRITON_CACHE_FILES", "").strip() == "0"
        TriclinicNeighborList = None
        try:
            if backend != "triton":
                TriclinicNeighborList = _neighbor_list_class()
        except ImportError as exc:
            if require_native:
                raise RuntimeError("Cannot import native MUSA MD neighbor list, Triton JIT disabled") from exc
        if TriclinicNeighborList is not None:
            nl = TriclinicNeighborList(
                n_atoms=n, cell_np=cell_np, rcut=float(r_list), r_skin=0.0,
                rebuild_thresh=1e9, initial_cap=cap, device=device, need_rev_slot=False,
            )
            if nl._native_lib is not None:
                nl.build(x_gpu, wrap=True)
                return x_gpu, nl.nbr_packed, nl.nbr_cnt, nl.shifts_gpu, int(nl.cap)
            del nl
        if require_native:
            raise RuntimeError("Native MUSA MD neighbor list unavailable, Triton JIT disabled")

    if not HAS_TRITON:
        raise RuntimeError("GPU neighbor list requires native MUSA MD or Triton")
    inv_cell_np = np.linalg.inv(cell_np)
    shifts_np, _, heights = build_shift_table(cell_np, r_list)
    cell_gpu = torch.tensor(cell_np, dtype=torch.float64, device=device).contiguous()
    inv_cell_gpu = torch.tensor(inv_cell_np, dtype=torch.float64, device=device).contiguous()
    _wrap_positions_kernel[(triton.cdiv(n, 256),)](
        x_gpu, x_gpu, cell_gpu, inv_cell_gpu, n, 256, num_warps=4
    )

    # Compute capped cell grid dimensions first so floor(h / r_safe) >= 3 is guaranteed
    # without IEEE-754 boundary rounding to 2, and nx*ny*nz <= 64^3 prevents int32 overflow.
    r_safe = float(r_list) + 1e-6
    dims = [min(int(math.floor(h / r_safe)), 64) for h in heights]
    use_cell = (n > 512) and (min(dims) >= 3)
    if use_cell:
        nx, ny, nz = dims
        ncells = nx * ny * nz
        atom_cell = torch.empty((n,), dtype=torch.int32, device=device)
        cell_cnt = torch.zeros((ncells,), dtype=torch.int32, device=device)
        _cell_count_kernel[(triton.cdiv(n, 256),)](
            x_gpu, inv_cell_gpu, atom_cell, cell_cnt, n, nx, ny, nz, 256, num_warps=4
        )
        cell_off = torch.zeros((ncells + 1,), dtype=torch.int32, device=device)
        torch.cumsum(cell_cnt, dim=0, dtype=torch.int32, out=cell_off[1:])
        cell_cur = cell_off[:-1].clone()
        cell_atoms = torch.empty((n,), dtype=torch.int32, device=device)
        _cell_scatter_kernel[(triton.cdiv(n, 256),)](
            atom_cell, cell_cur, cell_atoms, n, 256, num_warps=4
        )
        s27 = np.asarray(
            [
                sx * cell_np[0] + sy * cell_np[1] + sz * cell_np[2]
                for sx in (-1, 0, 1)
                for sy in (-1, 0, 1)
                for sz in (-1, 0, 1)
            ],
            dtype=np.float64,
        )
        shifts_gpu = torch.tensor(s27, dtype=torch.float64, device=device).contiguous()
    else:
        shifts_gpu = torch.tensor(shifts_np, dtype=torch.float64, device=device).contiguous()

    r_list_sq = float(r_list * r_list)
    while True:
        nbr = torch.empty((n, cap), dtype=torch.int32, device=device)
        cnt = torch.empty((n,), dtype=torch.int32, device=device)
        err = torch.zeros((1,), dtype=torch.int32, device=device)
        if use_cell:
            _cell_nblist_kernel[(n,)](
                x_gpu,
                cell_gpu,
                inv_cell_gpu,
                cell_off,
                cell_atoms,
                nbr,
                cnt,
                err,
                n,
                nx,
                ny,
                nz,
                cap,
                r_list_sq,
                32,
                num_warps=4,
            )
        else:
            _nblist_allpairs_kernel[(n,)](
                x_gpu,
                shifts_gpu,
                nbr,
                cnt,
                err,
                n,
                int(shifts_gpu.shape[0]),
                cap,
                r_list_sq,
                64,
                num_warps=4,
            )
        ovf = int(err.item())
        if ovf == 0:
            break
        cap = ((ovf + 63) // 64) * 64

    return x_gpu, nbr, cnt, shifts_gpu, cap


# ==============================================================================
# Shared DPA4C Nano Weights & Active-Type Tables
# ==============================================================================

def _pack_wsk4(mat: torch.Tensor) -> torch.Tensor:
    """Permute intact FP32 quartets to [panel, octet, K partition, lane, 4]."""
    k, c = mat.shape
    if mat.dtype != torch.float32 or (k, c) not in ((64, 96), (96, 96), (96, 64)):
        raise ValueError("Expected FP32 split-K fitting matrix")
    out = torch.zeros((k // 4 + 1, c, 4), dtype=torch.float32)
    src = mat.reshape(4, k // 16, 4, c // 8, 8)
    out[:-1] = src.permute(1, 3, 0, 4, 2).reshape(-1, c, 4)
    return out


def _pack_owner4_pk4(mat: torch.Tensor) -> torch.Tensor:
    """Pack FP32 [K,C] on the host, retaining a zero guard panel."""
    k, c = mat.shape
    if mat.dtype != torch.float32 or (k, c) not in ((64, 96), (96, 96), (96, 64)):
        raise ValueError("Expected FP32 owner4 fitting matrix")
    panels = mat.reshape(k // 4, 4, c).transpose(1, 2)
    groups = panels.reshape(4, k // 16, 4, c // 4, 4)
    out = torch.zeros((k // 4 + 1, c, 4), dtype=torch.float32)
    dst = out[:-1].reshape(groups.shape)
    for w in range(4):
        for strip in range(4):
            dst[w, :, strip] = groups[w, :, w ^ strip]
    return out


@dataclass(frozen=True)
class ActiveTypeTables:
    """Compact GPU tables for the active atom types of a system."""

    t_act: int
    unique_type_ids: Tuple[int, ...]
    scale8: torch.Tensor       # [T_act^2, 8] float32
    shift8: torch.Tensor       # [T_act^2, 8] float32
    scale16: torch.Tensor      # [T_act^2, 16] float32 (cols 8..15 = 0)
    shift16: torch.Tensor      # [T_act^2, 16] float32 (cols 8..15 = 0)
    type_emb: torch.Tensor     # [T_act, 8] float32
    out_bias: torch.Tensor     # [T_act] float64 (out_bias + bias_atom_e, NO out_std)
    b0_by_type_96: torch.Tensor   # [T_act, 96] float32 (folded mean & type_emb bias)
    b0_by_type_128: torch.Tensor  # [T_act, 128] float32 (cols 96..127 = 0)


class DPA4CWeights:
    """Loads DPA4C Nano weights and prepares padded/folded FP32+FP64 GPU tensors."""

    def __init__(self, model_path: str, device: str = "musa:0") -> None:
        self.model_path = str(model_path)
        self.device = torch.device(device)
        ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        extra = sd.get("_extra_state", {}) if isinstance(sd, dict) else {}
        if not extra and isinstance(ckpt, dict):
            extra = ckpt.get("_extra_state", {})
        mp = extra["model_params"]
        if isinstance(mp, str):
            mp = json.loads(mp)
        self.model_params = mp
        self.type_map: List[str] = list(mp["type_map"])
        self.ntypes = len(self.type_map)

        desc_cfg = mp["descriptor"]
        fit_cfg = mp["fitting_net"]
        self.rcut = float(desc_cfg["rcut"])
        if abs(self.rcut - 6.0) > 1e-9:
            raise ValueError(f"Expected DPA4C Nano rcut=6.0, got {self.rcut}")
        if int(desc_cfg.get("channels", 8)) != 8 or int(desc_cfg.get("lmax", 2)) != 2:
            raise ValueError(f"Unsupported DPA4C config: {desc_cfg}")
        if (
            int(desc_cfg.get("n_radial", 16)) != 16
            or int(desc_cfg.get("radial_modes", 0)) != 0
            or str(desc_cfg.get("basis_type", "bessel")).lower() != "bessel"
        ):
            raise ValueError(f"Unsupported DPA4C radial config: {desc_cfg}")
        if desc_cfg.get("exclude_types") or desc_cfg.get("add_chg_spin_ebd", False) or desc_cfg.get("use_spin"):
            raise ValueError(f"Unsupported DPA4C descriptor options: {desc_cfg}")
        if (
            list(fit_cfg.get("neuron", [])) != [96, 96, 96]
            or bool(fit_cfg.get("resnet_dt", False))
            or str(fit_cfg.get("activation_function", "silu")).lower() != "silu"
            or int(fit_cfg.get("numb_fparam", 0)) != 0
            or int(fit_cfg.get("numb_aparam", 0)) != 0
        ):
            raise ValueError(f"Unsupported DPA4C fitting_net config: {fit_cfg}")

        # Auto-detect checkpoint key prefix ("model.Default.", "Default.", or "")
        pref = ""
        target_suffix = "atomic_model.descriptor.radial_basis.adam_freqs"
        for k in sd.keys():
            if k.endswith(target_suffix):
                pref = k[: -len(target_suffix)]
                break

        def get_t(
            name: str,
            dtype: Optional[torch.dtype] = None,
            shape: Optional[Tuple[int, ...]] = None,
            numel: Optional[int] = None,
        ) -> torch.Tensor:
            t = sd[pref + name].detach().clone()
            if shape is not None and tuple(t.shape) != shape:
                raise ValueError(
                    f"Checkpoint weight tensor {pref + name!r} has shape {tuple(t.shape)}, expected {shape}"
                )
            if numel is not None and int(t.numel()) != numel:
                raise ValueError(
                    f"Checkpoint weight tensor {pref + name!r} has {int(t.numel())} elements, expected {numel}"
                )
            if t.is_floating_point() and not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"Checkpoint weight tensor {pref + name!r} contains non-finite (NaN/Inf) values")
            if dtype is not None:
                t = t.to(dtype)
                if t.is_floating_point() and not bool(torch.isfinite(t).all().item()):
                    raise ValueError(
                        f"Checkpoint weight tensor {pref + name!r} overflowed to non-finite values after cast to {dtype}"
                    )
            return t

        freqs_cpu = get_t("atomic_model.descriptor.radial_basis.adam_freqs", torch.float32, numel=16).reshape(16)
        self.freqs = freqs_cpu.to(self.device).contiguous()

        # Radial SwiGLU MLP: 16 -> 48 (24 gate + 24 val) -> 8
        w1_cpu = get_t("atomic_model.descriptor.radial_embedding.layers.0.w", torch.float32, shape=(16, 48))
        self.w1_raw = w1_cpu.to(self.device).contiguous()
        self.w1_g_raw = w1_cpu[:, :24].to(self.device).contiguous()   # (16, 24)
        self.w1_v_raw = w1_cpu[:, 24:48].to(self.device).contiguous()  # (16, 24)
        w1_g_pad = torch.zeros((16, 32), dtype=torch.float32)
        w1_v_pad = torch.zeros((16, 32), dtype=torch.float32)
        w1_g_pad[:, :24] = w1_cpu[:, :24]
        w1_v_pad[:, :24] = w1_cpu[:, 24:48]
        self.w1_g_pad = w1_g_pad.to(self.device).contiguous()
        self.w1_v_pad = w1_v_pad.to(self.device).contiguous()

        w2_cpu = get_t("atomic_model.descriptor.radial_embedding.layers.1.w", torch.float32, shape=(24, 8))
        self.w2_raw = w2_cpu.to(self.device).contiguous()
        w2_pad = torch.zeros((32, 16), dtype=torch.float32)
        w2_pad[:24, :8] = w2_cpu
        self.w2_pad = w2_pad.to(self.device).contiguous()
        w2_pad_32x8 = torch.zeros((32, 8), dtype=torch.float32)
        w2_pad_32x8[:24, :8] = w2_cpu
        self.w2_pad_32x8 = w2_pad_32x8.to(self.device).contiguous()

        # Wave 5 runtime 2-zone 1D cubic Hermite radial spline tabulation (dp compress for DPA4C Nano):
        # built purely in FP64 from this checkpoint's radial weights & self-verified over full [0, 6] A.
        spline_cpu, spline_ok, spline_errs = _build_and_verify_radial_spline(
            freqs_cpu,
            w1_cpu[:, :24],
            w1_cpu[:, 24:48],
            w2_cpu,
            num_bins=SPLINE_M,
            rcut=SPLINE_RCUT,
            fine_bins=SPLINE_FINE_M,
            fine_rcut=SPLINE_FINE_RCUT,
        )
        self.spline_m: int = SPLINE_TOTAL_M
        self.spline_verified: bool = spline_ok
        self.spline_max_err: Tuple[float, float] = spline_errs
        self.spline_tab = spline_cpu.to(self.device, dtype=torch.float32).contiguous()
        self.spline_pair_tab = None
        if self.spline_verified:
            self.spline_pair_tab = self.spline_tab.reshape(1536, 4, 2, 4).permute(1, 0, 2, 3).contiguous()

        # Type embedding & OrderedPairFiLM
        te_full_cpu = get_t("atomic_model.descriptor.type_embedding.adam_type_embedding", torch.float32)
        if te_full_cpu.ndim != 2 or int(te_full_cpu.shape[0]) < self.ntypes or int(te_full_cpu.shape[1]) != 8:
            raise ValueError(
                f"Checkpoint type_embedding shape {tuple(te_full_cpu.shape)}, expected (>={self.ntypes}, 8)"
            )
        self.type_emb_full = te_full_cpu.to(self.device).contiguous()
        self.pf_w0 = (
            get_t("atomic_model.descriptor.pair_film.network.layers.0.w", torch.float32, shape=(16, 96))
            .to(self.device)
            .contiguous()
        )
        self.pf_w1 = (
            get_t("atomic_model.descriptor.pair_film.network.layers.1.w", torch.float32, shape=(48, 16))
            .to(self.device)
            .contiguous()
        )

        # Readout weights (strict shapes required by K2 fixed 4x4 / 4x2 LMS loads)
        wa1_cpu = get_t("atomic_model.descriptor.readout.channel_alignment.0.w", torch.float32, shape=(4, 4))
        wa2_cpu = get_t("atomic_model.descriptor.readout.channel_alignment.1.w", torch.float32, shape=(4, 4))
        wp2_cpu = get_t("atomic_model.descriptor.readout.probe_projections.1.w", torch.float32, shape=(4, 2))
        self.wa1 = wa1_cpu.to(self.device).contiguous()
        self.wa2 = wa2_cpu.to(self.device).contiguous()
        self.wp2 = wp2_cpu.to(self.device).contiguous()
        self.a1 = (wa1_cpu + torch.eye(4, dtype=torch.float32)).to(self.device).contiguous()
        self.a2 = (wa2_cpu + torch.eye(4, dtype=torch.float32)).to(self.device).contiguous()
        self.a1_t = self.a1.t().contiguous()
        self.a2_t = self.a2.t().contiguous()
        self.wp2_t = self.wp2.t().contiguous()
        a2_wp2_cpu = (
            (wa2_cpu.to(torch.float64) + torch.eye(4, dtype=torch.float64)) @ wp2_cpu.to(torch.float64)
        ).to(torch.float32)
        if not bool(torch.isfinite(a2_wp2_cpu).all().item()):
            raise ValueError("Readout a2_wp2 matrix overflowed to non-finite FP32 values")
        self.a2_wp2 = a2_wp2_cpu.to(self.device).contiguous()

        mean_cpu = get_t("atomic_model.descriptor.mean", torch.float32, numel=70).reshape(70)
        std_cpu = get_t("atomic_model.descriptor.stddev", torch.float32, numel=70).reshape(70)
        if not bool((std_cpu > 0.0).all().item()):
            raise ValueError("Checkpoint descriptor.stddev contains non-positive values")
        inv_std_cpu = 1.0 / std_cpu
        if not bool(torch.isfinite(inv_std_cpu).all().item()) or not bool((inv_std_cpu > 0.0).all().item()):
            raise ValueError("Checkpoint descriptor.stddev produces non-finite or non-positive inverse stddev")
        self.mean = mean_cpu.to(self.device).contiguous()
        self.stddev = std_cpu.to(self.device).contiguous()
        self.inv_std = inv_std_cpu.to(self.device).contiguous()
        self.mean_div0 = float(mean_cpu[60].item())
        self.mean_divp = float(mean_cpu[61].item())

        # FittingNet weights: 70 -> 96 -> 96 -> 96 -> 1 (SiLU, L1 & L2 resnet, idt=None)
        fit_pref = "atomic_model.fitting_net.nets._module_networks.0.layers."
        if pref + fit_pref + "0.w" not in sd:
            fit_pref = "atomic_model.fitting_net.nets._networks.0.layers."
        fw0_cpu = get_t(fit_pref + "0.w", torch.float32, shape=(70, 96))
        fb0_cpu = get_t(fit_pref + "0.b", torch.float32, numel=96).reshape(96)
        fw1_cpu = get_t(fit_pref + "1.w", torch.float32, shape=(96, 96))
        fb1_cpu = get_t(fit_pref + "1.b", torch.float32, numel=96).reshape(96)
        fw2_cpu = get_t(fit_pref + "2.w", torch.float32, shape=(96, 96))
        fb2_cpu = get_t(fit_pref + "2.b", torch.float32, numel=96).reshape(96)
        fw3_cpu = get_t(fit_pref + "3.w", torch.float32, numel=96).reshape(96)
        fb3_val = float(get_t(fit_pref + "3.b", torch.float32, numel=1).reshape(()).item())

        # Keep CPU copies for exact FP64 bias folding per active type
        self._fw0_cpu = fw0_cpu
        self._fb0_cpu = fb0_cpu
        self._mean_cpu = mean_cpu
        self._inv_std_cpu = inv_std_cpu

        # Raw GPU fitting weights
        self.fw0_raw = fw0_cpu.to(self.device).contiguous()
        self.fb0_raw = fb0_cpu.to(self.device).contiguous()
        self.fw1_raw = fw1_cpu.to(self.device).contiguous()
        self.fw1_t = fw1_cpu.t().to(self.device).contiguous()
        self.fb1_raw = fb1_cpu.to(self.device).contiguous()
        self.fw2_raw = fw2_cpu.to(self.device).contiguous()
        self.fw2_t = fw2_cpu.t().to(self.device).contiguous()
        self.fb2_raw = fb2_cpu.to(self.device).contiguous()
        self.fw3_raw = fw3_cpu.to(self.device).contiguous()
        self.fb3_val = fb3_val

        # Folded inv_std into W0[:62, :96] (exact linear scale: no cancellation)
        fw0_scaled_62 = (fw0_cpu[:62].to(torch.float64) * inv_std_cpu[:62, None].to(torch.float64)).to(torch.float32)
        if not bool(torch.isfinite(fw0_scaled_62).all().item()):
            raise ValueError("Folded fw0_scaled_62 overflowed to non-finite FP32 values")
        self.fw0_scaled_62 = fw0_scaled_62.to(self.device).contiguous()
        self.fw0_scaled_62_t = fw0_scaled_62.t().to(self.device).contiguous()
        fw0_s62_t64 = torch.zeros((96, 64), dtype=torch.float32)
        fw0_s62_t64[:, :62] = fw0_scaled_62.t()
        self.fw0_scaled_62_t64 = fw0_s62_t64.to(self.device).contiguous()
        fw0_scaled_96 = torch.zeros((64, 96), dtype=torch.float32)
        fw0_scaled_96[:62, :] = fw0_scaled_62
        self.fw0_scaled_96 = fw0_scaled_96.to(self.device).contiguous()

        # ABI 2606 K4-packed FP32 layouts [K/4 + 1, N, 4] for genuine 128-bit LSU_LD_B128 (gvec4)
        # with +1 trailing zero guard row so pointer-induction `wp += STRIDE` never forms a
        # past-the-end pointer on the final iteration (0-bit identical ascending k FMA order).
        def _pack_k4_guarded(mat: torch.Tensor) -> torch.Tensor:
            k_dim, n_dim = int(mat.shape[0]), int(mat.shape[1])
            if (k_dim % 4) != 0:
                raise ValueError(f"Expected K divisible by 4 for K4 packing, got {tuple(mat.shape)}")
            t_dim = k_dim // 4
            out = torch.zeros((t_dim + 1, n_dim, 4), dtype=torch.float32)
            out[:t_dim] = mat.contiguous().reshape(t_dim, 4, n_dim).permute(0, 2, 1)
            return out.to(self.device).contiguous()

        self.fw0_s62_pk4 = _pack_k4_guarded(fw0_scaled_96)
        self.fw1_pk4 = _pack_k4_guarded(fw1_cpu)
        self.fw2_pk4 = _pack_k4_guarded(fw2_cpu)
        self.fw2_t_pk4 = _pack_k4_guarded(fw2_cpu.t())
        self.fw1_t_pk4 = _pack_k4_guarded(fw1_cpu.t())
        self.fw0_s62_t64_pk4 = _pack_k4_guarded(fw0_s62_t64)

        # W39 3K S1 pair-K weight layout [K/2, C/32, 16, 4] (strict ascending k FMA order, 0-ULP).
        def _pack_pairk(t_pk4: torch.Tensor) -> torch.Tensor:
            t_dim = int(t_pk4.shape[0]) - 1
            c_dim = int(t_pk4.shape[1])
            k_dim = 4 * t_dim
            mat = t_pk4[:t_dim].detach().cpu().contiguous().permute(0, 2, 1).reshape(k_dim, c_dim)
            m = mat.reshape(k_dim // 2, 2, c_dim // 32, 16, 2)
            out = torch.empty((k_dim // 2, c_dim // 32, 16, 4), dtype=torch.float32)
            out[..., 0] = m[:, 1, :, :, 0]
            out[..., 1] = m[:, 0, :, :, 1]
            out[..., 2] = m[:, 0, :, :, 0]
            out[..., 3] = m[:, 1, :, :, 1]
            return out.to(self.device).contiguous()

        self.fw0_pairk = _pack_pairk(self.fw0_s62_pk4)
        self.fw1_pairk = _pack_pairk(self.fw1_pk4)
        self.fw2_pairk = _pack_pairk(self.fw2_pk4)
        self.fw2_t_pairk = _pack_pairk(self.fw2_t_pk4)
        self.fw1_t_pairk = _pack_pairk(self.fw1_t_pk4)
        self.fw0_t64_pairk = _pack_pairk(self.fw0_s62_t64_pk4)

        self.fw0_own4_pk4 = _pack_owner4_pk4(fw0_scaled_96).to(self.device)
        self.fw1_own4_pk4 = _pack_owner4_pk4(fw1_cpu).to(self.device)
        self.fw2_own4_pk4 = _pack_owner4_pk4(fw2_cpu).to(self.device)
        self.fw2_t_own4_pk4 = _pack_owner4_pk4(fw2_cpu.t()).to(self.device)
        self.fw1_t_own4_pk4 = _pack_owner4_pk4(fw1_cpu.t()).to(self.device)
        self.fw0_t64_own4_pk4 = _pack_owner4_pk4(fw0_s62_t64).to(self.device)

        # NS12 indexes the octets directly. O4 splits the same dimension
        # into [warp, group], so both fronts share one guarded allocation.
        for name, mat in (("fw0", fw0_scaled_96), ("fw1", fw1_cpu), ("fw2", fw2_cpu),
                          ("fw2_t", fw2_cpu.t()), ("fw1_t", fw1_cpu.t()), ("fw0_t64", fw0_s62_t64)):
            packed = _pack_wsk4(mat).to(self.device)
            setattr(self, name + "_ns12_wsk", packed)
            setattr(self, name + "_o4_wsk4", packed)

        fw0_scaled_128 = torch.zeros((64, 128), dtype=torch.float32)
        fw0_scaled_128[:62, :96] = fw0_scaled_62
        self.fw0_scaled_128 = fw0_scaled_128.to(self.device).contiguous()

        # Padded [128, 128] layouts for batched tl.dot kernels
        self.fw0_pad = torch.zeros((128, 128), dtype=torch.float32, device=self.device)
        self.fw0_pad[:70, :96] = self.fw0_raw
        self.fb0_pad = torch.zeros((128,), dtype=torch.float32, device=self.device)
        self.fb0_pad[:96] = self.fb0_raw
        self.fw1_pad = torch.zeros((128, 128), dtype=torch.float32, device=self.device)
        self.fw1_pad[:96, :96] = self.fw1_raw
        self.fb1_pad = torch.zeros((128,), dtype=torch.float32, device=self.device)
        self.fb1_pad[:96] = self.fb1_raw
        self.fw2_pad = torch.zeros((128, 128), dtype=torch.float32, device=self.device)
        self.fw2_pad[:96, :96] = self.fw2_raw
        self.fb2_pad = torch.zeros((128,), dtype=torch.float32, device=self.device)
        self.fb2_pad[:96] = self.fb2_raw
        self.fw3_pad = torch.zeros((128,), dtype=torch.float32, device=self.device)
        self.fw3_pad[:96] = self.fw3_raw

        # Output bias (FP64, NO out_std multiply!)
        out_bias = get_t("atomic_model.out_bias", torch.float64).reshape(-1)
        bias_atom_e = get_t("atomic_model.fitting_net.bias_atom_e", torch.float64).reshape(-1)
        if int(out_bias.numel()) < self.ntypes or int(bias_atom_e.numel()) != int(out_bias.numel()):
            raise ValueError(
                f"Checkpoint out_bias/bias_atom_e size mismatch: {int(out_bias.numel())} vs "
                f"{int(bias_atom_e.numel())} (ntypes={self.ntypes})"
            )
        out_bias_sum = out_bias + bias_atom_e
        if not bool(torch.isfinite(out_bias_sum).all().item()):
            raise ValueError("Combined out_bias + bias_atom_e contains non-finite values")
        self.out_bias_full = out_bias_sum.to(self.device).contiguous()

        # :v18 G06-L legal 3-slice x 6-term fp16x6 SQMMA slab (294,912 B) + 9 KiB radial packet table
        self._init_v18_g06_tables()

        self._active_cache: Dict[Tuple[int, ...], ActiveTypeTables] = {}

    def _init_v18_g06_tables(self) -> None:
        """Build & self-verify strict 3-slice x 6-term fp16x6 SQMMA slab and 9 KiB radial packet table."""
        import numpy as np

        def _planes_3slice_x6(a: np.ndarray) -> np.ndarray:
            res = np.asarray(a, np.float32)
            vals = []
            for j in range(3):
                h = res.astype(np.float16)
                if not np.isfinite(h).all():
                    raise ValueError("v18 3-slice fp16x6 weight split overflowed")
                vals.append(h)
                if j != 2:
                    res = (res - h.astype(np.float32)) * np.float32(2048.0)
            return np.stack(vals, axis=0)

        def _sqtiles_swizzled(mat: np.ndarray, step: int) -> np.ndarray:
            k, n = mat.shape
            rows = mat.reshape(k // step, step, n // 32, 8, 4).transpose(0, 2, 4, 3, 1)
            a = np.moveaxis(_planes_3slice_x6(rows.reshape(k // step, n // 32, 32, step)), 0, 2).copy()
            pages = a.reshape(len(a), -1, 8)
            idx = np.arange(pages.shape[1])
            jdx = idx ^ ((idx >> 4) & 15)
            return pages[:, jdx, :].reshape(a.shape)

        self.sqmma_w: Optional[torch.Tensor] = None
        self.sqmma_bias: Optional[torch.Tensor] = None
        self.sqmma_scales: Optional[torch.Tensor] = None
        self.sqmma_tme_desc: Optional[torch.Tensor] = None
        self.sqmma_verified: bool = False
        self._v18_sqmma_err: Optional[str] = None
        try:
            pk_list = (
                self.fw0_s62_pk4, self.fw1_pk4, self.fw2_pk4,
                self.fw2_t_pk4, self.fw1_t_pk4, self.fw0_s62_t64_pk4,
            )
            sq_chunks = []
            for pk_t in pk_list:
                mat = pk_t[:-1].detach().cpu().numpy().transpose(0, 2, 1).reshape(-1, pk_t.shape[1]).astype(np.float32).copy()
                sq_chunks.append(_sqtiles_swizzled(mat[:64], 64).ravel())
                if len(mat) == 96:
                    sq_chunks.append(_sqtiles_swizzled(mat[64:], 32).ravel())
            sq_slab = np.ascontiguousarray(np.concatenate(sq_chunks)).view(np.float32)
            if sq_slab.nbytes != 294912:
                raise ValueError(f"Unexpected v18 sqmma slab size {sq_slab.nbytes}")

            fsc = np.ones(64, dtype=np.float32)
            diag = (0, 4, 7, 9)
            for col in range(8, 28):
                fsc[col] = 2.0 if (col - 8) % 10 in diag else np.sqrt(2.0)
            for col in range(28, 48):
                fsc[col] = -np.sqrt(0.2 if (col - 28) // 2 in diag else 0.4)
            fsc[48:52] = (3.0, np.sqrt(3.0), np.sqrt(3.0), 3.0)
            fsc[52:60] = 2.0
            sq_bias = np.concatenate([
                self.fb1_raw.detach().cpu().numpy().astype(np.float32),
                self.fb2_raw.detach().cpu().numpy().astype(np.float32),
                self.fw3_raw.detach().cpu().numpy().astype(np.float32),
            ])
            self.sqmma_w = torch.from_numpy(sq_slab.copy()).to(self.device).contiguous()
            self.sqmma_bias = torch.from_numpy(sq_bias).to(self.device).contiguous()
            self.sqmma_scales = torch.from_numpy(fsc).to(self.device).contiguous()
            self.sqmma_verified = (
                (self.sqmma_w.data_ptr() & 63) == 0
                and self.sqmma_w.numel() == 73728
            )
        except Exception as _sq_exc:
            self.sqmma_w = self.sqmma_bias = self.sqmma_scales = None
            self.sqmma_verified = False
            self._v18_sqmma_err = f"{type(_sq_exc).__name__}: {_sq_exc}"

        # 9 KiB hot-zone radial packet table ([12864, 4] float32, P = env * p)
        _CUT, _SPL, _HINV, _FINV = 6.0, 1.5, 16, 1024
        _HOT, _FINE = int((_CUT - _SPL) * _HINV), int(_SPL * _FINV)
        _BINS = _HOT + _FINE
        _DHOT, _EHOT = 2.0 ** -7, 2.0 ** -8
        _DFINE, _EFINE = 2.0 ** 3, 2.0 ** -28
        _DBIAS, _EBIAS = 16384, 32768
        _fr = self.freqs.detach().cpu().to(torch.float64).numpy().reshape(16)
        _wg = self.w1_g_raw.detach().cpu().to(torch.float64).numpy().reshape(16, 24)
        _wv = self.w1_v_raw.detach().cpu().to(torch.float64).numpy().reshape(16, 24)
        _w2 = self.w2_raw.detach().cpu().to(torch.float64).numpy().reshape(24, 8)

        def _pkt_exact(rv):
            z = np.asarray(rv, np.float64)[:, None] * _fr
            small = np.abs(z) < 1e-4
            t = np.where(small, 1.0, z)
            zz = z * z
            sinc = np.where(small, 1.0 + zz * (-1.0 / 6.0 + zz * (1.0 / 120.0 - zz / 5040.0)), np.sin(t) / t)
            grad = np.where(small, z * (-1.0 / 3.0 + zz * (1.0 / 30.0 - zz / 840.0)), (t * np.cos(t) - np.sin(t)) / (t * t))
            b, db = _fr * sinc, (_fr ** 2) * grad
            g, v, dg, dv = b @ _wg, b @ _wv, db @ _wg, db @ _wv
            u = np.exp(-np.abs(g))
            sig = np.where(g >= 0.0, 1.0 / (1.0 + u), u / (1.0 + u))
            act = g * sig
            p = (act * v) @ _w2
            dp = ((sig * (1.0 + g * (1.0 - sig)) * dg) * v + act * dv) @ _w2
            uc = np.clip((_CUT - rv[:, None]) / _CUT, 0.0, 1.0)
            xx = 1.0 - uc
            env = (uc ** 4) * (1.0 + xx * (4.0 + xx * (10.0 + xx * (20.0 + xx * 35.0))))
            de = (-280.0 / _CUT) * (uc ** 3) * (xx ** 4)
            return env * p, de * p + env * dp

        def _ulp32(x):
            return np.spacing(np.abs(x).astype(np.float32)).astype(np.float64)

        def _rnd(x, g):
            return np.rint(x / g) * g

        rr = np.concatenate((np.arange(_FINE, dtype=np.float64) / _FINV,
                             _SPL + np.arange(_HOT + 1, dtype=np.float64) / _HINV))
        hh = np.diff(rr)[:, None]
        yy, vv = _pkt_exact(rr)
        mid = _pkt_exact(0.5 * (rr[_FINE:-1] + rr[_FINE + 1:]))[0]
        d_step, e_step, fine_step = _DHOT / (_HINV ** 3), _EHOT / (_HINV ** 4), _DFINE / (_FINV ** 3)

        def _both(g):
            return np.maximum(np.vstack((g[:1], g)), np.vstack((g, g[-1:])))

        def _coeffs(z, m, constrain):
            b = hh * m[:-1]
            a = z[1:] - z[:-1] - b
            dv = hh * (m[1:] - m[:-1])
            d0 = dv - 2.0 * a
            e = np.zeros_like(a)
            e[_FINE:] = 16.0 * (mid - (0.5 * (z[_FINE:-1] + z[_FINE + 1:]) - 0.125 * dv[_FINE:]))
            if constrain:
                d = _rnd(d0[_FINE:] - 2.0 * e[_FINE:], d_step)
                e[_FINE:] = 0.5 * (d0[_FINE:] - d)
            return b, 3.0 * a - dv + e, d0 - 2.0 * e, e

        gy, gv = _ulp32(yy), _ulp32(vv)
        gy[:_FINE] = np.maximum(gy[:_FINE] * (2.0 ** -22), _EFINE)
        gv[:_FINE + 1] = np.maximum(gv[:_FINE + 1], fine_step * _FINV)
        init = _coeffs(yy, vv, False)[1:]
        grid = _ulp32(np.maximum.reduce([np.abs(x) for x in init]))
        grid[_FINE:] = np.maximum(grid[_FINE:], e_step)
        converged = False
        for _ in range(10):
            gv[_FINE:] = np.maximum(gv[_FINE:], 2.0 * _HINV * _both(grid)[_FINE:])
            yz, vm = np.maximum(gy, _both(grid)), np.maximum(gv, _both(grid / hh))
            zz, mm = _rnd(yy, yz), _rnd(vv, vm)
            br = slice(_FINE - _FINV // _HINV + 1, _FINE)
            tt = 1.0 + (rr[br, None] - _SPL) * _HINV
            delta = zz[_FINE] - yy[_FINE]
            zz[br] = _rnd(yy[br] + tt * tt * (3.0 - 2.0 * tt) * delta, yz[br])
            mm[br] = _rnd(vv[br] + 6.0 * tt * (1.0 - tt) * _HINV * delta, vm[br])
            bb, cc, dd, ee = _coeffs(zz, mm, True)
            need = _ulp32(np.maximum.reduce([np.abs(x) for x in (cc, dd, ee)]))
            if (need <= grid).all():
                converged = True
                break
            grid = np.maximum(grid, need)
        self.pkt9k_verified = False
        self.pkt9k_tab: Optional[torch.Tensor] = None
        if converged:
            hi = zz[:-1].astype(np.float32).astype(np.float64)
            ee /= hh ** 4
            ee[:_FINE] = zz[:_FINE] - hi[:_FINE]
            q = np.stack((hi, bb / hh, cc / (hh ** 2), dd / (hh ** 3), ee), axis=-1).astype(np.float32)
            q = np.concatenate((q[_FINE:], q[:_FINE]), axis=0)
            hot_mask = np.arange(_BINS)[:, None] < _HOT
            ds = np.where(hot_mask, _DHOT, _DFINE)
            es = np.where(hot_mask, _EHOT, _EFINE)
            dq, eq = q[..., 3] / ds + _DBIAS, q[..., 4] / es + _EBIAS
            if bool(np.all((128 <= dq) & (dq < 32640)) and np.all((0 <= eq) & (eq < 65536))):
                code = (dq.astype(np.uint32) << 16) | eq.astype(np.uint32)
                words = q[..., :4].copy(order="C")
                words[..., 3] = code.view(np.float32)
                tab = torch.from_numpy(words.reshape(-1, 4)).to(self.device).contiguous()
                if tab.shape == (12864, 4) and (tab.data_ptr() & 15) == 0:
                    self.pkt9k_tab = tab
                    self.pkt9k_verified = True

        # :v19 unified 90 KiB SoA-16 cubic Hermite radial table (cub_e42k_s16: [5760, 4] float32, P = env * p)
        self.cub_e42k_verified = False
        self.cub_e42k_s16: Optional[torch.Tensor] = None
        self.cub_e42k_max_err: Tuple[float, float, float, float] = (
            float("inf"), float("inf"), float("inf"), float("inf")
        )
        self._v19_ce42_err: Optional[str] = None
        try:
            def _hermite_zone(r0: float, n_bins: int, h: float) -> np.ndarray:
                knots = r0 + np.arange(n_bins + 1, dtype=np.float64) * h
                yk, dyk = _pkt_exact(knots)
                y0, y1, v0, v1 = yk[:-1], yk[1:], dyk[:-1], dyk[1:]
                delta = (y1 - y0) / h
                return np.ascontiguousarray(
                    np.stack([y0, v0, (3.0 * delta - 2.0 * v0 - v1) / h, (v0 + v1 - 2.0 * delta) / (h * h)], axis=-1),
                    dtype=np.float32,
                )

            z0 = _hermite_zone(0.75, 336, 1.0 / 64.0)
            z1 = _hermite_zone(0.00, 384, 1.0 / 512.0)
            raw_ce42 = np.ascontiguousarray(np.concatenate([z0, z1], axis=0), dtype=np.float32)
            if raw_ce42.shape == (720, 8, 4) and bool(np.all(np.isfinite(raw_ce42))):
                # Dense self-verification matching device ce42_bin(r, s) indexing & spline_tab relative/physical gates
                probes = np.concatenate([
                    np.linspace(0.0, 0.7499, 128, dtype=np.float64),
                    np.linspace(0.75, 6.0, 256, dtype=np.float64),
                ])
                pr32 = np.clip(probes.astype(np.float32), np.float32(0.0), np.float32(6.0))
                fine = pr32 < np.float32(0.75)
                row = np.floor(pr32 * np.where(fine, np.float32(512.0), np.float32(64.0))).astype(np.int32)
                row = np.where((~fine) & (row == 384), 383, row)
                sv = (pr32 - row.astype(np.float32) * np.where(fine, np.float32(1.0 / 512.0), np.float32(1.0 / 64.0))).astype(np.float32)
                bidx = row + np.where(fine, 336, -48)
                qc = raw_ce42[bidx]  # (P, 8, 4)
                sv_col = sv[:, None]
                y_sp = ((qc[..., 3] * sv_col + qc[..., 2]) * sv_col + qc[..., 1]) * sv_col + qc[..., 0]
                dy_sp = (3.0 * qc[..., 3] * sv_col + 2.0 * qc[..., 2]) * sv_col + qc[..., 1]
                pr64 = pr32.astype(np.float64)
                y_ex, dy_ex = _pkt_exact(pr64)
                ey = np.abs(y_sp.astype(np.float64) - y_ex)
                edy = np.abs(dy_sp.astype(np.float64) - dy_ex)
                rel_y_all = float(np.max(ey / np.maximum(np.abs(y_ex), 1.0)))
                rel_dy_all = float(np.max(edy / np.maximum(np.abs(dy_ex), 1.0)))
                m15 = pr64 >= 1.5
                ey_15 = float(np.max(ey[m15])) if np.any(m15) else float("inf")
                edy_15 = float(np.max(edy[m15])) if np.any(m15) else float("inf")
                self.cub_e42k_max_err = (rel_y_all, rel_dy_all, ey_15, edy_15)
                if rel_y_all <= 1.0e-4 and rel_dy_all <= 5.0e-3 and ey_15 <= 5.0e-5 and edy_15 <= 1.5e-3:
                    s16_arr = np.ascontiguousarray(raw_ce42.reshape(45, 16, 8, 4).transpose(0, 2, 1, 3).reshape(-1, 4))
                    tab_ce42 = torch.from_numpy(s16_arr).to(self.device).contiguous()
                    if tab_ce42.shape == (5760, 4) and (tab_ce42.data_ptr() & 15) == 0:
                        self.cub_e42k_s16 = tab_ce42
                        self.cub_e42k_verified = True
                else:
                    self._v19_ce42_err = (
                        f"tol exceeded: rel_y={rel_y_all:.3e} rel_dy={rel_dy_all:.3e} "
                        f"ey15={ey_15:.3e} edy15={edy_15:.3e}"
                    )
        except Exception as _ce_exc:
            self.cub_e42k_s16 = None
            self.cub_e42k_verified = False
            self._v19_ce42_err = f"{type(_ce_exc).__name__}: {_ce_exc}"

    def get_active_tables(self, unique_type_ids: Sequence[int]) -> ActiveTypeTables:
        """Build or fetch compact GPU tables for active atom types."""
        n_total = min(int(self.ntypes), int(self.type_emb_full.shape[0]), int(self.out_bias_full.shape[0]))
        norm_ids = []
        for raw_t in unique_type_ids:
            if isinstance(raw_t, bool):
                raise TypeError(f"unique_type_ids must contain integer type IDs, got bool ({raw_t!r})")
            try:
                t_val = operator.index(raw_t)
            except TypeError as exc:
                raise TypeError(
                    f"unique_type_ids must contain exact integer type IDs, got {type(raw_t).__name__} ({raw_t!r})"
                ) from exc
            if t_val < 0 or t_val >= n_total:
                raise ValueError(f"Atom type ID {t_val} out of valid range [0, {n_total})")
            norm_ids.append(t_val)
        key = tuple(norm_ids)
        cached = self._active_cache.get(key)
        if cached is not None:
            return cached

        t_act = len(key)
        idx_t = torch.tensor(key, dtype=torch.long, device=self.device)
        te = self.type_emb_full[idx_t].contiguous()  # (T_act, 8)
        ob = self.out_bias_full[idx_t].contiguous()  # (T_act,)

        with torch.no_grad():
            ti_emb = te[:, None, :].expand(t_act, t_act, 8)
            tj_emb = te[None, :, :].expand(t_act, t_act, 8)
            pair_in = torch.cat([ti_emb, tj_emb], dim=-1).reshape(-1, 16)
            pre = pair_in @ self.pf_w0  # (T^2, 96)
            gate, val = pre[:, :48], pre[:, 48:]
            hid = (gate * torch.sigmoid(gate)) * val
            logits = (hid @ self.pf_w1) * 0.1  # (T^2, 16)
            base_shift = (ti_emb + tj_emb).reshape(-1, 8)
            scale8 = (1.0 + torch.tanh(logits[:, :8])).contiguous()
            shift8 = (base_shift + torch.tanh(logits[:, 8:16])).contiguous()
            if not (bool(torch.isfinite(scale8).all().item()) and bool(torch.isfinite(shift8).all().item())):
                raise ValueError("Derived pair_film scale8/shift8 tables contain non-finite FP32 values")

            scale16 = torch.zeros((t_act * t_act, 16), dtype=torch.float32, device=self.device)
            shift16 = torch.zeros((t_act * t_act, 16), dtype=torch.float32, device=self.device)
            scale16[:, :8] = scale8
            shift16[:, :8] = shift8

            # Fold fb0 - sum_{k<60}(mean[k]/std[k])*W0[k] + sum_{c<8}((te[t,c]-mean[62+c])/std[62+c])*W0[62+c]
            # Note: div0 (k=60) and divp (k=61) subtract mean_div0/mean_divp inline to avoid cancellation.
            te_cpu = te.detach().cpu().to(torch.float64)
            fw0_64 = self._fw0_cpu.to(torch.float64)
            fb0_64 = self._fb0_cpu.to(torch.float64)
            mean_64 = self._mean_cpu.to(torch.float64)
            inv_std_64 = self._inv_std_cpu.to(torch.float64)

            base_b0 = fb0_64 - ((mean_64[:60] * inv_std_64[:60]) @ fw0_64[:60])  # (96,)
            te_cal = (te_cpu - mean_64[62:70][None, :]) * inv_std_64[62:70][None, :]  # (T_act, 8)
            b0_96_cpu = (base_b0[None, :] + te_cal @ fw0_64[62:70]).to(torch.float32)
            if not bool(torch.isfinite(b0_96_cpu).all().item()):
                raise ValueError("Folded active-type fitting bias b0_96 overflowed to non-finite FP32 values")
            b0_96 = b0_96_cpu.to(self.device).contiguous()
            b0_128 = torch.zeros((t_act, 128), dtype=torch.float32, device=self.device)
            b0_128[:, :96] = b0_96

        tables = ActiveTypeTables(
            t_act=t_act,
            unique_type_ids=key,
            scale8=scale8,
            shift8=shift8,
            scale16=scale16,
            shift16=shift16,
            type_emb=te,
            out_bias=ob,
            b0_by_type_96=b0_96,
            b0_by_type_128=b0_128,
        )
        self._active_cache[key] = tables
        return tables

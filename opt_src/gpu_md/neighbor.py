"""GPU arbitrary-triclinic multi-image Verlet-skin neighbor list & 3D Morton reordering.

Design highlights:
  - Exact multi-image PBC for arbitrary triclinic cells of ANY size, including boxes with
    perpendicular height < 2 * r_list (e.g. A01-S h1=13.35 A, A08-S h=15.87 A, thin 2D slabs).
  - Automatic O(N) 3D fractional cell-list when N > 512 and all 3 heights > 2 * r_list,
    hybrid per-axis multi-image cell-list when N > 512 with 1-2 thin axes, and optimized
    multi-image all-pairs for small systems (N <= 512).
  - Packing format `(j << 10) | s_id` (int32), zero overflow up to N=2M and NS=1024.
  - Zero-D2H-sync skin tracking: `x_ref` updated on rebuild; displacement threshold checked
    on GPU with single int32 flag, read once per K-step MUSAGraph chunk.
  - Overflow detection & automatic CAP growth (rebuilds cleanly if any atom exceeds CAP).
  - 3D Morton (Z-order) spatial reordering for large systems (N >= 2048) with strictly
    in-place buffer updates (fixed GPU pointers -> MUSAGraph stays valid!) and `perm_to_orig`
    mapping for exact restoration of original atom order on dumps.
"""

from __future__ import annotations

import math
import os
from typing import List, Optional, Tuple

import numpy as np
import torch

from .constants import SHIFT_BITS, SHIFT_MASK
from .native_md import (
    native_build_rev_slot,
    native_cell_count,
    native_cell_nblist,
    native_cell_nblist_v2_fast,
    native_cell_nblist_v2_runs,
    native_cell_nblist_v2_runs_f32,
    native_cell_nblist_v2_runs_f32_owner,
    native_cell_scan_offsets,
    native_cell_scatter,
    native_cell_scatter_det_soa,
    native_cell_scatter_det_soa_xj,
    native_check_disp_flag,
    native_gate_and_wrap_clear,
    native_gate_rebuild,
    native_gated_rebuild_and_baoab_s1_small,
    native_latch_err_to_flag,
    native_morton_keys,
    native_nblist_allpairs,
    native_nblist_unique_image,
    native_nblist_unique_image_f32,
    native_r1_wcoal,
    native_r2_scan8k,
    native_r3_wcoal,
    native_r4_epi,
    native_reorder_state_9,
    typed_limit,
    native_wrap_and_cell_hist,
    native_wrap_and_clear,
    native_wrap_positions,
    resolve_native_md,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def merge_rows(cells: np.ndarray, shifts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Merge adjacent cells within each row, preserving the packed neighbor order."""
    cells, shifts = np.asarray(cells), np.asarray(shifts)
    if cells.shape != shifts.shape or cells.ndim != 2 or cells.shape[1] != 27 or not len(cells):
        raise ValueError("Expected matching nonempty [ncells, 27] tables")
    if not (np.all((0 <= cells) & (cells < len(cells))) and np.all((0 <= shifts) & (shifts < 27))):
        raise ValueError("Invalid cell or shift")
    start = np.ones(cells.shape, dtype=bool)
    start[:, 1:] = (np.diff(cells, axis=1) != 1) | (np.diff(shifts, axis=1) != 0)
    off = np.r_[0, np.cumsum(start.sum(1))].astype(np.int32)
    first = np.flatnonzero(start)
    last = np.r_[first[1:], cells.size] - 1
    triples = np.stack((cells.flat[first], cells.flat[last] + 1, shifts.flat[first]), axis=1)
    return off, np.ascontiguousarray(triples, dtype=np.int32)


_FASTNB_MAX_L_CELL: float = 512.0
_FASTNB_MAX_KAPPA: float = 32.0
_FASTNB_MAX_UNIQ_SCALE: float = 512.0
_FASTNB_MIN_RLIST: float = 0.01
_FASTNB_MAX_RLIST: float = 32.0


def fastnb_cell_safe(
    cell_np: np.ndarray,
    inv_cell_np: np.ndarray,
    r_list: float,
    *,
    unique_image: bool,
) -> bool:
    """Return True only when the 3-zone FP32+FP64-shell (r_list +/- 0.002 A,
    |f - rint(f)| <= 0.499) neighbor filter has >= 4x worst-case IEEE-754 safety
    margin for all wrapped coordinates x = f @ H (f in [0, 1)^3).

    For `v2_runs_f32` (`unique_image=False`), |x_c|, |shift_c| <= L_cell gives
    worst-case 3D FP32 radius error <= sqrt(3)*8*2^-24*L_cell + 4*2^-24*r_list
    <= 4.35e-4 A < 0.002 A when L_cell <= 512 A and 0.01 <= r_list <= 32 A.

    For `uniq_f32_w1` (`unique_image=True`), kappa = L_cell * max_k sum_c |inv[c,k]|
    bounds fractional transform error <= 16*2^-24*kappa <= 3.05e-5 << 0.001 when
    kappa <= 32, and L_cell * (1 + kappa) <= 512 A bounds 3D radius error <= 3.82e-4 A
    << 0.002 A. Any huge-coordinate, extreme-aspect, or degenerate cell falls back
    cleanly to exact FP64.
    """
    if not (math.isfinite(r_list) and _FASTNB_MIN_RLIST <= r_list <= _FASTNB_MAX_RLIST):
        return False
    cell = np.asarray(cell_np, dtype=np.float64).reshape(3, 3)
    inv = np.asarray(inv_cell_np, dtype=np.float64).reshape(3, 3)
    if not (np.isfinite(cell).all() and np.isfinite(inv).all()):
        return False
    l_cell = float(np.max(np.sum(np.abs(cell), axis=0)))
    inv_l1 = float(np.max(np.sum(np.abs(inv), axis=0)))
    if not (math.isfinite(l_cell) and l_cell > 0.0 and math.isfinite(inv_l1) and inv_l1 > 0.0):
        return False
    if l_cell > _FASTNB_MAX_L_CELL:
        return False
    if unique_image:
        kappa = l_cell * inv_l1
        if not (math.isfinite(kappa) and kappa <= _FASTNB_MAX_KAPPA):
            return False
        if l_cell * (1.0 + kappa) > _FASTNB_MAX_UNIQ_SCALE:
            return False
    return True


def compute_cell_heights(cell: np.ndarray) -> Tuple[float, List[float]]:
    """Compute exact volume |det(cell)| and perpendicular face heights [h0, h1, h2] for row-vector cell."""
    c = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    vol = abs(float(np.linalg.det(c)))
    heights: List[float] = []
    for d in range(3):
        area = float(np.linalg.norm(np.cross(c[(d + 1) % 3], c[(d + 2) % 3])))
        heights.append(vol / max(area, 1e-12))
    return vol, heights


def build_shift_table(cell: np.ndarray, r_list: float) -> Tuple[np.ndarray, Tuple[int, int, int], List[float], int]:
    """Build exact periodic shift vectors covering all images within r_list for any triclinic cell.

    Returns:
      shifts: (NS, 3) float64 array of lattice translation vectors s_x*a + s_y*b + s_z*c
      nrep: (nx_rep, ny_rep, nz_rep) max integer replication per axis
      heights: [h0, h1, h2] perpendicular heights (A)
      zero_shift_id: exact integer index of the (0, 0, 0) shift vector
    """
    c = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    vol, heights = compute_cell_heights(c)
    if not (math.isfinite(vol) and vol > 1e-12):
        raise ValueError(f"Degenerate triclinic cell volume: {vol}")
    # floor(r_list / h) + 1 strictly covers exact-integer r_list/h + FP wrap boundary f=1.0
    nrep = tuple(int(math.floor(r_list / max(h, 1e-6))) + 1 for h in heights)
    total_shifts = (2 * nrep[0] + 1) * (2 * nrep[1] + 1) * (2 * nrep[2] + 1)
    if total_shifts > (1 << SHIFT_BITS):
        raise ValueError(
            f"Shift table size {total_shifts} (nrep={nrep}) exceeds {1 << SHIFT_BITS} "
            f"(SHIFT_BITS={SHIFT_BITS})"
        )
    shifts = []
    zero_id = -1
    for sx in range(-nrep[0], nrep[0] + 1):
        for sy in range(-nrep[1], nrep[1] + 1):
            for sz in range(-nrep[2], nrep[2] + 1):
                if sx == 0 and sy == 0 and sz == 0:
                    zero_id = len(shifts)
                shifts.append(sx * c[0] + sy * c[1] + sz * c[2])
    return np.asarray(shifts, dtype=np.float64), nrep, heights, zero_id


def build_27_shift_table(cell: np.ndarray) -> np.ndarray:
    """Build standard 27-shift table for sx, sy, sz in {-1, 0, +1}^3 matching sid = ((sx+1)*3+(sy+1))*3+(sz+1)."""
    c = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    shifts = [
        sx * c[0] + sy * c[1] + sz * c[2]
        for sx in (-1, 0, 1)
        for sy in (-1, 0, 1)
        for sz in (-1, 0, 1)
    ]
    return np.asarray(shifts, dtype=np.float64)


if HAS_TRITON:

    @triton.jit
    def _wrap_positions_kernel(
        X_ptr,        # [N, 3] float64 (wrapped in-place to [0, 1)^3)
        CELL_ptr,     # [3, 3] float64
        INV_CELL_ptr, # [3, 3] float64
        N,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        x = tl.load(X_ptr + idx * 3 + 0, mask=m, other=0.0)
        y = tl.load(X_ptr + idx * 3 + 1, mask=m, other=0.0)
        z = tl.load(X_ptr + idx * 3 + 2, mask=m, other=0.0)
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
        # Guard FP64 edge case where fx = -1e-17 -> fx - floor(fx) == 1.0
        sx = tl.where((fx - sx) >= 1.0, sx + 1.0, sx)
        sy = tl.where((fy - sy) >= 1.0, sy + 1.0, sy)
        sz = tl.where((fz - sz) >= 1.0, sz + 1.0, sz)
        nx = x - (sx * a0 + sy * b0 + sz * c0)
        ny = y - (sx * a1 + sy * b1 + sz * c1)
        nz = z - (sx * a2 + sy * b2 + sz * c2)
        tl.store(X_ptr + idx * 3 + 0, nx, mask=m)
        tl.store(X_ptr + idx * 3 + 1, ny, mask=m)
        tl.store(X_ptr + idx * 3 + 2, nz, mask=m)

    @triton.jit
    def _nblist_allpairs_kernel(
        X_ptr,           # [N, 3] float64 (wrapped)
        SHIFTS_ptr,      # [NS, 3] float64
        R_LIST_SQ_ptr,   # [1] float64 (exact IEEE-754 FP64 cutoff^2)
        NBR_ptr,         # [N, CAP] int32  (packed: (j << 10) | s_id)
        CNT_ptr,         # [N] int32
        ERR_ptr,         # [1] int32
        N,
        NS,
        ZERO_SHIFT_ID,
        CAP: tl.constexpr,
        BJ: tl.constexpr,
    ):
        i = tl.program_id(0)
        if i >= N:
            return
        i64 = i.to(tl.int64)
        nbr_row = i64 * CAP
        r_list_sq = tl.load(R_LIST_SQ_ptr)
        xi = tl.load(X_ptr + i64 * 3 + 0)
        yi = tl.load(X_ptr + i64 * 3 + 1)
        zi = tl.load(X_ptr + i64 * 3 + 2)

        cnt = 0
        for s in range(0, NS):
            sx = tl.load(SHIFTS_ptr + s * 3 + 0)
            sy = tl.load(SHIFTS_ptr + s * 3 + 1)
            sz = tl.load(SHIFTS_ptr + s * 3 + 2)
            not_zero = s != ZERO_SHIFT_ID
            for j0 in range(0, N, BJ):
                j = j0 + tl.arange(0, BJ)
                m = j < N
                j64 = j.to(tl.int64)
                xj = tl.load(X_ptr + j64 * 3 + 0, mask=m, other=0.0)
                yj = tl.load(X_ptr + j64 * 3 + 1, mask=m, other=0.0)
                zj = tl.load(X_ptr + j64 * 3 + 2, mask=m, other=0.0)
                # Exact antisymmetric displacement order matching infer_engine: (xj - xi) + shift
                dx = (xj - xi) + sx
                dy = (yj - yi) + sy
                dz = (zj - zi) + sz
                r2 = dx * dx + dy * dy + dz * dz
                keep = m & (r2 <= r_list_sq) & ((j != i) | not_zero)
                k_i32 = keep.to(tl.int32)
                n_hit = tl.sum(k_i32, axis=0)
                if n_hit > 0:
                    pos = tl.cumsum(k_i32, axis=0) - 1 + cnt
                    packed = (j << 10) | s
                    in_cap = keep & (pos < CAP)
                    tl.store(NBR_ptr + nbr_row + pos.to(tl.int64), packed, mask=in_cap)
                    cnt += n_hit
        if cnt > CAP:
            tl.atomic_max(ERR_ptr, cnt)
            cnt = CAP
        tl.store(CNT_ptr + i, cnt)

    @triton.jit
    def _cell_count_kernel(
        X_ptr,
        INV_CELL_ptr,
        ATOM_CELL_ptr,
        CELL_CNT_ptr,
        N,
        NX, NY, NZ,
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
        # Clamp raw fractional coords directly (NO `fx - floor(fx)` wrap!) so FP64 rounding
        # like fx = -3e-15 stays in bin 0 matching Cartesian x ~ 0 (fixes #63 P0-2!).
        cx = tl.minimum(tl.maximum(tl.floor(fx * NX).to(tl.int32), 0), NX - 1)
        cy = tl.minimum(tl.maximum(tl.floor(fy * NY).to(tl.int32), 0), NY - 1)
        cz = tl.minimum(tl.maximum(tl.floor(fz * NZ).to(tl.int32), 0), NZ - 1)
        cid = (cx * NY + cy) * NZ + cz
        tl.store(ATOM_CELL_ptr + idx, cid, mask=m)
        tl.atomic_add(CELL_CNT_ptr + cid, 1, mask=m)

    @triton.jit
    def _cell_scatter_kernel(
        X_ptr,
        ATOM_CELL_ptr,
        CELL_CUR_ptr,
        CELL_ATOMS_ptr,
        CELL_X_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        """Scatter atom indices AND coalesced coordinates into cell-sorted arrays."""
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        idx64 = idx.to(tl.int64)
        cid = tl.load(ATOM_CELL_ptr + idx, mask=m, other=0)
        slot = tl.atomic_add(CELL_CUR_ptr + cid, 1, mask=m)
        slot64 = slot.to(tl.int64)
        tl.store(CELL_ATOMS_ptr + slot64, idx.to(tl.int32), mask=m)
        x = tl.load(X_ptr + idx64 * 3 + 0, mask=m, other=0.0)
        y = tl.load(X_ptr + idx64 * 3 + 1, mask=m, other=0.0)
        z = tl.load(X_ptr + idx64 * 3 + 2, mask=m, other=0.0)
        tl.store(CELL_X_ptr + slot64 * 3 + 0, x, mask=m)
        tl.store(CELL_X_ptr + slot64 * 3 + 1, y, mask=m)
        tl.store(CELL_X_ptr + slot64 * 3 + 2, z, mask=m)

    @triton.jit
    def _cell_nblist_kernel(
        X_ptr,
        CELL_ptr,
        INV_CELL_ptr,
        R_LIST_SQ_ptr,   # [1] float64 (exact IEEE-754 FP64 cutoff^2)
        CELL_OFF_ptr,
        CELL_ATOMS_ptr,
        CELL_X_ptr,      # [N, 3] float64 coalesced cell-sorted coordinates
        NBR_ptr,
        CNT_ptr,
        ERR_ptr,
        N,
        NX, NY, NZ,
        CAP: tl.constexpr,
        BJ: tl.constexpr,
        CELL_SHIFT_FAST: tl.constexpr,  # True iff min(NX, NY, NZ) >= 4 (cell width > r_list -> shift exact at cell level!)
    ):
        """O(N) 3D fractional cell-list builder for arbitrary triclinic boxes with all heights > 2 * r_list."""
        i = tl.program_id(0)
        if i >= N:
            return
        i64 = i.to(tl.int64)
        nbr_row = i64 * CAP
        r_list_sq = tl.load(R_LIST_SQ_ptr)
        xi = tl.load(X_ptr + i64 * 3 + 0)
        yi = tl.load(X_ptr + i64 * 3 + 1)
        zi = tl.load(X_ptr + i64 * 3 + 2)

        a0 = tl.load(CELL_ptr + 0); a1 = tl.load(CELL_ptr + 1); a2 = tl.load(CELL_ptr + 2)
        b0 = tl.load(CELL_ptr + 3); b1 = tl.load(CELL_ptr + 4); b2 = tl.load(CELL_ptr + 5)
        c0 = tl.load(CELL_ptr + 6); c1 = tl.load(CELL_ptr + 7); c2 = tl.load(CELL_ptr + 8)

        i00 = tl.load(INV_CELL_ptr + 0); i01 = tl.load(INV_CELL_ptr + 1); i02 = tl.load(INV_CELL_ptr + 2)
        i10 = tl.load(INV_CELL_ptr + 3); i11 = tl.load(INV_CELL_ptr + 4); i12 = tl.load(INV_CELL_ptr + 5)
        i20 = tl.load(INV_CELL_ptr + 6); i21 = tl.load(INV_CELL_ptr + 7); i22 = tl.load(INV_CELL_ptr + 8)

        fx = xi * i00 + yi * i10 + zi * i20
        fy = xi * i01 + yi * i11 + zi * i21
        fz = xi * i02 + yi * i12 + zi * i22
        # Clamp raw fractional coords directly (NO `fx - floor(fx)` wrap!) so FP64 boundary
        # rounding matches Cartesian coordinates consistently with _cell_count_kernel (#63 P0-2).
        cx0 = tl.minimum(tl.maximum(tl.floor(fx * NX).to(tl.int32), 0), NX - 1)
        cy0 = tl.minimum(tl.maximum(tl.floor(fy * NY).to(tl.int32), 0), NY - 1)
        cz0 = tl.minimum(tl.maximum(tl.floor(fz * NZ).to(tl.int32), 0), NZ - 1)

        cnt = 0
        for dx_c in range(-1, 2):
            raw_x = cx0 + dx_c
            sx_c = tl.where(raw_x < 0, -1, tl.where(raw_x >= NX, 1, 0))
            ncx = raw_x - sx_c * NX
            for dy_c in range(-1, 2):
                raw_y = cy0 + dy_c
                sy_c = tl.where(raw_y < 0, -1, tl.where(raw_y >= NY, 1, 0))
                ncy = raw_y - sy_c * NY
                for dz_c in range(-1, 2):
                    raw_z = cz0 + dz_c
                    sz_c = tl.where(raw_z < 0, -1, tl.where(raw_z >= NZ, 1, 0))
                    ncz = raw_z - sz_c * NZ
                    cid = (ncx * NY + ncy) * NZ + ncz
                    lo = tl.load(CELL_OFF_ptr + cid)
                    hi = tl.load(CELL_OFF_ptr + cid + 1)
                    if CELL_SHIFT_FAST:
                        sxf = sx_c.to(tl.float64)
                        syf = sy_c.to(tl.float64)
                        szf = sz_c.to(tl.float64)
                        shx = sxf * a0 + syf * b0 + szf * c0
                        shy = sxf * a1 + syf * b1 + szf * c1
                        shz = sxf * a2 + syf * b2 + szf * c2
                        sid_c = ((sx_c + 1) * 3 + (sy_c + 1)) * 3 + (sz_c + 1)
                        for p0 in range(lo, hi, BJ):
                            p = p0 + tl.arange(0, BJ)
                            m = p < hi
                            p64 = p.to(tl.int64)
                            j = tl.load(CELL_ATOMS_ptr + p64, mask=m, other=0)
                            xj = tl.load(CELL_X_ptr + p64 * 3 + 0, mask=m, other=0.0)
                            yj = tl.load(CELL_X_ptr + p64 * 3 + 1, mask=m, other=0.0)
                            zj = tl.load(CELL_X_ptr + p64 * 3 + 2, mask=m, other=0.0)
                            rx = (xj - xi) + shx
                            ry = (yj - yi) + shy
                            rz = (zj - zi) + shz
                            r2 = rx * rx + ry * ry + rz * rz
                            keep = m & (j != i) & (r2 <= r_list_sq)
                            k_i32 = keep.to(tl.int32)
                            n_hit = tl.sum(k_i32, axis=0)
                            if n_hit > 0:
                                pos = tl.cumsum(k_i32, axis=0) - 1 + cnt
                                packed = (j << 10) | sid_c
                                in_cap = keep & (pos < CAP)
                                tl.store(NBR_ptr + nbr_row + pos.to(tl.int64), packed, mask=in_cap)
                                cnt += n_hit
                    else:
                        for p0 in range(lo, hi, BJ):
                            p = p0 + tl.arange(0, BJ)
                            m = p < hi
                            p64 = p.to(tl.int64)
                            j = tl.load(CELL_ATOMS_ptr + p64, mask=m, other=0)
                            xj = tl.load(CELL_X_ptr + p64 * 3 + 0, mask=m, other=0.0)
                            yj = tl.load(CELL_X_ptr + p64 * 3 + 1, mask=m, other=0.0)
                            zj = tl.load(CELL_X_ptr + p64 * 3 + 2, mask=m, other=0.0)
                            ddx = xj - xi
                            ddy = yj - yi
                            ddz = zj - zi
                            dfx = ddx * i00 + ddy * i10 + ddz * i20
                            dfy = ddx * i01 + ddy * i11 + ddz * i21
                            dfz = ddx * i02 + ddy * i12 + ddz * i22
                            sx = -tl.floor(dfx + 0.5)
                            sy = -tl.floor(dfy + 0.5)
                            sz = -tl.floor(dfz + 0.5)
                            rx = ddx + (sx * a0 + sy * b0 + sz * c0)
                            ry = ddy + (sx * a1 + sy * b1 + sz * c1)
                            rz = ddz + (sx * a2 + sy * b2 + sz * c2)
                            r2 = rx * rx + ry * ry + rz * rz
                            keep = m & (j != i) & (r2 <= r_list_sq)
                            k_i32 = keep.to(tl.int32)
                            n_hit = tl.sum(k_i32, axis=0)
                            if n_hit > 0:
                                pos = tl.cumsum(k_i32, axis=0) - 1 + cnt
                                sxi = tl.minimum(tl.maximum(sx.to(tl.int32) + 1, 0), 2)
                                syi = tl.minimum(tl.maximum(sy.to(tl.int32) + 1, 0), 2)
                                szi = tl.minimum(tl.maximum(sz.to(tl.int32) + 1, 0), 2)
                                sid = (sxi * 3 + syi) * 3 + szi
                                packed = (j << 10) | sid
                                in_cap = keep & (pos < CAP)
                                tl.store(NBR_ptr + nbr_row + pos.to(tl.int64), packed, mask=in_cap)
                                cnt += n_hit
        if cnt > CAP:
            tl.atomic_max(ERR_ptr, cnt)
            cnt = CAP
        tl.store(CNT_ptr + i, cnt)

    @triton.jit
    def _check_disp_flag_kernel(
        X_ptr,            # [N, 3] float64
        X_REF_ptr,        # [N, 3] float64
        THRESH_F64_ptr,   # [2] float64: [rebuild_thresh_sq, half_skin_sq] (exact IEEE-754 FP64!)
        FLAG_ptr,         # [1] int32 (0=ok, 1=need_rebuild, 2=exceeded_half_skin_or_nan)
        N,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        thresh_sq = tl.load(THRESH_F64_ptr + 0)
        half_skin_sq = tl.load(THRESH_F64_ptr + 1)
        idx64 = idx.to(tl.int64)
        dx = tl.load(X_ptr + idx64 * 3 + 0, mask=m, other=0.0) - tl.load(X_REF_ptr + idx64 * 3 + 0, mask=m, other=0.0)
        dy = tl.load(X_ptr + idx64 * 3 + 1, mask=m, other=0.0) - tl.load(X_REF_ptr + idx64 * 3 + 1, mask=m, other=0.0)
        dz = tl.load(X_ptr + idx64 * 3 + 2, mask=m, other=0.0) - tl.load(X_REF_ptr + idx64 * 3 + 2, mask=m, other=0.0)
        d2 = dx * dx + dy * dy + dz * dz
        # Separate fatal NaN/Inf (flag=3, via `(d2 - d2) != 0.0`) from half-skin (flag=2) and predictive (flag=1)
        has_nonfinite = tl.sum((m & ((d2 - d2) != 0.0)).to(tl.int32), axis=0)
        if has_nonfinite > 0:
            tl.atomic_max(FLAG_ptr, 3)
        else:
            over_half = tl.sum((m & (d2 >= half_skin_sq)).to(tl.int32), axis=0)
            if over_half > 0:
                tl.atomic_max(FLAG_ptr, 2)
            else:
                over_th = tl.sum((m & (d2 >= thresh_sq)).to(tl.int32), axis=0)
                if over_th > 0:
                    tl.atomic_max(FLAG_ptr, 1)

    @triton.jit
    def _morton_keys_kernel(
        X_ptr,        # [N, 3] float64
        INV_CELL_ptr, # [3, 3] float64
        KEYS_ptr,     # [N] int32 (30-bit unsigned Morton Z-order key in [0, 0x3FFFFFFF])
        N,
        BLOCK: tl.constexpr,
    ):
        """Compute 30-bit 3D Morton (Z-order) code from wrapped fractional coordinates."""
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
        fx = tl.where(fx >= 1.0, 0.0, fx)
        fy = tl.where(fy >= 1.0, 0.0, fy)
        fz = tl.where(fz >= 1.0, 0.0, fz)
        ix = tl.minimum(tl.maximum(tl.floor(fx * 1024.0).to(tl.int32), 0), 1023)
        iy = tl.minimum(tl.maximum(tl.floor(fy * 1024.0).to(tl.int32), 0), 1023)
        iz = tl.minimum(tl.maximum(tl.floor(fz * 1024.0).to(tl.int32), 0), 1023)

        # Bit-interleave 10 bits each into 30-bit Morton code (expand 10 -> 30 bits)
        ix = (ix | (ix << 16)) & 0x030000FF
        ix = (ix | (ix << 8)) & 0x0300F00F
        ix = (ix | (ix << 4)) & 0x030C30C3
        ix = (ix | (ix << 2)) & 0x09249249

        iy = (iy | (iy << 16)) & 0x030000FF
        iy = (iy | (iy << 8)) & 0x0300F00F
        iy = (iy | (iy << 4)) & 0x030C30C3
        iy = (iy | (iy << 2)) & 0x09249249

        iz = (iz | (iz << 16)) & 0x030000FF
        iz = (iz | (iz << 8)) & 0x0300F00F
        iz = (iz | (iz << 4)) & 0x030C30C3
        iz = (iz | (iz << 2)) & 0x09249249

        code = (ix << 2) | (iy << 1) | iz
        tl.store(KEYS_ptr + idx, code, mask=m)


def triclinic_planes(cell, inv, shifts, radius):
    """Conservative bounds for (shift - x_i) projected onto each reciprocal axis."""
    q = radius * np.linalg.norm(inv, axis=0)
    length = np.abs(cell).sum(axis=0) + np.max(np.abs(shifts), axis=0)
    margin = 128 * np.finfo(np.float64).eps * (1 + q + length @ np.abs(inv))
    margin += 4 * np.abs(cell @ inv - np.eye(3)).sum(axis=0)
    return np.ascontiguousarray(np.column_stack((inv.T, q + margin)))


class TriclinicNeighborList:
    """Zero-alloc GPU Verlet-skin neighbor list manager for fixed-cell NVT/NVE MD."""

    def __init__(
        self,
        n_atoms: int,
        cell_np: np.ndarray,
        rcut: float = 6.0,
        r_skin: float = 1.2,
        rebuild_thresh: Optional[float] = None,
        initial_cap: int = 256,
        device: torch.device | str = "musa:0",
        need_rev_slot: bool = True,
    ) -> None:
        self.n_atoms = int(n_atoms)
        if self.n_atoms <= 0 or self.n_atoms >= (1 << (31 - SHIFT_BITS)):
            raise ValueError(
                f"Atom count {self.n_atoms} outside valid int32 packing range [1, {(1 << (31 - SHIFT_BITS)) - 1}]"
            )
        self.device = torch.device(device)
        self.rcut = float(rcut)
        self.r_skin = float(r_skin)
        self.r_list = self.rcut + self.r_skin
        self.r_list_sq = self.r_list * self.r_list
        self.half_skin = 0.5 * self.r_skin
        self.half_skin_sq = self.half_skin * self.half_skin
        self.rebuild_thresh = float(rebuild_thresh) if rebuild_thresh is not None else self.half_skin
        self.rebuild_thresh_sq = self.rebuild_thresh * self.rebuild_thresh

        self.cell_np = np.asarray(cell_np, dtype=np.float64).reshape(3, 3).copy()
        self.inv_cell_np = np.linalg.inv(self.cell_np)
        self.volume, self.heights = compute_cell_heights(self.cell_np)
        if not (math.isfinite(self.volume) and self.volume > 1e-12):
            raise ValueError(f"Degenerate triclinic cell volume: {self.volume}")

        self.cell_gpu = torch.tensor(self.cell_np, dtype=torch.float64, device=self.device).contiguous()
        self.inv_cell_gpu = torch.tensor(self.inv_cell_np, dtype=torch.float64, device=self.device).contiguous()
        self.r_list_sq_f64 = torch.tensor([self.r_list_sq], dtype=torch.float64, device=self.device).contiguous()
        self.geom_f64 = torch.tensor(
            np.concatenate([self.cell_np.reshape(9), self.inv_cell_np.reshape(9), np.array([self.r_list_sq], dtype=np.float64)]),
            dtype=torch.float64,
            device=self.device,
        ).contiguous()
        self.disp_thresh_f64 = torch.tensor(
            [self.rebuild_thresh_sq, self.half_skin_sq], dtype=torch.float64, device=self.device
        ).contiguous()

        # Select cell-list vs unique-image vs multi-image all-pairs strategy
        r_cell_safe = self.r_list + 1e-4
        all_gt_2r = all(h > 2.0 * r_cell_safe for h in self.heights)
        all_ge_3r = all(h >= 3.0 * r_cell_safe for h in self.heights)
        # Only engage 3D cell-list for N in (512, 1024] when every axis has >= 3 exact bins (cell_v2);
        # otherwise (e.g. A01-S N=576 with h_y=13.35 in (2*r, 3*r)) stay on fast O(N^2) unique_image
        # so G_rebuild & multi-segment G_super remain 100% enabled!
        self.use_cell = ((self.n_atoms > 512) and all_ge_3r) or ((self.n_atoms > 1024) and all_gt_2r)
        # Uniqueness is geometric. Large unique-image systems use cell lists.
        self.unique_image = all_gt_2r
        self.use_unique_image = (not self.use_cell) and all_gt_2r
        self.use_cell_v2 = False
        self.use_fast_rebuild = False
        self.use_cell_runs = os.environ.get("DPA_MD_CELL_RUNS") != "0"
        fastnb_env = os.environ.get("DPA_MD_FASTNB", "1") != "0"
        self.use_fastnb_cell = fastnb_env and fastnb_cell_safe(
            self.cell_np, self.inv_cell_np, self.r_list, unique_image=False
        )
        self.use_fastnb_unique = fastnb_env and fastnb_cell_safe(
            self.cell_np, self.inv_cell_np, self.r_list, unique_image=True
        )
        self.use_fastnb = self.use_fastnb_cell if self.use_cell else self.use_fastnb_unique
        self._unique_image = (native_nblist_unique_image_f32
                              if self.use_fastnb_unique and self.n_atoms > 320 else native_nblist_unique_image)
        self.nbr_run_off: Optional[torch.Tensor] = None
        self.nbr_runs: Optional[torch.Tensor] = None
        self.nblocks_256 = (self.n_atoms + 255) // 256
        self.n_pad = ((self.n_atoms + 15) // 16) * 16
        self.block_hist: Optional[torch.Tensor] = None
        self.block_off: Optional[torch.Tensor] = None
        self.cell_x_soa: Optional[torch.Tensor] = None
        self.cell_xj_f32: Optional[torch.Tensor] = None
        self.nbr_cell_tbl: Optional[torch.Tensor] = None
        self.nbr_shift_tbl: Optional[torch.Tensor] = None

        if self.use_cell:
            self.nx = min(max(3, int(math.floor(self.heights[0] / r_cell_safe))), 64)
            self.ny = min(max(3, int(math.floor(self.heights[1] / r_cell_safe))), 64)
            self.nz = min(max(3, int(math.floor(self.heights[2] / r_cell_safe))), 64)
            self.ncells = self.nx * self.ny * self.nz
            if self.ncells + 1 >= (1 << 31):
                raise ValueError(f"Cell grid size {self.ncells} exceeds int32 indexing")
            self.shifts_np = build_27_shift_table(self.cell_np)
            self.zero_shift_id = 13  # (0, 0, 0) in {-1, 0, 1}^3
            self.atom_cell = torch.empty((self.n_atoms,), dtype=torch.int32, device=self.device)
            self.cell_cnt = torch.zeros((self.ncells,), dtype=torch.int32, device=self.device)
            self.cell_off = torch.empty((self.ncells + 1,), dtype=torch.int32, device=self.device)
            self.cell_cur = torch.empty((self.ncells,), dtype=torch.int32, device=self.device)
            self.cell_atoms = torch.empty((self.n_atoms,), dtype=torch.int32, device=self.device)
            self.cell_x = torch.empty((self.n_atoms, 3), dtype=torch.float64, device=self.device)
            # Exact mathematical sufficiency for cell-level unique shifts:
            # M_d >= 3 and bin perpendicular width h_d / M_d >= r_list + 1e-4 on every axis d
            self.cell_shift_fast = all(
                (n_d >= 3) and ((h / float(n_d)) >= r_cell_safe)
                for h, n_d in zip(self.heights, (self.nx, self.ny, self.nz))
            )
            # R2's 2048-cell LMS limit is tighter than R3's 14-bit rank limit.
            # Larger grids use the general cell builder, without bit slicing.
            if self.cell_shift_fast and self.ncells <= 2048:
                self.use_cell_v2 = True
                self.use_fast_rebuild = (os.environ.get("DPA_MD_FAST_REBUILD", "1") != "0") and (self.ncells <= 8192)
                nbr_c = np.empty((self.ncells, 27), dtype=np.int32)
                nbr_s = np.empty((self.ncells, 27), dtype=np.int32)
                for cx0 in range(self.nx):
                    for cy0 in range(self.ny):
                        for cz0 in range(self.nz):
                            c0 = (cx0 * self.ny + cy0) * self.nz + cz0
                            kk = 0
                            for dx_c in (-1, 0, 1):
                                rx = cx0 + dx_c
                                sx_c = -1 if rx < 0 else (1 if rx >= self.nx else 0)
                                ncx = rx - sx_c * self.nx
                                for dy_c in (-1, 0, 1):
                                    ry = cy0 + dy_c
                                    sy_c = -1 if ry < 0 else (1 if ry >= self.ny else 0)
                                    ncy = ry - sy_c * self.ny
                                    for dz_c in (-1, 0, 1):
                                        rz = cz0 + dz_c
                                        sz_c = -1 if rz < 0 else (1 if rz >= self.nz else 0)
                                        ncz = rz - sz_c * self.nz
                                        nbr_c[c0, kk] = (ncx * self.ny + ncy) * self.nz + ncz
                                        nbr_s[c0, kk] = ((sx_c + 1) * 3 + (sy_c + 1)) * 3 + (sz_c + 1)
                                        kk += 1
                off, runs = merge_rows(nbr_c, nbr_s)
                self.nbr_run_off = torch.from_numpy(off).to(self.device).contiguous()
                self.nbr_runs = torch.from_numpy(runs).to(self.device).contiguous()
                self.nbr_cell_tbl = torch.from_numpy(nbr_c).to(self.device).contiguous()
                self.nbr_shift_tbl = torch.from_numpy(nbr_s).to(self.device).contiguous()
                self.block_hist = torch.empty((self.nblocks_256, self.ncells), dtype=torch.int32, device=self.device)
                self.block_off = torch.empty((self.nblocks_256, self.ncells), dtype=torch.int32, device=self.device)
                # n_pad is fixed for this neighbor list. CAP retries reuse both buffers.
                self.cell_x_soa = torch.empty((3, self.n_pad), dtype=torch.float64, device=self.device)
                self.cell_xj_f32 = torch.empty((self.n_pad, 4), dtype=torch.float32, device=self.device)
        else:
            self.nx = self.ny = self.nz = 1
            self.ncells = 1
            if self.use_unique_image:
                self.shifts_np = build_27_shift_table(self.cell_np)
                self.zero_shift_id = 13
            else:
                self.shifts_np, _, _, self.zero_shift_id = build_shift_table(self.cell_np, self.r_list)
            self.atom_cell = None
            self.cell_cnt = None
            self.cell_off = None
            self.cell_cur = None
            self.cell_atoms = None
            self.cell_x = None
            self.cell_shift_fast = False

        self.shifts_gpu = torch.tensor(self.shifts_np, dtype=torch.float64, device=self.device).contiguous()
        self.n_shifts = int(self.shifts_np.shape[0])
        opp_np = np.arange(self.n_shifts - 1, -1, -1, dtype=np.int32)
        if self.n_shifts > 0 and float(np.max(np.abs(self.shifts_np + self.shifts_np[opp_np]))) >= 1e-12:
            opp_np = np.full((self.n_shifts,), -1, dtype=np.int32)
            for sid_i in range(self.n_shifts):
                d_opp = np.max(np.abs(self.shifts_np + self.shifts_np[sid_i]), axis=1)
                best_j = int(np.argmin(d_opp))
                if float(d_opp[best_j]) >= 1e-12:
                    raise RuntimeError(
                        f"Shift table lacks exact opposite vector for sid={sid_i} (min_err={d_opp[best_j]:.3e})"
                    )
                opp_np[sid_i] = best_j
        self.opp_shift_np = opp_np
        self.opp_shift_gpu = torch.tensor(self.opp_shift_np, dtype=torch.int32, device=self.device).contiguous()

        self.cap = int(((initial_cap + 31) // 32) * 32)
        self.need_rev_slot: bool = bool(need_rev_slot)
        self._rev_slot_valid: bool = False
        self.nbr_packed = torch.empty((self.n_atoms, self.cap), dtype=torch.int32, device=self.device)
        self.nbr_cnt = torch.empty((self.n_atoms,), dtype=torch.int32, device=self.device)
        if self.need_rev_slot:
            self.rev_slot = torch.full((self.n_atoms, self.cap), -1, dtype=torch.int32, device=self.device)
        else:
            self.rev_slot = torch.empty((1, 1), dtype=torch.int32, device=self.device)
        self.x_ref = torch.empty((self.n_atoms, 3), dtype=torch.float64, device=self.device)
        self.bind_status(torch.zeros((5,), dtype=torch.int32, device=self.device))
        self.half_edge_ok = True
        self.owner = None
        self.nbr_fast = None
        self.typed_valid = False
        self._typed_atype = None
        self._typed_t = 0
        self.always_one_gate = torch.ones((1,), dtype=torch.int32, device=self.device)
        self.gate_rebuild_cnt = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.morton_keys = torch.empty((self.n_atoms,), dtype=torch.int32, device=self.device)

        self.rebuild_count: int = 0
        self.half_skin_warnings: int = 0
        self._native_lib = resolve_native_md(self.device)
        self._mask = None
        if self._native_lib is not None and not self.use_cell and not self.unique_image:
            try:
                from infer_engine.cand_musa import triclinic_mask_launcher
            except ImportError:
                pass  # Standalone MD deployments may omit the inference companion.
            else:
                self._mask = triclinic_mask_launcher()
            if self._mask is not None:
                planes = triclinic_planes(self.cell_np, self.inv_cell_np, self.shifts_np, self.r_list)
                self._planes = torch.tensor(planes, dtype=torch.float64, device=self.device)

    def _multi_image(self, x, gate, wrapped):
        # The pruning proof requires 0 <= fractional x_j <= 1 on every axis.
        args = (x, self.shifts_gpu, self.r_list_sq_f64, self.nbr_packed, self.nbr_cnt, self.err_buf, gate)
        if wrapped and self._mask is not None:
            self._mask(*args, self._planes, self.zero_shift_id)
        else:
            native_nblist_allpairs(self._native_lib, *args, self.n_atoms, self.n_shifts, self.zero_shift_id, self.cap)

    def bind_typed(self, md) -> bool:
        """Allocate before capture. Morton rebuilds refresh the contents at the same address."""
        self.typed_valid = False
        self.nbr_fast = self._typed_atype = None
        self._typed_t = 0
        if not (md.wants_typed and self.n_atoms <= typed_limit() and self.use_cell_v2 and self.use_cell_runs and self.use_fastnb_cell
                and self._native_lib is not None and self.owner is None and md.args.cap == self.cap):
            return False
        self._typed_atype = md.bound["atype"]
        self._typed_t = md.args.t
        self.nbr_fast = torch.empty_like(self.nbr_packed)
        return True

    def bind_status(self, status: torch.Tensor) -> None:
        """Bind before graph capture. Only the EFV context owns word four."""
        if hasattr(self, "status"):
            status[:4].copy_(self.status[:4])
        self.status = status
        self.rebuild_flag = self.status[:1]
        self.err_buf = self.status[1:2]
        self.in_slot_err = self.status[2:3]
        self.dyn_gate = self.status[3:4]

    def wrap_inplace(self, x_gpu: torch.Tensor) -> None:
        """Wrap coordinates [N, 3] float64 into primary fractional box [0, 1)^3 in-place."""
        if self._native_lib is not None:
            native_wrap_positions(self._native_lib, x_gpu, self.cell_gpu, self.inv_cell_gpu, self.n_atoms)
        elif HAS_TRITON and x_gpu.device.type in ("musa", "cuda"):
            _wrap_positions_kernel[(triton.cdiv(self.n_atoms, 256),)](
                x_gpu, self.cell_gpu, self.inv_cell_gpu, self.n_atoms, 256, num_warps=4
            )
        else:
            frac = x_gpu @ self.inv_cell_gpu
            shift = torch.floor(frac)
            shift = torch.where((frac - shift) >= 1.0, shift + 1.0, shift)
            x_gpu.sub_(shift @ self.cell_gpu)

    @property
    def supports_captured_rebuild(self) -> bool:
        """True when rebuild body is 100% pure-native, zero-PyTorch, and MUSAGraph-capturable."""
        if self._native_lib is None:
            return False
        return (not self.use_cell) or self.use_cell_v2

    @property
    def supports_fused_small_boundary(self) -> bool:
        """Disabled after :v4-rc1 S5000 silicon profiling: 1-CTA K26 serialized O(N^2) rebuilds
        onto 1/128 MP (+26.2 us on A08-S, +5.6 us on G06-S); all S-tier systems now route via
        K27 (dpa4c_md_gate_and_wrap_clear) + multi-CTA K17 (36/64/144 CTAs) instead."""
        return False

    @property
    def supports_gate_wrap_fused(self) -> bool:
        """True for all non-cell S-tier systems (G06-S, A08-S, A01-S) using K27 2-in-1 fused
        gate + wrap_clear followed by multi-CTA K17 unique_image/allpairs."""
        return (self._native_lib is not None) and (not self.use_cell)

    def gated_rebuild_and_baoab_s1_small_gpu(
        self,
        x_in: torch.Tensor,
        x_out: torch.Tensor,
        v: torch.Tensor,
        f: torch.Tensor,
        inv_mass: torch.Tensor,
        sqrt_inv_mass: torch.Tensor,
        perm_to_orig: torch.Tensor,
        params_f64: torch.Tensor,
        seed_i64_buf: torch.Tensor,
        rng_step_buf: torch.Tensor,
    ) -> None:
        """4-in-1 fused G_super segment boundary: gate + wrap_clear + LDS unique_image + baoab_step1 (1 launch)."""
        if not self.supports_fused_small_boundary:
            raise ValueError(
                f"gated_rebuild_and_baoab_s1_small_gpu requires native unique_image with 1<=N<=256 "
                f"(got N={self.n_atoms}, use_cell={self.use_cell}, use_unique_image={self.use_unique_image})"
            )
        assert self._native_lib is not None
        self.typed_valid = False
        native_gated_rebuild_and_baoab_s1_small(
            self._native_lib,
            x_in, x_out, self.x_ref, v, f, inv_mass, sqrt_inv_mass, perm_to_orig,
            params_f64, seed_i64_buf, rng_step_buf, self.rebuild_flag,
            self.geom_f64, self.nbr_packed, self.nbr_cnt, self.err_buf, self.gate_rebuild_cnt,
            self.n_atoms, self.cap,
        )

    def gate_and_wrap_clear_and_build_gpu(self, x_gpu: torch.Tensor) -> None:
        """2-launch gated rebuild for non-cell systems (fused gate+wrap_clear -> unique_image/allpairs)."""
        if not self.supports_gate_wrap_fused:
            raise ValueError(
                f"gate_and_wrap_clear_and_build_gpu requires native non-cell system "
                f"(got N={self.n_atoms}, use_cell={self.use_cell})"
            )
        lib = self._native_lib
        assert lib is not None
        self.typed_valid = False
        native_gate_and_wrap_clear(
            lib, x_gpu, self.x_ref, self.geom_f64,
            self.err_buf, self.rebuild_flag, self.dyn_gate, self.gate_rebuild_cnt,
            self.n_atoms,
        )
        if self.use_unique_image:
            self._unique_image(
                lib, x_gpu, self.cell_gpu, self.inv_cell_gpu, self.r_list_sq_f64,
                self.nbr_packed, self.nbr_cnt, self.err_buf, self.dyn_gate,
                self.n_atoms, self.cap,
            )
        else:
            self._multi_image(x_gpu, self.dyn_gate, True)
        if self.need_rev_slot:
            native_build_rev_slot(
                lib, self.nbr_packed, self.nbr_cnt, self.opp_shift_gpu,
                self.rev_slot, self.err_buf, self.dyn_gate,
                self.n_atoms, self.n_shifts, self.cap,
            )

        self._assign_owner_slots(gated=True)

    def gate_rebuild_gpu(self) -> None:
        """Device-side rebuild gate for multi-segment G_super (zero host sync)."""
        assert self._native_lib is not None
        native_gate_rebuild(
            self._native_lib, self.rebuild_flag, self.dyn_gate,
            self.err_buf, self.gate_rebuild_cnt,
        )

    def latch_err_to_flag_gpu(self) -> None:
        """Escalate any in-graph CAP overflow (err_buf > 0) into sticky rebuild_flag >= 4."""
        assert self._native_lib is not None
        native_latch_err_to_flag(self._native_lib, self.rebuild_flag, self.err_buf)

    def total_rebuilds(self) -> int:
        """Return total neighbor rebuilds (host-triggered + device-gated inside G_super)."""
        return int(self.rebuild_count) + int(self.gate_rebuild_cnt.item())

    def _assign_owner_slots(self, gated=False) -> None:
        if self.owner is not None and self.half_edge_ok and self.owner.args.cap == self.cap:
            self.owner.assign(gated)

    def read_build_error(self) -> int:
        if self.owner is None:
            error = int(self.err_buf.item())
            if error == 0x40000001:
                self.typed_valid = False
                raise RuntimeError("Invalid atom, shift or active species in typed neighbor scan")
            return error
        _, overflow, slot_err, _, _ = self.status.cpu().tolist()
        owner = self.owner
        if not overflow and self.half_edge_ok and owner.args.cap == self.cap:
            wide = bool(owner.args.mail_ovf)
            # The 64-slot assigner already reports code 2 on the 65th
            # reservation. Normal lists need no reduction, allocation or sync.
            if (slot_err == 2 and not wide) or (wide and not slot_err and not owner.mail_changed
                                                and int(owner.in_cnt.max().item()) <= 64):
                owner.resize_mail(not wide)
                owner.assign(False)
                slot_err = int(self.in_slot_err.item())
            if slot_err:
                self.half_edge_ok = False
        return int(overflow)

    def reset_fast_rebuild_state(self) -> None:
        """Zero CELL_CNT scratch so atomic R1_wcoal starts clean after any rollback or recovery."""
        if self.cell_cnt is not None:
            self.cell_cnt.zero_()

    def build_body_native_gpu(
        self,
        x_gpu: torch.Tensor,
        *,
        wrap: bool = True,
        gate: Optional[torch.Tensor] = None,
        coords_wrapped: Optional[bool] = None,
        fuse_gate: bool = False,
    ) -> None:
        """Execute complete wrap + X_REF save + status clear + neighbor build in 2 or 4 native kernels.

        100% MUSAGraph-capturable (zero PyTorch ops, zero allocations, zero host syncs).
        Pass `gate=self.dyn_gate` for device-gated in-graph rebuild; omit for unconditional rebuild.
        Caller must check `err_buf` (or latched `flag >= 4`) after replay/execution.
        """
        lib = self._native_lib
        assert lib is not None
        if fuse_gate and (not self.use_cell_v2 or gate is not self.dyn_gate):
            raise ValueError("R1 gate fusion requires the dynamic cell_v2 boundary")
        gate_t = self.always_one_gate if gate is None else gate
        is_wrapped = wrap if coords_wrapped is None else bool(coords_wrapped)
        was_valid = self.typed_valid
        self.typed_valid = False
        if self.use_cell_v2:
            assert (
                self.atom_cell is not None
                and self.block_hist is not None
                and self.block_off is not None
                and self.cell_off is not None
                and self.cell_atoms is not None
                and self.cell_x_soa is not None
                and self.nbr_cell_tbl is not None
                and self.nbr_shift_tbl is not None
            )
            packed = is_wrapped and self.use_cell_runs and self.use_fastnb_cell
            owner = self.owner
            # Owner R4 reads the dynamic gate directly from STATUS[3].
            fuse_owner = (packed and owner is not None and self.half_edge_ok
                          and not owner.args.mail_ovf  # Frozen R4 emits only 7-bit slots (NO_SLOT=127, MAIL_CAP=64).
                          and not getattr(owner, "v18_x6", False)  # v18_x6 uses 8-bit slots (NO_SLOT=255, MAIL_CAP=160).
                          and owner.args.cap == self.cap and self.n_atoms <= 16384
                          and (gate is None or gate is self.dyn_gate))
            use_typed_scan = bool(packed and self.nbr_fast is not None and owner is None)
            # Wave-18 (:v16) WCOAL R1-R3 + 1-word Epilogue-Flush R4 fast path (with strict Test-B bounds)
            fast_mode: Optional[str] = None
            if (
                self.use_fast_rebuild and packed and self.ncells <= 8192
                and (gate is None or gate is self.dyn_gate)
                and self.cell_cnt is not None and self.cell_cur is not None
                and self.nbr_run_off is not None and self.nbr_runs is not None
                and self.cell_xj_f32 is not None
            ):
                if fuse_owner:
                    if owner.pack_tj and 1 <= owner.args.t <= 4 and self.n_atoms <= 16384:
                        fast_mode = "owner"
                elif use_typed_scan:
                    if (
                        self._typed_atype is not None and 1 <= self._typed_t <= 4
                        and self.n_atoms <= 16384 and self.n_atoms <= typed_limit() and self.cap <= 192
                    ):
                        fast_mode = "typed"
                else:
                    if self.n_atoms < (1 << 21):
                        fast_mode = "plain"
            if fast_mode is not None:
                native_r1_wcoal(
                    lib, x_gpu, self.x_ref, self.cell_gpu, self.inv_cell_gpu,
                    self.atom_cell, self.cell_cnt, self.status if fuse_gate else gate_t,
                    self.n_atoms, self.nx, self.ny, self.nz, do_wrap=wrap,
                    rebuild_counter=self.gate_rebuild_cnt if fuse_gate else None,
                )
                native_r2_scan8k(
                    lib, self.cell_cnt, self.cell_off, self.cell_cur,
                    self.err_buf, self.rebuild_flag,
                    self.in_slot_err if fast_mode == "owner" else None,
                    gate_t, self.ncells,
                )
                r3_types = (
                    owner.bound["atype"] if fast_mode == "owner"
                    else self._typed_atype if fast_mode == "typed" else None
                )
                r3_t_act = (
                    owner.args.t if fast_mode == "owner"
                    else self._typed_t if fast_mode == "typed" else 0
                )
                native_r3_wcoal(
                    lib, x_gpu, self.atom_cell, self.cell_cur, self.cell_atoms, self.cell_xj_f32,
                    gate_t, self.n_atoms, self.ncells, self.n_pad,
                    in_cnt=owner.in_cnt if fast_mode == "owner" else None,
                    types_act=r3_types, t_act=r3_t_act,
                )
                native_r4_epi(
                    lib, fast_mode, x_gpu, self.shifts_gpu, self.r_list_sq_f64,
                    self.atom_cell, self.nbr_run_off, self.nbr_runs,
                    self.cell_off, self.cell_atoms, self.cell_xj_f32,
                    self.nbr_packed, self.nbr_cnt, self.status,
                    self.n_atoms, self.ncells, self.n_pad, self.cap,
                    gated=(gate is not None),
                    aux_buf=(
                        owner.nbr_slot if fast_mode == "owner"
                        else self.nbr_fast if fast_mode == "typed" else None
                    ),
                    in_cnt=owner.in_cnt if fast_mode == "owner" else None,
                )
                if fast_mode == "typed":
                    self.typed_valid = gate is None or was_valid
                if self.need_rev_slot:
                    native_build_rev_slot(
                        lib, self.nbr_packed, self.nbr_cnt, self.opp_shift_gpu,
                        self.rev_slot, self.err_buf, gate_t,
                        self.n_atoms, self.n_shifts, self.cap,
                    )
                if not fuse_owner:
                    self._assign_owner_slots(gate is not None)
                return

            native_wrap_and_cell_hist(
                lib, x_gpu, self.x_ref, self.cell_gpu, self.inv_cell_gpu,
                self.atom_cell, self.block_hist, self.status if fuse_gate else gate_t,
                self.n_atoms, self.nx, self.ny, self.nz, do_wrap=wrap,
                rebuild_counter=self.gate_rebuild_cnt if fuse_gate else None,
            )
            native_cell_scan_offsets(
                lib, self.block_hist, self.block_off, self.cell_off,
                self.err_buf, self.rebuild_flag, gate_t, self.nblocks_256, self.ncells,
            )
            scatter_args = (
                lib, x_gpu, self.atom_cell, self.block_off, self.cell_off,
                self.cell_atoms, self.cell_x_soa, gate_t, self.n_atoms, self.ncells, self.n_pad,
            )
            if packed:
                native_cell_scatter_det_soa_xj(
                    *scatter_args, self.cell_xj_f32,
                    in_cnt=owner.in_cnt if fuse_owner else None,
                    slot_err=self.in_slot_err if fuse_owner else None,
                )
            else:
                native_cell_scatter_det_soa(*scatter_args)
            if self.use_cell_runs:
                assert self.nbr_run_off is not None and self.nbr_runs is not None
                first, second = self.nbr_run_off, self.nbr_runs
            else:
                first, second = self.nbr_cell_tbl, self.nbr_shift_tbl
            scan_args = (lib, x_gpu, self.shifts_gpu, self.r_list_sq_f64, self.atom_cell,
                         first, second, self.cell_off, self.cell_atoms, self.cell_x_soa)
            if fuse_owner:
                # K1's active IDs are permuted in place before every Morton rebuild.
                pack = owner.pack_tj
                native_cell_nblist_v2_runs_f32_owner(
                    *scan_args, self.cell_xj_f32, self.nbr_packed, self.nbr_cnt, owner.nbr_slot,
                    owner.in_cnt, self.status, self.n_atoms, self.ncells, self.n_pad, self.cap,
                    gated=gate is not None, types_act=owner.bound["atype"] if pack else None,
                    t_act=owner.args.t if pack else 0,
                )
            elif packed and self.nbr_fast is not None and owner is None:
                native_cell_nblist_v2_runs_f32(
                    *scan_args, self.nbr_packed, self.nbr_cnt, self.err_buf, gate_t,
                    self.n_atoms, self.ncells, self.n_pad, self.cap, self.cell_xj_f32,
                    nbr_fast=self.nbr_fast, types_act=self._typed_atype, t_act=self._typed_t,
                )
                # A closed gate leaves both arrays intact and cannot initialize a sidecar.
                self.typed_valid = gate is None or was_valid
            else:
                scan = (native_cell_nblist_v2_runs_f32 if packed else
                        native_cell_nblist_v2_runs if self.use_cell_runs else native_cell_nblist_v2_fast)
                xj = (self.cell_xj_f32,) if packed else ()
                scan(*scan_args, self.nbr_packed, self.nbr_cnt, self.err_buf, gate_t,
                     self.n_atoms, self.ncells, self.n_pad, self.cap, *xj)
            if self.need_rev_slot:
                native_build_rev_slot(
                    lib, self.nbr_packed, self.nbr_cnt, self.opp_shift_gpu,
                    self.rev_slot, self.err_buf, gate_t,
                    self.n_atoms, self.n_shifts, self.cap,
                )
            if not fuse_owner:
                self._assign_owner_slots(gate is not None)
            return

        native_wrap_and_clear(
            lib, x_gpu, self.x_ref, self.cell_gpu, self.inv_cell_gpu,
            self.err_buf, self.rebuild_flag, gate_t, self.n_atoms, do_wrap=wrap,
        )
        if self.use_unique_image:
            uniq_fn = self._unique_image if is_wrapped else native_nblist_unique_image
            uniq_fn(
                lib, x_gpu, self.cell_gpu, self.inv_cell_gpu, self.r_list_sq_f64,
                self.nbr_packed, self.nbr_cnt, self.err_buf, gate_t,
                self.n_atoms, self.cap,
            )
        else:
            self._multi_image(x_gpu, gate_t, is_wrapped)
        if self.need_rev_slot:
            native_build_rev_slot(
                lib, self.nbr_packed, self.nbr_cnt, self.opp_shift_gpu,
                self.rev_slot, self.err_buf, gate_t,
                self.n_atoms, self.n_shifts, self.cap,
            )
        self._assign_owner_slots(gate is not None)

    def _build_once(self, x_gpu: torch.Tensor, *, coords_wrapped: bool = True) -> None:
        self.typed_valid = False
        self.err_buf.zero_()
        if self._native_lib is not None:
            if self.use_cell:
                self.cell_cnt.zero_()
                native_cell_count(
                    self._native_lib, x_gpu, self.inv_cell_gpu, self.atom_cell, self.cell_cnt,
                    self.n_atoms, self.nx, self.ny, self.nz,
                )
                self.cell_off[0] = 0
                torch.cumsum(self.cell_cnt, dim=0, dtype=torch.int32, out=self.cell_off[1:])
                self.cell_cur.copy_(self.cell_off[:-1])
                native_cell_scatter(
                    self._native_lib, x_gpu, self.atom_cell, self.cell_cur,
                    self.cell_atoms, self.cell_x, self.n_atoms, self.ncells,
                )
                native_cell_nblist(
                    self._native_lib, x_gpu, self.cell_gpu, self.inv_cell_gpu, self.r_list_sq_f64,
                    self.cell_off, self.cell_atoms, self.cell_x,
                    self.nbr_packed, self.nbr_cnt, self.err_buf,
                    self.n_atoms, self.nx, self.ny, self.nz, self.cap, self.cell_shift_fast,
                )
            elif self.use_unique_image:
                uniq_fn = self._unique_image if coords_wrapped else native_nblist_unique_image
                uniq_fn(
                    self._native_lib, x_gpu, self.cell_gpu, self.inv_cell_gpu, self.r_list_sq_f64,
                    self.nbr_packed, self.nbr_cnt, self.err_buf, self.always_one_gate,
                    self.n_atoms, self.cap,
                )
            else:
                self._multi_image(x_gpu, self.always_one_gate, coords_wrapped)
            if self.need_rev_slot:
                native_build_rev_slot(
                    self._native_lib, self.nbr_packed, self.nbr_cnt, self.opp_shift_gpu,
                    self.rev_slot, self.err_buf, self.always_one_gate,
                    self.n_atoms, self.n_shifts, self.cap,
                )
        elif HAS_TRITON and x_gpu.device.type in ("musa", "cuda"):
            if self.use_cell:
                self.cell_cnt.zero_()
                _cell_count_kernel[(triton.cdiv(self.n_atoms, 256),)](
                    x_gpu, self.inv_cell_gpu, self.atom_cell, self.cell_cnt,
                    self.n_atoms, self.nx, self.ny, self.nz, 256, num_warps=4,
                )
                self.cell_off[0] = 0
                torch.cumsum(self.cell_cnt, dim=0, dtype=torch.int32, out=self.cell_off[1:])
                self.cell_cur.copy_(self.cell_off[:-1])
                _cell_scatter_kernel[(triton.cdiv(self.n_atoms, 256),)](
                    x_gpu, self.atom_cell, self.cell_cur, self.cell_atoms, self.cell_x,
                    self.n_atoms, 256, num_warps=4,
                )
                _cell_nblist_kernel[(self.n_atoms,)](
                    x_gpu, self.cell_gpu, self.inv_cell_gpu, self.r_list_sq_f64,
                    self.cell_off, self.cell_atoms, self.cell_x,
                    self.nbr_packed, self.nbr_cnt, self.err_buf,
                    self.n_atoms, self.nx, self.ny, self.nz,
                    self.cap, 32, self.cell_shift_fast, num_warps=4,
                )
            else:
                bj = 64 if self.n_atoms >= 64 else 32
                _nblist_allpairs_kernel[(self.n_atoms,)](
                    x_gpu, self.shifts_gpu, self.r_list_sq_f64,
                    self.nbr_packed, self.nbr_cnt, self.err_buf,
                    self.n_atoms, self.n_shifts, self.zero_shift_id,
                    self.cap, bj, num_warps=4,
                )
            if self.need_rev_slot and int(self.err_buf.item()) == 0:
                self._build_rev_slot_cpu()
        else:
            # Pure PyTorch reference fallback (CPU/GPU offline testing)
            self._build_once_torch(x_gpu)
            if self.need_rev_slot and int(self.err_buf.item()) == 0:
                self._build_rev_slot_cpu()

    def _build_rev_slot_cpu(self) -> None:
        """Exact CPU reference reverse-slot map builder (fallback when native MD .mubin is inactive)."""
        nbr_np = self.nbr_packed.detach().cpu().numpy()
        cnt_np = self.nbr_cnt.detach().cpu().numpy()
        opp_np = self.opp_shift_np
        n = self.n_atoms
        cap = self.cap
        rev_np = np.full((n, cap), -1, dtype=np.int32)
        lookup: List[dict[int, int]] = []
        for i in range(n):
            c_i = min(max(int(cnt_np[i]), 0), cap)
            d: dict[int, int] = {}
            for p in range(c_i):
                pk = int(nbr_np[i, p])
                if pk in d:
                    self.rev_slot.fill_(-1)
                    self.err_buf.fill_(0x40000000)
                    return
                d[pk] = p
            lookup.append(d)
        for i in range(n):
            c_i = min(max(int(cnt_np[i]), 0), cap)
            for p in range(c_i):
                pk = int(nbr_np[i, p])
                j = pk >> SHIFT_BITS
                sid = pk & SHIFT_MASK
                if pk < 0 or j >= n or sid >= self.n_shifts:
                    self.rev_slot.fill_(-1)
                    self.err_buf.fill_(0x40000000)
                    return
                target = (i << SHIFT_BITS) | int(opp_np[sid])
                p_rev = lookup[j].get(target, -1)
                if p_rev < 0:
                    self.rev_slot.fill_(-1)
                    self.err_buf.fill_(0x40000000)
                    return
                rev_np[i, p] = j * cap + p_rev
        self.rev_slot.copy_(torch.from_numpy(rev_np).to(self.device))

    def _rebuild_rev_slot_inplace(self) -> None:
        """Recompute `self.rev_slot` for the current `self.nbr_packed`, `self.nbr_cnt`, and `self.cap`."""
        if tuple(self.rev_slot.shape) != (self.n_atoms, self.cap):
            self.rev_slot = torch.full((self.n_atoms, self.cap), -1, dtype=torch.int32, device=self.device)
        self.err_buf.zero_()
        if self._native_lib is not None:
            native_build_rev_slot(
                self._native_lib, self.nbr_packed, self.nbr_cnt, self.opp_shift_gpu,
                self.rev_slot, self.err_buf, self.always_one_gate,
                self.n_atoms, self.n_shifts, self.cap,
            )
        else:
            self._build_rev_slot_cpu()
        ovf = int(self.err_buf.item())
        if ovf >= 0x40000000:
            self._rev_slot_valid = False
            raise RuntimeError(f"Asymmetric neighbor list detected during rev_slot rebuild (err={ovf})")
        self._rev_slot_valid = True

    def set_need_rev_slot(self, needed: bool) -> None:
        """Enable or disable `rev_slot` construction; lazily populates `rev_slot` when enabling."""
        want = bool(needed)
        if not want:
            self.need_rev_slot = False
            self._rev_slot_valid = False
            return
        self.need_rev_slot = True
        if tuple(self.rev_slot.shape) != (self.n_atoms, self.cap):
            self.rev_slot = torch.full((self.n_atoms, self.cap), -1, dtype=torch.int32, device=self.device)
            self._rev_slot_valid = False
        if not self._rev_slot_valid:
            self._rebuild_rev_slot_inplace()

    def ensure_rev_slot(self) -> torch.Tensor:
        """Guarantee `self.rev_slot` is allocated and up to date, returning it."""
        self.set_need_rev_slot(True)
        return self.rev_slot

    def _build_once_torch(self, x: torch.Tensor) -> None:
        """Exact multi-image neighbor list in pure PyTorch (for CPU offline verification)."""
        self.typed_valid = False
        n = self.n_atoms
        dev = x.device
        # Compute pairwise distances over all shifts in self.shifts_gpu
        # (NS, N, N, 3) can be large, so loop over shifts
        nbr_lists: List[List[int]] = [[] for _ in range(n)]
        x_np = x.detach().cpu().numpy()
        s_np = self.shifts_np
        r2_cut = self.r_list_sq
        for sid in range(self.n_shifts):
            sx = s_np[sid]
            diff = (x_np[None, :, :] - x_np[:, None, :]) + sx[None, None, :]
            r2 = np.sum(diff * diff, axis=-1)
            if sid == self.zero_shift_id:
                np.fill_diagonal(r2, r2_cut + 1.0)
            ii, jj = np.nonzero(r2 <= r2_cut)
            for i_idx, j_idx in zip(ii.tolist(), jj.tolist()):
                nbr_lists[i_idx].append((j_idx << SHIFT_BITS) | sid)
        max_cnt = max((len(lst) for lst in nbr_lists), default=0)
        if max_cnt > self.cap:
            self.err_buf.fill_(max_cnt)
            return
        nbr_np = np.zeros((n, self.cap), dtype=np.int32)
        cnt_np = np.zeros((n,), dtype=np.int32)
        for i_idx, lst in enumerate(nbr_lists):
            c_i = len(lst)
            cnt_np[i_idx] = c_i
            if c_i > 0:
                nbr_np[i_idx, :c_i] = lst
        self.nbr_packed.copy_(torch.from_numpy(nbr_np).to(dev))
        self.nbr_cnt.copy_(torch.from_numpy(cnt_np).to(dev))

    def _resize_typed(self) -> None:
        self.typed_valid = False
        if self.nbr_fast is not None:
            self.nbr_fast = torch.empty_like(self.nbr_packed) if self.cap <= 192 else None

    def _grow_cap(self, ovf: int) -> None:
        self.cap = int(((ovf + 63) // 64) * 64 + 64)
        self.nbr_packed = torch.empty((self.n_atoms, self.cap), dtype=torch.int32, device=self.device)
        self._resize_typed()
        if self.need_rev_slot:
            self.rev_slot = torch.full((self.n_atoms, self.cap), -1, dtype=torch.int32, device=self.device)
        else:
            self.rev_slot = torch.empty((1, 1), dtype=torch.int32, device=self.device)

    def build(self, x_gpu: torch.Tensor, *, wrap: bool = True, coords_wrapped: bool = False) -> bool:
        """Build neighbor list and save x_ref. Returns True if CAP had to grow (invalidating graphs)."""
        if self.supports_captured_rebuild:
            self.reset_fast_rebuild_state()
            cap_grew = False
            do_wrap = wrap
            while True:
                self._rev_slot_valid = False
                self.build_body_native_gpu(x_gpu, wrap=do_wrap, coords_wrapped=wrap or coords_wrapped)
                ovf = self.read_build_error()
                if ovf == 0:
                    break
                if ovf >= 0x40000000:
                    raise RuntimeError(f"Asymmetric neighbor list detected during rev_slot build (err={ovf})")
                self._grow_cap(ovf)
                cap_grew = True
                do_wrap = False  # x_gpu was already wrapped on the first pass
            self._rev_slot_valid = bool(self.need_rev_slot)
            self.rebuild_count += 1
            return cap_grew

        if wrap:
            self.wrap_inplace(x_gpu)
        cap_grew = False
        while True:
            self._rev_slot_valid = False
            self._build_once(x_gpu, coords_wrapped=wrap or coords_wrapped)
            self._assign_owner_slots()
            ovf = self.read_build_error()
            if ovf == 0:
                break
            if ovf >= 0x40000000:
                raise RuntimeError(f"Asymmetric neighbor list detected during rev_slot build (err={ovf})")
            self._grow_cap(ovf)
            cap_grew = True
        self._rev_slot_valid = bool(self.need_rev_slot)
        self.x_ref.copy_(x_gpu)
        self.rebuild_flag.zero_()
        self.rebuild_count += 1
        return cap_grew

    def finish_captured_rebuild(self, x_gpu: torch.Tensor, *, nbr_fast=None) -> bool:
        """Complete a captured `G_rebuild.replay()`: check overflow once and grow+rebuild if needed."""
        self.typed_valid = False
        ovf = self.read_build_error()
        if ovf == 0:
            self.typed_valid = nbr_fast is not None and nbr_fast is self.nbr_fast
            self._rev_slot_valid = bool(self.need_rev_slot)
            self.rebuild_count += 1
            return False
        if ovf >= 0x40000000:
            self._rev_slot_valid = False
            raise RuntimeError(f"Asymmetric neighbor list detected during captured rev_slot build (err={ovf})")
        self._grow_cap(ovf)
        self._rev_slot_valid = False
        # x_gpu was already wrapped inside G_rebuild; finish build eagerly without double-wrapping
        self.build(x_gpu, wrap=False, coords_wrapped=True)
        return True

    def tighten_cap_initial(self) -> int:
        """Auto-size `self.cap` after step-0 build (before prepare_context/capture) to cut LLC bloat."""
        max_cnt = int(self.nbr_cnt.max().item()) if self.n_atoms > 0 else 0
        # Thermal headroom (+15% + 13), 32-aligned (>= 64), preserves 128B row alignment:
        # gives A08-S/M/L (+3..+5) margin below CAP=128 while giving high-T liquid A01-L
        # (max_cnt>=101) full CAP=160 headroom for 0 rollbacks and half_edge=True.
        padded = int(math.ceil(max_cnt * 1.15)) + 13
        target_cap = max(64, int(((padded + 31) // 32) * 32))
        if target_cap < self.cap:
            self.nbr_packed = self.nbr_packed[:, :target_cap].contiguous()
            self.cap = target_cap
            self._resize_typed()
            self._rev_slot_valid = False
            if self.need_rev_slot:
                self.rev_slot = torch.full((self.n_atoms, self.cap), -1, dtype=torch.int32, device=self.device)
                self._rebuild_rev_slot_inplace()
            else:
                self.rev_slot = torch.empty((1, 1), dtype=torch.int32, device=self.device)
        return self.cap

    def check_displacement_gpu(self, x_gpu: torch.Tensor) -> None:
        """Update `self.rebuild_flag` on GPU (zero host sync; sticky max; exact FP64 thresholds)."""
        if self._native_lib is not None:
            native_check_disp_flag(
                self._native_lib, x_gpu, self.x_ref, self.disp_thresh_f64,
                self.rebuild_flag, self.n_atoms,
            )
        elif HAS_TRITON and x_gpu.device.type in ("musa", "cuda"):
            _check_disp_flag_kernel[(triton.cdiv(self.n_atoms, 256),)](
                x_gpu, self.x_ref, self.disp_thresh_f64, self.rebuild_flag,
                self.n_atoms, 256, num_warps=4,
            )
        else:
            diff = x_gpu - self.x_ref
            d2 = torch.sum(diff * diff, dim=-1)
            if not bool(torch.all(torch.isfinite(d2)).item()):
                self.rebuild_flag.clamp_min_(3)
                return
            max_d2 = float(torch.max(d2).item())
            if max_d2 >= self.half_skin_sq:
                self.rebuild_flag.clamp_min_(2)
            elif max_d2 >= self.rebuild_thresh_sq:
                self.rebuild_flag.clamp_min_(1)

    def chunk_flag(self, flag: int, nb_err: int, slot_err: int, speculative: bool) -> int:
        if not speculative and flag == 3:
            raise RuntimeError("Non-finite (NaN/Inf) atomic displacement detected during GPU MD!")
        if nb_err:
            flag = max(flag, 4)
        if self.owner is not None and slot_err:
            # The gated list may have been consumed. Roll back before a new
            # assignment and recapture every graph that embeds the old slots.
            if slot_err == 2 and not self.owner.args.mail_ovf:
                self.owner.resize_mail(True)
            else:
                self.half_edge_ok = False
            flag = max(flag, 4)
        if flag == 2:
            self.half_skin_warnings += 1
        return flag

    def needs_rebuild_raw(self) -> int:
        """Read raw sticky flag without raising (used for speculative G_super rollback handling)."""
        flag, nb_err, slot_err, _, _ = self.status.cpu().tolist()
        return self.chunk_flag(flag, nb_err, slot_err, speculative=True)

    def needs_rebuild(self, x_gpu: Optional[torch.Tensor] = None) -> int:
        """Host check returning 0 (ok), 1 (rebuild needed), 2 (half-skin exceeded); raises on NaN (3)."""
        if x_gpu is not None:
            self.check_displacement_gpu(x_gpu)
        flag = int(self.rebuild_flag.item())
        if flag >= 3:
            raise RuntimeError("Non-finite (NaN/Inf) atomic displacement detected during GPU MD!")
        if flag >= 2:
            self.half_skin_warnings += 1
        return flag

    def compute_morton_order(self, x_gpu: torch.Tensor) -> torch.Tensor:
        """Compute 3D Morton Z-order sort permutation [N] int64 on GPU."""
        if self._native_lib is not None:
            native_morton_keys(
                self._native_lib, x_gpu, self.inv_cell_gpu, self.morton_keys, self.n_atoms,
            )
        elif HAS_TRITON and x_gpu.device.type in ("musa", "cuda"):
            _morton_keys_kernel[(triton.cdiv(self.n_atoms, 256),)](
                x_gpu, self.inv_cell_gpu, self.morton_keys, self.n_atoms, 256, num_warps=4
            )
        else:
            frac = x_gpu @ self.inv_cell_gpu
            frac = frac - torch.floor(frac)
            frac = torch.where(frac >= 1.0, torch.zeros_like(frac), frac)
            ix = torch.clamp(torch.floor(frac[:, 0] * 1024.0).to(torch.int32), 0, 1023)
            iy = torch.clamp(torch.floor(frac[:, 1] * 1024.0).to(torch.int32), 0, 1023)
            iz = torch.clamp(torch.floor(frac[:, 2] * 1024.0).to(torch.int32), 0, 1023)

            def _part1by2(v: torch.Tensor) -> torch.Tensor:
                v = (v | (v << 16)) & 0x030000FF
                v = (v | (v << 8)) & 0x0300F00F
                v = (v | (v << 4)) & 0x030C30C3
                v = (v | (v << 2)) & 0x09249249
                return v

            self.morton_keys.copy_((_part1by2(ix) << 2) | (_part1by2(iy) << 1) | _part1by2(iz))
        return torch.argsort(self.morton_keys)


class MortonScratch:
    """Pre-allocated fixed GPU scratch buffers for 2-kernel native Morton state permutation."""

    def __init__(self, n_atoms: int, device: torch.device) -> None:
        n = int(n_atoms)
        dev = torch.device(device)
        self.x_tmp = torch.empty((n, 3), dtype=torch.float64, device=dev)
        self.v_tmp = torch.empty((n, 3), dtype=torch.float64, device=dev)
        self.f_tmp = torch.empty((n, 3), dtype=torch.float64, device=dev)
        self.atype_tmp = torch.empty((n,), dtype=torch.int32, device=dev)
        self.mass_tmp = torch.empty((n,), dtype=torch.float64, device=dev)
        self.inv_mass_tmp = torch.empty((n,), dtype=torch.float64, device=dev)
        self.sqrt_invm_tmp = torch.empty((n,), dtype=torch.float64, device=dev)
        self.perm_tmp = torch.empty((n,), dtype=torch.int64, device=dev)
        self.ke_tmp = torch.empty((n,), dtype=torch.float64, device=dev)


def reorder_state_inplace(
    order: torch.Tensor,
    *,
    x: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    atype_act: torch.Tensor,
    mass: torch.Tensor,
    inv_mass: torch.Tensor,
    perm_to_orig: torch.Tensor,
    sqrt_inv_mass: Optional[torch.Tensor] = None,
    ke_accum: Optional[torch.Tensor] = None,
    scratch: Optional[MortonScratch] = None,
    nblist: Optional[TriclinicNeighborList] = None,
) -> None:
    """Apply spatial permutation `order` IN-PLACE so GPU tensor addresses remain fixed for MUSAGraph."""
    if nblist is not None:
        nblist.typed_valid = False
    if scratch is not None and sqrt_inv_mass is not None and ke_accum is not None:
        native_lib = resolve_native_md(x.device)
        if native_lib is not None:
            native_reorder_state_9(
                native_lib, order,
                x, v, f, atype_act, mass, inv_mass, sqrt_inv_mass, perm_to_orig, ke_accum,
                scratch.x_tmp, scratch.v_tmp, scratch.f_tmp, scratch.atype_tmp,
                scratch.mass_tmp, scratch.inv_mass_tmp, scratch.sqrt_invm_tmp,
                scratch.perm_tmp, scratch.ke_tmp,
            )
            return
    x.copy_(x.index_select(0, order))
    v.copy_(v.index_select(0, order))
    f.copy_(f.index_select(0, order))
    atype_act.copy_(atype_act.index_select(0, order))
    mass.copy_(mass.index_select(0, order))
    inv_mass.copy_(inv_mass.index_select(0, order))
    perm_to_orig.copy_(perm_to_orig.index_select(0, order))
    if sqrt_inv_mass is not None:
        sqrt_inv_mass.copy_(sqrt_inv_mass.index_select(0, order))
    if ke_accum is not None:
        ke_accum.copy_(ke_accum.index_select(0, order))


def unpermute_to_orig_numpy(arr_gpu: torch.Tensor, perm_to_orig: torch.Tensor) -> np.ndarray:
    """Restore permuted GPU tensor [N, ...] back to original atom indices 0..N-1 as float64 numpy array."""
    arr_np = arr_gpu.detach().cpu().numpy().astype(np.float64, copy=False)
    perm_np = perm_to_orig.detach().cpu().numpy()
    out = np.empty_like(arr_np)
    out[perm_np] = arr_np
    return out

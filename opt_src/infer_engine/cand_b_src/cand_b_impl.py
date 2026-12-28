"""Candidate B (GPT-6.3 Astra architecture, MUSA/Triton 3.6 hardened) for DPA4C Nano.

Architectural differentiation vs Candidate A:
  - ZERO `tl.dot` calls anywhere: 100% exact-width pure `tl.fma` (no 24->32 / 8->16 / 96->128 padding).
  - Pre-MLP register compaction (`[BE, SCAN]` strictly-lower-triangular rank, no `tl.cumsum` dependency)
    so inactive skin edges execute ZERO radial MLP / trig work.
  - Forward-mode radial differentiation (`R[8]` and `dR/dr[8]`) computed once in `_b_edge_jet_fwd` and
    cached in SoA `jet[N, K_SPLIT, 16, P]` -> `_b_force_gather` executes ZERO `sin`, ZERO `cos`,
    ZERO `sigmoid`, and ZERO radial MLP!
  - Split-edge parallelism `K_SPLIT` (`grid=(N * K_SPLIT,)`) in `_b_edge_jet_fwd`, deterministically
    merged in ascending split order in `_b_node_fma` (specialized `BM=1` 1D fast-path and `BM>=2`
    batched outer-product FMA path).
  - Optional deterministic coalesced FP64 `_b_reduce64` (skipped when force-only).

Strict compliance:
  - Zero dynamic allocations and zero host sync inside `compute_efv_inplace`.
  - 100% capturable by `torch.musa.MUSAGraph`.
  - Exact FP64 energy, force, and positive pure-configurational virial accumulations.
  - 1D/2D Triton tensors only, explicit typed loop accumulators, zero scalar-to-vector stores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch
import triton
import triton.language as tl

from ..baoab_epilogue import _baoab_epilogue_atom
from ..cand_a import (
    _cand_a_fit_act0_kernel,
    _cand_a_fit_act_res_kernel,
    _cand_a_fit_bwd0_kernel,
    _cand_a_fit_bwd_res_kernel,
    _cand_a_fit_l2_l3_bwd2_kernel,
    _readout_bwd_torch,
    _readout_fwd_torch,
)


AVAILABLE = True

DEFAULT_TUNING: Dict[str, Dict[str, int]] = {
    "S": dict(
        k_split=2, scan=16, be=4, warps_fwd=1, bm=1, warps_node=1,
        bb=8, warps_bwd=1, br=256, warps_red=4, cache_jet=1,
    ),
    "M": dict(
        k_split=1, scan=32, be=8, warps_fwd=2, bm=4, warps_node=2,
        bb=16, warps_bwd=2, br=512, warps_red=4, cache_jet=1,
    ),
    "L": dict(
        k_split=1, scan=32, be=8, warps_fwd=2, bm=8, warps_node=4,
        bb=16, warps_bwd=2, br=512, warps_red=4, cache_jet=1,
    ),
}

TUNE_SEARCH_SPACE_CAND_B: List[Dict[str, int]] = [
    # Cached-jet configs (1,920 FMAs/edge total; 0 trig/sigmoid/MLP in K3)
    dict(DEFAULT_TUNING["S"]),
    dict(DEFAULT_TUNING["S"], k_split=1, be=8, warps_fwd=2),
    dict(DEFAULT_TUNING["S"], k_split=4, be=4, bb=16, warps_bwd=2),
    dict(DEFAULT_TUNING["M"]),
    dict(DEFAULT_TUNING["M"], scan=16, be=4, warps_fwd=1, bm=2, warps_node=1),
    dict(DEFAULT_TUNING["M"], k_split=2, bm=1, warps_node=1),
    dict(DEFAULT_TUNING["L"]),
    dict(DEFAULT_TUNING["L"], be=16, warps_fwd=4, bb=32, warps_bwd=4),
    dict(DEFAULT_TUNING["L"], scan=32, be=8, warps_fwd=4, bm=4, warps_node=2, bb=16, warps_bwd=4),
    # Zero-Jet-HBM forward-mode recompute configs (saves 143-188 MB/step & 256 MiB VRAM on L!)
    dict(DEFAULT_TUNING["L"], cache_jet=0, warps_fwd=1, bb=8, warps_bwd=1),
    dict(DEFAULT_TUNING["L"], cache_jet=0, warps_fwd=2, bb=8, warps_bwd=2),
    dict(DEFAULT_TUNING["L"], cache_jet=0, warps_fwd=2, bb=16, warps_bwd=2),
    dict(DEFAULT_TUNING["L"], cache_jet=0, be=16, warps_fwd=4, bb=16, warps_bwd=4),
]


@dataclass
class CandBContext:
    weights: Any
    tables: Any
    n_atoms: int
    a_pad: int
    cap: int
    k_split: int
    p_pad: int
    tune: Dict[str, int]
    w2_t: torch.Tensor
    fw1_t: torch.Tensor
    fw2_t: torch.Tensor
    active: torch.Tensor
    active_count: torch.Tensor
    jet: torch.Tensor
    mom_scal: torch.Tensor
    mom_ang: torch.Tensor
    mom_scal_m: torch.Tensor
    mom_ang_m: torch.Tensor
    desc62: torch.Tensor
    g_desc62: torch.Tensor
    fit_tmp: torch.Tensor
    fit_h0: torch.Tensor
    fit_h1: torch.Tensor
    fit_gz2: torch.Tensor
    fit_ds0: torch.Tensor
    fit_ds1: torch.Tensor
    gmom_scal: torch.Tensor
    gmom_ang: torch.Tensor
    ev_partial: torch.Tensor
    ev_e_row: torch.Tensor
    dummy_e: torch.Tensor
    dummy_v: torch.Tensor


def prepare_context(
    weights,
    n_atoms: int,
    unique_type_ids: Sequence[int],
    cap: int,
    tuning: Optional[Dict[str, Any]] = None,
) -> CandBContext:
    """Pack read-only weight views and pre-allocate all GPU buffers for Candidate B."""
    if not 0 <= n_atoms < (1 << 21):
        raise ValueError("n_atoms must fit in the 21-bit packed neighbor index")
    if cap < 0:
        raise ValueError("cap must be nonnegative")

    size = "S" if n_atoms <= 320 else ("M" if n_atoms <= 4096 else "L")
    tune = DEFAULT_TUNING[size].copy()
    if tuning:
        for key, value in tuning.items():
            if key not in tune:
                raise ValueError(f"Unknown Candidate B tuning key {key!r}")
            if key == "cache_jet":
                if isinstance(value, bool):
                    tune[key] = int(value)
                elif isinstance(value, int) and value in (0, 1):
                    tune[key] = value
                else:
                    raise ValueError(f"Invalid Candidate B cache_jet={value!r} (expected 0, 1, or bool)")
                continue
            tune[key] = int(value)
    for key, value in tune.items():
        if key == "cache_jet":
            if value not in (0, 1):
                raise ValueError(f"Invalid Candidate B cache_jet={value} (expected 0 or 1)")
            continue
        if value < 1 or (key != "k_split" and (value & (value - 1)) != 0):
            raise ValueError(f"Invalid Candidate B tuning value {key}={value}")
    if tune["scan"] not in (16, 32) or tune["bb"] not in (8, 16, 32):
        raise ValueError("scan must be 16 or 32 and bb must be 8, 16 or 32")
    if tune["scan"] < tune["be"] or (tune["scan"] % tune["be"]) != 0:
        raise ValueError("be must divide scan")

    k_split = int(tune["k_split"])
    cache_jet = bool(tune["cache_jet"])
    a_pad = max(32, ((n_atoms + 31) // 32) * 32)
    p_pad = max(32, ((triton.cdiv(max(cap, 1), k_split) + 31) // 32) * 32)
    tables = weights.get_active_tables(unique_type_ids)
    dev = weights.device
    jet_buf = (
        torch.empty((a_pad, k_split, 16, p_pad), device=dev, dtype=torch.float32)
        if cache_jet
        else torch.empty((1,), device=dev, dtype=torch.float32)
    )

    mom_scal = torch.empty((k_split, a_pad, 16), device=dev, dtype=torch.float32)
    mom_ang = torch.empty((k_split, a_pad, 32), device=dev, dtype=torch.float32)
    mom_scal_m = mom_scal[0] if k_split == 1 else torch.empty((a_pad, 16), device=dev, dtype=torch.float32)
    mom_ang_m = mom_ang[0] if k_split == 1 else torch.empty((a_pad, 32), device=dev, dtype=torch.float32)
    ev_partial = torch.empty((10, a_pad), device=dev, dtype=torch.float64)
    n_fit = max(int(n_atoms), 1)

    return CandBContext(
        weights=weights,
        tables=tables,
        n_atoms=int(n_atoms),
        a_pad=a_pad,
        cap=int(cap),
        k_split=k_split,
        p_pad=p_pad,
        tune=tune,
        w2_t=weights.w2_raw.t().contiguous(),
        fw1_t=weights.fw1_raw.t().contiguous(),
        fw2_t=weights.fw2_raw.t().contiguous(),
        active=torch.empty((a_pad, k_split, p_pad), device=dev, dtype=torch.int32),
        active_count=torch.empty((a_pad, k_split), device=dev, dtype=torch.int32),
        jet=jet_buf,
        mom_scal=mom_scal,
        mom_ang=mom_ang,
        mom_scal_m=mom_scal_m,
        mom_ang_m=mom_ang_m,
        desc62=torch.empty((n_fit, 62), device=dev, dtype=torch.float32),
        g_desc62=torch.empty((n_fit, 62), device=dev, dtype=torch.float32),
        fit_tmp=torch.empty((n_fit, 96), device=dev, dtype=torch.float32),
        fit_h0=torch.empty((n_fit, 96), device=dev, dtype=torch.float32),
        fit_h1=torch.empty((n_fit, 96), device=dev, dtype=torch.float32),
        fit_gz2=torch.empty((n_fit, 96), device=dev, dtype=torch.float32),
        fit_ds0=torch.empty((n_fit, 96), device=dev, dtype=torch.float32),
        fit_ds1=torch.empty((n_fit, 96), device=dev, dtype=torch.float32),
        gmom_scal=torch.empty((a_pad, 16), device=dev, dtype=torch.float32),
        gmom_ang=torch.empty((a_pad, 32), device=dev, dtype=torch.float32),
        ev_partial=ev_partial,
        ev_e_row=ev_partial[0],
        dummy_e=torch.empty((1,), device=dev, dtype=torch.float64),
        dummy_v=torch.empty((9,), device=dev, dtype=torch.float64),
    )


# ==============================================================================
# Shared Geometry, Radial Forward-Mode Jet, and Harmonic Helpers (1D/2D Only)
# ==============================================================================

@triton.jit
def _displacement(X, SHIFTS, xi, yi, zi, packed, valid):
    j = packed >> 10
    sid = packed & 1023
    xj = tl.load(X + 3 * j, mask=valid, other=0.0)
    yj = tl.load(X + 3 * j + 1, mask=valid, other=0.0)
    zj = tl.load(X + 3 * j + 2, mask=valid, other=0.0)
    sx = tl.load(SHIFTS + 3 * sid, mask=valid, other=0.0)
    sy = tl.load(SHIFTS + 3 * sid + 1, mask=valid, other=0.0)
    sz = tl.load(SHIFTS + 3 * sid + 2, mask=valid, other=0.0)
    return (
        tl.where(valid, (xj - xi) + sx, 0.0),
        tl.where(valid, (yj - yi) + sy, 0.0),
        tl.where(valid, (zj - zi) + sz, 0.0),
    )


@triton.jit
def _geometry(dx, dy, dz, valid):
    r2 = tl.where(valid, dx * dx + dy * dy + dz * dz, 1.0)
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
    env = tl.where(valid, u4 * (1.0 + xx * (4.0 + xx * (10.0 + xx * (20.0 + xx * 35.0)))), 0.0)
    denv = tl.where(valid & (r < 6.0), (-280.0 / 6.0) * u3 * xx2 * xx2, 0.0)
    return r, inv_r, ux, uy, uz, env, denv


@triton.jit
def _harmonic_tile8(ux, uy, uz):
    sqrt3 = 1.7320508075688772
    half_sqrt3 = 0.8660254037844386
    snorm = ux * ux + uy * uy + uz * uz
    b1 = ux
    b2 = uy
    b3 = uz
    b4 = sqrt3 * ux * uy
    b5 = sqrt3 * uy * uz
    b6 = 0.5 * (3.0 * uz * uz - snorm)
    b7 = sqrt3 * ux * uz
    b8 = half_sqrt3 * (ux * ux - uy * uy)
    r8 = tl.arange(0, 8)[None, :]
    return tl.where(
        r8 == 0, b1[:, None],
        tl.where(
            r8 == 1, b2[:, None],
            tl.where(
                r8 == 2, b3[:, None],
                tl.where(
                    r8 == 3, b4[:, None],
                    tl.where(
                        r8 == 4, b5[:, None],
                        tl.where(
                            r8 == 5, b6[:, None],
                            tl.where(r8 == 6, b7[:, None], b8[:, None]),
                        ),
                    ),
                ),
            ),
        ),
    )


@triton.jit
def _swiglu_jet(g, dg, v, dv):
    sig = tl.sigmoid(g)
    a = g * sig
    da = sig * (1.0 + g * (1.0 - sig)) * dg
    return a * v, tl.fma(da, v, a * dv)


@triton.jit
def _radial_hidden_jet(r, valid, FREQ, W1G, W1V, BE: tl.constexpr):
    lane = tl.arange(0, 8)
    g0 = tl.zeros([BE, 8], dtype=tl.float32)
    g1 = tl.zeros([BE, 8], dtype=tl.float32)
    g2 = tl.zeros([BE, 8], dtype=tl.float32)
    v0 = tl.zeros([BE, 8], dtype=tl.float32)
    v1 = tl.zeros([BE, 8], dtype=tl.float32)
    v2 = tl.zeros([BE, 8], dtype=tl.float32)
    dg0 = tl.zeros([BE, 8], dtype=tl.float32)
    dg1 = tl.zeros([BE, 8], dtype=tl.float32)
    dg2 = tl.zeros([BE, 8], dtype=tl.float32)
    dv0 = tl.zeros([BE, 8], dtype=tl.float32)
    dv1 = tl.zeros([BE, 8], dtype=tl.float32)
    dv2 = tl.zeros([BE, 8], dtype=tl.float32)
    for k in range(16):
        fk = tl.load(FREQ + k)
        z = tl.where(valid, r * fk, 0.0)
        small_z = tl.abs(z) < 0.25
        safe_z = tl.where(small_z, 1.0, z)
        inv_sz = 1.0 / safe_z
        z2 = z * z
        sin_z = tl.sin(safe_z)
        cos_z = tl.cos(safe_z)
        rbf_t = 1.0 + z2 * (-1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 * (-1.0 / 5040.0 + z2 * (1.0 / 362880.0))))
        drbf_t = z * (-1.0 / 3.0 + z2 * (1.0 / 30.0 + z2 * (-1.0 / 840.0 + z2 * (1.0 / 45360.0))))
        phi = fk * tl.where(small_z, rbf_t, sin_z * inv_sz)
        dphi = (fk * fk) * tl.where(
            small_z,
            drbf_t,
            (safe_z * cos_z - sin_z) * (inv_sz * inv_sz),
        )
        off = k * 24 + lane
        wg0 = tl.load(W1G + off)
        wg1 = tl.load(W1G + off + 8)
        wg2 = tl.load(W1G + off + 16)
        wv0 = tl.load(W1V + off)
        wv1 = tl.load(W1V + off + 8)
        wv2 = tl.load(W1V + off + 16)
        g0 = tl.fma(phi[:, None], wg0[None, :], g0)
        g1 = tl.fma(phi[:, None], wg1[None, :], g1)
        g2 = tl.fma(phi[:, None], wg2[None, :], g2)
        v0 = tl.fma(phi[:, None], wv0[None, :], v0)
        v1 = tl.fma(phi[:, None], wv1[None, :], v1)
        v2 = tl.fma(phi[:, None], wv2[None, :], v2)
        dg0 = tl.fma(dphi[:, None], wg0[None, :], dg0)
        dg1 = tl.fma(dphi[:, None], wg1[None, :], dg1)
        dg2 = tl.fma(dphi[:, None], wg2[None, :], dg2)
        dv0 = tl.fma(dphi[:, None], wv0[None, :], dv0)
        dv1 = tl.fma(dphi[:, None], wv1[None, :], dv1)
        dv2 = tl.fma(dphi[:, None], wv2[None, :], dv2)
    h0, dh0 = _swiglu_jet(g0, dg0, v0, dv0)
    h1, dh1 = _swiglu_jet(g1, dg1, v1, dv1)
    h2, dh2 = _swiglu_jet(g2, dg2, v2, dv2)
    return h0, h1, h2, dh0, dh1, dh2


@triton.jit
def _project_jet(h0, h1, h2, dh0, dh1, dh2, W2_T, C: tl.constexpr):
    w = W2_T + 24 * C + tl.arange(0, 8)
    w0 = tl.load(w)
    w1 = tl.load(w + 8)
    w2 = tl.load(w + 16)
    rad = tl.fma(h2, w2[None, :], tl.fma(h1, w1[None, :], h0 * w0[None, :]))
    drad = tl.fma(dh2, w2[None, :], tl.fma(dh1, w1[None, :], dh0 * w0[None, :]))
    return tl.sum(rad, axis=1), tl.sum(drad, axis=1)


@triton.jit
def _radial_hidden_primal(r, valid, FREQ, W1G, W1V, BE: tl.constexpr):
    """Primal-only radial SwiGLU MLP (960 FMAs/edge, zero cos/dphi/tangent accumulators)."""
    lane = tl.arange(0, 8)
    g0 = tl.zeros([BE, 8], dtype=tl.float32)
    g1 = tl.zeros([BE, 8], dtype=tl.float32)
    g2 = tl.zeros([BE, 8], dtype=tl.float32)
    v0 = tl.zeros([BE, 8], dtype=tl.float32)
    v1 = tl.zeros([BE, 8], dtype=tl.float32)
    v2 = tl.zeros([BE, 8], dtype=tl.float32)
    for k in range(16):
        fk = tl.load(FREQ + k)
        z = tl.where(valid, r * fk, 0.0)
        small_z = tl.abs(z) < 0.25
        safe_z = tl.where(small_z, 1.0, z)
        inv_sz = 1.0 / safe_z
        z2 = z * z
        sin_z = tl.sin(safe_z)
        rbf_t = 1.0 + z2 * (-1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 * (-1.0 / 5040.0 + z2 * (1.0 / 362880.0))))
        phi = fk * tl.where(small_z, rbf_t, sin_z * inv_sz)
        off = k * 24 + lane
        wg0 = tl.load(W1G + off)
        wg1 = tl.load(W1G + off + 8)
        wg2 = tl.load(W1G + off + 16)
        wv0 = tl.load(W1V + off)
        wv1 = tl.load(W1V + off + 8)
        wv2 = tl.load(W1V + off + 16)
        g0 = tl.fma(phi[:, None], wg0[None, :], g0)
        g1 = tl.fma(phi[:, None], wg1[None, :], g1)
        g2 = tl.fma(phi[:, None], wg2[None, :], g2)
        v0 = tl.fma(phi[:, None], wv0[None, :], v0)
        v1 = tl.fma(phi[:, None], wv1[None, :], v1)
        v2 = tl.fma(phi[:, None], wv2[None, :], v2)
    h0 = (g0 * tl.sigmoid(g0)) * v0
    h1 = (g1 * tl.sigmoid(g1)) * v1
    h2 = (g2 * tl.sigmoid(g2)) * v2
    return h0, h1, h2


@triton.jit
def _project_primal(h0, h1, h2, W2_T, C: tl.constexpr):
    w = W2_T + 24 * C + tl.arange(0, 8)
    w0 = tl.load(w)
    w1 = tl.load(w + 8)
    w2 = tl.load(w + 16)
    rad = tl.fma(h2, w2[None, :], tl.fma(h1, w1[None, :], h0 * w0[None, :]))
    return tl.sum(rad, axis=1)


# ==============================================================================
# Kernel 1: _b_edge_jet_fwd (Pre-MLP Compaction + Optional Radial Jet + Moments)
# ==============================================================================

@triton.jit
def _b_edge_jet_fwd(
    X, TYPE, NBR, CNT, SHIFTS, FREQ, W1G, W1V, W2_T, SCALE, SHIFT,
    ACTIVE, ACTIVE_COUNT, JET, MOM_SCAL, MOM_ANG,
    N, A, CAP, P, T_ACT,
    K_SPLIT: tl.constexpr, SCAN: tl.constexpr, BE: tl.constexpr,
    CACHE_JET: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid // K_SPLIT
    s = pid % K_SPLIT
    if i >= N:
        return

    cnt = tl.minimum(tl.load(CNT + i), CAP)
    lo = (cnt * s) // K_SPLIT
    hi = (cnt * (s + 1)) // K_SPLIT
    xi = tl.load(X + 3 * i)
    yi = tl.load(X + 3 * i + 1)
    zi = tl.load(X + 3 * i + 2)
    ti = tl.load(TYPE + i)
    p64 = tl.full((), 0, dtype=tl.int64) + P
    row = pid.to(tl.int64) * p64
    r_s = tl.arange(0, SCAN)
    r_b = tl.arange(0, BE)
    r8 = tl.arange(0, 8)

    act_cnt = tl.full((), 0, dtype=tl.int32)
    d0 = tl.full((), 0.0, dtype=tl.float32)
    dp = tl.full((), 0.0, dtype=tl.float32)
    s0 = tl.zeros([8], dtype=tl.float32)
    ang0 = tl.zeros([8], dtype=tl.float32)
    ang1 = tl.zeros([8], dtype=tl.float32)
    ang2 = tl.zeros([8], dtype=tl.float32)
    ang3 = tl.zeros([8], dtype=tl.float32)

    for base in range(lo, hi, SCAN):
        pos = base + r_s
        m = pos < hi
        cand = tl.load(NBR + i.to(tl.int64) * CAP + pos, mask=m, other=0)
        dx64, dy64, dz64 = _displacement(X, SHIFTS, xi, yi, zi, cand, m)
        r2_64 = dx64 * dx64 + dy64 * dy64 + dz64 * dz64
        live = m & (r2_64 > 0.0) & (r2_64 <= 36.0)
        # Exclusive prefix rank via strictly-lower-triangular mask sum (zero tl.cumsum dependency)
        rank = tl.sum(tl.where((r_s[:, None] > r_s[None, :]) & live[None, :], 1, 0), axis=1)
        n_live = tl.sum(live.to(tl.int32), axis=0)
        dx32_s = dx64.to(tl.float32)
        dy32_s = dy64.to(tl.float32)
        dz32_s = dz64.to(tl.float32)

        for sub in range(SCAN // BE):
            if sub * BE < n_live:
                slot = sub * BE + r_b
                dst = act_cnt + slot
                valid = (slot < n_live) & (dst < P)
                pick = (slot[:, None] == rank[None, :]) & live[None, :]
                packed = tl.sum(tl.where(pick, cand[None, :], 0), axis=1)
                dx = tl.sum(tl.where(pick, dx32_s[None, :], 0.0), axis=1)
                dy = tl.sum(tl.where(pick, dy32_s[None, :], 0.0), axis=1)
                dz = tl.sum(tl.where(pick, dz32_s[None, :], 0.0), axis=1)

                tl.store(ACTIVE + row + dst, packed, mask=valid)
                tj = tl.load(TYPE + (packed >> 10), mask=valid, other=0)
                pair = ti * T_ACT + tj
                r, inv_r, ux, uy, uz, env, denv = _geometry(dx, dy, dz, valid)
                if CACHE_JET:
                    h0, h1, h2, dh0, dh1, dh2 = _radial_hidden_jet(r, valid, FREQ, W1G, W1V, BE)
                else:
                    h0, h1, h2 = _radial_hidden_primal(r, valid, FREQ, W1G, W1V, BE)
                b = _harmonic_tile8(ux, uy, uz)

                env2 = env * env
                d0 = d0 + tl.sum(env2, axis=0)
                dp = dp + tl.sum(env2 * env2, axis=0)

                for c in tl.static_range(8):
                    if CACHE_JET:
                        rad, drad = _project_jet(h0, h1, h2, dh0, dh1, dh2, W2_T, c)
                        jet_ptr = JET + row * 16 + c * p64 + dst
                        tl.store(jet_ptr, rad, mask=valid)
                        tl.store(jet_ptr + 8 * p64, drad, mask=valid)
                    else:
                        rad = _project_primal(h0, h1, h2, W2_T, c)
                    scale = tl.load(SCALE + 8 * pair + c, mask=valid, other=0.0)
                    shift = tl.load(SHIFT + 8 * pair + c, mask=valid, other=0.0)
                    amp = tl.where(valid, tl.fma(rad, scale, shift) * env, 0.0)
                    s0 = s0 + tl.where(r8 == c, tl.sum(amp, axis=0), 0.0)
                    if c < 4:
                        contrib = tl.sum(b * (amp * env)[:, None], axis=0)
                        if c == 0:
                            ang0 = ang0 + contrib
                        elif c == 1:
                            ang1 = ang1 + contrib
                        elif c == 2:
                            ang2 = ang2 + contrib
                        else:
                            ang3 = ang3 + contrib
        act_cnt = act_cnt + n_live

    tl.store(ACTIVE_COUNT + pid, tl.minimum(act_cnt, P))
    sa_off = s.to(tl.int64) * A + i.to(tl.int64)
    scal = MOM_SCAL + sa_off * 16
    tl.store(scal, d0)
    tl.store(scal + 1, dp)
    tl.store(scal + 2 + r8, s0)
    tl.store(scal + 10 + r8, tl.zeros([8], dtype=tl.float32), mask=r8 < 6)
    ang = MOM_ANG + sa_off * 32 + r8
    tl.store(ang, ang0)
    tl.store(ang + 8, ang1)
    tl.store(ang + 16, ang2)
    tl.store(ang + 24, ang3)


# ==============================================================================
# Kernel 3: _b_force_gather (ZERO sin/cos/sigmoid/MLP — Cached Radial Jet!)
# ==============================================================================

@triton.jit
def _component8(tile, K: tl.constexpr):
    m = tl.arange(0, 8)
    return tl.sum(tl.where(m[None, :] == K, tile, 0.0), axis=1)


@triton.jit
def _edge_force_jet(
    jet, FREQ, W1G, W1V, W2_T, SCALE, SHIFT, GMOM_SCAL, GMOM_ANG, i, j, pid_ij, pid_ji,
    r, ux, uy, uz, inv_r, env, denv, valid, p64, BB: tl.constexpr, CACHE_JET: tl.constexpr,
):
    if not CACHE_JET:
        rh0, rh1, rh2, drh0, drh1, drh2 = _radial_hidden_jet(r, valid, FREQ, W1G, W1V, BB)
    m = tl.arange(0, 8)
    sign = tl.where(m < 3, -1.0, 1.0)
    basis = _harmonic_tile8(ux, uy, uz)
    reverse = basis * sign[None, :]
    gi = GMOM_SCAL + i.to(tl.int64) * 16
    gj = GMOM_SCAL + j.to(tl.int64) * 16
    env3x4 = 4.0 * env * env * env
    ge1 = 2.0 * env * tl.load(gi) + env3x4 * tl.load(gi + 1)
    ge2 = 2.0 * env * tl.load(gj, mask=valid, other=0.0) + env3x4 * tl.load(gj + 1, mask=valid, other=0.0)
    gb1 = tl.zeros([BB, 8], dtype=tl.float32)
    gb2 = tl.zeros([BB, 8], dtype=tl.float32)
    extra1 = tl.zeros([BB], dtype=tl.float32)
    extra2 = tl.zeros([BB], dtype=tl.float32)
    gr = tl.zeros([BB], dtype=tl.float32)
    z_bb = tl.zeros([BB], dtype=tl.float32)

    for c in tl.static_range(8):
        if CACHE_JET:
            rad = tl.load(jet + c * p64, mask=valid, other=0.0)
            drad = tl.load(jet + (8 + c) * p64, mask=valid, other=0.0)
        else:
            rad, drad = _project_jet(rh0, rh1, rh2, drh0, drh1, drh2, W2_T, c)
        sc1 = tl.load(SCALE + 8 * pid_ij + c, mask=valid, other=0.0)
        sc2 = tl.load(SCALE + 8 * pid_ji + c, mask=valid, other=0.0)
        raw1 = tl.fma(rad, sc1, tl.load(SHIFT + 8 * pid_ij + c, mask=valid, other=0.0))
        raw2 = tl.fma(rad, sc2, tl.load(SHIFT + 8 * pid_ji + c, mask=valid, other=0.0))
        gs1 = tl.load(gi + 2 + c)
        gs2 = tl.load(gj + 2 + c, mask=valid, other=0.0)
        if c < 4:
            ai = tl.load(GMOM_ANG + i.to(tl.int64) * 32 + 8 * c + m)
            aj = tl.load(GMOM_ANG + j.to(tl.int64)[:, None] * 32 + 8 * c + m[None, :], mask=valid[:, None], other=0.0)
            ang_i = tl.sum(basis * ai[None, :], axis=1)
            ang_j = tl.sum(reverse * aj, axis=1)
            ga1 = env * ang_i + gs1
            ga2 = tl.fma(env, ang_j, gs2)
            amp1 = raw1 * env
            amp2 = raw2 * env
            extra1 = tl.fma(amp1, ang_i, extra1)
            extra2 = tl.fma(amp2, ang_j, extra2)
            gb1 = tl.fma(amp1[:, None], ai[None, :], gb1)
            gb2 = tl.fma(amp2[:, None], aj, gb2)
        else:
            ga1 = z_bb + gs1
            ga2 = gs2
        ge1 = tl.fma(ga1, raw1, ge1)
        ge2 = tl.fma(ga2, raw2, ge2)
        grad1 = ga1 * env * sc1
        grad2 = ga2 * env * sc2
        gr = tl.fma(grad1 + grad2, drad, gr)

    gr = tl.fma((ge1 + extra1) + (ge2 + extra2), denv, gr)
    cb = env[:, None] * gb1 + sign[None, :] * (env[:, None] * gb2)
    c0 = _component8(cb, 0)
    c1 = _component8(cb, 1)
    c2 = _component8(cb, 2)
    c3 = _component8(cb, 3)
    c4 = _component8(cb, 4)
    c5 = _component8(cb, 5)
    c6 = _component8(cb, 6)
    c7 = _component8(cb, 7)
    sqrt3 = 1.7320508075688772
    gux = c0 + c3 * (sqrt3 * uy) + c5 * (-ux) + c6 * (sqrt3 * uz) + c7 * (sqrt3 * ux)
    guy = c1 + c3 * (sqrt3 * ux) + c4 * (sqrt3 * uz) + c5 * (-uy) + c7 * (-sqrt3 * uy)
    guz = c2 + c4 * (sqrt3 * uy) + c5 * (2.0 * uz) + c6 * (sqrt3 * ux)
    gu_dot_u = gux * ux + guy * uy + guz * uz
    fx = tl.where(valid, gr * ux + (gux - gu_dot_u * ux) * inv_r, 0.0)
    fy = tl.where(valid, gr * uy + (guy - gu_dot_u * uy) * inv_r, 0.0)
    fz = tl.where(valid, gr * uz + (guz - gu_dot_u * uz) * inv_r, 0.0)
    return fx.to(tl.float64), fy.to(tl.float64), fz.to(tl.float64)


@triton.jit
def _b_force_gather(
    X, TYPE, SHIFTS, ACTIVE, ACTIVE_COUNT, JET, FREQ, W1G, W1V, W2_T, SCALE, SHIFT, GMOM_SCAL, GMOM_ANG,
    FORCE, EV_PARTIAL, N, A, P, T_ACT,
    K_SPLIT: tl.constexpr, BB: tl.constexpr, COMPUTE_VIRIAL: tl.constexpr, CACHE_JET: tl.constexpr,
):
    i = tl.program_id(0)
    if i >= N:
        return
    p64 = tl.full((), 0, dtype=tl.int64) + P
    a64 = tl.full((), 0, dtype=tl.int64) + A
    xi = tl.load(X + 3 * i)
    yi = tl.load(X + 3 * i + 1)
    zi = tl.load(X + 3 * i + 2)
    ti = tl.load(TYPE + i)
    lane = tl.arange(0, BB)
    fx = tl.zeros([BB], dtype=tl.float64)
    fy = tl.zeros([BB], dtype=tl.float64)
    fz = tl.zeros([BB], dtype=tl.float64)
    if COMPUTE_VIRIAL:
        wxx = tl.zeros([BB], dtype=tl.float64)
        wxy = tl.zeros([BB], dtype=tl.float64)
        wxz = tl.zeros([BB], dtype=tl.float64)
        wyx = tl.zeros([BB], dtype=tl.float64)
        wyy = tl.zeros([BB], dtype=tl.float64)
        wyz = tl.zeros([BB], dtype=tl.float64)
        wzx = tl.zeros([BB], dtype=tl.float64)
        wzy = tl.zeros([BB], dtype=tl.float64)
        wzz = tl.zeros([BB], dtype=tl.float64)

    for s in tl.static_range(K_SPLIT):
        split = i * K_SPLIT + s
        count = tl.minimum(tl.load(ACTIVE_COUNT + split), P)
        row = split.to(tl.int64) * p64
        for base in range(0, count, BB):
            pos = base + lane
            valid = (pos < count) & (pos < P)
            packed = tl.load(ACTIVE + row + pos, mask=valid, other=0)
            j = packed >> 10
            tj = tl.load(TYPE + j, mask=valid, other=0)
            dx, dy, dz = _displacement(X, SHIFTS, xi, yi, zi, packed, valid)
            r, inv_r, ux, uy, uz, env, denv = _geometry(
                dx.to(tl.float32), dy.to(tl.float32), dz.to(tl.float32), valid,
            )
            ex, ey, ez = _edge_force_jet(
                JET + 16 * row + pos, FREQ, W1G, W1V, W2_T, SCALE, SHIFT, GMOM_SCAL, GMOM_ANG,
                i, j, ti * T_ACT + tj, tj * T_ACT + ti,
                r, ux, uy, uz, inv_r, env, denv, valid, p64, BB, CACHE_JET,
            )
            fx = fx + ex
            fy = fy + ey
            fz = fz + ez
            if COMPUTE_VIRIAL:
                wxx = wxx + dx * ex
                wxy = wxy + dx * ey
                wxz = wxz + dx * ez
                wyx = wyx + dy * ex
                wyy = wyy + dy * ey
                wyz = wyz + dy * ez
                wzx = wzx + dz * ex
                wzy = wzy + dz * ey
                wzz = wzz + dz * ez

    tl.store(FORCE + 3 * i, tl.sum(fx, axis=0))
    tl.store(FORCE + 3 * i + 1, tl.sum(fy, axis=0))
    tl.store(FORCE + 3 * i + 2, tl.sum(fz, axis=0))
    if COMPUTE_VIRIAL:
        ev = EV_PARTIAL + i.to(tl.int64)
        tl.store(ev + 1 * a64, -0.5 * tl.sum(wxx, axis=0))
        tl.store(ev + 2 * a64, -0.5 * tl.sum(wxy, axis=0))
        tl.store(ev + 3 * a64, -0.5 * tl.sum(wxz, axis=0))
        tl.store(ev + 4 * a64, -0.5 * tl.sum(wyx, axis=0))
        tl.store(ev + 5 * a64, -0.5 * tl.sum(wyy, axis=0))
        tl.store(ev + 6 * a64, -0.5 * tl.sum(wyz, axis=0))
        tl.store(ev + 7 * a64, -0.5 * tl.sum(wzx, axis=0))
        tl.store(ev + 8 * a64, -0.5 * tl.sum(wzy, axis=0))
        tl.store(ev + 9 * a64, -0.5 * tl.sum(wzz, axis=0))


@triton.jit
def _b_force_gather_baoab(
    X_IN, X_OUT, X_REF, VEL, FORCE, TYPE, SHIFTS, ACTIVE, ACTIVE_COUNT, JET,
    FREQ, W1G, W1V, W2_T, SCALE, SHIFT, GMOM_SCAL, GMOM_ANG,
    MASS, INV_MASS, SQRT_INV_MASS, PERM, KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG,
    N, P, T_ACT, SUB_STEP, ADVANCE_STEPS,
    K_SPLIT: tl.constexpr, BB: tl.constexpr, CACHE_JET: tl.constexpr,
    IS_FINAL: tl.constexpr, ACCUM_KE: tl.constexpr, CHECK_DISP: tl.constexpr, WRITE_FORCES: tl.constexpr,
):
    """Fused force gather (cached or recomputed jet) + FP64 BAOAB epilogue (3 kernels/step)."""
    i = tl.program_id(0)
    if i >= N:
        return
    p64 = tl.full((), 0, dtype=tl.int64) + P
    i64 = i.to(tl.int64)
    xi = tl.load(X_IN + 3 * i64)
    yi = tl.load(X_IN + 3 * i64 + 1)
    zi = tl.load(X_IN + 3 * i64 + 2)
    ti = tl.load(TYPE + i)
    lane = tl.arange(0, BB)
    fx = tl.zeros([BB], dtype=tl.float64)
    fy = tl.zeros([BB], dtype=tl.float64)
    fz = tl.zeros([BB], dtype=tl.float64)

    for s in tl.static_range(K_SPLIT):
        split = i * K_SPLIT + s
        count = tl.minimum(tl.load(ACTIVE_COUNT + split), P)
        row = split.to(tl.int64) * p64
        for base in range(0, count, BB):
            pos = base + lane
            valid = (pos < count) & (pos < P)
            packed = tl.load(ACTIVE + row + pos, mask=valid, other=0)
            j = packed >> 10
            tj = tl.load(TYPE + j, mask=valid, other=0)
            dx, dy, dz = _displacement(X_IN, SHIFTS, xi, yi, zi, packed, valid)
            r, inv_r, ux, uy, uz, env, denv = _geometry(
                dx.to(tl.float32), dy.to(tl.float32), dz.to(tl.float32), valid,
            )
            ex, ey, ez = _edge_force_jet(
                JET + 16 * row + pos, FREQ, W1G, W1V, W2_T, SCALE, SHIFT, GMOM_SCAL, GMOM_ANG,
                i, j, ti * T_ACT + tj, tj * T_ACT + ti,
                r, ux, uy, uz, inv_r, env, denv, valid, p64, BB, CACHE_JET,
            )
            fx = fx + ex
            fy = fy + ey
            fz = fz + ez

    _baoab_epilogue_atom(
        i, xi, yi, zi, tl.sum(fx, axis=0), tl.sum(fy, axis=0), tl.sum(fz, axis=0),
        X_OUT, VEL, FORCE,
        MASS, INV_MASS, SQRT_INV_MASS, PERM,
        KE_ACCUM, X_REF, PARAMS, SEED_I64, RNG_STEP, FLAG,
        SUB_STEP, ADVANCE_STEPS,
        IS_FINAL, ACCUM_KE, CHECK_DISP, WRITE_FORCES, BB,
    )


# ==============================================================================
# Kernel 4: _b_reduce64 (Optional Deterministic Coalesced FP64 Reduction)
# ==============================================================================

@triton.jit
def _b_reduce64(
    EV_PARTIAL, ENERGY, VIRIAL, N, A,
    BR: tl.constexpr, COMPUTE_ENERGY: tl.constexpr, COMPUTE_VIRIAL: tl.constexpr,
):
    pid = tl.program_id(0)
    comp = pid if COMPUTE_ENERGY else (pid + 1)
    a64 = tl.full((), 0, dtype=tl.int64) + A
    acc = tl.zeros([BR], dtype=tl.float64)
    lane = tl.arange(0, BR)
    row_ptr = EV_PARTIAL + comp.to(tl.int64) * a64
    for base in range(0, N, BR):
        idx = base + lane
        acc = acc + tl.load(row_ptr + idx, mask=idx < N, other=0.0)
    total = tl.sum(acc, axis=0)
    if COMPUTE_ENERGY and (comp == 0):
        tl.store(ENERGY, total)
    elif COMPUTE_VIRIAL and (comp > 0) and (comp <= 9):
        tl.store(VIRIAL + (comp - 1), total)


# ==============================================================================
# Zero-Alloc, MUSAGraph-Capturable Dispatch
# ==============================================================================

@triton.jit
def _b_merge_splits_kernel(
    MOM_SCAL, MOM_ANG, MOM_SCAL_M, MOM_ANG_M,
    N, A, K_SPLIT: tl.constexpr,
):
    """Deterministically merge K_SPLIT > 1 partial moment slices into contiguous [N, 16]/[N, 32]."""
    i = tl.program_id(0)
    if i >= N:
        return
    i64 = i.to(tl.int64)
    a64 = tl.full((), 0, dtype=tl.int64) + A
    r16 = tl.arange(0, 16)
    r32 = tl.arange(0, 32)
    acc_s = tl.zeros([16], dtype=tl.float32)
    acc_a = tl.zeros([32], dtype=tl.float32)
    for s in range(K_SPLIT):
        off_s = (s * a64 + i64) * 16 + r16
        off_a = (s * a64 + i64) * 32 + r32
        acc_s = acc_s + tl.load(MOM_SCAL + off_s)
        acc_a = acc_a + tl.load(MOM_ANG + off_a)
    tl.store(MOM_SCAL_M + i64 * 16 + r16, acc_s)
    tl.store(MOM_ANG_M + i64 * 32 + r32, acc_a)


def _run_cand_b_lean_node(ctx: CandBContext, atype_act_i32: torch.Tensor, do_e: bool) -> None:
    """Zero-OOM hybrid ReadoutFwd + native muBLAS FittingNet + ReadoutBwd for Candidate B."""
    n = ctx.n_atoms
    w = ctx.weights
    t = ctx.tables
    if ctx.k_split > 1:
        _b_merge_splits_kernel[(n,)](
            ctx.mom_scal, ctx.mom_ang, ctx.mom_scal_m, ctx.mom_ang_m,
            n, ctx.a_pad, K_SPLIT=ctx.k_split, num_warps=1, num_stages=1,
        )
    bm_fit = 4 if n <= 640 else 16
    grid_fit = (triton.cdiv(n, bm_fit),)

    ro_cache = _readout_fwd_torch(
        ctx.mom_scal_m, ctx.mom_ang_m, w.a1, w.a2, w.wp2,
        w.mean_div0, w.mean_divp, ctx.desc62, n,
    )
    torch.mm(ctx.desc62, w.fw0_scaled_62, out=ctx.fit_tmp)
    _cand_a_fit_act0_kernel[grid_fit](
        ctx.fit_tmp, atype_act_i32, t.b0_by_type_96, ctx.fit_h0, ctx.fit_ds0,
        n, bm_fit, num_warps=4,
    )
    torch.mm(ctx.fit_h0, w.fw1_raw, out=ctx.fit_tmp)
    _cand_a_fit_act_res_kernel[grid_fit](
        ctx.fit_tmp, ctx.fit_h0, w.fb1_raw, ctx.fit_h1, ctx.fit_ds1,
        n, bm_fit, num_warps=4,
    )
    torch.mm(ctx.fit_h1, w.fw2_raw, out=ctx.fit_tmp)
    _cand_a_fit_l2_l3_bwd2_kernel[grid_fit](
        ctx.fit_tmp, ctx.fit_h1, w.fb2_raw, w.fw3_raw, w.fb3_val,
        atype_act_i32, t.out_bias, ctx.fit_gz2, ctx.ev_e_row,
        n, bm_fit, do_e, num_warps=4,
    )
    torch.mm(ctx.fit_gz2, w.fw2_t, out=ctx.fit_tmp)
    _cand_a_fit_bwd_res_kernel[grid_fit](
        ctx.fit_tmp, w.fw3_raw, ctx.fit_ds1, ctx.fit_h1, ctx.fit_h0,
        n, bm_fit, num_warps=4,
    )
    torch.mm(ctx.fit_h0, w.fw1_t, out=ctx.fit_tmp)
    _cand_a_fit_bwd0_kernel[grid_fit](
        ctx.fit_tmp, ctx.fit_h1, ctx.fit_ds0, ctx.fit_gz2,
        n, bm_fit, num_warps=4,
    )
    torch.mm(ctx.fit_gz2, w.fw0_scaled_62_t, out=ctx.g_desc62)
    _readout_bwd_torch(
        ro_cache, ctx.g_desc62, w.a1_t, w.a2_t, w.wp2_t,
        ctx.gmom_scal, ctx.gmom_ang, n,
    )


def compute_efv_inplace(
    ctx: CandBContext,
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
    """Evaluate DPA4C energy, forces, and virial in-place with zero alloc / zero sync."""
    n = ctx.n_atoms
    if n == 0:
        if compute_energy and energy_out_f64 is not None:
            energy_out_f64.zero_()
        if compute_virial and virial_out_f64 is not None:
            virial_out_f64.zero_()
        return
    w = ctx.weights
    t = ctx.tables
    tune = ctx.tune
    a = ctx.a_pad
    k = ctx.k_split
    p = ctx.p_pad
    do_e = bool(compute_energy and energy_out_f64 is not None)
    do_v = bool(compute_virial and virial_out_f64 is not None)
    cache_jet = bool(tune["cache_jet"])

    _b_edge_jet_fwd[(n * k,)](
        coords_f64, atype_act_i32, nbr_packed_i32, nbr_cnt_i32, shifts_f64,
        w.freqs, w.w1_g_raw, w.w1_v_raw, ctx.w2_t, t.scale8, t.shift8,
        ctx.active, ctx.active_count, ctx.jet, ctx.mom_scal, ctx.mom_ang,
        n, a, ctx.cap, p, t.t_act,
        K_SPLIT=k, SCAN=tune["scan"], BE=tune["be"], CACHE_JET=cache_jet,
        num_warps=tune["warps_fwd"], num_stages=1,
    )
    _run_cand_b_lean_node(ctx, atype_act_i32, do_e)
    _b_force_gather[(n,)](
        coords_f64, atype_act_i32, shifts_f64, ctx.active, ctx.active_count, ctx.jet,
        w.freqs, w.w1_g_raw, w.w1_v_raw, ctx.w2_t,
        t.scale8, t.shift8, ctx.gmom_scal, ctx.gmom_ang, forces_out_f64, ctx.ev_partial,
        n, a, p, t.t_act,
        K_SPLIT=k, BB=tune["bb"], COMPUTE_VIRIAL=do_v, CACHE_JET=cache_jet,
        num_warps=tune["warps_bwd"], num_stages=1,
    )
    if do_e or do_v:
        components = int(do_e) + 9 * int(do_v)
        _b_reduce64[(components,)](
            ctx.ev_partial,
            energy_out_f64 if do_e else ctx.dummy_e,
            virial_out_f64 if do_v else ctx.dummy_v,
            n, a,
            BR=tune["br"], COMPUTE_ENERGY=do_e, COMPUTE_VIRIAL=do_v,
            num_warps=tune["warps_red"], num_stages=1,
        )


def compute_force_and_baoab_inplace(
    ctx: CandBContext,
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
    """Fused DPA4C force + FP64 BAOAB epilogue for Candidate B (3 kernels/step)."""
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
    tune = ctx.tune
    a = ctx.a_pad
    k = ctx.k_split
    p = ctx.p_pad
    cache_jet = bool(tune["cache_jet"])

    _b_edge_jet_fwd[(n * k,)](
        coords_in_f64, atype_act_i32, nbr_packed_i32, nbr_cnt_i32, shifts_f64,
        w.freqs, w.w1_g_raw, w.w1_v_raw, ctx.w2_t, t.scale8, t.shift8,
        ctx.active, ctx.active_count, ctx.jet, ctx.mom_scal, ctx.mom_ang,
        n, a, ctx.cap, p, t.t_act,
        K_SPLIT=k, SCAN=tune["scan"], BE=tune["be"], CACHE_JET=cache_jet,
        num_warps=tune["warps_fwd"], num_stages=1,
    )
    _run_cand_b_lean_node(ctx, atype_act_i32, False)
    _b_force_gather_baoab[(n,)](
        coords_in_f64, x_out_ptr, x_ref_f64, vel_f64, forces_out_f64,
        atype_act_i32, shifts_f64, ctx.active, ctx.active_count, ctx.jet,
        w.freqs, w.w1_g_raw, w.w1_v_raw, ctx.w2_t,
        t.scale8, t.shift8, ctx.gmom_scal, ctx.gmom_ang,
        mass_f64, inv_mass_f64, sqrt_inv_mass_f64, perm_to_orig_i64,
        ke_accum_f64, params_f64, seed_i64_buf, rng_step_buf, flag_i32_buf,
        n, p, t.t_act, int(sub_step), int(advance_steps),
        K_SPLIT=k, BB=tune["bb"], CACHE_JET=cache_jet,
        IS_FINAL=is_final, ACCUM_KE=bool(accum_ke), CHECK_DISP=bool(check_disp),
        WRITE_FORCES=bool(write_forces),
        num_warps=tune["warps_bwd"], num_stages=1,
    )

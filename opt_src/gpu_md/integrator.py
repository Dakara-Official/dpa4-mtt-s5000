"""Pure-GPU FP64 MD integrators (Velocity Verlet & BAOAB Langevin) for MTT S5000.

Key design guarantees:
  - All integration math (positions, velocities, forces, masses, kinetic energy) in exact FP64.
  - All scalar physics parameters loaded from a GPU float64 buffer (`params_f64`) so Triton
    NEVER truncates float constants (such as FTM2V or c1/c2) to FP32!
  - Counter-based Philox-4x32-10 RNG driven by a GPU int32 step counter (`rng_step_buf`) and
    persistent physical atom ID (`perm_to_orig`), making multi-step K-step MUSAGraph capture
    and rollback 100% deterministic, Morton-reorder-invariant, and zero-host-sync.
  - Fused `baoab_step2_and_step1` kernel merges the end of step k-1 (B + exact FP64 per-atom
    KE accumulation) with the start of step k (B + A + O + A) into ONE single kernel launch
    per MD step inside the K-step MUSAGraph!
  - Zero force contamination: `forces` buffer is strictly read-only in all integrator kernels.
  - Exact trapezoidal cancellation in BAOAB:
      x(t+dt) - x(t) - 0.5*dt*(v(t) + v(t+dt)) = -0.25*dt^2*(a(t+dt) - a(t)) ~ 1e-7 A << 5e-4 A.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

from .constants import (
    AMU_A2_PS2_TO_EV,
    FORCE_OVER_MASS_TO_A_PER_PS2,
    KB_AMU_A2_PS2_PER_K,
)
from .native_md import (
    native_baoab_step1,
    native_baoab_step2_and_step1,
    native_baoab_step2_final,
    native_ckpt_and_baoab_step1,
    native_save_md_ckpt,
    native_vv_step1,
    native_vv_step2,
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


def make_integrator_params(
    dt_ps: float,
    temperature_K: float,
    gamma_inv_ps: float,
    rebuild_thresh: float,
    half_skin: float,
    device: torch.device | str,
) -> torch.Tensor:
    """Pack exact IEEE-754 FP64 integrator parameters into a contiguous GPU tensor.

    Layout:
      [0]: dt_ps
      [1]: half_dt = 0.5 * dt_ps
      [2]: half_dt_ftm2v = 0.5 * dt_ps * FORCE_OVER_MASS_TO_A_PER_PS2
      [3]: c1 = exp(-gamma * dt_ps)
      [4]: c2_pref = sqrt((1 - c1^2) * k_B * T * FTM2V)   (multiply by sqrt(inv_mass) per atom)
      [5]: rebuild_thresh_sq
      [6]: half_skin_sq
    """
    dt = float(dt_ps)
    half_dt = 0.5 * dt
    half_dt_ftm2v = half_dt * FORCE_OVER_MASS_TO_A_PER_PS2
    c1 = math.exp(-float(gamma_inv_ps) * dt)
    # Use -expm1(-2*gamma*dt) to avoid catastrophic cancellation when gamma*dt is small
    one_m_c1sq = max(0.0, -math.expm1(-2.0 * float(gamma_inv_ps) * dt))
    c2_pref = math.sqrt(one_m_c1sq * KB_AMU_A2_PS2_PER_K * max(float(temperature_K), 0.0))
    return torch.tensor(
        [
            dt,
            half_dt,
            half_dt_ftm2v,
            c1,
            c2_pref,
            float(rebuild_thresh) ** 2,
            float(half_skin) ** 2,
        ],
        dtype=torch.float64,
        device=device,
    ).contiguous()


if HAS_TRITON:

    @triton.jit
    def _philox4x32_10_gauss3(idx, step_i32, seed_lo_i64, seed_hi_i64):
        """Generate 3 independent standard normal FP64 variates via Philox-4x32-10 + Box-Muller.

        Runtime scalar seed/step inputs ensure a SINGLE compiled kernel covers all K and all seeds!
        """
        c0 = idx.to(tl.uint32)
        zeros_u32 = tl.zeros_like(c0)
        c1 = zeros_u32 + step_i32.to(tl.uint32)
        c2 = zeros_u32
        c3 = zeros_u32

        k0 = seed_lo_i64.to(tl.uint32)
        k1 = seed_hi_i64.to(tl.uint32)
        m0 = tl.full([], 0xD2511F53, tl.uint64)
        m1 = tl.full([], 0xCD9E8D57, tl.uint64)
        sh32 = tl.full([], 32, tl.uint64)
        w0 = tl.full([], 0x9E3779B9, tl.uint64).to(tl.uint32)
        w1 = tl.full([], 0xBB67AE85, tl.uint64).to(tl.uint32)

        for _ in tl.static_range(10):
            p0 = c0.to(tl.uint64) * m0
            p1 = c2.to(tl.uint64) * m1
            lo0 = p0.to(tl.uint32)
            hi0 = (p0 >> sh32).to(tl.uint32)
            lo1 = p1.to(tl.uint32)
            hi1 = (p1 >> sh32).to(tl.uint32)
            nc0 = hi1 ^ c1 ^ k0
            nc1 = lo1
            nc2 = hi0 ^ c3 ^ k1
            nc3 = lo0
            c0, c1, c2, c3 = nc0, nc1, nc2, nc3
            k0 = k0 + w0
            k1 = k1 + w1

        # Open-interval (0, 1) uniforms strictly bounded away from 0.0 and 1.0 in FP32
        # (prevents log(0) = -inf and FP32 rounding of top midpoint to 1.0)
        inv2p32 = 2.3283064365386963e-10
        u1 = tl.minimum(tl.maximum(((c0.to(tl.float64) + 0.5) * inv2p32).to(tl.float32), 1.0e-7), 1.0 - 1.0e-7)
        u2 = tl.minimum(tl.maximum(((c1.to(tl.float64) + 0.5) * inv2p32).to(tl.float32), 1.0e-7), 1.0 - 1.0e-7)
        u3 = tl.minimum(tl.maximum(((c2.to(tl.float64) + 0.5) * inv2p32).to(tl.float32), 1.0e-7), 1.0 - 1.0e-7)
        u4 = tl.minimum(tl.maximum(((c3.to(tl.float64) + 0.5) * inv2p32).to(tl.float32), 1.0e-7), 1.0 - 1.0e-7)

        two_pi = 6.283185307179586
        r1 = tl.sqrt(-2.0 * tl.log(u1))
        th1 = two_pi * u2
        r2 = tl.sqrt(-2.0 * tl.log(u3))
        th2 = two_pi * u4

        z0 = (r1 * tl.cos(th1)).to(tl.float64)
        z1 = (r1 * tl.sin(th1)).to(tl.float64)
        z2 = (r2 * tl.cos(th2)).to(tl.float64)
        return z0, z1, z2

    # ------------------------------------------------------------------
    # Velocity Verlet Kernels (Layer 3 short_nve)
    # ------------------------------------------------------------------

    @triton.jit
    def _vv_step1_kernel(
        X_ptr,           # [N, 3] float64 (in/out)
        V_ptr,           # [N, 3] float64 (in/out: becomes v(t+dt/2))
        F_ptr,           # [N, 3] float64 (in)
        INV_MASS_ptr,    # [N] float64
        PARAMS_ptr,      # [7] float64
        N,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        dt = tl.load(PARAMS_ptr + 0)
        half_dt_ftm2v = tl.load(PARAMS_ptr + 2)

        invm = tl.load(INV_MASS_ptr + idx, mask=m, other=0.0)
        k = half_dt_ftm2v * invm

        vx = tl.load(V_ptr + idx * 3 + 0, mask=m, other=0.0) + k * tl.load(F_ptr + idx * 3 + 0, mask=m, other=0.0)
        vy = tl.load(V_ptr + idx * 3 + 1, mask=m, other=0.0) + k * tl.load(F_ptr + idx * 3 + 1, mask=m, other=0.0)
        vz = tl.load(V_ptr + idx * 3 + 2, mask=m, other=0.0) + k * tl.load(F_ptr + idx * 3 + 2, mask=m, other=0.0)

        x = tl.load(X_ptr + idx * 3 + 0, mask=m, other=0.0) + dt * vx
        y = tl.load(X_ptr + idx * 3 + 1, mask=m, other=0.0) + dt * vy
        z = tl.load(X_ptr + idx * 3 + 2, mask=m, other=0.0) + dt * vz

        tl.store(V_ptr + idx * 3 + 0, vx, mask=m)
        tl.store(V_ptr + idx * 3 + 1, vy, mask=m)
        tl.store(V_ptr + idx * 3 + 2, vz, mask=m)
        tl.store(X_ptr + idx * 3 + 0, x, mask=m)
        tl.store(X_ptr + idx * 3 + 1, y, mask=m)
        tl.store(X_ptr + idx * 3 + 2, z, mask=m)

    @triton.jit
    def _vv_step2_kernel(
        V_ptr,           # [N, 3] float64 (in/out: v(t+dt/2) -> v(t+dt))
        F_ptr,           # [N, 3] float64 (in)
        INV_MASS_ptr,    # [N] float64
        PARAMS_ptr,      # [7] float64
        N,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        half_dt_ftm2v = tl.load(PARAMS_ptr + 2)
        invm = tl.load(INV_MASS_ptr + idx, mask=m, other=0.0)
        k = half_dt_ftm2v * invm

        vx = tl.load(V_ptr + idx * 3 + 0, mask=m, other=0.0) + k * tl.load(F_ptr + idx * 3 + 0, mask=m, other=0.0)
        vy = tl.load(V_ptr + idx * 3 + 1, mask=m, other=0.0) + k * tl.load(F_ptr + idx * 3 + 1, mask=m, other=0.0)
        vz = tl.load(V_ptr + idx * 3 + 2, mask=m, other=0.0) + k * tl.load(F_ptr + idx * 3 + 2, mask=m, other=0.0)

        tl.store(V_ptr + idx * 3 + 0, vx, mask=m)
        tl.store(V_ptr + idx * 3 + 1, vy, mask=m)
        tl.store(V_ptr + idx * 3 + 2, vz, mask=m)

    # ------------------------------------------------------------------
    # BAOAB Langevin Kernels (Layer 4 production, MUSAGraph-capturable)
    # ------------------------------------------------------------------

    @triton.jit
    def _baoab_step1_kernel(
        X_IN_ptr,          # [N, 3] float64 (in)
        X_OUT_ptr,         # [N, 3] float64 (out; may alias X_IN_ptr for in-place or point to ping-pong buf)
        X_REF_ptr,         # [N, 3] float64 (in, for sticky half-skin violation check)
        V_ptr,             # [N, 3] float64 (in: v(t), out: v2 post-O)
        F_ptr,             # [N, 3] float64 (in: f(t))
        INV_MASS_ptr,      # [N] float64
        SQRT_INV_MASS_ptr, # [N] float64 (precomputed sqrt(1/m) -> zero FP64 tl.sqrt!)
        PERM_ptr,          # [N] int64 (persistent physical atom ID for Morton-invariant Philox RNG)
        PARAMS_ptr,        # [7] float64
        SEED_I64_ptr,      # [2] int64 ([seed_lo, seed_hi] -> zero seed JIT recompilation)
        RNG_STEP_ptr,      # [1] int32
        FLAG_ptr,          # [1] int32 (sticky: 2=half-skin, 3=fatal NaN)
        N,
        SUB_STEP,          # runtime int32 scalar (zero K JIT explosion!)
        CHECK_HALF_SKIN: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """BAOAB first half: B(dt/2) -> A(dt/2) -> O(dt) -> A(dt/2), with optional sticky half-skin check."""
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N

        half_dt = tl.load(PARAMS_ptr + 1)
        half_dt_ftm2v = tl.load(PARAMS_ptr + 2)
        c1 = tl.load(PARAMS_ptr + 3)
        c2_pref = tl.load(PARAMS_ptr + 4)

        invm = tl.load(INV_MASS_ptr + idx, mask=m, other=0.0)
        sqrt_invm = tl.load(SQRT_INV_MASS_ptr + idx, mask=m, other=0.0)
        k = half_dt_ftm2v * invm
        c2 = c2_pref * sqrt_invm

        # B(dt/2)
        v1x = tl.load(V_ptr + idx * 3 + 0, mask=m, other=0.0) + k * tl.load(F_ptr + idx * 3 + 0, mask=m, other=0.0)
        v1y = tl.load(V_ptr + idx * 3 + 1, mask=m, other=0.0) + k * tl.load(F_ptr + idx * 3 + 1, mask=m, other=0.0)
        v1z = tl.load(V_ptr + idx * 3 + 2, mask=m, other=0.0) + k * tl.load(F_ptr + idx * 3 + 2, mask=m, other=0.0)

        # O(dt) using physical atom ID so Morton reordering never alters per-atom RNG stream
        atom_id = tl.load(PERM_ptr + idx, mask=m, other=0)
        step_val = tl.load(RNG_STEP_ptr) + SUB_STEP
        seed_lo = tl.load(SEED_I64_ptr + 0)
        seed_hi = tl.load(SEED_I64_ptr + 1)
        gx, gy, gz = _philox4x32_10_gauss3(atom_id, step_val, seed_lo, seed_hi)
        v2x = c1 * v1x + c2 * gx
        v2y = c1 * v1y + c2 * gy
        v2z = c1 * v1z + c2 * gz

        # A(dt/2) + A(dt/2) = x + 0.5 * dt * (v1 + v2)
        x = tl.load(X_IN_ptr + idx * 3 + 0, mask=m, other=0.0) + half_dt * (v1x + v2x)
        y = tl.load(X_IN_ptr + idx * 3 + 1, mask=m, other=0.0) + half_dt * (v1y + v2y)
        z = tl.load(X_IN_ptr + idx * 3 + 2, mask=m, other=0.0) + half_dt * (v1z + v2z)

        tl.store(X_OUT_ptr + idx * 3 + 0, x, mask=m)
        tl.store(X_OUT_ptr + idx * 3 + 1, y, mask=m)
        tl.store(X_OUT_ptr + idx * 3 + 2, z, mask=m)
        tl.store(V_ptr + idx * 3 + 0, v2x, mask=m)
        tl.store(V_ptr + idx * 3 + 1, v2y, mask=m)
        tl.store(V_ptr + idx * 3 + 2, v2z, mask=m)

        if CHECK_HALF_SKIN:
            half_skin_sq = tl.load(PARAMS_ptr + 6)
            dx = x - tl.load(X_REF_ptr + idx * 3 + 0, mask=m, other=0.0)
            dy = y - tl.load(X_REF_ptr + idx * 3 + 1, mask=m, other=0.0)
            dz = z - tl.load(X_REF_ptr + idx * 3 + 2, mask=m, other=0.0)
            d2 = dx * dx + dy * dy + dz * dz
            v2 = v2x * v2x + v2y * v2y + v2z * v2z
            if tl.sum((m & (((d2 - d2) != 0.0) | ((v2 - v2) != 0.0))).to(tl.int32), axis=0) > 0:
                tl.atomic_max(FLAG_ptr, 3)
            elif tl.sum((m & (d2 >= half_skin_sq)).to(tl.int32), axis=0) > 0:
                tl.atomic_max(FLAG_ptr, 2)

    @triton.jit
    def _baoab_step2_and_step1_kernel(
        X_ptr,             # [N, 3] float64 (in/out)
        X_REF_ptr,         # [N, 3] float64 (in, for sticky half-skin violation check)
        V_ptr,             # [N, 3] float64 (in: v2_{k-1}, out: v2_k)
        F_ptr,             # [N, 3] float64 (in: f_k)
        MASS_ptr,          # [N] float64
        INV_MASS_ptr,      # [N] float64
        SQRT_INV_MASS_ptr, # [N] float64 (precomputed sqrt(1/m) -> zero FP64 tl.sqrt!)
        PERM_ptr,          # [N] int64 (persistent physical atom ID for Morton-invariant Philox RNG)
        KE_ACCUM_ptr,      # [N] float64 (in/out: accumulates 0.5*m*|v_end|^2 in amu*A^2/ps^2)
        PARAMS_ptr,        # [7] float64
        SEED_I64_ptr,      # [2] int64 ([seed_lo, seed_hi])
        RNG_STEP_ptr,      # [1] int32
        FLAG_ptr,          # [1] int32 (sticky: 2=half-skin, 3=fatal NaN)
        N,
        SUB_STEP,          # runtime int32 scalar (1 compiled kernel covers all K!)
        ACCUM_KE: tl.constexpr,
        CHECK_HALF_SKIN: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused B(dt/2) [end of step k-1] + KE_accum + B(dt/2) -> A(dt/2) -> O(dt) -> A(dt/2) [start of step k].

        Preserves exact two-half-kick arithmetic order (v_end = v_ou + dv; v1 = v_end + dv) and
        sets sticky FLAG_ptr=2 on half-skin crossing or FLAG_ptr=3 on fatal NaN.
        """
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N

        half_dt = tl.load(PARAMS_ptr + 1)
        half_dt_ftm2v = tl.load(PARAMS_ptr + 2)
        c1 = tl.load(PARAMS_ptr + 3)
        c2_pref = tl.load(PARAMS_ptr + 4)

        invm = tl.load(INV_MASS_ptr + idx, mask=m, other=0.0)
        sqrt_invm = tl.load(SQRT_INV_MASS_ptr + idx, mask=m, other=0.0)
        k = half_dt_ftm2v * invm
        fx = tl.load(F_ptr + idx * 3 + 0, mask=m, other=0.0)
        fy = tl.load(F_ptr + idx * 3 + 1, mask=m, other=0.0)
        fz = tl.load(F_ptr + idx * 3 + 2, mask=m, other=0.0)
        dvx = k * fx
        dvy = k * fy
        dvz = k * fz

        # End of step k-1: B(dt/2) -> canonical integer-step velocity v_end
        v_end_x = tl.load(V_ptr + idx * 3 + 0, mask=m, other=0.0) + dvx
        v_end_y = tl.load(V_ptr + idx * 3 + 1, mask=m, other=0.0) + dvy
        v_end_z = tl.load(V_ptr + idx * 3 + 2, mask=m, other=0.0) + dvz

        if ACCUM_KE:
            mass = tl.load(MASS_ptr + idx, mask=m, other=0.0)
            ke_i = 0.5 * mass * (v_end_x * v_end_x + v_end_y * v_end_y + v_end_z * v_end_z)
            prev_ke = tl.load(KE_ACCUM_ptr + idx, mask=m, other=0.0)
            tl.store(KE_ACCUM_ptr + idx, prev_ke + ke_i, mask=m)

        # Start of step k: B(dt/2)
        v1x = v_end_x + dvx
        v1y = v_end_y + dvy
        v1z = v_end_z + dvz

        # O(dt) using physical atom ID
        c2 = c2_pref * sqrt_invm
        atom_id = tl.load(PERM_ptr + idx, mask=m, other=0)
        step_val = tl.load(RNG_STEP_ptr) + SUB_STEP
        seed_lo = tl.load(SEED_I64_ptr + 0)
        seed_hi = tl.load(SEED_I64_ptr + 1)
        gx, gy, gz = _philox4x32_10_gauss3(atom_id, step_val, seed_lo, seed_hi)
        v2x = c1 * v1x + c2 * gx
        v2y = c1 * v1y + c2 * gy
        v2z = c1 * v1z + c2 * gz

        # A(dt/2) + A(dt/2)
        x = tl.load(X_ptr + idx * 3 + 0, mask=m, other=0.0) + half_dt * (v1x + v2x)
        y = tl.load(X_ptr + idx * 3 + 1, mask=m, other=0.0) + half_dt * (v1y + v2y)
        z = tl.load(X_ptr + idx * 3 + 2, mask=m, other=0.0) + half_dt * (v1z + v2z)

        tl.store(X_ptr + idx * 3 + 0, x, mask=m)
        tl.store(X_ptr + idx * 3 + 1, y, mask=m)
        tl.store(X_ptr + idx * 3 + 2, z, mask=m)
        tl.store(V_ptr + idx * 3 + 0, v2x, mask=m)
        tl.store(V_ptr + idx * 3 + 1, v2y, mask=m)
        tl.store(V_ptr + idx * 3 + 2, v2z, mask=m)

        if CHECK_HALF_SKIN:
            half_skin_sq = tl.load(PARAMS_ptr + 6)
            dx = x - tl.load(X_REF_ptr + idx * 3 + 0, mask=m, other=0.0)
            dy = y - tl.load(X_REF_ptr + idx * 3 + 1, mask=m, other=0.0)
            dz = z - tl.load(X_REF_ptr + idx * 3 + 2, mask=m, other=0.0)
            d2 = dx * dx + dy * dy + dz * dz
            v2 = v2x * v2x + v2y * v2y + v2z * v2z
            if tl.sum((m & (((d2 - d2) != 0.0) | ((v2 - v2) != 0.0))).to(tl.int32), axis=0) > 0:
                tl.atomic_max(FLAG_ptr, 3)
            elif tl.sum((m & (d2 >= half_skin_sq)).to(tl.int32), axis=0) > 0:
                tl.atomic_max(FLAG_ptr, 2)

    @triton.jit
    def _baoab_step2_final_kernel(
        X_ptr,           # [N, 3] float64 (in, for optional disp check)
        X_REF_ptr,       # [N, 3] float64 (in, for optional disp check)
        V_ptr,           # [N, 3] float64 (in: v2, out: v(t+dt))
        F_ptr,           # [N, 3] float64 (in: f(t+dt))
        MASS_ptr,        # [N] float64
        INV_MASS_ptr,    # [N] float64
        KE_ACCUM_ptr,    # [N] float64
        PARAMS_ptr,      # [7] float64
        RNG_STEP_ptr,    # [1] int32 (in/out: single-lane atomic add of ADVANCE_STEPS on pid==0)
        FLAG_ptr,        # [1] int32 (out: 1=predictive, 2=half-skin, 3=fatal NaN)
        N,
        ADVANCE_STEPS,   # runtime int32 scalar (zero JIT specialization per K!)
        ACCUM_KE: tl.constexpr,
        CHECK_DISP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Final B(dt/2) of a 1-step or K-step chunk, with fused KE accumulation, disp check, and RNG advance."""
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        m = idx < N

        half_dt_ftm2v = tl.load(PARAMS_ptr + 2)
        invm = tl.load(INV_MASS_ptr + idx, mask=m, other=0.0)
        k = half_dt_ftm2v * invm

        vx = tl.load(V_ptr + idx * 3 + 0, mask=m, other=0.0) + k * tl.load(F_ptr + idx * 3 + 0, mask=m, other=0.0)
        vy = tl.load(V_ptr + idx * 3 + 1, mask=m, other=0.0) + k * tl.load(F_ptr + idx * 3 + 1, mask=m, other=0.0)
        vz = tl.load(V_ptr + idx * 3 + 2, mask=m, other=0.0) + k * tl.load(F_ptr + idx * 3 + 2, mask=m, other=0.0)

        tl.store(V_ptr + idx * 3 + 0, vx, mask=m)
        tl.store(V_ptr + idx * 3 + 1, vy, mask=m)
        tl.store(V_ptr + idx * 3 + 2, vz, mask=m)

        if ACCUM_KE:
            mass = tl.load(MASS_ptr + idx, mask=m, other=0.0)
            ke_i = 0.5 * mass * (vx * vx + vy * vy + vz * vz)
            prev_ke = tl.load(KE_ACCUM_ptr + idx, mask=m, other=0.0)
            tl.store(KE_ACCUM_ptr + idx, prev_ke + ke_i, mask=m)

        if CHECK_DISP:
            thresh_sq = tl.load(PARAMS_ptr + 5)
            half_skin_sq = tl.load(PARAMS_ptr + 6)
            dx = tl.load(X_ptr + idx * 3 + 0, mask=m, other=0.0) - tl.load(X_REF_ptr + idx * 3 + 0, mask=m, other=0.0)
            dy = tl.load(X_ptr + idx * 3 + 1, mask=m, other=0.0) - tl.load(X_REF_ptr + idx * 3 + 1, mask=m, other=0.0)
            dz = tl.load(X_ptr + idx * 3 + 2, mask=m, other=0.0) - tl.load(X_REF_ptr + idx * 3 + 2, mask=m, other=0.0)
            d2 = dx * dx + dy * dy + dz * dz
            v2 = vx * vx + vy * vy + vz * vz
            if tl.sum((m & (((d2 - d2) != 0.0) | ((v2 - v2) != 0.0))).to(tl.int32), axis=0) > 0:
                tl.atomic_max(FLAG_ptr, 3)
            elif tl.sum((m & (d2 >= half_skin_sq)).to(tl.int32), axis=0) > 0:
                tl.atomic_max(FLAG_ptr, 2)
            elif tl.sum((m & (d2 >= thresh_sq)).to(tl.int32), axis=0) > 0:
                tl.atomic_max(FLAG_ptr, 1)

        if pid == 0:
            # Single-lane atomic increment prevents any intra-CTA multi-warp read/write race
            m0 = tl.arange(0, BLOCK) == 0
            tl.atomic_add(RNG_STEP_ptr + tl.zeros([BLOCK], dtype=tl.int32), ADVANCE_STEPS, mask=m0)

    @triton.jit
    def _save_md_ckpt_kernel(
        X_ptr, V_ptr, F_ptr, KE_ptr, RNG_ptr,
        X_CKPT_ptr, V_CKPT_ptr, F_CKPT_ptr, KE_CKPT_ptr, RNG_CKPT_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        """Fused single-kernel GPU checkpoint save executed INSIDE MUSAGraph (eliminates 5 eager copies!)."""
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        m = idx < N
        idx64 = idx.to(tl.int64)
        tl.store(X_CKPT_ptr + idx64 * 3 + 0, tl.load(X_ptr + idx64 * 3 + 0, mask=m, other=0.0), mask=m)
        tl.store(X_CKPT_ptr + idx64 * 3 + 1, tl.load(X_ptr + idx64 * 3 + 1, mask=m, other=0.0), mask=m)
        tl.store(X_CKPT_ptr + idx64 * 3 + 2, tl.load(X_ptr + idx64 * 3 + 2, mask=m, other=0.0), mask=m)
        tl.store(V_CKPT_ptr + idx64 * 3 + 0, tl.load(V_ptr + idx64 * 3 + 0, mask=m, other=0.0), mask=m)
        tl.store(V_CKPT_ptr + idx64 * 3 + 1, tl.load(V_ptr + idx64 * 3 + 1, mask=m, other=0.0), mask=m)
        tl.store(V_CKPT_ptr + idx64 * 3 + 2, tl.load(V_ptr + idx64 * 3 + 2, mask=m, other=0.0), mask=m)
        tl.store(F_CKPT_ptr + idx64 * 3 + 0, tl.load(F_ptr + idx64 * 3 + 0, mask=m, other=0.0), mask=m)
        tl.store(F_CKPT_ptr + idx64 * 3 + 1, tl.load(F_ptr + idx64 * 3 + 1, mask=m, other=0.0), mask=m)
        tl.store(F_CKPT_ptr + idx64 * 3 + 2, tl.load(F_ptr + idx64 * 3 + 2, mask=m, other=0.0), mask=m)
        tl.store(KE_CKPT_ptr + idx64, tl.load(KE_ptr + idx64, mask=m, other=0.0), mask=m)
        if pid == 0:
            m0 = tl.arange(0, BLOCK) == 0
            r0 = tl.load(RNG_ptr + tl.zeros([BLOCK], dtype=tl.int32), mask=m0, other=0)
            tl.store(RNG_CKPT_ptr + tl.zeros([BLOCK], dtype=tl.int32), r0, mask=m0)


# ==============================================================================
# High-level dispatchers (Triton on MUSA/CUDA, exact PyTorch FP64 fallback on CPU)
# ==============================================================================

def _split_seed_u32(seed: int) -> tuple[int, int]:
    """Deterministically expand an arbitrary integer seed into two unsigned 32-bit Philox keys."""
    s = int(seed) & 0xFFFFFFFFFFFFFFFF
    # SplitMix64 mixing
    s = ((s + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
    z = s
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return int(z & 0xFFFFFFFF), int((z >> 32) & 0xFFFFFFFF)


def vv_step1(
    x: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    inv_mass: torch.Tensor,
    params_f64: torch.Tensor,
) -> None:
    n = x.shape[0]
    native_lib = resolve_native_md(x.device)
    if native_lib is not None:
        native_vv_step1(native_lib, x, v, f, inv_mass, params_f64)
    elif HAS_TRITON and x.device.type in ("musa", "cuda"):
        _vv_step1_kernel[(triton.cdiv(n, 256),)](
            x, v, f, inv_mass, params_f64, n, 256, num_warps=4
        )
    else:
        dt = float(params_f64[0].item())
        half_dt_ftm2v = float(params_f64[2].item())
        v.add_(f * (half_dt_ftm2v * inv_mass[:, None]))
        x.add_(v * dt)


def vv_step2(
    v: torch.Tensor,
    f: torch.Tensor,
    inv_mass: torch.Tensor,
    params_f64: torch.Tensor,
) -> None:
    n = v.shape[0]
    native_lib = resolve_native_md(v.device)
    if native_lib is not None:
        native_vv_step2(native_lib, v, f, inv_mass, params_f64)
    elif HAS_TRITON and v.device.type in ("musa", "cuda"):
        _vv_step2_kernel[(triton.cdiv(n, 256),)](
            v, f, inv_mass, params_f64, n, 256, num_warps=4
        )
    else:
        half_dt_ftm2v = float(params_f64[2].item())
        v.add_(f * (half_dt_ftm2v * inv_mass[:, None]))


def _cpu_gauss3(
    perm_to_orig: torch.Tensor,
    step_val: int,
    seed_lo: int,
    seed_hi: int,
    device: torch.device,
) -> torch.Tensor:
    n = perm_to_orig.shape[0]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(((seed_hi << 32) | seed_lo) ^ ((step_val + 1) * 0x9E3779B97F4A7C15 & 0x7FFFFFFFFFFFFFFF))
    g_orig = torch.randn((n, 3), generator=gen, dtype=torch.float64)
    return g_orig[perm_to_orig.detach().cpu()].to(device)


def baoab_step1(
    x: torch.Tensor,
    x_ref: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    inv_mass: torch.Tensor,
    sqrt_inv_mass: torch.Tensor,
    perm_to_orig: torch.Tensor,
    params_f64: torch.Tensor,
    seed_i64_buf: torch.Tensor,
    rng_step_buf: torch.Tensor,
    rebuild_flag: torch.Tensor,
    *,
    sub_step: int,
    seed_lo: int,
    seed_hi: int,
    check_half_skin: bool = True,
    x_out: Optional[torch.Tensor] = None,
    rng_row: Optional[torch.Tensor] = None,
) -> None:
    n = x.shape[0]
    dst = x if x_out is None else x_out
    native_lib = resolve_native_md(x.device)
    if native_lib is not None:
        native_baoab_step1(
            native_lib, x, dst, x_ref, v, f, inv_mass, sqrt_inv_mass, perm_to_orig,
            params_f64, seed_i64_buf, rng_step_buf, rebuild_flag,
            sub_step=int(sub_step), check_half_skin=check_half_skin, rng_row=rng_row,
        )
    elif HAS_TRITON and x.device.type in ("musa", "cuda"):
        _baoab_step1_kernel[(triton.cdiv(n, 256),)](
            x, dst, x_ref, v, f, inv_mass, sqrt_inv_mass, perm_to_orig,
            params_f64, seed_i64_buf, rng_step_buf, rebuild_flag,
            n, int(sub_step), check_half_skin, 256, num_warps=4,
        )
    else:
        half_dt = float(params_f64[1].item())
        half_dt_ftm2v = float(params_f64[2].item())
        c1 = float(params_f64[3].item())
        c2_pref = float(params_f64[4].item())
        v1 = v + f * (half_dt_ftm2v * inv_mass[:, None])
        step_val = int(rng_step_buf.item()) + sub_step
        g = _cpu_gauss3(perm_to_orig, step_val, seed_lo, seed_hi, x.device)
        v2 = c1 * v1 + (c2_pref * sqrt_inv_mass[:, None]) * g
        dst.copy_(x + half_dt * (v1 + v2))
        v.copy_(v2)
        if check_half_skin:
            half_skin_sq = float(params_f64[6].item())
            diff = dst - x_ref
            d2 = torch.sum(diff * diff, dim=-1)
            if not bool(torch.all(torch.isfinite(d2)).item()):
                rebuild_flag.clamp_min_(3)
            elif float(torch.max(d2).item()) >= half_skin_sq:
                rebuild_flag.clamp_min_(2)


def baoab_step2_and_step1(
    x: torch.Tensor,
    x_ref: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    mass: torch.Tensor,
    inv_mass: torch.Tensor,
    sqrt_inv_mass: torch.Tensor,
    perm_to_orig: torch.Tensor,
    ke_accum: torch.Tensor,
    params_f64: torch.Tensor,
    seed_i64_buf: torch.Tensor,
    rng_step_buf: torch.Tensor,
    rebuild_flag: torch.Tensor,
    *,
    sub_step: int,
    seed_lo: int,
    seed_hi: int,
    accum_ke: bool = True,
    check_half_skin: bool = True,
) -> None:
    n = x.shape[0]
    native_lib = resolve_native_md(x.device)
    if native_lib is not None:
        native_baoab_step2_and_step1(
            native_lib, x, x_ref, v, f, mass, inv_mass, sqrt_inv_mass, perm_to_orig,
            ke_accum, params_f64, seed_i64_buf, rng_step_buf, rebuild_flag,
            sub_step=int(sub_step), accum_ke=accum_ke, check_half_skin=check_half_skin,
        )
    elif HAS_TRITON and x.device.type in ("musa", "cuda"):
        _baoab_step2_and_step1_kernel[(triton.cdiv(n, 256),)](
            x, x_ref, v, f, mass, inv_mass, sqrt_inv_mass, perm_to_orig, ke_accum,
            params_f64, seed_i64_buf, rng_step_buf, rebuild_flag,
            n, int(sub_step), accum_ke, check_half_skin, 256, num_warps=4,
        )
    else:
        half_dt = float(params_f64[1].item())
        half_dt_ftm2v = float(params_f64[2].item())
        c1 = float(params_f64[3].item())
        c2_pref = float(params_f64[4].item())
        dv = f * (half_dt_ftm2v * inv_mass[:, None])
        v_end = v + dv
        if accum_ke:
            ke_accum.add_(0.5 * mass * torch.sum(v_end * v_end, dim=-1))
        v1 = v_end + dv
        step_val = int(rng_step_buf.item()) + sub_step
        g = _cpu_gauss3(perm_to_orig, step_val, seed_lo, seed_hi, x.device)
        v2 = c1 * v1 + (c2_pref * sqrt_inv_mass[:, None]) * g
        x.add_(half_dt * (v1 + v2))
        v.copy_(v2)
        if check_half_skin:
            half_skin_sq = float(params_f64[6].item())
            diff = x - x_ref
            d2 = torch.sum(diff * diff, dim=-1)
            if not bool(torch.all(torch.isfinite(d2)).item()):
                rebuild_flag.clamp_min_(3)
            elif float(torch.max(d2).item()) >= half_skin_sq:
                rebuild_flag.clamp_min_(2)


def baoab_step2_final(
    x: torch.Tensor,
    x_ref: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    mass: torch.Tensor,
    inv_mass: torch.Tensor,
    ke_accum: torch.Tensor,
    params_f64: torch.Tensor,
    rng_step_buf: torch.Tensor,
    rebuild_flag: torch.Tensor,
    *,
    advance_steps: int,
    accum_ke: bool = True,
    check_disp: bool = True,
) -> None:
    n = x.shape[0]
    native_lib = resolve_native_md(x.device)
    if native_lib is not None:
        native_baoab_step2_final(
            native_lib, x, x_ref, v, f, mass, inv_mass, ke_accum, params_f64,
            rng_step_buf, rebuild_flag,
            advance_steps=int(advance_steps), accum_ke=accum_ke, check_disp=check_disp,
        )
    elif HAS_TRITON and x.device.type in ("musa", "cuda"):
        _baoab_step2_final_kernel[(triton.cdiv(n, 256),)](
            x, x_ref, v, f, mass, inv_mass, ke_accum, params_f64,
            rng_step_buf, rebuild_flag,
            n, int(advance_steps), accum_ke, check_disp, 256, num_warps=4,
        )
    else:
        half_dt_ftm2v = float(params_f64[2].item())
        v.add_(f * (half_dt_ftm2v * inv_mass[:, None]))
        if accum_ke:
            ke_accum.add_(0.5 * mass * torch.sum(v * v, dim=-1))
        if check_disp:
            thresh_sq = float(params_f64[5].item())
            half_skin_sq = float(params_f64[6].item())
            diff = x - x_ref
            d2 = torch.sum(diff * diff, dim=-1)
            if not bool(torch.all(torch.isfinite(d2)).item()):
                rebuild_flag.clamp_min_(3)
            else:
                max_d2 = float(torch.max(d2).item())
                if max_d2 >= half_skin_sq:
                    rebuild_flag.clamp_min_(2)
                elif max_d2 >= thresh_sq:
                    rebuild_flag.clamp_min_(1)
        rng_step_buf.add_(advance_steps)


def save_md_ckpt(
    x: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    ke_accum: torch.Tensor,
    rng_step_buf: torch.Tensor,
    x_ckpt: torch.Tensor,
    v_ckpt: torch.Tensor,
    f_ckpt: torch.Tensor,
    ke_ckpt: torch.Tensor,
    rng_ckpt: torch.Tensor,
) -> None:
    """Save pre-chunk MD state in 1 fused kernel (MUSAGraph-capturable, zero host launch overhead)."""
    n = x.shape[0]
    native_lib = resolve_native_md(x.device)
    if native_lib is not None:
        native_save_md_ckpt(
            native_lib, x, v, f, ke_accum, rng_step_buf,
            x_ckpt, v_ckpt, f_ckpt, ke_ckpt, rng_ckpt,
        )
    elif HAS_TRITON and x.device.type in ("musa", "cuda"):
        _save_md_ckpt_kernel[(max(1, triton.cdiv(n, 256)),)](
            x, v, f, ke_accum, rng_step_buf,
            x_ckpt, v_ckpt, f_ckpt, ke_ckpt, rng_ckpt,
            n, 256, num_warps=4,
        )
    else:
        x_ckpt.copy_(x)
        v_ckpt.copy_(v)
        f_ckpt.copy_(f)
        ke_ckpt.copy_(ke_accum)
        rng_ckpt.copy_(rng_step_buf)


def ckpt_and_baoab_step1(
    x: torch.Tensor,
    x_ref: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    inv_mass: torch.Tensor,
    sqrt_inv_mass: torch.Tensor,
    perm_to_orig: torch.Tensor,
    ke_accum: torch.Tensor,
    params_f64: torch.Tensor,
    seed_i64_buf: torch.Tensor,
    rng_step_buf: torch.Tensor,
    rebuild_flag: torch.Tensor,
    x_ckpt: torch.Tensor,
    v_ckpt: torch.Tensor,
    f_ckpt: torch.Tensor,
    ke_ckpt: torch.Tensor,
    rng_ckpt: torch.Tensor,
    *,
    sub_step: int,
    seed_lo: int,
    seed_hi: int,
    check_half_skin: bool = True,
    x_out: Optional[torch.Tensor] = None,
    rng_row: Optional[torch.Tensor] = None,
) -> None:
    """Fused 1-kernel checkpoint save + BAOAB step 1 inside MUSAGraph (3K+2 -> 3K+1 launches)."""
    dst_x = x if x_out is None else x_out
    native_lib = resolve_native_md(x.device)
    if native_lib is not None:
        native_ckpt_and_baoab_step1(
            native_lib,
            x, dst_x, x_ref, v, f, inv_mass, sqrt_inv_mass, perm_to_orig, ke_accum,
            params_f64, seed_i64_buf, rng_step_buf, rebuild_flag,
            x_ckpt, v_ckpt, f_ckpt, ke_ckpt, rng_ckpt,
            sub_step=int(sub_step), check_half_skin=check_half_skin, rng_row=rng_row,
        )
    else:
        save_md_ckpt(x, v, f, ke_accum, rng_step_buf, x_ckpt, v_ckpt, f_ckpt, ke_ckpt, rng_ckpt)
        baoab_step1(
            x, x_ref, v, f, inv_mass, sqrt_inv_mass, perm_to_orig,
            params_f64, seed_i64_buf, rng_step_buf, rebuild_flag,
            sub_step=int(sub_step), seed_lo=seed_lo, seed_hi=seed_hi,
            check_half_skin=check_half_skin, x_out=x_out,
        )


def compute_ke_and_temp(
    v: torch.Tensor,
    mass: torch.Tensor,
    dof: int,
) -> tuple[float, float]:
    """Compute exact FP64 kinetic energy (eV) and instantaneous temperature (K).

    Evaluates the reduction in CPU NumPy FP64 (called only at dump/window boundaries,
    never inside hot MD loops) to avoid MUSA float64 binary mul CPU fallback.
    """
    from .constants import KB_EV_PER_K

    v_np = v.detach().cpu().numpy().astype(np.float64, copy=False)
    m_np = mass.detach().cpu().numpy().astype(np.float64, copy=False)
    ke_raw = float(np.sum(0.5 * m_np * np.sum(v_np * v_np, axis=-1)))
    ke_ev = ke_raw * AMU_A2_PS2_TO_EV
    temp_k = (2.0 * ke_ev) / (max(int(dof), 1) * KB_EV_PER_K)
    return ke_ev, temp_k

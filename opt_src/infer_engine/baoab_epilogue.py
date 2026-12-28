"""Shared Triton/MUSA FP64 BAOAB Langevin epilogue helpers fused into force kernels.

Bit-for-bit identical in arithmetic, Philox-4x32-10 RNG stream, and sticky rebuild flags
to `opt_src/gpu_md/integrator.py`, designed for zero-WAR-race ping-pong double-buffered
multi-step MUSAGraph execution (`DPA_FUSED_MD_EPILOGUE=1`, opt-in):
  - `mode="step2_and_step1"`: reads `coords_in` (read-only across all CTAs), computes
    `v_end = v + dv`, accumulates `ke_accum += 0.5*m*|v_end|^2`, computes `v1 = v_end + dv`,
    draws exact Philox-4x32-10 Gaussians bound to `perm_to_orig[i]` and `rng_step + sub_step`,
    updates `v = v2`, writes `coords_out[i] = x_in[i] + half_dt*(v1 + v2)` (exclusive CTA write,
    zero WAR hazard!), and updates sticky `rebuild_flag` (`3=NaN`, `2=half_skin`).
  - `mode="step2_final"`: writes `forces_out[i] = f`, updates `v = v + dv`, accumulates
    `ke_accum`, checks `||x_in[i] - x_ref[i]||^2` + finiteness (`3=NaN`, `2=half_skin`,
    `1=thresh`), and atomically increments `rng_step_i32 += advance_steps` on single lane
    `(i == 0) & (lane == 0)`.

Strict compliance:
  - All integration math in exact IEEE-754 FP64; all physics constants loaded from `md_params_f64`.
  - Zero FP64 transcendentals (`sqrt`/`log`/`sin`/`cos` strictly FP32 in Box-Muller, then cast FP64).
  - Runtime `int32` `sub_step` and `advance_steps` (zero JIT specialization per `K` or `seed`).
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _philox4x32_10_gauss3_scalar(idx_i64, step_i32, seed_lo_i64, seed_hi_i64):
    """Scalar-atom Philox-4x32-10 + FP32 Box-Muller -> 3 FP64 Gaussians (matches integrator.py)."""
    c0 = idx_i64.to(tl.uint32)
    c1 = step_i32.to(tl.uint32)
    c2 = tl.full((), 0, dtype=tl.uint32)
    c3 = tl.full((), 0, dtype=tl.uint32)

    k0 = seed_lo_i64.to(tl.uint32)
    k1 = seed_hi_i64.to(tl.uint32)
    m0 = tl.full((), 0xD2511F53, dtype=tl.uint64)
    m1 = tl.full((), 0xCD9E8D57, dtype=tl.uint64)
    sh32 = tl.full((), 32, dtype=tl.uint64)
    w0 = tl.full((), 0x9E3779B9, dtype=tl.uint64).to(tl.uint32)
    w1 = tl.full((), 0xBB67AE85, dtype=tl.uint64).to(tl.uint32)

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


@triton.jit
def _baoab_epilogue_atom(
    i,
    xi,
    yi,
    zi,
    fx,
    fy,
    fz,
    X_OUT_ptr,         # [N, 3] float64 (written only in IS_FINAL == False)
    V_ptr,             # [N, 3] float64 (in/out)
    F_OUT_ptr,         # [N, 3] float64 (written only if WRITE_FORCES)
    MASS_ptr,          # [N] float64
    INV_MASS_ptr,      # [N] float64
    SQRT_INV_MASS_ptr, # [N] float64
    PERM_ptr,          # [N] int64
    KE_ACCUM_ptr,      # [N] float64 (in/out)
    X_REF_ptr,         # [N, 3] float64
    PARAMS_ptr,        # [7] float64
    SEED_I64_ptr,      # [2] int64
    RNG_STEP_ptr,      # [1] int32
    FLAG_ptr,          # [1] int32
    SUB_STEP,          # runtime int32
    ADVANCE_STEPS,     # runtime int32
    IS_FINAL: tl.constexpr,
    ACCUM_KE: tl.constexpr,
    CHECK_DISP: tl.constexpr,
    WRITE_FORCES: tl.constexpr,
    LANE_W: tl.constexpr,
):
    """Fused per-atom BAOAB epilogue executed directly on register-resident FP64 force (fx, fy, fz)."""
    i64 = i.to(tl.int64)
    if WRITE_FORCES:
        tl.store(F_OUT_ptr + i64 * 3 + 0, fx)
        tl.store(F_OUT_ptr + i64 * 3 + 1, fy)
        tl.store(F_OUT_ptr + i64 * 3 + 2, fz)

    half_dt_ftm2v = tl.load(PARAMS_ptr + 2)
    invm = tl.load(INV_MASS_ptr + i64)
    k = half_dt_ftm2v * invm
    dvx = k * fx
    dvy = k * fy
    dvz = k * fz

    # End of step k-1: B(dt/2) -> canonical integer-step velocity v_end
    v_end_x = tl.load(V_ptr + i64 * 3 + 0) + dvx
    v_end_y = tl.load(V_ptr + i64 * 3 + 1) + dvy
    v_end_z = tl.load(V_ptr + i64 * 3 + 2) + dvz

    if ACCUM_KE:
        mass = tl.load(MASS_ptr + i64)
        ke_i = 0.5 * mass * (v_end_x * v_end_x + v_end_y * v_end_y + v_end_z * v_end_z)
        prev_ke = tl.load(KE_ACCUM_ptr + i64)
        tl.store(KE_ACCUM_ptr + i64, prev_ke + ke_i)

    if IS_FINAL:
        tl.store(V_ptr + i64 * 3 + 0, v_end_x)
        tl.store(V_ptr + i64 * 3 + 1, v_end_y)
        tl.store(V_ptr + i64 * 3 + 2, v_end_z)

        if CHECK_DISP:
            thresh_sq = tl.load(PARAMS_ptr + 5)
            half_skin_sq = tl.load(PARAMS_ptr + 6)
            dx = xi - tl.load(X_REF_ptr + i64 * 3 + 0)
            dy = yi - tl.load(X_REF_ptr + i64 * 3 + 1)
            dz = zi - tl.load(X_REF_ptr + i64 * 3 + 2)
            d2 = dx * dx + dy * dy + dz * dz
            bad_num = (
                ((d2 - d2) != 0.0)
                | ((v_end_x - v_end_x) != 0.0)
                | ((v_end_y - v_end_y) != 0.0)
                | ((v_end_z - v_end_z) != 0.0)
            )
            flag_val = tl.where(
                bad_num,
                3,
                tl.where(d2 >= half_skin_sq, 2, tl.where(d2 >= thresh_sq, 1, 0)),
            ).to(tl.int32)
            if flag_val > 0:
                m0 = tl.arange(0, LANE_W) == 0
                z_w = tl.zeros([LANE_W], dtype=tl.int32)
                tl.atomic_max(FLAG_ptr + z_w, z_w + flag_val, mask=m0)

        if i == 0:
            m0 = tl.arange(0, LANE_W) == 0
            z_w = tl.zeros([LANE_W], dtype=tl.int32)
            tl.atomic_add(RNG_STEP_ptr + z_w, (z_w + ADVANCE_STEPS).to(tl.int32), mask=m0)
    else:
        # Start of step k: B(dt/2) -> O(dt) -> A(dt/2) + A(dt/2) into exclusive coords_out
        half_dt = tl.load(PARAMS_ptr + 1)
        c1 = tl.load(PARAMS_ptr + 3)
        c2_pref = tl.load(PARAMS_ptr + 4)
        sqrt_invm = tl.load(SQRT_INV_MASS_ptr + i64)

        v1x = v_end_x + dvx
        v1y = v_end_y + dvy
        v1z = v_end_z + dvz

        c2 = c2_pref * sqrt_invm
        atom_id = tl.load(PERM_ptr + i64)
        step_val = tl.load(RNG_STEP_ptr) + SUB_STEP
        seed_lo = tl.load(SEED_I64_ptr + 0)
        seed_hi = tl.load(SEED_I64_ptr + 1)
        gx, gy, gz = _philox4x32_10_gauss3_scalar(atom_id, step_val, seed_lo, seed_hi)

        v2x = c1 * v1x + c2 * gx
        v2y = c1 * v1y + c2 * gy
        v2z = c1 * v1z + c2 * gz

        x_new = xi + half_dt * (v1x + v2x)
        y_new = yi + half_dt * (v1y + v2y)
        z_new = zi + half_dt * (v1z + v2z)

        tl.store(X_OUT_ptr + i64 * 3 + 0, x_new)
        tl.store(X_OUT_ptr + i64 * 3 + 1, y_new)
        tl.store(X_OUT_ptr + i64 * 3 + 2, z_new)
        tl.store(V_ptr + i64 * 3 + 0, v2x)
        tl.store(V_ptr + i64 * 3 + 1, v2y)
        tl.store(V_ptr + i64 * 3 + 2, v2z)

        if CHECK_DISP:
            half_skin_sq = tl.load(PARAMS_ptr + 6)
            dx = x_new - tl.load(X_REF_ptr + i64 * 3 + 0)
            dy = y_new - tl.load(X_REF_ptr + i64 * 3 + 1)
            dz = z_new - tl.load(X_REF_ptr + i64 * 3 + 2)
            d2 = dx * dx + dy * dy + dz * dz
            bad_num = (
                ((d2 - d2) != 0.0)
                | ((v2x - v2x) != 0.0)
                | ((v2y - v2y) != 0.0)
                | ((v2z - v2z) != 0.0)
            )
            flag_val = tl.where(bad_num, 3, tl.where(d2 >= half_skin_sq, 2, 0)).to(tl.int32)
            if flag_val > 0:
                m0 = tl.arange(0, LANE_W) == 0
                z_w = tl.zeros([LANE_W], dtype=tl.int32)
                tl.atomic_max(FLAG_ptr + z_w, z_w + flag_val, mask=m0)

"""Layer 4 `production` pure-GPU MD engine with BAOAB thermostat, multi-step MUSAGraph & Morton reordering.

Performance & physics architecture:
  - Pure GPU BAOAB Langevin thermostat (zero force contamination, exact trapezoidal kinematic
    cancellation ~1e-7 A << 5e-4 A, per-atom local with zero global reduction per step).
  - Fused `baoab_step2_and_step1` reduces MD integration to ~1.05 tiny kernel launches/step.
  - Multi-step `MUSAGraph` (K = 12..25 steps per replay) amortizes host Python/driver launch
    overhead to near zero while checking Verlet skin once per K steps under an 8-sigma
    Maxwell-Boltzmann predictive safety guard (zero missed neighbors even at 3063 K!).
  - Exact every-step FP64 window temperature accumulation (`ke_accum[i] += 0.5 * m_i * |v_i|^2`
    in-place inside the graph, zero atomics, zero host syncs until the 3 window endpoints).
  - Periodic 3D Morton (Z-order) spatial reordering for large systems (N >= 2048) with strictly
    in-place fixed-pointer updates (keeps MUSAGraph valid!) and `perm_to_orig` exact restoration
    for `production_audit.npz`.
  - Dynamic `audit_steps` in request order, recording each `(s_k - 1, s_k)` pair with full
    FP64 energy and positive pure conformational virial stress_GPa.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .constants import (
    AMU_A2_PS2_TO_EV,
    EV_A3_TO_GPA,
    KB_EV_PER_K,
    low_mobility_solid_cell_tune,
    moderate_mobility_skin_tune,
    select_skin_and_graph_ks,
)
from .init_state import init_production_state
from .native_md import ensure_native_loaded
from .integrator import (
    _split_seed_u32,
    baoab_step1,
    baoab_step2_and_step1,
    baoab_step2_final,
    ckpt_and_baoab_step1,
    compute_ke_and_temp,
    make_integrator_params,
)
from .neighbor import (
    MortonScratch,
    TriclinicNeighborList,
    native_morton_keys,
    reorder_state_inplace,
)


def _sync_device(device: torch.device) -> None:
    if device.type == "musa":
        torch.musa.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _reset_peak_mem(device: torch.device) -> None:
    if device.type == "musa":
        torch.musa.reset_peak_memory_stats()
    elif device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def _peak_mem_mb(device: torch.device) -> float:
    if device.type == "musa":
        return round(torch.musa.max_memory_allocated() / (1024 * 1024), 2)
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    return 0.0


def _fsync_file(path: Path) -> None:
    # Windows requires write access to flush the completed audit file.
    fd = os.open(str(path), os.O_RDWR if os.name == "nt" else os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    if os.name == "nt":
        return
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _supports_device_graph(device: torch.device) -> bool:
    if os.environ.get("DPA_MD_NO_GRAPH", "0") == "1":
        return False
    if device.type == "musa":
        return hasattr(torch.musa, "MUSAGraph")
    if device.type == "cuda":
        return hasattr(torch.cuda, "CUDAGraph")
    return False


def _create_device_graph(device: torch.device) -> Any:
    if device.type == "musa":
        return torch.musa.MUSAGraph()
    return torch.cuda.CUDAGraph()


def _make_side_stream(device: torch.device) -> Any:
    if device.type == "musa":
        return torch.musa.Stream()
    return torch.cuda.Stream()


def _current_stream(device: torch.device) -> Any:
    if device.type == "musa":
        return torch.musa.current_stream()
    return torch.cuda.current_stream()


def _ctx_needs_rev_slot(ctx: Any) -> bool:
    """Return True iff the resolved inference context uses reverse-slot atomic-free K3 (`j23..j26`)."""
    if getattr(ctx, "backend", None) != "cand_musa":
        return False
    impl = getattr(ctx, "_impl_ctx", None)
    return getattr(impl, "jet_cache", 0) in (23, 24, 25, 26)


def _get_efv_err_flag(ctx: Any) -> Optional[torch.Tensor]:
    if getattr(ctx, "backend", None) != "cand_musa":
        return None
    return getattr(getattr(ctx, "_impl_ctx", None), "efv_err_flag", None)


def _reset_efv_err_flag(ctx: Any) -> None:
    flag_t = _get_efv_err_flag(ctx)
    if flag_t is not None:
        flag_t.zero_()


class _Pure95Overflow(RuntimeError):
    """Only the isolated queue-capacity bit is eligible for replay."""


def _check_efv_err_flag(ctx: Any, where: str, value: Optional[int] = None) -> None:
    flag_t = _get_efv_err_flag(ctx)
    if flag_t is not None:
        err_val = int(flag_t.item()) if value is None else value
        if err_val == 8:
            raise _Pure95Overflow(f"isolated WScan overflow at {where}")
        if err_val != 0:
            raise RuntimeError(
                f"cand_musa EFV device error latch tripped in production MD ({where}): efv_err_flag={err_val}"
            )


def _post_chunk_flag(ctx: Any, nblist: TriclinicNeighborList, speculative: bool) -> int:
    status = getattr(getattr(ctx, "_impl_ctx", None), "md_status", None)
    if status is not None and status is nblist.status:
        flag, nb_err, slot_err, _, efv_err = status.cpu().tolist()
        if speculative and nb_err > 0 and flag < 4:
            # Reproduce K25 even on the failure path before processing any error.
            nblist.rebuild_flag.fill_(4)
            flag = 4
        _check_efv_err_flag(ctx, "post_chunk", efv_err)
        return nblist.chunk_flag(flag, nb_err, slot_err, speculative)
    _check_efv_err_flag(ctx, "post_chunk")
    return nblist.needs_rebuild_raw() if speculative else nblist.needs_rebuild()


def _segment_tape(n_atoms: int) -> bool:
    del n_atoms
    scope = os.environ.get("DPA_V10_TAPE_SCOPE", "auto").strip().lower()
    if scope not in ("auto", "super", "seg"):
        raise ValueError("DPA_V10_TAPE_SCOPE must be auto, super or seg")
    return scope == "seg"


def _stream_context(device: torch.device, s: Any) -> Any:
    if device.type == "musa":
        return torch.musa.stream(s)
    return torch.cuda.stream(s)


def run_production(
    engine: Any,
    cfg: Dict[str, Any],
    out_dir: Path,
    device: torch.device,
    emit_proto: Callable[[Dict[str, Any]], None],
    wait_start: Callable[[], Tuple[bool, Optional[List[int]]]],
    *,
    defer_dir_fsync: bool = False,
    post_done_hooks: Optional[List[Callable[[], None]]] = None,
    publisher: Any = None,
) -> Dict[str, Any]:
    """Execute Layer 4 `production` NVT MD completely on GPU with multi-step MUSAGraph."""
    extxyz_path = Path(cfg["extxyz"])
    temp_K = float(cfg["temperature_K"])
    dt_ps = float(cfg["timestep_ps"])
    ensemble = str(cfg.get("ensemble", "nvt")).lower()
    warmup_steps = int(cfg.get("warmup_steps", 20))
    measure_steps = int(cfg.get("steps", cfg.get("measure_steps", 50)))
    seed = int(cfg.get("seed", 42))
    audit_windows = int(cfg.get("audit_windows", 3))

    if ensemble not in ("nvt", "nve"):
        raise ValueError(f"Unsupported ensemble {ensemble!r} (expected 'nvt' or 'nve')")
    # Friction coefficient gamma (ps^-1): default 20.0 (tau = 0.05 ps, gamma*dt <= 0.01 across all cases).
    # In BAOAB the O-step cancels identically in the trapezoidal kinematic residual while cutting
    # kinetic-temperature autocorrelation time in half (keeping even 144-atom G06-S tight within +/-2%).
    # For NVE production (if ever requested), gamma = 0.0 smoothly reduces BAOAB to Velocity Verlet!
    default_gamma = 0.0 if ensemble == "nve" else float(os.environ.get("DPA_MD_GAMMA", "20.0"))
    if default_gamma < 0.0:
        raise ValueError(f"Negative BAOAB friction gamma={default_gamma} is invalid")
    gamma_inv_ps = default_gamma

    _reset_peak_mem(device)
    t_w0 = time.perf_counter()

    # 1. Fast pure-Python initialization (exact extxyz triclinic cell + Maxwell-Boltzmann v0)
    # Compute DOF consistently with ensemble before sampling initial velocities!
    # BAOAB thermalizes all 3N degrees of freedom; NVE conserves COM (3N-3).
    state = init_production_state(extxyz_path, temp_K, seed, cfg)
    n_atoms = len(state.symbols)
    dof = 3 * n_atoms if gamma_inv_ps > 0.0 else max(3 * n_atoms - 3, 1)
    if gamma_inv_ps == 0.0 and n_atoms > 1 and not (cfg.get("init_velocities_npy") or cfg.get("init_velocities") is not None):
        # Rescale v0 from 3N to 3N-3 DOF so NVE initial kinetic temperature matches temp_K identically
        state.velocities *= float(np.sqrt(dof / float(3 * n_atoms)))

    raw_tids = [engine.type_map.index(s) for s in state.symbols]
    uniq = tuple(sorted(set(raw_tids)))
    t_to_act = {t: i for i, t in enumerate(uniq)}

    # Fixed-address GPU state tensors (in-place updated across Morton reorders so MUSAGraph stays valid!)
    x = torch.tensor(state.positions, dtype=torch.float64, device=device).contiguous()
    v = torch.tensor(state.velocities, dtype=torch.float64, device=device).contiguous()
    f = torch.zeros((n_atoms, 3), dtype=torch.float64, device=device).contiguous()
    atype_act = torch.tensor([t_to_act[t] for t in raw_tids], dtype=torch.int32, device=device).contiguous()
    inv_mass_np = 1.0 / state.masses
    sqrt_inv_mass_np = np.sqrt(inv_mass_np)
    mass = torch.tensor(state.masses, dtype=torch.float64, device=device).contiguous()
    inv_mass = torch.tensor(inv_mass_np, dtype=torch.float64, device=device).contiguous()
    sqrt_inv_mass = torch.tensor(sqrt_inv_mass_np, dtype=torch.float64, device=device).contiguous()
    perm_to_orig = torch.arange(n_atoms, dtype=torch.int64, device=device).contiguous()
    ke_accum = torch.zeros((n_atoms,), dtype=torch.float64, device=device).contiguous()
    # Only word 0 is part of the reproducible MD checkpoint. Word 1 is the
    # next mailbox epoch and survives warmup, state restores and rollback.
    rng_state = torch.tensor([0, 1], dtype=torch.int32, device=device)
    rng_step_buf = rng_state[:1]
    energy_buf = torch.zeros((1,), dtype=torch.float64, device=device).contiguous()
    virial_buf = torch.zeros((3, 3), dtype=torch.float64, device=device).contiguous()

    seed_lo, seed_hi = _split_seed_u32(seed)
    seed_i64_buf = torch.tensor([seed_lo, seed_hi], dtype=torch.int64, device=device).contiguous()

    # 2. Verlet skin and the two graph lengths share a predictive guard.
    min_mass_val = float(np.min(state.masses))
    tune_skin = moderate_mobility_skin_tune(temp_K, min_mass_val, dt_ps, n_atoms, mode="production")
    solid_cell_tune = low_mobility_solid_cell_tune(temp_K, min_mass_val, dt_ps, n_atoms, mode="production")
    r_skin, graph_k_fresh, graph_k_reuse, rebuild_thresh = select_skin_and_graph_ks(
        temp_K, min_mass_val, dt_ps, n_atoms, mode="production"
    )
    # Geometry-aware skin clamp: preserve cell_v2 (h_min >= 3*(rcut + r_skin)) on large boxes
    # (N > 512) when feasible, otherwise preserve unique_image (h_min > 2*(rcut + r_skin))
    # regardless of N whenever 0.40 <= max_uniq_skin < r_skin.
    if not os.environ.get("DPA_MD_SKIN"):
        inv_cell_tmp = np.linalg.inv(np.asarray(state.cell, dtype=np.float64))
        h_min_tmp = float(np.min(1.0 / np.linalg.norm(inv_cell_tmp, axis=0)))
        max_cell_v2_skin = (h_min_tmp / 3.0) - float(engine.rcut) - 0.02
        clamped_skin: Optional[float] = None
        if n_atoms > 512 and max_cell_v2_skin >= 0.45:
            if max_cell_v2_skin < r_skin:
                clamped_skin = max_cell_v2_skin
        else:
            max_uniq_skin = 0.5 * h_min_tmp - float(engine.rcut) - 2.0e-3
            if 0.40 <= max_uniq_skin < r_skin:
                clamped_skin = max_uniq_skin
        if clamped_skin is not None:
            prev_skin_env = os.environ.get("DPA_MD_SKIN")
            os.environ["DPA_MD_SKIN"] = f"{clamped_skin:.6f}"
            try:
                r_skin, graph_k_fresh, graph_k_reuse, rebuild_thresh = select_skin_and_graph_ks(
                    temp_K, min_mass_val, dt_ps, n_atoms, mode="production"
                )
            finally:
                if prev_skin_env is None:
                    os.environ.pop("DPA_MD_SKIN", None)
                else:
                    os.environ["DPA_MD_SKIN"] = prev_skin_env
    nblist = TriclinicNeighborList(
        n_atoms=n_atoms,
        cell_np=state.cell,
        rcut=engine.rcut,
        r_skin=r_skin,
        rebuild_thresh=rebuild_thresh,
        initial_cap=256,
        device=device,
        need_rev_slot=False,
    )
    params_f64 = make_integrator_params(
        dt_ps=dt_ps,
        temperature_K=temp_K,
        gamma_inv_ps=gamma_inv_ps,
        rebuild_thresh=rebuild_thresh,
        half_skin=nblist.half_skin,
        device=device,
    )

    # Extend 30-bit Morton spatial reordering to M & L systems (N >= 1536 covers A01-M 1944,
    # A08-M 2048, G06-L 3456, A01-L 15552, A08-L 16384) using 2-kernel native permutation!
    # Low-T crystals (<= 600 K, e.g. G06-L) need initial step-0 Morton only (period=0 saves ~1.5 us/step),
    # while high-temperature liquids benefit from periodic spatial reordering.
    use_morton = (n_atoms >= 1536) and (os.environ.get("DPA_MD_MORTON", "1") != "0")
    if os.environ.get("DPA_MD_V16_SCHED", "1") != "0":
        default_morton_every = "0" if solid_cell_tune else ("2400" if tune_skin else "1200")
    else:
        default_morton_every = "0" if temp_K <= 600.0 else ("2400" if tune_skin else "1200")
    morton_period = int(os.environ.get("DPA_MD_MORTON_EVERY", default_morton_every))
    morton_scratch = MortonScratch(n_atoms, device) if use_morton else None
    steps_since_morton = 0

    # Initial wrap + optional Morton reorder + neighbor build + auto-tight CAP before prepare_context!
    nblist.wrap_inplace(x)
    if use_morton:
        order = nblist.compute_morton_order(x)
        reorder_state_inplace(
            order,
            x=x, v=v, f=f, atype_act=atype_act,
            mass=mass, inv_mass=inv_mass, sqrt_inv_mass=sqrt_inv_mass,
            perm_to_orig=perm_to_orig, ke_accum=ke_accum,
            scratch=morton_scratch, nblist=nblist,
        )
    initial_growth = nblist.build(x, wrap=False, coords_wrapped=True)
    if os.environ.get("DPA_MD_TIGHT_CAP", "1") != "0":
        nblist.tighten_cap_initial()
    initial_cap = nblist.cap

    ctx = engine.prepare_context(n_atoms, uniq, nblist.cap)
    nblist.set_need_rev_slot(_ctx_needs_rev_slot(ctx))
    md_native = ensure_native_loaded(device)
    md_tag = "gpu_md_native" if md_native else "gpu_md"
    use_graph = _supports_device_graph(device)
    req_capture_rebuild = os.environ.get("DPA_MD_CAPTURE_REBUILD", "1") != "0"
    # Silicon-verified (v10.6 W23b host sweep, 0 rollbacks) optimal G_super segment counts:
    #   N <= 1024 (G06-S, A08-S, A01-S, G06-M): S = 32
    #   1025..4096 (A01-M, A08-M, G06-L):       S = 24
    #   N > 4096 (A01-L, A08-L):                S = 12
    if solid_cell_tune:
        default_super_segs = "16"
    else:
        default_super_segs = "32" if n_atoms <= 1024 else ("24" if n_atoms <= 4096 else "12")
    raw_super_segs = max(1, int(os.environ.get("DPA_MD_SUPER_SEGS", default_super_segs)))
    # Bound max_span by the longest uninterrupted fast span (warmup vs per-window production
    # accounting for mandatory audit splits) so short runs never capture an unexecutable graph.
    n_win_est = max(1, audit_windows)
    max_prod_span = max(0, (measure_steps + n_win_est - 1) // n_win_est - 2) if measure_steps > 0 else 0
    max_span = max(warmup_steps, max_prod_span)
    if graph_k_reuse > 1 and max_span >= 2 * graph_k_reuse:
        super_segs = min(raw_super_segs, max_span // graph_k_reuse)
    else:
        super_segs = 1
    can_super_base = bool(
        use_graph and req_capture_rebuild and nblist.supports_captured_rebuild
        and (super_segs > 1) and (graph_k_reuse > 1)
    )
    seg_lens_fresh: Tuple[int, ...] = (graph_k_fresh,) + (graph_k_reuse,) * (super_segs - 1)
    seg_lens_reuse: Tuple[int, ...] = (graph_k_reuse,) * super_segs
    k_super_fresh = sum(seg_lens_fresh) if can_super_base else graph_k_fresh
    k_super_reuse = sum(seg_lens_reuse) if can_super_base else graph_k_reuse
    use_super_fresh = bool(can_super_base and max_span >= k_super_fresh)
    use_super_reuse = bool(can_super_base and max_span >= k_super_reuse)
    # Dual-tier tail super-graph (S_half = 4 when S >= 8) eliminates multi-segment tail fallback
    # at window & audit boundaries without paying long-graph capture overhead.
    super_half_segs = 4 if (use_super_reuse and super_segs >= 8) else 0
    seg_lens_half: Tuple[int, ...] = (graph_k_reuse,) * super_half_segs if super_half_segs > 0 else ()
    k_super_half = sum(seg_lens_half) if super_half_segs > 0 else graph_k_reuse
    use_super_half = bool(super_half_segs > 0 and max_span >= k_super_half)

    raw_fused = os.environ.get("DPA_FUSED_MD_EPILOGUE", "auto").strip().lower()
    if raw_fused == "1":
        req_fused_epilogue = True
    elif raw_fused == "0":
        req_fused_epilogue = False
    else:
        # S5000 W11b: fused s16_e2c_baoab saves 3.7 us on G06-L (3456 atoms).
        # Above 4096, separate s16_e2c + baoab_s21 saves 10.7 / 11.2 us on A01-L / A08-L.
        req_fused_epilogue = (n_atoms <= 4096)
    has_fused_efv = hasattr(engine, "compute_efv_and_baoab_inplace")
    has_fused_force = hasattr(engine, "compute_force_and_baoab_inplace")
    use_fused_epilogue = bool(req_fused_epilogue and (has_fused_efv or has_fused_force))
    x_alt = torch.empty_like(x) if use_fused_epilogue else None

    segment_tape = _segment_tape(n_atoms)

    # A trajectory owns the sticky choice, including across CAP rebindings.
    disable_pure95 = False
    pure95_retry_at = None
    super_shadow = ()

    def _bind_v10():
        impl = getattr(ctx, "_impl_ctx", None)
        if getattr(impl, "md_status", None) is not None:
            nblist.bind_status(impl.md_status)
        # Keep the explicit unfused S/M run as the inline-Philox reference.
        if (not md_native or not hasattr(impl, "v7") or getattr(ctx, "backend", None) != "cand_musa"
                or use_fused_epilogue != (n_atoms <= 4096)):
            return None
        # A large generic directed EFV context can also use the standalone
        # tape without packing atom IDs into the spline layout.
        if impl.v7 is None and (n_atoms <= 4096 or os.environ.get("DPA4C_V7") == "0"
                                or not impl.lib.dpa4c_musa_v7_loaded()):
            return None
        from infer_engine.cand_musa import V10MD

        capacity = max(64, graph_k_fresh, graph_k_reuse)
        if not segment_tape:
            capacity = max(capacity, k_super_fresh if use_super_fresh else 0,
                           k_super_reuse if use_super_reuse else 0)
        if 3 * ((n_atoms + 31) & ~31) * capacity > 0x7fffffff:
            return None
        bound = V10MD(impl, nblist, capacity, rng_state, seed_i64_buf, params_f64,
                      atype_act, x, x_alt, v, f, mass, inv_mass, sqrt_inv_mass, perm_to_orig, ke_accum)
        if disable_pure95:
            bound.force_wscan_chunk()
        if nblist.bind_typed(bound):
            # The first list predates the tight CAP and the final model bindings.
            # Rebuild from the same wrapped positions before any graph can read it.
            nblist.build_body_native_gpu(x, wrap=False, coords_wrapped=True)
            if nblist.read_build_error():
                raise RuntimeError("Typed scan failed after binding the current CAP")
        return bound

    v10 = _bind_v10()
    if v10 is not None and v10.half_edge:
        # Initial build precedes the tight CAP and context binding. Pack the
        # compacted list once and consume the status at the step-0 barrier.
        nblist.owner = v10
        v10.assign(False)

    def _fmt_backend_label() -> str:
        if not use_graph:
            k_str = "k0"
        elif use_super_fresh or use_super_reuse:
            kf_eff = k_super_fresh if use_super_fresh else graph_k_fresh
            kr_eff = k_super_reuse if use_super_reuse else graph_k_reuse
            k_str = f"s{super_segs}k{kf_eff}r{kr_eff}"
        else:
            k_str = f"k{graph_k_fresh}r{graph_k_reuse}"
        return (
            f"{md_tag}_baoab{'_fused' if use_fused_epilogue else ''}_{k_str}/"
            f"{getattr(ctx, 'backend', getattr(engine, 'backend', 'triton'))}"
        )

    backend_label = _fmt_backend_label()

    # Initial step-0 force/energy/virial evaluation (also compiles all force+virial kernels before ready!)
    _reset_efv_err_flag(ctx)
    engine.compute_efv_inplace(
        ctx, x, atype_act, nblist.nbr_packed, nblist.nbr_cnt, nblist.shifts_gpu,
        f, energy_buf, virial_buf, compute_energy=True, compute_virial=True,
        rev_slot_i32=(nblist.rev_slot if nblist.need_rev_slot else None),
    )
    if v10 is not None and v10.half_edge:
        if nblist.read_build_error():
            raise RuntimeError("Unexpected neighbor overflow after initial CAP tightening")
        if not nblist.half_edge_ok:
            nblist.owner = None
            v10.disable_half_edge()
    else:
        _sync_device(device)
    _check_efv_err_flag(ctx, "step_0")
    if v10 is not None and v10.half_edge and os.environ.get("DPA4C_W2_PROBE") == "1":
        v10.probe_k1(x)

    # Pre-allocated GPU checkpoint buffers for 100% deterministic multi-step MUSAGraph rollback
    # if any intermediate drift inside a K-step replay ever touches half-skin (flag == 2).
    x_ckpt = torch.empty_like(x)
    v_ckpt = torch.empty_like(v)
    f_ckpt = torch.empty_like(f)
    ke_ckpt = torch.empty_like(ke_accum)
    rng_ckpt = torch.empty_like(rng_step_buf)
    rollback_count = 0

    # ------------------------------------------------------------------
    # Graph runner closures & capture helper (preserves exact state!)
    # ------------------------------------------------------------------
    def _call_fused_baoab(
        cur_in: torch.Tensor,
        cur_out: Optional[torch.Tensor],
        *,
        mode: str,
        sub_step: int = 0,
        advance_steps: int = 1,
        write_forces: bool = True,
    ) -> None:
        if has_fused_efv:
            # Primary locked signature (#43/#45): compute_efv_and_baoab_inplace
            engine.compute_efv_and_baoab_inplace(
                ctx,
                cur_in, cur_out,
                atype_act, nblist.nbr_packed, nblist.nbr_cnt, nblist.shifts_gpu,
                v, f, mass, inv_mass, sqrt_inv_mass, perm_to_orig, ke_accum,
                nblist.x_ref, params_f64, seed_i64_buf, rng_step_buf, nblist.rebuild_flag,
                mode=mode, sub_step=sub_step, advance_steps=advance_steps,
                accum_ke=True, check_disp=True, write_forces=write_forces,
            )
        else:
            # Secondary alias (#44): compute_force_and_baoab_inplace
            engine.compute_force_and_baoab_inplace(
                ctx,
                cur_in, cur_in if cur_out is None else cur_out, nblist.x_ref, v, f,
                atype_act, nblist.nbr_packed, nblist.nbr_cnt, nblist.shifts_gpu,
                mass, inv_mass, sqrt_inv_mass, perm_to_orig, ke_accum,
                params_f64, seed_i64_buf, rng_step_buf, nblist.rebuild_flag,
                mode=mode, sub_step=sub_step, advance_steps=advance_steps,
                accum_ke=True, check_disp=True, write_forces=write_forces,
                rev_slot_i32=(nblist.rev_slot if nblist.need_rev_slot else None),
            )

    def _run_segment_eager(k_steps: int, offset: int, steps: int, *, checkpoint: bool = True) -> None:
        # The initial drift consumes noise[offset]. Each non-final force
        # finishes the previous kick and starts the next drift in one launch.
        dst_x = x_alt if k_steps % 2 == 0 else None
        row = v10.tape[offset] if v10 is not None else None
        # A segment-local tape restarts at row zero without replacing the chunk checkpoint.
        if checkpoint:
            ckpt_and_baoab_step1(
                x, nblist.x_ref, v, f, inv_mass, sqrt_inv_mass, perm_to_orig, ke_accum,
                params_f64, seed_i64_buf, rng_step_buf, nblist.rebuild_flag,
                x_ckpt, v_ckpt, f_ckpt, ke_ckpt, rng_ckpt,
                sub_step=0, seed_lo=seed_lo, seed_hi=seed_hi, check_half_skin=True,
                x_out=dst_x, rng_row=row,
            )
        else:
            baoab_step1(
                x, nblist.x_ref, v, f, inv_mass, sqrt_inv_mass, perm_to_orig,
                params_f64, seed_i64_buf, rng_step_buf, nblist.rebuild_flag,
                sub_step=0, seed_lo=seed_lo, seed_hi=seed_hi, check_half_skin=True,
                x_out=dst_x, rng_row=row,
            )
        if use_fused_epilogue:
            # Ping-pong parity guarantees the final position is always in x.
            cur_in, cur_out = (x, x_alt) if dst_x is None else (x_alt, x)
            for sub in range(1, k_steps):
                if v10 is not None:
                    v10.step(cur_in, cur_out, offset + sub, steps,
                             nbr_fast=nblist.nbr_fast, typed_valid=nblist.typed_valid)
                else:
                    _call_fused_baoab(cur_in, cur_out, mode="step2_and_step1",
                                      sub_step=sub, advance_steps=0, write_forces=False)
                cur_in, cur_out = cur_out, cur_in
            if v10 is not None:
                v10.step(cur_in, None, offset + k_steps, steps, final=2, advance_steps=k_steps,
                         nbr_fast=nblist.nbr_fast, typed_valid=nblist.typed_valid)
            else:
                _call_fused_baoab(cur_in, None, mode="step2_final", advance_steps=k_steps)
            return

        for sub in range(1, k_steps + 1):
            if v10 is not None and v10.half_edge:
                if sub == k_steps:
                    v10.step(x, None, offset + sub, steps, final=2, advance_steps=k_steps)
                    return
                v10.step(x, None, offset + sub, steps)
                continue
            engine.compute_efv_inplace(
                ctx, x, atype_act, nblist.nbr_packed, nblist.nbr_cnt, nblist.shifts_gpu,
                f, None, None, compute_energy=False, compute_virial=False,
                rev_slot_i32=(nblist.rev_slot if nblist.need_rev_slot else None),
            )
            if sub < k_steps:
                if v10 is not None:
                    v10.step(x, None, offset + sub, steps)
                else:
                    baoab_step2_and_step1(
                        x, nblist.x_ref, v, f, mass, inv_mass, sqrt_inv_mass, perm_to_orig, ke_accum,
                        params_f64, seed_i64_buf, rng_step_buf, nblist.rebuild_flag,
                        sub_step=sub, seed_lo=seed_lo, seed_hi=seed_hi,
                        accum_ke=True, check_half_skin=True,
                    )
        baoab_step2_final(
            x, nblist.x_ref, v, f, mass, inv_mass, ke_accum, params_f64,
            rng_step_buf, nblist.rebuild_flag,
            advance_steps=k_steps, accum_ke=True, check_disp=True,
        )

    def _run_k_steps_eager(k_steps: int) -> None:
        if v10 is not None:
            v10.generate(k_steps)
        _run_segment_eager(k_steps, 0, k_steps)

    def _run_super_eager(seg_lengths: Tuple[int, ...]) -> None:
        # The existing step checkpoint omits the gated list. The original
        # owner slots cannot be reconstructed by rerunning atomic reservations.
        # These D2D copies are captured once per super replay, never per step.
        for dst, src in super_shadow:
            dst.copy_(src)
        steps = sum(seg_lengths)
        if v10 is not None and not segment_tape:
            v10.generate(steps)
        offset = 0
        for seg_k in seg_lengths:
            if offset:
                if nblist.supports_gate_wrap_fused:
                    nblist.gate_and_wrap_clear_and_build_gpu(x)
                else:
                    if not nblist.use_cell_v2:
                        nblist.gate_rebuild_gpu()
                    nblist.build_body_native_gpu(x, wrap=True, gate=nblist.dyn_gate,
                                                fuse_gate=nblist.use_cell_v2)
            if v10 is not None and segment_tape:
                # The previous segment's final kick advanced Philox time on this stream.
                v10.generate(seg_k)
                _run_segment_eager(seg_k, 0, seg_k, checkpoint=offset == 0)
            else:
                _run_segment_eager(seg_k, offset, steps, checkpoint=offset == 0)
            offset += seg_k
        if nblist.supports_gate_wrap_fused:
            nblist.gate_and_wrap_clear_and_build_gpu(x)
        else:
            if not nblist.use_cell_v2:
                nblist.gate_rebuild_gpu()
            nblist.build_body_native_gpu(x, wrap=True, gate=nblist.dyn_gate,
                                        fuse_gate=nblist.use_cell_v2)
        # The combined status is the first post-replay reader. Keep legacy latching otherwise.
        if getattr(getattr(ctx, "_impl_ctx", None), "md_status", None) is not nblist.status:
            nblist.latch_err_to_flag_gpu()

    def _after_rebuild(cap_grew: bool) -> None:
        nonlocal ctx, v10
        if cap_grew:
            _check_efv_err_flag(ctx, "pre_cap_grow")
            ctx = engine.prepare_context(n_atoms, uniq, nblist.cap)
            nblist.set_need_rev_slot(_ctx_needs_rev_slot(ctx))
            # The new stride invalidates both graph addresses and slot IDs.
            nblist.owner = None
            bound = v10.epoch_bound if v10 is not None else 1
            v10 = _bind_v10()
            if v10 is not None:
                v10.epoch_bound = bound
                if v10.half_edge:
                    nblist.owner = v10
                    v10.assign(False)
                    if nblist.read_build_error():
                        raise RuntimeError("Unexpected neighbor overflow after CAP growth")
        if v10 is not None and v10.half_edge and not nblist.half_edge_ok:
            nblist.owner = None
            v10.disable_half_edge()
        elif not cap_grew and not (v10 is not None and v10.mail_changed):
            return
        if use_graph:
            _capture_graphs()
        elif v10 is not None:
            v10.mail_changed = False

    def _run_checked_single_step(compute_energy: bool, compute_virial: bool) -> None:
        """Deterministic single BAOAB step: checks half-skin AFTER drift, BEFORE force evaluation!"""
        nonlocal ctx, is_fresh_list
        baoab_step1(
            x, nblist.x_ref, v, f, inv_mass, sqrt_inv_mass, perm_to_orig,
            params_f64, seed_i64_buf, rng_step_buf, nblist.rebuild_flag,
            sub_step=0, seed_lo=seed_lo, seed_hi=seed_hi, check_half_skin=True,
        )
        # Deterministic pre-force guard: if drift touched half-skin, rebuild BEFORE evaluating force!
        if nblist.needs_rebuild() >= 2:
            if graph_rebuild_obj is not None:
                graph_rebuild_obj.replay()
                cap_grew = nblist.finish_captured_rebuild(x, nbr_fast=graph_nbr_fast)
            else:
                cap_grew = nblist.build(x, wrap=True)
            is_fresh_list = True
            _after_rebuild(cap_grew)
        else:
            is_fresh_list = False
        engine.compute_efv_inplace(
            ctx, x, atype_act, nblist.nbr_packed, nblist.nbr_cnt, nblist.shifts_gpu,
            f, energy_buf if compute_energy else None,
            virial_buf if compute_virial else None,
            compute_energy=compute_energy,
            compute_virial=compute_virial,
            rev_slot_i32=(nblist.rev_slot if nblist.need_rev_slot else None),
        )
        baoab_step2_final(
            x, nblist.x_ref, v, f, mass, inv_mass, ke_accum, params_f64,
            rng_step_buf, nblist.rebuild_flag,
            advance_steps=1, accum_ke=True, check_disp=True,
        )

    graph_super_fresh_obj: Any = None
    graph_super_reuse_obj: Any = None
    graph_super_half_obj: Any = None
    graph_fresh_obj: Any = None
    graph_reuse_obj: Any = None
    graph_4_obj: Any = None
    graph_1_obj: Any = None
    graph_rebuild_obj: Any = None
    graph_morton_before_obj: Any = None
    graph_morton_after_obj: Any = None
    morton_sort_out: Any = None
    graph_nbr_fast = None
    is_fresh_list: bool = True

    def _switch_to_chunk(where: str) -> None:
        nonlocal disable_pure95, pure95_retry_at
        if disable_pure95 or v10 is None or not v10.pure95_active:
            raise RuntimeError(f"Unexpected or repeated EFV error 8 in {where}")
        disable_pure95 = True
        pure95_retry_at = where
        v10.force_wscan_chunk()
        # Current stream after a completed status D2H or synchronized capture.
        _reset_efv_err_flag(ctx)

    def _capture_graphs() -> None:
        # Unwind capture locals first, releasing references to failed graph objects.
        try:
            _capture_once()
        except _Pure95Overflow:
            _switch_to_chunk("capture")
            _capture_once()  # A second failure escapes.

    def _capture_once() -> None:
        nonlocal super_shadow
        nonlocal graph_super_fresh_obj, graph_super_reuse_obj, graph_super_half_obj
        nonlocal graph_fresh_obj, graph_reuse_obj, graph_4_obj, graph_1_obj, graph_rebuild_obj
        nonlocal graph_morton_before_obj, graph_morton_after_obj, morton_sort_out
        nonlocal use_graph, use_super_fresh, use_super_reuse, use_super_half, graph_nbr_fast
        if v10 is not None:
            v10.mail_changed = False
        if not use_graph:
            return
        # Explicitly release prior graph executables before re-capturing (2,048 driver limit)
        had_old = any(
            g is not None
            for g in (
                graph_super_fresh_obj, graph_super_reuse_obj, graph_super_half_obj,
                graph_fresh_obj, graph_reuse_obj, graph_4_obj, graph_1_obj, graph_rebuild_obj,
                graph_morton_before_obj, graph_morton_after_obj,
            )
        )
        if had_old:
            _sync_device(device)
        graph_super_fresh_obj = None
        graph_super_reuse_obj = None
        graph_super_half_obj = None
        graph_fresh_obj = None
        graph_reuse_obj = None
        graph_4_obj = None
        graph_1_obj = None
        graph_rebuild_obj = None
        graph_morton_before_obj = None
        graph_morton_after_obj = None
        if had_old and device.type == "musa" and hasattr(torch.musa, "empty_cache"):
            torch.musa.empty_cache()

        # Save exact state (including neighbor & gate buffers if capturing G_rebuild/G_super)
        # so warmup + capture is 100% side-effect free!
        can_cap_rebuild = bool(req_capture_rebuild and nblist.supports_captured_rebuild)
        cap_sf = bool(use_super_fresh and can_cap_rebuild)
        cap_sr = bool(use_super_reuse and can_cap_rebuild)
        cap_sh = bool(use_super_half and can_cap_rebuild)
        save_nb = bool(can_cap_rebuild or cap_sf or cap_sr or cap_sh)
        super_shadow = ()
        if (cap_sf or cap_sr or cap_sh) and v10 is not None and v10.pure95_active:
            # Only the half-edge route reaches this point. It cannot be typed,
            # use a reverse list, or perform an in-graph Morton permutation.
            if nblist.typed_valid or nblist.need_rev_slot:
                raise RuntimeError("Unexpected sidecar on a packed WScan graph")
            sources = (nblist.x_ref, nblist.nbr_packed, nblist.nbr_cnt,
                       v10.nbr_slot, v10.in_cnt, nblist.gate_rebuild_cnt, nblist.status[:4])
            super_shadow = tuple((torch.empty_like(src), src) for src in sources)

        x_bak = x.clone()
        v_bak = v.clone()
        f_bak = f.clone()
        ke_bak = ke_accum.clone()
        rng_bak = rng_step_buf.clone()
        flag_bak = nblist.rebuild_flag.clone()
        flag_t = _get_efv_err_flag(ctx)
        efv_err_bak = flag_t.clone() if flag_t is not None else None
        xref_bak = nblist.x_ref.clone() if save_nb else None
        nbr_bak = nblist.nbr_packed.clone() if save_nb else None
        graph_nbr_fast = nblist.nbr_fast if v10 is not None and nblist.typed_valid else None
        fast_bak = graph_nbr_fast.clone() if save_nb and graph_nbr_fast is not None else None
        cnt_bak = nblist.nbr_cnt.clone() if save_nb else None
        rev_bak = nblist.rev_slot.clone() if (save_nb and nblist.need_rev_slot) else None
        err_bak = nblist.err_buf.clone() if save_nb else None
        gate_bak = nblist.dyn_gate.clone() if save_nb else None
        gcnt_bak = nblist.gate_rebuild_cnt.clone() if save_nb else None
        owned = save_nb and v10 is not None and v10.half_edge
        if owned:
            slot_bak = v10.nbr_slot.clone()
            in_cnt_bak = v10.in_cnt.clone()
        if v10 is not None:
            v10.reserve_epochs(3 * (1 + 4 + 2 * graph_k_fresh + 3 * graph_k_reuse))

        def _restore_static_state_inplace(*, restore_nb: bool = False, restore_efv: bool = False) -> None:
            with torch.no_grad():
                x.copy_(x_bak)
                if x_alt is not None:
                    x_alt.copy_(x_bak)
                v.copy_(v_bak)
                f.copy_(f_bak)
                ke_accum.copy_(ke_bak)
                rng_step_buf.copy_(rng_bak)
                nblist.rebuild_flag.copy_(flag_bak)
                # Keep the latch sticky across all warmup iterations and capture attempts.
                if restore_efv and flag_t is not None:
                    flag_t.copy_(efv_err_bak)
                if restore_nb and save_nb:
                    assert (
                        xref_bak is not None and nbr_bak is not None and cnt_bak is not None
                        and err_bak is not None and gate_bak is not None and gcnt_bak is not None
                    )
                    nblist.x_ref.copy_(xref_bak)
                    nblist.nbr_packed.copy_(nbr_bak)
                    nblist.typed_valid = fast_bak is not None
                    if fast_bak is not None:
                        nblist.nbr_fast.copy_(fast_bak)
                    nblist.nbr_cnt.copy_(cnt_bak)
                    if rev_bak is not None:
                        nblist.rev_slot.copy_(rev_bak)
                    nblist.err_buf.copy_(err_bak)
                    nblist.dyn_gate.copy_(gate_bak)
                    nblist.gate_rebuild_cnt.copy_(gcnt_bak)
                    if owned:
                        v10.nbr_slot.copy_(slot_bak)
                        v10.in_cnt.copy_(in_cnt_bak)
                        nblist.in_slot_err.zero_()
                    nblist.reset_fast_rebuild_state()

        cur_s = _current_stream(device)
        cap_s = _make_side_stream(device)
        capture_error: Optional[str] = None
        try:
            # Strict 6-step single-side-stream capture protocol (03_TORCH_MUSA_MUSAGRAPH_AND_COMPILE):
            # warmup (>=3 iters), state restoration, and capture_begin/end MUST stay on the same cap_s!
            cap_s.wait_stream(cur_s)
            with _stream_context(device, cap_s):
                # Warm up every distinct kernel, parity branch (odd/even k_fresh vs k_reuse),
                # and gated rebuild path 3x on cap_s using a compact 2-segment super prototype
                # (4-6x faster capture warmup than running 3x full S=16 chains eagerly!).
                warmup_super_segs: Optional[Tuple[int, ...]] = None
                if cap_sf:
                    warmup_super_segs = (graph_k_fresh, graph_k_reuse)
                elif cap_sr or cap_sh:
                    warmup_super_segs = (graph_k_reuse, graph_k_reuse)
                for _ in range(3):
                    _restore_static_state_inplace(restore_nb=save_nb)
                    _run_k_steps_eager(1)
                    if graph_k_reuse >= 6:
                        _restore_static_state_inplace()
                        _run_k_steps_eager(4)
                    if graph_k_reuse > 1:
                        _restore_static_state_inplace()
                        _run_k_steps_eager(graph_k_reuse)
                    if (not cap_sf) and (graph_k_fresh > graph_k_reuse):
                        _restore_static_state_inplace()
                        _run_k_steps_eager(graph_k_fresh)
                    if warmup_super_segs is not None:
                        _restore_static_state_inplace(restore_nb=True)
                        _run_super_eager(warmup_super_segs)
                    if can_cap_rebuild:
                        _restore_static_state_inplace(restore_nb=True)
                        nblist.build_body_native_gpu(x, wrap=True)
            cap_s.synchronize()
            _check_efv_err_flag(ctx, "graph_capture_warmup")

            with _stream_context(device, cap_s):
                # Capture 1-step graph on cap_s
                _restore_static_state_inplace(restore_nb=save_nb)
                g1 = _create_device_graph(device)
                g1.capture_begin()
                try:
                    _run_k_steps_eager(1)
                finally:
                    g1.capture_end()
                graph_1_obj = g1

                # Capture 4-step remainder graph (when K_reuse >= 6) to slash single-step host drains
                if graph_k_reuse >= 6:
                    _restore_static_state_inplace()
                    g4 = _create_device_graph(device)
                    g4.capture_begin()
                    try:
                        _run_k_steps_eager(4)
                    finally:
                        g4.capture_end()
                    graph_4_obj = g4

                # Capture reuse-chunk graph (when K_reuse > 1) on the same cap_s
                if graph_k_reuse > 1:
                    _restore_static_state_inplace()
                    gr = _create_device_graph(device)
                    gr.capture_begin()
                    try:
                        _run_k_steps_eager(graph_k_reuse)
                    finally:
                        gr.capture_end()
                    graph_reuse_obj = gr
                else:
                    graph_reuse_obj = g1

                # Capture single-segment fresh graph when super-graph is disabled
                if not cap_sf:
                    if graph_k_fresh > graph_k_reuse:
                        _restore_static_state_inplace()
                        gf = _create_device_graph(device)
                        gf.capture_begin()
                        try:
                            _run_k_steps_eager(graph_k_fresh)
                        finally:
                            gf.capture_end()
                        graph_fresh_obj = gf
                    else:
                        graph_fresh_obj = graph_reuse_obj
                else:
                    graph_fresh_obj = None

                # Capture multi-segment device-gated G_super_reuse, G_super_fresh, & G_super_half
                if cap_sr:
                    _restore_static_state_inplace(restore_nb=True)
                    gsr = _create_device_graph(device)
                    gsr.capture_begin()
                    try:
                        _run_super_eager(seg_lens_reuse)
                    finally:
                        gsr.capture_end()
                    graph_super_reuse_obj = gsr
                if cap_sf:
                    _restore_static_state_inplace(restore_nb=True)
                    gsf = _create_device_graph(device)
                    gsf.capture_begin()
                    try:
                        _run_super_eager(seg_lens_fresh)
                    finally:
                        gsf.capture_end()
                    graph_super_fresh_obj = gsf
                if cap_sh:
                    _restore_static_state_inplace(restore_nb=True)
                    gsh = _create_device_graph(device)
                    gsh.capture_begin()
                    try:
                        _run_super_eager(seg_lens_half)
                    finally:
                        gsh.capture_end()
                    graph_super_half_obj = gsh

                # Capture pure-native neighbor rebuild graph (G_rebuild) on the same cap_s
                if can_cap_rebuild:
                    _restore_static_state_inplace(restore_nb=True)
                    gnb = _create_device_graph(device)
                    gnb.capture_begin()
                    try:
                        nblist.build_body_native_gpu(x, wrap=True)
                    finally:
                        gnb.capture_end()
                    graph_rebuild_obj = gnb

                # Capture pure-native Morton before/after graphs (ATen torch.sort stays outside capture)
                if (
                    use_morton and can_cap_rebuild and morton_scratch is not None
                    and getattr(nblist, "morton_keys", None) is not None
                    and getattr(nblist, "_native_lib", None) is not None
                ):
                    _restore_static_state_inplace(restore_nb=True)
                    if morton_sort_out is None or morton_sort_out[0].shape != nblist.morton_keys.shape:
                        morton_sort_out = (
                            torch.empty_like(nblist.morton_keys),
                            torch.empty_like(perm_to_orig),
                        )

                    def _morton_before() -> None:
                        nblist.wrap_inplace(x)
                        native_morton_keys(nblist._native_lib, x, nblist.inv_cell_gpu, nblist.morton_keys, nblist.n_atoms)

                    def _morton_after() -> None:
                        reorder_state_inplace(
                            morton_sort_out[1],
                            x=x, v=v, f=f, atype_act=atype_act,
                            mass=mass, inv_mass=inv_mass, sqrt_inv_mass=sqrt_inv_mass,
                            perm_to_orig=perm_to_orig, ke_accum=ke_accum,
                            scratch=morton_scratch, nblist=nblist,
                        )
                        nblist.build_body_native_gpu(x, wrap=False, coords_wrapped=True)

                    _morton_before()
                    expected_order = torch.argsort(nblist.morton_keys)
                    torch.sort(nblist.morton_keys, out=morton_sort_out)
                    if torch.equal(expected_order, morton_sort_out[1]):
                        _restore_static_state_inplace(restore_nb=True)
                        gmb = _create_device_graph(device)
                        gmb.capture_begin()
                        try:
                            _morton_before()
                        finally:
                            gmb.capture_end()
                        gma = _create_device_graph(device)
                        gma.capture_begin()
                        try:
                            _morton_after()
                        finally:
                            gma.capture_end()
                        graph_morton_before_obj = gmb
                        graph_morton_after_obj = gma

        except _Pure95Overflow:
            # The latch remains set until the current stream sees the entire
            # side-stream state. Never convert this into an eager fallback.
            pass
        except Exception as exc:
            capture_error = str(exc)
        cur_s.wait_stream(cap_s)
        _sync_device(device)
        # A device error must escape even if a driver exception interrupted warmup.
        try:
            _check_efv_err_flag(ctx, "graph_capture_warmup" if capture_error is not None else "graph_capture")
        except _Pure95Overflow:
            _restore_static_state_inplace(restore_nb=save_nb, restore_efv=False)
            _sync_device(device)
            if capture_error is not None:
                raise RuntimeError(f"Capture error with EFV overflow: {capture_error}")
            raise
        _restore_static_state_inplace(restore_nb=save_nb, restore_efv=True)
        _sync_device(device)
        if capture_error is not None:
            # Graceful fallback to eager GPU stepping if graph capture is unsupported on a specific driver
            print(f"[gpu_md] MUSAGraph capture fallback to eager GPU stepping: {capture_error}", file=sys.stderr)
            graph_super_fresh_obj = None
            graph_super_reuse_obj = None
            graph_super_half_obj = None
            graph_fresh_obj = None
            graph_reuse_obj = None
            graph_4_obj = None
            graph_1_obj = None
            graph_rebuild_obj = None
            graph_morton_before_obj = None
            graph_morton_after_obj = None
            use_graph = False
            use_super_fresh = False
            use_super_reuse = False
            use_super_half = False

    def _maybe_rebuild(allow_morton: bool = True, known_flag: Optional[int] = None, force_eager: bool = False) -> None:
        nonlocal ctx, steps_since_morton, is_fresh_list
        flag = nblist.needs_rebuild() if known_flag is None else int(known_flag)
        if flag == 0:
            return
        if use_morton and allow_morton and morton_period > 0 and steps_since_morton >= morton_period:
            if (not force_eager) and (graph_morton_before_obj is not None) and (graph_morton_after_obj is not None):
                graph_morton_before_obj.replay()
                torch.sort(nblist.morton_keys, out=morton_sort_out)
                graph_morton_after_obj.replay()
                cap_grew = nblist.finish_captured_rebuild(x, nbr_fast=graph_nbr_fast)
            else:
                nblist.wrap_inplace(x)
                order = nblist.compute_morton_order(x)
                reorder_state_inplace(
                    order,
                    x=x, v=v, f=f, atype_act=atype_act,
                    mass=mass, inv_mass=inv_mass, sqrt_inv_mass=sqrt_inv_mass,
                    perm_to_orig=perm_to_orig, ke_accum=ke_accum,
                    scratch=morton_scratch, nblist=nblist,
                )
                cap_grew = nblist.build(x, wrap=False, coords_wrapped=True)
            steps_since_morton = 0
        elif (not force_eager) and (graph_rebuild_obj is not None):
            graph_rebuild_obj.replay()
            cap_grew = nblist.finish_captured_rebuild(x, nbr_fast=graph_nbr_fast)
        else:
            cap_grew = nblist.build(x, wrap=True)
        is_fresh_list = True
        _after_rebuild(cap_grew)

    def _advance_fast_steps(
        n_steps: int, *, allow_morton: bool = True, check_initial: bool = True
    ) -> None:
        """Advance `n_steps` fast non-audit BAOAB steps via dual-tier G_super / two-length MUSAGraph.

        Executes up to `super_segs` segments (up to 256 steps) + in-graph deterministic rebuilds
        inside a single MUSAGraph.replay() with displacement and EFV checks at the chunk
        boundary and exact checkpoint rollback. Always exits with `rebuild_flag == 0`.
        """
        nonlocal steps_since_morton, rollback_count, is_fresh_list
        rem = int(n_steps)
        if rem <= 0:
            return
        _check_efv_err_flag(ctx, "pre_chunk")
        # Consume any pending rebuild before entering the fast loop unless caller guarantees flag==0
        if check_initial:
            _maybe_rebuild(allow_morton=allow_morton)
        while rem > 0:
            is_speculative_super = False
            # A captured front retains the address even after an untyped eager step.
            # Use one eager step until a rebuild has refreshed the captured buffer.
            if use_graph and graph_nbr_fast is not None and (
                    not nblist.typed_valid or nblist.nbr_fast is not graph_nbr_fast):
                k_run, g_run = 1, None
            elif is_fresh_list and graph_super_fresh_obj is not None and rem >= k_super_fresh:
                k_run = k_super_fresh
                g_run = graph_super_fresh_obj
                is_speculative_super = True
            elif graph_super_reuse_obj is not None and rem >= k_super_reuse:
                k_run = k_super_reuse
                g_run = graph_super_reuse_obj
                is_speculative_super = True
            elif graph_super_half_obj is not None and rem >= k_super_half:
                k_run = k_super_half
                g_run = graph_super_half_obj
                is_speculative_super = True
            elif is_fresh_list and (graph_fresh_obj is not None or not use_graph) and rem >= graph_k_fresh and graph_k_fresh > 1:
                k_run = graph_k_fresh
                g_run = graph_fresh_obj
            elif (graph_reuse_obj is not None or not use_graph) and rem >= graph_k_reuse and graph_k_reuse > 1:
                k_run = graph_k_reuse
                g_run = graph_reuse_obj
            elif graph_4_obj is not None and rem >= 4:
                k_run = 4
                g_run = graph_4_obj
            else:
                k_run = 1
                g_run = graph_1_obj

            if v10 is not None:
                v10.reserve_epochs(k_run)
            if g_run is not None:
                g_run.replay()
            else:
                _run_k_steps_eager(k_run)

            try:
                flag = _post_chunk_flag(ctx, nblist, is_speculative_super or k_run > 1)
            except _Pure95Overflow:
                # Roll back before recapture. Warmup itself uses the step checkpoint.
                # Neither the monotone mailbox epoch nor its reservation bound is rewound.
                if is_speculative_super and not super_shadow:
                    raise RuntimeError("Missing WScan super checkpoint")
                if is_speculative_super:
                    lengths = (seg_lens_fresh if g_run is graph_super_fresh_obj else
                               seg_lens_reuse if g_run is graph_super_reuse_obj else seg_lens_half)
                _switch_to_chunk("super" if is_speculative_super else "step" if k_run == 1 else "chunk")
                rollback_count += 1
                x.copy_(x_ckpt)
                v.copy_(v_ckpt)
                f.copy_(f_ckpt)
                ke_accum.copy_(ke_ckpt)
                rng_step_buf.copy_(rng_ckpt)
                if is_speculative_super:
                    for saved, live in super_shadow:
                        live.copy_(saved)
                else:
                    # Plain steps cannot mutate the list, slots or gate.
                    nblist.rebuild_flag.zero_()
                nblist.reset_fast_rebuild_state()
                g_run = None
                if use_graph:
                    _capture_graphs()
                if use_graph or not is_speculative_super:
                    # Selection sees the same rem, freshness, Morton and audit boundaries.
                    continue
                # Driver declined recapture. Finish this exact super segmentation
                # eagerly. The regular displacement and neighbor guards still apply.
                v10.reserve_epochs(k_run)
                _run_super_eager(lengths)
                flag = _post_chunk_flag(ctx, nblist, True)
            if flag >= 2:
                # Deterministic rollback: half-skin crossing (flag=2), speculative nonfinite (3),
                # or in-graph CAP overflow (4). Restore exact pre-chunk checkpoint, unconditionally
                # rebuild eagerly (growing CAP + recapturing if needed), and replay checked singles!
                rollback_count += 1
                x.copy_(x_ckpt)
                v.copy_(v_ckpt)
                f.copy_(f_ckpt)
                ke_accum.copy_(ke_ckpt)
                rng_step_buf.copy_(rng_ckpt)
                nblist.reset_fast_rebuild_state()
                _maybe_rebuild(allow_morton=allow_morton, known_flag=1, force_eager=True)
                for _ in range(k_run):
                    _run_checked_single_step(compute_energy=False, compute_virial=False)
                    _maybe_rebuild(allow_morton=allow_morton)
                _check_efv_err_flag(ctx, "rollback_replay")
                rem -= k_run
                steps_since_morton += k_run
                if use_morton and allow_morton and morton_period > 0 and steps_since_morton >= morton_period:
                    _maybe_rebuild(allow_morton=True, known_flag=1)
            else:
                rem -= k_run
                steps_since_morton += k_run
                if flag == 1:
                    _maybe_rebuild(allow_morton=allow_morton, known_flag=1)
                elif use_morton and allow_morton and morton_period > 0 and steps_since_morton >= morton_period:
                    # Ensure periodic Morton reorder runs even when in-graph gated rebuilds clear flag==1
                    _maybe_rebuild(allow_morton=True, known_flag=1)
                else:
                    is_fresh_list = False

    graphs_released = False

    def _release_graphs() -> None:
        nonlocal graphs_released
        nonlocal graph_super_fresh_obj, graph_super_reuse_obj, graph_super_half_obj
        nonlocal graph_fresh_obj, graph_reuse_obj, graph_4_obj, graph_1_obj, graph_rebuild_obj
        nonlocal graph_morton_before_obj, graph_morton_after_obj
        if graphs_released:
            return
        try:
            _sync_device(device)
        finally:
            graphs_released = True
            graph_super_fresh_obj = graph_super_reuse_obj = graph_super_half_obj = None
            graph_fresh_obj = graph_reuse_obj = graph_4_obj = graph_1_obj = graph_rebuild_obj = None
            graph_morton_before_obj = graph_morton_after_obj = None

    try:
        # Capture multi-step MUSAGraphs before warmup so warmup itself runs at full graph speed
        # and all JIT/graph compilation completes before `ready`!
        _capture_graphs()
        # Refresh backend_label AFTER capture so it reflects actual graph vs eager mode
        backend_label = _fmt_backend_label()

        # 3. Warmup phase (before `ready`)
        if warmup_steps > 0:
            _advance_fast_steps(warmup_steps, allow_morton=True)
        # Guarantee rebuild_flag==0, refresh exact start energy, pre-allocate async GPU audit/window
        # staging buffers, and compute e_start BEFORE `ready` so zero setup overhead leaks into `start -> done`!
        _maybe_rebuild(allow_morton=True)
        # Certification samples real mailbox output, before ready. The usual
        # directed energy evaluation below restores the starting force.
        half_check = None
        if v10 is not None and v10.half_edge and os.environ.get("DPA4C_CERT_HALF_EDGE") == "1":
            while True:
                v10.reserve_epochs(1)
                v10.generate(1)
                v10.step(x, None, 1, 1, final=1)
                sample = f.cpu().numpy()
                try:
                    _check_efv_err_flag(ctx, "half_check")
                    break
                except _Pure95Overflow:
                    _switch_to_chunk("half_check")
                    if use_graph:
                        _capture_graphs()
            sample_red = v10.ctx.red.cpu().numpy()
            half_check = dict(fsum=math.hypot(*(math.fsum(col) for col in sample.T)),
                              fp64_sum=math.hypot(*np.sum(sample, axis=0, dtype=np.float64)))
            # Compare half-edge vs directed on the exact same do_e=0 K2 path (v12_k2_s1_robwdv2_64t_e0).
            engine.compute_efv_inplace(
                ctx, x, atype_act, nblist.nbr_packed, nblist.nbr_cnt, nblist.shifts_gpu,
                f, None, None, compute_energy=False, compute_virial=False,
                rev_slot_i32=(nblist.rev_slot if nblist.need_rev_slot else None),
            )
            half_check["RED_max"] = float(np.abs(sample_red[:, :42] - v10.ctx.red.cpu().numpy()[:, :42]).max())
            half_check["F_rmse"] = float(np.sqrt(np.mean(np.square(sample - f.cpu().numpy()))))
        engine.compute_efv_inplace(
            ctx, x, atype_act, nblist.nbr_packed, nblist.nbr_cnt, nblist.shifts_gpu,
            f, energy_buf, None, compute_energy=True, compute_virial=False,
            rev_slot_i32=(nblist.rev_slot if nblist.need_rev_slot else None),
        )
        n_seg = max(1, audit_windows)
        from .audit_packet import WindowPacket
        packet = WindowPacket(n_atoms, n_seg, use_morton, device)
        mass_orig_np = state.masses.astype(np.float64, copy=False)
        ke_accum.zero_()
        _sync_device(device)
        _check_efv_err_flag(ctx, "warmup")
        pe_start = float(energy_buf.item())
        ke_start, _ = compute_ke_and_temp(v, mass, dof)
        e_start = pe_start + ke_start
        warmup_s = round(time.perf_counter() - t_w0, 4)
        # Refresh backend_label after warmup in case cap_grew recapture fell back to eager
        backend_label = _fmt_backend_label()

        # 4. Emit `ready` and wait for `start` (with optional dynamic `audit_steps`)
        if publisher is not None:
            publisher.reserve_sync()
        emit_proto({
            "event": "ready",
            "mode": "production",
            "backend": backend_label,
            "warmup_steps": warmup_steps,
            "warmup_s": warmup_s,
            "atoms": n_atoms,
            "ensemble": ensemble,
        })

        started, req_audit_steps = wait_start()
        if not started:
            _release_graphs()
            return {"aborted": True}

        if publisher is not None:
            publisher.reserve()
        # 5. Build exact window & dynamic audit schedule (identical to starter/md.sh)
        if req_audit_steps is not None:
            audit_rel_steps = [int(s) for s in req_audit_steps if 2 <= int(s) <= measure_steps]
        else:
            seg_steps = [measure_steps // n_seg] * n_seg
            seg_steps[-1] += measure_steps - sum(seg_steps)
            acc = 0
            audit_rel_steps = []
            for sc in seg_steps:
                acc += sc
                if acc >= 2:
                    audit_rel_steps.append(acc)
        if not audit_rel_steps and measure_steps >= 2:
            audit_rel_steps = [measure_steps]

        win_seg = [measure_steps // n_seg] * n_seg
        win_seg[-1] += measure_steps - sum(win_seg)
        win_ends: List[int] = []
        acc = 0
        for sc in win_seg:
            acc += sc
            win_ends.append(acc)

        # Simulate in time order and stage each shared pair endpoint only once.
        audit_step_set = {s for end in audit_rel_steps for s in (end - 1, end)}
        event_steps = set(win_ends) | audit_step_set
        ordered_events = sorted(s for s in event_steps if 1 <= s <= measure_steps)
        win_end_set = {st: idx for idx, st in enumerate(win_ends)}

        n_audit_events = len(audit_step_set)
        audit_overlap_enabled = (publisher is not None and os.environ.get("DPA4C_AUDIT_OVERLAP", "1") != "0")
        last_audit_step = max(audit_step_set, default=measure_steps) if audit_overlap_enabled else measure_steps
        (win_ke_stage, win_v_stage, win_mass_stage, win_pe_stage, stage_x, stage_v,
         stage_f, stage_perm, stage_pe, stage_vir) = packet.schedule(n_audit_events, last_audit_step, measure_steps)

        step_to_slot: Dict[int, Tuple[int, int]] = {}
        win_meta: List[Tuple[int, int, int, int]] = []
        audit_npz_path = out_dir / "production_audit.npz"

        def _start_archive(frame_host: Dict[str, Any]) -> None:
            _slot_map = dict(step_to_slot)
            _rel_list = list(audit_rel_steps)
            _cell_copy = state.cell.copy()
            _vol_val = float(nblist.volume)
            _symbols_arr = np.array(state.symbols)

            def _build_audit_dict() -> Dict[str, Any]:
                n_out_frames = 2 * len(_rel_list)
                if n_out_frames > 0:
                    raw_x = frame_host["stage_x"]
                    raw_v = frame_host["stage_v"]
                    raw_f = frame_host["stage_f"]
                    raw_perm = frame_host["stage_perm"]
                    raw_pe = frame_host["stage_pe"]
                    raw_vir = frame_host["stage_vir"]

                    steps_arr = np.empty((n_out_frames,), dtype=np.int64)
                    rel_arr = np.empty((n_out_frames,), dtype=np.int64)
                    pair_arr = np.empty((n_out_frames,), dtype=np.int64)
                    pos_arr = np.empty((n_out_frames, n_atoms, 3), dtype=np.float64)
                    vel_arr = np.empty((n_out_frames, n_atoms, 3), dtype=np.float64)
                    frc_arr = np.empty((n_out_frames, n_atoms, 3), dtype=np.float64)
                    box_arr = np.empty((n_out_frames, 3, 3), dtype=np.float64)
                    pe_arr = np.empty((n_out_frames,), dtype=np.float64)
                    str_arr = np.empty((n_out_frames, 3, 3), dtype=np.float64)
                    frames = []
                    for slot in range(n_audit_events):
                        if raw_perm is not None:
                            p_row = raw_perm[slot]
                            x_orig = np.empty((n_atoms, 3), dtype=np.float64)
                            v_orig = np.empty((n_atoms, 3), dtype=np.float64)
                            f_orig = np.empty((n_atoms, 3), dtype=np.float64)
                            x_orig[p_row] = raw_x[slot]
                            v_orig[p_row] = raw_v[slot]
                            f_orig[p_row] = raw_f[slot]
                        else:
                            x_orig = raw_x[slot]
                            v_orig = raw_v[slot]
                            f_orig = raw_f[slot]
                        pe_val = float(raw_pe[slot])
                        stress_gpa = (raw_vir[slot] / _vol_val) * EV_A3_TO_GPA
                        frames.append((x_orig, v_orig, f_orig, pe_val, stress_gpa))

                    out_i = 0
                    for p_idx, s_end in enumerate(_rel_list):
                        for a_rel in (s_end - 1, s_end):
                            slot, cur_abs_a = _slot_map[a_rel]
                            x_orig, v_orig, f_orig, pe_val, stress_gpa = frames[slot]
                            steps_arr[out_i] = cur_abs_a
                            rel_arr[out_i] = a_rel
                            pair_arr[out_i] = p_idx
                            pos_arr[out_i] = x_orig
                            vel_arr[out_i] = v_orig
                            frc_arr[out_i] = f_orig
                            box_arr[out_i] = _cell_copy
                            pe_arr[out_i] = pe_val
                            str_arr[out_i] = stress_gpa
                            out_i += 1
                else:
                    steps_arr = np.empty((0,), dtype=np.int64)
                    rel_arr = np.empty((0,), dtype=np.int64)
                    pair_arr = np.empty((0,), dtype=np.int64)
                    pos_arr = np.empty((0, n_atoms, 3), dtype=np.float64)
                    vel_arr = np.empty((0, n_atoms, 3), dtype=np.float64)
                    frc_arr = np.empty((0, n_atoms, 3), dtype=np.float64)
                    box_arr = np.empty((0, 3, 3), dtype=np.float64)
                    pe_arr = np.empty((0,), dtype=np.float64)
                    str_arr = np.empty((0, 3, 3), dtype=np.float64)

                for name, arr in (
                    ("positions", pos_arr),
                    ("velocities", vel_arr),
                    ("forces", frc_arr),
                    ("cells", box_arr),
                    ("pe_eV", pe_arr),
                    ("stress_GPa", str_arr),
                ):
                    if arr.size > 0 and not np.all(np.isfinite(arr)):
                        raise RuntimeError(f"Non-finite values detected in production_audit.npz field '{name}'")

                return dict(
                    steps=steps_arr,
                    rel_steps=rel_arr,
                    pair_index=pair_arr,
                    positions=pos_arr,
                    velocities=vel_arr,
                    forces=frc_arr,
                    cells=box_arr,
                    pe_eV=pe_arr,
                    stress_GPa=str_arr,
                    symbols=_symbols_arr,
                )

            if publisher is not None:
                if not defer_dir_fsync:
                    raise RuntimeError("paired output needs a final publication barrier")
                publisher.stage_builder(_build_audit_dict)
            else:
                arrays = _build_audit_dict()
                tmp_audit = out_dir / "production_audit.tmp.npz"
                replaced_audit = False
                try:
                    np.savez(str(tmp_audit), **arrays)
                    _fsync_file(tmp_audit)
                    os.replace(tmp_audit, audit_npz_path)
                    replaced_audit = True
                finally:
                    if not replaced_audit:
                        tmp_audit.unlink(missing_ok=True)
                if not defer_dir_fsync:
                    _fsync_dir(out_dir)

        # 6. Timed production execution (zero mid-run audit/window observable D2H downloads;
        # safety-critical displacement-flag checks remain preserved!)
        win_step_count = 0
        cur_rel = 0
        flag_known_zero = True
        t_m0 = time.perf_counter()

        for nxt_rel in ordered_events:
            delta = nxt_rel - cur_rel
            need_virial = nxt_rel in audit_step_set
            need_energy = need_virial or (nxt_rel in win_end_set)

            if delta > 1:
                _advance_fast_steps(delta - 1, allow_morton=True, check_initial=(not flag_known_zero))
                flag_known_zero = True

            if delta >= 1:
                # Consume any pending rebuild before landing step, then run checked single step
                # (which ALSO checks half-skin AFTER drift, BEFORE force evaluation!).
                if not flag_known_zero:
                    _maybe_rebuild(allow_morton=(not need_virial))
                _run_checked_single_step(compute_energy=need_energy, compute_virial=need_virial)
                flag_known_zero = False
                steps_since_morton += 1
                cur_rel = nxt_rel
                win_step_count += delta

            cur_abs = warmup_steps + cur_rel

            if need_virial:
                # Async GPU-to-GPU staging (zero host sync inside the production loop!)
                slot = len(step_to_slot)
                stage_x[slot].copy_(x)
                stage_v[slot].copy_(v)
                stage_f[slot].copy_(f)
                if stage_perm is not None:
                    stage_perm[slot].copy_(perm_to_orig)
                stage_pe[slot].copy_(energy_buf.reshape(()))
                stage_vir[slot].copy_(virial_buf.reshape(3, 3))
                step_to_slot[cur_rel] = (slot, cur_abs)

            if cur_rel in win_end_set:
                # Async GPU-to-GPU staging for exact CPU NumPy FP64 reduction after loop (avoids MUSA f64 mul fallback!)
                w_idx = win_end_set[cur_rel]
                win_ke_stage[w_idx].copy_(ke_accum)
                win_v_stage[w_idx].copy_(v)
                if win_mass_stage is not None:
                    win_mass_stage[w_idx].copy_(mass)
                win_pe_stage[w_idx].copy_(energy_buf.reshape(()))
                ke_accum.zero_()
                win_meta.append((w_idx, cur_abs, cur_rel, win_step_count))
                win_step_count = 0

            # Perform any pending neighbor rebuild AFTER recording current frame (skip after final step!)
            if cur_rel < measure_steps:
                known_flag = None
                if cur_rel == packet.release_step:
                    complete_frames, known_flag = packet.release(ctx, nblist, _check_efv_err_flag)
                    _start_archive(complete_frames)
                _maybe_rebuild(allow_morton=(not need_virial), known_flag=known_flag)
                flag_known_zero = True

        audit_host = packet.final(ctx, nblist, _check_efv_err_flag)
        elapsed_s = time.perf_counter() - t_m0
        if packet.release_step is None:
            _start_archive(audit_host)

        # Unpack bulk-transferred window observables (zero extra D2H syncs!)
        window_records: List[Dict[str, Any]] = []
        pe_end: Optional[float] = None
        ke_end: Optional[float] = None
        if win_meta:
            win_ke_cpu = audit_host["win_ke_stage"]
            win_v_cpu = audit_host["win_v_stage"]
            win_m_cpu = audit_host["win_mass_stage"]
            win_pe_cpu = audit_host["win_pe_stage"]
            dof_f = float(max(int(dof), 1))
            for w_idx, w_abs, w_rel, w_steps in win_meta:
                m_row = win_m_cpu[w_idx] if win_m_cpu is not None else mass_orig_np
                v_row = win_v_cpu[w_idx]
                ke_inst = float(np.sum(0.5 * m_row * np.sum(v_row * v_row, axis=-1))) * AMU_A2_PS2_TO_EV
                t_inst = (2.0 * ke_inst) / (dof_f * KB_EV_PER_K)
                if w_steps > 0:
                    ke_sum_ev = float(np.sum(win_ke_cpu[w_idx])) * AMU_A2_PS2_TO_EV
                    t_mean = (2.0 * ke_sum_ev) / (float(w_steps) * dof_f * KB_EV_PER_K)
                else:
                    t_mean = t_inst
                pe_inst = float(win_pe_cpu[w_idx])
                if not all(np.isfinite(val) for val in (t_mean, t_inst, pe_inst, ke_inst)):
                    raise RuntimeError(
                        f"Non-finite window observables at window={w_idx}, rel_step={w_rel}: "
                        f"mean_temp_K={t_mean}, temp_K={t_inst}, pe_eV={pe_inst}, ke_eV={ke_inst}"
                    )
                window_records.append({
                    "window": w_idx,
                    "step": w_abs,
                    "rel_step": w_rel,
                    "mean_temp_K": float(t_mean),
                    "temp_K": float(t_inst),
                    "raw_running_temp_K": float(t_mean),
                    "pe_eV": float(pe_inst),
                    "etotal_eV": float(pe_inst + ke_inst),
                })
                if w_rel == measure_steps:
                    pe_end = pe_inst
                    ke_end = ke_inst

        if pe_end is None or ke_end is None:
            pe_end = float(energy_buf.item())
            ke_end, _ = compute_ke_and_temp(v, mass, dof)
        e_end = pe_end + ke_end
        if not (np.isfinite(e_start) and np.isfinite(e_end)):
            raise RuntimeError(f"Non-finite total energy: etotal_start_eV={e_start}, etotal_end_eV={e_end}")

        pvram = _peak_mem_mb(device)
        ms_per_step = round(elapsed_s / max(1, measure_steps) * 1000.0, 4)
        # Refresh backend_label after production in case mid-run cap_grew recapture fell back to eager
        backend_label = _fmt_backend_label()
        tot_rebuilds = (
            (nblist.rebuild_count + packet.last_gate_rebuilds)
            if packet.last_gate_rebuilds is not None
            else nblist.total_rebuilds()
        )
        gated_rebuilds = tot_rebuilds - nblist.rebuild_count
        nb_use_cell = bool(nblist.use_cell)
        nb_use_cell_v2 = bool(nblist.use_cell_v2)
        nb_use_unique_image = bool(nblist.use_unique_image)
        nb_need_rev_slot = bool(nblist.need_rev_slot)
        nb_cap = int(nblist.cap)
        half_edge = v10 is not None and v10.half_edge
        nb_half_skin_warnings = int(nblist.half_skin_warnings)

        # Defer MUSAGraph handle release until after `done` is emitted (before teardown/exit)
        # so 7-graph driver teardown latency does not inflate start->done while preserving VRAM->0 hygiene.
        if post_done_hooks is not None:
            post_done_hooks.append(_release_graphs)
        else:
            _release_graphs()

        def _log_production_done() -> None:
            print(
                f"[gpu_md] production done: backend={backend_label} N={n_atoms} cell={nb_use_cell} "
                f"v2={nb_use_cell_v2} uniq={nb_use_unique_image} rev={int(nb_need_rev_slot)} cap={nb_cap} "
                f"r_skin={r_skin:.2f} segs={super_segs if (use_super_fresh or use_super_reuse) else 1} "
                f"Kf={k_super_fresh if use_super_fresh else (graph_k_fresh if use_graph else 0)} "
                f"Kr={k_super_reuse if use_super_reuse else (graph_k_reuse if use_graph else 0)} "
                f"Kh={k_super_half if use_super_half else 0} "
                f"morton={morton_period if use_morton else -1} gamma={gamma_inv_ps:.1f} "
                f"rebuilds={tot_rebuilds} (gated={gated_rebuilds}) "
                f"half_edge={int(half_edge)} tape={int(v10 is not None)} "
                f"rollbacks={rollback_count} ms_per_step={ms_per_step:.4f}",
                file=sys.stderr,
            )

        if post_done_hooks is not None:
            post_done_hooks.append(_log_production_done)
        else:
            _log_production_done()
        return {
            "aborted": False,
            "mode": "production",
            "backend": backend_label,
            "atoms": n_atoms,
            "ensemble": ensemble,
            "temperature_K": temp_K,
            "timestep_ps": dt_ps,
            "warmup_steps": warmup_steps,
            "measure_steps": measure_steps,
            "elapsed_s": round(elapsed_s, 6),
            "ms_per_step": ms_per_step,
            "etotal_start_eV": e_start,
            "etotal_end_eV": e_end,
            "peak_vram_mb": pvram,
            "audit_windows": window_records,
            "audit_rel_steps": audit_rel_steps,
            "neighbor_rebuilds": tot_rebuilds,
            "half_skin_warnings": nb_half_skin_warnings,
            "graph_rollbacks": rollback_count,
            "pure95_fallback": disable_pure95,
            "pure95_retry_at": pure95_retry_at,
            "half_edge": half_edge,
            "mail_cap": (192 if v10.args.mail_ovf else (160 if getattr(v10, "v18_x6", False) else 64)) if half_edge else 0,
            "pack_tj": half_edge and v10.pack_tj,
            "w22_front": v10.args.front_symbol.decode() if v10 and not half_edge and v10.args.front_symbol else None,
            "w22_k3": v10.args.w2_k3.decode() if v10 and not half_edge and v10.args.w2_k3 else None,
            "typed_neighbors": bool(v10 and nblist.typed_valid),
            "fast_rebuild": bool(nblist.use_fast_rebuild),
            "r_skin": round(r_skin, 4),
            "half_edge_check": half_check,
            **({"w2_symbols": [v10.args.front_symbol.decode(), v10.args.w2_k3.decode(),
                               v10.args.w2_gather.decode()]} if half_edge and half_check else {}),
            "rng_tape": v10 is not None,
            "tape_scope": ("seg" if segment_tape else "super") if v10 is not None else None,
            "r_skin_A": r_skin,
            **({"morton_period": morton_period if use_morton else 0,
                "k_reuse": graph_k_reuse, "k_fresh": graph_k_fresh, "rebuild_thresh_A": rebuild_thresh}
               if tune_skin else {}),
            **({"cap_grew": initial_growth or nb_cap != initial_cap}
               if os.getenv("DPA4C_W2_TYPED_2240") != "0" else {}),
            "graph_k": k_super_fresh if use_super_fresh else (graph_k_fresh if use_graph else 0),
            "graph_k_reuse": k_super_reuse if use_super_reuse else (graph_k_reuse if use_graph else 0),
            "super_segs": super_segs if (use_super_fresh or use_super_reuse) else 1,
            "cap": nb_cap,
            "production_audit_path": str(audit_npz_path),
            "archive_staged_step": packet.release_step or measure_steps,
        }
    except BaseException:
        try:
            _release_graphs()
        except BaseException as exc:
            print(f"[gpu_md] graph teardown failed during production error: {exc}", file=sys.stderr)
        raise

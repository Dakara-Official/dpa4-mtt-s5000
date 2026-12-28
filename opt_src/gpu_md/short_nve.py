"""Layer 3 `short_nve` pure-GPU MD engine (Velocity Verlet + dynamic skin rebuild + perturb)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .constants import select_skin_and_graph_k
from .init_state import init_short_nve_lammps_exact
from .integrator import compute_ke_and_temp, make_integrator_params, vv_step1, vv_step2
from .native_md import ensure_native_loaded
from .neighbor import TriclinicNeighborList
from .production import _check_efv_err_flag, _reset_efv_err_flag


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


def _ctx_needs_rev_slot(ctx: Any) -> bool:
    """Return True iff the resolved inference context uses reverse-slot atomic-free K3 (`j23..j26`)."""
    if getattr(ctx, "backend", None) != "cand_musa":
        return False
    impl = getattr(ctx, "_impl_ctx", None)
    return getattr(impl, "jet_cache", 0) in (23, 24, 25, 26)


def run_short_nve(
    engine: Any,
    cfg: Dict[str, Any],
    out_dir: Path,
    device: torch.device,
    emit_proto: Callable[[Dict[str, Any]], None],
    wait_start: Callable[[], Tuple[bool, Optional[List[int]]]],
) -> Dict[str, Any]:
    """Execute Layer 3 `short_nve` completely on GPU with LAMMPS bit-exact step-0 alignment."""
    extxyz_path = Path(cfg["extxyz"])
    temp_K = float(cfg["temperature_K"])
    dt_ps = float(cfg["timestep_ps"])
    measure_steps = int(cfg.get("steps", cfg.get("measure_steps", 256)))
    seed = int(cfg.get("seed", 42))
    perturb = cfg.get("perturb")
    dump_steps_req = sorted(set(int(s) for s in cfg.get("dump_steps", [])))

    _reset_peak_mem(device)
    t_w0 = time.perf_counter()

    # 1. Bit-exact LAMMPS step-0 init (cell lower-triangular rotation + Gaussian velocities)
    state = init_short_nve_lammps_exact(extxyz_path, temp_K, seed, out_dir, cfg)
    n_atoms = len(state.symbols)
    dof = max(3 * n_atoms - 3, 1)

    raw_tids = [engine.type_map.index(s) for s in state.symbols]
    uniq = tuple(sorted(set(raw_tids)))
    t_to_act = {t: i for i, t in enumerate(uniq)}
    atype_act = torch.tensor([t_to_act[t] for t in raw_tids], dtype=torch.int32, device=device).contiguous()

    x = torch.tensor(state.positions, dtype=torch.float64, device=device).contiguous()
    v = torch.tensor(state.velocities, dtype=torch.float64, device=device).contiguous()
    f = torch.zeros((n_atoms, 3), dtype=torch.float64, device=device).contiguous()
    inv_mass_np = 1.0 / state.masses
    mass = torch.tensor(state.masses, dtype=torch.float64, device=device).contiguous()
    inv_mass = torch.tensor(inv_mass_np, dtype=torch.float64, device=device).contiguous()
    energy_buf = torch.zeros((1,), dtype=torch.float64, device=device).contiguous()

    r_skin, _, rebuild_thresh = select_skin_and_graph_k(
        temp_K, float(np.min(state.masses)), dt_ps, n_atoms, mode="short_nve"
    )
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
        gamma_inv_ps=0.0,
        rebuild_thresh=rebuild_thresh,
        half_skin=nblist.half_skin,
        device=device,
    )

    # Check if step-0 positions are strictly in [0, 1)^3 (true after LAMMPS read_data);
    # keep tolerance tight (1e-9) so cell-list minimum-image shifts stay strictly in {-1, 0, +1}.
    frac0 = state.positions @ nblist.inv_cell_np
    need_init_wrap = bool(np.min(frac0) < -1e-9 or np.max(frac0) > 1.0 + 1e-9)
    nblist.build(x, wrap=need_init_wrap)
    if os.environ.get("DPA_MD_TIGHT_CAP", "1") != "0":
        nblist.tighten_cap_initial()

    ctx = engine.prepare_context(n_atoms, uniq, nblist.cap)
    nblist.set_need_rev_slot(_ctx_needs_rev_slot(ctx))
    _impl0 = getattr(ctx, "_impl_ctx", None)
    if _impl0 is not None and hasattr(_impl0, "disable_v18_ltier") and not (nblist.unique_image and nblist.half_edge_ok):
        _impl0.disable_v18_ltier()
    md_native = ensure_native_loaded(device)
    md_tag = "gpu_md_native" if md_native else "gpu_md"
    backend_label = f"{md_tag}_short_nve/{getattr(ctx, 'backend', getattr(engine, 'backend', 'triton'))}"

    # Evaluate exact step-0 forces & potential energy (also warms up native kernels before `ready`)
    _reset_efv_err_flag(ctx)
    engine.compute_efv_inplace(
        ctx, x, atype_act, nblist.nbr_packed, nblist.nbr_cnt, nblist.shifts_gpu,
        f, energy_buf, None, compute_energy=True, compute_virial=False,
        rev_slot_i32=(nblist.rev_slot if nblist.need_rev_slot else None),
    )
    _sync_device(device)
    _check_efv_err_flag(ctx, "short_nve_step_0")
    warmup_s = round(time.perf_counter() - t_w0, 4)

    # 2. Emit `ready` and wait for `start`
    emit_proto({
        "event": "ready",
        "mode": "short_nve",
        "backend": backend_label,
        "warmup_steps": 0,
        "warmup_s": warmup_s,
        "atoms": n_atoms,
        "ensemble": "nve",
    })

    started, _ = wait_start()
    if not started:
        return {"aborted": True}

    # 3. Build target dump schedule matching starter/md.sh exactly
    target_steps = set(dump_steps_req)
    target_steps.add(0)
    target_steps.add(measure_steps)
    perturb_step = int(perturb["at_step"]) if isinstance(perturb, dict) and "at_step" in perturb else None
    if perturb_step is not None:
        target_steps.add(perturb_step)
        if perturb_step + 1 <= measure_steps:
            target_steps.add(perturb_step + 1)
    target_steps = {s for s in target_steps if 0 <= s <= measure_steps}

    d_steps: List[int] = []
    d_pos: List[np.ndarray] = []
    d_vel: List[np.ndarray] = []
    d_frc: List[np.ndarray] = []
    d_box: List[np.ndarray] = []
    d_pe: List[float] = []
    d_ke: List[float] = []
    d_etot: List[float] = []
    d_temp: List[float] = []

    def capture_step(st_val: int) -> Tuple[float, float, float]:
        _sync_device(device)
        _check_efv_err_flag(ctx, f"short_nve_capture_{st_val}")
        pe_val = float(energy_buf.item())
        ke_val, temp_val = compute_ke_and_temp(v, mass, dof)
        etot_val = pe_val + ke_val
        d_steps.append(int(st_val))
        d_pos.append(x.detach().cpu().numpy().astype(np.float64, copy=True))
        d_vel.append(v.detach().cpu().numpy().astype(np.float64, copy=True))
        d_frc.append(f.detach().cpu().numpy().astype(np.float64, copy=True))
        d_box.append(state.cell.copy())
        d_pe.append(pe_val)
        d_ke.append(ke_val)
        d_etot.append(etot_val)
        d_temp.append(temp_val)
        return pe_val, ke_val, etot_val

    pe0 = float(energy_buf.item())
    ke0, _ = compute_ke_and_temp(v, mass, dof)
    e_start = pe0 + ke0

    t_m0 = time.perf_counter()
    if 0 in target_steps:
        capture_step(0)

    for cur_step in range(measure_steps):
        # Exact Layer 3B perturb timing: AFTER capturing `at_step` unperturbed state,
        # apply rigid move + uniform random [-rd, +rd] in box units, keep f unchanged,
        # and let the next step's dynamic skin check trigger a genuine neighbor-list rebuild!
        if perturb_step is not None and cur_step == perturb_step:
            mv = perturb.get("move", [1.15, 0.0, 0.0])
            rd = float(perturb.get("random", 0.08))
            pseed = int(perturb.get("seed", 20261201))
            disp_np = np.zeros((n_atoms, 3), dtype=np.float64)
            disp_np[:, 0] += float(mv[0])
            disp_np[:, 1] += float(mv[1])
            disp_np[:, 2] += float(mv[2])
            if rd > 0.0:
                rng_p = np.random.default_rng(pseed)
                disp_np += rng_p.uniform(-rd, rd, size=(n_atoms, 3))
            x.add_(torch.from_numpy(disp_np).to(device=device, dtype=torch.float64))

        # Velocity Verlet Step 1: v(t+dt/2), x(t+dt)
        vv_step1(x, v, f, inv_mass, params_f64)

        # Every-step dynamic Verlet-skin check (genuine dynamic rebuild on drift or perturb!)
        if nblist.needs_rebuild(x) > 0:
            cap_grew = nblist.build(x, wrap=True)
            if cap_grew:
                _check_efv_err_flag(ctx, "short_nve_pre_cap_grow")
                ctx = engine.prepare_context(n_atoms, uniq, nblist.cap)
                nblist.set_need_rev_slot(_ctx_needs_rev_slot(ctx))
                _impl_g = getattr(ctx, "_impl_ctx", None)
                if _impl_g is not None and hasattr(_impl_g, "disable_v18_ltier") and not (nblist.unique_image and nblist.half_edge_ok):
                    _impl_g.disable_v18_ltier()

        nxt_step = cur_step + 1
        need_e = (nxt_step in target_steps) or (nxt_step == measure_steps)
        engine.compute_efv_inplace(
            ctx, x, atype_act, nblist.nbr_packed, nblist.nbr_cnt, nblist.shifts_gpu,
            f, energy_buf, None, compute_energy=need_e, compute_virial=False,
            rev_slot_i32=(nblist.rev_slot if nblist.need_rev_slot else None),
        )

        # Velocity Verlet Step 2: v(t+dt)
        vv_step2(v, f, inv_mass, params_f64)

        if nxt_step in target_steps:
            capture_step(nxt_step)

    _sync_device(device)
    _check_efv_err_flag(ctx, "short_nve_final")
    elapsed_s = time.perf_counter() - t_m0
    pe_end = float(energy_buf.item())
    ke_end, _ = compute_ke_and_temp(v, mass, dof)
    e_end = pe_end + ke_end

    # 4. Validate finite outputs & atomic write `short_trace.npz` with file + dir fsync
    pos_arr = np.stack(d_pos, axis=0)
    vel_arr = np.stack(d_vel, axis=0)
    frc_arr = np.stack(d_frc, axis=0)
    box_arr = np.stack(d_box, axis=0)
    pe_arr = np.array(d_pe, dtype=np.float64)
    ke_arr = np.array(d_ke, dtype=np.float64)
    etot_arr = np.array(d_etot, dtype=np.float64)
    temp_arr = np.array(d_temp, dtype=np.float64)
    for name, arr in (
        ("positions", pos_arr),
        ("velocities", vel_arr),
        ("forces", frc_arr),
        ("cells", box_arr),
        ("pe_eV", pe_arr),
        ("ke_eV", ke_arr),
        ("etotal_eV", etot_arr),
        ("temp_K", temp_arr),
    ):
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite values detected in short_trace.npz field '{name}'")

    trace_path = out_dir / "short_trace.npz"
    tmp_trace = out_dir / "short_trace.tmp.npz"
    replaced_trace = False
    try:
        np.savez(
            str(tmp_trace),
            steps=np.array(d_steps, dtype=np.int64),
            positions=pos_arr,
            velocities=vel_arr,
            forces=frc_arr,
            cells=box_arr,
            pe_eV=pe_arr,
            ke_eV=ke_arr,
            etotal_eV=etot_arr,
            temp_K=temp_arr,
            symbols=np.array(state.symbols),
        )
        _fsync_file(tmp_trace)
        os.replace(tmp_trace, trace_path)
        replaced_trace = True
    finally:
        if not replaced_trace:
            tmp_trace.unlink(missing_ok=True)
    _fsync_dir(out_dir)

    pvram = _peak_mem_mb(device)
    return {
        "aborted": False,
        "mode": "short_nve",
        "backend": backend_label,
        "atoms": n_atoms,
        "ensemble": "nve",
        "temperature_K": temp_K,
        "timestep_ps": dt_ps,
        "warmup_steps": 0,
        "measure_steps": measure_steps,
        "elapsed_s": round(elapsed_s, 6),
        "ms_per_step": round(elapsed_s / max(1, measure_steps) * 1000.0, 4),
        "etotal_start_eV": e_start,
        "etotal_end_eV": e_end,
        "peak_vram_mb": pvram,
        "audit_windows": [],
        "audit_rel_steps": [],
        "neighbor_rebuilds": nblist.rebuild_count,
        "short_trace_path": str(trace_path),
    }

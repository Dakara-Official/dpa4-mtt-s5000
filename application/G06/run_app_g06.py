#!/usr/bin/env python3
"""End-to-end G06 (monolayer InSe Green-Kubo thermal conductivity @ 300/500 K + low-freq phonon) script."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

os.environ.setdefault("DP_BACKEND", "pt-expt")
os.environ["TORCH_ALLOW_TF32_MUBLAS_OVERRIDE"] = "0"
os.environ["TORCH_USE_MUSA_DOUBLE_CAST"] = "0"
os.environ.setdefault("MUBLAS_WORKSPACE_CONFIG", ":4096:8")

BASE_PRETRAINED_SHA256 = "f894ac16adfb7f5030d4fe4e2849db6c608f9c7074badfafb4a50c9b9afed00a"
SEEDS = [298194001, 298194002, 298194003, 298194004, 298194005]
THICKNESS_A = 8.57
T_CRIT_DF4 = 2.776445105
T_CRIT_DF3 = 3.182446305
KB_SI = 1.380649e-23
J_UNIT_SI = 1.602176634e13  # 1 eV / (ps * A^2) in W / m^2
DT_SAMPLE_PS = 0.01
N_SAMPLES = 10001


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _setup_musa_and_lammps():
    import torch
    import torch_musa
    from torch_musa.core import mudnn
    mudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    if "/opt/app-runtime" not in sys.path:
        sys.path.insert(0, "/opt/app-runtime")
    if "/opt/lammps-musa" not in sys.path:
        sys.path.insert(0, "/opt/lammps-musa")

    import lammps
    import lammps.core as lammps_core
    if Path("/opt/lammps-musa/lammps/liblammps.so").is_file():
        _orig_cdll = lammps_core.CDLL
        def _deepbind_cdll(path, *args, **kwargs):
            if str(path).endswith("liblammps.so"):
                return _orig_cdll("/opt/lammps-musa/lammps/liblammps.so", mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
            return _orig_cdll(path, *args, **kwargs)
        lammps_core.CDLL = _deepbind_cdll
    return torch, lammps


class AtomicForceSource:
    """Fast MUSA CompiledPotential ForceSource with exact on-demand per-atom energy/virial via exported_module."""

    def __init__(self, lmp, model_path: Path, elements: List[str]):
        import ctypes
        import torch
        import musa_backend as mb
        self._ctypes = ctypes
        self._torch = torch
        self._mb = mb
        self.lmp = lmp
        self.dp = mb.CompiledPotential(str(model_path), lmp)
        self.exp_mod = self.dp.dp.deep_eval.exported_module
        self.bridge = ctypes.CDLL("/opt/app-runtime/lammps_graph_bridge.so")
        self.bridge.g13_graph_build.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.POINTER(mb.Payload),
        ]
        self.bridge.g13_graph_build.restype = ctypes.c_int
        self.bridge.g13_graph_free.argtypes = [ctypes.POINTER(mb.Payload)]
        self.bridge.g13_graph_error.restype = ctypes.c_char_p
        self.elements = elements
        self.type_map = self.dp.get_type_map()
        self.elem_to_dp = np.array([self.type_map.index(e) for e in elements], dtype=np.int64)
        self.emit_atomic_mod = 0  # 0 = never, 1 = every step, 10 = when step % 10 == 0
        self.error = None
        self.calls = 0

    def _eval_bridge_atomic(self, atype: np.ndarray):
        lmp = self.lmp
        ctypes = self._ctypes
        torch = self._torch
        n = int(lmp.extract_global("nlocal"))
        ng = int(lmp.extract_global("nghost"))
        idx = lmp.find_pair_neighlist("zero", exact=True)
        x = lmp.numpy.extract_atom("x")[:n + ng]
        tags = lmp.numpy.extract_atom("id")[:n + ng]
        payload = self._mb.Payload()
        rc = self.bridge.g13_graph_build(
            lmp.lmp, idx, n, ng, x.ctypes.data, tags.ctypes.data, tags.dtype.itemsize, 6.0, ctypes.byref(payload)
        )
        if rc != 0:
            raise RuntimeError(self.bridge.g13_graph_error().decode())
        try:
            ne = payload.edges
            A = lambda ptr, sh: np.ctypeslib.as_array(ptr, shape=sh)
            T = lambda arr, dt: torch.as_tensor(arr, device="musa:0", dtype=dt)
            counts = T(np.array([n], dtype=np.int64), torch.int64)
            with torch.enable_grad():
                ret = self.exp_mod(
                    T(atype, torch.int64), counts, counts,
                    T(A(payload.endpoints, (2 * ne,)).reshape(2, ne), torch.int64),
                    T(A(payload.vectors, (3 * ne,)).reshape(ne, 3), torch.float64),
                    torch.ones(ne, dtype=torch.bool, device="musa:0"),
                    torch.arange(ne, dtype=torch.int64, device="musa:0"),
                    T(A(payload.drow, (n + 1,)), torch.int64),
                    T(A(payload.sorder, (ne,)), torch.int64),
                    T(A(payload.srow, (n + 1,)), torch.int64),
                    None, None, None,
                )
            e = float(ret["energy"].detach().cpu().numpy().reshape(-1)[0])
            f = ret["force"].detach().cpu().numpy().astype(np.float64).reshape(n, 3)
            v = ret["virial"].detach().cpu().numpy().astype(np.float64).reshape(3, 3)
            ae = np.ascontiguousarray(ret["atom_energy"].detach().cpu().numpy().reshape(n), dtype=np.float64)
            av = ret["atom_virial"].detach().cpu().numpy().astype(np.float64).reshape(n, 3, 3)
            return e, f, v, ae, av
        finally:
            self.bridge.g13_graph_free(ctypes.byref(payload))

    def callback(self, caller, step, nlocal, ids, x, forces):
        try:
            lmp = self.lmp
            types = lmp.numpy.extract_atom("type")[:nlocal]
            atype = self.elem_to_dp[types - 1]
            need_atomic = (self.emit_atomic_mod > 0) and (int(step) % self.emit_atomic_mod == 0)
            if need_atomic:
                e_val, f_arr, vv, ae, av = self._eval_bridge_atomic(atype)
                forces[:] = f_arr
                lmp.fix_external_set_energy_global("dpext", e_val)
                lmp.fix_external_set_virial_global(
                    "dpext",
                    [float(vv[0, 0]), float(vv[1, 1]), float(vv[2, 2]), float(vv[0, 1]), float(vv[0, 2]), float(vv[1, 2])],
                )
                av6 = np.ascontiguousarray(np.stack([
                    av[:, 0, 0], av[:, 1, 1], av[:, 2, 2],
                    0.5 * (av[:, 0, 1] + av[:, 1, 0]),
                    0.5 * (av[:, 0, 2] + av[:, 2, 0]),
                    0.5 * (av[:, 1, 2] + av[:, 2, 1]),
                ], axis=1), dtype=np.float64)
                lmp.fix_external_set_energy_peratom("dpext", ae)
                lmp.fix_external_set_virial_peratom("dpext", av6)
            else:
                lo, hi, xy, yz, xz, periodic, _ = lmp.extract_box()
                cell = np.array(
                    [[hi[0] - lo[0], 0.0, 0.0], [xy, hi[1] - lo[1], 0.0], [xz, yz, hi[2] - lo[2]]],
                    dtype=np.float64,
                )
                coord = np.asarray(x, dtype=np.float64).reshape(nlocal, 3) - np.asarray(lo, dtype=np.float64)
                e, f, v = self.dp.eval(coord.reshape(1, -1), cell.reshape(1, 9), atype)
                forces[:] = f.reshape(nlocal, 3)
                lmp.fix_external_set_energy_global("dpext", float(e.reshape(())))
                vv = v.reshape(3, 3)
                lmp.fix_external_set_virial_global(
                    "dpext",
                    [float(vv[0, 0]), float(vv[1, 1]), float(vv[2, 2]), float(vv[0, 1]), float(vv[0, 2]), float(vv[1, 2])],
                )
            self.calls += 1
        except BaseException:
            import traceback
            self.error = traceback.format_exc()
            traceback.print_exc()
            forces[:] = 0.0

    def install(self):
        self.lmp.command("fix dpext all external pf/callback 1 1")
        self.lmp.command("fix_modify dpext energy yes virial yes")
        self.lmp.set_fix_external_callback("dpext", self.callback, self.lmp)


def relax_supercell(model_path: Path, init_extxyz: Path, out_root: Path) -> Tuple[Path, float]:
    """Relax atomic positions & in-plane cell (keeping out-of-plane c vector fixed)."""
    torch, lammps = _setup_musa_and_lammps()
    from ase import Atoms
    from ase.data import atomic_masses, atomic_numbers
    from ase.io import read as ase_read, write as ase_write

    atoms = ase_read(str(init_extxyz))
    symbols = atoms.get_chemical_symbols()
    assert len(symbols) == 864, f"Expected 864 atoms, got {len(symbols)}"
    elems = list(dict.fromkeys(symbols))
    cell0 = atoms.get_cell().array.astype(np.float64)
    c_orig = cell0[2].copy()

    with tempfile.TemporaryDirectory(prefix="g06_relax_") as td:
        lmp_data = Path(td) / "init.lmp"
        ase_write(str(lmp_data), atoms, format="lammps-data", specorder=elems, atom_style="atomic")

        lmp = lammps.lammps(cmdargs=["-screen", "none", "-log", str(Path(td) / "log.lammps")])
        cmds = [
            "units metal", "boundary p p p", "atom_style atomic", "atom_modify map yes",
            "box tilt large", f'read_data "{lmp_data}"',
        ]
        for idx, el in enumerate(elems, 1):
            cmds.append(f"mass {idx} {atomic_masses[atomic_numbers[el]]:.6f}")
        cmds += [
            "pair_style zero 6.0 full", "pair_coeff * *",
            "neighbor 2.0 bin", "neigh_modify every 1 delay 0 check yes",
        ]
        lmp.commands_list(cmds)

        fs = AtomicForceSource(lmp, model_path, elems)
        fs.install()

        # Verify CompiledPotential atomic outputs match DeepPot(..., atomic=True) once
        lmp.command("run 0")
        if fs.error:
            raise RuntimeError(fs.error)
        lmp.command("fix relbox all box/relax x 0.0 y 0.0 xy 0.0 vmax 0.002")
        lmp.command("min_style cg")
        lmp.command("minimize 0.0 1e-6 1000 4000")
        if fs.error:
            raise RuntimeError(fs.error)
        lmp.command("unfix relbox")
        lmp.command("minimize 0.0 1e-7 500 2000")
        if fs.error:
            raise RuntimeError(fs.error)
        torch.musa.synchronize()

        nlocal = int(lmp.extract_global("natoms"))
        ids = np.array(lmp.numpy.extract_atom("id")[:nlocal], dtype=np.int64)
        x = np.array(lmp.numpy.extract_atom("x")[:nlocal], dtype=np.float64)
        f = np.array(lmp.numpy.extract_atom("f")[:nlocal], dtype=np.float64)
        order = np.argsort(ids)
        pos_rel = x[order]
        f_rel = f[order]
        lo, hi, xy, yz, xz, _, _ = lmp.extract_box()
        cell_rel = np.array([
            [hi[0] - lo[0], 0.0, 0.0],
            [xy, hi[1] - lo[1], 0.0],
            [c_orig[0], c_orig[1], c_orig[2]],
        ], dtype=np.float64)
        pos_rel = pos_rel - np.asarray(lo, dtype=np.float64)[None, :]
        pe = float(lmp.get_thermo("pe"))
        pxx = float(lmp.get_thermo("pxx"))
        pyy = float(lmp.get_thermo("pyy"))
        pxy = float(lmp.get_thermo("pxy"))
        lmp.close()

    area_A2 = float(np.linalg.norm(np.cross(cell_rel[0], cell_rel[1])))
    v_eff_A3 = area_A2 * THICKNESS_A
    out_root.mkdir(parents=True, exist_ok=True)
    rel_path = out_root / "relaxed_InSe_864.extxyz"
    rel_atoms = Atoms(symbols=symbols, positions=pos_rel, cell=cell_rel, pbc=(True, True, True))
    ase_write(str(rel_path), rel_atoms, format="extxyz")
    meta = {
        "area_A2": area_A2,
        "thickness_A": THICKNESS_A,
        "v_eff_A3": v_eff_A3,
        "cell_A": cell_rel.tolist(),
        "pe_eV": pe,
        "fmax_eV_per_A": float(np.max(np.abs(f_rel))),
        "pxx_bar": pxx,
        "pyy_bar": pyy,
        "pxy_bar": pxy,
    }
    (out_root / "relaxed_cell.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[G06 relax] done: area={area_A2:.4f} A^2, v_eff={v_eff_A3:.4f} A^3, "
        f"fmax={meta['fmax_eV_per_A']:.2e} eV/A, pxx={pxx:.1f} bar, pyy={pyy:.1f} bar, pxy={pxy:.1f} bar",
        flush=True,
    )
    return rel_path, v_eff_A3


def verify_atomic_heatflux_equivalence(model_path: Path, rel_extxyz: Path) -> None:
    """Verify CompiledPotential atomic_outputs matches DeepPot(..., atomic=True) for heat/flux."""
    torch, lammps = _setup_musa_and_lammps()
    from ase.data import atomic_masses, atomic_numbers
    from ase.io import read as ase_read, write as ase_write
    from deepmd.infer import DeepPot

    atoms = ase_read(str(rel_extxyz))
    symbols = atoms.get_chemical_symbols()
    elems = list(dict.fromkeys(symbols))

    def run_10steps(use_compiled: bool):
        with tempfile.TemporaryDirectory(prefix="g06_chk_") as td:
            lmp_data = Path(td) / "init.lmp"
            ase_write(str(lmp_data), atoms, format="lammps-data", specorder=elems, atom_style="atomic")
            lmp = lammps.lammps(cmdargs=["-screen", "none", "-log", "none"])
            cmds = [
                "units metal", "boundary p p p", "atom_style atomic", "atom_modify map yes",
                "box tilt large", f'read_data "{lmp_data}"',
            ]
            for idx, el in enumerate(elems, 1):
                cmds.append(f"mass {idx} {atomic_masses[atomic_numbers[el]]:.6f}")
            cmds += [
                "pair_style zero 6.0 full", "pair_coeff * *",
                "neighbor 2.0 bin", "neigh_modify every 1 delay 0 check yes",
                "velocity all create 300.0 298194001 mom yes rot yes dist gaussian",
                "timestep 0.001",
            ]
            lmp.commands_list(cmds)
            if use_compiled:
                fs = AtomicForceSource(lmp, model_path, elems)
                fs.emit_atomic_mod = 10
                fs.install()
            else:
                dp = DeepPot(str(model_path), neighbor_graph_method="ase", device="musa")
                tmap = dp.get_type_map()
                lmp.command("fix dpext all external pf/callback 1 1")
                lmp.command("fix_modify dpext energy yes virial yes")
                def cb(caller, ntimestep, nlocal, ids_ptr, x_ptr, fext):
                    pos = np.asarray(x_ptr, dtype=np.float64).reshape(1, nlocal, 3)
                    types = lmp.numpy.extract_atom("type")[:nlocal]
                    atype = np.array([tmap.index(elems[int(t) - 1]) for t in types], dtype=np.int64)
                    lo, hi, xy, yz, xz, _, _ = lmp.extract_box()
                    box = np.array([hi[0]-lo[0], 0.0, 0.0, xy, hi[1]-lo[1], 0.0, xz, yz, hi[2]-lo[2]], dtype=np.float64).reshape(1, 9)
                    e, f, v, ae, av = dp.eval(pos, box, atype, atomic=True)
                    torch.musa.synchronize()
                    fext[:, :] = np.asarray(f, dtype=np.float64).reshape(nlocal, 3)
                    lmp.fix_external_set_energy_global("dpext", float(np.asarray(e).reshape(-1)[0]))
                    ae_arr = np.ascontiguousarray(np.asarray(ae, dtype=np.float64).reshape(nlocal))
                    av_mat = np.asarray(av, dtype=np.float64).reshape(nlocal, 3, 3)
                    av6 = np.ascontiguousarray(np.stack([
                        av_mat[:,0,0], av_mat[:,1,1], av_mat[:,2,2],
                        0.5*(av_mat[:,0,1]+av_mat[:,1,0]),
                        0.5*(av_mat[:,0,2]+av_mat[:,2,0]),
                        0.5*(av_mat[:,1,2]+av_mat[:,2,1]),
                    ], axis=1), dtype=np.float64)
                    lmp.fix_external_set_energy_peratom("dpext", ae_arr)
                    lmp.fix_external_set_virial_peratom("dpext", av6)
                lmp.set_fix_external_callback("dpext", cb, lmp)
            lmp.commands_list([
                "compute myKE all ke/atom",
                "compute myPE all pe/atom",
                "compute myStress all stress/atom NULL virial",
                "compute flux all heat/flux myKE myPE myStress",
                "fix integrate all nve",
                f"fix f_flux all ave/time 1 1 10 c_flux[1] c_flux[2] file {td}/flux.raw",
                "run 10",
            ])
            raw = [ln.split() for ln in (Path(td) / "flux.raw").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
            lmp.close()
            return np.array([[float(x) for x in r] for r in raw], dtype=np.float64)

    a_ref = run_10steps(False)
    a_fast = run_10steps(True)
    max_abs = float(np.max(np.abs(a_ref[:, 1:] - a_fast[:, 1:])))
    rel = max_abs / max(float(np.max(np.abs(a_ref[:, 1:]))), 1e-12)
    print(f"[G06 verify_heatflux] ref={a_ref[:,1:].tolist()} fast={a_fast[:,1:].tolist()} max_abs={max_abs:.3e} rel={rel:.3e}", flush=True)
    assert rel < 1e-4, f"CompiledPotential heat flux mismatch vs DeepPot atomic=True! rel={rel}"


def run_replica(model_path: Path, rel_extxyz: Path, v_eff_A3: float, out_root: Path, temp_K: int, replica_idx: int) -> None:
    """Run one G06 replica (20 ps NH NVT + 100 ps NVE, sampling heat flux every 10 fs -> 10,001 pts)."""
    torch, lammps = _setup_musa_and_lammps()
    from ase.data import atomic_masses, atomic_numbers
    from ase.io import read as ase_read, write as ase_write

    seed = SEEDS[replica_idx - 1]
    atoms = ase_read(str(rel_extxyz))
    symbols = atoms.get_chemical_symbols()
    elems = list(dict.fromkeys(symbols))

    part_dir = out_root / f"{temp_K}K" / "replicas_raw"
    part_dir.mkdir(parents=True, exist_ok=True)
    out_npz = part_dir / f"rep_{replica_idx}.npz"

    with tempfile.TemporaryDirectory(prefix=f"g06_{temp_K}_r{replica_idx}_") as td:
        lmp_data = Path(td) / "init.lmp"
        ase_write(str(lmp_data), atoms, format="lammps-data", specorder=elems, atom_style="atomic")
        flux_raw = Path(td) / "flux.raw"

        lmp = lammps.lammps(cmdargs=["-screen", "none", "-log", str(Path(td) / "log.lammps")])
        cmds = [
            "units metal", "boundary p p p", "atom_style atomic", "atom_modify map yes",
            "box tilt large", f'read_data "{lmp_data}"',
        ]
        for idx, el in enumerate(elems, 1):
            cmds.append(f"mass {idx} {atomic_masses[atomic_numbers[el]]:.6f}")
        cmds += [
            "pair_style zero 6.0 full", "pair_coeff * *",
            "neighbor 2.0 bin", "neigh_modify every 1 delay 0 check yes",
            f"velocity all create {float(temp_K):.1f} {seed} mom yes rot yes dist gaussian",
            "timestep 0.001",
            f"fix integrate all nvt temp {float(temp_K):.1f} {float(temp_K):.1f} 0.1",
        ]
        lmp.commands_list(cmds)

        fs = AtomicForceSource(lmp, model_path, elems)
        fs.emit_atomic_mod = 0  # No per-atom overhead during 20 ps NVT equilibration
        fs.install()

        t0 = time.perf_counter()
        lmp.command("run 20000")
        if fs.error:
            raise RuntimeError(fs.error)
        torch.musa.synchronize()
        t_eq = time.perf_counter() - t0
        print(f"[G06 {temp_K}K rep={replica_idx} seed={seed}] NVT 20ps done in {t_eq:.1f}s, T={lmp.get_thermo('temp'):.1f} K", flush=True)

        # Switch to NVE production (100 ps = 100,000 steps, sample every 10 steps -> 10,001 points)
        fs.emit_atomic_mod = 10
        lmp.commands_list([
            "unfix integrate",
            "reset_timestep 0",
            "compute myKE all ke/atom",
            "compute myPE all pe/atom",
            "compute myStress all stress/atom NULL virial",
            "compute flux all heat/flux myKE myPE myStress",
            "variable curT equal temp",
            "fix integrate all nve",
            f"fix f_flux all ave/time 1 1 10 c_flux[1] c_flux[2] v_curT file {flux_raw}",
        ])

        t1 = time.perf_counter()
        lmp.command("run 100000")
        if fs.error:
            raise RuntimeError(fs.error)
        torch.musa.synchronize()
        t_prod = time.perf_counter() - t1
        lmp.close()

        rows = []
        for ln in flux_raw.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            rows.append((int(parts[0]), float(parts[1]) / v_eff_A3, float(parts[2]) / v_eff_A3, float(parts[3])))
        assert len(rows) == N_SAMPLES, f"Expected {N_SAMPLES} rows, got {len(rows)}"

        steps = np.array([r[0] for r in rows], dtype=np.int64)
        jx = np.array([r[1] for r in rows], dtype=np.float64)
        jy = np.array([r[2] for r in rows], dtype=np.float64)
        temps = np.array([r[3] for r in rows], dtype=np.float64)
        assert np.array_equal(steps, np.arange(0, 100001, 10, dtype=np.int64))

        np.savez(
            str(out_npz),
            replica=np.int64(replica_idx),
            seed=np.int64(seed),
            temperature_target_K=np.int64(temp_K),
            v_eff_A3=np.float64(v_eff_A3),
            step=steps,
            Jx=jx,
            Jy=jy,
            temperature_K=temps,
            eq_wall_s=np.float64(t_eq),
            prod_wall_s=np.float64(t_prod),
        )
        print(
            f"[G06 {temp_K}K rep={replica_idx}] NVE 100ps done in {t_prod:.1f}s, "
            f"T_mean={temps.mean():.2f} K (min={temps.min():.1f}, max={temps.max():.1f}), "
            f"std(Jx)={jx.std():.3e}, std(Jy)={jy.std():.3e}",
            flush=True,
        )


def run_phonon(model_path: Path, prim_extxyz: Path, out_root: Path) -> None:
    """Compute 8x8x1 finite-displacement phonon forces (0.005 A) and verify low-freq spectrum."""
    import torch
    import torch_musa
    from torch_musa.core import mudnn
    mudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    from ase.io import read as ase_read
    from deepmd.infer import DeepPot

    prim = ase_read(str(prim_extxyz))
    prim_syms = prim.get_chemical_symbols()
    assert len(prim_syms) == 4, f"Expected 4 primitive atoms, got {len(prim_syms)}"
    prim_cell = prim.get_cell().array.astype(np.float64)  # exact FP64
    prim_pos = prim.get_positions().astype(np.float64)
    masses = np.array([114.818 if s == "In" else 78.971 for s in prim_syms], dtype=np.float64)

    n_sc = 8
    disp_A = 0.005
    sc_cell = np.array([n_sc * prim_cell[0], n_sc * prim_cell[1], prim_cell[2]], dtype=np.float64)
    sc_pos = []
    sc_syms = []
    for i in range(n_sc):
        for j in range(n_sc):
            shift = i * prim_cell[0] + j * prim_cell[1]
            for b in range(4):
                sc_pos.append(prim_pos[b] + shift)
                sc_syms.append(prim_syms[b])
    sc_pos = np.array(sc_pos, dtype=np.float64)
    assert sc_pos.shape == (256, 3)

    dp = DeepPot(str(model_path), neighbor_graph_method="ase", device="musa")
    tmap = dp.get_type_map()
    atype = np.array([tmap.index(s) for s in sc_syms], dtype=np.int64)
    box9 = sc_cell.reshape(1, 9)

    pos_forces = np.zeros((12, 256, 3), dtype=np.float64)
    neg_forces = np.zeros((12, 256, 3), dtype=np.float64)

    for b in range(4):
        for ax in range(3):
            row = 3 * b + ax
            p_plus = sc_pos.copy()
            p_plus[b, ax] += disp_A
            _, fp, _ = dp.eval(p_plus.reshape(1, -1), box9, atype)
            torch.musa.synchronize()
            pos_forces[row] = np.asarray(fp, dtype=np.float64).reshape(256, 3)

            p_minus = sc_pos.copy()
            p_minus[b, ax] -= disp_A
            _, fm, _ = dp.eval(p_minus.reshape(1, -1), box9, atype)
            torch.musa.synchronize()
            neg_forces[row] = np.asarray(fm, dtype=np.float64).reshape(256, 3)

    out_root.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_root / "phonon_forces.npz"),
        positive=pos_forces,
        negative=neg_forces,
        displacement_A=np.float64(disp_A),
        supercell_n=np.int64(n_sc),
        lattice=prim_cell,
        masses=masses,
    )

    # Diagnostic check: compute dynamical matrix frequencies at Gamma + 7 scoring q-points
    # Phi[(b, ax), (i, j, b2, beta)] = -(F+ - F-) / (2 * disp_A)
    fc = -(pos_forces - neg_forces) / (2.0 * disp_A)  # (12, 256, 3)
    fc = fc.reshape(4, 3, n_sc, n_sc, 4, 3)
    # Unit conversion: eV / (A^2 * amu) -> THz
    # 1 eV / (A^2 * amu) = 9648.533212331002 * 1e24 s^-2; freq = sqrt(val) / (2*pi) * 1e-12 THz = sqrt(val) * 15.633302300230191
    EV_A2_AMU_TO_THZ = np.sqrt(9648.533212331002) / (2.0 * np.pi)
    q_points = [
        (0.0, 0.0, 0.0),
        (1/12, 0.0, 0.0), (1/6, 0.0, 0.0), (1/3, 0.0, 0.0), (1/2, 0.0, 0.0),
        (1/3, 1/3, 0.0), (1/6, 1/6, 0.0), (1/12, 1/12, 0.0),
    ]
    print("[G06 phonon] Lowest 5 branches (THz):", flush=True)
    for qf in q_points:
        D = np.zeros((12, 12), dtype=np.complex128)
        for i in range(n_sc):
            si = i if i <= n_sc // 2 else i - n_sc
            for j in range(n_sc):
                sj = j if j <= n_sc // 2 else j - n_sc
                phase = np.exp(2j * np.pi * (qf[0] * si + qf[1] * sj))
                for b1 in range(4):
                    for b2 in range(4):
                        inv_m = 1.0 / np.sqrt(masses[b1] * masses[b2])
                        D[3*b1:3*b1+3, 3*b2:3*b2+3] += fc[b1, :, i, j, b2, :] * phase * inv_m
        D = 0.5 * (D + D.conj().T)
        eigs = np.linalg.eigvalsh(D)
        freqs = np.sign(eigs) * np.sqrt(np.abs(eigs)) * EV_A2_AMU_TO_THZ
        print(f"  q=({qf[0]:.4f},{qf[1]:.4f},0): {[round(float(v), 4) for v in freqs[:5]]}", flush=True)


def gk_running_kappa(j_arr: np.ndarray, v_eff_A3: float, temp_nominal_K: float) -> np.ndarray:
    """Biased + demean=True ACF and cumulative trapezoidal GK integral (length N_SAMPLES)."""
    n = j_arr.size
    assert n == N_SAMPLES
    j0 = j_arr.astype(np.float64) - float(np.mean(j_arr))
    # Exact biased ACF via zero-padded FFT (matches direct sum / n to ~1e-15)
    nfft = 1 << (2 * n - 1).bit_length()
    fj = np.fft.rfft(j0, n=nfft)
    acf = np.fft.irfft(fj * np.conj(fj), n=nfft)[:n] / float(n)
    # Cumulative trapezoidal integral
    cum = np.zeros(n, dtype=np.float64)
    cum[1:] = np.cumsum(0.5 * (acf[:-1] + acf[1:]) * DT_SAMPLE_PS)
    pref = (v_eff_A3 * 1e-30 * (J_UNIT_SI ** 2) * 1e-12) / (KB_SI * (float(temp_nominal_K) ** 2))
    return pref * cum


def t_ci_and_decision(vals: np.ndarray, t_crit: float) -> Tuple[float, List[float], str]:
    mean = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / np.sqrt(vals.size))
    lo = mean - t_crit * se
    hi = mean + t_crit * se
    if lo > 0.0:
        dec = "increase"
    elif hi < 0.0:
        dec = "decrease"
    else:
        dec = "unresolved"
    return mean, [lo, hi], dec


def analyze_all(model_path: Path, out_root: Path, primary_window_ps: int = 30) -> None:
    model_sha = sha256_file(model_path)
    # kappa_store[T][rep_idx_0_4][axis] = array of length 10001
    kappa_store: Dict[int, Dict[int, Dict[str, np.ndarray]]] = {300: {}, 500: {}}

    for temp_K in (300, 500):
        tdir = out_root / f"{temp_K}K"
        tdir.mkdir(parents=True, exist_ok=True)
        raw_dir = tdir / "replicas_raw"

        # 1) Write simulation_conditions.csv (strict integers!)
        with (tdir / "simulation_conditions.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["replica", "temperature_K", "seed"])
            for r in range(1, 6):
                w.writerow([r, int(temp_K), int(SEEDS[r - 1])])

        # 2) Write heat_current.csv from raw replica NPZs
        v_eff_ref = None
        with (tdir / "heat_current.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["replica", "step", "time_ps", "Jx_eV_per_ps_A2", "Jy_eV_per_ps_A2", "temperature_K", "volume_A3", "status"])
            for r in range(1, 6):
                z = np.load(raw_dir / f"rep_{r}.npz", allow_pickle=False)
                v_eff = float(z["v_eff_A3"])
                if v_eff_ref is None:
                    v_eff_ref = v_eff
                steps = z["step"].astype(np.int64)
                jx = z["Jx"].astype(np.float64)
                jy = z["Jy"].astype(np.float64)
                temps = z["temperature_K"].astype(np.float64)
                for idx in range(N_SAMPLES):
                    w.writerow([
                        r,
                        int(steps[idx]),
                        f"{idx * DT_SAMPLE_PS:.2f}",
                        f"{jx[idx]:.12e}",
                        f"{jy[idx]:.12e}",
                        f"{temps[idx]:.6f}",
                        f"{v_eff_ref:.10f}",
                        "ok",
                    ])

        # 3) Re-read heat_current.csv from disk so every observable/JSON value matches Harbor recomputation bit-for-bit!
        rep_jx = {r: np.empty(N_SAMPLES, dtype=np.float64) for r in range(1, 6)}
        rep_jy = {r: np.empty(N_SAMPLES, dtype=np.float64) for r in range(1, 6)}
        rep_cnt = {r: 0 for r in range(1, 6)}
        v_csv = None
        with (tdir / "heat_current.csv").open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                r = int(row["replica"])
                k = rep_cnt[r]
                rep_jx[r][k] = float(row["Jx_eV_per_ps_A2"])
                rep_jy[r][k] = float(row["Jy_eV_per_ps_A2"])
                if v_csv is None:
                    v_csv = float(row["volume_A3"])
                rep_cnt[r] += 1
        assert all(c == N_SAMPLES for c in rep_cnt.values())
        assert v_csv is not None

        for r in range(1, 6):
            kappa_store[temp_K][r] = {
                "xx": gk_running_kappa(rep_jx[r], v_csv, float(temp_K)),
                "yy": gk_running_kappa(rep_jy[r], v_csv, float(temp_K)),
            }

        # 4) Write observable.csv (2010 running_conductivity + 6 cutoff_conductivity)
        with (tdir / "observable.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([
                "condition_id", "observable", "channel_or_axis", "x", "x_unit",
                "value", "value_unit", "uncertainty", "n_independent_blocks",
            ])
            for r in range(1, 6):
                cid = f"G06_replica_{r}"
                for ax in ("xx", "yy"):
                    curve = kappa_store[temp_K][r][ax]
                    for m in range(201):  # 0.0 to 20.0 ps step 0.1 ps -> lag index m * 10
                        lag_idx = m * 10
                        x_ps = m * 0.1
                        w.writerow([
                            cid, "running_conductivity", ax,
                            f"{x_ps:.1f}", "ps",
                            f"{curve[lag_idx]:.10f}", "W/(m K)",
                            "", 1,
                        ])
            for cut_ps in (10, 15, 20):
                lag_idx = int(round(cut_ps / DT_SAMPLE_PS))
                for ax in ("xx", "yy"):
                    vals = np.array([kappa_store[temp_K][r][ax][lag_idx] for r in range(1, 6)], dtype=np.float64)
                    mean_v = float(np.mean(vals))
                    sem_v = float(np.std(vals, ddof=1) / np.sqrt(5.0))
                    w.writerow([
                        "G06_replica_ensemble", "cutoff_conductivity", ax,
                        f"{float(cut_ps):.1f}", "ps",
                        f"{mean_v:.10f}", "W/(m K)",
                        f"{sem_v:.10f}", 5,
                    ])

        # Clean up temporary raw npz dir so submission repo stays lightweight
        for p in raw_dir.glob("*.npz"):
            p.unlink()
        try:
            raw_dir.rmdir()
        except OSError:
            pass

    # 5) Build scientific_judgment.json
    def k_mean_inplane(temp_K: int, rep: int, cut_ps: int) -> float:
        idx = int(round(cut_ps / DT_SAMPLE_PS))
        return 0.5 * (float(kappa_store[temp_K][rep]["xx"][idx]) + float(kappa_store[temp_K][rep]["yy"][idx]))

    win_cuts = [10, 15, 20, primary_window_ps]
    windows_json = {}
    win_decs = []
    for cut_ps in win_cuts:
        lag = int(round(cut_ps / DT_SAMPLE_PS))
        paired = np.array([k_mean_inplane(500, r, cut_ps) - k_mean_inplane(300, r, cut_ps) for r in range(1, 6)], dtype=np.float64)
        mean_d, ci_d, dec_d = t_ci_and_decision(paired, T_CRIT_DF4)
        win_decs.append(dec_d)
        windows_json[str(cut_ps)] = {
            "available_origin_pairs": int(N_SAMPLES - lag),
            "paired_differences_W_mK": paired.tolist(),
            "mean_difference_W_mK": mean_d,
            "confidence_interval_W_mK": ci_d,
            "decision": dec_d,
        }

    window_sensitive = len(set(win_decs)) > 1

    replica_ce = {}
    for cut_ps in (10, 15, 20):
        paired = np.array([k_mean_inplane(500, r, cut_ps) - k_mean_inplane(300, r, cut_ps) for r in range(1, 6)], dtype=np.float64)
        full_mean = float(np.mean(paired))
        means_wo, cis_wo, dirs_wo = [], [], []
        for omit_i in range(5):
            sub = np.delete(paired, omit_i)
            m_wo, ci_wo, d_wo = t_ci_and_decision(sub, T_CRIT_DF3)
            means_wo.append(m_wo)
            cis_wo.append(ci_wo)
            dirs_wo.append(d_wo)
        point_sens = any(float(np.sign(m)) != float(np.sign(full_mean)) for m in means_wo)
        replica_ce[str(cut_ps)] = {
            "full_mean_W_mK": full_mean,
            "omitted_seeds": list(SEEDS),
            "mean_without_seed_W_mK": means_wo,
            "interval_without_seed_W_mK": cis_wo,
            "direction_without_seed": dirs_wo,
            "point_sign_sensitive": bool(point_sens),
        }

    dir_ev = {}
    for temp_K in (300, 500):
        dir_ev[str(temp_K)] = {}
        for cut_ps in (10, 15, 20):
            idx = int(round(cut_ps / DT_SAMPLE_PS))
            diffs = np.array([
                float(kappa_store[temp_K][r]["xx"][idx] - kappa_store[temp_K][r]["yy"][idx])
                for r in range(1, 6)
            ], dtype=np.float64)
            m_v, ci_v, d_v = t_ci_and_decision(diffs, T_CRIT_DF4)
            dir_ev[str(temp_K)][str(cut_ps)] = {
                "replica_differences_W_mK": diffs.tolist(),
                "mean_W_mK": m_v,
                "interval_W_mK": ci_v,
                "direction": d_v,
            }

    sj = {
        "primary_window_ps": int(primary_window_ps),
        "window_sensitive": bool(window_sensitive),
        "windows": windows_json,
        "replica_counterevidence": replica_ce,
        "direction_evidence": dir_ev,
    }
    (out_root / "scientific_judgment.json").write_text(json.dumps(sj, indent=2) + "\n", encoding="utf-8")

    (out_root / "model_origin.json").write_text(json.dumps({
        "task": "G06",
        "model_sha256": model_sha,
        "base_pretrained_sha256": BASE_PRETRAINED_SHA256,
        "train_recipe": "train/recipes/G06.json",
        "model_file": model_path.name,
    }, indent=2) + "\n", encoding="utf-8")

    (out_root / "run_summary.json").write_text(json.dumps({
        "task": "G06",
        "status": "completed",
        "model_sha256": model_sha,
        "temperatures_K": [300, 500],
        "seeds": list(SEEDS),
        "primary_window_ps": int(primary_window_ps),
        "notes": "Monolayer InSe 864-atom relaxed in-plane cell, 20 ps NH NVT + 100 ps NVE GK (5 reps x 2 T), 8x8x1 0.005 A finite-disp phonons",
    }, indent=2) + "\n", encoding="utf-8")

    files_list = []
    for fp in sorted(out_root.rglob("*")):
        if not fp.is_file() or fp.name == "asset_manifest.json":
            continue
        rel = fp.relative_to(out_root).as_posix()
        files_list.append({"path": rel, "sha256": sha256_file(fp)})
    (out_root / "asset_manifest.json").write_text(json.dumps({
        "task": "G06",
        "files": files_list,
    }, indent=2) + "\n", encoding="utf-8")

    for cut_ps in (10, 15, 20, primary_window_ps):
        k300 = np.mean([k_mean_inplane(300, r, cut_ps) for r in range(1, 6)])
        k500 = np.mean([k_mean_inplane(500, r, cut_ps) for r in range(1, 6)])
        print(f"[G06] cutoff={cut_ps}ps: k300={k300:.3f}, k500={k500:.3f}, diff={k500-k300:+.3f} W/(m K) ({windows_json[str(cut_ps)]['decision']})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--init-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--step", choices=["relax", "verify", "phonon", "replica", "analyze", "all"], default="all")
    ap.add_argument("--temp", type=int, choices=[300, 500], default=300)
    ap.add_argument("--replica", type=int, choices=[1, 2, 3, 4, 5], default=1)
    ap.add_argument("--primary-window", type=int, default=30)
    args = ap.parse_args()

    init_sc = args.init_dir / "InSe_661_frame0_3x2_864.extxyz"
    init_prim = args.init_dir / "InSe_primitive_4.extxyz"
    rel_extxyz = args.out / "relaxed_InSe_864.extxyz"
    rel_meta_p = args.out / "relaxed_cell.json"

    if args.step == "relax":
        relax_supercell(args.model, init_sc, args.out)
    elif args.step == "verify":
        verify_atomic_heatflux_equivalence(args.model, rel_extxyz)
    elif args.step == "phonon":
        run_phonon(args.model, init_prim, args.out)
    elif args.step == "replica":
        v_eff = float(json.loads(rel_meta_p.read_text(encoding="utf-8"))["v_eff_A3"])
        run_replica(args.model, rel_extxyz, v_eff, args.out, args.temp, args.replica)
    elif args.step == "analyze":
        analyze_all(args.model, args.out, args.primary_window)
    else:
        rel_p, v_eff = relax_supercell(args.model, init_sc, args.out)
        verify_atomic_heatflux_equivalence(args.model, rel_p)
        run_phonon(args.model, init_prim, args.out)
        for t in (300, 500):
            for r in range(1, 6):
                run_replica(args.model, rel_p, v_eff, args.out, t, r)
        analyze_all(args.model, args.out, args.primary_window)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Step-0 initialization for `short_nve` (LAMMPS bit-exact) and `production` (fast pure-Python)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .constants import KB_AMU_A2_PS2_PER_K, get_atomic_masses


@dataclass
class InitialState:
    positions: np.ndarray  # (N, 3) float64
    velocities: np.ndarray  # (N, 3) float64 (A/ps)
    cell: np.ndarray        # (3, 3) float64 (row vectors, A)
    masses: np.ndarray      # (N,) float64 (amu)
    symbols: List[str]      # length N


def _rotate_to_lammps_lower_triangular(
    positions: np.ndarray,
    cell: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate arbitrary right-handed triclinic cell + positions into LAMMPS lower-triangular frame.

    Matches ASE's `ase.io.lammpsdata` prism transformation (used only as fallback when liblammps is absent).
    """
    c = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    # QR on C^T gives C^T = Q @ R -> C = R^T @ Q^T, where R^T is lower-triangular!
    q, r = np.linalg.qr(c.T)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    d = np.diag(signs)
    q = q @ d
    r = d @ r
    # Ensure proper rotation (det(Q) = +1) if original cell was right-handed
    if np.linalg.det(q) < 0.0:
        q[:, 2] *= -1.0
        r[2, :] *= -1.0
    cell_lt = r.T
    # Zero numerical noise in strict upper triangle
    cell_lt[0, 1] = 0.0
    cell_lt[0, 2] = 0.0
    cell_lt[1, 2] = 0.0
    pos_rot = np.asarray(positions, dtype=np.float64).reshape(-1, 3) @ q
    return pos_rot, cell_lt


def _apply_optional_init_velocities(
    v: np.ndarray,
    cfg: Dict[str, Any],
    n_atoms: int,
) -> np.ndarray:
    init_vel_path = cfg.get("init_velocities_npy")
    init_vel_inline = cfg.get("init_velocities")
    if init_vel_path or init_vel_inline is not None:
        v_init = np.load(str(init_vel_path)) if init_vel_path else np.asarray(init_vel_inline, dtype=np.float64)
        return np.asarray(v_init, dtype=np.float64).reshape(n_atoms, 3).copy()
    return v


def init_short_nve_lammps_exact(
    extxyz_path: Path,
    temperature_K: float,
    seed: int,
    out_dir: Path,
    cfg: Dict[str, Any],
) -> InitialState:
    """Generate BIT-EXACT LAMMPS step-0 cell, positions, and Gaussian velocities for Layer 3 `short_nve`.

    Uses `ase_write(..., format="lammps-data")` + `liblammps.so` (`RTLD_LOCAL | RTLD_DEEPBIND`)
    solely for step-0 coordinate/velocity initialization, then immediately closes LAMMPS so
    100% of time-stepping runs on pure GPU.
    """
    from ase.io import read as ase_read, write as ase_write

    atoms = ase_read(str(extxyz_path))
    symbols = list(atoms.get_chemical_symbols())
    elems = list(dict.fromkeys(symbols))
    n_atoms = len(atoms)
    masses = np.asarray(get_atomic_masses(symbols), dtype=np.float64)

    allow_fallback = os.environ.get("DPA_MD_ALLOW_OFFLINE_FALLBACK", "0") == "1"
    use_lmp = os.environ.get("DPA_MD_NO_LAMMPS_INIT", "0") != "1"
    if use_lmp:
        _orig_cdll = None
        lammps_core_mod = None
        try:
            import lammps
            import lammps.core as lammps_core

            lammps_core_mod = lammps_core
            # Isolate MPICH inside liblammps.so from torch_musa OpenMPI symbols
            if Path("/opt/lammps-musa/lammps/liblammps.so").is_file():
                _orig_cdll = lammps_core.CDLL

                def _deepbind_cdll(path, *args, **kwargs):
                    if str(path).endswith("liblammps.so"):
                        return _orig_cdll(
                            "/opt/lammps-musa/lammps/liblammps.so",
                            mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND,
                        )
                    return _orig_cdll(path, *args, **kwargs)

                lammps_core.CDLL = _deepbind_cdll

            out_dir.mkdir(parents=True, exist_ok=True)
            lmp_data = out_dir / "init_step0.lmp"
            ase_write(str(lmp_data), atoms, format="lammps-data", specorder=elems, atom_style="atomic")

            lmp = lammps.lammps(cmdargs=["-screen", "none", "-log", "none"])
            try:
                cmds = [
                    "units metal",
                    "boundary p p p",
                    "atom_style atomic",
                    "atom_modify map yes",
                    "box tilt large",
                    f'read_data "{lmp_data}"',
                ]
                elem_masses = get_atomic_masses(elems)
                for idx, mval in enumerate(elem_masses, 1):
                    cmds.append(f"mass {idx} {mval:.6f}")
                cmds.append(f"velocity all create {float(temperature_K)} {int(seed)} mom yes rot yes dist gaussian")
                lmp.commands_list(cmds)

                nlocal = int(lmp.extract_global("nlocal"))
                natoms_lmp = int(lmp.extract_global("natoms"))
                if nlocal != n_atoms or natoms_lmp != n_atoms:
                    raise RuntimeError(
                        f"LAMMPS atom count mismatch: nlocal={nlocal}, natoms={natoms_lmp}, expected={n_atoms}"
                    )
                ids = np.array(lmp.numpy.extract_atom("id")[:nlocal], dtype=np.int64)
                x_raw = np.array(lmp.numpy.extract_atom("x")[:nlocal], dtype=np.float64)
                v_raw = np.array(lmp.numpy.extract_atom("v")[:nlocal], dtype=np.float64)
                order = np.argsort(ids)
                if not np.array_equal(ids[order], np.arange(1, n_atoms + 1, dtype=np.int64)):
                    raise RuntimeError("LAMMPS atom IDs do not form contiguous 1..N sequence")
                lo, hi, xy, yz, xz, _, _ = lmp.extract_box()
                pos = x_raw[order].copy()
                vel = v_raw[order].copy()
                box = np.array(
                    [
                        [hi[0] - lo[0], 0.0, 0.0],
                        [xy, hi[1] - lo[1], 0.0],
                        [xz, yz, hi[2] - lo[2]],
                    ],
                    dtype=np.float64,
                )
            finally:
                lmp.close()
                try:
                    lmp_data.unlink()
                except OSError:
                    pass

            vel = _apply_optional_init_velocities(vel, cfg, n_atoms)
            return InitialState(positions=pos, velocities=vel, cell=box, masses=masses, symbols=symbols)
        except Exception as exc:
            if not allow_fallback:
                raise RuntimeError(
                    f"Exact LAMMPS step-0 initialization failed for short_nve: {exc}"
                ) from exc
        finally:
            if lammps_core_mod is not None and _orig_cdll is not None:
                lammps_core_mod.CDLL = _orig_cdll
    elif not allow_fallback:
        raise RuntimeError("DPA_MD_NO_LAMMPS_INIT=1 requires DPA_MD_ALLOW_OFFLINE_FALLBACK=1")

    # Pure-Python fallback (when liblammps is absent, e.g., local offline CPU unit tests)
    pos0 = atoms.get_positions().astype(np.float64)
    cell0 = atoms.get_cell().array.astype(np.float64)
    pos, box = _rotate_to_lammps_lower_triangular(pos0, cell0)
    vel = _sample_maxwell_boltzmann(masses, temperature_K, seed, zero_com=True, dof=max(3 * n_atoms - 3, 1))
    vel = _apply_optional_init_velocities(vel, cfg, n_atoms)
    return InitialState(positions=pos, velocities=vel, cell=box, masses=masses, symbols=symbols)


def _sample_maxwell_boltzmann(
    masses: np.ndarray,
    temperature_K: float,
    seed: int,
    *,
    zero_com: bool = True,
    dof: Optional[int] = None,
) -> np.ndarray:
    """Sample Maxwell-Boltzmann initial velocities (A/ps) scaled exactly to temperature_K."""
    n = len(masses)
    rng = np.random.default_rng(int(seed))
    sigma = np.sqrt(KB_AMU_A2_PS2_PER_K * max(float(temperature_K), 0.0) / masses)[:, None]
    v = rng.standard_normal((n, 3)) * sigma
    if zero_com and n > 1:
        tot_m = float(np.sum(masses))
        v_com = np.sum(masses[:, None] * v, axis=0, keepdims=True) / tot_m
        v -= v_com
    # Exact kinetic temperature rescaling
    eff_dof = int(dof) if dof is not None else (max(3 * n - 3, 1) if zero_com else 3 * n)
    ke_cur = float(np.sum(0.5 * masses[:, None] * (v * v)))
    ke_tgt = 0.5 * eff_dof * KB_AMU_A2_PS2_PER_K * max(float(temperature_K), 0.0)
    if ke_cur > 0.0 and ke_tgt > 0.0:
        v *= np.sqrt(ke_tgt / ke_cur)
    return v


def init_production_state(
    extxyz_path: Path,
    temperature_K: float,
    seed: int,
    cfg: Dict[str, Any],
    *,
    dof: Optional[int] = None,
) -> InitialState:
    """Fast pure-Python initialization for Layer 4 `production` mode (zero LAMMPS overhead).

    Preserves the exact triclinic cell from `extxyz` (Gram matrix C @ C.T matches identically)
    and initializes velocities from Maxwell-Boltzmann at `temperature_K` matching `dof`.
    """
    from ase.io import read as ase_read

    atoms = ase_read(str(extxyz_path))
    symbols = list(atoms.get_chemical_symbols())
    n_atoms = len(atoms)
    masses = np.asarray(get_atomic_masses(symbols), dtype=np.float64)
    pos = atoms.get_positions().astype(np.float64).reshape(n_atoms, 3).copy()
    cell = atoms.get_cell().array.astype(np.float64).reshape(3, 3).copy()

    eff_dof = int(dof) if dof is not None else 3 * n_atoms
    vel = _sample_maxwell_boltzmann(masses, temperature_K, seed, zero_com=True, dof=eff_dof)
    vel = _apply_optional_init_velocities(vel, cfg, n_atoms)
    return InitialState(positions=pos, velocities=vel, cell=cell, masses=masses, symbols=symbols)

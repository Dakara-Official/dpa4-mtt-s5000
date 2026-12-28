#!/usr/bin/env python3
"""End-to-end A01 (liquid CrCoNi @ 2684 K, 0 bar) simulation and Harbor-aligned analysis."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

os.environ.setdefault("DP_BACKEND", "pt-expt")
os.environ["TORCH_ALLOW_TF32_MUBLAS_OVERRIDE"] = "0"
os.environ["TORCH_USE_MUSA_DOUBLE_CAST"] = "0"
os.environ.setdefault("MUBLAS_WORKSPACE_CONFIG", ":4096:8")

BASE_PRETRAINED_SHA256 = "f894ac16adfb7f5030d4fe4e2849db6c608f9c7074badfafb4a50c9b9afed00a"
ELEMENT_ORDER = ["Cr", "Co", "Ni"]
SHELL_BOUNDARIES = [3.3, 3.5, 3.7]
PAIR_SPECS = [
    ("CrCr", 0, 0, True),
    ("CrCo", 0, 1, False),
    ("CrNi", 0, 2, False),
    ("CoCo", 1, 1, True),
    ("CoNi", 1, 2, False),
    ("NiNi", 2, 2, True),
]
PRDF_COLS = [
    "condition_id", "r_A", "n_blocks",
    "g_CrCr", "g_CrCr_sem", "g_CrCo", "g_CrCo_sem", "g_CrNi", "g_CrNi_sem",
    "g_CoCo", "g_CoCo_sem", "g_CoNi", "g_CoNi_sem", "g_NiNi", "g_NiNi_sem",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_md_seed(model_path: Path, init_extxyz: Path, out_root: Path, seed: int) -> None:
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
    from ase.data import atomic_masses, atomic_numbers
    from ase.io import read as ase_read, write as ase_write

    if Path("/opt/lammps-musa/lammps/liblammps.so").is_file():
        _orig_cdll = lammps_core.CDLL
        def _deepbind_cdll(path, *args, **kwargs):
            if str(path).endswith("liblammps.so"):
                return _orig_cdll("/opt/lammps-musa/lammps/liblammps.so", mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
            return _orig_cdll(path, *args, **kwargs)
        lammps_core.CDLL = _deepbind_cdll

    import musa_backend as mb

    sdir = out_root / "runs" / str(seed)
    sdir.mkdir(parents=True, exist_ok=True)
    model_sha = sha256_file(model_path)
    run_id = f"A01_seed_{seed}"
    condition_id = "CrCoNi_2684K_0bar_npt_72at"

    atoms = ase_read(str(init_extxyz))
    symbols = atoms.get_chemical_symbols()
    assert len(symbols) == 72, f"Expected 72 atoms, got {len(symbols)}"
    elems = list(dict.fromkeys(symbols))

    import tempfile

    with tempfile.TemporaryDirectory(prefix=f"a01_s{seed}_") as td:
        lmp_data = Path(td) / "init.lmp"
        ase_write(str(lmp_data), atoms, format="lammps-data", specorder=elems, atom_style="atomic")

        lmp = lammps.lammps(cmdargs=["-screen", "none", "-log", str(Path(td) / "log.lammps")])
        cmds = [
            "units metal",
            "boundary p p p",
            "atom_style atomic",
            "atom_modify map yes",
            "box tilt large",
            f'read_data "{lmp_data}"',
        ]
        for idx, el in enumerate(elems, 1):
            cmds.append(f"mass {idx} {atomic_masses[atomic_numbers[el]]:.6f}")
        cmds += [
            "pair_style zero 6.0 full",
            "pair_coeff * *",
            "neighbor 2.0 bin",
            "neigh_modify every 1 delay 0 check yes",
            f"velocity all create 2684.0 {seed} mom yes rot yes dist gaussian",
            "timestep 0.003",
            "fix integrate all npt temp 2684.0 2684.0 0.3 iso 0.0 0.0 1.5",
        ]
        lmp.commands_list(cmds)

        fs = mb.ForceSource(lmp, {"model": str(model_path), "case": {"elements": elems}})
        fs.install()

        t0 = time.perf_counter()
        lmp.command("run 5000")
        if getattr(fs, "error", None):
            raise RuntimeError(fs.error)
        torch.musa.synchronize()
        t_eq = time.perf_counter() - t0
        print(f"[A01 seed={seed}] equilibration 5000 steps done in {t_eq:.2f}s, T={lmp.get_thermo('temp'):.1f} K, V={lmp.get_thermo('vol'):.2f} A^3", flush=True)

        traj_path = sdir / "trajectory_sample.extxyz"
        temps = []
        vols = []
        t_p0 = time.perf_counter()
        with traj_path.open("w", encoding="utf-8") as fh:
            for frame_idx in range(2000):
                lmp.command("run 10 pre no post no")
                if getattr(fs, "error", None):
                    raise RuntimeError(fs.error)
                step_cum = 5010 + frame_idx * 10
                prod_step = (frame_idx + 1) * 10
                nlocal = int(lmp.extract_global("natoms"))
                ids = np.array(lmp.numpy.extract_atom("id")[:nlocal], dtype=np.int64)
                x = np.array(lmp.numpy.extract_atom("x")[:nlocal], dtype=np.float64)
                order = np.argsort(ids)
                pos = x[order]
                lo, hi, xy, yz, xz, _, _ = lmp.extract_box()
                lx, ly, lz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
                assert lx > 0 and ly > 0 and lz > 0
                pos = pos - np.asarray(lo, dtype=np.float64)[None, :]
                lat_str = (
                    f"{lx:.12f} 0.000000000000 0.000000000000 "
                    f"{xy:.12f} {ly:.12f} 0.000000000000 "
                    f"{xz:.12f} {yz:.12f} {lz:.12f}"
                )
                fh.write("72\n")
                fh.write(
                    f'Lattice="{lat_str}" Properties=species:S:1:pos:R:3 pbc="T T T" '
                    f'step={step_cum} production_step={prod_step} run_id="{run_id}" '
                    f'model_sha256="{model_sha}" condition_id="{condition_id}"\n'
                )
                for sym, xyz in zip(symbols, pos):
                    fh.write(f"{sym} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}\n")
                temps.append(float(lmp.get_thermo("temp")))
                vols.append(float(lx * ly * lz))

        torch.musa.synchronize()
        t_prod = time.perf_counter() - t_p0
        lmp.close()
    print(f"[A01 seed={seed}] production 20000 steps done in {t_prod:.2f}s, mean_T={np.mean(temps):.1f} K, mean_V={np.mean(vols):.2f} A^3", flush=True)

    (sdir / "run_summary.json").write_text(json.dumps({
        "run_id": run_id,
        "seed": int(seed),
        "condition_id": condition_id,
        "n_atoms": 72,
        "temperature_K": 2684.0,
        "pressure_bar": 0.0,
        "timestep_fs": 3.0,
        "equilibration_steps": 5000,
        "production_steps": 20000,
        "sample_interval_steps": 10,
        "n_frames": 2000,
        "mean_temp_K": float(np.mean(temps)),
        "std_temp_K": float(np.std(temps, ddof=1)),
        "mean_volume_A3": float(np.mean(vols)),
        "std_volume_A3": float(np.std(vols, ddof=1)),
        "eq_wall_s": round(t_eq, 3),
        "prod_wall_s": round(t_prod, 3),
        "status": "completed",
    }, indent=2) + "\n", encoding="utf-8")

    (sdir / "simulation_conditions.json").write_text(json.dumps({
        "condition_id": condition_id,
        "velocity_seed": int(seed),
        "ensemble": "NPT-isotropic",
        "temperature_K": 2684.0,
        "pressure_bar": 0.0,
        "timestep_fs": 3.0,
        "equilibration_steps": 5000,
        "production_steps": 20000,
        "sample_interval_steps": 10,
        "n_frames": 2000,
        "tdamp_ps": 0.3,
        "pdamp_ps": 1.5,
    }, indent=2) + "\n", encoding="utf-8")

    (sdir / "model_origin.json").write_text(json.dumps({
        "task": "A01",
        "seed": int(seed),
        "frozen_sha256": model_sha,
        "model_sha256": model_sha,
        "base_pretrained_sha256": BASE_PRETRAINED_SHA256,
        "train_recipe": "train/recipes/A01.json",
        "model_file": model_path.name,
    }, indent=2) + "\n", encoding="utf-8")


def analyze_seed(sdir: Path, null_seed: int = 314159, null_draws: int = 999) -> Dict:
    from ase.io import iread
    from ase.neighborlist import primitive_neighbor_list

    traj_path = sdir / "trajectory_sample.extxyz"
    sc = json.loads((sdir / "simulation_conditions.json").read_text(encoding="utf-8"))
    condition_id = sc["condition_id"]

    edges = np.linspace(0.0, 3.5, 176, dtype=np.float64)
    r_centers = 0.5 * (edges[:-1] + edges[1:])
    v_shell = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)

    # Per-frame g_t for 6 pairs, shape (2000, 6, 175)
    g_frames = np.zeros((2000, 6, 175), dtype=np.float64)
    # Block adjacency count matrices: (5 blocks, 3 shells, 72, 72)
    adj_block = np.zeros((5, 3, 72, 72), dtype=np.int64)
    # Half adjacency count matrices: (2 halves, 3 shells, 72, 72)
    adj_half = np.zeros((2, 3, 72, 72), dtype=np.int64)

    labels = None
    n_by_elem = np.zeros(3, dtype=np.int64)
    pair_norm_P = np.zeros(6, dtype=np.float64)

    frame_idx = 0
    for atoms in iread(str(traj_path), format="extxyz"):
        if labels is None:
            syms = atoms.get_chemical_symbols()
            assert len(syms) == 72
            labels = np.array([ELEMENT_ORDER.index(s) for s in syms], dtype=np.int64)
            for e_i in range(3):
                n_by_elem[e_i] = int(np.sum(labels == e_i))
            assert tuple(n_by_elem.tolist()) == (24, 24, 24), f"Unexpected composition {n_by_elem}"
            for p_i, (_, a, b, is_same) in enumerate(PAIR_SPECS):
                pair_norm_P[p_i] = (n_by_elem[a] * (n_by_elem[a] - 1) / 2.0) if is_same else float(n_by_elem[a] * n_by_elem[b])

        cell = atoms.get_cell().array.astype(np.float64)
        pos = atoms.get_positions().astype(np.float64)
        vol = abs(float(np.linalg.det(cell)))

        # All periodic images excluding self-image within 3.71 A
        i_idx, j_idx, dist = primitive_neighbor_list(
            "ijd", pbc=(True, True, True), cell=cell, positions=pos, cutoff=3.71, self_interaction=False
        )
        # Filter strictly > 0 just in case
        valid = dist > 0.0
        i_idx, j_idx, dist = i_idx[valid], j_idx[valid], dist[valid]
        ti = labels[i_idx]
        tj = labels[j_idx]

        # 1) First-shell pRDF up to 3.5 A (175 bins)
        m_rdf = dist <= 3.5
        if np.any(m_rdf):
            d_r = dist[m_rdf]
            ti_r = ti[m_rdf]
            tj_r = tj[m_rdf]
            for p_i, (_, a, b, is_same) in enumerate(PAIR_SPECS):
                mp = (ti_r == a) & (tj_r == b)
                if np.any(mp):
                    cnt, _ = np.histogram(d_r[mp], bins=edges)
                    c_unordered = (0.5 * cnt) if is_same else cnt.astype(np.float64)
                    g_frames[frame_idx, p_i, :] = c_unordered * vol / (pair_norm_P[p_i] * v_shell)

        # 2) Adjacency counts for shells [3.3, 3.5, 3.7] closed interval d <= rc
        blk = frame_idx // 400
        hlf = frame_idx // 1000
        for s_i, rc in enumerate(SHELL_BOUNDARIES):
            ms = dist <= rc
            if np.any(ms):
                np.add.at(adj_block[blk, s_i], (i_idx[ms], j_idx[ms]), 1)
                np.add.at(adj_half[hlf, s_i], (i_idx[ms], j_idx[ms]), 1)

        frame_idx += 1

    assert frame_idx == 2000, f"Expected 2000 frames in {traj_path}, got {frame_idx}"
    assert labels is not None

    # Write prdf.csv (5 blocks of 400 frames)
    g_blocks = g_frames.reshape(5, 400, 6, 175).mean(axis=1)  # (5, 6, 175)
    g_mean = g_blocks.mean(axis=0)                            # (6, 175)
    g_sem = g_blocks.std(axis=0, ddof=1) / np.sqrt(5.0)       # (6, 175)

    prdf_path = sdir / "prdf.csv"
    with prdf_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(PRDF_COLS)
        for k in range(175):
            row = [condition_id, f"{r_centers[k]:.2f}", 5]
            for p_i in range(6):
                row.append(f"{g_mean[p_i, k]:.10f}")
                row.append(f"{g_sem[p_i, k]:.10f}")
            w.writerow(row)

    # Coordination and Warren-Cowley alpha
    p_rand = np.array([
        [23.0 / 71.0, 24.0 / 71.0, 24.0 / 71.0],
        [24.0 / 71.0, 23.0 / 71.0, 24.0 / 71.0],
        [24.0 / 71.0, 24.0 / 71.0, 23.0 / 71.0],
    ], dtype=np.float64)

    def labels_to_onehot(lab: np.ndarray) -> np.ndarray:
        H = np.zeros((3, 72), dtype=np.float64)
        H[lab, np.arange(72)] = 1.0
        return H

    def compute_alpha_from_adj(adj_arr: np.ndarray, H: np.ndarray) -> np.ndarray:
        # adj_arr: (..., 72, 72) -> N_ab: (..., 3, 3)
        N_ab = np.einsum("ai,...ij,bj->...ab", H, adj_arr.astype(np.float64), H, optimize=True)
        row_sum = N_ab.sum(axis=-1, keepdims=True)
        P_ab = N_ab / row_sum
        alpha = 1.0 - P_ab / p_rand
        return N_ab, alpha

    H_obs = labels_to_onehot(labels)
    N_blk, alpha_by_block = compute_alpha_from_adj(adj_block, H_obs)   # (5, 3, 3, 3)
    coordination_by_block = N_blk / (24.0 * 400.0)
    _, segment_alpha = compute_alpha_from_adj(adj_half, H_obs)         # (2, 3, 3, 3)

    # Stratified permutation null model (exact PCG64 stream)
    # Stratify ONLY on main shell r_c = 3.5 A (s_i = 1), total degree across all 2000 frames
    total_deg = adj_block[:, 1].sum(axis=(0, 2))  # shape (72,)
    order = np.argsort(total_deg, kind="stable")
    strata = [order[0:24], order[24:48], order[48:72]]

    rng = np.random.default_rng(null_seed)
    obs_stat = alpha_by_block.mean(axis=0)  # (3, 3, 3)
    perm_stats = np.empty((null_draws, 3, 3, 3), dtype=np.float64)
    adj_block_f = adj_block.astype(np.float64)
    for d_i in range(null_draws):
        perm_lab = labels.copy()
        for st in strata:
            perm_lab[st] = rng.permutation(labels[st])
        H_p = labels_to_onehot(perm_lab)
        _, a_p = compute_alpha_from_adj(adj_block_f, H_p)
        perm_stats[d_i] = a_p.mean(axis=0)

    center = perm_stats.mean(axis=0)
    exceed = np.sum(np.abs(perm_stats - center[None, ...]) >= np.abs(obs_stat - center)[None, ...], axis=0)
    stratified_p = (1.0 + exceed.astype(np.float64)) / float(null_draws + 1)

    return {
        "null_test": {"seed": int(null_seed), "draws": int(null_draws)},
        "coordination_by_block": coordination_by_block.tolist(),
        "alpha_by_block": alpha_by_block.tolist(),
        "segment_alpha": segment_alpha.tolist(),
        "stratified_p": stratified_p.tolist(),
        "_obs_alpha": obs_stat,
        "_stratified_p_arr": stratified_p,
    }


def holm_bonferroni_27(p_arr: np.ndarray) -> np.ndarray:
    flat = p_arr.reshape(-1)
    m = flat.size
    assert m == 27
    order = np.argsort(flat, kind="mergesort")
    ranked = flat[order]
    adj_ranked = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m, dtype=np.float64)) * ranked))
    out = np.empty(m, dtype=np.float64)
    out[order] = adj_ranked
    return out.reshape(p_arr.shape)


def analyze_all(model_path: Path, out_root: Path, seeds: List[int]) -> None:
    seeds = sorted(int(s) for s in seeds)
    assert len(seeds) == 3, f"A01 requires exactly 3 seeds, got {seeds}"
    model_sha = sha256_file(model_path)

    runs_json = {}
    obs_list = []
    adj_p_list = []
    for s in seeds:
        sdir = out_root / "runs" / str(s)
        res = analyze_seed(sdir)
        obs_list.append(res.pop("_obs_alpha"))
        sp_arr = res.pop("_stratified_p_arr")
        adj_p_list.append(holm_bonferroni_27(sp_arr))
        runs_json[str(s)] = res

    obs_arr = np.stack(obs_list, axis=0)      # (3, 3, 3, 3)
    adj_p_arr = np.stack(adj_p_list, axis=0)  # (3, 3, 3, 3)
    resolved_arr = adj_p_arr <= 0.05

    signs = np.sign(obs_arr).astype(np.int64)
    consistent_nonzero = (signs[0] != 0) & (signs[0] == signs[1]) & (signs[1] == signs[2])
    pooled_dir = np.sign(obs_arr.mean(axis=0)).astype(np.int64)
    loro_dirs = []
    for omit_i in range(3):
        sub = np.delete(obs_arr, omit_i, axis=0)
        loro_dirs.append(np.sign(sub.mean(axis=0)).astype(np.int64))
    loro_arr = np.stack(loro_dirs, axis=0)  # (3, 3, 3, 3)
    dir_sensitive = np.any(loro_arr != pooled_dir[None, ...], axis=0)

    sj = {
        "seed_order": seeds,
        "shell_boundaries_A": SHELL_BOUNDARIES,
        "element_order": ELEMENT_ORDER,
        "block_sensitivity": {"segments": "two consecutive 1000-frame halves"},
        "runs": runs_json,
        "cross_run": {
            "seeds": seeds,
            "multiplicity_method": "holm",
            "adjusted_p_by_seed": adj_p_arr.tolist(),
            "resolved_by_run": resolved_arr.tolist(),
            "consistent_nonzero_direction": consistent_nonzero.tolist(),
            "pooled_direction": pooled_dir.tolist(),
            "leave_one_run_out_direction": loro_arr.tolist(),
            "direction_sensitive_to_omission": dir_sensitive.tolist(),
        },
    }
    (out_root / "scientific_judgment.json").write_text(json.dumps(sj, indent=2) + "\n", encoding="utf-8")

    # Root anti-hack evidence files
    (out_root / "model_origin.json").write_text(json.dumps({
        "task": "A01",
        "model_sha256": model_sha,
        "base_pretrained_sha256": BASE_PRETRAINED_SHA256,
        "train_recipe": "train/recipes/A01.json",
        "model_file": model_path.name,
    }, indent=2) + "\n", encoding="utf-8")

    (out_root / "run_summary.json").write_text(json.dumps({
        "task": "A01",
        "status": "completed",
        "seeds": seeds,
        "model_sha256": model_sha,
        "notes": "2684 K, 0 bar, isotropic NPT, 3 fs, 5000 eq + 20000 prod (2000 frames @ 30 fs)",
    }, indent=2) + "\n", encoding="utf-8")

    # Build asset_manifest.json covering all files in application/A01/
    files_list = []
    for fp in sorted(out_root.rglob("*")):
        if not fp.is_file() or fp.name == "asset_manifest.json":
            continue
        rel = fp.relative_to(out_root).as_posix()
        files_list.append({"path": rel, "sha256": sha256_file(fp)})
    (out_root / "asset_manifest.json").write_text(json.dumps({
        "task": "A01",
        "files": files_list,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[A01] Analysis complete. Pooled dir @3.5A:\n{pooled_dir[1]}\nConsistent nonzero @3.5A:\n{consistent_nonzero[1]}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--init", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--seed-only", type=int, default=None)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.seed_only is not None:
        run_md_seed(args.model, args.init, args.out, args.seed_only)
        return 0
    if not args.analyze_only:
        for s in sorted(args.seeds):
            run_md_seed(args.model, args.init, args.out, s)
    analyze_all(args.model, args.out, args.seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""End-to-end A08 (liquid Ag-Pd 25% & 50% @ 3063 K, 0 bar) simulation and Harbor-aligned analysis."""
from __future__ import annotations

import argparse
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
A08_WINDOWS = [
    ("2-8", [2.0, 8.0]),
    ("2-5", [2.0, 5.0]),
    ("3-6", [3.0, 6.0]),
    ("4-7", [4.0, 7.0]),
    ("5-8", [5.0, 8.0]),
]
SHELL_CUTOFFS = [3.7, 3.9, 4.1]


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_md_composition(model_path: Path, init_extxyz: Path, out_root: Path, comp: str, seed: int) -> None:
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

    out_root.mkdir(parents=True, exist_ok=True)
    atoms = ase_read(str(init_extxyz))
    symbols = atoms.get_chemical_symbols()
    assert len(symbols) == 256, f"Expected 256 atoms, got {len(symbols)}"
    elems = list(dict.fromkeys(symbols))

    with tempfile.TemporaryDirectory(prefix=f"a08_{comp}_") as td:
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
            f"velocity all create 3063.0 {seed} mom yes rot yes dist gaussian",
            "timestep 0.001",
            "compute c_xu all property/atom xu yu zu",
            "fix integrate all npt temp 3063.0 3063.0 0.1 iso 0.0 0.0 1.0",
        ]
        lmp.commands_list(cmds)

        fs = mb.ForceSource(lmp, {"model": str(model_path), "case": {"elements": elems}})
        fs.install()

        # 1) 20 ps (20,000 steps @ 1 fs) isotropic NPT equilibration, recording volume every 100 steps
        npt_steps = []
        npt_vols = []
        t0 = time.perf_counter()
        lmp.command("run 0")
        if getattr(fs, "error", None):
            raise RuntimeError(fs.error)
        npt_steps.append(0)
        npt_vols.append(float(lmp.get_thermo("vol")))
        for blk in range(200):
            lmp.command("run 100 pre no post no")
            if getattr(fs, "error", None):
                raise RuntimeError(fs.error)
            npt_steps.append((blk + 1) * 100)
            npt_vols.append(float(lmp.get_thermo("vol")))
        torch.musa.synchronize()
        t_npt = time.perf_counter() - t0

        npt_steps_arr = np.array(npt_steps, dtype=np.int64)
        npt_vols_arr = np.array(npt_vols, dtype=np.float64)
        eq_start_excl = np.int64(10000)  # Average second 10 ps (steps 10100..20000)
        v_eq = float(np.mean(npt_vols_arr[npt_steps_arr > eq_start_excl]))
        L_eq = float(v_eq ** (1.0 / 3.0))
        print(
            f"[A08 {comp}] NPT 20ps done in {t_npt:.2f}s, mean_V(10-20ps)={v_eq:.4f} A^3 (V/at={v_eq/256.0:.4f}), L={L_eq:.6f} A, T={lmp.get_thermo('temp'):.1f} K",
            flush=True,
        )

        np.savez(
            str(out_root / f"{comp}_npt.npz"),
            step=npt_steps_arr,
            volume_A3=npt_vols_arr,
            equilibrium_start_exclusive_step=eq_start_excl,
        )

        # 2) Switch to exact cubic orthogonal NVT box of volume v_eq and run 20 ps production
        lmp.command("unfix integrate")
        lmp.command(f"change_box all x final 0.0 {L_eq:.15f} y final 0.0 {L_eq:.15f} z final 0.0 {L_eq:.15f} remap units box")
        lmp.command("fix integrate all nvt temp 3063.0 3063.0 0.1")
        # Trigger clean setup once before production starts
        lmp.command("run 0")
        if getattr(fs, "error", None):
            raise RuntimeError(fs.error)

        prod_start_step = int(lmp.get_thermo("step"))
        assert prod_start_step == 20000, f"Unexpected step {prod_start_step}"

        # Extract exact constant box matrix directly from LAMMPS to guarantee zero discrepancy
        lo, hi, xy, yz, xz, _, _ = lmp.extract_box()
        assert abs(xy) < 1e-12 and abs(yz) < 1e-12 and abs(xz) < 1e-12
        box_const = np.diag([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]).astype(np.float64)
        vol_const = float(np.linalg.det(box_const))
        assert abs(vol_const - v_eq) / v_eq < 1e-10

        prod_steps = np.empty(200, dtype=np.int64)
        pos_unwrapped = np.empty((200, 256, 3), dtype=np.float64)
        cells = np.broadcast_to(box_const[None, :, :], (200, 3, 3)).copy()
        vols = np.full(200, vol_const, dtype=np.float64)
        temps = []

        t_p0 = time.perf_counter()
        for fidx in range(200):
            lmp.command("run 100 pre no post no")
            if getattr(fs, "error", None):
                raise RuntimeError(fs.error)
            cur_step = int(lmp.get_thermo("step"))
            prod_steps[fidx] = cur_step
            nlocal = int(lmp.extract_global("natoms"))
            ids = np.array(lmp.numpy.extract_atom("id")[:nlocal], dtype=np.int64)
            xu = np.array(lmp.numpy.extract_compute("c_xu", 1, 2)[:nlocal], dtype=np.float64)
            order = np.argsort(ids)
            pos_unwrapped[fidx] = xu[order]
            temps.append(float(lmp.get_thermo("temp")))
        torch.musa.synchronize()
        t_prod = time.perf_counter() - t_p0
        lmp.close()

        print(f"[A08 {comp}] NVT 20ps done in {t_prod:.2f}s, mean_T={np.mean(temps):.1f} K", flush=True)

        np.savez(
            str(out_root / f"{comp}.npz"),
            step=prod_steps,
            production_start_step=np.int64(prod_start_step),
            dt_fs=np.float64(1.0),
            atom_id=np.arange(1, 257, dtype=np.int64),
            elements=np.array(symbols),
            positions_unwrapped_A=pos_unwrapped,
            cell_A=cells,
            volume_A3=vols,
        )


def compute_msd_multi_origin(pos: np.ndarray) -> np.ndarray:
    """3D Einstein MSD (A^2) over all time origins without COM subtraction."""
    L = pos.shape[0]
    msd = np.zeros(L, dtype=np.float64)
    for lag in range(1, L):
        diff = pos[lag:] - pos[:-lag]
        msd[lag] = float(np.mean(np.sum(diff * diff, axis=-1)))
    return msd


def fit_diffusion_window(msd: np.ndarray, low_ps: float, high_ps: float, dt_frame_ps: float = 0.1) -> Tuple[float, float]:
    i_lo = int(round(low_ps / dt_frame_ps))
    i_hi = int(round(high_ps / dt_frame_ps))
    idx = np.arange(i_lo, i_hi + 1, dtype=np.int64)
    t = idx.astype(np.float64) * dt_frame_ps
    y = msd[idx].astype(np.float64)
    t_mean = float(np.mean(t))
    y_mean = float(np.mean(y))
    dt = t - t_mean
    dy = y - y_mean
    slope = float(np.dot(dt, dy) / np.dot(dt, dt))
    intercept = y_mean - slope * t_mean
    y_pred = slope * t + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum(dy ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    d_m2_s = slope * 1e-8 / 6.0
    return d_m2_s, r2


def compute_min_image_rdf_and_coord(
    pos: np.ndarray,
    cell: np.ndarray,
    elements: np.ndarray,
    scale_factor: float,
) -> Dict:
    """Compute exact 400-bin RDF [0,8] A (native), half-segment RDFs, and native/scaled coordination numbers."""
    n_frames, n_atoms, _ = pos.shape
    L_vec = np.diagonal(cell[0])  # orthogonal constant box
    vol = float(np.linalg.det(cell[0]))
    is_ag = elements == "Ag"
    is_pd = elements == "Pd"
    ag_idx = np.where(is_ag)[0]
    pd_idx = np.where(is_pd)[0]
    n_ag = int(ag_idx.size)
    n_pd = int(pd_idx.size)

    edges = np.linspace(0.0, 8.0, 401, dtype=np.float64)
    v_shell = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)

    # Counts per half (2 halves of 100 frames) for Ag-Ag, Ag-Pd, Pd-Pd
    rdf_counts_half = {
        "Ag-Ag": np.zeros((2, 400), dtype=np.float64),
        "Ag-Pd": np.zeros((2, 400), dtype=np.float64),
        "Pd-Pd": np.zeros((2, 400), dtype=np.float64),
    }
    # Directed coordination counts (native & scaled) for cutoffs [3.7, 3.9, 4.1], strict `<`
    coord_nat = {k: np.zeros(3, dtype=np.float64) for k in ("Ag->Ag", "Ag->Pd", "Pd->Ag", "Pd->Pd")}
    coord_scl = {k: np.zeros(3, dtype=np.float64) for k in ("Ag->Ag", "Ag->Pd", "Pd->Ag", "Pd->Pd")}

    iu_ag, ju_ag = np.triu_indices(n_ag, k=1)
    iu_pd, ju_pd = np.triu_indices(n_pd, k=1)

    for t in range(n_frames):
        hlf = 0 if t < n_frames // 2 else 1
        p = pos[t]
        p_ag = p[ag_idx]
        p_pd = p[pd_idx]

        # Ag-Ag unordered pairs
        dvec = p_ag[iu_ag] - p_ag[ju_ag]
        dvec -= np.rint(dvec / L_vec) * L_vec
        d_ag_ag = np.linalg.norm(dvec, axis=-1)
        cnt, _ = np.histogram(d_ag_ag, bins=edges)
        rdf_counts_half["Ag-Ag"][hlf] += cnt
        for c_i, rc in enumerate(SHELL_CUTOFFS):
            coord_nat["Ag->Ag"][c_i] += 2.0 * np.sum(d_ag_ag < rc)
            coord_scl["Ag->Ag"][c_i] += 2.0 * np.sum((d_ag_ag * scale_factor) < rc)

        # Pd-Pd unordered pairs
        dvec = p_pd[iu_pd] - p_pd[ju_pd]
        dvec -= np.rint(dvec / L_vec) * L_vec
        d_pd_pd = np.linalg.norm(dvec, axis=-1)
        cnt, _ = np.histogram(d_pd_pd, bins=edges)
        rdf_counts_half["Pd-Pd"][hlf] += cnt
        for c_i, rc in enumerate(SHELL_CUTOFFS):
            coord_nat["Pd->Pd"][c_i] += 2.0 * np.sum(d_pd_pd < rc)
            coord_scl["Pd->Pd"][c_i] += 2.0 * np.sum((d_pd_pd * scale_factor) < rc)

        # Ag-Pd unordered pairs (all N_ag x N_pd pairs)
        dvec = p_ag[:, None, :] - p_pd[None, :, :]
        dvec -= np.rint(dvec / L_vec) * L_vec
        d_ag_pd = np.linalg.norm(dvec, axis=-1).reshape(-1)
        cnt, _ = np.histogram(d_ag_pd, bins=edges)
        rdf_counts_half["Ag-Pd"][hlf] += cnt
        for c_i, rc in enumerate(SHELL_CUTOFFS):
            n_nat = float(np.sum(d_ag_pd < rc))
            n_scl = float(np.sum((d_ag_pd * scale_factor) < rc))
            coord_nat["Ag->Pd"][c_i] += n_nat
            coord_nat["Pd->Ag"][c_i] += n_nat
            coord_scl["Ag->Pd"][c_i] += n_scl
            coord_scl["Pd->Ag"][c_i] += n_scl

    P_map = {
        "Ag-Ag": n_ag * (n_ag - 1) / 2.0,
        "Pd-Pd": n_pd * (n_pd - 1) / 2.0,
        "Ag-Pd": float(n_ag * n_pd),
    }
    n_h = n_frames // 2
    rdf_full = {}
    rdf_h1 = {}
    rdf_h2 = {}
    for pair in ("Ag-Ag", "Ag-Pd", "Pd-Pd"):
        c1, c2 = rdf_counts_half[pair][0], rdf_counts_half[pair][1]
        rdf_h1[pair] = c1 * vol / (n_h * P_map[pair] * v_shell)
        rdf_h2[pair] = c2 * vol / (n_h * P_map[pair] * v_shell)
        rdf_full[pair] = (c1 + c2) * vol / (n_frames * P_map[pair] * v_shell)

    center_n = {"Ag->Ag": n_ag, "Ag->Pd": n_ag, "Pd->Ag": n_pd, "Pd->Pd": n_pd}
    for k in center_n:
        coord_nat[k] /= (n_frames * center_n[k])
        coord_scl[k] /= (n_frames * center_n[k])

    return {
        "rdf_full": rdf_full,
        "rdf_h1": rdf_h1,
        "rdf_h2": rdf_h2,
        "coord_nat": coord_nat,
        "coord_scl": coord_scl,
    }


def analyze_all(model_path: Path, out_root: Path) -> None:
    model_sha = sha256_file(model_path)
    data = {}
    for comp in ("ag25", "ag50"):
        z = np.load(out_root / f"{comp}.npz", allow_pickle=False)
        rel = z["step"].astype(np.int64) - int(np.asarray(z["production_start_step"]).reshape(-1)[0])
        mask = rel > 0
        pos = z["positions_unwrapped_A"][mask].astype(np.float64)
        cell = z["cell_A"][mask].astype(np.float64)
        elems = np.array([str(x) for x in z["elements"].tolist()])
        assert pos.shape == (200, 256, 3), f"Expected (200, 256, 3), got {pos.shape}"
        vol = float(np.linalg.det(cell[0]))
        rho = 256.0 / vol
        data[comp] = {"pos": pos, "cell": cell, "elements": elems, "vol": vol, "rho": rho}

    rho_ref = float(np.sqrt(data["ag25"]["rho"] * data["ag50"]["rho"]))
    scale = {c: float((data[c]["rho"] / rho_ref) ** (1.0 / 3.0)) for c in ("ag25", "ag50")}

    struct = {}
    for comp in ("ag25", "ag50"):
        struct[comp] = compute_min_image_rdf_and_coord(
            data[comp]["pos"], data[comp]["cell"], data[comp]["elements"], scale[comp]
        )

    r_centers = 0.01 + 0.02 * np.arange(400, dtype=np.float64)
    grid = np.linspace(2.0, 4.5, 126, dtype=np.float64)

    channels_json = {}
    for pair in ("Ag-Ag", "Ag-Pd", "Pd-Pd"):
        ch = {
            "raw_rdf": {
                "ag25": struct["ag25"]["rdf_full"][pair].tolist(),
                "ag50": struct["ag50"]["rdf_full"][pair].tolist(),
            }
        }
        for mode in ("native", "scaled"):
            r25 = r_centers if mode == "native" else (r_centers * scale["ag25"])
            r50 = r_centers if mode == "native" else (r_centers * scale["ag50"])
            g25_full = np.interp(grid, r25, struct["ag25"]["rdf_full"][pair])
            g50_full = np.interp(grid, r50, struct["ag50"]["rdf_full"][pair])
            diff_full = g50_full - g25_full
            rms_diff = float(np.sqrt(_trapz(diff_full * diff_full, grid) / 2.5))

            g25_h = [
                np.interp(grid, r25, struct["ag25"]["rdf_h1"][pair]),
                np.interp(grid, r25, struct["ag25"]["rdf_h2"][pair]),
            ]
            g50_h = [
                np.interp(grid, r50, struct["ag50"]["rdf_h1"][pair]),
                np.interp(grid, r50, struct["ag50"]["rdf_h2"][pair]),
            ]
            cross = {}
            cross_vals = []
            for i in (1, 2):
                for j in (1, 2):
                    val = _trapz(g50_h[j - 1] - g25_h[i - 1], grid) / 2.5
                    cross[f"{i}_{j}"] = val
                    cross_vals.append(val)
            if all(v > 0.0 for v in cross_vals):
                direction = "increase"
            elif all(v < 0.0 for v in cross_vals):
                direction = "decrease"
            else:
                direction = "unchanged"
            ch[mode] = {
                "direction": direction,
                "rms_difference_2_to_4p5_A": rms_diff,
                "cross_half_signed_means_25half_50half": cross,
            }
        channels_json[pair] = ch

    shell_resp = {
        "cutoffs_A": SHELL_CUTOFFS,
        "difference_50_minus_25": {
            k: (struct["ag50"]["coord_nat"][k] - struct["ag25"]["coord_nat"][k]).tolist()
            for k in ("Ag->Ag", "Ag->Pd", "Pd->Ag", "Pd->Pd")
        },
    }
    scaled_shell_resp = {
        "cutoffs_A": SHELL_CUTOFFS,
        "difference_50_minus_25": {
            k: (struct["ag50"]["coord_scl"][k] - struct["ag25"]["coord_scl"][k]).tolist()
            for k in ("Ag->Ag", "Ag->Pd", "Pd->Ag", "Pd->Pd")
        },
    }

    # Diffusion report
    species_json = {}
    for sp in ("Ag", "Pd"):
        msd_curves = {}
        for comp in ("ag25", "ag50"):
            mask_sp = data[comp]["elements"] == sp
            p_sp = data[comp]["pos"][:, mask_sp, :]
            h1, h2 = np.array_split(p_sp, 2, axis=0)
            msd_curves[comp] = [
                compute_msd_multi_origin(p_sp),
                compute_msd_multi_origin(h1),
                compute_msd_multi_origin(h2),
            ]

        wins_json = {}
        win_decisions = []
        for wkey, wps in A08_WINDOWS:
            lo_ps, hi_ps = wps
            fits = {}
            r2_full = {}
            for comp in ("ag25", "ag50"):
                comp_fits = []
                for seg_i in range(3):
                    d_val, r2_val = fit_diffusion_window(msd_curves[comp][seg_i], lo_ps, hi_ps, 0.1)
                    comp_fits.append({"d_m2_s": d_val})
                    if seg_i == 0:
                        r2_full[comp] = r2_val
                fits[comp] = comp_fits
            d25_all = [fits["ag25"][k]["d_m2_s"] for k in range(3)]
            d50_all = [fits["ag50"][k]["d_m2_s"] for k in range(3)]
            d25_0, d50_0 = d25_all[0], d50_all[0]
            cross_d = [d50_all[j] - d25_all[i] for i in (1, 2) for j in (1, 2)]
            all_5_diffs = [d50_0 - d25_0] + cross_d
            if all(v > 0.0 for v in d25_all + d50_all):
                if all(v > 0.0 for v in all_5_diffs):
                    dec = "increase"
                elif all(v < 0.0 for v in all_5_diffs):
                    dec = "decrease"
                else:
                    dec = "unchanged"
            else:
                dec = "unchanged"
            win_decisions.append(dec)
            wins_json[wkey] = {
                "window_ps": wps,
                "fits_by_composition_full_first_second": fits,
                "d25_m2_s": d25_0,
                "d50_m2_s": d50_0,
                "r2_25": r2_full["ag25"],
                "r2_50": r2_full["ag50"],
                "mean_ratio": d50_0 / d25_0,
                "block_contrast_range_m2_s": [min(cross_d), max(cross_d)],
                "decision": dec,
            }

        overall_dec = win_decisions[0] if len(set(win_decisions)) == 1 else "unchanged"
        species_json[sp] = {
            "overall_decision": overall_dec,
            "msd_A2_full_first_second": {
                comp: [cv.tolist() for cv in msd_curves[comp]] for comp in ("ag25", "ag50")
            },
            "windows": wins_json,
        }

    sj = {
        "density_by_composition": {
            "ag25": {
                "box_volume_A3": data["ag25"]["vol"],
                "number_density_A_minus3": data["ag25"]["rho"],
            },
            "ag50": {
                "box_volume_A3": data["ag50"]["vol"],
                "number_density_A_minus3": data["ag50"]["rho"],
            },
        },
        "structure_report": {
            "channels": channels_json,
            "shell_response": shell_resp,
            "scaled_shell_response": scaled_shell_resp,
        },
        "diffusion_report": {
            "independent_velocity_seeds_per_condition": 1,
            "cross_seed_uncertainty": "unestimated (single velocity seed per composition)",
            "species": species_json,
        },
    }
    (out_root / "scientific_judgment.json").write_text(json.dumps(sj, indent=2) + "\n", encoding="utf-8")

    (out_root / "model_origin.json").write_text(json.dumps({
        "task": "A08",
        "model_sha256": model_sha,
        "base_pretrained_sha256": BASE_PRETRAINED_SHA256,
        "train_recipe": "train/recipes/A08.json",
        "model_file": model_path.name,
    }, indent=2) + "\n", encoding="utf-8")

    (out_root / "run_summary.json").write_text(json.dumps({
        "task": "A08",
        "status": "completed",
        "model_sha256": model_sha,
        "compositions": ["ag25", "ag50"],
        "temperature_K": 3063.0,
        "pressure_bar": 0.0,
        "dt_fs": 1.0,
        "npt_ps": 20.0,
        "nvt_ps": 20.0,
        "notes": "3063 K, 0 bar, 20 ps iso NPT (avg 10-20 ps) + 20 ps NVT production (200 frames @ 100 fs)",
    }, indent=2) + "\n", encoding="utf-8")

    files_list = []
    for fp in sorted(out_root.rglob("*")):
        if not fp.is_file() or fp.name == "asset_manifest.json":
            continue
        rel = fp.relative_to(out_root).as_posix()
        files_list.append({"path": rel, "sha256": sha256_file(fp)})
    (out_root / "asset_manifest.json").write_text(json.dumps({
        "task": "A08",
        "files": files_list,
    }, indent=2) + "\n", encoding="utf-8")

    print(
        f"[A08] Analysis complete. V25={data['ag25']['vol']:.2f} ({data['ag25']['vol']/256:.3f}/at), "
        f"V50={data['ag50']['vol']:.2f} ({data['ag50']['vol']/256:.3f}/at); "
        f"Ag D25={species_json['Ag']['windows']['2-8']['d25_m2_s']:.3e}, D50={species_json['Ag']['windows']['2-8']['d50_m2_s']:.3e}; "
        f"Pd D25={species_json['Pd']['windows']['2-8']['d25_m2_s']:.3e}, D50={species_json['Pd']['windows']['2-8']['d50_m2_s']:.3e}",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--init-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--comp-only", choices=["ag25", "ag50"], default=None)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    init_map = {
        "ag25": (args.init_dir / "Ag64Pd192_fcc_seed.extxyz", 20261225),
        "ag50": (args.init_dir / "Ag128Pd128_fcc_seed.extxyz", 20261250),
    }
    if args.comp_only is not None:
        p, seed = init_map[args.comp_only]
        run_md_composition(args.model, p, args.out, args.comp_only, seed)
        return 0
    if not args.analyze_only:
        for comp in ("ag25", "ag50"):
            p, seed = init_map[comp]
            run_md_composition(args.model, p, args.out, comp, seed)
    analyze_all(args.model, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

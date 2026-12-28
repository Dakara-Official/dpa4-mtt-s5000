"""Physical constants (LAMMPS `units metal` / CODATA 2018) and safe MD parameter helpers."""

from __future__ import annotations

import math
import os
from typing import Sequence, Tuple

# Exact CODATA 2018 / LAMMPS `units metal` constants matching selftest_s5000.py & contract.md
EV_A3_TO_GPA: float = 160.2176634
FORCE_OVER_MASS_TO_A_PER_PS2: float = 9648.533212331002
AMU_A2_PS2_TO_EV: float = 1.0 / FORCE_OVER_MASS_TO_A_PER_PS2
KB_EV_PER_K: float = 8.617333262145179e-5
# k_B [eV/K] * ftm2v [(A/ps^2)/(eV/(A*amu))] = k_B in amu * (A/ps)^2 / K
KB_AMU_A2_PS2_PER_K: float = KB_EV_PER_K * FORCE_OVER_MASS_TO_A_PER_PS2  # 0.831446261815324

# Neighbor packing format shared with opt_src/infer_engine/api.py:
#   packed = (j << SHIFT_BITS) | s_id
#   10 bits for s_id (0..1023 periodic images), 21 bits for j (up to 2,097,151 atoms in int32)
SHIFT_BITS: int = 10
SHIFT_MASK: int = (1 << SHIFT_BITS) - 1  # 1023

# Fallback atomic masses (amu, IUPAC / ASE standard) in case ASE is unavailable offline
_FALLBACK_MASSES = {
    "H": 1.008,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "Cr": 51.9961,
    "Co": 58.933194,
    "Ni": 58.6934,
    "Se": 78.971,
    "Pd": 106.42,
    "Ag": 107.8682,
    "In": 114.818,
}


def get_atomic_masses(symbols: Sequence[str]) -> list[float]:
    """Return atomic masses (amu) matching ASE `atomic_masses[atomic_numbers[s]]` (exact 6-decimal LAMMPS match)."""
    try:
        from ase.data import atomic_masses, atomic_numbers

        return [float(f"{atomic_masses[atomic_numbers[s]]:.6f}") for s in symbols]
    except Exception:
        return [float(f"{_FALLBACK_MASSES[s]:.6f}") for s in symbols]


def moderate_mobility_skin_tune(
    temperature_K: float,
    min_mass_amu: float,
    dt_ps: float,
    n_atoms: int,
    *,
    mode: str = "production",
) -> bool:
    """Physics-scoped skin/Morton tuning for diffusive M-tier liquids (mobility <= 0.025, N <= 4096 in :v16), ON by default."""
    if os.getenv("DPA4C_W2_SKIN_TUNE") == "0" or mode != "production" or temperature_K <= 600 or n_atoms < 1536:
        return False
    t_eff = max(float(temperature_K), 300.0)
    m_min = max(float(min_mass_amu), 1.0)
    sigma_v = math.sqrt(KB_AMU_A2_PS2_PER_K * t_eff / m_min)
    v16 = os.getenv("DPA_MD_V16_SCHED", "1") != "0"
    mob_lim = 0.025 if (v16 and n_atoms <= 4096) else 0.015
    return (8.0 * sigma_v * float(dt_ps)) <= mob_lim


def low_mobility_solid_cell_tune(
    temperature_K: float,
    min_mass_amu: float,
    dt_ps: float,
    n_atoms: int,
    *,
    mode: str = "production",
) -> bool:
    """Physics-scoped schedule strictly for medium/large low-mobility crystalline cell_v2 systems (mobility <= 0.010, 512 < N <= 4096)."""
    max_n = 1536 if os.getenv("DPA4C_V18_G06", "1") == "0" else 4096
    if os.getenv("DPA_MD_V16_SCHED", "1") == "0" or mode != "production" or n_atoms <= 512 or n_atoms > max_n:
        return False
    t_eff = max(float(temperature_K), 300.0)
    m_min = max(float(min_mass_amu), 1.0)
    sigma_v = math.sqrt(KB_AMU_A2_PS2_PER_K * t_eff / m_min)
    return (8.0 * sigma_v * float(dt_ps)) <= 0.010


def select_skin_and_graph_ks(
    temperature_K: float,
    min_mass_amu: float,
    dt_ps: float,
    n_atoms: int,
    *,
    mode: str = "production",
    sigma_guard: float = 8.0,
    density_A3: float = 0.0,
) -> Tuple[float, int, int, float]:
    """Choose Verlet skin r_skin (A), two-length MUSAGraph chunks (k_fresh, k_reuse),
    and predictive rebuild threshold (A) tuned for high-temperature efficiency up to 3063 K.

    Freshly rebuilt neighbor lists start at zero reference displacement and therefore safely
    support ~2x longer MUSAGraph chunks (`k_fresh`) under the same predictive velocity
    guard, before stepping down to `k_reuse` on subsequent reused chunks. Actual deterministic
    zero-missed-neighbor safety is ALWAYS enforced at runtime by per-step sticky `flag == 2`
    half-skin checks coupled with exact GPU pre-chunk checkpoint rollback.

    Returns:
      (r_skin, k_fresh, k_reuse, rebuild_thresh)
    """
    t_eff = max(float(temperature_K), 300.0)
    m_min = max(float(min_mass_amu), 1.0)
    sigma_v = math.sqrt(KB_AMU_A2_PS2_PER_K * t_eff / m_min)
    mobility = 8.0 * sigma_v * float(dt_ps)
    env_sig = os.environ.get("DPA_MD_SIGMA_GUARD", "").strip()
    tune = moderate_mobility_skin_tune(temperature_K, min_mass_amu, dt_ps, n_atoms, mode=mode)
    solid_tune = low_mobility_solid_cell_tune(temperature_K, min_mass_amu, dt_ps, n_atoms, mode=mode)
    stier_sigma_tune = (
        os.getenv("DPA_MD_STIER_SIGMA_TUNE", "1") != "0"
        and mode == "production"
        and n_atoms <= 1024
        and temperature_K > 600.0
    )
    ltier_sigma_tune = (
        os.getenv("DPA_MD_LTIER_SIGMA_TUNE", "1") != "0"
        and mode == "production"
        and n_atoms > 8000
        and temperature_K > 600.0
    )
    eff_sigma = float(env_sig) if env_sig else (
        5.5 if (tune or solid_tune or stier_sigma_tune or ltier_sigma_tune) else float(sigma_guard)
    )
    eff_sigma = max(eff_sigma, 1.0)
    dr_per_step_max = eff_sigma * sigma_v * float(dt_ps)

    if mode == "short_nve":
        # short_nve checks skin every single step (K=1); use 1.2 A skin so any Layer 3B
        # perturbation (>= 0.80 A) is guaranteed to exceed half-skin (0.60 A) and trigger
        # genuine dynamic neighbor-list rebuild while remaining fast and accurate.
        env_skin = os.environ.get("DPA_MD_SHORT_SKIN")
        r_skin = float(env_skin) if env_skin else 1.2
        return r_skin, 1, 1, 0.5 * r_skin

    # Production defaults tuned purely from physics (mobility & n_atoms) — silicon-proven
    # 0-rollback skin widths: keeps unique_image on S-tier (h_y=13.35 > 2*6.65 on A01-S) and
    # cell_v2 on all M/L boxes while minimizing neighbor-list rebuilds vs edge density.
    # Auto-widens up to 1.2 A if an extreme light-element high-T case has huge dr_per_step_max.
    # Classify mobility with the original guard. Reducing the predictive
    # guard must not move a liquid into the low-temperature skin regime.
    g6s_v19_tune = (
        mobility <= 0.010
        and not solid_tune
        and n_atoms <= 256
        and mode == "production"
        and os.getenv("DPA4C_V19_STIER", "1") != "0"
        and os.getenv("DPA_MD_V19_G6S_SKIN", "1") != "0"
    )
    if mobility <= 0.010:
        if solid_tune:
            base_skin = 0.95
        elif g6s_v19_tune:
            base_skin = 1.35
        else:
            base_skin = 0.70 if n_atoms > 2560 else (1.10 if n_atoms <= 256 else 0.55)
    elif mobility <= 0.015:
        base_skin = 0.45 if n_atoms > 4096 else 0.65
    else:
        if tune and os.getenv("DPA_MD_V16_SCHED", "1") != "0":
            base_skin = 0.80
        else:
            base_skin = 0.95 if n_atoms > 512 else 1.05
    default_skin = max(base_skin, min(1.2, 20.0 * dr_per_step_max))
    env_skin = os.environ.get("DPA_MD_SKIN")
    r_skin = float(env_skin) if env_skin else default_skin
    r_skin = max(r_skin, 0.4)

    half_skin = 0.5 * r_skin
    force_k = os.environ.get("DPA_MD_FORCE_K", "0") == "1"

    env_k = os.environ.get("DPA_MD_GRAPH_K", "").strip()
    env_kf = os.environ.get("DPA_MD_GRAPH_K_FRESH", "").strip()
    env_kr = os.environ.get("DPA_MD_GRAPH_K_REUSE", "").strip()

    if solid_tune:
        default_kf = 96
        default_kr = 48
    elif g6s_v19_tune:
        default_kf = 64
        default_kr = 32
    else:
        default_kf = (40 if n_atoms <= 4096 else 36) if t_eff <= 600.0 else (32 if n_atoms <= 4096 else 28)
        default_kr = 16 if t_eff <= 600.0 else (12 if n_atoms <= 4096 else 10)

    req_kf = int(env_kf) if env_kf else (int(env_k) if env_k else default_kf)
    req_kr = int(env_kr) if env_kr else (int(env_k) if env_k else default_kr)
    req_kf = max(1, req_kf)
    req_kr = max(1, req_kr)

    if dr_per_step_max > 0.0 and not force_k:
        # Fresh list has zero prior displacement -> safe up to 0.95 * half_skin under the predictive guard
        max_safe_kf = max(1, int(math.floor((0.95 * half_skin) / dr_per_step_max)))
        # Reused list reserves >= 0.55 * half_skin for predictive threshold
        max_safe_kr = max(1, int(math.floor((0.45 * half_skin) / dr_per_step_max)))
    else:
        max_safe_kf = req_kf
        max_safe_kr = req_kr

    k_fresh = min(req_kf, max_safe_kf)
    k_reuse = min(req_kr, max_safe_kr, k_fresh)
    dr_guard_reuse = k_reuse * dr_per_step_max
    rebuild_thresh = max(0.05, half_skin - dr_guard_reuse)
    return r_skin, k_fresh, k_reuse, rebuild_thresh


def select_skin_and_graph_k(
    temperature_K: float,
    min_mass_amu: float,
    dt_ps: float,
    n_atoms: int,
    *,
    mode: str = "production",
    sigma_guard: float = 8.0,
) -> Tuple[float, int, float]:
    """Backward-compatible wrapper returning `(r_skin, k_reuse, rebuild_thresh)`."""
    r_skin, _k_fresh, k_reuse, rebuild_thresh = select_skin_and_graph_ks(
        temperature_K, min_mass_amu, dt_ps, n_atoms, mode=mode, sigma_guard=sigma_guard
    )
    return r_skin, k_reuse, rebuild_thresh

"""Exact DeepMD learning-rate and EnergyLoss prefactor schedules."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple


def build_lr_and_pref_schedules(
    lr_cfg: Dict[str, Any],
    loss_cfg: Dict[str, Any],
    numb_steps: int,
) -> Tuple[List[float], List[float], List[float]]:
    """Precompute exact per-step (0..numb_steps-1) [lr, pref_e, pref_f] matching DeepMD pt_expt."""
    start_lr = float(lr_cfg.get("start_lr", 1e-4))
    stop_lr_raw = lr_cfg.get("stop_lr", None)
    if stop_lr_raw is not None:
        stop_lr = float(stop_lr_raw)
    elif lr_cfg.get("stop_lr_ratio") is not None:
        stop_lr = start_lr * float(lr_cfg["stop_lr_ratio"])
    else:
        stop_lr = 1e-8
    lr_type = str(lr_cfg.get("type", "exp")).lower()

    lr_fn = None
    try:
        from deepmd.dpmodel.utils.learning_rate import make_learning_rate_schedule
        sched = make_learning_rate_schedule(lr_cfg, int(numb_steps))
        lr_fn = lambda s: float(sched.value(int(s)))
    except Exception:
        lr_fn = None

    if lr_fn is None:
        if lr_type == "exp":
            decay_steps = int(lr_cfg.get("decay_steps", 500))
            stop_steps = int(lr_cfg.get("stop_steps", numb_steps))
            if "decay_rate" in lr_cfg and lr_cfg["decay_rate"] is not None:
                decay_rate = float(lr_cfg["decay_rate"])
            else:
                decay_rate = (stop_lr / start_lr) ** (float(decay_steps) / float(max(stop_steps, 1)))
            lr_fn = lambda s: start_lr * (decay_rate ** (int(s) // max(decay_steps, 1)))
        elif lr_type == "cosine":
            stop_steps = int(lr_cfg.get("stop_steps", numb_steps))
            def _cos_lr(s: int) -> float:
                frac = min(max(float(s) / float(max(stop_steps, 1)), 0.0), 1.0)
                return stop_lr + 0.5 * (start_lr - stop_lr) * (1.0 + math.cos(math.pi * frac))
            lr_fn = _cos_lr
        else:
            raise ValueError(f"Unsupported learning_rate.type={lr_type!r} without deepmd installed")

    start_pref_e = float(loss_cfg.get("start_pref_e", 0.02))
    limit_pref_e = float(loss_cfg.get("limit_pref_e", 1.0))
    start_pref_f = float(loss_cfg.get("start_pref_f", 1000.0))
    limit_pref_f = float(loss_cfg.get("limit_pref_f", 1.0))

    lrs: List[float] = []
    pref_es: List[float] = []
    pref_fs: List[float] = []
    inv_start_lr = 1.0 / max(start_lr, 1e-30)
    for step_idx in range(numb_steps):
        cur_lr = float(lr_fn(step_idx))
        coef = cur_lr * inv_start_lr
        pe = limit_pref_e + (start_pref_e - limit_pref_e) * coef
        pf = limit_pref_f + (start_pref_f - limit_pref_f) * coef
        lrs.append(cur_lr)
        pref_es.append(pe)
        pref_fs.append(pf)

    return lrs, pref_es, pref_fs

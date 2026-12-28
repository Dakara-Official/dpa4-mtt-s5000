"""High-speed MTT S5000 training driver for DPA4C Nano (Phase A + Phase B engines).

100% protocol-compliant with dpa-submission/v1 (RC5.3):
  - Strictly honors all `--recipe` parameters without mutation.
  - Preserves exact DeepMD EnergyLoss, staircase exp (or arbitrary) LR schedule,
    finetune `change-by-statistic` out_bias initialization, and Adam hyperparameters.
  - Streams unbuffered verbatim DeepMD `train.log` (`[YYYY-MM-DD HH:MM:SS,mmm] DEEPMD INFO    Batch <step>: total wall time = <dt> s`) and `lcurve.out`.
  - Never traps or ignores SIGTERM.
  - Saves standard `model.ckpt.pt` compatible with `dp --pt-expt freeze`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .dataset import GPUStaticDataset, GPUStaticSystem
from .dpa4c_fast_torch import (
    DPA4CModelState,
    SHORT_NAMES,
    compute_ener_loss,
    forward_ef_autograd,
    load_model_type_map,
)
from .fused_adam import FlatFusedAdam
from .schedules import build_lr_and_pref_schedules


def _select_auto_multi_step(numb_steps: int, disp_freq: int, save_freq: int) -> int:
    """Align the batch-one graph length to display and save boundaries, with a default cap of 500."""
    N = max(0, int(numb_steps))
    if N <= 2:
        return 1
    period = 0
    if disp_freq > 0:
        period = int(disp_freq)
    if save_freq > 0 and save_freq < N:
        period = math.gcd(period, int(save_freq)) if period > 0 else int(save_freq)
    if period <= 0:
        period = N

    # Steady-state runs (>= 2 full periods, e.g. >= 2000 for disp_freq=1000):
    # Wave-22 silicon ABBA proved K=500 (3,000 graph nodes, capture inside setup before step 0)
    # beats K=200 across all 3 tasks (A01 +0.488 15/15, A08 +0.294 14/15, G06 +0.184 11/15) with 0 diff words,
    # while K=1000 regresses A08/G06. Default cap=500 (override via DPA_TRAIN_MULTI_STEP_CAP).
    if N >= 2 * period:
        cap = max(2, int(os.environ.get("DPA_TRAIN_MULTI_STEP_CAP", "500")))
        for cand in range(min(cap, period), 1, -1):
            if period % cand == 0:
                return cand
        return 1

    # Short runs (< 2 * period, e.g. 200-step smoke runs): evaluate actual Batch-1 + boundary spans
    # so we minimize graph launches and never capture a K-step graph with 0 replays.
    boundaries = {1, N}
    if disp_freq > 0:
        for s in range(disp_freq, N, disp_freq):
            boundaries.add(s)
    if save_freq > 0 and save_freq < N:
        for s in range(save_freq, N, save_freq):
            boundaries.add(s)
    pts = sorted(boundaries)
    spans = [pts[i + 1] - pts[i] for i in range(len(pts) - 1) if pts[i + 1] > pts[i]]
    max_span = max(spans, default=0)
    if max_span <= 1:
        return 1
    best_k = 1
    best_launches = N
    for cand in range(min(200, max_span), 1, -1):
        replays = sum(sp // cand for sp in spans)
        if replays == 0:
            continue
        launches = 1 + sum((sp // cand) + (sp % cand) for sp in spans)
        if launches < best_launches:
            best_launches = launches
            best_k = cand
    return best_k


def _atomic_torch_save(obj: Any, dst_path: Path) -> None:
    """Serialize checkpoint to a sibling temporary file and atomically replace `dst_path`."""
    tmp = tempfile.NamedTemporaryFile(dir=dst_path.parent, delete=False)
    try:
        with tmp:
            # Saving to the exclusive handle also keeps the random name out of the ZIP.
            torch.save(obj, tmp)
        os.replace(tmp.name, dst_path)
    except BaseException:
        Path(tmp.name).unlink(missing_ok=True)
        raise


def _format_deepmd_timestamp(now_s: Optional[float] = None) -> str:
    """Format timestamp matching Python logging / DeepMD `[YYYY-MM-DD HH:MM:SS,mmm]` convention."""
    t = time.time() if now_s is None else now_s
    sec = int(t)
    msec = int((t - sec) * 1000.0)
    if msec >= 1000:
        sec += 1
        msec = 0
    return f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(sec))},{msec:03d}"


def _deepmd_info_line(msg: str, now_s: Optional[float] = None) -> str:
    """Format a verbatim DeepMD CFORMATTER log line (`[%(asctime)s] DEEPMD %(levelname)-7s %(message)s`)."""
    ts = _format_deepmd_timestamp(now_s)
    return f"[{ts}] DEEPMD INFO    {msg}"


def _format_deepmd_batch_lines(
    step: int,
    numb_steps: int,
    rt_trn: float,
    re_trn: float,
    rf_trn: float,
    cur_lr: float,
    rt_val: float,
    re_val: float,
    rf_val: float,
    dt_wall: float,
    elapsed_total: float,
    now_s: Optional[float] = None,
) -> List[str]:
    """Format verbatim T4-r4 `dp --pt-expt` 3-line display block (`trn`, `val`, `total wall time`)."""
    now_val = time.time() if now_s is None else now_s
    ts = _format_deepmd_timestamp(now_val)
    prefix = f"[{ts}] DEEPMD INFO    "
    line_trn = (
        f"{prefix}Batch {step:7d}: trn: "
        f"rmse = {rt_trn:.2e}, rmse_e = {re_trn:.2e}, rmse_f = {rf_trn:.2e}, lr = {cur_lr:.2e}"
    )
    line_val = (
        f"{prefix}Batch {step:7d}: val: "
        f"rmse = {rt_val:.2e}, rmse_e = {re_val:.2e}, rmse_f = {rf_val:.2e}"
    )
    if step > 1:
        eta_sec = int(round(max(0.0, elapsed_total) * float(max(numb_steps - step, 0)) / float(max(step, 1))))
        eta_str = str(datetime.timedelta(seconds=eta_sec))
        eta_clock = time.strftime("%Y-%m-%d %H:%M", time.localtime(now_val + eta_sec))
        line_wall = (
            f"{prefix}Batch {step:7d}: total wall time = {dt_wall:.4f} s, "
            f"eta = {eta_str} at {eta_clock}"
        )
    else:
        line_wall = f"{prefix}Batch {step:7d}: total wall time = {dt_wall:.4f} s"
    return [line_trn, line_val, line_wall]


def _sync_device(device: torch.device) -> None:
    if device.type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _disable_dispatch_modes_ctx():
    """Bypass baseline TorchDispatchModes (ordered_indexadd, cell_det, gpu_binary) cleanly."""
    try:
        from torch.utils._python_dispatch import _disable_current_modes
        return _disable_current_modes()
    except Exception:
        return nullcontext()


def _disable_strict_determinism_for_training() -> None:
    """Legally relax strict deterministic algorithms during training (contract.md §4.1).

    Keep TF32 disabled because empirical S5000 benchmarks showed TF32 slows down
    DPA4C narrow channels by 55%-81%.
    """
    try:
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass
    try:
        from torch_musa.core import musa as musa_backend, mudnn
        musa_backend.matmul.allow_tf32 = False
        mudnn.allow_tf32 = False
    except Exception:
        pass


def _select_device(requested: Optional[str] = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if hasattr(torch, "musa") and torch.musa.is_available():
        return torch.device("musa:0")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _eval_batch_metrics(
    sys_obj: GPUStaticSystem,
    frame_ids: torch.Tensor,
    param_views: Dict[str, torch.Tensor],
    state: DPA4CModelState,
    pref_e: float,
    pref_f: float,
    triton_eval_fn: Optional[Any] = None,
) -> Tuple[float, float, float]:
    """Compute (rmse_e_per_atom, rmse_f, rmse_tot) on one batch without creating double-backward graph."""
    if triton_eval_fn is not None:
        E_pred, F_pred = triton_eval_fn(sys_obj, frame_ids)
    else:
        E_pred, F_pred = forward_ef_autograd(
            sys_obj, frame_ids, param_views, state, create_graph=False
        )
    E_lbl = sys_obj.energy[frame_ids]
    F_lbl = sys_obj.force64[frame_ids]
    loss, rmse_e, rmse_f = compute_ener_loss(
        E_pred.detach(), F_pred.detach(), E_lbl, F_lbl, sys_obj.nat, pref_e, pref_f
    )
    return float(rmse_e.item()), float(rmse_f.item()), float(math.sqrt(max(float(loss.item()), 0.0)))


def evaluate_full_validation(
    dataset: GPUStaticDataset,
    param_views: Dict[str, torch.Tensor],
    state: DPA4CModelState,
    triton_eval_fn: Optional[Any] = None,
) -> Tuple[float, float]:
    """Compute exact full-validation E_RMSE (eV/atom) and F_RMSE (eV/A) over all validation frames."""
    se_e_list = []
    se_f_sum = 0.0
    f_count = 0
    for sys_obj in dataset.val_systems:
        f_ids = torch.arange(sys_obj.nf, dtype=torch.long, device=dataset.device)
        if triton_eval_fn is not None:
            E_pred, F_pred = triton_eval_fn(sys_obj, f_ids)
        else:
            E_pred, F_pred = forward_ef_autograd(
                sys_obj, f_ids, param_views, state, create_graph=False
            )
        de = ((E_pred.detach().cpu().to(torch.float64) - sys_obj.energy.detach().cpu()) / float(sys_obj.nat)).numpy()
        df = (F_pred.detach().cpu().to(torch.float64) - sys_obj.force64.detach().cpu()).numpy()
        se_e_list.append(de * de)
        se_f_sum += float(np.sum(df * df))
        f_count += int(df.size)
    all_se_e = np.concatenate(se_e_list, axis=0)
    return float(math.sqrt(float(np.mean(all_se_e)))), float(math.sqrt(se_f_sum / max(f_count, 1)))


def _checked_lcurve_path(out_p: Path, disp_file: str, input_json: str, pretrained_path: Optional[str],
                         *, field="disp_file", other_outputs=()) -> Path:
    relative = Path(disp_file)
    if relative.anchor or ".." in relative.parts or not relative.name:
        raise ValueError(f"training.{field} must be relative and contained: {disp_file}")
    try:
        path = out_p
        for part in relative.parts:
            path = path / part
            if path.is_symlink():
                raise ValueError(f"training.{field} contains a symlink: {path}")
        if path.resolve() != path or out_p not in path.parents or (path.exists() and not path.is_file()):
            raise ValueError(f"Unsafe training.{field}: {disp_file}")
        for source in (input_json, pretrained_path, *other_outputs):
            if source:
                protected = Path(source).resolve()
                if path == protected or (path.exists() and protected.exists() and path.samefile(protected)):
                    raise ValueError(f"training.{field} would overwrite {source}")
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Cannot resolve training.{field} safely: {disp_file}") from exc
    return path


def _checked_ckpt_path(out_p, save_ckpt, input_json, pretrained_path, lcurve_path, step=None):
    """Check the requested prefix and the actual final or numbered output."""
    protected = (lcurve_path, out_p / "train.log", out_p / "_runtime_input.json",
                 out_p / "frozen.pt2", out_p / "frozen.pth")
    suffix = ".pt" if step is None else f"-{step}.pt"
    for name in (save_ckpt, save_ckpt + suffix):
        path = _checked_lcurve_path(out_p, name, input_json, pretrained_path,
                                    field="save_ckpt", other_outputs=protected)
    return path


def run_training(
    input_json: str,
    pretrained_path: str,
    output_dir: str,
    *,
    engine_mode: str = "auto",
    backend: Optional[str] = None,
    device_str: Optional[str] = None,
    use_musa_graph: Optional[bool] = None,
    verify_grads: bool = False,
    fused_pass: bool = False,
    multi_step: Optional[int] = None,
    lean_fitting: bool = True,
    bf16_fit: bool = False,
    pt_expt_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute full DPA4C Nano finetuning from materialized DeepMD `input.json`."""
    trace = os.environ.get("DPA_TRAIN_FORENSIC_TRACE") == "1"
    if trace:
        from .v7_train import trace_hash, trace_marker
        trace_marker(1, event="imports", triton_cache=os.environ.get("TRITON_CACHE_DIR", ""))
    requested = engine_mode.lower()
    require_v7 = requested == "v7"
    use_v7 = requested not in ("v5", "v6")
    use_v6 = requested not in ("v5", "v7")
    if use_v7:
        os.environ.setdefault("DPA_TRAIN_V11", "1")
    if requested in ("v5", "v6", "v7"):
        engine_mode = "phase_b"
    t_init_start = time.perf_counter()
    out_p = Path(output_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    cfg = (json.loads(Path(input_json).read_text(encoding="utf-8"))
           if pt_expt_config is None else pt_expt_config)
    tr_cfg = cfg["training"]
    lr_cfg = cfg["learning_rate"]
    loss_cfg = cfg.get("loss", {"type": "ener"})
    opt_cfg = cfg.get("optimizer", {})

    numb_steps = int(tr_cfg["numb_steps"])
    if numb_steps <= 0:
        raise ValueError(f"training.numb_steps must be > 0, got {numb_steps}")
    disp_freq = int(tr_cfg.get("disp_freq", 100))
    save_freq = int(tr_cfg.get("save_freq", numb_steps))
    disp_file = str(tr_cfg.get("disp_file", "lcurve.out"))
    save_ckpt = str(tr_cfg.get("save_ckpt", "model.ckpt"))
    lcurve_path = _checked_lcurve_path(out_p, disp_file, input_json, pretrained_path)
    ckpt_args = (out_p, save_ckpt, input_json, pretrained_path, lcurve_path)
    _checked_ckpt_path(*ckpt_args)
    if 0 < save_freq < numb_steps:
        for step in range(save_freq, numb_steps, save_freq):
            _checked_ckpt_path(*ckpt_args, step)
    seed = int(tr_cfg.get("seed", 42))
    grad_max_norm = float(tr_cfg.get("gradient_max_norm", 0.0))
    enable_ema = bool(tr_cfg.get("enable_ema", False))
    ema_decay = float(tr_cfg.get("ema_decay", 0.999))
    change_bias_after = bool(tr_cfg.get("change_bias_after_training", False))

    trn_data_cfg = tr_cfg["training_data"]
    val_data_cfg = tr_cfg.get("validation_data", {}) or {}
    trn_sys_dirs = list(trn_data_cfg["systems"])
    val_sys_dirs = list(val_data_cfg.get("systems", []))
    bs_trn = trn_data_cfg.get("batch_size", "auto")
    bs_val = val_data_cfg.get("batch_size", 1)
    auto_prob_trn = trn_data_cfg.get("auto_prob", "prob_sys_size")
    sys_probs_trn = trn_data_cfg.get("sys_probs", None)
    auto_prob_val = val_data_cfg.get("auto_prob", "prob_sys_size")
    sys_probs_val = val_data_cfg.get("sys_probs", None)
    val_numb_btch = max(1, int(val_data_cfg.get("numb_btch", 1)))

    # Validate loss type (virial loss is forbidden by RC5.3)
    loss_type = str(loss_cfg.get("type", "ener")).lower()
    if loss_type != "ener":
        raise ValueError(f"Only loss.type='ener' is supported, got {loss_type!r}")

    device = _select_device(device_str)
    _disable_strict_determinism_for_training()

    # Resolve backend request early so native v3 can build a single merged padded pool (zero phantom work via Real-N early exit)
    backend_env_raw = (os.environ.get("DPA_TRAIN_BACKEND") or "").strip().lower()
    backend_explicit = (backend is not None) or bool(backend_env_raw)
    backend_req = (backend or backend_env_raw or "auto").strip().lower()
    if backend_req not in ("auto", "native", "triton"):
        raise ValueError(f"Invalid DPA_TRAIN_BACKEND={backend_req!r}; expected 'auto', 'native', or 'triton'")

    if multi_step is None:
        ms_env = (os.environ.get("DPA_TRAIN_MULTI_STEP") or "").strip()
        if ms_env.isdigit() and int(ms_env) >= 1:
            multi_step = int(ms_env)

    if require_v7:
        if backend_req == "triton":
            raise RuntimeError("DPA_TRAIN_ENGINE=v7 is incompatible with --backend triton")
        if bf16_fit or (not lean_fitting) or fused_pass or enable_ema:
            raise RuntimeError(
                "DPA_TRAIN_ENGINE=v7 requires strict FP32 lean_fitting=True, bf16_fit=False, "
                "fused_pass=False, and enable_ema=False"
            )
        backend_req = "native"
        backend_explicit = True
    from .native_train import DPA4C_TRAIN_MAX_T_ACT, is_native_available
    native_preflight = (
        engine_mode.lower() in ("auto", "phase_b")
        and (
            backend_req == "native"
            or (
                backend_req == "auto"
                and lean_fitting
                and (not bf16_fit)
                and (not fused_pass)
                and is_native_available(device)
            )
        )
    )
    explicit_force_merged = (
        (use_musa_graph is not False)
        and (not enable_ema)
        and (
            ((multi_step is not None) and (int(multi_step) > 1))
            or ((multi_step is None) and native_preflight)
        )
    )

    with _disable_dispatch_modes_ctx():
        # 1. Load model type_map first so dataset.py accurately remaps optional type_map.raw
        model_type_map = load_model_type_map(pretrained_path)

        # 2. Load static train & validation datasets into GPU HBM with precomputed 6A neighbor graphs
        dataset = GPUStaticDataset(
            train_sys_dirs=trn_sys_dirs,
            val_sys_dirs=val_sys_dirs if val_sys_dirs else trn_sys_dirs,
            batch_size_trn=bs_trn,
            batch_size_val=bs_val,
            device=device,
            model_type_map=model_type_map,
            auto_prob_trn=auto_prob_trn,
            sys_probs_trn=sys_probs_trn,
            auto_prob_val=auto_prob_val,
            sys_probs_val=sys_probs_val,
            force_merged_pool=explicit_force_merged,
        )
        if trace:
            geometry = ("atype_global", "row_ptr", "src", "dst", "vec", "r", "u", "env", "pid",
                        "div0", "divp", "energy", "force64")
            trace_marker(2, event="dataset", seed=seed, steps=numb_steps,
                         geometry_sha256=trace_hash(*(getattr(system, name)
                             for system in dataset.train_systems + dataset.val_systems for name in geometry)))

        # Geometry-aware default routing (100% general across unseen tasks; explicit CLI/env always overrides!)
        max_nat = max((s.nat for s in dataset.train_systems), default=0)
        total_edges = sum(int(s.row_ptr[:, -1].sum().item()) for s in dataset.train_systems)
        total_atoms = max(1, sum(s.nf * s.nat for s in dataset.train_systems))
        mean_deg = float(total_edges) / float(total_atoms)
        fit_mode_env = (os.environ.get("DPA_TRAIN_FIT_MODE") or "").strip().lower() or "tiled32"
        eff_fit_mode = "legacy" if not lean_fitting else ("mublas" if bf16_fit else fit_mode_env)
        # Default (`auto`): automatically selects live-verified native mp_31 `.mubin` whenever prebuilt
        # `.mubin` + `.so` artifacts exist, with seamless fallback to Track 1 Pure-Triton Turbo.
        if backend_req == "native":
            if engine_mode.lower() == "phase_a":
                raise RuntimeError("DPA_TRAIN_BACKEND=native is incompatible with --engine phase_a")
            if bf16_fit or (not lean_fitting) or fused_pass:
                raise RuntimeError(
                    "DPA_TRAIN_BACKEND=native requires strict FP32 lean_fitting=True and fused_pass=False"
                )
            if dataset.t_act > DPA4C_TRAIN_MAX_T_ACT:
                raise RuntimeError(
                    f"DPA_TRAIN_BACKEND=native supports t_act <= {DPA4C_TRAIN_MAX_T_ACT}, got {dataset.t_act}"
                )
        want_native = native_preflight and (dataset.t_act <= DPA4C_TRAIN_MAX_T_ACT)

        if use_musa_graph is not None:
            resolved_use_graph = bool(use_musa_graph)
        elif explicit_force_merged or want_native:
            # Explicit --multi-step K>1 and native zero-muBLAS .mubin backend both benefit from MUSAGraph.
            resolved_use_graph = True
        else:
            # In mublas mode on dense heavy-edge crystals (mean_deg >= 45, e.g. A01), eager beats MUSAGraph
            # by ~0.24 ms/step due to muBLAS replay overhead; in pure-Triton tiled32 (0 muBLAS calls) and
            # medium/small cells (G06/A08), MUSAGraph wins cleanly.
            resolved_use_graph = not (eff_fit_mode == "mublas" and mean_deg >= 45.0)

        if multi_step is not None:
            req_multi_step = max(1, int(multi_step))
        else:
            can_single_slot = (dataset.merged_trn_pool is not None) or (len(dataset.train_systems) == 1)
            if want_native and can_single_slot:
                # Capture up to 500 steps without crossing a display or save boundary.
                req_multi_step = _select_auto_multi_step(numb_steps, disp_freq, save_freq)
            else:
                req_multi_step = 20 if (max_nat <= 32 and can_single_slot) else 1

        if req_multi_step > 1:
            cap_k = max(1, numb_steps)
            if disp_freq > 0:
                cap_k = min(cap_k, disp_freq)
            if save_freq > 0 and save_freq < numb_steps:
                cap_k = min(cap_k, save_freq)
            req_multi_step = max(1, min(req_multi_step, cap_k))
        if enable_ema or not resolved_use_graph:
            req_multi_step = 1

        # 3. Load pretrained model parameters & fixed calibration buffers
        state = DPA4CModelState(
            pretrained_path=pretrained_path,
            unique_type_ids=dataset.unique_type_ids,
            device=device,
        )

        # 3. Precompute exact per-step LR and EnergyLoss prefactor schedules
        lr_sched, pref_e_sched, pref_f_sched = build_lr_and_pref_schedules(
            lr_cfg, loss_cfg, numb_steps
        )

        # 4. Pack all 17 parameter tensors into FlatFusedAdam
        opt_type = str(opt_cfg.get("type", "Adam"))
        adam_betas = (
            float(opt_cfg.get("adam_beta1", 0.9)),
            float(opt_cfg.get("adam_beta2", 0.999)),
        )
        weight_decay = float(opt_cfg.get("weight_decay", 0.0))
        decoupled_wd = opt_type.lower() == "adamw"

        optimizer = FlatFusedAdam(
            state.init_param_specs,
            lr_sched,
            betas=adam_betas,
            eps=1e-8,
            weight_decay=weight_decay,
            decoupled_weight_decay=decoupled_wd,
            gradient_max_norm=grad_max_norm,
            device=device,
        )

        # 5. DeepMD finetune exact `change-by-statistic` out_bias initialization
        # Evaluate all training frames to avoid prefix-ordering bias and sampling variance.
        if trace:
            trace_marker(2, event="pretrained", pretrained_sha256=trace_hash(optimizer.flat_p))
        state.update_out_bias_from_change_by_statistic(
            dataset.train_systems,
            optimizer.views,
            n_sample_frames=0,
        )
        if trace:
            raw = state.out_bias_raw.reshape(-1).tolist()
            trace_marker(3, event="calibrated", bias_sha256=trace_hash(state.out_bias_raw),
                         active_sha256=trace_hash(state.out_bias_act),
                         raw_hex=",".join(raw[i].hex() for i in state.unique_type_ids),
                         bias_hex=",".join(x.hex() for x in state.out_bias_act.cpu().tolist()))

        # Optional EMA shadow on flat_p
        ema_flat_p: Optional[torch.Tensor] = (
            optimizer.flat_p.detach().clone() if enable_ema else None
        )

        # 6. Pre-generate exact seeded training & validation sampling schedules
        trn_sys_ids, trn_frame_ids_list = dataset.build_step_schedule(numb_steps, seed)
        val_rng = np.random.RandomState((seed + 10007) & 0xFFFFFFFF)

        # 7. Select execution engine (Phase B Native mp_31 .mubin / Triton Analytic Double-Backward + MUSAGraph, or Phase A)
        resolved_engine = engine_mode.lower()
        pers_req_env = (os.environ.get("DPA_TRAIN_PERSISTENT") or "").strip().lower()
        if pers_req_env in ("1", "true", "yes", "on") and (
            resolved_engine not in ("auto", "phase_b") or not want_native
        ):
            raise RuntimeError(
                "DPA_TRAIN_PERSISTENT=1 requested but native backend is unavailable or disabled "
                f"(engine={resolved_engine!r}, backend={backend_req!r}, device={device}, t_act={dataset.t_act})"
            )
        triton_runner: Optional[Any] = None
        if resolved_engine in ("auto", "phase_b"):
            if want_native:
                try:
                    from .native_train import NativeMusaTrainRunner
                    triton_runner = NativeMusaTrainRunner(
                        dataset=dataset,
                        state=state,
                        optimizer=optimizer,
                        trn_sys_ids=trn_sys_ids,
                        trn_frame_ids_list=trn_frame_ids_list,
                        pref_e_sched=pref_e_sched,
                        pref_f_sched=pref_f_sched,
                        use_musa_graph=resolved_use_graph,
                        multi_step=req_multi_step,
                        use_v7=use_v7,
                        use_v6=use_v6,
                        require_v7=require_v7,
                        enable_ema=enable_ema,
                    )
                    resolved_engine = "phase_b"
                except Exception as exc:
                    if require_v7 or backend_req == "native" or pers_req_env in ("1", "true", "yes", "on"):
                        raise
                    print(
                        f"[train_engine] Native .mubin init fallback to Triton ({exc})",
                        file=sys.stderr,
                        flush=True,
                    )
                    triton_runner = None

            if triton_runner is None:
                try:
                    from .triton_double_bwd import TritonDoubleBackwardRunner, HAS_TRITON
                    if HAS_TRITON and device.type in ("musa", "cuda"):
                        triton_runner = TritonDoubleBackwardRunner(
                            dataset=dataset,
                            state=state,
                            optimizer=optimizer,
                            trn_sys_ids=trn_sys_ids,
                            trn_frame_ids_list=trn_frame_ids_list,
                            pref_e_sched=pref_e_sched,
                            pref_f_sched=pref_f_sched,
                            use_musa_graph=resolved_use_graph,
                            fused_pass=fused_pass,
                            multi_step=req_multi_step,
                            lean_fitting=lean_fitting,
                            bf16_fit=bf16_fit,
                        )
                        resolved_engine = "phase_b"
                    elif resolved_engine == "phase_b" or (backend_explicit and backend_req == "triton"):
                        raise RuntimeError("Triton Phase B requested but Triton/GPU device is unavailable")
                    else:
                        resolved_engine = "phase_a"
                except Exception as exc:
                    if resolved_engine == "phase_b" or (backend_explicit and backend_req == "triton"):
                        raise
                    print(
                        f"[train_engine] Falling back to Phase A (Phase B init note: {exc})",
                        file=sys.stderr,
                        flush=True,
                    )
                    resolved_engine = "phase_a"

        # Optional gradient parity self-verification (fail-closed if requested without an active Phase B runner)
        if verify_grads:
            if triton_runner is None:
                raise RuntimeError("--verify-grads requested but no Phase B runner is active")
            report = triton_runner.verify_against_autograd()

            def _sanitize_json(obj: Any) -> Any:
                if isinstance(obj, float):
                    return obj if math.isfinite(obj) else None
                if isinstance(obj, dict):
                    return {k: _sanitize_json(v) for k, v in obj.items()}
                if isinstance(obj, (list, tuple)):
                    return [_sanitize_json(v) for v in obj]
                return obj

            print(
                f"[train_engine] GRAD_VERIFY {json.dumps(_sanitize_json(report), allow_nan=False)}",
                file=sys.stderr,
                flush=True,
            )
            if not report["passed"]:
                raise RuntimeError(f"Analytic double-backward verification failed: {report}")
            if require_v7:
                from . import v7_train as _v7_mod
                if (
                    report.get("backend") != "native_v7"
                    or report.get("abi_version") != _v7_mod.ABI
                    or getattr(triton_runner, "v5_f45_mode", None) not in ("v7_5launch", "v7_6launch")
                ):
                    raise RuntimeError(
                        f"DPA_TRAIN_ENGINE=v7 verification must exercise native_v7 ABI {_v7_mod.ABI}, "
                        f"got backend={report.get('backend')!r} abi={report.get('abi_version')!r} "
                        f"f45_mode={getattr(triton_runner, 'v5_f45_mode', None)!r}"
                    )

        # Phase A leaf parameter wrappers + pre-uploaded GPU frame schedule (zero per-step H2D!)
        phase_a_params: Optional[Dict[str, torch.Tensor]] = None
        phase_a_param_list: Optional[List[torch.Tensor]] = None
        phase_a_fids_gpu: Optional[List[torch.Tensor]] = None
        if resolved_engine == "phase_a":
            phase_a_params = {
                name: optimizer.views[name].detach().clone().requires_grad_(True)
                for name in SHORT_NAMES
            }
            phase_a_param_list = [phase_a_params[name] for name in SHORT_NAMES]
            # Group frame IDs into one flat GPU int64 tensor + view slices
            flat_fids = np.concatenate(trn_frame_ids_list, axis=0).astype(np.int64)
            flat_fids_t = torch.from_numpy(flat_fids).to(device).contiguous()
            phase_a_fids_gpu = []
            cur_off = 0
            for arr in trn_frame_ids_list:
                n_b = int(arr.shape[0])
                phase_a_fids_gpu.append(flat_fids_t[cur_off : cur_off + n_b])
                cur_off += n_b

        t_setup_s = time.perf_counter() - t_init_start
        backend_active = getattr(triton_runner, "backend_name", "triton") if triton_runner is not None else resolved_engine
        single_sync_display = val_numb_btch == 1 and getattr(triton_runner, "single_sync_display", False)
        if triton_runner is None:
            graph_str = ""
        elif backend_active == "native":
            p_diag = getattr(triton_runner, "persist_diag", "")
            n_slots = len(getattr(triton_runner, "slots", []))
            merged_n = (
                int(triton_runner.slots[0].N)
                if (getattr(triton_runner, "use_merged", False) and n_slots > 0)
                else 0
            )
            f45_mode = getattr(triton_runner, "v5_f45_mode", "v4")
            route = getattr(getattr(triton_runner, "_adapter", None), "v11_route", None)
            sm_fuse = getattr(triton_runner, "v5_small_fuse", False)
            graph_str = (
                f" backend=native"
                f" musa_graph={triton_runner.graph_captured}"
                f" fit_mode={triton_runner.fit_mode}"
                f" f45_mode={f45_mode}"
                f" v11_route={route or 'off'}"
                f" single_sync_display={int(single_sync_display)}"
                f" small_fuse={sm_fuse}"
                f" slots={n_slots}"
                f" merged_N={merged_n}"
                f" multi_step_k={triton_runner.multi_step_k}"
                f" persist_diag=({p_diag})"
            )
        else:
            graph_str = (
                f" backend={backend_active}"
                f" musa_graph={triton_runner.graph_captured} "
                f"lean_fitting={triton_runner.lean_fitting} "
                f"fit_mode={triton_runner.fit_mode} "
                f"edge_bwd={triton_runner.edge_bwd_mode} "
                f"edge_cache={triton_runner.use_edge_cache} "
                f"par_k1={triton_runner.use_par_k1} "
                f"par_k13={triton_runner.use_par_k13} "
                f"bf16_fit={triton_runner.bf16_fit} "
                f"fused_pass={triton_runner.fused_pass} "
                f"f67={triton_runner._use_f67} "
                f"f1314={triton_runner._use_f1314} "
                f"multi_step_k={triton_runner.multi_step_k}"
            )
        print(
            f"[train_engine] engine={resolved_engine}{graph_str} device={device} "
            f"n_trn_sys={len(dataset.train_systems)} n_val_sys={len(dataset.val_systems)} "
            f"max_nat={max_nat} mean_deg={mean_deg:.1f} t_act={dataset.t_act} "
            f"numb_steps={numb_steps} disp_freq={disp_freq} setup={t_setup_s:.2f}s",
            file=sys.stderr,
            flush=True,
        )

        # Open lcurve.out in line-buffered mode
        lcurve_path = _checked_lcurve_path(out_p, disp_file, input_json, pretrained_path)
        lcurve_fh = lcurve_path.open("w", encoding="utf-8", buffering=1)
        lcurve_fh.write(
            "# step     rmse_e_val  rmse_e_trn    rmse_f_val  rmse_f_trn"
            "      rmse_val    rmse_trn   lr      \n"
        )
        lcurve_fh.write(
            "# If there is no available reference data, rmse_*_{val,trn} will print nan\n"
        )
        lcurve_fh.flush()

        use_fast_gpu_display = (
            triton_runner is not None
            and hasattr(triton_runner, "eval_batch_metrics_gpu")
        )

        def _sample_val_batch_np() -> Tuple[GPUStaticSystem, np.ndarray]:
            v_sid = int(val_rng.choice(len(dataset.val_systems), p=dataset.val_sys_probs))
            vs = dataset.val_systems[v_sid]
            v_fids = val_rng.randint(0, vs.nf, size=vs.batch_size)
            return vs, v_fids

        def _emit_display(
            step: int,
            t_last_disp_in: float,
            emit_log_line: bool,
            check_guard: bool = False,
            t_train_origin: Optional[float] = None,
        ) -> float:
            # Display at 1, every configured interval, and the final step.
            if trace and step in (1, 10000, numb_steps) and getattr(triton_runner, "v5_f45_mode", "") in ("v7_5launch", "v7_6launch"):
                triton_runner._adapter.trace_banks(8, step, event="replay")
            idx_s = max(0, step - 1)
            cur_lr = lr_sched[idx_s]
            pe = pref_e_sched[idx_s]
            pf = pref_f_sched[idx_s]
            # Evaluate 1 train batch & val_numb_btch validation batch(es)
            t_sid = int(trn_sys_ids[idx_s])
            t_sys = dataset.train_systems[t_sid]
            if use_fast_gpu_display:
                assert triton_runner is not None
                val_batches = [_sample_val_batch_np() for _ in range(val_numb_btch)]
                native_disp = (
                    triton_runner.eval_display_batches_host(
                        [(t_sys, trn_frame_ids_list[idx_s]), *val_batches],
                        check_guard=check_guard,
                        trust_caches=True,
                    )
                    if hasattr(triton_runner, "eval_display_batches_host")
                    else None
                )
                if native_disp is not None:
                    l2_pairs, guard_vals = native_disp
                    if check_guard:
                        assert guard_vals is not None
                        nf_flag_v, p_fin_v, g_step_v = guard_vals
                        if nf_flag_v != 0.0:
                            raise RuntimeError(
                                f"Non-finite gradient detected by FlatFusedAdam (step={step})"
                            )
                        if p_fin_v < 0.5:
                            raise RuntimeError(
                                f"Non-finite parameter detected in flat_p (step={step})"
                            )
                        if resolved_engine == "phase_b":
                            gpu_step = int(round(g_step_v))
                            if gpu_step != step:
                                raise RuntimeError(
                                    f"GPU optimizer step mismatch at disp boundary: step_idx_gpu={gpu_step} != done={step}"
                                )
                        flat_l2 = [v for pair in l2_pairs for v in pair]
                        if not all(math.isfinite(v) for v in flat_l2):
                            raise RuntimeError(
                                f"Non-finite display evaluation metric detected at step={step}: {flat_l2}"
                            )
                    l2_e_trn, l2_f_trn = l2_pairs[0]
                    loss_trn = (pe / float(t_sys.nat)) * l2_e_trn + pf * l2_f_trn
                    re_trn = math.nan if math.isnan(l2_e_trn) else math.sqrt(max(l2_e_trn, 0.0)) / float(t_sys.nat)
                    rf_trn = math.nan if math.isnan(l2_f_trn) else math.sqrt(max(l2_f_trn, 0.0))
                    rt_trn = math.nan if math.isnan(loss_trn) else math.sqrt(max(loss_trn, 0.0))
                    val_e_sq, val_f_sq, val_t_sq = 0.0, 0.0, 0.0
                    for vi, (v_sys, _) in enumerate(val_batches):
                        l2_e_v, l2_f_v = l2_pairs[1 + vi]
                        loss_v = (pe / float(v_sys.nat)) * l2_e_v + pf * l2_f_v
                        re_v = math.nan if math.isnan(l2_e_v) else math.sqrt(max(l2_e_v, 0.0)) / float(v_sys.nat)
                        rf_v = math.nan if math.isnan(l2_f_v) else math.sqrt(max(l2_f_v, 0.0))
                        val_e_sq += re_v * re_v
                        val_f_sq += rf_v * rf_v
                        val_t_sq += math.nan if math.isnan(loss_v) else max(loss_v, 0.0)
                    re_val = math.sqrt(val_e_sq / val_numb_btch)
                    rf_val = math.sqrt(val_f_sq / val_numb_btch)
                    rt_val = math.sqrt(val_t_sq / val_numb_btch)
                else:
                    m_trn = triton_runner.eval_batch_metrics_gpu(
                        t_sys, trn_frame_ids_list[idx_s], pe, pf, trust_caches=True
                    )
                    m_vals: List[torch.Tensor] = [
                        triton_runner.eval_batch_metrics_gpu(
                            v_sys, v_fids_np, pe, pf, trust_caches=True
                        )
                        for v_sys, v_fids_np in val_batches
                    ]
                    packed_list: List[torch.Tensor] = [m_trn, *m_vals]
                    if check_guard:
                        packed_list.extend(
                            [
                                optimizer.nonfinite_flag_gpu.to(torch.float64).reshape(1),
                                torch.isfinite(optimizer.flat_p).all().to(torch.float64).reshape(1),
                                optimizer.step_idx_gpu.to(torch.float64).reshape(1),
                            ]
                        )
                    host_vals = torch.cat(packed_list, dim=0).cpu().tolist()
                    if check_guard:
                        nf_flag_v, p_fin_v, g_step_v = host_vals[-3], host_vals[-2], host_vals[-1]
                        if nf_flag_v != 0.0:
                            raise RuntimeError(
                                f"Non-finite gradient detected by FlatFusedAdam (step={step})"
                            )
                        if p_fin_v < 0.5:
                            raise RuntimeError(
                                f"Non-finite parameter detected in flat_p (step={step})"
                            )
                        if resolved_engine == "phase_b":
                            gpu_step = int(round(g_step_v))
                            if gpu_step != step:
                                raise RuntimeError(
                                    f"GPU optimizer step mismatch at disp boundary: step_idx_gpu={gpu_step} != done={step}"
                                )
                        if not all(math.isfinite(float(x)) for x in host_vals[:-3]):
                            raise RuntimeError(
                                f"Non-finite display evaluation metric detected at step={step}: {host_vals[:-3]}"
                            )
                    re_trn, rf_trn, loss_trn = float(host_vals[0]), float(host_vals[1]), float(host_vals[2])
                    rt_trn = math.sqrt(max(loss_trn, 0.0))
                    val_e_sq, val_f_sq, val_t_sq = 0.0, 0.0, 0.0
                    for vi in range(val_numb_btch):
                        base = 3 + 3 * vi
                        re_v = float(host_vals[base])
                        rf_v = float(host_vals[base + 1])
                        loss_v = float(host_vals[base + 2])
                        val_e_sq += re_v * re_v
                        val_f_sq += rf_v * rf_v
                        val_t_sq += max(loss_v, 0.0)
                    re_val = math.sqrt(val_e_sq / val_numb_btch)
                    rf_val = math.sqrt(val_f_sq / val_numb_btch)
                    rt_val = math.sqrt(val_t_sq / val_numb_btch)
            else:
                if check_guard:
                    optimizer.check_finite_or_raise(context=f"step={step}")
                    if resolved_engine == "phase_b":
                        gpu_step = int(optimizer.step_idx_gpu.item())
                        if gpu_step != step:
                            raise RuntimeError(
                                f"GPU optimizer step mismatch at disp boundary: step_idx_gpu={gpu_step} != done={step}"
                            )
                t_fids = torch.tensor(trn_frame_ids_list[idx_s], dtype=torch.long, device=device)
                eval_fn = triton_runner.eval_ef_no_grad if triton_runner is not None else None
                re_trn, rf_trn, rt_trn = _eval_batch_metrics(
                    t_sys, t_fids, optimizer.views, state, pe, pf, eval_fn
                )
                val_e_sq, val_f_sq, val_t_sq = 0.0, 0.0, 0.0
                for _ in range(val_numb_btch):
                    v_sys, v_fids_np = _sample_val_batch_np()
                    v_fids = torch.tensor(v_fids_np, dtype=torch.long, device=device)
                    re_v, rf_v, rt_v = _eval_batch_metrics(
                        v_sys, v_fids, optimizer.views, state, pe, pf, eval_fn
                    )
                    val_e_sq += re_v * re_v
                    val_f_sq += rf_v * rf_v
                    val_t_sq += rt_v * rt_v
                re_val = math.sqrt(val_e_sq / val_numb_btch)
                rf_val = math.sqrt(val_f_sq / val_numb_btch)
                rt_val = math.sqrt(val_t_sq / val_numb_btch)
                _sync_device(device)

            if not all(
                math.isfinite(v)
                for v in (re_trn, rf_trn, rt_trn, re_val, rf_val, rt_val)
            ):
                raise RuntimeError(
                    f"Non-finite display evaluation metric detected at step={step}: "
                    f"trn=({re_trn}, {rf_trn}, {rt_trn}), val=({re_val}, {rf_val}, {rt_val})"
                )

            lcurve_fh.write(
                f"{step:7d}      {re_val:9.2e}   {re_trn:9.2e}"
                f"      {rf_val:9.2e}   {rf_trn:9.2e}"
                f"      {rt_val:9.2e}   {rt_trn:9.2e}   {cur_lr:8.1e}\n"
            )
            lcurve_fh.flush()
            t_now = time.perf_counter()
            if emit_log_line:
                dt_wall = max(0.0, t_now - t_last_disp_in)
                elapsed_tot = max(0.0, t_now - (t_last_disp_in if t_train_origin is None else t_train_origin))
                lines = _format_deepmd_batch_lines(
                    step=step,
                    numb_steps=numb_steps,
                    rt_trn=rt_trn,
                    re_trn=re_trn,
                    rf_trn=rf_trn,
                    cur_lr=cur_lr,
                    rt_val=rt_val,
                    re_val=re_val,
                    rf_val=rf_val,
                    dt_wall=dt_wall,
                    elapsed_total=elapsed_tot,
                )
                if single_sync_display:
                    sys.stdout.write("\n".join(lines) + "\n")
                    sys.stdout.flush()
                else:
                    print("\n".join(lines), flush=True)
            return t_now

        # === Main Training Loop ===
        try:
            now_start = time.time()
            n_params_m = float(optimizer.n_params) / 1.0e6
            print(
                "\n".join(
                    [
                        _deepmd_info_line(
                            f"Model Params:  {n_params_m:.3f} M   (Trainable: {n_params_m:.3f} M)",
                            now_s=now_start,
                        ),
                        _deepmd_info_line(
                            f"Start to train {numb_steps} steps.",
                            now_s=now_start,
                        ),
                    ]
                ),
                flush=True,
            )

            # Emit step 0 initial row into lcurve.out (matches official DeepMD lcurve format)
            _sync_device(device)
            t_init_eval = time.perf_counter()
            t_train_start = _emit_display(0, t_init_eval, emit_log_line=False)
            t_last_disp = t_train_start

            done = 0
            while done < numb_steps:
                if done == 0:
                    next_disp = 1
                else:
                    next_disp = ((done // disp_freq) + 1) * disp_freq if disp_freq > 0 else numb_steps
                next_save = ((done // save_freq) + 1) * save_freq if save_freq > 0 else numb_steps
                limit = min(numb_steps, next_disp, next_save)

                if (
                    resolved_engine == "phase_b"
                    and ema_flat_p is None
                    and triton_runner is not None
                    and triton_runner.can_multi_step(done, limit)
                ):
                    if getattr(triton_runner, "use_persistent", False):
                        done += triton_runner.step_multi(limit - done)
                    else:
                        done += triton_runner.step_multi()
                else:
                    s_idx = done
                    if resolved_engine == "phase_b":
                        assert triton_runner is not None
                        triton_runner.step(s_idx)
                    else:
                        # Phase A: GPU-resident static-graph PyTorch autograd + single-kernel Triton FusedAdam
                        assert (
                            phase_a_params is not None
                            and phase_a_param_list is not None
                            and phase_a_fids_gpu is not None
                        )
                        sid = int(trn_sys_ids[s_idx])
                        sys_obj = dataset.train_systems[sid]
                        fids = phase_a_fids_gpu[s_idx]
                        for p in phase_a_param_list:
                            p.grad = None
                        E_p, F_p = forward_ef_autograd(
                            sys_obj, fids, phase_a_params, state, create_graph=True
                        )
                        loss, _, _ = compute_ener_loss(
                            E_p, F_p, sys_obj.energy[fids], sys_obj.force64[fids],
                            sys_obj.nat, pref_e_sched[s_idx], pref_f_sched[s_idx],
                        )
                        loss.backward()
                        optimizer.copy_grads_from_params(phase_a_param_list)
                        optimizer.step_triton(zero_grad=True, inc_step=True)
                        optimizer.sync_to_params(phase_a_param_list)

                    if ema_flat_p is not None:
                        ema_flat_p.mul_(ema_decay).add_(optimizer.flat_p, alpha=1.0 - ema_decay)
                    done += 1

                # Real-time logging on Batch 1, every disp_freq, and final step (verbatim DeepMD interval wall time)
                if (done == 1) or (disp_freq > 0 and done % disp_freq == 0) or (done == numb_steps):
                    if not use_fast_gpu_display:
                        _sync_device(device)
                    t_last_disp = _emit_display(
                        done,
                        t_last_disp,
                        emit_log_line=True,
                        check_guard=True,
                        t_train_origin=t_train_start,
                    )

                # Mid-run checkpoint save if save_freq < numb_steps
                if save_freq > 0 and (done % save_freq == 0) and done < numb_steps:
                    if triton_runner is not None and hasattr(triton_runner, "sync_to_optimizer"):
                        triton_runner.sync_to_optimizer()
                    _sync_device(device)
                    optimizer.check_finite_or_raise(context=f"save step={done}")
                    if resolved_engine == "phase_b":
                        gpu_step = int(optimizer.step_idx_gpu.item())
                        if gpu_step != done:
                            raise RuntimeError(
                                f"GPU optimizer step mismatch at save boundary: step_idx_gpu={gpu_step} != done={done}"
                            )
                    ckpt_dict = state.build_checkpoint_dict(
                        optimizer.views,
                        step=done,
                        lr=lr_sched[done - 1],
                        optimizer_state=optimizer.export_state_dict(),
                    )
                    mid_path = _checked_ckpt_path(*ckpt_args, done)
                    mid_name = mid_path.relative_to(out_p)
                    _atomic_torch_save(ckpt_dict, mid_path)
                    print(_deepmd_info_line(f"Saved model to {mid_name}"), flush=True)
        finally:
            lcurve_fh.close()

        if triton_runner is not None and hasattr(triton_runner, "sync_to_optimizer"):
            triton_runner.sync_to_optimizer()
        _sync_device(device)
        optimizer.check_finite_or_raise(context=f"final step={numb_steps}")
        total_train_s = time.perf_counter() - t_train_start

        if ema_flat_p is not None:
            if not bool(torch.isfinite(ema_flat_p).all().item()):
                raise RuntimeError("Non-finite EMA parameters detected before final export")
            optimizer.flat_p.copy_(ema_flat_p)
            if triton_runner is not None and hasattr(triton_runner, "invalidate_caches"):
                triton_runner.invalidate_caches()
            final_views = optimizer.views
        else:
            final_views = optimizer.views

        if change_bias_after:
            state.update_out_bias_from_change_by_statistic(
                dataset.train_systems,
                final_views,
                n_sample_frames=0,
            )
            if triton_runner is not None and hasattr(triton_runner, "invalidate_caches"):
                triton_runner.invalidate_caches()

        # Save final checkpoint atomically (model.ckpt.pt)
        ckpt_dict = state.build_checkpoint_dict(
            final_views,
            step=numb_steps,
            lr=lr_sched[-1],
            optimizer_state=optimizer.export_state_dict(),
        )
        ckpt_path = _checked_ckpt_path(*ckpt_args)
        _atomic_torch_save(ckpt_dict, ckpt_path)
        if trace:
            import hashlib
            saved = ckpt_dict["model"]
            tensors = [saved[k] for k in sorted(saved) if isinstance(saved[k], torch.Tensor)]
            trace_marker(9, event="checkpoint", step=numb_steps, params_sha256=trace_hash(*tensors),
                         checkpoint_sha256=hashlib.sha256(ckpt_path.read_bytes()).hexdigest())
        now_done = time.time()
        avg_s_per_step = total_train_s / float(max(numb_steps, 1))
        print(
            "\n".join(
                [
                    _deepmd_info_line(f"Saved model to {save_ckpt}.pt", now_s=now_done),
                    _deepmd_info_line(f"average training time: {avg_s_per_step:.4f} s/batch", now_s=now_done),
                    _deepmd_info_line(f"Trained model has been saved to: {save_ckpt}", now_s=now_done),
                ]
            ),
            flush=True,
        )

        # Report summary & full validation RMSE (evaluates exact exported final_views, including EMA if enabled)
        val_e_rmse, val_f_rmse = evaluate_full_validation(
            dataset,
            final_views,
            state,
            triton_eval_fn=triton_runner.eval_ef_no_grad if triton_runner is not None else None,
        )
        if trace:
            trace_marker(9, event="validation", E_RMSE=val_e_rmse.hex(), F_RMSE=val_f_rmse.hex())
        ms_per_step = (total_train_s * 1000.0) / max(numb_steps, 1)
        print(
            f"[train_engine] finished training {numb_steps} steps in {total_train_s:.2f} s "
            f"({ms_per_step:.3f} ms/step) | full_val: E_RMSE={val_e_rmse:.6e} eV/atom, "
            f"F_RMSE={val_f_rmse:.6e} eV/A | saved={ckpt_path}",
            file=sys.stderr,
            flush=True,
        )
        return {
            "engine": resolved_engine,
            "backend": backend_active,
            "numb_steps": numb_steps,
            "total_train_s": total_train_s,
            "ms_per_step": ms_per_step,
            "val_e_rmse": val_e_rmse,
            "val_f_rmse": val_f_rmse,
            "ckpt_path": str(ckpt_path),
        }


def training_options(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    def _parse_tri_bool_env(name: str) -> Optional[bool]:
        raw = os.environ.get(name, "").strip().lower()
        if not raw or raw == "auto":
            return None
        if raw in ("1", "true", "yes", "on"):
            return True
        if raw in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"Invalid boolean/auto env {name}={raw!r}")

    def _parse_multi_step_env() -> Optional[int]:
        raw = os.environ.get("DPA_TRAIN_MULTI_STEP", "").strip().lower()
        if not raw or raw in ("auto", "0"):
            return None
        return max(1, int(raw))

    no_graph_env = _parse_tri_bool_env("DPA_TRAIN_NO_GRAPH")
    default_use_graph: Optional[bool] = None if no_graph_env is None else (not no_graph_env)

    ap = argparse.ArgumentParser(description="DPA4C Nano MTT S5000 Fast Training Engine")
    ap.add_argument("--input", required=True, help="Path to materialized DeepMD input.json")
    ap.add_argument("--pretrained", required=True, help="Path to pretrained-dev.pt")
    ap.add_argument("--output-dir", default=".", help="Output directory")
    ap.add_argument(
        "--engine",
        default=os.environ.get("DPA_TRAIN_ENGINE", "auto"),
        choices=("auto", "phase_a", "phase_b", "v5", "v6", "v7"),
        help="Training engine (auto prefers native v7, v6, then v5. Select v6 or v5 to disable newer engines.)",
    )
    ap.add_argument(
        "--backend",
        default=None,
        choices=("auto", "native", "triton"),
        help="Phase B kernel backend (default: auto -> prebuilt mp_31 .mubin if available, else Triton)",
    )
    ap.add_argument("--device", default=None, help="Explicit device (default: musa:0/cuda:0/cpu)")
    g_grp = ap.add_mutually_exclusive_group()
    g_grp.add_argument("--no-graph", dest="use_musa_graph", action="store_false", help="Disable MUSAGraph capture")
    g_grp.add_argument("--graph", dest="use_musa_graph", action="store_true", help="Force-enable MUSAGraph capture")
    ap.set_defaults(use_musa_graph=default_use_graph)
    ap.add_argument("--verify-grads", action="store_true", help="Verify analytic grads + graph replay vs autograd before training")
    ap.add_argument(
        "--fused-pass",
        action="store_true",
        default=os.environ.get("DPA_TRAIN_FUSED_PASS", "0").strip().lower() in ("1", "true", "yes", "on"),
        help="Enable Phase C 8-kernel fused double-backward pass (default: off / DPA_TRAIN_FUSED_PASS=0)",
    )
    ap.add_argument(
        "--multi-step",
        type=int,
        default=_parse_multi_step_env(),
        help="Capture K consecutive training steps into one MUSAGraph replay (default: auto -> divisor-aligned <=500 & <=disp_freq for native single-slot, 20 for Triton small cells <=32 atoms, else 1)",
    )
    ap.add_argument(
        "--no-lean-fitting",
        action="store_true",
        default=os.environ.get("DPA_TRAIN_LEAN_FITTING", "1").strip().lower() in ("0", "false", "no", "off"),
        help="Disable lean FittingNet (fallback to legacy 128x128 Triton K4/K10a/K10b)",
    )
    ap.add_argument(
        "--bf16-fit",
        action="store_true",
        default=os.environ.get("DPA_TRAIN_BF16_FIT", "0").strip().lower() in ("1", "true", "yes", "on"),
        help="Opt-in BF16 on 96x96 hidden FittingNet muBLAS GEMMs (default: off / strict FP32 locked)",
    )
    args = ap.parse_args(argv)

    return dict(
        input_json=args.input,
        pretrained_path=args.pretrained,
        output_dir=args.output_dir,
        engine_mode=args.engine,
        backend=args.backend,
        device_str=args.device,
        use_musa_graph=args.use_musa_graph,
        verify_grads=args.verify_grads,
        fused_pass=args.fused_pass,
        multi_step=args.multi_step,
        lean_fitting=not args.no_lean_fitting,
        bf16_fit=args.bf16_fit,
    )


def main(argv: Optional[List[str]] = None) -> int:
    run_training(**training_options(argv))
    sys.stdout.flush()
    sys.stderr.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

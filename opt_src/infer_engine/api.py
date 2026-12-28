"""Unified zero-allocation, MUSAGraph-capturable inference API for DPA4C Nano.

Locked contract with `opt_src/gpu_md/` (`@infer-md`) and `submission-repo/infer/predict.sh`:
  - Neighbor packing: `int32` `[N, CAP]`, `packed = (j << 10) | s_id`
    (`j = packed >> 10` up to 2M atoms; `s_id = packed & 1023` up to 1024 periodic shifts).
  - Edge displacement: `dx = (coords[j] + shifts[s_id]) - coords[i]` (no per-step wrap required).
  - `engine = DPA4CEngine(model_path, device="musa:0", backend="auto", tuning=None)`
  - `ctx = engine.prepare_context(n_atoms, unique_type_ids, cap, backend=None, tuning=None)`
  - `engine.compute_efv_inplace(ctx, coords_f64, atype_act_i32, nbr_packed_i32, nbr_cnt_i32,
                                shifts_f64, forces_out_f64, energy_out_f64=None,
                                virial_out_f64=None, compute_energy=True, compute_virial=True)`
    * Zero dynamic GPU memory allocation.
    * Zero host synchronization (no `.item()`, `.cpu()`, `.numpy()`).
    * 100% capturable by `torch.musa.MUSAGraph`.
    * Exact FP64 energy and positive pure-configurational virial reductions.
    * Strict TF32 disabled (`allow_tf32=False`, `mudnn.allow_tf32=False`).
"""

from __future__ import annotations

from dataclasses import dataclass
import operator
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .router import normalize_tuning_layer, resolve_backend_and_tuning
from .weights import (
    EV_A3_TO_GPA,
    HAS_TRITON,
    PACK_SHIFT_BITS,
    PACK_SHIFT_MASK,
    DPA4CWeights,
    build_neighbor_list_gpu,
)

if HAS_TRITON:
    from . import cand_a
else:
    cand_a = None

try:
    from . import cand_b as _cand_b_mod
except Exception:
    _cand_b_mod = None

try:
    from . import cand_musa as _cand_musa_mod
except Exception:
    _cand_musa_mod = None


def _enforce_no_tf32() -> None:
    """Enforce strict FP32/FP64 policy with all 5 TF32 flags disabled on MUSA/CUDA."""
    try:
        import torch_musa
        if hasattr(torch_musa, "core"):
            if hasattr(torch_musa.core, "mudnn"):
                torch_musa.core.mudnn.allow_tf32 = False
            if hasattr(torch_musa.core, "musa") and hasattr(torch_musa.core.musa, "matmul"):
                torch_musa.core.musa.matmul.allow_tf32 = False
    except Exception:
        pass
    if hasattr(torch.backends, "mudnn"):
        torch.backends.mudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False


@dataclass
class EvalContext:
    """Pre-allocated GPU execution context for zero-alloc `compute_efv_inplace`."""

    backend: str
    n_atoms: int
    cap: int
    t_act: int
    unique_type_ids: Tuple[int, ...]
    tuning: Optional[Dict[str, Any]]
    _impl_ctx: Any


class DPA4CEngine:
    """Unified DPA4C Nano inference engine routing across Neon Candidate A and Astra Candidate B."""

    def __init__(
        self,
        model_path: str,
        device: str = "musa:0",
        backend: str = "auto",
        tuning: Optional[Dict[str, Any]] = None,
    ) -> None:
        _enforce_no_tf32()
        self.weights = DPA4CWeights(model_path=model_path, device=device)
        self.device: torch.device = self.weights.device
        self.type_map: List[str] = list(self.weights.type_map)
        self.rcut: float = float(self.weights.rcut)
        self.backend: str = str(backend)
        self.default_tuning: Optional[Dict[str, Any]] = dict(tuning) if tuning else None
        self._single_ctx_cache: Dict[Tuple[int, Tuple[int, ...], int, str, bool], Tuple[EvalContext, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @property
    def cand_b_available(self) -> bool:
        return _cand_b_mod is not None and bool(getattr(_cand_b_mod, "AVAILABLE", True))

    @property
    def cand_musa_available(self) -> bool:
        return (
            self.device.type == "musa"
            and _cand_musa_mod is not None
            and bool(_cand_musa_mod.is_available())
        )

    def prepare_context(
        self,
        n_atoms: int,
        unique_type_ids: Sequence[int],
        cap: int,
        backend: Optional[str] = None,
        tuning: Optional[Dict[str, Any]] = None,
        rev_slot_available: bool = True,
    ) -> EvalContext:
        """Pre-allocate all internal GPU workspaces and active-type tables for a system."""
        uniq_list = []
        for raw_t in unique_type_ids:
            if isinstance(raw_t, bool):
                raise TypeError(f"unique_type_ids must contain integer type IDs, got bool ({raw_t!r})")
            uniq_list.append(operator.index(raw_t))
        uniq = tuple(uniq_list)
        req_backend = self.backend if backend is None else str(backend)
        merged_req_tune = normalize_tuning_layer(self.default_tuning) if self.default_tuning else {}
        if tuning:
            merged_req_tune.update(normalize_tuning_layer(tuning))
        resolved_backend, resolved_tune = resolve_backend_and_tuning(
            n_atoms=int(n_atoms),
            requested_backend=req_backend,
            tuning=merged_req_tune if merged_req_tune else None,
            cand_b_available=self.cand_b_available,
            cand_musa_available=self.cand_musa_available,
        )

        no_jit = self.device.type == "musa" and os.environ.get("TRITON_CACHE_FILES", "").strip() == "0"
        v7_req = os.environ.get("DPA4C_V7", "").strip() == "1"
        if no_jit and resolved_backend != "cand_musa":
            raise RuntimeError("TRITON_CACHE_FILES=0 requires the native cand_musa inference backend on MUSA")
        if v7_req and resolved_backend != "cand_musa":
            raise RuntimeError("DPA4C_V7=1 requires the native cand_musa inference backend")

        if resolved_backend == "cand_musa":
            if not self.cand_musa_available or _cand_musa_mod is None:
                raise RuntimeError("Native MUSA backend `cand_musa` requested but unavailable on this host")
            try:
                impl_ctx = _cand_musa_mod.prepare_context(
                    self.weights,
                    n_atoms=int(n_atoms),
                    unique_type_ids=uniq,
                    cap=int(cap),
                    tuning=resolved_tune,
                    rev_slot_available=bool(rev_slot_available),
                )
            except (ValueError, TypeError):
                raise
            except Exception as exc:
                is_auto_req = (
                    (req_backend or "auto").strip().lower() == "auto"
                    and os.environ.get("DPA4C_INFER_BACKEND", "").strip().lower() in ("", "auto")
                )
                if is_auto_req and not no_jit and not v7_req and cand_a is not None:
                    sys.stderr.write(
                        f"[infer_engine] cand_musa init failed ({type(exc).__name__}: {exc}); falling back to cand_a_3k\n"
                    )
                    resolved_backend = "cand_a_3k"
                    resolved_tune = None
                    impl_ctx = cand_a.prepare_context(
                        self.weights,
                        n_atoms=int(n_atoms),
                        unique_type_ids=uniq,
                        cap=int(cap),
                        mode="cand_a_3k",
                        tuning=None,
                    )
                else:
                    raise
        elif resolved_backend in ("cand_a_2k", "cand_a_3k"):
            if cand_a is None:
                raise RuntimeError("Candidate A inference requires Triton")
            impl_ctx = cand_a.prepare_context(
                self.weights,
                n_atoms=int(n_atoms),
                unique_type_ids=uniq,
                cap=int(cap),
                mode=resolved_backend,
                tuning=resolved_tune,
            )
        elif resolved_backend == "cand_b":
            if not self.cand_b_available:
                raise RuntimeError("Candidate B backend requested but not available")
            impl_ctx = _cand_b_mod.prepare_context(
                self.weights,
                n_atoms=int(n_atoms),
                unique_type_ids=uniq,
                cap=int(cap),
                tuning=resolved_tune,
            )
        else:
            raise ValueError(f"Unsupported resolved backend: {resolved_backend!r}")

        return EvalContext(
            backend=resolved_backend,
            n_atoms=int(n_atoms),
            cap=int(cap),
            t_act=len(uniq),
            unique_type_ids=uniq,
            tuning=resolved_tune,
            _impl_ctx=impl_ctx,
        )

    def compute_efv_inplace(
        self,
        ctx: EvalContext,
        coords_f64: torch.Tensor,
        atype_act_i32: torch.Tensor,
        nbr_packed_i32: torch.Tensor,
        nbr_cnt_i32: torch.Tensor,
        shifts_f64: torch.Tensor,
        forces_out_f64: torch.Tensor,
        energy_out_f64: Optional[torch.Tensor] = None,
        virial_out_f64: Optional[torch.Tensor] = None,
        compute_energy: bool = True,
        compute_virial: bool = True,
        rev_slot_i32: Optional[torch.Tensor] = None,
    ) -> None:
        """Evaluate DPA4C energy, forces, and pure virial in-place with zero alloc / zero sync.

        100% capturable by `torch.musa.MUSAGraph`.
        """
        if ctx.backend == "cand_musa":
            _cand_musa_mod.compute_efv_inplace(
                ctx._impl_ctx,
                coords_f64,
                atype_act_i32,
                nbr_packed_i32,
                nbr_cnt_i32,
                shifts_f64,
                forces_out_f64,
                energy_out_f64=energy_out_f64,
                virial_out_f64=virial_out_f64,
                compute_energy=compute_energy,
                compute_virial=compute_virial,
                rev_slot_i32=rev_slot_i32,
            )
        elif ctx.backend in ("cand_a_2k", "cand_a_3k"):
            cand_a.compute_efv_inplace(
                ctx._impl_ctx,
                coords_f64,
                atype_act_i32,
                nbr_packed_i32,
                nbr_cnt_i32,
                shifts_f64,
                forces_out_f64,
                energy_out_f64=energy_out_f64,
                virial_out_f64=virial_out_f64,
                compute_energy=compute_energy,
                compute_virial=compute_virial,
            )
        elif ctx.backend == "cand_b":
            _cand_b_mod.compute_efv_inplace(
                ctx._impl_ctx,
                coords_f64,
                atype_act_i32,
                nbr_packed_i32,
                nbr_cnt_i32,
                shifts_f64,
                forces_out_f64,
                energy_out_f64=energy_out_f64,
                virial_out_f64=virial_out_f64,
                compute_energy=compute_energy,
                compute_virial=compute_virial,
            )
        else:
            raise ValueError(f"Unsupported backend in context: {ctx.backend!r}")

    def compute_force_and_baoab_inplace(
        self,
        ctx: EvalContext,
        coords_in_f64: torch.Tensor,
        coords_out_f64: Optional[torch.Tensor],
        x_ref_f64: torch.Tensor,
        vel_f64: torch.Tensor,
        forces_out_f64: torch.Tensor,
        atype_act_i32: torch.Tensor,
        nbr_packed_i32: torch.Tensor,
        nbr_cnt_i32: torch.Tensor,
        shifts_f64: torch.Tensor,
        mass_f64: torch.Tensor,
        inv_mass_f64: torch.Tensor,
        sqrt_inv_mass_f64: torch.Tensor,
        perm_to_orig_i64: torch.Tensor,
        ke_accum_f64: torch.Tensor,
        params_f64: torch.Tensor,
        seed_i64_buf: torch.Tensor,
        rng_step_buf: torch.Tensor,
        flag_i32_buf: torch.Tensor,
        mode: str = "step2_and_step1",
        sub_step: int = 0,
        advance_steps: int = 1,
        accum_ke: bool = True,
        check_disp: bool = True,
        write_forces: bool = True,
        rev_slot_i32: Optional[torch.Tensor] = None,
    ) -> None:
        """Evaluate DPA4C forces + fused FP64 BAOAB epilogue (zero alloc / zero sync / MUSAGraph)."""
        if ctx.backend == "cand_musa":
            _cand_musa_mod.compute_force_and_baoab_inplace(
                ctx._impl_ctx,
                coords_in_f64,
                coords_out_f64,
                x_ref_f64,
                vel_f64,
                forces_out_f64,
                atype_act_i32,
                nbr_packed_i32,
                nbr_cnt_i32,
                shifts_f64,
                mass_f64,
                inv_mass_f64,
                sqrt_inv_mass_f64,
                perm_to_orig_i64,
                ke_accum_f64,
                params_f64,
                seed_i64_buf,
                rng_step_buf,
                flag_i32_buf,
                mode=mode,
                sub_step=sub_step,
                advance_steps=advance_steps,
                accum_ke=accum_ke,
                check_disp=check_disp,
                write_forces=write_forces,
                rev_slot_i32=rev_slot_i32,
            )
        elif ctx.backend in ("cand_a_2k", "cand_a_3k"):
            cand_a.compute_force_and_baoab_inplace(
                ctx._impl_ctx,
                coords_in_f64,
                coords_out_f64,
                x_ref_f64,
                vel_f64,
                forces_out_f64,
                atype_act_i32,
                nbr_packed_i32,
                nbr_cnt_i32,
                shifts_f64,
                mass_f64,
                inv_mass_f64,
                sqrt_inv_mass_f64,
                perm_to_orig_i64,
                ke_accum_f64,
                params_f64,
                seed_i64_buf,
                rng_step_buf,
                flag_i32_buf,
                mode=mode,
                sub_step=sub_step,
                advance_steps=advance_steps,
                accum_ke=accum_ke,
                check_disp=check_disp,
                write_forces=write_forces,
            )
        elif ctx.backend == "cand_b":
            _cand_b_mod.compute_force_and_baoab_inplace(
                ctx._impl_ctx,
                coords_in_f64,
                coords_out_f64,
                x_ref_f64,
                vel_f64,
                forces_out_f64,
                atype_act_i32,
                nbr_packed_i32,
                nbr_cnt_i32,
                shifts_f64,
                mass_f64,
                inv_mass_f64,
                sqrt_inv_mass_f64,
                perm_to_orig_i64,
                ke_accum_f64,
                params_f64,
                seed_i64_buf,
                rng_step_buf,
                flag_i32_buf,
                mode=mode,
                sub_step=sub_step,
                advance_steps=advance_steps,
                accum_ke=accum_ke,
                check_disp=check_disp,
                write_forces=write_forces,
            )
        else:
            raise ValueError(f"Unsupported backend in context: {ctx.backend!r}")

    def eval_single_frame(
        self,
        coords: np.ndarray,
        cell: np.ndarray,
        symbols: Sequence[str],
        skin: float = 0.05,
        backend: Optional[str] = None,
    ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Single-point evaluation for `predict.sh` and accuracy verification.

        Always builds a fresh neighbor list and evaluates the full model from scratch
        (no frame caching). Returns `(energy_eV, forces_eV_per_A, virial_eV, stress_GPa)`.
        """
        n = len(symbols)
        coords_np = np.asarray(coords, dtype=np.float64)
        if coords_np.ndim != 2 or coords_np.shape != (n, 3):
            raise ValueError(f"Expected coords shape ({n}, 3), got {coords_np.shape}")
        cell_raw = np.asarray(cell, dtype=np.float64)
        if cell_raw.shape == (9,):
            cell_np = cell_raw.reshape(3, 3)
        elif cell_raw.shape == (3, 3):
            cell_np = cell_raw
        else:
            raise ValueError(f"Expected cell shape (3, 3) or (9,), got {cell_raw.shape}")
        if not (np.all(np.isfinite(coords_np)) and np.all(np.isfinite(cell_np))):
            raise ValueError("Non-finite coords or cell input detected")
        vol = abs(float(np.linalg.det(cell_np)))
        if n == 0:
            z33 = np.zeros((3, 3), dtype=np.float64)
            return 0.0, np.zeros((0, 3), dtype=np.float64), z33, z33.copy()

        raw_tids = [self.type_map.index(s) for s in symbols]
        uniq = tuple(sorted(set(raw_tids)))
        t_to_act = {t: idx for idx, t in enumerate(uniq)}
        atype_act = torch.tensor([t_to_act[t] for t in raw_tids], dtype=torch.int32, device=self.device).contiguous()

        r_list = self.rcut + max(0.0, float(skin))
        x_gpu, nbr_gpu, cnt_gpu, shifts_gpu, cap = build_neighbor_list_gpu(
            coords_np=coords_np,
            cell_np=cell_np,
            r_list=r_list,
            device=self.device,
        )

        req_be = self.backend if backend is None else str(backend)
        explicit_rev_jet = False
        if self.default_tuning and "jet_cache" in self.default_tuning:
            try:
                explicit_rev_jet = int(self.default_tuning["jet_cache"]) in (23, 24, 25, 26)
            except (TypeError, ValueError):
                explicit_rev_jet = False
        if not explicit_rev_jet:
            env_tune_raw = os.environ.get("DPA4C_TUNE_JSON", "").strip()
            if env_tune_raw:
                try:
                    import json as _json
                    env_tune = _json.loads(env_tune_raw)
                    if isinstance(env_tune, dict) and "jet_cache" in env_tune:
                        explicit_rev_jet = int(env_tune["jet_cache"]) in (23, 24, 25, 26)
                except Exception:
                    pass

        rev_avail = True if explicit_rev_jet else _is_single_frame_rev_slot_available(self.device)

        a0, a1, a2 = cell_np[0], cell_np[1], cell_np[2]
        min_h = min(
            vol / max(float(np.linalg.norm(np.cross(a1, a2))), 1e-12),
            vol / max(float(np.linalg.norm(np.cross(a2, a0))), 1e-12),
            vol / max(float(np.linalg.norm(np.cross(a0, a1))), 1e-12),
        )
        unique_img_ok = bool(min_h > 2.0 * r_list + 1e-6)

        def _get_single_ctx(allow_rev: bool) -> Tuple[EvalContext, torch.Tensor, torch.Tensor, torch.Tensor]:
            ckey = (n, uniq, cap, req_be, bool(allow_rev), unique_img_ok)
            cached = self._single_ctx_cache.get(ckey)
            if cached is None:
                if len(self._single_ctx_cache) >= 16:
                    self._single_ctx_cache.clear()
                c_new = self.prepare_context(
                    n_atoms=n,
                    unique_type_ids=uniq,
                    cap=cap,
                    backend=req_be,
                    rev_slot_available=bool(allow_rev),
                )
                if not unique_img_ok and c_new.backend == "cand_musa" and hasattr(c_new._impl_ctx, "disable_v18_ltier"):
                    c_new._impl_ctx.disable_v18_ltier()
                f_new = torch.empty((n, 3), dtype=torch.float64, device=self.device)
                e_new = torch.empty((1,), dtype=torch.float64, device=self.device)
                v_new = torch.empty((9,), dtype=torch.float64, device=self.device)
                cached = (c_new, f_new, e_new, v_new)
                self._single_ctx_cache[ckey] = cached
            return cached

        ctx, forces_gpu, energy_gpu, virial_gpu = _get_single_ctx(rev_avail)

        rev_slot_gpu: Optional[torch.Tensor] = None
        if ctx.backend == "cand_musa":
            ctx._impl_ctx.efv_err_flag.zero_()
            if getattr(ctx._impl_ctx, "jet_cache", 0) in (23, 24, 25, 26) and cap > 0:
                rev_slot_gpu = _build_rev_slot_for_single_frame(nbr_gpu, cnt_gpu, shifts_gpu)
                if rev_slot_gpu is None:
                    if explicit_rev_jet:
                        raise RuntimeError(
                            f"Failed to construct rev_slot for explicitly requested jet_cache={ctx._impl_ctx.jet_cache} "
                            f"in eval_single_frame (native MD rev_slot unavailable or asymmetric neighbor list)"
                        )
                    ctx, forces_gpu, energy_gpu, virial_gpu = _get_single_ctx(False)
                    if ctx.backend == "cand_musa":
                        ctx._impl_ctx.efv_err_flag.zero_()

        self.compute_efv_inplace(
            ctx=ctx,
            coords_f64=x_gpu,
            atype_act_i32=atype_act,
            nbr_packed_i32=nbr_gpu,
            nbr_cnt_i32=cnt_gpu,
            shifts_f64=shifts_gpu,
            forces_out_f64=forces_gpu,
            energy_out_f64=energy_gpu,
            virial_out_f64=virial_gpu,
            compute_energy=True,
            compute_virial=True,
            rev_slot_i32=rev_slot_gpu,
        )

        if self.device.type == "musa":
            torch.musa.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

        if ctx.backend == "cand_musa":
            err_val = int(ctx._impl_ctx.efv_err_flag.item())
            if err_val != 0:
                raise RuntimeError(f"cand_musa EFV device error latch tripped in eval_single_frame (err={err_val})")

        e_scalar = float(energy_gpu[0].item())
        f_np = forces_gpu.detach().cpu().numpy().astype(np.float64, copy=True).reshape(n, 3)
        v_np = virial_gpu.detach().cpu().numpy().astype(np.float64, copy=True).reshape(3, 3)
        stress_gpa = (v_np / vol * EV_A3_TO_GPA) if vol > 1e-12 else np.zeros((3, 3), dtype=np.float64)
        return e_scalar, f_np, v_np, stress_gpa


def _is_single_frame_rev_slot_available(device: torch.device) -> bool:
    """Return True when single-frame reverse-edge map construction is available on `device`."""
    if device.type != "musa":
        return True
    try:
        from gpu_md.native_md import native_build_rev_slot, resolve_native_md
    except ImportError:
        try:
            from opt_src.gpu_md.native_md import native_build_rev_slot, resolve_native_md
        except ImportError:
            return False
    if resolve_native_md is None or native_build_rev_slot is None:
        return False
    try:
        return resolve_native_md(device) is not None
    except Exception:
        return False


def _build_rev_slot_for_single_frame(
    nbr_gpu: torch.Tensor,
    cnt_gpu: torch.Tensor,
    shifts_gpu: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Build exact reverse-edge lookup `rev_slot[N, CAP]` for single-frame `jet_cache in 23..26` eval.

    Returns `None` (triggering clean `j20` fallback in `eval_single_frame()` when not explicitly pinned)
    if native MD reverse-map construction is unavailable on MUSA, shift table is non-symmetric, or
    any neighbor edge lacks a unique reverse edge.
    """
    n, cap = int(nbr_gpu.shape[0]), int(nbr_gpu.shape[1])
    shifts_np = shifts_gpu.detach().cpu().numpy().astype(np.float64, copy=False)
    ns = int(shifts_np.shape[0])
    opp_np = np.full((ns,), -1, dtype=np.int32)
    for s in range(ns):
        dists = np.linalg.norm(shifts_np + shifts_np[s], axis=1)
        idx = int(np.argmin(dists))
        if float(dists[idx]) >= 1e-12:
            return None
        opp_np[s] = idx

    if nbr_gpu.device.type == "musa":
        try:
            from gpu_md.native_md import native_build_rev_slot, resolve_native_md
        except ImportError:
            try:
                from opt_src.gpu_md.native_md import native_build_rev_slot, resolve_native_md
            except ImportError:
                return None
        if resolve_native_md is None or native_build_rev_slot is None:
            return None
        try:
            md_lib = resolve_native_md(nbr_gpu.device)
        except Exception:
            return None
        if md_lib is None:
            return None
        try:
            opp_gpu = torch.as_tensor(opp_np, dtype=torch.int32, device=nbr_gpu.device).contiguous()
            rev_gpu = torch.full((n, cap), -1, dtype=torch.int32, device=nbr_gpu.device)
            err_gpu = torch.zeros((1,), dtype=torch.int32, device=nbr_gpu.device)
            gate_gpu = torch.ones((1,), dtype=torch.int32, device=nbr_gpu.device)
            native_build_rev_slot(md_lib, nbr_gpu, cnt_gpu, opp_gpu, rev_gpu, err_gpu, gate_gpu, n, ns, cap)
            err_val = int(err_gpu[0].item())
            if err_val != 0:
                return None
            return rev_gpu
        except Exception:
            return None

    nbr_np = nbr_gpu.detach().cpu().numpy()
    cnt_np = cnt_gpu.detach().cpu().numpy()
    rev_np = np.full((n, cap), -1, dtype=np.int32)
    edge_map: Dict[Tuple[int, int, int], int] = {}
    for i in range(n):
        ci = int(cnt_np[i])
        for p in range(ci):
            pk = int(nbr_np[i, p])
            j = pk >> PACK_SHIFT_BITS
            s = pk & PACK_SHIFT_MASK
            key = (i, j, s)
            if key in edge_map:
                return None
            edge_map[key] = i * cap + p
    for i in range(n):
        ci = int(cnt_np[i])
        for p in range(ci):
            pk = int(nbr_np[i, p])
            j = pk >> PACK_SHIFT_BITS
            s = pk & PACK_SHIFT_MASK
            rev_key = (j, i, int(opp_np[s]))
            slot = edge_map.get(rev_key)
            if slot is None:
                return None
            rev_np[i, p] = slot
    return torch.as_tensor(rev_np, dtype=torch.int32, device=nbr_gpu.device).contiguous()


__all__ = [
    "DPA4CEngine",
    "EvalContext",
    "EV_A3_TO_GPA",
    "PACK_SHIFT_BITS",
    "PACK_SHIFT_MASK",
]

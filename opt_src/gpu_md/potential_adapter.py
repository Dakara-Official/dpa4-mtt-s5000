"""Zero-alloc, MUSAGraph-capturable adapter to `opt_src/infer_engine/api.py`.

Primary path:
  Uses `@infer-kernel`'s locked `opt_src/infer_engine/api.py` (`DPA4CEngine`).
Fallback path (if `infer_engine.api` is not yet merged in a standalone branch):
  Wraps `opt_src/dpa4c_triton_infer.py` kernels with pre-allocated GPU workspaces
  and FP64 energy/virial reductions conforming to the EXACT same contract.
"""

from __future__ import annotations

import os
from typing import Any, Optional, Sequence

import torch


class _LegacyTritonContext:
    """Pre-allocated GPU scratch buffers for standalone fallback to dpa4c_triton_infer.py."""

    def __init__(
        self,
        pot: Any,
        n_atoms: int,
        unique_type_ids: Sequence[int],
        cap: int,
        device: torch.device,
    ) -> None:
        self.n_atoms = int(n_atoms)
        self.unique_type_ids = tuple(int(t) for t in unique_type_ids)
        self.t_act = len(self.unique_type_ids)
        self.cap = int(cap)
        self.backend = "dpa4c_triton_legacy"
        self.scale16, self.shift16, self.te, self.ob = pot.get_active_tables(self.unique_type_ids)
        self.reduced = torch.empty((self.n_atoms, 42), dtype=torch.float32, device=device)
        self.desc = torch.empty((self.n_atoms, 70), dtype=torch.float32, device=device)
        self.g_desc = torch.empty((self.n_atoms, 70), dtype=torch.float32, device=device)
        self.g_reduced = torch.empty((self.n_atoms, 42), dtype=torch.float32, device=device)
        self.atom_e = torch.empty((self.n_atoms,), dtype=torch.float64, device=device)
        self.vir_atom = torch.empty((self.n_atoms, 9), dtype=torch.float64, device=device)


class _LegacyTritonEngine:
    """Adapter exposing the exact `DPA4CEngine` API over `opt_src/dpa4c_triton_infer.py`."""

    def __init__(self, model_path: str, device: str = "musa:0") -> None:
        import dpa4c_triton_infer as dti

        self._dti = dti
        self.device = torch.device(device)
        self.pot = dti.DPA4CFastPotential(str(model_path), device=device)
        self.type_map = list(self.pot.type_map)
        self.rcut = float(self.pot.rcut)
        self.backend = "dpa4c_triton_legacy"

    def prepare_context(
        self,
        n_atoms: int,
        unique_type_ids: Sequence[int],
        cap: int,
        backend: Optional[str] = None,
        tuning: Optional[dict] = None,
    ) -> _LegacyTritonContext:
        return _LegacyTritonContext(self.pot, n_atoms, unique_type_ids, cap, self.device)

    def compute_efv_inplace(
        self,
        ctx: _LegacyTritonContext,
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
        del rev_slot_i32
        import triton

        dti = self._dti
        pot = self.pot
        n = ctx.n_atoms
        t_act = ctx.t_act
        cap = ctx.cap

        dti._dpa4c_edge_fwd_kernel[(n,)](
            coords_f64, atype_act_i32, nbr_packed_i32, nbr_cnt_i32, shifts_f64,
            pot.freqs, pot.w1_g, pot.w1_v, pot.w2, ctx.scale16, ctx.shift16,
            ctx.reduced, n, t_act, cap, 32, num_warps=4,
        )
        dti._dpa4c_readout_fwd_kernel[(triton.cdiv(n, 64),)](
            ctx.reduced, atype_act_i32, pot.wa1, pot.wa2, pot.wp2, ctx.te,
            pot.mean, pot.inv_std, ctx.desc, n, 64, num_warps=4,
        )
        dti._dpa4c_fitting_fwd_bwd_kernel[(triton.cdiv(n, 16),)](
            ctx.desc, atype_act_i32,
            pot.fw0_pad, pot.fb0_pad, pot.fw1_pad, pot.fb1_pad,
            pot.fw2_pad, pot.fb2_pad, pot.fw3_pad, pot.fb3_val,
            ctx.ob, ctx.atom_e, ctx.g_desc, n, 16, num_warps=4,
        )
        dti._dpa4c_readout_bwd_kernel[(triton.cdiv(n, 64),)](
            ctx.reduced, ctx.g_desc, pot.wa1, pot.wa2, pot.wp2, pot.inv_std,
            ctx.g_reduced, n, 64, num_warps=4,
        )
        do_vir = bool(compute_virial and virial_out_f64 is not None)
        dti._dpa4c_edge_bwd_kernel[(n,)](
            coords_f64, atype_act_i32, nbr_packed_i32, nbr_cnt_i32, shifts_f64,
            pot.freqs, pot.w1_g, pot.w1_v, pot.w2, ctx.scale16, ctx.shift16,
            ctx.g_reduced, forces_out_f64, ctx.vir_atom,
            n, t_act, cap, 32, do_vir, num_warps=4,
        )
        if compute_energy and energy_out_f64 is not None:
            torch.sum(ctx.atom_e, dim=0, keepdim=True, out=energy_out_f64.view(1))
        if do_vir and virial_out_f64 is not None:
            torch.sum(ctx.vir_atom, dim=0, out=virial_out_f64.view(9))


def load_potential_engine(
    model_path: str,
    device: str = "musa:0",
    backend: Optional[str] = None,
) -> Any:
    """Load the primary `infer_engine.api.DPA4CEngine`, falling back to legacy Triton engine if absent."""
    req_backend = backend or os.environ.get("DPA_INFER_BACKEND", "auto")
    required = (os.environ.get("DPA4C_RELEASE_OFFLINE") == "1"
                or os.environ.get("DPA_MD_REQUIRE_INFER_ENGINE") == "1")
    if required:
        if req_backend not in ("auto", "cand_musa"):
            raise RuntimeError(f"Native inference required for MD, got {req_backend}")
        req_backend = "cand_musa"
    try:
        from infer_engine.api import DPA4CEngine
    except ImportError as exc:
        if required:
            raise RuntimeError(f"Failed to import infer_engine.api.DPA4CEngine: {exc}") from exc
        return _LegacyTritonEngine(str(model_path), device=device)
    try:
        return DPA4CEngine(str(model_path), device=device, backend=req_backend)
    except Exception as exc:
        if required:
            raise RuntimeError(f"Failed to load native DPA4CEngine: {exc}") from exc
        raise

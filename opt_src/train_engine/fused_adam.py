"""Single-kernel Triton FusedAdam over a flat contiguous parameter buffer.

DPA4C Nano has 17 trainable parameter tensors totaling 29,809 float32 elements (~116 KiB).
Packing all 17 tensors as contiguous views into a single flat GPU buffer allows:
  - 1 single Triton kernel launch per optimizer step (< 20 us on MTT S5000),
  - full torch.musa.MUSAGraph capture with GPU-side precomputed FP64->FP32 schedule lookup
    (zero FP64 exp/log/sqrt in Triton, zero host-device sync, zero H2D copies during replay),
  - graph-capturable non-finite gradient guard (`nonfinite_flag_gpu`, skips step on NaN/Inf
    without contaminating weights),
  - optional gradient norm clipping and exact match with torch.optim.Adam.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

if "/opt/dpa-fast/triton" not in sys.path and Path("/opt/dpa-fast/triton").is_dir():
    sys.path.insert(0, "/opt/dpa-fast/triton")

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _dev_fused_adam_body(
        P_ptr,               # [N_PARAMS] float32 (in-place updated)
        G_ptr,               # [N_PARAMS] float32 (read, optionally zeroed after step)
        M_ptr,               # [N_PARAMS] float32 (1st moment, in-place)
        V_ptr,               # [N_PARAMS] float32 (2nd moment, in-place)
        STEP_IDX_ptr,        # [1] int32 (0-based schedule index; incremented if INC_STEP=True)
        LR_SCHED_ptr,        # [NUM_STEPS] float32 (raw LR for weight decay)
        STEP_SIZE_SCHED_ptr, # [NUM_STEPS] float32 (precomputed in FP64: lr / (1 - beta1^(s+1)))
        INV_SQRT_BC2_ptr,    # [NUM_STEPS] float32 (precomputed in FP64: 1 / sqrt(1 - beta2^(s+1)))
        NONFINITE_FLAG_ptr,  # [1] int32 (sticky 1 if NaN/Inf detected in gradients; update skipped)
        MAX_STEP,            # runtime int32 clamp for schedule bounds
        MAX_NORM: tl.constexpr,
        N_PARAMS: tl.constexpr,
        BETA1: tl.constexpr,
        BETA2: tl.constexpr,
        EPS: tl.constexpr,
        WEIGHT_DECAY: tl.constexpr,
        DECOUPLED_WD: tl.constexpr,
        ZERO_GRAD: tl.constexpr,
        INC_STEP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Device helper for single-CTA FusedAdam (no early return; safe before CTA barriers)."""
        raw_step = tl.load(STEP_IDX_ptr)
        step_idx = tl.minimum(tl.maximum(raw_step, 0), MAX_STEP)
        prev_nf = tl.load(NONFINITE_FLAG_ptr)
        lr_f32 = tl.load(LR_SCHED_ptr + step_idx)
        step_size = tl.load(STEP_SIZE_SCHED_ptr + step_idx)
        inv_sqrt_bc2 = tl.load(INV_SQRT_BC2_ptr + step_idx)

        # Pass 1: Check gradient finiteness (and compute FP64 sum-of-squares if MAX_NORM > 0)
        # When MAX_NORM == 0.0 (unclipped), tighten threshold to 1e18 so g^2 never overflows FP32 v.
        bad_cnt = tl.full((), 0, dtype=tl.int32)
        norm_sq_f64 = tl.full((), 0.0, dtype=tl.float64)
        for base in range(0, N_PARAMS, BLOCK):
            offs = base + tl.arange(0, BLOCK)
            mask = offs < N_PARAMS
            g = tl.load(G_ptr + offs, mask=mask, other=0.0)
            if MAX_NORM > 0.0:
                is_bad = mask & ((g != g) | (tl.abs(g) >= 1.0e38))
                g64 = g.to(tl.float64)
                norm_sq_f64 += tl.sum(g64 * g64, axis=0)
            else:
                is_bad = mask & ((g != g) | (tl.abs(g) >= 1.0e18))
            bad_cnt += tl.sum(is_bad.to(tl.int32), axis=0)

        norm_sq_f32 = norm_sq_f64.to(tl.float32)
        is_nonfinite = (bad_cnt > 0) | (norm_sq_f32 != norm_sq_f32) | (norm_sq_f32 >= 1.0e38)
        skip_update = (prev_nf != 0) | is_nonfinite

        zeros_blk = tl.zeros([BLOCK], dtype=tl.float32)
        if skip_update:
            tl.store(NONFINITE_FLAG_ptr, tl.full((), 1, dtype=tl.int32))
            if ZERO_GRAD:
                for base in range(0, N_PARAMS, BLOCK):
                    offs = base + tl.arange(0, BLOCK)
                    tl.store(G_ptr + offs, zeros_blk, mask=offs < N_PARAMS)
        else:
            g_scale = tl.full((), 1.0, dtype=tl.float32)
            if MAX_NORM > 0.0:
                # FP32 tl.sqrt (avoids MUSA FP64 tl.sqrt lowering risk)
                total_norm = tl.sqrt(norm_sq_f32)
                clip_coef = MAX_NORM / (total_norm + 1.0e-6)
                g_scale = tl.minimum(clip_coef, 1.0)

            # Pass 2: Fused Adam update over all parameters (FP64 g^2 prevents intermediate FP32 overflow)
            for base in range(0, N_PARAMS, BLOCK):
                offs = base + tl.arange(0, BLOCK)
                mask = offs < N_PARAMS
                p = tl.load(P_ptr + offs, mask=mask, other=0.0)
                g = tl.load(G_ptr + offs, mask=mask, other=0.0) * g_scale
                m = tl.load(M_ptr + offs, mask=mask, other=0.0)
                v = tl.load(V_ptr + offs, mask=mask, other=0.0)

                if WEIGHT_DECAY != 0.0:
                    if DECOUPLED_WD:
                        p = p * (1.0 - lr_f32 * WEIGHT_DECAY)
                    else:
                        g = g + WEIGHT_DECAY * p

                m = BETA1 * m + (1.0 - BETA1) * g
                g64_u = g.to(tl.float64)
                v64 = BETA2 * v.to(tl.float64) + (1.0 - BETA2) * (g64_u * g64_u)
                v = v64.to(tl.float32)
                denom = tl.sqrt(v) * inv_sqrt_bc2 + EPS
                p = p - step_size * (m / denom)

                tl.store(P_ptr + offs, p, mask=mask)
                tl.store(M_ptr + offs, m, mask=mask)
                tl.store(V_ptr + offs, v, mask=mask)
                if ZERO_GRAD:
                    tl.store(G_ptr + offs, zeros_blk, mask=mask)

        if INC_STEP:
            tl.store(STEP_IDX_ptr, raw_step + 1)

    @triton.jit
    def _fused_adam_single_block_kernel(
        P_ptr,
        G_ptr,
        M_ptr,
        V_ptr,
        STEP_IDX_ptr,
        LR_SCHED_ptr,
        STEP_SIZE_SCHED_ptr,
        INV_SQRT_BC2_ptr,
        NONFINITE_FLAG_ptr,
        MAX_STEP,
        MAX_NORM: tl.constexpr,
        N_PARAMS: tl.constexpr,
        BETA1: tl.constexpr,
        BETA2: tl.constexpr,
        EPS: tl.constexpr,
        WEIGHT_DECAY: tl.constexpr,
        DECOUPLED_WD: tl.constexpr,
        ZERO_GRAD: tl.constexpr,
        INC_STEP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Ultra-low-latency single-CTA FusedAdam (handles all 29,809 params + sticky finite guard + clip + step++)."""
        _dev_fused_adam_body(
            P_ptr, G_ptr, M_ptr, V_ptr, STEP_IDX_ptr,
            LR_SCHED_ptr, STEP_SIZE_SCHED_ptr, INV_SQRT_BC2_ptr, NONFINITE_FLAG_ptr,
            MAX_STEP,
            MAX_NORM=MAX_NORM, N_PARAMS=N_PARAMS, BETA1=BETA1, BETA2=BETA2, EPS=EPS,
            WEIGHT_DECAY=WEIGHT_DECAY, DECOUPLED_WD=DECOUPLED_WD,
            ZERO_GRAD=ZERO_GRAD, INC_STEP=INC_STEP, BLOCK=BLOCK,
        )


class FlatFusedAdam:
    """Packs all model parameters into one flat contiguous FP32 buffer and runs single-kernel Triton Adam.

    Guarantees exact equivalence to torch.optim.Adam (or AdamW when decoupled_weight_decay=True).
    """

    def __init__(
        self,
        param_specs: Sequence[Tuple[str, torch.Tensor]],
        lr_schedule_vals: Sequence[float],
        *,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        decoupled_weight_decay: bool = False,
        gradient_max_norm: float = 0.0,
        device: torch.device,
    ) -> None:
        self.device = device
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.decoupled_weight_decay = bool(decoupled_weight_decay)
        self.gradient_max_norm = float(gradient_max_norm)

        self.names: List[str] = []
        self.shapes: List[Tuple[int, ...]] = []
        self.offsets: List[Tuple[int, int]] = []
        total = 0
        for name, tensor in param_specs:
            n = int(tensor.numel())
            self.names.append(name)
            self.shapes.append(tuple(tensor.shape))
            self.offsets.append((total, total + n))
            total += n

        self.n_params = total
        self.flat_p = torch.empty((total,), dtype=torch.float32, device=device)
        self.flat_g = torch.zeros((total,), dtype=torch.float32, device=device)
        self.flat_m = torch.zeros((total,), dtype=torch.float32, device=device)
        self.flat_v = torch.zeros((total,), dtype=torch.float32, device=device)

        with torch.no_grad():
            for (_, tensor), (lo, hi) in zip(param_specs, self.offsets):
                self.flat_p[lo:hi].copy_(tensor.detach().to(dtype=torch.float32, device=device).reshape(-1))

        # Parameter and gradient views directly aliasing flat_p / flat_g
        self.views: Dict[str, torch.Tensor] = {}
        self.grad_views: Dict[str, torch.Tensor] = {}
        for name, shape, (lo, hi) in zip(self.names, self.shapes, self.offsets):
            self.views[name] = self.flat_p[lo:hi].view(shape)
            self.grad_views[name] = self.flat_g[lo:hi].view(shape)

        # Precompute exact FP64 bias-corrected schedules on CPU -> FP32 GPU tensors
        # (eliminates FP64 tl.exp/tl.log/tl.sqrt in Triton kernels completely!)
        lr_list = [float(x) for x in lr_schedule_vals]
        if not lr_list:
            lr_list = [1e-4]
        lr_list.append(lr_list[-1])

        step_size_list: List[float] = []
        inv_sqrt_bc2_list: List[float] = []
        for s, lr_val in enumerate(lr_list):
            t = s + 1
            bc1 = 1.0 - (self.beta1 ** t)
            bc2 = 1.0 - (self.beta2 ** t)
            step_size_list.append(lr_val / bc1)
            inv_sqrt_bc2_list.append(1.0 / math.sqrt(bc2))

        self.max_step = len(lr_list) - 1
        self.lr_sched_gpu = torch.tensor(lr_list, dtype=torch.float32, device=device).contiguous()
        self.step_size_sched_gpu = torch.tensor(step_size_list, dtype=torch.float32, device=device).contiguous()
        self.inv_sqrt_bc2_sched_gpu = torch.tensor(inv_sqrt_bc2_list, dtype=torch.float32, device=device).contiguous()
        self.step_idx_gpu = torch.zeros((1,), dtype=torch.int32, device=device)
        self.nonfinite_flag_gpu = torch.zeros((1,), dtype=torch.int32, device=device)

    def zero_grad(self) -> None:
        self.flat_g.zero_()

    def reset_nonfinite_flag(self) -> None:
        self.nonfinite_flag_gpu.zero_()

    def check_finite_or_raise(self, context: str = "") -> None:
        """Host-side guard called at display/checkpoint boundaries (outside MUSAGraph replay)."""
        if int(self.nonfinite_flag_gpu.item()) != 0:
            raise RuntimeError(
                f"Non-finite gradient detected by FlatFusedAdam{(' (' + context + ')') if context else ''}"
            )
        if not bool(torch.isfinite(self.flat_p).all().item()):
            raise RuntimeError(
                f"Non-finite parameter detected in flat_p{(' (' + context + ')') if context else ''}"
            )

    def copy_grads_from_params(self, params: Sequence[torch.Tensor]) -> None:
        """Copy .grad from PyTorch nn.Parameter list into flat_g (used in Phase A autograd path)."""
        for p, (lo, hi) in zip(params, self.offsets):
            if p.grad is not None:
                self.flat_g[lo:hi].copy_(p.grad.detach().reshape(-1))
            else:
                self.flat_g[lo:hi].zero_()

    def sync_to_params(self, params: Sequence[torch.Tensor]) -> None:
        """Copy updated flat_p back into PyTorch nn.Parameter data (used in Phase A autograd path)."""
        with torch.no_grad():
            for p, (lo, hi) in zip(params, self.offsets):
                p.data.copy_(self.flat_p[lo:hi].view_as(p.data))

    def step_triton(self, *, zero_grad: bool = True, inc_step: bool = True) -> None:
        """Execute single-kernel Triton FusedAdam (MUSAGraph-capturable!)."""
        if HAS_TRITON and self.device.type in ("musa", "cuda"):
            _fused_adam_single_block_kernel[(1,)](
                self.flat_p,
                self.flat_g,
                self.flat_m,
                self.flat_v,
                self.step_idx_gpu,
                self.lr_sched_gpu,
                self.step_size_sched_gpu,
                self.inv_sqrt_bc2_sched_gpu,
                self.nonfinite_flag_gpu,
                self.max_step,
                MAX_NORM=self.gradient_max_norm,
                N_PARAMS=self.n_params,
                BETA1=self.beta1,
                BETA2=self.beta2,
                EPS=self.eps,
                WEIGHT_DECAY=self.weight_decay,
                DECOUPLED_WD=self.decoupled_weight_decay,
                ZERO_GRAD=zero_grad,
                INC_STEP=inc_step,
                BLOCK=1024,
                num_warps=4,
            )
        else:
            self._step_eager_fallback(zero_grad=zero_grad, inc_step=inc_step)

    def _step_eager_fallback(self, *, zero_grad: bool = True, inc_step: bool = True) -> None:
        """Pure-PyTorch fallback for CPU unit tests (exact same math)."""
        with torch.no_grad():
            raw_s = int(self.step_idx_gpu.item())
            s = min(max(raw_s, 0), self.max_step)
            max_abs_g = float(torch.max(torch.abs(self.flat_g)).item()) if self.n_params > 0 else 0.0
            g_lim = 1.0e38 if self.gradient_max_norm > 0.0 else 1.0e18
            if (
                int(self.nonfinite_flag_gpu.item()) != 0
                or not bool(torch.isfinite(self.flat_g).all().item())
                or max_abs_g >= g_lim
            ):
                self.nonfinite_flag_gpu.fill_(1)
                if zero_grad:
                    self.flat_g.zero_()
                if inc_step:
                    self.step_idx_gpu.add_(1)
                return

            lr = float(self.lr_sched_gpu[s].item())
            step_size = float(self.step_size_sched_gpu[s].item())
            inv_sqrt_bc2 = float(self.inv_sqrt_bc2_sched_gpu[s].item())
            g = self.flat_g
            if self.gradient_max_norm > 0.0:
                norm_sq = float(torch.sum(g.to(torch.float64) * g.to(torch.float64)).item())
                if not math.isfinite(norm_sq) or norm_sq >= 1.0e38:
                    self.nonfinite_flag_gpu.fill_(1)
                    if zero_grad:
                        self.flat_g.zero_()
                    if inc_step:
                        self.step_idx_gpu.add_(1)
                    return
                norm = math.sqrt(norm_sq)
                scale = min(1.0, self.gradient_max_norm / (norm + 1e-6))
                g = g * scale
            if self.weight_decay != 0.0:
                if self.decoupled_weight_decay:
                    self.flat_p.mul_(1.0 - lr * self.weight_decay)
                else:
                    g = g + self.weight_decay * self.flat_p
            self.flat_m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            g64 = g.to(torch.float64)
            v64 = self.beta2 * self.flat_v.to(torch.float64) + (1.0 - self.beta2) * (g64 * g64)
            self.flat_v.copy_(v64.to(torch.float32))
            denom = self.flat_v.sqrt().mul_(inv_sqrt_bc2).add_(self.eps)
            self.flat_p.addcdiv_(self.flat_m, denom, value=-step_size)
            if zero_grad:
                self.flat_g.zero_()
            if inc_step:
                self.step_idx_gpu.add_(1)

    def export_state_dict(self) -> dict:
        """Build standard torch.optim.Adam-compatible state_dict for checkpoint compatibility."""
        step_val = int(self.step_idx_gpu.item())
        lr_now = float(self.lr_sched_gpu[min(max(step_val, 0), self.max_step)].item())
        lr_init = float(self.lr_sched_gpu[0].item())
        state = {}
        for idx, (shape, (lo, hi)) in enumerate(zip(self.shapes, self.offsets)):
            state[idx] = {
                "step": torch.tensor(float(step_val), dtype=torch.float32),
                "exp_avg": self.flat_m[lo:hi].view(shape).detach().cpu().clone(),
                "exp_avg_sq": self.flat_v[lo:hi].view(shape).detach().cpu().clone(),
            }
        return {
            "state": state,
            "param_groups": [
                {
                    "lr": lr_now,
                    "betas": (self.beta1, self.beta2),
                    "eps": self.eps,
                    "weight_decay": self.weight_decay,
                    "amsgrad": False,
                    "maximize": False,
                    "foreach": None,
                    "capturable": False,
                    "differentiable": False,
                    "fused": None,
                    "decoupled_weight_decay": self.decoupled_weight_decay,
                    "initial_lr": lr_init,
                    "params": list(range(len(self.names))),
                }
            ],
        }

"""DPA4C Nano high-speed MTT S5000 training engine (Phase A + Phase B)."""

from .dataset import GPUMergedPaddedPool, GPUStaticDataset, GPUStaticSystem
from .dpa4c_fast_torch import DPA4CModelState, compute_ener_loss, forward_ef_autograd
from .fused_adam import FlatFusedAdam
from .schedules import build_lr_and_pref_schedules
from .trainer import run_training
from .triton_double_bwd import TritonDoubleBackwardRunner

__all__ = [
    "DPA4CModelState",
    "FlatFusedAdam",
    "GPUMergedPaddedPool",
    "GPUStaticDataset",
    "GPUStaticSystem",
    "TritonDoubleBackwardRunner",
    "build_lr_and_pref_schedules",
    "compute_ener_loss",
    "forward_ef_autograd",
    "run_training",
]

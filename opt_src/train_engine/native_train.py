"""Native MTT S5000 (mp_31) `.mubin` + Driver API Phase-2 (:v5.5, ABI 2615) fused training runner.

Drop-in high-throughput backend for `train_engine.trainer`:
  - Phase-2 `:v5.5` high-occupancy zero-grid-barrier + provisional dual-bank + disjoint CTA-45 split (`T <= 4`, `B <= 8`):
    * Primary ZERO-BARRIER path (`DPA_TRAIN_V5_F45=auto|pb|pb_split`, default when `max_norm == 0.0`):
      - `PIPE-384` FittingNet (`AUTO` locked to `pipe` 384T: balanced-tree fold + non-zero-warp prefetch + 2-way ILP K4)
      -> P0b-exact `F2_edge_1a` (`128T`, `occ=8`, exact FP64 force residual `(vx*dam - flbl)*dam` + `1/nat` energy adjoint)
      -> `F3a` (`PIPE-384`)
      -> `F3b4_mix_atom` (`256T TILE=32 S=1` on A01/G06, `128T TILE=16 occ=8 S=4` on A08; 0-barrier `n_eff` for `B==1`)
      -> Disjoint CTA-45 Split `F45_pb_split` (`49/50` x `384T <= 56 MPs` 1 wave, `<=29 KiB` LDS, 3..4 barriers on CTAs `45..48`)
      -> Dedicated `PF_CACHE_DST` (`T*T` x `64T`, 0 grid barriers, bit-exact to `K00`)
      [+ 1x `pb_sync` at end of `K`-step graph copying 0 bytes for even `K`!].
    * Legacy mono dual-bank fallback (`DPA_TRAIN_V5_F45=pb_mono`): `F45_pb` (`46/47` x `768T`, clears `stats[49..51]`).
    * Sequential 6-launch zero-barrier fallback (`max_norm > 0` or `DPA_TRAIN_V5_F45=seq`):
      `F1 -> F2 -> F3a -> F3b4_mix_atom -> F4_rad_pf_atom (35x256T) -> F5 (37/38x768T)`.
    * Opt-in experimental barrier modes (default OFF): `bar` (`F45_bar`) and `small_fuse` (`N <= 16`).
  - Legacy `:v4` 5/6-launch standalone fallback (`DPA_TRAIN_V5=0` or `T > 4`).
  - Zero Triton runtime JIT, zero muBLAS calls, zero floating-point atomics.
  - Strict IEEE FP32 + FP64 energy/force loss, frequency gradients, partial reductions,
    Adam second-moment accumulation, and display MSE/guard evaluation.
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .dataset import GPUMergedPaddedPool, GPUStaticDataset, GPUStaticSystem
from .dpa4c_fast_torch import (
    DPA4CModelState,
    SHORT_NAMES,
    compute_ener_loss,
    forward_ef_autograd,
)
from .fused_adam import FlatFusedAdam
from .v7_train import V7TrainAdapter, is_v7_eligible, is_v7_native_available
from .v6_train import V6TrainAdapter, is_v6_eligible, is_v6_native_available

# ---------------------------------------------------------------------------
# ABI Constants (must match `musa_src/dpa4c_train_abi.h` bit-for-bit)
# ---------------------------------------------------------------------------
DPA4C_TRAIN_ABI_VERSION = 2615
DPA4C_TRAIN_DESC_COUNT = 80
DPA4C_TRAIN_KFN_COUNT = 35
DPA4C_TRAIN_MAX_T_ACT = 16
DPA4C_TRAIN_MAX_STATS = 256
DPA4C_TRAIN_EVAL_OUT_MAX_SLOTS = 64
DPA4C_TRAIN_EVAL_OUT_ELEMS = 3 + 2 * DPA4C_TRAIN_EVAL_OUT_MAX_SLOTS

DPA4C_V3_F4_COMPACT_STATS = 90
DPA4C_V3_F4_BASE_FB_STATS = 86
DPA4C_V3_F5_GRID_CTAS = 38

DPA4C_V5_FIT_RO_CTAS = 37
DPA4C_V5_RAD_PF_CTAS = 35
DPA4C_V5_COMPACT_STATS = 72
DPA4C_V5_PB_STATS = 52
DPA4C_V5_F45_PB_GRID_CTAS = 47
DPA4C_V5_F45_PB_SPLIT_GRID_CTAS = 50
DPA4C_V5_F45_BAR_GRID_CTAS = 38
DPA4C_V5_SMALL_MAX_N = 16
DPA4C_V5_MAX_BATCH = 8
HAS_NATIVE_TRAIN = True

# Kernel IDs matching `dpa4c_train_launcher.c` enum (0..34)
TR_KFN_K00_INIT_CACHE = 0
TR_KFN_F1_FWD_BWD1 = 1
TR_KFN_F1_SN6_FWD_BWD1 = 2
TR_KFN_F2_EDGE_FORCE_LOSS = 3
TR_KFN_F3A_JVP_RO_FIT_BWD2 = 4
TR_KFN_F3A_SN6_JVP_RO_FIT_BWD2 = 5
TR_KFN_F3B_EDGE_BWD2 = 6
TR_KFN_F3_FULL_JVP_BWD2 = 7
TR_KFN_F4_WGRAD_REDUCE = 8
TR_KFN_F4B_PAIR_FINISH = 9
TR_KFN_F5_ADAM_AND_CACHE = 10
TR_KFN_EVAL_METRICS = 11
TR_KFN_V5_F1_EDGE_768 = 12
TR_KFN_V5_F1_EDGE_384 = 13
TR_KFN_V5_F1_EDGE_192 = 14
TR_KFN_V5_F2_EDGE_1A = 15
TR_KFN_V5_F3A_EDGE_768 = 16
TR_KFN_V5_F3A_EDGE_384 = 17
TR_KFN_V5_F3A_EDGE_192 = 18
TR_KFN_V5_F3B4_MIX_ATOM = 19
TR_KFN_V5_F4_RAD_PF_ATOM = 20
TR_KFN_V5_F45_PB = 21
TR_KFN_V5_PB_SYNC = 22
TR_KFN_V5_F45_BAR = 23
TR_KFN_V5_F123A_SMALL = 24
TR_KFN_V5_F3B45_SMALL = 25
TR_KFN_V5_F1_W1 = 26
TR_KFN_V5_F3A_W1 = 27
TR_KFN_V5_F1_B2 = 28
TR_KFN_V5_F3A_B2 = 29
TR_KFN_V5_F1_B4 = 30
TR_KFN_V5_F3A_B4 = 31
TR_KFN_V5_F3B4_MIX_ATOM_128 = 32
TR_KFN_V5_F45_PB_SPLIT = 33
TR_KFN_V5_PF_CACHE_DST = 34

FIT_WT_TOTAL = (18 * 96 + 24 * 96 + 24 * 96 + 24 * 72 + 24 * 96 + 24 * 96) * 4  # 50,688 floats (12,672 float4s)
FP_COUNT = 18

TR_MODE_IS_MERGED = 1 << 0
TR_MODE_LOAD_SCHED = 1 << 1
TR_MODE_SAVE_FPRED = 1 << 2
TR_MODE_EVAL_ONLY = 1 << 3
TR_MODE_RUN_ADAM = 1 << 4
TR_MODE_ZERO_GRAD = 1 << 5
TR_MODE_INC_STEP = 1 << 6
TR_MODE_FUSE_F3 = 1 << 7
TR_MODE_K11_SPLIT_SHIFT = 8
TR_MODE_K11_SPLIT_MASK = 7 << 8
TR_MODE_EVAL_SKIP_K00 = 1 << 11
TR_MODE_USE_SN6 = 1 << 12
TR_MODE_EVAL_SLOT_SHIFT = 13
TR_MODE_EVAL_SLOT_MASK = 63 << 13
TR_MODE_V5_PROF_SHIFT = 13
TR_MODE_V5_PROF_MASK = 7 << 13
TR_MODE_EVAL_GUARD = 1 << 19
TR_MODE_V5_ENABLE = 1 << 20
TR_MODE_V5_BLK_192 = 1 << 21
TR_MODE_V5_PB_SPLIT = 1 << 22
TR_MODE_V5_SKIP_INACT_TE = 1 << 23
TR_MODE_V5_PB_DUAL = 1 << 24
TR_MODE_V5_F45_BAR = 1 << 25
TR_MODE_V5_SMALL_FUSE = 1 << 26
TR_MODE_V5_BLK_768 = 1 << 27
TR_MODE_V5_FIT_SHIFT = 28
TR_MODE_V5_FIT_MASK = 3 << 28
TR_MODE_V5_F3B4_128 = 1 << 30

TR_V5_FIT_PIPE = 0
TR_V5_FIT_W1 = 1
TR_V5_FIT_B2 = 2
TR_V5_FIT_B4 = 3

TR_V5_PROF_NONE = 0
TR_V5_PROF_F3B4_FIT = 1
TR_V5_PROF_F3B4_RAD = 2
TR_V5_PROF_F45_FIT = 3
TR_V5_PROF_F45_RAD = 4
TR_V5_PROF_F45_PF_TE = 5

TD_FLAT_P = 0
TD_FLAT_G = 1
TD_FLAT_M = 2
TD_FLAT_V = 3
TD_STEP_IDX = 4
TD_NONFINITE = 5
TD_FRAME_SCHED = 6
TD_PREF_E_SCHED = 7
TD_PREF_F_SCHED = 8
TD_LR_SCHED = 9
TD_STEP_SIZE_SCHED = 10
TD_INV_SQRT_BC2_SCHED = 11
TD_STEP_SNAPSHOT = 12
TD_CONFIG = 13

TD_TYPE_IDS = 14
TD_ATYPE_SRC = 15
TD_ATOM_MASK_SRC = 16
TD_NAT_TRUE_SRC = 17
TD_ROW_PTR = 18
TD_SRC = 19
TD_PID = 20
TD_R = 21
TD_INV_R = 22
TD_U = 23
TD_ENV = 24
TD_DENV = 25
TD_DIV0_SRC = 26
TD_DIVP_SRC = 27
TD_ENERGY_LBL = 28
TD_FORCE_LBL = 29
TD_MEAN = 30
TD_INV_STD = 31
TD_OUT_BIAS = 32

TD_BATCH_FIDS = 33
TD_T_ACT_EMB = 34
TD_PF_CACHE = 35
TD_FIT_WT = 36
TD_B_ATYPE = 37
TD_B_AMASK = 38
TD_B_DIV0 = 39
TD_B_DIVP = 40
TD_M_BUF = 41
TD_DESC = 42
TD_ATOM_E = 43
TD_G_DESC = 44
TD_G_RED = 45
TD_F_PRED = 46
TD_GE = 47
TD_GF = 48
TD_GRID_BARRIER = 49
TD_DOT_M = 50
TD_DOT_DESC = 51
TD_TG_DESC = 52
TD_TG_RED = 53
TD_FIT_PLANES = 54
TD_PARTIAL_RAD = 55
TD_PARTIAL_RO = 56
TD_PARTIAL_PF = 57
TD_CENTER_GRAD = 58
TD_PF_ADJ = 59
TD_GRAD_STATS = 60
TD_EDGE_JET = 61
TD_U_INVR = 62
TD_EVAL_OUT = 63
TD_V5_HE_GEOM = 64
TD_V5_INC_CSR = 65
TD_V5_GRP_R = 66
TD_V5_GRP_HE_PTR = 67
TD_V5_FRAME_META = 68
TD_V5_GRP_JET = 69
TD_V5_SC_CACHE = 70
TD_V5_PARTIAL_PF = 71
TD_PB_FLAT_P = 72
TD_PB_FLAT_M = 73
TD_PB_FLAT_V = 74
TD_PB_T_ACT_EMB = 75
TD_PB_PF_CACHE = 76
TD_PB_FIT_WT = 77
TD_PB_STATE = 78
TD_PB_RESERVED = 79

# TrainConfig C struct layout: 20 x int32 + 6 x float32 + 1 x float64 + 2 x int32 + 1 x float64 = 128 B
TRAIN_CONFIG_STRUCT_FMT = "<20i6fd2id"
TRAIN_CONFIG_STRUCT_SIZE = 128
assert struct.calcsize(TRAIN_CONFIG_STRUCT_FMT) == TRAIN_CONFIG_STRUCT_SIZE

_C_LIB_CACHE: Optional[Tuple[ctypes.CDLL, str, str]] = None


def _sync_device(device: torch.device) -> None:
    if device.type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize(device)
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _current_stream_ptr(device: torch.device) -> int:
    if device.type == "musa" and hasattr(torch, "musa"):
        s = torch.musa.current_stream(device)
        if not hasattr(s, "musa_stream"):
            raise RuntimeError(f"MUSA stream object {type(s).__name__} lacks 'musa_stream' handle")
        return int(s.musa_stream)
    if device.type == "cuda" and torch.cuda.is_available():
        s = torch.cuda.current_stream(device)
        if not hasattr(s, "cuda_stream"):
            raise RuntimeError(f"CUDA stream object {type(s).__name__} lacks 'cuda_stream' handle")
        return int(s.cuda_stream)
    raise RuntimeError(f"Unsupported device type for native stream launch: {device}")


def find_native_artifacts() -> Tuple[Optional[Path], Optional[Path]]:
    """Locate prebuilt (`libdpa4c_train.so`, `dpa4c_train_kernels.mubin`) pair."""
    candidates: List[Path] = []
    env_dir = (os.environ.get("DPA_TRAIN_MUBIN_DIR") or "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(Path(__file__).resolve().parent / "musa_src")
    candidates.append(Path("/opt/dpa-opt/train_engine/musa_src"))

    for base in candidates:
        so_p = base / "libdpa4c_train.so"
        mubin_p = base / "dpa4c_train_kernels.mubin"
        if so_p.is_file() and mubin_p.is_file():
            return so_p.resolve(), mubin_p.resolve()
    return None, None


def is_native_available(device: Optional[torch.device] = None) -> bool:
    """Return True iff native mp_31 `.mubin` + `.so` artifacts exist and device is MUSA."""
    if device is not None and device.type != "musa":
        return False
    so_p, mubin_p = find_native_artifacts()
    return so_p is not None and mubin_p is not None


def _load_native_lib(so_path: Path, mubin_path: Path) -> ctypes.CDLL:
    global _C_LIB_CACHE
    so_str = str(so_path.resolve())
    mubin_str = str(mubin_path.resolve())
    if _C_LIB_CACHE is not None:
        lib, cached_so, cached_mubin = _C_LIB_CACHE
        if cached_so == so_str and cached_mubin == mubin_str:
            rc = int(lib.dpa4c_train_ensure_loaded())
            if rc != 0:
                err = lib.dpa4c_train_last_error().decode("utf-8", errors="replace")
                raise RuntimeError(f"dpa4c_train_ensure_loaded failed (rc={rc}): {err}")
            return lib

    lib = ctypes.CDLL(so_str)
    lib.dpa4c_train_abi_version.argtypes = []
    lib.dpa4c_train_abi_version.restype = ctypes.c_int

    abi = int(lib.dpa4c_train_abi_version())
    if abi != DPA4C_TRAIN_ABI_VERSION:
        raise RuntimeError(
            f"Native train ABI mismatch: libdpa4c_train.so reports {abi}, "
            f"expected {DPA4C_TRAIN_ABI_VERSION}"
        )

    lib.dpa4c_train_last_error.argtypes = []
    lib.dpa4c_train_last_error.restype = ctypes.c_char_p

    lib.dpa4c_train_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.dpa4c_train_init.restype = ctypes.c_int

    lib.dpa4c_train_ensure_loaded.argtypes = []
    lib.dpa4c_train_ensure_loaded.restype = ctypes.c_int

    lib.dpa4c_train_init_cache.argtypes = [
        ctypes.c_void_p,  # const uint64_t* desc
        ctypes.c_int,     # B
        ctypes.c_int,     # T
        ctypes.c_int,     # mode
        ctypes.c_void_p,  # void* raw_stream
    ]
    lib.dpa4c_train_init_cache.restype = ctypes.c_int

    lib.dpa4c_train_step.argtypes = [
        ctypes.c_void_p,  # const uint64_t* desc
        ctypes.c_int,     # N
        ctypes.c_int,     # nat
        ctypes.c_int,     # emax
        ctypes.c_int,     # B
        ctypes.c_int,     # T
        ctypes.c_int,     # n_params
        ctypes.c_int,     # mode
        ctypes.c_int,     # steps
        ctypes.c_int,     # fit_warps_override
        ctypes.c_void_p,  # void* raw_stream
    ]
    lib.dpa4c_train_step.restype = ctypes.c_int

    lib.dpa4c_train_eval_ef.argtypes = [
        ctypes.c_void_p,  # const uint64_t* desc
        ctypes.c_int,     # N
        ctypes.c_int,     # nat
        ctypes.c_int,     # emax
        ctypes.c_int,     # B
        ctypes.c_int,     # T
        ctypes.c_int,     # fit_warps_override
        ctypes.c_void_p,  # void* raw_stream
    ]
    lib.dpa4c_train_eval_ef.restype = ctypes.c_int

    lib.dpa4c_train_eval_ef_ex.argtypes = [
        ctypes.c_void_p,  # const uint64_t* desc
        ctypes.c_int,     # N
        ctypes.c_int,     # nat
        ctypes.c_int,     # emax
        ctypes.c_int,     # B
        ctypes.c_int,     # T
        ctypes.c_int,     # skip_k00
        ctypes.c_void_p,  # void* raw_stream
    ]
    lib.dpa4c_train_eval_ef_ex.restype = ctypes.c_int

    lib.dpa4c_train_eval_ef_v2.argtypes = [
        ctypes.c_void_p,  # const uint64_t* desc
        ctypes.c_int,     # N
        ctypes.c_int,     # nat
        ctypes.c_int,     # emax
        ctypes.c_int,     # B
        ctypes.c_int,     # T
        ctypes.c_int,     # skip_k00
        ctypes.c_int,     # use_sn6
        ctypes.c_void_p,  # void* raw_stream
    ]
    lib.dpa4c_train_eval_ef_v2.restype = ctypes.c_int

    lib.dpa4c_train_eval_metrics.argtypes = [
        ctypes.c_void_p,  # const uint64_t* desc
        ctypes.c_int,     # N
        ctypes.c_int,     # nat
        ctypes.c_int,     # emax
        ctypes.c_int,     # B
        ctypes.c_int,     # T
        ctypes.c_int,     # skip_k00
        ctypes.c_int,     # out_slot
        ctypes.c_int,     # check_guard
        ctypes.c_int,     # use_sn6
        ctypes.c_void_p,  # void* raw_stream
    ]
    lib.dpa4c_train_eval_metrics.restype = ctypes.c_int

    lib.dpa4c_train_pb_sync.argtypes = [
        ctypes.c_void_p,  # const uint64_t* desc
        ctypes.c_int,     # T
        ctypes.c_void_p,  # void* raw_stream
    ]
    lib.dpa4c_train_pb_sync.restype = ctypes.c_int

    lib.dpa4c_train_launch_single.argtypes = [
        ctypes.c_int,     # kfn_id
        ctypes.c_void_p,  # const uint64_t* desc
        ctypes.c_int,     # N
        ctypes.c_int,     # nat
        ctypes.c_int,     # emax
        ctypes.c_int,     # B
        ctypes.c_int,     # T
        ctypes.c_int,     # mode
        ctypes.c_uint,    # grid_x
        ctypes.c_uint,    # block_x
        ctypes.c_void_p,  # void* raw_stream
    ]
    lib.dpa4c_train_launch_single.restype = ctypes.c_int

    lib.dpa4c_train_persistent_max_ctas.argtypes = []
    lib.dpa4c_train_persistent_max_ctas.restype = ctypes.c_int

    lib.dpa4c_train_persistent_diag.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.dpa4c_train_persistent_diag.restype = ctypes.c_int

    lib.dpa4c_train_persistent_steps.argtypes = [
        ctypes.c_void_p,  # const uint64_t* desc
        ctypes.c_int,     # N
        ctypes.c_int,     # nat
        ctypes.c_int,     # emax
        ctypes.c_int,     # B
        ctypes.c_int,     # T
        ctypes.c_int,     # mode
        ctypes.c_int,     # steps
        ctypes.c_uint,    # grid_ctas
        ctypes.c_void_p,  # void* raw_stream
    ]
    lib.dpa4c_train_persistent_steps.restype = ctypes.c_int

    # Validate companion build_manifest.json fail-closed (prevents mixed-ABI or spilled artifacts!)
    manifest_p = mubin_path.parent / "build_manifest.json"
    if not manifest_p.is_file():
        raise RuntimeError(f"Native train manifest missing (fail-closed): {manifest_p}")
    man = json.loads(manifest_p.read_text(encoding="utf-8"))
    man_abi = man.get("abi_version")
    if man_abi != DPA4C_TRAIN_ABI_VERSION:
        raise RuntimeError(
            f"Native train manifest ABI mismatch: {manifest_p} reports {man_abi}, expected {DPA4C_TRAIN_ABI_VERSION}"
        )
    if man.get("zero_spill_verified") is not True:
        raise RuntimeError(
            f"Native train manifest zero_spill_verified is not True in {manifest_p}: {man.get('zero_spill_verified')!r}"
        )
    mubin_sha = hashlib.sha256(mubin_path.read_bytes()).hexdigest()
    so_sha = hashlib.sha256(so_path.read_bytes()).hexdigest()
    if man.get("dpa4c_train_kernels_mubin_sha256") != mubin_sha:
        raise RuntimeError(f"Native train .mubin SHA-256 mismatch against {manifest_p}")
    if man.get("libdpa4c_train_so_sha256") != so_sha:
        raise RuntimeError(f"Native train .so SHA-256 mismatch against {manifest_p}")

    libmusa_hint: Optional[bytes] = None
    triton_lib = (os.environ.get("TRITON_LIBMUSA_PATH") or "").strip()
    if triton_lib:
        cand = Path(triton_lib) / "libmusa.so"
        if cand.is_file():
            libmusa_hint = str(cand).encode("utf-8")

    rc = int(lib.dpa4c_train_init(mubin_str.encode("utf-8"), libmusa_hint))
    if rc != 0:
        err = lib.dpa4c_train_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"dpa4c_train_init failed (rc={rc}): {err}")

    rc = int(lib.dpa4c_train_ensure_loaded())
    if rc != 0:
        err = lib.dpa4c_train_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"dpa4c_train_ensure_loaded failed (rc={rc}): {err}")

    _C_LIB_CACHE = (lib, so_str, mubin_str)
    return lib


def pack_train_config_bytes(
    name_to_offset: Dict[str, int],
    *,
    n_params: int,
    n_type_emb_elems: int,
    max_step: int,
    decoupled_wd: bool,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    max_norm: float,
) -> bytes:
    """Pack exact 128-byte `TrainConfig` C struct (little-endian, 8-byte aligned)."""
    return struct.pack(
        TRAIN_CONFIG_STRUCT_FMT,
        int(name_to_offset["type_emb"]),
        int(name_to_offset["freqs"]),
        int(name_to_offset["rad_w0"]),
        int(name_to_offset["rad_w1"]),
        int(name_to_offset["pf_w0"]),
        int(name_to_offset["pf_w1"]),
        int(name_to_offset["wa1"]),
        int(name_to_offset["wa2"]),
        int(name_to_offset["wp2"]),
        int(name_to_offset["fit_w0"]),
        int(name_to_offset["fit_b0"]),
        int(name_to_offset["fit_w1"]),
        int(name_to_offset["fit_b1"]),
        int(name_to_offset["fit_w2"]),
        int(name_to_offset["fit_b2"]),
        int(name_to_offset["fit_w3"]),
        int(name_to_offset["fit_b3"]),
        int(n_params),
        int(max_step),
        1 if decoupled_wd else 0,
        float(beta1),
        float(beta2),
        float(eps),
        float(weight_decay),
        float(max_norm),
        float(1.0 - float(beta1)),  # om_beta1: FP64 complement -> FP32 (bit-exact with FlatFusedAdam)
        float(beta2),               # beta2_f64
        int(n_type_emb_elems),      # dynamic ntypes * 8
        0,                          # pad_i32
        0.0,                        # reserved_f64
    )


def _build_desc_tensor(slot_ptrs: Dict[int, torch.Tensor], device: torch.device) -> torch.Tensor:
    """Build 80-entry uint64 (stored in int64 tensor) GPU descriptor address table."""
    arr = np.zeros((DPA4C_TRAIN_DESC_COUNT,), dtype=np.uint64)
    for idx, t in slot_ptrs.items():
        if not (0 <= idx < DPA4C_TRAIN_DESC_COUNT):
            raise ValueError(f"Descriptor slot {idx} out of range 0..{DPA4C_TRAIN_DESC_COUNT - 1}")
        if not t.is_contiguous():
            raise ValueError(f"Descriptor slot {idx} tensor must be contiguous")
        arr[idx] = np.uint64(t.data_ptr())
    return torch.from_numpy(arr.view(np.int64).copy()).to(device=device, dtype=torch.int64).contiguous()


@dataclass
class _NativeSlot:
    """Static GPU workspace & descriptor table for one system (or merged padded pool)."""
    slot_id: int
    is_merged: bool
    source: Union[GPUStaticSystem, GPUMergedPaddedPool]
    B: int
    nat: int
    N: int
    emax: int
    frame_sched: torch.Tensor       # [max_step + 1, B] i32
    batch_fids: torch.Tensor        # [B] i32
    b_atype: torch.Tensor           # [N] i32
    b_amask: torch.Tensor           # [N] f32
    b_div0: torch.Tensor            # [N] f32
    b_divp: torch.Tensor            # [N] f32
    m_buf: torch.Tensor             # [N, 40] f32
    desc: torch.Tensor              # [N, 72] f32
    atom_e: torch.Tensor            # [N] f64
    g_desc: torch.Tensor            # [N, 72] f32
    g_red: torch.Tensor             # [N, 48] f32
    f_pred: torch.Tensor            # [N, 4] f32
    gE: torch.Tensor                # [B] f32
    gF: torch.Tensor                # [N, 4] f32
    dot_m: torch.Tensor             # [N, 40] f32
    dot_desc: torch.Tensor          # [N, 72] f32
    tg_desc: torch.Tensor           # [N, 72] f32
    tg_red: torch.Tensor            # [N, 40] f32
    fit_planes: torch.Tensor        # [18 * N * 96] f32
    partial_rad: torch.Tensor       # [N * S, 992] f32 ([0..31]=16 FP64 freqs, [32..991]=768+192 f32 w0/w1)
    partial_ro: torch.Tensor        # [N, 48] f32
    partial_pf: torch.Tensor        # [N * S, T, 16] f64 (full FP64 across split boundaries)
    edge_jet: torch.Tensor          # [B * emax, 8, 2] f32 (gvec2{rad, drad_dr})
    sc_cache: torch.Tensor          # [B * emax, 16, 2] f32 (:v5 L2 sin/cos cache, 0 sincosf in F3b)
    v5_partial_pf: torch.Tensor     # [DPA4C_V5_MAX_RAD_CTAS, T*T, 16] f64 (:v5 pair-indexed partials)
    desc_gpu: torch.Tensor          # [80] int64 (uint64 device ptrs)
    keepalive: List[torch.Tensor]
    graph_1step: Optional[Any] = None
    graph_multi: Optional[Any] = None


@dataclass
class _EvalScratch:
    sys_obj: GPUStaticSystem
    chunk_b: int
    nat: int
    emax: int
    nbytes: int
    atom_e: torch.Tensor
    f_pred: torch.Tensor
    batch_fids: torch.Tensor
    batch_fids_cpu: torch.Tensor
    eval_desc: torch.Tensor
    keepalive: List[torch.Tensor]


class NativeMusaTrainRunner:
    """5/6-launch native mp_31 `.mubin` analytic double-backward + parallel Adam trainer."""

    def __init__(
        self,
        dataset: GPUStaticDataset,
        state: DPA4CModelState,
        optimizer: FlatFusedAdam,
        trn_sys_ids: np.ndarray,
        trn_frame_ids_list: Sequence[np.ndarray],
        pref_e_sched: Sequence[float],
        pref_f_sched: Sequence[float],
        *,
        use_musa_graph: bool = True,
        multi_step: int = 1,
        fit_warps_override: Optional[int] = None,
        use_v6: bool = True,
        use_v7: bool = True,
        require_v7: bool = False,
        enable_ema: bool = False,
    ) -> None:
        self.dataset = dataset
        self.state = state
        self.optimizer = optimizer
        self.device = dataset.device
        self.t_act = int(dataset.t_act)
        self.trn_sys_ids = trn_sys_ids
        self.trn_frame_ids_list = trn_frame_ids_list

        if self.device.type != "musa":
            raise RuntimeError(f"NativeMusaTrainRunner requires MUSA device, got {self.device}")
        if self.t_act <= 0 or self.t_act > DPA4C_TRAIN_MAX_T_ACT:
            raise RuntimeError(
                f"NativeMusaTrainRunner supports 1 <= t_act <= {DPA4C_TRAIN_MAX_T_ACT}, got {self.t_act}"
            )

        so_p, mubin_p = find_native_artifacts()
        if so_p is None or mubin_p is None:
            raise FileNotFoundError(
                "Native training artifacts (libdpa4c_train.so, dpa4c_train_kernels.mubin) not found"
            )
        self.so_path = so_p
        self.mubin_path = mubin_p
        with torch.musa.device(self.device):
            self._lib = _load_native_lib(so_p, mubin_p)

        if fit_warps_override is None:
            fw_raw = (os.environ.get("DPA_TRAIN_FIT_WARPS") or "0").strip()
            self.fit_warps_override = int(fw_raw) if fw_raw.isdigit() else 0
        else:
            self.fit_warps_override = int(fit_warps_override)

        # Geometry-aware F3 fusion, Split-Edge K11 (`S in {1, 2, 4}`), persistent cooperative grid, and SN6/SN12 routing
        # Explicit DPA_TRAIN_PERSISTENT / DPA_TRAIN_PERSISTENT_CTAS / DPA_TRAIN_FUSE_F3 / DPA_TRAIN_K11_SPLIT / DPA_TRAIN_FIT_SN always override defaults.
        max_nat_trn = max((int(s.nat) for s in dataset.train_systems), default=0)
        tot_edges = sum(int(s.row_ptr[:, -1].sum().item()) for s in dataset.train_systems)
        tot_atoms = max(1, sum(int(s.nf) * int(s.nat) for s in dataset.train_systems))
        mean_deg = float(tot_edges) / float(tot_atoms)
        max_deg = max(
            (int((s.row_ptr[:, 1:] - s.row_ptr[:, :-1]).max().item()) if s.row_ptr.numel() > 1 else 0)
            for s in dataset.train_systems
        ) if dataset.train_systems else 0

        def _parse_bool_env(name: str, raw: str) -> bool:
            if raw in ("1", "true", "yes", "on"):
                return True
            if raw in ("0", "false", "no", "off"):
                return False
            raise ValueError(f"Invalid {name}={raw!r}; expected one of 0/1/true/false/yes/no/on/off")

        def _auto_fit_sn() -> int:
            return 12

        diag_buf = ctypes.create_string_buffer(256)
        with torch.musa.device(self.device):
            raw_pmax = int(self._lib.dpa4c_train_persistent_max_ctas())
            self._lib.dpa4c_train_persistent_diag(diag_buf, len(diag_buf))
        if raw_pmax < 0:
            err = self._lib.dpa4c_train_last_error().decode("utf-8", errors="replace")
            raise RuntimeError(f"dpa4c_train_persistent_max_ctas failed (rc={raw_pmax}): {err}")
        self.persist_max_ctas = raw_pmax
        self.persist_diag = diag_buf.value.decode("utf-8", errors="replace")

        diag_kv: Dict[str, int] = {}
        for tok in self.persist_diag.split():
            if "=" in tok:
                k_d, v_d = tok.split("=", 1)
                v_num = v_d.split("(", 1)[0]
                if v_num.lstrip("-").isdigit():
                    diag_kv[k_d] = int(v_num)
        self.persist_mp_count = diag_kv.get("mp", 128)
        self.persist_launch_mode = diag_kv.get("mode", 0)

        fuse_env = (os.environ.get("DPA_TRAIN_FUSE_F3") or "").strip().lower()
        split_env = (os.environ.get("DPA_TRAIN_K11_SPLIT") or "").strip()
        explicit_fuse_f3: Optional[bool] = _parse_bool_env("DPA_TRAIN_FUSE_F3", fuse_env) if fuse_env else None

        pers_env = (os.environ.get("DPA_TRAIN_PERSISTENT") or "0").strip().lower()
        if pers_env not in ("", "auto"):
            want_p = _parse_bool_env("DPA_TRAIN_PERSISTENT", pers_env)
            if want_p:
                raise RuntimeError(
                    "DPA_TRAIN_PERSISTENT=1 retired in ABI 2611 after silicon occupancy verification; "
                    "use Phase-2 :v5 high-occupancy zero-barrier suite (DPA_TRAIN_V5=1)"
                )
        self.use_persistent = False
        self.persist_grid_ctas = 0

        def _auto_split() -> int:
            # Legacy :v4 standalone 128T 16-edge F3b + 192T F3_full exact fastest routing:
            if max_nat_trn <= 32 and mean_deg >= 24.0:
                return 4
            if max_nat_trn <= 160 and mean_deg > 28.0:
                return 2
            return 1

        if split_env:
            if split_env not in ("1", "2", "4"):
                raise ValueError(f"Invalid DPA_TRAIN_K11_SPLIT={split_env!r}; expected '1', '2', or '4'")
            self.k11_split = int(split_env)
            if explicit_fuse_f3 is not None:
                self.fuse_f3 = explicit_fuse_f3
                if self.fuse_f3 and self.k11_split != 1:
                    raise ValueError(
                        f"Incompatible DPA_TRAIN_FUSE_F3={fuse_env!r} with DPA_TRAIN_K11_SPLIT={self.k11_split}"
                    )
            else:
                self.fuse_f3 = False
        elif explicit_fuse_f3 is not None:
            self.fuse_f3 = explicit_fuse_f3
            self.k11_split = 1 if self.fuse_f3 else _auto_split()
        else:
            self.k11_split = _auto_split()
            self.fuse_f3 = self.k11_split == 1

        sn_env = (os.environ.get("DPA_TRAIN_FIT_SN") or "").strip()
        if sn_env:
            if sn_env not in ("6", "12"):
                raise ValueError(f"Invalid DPA_TRAIN_FIT_SN={sn_env!r}; expected '6' or '12'")
            self.fit_sn = int(sn_env)
        else:
            self.fit_sn = _auto_fit_sn()

        # Phase-2 (:v5.4, ABI 2614) high-occupancy zero-barrier + provisional dual-bank + FittingNet race routing
        if dataset.merged_trn_pool is not None:
            max_b_trn = int(dataset.merged_trn_pool.batch_size)
            max_slot_n = int(dataset.merged_trn_pool.batch_size) * int(dataset.merged_trn_pool.n_pad)
        else:
            max_b_trn = max((int(s.batch_size) for s in dataset.train_systems), default=1)
            max_slot_n = max((int(s.batch_size) * int(s.nat) for s in dataset.train_systems), default=0)
        self.v5_max_grp_cnt = 0

        v5_env = (os.environ.get("DPA_TRAIN_V5") or "auto").strip().lower()
        if v5_env in ("", "auto"):
            self.use_v5 = (self.t_act <= 4) and (max_b_trn <= DPA4C_V5_MAX_BATCH)
        else:
            want_v5 = _parse_bool_env("DPA_TRAIN_V5", v5_env)
            if want_v5 and self.t_act > 4:
                raise RuntimeError(f"DPA_TRAIN_V5=1 requires t_act <= 4, got {self.t_act}")
            if want_v5 and max_b_trn > DPA4C_V5_MAX_BATCH:
                raise RuntimeError(
                    f"DPA_TRAIN_V5=1 requires batch_size <= {DPA4C_V5_MAX_BATCH}, got max_b={max_b_trn}"
                )
            self.use_v5 = want_v5

        self.v5_inline_rad = False  # Track 2 retired in ABI 2613

        blk_raw_env = (os.environ.get("DPA_TRAIN_V5_BLK") or "").strip().lower()
        blk_env = blk_raw_env or "auto"
        if not self.use_v5:
            self.v5_blk_mode = "384"
        elif blk_env in ("", "auto"):
            self.v5_blk_mode = "384"
        elif blk_env in ("192", "384", "768"):
            self.v5_blk_mode = blk_env
        else:
            raise ValueError(f"Invalid DPA_TRAIN_V5_BLK={blk_env!r}; expected 'auto', '192', '384', or '768'")
        self.v5_a08_768 = self.use_v5 and (self.v5_blk_mode == "768")

        # ABI 2615 P0a: Lock AUTO FittingNet mode strictly to proven fastest `pipe` (384T)!
        # Silicon race proved `pipe` crushes `w1` (+36 us on A08, +50 us on A01) & `b2/b4` (retired; fail-closed).
        fit_v5_env = (os.environ.get("DPA_TRAIN_V5_FIT_MODE") or "").strip().lower()
        if not self.use_v5:
            self.v5_fit_mode = "pipe"
        elif fit_v5_env in ("", "auto", "pipe"):
            self.v5_fit_mode = "pipe"
        elif fit_v5_env == "w1":
            if blk_raw_env in ("192", "768"):
                raise ValueError(
                    f"Incompatible DPA_TRAIN_V5_FIT_MODE={fit_v5_env!r} with DPA_TRAIN_V5_BLK={blk_raw_env!r} (requires 384)"
                )
            self.v5_fit_mode = "w1"
        elif fit_v5_env in ("b2", "b4"):
            raise ValueError(
                f"DPA_TRAIN_V5_FIT_MODE={fit_v5_env!r} retired in ABI 2615 (superseded by PIPE-384); use 'auto' or 'pipe'"
            )
        else:
            raise ValueError(
                f"Invalid DPA_TRAIN_V5_FIT_MODE={fit_v5_env!r}; expected 'auto', 'pipe', or 'w1'"
            )

        # F3b4_mix_atom block routing (`auto`, `128`, `256`):
        #   - Auto: N<=32 (A08) -> 128T TILE=16 occ=8 (S=4 fills 56 MPs); N>32 (A01/G06) -> 256T TILE=32 (2x faster Fit/RO, S=1!)
        f3b4_blk_env = (os.environ.get("DPA_TRAIN_V5_F3B4_BLK") or "auto").strip().lower()
        if not self.use_v5:
            self.v5_f3b4_blk = 256
        elif f3b4_blk_env in ("", "auto"):
            self.v5_f3b4_blk = 128 if max_nat_trn <= 32 else 256
        elif f3b4_blk_env in ("128", "256"):
            self.v5_f3b4_blk = int(f3b4_blk_env)
        else:
            raise ValueError(f"Invalid DPA_TRAIN_V5_F3B4_BLK={f3b4_blk_env!r}; expected 'auto', '128', or '256'")

        def _auto_v5_atom_split() -> int:
            if f3b4_blk_env in ("", "auto"):
                return 4 if max_nat_trn <= 32 else 1
            if self.v5_f3b4_blk == 128:
                return 4 if max_nat_trn <= 32 else (2 if mean_deg > 40.0 else 1)
            return 1 if max_nat_trn > 32 else (2 if max_deg > 32 else 1)

        asplit_env = (os.environ.get("DPA_TRAIN_V5_ATOM_SPLIT") or "auto").strip().lower()
        if not self.use_v5:
            self.v5_atom_split = 1
        elif asplit_env in ("", "auto"):
            self.v5_atom_split = _auto_v5_atom_split()
        elif asplit_env in ("1", "2", "4"):
            self.v5_atom_split = int(asplit_env)
        else:
            raise ValueError(f"Invalid DPA_TRAIN_V5_ATOM_SPLIT={asplit_env!r}; expected 'auto', '1', '2', or '4'")

        mix_env = (os.environ.get("DPA_TRAIN_V5_MIX_F3B4") or "auto").strip().lower()
        if not self.use_v5:
            self.v5_mix_f3b4 = False
        elif mix_env in ("", "auto"):
            self.v5_mix_f3b4 = True
        else:
            want_mix = _parse_bool_env("DPA_TRAIN_V5_MIX_F3B4", mix_env)
            if not want_mix:
                raise RuntimeError(
                    "DPA_TRAIN_V5_MIX_F3B4=0 retired in ABI 2612 after silicon proof (-10 to -27 us win for MIX=1)"
                )
            self.v5_mix_f3b4 = True

        # Opt-in experimental Small-N (N <= 16) 2-launch fusion (default OFF; never selected in production auto)
        sf_env = (os.environ.get("DPA_TRAIN_V5_SMALL_FUSE") or "0").strip().lower()
        want_small_fuse = _parse_bool_env("DPA_TRAIN_V5_SMALL_FUSE", sf_env) if sf_env else False
        if want_small_fuse:
            if not self.use_v5:
                raise RuntimeError("DPA_TRAIN_V5_SMALL_FUSE=1 requires DPA_TRAIN_V5 enabled (t_act<=4, B<=8)")
            if max_slot_n <= 0 or max_slot_n > DPA4C_V5_SMALL_MAX_N:
                raise RuntimeError(
                    f"DPA_TRAIN_V5_SMALL_FUSE=1 requires max slot N <= {DPA4C_V5_SMALL_MAX_N}, got N={max_slot_n}"
                )
            if fit_v5_env not in ("", "auto"):
                raise ValueError(
                    f"DPA_TRAIN_V5_FIT_MODE={fit_v5_env!r} cannot be combined with DPA_TRAIN_V5_SMALL_FUSE=1"
                )
            if f3b4_blk_env not in ("", "auto", "256"):
                raise ValueError(
                    f"DPA_TRAIN_V5_F3B4_BLK={f3b4_blk_env!r} cannot be combined with DPA_TRAIN_V5_SMALL_FUSE=1"
                )
            self.v5_small_fuse = True
            self.v5_fit_mode = "w1"
            self.v5_f3b4_blk = 256
            self.v5_atom_split = 1
        else:
            self.v5_small_fuse = False

        # F4+F5 collapse mode (ABI 2615):
        #   - 'auto'/'pb'/'pb_mono' (primary default when max_norm == 0): 5-launch monolithic 46/47x768T F45_pb (247.7x!)
        #   - 'pb_split' (opt-in A/B): 6-launch disjoint CTA-45 split F45_pb_split + PF_CACHE_DST
        #   - 'seq' (automatic fallback when max_norm > 0): 6-launch zero-barrier F4_rad_pf_atom + F5
        #   - 'bar' (opt-in experimental; default OFF): 5-launch guarded release-acquire F45_bar
        f45_env = (os.environ.get("DPA_TRAIN_V5_F45") or "auto").strip().lower()
        self.v5_pb_split = False
        if not self.use_v5:
            self.v5_f45_mode = "v4"
        elif self.v5_small_fuse:
            if f45_env not in ("", "auto"):
                raise ValueError(
                    f"DPA_TRAIN_V5_F45={f45_env!r} cannot be combined with DPA_TRAIN_V5_SMALL_FUSE=1"
                )
            self.v5_f45_mode = "small"
        elif f45_env in ("", "auto"):
            if float(optimizer.gradient_max_norm) == 0.0:
                self.v5_f45_mode = "pb"
                self.v5_pb_split = False
            else:
                self.v5_f45_mode = "seq"
        elif f45_env in ("pb", "pb_split", "pb_mono", "seq", "bar"):
            if f45_env in ("pb", "pb_split", "pb_mono") and float(optimizer.gradient_max_norm) > 0.0:
                raise RuntimeError(
                    f"DPA_TRAIN_V5_F45={f45_env} requires gradient_max_norm == 0.0 (got {optimizer.gradient_max_norm}); "
                    "use DPA_TRAIN_V5_F45=seq or auto"
                )
            if f45_env == "pb_split":
                self.v5_f45_mode = "pb"
                self.v5_pb_split = True
            elif f45_env in ("pb", "pb_mono"):
                self.v5_f45_mode = "pb"
                self.v5_pb_split = False
            else:
                self.v5_f45_mode = f45_env
        else:
            raise ValueError(
                f"Invalid DPA_TRAIN_V5_F45={f45_env!r}; expected 'auto', 'pb', 'pb_split', 'pb_mono', 'seq', or 'bar'"
            )

        self.v5_rad_ctas = 0

        skip_te_env = (os.environ.get("DPA_TRAIN_V5_SKIP_INACT_TE") or "auto").strip().lower()
        self._v5_skip_inact_te_allowed = (
            self.use_v5 and (True if skip_te_env in ("", "auto") else _parse_bool_env("DPA_TRAIN_V5_SKIP_INACT_TE", skip_te_env))
        )
        self.v5_skip_inact_te = False  # finalized below after inspecting inactive flat_m/v/g

        # Compatibility metadata attributes queried by trainer.py banner/reports
        self.backend_name = "native"
        self.lean_fitting = True
        if self.use_v5:
            if self.v5_small_fuse:
                self.fit_mode = "native_v55_small2"
            else:
                fit_tag = self.v5_fit_mode if self.v5_fit_mode != "pipe" else f"pipe{self.v5_blk_mode}"
                f45_tag = "pbs" if (self.v5_f45_mode == "pb" and self.v5_pb_split) else ("pbm" if self.v5_f45_mode == "pb" else self.v5_f45_mode)
                self.fit_mode = f"native_v55_{f45_tag}_{fit_tag}_f3b{self.v5_f3b4_blk}_s{self.v5_atom_split}"
        elif self.fuse_f3:
            self.fit_mode = f"native_v4_f5_sn{self.fit_sn}"
        else:
            self.fit_mode = f"native_v4_f6_s{self.k11_split}_sn{self.fit_sn}"
        self.edge_bwd_mode = "native_v5_edge_sc" if self.use_v5 else "native_radial_jet"
        self.use_edge_cache = True
        self.use_par_k1 = True
        self.use_par_k13 = True
        self.bf16_fit = False
        self.fused_pass = False
        self._use_f67 = False
        self._use_f1314 = False
        self.edge_bn_override = 16

        # Precompute schedules matching optimizer.max_step + 1
        dev = self.device
        self.max_step = int(optimizer.max_step)
        n_sched = self.max_step + 1

        pe_list = [float(x) for x in pref_e_sched] or [0.02]
        pf_list = [float(x) for x in pref_f_sched] or [1000.0]
        while len(pe_list) < n_sched:
            pe_list.append(pe_list[-1])
        while len(pf_list) < n_sched:
            pf_list.append(pf_list[-1])
        self.pref_e_sched_gpu = torch.tensor(pe_list[:n_sched], dtype=torch.float32, device=dev).contiguous()
        self.pref_f_sched_gpu = torch.tensor(pf_list[:n_sched], dtype=torch.float32, device=dev).contiguous()

        # Verify exact parameter sizes for F5 parameter-family ownership (fail-closed on mismatch!)
        expected_fixed_sizes = {
            "freqs": 16,
            "rad_w0": 768,
            "rad_w1": 192,
            "pf_w0": 1536,
            "pf_w1": 768,
            "wa1": 16,
            "wa2": 16,
            "wp2": 8,
            "fit_w0": 6720,
            "fit_b0": 96,
            "fit_w1": 9216,
            "fit_b1": 96,
            "fit_w2": 9216,
            "fit_b2": 96,
            "fit_w3": 96,
            "fit_b3": 1,
        }
        name_to_off = {n: lo for n, (lo, _) in zip(optimizer.names, optimizer.offsets)}
        name_to_len = {n: (hi - lo) for n, (lo, hi) in zip(optimizer.names, optimizer.offsets)}
        for pname, exp_sz in expected_fixed_sizes.items():
            got_sz = name_to_len.get(pname, -1)
            if got_sz != exp_sz:
                raise RuntimeError(f"Native v3 parameter size mismatch for {pname}: got {got_sz}, expected {exp_sz}")
        n_type_emb_elems = int(name_to_len["type_emb"])
        if n_type_emb_elems <= 0 or (n_type_emb_elems % 8) != 0:
            raise RuntimeError(f"Invalid type_emb element count: {n_type_emb_elems}")
        if sum(expected_fixed_sizes.values()) + n_type_emb_elems != int(optimizer.n_params):
            raise RuntimeError(
                f"Native v3 total parameter mismatch: {sum(expected_fixed_sizes.values()) + n_type_emb_elems} "
                f"!= {optimizer.n_params}"
            )
        # Verify active type_ids are strictly unique & in-bounds (guarantees disjoint F5 bid 36 vs 37 ownership)
        t_ids_list = [int(x) for x in state.type_ids_gpu.detach().cpu().tolist()]
        n_global_types = n_type_emb_elems // 8
        if len(t_ids_list) != self.t_act or len(set(t_ids_list)) != self.t_act:
            raise RuntimeError(f"Native v3 requires unique active type_ids of length {self.t_act}, got {t_ids_list}")
        if any(ga < 0 or ga >= n_global_types for ga in t_ids_list):
            raise RuntimeError(f"Native v3 active type_ids out of range [0, {n_global_types}): {t_ids_list}")

        # Precompute exact inactive type_emb flat indices for provably-zero F5 CTA-37 skip guard
        te_off = int(name_to_off["type_emb"])
        act_set = set(t_ids_list)
        inact_offs: List[int] = []
        for gt in range(n_global_types):
            if gt not in act_set:
                base_o = te_off + gt * 8
                inact_offs.extend(range(base_o, base_o + 8))
        self._inact_te_indices = torch.tensor(inact_offs, dtype=torch.long, device=dev)
        self.v5_skip_inact_te = self._compute_v5_skip_inact_te()

        cfg_bytes = pack_train_config_bytes(
            name_to_off,
            n_params=optimizer.n_params,
            n_type_emb_elems=n_type_emb_elems,
            max_step=self.max_step,
            decoupled_wd=optimizer.decoupled_weight_decay,
            beta1=optimizer.beta1,
            beta2=optimizer.beta2,
            eps=optimizer.eps,
            weight_decay=optimizer.weight_decay,
            max_norm=optimizer.gradient_max_norm,
        )
        self.config_gpu = torch.from_numpy(np.frombuffer(cfg_bytes, dtype=np.uint8).copy()).to(device=dev).contiguous()

        # Shared per-run small scratch buffers (reused across slots & eval)
        self.type_ids_i32 = state.type_ids_gpu.to(device=dev, dtype=torch.int32).contiguous()
        self.step_snapshot = torch.zeros((32,), dtype=torch.uint8, device=dev).contiguous()
        self.t_act_emb = torch.empty((self.t_act, 8), dtype=torch.float32, device=dev).contiguous()
        self.pf_cache = torch.empty((self.t_act * self.t_act, 192), dtype=torch.float32, device=dev).contiguous()
        self.fit_wt = torch.empty((FIT_WT_TOTAL,), dtype=torch.float32, device=dev).contiguous()
        self.center_grad = torch.empty((self.t_act, 8), dtype=torch.float64, device=dev).contiguous()
        self.pf_adj = torch.empty((self.t_act * self.t_act, 136), dtype=torch.float32, device=dev).contiguous()
        self.grad_stats = torch.zeros((DPA4C_TRAIN_MAX_STATS, 2), dtype=torch.int64, device=dev).contiguous()
        self.grid_barrier = torch.zeros((16,), dtype=torch.int32, device=dev).contiguous()
        self.eval_out_gpu = torch.zeros((DPA4C_TRAIN_EVAL_OUT_ELEMS,), dtype=torch.float64, device=dev).contiguous()
        self._dummy_f32 = torch.zeros((4,), dtype=torch.float32, device=dev).contiguous()
        self._dummy_i32 = torch.zeros((4,), dtype=torch.int32, device=dev).contiguous()
        self._dummy_f64 = torch.zeros((4,), dtype=torch.float64, device=dev).contiguous()

        # Bank-1 provisional dual-bank buffers (~898 KiB total in L2, zero-barrier F45_pb)
        if self.use_v5 and self.v5_f45_mode == "pb":
            self.pb_flat_p = self.optimizer.flat_p.detach().clone().contiguous()
            self.pb_flat_m = self.optimizer.flat_m.detach().clone().contiguous()
            self.pb_flat_v = self.optimizer.flat_v.detach().clone().contiguous()
            self.pb_t_act_emb = torch.empty_like(self.t_act_emb).contiguous()
            self.pb_pf_cache = torch.empty_like(self.pf_cache).contiguous()
            self.pb_fit_wt = torch.empty_like(self.fit_wt).contiguous()
            self.pb_state = torch.zeros((4,), dtype=torch.int32, device=dev).contiguous()
        else:
            self.pb_flat_p = self._dummy_f32
            self.pb_flat_m = self._dummy_f32
            self.pb_flat_v = self._dummy_f32
            self.pb_t_act_emb = self._dummy_f32
            self.pb_pf_cache = self._dummy_f32
            self.pb_fit_wt = self._dummy_f32
            self.pb_state = self._dummy_i32

        # Allocate per-slot workspaces + GPU descriptor tables
        self.slots: List[_NativeSlot] = []
        self.use_merged = dataset.merged_trn_pool is not None
        if self.use_merged:
            pool = dataset.merged_trn_pool
            assert pool is not None
            B = int(pool.batch_size)
            f_sched_np = np.zeros((n_sched, B), dtype=np.int32)
            for s_i in range(min(len(trn_sys_ids), n_sched)):
                sid = int(trn_sys_ids[s_i])
                off = int(pool.sys_frame_offsets[sid])
                f_sched_np[s_i] = trn_frame_ids_list[s_i].astype(np.int32) + off
            if len(trn_sys_ids) > 0 and len(trn_sys_ids) < n_sched:
                f_sched_np[len(trn_sys_ids) :] = f_sched_np[len(trn_sys_ids) - 1]
            self.slots.append(
                self._make_slot(0, True, pool, B, pool.n_pad, pool.e_max, f_sched_np)
            )
        else:
            for sid, sys_obj in enumerate(dataset.train_systems):
                B = int(sys_obj.batch_size)
                f_sched_np = np.zeros((n_sched, B), dtype=np.int32)
                last_valid = np.zeros((B,), dtype=np.int32)
                for s_i in range(min(len(trn_sys_ids), n_sched)):
                    if int(trn_sys_ids[s_i]) == sid:
                        last_valid = trn_frame_ids_list[s_i].astype(np.int32)
                        f_sched_np[s_i] = last_valid
                    else:
                        f_sched_np[s_i] = last_valid
                if len(trn_sys_ids) > 0 and len(trn_sys_ids) < n_sched:
                    f_sched_np[len(trn_sys_ids) :] = last_valid
                self.slots.append(
                    self._make_slot(sid, False, sys_obj, B, sys_obj.nat, sys_obj.e_max, f_sched_np)
                )

        # Multi-step execution is valid whenever there is 1 training slot and either persistent cooperative launch or MUSAGraph is enabled
        raw_req_k = max(1, int(multi_step))
        req_k = raw_req_k
        if len(trn_sys_ids) > 0:
            req_k = min(req_k, len(trn_sys_ids))
        self.multi_step_k = (
            req_k
            if ((self.use_persistent or use_musa_graph) and len(self.slots) == 1 and req_k > 1)
            else 1
        )
        self._requested_musa_graph = bool(use_musa_graph)
        self._requested_multi_step_k = int(raw_req_k)
        self._effective_requested_k = int(self.multi_step_k)
        self.graph_captured = False
        self.graph_capture_error: Optional[str] = None
        self.multi_capture_error: Optional[str] = None

        # Populate initial K4-packed FittingNet weights, PF_CACHE, and T_ACT_EMB once before step 0
        self._caches_valid: bool = False
        self._pb_mirror_valid: bool = False
        self._eval_cache: Dict[Tuple[int, int], _EvalScratch] = {}
        self._eval_cache_bytes: int = 0
        self._init_caches(self.slots[0])
        _sync_device(dev)

        # Keep the v5 slots and K00 caches for display, validation and fallback.
        self._adapter: Optional[V6TrainAdapter] = None
        if require_v7:
            if not use_v7:
                raise RuntimeError("require_v7=True conflicts with use_v7=False")
            if not is_v7_eligible(dataset, optimizer, enable_ema):
                raise RuntimeError("DPA_TRAIN_ENGINE=v7 requested but workload/optimizer is ineligible for native v7")
            if not is_v7_native_available(dev):
                raise RuntimeError("DPA_TRAIN_ENGINE=v7 requested but audited native v7 artifacts are unavailable")
            with torch.musa.device(dev):
                self._adapter = V7TrainAdapter(
                    dataset, state, optimizer, trn_sys_ids, trn_frame_ids_list,
                    pref_e_sched, pref_f_sched, use_musa_graph, self.multi_step_k,
                )
            self.v5_f45_mode = "v7_6launch"
            self.graph_captured = self._adapter.graph_1step is not None
            self.multi_step_k = self._adapter.multi_step_k
        else:
            candidates = (
                (use_v7, is_v7_eligible, is_v7_native_available, V7TrainAdapter, "v7_6launch"),
                (use_v6, is_v6_eligible, is_v6_native_available, V6TrainAdapter, "v6_6launch"),
            )
            for enabled, eligible, available, adapter, mode in candidates:
                if not enabled or not eligible(dataset, optimizer, enable_ema) or not available(dev):
                    continue
                try:
                    with torch.musa.device(dev):
                        self._adapter = adapter(
                            dataset, state, optimizer, trn_sys_ids, trn_frame_ids_list,
                            pref_e_sched, pref_f_sched, use_musa_graph, self.multi_step_k,
                        )
                except (OSError, RuntimeError, ValueError, OverflowError, AttributeError) as exc:
                    print(f"[train_engine] {mode} initialization failed ({exc}), trying fallback",
                          file=sys.stderr, flush=True)
                    continue
                self.v5_f45_mode = mode
                self.graph_captured = self._adapter.graph_1step is not None
                self.multi_step_k = self._adapter.multi_step_k
                break

        if self.v5_f45_mode == "v7_6launch" and self._adapter.five_node:
            self.v5_f45_mode = "v7_5launch"

        if self._adapter is None and use_musa_graph and not self.use_persistent:
            self._capture_all_graphs()

        self.single_sync_display = self._prepare_single_sync_display(dataset)

    def _prepare_single_sync_display(self, dataset) -> bool:
        if (os.environ.get("DPA_TRAIN_SINGLE_SYNC_DISPLAY", "1") != "1"
                or not isinstance(self._adapter, V7TrainAdapter) or not self._adapter.can_canonicalize):
            return False
        systems = (*dataset.train_systems, *dataset.val_systems)
        if not systems or len(systems) > 48 or any(s.batch_size != 1 for s in systems):
            return False
        # Upload blocking descriptors before replay, without sampling validation data.
        for system in systems:
            self._get_eval_scratch(system, 1)
        return all((id(s), 1) in self._eval_cache for s in systems)

    def _compute_v5_skip_inact_te(self) -> bool:
        """Return True iff skipping inactive type_emb in F5 (37 vs 38 CTAs) is provably bit-identical."""
        if not self._v5_skip_inact_te_allowed:
            return False
        if self._inact_te_indices.numel() == 0:
            return True
        if float(self.optimizer.weight_decay) != 0.0:
            return False
        idx = self._inact_te_indices
        return (
            bool((self.optimizer.flat_m[idx] == 0.0).all().item())
            and bool((self.optimizer.flat_v[idx] == 0.0).all().item())
            and bool((self.optimizer.flat_g[idx] == 0.0).all().item())
        )

    def _base_desc_map(self) -> Dict[int, torch.Tensor]:
        return {
            TD_FLAT_P: self.optimizer.flat_p,
            TD_FLAT_G: self.optimizer.flat_g,
            TD_FLAT_M: self.optimizer.flat_m,
            TD_FLAT_V: self.optimizer.flat_v,
            TD_STEP_IDX: self.optimizer.step_idx_gpu,
            TD_NONFINITE: self.optimizer.nonfinite_flag_gpu,
            TD_PREF_E_SCHED: self.pref_e_sched_gpu,
            TD_PREF_F_SCHED: self.pref_f_sched_gpu,
            TD_LR_SCHED: self.optimizer.lr_sched_gpu,
            TD_STEP_SIZE_SCHED: self.optimizer.step_size_sched_gpu,
            TD_INV_SQRT_BC2_SCHED: self.optimizer.inv_sqrt_bc2_sched_gpu,
            TD_STEP_SNAPSHOT: self.step_snapshot,
            TD_CONFIG: self.config_gpu,
            TD_TYPE_IDS: self.type_ids_i32,
            TD_MEAN: self.state.mean,
            TD_INV_STD: self.state.inv_std,
            TD_OUT_BIAS: self.state.out_bias_act,
            TD_T_ACT_EMB: self.t_act_emb,
            TD_PF_CACHE: self.pf_cache,
            TD_FIT_WT: self.fit_wt,
            TD_CENTER_GRAD: self.center_grad,
            TD_PF_ADJ: self.pf_adj,
            TD_GRAD_STATS: self.grad_stats,
            TD_GRID_BARRIER: self.grid_barrier,
            TD_EVAL_OUT: self.eval_out_gpu,
            TD_PB_FLAT_P: self.pb_flat_p,
            TD_PB_FLAT_M: self.pb_flat_m,
            TD_PB_FLAT_V: self.pb_flat_v,
            TD_PB_T_ACT_EMB: self.pb_t_act_emb,
            TD_PB_PF_CACHE: self.pb_pf_cache,
            TD_PB_FIT_WT: self.pb_fit_wt,
            TD_PB_STATE: self.pb_state,
            TD_PB_RESERVED: self._dummy_i32,
        }

    def _make_slot(
        self,
        slot_id: int,
        is_merged: bool,
        source: Union[GPUStaticSystem, GPUMergedPaddedPool],
        B: int,
        nat: int,
        emax: int,
        frame_sched_np: np.ndarray,
    ) -> _NativeSlot:
        dev = self.device
        N = B * nat
        T = self.t_act

        frame_sched = torch.from_numpy(frame_sched_np).to(device=dev, dtype=torch.int32).contiguous()
        batch_fids = torch.zeros((B,), dtype=torch.int32, device=dev).contiguous()
        b_atype = torch.empty((N,), dtype=torch.int32, device=dev).contiguous()
        b_amask = torch.empty((N,), dtype=torch.float32, device=dev).contiguous()
        b_div0 = torch.empty((N,), dtype=torch.float32, device=dev).contiguous()
        b_divp = torch.empty((N,), dtype=torch.float32, device=dev).contiguous()
        m_buf = torch.zeros((N, 40), dtype=torch.float32, device=dev).contiguous()
        desc = torch.empty((N, 72), dtype=torch.float32, device=dev).contiguous()
        atom_e = torch.empty((N,), dtype=torch.float64, device=dev).contiguous()
        g_desc = torch.empty((N, 72), dtype=torch.float32, device=dev).contiguous()
        g_red = torch.zeros((N, 48), dtype=torch.float32, device=dev).contiguous()
        f_pred = torch.empty((N, 4), dtype=torch.float32, device=dev).contiguous()
        gE = torch.empty((B,), dtype=torch.float32, device=dev).contiguous()
        gF = torch.empty((N, 4), dtype=torch.float32, device=dev).contiguous()
        dot_m = torch.empty((N, 40), dtype=torch.float32, device=dev).contiguous()
        dot_desc = torch.empty((N, 72), dtype=torch.float32, device=dev).contiguous()
        tg_desc = torch.empty((N, 72), dtype=torch.float32, device=dev).contiguous()
        tg_red = torch.empty((N, 40), dtype=torch.float32, device=dev).contiguous()
        fit_planes = torch.empty((FP_COUNT * N * 96,), dtype=torch.float32, device=dev).contiguous()
        active_max_split = max(self.k11_split, self.v5_atom_split if self.use_v5 else 1)
        n_rad_rows = N * active_max_split
        # PARTIAL_RAD row stride = 992 f32 (16B-aligned): [0..31] = 16 FP64 freqs, [32..991] = 768+192 f32 w0/w1
        partial_rad = torch.empty((n_rad_rows, 992), dtype=torch.float32, device=dev).contiguous()
        partial_ro = torch.empty((N, 48), dtype=torch.float32, device=dev).contiguous()
        # PARTIAL_PF stored in full FP64 across split boundaries (zero split-boundary rounding loss)
        partial_pf = torch.empty((n_rad_rows, T, 16), dtype=torch.float64, device=dev).contiguous()
        edge_jet = torch.empty((B * emax, 8, 2), dtype=torch.float32, device=dev).contiguous()
        sc_cache = (
            torch.empty((B * emax, 16, 2), dtype=torch.float32, device=dev).contiguous()
            if self.use_v5
            else self._dummy_f32
        )
        v5_partial_pf = self._dummy_f64

        if is_merged:
            assert isinstance(source, GPUMergedPaddedPool)
            if (
                source.nat_true.numel() == 0
                or (not bool(torch.isfinite(source.nat_true).all().item()))
                or float(source.nat_true.min().item()) <= 0.0
            ):
                raise ValueError("Merged padded pool contains a frame with non-finite or zero real atoms (nat_true <= 0)")
            atype_src = source.atype_act
            amask_src = source.atom_mask
            nat_true_src = source.nat_true
            force_lbl = source.force
        else:
            assert isinstance(source, GPUStaticSystem)
            atype_src = source.atype_act
            amask_src = self._dummy_f32
            nat_true_src = self._dummy_f32
            force_lbl = source.force64

        u_invr = source.u_invr
        exp_u_shape = (int(source.u.shape[0]), int(source.u.shape[1]), 4)
        if (
            u_invr is None
            or u_invr.dtype != torch.float32
            or u_invr.device != dev
            or tuple(u_invr.shape) != exp_u_shape
            or (not u_invr.is_contiguous())
            or ((u_invr.data_ptr() & 15) != 0)
        ):
            u_invr = torch.cat((source.u, source.inv_r.unsqueeze(-1)), dim=-1).to(device=dev, dtype=torch.float32).contiguous()
            source.u_invr = u_invr

        dmap = self._base_desc_map()
        dmap.update(
            {
                TD_FRAME_SCHED: frame_sched,
                TD_ATYPE_SRC: atype_src,
                TD_ATOM_MASK_SRC: amask_src,
                TD_NAT_TRUE_SRC: nat_true_src,
                TD_ROW_PTR: source.row_ptr,
                TD_SRC: source.src,
                TD_PID: source.pid,
                TD_R: source.r,
                TD_INV_R: source.inv_r,
                TD_U: source.u,
                TD_ENV: source.env,
                TD_DENV: source.denv_dr,
                TD_DIV0_SRC: source.div0,
                TD_DIVP_SRC: source.divp,
                TD_ENERGY_LBL: source.energy,
                TD_FORCE_LBL: force_lbl,
                TD_BATCH_FIDS: batch_fids,
                TD_B_ATYPE: b_atype,
                TD_B_AMASK: b_amask,
                TD_B_DIV0: b_div0,
                TD_B_DIVP: b_divp,
                TD_M_BUF: m_buf,
                TD_DESC: desc,
                TD_ATOM_E: atom_e,
                TD_G_DESC: g_desc,
                TD_G_RED: g_red,
                TD_F_PRED: f_pred,
                TD_GE: gE,
                TD_GF: gF,
                TD_DOT_M: dot_m,
                TD_DOT_DESC: dot_desc,
                TD_TG_DESC: tg_desc,
                TD_TG_RED: tg_red,
                TD_FIT_PLANES: fit_planes,
                TD_PARTIAL_RAD: partial_rad,
                TD_PARTIAL_RO: partial_ro,
                TD_PARTIAL_PF: partial_pf,
                TD_EDGE_JET: edge_jet,
                TD_U_INVR: u_invr,
                TD_V5_HE_GEOM: source.v5_pool.he_geom if source.v5_pool is not None else self._dummy_i32,
                TD_V5_INC_CSR: source.v5_pool.inc_csr if source.v5_pool is not None else self._dummy_i32,
                TD_V5_GRP_R: source.v5_pool.grp_r if source.v5_pool is not None else self._dummy_f32,
                TD_V5_GRP_HE_PTR: source.v5_pool.grp_he_ptr if source.v5_pool is not None else self._dummy_i32,
                TD_V5_FRAME_META: source.v5_pool.frame_meta if source.v5_pool is not None else self._dummy_i32,
                TD_V5_GRP_JET: edge_jet,
                TD_V5_SC_CACHE: sc_cache,
                TD_V5_PARTIAL_PF: v5_partial_pf,
            }
        )
        desc_gpu = _build_desc_tensor(dmap, dev)
        keepalive = list(dmap.values())
        return _NativeSlot(
            slot_id=slot_id,
            is_merged=is_merged,
            source=source,
            B=B,
            nat=nat,
            N=N,
            emax=emax,
            frame_sched=frame_sched,
            batch_fids=batch_fids,
            b_atype=b_atype,
            b_amask=b_amask,
            b_div0=b_div0,
            b_divp=b_divp,
            m_buf=m_buf,
            desc=desc,
            atom_e=atom_e,
            g_desc=g_desc,
            g_red=g_red,
            f_pred=f_pred,
            gE=gE,
            gF=gF,
            dot_m=dot_m,
            dot_desc=dot_desc,
            tg_desc=tg_desc,
            tg_red=tg_red,
            fit_planes=fit_planes,
            partial_rad=partial_rad,
            partial_ro=partial_ro,
            partial_pf=partial_pf,
            edge_jet=edge_jet,
            sc_cache=sc_cache,
            v5_partial_pf=v5_partial_pf,
            desc_gpu=desc_gpu,
            keepalive=keepalive,
        )

    def _sync_pb_bank1_from_bank0(self) -> None:
        """Mirror Bank 0 -> Bank 1 and reset PB state/barrier so SKIP_INACT_TE and rollbacks are bit-exact."""
        self.grid_barrier.zero_()
        if self.use_v5 and self.v5_f45_mode == "pb":
            self.pb_flat_p.copy_(self.optimizer.flat_p)
            self.pb_flat_m.copy_(self.optimizer.flat_m)
            self.pb_flat_v.copy_(self.optimizer.flat_v)
            self.pb_t_act_emb.copy_(self.t_act_emb)
            self.pb_pf_cache.copy_(self.pf_cache)
            self.pb_fit_wt.copy_(self.fit_wt)
            self.pb_state.zero_()
        self._pb_mirror_valid = True

    def _init_caches(self, slot: Optional[_NativeSlot] = None, *, eval_only: bool = True) -> None:
        """Populate K4-packed FittingNet W/WT, PF_CACHE, and T_ACT_EMB from current `flat_p`."""
        s = self.slots[0] if slot is None else slot
        mode = TR_MODE_EVAL_ONLY if eval_only else 0
        stream_ptr = _current_stream_ptr(self.device)
        with torch.musa.device(self.device):
            rc = int(
                self._lib.dpa4c_train_init_cache(
                    ctypes.c_void_p(s.desc_gpu.data_ptr()),
                    int(s.B),
                    int(self.t_act),
                    int(mode),
                    ctypes.c_void_p(stream_ptr),
                )
            )
        if rc != 0:
            err = self._lib.dpa4c_train_last_error().decode("utf-8", errors="replace")
            raise RuntimeError(f"dpa4c_train_init_cache failed (rc={rc}): {err}")
        self._sync_pb_bank1_from_bank0()
        self._caches_valid = True

    def sync_to_optimizer(self) -> None:
        """Expose the last accepted native step to v5 evaluation and checkpoint export."""
        if self._adapter is not None and self._adapter.canonicalize_to_optimizer():
            self._caches_valid = False

    def invalidate_caches(self) -> None:
        """Mark derived GPU weight/PairFiLM caches & Bank-1 mirror stale, re-verify inactive TE skip, and drop eval caches."""
        self._caches_valid = False
        self._pb_mirror_valid = False
        self._eval_cache.clear()
        self._eval_cache_bytes = 0
        if self._adapter is not None:
            self._adapter.sync_from_optimizer()
            return
        if self.use_v5:
            new_skip = self._compute_v5_skip_inact_te()
            if new_skip != self.v5_skip_inact_te:
                self.v5_skip_inact_te = new_skip
                for slot in self.slots:
                    slot.graph_1step = None
                    slot.graph_multi = None
                self.graph_captured = False
                if self._requested_musa_graph:
                    self._capture_all_graphs()

    def _ensure_caches_valid(self) -> None:
        if not self._caches_valid:
            self._init_caches(self.slots[0])
        elif not self._pb_mirror_valid:
            self._sync_pb_bank1_from_bank0()

    def _build_step_mode(
        self,
        slot: _NativeSlot,
        *,
        load_sched: bool = True,
        run_adam: bool = True,
        save_fpred: bool = False,
        zero_grad: bool = True,
        inc_step: bool = True,
        force_v4: bool = False,
    ) -> int:
        mode = 0
        if slot.is_merged:
            mode |= TR_MODE_IS_MERGED
        if load_sched:
            mode |= TR_MODE_LOAD_SCHED
        if save_fpred:
            mode |= TR_MODE_SAVE_FPRED
        if run_adam:
            mode |= TR_MODE_RUN_ADAM
        if zero_grad:
            mode |= TR_MODE_ZERO_GRAD
        if inc_step:
            mode |= TR_MODE_INC_STEP
        if self.use_v5 and (not force_v4) and (slot.B <= DPA4C_V5_MAX_BATCH):
            mode |= TR_MODE_V5_ENABLE
            if self.v5_skip_inact_te:
                mode |= TR_MODE_V5_SKIP_INACT_TE
            if self.v5_small_fuse:
                mode |= TR_MODE_V5_SMALL_FUSE | (1 << TR_MODE_K11_SPLIT_SHIFT)
            else:
                if self.v5_fit_mode == "w1":
                    mode |= TR_V5_FIT_W1 << TR_MODE_V5_FIT_SHIFT
                elif self.v5_fit_mode == "b2":
                    mode |= TR_V5_FIT_B2 << TR_MODE_V5_FIT_SHIFT
                elif self.v5_fit_mode == "b4":
                    mode |= TR_V5_FIT_B4 << TR_MODE_V5_FIT_SHIFT
                else:
                    if self.v5_blk_mode == "768":
                        mode |= TR_MODE_V5_BLK_768
                    elif self.v5_blk_mode == "192":
                        mode |= TR_MODE_V5_BLK_192
                if self.v5_f3b4_blk == 128:
                    mode |= TR_MODE_V5_F3B4_128
                if self.v5_f45_mode == "pb":
                    mode |= TR_MODE_V5_PB_DUAL
                    if self.v5_pb_split:
                        mode |= TR_MODE_V5_PB_SPLIT
                elif self.v5_f45_mode == "bar":
                    mode |= TR_MODE_V5_F45_BAR
                mode |= (int(self.v5_atom_split) << TR_MODE_K11_SPLIT_SHIFT) & TR_MODE_K11_SPLIT_MASK
        else:
            if self.fuse_f3:
                mode |= TR_MODE_FUSE_F3
            if self.fit_sn == 6:
                mode |= TR_MODE_USE_SN6
            mode |= (int(self.k11_split) << TR_MODE_K11_SPLIT_SHIFT) & TR_MODE_K11_SPLIT_MASK
        return mode

    def _get_step_kernel_sequence(
        self,
        slot: _NativeSlot,
        mode: int,
    ) -> Tuple[List[Tuple[str, int, int, int]], Optional[Tuple[str, int, int, int]]]:
        """Return `(per_step_kernels, trailing_sync_kernel)` as `(name, kfn_id, grid_x, block_x)` tuples."""
        N = int(slot.N)
        B = int(slot.B)
        T = int(self.t_act)
        run_adam = (mode & TR_MODE_RUN_ADAM) != 0
        skip_te = (mode & TR_MODE_V5_SKIP_INACT_TE) != 0
        raw_split = (mode & TR_MODE_K11_SPLIT_MASK) >> TR_MODE_K11_SPLIT_SHIFT
        k11_split = 1 if raw_split == 0 else raw_split

        if (mode & TR_MODE_V5_ENABLE) != 0:
            if (mode & TR_MODE_V5_SMALL_FUSE) != 0:
                return (
                    [
                        ("f123a_small", TR_KFN_V5_F123A_SMALL, N, 384),
                        ("f3b45_small", TR_KFN_V5_F3B45_SMALL, DPA4C_V5_FIT_RO_CTAS + N, 256),
                    ],
                    None,
                )
            fit_arch = (mode & TR_MODE_V5_FIT_MASK) >> TR_MODE_V5_FIT_SHIFT
            blk_768 = (mode & TR_MODE_V5_BLK_768) != 0
            blk_192 = (mode & TR_MODE_V5_BLK_192) != 0
            f3b4_128 = (mode & TR_MODE_V5_F3B4_128) != 0
            if fit_arch == TR_V5_FIT_W1:
                f1 = ("f1_w1", TR_KFN_V5_F1_W1, N, 384)
                f3a = ("f3a_w1", TR_KFN_V5_F3A_W1, N, 384)
            elif fit_arch == TR_V5_FIT_B2:
                g_b2 = (N + 1) // 2
                f1 = ("f1_b2", TR_KFN_V5_F1_B2, g_b2, 384)
                f3a = ("f3a_b2", TR_KFN_V5_F3A_B2, g_b2, 384)
            elif fit_arch == TR_V5_FIT_B4:
                g_b4 = (N + 3) // 4
                f1 = ("f1_b4", TR_KFN_V5_F1_B4, g_b4, 384)
                f3a = ("f3a_b4", TR_KFN_V5_F3A_B4, g_b4, 384)
            elif blk_768:
                f1 = ("f1_edge_768", TR_KFN_V5_F1_EDGE_768, N, 768)
                f3a = ("f3a_edge_768", TR_KFN_V5_F3A_EDGE_768, N, 768)
            elif blk_192:
                f1 = ("f1_edge_192", TR_KFN_V5_F1_EDGE_192, N, 192)
                f3a = ("f3a_edge_192", TR_KFN_V5_F3A_EDGE_192, N, 192)
            else:
                f1 = ("f1_edge_384", TR_KFN_V5_F1_EDGE_384, N, 384)
                f3a = ("f3a_edge_384", TR_KFN_V5_F3A_EDGE_384, N, 384)
            f2 = ("f2_edge_1a", TR_KFN_V5_F2_EDGE_1A, N + B, 128)
            if f3b4_128:
                f3b4 = ("f3b4_mix_atom_128", TR_KFN_V5_F3B4_MIX_ATOM_128, DPA4C_V5_FIT_RO_CTAS + N * k11_split, 128)
            else:
                f3b4 = ("f3b4_mix_atom", TR_KFN_V5_F3B4_MIX_ATOM, DPA4C_V5_FIT_RO_CTAS + N * k11_split, 256)
            if (mode & TR_MODE_V5_PB_DUAL) != 0:
                if (mode & TR_MODE_V5_PB_SPLIT) != 0:
                    g_sp = (DPA4C_V5_F45_PB_SPLIT_GRID_CTAS - 1) if skip_te else DPA4C_V5_F45_PB_SPLIT_GRID_CTAS
                    seq = [f1, f2, f3a, f3b4, ("f45_pb_split", TR_KFN_V5_F45_PB_SPLIT, g_sp, 384)]
                    if run_adam:
                        seq.append(("pf_cache_dst", TR_KFN_V5_PF_CACHE_DST, T * T, 64))
                else:
                    g_pb = (DPA4C_V5_F45_PB_GRID_CTAS - 1) if skip_te else DPA4C_V5_F45_PB_GRID_CTAS
                    seq = [f1, f2, f3a, f3b4, ("f45_pb", TR_KFN_V5_F45_PB, g_pb, 768)]
                tail = ("pb_sync", TR_KFN_V5_PB_SYNC, 1, 256) if run_adam else None
                return seq, tail
            if (mode & TR_MODE_V5_F45_BAR) != 0:
                g_bar = (DPA4C_V5_F45_BAR_GRID_CTAS - 1) if skip_te else DPA4C_V5_F45_BAR_GRID_CTAS
                return [f1, f2, f3a, f3b4, ("f45_bar", TR_KFN_V5_F45_BAR, g_bar, 256)], None
            g_f5 = (DPA4C_V3_F5_GRID_CTAS - 1) if skip_te else DPA4C_V3_F5_GRID_CTAS
            seq = [f1, f2, f3a, f3b4, ("f4_rad_pf_atom", TR_KFN_V5_F4_RAD_PF_ATOM, DPA4C_V5_RAD_PF_CTAS, 256)]
            if run_adam:
                seq.append(("f5_adam", TR_KFN_F5_ADAM_AND_CACHE, g_f5, 768))
            return seq, None

        use_sn6 = (mode & TR_MODE_USE_SN6) != 0
        fuse_f3 = (mode & TR_MODE_FUSE_F3) != 0
        seq_v4: List[Tuple[str, int, int, int]] = [
            ("v4_f1", TR_KFN_F1_SN6_FWD_BWD1 if use_sn6 else TR_KFN_F1_FWD_BWD1, N, 192 if use_sn6 else 384),
            ("v4_f2", TR_KFN_F2_EDGE_FORCE_LOSS, N + B, 128),
        ]
        if fuse_f3:
            seq_v4.append(("v4_f3_full", TR_KFN_F3_FULL_JVP_BWD2, N, 192))
        else:
            seq_v4.append(("v4_f3a", TR_KFN_F3A_SN6_JVP_RO_FIT_BWD2 if use_sn6 else TR_KFN_F3A_JVP_RO_FIT_BWD2, N, 192 if use_sn6 else 384))
            seq_v4.append(("v4_f3b", TR_KFN_F3B_EDGE_BWD2, N * k11_split, 128))
        g_f4 = DPA4C_V3_F4_COMPACT_STATS if T <= 4 else (DPA4C_V3_F4_BASE_FB_STATS + T + T * T)
        seq_v4.append(("v4_f4", TR_KFN_F4_WGRAD_REDUCE, g_f4, 256))
        if T > 4:
            seq_v4.append(("v4_f4b", TR_KFN_F4B_PAIR_FINISH, 18 + T, 128))
        if run_adam:
            seq_v4.append(("v4_f5", TR_KFN_F5_ADAM_AND_CACHE, DPA4C_V3_F5_GRID_CTAS, 768))
        return seq_v4, None

    def _call_step_raw(
        self,
        slot: _NativeSlot,
        *,
        desc_tensor: Optional[torch.Tensor] = None,
        load_sched: bool = True,
        run_adam: bool = True,
        save_fpred: bool = False,
        zero_grad: bool = True,
        inc_step: bool = True,
        steps: int = 1,
        force_v4: bool = False,
    ) -> None:
        mode = self._build_step_mode(
            slot,
            load_sched=load_sched,
            run_adam=run_adam,
            save_fpred=save_fpred,
            zero_grad=zero_grad,
            inc_step=inc_step,
            force_v4=force_v4,
        )

        dt = slot.desc_gpu if desc_tensor is None else desc_tensor
        stream_ptr = _current_stream_ptr(self.device)
        with torch.musa.device(self.device):
            rc = int(
                self._lib.dpa4c_train_step(
                    ctypes.c_void_p(dt.data_ptr()),
                    int(slot.N),
                    int(slot.nat),
                    int(slot.emax),
                    int(slot.B),
                    int(self.t_act),
                    int(self.optimizer.n_params),
                    int(mode),
                    int(steps),
                    int(self.fit_warps_override),
                    ctypes.c_void_p(stream_ptr),
                )
            )
        if rc != 0:
            err = self._lib.dpa4c_train_last_error().decode("utf-8", errors="replace")
            raise RuntimeError(f"dpa4c_train_step failed (rc={rc}): {err}")

    def _call_persistent_raw(
        self,
        slot: _NativeSlot,
        *,
        desc_tensor: Optional[torch.Tensor] = None,
        load_sched: bool = True,
        run_adam: bool = True,
        save_fpred: bool = False,
        zero_grad: bool = True,
        inc_step: bool = True,
        steps: int = 1,
    ) -> None:
        mode = 0
        if slot.is_merged:
            mode |= TR_MODE_IS_MERGED
        if load_sched:
            mode |= TR_MODE_LOAD_SCHED
        if save_fpred:
            mode |= TR_MODE_SAVE_FPRED
        if run_adam:
            mode |= TR_MODE_RUN_ADAM
        if zero_grad:
            mode |= TR_MODE_ZERO_GRAD
        if inc_step:
            mode |= TR_MODE_INC_STEP
        mode |= (int(self.k11_split) << TR_MODE_K11_SPLIT_SHIFT) & TR_MODE_K11_SPLIT_MASK

        dt = slot.desc_gpu if desc_tensor is None else desc_tensor
        stream_ptr = _current_stream_ptr(self.device)
        with torch.musa.device(self.device):
            rc = int(
                self._lib.dpa4c_train_persistent_steps(
                    ctypes.c_void_p(dt.data_ptr()),
                    int(slot.N),
                    int(slot.nat),
                    int(slot.emax),
                    int(slot.B),
                    int(self.t_act),
                    int(mode),
                    int(steps),
                    ctypes.c_uint(int(self.persist_grid_ctas)),
                    ctypes.c_void_p(stream_ptr),
                )
            )
        if rc != 0:
            err = self._lib.dpa4c_train_last_error().decode("utf-8", errors="replace")
            raise RuntimeError(f"dpa4c_train_persistent_steps failed (rc={rc}): {err}")

    def _call_active_raw(
        self,
        slot: _NativeSlot,
        *,
        desc_tensor: Optional[torch.Tensor] = None,
        load_sched: bool = True,
        run_adam: bool = True,
        save_fpred: bool = False,
        zero_grad: bool = True,
        inc_step: bool = True,
        steps: int = 1,
    ) -> None:
        if self.use_persistent:
            self._call_persistent_raw(
                slot,
                desc_tensor=desc_tensor,
                load_sched=load_sched,
                run_adam=run_adam,
                save_fpred=save_fpred,
                zero_grad=zero_grad,
                inc_step=inc_step,
                steps=steps,
            )
        else:
            self._call_step_raw(
                slot,
                desc_tensor=desc_tensor,
                load_sched=load_sched,
                run_adam=run_adam,
                save_fpred=save_fpred,
                zero_grad=zero_grad,
                inc_step=inc_step,
                steps=steps,
            )

    def _capture_all_graphs(self) -> None:
        """Warmup & capture 1-step (and optional K-step) MUSAGraphs while preserving initial state."""
        dev = self.device
        saved_p = self.optimizer.flat_p.detach().clone()
        saved_m = self.optimizer.flat_m.detach().clone()
        saved_v = self.optimizer.flat_v.detach().clone()
        saved_s = self.optimizer.step_idx_gpu.detach().clone()
        saved_nf = self.optimizer.nonfinite_flag_gpu.detach().clone()

        def _restore_state() -> None:
            self.optimizer.flat_p.copy_(saved_p)
            self.optimizer.flat_m.copy_(saved_m)
            self.optimizer.flat_v.copy_(saved_v)
            self.optimizer.step_idx_gpu.copy_(saved_s)
            self.optimizer.nonfinite_flag_gpu.copy_(saved_nf)
            self.optimizer.flat_g.zero_()
            self._init_caches(self.slots[0])

        try:
            # Warmup once per slot on a dedicated capture stream
            cap_stream = torch.musa.Stream(device=dev)
            cap_stream.wait_stream(torch.musa.current_stream(dev))
            with torch.musa.stream(cap_stream):
                for slot in self.slots:
                    self._call_step_raw(slot, steps=1)
            torch.musa.current_stream(dev).wait_stream(cap_stream)
            _sync_device(dev)

            for slot in self.slots:
                _restore_state()
                _sync_device(dev)
                g1 = torch.musa.MUSAGraph()
                with torch.musa.graph(g1, stream=cap_stream):
                    self._call_step_raw(slot, steps=1)
                slot.graph_1step = g1

            self.graph_captured = True

            if self.multi_step_k > 1 and len(self.slots) == 1:
                slot0 = self.slots[0]
                try:
                    _restore_state()
                    _sync_device(dev)
                    gk = torch.musa.MUSAGraph()
                    with torch.musa.graph(gk, stream=cap_stream):
                        self._call_step_raw(slot0, steps=self.multi_step_k)
                    slot0.graph_multi = gk
                except Exception as exc_k:
                    # Preserve already-succeeded 1-step MUSAGraph; degrade only multi-step K -> 1
                    slot0.graph_multi = None
                    self.multi_step_k = 1
                    self.multi_capture_error = f"{type(exc_k).__name__}: {exc_k}"
                    print(
                        f"[train_engine] Warning: K-step MUSAGraph capture failed (keeping 1-step graph): {self.multi_capture_error}",
                        file=sys.stderr,
                        flush=True,
                    )
        except Exception as exc_g:
            for slot in self.slots:
                slot.graph_1step = None
                slot.graph_multi = None
            self.graph_captured = False
            self.multi_step_k = 1
            self.graph_capture_error = f"{type(exc_g).__name__}: {exc_g}"
            print(
                f"[train_engine] Warning: 1-step MUSAGraph capture failed (falling back to eager native): {self.graph_capture_error}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            _sync_device(dev)
            _restore_state()
            _sync_device(dev)

    def can_multi_step(self, done: int, limit: int) -> bool:
        if self._adapter is not None:
            return self._adapter.can_multi_step(done, limit)
        if self.use_persistent:
            return self.multi_step_k > 1 and len(self.slots) == 1 and (limit - done) >= 2
        return (
            self.multi_step_k > 1
            and len(self.slots) == 1
            and self.slots[0].graph_multi is not None
            and (limit - done) >= self.multi_step_k
        )

    def step_multi(self, max_steps: Optional[int] = None) -> int:
        if self._adapter is not None:
            return self._adapter.step_multi()
        self._ensure_caches_valid()
        slot = self.slots[0]
        if self.use_persistent:
            n_run = self.multi_step_k if max_steps is None else min(int(max_steps), self.multi_step_k)
            if n_run < 1:
                raise ValueError(f"step_multi expects max_steps >= 1, got {max_steps}")
            self._call_persistent_raw(slot, steps=n_run)
            return n_run
        assert slot.graph_multi is not None
        slot.graph_multi.replay()
        return self.multi_step_k

    def step(self, step_idx: int) -> None:
        if self._adapter is not None:
            return self._adapter.step(step_idx)
        self._ensure_caches_valid()
        slot = self.slots[0] if self.use_merged else self.slots[int(self.trn_sys_ids[step_idx])]
        if self.use_persistent:
            self._call_persistent_raw(slot, steps=1)
        elif slot.graph_1step is not None:
            slot.graph_1step.replay()
        else:
            self._call_step_raw(slot, steps=1)

    def _get_eval_scratch(self, sys_obj: GPUStaticSystem, chunk_b: int) -> _EvalScratch:
        key = (id(sys_obj), int(chunk_b))
        cached = self._eval_cache.get(key)
        if cached is not None and cached.sys_obj is sys_obj:
            return cached
        if cached is not None:
            self._eval_cache_bytes = max(0, self._eval_cache_bytes - cached.nbytes)
            del self._eval_cache[key]
        dev = self.device
        nat = int(sys_obj.nat)
        emax = int(sys_obj.e_max)
        N_max = chunk_b * nat
        est_bytes = N_max * (4 * 4 + 40 * 4 + 72 * 4 + 8 + 72 * 4 + 48 * 4 + 16) + chunk_b * emax * 64 + chunk_b * 4
        # Bound cached eval workspaces to <= 48 entries and <= 64 MiB total across heterogeneous systems
        while self._eval_cache and (
            len(self._eval_cache) >= 48 or (self._eval_cache_bytes + est_bytes > 64 * 1024 * 1024)
        ):
            old_k = next(iter(self._eval_cache))
            old_es = self._eval_cache.pop(old_k)
            self._eval_cache_bytes = max(0, self._eval_cache_bytes - old_es.nbytes)

        b_atype = torch.empty((N_max,), dtype=torch.int32, device=dev).contiguous()
        b_amask = torch.empty((N_max,), dtype=torch.float32, device=dev).contiguous()
        b_div0 = torch.empty((N_max,), dtype=torch.float32, device=dev).contiguous()
        b_divp = torch.empty((N_max,), dtype=torch.float32, device=dev).contiguous()
        m_buf = torch.empty((N_max, 40), dtype=torch.float32, device=dev).contiguous()
        desc = torch.empty((N_max, 72), dtype=torch.float32, device=dev).contiguous()
        atom_e = torch.empty((N_max,), dtype=torch.float64, device=dev).contiguous()
        g_desc = torch.empty((N_max, 72), dtype=torch.float32, device=dev).contiguous()
        g_red = torch.empty((N_max, 48), dtype=torch.float32, device=dev).contiguous()
        f_pred = torch.empty((N_max, 4), dtype=torch.float32, device=dev).contiguous()
        edge_jet = torch.empty((chunk_b * emax, 8, 2), dtype=torch.float32, device=dev).contiguous()
        batch_fids = torch.empty((chunk_b,), dtype=torch.int32, device=dev).contiguous()
        batch_fids_cpu = torch.empty((chunk_b,), dtype=torch.int32)

        u_invr = sys_obj.u_invr
        exp_u_shape = (int(sys_obj.u.shape[0]), int(sys_obj.u.shape[1]), 4)
        if (
            u_invr is None
            or u_invr.dtype != torch.float32
            or u_invr.device != dev
            or tuple(u_invr.shape) != exp_u_shape
            or (not u_invr.is_contiguous())
            or ((u_invr.data_ptr() & 15) != 0)
        ):
            u_invr = torch.cat((sys_obj.u, sys_obj.inv_r.unsqueeze(-1)), dim=-1).to(device=dev, dtype=torch.float32).contiguous()
            sys_obj.u_invr = u_invr

        dmap = self._base_desc_map()
        dmap.update(
            {
                TD_FRAME_SCHED: self._dummy_i32,
                TD_ATYPE_SRC: sys_obj.atype_act,
                TD_ATOM_MASK_SRC: self._dummy_f32,
                TD_NAT_TRUE_SRC: self._dummy_f32,
                TD_ROW_PTR: sys_obj.row_ptr,
                TD_SRC: sys_obj.src,
                TD_PID: sys_obj.pid,
                TD_R: sys_obj.r,
                TD_INV_R: sys_obj.inv_r,
                TD_U: sys_obj.u,
                TD_ENV: sys_obj.env,
                TD_DENV: sys_obj.denv_dr,
                TD_DIV0_SRC: sys_obj.div0,
                TD_DIVP_SRC: sys_obj.divp,
                TD_ENERGY_LBL: sys_obj.energy,
                TD_FORCE_LBL: sys_obj.force64,
                TD_BATCH_FIDS: batch_fids,
                TD_B_ATYPE: b_atype,
                TD_B_AMASK: b_amask,
                TD_B_DIV0: b_div0,
                TD_B_DIVP: b_divp,
                TD_M_BUF: m_buf,
                TD_DESC: desc,
                TD_ATOM_E: atom_e,
                TD_G_DESC: g_desc,
                TD_G_RED: g_red,
                TD_F_PRED: f_pred,
                TD_GE: self._dummy_f32,
                TD_GF: self._dummy_f32,
                TD_DOT_M: self._dummy_f32,
                TD_DOT_DESC: self._dummy_f32,
                TD_TG_DESC: self._dummy_f32,
                TD_TG_RED: self._dummy_f32,
                TD_FIT_PLANES: self._dummy_f32,
                TD_PARTIAL_RAD: self._dummy_f32,
                TD_PARTIAL_RO: self._dummy_f32,
                TD_PARTIAL_PF: self._dummy_f64,
                TD_EDGE_JET: edge_jet,
                TD_U_INVR: u_invr,
                TD_V5_HE_GEOM: self._dummy_i32,
                TD_V5_INC_CSR: self._dummy_i32,
                TD_V5_GRP_R: self._dummy_f32,
                TD_V5_GRP_HE_PTR: self._dummy_i32,
                TD_V5_FRAME_META: self._dummy_i32,
                TD_V5_GRP_JET: edge_jet,
                TD_V5_SC_CACHE: self._dummy_f32,
                TD_V5_PARTIAL_PF: self._dummy_f64,
            }
        )
        eval_desc = _build_desc_tensor(dmap, dev)
        es = _EvalScratch(
            sys_obj=sys_obj,
            chunk_b=int(chunk_b),
            nat=nat,
            emax=emax,
            nbytes=int(est_bytes),
            atom_e=atom_e,
            f_pred=f_pred,
            batch_fids=batch_fids,
            batch_fids_cpu=batch_fids_cpu,
            eval_desc=eval_desc,
            keepalive=list(dmap.values()),
        )
        self._eval_cache[key] = es
        self._eval_cache_bytes += es.nbytes
        return es

    def eval_display_batches_host(
        self,
        batches: Sequence[Tuple[GPUStaticSystem, np.ndarray]],
        *,
        check_guard: bool = False,
        trust_caches: bool = True,
    ) -> Optional[Tuple[List[Tuple[float, float]], Optional[Tuple[float, float, float]]]]:
        """Native display evaluator with one packed result transfer.

        The v7 path queues optimizer publication and both batch-one
        evaluations before any host readback. Other layouts use the original sync.
        Returns `(l2_pairs, guard_vals)` where `l2_pairs[i] = (l2_e, l2_f)` in FP64 and
        `guard_vals = (nonfinite_flag, all_flat_p_finite, step_idx)` when `check_guard=True`
        (else `None`). Returns `None` if batch count or frame count exceeds native single-chunk
        limits so caller falls back cleanly to `eval_batch_metrics_gpu`.
        """
        n_slots = len(batches)
        single = (self.single_sync_display and n_slots == 2
                  and all(getattr(ids, "shape", None) == (1,) and (id(s), 1) in self._eval_cache
                          for s, ids in batches))
        if not single:
            self.sync_to_optimizer()
        if n_slots == 0 or n_slots > DPA4C_TRAIN_EVAL_OUT_MAX_SLOTS:
            return None

        prepared: List[Tuple[GPUStaticSystem, np.ndarray, int]] = []
        for sys_obj, frame_ids_np in batches:
            raw_arr = np.asarray(frame_ids_np)
            if raw_arr.ndim != 1:
                raise ValueError(f"eval_display_batches_host expects 1D frame_ids, got shape {raw_arr.shape}")
            if not np.issubdtype(raw_arr.dtype, np.integer):
                raise TypeError(f"eval_display_batches_host expects integer frame_ids, got dtype {raw_arr.dtype}")
            B_tot = int(raw_arr.shape[0])
            if B_tot == 0:
                return None
            if single:
                fmin = fmax = int(raw_arr[0])
            else:
                fids_i64 = np.ascontiguousarray(raw_arr, dtype=np.int64)
                fmin = int(fids_i64.min())
                fmax = int(fids_i64.max())
            if fmin < 0 or fmax >= int(sys_obj.nf) or fmax > 2147483647:
                raise IndexError(
                    f"eval_display_batches_host frame_ids out of range [{fmin}, {fmax}] for system nf={sys_obj.nf}"
                )
            if single:
                prepared.append((sys_obj, raw_arr, 1))
                continue
            emax = int(sys_obj.e_max)
            max_jet_b = max(1, (32 * 1024 * 1024) // max(emax * 64, 1))
            chunk_b = min(B_tot, 64, max_jet_b)
            if B_tot > chunk_b:
                return None
            prepared.append((sys_obj, np.ascontiguousarray(fids_i64, dtype=np.int32), chunk_b))

        with torch.musa.device(self.device):
            stream_ptr = _current_stream_ptr(self.device)
            if single and self._adapter.sync_to_optimizer_async(stream_ptr):
                self._caches_valid = False
                self._pb_mirror_valid = False
            skip_k00 = 1 if (trust_caches and self._caches_valid) else 0
            use_sn6 = 1 if self.fit_sn == 6 else 0

            for slot_i, (sys_obj, fids, chunk_b) in enumerate(prepared):
                B_tot = int(fids.shape[0])
                if single:
                    es = self._eval_cache[id(sys_obj), 1]
                    # Enqueue the checked int32 scalar directly. The next fill is
                    # ordered after this eval even if both slots use one system.
                    es.batch_fids.fill_(int(fids[0]))
                else:
                    es = self._get_eval_scratch(sys_obj, chunk_b)
                    es.batch_fids_cpu[:B_tot].copy_(torch.from_numpy(fids))
                    es.batch_fids[:B_tot].copy_(es.batch_fids_cpu[:B_tot])
                nc = B_tot * es.nat
                rc = int(
                    self._lib.dpa4c_train_eval_metrics(
                        ctypes.c_void_p(es.eval_desc.data_ptr()),
                        int(nc),
                        int(es.nat),
                        int(es.emax),
                        int(B_tot),
                        int(self.t_act),
                        int(skip_k00),
                        int(slot_i),
                        1 if (check_guard and slot_i == 0) else 0,
                        int(use_sn6),
                        ctypes.c_void_p(stream_ptr),
                    )
                )
                if rc != 0:
                    err = self._lib.dpa4c_train_last_error().decode("utf-8", errors="replace")
                    raise RuntimeError(f"dpa4c_train_eval_metrics failed (rc={rc}): {err}")
                if skip_k00 == 0:
                    # K00/F1/F2/metrics bind TD_FLAT_P and bank-zero caches.
                    # V7 replays use their own banks and no v5 grid barrier.
                    if not single:
                        self._sync_pb_bank1_from_bank0()
                    self._caches_valid = True
                    skip_k00 = 1

        raw_host = self.eval_out_gpu[: 3 + 2 * n_slots].cpu().tolist()
        l2_pairs = [
            (float(raw_host[3 + 2 * i]), float(raw_host[3 + 2 * i + 1]))
            for i in range(n_slots)
        ]
        guard_vals = (
            (float(raw_host[0]), float(raw_host[1]), float(raw_host[2]))
            if check_guard
            else None
        )
        return l2_pairs, guard_vals

    def eval_batch_metrics_gpu(
        self,
        sys_obj: GPUStaticSystem,
        frame_ids_np: np.ndarray,
        pref_e: float,
        pref_f: float,
        *,
        trust_caches: bool = False,
    ) -> torch.Tensor:
        """Zero-allocation, single-H2D-copy display metric evaluator returning GPU fp64 `[rmse_e, rmse_f, loss]`."""
        self.sync_to_optimizer()
        raw_arr = np.asarray(frame_ids_np)
        if raw_arr.ndim != 1:
            raise ValueError(f"eval_batch_metrics_gpu expects 1D frame_ids, got shape {raw_arr.shape}")
        if not np.issubdtype(raw_arr.dtype, np.integer):
            raise TypeError(f"eval_batch_metrics_gpu expects integer frame_ids, got dtype {raw_arr.dtype}")
        B_tot = int(raw_arr.shape[0])
        if B_tot == 0:
            return torch.zeros((3,), dtype=torch.float64, device=self.device)
        fids_arr = np.ascontiguousarray(raw_arr, dtype=np.int64)
        fmin = int(fids_arr.min())
        fmax = int(fids_arr.max())
        if fmin < 0 or fmax >= int(sys_obj.nf) or fmax > 2147483647:
            raise IndexError(
                f"eval_batch_metrics_gpu frame_ids out of range [{fmin}, {fmax}] for system nf={sys_obj.nf}"
            )
        emax = int(sys_obj.e_max)
        max_jet_b = max(1, (32 * 1024 * 1024) // max(emax * 64, 1))
        chunk_b = min(B_tot, 64, max_jet_b)
        skip_k00 = 1 if (trust_caches and self._caches_valid) else 0
        if B_tot <= chunk_b:
            es = self._get_eval_scratch(sys_obj, chunk_b)
            fids_i32_np = np.ascontiguousarray(fids_arr, dtype=np.int32)
            es.batch_fids_cpu[:B_tot].copy_(torch.from_numpy(fids_i32_np))
            es.batch_fids[:B_tot].copy_(es.batch_fids_cpu[:B_tot])
            nc = B_tot * es.nat
            with torch.musa.device(self.device):
                stream_ptr = _current_stream_ptr(self.device)
                rc = int(
                    self._lib.dpa4c_train_eval_ef_v2(
                        ctypes.c_void_p(es.eval_desc.data_ptr()),
                        int(nc),
                        int(es.nat),
                        int(es.emax),
                        int(B_tot),
                        int(self.t_act),
                        int(skip_k00),
                        1 if self.fit_sn == 6 else 0,
                        ctypes.c_void_p(stream_ptr),
                    )
                )
            if rc != 0:
                err = self._lib.dpa4c_train_last_error().decode("utf-8", errors="replace")
                raise RuntimeError(f"dpa4c_train_eval_ef_v2 failed (rc={rc}): {err}")
            if skip_k00 == 0:
                self._sync_pb_bank1_from_bank0()
                self._caches_valid = True
            E_pred = es.atom_e[:nc].reshape(B_tot, es.nat).sum(dim=1)
            F_pred = es.f_pred[:nc, :3].reshape(B_tot, es.nat, 3)
            fidx = es.batch_fids[:B_tot].to(torch.long)
            loss, rmse_e, rmse_f = compute_ener_loss(
                E_pred.detach().cpu(),
                F_pred.detach().cpu(),
                sys_obj.energy[fidx].detach().cpu(),
                sys_obj.force64[fidx].detach().cpu(),
                es.nat,
                pref_e,
                pref_f,
            )
            return torch.tensor(
                (float(rmse_e.item()), float(rmse_f.item()), float(loss.item())),
                dtype=torch.float64,
                device=self.device,
            )

        # Pass CPU-validated NumPy array directly to avoid redundant GPU min/max syncs
        E_pred, F_pred = self.eval_ef_no_grad(sys_obj, fids_arr, trust_caches=trust_caches)
        fids_t = torch.from_numpy(fids_arr).to(device=self.device, dtype=torch.long)
        loss, rmse_e, rmse_f = compute_ener_loss(
            E_pred.detach().cpu(),
            F_pred.detach().cpu(),
            sys_obj.energy[fids_t].detach().cpu(),
            sys_obj.force64[fids_t].detach().cpu(),
            sys_obj.nat,
            pref_e,
            pref_f,
        )
        return torch.tensor(
            (float(rmse_e.item()), float(rmse_f.item()), float(loss.item())),
            dtype=torch.float64,
            device=self.device,
        )

    def eval_ef_no_grad(
        self,
        sys_obj: GPUStaticSystem,
        frame_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
        *,
        trust_caches: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Native 2/3-kernel no-grad E/F evaluation (cached scratch, zero Triton JIT, owned return tensors)."""
        self.sync_to_optimizer()
        dev = self.device
        if isinstance(frame_ids, torch.Tensor):
            if frame_ids.ndim != 1:
                raise ValueError(f"eval_ef_no_grad expects 1D frame_ids, got shape {tuple(frame_ids.shape)}")
            if frame_ids.is_floating_point() or frame_ids.dtype == torch.bool:
                raise TypeError(f"eval_ef_no_grad expects integer frame_ids, got dtype {frame_ids.dtype}")
            B_tot = int(frame_ids.shape[0])
            nat = int(sys_obj.nat)
            if B_tot == 0:
                return (
                    torch.empty((0,), dtype=torch.float64, device=dev),
                    torch.empty((0, nat, 3), dtype=torch.float32, device=dev),
                )
            fid_min = int(frame_ids.min().item())
            fid_max = int(frame_ids.max().item())
            if fid_min < 0 or fid_max >= int(sys_obj.nf) or fid_max > 2147483647:
                raise IndexError(
                    f"eval_ef_no_grad frame_ids out of range [{fid_min}, {fid_max}] for system nf={sys_obj.nf}"
                )
            fids_all = frame_ids.to(device=dev, dtype=torch.int32).contiguous()
        else:
            fids_np = np.asarray(frame_ids)
            if fids_np.ndim != 1:
                raise ValueError(f"eval_ef_no_grad expects 1D frame_ids, got shape {fids_np.shape}")
            if not np.issubdtype(fids_np.dtype, np.integer):
                raise TypeError(f"eval_ef_no_grad expects integer frame_ids, got dtype {fids_np.dtype}")
            B_tot = int(fids_np.shape[0])
            nat = int(sys_obj.nat)
            if B_tot == 0:
                return (
                    torch.empty((0,), dtype=torch.float64, device=dev),
                    torch.empty((0, nat, 3), dtype=torch.float32, device=dev),
                )
            fid_min = int(fids_np.min())
            fid_max = int(fids_np.max())
            if fid_min < 0 or fid_max >= int(sys_obj.nf) or fid_max > 2147483647:
                raise IndexError(
                    f"eval_ef_no_grad frame_ids out of range [{fid_min}, {fid_max}] for system nf={sys_obj.nf}"
                )
            fids_i32_np = np.ascontiguousarray(fids_np, dtype=np.int32)
            fids_all = torch.from_numpy(fids_i32_np).to(device=dev, dtype=torch.int32).contiguous()

        emax = int(sys_obj.e_max)
        # Soft 32 MiB target for chunked eval radial jet scratch (`64 B/edge`; indivisible single frame >= 1)
        max_jet_b = max(1, (32 * 1024 * 1024) // max(emax * 64, 1))
        chunk_b = min(B_tot, 64, max_jet_b)
        es = self._get_eval_scratch(sys_obj, chunk_b)

        e_chunks: List[torch.Tensor] = []
        f_chunks: List[torch.Tensor] = []

        with torch.musa.device(dev):
            stream_ptr = _current_stream_ptr(dev)
            skip_k00 = 1 if (trust_caches and self._caches_valid) else 0
            for c0 in range(0, B_tot, chunk_b):
                c1 = min(c0 + chunk_b, B_tot)
                bc = c1 - c0
                nc = bc * nat
                es.batch_fids[:bc].copy_(fids_all[c0:c1])
                rc = int(
                    self._lib.dpa4c_train_eval_ef_v2(
                        ctypes.c_void_p(es.eval_desc.data_ptr()),
                        int(nc),
                        int(nat),
                        int(emax),
                        int(bc),
                        int(self.t_act),
                        int(skip_k00),
                        1 if self.fit_sn == 6 else 0,
                        ctypes.c_void_p(stream_ptr),
                    )
                )
                if rc != 0:
                    err = self._lib.dpa4c_train_last_error().decode("utf-8", errors="replace")
                    raise RuntimeError(f"dpa4c_train_eval_ef_v2 failed (rc={rc}): {err}")
                if skip_k00 == 0:
                    self._sync_pb_bank1_from_bank0()
                    self._caches_valid = True
                    skip_k00 = 1  # Subsequent chunks in same call always reuse the freshly built cache!
                e_chunks.append(es.atom_e[:nc].reshape(bc, nat).sum(dim=1).clone())
                f_chunks.append(es.f_pred[:nc, :3].reshape(bc, nat, 3).clone())

        if len(e_chunks) == 1:
            return e_chunks[0], f_chunks[0]
        return torch.cat(e_chunks, dim=0), torch.cat(f_chunks, dim=0)

    def verify_against_autograd(
        self,
        pref_e: float = 0.02,
        pref_f: float = 1000.0,
        atol: float = 1.0e-4,
        rtol: float = 1.0e-3,
    ) -> Dict[str, Any]:
        """Verify all 17 native double-backward grads, E/F, 3 invariants, 1/K-step replay & nonfinite guard."""
        if self._adapter is not None:
            return self._adapter.verify_against_autograd(pref_e, pref_f, atol, rtol)
        dev = self.device
        pe_t = torch.tensor([pref_e], dtype=torch.float32, device=dev).contiguous()
        pf_t = torch.tensor([pref_f], dtype=torch.float32, device=dev).contiguous()

        per_slot_reports = []
        all_passed = True
        max_rel_overall = 0.0
        max_abs_overall = 0.0

        # Ensure derived K4-packed weights & pair cache match current flat_p
        self._init_caches(self.slots[0])
        _sync_device(dev)

        for slot_idx, slot in enumerate(self.slots):
            # Clone descriptor and point TD_PREF_E_SCHED/TD_PREF_F_SCHED to custom 1-elem test prefactors
            v_desc = slot.desc_gpu.detach().clone()
            v_desc[TD_PREF_E_SCHED] = int(np.uint64(pe_t.data_ptr()).view(np.int64))
            v_desc[TD_PREF_F_SCHED] = int(np.uint64(pf_t.data_ptr()).view(np.int64))

            if slot.is_merged:
                pool = self.dataset.merged_trn_pool
                assert pool is not None
                order = sorted(range(len(self.dataset.train_systems)), key=lambda i: self.dataset.train_systems[i].nat)
                all_sys_env = (os.environ.get("DPA_TRAIN_GRAD_VERIFY_ALL_SYS") or "0").strip().lower()
                if all_sys_env in ("1", "true", "yes", "on"):
                    pick_sids = order
                else:
                    pick_sids = sorted(set([order[0], order[len(order) // 2], order[-1]]))
                test_cases = []
                for sid in pick_sids:
                    s_obj = self.dataset.train_systems[sid]
                    loc = np.arange(min(slot.B, s_obj.nf), dtype=np.int32)
                    if loc.size < slot.B:
                        loc = np.resize(loc, slot.B).astype(np.int32)
                    test_cases.append((s_obj, loc, (pool.sys_frame_offsets[sid] + loc).astype(np.int32)))
            else:
                sys_obj = slot.source
                assert isinstance(sys_obj, GPUStaticSystem)
                fids_np = np.arange(min(slot.B, sys_obj.nf), dtype=np.int32)
                if fids_np.size < slot.B:
                    fids_np = np.resize(fids_np, slot.B).astype(np.int32)
                test_cases = [(sys_obj, fids_np, fids_np)]

            for sys_obj, local_fids_np, slot_fids_np in test_cases:
                self.optimizer.zero_grad()
                slot.batch_fids.copy_(torch.from_numpy(slot_fids_np).to(dev))
                self._call_active_raw(
                    slot,
                    desc_tensor=v_desc,
                    load_sched=False,
                    run_adam=False,
                    save_fpred=True,
                    zero_grad=False,
                    inc_step=False,
                    steps=1,
                )
                _sync_device(dev)

                analytic_grads = {
                    name: self.optimizer.grad_views[name].detach().cpu().clone()
                    for name in SHORT_NAMES
                }
                flat_g_persist = self.optimizer.flat_g.detach().cpu().clone()
                E_nat = slot.atom_e.reshape(slot.B, slot.nat)[:, : sys_obj.nat].sum(dim=1).detach().cpu()
                F_nat = slot.f_pred[:, :3].reshape(slot.B, slot.nat, 3)[:, : sys_obj.nat, :].detach().cpu()

                ref_params = {
                    name: self.optimizer.views[name].detach().clone().requires_grad_(True)
                    for name in SHORT_NAMES
                }
                fids_long = torch.from_numpy(local_fids_np.astype(np.int64)).to(dev)
                E_ref, F_ref = forward_ef_autograd(sys_obj, fids_long, ref_params, self.state, create_graph=True)
                loss_ref, _, _ = compute_ener_loss(
                    E_ref, F_ref, sys_obj.energy[fids_long], sys_obj.force64[fids_long],
                    sys_obj.nat, pref_e, pref_f,
                )
                loss_ref.backward()
                _sync_device(dev)

                E_ref_cpu = E_ref.detach().cpu()
                F_ref_cpu = F_ref.detach().cpu()
                e_finite = bool(torch.isfinite(E_nat).all().item())
                f_finite = bool(torch.isfinite(F_nat).all().item())
                e_err = float(torch.max(torch.abs(E_nat - E_ref_cpu)).item())
                f_err = float(torch.max(torch.abs(F_nat - F_ref_cpu)).item())

                tensor_errs: Dict[str, Dict[str, Any]] = {}
                tensor_finite: Dict[str, bool] = {}
                tensor_rel_raw: Dict[str, float] = {}
                ef_ok = e_finite and f_finite and (e_err < 1e-4) and (f_err < 1e-4)
                for name in SHORT_NAMES:
                    ga = analytic_grads[name].to(torch.float64)
                    gr = ref_params[name].grad.detach().cpu().to(torch.float64)
                    is_fin = bool(torch.isfinite(ga).all().item())
                    abs_err = float(torch.max(torch.abs(ga - gr)).item())
                    denom = max(float(torch.max(torch.abs(gr)).item()), 1.0)
                    rel_err = abs_err / denom
                    max_abs_overall = max(max_abs_overall, abs_err)
                    max_rel_overall = max(max_rel_overall, rel_err)
                    ok = is_fin
                    if ok:
                        try:
                            torch.testing.assert_close(ga, gr, atol=atol, rtol=rtol)
                        except AssertionError:
                            ok = False
                    tensor_finite[name] = is_fin
                    tensor_rel_raw[name] = rel_err
                    tensor_errs[name] = {
                        "max_abs": round(abs_err, 9),
                        "rel": round(rel_err, 9),
                        "ok": ok,
                    }

                # Exact FP64 scaling invariants I / II / III
                def _scaling_invariants(g_map: Dict[str, torch.Tensor], *, include_inv2: bool = False) -> Dict[str, float]:
                    rw0 = self.optimizer.views["rad_w0"].detach().cpu().to(torch.float64).reshape(16, 48)
                    grw0 = g_map["rad_w0"].detach().cpu().to(torch.float64).reshape(16, 48)
                    rw1 = self.optimizer.views["rad_w1"].detach().cpu().to(torch.float64).reshape(24, 8)
                    grw1 = g_map["rad_w1"].detach().cpu().to(torch.float64).reshape(24, 8)
                    lhs1 = (rw0[:, 24:] * grw0[:, 24:]).sum(dim=0)
                    rhs1 = (rw1 * grw1).sum(dim=1)
                    inv1 = float(torch.max(torch.abs(lhs1 - rhs1)).item()) / max(float(torch.max(torch.abs(rhs1)).item()), 1.0)

                    pw0 = self.optimizer.views["pf_w0"].detach().cpu().to(torch.float64).reshape(16, 96)
                    gpw0 = g_map["pf_w0"].detach().cpu().to(torch.float64).reshape(16, 96)
                    pw1 = self.optimizer.views["pf_w1"].detach().cpu().to(torch.float64).reshape(48, 16)
                    gpw1 = g_map["pf_w1"].detach().cpu().to(torch.float64).reshape(48, 16)
                    lhs3 = (pw0[:, 48:] * gpw0[:, 48:]).sum(dim=0)
                    rhs3 = (pw1 * gpw1).sum(dim=1)
                    inv3 = float(torch.max(torch.abs(lhs3 - rhs3)).item()) / max(float(torch.max(torch.abs(rhs3)).item()), 1.0)

                    inv_out = {
                        "inv1_rad_w0_w1": round(inv1, 9),
                        "inv3_pf_w0_w1": round(inv3, 9),
                    }
                    if include_inv2:
                        gam_c = self.pf_cache.detach().cpu().to(torch.float64).reshape(self.t_act, self.t_act, 192)[:, :, :8]
                        active_split = (
                            1
                            if (self.use_v5 and self.v5_small_fuse)
                            else (int(self.v5_atom_split) if self.use_v5 else int(self.k11_split))
                        )
                        n_real = sys_obj.nat if (slot.is_merged and slot.B == 1) else slot.N
                        ppf_c = (
                            slot.partial_pf[: n_real * active_split]
                            .detach()
                            .cpu()
                            .to(torch.float64)
                            .reshape(n_real, active_split, self.t_act, 16)
                            .sum(dim=1)
                        )
                        at_c = slot.b_atype[:n_real].detach().cpu().to(torch.int64)
                        am_c = slot.b_amask[:n_real].detach().cpu() > 0.0
                        dg_ab = torch.zeros((self.t_act, self.t_act, 8), dtype=torch.float64)
                        for a_t in range(self.t_act):
                            m_a = (at_c == a_t) & am_c
                            if bool(m_a.any().item()):
                                dg_ab[a_t] = ppf_c[m_a, :, :8].sum(dim=0)
                        lhs2 = (rw1 * grw1).sum(dim=0)
                        rhs2 = (gam_c * dg_ab).sum(dim=(0, 1))
                        inv2 = float(torch.max(torch.abs(lhs2 - rhs2)).item()) / max(float(torch.max(torch.abs(rhs2)).item()), 1.0)
                        inv_out["inv2_rad_w1_gamma"] = round(inv2, 9)
                    return inv_out

                ref_grads_cpu = {name: ref_params[name].grad.detach().cpu().clone() for name in SHORT_NAMES}
                an_invs = _scaling_invariants(analytic_grads, include_inv2=True)
                inv_ok = all(float(v) < 1.0e-3 for v in an_invs.values())

                # When :v5 mode is active, cross-check directly against standalone :v4 fallback AFTER Invariant II
                standalone_parity_ok = True
                standalone_max_abs = 0.0
                if self.use_v5:
                    self.optimizer.zero_grad()
                    self._call_step_raw(
                        slot,
                        desc_tensor=v_desc,
                        load_sched=False,
                        run_adam=False,
                        save_fpred=True,
                        zero_grad=False,
                        inc_step=False,
                        steps=1,
                        force_v4=True,
                    )
                    _sync_device(dev)
                    flat_g_v4 = self.optimizer.flat_g.detach().cpu().clone()
                    standalone_max_abs = float(
                        torch.max(torch.abs(flat_g_persist.to(torch.float64) - flat_g_v4.to(torch.float64))).item()
                    )
                    standalone_parity_ok = bool(torch.isfinite(flat_g_v4).all().item())
                    if standalone_parity_ok:
                        try:
                            torch.testing.assert_close(flat_g_persist, flat_g_v4, atol=atol, rtol=rtol)
                        except AssertionError:
                            standalone_parity_ok = False
                    self.optimizer.flat_g.copy_(flat_g_persist.to(dev))

                # Also verify native 3-kernel eval_ef_no_grad AND native eval_metrics match E_ref / F_ref
                E_ev, F_ev = self.eval_ef_no_grad(sys_obj, fids_long)
                _sync_device(dev)
                E_ev_cpu = E_ev.detach().cpu()
                F_ev_cpu = F_ev.detach().cpu()
                ev_e_err = float(torch.max(torch.abs(E_ev_cpu - E_ref_cpu)).item())
                ev_f_err = float(torch.max(torch.abs(F_ev_cpu - F_ref_cpu)).item())

                em_max_b = min(
                    int(local_fids_np.shape[0]),
                    64,
                    max(1, (32 * 1024 * 1024) // max(int(sys_obj.e_max) * 64, 1)),
                )
                em_fids_np = local_fids_np[:em_max_b]
                em_fids_long = fids_long[:em_max_b]
                em_res = self.eval_display_batches_host(
                    [(sys_obj, em_fids_np)], check_guard=True, trust_caches=True
                )
                ref_l2_e = float(torch.mean((E_ref_cpu[:em_max_b] - sys_obj.energy[em_fids_long].detach().cpu()) ** 2).item())
                ref_l2_f = float(
                    torch.mean((F_ref_cpu[:em_max_b].to(torch.float64) - sys_obj.force64[em_fids_long].detach().cpu()) ** 2).item()
                )
                em_ok = False
                em_l2_e_rel = float("inf")
                em_l2_f_rel = float("inf")
                if em_res is not None:
                    (got_l2_e, got_l2_f), g_vals = em_res[0][0], em_res[1]
                    em_l2_e_rel = abs(got_l2_e - ref_l2_e) / max(abs(ref_l2_e), 1.0)
                    em_l2_f_rel = abs(got_l2_f - ref_l2_f) / max(abs(ref_l2_f), 1.0)
                    exp_step = float(int(self.optimizer.step_idx_gpu.item()))
                    exp_nf = float(int(self.optimizer.nonfinite_flag_gpu.item()))
                    em_ok = (
                        (g_vals is not None)
                        and (g_vals[0] == exp_nf)
                        and (g_vals[1] == 1.0)
                        and (g_vals[2] == exp_step)
                        and (em_l2_e_rel < 1e-4)
                        and (em_l2_f_rel < 1e-4)
                    )

                eval_ok = (
                    bool(torch.isfinite(E_ev_cpu).all().item())
                    and bool(torch.isfinite(F_ev_cpu).all().item())
                    and (ev_e_err < 1e-4)
                    and (ev_f_err < 1e-4)
                    and em_ok
                )

                grads_ok = all(bool(tensor_errs[n]["ok"]) for n in SHORT_NAMES)
                case_ok = ef_ok and inv_ok and eval_ok and grads_ok and standalone_parity_ok
                case_entry: Dict[str, Any] = {
                    "slot": slot_idx,
                    "nat": sys_obj.nat,
                    "B": slot.B,
                    "e_max_abs": round(e_err, 9),
                    "f_max_abs": round(f_err, 9),
                    "eval_e_max_abs": round(ev_e_err, 9),
                    "eval_f_max_abs": round(ev_f_err, 9),
                    "eval_metrics_l2_e_rel": round(em_l2_e_rel, 9),
                    "eval_metrics_l2_f_rel": round(em_l2_f_rel, 9),
                    "v5_vs_v4_max_abs": round(standalone_max_abs, 9),
                    "standalone_parity_ok": standalone_parity_ok,
                    "passed": case_ok,
                    "ef_ok": ef_ok,
                    "inv_ok": inv_ok,
                    "eval_ok": eval_ok,
                    "grads_ok": grads_ok,
                    "failed_tensors": [n for n in SHORT_NAMES if not tensor_errs[n]["ok"]],
                    "worst_tensor": max(tensor_errs.items(), key=lambda kv: kv[1]["rel"])[0],
                    "analytic_invariants": an_invs,
                    "ref_invariants": _scaling_invariants(ref_grads_cpu, include_inv2=False),
                    "tensor_errs": tensor_errs,
                }

                if not grads_ok:
                    try:
                        cpu_dev = torch.device("cpu")
                        fids_cpu = torch.from_numpy(local_fids_np.astype(np.int64)).to(cpu_dev)
                        sys_cpu = SimpleNamespace(
                            nat=sys_obj.nat,
                            src=sys_obj.src.detach().cpu(),
                            dst=sys_obj.dst.detach().cpu(),
                            pid=sys_obj.pid.detach().cpu(),
                            env=sys_obj.env.detach().cpu(),
                            vec=sys_obj.vec.detach().cpu(),
                            atype_act=sys_obj.atype_act.detach().cpu(),
                            energy=sys_obj.energy.detach().cpu(),
                            force64=sys_obj.force64.detach().cpu(),
                        )
                        state_cpu = SimpleNamespace(
                            type_ids_gpu=self.state.type_ids_gpu.detach().cpu(),
                            eye4=self.state.eye4.detach().cpu(),
                            tri_r=self.state.tri_r,
                            tri_c=self.state.tri_c,
                            tri_sc=self.state.tri_sc.detach().cpu(),
                            b112_sc=self.state.b112_sc.detach().cpu(),
                            mean=self.state.mean.detach().cpu(),
                            inv_std=self.state.inv_std.detach().cpu(),
                            out_bias_act=self.state.out_bias_act.detach().cpu(),
                            t_act=self.state.t_act,
                        )
                        cpu_params = {
                            name: self.optimizer.views[name].detach().cpu().clone().requires_grad_(True)
                            for name in SHORT_NAMES
                        }
                        E_cpu, F_cpu = forward_ef_autograd(sys_cpu, fids_cpu, cpu_params, state_cpu, create_graph=True)
                        loss_cpu, _, _ = compute_ener_loss(
                            E_cpu, F_cpu, sys_cpu.energy[fids_cpu], sys_cpu.force64[fids_cpu],
                            sys_cpu.nat, pref_e, pref_f,
                        )
                        loss_cpu.backward()
                        cpu_check = {}
                        for name in SHORT_NAMES:
                            if not tensor_errs[name]["ok"]:
                                gc = cpu_params[name].grad.detach().to(torch.float64)
                                ga = analytic_grads[name].to(torch.float64)
                                gr = ref_grads_cpu[name].to(torch.float64)
                                dc = max(float(torch.max(torch.abs(gc)).item()), 1.0)
                                an_cpu_rel = float(torch.max(torch.abs(ga - gc)).item()) / dc
                                ref_cpu_rel = float(torch.max(torch.abs(gr - gc)).item()) / dc
                                cpu_check[name] = {
                                    "analytic_vs_cpu_rel": round(an_cpu_rel, 9),
                                    "musa_ref_vs_cpu_rel": round(ref_cpu_rel, 9),
                                }
                                # Strictly reference-disagreement-driven elementwise tolerance (no tensor-wide floor that could hide localized bugs!)
                                elem_cpu_ok = False
                                diff_c = torch.abs(ga - gc)
                                elem_tol = torch.maximum(
                                    torch.full_like(gc, atol),
                                    rtol * torch.abs(gc) + 2.5 * torch.abs(gr - gc),
                                )
                                worst_i = int(torch.argmax(diff_c - elem_tol).item()) if diff_c.numel() > 0 else 0
                                if tensor_finite[name]:
                                    elem_cpu_ok = bool(torch.all(diff_c <= elem_tol).item())
                                cpu_check[name]["worst_elem_idx"] = worst_i
                                cpu_check[name]["worst_ga"] = float(ga.reshape(-1)[worst_i].item()) if ga.numel() > 0 else 0.0
                                cpu_check[name]["worst_gr"] = float(gr.reshape(-1)[worst_i].item()) if gr.numel() > 0 else 0.0
                                cpu_check[name]["worst_gc"] = float(gc.reshape(-1)[worst_i].item()) if gc.numel() > 0 else 0.0
                                cpu_check[name]["worst_tol"] = float(elem_tol.reshape(-1)[worst_i].item()) if elem_tol.numel() > 0 else 0.0
                                same_ref_sign = ((gc > 0.0) & (gr > 0.0)) | ((gc < 0.0) & (gr < 0.0))
                                material_ref = (torch.abs(gc) > 2.0 * atol) | (torch.abs(gr) > 2.0 * atol)
                                no_sign_flip_ok = not bool((same_ref_sign & material_ref & ((ga * gc) <= 0.0)).any().item())
                                cpu_check[name]["no_sign_flip_ok"] = no_sign_flip_ok
                                if (
                                    elem_cpu_ok
                                    and no_sign_flip_ok
                                    and tensor_rel_raw[name] <= 5.0e-5
                                    and an_cpu_rel <= max(3.5e-5, 1.5 * ref_cpu_rel)
                                ):
                                    tensor_errs[name]["ok"] = True
                                    tensor_errs[name]["via_cpu_crosscheck"] = True
                        case_entry["cpu_crosscheck"] = cpu_check
                        grads_ok = all(bool(tensor_errs[n]["ok"]) for n in SHORT_NAMES)
                        case_ok = ef_ok and inv_ok and eval_ok and grads_ok and standalone_parity_ok
                        case_entry["grads_ok"] = grads_ok
                        case_entry["failed_tensors"] = [n for n in SHORT_NAMES if not tensor_errs[n]["ok"]]
                        case_entry["passed"] = case_ok
                    except Exception as exc_cpu:
                        case_entry["cpu_crosscheck_error"] = str(exc_cpu)

                if not case_ok:
                    all_passed = False

                per_slot_reports.append(case_entry)

        # 2) Test 1-step, K-step multi-step replay, and sticky nonfinite skip
        graph_step_report: Dict[str, Any] = {"tested": False, "passed": True}
        multi_step_report: Dict[str, Any] = {
            "tested": False,
            "passed": True,
            "k": self.multi_step_k,
            "requested_k": self._requested_multi_step_k,
            "use_persistent": self.use_persistent,
            "used_multi_graph": bool(len(self.slots) == 1 and self.slots[0].graph_multi is not None),
            "multi_capture_error": self.multi_capture_error,
        }
        nonfinite_report: Dict[str, Any] = {"tested": False, "passed": True}

        if len(self.trn_sys_ids) > 0:
            saved_p = self.optimizer.flat_p.detach().clone()
            saved_m = self.optimizer.flat_m.detach().clone()
            saved_v = self.optimizer.flat_v.detach().clone()
            saved_s = self.optimizer.step_idx_gpu.detach().clone()
            saved_nf = self.optimizer.nonfinite_flag_gpu.detach().clone()

            def _run_phase_a_steps(n_steps: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                self.optimizer.flat_p.copy_(saved_p)
                self.optimizer.flat_m.copy_(saved_m)
                self.optimizer.flat_v.copy_(saved_v)
                self.optimizer.step_idx_gpu.zero_()
                self.optimizer.flat_g.zero_()
                self.optimizer.nonfinite_flag_gpu.zero_()
                for s_i in range(n_steps):
                    sid_i = int(self.trn_sys_ids[s_i])
                    sys_i = self.dataset.train_systems[sid_i]
                    fids_i = torch.from_numpy(self.trn_frame_ids_list[s_i].astype(np.int64)).to(dev)
                    pe_i = float(self.pref_e_sched_gpu[s_i].item())
                    pf_i = float(self.pref_f_sched_gpu[s_i].item())
                    ref_pi = {
                        name: self.optimizer.views[name].detach().clone().requires_grad_(True)
                        for name in SHORT_NAMES
                    }
                    Ei, Fi = forward_ef_autograd(sys_i, fids_i, ref_pi, self.state, create_graph=True)
                    loss_i, _, _ = compute_ener_loss(
                        Ei, Fi, sys_i.energy[fids_i], sys_i.force64[fids_i], sys_i.nat, pe_i, pf_i
                    )
                    loss_i.backward()
                    self.optimizer.copy_grads_from_params([ref_pi[n] for n in SHORT_NAMES])
                    self.optimizer.step_triton(zero_grad=True, inc_step=True)
                _sync_device(dev)
                return (
                    self.optimizer.flat_p.detach().cpu().clone(),
                    self.optimizer.flat_m.detach().cpu().clone(),
                    self.optimizer.flat_v.detach().cpu().clone(),
                )

            try:
                # 2a) 1-step check
                self.optimizer.flat_p.copy_(saved_p)
                self.optimizer.flat_m.copy_(saved_m)
                self.optimizer.flat_v.copy_(saved_v)
                self.optimizer.step_idx_gpu.zero_()
                self.optimizer.flat_g.zero_()
                self.optimizer.nonfinite_flag_gpu.zero_()
                self._init_caches(self.slots[0])
                self.step(0)
                _sync_device(dev)
                p_graph = self.optimizer.flat_p.detach().cpu().clone()
                step_after = int(self.optimizer.step_idx_gpu.item())
                nf_after = int(self.optimizer.nonfinite_flag_gpu.item())

                # Verify K00 post-Adam cache rebuild is 0-ULP bit-exact against F5's inline caches
                pf_after_f5 = self.pf_cache.detach().cpu().clone()
                wt_after_f5 = self.fit_wt.detach().cpu().clone()
                te_after_f5 = self.t_act_emb.detach().cpu().clone()
                self._init_caches(self.slots[0])
                _sync_device(dev)
                k00_vs_f5_bit_exact = (
                    bool(torch.equal(pf_after_f5.view(torch.int32), self.pf_cache.detach().cpu().view(torch.int32)))
                    and bool(torch.equal(wt_after_f5.view(torch.int32), self.fit_wt.detach().cpu().view(torch.int32)))
                    and bool(torch.equal(te_after_f5.view(torch.int32), self.t_act_emb.detach().cpu().view(torch.int32)))
                )

                p_ref, _, _ = _run_phase_a_steps(1)
                p_diff = float(torch.max(torch.abs(p_graph.to(torch.float64) - p_ref.to(torch.float64))).item())
                g_ok = (
                    (step_after == 1)
                    and (nf_after == 0)
                    and k00_vs_f5_bit_exact
                    and bool(torch.isfinite(p_graph).all().item())
                )
                if g_ok:
                    try:
                        torch.testing.assert_close(p_graph, p_ref, atol=1.0e-4, rtol=1.0e-3)
                    except AssertionError:
                        g_ok = False
                step0_slot = self.slots[0] if self.use_merged else self.slots[int(self.trn_sys_ids[0])]
                used_graph_1step = step0_slot.graph_1step is not None
                if (not self.use_persistent) and self._requested_musa_graph and not used_graph_1step:
                    g_ok = False
                if not g_ok:
                    all_passed = False
                graph_step_report = {
                    "tested": True,
                    "passed": g_ok,
                    "use_persistent": self.use_persistent,
                    "persist_grid_ctas": self.persist_grid_ctas,
                    "used_graph": used_graph_1step,
                    "k00_vs_f5_cache_bit_exact": k00_vs_f5_bit_exact,
                    "graph_capture_error": self.graph_capture_error,
                    "multi_capture_error": self.multi_capture_error,
                    "step_after": step_after,
                    "nonfinite_flag": nf_after,
                    "param_max_abs": round(p_diff, 9),
                }

                # 2b) Multi-step 2xK replay check:
                #     (i) Always run 2 consecutive multi-step launches/replays (2*K steps; step_idx clamps cleanly at max_step)
                #         vs 2*K 1-step native launches/replays (0-ULP bit-exact continuity across boundary!)
                #     (ii) 1xK (up to min(K, len(trn_sys_ids), 100)) steps vs Phase A PyTorch autograd (exact parity)
                if (
                    self.multi_step_k > 1
                    and len(self.slots) == 1
                    and (self.use_persistent or self.slots[0].graph_multi is not None)
                ):
                    k_chk = self.multi_step_k
                    n_replays = 2
                    total_k = n_replays * k_chk

                    # Run 2 replays of step_multi(), snapshotting after replay 1 (k_chk steps) and replay 2 (2*k_chk)
                    self.optimizer.flat_p.copy_(saved_p)
                    self.optimizer.flat_m.copy_(saved_m)
                    self.optimizer.flat_v.copy_(saved_v)
                    self.optimizer.step_idx_gpu.zero_()
                    self.optimizer.flat_g.zero_()
                    self.optimizer.nonfinite_flag_gpu.zero_()
                    self._init_caches(self.slots[0])
                    self.step_multi()
                    _sync_device(dev)
                    p_k1 = self.optimizer.flat_p.detach().cpu().clone()
                    m_k1 = self.optimizer.flat_m.detach().cpu().clone()
                    v_k1 = self.optimizer.flat_v.detach().cpu().clone()
                    for _ in range(1, n_replays):
                        self.step_multi()
                    _sync_device(dev)
                    p_multi = self.optimizer.flat_p.detach().cpu().clone()
                    m_multi = self.optimizer.flat_m.detach().cpu().clone()
                    v_multi = self.optimizer.flat_v.detach().cpu().clone()
                    fit_wt_multi = self.fit_wt.detach().cpu().clone()
                    pf_cache_multi = self.pf_cache.detach().cpu().clone()
                    t_emb_multi = self.t_act_emb.detach().cpu().clone()
                    m_step_after = int(self.optimizer.step_idx_gpu.item())
                    m_nf_after = int(self.optimizer.nonfinite_flag_gpu.item())

                    # Compare total_k steps against total_k consecutive 1-step native replays (literal bitwise equality!)
                    self.optimizer.flat_p.copy_(saved_p)
                    self.optimizer.flat_m.copy_(saved_m)
                    self.optimizer.flat_v.copy_(saved_v)
                    self.optimizer.step_idx_gpu.zero_()
                    self.optimizer.flat_g.zero_()
                    self.optimizer.nonfinite_flag_gpu.zero_()
                    self._init_caches(self.slots[0])
                    max_sidx = max(0, len(self.trn_sys_ids) - 1)
                    for s_i in range(total_k):
                        self.step(min(s_i, max_sidx))
                    _sync_device(dev)
                    ref1_step = int(self.optimizer.step_idx_gpu.item())
                    ref1_nf = int(self.optimizer.nonfinite_flag_gpu.item())
                    bit_exact_p = bool(torch.equal(p_multi.view(torch.int32), self.optimizer.flat_p.detach().cpu().view(torch.int32)))
                    bit_exact_m = bool(torch.equal(m_multi.view(torch.int32), self.optimizer.flat_m.detach().cpu().view(torch.int32)))
                    bit_exact_v = bool(torch.equal(v_multi.view(torch.int32), self.optimizer.flat_v.detach().cpu().view(torch.int32)))
                    bit_exact_caches = (
                        bool(torch.isfinite(fit_wt_multi).all().item())
                        and bool(torch.isfinite(pf_cache_multi).all().item())
                        and bool(torch.isfinite(t_emb_multi).all().item())
                        and bool(torch.equal(fit_wt_multi.view(torch.int32), self.fit_wt.detach().cpu().view(torch.int32)))
                        and bool(torch.equal(pf_cache_multi.view(torch.int32), self.pf_cache.detach().cpu().view(torch.int32)))
                        and bool(torch.equal(t_emb_multi.view(torch.int32), self.t_act_emb.detach().cpu().view(torch.int32)))
                    )
                    bit_exact_counters = (m_step_after == ref1_step) and (m_nf_after == ref1_nf)

                    # Compare min(k_chk, len(trn_sys_ids), 100) steps against Phase A PyTorch autograd
                    phase_a_k = min(k_chk, len(self.trn_sys_ids), 100)
                    if phase_a_k == k_chk:
                        p_cmp, m_cmp, v_cmp = p_k1, m_k1, v_k1
                    else:
                        self.optimizer.flat_p.copy_(saved_p)
                        self.optimizer.flat_m.copy_(saved_m)
                        self.optimizer.flat_v.copy_(saved_v)
                        self.optimizer.step_idx_gpu.zero_()
                        self.optimizer.flat_g.zero_()
                        self.optimizer.nonfinite_flag_gpu.zero_()
                        self._init_caches(self.slots[0])
                        for s_i in range(phase_a_k):
                            self.step(s_i)
                        _sync_device(dev)
                        p_cmp = self.optimizer.flat_p.detach().cpu().clone()
                        m_cmp = self.optimizer.flat_m.detach().cpu().clone()
                        v_cmp = self.optimizer.flat_v.detach().cpu().clone()

                    p_mref, m_mref, v_mref = _run_phase_a_steps(phase_a_k)
                    m_diff = float(torch.max(torch.abs(p_cmp.to(torch.float64) - p_mref.to(torch.float64))).item())
                    mom_diff = float(torch.max(torch.abs(m_cmp.to(torch.float64) - m_mref.to(torch.float64))).item())
                    v_diff = float(torch.max(torch.abs(v_cmp.to(torch.float64) - v_mref.to(torch.float64))).item())
                    mom_rel = mom_diff / max(float(torch.max(torch.abs(m_mref.to(torch.float64))).item()), 1.0)
                    v_rel = v_diff / max(float(torch.max(torch.abs(v_mref.to(torch.float64))).item()), 1.0)
                    m_ok = (
                        (m_step_after == total_k)
                        and (m_nf_after == 0)
                        and bit_exact_p
                        and bit_exact_m
                        and bit_exact_v
                        and bit_exact_caches
                        and bit_exact_counters
                        and bool(torch.isfinite(p_multi).all().item())
                        and bool(torch.isfinite(m_multi).all().item())
                        and bool(torch.isfinite(v_multi).all().item())
                    )
                    if m_ok:
                        try:
                            torch.testing.assert_close(p_cmp, p_mref, atol=3.0e-4, rtol=3.0e-3)
                            torch.testing.assert_close(m_cmp, m_mref, atol=5.0e-4, rtol=5.0e-3)
                            torch.testing.assert_close(v_cmp, v_mref, atol=5.0e-4, rtol=5.0e-3)
                        except AssertionError:
                            m_ok = False
                    if not m_ok:
                        all_passed = False
                    multi_step_report = {
                        "tested": True,
                        "passed": m_ok,
                        "k": k_chk,
                        "phase_a_steps": phase_a_k,
                        "requested_k": self._requested_multi_step_k,
                        "use_persistent": self.use_persistent,
                        "used_multi_graph": bool(self.slots[0].graph_multi is not None),
                        "cross_replay_tested": n_replays >= 2,
                        "bit_exact_vs_1step": bit_exact_p and bit_exact_m and bit_exact_v and bit_exact_counters,
                        "bit_exact_caches_vs_1step": bit_exact_caches,
                        "replays": n_replays,
                        "total_steps": total_k,
                        "step_after": m_step_after,
                        "nonfinite_flag": m_nf_after,
                        "param_max_abs": round(m_diff, 9),
                        "m_max_abs": round(mom_diff, 9),
                        "m_max_rel": round(mom_rel, 9),
                        "v_max_abs": round(v_diff, 9),
                        "v_max_rel": round(v_rel, 9),
                    }
                elif self._effective_requested_k > 1:
                    multi_step_report["passed"] = False
                    all_passed = False

                # 2c) Nonfinite guard check: both sticky pre-set flag AND newly-injected NaN gradient
                self.optimizer.flat_p.copy_(saved_p)
                self.optimizer.flat_m.copy_(saved_m)
                self.optimizer.flat_v.copy_(saved_v)
                self.optimizer.step_idx_gpu.zero_()
                self.optimizer.flat_g.zero_()
                self.optimizer.nonfinite_flag_gpu.fill_(1)
                self._init_caches(self.slots[0])
                _sync_device(dev)
                saved_fit_wt = self.fit_wt.detach().clone()
                saved_pf_cache = self.pf_cache.detach().clone()
                saved_t_act_emb = self.t_act_emb.detach().clone()
                self.step(0)
                _sync_device(dev)
                p_nf_delta = float(torch.max(torch.abs(self.optimizer.flat_p - saved_p)).item())
                m_nf_delta = float(torch.max(torch.abs(self.optimizer.flat_m - saved_m)).item())
                v_nf_delta = float(torch.max(torch.abs(self.optimizer.flat_v - saved_v)).item())
                g_nf_max = float(torch.max(torch.abs(self.optimizer.flat_g)).item())
                nf_still = int(self.optimizer.nonfinite_flag_gpu.item())
                sticky_step_after = int(self.optimizer.step_idx_gpu.item())
                sticky_caches_ok = (
                    bool(torch.isfinite(self.fit_wt).all().item())
                    and bool(torch.isfinite(self.pf_cache).all().item())
                    and bool(torch.isfinite(self.t_act_emb).all().item())
                    and bool(torch.equal(self.fit_wt.view(torch.int32), saved_fit_wt.view(torch.int32)))
                    and bool(torch.equal(self.pf_cache.view(torch.int32), saved_pf_cache.view(torch.int32)))
                    and bool(torch.equal(self.t_act_emb.view(torch.int32), saved_t_act_emb.view(torch.int32)))
                )
                sticky_cache_delta = (
                    0.0
                    if sticky_caches_ok
                    else max(
                        float(torch.max(torch.abs(self.fit_wt - saved_fit_wt)).item()),
                        float(torch.max(torch.abs(self.pf_cache - saved_pf_cache)).item()),
                        float(torch.max(torch.abs(self.t_act_emb - saved_t_act_emb)).item()),
                    )
                )

                # Newly-injected NaN gradient via NaN pref_e with nonfinite_flag starting at 0
                slot0 = self.slots[0]
                nan_t = torch.tensor([float("nan")], dtype=torch.float32, device=dev).contiguous()
                nan_desc = slot0.desc_gpu.detach().clone()
                nan_desc[TD_PREF_E_SCHED] = int(np.uint64(nan_t.data_ptr()).view(np.int64))
                self.optimizer.flat_p.copy_(saved_p)
                self.optimizer.flat_m.copy_(saved_m)
                self.optimizer.flat_v.copy_(saved_v)
                self.optimizer.step_idx_gpu.zero_()
                self.optimizer.flat_g.zero_()
                self.optimizer.nonfinite_flag_gpu.zero_()
                slot0.batch_fids.zero_()
                self._init_caches(slot0)
                _sync_device(dev)
                saved_fit_wt2 = self.fit_wt.detach().clone()
                saved_pf_cache2 = self.pf_cache.detach().clone()
                saved_t_act_emb2 = self.t_act_emb.detach().clone()
                self._call_active_raw(
                    slot0,
                    desc_tensor=nan_desc,
                    load_sched=False,
                    run_adam=True,
                    save_fpred=False,
                    zero_grad=True,
                    inc_step=True,
                    steps=1,
                )
                _sync_device(dev)
                new_p_delta = float(torch.max(torch.abs(self.optimizer.flat_p - saved_p)).item())
                new_m_delta = float(torch.max(torch.abs(self.optimizer.flat_m - saved_m)).item())
                new_v_delta = float(torch.max(torch.abs(self.optimizer.flat_v - saved_v)).item())
                new_g_max = float(torch.max(torch.abs(self.optimizer.flat_g)).item())
                new_nf_flag = int(self.optimizer.nonfinite_flag_gpu.item())
                new_step_after = int(self.optimizer.step_idx_gpu.item())
                new_caches_ok = (
                    bool(torch.isfinite(self.fit_wt).all().item())
                    and bool(torch.isfinite(self.pf_cache).all().item())
                    and bool(torch.isfinite(self.t_act_emb).all().item())
                    and bool(torch.equal(self.fit_wt.view(torch.int32), saved_fit_wt2.view(torch.int32)))
                    and bool(torch.equal(self.pf_cache.view(torch.int32), saved_pf_cache2.view(torch.int32)))
                    and bool(torch.equal(self.t_act_emb.view(torch.int32), saved_t_act_emb2.view(torch.int32)))
                )
                new_cache_delta = (
                    0.0
                    if new_caches_ok
                    else max(
                        float(torch.max(torch.abs(self.fit_wt - saved_fit_wt2)).item()),
                        float(torch.max(torch.abs(self.pf_cache - saved_pf_cache2)).item()),
                        float(torch.max(torch.abs(self.t_act_emb - saved_t_act_emb2)).item()),
                    )
                )

                pb_nf_ok = True
                if self.use_v5 and self.v5_f45_mode == "pb":
                    pb_h = self.pb_state[:2].detach().cpu().tolist()
                    pb_nf_ok = (pb_h[0] == 0) and (pb_h[1] == 0)
                nf_ok = (
                    (p_nf_delta == 0.0)
                    and (m_nf_delta == 0.0)
                    and (v_nf_delta == 0.0)
                    and (g_nf_max == 0.0)
                    and (nf_still == 1)
                    and (sticky_step_after == 1)
                    and sticky_caches_ok
                    and (new_p_delta == 0.0)
                    and (new_m_delta == 0.0)
                    and (new_v_delta == 0.0)
                    and (new_g_max == 0.0)
                    and (new_nf_flag == 1)
                    and (new_step_after == 1)
                    and new_caches_ok
                    and pb_nf_ok
                )
                if not nf_ok:
                    all_passed = False
                nonfinite_report = {
                    "tested": True,
                    "passed": nf_ok,
                    "sticky_param_delta": p_nf_delta,
                    "sticky_cache_delta": sticky_cache_delta,
                    "sticky_step_after": sticky_step_after,
                    "sticky_flag": nf_still,
                    "injected_nan_param_delta": new_p_delta,
                    "injected_nan_cache_delta": new_cache_delta,
                    "injected_nan_grad_max": new_g_max,
                    "injected_nan_step_after": new_step_after,
                    "injected_nan_flag": new_nf_flag,
                }
            finally:
                self.optimizer.flat_p.copy_(saved_p)
                self.optimizer.flat_m.copy_(saved_m)
                self.optimizer.flat_v.copy_(saved_v)
                self.optimizer.step_idx_gpu.copy_(saved_s)
                self.optimizer.nonfinite_flag_gpu.copy_(saved_nf)
                self.optimizer.flat_g.zero_()
                self._init_caches(self.slots[0])
                _sync_device(dev)

        self.optimizer.zero_grad()
        return {
            "passed": all_passed,
            "backend": "native",
            "abi_version": DPA4C_TRAIN_ABI_VERSION,
            "use_v5": self.use_v5,
            "v5_f45_mode": self.v5_f45_mode,
            "v5_pb_split": self.v5_pb_split,
            "v5_fit_mode": self.v5_fit_mode,
            "v5_f3b4_blk": self.v5_f3b4_blk,
            "v5_small_fuse": self.v5_small_fuse,
            "v5_inline_rad": self.v5_inline_rad,
            "v5_blk_mode": self.v5_blk_mode,
            "v5_atom_split": self.v5_atom_split,
            "v5_a08_768": self.v5_a08_768,
            "v5_mix_f3b4": self.v5_mix_f3b4,
            "v5_rad_ctas": self.v5_rad_ctas,
            "v5_skip_inact_te": self.v5_skip_inact_te,
            "v5_max_grp_cnt": self.v5_max_grp_cnt,
            "use_persistent": self.use_persistent,
            "persist_max_ctas": self.persist_max_ctas,
            "persist_grid_ctas": self.persist_grid_ctas,
            "persist_diag": self.persist_diag,
            "fuse_f3": self.fuse_f3,
            "k11_split": self.k11_split,
            "fit_sn": self.fit_sn,
            "fit_warps_override": self.fit_warps_override,
            "multi_step_k": self.multi_step_k,
            "graph_captured": self.graph_captured,
            "k00_vs_f5_cache_bit_exact": graph_step_report.get("k00_vs_f5_cache_bit_exact"),
            "max_abs": round(max_abs_overall, 9),
            "max_rel": round(max_rel_overall, 9),
            "graph_step0_check": graph_step_report,
            "multi_step_check": multi_step_report,
            "nonfinite_guard_check": nonfinite_report,
            "cases": per_slot_reports,
        }

    def _launch_single_raw(
        self,
        slot: _NativeSlot,
        kfn_id: int,
        grid_x: int,
        block_x: int,
        mode: int,
        stream_ptr: int,
    ) -> None:
        rc = int(
            self._lib.dpa4c_train_launch_single(
                int(kfn_id),
                ctypes.c_void_p(slot.desc_gpu.data_ptr()),
                int(slot.N),
                int(slot.nat),
                int(slot.emax),
                int(slot.B),
                int(self.t_act),
                int(mode),
                ctypes.c_uint(int(grid_x)),
                ctypes.c_uint(int(block_x)),
                ctypes.c_void_p(stream_ptr),
            )
        )
        if rc != 0:
            err = self._lib.dpa4c_train_last_error().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"dpa4c_train_launch_single(kfn={kfn_id}, gx={grid_x}, bx={block_x}) failed (rc={rc}): {err}"
            )

    def profile_step_kernels(
        self,
        n_steps: int = 40,
        *,
        warmup: int = 5,
        slot_id: int = 0,
        force_v4: bool = False,
    ) -> Dict[str, Any]:
        """Measure per-kernel GPU execution time (median/p90 us) via `dpa4c_train_launch_single` + MUSA Events."""
        dev = self.device
        slot = self.slots[int(slot_id)]
        mode = self._build_step_mode(slot, force_v4=force_v4)
        seq, tail = self._get_step_kernel_sequence(slot, mode)

        saved_p = self.optimizer.flat_p.detach().clone()
        saved_m = self.optimizer.flat_m.detach().clone()
        saved_v = self.optimizer.flat_v.detach().clone()
        saved_s = self.optimizer.step_idx_gpu.detach().clone()
        saved_nf = self.optimizer.nonfinite_flag_gpu.detach().clone()

        def _restore() -> None:
            self.optimizer.flat_p.copy_(saved_p)
            self.optimizer.flat_m.copy_(saved_m)
            self.optimizer.flat_v.copy_(saved_v)
            self.optimizer.step_idx_gpu.copy_(saved_s)
            self.optimizer.nonfinite_flag_gpu.copy_(saved_nf)
            self.optimizer.flat_g.zero_()
            self._init_caches(self.slots[0])

        samples: Dict[str, List[float]] = {name: [] for name, _, _, _ in seq}
        if tail is not None:
            samples[tail[0]] = []
        meta: Dict[str, Tuple[int, int, int]] = {name: (kfn_id, gx, bx) for name, kfn_id, gx, bx in seq}
        if tail is not None:
            meta[tail[0]] = (tail[1], tail[2], tail[3])

        try:
            _restore()
            _sync_device(dev)
            with torch.musa.device(dev):
                stream_ptr = _current_stream_ptr(dev)
                for _ in range(max(1, int(warmup))):
                    for _, kfn_id, gx, bx in seq:
                        self._launch_single_raw(slot, kfn_id, gx, bx, mode, stream_ptr)
                if tail is not None:
                    self._launch_single_raw(slot, tail[1], tail[2], tail[3], mode, stream_ptr)
                _sync_device(dev)

                ev_pairs: List[Tuple[str, Any, Any]] = []
                for _ in range(max(1, int(n_steps))):
                    for name, kfn_id, gx, bx in seq:
                        ev0 = torch.musa.Event(enable_timing=True)
                        ev1 = torch.musa.Event(enable_timing=True)
                        ev0.record()
                        self._launch_single_raw(slot, kfn_id, gx, bx, mode, stream_ptr)
                        ev1.record()
                        ev_pairs.append((name, ev0, ev1))
                if tail is not None:
                    tname, tkfn, tgx, tbx = tail
                    ev0 = torch.musa.Event(enable_timing=True)
                    ev1 = torch.musa.Event(enable_timing=True)
                    ev0.record()
                    self._launch_single_raw(slot, tkfn, tgx, tbx, mode, stream_ptr)
                    ev1.record()
                    ev_pairs.append((tname, ev0, ev1))
                _sync_device(dev)
                for name, ev0, ev1 in ev_pairs:
                    samples[name].append(float(ev0.elapsed_time(ev1)) * 1000.0)
        finally:
            _sync_device(dev)
            _restore()
            _sync_device(dev)

        k_out: Dict[str, Dict[str, Any]] = {}
        sum_med = 0.0
        for name, vals in samples.items():
            arr = np.asarray(vals, dtype=np.float64)
            med = float(np.median(arr)) if arr.size else 0.0
            p90 = float(np.percentile(arr, 90)) if arr.size else 0.0
            mean = float(np.mean(arr)) if arr.size else 0.0
            kfn_id, gx, bx = meta[name]
            k_out[name] = {
                "kfn_id": kfn_id,
                "grid_x": gx,
                "block_x": bx,
                "median_us": round(med, 3),
                "p90_us": round(p90, 3),
                "mean_us": round(mean, 3),
            }
            if tail is None or name != tail[0]:
                sum_med += med
        return {
            "abi_version": DPA4C_TRAIN_ABI_VERSION,
            "fit_mode": "v4_forced" if force_v4 else self.fit_mode,
            "slot_id": int(slot_id),
            "N": int(slot.N),
            "B": int(slot.B),
            "n_steps": int(n_steps),
            "sum_median_us": round(sum_med, 3),
            "kernels": k_out,
        }

    def profile_graph_prefixes(
        self,
        k_steps: int = 50,
        *,
        repeats: int = 15,
        warmup: int = 3,
        slot_id: int = 0,
        force_v4: bool = False,
    ) -> Dict[str, Any]:
        """Measure true captured `MUSAGraph` prefix timings (`empty`, `p1..pM`) & exact frame-consistent deltas.

        All additive prefixes (`p1..pM`) run with `load_sched=False, inc_step=False` on a pinned deterministic
        frame (`frame_sched[0]`) so every prefix executes the exact same workload (fixing heterogeneous-frame
        partial-vs-full skew). A separate full-step `mixed_full_step` graph runs with `load_sched=True, inc_step=True`
        matching production E2E mixed-frame training.
        """
        dev = self.device
        slot = self.slots[int(slot_id)]
        k_n = max(1, int(k_steps))
        n_rep = max(1, int(repeats))
        n_warm = max(1, int(warmup))
        pinned_mode = self._build_step_mode(slot, load_sched=False, inc_step=False, force_v4=force_v4)
        mixed_mode = self._build_step_mode(slot, load_sched=True, inc_step=True, force_v4=force_v4)
        seq, tail = self._get_step_kernel_sequence(slot, pinned_mode)

        saved_p = self.optimizer.flat_p.detach().clone()
        saved_m = self.optimizer.flat_m.detach().clone()
        saved_v = self.optimizer.flat_v.detach().clone()
        saved_g = self.optimizer.flat_g.detach().clone()
        saved_s = self.optimizer.step_idx_gpu.detach().clone()
        saved_nf = self.optimizer.nonfinite_flag_gpu.detach().clone()
        saved_fids = slot.batch_fids.detach().clone()

        def _restore() -> None:
            self.optimizer.flat_p.copy_(saved_p)
            self.optimizer.flat_m.copy_(saved_m)
            self.optimizer.flat_v.copy_(saved_v)
            self.optimizer.step_idx_gpu.copy_(saved_s)
            self.optimizer.nonfinite_flag_gpu.copy_(saved_nf)
            self.optimizer.flat_g.zero_()
            self._init_caches(self.slots[0])

        def _pin_frame0() -> None:
            if slot.frame_sched.numel() >= slot.B:
                slot.batch_fids.copy_(slot.frame_sched[0])
            else:
                slot.batch_fids.zero_()

        prefix_results: List[Dict[str, Any]] = []
        mixed_full_res: Optional[Dict[str, Any]] = None
        try:
            _restore()
            _pin_frame0()
            _sync_device(dev)
            with torch.musa.device(dev):
                cap_stream = torch.musa.Stream(device=dev)
                cap_stream.wait_stream(torch.musa.current_stream(dev))
                with torch.musa.stream(cap_stream):
                    self._call_step_raw(slot, load_sched=False, inc_step=False, steps=1, force_v4=force_v4)
                torch.musa.current_stream(dev).wait_stream(cap_stream)
                _sync_device(dev)

                def _time_prefix(label: str, stage_count: int, run_mode: int, pin_f0: bool) -> Dict[str, Any]:
                    _restore()
                    if pin_f0:
                        _pin_frame0()
                    if 0 < stage_count < len(seq):
                        self._call_step_raw(
                            slot,
                            load_sched=False,
                            run_adam=False,
                            zero_grad=False,
                            inc_step=False,
                            steps=1,
                            force_v4=force_v4,
                        )
                    _sync_device(dev)
                    g = torch.musa.MUSAGraph()
                    try:
                        with torch.musa.graph(g, stream=cap_stream):
                            s_ptr = _current_stream_ptr(dev)
                            if stage_count > 0:
                                sub_seq = seq[:stage_count]
                                for _ in range(k_n):
                                    for _, kfn_id, gx, bx in sub_seq:
                                        self._launch_single_raw(slot, kfn_id, gx, bx, run_mode, s_ptr)
                                if stage_count == len(seq) and tail is not None:
                                    self._launch_single_raw(slot, tail[1], tail[2], tail[3], run_mode, s_ptr)
                        for _ in range(n_warm):
                            g.replay()
                        _sync_device(dev)
                        us_list: List[float] = []
                        for _ in range(n_rep):
                            ev0 = torch.musa.Event(enable_timing=True)
                            ev1 = torch.musa.Event(enable_timing=True)
                            ev0.record()
                            g.replay()
                            ev1.record()
                            _sync_device(dev)
                            us_list.append(float(ev0.elapsed_time(ev1)) * 1000.0)
                    finally:
                        del g
                        gc.collect()
                    arr = np.asarray(us_list, dtype=np.float64)
                    med_tot = float(np.median(arr))
                    p90_tot = float(np.percentile(arr, 90))
                    return {
                        "label": label,
                        "stages": [s[0] for s in seq[:stage_count]] + ([tail[0]] if (stage_count == len(seq) and tail is not None) else []),
                        "median_total_us": round(med_tot, 3),
                        "median_us_per_step": round(med_tot / float(k_n), 3),
                        "p90_us_per_step": round(p90_tot / float(k_n), 3),
                    }

                empty_graph_available = True
                try:
                    prefix_results.append(_time_prefix("empty_graph", 0, pinned_mode, True))
                except Exception as exc_empty:
                    empty_graph_available = False
                    prefix_results.append(
                        {
                            "label": "empty_graph",
                            "stages": [],
                            "median_total_us": None,
                            "median_us_per_step": None,
                            "p90_us_per_step": None,
                            "note": f"empty_graph_unsupported: {exc_empty}",
                        }
                    )
                for m in range(1, len(seq) + 1):
                    prefix_results.append(_time_prefix(f"p{m}_{seq[m - 1][0]}", m, pinned_mode, True))
                mixed_full_res = _time_prefix("mixed_full_step", len(seq), mixed_mode, False)
        finally:
            _sync_device(dev)
            _restore()
            self.optimizer.flat_g.copy_(saved_g)
            slot.batch_fids.copy_(saved_fids)
            _sync_device(dev)

        deltas: List[Dict[str, Any]] = []
        for idx in range(1, len(prefix_results)):
            prev_raw = prefix_results[idx - 1]["median_us_per_step"]
            prev_us = 0.0 if prev_raw is None else float(prev_raw)
            cur_us = float(prefix_results[idx]["median_us_per_step"])
            deltas.append(
                {
                    "stage": seq[idx - 1][0],
                    "delta_us_per_step": round(cur_us - prev_us, 3),
                    "cum_us_per_step": round(cur_us, 3),
                }
            )
        return {
            "abi_version": DPA4C_TRAIN_ABI_VERSION,
            "fit_mode": "v4_forced" if force_v4 else self.fit_mode,
            "slot_id": int(slot_id),
            "N": int(slot.N),
            "B": int(slot.B),
            "k_steps": k_n,
            "repeats": n_rep,
            "frame_consistent_prefixes": True,
            "empty_graph_available": empty_graph_available,
            "empty_graph_total_us": prefix_results[0]["median_total_us"],
            "pinned_full_step_median_us": prefix_results[-1]["median_us_per_step"],
            "pinned_full_step_p90_us": prefix_results[-1]["p90_us_per_step"],
            "full_step_median_us": mixed_full_res["median_us_per_step"] if mixed_full_res else prefix_results[-1]["median_us_per_step"],
            "full_step_p90_us": mixed_full_res["p90_us_per_step"] if mixed_full_res else prefix_results[-1]["p90_us_per_step"],
            "prefixes": prefix_results,
            "stage_deltas": deltas,
        }

    def profile_subgroups(
        self,
        k_steps: int = 50,
        *,
        repeats: int = 15,
        warmup: int = 3,
        slot_id: int = 0,
    ) -> Dict[str, Any]:
        """Measure captured `MUSAGraph` CTA-subgroup timings for `F3b4` (`fit_ro` vs `rad_edge`) & `F45_pb` (`fit` vs `rad` vs `cta45`)."""
        if not self.use_v5 or self.v5_small_fuse:
            return {
                "abi_version": DPA4C_TRAIN_ABI_VERSION,
                "fit_mode": self.fit_mode,
                "supported": False,
                "reason": "requires active :v5 non-small_fuse mode",
            }
        dev = self.device
        slot = self.slots[int(slot_id)]
        k_n = max(1, int(k_steps))
        n_rep = max(1, int(repeats))
        n_warm = max(1, int(warmup))
        base_mode = self._build_step_mode(slot, load_sched=False, zero_grad=False, inc_step=False, force_v4=False)
        seq, _ = self._get_step_kernel_sequence(slot, base_mode)
        by_name = {name: (kfn_id, gx, bx) for name, kfn_id, gx, bx in seq}
        f3b4_name = "f3b4_mix_atom_128" if "f3b4_mix_atom_128" in by_name else "f3b4_mix_atom"

        saved_p = self.optimizer.flat_p.detach().clone()
        saved_m = self.optimizer.flat_m.detach().clone()
        saved_v = self.optimizer.flat_v.detach().clone()
        saved_g = self.optimizer.flat_g.detach().clone()
        saved_s = self.optimizer.step_idx_gpu.detach().clone()
        saved_nf = self.optimizer.nonfinite_flag_gpu.detach().clone()
        saved_fids = slot.batch_fids.detach().clone()

        def _restore() -> None:
            self.optimizer.flat_p.copy_(saved_p)
            self.optimizer.flat_m.copy_(saved_m)
            self.optimizer.flat_v.copy_(saved_v)
            self.optimizer.step_idx_gpu.copy_(saved_s)
            self.optimizer.nonfinite_flag_gpu.copy_(saved_nf)
            self.optimizer.flat_g.zero_()
            self._init_caches(self.slots[0])

        def _pin_frame0() -> None:
            if slot.frame_sched.numel() >= slot.B:
                slot.batch_fids.copy_(slot.frame_sched[0])
            else:
                slot.batch_fids.zero_()

        results: Dict[str, Dict[str, Any]] = {}
        try:
            _restore()
            _pin_frame0()
            _sync_device(dev)
            with torch.musa.device(dev):
                cap_stream = torch.musa.Stream(device=dev)
                cap_stream.wait_stream(torch.musa.current_stream(dev))
                with torch.musa.stream(cap_stream):
                    self._call_step_raw(slot, load_sched=False, inc_step=False, steps=1, force_v4=False)
                torch.musa.current_stream(dev).wait_stream(cap_stream)
                _sync_device(dev)

                def _time_kfn(label: str, kfn_id: int, gx: int, bx: int, prof_code: int) -> None:
                    _restore()
                    _pin_frame0()
                    self._call_step_raw(
                        slot,
                        load_sched=False,
                        run_adam=False,
                        zero_grad=False,
                        inc_step=False,
                        steps=1,
                        force_v4=False,
                    )
                    _sync_device(dev)
                    run_mode = (base_mode & ~TR_MODE_V5_PROF_MASK) | ((int(prof_code) << TR_MODE_V5_PROF_SHIFT) & TR_MODE_V5_PROF_MASK)
                    g = torch.musa.MUSAGraph()
                    try:
                        with torch.musa.graph(g, stream=cap_stream):
                            s_ptr = _current_stream_ptr(dev)
                            for _ in range(k_n):
                                self._launch_single_raw(slot, kfn_id, gx, bx, run_mode, s_ptr)
                        for _ in range(n_warm):
                            g.replay()
                        _sync_device(dev)
                        us_list: List[float] = []
                        for _ in range(n_rep):
                            ev0 = torch.musa.Event(enable_timing=True)
                            ev1 = torch.musa.Event(enable_timing=True)
                            ev0.record()
                            g.replay()
                            ev1.record()
                            _sync_device(dev)
                            us_list.append(float(ev0.elapsed_time(ev1)) * 1000.0)
                    finally:
                        del g
                        gc.collect()
                    arr = np.asarray(us_list, dtype=np.float64)
                    results[label] = {
                        "kfn_id": int(kfn_id),
                        "grid_x": int(gx),
                        "block_x": int(bx),
                        "prof_code": int(prof_code),
                        "median_us_per_step": round(float(np.median(arr)) / float(k_n), 3),
                        "p90_us_per_step": round(float(np.percentile(arr, 90)) / float(k_n), 3),
                    }

                if f3b4_name in by_name:
                    k_id, gx, bx = by_name[f3b4_name]
                    _time_kfn("f3b4_full", k_id, gx, bx, TR_V5_PROF_NONE)
                    _time_kfn("f3b4_fit_ro_only", k_id, gx, bx, TR_V5_PROF_F3B4_FIT)
                    _time_kfn("f3b4_rad_edge_only", k_id, gx, bx, TR_V5_PROF_F3B4_RAD)
                if "f45_pb_split" in by_name:
                    k_id, gx, bx = by_name["f45_pb_split"]
                    _time_kfn("f45_pb_split_full", k_id, gx, bx, TR_V5_PROF_NONE)
                    _time_kfn("f45_pb_split_fit_adam_only", k_id, gx, bx, TR_V5_PROF_F45_FIT)
                    _time_kfn("f45_pb_split_rad_red_only", k_id, gx, bx, TR_V5_PROF_F45_RAD)
                    _time_kfn("f45_pb_split_pf_te_only", k_id, gx, bx, TR_V5_PROF_F45_PF_TE)
                    if "pf_cache_dst" in by_name:
                        pk_id, pgx, pbx = by_name["pf_cache_dst"]
                        _time_kfn("pf_cache_dst_only", pk_id, pgx, pbx, TR_V5_PROF_NONE)
                elif "f45_pb" in by_name:
                    k_id, gx, bx = by_name["f45_pb"]
                    _time_kfn("f45_pb_full", k_id, gx, bx, TR_V5_PROF_NONE)
                    _time_kfn("f45_pb_fit_adam_only", k_id, gx, bx, TR_V5_PROF_F45_FIT)
                    _time_kfn("f45_pb_rad_red_only", k_id, gx, bx, TR_V5_PROF_F45_RAD)
                    _time_kfn("f45_pb_cta45_pf_te_only", k_id, gx, bx, TR_V5_PROF_F45_PF_TE)
        finally:
            _sync_device(dev)
            _restore()
            self.optimizer.flat_g.copy_(saved_g)
            slot.batch_fids.copy_(saved_fids)
            _sync_device(dev)

        return {
            "abi_version": DPA4C_TRAIN_ABI_VERSION,
            "fit_mode": self.fit_mode,
            "supported": True,
            "slot_id": int(slot_id),
            "N": int(slot.N),
            "B": int(slot.B),
            "k_steps": k_n,
            "repeats": n_rep,
            "subgroups": results,
        }

    def verify_visibility_stress(
        self,
        n_steps: int = 10000,
        *,
        check_every: int = 2000,
        ref_steps: int = 200,
        atol: float = 3.0e-4,
        rtol: float = 3.0e-3,
        full_rtol: float = 2.0e-2,
    ) -> Dict[str, Any]:
        """Uninterrupted 10,000-step visibility stress test against independent sequential `:v4` reference (p, m, v) + 2x repeatability."""
        dev = self.device
        total_n = max(1, int(n_steps))
        stride = max(1, int(check_every))
        n_ref = min(total_n, max(1, int(ref_steps)))
        max_sidx = max(0, len(self.trn_sys_ids) - 1)

        saved_p = self.optimizer.flat_p.detach().clone()
        saved_m = self.optimizer.flat_m.detach().clone()
        saved_v = self.optimizer.flat_v.detach().clone()
        saved_s = self.optimizer.step_idx_gpu.detach().clone()
        saved_nf = self.optimizer.nonfinite_flag_gpu.detach().clone()

        def _reset_zero() -> None:
            self.optimizer.flat_p.copy_(saved_p)
            self.optimizer.flat_m.copy_(saved_m)
            self.optimizer.flat_v.copy_(saved_v)
            self.optimizer.step_idx_gpu.zero_()
            self.optimizer.flat_g.zero_()
            self.optimizer.nonfinite_flag_gpu.zero_()
            self._init_caches(self.slots[0])

        def _restore_orig() -> None:
            self.optimizer.flat_p.copy_(saved_p)
            self.optimizer.flat_m.copy_(saved_m)
            self.optimizer.flat_v.copy_(saved_v)
            self.optimizer.step_idx_gpu.copy_(saved_s)
            self.optimizer.nonfinite_flag_gpu.copy_(saved_nf)
            self.optimizer.flat_g.zero_()
            self._init_caches(self.slots[0])

        def _run_active_uninterrupted(n_run: int, *, check_interval: int) -> Tuple[List[Dict[str, Any]], int, Dict[str, torch.Tensor]]:
            """Run `n_run` uninterrupted steps with ZERO mid-run cache/barrier resets; read-only status checks every `check_interval`."""
            _reset_zero()
            _sync_device(dev)
            done = 0
            errs = 0
            ckpts: List[Dict[str, Any]] = []
            while done < n_run:
                target = min(n_run, done + check_interval)
                while done < target:
                    if self.can_multi_step(done, target):
                        done += self.step_multi()
                    else:
                        self.step(min(done, max_sidx))
                        done += 1
                _sync_device(dev)
                nf = int(self.optimizer.nonfinite_flag_gpu.item())
                st = int(self.optimizer.step_idx_gpu.item())
                p_fin = bool(torch.isfinite(self.optimizer.flat_p).all().item())
                m_fin = bool(torch.isfinite(self.optimizer.flat_m).all().item())
                v_fin = bool(torch.isfinite(self.optimizer.flat_v).all().item())
                pb_ok = True
                if self.use_v5 and self.v5_f45_mode == "pb":
                    pb_host = self.pb_state[:2].detach().cpu().tolist()
                    pb_ok = (pb_host[0] == 0) and (pb_host[1] == 0)
                ok = (nf == 0) and (st == done) and p_fin and m_fin and v_fin and pb_ok
                if not ok:
                    errs += 1
                ckpts.append(
                    {
                        "step": done,
                        "ok": ok,
                        "nf": nf,
                        "gpu_step": st,
                        "finite": p_fin and m_fin and v_fin,
                        "pb_canonical": pb_ok,
                    }
                )
            # Snapshot state BEFORE final end-of-run K00 cache verification (zero mid-run barrier resets!)
            snap = {
                "flat_p": self.optimizer.flat_p.detach().cpu().clone(),
                "flat_m": self.optimizer.flat_m.detach().cpu().clone(),
                "flat_v": self.optimizer.flat_v.detach().cpu().clone(),
                "fit_wt": self.fit_wt.detach().cpu().clone(),
                "pf_cache": self.pf_cache.detach().cpu().clone(),
                "t_act_emb": self.t_act_emb.detach().cpu().clone(),
            }
            self._init_caches(self.slots[0])
            _sync_device(dev)
            final_cache_ok = (
                bool(torch.equal(snap["fit_wt"].view(torch.int32), self.fit_wt.detach().cpu().view(torch.int32)))
                and bool(torch.equal(snap["pf_cache"].view(torch.int32), self.pf_cache.detach().cpu().view(torch.int32)))
                and bool(torch.equal(snap["t_act_emb"].view(torch.int32), self.t_act_emb.detach().cpu().view(torch.int32)))
            )
            if not final_cache_ok:
                errs += 1
            if ckpts:
                ckpts[-1]["final_cache_bit_exact"] = final_cache_ok
                ckpts[-1]["ok"] = bool(ckpts[-1]["ok"] and final_cache_ok)
            return ckpts, errs, snap

        def _run_seq_v4_ref(n_run: int, *, snap_at: Optional[int] = None) -> Tuple[Optional[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]:
            """Independent sequential `:v4` reference (zero barriers, zero dual-bank) capturing `p, m, v`."""
            _reset_zero()
            _sync_device(dev)
            mid_snap: Optional[Dict[str, torch.Tensor]] = None
            for s_i in range(n_run):
                slot_i = self.slots[0] if self.use_merged else self.slots[int(self.trn_sys_ids[min(s_i, max_sidx)])]
                self._call_step_raw(slot_i, steps=1, force_v4=True)
                if snap_at is not None and (s_i + 1) == snap_at:
                    _sync_device(dev)
                    mid_snap = {
                        "flat_p": self.optimizer.flat_p.detach().cpu().clone(),
                        "flat_m": self.optimizer.flat_m.detach().cpu().clone(),
                        "flat_v": self.optimizer.flat_v.detach().cpu().clone(),
                    }
            _sync_device(dev)
            end_snap = {
                "flat_p": self.optimizer.flat_p.detach().cpu().clone(),
                "flat_m": self.optimizer.flat_m.detach().cpu().clone(),
                "flat_v": self.optimizer.flat_v.detach().cpu().clone(),
            }
            return mid_snap, end_snap

        def _compare_pmv(
            act: Dict[str, torch.Tensor],
            ref: Dict[str, torch.Tensor],
            a_tol: float,
            r_tol: float,
        ) -> Tuple[bool, Dict[str, float]]:
            ok_all = True
            metrics: Dict[str, float] = {}
            for k_t in ("flat_p", "flat_m", "flat_v"):
                ta = act[k_t].to(torch.float64)
                tr = ref[k_t].to(torch.float64)
                fin = bool(torch.isfinite(ta).all().item()) and bool(torch.isfinite(tr).all().item())
                diff = torch.abs(ta - tr)
                m_abs = float(torch.max(diff).item())
                m_rel = m_abs / max(float(torch.max(torch.abs(tr)).item()), 1.0)
                metrics[f"{k_t}_max_abs"] = round(m_abs, 9)
                metrics[f"{k_t}_max_rel"] = round(m_rel, 9)
                if not fin:
                    ok_all = False
                else:
                    try:
                        torch.testing.assert_close(act[k_t], ref[k_t], atol=a_tol, rtol=r_tol)
                    except AssertionError:
                        ok_all = False
            return ok_all, metrics

        vis_errs = 0
        ref_short_ok = True
        ref_short_metrics: Dict[str, float] = {}
        ref_full_ok = True
        ref_full_metrics: Dict[str, float] = {}
        repeat_diff_elems = 0
        repeat_max_abs = 0.0
        run1_ckpts: List[Dict[str, Any]] = []
        run2_ckpts: List[Dict[str, Any]] = []

        try:
            # 1. Independent sequential `:v4` reference over BOTH `n_ref` and full `total_n` steps (`p, m, v`)
            v4_mid, v4_full = _run_seq_v4_ref(total_n, snap_at=(n_ref if n_ref < total_n else None))
            if v4_mid is None:
                v4_mid = v4_full

            # 2. Short strict `n_ref`-step parity check vs `:v4` (`p, m, v`)
            if n_ref < total_n:
                _, r_errs, snap_act_short = _run_active_uninterrupted(n_ref, check_interval=n_ref)
                vis_errs += r_errs
                ref_short_ok, ref_short_metrics = _compare_pmv(snap_act_short, v4_mid, atol, rtol)
                if not ref_short_ok:
                    vis_errs += 1

            # 3. Full uninterrupted `total_n`-step runs #1 and #2 (zero mid-run barrier/cache resets!)
            run1_ckpts, errs1, snap1 = _run_active_uninterrupted(total_n, check_interval=stride)
            run2_ckpts, errs2, snap2 = _run_active_uninterrupted(total_n, check_interval=stride)
            vis_errs += errs1 + errs2

            if n_ref >= total_n:
                ref_short_ok, ref_short_metrics = _compare_pmv(snap1, v4_full, atol, rtol)
                if not ref_short_ok:
                    vis_errs += 1

            # 4. Full `total_n`-step independent sequential `:v4` parity check (`p, m, v`)
            ref_full_ok, ref_full_metrics = _compare_pmv(snap1, v4_full, max(atol, 5.0e-3), full_rtol)
            if not ref_full_ok:
                vis_errs += 1

            # 5. 0-ULP bitwise repeatability across both uninterrupted `total_n`-step runs
            for key in ("flat_p", "flat_m", "flat_v", "fit_wt", "pf_cache", "t_act_emb"):
                t1 = snap1[key]
                t2 = snap2[key]
                neq = int((t1.view(torch.int32) != t2.view(torch.int32)).sum().item())
                repeat_diff_elems += neq
                if key == "flat_p":
                    repeat_max_abs = float(torch.max(torch.abs(t1.to(torch.float64) - t2.to(torch.float64))).item())
            if repeat_diff_elems > 0:
                vis_errs += repeat_diff_elems
        finally:
            _sync_device(dev)
            _restore_orig()
            _sync_device(dev)

        return {
            "passed": vis_errs == 0,
            "vis_errs": int(vis_errs),
            "abi_version": DPA4C_TRAIN_ABI_VERSION,
            "fit_mode": self.fit_mode,
            "n_steps": total_n,
            "check_every": stride,
            "ref_steps": n_ref,
            "ref_parity_ok": bool(ref_short_ok and ref_full_ok),
            "ref_short_ok": ref_short_ok,
            "ref_short_metrics": ref_short_metrics,
            "ref_full_ok": ref_full_ok,
            "ref_full_metrics": ref_full_metrics,
            "ref_max_abs": ref_short_metrics.get("flat_p_max_abs", 0.0),
            "ref_max_rel": ref_short_metrics.get("flat_p_max_rel", 0.0),
            "repeat_bit_exact": repeat_diff_elems == 0,
            "repeat_diff_elems": int(repeat_diff_elems),
            "repeat_max_abs": round(repeat_max_abs, 9),
            "run1_checkpoints": run1_ckpts,
            "run2_checkpoints": run2_ckpts,
        }

"""Native MTT S5000 (PH1 / mp_31) MUSA C++ backend for DPA4C Nano inference & fused BAOAB.

Loads the precompiled device-only `dpa4c_kernels.mubin` (MTGPU `mp_31` `ET_DYN` ELF) via the
pure-C11 MUSA Driver API launcher `libdpa4c_driver.so` (`libmusa.so`: `muModuleLoadData` /
`muModuleGetFunction` / `muLaunchKernel` — zero `libmusart.so` dependency, identical to Triton
3.6.0's proven Driver API path on `T4-r4`).

The 220 v6 kernels retain their 43-slot GPU descriptor. The 138-kernel companion
image also takes direct pointers from a host table bound before graph capture.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import operator
import os
import shutil
import struct
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from .router import _K2_MODE_ALIASES, _V7_K2_MODES, v7_spline_route
from .weights import ActiveTypeTables, DPA4CWeights

_SRC_DIR = Path(__file__).resolve().parent / "cand_musa_src"
_SRC_FILE = _SRC_DIR / "dpa4c_kernels.mu"
_V7_SRC_FILE = _SRC_DIR / "dpa4c_v7_kernels.mu"
_V10_SRC_FILE = _SRC_DIR / "dpa4c_v10_kernels.mu"
_W19_SRC_FILE = _SRC_DIR / "dpa4c_v10_w19_kernels.mu"
_W22_SRC_FILE = _SRC_DIR / "dpa4c_v10_w22_kernels.mu"
_V11_SRC_FILE = _SRC_DIR / "dpa4c_v11_kernels.mu"
_W29_SRC_FILE = _SRC_DIR / "dpa4c_v11_w29_kernels.mu"
_K2V14_SRC_FILE = _SRC_DIR / "dpa4c_v12_k2_v14.mu"
_LTIER_SRC_FILE = _SRC_DIR / "dpa4c_v12_w2_ltier.mu"
_STIER_SRC_FILE = _SRC_DIR / "dpa4c_v12_stier_v14.mu"
_V18_G06_SRC_FILE = _SRC_DIR / "dpa4c_v18_g06.mu"
_V18_LTIER_SRC_FILE = _SRC_DIR / "dpa4c_v18_ltier_x6.mu"
_V19_STIER_SRC_FILE = _SRC_DIR / "dpa4c_v19_stier.mu"
_V19_LM_SRC_FILE = _SRC_DIR / "dpa4c_v19_lm_x6.mu"
_V11_HELPER_GENERATOR = _SRC_DIR / "audit_v7.py"
_MIR_RECOLOR_FILE = _SRC_DIR / "mir_recolor_4bank_v2.py"
_DRV_SRC_FILE = _SRC_DIR / "dpa4c_driver_launcher.c"
_BUILD_SCRIPT = _SRC_DIR / "build_mubin.sh"
_OPT_MUSA_DIR = Path("/opt/dpa-opt/infer_engine/cand_musa_src")
_DESC_COUNT = 43
_ABI_VERSION = 2710
_MAX_JET_EDGES = 8_388_608  # 512 MiB ceiling for [N, CAP, 8, 2] FP32 P4/1TE radial jet cache
_JET_MODES = (1, 2, 3, 4, 6, 7, 8, 9, 10, 11)
_SPLINE_MODES = (12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26)
_ATOMIC_F_MODES = (14, 16, 17, 18, 19)
_EDR_MODES = (17, 19)
_REV_MODES = (23, 24, 25, 26)
_FUSE_RO_FWD_MODES = (24, 25)
_FUSE_RO_BWD_MODES = (25, 26)
_DECOUPLED_FIT_MODES = (50, 56, 58, 62, 66, 68, 74, 76, 78, 80, 82, 84)
_SIMT_RO_MODES = (80, 82, 84)
_DECOUPLED_DS_MODES = (50, 56, 58, 76, 78)
_SPLINE_ELEMS = 1536 * 8 * 4  # 512 coarse [0,6] + 1024 fine [0,1) bins (192 KiB; 48 KiB hot in L1)
_VALID_K2_MODES = (
    1, 2, 3, 4, 6, 8, 12, 16, 18, 20, 24, 28, 32, 34, 36, 38, 40, 42, 44, 46,
    48, 50, 52, 54, 56, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84,
    90, 92, 94, *_V7_K2_MODES.values(),
)


_OWNER4_SHAPES: Dict[str, Tuple[int, int, int]] = {
    "fw0_own4_pk4": (17, 96, 4),
    "fw1_own4_pk4": (25, 96, 4),
    "fw2_own4_pk4": (25, 96, 4),
    "fw2_t_own4_pk4": (25, 96, 4),
    "fw1_t_own4_pk4": (25, 96, 4),
    "fw0_t64_own4_pk4": (25, 64, 4),
}
_OWNER4_FIELDS = tuple(_OWNER4_SHAPES)
_WSK_FIELDS = {
    mode: tuple(name.replace("own4_pk4", layout) for name in _OWNER4_FIELDS)
    for mode, layout in ((102, "o4_wsk4"), (114, "ns12_wsk"), (120, "o4_wsk4"), (122, "o4_wsk4"))
}
_PAIRK_SHAPES: Dict[str, Tuple[int, int, int, int]] = {
    "fw0_pairk": (32, 3, 16, 4),
    "fw1_pairk": (48, 3, 16, 4),
    "fw2_pairk": (48, 3, 16, 4),
    "fw2_t_pairk": (48, 3, 16, 4),
    "fw1_t_pairk": (48, 3, 16, 4),
    "fw0_t64_pairk": (48, 2, 16, 4),
}
_PAIRK_FIELDS = tuple(_PAIRK_SHAPES)


def _s1_work_buf_floats(n: int) -> int:
    chunk_n = min(n, 16384)
    n_w8 = (chunk_n + 7) // 8
    n_w4 = (chunk_n + 3) // 4
    def _a64(x: int) -> int:
        return (x + 63) & ~63
    need_3k = _a64(n_w8 * 384 * 4) + _a64(n_w8 * 128 * 4) + _a64(n_w8 * 128 * 4) + _a64(n_w4 * 56 * 4)
    need_b8 = (2 * ((n + 3) // 4) * 96 * 4) if n <= 16128 else 0
    return max(need_3k, need_b8)


class Dpa4cV7Ptrs(ctypes.Structure):
    """Host-side pointer order matches dpa4c_driver_launcher.c."""

    _fields_ = [(name, ctypes.c_void_p) for name in (
        "scale", "shift", "pairs", "act_nbr", "act_cnt", "err",
        "a1", "a2", "wp2", "b0_type", "fb1", "fb2", "fw3", "out_bias", "red", "g_red", "atom_e",
        "fw0_pk4", "fw1_pk4", "fw2_pk4", "fw2_t_pk4", "fw1_t_pk4", "fw0_t64_pk4",
        "spline_tab", "vir_soa", "geom16", *_OWNER4_FIELDS, "work_buf", *_WSK_FIELDS[114], *_WSK_FIELDS[122],
        *_PAIRK_FIELDS, "pkt9k_tab", "sq_tme_desc", "sq_bias", "sq_scales",
        "v18_nbr_slot", "v18_in_cnt", "v18_local", "v18_mail", "v18_partial_ev",
        "v18_packet", "v18_status",
        "v18_bound_nbr_slot", "v18_bound_in_cnt", "v18_bound_nbr", "v18_md_packet",
        "cub_e42k_s16",
    )] + [("v18_flags", ctypes.c_uint64)]


class Dpa4cV10MD(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in (
        "atype", "nbr", "cnt", "shifts", "desc", "x_ref", "vel", "force",
        "mass", "inv_mass", "sqrt_invm", "perm", "ke_accum", "params", "seed",
        "rng_state", "status", "tape", "nbr_slot", "in_cnt", "local", "mail", "mail_ovf", "nbr_fast",
    )] + [("front_symbol", ctypes.c_char_p)] + [
        (name, ctypes.c_int32) for name in ("n", "t", "cap", "ns", "mode", "capacity")
    ] + [
        (name, ctypes.c_float) for name in ("fb3", "mean0", "meanp")
    ] + [
        ("edge16_k3", ctypes.c_int32), ("w2_flags", ctypes.c_int32),
        ("w2_k3", ctypes.c_char_p), ("w2_gather", ctypes.c_char_p),
        ("x0", ctypes.c_void_p), ("x1", ctypes.c_void_p),
    ]


def _ltier_flags():
    # Snapshot once per binding. Bit 0 = compact sline K1 + E16 K3, bit 1 = bit-exact ctapack_f3 K3.
    v_e16 = os.environ.get("DPA4C_W2_K1_COMPACT", "1")
    if v_e16 not in ("0", "1"):
        raise ValueError("DPA4C_W2_K1_COMPACT must be 0 or 1")
    v_cta = os.environ.get("DPA4C_W2_K3_CTAPACK", "1")
    if v_cta not in ("0", "1"):
        raise ValueError("DPA4C_W2_K3_CTAPACK must be 0 or 1")
    flags = int(v_e16)
    if flags and v_cta == "1":
        flags |= 2
        mode = os.getenv("DPA4C_V15_WSCAN", "pure95")
        if mode not in ("pure95", "chunk", "off"):
            raise ValueError("DPA4C_V15_WSCAN must be pure95, chunk or off")
        flags |= {"pure95": 16, "chunk": 32, "off": 0}[mode]
    return flags


def _stier_flags(ctx: "CandMusaContext", n: int, t: int, cap: int, ns: int, has_x_alt: bool = False) -> int:
    # Geometry-only S-tier BAOAB MD routing (opt-out = "0").
    v_stier = os.environ.get("DPA4C_V14_STIER", "1")
    if v_stier not in ("0", "1"):
        raise ValueError("DPA4C_V14_STIER must be 0 or 1")
    if v_stier == "0" or ctx.v7 is None or ctx.geom16 is None or not (1 <= ns <= 1024 and 1 <= t <= 4):
        return 0
    flags = 0
    if ctx.k2_warps == 96 and ctx.has_fw_p8_coal and 0 < n <= 384 and 0 < cap <= 160:
        flags |= 4
        v_uber = os.environ.get("DPA4C_V15_STIER_UBER", "1")
        if v_uber not in ("0", "1"):
            raise ValueError("DPA4C_V15_STIER_UBER must be 0 or 1")
        if v_uber == "1" and has_x_alt and cap <= 64:
            flags |= 64
    v_a01s = os.environ.get("DPA4C_V14_STIER_A01S", "1")
    if v_a01s not in ("0", "1"):
        raise ValueError("DPA4C_V14_STIER_A01S must be 0 or 1")
    if v_a01s == "1" and ctx.k2_warps == 114 and len(ctx.wsk) == 6 and 0 < cap <= 160:
        flags |= 8
    v_v19 = os.environ.get("DPA4C_V19_STIER", "1")
    if v_v19 not in ("0", "1"):
        raise ValueError("DPA4C_V19_STIER must be 0 or 1")
    if v_v19 == "1" and flags != 0:
        flags |= 256
    return flags


_LIB_LOCK = threading.Lock()
_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_IS_DRIVER_API: bool = False
_LAST_ERROR: Optional[str] = None


def _find_mcc() -> Optional[str]:
    """Locate MUSA C++ compiler (`mcc`), if pre-installed or provided via MUSA_TOOLKIT_ROOT."""
    tk_root = os.environ.get("MUSA_TOOLKIT_ROOT", "").strip()
    candidates = [os.environ.get("DPA4C_MCC", "").strip()]
    if tk_root:
        candidates.append(os.path.join(tk_root, "bin", "mcc"))
        candidates.append(os.path.join(tk_root, "usr", "local", "musa-5.2", "bin", "mcc"))
    candidates.extend([
        "/usr/local/musa/bin/mcc",
        "/usr/local/musa-5.2/bin/mcc",
        shutil.which("mcc") or "",
    ])
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _find_cc() -> Optional[str]:
    """Locate host C11 compiler (preferring T4-r4's `/opt/dpa-fast/triton-cc`)."""
    candidates = [
        os.environ.get("DPA4C_CC", "").strip(),
        "/opt/dpa-fast/triton-cc",
        os.environ.get("CC", "").strip(),
        shutil.which("gcc") or "",
        shutil.which("cc") or "",
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _find_libmusa_hint() -> Optional[str]:
    """Locate host driver's `libmusa.so*` (mirrors T4-r4 `fast_bootstrap.py`)."""
    search_dirs = [
        os.environ.get("TRITON_LIBMUSA_PATH", "").strip(),
        os.path.join(os.environ.get("MUSA_HOME", "").strip(), "lib") if os.environ.get("MUSA_HOME", "").strip() else "",
        "/usr/local/musa/lib",
        "/opt/dpa-fast/triton-musa-home/lib",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
    ]
    for folder in search_dirs:
        if not folder or not os.path.isdir(folder):
            continue
        exact = Path(folder) / "libmusa.so"
        if exact.is_file():
            return str(exact)
        matches = sorted(Path(folder).glob("libmusa.so*"))
        for m in matches:
            if m.is_file():
                return str(m)
    return None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _default_cache_dir() -> Path:
    triton_cache = os.environ.get("TRITON_CACHE_DIR", "").strip()
    if triton_cache:
        return Path(triton_cache) / "dpa4c_musa"
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return Path(f"/tmp/dpa4c_musa_cache_{uid}")


def _find_manifest_for_dir(directory: Path) -> Optional[Path]:
    local_m = directory / "build_manifest.json"
    if local_m.is_file():
        return local_m
    opt_m = _OPT_MUSA_DIR / "build_manifest.json"
    if opt_m.is_file():
        return opt_m
    return None


def _v7_companion_required() -> bool:
    mode = os.environ.get("DPA4C_V7")
    return mode != "0" and (
        mode == "1" or os.environ.get("DPA4C_REQUIRE_V7") == "1"
        or os.environ.get("TRITON_CACHE_FILES") == "0"
    )


def _runtime_build_allowed() -> bool:
    if os.environ.get("DPA4C_RELEASE_OFFLINE") == "1" or os.environ.get("DPA4C_RELEASE_RUNTIME") == "1":
        return False
    return (os.environ.get("DPA4C_ALLOW_RUNTIME_BUILD") == "1"
            and os.environ.get("TRITON_CACHE_FILES") != "0"
            and os.environ.get("DPA4C_RELEASE_MODE") != "1")


def _companion_compatible(directory: Path, meta: Dict[str, Any]) -> bool:
    path = Path(os.environ.get("DPA4C_V7_MUBIN_PATH") or directory / "dpa4c_v7_kernels.mubin")
    if os.environ.get("DPA4C_V7") == "0":
        return True
    if not path.exists():
        return not _v7_companion_required()
    if not path.is_file() or not _is_valid_device_mubin_elf(path):
        return False
    # A separately staged --v7-only build carries its own manifest.
    manifest = path.parent / "build_manifest.json"
    if path.parent != directory and manifest.is_file():
        try:
            meta = json.loads(manifest.read_bytes())
        except (OSError, ValueError):
            return False
    return (
        isinstance(meta, dict)
        and meta.get("abi_version") == _ABI_VERSION
        and meta.get("arch") == "mp_31" and meta.get("desc_count") == _DESC_COUNT
        and meta.get("v7_zero_spill_verified") is True
        and meta.get("v7_mir_verified") is True and meta.get("v7_lso") is True
        and (not _V7_SRC_FILE.is_file()
             or meta.get("dpa4c_v7_kernels_mu_sha256") == _sha256_file(_V7_SRC_FILE))
        and isinstance(meta.get("dpa4c_v10_kernels_mu_sha256"), str)
        and len(meta["dpa4c_v10_kernels_mu_sha256"]) == 64
        and (not _V10_SRC_FILE.is_file()
             or meta["dpa4c_v10_kernels_mu_sha256"] == _sha256_file(_V10_SRC_FILE))
        and isinstance(meta.get("dpa4c_v10_w19_kernels_mu_sha256"), str)
        and len(meta["dpa4c_v10_w19_kernels_mu_sha256"]) == 64
        and (not _W19_SRC_FILE.is_file()
             or meta["dpa4c_v10_w19_kernels_mu_sha256"] == _sha256_file(_W19_SRC_FILE))
        and isinstance(meta.get("dpa4c_v10_w22_kernels_mu_sha256"), str)
        and len(meta["dpa4c_v10_w22_kernels_mu_sha256"]) == 64
        and (not _W22_SRC_FILE.is_file()
             or meta["dpa4c_v10_w22_kernels_mu_sha256"] == _sha256_file(_W22_SRC_FILE))
        and isinstance(meta.get("dpa4c_v11_kernels_mu_sha256"), str)
        and len(meta["dpa4c_v11_kernels_mu_sha256"]) == 64
        and (not _V11_SRC_FILE.is_file()
             or meta["dpa4c_v11_kernels_mu_sha256"] == _sha256_file(_V11_SRC_FILE))
        and isinstance(meta.get("dpa4c_v11_w29_kernels_mu_sha256"), str)
        and len(meta["dpa4c_v11_w29_kernels_mu_sha256"]) == 64
        and (not _W29_SRC_FILE.is_file()
             or meta["dpa4c_v11_w29_kernels_mu_sha256"] == _sha256_file(_W29_SRC_FILE))
        and isinstance(meta.get("dpa4c_v12_k2_v14_mu_sha256"), str)
        and len(meta["dpa4c_v12_k2_v14_mu_sha256"]) == 64
        and (not _K2V14_SRC_FILE.is_file()
             or meta["dpa4c_v12_k2_v14_mu_sha256"] == _sha256_file(_K2V14_SRC_FILE))
        and isinstance(meta.get("dpa4c_v12_w2_ltier_mu_sha256"), str)
        and len(meta["dpa4c_v12_w2_ltier_mu_sha256"]) == 64
        and (not _LTIER_SRC_FILE.is_file()
             or meta["dpa4c_v12_w2_ltier_mu_sha256"] == _sha256_file(_LTIER_SRC_FILE))
        and isinstance(meta.get("dpa4c_v12_stier_v14_mu_sha256"), str)
        and len(meta["dpa4c_v12_stier_v14_mu_sha256"]) == 64
        and (not _STIER_SRC_FILE.is_file()
             or meta["dpa4c_v12_stier_v14_mu_sha256"] == _sha256_file(_STIER_SRC_FILE))
        and isinstance(meta.get("dpa4c_v18_g06_mu_sha256"), str)
        and len(meta["dpa4c_v18_g06_mu_sha256"]) == 64
        and (not _V18_G06_SRC_FILE.is_file()
             or meta["dpa4c_v18_g06_mu_sha256"] == _sha256_file(_V18_G06_SRC_FILE))
        and isinstance(meta.get("dpa4c_v18_ltier_x6_mu_sha256"), str)
        and len(meta["dpa4c_v18_ltier_x6_mu_sha256"]) == 64
        and (not _V18_LTIER_SRC_FILE.is_file()
             or meta["dpa4c_v18_ltier_x6_mu_sha256"] == _sha256_file(_V18_LTIER_SRC_FILE))
        and isinstance(meta.get("dpa4c_v19_stier_mu_sha256"), str)
        and len(meta["dpa4c_v19_stier_mu_sha256"]) == 64
        and (not _V19_STIER_SRC_FILE.is_file()
             or meta["dpa4c_v19_stier_mu_sha256"] == _sha256_file(_V19_STIER_SRC_FILE))
        and isinstance(meta.get("dpa4c_v19_lm_x6_mu_sha256"), str)
        and len(meta["dpa4c_v19_lm_x6_mu_sha256"]) == 64
        and (not _V19_LM_SRC_FILE.is_file()
             or meta["dpa4c_v19_lm_x6_mu_sha256"] == _sha256_file(_V19_LM_SRC_FILE))
        and (not _V11_HELPER_GENERATOR.is_file()
             or meta.get("audit_v7_py_sha256") == _sha256_file(_V11_HELPER_GENERATOR))
        and (not _MIR_RECOLOR_FILE.is_file()
             or meta.get("mir_recolor_4bank_v2_py_sha256") == _sha256_file(_MIR_RECOLOR_FILE))
        and meta.get("dpa4c_v7_kernels_mubin_sha256") == _sha256_file(path)
    )


def _manifest_compatible(
    directory: Path,
    artifact_path: Path,
    check_mu: bool = True,
    check_c: bool = False,
) -> bool:
    """Strictly validate `build_manifest.json` (arch, ABI, source SHA-256, and artifact SHA-256)."""
    manifest_path = _find_manifest_for_dir(directory)
    if manifest_path is None:
        return False
    try:
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(meta, dict):
        return False
    # Older ABIs are accepted only for the source-identical v6 device image.
    reuse = check_mu and not check_c and _SRC_FILE.is_file() and meta.get("abi_version") in (
        2622, 2681, 2682, 2685, 2686, 2687, 2688, 2689, 2690, 2691, 2700, 2701, 2702, 2703, 2704, 2705, 2706, 2707, 2708, 2709)
    if (
        meta.get("arch") != "mp_31"
        or (not reuse and meta.get("abi_version") != _ABI_VERSION)
        or meta.get("desc_count") != _DESC_COUNT
    ):
        return False
    req_mr = os.environ.get("DPA4C_MUSA_MAXREGCNT", "").strip()
    if req_mr:
        try:
            req_mr_val = int(req_mr, 10)
        except ValueError:
            return False
        if meta.get("maxregcnt") != req_mr_val:
            return False
    if check_mu:
        if any(meta.get(k) is not True for k in ("zero_spill_verified", "lso", "mir_verified")):
            return False
        if _SRC_FILE.is_file():
            expected_mu = meta.get("dpa4c_kernels_mu_sha256")
            if not expected_mu or expected_mu != _sha256_file(_SRC_FILE):
                return False
        expected_bin = meta.get("dpa4c_kernels_mubin_sha256")
        if not expected_bin or expected_bin != _sha256_file(artifact_path):
            return False
        if not _companion_compatible(directory, meta):
            return False
    if check_c:
        if _DRV_SRC_FILE.is_file():
            expected_c = meta.get("dpa4c_driver_launcher_c_sha256")
            if not expected_c or expected_c != _sha256_file(_DRV_SRC_FILE):
                return False
        expected_so = meta.get("libdpa4c_driver_so_sha256")
        if not expected_so or expected_so != _sha256_file(artifact_path):
            return False
    return True


def _is_valid_device_mubin_elf(path: Path) -> bool:
    """Quick ELF64 LE ET_DYN MTGPU (e_machine=253) device-binary check."""
    try:
        raw = path.read_bytes()
    except OSError:
        return False
    if len(raw) < 64 or raw[:4] != b"\x7fELF" or raw[4] != 2 or raw[5] != 1:
        return False
    e_type, e_machine = struct.unpack_from("<HH", raw, 16)
    return e_type == 3 and e_machine == 253


def _find_prebuilt_mubin() -> Optional[Path]:
    """Locate a verified precompiled `dpa4c_kernels.mubin` (mp_31 ELF64 ET_DYN)."""
    env_mubin = os.environ.get("DPA4C_MUSA_MUBIN", "").strip()
    override = os.environ.get("DPA4C_MUBIN_DIR", "").strip()
    if override:
        env_mubin = str(Path(override) / "dpa4c_kernels.mubin")
    if env_mubin:
        p = Path(env_mubin)
        if p.is_file() and _is_valid_device_mubin_elf(p) and _manifest_compatible(p.parent, p, check_mu=True, check_c=False):
            return p
        return None

    for d in (_SRC_DIR, _OPT_MUSA_DIR, _default_cache_dir()):
        cand = d / "dpa4c_kernels.mubin"
        if cand.is_file() and _is_valid_device_mubin_elf(cand) and _manifest_compatible(d, cand, check_mu=True, check_c=False):
            return cand
    return None


def _compile_driver_so(out_so: Path) -> Path:
    """Compile pure-C11 `dpa4c_driver_launcher.c` -> `libdpa4c_driver.so` (<0.2s, zero libmusart)."""
    if not _DRV_SRC_FILE.is_file():
        raise FileNotFoundError(f"Driver launcher C source not found: {_DRV_SRC_FILE}")
    cc = _find_cc()
    if cc is None:
        raise RuntimeError("No C compiler found to compile dpa4c_driver_launcher.c")

    out_so.parent.mkdir(parents=True, exist_ok=True)
    tmp_so = out_so.parent / f".{out_so.name}.{os.getpid()}.tmp.so"
    base_cmd = [cc, "-O3", "-std=c11", "-shared", "-fPIC", "-Wall", "-Wextra", str(_DRV_SRC_FILE)]
    proc = subprocess.run(base_cmd + ["-o", str(tmp_so)], capture_output=True, text=True)
    if proc.returncode != 0 or not tmp_so.is_file():
        tmp_so.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to compile {_DRV_SRC_FILE}: {proc.stderr}")
    os.replace(tmp_so, out_so)
    return out_so


def _find_or_build_driver_so() -> Path:
    """Locate prebuilt `libdpa4c_driver.so`, or compile C11 launcher into cache dir on the fly."""
    env_so = os.environ.get("DPA4C_MUSA_DRIVER_SO", "").strip()
    override = os.environ.get("DPA4C_MUBIN_DIR", "").strip()
    if env_so:
        p = Path(env_so)
        if not p.is_file():
            raise FileNotFoundError(f"DPA4C_MUSA_DRIVER_SO not found: {p}")
        if not _manifest_compatible(p.parent, p, check_mu=False, check_c=True):
            raise RuntimeError(f"DPA4C_MUSA_DRIVER_SO failed manifest/ABI verification: {p}")
        return p

    for d in ([Path(override)] if override else []) + [_SRC_DIR, _OPT_MUSA_DIR, _default_cache_dir()]:
        cand = d / "libdpa4c_driver.so"
        if cand.is_file() and _manifest_compatible(d, cand, check_mu=False, check_c=True):
            return cand

    if not _runtime_build_allowed():
        raise RuntimeError("Runtime build disabled. A verified prebuilt libdpa4c_driver.so is required.")
    c_tag = _sha256_file(_DRV_SRC_FILE)[:12] if _DRV_SRC_FILE.is_file() else "drv"
    cache_so = _default_cache_dir() / f"libdpa4c_driver_{c_tag}.so"
    if cache_so.is_file():
        return cache_so
    return _compile_driver_so(cache_so)


def build_mubin_artifacts(output_dir: Optional[str] = None, force_rebuild: bool = False) -> Path:
    """Run `build_mubin.sh` to produce `dpa4c_kernels.mubin` + `libdpa4c_driver.so`."""
    if os.environ.get("DPA4C_RELEASE_OFFLINE") == "1" or os.environ.get("DPA4C_RELEASE_RUNTIME") == "1":
        raise RuntimeError("Runtime build disabled in offline/release mode")
    out_dir = Path(output_dir) if output_dir is not None else _SRC_DIR
    mubin = out_dir / "dpa4c_kernels.mubin"
    drv_so = out_dir / "libdpa4c_driver.so"
    if (
        not force_rebuild
        and mubin.is_file()
        and drv_so.is_file()
        and (out_dir / "dpa4c_v7_kernels.mubin").is_file()
        and _manifest_compatible(out_dir, mubin, check_mu=True, check_c=False)
        and _manifest_compatible(out_dir, drv_so, check_mu=False, check_c=True)
    ):
        return mubin

    if not _BUILD_SCRIPT.is_file():
        raise FileNotFoundError(f"MUSA mubin build script not found: {_BUILD_SCRIPT}")

    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, DPA4C_ALLOW_SDK_DOWNLOAD="0")
    proc = subprocess.run(["bash", str(_BUILD_SCRIPT), str(out_dir)], env=env, capture_output=True, text=True)
    if proc.returncode != 0 or not mubin.is_file():
        raise RuntimeError(
            f"build_mubin.sh failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
        )
    return mubin


build_mubin = build_mubin_artifacts


def _bind_library(lib: ctypes.CDLL, is_driver_api: bool) -> ctypes.CDLL:
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    ci32 = ctypes.c_int32
    cf = ctypes.c_float
    cp = ctypes.c_char_p

    lib.dpa4c_musa_abi_version.argtypes = []
    lib.dpa4c_musa_abi_version.restype = ci

    if is_driver_api:
        lib.dpa4c_musa_init.argtypes = [cp, cp]
        lib.dpa4c_musa_init.restype = ci
        lib.dpa4c_musa_ensure_loaded.argtypes = []
        lib.dpa4c_musa_ensure_loaded.restype = ci
        lib.dpa4c_musa_v7_loaded.argtypes = []
        lib.dpa4c_musa_v7_loaded.restype = ci
        if hasattr(lib, "dpa4c_musa_v11_nblist_triclinic_mask"):
            lib.dpa4c_musa_v11_nblist_triclinic_mask.argtypes = [vp]*8 + [ci]*4 + [vp]
            lib.dpa4c_musa_v11_nblist_triclinic_mask.restype = ci
        md = ctypes.POINTER(Dpa4cV10MD)
        lib.dpa4c_musa_w2_probe.argtypes = [md, ctypes.POINTER(Dpa4cV7Ptrs), vp, vp]
        lib.dpa4c_musa_w2_probe.restype = ci
        lib.dpa4c_musa_v10_generate.argtypes = [md, ci, vp]
        lib.dpa4c_musa_v10_assign.argtypes = [md, ci, vp]
        lib.dpa4c_musa_v10_step.argtypes = [md, ctypes.POINTER(Dpa4cV7Ptrs), vp, vp, ci, ci, ci, ci, vp]
        lib.dpa4c_musa_v10_generate.restype = ci
        lib.dpa4c_musa_v10_assign.restype = ci
        lib.dpa4c_musa_v10_step.restype = ci
        if hasattr(lib, "dpa4c_musa_lms_caps"):
            lib.dpa4c_musa_lms_caps.argtypes = []
            lib.dpa4c_musa_lms_caps.restype = ci
        if hasattr(lib, "dpa4c_musa_encode_tme_1d"):
            lib.dpa4c_musa_encode_tme_1d.argtypes = [vp, ctypes.c_uint64, vp]
            lib.dpa4c_musa_encode_tme_1d.restype = ci
        lib.dpa4c_musa_last_error.argtypes = []
        lib.dpa4c_musa_last_error.restype = cp

    # The basic EFV and BAOAB calls infer the spline mode from the optional P1 table.
    lib.dpa4c_musa_step_efv.argtypes = [
        vp, vp, vp, vp, vp,                 # X, ATYPE, NBR, CNT, SHIFTS
        vp, vp, vp, vp,                     # DESC, FORCE_OUT, E_OUT, V_OUT
        cf, cf, cf,                         # FB3_val, MEAN_DIV0, MEAN_DIVP
        ci, ci, ci, ci, ci, ci, ci, ci, ci, # N, T_ACT, CAP, NS, do_e, do_v, k1_blk, k2_warps, k3_blk
        vp,                                 # raw_stream
        ctypes.POINTER(Dpa4cV7Ptrs),
    ]
    lib.dpa4c_musa_step_efv.restype = ci

    lib.dpa4c_musa_step_efv_ex.argtypes = [
        vp, vp, vp, vp, vp,                     # X, ATYPE, NBR, CNT, SHIFTS
        vp, vp, vp, vp,                         # DESC, FORCE_OUT, E_OUT, V_OUT
        cf, cf, cf,                             # FB3_val, MEAN_DIV0, MEAN_DIVP
        ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, # N, T_ACT, CAP, NS, do_e, do_v, k1_blk, k2_warps, k3_blk, use_jet
        vp,                                     # raw_stream
    ]
    lib.dpa4c_musa_step_efv_ex.restype = ci

    lib.dpa4c_musa_step_efv_rev.argtypes = [
        vp, vp, vp, vp, vp, vp,                 # X, ATYPE, NBR, CNT, REV_SLOT, SHIFTS
        vp, vp, vp, vp, vp,                     # DESC, FORCE_OUT, E_OUT, V_OUT, ERR_FLAG
        cf, cf, cf,                             # FB3_val, MEAN_DIV0, MEAN_DIVP
        ci, ci, ci, ci, ci, ci, ci, ci, ci, ci, # N, T_ACT, CAP, NS, do_e, do_v, k1_blk, k2_warps, k3_blk, use_jet
        vp,                                     # raw_stream
    ]
    lib.dpa4c_musa_step_efv_rev.restype = ci
    lib.dpa4c_musa_step_efv_v7.argtypes = lib.dpa4c_musa_step_efv_rev.argtypes + [ctypes.POINTER(Dpa4cV7Ptrs)]
    lib.dpa4c_musa_step_efv_v7.restype = ci

    lib.dpa4c_musa_step_baoab.argtypes = [
        vp, vp, vp, vp, vp,                 # X_IN, X_OUT, X_REF, VEL, FORCE_OUT
        vp, vp, vp, vp,                     # ATYPE, NBR, CNT, SHIFTS
        vp,                                 # DESC
        vp, vp, vp, vp,                     # MASS, INV_MASS, SQRT_INVM, PERM
        vp, vp, vp, vp, vp,                 # KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG
        cf, cf, cf,                         # FB3_val, MEAN_DIV0, MEAN_DIVP
        ci, ci, ci, ci, ci, ci, ci,         # N, T_ACT, CAP, NS, k1_blk, k2_warps, k3_blk
        ci32, ci32, ci, ci, ci, ci,         # sub_step, advance_steps, is_final, accum_ke, check_disp, write_forces
        vp,                                 # raw_stream
        ctypes.POINTER(Dpa4cV7Ptrs),
    ]
    lib.dpa4c_musa_step_baoab.restype = ci

    lib.dpa4c_musa_step_baoab_ex.argtypes = [
        vp, vp, vp, vp, vp,                 # X_IN, X_OUT, X_REF, VEL, FORCE_OUT
        vp, vp, vp, vp,                     # ATYPE, NBR, CNT, SHIFTS
        vp,                                 # DESC
        vp, vp, vp, vp,                     # MASS, INV_MASS, SQRT_INVM, PERM
        vp, vp, vp, vp, vp,                 # KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG
        cf, cf, cf,                         # FB3_val, MEAN_DIV0, MEAN_DIVP
        ci, ci, ci, ci, ci, ci, ci,         # N, T_ACT, CAP, NS, k1_blk, k2_warps, k3_blk
        ci32, ci32, ci, ci, ci, ci, ci,     # sub_step, advance_steps, is_final, accum_ke, check_disp, write_forces, use_jet
        vp,                                 # raw_stream
    ]
    lib.dpa4c_musa_step_baoab_ex.restype = ci

    lib.dpa4c_musa_step_baoab_rev.argtypes = [
        vp, vp, vp, vp, vp,                 # X_IN, X_OUT, X_REF, VEL, FORCE_OUT
        vp, vp, vp, vp, vp,                 # ATYPE, NBR, CNT, REV_SLOT, SHIFTS
        vp,                                 # DESC
        vp, vp, vp, vp,                     # MASS, INV_MASS, SQRT_INVM, PERM
        vp, vp, vp, vp, vp,                 # KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG
        cf, cf, cf,                         # FB3_val, MEAN_DIV0, MEAN_DIVP
        ci, ci, ci, ci, ci, ci, ci,         # N, T_ACT, CAP, NS, k1_blk, k2_warps, k3_blk
        ci32, ci32, ci, ci, ci, ci, ci,     # sub_step, advance_steps, is_final, accum_ke, check_disp, write_forces, use_jet
        vp,                                 # raw_stream
    ]
    lib.dpa4c_musa_step_baoab_rev.restype = ci
    lib.dpa4c_musa_step_baoab_v7.argtypes = lib.dpa4c_musa_step_baoab_rev.argtypes + [ctypes.POINTER(Dpa4cV7Ptrs)]
    lib.dpa4c_musa_step_baoab_v7.restype = ci

    # 12/13/14 args: 6/7 ptrs + 5/6 ints + stream
    lib.dpa4c_musa_k1_only.argtypes = [
        vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp
    ]
    lib.dpa4c_musa_k1_only.restype = ci
    lib.dpa4c_musa_k1_only_ex.argtypes = [
        vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp
    ]
    lib.dpa4c_musa_k1_only_ex.restype = ci
    lib.dpa4c_musa_k1_only_rev.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp
    ]
    lib.dpa4c_musa_k1_only_rev.restype = ci

    # 10/11 args: 2 ptrs + 3 floats + 4/5 ints + stream
    lib.dpa4c_musa_k2_only.argtypes = [
        vp, vp, cf, cf, cf, ci, ci, ci, ci, vp
    ]
    lib.dpa4c_musa_k2_only.restype = ci
    lib.dpa4c_musa_k2_stage_only.argtypes = [
        vp, vp, cf, cf, cf, ci, ci, ci, ci, ci, vp
    ]
    lib.dpa4c_musa_k2_stage_only.restype = ci

    # 12/13 args: 5 ptrs + 6/7 ints + stream
    lib.dpa4c_musa_k3_only.argtypes = [
        vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp
    ]
    lib.dpa4c_musa_k3_only.restype = ci
    lib.dpa4c_musa_k3_only_ex.argtypes = [
        vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, ci, vp
    ]
    lib.dpa4c_musa_k3_only_ex.restype = ci

    # Wave 8/Round-3/Round-4 companion & split-timing launchers
    lib.dpa4c_musa_k1_flag_ex.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp,
        cf, cf, cf, ci, ci, ctypes.POINTER(Dpa4cV7Ptrs),
    ]
    lib.dpa4c_musa_k1_flag_ex.restype = ci
    lib.dpa4c_musa_k1_flag_rev.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp
    ]
    lib.dpa4c_musa_k1_flag_rev.restype = ci
    lib.dpa4c_musa_k1_flag_ro_rev.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp,         # X, ATYPE, NBR, CNT, REV_SLOT, SHIFTS, DESC, ERR_FLAG
        cf, cf,                                 # MEAN_DIV0, MEAN_DIVP
        ci, ci, ci, ci, ci, ci, ci,             # N, T_ACT, CAP, NS, k1_blk, use_jet, full_verify
        vp,                                     # raw_stream
    ]
    lib.dpa4c_musa_k1_flag_ro_rev.restype = ci
    lib.dpa4c_musa_k3_local_only.argtypes = [
        vp, vp, vp, vp, vp,                     # X, ATYPE, SHIFTS, DESC, FLAG
        ci, ci, ci, ci, ci, ci,                 # N, T_ACT, CAP, NS, do_v, use_jet
        vp,                                     # raw_stream
    ]
    lib.dpa4c_musa_k3_local_only.restype = ci
    lib.dpa4c_musa_k4_trans_baoab_only.argtypes = [
        vp, vp, vp, vp, vp,                     # X_IN, DESC, FORCE_OUT, X_OUT, X_REF
        vp, vp, vp, vp, vp,                     # VEL, MASS, INV_MASS, SQRT_INVM, PERM
        vp, vp, vp, vp, vp,                     # KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG
        ci, ci, ci32, ci32, ci32, ci,           # N, CAP, sub_step, advance_steps, baoab_flags, is_final
        vp,                                     # raw_stream
    ]
    lib.dpa4c_musa_k4_trans_baoab_only.restype = ci
    lib.dpa4c_musa_k4_reduce_ev_only.argtypes = [vp, vp, vp, ci, ci, ci, vp]
    lib.dpa4c_musa_k4_reduce_ev_only.restype = ci
    lib.dpa4c_musa_k2m_readout_fwd.argtypes = [vp, vp, vp, cf, cf, ci, vp]
    lib.dpa4c_musa_k2m_readout_fwd.restype = ci
    lib.dpa4c_musa_k2m_ep0.argtypes = [vp, vp, vp, vp, vp, ci, ci, vp]
    lib.dpa4c_musa_k2m_ep0.restype = ci
    lib.dpa4c_musa_k2m_ep1.argtypes = [vp, vp, vp, vp, vp, ci, vp]
    lib.dpa4c_musa_k2m_ep1.restype = ci
    lib.dpa4c_musa_k2m_ep2.argtypes = [vp, vp, vp, vp, vp, cf, ci, ci, ci, vp]
    lib.dpa4c_musa_k2m_ep2.restype = ci
    lib.dpa4c_musa_k2m_ep3.argtypes = [vp, vp, vp, vp, vp, ci, vp]
    lib.dpa4c_musa_k2m_ep3.restype = ci
    lib.dpa4c_musa_k2m_ep4.argtypes = [vp, vp, vp, ci, vp]
    lib.dpa4c_musa_k2m_ep4.restype = ci
    lib.dpa4c_musa_k2m_readout_bwd.argtypes = [vp, vp, vp, ci, vp]
    lib.dpa4c_musa_k2m_readout_bwd.restype = ci
    lib.dpa4c_musa_k3_baoab_only_ex.argtypes = [
        vp, vp, vp, vp, vp,                 # X_IN, X_OUT, X_REF, VEL, FORCE_OUT
        vp, vp, vp,                         # ATYPE, SHIFTS, DESC
        vp, vp, vp, vp,                     # MASS, INV_MASS, SQRT_INVM, PERM
        vp, vp, vp, vp, vp,                 # KE_ACCUM, PARAMS, SEED_I64, RNG_STEP, FLAG
        ci, ci, ci, ci, ci,                 # N, T_ACT, CAP, NS, k3_blk
        ci32, ci32, ci, ci, ci, ci, ci,     # sub_step, advance_steps, is_final, accum_ke, check_disp, write_forces, use_jet
        vp,                                 # raw_stream
    ]
    lib.dpa4c_musa_k3_baoab_only_ex.restype = ci

    return lib


def _last_lib_err(lib: ctypes.CDLL) -> str:
    if _LIB_IS_DRIVER_API and hasattr(lib, "dpa4c_musa_last_error"):
        try:
            raw = lib.dpa4c_musa_last_error()
            if raw:
                return raw.decode("utf-8", errors="replace")
        except Exception:
            pass
    return ""


def get_library() -> ctypes.CDLL:
    global _LIB_CACHE, _LIB_IS_DRIVER_API, _LAST_ERROR
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    with _LIB_LOCK:
        if _LIB_CACHE is not None:
            return _LIB_CACHE
        try:
            # 1. Primary path: prebuilt device-only `.mubin` + pure-C11 Driver API launcher (`libmusa.so`)
            mubin_path = _find_prebuilt_mubin()
            if mubin_path is None and (os.environ.get("DPA4C_MUBIN_DIR") or os.environ.get("DPA4C_MUSA_MUBIN")):
                raise RuntimeError(
                    "Verified prebuilt MUSA artifacts required. Explicit image directory or mubin failed "
                    "ELF/manifest verification (check dpa4c_kernels.mubin and dpa4c_v7_kernels.mubin)."
                )
            if mubin_path is None and not _runtime_build_allowed():
                raise RuntimeError(
                    "Runtime build disabled. Verified prebuilt MUSA artifacts are required "
                    "(check dpa4c_kernels.mubin, dpa4c_v7_kernels.mubin and build_manifest.json)."
                )
            if mubin_path is None and _find_mcc() is not None and _BUILD_SCRIPT.is_file():
                mubin_path = build_mubin_artifacts(output_dir=str(_default_cache_dir()), force_rebuild=True)
                if not _manifest_compatible(mubin_path.parent, mubin_path):
                    raise RuntimeError("Rebuilt MUSA artifacts failed manifest verification")

            if mubin_path is not None:
                drv_so = _find_or_build_driver_so()
                lib = _bind_library(ctypes.CDLL(str(drv_so)), is_driver_api=True)
                abi_ver = int(lib.dpa4c_musa_abi_version())
                if abi_ver != _ABI_VERSION:
                    raise RuntimeError(
                        f"Driver launcher ABI mismatch in {drv_so}: got {abi_ver}, expected {_ABI_VERSION}"
                    )
                hint = _find_libmusa_hint()
                rc = lib.dpa4c_musa_init(
                    str(mubin_path).encode("utf-8"),
                    hint.encode("utf-8") if hint else None,
                )
                if rc != 0:
                    raw_err = lib.dpa4c_musa_last_error()
                    msg = raw_err.decode("utf-8", errors="replace") if raw_err else ""
                    raise RuntimeError(f"dpa4c_musa_init({mubin_path}) failed (rc={rc}): {msg}")
                _LIB_CACHE = lib
                _LIB_IS_DRIVER_API = True
                _LAST_ERROR = None
                return _LIB_CACHE

            # 2. Legacy monolithic .so override is disabled for ABI 2616 (device-only .mubin + Driver API required)
            env_so = os.environ.get("DPA4C_MUSA_SO", "").strip()
            if env_so:
                raise RuntimeError(
                    f"Legacy monolithic DPA4C_MUSA_SO={env_so!r} is unsupported in ABI {_ABI_VERSION}; "
                    "use build_mubin.sh device-only dpa4c_kernels.mubin + libdpa4c_driver.so."
                )

            raise RuntimeError(
                "Native MUSA `dpa4c_kernels.mubin` not found (or manifest mismatch) and `mcc` compiler is unavailable. "
                "Run `bash opt_src/infer_engine/cand_musa_src/build_mubin.sh` during image build."
            )
        except Exception as exc:
            _LAST_ERROR = f"{type(exc).__name__}: {exc}"
            raise


def is_available() -> bool:
    """Check for verified artifacts or an explicitly enabled developer build."""
    if _find_prebuilt_mubin() is not None:
        return True
    return _runtime_build_allowed() and _find_mcc() is not None


def get_status() -> Dict[str, Any]:
    """Return lightweight diagnostic status of native MUSA mubin & Driver API artifacts."""
    mubin = _find_prebuilt_mubin()
    lms_caps = None
    if _LIB_CACHE is not None and _LIB_IS_DRIVER_API and hasattr(_LIB_CACHE, "dpa4c_musa_lms_caps"):
        try:
            lms_caps = int(_LIB_CACHE.dpa4c_musa_lms_caps())
        except Exception:
            lms_caps = None
    return {
        "abi_version": _ABI_VERSION,
        "desc_count": _DESC_COUNT,
        "available": is_available(),
        "loaded": _LIB_CACHE is not None,
        "driver_api": _LIB_IS_DRIVER_API,
        "v7_loaded": bool(_LIB_CACHE and _LIB_IS_DRIVER_API and _LIB_CACHE.dpa4c_musa_v7_loaded()),
        "lms_caps": lms_caps,
        "prebuilt_mubin": str(mubin) if mubin is not None else None,
        "mcc": _find_mcc(),
        "cc": _find_cc(),
        "libmusa_hint": _find_libmusa_hint(),
        "last_error": _LAST_ERROR,
    }


AVAILABLE = is_available()


def _current_stream_ptr(device: torch.device) -> int:
    if device.type == "musa":
        s = torch.musa.current_stream(device)
        ptr = getattr(s, "musa_stream", None)
        if ptr is None:
            ptr = getattr(s, "cuda_stream", None)
        if ptr is None:
            raise RuntimeError(f"Unable to extract raw stream handle from {type(s)!r}")
        return int(ptr)
    if device.type == "cuda":
        return int(torch.cuda.current_stream(device).cuda_stream)
    return 0


def _check_buf(t: torch.Tensor, name: str, dtype: torch.dtype, dev: torch.device, shape: tuple) -> None:
    if t.dtype != dtype:
        raise TypeError(f"{name}: expected dtype={dtype}, got {t.dtype}")
    if t.device != dev:
        raise ValueError(f"{name}: expected device={dev}, got {t.device}")
    if tuple(t.shape) != shape:
        raise ValueError(f"{name}: expected shape={shape}, got {tuple(t.shape)}")
    if not t.is_contiguous():
        raise ValueError(f"{name}: tensor must be contiguous")


def _check_disjoint(a: torch.Tensor, b: torch.Tensor, name_a: str, name_b: str) -> None:
    a0 = a.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b0 = b.data_ptr()
    b1 = b0 + b.numel() * b.element_size()
    if a0 < b1 and b0 < a1:
        raise ValueError(f"{name_a} and {name_b} must not alias or overlap")


def _check_all_disjoint(
    writables: Sequence[Tuple[str, torch.Tensor]],
    readonlys: Sequence[Tuple[str, torch.Tensor]],
    immutable_ranges: Sequence[Tuple[str, int, int]] = (),
) -> None:
    """Enforce strict pairwise disjointness among all writable outputs, live inputs, and immutable model tensors."""
    n_w = len(writables)
    for i in range(n_w):
        na, ta = writables[i]
        a0 = ta.data_ptr()
        a1 = a0 + ta.numel() * ta.element_size()
        for j in range(i + 1, n_w):
            nb, tb = writables[j]
            _check_disjoint(ta, tb, na, nb)
        for nr, tr in readonlys:
            _check_disjoint(ta, tr, na, nr)
        for ni, b0, b1 in immutable_ranges:
            if a0 < b1 and b0 < a1:
                raise ValueError(f"{na} and immutable {ni} must not alias or overlap")


def _strict_int(val: Any, name: str) -> int:
    """Strictly convert an exact integer (rejecting bool, numpy bool_, boolean tensors, and float)."""
    if isinstance(val, bool) or type(val).__name__ == "bool_":
        raise TypeError(f"{name}: expected integer, got bool ({val!r})")
    if isinstance(val, torch.Tensor):
        if val.dtype == torch.bool or val.is_floating_point() or val.is_complex() or val.ndim != 0:
            raise TypeError(f"{name}: expected scalar integer, got Tensor(dtype={val.dtype}, shape={tuple(val.shape)})")
    elif getattr(val, "dtype", None) is not None and str(getattr(val, "dtype", "")).lower().startswith("bool"):
        raise TypeError(f"{name}: expected integer, got boolean scalar ({val!r})")
    try:
        return operator.index(val)
    except TypeError as exc:
        raise TypeError(f"{name}: expected integer, got {type(val).__name__} ({val!r})") from exc


def _pack_u64_device_table(ptrs: Sequence[int], device: torch.device) -> torch.Tensor:
    """Pack uint64 GPU pointers bit-exactly into a contiguous GPU int64 tensor (`[DESC_COUNT]`)."""
    if len(ptrs) != _DESC_COUNT:
        raise ValueError(f"Expected {_DESC_COUNT} descriptor pointers, got {len(ptrs)}")
    raw = bytearray(struct.pack(f"<{_DESC_COUNT}Q", *[int(p) & 0xFFFFFFFFFFFFFFFF for p in ptrs]))
    cpu_t = torch.frombuffer(raw, dtype=torch.int64).clone()
    return cpu_t.to(device=device, non_blocking=False).contiguous()


@dataclass(frozen=True)
class CandMusaContext:
    weights: DPA4CWeights
    tables: ActiveTypeTables
    lib: ctypes.CDLL
    n_atoms: int
    cap: int
    k1_blk: int
    k2_warps: int
    k2_energy_mode: int
    k3_blk: int
    jet_cache: int
    # Pre-allocated GPU workspaces (16B aligned for float4/float2 LSU.LD/ST)
    act_nbr: torch.Tensor        # [N, CAP] int32
    act_cnt: torch.Tensor        # [N] int32
    red: torch.Tensor            # [N, 48] float32
    g_red: torch.Tensor          # [N, 48] float32
    jet: torch.Tensor            # [N, CAP, 8, 2] float32 when jet_cache > 0 else [1] dummy
    atom_e: torch.Tensor         # [N] float64
    vir_soa: torch.Tensor        # [9, N] float64
    f_i64: torch.Tensor          # [4, ceil(N/32)*32] int64 (rows 0..2=F_xyz, row 3=per-atom bad flag; self-zeroed by K4)
    f_i64_ptr: int               # Original data_ptr() bound into DESC slot 34
    edge_dr: torch.Tensor        # [N, CAP, 4] float32 for geom16 or jet_cache in (17,19), else dummy
    edge_dr_ptr: int             # Original data_ptr() bound into DESC slot 35
    act_rev_p: torch.Tensor      # [N, CAP] int32 packed (rev_slot<<10)|p when jet_cache in 23..26 else [1] dummy
    act_rev_p_ptr: int           # Original data_ptr() bound into DESC slot 36
    f_edge: torch.Tensor         # [N, CAP, 4] float32 directed D_ij when jet_cache in 23..26 else [1, 4] dummy
    f_edge_ptr: int              # Original data_ptr() bound into DESC slot 37
    f_local: torch.Tensor        # [N, 3] float64 local +sum D_ij when jet_cache in 23..26 else [1, 3] dummy
    f_local_ptr: int             # Original data_ptr() bound into DESC slot 38
    dummy_e: torch.Tensor        # [1] float64
    dummy_v: torch.Tensor        # [9] float64
    md_status: torch.Tensor      # [5] neighbor status prefix plus the sticky EFV latch
    efv_err_flag: torch.Tensor   # [1] sticky int32 latch, nonzero on invalid indices or counts
    spline_tab: torch.Tensor     # Strong reference to exact tensor bound into DESC slot 33
    spline_tab_ptr: int          # Original data_ptr() bound into DESC slot 33
    spline_pair_tab: Optional[torch.Tensor]
    geom16: Optional[torch.Tensor]
    work_buf: Optional[torch.Tensor]  # O(1)-VRAM S1 3K / B8 FP32 workspace (chunk_N <= 16384)
    owner4: Tuple[torch.Tensor, ...]
    wsk: Tuple[torch.Tensor, ...]
    pairk: Tuple[torch.Tensor, ...]
    v7: Optional[ctypes.POINTER(Dpa4cV7Ptrs)]
    desc_ptrs_dev: torch.Tensor  # [43] int64 (uint64 bit-pattern GPU pointer table)
    immutable_ranges: Tuple[Tuple[str, int, int], ...]  # (name, lo, hi) for immutable model weights/tables
    # Decoupled K2 workspaces (slots 39..42 bound into DESC; full size for _DECOUPLED_FIT_MODES / _DECOUPLED_DS_MODES)
    fit_desc64: torch.Tensor
    fit_desc64_ptr: int
    fit_ro: torch.Tensor
    fit_ro_ptr: int
    fit_ds0: torch.Tensor
    fit_ds0_ptr: int
    fit_ds1: torch.Tensor
    fit_ds1_ptr: int
    # Optional strict-FP32 muBLAS K2 extra workspaces (allocated ONLY when k2_warps == 50)
    fit_tmp: Optional[torch.Tensor] = None
    fit_h0: Optional[torch.Tensor] = None
    fit_h1: Optional[torch.Tensor] = None
    fit_gz2: Optional[torch.Tensor] = None
    pkt9k_tab: Optional[torch.Tensor] = None
    cub_e42k_s16: Optional[torch.Tensor] = None
    sq_tme_desc: Optional[torch.Tensor] = None
    sq_bias: Optional[torch.Tensor] = None
    sq_scales: Optional[torch.Tensor] = None
    has_fw_p8_coal: bool = False
    f_i64_dirty: bool = False    # Latched True if zero_() fails after a failed atomic-F launch
    # :v18 L-tier x6 strong buffer refs
    v18_nbr_slot: Optional[torch.Tensor] = None
    v18_in_cnt: Optional[torch.Tensor] = None
    v18_local: Optional[torch.Tensor] = None
    v18_mail: Optional[torch.Tensor] = None
    v18_partial_ev: Optional[torch.Tensor] = None
    v18_packet: Optional[torch.Tensor] = None
    v18_status: Optional[torch.Tensor] = None
    v18_md_packet: Optional[torch.Tensor] = None

    @property
    def v18_ltier_ok(self) -> bool:
        return bool(self.v7 is not None and (int(self.v7.contents.v18_flags) & 1))

    def disable_v18_ltier(self) -> None:
        if self.v7 is not None:
            p = self.v7.contents
            p.v18_flags = int(p.v18_flags) & ~(1 | 8 | 16)
            p.v18_bound_nbr = None
            p.v18_bound_nbr_slot = None
            p.v18_bound_in_cnt = None

    def bind_v18_slots(self, nbr_packed: torch.Tensor, nbr_slot: torch.Tensor, in_cnt: torch.Tensor) -> None:
        if self.v7 is not None and (int(self.v7.contents.v18_flags) & 1):
            p = self.v7.contents
            p.v18_bound_nbr = nbr_packed.data_ptr()
            p.v18_bound_nbr_slot = nbr_slot.data_ptr()
            p.v18_bound_in_cnt = in_cnt.data_ptr()
            p.v18_flags = int(p.v18_flags) | 8

    def unbind_v18_slots(self) -> None:
        if self.v7 is not None:
            p = self.v7.contents
            p.v18_flags = int(p.v18_flags) & ~8
            p.v18_bound_nbr = None
            p.v18_bound_nbr_slot = None
            p.v18_bound_in_cnt = None


def _enforce_no_tf32_local() -> None:
    """Ensure strict IEEE FP32 (zero TF32) whenever muBLAS torch.mm is used."""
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


def prepare_context(
    weights: DPA4CWeights,
    n_atoms: int,
    unique_type_ids: Sequence[int],
    cap: int,
    tuning: Optional[Dict[str, Any]] = None,
    rev_slot_available: bool = True,
) -> CandMusaContext:
    """Load native MUSA `.mubin` + Driver API, pre-allocate workspaces, and warm context module."""
    if weights.device.type != "musa":
        raise RuntimeError(f"cand_musa requires a MUSA device, got {weights.device}")
    n = _strict_int(n_atoms, "n_atoms")
    if not (0 <= n < (1 << 21)):
        raise ValueError(f"Atom count {n} exceeds 10-bit packed int32 limit (2^21)")
    c = _strict_int(cap, "cap")
    if not (0 <= c <= 2147483647):
        raise ValueError(f"cap must be in [0, 2147483647], got {c}")

    lib = get_library()
    tables = weights.get_active_tables(unique_type_ids)
    dev = weights.device
    t_act = int(tables.t_act)
    bound_spline = getattr(weights, "spline_tab", None)
    if not isinstance(bound_spline, torch.Tensor):
        raise ValueError("weights.spline_tab must be a contiguous float32 tensor on weights.device")
    spline_ok = (
        bool(getattr(weights, "spline_verified", False))
        and bound_spline.dtype == torch.float32
        and bound_spline.device == dev
        and bound_spline.is_contiguous()
        and bound_spline.numel() == _SPLINE_ELEMS
        and (bound_spline.data_ptr() & 15) == 0
    )
    spline_shape_ok = (1 <= n <= 16384 and 1 <= t_act <= 8 and 1 <= c <= 256)
    spline_eligible = spline_ok and spline_shape_ok
    rev_shape_ok = (n * c <= (1 << 22)) and (c <= 1024)
    rev_available = bool(rev_slot_available) and rev_shape_ok

    # Resolve both modules once on the target context, before any graph capture.
    with torch.musa.device(dev):
        _current_stream_ptr(dev)
        if _LIB_IS_DRIVER_API:
            rc = lib.dpa4c_musa_ensure_loaded()
            if rc != 0:
                raise RuntimeError(f"dpa4c_musa_ensure_loaded failed (rc={rc}): {_last_lib_err(lib)}")
        v7_ready = (spline_eligible and os.environ.get("DPA4C_V7") != "0"
                    and _LIB_IS_DRIVER_API and bool(lib.dpa4c_musa_v7_loaded()))

    # :v6 Final (ABI 2622) silicon-proven routes: S-tier (<=1280) unchanged; M (<=2560) uses C3W_B8 (94) +
    # j20 fused BAOAB; G06-L/A01-L use RO8_B4 (90) + j20 unfused 256T BAOAB; A08-L uses RO8_B4_LMSD0 (92).
    if spline_eligible:
        if n <= 511:
            k1_blk, k2_warps, k3_blk, jet_cache = 192, 18, 64, 12
        elif n <= 1280:
            k1_blk, k2_warps, k3_blk, jet_cache = 128, 72, 128, 20
        elif n <= 2560:
            k1_blk, k2_warps, k3_blk, jet_cache = 128, 94, 128, 20
        elif n <= 4096:
            k1_blk, k2_warps, k3_blk, jet_cache = 128, 90, 128, 20
        else:
            k1_blk, k2_warps, k3_blk, jet_cache = 128, (92 if n % 4096 == 0 else 90), 128, 20
    else:
        if n <= 512:
            k1_blk, k2_warps, k3_blk, jet_cache = 192, 18, 64, 6
        elif n <= 864:
            k1_blk, k2_warps, k3_blk, jet_cache = 128, 2, 64, 6
        elif n <= 2560:
            k1_blk, k2_warps, k3_blk, jet_cache = 128, 2, 64, 8
        elif n <= 4096:
            k1_blk, k2_warps, k3_blk, jet_cache = 128, 28, 64, 6
        else:
            k1_blk, k2_warps, k3_blk, jet_cache = 128, 16, 64, 7

    if spline_eligible and _v7_companion_required() and not v7_ready:
        raise RuntimeError("Required dpa4c_v7_kernels.mubin is missing or failed verification")
    if v7_ready and not tuning:
        k1_blk, k2_warps, k3_blk, jet_cache = v7_spline_route(n)

    if tuning:
        if "k1_blk" in tuning:
            kb1 = _strict_int(tuning["k1_blk"], "k1_blk")
            if kb1 not in (64, 96, 128, 192, 256):
                raise ValueError(f"cand_musa k1_blk must be 64, 96, 128, 192, or 256, got {kb1}")
            k1_blk = kb1
        if "k2_warps" in tuning or "k2_mode" in tuning:
            kw_w = None
            kw_m = None
            if "k2_warps" in tuning:
                raw_w = tuning["k2_warps"]
                if isinstance(raw_w, str):
                    key = raw_w.strip().lower()
                    if key not in _K2_MODE_ALIASES:
                        raise ValueError(f"cand_musa k2_warps alias {raw_w!r} not in {sorted(_K2_MODE_ALIASES)}")
                    kw_w = _K2_MODE_ALIASES[key]
                else:
                    kw_w = _strict_int(raw_w, "k2_warps")
            if "k2_mode" in tuning:
                raw_m = tuning["k2_mode"]
                if isinstance(raw_m, str):
                    key = raw_m.strip().lower()
                    if key not in _K2_MODE_ALIASES:
                        raise ValueError(f"cand_musa k2_mode alias {raw_m!r} not in {sorted(_K2_MODE_ALIASES)}")
                    kw_m = _K2_MODE_ALIASES[key]
                else:
                    kw_m = _strict_int(raw_m, "k2_mode")
            if kw_w is not None and kw_m is not None and kw_w != kw_m:
                raise ValueError(f"Conflicting cand_musa k2_warps={kw_w} and k2_mode={kw_m}")
            kw = kw_m if kw_w is None else kw_w
            assert kw is not None
            if kw not in _VALID_K2_MODES:
                raise ValueError(f"cand_musa k2_warps must be in {_VALID_K2_MODES}, got {kw}")
            k2_warps = kw
        if "k3_blk" in tuning:
            kb3 = _strict_int(tuning["k3_blk"], "k3_blk")
            if kb3 not in (64, 96, 128, 256):
                raise ValueError(f"cand_musa k3_blk must be 64, 96, 128, or 256, got {kb3}")
            k3_blk = kb3
        if "jet_cache" in tuning:
            jc = _strict_int(tuning["jet_cache"], "jet_cache")
            if jc not in range(27):
                raise ValueError(f"cand_musa jet_cache must be in 0..26, got {jc}")
            jet_cache = jc

    if k2_warps in _V7_K2_MODES.values() and not v7_ready:
        raise RuntimeError(
            f"Explicit mode {k2_warps} requires an eligible spline and verified dpa4c_v7_kernels.mubin"
        )
    use_v7 = k2_warps in _V7_K2_MODES.values()
    if os.environ.get("DPA4C_V7") == "1" and not use_v7:
        raise RuntimeError(
            f"DPA4C_V7=1 requires an eligible verified spline and v7 tuning "
            f"(N={n}, T={t_act}, CAP={c}, spline_ok={spline_ok}, k2_mode={k2_warps})"
        )
    pair_tab = None
    if use_v7:
        route = v7_spline_route(n, k2_warps)
        if tuning:
            for key, actual, expected in zip(("k1_blk", "k3_blk", "jet_cache"),
                                             (k1_blk, k3_blk, jet_cache), (route[0], route[2], route[3])):
                if key in tuning and actual != expected:
                    raise ValueError(f"v7 mode {k2_warps} requires {key}={expected}")
        k1_blk, k2_warps, k3_blk, jet_cache = route
        pair_tab = weights.spline_pair_tab
        _check_buf(pair_tab, "weights.spline_pair_tab", torch.float32, dev, (4, 1536, 2, 4))
        if pair_tab.data_ptr() & 15:
            raise ValueError("v7 SP_PAIR requires 16-byte alignment")

    user_set_jet = bool(tuning and "jet_cache" in tuning)
    user_set_k2 = bool(tuning and ("k2_warps" in tuning or "k2_mode" in tuning))
    fused_ro = jet_cache in _FUSE_RO_FWD_MODES or jet_cache in _FUSE_RO_BWD_MODES
    if fused_ro and not user_set_k2 and spline_eligible and n > 4096:
        # Preserve the :v5 decoupled K2 for large systems with only a j24..26 override.
        k2_warps = 84
    if fused_ro and k2_warps not in _DECOUPLED_FIT_MODES:
        if user_set_jet:
            raise ValueError(
                f"cand_musa jet_cache={jet_cache} (fused RO_FWD/RO_BWD) requires decoupled k2_warps "
                f"in {_DECOUPLED_FIT_MODES}, got k2_warps={k2_warps}"
            )
        # Caller overrode k2_warps to a fused K2 mode without setting jet_cache: keep atomic-free j23 if available, else j20
        jet_cache = 23 if rev_available else 20
    if jet_cache in _REV_MODES and not rev_available:
        if user_set_jet:
            raise ValueError(
                f"cand_musa jet_cache={jet_cache} requires rev_slot_available=True and n*cap <= 2^22 "
                f"(rev_slot_available={rev_slot_available}, n={n}, cap={c})"
            )
        jet_cache = 20
    if k2_warps in _SIMT_RO_MODES and jet_cache in (24, 26):
        if user_set_k2:
            raise ValueError(
                f"cand_musa k2_warps={k2_warps} (SIMT Readout) is incompatible with jet_cache={jet_cache} "
                f"(j24 skips global RED needed by RO_BWD_SIMT; j26 K3_LOCAL_RO reads unwritten FIT_RO); "
                f"use jet_cache=20, 23, or 25"
            )
        # j24 and j26 require the Wave32 readout when K2 is implicit.
        k2_warps = 66

    # Fail-safe downgrade if spline mode requested on unverified checkpoint or out-of-bounds shape
    if jet_cache in _SPLINE_MODES and not spline_eligible:
        if not spline_ok and spline_shape_ok:
            jet_cache = 6 if k2_warps == 18 else 7
        else:
            jet_cache = 0

    # Only allocate radial jet buffer when jet-caching mode is FAST_PATH-eligible & within 512 MiB ceiling
    if jet_cache in _JET_MODES and (n == 0 or c == 0 or n > 16384 or t_act > 32 or n * c > _MAX_JET_EDGES):
        jet_cache = 0

    if k2_warps == 50:
        _enforce_no_tf32_local()

    with torch.musa.device(dev):
        act_nbr = torch.empty((n, c), dtype=torch.int32, device=dev)
        act_cnt = torch.empty((n,), dtype=torch.int32, device=dev)
        edge_cap = {96: 160, 114: 160, 120: 64}.get(k2_warps)
        need_geom = use_v7 and (n > 1024 if edge_cap is None else c <= edge_cap and t_act <= 4)
        geom16 = torch.empty((n, c, 4), dtype=torch.float32, device=dev) if need_geom else None
        # S1 3K / B8 flat 256B-aligned workspace (capped at chunk_N=16384 -> <=23.5 MiB for any N).
        work_buf = None
        if k2_warps == 118 and n > 0:
            work_buf = torch.empty((_s1_work_buf_floats(n),), dtype=torch.float32, device=dev)
        for name, buf in (("geom16", geom16), ("work_buf", work_buf)):
            if buf is not None and buf.data_ptr() & 255:
                raise RuntimeError(f"256-byte alignment required for {name}")
        owner4 = tuple(getattr(weights, name, None) for name in _OWNER4_FIELDS) if use_v7 else ()
        if any(w is None for w in owner4):
            # Leave the six owner4 ctypes fields null for the canonical REGD route.
            owner4 = ()
        else:
            for name, tensor in zip(_OWNER4_FIELDS, owner4):
                _check_buf(tensor, f"weights.{name}", torch.float32, dev, _OWNER4_SHAPES[name])
        wsk_fields = _WSK_FIELDS.get(k2_warps, ())
        wsk = tuple(getattr(weights, name, None) for name in wsk_fields)
        if any(tensor is None for tensor in wsk):
            wsk = ()
        for name, tensor, shape in zip(wsk_fields, wsk, _OWNER4_SHAPES.values()):
            _check_buf(tensor, f"weights.{name}", torch.float32, dev, shape)
        pairk = tuple(getattr(weights, name, None) for name in _PAIRK_FIELDS) if use_v7 else ()
        if any(tensor is None for tensor in pairk):
            pairk = ()
        else:
            for name, tensor in zip(_PAIRK_FIELDS, pairk):
                _check_buf(tensor, f"weights.{name}", torch.float32, dev, _PAIRK_SHAPES[name])
        red = torch.empty((n, 48), dtype=torch.float32, device=dev)
        g_red = torch.empty((n, 48), dtype=torch.float32, device=dev)
        if jet_cache in _JET_MODES:
            jet = torch.empty((n, c, 8, 2), dtype=torch.float32, device=dev)
        else:
            jet = torch.empty((1,), dtype=torch.float32, device=dev)
        atom_e = torch.empty((n,), dtype=torch.float64, device=dev)
        vir_soa = torch.empty((9, n), dtype=torch.float64, device=dev)
        f_i64_stride = ((n + 31) // 32) * 32 if n > 0 else 1
        f_i64 = torch.zeros((4, f_i64_stride), dtype=torch.int64, device=dev)
        f_i64_ptr = int(f_i64.data_ptr())
        if geom16 is not None:
            # V7 modes use jet 12/20, so slot 35 is free for compacted edge packets.
            edge_dr = geom16
        elif jet_cache in _EDR_MODES and n > 0 and c > 0:
            edge_dr = torch.empty((n, c, 4), dtype=torch.float32, device=dev)
        else:
            edge_dr = torch.empty((1, 4), dtype=torch.float32, device=dev)
        edge_dr_ptr = int(edge_dr.data_ptr())
        has_fw_p8_coal = False
        if jet_cache in _REV_MODES and n > 0 and c > 0:
            act_rev_p = torch.empty((n, c), dtype=torch.int32, device=dev)
            f_edge = torch.zeros((n, c, 4), dtype=torch.float32, device=dev)
            f_local = torch.empty((n, 3), dtype=torch.float64, device=dev)
        elif use_v7 and k2_warps == 96 and 0 < n <= 384 and 0 < c <= 160:
            act_rev_p = torch.empty((1,), dtype=torch.int32, device=dev)
            def _pack_p8_coal(pk4: torch.Tensor, k_dim: int, out_dim: int) -> torch.Tensor:
                span4 = k_dim // 32
                n_warps = out_dim // 4
                return (
                    pk4[: 8 * span4]
                    .reshape(8, span4, n_warps, 4, 4)
                    .permute(1, 2, 0, 3, 4)
                    .contiguous()
                    .reshape(-1, 4)
                )
            f_edge = torch.cat((
                _pack_p8_coal(weights.fw0_s62_pk4, 64, 96),
                _pack_p8_coal(weights.fw1_pk4, 96, 96),
                _pack_p8_coal(weights.fw2_pk4, 96, 96),
                _pack_p8_coal(weights.fw2_t_pk4, 96, 96),
                _pack_p8_coal(weights.fw1_t_pk4, 96, 96),
                _pack_p8_coal(weights.fw0_s62_t64_pk4, 96, 64),
            ), dim=0).contiguous()
            f_local = torch.empty((1, 3), dtype=torch.float64, device=dev)
            has_fw_p8_coal = True
        else:
            act_rev_p = torch.empty((1,), dtype=torch.int32, device=dev)
            f_edge = torch.empty((1, 4), dtype=torch.float32, device=dev)
            f_local = torch.empty((1, 3), dtype=torch.float64, device=dev)
        act_rev_p_ptr = int(act_rev_p.data_ptr())
        f_edge_ptr = int(f_edge.data_ptr())
        f_local_ptr = int(f_local.data_ptr())
        dummy_e = torch.zeros((1,), dtype=torch.float64, device=dev)
        dummy_v = torch.zeros((9,), dtype=torch.float64, device=dev)
        # Bind the actual EFV pointer to the last word before constructing v7
        # or capturing any graph. Neighbor kernels only access the first four.
        md_status = torch.zeros((5,), dtype=torch.int32, device=dev)
        efv_err_flag = md_status[4:5]

        if k2_warps in _DECOUPLED_FIT_MODES and n > 0:
            fit_desc64 = torch.empty((n, 64), dtype=torch.float32, device=dev)
            fit_ro = torch.empty((n, 112), dtype=torch.float32, device=dev)
        else:
            fit_desc64 = torch.empty((1, 4), dtype=torch.float32, device=dev)
            fit_ro = torch.empty((1, 4), dtype=torch.float32, device=dev)
        if k2_warps in _DECOUPLED_DS_MODES and n > 0:
            fit_ds0 = torch.empty((n, 96), dtype=torch.float32, device=dev)
            fit_ds1 = torch.empty((n, 96), dtype=torch.float32, device=dev)
        else:
            fit_ds0 = torch.empty((1, 4), dtype=torch.float32, device=dev)
            fit_ds1 = torch.empty((1, 4), dtype=torch.float32, device=dev)
        fit_desc64_ptr = int(fit_desc64.data_ptr())
        fit_ro_ptr = int(fit_ro.data_ptr())
        fit_ds0_ptr = int(fit_ds0.data_ptr())
        fit_ds1_ptr = int(fit_ds1.data_ptr())

        fit_tmp: Optional[torch.Tensor] = None
        fit_h0: Optional[torch.Tensor] = None
        fit_h1: Optional[torch.Tensor] = None
        fit_gz2: Optional[torch.Tensor] = None
        if k2_warps == 50 and n > 0:
            fit_tmp = torch.empty((n, 96), dtype=torch.float32, device=dev)
            fit_h0 = torch.empty((n, 96), dtype=torch.float32, device=dev)
            fit_h1 = torch.empty((n, 96), dtype=torch.float32, device=dev)
            fit_gz2 = torch.empty((n, 96), dtype=torch.float32, device=dev)

        # Strict 16-byte alignment check for native `gvec4` / `gvec2` vector & atomic buffers
        _align_checks: list[Tuple[str, torch.Tensor]] = [
            ("g_red", g_red),
            ("jet", jet),
            ("f_i64", f_i64),
            ("edge_dr", edge_dr),
            ("f_edge", f_edge),
            ("f_local", f_local),
            ("fit_desc64", fit_desc64),
            ("fit_ro", fit_ro),
            ("fit_ds0", fit_ds0),
            ("fit_ds1", fit_ds1),
            ("b0_by_type_96", tables.b0_by_type_96),
            ("fb1_raw", weights.fb1_raw),
            ("fb2_raw", weights.fb2_raw),
            ("fw3_raw", weights.fw3_raw),
            ("fw0_scaled_62", weights.fw0_scaled_62),
            ("fw0_scaled_62_t64", weights.fw0_scaled_62_t64),
            ("fw0_scaled_96", weights.fw0_scaled_96),
            ("fw1_raw", weights.fw1_raw),
            ("fw1_t", weights.fw1_t),
            ("fw2_raw", weights.fw2_raw),
            ("fw2_t", weights.fw2_t),
            ("fw0_s62_pk4", weights.fw0_s62_pk4),
            ("fw1_pk4", weights.fw1_pk4),
            ("fw2_pk4", weights.fw2_pk4),
            ("fw2_t_pk4", weights.fw2_t_pk4),
            ("fw1_t_pk4", weights.fw1_t_pk4),
            ("fw0_s62_t64_pk4", weights.fw0_s62_t64_pk4),
            ("spline_tab", bound_spline),
            *zip(_OWNER4_FIELDS, owner4),
            *zip(wsk_fields, wsk),
        ]
        if k2_warps == 50 and n > 0:
            assert fit_tmp is not None and fit_h0 is not None and fit_h1 is not None and fit_gz2 is not None
            _align_checks.extend([
                ("fit_tmp", fit_tmp),
                ("fit_h0", fit_h0),
                ("fit_h1", fit_h1),
                ("fit_gz2", fit_gz2),
            ])
        for _gname, _gtensor in _align_checks:
            if (_gtensor.data_ptr() & 15) != 0:
                raise RuntimeError(
                    f"16-byte alignment required for vector tensor {_gname}, got ptr=0x{_gtensor.data_ptr():x}"
                )

        bound_spline_ptr = int(bound_spline.data_ptr())
        # Order MUST strictly match `enum Dpa4cDescSlot` (0..42) in dpa4c_kernels.mu
        desc = [
            weights.freqs.data_ptr(),             # 0:  DESC_FREQS
            weights.w1_g_raw.data_ptr(),          # 1:  DESC_W1G
            weights.w1_v_raw.data_ptr(),          # 2:  DESC_W1V
            weights.w2_raw.data_ptr(),            # 3:  DESC_W2
            tables.scale8.data_ptr(),             # 4:  DESC_SCALE8
            tables.shift8.data_ptr(),             # 5:  DESC_SHIFT8
            weights.a1.data_ptr(),                # 6:  DESC_A1
            weights.a2.data_ptr(),                # 7:  DESC_A2
            weights.wp2.data_ptr(),               # 8:  DESC_WP2
            weights.fw0_scaled_62.data_ptr(),     # 9:  DESC_FW0_S62
            weights.fw0_scaled_62_t64.data_ptr(), # 10: DESC_FW0_S62_T64
            tables.b0_by_type_96.data_ptr(),      # 11: DESC_B0_TYPE
            weights.fw1_raw.data_ptr(),           # 12: DESC_FW1
            weights.fw1_t.data_ptr(),             # 13: DESC_FW1_T
            weights.fb1_raw.data_ptr(),           # 14: DESC_FB1
            weights.fw2_raw.data_ptr(),           # 15: DESC_FW2
            weights.fw2_t.data_ptr(),             # 16: DESC_FW2_T
            weights.fb2_raw.data_ptr(),           # 17: DESC_FB2
            weights.fw3_raw.data_ptr(),           # 18: DESC_FW3
            tables.out_bias.data_ptr(),           # 19: DESC_OUT_BIAS
            act_nbr.data_ptr(),                   # 20: DESC_ACT_NBR
            act_cnt.data_ptr(),                   # 21: DESC_ACT_CNT
            red.data_ptr(),                       # 22: DESC_RED
            g_red.data_ptr(),                     # 23: DESC_G_RED
            atom_e.data_ptr(),                    # 24: DESC_ATOM_E
            vir_soa.data_ptr(),                   # 25: DESC_VIR_SOA
            weights.fw0_s62_pk4.data_ptr(),       # 26: DESC_FW0_PK4
            weights.fw1_pk4.data_ptr(),           # 27: DESC_FW1_PK4
            weights.fw2_pk4.data_ptr(),           # 28: DESC_FW2_PK4
            weights.fw2_t_pk4.data_ptr(),         # 29: DESC_FW2_T_PK4
            weights.fw1_t_pk4.data_ptr(),         # 30: DESC_FW1_T_PK4
            weights.fw0_s62_t64_pk4.data_ptr(),   # 31: DESC_FW0_T64_PK4
            jet.data_ptr(),                       # 32: DESC_JET
            bound_spline_ptr,                     # 33: DESC_SPLINE_TAB
            f_i64.data_ptr(),                     # 34: DESC_F_I64
            edge_dr_ptr,                          # 35: DESC_EDGE_DR
            act_rev_p_ptr,                        # 36: DESC_ACT_REV_P
            f_edge_ptr,                           # 37: DESC_F_EDGE
            f_local_ptr,                          # 38: DESC_F_LOCAL
            fit_desc64_ptr,                       # 39: DESC_FIT_DESC64
            fit_ro_ptr,                           # 40: DESC_FIT_RO
            fit_ds0_ptr,                          # 41: DESC_FIT_DS0
            fit_ds1_ptr,                          # 42: DESC_FIT_DS1
        ]
        desc_ptrs_dev = _pack_u64_device_table(desc, device=dev)
        pkt9k_tab: Optional[torch.Tensor] = None
        cub_e42k_s16: Optional[torch.Tensor] = None
        sq_tme_desc: Optional[torch.Tensor] = None
        sq_bias: Optional[torch.Tensor] = None
        sq_scales: Optional[torch.Tensor] = None
        if use_v7:
            raw_pkt = getattr(weights, "pkt9k_tab", None)
            if (bool(getattr(weights, "pkt9k_verified", False))
                    and isinstance(raw_pkt, torch.Tensor)
                    and raw_pkt.dtype == torch.float32
                    and raw_pkt.device == dev
                    and raw_pkt.is_contiguous()
                    and tuple(raw_pkt.shape) == (12864, 4)
                    and (raw_pkt.data_ptr() & 15) == 0):
                pkt9k_tab = raw_pkt
            raw_ce42 = getattr(weights, "cub_e42k_s16", None)
            if (bool(getattr(weights, "cub_e42k_verified", False))
                    and isinstance(raw_ce42, torch.Tensor)
                    and raw_ce42.dtype == torch.float32
                    and raw_ce42.device == dev
                    and raw_ce42.is_contiguous()
                    and tuple(raw_ce42.shape) == (5760, 4)
                    and (raw_ce42.data_ptr() & 15) == 0):
                cub_e42k_s16 = raw_ce42
            raw_sqw = getattr(weights, "sqmma_w", None)
            raw_sqb = getattr(weights, "sqmma_bias", None)
            raw_sqs = getattr(weights, "sqmma_scales", None)
            if (isinstance(raw_sqw, torch.Tensor) and raw_sqw.device == dev and raw_sqw.is_contiguous()
                    and (raw_sqw.data_ptr() & 63) == 0
                    and isinstance(raw_sqb, torch.Tensor) and raw_sqb.device == dev and raw_sqb.is_contiguous()
                    and isinstance(raw_sqs, torch.Tensor) and raw_sqs.device == dev and raw_sqs.is_contiguous()):
                cached_desc = getattr(weights, "sqmma_tme_desc", None)
                if (cached_desc is None and _LIB_IS_DRIVER_API
                        and hasattr(lib, "dpa4c_musa_encode_tme_1d")):
                    out64 = (ctypes.c_uint8 * 64)()
                    rc_tme = int(lib.dpa4c_musa_encode_tme_1d(
                        ctypes.c_void_p(raw_sqw.data_ptr()),
                        ctypes.c_uint64(raw_sqw.numel()),
                        ctypes.byref(out64),
                    ))
                    if rc_tme == 0:
                        tme_t = torch.tensor(list(bytes(out64)), dtype=torch.uint8, device=dev).contiguous()
                        if tme_t.numel() == 64 and (tme_t.data_ptr() & 63) == 0:
                            weights.sqmma_tme_desc = tme_t
                            cached_desc = tme_t
                if (isinstance(cached_desc, torch.Tensor) and cached_desc.device == dev
                        and cached_desc.dtype == torch.uint8 and cached_desc.is_contiguous()
                        and cached_desc.numel() == 64 and (cached_desc.data_ptr() & 63) == 0):
                    sq_tme_desc = cached_desc
                    sq_bias = raw_sqb
                    sq_scales = raw_sqs
        v18_nbr_slot: Optional[torch.Tensor] = None
        v18_in_cnt: Optional[torch.Tensor] = None
        v18_local: Optional[torch.Tensor] = None
        v18_mail: Optional[torch.Tensor] = None
        v18_partial_ev: Optional[torch.Tensor] = None
        v18_packet: Optional[torch.Tensor] = None
        v18_status: Optional[torch.Tensor] = None
        v18_md_packet: Optional[torch.Tensor] = None
        v18_flags = 0
        v18_max_cap = 160 if t_act <= 2 else 192
        if (
            use_v7
            and os.environ.get("DPA4C_V18_LTIER", "1") != "0"
            and k2_warps == 118
            and 4096 < n <= 16384
            and 1 <= t_act <= 3
            and 1 <= c <= v18_max_cap
            and geom16 is not None
            and sq_tme_desc is not None
            and sq_bias is not None
            and sq_scales is not None
            and (t_act <= 2 or pkt9k_tab is not None)
        ):
            pitch_v18 = (n + 31) & ~31
            rows_v18 = (n + 7) // 8
            v18_nbr_slot = torch.empty((n, c), dtype=torch.int32, device=dev)
            v18_in_cnt = torch.empty((n,), dtype=torch.int32, device=dev)
            v18_local = torch.empty((n, 3), dtype=torch.float64, device=dev)
            v18_mail = torch.zeros((160, pitch_v18, 4), dtype=torch.float32, device=dev)
            v18_partial_ev = torch.empty((10, rows_v18), dtype=torch.float64, device=dev)
            v18_packet = torch.zeros((2,), dtype=torch.int32, device=dev)
            v18_status = torch.zeros((5,), dtype=torch.int32, device=dev)
            v18_md_packet = torch.zeros((2,), dtype=torch.int32, device=dev)
            v18_flags |= 1
            if (
                os.environ.get("DPA4C_V19_LTIER", "1") != "0"
                and cub_e42k_s16 is not None
                and 1 <= c <= 160
            ):
                v18_flags |= 16
        if (
            use_v7
            and os.environ.get("DPA4C_V19_MTIER", "0") == "1"
            and k2_warps == 122
            and 1280 < n <= 2240
            and 1 <= t_act <= 3
            and 1 <= c <= (128 if t_act <= 2 else 160)
            and geom16 is not None
            and cub_e42k_s16 is not None
            and sq_tme_desc is not None
            and sq_bias is not None
            and sq_scales is not None
        ):
            v18_flags |= 32
        v7 = None
        if use_v7:
            v7 = ctypes.pointer(Dpa4cV7Ptrs(
                desc[4], desc[5], pair_tab.data_ptr(), desc[20], desc[21], efv_err_flag.data_ptr(),
                desc[6], desc[7], desc[8], desc[11], desc[14], desc[17], desc[18], desc[19],
                desc[22], desc[23], desc[24], *desc[26:32], desc[33], desc[25],
                geom16.data_ptr() if geom16 is not None else None, *(w.data_ptr() for w in owner4),
                work_buf=work_buf.data_ptr() if work_buf is not None else None,
                **{name: buf.data_ptr() for name, buf in zip(wsk_fields, wsk)},
                **{name: buf.data_ptr() for name, buf in zip(_PAIRK_FIELDS, pairk)},
                pkt9k_tab=pkt9k_tab.data_ptr() if pkt9k_tab is not None else None,
                sq_tme_desc=sq_tme_desc.data_ptr() if sq_tme_desc is not None else None,
                sq_bias=sq_bias.data_ptr() if sq_bias is not None else None,
                sq_scales=sq_scales.data_ptr() if sq_scales is not None else None,
                v18_nbr_slot=v18_nbr_slot.data_ptr() if v18_nbr_slot is not None else None,
                v18_in_cnt=v18_in_cnt.data_ptr() if v18_in_cnt is not None else None,
                v18_local=v18_local.data_ptr() if v18_local is not None else None,
                v18_mail=v18_mail.data_ptr() if v18_mail is not None else None,
                v18_partial_ev=v18_partial_ev.data_ptr() if v18_partial_ev is not None else None,
                v18_packet=v18_packet.data_ptr() if v18_packet is not None else None,
                v18_status=v18_status.data_ptr() if v18_status is not None else None,
                v18_bound_nbr_slot=None,
                v18_bound_in_cnt=None,
                v18_bound_nbr=None,
                v18_md_packet=v18_md_packet.data_ptr() if v18_md_packet is not None else None,
                cub_e42k_s16=cub_e42k_s16.data_ptr() if cub_e42k_s16 is not None else None,
                v18_flags=v18_flags,
            ))

        # Precompute immutable DESC pointee byte intervals once per context
        # to protect model weights, active tables & spline coefficients from writable output aliasing.
        immutable_ranges = tuple(
            (name, t.data_ptr(), t.data_ptr() + t.numel() * t.element_size())
            for name, t in (
                ("weights.freqs", weights.freqs),
                ("weights.w1_g_raw", weights.w1_g_raw),
                ("weights.w1_v_raw", weights.w1_v_raw),
                ("weights.w2_raw", weights.w2_raw),
                ("tables.scale8", tables.scale8),
                ("tables.shift8", tables.shift8),
                ("weights.a1", weights.a1),
                ("weights.a2", weights.a2),
                ("weights.wp2", weights.wp2),
                ("weights.fw0_scaled_62", weights.fw0_scaled_62),
                ("weights.fw0_scaled_62_t64", weights.fw0_scaled_62_t64),
                ("weights.fw0_scaled_96", weights.fw0_scaled_96),
                ("tables.b0_by_type_96", tables.b0_by_type_96),
                ("weights.fw1_raw", weights.fw1_raw),
                ("weights.fw1_t", weights.fw1_t),
                ("weights.fb1_raw", weights.fb1_raw),
                ("weights.fw2_raw", weights.fw2_raw),
                ("weights.fw2_t", weights.fw2_t),
                ("weights.fb2_raw", weights.fb2_raw),
                ("weights.fw3_raw", weights.fw3_raw),
                ("tables.out_bias", tables.out_bias),
                ("weights.fw0_s62_pk4", weights.fw0_s62_pk4),
                ("weights.fw1_pk4", weights.fw1_pk4),
                ("weights.fw2_pk4", weights.fw2_pk4),
                ("weights.fw2_t_pk4", weights.fw2_t_pk4),
                ("weights.fw1_t_pk4", weights.fw1_t_pk4),
                ("weights.fw0_s62_t64_pk4", weights.fw0_s62_t64_pk4),
                ("weights.spline_tab", bound_spline),
                *zip(_OWNER4_FIELDS, owner4),
                *zip(wsk_fields, wsk),
                *zip(_PAIRK_FIELDS, pairk),
            )
        )

        if pair_tab is not None:
            lo = pair_tab.data_ptr()
            immutable_ranges += (("weights.spline_pair_tab", lo, lo + pair_tab.numel() * pair_tab.element_size()),)
        if has_fw_p8_coal and jet_cache not in _REV_MODES:
            lo = f_edge.data_ptr()
            immutable_ranges += (("weights.fw_p8_coal", lo, lo + f_edge.numel() * f_edge.element_size()),)
        for _v18_n, _v18_t in (
            ("weights.pkt9k_tab", pkt9k_tab),
            ("weights.cub_e42k_s16", cub_e42k_s16),
            ("weights.sqmma_tme_desc", sq_tme_desc),
            ("weights.sqmma_w", getattr(weights, "sqmma_w", None)),
            ("weights.sqmma_bias", sq_bias),
            ("weights.sqmma_scales", sq_scales),
        ):
            if _v18_t is not None:
                lo = _v18_t.data_ptr()
                immutable_ranges += ((_v18_n, lo, lo + _v18_t.numel() * _v18_t.element_size()),)

    # Energy audits must keep the same FP32 fitting tree as force-only steps.
    k2_energy_mode = k2_warps
    return CandMusaContext(
        weights=weights,
        tables=tables,
        lib=lib,
        n_atoms=n,
        cap=c,
        k1_blk=k1_blk,
        k2_warps=k2_warps,
        k2_energy_mode=k2_energy_mode,
        k3_blk=k3_blk,
        jet_cache=jet_cache,
        act_nbr=act_nbr,
        act_cnt=act_cnt,
        red=red,
        g_red=g_red,
        jet=jet,
        atom_e=atom_e,
        vir_soa=vir_soa,
        f_i64=f_i64,
        f_i64_ptr=f_i64_ptr,
        edge_dr=edge_dr,
        edge_dr_ptr=edge_dr_ptr,
        act_rev_p=act_rev_p,
        act_rev_p_ptr=act_rev_p_ptr,
        f_edge=f_edge,
        f_edge_ptr=f_edge_ptr,
        f_local=f_local,
        f_local_ptr=f_local_ptr,
        dummy_e=dummy_e,
        dummy_v=dummy_v,
        md_status=md_status, efv_err_flag=efv_err_flag,
        spline_tab=bound_spline,
        spline_tab_ptr=bound_spline_ptr,
        spline_pair_tab=pair_tab,
        geom16=geom16,
        work_buf=work_buf,
        owner4=owner4,
        wsk=wsk,
        pairk=pairk,
        v7=v7,
        desc_ptrs_dev=desc_ptrs_dev,
        immutable_ranges=immutable_ranges,
        fit_desc64=fit_desc64,
        fit_desc64_ptr=fit_desc64_ptr,
        fit_ro=fit_ro,
        fit_ro_ptr=fit_ro_ptr,
        fit_ds0=fit_ds0,
        fit_ds0_ptr=fit_ds0_ptr,
        fit_ds1=fit_ds1,
        fit_ds1_ptr=fit_ds1_ptr,
        fit_tmp=fit_tmp,
        fit_h0=fit_h0,
        fit_h1=fit_h1,
        fit_gz2=fit_gz2,
        pkt9k_tab=pkt9k_tab,
        cub_e42k_s16=cub_e42k_s16,
        sq_tme_desc=sq_tme_desc,
        sq_bias=sq_bias,
        sq_scales=sq_scales,
        has_fw_p8_coal=has_fw_p8_coal,
        v18_nbr_slot=v18_nbr_slot,
        v18_in_cnt=v18_in_cnt,
        v18_local=v18_local,
        v18_mail=v18_mail,
        v18_partial_ev=v18_partial_ev,
        v18_packet=v18_packet,
        v18_status=v18_status,
        v18_md_packet=v18_md_packet,
    )


def _run_mublas_k2(
    ctx: CandMusaContext,
    atype_act_i32: torch.Tensor,
    do_e: int,
    stream_ptr: int,
    skip_ro_fwd: bool = False,
    skip_ro_bwd: bool = False,
) -> int:
    """Strict IEEE FP32 muBLAS K2 (`k2_warps == 50`): 6x torch.mm + 6..8 native `.mu` companion kernels (0 Triton JIT)."""
    assert ctx.fit_desc64 is not None and ctx.fit_ro is not None and ctx.fit_tmp is not None
    assert ctx.fit_h0 is not None and ctx.fit_h1 is not None
    assert ctx.fit_ds0 is not None and ctx.fit_ds1 is not None and ctx.fit_gz2 is not None
    w = ctx.weights
    t = ctx.tables
    n = ctx.n_atoms
    t_act = int(t.t_act)
    desc_ptr = ctx.desc_ptrs_dev.data_ptr()
    atype_ptr = atype_act_i32.data_ptr()

    if not skip_ro_fwd:
        rc = ctx.lib.dpa4c_musa_k2m_readout_fwd(
            desc_ptr, ctx.fit_desc64.data_ptr(), ctx.fit_ro.data_ptr(),
            float(w.mean_div0), float(w.mean_divp), n, stream_ptr,
        )
        if rc != 0:
            return rc
    torch.mm(ctx.fit_desc64, w.fw0_scaled_96, out=ctx.fit_tmp)
    rc = ctx.lib.dpa4c_musa_k2m_ep0(
        atype_ptr, desc_ptr, ctx.fit_tmp.data_ptr(),
        ctx.fit_h0.data_ptr(), ctx.fit_ds0.data_ptr(), n, t_act, stream_ptr,
    )
    if rc != 0:
        return rc
    torch.mm(ctx.fit_h0, w.fw1_raw, out=ctx.fit_tmp)
    rc = ctx.lib.dpa4c_musa_k2m_ep1(
        desc_ptr, ctx.fit_tmp.data_ptr(), ctx.fit_h0.data_ptr(),
        ctx.fit_h1.data_ptr(), ctx.fit_ds1.data_ptr(), n, stream_ptr,
    )
    if rc != 0:
        return rc
    torch.mm(ctx.fit_h1, w.fw2_raw, out=ctx.fit_tmp)
    rc = ctx.lib.dpa4c_musa_k2m_ep2(
        atype_ptr, desc_ptr, ctx.fit_tmp.data_ptr(), ctx.fit_h1.data_ptr(),
        ctx.fit_gz2.data_ptr(), float(w.fb3_val), n, t_act, do_e, stream_ptr,
    )
    if rc != 0:
        return rc
    torch.mm(ctx.fit_gz2, w.fw2_t, out=ctx.fit_tmp)
    # Reuse dead fit_h1 for gh1 and dead fit_h0 for gz1
    rc = ctx.lib.dpa4c_musa_k2m_ep3(
        desc_ptr, ctx.fit_tmp.data_ptr(), ctx.fit_ds1.data_ptr(),
        ctx.fit_h1.data_ptr(), ctx.fit_h0.data_ptr(), n, stream_ptr,
    )
    if rc != 0:
        return rc
    # B1 fused residual in-place: gh0 = gh1 (fit_h1) + gz1 (fit_h0) @ fw1_t (saves 1 full [N,96] HBM R+W!)
    ctx.fit_h1.addmm_(ctx.fit_h0, w.fw1_t)
    # Reuse dead fit_gz2 for gz0: gz0 = gh0 * ds0 (fvec4 B128)
    rc = ctx.lib.dpa4c_musa_k2m_ep4(
        ctx.fit_h1.data_ptr(), ctx.fit_ds0.data_ptr(),
        ctx.fit_gz2.data_ptr(), n, stream_ptr,
    )
    if rc != 0:
        return rc
    torch.mm(ctx.fit_gz2, w.fw0_scaled_62_t64, out=ctx.fit_desc64)
    if skip_ro_bwd:
        return 0
    return ctx.lib.dpa4c_musa_k2m_readout_bwd(
        desc_ptr, ctx.fit_desc64.data_ptr(), ctx.fit_ro.data_ptr(), n, stream_ptr,
    )


def _validate_spline_bindings(ctx: CandMusaContext) -> None:
    """Check cached device addresses before either kind of graph launch."""
    w = ctx.weights
    dev = w.device
    if ctx.jet_cache in _SPLINE_MODES and (
        not bool(getattr(w, "spline_verified", False))
        or ctx.spline_tab is not getattr(w, "spline_tab", None)
        or ctx.spline_tab.data_ptr() != ctx.spline_tab_ptr
        or ctx.spline_tab.dtype != torch.float32
        or ctx.spline_tab.device != dev
        or not ctx.spline_tab.is_contiguous()
        or ctx.spline_tab.numel() != _SPLINE_ELEMS
        or (ctx.spline_tab_ptr & 15) != 0
    ):
        raise ValueError(
            f"Unverified, replaced, or malformed radial spline table for jet_cache={ctx.jet_cache}"
        )
    if ctx.v7 is not None:
        pair = ctx.spline_pair_tab
        ptrs = ctx.v7.contents
        if ctx.geom16 is not None:
            _check_buf(ctx.geom16, "ctx.geom16", torch.float32, dev, (ctx.n_atoms, ctx.cap, 4))
            if ctx.geom16.data_ptr() & 255 or ctx.geom16.data_ptr() != ctx.edge_dr_ptr:
                raise ValueError("Misaligned or stale slot 35 geometry workspace")
        if (ctx.geom16.data_ptr() if ctx.geom16 is not None else None) != ptrs.geom16:
            raise ValueError("Replaced v7 geometry workspace")
        if ctx.work_buf is not None:
            _check_buf(ctx.work_buf, "ctx.work_buf", torch.float32, dev, (_s1_work_buf_floats(ctx.n_atoms),))
            if ctx.work_buf.data_ptr() & 255:
                raise ValueError("Misaligned S1/B8 workspace")
        if (ctx.work_buf.data_ptr() if ctx.work_buf is not None else None) != ptrs.work_buf:
            raise ValueError("Replaced S1/B8 workspace")
        if ctx.owner4:
            if len(ctx.owner4) != len(_OWNER4_FIELDS):
                raise ValueError("Incomplete owner4 buffer tuple")
            for name, tensor in zip(_OWNER4_FIELDS, ctx.owner4):
                _check_buf(tensor, f"owner4.{name}", torch.float32, dev, _OWNER4_SHAPES[name])
                if (tensor is not getattr(w, name, None) or (tensor.data_ptr() & 15) != 0
                        or tensor.data_ptr() != getattr(ptrs, name)):
                    raise ValueError(f"Replaced or misaligned owner4 buffer {name}")
        elif any(getattr(ptrs, name) is not None for name in _OWNER4_FIELDS):
            raise ValueError("Unexpected non-null owner4 buffer pointer")
        fields = _WSK_FIELDS.get(ctx.k2_warps, ())
        if ctx.wsk:
            if len(ctx.wsk) != len(fields):
                raise ValueError("Incomplete WSK4 buffer tuple")
            for name, tensor, shape in zip(fields, ctx.wsk, _OWNER4_SHAPES.values()):
                _check_buf(tensor, f"weights.{name}", torch.float32, dev, shape)
                if (tensor is not getattr(w, name, None) or tensor.data_ptr() & 15
                        or tensor.data_ptr() != getattr(ptrs, name)):
                    raise ValueError(f"Replaced or misaligned WSK4 buffer {name}")
        elif any(getattr(ptrs, name) is not None for name in fields):
            raise ValueError("Unexpected non-null WSK4 buffer pointer")
        if ctx.pairk:
            if len(ctx.pairk) != len(_PAIRK_FIELDS):
                raise ValueError("Incomplete pairk buffer tuple")
            for name, tensor in zip(_PAIRK_FIELDS, ctx.pairk):
                _check_buf(tensor, f"weights.{name}", torch.float32, dev, _PAIRK_SHAPES[name])
                if (tensor is not getattr(w, name, None) or (tensor.data_ptr() & 15) != 0
                        or tensor.data_ptr() != getattr(ptrs, name)):
                    raise ValueError(f"Replaced or misaligned pairk buffer {name}")
        elif any(getattr(ptrs, name) is not None for name in _PAIRK_FIELDS):
            raise ValueError("Unexpected non-null pairk buffer pointer")
        if (pair is None or pair is not w.spline_pair_tab or pair.data_ptr() != ptrs.pairs
                or pair.dtype != torch.float32 or pair.device != dev or not pair.is_contiguous()
                or pair.numel() != _SPLINE_ELEMS or ctx.efv_err_flag.data_ptr() != ptrs.err
                or ctx.spline_tab.data_ptr() != ptrs.spline_tab or ctx.vir_soa.data_ptr() != ptrs.vir_soa):
            raise ValueError("Replaced or malformed v7 spline, virial or EFV latch binding")
        if (ctx.pkt9k_tab.data_ptr() if ctx.pkt9k_tab is not None else None) != ptrs.pkt9k_tab:
            raise ValueError("Replaced v18 pkt9k_tab binding")
        if (ctx.cub_e42k_s16.data_ptr() if ctx.cub_e42k_s16 is not None else None) != ptrs.cub_e42k_s16:
            raise ValueError("Replaced v19 cub_e42k_s16 binding")
        if (ctx.sq_tme_desc.data_ptr() if ctx.sq_tme_desc is not None else None) != ptrs.sq_tme_desc:
            raise ValueError("Replaced v18 sq_tme_desc binding")
        if (ctx.sq_bias.data_ptr() if ctx.sq_bias is not None else None) != ptrs.sq_bias:
            raise ValueError("Replaced v18 sq_bias binding")
        if (ctx.sq_scales.data_ptr() if ctx.sq_scales is not None else None) != ptrs.sq_scales:
            raise ValueError("Replaced v18 sq_scales binding")


def triclinic_mask_launcher():
    """Resolve once outside capture. MD-only installations can use native all-pairs."""
    if os.environ.get("DPA4C_V7") == "0":
        return None
    try:
        lib = get_library()
    except (OSError, RuntimeError):
        return None
    fn = getattr(lib, "dpa4c_musa_v11_nblist_triclinic_mask", None)
    if fn is None or not _LIB_IS_DRIVER_API or not lib.dpa4c_musa_v7_loaded():
        return None

    def launch(x, shifts, radius, nbr, cnt, err, gate, planes, zero):
        n, cap = nbr.shape
        ns = shifts.shape[0]
        dev = x.device
        if dev.type != "musa":
            raise ValueError("Triclinic mask requires MUSA buffers")
        for name, tensor, shape in (("x", x, (n, 3)), ("shifts", shifts, (ns, 3)),
                                    ("radius", radius, (1,)), ("planes", planes, (3, 4))):
            _check_buf(tensor, name, torch.float64, dev, shape)
        for name, tensor, shape in (("nbr", nbr, (n, cap)), ("cnt", cnt, (n,)), ("err", err, (1,)),
                                    ("gate", gate, (1,))):
            _check_buf(tensor, name, torch.int32, dev, shape)
        _check_all_disjoint((("nbr", nbr), ("cnt", cnt), ("err", err)),
                            (("x", x), ("shifts", shifts), ("radius", radius), ("gate", gate), ("planes", planes)))
        with torch.musa.device(dev):
            rc = fn(*(v.data_ptr() for v in (x, shifts, radius, nbr, cnt, err, gate, planes)),
                    n, ns, zero, cap, _current_stream_ptr(dev))
        if rc:
            raise RuntimeError(f"Triclinic mask failed (rc={rc}): {_last_lib_err(lib)}")

    return launch


class V10MD:
    """Fixed device addresses for one production context and all its graph lengths."""

    def __init__(self, ctx, nl, capacity, rng_state, seed, params, atype, x, x_alt, vel, force,
                 mass, inv_mass, sqrt_invm, perm, ke_accum):
        _validate_spline_bindings(ctx)
        n, cap, t = ctx.n_atoms, ctx.cap, int(ctx.tables.t_act)
        dev = ctx.weights.device
        pitch = (n + 31) & ~31
        if (n <= 0 or (ctx.v7 is None and (x_alt is not None or n <= 4096))
                or not 1 <= capacity <= min(65535, 0x7fffffff // (3 * pitch))):
            raise ValueError("Invalid v10 tape context or capacity")
        self.ctx = ctx
        self.tape = torch.empty((capacity, 3, pitch), dtype=torch.float32, device=dev)
        self.mail_epoch = rng_state[1:2]
        self.epoch_bound = 1
        self.mail_ovf = None
        self.mail_changed = False
        self.disable_pure95 = False
        self.half_edge = (ctx.v7 is not None and x_alt is None and ctx.k2_warps == 118
                          and 4096 < n <= 16384 and t <= 3 and cap <= 256
                          and nl.unique_image and nl.half_edge_ok)
        lt_flags = _ltier_flags() if self.half_edge else 0
        v18_cap_lim = 160 if t <= 2 else 192
        self.v18_x6 = bool(
            self.half_edge and (lt_flags & 16) and ctx.v7 is not None and (int(ctx.v7.contents.v18_flags) & 1)
            and 1 <= cap <= v18_cap_lim and 1 <= nl.n_shifts <= 32
        )
        self.v19_ltier = bool(
            self.v18_x6 and (int(ctx.v7.contents.v18_flags) & 16) and 1 <= cap <= 160
        )
        if not self.v18_x6 and ctx.v7 is not None and (int(ctx.v7.contents.v18_flags) & 1):
            ctx.disable_v18_ltier()
        w2_flags = (lt_flags | (128 if self.v18_x6 else 0) | (512 if self.v19_ltier else 0)) if self.half_edge else _stier_flags(ctx, n, t, cap, nl.n_shifts, x_alt is not None)
        work = dict(atype=atype, nbr=nl.nbr_packed, cnt=nl.nbr_cnt, shifts=nl.shifts_gpu,
                    desc=ctx.desc_ptrs_dev, x_ref=nl.x_ref, vel=vel, force=force, mass=mass,
                    inv_mass=inv_mass, sqrt_invm=sqrt_invm, perm=perm, ke_accum=ke_accum,
                    params=params, seed=seed, rng_state=rng_state, status=nl.status[:4], tape=self.tape)
        if self.half_edge:
            self.nbr_slot = torch.empty_like(nl.nbr_packed)
            self.in_cnt = torch.empty_like(nl.nbr_cnt)
            self.mail = torch.zeros((160 if self.v18_x6 else 64, pitch, 4), dtype=torch.float32, device=dev)
            self.local = torch.empty_like(force)
            work.update(nbr_slot=self.nbr_slot, in_cnt=self.in_cnt, mail=self.mail, local=self.local)
            if self.v18_x6:
                ctx.bind_v18_slots(nl.nbr_packed, self.nbr_slot, self.in_cnt)
        if self.half_edge and (w2_flags & 1):
            # Geometry travels in the companion pointer record, not the MD
            # record. Check both records once before any eager or captured use.
            p = ctx.v7.contents
            for name, buf, dtype, shape in (
                ("geom16", ctx.geom16, torch.float32, (n, cap, 4)),
                ("act_cnt", ctx.act_cnt, torch.int32, (n,)),
                ("act_nbr", ctx.act_nbr, torch.int32, (n, cap)),
                ("red", ctx.red, torch.float32, (n, 48)),
                ("g_red", ctx.g_red, torch.float32, (n, 48)),
                ("scale", ctx.tables.scale8, torch.float32, (t*t, 8)),
                ("shift", ctx.tables.shift8, torch.float32, (t*t, 8)),
            ):
                if buf is None or not getattr(p, name) or getattr(p, name) != buf.data_ptr():
                    raise ValueError(f"Missing or stale L-tier binding {name}")
                _check_buf(buf, name, dtype, dev, shape)
            _check_buf(self.nbr_slot, "nbr_slot", torch.int32, dev, (n, cap))
            _check_buf(self.in_cnt, "in_cnt", torch.int32, dev, (n,))
            _check_buf(self.local, "local", torch.float64, dev, (n, 3))
            _check_buf(self.mail, "mail", torch.float32, dev, (160 if self.v18_x6 else 64, pitch, 4))
            if (p.g_red | p.geom16 | p.pairs | p.spline_tab | self.mail.data_ptr()) & 15:
                raise ValueError("Misaligned L-tier vector binding")
        # Owner assignment may precede the first directed EFV. Validate the
        # neighbor buffers before the driver can read them.
        _check_buf(atype, "atype", torch.int32, dev, (n,))
        _check_buf(nl.nbr_packed, "nbr", torch.int32, dev, (n, cap))
        _check_buf(nl.nbr_cnt, "cnt", torch.int32, dev, (n,))
        _check_buf(nl.shifts_gpu, "shifts", torch.float64, dev, (nl.n_shifts, 3))
        for name in ("mass", "inv_mass", "sqrt_invm", "ke_accum", "perm"):
            _check_buf(work[name], name, torch.int64 if name == "perm" else torch.float64, dev, (n,))
        for name, tensor in (("x", x), ("x_alt", x_alt), ("vel", vel), ("force", force), ("x_ref", nl.x_ref)):
            if tensor is not None:
                _check_buf(tensor, name, torch.float64, dev, (n, 3))
        _check_buf(params, "params", torch.float64, dev, (7,))
        _check_buf(seed, "seed", torch.int64, dev, (2,))
        _check_buf(rng_state, "rng_state", torch.int32, dev, (2,))
        _check_buf(nl.status, "status", torch.int32, dev, (5,))
        bound = dict(work, x=x, act_nbr=ctx.act_nbr, act_cnt=ctx.act_cnt, red=ctx.red,
                     g_red=ctx.g_red, err=ctx.efv_err_flag, geom=ctx.geom16, work_buf=ctx.work_buf, x_alt=x_alt)
        _check_all_disjoint([(k, v) for k, v in bound.items() if v is not None], [], ctx.immutable_ranges)
        self.bound = bound
        self.args = Dpa4cV10MD(**{name: buf.data_ptr() for name, buf in work.items()},
                              w2_flags=w2_flags,
                              x0=x.data_ptr() if (w2_flags & 64) else None,
                              x1=x_alt.data_ptr() if (w2_flags & 64) else None,
                              n=n, t=t, cap=cap, ns=nl.n_shifts, mode=ctx.k2_warps, capacity=capacity,
                              fb3=ctx.weights.fb3_val, mean0=ctx.weights.mean_div0, meanp=ctx.weights.mean_divp)

    @property
    def wants_typed(self):
        a = self.args
        limit = 2016 if os.getenv("DPA4C_W2_TYPED_2240") == "0" else 2240
        return (a.mode == 122 and not self.half_edge and len(self.ctx.owner4) == 6
                and 1 <= a.n <= limit and 1 <= a.t <= 3 and 1 <= a.cap <= 192 and 1 <= a.ns <= 1024)

    def _typed_ptr(self, nbr_fast, typed_valid):
        if not (typed_valid and nbr_fast is not None and self.wants_typed):
            return None
        try:
            _check_buf(nbr_fast, "nbr_fast", torch.int32, self.ctx.weights.device, (self.args.n, self.args.cap))
            _check_all_disjoint([("nbr_fast", nbr_fast)],
                                [(k, v) for k, v in self.bound.items() if v is not None], self.ctx.immutable_ranges)
        except (AttributeError, TypeError, ValueError):
            return None
        return nbr_fast.data_ptr()

    @property
    def pack_tj(self):
        # Match pack_tj() in the driver using the same immutable launch dimensions.
        return self.half_edge and self.args.ns <= 32 and self.args.t <= 4

    @property
    def pure95_active(self):
        a = self.args
        return bool(self.half_edge and not self.disable_pure95 and self.pack_tj
                    and not a.mail_ovf and 1 <= a.cap <= 160 and 1 <= a.t <= 3
                    and 1 <= a.ns <= 32 and a.mode == 118
                    and (bool(a.w2_flags & 128) or (a.w2_flags & 51) == 19))

    def force_wscan_chunk(self):
        self.disable_pure95 = True
        if self.v18_x6:
            self.v18_x6 = False
            self.v19_ltier = False
            self.args.w2_flags &= ~(128 | 512)
            self.ctx.disable_v18_ltier()
            self.mail[:64].zero_()
        if self.half_edge and self.args.w2_flags & 16:
            self.args.w2_flags = (self.args.w2_flags & ~16) | 32

    def resize_mail(self, wide):
        """Switch slot encoding only at a host rebuild boundary, before graph capture."""
        if wide and self.v18_x6:
            self.v18_x6 = False
            self.v19_ltier = False
            self.args.w2_flags &= ~(128 | 512)
            self.ctx.disable_v18_ltier()
            self.mail[:64].zero_()
        if wide and self.mail_ovf is None:
            pitch = (self.args.n + 31) & ~31
            self.mail_ovf = torch.zeros((128, pitch, 4), dtype=torch.float32, device=self.ctx.weights.device)
            self.bound["mail_ovf"] = self.mail_ovf
        self.args.mail_ovf = self.mail_ovf.data_ptr() if wide else None
        self.mail_changed = True

    def disable_half_edge(self):
        self.half_edge = False
        self.v18_x6 = False
        self.v19_ltier = False
        self.args.w2_flags &= ~(128 | 512)
        self.ctx.disable_v18_ltier()
        self.args.mail = self.args.mail_ovf = None

    def reserve_epochs(self, steps):
        # A conservative host bound includes speculative attempts and warmup.
        # The device counter itself advances only on actual generator launches.
        if self.epoch_bound + steps >= 1 << 30:
            if self.half_edge:
                self.mail.zero_()
                if self.mail_ovf is not None:
                    self.mail_ovf.zero_()
            self.mail_epoch.fill_(1)
            self.epoch_bound = 1
        self.epoch_bound += steps

    def _launch(self, fn, *args):
        with torch.musa.device(self.ctx.weights.device):
            rc = fn(ctypes.byref(self.args), *args, _current_stream_ptr(self.ctx.weights.device))
        if rc:
            raise RuntimeError(f"{fn.__name__} failed (rc={rc}): {_last_lib_err(self.ctx.lib)}")

    def probe_k1(self, x):
        """Check identical coordinates and owner slots before the first graph."""
        import numpy as np

        ctx, mode = self.ctx, self.args.w2_flags
        if not (mode & 1):
            return
        if not self.pack_tj or self.args.mail_ovf:
            raise RuntimeError("Expected a packed 64-slot K1 probe")

        def front(variant):
            self.args.w2_flags = variant
            print(f"W2_FRONT_START mask={variant} n={self.args.n} t={self.args.t} cap={self.args.cap}", flush=True)
            self._launch(ctx.lib.dpa4c_musa_w2_probe, ctx.v7, x.data_ptr())
            if ctx.efv_err_flag.item():
                raise RuntimeError(f"W2 front device latch, mask={variant}")
            counts = ctx.act_cnt.cpu().numpy()
            if (counts < 0).any() or (counts > ctx.cap).any():
                raise RuntimeError("Invalid W2 owner counts")
            active = np.arange(ctx.cap) < counts[:, None]
            packets = ctx.geom16.cpu().numpy()[active]
            red = ctx.red.cpu().numpy()
            if not np.isfinite(packets).all() or not np.isfinite(red).all():
                raise RuntimeError(f"Nonfinite W2 front, mask={variant}")
            if variant & 1:
                words = packets[:, 3].view(np.uint32)
                if not ((words & 0xfc000000) == 0x3c000000).all():
                    raise RuntimeError("Missing edge16 marker")
                tags = words & 0x03ffffff
            else:
                tags = ctx.act_nbr.cpu().numpy()[active]
            sym = self.args.front_symbol.decode() if self.args.front_symbol else "?"
            return counts, tags, red, packets, sym

        try:
            count, tags, red, packets, ref_sym = front(0)
            # Do not let a missing candidate write inherit a valid baseline.
            ctx.act_cnt.fill_(-1)
            ctx.act_nbr.fill_(-1)
            ctx.geom16.zero_()
            ctx.red.fill_(float("nan"))
            got, labels, actual, geom, cand_sym = front(mode)
            for name, a, b in (("count", count, got), ("tag", tags, labels), ("RED", red, actual)):
                if not np.array_equal(a, b):
                    neq = a != b
                    nz = np.flatnonzero(neq)
                    idx = np.unravel_index(int(nz[0]), a.shape)
                    cols = sorted(set(np.where(neq)[-1].tolist()))[:12] if a.ndim == 2 else []
                    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
                    max_abs = float(diff.max())
                    a0, b0 = a[idx], b[idx]
                    raise RuntimeError(
                        f"W2 {name} mismatch, mask={mode} ({ref_sym} vs {cand_sym}): "
                        f"diffs={len(nz)}/{a.size} max_abs={max_abs:.3e} "
                        f"cols={cols} first={idx} ref={a0!r} got={b0!r}"
                    )
            # Compare physical displacement using the frozen unit vector
            # and radius. Exact force/RED gates run separately in MD.
            delta = np.abs(packets[:, :3] * packets[:, 3:] - geom[:, :3])
            if (delta > 1.e-6).any():
                raise RuntimeError("W2 edge16 displacement mismatch")
            red_max = float(np.abs(red.astype(np.float64) - actual.astype(np.float64)).max())
            print(f"W2_FRONT_PASS {cand_sym} (vs {ref_sym}) edges={len(tags)} RED_max={red_max:.3e}", flush=True)
        finally:
            self.args.w2_flags = mode

    def assign(self, gated):
        self._launch(self.ctx.lib.dpa4c_musa_v10_assign, int(gated))

    def generate(self, steps):
        _validate_spline_bindings(self.ctx)
        self._launch(self.ctx.lib.dpa4c_musa_v10_generate, steps)

    def step(self, x, x_out, sub_step, steps, final=0, advance_steps=0, *, nbr_fast=None, typed_valid=False):
        # Only the front receives the optional sidecar. Raw NBR stays bound for every fallback.
        directed = x_out is not None or (final == 2 and not self.half_edge)
        self.args.nbr_fast = self._typed_ptr(nbr_fast, typed_valid) if directed else None
        self._launch(self.ctx.lib.dpa4c_musa_v10_step, self.ctx.v7, x.data_ptr(),
                     x_out.data_ptr() if x_out is not None else None, sub_step, steps, int(final), advance_steps)


def compute_efv_inplace(
    ctx: CandMusaContext,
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
    """Zero-allocation, zero-host-sync, MUSAGraph-capturable native MUSA evaluation."""
    n = ctx.n_atoms
    w = ctx.weights
    t = ctx.tables
    dev = w.device
    do_e = 1 if (compute_energy and energy_out_f64 is not None) else 0
    do_v = 1 if (compute_virial and virial_out_f64 is not None) else 0
    if do_e:
        assert energy_out_f64 is not None
        if energy_out_f64.dtype != torch.float64 or energy_out_f64.device != dev or energy_out_f64.numel() < 1 or not energy_out_f64.is_contiguous():
            raise ValueError("energy_out_f64 must be a contiguous float64 tensor on ctx device with >=1 element")
    if do_v:
        assert virial_out_f64 is not None
        if virial_out_f64.dtype != torch.float64 or virial_out_f64.device != dev or virial_out_f64.numel() < 9 or not virial_out_f64.is_contiguous():
            raise ValueError("virial_out_f64 must be a contiguous float64 tensor on ctx device with >=9 elements")

    if n == 0:
        z_writables: list[Tuple[str, torch.Tensor]] = []
        if do_e:
            assert energy_out_f64 is not None
            z_writables.append(("energy_out_f64", energy_out_f64))
        if do_v:
            assert virial_out_f64 is not None
            z_writables.append(("virial_out_f64", virial_out_f64))
        if z_writables:
            z_readonlys: list[Tuple[str, torch.Tensor]] = [
                ("coords_f64", coords_f64),
                ("atype_act_i32", atype_act_i32),
                ("nbr_packed_i32", nbr_packed_i32),
                ("nbr_cnt_i32", nbr_cnt_i32),
                ("shifts_f64", shifts_f64),
                ("ctx.desc_ptrs_dev", ctx.desc_ptrs_dev),
            ]
            if rev_slot_i32 is not None:
                z_readonlys.append(("rev_slot_i32", rev_slot_i32))
            _check_all_disjoint(z_writables, z_readonlys, ctx.immutable_ranges)
        if do_e:
            assert energy_out_f64 is not None
            energy_out_f64.reshape(-1)[:1].zero_()
        if do_v:
            assert virial_out_f64 is not None
            virial_out_f64.reshape(-1)[:9].zero_()
        return

    if int(t.t_act) <= 0:
        raise ValueError(f"Active type table must be non-empty when N={n} > 0, got t_act={t.t_act}")
    if ctx.jet_cache in _JET_MODES and ctx.cap > 0 and ctx.jet.numel() < n * ctx.cap * 16:
        raise ValueError(
            f"ctx.jet too small for jet_cache={ctx.jet_cache}: got {ctx.jet.numel()} elems, need >= {n * ctx.cap * 16}"
        )
    if ctx.jet_cache in _ATOMIC_F_MODES:
        if ctx.f_i64_dirty:
            raise RuntimeError(f"ctx.f_i64 is poisoned after a previous failed jet_cache={ctx.jet_cache} launch; recreate context")
        need_f_i64 = 4 * (((n + 31) // 32) * 32)
        if (
            ctx.f_i64.data_ptr() != ctx.f_i64_ptr
            or ctx.f_i64.dtype != torch.int64
            or ctx.f_i64.device != dev
            or not ctx.f_i64.is_contiguous()
            or ctx.f_i64.numel() < need_f_i64
            or (ctx.f_i64_ptr & 15) != 0
        ):
            raise ValueError(
                f"Replaced or malformed ctx.f_i64 buffer for jet_cache={ctx.jet_cache}: need contiguous 16B-aligned int64 with >= {need_f_i64} elems"
            )
    if ctx.jet_cache in _EDR_MODES and ctx.cap > 0:
        need_edr = n * ctx.cap * 4
        if (
            ctx.edge_dr.data_ptr() != ctx.edge_dr_ptr
            or ctx.edge_dr.dtype != torch.float32
            or ctx.edge_dr.device != dev
            or not ctx.edge_dr.is_contiguous()
            or ctx.edge_dr.numel() < need_edr
            or (ctx.edge_dr_ptr & 15) != 0
        ):
            raise ValueError(
                f"Replaced or malformed ctx.edge_dr buffer for jet_cache={ctx.jet_cache}: need contiguous 16B-aligned float32 with >= {need_edr} elems"
            )
    if ctx.jet_cache in _REV_MODES and ctx.cap > 0:
        if rev_slot_i32 is None:
            raise ValueError(f"rev_slot_i32 is required for jet_cache={ctx.jet_cache} when cap={ctx.cap} > 0")
        _check_buf(rev_slot_i32, "rev_slot_i32", torch.int32, dev, (n, ctx.cap))
        if (
            ctx.act_rev_p.data_ptr() != ctx.act_rev_p_ptr
            or ctx.act_rev_p.dtype != torch.int32
            or ctx.act_rev_p.device != dev
            or not ctx.act_rev_p.is_contiguous()
            or ctx.act_rev_p.numel() < n * ctx.cap
        ):
            raise ValueError(f"Replaced or malformed ctx.act_rev_p buffer for jet_cache={ctx.jet_cache}")
        if (
            ctx.f_edge.data_ptr() != ctx.f_edge_ptr
            or ctx.f_edge.dtype != torch.float32
            or ctx.f_edge.device != dev
            or not ctx.f_edge.is_contiguous()
            or ctx.f_edge.numel() < n * ctx.cap * 4
            or (ctx.f_edge_ptr & 15) != 0
        ):
            raise ValueError(f"Replaced or malformed ctx.f_edge buffer for jet_cache={ctx.jet_cache}")
        if (
            ctx.f_local.data_ptr() != ctx.f_local_ptr
            or ctx.f_local.dtype != torch.float64
            or ctx.f_local.device != dev
            or not ctx.f_local.is_contiguous()
            or ctx.f_local.numel() < n * 3
            or (ctx.f_local_ptr & 15) != 0
        ):
            raise ValueError(f"Replaced or malformed ctx.f_local buffer for jet_cache={ctx.jet_cache}")
    if ctx.k2_warps in _DECOUPLED_FIT_MODES:
        if (
            ctx.fit_desc64.data_ptr() != ctx.fit_desc64_ptr
            or ctx.fit_desc64.dtype != torch.float32
            or ctx.fit_desc64.device != dev
            or not ctx.fit_desc64.is_contiguous()
            or ctx.fit_desc64.numel() < n * 64
            or (ctx.fit_desc64_ptr & 15) != 0
            or ctx.fit_ro.data_ptr() != ctx.fit_ro_ptr
            or ctx.fit_ro.dtype != torch.float32
            or ctx.fit_ro.device != dev
            or not ctx.fit_ro.is_contiguous()
            or ctx.fit_ro.numel() < n * 112
            or (ctx.fit_ro_ptr & 15) != 0
        ):
            raise ValueError(f"Replaced or malformed decoupled K2 fit_desc64/fit_ro buffers for k2_warps={ctx.k2_warps}")
    if ctx.k2_warps in _DECOUPLED_DS_MODES:
        if (
            ctx.fit_ds0.data_ptr() != ctx.fit_ds0_ptr
            or ctx.fit_ds0.dtype != torch.float32
            or ctx.fit_ds0.device != dev
            or not ctx.fit_ds0.is_contiguous()
            or ctx.fit_ds0.numel() < n * 96
            or (ctx.fit_ds0_ptr & 15) != 0
            or ctx.fit_ds1.data_ptr() != ctx.fit_ds1_ptr
            or ctx.fit_ds1.dtype != torch.float32
            or ctx.fit_ds1.device != dev
            or not ctx.fit_ds1.is_contiguous()
            or ctx.fit_ds1.numel() < n * 96
            or (ctx.fit_ds1_ptr & 15) != 0
        ):
            raise ValueError(f"Replaced or malformed decoupled K2 fit_ds0/fit_ds1 buffers for k2_warps={ctx.k2_warps}")
    _validate_spline_bindings(ctx)
    ns = int(shifts_f64.shape[0])
    if not (1 <= ns <= 1024):
        raise ValueError(f"shifts_f64 count must be in [1, 1024] for 10-bit packing, got {ns}")
    _check_buf(coords_f64, "coords_f64", torch.float64, dev, (n, 3))
    _check_buf(atype_act_i32, "atype_act_i32", torch.int32, dev, (n,))
    _check_buf(nbr_packed_i32, "nbr_packed_i32", torch.int32, dev, (n, ctx.cap))
    _check_buf(nbr_cnt_i32, "nbr_cnt_i32", torch.int32, dev, (n,))
    _check_buf(shifts_f64, "shifts_f64", torch.float64, dev, (ns, 3))
    _check_buf(forces_out_f64, "forces_out_f64", torch.float64, dev, (n, 3))

    efv_writables: list[Tuple[str, torch.Tensor]] = [
        ("forces_out_f64", forces_out_f64),
        ("ctx.act_nbr", ctx.act_nbr),
        ("ctx.act_cnt", ctx.act_cnt),
        ("ctx.red", ctx.red),
        ("ctx.g_red", ctx.g_red),
        ("ctx.efv_err_flag", ctx.efv_err_flag),
    ]
    if ctx.geom16 is not None:
        efv_writables.append(("ctx.geom16", ctx.geom16))
    if ctx.work_buf is not None:
        efv_writables.append(("ctx.work_buf", ctx.work_buf))
    for _v18_wn, _v18_wt in (
        ("ctx.v18_nbr_slot", ctx.v18_nbr_slot),
        ("ctx.v18_in_cnt", ctx.v18_in_cnt),
        ("ctx.v18_local", ctx.v18_local),
        ("ctx.v18_mail", ctx.v18_mail),
        ("ctx.v18_partial_ev", ctx.v18_partial_ev),
        ("ctx.v18_packet", ctx.v18_packet),
        ("ctx.v18_status", ctx.v18_status),
    ):
        if _v18_wt is not None:
            efv_writables.append((_v18_wn, _v18_wt))
    if ctx.jet_cache in _JET_MODES:
        efv_writables.append(("ctx.jet", ctx.jet))
    if ctx.jet_cache in _ATOMIC_F_MODES:
        efv_writables.append(("ctx.f_i64", ctx.f_i64))
    if ctx.jet_cache in _EDR_MODES:
        efv_writables.append(("ctx.edge_dr", ctx.edge_dr))
    if ctx.jet_cache in _REV_MODES and ctx.cap > 0:
        efv_writables.extend([
            ("ctx.act_rev_p", ctx.act_rev_p),
            ("ctx.f_edge", ctx.f_edge),
            ("ctx.f_local", ctx.f_local),
        ])
    if ctx.k2_warps in _DECOUPLED_FIT_MODES:
        efv_writables.extend([
            ("ctx.fit_desc64", ctx.fit_desc64),
            ("ctx.fit_ro", ctx.fit_ro),
        ])
    if ctx.k2_warps in _DECOUPLED_DS_MODES:
        efv_writables.extend([
            ("ctx.fit_ds0", ctx.fit_ds0),
            ("ctx.fit_ds1", ctx.fit_ds1),
        ])
    if ctx.k2_warps == 50:
        assert ctx.fit_tmp is not None and ctx.fit_h0 is not None and ctx.fit_h1 is not None and ctx.fit_gz2 is not None
        efv_writables.extend([
            ("ctx.fit_tmp", ctx.fit_tmp),
            ("ctx.fit_h0", ctx.fit_h0),
            ("ctx.fit_h1", ctx.fit_h1),
            ("ctx.fit_gz2", ctx.fit_gz2),
        ])
    if do_e:
        assert energy_out_f64 is not None
        efv_writables.append(("energy_out_f64", energy_out_f64))
        efv_writables.append(("ctx.atom_e", ctx.atom_e))
    if do_v:
        assert virial_out_f64 is not None
        efv_writables.append(("virial_out_f64", virial_out_f64))
        efv_writables.append(("ctx.vir_soa", ctx.vir_soa))
    efv_readonlys: list[Tuple[str, torch.Tensor]] = [
        ("coords_f64", coords_f64),
        ("atype_act_i32", atype_act_i32),
        ("nbr_packed_i32", nbr_packed_i32),
        ("nbr_cnt_i32", nbr_cnt_i32),
        ("shifts_f64", shifts_f64),
        ("ctx.desc_ptrs_dev", ctx.desc_ptrs_dev),
    ]
    if ctx.jet_cache in _REV_MODES and rev_slot_i32 is not None:
        efv_readonlys.append(("rev_slot_i32", rev_slot_i32))
    _check_all_disjoint(efv_writables, efv_readonlys, ctx.immutable_ranges)

    e_ptr = energy_out_f64.data_ptr() if do_e else ctx.dummy_e.data_ptr()
    v_ptr = virial_out_f64.data_ptr() if do_v else ctx.dummy_v.data_ptr()
    err_ptr = ctx.efv_err_flag.data_ptr()
    rev_ptr = rev_slot_i32.data_ptr() if (ctx.jet_cache in _REV_MODES and rev_slot_i32 is not None) else 0

    with torch.musa.device(dev):
        stream_ptr = _current_stream_ptr(dev)
        if ctx.k2_warps == 50:
            spline_fast_py = (0 < n <= 16384 and 0 < int(t.t_act) <= 8 and 0 < ctx.cap <= 256 and 1 <= ns <= 1024)
            if ctx.jet_cache in _REV_MODES:
                rc = ctx.lib.dpa4c_musa_k1_flag_ro_rev(
                    coords_f64.data_ptr(),
                    atype_act_i32.data_ptr(),
                    nbr_packed_i32.data_ptr(),
                    nbr_cnt_i32.data_ptr(),
                    rev_ptr,
                    shifts_f64.data_ptr(),
                    ctx.desc_ptrs_dev.data_ptr(),
                    err_ptr,
                    float(w.mean_div0),
                    float(w.mean_divp),
                    n, int(t.t_act), ctx.cap, ns, ctx.k1_blk, ctx.jet_cache, 1, stream_ptr,
                )
            else:
                rc = ctx.lib.dpa4c_musa_k1_flag_ex(
                    coords_f64.data_ptr(),
                    atype_act_i32.data_ptr(),
                    nbr_packed_i32.data_ptr(),
                    nbr_cnt_i32.data_ptr(),
                    shifts_f64.data_ptr(),
                    ctx.desc_ptrs_dev.data_ptr(),
                    err_ptr,
                    n, int(t.t_act), ctx.cap, ns, ctx.k1_blk, ctx.jet_cache, stream_ptr,
                    float(w.fb3_val), float(w.mean_div0), float(w.mean_divp), do_e, ctx.k2_warps, ctx.v7,
                )
            if rc == 0:
                rc = _run_mublas_k2(
                    ctx,
                    atype_act_i32,
                    do_e,
                    stream_ptr,
                    skip_ro_fwd=(spline_fast_py and ctx.jet_cache in _FUSE_RO_FWD_MODES),
                    skip_ro_bwd=(spline_fast_py and ctx.jet_cache in _FUSE_RO_BWD_MODES),
                )
            if rc == 0:
                rc = ctx.lib.dpa4c_musa_k3_only_ex(
                    coords_f64.data_ptr(),
                    atype_act_i32.data_ptr(),
                    shifts_f64.data_ptr(),
                    ctx.desc_ptrs_dev.data_ptr(),
                    forces_out_f64.data_ptr(),
                    n, int(t.t_act), ctx.cap, ns, do_v, ctx.k3_blk, ctx.jet_cache, stream_ptr,
                )
            if rc == 0 and (do_e or do_v):
                rc = ctx.lib.dpa4c_musa_k4_reduce_ev_only(
                    ctx.desc_ptrs_dev.data_ptr(), e_ptr, v_ptr, n, do_e, do_v, stream_ptr,
                )
        else:
            rc = ctx.lib.dpa4c_musa_step_efv_v7(
                coords_f64.data_ptr(),
                atype_act_i32.data_ptr(),
                nbr_packed_i32.data_ptr(),
                nbr_cnt_i32.data_ptr(),
                rev_ptr,
                shifts_f64.data_ptr(),
                ctx.desc_ptrs_dev.data_ptr(),
                forces_out_f64.data_ptr(),
                e_ptr,
                v_ptr,
                err_ptr,
                float(w.fb3_val),
                float(w.mean_div0),
                float(w.mean_divp),
                n,
                int(t.t_act),
                ctx.cap,
                ns,
                do_e,
                do_v,
                ctx.k1_blk,
                ctx.k2_warps,
                ctx.k3_blk,
                ctx.jet_cache,
                stream_ptr,
                ctx.v7,
            )
    if rc != 0:
        if ctx.jet_cache in _ATOMIC_F_MODES:
            try:
                ctx.f_i64.zero_()
            except Exception:
                object.__setattr__(ctx, "f_i64_dirty", True)
        detail = _last_lib_err(ctx.lib)
        raise RuntimeError(f"dpa4c_musa_step_efv_ex failed (rc={rc}): {detail}")


def compute_force_and_baoab_inplace(
    ctx: CandMusaContext,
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
    """Zero-allocation, zero-sync, MUSAGraph-capturable native MUSA force + FP64 BAOAB (3 kernels/step)."""
    if mode == "step2_and_step1":
        is_final = 0
        if coords_out_f64 is None:
            raise ValueError("coords_out_f64 is required when mode='step2_and_step1'")
        _check_disjoint(coords_in_f64, coords_out_f64, "coords_in_f64", "coords_out_f64")
        x_out_ptr = coords_out_f64.data_ptr()
    elif mode == "step2_final":
        is_final = 1
        x_out_ptr = coords_in_f64.data_ptr() if coords_out_f64 is None else coords_out_f64.data_ptr()
    else:
        raise ValueError(f"Unknown fused BAOAB mode: {mode!r}")

    n = ctx.n_atoms
    if n == 0:
        return

    w = ctx.weights
    t = ctx.tables
    dev = w.device
    if int(t.t_act) <= 0:
        raise ValueError(f"Active type table must be non-empty when N={n} > 0, got t_act={t.t_act}")
    if ctx.jet_cache in _JET_MODES and ctx.cap > 0 and ctx.jet.numel() < n * ctx.cap * 16:
        raise ValueError(
            f"ctx.jet too small for jet_cache={ctx.jet_cache}: got {ctx.jet.numel()} elems, need >= {n * ctx.cap * 16}"
        )
    if ctx.jet_cache in _ATOMIC_F_MODES:
        if ctx.f_i64_dirty:
            raise RuntimeError(f"ctx.f_i64 is poisoned after a previous failed jet_cache={ctx.jet_cache} launch; recreate context")
        need_f_i64 = 4 * (((n + 31) // 32) * 32)
        if (
            ctx.f_i64.data_ptr() != ctx.f_i64_ptr
            or ctx.f_i64.dtype != torch.int64
            or ctx.f_i64.device != dev
            or not ctx.f_i64.is_contiguous()
            or ctx.f_i64.numel() < need_f_i64
            or (ctx.f_i64_ptr & 15) != 0
        ):
            raise ValueError(
                f"Replaced or malformed ctx.f_i64 buffer for jet_cache={ctx.jet_cache}: need contiguous 16B-aligned int64 with >= {need_f_i64} elems"
            )
    if ctx.jet_cache in _EDR_MODES and ctx.cap > 0:
        need_edr = n * ctx.cap * 4
        if (
            ctx.edge_dr.data_ptr() != ctx.edge_dr_ptr
            or ctx.edge_dr.dtype != torch.float32
            or ctx.edge_dr.device != dev
            or not ctx.edge_dr.is_contiguous()
            or ctx.edge_dr.numel() < need_edr
            or (ctx.edge_dr_ptr & 15) != 0
        ):
            raise ValueError(
                f"Replaced or malformed ctx.edge_dr buffer for jet_cache={ctx.jet_cache}: need contiguous 16B-aligned float32 with >= {need_edr} elems"
            )
    if ctx.jet_cache in _REV_MODES and ctx.cap > 0:
        if rev_slot_i32 is None:
            raise ValueError(f"rev_slot_i32 is required for jet_cache={ctx.jet_cache} when cap={ctx.cap} > 0")
        _check_buf(rev_slot_i32, "rev_slot_i32", torch.int32, dev, (n, ctx.cap))
        if (
            ctx.act_rev_p.data_ptr() != ctx.act_rev_p_ptr
            or ctx.act_rev_p.dtype != torch.int32
            or ctx.act_rev_p.device != dev
            or not ctx.act_rev_p.is_contiguous()
            or ctx.act_rev_p.numel() < n * ctx.cap
        ):
            raise ValueError(f"Replaced or malformed ctx.act_rev_p buffer for jet_cache={ctx.jet_cache}")
        if (
            ctx.f_edge.data_ptr() != ctx.f_edge_ptr
            or ctx.f_edge.dtype != torch.float32
            or ctx.f_edge.device != dev
            or not ctx.f_edge.is_contiguous()
            or ctx.f_edge.numel() < n * ctx.cap * 4
            or (ctx.f_edge_ptr & 15) != 0
        ):
            raise ValueError(f"Replaced or malformed ctx.f_edge buffer for jet_cache={ctx.jet_cache}")
        if (
            ctx.f_local.data_ptr() != ctx.f_local_ptr
            or ctx.f_local.dtype != torch.float64
            or ctx.f_local.device != dev
            or not ctx.f_local.is_contiguous()
            or ctx.f_local.numel() < n * 3
            or (ctx.f_local_ptr & 15) != 0
        ):
            raise ValueError(f"Replaced or malformed ctx.f_local buffer for jet_cache={ctx.jet_cache}")
    if ctx.k2_warps in _DECOUPLED_FIT_MODES:
        if (
            ctx.fit_desc64.data_ptr() != ctx.fit_desc64_ptr
            or ctx.fit_desc64.dtype != torch.float32
            or ctx.fit_desc64.device != dev
            or not ctx.fit_desc64.is_contiguous()
            or ctx.fit_desc64.numel() < n * 64
            or (ctx.fit_desc64_ptr & 15) != 0
            or ctx.fit_ro.data_ptr() != ctx.fit_ro_ptr
            or ctx.fit_ro.dtype != torch.float32
            or ctx.fit_ro.device != dev
            or not ctx.fit_ro.is_contiguous()
            or ctx.fit_ro.numel() < n * 112
            or (ctx.fit_ro_ptr & 15) != 0
        ):
            raise ValueError(f"Replaced or malformed decoupled K2 fit_desc64/fit_ro buffers for k2_warps={ctx.k2_warps}")
    if ctx.k2_warps in _DECOUPLED_DS_MODES:
        if (
            ctx.fit_ds0.data_ptr() != ctx.fit_ds0_ptr
            or ctx.fit_ds0.dtype != torch.float32
            or ctx.fit_ds0.device != dev
            or not ctx.fit_ds0.is_contiguous()
            or ctx.fit_ds0.numel() < n * 96
            or (ctx.fit_ds0_ptr & 15) != 0
            or ctx.fit_ds1.data_ptr() != ctx.fit_ds1_ptr
            or ctx.fit_ds1.dtype != torch.float32
            or ctx.fit_ds1.device != dev
            or not ctx.fit_ds1.is_contiguous()
            or ctx.fit_ds1.numel() < n * 96
            or (ctx.fit_ds1_ptr & 15) != 0
        ):
            raise ValueError(f"Replaced or malformed decoupled K2 fit_ds0/fit_ds1 buffers for k2_warps={ctx.k2_warps}")
    _validate_spline_bindings(ctx)
    ns = int(shifts_f64.shape[0])
    if not (1 <= ns <= 1024):
        raise ValueError(f"shifts_f64 count must be in [1, 1024] for 10-bit packing, got {ns}")
    _check_buf(coords_in_f64, "coords_in_f64", torch.float64, dev, (n, 3))
    if is_final == 0:
        assert coords_out_f64 is not None
        _check_buf(coords_out_f64, "coords_out_f64", torch.float64, dev, (n, 3))
    _check_buf(x_ref_f64, "x_ref_f64", torch.float64, dev, (n, 3))
    _check_buf(vel_f64, "vel_f64", torch.float64, dev, (n, 3))
    _check_buf(forces_out_f64, "forces_out_f64", torch.float64, dev, (n, 3))
    _check_buf(atype_act_i32, "atype_act_i32", torch.int32, dev, (n,))
    _check_buf(nbr_packed_i32, "nbr_packed_i32", torch.int32, dev, (n, ctx.cap))
    _check_buf(nbr_cnt_i32, "nbr_cnt_i32", torch.int32, dev, (n,))
    _check_buf(shifts_f64, "shifts_f64", torch.float64, dev, (ns, 3))
    _check_buf(mass_f64, "mass_f64", torch.float64, dev, (n,))
    _check_buf(inv_mass_f64, "inv_mass_f64", torch.float64, dev, (n,))
    _check_buf(sqrt_inv_mass_f64, "sqrt_inv_mass_f64", torch.float64, dev, (n,))
    _check_buf(perm_to_orig_i64, "perm_to_orig_i64", torch.int64, dev, (n,))
    _check_buf(ke_accum_f64, "ke_accum_f64", torch.float64, dev, (n,))
    if params_f64.dtype != torch.float64 or params_f64.device != dev or params_f64.numel() < 7 or not params_f64.is_contiguous():
        raise ValueError("params_f64 must be a contiguous float64 tensor on ctx device with >=7 elements")
    if seed_i64_buf.dtype != torch.int64 or seed_i64_buf.device != dev or seed_i64_buf.numel() < 2 or not seed_i64_buf.is_contiguous():
        raise ValueError("seed_i64_buf must be a contiguous int64 tensor on ctx device with >=2 elements")
    if rng_step_buf.dtype != torch.int32 or rng_step_buf.device != dev or rng_step_buf.numel() < 1 or not rng_step_buf.is_contiguous():
        raise ValueError("rng_step_buf must be a contiguous int32 tensor on ctx device with >=1 element")
    if flag_i32_buf.dtype != torch.int32 or flag_i32_buf.device != dev or flag_i32_buf.numel() < 1 or not flag_i32_buf.is_contiguous():
        raise ValueError("flag_i32_buf must be a contiguous int32 tensor on ctx device with >=1 element")

    # Enforce complete pairwise disjointness among ALL enabled writable outputs/workspaces
    # and ALL simultaneously live inputs (strict __restrict__ contract across K1/K2/K3).
    baoab_writables: list[Tuple[str, torch.Tensor]] = [
        ("vel_f64", vel_f64),
        ("flag_i32_buf", flag_i32_buf),
        ("ctx.act_nbr", ctx.act_nbr),
        ("ctx.act_cnt", ctx.act_cnt),
        ("ctx.red", ctx.red),
        ("ctx.g_red", ctx.g_red),
    ]
    if ctx.v7 is not None:
        baoab_writables.append(("ctx.efv_err_flag", ctx.efv_err_flag))
    if ctx.geom16 is not None:
        baoab_writables.append(("ctx.geom16", ctx.geom16))
    if ctx.work_buf is not None:
        baoab_writables.append(("ctx.work_buf", ctx.work_buf))
    if ctx.jet_cache in _JET_MODES:
        baoab_writables.append(("ctx.jet", ctx.jet))
    if ctx.jet_cache in _ATOMIC_F_MODES:
        baoab_writables.append(("ctx.f_i64", ctx.f_i64))
    if ctx.jet_cache in _EDR_MODES:
        baoab_writables.append(("ctx.edge_dr", ctx.edge_dr))
    if ctx.jet_cache in _REV_MODES and ctx.cap > 0:
        baoab_writables.extend([
            ("ctx.act_rev_p", ctx.act_rev_p),
            ("ctx.f_edge", ctx.f_edge),
            ("ctx.f_local", ctx.f_local),
        ])
    if ctx.k2_warps in _DECOUPLED_FIT_MODES:
        baoab_writables.extend([
            ("ctx.fit_desc64", ctx.fit_desc64),
            ("ctx.fit_ro", ctx.fit_ro),
        ])
    if ctx.k2_warps in _DECOUPLED_DS_MODES:
        baoab_writables.extend([
            ("ctx.fit_ds0", ctx.fit_ds0),
            ("ctx.fit_ds1", ctx.fit_ds1),
        ])
    if ctx.k2_warps == 50:
        assert ctx.fit_tmp is not None and ctx.fit_h0 is not None and ctx.fit_h1 is not None and ctx.fit_gz2 is not None
        baoab_writables.extend([
            ("ctx.fit_tmp", ctx.fit_tmp),
            ("ctx.fit_h0", ctx.fit_h0),
            ("ctx.fit_h1", ctx.fit_h1),
            ("ctx.fit_gz2", ctx.fit_gz2),
        ])
    if is_final == 0:
        assert coords_out_f64 is not None
        baoab_writables.append(("coords_out_f64", coords_out_f64))
    else:
        baoab_writables.append(("rng_step_buf", rng_step_buf))
    if accum_ke:
        baoab_writables.append(("ke_accum_f64", ke_accum_f64))
    if write_forces:
        baoab_writables.append(("forces_out_f64", forces_out_f64))

    baoab_readonlys: list[Tuple[str, torch.Tensor]] = [
        ("coords_in_f64", coords_in_f64),
        ("x_ref_f64", x_ref_f64),
        ("atype_act_i32", atype_act_i32),
        ("nbr_packed_i32", nbr_packed_i32),
        ("nbr_cnt_i32", nbr_cnt_i32),
        ("shifts_f64", shifts_f64),
        ("mass_f64", mass_f64),
        ("inv_mass_f64", inv_mass_f64),
        ("sqrt_inv_mass_f64", sqrt_inv_mass_f64),
        ("perm_to_orig_i64", perm_to_orig_i64),
        ("params_f64", params_f64),
        ("seed_i64_buf", seed_i64_buf),
        ("ctx.desc_ptrs_dev", ctx.desc_ptrs_dev),
    ]
    if ctx.jet_cache in _REV_MODES and rev_slot_i32 is not None:
        baoab_readonlys.append(("rev_slot_i32", rev_slot_i32))
    if is_final == 0:
        baoab_readonlys.append(("rng_step_buf", rng_step_buf))
    _check_all_disjoint(baoab_writables, baoab_readonlys, ctx.immutable_ranges)

    sub_step_i = _strict_int(sub_step, "sub_step")
    adv_steps_i = _strict_int(advance_steps, "advance_steps")
    if not (-2147483648 <= sub_step_i <= 2147483647):
        raise ValueError(f"sub_step out of int32 range: {sub_step_i}")
    if not (-2147483648 <= adv_steps_i <= 2147483647):
        raise ValueError(f"advance_steps out of int32 range: {adv_steps_i}")

    rev_ptr = rev_slot_i32.data_ptr() if (ctx.jet_cache in _REV_MODES and rev_slot_i32 is not None) else 0

    with torch.musa.device(dev):
        stream_ptr = _current_stream_ptr(dev)
        if ctx.k2_warps == 50:
            spline_fast_py = (0 < n <= 16384 and 0 < int(t.t_act) <= 8 and 0 < ctx.cap <= 256 and 1 <= ns <= 1024)
            if ctx.jet_cache in _REV_MODES:
                rc = ctx.lib.dpa4c_musa_k1_flag_ro_rev(
                    coords_in_f64.data_ptr(),
                    atype_act_i32.data_ptr(),
                    nbr_packed_i32.data_ptr(),
                    nbr_cnt_i32.data_ptr(),
                    rev_ptr,
                    shifts_f64.data_ptr(),
                    ctx.desc_ptrs_dev.data_ptr(),
                    flag_i32_buf.data_ptr(),
                    float(w.mean_div0),
                    float(w.mean_divp),
                    n, int(t.t_act), ctx.cap, ns, ctx.k1_blk, ctx.jet_cache, 0, stream_ptr,
                )
            else:
                rc = ctx.lib.dpa4c_musa_k1_flag_ex(
                    coords_in_f64.data_ptr(),
                    atype_act_i32.data_ptr(),
                    nbr_packed_i32.data_ptr(),
                    nbr_cnt_i32.data_ptr(),
                    shifts_f64.data_ptr(),
                    ctx.desc_ptrs_dev.data_ptr(),
                    flag_i32_buf.data_ptr(),
                    n, int(t.t_act), ctx.cap, ns, ctx.k1_blk, ctx.jet_cache, stream_ptr,
                    float(w.fb3_val), float(w.mean_div0), float(w.mean_divp), 0, ctx.k2_warps, ctx.v7,
                )
            if rc == 0:
                rc = _run_mublas_k2(
                    ctx,
                    atype_act_i32,
                    0,
                    stream_ptr,
                    skip_ro_fwd=(spline_fast_py and ctx.jet_cache in _FUSE_RO_FWD_MODES),
                    skip_ro_bwd=(spline_fast_py and ctx.jet_cache in _FUSE_RO_BWD_MODES),
                )
            if rc == 0:
                rc = ctx.lib.dpa4c_musa_k3_baoab_only_ex(
                    coords_in_f64.data_ptr(),
                    x_out_ptr,
                    x_ref_f64.data_ptr(),
                    vel_f64.data_ptr(),
                    forces_out_f64.data_ptr(),
                    atype_act_i32.data_ptr(),
                    shifts_f64.data_ptr(),
                    ctx.desc_ptrs_dev.data_ptr(),
                    mass_f64.data_ptr(),
                    inv_mass_f64.data_ptr(),
                    sqrt_inv_mass_f64.data_ptr(),
                    perm_to_orig_i64.data_ptr(),
                    ke_accum_f64.data_ptr(),
                    params_f64.data_ptr(),
                    seed_i64_buf.data_ptr(),
                    rng_step_buf.data_ptr(),
                    flag_i32_buf.data_ptr(),
                    n, int(t.t_act), ctx.cap, ns, ctx.k3_blk,
                    sub_step_i, adv_steps_i, is_final,
                    1 if accum_ke else 0,
                    1 if check_disp else 0,
                    1 if write_forces else 0,
                    ctx.jet_cache, stream_ptr,
                )
        else:
            rc = ctx.lib.dpa4c_musa_step_baoab_v7(
                coords_in_f64.data_ptr(),
                x_out_ptr,
                x_ref_f64.data_ptr(),
                vel_f64.data_ptr(),
                forces_out_f64.data_ptr(),
                atype_act_i32.data_ptr(),
                nbr_packed_i32.data_ptr(),
                nbr_cnt_i32.data_ptr(),
                rev_ptr,
                shifts_f64.data_ptr(),
                ctx.desc_ptrs_dev.data_ptr(),
                mass_f64.data_ptr(),
                inv_mass_f64.data_ptr(),
                sqrt_inv_mass_f64.data_ptr(),
                perm_to_orig_i64.data_ptr(),
                ke_accum_f64.data_ptr(),
                params_f64.data_ptr(),
                seed_i64_buf.data_ptr(),
                rng_step_buf.data_ptr(),
                flag_i32_buf.data_ptr(),
                float(w.fb3_val),
                float(w.mean_div0),
                float(w.mean_divp),
                n,
                int(t.t_act),
                ctx.cap,
                ns,
                ctx.k1_blk,
                ctx.k2_warps,
                ctx.k3_blk,
                sub_step_i,
                adv_steps_i,
                is_final,
                1 if accum_ke else 0,
                1 if check_disp else 0,
                1 if write_forces else 0,
                ctx.jet_cache,
                stream_ptr,
                ctx.v7,
            )
    if rc != 0:
        if ctx.jet_cache in _ATOMIC_F_MODES:
            try:
                ctx.f_i64.zero_()
            except Exception:
                object.__setattr__(ctx, "f_i64_dirty", True)
        detail = _last_lib_err(ctx.lib)
        raise RuntimeError(f"dpa4c_musa_step_baoab_ex failed (rc={rc}): {detail}")


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else str(_SRC_DIR)
    mubin = build_mubin_artifacts(output_dir=out_dir, force_rebuild=True)
    print(f"Built native MUSA DPA4C mubin: {mubin}")

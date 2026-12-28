"""Python ctypes wrapper for the Zero-JIT Native MTT S5000 (`mp_31`) MD `.mubin` Engine.

Loads precompiled `libdpa4c_md.so` (pure C11 `libmusa.so` Driver API launcher, zero `libmusart`
dependency) and `dpa4c_md_kernels.mubin` (36 `extern "C" __global__` `mp_31` kernels), validates
`build_manifest.json` + ABI version `2613`, and exposes zero-alloc / zero-sync / 100%
`MUSAGraph`-capturable wrappers with strict tensor contract validation for every neighbor-list
and integrator operation.

Backend selection (`DPA_MD_BACKEND` env var):
  - `auto` (default for `:v2`): use silicon-verified Zero-JIT native `.mubin` on MUSA when
    prebuilt artifacts pass strict manifest & ABI validation, seamlessly falling back to the
    verified Triton path otherwise.
  - `native`: require native `.mubin` on MUSA (fail closed with clear RuntimeError if missing).
  - `triton`: force the hardware-verified Triton GPU path (zero regressions).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Optional, Tuple

import torch

_ABI_VERSION = 2614
_EXPECTED_KERNELS = [
    "dpa4c_md_wrap_positions",
    "dpa4c_md_nblist_allpairs",
    "dpa4c_md_cell_count",
    "dpa4c_md_cell_scatter",
    "dpa4c_md_cell_nblist_fast",
    "dpa4c_md_cell_nblist_general",
    "dpa4c_md_check_disp_flag",
    "dpa4c_md_morton_keys",
    "dpa4c_md_vv_step1",
    "dpa4c_md_vv_step2",
    "dpa4c_md_baoab_step1",
    "dpa4c_md_baoab_step2_and_step1",
    "dpa4c_md_baoab_step2_final",
    "dpa4c_md_save_ckpt",
    "dpa4c_md_ckpt_and_baoab_step1",
    "dpa4c_md_wrap_and_clear",
    "dpa4c_md_nblist_unique_image",
    "dpa4c_md_wrap_and_cell_hist",
    "dpa4c_md_cell_scan_offsets",
    "dpa4c_md_cell_scatter_det_soa",
    "dpa4c_md_cell_nblist_v2_fast",
    "dpa4c_md_gather_state_9",
    "dpa4c_md_commit_state_9",
    "dpa4c_md_gate_rebuild",
    "dpa4c_md_latch_err_to_flag",
    "dpa4c_md_gated_rebuild_and_baoab_s1_small",
    "dpa4c_md_gate_and_wrap_clear",
    "dpa4c_md_build_rev_slot",
    "dpa4c_md_cell_nblist_v2_runs",
    "dpa4c_md_cell_scatter_det_soa_xj",
    "dpa4c_md_cell_nblist_v2_runs_f32",
    "dpa4c_md_nblist_unique_image_f32",
    "dpa4c_md_cell_nblist_v2_runs_f32_owner",
    "dpa4c_md_cell_nblist_v2_runs_coop",
    "dpa4c_md_cell_nblist_v2_runs_coop_owner",
    "dpa4c_md_cell_nblist_v2_runs_coop_typed",
    "dpa4c_md_r1_wcoal",
    "dpa4c_md_r2_scan8k",
    "dpa4c_md_r3_wcoal",
    "dpa4c_md_r4_epi_owner",
    "dpa4c_md_r4_epi_typed",
    "dpa4c_md_r4_epi_plain",
]
_SRC_DIR = Path(__file__).resolve().parent / "musa_src"
_OPT_FALLBACK_DIR = Path("/opt/dpa-opt/gpu_md/musa_src")

_LOCK = threading.Lock()
_LOADED_LIB: Optional[ctypes.CDLL] = None
_LOAD_TRIED: bool = False
_LOAD_ERROR: Optional[str] = None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _driver_path(directory: Path) -> Path:
    override = os.environ.get("DPA_MD_DRIVER_SO", "").strip()
    return Path(override) if override else directory / "libdpa4c_md.so"


def _find_artifact_dir() -> Optional[Path]:
    """Locate directory containing `libdpa4c_md.so` and `dpa4c_md_kernels.mubin`."""
    env_dir = os.environ.get("DPA_MD_MUBIN_DIR", "").strip()
    candidates = [Path(env_dir)] if env_dir else [_SRC_DIR, _OPT_FALLBACK_DIR]
    for d in candidates:
        if _driver_path(d).is_file() and (d / "dpa4c_md_kernels.mubin").is_file():
            return d
    return None


def _manifest_compatible(art_dir: Path) -> tuple[bool, str]:
    """Verify `build_manifest.json` ABI version, kernel list, sizes, and SHA-256 hashes."""
    manifest_p = art_dir / "build_manifest.json"
    if not manifest_p.is_file():
        return False, f"Missing build_manifest.json in {art_dir}"
    try:
        meta = json.loads(manifest_p.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Invalid JSON in {manifest_p}: {exc}"
    if not isinstance(meta, dict):
        return False, f"Manifest root is not a JSON object: {manifest_p}"
    if meta.get("abi_version") != _ABI_VERSION:
        return False, f"Manifest abi_version={meta.get('abi_version')} != expected {_ABI_VERSION}"
    if meta.get("arch") != "mp_31":
        return False, f"Manifest arch={meta.get('arch')!r} != 'mp_31'"
    if meta.get("zero_spill_verified") is not True:
        return False, f"Manifest zero_spill_verified={meta.get('zero_spill_verified')!r} != True (rebuild with zero-spill audit)"
    if meta.get("lso") is not True or meta.get("mir_verified") is not True:
        return False, "Manifest does not certify LSO and scheduled MIR"
    # The step1 flag word now permits an aligned tape row in the seed slot.
    # Also reject old images when release packaging omits the .mu source.
    if meta.get("baoab_step1_tape") is not True:
        return False, "MD image lacks the ABI 2687 Philox tape input"
    if meta.get("kernels") != _EXPECTED_KERNELS:
        return False, f"Manifest kernel list mismatch (expected {len(_EXPECTED_KERNELS)} exact MD kernels)"

    so_p = _driver_path(art_dir)
    mubin_p = art_dir / "dpa4c_md_kernels.mubin"
    if meta.get("libdpa4c_md_so_bytes") != so_p.stat().st_size:
        return False, "libdpa4c_md.so byte size mismatch against build_manifest.json"
    if meta.get("dpa4c_md_kernels_mubin_bytes") != mubin_p.stat().st_size:
        return False, "dpa4c_md_kernels.mubin byte size mismatch against build_manifest.json"
    if meta.get("libdpa4c_md_so_sha256") != _sha256_file(so_p):
        return False, "libdpa4c_md.so SHA-256 mismatch against build_manifest.json"
    if meta.get("dpa4c_md_kernels_mubin_sha256") != _sha256_file(mubin_p):
        return False, "dpa4c_md_kernels.mubin SHA-256 mismatch against build_manifest.json"

    # If local sources exist alongside artifacts, verify sources haven't drifted from prebuilt binaries
    mu_src = _SRC_DIR / "dpa4c_md_kernels.mu"
    c_src = _SRC_DIR / "dpa4c_md_launcher.c"
    if mu_src.is_file() and meta.get("dpa4c_md_kernels_mu_sha256") != _sha256_file(mu_src):
        return False, "dpa4c_md_kernels.mu modified after prebuilt .mubin (rebuild required)"
    if c_src.is_file() and meta.get("dpa4c_md_launcher_c_sha256") != _sha256_file(c_src):
        return False, "dpa4c_md_launcher.c modified after prebuilt .so (rebuild required)"
    return True, "ok"


def _bind_argtypes(lib: ctypes.CDLL) -> None:
    u64 = ctypes.c_uint64
    i32 = ctypes.c_int32
    c_int = ctypes.c_int
    c_char_p = ctypes.c_char_p

    lib.dpa4c_md_abi_version.argtypes = []
    lib.dpa4c_md_abi_version.restype = c_int

    lib.dpa4c_md_last_error.argtypes = []
    lib.dpa4c_md_last_error.restype = c_char_p

    lib.dpa4c_md_init.argtypes = [c_char_p, c_char_p]
    lib.dpa4c_md_init.restype = c_int

    lib.dpa4c_md_ensure_loaded.argtypes = []
    lib.dpa4c_md_ensure_loaded.restype = c_int

    # 1. wrap_positions
    lib.dpa4c_md_launch_wrap_positions.argtypes = [u64, u64, u64, i32, u64]
    lib.dpa4c_md_launch_wrap_positions.restype = c_int

    # 2. nblist_allpairs (GATE-capable)
    lib.dpa4c_md_launch_nblist_allpairs.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, u64
    ]
    lib.dpa4c_md_launch_nblist_allpairs.restype = c_int

    # 3. cell_count
    lib.dpa4c_md_launch_cell_count.argtypes = [u64, u64, u64, u64, i32, i32, i32, i32, u64]
    lib.dpa4c_md_launch_cell_count.restype = c_int

    # 4. cell_scatter
    lib.dpa4c_md_launch_cell_scatter.argtypes = [u64, u64, u64, u64, u64, i32, u64]
    lib.dpa4c_md_launch_cell_scatter.restype = c_int

    # 5 & 6. cell_nblist (fast / general)
    lib.dpa4c_md_launch_cell_nblist.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, i32, i32, i32, u64
    ]
    lib.dpa4c_md_launch_cell_nblist.restype = c_int

    # 7. check_disp_flag
    lib.dpa4c_md_launch_check_disp_flag.argtypes = [u64, u64, u64, u64, i32, u64]
    lib.dpa4c_md_launch_check_disp_flag.restype = c_int

    # 8. morton_keys
    lib.dpa4c_md_launch_morton_keys.argtypes = [u64, u64, u64, i32, u64]
    lib.dpa4c_md_launch_morton_keys.restype = c_int

    # 9. vv_step1
    lib.dpa4c_md_launch_vv_step1.argtypes = [u64, u64, u64, u64, u64, i32, u64]
    lib.dpa4c_md_launch_vv_step1.restype = c_int

    # 10. vv_step2
    lib.dpa4c_md_launch_vv_step2.argtypes = [u64, u64, u64, u64, i32, u64]
    lib.dpa4c_md_launch_vv_step2.restype = c_int

    # 11. baoab_step1
    lib.dpa4c_md_launch_baoab_step1.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, u64
    ]
    lib.dpa4c_md_launch_baoab_step1.restype = c_int

    # 12. baoab_step2_and_step1
    lib.dpa4c_md_launch_baoab_step2_and_step1.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, u64
    ]
    lib.dpa4c_md_launch_baoab_step2_and_step1.restype = c_int

    # 13. baoab_step2_final
    lib.dpa4c_md_launch_baoab_step2_final.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, u64
    ]
    lib.dpa4c_md_launch_baoab_step2_final.restype = c_int

    # 14. save_ckpt
    lib.dpa4c_md_launch_save_ckpt.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, u64
    ]
    lib.dpa4c_md_launch_save_ckpt.restype = c_int

    # 15. ckpt_and_baoab_step1
    lib.dpa4c_md_launch_ckpt_and_baoab_step1.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, u64,
        u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, u64
    ]
    lib.dpa4c_md_launch_ckpt_and_baoab_step1.restype = c_int

    # 16. wrap_and_clear (GATE-capable)
    lib.dpa4c_md_launch_wrap_and_clear.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, i32, i32, u64
    ]
    lib.dpa4c_md_launch_wrap_and_clear.restype = c_int

    # 17. nblist_unique_image (GATE-capable)
    lib.dpa4c_md_launch_nblist_unique_image.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, u64
    ]
    lib.dpa4c_md_launch_nblist_unique_image.restype = c_int

    # 18. wrap_and_cell_hist (GATE-capable)
    lib.dpa4c_md_launch_wrap_and_cell_hist.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, u64
    ]
    lib.dpa4c_md_launch_wrap_and_cell_hist.restype = c_int

    # 19. cell_scan_offsets (GATE-capable)
    lib.dpa4c_md_launch_cell_scan_offsets.argtypes = [
        u64, u64, u64, u64, u64, u64, i32, i32, u64
    ]
    lib.dpa4c_md_launch_cell_scan_offsets.restype = c_int

    # 20. cell_scatter_det_soa (GATE-capable)
    lib.dpa4c_md_launch_cell_scatter_det_soa.argtypes = [u64]*7 + [i32]*3 + [u64]
    lib.dpa4c_md_launch_cell_scatter_det_soa.restype = c_int

    # 21. cell_nblist_v2_fast (GATE-capable)
    lib.dpa4c_md_launch_cell_nblist_v2_fast.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, i32, i32, u64
    ]
    lib.dpa4c_md_launch_cell_nblist_v2_fast.restype = c_int

    # 22. gather_state_9
    lib.dpa4c_md_launch_gather_state_9.argtypes = [
        u64,
        u64, u64, u64, u64, u64, u64, u64, u64, u64,
        u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, u64
    ]
    lib.dpa4c_md_launch_gather_state_9.restype = c_int

    # 23. commit_state_9
    lib.dpa4c_md_launch_commit_state_9.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, u64,
        u64, u64, u64, u64, u64, u64, u64, u64, u64,
        i32, u64
    ]
    lib.dpa4c_md_launch_commit_state_9.restype = c_int

    # 24. gate_rebuild
    lib.dpa4c_md_launch_gate_rebuild.argtypes = [u64, u64, u64, u64, u64]
    lib.dpa4c_md_launch_gate_rebuild.restype = c_int

    # 25. latch_err_to_flag
    lib.dpa4c_md_launch_latch_err_to_flag.argtypes = [u64, u64, u64]
    lib.dpa4c_md_launch_latch_err_to_flag.restype = c_int

    # 26. gated_rebuild_and_baoab_s1_small
    lib.dpa4c_md_launch_gated_rebuild_and_baoab_s1_small.argtypes = [
        u64, u64, u64, u64, u64,
        u64, u64, u64,
        u64, u64, u64, u64,
        u64, u64, u64, u64, u64,
        i32, i32, u64,
    ]
    lib.dpa4c_md_launch_gated_rebuild_and_baoab_s1_small.restype = c_int

    # 27. gate_and_wrap_clear
    lib.dpa4c_md_launch_gate_and_wrap_clear.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, i32, u64,
    ]
    lib.dpa4c_md_launch_gate_and_wrap_clear.restype = c_int

    # 28. build_rev_slot (GATE-capable)
    lib.dpa4c_md_launch_build_rev_slot.argtypes = [
        u64, u64, u64, u64, u64, u64, i32, i32, i32, u64,
    ]
    lib.dpa4c_md_launch_build_rev_slot.restype = c_int

    # 29. Same pointer and scalar widths as the dense cell tables.
    lib.dpa4c_md_launch_cell_nblist_v2_runs.argtypes = lib.dpa4c_md_launch_cell_nblist_v2_fast.argtypes
    lib.dpa4c_md_launch_cell_nblist_v2_runs.restype = c_int

    lib.dpa4c_md_launch_cell_scatter_det_soa_xj.argtypes = [u64]*10 + [i32]*3 + [u64]
    lib.dpa4c_md_launch_cell_scatter_det_soa_xj.restype = c_int
    lib.dpa4c_md_launch_cell_nblist_v2_runs_f32.argtypes = [u64]*14 + [i32]*3 + [u64]
    lib.dpa4c_md_launch_cell_nblist_v2_runs_f32.restype = c_int
    lib.dpa4c_md_launch_nblist_unique_image_f32.argtypes = lib.dpa4c_md_launch_nblist_unique_image.argtypes
    lib.dpa4c_md_launch_nblist_unique_image_f32.restype = c_int
    lib.dpa4c_md_launch_cell_nblist_v2_runs_f32_owner.argtypes = [u64]*15 + [i32]*4 + [u64]
    lib.dpa4c_md_launch_cell_nblist_v2_runs_f32_owner.restype = c_int
    lib.dpa4c_md_launch_cell_nblist_v2_runs_coop.argtypes = [u64]*14 + [i32]*3 + [u64]
    lib.dpa4c_md_launch_cell_nblist_v2_runs_coop.restype = c_int
    lib.dpa4c_md_launch_cell_nblist_v2_runs_coop_owner.argtypes = [u64]*15 + [i32]*4 + [u64, i32, u64]
    lib.dpa4c_md_launch_cell_nblist_v2_runs_coop_owner.restype = c_int
    lib.dpa4c_md_launch_cell_nblist_v2_runs_coop_typed.argtypes = [u64]*16 + [i32]*4 + [u64]
    lib.dpa4c_md_launch_cell_nblist_v2_runs_coop_typed.restype = c_int
    # 37..42. Wave-18 (:v16) WCOAL R1-R3 + 1-word Epilogue-Flush R4
    lib.dpa4c_md_launch_r1_wcoal.argtypes = [u64]*8 + [i32]*5 + [u64]
    lib.dpa4c_md_launch_r1_wcoal.restype = c_int
    lib.dpa4c_md_launch_r2_scan8k.argtypes = [u64]*7 + [i32, u64]
    lib.dpa4c_md_launch_r2_scan8k.restype = c_int
    lib.dpa4c_md_launch_r3_wcoal.argtypes = [u64]*8 + [i32]*2 + [u64]
    lib.dpa4c_md_launch_r3_wcoal.restype = c_int
    for _r4n in ("dpa4c_md_launch_r4_epi_owner", "dpa4c_md_launch_r4_epi_typed", "dpa4c_md_launch_r4_epi_plain"):
        fn = getattr(lib, _r4n)
        fn.argtypes = [u64]*14 + [i32]*3 + [u64]
        fn.restype = c_int


def _current_stream_ptr(device: torch.device) -> int:
    s = torch.musa.current_stream(device)
    if hasattr(s, "musa_stream"):
        return int(s.musa_stream)
    if hasattr(s, "cuda_stream"):
        return int(s.cuda_stream)
    raise RuntimeError(f"[gpu_md.native_md] Current MUSA stream {s!r} exposes no raw stream handle")


def _check_rc(lib: ctypes.CDLL, rc: int, op_name: str) -> None:
    if rc != 0:
        err_b = lib.dpa4c_md_last_error()
        err_s = err_b.decode("utf-8", errors="replace") if err_b else "unknown"
        raise RuntimeError(f"[gpu_md.native_md] {op_name} failed (rc={rc}): {err_s}")


def get_requested_backend() -> str:
    req = os.environ.get("DPA_MD_BACKEND", "auto").strip().lower()
    if req not in ("auto", "native", "triton"):
        raise ValueError(f"Unsupported DPA_MD_BACKEND={req!r} (expected 'auto', 'native', or 'triton')")
    return req


def _try_load_lib(device: torch.device) -> Optional[ctypes.CDLL]:
    global _LOADED_LIB, _LOAD_TRIED, _LOAD_ERROR
    if device.type != "musa":
        return None
    with _LOCK:
        if _LOADED_LIB is not None:
            return _LOADED_LIB
        if _LOAD_TRIED:
            return None
        _LOAD_TRIED = True

        try:
            art_dir = _find_artifact_dir()
            if art_dir is None:
                _LOAD_ERROR = (
                    f"Prebuilt libdpa4c_md.so / dpa4c_md_kernels.mubin not found "
                    f"(checked {_SRC_DIR} and {_OPT_FALLBACK_DIR})"
                )
                return None
            ok, reason = _manifest_compatible(art_dir)
            if not ok:
                _LOAD_ERROR = reason
                return None

            so_path = _driver_path(art_dir)
            mubin_path = art_dir / "dpa4c_md_kernels.mubin"
            lib = ctypes.CDLL(str(so_path))
            _bind_argtypes(lib)
            abi = int(lib.dpa4c_md_abi_version())
            if abi != _ABI_VERSION:
                _LOAD_ERROR = f"libdpa4c_md.so ABI version {abi} != expected {_ABI_VERSION}"
                return None
            rc = int(lib.dpa4c_md_init(str(mubin_path).encode("utf-8"), None))
            if rc != 0:
                err_b = lib.dpa4c_md_last_error()
                err_s = err_b.decode("utf-8", errors="replace") if err_b else "unknown"
                _LOAD_ERROR = f"dpa4c_md_init failed (rc={rc}): {err_s}"
                return None
            with torch.musa.device(device):
                torch.musa.current_stream(device)
                rc2 = int(lib.dpa4c_md_ensure_loaded())
                if rc2 != 0:
                    err_b = lib.dpa4c_md_last_error()
                    err_s = err_b.decode("utf-8", errors="replace") if err_b else "unknown"
                    _LOAD_ERROR = f"dpa4c_md_ensure_loaded failed (rc={rc2}): {err_s}"
                    return None
            _LOADED_LIB = lib
            _LOAD_ERROR = None
            return _LOADED_LIB
        except Exception as exc:
            _LOAD_ERROR = f"Exception loading native MD library: {exc}"
            return None


def resolve_native_md(device: torch.device) -> Optional[ctypes.CDLL]:
    """Return loaded native MD Driver API library when active, or None to use Triton/CPU.

    Honors `DPA_MD_BACKEND=native|triton|auto`:
      - `triton`: always returns None (existing hardware-verified Triton path).
      - `native`: returns loaded lib on MUSA, or raises RuntimeError fail-closed if unavailable.
      - `auto`: returns loaded lib on MUSA when available, else falls back cleanly to Triton.
    """
    req = get_requested_backend()
    if os.environ.get("DPA4C_RELEASE_OFFLINE") == "1":
        if req == "triton":
            raise RuntimeError("DPA4C_RELEASE_OFFLINE=1 requires native MD")
        req = "native"
    if req == "triton" or device.type != "musa":
        if req == "native" and device.type != "musa":
            raise RuntimeError(f"DPA_MD_BACKEND=native requires a MUSA device, got {device}")
        return None
    lib = _try_load_lib(device)
    if lib is None and req == "native":
        raise RuntimeError(f"DPA_MD_BACKEND=native requested but unavailable: {_LOAD_ERROR}")
    return lib


def is_native_active(device: torch.device) -> bool:
    return resolve_native_md(device) is not None


def ensure_native_loaded(device: torch.device) -> bool:
    """Eagerly load & verify `.mubin` into current MUcontext prior to MUSAGraph capture."""
    lib = resolve_native_md(device)
    if lib is None:
        return False
    with torch.musa.device(device):
        torch.musa.current_stream(device)
        rc = int(lib.dpa4c_md_ensure_loaded())
        _check_rc(lib, rc, "dpa4c_md_ensure_loaded")
    return True


# ==============================================================================
# Zero-sync tensor contract validators (prevent OOB / dtype / alias hazards)
# ==============================================================================

def _check_buf(
    t: torch.Tensor,
    name: str,
    dtype: torch.dtype,
    dev: torch.device,
    shape: Tuple[int, ...],
) -> None:
    if (
        not isinstance(t, torch.Tensor)
        or t.device != dev
        or t.dtype != dtype
        or tuple(t.shape) != shape
        or not t.is_contiguous()
    ):
        raise ValueError(
            f"[gpu_md.native_md] {name} must be contiguous {dtype} shape={shape} on {dev} "
            f"(got device={getattr(t, 'device', None)}, dtype={getattr(t, 'dtype', None)}, "
            f"shape={tuple(t.shape) if isinstance(t, torch.Tensor) else None}, "
            f"contig={t.is_contiguous() if isinstance(t, torch.Tensor) else None})"
        )


def _check_min_1d(
    t: torch.Tensor,
    name: str,
    dtype: torch.dtype,
    dev: torch.device,
    min_numel: int,
) -> None:
    if (
        not isinstance(t, torch.Tensor)
        or t.device != dev
        or t.dtype != dtype
        or t.numel() < min_numel
        or not t.is_contiguous()
    ):
        raise ValueError(
            f"[gpu_md.native_md] {name} must be contiguous {dtype} with numel>={min_numel} on {dev} "
            f"(got device={getattr(t, 'device', None)}, dtype={getattr(t, 'dtype', None)}, "
            f"numel={t.numel() if isinstance(t, torch.Tensor) else None})"
        )


def _check_disjoint(a: torch.Tensor, b: torch.Tensor, name_a: str, name_b: str) -> None:
    if a.numel() == 0 or b.numel() == 0:
        return
    a0 = a.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b0 = b.data_ptr()
    b1 = b0 + b.numel() * b.element_size()
    if a0 < b1 and b0 < a1:
        raise ValueError(f"[gpu_md.native_md] {name_a} and {name_b} must not alias or overlap")


def _check_identical_or_disjoint(a: torch.Tensor, b: torch.Tensor, name_a: str, name_b: str) -> None:
    """Permit exact in-place aliasing (`a.data_ptr() == b.data_ptr()` with same extent) or full disjointness."""
    if a.numel() == 0 or b.numel() == 0:
        return
    a0 = a.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b0 = b.data_ptr()
    b1 = b0 + b.numel() * b.element_size()
    if a0 == b0 and a1 == b1:
        return
    if a0 < b1 and b0 < a1:
        raise ValueError(f"[gpu_md.native_md] {name_a} and {name_b} must not partially overlap")


def _check_restrict_contract(
    writable: Tuple[Tuple[str, torch.Tensor], ...],
    readonly: Tuple[Tuple[str, torch.Tensor], ...],
) -> None:
    """Enforce C/MUSA `__restrict__`: all writable buffers pairwise disjoint & disjoint from all read-only inputs."""
    n_w = len(writable)
    for i in range(n_w):
        na, ta = writable[i]
        for j in range(i + 1, n_w):
            nb, tb = writable[j]
            _check_disjoint(ta, tb, na, nb)
        for nr, tr in readonly:
            _check_disjoint(ta, tr, na, nr)


# ==============================================================================
# Neighbor-list native launchers (100% MUSAGraph-safe, zero alloc, zero sync)
# ==============================================================================

def native_wrap_positions(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    cell_gpu: torch.Tensor,
    inv_cell_gpu: torch.Tensor,
    n_atoms: int,
) -> None:
    n = int(n_atoms)
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(cell_gpu, "cell_gpu", torch.float64, dev, (3, 3))
    _check_buf(inv_cell_gpu, "inv_cell_gpu", torch.float64, dev, (3, 3))
    _check_disjoint(x_gpu, cell_gpu, "x_gpu", "cell_gpu")
    _check_disjoint(x_gpu, inv_cell_gpu, "x_gpu", "inv_cell_gpu")
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_wrap_positions(
            x_gpu.data_ptr(), cell_gpu.data_ptr(), inv_cell_gpu.data_ptr(),
            n, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "wrap_positions")


def native_nblist_allpairs(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    shifts_gpu: torch.Tensor,
    r_list_sq_f64: torch.Tensor,
    nbr_packed: torch.Tensor,
    nbr_cnt: torch.Tensor,
    err_buf: torch.Tensor,
    gate_buf: torch.Tensor,
    n_atoms: int,
    n_shifts: int,
    zero_shift_id: int,
    cap: int,
) -> None:
    n, ns, c = int(n_atoms), int(n_shifts), int(cap)
    if ns < 1 or ns > 1024 or c < 1:
        raise ValueError(f"[gpu_md.native_md] Invalid allpairs dims: ns={ns}, cap={c}")
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(shifts_gpu, "shifts_gpu", torch.float64, dev, (ns, 3))
    _check_min_1d(r_list_sq_f64, "r_list_sq_f64", torch.float64, dev, 1)
    _check_buf(nbr_packed, "nbr_packed", torch.int32, dev, (n, c))
    _check_buf(nbr_cnt, "nbr_cnt", torch.int32, dev, (n,))
    _check_min_1d(err_buf, "err_buf", torch.int32, dev, 1)
    _check_min_1d(gate_buf, "gate_buf", torch.int32, dev, 1)
    _check_restrict_contract(
        writable=(("nbr_packed", nbr_packed), ("nbr_cnt", nbr_cnt), ("err_buf", err_buf)),
        readonly=(("x_gpu", x_gpu), ("shifts_gpu", shifts_gpu), ("r_list_sq_f64", r_list_sq_f64), ("gate_buf", gate_buf)),
    )
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_nblist_allpairs(
            x_gpu.data_ptr(), shifts_gpu.data_ptr(), r_list_sq_f64.data_ptr(),
            nbr_packed.data_ptr(), nbr_cnt.data_ptr(), err_buf.data_ptr(), gate_buf.data_ptr(),
            n, ns, int(zero_shift_id), c, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "nblist_allpairs")


def native_cell_count(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    inv_cell_gpu: torch.Tensor,
    atom_cell: torch.Tensor,
    cell_cnt: torch.Tensor,
    n_atoms: int,
    nx: int,
    ny: int,
    nz: int,
) -> None:
    n, gx, gy, gz = int(n_atoms), int(nx), int(ny), int(nz)
    ncells = gx * gy * gz
    if gx < 1 or gy < 1 or gz < 1:
        raise ValueError(f"[gpu_md.native_md] Invalid cell grid ({gx}, {gy}, {gz})")
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(inv_cell_gpu, "inv_cell_gpu", torch.float64, dev, (3, 3))
    _check_buf(atom_cell, "atom_cell", torch.int32, dev, (n,))
    _check_buf(cell_cnt, "cell_cnt", torch.int32, dev, (ncells,))
    _check_disjoint(atom_cell, cell_cnt, "atom_cell", "cell_cnt")
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_cell_count(
            x_gpu.data_ptr(), inv_cell_gpu.data_ptr(),
            atom_cell.data_ptr(), cell_cnt.data_ptr(),
            n, gx, gy, gz, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "cell_count")


def native_cell_scatter(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    atom_cell: torch.Tensor,
    cell_cur: torch.Tensor,
    cell_atoms: torch.Tensor,
    cell_x: torch.Tensor,
    n_atoms: int,
    ncells: int,
) -> None:
    n, nc = int(n_atoms), int(ncells)
    if nc < 1:
        raise ValueError(f"[gpu_md.native_md] Invalid ncells={nc}")
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(atom_cell, "atom_cell", torch.int32, dev, (n,))
    _check_buf(cell_cur, "cell_cur", torch.int32, dev, (nc,))
    _check_buf(cell_atoms, "cell_atoms", torch.int32, dev, (n,))
    _check_buf(cell_x, "cell_x", torch.float64, dev, (n, 3))
    _check_restrict_contract(
        writable=(("cell_cur", cell_cur), ("cell_atoms", cell_atoms), ("cell_x", cell_x)),
        readonly=(("x_gpu", x_gpu), ("atom_cell", atom_cell)),
    )
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_cell_scatter(
            x_gpu.data_ptr(), atom_cell.data_ptr(), cell_cur.data_ptr(),
            cell_atoms.data_ptr(), cell_x.data_ptr(),
            n, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "cell_scatter")


def native_cell_nblist(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    cell_gpu: torch.Tensor,
    inv_cell_gpu: torch.Tensor,
    r_list_sq_f64: torch.Tensor,
    cell_off: torch.Tensor,
    cell_atoms: torch.Tensor,
    cell_x: torch.Tensor,
    nbr_packed: torch.Tensor,
    nbr_cnt: torch.Tensor,
    err_buf: torch.Tensor,
    n_atoms: int,
    nx: int,
    ny: int,
    nz: int,
    cap: int,
    cell_shift_fast: bool,
) -> None:
    n, gx, gy, gz, c = int(n_atoms), int(nx), int(ny), int(nz), int(cap)
    ncells = gx * gy * gz
    if gx < 3 or gy < 3 or gz < 3 or c < 1:
        raise ValueError(f"[gpu_md.native_md] Invalid cell_nblist dims: grid=({gx},{gy},{gz}), cap={c}")
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(cell_gpu, "cell_gpu", torch.float64, dev, (3, 3))
    _check_buf(inv_cell_gpu, "inv_cell_gpu", torch.float64, dev, (3, 3))
    _check_min_1d(r_list_sq_f64, "r_list_sq_f64", torch.float64, dev, 1)
    _check_buf(cell_off, "cell_off", torch.int32, dev, (ncells + 1,))
    _check_buf(cell_atoms, "cell_atoms", torch.int32, dev, (n,))
    _check_buf(cell_x, "cell_x", torch.float64, dev, (n, 3))
    _check_buf(nbr_packed, "nbr_packed", torch.int32, dev, (n, c))
    _check_buf(nbr_cnt, "nbr_cnt", torch.int32, dev, (n,))
    _check_min_1d(err_buf, "err_buf", torch.int32, dev, 1)
    _check_disjoint(nbr_packed, nbr_cnt, "nbr_packed", "nbr_cnt")
    _check_disjoint(nbr_packed, err_buf, "nbr_packed", "err_buf")
    _check_disjoint(nbr_cnt, err_buf, "nbr_cnt", "err_buf")
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_cell_nblist(
            x_gpu.data_ptr(), cell_gpu.data_ptr(), inv_cell_gpu.data_ptr(), r_list_sq_f64.data_ptr(),
            cell_off.data_ptr(), cell_atoms.data_ptr(), cell_x.data_ptr(),
            nbr_packed.data_ptr(), nbr_cnt.data_ptr(), err_buf.data_ptr(),
            n, gx, gy, gz, c, 1 if cell_shift_fast else 0, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "cell_nblist")


def native_check_disp_flag(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    x_ref: torch.Tensor,
    disp_thresh_f64: torch.Tensor,
    rebuild_flag: torch.Tensor,
    n_atoms: int,
) -> None:
    n = int(n_atoms)
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(x_ref, "x_ref", torch.float64, dev, (n, 3))
    _check_min_1d(disp_thresh_f64, "disp_thresh_f64", torch.float64, dev, 2)
    _check_min_1d(rebuild_flag, "rebuild_flag", torch.int32, dev, 1)
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_check_disp_flag(
            x_gpu.data_ptr(), x_ref.data_ptr(), disp_thresh_f64.data_ptr(),
            rebuild_flag.data_ptr(), n, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "check_disp_flag")


def native_morton_keys(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    inv_cell_gpu: torch.Tensor,
    morton_keys: torch.Tensor,
    n_atoms: int,
) -> None:
    n = int(n_atoms)
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(inv_cell_gpu, "inv_cell_gpu", torch.float64, dev, (3, 3))
    _check_buf(morton_keys, "morton_keys", torch.int32, dev, (n,))
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_morton_keys(
            x_gpu.data_ptr(), inv_cell_gpu.data_ptr(), morton_keys.data_ptr(),
            n, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "morton_keys")


# ==============================================================================
# Integrator & Checkpoint native launchers (100% MUSAGraph-safe)
# ==============================================================================

def native_vv_step1(
    lib: ctypes.CDLL,
    x: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    inv_mass: torch.Tensor,
    params_f64: torch.Tensor,
) -> None:
    dev = x.device
    n = int(x.shape[0])
    _check_buf(x, "x", torch.float64, dev, (n, 3))
    _check_buf(v, "v", torch.float64, dev, (n, 3))
    _check_buf(f, "f", torch.float64, dev, (n, 3))
    _check_buf(inv_mass, "inv_mass", torch.float64, dev, (n,))
    _check_min_1d(params_f64, "params_f64", torch.float64, dev, 7)
    _check_disjoint(x, v, "x", "v")
    _check_disjoint(x, f, "x", "f")
    _check_disjoint(v, f, "v", "f")
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_vv_step1(
            x.data_ptr(), v.data_ptr(), f.data_ptr(),
            inv_mass.data_ptr(), params_f64.data_ptr(),
            n, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "vv_step1")


def native_vv_step2(
    lib: ctypes.CDLL,
    v: torch.Tensor,
    f: torch.Tensor,
    inv_mass: torch.Tensor,
    params_f64: torch.Tensor,
) -> None:
    dev = v.device
    n = int(v.shape[0])
    _check_buf(v, "v", torch.float64, dev, (n, 3))
    _check_buf(f, "f", torch.float64, dev, (n, 3))
    _check_buf(inv_mass, "inv_mass", torch.float64, dev, (n,))
    _check_min_1d(params_f64, "params_f64", torch.float64, dev, 7)
    _check_disjoint(v, f, "v", "f")
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_vv_step2(
            v.data_ptr(), f.data_ptr(), inv_mass.data_ptr(), params_f64.data_ptr(),
            n, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "vv_step2")


def native_baoab_step1(
    lib: ctypes.CDLL,
    x_in: torch.Tensor,
    x_out: torch.Tensor,
    x_ref: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    inv_mass: torch.Tensor,
    sqrt_inv_mass: torch.Tensor,
    perm_to_orig: torch.Tensor,
    params_f64: torch.Tensor,
    seed_i64_buf: torch.Tensor,
    rng_step_buf: torch.Tensor,
    rebuild_flag: torch.Tensor,
    *,
    sub_step: int,
    check_half_skin: bool,
    rng_row: Optional[torch.Tensor] = None,
) -> None:
    dev = x_in.device
    n = int(x_in.shape[0])
    _check_buf(x_in, "x_in", torch.float64, dev, (n, 3))
    _check_buf(x_out, "x_out", torch.float64, dev, (n, 3))
    _check_buf(x_ref, "x_ref", torch.float64, dev, (n, 3))
    _check_buf(v, "v", torch.float64, dev, (n, 3))
    _check_buf(f, "f", torch.float64, dev, (n, 3))
    _check_buf(inv_mass, "inv_mass", torch.float64, dev, (n,))
    _check_buf(sqrt_inv_mass, "sqrt_inv_mass", torch.float64, dev, (n,))
    _check_buf(perm_to_orig, "perm_to_orig", torch.int64, dev, (n,))
    _check_min_1d(params_f64, "params_f64", torch.float64, dev, 7)
    if rng_row is None:
        _check_min_1d(seed_i64_buf, "seed_i64_buf", torch.int64, dev, 2)
    else:
        _check_buf(rng_row, "rng_row", torch.float32, dev, (3, (n + 31) & ~31))
        if rng_row.data_ptr() & 15:
            raise ValueError("Unaligned Philox tape row")
        seed_i64_buf = rng_row
    _check_min_1d(rng_step_buf, "rng_step_buf", torch.int32, dev, 1)
    _check_min_1d(rebuild_flag, "rebuild_flag", torch.int32, dev, 1)
    _check_identical_or_disjoint(x_in, x_out, "x_in", "x_out")
    _check_restrict_contract(
        writable=(("x_out", x_out), ("v", v), ("rebuild_flag", rebuild_flag)),
        readonly=(
            ("x_ref", x_ref), ("f", f), ("inv_mass", inv_mass), ("sqrt_inv_mass", sqrt_inv_mass),
            ("perm_to_orig", perm_to_orig), ("params_f64", params_f64),
            ("seed_i64_buf", seed_i64_buf), ("rng_step_buf", rng_step_buf),
        ),
    )
    _check_disjoint(v, x_in, "v", "x_in")
    _check_disjoint(rebuild_flag, x_in, "rebuild_flag", "x_in")
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_baoab_step1(
            x_in.data_ptr(), x_out.data_ptr(), x_ref.data_ptr(),
            v.data_ptr(), f.data_ptr(),
            inv_mass.data_ptr(), sqrt_inv_mass.data_ptr(), perm_to_orig.data_ptr(),
            params_f64.data_ptr(), seed_i64_buf.data_ptr(),
            rng_step_buf.data_ptr(), rebuild_flag.data_ptr(),
            n, int(sub_step), int(bool(check_half_skin)) | (2 if rng_row is not None else 0),
            _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "baoab_step1")


def native_baoab_step2_and_step1(
    lib: ctypes.CDLL,
    x: torch.Tensor,
    x_ref: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    mass: torch.Tensor,
    inv_mass: torch.Tensor,
    sqrt_inv_mass: torch.Tensor,
    perm_to_orig: torch.Tensor,
    ke_accum: torch.Tensor,
    params_f64: torch.Tensor,
    seed_i64_buf: torch.Tensor,
    rng_step_buf: torch.Tensor,
    rebuild_flag: torch.Tensor,
    *,
    sub_step: int,
    accum_ke: bool,
    check_half_skin: bool,
) -> None:
    dev = x.device
    n = int(x.shape[0])
    _check_buf(x, "x", torch.float64, dev, (n, 3))
    _check_buf(x_ref, "x_ref", torch.float64, dev, (n, 3))
    _check_buf(v, "v", torch.float64, dev, (n, 3))
    _check_buf(f, "f", torch.float64, dev, (n, 3))
    _check_buf(mass, "mass", torch.float64, dev, (n,))
    _check_buf(inv_mass, "inv_mass", torch.float64, dev, (n,))
    _check_buf(sqrt_inv_mass, "sqrt_inv_mass", torch.float64, dev, (n,))
    _check_buf(perm_to_orig, "perm_to_orig", torch.int64, dev, (n,))
    _check_buf(ke_accum, "ke_accum", torch.float64, dev, (n,))
    _check_min_1d(params_f64, "params_f64", torch.float64, dev, 7)
    _check_min_1d(seed_i64_buf, "seed_i64_buf", torch.int64, dev, 2)
    _check_min_1d(rng_step_buf, "rng_step_buf", torch.int32, dev, 1)
    _check_min_1d(rebuild_flag, "rebuild_flag", torch.int32, dev, 1)
    _check_restrict_contract(
        writable=(("x", x), ("v", v), ("ke_accum", ke_accum), ("rebuild_flag", rebuild_flag)),
        readonly=(
            ("x_ref", x_ref), ("f", f), ("mass", mass), ("inv_mass", inv_mass),
            ("sqrt_inv_mass", sqrt_inv_mass), ("perm_to_orig", perm_to_orig),
            ("params_f64", params_f64), ("seed_i64_buf", seed_i64_buf), ("rng_step_buf", rng_step_buf),
        ),
    )
    flags = (1 if accum_ke else 0) | (2 if check_half_skin else 0)
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_baoab_step2_and_step1(
            x.data_ptr(), x_ref.data_ptr(), v.data_ptr(), f.data_ptr(),
            mass.data_ptr(), inv_mass.data_ptr(), sqrt_inv_mass.data_ptr(),
            perm_to_orig.data_ptr(), ke_accum.data_ptr(),
            params_f64.data_ptr(), seed_i64_buf.data_ptr(),
            rng_step_buf.data_ptr(), rebuild_flag.data_ptr(),
            n, int(sub_step), flags, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "baoab_step2_and_step1")


def native_baoab_step2_final(
    lib: ctypes.CDLL,
    x: torch.Tensor,
    x_ref: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    mass: torch.Tensor,
    inv_mass: torch.Tensor,
    ke_accum: torch.Tensor,
    params_f64: torch.Tensor,
    rng_step_buf: torch.Tensor,
    rebuild_flag: torch.Tensor,
    *,
    advance_steps: int,
    accum_ke: bool,
    check_disp: bool,
) -> None:
    dev = x.device
    n = int(x.shape[0])
    _check_buf(x, "x", torch.float64, dev, (n, 3))
    _check_buf(x_ref, "x_ref", torch.float64, dev, (n, 3))
    _check_buf(v, "v", torch.float64, dev, (n, 3))
    _check_buf(f, "f", torch.float64, dev, (n, 3))
    _check_buf(mass, "mass", torch.float64, dev, (n,))
    _check_buf(inv_mass, "inv_mass", torch.float64, dev, (n,))
    _check_buf(ke_accum, "ke_accum", torch.float64, dev, (n,))
    _check_min_1d(params_f64, "params_f64", torch.float64, dev, 7)
    _check_min_1d(rng_step_buf, "rng_step_buf", torch.int32, dev, 1)
    _check_min_1d(rebuild_flag, "rebuild_flag", torch.int32, dev, 1)
    _check_restrict_contract(
        writable=(("v", v), ("ke_accum", ke_accum), ("rng_step_buf", rng_step_buf), ("rebuild_flag", rebuild_flag)),
        readonly=(("x", x), ("x_ref", x_ref), ("f", f), ("mass", mass), ("inv_mass", inv_mass), ("params_f64", params_f64)),
    )
    flags = (1 if accum_ke else 0) | (2 if check_disp else 0)
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_baoab_step2_final(
            x.data_ptr(), x_ref.data_ptr(), v.data_ptr(), f.data_ptr(),
            mass.data_ptr(), inv_mass.data_ptr(), ke_accum.data_ptr(),
            params_f64.data_ptr(), rng_step_buf.data_ptr(), rebuild_flag.data_ptr(),
            n, int(advance_steps), flags, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "baoab_step2_final")


def native_save_md_ckpt(
    lib: ctypes.CDLL,
    x: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    ke_accum: torch.Tensor,
    rng_step_buf: torch.Tensor,
    x_ckpt: torch.Tensor,
    v_ckpt: torch.Tensor,
    f_ckpt: torch.Tensor,
    ke_ckpt: torch.Tensor,
    rng_ckpt: torch.Tensor,
) -> None:
    dev = x.device
    n = int(x.shape[0])
    _check_buf(x, "x", torch.float64, dev, (n, 3))
    _check_buf(v, "v", torch.float64, dev, (n, 3))
    _check_buf(f, "f", torch.float64, dev, (n, 3))
    _check_buf(ke_accum, "ke_accum", torch.float64, dev, (n,))
    _check_min_1d(rng_step_buf, "rng_step_buf", torch.int32, dev, 1)
    _check_buf(x_ckpt, "x_ckpt", torch.float64, dev, (n, 3))
    _check_buf(v_ckpt, "v_ckpt", torch.float64, dev, (n, 3))
    _check_buf(f_ckpt, "f_ckpt", torch.float64, dev, (n, 3))
    _check_buf(ke_ckpt, "ke_ckpt", torch.float64, dev, (n,))
    _check_min_1d(rng_ckpt, "rng_ckpt", torch.int32, dev, 1)
    _check_restrict_contract(
        writable=(
            ("x_ckpt", x_ckpt), ("v_ckpt", v_ckpt), ("f_ckpt", f_ckpt),
            ("ke_ckpt", ke_ckpt), ("rng_ckpt", rng_ckpt),
        ),
        readonly=(("x", x), ("v", v), ("f", f), ("ke_accum", ke_accum), ("rng_step_buf", rng_step_buf)),
    )
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_save_ckpt(
            x.data_ptr(), v.data_ptr(), f.data_ptr(),
            ke_accum.data_ptr(), rng_step_buf.data_ptr(),
            x_ckpt.data_ptr(), v_ckpt.data_ptr(), f_ckpt.data_ptr(),
            ke_ckpt.data_ptr(), rng_ckpt.data_ptr(),
            n, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "save_md_ckpt")


def native_ckpt_and_baoab_step1(
    lib: ctypes.CDLL,
    x_in: torch.Tensor,
    x_out: torch.Tensor,
    x_ref: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    inv_mass: torch.Tensor,
    sqrt_inv_mass: torch.Tensor,
    perm_to_orig: torch.Tensor,
    ke_accum: torch.Tensor,
    params_f64: torch.Tensor,
    seed_i64_buf: torch.Tensor,
    rng_step_buf: torch.Tensor,
    rebuild_flag: torch.Tensor,
    x_ckpt: torch.Tensor,
    v_ckpt: torch.Tensor,
    f_ckpt: torch.Tensor,
    ke_ckpt: torch.Tensor,
    rng_ckpt: torch.Tensor,
    *,
    sub_step: int,
    check_half_skin: bool,
    rng_row: Optional[torch.Tensor] = None,
) -> None:
    dev = x_in.device
    n = int(x_in.shape[0])
    _check_buf(x_in, "x_in", torch.float64, dev, (n, 3))
    _check_buf(x_out, "x_out", torch.float64, dev, (n, 3))
    _check_buf(x_ref, "x_ref", torch.float64, dev, (n, 3))
    _check_buf(v, "v", torch.float64, dev, (n, 3))
    _check_buf(f, "f", torch.float64, dev, (n, 3))
    _check_buf(inv_mass, "inv_mass", torch.float64, dev, (n,))
    _check_buf(sqrt_inv_mass, "sqrt_inv_mass", torch.float64, dev, (n,))
    _check_buf(perm_to_orig, "perm_to_orig", torch.int64, dev, (n,))
    _check_buf(ke_accum, "ke_accum", torch.float64, dev, (n,))
    _check_min_1d(params_f64, "params_f64", torch.float64, dev, 7)
    if rng_row is None:
        _check_min_1d(seed_i64_buf, "seed_i64_buf", torch.int64, dev, 2)
    else:
        _check_buf(rng_row, "rng_row", torch.float32, dev, (3, (n + 31) & ~31))
        if rng_row.data_ptr() & 15:
            raise ValueError("Unaligned Philox tape row")
        seed_i64_buf = rng_row
    _check_min_1d(rng_step_buf, "rng_step_buf", torch.int32, dev, 1)
    _check_min_1d(rebuild_flag, "rebuild_flag", torch.int32, dev, 1)
    _check_buf(x_ckpt, "x_ckpt", torch.float64, dev, (n, 3))
    _check_buf(v_ckpt, "v_ckpt", torch.float64, dev, (n, 3))
    _check_buf(f_ckpt, "f_ckpt", torch.float64, dev, (n, 3))
    _check_buf(ke_ckpt, "ke_ckpt", torch.float64, dev, (n,))
    _check_min_1d(rng_ckpt, "rng_ckpt", torch.int32, dev, 1)
    _check_identical_or_disjoint(x_in, x_out, "x_in", "x_out")
    _check_restrict_contract(
        writable=(
            ("x_out", x_out), ("v", v), ("rebuild_flag", rebuild_flag),
            ("x_ckpt", x_ckpt), ("v_ckpt", v_ckpt), ("f_ckpt", f_ckpt),
            ("ke_ckpt", ke_ckpt), ("rng_ckpt", rng_ckpt),
        ),
        readonly=(
            ("x_ref", x_ref), ("f", f), ("inv_mass", inv_mass), ("sqrt_inv_mass", sqrt_inv_mass),
            ("perm_to_orig", perm_to_orig), ("ke_accum", ke_accum),
            ("params_f64", params_f64), ("seed_i64_buf", seed_i64_buf), ("rng_step_buf", rng_step_buf),
        ),
    )
    for name_w, tw in (
        ("v", v), ("rebuild_flag", rebuild_flag),
        ("x_ckpt", x_ckpt), ("v_ckpt", v_ckpt), ("f_ckpt", f_ckpt),
        ("ke_ckpt", ke_ckpt), ("rng_ckpt", rng_ckpt),
    ):
        _check_disjoint(x_in, tw, "x_in", name_w)
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_ckpt_and_baoab_step1(
            x_in.data_ptr(), x_out.data_ptr(), x_ref.data_ptr(), v.data_ptr(), f.data_ptr(),
            inv_mass.data_ptr(), sqrt_inv_mass.data_ptr(), perm_to_orig.data_ptr(), ke_accum.data_ptr(),
            params_f64.data_ptr(), seed_i64_buf.data_ptr(), rng_step_buf.data_ptr(), rebuild_flag.data_ptr(),
            x_ckpt.data_ptr(), v_ckpt.data_ptr(), f_ckpt.data_ptr(), ke_ckpt.data_ptr(), rng_ckpt.data_ptr(),
            n, int(sub_step), int(bool(check_half_skin)) | (2 if rng_row is not None else 0), _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "ckpt_and_baoab_step1")


def native_wrap_and_clear(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    x_ref: torch.Tensor,
    cell_gpu: torch.Tensor,
    inv_cell_gpu: torch.Tensor,
    err_buf: torch.Tensor,
    rebuild_flag: torch.Tensor,
    gate_buf: torch.Tensor,
    n_atoms: int,
    do_wrap: bool,
) -> None:
    n = int(n_atoms)
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(x_ref, "x_ref", torch.float64, dev, (n, 3))
    _check_buf(cell_gpu, "cell_gpu", torch.float64, dev, (3, 3))
    _check_buf(inv_cell_gpu, "inv_cell_gpu", torch.float64, dev, (3, 3))
    _check_min_1d(err_buf, "err_buf", torch.int32, dev, 1)
    _check_min_1d(rebuild_flag, "rebuild_flag", torch.int32, dev, 1)
    _check_min_1d(gate_buf, "gate_buf", torch.int32, dev, 1)
    _check_restrict_contract(
        writable=(("x_gpu", x_gpu), ("x_ref", x_ref), ("err_buf", err_buf), ("rebuild_flag", rebuild_flag)),
        readonly=(("cell_gpu", cell_gpu), ("inv_cell_gpu", inv_cell_gpu), ("gate_buf", gate_buf)),
    )
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_wrap_and_clear(
            x_gpu.data_ptr(), x_ref.data_ptr(), cell_gpu.data_ptr(), inv_cell_gpu.data_ptr(),
            err_buf.data_ptr(), rebuild_flag.data_ptr(), gate_buf.data_ptr(),
            n, 1 if do_wrap else 0, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "wrap_and_clear")


def native_nblist_unique_image_f32(
    lib, x_gpu, cell_gpu, inv_cell_gpu, r_list_sq_f64, nbr_packed, nbr_cnt, err_buf, gate_buf, n_atoms, cap,
) -> None:
    native_nblist_unique_image(lib, x_gpu, cell_gpu, inv_cell_gpu, r_list_sq_f64, nbr_packed,
                               nbr_cnt, err_buf, gate_buf, n_atoms, cap, f32=True)


def native_nblist_unique_image(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    cell_gpu: torch.Tensor,
    inv_cell_gpu: torch.Tensor,
    r_list_sq_f64: torch.Tensor,
    nbr_packed: torch.Tensor,
    nbr_cnt: torch.Tensor,
    err_buf: torch.Tensor,
    gate_buf: torch.Tensor,
    n_atoms: int,
    cap: int,
    *, f32: bool = False,
) -> None:
    n, c = int(n_atoms), int(cap)
    if c < 1:
        raise ValueError(f"[gpu_md.native_md] Invalid unique_image cap={c}")
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(cell_gpu, "cell_gpu", torch.float64, dev, (3, 3))
    _check_buf(inv_cell_gpu, "inv_cell_gpu", torch.float64, dev, (3, 3))
    _check_min_1d(r_list_sq_f64, "r_list_sq_f64", torch.float64, dev, 1)
    _check_buf(nbr_packed, "nbr_packed", torch.int32, dev, (n, c))
    _check_buf(nbr_cnt, "nbr_cnt", torch.int32, dev, (n,))
    _check_min_1d(err_buf, "err_buf", torch.int32, dev, 1)
    _check_min_1d(gate_buf, "gate_buf", torch.int32, dev, 1)
    _check_restrict_contract(
        writable=(("nbr_packed", nbr_packed), ("nbr_cnt", nbr_cnt), ("err_buf", err_buf)),
        readonly=(
            ("x_gpu", x_gpu), ("cell_gpu", cell_gpu), ("inv_cell_gpu", inv_cell_gpu),
            ("r_list_sq_f64", r_list_sq_f64), ("gate_buf", gate_buf),
        ),
    )
    with torch.musa.device(dev):
        launch = (lib.dpa4c_md_launch_nblist_unique_image_f32 if f32
                  else lib.dpa4c_md_launch_nblist_unique_image)
        rc = launch(
            x_gpu.data_ptr(), cell_gpu.data_ptr(), inv_cell_gpu.data_ptr(), r_list_sq_f64.data_ptr(),
            nbr_packed.data_ptr(), nbr_cnt.data_ptr(), err_buf.data_ptr(), gate_buf.data_ptr(),
            n, c, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "nblist_unique_image_f32" if f32 else "nblist_unique_image")


def typed_limit() -> int:
    return 2016 if os.getenv("DPA4C_W2_TYPED_2240") == "0" else 2240


def native_wrap_and_cell_hist(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    x_ref: torch.Tensor,
    cell_gpu: torch.Tensor,
    inv_cell_gpu: torch.Tensor,
    atom_cell: torch.Tensor,
    block_hist: torch.Tensor,
    gate_buf: torch.Tensor,
    n_atoms: int,
    nx: int,
    ny: int,
    nz: int,
    do_wrap: bool,
    rebuild_counter: Optional[torch.Tensor] = None,
) -> None:
    n, gx, gy, gz = int(n_atoms), int(nx), int(ny), int(nz)
    ncells = gx * gy * gz
    nblocks = (n + 255) // 256
    if gx < 1 or gy < 1 or gz < 1 or ncells > 2048:
        raise ValueError(f"[gpu_md.native_md] Invalid wrap_and_cell_hist grid=({gx},{gy},{gz}), ncells={ncells}")
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(x_ref, "x_ref", torch.float64, dev, (n, 3))
    _check_buf(cell_gpu, "cell_gpu", torch.float64, dev, (3, 3))
    _check_buf(inv_cell_gpu, "inv_cell_gpu", torch.float64, dev, (3, 3))
    _check_buf(atom_cell, "atom_cell", torch.int32, dev, (n,))
    _check_buf(block_hist, "block_hist", torch.int32, dev, (nblocks, ncells))
    fused = rebuild_counter is not None
    _check_min_1d(gate_buf, "gate_buf", torch.int32, dev, 5 if fused else 1)
    if fused:
        _check_buf(rebuild_counter, "rebuild_counter", torch.int32, dev, (1,))
    extra = (("gate_buf", gate_buf), ("rebuild_counter", rebuild_counter)) if fused else ()
    _check_restrict_contract(
        writable=(("x_gpu", x_gpu), ("x_ref", x_ref), ("atom_cell", atom_cell), ("block_hist", block_hist)) + extra,
        readonly=(("cell_gpu", cell_gpu), ("inv_cell_gpu", inv_cell_gpu))
                 + (() if fused else (("gate_buf", gate_buf),)),
    )
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_wrap_and_cell_hist(
            x_gpu.data_ptr(), x_ref.data_ptr(), cell_gpu.data_ptr(), inv_cell_gpu.data_ptr(),
            atom_cell.data_ptr(), block_hist.data_ptr(), gate_buf.data_ptr(),
            rebuild_counter.data_ptr() if fused else 0,
            n, gx, gy, gz, 1 if do_wrap else 0, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "wrap_and_cell_hist")


def native_cell_scan_offsets(
    lib: ctypes.CDLL,
    block_hist: torch.Tensor,
    block_off: torch.Tensor,
    cell_off: torch.Tensor,
    err_buf: torch.Tensor,
    rebuild_flag: torch.Tensor,
    gate_buf: torch.Tensor,
    nblocks: int,
    ncells: int,
) -> None:
    nb, nc = int(nblocks), int(ncells)
    if nb < 1 or nc < 1 or nc > 2048:
        raise ValueError(f"[gpu_md.native_md] Invalid cell_scan_offsets nblocks={nb}, ncells={nc}")
    dev = block_hist.device
    _check_buf(block_hist, "block_hist", torch.int32, dev, (nb, nc))
    _check_buf(block_off, "block_off", torch.int32, dev, (nb, nc))
    _check_buf(cell_off, "cell_off", torch.int32, dev, (nc + 1,))
    _check_min_1d(err_buf, "err_buf", torch.int32, dev, 1)
    _check_min_1d(rebuild_flag, "rebuild_flag", torch.int32, dev, 1)
    _check_min_1d(gate_buf, "gate_buf", torch.int32, dev, 1)
    _check_restrict_contract(
        writable=(("block_off", block_off), ("cell_off", cell_off), ("err_buf", err_buf), ("rebuild_flag", rebuild_flag)),
        readonly=(("block_hist", block_hist), ("gate_buf", gate_buf)),
    )
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_cell_scan_offsets(
            block_hist.data_ptr(), block_off.data_ptr(), cell_off.data_ptr(),
            err_buf.data_ptr(), rebuild_flag.data_ptr(), gate_buf.data_ptr(),
            nb, nc, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "cell_scan_offsets")


def _check_cell_xj(xj: torch.Tensor, dev: torch.device, n_pad: int) -> None:
    _check_buf(xj, "cell_xj_f32", torch.float32, dev, (n_pad, 4))
    if xj.data_ptr() & 15:
        raise ValueError("cell_xj_f32 requires 16-byte alignment")


def native_cell_scatter_det_soa_xj(
    lib, x_gpu, atom_cell, block_off, cell_off, cell_atoms, cell_x_soa, gate_buf, n_atoms, ncells, n_pad, cell_xj_f32,
    *, in_cnt=None, slot_err=None,
) -> None:
    if cell_xj_f32 is None:
        raise ValueError("Missing packed coordinates")
    native_cell_scatter_det_soa(lib, x_gpu, atom_cell, block_off, cell_off, cell_atoms, cell_x_soa, gate_buf,
                                n_atoms, ncells, n_pad, cell_xj_f32=cell_xj_f32, in_cnt=in_cnt, slot_err=slot_err)


def native_cell_scatter_det_soa(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    atom_cell: torch.Tensor,
    block_off: torch.Tensor,
    cell_off: torch.Tensor,
    cell_atoms: torch.Tensor,
    cell_x_soa: torch.Tensor,
    gate_buf: torch.Tensor,
    n_atoms: int,
    ncells: int,
    n_pad: int,
    *, cell_xj_f32: Optional[torch.Tensor] = None,
    in_cnt: Optional[torch.Tensor] = None, slot_err: Optional[torch.Tensor] = None,
) -> None:
    n, nc, npad = int(n_atoms), int(ncells), int(n_pad)
    nblocks = (n + 255) // 256
    if n < 1 or not 1 <= nc <= 16384 or npad < n:
        raise ValueError(f"[gpu_md.native_md] Invalid cell_scatter_det_soa n={n}, nc={nc}, n_pad={npad}")
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(atom_cell, "atom_cell", torch.int32, dev, (n,))
    _check_buf(block_off, "block_off", torch.int32, dev, (nblocks, nc))
    _check_buf(cell_off, "cell_off", torch.int32, dev, (nc + 1,))
    _check_buf(cell_atoms, "cell_atoms", torch.int32, dev, (n,))
    _check_buf(cell_x_soa, "cell_x_soa", torch.float64, dev, (3, npad))
    _check_min_1d(gate_buf, "gate_buf", torch.int32, dev, 1)
    outputs = (("cell_atoms", cell_atoms), ("cell_x_soa", cell_x_soa))
    xj = ()
    if cell_xj_f32 is not None:
        _check_cell_xj(cell_xj_f32, dev, npad)
        outputs += (("cell_xj_f32", cell_xj_f32),)
        if in_cnt is not None:
            _check_buf(in_cnt, "in_cnt", torch.int32, dev, (n,))
            outputs += (("in_cnt", in_cnt),)
        if slot_err is not None:
            _check_buf(slot_err, "slot_err", torch.int32, dev, (1,))
            outputs += (("slot_err", slot_err),)
        xj = (cell_xj_f32.data_ptr(), in_cnt.data_ptr() if in_cnt is not None else 0,
              slot_err.data_ptr() if slot_err is not None else 0)
    elif in_cnt is not None or slot_err is not None:
        raise ValueError("Owner reset requires packed scatter")
    _check_restrict_contract(
        writable=outputs,
        readonly=(("x_gpu", x_gpu), ("atom_cell", atom_cell), ("block_off", block_off),
                  ("cell_off", cell_off), ("gate_buf", gate_buf)),
    )
    with torch.musa.device(dev):
        launch = (lib.dpa4c_md_launch_cell_scatter_det_soa_xj if xj
                  else lib.dpa4c_md_launch_cell_scatter_det_soa)
        rc = launch(
            x_gpu.data_ptr(), atom_cell.data_ptr(), block_off.data_ptr(), cell_off.data_ptr(),
            cell_atoms.data_ptr(), cell_x_soa.data_ptr(), *xj, gate_buf.data_ptr(),
            n, nc, npad, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "cell_scatter_det_soa_xj" if xj else "cell_scatter_det_soa")


def _cell_nblist_v2(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    shifts_27: torch.Tensor,
    r_list_sq_f64: torch.Tensor,
    atom_cell: torch.Tensor,
    nbr_cell_tbl: torch.Tensor,
    nbr_shift_tbl: torch.Tensor,
    cell_off: torch.Tensor,
    cell_atoms: torch.Tensor,
    cell_x_soa: torch.Tensor,
    nbr_packed: torch.Tensor,
    nbr_cnt: torch.Tensor,
    err_buf: Optional[torch.Tensor],
    gate_buf: Optional[torch.Tensor],
    n_atoms: int,
    ncells: int,
    n_pad: int,
    cap: int,
    *, runs: bool, cell_xj_f32: Optional[torch.Tensor] = None,
    nbr_slot: Optional[torch.Tensor] = None, in_cnt: Optional[torch.Tensor] = None,
    status: Optional[torch.Tensor] = None, gated: bool = False,
    types_act: Optional[torch.Tensor] = None, t_act: int = 0,
    nbr_fast: Optional[torch.Tensor] = None,
) -> None:
    n, nc, npad, c = int(n_atoms), int(ncells), int(n_pad), int(cap)
    if nc < 27 or npad < n or c < 1:
        raise ValueError(f"[gpu_md.native_md] Invalid cell_nblist_v2 n={n}, nc={nc}, n_pad={npad}, cap={c}")
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(shifts_27, "shifts_27", torch.float64, dev, (27, 3))
    _check_min_1d(r_list_sq_f64, "r_list_sq_f64", torch.float64, dev, 1)
    _check_buf(atom_cell, "atom_cell", torch.int32, dev, (n,))
    if runs:
        _check_buf(nbr_cell_tbl, "nbr_run_off", torch.int32, dev, (nc + 1,))
        if not isinstance(nbr_shift_tbl, torch.Tensor) or len(nbr_shift_tbl.shape) != 2:
            raise ValueError("nbr_runs must be a [count, 3] tensor")
        count = nbr_shift_tbl.shape[0]
        if not nc <= count <= nc * 27:
            raise ValueError("Invalid number of cell runs")
        _check_buf(nbr_shift_tbl, "nbr_runs", torch.int32, dev, (count, 3))
    else:
        _check_buf(nbr_cell_tbl, "nbr_cell_tbl", torch.int32, dev, (nc, 27))
        _check_buf(nbr_shift_tbl, "nbr_shift_tbl", torch.int32, dev, (nc, 27))
    _check_buf(cell_off, "cell_off", torch.int32, dev, (nc + 1,))
    _check_buf(cell_atoms, "cell_atoms", torch.int32, dev, (n,))
    _check_buf(cell_x_soa, "cell_x_soa", torch.float64, dev, (3, npad))
    _check_buf(nbr_packed, "nbr_packed", torch.int32, dev, (n, c))
    _check_buf(nbr_cnt, "nbr_cnt", torch.int32, dev, (n,))
    xj = ()
    packed = ()
    if cell_xj_f32 is not None:
        _check_cell_xj(cell_xj_f32, dev, npad)
        xj = (cell_xj_f32.data_ptr(),)
        packed = (("cell_xj_f32", cell_xj_f32),)
    if nbr_fast is not None:
        if not (runs and xj and status is None and 1 <= n <= typed_limit() and 1 <= t_act <= 3 and c <= 192):
            raise ValueError("Typed scan requires directed packed runs and bounded active species")
        _check_buf(types_act, "types_act", torch.int32, dev, (n,))
        _check_buf(nbr_fast, "nbr_fast", torch.int32, dev, (n, c))
        _check_min_1d(err_buf, "err_buf", torch.int32, dev, 1)
        _check_min_1d(gate_buf, "gate_buf", torch.int32, dev, 1)
        outputs = (("err_buf", err_buf), ("nbr_fast", nbr_fast))
        packed += (("gate_buf", gate_buf), ("types_act", types_act))
        tail = (err_buf.data_ptr(), gate_buf.data_ptr(), nbr_fast.data_ptr(), types_act.data_ptr(), n, npad, c, t_act)
        launch = lib.dpa4c_md_launch_cell_nblist_v2_runs_coop_typed
        name = "cell_nblist_v2_runs_coop_typed"
    elif status is not None:
        if not (runs and xj and 1 <= n <= 16384):
            raise ValueError("Owner scan requires packed cell runs and 14-bit atom indices")
        _check_buf(nbr_slot, "nbr_slot", torch.int32, dev, (n, c))
        _check_buf(in_cnt, "in_cnt", torch.int32, dev, (n,))
        _check_min_1d(status, "status", torch.int32, dev, 4)
        outputs = (("nbr_slot", nbr_slot), ("in_cnt", in_cnt), ("status", status))
        tail = (nbr_slot.data_ptr(), in_cnt.data_ptr(), status.data_ptr(), n, npad, c, int(gated))
        if types_act is None and not t_act:
            launch = lib.dpa4c_md_launch_cell_nblist_v2_runs_f32_owner
            name = "cell_nblist_v2_runs_f32_owner"
        else:
            if types_act is None or not 1 <= t_act <= 4:
                raise ValueError("Packed owner scan requires 1..4 active species")
            _check_buf(types_act, "types_act", torch.int32, dev, (n,))
            packed += (("types_act", types_act),)
            tail += (types_act.data_ptr(), t_act)
            launch = lib.dpa4c_md_launch_cell_nblist_v2_runs_coop_owner
            name = "cell_nblist_v2_runs_coop_owner"
    else:
        _check_min_1d(err_buf, "err_buf", torch.int32, dev, 1)
        _check_min_1d(gate_buf, "gate_buf", torch.int32, dev, 1)
        outputs = (("err_buf", err_buf),)
        packed += (("gate_buf", gate_buf),)
        tail = (err_buf.data_ptr(), gate_buf.data_ptr(), n, npad, c)
        launch = (lib.dpa4c_md_launch_cell_nblist_v2_runs_coop if xj
                  else lib.dpa4c_md_launch_cell_nblist_v2_runs if runs
                  else lib.dpa4c_md_launch_cell_nblist_v2_fast)
        name = "cell_nblist_v2_runs_coop" if xj else "cell_nblist_v2_runs" if runs else "cell_nblist_v2_fast"
    _check_restrict_contract(
        writable=(("nbr_packed", nbr_packed), ("nbr_cnt", nbr_cnt), *outputs),
        readonly=(
            ("x_gpu", x_gpu), ("shifts_27", shifts_27), ("r_list_sq_f64", r_list_sq_f64),
            ("atom_cell", atom_cell), ("nbr_cell_tbl", nbr_cell_tbl), ("nbr_shift_tbl", nbr_shift_tbl),
            ("cell_off", cell_off), ("cell_atoms", cell_atoms), ("cell_x_soa", cell_x_soa),
            *packed,
        ),
    )
    with torch.musa.device(dev):
        rc = launch(
            x_gpu.data_ptr(), shifts_27.data_ptr(), r_list_sq_f64.data_ptr(),
            atom_cell.data_ptr(), nbr_cell_tbl.data_ptr(), nbr_shift_tbl.data_ptr(),
            cell_off.data_ptr(), cell_atoms.data_ptr(), cell_x_soa.data_ptr(), *xj,
            nbr_packed.data_ptr(), nbr_cnt.data_ptr(), *tail, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, name)


def native_cell_nblist_v2_fast(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    shifts_27: torch.Tensor,
    r_list_sq_f64: torch.Tensor,
    atom_cell: torch.Tensor,
    nbr_cell_tbl: torch.Tensor,
    nbr_shift_tbl: torch.Tensor,
    cell_off: torch.Tensor,
    cell_atoms: torch.Tensor,
    cell_x_soa: torch.Tensor,
    nbr_packed: torch.Tensor,
    nbr_cnt: torch.Tensor,
    err_buf: torch.Tensor,
    gate_buf: torch.Tensor,
    n_atoms: int,
    ncells: int,
    n_pad: int,
    cap: int,
) -> None:
    _cell_nblist_v2(
        lib, x_gpu, shifts_27, r_list_sq_f64, atom_cell, nbr_cell_tbl, nbr_shift_tbl,
        cell_off, cell_atoms, cell_x_soa, nbr_packed, nbr_cnt, err_buf, gate_buf,
        n_atoms, ncells, n_pad, cap, runs=False,
    )


def native_cell_nblist_v2_runs(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    shifts_27: torch.Tensor,
    r_list_sq_f64: torch.Tensor,
    atom_cell: torch.Tensor,
    nbr_run_off: torch.Tensor,
    nbr_runs: torch.Tensor,
    cell_off: torch.Tensor,
    cell_atoms: torch.Tensor,
    cell_x_soa: torch.Tensor,
    nbr_packed: torch.Tensor,
    nbr_cnt: torch.Tensor,
    err_buf: torch.Tensor,
    gate_buf: torch.Tensor,
    n_atoms: int,
    ncells: int,
    n_pad: int,
    cap: int,
) -> None:
    _cell_nblist_v2(
        lib, x_gpu, shifts_27, r_list_sq_f64, atom_cell, nbr_run_off, nbr_runs,
        cell_off, cell_atoms, cell_x_soa, nbr_packed, nbr_cnt, err_buf, gate_buf,
        n_atoms, ncells, n_pad, cap, runs=True,
    )


def native_cell_nblist_v2_runs_f32(
    lib, x_gpu, shifts_27, r_list_sq_f64, atom_cell, nbr_run_off, nbr_runs,
    cell_off, cell_atoms, cell_x_soa, nbr_packed, nbr_cnt, err_buf, gate_buf,
    n_atoms, ncells, n_pad, cap, cell_xj_f32, *, nbr_fast=None, types_act=None, t_act=0,
) -> None:
    if cell_xj_f32 is None:
        raise ValueError("Missing packed coordinates")
    _cell_nblist_v2(
        lib, x_gpu, shifts_27, r_list_sq_f64, atom_cell, nbr_run_off, nbr_runs,
        cell_off, cell_atoms, cell_x_soa, nbr_packed, nbr_cnt, err_buf, gate_buf,
        n_atoms, ncells, n_pad, cap, runs=True, cell_xj_f32=cell_xj_f32,
        nbr_fast=nbr_fast, types_act=types_act, t_act=t_act,
    )


def native_cell_nblist_v2_runs_f32_owner(
    lib, x_gpu, shifts_27, r_list_sq_f64, atom_cell, nbr_run_off, nbr_runs,
    cell_off, cell_atoms, cell_x_soa, cell_xj_f32, nbr_packed, nbr_cnt, nbr_slot, in_cnt, status,
    n_atoms, ncells, n_pad, cap, *, gated, types_act=None, t_act=0,
) -> None:
    _cell_nblist_v2(
        lib, x_gpu, shifts_27, r_list_sq_f64, atom_cell, nbr_run_off, nbr_runs,
        cell_off, cell_atoms, cell_x_soa, nbr_packed, nbr_cnt, None, None,
        n_atoms, ncells, n_pad, cap, runs=True, cell_xj_f32=cell_xj_f32,
        nbr_slot=nbr_slot, in_cnt=in_cnt, status=status, gated=gated, types_act=types_act, t_act=t_act,
    )


def native_reorder_state_9(
    lib: ctypes.CDLL,
    order: torch.Tensor,
    x: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    atype_act: torch.Tensor,
    mass: torch.Tensor,
    inv_mass: torch.Tensor,
    sqrt_inv_mass: torch.Tensor,
    perm_to_orig: torch.Tensor,
    ke_accum: torch.Tensor,
    x_tmp: torch.Tensor,
    v_tmp: torch.Tensor,
    f_tmp: torch.Tensor,
    atype_tmp: torch.Tensor,
    mass_tmp: torch.Tensor,
    inv_mass_tmp: torch.Tensor,
    sqrt_invm_tmp: torch.Tensor,
    perm_tmp: torch.Tensor,
    ke_tmp: torch.Tensor,
) -> None:
    """2-kernel native Morton state permutation (gather -> commit) preserving fixed GPU addresses."""
    dev = x.device
    n = int(x.shape[0])
    _check_buf(order, "order", torch.int64, dev, (n,))
    src = (
        ("x", x, torch.float64, (n, 3)),
        ("v", v, torch.float64, (n, 3)),
        ("f", f, torch.float64, (n, 3)),
        ("atype_act", atype_act, torch.int32, (n,)),
        ("mass", mass, torch.float64, (n,)),
        ("inv_mass", inv_mass, torch.float64, (n,)),
        ("sqrt_inv_mass", sqrt_inv_mass, torch.float64, (n,)),
        ("perm_to_orig", perm_to_orig, torch.int64, (n,)),
        ("ke_accum", ke_accum, torch.float64, (n,)),
    )
    dst = (
        ("x_tmp", x_tmp, torch.float64, (n, 3)),
        ("v_tmp", v_tmp, torch.float64, (n, 3)),
        ("f_tmp", f_tmp, torch.float64, (n, 3)),
        ("atype_tmp", atype_tmp, torch.int32, (n,)),
        ("mass_tmp", mass_tmp, torch.float64, (n,)),
        ("inv_mass_tmp", inv_mass_tmp, torch.float64, (n,)),
        ("sqrt_invm_tmp", sqrt_invm_tmp, torch.float64, (n,)),
        ("perm_tmp", perm_tmp, torch.int64, (n,)),
        ("ke_tmp", ke_tmp, torch.float64, (n,)),
    )
    for name, t, dt, shp in src:
        _check_buf(t, name, dt, dev, shp)
    for name, t, dt, shp in dst:
        _check_buf(t, name, dt, dev, shp)
    src_pairs = tuple((name, t) for name, t, _, _ in src)
    dst_pairs = tuple((name, t) for name, t, _, _ in dst)
    _check_restrict_contract(writable=dst_pairs, readonly=(("order", order),) + src_pairs)
    _check_restrict_contract(writable=src_pairs, readonly=dst_pairs)
    with torch.musa.device(dev):
        stream = _current_stream_ptr(dev)
        rc1 = lib.dpa4c_md_launch_gather_state_9(
            order.data_ptr(),
            x.data_ptr(), v.data_ptr(), f.data_ptr(), atype_act.data_ptr(),
            mass.data_ptr(), inv_mass.data_ptr(), sqrt_inv_mass.data_ptr(),
            perm_to_orig.data_ptr(), ke_accum.data_ptr(),
            x_tmp.data_ptr(), v_tmp.data_ptr(), f_tmp.data_ptr(), atype_tmp.data_ptr(),
            mass_tmp.data_ptr(), inv_mass_tmp.data_ptr(), sqrt_invm_tmp.data_ptr(),
            perm_tmp.data_ptr(), ke_tmp.data_ptr(),
            n, stream,
        )
        _check_rc(lib, rc1, "gather_state_9")
        rc2 = lib.dpa4c_md_launch_commit_state_9(
            x_tmp.data_ptr(), v_tmp.data_ptr(), f_tmp.data_ptr(), atype_tmp.data_ptr(),
            mass_tmp.data_ptr(), inv_mass_tmp.data_ptr(), sqrt_invm_tmp.data_ptr(),
            perm_tmp.data_ptr(), ke_tmp.data_ptr(),
            x.data_ptr(), v.data_ptr(), f.data_ptr(), atype_act.data_ptr(),
            mass.data_ptr(), inv_mass.data_ptr(), sqrt_inv_mass.data_ptr(),
            perm_to_orig.data_ptr(), ke_accum.data_ptr(),
            n, stream,
        )
        _check_rc(lib, rc2, "commit_state_9")


def native_gate_rebuild(
    lib: ctypes.CDLL,
    rebuild_flag: torch.Tensor,
    gate_buf: torch.Tensor,
    err_buf: torch.Tensor,
    reb_cnt: torch.Tensor,
) -> None:
    """Latch predictive flag==1 into gate_buf=1 (clearing flag=0) for in-graph rebuild."""
    dev = rebuild_flag.device
    _check_min_1d(rebuild_flag, "rebuild_flag", torch.int32, dev, 1)
    _check_min_1d(gate_buf, "gate_buf", torch.int32, dev, 1)
    _check_min_1d(err_buf, "err_buf", torch.int32, dev, 1)
    _check_min_1d(reb_cnt, "reb_cnt", torch.int32, dev, 1)
    _check_restrict_contract(
        writable=(("rebuild_flag", rebuild_flag), ("gate_buf", gate_buf), ("reb_cnt", reb_cnt)),
        readonly=(("err_buf", err_buf),),
    )
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_gate_rebuild(
            rebuild_flag.data_ptr(), gate_buf.data_ptr(),
            err_buf.data_ptr(), reb_cnt.data_ptr(), _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "gate_rebuild")


def native_latch_err_to_flag(
    lib: ctypes.CDLL,
    rebuild_flag: torch.Tensor,
    err_buf: torch.Tensor,
) -> None:
    """Escalate any in-graph CAP overflow (err_buf > 0) to sticky rebuild_flag >= 4."""
    dev = rebuild_flag.device
    _check_min_1d(rebuild_flag, "rebuild_flag", torch.int32, dev, 1)
    _check_min_1d(err_buf, "err_buf", torch.int32, dev, 1)
    _check_disjoint(rebuild_flag, err_buf, "rebuild_flag", "err_buf")
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_latch_err_to_flag(
            rebuild_flag.data_ptr(), err_buf.data_ptr(), _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "latch_err_to_flag")


def native_gated_rebuild_and_baoab_s1_small(
    lib: ctypes.CDLL,
    x_in: torch.Tensor,
    x_out: torch.Tensor,
    x_ref: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    inv_mass: torch.Tensor,
    sqrt_inv_mass: torch.Tensor,
    perm_to_orig: torch.Tensor,
    params_f64: torch.Tensor,
    seed_i64_buf: torch.Tensor,
    rng_step_buf: torch.Tensor,
    rebuild_flag: torch.Tensor,
    geom_f64: torch.Tensor,
    nbr_packed: torch.Tensor,
    nbr_cnt: torch.Tensor,
    err_buf: torch.Tensor,
    reb_cnt: torch.Tensor,
    n_atoms: int,
    cap: int,
) -> None:
    """4-in-1 fused in-graph segment boundary (gate + wrap_clear + LDS unique_image + baoab_step1) for N <= 256."""
    n, c = int(n_atoms), int(cap)
    if n < 1 or n > 256 or c < 1 or c > 0x7FFFFFFF:
        raise ValueError(f"[gpu_md.native_md] Invalid gated_rebuild_and_baoab_s1_small n={n}, cap={c}")
    dev = x_in.device
    _check_buf(x_in, "x_in", torch.float64, dev, (n, 3))
    _check_buf(x_out, "x_out", torch.float64, dev, (n, 3))
    _check_buf(x_ref, "x_ref", torch.float64, dev, (n, 3))
    _check_buf(v, "v", torch.float64, dev, (n, 3))
    _check_buf(f, "f", torch.float64, dev, (n, 3))
    _check_buf(inv_mass, "inv_mass", torch.float64, dev, (n,))
    _check_buf(sqrt_inv_mass, "sqrt_inv_mass", torch.float64, dev, (n,))
    _check_buf(perm_to_orig, "perm_to_orig", torch.int64, dev, (n,))
    _check_min_1d(params_f64, "params_f64", torch.float64, dev, 7)
    _check_min_1d(seed_i64_buf, "seed_i64_buf", torch.int64, dev, 2)
    _check_min_1d(rng_step_buf, "rng_step_buf", torch.int32, dev, 1)
    _check_min_1d(rebuild_flag, "rebuild_flag", torch.int32, dev, 1)
    _check_min_1d(geom_f64, "geom_f64", torch.float64, dev, 19)
    _check_buf(nbr_packed, "nbr_packed", torch.int32, dev, (n, c))
    _check_buf(nbr_cnt, "nbr_cnt", torch.int32, dev, (n,))
    _check_min_1d(err_buf, "err_buf", torch.int32, dev, 1)
    _check_min_1d(reb_cnt, "reb_cnt", torch.int32, dev, 1)
    _check_identical_or_disjoint(x_in, x_out, "x_in", "x_out")
    coord_writes: Tuple[Tuple[str, torch.Tensor], ...] = (("x_out", x_out),)
    if x_in.data_ptr() != x_out.data_ptr():
        coord_writes = coord_writes + (("x_in", x_in),)
    _check_restrict_contract(
        writable=coord_writes + (
            ("x_ref", x_ref), ("v", v), ("rebuild_flag", rebuild_flag),
            ("nbr_packed", nbr_packed), ("nbr_cnt", nbr_cnt), ("err_buf", err_buf), ("reb_cnt", reb_cnt),
        ),
        readonly=(
            ("f", f), ("inv_mass", inv_mass), ("sqrt_inv_mass", sqrt_inv_mass),
            ("perm_to_orig", perm_to_orig), ("params_f64", params_f64),
            ("seed_i64_buf", seed_i64_buf), ("rng_step_buf", rng_step_buf), ("geom_f64", geom_f64),
        ),
    )
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_gated_rebuild_and_baoab_s1_small(
            x_in.data_ptr(), x_out.data_ptr(), x_ref.data_ptr(), v.data_ptr(), f.data_ptr(),
            inv_mass.data_ptr(), sqrt_inv_mass.data_ptr(), perm_to_orig.data_ptr(),
            params_f64.data_ptr(), seed_i64_buf.data_ptr(), rng_step_buf.data_ptr(), rebuild_flag.data_ptr(),
            geom_f64.data_ptr(), nbr_packed.data_ptr(), nbr_cnt.data_ptr(), err_buf.data_ptr(), reb_cnt.data_ptr(),
            n, c, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "gated_rebuild_and_baoab_s1_small")


def native_gate_and_wrap_clear(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    x_ref: torch.Tensor,
    geom_f64: torch.Tensor,
    err_buf: torch.Tensor,
    rebuild_flag: torch.Tensor,
    gate_buf: torch.Tensor,
    reb_cnt: torch.Tensor,
    n_atoms: int,
) -> None:
    """2-in-1 fused in-graph device gate + strided wrap & X_REF save (1 CTA x 256T)."""
    n = int(n_atoms)
    if n < 1 or n > 0x7FFFFFFF:
        raise ValueError(f"[gpu_md.native_md] Invalid gate_and_wrap_clear n={n}")
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(x_ref, "x_ref", torch.float64, dev, (n, 3))
    _check_min_1d(geom_f64, "geom_f64", torch.float64, dev, 18)
    _check_min_1d(err_buf, "err_buf", torch.int32, dev, 1)
    _check_min_1d(rebuild_flag, "rebuild_flag", torch.int32, dev, 1)
    _check_min_1d(gate_buf, "gate_buf", torch.int32, dev, 1)
    _check_min_1d(reb_cnt, "reb_cnt", torch.int32, dev, 1)
    _check_restrict_contract(
        writable=(
            ("x_gpu", x_gpu), ("x_ref", x_ref), ("err_buf", err_buf),
            ("rebuild_flag", rebuild_flag), ("gate_buf", gate_buf), ("reb_cnt", reb_cnt),
        ),
        readonly=(("geom_f64", geom_f64),),
    )
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_gate_and_wrap_clear(
            x_gpu.data_ptr(), x_ref.data_ptr(), geom_f64.data_ptr(),
            err_buf.data_ptr(), rebuild_flag.data_ptr(), gate_buf.data_ptr(), reb_cnt.data_ptr(),
            n, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "gate_and_wrap_clear")


def native_build_rev_slot(
    lib: ctypes.CDLL,
    nbr_packed: torch.Tensor,
    nbr_cnt: torch.Tensor,
    opp_shift: torch.Tensor,
    rev_slot: torch.Tensor,
    err_buf: torch.Tensor,
    gate_buf: torch.Tensor,
    n_atoms: int,
    n_shifts: int,
    cap: int,
) -> None:
    """Build exact reverse-edge slot map `rev_slot[i, p] = j * CAP + p_rev` (GATE-capable, 0 LDS)."""
    n, ns, c = int(n_atoms), int(n_shifts), int(cap)
    if n < 0 or ns < 1 or ns > 1024 or c < 1 or (n * c) >= 0x7FFFFFFF:
        raise ValueError(f"[gpu_md.native_md] Invalid build_rev_slot dims: n={n}, ns={ns}, cap={c}")
    if n == 0:
        return
    dev = nbr_packed.device
    _check_buf(nbr_packed, "nbr_packed", torch.int32, dev, (n, c))
    _check_buf(nbr_cnt, "nbr_cnt", torch.int32, dev, (n,))
    _check_buf(opp_shift, "opp_shift", torch.int32, dev, (ns,))
    _check_buf(rev_slot, "rev_slot", torch.int32, dev, (n, c))
    _check_min_1d(err_buf, "err_buf", torch.int32, dev, 1)
    _check_min_1d(gate_buf, "gate_buf", torch.int32, dev, 1)
    _check_restrict_contract(
        writable=(("rev_slot", rev_slot), ("err_buf", err_buf)),
        readonly=(
            ("nbr_packed", nbr_packed), ("nbr_cnt", nbr_cnt),
            ("opp_shift", opp_shift), ("gate_buf", gate_buf),
        ),
    )
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_build_rev_slot(
            nbr_packed.data_ptr(), nbr_cnt.data_ptr(), opp_shift.data_ptr(),
            rev_slot.data_ptr(), err_buf.data_ptr(), gate_buf.data_ptr(),
            n, ns, c, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "build_rev_slot")


def native_r1_wcoal(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    x_ref: torch.Tensor,
    cell_gpu: torch.Tensor,
    inv_cell_gpu: torch.Tensor,
    atom_cell: torch.Tensor,
    cell_cnt: torch.Tensor,
    gate_buf: torch.Tensor,
    n_atoms: int,
    nx: int,
    ny: int,
    nz: int,
    *,
    do_wrap: bool = True,
    rebuild_counter: Optional[torch.Tensor] = None,
) -> None:
    """Wave-18 R1: wrap + X_REF + warp-run coalesced atomic CELL_CNT (0 B LMS, GATE/fused-boundary)."""
    n, gx, gy, gz = int(n_atoms), int(nx), int(ny), int(nz)
    ncells = gx * gy * gz
    if n < 0 or gx < 1 or gy < 1 or gz < 1 or ncells > 8192:
        raise ValueError(f"[gpu_md.native_md] Invalid r1_wcoal dims: n={n}, grid=({gx},{gy},{gz})")
    if n == 0:
        return
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(x_ref, "x_ref", torch.float64, dev, (n, 3))
    _check_buf(cell_gpu, "cell_gpu", torch.float64, dev, (3, 3))
    _check_buf(inv_cell_gpu, "inv_cell_gpu", torch.float64, dev, (3, 3))
    _check_buf(atom_cell, "atom_cell", torch.int32, dev, (n,))
    _check_buf(cell_cnt, "cell_cnt", torch.int32, dev, (ncells,))
    _check_min_1d(gate_buf, "gate_buf", torch.int32, dev, 4 if rebuild_counter is not None else 1)
    writable: Tuple[Tuple[str, torch.Tensor], ...] = (
        ("x_gpu", x_gpu), ("x_ref", x_ref), ("atom_cell", atom_cell), ("cell_cnt", cell_cnt),
    )
    readonly: Tuple[Tuple[str, torch.Tensor], ...] = (
        ("cell_gpu", cell_gpu), ("inv_cell_gpu", inv_cell_gpu),
    )
    if rebuild_counter is not None:
        _check_min_1d(rebuild_counter, "rebuild_counter", torch.int32, dev, 1)
        writable = writable + (("gate_buf", gate_buf), ("rebuild_counter", rebuild_counter))
    else:
        readonly = readonly + (("gate_buf", gate_buf),)
    _check_restrict_contract(writable=writable, readonly=readonly)
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_r1_wcoal(
            x_gpu.data_ptr(), x_ref.data_ptr(), cell_gpu.data_ptr(), inv_cell_gpu.data_ptr(),
            atom_cell.data_ptr(), cell_cnt.data_ptr(), gate_buf.data_ptr(),
            0 if rebuild_counter is None else rebuild_counter.data_ptr(),
            n, gx, gy, gz, 1 if do_wrap else 0, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "r1_wcoal")


def native_r2_scan8k(
    lib: ctypes.CDLL,
    cell_cnt: torch.Tensor,
    cell_off: torch.Tensor,
    cell_cur: torch.Tensor,
    err_buf: torch.Tensor,
    rebuild_flag: torch.Tensor,
    slot_err: Optional[torch.Tensor],
    gate_buf: torch.Tensor,
    ncells: int,
) -> None:
    """Wave-18 R2: 1-CTA exclusive scan of CELL_CNT + zero CELL_CNT + status clear (NCELLS <= 8192)."""
    nc = int(ncells)
    if nc < 1 or nc > 8192:
        raise ValueError(f"[gpu_md.native_md] Invalid r2_scan8k ncells={nc}")
    dev = cell_cnt.device
    _check_buf(cell_cnt, "cell_cnt", torch.int32, dev, (nc,))
    _check_buf(cell_off, "cell_off", torch.int32, dev, (nc + 1,))
    _check_buf(cell_cur, "cell_cur", torch.int32, dev, (nc,))
    _check_min_1d(err_buf, "err_buf", torch.int32, dev, 1)
    _check_min_1d(rebuild_flag, "rebuild_flag", torch.int32, dev, 1)
    _check_min_1d(gate_buf, "gate_buf", torch.int32, dev, 1)
    writable: Tuple[Tuple[str, torch.Tensor], ...] = (
        ("cell_cnt", cell_cnt), ("cell_off", cell_off), ("cell_cur", cell_cur),
        ("err_buf", err_buf), ("rebuild_flag", rebuild_flag),
    )
    if slot_err is not None:
        _check_min_1d(slot_err, "slot_err", torch.int32, dev, 1)
        writable = writable + (("slot_err", slot_err),)
    _check_restrict_contract(writable=writable, readonly=(("gate_buf", gate_buf),))
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_r2_scan8k(
            cell_cnt.data_ptr(), cell_off.data_ptr(), cell_cur.data_ptr(),
            err_buf.data_ptr(), rebuild_flag.data_ptr(),
            0 if slot_err is None else slot_err.data_ptr(),
            gate_buf.data_ptr(), nc, _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "r2_scan8k")


def native_r3_wcoal(
    lib: ctypes.CDLL,
    x_gpu: torch.Tensor,
    atom_cell: torch.Tensor,
    cell_cur: torch.Tensor,
    cell_atoms: torch.Tensor,
    cell_xj_f32: torch.Tensor,
    gate_buf: torch.Tensor,
    n_atoms: int,
    ncells: int,
    n_pad: int,
    *,
    in_cnt: Optional[torch.Tensor] = None,
    types_act: Optional[torch.Tensor] = None,
    t_act: int = 0,
) -> None:
    """Wave-18 R3: warp-run coalesced scatter into CELL_ATOMS & Packed4 CELL_XJ_F32 (with packed TYPE)."""
    n, nc, npad = int(n_atoms), int(ncells), int(n_pad)
    if n < 0 or n >= (1 << 21) or nc < 1 or nc > 8192 or npad < n:
        raise ValueError(f"[gpu_md.native_md] Invalid r3_wcoal dims: n={n}, nc={nc}, npad={npad}")
    if n == 0:
        return
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(atom_cell, "atom_cell", torch.int32, dev, (n,))
    _check_buf(cell_cur, "cell_cur", torch.int32, dev, (nc,))
    _check_buf(cell_atoms, "cell_atoms", torch.int32, dev, (n,))
    _check_buf(cell_xj_f32, "cell_xj_f32", torch.float32, dev, (npad, 4))
    _check_min_1d(gate_buf, "gate_buf", torch.int32, dev, 1)
    writable: Tuple[Tuple[str, torch.Tensor], ...] = (
        ("cell_cur", cell_cur), ("cell_atoms", cell_atoms), ("cell_xj_f32", cell_xj_f32),
    )
    readonly: Tuple[Tuple[str, torch.Tensor], ...] = (
        ("x_gpu", x_gpu), ("atom_cell", atom_cell), ("gate_buf", gate_buf),
    )
    if in_cnt is not None:
        _check_buf(in_cnt, "in_cnt", torch.int32, dev, (n,))
        writable = writable + (("in_cnt", in_cnt),)
    if types_act is not None:
        if not (1 <= int(t_act) <= 4):
            raise ValueError(f"[gpu_md.native_md] r3_wcoal packed types require 1..4 species, got {t_act}")
        _check_buf(types_act, "types_act", torch.int32, dev, (n,))
        readonly = readonly + (("types_act", types_act),)
    _check_restrict_contract(writable=writable, readonly=readonly)
    with torch.musa.device(dev):
        rc = lib.dpa4c_md_launch_r3_wcoal(
            x_gpu.data_ptr(), atom_cell.data_ptr(), cell_cur.data_ptr(),
            cell_atoms.data_ptr(), cell_xj_f32.data_ptr(),
            0 if in_cnt is None else in_cnt.data_ptr(),
            0 if types_act is None else types_act.data_ptr(),
            gate_buf.data_ptr(), n, int(t_act) if types_act is not None else 0,
            _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, "r3_wcoal")


def native_r4_epi(
    lib: ctypes.CDLL,
    mode: str,
    x_gpu: torch.Tensor,
    shifts_27: torch.Tensor,
    r_list_sq_f64: torch.Tensor,
    atom_cell: torch.Tensor,
    nbr_run_off: torch.Tensor,
    nbr_runs: torch.Tensor,
    cell_off: torch.Tensor,
    cell_atoms: torch.Tensor,
    cell_xj_f32: torch.Tensor,
    nbr_packed: torch.Tensor,
    nbr_cnt: torch.Tensor,
    status: torch.Tensor,
    n_atoms: int,
    ncells: int,
    n_pad: int,
    cap: int,
    *,
    gated: bool,
    aux_buf: Optional[torch.Tensor] = None,
    in_cnt: Optional[torch.Tensor] = None,
) -> None:
    """Wave-18 R4: 1-word epilogue-flush neighbor builder (`owner`, `typed`, or `plain`)."""
    n, nc, npad, c = int(n_atoms), int(ncells), int(n_pad), int(cap)
    if n < 0 or nc < 1 or nc > 8192 or npad < n or c < 1:
        raise ValueError(f"[gpu_md.native_md] Invalid r4_epi dims: n={n}, nc={nc}, npad={npad}, cap={c}")
    if n == 0:
        return
    dev = x_gpu.device
    _check_buf(x_gpu, "x_gpu", torch.float64, dev, (n, 3))
    _check_buf(shifts_27, "shifts_27", torch.float64, dev, (27, 3))
    _check_min_1d(r_list_sq_f64, "r_list_sq_f64", torch.float64, dev, 1)
    _check_buf(atom_cell, "atom_cell", torch.int32, dev, (n,))
    _check_buf(nbr_run_off, "nbr_run_off", torch.int32, dev, (nc + 1,))
    if nbr_runs.device != dev or nbr_runs.dtype != torch.int32 or nbr_runs.ndim != 2 or nbr_runs.shape[1] != 3 or not nbr_runs.is_contiguous():
        raise ValueError("[gpu_md.native_md] Invalid nbr_runs for r4_epi")
    _check_buf(cell_off, "cell_off", torch.int32, dev, (nc + 1,))
    _check_buf(cell_atoms, "cell_atoms", torch.int32, dev, (n,))
    _check_buf(cell_xj_f32, "cell_xj_f32", torch.float32, dev, (npad, 4))
    _check_buf(nbr_packed, "nbr_packed", torch.int32, dev, (n, c))
    _check_buf(nbr_cnt, "nbr_cnt", torch.int32, dev, (n,))
    _check_min_1d(status, "status", torch.int32, dev, 4)
    writable: Tuple[Tuple[str, torch.Tensor], ...] = (
        ("nbr_packed", nbr_packed), ("nbr_cnt", nbr_cnt), ("status", status),
    )
    if mode == "owner":
        if n > 16384 or aux_buf is None or in_cnt is None:
            raise ValueError("[gpu_md.native_md] r4_epi owner requires n<=16384, aux_buf, in_cnt")
        _check_buf(aux_buf, "aux_buf", torch.int32, dev, (n, c))
        _check_buf(in_cnt, "in_cnt", torch.int32, dev, (n,))
        writable = writable + (("aux_buf", aux_buf), ("in_cnt", in_cnt))
        launch = lib.dpa4c_md_launch_r4_epi_owner
    elif mode == "typed":
        if n > 16384 or n > typed_limit() or c > 192 or aux_buf is None:
            raise ValueError("[gpu_md.native_md] r4_epi typed bounds violated")
        _check_buf(aux_buf, "aux_buf", torch.int32, dev, (n, c))
        writable = writable + (("aux_buf", aux_buf),)
        launch = lib.dpa4c_md_launch_r4_epi_typed
    elif mode == "plain":
        if n >= (1 << 21):
            raise ValueError("[gpu_md.native_md] r4_epi plain requires n < 2^21")
        launch = lib.dpa4c_md_launch_r4_epi_plain
    else:
        raise ValueError(f"[gpu_md.native_md] Unknown r4_epi mode: {mode!r}")
    _check_restrict_contract(
        writable=writable,
        readonly=(
            ("x_gpu", x_gpu), ("shifts_27", shifts_27), ("r_list_sq_f64", r_list_sq_f64),
            ("atom_cell", atom_cell), ("nbr_run_off", nbr_run_off), ("nbr_runs", nbr_runs),
            ("cell_off", cell_off), ("cell_atoms", cell_atoms), ("cell_xj_f32", cell_xj_f32),
        ),
    )
    with torch.musa.device(dev):
        rc = launch(
            x_gpu.data_ptr(), shifts_27.data_ptr(), r_list_sq_f64.data_ptr(),
            atom_cell.data_ptr(), nbr_run_off.data_ptr(), nbr_runs.data_ptr(),
            cell_off.data_ptr(), cell_atoms.data_ptr(), cell_xj_f32.data_ptr(),
            nbr_packed.data_ptr(), nbr_cnt.data_ptr(),
            0 if aux_buf is None else aux_buf.data_ptr(),
            0 if in_cnt is None else in_cnt.data_ptr(),
            status.data_ptr(), n, c, 1 if gated else 0,
            _current_stream_ptr(dev),
        )
    _check_rc(lib, rc, f"r4_epi_{mode}")

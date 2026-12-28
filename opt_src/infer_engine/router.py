"""Scale-based router and autotuning search space for DPA4C Nano inference backends.

Routes among heterogeneous kernel families:
  - `cand_musa` : Native MTT S5000 (mp_31) Wave32 MUSA C++ 3-kernel engine (8-lane K1/K3 + 1-Wave32 K2)
  - `cand_a_3k` : Neon Candidate A zero-OOM lean hybrid (EdgeFwd + Readout + muBLAS FittingNet + EdgeBwd)
  - `cand_a_2k` : Neon Candidate A 2-kernel ultra-fused fallback (9/9 silicon-verified)
  - `cand_b`    : GPT-6.3 Astra pure-FMA pre-MLP compaction + forward-mode radial jet + lean muBLAS Node

Supports runtime override via:
  - explicit `backend` parameter (`"auto"`, `"cand_musa"`, `"cand_a"`, `"cand_a_lean"`, `"cand_a_2k"`, `"cand_a_3k"`, `"cand_b"`, `"cand_b_recompute"`)
  - environment variable `DPA4C_INFER_BACKEND`
  - environment variable `DPA4C_TUNE_JSON` (JSON dict or path to JSON file)
  - optional persisted `route_config.json` next to this module (written after S5000 sweep)
"""

from __future__ import annotations

import json
import operator
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VALID_BACKENDS = ("cand_musa", "cand_a_2k", "cand_a_3k", "cand_b")

# ABI 2682. The driver selects the K3 variant by size, CAP and virial request.
_V7_K2_MODES = {
    "v7_k12_sn6_p2_fp64": 96,
    "v7_k2_ro8_b4_kpart4_u2_p1": 98,
    "v7_k2_ro8_b4_kpart4_regd_p1": 100,
    "v7_k2_ro8_u2_p1_id": 102,
    "v7_k2_ro8_u2_pd0_p1_id": 104,
    "v7_k2_s1_128": 106,
    "v7_k12_wave32_b4": 108,
    "v7_k12_regd_b4": 110,
    "v7_k2_s1_opt": 112,
    "v7_k12_ns12_b4": 114,
    "v7_k12_a08_regd_b4": 116,
    "v7_k2_s1_step1_direct": 118,
    "v7_k12_owner_ns6_b2": 120,
    "v7_k12_owner4_b4": 122,
}


def v7_spline_route(n: int, mode: Optional[int] = None) -> Tuple[int, int, int, int]:
    """Return K1 block, K2 mode, K3 block and spline mode for an eligible context."""
    if mode is None:
        if n <= 384:
            mode = 96
        elif n <= 640:
            mode = 114
        elif n <= 1280:
            mode = 120
        elif n <= 2240:
            mode = 122
        elif n <= 2560:
            mode = 100
        elif n <= 4096:
            mode = 102
        else:
            mode = 118
    if mode == 96:
        return (192, 96, 64, 12)
    if mode == 114:
        return (128, 114, 64, 12)
    return (128, mode, 128, 20)


_K2_MODE_ALIASES: Dict[str, int] = {
    **_V7_K2_MODES,
    **{name.split("_", 2)[2]: code for name, code in _V7_K2_MODES.items()},
    "w1": 1, "w2": 2, "sn3": 3, "w4": 4, "sn6": 6, "w8": 8,
    "k12": 12, "b4w4": 16, "k12_sn6": 18, "k12_w2": 20, "b2w4": 24, "b4w2": 28,
    "lms32": 32, "a16w6": 34, "a16w3": 34, "a32w6": 36,
    "t4x4_m8": 38, "t4x4_m16": 40, "t4x4_m32": 42,
    "astat_m8": 44, "astat_m16": 46,
    "b8w4": 48, "mublas": 50,
    "wsoa_b2": 52, "wsoa_b4": 54, "fit_wsoa_b4": 56, "fit_wsoa_b8": 58,
    "astat8_v2": 60, "fit_astat16_v2": 62,
    "lms64": 64,
    "fit_wsoa_b4_u1_dslms": 66, "fit_b4_u1_dl": 66,
    "fit_wsoa_b4_u2_dslms": 68, "fit_b4_u2_dl": 68,
    "wsoa_b2_u4": 70,
    "wsoa_b1_ilp2": 72,
    "fit_wsoa_b2": 74,
    "fit_smemw_m32_k24": 76, "smemw_m32_k24": 76,
    "fit_smemw_m16_k32": 78, "smemw_m16_k32": 78,
    "fit_wsoa_b4_u1_dslms_simt": 80, "fit_b4_u1_dl_simt": 80,
    "fit_wsoa_b8_dslms_simt": 82, "fit_wsoa_b8_dslms": 82, "fit_b8_dl_simt": 82,
    "fit_wsoa_b4_64t_dslms_simt": 84, "fit_wsoa_b4_64t_dslms": 84, "fit_b4_64t_dl_simt": 84,
    "ro8_b4": 90, "ro8_b4_lmsd0": 92, "c3w_b8": 94,
}


def normalize_tuning_layer(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Canonicalize a single tuning override layer (`k2_mode` / string `k2_warps` -> int `k2_warps`)."""
    out = dict(raw)

    def _canon_k2(val: Any, name: str) -> int:
        if isinstance(val, bool) or type(val).__name__ == "bool_":
            raise TypeError(f"{name}: expected integer or mode alias, got bool ({val!r})")
        if getattr(val, "dtype", None) is not None and str(getattr(val, "dtype", "")).lower().endswith("bool"):
            raise TypeError(f"{name}: expected integer or mode alias, got boolean scalar ({val!r})")
        if isinstance(val, str):
            key = val.strip().lower()
            if key not in _K2_MODE_ALIASES:
                raise ValueError(f"Unknown {name} alias {val!r}; expected one of {sorted(_K2_MODE_ALIASES)}")
            return _K2_MODE_ALIASES[key]
        try:
            return operator.index(val)
        except TypeError as exc:
            raise TypeError(f"{name}: expected integer or mode alias, got {type(val).__name__} ({val!r})") from exc

    if "k2_warps" in out:
        out["k2_warps"] = _canon_k2(out["k2_warps"], "k2_warps")
    if "k2_mode" in out:
        raw_mode = out.pop("k2_mode")
        mode_val = _canon_k2(raw_mode, "k2_mode")
        if "k2_warps" in out and out["k2_warps"] != mode_val:
            raise ValueError(f"Conflicting k2_warps={out['k2_warps']!r} and k2_mode={raw_mode!r} in same tuning dict")
        out["k2_warps"] = mode_val
    return out


_normalize_tuning_layer = normalize_tuning_layer

# Default routing by atom-count bucket (prefers native MUSA C++ when available; falls back to cand_a_3k).
DEFAULT_ROUTE_TABLE: Dict[str, str] = {
    "S": "cand_musa",  # N <= 640 (G06-S 144, A08-S 256, A01-S 576): 1-Wave32/Atom K2 (72+ CTAs)
    "M": "cand_musa",  # 640 < N <= 4096 (G06-M 864, A01-M 1944, A08-M 2048, G06-L 3456)
    "L": "cand_musa",  # N > 4096 (A01-L 15552, A08-L 16384)
}

# Autotuning parameter sweep space exported for `@s5000-bench`
TUNE_SEARCH_SPACE: Dict[str, List[Dict[str, int]]] = {
    "cand_musa": [
        # :v6 Final (ABI 2622) silicon-proven fused K2 (ro8_b4 / ro8_b4_lmsd0 / c3w_b8) + j20
        {"k1_blk": 128, "k2_warps": 90, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 92, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 94, "k3_blk": 128, "jet_cache": 20},
        # Round-5 (:v5-rc5, ABI 2617) 1-Thread-Per-Atom SIMT Readout + FIT_B8 / FIT_B4_64T + j20 Winners
        {"k1_blk": 128, "k2_warps": 80, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 82, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 84, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 66, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 72, "k3_blk": 128, "jet_cache": 20},
        # Round-4 (:v5-rc4, ABI 2616) 4-Kernel Fused (j23..j26) x DS-in-LMS / M-tier / SMEM-W K2 (66..78)
        {"k1_blk": 128, "k2_warps": 66, "k3_blk": 128, "jet_cache": 25},
        {"k1_blk": 128, "k2_warps": 68, "k3_blk": 128, "jet_cache": 25},
        {"k1_blk": 128, "k2_warps": 66, "k3_blk": 128, "jet_cache": 23},
        {"k1_blk": 128, "k2_warps": 66, "k3_blk": 128, "jet_cache": 24},
        {"k1_blk": 128, "k2_warps": 66, "k3_blk": 128, "jet_cache": 26},
        {"k1_blk": 128, "k2_warps": 70, "k3_blk": 128, "jet_cache": 23},
        {"k1_blk": 128, "k2_warps": 72, "k3_blk": 128, "jet_cache": 23},
        {"k1_blk": 128, "k2_warps": 74, "k3_blk": 128, "jet_cache": 25},
        {"k1_blk": 128, "k2_warps": 76, "k3_blk": 128, "jet_cache": 25},
        {"k1_blk": 128, "k2_warps": 78, "k3_blk": 128, "jet_cache": 25},
        {"k1_blk": 128, "k2_warps": 56, "k3_blk": 128, "jet_cache": 25},
        {"k1_blk": 128, "k2_warps": 50, "k3_blk": 128, "jet_cache": 25},
        # Round-3 (:v5-rc3, ABI 2615) K2_WARP_SOA (52..58) & ASTAT_V2 (60,62) x K1_OPT/K3_OPT/K3_LOCAL (j20/j22/j23)
        {"k1_blk": 128, "k2_warps": 52, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 52, "k3_blk": 128, "jet_cache": 22},
        {"k1_blk": 128, "k2_warps": 52, "k3_blk": 128, "jet_cache": 23},
        {"k1_blk": 128, "k2_warps": 54, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 54, "k3_blk": 128, "jet_cache": 22},
        {"k1_blk": 128, "k2_warps": 54, "k3_blk": 128, "jet_cache": 23},
        {"k1_blk": 128, "k2_warps": 56, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 56, "k3_blk": 128, "jet_cache": 22},
        {"k1_blk": 128, "k2_warps": 56, "k3_blk": 128, "jet_cache": 23},
        {"k1_blk": 128, "k2_warps": 58, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 58, "k3_blk": 128, "jet_cache": 22},
        {"k1_blk": 128, "k2_warps": 58, "k3_blk": 128, "jet_cache": 23},
        {"k1_blk": 128, "k2_warps": 60, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 60, "k3_blk": 128, "jet_cache": 22},
        {"k1_blk": 128, "k2_warps": 60, "k3_blk": 128, "jet_cache": 23},
        {"k1_blk": 128, "k2_warps": 62, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 62, "k3_blk": 128, "jet_cache": 22},
        {"k1_blk": 128, "k2_warps": 62, "k3_blk": 128, "jet_cache": 23},
        {"k1_blk": 128, "k2_warps": 50, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 50, "k3_blk": 128, "jet_cache": 23},
        {"k1_blk": 96,  "k2_warps": 20, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 2,  "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 2,  "k3_blk": 128, "jet_cache": 23},
        {"k1_blk": 128, "k2_warps": 28, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 16, "k3_blk": 128, "jet_cache": 20},
        {"k1_blk": 128, "k2_warps": 16, "k3_blk": 128, "jet_cache": 23},
        # Wave 5 S-tier 2-launch Fused K12_spline_sn6_b192 + K3_spline_1te (j12 / j13 x4, 2 launches/step!)
        {"k1_blk": 192, "k2_warps": 18, "k3_blk": 64,  "jet_cache": 12},
        {"k1_blk": 192, "k2_warps": 18, "k3_blk": 96,  "jet_cache": 12},
        {"k1_blk": 192, "k2_warps": 18, "k3_blk": 128, "jet_cache": 12},
        {"k1_blk": 192, "k2_warps": 18, "k3_blk": 64,  "jet_cache": 13},
        # Wave 5 M-tier 2-launch Fused K12_spline_w2_b64 + K3_spline_1te (j12 / j13 x4, 2 launches/step!)
        {"k1_blk": 96,  "k2_warps": 20, "k3_blk": 64,  "jet_cache": 12},
        {"k1_blk": 96,  "k2_warps": 20, "k3_blk": 96,  "jet_cache": 12},
        {"k1_blk": 96,  "k2_warps": 20, "k3_blk": 64,  "jet_cache": 13},
        # Wave 5/6 Standalone Zero-JET K1_spline_1te + SHFL_SYNC K2 (B4W4 4-CTA/MP, B4W2 8-CTA/MP, B2W4, W2, SN6) + K3_spline
        {"k1_blk": 64,  "k2_warps": 2,  "k3_blk": 64,  "jet_cache": 12},
        {"k1_blk": 96,  "k2_warps": 2,  "k3_blk": 64,  "jet_cache": 12},
        {"k1_blk": 96,  "k2_warps": 24, "k3_blk": 64,  "jet_cache": 12},
        {"k1_blk": 96,  "k2_warps": 28, "k3_blk": 64,  "jet_cache": 12},
        {"k1_blk": 96,  "k2_warps": 28, "k3_blk": 96,  "jet_cache": 12},
        {"k1_blk": 128, "k2_warps": 28, "k3_blk": 64,  "jet_cache": 12},
        {"k1_blk": 96,  "k2_warps": 16, "k3_blk": 64,  "jet_cache": 12},
        {"k1_blk": 128, "k2_warps": 16, "k3_blk": 64,  "jet_cache": 12},
        {"k1_blk": 128, "k2_warps": 16, "k3_blk": 96,  "jet_cache": 12},
        {"k1_blk": 128, "k2_warps": 16, "k3_blk": 128, "jet_cache": 12},
        # Wave 8 (:v5, ABI 2613) Vectorized K2_T4X4 (38/40/42), K2_ASTAT (44/46), Native muBLAS (50) x Half-List K1/K3 (j16..j19)
        {"k1_blk": 128, "k2_warps": 38, "k3_blk": 128, "jet_cache": 16},
        {"k1_blk": 128, "k2_warps": 38, "k3_blk": 128, "jet_cache": 17},
        {"k1_blk": 128, "k2_warps": 38, "k3_blk": 64,  "jet_cache": 17},
        {"k1_blk": 128, "k2_warps": 40, "k3_blk": 128, "jet_cache": 16},
        {"k1_blk": 128, "k2_warps": 40, "k3_blk": 128, "jet_cache": 17},
        {"k1_blk": 128, "k2_warps": 40, "k3_blk": 128, "jet_cache": 19},
        {"k1_blk": 128, "k2_warps": 42, "k3_blk": 128, "jet_cache": 16},
        {"k1_blk": 128, "k2_warps": 42, "k3_blk": 128, "jet_cache": 17},
        {"k1_blk": 128, "k2_warps": 42, "k3_blk": 128, "jet_cache": 18},
        {"k1_blk": 128, "k2_warps": 42, "k3_blk": 128, "jet_cache": 19},
        {"k1_blk": 128, "k2_warps": 44, "k3_blk": 128, "jet_cache": 17},
        {"k1_blk": 128, "k2_warps": 46, "k3_blk": 128, "jet_cache": 17},
        {"k1_blk": 128, "k2_warps": 46, "k3_blk": 128, "jet_cache": 19},
        {"k1_blk": 128, "k2_warps": 50, "k3_blk": 128, "jet_cache": 16},
        {"k1_blk": 128, "k2_warps": 50, "k3_blk": 128, "jet_cache": 17},
        {"k1_blk": 128, "k2_warps": 50, "k3_blk": 128, "jet_cache": 19},
        # Wave 7 (:v4-rc2) Double-Buffered SMEM-Weight K2 (A16W6=34 / A32W6=36) & B4W4/B4W2/W2 x Newton-3rd-Law K3_noGredJ (j14) + Plan-B (j15)
        {"k1_blk": 128, "k2_warps": 34, "k3_blk": 64,  "jet_cache": 14},
        {"k1_blk": 128, "k2_warps": 34, "k3_blk": 128, "jet_cache": 14},
        {"k1_blk": 128, "k2_warps": 36, "k3_blk": 64,  "jet_cache": 14},
        {"k1_blk": 128, "k2_warps": 36, "k3_blk": 128, "jet_cache": 14},
        {"k1_blk": 96,  "k2_warps": 20, "k3_blk": 64,  "jet_cache": 14},
        {"k1_blk": 128, "k2_warps": 2,  "k3_blk": 64,  "jet_cache": 14},
        {"k1_blk": 128, "k2_warps": 28, "k3_blk": 128, "jet_cache": 14},
        {"k1_blk": 128, "k2_warps": 16, "k3_blk": 128, "jet_cache": 14},
        {"k1_blk": 192, "k2_warps": 18, "k3_blk": 64,  "jet_cache": 14},
        {"k1_blk": 128, "k2_warps": 34, "k3_blk": 64,  "jet_cache": 13},
        {"k1_blk": 128, "k2_warps": 36, "k3_blk": 64,  "jet_cache": 13},
        {"k1_blk": 128, "k2_warps": 36, "k3_blk": 128, "jet_cache": 15},
        {"k1_blk": 128, "k2_warps": 34, "k3_blk": 128, "jet_cache": 15},
        # Wave 6 4-atoms/CTA K1_x4 (k1_blk=128,j13) vs K1_sp64/96 (k1_blk=64/96,j13) x K2_w2/SHFL B4W2/B4W4 x K3_x4 (j13)
        {"k1_blk": 128, "k2_warps": 2,  "k3_blk": 64,  "jet_cache": 13},
        {"k1_blk": 64,  "k2_warps": 28, "k3_blk": 64,  "jet_cache": 13},
        {"k1_blk": 96,  "k2_warps": 28, "k3_blk": 64,  "jet_cache": 13},
        {"k1_blk": 128, "k2_warps": 28, "k3_blk": 64,  "jet_cache": 13},
        {"k1_blk": 64,  "k2_warps": 16, "k3_blk": 64,  "jet_cache": 13},
        {"k1_blk": 96,  "k2_warps": 16, "k3_blk": 64,  "jet_cache": 13},
        {"k1_blk": 128, "k2_warps": 16, "k3_blk": 64,  "jet_cache": 13},
        # Wave 4 Exact-MLP A/B references (#346 winners: j6/j7/j8 x k12_sn6/w2/b4w2/b4w4)
        {"k1_blk": 192, "k2_warps": 18, "k3_blk": 64,  "jet_cache": 6},
        {"k1_blk": 128, "k2_warps": 2,  "k3_blk": 64,  "jet_cache": 6},
        {"k1_blk": 128, "k2_warps": 2,  "k3_blk": 64,  "jet_cache": 8},
        {"k1_blk": 128, "k2_warps": 28, "k3_blk": 64,  "jet_cache": 6},
        {"k1_blk": 128, "k2_warps": 16, "k3_blk": 64,  "jet_cache": 7},
        {"k1_blk": 128, "k2_warps": 16, "k3_blk": 64,  "jet_cache": 6},
    ],
    "cand_a_2k": [
        {"bn_fwd": 32, "warps_fwd": 4, "stages_fwd": 1, "bn_bwd": 32, "warps_bwd": 4, "stages_bwd": 1},
        {"bn_fwd": 16, "warps_fwd": 4, "stages_fwd": 1, "bn_bwd": 16, "warps_bwd": 4, "stages_bwd": 1},
        {"bn_fwd": 32, "warps_fwd": 2, "stages_fwd": 1, "bn_bwd": 32, "warps_bwd": 4, "stages_bwd": 1},
        {"bn_fwd": 64, "warps_fwd": 4, "stages_fwd": 1, "bn_bwd": 32, "warps_bwd": 4, "stages_bwd": 1},
    ],
    "cand_a_3k": [
        {"bn_fwd": 32, "warps_fwd": 4, "stages_fwd": 1, "bm_node": 32, "warps_node": 4, "bn_bwd": 32, "warps_bwd": 4, "stages_bwd": 1},
        {"bn_fwd": 32, "warps_fwd": 4, "stages_fwd": 1, "bm_node": 64, "warps_node": 4, "bn_bwd": 32, "warps_bwd": 4, "stages_bwd": 1},
        {"bn_fwd": 16, "warps_fwd": 4, "stages_fwd": 1, "bm_node": 64, "warps_node": 4, "bn_bwd": 16, "warps_bwd": 4, "stages_bwd": 1},
        {"bn_fwd": 64, "warps_fwd": 4, "stages_fwd": 1, "bm_node": 64, "warps_node": 4, "bn_bwd": 32, "warps_bwd": 4, "stages_bwd": 1},
    ],
    "cand_b": [
        # Cached-jet configs (1,920 FMAs/edge total; 0 trig/sigmoid/MLP in K3)
        {"k_split": 2, "scan": 16, "be": 4, "warps_fwd": 1, "bm": 1, "warps_node": 1, "bb": 8, "warps_bwd": 1, "br": 256, "warps_red": 4, "cache_jet": 1},
        {"k_split": 1, "scan": 16, "be": 8, "warps_fwd": 2, "bm": 1, "warps_node": 1, "bb": 8, "warps_bwd": 1, "br": 256, "warps_red": 4, "cache_jet": 1},
        {"k_split": 4, "scan": 16, "be": 4, "warps_fwd": 1, "bm": 1, "warps_node": 1, "bb": 16, "warps_bwd": 2, "br": 256, "warps_red": 4, "cache_jet": 1},
        {"k_split": 1, "scan": 32, "be": 8, "warps_fwd": 2, "bm": 4, "warps_node": 2, "bb": 16, "warps_bwd": 2, "br": 512, "warps_red": 4, "cache_jet": 1},
        {"k_split": 1, "scan": 16, "be": 4, "warps_fwd": 1, "bm": 2, "warps_node": 1, "bb": 16, "warps_bwd": 2, "br": 512, "warps_red": 4, "cache_jet": 1},
        {"k_split": 2, "scan": 32, "be": 8, "warps_fwd": 2, "bm": 1, "warps_node": 1, "bb": 16, "warps_bwd": 2, "br": 512, "warps_red": 4, "cache_jet": 1},
        {"k_split": 1, "scan": 32, "be": 8, "warps_fwd": 2, "bm": 8, "warps_node": 4, "bb": 16, "warps_bwd": 2, "br": 512, "warps_red": 4, "cache_jet": 1},
        {"k_split": 1, "scan": 32, "be": 16, "warps_fwd": 4, "bm": 8, "warps_node": 4, "bb": 32, "warps_bwd": 4, "br": 512, "warps_red": 4, "cache_jet": 1},
        {"k_split": 1, "scan": 32, "be": 8, "warps_fwd": 4, "bm": 4, "warps_node": 2, "bb": 16, "warps_bwd": 4, "br": 512, "warps_red": 4, "cache_jet": 1},
        # Zero-Jet-HBM recompute-jet configs (Astra A01-L/A08-L Priority 1: saves 143-188 MB/step & 256 MiB VRAM!)
        {"k_split": 1, "scan": 32, "be": 8, "warps_fwd": 1, "bm": 8, "warps_node": 4, "bb": 8, "warps_bwd": 1, "br": 512, "warps_red": 4, "cache_jet": 0},
        {"k_split": 1, "scan": 32, "be": 8, "warps_fwd": 2, "bm": 8, "warps_node": 4, "bb": 8, "warps_bwd": 2, "br": 512, "warps_red": 4, "cache_jet": 0},
        {"k_split": 1, "scan": 32, "be": 8, "warps_fwd": 2, "bm": 8, "warps_node": 4, "bb": 16, "warps_bwd": 2, "br": 512, "warps_red": 4, "cache_jet": 0},
        {"k_split": 1, "scan": 32, "be": 16, "warps_fwd": 4, "bm": 8, "warps_node": 4, "bb": 16, "warps_bwd": 4, "br": 512, "warps_red": 4, "cache_jet": 0},
    ],
}


def scale_bucket(n_atoms: int) -> str:
    """Classify system atom count into S / M / L scale buckets."""
    if n_atoms <= 640:
        return "S"
    if n_atoms <= 4096:
        return "M"
    return "L"


def _load_persisted_route_config() -> Tuple[Dict[str, str], Dict[str, Dict[str, Dict[str, int]]]]:
    """Load optional persisted route_config.json if present alongside router.py."""
    cfg_path = Path(__file__).with_name("route_config.json")
    if not cfg_path.is_file():
        return dict(DEFAULT_ROUTE_TABLE), {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        routes = dict(DEFAULT_ROUTE_TABLE)
        for k, v in data.get("routes", {}).items():
            if k in routes and v in VALID_BACKENDS:
                routes[k] = v
        tuning_by_backend = data.get("tuning", {})
        return routes, tuning_by_backend
    except Exception:
        return dict(DEFAULT_ROUTE_TABLE), {}


def _load_env_tuning() -> Optional[Dict[str, Any]]:
    raw = os.environ.get("DPA4C_TUNE_JSON", "").strip()
    if not raw:
        return None
    if raw.startswith("{"):
        return json.loads(raw)
    p = Path(raw)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def resolve_backend_and_tuning(
    n_atoms: int,
    requested_backend: str = "auto",
    tuning: Optional[Dict[str, Any]] = None,
    cand_b_available: bool = True,
    cand_musa_available: bool = False,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Select the concrete backend name and merged tuning dict for `n_atoms`."""
    bucket = scale_bucket(n_atoms)
    routes, persisted_tuning = _load_persisted_route_config()

    req = (requested_backend or "auto").strip().lower()
    if req == "auto":
        env_be = os.environ.get("DPA4C_INFER_BACKEND", "").strip().lower()
        if env_be and env_be != "auto":
            req = env_be

    alias_tune: Dict[str, Any] = {}
    if req == "auto":
        backend = routes[bucket]
    elif req in ("musa", "cand_musa"):
        backend = "cand_musa"
    elif req == "cand_a":
        backend = "cand_a_2k" if bucket == "S" else "cand_a_3k"
    elif req == "cand_a_lean":
        backend = "cand_a_3k"
    elif req == "cand_b_recompute":
        backend = "cand_b"
        alias_tune["cache_jet"] = 0
    elif req in VALID_BACKENDS:
        backend = req
    else:
        raise ValueError(
            f"Unknown backend {requested_backend!r}; expected one of ('auto', 'cand_musa', 'cand_a', 'cand_a_lean', 'cand_b_recompute', {VALID_BACKENDS})"
        )

    if req == "auto" and backend == "cand_musa" and not cand_musa_available:
        backend = "cand_a_3k"
        alias_tune.clear()
    if req == "auto" and backend == "cand_b" and not cand_b_available:
        backend = "cand_a_3k"
        alias_tune.clear()

    merged_tune: Dict[str, Any] = {}
    if backend in persisted_tuning and bucket in persisted_tuning[backend]:
        merged_tune.update(_normalize_tuning_layer(persisted_tuning[backend][bucket]))
    merged_tune.update(_normalize_tuning_layer(alias_tune))
    env_tune = _load_env_tuning()
    if env_tune:
        if any(k in env_tune for k in ("S", "M", "L")):
            selected = env_tune.get(bucket, {})
            if not isinstance(selected, dict):
                raise ValueError(f"Invalid bucket tuning for {bucket!r}: {selected!r}")
            merged_tune.update(_normalize_tuning_layer(selected))
        else:
            merged_tune.update(_normalize_tuning_layer(env_tune))
    if tuning:
        merged_tune.update(_normalize_tuning_layer(tuning))

    return backend, (merged_tune if merged_tune else None)

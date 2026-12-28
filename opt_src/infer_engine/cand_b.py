"""GPT-6.3 Astra heterogeneous Candidate B backend wrapper for `infer_engine`."""

from __future__ import annotations

from .cand_b_src.cand_b_impl import (
    AVAILABLE,
    DEFAULT_TUNING,
    TUNE_SEARCH_SPACE_CAND_B,
    CandBContext,
    compute_efv_inplace,
    compute_force_and_baoab_inplace,
    prepare_context,
)

__all__ = [
    "AVAILABLE",
    "CandBContext",
    "DEFAULT_TUNING",
    "TUNE_SEARCH_SPACE_CAND_B",
    "compute_efv_inplace",
    "compute_force_and_baoab_inplace",
    "prepare_context",
]

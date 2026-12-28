"""DPA4C Nano dual-family fused Triton/MUSA inference engine."""

import sys
from pathlib import Path

if "/opt/dpa-fast/triton" not in sys.path and Path("/opt/dpa-fast/triton").is_dir():
    sys.path.insert(0, "/opt/dpa-fast/triton")

from .api import (
    EV_A3_TO_GPA,
    PACK_SHIFT_BITS,
    PACK_SHIFT_MASK,
    DPA4CEngine,
    EvalContext,
)
from .router import (
    DEFAULT_ROUTE_TABLE,
    TUNE_SEARCH_SPACE,
    VALID_BACKENDS,
    resolve_backend_and_tuning,
    scale_bucket,
)
from .weights import ActiveTypeTables, DPA4CWeights, build_neighbor_list_gpu, build_shift_table

__all__ = [
    "ActiveTypeTables",
    "DEFAULT_ROUTE_TABLE",
    "DPA4CEngine",
    "DPA4CWeights",
    "EV_A3_TO_GPA",
    "EvalContext",
    "PACK_SHIFT_BITS",
    "PACK_SHIFT_MASK",
    "TUNE_SEARCH_SPACE",
    "VALID_BACKENDS",
    "build_neighbor_list_gpu",
    "build_shift_table",
    "resolve_backend_and_tuning",
    "scale_bucket",
]

#!/usr/bin/env bash
# dpa-submission/v1 controlled MD entrypoint (`ready` -> `start` -> `done`, RC5.3)
# Pure-GPU MD engine (Velocity Verlet for Layer 3 `short_nve`; BAOAB + multi-step MUSAGraph
# + 3D Morton spatial reordering for Layer 4 `production`).
#
# Invocation:
#   bash infer/md.sh --controlled-production --model <MODEL_PT> --config <CONFIG_JSON> --output <OUT_DIR>
set -euo pipefail

CONTROLLED=0
MODEL=""
CONFIG=""
OUT_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --controlled-production) CONTROLLED=1; shift ;;
    --model) MODEL="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --output) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$CONTROLLED" -ne 1 || -z "$MODEL" || -z "$CONFIG" || -z "$OUT_DIR" ]]; then
  echo "Usage: md.sh --controlled-production --model <MODEL_PT> --config <CONFIG_JSON> --output <OUT_DIR>" >&2
  exit 2
fi

# Strict inference precision & compliance environment (no TF32, no DOUBLE_CAST)
export DP_BACKEND=pt-expt
export DP_CUDA_INFER=0
export DP_AMP_INFER=0
export DP_TF32_INFER=0
export DPA_MD_BACKEND=native
export DPA4C_INFER_BACKEND=cand_musa
export TRITON_CACHE_FILES=0
export TORCH_ALLOW_TF32_MUBLAS_OVERRIDE=0
export TORCH_USE_MUSA_DOUBLE_CAST=0
export NVIDIA_TF32_OVERRIDE=0
export TRITON_F32_DEFAULT=ieee
export MUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_LOGS="-all"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-6}"

# Full offline Triton-MUSA 3.6.0 toolchain environment (when running inside S5000 container)
if [[ -d "/opt/dpa-fast" ]]; then
  if [[ -d "/opt/dpa-fast/musa/bin" ]]; then
    export PATH="/opt/dpa-fast/musa/bin:${PATH}"
  fi
  if [[ -x "/opt/dpa-fast/triton-cc" ]]; then
    export CC="/opt/dpa-fast/triton-cc"
  fi
  export TRITON_MUSA_VERSION="${TRITON_MUSA_VERSION:-5.2.0}"
  if [[ -d "/opt/dpa-fast/triton-musa-home" ]]; then
    export MUSA_HOME="${MUSA_HOME:-/opt/dpa-fast/triton-musa-home}"
    export TRITON_LIBMUSA_PATH="${TRITON_LIBMUSA_PATH:-/opt/dpa-fast/triton-musa-home/lib}"
  fi
  if [[ -d "/opt/dpa-fast/musa/include" ]]; then
    export TRITON_MUSA_INCLUDE_PATH="${TRITON_MUSA_INCLUDE_PATH:-/opt/dpa-fast/musa/include}"
  fi
  if [[ -x "/opt/dpa-fast/musa/bin/ld.lld" ]]; then
    export TRITON_MUSA_LLD_PATH="${TRITON_MUSA_LLD_PATH:-/opt/dpa-fast/musa/bin/ld.lld}"
  fi
  if [[ -x "/opt/dpa-fast/llc-private-bitcode" ]]; then
    export TRITON_MUSA_LLC_PATH="${TRITON_MUSA_LLC_PATH:-/opt/dpa-fast/llc-private-bitcode}"
  fi
  if [[ -f "/opt/dpa-fast/musa/mtgpu/bitcode/libdevice.31.bc" ]]; then
    export MUSA_LIBDEVICE_PATH="${MUSA_LIBDEVICE_PATH:-/opt/dpa-fast/musa/mtgpu/bitcode/libdevice.31.bc}"
  fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_LOCAL_OPT="$(cd "${SCRIPT_DIR}/.." 2>/dev/null && pwd)/opt_src"
REPO_PARENT_OPT="$(cd "${SCRIPT_DIR}/../.." 2>/dev/null && pwd)/opt_src"

OPT_PYPATH=""
if [[ -n "${DPA_OPT_SRC:-}" && -d "${DPA_OPT_SRC}" ]]; then
  OPT_PYPATH="${DPA_OPT_SRC}:${OPT_PYPATH}"
fi
if [[ -d "/opt/dpa-opt" ]]; then
  OPT_PYPATH="${OPT_PYPATH}/opt/dpa-opt:"
fi
if [[ -d "${REPO_LOCAL_OPT}" ]]; then
  OPT_PYPATH="${OPT_PYPATH}${REPO_LOCAL_OPT}:"
fi
if [[ -d "${REPO_PARENT_OPT}" ]]; then
  OPT_PYPATH="${OPT_PYPATH}${REPO_PARENT_OPT}:"
fi
if [[ -d "/opt/dpa-fast/triton" ]]; then
  OPT_PYPATH="${OPT_PYPATH}/opt/dpa-fast/triton:"
fi

export PYTHONPATH="${OPT_PYPATH}/opt/app-runtime:/opt/deepmd-kit:${PYTHONPATH:-}"
if [[ -d "/opt/lammps-musa/lib" ]]; then
  export LD_LIBRARY_PATH="/opt/lammps-musa/lib:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="/opt/lammps-musa:${PYTHONPATH}"
fi

PYTHON_BIN="${DPA_PYTHON_BIN:-python3}"
mkdir -p "$OUT_DIR"

# Kernel-level fd-1 protocol isolation BEFORE launching Python so no ld.so/MUSA/C++ startup noise leaks
exec 3>&1
exec 1>&2
export DPA_MD_PROTO_FD=3

exec "$PYTHON_BIN" -u -m gpu_md.runner "$MODEL" "$CONFIG" "$OUT_DIR"

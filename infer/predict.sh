#!/usr/bin/env bash
# dpa-submission/v1 single-point inference streaming entrypoint (`dpa4-predict-stream/1.0`, RC5.3)
# Uses native MUSA DPA4C Nano inference with strict FP32/FP64 compliance.
# Invocation:
#   bash infer/predict.sh --serve --model <MODEL_PT>
set -euo pipefail

SERVE=0
MODEL=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --serve) SERVE=1; shift ;;
    --model) MODEL="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$SERVE" -ne 1 || -z "$MODEL" ]]; then
  echo "Usage: predict.sh --serve --model <MODEL_PT>" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PARENT_ROOT="$(cd "$REPO_ROOT/.." && pwd)"

export DP_BACKEND=pt-expt
export DP_CUDA_INFER=0
export DP_AMP_INFER=0
export DP_TF32_INFER=0
export DPA_MD_BACKEND=native
export DPA4C_INFER_BACKEND=cand_musa
export TRITON_CACHE_FILES=0
export TRITON_F32_DEFAULT=ieee
export TORCH_ALLOW_TF32_MUBLAS_OVERRIDE=0
export TORCH_USE_MUSA_DOUBLE_CAST=0
export NVIDIA_TF32_OVERRIDE=0
export MUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_LOGS="${TORCH_LOGS:--all}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-6}"

# Complete 10-var Triton 3.6.0 + MUSA 5.2.0 offline toolchain defaults (KB 02 §1.1)
if [[ -d "/opt/dpa-fast" ]]; then
  if [[ -d "/opt/dpa-fast/musa/bin" ]]; then
    export PATH="/opt/dpa-fast/musa/bin:${PATH}"
  fi
  if [[ -x "/opt/dpa-fast/triton-cc" ]]; then
    export CC="${CC:-/opt/dpa-fast/triton-cc}"
  fi
  export TRITON_MUSA_VERSION="${TRITON_MUSA_VERSION:-5.2.0}"
  if [[ -d "/opt/dpa-fast/triton-musa-home" ]]; then
    export MUSA_HOME="${MUSA_HOME:-/opt/dpa-fast/triton-musa-home}"
  fi
  if [[ -d "/opt/dpa-fast/triton-musa-home/lib" ]]; then
    export TRITON_LIBMUSA_PATH="${TRITON_LIBMUSA_PATH:-/opt/dpa-fast/triton-musa-home/lib}"
  fi
  if [[ -d "/opt/dpa-fast/musa/include" ]]; then
    export TRITON_MUSA_INCLUDE_PATH="${TRITON_MUSA_INCLUDE_PATH:-/opt/dpa-fast/musa/include}"
  fi
  if [[ -x "/opt/dpa-fast/llc-private-bitcode" ]]; then
    export TRITON_MUSA_LLC_PATH="${TRITON_MUSA_LLC_PATH:-/opt/dpa-fast/llc-private-bitcode}"
  fi
  if [[ -x "/opt/dpa-fast/musa/bin/ld.lld" ]]; then
    export TRITON_MUSA_LLD_PATH="${TRITON_MUSA_LLD_PATH:-/opt/dpa-fast/musa/bin/ld.lld}"
  fi
  if [[ -f "/opt/dpa-fast/musa/mtgpu/bitcode/libdevice.31.bc" ]]; then
    export MUSA_LIBDEVICE_PATH="${MUSA_LIBDEVICE_PATH:-/opt/dpa-fast/musa/mtgpu/bitcode/libdevice.31.bc}"
  fi
fi

EXTRA_PYPATH=""
for cand_dir in \
  "${DPA_OPT_SRC:-}" \
  "/opt/dpa-opt" \
  "/opt/dpa-submission/opt_src" \
  "$PARENT_ROOT/opt_src" \
  "$REPO_ROOT/opt_src" \
  "/opt/dpa-fast/triton" \
  "/opt/app-runtime" \
  "/opt/deepmd-kit"
do
  if [[ -n "$cand_dir" && -d "$cand_dir" ]]; then
    EXTRA_PYPATH="${EXTRA_PYPATH:+${EXTRA_PYPATH}:}${cand_dir}"
  fi
done
export PYTHONPATH="${EXTRA_PYPATH}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -d "/opt/lammps-musa/lib" ]]; then
  export LD_LIBRARY_PATH="/opt/lammps-musa/lib:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="/opt/lammps-musa:${PYTHONPATH}"
fi

PYTHON_BIN="${DPA_PYTHON_BIN:-python3}"

# Isolate protocol stdout (fd 1 -> fd 3) BEFORE launching Python so startup noise cannot pollute stdout
exec 3>&1
exec 1>&2
export DPA_PROTO_FD=3

TMP_PY="$(mktemp /tmp/dpa_predict_XXXXXX)"
trap 'rm -f "$TMP_PY"' EXIT
cat > "$TMP_PY" <<'PYEOF'
import hashlib, json, os, sys, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*TemplateConfigHeuristics.*")

# Immediately unlink temp runner script to prevent /tmp leaks even under exec/SIGKILL
try:
    os.unlink(__file__)
except OSError:
    pass

_PROTO_FD = int(os.environ.get("DPA_PROTO_FD", "1"))
if _PROTO_FD == 1:
    _PROTO_FD = os.dup(1)
    os.dup2(2, 1)
_PROTO_OUT = os.fdopen(_PROTO_FD, "w", encoding="utf-8", buffering=1)


def _emit_proto(obj):
    _PROTO_OUT.write(json.dumps(obj, allow_nan=False) + "\n")
    _PROTO_OUT.flush()


import numpy as np
import torch
from ase.io import read as ase_read

device = "cpu"
device_name = "cpu"
mudnn_allow_tf32 = False
_has_torch_musa = False
try:
    import torch_musa
    from torch_musa.core import mudnn
    _has_torch_musa = True
except ImportError:
    _has_torch_musa = False

if _has_torch_musa:
    mudnn.allow_tf32 = False
    mudnn_allow_tf32 = bool(mudnn.allow_tf32)
    matmul_allow_tf32 = False
    if hasattr(torch_musa.core, "musa") and hasattr(torch_musa.core.musa, "matmul"):
        torch_musa.core.musa.matmul.allow_tf32 = False
        matmul_allow_tf32 = bool(torch_musa.core.musa.matmul.allow_tf32)
    if hasattr(torch.backends, "mudnn"):
        torch.backends.mudnn.allow_tf32 = False
    if torch.musa.is_available():
        device = "musa"
        device_name = torch.musa.get_device_name(0)
        if (mudnn_allow_tf32 is not False) or (matmul_allow_tf32 is not False):
            sys.stderr.write(
                f"ERROR: failed to disable MUSA TF32 (mudnn={mudnn_allow_tf32!r}, matmul={matmul_allow_tf32!r})\n"
            )
            sys.exit(3)
elif torch.cuda.is_available():
    device = "cuda"
    device_name = torch.cuda.get_device_name(0)

if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
    torch.backends.cuda.matmul.allow_tf32 = False
if hasattr(torch.backends, "cudnn"):
    torch.backends.cudnn.allow_tf32 = False


def sync_dev():
    if device == "musa":
        torch.musa.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


model_path = Path(sys.argv[1])
if not model_path.is_file():
    sys.stderr.write(f"ERROR: model not found: {model_path}\n")
    sys.exit(2)

model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

fast_engine = None
dp = None
tmap = None
no_jit_musa = (device == "musa")
if no_jit_musa or (device == "cuda" and os.environ.get("DPA4C_DISABLE_FAST_PREDICT", "0") != "1"):
    try:
        from infer_engine.api import DPA4CEngine
        fast_engine = DPA4CEngine(
            str(model_path),
            device=f"{device}:0",
            backend="cand_musa" if no_jit_musa else "auto",
        )
        tmap = fast_engine.type_map
        sys.stderr.write(f"[predict] loaded native DPA4CEngine on {device}:0\n")
    except Exception as exc:
        if no_jit_musa:
            sys.stderr.write(
                f"ERROR: [predict] native cand_musa DPA4CEngine failed on MUSA "
                f"({type(exc).__name__}: {exc}); refusing fallback\n"
            )
            sys.exit(1)
        sys.stderr.write(f"[predict] fast engine unavailable ({type(exc).__name__}: {exc}), falling back to DeepPot\n")
        fast_engine = None

if fast_engine is None:
    if no_jit_musa:
        sys.stderr.write("ERROR: [predict] native cand_musa DPA4CEngine required on MUSA\n")
        sys.exit(1)
    from deepmd.infer import DeepPot
    dp = DeepPot(str(model_path), neighbor_graph_method="ase", device=device)
    tmap = dp.get_type_map()

_emit_proto({
    "protocol": "dpa4-predict-stream/1.0",
    "event": "ready",
    "model_sha256": model_sha,
    "device": device_name,
    "backend_device": device,
    "mudnn_allow_tf32": mudnn_allow_tf32,
    "musa_double_cast": os.environ.get("TORCH_USE_MUSA_DOUBLE_CAST"),
})

EV_A3_TO_GPA = 160.2176634

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req_id = ""
    t0 = time.perf_counter()
    try:
        req = json.loads(line)
        if not isinstance(req, dict):
            raise ValueError("request must be a JSON object")
        if req.get("cmd") == "quit":
            _emit_proto({"event": "bye", "ok": True})
            break
        req_id = req.get("id", "")
        if "extxyz" in req:
            atoms = ase_read(str(req["extxyz"]))
            coords = atoms.get_positions().astype(np.float64)
            cell = atoms.get_cell().array.astype(np.float64)
            symbols = atoms.get_chemical_symbols()
        else:
            coords = np.asarray(req["coords"], dtype=np.float64)
            cell = np.asarray(req["cell"], dtype=np.float64).reshape(3, 3)
            symbols = list(req["symbols"])
        n_atoms = int(coords.shape[0])

        if fast_engine is not None:
            e_scalar, f_arr, v_arr, stress_gpa = fast_engine.eval_single_frame(
                coords=coords,
                cell=cell,
                symbols=symbols,
                skin=0.05,
            )
            sync_dev()
        else:
            atype = np.array([tmap.index(s) for s in symbols], dtype=np.int64)
            e, f, v = dp.eval(coords.reshape(1, -1), cell.reshape(1, 9), atype)
            sync_dev()
            e_scalar = float(np.asarray(e).reshape(-1)[0])
            f_arr = np.asarray(f, dtype=np.float64).reshape(n_atoms, 3)
            vol = abs(float(np.linalg.det(cell)))
            v_arr = np.asarray(v, dtype=np.float64).reshape(3, 3)
            stress_gpa = (v_arr / vol * EV_A3_TO_GPA) if vol > 1e-12 else np.zeros((3, 3), dtype=np.float64)

        if not (
            np.isfinite(e_scalar)
            and np.all(np.isfinite(f_arr))
            and np.all(np.isfinite(v_arr))
            and np.all(np.isfinite(stress_gpa))
        ):
            raise ValueError("Non-finite prediction output (NaN/Inf) detected")

        out_npz = Path(req["output_npz"])
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        tmp_npz = out_npz.with_suffix(".tmp.npz")
        with open(tmp_npz, "wb") as _fh:
            np.savez(
                _fh,
                energy_eV=np.array(e_scalar, dtype=np.float64),
                forces_eV_per_angstrom=f_arr,
                virial_eV=v_arr,
                stress_GPa=stress_gpa,
            )
            _fh.flush()
            os.fsync(_fh.fileno())
        os.replace(tmp_npz, out_npz)
        _emit_proto({
            "protocol": "dpa4-predict-stream/1.0",
            "id": req_id,
            "ok": True,
            "atoms": n_atoms,
            "energy_eV": e_scalar,
            "output_npz": str(out_npz),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        })
    except Exception as exc:
        safe_id = req_id if isinstance(req_id, (str, int, bool, type(None))) else str(req_id)
        _emit_proto({
            "protocol": "dpa4-predict-stream/1.0",
            "id": safe_id,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        })

_PROTO_OUT.flush()
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
PYEOF
exec "$PYTHON_BIN" -u "$TMP_PY" "$MODEL"

#!/usr/bin/env bash
# dpa-submission/v1 optimized training entrypoint (ga-20261211-r3)
# Invocation:
#   bash train/run_train.sh --task <A01|A08|G06> --recipe <RECIPE_JSON> --data <DATA_DIR> --output <OUT_DIR>
# Optional: --pretrained-model <MODEL_PT> (defaults to $DPA_PRETRAINED_MODEL or <DATA_DIR>/pretrained-dev.pt)
set -euo pipefail
export PYTHONUNBUFFERED=1
export DPA_TRAIN_SINGLE_SYNC_DISPLAY="${DPA_TRAIN_SINGLE_SYNC_DISPLAY:-1}"

TASK=""
RECIPE=""
DATA_DIR=""
OUT_DIR=""
PRETRAINED_MODEL="${DPA_PRETRAINED_MODEL:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --task) TASK="$2"; shift 2 ;;
    --recipe) RECIPE="$2"; shift 2 ;;
    --data) DATA_DIR="$2"; shift 2 ;;
    --output) OUT_DIR="$2"; shift 2 ;;
    --pretrained-model) PRETRAINED_MODEL="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$TASK" || -z "$RECIPE" || -z "$DATA_DIR" || -z "$OUT_DIR" ]]; then
  echo "Usage: run_train.sh --task <A01|A08|G06> --recipe <RECIPE_JSON> --data <DATA_DIR> --output <OUT_DIR>" >&2
  exit 2
fi

if [[ -z "$PRETRAINED_MODEL" ]]; then
  for cand in "$DATA_DIR/pretrained-dev.pt" "$DATA_DIR/models/pretrained-dev.pt" "$(dirname "$DATA_DIR")/pretrained-dev.pt" "/dev/shm/dpa-data/models/pretrained-dev.pt"; do
    if [[ -f "$cand" ]]; then
      PRETRAINED_MODEL="$cand"
      break
    fi
  done
fi

if [[ -z "$PRETRAINED_MODEL" || ! -f "$PRETRAINED_MODEL" ]]; then
  echo "ERROR: pretrained model not found (set DPA_PRETRAINED_MODEL or place pretrained-dev.pt in --data)" >&2
  exit 2
fi

# Strip platform-injected unrelated runtime vars rejected by musa_dp.py
for v in $(env | awk -F= '/^(SGLANG_|VLLM_|DEEP_EP_)/{print $1}'); do
  unset "$v" || true
done

# Unconditionally lock TF32 off (DPA4C narrow channels regress 55-81% with TF32), IEEE F32, and DOUBLE_CAST=0
export TORCH_ALLOW_TF32_MUBLAS_OVERRIDE=0
export TORCH_USE_MUSA_DOUBLE_CAST=0
export TRITON_F32_DEFAULT=ieee
export MUBLAS_WORKSPACE_CONFIG="${MUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export DP_BACKEND=pt-expt
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-6}"
if [[ -x "/opt/dpa-fast/triton-cc" ]]; then
  export CC="${CC:-/opt/dpa-fast/triton-cc}"
fi
# Complete Triton 3.6.0 offline MUSA 5.2.0 compiler env (never prepends zero-router before /opt/dpa-training/bin!)
if [[ -d "/opt/dpa-fast/musa" ]]; then
  export PATH="/opt/dpa-fast/musa/bin:${PATH}"
  export TRITON_MUSA_VERSION="${TRITON_MUSA_VERSION:-5.2.0}"
  export MUSA_HOME="${MUSA_HOME:-/opt/dpa-fast/triton-musa-home}"
  export TRITON_LIBMUSA_PATH="${TRITON_LIBMUSA_PATH:-/opt/dpa-fast/triton-musa-home/lib}"
  export TRITON_MUSA_INCLUDE_PATH="${TRITON_MUSA_INCLUDE_PATH:-/opt/dpa-fast/musa/include}"
  export TRITON_MUSA_LLD_PATH="${TRITON_MUSA_LLD_PATH:-/opt/dpa-fast/musa/bin/ld.lld}"
  export TRITON_MUSA_LLC_PATH="${TRITON_MUSA_LLC_PATH:-/opt/dpa-fast/llc-private-bitcode}"
  export MUSA_LIBDEVICE_PATH="${MUSA_LIBDEVICE_PATH:-/opt/dpa-fast/musa/mtgpu/bitcode/libdevice.31.bc}"
fi

# Prefer explicit devpod override (DPA_OPT_DIR / DPA_OPT_SRC) before image-baked /opt/dpa-opt
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
REPO_PARENT="$(dirname "$REPO_ROOT")"
TRAIN_OPT_ROOT=""
for cand in "${DPA_OPT_DIR:-}" "${DPA_OPT_SRC:-}" "/opt/dpa-opt" "${REPO_ROOT}/opt_src" "${REPO_PARENT}/opt_src" "/workspace/opt_src"; do
  if [[ -n "$cand" && -d "$cand/train_engine" ]]; then
    TRAIN_OPT_ROOT="$cand"
    break
  fi
done

mkdir -p "$OUT_DIR"

# Canonicalize all path arguments to absolute paths BEFORE `cd "$OUT_DIR"`
_abspath() {
  python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).resolve())' "$1"
}
OUT_DIR="$(_abspath "$OUT_DIR")"
RECIPE="$(_abspath "$RECIPE")"
DATA_DIR="$(_abspath "$DATA_DIR")"
PRETRAINED_MODEL="$(_abspath "$PRETRAINED_MODEL")"

# Install TERM/INT forwarding before ANY child process (setup, training, or freeze)
# so PID-only and process-group signals cleanly terminate and reap the active child.
CHILD_PID=""
TERM_RECEIVED=0
_handle_term() {
  if (( TERM_RECEIVED != 0 )); then
    return 0
  fi
  TERM_RECEIVED=1
  if [[ -z "$CHILD_PID" ]]; then
    CHILD_PID="${!:-}"
  fi
  if [[ -n "$CHILD_PID" ]]; then
    if kill -0 "$CHILD_PID" 2>/dev/null; then
      kill -TERM "$CHILD_PID" 2>/dev/null || true
    fi
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  exit 143
}
trap '_handle_term' TERM INT

# The input paths and output directory are canonical, even for missing leaves.
RUNTIME_INPUT="$OUT_DIR/_runtime_input.json"
OUTPUTS=("$RUNTIME_INPUT" "$OUT_DIR/model.ckpt.pt" "$OUT_DIR/frozen.pt2" "$OUT_DIR/frozen.pth" "$OUT_DIR/train.log")
for _out_art in "${OUTPUTS[@]}"; do
  if [[ -L "$_out_art" ]]; then
    echo "ERROR: refusing output symlink $_out_art" >&2
    exit 1
  fi
  for _input in "$PRETRAINED_MODEL" "$RECIPE"; do
    if [[ "$_input" == "$_out_art" || "$_input" -ef "$_out_art" ]]; then
      echo "ERROR: refusing to overwrite input $_input colliding with output path $_out_art" >&2
      exit 1
    fi
  done
done

# Ensure writable cache/tmp directories before setup, training and freeze so strict black-box
# environments (chmod 0555 $HOME, unset/empty/unwritable TRITON_CACHE_DIR or TMPDIR)
# never fail during musa_runtime/triton/inductor initialization, while preserving any
# caller-supplied writable TRITON_CACHE_DIR (e.g. 0-Triton audit harnesses).
_AUTO_CACHE_DIRS=()
_cleanup_auto_caches() {
  local d
  for d in "${_AUTO_CACHE_DIRS[@]:-}"; do
    [[ -n "$d" ]] && rm -rf "$d" 2>/dev/null || true
  done
}
trap '_cleanup_auto_caches' EXIT
_ensure_writable_dir() {
  local current="$1" tag="$2" chosen=""
  if [[ -n "$current" ]] && mkdir -p -- "$current" 2>/dev/null && [[ -w "$current" && -x "$current" ]]; then
    _ENSURED_DIR="$current"
    if [[ "$current" != /* ]]; then
      _ENSURED_DIR="$(CDPATH= cd -- "$current" && pwd -P)"
    fi
    return 0
  fi
  chosen="$(mktemp -d "${TMPDIR:-/tmp}/dpa_${tag}.XXXXXX" 2>/dev/null \
    || mktemp -d "/tmp/dpa_${tag}.XXXXXX" 2>/dev/null \
    || mktemp -d "$OUT_DIR/.dpa_${tag}.XXXXXX")"
  _AUTO_CACHE_DIRS+=("$chosen")
  _ENSURED_DIR="$chosen"
}
_ensure_writable_dir "${TMPDIR:-/tmp}" "tmp"; export TMPDIR="$_ENSURED_DIR"
# torch may materialize a driver shim at import. Give setup its own writable cache.
_ensure_writable_dir "" "triton_setup"
SETUP_TRITON_DIR="$_ENSURED_DIR"
_ensure_writable_dir "${TORCHINDUCTOR_CACHE_DIR:-}" "inductor"; export TORCHINDUCTOR_CACHE_DIR="$_ENSURED_DIR"
_ensure_writable_dir "${XDG_CACHE_HOME:-${HOME:-}/.cache}" "xdg"; export XDG_CACHE_HOME="$_ENSURED_DIR"

# Materialize runtime DeepMD _runtime_input.json (read-only on --recipe; strictly guards against samefile overwrite):
#  1) Strip non-DeepMD top-level metadata keys (schema_version, task, notes)
#  2) Extract full 118-element dpa4c model_params from pretrained-dev.pt
#  3) Bind training_data.systems and validation_data.systems from DATA_DIR and lock canonical save_ckpt
TRITON_CACHE_DIR="$SETUP_TRITON_DIR" python3 - "$RECIPE" "$PRETRAINED_MODEL" "$DATA_DIR" "${OUTPUTS[@]}" <<'PY' &
import json, os, sys, tempfile
from pathlib import Path

if os.environ.get("DPA_TRAIN_FORENSIC_TRACE") == "1":
    import resource, time
    print(f"[FORENSIC] phase=1 t={time.monotonic():.3f} rss_mb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f}"
          f" pid={os.getpid()} event=setup triton_cache={os.environ['TRITON_CACHE_DIR']}", file=sys.stderr, flush=True)

recipe_p, pt_p, data_p = (Path(arg).resolve() for arg in sys.argv[1:4])
outputs = [Path(arg) for arg in sys.argv[4:]]
out_p = outputs[0]  # Keep the final component unresolved for os.replace.
out_dir = out_p.parent.resolve()

def aliases(path, others):
    return any(path == p or (path.exists() and p.exists() and path.samefile(p)) for p in others)

for path in outputs:
    if path.is_symlink() or path.resolve() != out_dir / path.name:
        raise ValueError(f"Refusing output symlink {path}")
    if aliases(path, (recipe_p, pt_p)):
        raise ValueError(f"Refusing to overwrite input at {path}")

cfg = json.loads(recipe_p.read_text(encoding="utf-8"))
disp_file = Path(str(cfg.get("training", {}).get("disp_file", "lcurve.out")))
lcurve = (out_dir / disp_file).resolve()
if (disp_file.is_absolute() or out_dir not in lcurve.parents
        or aliases(lcurve, (recipe_p, pt_p, *outputs))):
    raise ValueError(f"Unsafe training.disp_file {disp_file}")

for meta_k in ("schema_version", "task", "notes", "description"):
    cfg.pop(meta_k, None)

import torch
ckpt = torch.load(str(pt_p), map_location="cpu", weights_only=False)
extra = ckpt.get("model", {}).get("_extra_state", {}) if isinstance(ckpt, dict) else {}
if not extra and isinstance(ckpt, dict):
    extra = ckpt.get("_extra_state", {})
model_params = extra.get("model_params")
if isinstance(model_params, str):
    model_params = json.loads(model_params)
if not model_params:
    raise RuntimeError(f"Could not extract model_params from {pt_p}")
elements = model_params["type_map"]
if (len(elements) != 118 or len(set(elements)) != 118
        or model_params["descriptor"]["type"] != "dpa4c"
        or float(model_params["descriptor"]["rcut"]) != 6.0):
    raise ValueError("Expected the complete 118-element dpa4c pretrained model")
cfg["model"] = model_params

# Locate DeepMD systems under data_p/{train,validation} or data_p/data/{train,validation}
def find_systems(sub: str):
    for base in (data_p / sub, data_p / "data" / sub):
        if base.is_dir():
            sys_dirs = sorted(str(p.resolve()) for p in base.iterdir() if p.is_dir() and (p / "type.raw").is_file())
            if sys_dirs:
                return sys_dirs
    raise RuntimeError(f"No DeepMD system directories found for {sub} under {data_p}")

cfg.setdefault("training", {})
if cfg["training"].get("save_ckpt", "model.ckpt") != "model.ckpt":
    raise ValueError("The training recipe must specify the contract checkpoint prefix")
cfg["training"].setdefault("training_data", {})["systems"] = find_systems("train")
cfg["training"].setdefault("validation_data", {})["systems"] = find_systems("validation")
tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out_dir, delete=False)
try:
    with tmp:
        json.dump(cfg, tmp, indent=2)
    os.replace(tmp.name, out_p)
except BaseException:
    Path(tmp.name).unlink(missing_ok=True)
    raise
PY
CHILD_PID=$!
SETUP_RC=0
wait "$CHILD_PID" || SETUP_RC=$?
CHILD_PID=""
if (( TERM_RECEIVED != 0 )); then
  exit 143
fi
if (( SETUP_RC != 0 )); then
  exit "$SETUP_RC"
fi

# Preserve caller-relative audit paths before changing the working directory.
_ensure_writable_dir "${TRITON_CACHE_DIR:-}" "triton_train"; export TRITON_CACHE_DIR="$_ENSURED_DIR"

# Clean up stale exports only after all input and display paths have passed validation.
rm -f "$OUT_DIR/model.ckpt.pt" "$OUT_DIR/frozen.pt2" "$OUT_DIR/frozen.pth"
cd "$OUT_DIR"
# Ensure MUSA training runtime paths are always visible with /opt/dpa-training/bin FIRST.
# Do NOT prepend /opt/dpa-fast/zero-router before /opt/dpa-training/bin; otherwise
# `import musa_runtime` bypasses /opt/dpa-fast/fast_bootstrap.py and compile2_hook.
BASE_PYPATH="/opt/dpa-training/bin:/opt/dpa-training/norm_fma:/opt/dpa-training/fp64_binary:/opt/dpa-training/indexadd:/opt/dpa-training/ordered_mm:/opt/dpa-training/deps:/opt/dpa/runtime:/opt/dpa/extensions:/opt/dpa/bin:/opt/app-runtime:/opt/deepmd-kit"
if [[ -n "$TRAIN_OPT_ROOT" ]]; then
  export PYTHONPATH="${BASE_PYPATH}:${TRAIN_OPT_ROOT}:${PYTHONPATH:-}"
else
  export PYTHONPATH="${BASE_PYPATH}:${PYTHONPATH:-}"
fi

# Training phase (contract.md §4.1 allows skipping install_training_policy() while retaining
# musa_runtime.install(require_device=True) and native_seed.seed_from_input).
TRITON_CACHE_DIR="$SETUP_TRITON_DIR" python3 -u - "$RUNTIME_INPUT" "$PRETRAINED_MODEL" "$OUT_DIR" "$OUT_DIR/train.log" "$TRITON_CACHE_DIR" <<'DPPY' &
import os, sys, torch, torch_musa

# Keep imports and the driver shim built by install() in the setup cache.
train_triton_dir = sys.argv.pop()

runtime_input, pretrained_model, out_dir, log_path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
engine_env = os.environ.get("DPA_TRAIN_ENGINE", "auto").strip().lower()

_single_sync_display = os.environ.get("DPA_TRAIN_SINGLE_SYNC_DISPLAY", "1") == "1"
_log_fh = open(log_path, "w", encoding="utf-8", buffering=-1 if _single_sync_display else 1,
               opener=lambda path, flags: os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), 0o666))


class _TeeStream:
    def __init__(self, orig, fh):
        self._orig = orig
        self._fh = fh
        self.encoding = getattr(orig, "encoding", "utf-8")
        self.errors = getattr(orig, "errors", "replace")

    def write(self, data):
        self._orig.write(data)
        if not _single_sync_display:
            self._orig.flush()
        self._fh.write(data)
        if not _single_sync_display:
            self._fh.flush()
        return len(data)

    def flush(self):
        self._orig.flush()
        self._fh.flush()

    def isatty(self):
        return False

    def fileno(self):
        return self._orig.fileno()


sys.stdout = _TeeStream(sys.stdout, _log_fh)
sys.stderr = _TeeStream(sys.stderr, _log_fh)

from musa_runtime import install, install_training_policy
install(require_device=True)
# Audit the entire training phase, including model setup and graph capture.
os.environ["TRITON_CACHE_DIR"] = train_triton_dir

if not (hasattr(torch, "musa") and torch.musa.is_available()):
    raise RuntimeError("MTT S5000 MUSA device is required for training (fail-closed)")

from torch_musa.core import musa as musa_backend, mudnn
musa_backend.matmul.allow_tf32 = False
mudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
if musa_backend.matmul.allow_tf32 or mudnn.allow_tf32:
    raise RuntimeError("Training requires IEEE FP32 matmul and convolution")

try:
    from native_seed import seed_from_input
    seed_from_input(runtime_input)
except Exception as e:
    print(f"[run_train] native_seed note: {e}", file=sys.stderr, flush=True)

if engine_env == "baseline":
    install_training_policy()

use_fast = engine_env != "baseline"
backend_raw = (os.environ.get("DPA_TRAIN_BACKEND") or "").strip().lower()
verify_grads_flag = os.environ.get("DPA_TRAIN_VERIFY_GRADS", "0").strip().lower() in ("1", "true", "yes", "on")
if (not use_fast) and verify_grads_flag:
    raise RuntimeError("DPA_TRAIN_VERIFY_GRADS=1 is incompatible with DPA_TRAIN_ENGINE=baseline")
if use_fast:
    try:
        from train_engine.trainer import training_options
    except Exception as exc:
        if engine_env in ("phase_a", "phase_b", "v5", "v6", "v7") or backend_raw in ("native", "triton") or verify_grads_flag:
            raise
        print(f"[run_train] train_engine import unavailable ({exc}); falling back to dp --pt-expt", file=sys.stderr, flush=True)
        use_fast = False

from contextlib import nullcontext
from deepmd.main import main

request = None
backend_scope = nullcontext()
if use_fast:
    from deepmd.pt_expt.train.training import use_step_backend
    from train_engine.pt_expt_native import NativeRequest
    argv = [
        "--input", runtime_input,
        "--pretrained", pretrained_model,
        "--output-dir", out_dir,
        "--engine", engine_env,
    ]
    if backend_raw:
        argv.extend(["--backend", backend_raw])
    no_graph_raw = os.environ.get("DPA_TRAIN_NO_GRAPH", "").strip().lower()
    if no_graph_raw in ("1", "true", "yes", "on"):
        argv.append("--no-graph")
    elif no_graph_raw in ("0", "false", "no", "off"):
        argv.append("--graph")
    if verify_grads_flag:
        argv.append("--verify-grads")
    if os.environ.get("DPA_TRAIN_FUSED_PASS", "0").strip().lower() in ("1", "true", "yes"):
        argv.append("--fused-pass")
    ms_env = os.environ.get("DPA_TRAIN_MULTI_STEP", "").strip().lower()
    if ms_env and ms_env not in ("auto", "0"):
        argv.extend(["--multi-step", ms_env])
    if os.environ.get("DPA_TRAIN_LEAN_FITTING", "1").strip().lower() in ("0", "false", "no"):
        argv.append("--no-lean-fitting")
    bf16_req = os.environ.get("DPA_TRAIN_BF16_FIT", "0").strip().lower() in ("1", "true", "yes", "on")
    if engine_env == "v7":
        if bf16_req:
            raise RuntimeError("DPA_TRAIN_ENGINE=v7 requires strict FP32 fitting (DPA_TRAIN_BF16_FIT=1 forbidden)")
        from train_engine import v7_train as _v7_train
        _v7_abi = getattr(_v7_train, "ABI", getattr(_v7_train, "V7_ABI_VERSION", "unknown"))
        if not _v7_train.is_v7_native_available(torch.device("musa:0")):
            raise RuntimeError(f"DPA_TRAIN_ENGINE=v7 requested but native ABI {_v7_abi} v7 artifacts are unavailable")
    elif bf16_req:
        argv.append("--bf16-fit")
    options = training_options(argv)
    request = NativeRequest(options.pop("input_json"), options.pop("pretrained_path"),
                            options.pop("output_dir"), options)
    backend_scope = use_step_backend(request)

# The official entrypoint parses training and finetuning on every route.
sys.argv = ["dp", "--pt-expt", "train", runtime_input, "--finetune", pretrained_model, "--skip-neighbor-stat"]
with backend_scope:
    try:
        rc = main(sys.argv[1:])
    except SystemExit as ex:
        if ex.code not in (None, 0):
            raise
        rc = ex.code
    if rc not in (None, 0):
        raise SystemExit(rc)
    if request is not None:
        request.require_completion()
sys.stdout.flush()
sys.stderr.flush()
_log_fh.flush()
try:
    os.fsync(_log_fh.fileno())
except OSError:
    pass
_log_fh.close()
os._exit(0)
DPPY
CHILD_PID=$!
TRAIN_RC=0
wait "$CHILD_PID" || TRAIN_RC=$?
CHILD_PID=""
if (( TERM_RECEIVED != 0 )); then
  exit 143
fi
if (( TRAIN_RC != 0 )); then
  exit "$TRAIN_RC"
fi

# Export frozen model (dp --pt-expt freeze -o frozen.pth writes frozen.pt2).
# Fail-closed: require exact model.ckpt.pt and do NOT swallow freeze errors with `|| true`.
CKPT_FILE="$OUT_DIR/model.ckpt.pt"
if [[ ! -s "$CKPT_FILE" ]]; then
  echo "ERROR: training finished without producing non-empty $OUT_DIR/model.ckpt.pt" >&2
  exit 1
fi

_ensure_writable_dir "${DPA_FREEZE_TRITON_CACHE_DIR:-}" "triton_freeze"
FREEZE_TRITON_DIR="$_ENSURED_DIR"
TRITON_CACHE_DIR="$FREEZE_TRITON_DIR" python3 -u - "$CKPT_FILE" "$OUT_DIR/frozen.pth" <<'FZPY' &
import os, sys
if os.environ.get("DPA_TRAIN_FORENSIC_TRACE") == "1":
    import resource, time
    print(f"[FORENSIC] phase=9 t={time.monotonic():.3f} rss_mb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f}"
          f" pid={os.getpid()} event=freeze triton_cache={os.environ['TRITON_CACHE_DIR']}", file=sys.stderr, flush=True)
import torch, torch_musa
from musa_runtime import install
install(require_device=True)
from deepmd.main import main
sys.argv = ["dp", "--pt-expt", "freeze", "-c", sys.argv[1], "-o", sys.argv[2]]
rc = main(sys.argv[1:])
if rc not in (None, 0):
    raise SystemExit(rc)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
FZPY
CHILD_PID=$!
FREEZE_RC=0
wait "$CHILD_PID" || FREEZE_RC=$?
CHILD_PID=""
if (( TERM_RECEIVED != 0 )); then
  exit 143
fi
if (( FREEZE_RC != 0 )); then
  exit "$FREEZE_RC"
fi
if [[ ! -s "$OUT_DIR/frozen.pt2" ]]; then
  echo "ERROR: freeze completed without producing non-empty frozen.pt2 (required by dpa-submission/v1)" >&2
  exit 1
fi

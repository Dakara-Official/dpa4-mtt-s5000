"""Controlled MD CLI runner (`ready` -> `start` -> `done`, fd-1 pure JSON protocol).

Invoked directly by `submission-repo/infer/md.sh --controlled-production`:
  python3 -u -m gpu_md.runner <MODEL_PT> <CONFIG_JSON> <OUT_DIR>
"""

from __future__ import annotations

import gc
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", message=".*TemplateConfigHeuristics.*")


def _init_protocol_stdout():
    """Isolate fd 1 strictly for protocol JSON lines; redirect all other stdout noise to stderr."""
    env_fd = os.environ.get("DPA_MD_PROTO_FD", "").strip()
    if env_fd.isdigit() and int(env_fd) > 2:
        proto_fd = int(env_fd)
    else:
        proto_fd = os.dup(1)
        os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)

    def emit_proto(obj: Dict[str, Any]) -> None:
        proto_out.write(json.dumps(obj, allow_nan=False) + "\n")
        proto_out.flush()

    return proto_out, emit_proto


def _parse_start_command(raw_line: str) -> Tuple[bool, Optional[List[int]]]:
    """Accept strictly valid JSON `{"event":"start","audit_steps":[s1,s2,s3]}` or exact plain `"start"`."""
    s = raw_line.strip()
    if not s:
        return False, None
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except Exception:
            return False, None
        if isinstance(obj, dict) and str(obj.get("event", "")).lower() == "start":
            ast = obj.get("audit_steps")
            if isinstance(ast, list) and len(ast) >= 1:
                parsed: List[int] = []
                for x in ast:
                    if isinstance(x, bool):
                        return True, None
                    if isinstance(x, int):
                        parsed.append(int(x))
                    elif isinstance(x, str):
                        xs = x.strip()
                        digits = xs[1:] if xs[:1] in "+-" else xs
                        if digits.isascii() and digits.isdigit():
                            try:
                                parsed.append(int(xs))
                            except ValueError:
                                return True, None
                        else:
                            return True, None
                    else:
                        return True, None
                return True, parsed
            return True, None
        return False, None
    if s.lower() == "start":
        return True, None
    return False, None


def _select_device() -> "torch.device":
    import torch

    # Strictly enforce no TF32 / no DOUBLE_CAST / IEEE FP32 Triton
    os.environ["DP_TF32_INFER"] = "0"
    os.environ["DP_AMP_INFER"] = "0"
    os.environ["TORCH_ALLOW_TF32_MUBLAS_OVERRIDE"] = "0"
    os.environ["TORCH_USE_MUSA_DOUBLE_CAST"] = "0"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ["TRITON_F32_DEFAULT"] = "ieee"

    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False

    req = os.environ.get("DPA_MD_DEVICE", "").strip().lower()
    allow_fallback = os.environ.get("DPA_MD_ALLOW_OFFLINE_FALLBACK", "0") == "1"
    offline = os.environ.get("DPA4C_RELEASE_OFFLINE") == "1"
    if offline and req not in ("", "auto", "musa", "musa:0"):
        raise RuntimeError(f"DPA4C_RELEASE_OFFLINE=1 requires MUSA, got DPA_MD_DEVICE={req}")
    if req == "cpu":
        return torch.device("cpu")

    musa_err: Optional[Exception] = None
    musa_ready = False
    musa_tf32_bad = False
    try:
        import torch_musa  # noqa: F401
        from torch_musa.core import mudnn, musa as musa_backend

        mudnn.allow_tf32 = False
        if hasattr(musa_backend, "matmul"):
            musa_backend.matmul.allow_tf32 = False
        if torch.musa.is_available():
            if getattr(mudnn, "allow_tf32", True) is not False:
                musa_tf32_bad = True
            elif hasattr(musa_backend, "matmul") and getattr(musa_backend.matmul, "allow_tf32", True) is not False:
                musa_tf32_bad = True
            elif hasattr(torch_musa, "_MUSAC") and hasattr(torch_musa._MUSAC, "_get_allow_tf32"):
                if bool(torch_musa._MUSAC._get_allow_tf32()):
                    musa_tf32_bad = True
            if not musa_tf32_bad:
                musa_ready = True
    except Exception as exc:
        musa_err = exc

    # Fail-closed outside `except Exception` if MUSA TF32 could not be disabled
    if musa_tf32_bad:
        print("[gpu_md] FATAL: MUSA TF32 remained enabled after mudnn.allow_tf32=False", file=sys.stderr)
        sys.exit(3)
    if musa_ready:
        return torch.device("musa:0")

    if offline:
        raise RuntimeError(f"DPA4C_RELEASE_OFFLINE=1 requires a usable MUSA device ({musa_err})")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if allow_fallback:
        return torch.device("cpu")
    raise RuntimeError(f"No MUSA/CUDA GPU available for controlled MD (musa_err={musa_err})")


def main(argv: Optional[List[str]] = None) -> int:
    # Step 0: lock fd 1 BEFORE importing torch/torch_musa/triton/lammps so ZERO C++/driver noise leaks!
    proto_out, emit_proto = _init_protocol_stdout()

    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        print("Usage: python3 -u -m gpu_md.runner <MODEL_PT> <CONFIG_JSON> <OUT_DIR>", file=sys.stderr)
        return 2

    model_path = Path(args[0])
    cfg_path = Path(args[1])
    out_dir = Path(args[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure Triton path on S5000 is available before importing gpu_md submodules
    if "/opt/dpa-fast/triton" not in sys.path and Path("/opt/dpa-fast/triton").is_dir():
        sys.path.insert(0, "/opt/dpa-fast/triton")

    device = _select_device()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    mode = str(cfg.get("mode", "production")).lower()

    from .potential_adapter import load_potential_engine

    engine = None

    def wait_start() -> Tuple[bool, Optional[List[int]]]:
        for raw in sys.stdin:
            ok_start, ast = _parse_start_command(raw)
            if ok_start:
                return True, ast
        return False, None

    post_done_hooks: List[Callable[[], None]] = []

    def _sync_device_checked() -> None:
        """Synchronize GPU and propagate any asynchronous MUSA/CUDA kernel error."""
        import torch
        if device.type == "musa" and hasattr(torch, "musa"):
            torch.musa.synchronize(device)
        elif device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)

    def _clean_device_teardown() -> bool:
        """Explicitly synchronize and release GPU caching-allocator memory before os._exit."""
        nonlocal engine
        teardown_ok = True
        # Keep graph-owned tensors live until the device has finished using them.
        try:
            _sync_device_checked()
        except Exception as exc:
            teardown_ok = False
            print(f"[gpu_md] FATAL: GPU sync failed during teardown: {exc}", file=sys.stderr)
        try:
            cache = getattr(engine, "_single_ctx_cache", None)
            if isinstance(cache, dict):
                cache.clear()
        except Exception as exc:
            teardown_ok = False
            print(f"[gpu_md] failed to clear engine cache: {exc}", file=sys.stderr)
        engine = None
        if os.getenv("DPA4C_V19_FAST_EXIT", "1") == "0":
            try:
                gc.collect()
            except Exception as exc:
                teardown_ok = False
                print(f"[gpu_md] garbage collection failed: {exc}", file=sys.stderr)
        try:
            import torch
            if device.type == "musa" and hasattr(torch, "musa"):
                torch.musa.empty_cache()
            elif device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            teardown_ok = False
            print(f"[gpu_md] teardown empty_cache failed: {exc}", file=sys.stderr)
        return teardown_ok

    exit_code = 0
    try:
        engine = load_potential_engine(str(model_path), device=str(device))
        print(
            f"[gpu_md] loaded runner={__file__} device={device} engine={type(engine).__module__}.{type(engine).__name__}",
            file=sys.stderr,
        )

        publisher = None
        if mode == "short_nve":
            from .short_nve import _fsync_dir, run_short_nve

            summary = run_short_nve(engine, cfg, out_dir, device, emit_proto, wait_start)
        else:
            from .durable import OutputPair
            from .production import _fsync_dir, run_production

            publisher = OutputPair(out_dir)
            post_done_hooks.insert(0, publisher.close)
            summary = run_production(
                engine, cfg, out_dir, device, emit_proto, wait_start,
                defer_dir_fsync=True, post_done_hooks=post_done_hooks,
                publisher=publisher,
            )

        if not summary.get("aborted"):
            # Checked GPU sync BEFORE writing final summary or emitting `done` (never mask async GPU faults!).
            # `run_production` already synchronized and completed blocking D2H copies before returning.
            if mode == "short_nve":
                _sync_device_checked()

            summary_out = {k: v for k, v in summary.items() if k != "aborted"}
            summary_path = out_dir / "md_summary.json"
            if publisher is not None:
                publisher.finish(summary_out, _fsync_dir)
            else:
                tmp_summary = out_dir / "md_summary.tmp.json"
                replaced_summary = False
                try:
                    with tmp_summary.open("w", encoding="utf-8") as fh:
                        json.dump(summary_out, fh, indent=2, allow_nan=False)
                        fh.flush()
                        os.fsync(fh.fileno())
                    os.replace(tmp_summary, summary_path)
                    replaced_summary = True
                finally:
                    if not replaced_summary:
                        tmp_summary.unlink(missing_ok=True)
                # Publish the completed NPZ and summary directory entries before done.
                _fsync_dir(out_dir)

            done_payload: Dict[str, Any] = {
                "event": "done",
                "mode": summary_out["mode"],
                "backend": summary_out["backend"],
                "measure_steps": summary_out["measure_steps"],
                "elapsed_s": summary_out["elapsed_s"],
                "ms_per_step": summary_out["ms_per_step"],
                "peak_vram_mb": summary_out["peak_vram_mb"],
                "summary_path": str(summary_path),
            }
            if "short_trace_path" in summary_out:
                done_payload["short_trace_path"] = summary_out["short_trace_path"]
            if "production_audit_path" in summary_out:
                done_payload["production_audit_path"] = summary_out["production_audit_path"]

            emit_proto(done_payload)
        proto_out.flush()
        sys.stdout.flush()
        if os.getenv("DPA4C_V19_FAST_EXIT", "1") != "0":
            try:
                proto_out.close()
            except OSError:
                pass
    finally:
        hook_failed = False
        teardown_ok = False
        try:
            for hook in post_done_hooks:
                try:
                    hook()
                except BaseException as exc:
                    hook_failed = True
                    print(f"[gpu_md] post-done hook failed: {exc}", file=sys.stderr)
            post_done_hooks.clear()
        finally:
            try:
                teardown_ok = _clean_device_teardown()
            except BaseException as exc:
                print(f"[gpu_md] device teardown failed: {exc}", file=sys.stderr)
        if hook_failed or not teardown_ok:
            exit_code = 1
        try:
            sys.stderr.flush()
        except (OSError, ValueError):
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    # Avoid re-entering the MUSA runtime during interpreter shutdown.
    os._exit(main())

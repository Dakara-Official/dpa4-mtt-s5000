#!/usr/bin/env bash
# Reproducible whitebox builder for DPA4C Nano native MTT S5000 (mp_31) artifacts:
#   1. libdpa4c_driver.so  — Pure C11 MUSA Driver API launcher (zero libmusart dependency)
#   2. dpa4c_kernels.mubin — Device-only mp_31 ET_DYN ELF exporting 220 extern "C" __global__ kernels
#   3. dpa4c_kernels.s     — Optional mp_31 assembly audit listing (if <= 1.8 MB)
#   4. dpa4c_v7_kernels.mubin — 16 + 12 + 14 + 9 + 17 + 15 + 4 + 2 + 10 + 8 + 12 + 9 + 13 + 12 + 6 + 12 + 13 + 5 + 14 = 203 kernels, audited before publication
#   5. build_manifest.json — Source & binary SHA-256 manifest
#
# When `mcc` is not pre-installed (e.g. minimal T4-r4 container), downloads and SHA-256 verifies
# the exact 3 official Moore Threads MUSA 5.2.0 Ubuntu 22.04 .deb packages used by T4-r4's own
# `/opt/dpa-fast/setup_triton.py` into a temporary directory deleted automatically on EXIT.

set -euo pipefail

if [[ "${DPA4C_RELEASE_OFFLINE:-0}" == "1" || "${DPA4C_RELEASE_RUNTIME:-0}" == "1" ]]; then
  echo "Runtime build disabled by DPA4C_RELEASE_OFFLINE or DPA4C_RELEASE_RUNTIME" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR=""
V7_ONLY=0
REUSE_V6=""
while (($#)); do
  case "$1" in
    --v7-only) V7_ONLY=1 ;;
    --reuse-v6-mubin) REUSE_V6="${2:?missing v6 image}"; shift ;;
    -*) echo "Unknown option $1" >&2; exit 2 ;;
    *) [[ -z "$OUT_DIR" ]] || { echo "Unexpected argument $1" >&2; exit 2; }
       OUT_DIR="$1" ;;
  esac
  shift
done
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR}"
if [[ -n "$REUSE_V6" && "$V7_ONLY" != 1 ]]; then
  echo "--reuse-v6-mubin requires --v7-only" >&2
  exit 2
fi
mkdir -p "$OUT_DIR"

MU_SRC="$SCRIPT_DIR/dpa4c_kernels.mu"
C_SRC="$SCRIPT_DIR/dpa4c_driver_launcher.c"
V7_SRC="$SCRIPT_DIR/dpa4c_v7_kernels.mu"
V10_SRC="$SCRIPT_DIR/dpa4c_v10_kernels.mu"
W19_SRC="$SCRIPT_DIR/dpa4c_v10_w19_kernels.mu"
W22_SRC="$SCRIPT_DIR/dpa4c_v10_w22_kernels.mu"
V11_SRC="$SCRIPT_DIR/dpa4c_v11_kernels.mu"
W29_SRC="$SCRIPT_DIR/dpa4c_v11_w29_kernels.mu"
K2V14_SRC="$SCRIPT_DIR/dpa4c_v12_k2_v14.mu"
LTIER_SRC="$SCRIPT_DIR/dpa4c_v12_w2_ltier.mu"
STIER_SRC="$SCRIPT_DIR/dpa4c_v12_stier_v14.mu"
V18_G06_SRC="$SCRIPT_DIR/dpa4c_v18_g06.mu"
V18_LTIER_SRC="$SCRIPT_DIR/dpa4c_v18_ltier_x6.mu"
V19_STIER_SRC="$SCRIPT_DIR/dpa4c_v19_stier.mu"
V19_LM_SRC="$SCRIPT_DIR/dpa4c_v19_lm_x6.mu"
OUT_V7="$OUT_DIR/dpa4c_v7_kernels.mubin"
OUT_SO="$OUT_DIR/libdpa4c_driver.so"
OUT_MUBIN="$OUT_DIR/dpa4c_kernels.mubin"
OUT_ASM="$OUT_DIR/dpa4c_kernels.s"
OUT_MANIFEST="$OUT_DIR/build_manifest.json"

if [[ ! -f "$MU_SRC" ]]; then
  echo "[build_mubin] ERROR: missing kernel source: $MU_SRC" >&2
  exit 1
fi
if [[ ! -f "$C_SRC" ]]; then
  echo "[build_mubin] ERROR: missing driver launcher source: $C_SRC" >&2
  exit 1
fi

RAW_MAXREG="${DPA4C_MUSA_MAXREGCNT:-0}"
if [[ ! "$RAW_MAXREG" =~ ^[0-9]+$ ]]; then
  echo "[build_mubin] ERROR: invalid DPA4C_MUSA_MAXREGCNT='$RAW_MAXREG' (expected non-negative decimal integer)" >&2
  exit 1
fi
MAXREG="$((10#$RAW_MAXREG))"
TMP_WORK="$(mktemp -d "${TMPDIR:-/tmp}/dpa4c_mubin_build.XXXXXX")"
cleanup() {
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

echo "[build_mubin] SRC_DIR=$SCRIPT_DIR OUT_DIR=$OUT_DIR MAXREG=$MAXREG"

# ---------------------------------------------------------------------------
# Step 1: Compile pure C11 Driver API launcher (`libdpa4c_driver.so`)
# ---------------------------------------------------------------------------
CC_BIN=""
for cand in "${DPA4C_CC:-}" "/opt/dpa-fast/triton-cc" "${CC:-}" "$(command -v gcc 2>/dev/null || true)" "$(command -v cc 2>/dev/null || true)"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    CC_BIN="$cand"
    break
  fi
done
if [[ -z "$CC_BIN" ]]; then
  echo "[build_mubin] ERROR: no C compiler found (checked /opt/dpa-fast/triton-cc, CC, gcc, cc)" >&2
  exit 1
fi

echo "[build_mubin] Compiling libdpa4c_driver.so with $CC_BIN..."
TMP_SO="$TMP_WORK/libdpa4c_driver.so"
if ! "$CC_BIN" -O3 -std=c11 -shared -fPIC -Wall -Wextra "$C_SRC" -o "$TMP_SO" 2>"$TMP_WORK/cc.err"; then
  cat "$TMP_WORK/cc.err" >&2
  exit 1
fi
if command -v ldd >/dev/null 2>&1; then
  LDD_OUT="$(ldd "$TMP_SO" 2>&1 || true)"
  echo "[build_mubin] ldd libdpa4c_driver.so:"
  echo "$LDD_OUT"
  if echo "$LDD_OUT" | grep -q "libmusart"; then
    echo "[build_mubin] ERROR: libdpa4c_driver.so must NOT link against libmusart!" >&2
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# Step 2: Locate or whitebox-extract official MUSA 5.2.0 `mcc` + `lld`
# ---------------------------------------------------------------------------
MCC_BIN=""
MUSA_ROOT=""
MCC_VER_LINE=""
MCC_CANDS=(
  "${DPA4C_MCC:-}"
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/bin/mcc}"
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/usr/local/musa-5.2/bin/mcc}"
  "/usr/local/musa/bin/mcc"
  "/usr/local/musa-5.2/bin/mcc"
)
while IFS= read -r _path_mcc; do
  [[ -n "$_path_mcc" ]] && MCC_CANDS+=("$_path_mcc")
done < <(type -aP mcc 2>/dev/null || true)
for cand in "${MCC_CANDS[@]}"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    PRE_MCC_VER_ALL="$("$cand" --version 2>&1 || true)"
    PRE_MCC_VER="$(printf '%s\n' "$PRE_MCC_VER_ALL" | head -n 1)"
    if [[ "${DPA4C_ALLOW_ANY_MCC:-0}" == "1" ]] \
      || [[ "$PRE_MCC_VER_ALL" == *"8a8cb2971e3084fc442baeacb7447e3d73263dc8"* ]] \
      || [[ "$PRE_MCC_VER_ALL" =~ (^|[^0-9])5\.2\.0([^0-9]|$) ]]; then
      MCC_BIN="$cand"
      MCC_VER_LINE="$PRE_MCC_VER"
      MUSA_ROOT="$(cd "$(dirname "$MCC_BIN")/.." && pwd)"
      echo "[build_mubin] Using preinstalled mcc=$MCC_BIN ($MCC_VER_LINE, MUSA_ROOT=$MUSA_ROOT)"
      break
    else
      echo "[build_mubin] Skipping incompatible preinstalled mcc ($cand: $PRE_MCC_VER) != required 5.2.0."
    fi
  fi
done
if [[ -z "$MCC_BIN" ]]; then
  if [[ "${DPA4C_ALLOW_SDK_DOWNLOAD:-1}" != "1" || "${DPA4C_RELEASE_RUNTIME:-0}" == "1" ]]; then
    echo "[build_mubin] SDK download disabled. Install the pinned MUSA SDK at image build time." >&2
    exit 1
  fi
  echo "[build_mubin] mcc not preinstalled; extracting official SHA-256-pinned MUSA 5.2.0 .deb packages into $TMP_WORK/musa-sdk..."
  SDK_DIR="$TMP_WORK/musa-sdk"
  mkdir -p "$SDK_DIR"
  python3 - "$SDK_DIR" <<'PYEOF'
import concurrent.futures
import ctypes as C
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

sdk_dir = Path(sys.argv[1])
BASE_URL = "https://dl.mthreads.com/repo/repository/ubuntu2204/pool/jammy/amd64/"
PACKAGES = [
    ("mtcc-5-2_5.2.0_amd64.deb", "22a37d7af78ea5bd25e72b7d9549bb02a2512c852617c2e87ecf6a27b5d242d1"),
    ("musa-musart-dev-5-2_5.2.0_amd64.deb", "7e235c9efc2d85adcc752870cdc955af77c3591ed767ec6775d942ef21408bdf"),
    ("mtxas-5-2_5.2.0_amd64.deb", "75ac91d51724ac0269fd4e7252ec22a84545f0585acd66f88aea2b27d4315fb9"),
]


def download_range(url: str, dst: Path) -> None:
    try:
        probe_req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(probe_req, timeout=90) as resp:
            cr = resp.headers.get("Content-Range", "")
            resp.read()
    except Exception:
        cr = ""
    chunk = 8 * 1024 * 1024
    if not cr.startswith("bytes 0-0/"):
        urllib.request.urlretrieve(url, dst)
        return
    total = int(cr.split("/")[-1])
    if total < chunk:
        urllib.request.urlretrieve(url, dst)
        return
    part = dst.with_name(dst.name + ".part")
    with part.open("wb") as f:
        f.truncate(total)

    def fetch_piece(start: int) -> int:
        end = min(total, start + chunk) - 1
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    if r.status != 206:
                        raise RuntimeError(f"Expected 206, got {r.status}")
                    b = r.read()
                if len(b) != end - start + 1:
                    raise RuntimeError(f"Short range chunk: {len(b)} != {end - start + 1}")
                with part.open("r+b") as f:
                    f.seek(start)
                    f.write(b)
                return start
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)
        return start

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(fetch_piece, range(0, total, chunk)))
    part.replace(dst)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1048576), b""):
            h.update(blk)
    return h.hexdigest()


class ZBuf(C.Structure):
    _fields_ = [("ptr", C.c_void_p), ("size", C.c_size_t), ("pos", C.c_size_t)]


def load_libzstd():
    tc_lib = Path("/opt/dpa-fast/toolchain/usr/lib/x86_64-linux-gnu")
    if tc_lib.is_dir():
        cands = sorted(tc_lib.glob("libzstd.so.1*"))
        if cands:
            return C.CDLL(str(cands[0]))
    return C.CDLL("libzstd.so.1")


class ZReader(io.RawIOBase):
    def __init__(self, f, size: int):
        self.f = f
        self.remaining = size
        self.z = load_libzstd()
        self.z.ZSTD_createDStream.restype = C.c_void_p
        self.z.ZSTD_freeDStream.argtypes = [C.c_void_p]
        self.z.ZSTD_freeDStream.restype = C.c_size_t
        self.z.ZSTD_isError.argtypes = [C.c_size_t]
        self.z.ZSTD_isError.restype = C.c_uint
        self.s = self.z.ZSTD_createDStream()
        if not self.s:
            raise RuntimeError("ZSTD_createDStream returned NULL")
        self.z.ZSTD_initDStream.argtypes = [C.c_void_p]
        self.z.ZSTD_initDStream.restype = C.c_size_t
        rc_init = self.z.ZSTD_initDStream(self.s)
        if self.z.ZSTD_isError(rc_init):
            self.z.ZSTD_freeDStream(self.s)
            self.s = None
            raise RuntimeError(f"ZSTD_initDStream failed: {rc_init}")
        self.z.ZSTD_decompressStream.argtypes = [C.c_void_p, C.POINTER(ZBuf), C.POINTER(ZBuf)]
        self.z.ZSTD_decompressStream.restype = C.c_size_t
        self.ib = ZBuf(None, 0, 0)
        self.keep = None
        self.last_rc = 0
        self.done = False

    def close(self):
        if getattr(self, "s", None):
            self.z.ZSTD_freeDStream(self.s)
            self.s = None
        super().close()

    def readable(self):
        return True

    def readinto(self, b):
        if self.done:
            return 0
        out = ZBuf(C.cast((C.c_char * len(b)).from_buffer(b), C.c_void_p), len(b), 0)
        while out.pos == 0:
            if self.ib.pos == self.ib.size:
                if self.remaining == 0:
                    if self.last_rc != 0:
                        raise RuntimeError(f"Truncated zstd stream (last_rc={self.last_rc})")
                    self.done = True
                    return 0
                data = self.f.read(min(1048576, self.remaining))
                if not data:
                    raise RuntimeError("Premature EOF while reading .deb data.tar.zst")
                self.remaining -= len(data)
                self.keep = C.create_string_buffer(data)
                self.ib = ZBuf(C.cast(self.keep, C.c_void_p), len(data), 0)
            rc = self.z.ZSTD_decompressStream(self.s, C.byref(out), C.byref(self.ib))
            if self.z.ZSTD_isError(rc):
                raise RuntimeError(f"zstd decompression error {rc}")
            self.last_rc = rc
        return out.pos


def safe_rel(name: str) -> Path:
    rel = Path(name.lstrip("/"))
    if any(part == ".." for part in rel.parts):
        raise ValueError(f"Unsafe archive member path: {name}")
    return rel


def want_member(name: str) -> bool:
    return (
        "/bin/" in name
        or "/include/" in name
        or "/mtgpu/" in name
        or ".so" in name
        or name.endswith(".bc")
        or name.endswith(".cfg")
    )


def extract_deb(deb_path: Path, dest: Path) -> int:
    count = 0
    dest_resolved = dest.resolve()
    deferred_links = []
    with deb_path.open("rb") as f:
        magic = f.read(8)
        if magic != b"!<arch>\n":
            raise RuntimeError(f"Invalid .deb ar header in {deb_path}")
        while True:
            hdr = f.read(60)
            if not hdr:
                break
            name = hdr[:16].decode("ascii", errors="replace").strip().rstrip("/")
            size = int(hdr[48:58].decode("ascii").strip())
            offset = f.tell()
            if name.startswith("data.tar"):
                zreader = ZReader(f, size) if name.endswith(".zst") else None
                stream = io.BufferedReader(zreader) if zreader is not None else f
                try:
                    with tarfile.open(fileobj=stream, mode="r|*") as tf:
                        for m in tf:
                            rel = safe_rel(m.name)
                            if not rel.parts or str(rel) == ".":
                                continue
                            if not want_member("/" + str(rel)):
                                continue
                            p = dest / rel
                            if m.isdir():
                                p.mkdir(parents=True, exist_ok=True)
                            elif m.isfile():
                                p.parent.mkdir(parents=True, exist_ok=True)
                                ef = tf.extractfile(m)
                                if ef is not None:
                                    with p.open("wb") as out_f:
                                        shutil.copyfileobj(ef, out_f, 1048576)
                                    p.chmod(m.mode & 0o777)
                                    count += 1
                            elif m.issym():
                                p.parent.mkdir(parents=True, exist_ok=True)
                                if p.exists() or p.is_symlink():
                                    p.unlink()
                                if m.linkname.startswith("/"):
                                    target_p = dest / safe_rel(m.linkname)
                                    target = str(target_p)
                                else:
                                    target_p = (p.parent / m.linkname).resolve()
                                    if target_p != dest_resolved and not str(target_p).startswith(str(dest_resolved) + os.sep):
                                        raise ValueError(f"Symlink escapes extraction root: {m.name} -> {m.linkname}")
                                    target = m.linkname
                                p.symlink_to(target)
                                count += 1
                            elif m.islnk():
                                p.parent.mkdir(parents=True, exist_ok=True)
                                if p.exists() or p.is_symlink():
                                    p.unlink()
                                src_lnk = dest / safe_rel(m.linkname)
                                if src_lnk.exists():
                                    os.link(src_lnk, p)
                                    count += 1
                                else:
                                    deferred_links.append((src_lnk, p))
                finally:
                    if zreader is not None:
                        zreader.close()
                for src_lnk, dst_lnk in deferred_links:
                    if src_lnk.exists():
                        os.link(src_lnk, dst_lnk)
                        count += 1
                break
            f.seek(offset + size + (size % 2))
    return count


for pkg_name, expected_sha in PACKAGES:
    pkg_path = sdk_dir / pkg_name
    print(f"[build_mubin] Downloading {pkg_name}...", flush=True)
    download_range(BASE_URL + pkg_name, pkg_path)
    actual_sha = sha256_file(pkg_path)
    if actual_sha != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {pkg_name}: got {actual_sha}, expected {expected_sha}")
    # Always use pure-Python ar + libzstd extractor first (T4-r4 BusyBox dpkg-deb does not extract .zst!)
    n_files = extract_deb(pkg_path, sdk_dir)
    if n_files <= 0:
        raise RuntimeError(f"Extracted 0 files from {pkg_name}")
    pkg_path.unlink(missing_ok=True)
    print(f"[build_mubin] Verified & extracted {pkg_name} (sha256={actual_sha[:12]}..., members={n_files})", flush=True)

# Print extracted bin/ inventory using Python (BusyBox find lacks -ls / -maxdepth)
bin_entries = []
for root, dirs, files in os.walk(sdk_dir):
    if Path(root).name == "bin":
        for name in sorted(files):
            p = Path(root) / name
            info = f" -> {os.readlink(p)}" if p.is_symlink() else f" ({p.stat().st_size} B)"
            bin_entries.append(f"  {p.relative_to(sdk_dir)}{info}")
print(f"[build_mubin] Extracted SDK bin inventory ({len(bin_entries)} entries):", flush=True)
for line in bin_entries[:60]:
    print(line, flush=True)
PYEOF

  # Locate mcc / clang compiler & MUSA_ROOT using Python (100% BusyBox-safe)
  read -r MCC_BIN MUSA_ROOT <<EOF
$(python3 - "$SDK_DIR" <<'PYEOF'
import os, sys
from pathlib import Path

sdk = Path(sys.argv[1])
musa_root = sdk / "usr/local/musa-5.2"
candidates = []
for name in ("mcc", "clang++", "clang"):
    candidates.append(musa_root / "bin" / name)
for root, _, files in os.walk(sdk):
    if Path(root).name == "bin":
        for priority_fn in (
            lambda n: n == "mcc",
            lambda n: n == "clang++",
            lambda n: n == "clang",
            lambda n: n.startswith("clang-") and n[6:7].isdigit(),
        ):
            for f in sorted(files):
                if priority_fn(f):
                    candidates.append(Path(root) / f)

chosen = None
for c in candidates:
    if c.exists() and os.access(c, os.X_OK):
        chosen = c
        break

if chosen is None:
    print("NONE NONE")
else:
    print(f"{chosen} {chosen.parent.parent}")
PYEOF
)
EOF
  if [[ "$MCC_BIN" == "NONE" || ! -x "$MCC_BIN" ]]; then
    echo "[build_mubin] ERROR: mcc/clang binary not found after extracting MUSA 5.2.0 packages!" >&2
    exit 1
  fi
fi

LLD_BIN=""
for cand in "$MUSA_ROOT/bin/lld" "$MUSA_ROOT/bin/ld.lld" "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/bin/lld}" "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/bin/ld.lld}" "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/usr/local/musa-5.2/bin/lld}" "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/usr/local/musa-5.2/bin/ld.lld}" "/opt/dpa-fast/musa/bin/lld" "/opt/dpa-fast/musa/bin/ld.lld"; do
  if [[ -x "$cand" ]]; then
    LLD_BIN="$cand"
    break
  fi
done
if [[ -z "$LLD_BIN" ]]; then
  echo "[build_mubin] ERROR: lld binary not found under $MUSA_ROOT/bin or /opt/dpa-fast/musa/bin" >&2
  exit 1
fi

LLC_BIN=""
for cand in "$MUSA_ROOT/bin/llc" "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/bin/llc}" "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/usr/local/musa-5.2/bin/llc}" "/opt/dpa-fast/musa/bin/llc"; do
  if [[ -x "$cand" ]]; then
    LLC_BIN="$cand"
    break
  fi
done
if [[ -z "$LLC_BIN" ]]; then
  echo "[build_mubin] ERROR: llc binary not found under $MUSA_ROOT/bin or /opt/dpa-fast/musa/bin" >&2
  exit 1
fi

MIR_RECOLOR="$SCRIPT_DIR/mir_recolor_4bank_v2.py"
if [[ ! -f "$MIR_RECOLOR" ]]; then
  echo "[build_mubin] ERROR: missing mir_recolor_4bank_v2.py: $MIR_RECOLOR" >&2
  exit 1
fi

echo "[build_mubin] MUSA_ROOT=$MUSA_ROOT MCC=$MCC_BIN LLD=$LLD_BIN LLC=$LLC_BIN"

# ---------------------------------------------------------------------------
# Step 3: Build sanitized mcc environment & optional minimal C++ header shim
# ---------------------------------------------------------------------------
CLEAN_PATH="$(python3 -c '
import os, sys
root_bin = sys.argv[1]
parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p and "/opt/dpa-fast/musa" not in p]
print(os.pathsep.join([root_bin] + parts))
' "$MUSA_ROOT/bin")"

SYS_INC_FLAGS=()
if [[ ! -f "/usr/include/stdint.h" && -f "/opt/dpa-fast/toolchain/usr/include/stdint.h" ]]; then
  SYS_INC_FLAGS+=("-isystem" "/opt/dpa-fast/toolchain/usr/include" "-isystem" "/opt/dpa-fast/toolchain/usr/include/x86_64-linux-gnu")
fi

create_cxx_shim() {
  local shim_dir="$1"
  mkdir -p "$shim_dir/bits/types"

  # Missing glibc 2.35 _GNU_SOURCE / C++ conditional bits/* headers absent from T4-r4 C-only sysroot
  cat >"$shim_dir/bits/mathcalls-narrow.h" <<'EOF'
/* C2X narrowing math functions (unused in device-only mp_31 compilation) */
EOF
  cat >"$shim_dir/bits/iscanonical.h" <<'EOF'
/* C2X iscanonical (unused in device-only mp_31 compilation) */
EOF
  cat >"$shim_dir/bits/math-finite.h" <<'EOF'
/* Legacy math-finite stub */
EOF
  cat >"$shim_dir/bits/dl_find_object.h" <<'EOF'
/* glibc 2.35 GNU dlfcn extension stub */
EOF
  cat >"$shim_dir/bits/getopt_ext.h" <<'EOF'
/* GNU getopt_long extension stub */
EOF
  cat >"$shim_dir/bits/uio_lim.h" <<'EOF'
#pragma once
#ifndef IOV_MAX
#define IOV_MAX 1024
#endif
EOF
  cat >"$shim_dir/bits/xopen_lim.h" <<'EOF'
#pragma once
#include <bits/uio_lim.h>
#ifndef NL_ARGMAX
#define NL_ARGMAX 4096
#endif
#ifndef NL_LANGMAX
#define NL_LANGMAX 2048
#endif
#ifndef NL_MSGMAX
#define NL_MSGMAX 32767
#endif
#ifndef NL_SETMAX
#define NL_SETMAX 255
#endif
#ifndef NL_TEXTMAX
#define NL_TEXTMAX 2048
#endif
#ifndef NZERO
#define NZERO 20
#endif
#ifndef WORD_BIT
#define WORD_BIT 32
#endif
#ifndef LONG_BIT
#define LONG_BIT 64
#endif
EOF
  cat >"$shim_dir/bits/types/cookie_io_functions_t.h" <<'EOF'
#pragma once
#include <bits/types.h>
typedef __ssize_t cookie_read_function_t (void *__cookie, char *__buf, size_t __nbytes);
typedef __ssize_t cookie_write_function_t (void *__cookie, const char *__buf, size_t __nbytes);
typedef int cookie_seek_function_t (void *__cookie, __off64_t *__pos, int __w);
typedef int cookie_close_function_t (void *__cookie);
typedef struct _IO_cookie_io_functions_t {
  cookie_read_function_t *read;
  cookie_write_function_t *write;
  cookie_seek_function_t *seek;
  cookie_close_function_t *close;
} cookie_io_functions_t;
EOF
  cat >"$shim_dir/bits/types/struct_iovec.h" <<'EOF'
#pragma once
#include <stddef.h>
struct iovec {
  void *iov_base;
  size_t iov_len;
};
EOF

  # Minimal C++ standard library forwarding headers for Clang 14 __clang_musa_runtime_wrapper.h
  cat >"$shim_dir/cstdint" <<'EOF'
#pragma once
#include <stdint.h>
namespace std {
  using ::int8_t; using ::int16_t; using ::int32_t; using ::int64_t;
  using ::uint8_t; using ::uint16_t; using ::uint32_t; using ::uint64_t;
  using ::intptr_t; using ::uintptr_t; using ::intmax_t; using ::uintmax_t;
}
EOF
  cat >"$shim_dir/cstddef" <<'EOF'
#pragma once
#include <stddef.h>
namespace std {
  using ::size_t; using ::ptrdiff_t;
  using nullptr_t = decltype(nullptr);
}
EOF
  cat >"$shim_dir/cstring" <<'EOF'
#pragma once
#include <string.h>
namespace std {
  using ::size_t; using ::memcpy; using ::memmove; using ::memset; using ::memcmp;
  using ::strlen; using ::strcmp; using ::strncmp; using ::strcpy; using ::strncpy;
}
EOF
  cat >"$shim_dir/climits" <<'EOF'
#pragma once
#include <limits.h>
EOF
  cat >"$shim_dir/cfloat" <<'EOF'
#pragma once
#include <float.h>
EOF
  cat >"$shim_dir/cstdio" <<'EOF'
#pragma once
#include <stdio.h>
namespace std { using ::size_t; using ::FILE; using ::printf; using ::fprintf; using ::snprintf; }
EOF
  cat >"$shim_dir/cassert" <<'EOF'
#pragma once
#include <assert.h>
EOF
  cat >"$shim_dir/cstdarg" <<'EOF'
#pragma once
#include <stdarg.h>
namespace std { using ::va_list; }
EOF
  cat >"$shim_dir/cstdbool" <<'EOF'
#pragma once
#include <stdbool.h>
EOF
  cat >"$shim_dir/ctime" <<'EOF'
#pragma once
#include <time.h>
namespace std { using ::size_t; using ::time_t; using ::clock_t; using ::tm; }
EOF
  cat >"$shim_dir/cwchar" <<'EOF'
#pragma once
#include <wchar.h>
namespace std { using ::size_t; using ::mbstate_t; using ::wint_t; }
EOF
  cat >"$shim_dir/cctype" <<'EOF'
#pragma once
#include <ctype.h>
EOF
  cat >"$shim_dir/cerrno" <<'EOF'
#pragma once
#include <errno.h>
EOF
  cat >"$shim_dir/cinttypes" <<'EOF'
#pragma once
#include <inttypes.h>
EOF
  cat >"$shim_dir/initializer_list" <<'EOF'
#pragma once
#include <stddef.h>
namespace std {
  template <class E> class initializer_list {
    const E* _begin;
    size_t _size;
    constexpr initializer_list(const E* b, size_t s) noexcept : _begin(b), _size(s) {}
  public:
    using value_type = E;
    using reference = const E&;
    using const_reference = const E&;
    using size_type = size_t;
    using iterator = const E*;
    using const_iterator = const E*;
    constexpr initializer_list() noexcept : _begin(nullptr), _size(0) {}
    constexpr size_t size() const noexcept { return _size; }
    constexpr const E* begin() const noexcept { return _begin; }
    constexpr const E* end() const noexcept { return _begin + _size; }
  };
}
EOF
  cat >"$shim_dir/cstdlib" <<'EOF'
#pragma once
#include <stdlib.h>
namespace std {
  using ::size_t; using ::abs; using ::labs; using ::llabs;
  using ::div; using ::ldiv; using ::lldiv;
  using ::malloc; using ::free; using ::abort;
  inline long abs(long x) { return ::labs(x); }
  inline long long abs(long long x) { return ::llabs(x); }
}
EOF
  # Keep cmath & new overloads host-side (matching libstdc++) so Clang's __clang_musa_cmath.h
  # and __clang_musa_runtime_wrapper.h can add their own __device__ overloads without redefinition.
  cat >"$shim_dir/cmath" <<'EOF'
#pragma once
#include <math.h>
#undef fpclassify
#undef isfinite
#undef isinf
#undef isnan
#undef isnormal
#undef signbit
#undef isgreater
#undef isgreaterequal
#undef isless
#undef islessequal
#undef islessgreater
#undef isunordered
namespace std {
  using ::fabs; using ::fabsf; using ::sqrt; using ::sqrtf;
  using ::sin; using ::sinf; using ::cos; using ::cosf; using ::tan; using ::tanf;
  using ::asin; using ::asinf; using ::acos; using ::acosf; using ::atan; using ::atanf; using ::atan2; using ::atan2f;
  using ::sinh; using ::sinhf; using ::cosh; using ::coshf; using ::tanh; using ::tanhf;
  using ::exp; using ::expf; using ::exp2; using ::exp2f; using ::expm1; using ::expm1f;
  using ::log; using ::logf; using ::log2; using ::log2f; using ::log10; using ::log10f; using ::log1p; using ::log1pf;
  using ::pow; using ::powf; using ::hypot; using ::hypotf; using ::cbrt; using ::cbrtf;
  using ::ceil; using ::ceilf; using ::floor; using ::floorf; using ::trunc; using ::truncf;
  using ::round; using ::roundf; using ::rint; using ::rintf; using ::fmod; using ::fmodf;
  using ::fmin; using ::fminf; using ::fmax; using ::fmaxf; using ::fma; using ::fmaf;
  using ::copysign; using ::copysignf; using ::ldexp; using ::ldexpf; using ::frexp; using ::frexpf;
  using ::modf; using ::modff; using ::erf; using ::erff; using ::erfc; using ::erfcf;
  using ::remainder; using ::remainderf; using ::nextafter; using ::nextafterf;
  inline float abs(float x) { return ::fabsf(x); }
  inline double abs(double x) { return ::fabs(x); }
}
EOF
  cat >"$shim_dir/new" <<'EOF'
#pragma once
#include <stddef.h>
namespace std {
  struct nothrow_t { explicit nothrow_t() = default; };
  extern const nothrow_t nothrow;
  enum class align_val_t : size_t {};
}
inline void* operator new(size_t, void* p) noexcept { return p; }
inline void* operator new[](size_t, void* p) noexcept { return p; }
inline void operator delete(void*, void*) noexcept {}
inline void operator delete[](void*, void*) noexcept {}
EOF
  cat >"$shim_dir/type_traits" <<'EOF'
#pragma once
namespace std {
  template <class T, T v> struct integral_constant { static constexpr T value = v; using value_type = T; using type = integral_constant; };
  using true_type = integral_constant<bool, true>;
  using false_type = integral_constant<bool, false>;
  template <bool B, class T = void> struct enable_if {};
  template <class T> struct enable_if<true, T> { using type = T; };
  template <bool B, class T = void> using enable_if_t = typename enable_if<B, T>::type;
  template <class T, class U> struct is_same : false_type {};
  template <class T> struct is_same<T, T> : true_type {};
  template <class T> struct remove_const { using type = T; };
  template <class T> struct remove_const<const T> { using type = T; };
  template <class T> struct remove_volatile { using type = T; };
  template <class T> struct remove_volatile<volatile T> { using type = T; };
  template <class T> struct remove_cv { using type = typename remove_volatile<typename remove_const<T>::type>::type; };
  template <class T> struct remove_reference { using type = T; };
  template <class T> struct remove_reference<T&> { using type = T; };
  template <class T> struct remove_reference<T&&> { using type = T; };
  template <bool B, class T, class F> struct conditional { using type = T; };
  template <class T, class F> struct conditional<false, T, F> { using type = F; };
  template <class T> struct is_integral : false_type {};
  template <> struct is_integral<bool> : true_type {};
  template <> struct is_integral<char> : true_type {};
  template <> struct is_integral<signed char> : true_type {};
  template <> struct is_integral<unsigned char> : true_type {};
  template <> struct is_integral<short> : true_type {};
  template <> struct is_integral<unsigned short> : true_type {};
  template <> struct is_integral<int> : true_type {};
  template <> struct is_integral<unsigned int> : true_type {};
  template <> struct is_integral<long> : true_type {};
  template <> struct is_integral<unsigned long> : true_type {};
  template <> struct is_integral<long long> : true_type {};
  template <> struct is_integral<unsigned long long> : true_type {};
  template <class T> struct is_floating_point : false_type {};
  template <> struct is_floating_point<float> : true_type {};
  template <> struct is_floating_point<double> : true_type {};
  template <> struct is_floating_point<long double> : true_type {};
  template <class T> struct is_arithmetic : integral_constant<bool, is_integral<typename remove_cv<T>::type>::value || is_floating_point<typename remove_cv<T>::type>::value> {};
}
EOF
  cat >"$shim_dir/utility" <<'EOF'
#pragma once
#include <type_traits>
#if defined(__MUSACC__) || defined(__MUSA__)
#define _DPA4C_SHIM_HD __host__ __device__
#else
#define _DPA4C_SHIM_HD
#endif
namespace std {
  template <class T> _DPA4C_SHIM_HD constexpr typename remove_reference<T>::type&& move(T&& t) noexcept { return static_cast<typename remove_reference<T>::type&&>(t); }
  template <class T> _DPA4C_SHIM_HD constexpr T&& forward(typename remove_reference<T>::type& t) noexcept { return static_cast<T&&>(t); }
  template <class T> _DPA4C_SHIM_HD constexpr T&& forward(typename remove_reference<T>::type&& t) noexcept { return static_cast<T&&>(t); }
}
#undef _DPA4C_SHIM_HD
EOF
  cat >"$shim_dir/limits" <<'EOF'
#pragma once
#include <float.h>
#include <limits.h>
#if defined(__MUSACC__) || defined(__MUSA__)
#define _DPA4C_SHIM_HD __host__ __device__
#else
#define _DPA4C_SHIM_HD
#endif
namespace std {
  template <class T> struct numeric_limits { static constexpr bool is_specialized = false; };
  template <> struct numeric_limits<float> {
    static constexpr bool is_specialized = true;
    _DPA4C_SHIM_HD static constexpr float min() noexcept { return FLT_MIN; }
    _DPA4C_SHIM_HD static constexpr float max() noexcept { return FLT_MAX; }
    _DPA4C_SHIM_HD static constexpr float lowest() noexcept { return -FLT_MAX; }
    _DPA4C_SHIM_HD static constexpr float epsilon() noexcept { return FLT_EPSILON; }
    _DPA4C_SHIM_HD static constexpr float infinity() noexcept { return __builtin_huge_valf(); }
    _DPA4C_SHIM_HD static constexpr float quiet_NaN() noexcept { return __builtin_nanf(""); }
  };
  template <> struct numeric_limits<double> {
    static constexpr bool is_specialized = true;
    _DPA4C_SHIM_HD static constexpr double min() noexcept { return DBL_MIN; }
    _DPA4C_SHIM_HD static constexpr double max() noexcept { return DBL_MAX; }
    _DPA4C_SHIM_HD static constexpr double lowest() noexcept { return -DBL_MAX; }
    _DPA4C_SHIM_HD static constexpr double epsilon() noexcept { return DBL_EPSILON; }
    _DPA4C_SHIM_HD static constexpr double infinity() noexcept { return __builtin_huge_val(); }
    _DPA4C_SHIM_HD static constexpr double quiet_NaN() noexcept { return __builtin_nan(""); }
  };
}
#undef _DPA4C_SHIM_HD
EOF
  cat >"$shim_dir/algorithm" <<'EOF'
#pragma once
#if defined(__MUSACC__) || defined(__MUSA__)
#define _DPA4C_SHIM_HD __host__ __device__
#else
#define _DPA4C_SHIM_HD
#endif
namespace std {
  template <class T> _DPA4C_SHIM_HD constexpr const T& min(const T& a, const T& b) { return (b < a) ? b : a; }
  template <class T> _DPA4C_SHIM_HD constexpr const T& max(const T& a, const T& b) { return (a < b) ? b : a; }
}
#undef _DPA4C_SHIM_HD
EOF
}

run_mcc() {
  env -u MUSA_HOME -u MUSA_LIBDEVICE_PATH -u TRITON_MUSA_LLC_PATH -u TRITON_MUSA_LLD_PATH -u CC \
    PATH="$CLEAN_PATH" \
    LD_LIBRARY_PATH="$MUSA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$MCC_BIN" "$@"
}

run_llc() {
  env -u MUSA_HOME -u MUSA_LIBDEVICE_PATH -u TRITON_MUSA_LLC_PATH -u TRITON_MUSA_LLD_PATH -u CC \
    PATH="$CLEAN_PATH" \
    LD_LIBRARY_PATH="$MUSA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$LLC_BIN" "$@"
}

run_lld() {
  local -a flavor=()
  if [[ "${LLD_BIN##*/}" == lld ]]; then flavor=(-flavor gnu); fi
  LD_LIBRARY_PATH="$MUSA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$LLD_BIN" "${flavor[@]}" "$@"
}

link_and_verify_mubin() {
  local obj_file="$1"
  local mubin_out="$2"
  shift 2
  python3 -B - "$obj_file" "$mubin_out" "$LLD_BIN" "$MUSA_ROOT/lib" "$SCRIPT_DIR" "$@" <<'PYEOF'
import os, shutil, struct, subprocess, sys
from pathlib import Path

obj = Path(sys.argv[1])
mubin = Path(sys.argv[2])
lld = sys.argv[3]
musa_lib = sys.argv[4]
sys.path.insert(0, sys.argv[5])
objects = [obj, *map(Path, sys.argv[6:])]

data = obj.read_bytes()
if len(data) < 64 or data[:4] != b"\x7fELF":
    raise RuntimeError(f"Expected ELF device object, got magic={data[:16]!r} (size={len(data)})")

e_type, e_machine = struct.unpack_from("<HH", data, 16)
print(f"[build_mubin] Device object ELF: size={len(data)} B, e_type={e_type}, e_machine={e_machine}", flush=True)

if e_type == 1:  # ET_REL -> link into ET_DYN .mubin via lld
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = musa_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    flavor = ["-flavor", "gnu"] if Path(lld).name == "lld" else []
    cmd = [lld, *flavor, "--no-undefined", "-shared", *map(str, objects), "-o", str(mubin)]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"lld link failed rc={res.returncode}:\nstdout={res.stdout}\nstderr={res.stderr}")
elif e_type in (2, 3):  # ET_EXEC / ET_DYN already linked
    if len(objects) != 1:
        raise RuntimeError("Multi-unit builds require relocatable device objects")
    shutil.copy2(obj, mubin)
else:
    raise RuntimeError(f"Unsupported ELF e_type={e_type}")

out_bytes = mubin.read_bytes()
if len(out_bytes) < 64 or out_bytes[:4] != b"\x7fELF":
    raise RuntimeError("Output mubin is not a valid ELF")
ei_class, ei_data = out_bytes[4], out_bytes[5]
if ei_class != 2 or ei_data != 1:
    raise RuntimeError(f"Expected ELF64 little-endian mubin, got class={ei_class} data={ei_data}")
out_type, out_machine = struct.unpack_from("<HH", out_bytes, 16)
if out_type != 3:  # ET_DYN
    raise RuntimeError(f"Expected ET_DYN (3) mubin ELF, got e_type={out_type}")
if out_machine != 253:  # Require exact MTGPU device ELF machine ID (253)
    raise RuntimeError(f"Output mubin has unexpected e_machine={out_machine} (expected 253 for MTGPU)")

# Parse ELF64 section headers and collect defined symbols from SHT_DYNSYM (11) & SHT_SYMTAB (2)
e_shoff = struct.unpack_from("<Q", out_bytes, 40)[0]
e_shentsize, e_shnum = struct.unpack_from("<HH", out_bytes, 58)
if e_shoff == 0 or e_shentsize < 64 or e_shnum == 0 or e_shoff + e_shentsize * e_shnum > len(out_bytes):
    raise RuntimeError(f"Invalid ELF64 section header table (shoff={e_shoff}, shnum={e_shnum})")

sections = []
for idx in range(e_shnum):
    off = e_shoff + idx * e_shentsize
    sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize = (
        struct.unpack_from("<IIQQQQIIQQ", out_bytes, off)
    )
    sections.append((sh_type, sh_offset, sh_size, sh_link, sh_entsize))

defined_syms = set()
dynsym_defined = set()
for sh_type, sh_offset, sh_size, sh_link, sh_entsize in sections:
    if sh_type not in (2, 11):  # SHT_SYMTAB, SHT_DYNSYM
        continue
    if sh_entsize < 24 or sh_link >= len(sections):
        continue
    str_type, str_off, str_sz, _, _ = sections[sh_link]
    if str_type != 3 or str_off + str_sz > len(out_bytes):  # SHT_STRTAB
        continue
    strtab = out_bytes[str_off : str_off + str_sz]
    n_syms = sh_size // sh_entsize
    for k in range(n_syms):
        so = sh_offset + k * sh_entsize
        if so + 24 > len(out_bytes):
            break
        st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", out_bytes, so)
        st_bind = st_info >> 4
        st_type = st_info & 0xF
        if st_bind not in (1, 2) or st_type not in (0, 2) or (st_other & 0x3) not in (0, 3):  # STB_GLOBAL/WEAK, STT_NOTYPE/FUNC, STV_DEFAULT/PROTECTED
            continue
        if not (0 < st_shndx < e_shnum) or st_name >= len(strtab):
            continue
        if sections[st_shndx][2] == 0:  # empty section cannot hold kernel code
            continue
        end = strtab.find(b"\x00", st_name)
        sym_name = strtab[st_name : (end if end != -1 else len(strtab))]
        if sym_name:
            defined_syms.add(sym_name)
            if sh_type == 11:
                dynsym_defined.add(sym_name)

required = [
    b"dpa4c_k1_edge_fwd_b128", b"dpa4c_k1_edge_fwd_b256", b"dpa4c_k1_edge_fwd_gen_b128",
    b"dpa4c_k1_jet_b128", b"dpa4c_k1_jet_b256",
    b"dpa4c_k1_jet_fast_b128", b"dpa4c_k1_jet_fast_b256", b"dpa4c_k1_jet_fast_u8_b128",
    b"dpa4c_k1_jet_fast_soa_b128",
    b"dpa4c_k1_jet_4te_aos_b128", b"dpa4c_k1_jet_4te_soa_b128",
    b"dpa4c_k1_jet_ilp2_aos_b128", b"dpa4c_k1_jet_ilp2_soa_b128",
    b"dpa4c_k2_w1_e0", b"dpa4c_k2_w1_e1",
    b"dpa4c_k2_w2_e0", b"dpa4c_k2_w2_e1",
    b"dpa4c_k2_w4_e0", b"dpa4c_k2_w4_e1",
    b"dpa4c_k2_w8_e0", b"dpa4c_k2_w8_e1",
    b"dpa4c_k2_sn3_e0", b"dpa4c_k2_sn3_e1",
    b"dpa4c_k2_sn6_e0", b"dpa4c_k2_sn6_e1",
    b"dpa4c_k12_b128_e0", b"dpa4c_k12_b128_e1",
    b"dpa4c_k12_b256_e0", b"dpa4c_k12_b256_e1",
    b"dpa4c_k12_jet_b128_e0", b"dpa4c_k12_jet_b128_e1",
    b"dpa4c_k12_jet_b256_e0", b"dpa4c_k12_jet_b256_e1",
    b"dpa4c_k12_sn6_jet_b192_e0", b"dpa4c_k12_sn6_jet_b192_e1",
    b"dpa4c_k2_b2w4_e0", b"dpa4c_k2_b2w4_e1",
    b"dpa4c_k2_b4w4_e0", b"dpa4c_k2_b4w4_e1",
    b"dpa4c_k2_b4w4_full_e0", b"dpa4c_k2_b4w4_full_e1",
    b"dpa4c_k2_b4w2_e0", b"dpa4c_k2_b4w2_e1",
    b"dpa4c_k2_b4w2_full_e0", b"dpa4c_k2_b4w2_full_e1",
    b"dpa4c_k2_lms32_e0", b"dpa4c_k2_lms32_e1",
    b"dpa4c_k2_lms64_e0", b"dpa4c_k2_lms64_e1",
    b"dpa4c_k3_efv_v0_b128", b"dpa4c_k3_efv_v1_b128",
    b"dpa4c_k3_efv_v0_b256", b"dpa4c_k3_efv_v1_b256",
    b"dpa4c_k3_baoab_f0_b128", b"dpa4c_k3_baoab_f1_b128",
    b"dpa4c_k3_baoab_f0_b256", b"dpa4c_k3_baoab_f1_b256",
    b"dpa4c_k3_efv_gen_v0_b128", b"dpa4c_k3_efv_gen_v1_b128",
    b"dpa4c_k3_baoab_gen_f0_b128", b"dpa4c_k3_baoab_gen_f1_b128",
    b"dpa4c_k3_jet_efv_v0_b128", b"dpa4c_k3_jet_efv_v1_b128",
    b"dpa4c_k3_jet_efv_v0_b256", b"dpa4c_k3_jet_efv_v1_b256",
    b"dpa4c_k3_jet_baoab_f0_b128", b"dpa4c_k3_jet_baoab_f1_b128",
    b"dpa4c_k3_jet_baoab_f0_b256", b"dpa4c_k3_jet_baoab_f1_b256",
    b"dpa4c_k3_jet_fast_efv_v0_b128", b"dpa4c_k3_jet_fast_efv_v0_b256",
    b"dpa4c_k3_jet_fast_baoab_f0_b128", b"dpa4c_k3_jet_fast_baoab_f1_b128",
    b"dpa4c_k3_jet_fast_baoab_f0_b256", b"dpa4c_k3_jet_fast_baoab_f1_b256",
    b"dpa4c_k3_jet_1te_efv_v0_b64", b"dpa4c_k3_jet_1te_efv_v1_b64",
    b"dpa4c_k3_jet_1te_efv_v0_b96", b"dpa4c_k3_jet_1te_efv_v1_b96",
    b"dpa4c_k3_jet_1te_efv_v0_b128", b"dpa4c_k3_jet_1te_efv_v1_b128",
    b"dpa4c_k3_jet_1te_baoab_f0_b64", b"dpa4c_k3_jet_1te_baoab_f1_b64",
    b"dpa4c_k3_jet_1te_baoab_f0_b96", b"dpa4c_k3_jet_1te_baoab_f1_b96",
    b"dpa4c_k3_jet_1te_baoab_f0_b128", b"dpa4c_k3_jet_1te_baoab_f1_b128",
    b"dpa4c_k3_jet_1te_efv_v0_b64_aos", b"dpa4c_k3_jet_1te_efv_v1_b64_aos",
    b"dpa4c_k3_jet_1te_efv_v0_b96_aos", b"dpa4c_k3_jet_1te_efv_v1_b96_aos",
    b"dpa4c_k3_jet_1te_efv_v0_b128_aos", b"dpa4c_k3_jet_1te_efv_v1_b128_aos",
    b"dpa4c_k3_jet_1te_baoab_f0_b64_aos", b"dpa4c_k3_jet_1te_baoab_f1_b64_aos",
    b"dpa4c_k3_jet_1te_baoab_f0_b96_aos", b"dpa4c_k3_jet_1te_baoab_f1_b96_aos",
    b"dpa4c_k3_jet_1te_baoab_f0_b128_aos", b"dpa4c_k3_jet_1te_baoab_f1_b128_aos",
    b"dpa4c_k4_reduce_ev",
    b"dpa4c_k1_spline_1te_b64", b"dpa4c_k1_spline_1te_b96", b"dpa4c_k1_spline_1te_b128",
    b"dpa4c_k12_spline_sn6_b192_e0", b"dpa4c_k12_spline_sn6_b192_e1",
    b"dpa4c_k12_spline_w2_b64_e0", b"dpa4c_k12_spline_w2_b64_e1",
    b"dpa4c_k3_spline_1te_efv_v0_b64", b"dpa4c_k3_spline_1te_efv_v1_b64",
    b"dpa4c_k3_spline_1te_efv_v0_b96", b"dpa4c_k3_spline_1te_efv_v1_b96",
    b"dpa4c_k3_spline_1te_efv_v0_b128", b"dpa4c_k3_spline_1te_efv_v1_b128",
    b"dpa4c_k3_spline_1te_baoab_f0_b64", b"dpa4c_k3_spline_1te_baoab_f1_b64",
    b"dpa4c_k3_spline_1te_baoab_f0_b96", b"dpa4c_k3_spline_1te_baoab_f1_b96",
    b"dpa4c_k3_spline_1te_baoab_f0_b128", b"dpa4c_k3_spline_1te_baoab_f1_b128",
    b"dpa4c_k3_spline_1te_baoab_f0_b128_x4",
    b"dpa4c_k1_spline_1te_b128_x4",
    b"dpa4c_k2_a32w6_e0", b"dpa4c_k2_a32w6_e1",
    b"dpa4c_k2_a16w6_e0", b"dpa4c_k2_a16w6_e1",
    b"dpa4c_k3_nogredj_spline_b128_x4",
    b"dpa4c_k3_nogredj_spline_b64_x2",
    b"dpa4c_k3_nogredj_spline_efv_v1_b128_x4",
    b"dpa4c_k4_baoab_unpack_f0_b128",
    b"dpa4c_k4_baoab_unpack_f1_b128",
    b"dpa4c_k4_efv_unpack_b128",
    b"dpa4c_k3_spline_1te_baoab_f0_b128_x4_v2",
    b"dpa4c_k2_t4x4_m8_e0", b"dpa4c_k2_t4x4_m8_e1",
    b"dpa4c_k2_t4x4_m16_e0", b"dpa4c_k2_t4x4_m16_e1",
    b"dpa4c_k2_t4x4_m32_e0", b"dpa4c_k2_t4x4_m32_e1",
    b"dpa4c_k2_astat_m8_e0", b"dpa4c_k2_astat_m8_e1",
    b"dpa4c_k2_astat_m16_e0", b"dpa4c_k2_astat_m16_e1",
    b"dpa4c_k2m_readout_fwd_b128",
    b"dpa4c_k2m_ep0_b128",
    b"dpa4c_k2m_ep1_b128",
    b"dpa4c_k2m_ep2_e0_b128", b"dpa4c_k2m_ep2_e1_b128",
    b"dpa4c_k2m_ep3_b128",
    b"dpa4c_k2m_ep4_b128",
    b"dpa4c_k2m_readout_bwd_b128",
    b"dpa4c_k1_half_spline_b128_x4_a16",
    b"dpa4c_k1_half_spline_b128_x4_a16_edr",
    b"dpa4c_k1_half_spline_b128_x4_a32",
    b"dpa4c_k1_half_spline_b128_x4_a32_edr",
    b"dpa4c_k3_half_spline_b128_x4",
    b"dpa4c_k3_half_spline_b64_x2",
    b"dpa4c_k3_half_spline_edr_b128_x4",
    b"dpa4c_k3_half_spline_edr_b64_x2",
    b"dpa4c_k3_half_spline_efv_v1_b128_x4",
    b"dpa4c_k3_opt_x4_efv_v0_b128", b"dpa4c_k3_opt_x4_efv_v1_b128",
    b"dpa4c_k3_opt_x4_baoab_f0_b128", b"dpa4c_k3_opt_x4_baoab_f1_b128",
    b"dpa4c_k3_opt_x2w2_efv_v0_b128", b"dpa4c_k3_opt_x2w2_efv_v1_b128",
    b"dpa4c_k3_opt_x2w2_baoab_f0_b128", b"dpa4c_k3_opt_x2w2_baoab_f1_b128",
    b"dpa4c_k2_ro_fwd_desc_b128",
    b"dpa4c_k2_ro_bwd_desc_b128",
    b"dpa4c_k2_wsoa_b2_e0", b"dpa4c_k2_wsoa_b2_e1",
    b"dpa4c_k2_wsoa_b4_e0", b"dpa4c_k2_wsoa_b4_e1",
    b"dpa4c_k2_fit_wsoa_b4_e0", b"dpa4c_k2_fit_wsoa_b4_e1",
    b"dpa4c_k2_fit_wsoa_b8_e0", b"dpa4c_k2_fit_wsoa_b8_e1",
    b"dpa4c_k2_astat8_v2_e0", b"dpa4c_k2_astat8_v2_e1",
    b"dpa4c_k2_fit_astat16_v2_e0", b"dpa4c_k2_fit_astat16_v2_e1",
    b"dpa4c_k1_opt_x4_b128",
    b"dpa4c_k1_opt_rev_x4_b128",
    b"dpa4c_k3_local_x4_v0_b128", b"dpa4c_k3_local_x4_v1_b128",
    b"dpa4c_k4_trans_efv_b128",
    b"dpa4c_k4_trans_baoab_f0_b128", b"dpa4c_k4_trans_baoab_f1_b128",
    b"dpa4c_k1_x4_rev_b128", b"dpa4c_k1_x4_rev_chk_b128",
    b"dpa4c_k1_x4_rev_ro_b128", b"dpa4c_k1_x4_rev_ro_chk_b128",
    b"dpa4c_k3_local_ro_x4_v0_b128", b"dpa4c_k3_local_ro_x4_v1_b128",
    b"dpa4c_k2_fit_wsoa_b4_u1_dslms_e0", b"dpa4c_k2_fit_wsoa_b4_u1_dslms_e1",
    b"dpa4c_k2_fit_wsoa_b4_u2_dslms_e0", b"dpa4c_k2_fit_wsoa_b4_u2_dslms_e1",
    b"dpa4c_k2_wsoa_b2_u4_e0", b"dpa4c_k2_wsoa_b2_u4_e1",
    b"dpa4c_k2_wsoa_b1_ilp2_e0", b"dpa4c_k2_wsoa_b1_ilp2_e1",
    b"dpa4c_k2_fit_wsoa_b2_e0", b"dpa4c_k2_fit_wsoa_b2_e1",
    b"dpa4c_k2_fit_smemw_m32_k24_e0", b"dpa4c_k2_fit_smemw_m32_k24_e1",
    b"dpa4c_k2_fit_smemw_m16_k32_e0", b"dpa4c_k2_fit_smemw_m16_k32_e1",
    b"dpa4c_k2_ro_fwd_simt_b64", b"dpa4c_k2_ro_bwd_simt_b64",
    b"dpa4c_k2_fit_wsoa_b8_dslms_e0", b"dpa4c_k2_fit_wsoa_b8_dslms_e1",
    b"dpa4c_k2_fit_wsoa_b4_64t_dslms_e0", b"dpa4c_k2_fit_wsoa_b4_64t_dslms_e1",
    b"dpa4c_k2_ro8_b4_e0", b"dpa4c_k2_ro8_b4_e1",
    b"dpa4c_k2_ro8_b4_lmsd0_e0", b"dpa4c_k2_ro8_b4_lmsd0_e1",
    b"dpa4c_k2_c3w_b8_e0", b"dpa4c_k2_c3w_b8_e1",
]
if e_type == 1:
    from audit_v7 import audit_units
    audit_units(objects, required)
missing = [s.decode() for s in required if s not in defined_syms]
missing_dyn = [s.decode() for s in required if s not in dynsym_defined]
if missing or missing_dyn:
    raise RuntimeError(
        f"Missing required defined ELF symbols in mubin: missing={missing}, missing_dynsym={missing_dyn} "
        f"(total defined syms={len(defined_syms)}, dynsym={len(dynsym_defined)})"
    )

print(
    f"[build_mubin] Verified ELF64 LE ET_DYN mubin: size={len(out_bytes)} B, "
    f"e_machine={out_machine}, {len(required)}/{len(required)} defined kernel symbols verified.",
    flush=True,
)

# Decode ELF64 SHT_NOTE (7) MTGPU MessagePack metadata & enforce zero register spill
def _mp_unpack(buf, pos):
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 0x100, pos
    if 0x80 <= b <= 0x8F:
        n = b & 0x0F
        d = {}
        for _ in range(n):
            k, pos = _mp_unpack(buf, pos)
            v, pos = _mp_unpack(buf, pos)
            d[k] = v
        return d, pos
    if 0x90 <= b <= 0x9F:
        n = b & 0x0F
        arr = []
        for _ in range(n):
            v, pos = _mp_unpack(buf, pos)
            arr.append(v)
        return arr, pos
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        return buf[pos : pos + n].decode("utf-8", errors="replace"), pos + n
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b in (0xC4, 0xC5, 0xC6):
        fmt = {0xC4: ">B", 0xC5: ">H", 0xC6: ">I"}[b]
        sz = struct.calcsize(fmt)
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += sz
        return buf[pos : pos + n], pos + n
    if b == 0xCA:
        return struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        return struct.unpack_from(">d", buf, pos)[0], pos + 8
    if b in (0xCC, 0xCD, 0xCE, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3):
        fmt = {0xCC: ">B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q", 0xD0: ">b", 0xD1: ">h", 0xD2: ">i", 0xD3: ">q"}[b]
        sz = struct.calcsize(fmt)
        return struct.unpack_from(fmt, buf, pos)[0], pos + sz
    if b in (0xD9, 0xDA, 0xDB):
        fmt = {0xD9: ">B", 0xDA: ">H", 0xDB: ">I"}[b]
        sz = struct.calcsize(fmt)
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += sz
        return buf[pos : pos + n].decode("utf-8", errors="replace"), pos + n
    if b in (0xDC, 0xDD):
        fmt = ">H" if b == 0xDC else ">I"
        sz = struct.calcsize(fmt)
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += sz
        arr = []
        for _ in range(n):
            v, pos = _mp_unpack(buf, pos)
            arr.append(v)
        return arr, pos
    if b in (0xDE, 0xDF):
        fmt = ">H" if b == 0xDE else ">I"
        sz = struct.calcsize(fmt)
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += sz
        d = {}
        for _ in range(n):
            k, pos = _mp_unpack(buf, pos)
            v, pos = _mp_unpack(buf, pos)
            d[k] = v
        return d, pos
    raise ValueError(f"Unsupported msgpack tag 0x{b:02x} at offset {pos - 1}")

note_kernels = {}
for sh_type, sh_offset, sh_size, _, _ in sections:
    if sh_type != 7 or sh_offset + sh_size > len(out_bytes):  # SHT_NOTE
        continue
    p = sh_offset
    end_note = sh_offset + sh_size
    while p + 12 <= end_note:
        namesz, descsz, ntype = struct.unpack_from("<III", out_bytes, p)
        p += 12
        name_end = p + ((namesz + 3) & ~3)
        desc_start = name_end
        desc_end = desc_start + descsz
        p = desc_start + ((descsz + 3) & ~3)
        if desc_end > end_note:
            break
        if descsz == 0:
            continue
        try:
            meta, _ = _mp_unpack(out_bytes[desc_start:desc_end], 0)
        except Exception:
            continue
        if isinstance(meta, dict):
            for klist_key in ("mtgpu.kernels", "amdhsa.kernels", "kernels"):
                klist = meta.get(klist_key)
                if isinstance(klist, list):
                    for krec in klist:
                        if isinstance(krec, dict) and ".name" in krec:
                            kname = str(krec[".name"])
                            if kname in note_kernels:
                                raise RuntimeError(f"Duplicate ELF .note metadata record for kernel: {kname}")
                            note_kernels[kname] = krec

if note_kernels:
    print("[build_mubin] === ELF .note MTGPU METADATA AUDIT ===", flush=True)
    missing_meta = []
    nonzero_priv = []
    bad_arch = []
    bad_arg = []
    for sym_b in required:
        sym = sym_b.decode()
        rec = note_kernels.get(sym)
        if rec is None:
            missing_meta.append(sym)
            continue
        treg = rec.get(".temp_reg_count")
        has_pm = ".private_memory_size" in rec
        has_ps = ".private_segment_fixed_size" in rec
        if has_pm and has_ps and rec[".private_memory_size"] != rec[".private_segment_fixed_size"]:
            priv = ("contradictory", rec[".private_memory_size"], rec[".private_segment_fixed_size"])
        elif has_pm:
            priv = rec[".private_memory_size"]
        else:
            priv = None
        lds = rec.get(".local_memory_size", rec.get(".shared_memory_size", rec.get(".group_segment_fixed_size", "?")))
        arch_id = rec.get(".arch_id")
        if type(arch_id) is not int or arch_id != 310:
            bad_arch.append((sym, arch_id))
        if type(treg) is not int or treg <= 0:
            bad_arg.append((sym, f"missing_treg:{treg}"))
        if sym.startswith("dpa4c_k12_"):
            exp_sizes = [8] * 7 + [4] * 7
        elif sym in ("dpa4c_k1_x4_rev_ro_b128", "dpa4c_k1_x4_rev_ro_chk_b128"):
            exp_sizes = [8] * 8 + [4] * 6
        elif sym in ("dpa4c_k1_opt_rev_x4_b128", "dpa4c_k1_x4_rev_b128", "dpa4c_k1_x4_rev_chk_b128"):
            exp_sizes = [8] * 8 + [4] * 4
        elif sym.startswith("dpa4c_k1_"):
            exp_sizes = [8] * 7 + [4] * 4
        elif sym.startswith("dpa4c_k2_"):
            exp_sizes = [8] * 2 + [4] * 5
        elif sym == "dpa4c_k2m_readout_fwd_b128":
            exp_sizes = [8] * 3 + [4] * 3
        elif sym == "dpa4c_k2m_ep0_b128":
            exp_sizes = [8] * 5 + [4] * 2
        elif sym in ("dpa4c_k2m_ep1_b128", "dpa4c_k2m_ep3_b128"):
            exp_sizes = [8] * 5 + [4] * 1
        elif sym.startswith("dpa4c_k2m_ep2_"):
            exp_sizes = [8] * 5 + [4] * 3
        elif sym == "dpa4c_k2m_ep4_b128":
            exp_sizes = [8] * 3 + [4] * 1
        elif sym == "dpa4c_k2m_readout_bwd_b128":
            exp_sizes = [8] * 3 + [4] * 1
        elif sym.startswith("dpa4c_k3_") and "_baoab_" in sym:
            exp_sizes = [8] * 17 + [4] * 7
        elif sym.startswith("dpa4c_k3_"):
            exp_sizes = [8] * 5 + [4] * 4
        elif sym == "dpa4c_k4_reduce_ev":
            exp_sizes = [8] * 3 + [4] * 3
        elif sym.startswith("dpa4c_k4_baoab_unpack_"):
            exp_sizes = [8] * 15 + [4] * 4
        elif sym == "dpa4c_k4_efv_unpack_b128":
            exp_sizes = [8] * 2 + [4] * 1
        elif sym == "dpa4c_k4_trans_efv_b128":
            exp_sizes = [8] * 2 + [4] * 2
        elif sym.startswith("dpa4c_k4_trans_baoab_"):
            exp_sizes = [8] * 15 + [4] * 5
        else:
            exp_sizes = None
        karg = rec.get(".kernarg_segment_size")
        args_list = rec.get(".args")
        if isinstance(args_list, list):
            off_bytes = 0
            first_off_dw = None
            prev_end_dw = None
            arg_sizes = []
            args_ok = True
            for a in args_list:
                if not isinstance(a, dict):
                    args_ok = False
                    break
                if a.get(".kind") == 18:
                    ab = a.get(".argBase")
                    if not isinstance(ab, dict):
                        args_ok = False
                        break
                    sz = ab.get(".size")
                    al = ab.get(".align")
                    off_dw = ab.get(".offset")
                    if (
                        type(sz) is not int or sz <= 0
                        or type(al) is not int or al <= 0 or (al & (al - 1)) != 0
                        or type(off_dw) is not int or off_dw < 0
                    ):
                        args_ok = False
                        break
                    if exp_sizes is not None and al != sz:
                        args_ok = False
                        break
                    sz_dw = (sz + 3) // 4
                    if prev_end_dw is None:
                        first_off_dw = off_dw
                        if (off_dw * 4) % al != 0:
                            args_ok = False
                            break
                    else:
                        if off_dw != prev_end_dw:
                            args_ok = False
                            break
                    prev_end_dw = off_dw + sz_dw
                    arg_sizes.append(sz)
                    off_bytes = ((off_bytes + al - 1) // al) * al + sz
            span_bytes = ((prev_end_dw - first_off_dw) * 4) if (first_off_dw is not None and prev_end_dw is not None) else 0
            if not args_ok or span_bytes != off_bytes or (exp_sizes is not None and arg_sizes != exp_sizes):
                karg = None
            elif type(karg) is not int:
                karg = off_bytes
            elif karg != off_bytes:
                karg = None
        elif exp_sizes is not None or type(karg) is not int:
            karg = None
        if type(karg) is not int or karg <= 0 or karg > 164:
            bad_arg.append((sym, karg))
        print(
            f"  {sym:30s} | treg={str(treg):>4s} | priv={str(priv):>4s} B | lds={str(lds):>6s} B | arg={str(karg):>4s} B",
            flush=True,
        )
        if type(priv) is not int or priv != 0:
            nonzero_priv.append((sym, priv))
    if missing_meta:
        raise RuntimeError(f"ELF .note metadata missing required kernels: {missing_meta}")
    if bad_arch:
        raise RuntimeError(f"ELF .note metadata unexpected .arch_id (expected 310 for mp_31): {bad_arch}")
    if bad_arg:
        raise RuntimeError(f"FAIL-CLOSED: kernel argument payload out of bounds (expected 1..164 B): {bad_arg}")
    if nonzero_priv:
        raise RuntimeError(f"FAIL-CLOSED: nonzero private_memory_size (register spill) detected: {nonzero_priv}")
    else:
        print(
            f"[build_mubin] Verified ELF .note metadata: {len(required)}/{len(required)} kernels, 0 B private memory (0 spills), all arg <= 164 B.",
            flush=True,
        )
else:
    raise RuntimeError("FAIL-CLOSED: ELF .note MTGPU kernel metadata not found in linked .mubin")
PYEOF
}

MR_FLAGS=()
if [[ "$MAXREG" -gt 0 ]]; then
  MR_FLAGS=("-mllvm" "-mtgpu-maxregcnt=$MAXREG")
fi

BASE_MCC_FLAGS=(
  "-O3"
  "-std=c++17"
  "-x" "musa"
  "--musa-device-only"
  "--offload-arch=mp_31"
  "--musa-path=$MUSA_ROOT"
  "-fno-fast-math"
  "-DDPA4C_DEVICE_ONLY"
)

OPT_LLVM_FLAGS=("-mllvm" "-mtgpu-load-store-opt" "-mllvm" "-mtgpu-if-convert")

WIN_FLAGS=()
BUILT_OK=0
GROUP_COUNT=16
TMP_MUBIN="$TMP_WORK/dpa4c_kernels.mubin"

PUBLISH_ASM=0
try_compile_variant() {
  local label="$1"; shift
  local group stem
  local -a objects=()
  rm -f "$TMP_MUBIN"
  echo "[build_mubin] Trying $GROUP_COUNT device units ($label, mp_31, LSO=true)..."
  for ((group=1; group<=GROUP_COUNT; ++group)); do
    stem="$TMP_WORK/unit_$group"
    if ! run_mcc "$@" -DDPA4C_GROUP="$group" -mllvm -print-after=mtgpu-linear-scan-fence-setting \
        -c "$MU_SRC" -o "$stem.o" 2>"$stem.mir"; then
      cp "$stem.mir" "$TMP_WORK/mcc.err"
      return 1
    fi
    objects+=("$stem.o")
  done
  if link_and_verify_mubin "${objects[0]}" "$TMP_MUBIN" "${objects[@]:1}" 2>"$TMP_WORK/mcc.err"; then
    WIN_FLAGS=("$@")
    BUILT_OK=1
    return 0
  fi
  echo "[build_mubin] Variant '$label' failed (first 25 lines):" >&2
  head -n 25 "$TMP_WORK/mcc.err" >&2 || true
  return 1
}

build_v6() {
# Attempt 1: Native -fgpu-rdc separate device compilation + mtgpu LLVM opts (exact MUSA 5.2.0 recipe -> fastest)
try_compile_variant "native+rdc+opt" "${BASE_MCC_FLAGS[@]}" "-fgpu-rdc" "${SYS_INC_FLAGS[@]}" "${OPT_LLVM_FLAGS[@]}" "${MR_FLAGS[@]}" || true

# Attempt 2: If minimal runtime lacks /usr/include/c++, retry with minimal C++ + glibc bits/* shim (rdc first!)
if [[ "$BUILT_OK" -eq 0 ]] && grep -Eiq "file not found|cmath|cstdlib|new|limits|type_traits|cstdint" "$TMP_WORK/mcc.err"; then
  echo "[build_mubin] Detected missing host C++ headers; retrying with minimal device-only cxx_shim..."
  SHIM_DIR="$TMP_WORK/cxx_shim"
  create_cxx_shim "$SHIM_DIR"

  # Auto-stub any remaining unused glibc bits/*.h missing from T4-r4's trimmed C sysroot (max 8 rounds)
  for _shim_round in 1 2 3 4 5 6 7 8; do
    if try_compile_variant "shim+rdc+opt(r${_shim_round})" "${BASE_MCC_FLAGS[@]}" "-fgpu-rdc" "${SYS_INC_FLAGS[@]}" "-isystem" "$SHIM_DIR" "${OPT_LLVM_FLAGS[@]}" "${MR_FLAGS[@]}"; then
      break
    fi
    MISSING_BITS="$(python3 - "$TMP_WORK/mcc.err" <<'PYEOF'
import re, sys
from pathlib import Path
txt = Path(sys.argv[1]).read_text(encoding="utf-8", errors="ignore")
m = re.search(r"fatal error:\s*'((?:bits|sys)/[A-Za-z0-9_./-]+\.h)'\s+file not found", txt)
print(m.group(1) if m and ".." not in m.group(1) else "")
PYEOF
)"
    if [[ -n "$MISSING_BITS" && ! -f "$SHIM_DIR/$MISSING_BITS" ]]; then
      echo "[build_mubin] Auto-stubbing missing trimmed-sysroot header: $MISSING_BITS"
      mkdir -p "$SHIM_DIR/$(dirname "$MISSING_BITS")"
      printf '/* auto-stub for trimmed sysroot header %s */\n' "$MISSING_BITS" >"$SHIM_DIR/$MISSING_BITS"
      continue
    fi
    break
  done

fi
if [[ "$BUILT_OK" -eq 0 ]]; then
  echo "[build_mubin] ERROR: all mcc device-only compilation attempts failed. Last stderr:" >&2
  cat "$TMP_WORK/mcc.err" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Step 4: Emit optional assembly audit listing (`dpa4c_kernels.s`) before publication
# ---------------------------------------------------------------------------
if [[ "${DPA4C_SKIP_V6_ASM:-0}" == 1 ]]; then return 0; fi
TMP_ASM="$TMP_WORK/dpa4c_kernels.s"
emit_assembly() {
  local group
  for ((group=1; group<=GROUP_COUNT; ++group)); do
    run_mcc "${WIN_FLAGS[@]}" -DDPA4C_GROUP="$group" -S "$MU_SRC" -o "$TMP_WORK/unit.s" || return 1
    cat "$TMP_WORK/unit.s" || return 1
  done
}
if emit_assembly >"$TMP_ASM" 2>"$TMP_WORK/asm.err"; then
  echo "[build_mubin] === MTGPU mp_31 ASM AUDIT ==="
  python3 - "$TMP_ASM" <<'PYEOF' || true
import re, sys
from pathlib import Path

txt = Path(sys.argv[1]).read_text(encoding="utf-8", errors="ignore")
cur = None
stats = {}
for line in txt.splitlines():
    m = re.match(r"^\s*\.globl\s+(dpa4c_[A-Za-z0-9_]+)", line)
    if m:
        cur = m.group(1)
        stats.setdefault(cur, {"regs": "?", "priv": "?", "priv_val": None, "ld128": 0, "st128": 0, "fake": 0, "shfl": 0, "bst4": 0, "b512": 0})
        continue
    if cur is None:
        continue
    if "temp_reg_count" in line:
        stats[cur]["regs"] = line.strip()
    elif "private_memory_size" in line:
        stats[cur]["priv"] = line.strip()
        pm = re.search(r"(\d+)", line)
        if pm:
            stats[cur]["priv_val"] = int(pm.group(1))
    if "LSU.LD.B128" in line:
        stats[cur]["ld128"] += 1
    if "LSU.ST.B128" in line:
        stats[cur]["st128"] += 1
    if ".fake" in line:
        stats[cur]["fake"] += 1
    if "SHFL" in line.upper():
        stats[cur]["shfl"] += 1
    if "BST4" in line.upper():
        stats[cur]["bst4"] += 1
    if "B512" in line.upper():
        stats[cur]["b512"] += 1

nonzero_priv = []
hazards = []
for name, st in stats.items():
    if st["priv_val"] is not None and st["priv_val"] > 0:
        nonzero_priv.append((name, st["priv_val"]))
    if st["bst4"] > 0 or st["b512"] > 0 or st["fake"] > 0:
        hazards.append((name, st["bst4"], st["b512"], st["fake"]))
    print(
        f"  {name:34s} | {st['regs']} | {st['priv']} | "
        f"LD128={st['ld128']} ST128={st['st128']} SHFL={st['shfl']} BST4={st['bst4']} B512={st['b512']} FAKE={st['fake']}",
        flush=True,
    )
print(f"[build_mubin] ASM kernels audited: {len(stats)}/220, nonzero_private_memory={nonzero_priv}, hazards(bst4,b512,fake)={hazards}", flush=True)
PYEOF
  ASM_BYTES="$(wc -c < "$TMP_ASM")"
  if [[ "$ASM_BYTES" -le 1800000 ]]; then
    PUBLISH_ASM=1
  else
    echo "[build_mubin] Note: dpa4c_kernels.s (${ASM_BYTES} B > 1.8 MB) not persisted."
  fi
else
  echo "[build_mubin] Warning: -S asm dump failed (non-fatal):" >&2
  head -n 10 "$TMP_WORK/asm.err" >&2 || true
fi

}

# Never publish a pre-Gate-1 image under the hash of the certified source.
reuse_v6() {
  python3 - "$1" "$MU_SRC" "$MAXREG" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
image, source = map(Path, sys.argv[1:3])
meta = json.loads(image.with_name("build_manifest.json").read_bytes())
if not (meta.get("abi_version") in (2622, 2681, 2682, 2685, 2686, 2687, 2688, 2689, 2690, 2691, 2700, 2701, 2702, 2703, 2704, 2705, 2706, 2707, 2708, 2709, 2710) and meta.get("arch") == "mp_31"
        and meta.get("desc_count") == 43 and meta.get("zero_spill_verified") is True
        and meta.get("lso") is True and meta.get("mir_verified") is True
        and meta.get("maxregcnt") == int(sys.argv[3])
        and meta.get("dpa4c_kernels_mu_sha256") == hashlib.sha256(source.read_bytes()).hexdigest()
        and meta.get("dpa4c_kernels_mubin_sha256") == hashlib.sha256(image.read_bytes()).hexdigest()):
    raise SystemExit("v6 manifest does not certify this source and binary")
PYEOF
}

if ((V7_ONLY)); then
  if [[ -z "$REUSE_V6" && -f "$OUT_MUBIN" ]]; then REUSE_V6="$OUT_MUBIN"; fi
  if [[ -n "$REUSE_V6" ]]; then
    if ! reuse_v6 "$REUSE_V6"; then
      echo "[build_mubin] v6 reuse rejected. Full build required." >&2
      exit 42
    fi
    link_and_verify_mubin "$REUSE_V6" "$TMP_MUBIN"
    WIN_FLAGS=("verified v6 reuse")
  fi
else
  build_v6
fi

# Compile the thirteen companion TUs in parallel. Only scheduled MIR from the
# actual linked objects is eligible for the audit.
V7_FLAGS=("${BASE_MCC_FLAGS[@]}" -fgpu-rdc -Wno-pass-failed -Wno-unused-command-line-argument
          "${SYS_INC_FLAGS[@]}" "${OPT_LLVM_FLAGS[@]}"
          -mllvm -print-after=mtgpu-linear-scan-fence-setting)
V7_NOIFC_FLAGS=("${BASE_MCC_FLAGS[@]}" -fgpu-rdc -Wno-pass-failed -Wno-unused-command-line-argument
                "${SYS_INC_FLAGS[@]}" -mllvm -mtgpu-load-store-opt
                -mllvm -print-after=mtgpu-linear-scan-fence-setting)
if [[ -d "$TMP_WORK/cxx_shim" ]]; then
  V7_FLAGS+=(-isystem "$TMP_WORK/cxx_shim")
  V7_NOIFC_FLAGS+=(-isystem "$TMP_WORK/cxx_shim")
fi

_v7_fail() {
  local stem="$1" stage="$2" log="${3:-}"
  {
    echo "=== V7 UNIT FAIL: $(basename "$stem") stage=$stage ==="
    if [[ -n "$log" && -f "$log" ]]; then tail -n 45 "$log"; fi
  } > "$TMP_WORK/v7_fail_$(basename "$stem").txt"
  cat "$TMP_WORK/v7_fail_$(basename "$stem").txt" >&2
  return 1
}

compile_v7_group() {
  local group="$1" stem="$TMP_WORK/v7_g$1" flags="$TMP_WORK/v7_stride_flags_g$1"
  local source="$V7_SRC"
  if ((group == 5)); then source="$V10_SRC"; fi
  # Group 6 fixes the per-kernel B256 schedules in source. Audit its first successful
  # object directly so the C128 pair fences never inherit a TU-wide stride retry.
  if ((group == 6)); then source="$W19_SRC"; fi
  if ((group == 7)); then source="$W22_SRC"; fi
  if ((group == 8 || group == 9 || group == 10)); then source="$V11_SRC"; fi
  if ((group == 11 || group == 12)); then source="$W29_SRC"; fi
  if ((group == 13)); then source="$K2V14_SRC"; fi
  if ((group == 14)); then source="$LTIER_SRC"; fi
  # Group 11 shares moments, readout and kick helpers with groups 9/10.
  # Keep their translation-unit flags identical. WSK4 scopes its own FP32 layers.
  local -a shim=() stride=() extra=()
  if ((group == 8)); then extra=(-ffp-contract=off); fi
  if [[ -n "${DPA4C_V7_GROUP_LLVM_PREFIX:-}" && -f "${DPA4C_V7_GROUP_LLVM_PREFIX}_g${group}" ]]; then
    local -a gflags=()
    mapfile -t gflags < "${DPA4C_V7_GROUP_LLVM_PREFIX}_g${group}"
    extra+=("${gflags[@]}")
  elif [[ -n "${DPA4C_V7_EXTRA_LLVM:-}" ]]; then
    local -a gflags=()
    read -r -a gflags <<< "$DPA4C_V7_EXTRA_LLVM"
    extra+=("${gflags[@]}")
  fi
  local -a cflags=("${V7_FLAGS[@]}")
  if ((group == 13 || group == 14)); then cflags=("${V7_NOIFC_FLAGS[@]}"); fi
  for attempt in 1 2 3 4; do
    if run_mcc "${cflags[@]}" "${extra[@]}" -I"$TMP_WORK" "${shim[@]}" "${stride[@]}" -DV7_GROUP="$group" \
        -c "$source" -o "$stem.o" 2>"$stem.mir"; then
      if (((group == 1 || group == 3 || group == 4 || group == 5) && ${#stride[@]} == 0)); then
        # Retry only the affected K3 or fused spline readers with opaque unit stride.
        python3 -B - "$SCRIPT_DIR/audit_v7.py" "$stem.mir" > "$flags" <<'PYEOF' || { _v7_fail "$stem" "stride_check" "$stem.mir"; return 1; }
import contextlib, importlib.util, io, re, sys
from pathlib import Path
sys.stdout.reconfigure(newline="\n")
spec = importlib.util.spec_from_file_location("audit_v7", sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
text = Path(sys.argv[2]).read_text(errors="strict")
k3 = ns12 = False
for name, body, _ in re.findall(r"# Machine code for function ([^:\s]+):(.*?)# End machine code for function (\S+)\.", text, re.S):
    if name.endswith("_ConstCalcProg"):
        continue
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mod.check_loads(name, body)
    except RuntimeError as exc:
        if "B256" in str(exc):
            if re.match(r"^v(?:7|10)_k3_.*_(?:v|f)[01]$", name): k3 = True
            if re.match(r"^v7_k12_(?:ns12_|owner_ns6_).*_e[01]$", name): ns12 = True
if k3: print("-DV7_K3_STRIDED=1")
# Group 1 must keep the unstrided SN6 schedule. Any unsafe load fails the final audit.
if ns12: print("-DV7_NS12_STRIDED=1")
PYEOF
        mapfile -t stride < "$flags"
        if ((${#stride[@]})); then
          echo "[build_mubin] Retrying with runtime unit stride to prevent unsafe LSU_LD_B256: ${stride[*]}"
          continue
        fi
      fi
      return 0
    fi
    if grep -q 'file not found' "$stem.mir" && [[ ! -d "$stem.shim" ]]; then
      create_cxx_shim "$stem.shim"
      shim=(-isystem "$stem.shim")
    else
      break
    fi
  done
  _v7_fail "$stem" "group_mcc" "$stem.mir"
  return 1
}

compile_stier_unit() {
  local unit="$1" stem="$TMP_WORK/stier_$1"
  local -a shim=() extra=() llc_extra=()
  local m4b_cap="" restarts=12
  case "$unit" in
    1) m4b_cap=128; restarts=16; llc_extra=(-misched=mtgpu-max-ilp) ;;
    2) m4b_cap=96; llc_extra=(-misched=mtgpu-max-ilp) ;;
    3) m4b_cap=80 ;;
    4) extra=(-mllvm -mtgpu-maxregcnt=80) ;;
    5) m4b_cap=104; restarts=16 ;;
    6) m4b_cap=112; llc_extra=(-disable-machine-licm -disable-postra-machine-licm -misched=mtgpu-max-ilp) ;;
  esac
  if [[ -n "$m4b_cap" ]]; then
    local -a ll_flags=("${BASE_MCC_FLAGS[@]}" -fgpu-rdc -Wno-pass-failed -Wno-unused-command-line-argument
                       "${SYS_INC_FLAGS[@]}" -I"$TMP_WORK")
    if [[ -d "$TMP_WORK/cxx_shim" ]]; then ll_flags+=(-isystem "$TMP_WORK/cxx_shim"); fi
    local ir_ok=0
    for attempt in 1 2 3 4; do
      if run_mcc "${ll_flags[@]}" "${shim[@]}" -DV7_GROUP=15 -DSTIER_UNIT="$unit" \
          -S -emit-llvm "$STIER_SRC" -o "$stem.ll" 2>"$stem.ll.err"; then
        ir_ok=1
        break
      fi
      if grep -q 'file not found' "$stem.ll.err" && [[ ! -d "$stem.shim" ]]; then
        create_cxx_shim "$stem.shim"
        shim=(-isystem "$stem.shim")
      else
        break
      fi
    done
    if ((ir_ok == 0)); then
      _v7_fail "$stem" "stier_ll" "$stem.ll.err"
      return 1
    fi
    local -a llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 -fp-contract=fast -mtgpu-load-store-opt -mtgpu-if-convert "${llc_extra[@]}")
    {
      run_llc "${llc_flags[@]}" -filetype=obj "$stem.ll" -o "$stem.ref.o" &&
      run_llc "${llc_flags[@]}" -stop-after=postmisched "$stem.ll" -o "$stem.pre.mir" &&
      PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" recolor \
        "$stem.pre.mir" "$stem.id.verified" --profile infer-g15 --max-treg "$m4b_cap" \
        --mode identity --llc-out "$stem.id.mir" --stats-json "$stem.id.json" \
        --restarts 1 --hot-weight 10 --seed 310 --align exact &&
      PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" verify \
        "$stem.pre.mir" "$stem.id.verified" --profile infer-g15 --max-treg "$m4b_cap" \
        --llc-in "$stem.id.mir" --stats-json "$stem.idv.json" &&
      run_llc "${llc_flags[@]}" -verify-machineinstrs \
        -x mir -start-after=postmisched -filetype=obj "$stem.id.mir" -o "$stem.id.o" &&
      PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" recolor \
        "$stem.pre.mir" "$stem.web.verified" --profile infer-g15 --max-treg "$m4b_cap" \
        --mode web --llc-out "$stem.web.mir" --stats-json "$stem.web.json" \
        --restarts "$restarts" --hot-weight 10 --seed 310 --align exact &&
      PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" verify \
        "$stem.pre.mir" "$stem.web.verified" --profile infer-g15 --max-treg "$m4b_cap" \
        --llc-in "$stem.web.mir" --stats-json "$stem.webv.json" &&
      run_llc "${llc_flags[@]}" -verify-machineinstrs -print-after=mtgpu-linear-scan-fence-setting \
        -x mir -start-after=postmisched -filetype=obj "$stem.web.mir" -o "$stem.web.o" 2>"$stem.mir" &&
      PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" merge-note \
        "$stem.ref.o" "$stem.web.o" "$stem.o" --profile infer-g15 --max-treg "$m4b_cap" \
        --source-mir "$stem.pre.mir" --verified-mir "$stem.web.verified" --llc-in "$stem.web.mir" \
        --post-mir "$stem.mir" --reference-replay "$stem.id.o" --stats-json "$stem.merge.json" &&
      run_lld --no-undefined -shared "$stem.o" -o "$stem.mubin" &&
      PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" audit \
        "$stem.mubin" --kind linked --object "$stem.o" --profile infer-g15 --max-treg "$m4b_cap" \
        --stats-json "$stem.aud_link.json" &&
      PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" audit \
        "$stem.mir" --kind scheduled --profile infer-g15 --max-treg "$m4b_cap" \
        --stats-json "$stem.aud_sched.json"
    } 2>"$stem.err" || {
      _v7_fail "$stem" "stier_m4b" "$stem.err"
      return 1
    }
    return 0
  fi
  for attempt in 1 2 3 4; do
    if run_mcc "${V7_FLAGS[@]}" "${extra[@]}" -I"$TMP_WORK" "${shim[@]}" -DV7_GROUP=15 -DSTIER_UNIT="$unit" \
        -c "$STIER_SRC" -o "$stem.o" 2>"$stem.mir"; then
      return 0
    fi
    if grep -q 'file not found' "$stem.mir" && [[ ! -d "$stem.shim" ]]; then
      create_cxx_shim "$stem.shim"
      shim=(-isystem "$stem.shim")
    else
      break
    fi
  done
  _v7_fail "$stem" "stier_mcc" "$stem.mir"
  return 1
}

compile_v7_raw_unit() {
  local stem="$1" source="$2" group="$3" use_ifc="$4" use_ilp="$5" use_nolicm="$6"; shift 6
  local -a defs=("$@") shim=() cflags=("${V7_NOIFC_FLAGS[@]}") extra=()
  if ((use_ifc)); then cflags=("${V7_FLAGS[@]}"); fi
  if ((use_ilp)); then extra+=(-mllvm -misched=mtgpu-max-ilp); fi
  if ((use_nolicm)); then extra+=(-mllvm -disable-machine-licm -mllvm -disable-postra-machine-licm); fi
  for attempt in 1 2 3 4; do
    if run_mcc "${cflags[@]}" "${extra[@]}" -I"$SCRIPT_DIR" -I"$TMP_WORK" "${shim[@]}" \
        -DV7_GROUP="$group" "${defs[@]}" -c "$source" -o "$stem.o" 2>"$stem.mir"; then
      return 0
    fi
    if grep -q 'file not found' "$stem.mir" && [[ ! -d "$stem.shim" ]]; then
      create_cxx_shim "$stem.shim"
      shim=(-isystem "$stem.shim")
    else
      break
    fi
  done
  _v7_fail "$stem" "raw_mcc" "$stem.mir"
}

compile_v7_astray_unit() {
  local stem="$1" source="$2" group="$3" use_ifc="$4" use_ilp="$5" use_nolicm="$6" profile="$7" max_treg="$8" restarts="$9" hot_weight="${10}"; shift 10
  local -a defs=("$@") shim=()
  local -a ll_flags=("${BASE_MCC_FLAGS[@]}" -fgpu-rdc -Wno-pass-failed -Wno-unused-command-line-argument
                     "${SYS_INC_FLAGS[@]}" -I"$SCRIPT_DIR" -I"$TMP_WORK")
  if [[ -d "$TMP_WORK/cxx_shim" ]]; then ll_flags+=(-isystem "$TMP_WORK/cxx_shim"); fi
  local ll_ok=0
  for attempt in 1 2 3 4; do
    if run_mcc "${ll_flags[@]}" "${shim[@]}" -DV7_GROUP="$group" "${defs[@]}" \
        -S -emit-llvm "$source" -o "$stem.ll" 2>"$stem.ll.err"; then
      ll_ok=1
      break
    fi
    if grep -q 'file not found' "$stem.ll.err" && [[ ! -d "$stem.shim" ]]; then
      create_cxx_shim "$stem.shim"
      shim=(-isystem "$stem.shim")
    else
      break
    fi
  done
  if (( ! ll_ok )); then _v7_fail "$stem" "ll" "$stem.ll.err"; return 1; fi
  local -a llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 -fp-contract=fast
                      -memdep-block-scan-limit=1000 -mtgpu-relocatable-device-code=true
                      -mtgpu-load-store-opt=true)
  if ((use_ifc)); then llc_flags+=(-mtgpu-if-convert); fi
  if ((use_ilp)); then llc_flags+=(-misched=mtgpu-max-ilp); fi
  if ((use_nolicm)); then llc_flags+=(-disable-machine-licm -disable-postra-machine-licm); fi
  run_llc "${llc_flags[@]}" -filetype=obj "$stem.ll" -o "$stem.ref.o" 2>"$stem.ref.err" || { _v7_fail "$stem" "ref_o" "$stem.ref.err"; return 1; }
  run_llc "${llc_flags[@]}" -stop-after=postmisched "$stem.ll" -o "$stem.pre.mir" 2>"$stem.pre.err" || { _v7_fail "$stem" "pre_mir" "$stem.pre.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" recolor "$stem.pre.mir" "$stem.id.verified" \
    --profile "$profile" --max-treg "$max_treg" --mode identity \
    --llc-out "$stem.id.mir" --align exact 2>"$stem.id_rec.err" || { _v7_fail "$stem" "id_recolor" "$stem.id_rec.err"; return 1; }
  run_llc "${llc_flags[@]}" -verify-machineinstrs -x mir -start-after=postmisched \
    -filetype=obj "$stem.id.mir" -o "$stem.id.o" 2>"$stem.id.err" || { _v7_fail "$stem" "id_llc" "$stem.id.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" recolor "$stem.pre.mir" "$stem.web.verified" \
    --profile "$profile" --max-treg "$max_treg" --mode web \
    --llc-out "$stem.web.mir" --stats-json "$stem.ay.json" \
    --restarts "$restarts" --hot-weight "$hot_weight" --seed 310 --align exact 2>"$stem.web_rec.err" || { _v7_fail "$stem" "web_recolor" "$stem.web_rec.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" verify "$stem.pre.mir" "$stem.web.verified" \
    --profile "$profile" --max-treg "$max_treg" --llc-in "$stem.web.mir" 2>"$stem.ver.err" || { _v7_fail "$stem" "verify" "$stem.ver.err"; return 1; }
  run_llc "${llc_flags[@]}" -verify-machineinstrs -print-after=mtgpu-linear-scan-fence-setting \
    -x mir -start-after=postmisched -filetype=obj "$stem.web.mir" -o "$stem.web.o" 2>"$stem.mir" || { _v7_fail "$stem" "web_llc" "$stem.mir"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" merge-note "$stem.ref.o" "$stem.web.o" "$stem.o" \
    --profile "$profile" --max-treg "$max_treg" \
    --source-mir "$stem.pre.mir" --verified-mir "$stem.web.verified" \
    --llc-in "$stem.web.mir" --post-mir "$stem.mir" --reference-replay "$stem.id.o" 2>"$stem.merge.err" || { _v7_fail "$stem" "merge_note" "$stem.merge.err"; return 1; }
  run_lld --no-undefined -shared "$stem.o" -o "$stem.check.mubin" 2>"$stem.lld.err" || { _v7_fail "$stem" "lld" "$stem.lld.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" audit "$stem.check.mubin" \
    --kind linked --object "$stem.o" --profile "$profile" --max-treg "$max_treg" 2>"$stem.aud.err" || { _v7_fail "$stem" "audit" "$stem.aud.err"; return 1; }
}

compile_g13_unit() {
  local unit="$1" use_ifc="$2" use_ilp="$3" use_nolicm="$4" use_ay="$5" max_treg="$6" restarts="$7" hot_weight="$8" strict_fp="${9:-0}"
  local stem="$TMP_WORK/v7_g13_u${unit}"
  local -a shim=()
  local -a ll_flags=("${BASE_MCC_FLAGS[@]}" -fgpu-rdc -Wno-pass-failed -Wno-unused-command-line-argument
                     "${SYS_INC_FLAGS[@]}" -I"$SCRIPT_DIR" -I"$TMP_WORK")
  if ((strict_fp)); then ll_flags+=(-ffp-contract=off -fno-vectorize -fno-slp-vectorize); fi
  if [[ -d "$TMP_WORK/cxx_shim" ]]; then ll_flags+=(-isystem "$TMP_WORK/cxx_shim"); fi
  local ll_ok=0
  for attempt in 1 2 3 4; do
    if run_mcc "${ll_flags[@]}" "${shim[@]}" -DV7_GROUP=13 -DDPA4C_G13_UNIT="$unit" \
        -S -emit-llvm "$K2V14_SRC" -o "$stem.ll" 2>"$stem.ll.err"; then
      ll_ok=1
      break
    fi
    if grep -q 'file not found' "$stem.ll.err" && [[ ! -d "$stem.shim" ]]; then
      create_cxx_shim "$stem.shim"
      shim=(-isystem "$stem.shim")
    else
      break
    fi
  done
  if (( ! ll_ok )); then _v7_fail "$stem" "ll" "$stem.ll.err"; return 1; fi
  local fp_mode="fast"
  if ((strict_fp)); then fp_mode="off"; fi
  local -a llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 "-fp-contract=$fp_mode"
                      -memdep-block-scan-limit=1000 -mtgpu-relocatable-device-code=true
                      -mtgpu-load-store-opt=true)
  if ((use_nolicm)); then llc_flags+=(-disable-machine-licm -disable-postra-machine-licm); fi
  if ((use_ifc)); then llc_flags+=(-mtgpu-if-convert); fi
  if ((use_ilp)); then llc_flags+=(-misched=mtgpu-max-ilp); fi
  if (( ! use_ay )); then
    run_llc "${llc_flags[@]}" -print-after=mtgpu-linear-scan-fence-setting \
      -filetype=obj "$stem.ll" -o "$stem.o" 2>"$stem.mir" || { _v7_fail "$stem" "raw_llc" "$stem.mir"; return 1; }
    return 0
  fi
  run_llc "${llc_flags[@]}" -filetype=obj "$stem.ll" -o "$stem.ref.o" 2>"$stem.ref.err" || { _v7_fail "$stem" "ref_o" "$stem.ref.err"; return 1; }
  run_llc "${llc_flags[@]}" -stop-after=postmisched "$stem.ll" -o "$stem.pre.mir" 2>"$stem.pre.err" || { _v7_fail "$stem" "pre_mir" "$stem.pre.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" recolor "$stem.pre.mir" "$stem.id.verified" \
    --profile infer-g13 --max-treg "$max_treg" --mode identity \
    --llc-out "$stem.id.mir" --align exact 2>"$stem.id_rec.err" || { _v7_fail "$stem" "id_recolor" "$stem.id_rec.err"; return 1; }
  run_llc "${llc_flags[@]}" -verify-machineinstrs -x mir -start-after=postmisched \
    -filetype=obj "$stem.id.mir" -o "$stem.id.o" 2>"$stem.id.err" || { _v7_fail "$stem" "id_llc" "$stem.id.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" recolor "$stem.pre.mir" "$stem.web.verified" \
    --profile infer-g13 --max-treg "$max_treg" --mode web \
    --llc-out "$stem.web.mir" --stats-json "$stem.ay.json" \
    --restarts "$restarts" --hot-weight "$hot_weight" --seed 310 --align exact 2>"$stem.web_rec.err" || { _v7_fail "$stem" "web_recolor" "$stem.web_rec.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" verify "$stem.pre.mir" "$stem.web.verified" \
    --profile infer-g13 --max-treg "$max_treg" --llc-in "$stem.web.mir" 2>"$stem.ver.err" || { _v7_fail "$stem" "verify" "$stem.ver.err"; return 1; }
  run_llc "${llc_flags[@]}" -verify-machineinstrs -print-after=mtgpu-linear-scan-fence-setting \
    -x mir -start-after=postmisched -filetype=obj "$stem.web.mir" -o "$stem.web.o" 2>"$stem.mir" || { _v7_fail "$stem" "web_llc" "$stem.mir"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" merge-note "$stem.ref.o" "$stem.web.o" "$stem.o" \
    --profile infer-g13 --max-treg "$max_treg" \
    --source-mir "$stem.pre.mir" --verified-mir "$stem.web.verified" \
    --llc-in "$stem.web.mir" --post-mir "$stem.mir" --reference-replay "$stem.id.o" 2>"$stem.merge.err" || { _v7_fail "$stem" "merge_note" "$stem.merge.err"; return 1; }
  run_lld --no-undefined -shared "$stem.o" -o "$stem.check.mubin" 2>"$stem.lld.err" || { _v7_fail "$stem" "lld" "$stem.lld.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" audit "$stem.check.mubin" \
    --kind linked --object "$stem.o" --profile infer-g13 --max-treg "$max_treg" 2>"$stem.aud.err" || { _v7_fail "$stem" "audit" "$stem.aud.err"; return 1; }
}

compile_v18_g06_unit() {
  local unit="$1" use_ay="$2" max_treg="$3" restarts="$4" hot_weight="$5" strict_fp="${6:-0}" nolicm_k1="${7:-0}"
  local stem="$TMP_WORK/v7_g16_u${unit}"
  local -a shim=()
  local mcc_fp="off"
  if ((nolicm_k1 || strict_fp == 2)); then mcc_fp="fast"; fi
  local -a ll_flags=("${BASE_MCC_FLAGS[@]}" -fgpu-rdc -Wno-pass-failed -Wno-unused-command-line-argument
                     "-ffp-contract=$mcc_fp" -fno-vectorize -fno-slp-vectorize
                     "${SYS_INC_FLAGS[@]}" -I"$SCRIPT_DIR" -I"$TMP_WORK")
  if [[ -d "$TMP_WORK/cxx_shim" ]]; then ll_flags+=(-isystem "$TMP_WORK/cxx_shim"); fi
  local ll_ok=0
  for attempt in 1 2 3 4; do
    if run_mcc "${ll_flags[@]}" "${shim[@]}" -DV18_G06_UNIT="$unit" \
        -S -emit-llvm "$V18_G06_SRC" -o "$stem.ll" 2>"$stem.ll.err"; then
      ll_ok=1
      break
    fi
    if grep -q 'file not found' "$stem.ll.err" && [[ ! -d "$stem.shim" ]]; then
      create_cxx_shim "$stem.shim"
      shim=(-isystem "$stem.shim")
    else
      break
    fi
  done
  if (( ! ll_ok )); then _v7_fail "$stem" "ll" "$stem.ll.err"; return 1; fi
  local fp_mode="fast"
  if ((strict_fp == 1)); then fp_mode="off"; fi
  local ay_profile="infer-g13"
  local -a llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 "-fp-contract=$fp_mode"
                      -memdep-block-scan-limit=1000 -mtgpu-relocatable-device-code=true
                      -mtgpu-load-store-opt=true)
  if ((nolicm_k1)); then
    llc_flags+=(-mtgpu-load-store-vectorizer=false -disable-machine-licm -disable-postra-machine-licm)
    ay_profile="infer-g15"
  else
    llc_flags+=(-mtgpu-if-convert -misched=mtgpu-max-ilp)
  fi
  if (( ! use_ay )); then
    run_llc "${llc_flags[@]}" -print-after=mtgpu-linear-scan-fence-setting \
      -filetype=obj "$stem.ll" -o "$stem.o" 2>"$stem.mir" || { _v7_fail "$stem" "raw_llc" "$stem.mir"; return 1; }
    return 0
  fi
  run_llc "${llc_flags[@]}" -filetype=obj "$stem.ll" -o "$stem.ref.o" 2>"$stem.ref.err" || { _v7_fail "$stem" "ref_o" "$stem.ref.err"; return 1; }
  run_llc "${llc_flags[@]}" -stop-after=postmisched "$stem.ll" -o "$stem.pre.mir" 2>"$stem.pre.err" || { _v7_fail "$stem" "pre_mir" "$stem.pre.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" recolor "$stem.pre.mir" "$stem.id.verified" \
    --profile "$ay_profile" --max-treg "$max_treg" --mode identity \
    --llc-out "$stem.id.mir" --align exact 2>"$stem.id_rec.err" || { _v7_fail "$stem" "id_recolor" "$stem.id_rec.err"; return 1; }
  run_llc "${llc_flags[@]}" -verify-machineinstrs -x mir -start-after=postmisched \
    -filetype=obj "$stem.id.mir" -o "$stem.id.o" 2>"$stem.id.err" || { _v7_fail "$stem" "id_llc" "$stem.id.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" recolor "$stem.pre.mir" "$stem.web.verified" \
    --profile "$ay_profile" --max-treg "$max_treg" --mode web \
    --llc-out "$stem.web.mir" --stats-json "$stem.ay.json" \
    --restarts "$restarts" --hot-weight "$hot_weight" --seed 310 --align exact 2>"$stem.web_rec.err" || { _v7_fail "$stem" "web_recolor" "$stem.web_rec.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" verify "$stem.pre.mir" "$stem.web.verified" \
    --profile "$ay_profile" --max-treg "$max_treg" --llc-in "$stem.web.mir" 2>"$stem.ver.err" || { _v7_fail "$stem" "verify" "$stem.ver.err"; return 1; }
  run_llc "${llc_flags[@]}" -verify-machineinstrs -print-after=mtgpu-linear-scan-fence-setting \
    -x mir -start-after=postmisched -filetype=obj "$stem.web.mir" -o "$stem.web.o" 2>"$stem.mir" || { _v7_fail "$stem" "web_llc" "$stem.mir"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" merge-note "$stem.ref.o" "$stem.web.o" "$stem.o" \
    --profile "$ay_profile" --max-treg "$max_treg" \
    --source-mir "$stem.pre.mir" --verified-mir "$stem.web.verified" \
    --llc-in "$stem.web.mir" --post-mir "$stem.mir" --reference-replay "$stem.id.o" 2>"$stem.merge.err" || { _v7_fail "$stem" "merge_note" "$stem.merge.err"; return 1; }
  run_lld --no-undefined -shared "$stem.o" -o "$stem.check.mubin" 2>"$stem.lld.err" || { _v7_fail "$stem" "lld" "$stem.lld.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" audit "$stem.check.mubin" \
    --kind linked --object "$stem.o" --profile "$ay_profile" --max-treg "$max_treg" 2>"$stem.aud.err" || { _v7_fail "$stem" "audit" "$stem.aud.err"; return 1; }
}

compile_v18_x6_unit() {
  local unit="$1" stem="$TMP_WORK/v18_x6_u$1"
  local -a shim=() llc_extra=()
  local lso="false" fpc="off"
  case "$unit" in
    1|2)   lso="false"; fpc="off" ;;
    3)     lso="false"; fpc="fast"; llc_extra=(-mtgpu-load-store-vectorizer=false -disable-machine-licm -disable-postra-machine-licm) ;;
    4|10)  lso="true";  fpc="fast"; llc_extra=(-mtgpu-load-store-vectorizer=false -disable-machine-licm -disable-postra-machine-licm) ;;
    5|6)   lso="false"; fpc="fast"; llc_extra=(-mtgpu-if-convert -misched=mtgpu-max-ilp) ;;
    7|8)   lso="true";  fpc="off";  llc_extra=(-mtgpu-load-store-vectorizer=false) ;;
    9)     lso="false"; fpc="off";  llc_extra=(-mtgpu-load-store-vectorizer=false) ;;
    11|12) lso="true";  fpc="fast"; llc_extra=(-mtgpu-load-store-vectorizer=false) ;;
  esac
  local -a ll_flags=("${BASE_MCC_FLAGS[@]}" -fgpu-rdc -Wno-pass-failed -Wno-unused-command-line-argument
                     "${SYS_INC_FLAGS[@]}" -I"$SCRIPT_DIR" -I"$TMP_WORK"
                     "-ffp-contract=$fpc" -fno-vectorize -fno-slp-vectorize)
  if [[ -d "$TMP_WORK/cxx_shim" ]]; then ll_flags+=(-isystem "$TMP_WORK/cxx_shim"); fi
  local ir_ok=0
  for attempt in 1 2 3 4; do
    if run_mcc "${ll_flags[@]}" "${shim[@]}" -DV18_X6_UNIT="$unit" -S -emit-llvm "$V18_LTIER_SRC" -o "$stem.ll" 2>"$stem.ll.err"; then
      ir_ok=1
      break
    fi
    if grep -q 'file not found' "$stem.ll.err" && [[ ! -d "$stem.shim" ]]; then
      create_cxx_shim "$stem.shim"
      shim=(-isystem "$stem.shim")
    else
      break
    fi
  done
  if ((ir_ok == 0)); then _v7_fail "$stem" "x6_ll" "$stem.ll.err"; return 1; fi
  local -a llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 "-fp-contract=$fpc"
                      -memdep-block-scan-limit=1000 -mtgpu-relocatable-device-code=true
                      "-mtgpu-load-store-opt=$lso" "${llc_extra[@]}"
                      -print-after=mtgpu-linear-scan-fence-setting)
  run_llc "${llc_flags[@]}" -filetype=obj "$stem.ll" -o "$stem.o" 2>"$stem.mir" || { _v7_fail "$stem" "x6_llc" "$stem.mir"; return 1; }
}

compile_v19_stier_unit() {
  local unit="$1" stem="$TMP_WORK/v19_stier_u$1"
  local -a shim=() ll_vec=() llc_extra=()
  local fpc="fast" lso="true" use_ay=0 max_treg=96 restarts=12 hot_weight=10
  case "$unit" in
    1|2)
      fpc="fast"; lso="true"; use_ay=0
      ll_vec=(-fno-vectorize -fno-slp-vectorize)
      llc_extra=(-mtgpu-if-convert -misched=mtgpu-max-ilp -mtgpu-load-store-vectorizer=false)
      ;;
    3)
      fpc="fast"; lso="true"; use_ay=1; max_treg=96; restarts=12; hot_weight=10
      ll_vec=()
      llc_extra=(-mtgpu-if-convert -misched=mtgpu-max-ilp -disable-machine-licm -disable-postra-machine-licm)
      ;;
    4)
      fpc="fast"; lso="true"; use_ay=1; max_treg=96; restarts=12; hot_weight=10
      ll_vec=(-fno-vectorize -fno-slp-vectorize)
      llc_extra=(-mtgpu-if-convert -misched=mtgpu-max-ilp -mtgpu-load-store-vectorizer=false)
      ;;
    5)
      fpc="fast"; lso="true"; use_ay=1; max_treg=112; restarts=12; hot_weight=10
      ll_vec=(-fno-vectorize -fno-slp-vectorize)
      llc_extra=(-mtgpu-if-convert -misched=mtgpu-max-ilp -mtgpu-load-store-vectorizer=false)
      ;;
    *)
      echo "[build_mubin] ERROR: invalid V19_STIER_UNIT=$unit" >&2
      return 1
      ;;
  esac
  local -a ll_flags=("${BASE_MCC_FLAGS[@]}" -fgpu-rdc -Wno-pass-failed -Wno-unused-command-line-argument
                     "-ffp-contract=$fpc" "${ll_vec[@]}"
                     "${SYS_INC_FLAGS[@]}" -I"$SCRIPT_DIR" -I"$TMP_WORK")
  if [[ -d "$TMP_WORK/cxx_shim" ]]; then ll_flags+=(-isystem "$TMP_WORK/cxx_shim"); fi
  local ir_ok=0
  for attempt in 1 2 3 4; do
    if run_mcc "${ll_flags[@]}" "${shim[@]}" -DV19_STIER_UNIT="$unit" -S -emit-llvm "$V19_STIER_SRC" -o "$stem.ll" 2>"$stem.ll.err"; then
      ir_ok=1
      break
    fi
    if grep -q 'file not found' "$stem.ll.err" && [[ ! -d "$stem.shim" ]]; then
      create_cxx_shim "$stem.shim"
      shim=(-isystem "$stem.shim")
    else
      break
    fi
  done
  if ((ir_ok == 0)); then _v7_fail "$stem" "v19st_ll" "$stem.ll.err"; return 1; fi
  local -a llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 "-fp-contract=$fpc"
                      -memdep-block-scan-limit=1000 -mtgpu-relocatable-device-code=true
                      "-mtgpu-load-store-opt=$lso" "${llc_extra[@]}")
  if (( ! use_ay )); then
    run_llc "${llc_flags[@]}" -print-after=mtgpu-linear-scan-fence-setting \
      -filetype=obj "$stem.ll" -o "$stem.o" 2>"$stem.mir" || { _v7_fail "$stem" "v19st_llc" "$stem.mir"; return 1; }
    return 0
  fi
  run_llc "${llc_flags[@]}" -filetype=obj "$stem.ll" -o "$stem.ref.o" 2>"$stem.ref.err" || { _v7_fail "$stem" "ref_o" "$stem.ref.err"; return 1; }
  run_llc "${llc_flags[@]}" -stop-after=postmisched "$stem.ll" -o "$stem.pre.mir" 2>"$stem.pre.err" || { _v7_fail "$stem" "pre_mir" "$stem.pre.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" recolor "$stem.pre.mir" "$stem.id.verified" \
    --profile infer-g15 --max-treg "$max_treg" --mode identity \
    --llc-out "$stem.id.mir" --align exact 2>"$stem.id_rec.err" || { _v7_fail "$stem" "id_recolor" "$stem.id_rec.err"; return 1; }
  run_llc "${llc_flags[@]}" -verify-machineinstrs -x mir -start-after=postmisched \
    -filetype=obj "$stem.id.mir" -o "$stem.id.o" 2>"$stem.id.err" || { _v7_fail "$stem" "id_llc" "$stem.id.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" recolor "$stem.pre.mir" "$stem.web.verified" \
    --profile infer-g15 --max-treg "$max_treg" --mode web \
    --llc-out "$stem.web.mir" --stats-json "$stem.ay.json" \
    --restarts "$restarts" --hot-weight "$hot_weight" --seed 310 --align exact 2>"$stem.web_rec.err" || { _v7_fail "$stem" "web_recolor" "$stem.web_rec.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" verify "$stem.pre.mir" "$stem.web.verified" \
    --profile infer-g15 --max-treg "$max_treg" --llc-in "$stem.web.mir" 2>"$stem.ver.err" || { _v7_fail "$stem" "verify" "$stem.ver.err"; return 1; }
  run_llc "${llc_flags[@]}" -verify-machineinstrs -print-after=mtgpu-linear-scan-fence-setting \
    -x mir -start-after=postmisched -filetype=obj "$stem.web.mir" -o "$stem.web.o" 2>"$stem.mir" || { _v7_fail "$stem" "web_llc" "$stem.mir"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" merge-note "$stem.ref.o" "$stem.web.o" "$stem.o" \
    --profile infer-g15 --max-treg "$max_treg" \
    --source-mir "$stem.pre.mir" --verified-mir "$stem.web.verified" \
    --llc-in "$stem.web.mir" --post-mir "$stem.mir" --reference-replay "$stem.id.o" 2>"$stem.merge.err" || { _v7_fail "$stem" "merge_note" "$stem.merge.err"; return 1; }
  run_lld --no-undefined -shared "$stem.o" -o "$stem.check.mubin" 2>"$stem.lld.err" || { _v7_fail "$stem" "lld" "$stem.lld.err"; return 1; }
  PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" audit "$stem.check.mubin" \
    --kind linked --object "$stem.o" --profile infer-g15 --max-treg "$max_treg" 2>"$stem.aud.err" || { _v7_fail "$stem" "audit" "$stem.aud.err"; return 1; }
}

compile_v19_lm_unit() {
  local unit="$1" stem="$TMP_WORK/v19_lm_u$1"
  local -a shim=() ll_vec=(-fno-vectorize -fno-slp-vectorize) llc_extra=()
  local fpc="fast" lso="true" use_ay=0 profile="infer-g15" caps="" restarts=16 hot_weight=10
  case "$unit" in
    1)
      fpc="off"; lso="false"; use_ay=0
      ;;
    2|3)
      fpc="fast"; lso="true"; use_ay=1; profile="infer-g15"; caps="64 80"; ll_vec=()
      llc_extra=(-disable-machine-licm -disable-postra-machine-licm)
      ;;
    4)
      fpc="fast"; lso="true"; use_ay=1; profile="infer-g13"; caps="64 80"; ll_vec=()
      llc_extra=(-disable-machine-licm -disable-postra-machine-licm)
      ;;
    5)
      fpc="fast"; lso="true"; use_ay=1; profile="infer-g13"; caps="96 112"; ll_vec=()
      llc_extra=(-disable-machine-licm -disable-postra-machine-licm)
      ;;
    6|7|8|9)
      fpc="fast"; lso="true"; use_ay=1; profile="infer-g15"; caps="64 80"
      llc_extra=(-mtgpu-load-store-vectorizer=false -disable-machine-licm -disable-postra-machine-licm)
      ;;
    10)
      fpc="fast"; lso="true"; use_ay=0
      llc_extra=(-mtgpu-if-convert -misched=mtgpu-max-ilp)
      ;;
    11|13)
      fpc="fast"; lso="true"; use_ay=1; profile="infer-g13"; caps="80 96"
      llc_extra=(-mtgpu-load-store-vectorizer=false -disable-machine-licm -disable-postra-machine-licm)
      ;;
    12)
      fpc="fast"; lso="true"; use_ay=1; profile="infer-g13"; caps="80 96 112"
      llc_extra=(-mtgpu-load-store-vectorizer=false -disable-machine-licm -disable-postra-machine-licm)
      ;;
    14)
      fpc="fast"; lso="true"; use_ay=1; profile="infer-g13"; caps="96 112 128"
      llc_extra=(-mtgpu-load-store-vectorizer=false -disable-machine-licm -disable-postra-machine-licm)
      ;;
    *)
      echo "[build_mubin] ERROR: invalid V19_LM_UNIT=$unit" >&2
      return 1
      ;;
  esac
  local -a ll_flags=("${BASE_MCC_FLAGS[@]}" -fgpu-rdc -Wno-pass-failed -Wno-unused-command-line-argument
                     "-ffp-contract=$fpc" "${ll_vec[@]}"
                     "${SYS_INC_FLAGS[@]}" -I"$SCRIPT_DIR" -I"$TMP_WORK")
  if [[ -d "$TMP_WORK/cxx_shim" ]]; then ll_flags+=(-isystem "$TMP_WORK/cxx_shim"); fi
  local ir_ok=0
  for attempt in 1 2 3 4; do
    if run_mcc "${ll_flags[@]}" "${shim[@]}" -DV19_LM_UNIT="$unit" -S -emit-llvm "$V19_LM_SRC" -o "$stem.ll" 2>"$stem.ll.err"; then
      ir_ok=1
      break
    fi
    if grep -q 'file not found' "$stem.ll.err" && [[ ! -d "$stem.shim" ]]; then
      create_cxx_shim "$stem.shim"
      shim=(-isystem "$stem.shim")
    else
      break
    fi
  done
  if ((ir_ok == 0)); then _v7_fail "$stem" "v19lm_ll" "$stem.ll.err"; return 1; fi
  local -a llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 "-fp-contract=$fpc"
                      -memdep-block-scan-limit=1000 -mtgpu-relocatable-device-code=true
                      "-mtgpu-load-store-opt=$lso" "${llc_extra[@]}")
  if (( ! use_ay )); then
    run_llc "${llc_flags[@]}" -print-after=mtgpu-linear-scan-fence-setting \
      -filetype=obj "$stem.ll" -o "$stem.o" 2>"$stem.mir" || { _v7_fail "$stem" "v19lm_llc" "$stem.mir"; return 1; }
    return 0
  fi
  run_llc "${llc_flags[@]}" -filetype=obj "$stem.ll" -o "$stem.ref.o" 2>"$stem.ref.err" || { _v7_fail "$stem" "ref_o" "$stem.ref.err"; return 1; }
  run_llc "${llc_flags[@]}" -stop-after=postmisched "$stem.ll" -o "$stem.pre.mir" 2>"$stem.pre.err" || { _v7_fail "$stem" "pre_mir" "$stem.pre.err"; return 1; }
  local ay_ok=0 last_err="$stem.web_rec.err"
  for max_treg in $caps; do
    if PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" recolor "$stem.pre.mir" "$stem.id.verified" \
        --profile "$profile" --max-treg "$max_treg" --mode identity \
        --llc-out "$stem.id.mir" --align exact 2>"$stem.id_rec.err" \
      && run_llc "${llc_flags[@]}" -verify-machineinstrs -x mir -start-after=postmisched \
        -filetype=obj "$stem.id.mir" -o "$stem.id.o" 2>"$stem.id.err" \
      && PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" recolor "$stem.pre.mir" "$stem.web.verified" \
        --profile "$profile" --max-treg "$max_treg" --mode web \
        --llc-out "$stem.web.mir" --stats-json "$stem.ay.json" \
        --restarts "$restarts" --hot-weight "$hot_weight" --seed 310 --align exact 2>"$stem.web_rec.err" \
      && PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" verify "$stem.pre.mir" "$stem.web.verified" \
        --profile "$profile" --max-treg "$max_treg" --llc-in "$stem.web.mir" 2>"$stem.ver.err" \
      && run_llc "${llc_flags[@]}" -verify-machineinstrs -print-after=mtgpu-linear-scan-fence-setting \
        -x mir -start-after=postmisched -filetype=obj "$stem.web.mir" -o "$stem.web.o" 2>"$stem.mir" \
      && PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" merge-note "$stem.ref.o" "$stem.web.o" "$stem.o" \
        --profile "$profile" --max-treg "$max_treg" \
        --source-mir "$stem.pre.mir" --verified-mir "$stem.web.verified" \
        --llc-in "$stem.web.mir" --post-mir "$stem.mir" --reference-replay "$stem.id.o" 2>"$stem.merge.err" \
      && run_lld --no-undefined -shared "$stem.o" -o "$stem.check.mubin" 2>"$stem.lld.err" \
      && PYTHONHASHSEED=0 python3 -B "$MIR_RECOLOR" audit "$stem.check.mubin" \
        --kind linked --object "$stem.o" --profile "$profile" --max-treg "$max_treg" 2>"$stem.aud.err"; then
      ay_ok=1
      break
    fi
    last_err="$stem.aud.err"
    for cand_err in "$stem.id_rec.err" "$stem.id.err" "$stem.web_rec.err" "$stem.ver.err" "$stem.mir" "$stem.merge.err" "$stem.lld.err" "$stem.aud.err"; do
      if [[ -s "$cand_err" ]]; then last_err="$cand_err"; fi
    done
  done
  if ((ay_ok == 0)); then _v7_fail "$stem" "v19lm_ay" "$last_err"; return 1; fi
}

echo "[build_mubin] v7+v18+v19 mp_31 LSO=true 159 + 12 (G16 G06) + 13 (G17 L-tier x6) + 5 (G18 v19 S-tier) + 14 (G19 v19 L/M) = 203 kernels"
v7_jobs=()
v7_objects=()
python3 -B "$SCRIPT_DIR/audit_v7.py" --emit-v11-helpers "$TMP_WORK/v11_helpers.inc"
G9_SPLIT_SRC="$TMP_WORK/v11_g9_split.mu"
for group in 1 2 3 4 5 6 7 8 10 11 12; do
  compile_v7_group "$group" & v7_jobs+=("$!")
  v7_objects+=("$TMP_WORK/v7_g$group.o")
done
# Group 9: certified :v16 split (u0 = v11_k12 + *_f1 twins untouched; u1/u2/u3 = c128/c160/g06l f0 ilp+Astra-Y 96r)
compile_v7_raw_unit "$TMP_WORK/v7_g9_u0" "$G9_SPLIT_SRC" 9 1 0 0 -DDPA4C_G9_UNIT=0 & v7_jobs+=("$!")
compile_v7_astray_unit "$TMP_WORK/v7_g9_u1" "$G9_SPLIT_SRC" 9 1 1 0 infer-g13 96 32 20 -DDPA4C_G9_UNIT=1 -DDPA4C_G9_NV=1 & v7_jobs+=("$!")
compile_v7_astray_unit "$TMP_WORK/v7_g9_u2" "$G9_SPLIT_SRC" 9 1 1 0 infer-g13 96 32 20 -DDPA4C_G9_UNIT=2 -DDPA4C_G9_NV=1 & v7_jobs+=("$!")
compile_v7_astray_unit "$TMP_WORK/v7_g9_u3" "$G9_SPLIT_SRC" 9 1 1 0 infer-g13 96 32 20 -DDPA4C_G9_UNIT=3 & v7_jobs+=("$!")
v7_objects+=("$TMP_WORK/v7_g9_u0.o" "$TMP_WORK/v7_g9_u1.o" "$TMP_WORK/v7_g9_u2.o" "$TMP_WORK/v7_g9_u3.o")
# Group 13: certified :v17 W39 3K S1 + W32 AM2 + W28/W29 split (all 12 kernels strict 0-ULP, Gate #7 Odd-N verified)
#   u1 S1 fallback (A01-L/A08-L): nolicm+ifc+ilp+Astra-Y <=96r
#   u2 G06-L P2 (W32 AM2): ifc+ilp+Astra-Y      <=120r (120r, +0.652us 3/3 0-ULP)
#   u3/u4 A08-M c128:    nolicm+ifc+ilp+Astra-Y <=96r (untyped + typed)
#   u5..u8 A01-M c160/192: ifc+ilp+Astra-Y      <=104r (untyped + typed)
#   u9 G06-M owner_ns6 (W32 AM2): ifc+ilp+Astra-Y <=60r (59r, 3360B, 16 bar, +1.280us 3/3 0-ULP)
#   u10..u13 W43+W44+W46 3K S1 (ro_fwd_fast128 34r + W46 fit_dual_r80_64t 80r [+21.77us A08-L] / W43 fit_kout_pipe_128t 87r [+18.24us A01-L] + W44 ro_bwd_azq128 64r, strict 0-ULP, O(1) VRAM chunk_N=16384)
compile_g13_unit 1 1 1 1 1  96 16 10 1 & v7_jobs+=("$!")
compile_g13_unit 2 1 1 1 1 120 16 10 & v7_jobs+=("$!")
compile_g13_unit 3 1 1 1 1  96 16 10 & v7_jobs+=("$!")
compile_g13_unit 4 1 1 1 1  96 16 10 & v7_jobs+=("$!")
compile_g13_unit 5 1 1 0 1 104 16 10 & v7_jobs+=("$!")
compile_g13_unit 6 1 1 0 1 104 16 10 & v7_jobs+=("$!")
compile_g13_unit 7 1 1 0 1 104 16 10 & v7_jobs+=("$!")
compile_g13_unit 8 1 1 0 1 104 16 10 & v7_jobs+=("$!")
compile_g13_unit 9 1 1 0 1  96 16 10 & v7_jobs+=("$!")
compile_g13_unit 10 1 1 1 1 64  8 10 1 & v7_jobs+=("$!")
compile_g13_unit 11 1 0 1 1 80 28 10 1 & v7_jobs+=("$!")
compile_g13_unit 12 1 1 1 1 64 16 10 1 & v7_jobs+=("$!")
compile_g13_unit 13 0 1 1 1 88 24 10 1 & v7_jobs+=("$!")
for unit in 1 2 3 4 5 6 7 8 9 10 11 12 13; do
  v7_objects+=("$TMP_WORK/v7_g13_u${unit}.o")
done
# Group 14: certified :v17 W31+W32 split (u0 = 7 fallback kernels; u1..u5 = W32 k1_t2_ilp2_np_raw 70r +1.46us, W31 k1_t3_ilp2_64r_ay 63r/64w +0.92us, W32 k4_pipe_64t_ay 45r +0.44/+0.34us, W25 k3_s16_pure95 85r, W32 k3_dir_l8_1bar_ay 104r +2.64us)
compile_v7_raw_unit "$TMP_WORK/v7_g14_u0" "$LTIER_SRC" 14 0 0 0 -DDPA4C_G14_UNIT=0 & v7_jobs+=("$!")
compile_v7_raw_unit "$TMP_WORK/v7_g14_u1" "$LTIER_SRC" 14 1 1 0 -DDPA4C_G14_UNIT=1 & v7_jobs+=("$!")
compile_v7_astray_unit "$TMP_WORK/v7_g14_u2" "$LTIER_SRC" 14 1 1 1 infer 64 24 20 -DDPA4C_G14_UNIT=2 & v7_jobs+=("$!")
compile_v7_astray_unit "$TMP_WORK/v7_g14_u3" "$LTIER_SRC" 14 1 1 0 infer 48 16 20 -DDPA4C_G14_UNIT=3 & v7_jobs+=("$!")
compile_v7_raw_unit "$TMP_WORK/v7_g14_u4" "$LTIER_SRC" 14 1 1 1 -DDPA4C_G14_UNIT=4 & v7_jobs+=("$!")
compile_v7_astray_unit "$TMP_WORK/v7_g14_u5" "$LTIER_SRC" 14 1 1 1 infer 104 24 20 -DDPA4C_G14_UNIT=5 & v7_jobs+=("$!")
v7_objects+=("$TMP_WORK/v7_g14_u0.o" "$TMP_WORK/v7_g14_u1.o" "$TMP_WORK/v7_g14_u2.o" "$TMP_WORK/v7_g14_u3.o" "$TMP_WORK/v7_g14_u4.o" "$TMP_WORK/v7_g14_u5.o")
for unit in 1 2 3 4 5 6; do
  compile_stier_unit "$unit" & v7_jobs+=("$!")
  v7_objects+=("$TMP_WORK/stier_$unit.o")
done
# Group 16: certified :v19 Wave-2 G06-L (3L: AY64 K1 + 54-CTA 768T 2b Dual-Init vecro 90r fp16x6 SQMMA S1 + AY96 1808B fpc=fast s16 K3) & G06-M (2L: 512T 2b Dual-Init bar=12 fp16x6 SQMMA + AY96 o16 rsqrt+v2f32 K3)
compile_v18_g06_unit  1 1  64 16 10 0 1 & v7_jobs+=("$!")
compile_v18_g06_unit  2 0 104  0  0 2 0 & v7_jobs+=("$!")
compile_v18_g06_unit  3 1  96 32 20 2 0 & v7_jobs+=("$!")
compile_v18_g06_unit  4 1  96 32 20 2 0 & v7_jobs+=("$!")
compile_v18_g06_unit  5 0 112  0  0 2 0 & v7_jobs+=("$!")
compile_v18_g06_unit  6 0 160  0  0 2 0 & v7_jobs+=("$!")
compile_v18_g06_unit  7 0 160  0  0 2 0 & v7_jobs+=("$!")
compile_v18_g06_unit  8 0 160  0  0 2 0 & v7_jobs+=("$!")
compile_v18_g06_unit  9 1  96 32 20 1 0 & v7_jobs+=("$!")
compile_v18_g06_unit 10 1  96 32 20 1 0 & v7_jobs+=("$!")
compile_v18_g06_unit 11 0 112  0  0 1 0 & v7_jobs+=("$!")
compile_v18_g06_unit 12 0 160  0  0 1 0 & v7_jobs+=("$!")
for unit in 1 2 3 4 5 6 7 8 9 10 11 12; do
  v7_objects+=("$TMP_WORK/v7_g16_u${unit}.o")
done
# Group 17: certified :v18 L-tier x6 (assign160 + k1 cub/pkt + s1_48w_nored fp16x6 SQMMA+TME + k3_pure95 pkt/cub LSO + k4_mail4v4)
for unit in 1 2 3 4 5 6 7 8 9 10 11 12; do
  compile_v18_x6_unit "$unit" & v7_jobs+=("$!")
  v7_objects+=("$TMP_WORK/v18_x6_u$unit.o")
done
# Group 18: certified :v19 S-tier (A01-S sq48_2b 144K fp16x6 e0/e1 + k3_2a128t ce42 AY96 + A08-S k3_c4_w8 AY96 + G06-S ub_fast8te AY112)
for unit in 1 2 3 4 5; do
  compile_v19_stier_unit "$unit" & v7_jobs+=("$!")
  v7_objects+=("$TMP_WORK/v19_stier_u$unit.o")
done
# Group 19: certified :v19 L-tier (A01-L/A08-L ce42 AY K1/K3) & M-tier (A01-M/A08-M 3L ce42 AY K1/K3 + 2-Buf 768T fp16x6 SQMMA S1)
for unit in 1 2 3 4 5 6 7 8 9 10 11 12 13 14; do
  compile_v19_lm_unit "$unit" & v7_jobs+=("$!")
  v7_objects+=("$TMP_WORK/v19_lm_u$unit.o")
done
failed=0
for job in "${v7_jobs[@]}"; do wait "$job" || failed=1; done
if ((failed != 0)); then
  for f in "$TMP_WORK"/v7_fail_*.txt; do [[ -f "$f" ]] && cat "$f" >&2; done
  exit 1
fi
cat "$TMP_WORK/v7_g9_u0.mir" "$TMP_WORK/v7_g9_u1.mir" "$TMP_WORK/v7_g9_u2.mir" "$TMP_WORK/v7_g9_u3.mir" > "$TMP_WORK/v7_g9.mir"
cat "$TMP_WORK"/v7_g13_u{1,2,3,4,5,6,7,8,9,10,11,12,13}.mir > "$TMP_WORK/v7_g13.mir"
cat "$TMP_WORK/v7_g14_u0.mir" "$TMP_WORK/v7_g14_u1.mir" "$TMP_WORK/v7_g14_u2.mir" "$TMP_WORK/v7_g14_u3.mir" "$TMP_WORK/v7_g14_u4.mir" "$TMP_WORK/v7_g14_u5.mir" > "$TMP_WORK/v7_g14.mir"
cat "$TMP_WORK"/v7_g16_u{1,2,3,4,5,6,7,8,9,10,11,12}.mir > "$TMP_WORK/v7_g16.mir"
LC_ALL=C sort -u "$TMP_WORK/v7_stride_flags_g1" "$TMP_WORK/v7_stride_flags_g3" "$TMP_WORK/v7_stride_flags_g4" "$TMP_WORK/v7_stride_flags_g5" > "$TMP_WORK/v7_stride_flags"
TMP_V7="$TMP_WORK/dpa4c_v7_kernels.mubin"
run_lld --no-undefined -shared "${v7_objects[@]}" -o "$TMP_V7"
python3 -B "$SCRIPT_DIR/audit_v7.py" "$TMP_WORK"

# ---------------------------------------------------------------------------
# Step 5: Stage build_manifest.json with exact source & artifact SHA-256s,
#         then publish .so + .mubin + manifest together only after all work succeeds
# ---------------------------------------------------------------------------
WIN_FLAGS_STR="${WIN_FLAGS[*]}"
if [[ -z "$MCC_VER_LINE" && -n "${MCC_BIN:-}" && -x "$MCC_BIN" ]]; then
  MCC_VER_LINE="$(run_mcc --version 2>&1 | head -n 1 || true)"
fi
TMP_MANIFEST="$TMP_WORK/build_manifest.json"
python3 - "$MU_SRC" "$C_SRC" "$TMP_MUBIN" "$TMP_SO" "$TMP_MANIFEST" "$MAXREG" "$WIN_FLAGS_STR" "$TMP_WORK" "$MCC_VER_LINE" <<'PYEOF'
import hashlib, json, os, sys
from pathlib import Path

mu_src, c_src, mubin, so, manifest = [Path(p) for p in sys.argv[1:6]]
maxreg = int(sys.argv[6])
tmp_work = sys.argv[8]
mcc_ver = sys.argv[9]
win_flags = sys.argv[7].replace(tmp_work, "<TMP_WORK>") if tmp_work else sys.argv[7]

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

obj = {
    "arch": "mp_31",
    "abi_version": 2710,
    "desc_count": 43,
    "maxregcnt": maxreg,
    "zero_spill_verified": True,
    "lso": True,
    "mir_verified": True,
    "allow_any_mcc": os.environ.get("DPA4C_ALLOW_ANY_MCC", "0").strip() == "1",
    "mcc_version": mcc_ver,
    "mcc_flags": win_flags,
    "dpa4c_kernels_mu_sha256": sha(mu_src),
    "dpa4c_driver_launcher_c_sha256": sha(c_src),
    "dpa4c_v7_kernels_mu_sha256": sha(mu_src.with_name("dpa4c_v7_kernels.mu")),
    "dpa4c_v10_kernels_mu_sha256": sha(mu_src.with_name("dpa4c_v10_kernels.mu")),
    "dpa4c_v10_w19_kernels_mu_sha256": sha(mu_src.with_name("dpa4c_v10_w19_kernels.mu")),
    "dpa4c_v10_w22_kernels_mu_sha256": sha(mu_src.with_name("dpa4c_v10_w22_kernels.mu")),
    "dpa4c_v11_kernels_mu_sha256": sha(mu_src.with_name("dpa4c_v11_kernels.mu")),
    "dpa4c_v11_w29_kernels_mu_sha256": sha(mu_src.with_name("dpa4c_v11_w29_kernels.mu")),
    "dpa4c_v12_k2_v14_mu_sha256": sha(mu_src.with_name("dpa4c_v12_k2_v14.mu")),
    "dpa4c_v12_w2_ltier_mu_sha256": sha(mu_src.with_name("dpa4c_v12_w2_ltier.mu")),
    "dpa4c_v12_stier_v14_mu_sha256": sha(mu_src.with_name("dpa4c_v12_stier_v14.mu")),
    "dpa4c_v18_g06_mu_sha256": sha(mu_src.with_name("dpa4c_v18_g06.mu")),
    "dpa4c_v18_ltier_x6_mu_sha256": sha(mu_src.with_name("dpa4c_v18_ltier_x6.mu")),
    "dpa4c_v19_stier_mu_sha256": sha(mu_src.with_name("dpa4c_v19_stier.mu")),
    "dpa4c_v19_lm_x6_mu_sha256": sha(mu_src.with_name("dpa4c_v19_lm_x6.mu")),
    "audit_v7_py_sha256": sha(mu_src.with_name("audit_v7.py")),
    "mir_recolor_4bank_v2_py_sha256": sha(mu_src.with_name("mir_recolor_4bank_v2.py")),
    "dpa4c_v7_kernels_mubin_sha256": sha(mubin.with_name("dpa4c_v7_kernels.mubin")),
    "v7_zero_spill_verified": True,
    "v7_mir_verified": True,
    "v7_lso": True,
    "v7_stride_flags": (mubin.parent / "v7_stride_flags").read_text().splitlines()
                       if (mubin.parent / "v7_stride_flags").exists() else [],
    "v7_kernels": json.loads(mubin.with_name("v7_audit.json").read_bytes()),
    "libdpa4c_driver_so_sha256": sha(so),
    "libdpa4c_driver_so_bytes": so.stat().st_size,
    "kernels": [
        "dpa4c_k1_edge_fwd_b128", "dpa4c_k1_edge_fwd_b256", "dpa4c_k1_edge_fwd_gen_b128",
        "dpa4c_k1_jet_b128", "dpa4c_k1_jet_b256",
        "dpa4c_k1_jet_fast_b128", "dpa4c_k1_jet_fast_b256", "dpa4c_k1_jet_fast_u8_b128",
        "dpa4c_k1_jet_fast_soa_b128",
        "dpa4c_k1_jet_4te_aos_b128", "dpa4c_k1_jet_4te_soa_b128",
        "dpa4c_k1_jet_ilp2_aos_b128", "dpa4c_k1_jet_ilp2_soa_b128",
        "dpa4c_k2_w1_e0", "dpa4c_k2_w1_e1",
        "dpa4c_k2_w2_e0", "dpa4c_k2_w2_e1",
        "dpa4c_k2_w4_e0", "dpa4c_k2_w4_e1",
        "dpa4c_k2_w8_e0", "dpa4c_k2_w8_e1",
        "dpa4c_k2_sn3_e0", "dpa4c_k2_sn3_e1",
        "dpa4c_k2_sn6_e0", "dpa4c_k2_sn6_e1",
        "dpa4c_k12_b128_e0", "dpa4c_k12_b128_e1",
        "dpa4c_k12_b256_e0", "dpa4c_k12_b256_e1",
        "dpa4c_k12_jet_b128_e0", "dpa4c_k12_jet_b128_e1",
        "dpa4c_k12_jet_b256_e0", "dpa4c_k12_jet_b256_e1",
        "dpa4c_k12_sn6_jet_b192_e0", "dpa4c_k12_sn6_jet_b192_e1",
        "dpa4c_k2_b2w4_e0", "dpa4c_k2_b2w4_e1",
        "dpa4c_k2_b4w4_e0", "dpa4c_k2_b4w4_e1",
        "dpa4c_k2_b4w4_full_e0", "dpa4c_k2_b4w4_full_e1",
        "dpa4c_k2_b4w2_e0", "dpa4c_k2_b4w2_e1",
        "dpa4c_k2_b4w2_full_e0", "dpa4c_k2_b4w2_full_e1",
        "dpa4c_k2_lms32_e0", "dpa4c_k2_lms32_e1",
        "dpa4c_k2_lms64_e0", "dpa4c_k2_lms64_e1",
        "dpa4c_k3_efv_v0_b128", "dpa4c_k3_efv_v1_b128",
        "dpa4c_k3_efv_v0_b256", "dpa4c_k3_efv_v1_b256",
        "dpa4c_k3_baoab_f0_b128", "dpa4c_k3_baoab_f1_b128",
        "dpa4c_k3_baoab_f0_b256", "dpa4c_k3_baoab_f1_b256",
        "dpa4c_k3_efv_gen_v0_b128", "dpa4c_k3_efv_gen_v1_b128",
        "dpa4c_k3_baoab_gen_f0_b128", "dpa4c_k3_baoab_gen_f1_b128",
        "dpa4c_k3_jet_efv_v0_b128", "dpa4c_k3_jet_efv_v1_b128",
        "dpa4c_k3_jet_efv_v0_b256", "dpa4c_k3_jet_efv_v1_b256",
        "dpa4c_k3_jet_baoab_f0_b128", "dpa4c_k3_jet_baoab_f1_b128",
        "dpa4c_k3_jet_baoab_f0_b256", "dpa4c_k3_jet_baoab_f1_b256",
        "dpa4c_k3_jet_fast_efv_v0_b128", "dpa4c_k3_jet_fast_efv_v0_b256",
        "dpa4c_k3_jet_fast_baoab_f0_b128", "dpa4c_k3_jet_fast_baoab_f1_b128",
        "dpa4c_k3_jet_fast_baoab_f0_b256", "dpa4c_k3_jet_fast_baoab_f1_b256",
        "dpa4c_k3_jet_1te_efv_v0_b64", "dpa4c_k3_jet_1te_efv_v1_b64",
        "dpa4c_k3_jet_1te_efv_v0_b96", "dpa4c_k3_jet_1te_efv_v1_b96",
        "dpa4c_k3_jet_1te_efv_v0_b128", "dpa4c_k3_jet_1te_efv_v1_b128",
        "dpa4c_k3_jet_1te_baoab_f0_b64", "dpa4c_k3_jet_1te_baoab_f1_b64",
        "dpa4c_k3_jet_1te_baoab_f0_b96", "dpa4c_k3_jet_1te_baoab_f1_b96",
        "dpa4c_k3_jet_1te_baoab_f0_b128", "dpa4c_k3_jet_1te_baoab_f1_b128",
        "dpa4c_k3_jet_1te_efv_v0_b64_aos", "dpa4c_k3_jet_1te_efv_v1_b64_aos",
        "dpa4c_k3_jet_1te_efv_v0_b96_aos", "dpa4c_k3_jet_1te_efv_v1_b96_aos",
        "dpa4c_k3_jet_1te_efv_v0_b128_aos", "dpa4c_k3_jet_1te_efv_v1_b128_aos",
        "dpa4c_k3_jet_1te_baoab_f0_b64_aos", "dpa4c_k3_jet_1te_baoab_f1_b64_aos",
        "dpa4c_k3_jet_1te_baoab_f0_b96_aos", "dpa4c_k3_jet_1te_baoab_f1_b96_aos",
        "dpa4c_k3_jet_1te_baoab_f0_b128_aos", "dpa4c_k3_jet_1te_baoab_f1_b128_aos",
        "dpa4c_k4_reduce_ev",
        "dpa4c_k1_spline_1te_b64", "dpa4c_k1_spline_1te_b96", "dpa4c_k1_spline_1te_b128",
        "dpa4c_k12_spline_sn6_b192_e0", "dpa4c_k12_spline_sn6_b192_e1",
        "dpa4c_k12_spline_w2_b64_e0", "dpa4c_k12_spline_w2_b64_e1",
        "dpa4c_k3_spline_1te_efv_v0_b64", "dpa4c_k3_spline_1te_efv_v1_b64",
        "dpa4c_k3_spline_1te_efv_v0_b96", "dpa4c_k3_spline_1te_efv_v1_b96",
        "dpa4c_k3_spline_1te_efv_v0_b128", "dpa4c_k3_spline_1te_efv_v1_b128",
        "dpa4c_k3_spline_1te_baoab_f0_b64", "dpa4c_k3_spline_1te_baoab_f1_b64",
        "dpa4c_k3_spline_1te_baoab_f0_b96", "dpa4c_k3_spline_1te_baoab_f1_b96",
        "dpa4c_k3_spline_1te_baoab_f0_b128", "dpa4c_k3_spline_1te_baoab_f1_b128",
        "dpa4c_k3_spline_1te_baoab_f0_b128_x4",
        "dpa4c_k1_spline_1te_b128_x4",
        "dpa4c_k2_a32w6_e0", "dpa4c_k2_a32w6_e1",
        "dpa4c_k2_a16w6_e0", "dpa4c_k2_a16w6_e1",
        "dpa4c_k3_nogredj_spline_b128_x4",
        "dpa4c_k3_nogredj_spline_b64_x2",
        "dpa4c_k3_nogredj_spline_efv_v1_b128_x4",
        "dpa4c_k4_baoab_unpack_f0_b128",
        "dpa4c_k4_baoab_unpack_f1_b128",
        "dpa4c_k4_efv_unpack_b128",
        "dpa4c_k3_spline_1te_baoab_f0_b128_x4_v2",
        "dpa4c_k2_t4x4_m8_e0", "dpa4c_k2_t4x4_m8_e1",
        "dpa4c_k2_t4x4_m16_e0", "dpa4c_k2_t4x4_m16_e1",
        "dpa4c_k2_t4x4_m32_e0", "dpa4c_k2_t4x4_m32_e1",
        "dpa4c_k2_astat_m8_e0", "dpa4c_k2_astat_m8_e1",
        "dpa4c_k2_astat_m16_e0", "dpa4c_k2_astat_m16_e1",
        "dpa4c_k2m_readout_fwd_b128",
        "dpa4c_k2m_ep0_b128",
        "dpa4c_k2m_ep1_b128",
        "dpa4c_k2m_ep2_e0_b128", "dpa4c_k2m_ep2_e1_b128",
        "dpa4c_k2m_ep3_b128",
        "dpa4c_k2m_ep4_b128",
        "dpa4c_k2m_readout_bwd_b128",
        "dpa4c_k1_half_spline_b128_x4_a16",
        "dpa4c_k1_half_spline_b128_x4_a16_edr",
        "dpa4c_k1_half_spline_b128_x4_a32",
        "dpa4c_k1_half_spline_b128_x4_a32_edr",
        "dpa4c_k3_half_spline_b128_x4",
        "dpa4c_k3_half_spline_b64_x2",
        "dpa4c_k3_half_spline_edr_b128_x4",
        "dpa4c_k3_half_spline_edr_b64_x2",
        "dpa4c_k3_half_spline_efv_v1_b128_x4",
        "dpa4c_k3_opt_x4_efv_v0_b128", "dpa4c_k3_opt_x4_efv_v1_b128",
        "dpa4c_k3_opt_x4_baoab_f0_b128", "dpa4c_k3_opt_x4_baoab_f1_b128",
        "dpa4c_k3_opt_x2w2_efv_v0_b128", "dpa4c_k3_opt_x2w2_efv_v1_b128",
        "dpa4c_k3_opt_x2w2_baoab_f0_b128", "dpa4c_k3_opt_x2w2_baoab_f1_b128",
        "dpa4c_k2_ro_fwd_desc_b128",
        "dpa4c_k2_ro_bwd_desc_b128",
        "dpa4c_k2_wsoa_b2_e0", "dpa4c_k2_wsoa_b2_e1",
        "dpa4c_k2_wsoa_b4_e0", "dpa4c_k2_wsoa_b4_e1",
        "dpa4c_k2_fit_wsoa_b4_e0", "dpa4c_k2_fit_wsoa_b4_e1",
        "dpa4c_k2_fit_wsoa_b8_e0", "dpa4c_k2_fit_wsoa_b8_e1",
        "dpa4c_k2_astat8_v2_e0", "dpa4c_k2_astat8_v2_e1",
        "dpa4c_k2_fit_astat16_v2_e0", "dpa4c_k2_fit_astat16_v2_e1",
        "dpa4c_k1_opt_x4_b128",
        "dpa4c_k1_opt_rev_x4_b128",
        "dpa4c_k3_local_x4_v0_b128", "dpa4c_k3_local_x4_v1_b128",
        "dpa4c_k4_trans_efv_b128",
        "dpa4c_k4_trans_baoab_f0_b128", "dpa4c_k4_trans_baoab_f1_b128",
        "dpa4c_k1_x4_rev_b128", "dpa4c_k1_x4_rev_chk_b128",
        "dpa4c_k1_x4_rev_ro_b128", "dpa4c_k1_x4_rev_ro_chk_b128",
        "dpa4c_k3_local_ro_x4_v0_b128", "dpa4c_k3_local_ro_x4_v1_b128",
        "dpa4c_k2_fit_wsoa_b4_u1_dslms_e0", "dpa4c_k2_fit_wsoa_b4_u1_dslms_e1",
        "dpa4c_k2_fit_wsoa_b4_u2_dslms_e0", "dpa4c_k2_fit_wsoa_b4_u2_dslms_e1",
        "dpa4c_k2_wsoa_b2_u4_e0", "dpa4c_k2_wsoa_b2_u4_e1",
        "dpa4c_k2_wsoa_b1_ilp2_e0", "dpa4c_k2_wsoa_b1_ilp2_e1",
        "dpa4c_k2_fit_wsoa_b2_e0", "dpa4c_k2_fit_wsoa_b2_e1",
        "dpa4c_k2_fit_smemw_m32_k24_e0", "dpa4c_k2_fit_smemw_m32_k24_e1",
        "dpa4c_k2_fit_smemw_m16_k32_e0", "dpa4c_k2_fit_smemw_m16_k32_e1",
        "dpa4c_k2_ro_fwd_simt_b64", "dpa4c_k2_ro_bwd_simt_b64",
        "dpa4c_k2_fit_wsoa_b8_dslms_e0", "dpa4c_k2_fit_wsoa_b8_dslms_e1",
        "dpa4c_k2_fit_wsoa_b4_64t_dslms_e0", "dpa4c_k2_fit_wsoa_b4_64t_dslms_e1",
        "dpa4c_k2_ro8_b4_e0", "dpa4c_k2_ro8_b4_e1",
        "dpa4c_k2_ro8_b4_lmsd0_e0", "dpa4c_k2_ro8_b4_lmsd0_e1",
        "dpa4c_k2_c3w_b8_e0", "dpa4c_k2_c3w_b8_e1",
    ],
}
if mubin.is_file():
    obj.update(dpa4c_kernels_mubin_sha256=sha(mubin), dpa4c_kernels_mubin_bytes=mubin.stat().st_size)
else:
    obj["kernels"] = []
    obj["zero_spill_verified"] = False
manifest.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
print("[build_mubin] Wrote manifest:", json.dumps(obj))
PYEOF
# Publish complete verified artifact set together: clear any stale manifest first, then
# atomically rename .so and .mubin, and commit build_manifest.json LAST so readers checking
# _manifest_compatible() never observe a half-published or mismatched artifact pair on SIGTERM.
chmod 755 "$TMP_SO"
chmod 644 "$TMP_V7" "$TMP_MANIFEST"
rm -f "$OUT_MANIFEST"
mv -f "$TMP_SO" "$OUT_SO"
mv -f "$TMP_V7" "$OUT_V7"
if [[ -f "$TMP_MUBIN" ]]; then
  chmod 644 "$TMP_MUBIN"
  mv -f "$TMP_MUBIN" "$OUT_MUBIN"
fi
if [[ "$PUBLISH_ASM" -eq 1 ]]; then
  mv -f "$TMP_ASM" "$OUT_ASM"
elif (( ! V7_ONLY )); then
  rm -f "$OUT_ASM"
fi
mv -f "$TMP_MANIFEST" "$OUT_MANIFEST"

echo "[build_mubin] SUCCESS: ABI 2710 artifacts published in $OUT_DIR"

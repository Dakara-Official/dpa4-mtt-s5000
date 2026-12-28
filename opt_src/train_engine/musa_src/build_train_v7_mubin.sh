#!/usr/bin/env bash
# Whitebox build of the six-stage mp_31 training engine. Publish only audited artifacts.
# Keep the pinned SDK and trimmed sysroot support available for standalone builds.
set -euo pipefail

# Resolve the pinned compiler before creating output, compiling the launcher or fetching an SDK.
MCC_BIN=""
for cand in \
  "${DPA4C_MCC:-}" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/bin/mcc}" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/usr/local/musa-5.2/bin/mcc}" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/bin/clang++}" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/usr/local/musa-5.2/bin/clang++}" \
  "/usr/local/musa/bin/mcc" \
  "/usr/local/musa-5.2/bin/mcc" \
  "$(command -v mcc 2>/dev/null || true)"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    MCC_BIN="$cand"
    break
  fi
done

MUSA_ROOT=""
if [[ -n "$MCC_BIN" ]]; then
  PRE_MCC_VER="$(LD_LIBRARY_PATH="$(dirname "$MCC_BIN")/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$MCC_BIN" --version 2>/dev/null | head -n 1 || true)"
  if [[ "$PRE_MCC_VER" == *"8a8cb2971e3084fc442baeacb7447e3d73263dc8"* ]] \
    || [[ "$PRE_MCC_VER" =~ (^|[^0-9])5\.2\.0([^0-9]|$) ]]; then
    MUSA_ROOT="$(cd "$(dirname "$MCC_BIN")/.." && pwd)"
    echo "[build_train_v7_mubin] Using preinstalled mcc=$MCC_BIN ($PRE_MCC_VER, MUSA_ROOT=$MUSA_ROOT)"
  else
    echo "[build_train_v7_mubin] Preinstalled mcc ($MCC_BIN: $PRE_MCC_VER) != required 5.2.0; ignoring it."
    MCC_BIN=""
  fi
fi
if [[ "${DPA4C_RELEASE_OFFLINE:-0}" == "1" && -z "$MCC_BIN" ]]; then
  echo "[build_train_v7_mubin] ERROR: mcc 5.2.0 not preinstalled and DPA4C_RELEASE_OFFLINE=1 forbids SDK download" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$SCRIPT_DIR}"
mkdir -p "$OUT_DIR"

ABI_HDR="$SCRIPT_DIR/dpa4c_train_v7_abi.h"
MU_SRC="$SCRIPT_DIR/dpa4c_train_v7_kernels.mu"
C_SRC="$SCRIPT_DIR/dpa4c_train_v7_launcher.c"
OUT_SO="$OUT_DIR/libdpa4c_train_v7.so"

for req_f in "$ABI_HDR" "$MU_SRC" "$C_SRC"; do
  if [[ ! -f "$req_f" ]]; then
    echo "[build_train_v7_mubin] ERROR: missing source file: $req_f" >&2
    exit 1
  fi
done

TMP_WORK="$(mktemp -d "${TMPDIR:-/tmp}/dpa4c_train_v7_build.XXXXXX")"
cleanup() {
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

echo "[build_train_v7_mubin] SRC_DIR=$SCRIPT_DIR OUT_DIR=$OUT_DIR"

# ---------------------------------------------------------------------------
# Step 1: Compile pure C11 Driver API launcher (`libdpa4c_train_v7.so`)
# ---------------------------------------------------------------------------
CC_BIN=""
for cand in "${DPA4C_CC:-}" "/opt/dpa-fast/triton-cc" "${CC:-}" "$(command -v gcc 2>/dev/null || true)" "$(command -v cc 2>/dev/null || true)"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    CC_BIN="$cand"
    break
  fi
done
if [[ -z "$CC_BIN" ]]; then
  echo "[build_train_v7_mubin] ERROR: no C compiler found (checked /opt/dpa-fast/triton-cc, CC, gcc, cc)" >&2
  exit 1
fi

echo "[build_train_v7_mubin] Compiling libdpa4c_train_v7.so with $CC_BIN..."
TMP_SO="$TMP_WORK/libdpa4c_train_v7.so"
# The trimmed triton-cc sysroot provides dlopen and pthreads in libc.
if ! "$CC_BIN" -O3 -std=c11 -shared -fPIC -Wall -Wextra -Werror -Wsign-compare -Wl,-z,defs -I"$SCRIPT_DIR" "$C_SRC" -o "$TMP_SO" 2>"$TMP_WORK/cc.err"; then
  echo "[build_train_v7_mubin] ERROR: failed to compile $C_SRC" >&2
  cat "$TMP_WORK/cc.err" >&2
  exit 1
fi
if command -v ldd >/dev/null 2>&1; then
  LDD_OUT="$(ldd "$TMP_SO" 2>&1 || true)"
  echo "[build_train_v7_mubin] ldd libdpa4c_train_v7.so:"
  echo "$LDD_OUT"
  if echo "$LDD_OUT" | grep -q "libmusart"; then
    echo "[build_train_v7_mubin] ERROR: libdpa4c_train_v7.so must NOT link against libmusart!" >&2
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# Step 2: Locate or whitebox-extract official MUSA 5.2.0 `mcc` + `lld`
# ---------------------------------------------------------------------------
if [[ -z "$MCC_BIN" ]]; then
  echo "[build_train_v7_mubin] mcc not preinstalled; extracting official SHA-256-pinned MUSA 5.2.0 .deb packages into $TMP_WORK/musa-sdk..."
  SDK_DIR="$TMP_WORK/musa-sdk"
  mkdir -p "$SDK_DIR"
  python3 - "$SDK_DIR" <<'PYEOF'
import concurrent.futures
import ctypes as C
import hashlib
import io
import os
import shutil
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
    print(f"[build_train_v7_mubin] Downloading {pkg_name}...", flush=True)
    download_range(BASE_URL + pkg_name, pkg_path)
    actual_sha = sha256_file(pkg_path)
    if actual_sha != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {pkg_name}: got {actual_sha}, expected {expected_sha}")
    # Pure-Python ar + libzstd extractor (T4-r4 BusyBox dpkg-deb silently extracts 0 files on .zst)
    n_files = extract_deb(pkg_path, sdk_dir)
    if n_files <= 0:
        raise RuntimeError(f"Extracted 0 files from {pkg_name}")
    pkg_path.unlink(missing_ok=True)
    print(f"[build_train_v7_mubin] Verified & extracted {pkg_name} (sha256={actual_sha[:12]}..., members={n_files})", flush=True)

bin_entries = []
for root, _, files in os.walk(sdk_dir):
    if Path(root).name == "bin":
        for name in sorted(files):
            p = Path(root) / name
            info = f" -> {os.readlink(p)}" if p.is_symlink() else f" ({p.stat().st_size} B)"
            bin_entries.append(f"  {p.relative_to(sdk_dir)}{info}")
print(f"[build_train_v7_mubin] Extracted SDK bin inventory ({len(bin_entries)} entries):", flush=True)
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
    echo "[build_train_v7_mubin] ERROR: mcc/clang binary not found after extracting MUSA 5.2.0 packages!" >&2
    exit 1
  fi
fi

LLD_BIN=""
for cand in \
  "$MUSA_ROOT/bin/lld" \
  "$MUSA_ROOT/bin/ld.lld" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/bin/lld}" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/bin/ld.lld}" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/usr/local/musa-5.2/bin/lld}" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/usr/local/musa-5.2/bin/ld.lld}" \
  "/opt/dpa-fast/musa/bin/lld" \
  "/opt/dpa-fast/musa/bin/ld.lld"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    LLD_BIN="$cand"
    break
  fi
done
if [[ -z "$LLD_BIN" ]]; then
  echo "[build_train_v7_mubin] ERROR: lld binary not found under $MUSA_ROOT/bin or /opt/dpa-fast/musa/bin" >&2
  exit 1
fi

LLC_BIN=""
for cand in \
  "$MUSA_ROOT/bin/llc" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/bin/llc}" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/usr/local/musa-5.2/bin/llc}" \
  "/opt/dpa-fast/musa/bin/llc"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    LLC_BIN="$cand"
    break
  fi
done
if [[ -z "$LLC_BIN" ]]; then
  echo "[build_train_v7_mubin] ERROR: llc binary not found under $MUSA_ROOT/bin or /opt/dpa-fast/musa/bin" >&2
  exit 1
fi

echo "[build_train_v7_mubin] MUSA_ROOT=$MUSA_ROOT MCC=$MCC_BIN LLC=$LLC_BIN LLD=$LLD_BIN"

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


TMP_MUBIN="$TMP_WORK/dpa4c_train_v7.mubin"
TMP_MANIFEST="$TMP_WORK/build_manifest_v7.json"

# The header is the kernel and kernarg allowlist for all six translation units.
python3 - "$ABI_HDR" "$TMP_WORK" <<'PYEOF'
import json, re, sys
from pathlib import Path
header, temp = map(Path, sys.argv[1:])
source = header.read_text()
if not re.search(r"^#define DPA4C_TRAIN_V7_ABI_VERSION 2897$", source, re.M):
    raise RuntimeError("expected training ABI 2897")
groups = [[] for _ in range(24)]
layout = {}
special = {
    "b3_raw96_s8_djet_eppf_nofence_prod": (4, "B3R", 13, 768),
    "b3_plan32_s8_t2_djet_nofence_prod": (4, "B3", 13, 768),
    "canonicalize": (4, "CANON", 11, 256),
    "b0_t3_djet_prod": (4, "B0D", 15, 256),
    "b1_oct8_raw_single_djet_prod": (4, "B1R", 21, 768),
    "b3_raw96_s8_djet_eppf_prod": (4, "B3R", 13, 768),
    "b4_w24_adapt_8_16": (4, "B4T", 15, 256),
    "b4_w24_adapt_8_16_prod": (4, "B4T", 15, 256),
    "b5_w25_coal_t3": (4, "B5", 13, 256),
    "b0_t2_flat_djet_prod": (4, "B0F", 13, 256),
    "b1_plan32_s8_t2_djet_prod": (4, "B1", 21, 768),
    "b3_plan32_s8_t2_djet_prod": (4, "B3", 13, 768),
    "b4_twin_t2_prod": (4, "B4T", 15, 256),
    "b5_w25_warp_t2": (4, "B5", 13, 256),
    "b0_a08_w28_nat_prod": (5, "B0A", 14, 256),
    "b1_a08_w28_nat_prod": (5, "B1N", 22, 768),
    "b1_a08_rp_v16_prod": (5, "B1N", 22, 768),
    "b0_a08_w27_fact_prod": (5, "B0A", 14, 256),
    "b1_a08_w27_nofact_prod": (5, "B1J", 21, 768),
    "b3_a08_w27_combo_prod": (5, "B3L", 21, 768),
    "b3_a08_w26_pre_v4_diag": (5, "B3P", 21, 768),
    "b4_a08_w26_v4_prod": (5, "B4N", 14, 256),
    "b4_a08_w26_v4_diag": (5, "B4N", 14, 256),
    "b0_a01_1bar_prod": (6, "B0D", 15, 256),
    "b1_a01_s6h_prod": (6, "B1R", 21, 768),
    "b0_g06_rw0pack_prod": (6, "B0F", 13, 256),
    "b5_g06_rw0pack_t2": (6, "B5", 13, 256),
    "b5_g06_rw0pack_diag_t2": (6, "B5", 13, 256),
    "b0_a08_1bar_pack_prod": (6, "B0A", 14, 256),
    "b3_a08_4l_q2_prod": (6, "B3F", 22, 768),
    "b4_a08_w26_pack_prod": (6, "B4N", 14, 256),
    "b4_a08_w26_pack_diag": (6, "B4N", 14, 256),
    "b4_a08_w6_xor16_prod": (6, "B4N", 14, 256),
    "b0_g06_w6_p_prod": (7, "B0F", 13, 256),
    "b1_a01_pkt_round4_prod": (7, "B1RE", 22, 768),
    "b1_g06_o_prod": (7, "B1", 21, 768),
    "b3_a01_r64_pkt_prod": (7, "B3RE", 14, 768),
    "b3_g06_r64_pre_prod": (7, "B3", 13, 768),
    "b4_a01_fitpre_prod": (7, "B4T", 15, 256),
    "b4_g06_o_prod": (7, "B4T", 15, 256),
    "b0_a08_ilp_v2_60_prod": (8, "B0A", 14, 256),
    "b3_a08_ilp_v2_80_prod": (8, "B3F", 22, 768),
    "b4_a08_ai_fast_ilp_v2_96_prod": (8, "B4N", 14, 256),
    "b3_a08_rpcache_0bar_ilp_v2_80_prod": (8, "B3F", 22, 768),
    "b1_a01_ilp_prod": (9, "B1RE", 22, 768),
    "b2_a01_ilp_prod": (9, "B2S", 10, 288),
    "b2_g06_ilp_prod": (9, "B2", 10, 128),
    "b4_g06_ilp_prod": (9, "B4T", 15, 256),
    "b0_g06_ilp_v2_prod": (10, "B0F", 13, 256),
    "b1_g06_ilp_v2_prod": (10, "B1", 21, 768),
    "b3_g06_ilp_v2_prod": (10, "B3", 13, 768),
    "b5_g06_coal61_ilp_v2_prod": (10, "B5", 13, 256),
    "b3_a01_ilp_v2_prod": (10, "B3RE", 14, 768),
    "b4_a01_ilp_v2_prod": (10, "B4T", 15, 256),
    "b5_a01_u4_ilp_v2_prod": (10, "B5", 13, 256),
    "b23_g06_ilp_v2_prod": (10, "B23G", 18, 768),
    "b1_g06_rp_ilp_v2_prod": (10, "B1", 21, 768),
    "b0_a08_ag4_prod": (11, "B0A", 14, 256),
    "b4_a08_ag4_prod": (11, "B4N", 14, 256),
    "b1_a08_ag4_prod": (12, "B1N", 22, 768),
    "b0_a01_lead_prod": (14, "B0FC", 14, 256),
    "b1_a01_lead_prod": (15, "B1LEAD", 16, 768),
    "b2_a01_lead_prod": (14, "B2LEAD", 9, 288),
    "b3_a01_lead_prod": (16, "B3FSELF", 16, 768),
    "b4_a01_lead_prod": (14, "B4T", 15, 256),
    "b5_a01_lead_prod": (14, "B5", 13, 256),
    "b0_g06_ag5_prod": (17, "B0AG5", 21, 768),
    "b3_g06_ag5_prod": (18, "B3G06_3L", 22, 768),
    "b4_g06_ag5_prod": (19, "B4N", 14, 256),
    "b5_g06_ag5_prod": (20, "B5", 13, 256),
    "b0_a08_al3_prod": (21, "B0AL3", 23, 1024),
    "b3_a08_al3_prod": (22, "B3A", 22, 768),
    "b4_a08_al3_prod": (23, "B4N", 14, 256),
    "b3_a08_ag4_prod": (13, "B3A", 22, 768),
    "b0_t3": (3, "B0", 13, 256),
    "b0_t2_clear": (3, "B0C", 14, 256),
    "b1_a08_ord_jz": (3, "B1O", 23, 768),
    "b1_a08_eff_jac": (3, "B1E", 23, 768),
    "b2_a08_eff_jac": (3, "B2E", 9, 768),
    "b3_a08_jac_64t_base": (3, "B3S", 19, 768),
    "b3_a08_jac_64t": (3, "B3S", 19, 768),
    "b4_s8_1w_rad_split": (3, "B4S", 16, 256),
    "b3_raw96_s8_base": (1, "B3R", 13, 768),
    "b3_raw96_s8": (1, "B3R", 13, 768),
    "b3_raw96_s8_t2": (1, "B3R", 13, 768),
    "b5_wide61_64s_t2_base": (2, "B5", 13, 256),
    **{f"b5_wide61_64s_t{t}": (2, "B5", 13, 256) for t in (1, 2, 3)},
}
for tu, entry, sig, count, threads in re.findall(
        r"^    X\((\d+), (b\w+|canonicalize), (B\w+|CANON), (\d+), (\d+)\)", source, re.M):
    name = ("dpa4c_train_v7_" if "_a08_" in entry else "dpa4c_v7_")+entry
    sizes = [8]*int(count) + ([] if entry == "canonicalize" else [4]*6)
    if name in layout or entry[:2].upper() != sig[:2] or not 32 < sum(sizes) <= 208:
        raise RuntimeError(f"invalid kernel signature {name}")
    if int(tu) >= 4 or entry in special or "_a08_" in entry or entry.startswith(("b3_raw", "b5_wide")):
        if special.pop(entry, None) != (int(tu), sig, int(count), int(threads)):
            raise RuntimeError(f"invalid training entry {entry}")
    groups[int(tu)].append(name)
    layout[name] = sizes
if special:
    raise RuntimeError(f"missing training entries {sorted(special)}")
if list(map(len, groups)) != [17, 17, 18, 10, 14, 9, 10, 7, 4, 4, 9, 2, 1, 1, 4, 1, 1, 1, 1, 1, 1, 1, 1, 1] or max(map(len, groups)) > 18:
    raise RuntimeError("unexpected training TU split")
for i, group in enumerate(groups):
    (temp/f"tu{i}.csv").write_text(",".join(group))
(temp/"layout.json").write_text(json.dumps(layout))
PYEOF

# Check all entry points from the same late MIR stream as the linked object.
check_machine_loads() {
  python3 -c '
import json, re, sys
expected = set(sys.argv[1].split(","))
forbidden = re.compile(
    rb"LMA_LD_(B256|B128|U64|B64|F64|S64)_BST[34]|LMA_ST_(B256|B128|U64|B64|F64|S64)_BST[34]|LSU_LD_B256|"
    rb"\bLSU[._][\w.]*(?:B256|B512|BST[34])|\bLMA[._](?:LD|ST)[._](?:B256|B128|U64|B64|F64|S64)[._]BST[34]"
    rb"|\bLMA[._][\w.]*B256|FMA[._][\w.]*BST4|B512|PRIVATE|\.fake|VOLATILE|EARLY[._]FMOVC[._]BST2|INLINEASM|TF32|WMMA|BF16|FP16|__half", re.I
)
forbidden_a08_bf16 = re.compile(
    rb"LMA_LD_(B256|B128|U64|B64|F64|S64)_BST[34]|LMA_ST_(B256|B128|U64|B64|F64|S64)_BST[34]|LSU_LD_B256|"
    rb"\bLSU[._][\w.]*(?:B256|B512|BST[34])|\bLMA[._](?:LD|ST)[._](?:B256|B128|U64|B64|F64|S64)[._]BST[34]"
    rb"|\bLMA[._][\w.]*B256|FMA[._][\w.]*BST4|B512|PRIVATE|\.fake|VOLATILE|EARLY[._]FMOVC[._]BST2|INLINEASM|TF32|FP16|__half", re.I
)
forbidden_g06_fp16 = re.compile(
    rb"LMA_LD_(B256|B128|U64|B64|F64|S64)_BST[34]|LMA_ST_(B256|B128|U64|B64|F64|S64)_BST[34]|LSU_LD_B256|"
    rb"\bLSU[._][\w.]*(?:B256|B512|BST[34])|\bLMA[._](?:LD|ST)[._](?:B256|B128|U64|B64|F64|S64)[._]BST[34]"
    rb"|\bLMA[._][\w.]*B256|FMA[._][\w.]*BST4|B512|PRIVATE|\.fake|VOLATILE|EARLY[._]FMOVC[._]BST2|INLINEASM|TF32|BF16|\bSQMMA\w*|\bBFMMA\w*|\bTFMMA\w*", re.I
)
BF16_TRAIN_ALLOWED = {"dpa4c_train_v7_b0_a08_al3_prod", "dpa4c_train_v7_b3_a08_al3_prod"}
FP16_TRAIN_ALLOWED = {"dpa4c_v7_b0_g06_ag5_prod", "dpa4c_v7_b3_g06_ag5_prod", "dpa4c_v7_b1_a01_lead_prod", "dpa4c_v7_b3_a01_lead_prod"}
wide = re.compile(rb"\bLMA[._](LD|ST)[._](B256|B128|U64|B64|F64|S64)"
                  rb"(?:[._]BST(\d+))?[._](NOIDX|IDX)\b", re.I)

def violations(line, kname=None):
    pat = (forbidden_a08_bf16 if kname in BF16_TRAIN_ALLOWED else
           forbidden_g06_fp16 if kname in FP16_TRAIN_ALLOWED else forbidden)
    for hit in pat.finditer(line):
        yield hit[0]
    for start in re.finditer(rb"\bLMA[._](?:LD|ST)[._](?:B256|B128|U64|B64|F64|S64)(?=[._\s]|$)", line, re.I):
        if not wide.match(line, start.start()):
            yield b"unrecognized wide LMA"
    for m in wide.finditer(line):
        op, width, bst, mode = m.groups()
        size = {b"B256":32, b"B128":16}.get(width.upper(), 8)
        # [store value,] [index, scale,] byte offset, burst stride, ...
        pos = int(op.upper() == b"ST") + 2*int(mode.upper() == b"IDX")
        operands = line[m.end():].split(b"::", 1)[0].split(b",")
        fields = (b"offset", b"stride") if int(bst or 1) >= 2 else (b"offset",)
        for index, field in enumerate(fields, pos):
            try:
                value = int(operands[index], 0)
            except (IndexError, ValueError):
                yield m[0] + b" invalid " + field
            else:
                if value % size:
                    yield m[0] + b" misaligned " + field

div = re.compile(rb"(?<![A-Z0-9])(?:DFDIV|DDIV|FDIV[._]?(?:D|F?64)|DIV[._]F64|F64[._]DIV|__divdf3)\w*"
                 rb"|\bfdiv\b[^\n]*\bdouble\b", re.I)
counts = dict.fromkeys(expected, 0)
# Count aligned scalar bursts as well as the vector bursts caught above.
burst4 = dict.fromkeys(expected, 0)
burst4_re = re.compile(rb"BST[._]?4(?=[._\s]|$)", re.I)
insts = dict.fromkeys(expected, 0)
barriers = dict.fromkeys(expected, 0)
ld, st = dict.fromkeys(expected, 0), dict.fromkeys(expected, 0)
# Scheduled opcodes only, excluding labels, CFG metadata and debug pseudos.
opcode = re.compile(rb"^(?:[a-z][a-z0-9_-]*\s+)*([A-Z][A-Z0-9_.]*)(?=\s|$)")
vector_load = re.compile(rb"\bLSU[._]LD[._]B128(?=[._\s]|$)", re.I)
loads = dict.fromkeys(expected, 0)
seen, bad = set(), set()
kernel = None
for line in sys.stdin.buffer:
    if line.startswith(b"# Machine code for function "):
        if kernel is not None:
            sys.exit(f"mp_31 truncated MIR for {kernel}")
        kernel = line.split(b":", 1)[0].split()[-1].decode()
        body = False
    elif line.startswith(b"# End machine code"):
        if kernel is None or not body or line.strip() != f"# End machine code for function {kernel}.".encode():
            sys.exit(f"mp_31 incomplete MIR for {kernel}")
        if not kernel.endswith("_ConstCalcProg"):
            if kernel in seen:
                sys.exit(f"duplicate MIR body for {kernel}")
            seen.add(kernel)
        kernel = None
    elif kernel is not None:
        body |= bool(line.strip())
        if kernel.endswith("_ConstCalcProg"):
            continue
        if kernel in counts:
            counts[kernel] += len(div.findall(line))
            code = line.split(b"::", 1)[0].strip().rpartition(b" = ")[2]
            burst4[kernel] += len(burst4_re.findall(code))
            match = opcode.match(code)
            if match and not match[1].startswith((b"DBG_", b"CFI_", b"BUNDLE", b"KILL", b"IMPLICIT_DEF")):
                if kernel == "dpa4c_v7_canonicalize" and re.match(
                        rb"(?:D?F(?:ADD|SUB|MUL|MA|MAD|DIV|RCP|SQRT)|LMA[._]ST[._]|ASYNC[._]SYNC|BAR[._])", match[1]):
                    sys.exit(f"unexpected display opcode {match[1]}")
                insts[kernel] += 1
                barriers[kernel] += match[1] in (b"ASYNC_SYNC", b"ASYNC.SYNC")
                ld[kernel] += match[1].startswith((b"LSU_LD", b"LSU.LD"))
                st[kernel] += match[1].startswith((b"LSU_ST", b"LSU.ST"))
        if kernel in loads:
            loads[kernel] += len(vector_load.findall(line.split(b"::", 1)[0]))
        for token in violations(line, kernel):
            hit = (kernel, token.decode())
            if hit not in bad and len(bad) < 12:
                print(kernel, hit[1], line.decode(errors="replace").strip(), file=sys.stderr)
            bad.add(hit)
    elif not line.startswith(b"# ***"):
        sys.stderr.buffer.write(line)
if kernel is not None or bad or expected != seen:
    sys.exit(f"mp_31 MIR audit failed, forbidden={sorted(bad)} mismatch={sorted(expected^seen)} unfinished={kernel}")
for name, count in sorted(counts.items()):
    print(f"  [MIR] {name} DFDIV={count} FP64_divisions={count} mir_insts={insts[name]} "
          f"LSU_LD={ld[name]} LSU_ST={st[name]} CTA_barriers={barriers[name]}")
    if name.endswith("_nofence_prod"):
        control = name.replace("_nofence_prod", "_prod")
        if (barriers.get(control), barriers[name]) != (12, 11):
            sys.exit(f"expected 12 -> 11 CTA barriers in {name}")
    if burst4[name]:
        sys.exit(f"scheduled BST4 in {name}: {burst4[name]}")
    if not insts[name]:
        sys.exit(f"no scheduled instructions in {name}")
    if count:
        sys.exit(f"device FP64 division in {name}")
for name, count in sorted(loads.items()):
    print(f"  [MIR] {name} LD128={count}")
    entry = name.split("_v7_", 1)[1]
    target = {"b0_t3": 4, "b0_t3_djet_prod": 4, "b1_oct8_raw_single_djet_prod": 22,
              "b3_raw96_s8_djet_eppf_prod": 19, "b5_wide61_64s_t2": 3, "b5_wide61_64s_t3": 3,
              "b1_plan32_s8_t2_djet_prod": 19, "b3_plan32_s8_t2_djet_prod": 17,
              "b3_a08_w26_pre_v4_diag": 28,
              "b4_a08_w26_v4_prod": 24, "b4_a08_w26_v4_diag": 24}.get(entry)
    minimum = {"b5_w25_coal_t3": 3, "b1_a08_w27_nofact_prod": 19, "b1_a08_w28_nat_prod": 19, "b1_a08_rp_v16_prod": 19,
               "b3_a08_w27_combo_prod": 28, "b0_g06_w6_p_prod": 4, "b0_g06_ilp_v2_prod": 4,
               "b1_a01_pkt_round4_prod": 14, "b1_a01_ilp_prod": 14,
               "b1_g06_o_prod": 14, "b1_g06_ilp_v2_prod": 14, "b1_g06_rp_ilp_v2_prod": 14,
               "b3_a01_r64_pkt_prod": 14, "b3_a01_ilp_v2_prod": 14,
               "b3_g06_r64_pre_prod": 14, "b3_g06_ilp_v2_prod": 14, "b23_g06_ilp_v2_prod": 14,
               "b5_g06_coal61_ilp_v2_prod": 3, "b5_a01_u4_ilp_v2_prod": 3}.get(entry, int(entry.startswith("b5_wide61_64s_t")))
    if count < minimum or (target is not None and count != target):
        sys.exit(f"unexpected LD128 count in {name}: {count}")
with open(sys.argv[2], "w") as out:
    json.dump({k: dict(banned_MIR=0, DFDIV=counts[k], BST4=burst4[k], mir_insts=insts[k],
                       callee_insts=0, LSU_LD=ld[k], LSU_ST=st[k], LD128=loads[k], cta_barriers=barriers[k])
               for k in expected}, out)
' "$1" "$dir.mir.json"
}

compile_object() {
  if [[ "$tu" == "8" || "$tu" == "10" || "$tu" == "11" || "$tu" == "12" || "$tu" == "13" || "$tu" -ge 14 ]]; then
    local recolor_py="$SCRIPT_DIR/mir_recolor_4bank_v2.py"
    local tu_src="$MU_SRC"
    local tu_defs=("-DV7_TU=$tu")
    local extra_mcc=()
    local restarts=24
    local extra_merge=()
    local llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 -fp-contract=fast -disable-machine-licm -mtgpu-load-store-opt=false -mtgpu-if-convert -misched=mtgpu-max-ilp)
    if [[ "$tu" == "11" ]]; then
      tu_defs=(-DV7_TU=8 -DV7_AG4_ONLY=11)
      restarts=5
      extra_merge=(--verify-helper-counts)
    elif [[ "$tu" == "12" ]]; then
      tu_defs=(-DV7_TU=5 -DV7_AG4_VEC_LAYOUT=1 -DV7_AG4_ONLY=12)
      restarts=5
      extra_merge=(--verify-helper-counts)
    elif [[ "$tu" == "13" ]]; then
      tu_defs=(-DV7_TU=8 -DV7_AG4_VEC_LAYOUT=1 -DV7_AG4_ONLY=13)
      restarts=5
      extra_merge=(--verify-helper-counts)
    elif [[ "$tu" -ge 14 && "$tu" -le 16 ]]; then
      tu_defs=(-DV7_TU=10 "-DV7_LEAD_ONLY=$tu")
      if [[ "$tu" == "14" ]]; then
        llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 -fp-contract=fast -disable-machine-licm -mtgpu-load-store-opt=false -mtgpu-load-store-vectorizer=false -mtgpu-combine-fadd-with-burst=false -mtgpu-combine-instr-with-burst=false -mtgpu-if-convert -misched=mtgpu-max-ilp)
      elif [[ "$tu" == "16" ]]; then
        tu_defs+=(-DV7_AG4_VEC_LAYOUT=1)
        llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 -fp-contract=fast -disable-machine-licm -mtgpu-load-store-opt=false -mtgpu-combine-fadd-with-burst=false -mtgpu-combine-instr-with-burst=false -mtgpu-if-convert -misched=mtgpu-max-ilp)
      else
        tu_defs+=(-DV7_AG4_VEC_LAYOUT=1)
      fi
      extra_mcc=(-Wno-invalid-offsetof -Wno-unused-parameter -Wno-unused-function -Wno-unused-variable -Wno-sign-compare)
      restarts=4
      extra_merge=(--verify-helper-counts)
    elif [[ "$tu" -ge 17 && "$tu" -le 20 ]]; then
      tu_defs=()
      restarts=4
      extra_merge=(--verify-helper-counts)
      if [[ "$tu" == "17" ]]; then
        tu_src="$SCRIPT_DIR/v18_units/g06_ag5_b0.mu"
        extra_mcc=(-Wno-invalid-offsetof -Wno-unused-parameter -Wno-unused-function -Wno-unused-variable -Wno-sign-compare)
        llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 -fp-contract=fast -disable-machine-licm -mtgpu-load-store-opt=false -mtgpu-if-convert -misched=mtgpu-max-ilp)
      elif [[ "$tu" == "18" ]]; then
        tu_src="$SCRIPT_DIR/v18_units/g06_ag5_b3.mu"
        extra_mcc=(-Wno-invalid-offsetof -Wno-unused-parameter -Wno-unused-function -Wno-unused-variable -Wno-sign-compare)
        llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 -fp-contract=fast -disable-machine-licm -mtgpu-load-store-opt=false -mtgpu-combine-fadd-with-burst=false -mtgpu-combine-instr-with-burst=false -mtgpu-if-convert -misched=mtgpu-max-ilp)
      elif [[ "$tu" == "19" ]]; then
        tu_src="$SCRIPT_DIR/v18_units/g06_ag5_b4.mu"
        extra_mcc=(-fno-vectorize -fno-slp-vectorize -Wno-invalid-offsetof -Wno-unused-parameter -Wno-unused-function -Wno-unused-variable -Wno-sign-compare)
        llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 -fp-contract=fast -disable-machine-licm -disable-postra-machine-licm -mtgpu-load-store-opt=false -mtgpu-load-store-vectorizer=false -mtgpu-combine-fadd-with-burst=false -mtgpu-combine-instr-with-burst=false -mtgpu-if-convert -misched=mtgpu-max-ilp)
      else
        tu_src="$SCRIPT_DIR/v18_units/g06_ag5_b5.mu"
        llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 -fp-contract=fast -disable-machine-licm -mtgpu-load-store-opt=false -mtgpu-combine-fadd-with-burst=false -mtgpu-combine-instr-with-burst=false -mtgpu-if-convert -misched=mtgpu-max-ilp)
      fi
    elif [[ "$tu" -ge 21 ]]; then
      tu_defs=()
      restarts=4
      extra_merge=(--verify-helper-counts)
      extra_mcc=(-Wno-invalid-offsetof -Wno-unused-parameter -Wno-unused-function -Wno-unused-variable -Wno-sign-compare)
      llc_flags=(-O3 -march=mtgpu -mcpu=mp_31 -fp-contract=fast -mtgpu-load-store-opt=false -mtgpu-combine-fadd-with-burst=false -mtgpu-combine-instr-with-burst=false -disable-machine-licm -misched=mtgpu-max-ilp -mtgpu-if-convert)
      if [[ "$tu" == "21" ]]; then
        tu_src="$SCRIPT_DIR/v18_units/a08_al3_b0.mu"
      elif [[ "$tu" == "22" ]]; then
        tu_src="$SCRIPT_DIR/v18_units/a08_al3_b3.mu"
      else
        tu_src="$SCRIPT_DIR/v18_units/a08_al3_b4.mu"
        extra_mcc=(-fno-slp-vectorize -Wno-invalid-offsetof -Wno-unused-parameter -Wno-unused-function -Wno-unused-variable -Wno-sign-compare)
      fi
    fi
    run_mcc "${tu_defs[@]}" -O3 -std=c++17 -Wall -Wextra -Werror \
      -Wno-unknown-pragmas -Wno-unused-command-line-argument -Wno-pass-failed \
      "${extra_mcc[@]}" \
      -x musa --musa-device-only --offload-arch=mp_31 \
      "--musa-path=$MUSA_ROOT" --musa-path-ignore-env \
      "-I$SCRIPT_DIR" -isystem "$MUSA_ROOT/include" \
      -fgpu-rdc "${SYS_INC_FLAGS[@]}" "$@" \
      -S -emit-llvm "$tu_src" -o "$dir.ll" 2>"$err" || return 1
    if [[ "$tu" -ge 14 ]]; then
      printf "%s\n" "${llc_flags[@]}" > "$dir.flags" || return 1
    fi
    if [[ "$tu" == "15" || "$tu" == "16" || "$tu" == "17" || "$tu" == "18" || "$tu" == "21" || "$tu" == "22" ]]; then
      run_llc "${llc_flags[@]}" -print-after=mtgpu-linear-scan-fence-setting \
        -filetype=obj "$dir.ll" -o "$TMP_OBJ" 2>"$dir.llc.log" || return 1
      check_machine_loads "$kernels" <"$dir.llc.log" 2>"$err" || return 1
      return 0
    fi
    local caps=''
    if [[ "$tu" == "8" ]]; then
      caps='{"dpa4c_train_v7_b0_a08_ilp_v2_60_prod":60,"dpa4c_train_v7_b3_a08_ilp_v2_80_prod":80,"dpa4c_train_v7_b4_a08_ai_fast_ilp_v2_96_prod":96,"dpa4c_train_v7_b3_a08_rpcache_0bar_ilp_v2_80_prod":80}'
    elif [[ "$tu" == "11" ]]; then
      caps='{"dpa4c_train_v7_b0_a08_ag4_prod":112,"dpa4c_train_v7_b4_a08_ag4_prod":152}'
    elif [[ "$tu" == "12" ]]; then
      caps='{"dpa4c_train_v7_b1_a08_ag4_prod":160}'
    elif [[ "$tu" == "13" ]]; then
      caps='{"dpa4c_train_v7_b3_a08_ag4_prod":160}'
    elif [[ "$tu" == "14" ]]; then
      caps='{"dpa4c_v7_b0_a01_lead_prod":56,"dpa4c_v7_b2_a01_lead_prod":40,"dpa4c_v7_b4_a01_lead_prod":60,"dpa4c_v7_b5_a01_lead_prod":64}'
    elif [[ "$tu" == "15" ]]; then
      caps='{"dpa4c_v7_b1_a01_lead_prod":80}'
    elif [[ "$tu" == "16" ]]; then
      caps='{"dpa4c_v7_b3_a01_lead_prod":80}'
    elif [[ "$tu" == "17" ]]; then
      caps='{"dpa4c_v7_b0_g06_ag5_prod":80}'
    elif [[ "$tu" == "18" ]]; then
      caps='{"dpa4c_v7_b3_g06_ag5_prod":80}'
    elif [[ "$tu" == "19" ]]; then
      caps='{"dpa4c_v7_b4_g06_ag5_prod":80}'
    elif [[ "$tu" == "20" ]]; then
      caps='{"dpa4c_v7_b5_g06_ag5_prod":72}'
    elif [[ "$tu" == "21" ]]; then
      caps='{"dpa4c_train_v7_b0_a08_al3_prod":160}'
    elif [[ "$tu" == "22" ]]; then
      caps='{"dpa4c_train_v7_b3_a08_al3_prod":160}'
    elif [[ "$tu" == "23" ]]; then
      caps='{"dpa4c_train_v7_b4_a08_al3_prod":128}'
    else
      caps='{"dpa4c_v7_b0_g06_ilp_v2_prod":52,"dpa4c_v7_b1_g06_ilp_v2_prod":80,"dpa4c_v7_b1_g06_rp_ilp_v2_prod":80,"dpa4c_v7_b3_g06_ilp_v2_prod":80,"dpa4c_v7_b5_g06_coal61_ilp_v2_prod":40,"dpa4c_v7_b3_a01_ilp_v2_prod":80,"dpa4c_v7_b4_a01_ilp_v2_prod":60,"dpa4c_v7_b5_a01_u4_ilp_v2_prod":48,"dpa4c_v7_b23_g06_ilp_v2_prod":80}'
    fi
    run_llc "${llc_flags[@]}" -filetype=obj "$dir.ll" -o "$dir.ref.o" 2>"$err" || return 1
    run_llc "${llc_flags[@]}" -stop-after=postmisched "$dir.ll" -o "$dir.pre.mir" 2>"$err" || return 1
    if grep -Eq '\b(TCE_[A-Z0-9_]+|BFMMA|FMMA|TFMMA|CVT[._][A-Z0-9_]*16)\b' "$dir.pre.mir"; then
      echo "ERROR: TU $tu .pre.mir contains WMMA/CVT16 forbidden for mir_recolor!" >&2
      return 1
    fi
    PYTHONHASHSEED=0 python3 -B "$recolor_py" recolor \
      "$dir.pre.mir" "$dir.id.verified" --profile train --caps-json "$caps" \
      --mode identity --llc-out "$dir.id.mir" --restarts 1 --hot-weight 10 --seed 310 --align exact \
      2>"$err" || return 1
    PYTHONHASHSEED=0 python3 -B "$recolor_py" verify \
      "$dir.pre.mir" "$dir.id.verified" --profile train --caps-json "$caps" --llc-in "$dir.id.mir" \
      2>"$err" || return 1
    run_llc "${llc_flags[@]}" -verify-machineinstrs \
      -x mir -start-after=postmisched -filetype=obj "$dir.id.mir" -o "$dir.id.o" 2>"$err" || return 1
    PYTHONHASHSEED=0 python3 -B "$recolor_py" recolor \
      "$dir.pre.mir" "$dir.web.verified" --profile train --caps-json "$caps" \
      --mode web --llc-out "$dir.post.mir" --stats-json "$OUT_DIR/mir_4bank_stats_tu${tu}.json" \
      --restarts "$restarts" --hot-weight 10 --seed 310 --align exact \
      2>"$err" || return 1
    PYTHONHASHSEED=0 python3 -B "$recolor_py" verify \
      "$dir.pre.mir" "$dir.web.verified" --profile train --caps-json "$caps" --llc-in "$dir.post.mir" \
      2>"$err" || return 1
    run_llc "${llc_flags[@]}" -verify-machineinstrs -print-after=mtgpu-linear-scan-fence-setting \
      -x mir -start-after=postmisched -filetype=obj "$dir.post.mir" -o "$dir.raw.o" 2>"$dir.llc.log" || return 1
    check_machine_loads "$kernels" <"$dir.llc.log" 2>"$err" || return 1
    PYTHONHASHSEED=0 python3 -B "$recolor_py" merge-note \
      "$dir.ref.o" "$dir.raw.o" "$TMP_OBJ" --profile train --caps-json "$caps" \
      --source-mir "$dir.pre.mir" --verified-mir "$dir.web.verified" --llc-in "$dir.post.mir" \
      --post-mir "$dir.llc.log" --reference-replay "$dir.id.o" "${extra_merge[@]}" \
      2>"$err" || return 1
    return 0
  fi
  local extra_mllvm=()
  if [[ "$tu" == "9" ]]; then
    extra_mllvm+=(-mllvm -misched=mtgpu-max-ilp)
  fi
  run_mcc "-DV7_TU=$tu" -O3 -std=c++17 -Wall -Wextra -Werror \
    -Wno-unknown-pragmas -Wno-unused-command-line-argument -Wno-pass-failed \
    -x musa --musa-device-only --offload-arch=mp_31 \
    "--musa-path=$MUSA_ROOT" --musa-path-ignore-env \
    "-I$SCRIPT_DIR" -isystem "$MUSA_ROOT/include" \
    -mllvm -disable-machine-licm -fgpu-rdc "${SYS_INC_FLAGS[@]}" "$@" \
    -mllvm -mtgpu-load-store-opt=false -mllvm -mtgpu-if-convert "${extra_mllvm[@]}" \
    -c "$MU_SRC" -o "$TMP_OBJ" -mllvm -print-after=mtgpu-linear-scan-fence-setting 2>&1 |
    check_machine_loads "$kernels" 2>"$err"
}

# Keep header retries private to the affected translation unit. All jobs
# finish and report their results even when another TU fails a hard gate.
build_tu() {
  local tu="$1" dir="$TMP_WORK/tu$1"
  local kernels TMP_OBJ="$dir.o" err="$dir.err" shim="$dir.shim" round miss
  kernels="$(cat "$dir.csv")"
  if compile_object; then return 0; fi
  if ! grep -q 'file not found' "$err"; then cat "$err" >&2; return 1; fi
  create_cxx_shim "$shim"
  for round in {1..8}; do
    if compile_object -isystem "$shim"; then return 0; fi
    miss="$(python3 - "$err" <<'PYEOF'
import re, sys
from pathlib import Path
txt = Path(sys.argv[1]).read_text(encoding="utf-8", errors="ignore")
m = re.search(r"fatal error:\s*'((?:bits|sys)/[A-Za-z0-9_./-]+\.h)'\s+file not found", txt)
print(m.group(1) if m and ".." not in m.group(1) else "")
PYEOF
)"
    if [[ -z "$miss" || -f "$shim/$miss" ]]; then break; fi
    mkdir -p "$shim/$(dirname "$miss")"
    printf '/* auto-stub %s */\n' "$miss" >"$shim/$miss"
  done
  cat "$err" >&2
  return 1
}

# Wait for every TU, including siblings of a failed compiler or MIR audit.
pids=()
for tu in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23; do
  build_tu "$tu" >"$TMP_WORK/tu$tu.log" 2>&1 &
  pids+=("$!")
done
failed=0
failed_tus=()
for tu in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23; do
  pid="${pids[tu]}"
  if ! wait "$pid"; then
    echo "V7_TU=$tu compilation or MIR audit failed" >&2
    failed=1
    failed_tus+=("$tu")
  else
    echo "V7_TU=$tu MIR passed"
  fi
  cat "$TMP_WORK/tu$tu.log"
done
if ((failed)); then
  for tu in "${failed_tus[@]}"; do
    echo "=== FAILED V7_TU=$tu (tail) ===" >&2
    tail -n 40 "$TMP_WORK/tu$tu.log" >&2
  done
  exit 1
fi

# Audit the linked module. The input files must be relocatable mp_31 ELF.
python3 - "$TMP_WORK" "$TMP_MUBIN" "$TMP_MANIFEST" "$LLD_BIN" "$MUSA_ROOT/lib" "$SCRIPT_DIR" "$TMP_SO" <<'PYEOF'
import hashlib, json, os, struct, subprocess, sys
from pathlib import Path

temp, mubin, manifest = map(Path, sys.argv[1:4])
lld, musa_lib = sys.argv[4:6]
src, launcher = map(Path, sys.argv[6:])
layout = json.loads((temp/"layout.json").read_text())
req_syms = list(layout)
if len(req_syms) != 136:
    raise RuntimeError("expected 136 kernel names")
objects = [temp/f"tu{i}.o" for i in range(24)]


def check_header(buf, allowed):
    if (len(buf) < 64 or buf[:7] != b"\x7fELF\x02\x01\x01" or
            struct.unpack_from("<H", buf, 52)[0] != 64):
        raise RuntimeError("expected ELF64/LE v1")
    kind, machine, version = struct.unpack_from("<HHI", buf, 16)
    if kind not in allowed or machine != 253 or version != 1:
        raise RuntimeError(f"invalid ELF type={kind}, machine={machine}, version={version}")
    return kind

for obj in objects:
    check_header(obj.read_bytes(), (1,))
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = musa_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
flavor = ["-flavor", "gnu"] if Path(lld).name == "lld" else []
res = subprocess.run([lld, *flavor, "--no-undefined", "-shared", *map(str, objects), "-o", str(mubin)],
                     env=env, capture_output=True, text=True)
if res.returncode != 0:
    raise RuntimeError(f"lld failed rc={res.returncode}:\n{res.stderr}")

buf = mubin.read_bytes()
check_header(buf, (3,))  # Final artifact must be ET_DYN.
e_shoff = struct.unpack_from("<Q", buf, 40)[0]
e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", buf, 58)
if (e_shoff < 64 or e_shoff % 8 or e_shentsize != 64 or not 0 < e_shnum < 0xff00
        or e_shoff+64*e_shnum > len(buf) or e_shstrndx >= e_shnum):
    raise RuntimeError("invalid ELF section table")
sections = [struct.unpack_from("<IIQQQQIIQQ", buf, e_shoff + i * e_shentsize) for i in range(e_shnum)]

# Require code in the linked file even if all resource notes look valid.
SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_NOBITS, SHT_DYNSYM = 1, 2, 3, 8, 11
SHF_EXECINSTR, STT_FUNC = 4, 2
if any(sections[0]) or (e_shstrndx and sections[e_shstrndx][1] != SHT_STRTAB):
    raise RuntimeError("invalid null section or section name table")
for _, kind, _, _, off, size, _, _, _, _ in sections:
    if kind != SHT_NOBITS and size and (off < 64 or off+size > len(buf)
            or (off < e_shoff+64*e_shnum and off+size > e_shoff)):
        raise RuntimeError(f"invalid ELF section span {off}+{size}")

required = {name.encode("ascii") for name in req_syms}
found = set()
for _, kind, _, _, off, size, link, _, _, entsize in sections:
    if kind not in (SHT_SYMTAB, SHT_DYNSYM):
        continue
    if entsize != 24 or size % entsize or not 0 < link < e_shnum or sections[link][1] != SHT_STRTAB:
        raise RuntimeError("invalid ELF symbol table or string table link")
    start, length = sections[link][4:6]
    strings = buf[start:start+length]
    if not strings or strings[0] or strings[-1]:
        raise RuntimeError("malformed ELF string table")
    for pos in range(off, off+size, entsize):
        index, info, other, shndx, value, nbytes = struct.unpack_from("<IBBHQQ", buf, pos)
        if index >= length:
            raise RuntimeError("symbol name outside string table")
        name = strings[index:strings.index(b"\0", index)]
        if name not in required:
            continue
        if (info >> 4 not in (1, 2) or info & 15 != STT_FUNC or other & 3 not in (0, 3)
                or not nbytes or not 0 < shndx < e_shnum):
            raise RuntimeError(f"invalid kernel function symbol {name!r}")
        _, typ, flags, addr, _, span, *_ = sections[shndx]
        if (typ != SHT_PROGBITS or not flags & SHF_EXECINSTR or not span
                or value < addr or value+nbytes > addr+span):
            raise RuntimeError(f"kernel outside executable code {name!r}")
        found.add(name)
if found != required:
    raise RuntimeError(f"missing executable ELF functions {sorted(required-found)}")


def mp_unpack(b, pos):
    """Decode the compiler metadata without accepting overwritten map fields."""
    tag = b[pos]
    pos += 1
    if tag <= 0x7f or tag >= 0xe0:
        return (tag if tag <= 0x7f else tag-256), pos
    if tag in (0xc0, 0xc2, 0xc3):
        return {0xc0: None, 0xc2: False, 0xc3: True}[tag], pos
    if 0xca <= tag <= 0xd3:
        fmt = ">" + "fdBHIQbhiq"[tag-0xca]
        return struct.unpack_from(fmt, b, pos)[0], pos+struct.calcsize(fmt)
    if 0x80 <= tag <= 0xbf:
        length = tag & (31 if tag >= 0xa0 else 15)
    elif 0xc4 <= tag <= 0xc6 or 0xd9 <= tag <= 0xdf:
        fmt = ">" + ("BHI"[tag-0xc4] if tag <= 0xc6 else "BHIHIHI"[tag-0xd9])
        length = struct.unpack_from(fmt, b, pos)[0]
        pos += struct.calcsize(fmt)
    else:
        raise RuntimeError(f"invalid msgpack tag 0x{tag:02x}")
    if length > len(b)-pos:
        raise RuntimeError("truncated msgpack field")
    if 0x80 <= tag <= 0x8f or tag in (0xde, 0xdf):
        result = {}
        for _ in range(length):
            key, pos = mp_unpack(b, pos)
            if key in result:
                raise RuntimeError(f"duplicate msgpack key {key!r}")
            result[key], pos = mp_unpack(b, pos)
        return result, pos
    if 0x90 <= tag <= 0x9f or tag in (0xdc, 0xdd):
        items = []
        for _ in range(length):
            item, pos = mp_unpack(b, pos)
            items.append(item)
        return items, pos
    value = b[pos:pos+length]
    return (value if 0xc4 <= tag <= 0xc6 else value.decode("utf-8")), pos+length


notes = {}
for _, sh_type, _, _, sh_off, sh_sz, _, _, _, _ in sections:
    if sh_type != 7: continue
    p, end = sh_off, sh_off + sh_sz
    if end > len(buf):
        raise RuntimeError("truncated ELF notes")
    while p < end:
        if p+12 > end:
            raise RuntimeError("truncated note header")
        namesz, descsz, _ = struct.unpack_from("<III", buf, p); p += 12
        ds = p + ((namesz + 3) & ~3); de = ds + descsz; p = ds + ((descsz + 3) & ~3)
        if de > end or p > end:
            raise RuntimeError("truncated note descriptor")
        db = buf[ds:de]
        if b"mtgpu.kernels" not in db and b"amdhsa.kernels" not in db: continue
        meta, used = mp_unpack(db, 0)
        if used != len(db) or not isinstance(meta, dict):
            raise RuntimeError("invalid ELF kernel metadata")
        for kk in ("mtgpu.kernels", "amdhsa.kernels"):
            entries = meta.get(kk, [])
            if not isinstance(entries, list):
                raise RuntimeError("invalid ELF kernel list")
            for rec in entries:
                if not isinstance(rec, dict) or not isinstance(rec.get(".name"), str):
                    raise RuntimeError("invalid ELF .note kernel entry")
                sym = rec[".name"]
                if sym.endswith("_ConstCalcProg"): continue
                if sym in notes:
                    raise RuntimeError(f"duplicate ELF .note kernel .name: {sym}")
                notes[sym] = rec

if set(notes) != set(req_syms):
    raise RuntimeError(f"ELF .note kernel mismatch: {set(notes) ^ set(req_syms)}")


mir = {}
for i in range(len(objects)):
    mir.update(json.loads((temp/f"tu{i}.mir.json").read_text()))
if set(mir) != set(layout):
    raise RuntimeError("incomplete MIR audit")

TREG_CEILINGS = (64, 80, 48, 80, 64, 48)


def resource_limits(entry):
    if entry == "b0_g06_ag5_prod":
        return 80, 8192
    if entry == "b3_g06_ag5_prod":
        return 80, 22528
    if entry == "b4_g06_ag5_prod":
        return 80, 6200
    if entry == "b5_g06_ag5_prod":
        return 72, 2320
    if entry == "b0_a08_al3_prod":
        return 160, 32768
    if entry == "b3_a08_al3_prod":
        return 160, 22016
    if entry == "b4_a08_al3_prod":
        return 128, 6200
    if entry == "b0_a01_lead_prod":
        return 56, 3328
    if entry == "b1_a01_lead_prod":
        return 80, 9344
    if entry == "b2_a01_lead_prod":
        return 40, 112
    if entry == "b3_a01_lead_prod":
        return 80, 22528
    if entry == "b4_a01_lead_prod":
        return 60, 14400
    if entry == "b5_a01_lead_prod":
        return 64, 2320
    if entry == "b0_a08_ag4_prod":
        return 112, 4096
    if entry == "b1_a08_ag4_prod":
        return 160, 4608
    if entry == "b3_a08_ag4_prod":
        return 160, 22016
    if entry == "b4_a08_ag4_prod":
        return 152, 6200
    if entry == "canonicalize":
        return 24, 16
    if entry.startswith("b4_w24_adapt_8_16"):
        return 58, 14400
    if entry == "b5_w25_warp_t2":
        return 40, 48
    if entry.startswith("b4_a08_w26_v4_"):
        return 92, 6176
    if entry.startswith("b4_a08_w26_pack_") or entry in ("b4_a08_w6_xor16_prod", "b4_a08_ai_fast_ilp_v2_96_prod"):
        return 96, 6176
    if entry == "b0_g06_w6_p_prod":
        return 72, 3328
    if entry == "b0_g06_ilp_v2_prod":
        return 64, 3328
    if entry == "b1_a01_pkt_round4_prod":
        return 76, 4992
    if entry == "b1_a01_ilp_prod":
        return 96, 4992
    if entry == "b1_g06_o_prod":
        return 76, 4864
    if entry in ("b1_g06_ilp_v2_prod", "b1_g06_rp_ilp_v2_prod"):
        return 80, 4864
    if entry in ("b2_a01_ilp_prod", "b2_g06_ilp_prod"):
        return 64, 112
    if entry in ("b3_a01_r64_pkt_prod", "b3_a01_ilp_v2_prod"):
        return 80, 15424
    if entry in ("b3_g06_r64_pre_prod", "b3_g06_ilp_v2_prod", "b23_g06_ilp_v2_prod"):
        return 80, 8256
    if entry in ("b4_a01_fitpre_prod", "b4_a01_ilp_v2_prod"):
        return 64, 14464
    if entry == "b4_g06_o_prod":
        return 64, 7296
    if entry == "b4_g06_ilp_prod":
        return 80, 7296
    if entry in ("b5_g06_coal61_ilp_v2_prod", "b5_a01_u4_ilp_v2_prod"):
        return 48, 2320
    if entry == "b0_g06_rw0pack_prod":
        return 64, 4096
    if entry in ("b0_a01_1bar_prod", "b0_a08_1bar_pack_prod", "b0_a08_ilp_v2_60_prod"):
        return 64, 1040
    if entry == "b1_a01_s6h_prod":
        return 72, 4544
    if entry == "b5_g06_rw0pack_t2":
        return 48, 64
    if entry == "b5_g06_rw0pack_diag_t2":
        return 48, 2320
    if entry == "b1_a08_rp_v16_prod":
        return 68, 4544
    if entry in ("b3_a08_4l_q2_prod", "b3_a08_ilp_v2_80_prod", "b3_a08_rpcache_0bar_ilp_v2_80_prod"):
        return 80, 22016
    if entry == "b3_plan32_s8_t2_djet_nofence_prod":
        return 68, 8192
    if entry in ("b3_raw96_s8_djet_eppf_prod", "b3_raw96_s8_djet_eppf_nofence_prod"):
        return 68, 15152
    if entry == "b3_a08_w27_combo_prod":
        return 68, 21536
    if entry == "b3_a08_w26_pre_v4_diag":
        return 66, 21536
    stage = int(entry[1])
    ceiling = TREG_CEILINGS[stage]
    if entry in ("b0_t3", "b0_t3_djet_prod"):
        ceiling = 52
    elif entry in ("b1_a08_ord_jz", "b1_a08_w27_nofact_prod", "b1_a08_w28_nat_prod"):
        ceiling = 64
    elif entry == "b3_a08_jac_64t":
        ceiling = 66
    elif entry.removesuffix("_djet_prod") in (
            "b1_plan32_s8_t2", "b1_oct8_raw_single", "b3_plan32_s8_t2", "b3_raw96_s8"):
        ceiling = 68
    elif entry in ("b5_wide61_64s_t2", "b5_wide61_64s_t3", "b5_w25_coal_t3"):
        ceiling = 40
    lms_limit = (1040, 4544, 112, 8192, 7232, 2320)[stage]
    if entry == "b2_a08_eff_jac":
        lms_limit = 208
    elif entry.startswith("b3_a08_jac_64t"):
        lms_limit = 21568
    elif entry.startswith("b3_plan64_"):
        lms_limit = 10544
    elif entry.startswith(("b3_plan96_", "b3_raw96_", "b3_cap96_")):
        lms_limit = 15152
    return ceiling, lms_limit


# Report the entire linked roster even when multiple entries exceed a limit.
def audit_entry(sym, rec):
    arch = rec.get(".arch_id")
    treg = rec.get(".temp_reg_count", rec.get(".vgpr_count"))
    priv = rec.get(".private_memory_size")
    segment = rec.get(".private_segment_fixed_size", 0)
    lds = rec.get(".shared_memory_size", rec.get(".group_segment_fixed_size"))
    expected = layout[sym]
    karg = rec.get(".kernarg_segment_size", sum(expected))
    entry = sym.split("_v7_", 1)[1]
    registers, shared = resource_limits(entry)
    info = mir[sym]
    detail = (f"mir_insts={info['mir_insts']} callee_insts={info['callee_insts']} "
              f"LSU_LD={info['LSU_LD']} LD128={info['LD128']} LSU_ST={info['LSU_ST']}")
    print(f"  [ELF exec + .note] {sym}: arch={arch} TREG={treg}/{registers} "
          f"priv={priv}B segment={segment}B LMS={lds}/{shared}B arg={karg}B "
          f"spill={priv or segment}B DFDIV={mir[sym]['DFDIV']} {detail}", flush=True)
    if type(arch) is not int or arch != 310:
        raise RuntimeError(f"{sym}: expected .arch_id 310, got {arch!r}")
    if type(priv) is not int or priv != 0 or type(segment) is not int or segment != 0:
        raise RuntimeError(f"{sym}: 0-SPILL gate failed (priv={priv!r} segment={segment!r})")
    # MUSA 5.2.0 reports .argBase offsets in DWORDs. .size and .align are bytes.
    entries = rec.get(".args")
    if not isinstance(entries, list) or not all(isinstance(a, dict) and type(a.get(".kind")) is int
                                                for a in entries):
        raise RuntimeError(f"{sym}: invalid argument list")
    args = [a.get(".argBase") for a in entries if a[".kind"] == 18]
    if (not args or len(args) != len(expected) or
            any(not isinstance(a, dict) or any(type(a.get(key)) is not int
                for key in (".size", ".offset", ".align")) for a in args)):
        raise RuntimeError(f"{sym}: invalid argument metadata")
    if any(type(a.get(".reg_bank")) is not int for a in args) or len({a[".reg_bank"] for a in args}) != 1:
        raise RuntimeError(f"{sym}: split argument register banks")
    base = args[0][".offset"]*4
    if base < 0 or base % 8:
        raise RuntimeError(f"{sym}: unaligned argument base")
    used = 0
    for a, size in zip(args, expected):
        if (size not in (4, 8) or a[".size"] != size or a[".align"] != size or
                a[".offset"]*4 != base+used or used % size):
            raise RuntimeError(f"{sym}: non-contiguous or misaligned argument {a}")
        used += size
    if type(karg) is not int or karg != used or not 32 < karg <= 208 or karg % 8:
        raise RuntimeError(f"{sym}: invalid kernel ABI {karg}")
    exact_lms = (entry.startswith(("b3_a08_w26_", "b4_a08_w26_")) and "_pack_" not in entry) or "_w27_" in entry or entry.endswith(("_flat_djet_prod", "_djet_eppf_prod", "_nat_prod", "_nofence_prod"))
    if type(lds) is not int or not 0 <= lds <= shared or (exact_lms and lds != shared):
        raise RuntimeError(f"{sym}: invalid LMS {lds}")
    if type(treg) is not int or not 0 < treg <= registers:
        raise RuntimeError(f"{sym}: invalid TREG {treg}")
    if entry == "canonicalize":
        if rec.get(".has_barrier") != 0:
            raise RuntimeError(f"{sym}: expected zero barriers")
        info["has_barrier"] = 0
    return dict(treg=treg, priv=priv, private_segment_fixed_size=segment, reg_bank=args[0][".reg_bank"],
                lds=lds, arch=arch, kernarg=karg, args=expected, exec_symbols=True, **mir[sym])


summary, errors = {}, []
for sym, rec in notes.items():
    try:
        summary[sym] = audit_entry(sym, rec)
    except RuntimeError as exc:
        errors.append(str(exc))
if errors:
    raise RuntimeError("\n".join(errors))
files = [src / name for name in ("dpa4c_train_v7_abi.h", "dpa4c_train_v7_kernels.mu",
                                 "dpa4c_train_v7_launcher.c", "build_train_v7_mubin.sh",
                                 "mir_recolor_4bank_v2.py",
                                 "a01_lead.mu",
                                 "astra4/layout.mu", "astra4/radial.mu", "astra4/primal.mu",
                                 "astra4/mixed.mu", "astra4/owners.mu",
                                 "v18_units/g06_ag5_b0.mu", "v18_units/g06_ag5_b3.mu",
                                 "v18_units/g06_ag5_b4.mu", "v18_units/g06_ag5_b5.mu",
                                 "v18_units/a08_al3_b0.mu", "v18_units/a08_al3_b3.mu",
                                 "v18_units/a08_al3_b4.mu")]
# Include the production Python and shell callers when building from the full tree.
callers = [src.parent / name for name in ("v7_train.py", "v6_train.py", "native_train.py", "trainer.py", "dpa4c_fast_torch.py")]
callers.append(src.parent.parent.parent / "submission-repo/train/run_train.sh")
files.extend(path for path in callers if path.is_file())
files.extend((mubin, launcher))
report = dict(abi_version=2897, tu_counts=[17, 17, 18, 10, 14, 9, 10, 7, 4, 4, 9, 2, 1, 1, 4, 1, 1, 1, 1, 1, 1, 1, 1, 1], banned_MIR=0, mcc="5.2.0", elf_machine=253, elf_type=3,
              elf_exec_symbols_checked=True, zero_spill=True, arch="mp_31", lso=False, mir_checked=True,
              lso_disabled_tus=list(range(24)),
              a01_lead_llc_flags={str(i): (temp / f"tu{i}.flags").read_text().splitlines() for i in (14, 15, 16)},
              v18_llc_flags={str(i): (temp / f"tu{i}.flags").read_text().splitlines() for i in range(17, 24)},
              core=dict(zero_spill=True, kernels=summary),
              sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PYEOF

chmod 755 "$TMP_SO"
chmod 644 "$TMP_MUBIN" "$TMP_MANIFEST"
mv -f "$TMP_SO" "$OUT_SO"
mv -f "$TMP_MUBIN" "$OUT_DIR/dpa4c_train_v7.mubin"
mv -f "$TMP_MANIFEST" "$OUT_DIR/build_manifest_v7.json"
echo "[build_train_v7_mubin] ABI 2897 LSO=off BST4=0 banned_MIR=0 DFDIV=0 LD128=4 (B0 t3) LD128=3 (B5 wide61 t2/t3), all 136 kernels passed MIR and ELF audits"

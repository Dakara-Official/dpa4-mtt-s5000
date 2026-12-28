#!/usr/bin/env bash
# Reproducible whitebox builder for DPA4C Nano MD Engine native MTT S5000 (mp_31) artifacts:
#   1. libdpa4c_md.so  — Pure C11 MUSA Driver API launcher (zero libmusart dependency)
#   2. dpa4c_md_kernels.mubin — Device-only mp_31 ET_DYN ELF exporting 36 extern "C" __global__ MD kernels
#   3. dpa4c_md_kernels.s     — Optional mp_31 assembly audit listing (if <= 1.8 MB)
#   4. build_manifest.json — Source & binary SHA-256 manifest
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
OUT_DIR="${1:-$SCRIPT_DIR}"
mkdir -p "$OUT_DIR"

MU_SRC="$SCRIPT_DIR/dpa4c_md_kernels.mu"
C_SRC="$SCRIPT_DIR/dpa4c_md_launcher.c"
OUT_SO="$OUT_DIR/libdpa4c_md.so"
OUT_MUBIN="$OUT_DIR/dpa4c_md_kernels.mubin"
OUT_ASM="$OUT_DIR/dpa4c_md_kernels.s"
OUT_MANIFEST="$OUT_DIR/build_manifest.json"

if [[ ! -f "$MU_SRC" ]]; then
  echo "[build_md_mubin] ERROR: missing kernel source: $MU_SRC" >&2
  exit 1
fi
if [[ ! -f "$C_SRC" ]]; then
  echo "[build_md_mubin] ERROR: missing driver launcher source: $C_SRC" >&2
  exit 1
fi

MAXREG="${DPA4C_MD_MUSA_MAXREGCNT:-0}"
TMP_WORK="$(mktemp -d "${TMPDIR:-/tmp}/dpa4c_md_mubin_build.XXXXXX")"
cleanup() {
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

echo "[build_md_mubin] SRC_DIR=$SCRIPT_DIR OUT_DIR=$OUT_DIR MAXREG=$MAXREG"

# ---------------------------------------------------------------------------
# Step 1: Compile pure C11 Driver API launcher (`libdpa4c_md.so`)
# ---------------------------------------------------------------------------
CC_BIN=""
for cand in "${DPA4C_CC:-}" "/opt/dpa-fast/triton-cc" "${CC:-}" "$(command -v gcc 2>/dev/null || true)" "$(command -v cc 2>/dev/null || true)"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    CC_BIN="$cand"
    break
  fi
done
if [[ -z "$CC_BIN" ]]; then
  echo "[build_md_mubin] ERROR: no C compiler found (checked /opt/dpa-fast/triton-cc, CC, gcc, cc)" >&2
  exit 1
fi

echo "[build_md_mubin] Compiling libdpa4c_md.so with $CC_BIN..."
TMP_SO="$TMP_WORK/libdpa4c_md.so"
if ! "$CC_BIN" -O3 -std=c11 -shared -fPIC -Wall -Wextra -Werror "$C_SRC" -o "$TMP_SO" 2>"$TMP_WORK/cc.err"; then
  echo "[build_md_mubin] ERROR: failed to compile $C_SRC:" >&2
  cat "$TMP_WORK/cc.err" >&2
  exit 1
fi
if command -v ldd >/dev/null 2>&1; then
  LDD_OUT="$(ldd "$TMP_SO" 2>&1 || true)"
  echo "[build_md_mubin] ldd libdpa4c_md.so:"
  echo "$LDD_OUT"
  if echo "$LDD_OUT" | grep -q "libmusart"; then
    echo "[build_md_mubin] ERROR: libdpa4c_md.so must NOT link against libmusart!" >&2
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# Step 2: Locate or whitebox-extract official MUSA 5.2.0 `mcc` + `lld`
# ---------------------------------------------------------------------------
MCC_BIN=""
for cand in \
  "${DPA4C_MCC:-}" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/bin/mcc}" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/bin/clang++}" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/usr/local/musa-5.2/bin/mcc}" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/usr/local/musa-5.2/bin/clang++}" \
  "${MUSA_TOOLKIT_ROOT:+${MUSA_TOOLKIT_ROOT}/usr/local/musa/bin/mcc}" \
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
  MUSA_ROOT="$(cd "$(dirname "$MCC_BIN")/.." && pwd)"
  echo "[build_md_mubin] Using preinstalled mcc=$MCC_BIN (MUSA_ROOT=$MUSA_ROOT)"
else
  if [[ "${DPA4C_ALLOW_SDK_DOWNLOAD:-1}" != "1" || "${DPA4C_RELEASE_RUNTIME:-0}" == "1" ]]; then
    echo "[build_md_mubin] SDK download disabled. Install the pinned MUSA SDK at image build time." >&2
    exit 1
  fi
  echo "[build_md_mubin] mcc not preinstalled; extracting official SHA-256-pinned MUSA 5.2.0 .deb packages into $TMP_WORK/musa-sdk..."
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
    print(f"[build_md_mubin] Downloading {pkg_name}...", flush=True)
    download_range(BASE_URL + pkg_name, pkg_path)
    actual_sha = sha256_file(pkg_path)
    if actual_sha != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {pkg_name}: got {actual_sha}, expected {expected_sha}")
    # Always use pure-Python ar + libzstd extractor first (T4-r4 BusyBox dpkg-deb does not extract .zst!)
    n_files = extract_deb(pkg_path, sdk_dir)
    if n_files <= 0:
        raise RuntimeError(f"Extracted 0 files from {pkg_name}")
    pkg_path.unlink(missing_ok=True)
    print(f"[build_md_mubin] Verified & extracted {pkg_name} (sha256={actual_sha[:12]}..., members={n_files})", flush=True)

# Print extracted bin/ inventory using Python (BusyBox find lacks -ls / -maxdepth)
bin_entries = []
for root, dirs, files in os.walk(sdk_dir):
    if Path(root).name == "bin":
        for name in sorted(files):
            p = Path(root) / name
            info = f" -> {os.readlink(p)}" if p.is_symlink() else f" ({p.stat().st_size} B)"
            bin_entries.append(f"  {p.relative_to(sdk_dir)}{info}")
print(f"[build_md_mubin] Extracted SDK bin inventory ({len(bin_entries)} entries):", flush=True)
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
    echo "[build_md_mubin] ERROR: mcc/clang binary not found after extracting MUSA 5.2.0 packages!" >&2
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
  echo "[build_md_mubin] ERROR: lld binary not found under $MUSA_ROOT/bin or /opt/dpa-fast/musa/bin" >&2
  exit 1
fi

echo "[build_md_mubin] MUSA_ROOT=$MUSA_ROOT MCC=$MCC_BIN LLD=$LLD_BIN"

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

link_and_verify_mubin() {
  local obj_file="$1"
  local mubin_out="$2"
  shift 2
  python3 -B - "$obj_file" "$mubin_out" "$LLD_BIN" "$MUSA_ROOT/lib" "$SCRIPT_DIR/../../infer_engine/cand_musa_src" "$@" <<'PYEOF'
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
print(f"[build_md_mubin] Device object ELF: size={len(data)} B, e_type={e_type}, e_machine={e_machine}", flush=True)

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
if out_machine != 253:  # Strict MTGPU device ELF machine identifier (253)
    raise RuntimeError(f"Output mubin has unexpected e_machine={out_machine}, expected MTGPU (253)")
if len(out_bytes) >= 2_000_000:
    raise RuntimeError(f"Output mubin exceeds 2,000,000 B submission limit ({len(out_bytes)} B)")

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
    sections.append((sh_type, sh_flags, sh_offset, sh_size, sh_link, sh_entsize))

defined_syms = set()
for sh_type, _sh_flags, sh_offset, sh_size, sh_link, sh_entsize in sections:
    if sh_type not in (2, 11):  # SHT_SYMTAB, SHT_DYNSYM
        continue
    if sh_entsize < 24 or sh_link >= len(sections):
        continue
    if sh_offset + sh_size > len(out_bytes):
        raise RuntimeError(f"Malformed ELF symbol table bounds: off={sh_offset} sz={sh_size} file={len(out_bytes)}")
    str_type, _str_flags, str_off, str_sz, _, _ = sections[sh_link]
    if str_type != 3 or str_off + str_sz > len(out_bytes):  # SHT_STRTAB
        continue
    strtab = out_bytes[str_off : str_off + str_sz]
    n_syms = sh_size // sh_entsize
    for k in range(n_syms):
        so = sh_offset + k * sh_entsize
        if so + 24 > sh_offset + sh_size:
            break
        st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", out_bytes, so)
        st_bind = st_info >> 4
        st_type = st_info & 0xF
        st_vis = st_other & 0x3
        if st_bind not in (1, 2) or st_type not in (0, 2) or st_vis not in (0, 3):  # STB_GLOBAL/WEAK, STT_NOTYPE/FUNC, STV_DEFAULT/PROTECTED (MTGPU LLVM emits STV_PROTECTED)
            continue
        if not (0 < st_shndx < e_shnum) or st_name >= len(strtab):
            continue
        def_sec_flags = sections[st_shndx][1]
        if (def_sec_flags & 0x4) == 0:  # SHF_EXECINSTR required for executable device kernels
            continue
        end = strtab.find(b"\x00", st_name)
        sym_name = strtab[st_name : (end if end != -1 else len(strtab))]
        if sym_name:
            defined_syms.add(sym_name)

required = [
    b"dpa4c_md_wrap_positions",
    b"dpa4c_md_nblist_allpairs",
    b"dpa4c_md_cell_count",
    b"dpa4c_md_cell_scatter",
    b"dpa4c_md_cell_nblist_fast",
    b"dpa4c_md_cell_nblist_general",
    b"dpa4c_md_check_disp_flag",
    b"dpa4c_md_morton_keys",
    b"dpa4c_md_vv_step1",
    b"dpa4c_md_vv_step2",
    b"dpa4c_md_baoab_step1",
    b"dpa4c_md_baoab_step2_and_step1",
    b"dpa4c_md_baoab_step2_final",
    b"dpa4c_md_save_ckpt",
    b"dpa4c_md_ckpt_and_baoab_step1",
    b"dpa4c_md_wrap_and_clear",
    b"dpa4c_md_nblist_unique_image",
    b"dpa4c_md_wrap_and_cell_hist",
    b"dpa4c_md_cell_scan_offsets",
    b"dpa4c_md_cell_scatter_det_soa",
    b"dpa4c_md_cell_nblist_v2_fast",
    b"dpa4c_md_gather_state_9",
    b"dpa4c_md_commit_state_9",
    b"dpa4c_md_gate_rebuild",
    b"dpa4c_md_latch_err_to_flag",
    b"dpa4c_md_gated_rebuild_and_baoab_s1_small",
    b"dpa4c_md_gate_and_wrap_clear",
    b"dpa4c_md_build_rev_slot",
    b"dpa4c_md_cell_nblist_v2_runs",
    b"dpa4c_md_cell_scatter_det_soa_xj",
    b"dpa4c_md_cell_nblist_v2_runs_f32",
    b"dpa4c_md_nblist_unique_image_f32",
    b"dpa4c_md_cell_nblist_v2_runs_f32_owner",
    b"dpa4c_md_cell_nblist_v2_runs_coop",
    b"dpa4c_md_cell_nblist_v2_runs_coop_owner",
    b"dpa4c_md_cell_nblist_v2_runs_coop_typed",
    b"dpa4c_md_r1_wcoal",
    b"dpa4c_md_r2_scan8k",
    b"dpa4c_md_r3_wcoal",
    b"dpa4c_md_r4_epi_owner",
    b"dpa4c_md_r4_epi_typed",
    b"dpa4c_md_r4_epi_plain",
]
if e_type == 1:
    from audit_v7 import audit_units
    audit_units(objects, required, max_kernels=15)
missing = [s.decode() for s in required if s not in defined_syms]
if missing:
    raise RuntimeError(
        f"Missing required defined ELF symbols in mubin: {missing} "
        f"(total defined syms={len(defined_syms)})"
    )

print(
    f"[build_md_mubin] Verified ELF64 LE ET_DYN mubin: size={len(out_bytes)} B, "
    f"e_machine={out_machine}, {len(required)}/{len(required)} defined MD kernel symbols verified.",
    flush=True,
)

# Decode ELF64 SHT_NOTE (7) MTGPU MessagePack metadata & enforce zero register spill (fail-closed)
def _mp_unpack_map(buf: bytes, pos: int, n: int, depth: int):
    d = {}
    seen = set()
    for _ in range(n):
        k, pos = _mp_unpack(buf, pos, depth + 1)
        if not isinstance(k, (str, int, bytes)) or isinstance(k, bool):
            raise ValueError(f"unsupported msgpack map key type: {type(k).__name__}")
        key_id = (type(k), k)
        if key_id in seen:
            raise ValueError(f"duplicate msgpack map key: {k!r}")
        seen.add(key_id)
        v, pos = _mp_unpack(buf, pos, depth + 1)
        d[k] = v
    return d, pos


def _mp_unpack(buf: bytes, pos: int, depth: int = 0):
    if depth > 32:
        raise ValueError("msgpack recursion depth limit exceeded")
    if pos >= len(buf):
        raise ValueError(f"truncated msgpack at offset {pos}")
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 0x100, pos
    if 0x80 <= b <= 0x8F:
        return _mp_unpack_map(buf, pos, b & 0x0F, depth)
    if 0x90 <= b <= 0x9F:
        n = b & 0x0F
        arr = []
        for _ in range(n):
            v, pos = _mp_unpack(buf, pos, depth + 1)
            arr.append(v)
        return arr, pos
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        if pos + n > len(buf):
            raise ValueError(f"truncated msgpack fixstr ({n} B) at offset {pos}")
        return buf[pos : pos + n].decode("utf-8"), pos + n
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b in (0xC4, 0xC5, 0xC6):
        fmt = {0xC4: ">B", 0xC5: ">H", 0xC6: ">I"}[b]
        sz = struct.calcsize(fmt)
        if pos + sz > len(buf):
            raise ValueError(f"truncated msgpack bin len at offset {pos}")
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += sz
        if pos + n > len(buf):
            raise ValueError(f"truncated msgpack bin payload ({n} B) at offset {pos}")
        return buf[pos : pos + n], pos + n
    if b == 0xCA:
        if pos + 4 > len(buf):
            raise ValueError(f"truncated msgpack float32 at offset {pos}")
        return struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        if pos + 8 > len(buf):
            raise ValueError(f"truncated msgpack float64 at offset {pos}")
        return struct.unpack_from(">d", buf, pos)[0], pos + 8
    if b in (0xCC, 0xCD, 0xCE, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3):
        fmt = {0xCC: ">B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q", 0xD0: ">b", 0xD1: ">h", 0xD2: ">i", 0xD3: ">q"}[b]
        sz = struct.calcsize(fmt)
        if pos + sz > len(buf):
            raise ValueError(f"truncated msgpack int at offset {pos}")
        return struct.unpack_from(fmt, buf, pos)[0], pos + sz
    if b in (0xD9, 0xDA, 0xDB):
        fmt = {0xD9: ">B", 0xDA: ">H", 0xDB: ">I"}[b]
        sz = struct.calcsize(fmt)
        if pos + sz > len(buf):
            raise ValueError(f"truncated msgpack str len at offset {pos}")
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += sz
        if pos + n > len(buf):
            raise ValueError(f"truncated msgpack str payload ({n} B) at offset {pos}")
        return buf[pos : pos + n].decode("utf-8"), pos + n
    if b in (0xDC, 0xDD):
        fmt = ">H" if b == 0xDC else ">I"
        sz = struct.calcsize(fmt)
        if pos + sz > len(buf):
            raise ValueError(f"truncated msgpack array len at offset {pos}")
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += sz
        arr = []
        for _ in range(n):
            v, pos = _mp_unpack(buf, pos, depth + 1)
            arr.append(v)
        return arr, pos
    if b in (0xDE, 0xDF):
        fmt = ">H" if b == 0xDE else ">I"
        sz = struct.calcsize(fmt)
        if pos + sz > len(buf):
            raise ValueError(f"truncated msgpack map len at offset {pos}")
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += sz
        return _mp_unpack_map(buf, pos, n, depth)
    raise ValueError(f"Unsupported msgpack tag 0x{b:02x} at offset {pos - 1}")

note_kernels = {}
note_owners_seen = set()
note_schemas_seen = set()
for sh_type, _sh_flags, sh_offset, sh_size, _sh_link, _sh_entsize in sections:
    if sh_type != 7:  # SHT_NOTE
        continue
    if sh_offset + sh_size > len(out_bytes):
        raise RuntimeError(f"Malformed ELF SHT_NOTE section bounds: off={sh_offset} sz={sh_size} file={len(out_bytes)}")
    p = sh_offset
    end_note = sh_offset + sh_size
    while p < end_note:
        if p + 12 > end_note:
            raise RuntimeError(f"Truncated ELF SHT_NOTE header at offset {p}")
        namesz, descsz, _ntype = struct.unpack_from("<III", out_bytes, p)
        p += 12
        name_aligned = (namesz + 3) & ~3
        if namesz > end_note - p or name_aligned > end_note - p:
            raise RuntimeError(f"Truncated ELF .note name entry (namesz={namesz})")
        note_owner = out_bytes[p : p + namesz].rstrip(b"\x00")
        desc_start = p + name_aligned
        desc_aligned = (descsz + 3) & ~3
        if descsz > end_note - desc_start or desc_aligned > end_note - desc_start:
            raise RuntimeError(f"Truncated ELF .note desc entry or padding (descsz={descsz})")
        desc_end = desc_start + descsz
        p = desc_start + desc_aligned
        if descsz == 0:
            continue
        desc_blob = out_bytes[desc_start:desc_end]
        if (b"mtgpu.kernels" not in desc_blob) and (b"amdhsa.kernels" not in desc_blob):
            continue
        if note_owner.upper() not in (b"MTGPU", b"AMDGPU", b"MUSA", b"MT", b""):
            raise RuntimeError(f"Unexpected ELF .note owner {note_owner!r} carrying kernel metadata")
        note_owners_seen.add(note_owner.decode("ascii", errors="replace"))
        meta, end_pos = _mp_unpack(desc_blob, 0)
        if end_pos != len(desc_blob):
            raise RuntimeError(
                f"Trailing unconsumed bytes in {note_owner.decode('ascii', 'replace')} ELF .note msgpack "
                f"({end_pos} != {len(desc_blob)})"
            )
        if not isinstance(meta, dict):
            raise RuntimeError("Malformed ELF .note msgpack root (expected dict)")
        for klist_key in ("mtgpu.kernels", "amdhsa.kernels"):
            if klist_key not in meta:
                continue
            note_schemas_seen.add(klist_key)
            klist = meta[klist_key]
            if not isinstance(klist, list):
                raise RuntimeError(f"Malformed {klist_key} in ELF .note (expected list)")
            for krec in klist:
                if not isinstance(krec, dict) or not isinstance(krec.get(".name"), str):
                    raise RuntimeError(f"Malformed kernel entry in {klist_key}")
                kname = krec[".name"]
                if kname.endswith("_ConstCalcProg"):
                    continue
                if kname in note_kernels:
                    raise RuntimeError(f"Duplicate ELF .note metadata record for kernel: {kname}")
                note_kernels[kname] = krec

if len(note_schemas_seen) > 1:
    raise RuntimeError(f"Conflicting ELF .note kernel metadata schemas present: {sorted(note_schemas_seen)}")

if note_kernels:
    print("[build_md_mubin] === ELF .note MTGPU METADATA AUDIT ===", flush=True)
    required_set = {s.decode() for s in required}
    extra_md = sorted(k for k in note_kernels if k.startswith("dpa4c_md_") and k not in required_set)
    if extra_md:
        raise RuntimeError(f"ELF .note metadata contains unexpected MD kernels: {extra_md}")
    missing_meta = []
    nonzero_priv = []
    bad_arch = []
    bad_arg = []
    # Pointers, int32 scalars, TREG ceiling, shared memory ceiling.
    fastnb = {
        "dpa4c_md_cell_scatter_det_soa": (7, 3, 56, 512),
        "dpa4c_md_cell_scatter_det_soa_xj": (10, 3, 56, 512),
        "dpa4c_md_cell_nblist_v2_runs_f32_owner": (15, 4, 64, 16),
        "dpa4c_md_cell_nblist_v2_runs_f32": (14, 3, 54, 12),
        "dpa4c_md_cell_nblist_v2_runs_coop": (14, 3, 60, 16),
        "dpa4c_md_cell_nblist_v2_runs_coop_owner": (16, 5, 68, 16),
        "dpa4c_md_cell_nblist_v2_runs_coop_typed": (16, 4, 68, 16),
        "dpa4c_md_nblist_unique_image_f32": (8, 2, 119, 12),
        "dpa4c_md_r1_wcoal": (8, 5, 72, 64),
        "dpa4c_md_r2_scan8k": (7, 1, 32, 32864),
        "dpa4c_md_r3_wcoal": (8, 2, 32, 64),
        "dpa4c_md_r4_epi_owner": (14, 3, 68, 3104),
        "dpa4c_md_r4_epi_typed": (14, 3, 72, 3104),
        "dpa4c_md_r4_epi_plain": (14, 3, 64, 3104),
    }
    for sym_b in required:
        sym = sym_b.decode()
        rec = note_kernels.get(sym)
        if rec is None:
            missing_meta.append(sym)
            continue
        treg = rec.get(".temp_reg_count", rec.get(".vgpr_count", "?"))
        priv_vals = [rec[k] for k in (".private_memory_size", ".private_segment_fixed_size") if k in rec]
        if ".private_memory_size" not in rec or not priv_vals or any(type(v) is not int for v in priv_vals) or len(set(priv_vals)) != 1:
            priv = priv_vals if priv_vals else None
            nonzero_priv.append((sym, priv))
        else:
            priv = priv_vals[0]
            if priv != 0:
                nonzero_priv.append((sym, priv))
        lds = rec.get(".local_memory_size", rec.get(".shared_memory_size", rec.get(".group_segment_fixed_size", "?")))
        arch_id = rec.get(".arch_id")
        if type(arch_id) is not int or arch_id != 310:
            bad_arch.append((sym, arch_id))
        if sym == "dpa4c_md_cell_nblist_v2_runs" and not (
                type(treg) is int and 0 < treg <= 48 and type(lds) is int and 0 <= lds <= 12):
            raise RuntimeError(f"{sym} exceeds Wave-9 budget: TREG={treg}, LDS={lds}")
        karg_hdr = rec.get(".kernarg_segment_size")
        args_list = rec.get(".args")
        arg_sizes = None
        args_bytes = None
        if isinstance(args_list, list):
            off_bytes = 0
            args_ok = True
            sizes = []
            for a in args_list:
                if isinstance(a, dict) and a.get(".kind") == 18:
                    ab = a.get(".argBase")
                    if not isinstance(ab, dict):
                        ab = a
                    sz = ab.get(".size")
                    if type(sz) is not int or sz <= 0 or sz > 156:
                        args_ok = False
                        break
                    if ".align" in ab:
                        al_raw = ab[".align"]
                        if type(al_raw) is not int or al_raw < 0:
                            args_ok = False
                            break
                        al = sz if al_raw == 0 else al_raw
                    else:
                        al = sz
                    if al <= 0 or (al & (al - 1)) != 0:
                        args_ok = False
                        break
                    off_bytes = ((off_bytes + al - 1) // al) * al + sz
                    if off_bytes > 156:
                        args_ok = False
                        break
                    sizes.append(sz)
            if args_ok:
                arg_sizes = sizes
                args_bytes = off_bytes
        if type(karg_hdr) is int:
            karg = karg_hdr if (args_bytes is None or karg_hdr == args_bytes) else None
        else:
            karg = args_bytes
        if sym == "dpa4c_md_build_rev_slot":
            if karg != 60 or arg_sizes != ([8] * 6 + [4] * 3):
                karg = None
        if sym in ("dpa4c_md_cell_nblist_v2_fast", "dpa4c_md_cell_nblist_v2_runs"):
            if karg != 116 or arg_sizes != ([8] * 13 + [4] * 3):
                karg = None
        if sym in fastnb:
            nptr, nword, max_treg, max_lds = fastnb[sym]
            if not (type(treg) is int and 0 < treg <= max_treg and type(lds) is int and 0 <= lds <= max_lds):
                raise RuntimeError(f"{sym} exceeds neighbor kernel budget: TREG={treg}, LDS={lds}")
            widths = [8]*nptr + [4]*nword
            if sym == "dpa4c_md_cell_nblist_v2_runs_coop_owner":
                # The Wave-21 ABI appends TYPE and NTYPES after GATED.
                widths = [8]*15 + [4]*4 + [8, 4]
            if sym.startswith("dpa4c_md_cell_nblist_v2_runs_coop") or sym.startswith("dpa4c_md_r4_epi_"):
                from audit_v7 import inspect_layout
                inspect_layout(sym, rec, widths)
                if rec.get(".has_barrier", False) or rec.get(".max_block_size", 128) != 128:
                    raise RuntimeError(f"{sym} requires 128 threads and no CTA barriers")
            if arg_sizes != widths or karg != 8*nptr + 4*nword:
                karg = None
        if type(karg) is not int or karg <= 0 or karg > 156:
            bad_arg.append((sym, karg))
        print(
            f"  {sym:32s} | treg={str(treg):>4s} | priv={str(priv):>4s} B | lds={str(lds):>6s} B | arg={str(karg):>4s} B",
            flush=True,
        )
    if missing_meta:
        raise RuntimeError(f"ELF .note metadata missing required MD kernels: {missing_meta}")
    if bad_arch:
        raise RuntimeError(f"ELF .note metadata unexpected .arch_id (expected 310 for mp_31): {bad_arch}")
    if bad_arg:
        raise RuntimeError(f"FAIL-CLOSED: MD kernel argument payload out of bounds (expected 1..156 B): {bad_arg}")
    if nonzero_priv:
        raise RuntimeError(f"FAIL-CLOSED: nonzero or ambiguous private_memory_size detected: {nonzero_priv}")
    else:
        print(
            f"[build_md_mubin] Verified ELF .note metadata: {len(required)}/{len(required)} MD kernels, "
            f"0 B private memory (0 spills), owners={sorted(note_owners_seen)}, all arg <= 156 B.",
            flush=True,
        )
else:
    raise RuntimeError("FAIL-CLOSED: ELF .note MTGPU kernel metadata not found in linked .mubin")
PYEOF
}

MR_FLAGS=()
if [[ "$MAXREG" =~ ^[1-9][0-9]*$ ]]; then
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
WIN_LABEL=""
BUILT_OK=0
GROUP_COUNT=4
TMP_MUBIN="$TMP_WORK/dpa4c_md_kernels.mubin"

try_compile_variant() {
  local label="$1"; shift
  local group stem
  local -a objects=()
  rm -f "$TMP_MUBIN"
  echo "[build_md_mubin] Trying $GROUP_COUNT device units ($label, mp_31, LSO=true)..."
  for ((group=1; group<=GROUP_COUNT; ++group)); do
    stem="$TMP_WORK/unit_$group"
    local -a g_extra=()
    if ((group == 4)); then g_extra=(-mllvm -misched=mtgpu-max-ilp); fi
    if ! run_mcc "$@" "${g_extra[@]}" -DDPA4C_GROUP="$group" -mllvm -print-after=mtgpu-linear-scan-fence-setting \
        -c "$MU_SRC" -o "$stem.o" 2>"$stem.mir"; then
      cp "$stem.mir" "$TMP_WORK/mcc.err"
      return 1
    fi
    objects+=("$stem.o")
  done
  if link_and_verify_mubin "${objects[0]}" "$TMP_MUBIN" "${objects[@]:1}" 2>"$TMP_WORK/mcc.err"; then
    WIN_FLAGS=("$@")
    WIN_LABEL="$label"
    BUILT_OK=1
    return 0
  fi
  echo "[build_md_mubin] Variant '$label' failed (first 25 lines):" >&2
  head -n 25 "$TMP_WORK/mcc.err" >&2 || true
  return 1
}

# Compile relocatable device units with load-store optimization enabled.
try_compile_variant "native+rdc+opt" "${BASE_MCC_FLAGS[@]}" "-fgpu-rdc" "${SYS_INC_FLAGS[@]}" "${OPT_LLVM_FLAGS[@]}" "${MR_FLAGS[@]}" || true

if [[ "$BUILT_OK" -eq 0 ]] && grep -Eiq "file not found|cmath|cstdlib|new|limits|type_traits|cstdint" "$TMP_WORK/mcc.err"; then
  echo "[build_md_mubin] Detected missing host C++ headers; retrying with minimal device-only cxx_shim..."
  SHIM_DIR="$TMP_WORK/cxx_shim"
  create_cxx_shim "$SHIM_DIR"

  # Auto-stub any remaining unused glibc bits/*.h missing from T4-r4's trimmed C sysroot (max 8 rounds)
  for _shim_round in 1 2 3 4 5 6 7 8; do
    if try_compile_variant "shim+rdc+opt(r${_shim_round})" "${BASE_MCC_FLAGS[@]}" "${SYS_INC_FLAGS[@]}" "-fgpu-rdc" "-isystem" "$SHIM_DIR" "${OPT_LLVM_FLAGS[@]}" "${MR_FLAGS[@]}"; then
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
      echo "[build_md_mubin] Auto-stubbing missing trimmed-sysroot header: $MISSING_BITS"
      mkdir -p "$SHIM_DIR/$(dirname "$MISSING_BITS")"
      printf '/* auto-stub for trimmed sysroot header %s */\n' "$MISSING_BITS" >"$SHIM_DIR/$MISSING_BITS"
      continue
    fi
    break
  done

fi

if [[ "$BUILT_OK" -eq 0 ]]; then
  echo "[build_md_mubin] ERROR: all mcc device-only compilation attempts failed. Last stderr:" >&2
  cat "$TMP_WORK/mcc.err" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Step 4: Prepare build_manifest.json and publish .so + .mubin + manifest together
# ---------------------------------------------------------------------------
TMP_MANIFEST="$TMP_WORK/build_manifest.json"
python3 - "$MU_SRC" "$C_SRC" "$TMP_MUBIN" "$TMP_SO" "$TMP_MANIFEST" "$MAXREG" "$WIN_LABEL" <<'PYEOF'
import hashlib, json, os, sys
from pathlib import Path

mu_src, c_src, mubin, so, manifest = [Path(p) for p in sys.argv[1:6]]
maxreg = int(sys.argv[6]) if sys.argv[6].isdigit() else 0
win_label = sys.argv[7]

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

obj = {
    "arch": "mp_31",
    "abi_version": 2614,
    "baoab_step1_tape": True,
    "compile_variant": win_label,
    "maxregcnt": maxreg,
    "zero_spill_verified": True,
    "lso": True,
    "mir_verified": True,
    "dpa4c_md_kernels_mu_sha256": sha(mu_src),
    "dpa4c_md_launcher_c_sha256": sha(c_src),
    "dpa4c_md_kernels_mubin_sha256": sha(mubin),
    "dpa4c_md_kernels_mubin_bytes": mubin.stat().st_size,
    "libdpa4c_md_so_sha256": sha(so),
    "libdpa4c_md_so_bytes": so.stat().st_size,
    "kernels": [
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
    ],
}
manifest.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
print("[build_md_mubin] Prepared manifest:", json.dumps(obj))
PYEOF

mv -f "$TMP_SO" "$OUT_SO"
chmod 755 "$OUT_SO"
mv -f "$TMP_MUBIN" "$OUT_MUBIN"
chmod 644 "$OUT_MUBIN"
mv -f "$TMP_MANIFEST" "$OUT_MANIFEST"
chmod 644 "$OUT_MANIFEST"

# ---------------------------------------------------------------------------
# Step 5: Emit assembly audit listing (`dpa4c_md_kernels.s`) & print fingerprints
# ---------------------------------------------------------------------------
TMP_ASM="$TMP_WORK/dpa4c_md_kernels.s"
emit_assembly() {
  local group
  for ((group=1; group<=GROUP_COUNT; ++group)); do
    local -a g_extra=()
    if ((group == 4)); then g_extra=(-mllvm -misched=mtgpu-max-ilp); fi
    run_mcc "${WIN_FLAGS[@]}" "${g_extra[@]}" -DDPA4C_GROUP="$group" -S "$MU_SRC" -o "$TMP_WORK/unit.s" || return 1
    cat "$TMP_WORK/unit.s" || return 1
  done
}
if emit_assembly >"$TMP_ASM" 2>"$TMP_WORK/asm.err"; then
  echo "[build_md_mubin] === MTGPU mp_31 ASM AUDIT ==="
  grep -E '^\.globl|private_memory_size|temp_reg_count|LSU\.LD\.B128|\.fake' "$TMP_ASM" | head -n 120 || true
  ASM_BYTES="$(wc -c < "$TMP_ASM")"
  if [[ "$ASM_BYTES" -le 1800000 ]]; then
    mv -f "$TMP_ASM" "$OUT_ASM"
  else
    echo "[build_md_mubin] Note: dpa4c_md_kernels.s (${ASM_BYTES} B > 1.8 MB) not persisted."
  fi
else
  echo "[build_md_mubin] Warning: -S asm dump failed (non-fatal):" >&2
  head -n 10 "$TMP_WORK/asm.err" >&2 || true
fi

echo "[build_md_mubin] SUCCESS: built $OUT_SO and $OUT_MUBIN"

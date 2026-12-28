#!/usr/bin/env bash
# Whitebox build of the six-stage mp_31 training engine. Publish only audited artifacts.
# Keep the pinned SDK and trimmed sysroot support available for standalone builds.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$SCRIPT_DIR}"
mkdir -p "$OUT_DIR"

ABI_HDR="$SCRIPT_DIR/dpa4c_train_v6_abi.h"
MU_SRC="$SCRIPT_DIR/dpa4c_train_v6_kernels.mu"
C_SRC="$SCRIPT_DIR/dpa4c_train_v6_launcher.c"
OUT_SO="$OUT_DIR/libdpa4c_train_v6.so"

for req_f in "$ABI_HDR" "$MU_SRC" "$C_SRC"; do
  if [[ ! -f "$req_f" ]]; then
    echo "[build_train_v6_mubin] ERROR: missing source file: $req_f" >&2
    exit 1
  fi
done

TMP_WORK="$(mktemp -d "${TMPDIR:-/tmp}/dpa4c_train_v6_build.XXXXXX")"
cleanup() {
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

echo "[build_train_v6_mubin] SRC_DIR=$SCRIPT_DIR OUT_DIR=$OUT_DIR"

# ---------------------------------------------------------------------------
# Step 1: Compile pure C11 Driver API launcher (`libdpa4c_train_v6.so`)
# ---------------------------------------------------------------------------
CC_BIN=""
for cand in "${DPA4C_CC:-}" "/opt/dpa-fast/triton-cc" "${CC:-}" "$(command -v gcc 2>/dev/null || true)" "$(command -v cc 2>/dev/null || true)"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    CC_BIN="$cand"
    break
  fi
done
if [[ -z "$CC_BIN" ]]; then
  echo "[build_train_v6_mubin] ERROR: no C compiler found (checked /opt/dpa-fast/triton-cc, CC, gcc, cc)" >&2
  exit 1
fi

echo "[build_train_v6_mubin] Compiling libdpa4c_train_v6.so with $CC_BIN..."
TMP_SO="$TMP_WORK/libdpa4c_train_v6.so"
# glibc >= 2.34 (including T4-r4's trimmed sysroot) merges libdl/libpthread into libc.so.6;
# try without -ldl -lpthread first, then with -ldl -lpthread, keeping strict -Wl,-z,defs in both!
if ! "$CC_BIN" -O3 -std=c11 -shared -fPIC -Wall -Wextra -Werror -Wl,-z,defs -I"$SCRIPT_DIR" "$C_SRC" -o "$TMP_SO" 2>"$TMP_WORK/cc.err"; then
  if ! "$CC_BIN" -O3 -std=c11 -shared -fPIC -Wall -Wextra -Werror -Wl,-z,defs -I"$SCRIPT_DIR" "$C_SRC" -ldl -lpthread -o "$TMP_SO" 2>>"$TMP_WORK/cc.err"; then
    echo "[build_train_v6_mubin] ERROR: failed to compile $C_SRC (strict -Wall -Wextra -Werror -Wl,-z,defs):" >&2
    cat "$TMP_WORK/cc.err" >&2
    exit 1
  fi
fi
if command -v ldd >/dev/null 2>&1; then
  LDD_OUT="$(ldd "$TMP_SO" 2>&1 || true)"
  echo "[build_train_v6_mubin] ldd libdpa4c_train_v6.so:"
  echo "$LDD_OUT"
  if echo "$LDD_OUT" | grep -q "libmusart"; then
    echo "[build_train_v6_mubin] ERROR: libdpa4c_train_v6.so must NOT link against libmusart!" >&2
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
  if [[ "${DPA4C_ALLOW_ANY_MCC:-0}" == "1" ]] \
    || [[ "$PRE_MCC_VER" == *"8a8cb2971e3084fc442baeacb7447e3d73263dc8"* ]] \
    || [[ "$PRE_MCC_VER" =~ (^|[^0-9])5\.2\.0([^0-9]|$) ]]; then
    MUSA_ROOT="$(cd "$(dirname "$MCC_BIN")/.." && pwd)"
    echo "[build_train_v6_mubin] Using preinstalled mcc=$MCC_BIN ($PRE_MCC_VER, MUSA_ROOT=$MUSA_ROOT)"
  else
    echo "[build_train_v6_mubin] Preinstalled mcc ($MCC_BIN: $PRE_MCC_VER) != required 5.2.0; falling back to SHA-256-pinned 5.2.0 SDK."
    MCC_BIN=""
  fi
fi
if [[ -z "$MCC_BIN" ]]; then
  echo "[build_train_v6_mubin] mcc not preinstalled; extracting official SHA-256-pinned MUSA 5.2.0 .deb packages into $TMP_WORK/musa-sdk..."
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
    print(f"[build_train_v6_mubin] Downloading {pkg_name}...", flush=True)
    download_range(BASE_URL + pkg_name, pkg_path)
    actual_sha = sha256_file(pkg_path)
    if actual_sha != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {pkg_name}: got {actual_sha}, expected {expected_sha}")
    # Pure-Python ar + libzstd extractor (T4-r4 BusyBox dpkg-deb silently extracts 0 files on .zst)
    n_files = extract_deb(pkg_path, sdk_dir)
    if n_files <= 0:
        raise RuntimeError(f"Extracted 0 files from {pkg_name}")
    pkg_path.unlink(missing_ok=True)
    print(f"[build_train_v6_mubin] Verified & extracted {pkg_name} (sha256={actual_sha[:12]}..., members={n_files})", flush=True)

bin_entries = []
for root, _, files in os.walk(sdk_dir):
    if Path(root).name == "bin":
        for name in sorted(files):
            p = Path(root) / name
            info = f" -> {os.readlink(p)}" if p.is_symlink() else f" ({p.stat().st_size} B)"
            bin_entries.append(f"  {p.relative_to(sdk_dir)}{info}")
print(f"[build_train_v6_mubin] Extracted SDK bin inventory ({len(bin_entries)} entries):", flush=True)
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
    echo "[build_train_v6_mubin] ERROR: mcc/clang binary not found after extracting MUSA 5.2.0 packages!" >&2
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
  echo "[build_train_v6_mubin] ERROR: lld binary not found under $MUSA_ROOT/bin or /opt/dpa-fast/musa/bin" >&2
  exit 1
fi

echo "[build_train_v6_mubin] MUSA_ROOT=$MUSA_ROOT MCC=$MCC_BIN LLD=$LLD_BIN"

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


KERNELS="dpa4c_v6_b0,dpa4c_v6_b1_s4,dpa4c_v6_b1_s8,dpa4c_v6_b2,dpa4c_v6_b3_s4,dpa4c_v6_b3_s8,dpa4c_v6_b4,dpa4c_v6_b5"
TMP_OBJ="$TMP_WORK/train_v6.o"
TMP_MUBIN="$TMP_WORK/dpa4c_train_v6.mubin"
TMP_MANIFEST="$TMP_WORK/build_manifest_v6.json"

# Check all eight bodies from the same late MIR stream as the linked object.
check_machine_loads() {
  python3 -c '
import re, sys
expected = set(sys.argv[1].split(","))
forbidden = re.compile(
    rb"\bLSU_\w*B(?:256|512)(?:\b|_)|VOLATILE"
    rb"|\bLMA_(?:LD|ST)_(?:B128|U64)_BST[34](?:\b|_)|\.fake"
)
wide = re.compile(rb"\bLMA_(LD|ST)_(B128|U64)(?:_BST(\d+))?_(NOIDX|IDX)\b")

def violations(line):
    yield from forbidden.findall(line)
    for m in wide.finditer(line):
        op, width, bst, mode = m.groups()
        size = 16 if width == b"B128" else 8
        # [store value,] [index, scale,] byte offset, burst stride, ...
        pos = int(op == b"ST") + 2*int(mode == b"IDX")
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
        seen.add(kernel)
        kernel = None
    elif kernel is not None:
        body |= bool(line.strip())
        for token in violations(line):
            hit = (kernel, token.decode())
            if hit not in bad and len(bad) < 12:
                print(kernel, hit[1], line.decode(errors="replace").strip(), file=sys.stderr)
            bad.add(hit)
    elif not line.startswith(b"# ***"):
        sys.stderr.buffer.write(line)
if kernel is not None or bad or expected-seen:
    sys.exit(f"mp_31 MIR audit failed, forbidden={sorted(bad)} missing={sorted(expected-seen)} unfinished={kernel}")
' "$1"
}

compile_object() {
  run_mcc -O3 -std=c++17 -Wall -Wextra -Werror \
    -Wno-unknown-pragmas -Wno-unused-command-line-argument -Wno-pass-failed \
    -x musa --musa-device-only --offload-arch=mp_31 \
    "--musa-path=$MUSA_ROOT" --musa-path-ignore-env \
    "-I$SCRIPT_DIR" -isystem "$MUSA_ROOT/include" \
    -mllvm -disable-machine-licm -fgpu-rdc "${SYS_INC_FLAGS[@]}" "$@" \
    -mllvm -mtgpu-load-store-opt -mllvm -mtgpu-if-convert \
    -c "$MU_SRC" -o "$TMP_OBJ" -mllvm -print-after=mtgpu-linear-scan-fence-setting 2>&1 |
    check_machine_loads "$KERNELS" 2>"$TMP_WORK/mcc.err"
}

# A missing host header can be supplied by the trimmed-sysroot shim. Never
# retry a failed audit with different optimization or resource settings.
if ! compile_object; then
  SHIM_DIR="$TMP_WORK/cxx_shim"
  create_cxx_shim "$SHIM_DIR"
  for round in {1..8}; do
    if ! grep -q 'file not found' "$TMP_WORK/mcc.err"; then
      cat "$TMP_WORK/mcc.err" >&2
      exit 1
    fi
    if compile_object -isystem "$SHIM_DIR"; then
      break
    fi
    miss="$(python3 - "$TMP_WORK/mcc.err" <<'PYEOF'
import re, sys
from pathlib import Path
txt = Path(sys.argv[1]).read_text(encoding="utf-8", errors="ignore")
m = re.search(r"fatal error:\s*'((?:bits|sys)/[A-Za-z0-9_./-]+\.h)'\s+file not found", txt)
print(m.group(1) if m and ".." not in m.group(1) else "")
PYEOF
)"
    if [[ -z "$miss" || -f "$SHIM_DIR/$miss" || $round == 8 ]]; then
      cat "$TMP_WORK/mcc.err" >&2
      exit 1
    fi
    mkdir -p "$SHIM_DIR/$(dirname "$miss")"
    printf '/* auto-stub %s */\n' "$miss" >"$SHIM_DIR/$miss"
  done
fi

# Link once and validate the final ELF resource notes, including the exact
# pointer + six int32 argument layout (32 bytes). No external Python packages.
python3 - "$TMP_OBJ" "$TMP_MUBIN" "$TMP_MANIFEST" "$LLD_BIN" "$MUSA_ROOT/lib" "$KERNELS" "$SCRIPT_DIR" "$TMP_SO" <<'PYEOF'
import hashlib, json, os, shutil, struct, subprocess, sys
from pathlib import Path

obj, mubin, manifest = map(Path, sys.argv[1:4])
lld, musa_lib, req_csv = sys.argv[4:7]
req_syms = req_csv.split(",")
src, launcher = map(Path, sys.argv[7:])
if len(set(req_syms)) != 8:
    raise RuntimeError("expected eight kernel names")
data = obj.read_bytes()
if len(data) < 64 or data[:4] != b"\x7fELF":
    raise RuntimeError(f"Bad ELF object {obj}")
e_type, _ = struct.unpack_from("<HH", data, 16)
if e_type in (2, 3):
    shutil.copy2(obj, mubin)
else:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = musa_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    res = subprocess.run([lld, "-flavor", "gnu", "--no-undefined", "-shared", str(obj), "-o", str(mubin)], env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"lld failed rc={res.returncode}:\n{res.stderr}")

buf = mubin.read_bytes()
e_shoff = struct.unpack_from("<Q", buf, 40)[0]
e_shentsize, e_shnum = struct.unpack_from("<HH", buf, 58)
sections = [struct.unpack_from("<IIQQQQIIQQ", buf, e_shoff + i * e_shentsize) for i in range(e_shnum)]

def mp_unpack(b, pos):
    tag = b[pos]; pos += 1
    if tag <= 0x7F: return tag, pos
    if tag >= 0xE0: return tag - 256, pos
    if 0x80 <= tag <= 0x8F:
        d = {}
        for _ in range(tag & 0x0F): k, pos = mp_unpack(b, pos); v, pos = mp_unpack(b, pos); d[k] = v
        return d, pos
    if 0x90 <= tag <= 0x9F:
        a = []
        for _ in range(tag & 0x0F): v, pos = mp_unpack(b, pos); a.append(v)
        return a, pos
    if 0xA0 <= tag <= 0xBF:
        n = tag & 0x1F; return b[pos:pos+n].decode("utf-8", errors="replace"), pos + n
    if tag == 0xC0: return None, pos
    if tag == 0xC2: return False, pos
    if tag == 0xC3: return True, pos
    if tag in (0xC4, 0xC5, 0xC6):
        fmt = {0xC4: ">B", 0xC5: ">H", 0xC6: ">I"}[tag]; sz = struct.calcsize(fmt)
        n = struct.unpack_from(fmt, b, pos)[0]; pos += sz; return b[pos:pos+n], pos + n
    if tag == 0xCA: return struct.unpack_from(">f", b, pos)[0], pos + 4
    if tag == 0xCB: return struct.unpack_from(">d", b, pos)[0], pos + 8
    if tag in (0xCC, 0xCD, 0xCE, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3):
        fmt = {0xCC: ">B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q", 0xD0: ">b", 0xD1: ">h", 0xD2: ">i", 0xD3: ">q"}[tag]
        sz = struct.calcsize(fmt); return struct.unpack_from(fmt, b, pos)[0], pos + sz
    if tag in (0xD9, 0xDA, 0xDB):
        fmt = {0xD9: ">B", 0xDA: ">H", 0xDB: ">I"}[tag]; sz = struct.calcsize(fmt)
        n = struct.unpack_from(fmt, b, pos)[0]; pos += sz; return b[pos:pos+n].decode("utf-8", errors="replace"), pos + n
    if tag in (0xDC, 0xDD):
        fmt = ">H" if tag == 0xDC else ">I"; sz = struct.calcsize(fmt)
        n = struct.unpack_from(fmt, b, pos)[0]; pos += sz; a = []
        for _ in range(n): v, pos = mp_unpack(b, pos); a.append(v)
        return a, pos
    if tag in (0xDE, 0xDF):
        fmt = ">H" if tag == 0xDE else ">I"; sz = struct.calcsize(fmt)
        n = struct.unpack_from(fmt, b, pos)[0]; pos += sz; d = {}
        for _ in range(n): k, pos = mp_unpack(b, pos); v, pos = mp_unpack(b, pos); d[k] = v
        return d, pos
    raise ValueError(f"msgpack tag 0x{tag:02x}")

notes = {}
for _, sh_type, _, _, sh_off, sh_sz, _, _, _, _ in sections:
    if sh_type != 7: continue
    p, end = sh_off, sh_off + sh_sz
    while p < end:
        namesz, descsz, _ = struct.unpack_from("<III", buf, p); p += 12
        ds = p + ((namesz + 3) & ~3); de = ds + descsz; p = ds + ((descsz + 3) & ~3)
        db = buf[ds:de]
        if b"mtgpu.kernels" not in db and b"amdhsa.kernels" not in db: continue
        meta, _ = mp_unpack(db, 0)
        for kk in ("mtgpu.kernels", "amdhsa.kernels"):
            for rec in meta.get(kk, []):
                if not isinstance(rec, dict) or not isinstance(rec.get(".name"), str):
                    raise RuntimeError("invalid ELF .note kernel entry")
                sym = rec[".name"]
                if sym in notes:
                    raise RuntimeError(f"duplicate ELF .note kernel .name: {sym}")
                notes[sym] = rec

if set(notes) != set(req_syms):
    raise RuntimeError(f"ELF .note kernel mismatch: {set(notes) ^ set(req_syms)}")
summary = {}
for sym, rec in notes.items():
    arch = rec.get(".arch_id")
    if type(arch) is not int or arch != 310:
        raise RuntimeError(f"{sym}: expected .arch_id 310, got {arch!r}")
    treg = rec.get(".temp_reg_count", rec.get(".vgpr_count"))
    priv = rec.get(".private_memory_size", rec.get(".private_segment_fixed_size"))
    lds = rec.get(".shared_memory_size", rec.get(".group_segment_fixed_size"))
    # mcc may omit .kernarg_segment_size. v5 uses .argBase offsets in DWORDs.
    args = [a[".argBase"] for a in rec[".args"] if a.get(".kind") == 18]
    sizes = [a[".size"] for a in args]
    if (any(type(a.get(key)) is not int for a in args for key in (".size", ".offset", ".align"))
            or sizes != [8, 4, 4, 4, 4, 4, 4] or [a[".align"] for a in args] != sizes):
        raise RuntimeError(f"{sym}: bad args {args}")
    off = args[0][".offset"]
    if off < 0 or off % 2 or [a[".offset"]-off for a in args] != [0,2,3,4,5,6,7]:
        raise RuntimeError(f"{sym}: non-contiguous arguments")
    karg = rec.get(".kernarg_segment_size", sum(sizes))
    if type(karg) is not int or karg != 32:
        raise RuntimeError(f"{sym}: invalid 32-byte kernel ABI")
    print(f"  [ELF .note] {sym}: arch={arch} treg={treg} priv={priv}B lds={lds}B arg={karg}B", flush=True)
    if type(priv) is not int or priv != 0 or rec.get(".private_segment_fixed_size", 0) != 0:
        raise RuntimeError(f"{sym}: FAIL-CLOSED 0-SPILL GATE FAILED")
    lds_limit = 8192 if sym == "dpa4c_v6_b4" else 23648 if sym.startswith("dpa4c_v6_b3_") else 49152
    if type(lds) is not int or not 0 <= lds <= lds_limit:
        raise RuntimeError(f"{sym}: invalid LDS {lds}")
    if type(treg) is not int or not 0 < treg <= 128:
        raise RuntimeError(f"{sym}: invalid TREG {treg}")
    summary[sym] = dict(treg=treg, priv=priv, lds=lds, arch=arch, kernarg=karg)
files = [src / name for name in ("dpa4c_train_v6_abi.h", "dpa4c_train_v6_kernels.mu",
                                 "dpa4c_train_v6_launcher.c", "build_train_v6_mubin.sh")]
files.extend((mubin, launcher))
report = dict(abi_version=2640, arch="mp_31", lso=True, mir_checked=True,
              core=dict(zero_spill=True, kernels=summary),
              sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PYEOF

chmod 755 "$TMP_SO"
chmod 644 "$TMP_MUBIN" "$TMP_MANIFEST"
mv -f "$TMP_SO" "$OUT_SO"
mv -f "$TMP_MUBIN" "$OUT_DIR/dpa4c_train_v6.mubin"
mv -f "$TMP_MANIFEST" "$OUT_DIR/build_manifest_v6.json"
echo "[build_train_v6_mubin] ABI 2640 LSO=true, all 8 kernels passed MIR and ELF audits"

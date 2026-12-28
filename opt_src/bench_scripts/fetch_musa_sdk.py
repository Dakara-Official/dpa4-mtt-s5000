#!/usr/bin/env python3
"""SHA-256-pinned offline-reproducible MUSA 5.2.0 build-time SDK extractor.

Used during container image build and development benchmarks when
`/usr/local/musa/bin/mcc` is absent from the base image, matching T4-r4's
official `setup_triton.py` package versions and BusyBox-compatible ctypes
zstd decompression. Removed before the final image layer commits.
"""

from __future__ import annotations

import ctypes as C
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

MUSA_DEB_BASE = "https://dl.mthreads.com/repo/repository/ubuntu2204/pool/jammy/amd64/"
MUSA_PKGS = (
    ("mtcc-5-2_5.2.0_amd64.deb", "22a37d7af78ea5bd25e72b7d9549bb02a2512c852617c2e87ecf6a27b5d242d1"),
    ("musa-musart-dev-5-2_5.2.0_amd64.deb", "7e235c9efc2d85adcc752870cdc955af77c3591ed767ec6775d942ef21408bdf"),
    ("mtxas-5-2_5.2.0_amd64.deb", "75ac91d51724ac0269fd4e7252ec22a84545f0585acd66f88aea2b27d4315fb9"),
)


class _ZstdBuf(C.Structure):
    _fields_ = [("src", C.c_void_p), ("size", C.c_size_t), ("pos", C.c_size_t)]


def _load_zstd():
    lib = next(Path("/opt/dpa-fast/toolchain/usr/lib/x86_64-linux-gnu").glob("libzstd.so.1*"), None)
    z = C.CDLL(str(lib) if lib else "libzstd.so.1")
    z.ZSTD_createDStream.restype = C.c_void_p
    z.ZSTD_initDStream.argtypes = [C.c_void_p]
    z.ZSTD_isError.argtypes = [C.c_size_t]
    z.ZSTD_isError.restype = C.c_uint
    z.ZSTD_decompressStream.argtypes = [C.c_void_p, C.POINTER(_ZstdBuf), C.POINTER(_ZstdBuf)]
    z.ZSTD_decompressStream.restype = C.c_size_t
    return z


class _ZstdReader(io.RawIOBase):
    def __init__(self, z, fh, remaining: int):
        self.z = z
        self.fh = fh
        self.rem = remaining
        self.st = z.ZSTD_createDStream()
        self.ib = _ZstdBuf(None, 0, 0)
        self.keep = None
        self.done = False
        z.ZSTD_initDStream(self.st)

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        if self.done:
            return 0
        ob = _ZstdBuf(C.cast((C.c_char * len(b)).from_buffer(b), C.c_void_p), len(b), 0)
        while ob.pos == 0:
            if self.ib.pos == self.ib.size:
                if self.rem == 0:
                    self.done = True
                    return 0
                chunk = self.fh.read(min(1048576, self.rem))
                self.rem -= len(chunk)
                self.keep = C.create_string_buffer(chunk)
                self.ib = _ZstdBuf(C.cast(self.keep, C.c_void_p), len(chunk), 0)
            rc = self.z.ZSTD_decompressStream(self.st, C.byref(ob), C.byref(self.ib))
            if self.z.ZSTD_isError(rc):
                raise RuntimeError(f"ZSTD_decompressStream error rc={rc}")
        return int(ob.pos)


def _download_resumable(url: str, dst: Path, chunk_bytes: int = 16 * 1024 * 1024, workers: int = 8,
                        *, signed_get: bool = False) -> None:
    import concurrent.futures
    import time

    # Pre-signed object-store mirrors sign GET requests only. The one-byte probe also verifies range support.
    probe = (urllib.request.Request(url, headers={"Range": "bytes=0-0"}) if signed_get
             else urllib.request.Request(url, method="HEAD"))
    with urllib.request.urlopen(probe, timeout=30) as r:
        if signed_get:
            total = int(r.headers["Content-Range"].rsplit("/", 1)[1]) if r.status == 206 else 0
        else:
            total = int(r.headers.get("Content-Length", "0")) if "bytes" in r.headers.get("Accept-Ranges", "").lower() else 0
    if total <= 0:
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as r, dst.open("wb") as fh:
                    shutil.copyfileobj(r, fh, 1048576)
                return
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 + attempt)
        return

    fd = os.open(str(dst), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, total)
        ranges = [(pos, min(pos + chunk_bytes - 1, total - 1)) for pos in range(0, total, chunk_bytes)]

        def fetch_chunk(span):
            start, end = span
            need = end - start + 1
            for attempt in range(8):
                try:
                    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                    with urllib.request.urlopen(req, timeout=30) as r:
                        data = r.read()
                    if len(data) != need:
                        raise IOError(f"short range {start}-{end}: {len(data)} != {need}")
                    os.pwrite(fd, data, start)
                    return need
                except Exception:
                    if attempt == 7:
                        raise
                    time.sleep(min(8, 1 + attempt))

        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as ex:
            list(ex.map(fetch_chunk, ranges))
        dt = max(time.monotonic() - t0, 1e-3)
        print(f"[SDK] Downloaded {dst.name} ({total / 1048576:.1f} MiB) in {dt:.1f}s ({total / 1048576 / dt:.1f} MiB/s)", flush=True)
    finally:
        os.close(fd)


def fetch_and_extract(sdk_dir: Path, urls: dict | None = None) -> None:
    sdk_dir.mkdir(parents=True, exist_ok=True)
    z = _load_zstd()
    for name, expected_sha in MUSA_PKGS:
        deb_path = sdk_dir / name
        signed = (urls or {}).get(name)
        print(f"[SDK] {'mirror' if signed else 'dl.mthreads.com'} {name}", flush=True)
        _download_resumable(signed or MUSA_DEB_BASE + name, deb_path, signed_get=bool(signed))
        h = hashlib.sha256()
        with deb_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1048576), b""):
                h.update(chunk)
        if h.hexdigest() != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch for {name}: got {h.hexdigest()} != {expected_sha}")
        with deb_path.open("rb") as fh:
            if fh.read(8) != b"!<arch>\n":
                raise RuntimeError(f"Invalid ar header in {name}")
            while True:
                hdr = fh.read(60)
                if not hdr:
                    break
                member = hdr[:16].decode("ascii").strip().rstrip("/")
                size = int(hdr[48:58])
                offset = fh.tell()
                if member.startswith("data.tar"):
                    stream = io.BufferedReader(_ZstdReader(z, fh, size)) if member.endswith(".zst") else fh
                    with tarfile.open(fileobj=stream, mode="r|*") as tf:
                        deferred = []
                        for m in tf:
                            rel = m.name.lstrip("./")
                            if not rel or ".." in rel.split("/"):
                                continue
                            dst = sdk_dir / rel
                            if m.isfile() and any(x in rel for x in ("/bin/", "/include/", "/mtgpu/", ".so", ".bc", ".cfg")):
                                dst.parent.mkdir(parents=True, exist_ok=True)
                                with open(dst, "wb") as out:
                                    shutil.copyfileobj(tf.extractfile(m), out)
                                dst.chmod(m.mode & 0o777)
                            elif m.issym():
                                dst.parent.mkdir(parents=True, exist_ok=True)
                                if dst.exists() or dst.is_symlink():
                                    dst.unlink()
                                target = str(sdk_dir / m.linkname.lstrip("/")) if m.linkname.startswith("/") else m.linkname
                                dst.symlink_to(target)
                            elif m.islnk():
                                dst.parent.mkdir(parents=True, exist_ok=True)
                                if dst.exists() or dst.is_symlink():
                                    dst.unlink()
                                src = sdk_dir / m.linkname.lstrip("./")
                                if src.exists():
                                    os.link(src, dst)
                                else:
                                    deferred.append((src, dst))
                        for src, dst in deferred:
                            if src.exists():
                                os.link(src, dst)
                    break
                fh.seek(offset + size + (size % 2))
        deb_path.unlink(missing_ok=True)


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/dpa_musa_sdk")
    fetch_and_extract(out_dir, json.loads(Path(sys.argv[2]).read_bytes()) if len(sys.argv) > 2 else None)

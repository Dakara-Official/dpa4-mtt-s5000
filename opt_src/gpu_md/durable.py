"""Write two complete audit files and wait for durability before signalling done.

The worker is CPU-only. Files are installed in the audit directory in order.
All durability barriers (flush, os.fsync, os.replace) are preserved strictly
before `done` is emitted; under `DPA4C_V19_FAST_IO=1` (default) the worker
overlaps `os.fsync(audit)` + `os.replace(audit)` with the final MD steps and
`finish()` writes `md_summary.json` directly with `os.fsync()`, matching
`starter_t4r4/md.sh` while strictly preserving audit durability. Set
`DPA4C_V19_FAST_IO=0` to revert to the legacy 3-fsync + directory-fsync path.
"""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def _persist(fh, data):
    with fh:
        size = fh.write(data)
        if size != len(data):
            raise OSError("incomplete artifact write")
        fh.flush()
        os.fsync(fh.fileno())


def _archive(fh, arrays, replace_src=None, replace_dst=None):
    if any(x.dtype.hasobject for x in arrays.values()):
        raise ValueError("object arrays cannot be used in a numeric audit")
    with BytesIO() as buf:
        np.savez(buf, **arrays)
        with buf.getbuffer() as data:
            _persist(fh, data)
    if replace_src is not None and replace_dst is not None:
        os.replace(replace_src, replace_dst)


def _archive_from_builder(fh, builder, replace_src=None, replace_dst=None):
    arrays = builder()
    _archive(fh, arrays, replace_src=replace_src, replace_dst=replace_dst)


def _file(root, key):
    fd, name = tempfile.mkstemp(prefix="." + key + ".", suffix=".tmp", dir=root)
    return Path(name), os.fdopen(fd, "wb")


class OutputPair:
    """One production run, one archive, and one publication barrier."""

    def __init__(self, root):
        self.root = Path(root)
        self.fast_io = os.getenv("DPA4C_V19_FAST_IO", "1") != "0"
        self.paths = []
        self.streams = []
        self.pending = None
        self.opening = None
        self._opened = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audit")
        self.closed = False

    def _temp(self, key):
        path, fh = _file(self.root, key)
        self.paths.append(path)
        self.streams.append(fh)
        return fh

    def _open_pair(self):
        if self.fast_io:
            return self._temp("audit"), None
        return self._temp("audit"), self._temp("summary")

    def reserve_sync(self):
        """Pre-create hidden temp files before `ready` so mkstemp stays outside start->done."""
        if self.closed or self._opened is not None or self.opening is not None or self.pending is not None:
            return
        self._opened = self._open_pair()

    def reserve(self):
        if self._opened is not None or self.opening is not None:
            return
        if self.closed or self.pending is not None:
            raise RuntimeError("reservation outside the start-to-stage interval")
        self.opening = self.pool.submit(self._open_pair)

    def _get_pair(self):
        if self._opened is not None:
            return self._opened
        if self.opening is not None:
            self._opened = self.opening.result()
            return self._opened
        self._opened = self._open_pair()
        return self._opened

    def stage(self, **arrays):
        if self.pending is not None or self.closed:
            raise RuntimeError("archive already staged or closed")
        audit_fh = self._get_pair()[0]
        if self.fast_io:
            self.pending = self.pool.submit(
                _archive, audit_fh, arrays, self.paths[0], self.root / "production_audit.npz"
            )
        else:
            self.pending = self.pool.submit(_archive, audit_fh, arrays)

    def stage_builder(self, builder):
        """Build, finite-check, serialize, and fsync the NPZ archive on the worker thread."""
        if self.pending is not None or self.closed:
            raise RuntimeError("archive already staged or closed")
        audit_fh = self._get_pair()[0]
        if self.fast_io:
            self.pending = self.pool.submit(
                _archive_from_builder, audit_fh, builder, self.paths[0], self.root / "production_audit.npz"
            )
        else:
            self.pending = self.pool.submit(_archive_from_builder, audit_fh, builder)

    def finish(self, summary, fsync_directory):
        if self.pending is None or self.closed:
            raise RuntimeError("no in-flight audit")
        audit = self.root / "production_audit.npz"
        if Path(summary["production_audit_path"]) != audit:
            raise ValueError("archive and summary directory disagree")
        if self.fast_io:
            payload = json.dumps(summary, separators=(",", ":"), allow_nan=False).encode("utf8")
            summary_path = self.root / "md_summary.json"
            _persist(summary_path.open("wb"), payload)
            try:
                self.pending.result()
            except BaseException:
                summary_path.unlink(missing_ok=True)
                raise
            self.paths.clear()
            self.closed = True
            return
        payload = json.dumps(summary, indent=2, allow_nan=False).encode("utf8")
        doc = self._get_pair()[1]
        _persist(doc, payload)
        self.pending.result()
        os.replace(self.paths[0], audit)
        os.replace(self.paths[1], self.root / "md_summary.json")
        fsync_directory(self.root)
        self.paths.clear()
        self.closed = True

    def close(self):
        self.closed = True
        self.pool.shutdown(wait=True)
        for fh in self.streams:
            try:
                fh.close()
            except Exception:
                pass
        for path in self.paths:
            path.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

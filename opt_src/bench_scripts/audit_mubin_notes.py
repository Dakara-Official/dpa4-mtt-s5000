#!/usr/bin/env python3
"""Strict multi-TU MTGPU ELF64 .note verifier for DPA4C Nano S5000 images.

Shared single source of truth invoked by BOTH:
  - Dockerfile.v11.whitebox (72h standalone whitebox rebuild)
  - container image builds (standalone whitebox builder)

Enforces:
  1. Exact 6 mandatory .mubin artifacts exist and are non-empty.
  2. Multi-TU aggregation across ALL SHT_NOTE sections and ALL MTGPU note entries.
  3. Exact expected kernel count per .mubin (220+203+42+35+8+136 = 644).
  4. Unique non-empty kernel `.name` per .mubin.
  5. Explicit integer `.private_memory_size == 0` metadata on EVERY kernel
     (rejects BOTH nonzero register spills AND missing private-memory metadata).
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

EXPECTED_ROSTER: list[tuple[str, int]] = [
    ("infer_engine/cand_musa_src/dpa4c_kernels.mubin", 220),
    ("infer_engine/cand_musa_src/dpa4c_v7_kernels.mubin", 203),
    ("gpu_md/musa_src/dpa4c_md_kernels.mubin", 42),
    ("train_engine/musa_src/dpa4c_train_kernels.mubin", 35),
    ("train_engine/musa_src/dpa4c_train_v6.mubin", 8),
    ("train_engine/musa_src/dpa4c_train_v7.mubin", 136),
]


def mp(b: bytes, p: int = 0):
    x = b[p]
    p += 1
    if x <= 0x7F:
        return x, p
    if x >= 0xE0:
        return x - 256, p
    if 0xA0 <= x <= 0xBF:
        n = x & 31
        return b[p : p + n].decode("utf-8", "replace"), p + n
    if 0x90 <= x <= 0x9F:
        a = []
        for _ in range(x & 15):
            v, p = mp(b, p)
            a.append(v)
        return a, p
    if 0x80 <= x <= 0x8F:
        d = {}
        for _ in range(x & 15):
            k, p = mp(b, p)
            v, p = mp(b, p)
            d[k] = v
        return d, p
    if x == 0xC0:
        return None, p
    if x == 0xC2:
        return False, p
    if x == 0xC3:
        return True, p
    if x in (0xC4, 0xD9):
        n = b[p]
        val = b[p + 1 : p + 1 + n]
        return (val if x == 0xC4 else val.decode("utf-8", "replace")), p + 1 + n
    if x in (0xC5, 0xDA):
        n = struct.unpack_from(">H", b, p)[0]
        val = b[p + 2 : p + 2 + n]
        return (val if x == 0xC5 else val.decode("utf-8", "replace")), p + 2 + n
    if x in (0xC6, 0xDB):
        n = struct.unpack_from(">I", b, p)[0]
        val = b[p + 4 : p + 4 + n]
        return (val if x == 0xC6 else val.decode("utf-8", "replace")), p + 4 + n
    fmts = {
        0xCA: (">f", 4),
        0xCB: (">d", 8),
        0xCC: (">B", 1),
        0xCD: (">H", 2),
        0xCE: (">I", 4),
        0xCF: (">Q", 8),
        0xD0: (">b", 1),
        0xD1: (">h", 2),
        0xD2: (">i", 4),
        0xD3: (">q", 8),
    }
    if x in fmts:
        f, s = fmts[x]
        return struct.unpack_from(f, b, p)[0], p + s
    if x in (0xDC, 0xDD):
        f, s = (">H", 2) if x == 0xDC else (">I", 4)
        n = struct.unpack_from(f, b, p)[0]
        p += s
        a = []
        for _ in range(n):
            v, p = mp(b, p)
            a.append(v)
        return a, p
    if x in (0xDE, 0xDF):
        f, s = (">H", 2) if x == 0xDE else (">I", 4)
        n = struct.unpack_from(f, b, p)[0]
        p += s
        d = {}
        for _ in range(n):
            k, p = mp(b, p)
            v, p = mp(b, p)
            d[k] = v
        return d, p
    raise ValueError(f"Unsupported msgpack tag: {hex(x)}")


def note_kernels(mb: Path) -> list[dict]:
    b = mb.read_bytes()
    if len(b) < 64 or b[:4] != b"\x7fELF" or b[4] != 2 or b[5] != 1:
        raise ValueError(f"Not a valid little-endian ELF64 binary: {mb}")
    e_shoff = struct.unpack_from("<Q", b, 40)[0]
    es, en = struct.unpack_from("<HH", b, 58)
    out: list[dict] = []
    for i in range(en):
        sh = struct.unpack_from("<IIQQQQIIQQ", b, e_shoff + i * es)
        if sh[1] == 7:  # SHT_NOTE
            raw = b[sh[4] : sh[4] + sh[5]]
            o = 0
            while o + 12 <= len(raw):
                ns, ds, _ = struct.unpack_from("<III", raw, o)
                o += 12
                nm = raw[o : o + ns].rstrip(b"\x00").decode("ascii", "replace")
                o += (ns + 3) & ~3
                desc = raw[o : o + ds]
                o += (ds + 3) & ~3
                if nm == "MTGPU" and ds:
                    decoded = mp(desc, 0)[0]
                    if isinstance(decoded, dict):
                        out.extend(decoded.get("mtgpu.kernels", []))
    return out


def audit_tree(root: Path, roster: list[tuple[str, int]] = EXPECTED_ROSTER, verbose: bool = True) -> dict:
    errors: list[str] = []
    spills: list[tuple[str, int]] = []
    missing_priv: list[str] = []
    file_counts: dict[str, int] = {}
    tot = 0

    for rel, exp_cnt in roster:
        mb = root / rel
        if not (mb.is_file() and mb.stat().st_size > 0):
            errors.append(f"missing_or_empty:{rel}")
            continue
        ks = [km for km in note_kernels(mb) if not str(km.get(".name")).endswith("_ConstCalcProg")]
        file_counts[rel] = len(ks)
        if verbose:
            print(f"  mubin={rel} ({mb.stat().st_size} B, {len(ks)}/{exp_cnt} kernels in .note):", flush=True)
        if len(ks) != exp_cnt:
            errors.append(f"count_mismatch:{rel}:got={len(ks)}:expected={exp_cnt}")
        seen_names: set[str] = set()
        for km in ks:
            tot += 1
            nm = km.get(".name")
            if not isinstance(nm, str) or not nm.strip():
                errors.append(f"missing_kernel_name:{rel}")
                nm = "?"
            elif nm in seen_names:
                errors.append(f"duplicate_kernel_name:{rel}:{nm}")
            else:
                seen_names.add(nm)
            if km.get(".arch_id") != 310 or any(km.get(k, True) not in (True, 1, "true")
                                                for k in (".lso", ".lso_enabled", ".enable_lso")):
                errors.append(f"bad_arch_or_lso:{rel}:{nm}")
            if any(km.get(k, 0) != 0 for k in (".spill_size", ".spill_memory_size", ".spill_count",
                                              ".spill_reg_count", ".spilled_reg_count")):
                errors.append(f"spill_metadata:{rel}:{nm}")
            if ".private_memory_size" not in km or not isinstance(km[".private_memory_size"], int) or isinstance(km[".private_memory_size"], bool):
                missing_priv.append(f"{rel}:{nm}")
                priv_str = "MISSING"
            else:
                priv = km[".private_memory_size"]
                priv_str = f"{priv}B"
                if priv != 0:
                    spills.append((f"{rel}:{nm}", priv))
            if verbose:
                print(
                    f"    {nm:30s} | treg={km.get('.temp_reg_count')}/{km.get('.temp_reg_max_num')} "
                    f"sreg={km.get('.shared_reg_count')} priv={priv_str} lds={km.get('.shared_memory_size')}B "
                    f"blk={km.get('.max_block_size')} bar={km.get('.has_barrier')} slot={km.get('.slot_reg_count')}",
                    flush=True,
                )

    if missing_priv:
        errors.append(f"missing_private_memory_metadata:{len(missing_priv)}:{missing_priv[:5]}")
    if spills:
        errors.append(f"nonzero_spills:{spills[:5]}")
    exp_tot = sum(c for _, c in roster)
    if tot != exp_tot:
        errors.append(f"total_kernel_mismatch:got={tot}:expected={exp_tot}")

    rep = {
        "passed": len(errors) == 0,
        "total": tot,
        "expected_total": exp_tot,
        "file_counts": file_counts,
        "nonzero_spills": spills,
        "missing_priv_count": len(missing_priv),
        "errors": errors,
    }
    if verbose:
        print(
            f"=== NOTE_AUDIT_SUMMARY total={tot}/{exp_tot} nonzero_spills={spills} "
            f"missing_priv={len(missing_priv)} passed={rep['passed']} ===",
            flush=True,
        )
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit compiled MTGPU .mubin .note metadata")
    ap.add_argument("--root", type=Path, default=Path("/opt/dpa-opt"), help="Root directory containing infer_engine/train_engine/gpu_md")
    ap.add_argument("--infer-md", action="store_true", help="Check staged build/ and md_build/ only")
    ap.add_argument("--quiet", action="store_true", help="Suppress per-kernel listing")
    args = ap.parse_args()
    roster = EXPECTED_ROSTER
    if args.infer_md:
        roster = [(str(Path("md_build" if rel.startswith("gpu_md/") else "build") / Path(rel).name), count)
                  for rel, count in roster if rel.startswith(("infer_engine/", "gpu_md/"))]
    rep = audit_tree(args.root, roster, verbose=not args.quiet)
    if not rep["passed"]:
        print(f"NOTE_AUDIT_FAILED: {json.dumps(rep)}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

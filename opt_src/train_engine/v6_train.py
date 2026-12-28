"""Six-launch mp_31 training for batch-one DPA4C, with device-resident Adam banks."""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np


MUSA_SRC = Path(__file__).resolve().parent / "musa_src"
LAUNCHER = "libdpa4c_train_v6.so"
MUBIN = "dpa4c_train_v6.mubin"
MANIFEST = "build_manifest_v6.json"
ABI = 2640
MAX_N = 160
MAX_TYPES = 128
FINAL_STATUS = 116
NSTATUS = FINAL_STATUS + 1
KERNELS = tuple("dpa4c_v6_" + name for name in
                "b0 b1_s4 b1_s8 b2 b3_s4 b3_s8 b4 b5".split())
SLOTS = """
P0 P1 M0 M1 V0 V1 GRAD PACK0 PACK1 OFF TYPE_IDS MEAN INVS BIAS STEP NF BANK SNAP STATUS
FRAMES SCHED META TYPE LABEL_E LABEL_F ROWS REC C_TILE KP DIV CS GRP_R GRP_PTR JET16 PF
Z MOM G_RED G_DESC FIT ATOM_E ENERGY FORCE GE Q TG PRO PPF PRAD RAD_TAPE
C TILE_GRP TILE_PTR REC_F GRP_EDGE PF_STAGE TE_CENTER PF_BETA
""".split()
PARAMS = """type_emb freqs rad_w0 rad_w1 pf_w0 pf_w1 wa1 wa2 wp2
fit_w0 fit_b0 fit_w1 fit_b1 fit_w2 fit_b2 fit_w3 fit_b3""".split()
GRAD_ONLY, SAVE_GRAD = 1, 4
BANK_KEYS = ("P0", "M0", "V0", "PACK0", "P1", "M1", "V1", "PACK1")
STATE_KEYS = BANK_KEYS + ("BANK", "STEP", "NF", "STATUS")


def _artifact_dir():
    override = os.environ.get("DPA_TRAIN_MUBIN_DIR", "").strip()
    return Path(override).resolve() if override else MUSA_SRC


def is_v6_native_available(device) -> bool:
    """Accept only the audited pair of binaries from a single build."""
    if getattr(device, "type", None) != "musa":
        return False
    try:
        import torch
        if not torch.musa.is_available():
            return False
        root = _artifact_dir()
        if not all((root / name).is_file() for name in (LAUNCHER, MUBIN, MANIFEST)):
            return False
        manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
        core = manifest["core"]
        kernels = core["kernels"]
        if (manifest["abi_version"] != ABI or manifest["arch"] != "mp_31"
                or manifest["lso"] is not True or manifest["mir_checked"] is not True
                or core["zero_spill"] is not True or set(kernels) != set(KERNELS)):
            return False
        for name, record in kernels.items():
            limit = 8192 if name.endswith("_b4") else 23648 if "_b3_" in name else 49152
            if (any(type(record[k]) is not int for k in ("priv", "arch", "kernarg", "lds", "treg"))
                    or record["priv"] != 0 or record["arch"] != 310 or record["kernarg"] != 32
                    or not 0 <= record["lds"] <= limit or not 0 < record["treg"] <= 128):
                return False
        return all(hashlib.sha256((root / name).read_bytes()).hexdigest() == manifest["sha256"][name]
                   for name in (MUBIN, LAUNCHER))
    except (ImportError, AttributeError, OSError, RuntimeError, KeyError, TypeError, ValueError):
        return False


def is_v6_eligible(dataset, optimizer, enable_ema) -> bool:
    """The device update implements ordinary, unclipped Adam with fixed coefficients."""
    if (enable_ema or os.environ.get("DPA_TRAIN_V6", "1").strip().lower() in ("0", "false", "no", "off")
            or os.environ.get("DPA_TRAIN_ENGINE", "").strip().lower() == "v5"):
        return False
    pool = dataset.merged_trn_pool
    if pool is None or pool.v5_pool is None or int(pool.batch_size) != 1:
        return False
    ids = dataset.unique_type_ids
    if not (1 <= int(pool.n_pad) <= MAX_N and 1 <= int(dataset.t_act) == len(ids) <= 3):
        return False
    try:
        rows = int(optimizer.views["type_emb"].shape[0])
        betas = getattr(optimizer, "betas", None)
        if betas is None:
            betas = (optimizer.beta1, optimizer.beta2)
        return (len(set(ids)) == len(ids) and 0 <= min(ids) and max(ids) < rows <= MAX_TYPES
                and tuple(betas) == (0.9, 0.999) and optimizer.eps == 1e-8
                and optimizer.weight_decay == 0.0 and optimizer.gradient_max_norm == 0.0
                and not optimizer.decoupled_weight_decay)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False


@dataclass(frozen=True)
class StaticFrame:
    rows: np.ndarray             # flattened center, neighbor type
    rec: np.ndarray              # neighbor, radius, deterministic slot, reverse record
    C: np.ndarray
    K: np.ndarray
    P: np.ndarray
    KD: np.ndarray
    div: np.ndarray
    cs: np.ndarray
    grp_r: np.ndarray
    grp_ptr: np.ndarray


def coefficients(d):
    """Compute in the input precision. FP32 order agrees with GPUStaticDataset."""
    f = d.dtype.type
    r = np.sqrt((d * d).sum(axis=1) + f(1e-14))
    inv = f(1) / r
    u = d * inv[:, None]
    x, y, z = u.T
    h = np.clip((f(6) - r) / f(6), f(0), f(1))
    t = f(1) - h
    h2, t2 = h * h, t * t
    a = (h2 * h2) * (1 + t * (4 + t * (10 + t * (20 + t * 35))))
    ap = f(-280 / 6) * (h2 * h) * (t2 * t2)
    s = np.sqrt(f(3))
    snorm = x*x + y*y + z*z
    B = np.stack((x, y, z, s*x*y, s*y*z, (3*z*z - snorm)*0.5,
                  s*x*z, (x*x - y*y)*(s*0.5)), axis=1)
    db = np.zeros((len(d), 8, 3), dtype=f)
    db[:, :3] = np.eye(3, dtype=f)
    db[:, 3, 0], db[:, 3, 1] = s*y, s*x
    db[:, 4, 1], db[:, 4, 2] = s*z, s*y
    db[:, 5, 0], db[:, 5, 1], db[:, 5, 2] = -x, -y, 2*z
    db[:, 6, 0], db[:, 6, 2] = s*z, s*x
    db[:, 7, 0], db[:, 7, 1] = s*x, -s*y
    du = (np.eye(3, dtype=f) - u[:, None, :] * u[:, :, None]) * inv[:, None, None]
    a2 = a*a
    C = np.column_stack((a, a2[:, None] * B))
    P = C[:, :, None] * u[:, None, :]
    K = np.empty_like(P)
    K[:, 0] = ap[:, None] * u
    K[:, 1:] = ((2*a)[:, None, None] * B[:, :, None] * K[:, :1]
                + a2[:, None, None] * (db @ du))
    KD = np.stack((2*a, 4*a2*a), axis=1)[:, :, None] * K[:, :1]
    return r, C, K, P, KD


def static_frame(d, i, j, types, T, *, fp64=False, pool_r=None):
    """Exact bits32 radius key, stable (center, type, neighbor, radius) CSR.

    fp64 is for derivative tests on symmetric geometries. The deployed path uses
    only the pool's FP32 radii. All sums across duplicate images round once.
    """
    dtype = np.float64 if fp64 else np.float32
    i, j, types = (np.asarray(x, dtype=np.int32) for x in (i, j, types))
    n = len(types)
    r, C, K, P, KD = coefficients(np.asarray(d, dtype=dtype).reshape(-1, 3))
    if len(r) != len(i) or len(i) != len(j) or not np.isfinite(r).all():
        raise ValueError("inconsistent directed edge vectors")
    bits, g = np.unique(r.astype(np.float32).view(np.uint32), return_inverse=True)
    g = g.reshape(-1).astype(np.int32)
    radii = bits.view(np.float32)
    if pool_r is not None:
        if not np.array_equal(bits, pool_r.view(np.uint32)):
            raise ValueError("radius bits disagree with V5CompactPool")
        radii = pool_r
    if fp64:
        radii = np.empty(len(bits), dtype=dtype)
        radii[g] = r
        if not np.array_equal(radii[g], r):
            raise ValueError("FP64 test requires equal radii for each FP32 key")

    div = np.zeros((n, 2), dtype=dtype)
    a2 = C[:, 0] * C[:, 0]
    np.add.at(div, i, np.stack((a2, a2*a2), axis=1))
    div = np.sqrt(div + dtype(0.25))
    order = np.lexsort((g, j, types[j], i))
    i, j, g = i[order], j[order], g[order]
    heads = np.flatnonzero(np.r_[True, (np.diff(i) != 0) | (np.diff(j) != 0)
                                      | (np.diff(g) != 0)][:len(g)])

    def fold(arr):
        return np.add.reduceat(arr[order], heads, axis=0, dtype=np.float64).astype(dtype)

    C, K, P, KD = map(fold, (C, K, P, KD))
    i, j, g = i[heads], j[heads], g[heads]
    fwd = np.lexsort((g, j, i))
    rev = np.lexsort((g, i, j))
    twin = np.empty(len(i), dtype=np.int32)
    twin[fwd] = rev
    if not (np.array_equal(i[twin], j) and np.array_equal(j[twin], i)
            and np.array_equal(g[twin], g)):
        raise ValueError("unpaired directed records")
    pair = i*T + types[j]
    rows = np.zeros(n*T + 1, dtype=np.int32)
    np.cumsum(np.bincount(pair, minlength=n*T), out=rows[1:])
    cs = np.zeros((n*T, 9), dtype=np.float64)
    np.add.at(cs, pair, C)

    mult = np.bincount(g, minlength=len(bits))
    bucket = (mult > 2).astype(int) + (mult > 8)
    permutation = np.argsort(bucket, kind="stable")
    remap = np.empty(len(bits), dtype=np.int32)
    remap[permutation] = np.arange(len(bits))
    rec_grp = remap[g]
    rec_slot = np.empty(len(g), dtype=np.int32)
    rec_slot[np.argsort(rec_grp, kind="stable")] = np.arange(len(g))
    ptr = np.zeros(len(bits) + 1, dtype=np.int32)
    np.cumsum(mult[permutation], out=ptr[1:])
    rec = np.stack((j, rec_grp, rec_slot, twin), axis=1)
    return StaticFrame(rows, rec, C, K, P, KD, div, cs.astype(dtype).reshape(n, T, 9),
                       radii[permutation], ptr)


def pack_group_edges(frame, types, T, base):
    """One int4 per radius slot. Only the record index is global."""
    types = np.asarray(types, dtype=np.int32)
    i = np.repeat(np.arange(len(types), dtype=np.int32), np.diff(frame.rows[::T]))
    j, _, slot, _ = frame.rec.T
    edge = np.empty((len(j), 4), dtype=np.int32)
    edge[slot, 0] = i
    edge[slot, 1] = j
    edge[slot, 2] = base + np.arange(len(j), dtype=np.int32)
    edge[slot, 3] = types[i]*T + types[j]
    return edge


def pack_warp_tiles(rows, rec, C, T):
    """B1 reads only C and group IDs. Padding lanes have zero coefficients."""
    F, width = rows.shape
    if T not in (1, 2, 3) or (width-1) % T or np.any(rows[:, 0]):
        raise ValueError("invalid species CSR")
    N = (width-1)//T
    degree = np.diff(rows, axis=1)
    if (np.any(degree < 0) or rows[:, -1].sum() != len(rec) or rec.shape[1:] != (4,)
            or C.shape != (len(rec), 9)):
        raise ValueError("inconsistent record spans")
    if (rows.dtype != np.int32 or rec.dtype != np.int32 or
            C.dtype != np.float32):
        raise TypeError("tile storage requires int32 indices and FP32 coefficients")
    offsets = np.empty(degree.size+1, np.int64)
    offsets[0] = 0
    np.cumsum((degree.astype(np.int64)+31)//32, out=offsets[1:])
    count = int(offsets[-1])
    if max(count*288, len(rec)*60) > np.iinfo(np.int32).max:
        raise OverflowError("32-bit coefficient index overflow")
    ptr = np.empty((F, N, T+1), np.int32)
    ptr[:, :, :T] = offsets[:-1].reshape(F, N, T)
    ptr[:, :, T] = offsets[T::T].reshape(F, N)
    c_tile = np.zeros((count, 9, 32), np.float32)
    grp = np.zeros((count, 32), np.int32)
    base = 0
    for f, deg in enumerate(degree):
        n = int(rows[f, -1])
        sl = slice(base, base+n)
        # Bound the temporary scatter indices to one frame.
        start = ptr[f, :, :T].reshape(-1)*32
        dst = np.arange(n, dtype=np.int32) + np.repeat(start-rows[f, :-1], deg)
        tile, lane = dst//32, dst%32
        c_tile[tile, :, lane] = C[sl]
        grp[tile, lane] = rec[sl, 1]
        base += n
    return dict(C_TILE=c_tile, TILE_GRP=grp, TILE_PTR=ptr)


class V6StaticOperator:
    """Build one set of immutable geometry buffers per training split."""

    def __init__(self, dataset):
        import torch
        pool = dataset.merged_trn_pool
        T = dataset.t_act
        if pool is None or pool.v5_pool is None or pool.batch_size != 1 or not 1 <= T <= 3:
            raise ValueError("requires merged V5CompactPool, bs=1, 1..3 active types")
        self.dataset = dataset
        F, N = pool.total_frames, pool.n_pad
        if not 1 <= N <= MAX_N:
            raise ValueError(f"B3 requires 1..{MAX_N} padded atoms, got {N}")
        if F < 1 or F * N * T * 9 > np.iinfo(np.int32).max:
            raise ValueError("invalid frame count for 32-bit geometry indexing")
        vp = pool.v5_pool
        fm = vp.frame_meta.cpu().numpy()
        rg = vp.grp_r.cpu().numpy()
        counts = pool.row_ptr[:, -1].cpu().numpy()
        total = int(counts.sum())
        if total > np.iinfo(np.int32).max or len(rg) + F > np.iinfo(np.int32).max:
            raise OverflowError("merged edge or radius offset exceeds int32")
        meta = np.zeros((F, 4), np.int32)
        rows = np.zeros((F, N*T + 1), np.int32)
        rec = np.empty((total, 4), np.int32)
        grp_edge = np.empty_like(rec)
        C = np.empty((total, 9), np.float32)
        kp = np.empty((total, 60), np.float32)
        div = np.zeros((F, N, 2), np.float32)
        cs = np.zeros((F, N, T, 9), np.float32)
        grp_r = np.empty_like(rg)
        ptr = np.empty(len(rg) + F, np.int32)
        base = go = 0
        self.max_records = 1
        for sid, sys in enumerate(dataset.train_systems):
            ty = sys.atype_act.cpu().numpy()
            vec, src, dst = (a.cpu().numpy() for a in (sys.vec, sys.src, sys.dst))
            for local in range(sys.nf):
                f = pool.sys_frame_offsets[sid] + local
                ne, ng = int(counts[f]), int(fm[f, 3])
                if go != fm[f, 2]:
                    raise ValueError("merged radius offset mismatch")
                frame = static_frame(vec[local, :ne], dst[local, :ne], src[local, :ne],
                                     ty, T, pool_r=rg[go:go+ng])
                nr = len(frame.rec)
                rows[f].fill(nr)
                rows[f, :len(frame.rows)] = frame.rows
                meta[f] = sys.nat, base, go, ng
                sl = slice(base, base + nr)
                rec[sl], C[sl] = frame.rec, frame.C
                grp_edge[sl] = pack_group_edges(frame, ty, T, base)
                kp[sl, :27] = frame.K.reshape(nr, 27)
                kp[sl, 27:54] = frame.P.reshape(nr, 27)
                kp[sl, 54:] = frame.KD.reshape(nr, 6)
                div[f, :sys.nat], cs[f, :sys.nat] = frame.div, frame.cs
                grp_r[go:go+ng] = frame.grp_r
                ptr[go+f:go+f+ng+1] = frame.grp_ptr
                self.max_records = max(self.max_records, nr)
                base += nr
                go += ng
        if go != len(rg):
            raise ValueError("incomplete merged radius table")
        self.max_tiles = max(1, (int(meta[:, 3].max()) + 7) // 8)
        tiles = pack_warp_tiles(rows, rec[:base], C[:base], T)
        arrays = dict(META=meta, ROWS=rows, REC=rec[:base], C=C[:base], KP=kp[:base],
                      DIV=div, CS=cs, GRP_R=grp_r, GRP_PTR=ptr, GRP_EDGE=grp_edge[:base], **tiles)
        self.buffers = {key: torch.from_numpy(a).to(dataset.device).contiguous()
                        for key, a in arrays.items()}
        self.buffers.update(TYPE=pool.atype_act, LABEL_E=pool.energy, LABEL_F=pool.force)


def pack_fit_weights(views):
    """Both K4 orientations, with two zero rows on W0."""
    import torch
    ws = [views[f"fit_w{i}"] for i in range(3)]
    ws[0] = torch.cat((ws[0], ws[0].new_zeros((2, 96))))
    packed = []
    for a in ws + [w.T for w in ws]:
        packed.append(a.reshape(-1, 4, a.shape[1]).transpose(1, 2).reshape(-1))
    return torch.cat(packed).contiguous()


def _descriptor(buffers, dev):
    import torch
    ptrs = np.zeros(2 * len(SLOTS), dtype=np.uint64)
    ptrs[0::2] = [buffers[key].data_ptr() for key in SLOTS]
    return torch.as_tensor(ptrs.view(np.int64), dtype=torch.int64, device=dev).contiguous()


def _frame_schedule(pool, trn_sys_ids, trn_frame_ids_list):
    ids = np.asarray(trn_sys_ids)
    local = np.asarray(trn_frame_ids_list)
    steps = len(ids)
    offsets = np.asarray(pool.sys_frame_offsets, dtype=np.int64)
    if (not steps or ids.shape != (steps,) or local.shape != (steps, 1)
            or ids.dtype.kind not in "iu" or local.dtype.kind not in "iu"
            or ids.min() < 0 or ids.max() >= len(offsets)):
        raise ValueError("invalid batch-one system schedule")
    counts = np.diff(np.append(offsets, pool.total_frames))
    if local.min() < 0 or np.any(local[:, 0] >= counts[ids]):
        raise ValueError("local frame index out of range")
    frames = np.empty(steps + 1, np.int32)
    frames[:-1] = offsets[ids] + local[:, 0]
    frames[-1] = frames[-2]
    return frames


def _parameter_offsets(optimizer):
    """B4/B5 use contiguous parameter families, including the three alignment matrices."""
    import torch
    rows, width = optimizer.views["type_emb"].shape
    sizes = [rows*8, 16, 768, 192, 1536, 768, 16, 16, 8, 6720, 96, 9216, 96, 9216, 96, 96, 1]
    p = optimizer.flat_p
    if (width != 8 or not 1 <= rows <= MAX_TYPES or list(optimizer.names) != PARAMS
            or len(optimizer.offsets) != len(PARAMS)
            or any(x.dtype != torch.float32 or not x.is_contiguous() or x.shape != (sum(sizes),)
                   or x.device != p.device for x in (p, optimizer.flat_m, optimizer.flat_v))):
        raise ValueError("invalid flat Adam buffers or parameter order")
    offsets = []
    start = 0
    for name, size, span in zip(PARAMS, sizes, optimizer.offsets):
        view = optimizer.views[name]
        if (tuple(span) != (start, start+size) or view.numel() != size or view.dtype != p.dtype
                or not view.is_contiguous() or view.data_ptr() != p.data_ptr() + start*p.element_size()):
            raise ValueError(f"{name} does not alias the expected flat_p range")
        offsets.append(start)
        start += size
    return offsets


class V6TrainAdapter:
    """Hold stable device addresses across graph replays and optimizer exports."""

    def __init__(self, dataset, state, optimizer, trn_sys_ids, trn_frame_ids_list,
                 pref_e_sched, pref_f_sched, use_musa_graph, multi_step_k):
        import torch
        self.dataset, self.state, self.optimizer = dataset, state, optimizer
        dev = self.device = dataset.device
        if not is_v6_eligible(dataset, optimizer, enable_ema=False):
            raise ValueError("unsupported v6 geometry or optimizer")
        if tuple(state.unique_type_ids) != tuple(dataset.unique_type_ids):
            raise ValueError("model and dataset type maps disagree")
        pool = dataset.merged_trn_pool
        N, T = self.N, self.T = int(pool.n_pad), int(dataset.t_act)
        self.fit_s = 8 if N <= 12 else 4
        self.n_global_types = int(optimizer.views["type_emb"].shape[0])
        offsets = _parameter_offsets(optimizer)
        steps = len(trn_sys_ids)
        if (steps != optimizer.max_step or not 1 <= steps <= np.iinfo(np.int32).max // 4
                or len(pref_e_sched) != steps or len(pref_f_sched) != steps):
            raise ValueError("optimizer, frame and loss schedules must cover the same steps")
        frames = _frame_schedule(pool, trn_sys_ids, trn_frame_ids_list)
        self._load_driver()
        self.op = op = V6StaticOperator(dataset)
        f32, f64, i32 = torch.float32, torch.float64, torch.int32

        def empty(*shape, dt=f32):
            return torch.empty(shape, dtype=dt, device=dev)

        def tensor(x, dt=i32):
            return torch.as_tensor(x, dtype=dt, device=dev).contiguous()

        # Reuse the exact FP64-computed, FP32-rounded Adam schedule, including its sentinel.
        sched = empty(steps+1, 4)
        sched[:, 0].copy_(optimizer.step_size_sched_gpu)
        sched[:, 1].copy_(optimizer.inv_sqrt_bc2_sched_gpu)
        sched[:-1, 2].copy_(tensor(pref_e_sched, f32))
        sched[:-1, 3].copy_(tensor(pref_f_sched, f32))
        sched[-1, 2:].copy_(sched[-2, 2:])

        plane = op.max_tiles * 8
        b = self.buffers = dict(op.buffers)
        b.update(OFF=tensor(offsets + [steps-1]), TYPE_IDS=tensor(dataset.unique_type_ids),
                 MEAN=state.mean, INVS=state.inv_std, BIAS=empty(T, dt=f64),
                 STEP=empty(1, dt=i32), NF=empty(1, dt=i32), BANK=empty(2, dt=i32),
                 SNAP=empty(5, dt=i32), STATUS=empty(NSTATUS, dt=i32),
                 FRAMES=tensor(frames), SCHED=sched, GRAD=torch.empty_like(optimizer.flat_p),
                 JET16=empty(4, plane, 4), RAD_TAPE=empty(plane, 128), PF=empty(T*T, 176),
                 Z=empty(N, T, 40), MOM=empty(N, 40), G_RED=empty(N, 48), G_DESC=empty(N, 70),
                 FIT=empty(20, N, 96), ATOM_E=empty(N, dt=f64), REC_F=empty(op.max_records, 3),
                 ENERGY=empty(1, dt=f64), FORCE=empty(N, 3, dt=f64), GE=empty(1),
                 Q=empty(N, 3), TG=empty(N, 40), PRO=empty(N, 48), PPF=empty(N, T, 16),
                 PRAD=empty(op.max_tiles, 992), PF_STAGE=empty(T*T, 112),
                 TE_CENTER=empty(3, 8, dt=f64), PF_BETA=empty(T*T, 8, dt=f64))
        for bank in ("0", "1"):
            for key in ("P", "M", "V"):
                b[key + bank] = torch.empty_like(optimizer.flat_p)
            b["PACK" + bank] = empty(50688)

        integers = set("OFF TYPE_IDS STEP NF BANK SNAP STATUS FRAMES META TYPE ROWS REC "
                       "GRP_PTR GRP_EDGE TILE_GRP TILE_PTR".split())
        doubles = set("BIAS LABEL_E LABEL_F ATOM_E ENERGY FORCE TE_CENTER PF_BETA".split())
        if set(b) != set(SLOTS) or state.out_bias_act.dtype != f64:
            raise ValueError("invalid v6 descriptor or bias")
        for key, buf in b.items():
            expected = i32 if key in integers else f64 if key in doubles else f32
            if (buf.dtype != expected or not buf.is_contiguous() or buf.data_ptr() % 16
                    or buf.device != optimizer.flat_p.device):
                raise ValueError(f"incorrect device, dtype or alignment for {key}")
        self.desc = _descriptor(b, dev)
        self.graph_1step = self.graph_multi = None
        self.multi_step_k = min(steps, max(1, int(multi_step_k))) if use_musa_graph else 1
        self.sync_from_optimizer()
        if use_musa_graph:
            self._capture_graphs()

    def _load_driver(self):
        root = _artifact_dir()
        lib = self.lib = ct.CDLL(str(root / LAUNCHER))
        lib.dpa4c_v6_error.restype = ct.c_char_p
        lib.dpa4c_v6_init.argtypes = [ct.c_char_p, ct.c_int]
        lib.dpa4c_v6_launch.argtypes = [ct.c_void_p] + [ct.c_int]*10 + [ct.c_void_p]
        self._check(lib.dpa4c_v6_init(os.fsencode(root / MUBIN), ABI))

    def _check(self, rc):
        if rc:
            raise RuntimeError(self.lib.dpa4c_v6_error().decode("utf-8", errors="replace"))

    def launch(self, repeats=1, *, flags=0):
        import torch
        stream = torch.musa.current_stream(self.device).musa_stream
        self._check(self.lib.dpa4c_v6_launch(
            self.desc.data_ptr(), self.N, self.T, self.op.max_tiles, 0, flags,
            self.n_global_types, 0, 6, repeats, self.fit_s, stream))

    def _capture_graphs(self):
        import torch
        musa = torch.musa
        stream = musa.Stream(device=self.device)
        b = self.buffers
        pristine = {k: b[k].clone() for k in STATE_KEYS}
        stream.wait_stream(musa.current_stream(self.device))

        def restore():
            musa.synchronize(self.device)
            for key, value in pristine.items():
                b[key].copy_(value)
            musa.synchronize(self.device)

        def capture(repeats):
            graph = musa.MUSAGraph()
            with musa.graph(graph, stream=stream):
                self.launch(repeats)
            return graph

        try:
            with musa.stream(stream):
                self.launch(1)
            restore()
            self.graph_1step = capture(1)
            if self.multi_step_k > 1:
                restore()
                self.graph_multi = capture(self.multi_step_k)
        finally:
            restore()

    def can_multi_step(self, done, limit) -> bool:
        return (self.multi_step_k > 1 and self.graph_multi is not None
                and (limit - done) >= self.multi_step_k)

    def step_multi(self) -> int:
        self.graph_multi.replay()
        self._dirty = True
        return self.multi_step_k

    def step(self, step_idx) -> None:
        # B0 reads the device step, including inside a multi-step replay.
        if self.graph_1step is None:
            self.launch(1)
        else:
            self.graph_1step.replay()
        self._dirty = True

    def _status(self):
        """Resolve a pending destination exactly as B0 does, with one host transfer."""
        import torch
        b = self.buffers
        status = torch.cat((b["BANK"], b["STEP"], b["NF"], b["STATUS"][FINAL_STATUS:]))
        bank, pending, step, nf, final = status.cpu().tolist()
        bad = int(nf != 0 or (pending != 0 and final != 0))
        return bank ^ int(pending != 0 and not bad), step, bad

    def canonicalize_to_optimizer(self) -> bool:
        if not self._dirty:
            return False
        b, opt = self.buffers, self.optimizer
        bank, raw_step, bad = self._status()
        opt.flat_p.copy_(b[f"P{bank}"])
        opt.flat_m.copy_(b[f"M{bank}"])
        opt.flat_v.copy_(b[f"V{bank}"])
        opt.step_idx_gpu.fill_(raw_step)
        opt.nonfinite_flag_gpu.fill_(bad)
        if not bad:
            b["BANK"][:1].fill_(bank)
            b["BANK"][1:].zero_()
        self._dirty = False
        return True

    def sync_from_optimizer(self) -> None:
        """Refresh both banks after external changes, keeping graph pointers stable."""
        b, opt = self.buffers, self.optimizer
        packed = pack_fit_weights(opt.views)
        for bank in ("0", "1"):
            b["P" + bank].copy_(opt.flat_p)
            b["M" + bank].copy_(opt.flat_m)
            b["V" + bank].copy_(opt.flat_v)
            b["PACK" + bank].copy_(packed)
        b["BIAS"].copy_(self.state.out_bias_act)
        b["BANK"].zero_()
        b["STEP"].copy_(opt.step_idx_gpu)
        b["NF"].copy_(opt.nonfinite_flag_gpu)
        b["STATUS"].zero_()
        self._dirty = False

    def _gradient_cases(self, pref_e, pref_f, atol, rtol):
        import torch
        from .dpa4c_fast_torch import compute_ener_loss, forward_ef_autograd

        systems = self.dataset.train_systems
        order = sorted(range(len(systems)), key=lambda sid: systems[sid].nat)
        if os.environ.get("DPA_TRAIN_GRAD_VERIFY_ALL_SYS", "").strip().lower() not in ("1", "true", "yes", "on"):
            order = list(dict.fromkeys((order[0], order[len(order)//2], order[-1])))

        def compare(actual, reference):
            x = actual.detach().cpu().numpy().astype(np.float64)
            y = reference.detach().cpu().numpy().astype(np.float64)
            finite = bool(np.isfinite(x).all() and np.isfinite(y).all())
            error = float(np.max(np.abs(x-y))) if finite else float("inf")
            # Same per-tensor infinity norm as the native parity reference.
            relative = error / max(1.0, float(np.max(np.abs(y)))) if finite else error
            return dict(max_abs=error, max_rel=relative, finite=finite,
                        ok=finite and (error <= atol or relative <= rtol))

        b, opt = self.buffers, self.optimizer
        b["SCHED"][0, 2] = pref_e
        b["SCHED"][0, 3] = pref_f
        local = torch.zeros(1, dtype=torch.long, device=self.device)
        cases = []
        for sid in order:
            system = systems[sid]
            b["FRAMES"][0] = int(self.dataset.merged_trn_pool.sys_frame_offsets[sid])
            b["GRAD"].fill_(float("nan"))
            self.launch(1, flags=GRAD_ONLY | SAVE_GRAD)
            with torch.enable_grad():
                params = {k: opt.views[k].detach().clone().requires_grad_(True) for k in PARAMS}
                energy, force = forward_ef_autograd(system, local, params, self.state, create_graph=True)
                loss, _, _ = compute_ener_loss(energy, force, system.energy[local], system.force64[local],
                                               system.nat, pref_e, pref_f)
                loss.backward()
            errors = {"energy": compare(b["ENERGY"], energy),
                      "force": compare(b["FORCE"][:system.nat], force[0])}
            grad = b["GRAD"].cpu()
            for name, (lo, hi) in zip(PARAMS, opt.offsets):
                ref = params[name].grad
                errors[name] = compare(grad[lo:hi].reshape(ref.shape), ref)
            cases.append(dict(system=sid, frame=0, nat=system.nat, tensors=errors,
                              passed=all(x["ok"] for x in errors.values())))
        return cases

    def _active_state(self):
        bank, step, bad = self._status()
        arrays = {key: self.buffers[f"{key}{bank}"].cpu().numpy().copy()
                  for key in ("P", "M", "V", "PACK")}
        return bank, step, bad, arrays

    @staticmethod
    def _same_bits(actual, expected):
        return all(np.array_equal(actual[k].view(np.uint32), v.view(np.uint32))
                   for k, v in expected.items())

    def _replay_check(self, count, reset):
        reset()
        for _ in range(count):
            self.launch(1)
        ref_bank, ref_step, ref_bad, expected = self._active_state()
        reset()
        if count == 1:
            self.step(0)
        else:
            self.step_multi()
        bank, step, bad, actual = self._active_state()
        same = self._same_bits(actual, expected)
        finite = all(np.isfinite(x).all() for x in actual.values())
        ok = (bank == ref_bank == count % 2 and step == ref_step == count
              and bad == ref_bad == 0 and finite and same)
        return dict(tested=True, passed=bool(ok), steps=step, nonfinite=bad, bit_exact=same,
                    used_graph=(self.graph_1step if count == 1 else self.graph_multi) is not None)

    def _nonfinite_check(self, reset):
        reset()
        self.step(0)
        bank, step, bad, accepted = self._active_state()
        ok = step == 1 and bad == 0
        b, opt = self.buffers, self.optimizer
        # Reject a candidate following a real update. The next finite schedule
        # must still leave both the accepted bank and the exported Adam state frozen.
        original = b["SCHED"][:, 0].clone()
        b["SCHED"][:, 0].fill_(float("nan"))
        for idx in (1, 2):
            self.step(idx)
            self.canonicalize_to_optimizer()
            active, raw, flag, current = self._active_state()
            exported = dict(P=opt.flat_p, M=opt.flat_m, V=opt.flat_v)
            ok &= (active == bank and raw == idx+1 and flag == 1
                   and b["NF"].item() == b["STATUS"][FINAL_STATUS].item() == 1
                   and opt.nonfinite_flag_gpu.item() == 1 and opt.step_idx_gpu.item() == raw
                   and self._same_bits(current, accepted)
                   and self._same_bits(accepted, {k: x.cpu().numpy() for k, x in exported.items()}))
            b["SCHED"][:, 0].copy_(original)
        return dict(tested=True, passed=bool(ok), sticky_flag=flag, sticky_step_after=raw)

    def verify_against_autograd(self, pref_e=0.02, pref_f=1000.0, atol=1e-4, rtol=1e-3):
        """Probe gradients, graph equivalence and sticky rejection without consuming a step."""
        b, opt = self.buffers, self.optimizer
        dirty = self._dirty
        saved = {k: b[k].clone() for k in STATE_KEYS + ("BIAS", "FRAMES", "SCHED")}
        saved_opt = {k: getattr(opt, k).clone() for k in
                     ("flat_p", "flat_m", "flat_v", "step_idx_gpu", "nonfinite_flag_gpu")}
        try:
            self.canonicalize_to_optimizer()
            self.sync_from_optimizer()
            initial = {k: b[k].clone() for k in BANK_KEYS}

            def reset():
                for k, x in initial.items():
                    b[k].copy_(x)
                for k in ("STEP", "NF", "BANK", "STATUS"):
                    b[k].zero_()
                for k in ("FRAMES", "SCHED"):
                    b[k].copy_(saved[k])
                self._dirty = False

            reset()
            cases = self._gradient_cases(pref_e, pref_f, atol, rtol)
            one = self._replay_check(1, reset)
            multi = (self._replay_check(self.multi_step_k, reset) if self.graph_multi is not None
                     else dict(tested=False, passed=self.multi_step_k == 1))
            guard = self._nonfinite_check(reset)
            errors = [x for case in cases for x in case["tensors"].values()]
            return dict(passed=all(x["passed"] for x in (*cases, one, multi, guard)),
                        backend="native_v6", abi_version=ABI, multi_step_k=self.multi_step_k,
                        graph_captured=self.graph_1step is not None, cases=cases,
                        max_abs=max(x["max_abs"] for x in errors), max_rel=max(x["max_rel"] for x in errors),
                        graph_step0_check=one, multi_step_check=multi, nonfinite_guard_check=guard)
        finally:
            for k, x in saved.items():
                b[k].copy_(x)
            for k, x in saved_opt.items():
                getattr(opt, k).copy_(x)
            self._dirty = dirty

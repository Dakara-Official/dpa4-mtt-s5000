"""Batch-one DPA4C with device-resident Adam and v11.6 five/six-launch routes."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
from pathlib import Path

import numpy as np


if __package__:
    from . import v6_train as v6
else:  # Allow NumPy-only checks without importing the full training package.
    import v6_train as v6


MUSA_SRC = v6.MUSA_SRC
LAUNCHER = "libdpa4c_train_v7.so"
MUBIN = "dpa4c_train_v7.mubin"
MANIFEST = "build_manifest_v7.json"
ABI = 2897
CANON_PARAMS = 29809
CONTROL_ABI = 2836
A08_RAD_TILES = 46
A08_PAD = 12
A08_RAD_COMPANIONS = 16
A08_MAX_PAIRS = 132
A08_FACTORS = 168
W24_RAD_CAP = 323
MAX_N = 160
MAX_TYPES = 128
FINAL_STATUS = 116
NSTATUS = FINAL_STATUS + 1
TU_COUNTS = [17, 17, 18, 10, 14, 9, 10, 7, 4, 4, 9, 2, 1, 1, 4, 1, 1, 1, 1, 1, 1, 1, 1, 1]
FLAT_CTAS = 56*8-4
TREG_CEILINGS = (64, 80, 48, 80, 64, 48)


# Keep the runtime audit independent of the source tree in binary deployments.
def kernel_symbol(entry):
    return ("dpa4c_train_v7_" if "_a08_" in entry else "dpa4c_v7_")+entry


def resource_limits(entry):
    if entry == "b0_g06_ag5_prod":
        return 80, 8192
    if entry == "b3_g06_ag5_prod":
        return 80, 22528
    if entry == "b4_g06_ag5_prod":
        return 72, 6200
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


POINTERS = dict(b0_t1=13, b0_t2=13, b0_t3=13)
for _stage, _base, _ptrs in (("b1", "s8", 21), ("b3", "cap96_s8", 13)):
    for _suffix in ("s4", _base, "plan32_s8", "plan64_s8", "plan96_s8"):
        for _split in ("", "_t2"):
            POINTERS[f"{_stage}_{_suffix}{_split}"] = _ptrs
    if _stage == "b1":
        for _s in ("axis3", "w128", "axis3_plan32", "plan64", "plan96"):
            POINTERS["b2_"+_s] = 10
        POINTERS.update(b1_a08_eff_jac=23, b2_a08_eff_jac=9)
POINTERS.update(b3_raw96_s8=13, b3_raw96_s8_t2=13, b3_a08_jac_64t=19)
POINTERS.update(b4_s8_1w_rad_split=16, b4_s8_1w=17, b4_s4=17, b4_s8=17)
for _base in ("b5_1w", "b5", "b5_wide61_64s"):
    for _t in range(1, 4):
        POINTERS[f"{_base}_t{_t}"] = 13
POINTERS.update(b1_oct8_raw_single=21, b1_oct8_raw_single_t2=21,
                b2_single64=10, b2_single96=10, b4_twin_t2=15, b4_twin_t3=15)
# The frozen control predates split B4 and all route-specific specializations.
CONTROL_LAYOUT = {kernel_symbol(k): [8]*n+[4]*6 for k, n in POINTERS.items() if k != "b4_s8_1w_rad_split"}
CONTROL_LAYOUT[kernel_symbol("b3_a08_jac_64t")] = [8]*14+[4]*6
# Preserve the launcher's base IDs and append the specialized variants in TU3.
_SPECIALIZED = ("b1_plan32_s8_t2", "b1_oct8_raw_single", "b2_axis3_plan32", "b3_plan32_s8_t2",
                "b3_raw96_s8", "b3_a08_jac_64t", "b5_1w_t2", "b5_wide61_64s_t2")
POINTERS = {k+"_base" if k in _SPECIALIZED else k: n for k, n in POINTERS.items()}
POINTERS.update(b0_t2_clear=14, b1_a08_ord_jz=23)
POINTERS.update((k, POINTERS[k+"_base"]) for k in _SPECIALIZED)
TU4_POINTERS = dict(
    b0_t3_djet_prod=15,
    b1_oct8_raw_single_djet_prod=21,
    b3_raw96_s8_djet_eppf_prod=13,
    b4_w24_adapt_8_16=15,
    b4_w24_adapt_8_16_prod=15,
    b5_w25_coal_t3=13,
    b0_t2_flat_djet_prod=13,
    b1_plan32_s8_t2_djet_prod=21,
    b3_plan32_s8_t2_djet_prod=13,
    b4_twin_t2_prod=15,
    b5_w25_warp_t2=13,
)
TU5_POINTERS = dict(
    b0_a08_w27_fact_prod=14,
    b1_a08_w27_nofact_prod=21,
    b3_a08_w27_combo_prod=21,
    b3_a08_w26_pre_v4_diag=21,
    b4_a08_w26_v4_prod=14,
    b4_a08_w26_v4_diag=14,
    b0_a08_w28_nat_prod=14,
    b1_a08_w28_nat_prod=22,
    b1_a08_rp_v16_prod=22,
)
POINTERS.update(TU4_POINTERS)
POINTERS.update(TU5_POINTERS)
# Append TU4 additions after the original 81 entries to preserve every control ID.
NOFENCE_KERNELS = dict(A01="b3_raw96_s8_djet_eppf_nofence_prod", G06="b3_plan32_s8_t2_djet_nofence_prod")
_V116_POINTERS = dict.fromkeys(NOFENCE_KERNELS.values(), 13)
_V116_POINTERS["canonicalize"] = 11
TU4_POINTERS.update(_V116_POINTERS)
POINTERS.update(_V116_POINTERS)
TU6_POINTERS = dict(
    b0_a01_1bar_prod=15,
    b1_a01_s6h_prod=21,
    b0_g06_rw0pack_prod=13,
    b5_g06_rw0pack_t2=13,
    b5_g06_rw0pack_diag_t2=13,
    b0_a08_1bar_pack_prod=14,
    b3_a08_4l_q2_prod=22,
    b4_a08_w26_pack_prod=14,
    b4_a08_w26_pack_diag=14,
    b4_a08_w6_xor16_prod=14,
)
TU7_POINTERS = dict(
    b0_g06_w6_p_prod=13,
    b1_a01_pkt_round4_prod=22,
    b1_g06_o_prod=21,
    b3_a01_r64_pkt_prod=14,
    b3_g06_r64_pre_prod=13,
    b4_a01_fitpre_prod=15,
    b4_g06_o_prod=15,
)
TU8_POINTERS = dict(
    b0_a08_ilp_v2_60_prod=14,
    b3_a08_ilp_v2_80_prod=22,
    b4_a08_ai_fast_ilp_v2_96_prod=14,
    b3_a08_rpcache_0bar_ilp_v2_80_prod=22,
)
TU9_POINTERS = dict(
    b1_a01_ilp_prod=22,
    b2_a01_ilp_prod=10,
    b2_g06_ilp_prod=10,
    b4_g06_ilp_prod=15,
)
TU10_POINTERS = dict(
    b0_g06_ilp_v2_prod=13,
    b1_g06_ilp_v2_prod=21,
    b3_g06_ilp_v2_prod=13,
    b5_g06_coal61_ilp_v2_prod=13,
    b3_a01_ilp_v2_prod=14,
    b4_a01_ilp_v2_prod=15,
    b5_a01_u4_ilp_v2_prod=13,
    b23_g06_ilp_v2_prod=18,
    b1_g06_rp_ilp_v2_prod=21,
)
TU11_POINTERS = dict(
    b0_a08_ag4_prod=14,
    b4_a08_ag4_prod=14,
)
TU12_POINTERS = dict(
    b1_a08_ag4_prod=22,
)
TU13_POINTERS = dict(
    b3_a08_ag4_prod=22,
)
# MUSA compiles the outer stages together and gives each FIT pass
# its own instruction schedule. All six entries share the same graph ABI.
_LEAD_DEFAULT = [
    "-O3", "-march=mtgpu", "-mcpu=mp_31", "-fp-contract=fast", "-disable-machine-licm",
    "-mtgpu-load-store-opt=false", "-mtgpu-if-convert", "-misched=mtgpu-max-ilp",
]
_LEAD_FLAGS = {
    "14": [
        "-O3", "-march=mtgpu", "-mcpu=mp_31", "-fp-contract=fast", "-disable-machine-licm",
        "-mtgpu-load-store-opt=false", "-mtgpu-load-store-vectorizer=false",
        "-mtgpu-combine-fadd-with-burst=false", "-mtgpu-combine-instr-with-burst=false",
        "-mtgpu-if-convert", "-misched=mtgpu-max-ilp",
    ],
    "15": _LEAD_DEFAULT,
    "16": [
        "-O3", "-march=mtgpu", "-mcpu=mp_31", "-fp-contract=fast", "-disable-machine-licm",
        "-mtgpu-load-store-opt=false",
        "-mtgpu-combine-fadd-with-burst=false", "-mtgpu-combine-instr-with-burst=false",
        "-mtgpu-if-convert", "-misched=mtgpu-max-ilp",
    ],
}

A01_LEAD_POINTERS = dict(
    b0_a01_lead_prod=14,
    b1_a01_lead_prod=16,
    b2_a01_lead_prod=9,
    b3_a01_lead_prod=16,
    b4_a01_lead_prod=15,
    b5_a01_lead_prod=13,
)
V18_POINTERS = dict(
    b0_g06_ag5_prod=21,
    b3_g06_ag5_prod=22,
    b4_g06_ag5_prod=14,
    b5_g06_ag5_prod=13,
    b0_a08_al3_prod=23,
    b3_a08_al3_prod=22,
    b4_a08_al3_prod=14,
)
POINTERS.update(TU6_POINTERS)
POINTERS.update(TU7_POINTERS)
POINTERS.update(TU8_POINTERS)
POINTERS.update(TU9_POINTERS)
POINTERS.update(TU10_POINTERS)
POINTERS.update(TU11_POINTERS)
POINTERS.update(TU12_POINTERS)
POINTERS.update(TU13_POINTERS)
POINTERS.update(A01_LEAD_POINTERS)
POINTERS.update(V18_POINTERS)
RESOURCE_LIMITS = {k: resource_limits(k) for k in POINTERS}
ARG_LAYOUT = {kernel_symbol(k): [8]*n + ([] if k == "canonicalize" else [4]*6)
              for k, n in POINTERS.items()}
KERNELS = tuple(ARG_LAYOUT)
SLOTS = """
P0 P1 BANK SNAP STEP RECORDS STATUS BAD COMMITTED_STEPS GRAD TYPE_IDS MEAN INVS
BIAS TYPE LABEL_F ROWS REC C_TILE KP DIV CS GRP_R JET16 PF Z ATOM_E ENERGY FORCE PRAD RAD_TAPE
C TILE_GRP TILE_PTR REC_F GRP_EDGE PF_STAGE TE_CENTER RANGE GE PLAN
U_ROWS U_EDGE_VEC U_GRP_ENV DIRECTION ENVIRONMENT METADATA U_REV
PAIR_ROWS PAIR CS_JAC DIV_JAC J_Z EFF_STATIC EFF_PLAN EFF_JAC
HALF_JOBS RAD_PLAN PRAD_BASE EP_PLAN RAD_FACT PUBLICATION EP_TYPE
JET_NAT NAT_PUB NAT_ROWS NAT_PAIR
FLAT_P FLAT_M FLAT_V STEP_IDX NONFINITE ENV_EDGE AS4_INCIDENCE
AS5_MAIL AS5_INCIDENCE AS5_CENTERS AL3_LINK
""".split()
CERTIFIED, SELF_IMAGE = 256, 512
PARAMS = v6.PARAMS
GRAD_ONLY, CACHE_ONLY, SAVE_GRAD, RAD_ONLY, FIT_ONLY, PAIR_ONLY = 1, 2, 4, 8, 16, 32
STOP_MOM, STOP_RO, STOP_FIT, STOP_REV = 64, 128, 256, 512
PACK_STRIDE = 55296
BANK_STRIDE = 29952
RW0_PACK = 3*BANK_STRIDE + PACK_STRIDE
BANK_FLOATS = RW0_PACK + 16*48
ATOM_PLANES = dict(Z=120, MOM=40, G_RED=48, G_DESC=70, FIT=1920, Q=3, TG=40, PRO=48, PPF=48)
# SNAP is per-launch scratch. The confirmed bank and count must survive replays.
STATE_KEYS = v6.BANK_KEYS + ("BANK", "STEP", "BAD", "COMMITTED_STEPS", "STATUS")
PROFILES = {f"B{stage}": (stage+1, 0) for stage in range(6)}
PROFILES.update(full=(6, 0), B4_fit=(5, FIT_ONLY), B4_pair=(5, PAIR_ONLY), B4_rad=(5, RAD_ONLY))
for _stage in (1, 3):
    for _name, _stop in zip(("mom", "ro", "fit", "rev"), (STOP_MOM, STOP_RO, STOP_FIT, STOP_REV)):
        PROFILES[f"B{_stage}_{_name}"] = (_stage+1, _stop)


def _artifact_dir():
    root = os.environ.get("DPA_TRAIN_V7_MUBIN_DIR", "").strip()
    return Path(root).resolve() if root else v6._artifact_dir()


def as4_incidence_layout(plan, rows, pairs):
    """Pack each atom's FP32 contraction and FP64 reverse incidence into 128 B.
    Returns None (triggering graceful fallback to general v7) if any structural
    precondition fails on unseen Test-B geometries."""
    if (plan.ndim != 3 or rows.ndim != 3 or pairs.ndim != 2 or pairs.shape[1] != 4
            or any(a.dtype != np.int32 for a in (plan, rows, pairs))):
        return None
    frames, pad, width = plan.shape
    if (width != 24 or not (0 < pad <= A08_PAD) or rows.shape != (frames, 13, 4)
            or not (0 < frames * pad <= np.iinfo(np.int32).max // 32)):
        return None
    addr = plan & 65535
    good = plan >= 0
    base, size = rows[:, 0, :2].astype(np.int64).T
    if not ((base >= 0) & (size >= 0) & (size <= A08_MAX_PAIRS) & (base + size <= len(pairs))).all():
        return None
    if not ((~good) | ((addr % 126 == 0) & (addr < 126 * size[:, None, None])
            & ((plan >> 16) % 48 == 0) & ((plan >> 16) < pad * 48))).all():
        return None
    row = rows[:, 1:pad+1]
    head = row[:, :, 0]
    if not ((head == base[:, None]).all() and ((row[:, :, 3] - row[:, :, 1]) <= 11).all()):
        return None
    out = np.zeros((frames, pad, 32), np.int32)
    out[:, :, :24] = np.where(good, (plan & 0x7fff0000) + (addr // 126) * 144, -1)
    for t in range(2):
        lo = row[:, :, 1+t]
        hi = row[:, :, 2+t]
        if not ((lo >= 0) & (hi >= lo) & (hi <= size[:, None])).all():
            return None
        for part in range(4):
            first = lo + part
            count = np.maximum(0, (hi - first + 3) // 4)
            word = np.where(count > 0, first, 0) | (count << 8)
            for stripe in range(3):
                valid = count > stripe
                indices = (head + first + 4*stripe)[valid]
                j = pairs[indices, 0]
                if not ((j >= 0) & (j < pad)).all():
                    return None
                word[valid] |= j << (12 + stripe*4)
            out[:, :, 24+4*t+part] = word
    return np.ascontiguousarray(out)


def as5_g06_tables(plan, meta, pub_meta, publication, types, cs, div, edge_plane):
    """Build v18 G06 compact incidence (F,N,72) and center records (F,N,96).
    Returns None (triggering graceful fallback to v17 G06) on any structural mismatch."""
    try:
        if (plan.ndim != 3 or plan.dtype != np.int32 or plan.shape[2] != 72
                or not (0 < plan.shape[1] <= MAX_N) or plan.shape[0] <= 0):
            return None
        frames, count, _ = plan.shape
        if (frames * count * 33 * 4 > np.iinfo(np.int32).max
                or frames * count * 96 >= 2**31
                or meta.shape != (frames, 4) or meta.dtype != np.int32
                or pub_meta is None or tuple(np.asarray(pub_meta).shape) != (frames, 2)
                or publication.ndim != 2 or publication.shape[1] != 2
                or publication.dtype not in (np.int32, np.uint32)
                or not (0 < publication.shape[0] < 2**30)
                or types.shape != (frames, count) or types.dtype != np.int32
                or cs.dtype != np.float32 or div.dtype != np.float32
                or cs.size != frames * count * 18 or div.size != frames * count * 2):
            return None
        uplan = plan.view(np.uint32)
        start, mid, end = (uplan[:, :, k] for k in range(3))
        if not (np.all((start <= mid) & (mid <= end) & (end <= 65535))
                and not np.any(start[:, 0]) and np.array_equal(start[:, 1:], end[:, :-1])
                and np.all(end < edge_plane)):
            return None
        degree = end - start
        if not np.all(degree <= 32):
            return None
        lanes = np.arange(32, dtype=np.uint32)
        atoms = np.arange(count, dtype=np.int32)
        edges = uplan[:, :, 9::2]
        twins = edges >> 16
        live = twins != 65535
        valid = lanes < degree[..., None]
        neighbor = uplan[:, :, 8::2] & 255
        if not (np.all(~valid | (neighbor < count))
                and np.array_equal(live, valid & (neighbor != atoms[None, :, None]))
                and np.all(~valid | ((edges & 65535) == start[..., None] + lanes))):
            return None
        for first in range(0, frames, 64):
            sl = slice(first, first + 64)
            fi, ii, ki = np.nonzero(live[sl])
            ji = neighbor[sl][fi, ii, ki]
            tw = twins[sl][fi, ii, ki]
            lo = start[sl][fi, ji]
            if not (np.all((lo <= tw) & (tw < end[sl][fi, ji]))
                    and np.array_equal(twins[sl][fi, ji, tw - lo], start[sl][fi, ii] + ki)
                    and np.array_equal(neighbor[sl][fi, ji, tw - lo], ii)):
                return None
        mask = np.sum(live.astype(np.uint32) << lanes, axis=2, dtype=np.uint32)
        indices = np.zeros((frames, count, 33), np.int32)
        indices[:, :, :32] = np.where(valid, neighbor, 0)
        np.put_along_axis(indices, degree[..., None].astype(np.int32), atoms[None, :, None], axis=2)
        fa = np.arange(frames)[:, None, None]
        rows = np.empty((frames, count, 33, 4), np.int32)
        rows[..., 0] = start[fa, indices]
        rows[..., 1] = mask[fa, indices].view(np.int32)
        rows[..., 2] = indices
        rows[..., 3] = 0
        if not (np.all((rows[..., 0] >= 0) & (rows[..., 0] <= 65535))
                and np.all((rows[..., 2] >= 0) & (rows[..., 2] < count))):
            return None
        incidence = np.zeros_like(plan, order="C")
        incidence[..., :4] = plan[..., :4]
        incidence[..., 4:70:2] = rows[..., 0] | (rows[..., 2] << 16)
        incidence[..., 5:70:2] = rows[..., 1]

        centers = np.zeros((frames, count, 96), dtype=np.int32)
        centers[:, :, :72] = plan
        centers[:, :, 3] = types
        centers[:, :, 72:90] = cs.reshape(frames, count, 18).view(np.int32)
        centers[:, :, 90:92] = div.reshape(frames, count, 2).view(np.int32)
        src = centers.copy(order="C").view(np.uint32)
        packed = centers.view(np.uint32)
        words = publication.view(np.uint32)
        planes = np.asarray(pub_meta)
        for f, (offset, total) in enumerate(planes):
            n, cnt = int(meta[f, 0]), int(meta[f, 3])
            offset, total = int(offset), int(total)
            if not (0 < n <= count and 0 <= cnt <= min(total, 8192)
                    and 0 <= offset <= len(words) - total):
                return None
            lo, mid_f, end_f = centers[f, :n, :3].T
            if not (lo[0] == 0 and end_f[-1] <= 65535 and np.array_equal(lo[1:], end_f[:-1])
                    and np.all((lo >= 0) & (lo <= mid_f) & (mid_f <= end_f))):
                return None
            deg_f = end_f - lo
            if not np.all(deg_f <= 32):
                return None
            ii, sl_idx = np.nonzero(np.arange(32) < deg_f[:, None])
            edge = src[f, ii, 8 + 2 * sl_idx]
            refs = src[f, ii, 9 + 2 * sl_idx]
            grp, sp, tw = edge >> 10, (edge >> 8) & 3, refs >> 16
            local = lo[ii] + sl_idx
            if not (np.all(grp < cnt) and np.array_equal(local, refs & 65535)
                    and np.all((edge & 255) < n)
                    and np.all(tw < end_f[-1]) and np.array_equal(tw[tw], local)
                    and np.array_equal(grp[tw], grp) and np.array_equal(sp, local >= mid_f[ii])):
                return None
            row = words[offset + grp]
            owner = (row[:, 1] & 65535) == local
            if not np.array_equal(np.sort(grp[owner]), np.arange(cnt)):
                return None
            self_img = ((edge & 255) == ii).astype(np.uint32)
            tag = grp | (owner.astype(np.uint32) << 13) | (self_img << 14) | (sp << 15) | (tw << 16)
            packed[f, ii, 8 + 2 * sl_idx] = tag
            packed[f, ii, 9 + 2 * sl_idx] = row[:, 0]
        return np.ascontiguousarray(incidence), np.ascontiguousarray(centers)
    except (RuntimeError, ValueError, IndexError, KeyError):
        return None


def al3_a08_link(arrays, types, frames, pad, work):
    """Pack v18 A08 3-launch per-center link geometry (F,pad,160).
    Returns None (triggering graceful fallback to v17 ag4) on any structural mismatch."""
    try:
        if not (0 < frames * pad * 160 < 2**31 and 0 < pad <= A08_PAD):
            return None
        tags = arrays["NAT_ROWS"].reshape(frames, pad, 2)
        degree = tags & 127
        if not (degree <= 64).all():
            return None
        pair = arrays["PAIR_ROWS"].reshape(frames, 13, 4)
        data = np.zeros((frames, pad, 160), np.int32)
        data[:, :, 0] = types.reshape(frames, pad)
        data[:, :, 1:3] = tags
        data[:, :, 3:6] = pair[:, 1:pad+1, [0, 1, 3]]
        data[:, :, 6:8] = arrays["DIV"].reshape(frames, pad, 2).view(np.int32)
        data[:, :, 8:26] = arrays["CS"].reshape(frames, pad, 18).view(np.int32)
        slots = arrays["NAT_PUB"].reshape(-1, 2).view(np.uint32)
        counts = work[:, 1]
        if not ((counts >= 0).all() and np.array_equal(work[:, 0], np.cumsum(counts) - counts)
                and int(counts.sum()) == len(slots)):
            return None
        f = np.repeat(np.arange(frames, dtype=np.int32), counts)
        left = (slots[:, 1] >> 10) & 2047
        right = slots[:, 1] >> 21
        hits = np.zeros((frames, pad, 128), np.int32)
        for x, mask in ((left, slice(None)), (right, right != left)):
            if not (x < pad * 128).all():
                return None
            at = (f[mask], x[mask] >> 7, x[mask] & 127)
            np.add.at(hits, at, 1)
            data[at[0], at[1], at[2] + 32] = slots[mask, 0].view(np.int32)
        expected = np.arange(64) < degree[..., None]
        if not np.array_equal(hits.reshape(expected.shape), expected):
            return None
        links = arrays["NAT_PAIR"].reshape(-1)
        geometry = arrays["EFF_STATIC"].reshape(-1, 36)
        if not (len(links) == len(geometry) and (geometry[:, 33] % 176 == 0).all()
                and ((0 <= geometry[:, 33]) & (geometry[:, 33] < 704)).all()):
            return None
        for frame, table in enumerate(pair):
            for center, (base, lo, _, hi) in enumerate(table[1:1+pad]):
                section = slice(base + lo, base + hi)
                x = links[section]
                g = geometry[section]
                t = (x >> 6) & 1
                if not (len(x) == hi - lo and (x >> 7 == center).all()
                        and np.array_equal(t, (g[:, 33] // 176) & 1)
                        and ((x & 63) + g[:, 35] - g[:, 34] <= degree[frame, center, t]).all()):
                    return None
        return np.ascontiguousarray(data)
    except (RuntimeError, ValueError, IndexError, KeyError):
        return None


def g06_3l_endpoint_tables(meta, work_meta, metadata, direction, environment, types, ep_cap=32):
    """Build EndpointPlanG06<32> (EP_PLAN, EP_TYPE) for G06 3-launch; returns None to fall back on ep_deg > ep_cap."""
    try:
        frames, pad = int(types.shape[0]), int(types.shape[1])
        n_tot_atoms = frames * pad
        ep_words = 10 * ep_cap  # slot[32] + c0[32] + angular[32][8] = 320 int32 words
        if (ep_cap != 32 or frames <= 0 or pad <= 0 or n_tot_atoms > np.iinfo(np.int32).max // ep_words
                or len(meta) != frames or len(work_meta) != frames):
            return None
        type_flat = np.asarray(types, dtype=np.int32).reshape(-1)
        if not np.all((type_flat >= 0) & (type_flat <= 1)):
            return None
        meta_all = np.asarray(metadata, dtype=np.int32).reshape(-1, 4)
        dir_all = np.asarray(direction, dtype=np.float32).reshape(-1, 4)
        env_all = np.asarray(environment, dtype=np.float32).reshape(-1, 4)
        if not (len(meta_all) == len(dir_all) == len(env_all)
                and np.isfinite(dir_all).all() and np.isfinite(env_all).all()):
            return None
        ep_plan_i32 = np.zeros((n_tot_atoms, ep_words), dtype=np.int32)
        ep_plan_i32[:, :ep_cap] = -1
        ep_plan_f32 = ep_plan_i32.view(np.float32)
        ep_type = np.empty(n_tot_atoms, dtype=np.int32)
        ep_type[:] = type_flat & 1
        sq3 = np.float32(np.sqrt(3.0))
        half = np.float32(0.5)
        three = np.float32(3.0)
        max_ep_deg = 0
        for fid in range(frames):
            nr = int(meta[fid, 0])
            wbase, wcnt = int(work_meta[fid, 0]), int(work_meta[fid, 1])
            toff = fid * pad
            if nr <= 0 or nr > pad or wbase < 0 or wcnt < 0 or wbase + wcnt > len(meta_all):
                return None
            if wcnt == 0:
                continue
            m = meta_all[wbase:wbase + wcnt]
            e = dir_all[wbase:wbase + wcnt]
            ev = env_all[wbase:wbase + wcnt]
            x, y, z = e[:, 0], e[:, 1], e[:, 2]
            a = ev[:, 0]
            a2 = a * a
            ang0 = np.stack([
                x, y, z,
                sq3 * x * y, sq3 * y * z,
                half * (three * z * z - (x * x + y * y + z * z)),
                sq3 * x * z, (half * sq3) * (x * x - y * y),
            ], axis=1).astype(np.float32) * a2[:, None]
            r_idx = np.arange(wcnt, dtype=np.int32)
            flags = m[:, 3]
            a_s0 = m[:, 1]
            slot_s0 = (2 * r_idx) * 8 + (flags & 3)
            c0_s0 = a
            ang_s0 = ang0
            cert_mask = (flags & CERTIFIED) != 0
            a_s1 = m[cert_mask, 2]
            slot_s1 = (2 * r_idx[cert_mask] + 1) * 8 + ((flags[cert_mask] >> 4) & 3)
            c0_s1 = a[cert_mask]
            ang_s1 = ang0[cert_mask].copy()
            ang_s1[:, :3] = -ang_s1[:, :3]
            atoms = np.concatenate([a_s0, a_s1])
            slots = np.concatenate([slot_s0, slot_s1])
            c0s = np.concatenate([c0_s0, c0_s1])
            angs = np.concatenate([ang_s0, ang_s1], axis=0)
            if len(atoms) and (int(atoms.min()) < 0 or int(atoms.max()) >= nr):
                return None
            order = np.argsort(atoms, kind="stable")
            atoms, slots, c0s, angs = atoms[order], slots[order], c0s[order], angs[order]
            counts = np.bincount(atoms, minlength=nr)
            fmax = int(counts.max(initial=0))
            if fmax > ep_cap:
                return None
            if fmax > max_ep_deg:
                max_ep_deg = fmax
            pos = 0
            for ai in range(nr):
                deg = int(counts[ai])
                gidx = toff + ai
                if deg > 0:
                    sl = slice(pos, pos + deg)
                    ep_plan_i32[gidx, :deg] = slots[sl]
                    ep_plan_f32[gidx, ep_cap:ep_cap + deg] = c0s[sl]
                    ep_plan_f32[gidx, 2 * ep_cap:2 * ep_cap + 8 * deg] = angs[sl].reshape(-1)
                    pos += deg
                ep_type[gidx] = (((deg + 3) >> 2) << 1) | (int(type_flat[gidx]) & 1)
        return np.ascontiguousarray(ep_plan_i32), np.ascontiguousarray(ep_type), max_ep_deg
    except (RuntimeError, ValueError, IndexError, KeyError, MemoryError):
        return None


def require(ok, message):
    if not ok:
        raise ValueError(message)


def trace_marker(phase, **fields):
    """Called only by the opt-in diagnostic path, never in a captured graph."""
    import sys
    import time

    rss = Path("/proc/self/statm")
    mb = int(rss.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20 if rss.exists() else -1
    print(f"[FORENSIC] phase={phase} t={time.monotonic():.3f} rss_mb={mb:.1f} pid={os.getpid()}",
          *(f"{key}={value}" for key, value in fields.items()), file=sys.stderr, flush=True)


def trace_hash(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        if hasattr(array, "detach"):
            array = array.detach().cpu().numpy()
        digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


def audit_artifacts(root, *, abi=ABI):
    """Only explicit control loads may use the frozen 56-slot manifest."""
    require(abi in (ABI, CONTROL_ABI), "unknown training ABI")
    layout, counts = ARG_LAYOUT, TU_COUNTS
    if abi == CONTROL_ABI:
        counts = [16, 17, 18]
        layout = CONTROL_LAYOUT
    root = Path(root)
    report = json.loads((root / MANIFEST).read_bytes())
    core = report["core"]
    require(report["abi_version"] == abi and report["arch"] == "mp_31"
            and report["mcc"] == "5.2.0" and report["elf_type"] == 3 and report["elf_machine"] == 253
            and report["lso"] is (abi == CONTROL_ABI) and report["mir_checked"] is True
            and (abi == CONTROL_ABI or (
                report.get("lso_disabled_tus") == list(range(len(counts)))
                and report.get("a01_lead_llc_flags") == _LEAD_FLAGS))
            and report["elf_exec_symbols_checked"] is True and core["zero_spill"] is True
            and report["tu_counts"] == counts and type(report["banned_MIR"]) is int
            and report["banned_MIR"] == 0 and report["zero_spill"] is True and set(core["kernels"]) == set(layout),
            f"incomplete ABI {abi} build audit")
    fields = ("arch", "priv", "private_segment_fixed_size", "kernarg", "lds", "treg")
    for name, record in core["kernels"].items():
        stage = name.split("_v7_", 1)[1]
        limit, lds = RESOURCE_LIMITS[stage]
        if abi == CONTROL_ABI:
            limit = TREG_CEILINGS[int(stage[1])]
            if stage == "b3_a08_jac_64t":
                lds = 8192
        else:
            if stage == "canonicalize":
                require(record.get("has_barrier") == record.get("cta_barriers") == 0,
                        "invalid canonicalization barrier audit")
            require(type(record.get("reg_bank")) is int and type(record.get("banned_MIR")) is int
                    and record["banned_MIR"] == 0, f"missing MIR or register bank audit for {name}")
            require(type(record.get("BST4")) is int and record["BST4"] == 0,
                    f"invalid burst audit for {name}")
            body, callee = record.get("mir_insts"), record.get("callee_insts")
            require(type(body) is int and body > 0 and type(callee) is int and callee == 0,
                    f"incomplete instruction audit for {name}")
            if ((stage.startswith(("b3_a08_w26_", "b4_a08_w26_")) and "_pack_" not in stage) or "_w27_" in stage
                    or stage.endswith(("_flat_djet_prod", "_djet_eppf_prod", "_nat_prod", "_nofence_prod"))):
                require(record["lds"] == lds, f"unexpected LMS for {name}")
            loads = record.get("LD128")
            target = {"b0_t3": 4, "b0_t3_djet_prod": 4, "b1_oct8_raw_single_djet_prod": 22,
                      "b3_raw96_s8_djet_eppf_prod": 19, "b5_wide61_64s_t2": 3, "b5_wide61_64s_t3": 3,
                      "b1_plan32_s8_t2_djet_prod": 19, "b3_plan32_s8_t2_djet_prod": 17,
                      "b3_a08_w26_pre_v4_diag": 28,
                      "b4_a08_w26_v4_prod": 24, "b4_a08_w26_v4_diag": 24}.get(stage)
            minimum = {"b5_w25_coal_t3": 3, "b1_a08_w27_nofact_prod": 19, "b1_a08_w28_nat_prod": 19, "b1_a08_rp_v16_prod": 19,
                       "b3_a08_w27_combo_prod": 28, "b0_g06_w6_p_prod": 4,
                       "b1_a01_pkt_round4_prod": 14, "b1_g06_o_prod": 14, "b1_g06_rp_ilp_v2_prod": 14,
                       "b3_a01_r64_pkt_prod": 14, "b3_g06_r64_pre_prod": 14, "b23_g06_ilp_v2_prod": 14}.get(stage, int(stage.startswith("b5_wide61_64s_t")))
            require(type(loads) is int and loads >= minimum and (target is None or loads == target),
                    f"invalid LD128 count for {name}")
        if abi == ABI or stage.startswith("b2_"):
            require(type(record.get("DFDIV")) is int and record["DFDIV"] == 0, f"invalid division audit for {name}")
        require(all(type(record[k]) is int for k in fields)
                and (record["arch"], record["priv"], record["kernarg"]) == (310, 0, sum(layout[name]))
                and 32 < record["kernarg"] <= 208 and record["exec_symbols"] is True and record["args"] == layout[name]
                and all(type(size) is int for size in record["args"])
                and record["private_segment_fixed_size"] == 0
                and 0 <= record["lds"] <= lds and 0 < record["treg"] <= limit,
                f"invalid kernel resources for {name}")
    if abi == ABI:
        for entry in NOFENCE_KERNELS.values():
            name = kernel_symbol(entry)
            control = core["kernels"][name.replace("_nofence_prod", "_prod")].get("cta_barriers")
            candidate = core["kernels"][name].get("cta_barriers")
            require(type(control) is int and type(candidate) is int and (control, candidate) == (12, 11),
                    f"expected 12 -> 11 CTA barriers in {name}")
    for name in (MUBIN, LAUNCHER):
        binary = (root / name).read_bytes()
        require(binary and hashlib.sha256(binary).hexdigest() == report["sha256"][name],
                f"artifact hash mismatch for {name}")
    return report


def is_v7_native_available(device) -> bool:
    if getattr(device, "type", None) != "musa":
        return False
    try:
        import torch
        if not torch.musa.is_available():
            return False
        audit_artifacts(_artifact_dir())
        return True
    except (ImportError, AttributeError, OSError, RuntimeError, KeyError, TypeError, ValueError):
        return False


def is_v7_eligible(dataset, optimizer, enable_ema) -> bool:
    """The device update implements ordinary, unclipped Adam with fixed coefficients."""
    if (enable_ema or os.environ.get("DPA_TRAIN_V7", "1").strip().lower() in ("0", "false", "no", "off")
            or os.environ.get("DPA_TRAIN_ENGINE", "").strip().lower() in ("v5", "v6")):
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


def select_route(n, max_deg, override=None):
    """Return B1 and B3 slices and the physical B2 block size."""
    require(1 <= n <= MAX_N and max_deg >= 0, "invalid padded atom count or degree")
    route = (os.environ.get("DPA_TRAIN_V7_ROUTE", "auto") if override is None else override).strip().lower()
    if route in ("", "auto"):
        route = "s8"
    require(route in ("s4", "s8"), "DPA_TRAIN_V7_ROUTE must be auto, s4 or s8")
    s = 8 if route == "s8" else 4
    plan = s == 8 and max_deg <= 96
    return s, s, max(128, 3*select_cap(s, max_deg)) if plan else 128


def select_cap(s, max_deg):
    return 32 if s == 4 or max_deg <= 32 else 64 if max_deg <= 64 else 96


def pack_rw0_v7(views):
    """FP32 [K panel, gate half, hidden, K4] in the order consumed by b0_t3."""
    a = views["rad_w0"]
    require(a.shape == (16, 48), "expected 16x48 radial weights")
    if isinstance(a, np.ndarray):
        require(a.dtype == np.float32, "expected FP32 radial weights")
        return a.reshape(4, 4, 2, 24).transpose(0, 2, 3, 1).reshape(-1)
    import torch
    require(a.dtype == torch.float32, "expected FP32 radial weights")
    return a.reshape(4, 4, 2, 24).permute(0, 2, 3, 1).reshape(-1)


def pack_fit_weights_v7(views, s):
    """FP32 [layer, orientation, n, warp, slice, column in warp, K4]."""
    require(s in (4, 8), "invalid K4 slice count")
    width = 32//s
    host = isinstance(views["fit_w0"], np.ndarray)
    if not host:
        import torch
    packed = []
    for layer, rows in enumerate((70, 96, 96)):
        a = views[f"fit_w{layer}"]
        require(a.shape == (rows, 96) and a.dtype == (np.float32 if host else torch.float32),
                "expected FP32 fitting weights")
        if host:
            a = np.asarray(a)
        if rows < 96:
            a = (np.pad(a, ((0, 26), (0, 0))) if host else torch.cat((a, a.new_zeros((26, 96)))))
        for matrix in (a, a.T):
            x = matrix.reshape(24//s, s, 4, 3*s, width)
            x = x.transpose(0, 3, 1, 4, 2) if host else x.permute(0, 3, 1, 4, 2)
            packed.append(x.reshape(-1))
    return np.concatenate(packed) if host else torch.cat(packed)


def pack_fit_weights_a08_backmix(views):
    """Backmix mirror for A08 AL3: FP32 S8 forward W0..W2 + BF16 RNE W^T & W in transpose slot."""
    host = isinstance(views["fit_w0"], np.ndarray)
    hi = pack_fit_weights_v7(views, 8)
    if not host:
        import torch
        dev = views["fit_w0"].device
        hi_np = hi.detach().cpu().numpy()
    else:
        hi_np = np.asarray(hi, dtype=np.float32)
    z = np.zeros((3, 2, 96 * 96), dtype=np.float32)
    for layer in range(3):
        x = views[f"fit_w{layer}"]
        if not host:
            x = x.detach().cpu().numpy()
        x = np.asarray(x, dtype=np.float32)
        w = x if layer else np.pad(x, ((0, 26), (0, 0)))
        bits = w.view(np.uint32)
        u = ((bits + np.uint32(32767) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
        for side, m in enumerate((u, u.T)):
            A, B, C = m.reshape(3, 4, 2, 4, 24, 4).transpose(0, 4, 5, 1, 3, 2)
            v = z[layer, side].view(np.uint16)[:9216]
            v[:6144].reshape(24, 2, 4, 4, 4, 2)[:, 0] = A
            v[:6144].reshape(24, 2, 4, 4, 4, 2)[:, 1] = C
            v[6144:] = B.flatten()
    out = hi_np.reshape(3, 2, 2, 4608).copy()
    bf16 = z.reshape(3, 2, 2, 4608)
    for layer in range(3):
        out[layer, 1, 0] = bf16[layer, 1, 0]  # W^T BF16 at pack + 96*96
        out[layer, 1, 1] = bf16[layer, 0, 0]  # W   BF16 at pack + 96*96 + 4608
    res = out.reshape(-1)
    return res if host else torch.from_numpy(res).to(dev)


def pack_fit_weights_g06_fmma_backmix(views):
    """Backmix mirror for G06 3L FMMA16: FP32 S8 forward W0..W2 + IEEE FP16 W & W^T in transpose slot."""
    host = isinstance(views["fit_w0"], np.ndarray)
    hi = pack_fit_weights_v7(views, 8)
    if not host:
        import torch
        dev = views["fit_w0"].device
        hi_np = hi.detach().cpu().numpy()
    else:
        hi_np = np.asarray(hi, dtype=np.float32)
    r = np.arange(96, dtype=np.int32)[:, None]
    c = np.arange(96, dtype=np.int32)[None, :]
    g = r >> 5
    slot = 8 * (32 * (c >> 2) + 4 * (c & 3) + ((r >> 3) & 3)) + 2 * (r & 3) + ((r >> 2) & 1)
    compact = 8 * (768 + 16 * (c >> 2)) + (slot & 127)
    idx = np.where(g == 1, compact, slot + np.where(g == 2, 128, 0))
    out = hi_np.reshape(3, 2, 2, 4608).copy()
    for layer in range(3):
        x = views[f"fit_w{layer}"]
        if not host:
            x = x.detach().cpu().numpy()
        x = np.asarray(x, dtype=np.float32)
        w = x if layer else np.pad(x, ((0, 26), (0, 0)))
        w16 = np.ascontiguousarray(w.astype(np.float16)).view(np.uint16)
        pk_w = np.empty(9216, dtype=np.uint16)
        pk_wt = np.empty(9216, dtype=np.uint16)
        pk_w[idx] = w16
        pk_wt[idx] = w16.T
        out[layer, 1, 0] = pk_w.view(np.float32)
        out[layer, 1, 1] = pk_wt.view(np.float32)
    res = out.reshape(-1)
    return res if host else torch.from_numpy(res).to(dev)


CHI = np.array([1, -1, -1, -1, 1, 1, 1, 1, 1], np.float32)
KP_SIGN = np.concatenate((-np.repeat(CHI, 3), -np.repeat(CHI, 3), -np.ones(6, np.float32)))


def straggler_split(ranges, chunk_limit=8):
    """Each original range is partitioned without duplication or rescaling."""
    sizes = ranges[:, 2].astype(np.int64)-ranges[:, 1]
    require(np.all(sizes > 0), "empty radius group")
    require(chunk_limit in (2, 8), "invalid radial chunk limit")
    chunks = (sizes+chunk_limit-1)//chunk_limit
    if not np.any(chunks > 1):
        return ranges
    parent = np.repeat(np.arange(len(sizes)), chunks)
    part = np.arange(len(parent))-(chunks.cumsum()-chunks)[parent]
    out = ranges[parent]
    # Flooring both endpoints gives lengths differing by at most one.
    start = out[:, 1].astype(np.int64)
    out[:, 1] = start + part*sizes[parent]//chunks[parent]
    out[:, 2] = start + (part+1)*sizes[parent]//chunks[parent]
    require(np.all(out[chunks[parent] > 1, 3] == -1), "cannot split verified twins")
    return out


def frame_ranges(ptr, edges, rec, coeff, kp, base):
    """Certify each two-record shortcut against the stable folded directed CSR."""
    ng = len(ptr)-1
    require(ptr[0] == 0 and ptr[-1] == len(edges) and np.all(np.diff(ptr) > 0), "invalid CSR")
    ranges = np.empty((ng, 4), np.int32)
    ranges[:, 0] = np.arange(ng)
    ranges[:, 1], ranges[:, 2] = base+ptr[:-1], base+ptr[1:]
    ranges[:, 3] = -1
    ids = np.flatnonzero(np.diff(ptr) == 2)
    first, second = edges[ptr[ids]], edges[ptr[ids]+1]
    a, b = first[:, 2]-base, second[:, 2]-base
    require(np.all((a >= 0) & (b >= 0) & (a < len(rec)) & (b < len(rec))), "edge offset")
    ok = ((first[:, 0] != first[:, 1]) & (first[:, 0] == second[:, 1])
          & (first[:, 1] == second[:, 0]) & (rec[a, 3] == b) & (rec[b, 3] == a)
          & (rec[a, 1] == ids) & (rec[b, 1] == ids)
          & (rec[a, 2] == ptr[ids]) & (rec[b, 2] == ptr[ids]+1)
          & (coeff[b] == coeff[a]*CHI).all(axis=1) & (kp[b] == kp[a]*KP_SIGN).all(axis=1))
    ranges[ids[ok], 3] = second[ok, 3]
    return ranges


INT_WORDS = """bank bad raw_step sched_idx fid n_real rec_base grp_base groups work_base work_count
               work_tiles rows_off type_off div_off cs_off tile_ptr_off label_f_off""".split()
FLOAT_WORDS = "step_size inv_bc2 pref_e pref_f".split()
STEP_DTYPE = np.dtype([(k, "<i4") for k in INT_WORDS] + [(k, "<f4") for k in FLOAT_WORDS]
                      + [("label_e", "<f8"), ("loss_e_scale", "<f8"), ("loss_f_scale", "<f8"),
                         ("pub_base", "<i4"), ("pub_count", "<i4"), ("reserved", "<i4", 2)])
assert STEP_DTYPE.itemsize == 128 and STEP_DTYPE.fields["label_e"][1] == 88
assert STEP_DTYPE.fields["loss_e_scale"][1] == 96 and STEP_DTYPE.fields["loss_f_scale"][1] == 104


def compile_records(frames, sched, meta, work, label_e, n, types, *, minimum=1, adaptive=False,
                    publications=None):
    """Preserve FP32 schedules and FP64 labels. Extend short runs with the last real row."""
    size = len(frames)
    require(1 <= n <= 160 and 1 <= types <= 3 and 0 < size and frames.dtype == np.int32
            and frames.shape == (size,) and frames.min() >= 0 and frames.max() < len(meta)
            and sched.shape == (size, 4) and sched.dtype == np.float32
            and meta.shape == (len(meta), 4) and work.shape == (len(meta), 2)
            and meta.dtype == work.dtype == np.int32 and label_e.dtype == np.float64
            and label_e.size == len(meta), "invalid schedule dimensions or precision")
    require(len(meta)*n*types*9 <= np.iinfo(np.int32).max and np.all(work >= 0)
            and np.all(meta >= 0) and np.all((meta[:, 0] > 0) & (meta[:, 0] <= n)),
            "invalid schedule bounds")
    capacity = max(minimum, size)
    raw = np.zeros(capacity*128+127, np.uint8)
    start = -raw.ctypes.data % 128
    records = raw[start:start+capacity*128].view(STEP_DTYPE)
    out = records[:size]
    out["fid"] = frames
    for k, column in zip(INT_WORDS[5:9], meta[frames].T):
        out[k] = column
    out["work_base"], out["work_count"] = work[frames].T
    if publications is not None:
        out["pub_base"], out["pub_count"] = publications[frames].T
    out["work_tiles"] = (out["work_count"].astype(np.int64)+7)//8
    if adaptive:
        require(types == 3 and out["work_tiles"].max() <= 2*W24_RAD_CAP, "invalid adaptive B4 grid")
        large = out["work_count"] > 8*W24_RAD_CAP
        out["work_tiles"][large] = (out["work_tiles"][large]+1)//2
    out["rows_off"] = frames*(n*types+1)
    for k, pitch in zip(INT_WORDS[13:], (1, 2, types*9, types+1, 3)):
        out[k] = frames*n*pitch
    for k, column in zip(FLOAT_WORDS, sched.T):
        out[k] = column
    out["label_e"] = label_e.reshape(-1)[frames]
    # Divide the rounded schedule in FP64 before duplicating the final live row.
    count = out["n_real"].astype(np.float64)
    out["loss_e_scale"] = 2.0 * out["pref_e"].astype(np.float64) / count
    out["loss_f_scale"] = 2.0 * out["pref_f"].astype(np.float64) / (3.0 * count)
    records[size:] = out[-1]
    return records


def pack_tile16(rows, rec, C, T):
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
    np.cumsum((degree.astype(np.int64)+15)//16, out=offsets[1:])
    count = int(offsets[-1])
    if max(count*144, len(rec)*60) > np.iinfo(np.int32).max:
        raise OverflowError("32-bit coefficient index overflow")
    ptr = np.empty((F, N, T+1), np.int32)
    ptr[:, :, :T] = offsets[:-1].reshape(F, N, T)
    ptr[:, :, T] = offsets[T::T].reshape(F, N)
    c_tile = np.zeros((count, 9, 16), np.float32)
    grp = np.zeros((count, 16), np.int32)
    base = 0
    for f, deg in enumerate(degree):
        n = int(rows[f, -1])
        sl = slice(base, base+n)
        # Bound the temporary scatter indices to one frame.
        start = ptr[f, :, :T].reshape(-1)*16
        dst = np.arange(n, dtype=np.int32) + np.repeat(start-rows[f, :-1], deg)
        tile, lane = dst//16, dst%16
        c_tile[tile, :, lane] = C[sl]
        grp[tile, lane] = rec[sl, 1]
        base += n
    return dict(C_TILE=c_tile, TILE_GRP=grp, TILE_PTR=ptr)


def center_plan(meta, rows, tiles, rec, types, cap, *, direct=False):
    """Pack in original CSR order. Limit temporary index arrays to a single frame."""
    require(all(a.dtype == np.int32 for a in (meta, rows, tiles, rec, types))
            and cap in (32, 64, 96) and types.ndim == 2 and tiles.ndim == 3, "plan layout")
    frames, n = types.shape
    t = tiles.shape[-1]-1
    require(0 < frames and 0 < n <= 160 and 1 <= t <= 3 and meta.shape == (frames, 4)
            and tiles.shape == (frames, n, t+1) and rows.shape == (frames, n*t+1)
            and rec.shape == (len(rec), 4) and (rows[:, 0] == 0).all()
            and frames*n*(8+2*cap) <= np.iinfo(np.int32).max, "plan dimensions")
    plan = np.zeros((frames, n, 8+2*cap), np.uint32)
    plan[:, :, 9::2] = 0xffffffff
    require(plan.ctypes.data % 16 == 0, "center alignment")
    base = tile_base = 0
    for fid in range(frames):
        size, start, _, groups = map(int, meta[fid])
        row = rows[fid]
        count = int(row[-1])
        require(0 < size <= n and start == base and 0 <= count <= 65535
                and base+count <= len(rec) and 0 <= groups <= 1 << 22
                and np.all(row[1:] >= row[:-1]) and row[size*t] == count, "record bounds")
        degree = np.diff(row[::t])
        require(np.all(degree <= cap), "degree overflow")
        span = np.diff(row)
        offsets = np.r_[tile_base, tile_base+np.cumsum((span+15)//16, dtype=np.int64)]
        require(np.array_equal(tiles[fid, :, :t].ravel(), offsets[:-1])
                and np.array_equal(tiles[fid, :, t], offsets[t::t]), "invalid tile indices")
        tile_base = int(offsets[-1])
        plan[fid, :, :t] = row[:-1].reshape(n, t)
        plan[fid, :, t] = row[t::t]
        plan[fid, :, 4:5+t] = tiles[fid]
        j, group, _, twin = rec[base:base+count].T
        ty = types[fid, :size]
        require(np.all((0 <= ty) & (ty < t) & (ty < 4))
                and np.all((0 <= j) & (j < size) & (j < 256))
                and np.all((0 <= group) & (group < groups) & (group < 1 << 22))
                and np.all((0 <= twin) & (twin < count) & (twin < 65535)), "edge bit field overflow")
        owner = np.repeat(np.arange(n), degree)
        e = np.arange(count, dtype=np.uint32)
        require(np.array_equal(ty[j], np.repeat(np.arange(n*t) % t, span))
                and np.array_equal(twin[twin], e) and np.array_equal(j[twin], owner)
                and np.array_equal(group[twin], group), "inconsistent edge order or twin")
        pos = 8+2*(e.astype(np.int32)-row[owner*t])
        plan[fid, owner, pos] = (j | (ty[j] << 8)).astype(np.uint32) | (group.astype(np.uint32) << 10)
        # Direct B2 skips self-images just like padding. Keep the low half
        # intact for B3, which still visits every folded record.
        if direct:
            twin = np.where(j == owner, 0xffff, twin)
        plan[fid, owner, pos+1] = e | (twin.astype(np.uint32) << 16)
        base += count
    require(base == len(rec), "unclaimed records")
    return plan.view(np.int32)


def jet_destinations(meta, rows, rec, plan, raw, oct8):
    """Invert frame-local CSR order. Each int2 holds two uint16 slots and an overflow offset."""
    dst = np.empty((int(meta[:, 3].sum()), 2), np.int32)
    ovf = [0]  # offset zero denotes no overflow, including a pool of only twins
    max_edges = max_count = mismatches = extra = 0
    for fid, (_, base, go, ng) in enumerate(meta):
        row, centers = rows[fid], plan[fid].view(np.uint32)
        t = (len(row)-1)//len(centers)
        folded = rec[base:base+row[-1], 1]
        packed = centers[:, 8::2][(centers[:, 9::2] & 65535) != 65535]
        require(np.array_equal(packed >> 10, folded), "JET plan group order")
        u = raw["U_ROWS"][fid]
        images = raw["U_EDGE_VEC"][u[0]:u[-1], 3].view(np.uint32)
        groups = folded
        if not (np.array_equal(u-u[0], row) and np.array_equal(images, packed)):
            mismatches += 1
            if oct8:
                # Repeated periodic images can collapse into one C_TILE record.
                # Only raw B1 uses this plan, and its control reads just tile[].
                # Keep raw FRC/B3 at zero and append the folded MOM destinations.
                groups = np.concatenate((images >> 10, folded))
                centers[:, :t+1] += len(images)
        count = np.bincount(groups, minlength=ng)
        require(len(groups) <= 65535 and len(count) == ng and np.all(count > 0),
                "invalid direct JET edge or radius")
        max_edges = max(max_edges, len(groups))
        max_count = max(max_count, int(count.max(initial=0)))
        first = count.cumsum()-count
        order = np.argsort(groups, kind="stable")
        pairs = dst[go:go+ng]
        # 0xffff encodes a missing second destination. The overflow list
        # stores [count, edge, ...] for each radius with more than two edges.
        slots = pairs.view(np.uint16)
        slots[:, 0] = order[first]
        slots[:, 1] = 65535
        two = count > 1
        slots[two, 1] = order[first[two]+1]
        pairs[:, 1] = 0
        for g in np.flatnonzero(count > 2):
            pairs[g, 1] = len(ovf)
            ovf.append(count[g]-2)
            ovf.extend(order[first[g]+2:first[g]+count[g]])
            if count[g] & 1:
                ovf.append(0)  # keep the inactive half-warp's last load in bounds
            extra += int(count[g]-2)
    # Reserve the final slot for radius zero, matching every padded C_TILE lane.
    edge_plane = (max_edges+32) & ~31
    require(len(ovf) < np.iinfo(np.int32).max, "JET overflow index")
    tables = dict(JET_DST=dst, JET_OVF=np.asarray(ovf, np.int32))
    stats = dict(edge_plane=edge_plane, jet_edge_bytes=64*edge_plane, max_edges=max_edges,
                 jet_table_bytes=sum(a.nbytes for a in tables.values()), max_destinations=max_count,
                 overflow_destinations=extra, raw_folded_mismatches=mismatches)
    return tables, stats


def a01_center_tables(plan, raw, types, div, cs, *, stripe_limit=96):
    """Pack folded moments and directed forces independently, in their original order.

    Each center has 40 words. The first three contain a 16-bit JET start and
    a 16-bit length. Four bytes hold the three raw ends and the local type.
    Words 4..8 locate C_TILE, the raw rows and the frame-local force plane.
    Words 9..37 hold the two FP32 divisors and the 27 coefficient sums.
    The two padding words keep 16-byte alignment for every center.
    """
    frames, n, _ = plan.shape
    rows = raw["U_ROWS"].reshape(frames, 3*n+1)
    rev = raw["U_REV"].reshape(-1)
    ends = rows[:, 3::3]
    start = rows[:, :-1:3]
    lens = np.diff(plan[:, :, :4], axis=2)
    lengths = np.diff(rows, axis=1)
    if (np.any(lengths < 0) or np.any(lengths > stripe_limit) or np.any(ends-start > 96)
            or np.any(lens < 0) or np.any(lens > 96)
            or np.any(plan[:, :, :4] < 0) or np.any(plan[:, :, :4] > 65535)
            or np.any(rows[:, -1]-rows[:, 0] > 65535)
            or frames*n*96 > np.iinfo(np.int32).max):
        return None
    data = np.zeros((frames, n, 40), np.int32)
    data[:, :, :3] = plan[:, :, :3] | (lens << 16)
    data[:, :, 3] = ((rows[:, 1::3]-start) | ((rows[:, 2::3]-start) << 8)
                     | ((ends-start) << 16) | ((types & 3) << 24))
    data[:, :, 4:7] = plan[:, :, 4:7]
    data[:, :, 7] = start
    data[:, :, 8] = start-rows[:, :1]
    data[:, :, 9:11] = div.reshape(frames, n, 2).view(np.int32)
    data[:, :, 11:38] = cs.reshape(frames, n, 27).view(np.int32)

    # PERIODIC images can have a different multiplicity from the folded plan.
    # The signed storage is passed to the device as unsigned 16-bit pairs.
    pairs = np.full((frames, n, 96), -1, np.int32)
    for frame, row in enumerate(rows):
        count = int(row[-1]-row[0])
        ids = np.arange(count, dtype=np.int32)
        twin = rev[row[0]:row[-1]]
        if (len(twin) != count or np.any(twin < 0) or np.any(twin >= count)
                or not np.array_equal(twin[twin], ids)):
            return None
        owner = np.repeat(np.arange(n), ends[frame]-start[frame])
        offset = ids - data[frame, owner, 8]
        pairs[frame, owner, offset] = ids | (twin << 16)
    return data, pairs


def flat_publications(meta, radii, tables, edge_plane, *, max_tiles=FLAT_CTAS):
    """Keep the canonical prefix and append pairs from the certified overflow list."""
    if not 0 < edge_plane <= 65535 or edge_plane % 32:
        return None, None, 0
    dst, ovf = tables["JET_DST"], tables["JET_OVF"]
    require(radii.dtype == np.float32 and radii.size == len(dst), "flat radius span")
    spans = np.empty((len(meta), 2), np.int32)
    headers = []
    base = peak = 0
    for fid, (_, _, start, groups) in enumerate(meta):
        pairs = dst[start:start+groups]
        overflow = np.flatnonzero(pairs[:, 1])
        count = int(groups) + sum((int(ovf[pairs[g, 1]])+1)//2 for g in overflow)
        peak = max(peak, count)
        if peak > 8*max_tiles or base+count > np.iinfo(np.int32).max//2:
            return None, None, 0
        spans[fid] = base, count
        hdr = np.empty((count, 2), np.uint32)
        hdr[:groups, 0] = radii[start:start+groups].view(np.uint32)
        hdr[:groups, 1] = pairs[:, 0].view(np.uint32)
        slots = hdr.view(np.uint16)[:, 2:]
        single = slots[:groups, 1] == 65535
        slots[:groups, 1][single] = slots[:groups, 0][single]
        pos = int(groups)
        for g in overflow:
            offset = int(pairs[g, 1])
            edges = ovf[offset+1:offset+1+ovf[offset]]
            end = pos+(len(edges)+1)//2
            hdr[pos:end, 0] = hdr[g, 0]
            slots[pos:end, 0] = edges[::2]
            slots[end-1, 1] = edges[-1]
            slots[pos:pos+len(edges)//2, 1] = edges[1::2]
            pos = end
        if pos != count or not np.all(slots < edge_plane-1):
            return None, None, 0
        headers.append(hdr)
        base += count
    # Use int32 transport for MUSA. Both words are bit copies, never numeric casts.
    return np.concatenate(headers).view(np.int32), spans, max(1, (peak+7)//8)


def factor_publications(meta, work, plan, radii):
    """One uint2 per RAD_PLAN row. Bit 16 marks repeats and bit 17 marks singletons."""
    group = plan[:, 0, 0]
    absolute = np.repeat(meta[:, 2], work[:, 1])+group
    repeat = np.zeros(len(group), bool)
    repeat[1:] = absolute[1:] == absolute[:-1]
    require(radii.dtype == np.float32 and np.all((0 <= group) & (group < 8*A08_RAD_TILES))
            and np.array_equal(absolute[~repeat], np.arange(len(radii))), "A08 radius ownership")
    single = (plan[:, 1, 1] & 1024) == 0
    hdr = np.empty((len(group), 2), np.int32)
    hdr[:, 0] = radii.view(np.int32)[absolute]
    hdr[:, 1] = group | (repeat.astype(np.int32) << 16) | (single.astype(np.int32) << 17)
    return hdr


def native_jet(meta, rows, arrays):
    """Pack A08 endpoints into 64 slots per species without changing CSR order."""
    degree = np.diff(rows, axis=1)
    peak = degree.reshape(-1, 2).max(axis=0)
    if np.any(peak > 64) or not len(arrays["REC"]):
        return 0, peak.tolist()
    # One extra aligned block keeps a duplicate of group zero for padded MOM lanes.
    plane = 2*A08_PAD*64+32
    tiles = arrays["TILE_PTR"][:, :, :2].reshape(degree.shape)
    arrays["NAT_ROWS"] = np.where(degree, (tiles << 7) | degree, 0)
    slots = np.empty(len(arrays["REC"]), np.int32)
    starts = np.arange(degree.shape[1], dtype=np.int32)*64
    for fid, (_, base, _, _) in enumerate(meta):
        row = rows[fid]
        local = slots[base:base+row[-1]]
        local[:] = np.arange(len(local), dtype=np.int32) + np.repeat(starts-row[:-1], degree[fid])
    # Keep the radius bits. Pack group (9), repeat (1) and two destinations (11 each).
    pub = arrays["PUBLICATION"].copy()
    d0, d1 = slots[arrays["RAD_PLAN"][:, :, 3]//9].T
    require(np.array_equal(d0 == d1, (pub[:, 1] & 131072) != 0), "A08 singleton mapping")
    repeat = (pub[:, 1] >> 16) & 1
    pub[:, 1] = (pub[:, 1] & 511) | (repeat << 9) | (d0 << 10) | (d1 << 21)
    lo, hi = arrays["PAIR"][:, 2:].T
    first = slots[lo]
    require(np.array_equal(slots[hi-1]-first, hi-lo-1), "nonconsecutive A08 JZ slots")
    arrays.update(NAT_PAIR=first, NAT_PUB=pub)
    return plane, peak.tolist()


def effective_plan(table, pairs, cs_jac, div_jac, types):
    """Pack B1 static derivatives and B2 frame-local (G_RED, EFF_JAC) offsets."""
    frames, pad = types.shape
    base = len(pairs)
    require(0 < pad <= 12 and frames*pad*24 <= np.iinfo(np.int32).max
            and base*36 <= np.iinfo(np.int32).max and table.shape == (frames, 13, 4)
            and np.all((0 <= table[:, 0, 1]) & (table[:, 0, 1] <= 132)),
            "effective Jacobian plan overflow")
    static = np.empty((base, 36), np.int32)
    static.view(np.float32)[:, :27] = cs_jac.reshape(base, 27)
    static.view(np.float32)[:, 27:33] = div_jac.reshape(base, 6)
    static[:, 34:] = pairs[:, 2:]
    # A negative word pads a warp. Word eight detects a fifth partner.
    plan = np.full((frames, pad, 24), -1, np.int32)
    for fid, frame in enumerate(table):
        for i, (first, lo, _, hi) in enumerate(frame[1:pad+1]):
            p = np.arange(lo, hi, dtype=np.int32)
            ids = first+p
            j, rev = pairs[ids, :2].T
            static[ids, 33] = 176*(2*types[fid, i]+types[fid, j])
            plan[fid, i, :2*len(p):2] = (48*i << 16) | (126*p)
            plan[fid, i, 1:2*len(p):2] = ((48*j) << 16) | (126*rev)
    return dict(EFF_STATIC=static, EFF_PLAN=plan)


def pair_plan(meta, rows, rec, kp, types):
    """Segment the sorted folded CSR in place. J_Z uses frame-local pair indices.

    PAIR_ROWS[f, 0] = (global pair base, count, 0, 0)
    PAIR_ROWS[f, i+1] = (global pair base, start, type split, end)
    PAIR[p] = (neighbor, frame-local reverse, first global record, end)
    """
    frames = len(meta)
    pad = types.shape[1] if types.ndim == 2 else 0
    require(0 < pad <= 12 and 0 < frames <= np.iinfo(np.int32).max//max(13*4, pad*24)
            and meta.shape == (frames, 4) and rows.shape == (frames, 2*pad+1) and types.shape == (frames, pad)
            and rec.shape == (len(rec), 4) and kp.shape == (len(rec), 60)
            and all(x.dtype == np.int32 for x in (meta, rows, rec, types))
            and kp.dtype == np.float32 and len(rec)*60 <= np.iinfo(np.int32).max,
            "invalid Jacobian geometry")
    table = np.zeros((frames, 13, 4), np.int32)
    desc = []
    live = np.empty(len(rec), bool)
    base = offset = self_images = 0
    for fid, (row, ty) in enumerate(zip(rows, types)):
        n, start, _, groups = map(int, meta[fid])
        size = int(row[-1])
        require(0 < n <= pad and start == offset and offset+size <= len(rec)
                and row[0] == 0 and row[n*2] == size and np.all(row[1:] >= row[:-1])
                and np.all((0 <= ty[:n]) & (ty[:n] < 2)), "bad Jacobian row span")
        i = np.repeat(np.arange(pad, dtype=np.int32), np.diff(row[::2]))
        j, g, _, twin = rec[offset:offset+size].T
        require(np.all((0 <= j) & (j < n) & (0 <= g) & (g < groups))
                and np.array_equal(ty[j], np.repeat(np.arange(2*pad) % 2, np.diff(row)))
                and np.all((0 <= twin) & (twin < size)) and np.array_equal(i[twin], j)
                and np.array_equal(j[twin], i) and np.array_equal(g[twin], g)
                and np.array_equal(twin[twin], np.arange(size)), "invalid folded incidence")
        # Production orders records by (center, neighbor type, neighbor, radius).
        key = (2*i+ty[j])*12+j
        require(np.all(key[1:] >= key[:-1]), "noncontiguous pair membership")
        cuts = np.flatnonzero(np.r_[True, key[1:] != key[:-1], True]) if size else np.array([0])
        beg, end = cuts[:-1], cuts[1:]
        keep = i[beg] != j[beg]
        live[offset:offset+size] = i != j
        self_images += int(np.count_nonzero(i == j))
        beg, end = beg[keep], end[keep]
        a, b = i[beg], j[beg]
        count = len(a)
        lookup = np.full((12, 12), -1, np.int32)
        lookup[a, b] = np.arange(count)
        rev = lookup[b, a]
        require(count <= n*(n-1) and np.all(rev >= 0)
                and np.array_equal(rev[rev], np.arange(count)), "missing reverse pair")
        csr = np.r_[0, np.cumsum(np.bincount(a*2+ty[b], minlength=24))]
        table[fid, 0, :2] = base, count
        table[fid, 1:, 0] = base
        for t in range(3):
            table[fid, 1:, t+1] = csr[t:t+24:2]
        require(np.all(table[fid, 1:, 3]-table[fid, 1:, 1] <= 11),
                "Jacobian gather exceeds 11 non-self pairs per atom")
        desc.append(np.column_stack((b, rev, offset+beg, offset+end)))
        base += count
        offset += size
    require(offset == len(rec), "unclaimed record tail")
    pairs = np.concatenate(desc).astype(np.int32)
    member = np.repeat(np.arange(base), pairs[:, 3]-pairs[:, 2])

    def static_sum(sl, width):
        # Match record order even for near-cancelling images.
        tmp = np.zeros((base, width*3), np.float64)
        np.add.at(tmp, member, kp[live, sl])
        return np.ascontiguousarray(tmp.reshape(base, width, 3).transpose(0, 2, 1), dtype=np.float32)

    arrays = dict(PAIR_ROWS=table, PAIR=pairs, CS_JAC=static_sum(slice(27), 9),
                  DIV_JAC=static_sum(slice(54, 60), 2))
    arrays.update(effective_plan(table, pairs, arrays["CS_JAC"], arrays["DIV_JAC"], types))
    counts = table[:, 0, 1]
    nonself = len(rec)-self_images
    require(int((pairs[:, 3]-pairs[:, 2]).sum()) == nonself, "pair coverage")
    return arrays, dict(pairs=base, max_pairs=int(counts.max()), max_frame=int(counts.argmax()),
                        self_images=self_images, zero_pairs=int((counts == 0).sum()))


def half_jobs(rows, pairs, rec, kp):
    """Each job emits one direction or two exactly certified ordered outputs.

    The int4 leading each frame holds its job count. A negative second index
    means independent evaluation. No epsilon, K/D divisor test or sorting.
    """
    require(0 < len(rows) <= np.iinfo(np.int32).max//(133*4)
            and rows.shape[1:] == (13, 4) and pairs.shape[1:] == (4,)
            and kp.shape == (len(rec), 60) and kp.dtype == np.float32, "JZ shape")
    jobs = np.zeros((len(rows), 133, 4), np.int32)
    certified = fallback = saved = visits = 0
    for f, (base, count, _, _) in enumerate(rows[:, 0]):
        require(0 <= count <= 132 and 0 <= base <= len(pairs)-count, "pair span")
        frame = pairs[base:base+count]
        before, skipped = visits, saved
        num = 0
        for p, (_, rev, lo, hi) in enumerate(frame):
            require(0 <= rev < count and p != rev and frame[rev, 1] == p
                    and 0 <= lo < hi <= len(rec), "invalid reciprocal pair")
            visits += int(hi-lo)
            if rev < p:
                continue
            a, z = frame[rev, 2:]
            ok = (hi-lo == z-a and np.array_equal(rec[lo:hi, 1], rec[a:z, 1])
                  and np.array_equal(kp[a:z, :54], kp[lo:hi, :54]*KP_SIGN[:54]))
            num += 1
            jobs[f, num] = p, rev if ok else -1, base+p, base+rev
            if ok:
                saved += int(hi-lo)
                certified += 1
            else:
                num += 1
                jobs[f, num] = rev, -1, base+rev, base+p
                fallback += 1
        jobs[f, 0, :3] = num, visits-before, saved-skipped
    return jobs, dict(certified_pairs=certified, fallback_pairs=fallback, jz_visits=visits-saved,
                      jz_saved=saved, max_jobs=int(jobs[:, 0, 0].max()))


def radial_plan(ranges, edges, rec):
    """One int4 per half-warp. Offsets address the original folded tables."""
    group, lo, hi, _ = ranges.T
    require(len(ranges) <= np.iinfo(np.int32).max//8 and len(rec) <= np.iinfo(np.int32).max//60
            and np.all((lo >= 0) & (lo < hi) & (hi <= len(edges)) & (hi-lo <= 2))
            and np.array_equal(lo[1:], hi[:-1]) and len(edges) == len(rec)
            and (len(rec) == 0 or (len(lo) and lo[0] == 0 and hi[-1] == len(rec))), "chunk coverage")
    # Invalid second halves duplicate a safe address but have no validity bit.
    pos = np.column_stack((lo, hi-1))
    i, j, e, pf = edges[pos].transpose(2, 0, 1)
    require(np.all((i >= 0) & (i < 12) & (j >= 0) & (j < 12) & (pf >= 0) & (pf < 4)
                   & (e >= 0) & (e < len(rec))) and np.all(rec[e, 1] == group[:, None]),
            "invalid radial operator")
    valid = np.arange(2) < (hi-lo)[:, None]
    self_only = (i == j).all(axis=1)
    flags = i | (j << 4) | (pf << 8) | (valid.astype(np.int32) << 10) | (self_only[:, None].astype(np.int32) << 11)
    out = np.empty((len(ranges), 2, 4), np.int32)
    out[:, :, 0], out[:, :, 1] = group[:, None], flags
    out[:, :, 2], out[:, :, 3] = 60*e, 9*e
    return out, dict(self_double=int((self_only & valid[:, 1]).sum()),
                     self_single=int((self_only & ~valid[:, 1]).sum()))


def radial_slots(plan, work_meta):
    """Map each folded record to its own 32-float endpoint in frame-local work order."""
    base, count = work_meta.T
    require(count.sum() == len(plan) and count.max() <= A08_RAD_TILES*8, "radial slot coverage")
    local = np.arange(len(plan), dtype=np.int32)-np.repeat(base, count)
    valid = (plan[:, :, 1] & 1024) != 0
    # B1 clears side one. B3 must always write side zero, including singletons.
    require(valid[:, 0].all(), "missing first radial endpoint")
    g, side = np.nonzero(valid)
    edge = plan[g, side, 3]//9
    require(np.array_equal(np.sort(edge), np.arange(len(g))), "radial slot permutation")
    # Low two bits select gamma, bit two marks a missing second endpoint.
    slot = np.empty(len(edge), np.int32)
    slot[edge] = ((2*local[g]+side)*8 + 4*(~valid[g, 1]) + ((plan[g, side, 1] >> 8) & 3))
    return slot


def endpoint_types(rows, types):
    """Pack T=2 center type and the number of four-endpoint projection warps."""
    degree = np.diff(rows[:, ::2], axis=1)
    require(degree.shape == types.shape and np.all((0 <= degree) & (degree <= 64)),
            "invalid A08 folded degree")
    active_ep_warps = (degree+3) >> 2
    return ((active_ep_warps << 1) | (types & 1)).astype(np.int32, copy=False)


def endpoint_plan(meta, rows, slot, coeff):
    """One aligned 640-word packet per type_off+i, including empty centers."""
    starts = rows[:, ::2]
    degree = np.diff(starts, axis=1)
    require(degree.size <= np.iinfo(np.int32).max//640 and np.all((0 <= degree) & (degree <= 64))
            and slot.dtype == np.int32 and coeff.dtype == np.float32 and coeff.shape == (len(slot), 9)
            and degree.sum() == len(slot), "invalid A08 endpoint coverage")
    # Transfer as words so padding (-1) and FP32 signed zeros survive unchanged.
    plan = np.zeros((*degree.shape, 640), np.int32)
    plan[..., :64] = -1
    f, i, e = np.nonzero(np.arange(64) < degree[..., None])
    edge = meta[f, 1]+starts[f, i]+e
    require(np.array_equal(edge, np.arange(len(slot))), "non-contiguous A08 endpoints")
    plan[f, i, e] = slot
    values = plan.view(np.float32)
    values[f, i, 64+e] = coeff[:, 0]
    values[..., 128:].reshape(*degree.shape, 64, 8)[f, i, e] = coeff[:, 1:]
    return plan


def _refine_small_geometry(frame, d, i, j, types):
    """Keep the pool's radius groups and CSR offsets, evaluate geometry in FP64.

    On small frames a sub-micro-unit force error can dominate the embedding
    gradient. Round the static coefficients once after folding each image set.
    """
    if not len(d):
        return
    n = len(types)
    d = np.asarray(d, np.float32).reshape(-1, 3)
    r, c, k, p, kd = v6.coefficients(d.astype(np.float64))
    a2 = c[:, 0]**2
    div = np.zeros((n, 2), np.float64)
    np.add.at(div, i, np.column_stack((a2, a2*a2)))
    frame.div[:] = np.sqrt(div+.25)

    # Recover each raw image's slot even for a missing reverse or repeated
    # image. Reverse directions sum in matching order, without sharing values.
    keys = frame.grp_r
    order = np.argsort(keys)
    radius = np.sqrt((d*d).sum(axis=1)+np.float32(1.e-14))
    g = order[np.searchsorted(keys[order], radius)]
    require(np.array_equal(keys[g], radius), "invalid small-frame radius group")
    center = np.repeat(np.arange(n), np.diff(frame.rows[::2]))
    neighbor, group = frame.rec[:, :2].T
    packed = (center*n+neighbor)*len(keys)+group
    perm = np.argsort(packed)
    wanted = (i.astype(np.int64)*n+j)*len(keys)+g
    slot = perm[np.searchsorted(packed[perm], wanted)]
    require(np.array_equal(packed[slot], wanted), "invalid folded image map")
    x, y, z = np.where((i > j)[:, None], -d, d).T
    image = np.lexsort((z, y, x, slot))
    for dst, src in ((frame.C, c), (frame.K, k), (frame.P, p), (frame.KD, kd)):
        total = np.zeros(dst.shape, np.float64)
        np.add.at(total, slot[image], src[image])
        dst[:] = total
    cs = np.zeros(frame.cs.shape, np.float64)
    np.add.at(cs, (center, types[neighbor]), frame.C)
    frame.cs[:] = cs
    # A key can represent several original lengths. Use their FP64 mean
    # for the one shared jet, retaining the same group IDs and tape pitch.
    frame.grp_r[:] = np.bincount(g, weights=r)/np.bincount(g)


def folded_frame(d, i, j, types, T, pool_r):
    """Give a genuinely one-sided edge a zero reverse slot for the folded B2 gather."""
    try:
        return v6.static_frame(d, i, j, types, T, pool_r=pool_r)
    except ValueError as exc:
        if str(exc) != "unpaired directed records":
            raise

    # The compact pool normally supplies both orientations. A directed input
    # may also lack a reverse radius key. Keep its raw B4 tables unchanged.
    d = np.asarray(d, np.float32)
    r, coeff, *_ = v6.coefficients(d)
    keys = {(a, b, radius): k for k, (a, b, radius) in enumerate(zip(i, j, r))}
    missing = [k for (a, b, radius), k in keys.items() if (b, a, radius) not in keys]
    f = v6.static_frame(np.vstack((d, -d[missing])), np.r_[i, j[missing]], np.r_[j, i[missing]],
                        types, T, pool_r=pool_r)
    rows = np.repeat(np.arange(len(types)*T), np.diff(f.rows))
    radius = f.grp_r[f.rec[:, 1]]
    empty = [key not in keys for key in zip(rows//T, f.rec[:, 0], radius)]
    for table in (f.C, f.K, f.P, f.KD):
        table[empty] = 0
    sums = np.zeros((len(types)*T, 9), np.float64)
    np.add.at(sums, rows, f.C)
    f.cs[:] = sums.reshape(f.cs.shape)
    a2 = coeff[:, 0] * coeff[:, 0]
    f.div.fill(0)
    np.add.at(f.div, i, np.column_stack((a2, a2*a2)))
    np.sqrt(f.div + np.float32(.25), out=f.div)
    return f


def raw_capacity(rows, T, raw_cap=None):
    """Validate absolute raw CSR spans independently of the folded CenterPlan."""
    require(rows.dtype == np.int32 and rows.ndim in (1, 2) and 1 <= T <= 3
            and rows.shape[-1] > 1 and (rows.shape[-1]-1) % T == 0
            and np.all(rows >= 0) and np.all(np.diff(rows, axis=-1) >= 0), "invalid raw CSR")
    degree = int(np.diff(rows[..., ::T], axis=-1).max(initial=0))
    cap = max(32, (degree+31)//32*32)
    require(cap <= np.iinfo(np.int32).max and (raw_cap is None or cap == raw_cap)
            and degree <= cap, "raw degree overflow or incorrect raw cap")
    return degree, cap


def raw_frame(d, i, j, types, T, radii, base=0, *, allow_directed=False):
    """Absolute raw CSR and direct B4 tables in the folded operator's radius order."""
    d = np.asarray(d, np.float32).reshape(-1, 3)
    i, j, types = (np.asarray(x, np.int32) for x in (i, j, types))
    n, ne = len(types), len(d)
    require(0 < n <= MAX_N and 1 <= T <= 3 and np.all((0 <= types) & (types < T))
            and i.shape == j.shape == (ne,) and np.all((i >= 0) & (i < n) & (j >= 0) & (j < n))
            and 0 <= base <= np.iinfo(np.int32).max-ne-128, "invalid raw edge bounds")
    require(radii.dtype == np.float32 and len(radii) <= 1 << 22 and np.isfinite(d).all()
            and radii.shape == (len(radii),), "invalid raw geometry")
    r = np.sqrt((d*d).sum(1)+np.float32(1e-14))
    perm = np.argsort(radii)
    bits, inv = np.unique(r.view(np.uint32), return_inverse=True)
    require(np.array_equal(bits, radii[perm].view(np.uint32)) and np.isfinite(r).all(),
            "raw radius bits disagree with JET16")
    # Match v6's stable pre-permutation CSR order.
    inv = inv.reshape(-1)
    order = np.lexsort((inv, j, types[j], i))
    g = perm[inv[order]].astype(np.int32)
    i, j, d = i[order], j[order], d[order]
    tj = types[j]
    rows = np.empty(n*T+1, np.int32)
    rows[0] = base
    rows[1:] = base+np.bincount(i*T+tj, minlength=n*T).cumsum()

    inv_r = np.float32(1)/radii
    h = np.clip((6-radii)/6, 0, 1)
    t = 1-h
    h2, t2 = h*h, t*t
    a = (h2*h2)*(1+t*(4+t*(10+t*(20+35*t))))
    ap = np.float32(-280/6)*(h2*h)*(t2*t2)
    env = np.column_stack((a, ap, (a*a)*inv_r, (2*a)*ap))
    ev = np.empty((ne, 4), np.float32)
    ev[:, :3] = d*inv_r[g, None]
    ev.view(np.uint32)[:, 3] = j | (tj << 8) | (g.astype(np.uint32) << 10)

    # Sort each orientation by the same canonical vector, including repeats.
    # A set comparison would lose multiplicity on periodic cells.
    def oriented(mask, sign):
        idx = np.flatnonzero(mask)
        x, y, z = (d[idx]*sign).T
        p, q = (i, j) if sign > 0 else (j, i)
        return idx[np.lexsort((z, y, x, q[idx], p[idx], g[idx]))]

    fwd, rev = oriented(i < j, 1), oriented(i > j, -1)
    certified = (len(fwd) == len(rev) and np.array_equal(i[fwd], j[rev])
                 and np.array_equal(j[fwd], i[rev]) and np.array_equal(g[fwd], g[rev])
                 and np.array_equal(d[fwd], -d[rev]))
    # A directed B4 row needs no reverse. Only a fully certified split
    # can use the frame-local reverse indices for the B2 gather.
    require(certified or allow_directed, "unpaired raw displacement")
    if certified:
        edge = np.arange(ne, dtype=np.int32)
        twin = edge.copy()
        twin[fwd], twin[rev] = rev, fwd
        require(np.array_equal(twin[twin], edge) and np.array_equal(i[twin], j)
                and np.array_equal(twin == edge, i == j), "invalid reciprocal incidence")
        self_idx = np.flatnonzero(i == j)
        ids = np.concatenate((fwd, self_idx[np.argsort(g[self_idx], kind="stable")]))
    else:
        twin = np.full(ne, -1, np.int32)
        ids = np.argsort(g, kind="stable")
    group = g[ids]
    pair = types[i]*T+tj
    flags = pair[ids].copy()
    flags[i[ids] == j[ids]] |= SELF_IMAGE
    if certified:
        flags[:len(fwd)] |= CERTIFIED | (pair[rev] << 4)
    direction = np.empty((len(ids), 4), np.float32)
    direction[:, :3] = ev[ids, :3]
    direction[:, 3] = radii[group]
    environment = env[group]
    metadata = np.column_stack((group, i[ids], j[ids], flags)).astype(np.int32, copy=False)
    require(len(ids) >= len(radii) and env.dtype == np.float32 and np.isfinite(env).all()
            and np.isfinite(direction).all(), "invalid radial envelope")
    return dict(U_ROWS=rows, U_EDGE_VEC=ev, U_GRP_ENV=env, U_REV=twin,
                DIRECTION=direction, ENVIRONMENT=environment, METADATA=metadata)


def select_geometry(mode, n, types, slices, planned, raw_cap, certified, mean_deg,
                    raw_tiles, folded_tiles):
    """Select a single safe geometry for every capture, replay and probe."""
    require(mode in ("auto", "ctrl", "twinplan", "oct8", "oct8_twinplan"),
            "DPA_TRAIN_V7_GEO must be auto, ctrl, twinplan, oct8 or oct8_twinplan")
    if slices != 8 or n <= 16 or mode == "ctrl":
        return False, False
    twin = (mode in ("auto", "twinplan", "oct8_twinplan") and types in (2, 3)
            and raw_tiles <= int(folded_tiles*1.15))
    oct8 = (mode in ("auto", "oct8", "oct8_twinplan") and planned and raw_cap in (64, 96)
            and certified and mean_deg >= 24.0)
    return twin, oct8


def aligned_words(torch, device, size):
    buf = torch.empty((size+31,), dtype=torch.int32, device=device)
    start = (-buf.data_ptr() % 128)//4
    result = buf[start:start+size]
    require(result.data_ptr() % 128 == 0, "misaligned record buffer")
    return result


def select_v11(op, n, types):
    """Use the whole pool to select one safe graph, including diagnostic frames."""
    enabled = os.environ.get("DPA4C_TRAIN_V7_USE_V11", os.environ.get("DPA_TRAIN_V11", "1"))
    if enabled.strip().lower() in ("0", "false", "off", "no"):
        return None
    if (types == 2 and n <= A08_PAD and op.use_a08_jac and op.use_a08_rad_split
            and op.work_tiles <= A08_RAD_TILES and op.max_deg <= 64
            and op.max_records <= 2*8*op.work_tiles):
        return "A08"
    if op.planned and op.use_twinplan and n > 16:
        if (types == 3 and op.use_oct8 and op.cap == 96 and op.raw_deg > 64
                and op.work_tiles <= 2*W24_RAD_CAP):
            return "A01"
        if (types == 2 and not op.use_oct8 and op.cap == 32 and op.work_tiles < 384
                and ((op.max_records+32) & ~31) <= 65535):
            return "G06"
    return None


class V7StaticOperator:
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
        max_groups_per_frame = int(fm[:, 3].max())
        chunk_limit = 2 if N <= 16 else 8
        rg = vp.grp_r.cpu().numpy()
        counts = pool.row_ptr[:, -1].cpu().numpy()
        total = int(counts.sum(dtype=np.int64))
        if max(total*4, len(rg)*4) > np.iinfo(np.int32).max:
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
        mode = os.environ.get("DPA_TRAIN_V7_GEO", "auto").strip().lower() or "auto"
        slices = select_route(N, 0)[0]
        # The two raw layouts have independent indices. Raw B3 shares the
        # octet force tables, while folded B3 reads KP.
        raw = {}
        if N > 16 and slices == 8 and mode != "ctrl":
            raw = dict(U_ROWS=np.empty_like(rows), U_EDGE_VEC=np.empty((total, 4), np.float32),
                       U_GRP_ENV=np.empty((len(rg), 4), np.float32), U_REV=np.empty(total, np.int32),
                       DIRECTION=np.empty((total, 4), np.float32), ENVIRONMENT=np.empty((total, 4), np.float32),
                       METADATA=np.empty((total, 4), np.int32))
        work_meta = np.empty((F, 2), np.int32)
        raw_work = np.zeros_like(work_meta)
        raw_base = tasks = frames_seen = 0
        ranges = []
        chunks = verified_twins = max_mult = 0
        self.max_deg = 0
        base = go = 0
        self.max_records = 1
        for sid, sys in enumerate(dataset.train_systems):
            ty = sys.atype_act.cpu().numpy()
            vec, src, dst = (a.cpu().numpy() for a in (sys.vec, sys.src, sys.dst))
            for local in range(sys.nf):
                f = pool.sys_frame_offsets[sid] + local
                ne, ng = int(counts[f]), int(fm[f, 3])
                if f != frames_seen or go != fm[f, 2]:
                    raise ValueError("merged radius offset mismatch")
                d, i, j = vec[local, :ne], dst[local, :ne], src[local, :ne]
                frame = folded_frame(d, i, j, ty, T, rg[go:go+ng])
                if N <= A08_PAD and T == 2:
                    _refine_small_geometry(frame, d, i, j, ty)
                frames_seen += 1
                if raw:
                    data = raw_frame(d, i, j, ty, T, frame.grp_r, raw_base, allow_directed=True)
                    raw["U_ROWS"][f].fill(raw_base+ne)
                    raw["U_ROWS"][f, :len(frame.rows)] = data["U_ROWS"]
                    for key in ("U_EDGE_VEC", "U_REV"):
                        raw[key][raw_base:raw_base+ne] = data[key]
                    raw["U_GRP_ENV"][go:go+ng] = data["U_GRP_ENV"]
                    count = len(data["METADATA"])
                    raw_work[f] = tasks, count
                    for key in ("DIRECTION", "ENVIRONMENT", "METADATA"):
                        raw[key][tasks:tasks+count] = data[key]
                    tasks += count
                raw_base += ne
                nr = len(frame.rec)
                if (base+nr)*60 > np.iinfo(np.int32).max:
                    raise OverflowError("32-bit folded coefficient index overflow")
                if base+nr > len(rec):
                    # At most one zero reverse slot per raw edge.
                    rec, grp_edge, C, kp = (np.concatenate((a, np.empty_like(a)))
                                            for a in (rec, grp_edge, C, kp))
                rows[f].fill(nr)
                rows[f, :len(frame.rows)] = frame.rows
                meta[f] = sys.nat, base, go, ng
                sl = slice(base, base + nr)
                rec[sl], C[sl] = frame.rec, frame.C
                grp_edge[sl] = v6.pack_group_edges(frame, ty, T, base)
                kp[sl, :27] = frame.K.reshape(nr, 27)
                kp[sl, 27:54] = frame.P.reshape(nr, 27)
                kp[sl, 54:] = frame.KD.reshape(nr, 6)
                require(np.isfinite(kp[sl]).all(), "nonfinite geometry")
                div[f, :sys.nat], cs[f, :sys.nat] = frame.div, frame.cs
                grp_r[go:go+ng] = frame.grp_r
                self.max_deg = max(self.max_deg, int(np.diff(frame.rows[::T]).max(initial=0)))
                max_mult = max(max_mult, int(np.diff(frame.grp_ptr).max(initial=0)))
                group = frame_ranges(frame.grp_ptr, grp_edge[sl], frame.rec, frame.C, kp[sl], base)
                verified_twins += int(np.count_nonzero(group[:, 3] >= 0))
                work = straggler_split(group, chunk_limit)
                work_meta[f] = chunks, len(work)
                chunks += len(work)
                ranges.append(work)
                self.max_records = max(self.max_records, nr)
                base += nr
                go += ng
        if frames_seen != F or raw_base != total or go != len(rg):
            raise ValueError("incomplete merged radius table")
        self.max_tiles = max(1, (max_groups_per_frame + 7) // 8)
        self.route = select_route(N, self.max_deg)
        self.planned = self.max_deg <= 96 and slices == 8
        self.raw_deg, self.raw_cap = raw_capacity(raw["U_ROWS"], T) if raw else (0, 0)
        flags = raw["METADATA"][:tasks, 3] if raw else np.empty(0, np.int32)
        self.certified = bool(raw) and bool(np.all((flags & (CERTIFIED | SELF_IMAGE)) != 0))
        # One reciprocal pair per real atom counts once. Self images need no B1 force.
        raw_twins = int(np.count_nonzero(flags & CERTIFIED))
        self.mean_deg = raw_twins / int(meta[:, 0].sum())
        folded_tiles = max(1, (int(work_meta[:, 1].max())+7)//8)
        raw_tiles = max(1, (int(raw_work[:, 1].max())+7)//8)
        self.use_twinplan, self.use_oct8 = select_geometry(
            mode, N, T, slices, self.planned, self.raw_cap, self.certified, self.mean_deg,
            raw_tiles, folded_tiles)
        self.pitch = (int(counts.max())+31)//32*32 if self.use_oct8 else 0
        self.work_tiles = raw_tiles if self.use_twinplan else folded_tiles
        if max(self.max_tiles*1024, self.work_tiles*992, chunks*4) > np.iinfo(np.int32).max:
            raise OverflowError("32-bit radius index overflow")
        work = np.concatenate(ranges)
        self.stats = dict(groups=go, chunks=chunks, verified_twins=verified_twins, max_mult=max_mult,
                          chunk_limit=chunk_limit, max_chunk=int((work[:, 2]-work[:, 1]).max(initial=0)),
                          max_deg=self.max_deg, raw_deg=self.raw_deg, raw_cap=self.raw_cap, pitch=self.pitch,
                          raw_twins=raw_twins, raw_chunks=tasks, certified=self.certified, mean_deg=self.mean_deg,
                          folded_tiles=folded_tiles, raw_tiles=raw_tiles, geo=mode,
                          use_twinplan=self.use_twinplan, use_oct8=self.use_oct8)
        require(np.isfinite(C[:base]).all(), "nonfinite geometry")
        tiles = pack_tile16(rows, rec[:base], C[:base], T)
        arrays = dict(META=meta, ROWS=rows, REC=rec[:base], KP=kp[:base], DIV=div, CS=cs,
                      GRP_R=grp_r, **tiles)
        if self.use_twinplan:
            work_meta = raw_work
            for key in ("DIRECTION", "ENVIRONMENT", "METADATA"):
                arrays[key] = raw[key][:tasks]
        else:
            arrays.update(C=C[:base], GRP_EDGE=grp_edge[:base], RANGE=work)
        if self.use_oct8:
            for key in ("U_ROWS", "U_EDGE_VEC", "U_GRP_ENV", "U_REV"):
                arrays[key] = raw[key]
            u_rows, ev_f, env_f = raw["U_ROWS"], raw["U_EDGE_VEC"], raw["U_GRP_ENV"]
            env_edge = np.empty_like(ev_f)
            for fid in range(F):
                u0, u1 = int(u_rows[fid, 0]), int(u_rows[fid, -1])
                if u1 > u0:
                    grp_base = int(meta[fid, 2])
                    groups = ev_f[u0:u1, 3].view(np.uint32) >> 10
                    env_edge[u0:u1] = env_f[grp_base + groups]
            arrays["ENV_EDGE"] = env_edge
        arrays["WORK_META"] = work_meta
        self.record_inputs = (meta, work_meta, pool.energy.cpu().numpy())
        # Folded moment tiles and raw force rows have independent capacities.
        self.cap = select_cap(slices, self.max_deg)
        self.use_a08_jac = False
        self.max_pairs = 0
        if self.planned:
            types = pool.atype_act.cpu().numpy()
            # One launch shape covers every frame, including arbitrary GRAD_ONLY probes.
            if (N <= A08_PAD and T == 2 and self.cap <= 64
                    and os.environ.get("DPA_TRAIN_V8_A08_JAC", "1") != "0"):
                jac, census = pair_plan(meta, rows, rec[:base], kp[:base], types)
                self.max_pairs = census["max_pairs"]
                self.stats.update(census)
                if self.max_pairs <= A08_MAX_PAIRS:
                    self.cap = 64
                    arrays.update(jac)
                    self.use_a08_jac = True
            direct = (self.use_twinplan and not self.use_oct8 and self.cap == 32
                      and T == 2 and self.work_tiles < 384)
            arrays["PLAN"] = center_plan(meta, rows, tiles["TILE_PTR"], rec[:base], types, self.cap,
                                         direct=direct)
            if direct and not base:
                # G06 may prefetch record zero even for a degree-zero center.
                arrays["KP"] = np.zeros((1, 60), np.float32)
        # One capture covers the whole pool. A larger frame keeps the J_Z
        # optimization but selects the original whole radial reverse for all steps.
        self.use_a08_rad_split = self.use_a08_jac and self.work_tiles <= A08_RAD_TILES
        self.v11_route = select_v11(self, N, T)
        self.nat_plane = self.edge_plane = self.pub_tiles = 0
        self.pub_meta = None
        if self.v11_route in ("A01", "G06"):
            tables, stats = jet_destinations(meta, rows, rec[:base], arrays["PLAN"], raw, self.use_oct8)
            if self.v11_route == "G06":
                headers, self.pub_meta, self.pub_tiles = flat_publications(meta, grp_r, tables, stats["edge_plane"])
                if headers is None:
                    # Keep PLAN and the radius-indexed v10.4 graph for the whole pool.
                    self.v11_route = None
                else:
                    arrays["PUBLICATION"] = headers
                    stats.update(publications=len(headers), extra_pairs=len(headers)-go, pub_tiles=self.pub_tiles,
                                 jet_table_bytes=headers.nbytes)
                    if (T == 2 and self.cap == 32 and 0 < N <= MAX_N
                            and 0 <= self.max_records < stats["edge_plane"] <= 65535
                            and stats["edge_plane"] % 32 == 0
                            and "METADATA" in arrays and "DIRECTION" in arrays and "ENVIRONMENT" in arrays
                            and os.environ.get("DPA4C_V18_G06_AG5", "1") != "0"
                            and os.environ.get("DPA4C_V19_G06_3L", "1") != "0"):
                        as5 = as5_g06_tables(arrays["PLAN"], meta, self.pub_meta, headers,
                                             types, cs, div, stats["edge_plane"])
                        ep3l = (g06_3l_endpoint_tables(meta, work_meta, arrays["METADATA"],
                                                       arrays["DIRECTION"], arrays["ENVIRONMENT"], types)
                                if as5 is not None else None)
                        if as5 is not None and ep3l is not None:
                            arrays["AS5_INCIDENCE"], arrays["AS5_CENTERS"] = as5
                            arrays["EP_PLAN"], arrays["EP_TYPE"], max_ep_deg = ep3l
                            stats["as5_g06_bytes"] = int(as5[0].nbytes + as5[1].nbytes)
                            stats["g06_3l_ep_bytes"] = int(ep3l[0].nbytes + ep3l[1].nbytes)
                            stats["g06_3l_max_ep_deg"] = int(max_ep_deg)
            else:
                # Keep the original indices for v16, prefixes and gradient probes.
                arrays.update(tables)
                compact = a01_center_tables(arrays["PLAN"], raw, types, div, cs)
                if compact is not None:
                    headers, spans, count = flat_publications(
                        meta, grp_r, tables, stats["edge_plane"], max_tiles=2*W24_RAD_CAP)
                    if headers is not None and count >= self.max_tiles:
                        # A08's native slots are unused on the three-type route.
                        arrays["NAT_ROWS"], arrays["NAT_PAIR"] = compact
                        arrays["PUBLICATION"] = headers
                        self.pub_meta, self.pub_tiles = spans, count
                        stats.update(a01_compact=True, publications=len(headers), pub_tiles=count,
                                     a01_plan_bytes=sum(x.nbytes for x in compact)+headers.nbytes)
            if self.v11_route:
                self.edge_plane = stats["edge_plane"]
                self.stats.update(stats)
        self.max_jobs = 0
        if self.use_a08_rad_split:
            # Each ordered pair owns a separate 128-lane group in B1.
            self.max_jobs = self.max_pairs
            arrays["RAD_PLAN"], stats = radial_plan(work, grp_edge[:base], rec[:base])
            if self.v11_route == "A08":
                slots = radial_slots(arrays["RAD_PLAN"], work_meta)
                arrays["EP_PLAN"] = endpoint_plan(meta, rows, slots, arrays["C"])
                arrays["EP_TYPE"] = endpoint_types(rows, types)
                arrays["PUBLICATION"] = factor_publications(meta, work_meta, arrays["RAD_PLAN"], grp_r)
                self.nat_plane, peak = native_jet(meta, rows, arrays)
                stats.update(max_species_deg=peak, nat_plane=self.nat_plane, jet_nat_bytes=64*self.nat_plane)
                stats.update(active_ep_warps=int((arrays["EP_TYPE"] >> 1).sum()), publications=len(work))
                if T == 2 and 0 < N <= A08_PAD and os.environ.get("DPA4C_V17_A08_AG4", "1") != "0":
                    as4_inc = as4_incidence_layout(
                        arrays["EFF_PLAN"].reshape(-1, N, 24),
                        arrays["PAIR_ROWS"].reshape(-1, 13, 4),
                        arrays["PAIR"].reshape(-1, 4),
                    )
                    if as4_inc is not None:
                        arrays["AS4_INCIDENCE"] = as4_inc
                        stats["as4_incidence_bytes"] = int(as4_inc.nbytes)
                        if (self.nat_plane == 2 * A08_PAD * 64 + 32
                                and 0 < self.work_tiles <= A08_RAD_TILES
                                and 0 <= self.max_deg <= 64
                                and 0 <= self.max_records <= 16 * self.work_tiles
                                and 0 <= self.max_jobs <= A08_MAX_PAIRS
                                and os.environ.get("DPA4C_V18_A08_AL3", "1") != "0"):
                            al3 = al3_a08_link(arrays, types, len(meta), N, work_meta)
                            if al3 is not None:
                                arrays["AL3_LINK"] = al3
                                stats["al3_link_bytes"] = int(al3.nbytes)
            self.stats.update(stats)
        elif self.use_a08_jac:
            arrays["HALF_JOBS"], stats = half_jobs(arrays["PAIR_ROWS"], arrays["PAIR"], rec[:base], kp[:base])
            self.max_jobs = stats["max_jobs"]
            self.stats.update(stats)
        self.stats.update(use_a08_jac=self.use_a08_jac, max_pairs=self.max_pairs, max_jobs=self.max_jobs,
                          use_a08_rad_split=self.use_a08_rad_split, companion_ctas=(self.max_jobs+5)//6,
                          v11_route=self.v11_route, b1_factor_ctas=0,
                          radial_ctas=A08_RAD_COMPANIONS if self.use_a08_rad_split else 0)
        # Only B1R + B2S + B3R + B4T omit KP together. Keep host KP through
        # certification and all fallback decisions. Unused slots bind STEP.
        if self.use_oct8 and self.cap == 96 and not self.use_a08_jac and self.use_twinplan:
            require(self.certified and self.planned, "uncertified raw geometry")
            del arrays["KP"], kp
        self.buffers = {key: torch.from_numpy(a).to(dataset.device).contiguous()
                        for key, a in arrays.items()}
        # The two-type native jet and three-type compact plans are disjoint.
        # Preserve C_TILE for prefixes, diagnostics and the general route.
        if self.stats.get("a01_compact") and not self.nat_plane:
            coeff = self.buffers["C_TILE"]
            if 0 < coeff.numel() <= np.iinfo(np.int32).max:
                try:
                    edge_rows = coeff.transpose(1, 2).contiguous()
                except torch.OutOfMemoryError:
                    # A missing optional table selects the general graph.
                    pass
                else:
                    self.buffers["JET_NAT"] = edge_rows
                    self.stats["a01_plan_bytes"] += edge_rows.numel()*edge_rows.element_size()
        self.buffers.update(TYPE=pool.atype_act, LABEL_E=pool.energy, LABEL_F=pool.force)


class V7TrainAdapter(v6.V6TrainAdapter):
    """Hold stable device addresses across graph replays and optimizer exports."""

    def __init__(self, dataset, state, optimizer, trn_sys_ids, trn_frame_ids_list,
                 pref_e_sched, pref_f_sched, use_musa_graph, multi_step_k, *, bin_dir=None):
        import torch
        self.dataset, self.state, self.optimizer = dataset, state, optimizer
        dev = self.device = dataset.device
        if not is_v7_eligible(dataset, optimizer, enable_ema=False):
            raise ValueError("unsupported v7 geometry or optimizer")
        if tuple(state.unique_type_ids) != tuple(dataset.unique_type_ids):
            raise ValueError("model and dataset type maps disagree")
        pool = dataset.merged_trn_pool
        N, T = self.N, self.T = int(pool.n_pad), int(dataset.t_act)
        self.n_global_types = int(optimizer.views["type_emb"].shape[0])
        v6._parameter_offsets(optimizer)  # Validates all 17 contiguous families.
        steps = len(trn_sys_ids)
        if (steps != optimizer.max_step or not 1 <= steps <= np.iinfo(np.int32).max // 4
                or len(pref_e_sched) != steps or len(pref_f_sched) != steps):
            raise ValueError("optimizer, frame and loss schedules must cover the same steps")
        frames = v6._frame_schedule(pool, trn_sys_ids, trn_frame_ids_list)
        self._trace = os.environ.get("DPA_TRAIN_FORENSIC_TRACE") == "1"
        self.op = op = V7StaticOperator(dataset)
        if self._trace:
            kp = op.buffers.get("KP")
            trace_marker(4, event="operator", kp_bytes=0 if kp is None else kp.numel()*kp.element_size(),
                         certified=op.certified, oct8=op.use_oct8, twinplan=op.use_twinplan,
                         cap=op.cap, jac=op.use_a08_jac)
        self.bin_dir = _artifact_dir() if bin_dir is None else Path(bin_dir).resolve()
        self.abi = ABI
        self._load_driver()
        self.b1_s, self.b3_s, self.b2_threads = op.route
        self.planned = op.planned
        self.cap = op.cap
        self.use_oct8, self.use_twinplan = op.use_oct8, op.use_twinplan
        self.use_a08_jac = op.use_a08_jac
        self.use_a08_rad_split = op.use_a08_rad_split
        self.v11_route = op.v11_route
        self.v11_minor = int(os.environ.get("DPA4C_V11_MINOR", "11"))
        if self.use_oct8 and (
            os.environ.get("DPA4C_V18_A01_AG", "1") == "0"
            or os.environ.get("DPA4C_V18_A01_V8", "1") == "0"
            or os.environ.get("DPA4C_V19_A01_FMMA", "1") == "0"
        ):
            self.v11_minor = min(self.v11_minor, 9)
        if self.use_a08_jac:
            self.b2_mode, self.b2_threads = "jac", 768
        elif self.use_oct8:
            self.b2_mode, self.b2_threads = "single", 3*op.raw_cap
        elif self.planned:
            self.b2_mode = "axis3" if self.cap == 32 else "plan"
        else:
            self.b2_mode = "axis3" if N <= 16 or op.max_deg <= 64 else "w128"
        self.owner_count = 65 if (self.b1_s == 8 and self.b3_s == 8 and N <= 16) else 116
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

        require(8*self.n_global_types+28857 == optimizer.flat_p.numel() <= BANK_STRIDE,
                "invalid Adam bank span")
        b = self.buffers = dict(op.buffers)
        # The sentinel is for the optimizer API. Native overrun repeats the last real step.
        records = self.compile_records(frames[:-1], sched[:-1].cpu().numpy(), minimum=10000)
        self.record_limit = len(records)-1
        b["RECORDS"] = aligned_words(torch, dev, len(records)*32).reshape(-1, 32)
        b["RECORDS"].copy_(torch.from_numpy(records.view(np.int32).reshape(-1, 32)))
        self._probe_row = aligned_words(torch, dev, 32)
        b.update(BANK=empty(2, dt=i32), SNAP=aligned_words(torch, dev, 32),
                 TYPE_IDS=tensor(dataset.unique_type_ids), MEAN=state.mean, INVS=state.inv_std,
                 BIAS=empty(T, dt=f64), STEP=empty(1, dt=i32), BAD=empty(1, dt=i32),
                 COMMITTED_STEPS=empty(1, dt=i32), STATUS=empty(NSTATUS, dt=i32),
                 FRAMES=tensor(frames), SCHED=sched, GRAD=torch.empty_like(optimizer.flat_p))
        plane = op.max_tiles*8
        if self.five_node:
            # All benchmark arms share these addresses, including the six-node
            # control. B1J derives each aligned span from JET16 and plane.
            pairs = max(1, op.max_pairs)
            jz = (16+128)*plane
            eff = jz+120*A08_MAX_PAIRS
            fact = (eff+126*A08_MAX_PAIRS+31) & ~31
            buf = empty(fact+op.work_tiles*8*A08_FACTORS)
            b["JET16"] = buf[:16*plane].reshape(4, plane, 4)
            b["RAD_TAPE"] = buf[16*plane:jz].reshape(plane, 128)
            b["J_Z"] = buf[jz:jz+120*pairs].reshape(pairs, 3, 40)
            b["EFF_JAC"] = buf[eff:eff+126*pairs].reshape(pairs, 3, 42)
            # Each field is a contiguous vector of four work rows.
            b["RAD_FACT"] = buf[fact:].reshape(op.work_tiles*2, A08_FACTORS, 4)
        else:
            if op.edge_plane:
                require(op.edge_plane >= plane and self.use_twinplan, "short direct JET arena")
                b["JET_EDGE"] = empty(4, op.edge_plane, 4)
                b["JET16"] = b["JET_EDGE"].reshape(-1)[:16*plane].reshape(4, plane, 4)
                if self.use_oct8:
                    b["GRP_EDGE"], b["RANGE"] = b["JET_DST"], b["JET_OVF"]
            else:
                b["JET16"] = empty(4, plane, 4)
            b["RAD_TAPE"] = empty(plane, 128)
            # The A08 partial gradient slot is free on compact A01 pools.
            # Preserve the small tape for prefix, fallback and gradient calls.
            if (op.stats.get("a01_compact") and "JET_NAT" in b and not op.nat_plane
                    and 0 < plane <= np.iinfo(np.int32).max // 184):
                try:
                    b["PRAD_BASE"] = empty(plane, 184)
                except torch.OutOfMemoryError:
                    pass  # An unbound table selects the general graph.
                else:
                    if self.v11_route == "A01" and "PUBLICATION" in b:
                        self._a01_n_arr = np.ascontiguousarray(records["n_real"], dtype=np.int32)
                        self._a01_pub_arr = np.ascontiguousarray(
                            (records["pub_count"].astype(np.int64) + 7) // 8, dtype=np.int32
                        )
                        self._a01_wt16_arr = np.ascontiguousarray(
                            (records["work_count"].astype(np.int64) + 15) // 16, dtype=np.int32
                        )
        if self.five_node:
            ef = empty(20+3*N, dt=f64)
            b.update(PF=empty(T*T, 176), ATOM_E=ef[:N], ENERGY=ef[16:17],
                     GE=ef[18:19], FORCE=ef[20:20+3*N].reshape(N, 3),
                     PRAD=empty(op.work_tiles, 992), PF_STAGE=empty(T*T, 112))
        elif "EP_PLAN" in b and "EP_TYPE" in b and "AS5_INCIDENCE" in b and "AS5_CENTERS" in b:
            ef = empty(164+3*N, dt=f64)
            b.update(PF=empty(T*T, 176), ATOM_E=ef[:N], ENERGY=ef[160:161],
                     GE=ef[162:163], FORCE=ef[164:164+3*N].reshape(N, 3),
                     PRAD=empty(op.work_tiles, 992), PF_STAGE=empty(T*T, 112),
                     RAD_FACT=empty(op.work_tiles*2, A08_FACTORS, 4))
            b["PRAD_BASE"] = b["PRAD"]
            self._g06_n_arr = np.ascontiguousarray(records["n_real"], dtype=np.int32)
            self._g06_wt_arr = np.ascontiguousarray(records["work_tiles"], dtype=np.int32)
        else:
            b.update(PF=empty(T*T, 176), ATOM_E=empty(N, dt=f64),
                     ENERGY=empty(1, dt=f64), FORCE=empty(N, 3, dt=f64), GE=empty(1, dt=f64),
                     PRAD=empty(op.work_tiles, 992), PF_STAGE=empty(T*T, 112))
        if self.use_a08_rad_split:
            b["PRAD_BASE"] = torch.empty_like(b["PRAD"])
        if self.use_a08_jac and not self.five_node:
            b["J_Z"] = empty(max(1, op.max_pairs), 3, 40)
            b["EFF_JAC"] = empty(max(1, op.max_pairs), 3, 42)
        if not self.use_a08_jac:
            b["REC_F"] = empty(3, op.pitch) if self.use_oct8 else empty(op.max_records, 3)
        if "AS5_INCIDENCE" in b and "AS5_CENTERS" in b and op.edge_plane:
            b["AS5_MAIL"] = empty(2, op.edge_plane, 4)
        partials = empty(24+T*T*8, dt=f64)
        b["TE_CENTER"] = partials[:24].reshape(3, 8)
        b["PF_BETA"] = partials[24:].reshape(T*T, 8)
        arena = empty(MAX_N*sum(ATOM_PLANES.values())+1)
        start = 0
        for key, width in ATOM_PLANES.items():
            shape = {"Z": (N, T, 40), "FIT": (N, 20, 96), "PPF": (N, T, 16)}.get(key, (N, width))
            b[key] = arena[start:start+int(np.prod(shape))].reshape(shape)
            start += width*MAX_N
            if key == "FIT" and op.nat_plane:
                # JET16 abuts the live B3 tape. Use the unused end of the fixed
                # FIT reservation instead, preserving every v11.4 arena offset.
                words = 16*op.nat_plane
                require(words <= (MAX_N-N)*width, "native JET overlaps live FIT rows")
                b["JET_NAT"] = arena[start-words:start].reshape(4, op.nat_plane, 4)
        b["GE_FIT"] = arena[start:]
        for bank in "01":
            storage = empty(BANK_FLOATS)
            for j, key in enumerate("PMV"):
                pos = j*BANK_STRIDE
                b[key+bank] = storage[pos:pos+optimizer.flat_p.numel()]
            # PACK snapshots include the radial tail on every capture and restore.
            b["PACK"+bank] = storage[3*BANK_STRIDE:].reshape(1, -1)
            b["PACK_B1_"+bank] = b["PACK_B3_"+bank] = storage[3*BANK_STRIDE:RW0_PACK]
            b["RW0_PACK"+bank] = storage[RW0_PACK:]

        integers = set("TYPE_IDS BANK SNAP STEP BAD COMMITTED_STEPS RECORDS STATUS FRAMES META TYPE ROWS REC "
                       "WORK_META RANGE GRP_EDGE TILE_GRP TILE_PTR PLAN U_ROWS METADATA U_REV PAIR_ROWS PAIR "
                       "EFF_STATIC EFF_PLAN HALF_JOBS RAD_PLAN EP_PLAN JET_DST JET_OVF PUBLICATION EP_TYPE "
                       "NAT_PUB NAT_ROWS NAT_PAIR AS4_INCIDENCE AS5_INCIDENCE AS5_CENTERS AL3_LINK".split())
        doubles = set("BIAS LABEL_E LABEL_F ATOM_E ENERGY FORCE GE TE_CENTER PF_BETA".split())
        require(state.out_bias_act.dtype == f64, "invalid bias precision")
        for key, buf in b.items():
            expected = i32 if key in integers else f64 if key in doubles else f32
            if (buf.dtype != expected or not buf.is_contiguous() or buf.data_ptr() % 16
                    or buf.device != optimizer.flat_p.device):
                raise ValueError(f"incorrect device, dtype or alignment for {key}")
        self.can_canonicalize = (optimizer.flat_p.numel() == CANON_PARAMS and all(
            x.dtype == i32 and x.device == optimizer.flat_p.device and x.numel() == 1
            for x in (optimizer.step_idx_gpu, optimizer.nonfinite_flag_gpu)))
        bound = dict(b, FLAT_P=optimizer.flat_p, FLAT_M=optimizer.flat_m, FLAT_V=optimizer.flat_v,
                     STEP_IDX=optimizer.step_idx_gpu, NONFINITE=optimizer.nonfinite_flag_gpu)
        # Empty edge tables are unreachable. Bind a valid address even for an all-empty split.
        self.slots = np.asarray([
            (bound[key] if key in bound and bound[key].numel() else b["STEP"]).data_ptr() for key in SLOTS
        ], np.uint64)
        self.graph_1step = self.graph_multi = None
        self.multi_step_k = min(steps, max(1, int(multi_step_k))) if use_musa_graph else 1
        self.sync_from_optimizer()
        if self._trace:
            self.trace_banks(5, 0, event="loaded", abi=ABI, mubin_sha256=self.audit["sha256"][MUBIN],
                             schedule_sha256=trace_hash(frames, records))
        if use_musa_graph:
            self._capture_graphs()
            self._dirty = False

    @property
    def five_node(self):
        return self.v11_route == "A08"

    @property
    def use_a08_al3_backmix(self):
        return bool(
            self.v11_route == "A08"
            and self.v11_minor == 11
            and "AL3_LINK" in self.op.buffers
            and "AS4_INCIDENCE" in self.op.buffers
        )

    @property
    def use_a08_direct_c11(self):
        return bool(
            self.use_a08_al3_backmix
            and os.environ.get("DPA4C_A08_DIRECT_C11", "1") != "0"
        )

    @property
    def use_g06_3l(self):
        return bool(
            self.abi == ABI
            and self.v11_route == "G06"
            and self.v11_minor == 11
            and "AS5_INCIDENCE" in self.op.buffers
            and "AS5_CENTERS" in self.op.buffers
            and "EP_PLAN" in self.op.buffers
            and "EP_TYPE" in self.op.buffers
            and hasattr(self, "_g06_n_arr")
        )

    @property
    def use_g06_direct_c11(self):
        return bool(
            self.use_g06_3l
            and os.environ.get("DPA4C_V19_G06_DYN", "1") != "0"
        )

    @property
    def use_a01_lead(self):
        return bool(
            self.abi == ABI
            and self.v11_route == "A01"
            and self.v11_minor == 11
            and self.op.pitch >= 800
            and self.op.pub_tiles >= self.op.max_tiles
            and self.op.pub_tiles <= 2 * W24_RAD_CAP
            and "PUBLICATION" in self.buffers
            and "NAT_ROWS" in self.buffers
            and "NAT_PAIR" in self.buffers
            and "JET_NAT" in self.buffers
            and "PRAD_BASE" in self.buffers
        )

    @property
    def use_a01_fmma_backmix(self):
        return self.use_a01_lead

    @property
    def use_a01_direct_c11(self):
        return bool(
            self.use_a01_lead
            and hasattr(self, "_a01_n_arr")
            and os.environ.get("DPA4C_V19_A01_DYN", "0") == "1"
        )

    @property
    def use_direct_c11(self):
        return self.use_a08_direct_c11 or self.use_g06_direct_c11 or self.use_a01_direct_c11

    def _repack_fit_mirrors(self, *, force_fp32=False):
        import torch
        b, opt = self.buffers, self.optimizer
        use_a08_bm = self.use_a08_al3_backmix and not force_fp32
        use_fp16_bm = (self.use_g06_3l or self.use_a01_fmma_backmix) and not force_fp32
        for bank in "01":
            flat = b["P" + bank].detach().cpu().numpy().reshape(-1)
            views = {
                name: flat[start:end].reshape(tuple(shape))
                for name, (start, end), shape in zip(PARAMS, opt.offsets, opt.shapes)
                if name.startswith("fit_w")
            }
            packed = (
                pack_fit_weights_a08_backmix(views)
                if use_a08_bm
                else pack_fit_weights_g06_fmma_backmix(views)
                if use_fp16_bm
                else pack_fit_weights_v7(views, self.b1_s)
            )
            b["PACK_B1_" + bank].copy_(torch.from_numpy(packed).to(self.device))

    def set_v11_minor(self, minor):
        """Switch v11 minor on the same arena for zero-drift paired ABBA."""
        prev = (self.use_a08_al3_backmix, self.use_g06_3l, self.use_a01_fmma_backmix)
        self.v11_minor = int(minor)
        self.buffers["STATUS"].zero_()
        if (self.use_a08_al3_backmix, self.use_g06_3l, self.use_a01_fmma_backmix) != prev:
            self._repack_fit_mirrors()

    def compile_records(self, frames, sched, *, minimum=1):
        return compile_records(frames, sched, *self.op.record_inputs, self.N, self.T,
                               minimum=minimum, adaptive=self.v11_route == "A01", publications=self.op.pub_meta)

    def trace_banks(self, phase, expected_step, **fields):
        b = self.buffers
        bank, step, bad = self._status()
        require(not bad and step == expected_step and bank == (step & 1), "invalid forensic bank")
        trace_marker(phase, step=step, bank=bank,
                     pmv_sha256=trace_hash(*(b[k+str(bank)] for k in "PMV")),
                     banks_sha256=trace_hash(*(b[k] for k in v6.BANK_KEYS)), **fields)

    def frozen_control(self, bin_dir):
        """Pair a distinct 2836 module with exactly the same banks, schedule and scratch."""
        import copy
        control = copy.copy(self)
        control.bin_dir = Path(bin_dir).resolve()
        require(control.bin_dir != self.bin_dir and self.abi == ABI and not self._dirty,
                "expected a separate control binary and restored optimizer")
        control.abi = CONTROL_ABI
        control.can_canonicalize = False
        control.slots = self.slots[:56]
        control.use_a08_rad_split = False
        control.v11_route = None
        if self.v11_route == "A01":
            # The separate ABI 2836 module always consumes eight-row partials.
            import torch
            data = self.buffers["RECORDS"].cpu().numpy().copy()
            rows = data.view(STEP_DTYPE)
            rows["work_tiles"] = (rows["work_count"]+7)//8
            table = aligned_words(torch, self.device, data.size).reshape(-1, 32)
            table.copy_(torch.from_numpy(data))
            control.buffers = dict(self.buffers, RECORDS=table)
            control.slots = control.slots.copy()
            control.slots[SLOTS.index("RECORDS")] = table.data_ptr()
        control.graph_1step = control.graph_multi = None
        control._load_driver()
        return control

    def _load_driver(self):
        root = self.bin_dir
        self.audit = audit_artifacts(root, abi=self.abi)
        lib = self.lib = ct.CDLL(str(root / LAUNCHER))
        lib.dpa4c_v7_error.restype = ct.c_char_p
        lib.dpa4c_v7_init.argtypes = [ct.c_char_p, ct.c_int]
        lib.dpa4c_v7_launch.argtypes = [ct.c_void_p] + [ct.c_int]*(23 if self.abi == ABI else 19) + [ct.c_void_p]
        if self.abi == ABI:
            lib.dpa4c_v7_canonicalize.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p]
            lib.dpa4c_v7_launch_g06_3l_dyn.argtypes = [
                ct.c_void_p, ct.c_void_p, ct.c_void_p,
                ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                ct.c_void_p,
            ]
            lib.dpa4c_v7_launch_a01_5l_dyn.argtypes = [
                ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
                ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                ct.c_void_p,
            ]
        self._check(lib.dpa4c_v7_init(os.fsencode(root / MUBIN), self.abi))

    def _check(self, rc):
        if rc:
            raise RuntimeError(self.lib.dpa4c_v7_error().decode("utf-8", errors="replace"))

    def _enqueue(self, repeats, flags, first, end, offset, slots=None, limit=None):
        import torch
        stream = torch.musa.current_stream(self.device).musa_stream
        jobs = self.op.max_jobs if self.abi == ABI else self.op.max_pairs
        # The launcher selects the pitch and all three JET entries together.
        split = ((int(self.use_a08_rad_split), self.v11_minor if self.v11_route else 0, self.op.edge_plane,
                  self.op.pub_tiles)
                 if self.abi == ABI else ())
        self._check(self.lib.dpa4c_v7_launch(
            (self.slots if slots is None else slots).ctypes.data,
            self.N, self.T, self.op.max_tiles, offset, flags, self.n_global_types,
            first, end, repeats, self.b1_s, int(self.b2_mode == "axis3"), self.cap,
            self.op.work_tiles, int(self.planned),
            self.record_limit if limit is None else limit,
            self.op.raw_deg if self.use_oct8 else 0, self.op.pitch, int(self.use_twinplan),
            jobs if self.use_a08_jac else -1, *split, stream))

    def launch(self, repeats=1, *, flags=0, first=0, end=6, offset=0):
        """Launch eager steps or a diagnostic prefix without reading back the device step."""
        if flags == CACHE_ONLY and end == 6:
            end = 1
        require(0 < repeats <= np.iinfo(np.int32).max-self._next_step-offset and offset >= 0,
                "invalid step range")
        if flags & GRAD_ONLY:
            # Autograd probes may select a different frame and loss. Keep the
            # graph's schedule immutable by binding a separate one-row table.
            import torch
            b = self.buffers
            i = min(self._next_step, self.optimizer.max_step-1)
            row = self.compile_records(b["FRAMES"][i:i+1].cpu().numpy(), b["SCHED"][i:i+1].cpu().numpy())
            self._probe_row.copy_(torch.from_numpy(row.view(np.int32)))
            slots = self.slots.copy()
            slots[SLOTS.index("RECORDS")] = self._probe_row.data_ptr()
            self._enqueue(repeats, flags, first, end, offset, slots, 0)
            return
        if end == 6 and first == 0 and flags == 0 and offset == 0 and self.use_g06_direct_c11:
            import torch
            stream = torch.musa.current_stream(self.device).musa_stream
            self._check(self.lib.dpa4c_v7_launch_g06_3l_dyn(
                self.slots.ctypes.data,
                self._g06_n_arr.ctypes.data,
                self._g06_wt_arr.ctypes.data,
                self._next_step, repeats,
                self.N, self.op.work_tiles, self.record_limit,
                self.op.edge_plane, self.n_global_types, stream))
            self._next_step += repeats
            self._dirty = True
            return
        if end == 6 and first == 0 and flags == 0 and offset == 0 and self.use_a01_direct_c11:
            import torch
            stream = torch.musa.current_stream(self.device).musa_stream
            self._check(self.lib.dpa4c_v7_launch_a01_5l_dyn(
                self.slots.ctypes.data,
                self._a01_n_arr.ctypes.data,
                self._a01_pub_arr.ctypes.data,
                self._a01_wt16_arr.ctypes.data,
                self._next_step, repeats,
                self.N, self.op.pub_tiles, self.op.max_tiles, self.record_limit,
                self.op.edge_plane, self.n_global_types, stream))
            self._next_step += repeats
            self._dirty = True
            return
        self._enqueue(repeats, flags, first, end, offset)
        if end == 6:
            self._next_step += repeats
            self._dirty = True

    @staticmethod
    def select_profile(name):
        return PROFILES[name]

    def _capture(self, k, end=6, flags=0, *, first=0):
        import torch
        musa = torch.musa
        stream, graph = musa.Stream(device=self.device), musa.MUSAGraph()
        current = musa.current_stream(self.device)
        stream.wait_stream(current)
        try:
            with musa.graph(graph, stream=stream):
                self._enqueue(k, flags, first, end, 0)
        finally:
            current.wait_stream(stream)
        return graph

    def capture_prefix(self, k, end=6, flags=0):
        if isinstance(end, str):
            require(not flags, "named profile already includes launch flags")
            end, flags = self.select_profile(end)
        require(1 <= k <= self.record_limit+1, "prefix longer than record table")
        return self._capture(k, end, flags)

    def _capture_graphs(self):
        """B0 resolves the source bank on every replay, including odd-length chunks."""
        import torch
        musa = torch.musa
        b = self.buffers
        pristine = {k: b[k].clone() for k in STATE_KEYS}
        stream = musa.Stream(device=self.device)
        stream.wait_stream(musa.current_stream(self.device))
        try:
            with musa.stream(stream):
                if self._trace:
                    for stage in range(5 if self.five_node else 6):
                        self._enqueue(1, 0, stage, 6 if self.five_node and stage == 4 else stage+1, 0)
                        musa.synchronize(self.device)
                        trace_marker(6, event="warmup", stage=f"B{stage}")
                else:
                    self._enqueue(1, 0, 0, 6, 0)
            musa.synchronize(self.device)
            self.graph_1step = self._capture(1)
            if self.multi_step_k > 1 and not self.use_direct_c11:
                self.graph_multi = self._capture(self.multi_step_k)
        finally:
            musa.synchronize(self.device)
            for key, value in pristine.items():
                b[key].copy_(value)
            musa.synchronize(self.device)
        if self._trace:
            self.trace_banks(7, 0, event="restored", k=self.multi_step_k)

    def can_multi_step(self, done, limit):
        if self.use_direct_c11:
            return self.multi_step_k > 1 and limit-done >= self.multi_step_k
        return self.graph_multi is not None and limit-done >= self.multi_step_k

    def step_multi(self):
        k = self.multi_step_k
        if self.use_direct_c11 or self.graph_multi is None:
            self.launch(k)
        else:
            self.graph_multi.replay()
            self._next_step += k
            self._dirty = True
        return k

    def step(self, step_idx):
        graph = None if self.use_direct_c11 else self.graph_1step
        if graph is None:
            self.launch()
        else:
            graph.replay()
            self._next_step += 1
            self._dirty = True

    def _status(self):
        """Only a clean final owner launch validates the tentative bank and the full raw step count."""
        import torch
        b = self.buffers
        raw, bad, tentative, confirmed = torch.cat((b["STEP"], b["BAD"], b["BANK"])).cpu().tolist()
        self._next_step = raw
        return (confirmed if bad else tentative), raw, bad

    def canonicalize_to_optimizer(self):
        if not self._dirty:
            return False
        b, opt = self.buffers, self.optimizer
        bank, _, bad = self._status()
        for name in "PMV":
            getattr(opt, "flat_"+name.lower()).copy_(b[name+str(bank)])
        opt.step_idx_gpu.copy_(b["COMMITTED_STEPS" if bad else "STEP"])
        opt.nonfinite_flag_gpu.copy_(b["BAD"])
        self._dirty = False
        return True

    def sync_to_optimizer_async(self, stream):
        """Publish accepted state on the replay stream. The caller owns the evaluation caches."""
        if not self._dirty:
            return False
        require(self.abi == ABI and self.can_canonicalize, "unsupported display optimizer layout")
        self._check(self.lib.dpa4c_v7_canonicalize(self.slots.ctypes.data, CANON_PARAMS, stream))
        self._dirty = False
        return True

    def sync_to_model(self):
        """The model's parameter views alias the optimizer's FP32 flat buffer."""
        return self.canonicalize_to_optimizer()

    def sync_from_optimizer(self) -> None:
        b, opt = self.buffers, self.optimizer
        packed = (
            pack_fit_weights_a08_backmix(opt.views)
            if self.use_a08_al3_backmix
            else pack_fit_weights_g06_fmma_backmix(opt.views)
            if (self.use_g06_3l or self.use_a01_fmma_backmix)
            else pack_fit_weights_v7(opt.views, self.b1_s)
        )
        rw0 = pack_rw0_v7(opt.views)
        for bank in "01":
            b["P"+bank].copy_(opt.flat_p)
            b["M"+bank].copy_(opt.flat_m)
            b["V"+bank].copy_(opt.flat_v)
            b["PACK_B1_"+bank].copy_(packed)
            b["RW0_PACK"+bank].copy_(rw0)
        b["BIAS"].copy_(self.state.out_bias_act)
        b["STEP"].copy_(opt.step_idx_gpu)
        b["COMMITTED_STEPS"].copy_(opt.step_idx_gpu)
        b["BAD"].copy_(opt.nonfinite_flag_gpu)
        b["STATUS"].zero_()
        self._next_step = int(opt.step_idx_gpu.item())
        require(0 <= self._next_step <= np.iinfo(np.int32).max//2, "invalid initial step")
        b["BANK"].fill_(self._next_step & 1)
        self._dirty = False

    def _nonfinite_check(self, reset):
        """Poison a PAIR input immediately before the final owner launch."""
        reset()
        self.step(0)
        bank, step, bad, accepted = self._active_state()
        b, opt = self.buffers, self.optimizer
        ok = step == 1 and bad == 0
        self.launch(end=4 if self.five_node else 5)
        if self.five_node:
            b["PPF"][0, 0, 0] = float("nan")
            self.launch(first=4)
        else:
            b["PF_STAGE"][0, 0] = float("nan")
            self.launch(first=5)
        for raw in (2, 3):
            if raw == 3:
                self.step(2)
            self.sync_to_model()
            ok &= (self._status() == (bank, raw, 1)
                   and b["STATUS"][FINAL_STATUS].item() == 1
                   and opt.nonfinite_flag_gpu.item() == opt.step_idx_gpu.item() == 1)
            ok &= self._same_bits({k: b[k+str(bank)].cpu().numpy() for k in accepted}, accepted)
            ok &= self._same_bits(accepted, {k: getattr(opt, "flat_"+k.lower()).cpu().numpy() for k in "PMV"})
        return dict(tested=True, passed=bool(ok), sticky_flag=1, sticky_step_after=raw,
                    committed_steps=b["COMMITTED_STEPS"].item(), confirmed_bank_bit_exact=bool(ok))

    def verify_against_autograd(self, pref_e=0.02, pref_f=1000.0, atol=1e-4, rtol=1e-3):
        """Probe gradients, graph equivalence and sticky rejection without consuming a step."""
        b, opt = self.buffers, self.optimizer
        dirty, step = self._dirty, self._next_step
        saved = {k: b[k].clone() for k in STATE_KEYS + ("BIAS", "FRAMES", "SCHED")}
        saved_opt = {k: getattr(opt, k).clone() for k in
                     ("flat_p", "flat_m", "flat_v", "step_idx_gpu", "nonfinite_flag_gpu")}
        try:
            self.canonicalize_to_optimizer()
            self.sync_from_optimizer()
            initial = {k: b[k].clone() for k in v6.BANK_KEYS}

            def reset():
                for k, x in initial.items():
                    b[k].copy_(x)
                for k in ("BANK", "STEP", "BAD", "COMMITTED_STEPS", "STATUS"):
                    b[k].zero_()
                for k in ("FRAMES", "SCHED"):
                    b[k].copy_(saved[k])
                self._next_step = 0
                self._dirty = False

            reset()
            if self.use_a08_al3_backmix or self.use_g06_3l or self.use_a01_fmma_backmix:
                self._repack_fit_mirrors(force_fp32=True)
            cases = self._gradient_cases(pref_e, pref_f, atol, rtol)
            one = self._replay_check(1, reset)
            multi = (self._replay_check(self.multi_step_k, reset)
                     if (self.graph_multi is not None or (self.use_direct_c11 and self.multi_step_k > 1))
                     else dict(tested=False, passed=self.multi_step_k == 1))
            guard = self._nonfinite_check(reset)
            errors = [x for case in cases for x in case["tensors"].values()]
            return dict(passed=all(x["passed"] for x in (*cases, one, multi, guard)),
                        backend="native_v7", abi_version=self.abi, multi_step_k=self.multi_step_k,
                        graph_captured=self.graph_1step is not None, cases=cases,
                        max_abs=max(x["max_abs"] for x in errors), max_rel=max(x["max_rel"] for x in errors),
                        graph_step0_check=one, multi_step_check=multi, nonfinite_guard_check=guard)
        finally:
            for k, x in saved.items():
                b[k].copy_(x)
            for k, x in saved_opt.items():
                getattr(opt, k).copy_(x)
            self._dirty, self._next_step = dirty, step

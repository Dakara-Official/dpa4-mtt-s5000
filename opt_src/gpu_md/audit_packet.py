"""Views of a single flat allocation for production windows and audit frames.

Packs native status (5 int32), EFV mirror (1 int32), and gate_rebuild_cnt (1 int32)
into the single blocking final D2H trailer (4 float64 words = 8 int32 words), eliminating
the trailing synchronous `nblist.total_rebuilds()` D2H round-trip.
"""
from math import prod


class Packet:
    trailer = 0
    reserve_words = 0

    def __init__(self, n, windows, permuted, device, capacity=16, *, storage=None):
        import torch
        if min(n, windows) < 1 or capacity < 0:
            raise ValueError("invalid window or packet size")
        self.n = n
        self.windows = windows
        self.permuted = bool(permuted)
        self.device = device
        self.capacity = capacity
        self.count = None
        self.used = None
        self.last_gate_rebuilds = None
        total = self.words(capacity) + self.trailer + self.reserve_words
        if storage is None:
            self.tensor = torch.empty(total, device=device, dtype=torch.float64)
        elif (storage.dtype == torch.float64 and storage.ndim == 1
              and storage.numel() >= total and storage.is_contiguous()):
            self.tensor = storage[:total]
        else:
            raise ValueError("invalid audit storage")

    def fields(self, count):
        m = self.permuted
        n = self.n
        w = self.windows
        return (
            ("win_ke_stage", (w, n)),
            ("win_v_stage", (w, n, 3)),
            ("win_mass_stage", (w, n) if m else None),
            ("win_pe_stage", (w,)),
            ("stage_x", (count, n, 3)),
            ("stage_v", (count, n, 3)),
            ("stage_f", (count, n, 3)),
            ("stage_perm", (count, n) if m else None),
            ("stage_pe", (count,)),
            ("stage_vir", (count, 3, 3)),
        )

    def words(self, count):
        return sum(prod(s) for _, s in self.fields(count) if s is not None)

    def layout(self, count):
        import torch
        if self.count is not None or count < 0:
            raise ValueError("invalid schedule")
        self.count = count
        self.used = self.words(count)
        if self.used + self.trailer > self.tensor.numel():
            self.tensor = torch.empty(self.used + self.trailer, device=self.device, dtype=torch.float64)
            self.capacity = count
        offset = 0
        views = []
        for key, shape in self.fields(count):
            if shape is None:
                views.append(None)
                continue
            size = prod(shape)
            t = self.tensor.narrow(0, offset, size)
            if key == "stage_perm":
                t = t.view(torch.int64)
            views.append(t.view(shape))
            offset += size
        if self.used != offset:
            raise ValueError("bad layout")
        return tuple(views)

    def download(self):
        if self.used is None:
            raise ValueError("missing layout")
        return self._views(self.tensor[:self.used].detach().cpu().numpy())

    def _views(self, data):
        import numpy as np
        if data.dtype != np.float64 or data.size != self.used:
            raise ValueError("wrong buffer size or dtype")
        out = {}
        offset = 0
        for key, shape in self.fields(self.count):
            if shape is None:
                out[key] = None
                continue
            size = prod(shape)
            t = data[offset:offset + size]
            if key == "stage_perm":
                t = t.view(np.int64)
            out[key] = t.reshape(shape)
            offset += size
        if self.used != offset:
            raise ValueError("bad transfer layout")
        return out


class CheckedPacket(Packet):
    """Finish a production interval with one ordered blocking download."""
    trailer = 4

    def final(self, ctx, nl, check):
        views, _ = self.checked(ctx, nl, check, "final_step")
        return views

    def checked(self, ctx, nl, check, stage):
        import numpy as np
        import torch
        if self.used is None:
            raise RuntimeError("missing packet layout")
        status = getattr(getattr(ctx, "_impl_ctx", None), "md_status", None)
        gcnt = getattr(nl, "gate_rebuild_cnt", None)
        has_gcnt = (gcnt is not None and gcnt.numel() == 1 and gcnt.dtype == torch.int32
                    and gcnt.device == self.tensor.device)
        if (status is not None and status is nl.status
                and status.shape == (5,) and status.dtype == torch.int32
                and status.device == self.tensor.device and status.is_contiguous()):
            suffix = self.tensor.narrow(0, self.used, self.trailer).view(torch.int32)
            suffix[:5].copy_(status)
            suffix[5:6].copy_(status[4:])
            if has_gcnt:
                suffix[6:7].copy_(gcnt.view(1))
            host = self.tensor[:self.used + self.trailer].detach().cpu().numpy()
            tr = host[self.used:].view(np.int32).tolist()
            flag, neighbor, slot, _, efv, mirror, g_rebuilds = tr[:7]
            if efv != mirror:
                raise RuntimeError("bad EFV trailer")
            check(ctx, stage, efv)
            flag = nl.chunk_flag(flag, neighbor, slot, False)
            if flag >= 3:
                raise RuntimeError("failed native neighbor or displacement guard")
            self.last_gate_rebuilds = int(g_rebuilds) if has_gcnt else None
            return self._views(host[:self.used]), flag
        host = self.tensor[:self.used].detach().cpu().numpy()
        check(ctx, stage)
        flag = nl.needs_rebuild()
        if flag >= 3:
            raise RuntimeError("failed neighbor or displacement guard")
        self.last_gate_rebuilds = None
        return self._views(host), flag


class FramePacket(CheckedPacket):
    def fields(self, count):
        return super().fields(count)[4:]


class WindowPacket(CheckedPacket):
    """Split a packet only if the schedule has a window after the last frame."""
    reserve_words = 4

    def __init__(self, n, windows, permuted, device, capacity=16):
        self.frames = None
        self.release_step = None
        self.released = False
        super().__init__(n, windows, permuted, device, capacity)

    def fields(self, count):
        fields = super().fields(count)
        return fields[:4] if self.frames is not None else fields

    def schedule(self, count, last, steps):
        if not 0 <= last <= steps or self.count is not None or count < 0:
            raise ValueError("invalid production schedule")
        if last >= steps or not count:
            return self.layout(count)
        self.release_step = last
        offset = self.words(0) + self.trailer
        tail = self.tensor[offset:] if count <= self.capacity else None
        self.frames = FramePacket(self.n, self.windows, self.permuted, self.device, count, storage=tail)
        return self.layout(0) + self.frames.layout(count)

    def release(self, ctx, nl, check):
        if self.frames is None or self.released:
            raise RuntimeError("unexpected frame release")
        data = self.frames.checked(ctx, nl, check, "last_frame")
        self.released = True
        return data

    def final(self, ctx, nl, check):
        if self.frames is not None and not self.released:
            raise RuntimeError("omitted audit release")
        return super().final(ctx, nl, check)

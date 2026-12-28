#!/usr/bin/env python3
"""Post-RA mp_31 bank allocation, independent def/use checking, and note repair.

Use recolor MIR_IN MIR_OUT [--llc-out PARSER_VIEW] on -stop-after=postmisched.
The verified artifact preserves lane-mask spellings. Feed the parser view to
MUSA 5.2 llc. No pass here changes instruction flags or FMA modifiers.
VerificationError means fail closed. No compiler, shell or GPU is invoked.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile


class VerificationError(ValueError):
    """The proposed transformation, input, or binary could not be certified."""


def _need(condition, message):
    if not condition:
        raise VerificationError(message)


def _bits(x):
    while x:
        b = x & -x
        yield b.bit_length() - 1
        x ^= b


def _mask(values):
    n = 0
    for v in values:
        n |= 1 << v
    return n


def _ceil8(n):
    return (n + 7) & -8


def _limit(name, orig, maximum, extra, caps):
    _need(type(extra) is int and 0 <= extra <= 256, "bad extra register count")
    values = [256, _ceil8(orig) + extra]
    if maximum is not None:
        _need(type(maximum) is int and 1 <= maximum <= 256, "bad --max-treg")
        values[1] = maximum
    if caps and name in caps:
        cap = caps[name]
        _need(type(cap) is int and 1 <= cap <= 256, "bad cap for " + name)
        if maximum is None:
            values[1] = cap
        values.append(cap)
    return min(values)


def _align(r, n, mode):
    # Every original tuple imposes a congruence on its own base. Never
    # infer alignment from the hull of multiple overlapping tuples.
    k = 1 << (n - 1).bit_length()
    if mode == "bank":
        k = max(4, k) if n > 1 else 1
    elif mode != "exact":
        raise VerificationError("unknown tuple policy " + str(mode))
    return min(r & -r, k) if r else k


_DOC = re.compile(r"(?m)^---(?=[ \t\r\n]|$)")
_BODY = re.compile(r"(?m)^body:[ \t]*\|[-+0-9]*[ \t]*(?:#[^\n]*)?\r?$")
_NAME = re.compile(r"""(?m)^name:[ \t]*['"]?([^'"\s#]+)['"]?[ \t]*(?:#[^\n]*)?\r?$""")
_LABEL = re.compile(r"^\s*bb\.(\d+)(?=[.(\s:]|$)[^:\r\n]*:\s*(?:[;#].*)?$")
_REF = re.compile(r"%bb\.(\d+)\b")
_TEMP = re.compile(r"(?<![\w$])\$temp[\w.]*")
_TOK = re.compile(r"\$temp(\d+(?:_temp\d+)*)(_(?:lo16|hi16|e[0-3]))?$")
_SH = re.compile(r"(?:\$|_)sh(\d+)(?=_|\b)")
_OP = re.compile(r"(?:[a-z][a-z0-9_-]*\s+)*([A-Z][a-zA-Z0-9_.]*)(?=\s|$)")
_FLAG = re.compile(r"(?<![\w-])(implicit-def|implicit|def|dead|killed|undef|"
                   r"internal|early-clobber|renamable|debug-use)(?![\w-])")
_TIE = re.compile(r"\(\s*tied-def\s+(\d+)\s*\)")
_JUNK = re.compile(r'"(?:\\.|[^"\\])*"|/\*.*?\*/|;.*|#.*')
_LI_NAME = re.compile(r"\$[A-Za-z_][A-Za-z_0-9.]*")
_LI_HEX = re.compile(r"(?:0[xX]){1,2}([a-fA-F0-9]{1,16})(?:[uU][lL]{0,2}|[lL]{1,2}[uU]?)?(?!\w)")
_LI_DEC = re.compile(r"([0-9]{1,20})(?!\w)")
_AUX = re.compile(r"\$(?:attr|sh|p)\d+\w*")
_AUX_REG = re.compile(r"(?:attr|sh|p)\d+")
_ATTR = re.compile(r"\$attr(\d+)\b")
_FMA = "FMA__DST0_FFFF"


@lru_cache(maxsize=4096)
def _temp(name):
    m = _TOK.fullmatch(name)
    _need(m is not None, "invalid or unsupported physical register " + name)
    regs = tuple(int(x) for x in m[1].split("_temp"))
    _need(regs[-1] < 256 and regs == tuple(range(regs[0], regs[0] + len(regs))),
          "non-contiguous, reversed or out-of-range tuple " + name)
    _need(not m[2] or len(regs) == 1, "ambiguous subregister " + name)
    _need(name == "$temp" + "_temp".join(map(str, regs)) + (m[2] or ""),
          "non-canonical register " + name)
    return regs, m[2] or ""


def _render(regs, suffix=""):
    return "$temp" + "_temp".join(map(str, regs)) + suffix


def _splice(text, edits):
    out = []
    cursor = 0
    for start, end, value in edits:
        if start < cursor:
            raise VerificationError("overlapping source edits")
        out.extend((text[cursor:start], value))
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def _code(line):
    # Blanking keeps offsets into the original immutable source valid.
    if '"' in line or ";" in line or "#" in line or "/*" in line:
        line = _JUNK.sub(lambda m: " " * len(m[0]), line)
    return line.partition("::")[0].rstrip()


def _skip(s, pos):
    while pos < len(s) and s[pos].isspace():
        pos += 1
    return pos


class LiveItem:
    __slots__ = ("start", "stop", "end", "name", "mask", "regs", "suffix")

    def __init__(self, match, end, masks):
        self.start, self.stop = match.span()
        self.name, self.end, self.mask = match[0], end, tuple(masks)
        self.regs, self.suffix = _temp(self.name) if self.name.startswith("$temp") else ((), "")
        _need(not re.search(r"\d[xX][\da-fA-F]+[uUlL]*$", self.name),
              "lane mask fused to register " + self.name)


class LiveList:
    """A BB list, including its original wrapping and its byte-exact suffixes."""
    def __init__(self, raw, start, end):
        self.raw, self.start, self.end = raw, start, end
        self.items = []
        pos = self.prefix = raw.index(":") + 1
        pos = _skip(raw, pos)
        while pos < len(raw) and raw[pos] not in ";#":
            m = _LI_NAME.match(raw, pos)
            _need(m is not None, "expected live-in register near " + repr(raw[pos:pos+36]))
            glued = re.search(r"(?<=\d)[xX]([0-9a-fA-F]{1,16})[uU][lL]$", m[0])
            if glued:
                m = _LI_NAME.match(raw, pos, pos + glued.start())
            stop = m.end()
            pos = _skip(raw, stop)
            mask = []
            if raw[pos:pos+1] == ":" or glued:
                if glued:
                    mask.append(int(glued[1], 16))
                    stop = pos + len(glued[0])
                    pos = _skip(raw, stop)
                else:
                    pos = _skip(raw, pos + 1)
                while True:
                    if glued:
                        if raw[pos:pos+1] != "," or not _LI_HEX.match(raw, _skip(raw, pos+1)):
                            break
                        pos = _skip(raw, pos+1)
                        glued = None
                    h = _LI_HEX.match(raw, pos)
                    x = h or _LI_DEC.match(raw, pos)
                    _need(x is not None, "malformed live-in mask near " + repr(raw[pos:pos+48]))
                    v = int(x[1], 16 if h else 10)
                    _need(v < 1 << 64, "live-in mask exceeds 64 bits")
                    mask.append(v)
                    stop = x.end()
                    pos = _skip(raw, stop)
                    if raw[pos:pos+1] != ",":
                        break
                    more = _skip(raw, pos+1)
                    if not _LI_HEX.match(raw, more):
                        break
                    pos = more
                _need(len(mask) in (1, 4), "expected a one- or four-word lane mask")
            self.items.append(LiveItem(m, stop, mask))
            if pos >= len(raw) or raw[pos] in ";#":
                break
            _need(raw[pos] == ",", "broken live-in separator near " + repr(raw[pos:pos+36]))
            pos = _skip(raw, pos+1)
            _need(pos < len(raw), "truncated live-in list")
        self.tail = raw[pos:] if pos < len(raw) else ""
        self.newline = "\r\n" if raw.endswith("\r\n") else ("\n" if raw.endswith("\n") else "")

    def rename(self, mapping):
        changes = []
        for t in self.items:
            if not t.regs:
                continue
            regs = tuple(mapping.get(r, r) for r in t.regs)
            if regs == t.regs:
                continue
            if regs == tuple(range(regs[0], regs[0]+len(regs))):
                new = _render(regs, t.suffix)
            else:
                _need(not t.mask and not t.suffix, "cannot fragment a masked live-in")
                new = ", ".join("$temp" + str(x) for x in regs)
            changes.append((t.start, t.stop, new))
        declared = {r for t in self.items for r in t.regs}
        extra = sorted(mapping[r] for r in mapping if r not in declared)
        if extra:
            pos = self.items[-1].end if self.items else self.prefix
            new = (", " if self.items else " ") + ", ".join("$temp" + str(r) for r in extra)
            changes.append((pos, pos, new))
        return _splice(self.raw, changes)

    def transport(self, temps, extras):
        # LLVM 14 MIParser cannot read the patched 256-bit printer format.
        # Only in this view expand the active TREGs and declare full non-TREGs.
        values = [t.name for t in self.items if not t.regs]
        values.extend(extras)
        values.extend("$temp" + str(r) for r in temps)
        if not values:
            return self.tail if self.tail else self.newline
        return (self.raw[:self.prefix] + " " + ", ".join(values)
                + (" " + self.tail.rstrip("\r\n") if self.tail else "") + self.newline)


@lru_cache(maxsize=2048)
def _flags(prefix):
    return frozenset(_FLAG.findall(prefix))


class Operand:
    __slots__ = ("start", "end", "regs", "suffix", "flags", "define", "tie", "pos", "ids")

    def __init__(self, m, code, eq, next_id):
        self.start, self.end = m.span()
        self.regs, self.suffix = _temp(m[0])
        left = code.rfind(",", 0, self.start) + 1
        attr = code[max(left, eq+1) if self.start > eq else left:self.start]
        self.flags = flags = _flags(attr)
        self.define = self.start < eq or "implicit-def" in flags or "def" in flags
        self.pos = code.count(",", 0, self.start) + int(0 <= eq < self.start)
        tie = _TIE.match(code, _skip(code, self.end)) if "tied-def" in code else None
        self.tie = int(tie[1]) if tie else None
        self.ids = tuple(range(next_id, next_id + len(self.regs)))


class Instruction:
    __slots__ = ("idx", "op", "ops", "defs", "uses", "fma", "raw", "targets",
                 "locked", "early", "unread", "links", "header", "code", "rhs")

    def __init__(self, fn, idx, raw, bundled):
        self.idx, self.raw = idx, raw
        self.code = code = _code(raw)
        eq = code.find("=")
        right = code[eq + 1:].lstrip()
        if right.startswith("@"):
            right = right.split(None, 1)[-1]
        m = _OP.match(right)
        _need(m is not None, f"{fn.name}:{idx+1} unsupported instruction {raw[:120]!r}")
        self.op = op = m[1]
        self.rhs = right[m.end():].lstrip()
        self.header = op == "BUNDLE"
        self.targets = tuple(map(int, _REF.findall(code)))
        if (op.startswith(("CALL", "TAILCALL", "ADJCALL", "PATCHPOINT", "STATEPOINT",
                           "INLINEASM_BR", "INDIRECT", "JUMP_TABLE", "G_BRINDIRECT"))
                or "regmask" in code or "csr_" in code):
            fn.frozen = "opaque call, regmask or indirect branch"
        if ("%" in code and re.search(r"(?<![\w.])%\d+\b", code)) or op in ("PHI", "G_PHI"):
            raise VerificationError(f"{fn.name}:{idx+1} requires physical post-RA, PHI-free MIR")
        self.locked = bundled or self.header or op.startswith(("INLINEASM", "RET", "EH_", "CFI_", "DBG_"))
        if op.startswith("INLINEASM") and not re.search(r'\bINLINEASM\s+&?""(?=\s|,|$)', raw):
            fn.frozen = "opaque inline assembly"
        self.ops, self.defs, self.uses = [], [], []
        self.unread, self.early, self.links = [], [], []
        positions = {}
        for match in _TEMP.finditer(code):
            tok = Operand(match, code, eq, len(fn.reg))
            positions[tok.pos] = tok
            self.ops.append(tok)
            fn.reg.extend(tok.regs)
            if tok.suffix or self.locked or "internal" in tok.flags or "debug-use" in tok.flags:
                fn.locked.update(tok.ids)
            if self.header or self.locked and not bundled:
                fn.fixed.update(tok.regs)
            if self.header:
                continue  # BUNDLE operands summarize the following real instructions.
            if tok.define:
                self.defs.extend(tok.ids)
                if tok.suffix:
                    # A partial write must carry the untouched bits of the
                    # same word. Its physical occurrence has both roles.
                    self.uses.extend(tok.ids)
                if "early-clobber" in tok.flags:
                    self.early.extend(tok.ids)
            elif "undef" in tok.flags or "debug-use" in tok.flags:
                self.unread.extend(tok.ids)
            else:
                self.uses.extend(tok.ids)
            if tok.tie is not None:
                dest = positions.get(tok.tie)
                _need(dest is not None and dest.define and not tok.define and dest.regs == tok.regs,
                      f"{fn.name}:{idx+1} illegal tied-def")
                self.links.extend(zip(dest.ids, tok.ids))
        if len(self.defs) > 1:
            _need(len({fn.reg[i] for i in self.defs}) == len(self.defs),
                  f"{fn.name}:{idx+1} multiple definitions alias")
        # Gate #7 (#976/#981/#985 canonical @verifier fix): treat predicated
        # writes (`implicit [killed] $pN`) on non-CMP/COND opcodes as RMW uses.
        pred_rmw = (not self.header and not op.startswith(("CMP", "FCMP", "ICMP", "COND"))
                    and bool(re.search(r"\bimplicit\s+(?:killed\s+)?\$p\d+\b", right)))
        if pred_rmw and self.defs:
            unread_regs = {fn.reg[u] for u in self.unread}
            use_set = set(self.uses)
            for d in self.defs:
                if d not in use_set and fn.reg[d] not in unread_regs:
                    self.uses.append(d)
        if self.defs and (self.early or "implicit" in right or "@" in code):
            # An old-value operand on a conditional assignment is a real use.
            # Preserve its physical equality to the destination, including
            # explicit implicit-killed operands on if-converted code.
            for x in self.defs:
                for y in self.uses + self.unread:
                    if fn.reg[x] == fn.reg[y] and (
                            x in self.early or re.search(r"\$p\d+\b", right)
                            or any("implicit" in t.flags for t in self.ops if y in t.ids)
                            or "@" in code):
                        self.links.append((x, y))
        self.fma = None
        if op == _FMA and all(j in positions for j in range(4)):
            four = [positions[j] for j in range(4)]
            if (four[0].define and all(len(t.ids) == 1 and not t.suffix for t in four)
                    and all(not t.define and "implicit" not in t.flags for t in four[1:])):
                self.fma = tuple(t.ids[0] for t in four)
        elif op == _FMA and "$attr" in code:
            # Nonnegative indices denote mutable temp operand occurrences.
            # Negative -1-K denotes the immutable attr K on the same four banks.
            slots = {j: t.ids[0] for j, t in positions.items() if j < 4
                     and len(t.ids) == 1 and not t.suffix and (j == 0) == t.define
                     and "implicit" not in t.flags}
            for x in _ATTR.finditer(code):
                j = code.count(",", 0, x.start()) + int(0 <= eq < x.start())
                if j < 4:
                    _need(0 <= int(x[1]) < 256, "attr index out of range")
                    slots[j] = -1-int(x[1])
            if eq >= 0 and len(slots) == 4:
                self.fma = tuple(slots[j] for j in range(4))

    def render(self, assignment):
        edits = []
        for t in self.ops:
            regs = tuple(assignment[i] for i in t.ids)
            if regs != t.regs:
                edits.append((t.start, t.end, _render(regs, t.suffix)))
        return _splice(self.raw, edits) if edits else self.raw


class Block:
    def __init__(self, label, idx):
        self.label, self.idx = label, idx
        self.declared = None
        self.live = None
        self.ins = []
        self.succ, self.pred = [], []
        self.weight = 1
        self.last, self.incoming = {}, {}
        self.livein = self.liveout = self.gen = self.kill = 0


def _continuation(lines, i):
    j = i + 1
    while j < len(lines):
        s = lines[j].lstrip()
        if not (lines[j-1].rstrip().endswith((",", ":")) or s.startswith(",")):
            break
        if not s.startswith(("$", ",", "0x", "0X", "%bb.", ":")):
            break
        j += 1
    return j


def _documents(text):
    _need(isinstance(text, str) and "\0" not in text, "expected UTF-8 MIR text")
    starts = [m.start() for m in _DOC.finditer(text)]
    if not starts or starts[0]:
        starts.insert(0, 0)
    starts.append(len(text))
    result, seen = [], set()
    for a, b in zip(starts, starts[1:]):
        chunk = text[a:b]
        if not _BODY.search(chunk):
            _need(not re.search(r"(?m)^body:", chunk), "unsupported YAML body")
            result.append((None, chunk))
            continue
        matches = _NAME.findall(chunk)
        _need(len(matches) == 1 and matches[0] not in seen and len(_BODY.findall(chunk)) == 1,
              "missing or duplicate MachineFunction name/body")
        seen.add(matches[0])
        result.append((matches[0], chunk))
    _need(bool(seen), "no MIR MachineFunction")
    return result


class Function:
    def __init__(self, name, chunk, hot_weight=10):
        self.name, self.chunk = name, chunk
        body = _BODY.search(chunk)
        self.head = chunk[:body.end()]
        self.lines = lines = chunk[body.end():].splitlines(keepends=True)
        self.fixed = {r for m in _TEMP.finditer(self.head) for r in _temp(m[0])[0]}
        self.locked = set()
        self.frozen = "constant program" if name.endswith("_ConstCalcProg") else ""
        if re.search(r"\b(?:hasCalls|hasTailCall):\s+true\b", self.head):
            self.frozen = "calls"
        self.reg, self.blocks, self.ins = [], [], []
        self.by_label, self.fmas = {}, []
        bb = None
        bundle = False
        i = 0
        used = set(self.fixed)
        while i < len(lines):
            line = lines[i]
            s = line.strip()
            if s == "...":
                _need(not any(x.strip() and not x.lstrip().startswith("#") for x in lines[i+1:]),
                      "unexpected data after MIR terminator")
                break
            if not s or s.startswith((";", "#")):
                i += 1
                continue
            if s.startswith("bb."):
                label = _LABEL.match(line)
                _need(label and not bundle, f"{name} bad block {s[:120]}")
                k = int(label[1])
                _need(k not in self.by_label, f"{name} duplicate bb.{k}")
                bb = self.by_label[k] = Block(k, i)
                self.blocks.append(bb)
                i += 1
                continue
            _need(bb is not None, f"{name} instruction outside block")
            if s.startswith(("successors:", "liveins:")):
                _need(not bb.ins, f"{name} late BB metadata")
                j = _continuation(lines, i)
                raw = "".join(lines[i:j])
                if s.startswith("successors:"):
                    _need(bb.declared is None, f"{name} duplicate successor list")
                    tail = raw.partition(":")[2].partition(";")[0].partition("#")[0].strip()
                    _need(not tail or re.fullmatch(
                        r"%bb\.\d+(?:\.[\w.$-]+)?(?:\s*\([^)]*\))?"
                        r"(?:\s*,\s*%bb\.\d+(?:\.[\w.$-]+)?(?:\s*\([^)]*\))?)*", tail),
                        f"{name} unrecognized successor list")
                    bb.declared = tuple(map(int, _REF.findall(tail)))
                    bb.after_successors = j
                else:
                    _need(bb.live is None, f"{name} duplicate live-in list")
                    bb.live = LiveList(raw, i, j)
                    for t in bb.live.items:
                        used.update(t.regs)
                        if bb is self.blocks[0]:
                            self.fixed.update(t.regs)
                i = j
                continue
            if s.startswith(("alignment:", "address-taken:", "landing-pad:", "ir-block:")):
                _need("$" not in line, "unexpected register in block property")
                i += 1
                continue
            if s == "}":
                _need(bundle, "unmatched bundle end")
                bundle = False
                i += 1
                continue
            ins = Instruction(self, i, line, bundle)
            _need(not ins.code.endswith(","), f"{name} wrapped instructions unsupported at {i}")
            if ins.code.endswith("{"):
                _need(not bundle, "nested BUNDLE")
                bundle = True
            self.ins.append(ins)
            bb.ins.append(ins)
            i += 1
        _need(self.blocks and self.ins and not bundle, f"{name} empty/truncated body")
        used.update(self.reg)
        self.used = tuple(sorted(used))
        self.treg = max(self.used, default=-1) + 1
        self.sreg = max(map(int, _SH.findall(chunk)), default=-1) + 1
        self._cfg()
        self._dataflow()
        if hot_weight != 1:
            self._weights(hot_weight)
        for bb in self.blocks:
            for ins in bb.ins:
                if ins.fma:
                    self.fmas.append((*ins.fma, bb.weight))

    def _cfg(self):
        for j, bb in enumerate(self.blocks):
            explicit = []
            for ins in bb.ins:
                if ins.targets:
                    explicit.extend(ins.targets)
                    if not ins.op.startswith(("BR", "JMP", "G_BR", "JUMP")):
                        self.frozen = "opaque block reference"
                if ins.op.startswith(("BRIND", "BR_IND", "BR_JT", "JMP_IND")):
                    self.frozen = "indirect branch"
            last = bb.ins[-1].op if bb.ins else ""
            if bb.declared is None:
                edges = list(explicit)
                if (j+1 < len(self.blocks) and last not in
                        ("END", "BR_ALWAYS", "BR", "JMP", "JUMP", "G_BR", "UNREACHABLE")
                        and not last.startswith("RET")):
                    edges.append(self.blocks[j+1].label)
            else:
                edges = bb.declared
                _need(set(explicit) <= set(edges),
                      f"{self.name} bb.{bb.label} successor list omits branch target")
            for k in sorted(set(edges)):
                _need(k in self.by_label, f"{self.name} invalid successor bb.{k}")
                succ = self.by_label[k]
                bb.succ.append(succ)
                succ.pred.append(bb)
        # Preserve even unreachable components. A secondary root is never
        # silently treated as a new incoming definition on a reachable path.
        self.roots = []
        seen = set()
        for bb in self.blocks:
            if bb in seen:
                continue
            self.roots.append(bb)
            todo = [bb]
            while todo:
                cur = todo.pop()
                if cur not in seen:
                    seen.add(cur)
                    todo.extend(cur.succ)
        if len(self.roots) != 1:
            self.frozen = "unreachable CFG component"

    def _weights(self, factor):
        _need(type(factor) is int and 1 <= factor <= 1000, "invalid loop weight")
        if self.frozen or len(self.blocks) == 1 and not self.blocks[0].succ:
            return
        bits = {bb: 1 << i for i, bb in enumerate(self.blocks)}
        all_nodes = (1 << len(self.blocks)) - 1
        dom = {b: all_nodes for b in self.blocks}
        dom[self.blocks[0]] = 1
        changed = True
        while changed:
            changed = False
            for b in self.blocks[1:]:
                v = all_nodes
                for p in b.pred:
                    v &= dom[p]
                v |= bits[b]
                if v != dom[b]:
                    dom[b], changed = v, True
        # Natural loops, with all latches of the same header combined once.
        for head in self.blocks:
            latches = [p for p in head.pred if dom[p] & bits[head]]
            if not latches:
                continue
            members = bits[head]
            while latches:
                b = latches.pop()
                if not members & bits[b]:
                    members |= bits[b]
                    latches.extend(b.pred)
            for i in _bits(members):
                self.blocks[i].weight *= factor

    def _dataflow(self):
        # Each bit >= 256 denotes one physical def occurrence. The occurrence
        # number is a lossless numbering of (block, instruction, operand, lane).
        # Bits 0..255 are ABI/external values, distinct for every physical name.
        reg = self.reg
        self.rd = [0] * len(reg)
        for bb in self.blocks:
            gen = kill = 0
            for ins in bb.ins:
                for i in ins.uses:
                    gen |= (1 << reg[i]) & ~kill
                for i in ins.defs:
                    kill |= 1 << reg[i]
                    bb.last[reg[i]] = 1 << (256 + i)
            bb.gen, bb.kill = gen, kill
        work = deque(reversed(self.blocks))
        queued = set(work)
        while work:
            bb = work.popleft()
            queued.remove(bb)
            out = 0
            for nxt in bb.succ:
                out |= nxt.livein
            bb.liveout = out
            inside = bb.gen | (out & ~bb.kill)
            if inside != bb.livein:
                bb.livein = inside
                for p in bb.pred:
                    if p not in queued:
                        work.append(p)
                        queued.add(p)
        # Root values not explicitly named as ABI inputs are pinned by
        # their external RD bit. An unrelated later web can reuse that slot.
        # A reaching value is queried only for live-in registers. This is
        # exact, including pass-through blocks with no explicit uses.
        work = deque(self.blocks)
        queued = set(work)
        roots = set(self.roots)
        while work:
            b = work.popleft()
            queued.remove(b)
            changed = False
            for r in _bits(b.livein):
                defs = 1 << r if b in roots else 0
                for p in b.pred:
                    defs |= p.last.get(r, 0) or p.incoming.get(r, 0)
                if defs != b.incoming.get(r, 0):
                    b.incoming[r] = defs
                    changed = True
            if changed:
                for s in b.succ:
                    if s not in queued:
                        work.append(s)
                        queued.add(s)
        for b in self.blocks:
            state = b.incoming.copy()
            for ins in b.ins:
                for i in ins.uses:
                    d = state.get(reg[i], 0)
                    if not d:
                        raise VerificationError(f"{self.name} bb.{b.label} unresolved $temp{reg[i]}")
                    self.rd[i] = d
                for i in ins.defs:
                    state[reg[i]] = 1 << (256 + i)

    def render(self, mapping):
        if mapping == self.reg:
            return self.chunk
        lines = self.lines.copy()
        for ins in self.ins:
            lines[ins.idx] = ins.render(mapping)
        for bb in self.blocks:
            if bb.live:
                lr = bb.live
                mapped = _entry_map(bb, mapping)
                lines[lr.start] = lr.rename(mapped)
                for j in range(lr.start+1, lr.end):
                    lines[j] = ""
            elif bb.incoming:
                regs = sorted(_entry_map(bb, mapping).values())
                self._insert(lines, bb, ["$temp" + str(r) for r in regs])
        return self.head + "".join(lines)

    @staticmethod
    def _attr_inputs(b):
        # First non-undef use before local def, including an implicit use of
        # the old destination on the same instruction. Keep existing tuples.
        seen = {r for t in (b.live.items if b.live else ()) if not t.regs for r in
                re.findall(r"(?:attr|sh|p)\d+", t.name)}
        missing = []
        for ins in b.ins:
            if ins.header:
                continue
            code = ins.code
            eq = code.find("=")
            writes = set()
            for x in _AUX.finditer(code):
                lo = code.rfind(",", 0, x.start())+1
                flags = _flags(code[max(lo, eq+1) if x.start() > eq else lo:x.start()])
                regs = _AUX_REG.findall(x[0])
                if x.start() < eq or "implicit-def" in flags or "def" in flags:
                    writes.update(regs)
                elif "undef" not in flags and "debug-use" not in flags:
                    for r in regs:
                        if r not in seen:
                            seen.add(r)
                            missing.append("$" + r)
            seen.update(writes)
        return missing

    def _insert(self, lines, b, items):
        pos = getattr(b, "after_successors", b.idx + 1)
        ref = self.lines[b.idx]
        prefix = ref[:len(ref)-len(ref.lstrip())] + "  liveins: "
        end = "\r\n" if ref.endswith("\r\n") else "\n"
        lines[pos] = prefix + ", ".join(items) + end + lines[pos]

    def transport(self):
        # A mask is not a bitmap of consecutive TREG numbers. Rebuild the
        # required scalar words from use-before-def + successor liveness.
        lines = self.lines.copy()
        for b in self.blocks:
            lr = b.live
            temps = set(b.incoming)
            if lr and (b is self.blocks[0] or self.frozen):
                temps.update(r for t in lr.items for r in t.regs)
            extras = self._attr_inputs(b)
            if lr:
                lines[lr.start] = lr.transport(sorted(temps), extras)
                for j in range(lr.start+1, lr.end):
                    lines[j] = ""
            elif temps or extras:
                self._insert(lines, b, extras + ["$temp" + str(r) for r in sorted(temps)])
        return self.head + "".join(lines)


def _entry_map(bb, mapping):
    out = {}
    for r in sorted(bb.incoming):
        value = bb.incoming[r]
        i = (value & -value).bit_length() - 1
        out[r] = i if i < 256 else mapping[i-256]
    return out


def _check_caps(docs, caps):
    if caps:
        _need(isinstance(caps, dict) and all(type(k) is str for k in caps), "bad caps map")
        unused = sorted(set(caps) - {name for name, _ in docs if name})
        _need(not unused, "unknown kernel(s) in caps " + repr(unused))


def prepare_llc_mir(text):
    """Convert only the BB list transport syntax for the 5.2 MIParser."""
    return "".join(Function(name, doc, 1).transport() if name else doc
                   for name, doc in _documents(text))


def _structural(fn, out, limit, policy, max_sreg):
    """Check a proposed mapping without using the solver or its graph."""
    name = fn.name
    _need(out.treg <= limit, f"{name} TREG {out.treg} exceeds {limit}")
    if max_sreg is not None:
        _need(out.sreg <= max_sreg, f"{name} SREG {out.sreg} exceeds {max_sreg}")
    if fn.frozen:
        _need(fn.chunk == out.chunk, f"{name} pinned because of {fn.frozen}")
    _need(len(fn.reg) == len(out.reg) and len(fn.blocks) == len(out.blocks)
          and len(fn.ins) == len(out.ins), f"{name} structure/operand count changed")
    orig, new = fn.reg, out.reg
    pinned = fn.fixed
    for i in sorted(fn.locked):
        _need(new[i] == orig[i], f"{name} pinned operand {i} changed")
    for old, dst in zip(orig, new):
        if old != dst and (old in pinned or dst in pinned):
            raise VerificationError(f"{name} pinned ABI/subregister $temp{old} -> $temp{dst}")
    for x, y in zip(fn.ins, out.ins):
        where = f"{name} line {x.idx+1}"
        _need(x.op == y.op and len(x.ops) == len(y.ops), where + " instruction changed")
        for a, b in zip(x.ops, y.ops):
            _need(a.ids == b.ids and a.suffix == b.suffix and a.pos == b.pos
                  and a.flags == b.flags and a.tie == b.tie and a.define == b.define,
                  where + " operand/flags/tuple changed")
            if len(a.ids) > 1:
                k = _align(a.regs[0], len(a.ids), policy)
                _need(b.regs[0] % k == 0, where + " tuple misaligned")
        for i, j in x.links:
            _need(new[i] == new[j], where + " tied or predicated alias broken")
        # Preserve established aliases of early-clobber destinations, but
        # forbid even a new overlap with a last-use, undef, or implicit input.
        for i in x.defs:
            for j in x.uses + x.unread:
                if orig[i] != orig[j] and new[i] == new[j]:
                    raise VerificationError(where + " new destination/input alias")
        if x.unread:
            for i in x.unread:
                for j in x.unread + x.uses:
                    _need((orig[i] == orig[j]) == (new[i] == new[j]),
                          where + " undef alias changed")
        for i in x.uses:
            if fn.rd[i] != out.rd[i]:
                def refs(v):
                    return [f"in:{j}" if j < 256 else j-256 for j in _bits(v)]
                raise VerificationError(f"{where} operand {i} reaching definitions "
                                        f"{refs(fn.rd[i])} -> {refs(out.rd[i])}")
    for x, y in zip(fn.blocks, out.blocks):
        where = f"{name} bb.{x.label}"
        _need(x.label == y.label and [b.label for b in x.succ] == [b.label for b in y.succ],
              where + " CFG changed")
        imap = _entry_map(x, new)
        subregs = {t.regs[0] for t in x.live.items if t.suffix} if x.live else set()
        _need(len(imap) == len(y.incoming), where + " live-in cardinality changed")
        for r in sorted(imap):
            _need(y.incoming.get(imap[r]) == x.incoming[r], where + " live-in RD changed")
            if r in subregs:
                _need(r == imap[r], where + " subregister live-in moved")
            for d in _bits(x.incoming[r]):
                _need((d if d < 256 else new[d-256]) == imap[r], where + " split join")
        # Compare liveness at every program point. In addition to the
        # independent RD test this catches collisions at dead definitions.
        alive, renamed = x.liveout, y.liveout
        _need(alive.bit_count() == renamed.bit_count(), where + " live-out collision")
        for ins in reversed(x.ins):
            for i in ins.defs:
                if bool(alive & (1 << orig[i])) != bool(renamed & (1 << new[i])):
                    raise VerificationError(where + " dead/live def mismatch")
                alive &= ~(1 << orig[i])
                renamed &= ~(1 << new[i])
            for i in ins.uses:
                if bool(alive & (1 << orig[i])) != bool(renamed & (1 << new[i])):
                    raise VerificationError(where + " last-use/killed mismatch")
                alive |= 1 << orig[i]
                renamed |= 1 << new[i]
    # Reconstruct only permitted token substitutions and require byte equality
    # for headers, flags, punctuation, comments, MMOs, immediates, masks, etc.
    _need(fn.render(new) == out.chunk, name + " byte mismatch outside legal renaming or live-ins")
    return True


def verify_isomorphism(mir_in, mir_out, *, max_treg=None, allow_extra_regs=0,
                       caps=None, tuple_align="exact", max_sreg=None):
    """Return True, or raise VerificationError. No optimizer state is trusted."""
    src, dst = _documents(mir_in), _documents(mir_out)
    _check_caps(src, caps)
    _need(len(src) == len(dst), "YAML document count changed")
    for (name, a), (other, b) in zip(src, dst):
        _need(name == other, "function order or name changed")
        if not name:
            _need(a == b, "embedded IR/header changed")
            continue
        fn, after = Function(name, a, 1), Function(name, b, 1)
        budget = _limit(name, fn.treg, max_treg, allow_extra_regs, caps)
        _structural(fn, after, budget, tuple_align, max_sreg)
    return True


def _metrics(fmas, mapping):
    vp = sbp = dsb = hot = hv = hs = wv = ws = wd = total = 0
    mapping = list(mapping) + list(range(255, -1, -1))  # negative attr indices
    for d, a, b, c, w in fmas:
        x, y, z = mapping[a] & 3, mapping[b] & 3, mapping[c] & 3
        pairs = (x == y) + (x == z) + (y == z)
        distinct = not pairs
        good = distinct and (mapping[d] & 3) == z
        vp += good
        sbp += pairs
        dsb += distinct
        wv += good * w
        ws += pairs * w
        wd += distinct * w
        total += w
        if w > 1:
            hot += 1
            hv += good
            hs += pairs
    n = len(fmas)
    return dict(n=n, hits=vp, vp=vp / max(n, 1), sbp=sbp, dsb=dsb / max(n, 1),
                weighted_hits=wv, weighted_sbp=ws, weighted_distinct=wd,
                weight=total, hot_n=hot, hot_vp=hv / max(hot, 1), hot_sbp=hs)


def _better(x, y):
    return ((x["weighted_hits"], -x["weighted_sbp"]) >
            (y["weighted_hits"], -y["weighted_sbp"]) and
            (x["hits"], -x["sbp"]) > (y["hits"], -y["sbp"]))


def _classes(size):
    parents = list(range(size))

    def find(x):
        while x != parents[x]:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    def union(x, y):
        a, b = find(x), find(y)
        if b < a:
            a, b = b, a
        parents[b] = a
    return find, union


def _mix(n):
    """Platform-independent tie ordering, never uses global RNG/hash state."""
    n = (n ^ (n >> 16)) * 0x7feb352d & 0xffffffff
    n = (n ^ (n >> 15)) * 0x846ca68b & 0xffffffff
    return n ^ (n >> 16)


def _symmetric(adj):
    """Union A and A.T via bit-parallel butterfly transposition."""
    n = len(adj)
    dim = 1 << max(0, (n-1).bit_length())
    work = adj + [0] * (dim-n)
    span = 1
    while span < dim:
        stripes = ((1 << dim)-1) // ((1 << span)+1)
        for start in range(0, dim, 2*span):
            for i in range(start, start + span):
                delta = ((work[i] >> span) ^ work[i+span]) & stripes
                if delta:
                    work[i] ^= delta << span
                    work[i+span] ^= delta
        span <<= 1
    for i in range(n):
        adj[i] = (adj[i] | work[i]) & ~(1 << i)


class Webs:
    """An affine group uses its old register positions as exact coordinates.

    If a tuple or def/use pair joins two groups they must have equal
    translations. Interference, unlike translation, is per scalar coordinate.
    E.g. overlapping [2,3] and [3,4] at disjoint times never imply an edge.
    """
    def __init__(self, fn, limit, policy, mode):
        self.fn, self.limit = fn, limit
        self.global_mode = mode == "global"
        reg = fn.reg
        n = len(reg)
        find, join = _classes(n + 256)
        atoms, keep = [], sorted(fn.locked)
        # RC_INT_SRC2_F has a low-register encoding. Pin the original
        # operands in high-pressure diagnostic units, including the
        # coalesced web and all of its reaching definitions.
        if limit > 128:
            for row in fn.ins:
                if row.op == "IMUL_S32":
                    keep.extend(row.uses)
        touched = set(range(n))

        def node(d):
            return d-256 if d >= 256 else n+d

        def lead(ds):
            return node((ds & -ds).bit_length()-1)

        if self.global_mode:
            for r in fn.used:
                touched.add(n+r)
            for i, r in enumerate(reg):
                join(i, n+r)
        for ins in fn.ins:
            for t in ins.ops:
                if len(t.ids) > 1:
                    atoms.append((t.ids[0], t.regs[0], len(t.ids)))
                    for j in t.ids[1:]:
                        join(t.ids[0], j)
            if self.global_mode:
                continue
            for i in ins.uses:
                for d in _bits(fn.rd[i]):
                    j = node(d)
                    touched.add(j)
                    join(i, j)
            for i, j in ins.links:
                join(i, j)
            # Coalesce destructive accumulations. The address of a killed
            # load and its result are deliberately independent live ranges.
            if ins.fma and ins.fma[0] >= 0 and ins.fma[3] >= 0:
                d, a, b, c = ins.fma
                if reg[d] == reg[c]:
                    join(d, c)
            for i in ins.unread:
                keep.append(i)
                for j in ins.uses + ins.defs:
                    if reg[i] == reg[j]:
                        join(i, j)

        for b in fn.blocks:
            # A full masked group may move as a unit. Leave a partial
            # super-register at the same base. No guesses about lane numbering.
            if not b.live:
                continue
            for t in b.live.items:
                if not t.regs:
                    continue
                nodes = [lead(b.incoming[r]) for r in t.regs if r in b.incoming]
                if t.suffix or len(nodes) != len(t.regs):
                    keep.extend(nodes)
                    if self.global_mode:
                        keep.extend(n+r for r in t.regs)
                elif t.mask and len(nodes) > 1:
                    for v in nodes[1:]:
                        join(nodes[0], v)
                    atoms.append((nodes[0], t.regs[0], len(nodes)))
        ids = sorted(touched)
        keys = sorted({find(i) for i in ids})
        numbers = {root: i for i, root in enumerate(keys)}
        self.count = count = len(keys)
        groups = list(range(count))
        self.gid = gid = [-1] * (n + 256)
        self.lo = lo = [256] * count
        hi = [-1] * count
        self.align = align = [1] * count
        self.fixed = pinned = [False] * count
        for i in ids:
            g = gid[i] = numbers[find(i)]
            r = reg[i] if i < n else i-n
            if r < lo[g]:
                lo[g] = r
            if r > hi[g]:
                hi[g] = r
            if r in fn.fixed or (i >= n and (not self.global_mode or
                    any(r in b.incoming for b in fn.roots))):
                pinned[g] = True
        for i in keep:
            pinned[gid[i]] = True
        for i, base, length in atoms:
            g = gid[i]
            align[g] = max(align[g], _align(base, length, policy))
        self.size = size = [hi[g]+1-lo[g] for g in groups]
        self.start = start = []
        self.owner = owner = []
        for g in groups:
            start.append(len(owner))
            owner.extend([g] * size[g])
        self.unit = unit = [-1] * (n+256)
        for i in ids:
            g = gid[i]
            unit[i] = start[g] + (reg[i] if i < n else i-n) - lo[g]
        units = len(owner)
        self.adj = adj = [0] * units
        if self.global_mode:
            full = (1 << units) - 1
            for u in range(units):
                adj[u] = full ^ (1 << u)
        else:
            for b in fn.blocks:
                live = _mask(unit[lead(b.last.get(r) or b.incoming[r])] for r in _bits(b.liveout))
                for ins in reversed(b.ins):
                    defs = _mask(unit[i] for i in ins.defs)
                    uses = _mask(unit[i] for i in ins.uses)
                    before = (live & ~defs) | uses
                    for i in ins.defs:
                        u = unit[i]
                        conflicts = live | defs
                        # Extra safety even for ordinary writes: no new
                        # intra-instruction aliases (addresses, predicates...).
                        for j in ins.uses + ins.unread:
                            if reg[i] != reg[j]:
                                conflicts |= 1 << unit[j]
                        adj[u] |= conflicts
                    for i in ins.unread:
                        u = unit[i]
                        adj[u] |= before | _mask(unit[j] for j in ins.unread if reg[j] != reg[i])
                    live = before
                if b in fn.roots:
                    for u in _bits(live):
                        adj[u] |= live
            _symmetric(adj)
        # A whole connected component translates by one integer. Each
        # occurrence alignment divides that integer, including inner tuples.
        self.candidates, self.banks = [], []
        occupied = _mask(fn.fixed)
        cache = {}
        for g in groups:
            key = size[g], align[g], lo[g] % align[g], (lo[g] if pinned[g] else -1)
            if key not in cache:
                if pinned[g]:
                    legal = (lo[g],) if hi[g] < limit else ()
                else:
                    span = (1 << size[g]) - 1
                    legal = tuple(p for p in range(key[2], limit+1-size[g], align[g])
                                  if not (occupied & (span << p)))
                cache[key] = legal, tuple(tuple(p for p in legal if p & 3 == k) for k in range(4))
            legal, bank_list = cache[key]
            self.candidates.append(legal)
            self.banks.append(bank_list)
        # Merge repeated FMAs, keeping their exact loop weights. Each term is
        # four group numbers and four small offsets, followed by its weight.
        terms = Counter()
        attr_group = count
        if any(min(t[:4]) < 0 for t in fn.fmas):
            # The constant zero-translation group consumes no physical TREG.
            groups.append(count)
            count += 1
            self.count = count
            lo.append(0)
            start.append(len(owner))
            pinned.append(True)
            size.append(0)
            align.append(4)
            self.candidates.append((0,))
            self.banks.append(((0,), (), (), ()))
        for d, a, b, c, w in fn.fmas:
            q = (d, a, b, c)
            gs = tuple(gid[i] if i >= 0 else attr_group for i in q)
            off = tuple(((reg[i]-lo[gid[i]]) if i >= 0 else -1-i) & 3 for i in q)
            terms[gs + off] += w
        self.terms = [(*t, terms[t]) for t in sorted(terms)]
        self.refs = [[] for _ in groups]
        self.mass = [0] * count
        self.side = [0] * count
        for idx, t in enumerate(self.terms):
            for g in sorted(set(t[:4])):
                self.refs[g].append(idx)
                self.mass[g] += t[8]
            self.side[t[1]] += t[8]
            self.side[t[2]] -= t[8]
        self.degree = [sum(adj[u].bit_count() for u in range(start[g], start[g]+size[g]))
                       for g in groups]
        self.active = sorted((g for g in groups if self.refs[g] and not pinned[g]),
                             key=lambda g: (-self.mass[g], -size[g], -self.degree[g], g))
        self.passive = sorted((g for g in groups if not self.refs[g] and not pinned[g]),
                              key=lambda g: (-size[g], -align[g], -self.degree[g], g))
        self.pinned = [g for g in groups if pinned[g]]
        self.table = _utilities(sum(t[-1] for t in self.terms))
        self.edge_count = sum(v.bit_count() for v in adj) // 2

    def assignment(self, base):
        return [r + base[g] - self.lo[g] for r, g in zip(self.fn.reg, self.gid)]


@lru_cache(maxsize=32)
def _utilities(weight):
    # One unit at a higher priority dominates the entire possible variation
    # at every lower priority, even with nested-loop weights.
    table = []
    for k in range(256):
        d, a, b, c = k >> 6, (k >> 4) & 3, (k >> 2) & 3, k & 3
        pairs = (a == b) + (a == c) + (b == c)
        vp = not pairs and d == c
        table.append(((3*weight+1)*vp - pairs)*(weight+1) + (not pairs))
    return tuple(table)


def _value(t, base, table):
    d, a, b, c, i, j, k, l, w = t
    return w * table[(((base[d]+i) & 3) << 6) | (((base[a]+j) & 3) << 4) |
                     (((base[b]+k) & 3) << 2) | ((base[c]+l) & 3)]


class Placement:
    """Use bit sets of occupied scalar webs, never a single owner per slot."""
    def __init__(self, w, base=None):
        self.w = w
        self.pos = [-1] * w.count
        self.slots = [0] * w.limit
        self.score = 0
        self.cost = []
        if base is not None:
            for g, p in enumerate(base):
                self.put(g, p)
            self.refresh()

    def refresh(self):
        self.cost = [_value(t, self.pos, self.w.table) for t in self.w.terms]
        self.score = sum(self.cost)

    def put(self, g, p):
        w = self.w
        old = self.pos[g]
        first = w.start[g]
        for k in range(w.size[g]):
            u = 1 << (first + k)
            if old >= 0:
                self.slots[old+k] &= ~u
            if p >= 0:
                self.slots[p+k] |= u
        self.pos[g] = p

    def fits(self, g, p):
        w = self.w
        first = w.start[g]
        slots, adj = self.slots, w.adj
        if w.size[g] == 1:
            return not (slots[p] & adj[first])
        for k in range(w.size[g]):
            if slots[p+k] & adj[first+k]:
                return False
        return True

    def first(self, g, seq):
        w = self.w
        if w.size[g] == 1:
            busy, slots = w.adj[w.start[g]], self.slots
            for p in seq:
                if not slots[p] & busy:
                    return p
        else:
            for p in seq:
                if self.fits(g, p):
                    return p
        return -1

    def partial(self, g, p, style):
        """Lexicographic score on the assigned part of the hypergraph."""
        w, base = self.w, self.pos
        base[g] = p
        good = collision = distinct = dc = 0
        for tno in w.refs[g]:
            d, a, b, c, i, j, k, l, wt = w.terms[tno]
            x = (base[a]+j) & 3 if base[a] >= 0 else -1
            y = (base[b]+k) & 3 if base[b] >= 0 else -2
            z = (base[c]+l) & 3 if base[c] >= 0 else -3
            hit = (x == y) + (x == z) + (y == z)
            same = base[d] >= 0 and (base[d]+i) & 3 == z
            dc += same * wt
            collision += hit * wt
            if not hit and min(x, y, z) >= 0:
                good += same * wt
                distinct += wt
        base[g] = -1
        # In an outer product the operand panels need disjoint palettes.
        # Try both balanced 2+2 partitions as well as unconstrained orders.
        favour = 0
        if style in (0, 1, 2) and w.side[g]:
            bank = (p >> 1) & 1 if style == 0 else p & 1 if style == 1 else ((p+1) >> 1) & 1
            favour = int(bank == (w.side[g] < 0))
        return good, -collision, distinct, dc, favour, -p

    def greedy(self, attempt, seed):
        w = self.w
        for g in w.pinned:
            if not w.candidates[g] or not self.fits(g, w.lo[g]):
                return False
            self.put(g, w.lo[g])
        order, passive = w.active, w.passive
        if attempt % 6 in (1, 2, 4):
            # At pressure, place the high-degree webs (including inactive
            # values) before a short panel can fragment the remaining pool.
            if attempt % 6 == 1:
                order = sorted(w.active + w.passive,
                               key=lambda g: (-w.size[g], -w.degree[g], -w.mass[g], g))
            elif attempt % 6 == 2:
                order = sorted(w.active + w.passive,
                               key=lambda g: (-w.degree[g], -w.size[g], -w.mass[g], g))
            else:
                order = sorted(w.active + w.passive,
                               key=lambda g: (-w.degree[g] * (w.size[g]+1), -w.mass[g],
                                              _mix(g+seed+attempt*65537), g))
            passive = ()
        elif attempt:
            def key(g):
                rank = _mix(g+seed+attempt*65537)
                if attempt % 6 == 3:
                    return -w.size[g], -w.mass[g], rank
                if attempt % 6 == 5:
                    return -abs(w.side[g]), -w.mass[g], rank
                return -w.mass[g], -w.degree[g] if attempt & 1 else -w.size[g], rank
            order = sorted(order, key=key)
        for g in order:
            if not w.refs[g]:
                p = self.first(g, w.candidates[g])
                if p < 0:
                    return False
                self.put(g, p)
                continue
            best = None
            for seq in w.banks[g]:
                p = self.first(g, seq)
                if p < 0:
                    continue
                score = self.partial(g, p, attempt % 4)
                if best is None or score > best:
                    best, chosen = score, p
            if best is None:
                return False
            self.put(g, chosen)
        for g in passive:
            p = self.first(g, w.candidates[g])
            if p < 0:
                return False
            self.put(g, p)
        self.refresh()
        return True

    def delta(self, move):
        w = self.w
        if len(move) == 1:
            (g, p), = move
            old = self.pos[g]
            self.pos[g] = p
            diff = 0
            for i in w.refs[g]:
                diff += _value(w.terms[i], self.pos, w.table) - self.cost[i]
            self.pos[g] = old
            return diff
        changed, old = set(), []
        for g, p in move:
            changed.update(w.refs[g])
            old.append((g, self.pos[g]))
            self.pos[g] = p
        diff = 0
        for i in sorted(changed):
            diff += _value(w.terms[i], self.pos, w.table) - self.cost[i]
        for g, p in old:
            self.pos[g] = p
        return diff

    def commit(self, move):
        w = self.w
        affected = set()
        for g, p in move:
            self.put(g, p)
            affected.update(w.refs[g])
        for i in sorted(affected):
            v = _value(w.terms[i], self.pos, w.table)
            self.score += v - self.cost[i]
            self.cost[i] = v

    def chain(self, g, p, cap=12):
        """Exchange two physical colors over a connected Kempe component."""
        w, base = self.w, self.pos
        src = base[g]
        move, seen = [(g, p)], {g}
        for a, b in move:
            u = w.start[a]
            for v in _bits(w.adj[u] & self.slots[b]):
                h = w.owner[v]
                if h in seen:
                    continue
                if w.fixed[h] or w.size[h] != 1 or len(move) >= cap:
                    return ()
                seen.add(h)
                move.append((h, p if base[h] == src else src))
        return tuple(move)

    def exchange(self, g, p, depth):
        """Try a displacement, equal-sized swap, or 3-cycle over blockers."""
        w, base = self.w, self.pos
        start = w.start[g]
        bad = 0
        for k in range(w.size[g]):
            bad |= self.slots[p+k] & w.adj[start+k]
        if not bad:
            return ((g, p),)
        first = (bad & -bad).bit_length()-1
        h = w.owner[first]
        if (w.fixed[h] or w.size[h] != w.size[g] or base[h] != p
                or bad >> (w.start[h]+w.size[h])):
            return ()
        old = base[g]
        if old not in w.candidates[h]:
            return ()
        self.put(g, -1)
        result = ()
        if self.fits(h, old):
            result = ((g, p), (h, old))
        elif depth and w.size[g] == 1:
            for q in w.candidates[h]:
                if q == old or q == p or (q & 3) in (old & 3, p & 3):
                    continue
                blockers = self.slots[q] & w.adj[w.start[h]]
                if not blockers:
                    result = ((g, p), (h, q))
                    break
                if blockers & (blockers-1):
                    continue
                j = w.owner[blockers.bit_length()-1]
                if not w.fixed[j] and w.size[j] == 1 and self.fits(j, old):
                    result = ((g, p), (h, q), (j, old))
                    break
        self.put(g, old)
        return result

    def evict_two(self, g, p):
        """Relocate up to two distinct occupants, including mixed tuple sizes.

        All probes are transactional. Reserve g first, test both placement
        orders, and prefer same-bank holes for the evicted values.
        """
        w = self.w
        bad = 0
        for k in range(w.size[g]):
            bad |= self.slots[p+k] & w.adj[w.start[g]+k]
        blockers = sorted({w.owner[i] for i in _bits(bad)})
        if not 1 <= len(blockers) <= 2 or any(w.fixed[h] or h == g for h in blockers):
            return ()
        old = [(h,self.pos[h]) for h in [g]+blockers]
        best, move = 0, ()
        for order in (blockers, blockers[::-1]) if len(blockers) == 2 else (blockers,):
            try:
                for h in blockers:
                    self.put(h,-1)
                if not self.fits(g,p):
                    continue
                self.put(g,p)
                for h in order:
                    orig = dict(old)[h]
                    q = self.first(h,w.banks[h][orig & 3])
                    if q < 0:
                        q = self.first(h,w.candidates[h])
                    if q < 0:
                        break
                    self.put(h,q)
                else:
                    cand = tuple((h,self.pos[h]) for h,_ in old)
                    for h,prev in old:
                        self.put(h,prev)
                    gain = self.delta(cand)
                    if gain > best:
                        best, move = gain, cand
            finally:
                for h,prev in old:
                    self.put(h,prev)
        return move

    def improve(self, steps, round_no, seed, budget):
        w, base = self.w, self.pos
        perfect = w.table[24] * sum(t[-1] for t in w.terms)
        ordered = w.active
        for step in range(steps):
            changed = False
            if round_no or step:
                ordered = sorted(w.active, key=lambda g: _mix(g+seed+step*313+round_no*10007))
            for g in ordered:
                if self.score == perfect or budget <= 0:
                    return
                if all(self.cost[i] == w.terms[i][-1]*w.table[24] for i in w.refs[g]):
                    continue
                old = base[g]
                best, chosen = 0, ()
                for k in range(4):
                    opts = w.banks[g][k]
                    if k == old & 3 or not opts:
                        continue
                    p = self.first(g, opts)
                    if p >= 0:
                        move = ((g, p),)
                        diff = self.delta(move)
                        if diff > best:
                            best, chosen = diff, move
                if chosen:
                    self.commit(chosen)
                    changed = True
                    continue
                if step == 0 and steps > 1:
                    continue
                # Bounded, repeatable search. Never stop on a wall clock.
                for k in range(4):
                    opts = w.banks[g][k]
                    if k == old & 3 or not opts:
                        continue
                    start = (round_no*13 + step*7 + g) % len(opts)
                    for j in range(min(len(opts), 8 if step <= 1 else 16)):
                        p = opts[(start+j) % len(opts)]
                        budget -= 1
                        move = self.exchange(g, p, step > 1)
                        if not move and w.size[g] == 1:
                            move = self.chain(g, p)
                        if not move and step >= 2 and j < 3 and round_no >= 2:
                            move = self.evict_two(g, p)
                        if move:
                            diff = self.delta(move)
                            if diff > best:
                                best, chosen = diff, move
                        if budget <= 0:
                            break
                if chosen:
                    self.commit(chosen)
                    changed = True
            if not changed and step >= 2:
                return

    def compact(self):
        w = self.w
        order = sorted(w.active + w.passive, key=lambda g: (-self.pos[g]-w.size[g], g))
        for g in order:
            old = self.pos[g]
            seq = w.banks[g][old & 3] if w.refs[g] else w.candidates[g]
            p = self.first(g, seq)
            if 0 <= p < old:
                self.put(g, p)
        return max((p+s for p, s in zip(self.pos, w.size)), default=0)


def _search(fn, limit, policy, mode, restarts, seed):
    w = Webs(fn, limit, policy, mode)
    evidence = dict(groups=w.count, active=len(w.active), pinned=len(w.pinned),
                    tuples=sum(n > 1 for n in w.size), edges=w.edge_count,
                    distinct_terms=len(w.terms))
    if not w.active or not all(w.candidates):
        return None, evidence
    best, best_key = None, None
    orig = _metrics(fn.fmas, fn.reg)
    # The original is also a legal seed at high pressure. Greedy placements
    # may fragment a narrow pool even when a valid solution is known.
    tabu = deque(maxlen=8)
    rounds = range(restarts)
    for k in rounds:
        if k == 1 and fn.treg <= limit:
            q = Placement(w, w.lo)
        elif k >= 5 and k % 2 and best is not None:
            q = Placement(w, best)
            # Deterministic tabu perturbation of the best complete coloring.
            # Only an improving, fully validated snapshot can escape.
            changed = 0
            for g in sorted(w.active, key=lambda i: _mix(seed+k*271+i)):
                if g in tabu or w.size[g] != 1:
                    continue
                for j in range(1, 4):
                    seq = w.banks[g][(q.pos[g]+j) & 3]
                    if not seq:
                        continue
                    m = q.chain(g, seq[_mix(k+g+seed) % len(seq)], cap=24)
                    if m:
                        q.commit(m)
                        tabu.append(g)
                        changed += 1
                        break
                if changed >= 3:
                    break
        else:
            q = Placement(w)
            if not q.greedy(k if k == 0 else k-1, seed):
                continue
        q.improve(4 if k <= 2 else 3, k, seed, min(5800 if k >= 4 else 2900, 96*len(w.active)))
        peak = q.compact()
        key = (q.score, -peak)
        if best_key is not None and key <= best_key:
            continue
        candidate = w.assignment(q.pos)
        after = _metrics(fn.fmas, candidate)
        if not _better(after, orig):
            continue
        best_key, best = key, list(q.pos)
        if after["hits"] == after["n"] and peak <= fn.treg:
            break
    return (w.assignment(best) if best is not None else None), evidence


# Instruction checks apply to actual MachineFunctions, never the LLVM IR block.
# In particular a word boundary does NOT delimit '_BST4_IDX'.
_BANNED = re.compile(
    r"B256|B512|SPILL|PRIVATE|\.fake|VOLATILE|EARLY[._]FMOVC[._]BST2|"
    r"(?:^|\b)FMA[._][\w.]*BST[._]?4|(?:^|\b)LSU[._][\w.]*BST[._]?[34]|"
    r"SQMMA|WMMA|TF32|BF16|FP16|BFLOAT16|FLOAT16|__half|"
    r"(?:^|[._\s])(?:HHHH|BBBB|H16|F16|HALF)(?=[._\s]|$)|"
    r"(?:misaligned|unaligned)|(?<![A-Z0-9])(?:DFDIV|DDIV|FDIV[._]?(?:D|F?64)|"
    r"DIV[._]F64|F64[._]DIV|__divdf3)\w*|\bfdiv\b[^\n]*\bdouble\b", re.I)
# Restrict the complex opcode checks to the opcode. Scan the complete
# operand/MMO text for precision changes, frame references and unsafe flags.
_EXTRA = re.compile(
    r"SPILL|PRIVATE|\.FAKE|\bVOLATILE\b|MISALIGNED|UNALIGNED|SQMMA|WMMA|TF32|"
    r"BF16|FP16|BFLOAT16|FLOAT16|__HALF|%STACK\.|%FIXED-STACK\.|DFDIV|__DIVDF3|"
    r"\bFDIV\b[^\n]*\bDOUBLE\b")
_WIDE = re.compile(r"LMA_(LD|ST)_(B128|[UBFS]64)(?:_BST([12]))?_(IDX|NOIDX)$")
_WIDE_G13 = re.compile(r"LMA_(LD|ST)_(B128|[UBFS]64)(?:_BST([1-4]))?_(IDX|NOIDX)$")
_SCALAR4 = re.compile(r"LMA_(?:LD|ST)_U32_BST4(?:_|$)")
_DUMP_START = re.compile(r"^# Machine code for function ([^:\s]+):")
_DUMP_END = re.compile(r"^# End machine code for function (\S+)\.\s*$")


_G13_LOAD = re.compile(r"LMA_LD_(B128|U32)_BST([34])_(IDX|NOIDX)$")


def _g13_burst(name, tag, operands, raw):
    """Only the named load classes may pass. Never whitelist stores by symbol."""
    if not re.search(r"BST_?[34]", tag):
        return False
    if not (tag.startswith("LMA_") or re.search(r"(?:^|_)ST(?:_|$)", tag)):
        return False
    m = _G13_LOAD.fullmatch(tag)
    _need(m, f"{name} forbidden burst {tag}")
    width, count, kind = m.groups()
    count = int(count)
    # MP31 uses a padded 16-word class for some 12-result loads.
    sizes = {(4 if width == "B128" else 1)*count}
    if count == 3 and width == "B128":
        sizes.add(16)
    lhs, sep, _ = _code(raw).partition("=")
    regs = _TEMP.findall(lhs)
    if width == "U32" and not regs and re.fullmatch(r"\s*(?:renamable )?\$attr\d+(?:_attr\d+)+\s*",lhs):
        r = tuple(map(int,re.findall(r"\d+",lhs)))
        suffix = ""
        _need(sep and r == tuple(range(r[0],r[0]+count)) and r[-1]<256,
              f"{name} invalid attr destination {tag}")
    else:
        _need(sep and len(regs) == 1, f"{name} invalid burst destination {tag}")
        r, suffix = _temp(regs[0])
    _need(not suffix and len(r) in sizes, f"{name} bad tuple length {tag}: {len(r)}")
    fields = operands.partition("::")[0].split(",")
    pos = 2 if kind == "IDX" else 0
    align = 16 if width == "B128" else 4
    # As in audit_v7.py, IDX carries an index and mode before offset/stride.
    if pos:
        _need(len(fields) >= 4 and re.search(r"\$(?:temp|attr|sh)\d+", fields[0])
              and re.fullmatch(r"\s*(?:0x[0-4]|[0-4])\s*", fields[1]),
              f"{name} noncanonical IDX {tag}")
    for i in (pos, pos+1):
        try:
            x = int(fields[i].strip(), 0)
        except (ValueError, IndexError) as exc:
            raise VerificationError(f"{name} invalid {tag} offset/stride") from exc
        _need(x % align == 0, f"{name} misaligned_lma {tag} field {i}={x}")
    return True


def _audit_line(name, op, operands, raw, profile):
    tag = op.upper().replace(".", "_")
    if _BANNED.search(tag) or _EXTRA.search(raw.upper()) or "_FAKE" in tag:
        raise VerificationError(f"{name} forbidden MIR: {raw.strip()[:190]}")
    if tag.startswith("INLINEASM") and (profile == "train" or
            not re.search(r'\bINLINEASM\s+&?""(?=\s|,|$)', raw)):
        raise VerificationError(f"{name} unsupported inline assembly")
    if tag.startswith("LMA_"):
        if _SCALAR4.match(tag):
            if profile not in ("train", "infer-g13", "infer-g15", "infer-g9"):
                raise VerificationError(f"{name} forbidden scalar burst {op}")
            sm = re.fullmatch(r"LMA_(LD|ST)_U32_BST4_(IDX|NOIDX)", tag)
            _need(sm, f"{name} unknown U32_BST4 {op}")
            s0 = int(sm[1] == "ST") + 2 * int(sm[2] == "IDX")
            sfields = operands.partition("::")[0].split(",")
            for si in (s0, s0 + 1):
                try:
                    sv = int(sfields[si].strip(), 0)
                except (ValueError, IndexError) as exc:
                    raise VerificationError(f"{name} undecodable U32_BST4 offset/stride {op}") from exc
                _need(sv % 4 == 0, f"{name} misaligned_lma {op} field {si}={sv}")
        if re.match(r"LMA_(LD|ST)_\w*?(?:128|64)(?:_|$)", tag):
            m = (_WIDE_G13 if profile in ("infer-g13", "infer-g15") else _WIDE).fullmatch(tag)
            _need(m, f"{name} banned or unknown wide LMA {op}")
            start = int(m[1] == "ST") + 2 * int(m[4] == "IDX")
            alignment = int(m[2][1:]) // 8
            fields = operands.partition("::")[0].split(",")
            for i in range(start, start + (2 if int(m[3] or 1) >= 2 else 1)):
                try:
                    value = int(fields[i].strip(), 0)
                except (ValueError, IndexError) as exc:
                    raise VerificationError(f"{name} undecodable LMA offset/stride {op}") from exc
                _need(value % alignment == 0, f"{name} misaligned_lma {op} field {i}={value}")


def _fma_trace(lines):
    # The late scheduler can permute BBs, change fences and introduce KILLs.
    # Compare the multiset of FMA forms, all physical operands and all
    # non-fence modifiers to detect a stale or unrelated compiler log.
    rows = []
    for line in lines:
        if "FMA_" not in line:
            continue
        code = _code(line)
        op = re.search(r"\bFMA_\w+", code)
        if op:
            imm = re.findall(r",\s*(-?\d+)\b", code)
            rows.append((op[0], tuple(re.findall(r"\$\w+", code)),
                         tuple(imm[:1] + imm[4:])))
    return hashlib.sha256(repr(sorted(rows)).encode("ascii")).hexdigest()


def _audit_function(fn, profile):
    _need(profile in ("strict", "train", "infer", "infer-g13", "infer-g15", "infer-g9"), "invalid audit profile")
    if re.search(r"(?m)^\s*(?:stackSize|localFrameSize):\s*[1-9]|"
                 r"^\s*(?:stack|fixedStack):[ \t]*(?![ \t]*\[\])(?:\n[ \t]+-|[ \t]*\[\s*\{)",
                 fn.head):
        raise VerificationError(fn.name + " nonempty stack frame")
    for ins in fn.ins:
        _audit_line(fn.name, ins.op, ins.rhs, ins.raw, profile)
    return dict(TREG=fn.treg, SREG=fn.sreg, instructions=len(fn.ins),
                fma_trace=_fma_trace(i.raw for i in fn.ins),
                barriers=sum(x.op.replace(".", "_") == "ASYNC_SYNC" for x in fn.ins),
                misaligned_lma=0, banned_MIR=0, DFDIV=0)


def audit_mir(text, *, profile="strict"):
    """Audit postmisched YAML, including functions with zero eligible FMAs."""
    return {name: _audit_function(Function(name, s, 1), profile)
            for name, s in _documents(text) if name}


def audit_scheduled(text, *, profile="strict"):
    """Audit llc -print-after=mtgpu-linear-scan-fence-setting stderr."""
    _need(profile in ("strict", "train", "infer", "infer-g13", "infer-g15", "infer-g9"), "invalid audit profile")
    result = {}
    active = None
    for line in text.splitlines():
        if line.startswith("# Machine code"):
            m = _DUMP_START.match(line)
            _need(m and active is None and m[1] not in result,
                  "malformed, nested or duplicate MIR dump")
            active = m[1]
            tmax = smax = n = bars = 0
            fma_rows = []
            continue
        if line.startswith("# End machine"):
            m = _DUMP_END.match(line)
            _need(m and active and active == m[1] and n > 0, "incomplete MIR dump")
            result[active] = dict(TREG=tmax, SREG=smax, instructions=n, barriers=bars,
                                  fma_trace=_fma_trace(fma_rows),
                                  banned_MIR=0, misaligned_lma=0, DFDIV=0)
            active = None
            continue
        if not active:
            continue
        s = line.strip()
        if not s or s.startswith((";", "#", "bb.", "successors:", "Predecessors:", "}")):
            continue
        smax = max(smax, max(map(int, _SH.findall(s)), default=-1)+1)
        for tok in _TEMP.finditer(_code(s)):
            tmax = max(tmax, _temp(tok[0])[0][-1]+1)
        if s.startswith(("liveins:", "Function Live Ins:", "Live Ins:", "Function Live Outs:",
                         "Frame Objects:", "fi#", "Jump Tables:", "Constant Pool:")):
            continue
        rhs = _code(s).partition("=")[2].strip() if "=" in s else _code(s).strip()
        if not rhs:
            continue
        op = _OP.match(rhs)
        _need(op, f"{active} unknown scheduled line {s[:115]}")
        _audit_line(active, op[1], rhs[op.end():], s, profile)
        if op[1].startswith("FMA_"):
            fma_rows.append(s)
        n += 1
        bars += int(op[1].replace(".", "_") == "ASYNC_SYNC")
    _need(result and active is None, "missing or truncated scheduled MIR")
    return result


def _optimize(fn, limit, policy, mode, restarts, seed, profile):
    _audit_function(fn, profile)
    before = _metrics(fn.fmas, fn.reg)
    failures, trials = [], {}
    winner, method = fn, "identity"
    if mode != "identity" and not fn.frozen and fn.fmas and before["hits"] < before["n"]:
        for level in (("web", "global") if mode == "web" else ("global",)):
            try:
                proposed, trials[level] = _search(fn, limit, policy, level, restarts, seed)
                if proposed is None:
                    failures.append(level + " found no strict improvement")
                    continue
                out = Function(fn.name, fn.render(proposed), 1)
                _structural(fn, out, limit, policy, None)
                _audit_function(out, profile)
                if not _better(_metrics(fn.fmas, out.reg), before):
                    raise VerificationError("no strict objective improvement")
                winner, method = out, level
                break
            except VerificationError as err:
                failures.append(f"{level}: {err}")
    _need(winner.treg <= limit, f"{fn.name} TREG {winner.treg} exceeds ceiling {limit}")
    after = _metrics(fn.fmas, winner.reg)
    info = dict(status="recolored" if method != "identity" else "unchanged",
                mode=method, reason=fn.frozen or "; ".join(failures), search=trials,
                isomorphism_verified=True, orig_treg=fn.treg, new_treg=winner.treg,
                pool_size=limit, n_fmas=len(fn.fmas), hot_fmas=before["hot_n"],
                basic_blocks=len(fn.blocks), instructions=len(fn.ins), sreg_used=fn.sreg,
                changed_operands=sum(a != b for a, b in zip(fn.reg, winner.reg)),
                banned_MIR=0, misaligned_lma=0, DFDIV=0)
    pure = [t for t in fn.fmas if min(t[:4]) >= 0]
    info["attr_fmas"] = len(fn.fmas)-len(pure)
    info["temp_before"] = _metrics(pure, fn.reg)
    info["temp_after"] = _metrics(pure, winner.reg)
    info["objective"] = "temp+attr"
    for prefix, values in (("before_", before), ("after_", after)):
        for key in sorted(values):
            info[prefix+key] = values[key]
    return winner, info


# Scheduling is a separate proof, before recoloring. Only packet loads
# move, always toward the beginning of the same block, over pure ALU work.
# In particular even *independent* FP operations keep their mutual order.
_SCHED_ALU = re.compile(r"(?:FMA__DST0_FFFF|FMUL__DST0_FFF|FADD__DST0_FFF|"
                        r"MOV_DST0_FF|I(?:ADD|MUL|MADD)_[SU](?:32|64)|"
                        r"ISEXT_S64_S32|BIT_(?:ROT_LS[RL]|LUT_(?:AND|OR|XOR))_DST0_FFF|"
                        r"BIT_LSL_OR_DST0_FFFF)$")
_SCHED_LD = re.compile(r"(?:LSU_LD_B128_BASE(?:_OFF(?:DIS)?)?(?:_BLYIMM_BLXIMM_STRIDEIMM)?|"
                       r"LMA_LD_B128(?:_BST[1-4])?_(?:NOIDX|IDX))$")
_SCHED_REG = re.compile(r"\$[A-Za-z_][\w.]*")


def _sched_class(ins):
    if (ins.locked or ins.header or ins.targets or ins.early or ins.unread or
            ins.links or "@" in ins.code or "implicit-def" in ins.code or
            not ins.defs or any(t.suffix for t in ins.ops)):
        return 0
    if not all(re.fullmatch(r"\$(?:temp\d+(?:_temp\d+)*|pe|(?:sh|attr|const)\d+(?:_(?:sh|attr|const)\d+)*)", r)
               for r in _SCHED_REG.findall(ins.code)):
        return 0
    if _SCHED_ALU.fullmatch(ins.op) and "::" not in ins.raw:
        return 1
    if _SCHED_LD.fullmatch(ins.op) and not re.search(
            r"(?i)atomic|volatile|ordered|acquire|release|store|fence|syncscope", ins.raw):
        return 2
    return 0


def _sched_effects(fn, ins):
    # No destination other than a full temp is admitted. Kill acts as a
    # write for motion, preventing a stale kill flag after a read/read swap.
    reads = {fn.reg[i] for i in ins.uses}
    writes = {fn.reg[i] for i in ins.defs}
    for t in ins.ops:
        if "killed" in t.flags:
            writes.update(t.regs)
    return reads,writes


def _schedule_fn(fn):
    lines = list(fn.lines)
    moves = crossed = 0
    if not fn.frozen:
        for bb in fn.blocks:
            if bb.weight <= 1:
                continue
            seq = list(bb.ins)
            cls = {i:_sched_class(i) for i in seq}
            rw = {i:_sched_effects(fn,i) for i in seq}
            for j,ld in enumerate(bb.ins):
                if cls[ld] != 2:
                    continue
                lr,lw = rw[ld]
                a = j
                while a and j-a < 64 and cls[seq[a-1]] == 1:
                    ar,aw = rw[seq[a-1]]
                    if lw & (ar|aw) or lr & aw:
                        break
                    a -= 1
                if a < j:
                    moves += 1
                    crossed += j-a
                    seq.insert(a,seq.pop(j))
            for dst,src in zip(bb.ins,seq):
                lines[dst.idx] = src.raw
    return fn.head+"".join(lines),dict(hoisted=moves,crossed=crossed)


def _edge_words(ins):
    """Verifier decoder independent of the scheduler's use/def vectors."""
    rd,wr = set(),set()
    left,sep,right = ins.code.partition("=")
    _need(sep and len(_TEMP.findall(left)) == 1 and
          len(_SCHED_REG.findall(left)) == 1, "non-temp destination in motion")
    for field in right.split(","):
        for tok in _SCHED_REG.findall(field):
            words = set(tok[1:].split("_"))
            rd.update(words)
            if re.search(r"\b(?:killed|def|dead)\b",field):
                wr.update(words)
    wr.update(_TEMP.findall(left)[0][1:].split("_"))
    return rd,wr


def verify_schedule_equiv(before, after):
    """Check every inversion against the full RAW, WAR, WAW and order DAG.

    Ordered occurrences handle identical text. Exact reconstruction covers
    labels, metadata, live-ins, blank lines, headers and successor lists.
    """
    docs,other = _documents(before),_documents(after)
    _need(len(docs)==len(other), "schedule document count")
    for (name,src),(k,out) in zip(docs,other):
        _need(k == name, "schedule function order")
        if src == out:
            continue
        _need(name is not None, "schedule changed IR")
        f,g = Function(name,src),Function(name,out)
        _need(not f.frozen and len(f.blocks)==len(g.blocks), "frozen function or changed CFG")
        lines = list(f.lines)
        for a,b in zip(f.blocks,g.blocks):
            _need(a.label==b.label and len(a.ins)==len(b.ins), "schedule crossed block")
            original = {}
            for i,x in enumerate(a.ins):
                original.setdefault(x.raw,deque()).append(i)
            perm = []
            for dst,y in zip(a.ins,b.ins):
                q = original.get(y.raw)
                _need(q, f"{name} new, lost or changed instruction")
                perm.append(q.popleft())
                lines[dst.idx]=y.raw
            hi = -1
            for j,idx in enumerate(perm):
                if idx < hi:
                    late = a.ins[idx]
                    _need(_sched_class(late)==1, "memory, control or fence order")
                    rd,wr = _edge_words(late)
                    for old in perm[:j]:
                        if old <= idx:
                            continue
                        early = a.ins[old]
                        _need(_sched_class(early)==2, "motion outside whitelist")
                        r,w=_edge_words(early)
                        _need(not (wr & r or rd & w or wr & w),
                              f"{name} bb.{a.label} RAW/WAR/WAW or kill edge {idx}->{old}")
                hi=max(hi,idx)
        _need(f.head+"".join(lines)==out, "schedule changed non-instruction bytes")
    return True


def schedule_ilp_mir(text, *, profile="strict"):
    parts,report=[],{}
    for name,doc in _documents(text):
        if name:
            fn=Function(name,doc)
            _audit_function(fn,profile)
            doc,report[name]=_schedule_fn(fn)
        parts.append(doc)
    scheduled="".join(parts)
    verify_schedule_equiv(text,scheduled)
    return scheduled,report


def _run(text, *, mode="web", max_treg=None, allow_extra_regs=0, caps=None,
         tuple_align="exact", restarts=4, hot_weight=10, seed=310,
         profile="strict", need_view=False, schedule_ilp=False):
    if schedule_ilp:
        _need(mode == "web", "scheduling requires web mode")
        text, moves = schedule_ilp_mir(text, profile=profile)
    _need(mode in ("web", "global", "identity") and tuple_align in ("exact", "bank"), "invalid solver mode")
    _need(type(restarts) is int and 1 <= restarts <= 256 and type(seed) is int,
          "invalid restarts or seed")
    _need(type(hot_weight) is int and 1 <= hot_weight <= 1000, "invalid hot weight")
    docs = _documents(text)
    _check_caps(docs, caps)
    output, view, stats = [], [], {}
    for name, doc in docs:
        if name is None:
            output.append(doc)
            view.append(doc)
            continue
        fn = Function(name, doc, hot_weight)
        limit = _limit(name, fn.treg, max_treg, allow_extra_regs, caps)
        result, info = _optimize(fn, limit, tuple_align, mode, restarts, seed, profile)
        if schedule_ilp:
            info["schedule"]=moves[name]
        output.append(result.chunk)
        if need_view:
            view.append(result.transport())
        stats[name] = info
    return "".join(output), stats, "".join(view) if need_view else None


def recolor_mir_file(mir_text, *, tuple_align_mode=None, **options):
    """Return (verified MIR text, per-function deterministic statistics)."""
    if tuple_align_mode is not None:
        options["tuple_align"] = tuple_align_mode
    new, stats, _ = _run(mir_text, **options)
    return new, stats


def recolor_mir(mir_text, *, extra_regs=None, **options):
    """Compatibility wrapper for the single-kernel W5 Python API."""
    if extra_regs is not None:
        options["allow_extra_regs"] = extra_regs
    text, stats = recolor_mir_file(mir_text, **options)
    real = [s for k, s in sorted(stats.items()) if not k.endswith("_ConstCalcProg")]
    return text, real[0] if len(real) == 1 else stats


# A small bounded MessagePack codec. ELF processing is always on bytes, with
# sizes checked before slicing. No dependency on host byte order or PyYAML.
def mp_decode(data, p=0):
    """Decode one object at p and return (value, next_offset)."""
    n = len(data)
    _need(type(p) is int and 0 <= p < n, "invalid MessagePack offset")

    def take(k):
        nonlocal p
        if not 0 <= k <= n - p:
            raise VerificationError("truncated MessagePack")
        pos = p
        p += k
        return data[pos:p]

    def read(depth):
        nonlocal p
        if depth > 64 or p >= n:
            raise VerificationError("deep or truncated MessagePack record")
        c = data[p]
        p += 1
        if c <= 127 or c >= 224:
            return c if c <= 127 else c - 256
        if c in (192, 194, 195):
            return None if c == 192 else c == 195
        if 204 <= c <= 211:
            return int.from_bytes(take(1 << ((c-204) % 4)), "big", signed=c >= 208)
        if c == 202 or c == 203:
            return struct.unpack(">f" if c == 202 else ">d", take(4 if c == 202 else 8))[0]
        if 160 <= c <= 191 or 196 <= c <= 198 or 217 <= c <= 219:
            length = c & 31 if c <= 191 else int.from_bytes(
                take(1 << (c - (196 if c <= 198 else 217))), "big")
            b = take(length)
            if 196 <= c <= 198:
                return bytes(b)
            try:
                return b.decode("utf-8")
            except UnicodeError as err:
                raise VerificationError("invalid UTF-8 in MTGPU note") from err
        if 128 <= c <= 159 or 220 <= c <= 223:
            length = c & 15 if c < 160 else int.from_bytes(take(2 << (c & 1)), "big")
            _need(length <= n-p and length <= 1000000, "implausible MessagePack length")
            if 144 <= c <= 159 or c in (220, 221):
                return [read(depth+1) for _ in range(length)]
            out = {}
            for _ in range(length):
                k = read(depth+1)
                _need(type(k) is str and k not in out, "invalid/duplicate note key")
                out[k] = read(depth+1)
            return out
        raise VerificationError(f"unsupported MTGPU MessagePack tag {c:#x}")

    value = read(0)
    return value, p


def mp_encode(v):
    """Canonical encoding for the subset used by MUSA 5.2 kernel notes."""
    def number(x, code, widths, signed=False):
        for i, size in enumerate(widths):
            try:
                return bytes((code+i,)) + x.to_bytes(size, "big", signed=signed)
            except OverflowError:
                continue
        raise VerificationError("MessagePack integer out of range")

    if v is None:
        return b"\xc0"
    if type(v) is bool:
        return b"\xc3" if v else b"\xc2"
    if type(v) is int:
        if -32 <= v <= 127:
            return bytes((v & 255,))
        return number(v, 208 if v < 0 else 204, (1, 2, 4, 8), v < 0)
    if type(v) is float:
        return b"\xcb" + struct.pack(">d", v)
    if isinstance(v, (str, bytes, bytearray)):
        binary = not isinstance(v, str)
        data = bytes(v) if binary else v.encode("utf-8")
        n = len(data)
        tag = (bytes((160+n,)) if not binary and n < 32
               else number(n, 196 if binary else 217, (1, 2, 4)))
        return tag + data
    if isinstance(v, (dict, list, tuple)):
        n, mapping = len(v), isinstance(v, dict)
        hdr = (bytes(((128 if mapping else 144)+n,)) if n < 16 else
               number(n, 222 if mapping else 220, (2, 4)))
        if mapping:
            _need(all(type(k) is str for k in v), "non-string note key")
            return hdr + b"".join(mp_encode(k)+mp_encode(v[k]) for k in sorted(v))
        return hdr + b"".join(mp_encode(x) for x in v)
    raise VerificationError("unsupported MessagePack type")


def _a4(x):
    return (x+3) & ~3


def _record(name, kind, desc):
    return (struct.pack("<III", len(name), len(desc), kind)
            + name + bytes(-len(name) % 4) + desc + bytes(-len(desc) % 4))


class Elf:
    """Reader for little-endian EM_MTGPU ELF64. Only ET_REL is writable."""
    def __init__(self, data, *, linked=False):
        self.data = data
        _need(len(data) >= 64 and data[:7] == b"\x7fELF\x02\x01\x01", "expected ELF64 LE v1")
        et, em, ver, _, ph, off, flags, hdr, _, pn, es, en, index = struct.unpack_from(
            "<HHIQQQIHHHHHH", data, 16)
        _need(em == 253 and ver == 1 and hdr == 64 and et in ((2, 3) if linked else (1,)),
              "bad MTGPU ELF header or file type")
        _need(linked or not ph and not pn, "program headers on a relocatable object")
        _need(off >= 64 and es == 64 and en > 1 and index < en and off+en*es <= len(data),
              "bad ELF section table")
        self.flags, self.off = flags, off
        self.sections = [struct.unpack_from("<IIQQQQIIQQ", data, off+i*64) for i in range(en)]
        self.records = []
        self.symbols = {}
        ranges = [(0, 64), (off, off+en*es)]
        for j, sec in enumerate(self.sections):
            _, typ, sflags, _, start, size, link, info, alignment, stride = sec
            _need(not alignment or alignment & (alignment-1) == 0, "bad ELF alignment")
            if typ in (0, 8) or size == 0:
                continue
            end = start+size
            _need(start >= 64 and end <= len(data), "section outside ELF")
            if not linked:
                ranges.append((start, end))
            if typ == 7:
                _need(alignment in (0, 1, 2, 4, 8) and start % max(4, alignment) == 0
                      and not sflags & 4, "bad note alignment or executable note")
                self._notes(j, start, end)
            if typ in (2, 11):
                _need(0 < link < en and self.sections[link][1] == 3 and stride == 24
                      and not size % 24, "bad symbol table")
                strings = self.sections[link]
                lo, hi = strings[4], strings[4]+strings[5]
                _need(hi <= len(data), "bad symbol strings")
                for pos in range(start, end, 24):
                    st, _, _, target, val, length = struct.unpack_from("<IBBHQQ", data, pos)
                    if not (st and 0 < target < en and self.sections[target][2] & 4 and length):
                        continue
                    sec2 = self.sections[target]
                    rel = val - sec2[3]
                    _need(0 <= rel <= sec2[5]-length and sec2[1] == 1, "bad code extent")
                    endname = data.find(b"\0", lo+st, hi)
                    _need(lo+st < endname < hi, "bad symbol name")
                    nm = data[lo+st:endname].decode("utf-8")
                    span = (sec2[4]+rel, length)
                    _need(nm not in self.symbols or self.symbols[nm] == span, "ambiguous code symbol")
                    self.symbols[nm] = span
        ranges.sort()
        _need(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "overlapping ELF sections")
        _need(self.records and (linked or len(self.records) == 1), "missing/ambiguous MTGPU note")
        self.kernels = {}
        for j, begin, end, raw, kind, doc in self.records:
            _need(type(doc) is dict and type(doc.get("mtgpu.kernels")) is list
                  and doc["mtgpu.kernels"], "empty/malformed MTGPU kernel directory")
            for rec in doc["mtgpu.kernels"]:
                _need(type(rec) is dict, "malformed kernel record")
                name = rec.get(".name")
                _need(type(name) is str and name and name not in self.kernels,
                      "missing or duplicate note kernel name")
                _need(name in self.symbols, f"{name} absent executable symbol")
                self.kernels[name] = rec
            if not linked:
                for s in self.sections:
                    _need(not (s[1] in (4, 9) and s[7] == j), "relocation targets MTGPU note")

    def _notes(self, j, start, stop):
        data = self.data
        while start < stop:
            _need(start+12 <= stop, "truncated SHT_NOTE record")
            ns, ds, kind = struct.unpack_from("<III", data, start)
            pos = start+12
            desc = pos+_a4(ns)
            end = desc+_a4(ds)
            _need(ns and end <= stop, "invalid ELF note extent")
            raw = data[pos:pos+ns]
            if raw.rstrip(b"\0") == b"MTGPU":
                _need(kind == 64 and ds, "wrong MTGPU note type or empty payload")
                payload = data[desc:desc+ds]
                doc, consumed = mp_decode(payload)
                _need(consumed == ds, "unconsumed MTGPU payload bytes")
                self.records.append((j, start, end, raw, kind, doc))
            start = end

    def code(self, name):
        start, size = self.symbols[name]
        return self.data[start:start+size]

    def replace_note(self, doc):
        j, begin, end, raw, kind, _ = self.records[0]
        sec = self.sections[j]
        start, stop = sec[4], sec[4]+sec[5]
        # Unrelated records in this same SHT_NOTE are part of the output.
        contents = (self.data[start:begin] + _record(raw, kind, mp_encode(doc))
                    + self.data[end:stop])
        b = bytearray(self.data)
        b.extend(bytes(-len(b) % 8))
        new = len(b)
        b.extend(contents)
        struct.pack_into("<QQ", b, self.off+j*64+24, new, len(contents))
        return bytes(b)


def _integer(rec, field):
    value = rec.get(field)
    _need(type(value) is int and value >= 0, f"{rec.get('.name')} missing/invalid {field}")
    return value


def _resources(rec, *, helper=False):
    name = rec[".name"]
    _need(_integer(rec, ".arch_id") == 310, name + " wrong architecture")
    _need(_integer(rec, ".private_memory_size") == 0, name + " nonzero private memory")
    _need(not rec.get(".has_sqmma_conv", False), name + " SQMMA resource")
    for field in sorted(rec):
        if "spill" in field.lower() or "private" in field.lower():
            _need(_integer(rec, field) == 0, f"{name} nonzero {field}")
    t = _integer(rec, ".temp_reg_count")
    s = _integer(rec, ".shared_reg_count")
    _need((0 if helper else 1) <= t <= 256, name + " invalid TREG")
    _need(s <= 512, name + " invalid SREG")
    if ".temp_reg_max_num" in rec:
        _need(t <= _integer(rec, ".temp_reg_max_num"), name + " TREG exceeds launch bound")
    fields = (".shared_memory_size", ".local_memory_size", ".group_segment_fixed_size")
    sizes = [_integer(rec, k) for k in fields if k in rec]
    _need(bool(sizes), name + " missing LDS size")
    return t, s, max(sizes)


def _arg_size(rec, profile):
    args = rec.get(".args")
    name = rec[".name"]
    _need(type(args) is list and all(type(a) is dict and type(a.get(".kind")) is int
                                   for a in args), name + " invalid .args")
    if profile in ("infer-g13", "infer-g15", "infer-g9"):
        _need(all("griddim" not in str(a).lower() for a in args), name + " gridDim argument")
    base = None
    size = 0
    for item in args:
        if item[".kind"] != 18:
            continue
        b = item.get(".argBase")
        _need(type(b) is dict, name + " invalid argBase")
        offset, length, alignment, bank = (_integer(b, fld) for fld in
                                            (".offset", ".size", ".align", ".reg_bank"))
        if base is None:
            base, arg_bank = offset*4, bank
        _need(length > 0 and alignment > 0 and alignment & (alignment-1) == 0
              and bank == arg_bank and not (4*offset) % alignment and base+size == 4*offset,
              name + " inconsistent argument layout")
        size += length
    if ".kernarg_segment_size" in rec:
        _need(_integer(rec, ".kernarg_segment_size") == size, name + " kernel argument span mismatch")
    if profile in ("train", "infer", "infer-g13", "infer-g15", "infer-g9"):
        _need(size and size <= (208 if profile == "train" else 164), name + " argument budget")
    return size


def _real_names(records):
    return sorted(k for k in records if not k.endswith("_ConstCalcProg"))


def merge_note_bytes(ref_bytes, raw_bytes, *, post_mir_text, max_treg=None, caps=None,
                     allow_extra_regs=0, profile="strict", verified_mir=None, helper_replay=None):
    """Return (repaired relocatable object, audit). Raw SREG/args may be empty.

    SREG and ABI come only from the reference. The executable text is always
    the resumed llc object. Never patch or synthesize native instructions.
    """
    ref, raw = Elf(ref_bytes), Elf(raw_bytes)
    a, b = ref.records[0][-1], raw.records[0][-1]
    _need(ref.flags == raw.flags and a.get("mtgpu.version") == b.get("mtgpu.version"),
          "ELF flags or MTGPU version mismatch")
    names = sorted(ref.kernels)
    _need(bool(names) and names == _real_names(names) == _real_names(raw.kernels),
          "reference/raw kernel mismatch")
    helpers = {k + "_ConstCalcProg" for k in names if ref.kernels[k].get(".const_calc_kernel")}
    roster = set(names) | helpers
    _need(set(ref.symbols) == set(raw.symbols) == roster, "reference/raw code symbol mismatch")
    for k in sorted(set(raw.kernels) - set(names)):
        _need(k in helpers, "orphan constant program " + k)
        t, s, lds = _resources(raw.kernels[k], helper=True)
        expected_t = 0
        if helper_replay is not None:
            parent = k[:-len("_ConstCalcProg")]
            replay = Elf(helper_replay)
            expected_t = _integer(ref.kernels[parent], ".constcalc_temp_reg_count")
            _need(k in replay.kernels and replay.kernels[k] == raw.kernels[k]
                  and sorted(replay.symbols) == sorted(ref.symbols)
                  and all(replay.code(n) == ref.code(n) for n in ref.symbols)
                  and raw.code(k) == ref.code(k), "constant helper replay drift " + k)
        _need(lds == 0 and not raw.kernels[k].get(".args")
              and not raw.kernels[k].get(".const_calc_kernel"), "invalid raw helper " + k)
    _check_caps([(k, "") for k in names], caps)
    _need(isinstance(post_mir_text, str) and post_mir_text, "scheduled dump required")
    audit = audit_scheduled(post_mir_text, profile=profile)
    _need(set(audit) == roster, "scheduled MIR roster mismatch")
    verified = None
    if verified_mir is not None:
        verified = audit_mir(verified_mir, profile=profile)
        _need(set(verified) == roster, "verified MIR roster mismatch")
    merged = dict(a)
    merged["mtgpu.kernels"] = []
    updates = {}
    for original in a["mtgpu.kernels"]:
        rec = dict(original)
        name = rec[".name"]
        other = raw.kernels[name]
        old, shared, lds = _resources(rec)
        new, raw_shared, raw_lds = _resources(other)
        limit = _limit(name, old, max_treg, allow_extra_regs, caps)
        _need(new <= limit, f"{name} object TREG {new} exceeds {limit}")
        _need(raw_shared in (0, shared), f"{name} inconsistent raw SREG")
        stripped = not other.get(".args") and not other.get(".imms") and raw_shared == 0
        _need(raw_lds == lds or (stripped and raw_lds == 0),
              f"{name} inconsistent LDS {lds} -> {raw_lds}")
        args = _arg_size(rec, profile)
        for fld in (".args", ".imms", ".attrs", ".const_calc_kernel"):
            if other.get(fld):
                _need(other[fld] == rec.get(fld), f"{name} inconsistent {fld}")
        for fld in (".has_barrier", ".max_block_size", ".wave_mode", ".call_flag",
                    ".attr_reg_count", ".internal_reg_count", ".slot_reg_count",
                    ".coef_reg_count", ".async_bar_count", ".global_atomic_count"):
            if fld in rec:
                _need(rec[fld] == other.get(fld), f"{name} changed {fld}")
        _need(name in audit, f"{name} missing scheduled MIR")
        observed = audit[name]
        _need(observed["SREG"] <= shared, f"{name} post-MIR SREG exceeds reference {shared}")
        _need(observed["TREG"] <= new, f"{name} object underreports post-MIR TREG")
        if verified:
            _need(verified[name]["TREG"] <= limit and verified[name]["SREG"] <= shared,
                  name + " verified MIR register ceiling")
            _need(verified[name]["barriers"] == observed["barriers"], name + " barrier drift")
            _need(verified[name]["fma_trace"] == observed["fma_trace"], name + " FMA trace drift")
        helper = name + "_ConstCalcProg"
        if rec.get(".const_calc_kernel"):
            _need(rec[".const_calc_kernel"] == helper and helper in raw.symbols
                  and helper in ref.symbols and helper in audit, name + " missing ConstCalcProg")
            _need(audit[helper]["SREG"] <= shared, name + " helper SREG overflow")
            _need(raw.code(helper) == ref.code(helper), name + " constant program changed")
        rec[".temp_reg_count"] = new
        rec[".private_memory_size"] = other[".private_memory_size"]
        _resources(rec)
        merged["mtgpu.kernels"].append(rec)
        updates[name] = dict(ref_TREG=old, mir_TREG=new, max_treg=limit, ref_SREG=shared,
                             max_sh_used=observed["SREG"]-1, priv=0, mir_priv_B=0, LDS_B=lds,
                             args_B=args, executable_sha256=hashlib.sha256(raw.code(name)).hexdigest())
    for k in sorted(audit):
        _need(k in names or k.endswith("_ConstCalcProg") and
              k[:-len("_ConstCalcProg")] in names, "orphan MIR function " + k)
    result = raw.replace_note(merged)
    check = Elf(result)
    _need(check.records[0][-1] == merged and check.symbols == raw.symbols, "note round trip failed")
    for name in sorted(ref.kernels):
        expected = dict(ref.kernels[name])
        for key in (".temp_reg_count", ".private_memory_size"):
            expected[key] = raw.kernels[name][key]
        _need(check.kernels[name] == expected, "ABI/LDS drift " + name)
    for name in sorted(raw.symbols):
        _need(check.code(name) == raw.code(name), "executable changed in note merge")
    return result, updates


def _atomic(path, data):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix="."+path.name+".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _distinct(inputs, outputs):
    src = {Path(x).resolve() for x in inputs if x is not None}
    dst = [Path(x).resolve() for x in outputs if x is not None]
    _need(len(dst) == len(set(dst)) and src.isdisjoint(dst), "input/output paths overlap")


def merge_obj_note(ref_obj, mir_obj, out_obj, *, post_mir_text=None, **options):
    _distinct([ref_obj, mir_obj], [out_obj])
    if post_mir_text is None:
        sidecar = Path(mir_obj).with_suffix("").with_suffix(".post.log")
        _need(sidecar.is_file(), "pass --post-mir or supply the .post.log sidecar")
        post_mir_text = sidecar.read_bytes().decode("utf-8")
    blob, updates = merge_note_bytes(Path(ref_obj).read_bytes(), Path(mir_obj).read_bytes(),
                                     post_mir_text=post_mir_text, **options)
    _atomic(out_obj, blob)
    return updates


# ---- Necessary-condition certificates (independent of allocation) ------------

@lru_cache(maxsize=4096)
def _row_possible(groups, domain, offsets):
    """Exhaust up to 4^4 group translations with only hard constraints."""
    import itertools
    for shift in itertools.product(*(range(0, 4, v) for v in domain)):
        d, a, b, c = ((shift[g]+o) & 3 for g, o in zip(groups, offsets))
        if d == c and a != b and a != c and b != c:
            return True
    return False


def _certificate(fn, policy, details):
    # Deliberately ignore our coalescing, search heuristics, live-in formatting,
    # interference and TREG cap. Any obstruction remaining in this relaxation
    # is a real one, including in a hypothetical unlimited physical file.
    n = len(fn.reg)
    find, join = _classes(n+256)
    atoms = []
    for ins in fn.ins:
        for t in ins.ops:
            if len(t.ids) > 1:
                atoms.append((t.ids[0], _align(t.regs[0], len(t.ids), policy)))
                for i in t.ids[1:]:
                    join(t.ids[0], i)
        for i in ins.uses:
            if i not in ins.defs:  # omit synthetic read-modify-write constraints
                for d in _bits(fn.rd[i]):
                    join(i, d-256 if d >= 256 else n+d)
    step = [1] * (n + 256)
    for i, k in atoms:
        step[find(i)] = max(step[find(i)], min(4, k))
    for i in range(n, n+256):
        step[find(i)] = 4
    # For each pair of independent translation variables, minimize its total
    # source collisions over all legal relative shifts. Add these minima.
    def group(i):
        return find(i) if i >= 0 else len(step)-1

    step.append(4)
    phys = fn.reg + list(range(255, -1, -1))
    costs = {}
    single, chains, rows = [], [], []
    for b in fn.blocks:
        pending = {}
        for ix, ins in enumerate(b.ins):
            if not ins.fma:
                continue
            d, a, q, c = ins.fma
            g = tuple(group(i) for i in ins.fma)
            r = tuple(phys[i] & 3 for i in ins.fma)
            for u, v in ((1, 2), (1, 3), (2, 3)):
                if g[u] > g[v]:
                    u, v = v, u
                key = (g[u], g[v])
                if key not in costs:
                    costs[key] = [0, 0, 0, 0]
                costs[key][(r[v]-r[u]) & 3] += 1
            keys = sorted(set(g))
            row = len(rows)
            rows.append((b.label, ix, ins.fma))
            tail = pending.pop(phys[c], []) if c >= 0 else []
            if tail and not fn.rd[c] & (1 << (256+rows[tail[-1]][2][0])):
                tail = []
            if not _row_possible(tuple(keys.index(i) for i in g),
                                 tuple(step[i] for i in keys), r):
                single.append(row)
                pending[phys[d] if d >= 0 else d] = []
                continue
            tail = tail[-3:] + [row]
            if len(tail) == 4:
                for src in (1, 2):
                    ids = [rows[j][2][src] for j in tail]
                    roots = {group(i) if step[group(i)] < 4 else -1 for i in ids}
                    if len(roots) == 1 and len({phys[i] & 3 for i in ids}) == 4:
                        # Four hits require D=C through this chain, hence a
                        # constant accumulator bank. A or B visits all banks.
                        chains.append((src, tuple(tail)))
                        tail = []
                        break
            pending[phys[d] if d >= 0 else d] = tail
    floor = 0
    for a, b in sorted(costs):
        stride = 4 if a == b else min(step[a], step[b])
        floor += min(costs[a, b][::stride])
    witnesses = [*single, *(j for _, chain in chains for j in chain)]
    _need(len(set(witnesses)) == len(witnesses), "overlapping VP certificates")
    total = len(rows)
    maximum = total - len(single) - len(chains)
    answer = dict(n=total, forced_single_misses=len(single), disjoint_chains=len(chains),
                  hits_upper=maximum, vp_upper=maximum / total if total else None,
                  sbp_lower=floor)
    if details:
        def describe(i):
            label, ordinal, ids = rows[i]
            return [label, ordinal, *(phys[j] if j >= 0 else "$attr"+str(phys[j]) for j in ids)]
        answer["row_format"] = ["bb", "instruction_zero_based", "D", "A", "B", "C"]
        answer["forced"] = [describe(i) for i in single]
        answer["chains"] = [dict(panel="AB"[s-1], rows=[describe(i) for i in cc])
                            for s, cc in chains]
    return answer


def bank_bounds(text, *, tuple_align="exact", details=False):
    """Upper bound on scalar VP and lower bound on SBP, not optimum estimates."""
    return {name: _certificate(Function(name, doc, 1), tuple_align, details)
            for name, doc in _documents(text) if name}


def verify_llc_view(verified_mir, parser_mir):
    """Certify the exact, limited conversion from validated text to MIParser."""
    _need(prepare_llc_mir(verified_mir) == parser_mir, "llc transport mismatch")
    return True


def audit_linked(blob, *, objects=(), caps=None, max_treg=None, profile="strict"):
    """Check a linked mubin. Optional merged ET_RELs bind notes and code to inputs."""
    _need(profile in ("strict", "train", "infer", "infer-g13", "infer-g15", "infer-g9"), "invalid profile")
    elf = Elf(blob, linked=True)
    _check_caps([(k, "") for k in sorted(elf.kernels)], caps)
    result = {}
    for k in sorted(elf.kernels):
        rec = elf.kernels[k]
        _need(not k.endswith("_ConstCalcProg"), "unmerged helper note " + k)
        t, s, lds = _resources(rec)
        limit = _limit(k, t, max_treg, 0, caps)
        _need(t <= limit, f"{k} linked TREG overflow")
        helper = rec.get(".const_calc_kernel")
        _need(not helper or helper == k+"_ConstCalcProg" and helper in elf.symbols,
              "bad linked helper " + k)
        result[k] = dict(TREG=t, SREG=s, LDS_B=lds, priv_B=0, args_B=_arg_size(rec, profile),
                         executable_sha256=hashlib.sha256(elf.code(k)).hexdigest())
    covered = set()
    for data in objects:
        source = Elf(data)
        for k in sorted(source.kernels):
            _need(k not in covered and elf.kernels.get(k) == source.kernels[k],
                  "duplicate or changed linked note " + k)
            covered.add(k)
        for k in sorted(source.symbols):
            _need(k in elf.symbols and source.code(k) == elf.code(k),
                  "missing or changed linked code " + k)
    return result


def _read(path):
    return Path(path).read_bytes().decode("utf-8")


def _json(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=True)
            + "\n").encode("utf-8")


def _caps(value):
    if value is None:
        return None

    def unique(pairs):
        data = dict(pairs)
        _need(len(data) == len(pairs), "duplicate entry in --caps-json")
        return data

    s = value.strip()
    value = json.loads(s if s.startswith("{") else _read(s), object_pairs_hook=unique)
    _need(type(value) is dict and value and
          all(type(t) is int and 1 <= t <= 256 for t in value.values()), "invalid --caps-json")
    return value


def _common(parser, *, align=True):
    parser.add_argument("--profile", choices=("auto", "strict", "infer", "train", "infer-g13", "infer-g15", "infer-g9"), default="auto",
                        help="auto selects train only for the six named TU8 production functions")
    parser.add_argument("--max-treg", type=int, help="absolute register count (not last index)")
    parser.add_argument("--allow-extra-regs", type=int, default=0,
                        help="increase the default round-up-to-8 pool by this amount")
    parser.add_argument("--caps-json", help="JSON kernel name to absolute TREG cap map, or its path")
    if align:
        parser.add_argument("--schedule-ilp", action="store_true", help="independently verify load hoisting before web allocation")
        parser.add_argument("--tuple-align", "--align", choices=("exact", "bank"), default="exact")
    parser.add_argument("--stats-json", type=Path, help="atomic sorted JSON report, otherwise stdout")


_TU8 = {f"dpa4c_v7_b{b}_{s}_m4b_prod": (68 if b == 1 and s == "a01" else 60 if b == 4 else 64)
        for b in (1, 3, 4) for s in ("a01", "g06")}


def _profile(requested, names):
    if requested != "auto":
        return requested
    return "train" if _real_names(names) == sorted(_TU8) else "strict"


def _options(args, caps):
    return dict(max_treg=args.max_treg, caps=caps, allow_extra_regs=args.allow_extra_regs)


def _report(stats, path):
    payload = _json(stats)
    if path:
        _atomic(path, payload)
    else:
        sys.stdout.buffer.write(payload)


def _below(resources, caps, maximum, max_sreg):
    for name in sorted(resources):
        rec = resources[name]
        budget = _limit(name, rec["TREG"], maximum, 0, caps)
        _need(rec["TREG"] <= budget, name + " TREG exceeds limit")
        _need(max_sreg is None or rec["SREG"] <= max_sreg, name + " SREG exceeds limit")


def _parse_cli():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    c = commands.add_parser("recolor", help="validated post-RA allocation")
    c.add_argument("source", type=Path)
    c.add_argument("destination", type=Path)
    c.add_argument("--mode", choices=("web", "global", "identity"), default="web")
    c.add_argument("--restarts", type=int, default=4)
    c.add_argument("--seed", type=int, default=310)
    c.add_argument("--hot-weight", type=int, default=10)
    c.add_argument("--llc-out", type=Path, help="separate input for the MUSA 5.2 parser")
    c.add_argument("--max-sreg", type=int)
    _common(c)
    c = commands.add_parser("verify", help="independent CFG and compliance verification")
    c.add_argument("source", type=Path)
    c.add_argument("destination", type=Path)
    c.add_argument("--llc-in", type=Path)
    c.add_argument("--max-sreg", type=int)
    _common(c)
    c = commands.add_parser("merge-note", help="restore ABI metadata from a matched reference")
    c.add_argument("reference", type=Path)
    c.add_argument("raw", type=Path)
    c.add_argument("output", type=Path)
    c.add_argument("--post-mir", type=Path, help="llc -print-after dump")
    c.add_argument("--verified-mir", type=Path, help="mask-preserving output of recolor")
    c.add_argument("--source-mir", type=Path, help="original postmisched MIR for re-verification")
    c.add_argument("--llc-in", type=Path, help="parser view consumed by llc")
    c.add_argument("--verify-helper-counts", action="store_true",
                   help="require replay-identical helper notes matching the reference constcalc TREG")
    c.add_argument("--reference-replay", type=Path,
                   help="require unmodified parser replay's symbol bytes to match reference")
    _common(c)
    c = commands.add_parser("audit", help="inspect an existing MIR, assembly dump or linked mubin")
    c.add_argument("input", type=Path)
    c.add_argument("--kind", choices=("mir", "scheduled", "linked"), default="mir")
    c.add_argument("--object", type=Path, action="append", default=[],
                   help="bind linked notes and code to this repaired object (repeatable)")
    c.add_argument("--max-sreg", type=int)
    _common(c, align=False)
    c = commands.add_parser("bounds", help="certify necessary VP misses and source collisions")
    c.add_argument("input", type=Path)
    c.add_argument("--details", action="store_true", help="include disjoint witness rows")
    c.add_argument("--tuple-align", "--align", choices=("exact", "bank"), default="exact")
    c.add_argument("--stats-json", type=Path)
    return p


def _roster(text):
    return [name for name, doc in _documents(text) if name]


def _cmd_mir(a, caps):
    src = _read(a.source)
    names = _roster(src)
    profile = _profile(a.profile, names)
    budget = _options(a, caps)
    if a.command == "verify":
        _distinct([a.source, a.destination, a.llc_in], [a.stats_json])
        out = _read(a.destination)
        if a.schedule_ilp:
            src,_ = schedule_ilp_mir(src,profile=profile)
        verify_isomorphism(src, out, tuple_align=a.tuple_align, max_sreg=a.max_sreg, **budget)
        if a.llc_in:
            verify_llc_view(out, _read(a.llc_in))
        stats = audit_mir(out, profile=profile)
        for name in sorted(stats):
            stats[name]["isomorphism_verified"] = True
        return stats
    artifact, view_path = a.destination, a.llc_out
    if (a.profile == "auto" and profile == "train" and caps and
            sorted(caps) == sorted(_TU8) and not view_path and str(artifact).endswith(".post.mir")):
        # Compatibility with the existing TU8 shell, which passes its only
        # destination directly to llc. Keep a separate lossless proof artifact.
        view_path, artifact = artifact, Path(str(artifact) + ".verified")
    _distinct([a.source], [artifact, view_path, a.stats_json])
    out, stats, view = _run(src, profile=profile, mode=a.mode, restarts=a.restarts,
                            seed=a.seed, hot_weight=a.hot_weight, tuple_align=a.tuple_align,
                            need_view=bool(view_path), schedule_ilp=a.schedule_ilp, **budget)
    for name in sorted(stats):
        stats[name]["profile"] = profile
        _need(a.max_sreg is None or stats[name]["sreg_used"] <= a.max_sreg,
              name + " SREG exceeds limit")
    _atomic(artifact, out.encode("utf-8"))
    if view_path:
        _atomic(view_path, view.encode("utf-8"))
    return stats


def _cmd_merge(a, caps):
    ref = Elf(a.reference.read_bytes())
    profile = _profile(a.profile, ref.kernels)
    stem = a.raw.with_suffix("").with_suffix("")
    tu8 = a.profile == "auto" and profile == "train"
    if tu8:
        caps = caps or _TU8
        a.source_mir = a.source_mir or Path(str(stem)+".pre.mir")
        a.verified_mir = a.verified_mir or Path(str(stem)+".post.mir.verified")
        a.llc_in = a.llc_in or Path(str(stem)+".post.mir")
    if not a.post_mir:
        a.post_mir = Path(str(stem)+(".llc.log" if tu8 else ".post.log"))
    _distinct([a.reference, a.raw, a.post_mir, a.verified_mir, a.source_mir, a.llc_in,
               a.reference_replay], [a.output, a.stats_json])
    _need(a.source_mir and a.verified_mir and a.llc_in,
          "merge-note requires --source-mir, --verified-mir, --llc-in and the scheduled dump")
    src, text = _read(a.source_mir), _read(a.verified_mir)
    if a.schedule_ilp:
        src,_ = schedule_ilp_mir(src,profile=profile)
    budget = _options(a, caps)
    verify_isomorphism(src, text, tuple_align=a.tuple_align, **budget)
    verify_llc_view(text, _read(a.llc_in))
    if a.verify_helper_counts:
        _need(a.reference_replay, "helper verification requires --reference-replay")
        budget["helper_replay"] = a.reference_replay.read_bytes()
    if a.reference_replay:
        control = Elf(a.reference_replay.read_bytes())
        _need(sorted(ref.symbols) == sorted(control.symbols)
              and all(ref.code(k) == control.code(k) for k in sorted(ref.symbols)),
              "unmodified llc replay differs from reference")
    return merge_obj_note(a.reference, a.raw, a.output, post_mir_text=_read(a.post_mir),
                          verified_mir=text, profile=profile, **budget)


def main(argv=None):
    parser = _parse_cli()
    a = parser.parse_args(argv)
    try:
        caps = _caps(getattr(a, "caps_json", None))
        if a.command == "bounds":
            _distinct([a.input], [a.stats_json])
            stats = bank_bounds(_read(a.input), tuple_align=a.tuple_align, details=a.details)
        elif a.command in ("recolor", "verify"):
            stats = _cmd_mir(a, caps)
        elif a.command == "merge-note":
            stats = _cmd_merge(a, caps)
        else:
            _distinct([a.input, *a.object], [a.stats_json])
            _need(not a.object or a.kind == "linked", "--object is only for linked audit")
            _need(not a.allow_extra_regs, "audit requires an absolute TREG cap")
            if a.kind == "linked":
                blob = a.input.read_bytes()
                profile = _profile(a.profile, Elf(blob, linked=True).kernels)
                stats = audit_linked(blob, objects=[obj.read_bytes() for obj in a.object],
                                     caps=caps, max_treg=a.max_treg, profile=profile)
            else:
                src = _read(a.input)
                if a.kind == "scheduled":
                    names = [m[1] for line in src.splitlines() if (m := _DUMP_START.match(line))]
                    stats = audit_scheduled(src, profile=_profile(a.profile, names))
                else:
                    stats = audit_mir(src, profile=_profile(a.profile, _roster(src)))
            _check_caps([(k, "") for k in sorted(stats)], caps)
            _below(stats, caps, a.max_treg, a.max_sreg)
        _report(stats, a.stats_json)
        return 0
    except (ValueError, OSError, struct.error, OverflowError) as e:
        print(f"mir_recolor_4bank: rejected: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

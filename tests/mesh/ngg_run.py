#!/usr/bin/env python3
"""Run a compiled mesh shader (.agcsh) on the PC and look at what each workgroup sends to the geometry engine.

  python3 tests/mesh/ngg_run.py [--groups N] [--old DIR]      check the shaders in build/mesh/work

An interpreter for the wave32 GFX10 code that pdirect-cc makes of mesh shaders; the disassembly comes from llvm-mc. It knows only the
instructions those shaders use and stops at any other. It has no timing and no hardware bugs: it shows what a shader exports, not
whether a console survives it. --old DIR: also compare with the same shaders of another compiler build.
"""
import argparse
import re
import shutil
import struct
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

try:
    import numpy as np
except ImportError:
    print("no numpy: skipped")
    sys.exit(77)

ROOT = Path(__file__).resolve().parents[2]
U, F, I = np.uint32, np.float32, np.int32
LANES = np.arange(32, dtype=U)
FULL = 0xFFFFFFFF
GROUP_COUNT, PUSH_INLINE, TABLE_CONST, TABLE_RES = 11, 6, 1, 2                 # PdirectUserSgprKind


def disassemble(code):
    """[(byte offset, text)]. llvm-mc refuses unused operand fields that are not 0, and ACO leaves some: clear those."""
    words = list(struct.unpack(f"<{len(code) // 4}I", code[:len(code) // 4 * 4]))
    for _ in range(8):
        text = " ".join(f"0x{x:02x}" for w in words for x in struct.pack("<I", w))
        run = subprocess.run(["llvm-mc", "-triple=amdgcn", "-mcpu=gfx1013", "-mattr=+wavefrontsize32", "-disassemble", "-show-encoding"], input=text, capture_output=True, text=True)
        out, at, bad = [], 0, []
        for line in run.stdout.split("\n"):
            m = re.match(r"\s*(.*?)\s*; encoding: \[(.*)\]", line)
            if not m:
                continue
            enc = bytes(int(x, 16) for x in m[2].split(","))
            while words[at] != struct.unpack_from("<I", enc)[0]:
                bad.append(at)
                at += 1
            out.append((at * 4, m[1]))
            at += len(enc) // 4
        if not bad:
            return out
        for a in bad:
            if words[a] >> 26 == 0x35:                                          # VOP3 with two operands
                words[a + 1] &= ~(0x1FF << 18)
            elif words[a] >> 26 == 0x38 and not words[a] >> 12 & 3:             # MUBUF without an address
                words[a + 1] &= ~0xFF
    raise SystemExit(f"cannot disassemble {words[bad[0]]:#x} at {bad[0] * 4:#x}")


class Shader:
    def __init__(self, path):
        b = Path(path).read_bytes()
        head = struct.calcsize("<IHHIIIII4B2QQII")
        parts = {}
        for i in range(struct.unpack_from("<I", b, head - 8)[0]):
            kind, at, size, _ = struct.unpack_from("<4I", b, head + 16 * i)
            parts[kind] = b[at:at + size]
        size, self.const, _, _, _, _, self.lds = struct.unpack_from("<IIHHHHI", parts[2])
        self.user = [struct.unpack_from("<HHBB", parts[4], i) for i in range(0, len(parts[4]), 8)]
        regs = [struct.unpack_from("<II", parts[3], i) for i in range(0, len(parts[3]), 8)]
        self.waves = max(1, dict((r[1], v[0]) for r, v in zip(regs[::2], regs[1::2])).get(0x2CE, 32) + 31 >> 5) if len(regs) > 1 else 1
        self.code = [(a, *self.split(t)) for a, t in disassemble(parts[1][:size])]
        self.at = {a: i for i, (a, *_) in enumerate(self.code)}

    @staticmethod
    def split(text):
        op, _, rest = text.partition(" ")
        args, flags = [], {}
        for i, a in enumerate(x.strip() for x in re.split(r",(?![^\[]*\])", rest)):
            first, *more = a.split() if a else [""]
            args.append(first)
            for m in more:
                k, _, v = m.partition(":")
                flags[k] = v or True
        return op, args, flags


@lru_cache(None)
def span(a):
    m = re.fullmatch(r"([sv])\[(\d+):(\d+)\]", a)
    if m:
        return m[1], int(m[2]), int(m[3]) - int(m[2]) + 1
    m = re.fullmatch(r"([sv])(\d+)", a)
    return (m[1], int(m[2]), 1) if m else None


NAMED = {"vcc_lo": 106, "vcc_hi": 107, "m0": 124, "null": 125, "exec_lo": 126, "exec_hi": 127}


@lru_cache(None)
def literal(a):
    if re.fullmatch(r"-?\d+\.\d+(e[+-]?\d+)?", a):
        return struct.unpack("<I", struct.pack("<f", float(a)))[0]
    return int(a, 0) & FULL


class Wave:
    def __init__(self, group, number):
        self.g, self.n = group, number
        self.s = [0] * 128
        self.v = np.zeros((256, 32), U)
        self.scc, self.pc, self.done = 0, 0, False
        self.s[126] = FULL

    # scalar and vector operands
    def rs(self, a, k=0):
        r = span(a)
        if r:
            if r[0] == "v":
                raise SystemExit(f"vector operand {a} in a scalar instruction")
            return self.s[r[1] + k]
        if a in NAMED:
            return 0 if a == "null" else self.s[NAMED[a] + k]
        if a == "src_scc":
            return self.scc
        x = literal(a)
        return x if not k else (FULL if a.startswith("-") else 0)

    def ws(self, a, x, k=0):
        r = span(a)
        n = r[1] if r else NAMED[a]
        if n != 125:
            self.s[n + k] = int(x) & FULL

    def rv(self, a, k=0, sel=None):
        if a.startswith("neg(") or a[0] == "-" and span(a[1:]):                  # flips the sign bit, in v_cndmask too
            return self.rv(a[4:-1] if a[0] == "n" else a[1:], k, sel) ^ U(1 << 31)
        r = span(a)
        x = self.v[r[1] + k].copy() if r and r[0] == "v" else np.full(32, self.rs(a, k), U)
        if sel and sel != "DWORD":
            kind, n = sel.split("_")
            x = x >> U(int(n) * (8 if kind == "BYTE" else 16)) & U(0xFF if kind == "BYTE" else 0xFFFF)
        return x

    def rf(self, a, sel=None):
        neg = a.startswith("-") and (span(a[1:]) is not None or a[1:2] == "|" or a[1:] in NAMED)
        a = a[1:] if neg else a
        mag = a.startswith("|")
        x = self.rv(a.strip("|"), 0, sel).view(F)
        x = np.abs(x) if mag else x
        return -x if neg else x

    def active(self):
        return (self.s[126] >> LANES & 1).astype(bool)

    def wv(self, a, x, k=0, mask=None):
        m = self.active() if mask is None else mask
        self.v[span(a)[1] + k][m] = np.asarray(x).view(U)[m] if np.asarray(x).dtype != bool else np.asarray(x).astype(U)[m]

    def bits(self, m):
        return int((m & self.active()).astype(np.uint64) @ (np.uint64(1) << LANES.astype(np.uint64)))

    def lanes(self, x):
        return ((np.uint64(int(x)) >> LANES.astype(np.uint64)) & np.uint64(1)).astype(bool)

    def run(self):
        """To the next barrier (True) or the end (False)."""
        code = self.g.sh.code
        while True:
            at, op, a, f = code[self.pc]
            self.pc += 1
            self.g.steps += 1
            if op == "s_barrier":
                return True
            if op == "s_endpgm":
                self.done = True
                return False
            if op.startswith("s_"):
                self.scalar(at, op, a, f)
            elif op.startswith("v_"):
                self.vector(op, a, f)
            elif op.startswith("ds_"):
                self.lds(op, a, f)
            elif op.startswith("buffer_load_dword"):
                self.buffer(op, a, f)
            elif op == "exp":
                self.export(a, f)
            else:
                raise SystemExit(f"unknown instruction {op} {a}")

    def scalar(self, at, op, a, f):
        n = op[2:]
        if "offset" in f and "load" not in n:
            raise SystemExit(f"unknown form of {op}")
        if n in ("nop", "waitcnt", "waitcnt_depctr", "waitcnt_vscnt", "clause", "inst_prefetch", "setprio"):
            return
        if n == "sendmsg":
            if "GS_ALLOC_REQ" not in a[0]:
                raise SystemExit(f"message {a}")
            self.g.alloc.append((self.n, self.s[124] & 0x7FF, self.s[124] >> 12 & 0x7FF))
            return
        if n.startswith(("cbranch", "branch")):
            take = {"branch": 1, "cbranch_scc0": not self.scc, "cbranch_scc1": self.scc, "cbranch_execz": not self.s[126], "cbranch_execnz": self.s[126],
                    "cbranch_vccz": not self.s[106], "cbranch_vccnz": self.s[106]}[n]
            if take:
                d = int(a[0]) & 0xFFFF
                self.pc = self.g.sh.at[at + 4 + 4 * (d - 65536 if d & 0x8000 else d)]
            return
        if n.startswith("load_dword") or n.startswith("buffer_load_dword"):
            count = int(n.partition("dwordx")[2] or 1)
            at = self.rs(a[2]) + int(f.get("offset", "0"), 0)
            data = self.g.read(self.rs(a[1]) + at, count)
            if n[0] == "b":
                room = self.rs(a[1], 2) * max(self.rs(a[1], 1) >> 16 & 0x3FFF, 1)
                data = [x if at + 4 * i + 4 <= room else 0 for i, x in enumerate(data)]
            for i, x in enumerate(data):
                self.ws(a[0], x, i)
            return
        if n.endswith("saveexec_b32"):
            x, e = self.rs(a[1]), self.s[126]
            self.ws(a[0], e)
            self.s[126] = {"and": x & e, "or": x | e, "andn2": x & ~e, "andn1": ~x & e}[n[:-13]] & FULL
            self.scc = int(self.s[126] != 0)
            return
        if n.startswith(("cmp_", "cmpk_")):
            _, how, kind = n.split("_")
            x, y = self.rs(a[0]), self.rs(a[1])
            if n.startswith("cmpk") and kind == "i32":
                y = (y & 0xFFFF) - ((y & 0xFFFF) >> 15 << 16) & FULL
            if kind == "i32":
                x, y = (z - (z >> 31 << 32) for z in (x, y))
            self.scc = int({"eq": x == y, "lg": x != y, "lt": x < y, "le": x <= y, "gt": x > y, "ge": x >= y}[how])
            return
        x = self.rs(a[1]) if len(a) > 1 else 0
        y = self.rs(a[2]) if len(a) > 2 else 0
        sx, sy = x - (x >> 31 << 32), y - (y >> 31 << 32)
        scc = None
        if n in ("movk_i32", "addk_i32", "mulk_i32"):
            x &= 0xFFFF
            x -= x >> 15 << 16
            old = self.rs(a[0])
            old -= old >> 31 << 32
            r = x if n[1] == "o" else old + x if n[0] == "a" else old * x
            scc = not -(1 << 31) <= r < 1 << 31 if n[0] == "a" else None
        elif n == "mov_b32":
            r = x
        elif n == "mov_b64":
            self.ws(a[0], self.rs(a[1], 1), 1)
            r = x
        elif n == "cselect_b32":
            r = x if self.scc else y
        elif n == "add_u32":
            r = x + y
            scc = r >> 32
        elif n == "sub_u32":
            r = x - y
            scc = y > x
        elif n in ("add_i32", "sub_i32"):
            r = sx + sy if n[0] == "a" else sx - sy
            scc = not -(1 << 31) <= r < 1 << 31
        elif n == "mul_i32":
            r = x * y
        elif n == "mul_hi_u32":
            r = x * y >> 32
        elif n == "absdiff_i32":
            r = abs(sx - sy) & FULL
            scc = r
        elif re.fullmatch(r"lshl\d_add_u32", n):
            r = (x << int(n[4])) + y
            scc = r >> 32
        elif n in ("min_u32", "max_u32"):
            r = min(x, y) if n[1] == "i" else max(x, y)
            scc = r == x
        elif n == "bfm_b32":
            r = ((1 << (x & 31)) - 1) << (y & 31)
        elif n == "bfe_u32":
            r = x >> (y & 31) & (1 << min(y >> 16 & 0x7F, 32)) - 1
            scc = r
        elif n == "flbit_i32_b32":
            r = 32 - x.bit_length() if x else -1
        elif n == "ff1_i32_b32":
            r = (x & -x).bit_length() - 1
        elif n == "brev_b32":
            r = int(f"{x:032b}"[::-1], 2)
        elif re.fullmatch(r"pack_[lh][lh]_b32_b16", n):
            r = (x >> 16 if n[5] == "h" else x & 0xFFFF) | (y >> 16 if n[6] == "h" else y & 0xFFFF) << 16
        else:
            r = {"and_b32": lambda: x & y, "or_b32": lambda: x | y, "xor_b32": lambda: x ^ y, "andn2_b32": lambda: x & ~y, "orn2_b32": lambda: x | ~y,
                 "nand_b32": lambda: ~(x & y), "nor_b32": lambda: ~(x | y), "xnor_b32": lambda: ~(x ^ y), "lshl_b32": lambda: x << (y & 31), "lshr_b32": lambda: x >> (y & 31), "ashr_i32": lambda: sx >> (y & 31), "not_b32": lambda: ~x,
                 "bcnt1_i32_b32": lambda: x.bit_count()}.get(n)
            if not r:
                raise SystemExit(f"unknown instruction {op} {a}")
            r = r() & FULL
            scc = r
        self.ws(a[0], r)
        if scc is not None:
            self.scc = int(bool(scc))

    def vector(self, op, a, f):
        n = re.sub(r"_(e32|e64|sdwa|dpp)$", "", op[2:])
        sel = [f.get("src0_sel"), f.get("src1_sel")]
        if f.get("dst_sel", "DWORD") != "DWORD":
            raise SystemExit(f"unknown form of {op}")
        if n == "readfirstlane_b32":
            e = self.s[126]
            self.ws(a[0], self.rv(a[1])[(e & -e).bit_length() - 1 if e else 0])
            return
        if n == "readlane_b32":
            self.ws(a[0], self.rv(a[1])[self.rs(a[2]) & 31])
            return
        if n.startswith("cmp"):
            x, how, kind = n.split("_")
            sources = a if x == "cmpx" else a[1:]
            if x == "cmpx" and len(a) == 3:
                sources = a[1:]
            if kind[0] == "f":
                p, q = self.rf(sources[0]), self.rf(sources[1])
            else:
                p, q = self.rv(sources[0], 0, sel[0]), self.rv(sources[1], 0, sel[1])
                if kind[0] == "i":
                    p, q = p.view(I), q.view(I)
            inverse = how[0] == "n" and how not in ("ne", "neq")
            how = how[1:] if inverse else how
            r = {"eq": p == q, "ne": p != q, "neq": p != q, "lt": p < q, "le": p <= q, "gt": p > q, "ge": p >= q}[how]
            r = self.bits(~r if inverse else r)
            if x == "cmpx":
                self.s[126] = r
            else:
                self.ws(a[0], r)
            return
        if n in ("add_co_ci_u32", "add_co_u32", "sub_co_u32", "subrev_co_u32", "sub_co_ci_u32", "subrev_co_ci_u32"):
            x, y = self.rv(a[2]).astype(np.int64), self.rv(a[3]).astype(np.int64)
            c = self.lanes(self.rs(a[4])).astype(np.int64) if "_ci" in n else 0
            r = x + y + c if n[0] == "a" else (y - x - c if n.startswith("subrev") else x - y - c)
            carry = self.bits((r > FULL) | (r < 0))
            self.wv(a[0], (r & FULL).astype(U))
            self.ws(a[1], carry)
            return
        if n == "cndmask_b32":
            m = self.lanes(self.rs(a[3]))
            self.wv(a[0], np.where(m, self.rv(a[2]), self.rv(a[1])))
            return
        if n in ("lshrrev_b64", "lshlrev_b64"):
            x = self.rv(a[2]).astype(np.uint64) | self.rv(a[2], 1).astype(np.uint64) << np.uint64(32)
            by = (self.rv(a[1]) & U(63)).astype(np.uint64)
            r = x >> by if n[3] == "r" else x << by
            self.wv(a[0], (r & np.uint64(FULL)).astype(U))
            self.wv(a[0], (r >> np.uint64(32)).astype(U), 1)
            return
        if n == "permlanex16_b32":
            x = self.rv(a[1])
            pick = [(self.rs(a[2 + (i % 16 >= 8)]) >> 4 * (i % 8) & 15) + (16 if i < 16 else 0) for i in range(32)]
            self.wv(a[0], x[pick])
            return
        if n == "mbcnt_lo_u32_b32":
            x = self.rv(a[1])
            self.wv(a[0], np.array([(int(x[i]) & (1 << i) - 1).bit_count() for i in range(32)], U) + self.rv(a[2]))
            return
        rows = None
        if op.endswith("_dpp"):
            rows = list(range(32))
            if "quad_perm" in f:
                q = [int(x) for x in f["quad_perm"].strip("[]").split(",")]
                rows = [i // 4 * 4 + q[i % 4] for i in range(32)]
            elif "row_half_mirror" in f:
                rows = [i ^ 7 for i in range(32)]
            elif "row_mirror" in f:
                rows = [i ^ 15 for i in range(32)]
            else:
                raise SystemExit(f"unknown form of {op}")
            if self.s[126] != FULL:
                raise SystemExit("DPP with inactive lanes")
        if n.endswith("f32") and not n.startswith("cvt") or n == "cvt_u32_f32" or n == "cvt_i32_f32":
            x = self.rf(a[1], sel[0])
            y = self.rf(a[2], sel[1]) if len(a) > 2 else None
            if n.startswith("cvt"):
                lo, hi = (0, FULL) if n[4] == "u" else (-(1 << 31), (1 << 31) - 1)
                r = np.clip(np.trunc(np.nan_to_num(x.astype(np.float64), nan=0.0)), lo, hi).astype(np.int64)
                self.wv(a[0], (r & FULL).astype(U))
                return
            if n in ("fma_f32", "mad_f32"):
                r = (x.astype(np.float64) * y + self.rf(a[3])).astype(F)
            elif n in ("fmac_f32", "mac_f32"):
                old = self.rf(a[0])
                r = (x.astype(np.float64) * y + old).astype(F) if n[0] == "f" else x * y + old
            else:
                r = {"mul_f32": lambda: x * y, "add_f32": lambda: x + y, "sub_f32": lambda: x - y, "subrev_f32": lambda: y - x, "rcp_f32": lambda: F(1) / x,
                     "min_f32": lambda: np.fmin(x, y), "max_f32": lambda: np.fmax(x, y), "sqrt_f32": lambda: np.sqrt(x), "floor_f32": lambda: np.floor(x),
                     "fract_f32": lambda: x - np.floor(x), "rsq_f32": lambda: F(1) / np.sqrt(x)}.get(n)
                if not r:
                    raise SystemExit(f"unknown instruction {op} {a}")
                r = r()
            r = r * F({"2": 0.5}[f["div"]]) if "div" in f else r * F(int(f["mul"])) if "mul" in f else r
            r = np.clip(r, F(0), F(1)) if "clamp" in f else r
            self.wv(a[0], r.astype(F))
            return
        x = self.rv(a[1], 0, sel[0]) if len(a) > 1 else None
        x = x[rows] if rows else x
        y = self.rv(a[2], 0, sel[1]) if len(a) > 2 else None
        z = self.rv(a[3]) if len(a) > 3 else None
        s24 = lambda q: (q << U(8)).view(I) >> 8
        r = {"mov_b32": lambda: x, "add_nc_u32": lambda: x + y, "sub_nc_u32": lambda: x - y, "subrev_nc_u32": lambda: y - x, "and_b32": lambda: x & y,
             "or_b32": lambda: x | y, "xor_b32": lambda: x ^ y, "not_b32": lambda: ~x, "lshlrev_b32": lambda: y << (x & U(31)), "lshrrev_b32": lambda: y >> (x & U(31)),
             "ashrrev_i32": lambda: (y.view(I) >> (x & U(31)).view(I)).view(U), "min_u32": lambda: np.minimum(x, y), "max_u32": lambda: np.maximum(x, y),
             "min_i32": lambda: np.minimum(x.view(I), y.view(I)).view(U), "max_i32": lambda: np.maximum(x.view(I), y.view(I)).view(U),
             "mul_lo_u32": lambda: x * y, "mul_hi_u32": lambda: (x.astype(np.uint64) * y >> np.uint64(32)).astype(U), "mul_u32_u24": lambda: (x & U(0xFFFFFF)) * (y & U(0xFFFFFF)),
             "mad_u32_u24": lambda: (x & U(0xFFFFFF)) * (y & U(0xFFFFFF)) + z, "mad_i32_i24": lambda: (s24(x) * s24(y)).view(U) + z, "add3_u32": lambda: x + y + z,
             "lshl_add_u32": lambda: (x << (y & U(31))) + z, "add_lshl_u32": lambda: (x + y) << (z & U(31)), "lshl_or_b32": lambda: (x << (y & U(31))) | z,
             "or3_b32": lambda: x | y | z, "and_or_b32": lambda: x & y | z, "xor3_b32": lambda: x ^ y ^ z, "bfi_b32": lambda: x & y | ~x & z,
             "bfe_u32": lambda: x >> (y & U(31)) & ((np.uint64(1) << np.minimum(z & U(31), U(31)).astype(np.uint64)) - np.uint64(1)).astype(U),
             "bfm_b32": lambda: ((U(1) << (x & U(31))) - U(1)) << (y & U(31)), "bcnt_u32_b32": lambda: np.array([int(q).bit_count() for q in x], U) + y,
             "cvt_f32_u32": lambda: x.astype(F), "cvt_f32_i32": lambda: x.view(I).astype(F)}.get(n)
        if not r:
            raise SystemExit(f"unknown instruction {op} {a}")
        self.wv(a[0], r())

    def lds(self, op, a, f):
        e, mem = self.active(), self.g.mem
        off = int(f.get("offset", 0))
        if op == "ds_bpermute_b32":
            src, lane = self.rv(a[2]), (self.rv(a[1]) + U(off) >> U(2)) % U(32)
            self.wv(a[0], np.where(e[lane], src[lane], U(0)))
            return
        write = "write" in op
        two = re.match(r"ds_(?:read|write)2(st64)?_b32", op)
        size = 4 if two else int(op.rsplit("_", 1)[1][1:]) // 8
        addr = self.rv(a[0] if write else a[1])
        unit = 256 if two and two[1] else 4
        at = [int(f.get("offset0", 0)) * unit, int(f.get("offset1", 0)) * unit] if two else [off]
        words = max(size // 4, 1)
        for lane in np.nonzero(e)[0]:
            for k, o in enumerate(at):
                p = int(addr[lane]) + o
                if p + size > len(mem):
                    raise SystemExit(f"{op} at {p} of {len(mem)} bytes of shared memory")
                for w in range(words):
                    q = p + 4 * w
                    if write:
                        x = int(self.v[span(a[1 + k])[1] + w][lane]) if span(a[1 + k]) else self.rs(a[1 + k])
                        mem[q:q + min(size, 4)] = x.to_bytes(4, "little")[:size]
                    else:
                        self.v[span(a[0])[1] + k + w][lane] = int.from_bytes(mem[q:q + min(size, 4)], "little")

    def buffer(self, op, a, f):
        count = int(op.partition("dwordx")[2] or 1)
        base, room = self.rs(a[2]), self.rs(a[2], 2) * max(self.rs(a[2], 1) >> 16 & 0x3FFF, 1)
        if "idxen" in f:
            raise SystemExit("buffer load with an index")
        addr = self.rv(a[1]) if "offen" in f else np.zeros(32, U)
        for lane in np.nonzero(self.active())[0]:
            at = int(addr[lane]) + self.rs(a[3]) + int(f.get("offset", 0))
            data = self.g.read(base + at, count)
            for i in range(count):
                self.v[span(a[0])[1] + i][lane] = data[i] if at + 4 * i + 4 <= room else 0

    def export(self, a, f):
        target, first = a[0], None
        e = self.active()
        # "exp pos0 v1, v2": the target is the first word, the rest of that argument its first operand
        first = next(k for k in f if span(k) or k == "off")
        regs = [first, *a[1:4]]
        data = np.stack([self.v[span(r)[1]] if span(r) else np.zeros(32, U) for r in regs], 1)
        for lane in np.nonzero(e)[0]:
            slot = self.g.exports.setdefault(target, {})
            if self.n * 32 + lane in slot:
                raise SystemExit(f"invocation {self.n * 32 + lane} exports {target} twice")
            slot[self.n * 32 + int(lane)] = tuple(int(x) for x in data[lane])


class Group:
    """One workgroup. user: {(kind, index): value}; memory: {address: bytes}, addresses below 4 GiB."""
    def __init__(self, sh, number, user, memory=()):
        self.sh, self.memory = sh, memory
        self.mem, self.exports, self.alloc, self.steps = bytearray(b"\xa5" * ((sh.lds + 511) // 512 * 512)), {}, [], 0
        waves = [Wave(self, i) for i in range(sh.waves)]
        for w in waves:
            w.v[:] = 0xDEAD0000                                                # nothing may depend on what was there
            w.v[5] = number
            w.s[3] = w.n << 24 | sh.waves << 28
            for kind, index, first, count in sh.user:
                for k in range(count):
                    w.s[8 + first + k] = user.get((kind, index + k), 0)
        with np.errstate(all="ignore"):
            while any(not w.done for w in waves):
                going = [w.run() for w in waves if not w.done]
                if True in going and False in going:
                    raise SystemExit("a wave ends while another waits at a barrier")
        self.check()

    def read(self, address, count):
        address &= FULL
        for at, data in self.memory:
            if at <= address < at + len(data):
                piece = data[address - at:address - at + 4 * count]
                return list(struct.unpack(f"<{count}I", piece.ljust(4 * count, b"\0")))
        raise SystemExit(f"read of {address:#x}, where nothing is")

    def check(self):
        """What the hardware needs, and what is left: vertices, triangles (vertex numbers), the vertices none uses."""
        if len(self.alloc) != 1 or self.alloc[0][0] != 0:
            raise SystemExit(f"allocation requests {self.alloc}")
        _, self.nv, self.np = self.alloc[0]
        pos, prim = self.exports.get("pos0", {}), self.exports.get("prim", {})
        if sorted(pos) != list(range(self.nv)) or sorted(prim) != list(range(self.np)):
            raise SystemExit(f"asked for {self.nv} vertices and {self.np} primitives, exported {sorted(pos)} and {sorted(prim)}")
        for t, x in self.exports.items():
            if t.startswith("param") and sorted(x) != sorted(pos) and self.kept(prim):
                raise SystemExit(f"{t} from {len(x)} of {self.nv} vertices")
        self.tri = [tuple(p[0] >> s & 0x1FF for s in (0, 10, 20)) for _, p in sorted(prim.items()) if not p[0] >> 31]
        used = {v for t in self.tri for v in t}
        if used and max(used) >= self.nv:
            raise SystemExit(f"a primitive uses vertex {max(used)} of {self.nv}")
        self.unused = self.nv - len(used)
        params = sorted(t for t in self.exports if t.startswith(("param", "pos")))
        self.vertex = [tuple(self.exports[t].get(v) for t in params) for v in range(self.nv)]

    def kept(self, prim):
        return not (self.nv == self.np == 1 and prim[0][0] == 0)               # the stand-in of an empty group

    def picture(self):
        """The triangles with everything their vertices carry; the stand-in of an empty group draws nothing."""
        return [tuple(self.vertex[v] for v in t) for t in self.tri] if self.kept(self.exports["prim"]) else []


CASES = [(0, "all"), (1, "some empty"), (2, "none"), (3, "few triangles")]
SHADERS = ["mesh", "meshwide", "meshfat", "meshboth", "meshloose", "meshlean", "mesh31", "meshone", "meshidle"]
ODD = {"oddgaps": (32, 32, 0), "oddcull": (32, 64, 1), "oddshift": (30, 20, 1), "oddmany": (100, 126, 1), "oddfull": (256, 256, 0)}   # MAXV, MAXP, CULL


def scene(sh, group, only, across=40, down=16, seed=7):
    user = {(GROUP_COUNT, 0): 8, (GROUP_COUNT, 1): 5, (GROUP_COUNT, 2): 16}
    user.update({(PUSH_INLINE, i): x for i, x in enumerate((across, down, only, seed))})
    return Group(sh, group, user)


def odd(name, group, only, seed=7):
    """The triangles odd.mesh must draw, as the numbers of their vertices."""
    maxv, maxp, cull = ODD[name]
    out = []
    for t in range(maxp - group % 7):
        x = t + group * 256 + seed
        x ^= x >> 16
        x = x * 0x7FEB352D & FULL
        x ^= x >> 15
        x = x * 0x846CA68B & FULL
        x ^= x >> 16
        v = [q % (8 if only == 1 else maxv - group % 4) for q in (x, x >> 8, x >> 16)]
        if not (cull and (x >> 30 == 0 or group % 5 == 3)):
            out.append(tuple(v if only == 1 else (q // 3 * 3 for q in v)))
    return out


def number(bits):
    return int(struct.unpack("<f", struct.pack("<I", bits))[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", type=int, default=6)
    ap.add_argument("--old", type=Path)
    ap.add_argument("names", nargs="*", default=[*SHADERS, *ODD])
    a = ap.parse_args()
    if not shutil.which("llvm-mc"):
        print("no llvm-mc: skipped")
        return 77
    failed = 0
    for name in a.names:
        path = ROOT / f"build/mesh/work/{name}.agcsh"
        sh = Shader(path)
        old = Shader(a.old / f"{name}.agcsh") if a.old and (a.old / f"{name}.agcsh").exists() else None
        for only, what in ((0, "gaps"), (1, "no gaps")) if name in ODD else ():
            wrong = unused = steps = most = 0
            for k in range(a.groups):
                group = k * 53 % 640
                g = scene(sh, group, only)
                where = [tuple((number(v[1][0]), number(v[1][1])) for v in t) for t in g.picture()]
                expected = odd(name, group, only)
                wrong += [tuple(number(v[0][0]) // 3 for v in t) for t in g.picture()] != expected or where != [tuple((v, group) for v in t) for t in expected]
                unused, steps, most = unused + g.unused, steps + g.steps, max(most, g.nv)
            failed += unused > 0 or wrong > 0
            print(f"{name:10} {what:14} {sh.waves} waves, up to {most:3} vertices, {unused:3} unused, {steps // a.groups // sh.waves:4} instructions a wave, {wrong} groups wrong")
        for only, what in CASES if name not in ODD else ():
            count = unused = old_unused = differ = tris = steps = old_steps = most = 0
            for k in range(a.groups):
                g = scene(sh, k * 53 % 640, only)
                count, unused, tris, steps, most = count + 1, unused + g.unused, tris + len(g.picture()), steps + g.steps, max(most, g.nv)
                if old:
                    o = scene(old, k * 53 % 640, only)
                    old_unused, old_steps = old_unused + o.unused, old_steps + o.steps
                    differ += o.picture() != g.picture()
            failed += unused > 0 or differ > 0
            print(f"{name:10} {what:14} {sh.waves} waves, {tris / count:5.1f} triangles, up to {most:2} vertices, {unused:3} unused, {steps // count // sh.waves:4} instructions a wave"
                  + (f" | before: {old_unused:3} unused, {old_steps // count // old.waves:4} instructions, {differ} groups differ" if old else ""))
    waste = ROOT / "build/mesh/work/meshwaste.agcsh"                           # keeps its unused vertices: this must be noticed
    if waste.exists() and not scene(Shader(waste), 0, 0).unused:
        failed += 1
        print("the unused vertices of meshwaste went unnoticed")
    return failed > 0


if __name__ == "__main__":
    sys.exit(main())

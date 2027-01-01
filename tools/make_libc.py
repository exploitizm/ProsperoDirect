#!/usr/bin/env python3
"""Write the smallest libc.prx a console accepts beside a title: a library module with one marker, one import and code that
returns 0. Everything in it is made here; no file from a console, a game or an SDK is read. Format facts: docs/research.md.

  python3 tools/make_libc.py OUT.elf
"""
import base64
import hashlib
import struct
import sys
from pathlib import Path

SDK_PS4, SDK_PS5 = 0x08050001, 0x02000009
TEXT, RO, RELRO, DATA = 0x0, 0x4000, 0x8000, 0xC000          # addresses; in the file each is 0x4000 further on
META = DATA + 0x10


def nid(name):
    d = hashlib.sha1(name.encode() + bytes.fromhex("518d64a635ded8c1e6b039b1c3e55230")).digest()
    return base64.b64encode(d[7::-1]).decode()[:11].replace("/", "-")


def elf_hash(s):
    h = 0
    for c in s.encode():
        h = (h << 4) + c
        g = h & 0xf0000000
        h = (h ^ g >> 24) & ~g & 0xffffffff
    return h


def build():
    f = bytearray(0x4000 + META)
    put = lambda addr, data: f.__setitem__(slice(addr + 0x4000, addr + 0x4000 + len(data)), data)

    init, fini = TEXT + 0x100, TEXT + 0x110
    text = bytearray(b"\xcc" * 0x120)
    text[0x100:0x103] = text[0x110:0x113] = b"\x31\xc0\xc3"                      # xor eax, eax; ret
    put(TEXT, text)

    marker, unwind = RO, RO + 0x10
    ro = struct.pack("<I12x", 1)                                                # Need_sceLibc = 1
    ro += struct.pack("<BBBBiI", 1, 0x1b, 3, 0x3b, 8, 0) + struct.pack("<I", 0)  # an unwind header with no entries, an empty table
    put(RO, ro)

    got, preinit, param = RELRO, RELRO + 0x20, RELRO + 0x28

    strings, at = bytearray(b"\0"), {}

    def text_at(s):
        if s not in at:
            at[s] = len(strings)
            strings.extend(s.encode() + b"\0")
        return at[s]

    # library 0 = libkernel's (module 1); library 1 = our own "libc" (module 0)
    names = [("sceKernelUsleep", "A#B", "libkernel#libkernel"), ("Need_sceLibc", "B#A", "libc#libc")]
    syms = bytearray(24)
    syms += struct.pack("<IBBHQQ", text_at(f"{nid(names[0][0])}#{names[0][1]}"), 0x12, 0, 0, 0, 0)
    syms += struct.pack("<IBBHQQ", text_at(f"{nid(names[1][0])}#{names[1][1]}"), 0x11, 3, 6, marker, 4)
    count = len(syms) // 24
    buckets, chains = [0] * count, [0] * count
    for i in range(count - 1, 0, -1):
        b = elf_hash(f"{nid(names[i - 1][0])}#{names[i - 1][2]}") % count
        chains[i], buckets[b] = buckets[b], i
    hashes = struct.pack(f"<II{2 * count}I", count, count, *buckets, *chains)
    relative = struct.pack("<QQq", DATA, 8, init)                               # R_X86_64_RELATIVE
    jump = struct.pack("<QQq", got + 0x18, 1 << 32 | 7, 0)                      # R_X86_64_JUMP_SLOT of symbol 1

    kernel_file, kernel, own_file, own = (text_at(s) for s in ("libkernel.prx", "libkernel", "libc.prx", "libc"))
    str_at = META
    sym_at = str_at + len(strings) + 7 & ~7
    jump_at = sym_at + len(syms)
    rela_at = jump_at + len(jump)
    hash_at = rela_at + len(relative)
    note_at = hash_at + len(hashes) + 3 & ~3
    dyn_at = note_at + 0x24 + 7 & ~7
    dynamic = b"".join(struct.pack("<QQ", t, v) for t, v in (
        (1, kernel_file), (0x61000045, kernel | 0x0101 << 32 | 1 << 48), (0x61000049, kernel | 1 << 32), (0x61000019, 9),
        (14, own_file), (0x61000043, own | 0x0101 << 32), (0x61000011, 0), (0x61000041, own_file),
        (0x61000047, own | 1 << 32 | 1 << 48), (0x61000017, 1 | 1 << 48),
        (7, rela_at), (8, len(relative)), (9, 24), (0x6ffffff9, 1), (23, jump_at), (2, len(jump)), (3, got), (20, 7),
        (6, sym_at), (11, 24), (5, str_at), (10, len(strings)), (4, hash_at), (32, preinit), (33, 8), (25, 0), (27, 0),
        (26, 0), (28, 0), (12, init), (13, fini), (0x6100003f, len(syms)), (0x6100003d, len(hashes)), (0, 0)))
    meta = bytearray(dyn_at + len(dynamic) - META)
    note = struct.pack("<III4s", 4, 0x14, 3, b"GNU") + hashlib.sha1(b"pagc libc module").digest()
    for a, d in ((str_at, strings), (sym_at, syms), (jump_at, jump), (rela_at, relative), (hash_at, hashes), (note_at, note), (dyn_at, dynamic)):
        meta[a - META:a - META + len(d)] = d

    relro = struct.pack("<QQQQ", dyn_at, 0, 0, 0) + bytes(8)
    relro += struct.pack("<QIIIIII", 0x20, 0x3c13f4bf, 3, SDK_PS4, SDK_PS5, 1, 0)
    put(RELRO, relro)
    data = bytes(16)
    put(DATA, data)
    f += meta
    comment_at = len(f) + 7 & ~7
    path = b"libc.prx\0"
    comment = b"PATH" + struct.pack("<II", (12 + len(path) + 3 & ~3) - 8, len(path)) + path
    comment += bytes(-len(comment) % 4)
    tail_at = comment_at + len(comment)
    tail = struct.pack("<III4s", 4, 8, 3, b"SIE") + hashlib.sha1(meta).digest()[:8]
    version_at = tail_at + len(tail)
    twice = struct.pack(">II", SDK_PS5, 1) * 2
    version = struct.pack("<HHB", 0, 1 + 5 + 16, 8) + b"libc:" + twice
    f += bytes(comment_at - len(f)) + comment + tail + version

    F = lambda addr: addr + 0x4000
    headers = [
        (1, 1, F(TEXT), TEXT, len(text), len(text), 0x4000), (1, 4, F(RO), RO, len(ro), len(ro), 0x4000),
        (1, 6, F(RELRO), RELRO, len(relro), len(relro), 0x4000), (0x6474e552, 4, F(RELRO), RELRO, len(relro), 0x4000, 1),
        (1, 6, F(DATA), DATA, len(data), len(data), 0x4000), (0x61000002, 4, F(param), param, 0x20, 0x20, 8),
        (2, 6, F(dyn_at), dyn_at, len(dynamic), len(dynamic), 8), (7, 4, F(RELRO), RELRO, 0, 0, 1),
        (0x6474e550, 4, F(unwind), unwind, 12, 12, 4), (1, 0, F(META), META, len(meta), len(meta), 0x4000),
        (0x6fffff00, 0, comment_at, 0, len(comment), 0, 0x10), (0x6fffff01, 0, version_at, 0, len(version), 0x20, 0x10),
        (4, 0, F(note_at), note_at, 0x24, 0x24, 4), (4, 0, tail_at, 0, len(tail), 0, 4)]
    head = b"\x7fELF\x02\x01\x01\x09\x02" + bytes(7)
    head += struct.pack("<HHIQQQIHHHHHH", 0xfe18, 62, 1, 0, 64, 0, 0, 64, 56, len(headers), 64, 0, 0)
    for kind, flags, off, addr, size, mem, align in headers:
        head += struct.pack("<IIQQQQQQ", kind, flags, off, addr, addr, size, mem, align)
    f[:len(head)] = head
    return bytes(f)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    Path(sys.argv[1]).write_bytes(build())

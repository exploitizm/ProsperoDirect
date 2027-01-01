#!/usr/bin/env python3
"""The module writer's output, read back the way a loader does: every table where the headers say, every symbol found by its hash."""
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import make_libc as m

b = m.build()
assert b == m.build()
assert m.nid("Need_sceLibc") == "P330P3dFF68"
kind, machine = struct.unpack_from("<HH", b, 16)
assert (kind, machine) == (0xfe18, 62)
heads = [struct.unpack_from("<IIQQQQQQ", b, 64 + 56 * i) for i in range(struct.unpack_from("<H", b, 56)[0])]
loads = [h for h in heads if h[0] == 1]
end = 0
for t, flags, off, va, pa, size, mem, align in loads:
    assert off % 0x4000 == va % 0x4000 and off + size <= len(b) and size <= mem and va >= end
    end = va + mem


def at(va, n):
    for h in loads:
        if h[3] <= va and va + n <= h[3] + h[5]:
            return b[h[2] + va - h[3]:][:n]
    raise AssertionError(f"{va:#x} is not in a stored segment")


by = {h[0]: h for h in heads if h[0] != 1}
for t in (0x6474e552, 0x61000002, 2, 0x6474e550):
    h = by[t]
    assert at(h[3], h[5]) == b[h[2]:h[2] + h[5]]
assert struct.unpack("<QIIII", at(by[0x61000002][3], 24)) == (0x20, 0x3c13f4bf, 3, m.SDK_PS4, m.SDK_PS5)
dyn = dict(struct.iter_unpack("<QQ", at(by[2][3], by[2][5])))
strings = at(dyn[5], dyn[10])
text = lambda o: strings[o & 0xffffffff:].split(b"\0")[0].decode()
assert text(dyn[14]) == "libc.prx" and text(dyn[0x61000043]) == "libc" and text(dyn[1]) == "libkernel.prx"
count = dyn[0x6100003f] // 24
symbols = [struct.unpack("<IBBHQQ", at(dyn[6] + 24 * i, 24)) for i in range(count)]
nbucket, nchain = struct.unpack("<II", at(dyn[4], 8))
table = struct.unpack(f"<{nbucket + nchain}I", at(dyn[4] + 8, 4 * (nbucket + nchain)))
assert dyn[0x6100003d] == 8 + 4 * (nbucket + nchain) and nchain == count
for name, library in (("sceKernelUsleep", "libkernel"), ("Need_sceLibc", "libc")):
    i = table[m.elf_hash(f"{m.nid(name)}#{library}#{library}") % nbucket]
    while i and not text(symbols[i][0]).startswith(m.nid(name) + "#"):
        i = table[nbucket + i]
    assert i, name
    if symbols[i][3]:
        assert struct.unpack("<I", at(symbols[i][4], 4)) == (1,)
for where, size in ((dyn[7], dyn[8]), (dyn[23], dyn[2])):
    for offset, info, addend in struct.iter_unpack("<QQq", at(where, size)):
        assert info & 0xffffffff in (7, 8) and at(offset, 8) is not None
for init in (dyn[12], dyn[13]):
    assert at(init, 3) == b"\x31\xc0\xc3"
print("ok")

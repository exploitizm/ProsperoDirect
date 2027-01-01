#!/usr/bin/env python3
"""Compare the console's pictures (step `image`, fetched from /data/pagc) with the software GPU's of the same frames.

  build/rel/test_probes DIR_PC                       makes the reference
  python3 tools/compare_image.py DIR_CONSOLE DIR_PC  prints the differences, writes DIR_CONSOLE/*.png (left: console, right: PC)

Both buffers are 64KB_R_X at 32 bits a pixel. It is untiled here a second way, apart from src/core/surface.c: the equation is entry "16 pipes 4 bpe" of upstream addrlib's
GFX10_SW_64K_R_X_1xaa_PATINFO (MIT, Mesa src/amd/addrlib/src/gfx10/gfx10SwizzlePattern.h).
"""
import struct
import sys
import zlib
from array import array
from pathlib import Path

W, H = 1920, 1080
# For address bits 2 to 15: the coordinate bits whose XOR it is
BITS = ["x0", "x1", "y0", "y1", "y2", "x2", "x3 y3", "x4 y4", "y5 x6", "x5 y6", "y3", "x4", "y6", "x6"]


def part(axis):
    """The pixel offset each coordinate 0..127 of one axis adds (by XOR)."""
    out = []
    for v in range(128):
        n = 0
        for i, bit in enumerate(BITS):
            for b in bit.split():
                if b[0] == axis:
                    n ^= (v >> int(b[1]) & 1) << i
        out.append(n)
    return out


PX, PY = part("x"), part("y")
assert len({x ^ y for x in PX for y in PY}) == 16384


def untile(raw):
    a = array("I", raw)
    across = (W + 127) // 128
    out = array("I", bytes(W * H * 4))
    column = [(x >> 7 << 14, PX[x & 127]) for x in range(W)]
    for y in range(H):
        row, py = (y >> 7) * across << 14, PY[y & 127]
        out[y * W:(y + 1) * W] = array("I", [a[row + c + (p ^ py)] for c, p in column])
    return out


def png(path, left, right):
    rows = bytearray()
    for y in range(0, H, 2):
        rows.append(0)
        for im in (left, right):
            for v in im[y * W:(y + 1) * W:2]:
                rows += bytes((v >> 16 & 255, v >> 8 & 255, v & 255))

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H // 2, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b""))


def compare(console, pc):
    """(pixels that differ at all, pixels where a channel differs by more than 2, largest difference)"""
    any_, big, worst = 0, 0, 0
    for a, b in zip(console, pc):
        if a != b:
            any_ += 1
            k = max(abs((a >> s & 255) - (b >> s & 255)) for s in (0, 8, 16, 24))
            big += k > 2
            worst = max(worst, k)
    return any_, big, worst


def main():
    ours, reference = Path(sys.argv[1]), Path(sys.argv[2])
    bad = 0
    for name in ("clear", "triangle", "gears"):
        a = untile((ours / f"{name}.raw").read_bytes())
        b = untile((reference / f"{name}.raw").read_bytes())
        any_, big, worst = compare(a, b)
        drawn = sum(v != 0xff203040 for v in b)
        print(f"{name:9} {drawn} pixels drawn, {any_} differ, {big} by more than 2 steps, largest {worst}")
        bad += big > max(drawn // 200, 0)              # edge pixels may round the other way
        png(ours / f"{name}.png", a, b)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()

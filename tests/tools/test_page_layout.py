#!/usr/bin/env python3
"""The tables of tools/replay/cook.c that straighten a captured 64 KiB page, against AMD's 64KB_2D layout of GFX12.

The rows below are the address bits from bit 0 up, from Mesa's src/amd/addrlib/src/gfx12/gfx12SwizzlePattern.h (MIT),
GFX12_SW_64KB_2D_1xAA_PATINFO. '-' is a bit inside an element."""
import pathlib
import re
import sys

GFX12 = [
    "x0 x1 y0 x2 y1 y2 x3 y3 y4 x4 y5 x5 y6 x6 y7 x7",
    "- x0 y0 x1 y1 x2 y2 x3 y3 x4 y4 x5 y5 x6 y6 x7",
    "- - x0 y0 x1 y1 x2 y2 y3 x3 y4 x4 y5 x5 y6 x6",
    "- - - x0 y0 x1 x2 y1 y2 x3 y3 x4 y4 x5 y5 x6",
    "- - - - x0 y0 x1 y1 y2 x2 y3 x3 y4 x4 y5 x5",
]


def table(text, name):
    body = re.search(r"PAGE_%s\[2\]\[5\]\[8\] = \{(.*?)\};" % name, text, re.S)[1]
    return [[int(v, 0) for v in row.split(",")] for row in re.findall(r"\{([^{}]*)\}", body)]


def main():
    text = (pathlib.Path(__file__).resolve().parents[2] / "tools/replay/cook.c").read_text()
    bad = 0
    for axis, rows in (("x", table(text, "X")[:5]), ("y", table(text, "Y")[:5])):
        for size, (row, want) in enumerate(zip(rows, GFX12, strict=True)):
            bits = want.split()
            expect = [1 << bits.index(f"{axis}{i}") for i in range(sum(b[0] == axis for b in bits))]
            if row != expect:
                bad += 1
                print(f"elements of {1 << size} bytes, {axis}: {row}, not {expect}")
    for size, (x, y) in enumerate(zip(table(text, "X")[5:], table(text, "Y")[5:], strict=True)):   # GFX10.3: each address bit once
        top = {0}
        for v in x + y:
            top |= {t ^ v for t in top}
        if len(top) != 65536 >> size or max(top) >= 65536 or any(t & ((1 << size) - 1) for t in top):
            bad += 1
            print(f"GFX10.3, elements of {1 << size} bytes: {len(top)} places")
    print("test_page_layout:", "FAILED" if bad else "ALL PASSED")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())

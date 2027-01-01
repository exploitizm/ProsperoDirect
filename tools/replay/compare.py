#!/usr/bin/env python3
"""Compares pictures the console's replay saved with the reference backend's.
  python3 tools/replay/compare.py RAW_DIR REF_DIR [DIFF_DIR]     f<number>.raw against f-f<number>.png
Prints for each: pixels that differ, the largest difference in a channel, how many differ by more than 1, 4 and 16, and where."""
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    raws = sorted(Path(sys.argv[1]).glob("f*.raw"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    same = 0
    for p in raws:
        n = int(re.findall(r"\d+", p.name)[0])
        a = np.fromfile(p, np.uint32, 4)
        w, h = int(a[1]), int(a[2])
        ours = np.fromfile(p, np.uint8, offset=16).reshape(h, w, 4)[..., :3]
        ref = Path(sys.argv[2]) / f"f-f{n}.png"
        if not ref.exists():
            print(f"{p.name}: no {ref.name}")
            continue
        want = np.asarray(Image.open(ref).convert("RGB"))
        if want.shape != ours.shape:
            print(f"{p.name}: {ours.shape} against {want.shape}")
            continue
        d = np.abs(ours.astype(np.int16) - want).max(axis=2)
        swapped = np.abs(ours[..., ::-1].astype(np.int16) - want).max(axis=2)
        note = ""
        if swapped.mean() < d.mean():
            d, ours, note = swapped, ours[..., ::-1], ", blue first"
        bad = d > 0
        same += not bad.any()
        where = ""
        if bad.any():
            ys, xs = np.nonzero(bad)
            where = f", in x {xs.min()}..{xs.max()}, y {ys.min()}..{ys.max()}"
        print(f"{p.name}: {bad.sum()} of {w * h} pixels differ ({100 * bad.mean():.4f} %), at most {d.max()}, over 1: {(d > 1).sum()}, over 4: {(d > 4).sum()}, over 16: {(d > 16).sum()}{where}{note}")
        if out:
            Image.fromarray(ours).save(out / f"f{n}.png")
            Image.fromarray(np.minimum(d * 16, 255).astype(np.uint8)).save(out / f"f{n}-diff.png")
    print(f"{same} of {len(raws)} pictures equal")


if __name__ == "__main__":
    main()

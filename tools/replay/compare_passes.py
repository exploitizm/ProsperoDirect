#!/usr/bin/env python3
"""Pairs the render passes the console saved (step passes:N) with the reference backend's frame dump, in order.
  python3 tools/replay/compare_passes.py RUN.log RAW_DIR REF_DUMP_DIR [OUT_DIR]     OUT_DIR: ours above the reference's, for each that differs
Both are compared as the reference's 8-bit PNGs: floats clamped to 0..1, or x/(1+x) for float colours."""
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

F11 = lambda v, m: np.ldexp(np.where(v >> m, 1.0, 0.0) + (v & (1 << m) - 1) / (1 << m), np.maximum((v >> m).astype(int), 1) - 15)


def texels(path):
    head = np.fromfile(path, np.uint32, 4)
    fmt, w, h = int(head[0]), int(head[1]), int(head[2])
    raw = np.fromfile(path, np.uint8, offset=16)
    kind = {5: ("<f2", 1), 10: ("<f4", 1), 61: ("<f4", 1), 63: ("<f4", 1), 17: ("<f2", 2), 36: ("<f2", 4)}
    if fmt in kind:
        t, n = kind[fmt]
        return raw.view(t).reshape(h, w, n).astype(np.float32), True
    if fmt == 34:
        v = raw.view("<u4").reshape(h, w)
        return np.stack([F11(v & 0x7FF, 6), F11(v >> 11 & 0x7FF, 6), F11(v >> 22, 5)], 2).astype(np.float32), True
    if fmt == 60:
        return raw.view("<u2").reshape(h, w, 1) / np.float32(65535), False
    n = {1: 1, 13: 2, 25: 4, 26: 4, 27: 4, 2: 1}[fmt]
    a = raw.reshape(h, w, n)
    return (np.maximum(a.astype(np.int8), -127) / np.float32(254) + np.float32(0.5) if fmt in (2, 27) else a / np.float32(255)), False   # signed: as the PNGs, 0 in the middle


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    log, raws, ref = Path(sys.argv[1]).read_text(), Path(sys.argv[2]), Path(sys.argv[3])
    out = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    ours = {}
    for m in re.finditer(r"^pass (\d+) target (\d): (\d+)x(\d+) format (\d+) level (\d+) layer (\d+) memory (\S+), submission (\d+), (\d+) draws", log, re.M):
        ours.setdefault(int(m[1]), []).append((int(m[2]), int(m[3]), int(m[4]), int(m[6]), int(m[7]), int(m[10])))
    # Theirs by what they draw into: address, level and layer of the first target, or of depth. The n-th here is the n-th there.
    there, count = {}, 0
    for part in re.split(r"^(?=pass )", (ref / "passes.txt").read_text(), flags=re.M):
        m = re.match(r"pass (\d+): render pass, draws (\d+), area (\d+)x(\d+)", part)
        t = re.search(r"^  t[0d]: .* level (\d+) layers (\d+)\+.* addr 0x([0-9a-f]+)", part, re.M)
        if m and t and int(m[2]):
            there.setdefault((int(t[3], 16), int(t[1]), int(t[2])), []).append((int(m[1]), int(m[2]), int(m[3]), int(m[4])))
            count += 1
    print(len(ours), "passes here,", count, "there")
    where = {int(m[1]): (int(m[4], 16), int(m[2]), int(m[3])) for m in reversed(list(re.finditer(r"^pass (\d+) target \d: .* level (\d+) layer (\d+) memory 0x([0-9a-f]+)", log, re.M)))}
    for n, targets in sorted(ours.items()):
        if not there.get(where[n]):
            print(f"pass {n}: nothing there draws into {where[n][0]:x} level {where[n][1]} layer {where[n][2]}")
            continue
        seq, draws, w, h = there[where[n]].pop(0)
        for t, tw, th, level, layer, d in targets:
            name = f"pass {n}/{seq:04d} t{t} {tw}x{th}"
            found = [p for p in ref.glob(f"pass_{seq:04d}_t{'d' if t == 8 else t}_*.png")]
            if not tw or not found:
                print(f"{name}: not compared ({d} draws, {draws} there: {w}x{h})")
                continue
            tm = [p for p in found if p.stem.endswith("_tm")]
            a, is_float = texels(raws / f"p{n:03d}t{t}.raw")
            b = np.asarray(Image.open(tm[0] if tm else found[0]))
            b = b[..., None] if b.ndim == 2 else b
            if tm:
                a = np.maximum(np.nan_to_num(a), 0)
                a = a / (1 + a)
            if t == 8:                                                   # the reference stretches depth to its range
                low, high = float(a.min()), float(a.max())
                a = (a - low) / (high - low) if high > low else a * 0
            c = min(3, a.shape[2], b.shape[2])
            a = (np.clip(np.nan_to_num(a), 0, 1) * 255 + 0.5).astype(np.int16)[..., :c]
            if a.shape[:2] != b.shape[:2]:
                if b.shape[0] == a.shape[0] and b.shape[1] > a.shape[1]:
                    b = b[:, layer * a.shape[1]:(layer + 1) * a.shape[1]] if b.shape[1] >= (layer + 1) * a.shape[1] else b[:, :a.shape[1]]
                else:
                    print(f"{name}: sizes differ, {b.shape} there")
                    continue
            e = np.abs(a - b[..., :c].astype(np.int16)).max(2)
            print(f"{name} level {level} layer {layer}, {d}/{draws} draws: mean difference {e.mean():.3f}, at most {e.max()}, over 4: {100 * (e > 4).mean():.2f} %")
            if out and (e > 4).mean() > 0.001:
                k = max(1, a.shape[1] // 1000)
                both = np.concatenate([a, b[..., :c].astype(np.int16)], 0)[::k, ::k].astype(np.uint8)
                both = both[..., 0] if c == 1 else np.concatenate([both, both[..., :1]], 2) if c == 2 else both
                Image.fromarray(both).save(out / f"{n:03d}-t{t}.png")


if __name__ == "__main__":
    main()

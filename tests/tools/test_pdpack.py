#!/usr/bin/env python3
"""tools/pdpack.py on packs made up here: what goes in comes out, in a merged and in a compressed pack; damage is refused."""
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.dont_write_bytecode = True
import pdpack as p  # noqa: E402

try:
    from compression import zstd  # noqa: F401
except ImportError:
    print("skipped: Python without compression.zstd (3.14 has it)")
    sys.exit(77)

R = random.Random(7)


def write(path, rows):
    o = bytearray(p.HEAD.size + p.ENTRY.size * len(rows))
    p.HEAD.pack_into(o, 0, b"PAGCP01\0", len(rows), 1)
    for i, (e, code, store) in enumerate(rows):
        e = list(e)
        o += bytes(-len(o) % 16)
        e[p.CODE], e[p.CODE_SIZE] = len(o), len(code)
        o += code
        o += bytes(-len(o) % 4)
        e[p.STORE], e[p.STORES] = len(o) if store else 0, len(store) // 8
        o += store
        p.ENTRY.pack_into(o, p.HEAD.size + p.ENTRY.size * i, *e)
    path.write_bytes(o)


def rows(keys, tag):
    words = [R.randbytes(8) for _ in range(64)]
    return [([bytes([k]) * 32, k % 8, variant, 0, 0, 0, 0, 0, 0, *[k % 7] * 5, 0, 0, k % 2], tag + b"".join(R.choices(words, k=R.randrange(20, 300))), R.randbytes(8 * (k % 4)))
            for k in keys for variant in range(1 + k % 3)]


def plain(rows_):
    return sorted((e[p.KEY], *e[1:5], *e[9:], code, store) for e, code, store in rows_)


def refused(path):
    r = subprocess.run([sys.executable, "-B", ROOT / "tools/pdpack.py", "info", path], capture_output=True, text=True)
    return r.returncode != 0 and "Traceback" not in r.stderr


with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    a, b = rows(range(120), b"a"), rows(range(100, 160), b"b")
    write(d / "a", a), write(d / "b", b)
    assert plain(p.load(d / "a")[1]) == plain(a)
    p.merge(d / "a", d / "b", d / "m")
    both = p.load(d / "m")[1]
    assert len(both) == len({(e[0], *e[1:5]) for e, _, _ in a + b})
    assert all(code[:1] == (b"b" if e[p.KEY][0] >= 100 else b"a") for e, code, _ in both), "of two alike the second pack's must win"
    for name, want in (("m", both), ("few", a[:2])):
        write(d / "few", a[:2])
        p.compress(d / name, d / "z", 2)
        first = (d / "z").read_bytes()
        assert plain(p.load_z(d / "z")[1]) == plain(want)
        p.compress(d / name, d / "z", 2)
        assert (d / "z").read_bytes() == first, "the same pack must give the same file"
    whole = (d / "a").read_bytes()
    for cut in (4, 15, 200, len(whole) // 2):
        (d / "cut").write_bytes(whole[:cut])
        assert refused(d / "cut"), f"a pack cut off after {cut} bytes was taken"
print("pdpack: passed")

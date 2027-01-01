#!/usr/bin/env python3
"""tools/replay/list_shaders.py on SPIR-V made up here: the variants follow from what each shader reads and writes."""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/replay"))
sys.dont_write_bytecode = True
try:
    import list_shaders as ls
except ModuleNotFoundError as e:
    if e.name not in ("compression", "compression.zstd"):
        raise
    print("skipped: Python without compression.zstd (3.14 has it)")
    sys.exit(77)


def spirv(*variables):
    """A module's head with variables (storage class, location or None); then a function with one more, which must not count."""
    w = [0x07230203, 0x10600, 0, 99, 0]
    for i, (_, loc) in enumerate(variables):
        if loc is not None:
            w += [4 << 16 | 71, 10 + i, 30, loc]
    for i, (storage, _) in enumerate(variables):
        w += [4 << 16 | 59, 1, 10 + i, storage]
    w += [5 << 16 | 54, 2, 50, 0, 3, 4 << 16 | 59, 1, 10, 3]
    return struct.pack(f"<{len(w)}I", *w)


IN, OUT = 1, 3
assert ls.locations(spirv((IN, 4), (OUT, 1), (OUT, None), (IN, 0)), IN) == [0, 4]
for broken in (b"", b"1234" * 6, spirv((IN, 0))[:-2], spirv((IN, 0))[:20] + struct.pack("<I", 9 << 16 | 71)):
    try:
        ls.locations(broken, IN)
    except ValueError:
        continue
    raise AssertionError("damaged SPIR-V was read")

SHADERS = {  # key: (stage, module, lines expected with --rates 0x3,0x6,0x8)
    "a" * 64: ("fs", spirv((OUT, 0), (OUT, 2)), ["0x404 0x0 0 0", "0x4 0x0 0 0", "0x0 0x0 0 0"]),
    "b" * 64: ("ps", spirv((IN, 0)), ["0x0 0x0 0 0"]),
    "c" * 64: ("vs", spirv((IN, 0), (IN, 1), (IN, 2), (OUT, 0)), ["0x0 0x0 0 0", "0x0 0x3 0 0", "0x0 0x6 0 0"]),
    "d" * 64: ("mesh", spirv((OUT, 0)), ["0x0 0x0 0 0", "0x0 0x0 0 1"]),
    "e" * 64: ("task", spirv(), ["0x0 0x0 0 0"]),
    "f" * 64: ("cs", spirv(), ["0x0 0x0 0 0"]),
}
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    (d / "spirv").mkdir()
    for key, (stage, module, _) in SHADERS.items():
        (d / f"spirv/{key}.spv").write_bytes(module)
        (d / f"spirv/{key}.res.json").write_text(json.dumps({"stage": stage}))
    (d / f"spirv/{'9' * 64}.res.json").write_text('{"stage": "vs"}')   # without its .spv: named and left out
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "tools/replay/list_shaders.py"), *a], capture_output=True, text=True)
    r = run(str(d / "spirv"), str(d / "list.txt"), "--rates", "0x3,0x6,0x8")
    assert r.returncode == 0 and "999999" in r.stderr, r.stderr
    want = [f"{k} {'fs' if s == 'ps' else s} {line}" for k, (s, _, lines) in sorted(SHADERS.items()) for line in lines]
    assert (d / "list.txt").read_text().splitlines() == want
    (d / "empty").mkdir()
    assert run(str(d / "empty"), str(d / "none.txt")).returncode == 1 and not (d / "none.txt").exists()
print("list_shaders: ok")

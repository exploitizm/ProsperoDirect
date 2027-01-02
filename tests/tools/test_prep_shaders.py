#!/usr/bin/env python3
"""prep_shaders.py: what --resume takes over, and how it calls the compiler. Uses a stand-in for pdirect-cc."""
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.version_info < (3, 14):
    print("needs Python 3.14 (compression.zstd)")
    sys.exit(77)
ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / "tools/replay/prep_shaders.py"
# Writes a file of 64 bytes with a valid start for each job, notes the jobs it was given, and refuses absolute paths.
STAND_IN = f'''#!{sys.executable}
import struct, sys
from pathlib import Path
text = Path(sys.argv[-1]).read_text()
with open("calls.txt", "a") as f:
    f.write(text)
if "--progress" in sys.argv:
    print("progress 1 1")
for line in text.splitlines():
    if line.startswith("out "):
        assert not Path(line[4:]).is_absolute()
        Path(line[4:]).write_bytes(struct.pack("<IHHI", 0x48534741, 1, 0, 64) + bytes(52))
'''


def main():
    if os.name != "posix":
        return 77
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp) / "Jürgen's folder"
        spirv, work = t / "spirv", t / "work"
        spirv.mkdir(parents=True)
        cc = t / "cc"

        def compiler(text):
            cc.write_text(text)
            cc.chmod(0o755)

        compiler(STAND_IN)
        keys = [f"{i:x}" * 64 for i in range(1, 4)]
        for k in keys:
            (spirv / f"{k}.spv").write_bytes(struct.pack("<5I", 0x07230203, 0x10600, 0, 1, 0) + bytes.fromhex(k))
            (spirv / f"{k}.res.json").write_text(json.dumps({"stage": "fs"}))

        def run(lines, *more, want=0):
            (t / "list.txt").write_text("\n".join(lines) + "\n")
            (work / "calls.txt").unlink(missing_ok=True)
            r = subprocess.run([sys.executable, str(PREP), str(t / "list.txt"), str(spirv), str(t / "out.pdpack"), "--work", str(work),
                                "--compiler", str(cc), "--no-isa-check", "--progress", *more], capture_output=True, text=True)
            assert r.returncode == want, r.stdout + r.stderr
            calls = (work / "calls.txt").read_text() if (work / "calls.txt").exists() else ""
            return calls.count("stage "), struct.unpack_from("<8sI", (t / "out.pdpack").read_bytes())[1] if not want else 0, r.stdout

        lines = [f"{keys[0]} fs 0x4 0x0 0 0", f"{keys[1]} fs 0x4 0x0 0 0", f"{keys[1]} fs 0x4 0x0 5 0"]
        jobs, entries, out = run(lines, "--resume")
        assert (jobs, entries) == (2, 3) and "progress 1 1" in out, (jobs, entries, out)   # one job serves both alpha functions
        assert run(lines, "--resume")[:2] == (0, 3)                                        # nothing left to compile
        assert run(lines)[:2] == (2, 3)                                                    # without --resume all of it
        assert run([*lines, f"{keys[2]} fs 0x4 0x0 0 0"], "--resume")[:2] == (1, 4)        # only the new one
        half = sorted((work / "agcsh").iterdir())[0]
        half.write_bytes(half.read_bytes()[:40])                                           # as a stopped run leaves it
        assert run(lines, "--resume")[:2] == (1, 3)
        (spirv / f"{keys[0]}.spv").write_bytes((spirv / f"{keys[0]}.spv").read_bytes() + bytes(4))
        assert run(lines, "--resume")[:2] == (1, 3)                                        # its SPIR-V changed
        compiler(STAND_IN + "# another version\n")
        assert run(lines, "--resume")[:2] == (2, 3)                                        # the compiler changed
        compiler(f"#!{sys.executable}\nraise SystemExit(3)\n")
        run(lines, "--resume", want=1)
    print("prep_shaders: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())

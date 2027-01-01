"""Output components a vertex shader never writes, or writes on some paths only, get a fixed value and not what an earlier draw left.

  python3 tests/tools/test_unwritten.py GLSLANG PDIRECT_CC
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = """#version 450
layout(location = 0) in vec4 p;
layout(location = 0) out vec4 all_of_it;
layout(location = 1) out vec4 no_w;
layout(location = 2) out vec4 sometimes;
layout(location = 3) out vec3 three;
void main() {
    gl_Position = p;
    all_of_it = p * 2.0;
    no_w.xyz = p.xyz * 3.0;
    if (p.x > 0.5) sometimes = p * 4.0;
    three = p.xyz * 5.0;
}
"""


def exports(glslang, cc, w):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "a.vert").write_text(SOURCE)
        subprocess.run([glslang, "-V", "-o", d / "a.spv", d / "a.vert"], check=True, stdout=subprocess.DEVNULL)
        (d / "jobs").write_text(f"in {d}/a.spv\nout {d}/a.agcsh\nstage vs\nunwritten_w {w}\nend\n")
        subprocess.run([cc, d / "jobs"], check=True)
        text = subprocess.run([sys.executable, ROOT / "tools/isa_check.py", "--print", d / "a.agcsh"], check=True, capture_output=True, text=True).stdout
    return text, {int(m[1]): [x.strip() for x in m[2].split(",")] for m in re.finditer(r"exp param(\d) (.*)", text)}


def value(text, reg):
    """the constants moved into this register, in the order of the code"""
    return re.findall(rf"v_mov_b32_e32 {reg}, (\S+)", text)


for w, constant in ((0, "0"), (1, "1.0")):
    code, out = exports(sys.argv[1], sys.argv[2], w)
    assert len(out) == 4, out
    for slot in (0, 1, 2):
        assert "off" not in out[slot], (w, slot, out)
    assert out[3][3].split()[0] == "off", out                       # three components are all there is
    assert constant in value(code, out[1][3].split()[0]), (w, out[1], code)
    # The path that writes nothing: chosen by a condition, or moved into the register before the branch.
    for k, want in ((0, "0"), (3, constant)):
        reg = out[2][k].split()[0]
        assert want in value(code, reg) + re.findall(rf"v_cndmask_b32_e32 {reg}, (\S+),", code), (w, reg, code)
print("unwritten outputs: ok")

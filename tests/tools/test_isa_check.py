#!/usr/bin/env python3
"""The instruction checker must refuse what gfx1013 cannot run: each planted instruction is found, and clean code passes."""
import importlib.util
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("isa_check", ROOT / "tools/isa_check.py")
isa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(isa)

END = "s_endpgm"
CLEAN = ["s_mov_b32 s0, 0x12345678", "v_fma_f32 v0, v1, v2, v3", "v_cmp_lt_f32_e64 s[4:5], v0, v1",
         "image_sample v[0:3], [v4, v9], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D", "s_load_dword s0, s[4:5], 0x10",
         "buffer_load_dword v1, v2, s[4:7], s8 offen offset:16"]
# (assembled for, instruction, what the report must say)
PLANTED = [
    ("gfx1013", "v_mad_f32 v0, v1, v2, v3", "is v_dot2c_f32_f16"),               # gone in GFX10.3, so the compiler cannot have meant it
    ("gfx1030", "v_fma_legacy_f32 v0, v1, v2, v3", "v_mad_legacy_f32 v0, v1, v2, v3: is v_fma_legacy_f32"),      # valid on gfx1013, but another instruction
    ("gfx1030", "v_fmac_legacy_f32 v0, v1, v2", ""),
    ("gfx1030", "v_dot2_i32_i16 v0, v1, v2, v3", ""),
    ("gfx1030", "buffer_atomic_csub v1, off, s[4:7], s8 glc", ""),
    ("gfx1030", "global_load_dword_addtid v1, s[2:3] offset:16", ""),
    ("gfx1030", "scratch_load_dword v1, v2, off offset:4", "FLAT_SCRATCH"),
    ("gfx1030", "s_setreg_b32 hwreg(HW_REG_FLAT_SCR_LO), s0", "FLAT_SCRATCH"),
    ("gfx1030", "s_inst_prefetch 3", "can hang"),
    ("gfx1030", "s_sethalt 1", "privileged"),
    ("gfx1030", "image_sample_d v[0:3], [v4, v9, v7, v6, v5, v11], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D", "more than 5"),
]


def assemble(cpu, lines):
    p = subprocess.run([shutil.which("llvm-mc"), "-triple=amdgcn", f"-mcpu={cpu}", "-mattr=+wavefrontsize64", "-show-encoding"],
                       input="\n".join(lines) + "\n", capture_output=True, text=True)
    found = re.findall(r"encoding: \[([^\]]*)\]", p.stdout)
    if p.returncode or len(found) != len(lines):
        raise SystemExit(f"llvm-mc {cpu}: {p.stderr}")
    return b"".join(bytes(int(b, 16) for b in f.split(",")) for f in found)


def container(code):
    """As much of a .agcsh 1.0 file as the checker reads: the header, the section table, the code and its size."""
    h = bytearray(64 + 32)
    at = len(h)
    struct.pack_into("<IHHI", h, 0, 0x48534741, 1, 0, at + len(code) + 4)
    h[30] = 64
    struct.pack_into("<I", h, 56, 2)
    struct.pack_into("<IIII", h, 64, 1, at, len(code), 0)
    struct.pack_into("<IIII", h, 80, 2, at + len(code), 4, 0)
    return bytes(h) + code + struct.pack("<I", len(code))


def main():
    if not shutil.which("llvm-mc"):
        print("skipped: llvm-mc is missing")
        return 77
    fails = []
    end, clean = assemble("gfx1013", [END]), assemble("gfx1013", CLEAN)
    with tempfile.TemporaryDirectory() as d:
        def report(name, code):
            p = Path(d, name + ".agcsh")
            p.write_bytes(container(code))
            return [why for _, why in isa.check(([p], False, 64))[0]]
        if (r := report("clean", clean + end)):
            fails.append(f"clean code refused: {r}")
        for i, (cpu, text, want) in enumerate(PLANTED):
            r = report(f"planted{i}", clean + assemble(cpu, [text]) + clean + end)
            if not r or not any(want in x for x in r):
                fails.append(f"planted {text}: {r or 'not found'}")
        if not any("past its end" in x for x in report("endless", clean)):
            fails.append("code without an end was accepted")
        if not report("cut", clean + assemble("gfx1013", ["s_mov_b32 s0, 0x12345678"])[:4]):
            fails.append("code cut inside an instruction was accepted")
    print("\n".join(fails) or f"{len(PLANTED) + 2} planted faults found, clean code passes")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

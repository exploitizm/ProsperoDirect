#!/usr/bin/env python3
"""Assemble a hand-written gfx1013 shader and pack it as .agcsh, or as a C header holding the same bytes.

  python3 tools/agcsh_pack.py shaders/tri.vs.s OUT.agcsh|OUT.h

`//@` lines in the source describe what the assembler does not know; shaders/ has examples. RSRC1, RSRC2 and the code
address registers are made here. Needs llvm-mc and llvm-objcopy (LLVM_SUFFIX=-21 picks a version).
"""
import hashlib
import os
import re
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUFFIX = os.environ.get("LLVM_SUFFIX", "")
STAGES = {"vs": (1, 1, 0x8C), "fs": (2, 2, 0x0C), "cs": (3, 3, 0x240)}     # name: API stage, hardware stage, USER_DATA_0
USER = ["", "TABLE_CONST", "TABLE_RES", "HEAP_TEX", "HEAP_SAMP", "TABLE_VERTEX", "PUSH_INLINE", "PUSH_PTR", "BASE_VERTEX"]
CX, SH, UC = 1, 2, 3
LITERAL, CODE_LO, CODE_HI = 1, 2, 3
FLOAT_MODE = 192 << 12 | 1 << 21                      # keep 16/64-bit denormals, DX10_CLAMP


def registers():
    found = re.findall(r"^#define (CX|SH|UC)_(\w+) (0x[0-9a-f]+)$", (ROOT / "src/pm4/regs.h").read_text(), re.M)
    return {f"{s}_{n}": ({"CX": CX, "SH": SH, "UC": UC}[s], int(v, 16)) for s, n, v in found}


def directives(path):
    for line in path.read_text().splitlines():
        if line.startswith("//@ include"):
            yield from directives(path.parent / line.split()[2])
        elif line.startswith("//@"):
            yield line.split()[1:]


def assemble(path):
    with tempfile.TemporaryDirectory() as tmp:
        obj, out = Path(tmp, "o"), Path(tmp, "bin")
        subprocess.run([f"llvm-mc{SUFFIX}", "-arch=amdgcn", "-mcpu=gfx1013", "-mattr=+wavefrontsize64,-wavefrontsize32",
                        "-filetype=obj", "-I", path.parent, "-o", obj, path], check=True)
        subprocess.run([f"llvm-objcopy{SUFFIX}", "-O", "binary", "--only-section=.text", obj, out], check=True)
        code = out.read_bytes()
    code += struct.pack("<I", 0xBF9F0000) * (-len(code) // 4 % 16 + 48)   # s_code_end: the fetcher reads 3 lines ahead
    return code


def pack(path):
    regs, one, user, res, vary, inputs, rows = registers(), {}, [], [], [], [], []
    RES_KIND = {"ubo": 1, "ssbo": 2, "tex": 3, "samp": 4, "texsamp": 5, "img": 6}
    RES_MODE = {"const": 1, "res": 2, "heap": 3}
    for d in directives(path):
        if d[0] in ("stage", "wave", "sgprs", "vgprs", "threads"):
            one[d[0]] = d[1]
            if d[0] == "threads" and len(d) > 2:
                one["rows"] = d[2]
        elif d[0] == "user":
            user.append((USER.index(d[1]), 0, int(d[2]), int(d[3])))
        elif d[0] == "res":
            # res KIND BINDING const OFFSET | res KIND BINDING res OFFSET | res KIND BINDING heap SLOT OFFSET
            kind, binding, mode = RES_KIND[d[1]], int(d[2]), RES_MODE[d[3]]
            hslot, off = (int(d[4]), int(d[5], 0)) if mode == 3 else (0, int(d[4], 0))
            res.append((binding, kind, mode, 1, hslot, off, 0, 0, 0))
        elif d[0] == "varying":
            vary.append((int(d[2]), int(d[4]), int(d[6])))
        elif d[0] == "input":
            inputs.append((int(d[2]), int(d[4]), ["float", "sint", "uint"].index(d[5])))
        elif d[0] == "reg":
            rows.append((*regs[d[1]], LITERAL, int(d[2], 0), 0xFFFFFFFF))
        else:
            raise SystemExit(f"{path}: unknown directive {d[0]}")
    api, hw, user_reg = STAGES[one["stage"]]
    sgprs, vgprs, wave = int(one["sgprs"]), int(one["vgprs"]), int(one["wave"])
    count = max((u[2] + u[3] for u in user), default=0)
    rsrc1 = (vgprs + (3 if wave == 64 else 7)) // (4 if wave == 64 else 8) - 1 | FLOAT_MODE
    rsrc2 = (count & 31) << 1 | (count >> 5) << 27
    if hw == 1:
        rsrc1 |= 1 << 27                              # WGP mode
        names = "SH_SPI_SHADER_PGM_LO_ES", "SH_SPI_SHADER_PGM_HI_ES", "SH_SPI_SHADER_PGM_RSRC1_GS", "SH_SPI_SHADER_PGM_RSRC2_GS"
    elif hw == 3:                                     # the workgroup's x follows the user SGPRs; with rows of threads its y, too, and v1 is the row
        rsrc1 |= 1 << 29                              # WGP mode
        rsrc2 |= 1 << 7 | ((1 << 8 | 1 << 11) if "rows" in one else 0)
        for name, v in (("NUM_THREAD_X", int(one["threads"])), ("NUM_THREAD_Y", int(one.get("rows", 1))), ("NUM_THREAD_Z", 1), ("RESOURCE_LIMITS", 0), ("PGM_RSRC3", 0)):
            rows.append((*regs["SH_COMPUTE_" + name], LITERAL, v, 0xFFFFFFFF))
        names = "SH_COMPUTE_PGM_LO", "SH_COMPUTE_PGM_HI", "SH_COMPUTE_PGM_RSRC1", "SH_COMPUTE_PGM_RSRC2"
    else:
        rows.append((*regs["CX_SPI_PS_IN_CONTROL"], LITERAL, len(vary), 0xFFFFFFFF))
        names = "SH_SPI_SHADER_PGM_LO_PS", "SH_SPI_SHADER_PGM_HI_PS", "SH_SPI_SHADER_PGM_RSRC1_PS", "SH_SPI_SHADER_PGM_RSRC2_PS"
    rows += [(*regs[names[0]], CODE_LO, 0, 0xFFFFFFFF), (*regs[names[1]], CODE_HI, 0, 0xFF),
             (*regs[names[2]], LITERAL, rsrc1, 0xFFFFFFFF), (*regs[names[3]], LITERAL, rsrc2, 0xFFFFFFFF)]
    code = assemble(path)
    text = path.read_bytes()
    sections = [
        (2, struct.pack("<IIHHHHII4H", len(code), 0, sgprs, vgprs, count, user_reg, 0, 0, *((int(one["threads"]), int(one.get("rows", 1)), 1) if hw == 3 else (0, 0, 0)), 0)),
        (3, b"".join(struct.pack("<BBHIII", s, k, 0, o, v, m) for s, o, k, v, m in sorted(rows))),
        (4, b"".join(struct.pack("<HHBBH", k, i, f, n, 0) for k, i, f, n in user)),
        (5, b"".join(struct.pack("<HBBHHIBBH", *r) for r in res)),
        (6, b"".join(struct.pack("<BBBBI", loc, slot, comps, 0, 0) for loc, slot, comps in vary)),
        (7, b"".join(struct.pack("<BBBB", loc, comps, t, 0) for loc, comps, t in inputs)),
        (8, b"hand-written, llvm-mc gfx1013\0"),
        (1, code),
    ]
    sections = [s for s in sections if s[1]]
    at, table, body = 64 + 16 * len(sections), b"", b""
    for kind, data in sections:
        pad = -at % (256 if kind == 1 else 4)
        table += struct.pack("<IIII", kind, at + pad, len(data), 0)
        body += bytes(pad) + data
        at += pad + len(data)
    # hand-written code uses nothing that differs between the profiles and follows the GFX10.1 hazard rules
    h = hashlib.sha256(text).digest()
    head = lambda crc: struct.pack("<IHHIIIIIBBBBQQQII", 0x48534741, 1, 0, at, crc, 1013, 0b0110, 2, api, hw, wave, 0,
                                   *struct.unpack("<QQQ", h[:24]), len(sections), 0)
    assert len(head(0)) == 64
    return head(zlib.crc32(head(0) + table + body)) + table + body


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    data = pack(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".h":
        name = "SH_" + re.sub(r"\W", "_", src.name.removesuffix(".s")).upper()
        words = struct.unpack(f"<{len(data) // 4}I", data) if len(data) % 4 == 0 else None
        assert words, "size is no multiple of 4"
        out.write_text(f"// Generated from shaders/{src.name}\nstatic const uint32_t {name}[] = {{\n" +
                       "\n".join("    " + " ".join(f"{w:#x}," for w in words[i:i + 10]) for i in range(0, len(words), 10)) + "\n};\n")
    else:
        out.write_bytes(data)


if __name__ == "__main__":
    main()

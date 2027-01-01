#!/usr/bin/env python3
"""Check .agcsh code instruction by instruction against LLVM's gfx1013 table.

  python3 tools/isa_check.py [-j N] [--print] FILE...|DIRECTORY...      --print: show the disassembly

Refuses
- an encoding gfx1013 does not have, and one that means something else there than on GFX10.3, the level the compiler
  selects instructions for (v_fma_legacy_f32 is v_mad_legacy_f32 on gfx1013);
- instructions this console must not run: FLAT_SCRATCH, accelerated dot products, s_inst_prefetch, privileged ones, and
  image instructions with more than 5 separate address registers;
- code that can run past its end.

Three habits of ACO are not errors. An instruction LLVM refuses is tried again without them, and counted:
- unused: an operand that a VOP3 instruction ignores holds the inline constant 0 (128) where LLVM wants 0;
- vcc: VCC is s106-s107 of the register file, and ACO uses it in groups such as s[104:107];
- the check stops at the program's code size, because constant data follows.
"""
import argparse
import re
import shutil
import struct
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

MARK = 0xBF800000            # s_nop N separates shaders in LLVM's output; ACO never writes one above 15
FORBIDDEN = [(re.compile(p), why) for p, why in [
    (r"^scratch_", "FLAT_SCRATCH faults on this console"), (r"flat_scratch|FLAT_SCR", "FLAT_SCRATCH faults on this console"),
    (r"^v_dot|^v_pk_dot", "no accelerated dot product"), (r"^s_inst_prefetch", "can hang GFX10.1"),
    (r"^image_bvh", "ray tracing is not used"), (r"^s_ttrace|^s_sethalt|^s_trap|^s_rfe|^s_setkill", "privileged or debug instruction")]]
END = re.compile(r"^(s_endpgm|s_code_end|s_setpc_b64|s_branch|s_swappc_b64)")


def code_of(path):
    """-> (code, wave size)"""
    d = path.read_bytes()
    magic, major, minor, size = struct.unpack_from("<IHHI", d)
    if magic != 0x48534741 or major != 1 or size != len(d):
        raise SystemExit(f"{path}: no .agcsh 1.x file")
    count, = struct.unpack_from("<I", d, 56)
    sec = {t: (o, n) for t, o, n, _ in struct.iter_unpack("<IIII", d[64:64 + 16 * count])}
    code_size, = struct.unpack_from("<I", d, sec[2][0])
    return d[sec[1][0]:sec[1][0] + code_size], d[30]


def llvm(cpu, text):
    exe = shutil.which("llvm-mc")
    if not exe:
        raise SystemExit("llvm-mc is missing (package llvm)")
    p = subprocess.run([exe, "-triple=amdgcn", f"-mcpu={cpu[:7]}", f"-mattr=+wavefrontsize{cpu[8:]}", "-disassemble"], input=text, capture_output=True, text=True)
    return p.stdout, p.stderr


def split(code):
    """-> [one bytes object per instruction], or None if the last one is cut off"""
    w = struct.unpack_from(f"<{len(code) // 4}I", code)
    at, out = 0, []
    while at < len(w):
        a = w[at]
        enc, n = a >> 26, 1
        b = w[at + 1] if at + 1 < len(w) else 0
        if a >> 31 == 0:                                                # VOP2, VOPC, VOP1: one more dword for a literal, SDWA, DPP
            n += (a & 511) in (255, 249, 250, 233, 234) or a >> 25 in (0x20, 0x21, 0x2C, 0x2D, 0x37, 0x38)     # v_madmk ... v_fmaak
        elif a >> 30 == 2:
            if a >> 23 == 0x17F:
                pass                                                    # SOPP
            elif a >> 23 == 0x17D:
                n += (a & 255) == 255                                   # SOP1
            elif a >> 28 == 0xB and a >> 23 != 0x17E:
                n += (a >> 23 & 31) == 21                               # SOPK: s_setreg_imm32_b32
            else:
                n += (a & 255) == 255 or (a >> 8 & 255) == 255          # SOP2, SOPC
        elif enc in (0x33, 0x35):                                       # VOP3P, VOP3
            n = 2 + (255 in (b & 511, b >> 9 & 511, b >> 18 & 511))
        elif enc == 0x3C:                                               # MIMG: non-sequential address
            n = 2 + (a >> 1 & 3)
        elif enc != 0x32:                                               # not VINTRP
            n = 2
        out.append(code[4 * at:4 * (at + n)])
        at += n
    return out if at == len(w) and len(code) % 4 == 0 else None


def allow(ins):
    """The same instruction without the habits LLVM does not know -> (bytes, habit) or None."""
    if len(ins) < 8:
        return None
    a, b = struct.unpack_from("<II", ins)
    enc, x, y = a >> 26, a, b
    if enc in (0x35, 0x33):                                             # VOP3, VOP3P
        for shift in (18, 9) if enc == 0x35 and a >> 16 & 1023 >= 0x180 and a >> 16 & 1023 < 0x200 else (18,):
            if y >> shift & 511 == 128:
                y &= ~(511 << shift)
    elif enc == 0x3D:                                                   # SMEM: data at bit 6, base at bit 0
        data = a >> 6 & 127
        if data < 106 < data + (1 << (a >> 18 & 7)):
            x = x & ~(127 << 6) | 64 << 6
        if a & 63 == 52 and a >> 18 & 15 >= 8:                          # a buffer descriptor in s[104:107]
            x = x & ~63 | 48
    elif enc in (0x38, 0x3A, 0x3C):                                     # MUBUF, MTBUF, MIMG
        if b >> 16 & 31 == 26 or enc == 0x3C and b >> 16 & 31 == 25:
            y = y & ~(31 << 16) | 20 << 16
        if enc == 0x3C and b >> 21 & 31 == 26:
            y = y & ~(31 << 21) | 20 << 21
    return (struct.pack("<II", x, y) + ins[8:], "unused" if enc in (0x35, 0x33) else "vcc") if (x, y) != (a, b) else None


def ask(cpu, instructions):
    """-> (LLVM's output, {index of a refused instruction: message})"""
    out, err = llvm(cpu, "\n".join(" ".join(f"0x{b:02x}" for b in ins) for ins in instructions) + "\n")
    return out, {int(m[1]) - 1: m[2] for m in re.finditer(r"^<stdin>:(\d+):\d+: (?:warning|error): (.*)", err, re.M)}


def disassemble(cpu, chunk, habits):
    """-> ({name: [instructions]}, [(name, problem)])"""
    code, where = [], []
    for i, (name, instructions) in enumerate(chunk):
        code += [struct.pack("<I", MARK | 0x1000 + i), *instructions]
        where += [(name, k - 1) for k in range(len(instructions) + 1)]
    # LLVM reads the lines as one stream: after a refused instruction it may swallow the next one and its warning. So repeat
    # until nothing changes. A pass without refusals was in step all the way.
    changed = True
    while changed:
        out, refused = ask(cpu, code)
        changed = False
        for i in refused:
            new = allow(code[i])
            if new:
                code[i] = new[0]
                habits[new[1]] += 1
                changed = True
    wrong = [(where[i][0], f"{why}, instruction {where[i][1]}: {code[i].hex()}") for i, why in refused.items()]
    text = {}
    for line in out.splitlines():
        ins = line.split(";")[0].split("//")[0].strip()
        if not ins or ins[0] == ".":
            continue
        m = re.fullmatch(r"s_nop (0x[0-9a-f]+|\d+)", ins)
        if m and int(m[1], 0) >= 0x1000:
            name = chunk[int(m[1], 0) - 0x1000][0]
            text[name] = []
        else:
            text[name].append(ins)
    return text, wrong


def check(job):
    """([path], keep text, wave size) -> ([(name, problem)], Counter of mnemonics, Counter of habits, {name: [instructions]})"""
    paths, keep, wave = job
    bad, seen, habits, chunk, counts = [], Counter(), Counter(), [], {}
    for p in paths:
        instructions = split(code_of(p)[0])
        if instructions is None:                                        # not for LLVM: it would read on into the next shader
            bad.append((str(p), "the code ends inside an instruction"))
            continue
        chunk.append((str(p), instructions))
        counts[str(p)] = len(instructions)
    text, wrong = disassemble(f"gfx1013/{wave}", chunk, habits)
    other, _ = disassemble(f"gfx1030/{wave}", chunk, Counter())
    bad += wrong
    refused = {n for n, _ in wrong}
    for name, _ in chunk:
        body = text[name]
        if name not in refused and len(body) != counts[name]:
            bad.append((name, f"LLVM reads {len(body)} instructions, this script {counts[name]}"))
        if other[name] != body:
            bad += [(name, f"{a}: is {b} on GFX10.3, which the compiler meant") for a, b in zip(body, other[name]) if a != b][:1] or [(name, "gfx1030 reads other code")]
        for ins in body:
            seen[ins.split()[0]] += 1
            bad += [(name, f"{ins}: {why}") for pat, why in FORBIDDEN if pat.search(ins)]
            if ins.startswith("image_"):
                m = re.match(r"image_\S+ [^,]+, \[([^\]]*(?:\[[^\]]*\][^\]]*)*)\]", ins)
                if m and len(re.findall(r"v\d+|v\[", m[1])) > 5:
                    bad.append((name, f"{ins}: more than 5 separate address registers"))
        body = [i for i in body if not i.startswith("s_code_end")]
        if not body or not END.match(body[-1]):
            bad.append((name, f"the code can run past its end: {body[-1] if body else 'no instructions'}"))
    return bad, seen, habits, text if keep else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--print", action="store_true", dest="show")
    ap.add_argument("--opcodes", action="store_true", help="count the instructions")
    ap.add_argument("paths", nargs="+", type=Path)
    a = ap.parse_args()
    files = [f for p in a.paths for f in (sorted(p.rglob("*.agcsh")) if p.is_dir() else [p])]
    by_wave = {w: [f for f in files if code_of(f)[1] == w] for w in (32, 64)}
    chunks = [(g[i:i + 64], a.show, w) for w, g in by_wave.items() for i in range(0, len(g), 64)]
    bad, seen, habits = [], Counter(), Counter()
    with ProcessPoolExecutor(a.j) as pool:
        for b, s, h, text in pool.map(check, chunks):
            bad += b
            seen += s
            habits += h
            if a.show:
                for name, ins in text.items():
                    print(f"== {name}", *ins, sep="\n    ")
    if a.opcodes:
        for op, n in sorted(seen.items()):
            print(n, op)
    names = dict.fromkeys(n for n, _ in bad)
    for name, why in bad[:40]:
        print(f"FAIL {name}: {why}")
    print(f"{len(files)} files, {sum(seen.values())} instructions, {len(seen)} kinds, {len(names)} files refused; "
          f"rewritten for LLVM: {habits['unused']} unused, {habits['vcc']} vcc")
    return 1 if bad or not files else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Write the first list for prep_shaders.py: every shader of a folder, in the variants a game is likely to ask for.

Usage:
  python3 tools/replay/list_shaders.py SPIRV_SOURCE OUT.txt [--rates MASK,MASK...] [--format N]
  SPIRV_SOURCE: a directory of <key>.spv / <key>.res.json files or a NUP v1 archive, as for prep_shaders.py

A line is "key stage color_format instance_rate alpha_func has_task". The key is the files' name. What the shaders themselves say decides:
  pixel shaders      one line with every output they write, one with the first alone, one without colour targets (shadow and depth passes)
  vertex shaders     one line with all attributes per vertex, and for each mask of --rates one with those of its attributes per instance that they read
  mesh shaders       two lines, with and without a task shader before them: a payload in the module does not prove that one runs
  compute, task      one line
It is a start, not the whole answer: target formats and alpha tests are the game's state, which no shader names. A port writes down what it asked for in vain
(docs/using.md); compile that list, too, and merge the packs.
"""
from __future__ import annotations

import argparse
import collections
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep_shaders as prep

STAGES = {"vs": "vs", "fs": "fs", "ps": "fs", "gs": "gs", "tcs": "tcs", "tes": "tes", "cs": "cs", "task": "task", "mesh": "mesh"}
OP_FUNCTION, OP_VARIABLE, OP_DECORATE = 54, 59, 71
LOCATION, INPUT, OUTPUT = 30, 1, 3


def locations(spv: bytes, storage: int) -> list[int]:
    """Locations of the module's variables of one storage class."""
    if len(spv) < 20 or len(spv) % 4 or struct.unpack_from("<I", spv)[0] != 0x07230203:
        raise ValueError("not SPIR-V")
    w = struct.unpack(f"<{len(spv) // 4}I", spv)
    at, loc, found = 5, {}, []
    while at < len(w):
        n, op = w[at] >> 16, w[at] & 0xFFFF
        if not n or at + n > len(w):
            raise ValueError("damaged SPIR-V")
        if op == OP_DECORATE and w[at + 2] == LOCATION:
            loc[w[at + 1]] = w[at + 3]
        elif op == OP_VARIABLE and w[at + 3] == storage:
            found.append(w[at + 2])
        elif op == OP_FUNCTION:
            break
        at += n
    return sorted({loc[i] for i in found if i in loc})


def variants(stage: str, spv: bytes, rates: list[int], fmt: int) -> list[tuple[int, int, int]]:
    """(color_format, instance_rate, has_task) of each line for one shader."""
    if stage == "fs":
        out = [i for i in locations(spv, OUTPUT) if i < 8]
        return [(f, 0, 0) for f in dict.fromkeys((sum(fmt << 4 * i for i in out), fmt if 0 in out else 0, 0))]
    if stage == "vs":
        reads = sum(1 << i for i in locations(spv, INPUT) if i < 32)
        return [(0, r, 0) for r in dict.fromkeys([0, *(m & reads for m in rates)])]
    return [(0, 0, 0), (0, 0, 1)] if stage == "mesh" else [(0, 0, 0)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spirv_source", type=Path)
    ap.add_argument("out_list", type=Path)
    ap.add_argument("--rates", default="", help="masks of per-instance attributes the game uses, e.g. 0x3f,0xcf (bit 0: attribute 0)")
    ap.add_argument("--format", type=lambda s: int(s, 0), default=4, help="export format of a colour target (default 4, four half floats, which most targets take)")
    args = ap.parse_args()
    rates = [int(x, 0) for x in args.rates.split(",") if x]

    nup = None
    if args.spirv_source.is_dir():
        names, read = sorted(p.name for p in args.spirv_source.glob("*.res.json")), lambda n: (args.spirv_source / n).read_bytes()
    elif args.spirv_source.is_file():
        nup = prep.NupArchive(args.spirv_source)
        names, read = sorted(n for n in nup.files if n.endswith(".res.json")), nup.read
    else:
        ap.error(f"{args.spirv_source}: no such file or folder")
    lines, count, bad = [], collections.Counter(), 0
    for name in names:
        key = name.removesuffix(".res.json")
        try:
            stage = STAGES[json.loads(read(name))["stage"]]
            spv = read(key + ".spv")
            if spv is None:
                raise ValueError("no .spv")
            for f, r, t in variants(stage, spv, rates, args.format):
                lines.append(f"{key} {stage} 0x{f:x} 0x{r:x} 0 {t}")
                count[stage] += 1
        except (KeyError, ValueError, OSError) as e:
            print(f"list_shaders: left out {key}: {e}", file=sys.stderr)
            bad += 1
    if nup:
        nup.close()
    if not lines:
        print(f"list_shaders: no shaders in {args.spirv_source}", file=sys.stderr)
        return 1
    args.out_list.write_text("\n".join(lines) + "\n")
    print(f"list_shaders: {len(lines)} variants of {len(names) - bad} shaders -> {args.out_list}:", ", ".join(f"{n} {s}" for s, n in sorted(count.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())

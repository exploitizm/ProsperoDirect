#!/usr/bin/env python3
"""Compile the shaders of the indirect, mesh and task probes (probes/mesh.c) into build/mesh/mesh.bin.

  python3 tests/mesh/gen.py [--reference]     --reference: also draw the scene on Lavapipe (tools/ref/build_mesh.sh)
"""
import argparse
import os
import struct
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "build/mesh"
KEEP = {"meshwaste"}                                                                  # exports vertices no triangle uses: can hang the GPU
# name, source, defines, stage, extra lines of the job
SHADERS = [
    ("vert", "scene.vert", [], "vs", ""), ("vert_instance", "scene.vert", ["INSTANCE"], "vs", ""), ("vert_draw", "scene.vert", ["DRAW"], "vs", ""),
    ("vert_bad", "scene.vert", ["INSTANCE", "BAD"], "vs", ""),
    ("frag", "scene.frag", [], "fs", "color_format 4\n"),
    ("mesh", "scene.mesh", [], "mesh", ""), ("mesh64", "scene.mesh", [], "mesh", "wave 64\n"),
    ("meshwide", "scene.mesh", ["WIDE"], "mesh", ""), ("meshfat", "scene.mesh", ["FAT"], "mesh", ""), ("meshboth", "scene.mesh", ["WIDE", "FAT"], "mesh", ""),
    ("meshloose", "scene.mesh", ["LOOSE=32", "FAT"], "mesh", ""), ("meshlean", "scene.mesh", ["LOOSE=32"], "mesh", ""), ("mesh31", "scene.mesh", ["LOOSE=31", "FAT"], "mesh", ""),
    ("meshone", "scene.mesh", ["LOOSE=32", "ROOM=32", "FAT"], "mesh", ""), ("meshidle", "scene.mesh", ["WIDE", "IDLE", "FAT"], "mesh", ""),
    ("oddgaps", "odd.mesh", ["SIZE=32", "MAXV=32", "MAXP=32"], "mesh", ""), ("oddcull", "odd.mesh", ["SIZE=32", "MAXV=32", "MAXP=64", "CULL"], "mesh", ""),
    ("oddshift", "odd.mesh", ["SIZE=32", "MAXV=30", "MAXP=20", "CULL", "SHIFT"], "mesh", ""), ("oddmany", "odd.mesh", ["SIZE=64", "MAXV=100", "MAXP=126", "CULL"], "mesh", ""),
    ("oddfull", "odd.mesh", ["SIZE=128", "MAXV=256", "MAXP=256"], "mesh", ""),
    ("meshbig", "scene.mesh", ["BIG=4", "MAXV=128", "MAXP=128"], "mesh", ""), ("meshhuge", "scene.mesh", ["BIG=5", "MAXV=256", "MAXP=192"], "mesh", ""),
    ("meshown", "scene.mesh", ["OWN=2", "SIZE=256"], "mesh", "compact 1\n"),
    ("meshwaste", "scene.mesh", ["LOOSE=32", "FAT"], "mesh", ""),                  # as meshloose, but compiled with KEEP
    ("meshtask", "scene.mesh", ["TASK"], "mesh", "task 1\n"), ("meshtask64", "scene.mesh", ["TASK"], "mesh", "task 1\nwave 64\n"),
    ("task", "scene.task", [], "task", "wave 32\n"), ("task64", "scene.task", [], "task", "wave 64\n"),
    ("args", "args.comp", [], "cs", ""), ("fill", "fill.comp", [], "cs", ""), ("fill_count", "fill.comp", ["COUNT"], "cs", ""),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", action="store_true")
    a = ap.parse_args()
    work = OUT / "work"
    work.mkdir(parents=True, exist_ok=True)
    for old in work.glob("*.agcsh"):
        old.unlink()
    jobs = {False: "", True: ""}
    limits = work / "limits.conf"                                                     # glslang's own, but for mesh groups of 256 threads
    limits.write_text(subprocess.run(["glslangValidator", "-c"], check=True, capture_output=True, text=True).stdout.replace("MaxMeshWorkGroupSizeX_EXT 128", "MaxMeshWorkGroupSizeX_EXT 256"))
    for name, source, defines, stage, extra in SHADERS:
        subprocess.run(["glslangValidator", "-V", "--quiet", "--target-env", "vulkan1.3", *[f"-D{d}" for d in defines], "-o", work / f"{name}.spv", limits, HERE / source], check=True)
        jobs[name in KEEP] += f"in {work}/{name}.spv\nout {work}/{name}.agcsh\nstage {stage}\n{extra}end\n"
    for keep, text in jobs.items():
        subprocess.run([ROOT / "build/shaderc/pdirect-cc", *["--keep-unused"] * keep, "-"], input=text, text=True, check=True, stdout=subprocess.DEVNULL, env={**os.environ, "ACO_DEBUG": "validateir,validatera"})
    head, body, start = b"", b"", 16 + 32 * 32
    for name, *_ in SHADERS:
        code = (work / f"{name}.agcsh").read_bytes()
        head += struct.pack("<24sII", name.encode(), start + len(body), len(code))
        body += code + bytes(-len(code) % 64)
    data = struct.pack("<4I", 0x4D434750, start + len(body), len(SHADERS), 0) + head.ljust(32 * 32, b"\0") + body
    (OUT / "mesh.bin").write_bytes(data)
    print(f"mesh.bin: {len(SHADERS)} shaders, {len(data)} bytes")
    if a.reference:
        subprocess.run([ROOT / "tools/ref/build_mesh.sh"], check=True)
        subprocess.run([OUT / "vk_mesh", work], check=True)


if __name__ == "__main__":
    main()

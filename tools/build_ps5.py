#!/usr/bin/env python3
"""Build for the console: the probe title, or the library for linking into a game.

  python3 tools/build_ps5.py [--steps "hello submit"]     build/ps5/<TITLE_ID>/ with eboot.bin and sce_sys, ready to copy to /data/homebrew
  python3 tools/build_ps5.py --library [--profile FILE]   build/ps5/lib/libpdirect.a: pdirect and pdirect_nvn2. Only pdirect_* is visible in it

--profile takes a .profdata (tools/profile.sh) and optimises for it. --acb keeps the code for the compute queue, which needs one import more.
Needs clang, ld.lld, llvm-readelf, llvm-mc, llvm-objcopy, llvm-ar, llvm-nm and Python; no SDK, and no file from a console or a game.
docs/using.md says how to link the library.
"""
import os
import argparse
import json
import re
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/ps5"
TITLE_ID, NAME = "PPSA99190", "pdirect probes"
# The library: what a game links. ps5/mem.c comes along as its own fast memcpy and its like, as local symbols.
LIBRARY = ["src/platform/ps5.c", "src/core/device.c", "src/core/memory.c", "src/mem/mem.c", "src/mem/sparse.c", "src/core/shader.c", "src/core/cmd.c", "src/core/preamble.c", "src/core/surface.c",
           "src/agcsh/agcsh.c", "src/pm4/decode.c",
           "src/nvn2/translate.c", "src/nvn2/memory.c", "src/nvn2/layout.c", "src/nvn2/astc.c", "src/nvn2/image.c", "src/nvn2/draw.c", "src/nvn2/copy.c", "src/nvn2/recode.c", "src/nvn2/exec.c", "ps5/mem.c"]
TITLE = ["ps5/rt.c", "src/platform/texel.c", "examples/demo.c", "examples/nvn2_scene.c", "tools/replay/player.c",
         "probes/probes.c", "probes/copies.c", "probes/replay.c", "probes/surfaces.c", "probes/compute.c", "probes/shaders.c", "probes/mesh.c", "probes/acb.c", "probes/memory.c", "probes/title.c"]
SHADERS = ["tri.vs", "gear.vs", "full.vs", "color.ps", "fetch.ps", "fetch3d.ps", "fetchms.ps", "sample.ps", "scale.ps", "color32.ps", "none.ps", "nvn2_quad.vs", "nvn2_tex.ps",
           "hazard_vmem0.cs", "hazard_vmem1.cs", "hazard_exec0.cs", "hazard_exec1.cs", "hazard_smem0.cs", "hazard_smem1.cs", "vfetch.cs", "vfetch1.cs", "vfetch2.cs",
           "copy_t2b.cs", "copy_b2t.cs", "copy_t2t.cs"]
CFLAGS = ["-target", "x86_64-sie-ps5", "-fno-visibility-from-dllstorageclass", "-std=c11", "-O2", "-g", "-gno-record-command-line", "-march=znver2", "-fPIC", "-ffreestanding", "-fno-stack-protector",
          "-fasynchronous-unwind-tables", "-ffunction-sections", "-nostdlibinc", f"-ffile-prefix-map={ROOT}=.",
          "-Wall", "-Wextra", "-Wshadow", "-Werror"]


def run(*args):
    if subprocess.run([str(a) for a in args], cwd=ROOT).returncode:
        raise SystemExit(f"failed: {args[0]} ... {args[-1]}")


def imports():
    mods = {}
    for line in (ROOT / "ps5/imports.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            mod, names = line.split(":")
            mods.setdefault(mod, []).extend(names.split())
    return mods


def stubs(folder):
    """One small shared object a module: it only tells the linker which module a name comes from."""
    paths = []
    for mod, names in imports().items():
        c, o, so = folder / f"{mod}.c", folder / f"{mod}.o", folder / f"{mod.split('.')[0]}.so"
        c.write_text("".join(f"void {n}(void) {{}}\n" for n in names))
        run("clang", "-target", "x86_64-sie-ps5", "-fno-visibility-from-dllstorageclass", "-fvisibility=default", "-fPIC", "-ffreestanding", "-w", "-c", c, "-o", o)
        run("ld.lld", "-shared", "-soname", mod, o, "-o", so)
        paths.append(so)
    return paths


def png(path, size=512):
    """An own icon: three rings on the demo's background."""
    rows = []
    for y in range(size):
        row = bytearray([0])
        for x in range(size):
            c = (0x20, 0x30, 0x40)
            for cx, cy, r, rgb in ((200, 300, 150, (230, 38, 26)), (370, 330, 80, (26, 204, 64)), (290, 130, 85, (51, 89, 255))):
                if (r * 0.45) ** 2 < (x - cx) ** 2 + (y - cy) ** 2 < r * r:
                    c = rgb
            row += bytes(c)
        rows.append(bytes(row))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b""))


def param():
    return {
        "ageLevel": {"default": 0}, "applicationCategoryType": 0, "applicationDrmType": "free",
        "attribute": 0, "attribute2": 0, "attribute3": 0, "conceptId": TITLE_ID[4:], "contentBadgeType": 1,
        "contentId": f"UP9000-{TITLE_ID}_00-PDIRECTPROBES000000", "contentVersion": "01.000.000", "downloadDataSize": 0,
        "gameIntent": {"permittedIntents": [{"intentType": "launchActivity"}]},
        "localizedParameters": {"defaultLanguage": "en-US", "en-US": {"titleName": NAME}},
        "masterVersion": "01.00", "requiredSystemSoftwareVersion": "0x0000000000000000", "sdkVersion": "0x0000000000000000",
        "titleId": TITLE_ID, "versionFileUri": "",
    }


def check(module, pie):
    """The loader refuses a whole title for one import it cannot resolve, so the list must be exactly the reviewed one."""
    text = subprocess.run(["llvm-readelf", "--dyn-syms", "-W", pie], capture_output=True, text=True, check=True).stdout
    used = {f[7].split("@")[0] for f in map(str.split, text.splitlines()) if len(f) > 7 and f[6] == "UND"}
    listed = {n for names in imports().values() for n in names}
    if used != listed:
        raise SystemExit(f"imports differ from ps5/imports.txt: only used {sorted(used - listed)}, only listed {sorted(listed - used)}")
    blob = module.read_bytes()
    entry, count = struct.unpack_from("<Q", blob, 0x18)[0], struct.unpack_from("<H", blob, 0x38)[0]
    loads = [h for h in (struct.unpack_from("<IIQQQQQQ", blob, 64 + 56 * i) for i in range(count)) if h[0] == 1]
    if not entry or any(h[5] and (h[2] < 0x4000 or (h[2] - h[3]) % 0x4000 and h[3] % 0x4000 == 0) for h in loads):
        raise SystemExit(f"unexpected module layout: entry {entry:#x}, segments {[(hex(h[3]), hex(h[2])) for h in loads]}")
    source = pie.read_bytes()
    for h in loads[:3]:                              # code, read-only and relocated data must be the linker's bytes
        text = subprocess.run(["llvm-readelf", "-lW", pie], capture_output=True, text=True, check=True).stdout
        at = {int(f[2], 16): int(f[1], 16) for f in map(str.split, text.splitlines()) if f[:1] == ["LOAD"]}
        if h[3] not in at or blob[h[2]:h[2] + 0x800] != source[at[h[3]]:at[h[3]] + 0x800]:
            raise SystemExit(f"segment at {h[3]:#x} does not hold the linker's bytes")
    if any(n in blob for n in (b"PS5_Vulkan", b"libc.prx")):
        raise SystemExit("foreign strings in the module")
    return len(used)


def shader_headers(folder):
    for s in SHADERS:
        run("python3", "tools/agcsh_pack.py", f"shaders/{s}.s", folder / f"{s}.h")


def library(profile, acb):
    """One relocatable object with only pdirect_* visible, in an archive: whatever else it defines cannot clash with the game's names."""
    work = OUT / "lib"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    shader_headers(work)
    tuned = ["-O3", "-flto", f"-fprofile-instr-use={profile.resolve()}", "-Wno-profile-instr-unprofiled", "-Wno-profile-instr-out-of-date"] if profile else []
    objects = []
    for s in LIBRARY:
        o = work / (s.replace("/", "_") + ".o")
        extra = ["-fno-builtin"] if s == "ps5/mem.c" else tuned
        run("clang", *extra, *CFLAGS, *([] if acb else ["-DPDIRECT_NO_COMPUTE_QUEUE"]), *os.environ.get("PDIRECT_CFLAGS", "").split(),
            "-isystem", "ps5/include", "-Iinclude", "-Isrc/pm4", f"-I{work}", "-c", s, "-o", o)
        objects.append(o)
    whole, one, archive = work / "all.o", work / "pdirect_one.o", work / "libpdirect.a"
    run("ld.lld", "-r", *objects, "-o", whole)
    run("llvm-objcopy", "--redefine-sym", "plat_parallel=pdirect_parallel", whole)   # the worker threads, for PdirectNvn2Host.parallel
    run("llvm-objcopy", "--wildcard", "--keep-global-symbol=pdirect_*", whole, one)
    run("llvm-ar", "rcsD", archive, one)
    names = lambda *how: sorted(x.split()[-1] for x in subprocess.run(["llvm-nm", *how, one], capture_output=True, text=True, check=True).stdout.splitlines())
    given, wanted = names("--defined-only", "--extern-only"), names("--undefined-only")
    listed = {n for x in imports().values() for n in x}
    (work / "needs.txt").write_text("".join(f"{n}{'' if n in listed else '   # C library'}\n" for n in wanted))
    if not given or any(not n.startswith("pdirect_") for n in given):
        raise SystemExit(f"unexpected visible names: {[n for n in given if not n.startswith('pdirect_')]}")
    print(f"{archive.relative_to(ROOT)}: {archive.stat().st_size} bytes, {len(given)} names for the game, {len(wanted)} wanted from it (needs.txt)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="hello")
    ap.add_argument("--library", action="store_true")
    ap.add_argument("--profile", type=Path)
    ap.add_argument("--acb", action="store_true")
    a = ap.parse_args()
    if a.library:
        return library(a.profile, a.acb)
    if a.profile or a.acb:
        raise SystemExit("--profile and --acb go with --library")
    if not re.fullmatch(r"[a-z0-9: ]+", a.steps):
        raise SystemExit("steps: names and numbers only")
    work = OUT / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    link = work / "ps5link"
    run("clang", "-std=c11", "-O2", "-w", "-D_DEFAULT_SOURCE", *sorted((ROOT / "third_party/ps5link").glob("*.c")), "-o", link)
    shader_headers(work)
    objects = []
    for s in LIBRARY + TITLE:
        o = work / (s.replace("/", "_") + ".o")
        extra = ["-fno-builtin"] if s in ("ps5/rt.c", "ps5/mem.c") else []       # or memset would be compiled into a call to memset
        run("clang", *CFLAGS, "-fvisibility=hidden", *extra, *os.environ.get("PDIRECT_CFLAGS", "").split(), "-isystem", "ps5/include", "-Iinclude", "-Isrc/pm4", f"-I{work}", "-c", s, "-o", o)
        objects.append(o)
    so = stubs(work)
    pie = work / "llvm-pie.elf"
    run("ld.lld", "-pie", "--gc-sections", "--eh-frame-hdr", "--no-undefined", "-z", "now", "-z", "max-page-size=0x4000", "--hash-style=gnu", "-e", "_start",
        "-T", "ps5/title.ld", "-o", pie, *objects, *so)
    module = work / "eboot.elf"
    run(link, "link", "--in", pie, "--out", module, "--stub-dir", work, *[x for s in so for x in ("--stub", s)],
        "--module-sdk", "0x02000009", "--companion-sdk", "0x08050001", "--file-name", "eboot.elf")
    count = check(module, pie)
    title = OUT / TITLE_ID
    shutil.rmtree(title, ignore_errors=True)
    (title / "sce_sys").mkdir(parents=True)
    run(link, "self", module, title / "eboot.bin")
    (title / "sce_sys/param.json").write_text(json.dumps(param(), indent=2) + "\n")
    png(title / "sce_sys/icon0.png")
    (title / "steps.txt").write_text(a.steps + "\n")
    (title / "sce_module").mkdir()
    prx = title / "sce_module/libc.prx"
    run("python3", "tools/make_libc.py", work / "libc.elf")
    run(link, "self", work / "libc.elf", prx)
    # ps5link writes the PS4's container magic, which the console takes for an eboot.bin. This is the PS5's own.
    prx.write_bytes(b"\x54\x14\xf5\xee" + prx.read_bytes()[4:])
    print(f"{title.relative_to(ROOT)}: eboot.bin {(title / 'eboot.bin').stat().st_size} bytes, {count} imports, steps \"{a.steps}\"")


if __name__ == "__main__":
    main()

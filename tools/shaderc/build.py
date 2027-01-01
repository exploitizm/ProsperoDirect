#!/usr/bin/env python3
"""Build pdirect-cc, the offline shader compiler.

  python3 tools/shaderc/build.py [--source MESA_REPOSITORY] [-j N]

Fetches the pinned Mesa commit into build/shaderc/mesa, applies tools/shaderc/patches, adds tools/shaderc/src as
src/amd/pdirect and builds build/shaderc/pdirect-cc. Mesa is MIT-licensed (third_party/NOTICES.md); nothing of it is copied into
this repository. The first build takes a few minutes.
"""
import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
URL = "https://gitlab.freedesktop.org/mesa/mesa.git"
TAG, COMMIT = "mesa-26.3.3", "fdf425f62482414d8de33b623f2519819b5cb6a0"
OPTIONS = ["--buildtype=release", "-Db_ndebug=true", "-Dvulkan-drivers=amd", "-Dgallium-drivers=", "-Dplatforms=", "-Dllvm=disabled",
           "-Dglx=disabled", "-Degl=disabled", "-Dgbm=disabled", "-Dgles1=disabled", "-Dgles2=disabled", "-Dopengl=false",
           "-Dshared-glapi=disabled", "-Dvalgrind=disabled", "-Dlibunwind=disabled", "-Dzstd=disabled", "-Dvideo-codecs="]


def run(*cmd, cwd=None):
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=URL)
    ap.add_argument("-j", default="16")
    a = ap.parse_args()
    out = ROOT / "build/shaderc"
    tree = out / "mesa"
    patches = sorted((HERE / "patches").glob("*.patch"))
    inputs = patches + sorted((HERE / "src").iterdir()) + [ROOT / "include/pdirect/agcsh.h", ROOT / "src/agcsh/agcsh.c", ROOT / "src/pm4/regs.h"]
    if not (tree / ".git").exists():
        tree.mkdir(parents=True, exist_ok=True)
        run("git", "init", "-q", cwd=tree)
        run("git", "fetch", "-q", "--depth", "1", a.source, f"refs/tags/{TAG}", cwd=tree)
        run("git", "checkout", "-q", "FETCH_HEAD", cwd=tree)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()
    if head != COMMIT:
        raise SystemExit(f"{tree} is at {head}, not at {COMMIT}")
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in patches)).hexdigest()
    now = subprocess.check_output(["git", "diff", "--", "src"], cwd=tree)
    if hashlib.sha256(now).hexdigest() != digest:                       # else the tree is as the patches leave it
        run("git", "checkout", "-q", "--", ".", cwd=tree)
        for p in patches:
            run("git", "apply", "--whitespace=nowarn", p, cwd=tree)
    pdirect = tree / "src/amd/pdirect"
    (pdirect / "pdirect").mkdir(parents=True, exist_ok=True)
    build = hashlib.sha256(b"".join(p.read_bytes() for p in inputs)).hexdigest()[:12]
    files = {pdirect / p.name: p.read_bytes() for p in inputs if p.suffix != ".patch"}
    files[pdirect / "pdirect/agcsh.h"] = files.pop(pdirect / "agcsh.h")
    files[pdirect / "pdirect_build.h"] = f'#define PDIRECT_BUILD "{TAG[5:]} {COMMIT[:12]}, pdirect {build}"\n'.encode()
    for path, data in files.items():                    # unchanged files keep their time, so ninja skips them
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
    work = tree / "build"
    if not (work / "build.ninja").exists():
        run("meson", "setup", work, *OPTIONS, cwd=tree)
    run("ninja", "-C", work, "-j", a.j, "src/amd/pdirect/pdirect-cc")
    shutil.copy2(work / "src/amd/pdirect/pdirect-cc", out / "pdirect-cc")
    print(f"{out / 'pdirect-cc'}: Mesa {TAG[5:]}, {len(patches)} patches, build {build}")


if __name__ == "__main__":
    main()

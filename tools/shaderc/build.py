#!/usr/bin/env python3
"""Build pdirect-cc, the offline shader compiler.

  python3 tools/shaderc/build.py [--source MESA_REPOSITORY] [-j N]
  python3 tools/shaderc/build.py --portable linux|windows --zig ZIG     a compiler to pass on, in build/shaderc/linux or windows

Fetches the pinned Mesa commit into build/shaderc/mesa, applies tools/shaderc/patches, adds tools/shaderc/src as
src/amd/pdirect and builds build/shaderc/pdirect-cc. Mesa is MIT-licensed (third_party/NOTICES.md); nothing of it is copied into
this repository. The first build takes a few minutes.

--portable cross-compiles with Zig (0.17 or newer): one file that needs no library beyond the system's own, on Linux with glibc 2.28 or
newer or on 64-bit Windows 10 or newer. Both give the same .agcsh files. A plain build with GCC gives other ones for a few shaders, most of
them task and mesh shaders: the same operations in another order, because C leaves open which argument of a call is worked out first.
For Windows, Meson downloads the DirectX headers that Mesa asks for (MIT; nothing of them is used).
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

# Left out of the portable builds: the compiler uses none of it. Without them it needs the C library alone.
PORTABLE = ["-Dzlib=disabled", "-Dexpat=disabled", "-Dxmlconfig=disabled", "-Dshader-cache=disabled", "-Ddisplay-info=disabled",
            "-Dspirv-tools=disabled"]
TARGETS = {"linux": ("x86_64-linux-gnu.2.28", "linux", ""), "windows": ("x86_64-windows-gnu", "windows", ".exe")}


def cross_file(path, target, zig):
    """Meson's description of the system to build for."""
    triple, system, _ = TARGETS[target]
    found = path.parent / f"{target}-packages"             # all that pkg-config finds: on Linux libdrm's headers, and nothing to link
    found.mkdir(exist_ok=True)
    if target == "linux":
        ask = lambda *q: subprocess.check_output(["pkg-config", *q, "libdrm"], text=True).strip()
        drm = Path(ask("--variable=includedir"))
        shutil.copytree(drm / "libdrm", found / "libdrm", dirs_exist_ok=True)
        for name in ("xf86drm.h", "xf86drmMode.h"):
            shutil.copy2(drm / name, found / "libdrm" / name)
        for name in ("libdrm", "libdrm_amdgpu"):
            (found / f"{name}.pc").write_text(f"Name: {name}\nDescription: headers\nVersion: {ask('--modversion')}\nCflags: -I{found / 'libdrm'}\n")
    cc = [str(zig), "cc", "-target", triple, "-mcpu=x86_64_v2"]
    flags = ["-fno-sanitize=undefined", "-g0"]
    strip = ["-s"] if target == "linux" else []            # Zig's own libraries bring debug information with this computer's paths
    text = f"""[binaries]
c = {cc}
cpp = {[str(zig), "c++", *cc[2:]]}
ar = {[str(zig), "ar"]}
ranlib = {[str(zig), "ranlib"]}
windres = {[str(zig), "rc"]}
pkg-config = 'pkg-config'

[properties]
pkg_config_libdir = {[str(found)]}

[built-in options]
c_args = {flags}
cpp_args = {flags}
c_link_args = {strip}
cpp_link_args = {strip}

[host_machine]
system = '{system}'
cpu_family = 'x86_64'
cpu = 'x86_64'
endian = 'little'
"""
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def run(*cmd, cwd=None):
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=URL)
    ap.add_argument("-j", type=int, default=16)
    ap.add_argument("--portable", choices=TARGETS, help="a build to pass on, for this system")
    ap.add_argument("--zig", type=Path, help="the Zig compiler, for --portable")
    a = ap.parse_args()
    if a.j < 1:
        ap.error("-j needs at least 1")                     # to ninja 0 means without limit
    if a.portable and not (a.zig and a.zig.is_file()):
        ap.error("--portable needs --zig")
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
    work, options, exe = tree / "build", list(OPTIONS), "pdirect-cc"
    if a.portable:
        work, exe = tree / f"build-{a.portable}", "pdirect-cc" + TARGETS[a.portable][2]
        cross = out / f"{a.portable}.ini"
        cross_file(cross, a.portable, a.zig.resolve())
        options += [*PORTABLE, f"--cross-file={cross}"]
        if a.portable == "windows":
            options[options.index("-Dplatforms=")] = "-Dplatforms=windows"
            options.append("-Dmin-windows-version=7")       # else Mesa waits with functions whose import library Zig lacks
    if not (work / "build.ninja").exists():
        run("meson", "setup", work, *options, cwd=tree)
    run("ninja", "-C", work, "-j", a.j, f"src/amd/pdirect/{exe}")
    to = out / a.portable if a.portable else out
    to.mkdir(exist_ok=True)
    shutil.copy2(work / "src/amd/pdirect" / exe, to / exe)
    print(f"{to / exe}: Mesa {TAG[5:]}, {len(patches)} patches, build {build}")


if __name__ == "__main__":
    main()

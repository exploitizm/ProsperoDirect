#!/usr/bin/env python3
"""Compiles the library's GLSL compute shaders (shaders/*.comp) with pdirect-cc to headers in shaders/compiled, which are kept with the
sources: building the library then needs neither Mesa nor glslang. Run after a change to a shader or the compiler.
Needs glslangValidator and build/shaderc/pdirect-cc (tools/shaderc/build.py). --check: only says whether the headers are current."""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINDS = {"astc": "bind 0 0 res 0\nbind 0 1 res 16\nbind 0 2 res 32\n", "bc7": "bind 0 0 res 0\nbind 0 1 res 32\n",
         "bc1": "bind 0 0 res 0\nbind 0 1 res 32\n"}
bad = 0
with tempfile.TemporaryDirectory() as tmp:
    for name, binds in BINDS.items():
        spv, out, to = Path(tmp) / f"{name}.spv", Path(tmp) / f"{name}.agcsh", ROOT / f"shaders/compiled/{name}.cs.h"
        subprocess.run(["glslangValidator", "-V", "--quiet", "--target-env", "vulkan1.3", "-o", spv, ROOT / f"shaders/{name}.comp"], check=True)
        subprocess.run([ROOT / "build/shaderc/pdirect-cc", "-"], input=f"in {spv}\nout {out}\nstage cs\n{binds}end\n", text=True, check=True, stdout=subprocess.DEVNULL)
        b = out.read_bytes()
        rows = "".join("    " + "".join(f"0x{v:02x}," for v in b[i:i + 24]) + "\n" for i in range(0, len(b), 24))
        text = (f"// Made by tools/build_glsl.py from shaders/{name}.comp.\n#pragma once\n#include <stdint.h>\n"
                f"static const _Alignas(256) uint8_t SH_{name.upper()}_CS[] = {{\n{rows}}};\n")
        if "--check" in sys.argv:
            bad += not to.exists() or to.read_text() != text
        else:
            to.parent.mkdir(exist_ok=True)
            to.write_text(text)
            print(f"{to.relative_to(ROOT)}: {len(b)} bytes")
sys.exit(bad and "shaders/compiled is out of date: run tools/build_glsl.py")

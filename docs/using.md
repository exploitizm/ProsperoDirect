# Using ProsperoDirect

## What you need

| For | Needed |
|---|---|
| The library and its tests on a PC | Linux, CMake 3.20, Ninja, GCC or Clang, Python 3, `llvm-mc` and `llvm-objcopy` |
| The PS5 library and the probe title | Clang, LLD and LLVM's tools (tested: 21.1), Python 3. No SDK |
| The shader compiler | git, network access once (it downloads Mesa 26.3.3, about 1 GB on disk), Meson, Ninja, flex, bison, Python's `mako`, `packaging` and `yaml`, and the development files RADV needs |
| Shader packs | the shader compiler, `llvm-mc`, and Python 3.14 for `compression.zstd` |
| Captures | the zstd library with its headers, for `pdirect_cook` |

## Link the library into a title

```bash
python3 tools/build_ps5.py --library
```

`build/ps5/lib/libpdirect.a` holds `pdirect` and `pdirect_nvn2` as one object. Only names that begin with `pdirect_` are visible, so nothing in it can clash with the title's own
code. `build/ps5/lib/needs.txt` lists what it needs from the title:

- **System calls**, all listed in [ps5/imports.txt](../ps5/imports.txt): libkernel, libSceAgc, libSceAgcDriver, libSceVideoOut, libSceSystemService. They must be linked imports;
  looking them up at run time finds nothing.
- **C library**: `malloc` and its family, `snprintf`, `fprintf`, `sqrtf` and a few more. It brings its own `memcpy`, `memset` and `memcmp`.

`--acb` keeps the call for compute queues, which needs `sceAgcDriverSubmitAcb`. `--profile FILE` tunes the build with a `.profdata` from `tools/profile.sh`. The profile of a game's run
belongs to that game: do not publish it.

For [mkw-pit-stop](https://github.com/exploitizm/mkw-pit-stop): `tools/ps5/build_game.py --pdirect <this folder> --library <this folder>/build/ps5/lib/libpdirect.a`.
Its shaders have to be translated with `tools/shaders/translate.py --mesh-own-sizes`, then packed as described below. The game is not part of either project.
Its [build guide](https://github.com/exploitizm/mkw-pit-stop/blob/feat/agc-backend/docs/ps5/pdirect.md) has every step.

One function of the library is in no header, for ports that have no thread pool of their own:

```c
void pdirect_parallel(void (*work)(void *arg, uint32_t i), void *arg, uint32_t count);   // calls work(arg, i) for each i below count on a few threads, returns when all are done
```

It does what `PdirectNvn2Host.parallel` asks for.

## Use the core

Read [examples/first.c](../examples/first.c), then [examples/demo.c](../examples/demo.c). In short:

1. `pdirect_open`, then `pdirect_display_open` for a screen.
2. Load shaders with `pdirect_shader_load` and pack pipelines with `pdirect_pipeline_pack`. Do it before drawing; packing is the slow part.
3. Every frame: `pdirect_display_acquire`, `pdirect_frame_begin` with a plan of chunks, record into the chunks (one thread each), `pdirect_submit`.
4. Give memory back with `pdirect_mem_retire` and a fence, and call `pdirect_mem_poll` once a frame. Unmapping what the GPU still reads can take the console down.

Every call returns `PDIRECT_OK` or a reason; `PdirectDevice.error` has the text. `PDIRECT_CHECK` decodes every submission before the GPU sees it: use it while you develop.

## Use the NVN2 adapter

[examples/nvn2_scene.c](../examples/nvn2_scene.c) is a whole user of `pdirect_nvn2` without a game. A port has to:

1. write its NVN2 calls in the layout of [nvn2_oplog.h](../include/pdirect/nvn2_oplog.h),
2. tell the adapter where guest memory lies (`pdirect_nvn2_map`) and when the CPU wrote to it (`pdirect_nvn2_guest_written`),
3. answer `PdirectNvn2Host.shader` with a compiled shader for a program, stage and variant,
4. call `pdirect_nvn2_submit` and `pdirect_nvn2_present`.

[architecture.md](architecture.md#what-the-adapter-expects-of-a-game-and-its-switches) explains every switch of `PdirectNvn2Config`. Start with all of them off.

## Shaders

```bash
python3 tools/shaderc/build.py -j 4
```

builds `build/shaderc/pdirect-cc`. It takes SPIR-V and a list of jobs; the top of [pdirect_cc.c](../tools/shaderc/src/pdirect_cc.c) describes them. For one vertex shader:

```
in scene.vert.spv
out scene.vs.agcsh
stage vs
bind 0 0 const 0
end
```

`tools/isa_check.py FOLDER` disassembles the results and refuses instructions this GPU does not have.

### A shader pack for a game

An adapter needs hundreds to thousands of compiled shaders, each in the variants the game uses. They go into one file:

1. **The SPIR-V.** A folder with `<key>.spv` and `<key>.res.json`, which says where the shader finds its resources, or a NUP archive of them. The key is 64 hexadecimal
   digits that the port can work out again when the game binds the program, such as a SHA-256 of the game's own program. It is not a hash of the `.spv` file.
2. **The list.** One line for each variant: the key, the stage, the colour format, the mask of per-instance attributes, the alpha function, and for mesh shaders 1 if a task
   shader comes before. This makes the first one from the shaders themselves:

   ```bash
   python3 tools/replay/list_shaders.py spirv/ list.txt --rates 0x3f,0xcf
   ```

   `--rates` names the sets of per-instance vertex attributes the game uses; without it, instanced draws are missing at first. The list is a start: target formats and alpha
   tests are the game's state, which no shader names. A port writes down each line it asked for in vain (mkw-pit-stop: `MKW_PDIRECT_MISSING`), in the same form, and
   `pdirect_replay --list-shaders` takes them from a capture.
3. **Compile and pack:**

   ```bash
   python3 tools/replay/prep_shaders.py list.txt spirv/ game.pdpack --jobs 4 --unwritten-w
   ```

4. **Add** variants that were found later, and **compress** for the console, which then keeps the whole pack in memory:

   ```bash
   python3 tools/pdpack.py merge game.pdpack more.pdpack all.pdpack
   python3 tools/pdpack.py compress all.pdpack game.pdpackz
   ```

With `--work DIR --resume`, `prep_shaders.py` keeps what it compiled: a run that was stopped goes on where it was, and a longer list compiles only what is new.

`python3 tools/pdpack.py info FILE` shows what is in a pack. The formats are described at the top of [tools/pdpack.py](../tools/pdpack.py).

### A compiler to pass on

A port whose players build their own pack needs `pdirect-cc` on their PCs, where there is no Mesa, compiler or LLVM:

```bash
python3 tools/shaderc/build.py --portable linux --zig /path/to/zig -j 4       # build/shaderc/linux/pdirect-cc
python3 tools/shaderc/build.py --portable windows --zig /path/to/zig -j 4     # build/shaderc/windows/pdirect-cc.exe
```

[Zig](https://ziglang.org/download/) 0.17 cross-compiles both on Linux. Each is one file that needs only the system's own libraries: glibc 2.28 or newer, or 64-bit
Windows 10 or newer. With it go `list_shaders.py`, `prep_shaders.py --compiler FILE --no-isa-check` and `pdpack.py`, which need Python 3.14 alone. Without LLVM the
players' PCs cannot run `isa_check.py`: run it on a pack of your own first, from the same compiler and the same version of the game. Pass on Mesa's licences with
the compiler ([NOTICES.md](../third_party/NOTICES.md)).

**A pack made from a game's shaders is part of that game.** Make it from your own copy, keep it to yourself, and never add it to an issue or a pull request.
`tools/check_firewall.py` refuses it.

## Captures

`pdirect_cook CAPTURE.zst OUT.cooked` prepares a capture, `pdirect_replay OUT.cooked` plays it on the PC and checks every command; the software GPU does not run compiled shaders, so
pictures come from the console step `replay`. Captures contain a game's data: the same rule holds.

## Tests

```bash
cmake -S . -B build/host -G Ninja && cmake --build build/host && ctest --test-dir build/host --output-on-failure -j4
```

A fresh checkout has 37 tests. Others appear at the next `cmake` run, once their files exist:

| Made with | Tests |
|---|---|
| `tools/shaderc/build.py` and `glslangValidator` | `unwritten` |
| then `sh tools/ref/build_compute.sh && python3 tests/compute/gen.py`; needs a Vulkan driver, Mesa's Lavapipe, for the reference answers | `dispatch`, `compute_tests`, `isa_check` |
| then `python3 tests/mesh/gen.py` | `mesh`, `mesh_nvn2`, `mesh_probes`, `mesh_isa_check`, and `mesh_run` with numpy |
| `tools/build_ps5.py`, with `cmake -DPDIRECT_SANITIZE=OFF` | `title*`: the console's own image on the PC |
| `-DPDIRECT_TRACE=FILE` | `mem_trace`: a recorded list of allocations |

## The probe title

`python3 tools/build_ps5.py --steps "..."` builds a title that runs named steps and writes `/data/pagc/` logs. The names are at the end of `probes/probes.c`; `hello submit triangle gears:600` is a
good start, and `texels sample targets blend depth barriers copies nvn2` checks the GPU against what the CPU computes. `tools/ps5_console.py HOST put` and `run "..."` upload
and start it on a console with an FTP server. Steps can hang a console if something is wrong: save your work in other titles first.
Some steps are there to provoke hangs (`mesh:5`, `mesh:6`, `mesh:10`). Do not run those for fun.

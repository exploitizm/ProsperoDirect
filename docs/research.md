# Research: sources, licences and what we took from each

Audited on 29/12/2026, and again for the first release on 02/01/2027. Facts about the hardware are in [hardware-findings.md](hardware-findings.md); this file says who
they come from, what may be reused, and why the shader compiler was chosen.

## 1. The licence firewall

This project is MIT. A source falls in one of three classes:

| Class | What it allows |
|---|---|
| **REUSE** | Code may be copied or linked, with source and commit recorded here and its notice kept in `third_party/` |
| **FACTS** | Read for ideas and hardware facts only. Everything is written again from the fact, never from the code |
| **CLOSED** | Not to be opened by anyone who writes code here |

Rules that go with it:

1. A PS5 ABI, register or NID layout enters the code only with two **independent** sources or an own probe
   ([status labels](hardware-findings.md)).
2. No Sony SDK header, library, binary, key, firmware dump or `psslc` output, and nothing from Nintendo's SDK: the NVN2 adapter
   is written from MIT sources and own observation. No game code, asset, shader or screenshot.
   Captures and shader corpora stay in `captures/` and `corpus/`, which git ignores.
3. `tools/check_firewall.py` enforces what a script can see: binary and shader files, copyleft notices, names of SDK
   headers, oversized files, private data. It runs in `ctest`; `--staged` is for a pre-commit hook. It cannot recognise a paraphrase, so
   it supports review and does not replace it.
4. AMD register names and values come from Mesa's `src/amd/registers` (MIT), never from a PS5 project's header.

## 2. Sources

Tags are the ones used in `hardware-findings.md`.

| Tag | Project | Commit | Licence | Class |
|---|---|---|---|---|
| G | mpereiraesaa/ps5-agc-gears | `1ae1f918` | GPL-3.0+ | FACTS |
| E | sainsaji/EVO-PLAYER-PS5 | `3d7804bf` | GPL-3.0 | FACTS |
| V | mihawk-99/PS5_Vulkan (HARDWARE_FINDINGS, M5_PHASE_C) | `7f492b4c` | GPL-3.0; gpu-broker LGPL-2.1+ | FACTS |
| M | mihawk-99/PS5_Mesa | `25771336` | see below | FACTS |
| O | OpenProspero/AGC | `7613a009` | GPL-3.0 | FACTS, part CLOSED |
| P | ps5gl | `5f22dcfe` | none | FACTS, part CLOSED |
| A | boykopovar/AnyPS5 | `7d93647d` | GPL-2.0 | FACTS |
| A | mattias800/prosper | `a3cf2c67` | none | FACTS, part CLOSED |
| S | project-oops/obSCEne | `de5efc40` | MIT / Apache-2.0 | FACTS until its provenance is checked |
| | Mesa upstream, tag `mesa-26.3.3` | `fdf425f6` | MIT (vendored parts have their own notices) | **REUSE** |
| | mihawk-99/PS5_VulkanTemplate | `91179df7` | MIT base; `ps5/` mixes GPL-3.0 and Apache-2.0 | REUSE only files marked MIT |
| | exploitizm/mkw-pit-stop: `ps5link/`, `runtime/shaders/texture`, `runtime/gfx` | `83664fc3`, `ffe09d34` | MIT, Copyright (c) 2026 Adrià | **REUSE** |
| | ly05010419/MacNativeGames, `games/totk/third_party/d2r_gfx/gfx/nvn`; its origin is jhaizhou-ops/d2r-mobile | `b75be8cf` | MIT; `nvn_tex.c` also zlib (from deko3d, fincs) | **REUSE** |
| | `nvn.h` by h1k421, in the same tree | `b75be8cf` | MIT. Made from the debug information of a released game, not from an SDK | numbers only, under our own names |
| | peiikai/LASRecomp, `runtime/nvn/astc.c` | `da35b83a` | MIT. Its LICENSE adds that it covers the project's own code only; the file names no other source | **REUSE** |
| | fab918's nxformat, the NUP archive format, in mkw-pit-stop | `ffe09d34` | MIT | FACTS: our reader is our own |
| | Longshot Oberon, git.magicbean.dev | `3d88bcfe` | GPL-3.0 | FACTS |
| | opengnm-psbc | `4a662ca3` | MIT file, provenance unclear | FACTS |
| | GPUOpen-Drivers/llpc | `40cb8d95` | MIT, archived | rejected, section 4 |
| | ps5-payload-sdk, PS5_PayloadSDK | `b83202b` (second) | GPL-3.0 | FACTS |
| | PS5_Lichii | | GPL-3.0 | FACTS |

Notes:

- **Mesh hang, looked up 30/12/2026.** meshoptimizer README (MIT, read 30/12/2026): for earlier AMD GPUs equal limits for vertices and triangles, such as 64 and 64, work best; a tuning hint, nothing on hangs or unused vertices. G and E: nothing on mesh shaders. V: mesh passes the conformance tests there, with one set of vertices for each primitive; nothing on this hang. A (AnyPS5 `0ca4c247`, `docs/dev/debt/libSceAgc.md`): AGC has a function that sets `GE_PC_ALLOC` and the late-allocation limit from a shader's greatest output; one source, by its own words unconfirmed, so only a reason for our probe `mesh:6`, which hung all the same. Its issue 6528 (read 30/12/2026) says nothing on a hang; it plans mesh draws as a compute pass and an indexed draw for GPUs without mesh shaders. Facts of use if we do the same: the compute pass needs a layout of its own, unused primitives are written degenerate, the layer goes out through the vertex shader, and in one reported case RADV on GFX10.3 lost mesh layers from 8 up. Its formula was not taken.
- **Unused mesh vertices, 30/12/2026.** Own addition to the Mesa patch, no outside source for the rule: with `gfx10_1_workarounds` the mesh lowering finds the vertices that a kept primitive uses, asks for only those (`GS_ALLOC_REQ`), moves them together and renumbers the triangles. If every primitive is culled, the group counts as empty. Cost by `tests/mesh/ngg_run.py`: about 35 to 95 more instructions a wave. The idea that unused vertices are the cause came from a review by another AI model, confirmed by steps `mesh:10`, `mesh:11`, `mesh:605`.
- **That review's other claims, checked 30/12/2026.** Confirmed in the sources: AMD PAL `src/core/hw/gfxip/gfx9/gfx9QueueContexts.cpp` (MIT, branch dev, read 30/12/2026) sets `MAX_DEALLOCS_IN_WAVE` to `parameterCacheLines / 4` before GFX11 ("recommended ... half the PC size", granularity 2) and `gfx9Device.cpp` gives FAMILY_NV 1024 lines; Mesa `ac_cmdbuf.c` writes 512. Refuted by our own runs: a second wave that ends early (`mesh:10` hangs with one wave). Already done by Mesa: both counts become 0 if one is (`lower_ms_set_vertex_and_primitive_count`). No source found for a rule on unused vertices. Not checked: its web quotes on RADV and on other mesh hangs.
- **A counts once.** AnyPS5 and prosper cite each other. E carries V's AGC header, so E is not independent of V there.
- **M** has explicit MIT SPDX headers on all its PS5 winsys files and `wsi_common_videoout.c`, but they include
  `<ps5platform/*.h>` from a GPL-3.0 SDK fork. We take no code from it: what we need is upstream Mesa plus our own layer.

### CLOSED list

| Item | Why |
|---|---|
| OpenProspero `include/openagc/pm4_context_regs_gfx10.h` and the raster, draw and NGG headers beside it | Values described as decoded from Sony's own command streams |
| ps5gl's shader containers | Lifted from elsewhere; the project also needs a dumped system module |
| ProsperoLight | Ships Sony-compiled shader blobs |
| EVO-PLAYER `projects/evoplayer/media/include/sce/sce_agc.h` | Named and shaped like an SDK header |
| prosper's comments quoting disassembly, and `tests/data/messenger_scene_{ps,vs}.bin` | Likely retail shaders |
| obSCEne `ppsa04263-shader-pair` | Likely a retail shader pair |
| psbc `include/pssl_types.h` and its CRC code | SDK-shaped enums with no source; "the exact CRC32 used by the firmware" |
| HanetakaChou/Console-Tutorial | Presents itself as an AGC tutorial; origin unknown |

## 3. What each source settled

| Question | Answer | From |
|---|---|---|
| Can PM4 be recorded in place? | Yes, no copy at submit | G, E, P |
| Do we need a tiling table for Oberon? | No. Upstream addrlib with the console's config | M, own tiler (22 of 22 shapes identical) |
| Is there an MIT way to package an ELF? | Yes, `ps5link` writes the module and the fake SELF itself | own; its output boots on the console |
| What is still GPL in the link chain? | Nothing. The start-up code (`ps5/rt.c`) and the linker script (`ps5/title.ld`) are our own | own audit |
| Is async compute available? | A label and one dispatch run (step `acb`, 30/12/2026). Its use beside graphics is unproven | A for the call, own |
| Native task/mesh by gang submit? | No evidence; the multi-draw mesh packet is rejected | V |

## 4. Shader compiler: Mesa NIR + ACO

**Decision: upstream Mesa 26.3.3 NIR + ACO behind our own wrapper.** `.agcsh` keeps the runtime independent of it.

| | NIR + ACO | LLPC / amdllpc |
|---|---|---|
| Maintained | Yes, 26.3.3 is from 21/12/2026 | `llpc`, `pal` and AMD's LLVM fork archived, last push 04/2025 |
| gfx1013 | A known chip (`CHIP_GFX1013`) | Last release answers `Invalid gfxip: gfx1013` |
| Tool size | 12.7 MB static | 109.6 MB |
| Peak memory | 9-10 MB | about 70 MB |
| Metadata | We write it out | Excellent (PAL ABI notes) |
| Console evidence | CTS scale: 1,569,390 pass, 0 fail (V) | gears and EVO shaders |
| On-console compiling later | Plausible: 477 of 479 objects cross-compile | No |

The size and memory rows come from psbc, a standalone Mesa 26.2 build, on 13 small shaders of our own.

### The real shader set

The same psbc build then compiled every SPIR-V module of the first target, on the PC. The shaders stay outside the
repository; only totals are recorded.

| Stage | Modules | Compiled |
|---|---|---|
| Fragment | 7,262 | 7,262 |
| Vertex (as NGG) | 3,547 | 3,547 |
| Compute | 753 | 728 |
| Task | 7 | 7 |
| Mesh | 18 | 0 |
| **All** | **11,587** | **11,544 (99.6 %)** |

- No crash and no timeout. The 25 compute refusals are psbc's own capability list; the 18 mesh refusals are a stage psbc
  lacks. `pdirect-cc` has neither gap.
- Compile time per shader: median 5.9 ms, 99th percentile 97 ms, worst 4.0 s; 252 s of CPU in all, 41 s on 8 processes.
  Compiling offline is right, and the worst case would be a visible stall if done at run time.
- ISA: median 2.1 KB, 99th percentile 28 KB, worst 240 KB, 49.7 MB in all. 32 shaders use scratch.
- Limits of this test: descriptor layouts, vertex formats and colour formats were generic, not the game's. It shows the
  compiler accepts the shaders. It does not show they render correctly.

**Instruction check.** 697 shaders picked at random from that set (418 fragment, 231 vertex, 48 compute; 524,082
instructions) were disassembled with LLVM as gfx1013 and as gfx1030. All of them decode completely, with the same text on
both chips, and none uses a dot product, `v_mad_f32` or flat scratch. Decoding proves the encodings exist on gfx1013, not
that the console computes the same results.

LLVM needs three allowances here, which `tools/isa_check.py` repeats:

1. ACO writes inline constant 0 into unused VOP3 operands; LLVM wants zero bits.
2. ACO allocates VCC as `s106`-`s107`, so an operand such as `s[104:107]` is legal and LLVM refuses to name it (270 cases).
   Mesa's limit of 108 SGPRs says the same. The `.agcsh` reader accepts 108 for this reason.
3. Constant data follows the code, so a checker has to stop at the code size in the file.

### ISA profile

| Choice | Why |
|---|---|
| GFX10.3 instruction selection | The form with CTS-scale evidence on the console |
| No accelerated dot product | The GPU does not compute it (V) |
| No `v_mad_f32` | Present in LLPC's gfx1010 output, absent on gfx1030, unmeasured here |
| Scratch through buffer instructions | `FLAT_SCRATCH` faults (V) |
| **GFX10.1 hazard work-arounds on** | See below |

ACO adds its GFX10.1 hazard work-arounds only when it targets GFX10, so building for a GFX10.3 chip leaves them out without
a word. Whether Oberon has those hazards is unknown. Forcing them on cost 0-7 % code size on the spike shaders, and the
failure they prevent is rare data-dependent corruption, so they stay on until a probe shows they are not needed.

### What we take, and what we write

- Taken from upstream: `src/amd/{compiler,common,registers}`, `src/amd/addrlib`, RADV's shader information and argument
  passes, `src/compiler/{nir,spirv}`, `src/util`. Their entry points take a `radv_compiler_info`, not a device.
- Written here: the split of `radv_postprocess_nir` from RADV's pipeline code, descriptor lowering to our own tables
  ([architecture.md](architecture.md#5-shader-artifact-agcsh)), and the `.agcsh` writer.
- `tools/shaderc/build.py` fetches the tag `mesa-26.3.3` (commit `fdf425f62482414d8de33b623f2519819b5cb6a0`),
  applies the patches below and links our files from `tools/shaderc/src`. Nothing of Mesa is stored in this repository except
  the lines a patch shows. A fresh clone gives the same compiler, byte for byte.

| Patch | What it changes |
|---|---|
| [0001-gfx1013-profile.patch](../tools/shaderc/patches/0001-gfx1013-profile.patch) | GFX10.3 instruction selection with the GFX10.1 work-arounds, scratch through buffer instructions, vertex formats read from the descriptor, stages compiled alone (`pdirect_unlinked`), and task shaders that leave the arguments of an ordinary indirect draw (32 bytes a group) where the mesh packets want a ready bit; mesh groups without output send one triangle that is thrown away (Mesa's own GFX10 work-around, which it uses for vertex and geometry shaders only). 22 files |

- Lavapipe (Mesa's software Vulkan driver, installed on the PC) is the reference for the compute tests. It is a tool: none of
  its code is used.
- Reference for checking: RADV 26.3.3 on Mesa's `drm-shim`, for register values and statistics without a GPU.

### Why not psbc itself

It vendors Mesa with 176 files that differ from the 26.2.0 tag. Its PS5 layer arrived in one 21,000-line commit that
appears tied to a project whose shader package writer is listed as GPL-3.0-or-later and whose repository is gone. Copying
is not proven, but neither is the MIT label. It served as an experiment only.

## 5. What the code reuses

Third-party code in the tree is MIT, and for one file also zlib; notices are in [third_party/NOTICES.md](../third_party/NOTICES.md).

| Here | From |
|---|---|
| `src/pm4/regs.h`, `regdb.inc`, opcodes in `pm4.h` | Mesa 26.3.3 register descriptions and `sid.h`, through `tools/gen_regs.py` |
| `src/mem/mem.c`, `tests/host/test_mem.c` | Written for this project. The method, two-level segregated fit, is Masmano and others, 2004; no code of theirs |
| `src/mem/sparse.c` | Our own code. Order of the system calls from mkw-pit-stop's RADV patch (`ps5_mesa-prt-sparse-arena.patch`, MIT) |
| `src/core/preamble.c` | Register values of RADV 26.3.3 for gfx1013, read from its command stream on a PC and compared in `tests/host/test_core.c` |
| `shaders/*.s` | Our own assembly. The NGG sequence and two GFX10.1 hang work-arounds follow ACO and `ac_nir_prerast_utils.c` |
| `src/core/surface.c`, `swizzle.inc` | Our own code after the rules of addrlib's Gfx10Lib; the table comes out of addrlib 26.3.3 through `tools/ref/mesa_ref.c` |
| `src/core/cmd.c` (`squeeze`, `set_exports`) | After `ac_set_sx_downconvert_state_for_mrt` (`src/amd/common/ac_formats.c`) and `radv_emit_rbplus_state` of Mesa 26.3.3, MIT |
| `tools/replay/cook.c` (`straighten`), `tests/tools/test_page_layout.py` | The order of a 64 KiB page on GFX12 (`GFX12_SW_64KB_2D_1xAA_PATINFO`), from Mesa 26.3.3's `src/amd/addrlib/src/gfx12/gfx12SwizzlePattern.h`, and on GFX10.3 (64KB_D_T), out of the same addrlib bit by bit, MIT |
| `src/core/formats.inc`, `include/pdirect/formats.h` | Format numbers from Mesa 26.3.3 (`ac_formats.c`, `util_format`), same generator |
| T#, S#, V#, target registers, HTILE words, barriers, blend optimization table | Our own code after `ac_descriptors.c`, `ac_cmdbuf*.c`, `radv_cmd_buffer.c`, `radv_pipeline_graphics.h`, compared with their output |
| `src/platform/bc_blocks.inc`, `tests/golden/{surfaces,descriptors,texels}.txt` | Random input and what Mesa 26.3.3 makes of it. No game data |
| `tests/golden/radv_msaa4.txt` | Registers of our own test scene in RADV 26.3.3, on a PC without a GPU |
| `tools/shaderc/patches/`, `tools/shaderc/src/` | The patch shows lines of Mesa 26.3.3. Our wrapper follows `radv_pipeline*.c`, `radv_shader.c` and `radv_cmd_buffer.c` for register values and for the culling settings (`pdirect_set_cull`) |
| `shaders/hazard.inc` | Our own programs for two hazards that Mesa's `aco` README-ISA describes |
| `tests/golden/radv_dispatch.txt` | Registers of our own compute shader in RADV 26.3.3, on a PC without a GPU |
| `src/nvn2/astc.c` | ASTC decoder: LAS Recomp `runtime/nvn/astc.c` @ `da35b83a` (MIT, Copyright (c) 2026 Peiikai), almost unchanged. The BC7 mode 6 encoder below it is a C version of mkw-pit-stop `bc7_encode.comp` @ `ffe09d34` (MIT) |
| `shaders/{astc,bc7,bc1}.comp` | mkw-pit-stop `runtime/shaders/texture/{astc_decode,bc7_encode,bc1_encode}.comp` @ `ffe09d34` (MIT, Copyright (c) 2026 Adrià), the first itself after LAS Recomp @ `da35b83a` (MIT, Copyright (c) 2026 Peiikai). Changed: one slice, no block-linear input, output straight into the image. `tools/build_glsl.py` compiles them |
| `nvn2_astc_opaque` in `src/nvn2/astc.c` | The test for ASTC textures without alpha follows mkw-pit-stop @ `ffe09d34` (MIT); so does the rule that small textures stay RGBA8 |
| `leave_older` in `src/nvn2/memory.c` | Our own code. The behaviour behind it (a layer mapped whole over the memory of an older one) is described in mkw-pit-stop `runtime/gfx/vk/tex/vk_sparse_stale.h` @ `ffe09d34` (MIT) |
| `include/pdirect/nvn2_oplog.h` | Object and record layout of MacNativeGames `nvn_obj.h` and `nvn_tex.h` @ `b75be8cf` (MIT; from d2r-mobile, jhaizhou), as changed in mkw-pit-stop `runtime/gfx/nvn/api/nvn_obj.h`; the numbers of NVN enums from the same tree's `nvn.h` (MIT, h1k421) |
| `src/nvn2/layout.c` | MacNativeGames `nvn_tex.c` @ `b75be8cf` (MIT), which is based on deko3d `source/dk_image.cpp` (zlib, fincs). Altered: Switch 2 tiles, sparse levels, our own types |
| `src/nvn2/translate.c`, `tools/replay/cap_*.c`, `prep_shaders.py`, `sha256.c` | Written for this project. NVN rules (wrap modes, formats) compared with mkw-pit-stop `runtime/gfx/vk/tex` (MIT) |
| `src/nvn2/image.c` | Our own code. The rule that packaged textures keep their texels in guest memory even in pools without CPU access is the one of mkw-pit-stop `runtime/gfx/vk/tex/vk_texture.c` (MIT) |
| `third_party/ps5link/` | mkw-pit-stop `83664fc32b0b46c97c22c55556c94360d64c4c9d`, `ps5link/`, without `build.py` and `check.py`; the files are unchanged |
| `ps5/title.ld`, `ps5/rt.c` | Our own, from what `third_party/ps5link/module.c` asks of an ELF |

Facts only, no code: the layout of a library module (`tools/make_libc.py`) from `ps5-native-app-boilerplate` `dd44bbd`
(GPL-3.0): its description, constants and dynamic table. The import names in `ps5/imports.txt` are
those of titles known to run, and our probe title calls them on a console. The keys of `param.json` in `tools/build_ps5.py` are format data that every title has.

### Comparison with the GPL projects

Before the release a script compared this code with 15 PS5 and recompilation projects, most of them GPL or without a licence, by shared runs of tokens. Runs that
also occur in Mesa were left out, and the CLOSED files were not opened. What remained are hash tables, switches over the same format numbers and common idioms. One file was too close to GPL
projects, the linker script of the probe title; it was written again from `ps5link`'s needs. Such a comparison finds copies, not paraphrases.

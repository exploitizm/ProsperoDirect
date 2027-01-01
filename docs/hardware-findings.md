# Hardware findings

Every PS5 fact this project relies on, with where it came from. Nothing here is a guess: if a row has no console
evidence it says so, and the design may not depend on it until a probe proves it. Probes are named steps of the probe title
(`probes/`, [using.md](using.md)); `P1.3` and the like are the first ones, in `probes/probes.c`.

**Status labels**

| Label | Meaning |
|---|---|
| **OWN** | Measured on the project's base PS5 by an own probe or profile. The logs are not public. |
| **2-SRC** | Two *independent* open projects report it working on a console. |
| **1-SRC** | One project reports it working on a console. Needs our probe before a design depends on it. |
| **CODE** | Only seen in source code. Not evidence. |
| **OPEN** | Unknown. |

Independence: AnyPS5 and prosper cite each other and count as one line. EVO-PLAYER carries PS5_Vulkan's AGC header, so
its declarations are not independent of PS5_Vulkan. Source tags (V, G, E, P, O, S, A, M) are defined in
[research.md](research.md).

**Console caveat.** PS5_Vulkan's author works mainly on a PS5 **Pro**, and most of their write-ups do not name the
model. This project targets the **base** PS5, so chip facts from V and M were probed again even when labelled proven.

---

## 1. Submission

| Fact | Status | Source |
|---|---|---|
| `sceAgcDriverSubmitDcb(const desc*)`; desc is 16 bytes: `u64 words`, `u32 dword_count`, `u8 flag` (0), 3 pad. Returns 0 on success | **2-SRC** | V, G, P, O |
| **PM4 can be recorded in place and submitted with no memcpy.** The pointer given to the builder is the pointer submitted | **2-SRC** | G (60,000 frames, 2 in flight, FW 12.02), E, P |
| Memory that works for DCBs: direct memory type `0x0C`, protection `0x33` (CPU RW + GPU RW), `sceKernelMapDirectMemory` | **2-SRC** | V, E, P |
| `int sceKernelAvailableDirectMemorySize(int64_t start, int64_t end, size_t align, int64_t *phys, size_t *size)`: the largest free piece of direct memory in the range. The sum of all pieces can be far more: after 15 minutes of a game that streams textures, 16 MiB failed with about 900 MiB free | **OWN**, same signature in mkw-pit-stop `runtime/platform/ps5_guest_memory.c` | 01/01/2027 |
| `sceKernelAllocateDirectMemory` answers `0x80020023` when no free piece is large enough. While the game was short of large pieces, a map call took 1.8 ms on average, against 0.1 ms before (failures included) | **OWN** | logs of a game, 01/01/2027 |
| **One GPU mapping can be made of scattered pieces of 64 KiB and more**, mapped next to each other with fixed addresses. In pieces of 384 KiB, in descending order: 130 GiB filled by the GPU, one word of each 64 KiB read back, 0 wrong, everything given back | **OWN** | steps `split:6 memory:8`, 01/01/2027 |
| Page tables: a mapping of whole, aligned 2 MiB pages took no GPU unit, one in 64 KiB pieces took one for each 2 MiB | **OWN** | `memory:5` against `split:6 memory:8` |
| Memory mapped for the CPU alone becomes readable and writable for the GPU, at the same address, with `sceKernelMprotect(address, size, 0x33)` on whole 16 KiB pages. Without it the GPU faults | **OWN**, and in mkw-pit-stop `runtime/platform/ps5_guest_memory.c` | M7, 31/12/2026: the game's own memory, 64 KiB at a time |
| Every submission **starts from reset GPU state**: preamble and state must be emitted again | 1-SRC | V, HARDWARE_FINDINGS 3397-3402 |
| A DCB must stay below 2^20 dwords (about 1.6 M dwords never completed and did not fault) | 1-SRC | V 3387-3396 |
| CPU cache flush before submit: G and E flush, P never does. Not needed: 0 of 25,600,000 command words were stale (100,000 buffers rewritten in place) | **OWN** | P1.3a, 30/12/2026 |
| `sceAgcSuspendPoint()` after a submission starts it promptly. It is not a fence | **2-SRC** | V, G, E, O |
| `sceAgcSuspendPoint` cost: 27-131 µs idle; it stays blocked for milliseconds while the GPU is busy | **OWN** | profile of the Vulkan port |
| One tester's base PS5 started work 7.97 ms late *even with* the suspend point | 1-SRC, not seen here | V, M5_PHASE_C 9271-9312 |
| Submit to fence for a tiny submission: with a suspend point 9.0 us (same thread) or 12.1 us (helper thread) on average, 342 us at worst; **without one 14 ms** (7.7 to 16.2) | **OWN** | P1.4, 30/12/2026, 300 each. The call costs 4-6 us |
| `sceAgcDriverSubmitMultiDcbs(addrs, dword_counts, count)`, and whether state carries across its array | OPEN | CODE in A. Probe P1.6 |

### The suspend point and submitting at the same time (**OWN**, in the game, 31/12/2026)

`sceAgcDriverSubmitDcb` called while another thread is inside `sceAgcSuspendPoint` spins in the driver for about 0.17 ms. From the thread that
calls the suspend point it takes 0.012 ms, 0.07 ms a frame at 5 to 6 submissions. The suspend point itself takes about 0.5 ms each time. So
`src/platform/ps5.c` hands every submission to the thread that also calls the suspend point, and the recording thread waits for neither.

A part ends right behind its last command, padded to 8 dwords; nothing has to fill the room that was reserved for it (host tests, and the game since 31/12/2026).

### Memory functions decide how fast recording is (**OWN**, 31/12/2026)

A title links whatever `memcpy`, `memset` and `memcmp` it brings. Recording a frame calls them tens of thousands of times for 8 to 200 bytes.
With byte loops or string moves (`rep movsb` has a start-up cost) these calls took more time than the recorder itself, and the first replay times on the console were
too high for that reason. `ps5/mem.c` has versions for small sizes. A library linked into a game should keep its own copies (`-fno-builtin` there, local symbols).

### INDIRECT_BUFFER and chaining: do not depend on it

- V built an `INDIRECT_BUFFER` by hand (`C0023F00, lo, hi, count | 1<<23`), pointing at title memory. The CP faulted in the
  system VMID and **the console froze** (1-SRC).
- libSceAgc's own jump builder emits the same opcode with a *different* control word (`0x0F200000 | chain<<20 | count`).
  Nobody reports executing it. V's failure therefore does not prove chaining impossible, only that form.
- Design consequence: chunks go into **one contiguous DCB**. The library's form is the *last* M1 probe, run alone.

### What `sub_q` really is

A Vulkan port's profile showed 4 to 7 ms a frame in submit calls (`sub_q`). That looked like a cost to remove. Traces of the game with four players say otherwise:

| 28/12/2026, 7,500 draws a frame | Value |
|---|---|
| Copy into the command ring | about 0.24 ms a frame |
| Cache-line flush | about 0.07 ms a frame |
| Share of time in submits of 1 ms and more that overlaps **earlier GPU work** | **96-98 %** |
| Median `SubmitDcb` call | 20 µs |

**`sub_q` is almost all GPU back-pressure.** In-place recording is still right (it is simpler and saves about 0.3 ms), but
it cannot recover `sub_q`. Only less GPU time or an earlier GPU start can.

---

## 2. Fences, events, time

| Fact | Status | Source |
|---|---|---|
| End of submission: `RELEASE_MEM` event `0x14` (CACHE_FLUSH_AND_INV_TS), index 5, GCR `0x30C`, 32-bit immediate write: `C0064900, 0030C514, 20000000, lo, hi, value, 0, 0` | **2-SRC** | V, O (pixel-exact readback) |
| Event 45 (colour flush) + event 40 leaves **depth unflushed** | 1-SRC | V, M5_PHASE_C 9759 |
| A cache-flush event is not a wait: sampling a target needs flush + label + `WAIT_REG_MEM` (black tiles otherwise) | **2-SRC** | V, E |
| `WAIT_REG_MEM64` (`0x93`) works in the PFP | 1-SRC | V |
| GPU timestamps: `RELEASE_MEM` data select 3, 100 MHz clock (99.79 measured there, 99.77 here) | **2-SRC** | V 1060-1073; P1.5, 30/12/2026 |
| NOP padding costs 0.47 ns a dword: 7.6 us for 16,384, 189 us for 400,000 | **OWN** | P1.7, 30/12/2026 |
| End-of-pipe interrupt to an equeue: filter -14, context id in `data >> 16` | 1-SRC | S (S saw 14-20 ms latency) |
| **The CP cannot read GPU registers** (`COPY_DATA` from GRBM/context registers faults) | 1-SRC | V 3543-3554. No register-read probes |

---

## 3. Memory

| Fact | Status | Source |
|---|---|---|
| 32-bit window `0x2_0000_0000`-`0x3_0000_0000`; a NULL map hint lands there; shader-reachable 32-bit pointers need it | **2-SRC** | V, G |
| 256 GiB general window at `0x40_0000_0000`, same VA on CPU and GPU | 1-SRC + in daily use by the Vulkan port | V |
| Type `0x0C` is CPU-cached and coherent with GPU *data* accesses both ways, no flush: 0 of 32,768,000 words stale through DMA and back | **2-SRC** | V 3691-3713; P1.3b/c, 30/12/2026 |
| Page-table pool: 16,384 CPU units, one per 2 MiB of mapped VA, whatever the type, protection or aliasing | **OWN** | owner's probe |
| `param.json` `kernel.cpuPageTableSize` can enlarge it (conflicting reports) | OPEN | |
| Sampling from guest-owned type `0x0C` memory = 1.00x the bandwidth of device memory (BC7 4096², RGBA8 2048²) | **OWN** | zcprobe2, 04/12/2026 |
| CPU-written, pre-tiled BC7 bytes are read correctly by the GPU | **OWN** | zcprobe1, 04/12/2026 |
| Direct memory a title gets: 12,288 MiB | **OWN** | step `replay`, 30/12/2026 |
| `munmap` costs about 42 µs a call there; about 14 us with a new reservation for a 64 KiB page in the aperture | **OWN** | measured 28/11/2026; step `sparse`, 30/12/2026 |
| Freeing or unmapping memory the GPU still uses faults the title or panics the kernel | **2-SRC** | V, E |

### PRT aperture

Three probes (**OWN**), then used daily by the Vulkan port:

- `sceKernelSetPrtAperture(id, va, size)` accepts 128 GiB at `0x80_0000_0000`. Three apertures, may overlap.
- Unbacked reads return 0, writes are dropped, mapped pages work, unmapped again reads 0.
- Cost: 0 CPU units, **but 64 GPU units for 128 GiB**. Later maps cost normally (2 GiB in 64 KiB pieces = 1,024 + 1,024).
- `sceKernelReserveVirtualRange` needs 2 MiB alignment, but with the fixed flag 64 KiB pieces of the aperture can be reserved again
  after `munmap`. Clearing with (1, 0) returns EINVAL: set it once.
- One `munmap` may cover several mappings or a part of one (**OWN**, step `sparse`, 30/12/2026).

**Shaders remember old translations until direct memory is released** (**OWN**, 30/12/2026, FW of the owner's console). A shader read 16 pages; then every
other one got new memory; then it read them again in two more frames. The command processor saw the new memory at once.

| After mapping | Pages that were missing | Pages that showed other memory | Time |
|---|---|---|---|
| nothing | all 0 from the second frame on | all the **old** memory | |
| map and unmap 64 KiB or 2 MiB, not released | still 0 | still old | 14 us |
| each page unmapped and mapped again | still 0 | | |
| allocate and release 16 or 64 KiB, never mapped | right | right | 13 us |
| map, unmap and release 64 KiB to 32 MiB | right | right | 27 us |

- A missing page is remembered only if its 2 MiB held no page at all when it was read; with a neighbour there it was right at once.
- So memory that was unmapped but not released can still be read *and written* by shaders. Pages of memory that stays allocated,
  as in sparse binding, need this step before that memory is used for something else.
- Ordinary heaps are safe as long as unmapping is followed by the release, before the addresses are used again.

### AMM (libSceAmpr): optional, no evidence for the hoped-for gain

- The AMM window is `0x800_0000_0000`-`0x880_0000_0000`, 512 GiB (**2-SRC**: own probe, S).
- **No homebrew has mapped anything through AMM.** The public signatures disagree on the command-buffer set-up call.
- It was hoped that AMM removes `sceAgcSuspendPoint` stalls. A probe found that kernel remaps
  leave SuspendPoint at its 8 µs idle cost and that it follows **GPU work**, not VM changes. There is no known stall for
  AMM to remove.

---

## 4. Chip identity

| Fact | Status | Source |
|---|---|---|
| `GB_ADDR_CONFIG` = `0x00100044` (16 pipes, 256 B interleave) | **2-SRC** for `64KB_R_X` at 32 bits | M `radv_ps5_winsys.c:148`; step `image`: a console frame untiled with upstream addrlib's equation equals the PC's |
| Upstream addrlib gives console-identical layouts with family `0x8F`, revision `0x82`, that config | **OWN**: 63 formats, 2D, cube, 3D, 2x, 4x, all mips | steps `texels`, `targets`, `depth`, 30/12/2026 |
| So Oberon tiling = upstream gfx1013. There are **no custom tile maps** to reverse | 1-SRC + OWN | M's `gfx10addrlib.cpp` is byte-identical to Mesa 26.2.0 |
| A Navi10 revision gives wrong D16 mip layouts; Navi21 turns on RB+ | 1-SRC | V 3483-3496 |
| Display, colour, textures: `64KB_R_X`. Depth: `64KB_Z_X`. Linear has no mip selection, 256-byte pitch | **2-SRC** | V, G |
| 16 render backends, all active | **OWN** | P1.9, 30/12/2026: 16 counters, samples add up to the triangle's 259,200 pixels |
| Occlusion counts stay 0 unless `DB_COUNT_CONTROL` has `SLICE_EVEN_ENABLE` and `SLICE_ODD_ENABLE` | **OWN** | P1.9; RADV sets them too |
| 2 SE, 2 SA per SE, 36 CUs | OPEN | public figures; P1.9 did not count these |
| HTILE works, with the Z-clear workarounds: clear, sampling while compressed, expand | **OWN** | step `depth`, 30/12/2026; V 3441-3496. *What happens without the workarounds was not tried* |
| DCC on render targets | OPEN | no console finding anywhere. Off |

### Shader core versus fixed function

| Block | Behaves as | Evidence |
|---|---|---|
| Shader ISA | accepts ACO **GFX10.3** output | Vulkan CTS: 1,569,390 pass, 0 fail (V) |
| Shader ISA | also runs LLPC **gfx1013** output | gears, EVO on consoles |
| Dot-product instructions | absent | V 3431 |
| Scratch | MUBUF only; `FLAT_SCRATCH` faults | V 3454 |
| Parameter cache, CB formats, DB/HTILE, mip layout, no VRS | 10.1.3 | V |
| Shader export unit | **RB+ is active**, against V: with `SX_MRT0_BLEND_OPT` = "blending disabled", `CB_BLEND0_CONTROL` has no effect | **OWN**, step `blend`, 30/12/2026 |
| Legacy (non-NGG) GS | **hangs** | V 3556-3565. NGG only |
| Colour format RGB9E5 as a target | unsupported | V 3404 |

### Texture unit, bit for bit (**OWN**, steps `texels` and `sample`, 30/12/2026)

- A format with fewer than four channels repeats them (red in all four; red and green twice). The 0, 0, 1 an API expects must
  come from the T#'s channel selection. The selection also holds for the border colour.
- BC1 to BC3 colours: 1/3 and 2/3 are 21/64 and 43/64, rounded to 8 bits. BC3 alpha uses the BC4 weights, rounded to 8 bits.
- BC4 and BC5: weights of 9, 18, 27, 37, 46, 55 or 13, 26, 38, 51 in 64, **not** rounded to 8 bits.
- BC6H and BC7: equal to Mesa's decoder. sRGB to linear: rounded to 8 significant bits.
- Linear filtering at weights of n/256 is exact.
- **A store to an image or a typed buffer goes through the descriptor's channel selection, too** (step `copies`, 31/12/2026). With the
  selection XYZW on a format of one or two channels, the shader's w lands on the last channel: a 64-bit block written as two 32-bit
  halves kept its first half and lost the second. The compiler leaves constant-zero components out of the store, so what arrives is 0.
  Descriptors for raw access therefore use the format's own selection (`own_channels` in `src/core/surface.c`: X001, XY01, XYZW). Put
  right for images only, the buffers of step `copies` still failed; put right for both, all pass. Checked texel by texel by
  `two_colours` in `probes/copies.c`.

- **The levels of a block-compressed image cannot all be reached through one view of its blocks** (steps `copies` and a replay,
  31/12/2026). In a view with a block as a texel, the GPU halves the *blocks* of level 0 and rounds down. The level itself halves
  *texels* and then rounds up to blocks, so for many sizes it has one block more (1434 x 1434, level 4: 89 texels are 23 blocks, the
  view says 22). Mesa describes the same (`radv_image_view.c`, "this means that mip2 will be missing texels"). `pdirect_mip_desc` therefore describes one level of
  one slice as an image of its own: its blocks where the level lies, a shift for levels in the shared last block, and the slice's part
  of the tiling in bits 8-11 of the address. Checked for 7 formats, all levels, arrays and 3D by `odd_sizes` in `probes/copies.c`.
  Before, uploads left such levels out: 4,700 of them in one frame of the game's opening scene.

**Sharing a 64 KiB page between places of an image (`64KB_R_X`).** The order of bytes inside a block is not the same everywhere: the
layer's low four bits flip address bits 8-11, and with 8 bytes an element an odd row of blocks flips bit 11, with 16 bytes (BC7, BC6H,
RGBA32F) an odd column flips bit 10 and an odd row bit 11. From addrlib's table (`src/core/swizzle.inc`). A page shown at two places
therefore needs its bytes turned for each. Found in a replay on the console (30/12/2026): 75 % of a BC7 atlas's texels lay wrong.
Checked by `test_sparse` in `tests/host/test_nvn2.c`.

### Strips that an index ends (**OWN**, step `restart`, 31/12/2026)

- `VGT_MULTI_PRIM_IB_RESET_INDX` holds the index that ends a strip, and is 0 after `CLEAR_STATE`. All ones serves indices of 8, 16 and
  32 bits: only as many bits as an index has are compared (as RADV says of GFX9 and later). Without it the game's terrain, strips with
  index 0xffff between rows, lost triangles and got others that reach for vertex 65535.

### Vertex fetches need aligned addresses (**OWN**, step `vfetch`, 31/12/2026)

A typed buffer fetch reads from address, offset and stride rounded down: to 4 bytes for elements of 4 bytes and more, to 2 bytes for those of
2. Mesa says the same (`format_align_req_minus_1`, `radv_pipeline_graphics.c`). The other GPU of the games takes any address: vertices at odd
places come out stretched across the screen. The adapter copies such vertices to an aligned place (`aligned_vertices` in `src/nvn2/draw.c`).

### Caches (**OWN**, step `barriers`, 30/12/2026)

- Colour, depth and texture reads meet in L2: no L2 flush is needed between them, except that a depth flush here always includes
  it, since the chip may keep depth metadata in another L2 channel. *Whether that part is needed was not measured.*
  Between other work L2 can stay (**OWN**, step `keepl2:1 replay:3`, 30/12/2026): 13,746 of 16,800 barriers in a game's frames without
  it, and both saved frames are equal in every pixel.
- Copies by the command processor go through L2. A target needs nothing before it is drawn over.

---

## 5. Async compute and mesh shaders

| Fact | Status |
|---|---|
| `sceAgcDriverSubmitAcb(queue, desc*)` with the description of `SubmitDcb`, queue `0x20`, nothing created before: labels arrive, and one dispatch of 16 groups is exact | **2-SRC** for the label (A, inside a retail title on FW 13.40; step `acb:1`, 30/12/2026), **OWN** for the dispatch (step `acb:2`), one run each |
| The same `WRITE_DATA`, `SET_SH_REG`, `ACQUIRE_MEM`, `DISPATCH_DIRECT` and `RELEASE_MEM` as on the graphics queue work there | **OWN** (step `acb:2`) |
| That queue was slow on an idle GPU: first label after 0.7 and 1.4 ms, end label after 7 and 11 ms | **OWN**, two runs, cause unknown |
| Queue id = `0x20 + 8*pipe + queue`; id `0x1F` crashed | 1-SRC (A). Only `0x20` was tried here |
| Compute queue at the same time as graphics, many submissions, other queue ids | **OPEN** |
| Upstream Mesa disables gfx1013's compute queue as broken | M `ac_gpu_info.c:495` |
| Compute dispatch on the graphics queue | **2-SRC** (V, O) |
| NGG mesh shaders through direct draws (legacy fast launch) | **2-SRC** (V; step `mesh`, 30/12/2026, 32-thread waves) |
| The same with `GE_CNTL.VERT_GRP_SIZE` 0 and 64-thread waves | **hangs the GPU** (OWN, 30/12/2026). It must be 1, as in RADV; which of the two hung it was not tried |
| `DISPATCH_MESH_INDIRECT_MULTI` | **rejected**: CP bad opcode (V 3715) |
| `DRAW_INDIRECT_MULTI` launching mesh groups, its draw number in a user SGPR, 0 vertices for some draws | **2-SRC** (V 3721 for the packet; step `tasks`, 30/12/2026) |
| `DISPATCH_INDIRECT` on the graphics queue; the arguments are read early: 103 of 128 wrong without a wait and `PFP_SYNC_ME` | **OWN** (step `indirect`, 30/12/2026) |
| `DRAW_INDIRECT(_MULTI)`, `DRAW_INDEX_INDIRECT_MULTI`, a count from memory, register 0 for a first instance no shader wants | **OWN** (step `multi`, 30/12/2026) |
| `COPY_DATA` from memory to a compute user SGPR | **OWN** (step `indirect:2`, 30/12/2026). Reading registers still faults |
| Mesh groups of two 32-thread waves, about 8.6 KB of shared memory, 16 parameter exports | work, alone and together (OWN, 30/12/2026, steps `mesh:2`, `mesh:3`, `mesh:4`: 0 pixels differ) |
| A mesh draw of which **no** group puts anything out | works with Mesa's GFX10 work-around for 100 % culling, which our compiler now also uses for mesh shaders (OWN, 30/12/2026, step `mesh`: 0 pixels differ, the draws after it are right). Without it: not tried in a probe |
| The first target's mesh draws | work, all 2,520 of the 30 recorded frames, since the compiler leaves unused vertices out (next row). Before that they **hung the GPU** (OWN, 30/12/2026, steps `replay` and `stepping:1 replay:1`). Always the same draw, number 68 of the frame: the **fifth** draw of 30 groups with a mesh shader and no task shader. (Until 30/12/2026 this said the first, with every group culled; that was a miscount.) Run on the PC with the draw's own buffers (`tests/mesh/ngg_run.py`), the first three draws put out nothing, the fourth 192 vertices of which no triangle uses 132, the fifth 288 of which 28 are unused. So the fourth got through and the fifth did not: unused vertices seem to add up (inferred). The work-around for 100 % culling changed nothing. Closing the title brought the console back each time |
| Mesh groups with a maximum of 32 vertices and 16 parameter exports, two waves | one group works, a draw of 640 **hangs the GPU** (OWN, 30/12/2026, step `mesh:5`, no game data). With 25 vertices everything passes (`mesh:4`). The first target's mesh shaders all have these limits. Not the cause: late allocation and oversubscription of the parameter cache, it hangs the same with both off (`mesh:6`). Between `mesh:4` and `mesh:5` one register differs apart from addresses, `GE_MAX_OUTPUT_PER_SUBGROUP` (25, 32), but it hangs with 64 there, too (`mesh:9`), so the reason is in what the shader does. **Cause: vertices no triangle uses, in a draw of many groups** (OWN, 30/12/2026). With a compiler that leaves them out, `mesh:5`, `mesh:10` and `mesh:11`, which all hung before, pass all nine cases, 0 pixels differ. How it was found: `mesh:11`, 25 vertices and a second wave with nothing to put out: seven draws with every vertex used pass, 0 pixels differ, and the first with 1 to 8 triangles a group, so unused vertices, hangs. `mesh:10`, one wave, 32 vertices of which 25 are used: one group passes, 640 hang. `mesh:605`, the shader of `mesh:5` with every group empty: passes. So neither the idle wave nor two waves nor 32 vertices is needed for the hang. On the PC, every case that passed on the console has no unused vertex and every case that hung has some. Our compiler now leaves unused vertices out (`ms_drop_unused_vertices` in the Mesa patch); All 30 recorded frames of the first target run with their 2,520 mesh draws, too (`replay:1`, 30/12/2026). Open, now only a question of speed: `PA_SC_NGG_MODE_CNTL.MAX_DEALLOCS_IN_WAVE`. We write 512 as Mesa does for GFX10, AMD's PAL writes a quarter of the parameter cache lines, 256 for this family. Not the whole cause: `mesh:4` and most of `mesh:11` pass with 512. Steps `mesh:12` (64) and `mesh:13` (256) draw the shader of the first `mesh:5` run, unused vertices included, with only that register changed. `mesh:7` (one export) and `mesh:8` (31 vertices) not run. In the dump of such a hang GE, SPI, SX, PA and the primitive handler (`GRBM_STATUS3` bit 13) are busy, SC, DB and TA idle. **After `mesh:9` the console no longer answered on the network** (30/12/2026); the hangs before it ended with the title |
| The report `CPG read, unmapped page` that comes with `GPU_FAULT_SUSPENDPOINT_TIMEOUT_IN_RUN_ASYNC` | the result of a hang, not its cause: in the replay the address is that of the frame's labels, which the command processor polls behind a barrier, and the memory goes away with the title (OWN, inferred from our own address layout, 30/12/2026; it fits in both programs: replay `0x204201000`, `mesh:6` `0x200809000`, the labels of its third frame) |
| Kernel log `GPU_FAULT_SUSPENDPOINT_TIMEOUT_IN_RUN_ASYNC` | follows a GPU that already hangs; not a cause of its own (OWN) |
| Per-primitive mesh parameters | read as 0 (V 3567) |
| Task shaders by gang submit | no source has run them. As ordinary compute they work (step `tasks`) |

Native task and mesh shaders through ACB and gang submit have no evidence behind them. What works, and what the library does, is
NGG mesh by ordinary draws, with task work as compute on the graphics queue.

---

### Mesh shader sizes (**OWN**, steps `mesh:20` to `mesh:22`, 31/12/2026)

Groups of up to 256 vertices, 192 primitives and 32 or 256 threads draw what they should. LDS of a group ends at 32 KB. A shader that needs
Mesa's *mesh scratch ring* writes to address 0 here and faults: this project has no such ring, and `pdirect-cc` refuses those shaders. The option
`compact 1` keeps the outputs of large groups small enough to do without.

## 6. VideoOut and platform

| Fact | Status | Source |
|---|---|---|
| Open(0xFF, 0, 0, NULL); `SetBufferAttribute2` with an **80-byte** attribute; `RegisterBuffers2` with 32-byte entries; tiling 0 = `64KB_R_X` | **2-SRC** | V, G, P |
| Format `0x8000000000000000` = B8G8R8A8 SDR | **2-SRC** | V, E, P |
| Flip from the DCB (`sceAgcDcbSetFlip`, submit all 64 dwords) and flip from the CPU both work | **2-SRC** | G, P / V, E |
| Buffer indices 0-14 accepted on a base PS5 | 1-SRC | V 3773 |
| A second `sceVideoOutOpen`, or one from a payload, can panic the console | 1-SRC | E |
| `sceKernelDlsym` finds nothing in a title: AGC must be linked imports | **2-SRC** | V, OWN |
| Every call in `ps5/imports.txt` exists under that name and library, and works as `src/platform/ps5.c` and `ps5/` declare it | **OWN** | The probe title links and uses them; those with a source of their own are listed in sections 1, 3 and here |
| `sceAgcInit(8, 0)` returns 0 on the owner's console. Other projects pass `(state*, 8)` or `(state*, 13)` | **OWN** | P1.1, 30/12/2026. The other forms were not needed, so not tried |
| MXCSR starts at `0x9FE0` (FTZ/DAZ on) in every thread | 1-SRC | V 3498. Matters if the shader compiler runs on the console |
| A title without `/app0/sce_module/libc.prx` is refused before its first instruction: exception `0xA0020102`, kernel error `0x80020002` in the log's r12 | **OWN** | P1.0, 29/12/2026 |
| An executable relabelled as a library is found but refused with `0x80020063`, the SDK version check, whatever its version record or container magic | **OWN** | P1.0, 29-30/12/2026 |
| A refused title's process stays for minutes, and until it is gone the title cannot start again | **OWN** | P1.0 |
| Our own `libc.prx` (`tools/make_libc.py`: one import, one marker export, no foreign code) is accepted | **OWN** | P1.0, 30/12/2026 |
| A title that ends itself with `_exit(0)` is reported as crashed (signal 12). Closing it from outside leaves no report | **OWN** | 30/12/2026 |
| Low-heap mappings land at `0x2_0020_0000`, `0x40_0000_0000` and up are free; 2 MiB takes 1 CPU page-table unit, and 1 GiB takes 1 GPU unit | **OWN** | P1.8, 30/12/2026 |
| On GFX10.1, `GS_ALLOC_REQ` needs an `s_barrier` before it, and a position export needs the valid-mask bit; without either the GPU can hang | CODE | Mesa: `aco_select_nir.cpp`, `ac_nir_prerast_utils.c`. Our shaders keep to it |
| `VMEMtoScalarWrite` and `SMEMtoVectorWrite`, two GFX10.1 hazards: not seen in 16.8 million tries each under memory load | **OWN** | Step `hazards`, 30/12/2026. The work-arounds stay on: a miss proves nothing |
| Vertex-shader culling (NGG) draws the same picture, and subgroups whose triangles are all culled do not hang, with Mesa's work-around in place | **OWN** | Step `culling`, 30/12/2026: 1920x1080, 60,000 triangles. Without the work-around: not tried |
| Compiled wave64 code with 232 and 256 VGPRs, scratch through buffer instructions, spilling, cube and shadow lookups and wave32 subgroups give the reference's results | **OWN** | Step `compute`, 268 tests, 30/12/2026 |
| `v_cvt_pkrtz_f16_f32` rounds toward zero, as its name says; `packHalf2x16` therefore differs from a driver that rounds to nearest | **OWN** | Step `compute` |
| A component a vertex shader does not export (`off`) keeps in the parameter memory what an earlier draw left there; a pixel shader that reads it changes with the draws before it | **OWN** | step `cutto`, 31/12/2026: same result in two runs, no barrier helps, gone once the component is written |
| A new viewport takes effect only if `PA_CL_VPORT_XSCALE` (0x10F) is written with it, even with the value it already has. Leaving out only that register while the other five change gave wrong shadows, sky and reflections; leaving out all six when none changes is fine | **OWN** | one register group, then one register at a time, left out in 87 and 38 rounds of a captured frame, 31/12/2026 |
| Scratch memory in the vertex and the pixel stage with late allocation on can lock up the GPU | CODE | Mesa: `ac_compute_late_alloc`. `pdirect_pipeline_pack` switches late allocation off for such vertex shaders. 7 vertex and 21 pixel shaders of the first target use scratch |
| Pinning the whole process to CCX-0 can livelock the title | **OWN** | 30/11/2026 |
| Heavy parallel recording inflates per-draw CPU about 1.5x on every step alike (shared L3 / SMT, not locks) | **OWN** | 22/11/2026 |

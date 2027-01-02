# Architecture

ProsperoDirect (prefix `pdirect`) is a thin C library that records PM4 straight into GPU memory and submits it through the system's AGC driver.
It takes the place of Vulkan, RADV and VMA in a PS5 title, mainly for static recompilations. This document says how it is built and why.
The facts it rests on are in [hardware-findings.md](hardware-findings.md), the sources in [research.md](research.md).

"M0" to "M7" in this repository are the milestones the work went through: M1 submission, M2 surfaces and state, M3 the shader compiler, M4 compute and
mesh shaders, M5 memory, M6 the NVN2 adapter, M7 a running game. "The first target" is the recompilation it was tried with,
[mkw-pit-stop](https://github.com/exploitizm/mkw-pit-stop).

## 1. Shape

```
  game's recompiled code
        |
  the game's NVN2 front end and a thin glue file                                 in the game's repository
        |
 -------+---------------------------------------------------------------- pdirect_nvn2_* C API: this repository, no game
        |
  L2  pdirect_nvn2, the NVN2 adapter: op log -> resolved draws, caches, descriptor heaps      a library of its own
        |
 -------+---------------------------------------------------------------- pdirect_* C API: this repository, no game, no NVN
        |
  L1  cmd      state     shader     surface     mem      sync     present
        |
  L0  platform: imports of libSceAgc, libSceAgcDriver, libkernel, libSceVideoOut; or the host fake for tests
```

- **L0** is the only layer that names a Sony library, and only as linked imports (`dlsym` finds nothing in a title). The
  host build swaps in a fake that records submissions, so everything above it runs on a PC.
- **L1** knows the GPU and nothing about games or NVN. Another port uses it directly, or writes its own L2.
- **L2** knows NVN2 and nothing about any one game. It is where the draw-time savings are (section 2). It is a second static
  library in this repository, `pdirect_nvn2`, on top of L1's public headers only; L1 never refers to it. A game links both,
  and the replay runner in `tools/replay` drives the same code. Section 3 draws the line between it and a game.

| Module | Owns | Does not do |
|---|---|---|
| `mem` | Address windows, slabs, page-table budget | Track GPU use; the caller retires memory through `sync` |
| `cmd` | PM4 writer, chunk slots, submission parts | Validate API use, except in debug builds |
| `state` | Packing pipeline state into register blocks, once, when created | Lazy compilation, hidden hashing at draw time |
| `shader` | `.agcsh` loading, varying linkage | Compile anything |
| `surface` | addrlib layouts, T#, S#, V#, CB and DB register blocks, metadata | Choose layouts from usage flags |
| `sync` | Fences, barriers, labels, timestamps, breadcrumbs | Automatic hazard tracking |
| `present` | VideoOut buffers, flip | Frame pacing policy |
| `nvn2` (L2) | Op log format, state resolution, reuse of resolved draws, chunk plan, texture and sampler slots | The `nvn*` functions, shader translation, fixes for one game |

C11, prefix `pdirect_`, static library, no C++ in the runtime, no global state except the device, no allocation on the draw
path. The offline tools (compiler wrapper, replayer) may use C++ because Mesa and addrlib do.

## 2. Where to cut in

Measurements of the first target with Vulkan decided where this library sits:

- About 60 % of a draw's CPU time went into the front end's own state resolution, not into the driver. A new driver under the old recorder would
  have saved at most about 40 %. So the seam for an NVN2 game is its **op log**, not the Vulkan calls.
- Long submit calls were 96 to 98 % waiting for earlier GPU work. Recording in place saves a copy of 0.24 ms a frame, but it cannot make
  those waits go away. Only less GPU time can.

## 3. Runtime API

Two levels, so the core stays testable without a game. The headers are the reference, with a comment for every call:

| Header | What it has |
|---|---|
| [pdirect.h](../include/pdirect/pdirect.h) | Device, memory, sparse memory, pipelines, recording, barriers, submission, display |
| [surface.h](../include/pdirect/surface.h), [formats.h](../include/pdirect/formats.h) | Layouts of images, descriptors, formats |
| [agcsh.h](../include/pdirect/agcsh.h) | The compiled-shader format and its reader |
| [nvn2.h](../include/pdirect/nvn2.h), [nvn2_oplog.h](../include/pdirect/nvn2_oplog.h) | The NVN2 adapter and the op log it reads |

Objects are plain structs the caller owns. All packing is done when they are made, not at draw time. A chunk of commands belongs to one thread and needs no lock.
`examples/demo.c` uses the first three, `examples/nvn2_scene.c` the last two.

### The NVN2 adapter: what is shared and what is the game's

`pdirect_nvn2` has its own header, `include/pdirect/nvn2.h` (written in M6), and prefix `pdirect_nvn2_`.

| In `pdirect_nvn2` | In the game's repository |
|---|---|
| The op log: NVN2 objects and command records | The `nvn*` functions that write it, and the order of the game's queues |
| Resolving a draw, reusing resolved draws | Which programs exist, their translation, the list of variants |
| Global texture and sampler heaps, pools, sparse mappings | Guest memory itself, write watching, memory policy when it runs short |
| Recording, submission, fences | Threads, frame pacing, overlays, settings, captures |
| Switches for NVN2 behaviour that games use differently | Fixes for one game, and choosing the switches |

Rules:

1. **No game in the library.** No title name, address, shader hash or setting of one game under `src/nvn2` (test `nvn2_hygiene`). What only one game needs goes
   through a switch named after the behaviour, or through a callback.
2. **No translation per draw.** The front end writes the op log in the library's own format and the library reads it in place.
   A copy into a neutral format would spend what the adapter is there to save. The layout
   began as that of an MIT project's record format ([research.md](research.md), section 5).
3. **Callbacks are few and never per draw:** find the compiled shader of a program, run a job on the game's threads, report that
   guest memory was written or read, log. A game passes them once in `PdirectNvn2Host`.
4. **NVN2 only.** NVN (Switch 1) shares most function names, but nobody has compared the behaviour. It is not a goal.
5. **Whose texels are they.** A texture the game packaged (it comes with a finished layout) keeps its texels in guest memory, even in
   a pool without CPU access: the library uploads them. Any other texture of such a pool belongs to the GPU and is never read back.
6. **The interface stays 0.x until a second NVN2 game uses it.** One user cannot show what is general. A change may break
   the interface until then, so pin a commit.

**What a running game needs beyond a replay** (test `probes/copies.c`, the same checks as console step `copies`):

| Feature | Behaviour |
|---|---|
| Copies between textures and buffers | Compute shaders (`shaders/copy*.cs.s`) over raw integer views, for 1 to 16 bytes an element, blocks as elements, 3D slice by slice. A source only the CPU wrote is decoded just for the region, and gets no image. Scaling and regions outside the texture are left out, counted and logged |
| `write_back` | Pitch textures the GPU wrote go to their storage before the submission's fence. For games whose CPU reads them there. Off by default |
| Writes by the CPU | Noted for every 64 KiB and 4 KiB. A texture is loaded again only for a write to a 4 KiB page it lies on: a neighbour's write would otherwise undo what the GPU drew |
| Life of images | A released texture's image goes after 300 submissions without use, 7,200 if the GPU wrote it; one whose texels the CPU provides after 1,500, released or not. An image only the GPU writes is dead once the GPU writes another one over its memory, and goes 20 submissions after its last use. Images in a pool that is unmapped go at once |
| `gpu_upload` | Compute shaders decode ASTC and put texels into the tiled image; the CPU only takes the game's block-linear order apart. The work is batched before the draw that needs it. Off by default: a CPU decoder does the same, bit for bit in RGBA8 |
| `astc_bc1` | With `gpu_upload`: large ASTC textures without any alpha take BC1 instead of BC7. Half the memory, a little coarser. An image goes back to BC7 as soon as a block with alpha arrives |
| `drop_pages` | Sparse pages that no texture shows any more give their memory back; a layer of 2 MiB or more that is mapped over the memory of an older one of the same texture takes it away from it |
| `PDIRECT_NVN2_MAP_LAZY` | A pool's memory becomes the GPU's 64 KiB at a time, when a draw first uses it (callback `guest_needed`). For ports whose guest memory is mapped for the CPU alone |
| `copy_uniforms` | Shaders read uniform buffers from copies taken while the submission is recorded, up to 64 KiB each, one copy for each address in a submission. On the game's own machine the GPU starts at once, and some games write a buffer again soon after submitting, without a fence; later the GPU would find another object's values. What the GPU wrote (`UPDATE_UB`, copies, fills, storage buffers) is read in place for 16 submissions, by 4 KiB pages. mkw-pit-stop does the same in Vulkan (`vk_usnap.c`, MIT), where the reason was found; the code is new. Off by default |
| Textures among shader code | A texture's storage may lie in a pool the game made for shader code. The adapter makes no difference between pools; tools that read captures must not either |
| Texels written by the CPU | `WriteTexels` fills the texture's storage as well as the image: the image may be made again from there |
| New images | An image the GPU makes starts out as zeros, as memory fresh from the system does on the game's own machine. Some games read parts they never wrote |
| Reads behind a buffer | Shaders may read past the size a storage buffer was bound with: a global load knows no size. Buffers a shader only reads therefore go on to the end of their memory, and in a `PDIRECT_NVN2_MAP_LAZY` pool the next 1 MiB is made ready, too; without that such reads gave 0 in a running game only, never in a replay. A buffer bound with size 0 goes on to the end of its memory |
| Addresses in uniform buffers | Addresses and handles a shader takes from a uniform buffer are read while recording. `UPDATE_UB`s of the same submission count, although the GPU has not run them yet, also where the buffer stays bound at one address |
| Copies from a texture without an image | Only where the CPU provides its texels are they taken from the game's memory |
| `pdirect_nvn2_list_images` | Calls back with every image, its size and last use: for a port's memory report |
| `hash_ns`, `opaque_ns`, `upload_ns`, `untile_ns`, `shader_ns` | Split the time that new textures and shaders take, for finding what holds up a scene change |
| `pdirect_display_ready` | Says without waiting whether the next display buffer, or the one `ahead` flips later, can be drawn into: for ports that pace their game themselves. A port that queues presents counts the queued ones as `ahead`; otherwise its frames go out in uneven pairs |
| `pdirect_nvn2_present_part` | A rectangle of the texture over the whole screen, filtered; the whole texture at the screen's size takes the exact path |
| `PDIRECT_NO_COMPUTE_QUEUE` | Leaves out the call for compute queues, for ports whose import library does not have it |

### What the adapter expects of a game, and its switches

Each was found with one game but is described by what the game does:

- **Time reports.** Games choose resolution, present interval and how often shadows are drawn from GPU times in *their* clock. The GPU's 100 MHz
  clock in those places makes the GPU look several times slower: a game then draws at half its resolution and skips work. With
  `PdirectNvn2Host.time_report` the caller writes them; `pdirect_nvn2_ended` says when a submission ended on the GPU.
- **`copy_uniforms`.** Uniform blocks that the game rewrites without waiting for the GPU are copied when they are bound.
  A port that records a submission well after the game made it finds the next frame's values there already. With `PdirectNvn2Host.uniform_bytes` it hands over
  the bytes it kept at the submit; where it has none, memory counts (`test_kept`).
- **`gpu_upload`.** Texels are unpacked by a compute shader before the first draw that reads them, not by the CPU. A hash of the storage tells whether anything changed. It is taken when the storage is written again or the GPU first draws into the image, not when a texture is first seen: a scene brings hundreds at once.
- **`astc_bc1`.** ASTC textures without alpha become BC1, others BC7. Small ones stay exact.
- **`drop_pages`.** Sparse pages whose memory was mapped to a newer texture are let go, a few before each submission. Without it, scenes that are left keep their memory.
- **`write_back`.** Linear render targets are copied to the game's memory for games that read them there.
- **`keep_l2`, `rbplus`.** Faster barriers and up to two pixels a clock more; same pictures.
- **`depth_minus_w`.** The game's clip space goes from z = -w to w instead of from 0.
- **`textures`, `samplers`, `parts`.** Sizes: the largest index in each pool, and into how many pieces a submission's memory is cut.
- **`no_htile`, `time_spans`, `step`, `step_from`.** Only for finding faults and measuring: depth that can be read back, GPU time of each pass and dispatch (`time_spans` 2: of each program in a pass), and waiting after every so many draws to name the one that hangs. All slower.
- **`guest_watch`.** The adapter names the memory whose later CPU writes it must hear of: that of textures it has read and still holds. Watching everything that ever held a texture costs a page fault for each reuse.
  Once the storage of a texture was written, the texture is read again at its next use whatever is written until then, so
  `pdirect_nvn2_list_watched` leaves it out and `guest_watch` names it again at that use. Games put other things into the memory of textures
  they are done with. The caller should ask for the list again soon after a burst of writes. With `idle` above 0 it also leaves out what no
  submission used for longer than that many, and what the game released; such a texture is compared with what was read from it at its next use.
- **Only what was written.** The adapter keeps a hash of each 16 KiB of a texture's storage. When a game writes a page of a large
  texture, or next to it, only those parts are read again. After a time without a watch all of it is read, as before.
- **Idle textures.** What can be read again from the game's memory goes after 1,500 submissions without use, but after 300
  (`idle_images`) while images grow by more than 64 MiB: what is left of the last scene would else make the peak.
- **Hashing ahead.** From the third texture of a submission on that has to be compared or read, the adapter walks the rest of the operation log and hashes all it will need
  together, on the threads of `parallel`. A write reported in between still counts: the result is then not used.
- **State objects hold garbage.** Bits that no setter writes differ from object to object. They must not take part in a key, or every draw makes a new pipeline.
- **Leftover vertex state.** A game leaves the state of attributes that a vertex shader does not read as it was, so the per-instance mask the adapter asks for has bits
  that mean nothing. Shader packs should compare only the attributes the shader reads (`PdirectShVertexInput` in the `.agcsh`; `tools/replay/pdpack.h`).
- **Strips and quads.** An index of all ones ends a strip when the game says so. Quads, which this GPU does not know, are drawn as triangles through an index buffer.

## 4. Command recording and submission

1. **In place.** A frame's commands go straight into direct memory (type `0x0C`, protection `0x33`) that the GPU reads. No
   staging buffer, no copy.
2. **Slots.** `pdirect_frame_begin` gives each chunk a slot sized from its draw count. A thread writes only its own slot and
   fills the rest with NOP packets (one skips at most 16,384 dwords; a single dword has its own form). Order in memory is
   order of execution, so threads never wait for each other. A chunk that outgrows its slot stops with an error. Its part
   has not been submitted yet, so the part is laid out again with larger slots and recorded once more.
3. **Parts.** The frame is submitted in about 4-8 parts, cut at pass boundaries, so the GPU starts on the first part while
   the rest is being recorded. A part that is not fully recorded is never submitted.
4. **State at the start of a part.** Every submission starts from reset GPU state. Each *part* starts with the preamble, and
   each *chunk* emits its full state, because the chunk before it is written at the same time by another thread.
   The preamble empties the caches but does not wait: work of earlier parts may still run, so a barrier that is due stays due across the border.
5. **Nothing shared.** Each chunk also gets its own slice of the table ring and its own barrier labels. Labels must not come
   from one counter: chunks are recorded out of order, and a wait on a counter that runs backwards hangs or passes early.
6. **Size.** A submission must stay below 2^20 dwords. At 30-60 dwords a draw, 9,500 draws are 285,000-570,000 dwords for the
   whole frame. `pdirect_submit` refuses more than 2^19 in one part.
7. **No `INDIRECT_BUFFER`, no chaining.** One hand-made attempt froze a console. Nothing in the design needs them.

After a part is submitted, a helper thread calls `sceAgcSuspendPoint`, because it blocks for milliseconds while the GPU is
busy. Requests that arrive during a call are merged into one more call. A submit from another thread would
spin while that call runs, so the same helper thread makes both ([hardware-findings.md](hardware-findings.md), section 1).

### The draw path

A draw should cost only what changed:

| Changes | How it is emitted |
|---|---|
| Pipeline | Copy of register blocks packed at creation. Context registers only where they differ from the last pipeline |
| Uniform buffers | New table in the chunk's slice of the ring, one SGPR |
| Textures, samplers | Usually nothing: the shader reads the guest's handle and indexes the global heap |
| Vertex buffers | New table only if a binding changed |
| Draw parameters | User SGPRs and one draw packet |

Shadowing is by block (pipeline, targets, viewport, tables), not by register. Context rolls are counted in telemetry since
they limit the GPU and not only the CPU.

In L2, a guest draw is keyed by the guest state words it uses. If those did not change since the last draw or the last
frame, the resolved result is reused. That attacks the 60 % that no driver can.

## 5. Shader artifact: .agcsh

One file is one compiled stage. The format is [agcsh.h](../include/pdirect/agcsh.h), **version 1.0**, frozen in M3.
`tools/shaderc/build.py` builds the compiler that writes it, `pdirect-cc`, from Mesa's release tag;
[pdirect_cc.c](../tools/shaderc/src/pdirect_cc.c) lists its options.

The rule: the runtime copies code, writes registers, fills user SGPRs by meaning and links varyings by location. It never
reads ISA and never asks which compiler ran.

| Section | Holds |
|---|---|
| Header | Version, chip, CRC, **ISA profile flags**, `address32_hi`, stage, wave size, source and options hashes |
| Code | ISA, then its constant data (reached PC-relative, so there are no relocations) |
| Program | Code size, SGPR and VGPR counts, user SGPR count and first register, LDS bytes, scratch bytes a wave, workgroup and payload size |
| Registers | `{space, offset, value, mask, kind}`. This carries `SPI_SHADER_PGM_RSRC1/2/3`, the `COMPUTE_*` set, `SPI_PS_INPUT_ENA/ADDR`, `SPI_SHADER_COL_FORMAT`, `CB_SHADER_MASK`, `DB_SHADER_CONTROL`, `GE_*`, `VGT_*` |
| User SGPRs | `{meaning, index, first, count}` |
| Resources | SPIR-V binding, kind, and where the shader looks for it |
| Varyings, vertex inputs | Location, slot, components, flat, default |
| Compiler | Name and commit, for reports |

Register kinds: `literal`, and `code address` low and high, filled in at load. Offsets are dwords from the start of the
register space, as the packets take them, so no register names are needed at run time.

Listing registers rather than fixing `RSRC1/2/3` fields lets one format serve NGG,
pixel, compute, task and mesh, and lets a compiler add a register without a format change.

**Descriptor ABI: ours, not RADV's.** The compiler wrapper lowers resources to four kinds of place:

| Place | Contents | Changes |
|---|---|---|
| Constant table | V# of uniform buffers | Almost every draw |
| Resource table | Everything bound by slot | Seldom |
| Global texture and sampler heaps | T# and S# at the guest's handle index | When the game registers one |
| User SGPRs | Pointers to the above, push words, draw parameters | By need |

RADV's layout would mean one descriptor set rebuilt whenever any part of it changes, which is the cost being removed. The
price is a lowering pass of our own.

**What the reader refuses.** Wrong chip or version, damaged bytes, overlapping or missing sections, registers outside their
space or written twice, two meanings for one SGPR, and a resource whose table pointer no SGPR carries. Those last ones would
otherwise be a GPU fault with no message.

**What it cannot check.** Whether the register *values* and the ISA are right for this chip. The reader does refuse any
register that is not on the list for its hardware stage (`MAY_WRITE` in [agcsh.c](../src/agcsh/agcsh.c)).
[isa_check.py](../tools/isa_check.py) disassembles every shader offline, and the runtime compares the profile flags with what
the console probes allowed.

**Wave size.** 64 threads, except for shaders that can see how large a subgroup is: those get 32, which is what NVN code
expects. The compiler finds them itself. In the first target's set they are 354 of 11,587, and 64 would have been wrong for them.

**Scratch memory.** One buffer for graphics and one for compute, of `PdirectConfig.scratch_wave_bytes` for each of `scratch_waves`
waves. The size a wave gets is fixed for the device, because it must not change while waves are running. A vertex shader with
scratch switches late allocation off for its pipeline: together with a pixel shader that also uses scratch it can lock up the GPU.

**Culling in the vertex shader** is the caller's choice (`cull 1` in the job, then `pdirect_set_cull`). It gives the same
picture on the console. It is off by default: no real scene has become faster with it yet. The adapter
asks for it with `PdirectNvn2Config.cull`.

**Variants.** Colour export format and sample count change code or registers. They are in the options hash. The vertex format
does not: it sits in the descriptor.
L2 builds the variant list from captures so that no compiler runs in the game.
A variant that is missing is reported; nothing is compiled on the console.

## 6. Memory map

| Region | Address | Holds |
|---|---|---|
| 32-bit window | `0x2_0000_0000`-`0x3_0000_0000` | Shader code, descriptor heaps, per-frame tables: everything reached through 32-bit pointers |
| General window | from `0x40_0000_0000` | Command buffers, targets, buffers, guest pools |
| PRT aperture | from `0x80_0000_0000`, 128 GiB | Sparse pools. Unbacked reads return 0 |
| AMM window | `0x800_0000_0000`, 512 GiB | Unused, not probed |

- **Slabs** of 2 MiB multiples from direct memory, 8 MiB by default, cut by a two-level segregated fit. Allocations up to 64 KiB have
  slabs of their own; those of a slab's size or near a multiple of 2 MiB get a mapping of their own. 2 MiB is also the unit of the
  page-table pool (16,384 CPU units for the title), so slabs keep that budget predictable. Every map is counted. The low heap is one
  slab, as all 32-bit addresses must share one upper half.
- **`own_bytes`** gives larger allocations a mapping of their own, cut to 64 KiB, that goes back to the system when it is freed. A game
  that streams textures needs it. One race's 259,000 allocations, replayed through the allocator on the PC with 16 MiB slabs, held
  664 MiB on average that nobody used and 1,062 at most; with a limit of 256 KiB 221 and 283, most of it the low heap's fixed 256 MiB. It costs
  two system calls for each such texture and a unit of page tables each. Address space still goes in steps of 2 MiB.
- **`keep_own_bytes`** lets such mappings of 1 MiB and more stay for the next allocation of the same size, up to that many bytes and for
  at most 256 frames or polls. A game's render targets die and come back every frame, some at another address. In a long live run a
  mapping of that size took 3 to 4 ms once memory was cut into many pieces, up to 75 ms a submission. 0 keeps none.
- **A mapping need not be one piece of memory.** After hours of streaming, direct memory is free only in small pieces, and a request for
  16 MiB fails with a gigabyte free. The console's side then builds the mapping from several pieces (`src/platform/pieces.h`), the largest
  first. Only the low heap must be whole. 2 MiB, the most frequent size, is asked for whole first: a whole, aligned page takes no unit of the GPU's page tables.
  In a third Knockout Tour rally of mkw-pit-stop with four players 184 MiB were counted free, the largest piece 1 MiB. While 2 MiB still had to be whole, each such
  request failed after 8 ms, and the game stood still for up to 9 s (`split_2mib`). A submission without memory for its copies asks once (`test_stage_starved`).
- When the game itself finds no memory, its glue calls `pdirect_nvn2_low_memory`: empty slabs go back at once, and for the next 64 submissions images that were
  not used for 40 are dropped, as long as the game's memory still has their texels (`test_low_memory`).
- A port need not wait for that. `pdirect_nvn2_trim_images` drops textures that were unused for so many submissions, the longest unused first and only as many bytes as asked
  for. `pdirect_nvn2_release_idle` lets go of memory in a `PDIRECT_NVN2_MAP_LAZY` pool that nothing looked up during the last few calls and the GPU never wrote; the callback
  `guest_idle` says when the host may pack it or give it back.
- No memory for a sparse image: what was made of it goes back, and the next try is 20 submissions later. No memory for its pages: those blocks read as zero, the system is
  asked once a submission, and after 20 submissions all missing pages are looked up again (`test_sparse_starved`). Its small levels may lie in memory made of several pieces (`sparse_pieces`).
- **A texture without memory reads as 0.** The adapter clears its heap entry. The old entry would go on naming an image that is freed
  later, and one read of unmapped memory ends the program. It tries again 20 submissions later, and idle images go early until then.
- **Fullest slab first.** Of up to 64 free blocks that fit, the one in the fullest slab is taken, so that the others can become empty.
- **Never on the submit path:** allocate, free, map or unmap direct memory. *The NVN2 adapter breaks this rule: it meets a texture
  for the first time while it records. Such a frame makes tens to hundreds of maps, 1 to 4 ms in all.*
- **Retire, then free.** Memory returns to its slab when its fence has passed. Unmapping what the GPU still uses can panic
  the kernel, so `pdirect_mem_retire` is the only way out. `pdirect_mem_poll`, once a frame, does the freeing.
- **Guest textures stay where the game put them.** BC1, BC7 and RGBA8 are read in place through a T#, with the layout
  worked out by addrlib. This needs the bytes to be in the console's tiled layout already: offline conversion,
  not a run-time copy.
- **PRT aperture** costs 0 CPU and 64 GPU page-table units. It replaces the binding part of `vkQueueBindSparse`. Pages show memory
  from the main heap, at several places if wanted. A page with other memory waits for its fence and a poll (`PDIRECT_ERR_BUSY` until then).
- **Commit.** The GPU remembers old translations until direct memory is released, so `pdirect_sparse_commit` ends a batch of binds
  and removing pages does the same before their memory is free. Binds take effect when they are made, not in queue order as in
  Vulkan: a frame in flight may already see a new page. The system can refuse to remove pages or to make the GPU forget them. Then the
  pages keep their memory and addresses, `pdirect_sparse_commit` returns an error, and the next commit or poll tries again.
- **A texture that could not be loaded** for want of memory is read again in a later submission that uses it; a new one shows zeros until
  then. Copies the game asked for are not repeated: they count in `skipped_ops`.
- **Scratch** is one ring, sized when the device opens for the largest shader in the list and never resized while the GPU
  works.
- **AMM** stays a probe. Nobody outside a retail game has used it, and the stall it was meant to remove has been traced to
  GPU work and not to mapping.

## 7. Synchronisation

- **Fence:** one `RELEASE_MEM` at the end of a part, writing a 32-bit label. The CPU polls the label, then sleeps on the
  end-of-pipe event if it has to wait long.
- **Barriers are explicit pairs** (`from`, `to`). Each pair maps to one tested packet sequence that keeps L2 unless the CPU
  or display needs the data. L2 stays valid between render target, texture and compute use of the same memory.
- **Flush, then wait.** A cache-flush event does not wait. Reading a target takes the flush, a label and `WAIT_REG_MEM`.
- **CPU cache flush** of the command buffer is on by default. A probe found no stale word without it (`PDIRECT_NO_CPU_FLUSH` leaves it out).
- **Compute runs on the graphics queue.** Async compute (ACB) took a label and one dispatch from our title
  (step `acb`), but its end label came 7 to 11 ms late, overlap with graphics is not tried, and Mesa disables this chip's compute
  queue as broken. The library does not use it; nothing in M4 needs it.
- **Mesh** is NGG by draws, **task** is compute on the graphics queue. The task shader decides the mesh count on the GPU, so
  the mesh draw takes it from an ordinary indirect draw. The multi-draw mesh packet is rejected by this hardware.
  Each task group writes 32 bytes: the arguments of a draw with one vertex a mesh group, then the size of its grid. One
  `DRAW_INDIRECT_MULTI` draws them all, and its draw number tells the mesh shader which payload is its own. The memory for a task
  draw is the caller's, so there is no ring that can fill up, and one barrier serves any number of task draws.
- **Compute to indirect arguments** needs its own barrier: finish the compute work, write back, then hold the packet
  prefetcher until it is done, because it reads the arguments early.

## 8. Surfaces

- **Layouts are worked out by our own code** (`src/core/surface.c`, about 260 lines), not by addrlib in the runtime as first
  planned. The rules and tables are addrlib's (MIT), reduced to the one configuration this console has. addrlib itself
  stays the referee: `tools/ref` asks it for 1,354 shapes and the tests demand the same answers. Reason: addrlib is C++, needs
  parts of Mesa's build, and would be the largest thing in a library meant to be thin.
- Colour and textures `64KB_R_X`, depth `64KB_Z_X`, video output `64KB_R_X`. There is no special Oberon tiling.
- **HTILE on**, always in the encoding that has room for stencil, and `ZRANGE_PRECISION` follows the clear value: the two halves
  of the work-around for this chip's depth-clear bug. Fast clears are to 0 or 1 only, a whole layer with all its mips.
- **The CPU may not read a compressed depth image** until a draw with `PdirectTargets.expand` has gone over it.
- **RB+ is there.** The shader export unit follows `SX_MRTn_BLEND_OPT`; if it says "no blending", blending is silently off.
  `pdirect_pipeline_pack` sets both registers from the same state.
- **DCC off**, also FMASK and CMASK: no console evidence for DCC, and 4x is exact without them. No VRS.

## 9. Threads

| Thread | Work |
|---|---|
| Game's submit thread | Walk the op log, plan chunks, call `pdirect_submit` |
| Recorders (about 4) | One chunk at a time, no shared writes except an index counter |
| Pump | Suspend point, end-of-pipe events, retiring memory |

Recorders should share one CCX because they share read-mostly state, but **the process is never pinned to one CCX**: that
livelocked the title. Parallel recording already costs
1.5 times more CPU a draw than serial from cache and SMT sharing, so smaller hot data matters more than more threads. Hot
structs are 64-byte aligned and split from cold ones.

## 10. Failure and measurement

- **Breadcrumbs:** in debug builds each pass writes a counter before and after. After a hang, the last value names the pass.
- **A GPU hang stops the work** until a small standalone case reproduces it.
- **Telemetry every frame:** CPU µs a draw, submission CPU, GPU ms a pass, dwords, context rolls, bytes a heap, page-table
  units, GPU idle time. Same names on host and console.
- **Memory events:** `PdirectConfig.mem_event` hears of each mapping, allocation and free with its fence and its caller. After a GPU page
  fault, the last events around its address say who gave back what the GPU still read.
- **Return codes, no asserts,** on anything that depends on data. Debug builds add a PM4 checker that decodes each part
  before it is submitted: packet lengths, register ranges, addresses inside mapped memory.

## 11. Tests on a PC

Every console step also runs on a software GPU on the PC (`src/platform/host_gpu.c`), and so does the console's own image of the probe title. PM4 streams are decoded
by a parser built from Mesa's register database. Layouts, descriptors and texel formats are compared with the answers of addrlib, RADV and Mesa's decoders in
`tests/golden`. The `.agcsh` reader gets 200,000 damaged files. All of it runs with AddressSanitizer and UBSan. `tools/isa_check.py` disassembles compiled shaders
and refuses instructions this chip does not have.

## 12. Decisions

| Decision | Alternative rejected |
|---|---|
| Cut in at the op log; the adapter is a library here, `pdirect_nvn2` | A Vulkan-shaped driver: at most about 40 %. An adapter inside one game's project: every other port would write its own |
| Mesa 26.3.3 NIR + ACO with our own wrapper | LLPC: archived, does not know the chip |
| GFX10.3 code with the GFX10.1 hazard work-arounds on | Code without them: 0 to 7 % smaller, possibly rare corruption |
| Our own descriptor ABI | RADV's: more work on every draw |
| One contiguous command buffer for a part, with padded slots | Chaining: froze a console |
| Compute on the graphics queue; no async compute, AMM or DCC | Building on features nobody has shown working |

// pdirect_nvn2: runs NVN2 op logs (pdirect/nvn2_oplog.h) on pdirect. A library of its own on top of pdirect/pdirect.h, for any game that
// was recompiled from NVN2. docs/architecture.md, "The NVN2 adapter", says who owns what; examples/nvn2_scene.c uses all of it.
// The interface is 0.x: it may still change.
//
// Addresses are the game's ("guest"). The caller says which memory lies behind them, for the CPU and for the GPU, and tells when
// the CPU wrote there. One thread at a time may use a PdirectNvn2.
#pragma once
#include "pdirect/nvn2_oplog.h"
#include "pdirect/pdirect.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PdirectNvn2 PdirectNvn2;

// What a shader was compiled for. The caller keeps one .agcsh for each combination that it is asked for.
typedef struct {
    uint32_t color_format;          // pixel shaders: pdirect-cc's color_format; else 0
    uint32_t instance_rate;         // vertex shaders: mask of the attributes that step once an instance
    uint32_t alpha_func;            // pixel shaders: 0, or the NVN alpha function that kills pixels, against word 0 of buffer 21
    uint32_t cull;                  // vertex shaders: 1 with PdirectNvn2Config.cull and a draw of triangles. pdirect-cc's cull 1; one without it draws the same
} PdirectNvn2Variant;
// Shaders reach everything through tables. Their constant buffers are, by entry of the constant table: 0 driver constants, 1 the
// program's own, 2 the handles of textures and images, 3 to 20 the game's uniform buffers 0 to 17, 21 what the translation adds
// (alpha reference, size of the pass, point size), 22 push constants. Textures and images: pdirect-cc's `heap SLOT OFFSET`. Storage
// buffers: V#s in the resource table.
typedef struct { uint16_t binding; uint8_t slot, written; uint32_t offset; } PdirectNvn2Storage; // the address of storage buffer `binding`
                                    // (resource table) is at byte `offset` of constant buffer `slot`
typedef struct {
    const void *agcsh;              // stays valid until the adapter is closed
    size_t size;
    const void *constants;          // constant buffer 1, copied; may be NULL
    uint32_t constant_bytes;
    const PdirectNvn2Storage *storage; // copied
    uint32_t storage_count;
    // Compute: constant buffer 0 begins with the group counts at 4; its arguments start at byte 16: dwords of push constants, then
    // uniform buffers and storage buffers (16 bytes each), then textures and images (8 bytes each)
    uint8_t cs_push_dwords, cs_uniforms, cs_storages, cs_textures, cs_images;
} PdirectNvn2Shader;

// GPU time between two timestamps (PdirectNvn2Config.time_spans). A timestamp waits for nothing: work that overlaps the end of the span
// before counts from that end on.
enum { PDIRECT_NVN2_SPAN_OTHER = 1,     // barriers, copies and waiting
       PDIRECT_NVN2_SPAN_PASS,          // draws into one set of targets. id: the guest memory of the first of them, w x h: the pass. With time_spans 2 of one program: its serial
       PDIRECT_NVN2_SPAN_COMPUTE,       // one dispatch. id: the program's serial
       PDIRECT_NVN2_SPAN_CLEAR };       // id: 1 colour, 2 depth by drawing, 3 depth by its compression data; w x h: the image
typedef struct { uint8_t kind; uint16_t w, h; uint64_t id, ns; } PdirectNvn2Span;

// Few calls and none for each draw. shader comes once for each program, stage and variant.
typedef struct {
    void *ctx;
    int (*shader)(void *ctx, const PdirectNvn2Prog *prog, int stage, const PdirectNvn2Variant *v, PdirectNvn2Shader *out); // stage: PDIRECT_NVN2_STAGE_*; >0: loaded, <0: stage absent in prog, 0: missing
    void (*guest_read)(void *ctx, uint64_t addr, uint64_t size);   // may be NULL: the adapter or the GPU is about to read this
    void (*guest_written)(void *ctx, uint64_t addr, uint64_t size);   // may be NULL: the GPU will write this
    // May be NULL. With copy_uniforms: these bytes as they were when the submission being recorded was made, for a game that rewrites its
    // uniform buffers before the recording comes to them. NULL: as they are now.
    const void *(*uniform_bytes)(void *ctx, uint64_t addr, uint64_t size);
    void (*guest_watch)(void *ctx, uint64_t addr, uint64_t size);   // may be NULL: a texture was read from there. The caller tells of later CPU writes with pdirect_nvn2_guest_written
    // A report that is no count of samples holds a time. 1: the caller writes it, in the clock that the game measures its frames with
    // (pdirect_nvn2_ended says when the submission ended). 0 or no function: the GPU writes its own clock, which few games expect
    int (*time_report)(void *ctx, uint64_t addr);
    int (*guest_needed)(void *ctx, uint64_t addr, uint64_t size);    // for PDIRECT_NVN2_MAP_LAZY: the GPU will use this, once for each 64 KiB. 0: it cannot
    void (*guest_idle)(void *ctx, uint64_t addr, uint64_t size);   // may be NULL. Undoes guest_needed: see pdirect_nvn2_release_idle
    void (*log)(void *ctx, const char *line);                      // may be NULL
    // May be NULL. Calls work(arg, i) for each i below count, on any threads and in any order, and returns when all are done: for
    // decoding textures, the one thing here that takes long.
    void (*parallel)(void *ctx, void (*work)(void *arg, uint32_t i), void *arg, uint32_t count);
    // May be NULL. For finding faults, and slow: called after the draws into one set of targets, when the GPU has ended them. The
    // images may be read. submission counts from 1.
    void (*passed)(void *ctx, uint32_t submission, const PdirectNvn2OpSetRt *targets, uint32_t draws);
    // May be NULL. As passed, but after every step of PdirectNvn2Config.step: the draws and dispatches so far and the last program.
    void (*stepped)(void *ctx, uint64_t done, const PdirectNvn2OpSetRt *targets, uint64_t program);
    void (*timed)(void *ctx, const PdirectNvn2Span *spans, uint32_t count); // with time_spans, from pdirect_nvn2_finish: all since the last one, in order
} PdirectNvn2Host;

typedef struct {
    uint32_t textures, samplers;    // the largest pool index + 1; 0: 65536 and 4096
    uint32_t parts;                 // pieces the frame's command and table memory is cut into, at most 16; 0: 8
    uint8_t depth_minus_w;          // the game's clip space goes from z = -w to w
    uint8_t no_htile;               // depth without compression data, which pdirect_nvn2_read_image needs: slower
    uint8_t time_spans;             // 1: time each pass and dispatch on the GPU, for PdirectNvn2Host.timed: two timestamps or so for each. 2: split passes by program
    uint8_t keep_l2;                // barriers leave the L2 cache alone unless depth with compression data was drawn: faster
    uint8_t rbplus;                 // PdirectPipelineDesc.rbplus for draws and clears of depth: faster, the same picture
    uint8_t cull;                   // ask for vertex shaders that drop triangles nobody sees (PdirectNvn2Variant.cull)
    uint8_t write_back;             // pitch textures that the GPU wrote go to their storage before the submission's fence: for games whose CPU reads them there
    uint8_t gpu_upload;               // compute shaders put textures from the game's memory in place, and decode ASTC: for games that load textures while they run
    uint8_t astc_bc1;               // with gpu_upload: large ASTC textures without alpha take BC1, half of BC7's memory and a little coarser
    // For games that stream through sparse textures. A page of physical memory that no texture shows any more loses its texels, and its
    // memory here is used again. When 2 MiB or more are mapped in one call and that memory was mapped so before, elsewhere in the same
    // texture, the older place shows nothing: such games never say that they are done with it.
    uint8_t drop_pages;
    // Shaders read uniform buffers as they are when a submission is recorded, from a copy. On the game's own machine the GPU starts at
    // once, and some games write a buffer again soon after submitting, without waiting: later the GPU would find another object's values.
    // What the GPU itself wrote in the last submissions is read in place.
    uint8_t copy_uniforms;
    uint32_t idle_images;           // submissions without use after which a texture that can be read again from the game's memory goes while images take more and more memory; 0: 300. Else 1500
    uint32_t step;                  // for finding what hangs the GPU: wait after every so many draws and dispatches, and name those that did not end
    uint64_t step_from;             // only from this draw or dispatch on
    uint8_t trace_pages;            // time sparse page lookup and preparation, including zeroing and flushing fresh pages
} PdirectNvn2Config;

typedef struct {
    uint64_t ops, draws, dispatches, clears;                    // done
    uint64_t skipped_draws, skipped_dispatches, skipped_ops;    // not done, for a reason that was logged; must stay 0
    uint64_t condition_draws;                                   // not drawn because the game's own condition said so, or for want of vertices or instances
    uint64_t record_ns, resolve_ns, wait_ns;                    // CPU time of submit: without, and in uploads and shader loading; waiting for the GPU, in neither
    uint64_t guest_ns, image_ns, page_ns, keep_ns;              // parts of record_ns: the callback guest_needed, making images, sparse pages, dropping what is no longer used
    uint64_t gpu_ns;                                            // in which the GPU worked on a part of a submission; counted once it is done
    uint64_t gpu_span_ns;                                       // from the start to the end of each submission, with the waiting for parts not yet recorded
    uint64_t pipelines, shaders, images, uploads, upload_bytes, parts, table_bytes, dwords;
    uint64_t uniform_copies, uniform_bytes;                     // copy_uniforms: buffers copied, and their size
    uint64_t vertex_copies, vertex_bytes;                       // attributes at addresses the GPU cannot read, copied to where it can
    uint64_t hash_ns, opaque_ns, upload_ns, untile_ns, shader_ns;   // of resolve_ns, but opaque_ns of image_ns: where the time for what is new goes
    uint64_t hashes, hash_bytes;                                // storage read for hash_ns, whether or not it was uploaded then
    uint64_t part_checks;                                       // textures of which only the parts written since then were read
    uint64_t same_uploads;                                      // written storage that holds what it held before
    uint64_t image_bytes, page_bytes;                           // memory of images, and of the pages of sparse ones
    uint64_t recoded_texels;        // ASTC texels decoded by the GPU
    uint64_t write_backs;           // pitch textures sent to their storage (PdirectNvn2Config.write_back)
    uint64_t alias_images;                                      // images over memory that another image shape uses, too
    uint64_t barriers, l2_drops;                                // full barriers, and those of them that emptied the L2 cache
    uint64_t cull_draws;                                        // with a vertex shader that culls
    uint64_t page_for_ns, page_zero_ns, pages_zeroed;           // trace_pages only. Zero and flush time is included in page_for_ns
    uint64_t trimmed, trimmed_bytes, remade;                    // images that pdirect_nvn2_trim_images dropped, and those of them that were made anew within 2,000 submissions
} PdirectNvn2Stats;

PdirectResult pdirect_nvn2_open(PdirectDevice *d, const PdirectNvn2Config *cfg, const PdirectNvn2Host *host, PdirectNvn2 **out);
void pdirect_nvn2_close(PdirectNvn2 *n);    // waits for the GPU
void pdirect_nvn2_stats(const PdirectNvn2 *n, PdirectNvn2Stats *out);

// ---- memory ----

// [guest, guest + size) lies at cpu and gpu. In steps of 4 KiB. Ranges do not overlap. gpu_only: a pool without CPU access, so
// what its textures hold comes from the GPU and not from this memory, but for packaged ones (has_layout).
// lazy: the GPU has no access to it yet: PdirectNvn2Host.guest_needed gives it, for the parts that are used, when they are first used.
enum { PDIRECT_NVN2_MAP_GPU_ONLY = 1, PDIRECT_NVN2_MAP_LAZY = 2 };
// Where CPU writes matter now: the storage of each texture that was read from there and is still kept. One whose storage was written
// since is left out, guest_watch names it again when it is next used: a game may put other things there and write to them all the time.
// idle: so are those no submission used for longer than that, and those the game released: what is written there needs no report, their
// next use compares the storage with what was read. 0: only those that were written.
void pdirect_nvn2_list_watched(PdirectNvn2 *n, uint32_t idle, void (*each)(void *ctx, uint64_t addr, uint64_t size), void *ctx);
// When the GPU ended the work of a submission of the last 64, in ticks of its 100 MHz clock. Any thread, once the fence is done. 0: not known.
uint64_t pdirect_nvn2_ended(const PdirectNvn2 *n, PdirectFence f);
PdirectResult pdirect_nvn2_map(PdirectNvn2 *n, uint64_t guest, uint64_t size, void *cpu, uint64_t gpu, int how);
void pdirect_nvn2_unmap(PdirectNvn2 *n, uint64_t guest); // the GPU must be done with it
// A virtual pool: its pages of 64 KiB show pages of the memory above. physical 0: nothing.
PdirectResult pdirect_nvn2_map_virtual(PdirectNvn2 *n, uint64_t guest, uint64_t physical, uint64_t size);
void pdirect_nvn2_guest_written(PdirectNvn2 *n, uint64_t guest, uint64_t size); // the CPU wrote here: textures there are read again. Not beside a pdirect_nvn2_submit: collect what other threads report, tell it before the next one

// ---- textures ----

// Calls each for every image there is: its newest texture object, its memory (0 for a sparse one), the format it has here (PdirectFormat),
// submissions since it was last used, and whether its texture was released. For finding out where memory goes.
void pdirect_nvn2_list_images(const PdirectNvn2 *n, void (*each)(void *ctx, const PdirectNvn2Tex *t, uint64_t bytes, uint32_t format, uint32_t idle, int released), void *ctx);

PdirectResult pdirect_nvn2_texture_register(PdirectNvn2 *n, uint32_t index, const PdirectNvn2Tex *t, const PdirectNvn2View *v); // v: may be NULL
PdirectResult pdirect_nvn2_sampler_register(PdirectNvn2 *n, uint32_t index, const PdirectNvn2SampPar *p);
// The game itself has run out of memory: for the next 64 submissions, images that were not used for 40 give theirs back; empty slabs at once.
void pdirect_nvn2_low_memory(PdirectNvn2 *n);
// Drops textures that no submission used for `idle` or more of them, the longest unused first, until `most` bytes are on their way back: free once
// the GPU has ended what uses them and pdirect_mem_poll has run. Only those that can be read again from the game's memory, and no sparse ones. Between
// submissions, also when none come any more. Returns the bytes; *eligible (may be NULL): of all that could have gone.
uint64_t pdirect_nvn2_trim_images(PdirectNvn2 *n, uint32_t idle, uint64_t most, uint64_t *eligible);
// Memory mapped with PDIRECT_NVN2_MAP_LAZY goes back to the host: pages that nothing looked up during the last `epochs` calls (2 to 100) and the
// GPU never wrote, `most` bytes at most. PdirectNvn2Host.guest_idle hears of each in a later call, or in pdirect_nvn2_unmap, when the GPU has
// ended what may use it; until then it must stay. If it is used again, guest_needed is asked again, perhaps before guest_idle was called. Between submissions
// only. The caller waits for the GPU (pdirect_nvn2_finish) before it unmaps. Returns the bytes that left.
typedef struct { uint64_t ready, idle, wrote, tail; } PdirectNvn2Idle;    // bytes: with memory; idle; the GPU wrote; idle but for a pointer without a size
uint64_t pdirect_nvn2_release_idle(PdirectNvn2 *n, uint32_t epochs, uint64_t most, PdirectNvn2Idle *out);
void pdirect_nvn2_texture_release(PdirectNvn2 *n, const PdirectNvn2Tex *t); // the game finalized it: its memory gets another use
// Texels between plain rows and a texture, now: waits for the GPU. row and image: bytes from one row and one slice to the next, 0: packed.
PdirectResult pdirect_nvn2_write_texels(PdirectNvn2 *n, const PdirectNvn2Tex *t, const PdirectNvn2View *v, const PdirectNvn2CopyRegion *r, const void *from, uint64_t row, uint64_t image);
// The same for whole levels in the format the GPU holds them in. ASTC is held as BC7, under 256 x 256 texels as RGBA8. rows: layer after layer, packed.
// PDIRECT_ERR_ARGUMENT: this texture is held in another format.
PdirectResult pdirect_nvn2_write_image(PdirectNvn2 *n, const PdirectNvn2Tex *t, uint8_t format, uint32_t level, uint32_t layer, uint32_t layers, const void *rows, uint64_t bytes);
// One level and layer as the GPU holds it, in PdirectFormat *format, w x h elements; returns the bytes, 0 if it is not there. to NULL: only asks
uint64_t pdirect_nvn2_read_image(PdirectNvn2 *n, const PdirectNvn2Tex *t, uint32_t level, uint32_t layer, void *to, uint64_t size, uint32_t *format, uint32_t *w, uint32_t *h);
void pdirect_nvn2_set_passed(PdirectNvn2 *n, void (*passed)(void *ctx, uint32_t submission, const PdirectNvn2OpSetRt *targets, uint32_t draws)); // between two submissions: PdirectNvn2Host.passed from now on, or NULL. It costs a wait after every pass
// One texel or block of it, up to 16 bytes. Returns its size, 0 if it cannot be read.
uint32_t pdirect_nvn2_read_texel(PdirectNvn2 *n, const PdirectNvn2Tex *t, uint32_t level, uint32_t layer, uint32_t x, uint32_t y, void *to);
// The texels a page of sparse storage shows, in plain rows: 64 KiB of format's elements (128 x 128 of 4 bytes, 256 x 128 of 2, ...).
// sub: which of them, in rows, when the page holds a format that takes more memory here. For loading a capture.
PdirectResult pdirect_nvn2_page_texels(PdirectNvn2 *n, uint64_t physical, uint32_t sub, uint8_t format, const void *rows);

// ---- finding faults ----

// PdirectNvn2Config.step anew, from now on: after every `every` draws and dispatches (0: never), once `from` and until `until` of them are done (0: no end).
// WAIT is what the configuration does: submit, wait for the GPU, start with fresh state. SUBMIT, BARRIER and STATE do only a part of that.
// LEAVE_OUT does not touch the timing: draws from the from-th to the until-th are counted, but not drawn (every: 1).
enum { PDIRECT_NVN2_STEP_WAIT, PDIRECT_NVN2_STEP_SUBMIT, PDIRECT_NVN2_STEP_BARRIER, PDIRECT_NVN2_STEP_STATE, PDIRECT_NVN2_STEP_LEAVE_OUT };
void pdirect_nvn2_set_steps(PdirectNvn2 *n, uint32_t every, uint64_t from, uint64_t until, int how);

// ---- work ----

// Runs op logs, one after another, as one submission. fence: when the GPU has done all of it. The logs are not used after the return.
PdirectResult pdirect_nvn2_submit(PdirectNvn2 *n, const void *const *logs, uint32_t count, PdirectFence *fence);
PdirectResult pdirect_nvn2_present(PdirectNvn2 *n, const PdirectNvn2Tex *t); // pdirect_display_open comes first
PdirectResult pdirect_nvn2_present_part(PdirectNvn2 *n, const PdirectNvn2Tex *t, const uint32_t part[4]); // x, y, width, height of it, over the whole screen; NULL: as above
PdirectResult pdirect_nvn2_finish(PdirectNvn2 *n);                          // waits for the GPU

#ifdef __cplusplus
}
#endif

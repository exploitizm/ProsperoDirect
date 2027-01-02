// What the parts of pdirect_nvn2 share.
#pragma once
#include "pdirect/nvn2.h"
#include "translate.h"

enum { GUEST_PAGE = 65536, STAGES = 8, UNIFORMS = 18, STORAGES = 16, TEXTURES = 128, IMAGES = 32, C0_BYTES = 2048, C24_BYTES = 256,
       HANDLES_BYTES = 0x568, SUPPORT_BYTES = 1408, SLOT_HANDLES = 2, SLOT_UNIFORMS = 3, SLOT_SUPPORT = 21, SLOT_PUSH = 22, SLOTS = 23, TIMES = 64, TIMED_PARTS = 128, TIME_DWORDS = 8, MARKS = 32768, UPDATES = 64,
       READ_PAST = 1 << 20 };                                            // bytes behind a buffer that shaders may read, where its size does not say or does not count

// ---- memory.c ----

typedef struct { uint64_t guest, size, gpu; uint8_t *cpu; uint32_t *written, *part; uint8_t *ready; int gpu_only; uint64_t run_lo, run_hi; uint8_t *used, *wrote; uint64_t tail; uint8_t tail_used; } Range;   // used: the epoch of the last look-up of each page, tail: of all from there on, wrote: by the GPU;   // the count at the last CPU write: written by page, part by 4 KiB. ready: by page, the GPU can use it; NULL: all of it
typedef struct { uint64_t physical, page; uint32_t call; } PageOwner;       // the last large mapping of a physical page: its place (guest >> 16)
// page: guest >> 16; physical: the full address, 4 KiB-aligned (0: unmapped); call: the large mapping it came with, or 0
typedef struct { uint64_t page, physical; uint32_t call; } VirtualPage;
typedef struct {
    Range *range; uint32_t ranges, range_cap;                            // sorted
    VirtualPage *vpage; uint32_t vpages, vpage_cap;                      // open addressing, power of two
    PageOwner *owner; uint32_t owners, owner_cap, calls;                 // the same way
    uint32_t writes;                                                     // counts pdirect_nvn2_guest_written
    uint32_t moves;                                                      // counts mappings of virtual pages
    struct Past { uint64_t page; uint8_t epoch; } past[64];              // see nvn2_used_past
    uint8_t epoch;                                                       // see pdirect_nvn2_release_idle
    struct Leaving { uint64_t guest, size; PdirectFence after; } *leaving; uint32_t leavings, leaving_cap; // no longer looked up; the host hears of it after that fence
    uint32_t changes;                                                    // counts what can change the answer of nvn2_gpu
    uint32_t wrote[4096];                                                // `writes` at the last one, by MiB of address: a quick no
    uint16_t recent[256];                                                // by address: the range that the last look-up there found
} Memory;
const Range *nvn2_range(const Memory *m, uint64_t guest);
uint64_t nvn2_physical(const Memory *m, uint64_t guest);                 // of a virtual address its page's; else guest itself. 0: unmapped
void nvn2_wrote(Memory *m, uint64_t guest, uint64_t size);                 // the GPU writes there: those pages stay
void nvn2_leave(PdirectNvn2 *n, uint64_t guest, uint64_t size);           // tells the host of the pages in there that left and whose fence has passed
void *nvn2_cpu(const Memory *m, uint64_t guest, uint64_t size);          // NULL if not all of it is there in one piece
int nvn2_copy_out(const Memory *m, uint64_t guest, void *to, uint64_t size);   // pieces and holes allowed; holes are 0
void nvn2_copy_in(const Memory *m, uint64_t guest, const void *from, uint64_t size);   // what falls into holes is lost
uint32_t nvn2_last_write(const Memory *m, uint64_t guest, uint64_t size);   // perhaps next to it, on the same pages
uint32_t nvn2_written_parts(const Memory *m, uint64_t guest, uint64_t size, uint32_t seen, uint32_t part, uint32_t from);   // the first part from there on with a write after seen, or the number of parts. Only where nvn2_cpu gives all of it
static inline int nvn2_quiet(const Memory *m, uint64_t guest, uint64_t size, uint32_t seen) {   // 1: surely not written since. Not for virtual addresses
    if (size > 64ull << 20) return 0;
    for (uint64_t b = guest >> 20; b <= (guest + size - 1) >> 20; b++) if (m->wrote[b % 4096] > seen) return 0;
    return 1;
}
int nvn2_written_since(const Memory *m, uint64_t guest, uint64_t size, uint32_t *seen);   // to within 4 KiB. *seen becomes nvn2_last_write

// ---- layout.c: how the game's textures lie in its memory ----

typedef struct { uint8_t bytes, bw, bh; } Block;                         // of a format; bytes 0: unknown
typedef struct { uint64_t offset; uint32_t row_bytes, rows, slices; uint8_t tile_h, tile_d; } Level;   // offset in the layer
Block nvn2_block(int format);
int nvn2_level(const PdirectNvn2TexDesc *d, const PdirectNvn2TexLayout *l, uint32_t level, Level *out);
uint32_t nvn2_layers(const PdirectNvn2TexDesc *d);
int nvn2_is_linear(const PdirectNvn2TexDesc *d);
uint32_t nvn2_linear_stride(const PdirectNvn2TexDesc *d);
void nvn2_untile(const Level *l, uint32_t slice, const uint8_t *from, uint8_t *rows, uint32_t pitch);   // from: the level's first byte
void nvn2_untile_part(const Level *l, uint32_t slice, const uint8_t *from, uint32_t x, uint32_t y, uint32_t bytes, uint32_t count, uint8_t *rows, uint32_t pitch);   // x in bytes, y and count in rows
void nvn2_tile_part(const Level *l, uint32_t slice, uint8_t *to, uint32_t x, uint32_t y, uint32_t bytes, uint32_t count, const uint8_t *rows, uint32_t pitch);   // the other way
uint64_t nvn2_level_bytes(const Level *l);
void nvn2_astc_decode(const uint8_t *blocks, uint32_t w, uint32_t h, uint32_t bw, uint32_t bh, int srgb, uint8_t *rgba);   // astc.c
void nvn2_bc7_encode(const uint8_t *rgba, uint32_t width, uint32_t height, uint8_t *out);
enum { NVN2_ASTC_TABLES = 1280 };                                       // bytes
void nvn2_astc_tables(void *out);
int nvn2_astc_opaque(const uint8_t *blocks, uint64_t bytes, uint32_t bw, uint32_t bh);   // 1: no texel has alpha below 1; 0: nor is there any, all are zeros; -1

// ---- image.c ----

typedef struct { uint64_t addr; uint32_t w, h, d; uint8_t type, levels, samples, bytes, block, zs, sparse, linear, astc, unused[3]; } ImageKey;   // compared and hashed as bytes
typedef struct Page { struct Page *next; uint64_t physical; uint16_t sub, flip; uint8_t kind; uint32_t users, wanted; struct PageChunk *in; uint32_t at; } Page;
typedef struct PageChunk { struct PageChunk *next, **link; PdirectMem mem; uint32_t used, made; Page *spare; } PageChunk; // on the list while it has room
typedef struct {                                                         // a sparse image's levels in the game's pages of 64 KiB
    uint32_t across[PDIRECT_MAX_MIPS], first[PDIRECT_MAX_MIPS + 1], levels, stride;
    uint8_t split_x, split_y;                                            // blocks here for one page there
    Page **want, **shown;                                                // by layer, level and block; NULL: none
    uint32_t block_first[PDIRECT_MAX_MIPS + 1], block_across[PDIRECT_MAX_MIPS];
    PdirectMem own;                                                      // the levels without pages
    uint32_t blocks;                                                     // of a layer, in the game's pages; the own ones follow
    uint8_t lacks;                                                       // a block does not show what it should: there was no memory
} Sparse;
typedef struct Image {
    ImageKey key;
    // What every use looks at comes first: each draw does so for each of its textures.
    struct Image *next;                                                  // with the same hash
    uint64_t serial;                                                     // 0: this image is gone, the memory waits for another
    uint64_t stored, stored_bytes;                                       // tex.mem, tex.L.size
    uint32_t seen_write, checked;                                        // last CPU write it holds; submission of the last check
    uint8_t bytes;                                                       // of an element here: key.bytes, but BC1's 8 for an ASTC texture without alpha
    uint8_t mirrored, htile_fresh, htile_cleared, released, gpu_wrote, dead, told, back, asleep, direct, unwatched, doubt; uint32_t place, slept_moves, trim_idle;   // direct: no virtual address; gpu_wrote: since the last upload; back: in PdirectNvn2.back; unwatched: see pdirect_nvn2_list_watched
    uint8_t tries; uint32_t lost_at;                                     // how often in a row texels of its storage did not arrive; the submission of the last time
    PdirectNvn2Tex tex;                                                  // the newest texture object
    PdirectSurface s;
    PdirectMem mem;
    uint64_t gpu;
    Sparse *sparse;
    float clear_depth;
    uint32_t wrote;                                                      // the submission in which the GPU last wrote it
    uint64_t contents;                                                   // of its storage when it was loaded (0: not kept)
    uint64_t *parts, part_bytes;                                         // the same for each 16 KiB of these, as of seen_write; NULL: not known
    uint32_t slept;                                                      // submission in which it last let go of pages
} Image;
typedef struct { Image *image; uint64_t serial; uint32_t checked; uint8_t used, has_view, bad, fresh; PdirectNvn2Tex t; PdirectNvn2View v; } TextureSlot; // serial: of that image

// ---- draw.c, exec.c ----

typedef struct {                                                         // one compiled shader of one program
    uint64_t serial; int stage; PdirectNvn2Variant v;
    int ok, absent;
    PdirectShaderCode code;
    uint32_t id, slots, table_bytes, storage_bytes, input_mask;          // slots: mask of the constant buffers it reads
    struct NvnHandle { uint32_t offset; uint8_t slot, image; } *handle; uint32_t handles, handle_bytes;   // sorted by nothing; bytes: of buffer 2
    uint64_t handle_mask[2];                                             // the handles of buffer 2 that it reads, by offset / 8
    uint32_t pointed;                                                    // mask of the uniform buffers it takes storage addresses or handles from
    struct NvnStorage { uint32_t at, offset; uint8_t slot, written; } *storage; uint32_t storages;
    PdirectMem constants; uint32_t constant_bytes;
    uint8_t cs_push, cs_uniforms, cs_storages, cs_textures, cs_images, cs_packed;   // as in PdirectNvn2Shader; packed: any of them
    PdirectPipeline *compute;                                            // of compute and task shaders
} Shader;

typedef struct {                                                         // what a packed pipeline depends on; compared as bytes
    uint32_t vs, ps;
    PdirectNvn2BlendSt blend[8];
    PdirectNvn2MsSt ms; uint8_t present, prim;
    PdirectNvn2DsSt ds;
    PdirectNvn2ColorSt color; PdirectNvn2ChmaskSt mask;
    PdirectNvn2PolySt poly;
    uint8_t targets, restart, clamp, pad;
} PipeKey;
typedef struct Pipe { PipeKey key; int ok; const Shader *vs, *ps; struct Pipe *next; PdirectPipeline p; } Pipe; // next: the one bound after it last time

typedef struct { uint64_t addr, size, gpu, left; } Buffer;               // gpu 0: nothing there
typedef struct { uint64_t t[TEXTURES], i[IMAGES]; } Handles;

enum { FENCES = 128 };
enum { D_PROGRAM = 1, D_RT = 2, D_TARGETS = 4, D_VIEWPORT = 8, D_SCISSOR = 16, D_STENCIL = 32, D_BIAS = 64, D_BLEND_COLOR = 128, D_VERTEX = 256,
       D_STATE = 512, D_LAYOUT = 1024, D_ALL = 2047 };                                    // D_RT: find the images; D_TARGETS: only tell the GPU
typedef struct {                                                         // a queue's state
    PipeKey key;                                                         // vs, ps, present, targets, prim, restart: at the draw
    PdirectNvn2Prog prog[STAGES]; uint8_t has_prog[STAGES];
    PdirectNvn2OpSetRt rt;
    PdirectNvn2Tex rt_tex[9];
    Image *rt_image[9];
    PdirectTargets pass;
    uint32_t pass_w, pass_h, color_format, restart_index;
    int restart_on;
    float viewport[4]; int has_viewport;
    int32_t scissor[4]; int has_scissor;
    float depth_range[2], bias[3], blend_color[4], alpha_ref, point_size;
    PdirectStencilRef stencil[2];
    PdirectNvn2VaSt vattr[16]; PdirectNvn2VsSt vstream[16]; Buffer vbuf[16];
    Buffer ubo[STAGES][UNIFORMS], ssbo[STAGES][STORAGES];
    Handles handle[STAGES];
    uint8_t push[STAGES][C24_BYTES];
    int render_off, discard;
    int64_t copy_stride;                                                 // bytes from row to row in copies with a buffer; 0: no gaps
} State;
typedef struct { uint64_t id; State s; } Queue;

typedef struct { Image *im; uint64_t blocks; uint32_t rgba, slice, x, y, w, h; uint8_t bw, bh, srgb, level; } Recode;   // recode.c: rgba in texels. bw 0: rows as the image has them, not ASTC

struct PdirectNvn2 {
    PdirectDevice *d;
    PdirectNvn2Config cfg;
    PdirectNvn2Host host;
    PdirectNvn2Stats st;
    Memory mem;
    Image **image; uint32_t images, image_cap;                           // by hash
    Page **page; uint32_t pages, page_cap;
    struct Placed { uint64_t lo, hi; Image *image; uint32_t dead; } *placed; uint32_t places, place_cap;   // images whose texels only the GPU makes, and where they lie
    uint32_t leaving;                                       // pages to use again; blocks whose page goes at the next commit
    uint64_t *opaque;
    PageChunk *page_chunk;
    uint64_t page_made[8192];                                            // a page on its way in
    Image **sparse; uint32_t sparses;
    struct { Image *image; uint32_t block; } *moved; uint32_t moves, move_cap; int untold;      // untold: sparse pages came or went, and the GPU does not know
    TextureSlot *slot;
    uint64_t *slot_ok;                                                   // submission << 32 | generation of the last good check, apart from the large slots
    PdirectMem heap_t, heap_s;
    PdirectFence fence_of[128];                                          // FENCES: of the last submissions, by number
    uint32_t generation;                                                 // counts the images that went
    Image *image_spare; uint64_t serials;
    Image *dozing; uint64_t doze_page;                                   // the sparse image that lets go of its pages, a few at a time
    uint32_t submission;
    struct { uint64_t addr, gpu; uint32_t bytes, frame; } *uniform;      // copy_uniforms: UNIFORM_COPIES of them, by address
    struct { uint32_t written, copied; } *uniform_page;                  // UNIFORM_PAGES, by 4 KiB of guest memory: the submission that last wrote there, the frame of a copy
    uint16_t uniform_live[4096]; uint32_t uniform_lives, uniform_frame;  // the copies of that frame
    uint32_t frame_begun;
    struct { uint64_t lo, hi; const uint8_t *data; } update[UPDATES];    // the submission's newest UPDATE_UBs: the GPU has not run them yet
    uint32_t updates;
    PdirectFence last;
    PdirectShaderCode full_vs, clear_ps, copy_ps, no_ps;
    Shader **shader; uint32_t shaders, shader_cap;
    Pipe **pipe; uint32_t pipes, pipe_cap; Pipe *last_pipe;               // last_pipe: bound last, in this part or before
    Shader *shader_hint[256]; Pipe *pipe_hint[1024];                     // the last one found with those low bits
    uint32_t resolved;                                                   // Memory.changes at the last resolve_all
    struct { uint32_t key; PdirectPipeline p; } clear_pipe[8]; uint32_t clear_pipes;
    PdirectPipeline copy_pipe; int has_copy_pipe;
    PdirectShaderCode scale_ps; PdirectPipeline scale_pipe; int has_scale_pipe;
    // What the submission still reads for the first time, all hashed at once (nvn2_look_ahead).
    struct Ahead { uint64_t mem, bytes, sum, *parts; uint32_t writes; uint8_t test, alpha, any; } *ahead; uint32_t aheads, hashed, looked; uint32_t *ahead_slot;
    const void *const *logs; uint32_t log_left; const void *op_at, *op_back[8]; int op_depth;   // where the recording is: op_back: after the calls under way
    uint32_t swept;                                                      // the bucket whose old images go next
    uint32_t sparse_failed, page_failed; uint8_t lacking;                // submissions: no memory for a sparse image, for a page; lacking: some image lacks one
    struct Gone { uint64_t addr; uint32_t at; } gone[1024];              // images that pdirect_nvn2_trim_images dropped
    uint64_t starved_bytes; uint32_t starved;                            // the smallest image there was no memory for lately, and the submission when that was; 0: none
    uint64_t image_low; uint32_t grew;                                   // bytes of images at the least since they last grew much; the submission when they did
    struct { PdirectShaderCode code; PdirectPipeline p; int ok; } copy[3]; // copy.c
    Image **back; uint32_t backs, back_cap;                              // images whose storage gets their texels when the submission ends
    PdirectMem quads;                                                    // indices that make triangles of quads
    PdirectMem loan[1024]; uint32_t loans;                               // memory of the part being recorded: goes back after it
    uint8_t *scratch[4]; uint64_t scratch_size[4];
    // recode.c
    struct Untile *later; uint32_t laters, later_cap;                    // pieces of textures that still lie as the game has them
    PdirectMem stage[256]; uint32_t stages, stage_failed; uint64_t stage_used, stage_refused;   // what the CPU hands over to the GPU's copies; the submission after one without memory for it, and how much that was
    struct { PdirectShaderCode code; PdirectPipeline p; } recode[3]; int recode_state;
    PdirectMem rgba, astc_tables; Recode *job; uint32_t jobs, job_cap;
    Queue *queue[8]; uint32_t queues; State *s;
    struct { uint64_t addr; int unknown; } report[64]; uint32_t reports; // the counters the GPU last wrote
    // recording
    PdirectFrame frame; PdirectCmd *c; uint32_t part, parts;
    PdirectResult error;
    uint64_t step_draws, step_until; int step_how;
    uint64_t pass_from;                                                  // draws when the pass began, for PdirectNvn2Host.passed
    uint64_t waited_ns;
    uint32_t times_fence[TIMES];                                         // of each of these:
    PdirectMem times; uint32_t timed, times_read;                        // start and end of submissions, TIMES of them, then of each part of them
    uint32_t timing, part_times[TIMES]; uint64_t busy_until;             // timing: 1 + the one being recorded. How many parts each has, and when the GPU ended the last one read
    PdirectMem marks; PdirectNvn2Span *mark; uint32_t marked;            // time_spans: where each span begins; kind 0: a submission ends
    int worked;                                                          // something was recorded since the last barrier, perhaps in an earlier part
    int presenting;                                                      // no spans now
    int drop_l2;                                                         // the next barrier must empty the L2 cache: see nvn2_barrier
    int kept_l2;                                                         // an earlier barrier left data in it
    int whole;                                                           // a draw is under way whose memory goes with this part: it may not end
    uint32_t wait_ms;                                                    // how long the GPU may take before it counts as hung
    uint32_t ubo_moved[STAGES];                                          // uniform buffers bound since the stage's pointers were read
    uint32_t dirty, dirty_slots[STAGES];
    uint8_t handles_dirty[STAGES], storage_dirty[STAGES];
    const Shader *bound[3];                                              // by PdirectStage
    const Pipe *bound_pipe;
    uint32_t c0_instance; int c0_fresh, support_fresh;
    uint64_t c0_gpu, support_gpu, push_gpu[STAGES], handles_gpu[STAGES];
    uint64_t handles_mask[STAGES][2]; uint32_t handles_size[STAGES];     // what is in the last table of handles
    // Slot i means the same to all shaders of a stage, but for the constants of each: entries stay until something changes them,
    // and a table until one of its entries does.
    uint32_t entry[STAGES][32 * 4]; uint64_t table_at[STAGES]; uint32_t table_size[STAGES];
    uint64_t logged[64]; uint32_t log_count;
};

// The GPU will use `need` bytes from here on. left: bytes to the end of what it can use there, maybe less than need. 0: not there
uint64_t nvn2_gpu(PdirectNvn2 *n, uint64_t guest, uint64_t need, uint64_t *left);
int nvn2_room(PdirectNvn2 *n, uint32_t dwords, uint32_t table_bytes);    // else the next part begins, or with whole nothing fits. 0: recording has failed
void nvn2_barrier(PdirectNvn2 *n);                                       // everything before is done and seen by everything after
void nvn2_span(PdirectNvn2 *n, int kind, uint32_t w, uint32_t h, uint64_t id); // a span begins, unless it goes on. Only if n->mark
void nvn2_span_pass(PdirectNvn2 *n);
void nvn2_forget(PdirectNvn2 *n);                                        // the GPU's registers hold nothing of ours
void nvn2_state_defaults(State *s);
void nvn2_used_past(PdirectNvn2 *n, const Buffer *b);                    // what a shader may read behind it counts as used, too
void nvn2_resolve_buffer(PdirectNvn2 *n, Buffer *b);
void *nvn2_table(PdirectNvn2 *n, uint32_t bytes, uint32_t align, uint64_t *gpu); // in the part's table memory
void nvn2_draw(PdirectNvn2 *n, const PdirectNvn2OpDraw *d);
void nvn2_draw_indexed(PdirectNvn2 *n, const PdirectNvn2OpDrawIdx *d);
void nvn2_draw_indirect(PdirectNvn2 *n, const PdirectNvn2OpDrawIdxInd *d);
void nvn2_draw_mesh(PdirectNvn2 *n, const PdirectNvn2OpDrawMesh *d);
void nvn2_dispatch(PdirectNvn2 *n, const PdirectNvn2OpDispatch *d, uint64_t indirect);
void nvn2_clear_color(PdirectNvn2 *n, const PdirectNvn2OpClearColor *c);
void nvn2_copy_buffer_image(PdirectNvn2 *n, const PdirectNvn2OpCopyB2t *c, int to_image); // copy.c
void nvn2_copy_images(PdirectNvn2 *n, const PdirectNvn2OpCopyT2t *c);
void nvn2_write_back(PdirectNvn2 *n);
void nvn2_copies_close(PdirectNvn2 *n);
int nvn2_copy_rows(PdirectNvn2 *n, Image *im, uint32_t level, uint32_t slice, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint64_t gpu); // rows without gaps; x to h in texels
// What the CPU wrote, before the GPU reads it. Its caches answer the GPU (docs/hardware-findings.md, P1.3): then only the order of writes matters.
static inline void nvn2_flush(const PdirectNvn2 *n, const PdirectMem *m) {
    if (n->d->cfg.flags & PDIRECT_NO_CPU_FLUSH) __atomic_thread_fence(__ATOMIC_SEQ_CST);
    else pdirect_mem_flush(m);
}
void *nvn2_stage(PdirectNvn2 *n, uint64_t bytes, uint64_t *gpu);         // recode.c: memory for one copy, until the GPU has read it
void nvn2_stage_sent(PdirectNvn2 *n, PdirectFence f);
int nvn2_recodes(PdirectNvn2 *n, const Image *im, const PdirectNvn2FormatMap *f);    // the GPU can decode ASTC for this image, now
int nvn2_takes_rows(PdirectNvn2 *n, const Image *im, const PdirectNvn2FormatMap *f, const Block *b); // or put rows of the game's format, b, into it as they are
int nvn2_recode(PdirectNvn2 *n, Image *im, uint32_t level, uint32_t slice, uint32_t x, uint32_t y, uint32_t w, uint32_t h, const Block *b, int srgb, uint64_t blocks); // texels; srgb -1: not ASTC, rows as nvn2_takes_rows says; 0: it cannot
uint8_t nvn2_format(const Image *im, int format);                         // as what an image is seen through a texture of this format of the game's: textures of several share one
static inline uint64_t nvn2_extent(const Buffer *b) { return b->size && b->size < b->left ? b->size : b->left; }   // size 0: all that is there
uint64_t nvn2_uniforms(PdirectNvn2 *n, const Buffer *b, uint32_t bytes, uint32_t spare); // where shaders read them; spare: table memory to leave
void nvn2_gpu_writes(PdirectNvn2 *n, uint64_t guest, uint64_t size);
void nvn2_updated(PdirectNvn2 *n, uint64_t guest, uint64_t size, const void *data);
void nvn2_read_uniform(PdirectNvn2 *n, const Buffer *b, uint32_t offset, void *to, uint32_t size); // as a shader finds it at this point of the submission
int nvn2_zero_later(PdirectNvn2 *n, Image *im);                         // a new image starts as zeros, written by the GPU; 0: it cannot
void nvn2_forget_jobs(PdirectNvn2 *n, const Image *im);
void nvn2_recode_flush(PdirectNvn2 *n);                                  // before work that may read or write such an image. May begin a new part, and always takes the pipeline away
void nvn2_recode_close(PdirectNvn2 *n);
void nvn2_clear_depth(PdirectNvn2 *n, const PdirectNvn2OpClearDs *c);
PdirectResult nvn2_draws_open(PdirectNvn2 *n);
void nvn2_draws_close(PdirectNvn2 *n);

void nvn2_log(PdirectNvn2 *n, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
void nvn2_log_once(PdirectNvn2 *n, uint64_t key, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
void *nvn2_scratch(PdirectNvn2 *n, int which, uint64_t size);
uint64_t nvn2_now(void);

Image *nvn2_image(PdirectNvn2 *n, const PdirectNvn2Tex *t);              // made if need be, its content fresh; NULL if it cannot be
int nvn2_is_mirrored(const PdirectNvn2 *n, const PdirectNvn2Tex *t, const PdirectNvn2FormatMap *f); // the CPU provides its texels in guest memory
Image *nvn2_find_image(PdirectNvn2 *n, const PdirectNvn2Tex *t);
void nvn2_image_gpu_wrote(PdirectNvn2 *n, Image *i);
// Texels of the game's memory as rows of what the image `like` holds, valid until the next call; x, y, w, h in texels. NULL: cannot be had.
// from: one level of one slice as the game has it in rows of `pitch` bytes, or NULL for the texture's own storage.
int nvn2_blocks(PdirectNvn2 *n, const PdirectNvn2Tex *t, uint32_t level, uint32_t slice, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint8_t *rows, uint64_t gpu); // the same, but in the game's format, without gaps. gpu: of rows in staging memory: filled by nvn2_untile_later
void nvn2_untile_later(PdirectNvn2 *n);                                 // before a part is submitted: what nvn2_blocks put off, on all threads
const uint8_t *nvn2_rows(PdirectNvn2 *n, const PdirectNvn2Tex *t, const Image *like, uint32_t level, uint32_t slice, uint32_t x, uint32_t y, uint32_t w, uint32_t h, const uint8_t *from, uint32_t *pitch);
int nvn2_use_handle(PdirectNvn2 *n, uint64_t handle, int image);         // the heap entries are ready; 0: they read nothing
PdirectResult nvn2_images_open(PdirectNvn2 *n);
void nvn2_images_close(PdirectNvn2 *n);
void nvn2_images_unmap(PdirectNvn2 *n, uint64_t guest, uint64_t size);  // frees the images there; the GPU is done with them
void nvn2_images_sweep(PdirectNvn2 *n);                                 // frees some of the images that were released long ago
void nvn2_image_lost(PdirectNvn2 *n, Image *im);                         // texels of its storage did not reach it: read it again in a later submission
void nvn2_sparse_commit(PdirectNvn2 *n);                                 // before the work that reads the pages is submitted
int nvn2_elsewhere(PdirectNvn2 *n, uint64_t guest, uint64_t lo, uint64_t hi); // the memory shown at guest was mapped later outside of lo to hi
void nvn2_leave_older(PdirectNvn2 *n, uint64_t guest, uint64_t size);    // of a sparse image that is new: only the last large mapping of a page counts
int nvn2_same_sparse(const PdirectNvn2 *n, uint64_t a, uint64_t b);       // both lie in one sparse image
void nvn2_sparse_moved(PdirectNvn2 *n, uint64_t guest, uint64_t size);   // after pdirect_nvn2_map_virtual

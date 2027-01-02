// ProsperoDirect, prefix pdirect: record PM4 in place in GPU memory and submit it. docs/architecture.md has the design, examples/ the usage.
//
// The caller owns every struct here; nothing allocates behind its back. Calls return PDIRECT_OK or a reason, and recording
// calls keep the first error in the chunk, which pdirect_submit then returns. One PdirectCmd belongs to one thread.
#pragma once
#include "pdirect/agcsh.h"
#include "pdirect/surface.h"

#ifdef __cplusplus
extern "C" {
#endif

// 0.x: the interface may change with every minor version.
#define PDIRECT_VERSION "0.1.0"
#define PDIRECT_VERSION_NUMBER 0x000100u // 0xMMmmpp

typedef enum {
    PDIRECT_OK, PDIRECT_ERR_PLATFORM, PDIRECT_ERR_MEMORY, PDIRECT_ERR_ARGUMENT, PDIRECT_ERR_SHADER, PDIRECT_ERR_CHUNK_FULL,
    PDIRECT_ERR_TABLE_FULL, PDIRECT_ERR_STREAM, PDIRECT_ERR_TIMEOUT, PDIRECT_ERR_BUSY, PDIRECT_ERR_COUNT_,
} PdirectResult;
const char *pdirect_result_name(PdirectResult r);

// ---- device and memory ----

enum {
    PDIRECT_CHECK = 1u << 0,        // decode and check every part before it is submitted
    PDIRECT_NO_CPU_FLUSH = 1u << 1, // do not flush what the CPU wrote from its cache: commands, tables, and in pdirect_nvn2 texels (probe P1.3)
    PDIRECT_NO_SUSPEND = 1u << 2,   // never call the suspend point (probe P1.4)
    PDIRECT_SUSPEND_INLINE = 1u << 3, // call it on the submitting thread instead of the pump thread
};
enum { PDIRECT_KNOWN_GROUPS = 40 };           // of 8 registers each (src/core/cmd.c)
enum { PDIRECT_MAX_CHUNKS = 64, PDIRECT_MAX_FRAMES = 16, PDIRECT_PART_DWORDS_MAX = 1 << 19, PDIRECT_DISPLAY_BUFFERS = 3 };

// For finding out who freed what the GPU still read: after a GPU page fault, the last PDIRECT_MEM_UNMAPPED around its address, and the last
// PDIRECT_MEM_RETIRED before that.
typedef enum { PDIRECT_MEM_MAPPED, PDIRECT_MEM_UNMAPPED, PDIRECT_MEM_ALLOCATED, PDIRECT_MEM_RETIRED } PdirectMemWhat;
typedef struct {
    uint64_t gpu, size;
    const void *caller;             // of pdirect_mem_alloc or pdirect_mem_retire; NULL for the first two
    uint32_t what, fence;           // a PdirectMemWhat; the fence it waits for, for the first two the last one that was reached
} PdirectMemEvent;

typedef struct {
    uint32_t flags;
    uint32_t frames;                // in flight, 1 to PDIRECT_MAX_FRAMES
    uint32_t frame_dwords;          // command words one frame may use, over all parts
    uint32_t frame_table_bytes;     // descriptor tables and other per-frame data
    // The memory for both. 0: every frame has its whole share. Less, but at least one frame's: a ring, from which a frame keeps only what
    // it used, for ports that submit often and mostly little. Then up to `frames` are in flight as long as there is room.
    uint32_t ring_dwords, ring_table_bytes;
    uint64_t low_bytes;             // the low heap: one piece, mapped at once
    uint64_t main_bytes;            // the most the main heap may map, which it does as it needs; 0: no limit
    uint64_t slab_bytes;            // what it maps at a time, a multiple of 2 MiB; 0: 8 MiB
    uint64_t own_bytes;             // main memory of at least this size gets a mapping of its own, in steps of 64 KiB, and goes back to the
                                    // system when it is freed: no holes, one or two system calls more. 0: only from slab_bytes on
    uint64_t keep_own_bytes;        // of those of 1 MiB and more, how much stays mapped for the next one of the same size, for up to 256 frames
                                    // or polls: for ports whose render targets come and go every frame. 0: none
    uint64_t sparse_bytes;          // address space for sparse ranges, up to 128 GiB; costs 1 MiB of tables for 4 GiB. 0: none
    uint32_t max_blocks;            // allocations and gaps between them, at most; 0: 65536
    // Scratch memory for shaders that spill: what one wave gets, at least what the greediest shader needs, and how many
    // waves can hold some at once (32 to 4095; others wait). Main heap: 2 x bytes x waves, for graphics and for compute.
    uint32_t scratch_wave_bytes, scratch_waves;
    void (*mem_event)(void *ctx, const PdirectMemEvent *e); // not of the sparse pages; on the thread that causes it, and must not call pdirect. NULL: none
    void *mem_ctx;
} PdirectConfig;

typedef struct { uint8_t *cpu; uint64_t gpu, size; } PdirectMem;
typedef enum { PDIRECT_HEAP_LOW, PDIRECT_HEAP_MAIN, PDIRECT_HEAP_COUNT_ } PdirectHeapId; // LOW: reachable by 32-bit pointers

typedef struct { uint32_t value; } PdirectFence;

typedef struct {
    uint64_t submits, dwords, submit_ns, flush_ns, suspend_calls, suspend_ns, wait_ns;   // wait: pdirect_frame_begin, for the GPU
    uint32_t draws, checks;
    uint64_t kernel_calls, kernel_ns;   // mapping and unmapping memory; none of them from pdirect_submit
} PdirectStats;

typedef struct {
    uint64_t mapped_bytes, live_bytes, retired_bytes, free_bytes;   // retired: waiting for a fence
    uint64_t held_unused_bytes;     // mapped, but neither live nor retired
    uint64_t peak_mapped_bytes, peak_live_bytes, largest_free_block;
    uint32_t slab_count, empty_slab_count, dedicated_count;         // dedicated: mappings that hold one large allocation
    uint32_t live_allocs, retired_count, cpu_pt_units, peak_cpu_pt_units;   // a title has 16384 units of 2 MiB
    uint64_t kernel_map_calls, kernel_unmap_calls, submit_kernel_calls;     // the last: on any thread during a pdirect_submit; submitting itself makes none
    uint64_t alloc_count, retire_count, reclaim_count;
    double held_unused_pct;
} PdirectMemStats;
typedef struct {
    uint32_t ranges, pages, leaving_pages, peak_pages;              // pages of 64 KiB; leaving: waiting for a fence
    uint32_t pt_units, peak_pt_units;                               // 2 MiB of addresses with at least one page
    uint64_t map_calls, unmap_calls, returned_pages, commits;       // returned: bound again before they were gone
} PdirectSparseStats;

typedef struct {
    PdirectConfig cfg;
    struct Mem *mem;
    struct Sparse *sparse;
    PdirectMem mem_state;           // their tables
    uint64_t mem_state_phys;
    uint32_t mem_lock;
    PdirectMem frame_words, frame_tables, frame_labels, sync; // sync: fence, breadcrumbs, where graphics scratch is
    PdirectMem scratch[2];          // graphics, compute
    uint32_t scratch_size;          // SPI_TMPRING_SIZE, COMPUTE_TMPRING_SIZE
    uint32_t address32_hi, submitted, frame_count;
    PdirectFence frame_fence[PDIRECT_MAX_FRAMES];
    struct { uint64_t word, word_end, table, table_end; } frame_range[PDIRECT_MAX_FRAMES]; // of the rings, once submitted
    uint64_t word_at, table_at;     // where the next frame may start
    uint32_t display_width, display_height;
    PdirectSurface display_surface; // BGRA8, what pdirect_display_acquire's memory holds
    PdirectMem display[PDIRECT_DISPLAY_BUFFERS];
    uint64_t flips;
    uint8_t rbplus;                 // a pipeline with rbplus was made: others must undo what it leaves
    char error[160];                // what PDIRECT_ERR_PLATFORM or PDIRECT_ERR_STREAM was about
    PdirectStats stats;
} PdirectDevice;

PdirectResult pdirect_open(PdirectDevice *d, const PdirectConfig *cfg);
void pdirect_close(PdirectDevice *d); // waits for the GPU first; if the GPU does not finish, leaves the memory mapped

// Memory: any thread. Allocating and polling may map or unmap memory in the kernel, so do neither where time is short.
// What the GPU may still use goes back with pdirect_mem_retire and is free once `after` has passed and pdirect_mem_poll has run.
PdirectResult pdirect_mem_alloc(PdirectDevice *d, PdirectHeapId heap, uint64_t size, uint32_t align, PdirectMem *out);
PdirectResult pdirect_mem_retire(PdirectDevice *d, const PdirectMem *m, PdirectFence after);
void pdirect_mem_poll(PdirectDevice *d); // once a frame
void pdirect_mem_trim(PdirectDevice *d); // also gives empty slabs back to the system, as between two levels
void pdirect_mem_stats(PdirectDevice *d, PdirectHeapId heap, PdirectMemStats *out); // PDIRECT_HEAP_COUNT_: both heaps
void pdirect_mem_flush(const PdirectMem *m); // after the CPU wrote what the GPU will read; commands, tables and shaders do it themselves

// Sparse ranges: addresses at which pages of 64 KiB come and go. A read of a missing page gives 0, a write to it is lost.
// A page shows memory from the main heap; several may show the same. It stays until `after` has passed, and only then can other
// memory take its place: until pdirect_mem_poll has seen that fence, binding there gives PDIRECT_ERR_BUSY. Memory cannot be
// retired while a page shows it: unbind first, with any fence.
// After binding, and before submitting work that looks at the new pages, call pdirect_sparse_commit once for all of them: the GPU may
// remember that a page was missing. Work already submitted sees them or does not.
PdirectResult pdirect_sparse_create(PdirectDevice *d, uint64_t size, uint64_t *gpu);
PdirectResult pdirect_sparse_destroy(PdirectDevice *d, uint64_t gpu, PdirectFence after);
PdirectResult pdirect_sparse_bind(PdirectDevice *d, uint64_t gpu, uint64_t size, const PdirectMem *from, uint64_t at);
PdirectResult pdirect_sparse_commit(PdirectDevice *d);
PdirectResult pdirect_sparse_unbind(PdirectDevice *d, uint64_t gpu, uint64_t size, PdirectFence after);
void pdirect_sparse_stats(PdirectDevice *d, PdirectSparseStats *out);

// ---- shaders and pipelines ----

typedef struct { PdirectShader info; uint64_t code; PdirectMem mem; } PdirectShaderCode; // info points into the caller's file; mem: to retire it
PdirectResult pdirect_shader_load(PdirectDevice *d, const void *agcsh, size_t size, PdirectShaderCode *out);

typedef enum { PDIRECT_CMP_NEVER, PDIRECT_CMP_LESS, PDIRECT_CMP_EQUAL, PDIRECT_CMP_LEQUAL, PDIRECT_CMP_GREATER, PDIRECT_CMP_NOT_EQUAL,
               PDIRECT_CMP_GEQUAL, PDIRECT_CMP_ALWAYS } PdirectCompare;
typedef enum { PDIRECT_ST_KEEP = 0, PDIRECT_ST_ZERO = 1, PDIRECT_ST_REPLACE = 3, PDIRECT_ST_INC_CLAMP = 5, PDIRECT_ST_DEC_CLAMP = 6, PDIRECT_ST_INVERT = 7,
               PDIRECT_ST_INC_WRAP = 8, PDIRECT_ST_DEC_WRAP = 9 } PdirectStencilOp;
typedef struct { uint8_t compare, fail, depth_fail, pass; } PdirectStencilFace; // PdirectCompare, PdirectStencilOp
typedef enum {                      // the second half of each pair is one minus the first
    PDIRECT_BF_ZERO, PDIRECT_BF_ONE, PDIRECT_BF_SRC_COLOR, PDIRECT_BF_INV_SRC_COLOR, PDIRECT_BF_SRC_ALPHA, PDIRECT_BF_INV_SRC_ALPHA, PDIRECT_BF_DST_ALPHA,
    PDIRECT_BF_INV_DST_ALPHA, PDIRECT_BF_DST_COLOR, PDIRECT_BF_INV_DST_COLOR, PDIRECT_BF_SRC_ALPHA_SATURATE, PDIRECT_BF_CONST_COLOR = 13,
    PDIRECT_BF_INV_CONST_COLOR, PDIRECT_BF_SRC1_COLOR, PDIRECT_BF_INV_SRC1_COLOR, PDIRECT_BF_SRC1_ALPHA, PDIRECT_BF_INV_SRC1_ALPHA,
    PDIRECT_BF_CONST_ALPHA, PDIRECT_BF_INV_CONST_ALPHA,
} PdirectBlendFactor;
typedef enum { PDIRECT_BO_ADD, PDIRECT_BO_SUBTRACT, PDIRECT_BO_MIN, PDIRECT_BO_MAX, PDIRECT_BO_REV_SUBTRACT } PdirectBlendOp;
typedef struct {
    uint8_t enable, src, dst, op, src_alpha, dst_alpha, op_alpha;   // PdirectBlendFactor, PdirectBlendOp
    uint8_t no_write;               // mask of components NOT written: 1 red, 2 green, 4 blue, 8 alpha
} PdirectBlend;
typedef enum { PDIRECT_TRIANGLES, PDIRECT_POINTS, PDIRECT_LINES, PDIRECT_LINE_STRIP, PDIRECT_TRIANGLE_STRIP, PDIRECT_TRIANGLE_FAN, PDIRECT_RECTS } PdirectTopology;
typedef struct {                    // zeroed, it draws triangles into one colour target
    const PdirectShaderCode *vs, *ps; // vs may be a mesh shader; topology is then what it puts out: PDIRECT_TRIANGLES, _LINES or _POINTS
    uint8_t depth_test, depth_write, depth_compare;   // PdirectCompare
    uint8_t depth_clamp;            // clamp to the viewport's depth range instead of clipping
    uint8_t depth_bias;             // on; pdirect_set_depth_bias has the amounts
    uint8_t flat_last;              // varyings that are not interpolated come from a primitive's last vertex (GL, NVN) instead of its first (Vulkan, D3D)
    uint8_t stencil_test;
    PdirectStencilFace front, back;
    uint8_t cull_front, cull_back, front_cw;
    uint8_t topology, restart;      // PdirectTopology; restart: an index of all ones begins a new strip
    uint8_t alpha_to_coverage;
    uint8_t color_targets;          // 0 means 1; PDIRECT_NO_COLOR for none
    uint8_t rop3, rop3_on;          // logic op as a ROP3 code; 0 means copy, unless rop3_on: then it clears
    uint8_t depth_minus_w;          // clip space goes from z = -w to w, not from 0: with pdirect_set_viewport_minus_w
    uint16_t hidden_samples;        // mask of samples NOT written
    uint8_t rbplus;                 // up to twice the pixels per clock into targets of up to 32 bits and into depth alone (RB+).
                                    // Give pdirect_set_targets in the same chunk: without it there is no gain. The shader must put out 16 bits
                                    // a channel, or 32_R for a target with one channel of 32 (pdirect-cc's color_format)
    PdirectBlend blend[8];
} PdirectPipelineDesc;
enum { PDIRECT_NO_COLOR = 255 };
typedef struct {                    // finished SET_*_REG packets; binding copies them
    uint32_t words[256], count;
    uint8_t first[3][PDIRECT_US_COUNT_], dwords[3][PDIRECT_US_COUNT_]; // user SGPR by [PdirectStage][meaning]; dwords 0 = none
    struct { uint8_t from, first, count; } push[3][8];             // push constants: dwords from.. go to user SGPRs first..
    uint32_t dispatch;              // COMPUTE_DISPATCH_INITIATOR; 0 in a graphics pipeline
    uint16_t payload_bytes;         // of a task shader, or of the mesh shader behind one
    uint8_t api_stage;              // PdirectApiStage of the first shader: mesh and task shaders need their own calls
    uint8_t rbplus;                 // PdirectPipelineDesc.rbplus
    uint32_t exports, color_mask;   // of the pixel shader: SPI_SHADER_COL_FORMAT with a place for every target; CB_TARGET_MASK
    uint8_t cull, cull_viewport;    // for pdirect_set_cull: 1 front, 2 back, 4 front is clockwise, 8 triangles; first user SGPR + 1
} PdirectPipeline;
PdirectResult pdirect_pipeline_pack(PdirectDevice *d, const PdirectPipelineDesc *desc, PdirectPipeline *out);
PdirectResult pdirect_compute_pack(PdirectDevice *d, const PdirectShaderCode *cs, PdirectPipeline *out); // or a task shader

// ---- recording ----

typedef struct {
    uint32_t dwords, table_bytes;   // what the chunk may use
    uint8_t starts_part;            // a new submission begins here (the first chunk always does)
    uint8_t labels;                 // barriers it may record
} PdirectChunkPlan;

typedef struct {
    uint32_t *begin, *cur, *end;
    uint64_t gpu;                   // address of begin
    uint8_t *table_cpu;
    uint64_t table_gpu;
    uint32_t table_used, table_size;
    PdirectMem labels;
    uint32_t labels_used, draws;
    const PdirectPipeline *pipeline;
    PdirectDevice *dev;
    PdirectResult error;
    const char *refused; int refused_line;     // with PDIRECT_ERR_ARGUMENT: the function that would not record, and where
    uint32_t cb_info[8], sx[3];     // for rbplus: the colour targets, 0 for none, and the export registers
    uint8_t cb_no_alpha, cb_count, has_targets, has_sx, depth_only;
    uint8_t seen[PDIRECT_KNOWN_GROUPS];     // what this chunk wrote, a bit a register, so that nothing is written twice
    uint32_t known[PDIRECT_KNOWN_GROUPS][8];
    const PdirectPipeline *drawing;         // the graphics pipeline bound last in this chunk
} PdirectCmd;

typedef struct {
    PdirectDevice *dev;
    uint32_t slot, chunk_count, part_count;
    uint32_t *part_begin[PDIRECT_MAX_CHUNKS], *part_tail[PDIRECT_MAX_CHUNKS];
    uint8_t part_first[PDIRECT_MAX_CHUNKS + 1];
    PdirectCmd chunk[PDIRECT_MAX_CHUNKS];
} PdirectFrame;

// Waits until the GPU is done with the frame that used this slot before, then lays the chunks out.
PdirectResult pdirect_frame_begin(PdirectDevice *d, const PdirectChunkPlan *plan, uint32_t chunks, PdirectFrame *f);

typedef struct { const PdirectSurface *surface; uint64_t gpu; uint8_t format, mip; uint16_t layer, layers; } PdirectTarget;
                                    // format 0: the image's own; layers 0: one. No surface: no target
typedef struct {
    PdirectTarget color[8], depth;  // all with the same sample count. Of different sizes, only the area all of them have is drawn
    uint16_t width, height;         // without any target: the area to draw, for shaders that write elsewhere
    float clear_depth;              // what pdirect_clear_htile last cleared the depth image to, 0 or 1. It must be right
    uint8_t expand;                 // the draws write depth and stencil uncompressed; draw once over everything so that the CPU can read the image
} PdirectTargets;
void pdirect_set_targets(PdirectCmd *c, const PdirectTargets *t); // and a viewport and scissor over all of it
void pdirect_set_viewport(PdirectCmd *c, float x, float y, float w, float h, float near, float far); // h may be negative
void pdirect_set_viewport_minus_w(PdirectCmd *c, float x, float y, float w, float h, float near, float far); // z = -w is near, z = w far
void pdirect_set_scissor(PdirectCmd *c, uint32_t x, uint32_t y, uint32_t w, uint32_t h);
void pdirect_set_stencil(PdirectCmd *c, uint8_t ref, uint8_t compare_mask, uint8_t write_mask);  // both faces
typedef struct { uint8_t ref, compare_mask, write_mask; } PdirectStencilRef;
void pdirect_set_stencil_faces(PdirectCmd *c, PdirectStencilRef front, PdirectStencilRef back);
void pdirect_set_blend_color(PdirectCmd *c, const float rgba[4]);
void pdirect_set_depth_bias(PdirectCmd *c, float constant, float slope, float clamp);

// Depth compression (HTILE). A new image needs pdirect_init_htile before its first use. pdirect_clear_htile clears depth to 0 or
// 1, and stencil to 0, in every mip of these layers without touching a pixel. Both write memory: a barrier from
// PDIRECT_ACCESS_COPY_WRITE follows, and one to it goes before.
void pdirect_init_htile(PdirectCmd *c, const PdirectSurface *s, uint64_t gpu, uint32_t layer, uint32_t layers);
void pdirect_clear_htile(PdirectCmd *c, const PdirectSurface *s, uint64_t gpu, uint32_t layer, uint32_t layers, int one);
// The texture unit reads compressed depth, the CPU does not. Before the CPU reads: set the targets with expand = 1, bind
// a pipeline that tests and writes nothing, and draw over everything, once for each layer and mip.

// What touched the memory before, and what will. Masks of PdirectAccess. The start of a part invalidates every cache and its
// end writes them all back, so nothing is needed for the CPU, the display or another part.
typedef enum { PDIRECT_ACCESS_COLOR = 1, PDIRECT_ACCESS_DEPTH = 2, PDIRECT_ACCESS_SHADER_READ = 4, PDIRECT_ACCESS_COPY_READ = 8,
               PDIRECT_ACCESS_COPY_WRITE = 16,
               PDIRECT_ACCESS_SHADER_WRITE = 32, // storage buffers and images, task shaders
               PDIRECT_ACCESS_INDIRECT = 64,    // arguments and counts of the *_indirect calls and of pdirect_draw_tasks
               PDIRECT_ACCESS_ALL_ = 127,
               // Only in `from`, with PDIRECT_ACCESS_DEPTH: no depth target with compression data was drawn to since the last
               // barrier without this bit. The L2 cache then keeps what it holds.
               PDIRECT_ACCESS_KEEP_L2 = 128 } PdirectAccess;
void pdirect_barrier(PdirectCmd *c, uint32_t from, uint32_t to);
void pdirect_bind_pipeline(PdirectCmd *c, const PdirectPipeline *p);
// For a vertex shader compiled with `cull 1`, after binding it and whenever the viewport changes: what it needs to drop triangles
// itself. The viewport is pdirect_set_viewport's. Does nothing with other shaders.
void pdirect_set_cull(PdirectCmd *c, float x, float y, float w, float h, uint32_t samples);
typedef enum { PDIRECT_STAGE_VS, PDIRECT_STAGE_PS, PDIRECT_STAGE_CS } PdirectStage;
void pdirect_set_user(PdirectCmd *c, PdirectStage stage, PdirectUserSgprKind kind, const uint32_t *v, uint32_t n);
void pdirect_set_push(PdirectCmd *c, PdirectStage stage, const uint32_t *v, uint32_t n); // push constants from dword 0 on; the shader may use fewer
void *pdirect_table(PdirectCmd *c, uint32_t bytes, uint32_t align, uint32_t *gpu_low); // from the chunk's slice; NULL if full
int pdirect_texel_buffer_desc(uint32_t v[4], uint64_t gpu, uint32_t bytes, uint32_t texels); // V# of unsigned integers of 1 to 16 bytes, as a raw view of an image has them
void pdirect_buffer_desc(uint32_t v[4], uint64_t gpu, uint32_t stride, uint32_t records); // V#. stride 0: a plain buffer of `records` bytes
// One vertex attribute for PDIRECT_US_TABLE_VERTEX, at 16 * location. bytes: from gpu to the end of the buffer; what lies past it
// reads 0. stride 0: every vertex reads the same. A PdirectFormat without blocks or depth, or one that only vertices have.
typedef enum { PDIRECT_VERTEX_RGB32_FLOAT = 128, PDIRECT_VERTEX_RGB32_UINT, PDIRECT_VERTEX_RGB32_SINT, PDIRECT_VERTEX_RGB10A2_SNORM,
               PDIRECT_VERTEX_RGB10A2_SINT, PDIRECT_VERTEX_END_ } PdirectVertexFormat;
uint32_t pdirect_vertex_bytes(uint8_t format);        // of one element, 0: no such format
// The GPU ignores the low address bits of an element of 2 bytes (one bit) or more (two): gpu and stride have to be multiples of 2 or 4.
int pdirect_vertex_desc(uint32_t v[4], uint8_t format, uint64_t gpu, uint32_t stride, uint64_t bytes); // 0: no such format

void pdirect_draw(PdirectCmd *c, uint32_t vertices);
typedef enum { PDIRECT_INDEX_16, PDIRECT_INDEX_32, PDIRECT_INDEX_8 } PdirectIndexType;
typedef struct { uint64_t gpu; uint32_t max; uint8_t type; } PdirectIndices; // max: how many there are; aligned to their size
typedef struct { uint32_t count, instances, first_instance; int32_t base_vertex; } PdirectDraw; // base_vertex: or the first vertex
// indices NULL: vertices in order. These overwrite the user SGPRs for the base vertex, first instance and draw number.
void pdirect_draw_instanced(PdirectCmd *c, const PdirectIndices *indices, const PdirectDraw *draw);
void pdirect_dispatch(PdirectCmd *c, uint32_t x, uint32_t y, uint32_t z); // thread groups, with a compute pipeline bound
void pdirect_draw_indexed16(PdirectCmd *c, uint64_t indices, uint32_t max_indices, uint32_t count);

// Arguments that the GPU reads from memory when it gets there. A barrier to PDIRECT_ACCESS_INDIRECT follows whatever wrote them.
// These calls overwrite the user SGPRs for the base vertex, first instance, draw number and group count.
typedef struct {
    uint64_t args;                  // Vulkan's layouts: {vertices, instances, first vertex, first instance}, or
                                    // {indices, instances, first index, vertex offset, first instance}
    uint32_t draws, stride;         // stride 0: tightly packed
    uint64_t count;                 // 0, or the address of a dword: the number of draws, at most `draws`
} PdirectIndirect;
void pdirect_draw_indirect(PdirectCmd *c, const PdirectIndirect *a);
void pdirect_draw_indexed16_indirect(PdirectCmd *c, uint64_t indices, uint32_t max_indices, const PdirectIndirect *a);
void pdirect_draw_indexed_indirect(PdirectCmd *c, const PdirectIndices *indices, const PdirectIndirect *a);
void pdirect_dispatch_indirect(PdirectCmd *c, uint64_t args);    // three dwords: thread groups

// Mesh shaders. x * y * z groups, at most PDIRECT_MESH_GROUPS_MAX.
enum { PDIRECT_MESH_GROUPS_MAX = 1 << 22, PDIRECT_TASK_GROUPS_MAX = 1 << 16 };
void pdirect_draw_mesh(PdirectCmd *c, uint32_t x, uint32_t y, uint32_t z);
// Task shaders run as compute before the draw and leave the number of mesh groups, none included, and the payload in memory:
//   pdirect_task_batch(c, &batch, memory, x * y * z, payload_bytes)
//   bind the task pipeline, its user data, pdirect_dispatch_tasks(c, &batch, x, y, z)
//   pdirect_barrier(c, PDIRECT_ACCESS_SHADER_WRITE, PDIRECT_ACCESS_SHADER_READ | PDIRECT_ACCESS_INDIRECT)   once for any number of batches
//   bind the mesh pipeline, its user data, pdirect_draw_tasks(c, &batch)
// The memory belongs to the caller, is aligned to 256 and holds pdirect_task_bytes. Until the draw is done, nothing else may use it.
// The batch must stay in its frame: 144 bytes of it are in the chunk's table.
typedef struct { uint64_t draws, rings; uint32_t groups; uint16_t payload_bytes; } PdirectTaskBatch;
uint64_t pdirect_task_bytes(uint32_t groups, uint32_t payload_bytes);
void pdirect_task_batch(PdirectCmd *c, PdirectTaskBatch *out, uint64_t gpu, uint32_t groups, uint32_t payload_bytes); // payload_bytes: PdirectPipeline's
void pdirect_dispatch_tasks(PdirectCmd *c, const PdirectTaskBatch *t, uint32_t x, uint32_t y, uint32_t z);
void pdirect_draw_tasks(PdirectCmd *c, const PdirectTaskBatch *t);
void pdirect_fill(PdirectCmd *c, uint64_t gpu, uint64_t bytes, uint32_t value); // clears: a uniform value has no tiling
void pdirect_copy(PdirectCmd *c, uint64_t to, uint64_t from, uint32_t bytes); // by the command processor, below 64 MiB
void pdirect_full_barrier(PdirectCmd *c);                        // finish everything, write back and invalidate, wait
void pdirect_timestamp(PdirectCmd *c, uint64_t gpu);             // 64-bit, 100 MHz, when all earlier work is done
void pdirect_crumb_begin(PdirectCmd *c, uint32_t pass);          // see pdirect_crumbs
void pdirect_crumb_end(PdirectCmd *c, uint32_t pass);

// Pads, checks and submits one part, in order. flip: also show the display buffer of this frame when it is done.
PdirectResult pdirect_submit(PdirectFrame *f, uint32_t part, int flip, PdirectFence *fence);
int pdirect_fence_done(PdirectDevice *d, PdirectFence f);
PdirectResult pdirect_fence_wait(PdirectDevice *d, PdirectFence f, uint32_t timeout_ms);
// The pass the GPU last started and last finished: after a hang, started != finished names the pass.
void pdirect_crumbs(const PdirectDevice *d, uint32_t *started, uint32_t *finished);

// ---- display ----

PdirectResult pdirect_display_open(PdirectDevice *d, uint32_t width, uint32_t height);
// The buffer to draw this frame into. Waits until the display no longer reads it. The next one comes only after a submit
// with flip = 1: until then this returns the same buffer again.
PdirectResult pdirect_display_acquire(PdirectDevice *d, PdirectMem *out);
// 1: pdirect_display_acquire would not wait now. For ports that record on a thread of their own: whoever makes the frames waits, not the recorder.
int pdirect_display_ready(const PdirectDevice *d, uint32_t ahead); // ahead: flips that will still go out before the one that is asked for

#ifdef __cplusplus
}
#endif

// The op log pdirect_nvn2 reads: NVN2 commands as a game's front end records them, one after another, each an
// PdirectNvn2OpHdr and its payload. It is read in place, so a front end that records in this layout needs no conversion.
// The layout began as that of nvn_obj.h and nvn_tex.h in d2r-mobile / MacNativeGames (MIT, Copyright (c) 2026 jhaizhou; the texture layout there is
// based on deko3d, zlib licence, Copyright (C) 2018-2020 fincs); altered since. The NVN enum numbers are those of h1k421's nvn.h (MIT,
// Copyright (c) 2020 h1k421). third_party/NOTICES.md has all of it.
//
// size counts the header, rounded up to 8. A log starts anywhere and ends with PDIRECT_NVN2_OP_END.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- NVN2 enums ----
enum {
    PDIRECT_NVN2_POOL_CPU_NO_ACCESS  = 0x1,
    PDIRECT_NVN2_POOL_CPU_UNCACHED   = 0x2,
    PDIRECT_NVN2_POOL_CPU_CACHED     = 0x4,
    PDIRECT_NVN2_POOL_GPU_NO_ACCESS  = 0x8,
    PDIRECT_NVN2_POOL_GPU_UNCACHED   = 0x10,
    PDIRECT_NVN2_POOL_GPU_CACHED     = 0x20,
    PDIRECT_NVN2_POOL_SHADER_CODE    = 0x40,
    PDIRECT_NVN2_POOL_COMPRESSIBLE   = 0x80,
    PDIRECT_NVN2_POOL_PHYSICAL       = 0x100,
    PDIRECT_NVN2_POOL_VIRTUAL        = 0x200
};

enum {
    PDIRECT_NVN2_TARGET_1D               = 0,
    PDIRECT_NVN2_TARGET_2D               = 1,
    PDIRECT_NVN2_TARGET_3D               = 2,
    PDIRECT_NVN2_TARGET_1D_ARRAY         = 3,
    PDIRECT_NVN2_TARGET_2D_ARRAY         = 4,
    PDIRECT_NVN2_TARGET_2D_MS            = 5,
    PDIRECT_NVN2_TARGET_2D_MS_ARRAY      = 6,
    PDIRECT_NVN2_TARGET_RECTANGLE        = 7,
    PDIRECT_NVN2_TARGET_CUBEMAP          = 8,
    PDIRECT_NVN2_TARGET_CUBEMAP_ARRAY    = 9,
    PDIRECT_NVN2_TARGET_BUFFER           = 10,
    PDIRECT_NVN2_TARGET_COUNT            = 11
};

enum {
    PDIRECT_NVN2_TEX_DISPLAY        = 0x1,
    PDIRECT_NVN2_TEX_VIDEO_DECODE   = 0x2,
    PDIRECT_NVN2_TEX_IMAGE          = 0x4,
    PDIRECT_NVN2_TEX_COMPRESSIBLE   = 0x8,
    PDIRECT_NVN2_TEX_LINEAR         = 0x10,
    PDIRECT_NVN2_TEX_SPARSE         = 0x20,
    PDIRECT_NVN2_TEX_LINEAR_RT      = 0x40,
    PDIRECT_NVN2_TEX_ADAPTIVE_ZCULL = 0x80,
    PDIRECT_NVN2_TEX_D16_FAST_CLEAR = 0x100,
    PDIRECT_NVN2_TEX_MINIMAL_LAYOUT = 0x200,
    PDIRECT_NVN2_TEX_ZCULL_STENCIL  = 0x400
};

enum {
    PDIRECT_NVN2_STAGE_VS   = 0,
    PDIRECT_NVN2_STAGE_FS   = 1,
    PDIRECT_NVN2_STAGE_GS   = 2,
    PDIRECT_NVN2_STAGE_TCS  = 3,
    PDIRECT_NVN2_STAGE_TES  = 4,
    PDIRECT_NVN2_STAGE_CS   = 5,
    PDIRECT_NVN2_STAGE_TASK = 6,
    PDIRECT_NVN2_STAGE_MESH = 7,
    PDIRECT_NVN2_STAGE_COUNT = 8
};

// ---- objects ----
typedef struct {
    uint64_t address;
    uint64_t size;
} PdirectNvn2BufferRange;

typedef struct {
    int32_t xoffset;
    int32_t yoffset;
    int32_t zoffset;
    int32_t width;
    int32_t height;
    int32_t depth;
} PdirectNvn2CopyRegion;

typedef struct {
    uint64_t data;
    uint64_t control; // guest pointer
} PdirectNvn2ShaderData;

typedef struct {
    int32_t target, format, flags, samples;
    uint32_t width, height, depth, levels, stride;
    signed int pkg_block_h : 8;
    unsigned int swizzle_r : 3, swizzle_g : 3, swizzle_b : 3, swizzle_a : 3, swizzle_pad : 12;
} PdirectNvn2TexDesc;

typedef struct {
    uint64_t size, layer_size;
    uint32_t align, layers, bpb;
    unsigned int tileH, tileD;
} PdirectNvn2TexLayout;

typedef struct {
    uint32_t magic, flags;
    uint64_t mem;      // guest/GPU VA
    uint64_t size;
    uint64_t game_mem; // guest VA
    uint64_t host;     // host VA or 0
    uint64_t span;
} PdirectNvn2Pool;

typedef struct {
    uint32_t magic;
    PdirectNvn2TexDesc d;
    uint8_t has_layout, layout[8];
    PdirectNvn2TexLayout L;
    uint64_t mem;  // guest/GPU VA
    uint64_t pool; // guest pool_t*
    int64_t off;
    uint64_t serial;
} PdirectNvn2Tex;

typedef struct {
    uint8_t set_levels : 1, set_layers : 1, set_format : 1, set_target : 1,
            set_swizzle : 1, set_dsmode : 1, dsmode : 2;
    uint8_t base_level, nlevels, target;
    uint16_t min_layer, nlayers;
    uint16_t format;
    uint8_t swz[4];
    uint8_t pad1[2];
} PdirectNvn2View;

typedef struct {
    uint8_t minf, magf, ws, wt, wr, cmp_mode, cmp_func, reduction;
    float lod_min, lod_max, lod_bias, aniso, border[4], lod_snap;
} PdirectNvn2SampPar;

typedef struct {
    uint32_t magic, nstage;
    PdirectNvn2ShaderData sd[6];
    uint64_t serial;
} PdirectNvn2Prog;

// ---- State objects packed in OP_BIND_STATE ----
typedef struct { uint32_t blend_en : 8, logic_op : 4, alpha_func : 4; } PdirectNvn2ColorSt;
typedef struct { uint32_t mask; } PdirectNvn2ChmaskSt;
typedef struct {
    uint64_t target : 3, src_rgb : 7, dst_rgb : 7, src_a : 7, dst_a : 7, eq_rgb : 3, eq_a : 3;
} PdirectNvn2BlendSt;
typedef struct {
    uint8_t enable, samples, a2c, a2c_dither, raster_samples, cov_mod,
            cov2color_en, cov2color_out, sl_en, sl_grid;
} PdirectNvn2MsSt;
typedef struct { uint32_t cull : 2, front : 1, mode : 2, offset_en : 3; } PdirectNvn2PolySt;
typedef struct {
    uint64_t dt : 1, dw : 1, df : 4, st : 1, sf_f : 4, sf_b : 4,
             fail_f : 4, zfail_f : 4, zpass_f : 4, fail_b : 4, zfail_b : 4, zpass_b : 4;
} PdirectNvn2DsSt;
typedef struct { uint32_t fmt : 8, offset : 19, stream : 5; } PdirectNvn2VaSt;
typedef struct { uint32_t stride, divisor; } PdirectNvn2VsSt;

// ---- Op-log header and opcodes ----
typedef struct { uint32_t op, size; } PdirectNvn2OpHdr;

typedef enum {
    PDIRECT_NVN2_OP_END = 0,
    PDIRECT_NVN2_OP_JUMP,
    PDIRECT_NVN2_OP_BEGIN,
    PDIRECT_NVN2_OP_CALL,
    PDIRECT_NVN2_OP_SIGNAL_EVENT,
    PDIRECT_NVN2_OP_REPORT_COUNTER,
    PDIRECT_NVN2_OP_COPY_B2B,
    PDIRECT_NVN2_OP_UPDATE_UB,
    PDIRECT_NVN2_OP_SET_RT,
    PDIRECT_NVN2_OP_CLEAR_COLOR,
    PDIRECT_NVN2_OP_CLEAR_DS,
    PDIRECT_NVN2_OP_VIEWPORTS,
    PDIRECT_NVN2_OP_SCISSOR,
    PDIRECT_NVN2_OP_DEPTH_RANGE,
    PDIRECT_NVN2_OP_BIND_PROGRAM,
    PDIRECT_NVN2_OP_BIND_STATE,
    PDIRECT_NVN2_OP_BIND_VATTR,
    PDIRECT_NVN2_OP_BIND_VSTREAM,
    PDIRECT_NVN2_OP_BIND_VBUF,
    PDIRECT_NVN2_OP_BIND_UBO,
    PDIRECT_NVN2_OP_BIND_SSBO,
    PDIRECT_NVN2_OP_BIND_TEX,
    PDIRECT_NVN2_OP_BIND_SAMP,
    PDIRECT_NVN2_OP_STENCIL,
    PDIRECT_NVN2_OP_POLY_OFFSET,
    PDIRECT_NVN2_OP_DRAW,
    PDIRECT_NVN2_OP_DRAW_IDX,
    PDIRECT_NVN2_OP_DISPATCH,
    PDIRECT_NVN2_OP_BARRIER,
    PDIRECT_NVN2_OP_SET_TEX_POOL,
    PDIRECT_NVN2_OP_SET_SAMP_POOL,
    PDIRECT_NVN2_OP_COPY_B2T,
    PDIRECT_NVN2_OP_COPY_STRIDE,
    PDIRECT_NVN2_OP_BLEND_COLOR,
    PDIRECT_NVN2_OP_COPY_T2B,
    PDIRECT_NVN2_OP_BIND_IMG,
    PDIRECT_NVN2_OP_COPY_T2T,
    PDIRECT_NVN2_OP_RESET_COUNTER,
    PDIRECT_NVN2_OP_CLEAR_TEX,
    PDIRECT_NVN2_OP_DEPTH_CLAMP,
    PDIRECT_NVN2_OP_RENDER_ENABLE,
    PDIRECT_NVN2_OP_RASTER_DISCARD,
    PDIRECT_NVN2_OP_RENDER_COND,
    PDIRECT_NVN2_OP_PRIM_RESTART,
    PDIRECT_NVN2_OP_DRAW_IDX_IND,
    PDIRECT_NVN2_OP_DISPATCH_IND,
    PDIRECT_NVN2_OP_CLEAR_BUF,
    PDIRECT_NVN2_OP_DRAW_MESH,
    PDIRECT_NVN2_OP_ALPHA_REF,
    PDIRECT_NVN2_OP_WAIT_EVENT,
    PDIRECT_NVN2_OP_QUEUE,
    PDIRECT_NVN2_OP_PUSH_CONST,
    PDIRECT_NVN2_OP_COUNT
} PdirectNvn2OpCode;

// ---- Op payloads ----
typedef struct {
    int32_t n;
    const PdirectNvn2Tex *color[8];
    PdirectNvn2View cview[8];
    uint8_t has_cview[8];
    const PdirectNvn2Tex *depth;
    PdirectNvn2View dview;
    uint8_t has_dview;
} PdirectNvn2OpSetRt;

typedef struct { int32_t index, mask; float rgba[4]; } PdirectNvn2OpClearColor;
typedef struct { float depth; int32_t depth_mask, stencil, stencil_mask; } PdirectNvn2OpClearDs;
typedef struct { int32_t first, n; float v[16][6]; } PdirectNvn2OpViewports;
typedef struct { int32_t x, y, w, h; } PdirectNvn2OpScissor;
typedef struct { int32_t value; } PdirectNvn2OpFlag;
typedef struct { int32_t mode, pad; uint64_t addr; } PdirectNvn2OpRenderCond;
typedef struct { int32_t enable; uint32_t index; } PdirectNvn2OpPrimRestart;
typedef struct { float n, f; } PdirectNvn2OpDepthRange;
typedef struct { const PdirectNvn2Prog *prog; int32_t stages; } PdirectNvn2OpBindProgram; // stages: a bit for each PDIRECT_NVN2_STAGE_*
typedef struct { int32_t kind; uint8_t bytes[0x18]; } PdirectNvn2OpBindState;
typedef struct { int32_t first, n; uint32_t st[16]; } PdirectNvn2OpBindVattr;
typedef struct { int32_t first, n; PdirectNvn2VsSt st[16]; } PdirectNvn2OpBindVstream;
typedef struct { int32_t first, n; PdirectNvn2BufferRange r[16]; } PdirectNvn2OpBindVbuf;
typedef struct { int32_t stage, index; uint64_t addr, size; } PdirectNvn2OpBindBuf;
typedef struct { int32_t stage, offset, size, pad_; uint8_t data[]; } PdirectNvn2OpPushConst;
typedef struct { int32_t stage, first, n, pad_; uint64_t src; uint64_t h[32]; } PdirectNvn2OpBindHandles;
typedef struct { int32_t face, value_mask, mask, ref, which; } PdirectNvn2OpStencil;
typedef struct { float factor, units, clamp; } PdirectNvn2OpPolyOffset;
typedef struct { int32_t prim, first, count, base_instance, instances; } PdirectNvn2OpDraw;
typedef struct { int32_t first, count; } PdirectNvn2OpDrawMesh;
typedef struct { int32_t prim, itype, count, base_vertex, base_instance, instances; uint64_t ibuf; } PdirectNvn2OpDrawIdx;
typedef struct {
    int32_t prim, itype;
    uint64_t ibuf, ind, count;
    int32_t max, stride;
    uint32_t snap[5];
    int32_t snapped;
} PdirectNvn2OpDrawIdxInd;
typedef struct { int32_t x, y, z; uint64_t caller; } PdirectNvn2OpDispatch;
typedef struct { uint64_t ind, caller; } PdirectNvn2OpDispatchInd;
typedef struct { uint64_t pool; } PdirectNvn2OpSetPool;
typedef struct { uint64_t src; const PdirectNvn2Tex *tex; PdirectNvn2View view; uint8_t has_view; PdirectNvn2CopyRegion r; int32_t flags; } PdirectNvn2OpCopyB2t;
typedef struct { const PdirectNvn2Tex *src, *dst; PdirectNvn2View sv, dv; uint8_t has_sv, has_dv; PdirectNvn2CopyRegion sr, dr; int32_t flags; } PdirectNvn2OpCopyT2t;
typedef struct { const PdirectNvn2Tex *tex; PdirectNvn2View view; uint8_t has_view, is_uint; PdirectNvn2CopyRegion r; int32_t mask; union { float f[4]; uint32_t u[4]; } c; } PdirectNvn2OpClearTex;
typedef struct { int64_t stride; } PdirectNvn2OpCopyStride;
typedef struct { float rgba[4]; } PdirectNvn2OpBlendColor;
typedef struct { float ref; uint32_t pad; } PdirectNvn2OpAlphaRef;
typedef struct { uint64_t val; uint32_t mode, value; } PdirectNvn2OpEvent;
typedef struct { uint64_t id, cont; } PdirectNvn2OpQueue;
typedef struct { uint64_t type, addr; } PdirectNvn2OpReportCounter;
typedef struct { uint64_t type; } PdirectNvn2OpResetCounter;
typedef struct { uint64_t src, dst, size; } PdirectNvn2OpCopyB2b;
typedef struct { uint64_t dst, size; uint8_t data[]; } PdirectNvn2OpUpdateUb;
typedef struct { int32_t bits, pad; } PdirectNvn2OpBarrier;
typedef struct { uint64_t addr, size; uint32_t value, pad; } PdirectNvn2OpClearBuf;

// ---- the layout is an interface ----
#ifndef __cplusplus
_Static_assert(sizeof(PdirectNvn2TexDesc)       == 40,  "PdirectNvn2TexDesc ABI");
_Static_assert(sizeof(PdirectNvn2TexLayout)     == 40,  "PdirectNvn2TexLayout ABI");
_Static_assert(sizeof(PdirectNvn2Tex)           == 128, "PdirectNvn2Tex ABI");
_Static_assert(sizeof(PdirectNvn2View)          == 16,  "PdirectNvn2View ABI");
_Static_assert(sizeof(PdirectNvn2SampPar)       == 44,  "PdirectNvn2SampPar ABI");
_Static_assert(sizeof(PdirectNvn2Pool)          == 48,  "PdirectNvn2Pool ABI");
_Static_assert(sizeof(PdirectNvn2Prog)          == 112, "PdirectNvn2Prog ABI");
_Static_assert(sizeof(PdirectNvn2OpHdr)         == 8,   "PdirectNvn2OpHdr ABI");
_Static_assert(sizeof(PdirectNvn2OpSetRt)       == 240, "PdirectNvn2OpSetRt ABI");
_Static_assert(sizeof(PdirectNvn2OpClearColor)  == 24,  "PdirectNvn2OpClearColor ABI");
_Static_assert(sizeof(PdirectNvn2OpClearDs)     == 16,  "PdirectNvn2OpClearDs ABI");
_Static_assert(sizeof(PdirectNvn2OpViewports)   == 392, "PdirectNvn2OpViewports ABI");
_Static_assert(sizeof(PdirectNvn2OpScissor)     == 16,  "PdirectNvn2OpScissor ABI");
_Static_assert(sizeof(PdirectNvn2OpFlag)        == 4,   "PdirectNvn2OpFlag ABI");
_Static_assert(sizeof(PdirectNvn2OpRenderCond)  == 16,  "PdirectNvn2OpRenderCond ABI");
_Static_assert(sizeof(PdirectNvn2OpPrimRestart) == 8,   "PdirectNvn2OpPrimRestart ABI");
_Static_assert(sizeof(PdirectNvn2OpDepthRange)  == 8,   "PdirectNvn2OpDepthRange ABI");
_Static_assert(sizeof(PdirectNvn2OpBindProgram) == 16,  "PdirectNvn2OpBindProgram ABI");
_Static_assert(sizeof(PdirectNvn2OpBindState)   == 28,  "PdirectNvn2OpBindState ABI");
_Static_assert(sizeof(PdirectNvn2OpBindVattr)   == 72,  "PdirectNvn2OpBindVattr ABI");
_Static_assert(sizeof(PdirectNvn2OpBindVstream) == 136, "PdirectNvn2OpBindVstream ABI");
_Static_assert(sizeof(PdirectNvn2OpBindVbuf)    == 264, "PdirectNvn2OpBindVbuf ABI");
_Static_assert(sizeof(PdirectNvn2OpBindBuf)     == 24,  "PdirectNvn2OpBindBuf ABI");
_Static_assert(sizeof(PdirectNvn2OpPushConst)   == 16,  "PdirectNvn2OpPushConst ABI");
_Static_assert(sizeof(PdirectNvn2OpBindHandles) == 280, "PdirectNvn2OpBindHandles ABI");
_Static_assert(sizeof(PdirectNvn2OpStencil)     == 20,  "PdirectNvn2OpStencil ABI");
_Static_assert(sizeof(PdirectNvn2OpPolyOffset)  == 12,  "PdirectNvn2OpPolyOffset ABI");
_Static_assert(sizeof(PdirectNvn2OpDraw)        == 20,  "PdirectNvn2OpDraw ABI");
_Static_assert(sizeof(PdirectNvn2OpDrawMesh)    == 8,   "PdirectNvn2OpDrawMesh ABI");
_Static_assert(sizeof(PdirectNvn2OpDrawIdx)     == 32,  "PdirectNvn2OpDrawIdx ABI");
_Static_assert(sizeof(PdirectNvn2OpDrawIdxInd)  == 64,  "PdirectNvn2OpDrawIdxInd ABI");
_Static_assert(sizeof(PdirectNvn2OpDispatch)    == 24,  "PdirectNvn2OpDispatch ABI");
_Static_assert(sizeof(PdirectNvn2OpDispatchInd) == 16,  "PdirectNvn2OpDispatchInd ABI");
_Static_assert(sizeof(PdirectNvn2OpSetPool)     == 8,   "PdirectNvn2OpSetPool ABI");
_Static_assert(sizeof(PdirectNvn2OpCopyB2t)     == 64,  "PdirectNvn2OpCopyB2t ABI");
_Static_assert(sizeof(PdirectNvn2OpCopyT2t)     == 104, "PdirectNvn2OpCopyT2t ABI");
_Static_assert(sizeof(PdirectNvn2OpClearTex)    == 72,  "PdirectNvn2OpClearTex ABI");
_Static_assert(sizeof(PdirectNvn2OpCopyStride)  == 8,   "PdirectNvn2OpCopyStride ABI");
_Static_assert(sizeof(PdirectNvn2OpBlendColor)  == 16,  "PdirectNvn2OpBlendColor ABI");
_Static_assert(sizeof(PdirectNvn2OpAlphaRef)    == 8,   "PdirectNvn2OpAlphaRef ABI");
_Static_assert(sizeof(PdirectNvn2OpEvent)       == 16,  "PdirectNvn2OpEvent ABI");
_Static_assert(sizeof(PdirectNvn2OpQueue)       == 16,  "PdirectNvn2OpQueue ABI");
_Static_assert(sizeof(PdirectNvn2OpReportCounter) == 16, "PdirectNvn2OpReportCounter ABI");
_Static_assert(sizeof(PdirectNvn2OpResetCounter)  == 8,  "PdirectNvn2OpResetCounter ABI");
_Static_assert(sizeof(PdirectNvn2OpCopyB2b)     == 24,  "PdirectNvn2OpCopyB2b ABI");
_Static_assert(sizeof(PdirectNvn2OpUpdateUb)    == 16,  "PdirectNvn2OpUpdateUb ABI");
_Static_assert(sizeof(PdirectNvn2OpBarrier)     == 8,   "PdirectNvn2OpBarrier ABI");
_Static_assert(sizeof(PdirectNvn2OpClearBuf)    == 24,  "PdirectNvn2OpClearBuf ABI");
_Static_assert(offsetof(PdirectNvn2Tex, d) == 4 && offsetof(PdirectNvn2Tex, L) == 56 && offsetof(PdirectNvn2Tex, mem) == 96 && offsetof(PdirectNvn2Tex, serial) == 120, "PdirectNvn2Tex offsets");
_Static_assert(offsetof(PdirectNvn2OpSetRt, color) == 8 && offsetof(PdirectNvn2OpSetRt, depth) == 208, "PdirectNvn2OpSetRt offsets");
_Static_assert(offsetof(PdirectNvn2OpCopyB2t, tex) == 8, "PdirectNvn2OpCopyB2t offsets");
_Static_assert(offsetof(PdirectNvn2OpCopyT2t, src) == 0 && offsetof(PdirectNvn2OpCopyT2t, dst) == 8, "PdirectNvn2OpCopyT2t offsets");
_Static_assert(offsetof(PdirectNvn2OpClearTex, tex) == 0, "PdirectNvn2OpClearTex offsets");
#endif

#ifdef __cplusplus
}
#endif

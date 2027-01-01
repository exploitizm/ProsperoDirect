// NVN2 formats, descriptors and state in the core library's terms. Pure functions.
#include "translate.h"
#include "internal.h"

#include <math.h>
#include <string.h>

typedef struct {
    uint8_t pdirect_fmt;
    uint8_t kind;
    uint8_t chan[4];
    uint8_t flags; // bit 0: alpha_one, 1: depth, 2: stencil, 3: srgb, 4: uint, 5: sint
    uint8_t vtx_bytes;
} FmtRow;

enum {
    FL_A1      = 1u << 0,
    FL_DEPTH   = 1u << 1,
    FL_STENCIL = 1u << 2,
    FL_SRGB    = 1u << 3,
    FL_UINT    = 1u << 4,
    FL_SINT    = 1u << 5
};

#define ID_CH {PDIRECT_SEL_SAME, PDIRECT_SEL_SAME, PDIRECT_SEL_SAME, PDIRECT_SEL_SAME}
#define D(nvn, pf, fl, vb)      [nvn] = {(uint8_t)(pf), PDIRECT_NVN2_FMT_DIRECT, ID_CH, (fl), (vb)}
#define X(nvn, pf, fl, vb)      [nvn] = {(uint8_t)(pf), PDIRECT_NVN2_FMT_SWIZZLE, ID_CH, (uint8_t)((fl) | FL_A1), (vb)}
#define SW(nvn, pf, fl, c0, c1, c2, c3, vb) \
    [nvn] = {(uint8_t)(pf), PDIRECT_NVN2_FMT_SWIZZLE, {(c0), (c1), (c2), (c3)}, (fl), (vb)}
#define DP(nvn, pf, fl)         [nvn] = {(uint8_t)(pf), PDIRECT_NVN2_FMT_DEPTH_PROMOTED, ID_CH, (fl), 0}
#define RGB3(nvn, pf, fl, vb)   [nvn] = {(uint8_t)(pf), PDIRECT_NVN2_FMT_RGB3_EXPAND, ID_CH, (fl), (vb)}
#define VO(nvn, fl, vb)         [nvn] = {PDIRECT_FORMAT_NONE, PDIRECT_NVN2_FMT_VTX_ONLY, ID_CH, (fl), (vb)}

static const FmtRow fmt_table[0x9D] = {
    // 1-channel
    D(0x01, PDIRECT_FORMAT_R8_UNORM,   0,        1),
    D(0x02, PDIRECT_FORMAT_R8_SNORM,   0,        1),
    D(0x03, PDIRECT_FORMAT_R8_UINT,    FL_UINT,  1),
    D(0x04, PDIRECT_FORMAT_R8_SINT,    FL_SINT,  1),
    D(0x05, PDIRECT_FORMAT_R16_FLOAT,  0,        2),
    D(0x06, PDIRECT_FORMAT_R16_UNORM,  0,        2),
    D(0x07, PDIRECT_FORMAT_R16_SNORM,  0,        2),
    D(0x08, PDIRECT_FORMAT_R16_UINT,   FL_UINT,  2),
    D(0x09, PDIRECT_FORMAT_R16_SINT,   FL_SINT,  2),
    D(0x0A, PDIRECT_FORMAT_R32_FLOAT,  0,        4),
    D(0x0B, PDIRECT_FORMAT_R32_UINT,   FL_UINT,  4),
    D(0x0C, PDIRECT_FORMAT_R32_SINT,   FL_SINT,  4),

    // 2-channel
    D(0x0D, PDIRECT_FORMAT_RG8_UNORM,  0,        2),
    D(0x0E, PDIRECT_FORMAT_RG8_SNORM,  0,        2),
    D(0x0F, PDIRECT_FORMAT_RG8_UINT,   FL_UINT,  2),
    D(0x10, PDIRECT_FORMAT_RG8_SINT,   FL_SINT,  2),
    D(0x11, PDIRECT_FORMAT_RG16_FLOAT, 0,        4),
    D(0x12, PDIRECT_FORMAT_RG16_UNORM, 0,        4),
    D(0x13, PDIRECT_FORMAT_RG16_SNORM, 0,        4),
    D(0x14, PDIRECT_FORMAT_RG16_UINT,  FL_UINT,  4),
    D(0x15, PDIRECT_FORMAT_RG16_SINT,  FL_SINT,  4),
    D(0x16, PDIRECT_FORMAT_RG32_FLOAT, 0,        8),
    D(0x17, PDIRECT_FORMAT_RG32_UINT,  FL_UINT,  8),
    D(0x18, PDIRECT_FORMAT_RG32_SINT,  FL_SINT,  8),

    // 3-channel (expanded to 4-comp for textures; RGB32F is native on V# vertex fetch)
    RGB3(0x19, PDIRECT_FORMAT_RGBA8_UNORM,   0,       3),
    RGB3(0x1A, PDIRECT_FORMAT_RGBA8_SNORM,   0,       3),
    RGB3(0x1B, PDIRECT_FORMAT_RGBA8_UINT,    FL_UINT, 3),
    RGB3(0x1C, PDIRECT_FORMAT_RGBA8_SINT,    FL_SINT, 3),
    RGB3(0x1D, PDIRECT_FORMAT_RGBA16_FLOAT,  0,       6),
    RGB3(0x1E, PDIRECT_FORMAT_RGBA16_UNORM,  0,       6),
    RGB3(0x1F, PDIRECT_FORMAT_RGBA16_SNORM,  0,       6),
    RGB3(0x20, PDIRECT_FORMAT_RGBA16_UINT,   FL_UINT, 6),
    RGB3(0x21, PDIRECT_FORMAT_RGBA16_SINT,   FL_SINT, 6),
    RGB3(0x22, PDIRECT_FORMAT_RGBA32_FLOAT,  0,      12),
    RGB3(0x23, PDIRECT_FORMAT_RGBA32_UINT,   FL_UINT,12),
    RGB3(0x24, PDIRECT_FORMAT_RGBA32_SINT,   FL_SINT,12),

    // 4-channel
    D(0x25, PDIRECT_FORMAT_RGBA8_UNORM,  0,        4),
    D(0x26, PDIRECT_FORMAT_RGBA8_SNORM,  0,        4),
    D(0x27, PDIRECT_FORMAT_RGBA8_UINT,   FL_UINT,  4),
    D(0x28, PDIRECT_FORMAT_RGBA8_SINT,   FL_SINT,  4),
    D(0x29, PDIRECT_FORMAT_RGBA16_FLOAT, 0,        8),
    D(0x2A, PDIRECT_FORMAT_RGBA16_UNORM, 0,        8),
    D(0x2B, PDIRECT_FORMAT_RGBA16_SNORM, 0,        8),
    D(0x2C, PDIRECT_FORMAT_RGBA16_UINT,  FL_UINT,  8),
    D(0x2D, PDIRECT_FORMAT_RGBA16_SINT,  FL_SINT,  8),
    D(0x2E, PDIRECT_FORMAT_RGBA32_FLOAT, 0,       16),
    D(0x2F, PDIRECT_FORMAT_RGBA32_UINT,  FL_UINT, 16),
    D(0x30, PDIRECT_FORMAT_RGBA32_SINT,  FL_SINT, 16),

    // Depth / Stencil
    D(0x31,  PDIRECT_FORMAT_S8_UINT,            FL_STENCIL, 0),
    D(0x32,  PDIRECT_FORMAT_D16_UNORM,          FL_DEPTH,   0),
    DP(0x33, PDIRECT_FORMAT_D32_FLOAT,          FL_DEPTH),
    D(0x34,  PDIRECT_FORMAT_D32_FLOAT,          FL_DEPTH,   0),
    DP(0x35, PDIRECT_FORMAT_D32_FLOAT_S8_UINT,  FL_DEPTH | FL_STENCIL),
    D(0x36,  PDIRECT_FORMAT_D32_FLOAT_S8_UINT,  FL_DEPTH | FL_STENCIL, 0),

    // sRGB & Packed 16/32-bit
    X(0x37,  PDIRECT_FORMAT_RGBA8_SRGB,         FL_SRGB, 0),
    D(0x38,  PDIRECT_FORMAT_RGBA8_SRGB,         FL_SRGB, 4),
    // 0x39 RGBA4: not in PdirectFormat (stays UNSUPPORTED unless added)
    SW(0x3A, PDIRECT_FORMAT_B5G5R5A1_UNORM,     FL_A1, PDIRECT_SEL_B, PDIRECT_SEL_G, PDIRECT_SEL_R, PDIRECT_SEL_1, 2),
    SW(0x3B, PDIRECT_FORMAT_B5G5R5A1_UNORM,     0,     PDIRECT_SEL_B, PDIRECT_SEL_G, PDIRECT_SEL_R, PDIRECT_SEL_A, 2),
    D(0x3C,  PDIRECT_FORMAT_B5G6R5_UNORM,       0,     2),
    D(0x3D,  PDIRECT_FORMAT_RGB10A2_UNORM,      0,     4),
    D(0x3E,  PDIRECT_FORMAT_RGB10A2_UINT,       FL_UINT, 4),
    D(0x3F,  PDIRECT_FORMAT_R11G11B10_FLOAT,    0,     4),
    D(0x40,  PDIRECT_FORMAT_RGB9E5_FLOAT,       0,     0),

    // BC1..BC7
    X(0x41,  PDIRECT_FORMAT_BC1_UNORM,          0,       0),
    D(0x42,  PDIRECT_FORMAT_BC1_UNORM,          0,       0),
    D(0x43,  PDIRECT_FORMAT_BC2_UNORM,          0,       0),
    D(0x44,  PDIRECT_FORMAT_BC3_UNORM,          0,       0),
    X(0x45,  PDIRECT_FORMAT_BC1_SRGB,           FL_SRGB, 0),
    D(0x46,  PDIRECT_FORMAT_BC1_SRGB,           FL_SRGB, 0),
    D(0x47,  PDIRECT_FORMAT_BC2_SRGB,           FL_SRGB, 0),
    D(0x48,  PDIRECT_FORMAT_BC3_SRGB,           FL_SRGB, 0),
    D(0x49,  PDIRECT_FORMAT_BC4_UNORM,          0,       0),
    D(0x4A,  PDIRECT_FORMAT_BC4_SNORM,          0,       0),
    D(0x4B,  PDIRECT_FORMAT_BC5_UNORM,          0,       0),
    D(0x4C,  PDIRECT_FORMAT_BC5_SNORM,          0,       0),
    D(0x4D,  PDIRECT_FORMAT_BC7_UNORM,          0,       0),
    D(0x4E,  PDIRECT_FORMAT_BC7_SRGB,           FL_SRGB, 0),
    D(0x4F,  PDIRECT_FORMAT_BC6H_SFLOAT,        0,       0),
    D(0x50,  PDIRECT_FORMAT_BC6H_UFLOAT,        0,       0),

    // 0x51..0x68: UI2F / I2F (unsupported in hardware)
    // 0x69 RGB10A2SN, 0x6A RGB10A2I: heavily used in vertex attributes (V# native)
    VO(0x69, 0,       4),
    VO(0x6A, FL_SINT, 4),

    // RGBX variants (alpha clamped to 1)
    X(0x6D, PDIRECT_FORMAT_RGBA8_UNORM,   0,       4),
    X(0x6E, PDIRECT_FORMAT_RGBA8_SNORM,   0,       4),
    X(0x6F, PDIRECT_FORMAT_RGBA8_UINT,    FL_UINT, 4),
    X(0x70, PDIRECT_FORMAT_RGBA8_SINT,    FL_SINT, 4),
    X(0x71, PDIRECT_FORMAT_RGBA16_FLOAT,  0,       8),
    X(0x72, PDIRECT_FORMAT_RGBA16_UNORM,  0,       8),
    X(0x73, PDIRECT_FORMAT_RGBA16_SNORM,  0,       8),
    X(0x74, PDIRECT_FORMAT_RGBA16_UINT,   FL_UINT, 8),
    X(0x75, PDIRECT_FORMAT_RGBA16_SINT,   FL_SINT, 8),
    X(0x76, PDIRECT_FORMAT_RGBA32_FLOAT,  0,      16),
    X(0x77, PDIRECT_FORMAT_RGBA32_UINT,   FL_UINT,16),
    X(0x78, PDIRECT_FORMAT_RGBA32_SINT,   FL_SINT,16),

    // 0x79..0x94 ASTC handled explicitly in pdirect_nvn2_format_map

    // BGR packed & 8-bit
    SW(0x95, PDIRECT_FORMAT_B5G6R5_UNORM,   0,     PDIRECT_SEL_B, PDIRECT_SEL_G, PDIRECT_SEL_R, PDIRECT_SEL_1, 2),
    X(0x96,  PDIRECT_FORMAT_B5G5R5A1_UNORM, 0,     2),
    D(0x97,  PDIRECT_FORMAT_B5G5R5A1_UNORM, 0,     2),
    SW(0x98, PDIRECT_FORMAT_B5G5R5A1_UNORM, 0,     PDIRECT_SEL_B, PDIRECT_SEL_G, PDIRECT_SEL_R, PDIRECT_SEL_A, 2),
    X(0x99,  PDIRECT_FORMAT_BGRA8_UNORM,    0,     4),
    D(0x9A,  PDIRECT_FORMAT_BGRA8_UNORM,    0,     4),
    X(0x9B,  PDIRECT_FORMAT_BGRA8_SRGB,     FL_SRGB, 4),
    D(0x9C,  PDIRECT_FORMAT_BGRA8_SRGB,     FL_SRGB, 4),
};

static const struct { uint8_t bw, bh; } astc_blocks[14] = {
    {4, 4}, {5, 4}, {5, 5}, {6, 5}, {6, 6}, {8, 5}, {8, 6},
    {8, 8}, {10, 5}, {10, 6}, {10, 8}, {10, 10}, {12, 10}, {12, 12}
};

int pdirect_nvn2_format_map(int32_t nvn_format, PdirectNvn2FormatMap *out) {
    if (!out) return 0;
    memset(out, 0, sizeof *out);
    for (int i = 0; i < 4; i++) out->chan[i] = PDIRECT_SEL_SAME;
    out->kind = PDIRECT_NVN2_FMT_UNSUPPORTED;

    if (nvn_format <= 0 || nvn_format > 0x9C) return 0;

    if (nvn_format >= 0x79 && nvn_format <= 0x94) {
        int idx = (nvn_format - 0x79) % 14;
        int srgb = nvn_format >= 0x87;
        out->kind = PDIRECT_NVN2_FMT_ASTC;
        out->pdirect_fmt = srgb ? PDIRECT_FORMAT_RGBA8_SRGB : PDIRECT_FORMAT_RGBA8_UNORM;
        out->is_srgb = (uint8_t)srgb;
        out->astc_bw = astc_blocks[idx].bw;
        out->astc_bh = astc_blocks[idx].bh;
        return 1;
    }

    const FmtRow *r = &fmt_table[nvn_format];
    if (r->pdirect_fmt == PDIRECT_FORMAT_NONE && r->kind == PDIRECT_NVN2_FMT_DIRECT) {
        // Unpopulated entry (0x39 RGBA4, 0x51..0x68, 0x6B..0x6C)
        return 1;
    }

    out->pdirect_fmt   = (PdirectFormat)r->pdirect_fmt;
    out->kind       = (PdirectNvn2FmtKind)r->kind;
    memcpy(out->chan, r->chan, 4);
    out->alpha_one  = (uint8_t)((r->flags & FL_A1) != 0);
    out->is_depth   = (uint8_t)((r->flags & FL_DEPTH) != 0);
    out->is_stencil = (uint8_t)((r->flags & FL_STENCIL) != 0);
    out->is_srgb    = (uint8_t)((r->flags & FL_SRGB) != 0);
    out->is_uint    = (uint8_t)((r->flags & FL_UINT) != 0);
    out->is_sint    = (uint8_t)((r->flags & FL_SINT) != 0);
    out->vtx_bytes  = r->vtx_bytes;
    return 1;
}

PdirectFormat pdirect_nvn2_astc_decoded_format(const PdirectNvn2FormatMap *fm, int decode_to_bc7) {
    if (!fm || fm->kind != PDIRECT_NVN2_FMT_ASTC) return PDIRECT_FORMAT_NONE;
    if (decode_to_bc7) return fm->is_srgb ? PDIRECT_FORMAT_BC7_SRGB : PDIRECT_FORMAT_BC7_UNORM;
    return fm->is_srgb ? PDIRECT_FORMAT_RGBA8_SRGB : PDIRECT_FORMAT_RGBA8_UNORM;
}

int pdirect_nvn2_astc_is_large(const PdirectNvn2TexDesc *td) {
    if (td->flags & PDIRECT_NVN2_TEX_SPARSE) return 1;
    const uint64_t one = (uint64_t)(td->width > 0 ? td->width : 1) * (uint64_t)(td->height > 0 ? td->height : 1);
    return one * (one >= 64u * 64u ? nvn2_layers(td) : 1u) >= 256u * 256u;
}

int pdirect_nvn2_surface_desc(const PdirectNvn2TexDesc *td, int astc_to_bc7, int htile_enable,
                              PdirectSurfaceDesc *out_desc, PdirectNvn2FormatMap *out_fmt) {
    if (!td || !out_desc) return 0;
    PdirectNvn2FormatMap fm;
    if (!pdirect_nvn2_format_map(td->format, &fm)) return 0;

    PdirectFormat pf = fm.pdirect_fmt;
    if (fm.kind == PDIRECT_NVN2_FMT_ASTC) pf = pdirect_nvn2_astc_decoded_format(&fm, astc_to_bc7 && pdirect_nvn2_astc_is_large(td));
    if (pf == PDIRECT_FORMAT_NONE) return 0;

    memset(out_desc, 0, sizeof *out_desc);
    out_desc->format = (uint8_t)pf;

    uint32_t w = td->width ? td->width : 1u;
    uint32_t h = td->height ? td->height : 1u;
    uint32_t d = td->depth ? td->depth : 1u;
    uint32_t mips = td->levels ? td->levels : 1u;
    uint32_t samples = td->samples > 1 ? (uint32_t)td->samples : 1u;

    switch (td->target) {
    case PDIRECT_NVN2_TARGET_1D:
    case PDIRECT_NVN2_TARGET_1D_ARRAY:
        out_desc->type = PDIRECT_2D;
        if (td->target == PDIRECT_NVN2_TARGET_1D_ARRAY) d = h;   // its layers are in the height
        h = 1u;
        break;
    case PDIRECT_NVN2_TARGET_2D:
    case PDIRECT_NVN2_TARGET_2D_ARRAY:
    case PDIRECT_NVN2_TARGET_2D_MS:
    case PDIRECT_NVN2_TARGET_2D_MS_ARRAY:
    case PDIRECT_NVN2_TARGET_RECTANGLE:
        out_desc->type = PDIRECT_2D;
        if (td->target != PDIRECT_NVN2_TARGET_2D_ARRAY && td->target != PDIRECT_NVN2_TARGET_2D_MS_ARRAY) d = 1u;
        break;
    case PDIRECT_NVN2_TARGET_3D:
        out_desc->type = PDIRECT_3D;
        break;
    case PDIRECT_NVN2_TARGET_CUBEMAP:
    case PDIRECT_NVN2_TARGET_CUBEMAP_ARRAY:
        out_desc->type = PDIRECT_CUBE;
        if (d < 6u || td->target == PDIRECT_NVN2_TARGET_CUBEMAP) d = 6u;
        break;
    default:
        return 0;
    }

    if (w > 16384u || h > 16384u || d > 8192u || mips > PDIRECT_MAX_MIPS) return 0;
    if (samples != 1u && samples != 2u && samples != 4u && samples != 8u) return 0;

    int linear = ((td->flags & (PDIRECT_NVN2_TEX_LINEAR | PDIRECT_NVN2_TEX_LINEAR_RT)) != 0) &&
                 out_desc->type == PDIRECT_2D && mips == 1u && samples == 1u &&
                 !fm.is_depth && !fm.is_stencil;

    out_desc->width   = w;
    out_desc->height  = h;
    out_desc->depth   = d;
    out_desc->mips    = (uint8_t)mips;
    out_desc->samples = (uint8_t)samples;
    out_desc->linear  = (uint8_t)linear;
    out_desc->htile   = (uint8_t)(htile_enable && fm.is_depth && !linear && samples <= 4u);

    if (out_fmt) *out_fmt = fm;
    return 1;
}

static uint8_t nvn_swz_to_pdirect(uint32_t s) {
    switch (s) {
    case 0: return PDIRECT_SEL_0;
    case 1: return PDIRECT_SEL_1;
    case 2: return PDIRECT_SEL_R;
    case 3: return PDIRECT_SEL_G;
    case 4: return PDIRECT_SEL_B;
    case 5: return PDIRECT_SEL_A;
    default: return PDIRECT_SEL_SAME;
    }
}

static uint8_t resolve_sel(const uint8_t base[4], uint8_t req) {
    switch (req) {
    case PDIRECT_SEL_R: return base[0];
    case PDIRECT_SEL_G: return base[1];
    case PDIRECT_SEL_B: return base[2];
    case PDIRECT_SEL_A: return base[3];
    case PDIRECT_SEL_0: return PDIRECT_SEL_0;
    case PDIRECT_SEL_1: return PDIRECT_SEL_1;
    default:         return PDIRECT_SEL_SAME;
    }
}

int pdirect_nvn2_texture_view(const PdirectNvn2TexDesc *td, const PdirectNvn2View *view, int astc_to_bc7,
                              PdirectTextureView *out_view) {
    if (!td || !out_view) return 0;
    memset(out_view, 0, sizeof *out_view);

    int32_t fmt_nvn = (view && view->set_format && view->format) ? (int32_t)view->format : td->format;
    PdirectNvn2FormatMap fm;
    if (!pdirect_nvn2_format_map(fmt_nvn, &fm)) return 0;
    PdirectFormat pf = (fm.kind == PDIRECT_NVN2_FMT_ASTC) ? pdirect_nvn2_astc_decoded_format(&fm, astc_to_bc7 && pdirect_nvn2_astc_is_large(td)) : fm.pdirect_fmt;
    if (pf == PDIRECT_FORMAT_NONE) return 0;

    int32_t tgt = (view && view->set_target) ? (int32_t)view->target : td->target;
    switch (tgt) {
    case PDIRECT_NVN2_TARGET_1D:
    case PDIRECT_NVN2_TARGET_2D:
    case PDIRECT_NVN2_TARGET_2D_MS:
    case PDIRECT_NVN2_TARGET_RECTANGLE:
        out_view->type = PDIRECT_VIEW_2D;
        break;
    case PDIRECT_NVN2_TARGET_1D_ARRAY:
    case PDIRECT_NVN2_TARGET_2D_ARRAY:
    case PDIRECT_NVN2_TARGET_2D_MS_ARRAY:
        out_view->type = PDIRECT_VIEW_2D_ARRAY;
        break;
    case PDIRECT_NVN2_TARGET_3D:
        out_view->type = PDIRECT_VIEW_3D;
        break;
    case PDIRECT_NVN2_TARGET_CUBEMAP:
    case PDIRECT_NVN2_TARGET_CUBEMAP_ARRAY:
        out_view->type = PDIRECT_VIEW_CUBE;
        break;
    default:
        return 0;
    }

    out_view->format = (uint8_t)pf;
    if (view && view->set_levels) {
        out_view->first_mip = view->base_level;
        out_view->mips = view->nlevels;
    }
    if (view && view->set_layers) {
        out_view->first_layer = view->min_layer;
        out_view->layers = view->nlayers;
    }
    if (view && view->set_dsmode && view->dsmode == 1) {
        out_view->stencil = 1;
    }

    // Step 1: format-level channel remap + alpha_one
    uint8_t base[4] = {PDIRECT_SEL_R, PDIRECT_SEL_G, PDIRECT_SEL_B, PDIRECT_SEL_A};
    for (int i = 0; i < 4; i++) {
        if (fm.chan[i] != PDIRECT_SEL_SAME) base[i] = fm.chan[i];
    }
    if (fm.alpha_one || fm.kind == PDIRECT_NVN2_FMT_RGB3_EXPAND) base[3] = PDIRECT_SEL_1;

    // Step 2: texture-level swizzle (all zeros = identity default)
    uint8_t tex_stage[4];
    if (td->swizzle_r == 0 && td->swizzle_g == 0 && td->swizzle_b == 0 && td->swizzle_a == 0) {
        memcpy(tex_stage, base, 4);
    } else {
        uint8_t ts[4] = {
            nvn_swz_to_pdirect(td->swizzle_r), nvn_swz_to_pdirect(td->swizzle_g),
            nvn_swz_to_pdirect(td->swizzle_b), nvn_swz_to_pdirect(td->swizzle_a)
        };
        for (int i = 0; i < 4; i++) tex_stage[i] = resolve_sel(base, ts[i]);
    }

    // Step 3: optional view-level swizzle composed over texture swizzle
    if (view && view->set_swizzle) {
        for (int i = 0; i < 4; i++) {
            out_view->sel[i] = resolve_sel(tex_stage, nvn_swz_to_pdirect(view->swz[i]));
        }
    } else {
        memcpy(out_view->sel, tex_stage, 4);
    }

    return 1;
}

static uint8_t nvn_wrap_to_pdirect(uint8_t w) {
    switch (w) {
    case 0: return PDIRECT_CLAMP;      // CLAMP: as the reference backend, to the edge
    case 1: return PDIRECT_WRAP;       // REPEAT
    case 2: return PDIRECT_MIRROR_ONCE; // MIRROR_CLAMP
    case 3: return PDIRECT_MIRROR_ONCE; // MIRROR_CLAMP_TO_EDGE
    case 4: return PDIRECT_CLAMP_BORDER; // MIRROR_CLAMP_TO_BORDER
    case 5: return PDIRECT_CLAMP_BORDER; // CLAMP_TO_BORDER
    case 6: return PDIRECT_MIRROR;     // MIRRORED_REPEAT
    case 7: return PDIRECT_CLAMP;      // CLAMP_TO_EDGE
    default: return PDIRECT_CLAMP;
    }
}

void pdirect_nvn2_sampler_desc(const PdirectNvn2SampPar *sp, PdirectSamplerDesc *out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (!sp) return;

    out->wrap[0] = nvn_wrap_to_pdirect(sp->ws);
    out->wrap[1] = nvn_wrap_to_pdirect(sp->wt);
    out->wrap[2] = nvn_wrap_to_pdirect(sp->wr);
    out->mag_linear = (uint8_t)(sp->magf == 1);

    switch (sp->minf) {
    case 0: out->min_linear = 0; out->mip_filter = PDIRECT_MIP_NONE;   break; // NEAREST
    case 1: out->min_linear = 1; out->mip_filter = PDIRECT_MIP_NONE;   break; // LINEAR
    case 2: out->min_linear = 0; out->mip_filter = PDIRECT_MIP_POINT;  break; // NEAREST_MIPMAP_NEAREST
    case 3: out->min_linear = 1; out->mip_filter = PDIRECT_MIP_POINT;  break; // LINEAR_MIPMAP_NEAREST
    case 4: out->min_linear = 0; out->mip_filter = PDIRECT_MIP_LINEAR; break; // NEAREST_MIPMAP_LINEAR
    case 5: out->min_linear = 1; out->mip_filter = PDIRECT_MIP_LINEAR; break; // LINEAR_MIPMAP_LINEAR
    default: out->min_linear = 1; out->mip_filter = PDIRECT_MIP_LINEAR; break;
    }

    uint8_t aniso_log2 = 0;
    if (sp->aniso >= 16.0f)      aniso_log2 = 4;
    else if (sp->aniso >= 8.0f)  aniso_log2 = 3;
    else if (sp->aniso >= 4.0f)  aniso_log2 = 2;
    else if (sp->aniso >= 2.0f)  aniso_log2 = 1;
    out->aniso_log2 = aniso_log2;

    if (sp->cmp_mode != 0) {
        out->compare = (uint8_t)pdirect_nvn2_compare(sp->cmp_func);
    } else {
        out->compare = PDIRECT_CMP_NEVER;
    }

    if (sp->reduction == 1)      out->reduce = PDIRECT_REDUCE_MIN;
    else if (sp->reduction == 2) out->reduce = PDIRECT_REDUCE_MAX;
    else                         out->reduce = PDIRECT_REDUCE_AVERAGE;

    // Border color classification (CLEAR 0,0,0,0 / BLACK 0,0,0,1 / WHITE 1,1,1,1)
    if (sp->border[0] > 0.5f && sp->border[1] > 0.5f && sp->border[2] > 0.5f) {
        out->border = PDIRECT_BORDER_WHITE;
    } else if (sp->border[3] > 0.5f) {
        out->border = PDIRECT_BORDER_BLACK;
    } else {
        out->border = PDIRECT_BORDER_CLEAR;
    }

    out->min_lod  = sp->lod_min;
    out->max_lod  = sp->lod_max;
    out->lod_bias = sp->lod_bias;
}

PdirectCompare pdirect_nvn2_compare(uint32_t nvn_func) {
    switch (nvn_func) {
    case 1: return PDIRECT_CMP_NEVER;
    case 2: return PDIRECT_CMP_LESS;
    case 3: return PDIRECT_CMP_EQUAL;
    case 4: return PDIRECT_CMP_LEQUAL;
    case 5: return PDIRECT_CMP_GREATER;
    case 6: return PDIRECT_CMP_NOT_EQUAL;
    case 7: return PDIRECT_CMP_GEQUAL;
    case 8: return PDIRECT_CMP_ALWAYS;
    default: return PDIRECT_CMP_ALWAYS;
    }
}

PdirectStencilOp pdirect_nvn2_stencil_op(uint32_t nvn_op) {
    switch (nvn_op) {
    case 1: return PDIRECT_ST_KEEP;
    case 2: return PDIRECT_ST_ZERO;
    case 3: return PDIRECT_ST_REPLACE;
    case 4: return PDIRECT_ST_INC_CLAMP;
    case 5: return PDIRECT_ST_DEC_CLAMP;
    case 6: return PDIRECT_ST_INVERT;
    case 7: return PDIRECT_ST_INC_WRAP;
    case 8: return PDIRECT_ST_DEC_WRAP;
    default: return PDIRECT_ST_KEEP;
    }
}

PdirectBlendFactor pdirect_nvn2_blend_factor(uint32_t nvn_bf) {
    switch (nvn_bf) {
    case 0x01: return PDIRECT_BF_ZERO;
    case 0x02: return PDIRECT_BF_ONE;
    case 0x03: return PDIRECT_BF_SRC_COLOR;
    case 0x04: return PDIRECT_BF_INV_SRC_COLOR;
    case 0x05: return PDIRECT_BF_SRC_ALPHA;
    case 0x06: return PDIRECT_BF_INV_SRC_ALPHA;
    case 0x07: return PDIRECT_BF_DST_ALPHA;
    case 0x08: return PDIRECT_BF_INV_DST_ALPHA;
    case 0x09: return PDIRECT_BF_DST_COLOR;
    case 0x0A: return PDIRECT_BF_INV_DST_COLOR;
    case 0x0B: return PDIRECT_BF_SRC_ALPHA_SATURATE;
    case 0x10: return PDIRECT_BF_SRC1_COLOR;
    case 0x11: return PDIRECT_BF_INV_SRC1_COLOR;
    case 0x12: return PDIRECT_BF_SRC1_ALPHA;
    case 0x13: return PDIRECT_BF_INV_SRC1_ALPHA;
    case 0x61: return PDIRECT_BF_CONST_COLOR;
    case 0x62: return PDIRECT_BF_INV_CONST_COLOR;
    case 0x63: return PDIRECT_BF_CONST_ALPHA;
    case 0x64: return PDIRECT_BF_INV_CONST_ALPHA;
    default:   return PDIRECT_BF_ONE;
    }
}

PdirectBlendOp pdirect_nvn2_blend_op(uint32_t nvn_eq) {
    switch (nvn_eq) {
    case 1: return PDIRECT_BO_ADD;
    case 2: return PDIRECT_BO_SUBTRACT;
    case 3: return PDIRECT_BO_REV_SUBTRACT;
    case 4: return PDIRECT_BO_MIN;
    case 5: return PDIRECT_BO_MAX;
    default: return PDIRECT_BO_ADD;
    }
}

uint8_t pdirect_nvn2_logic_op_rop3(uint32_t nvn_logic_op) {
    // AMD GFX10 ROP3 codes for GL/NVN logic ops (PdirectPipelineDesc uses 0 as shorthand for COPY 0xCC).
    static const uint8_t rop3[16] = {
        0x00, 0x88, 0x44, 0x00, // CLEAR, AND, AND_REVERSE, COPY(0 -> 0xCC)
        0x22, 0xAA, 0x66, 0xEE, // AND_INVERTED, NOOP, XOR, OR
        0x11, 0x99, 0x55, 0xDD, // NOR, EQUIV, INVERT, OR_REVERSE
        0x33, 0xBB, 0x77, 0xFF  // COPY_INVERTED, OR_INVERTED, NAND, SET
    };
    return nvn_logic_op < 16u ? rop3[nvn_logic_op] : 0u;
}

int pdirect_nvn2_topology(int32_t nvn_prim, PdirectTopology *out_topo, int *out_needs_quad_emul) {
    if (out_needs_quad_emul) *out_needs_quad_emul = 0;
    if (!out_topo) return 0;
    switch (nvn_prim) {
    case 0: *out_topo = PDIRECT_POINTS;         return 1;
    case 1: *out_topo = PDIRECT_LINES;          return 1;
    case 3: *out_topo = PDIRECT_LINE_STRIP;     return 1;
    case 4: *out_topo = PDIRECT_TRIANGLES;      return 1;
    case 5: *out_topo = PDIRECT_TRIANGLE_STRIP; return 1;
    case 6: *out_topo = PDIRECT_TRIANGLE_FAN;   return 1;
    case 7: // NVN_DRAW_PRIMITIVE_QUADS: expand via quad-to-triangle index buffer in L2
        *out_topo = PDIRECT_TRIANGLES;
        if (out_needs_quad_emul) *out_needs_quad_emul = 1;
        return 1;
    default:
        *out_topo = PDIRECT_TRIANGLES;
        return 0;
    }
}

int pdirect_nvn2_pipeline_desc(const PdirectNvn2GfxState *st, PdirectPipelineDesc *out, int *out_needs_quad_emul) {
    if (!st || !out) return 0;
    memset(out, 0, sizeof *out);

    out->vs = st->vs;
    out->ps = st->ps;

    out->depth_test    = (uint8_t)st->ds_st.dt;
    out->depth_write   = (uint8_t)st->ds_st.dw;
    out->depth_compare = (uint8_t)pdirect_nvn2_compare(st->ds_st.df);
    out->depth_clamp   = (uint8_t)(st->depth_clamp != 0);
    out->flat_last     = 1;                                              // NVN's default, and the only mode the front end takes
    out->depth_bias    = (uint8_t)(st->poly_st.offset_en >> (st->poly_st.mode < 2 ? st->poly_st.mode : 2) & 1);   // one bit each for points, lines and filled triangles

    out->stencil_test    = (uint8_t)st->ds_st.st;
    out->front.compare   = (uint8_t)pdirect_nvn2_compare(st->ds_st.sf_f);
    out->front.fail      = (uint8_t)pdirect_nvn2_stencil_op(st->ds_st.fail_f);
    out->front.depth_fail = (uint8_t)pdirect_nvn2_stencil_op(st->ds_st.zfail_f);
    out->front.pass      = (uint8_t)pdirect_nvn2_stencil_op(st->ds_st.zpass_f);
    out->back.compare    = (uint8_t)pdirect_nvn2_compare(st->ds_st.sf_b);
    out->back.fail       = (uint8_t)pdirect_nvn2_stencil_op(st->ds_st.fail_b);
    out->back.depth_fail = (uint8_t)pdirect_nvn2_stencil_op(st->ds_st.zfail_b);
    out->back.pass       = (uint8_t)pdirect_nvn2_stencil_op(st->ds_st.zpass_b);

    // NVN face cull: 0 none, 1 front, 2 back, 3 front_and_back; front: 0 CW, 1 CCW
    out->cull_front = (uint8_t)((st->poly_st.cull & 1u) != 0);
    out->cull_back  = (uint8_t)((st->poly_st.cull & 2u) != 0);
    out->front_cw   = (uint8_t)(st->poly_st.front == 0);

    PdirectTopology topo = PDIRECT_TRIANGLES;
    int ok = pdirect_nvn2_topology(st->prim, &topo, out_needs_quad_emul);
    out->topology = (uint8_t)topo;
    out->restart  = (uint8_t)(st->prim_restart != 0);
    out->alpha_to_coverage = (uint8_t)(st->ms_st.a2c != 0);
    out->rop3_on = st->color_st.logic_op != 3;            // 3: copy
    out->rop3 = out->rop3_on ? pdirect_nvn2_logic_op_rop3(st->color_st.logic_op) : 0;

    int n = st->color_target_count;
    if (n <= 0 || st->color_present_mask == 0) {
        out->color_targets = PDIRECT_NO_COLOR;
    } else {
        if (n > 8) n = 8;
        out->color_targets = (uint8_t)n;
        for (int i = 0; i < n; i++) {
            uint8_t present = (uint8_t)((st->color_present_mask >> i) & 1u);
            if (!present) {
                // Sparse MRT hole: mask off all writes on this slot.
                out->blend[i].no_write = 0xFu;
                continue;
            }
            uint32_t write_mask = (st->chmask_st.mask >> (i * 4)) & 0xFu;
            out->blend[i].no_write = (uint8_t)((~write_mask) & 0xFu);
            if (st->color_st.blend_en & (1u << i)) {
                const PdirectNvn2BlendSt *b = &st->blend_st[i];
                out->blend[i].enable    = 1;
                out->blend[i].src       = (uint8_t)pdirect_nvn2_blend_factor((uint32_t)b->src_rgb);
                out->blend[i].dst       = (uint8_t)pdirect_nvn2_blend_factor((uint32_t)b->dst_rgb);
                out->blend[i].op        = (uint8_t)pdirect_nvn2_blend_op((uint32_t)b->eq_rgb);
                out->blend[i].src_alpha = (uint8_t)pdirect_nvn2_blend_factor((uint32_t)b->src_a);
                out->blend[i].dst_alpha = (uint8_t)pdirect_nvn2_blend_factor((uint32_t)b->dst_a);
                out->blend[i].op_alpha  = (uint8_t)pdirect_nvn2_blend_op((uint32_t)b->eq_a);
            }
        }
    }
    return ok;
}

void pdirect_nvn2_barrier_access(int32_t nvn_barrier_bits, uint32_t *out_from, uint32_t *out_to) {
    uint32_t from = 0, to = 0;
    // NVNbarrierBits:
    //   0x01 ORDER_PRIMITIVES, 0x02 ORDER_FRAGMENTS, 0x04 ORDER_FRAGMENTS_TILED,
    //   0x08 ORDER_INDIRECT_DATA, 0x10 INVALIDATE_TEXTURE, 0x20 INVALIDATE_SHADER,
    //   0x40 INVALIDATE_TEXTURE_DESCRIPTOR, 0x80 INVALIDATE_ZCULL
    if (nvn_barrier_bits & (0x01 | 0x02 | 0x04)) {
        from |= PDIRECT_ACCESS_COLOR | PDIRECT_ACCESS_DEPTH | PDIRECT_ACCESS_SHADER_WRITE;
        to   |= PDIRECT_ACCESS_COLOR | PDIRECT_ACCESS_DEPTH | PDIRECT_ACCESS_SHADER_READ;
    }
    if (nvn_barrier_bits & 0x08) {
        from |= PDIRECT_ACCESS_SHADER_WRITE | PDIRECT_ACCESS_COPY_WRITE;
        to   |= PDIRECT_ACCESS_INDIRECT;
    }
    if (nvn_barrier_bits & (0x10 | 0x40)) {
        from |= PDIRECT_ACCESS_COLOR | PDIRECT_ACCESS_DEPTH | PDIRECT_ACCESS_SHADER_WRITE | PDIRECT_ACCESS_COPY_WRITE;
        to   |= PDIRECT_ACCESS_SHADER_READ;
    }
    if (nvn_barrier_bits & 0x20) {
        from |= PDIRECT_ACCESS_SHADER_WRITE | PDIRECT_ACCESS_COPY_WRITE;
        to   |= PDIRECT_ACCESS_SHADER_READ | PDIRECT_ACCESS_SHADER_WRITE;
    }
    if (nvn_barrier_bits & 0x80) {
        from |= PDIRECT_ACCESS_DEPTH;
        to   |= PDIRECT_ACCESS_DEPTH;
    }
    if (!from && !to) {
        from = PDIRECT_ACCESS_COLOR | PDIRECT_ACCESS_DEPTH | PDIRECT_ACCESS_SHADER_WRITE;
        to   = PDIRECT_ACCESS_SHADER_READ;
    }
    if (out_from) *out_from = from;
    if (out_to)   *out_to   = to;
}

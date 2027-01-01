// NVN2 formats, descriptors and state in the core library's terms. Pure functions.
#pragma once
#include "pdirect/nvn2_oplog.h"
#include "pdirect/pdirect.h"

typedef enum {
    PDIRECT_NVN2_FMT_DIRECT = 0,    // Maps directly to PdirectFormat
    PDIRECT_NVN2_FMT_SWIZZLE,       // Maps to PdirectFormat with component remap / alpha=1 swizzle
    PDIRECT_NVN2_FMT_DEPTH_PROMOTED, // D24 -> D32F or D24S8 -> D32F_S8
    PDIRECT_NVN2_FMT_ASTC,          // No HW ASTC: decode to RGBA8 or BC1/BC7
    PDIRECT_NVN2_FMT_RGB3_EXPAND,   // 3-component format (native V# for RGB32F; expand to 4-comp for tex)
    PDIRECT_NVN2_FMT_VTX_ONLY,      // Supported for vertex fetch V# (e.g., RGB10A2SN), not PdirectFormat yet
    PDIRECT_NVN2_FMT_UNSUPPORTED    // UI2F / I2F or unknown
} PdirectNvn2FmtKind;

typedef struct {
    PdirectFormat       pdirect_fmt; // PDIRECT_FORMAT_NONE if VTX_ONLY / UNSUPPORTED (or fallback for ASTC)
    PdirectNvn2FmtKind  kind;
    uint8_t          chan[4];        // PdirectSel remap before user/view swizzle (PDIRECT_SEL_SAME if identity)
    uint8_t          alpha_one;      // 1 for RGBX / BGRX / RGB5 / BGR5 (alpha forced to 1)
    uint8_t          is_depth;       // 1 if format has depth
    uint8_t          is_stencil;     // 1 if format has stencil
    uint8_t          is_srgb;        // 1 if sRGB
    uint8_t          is_uint;        // 1 if unsigned integer format
    uint8_t          is_sint;        // 1 if signed integer format
    uint8_t          astc_bw;        // ASTC block width (0 if not ASTC)
    uint8_t          astc_bh;        // ASTC block height (0 if not ASTC)
    uint8_t          vtx_bytes;      // Element byte size for vertex attributes (0 if not a vertex format)
} PdirectNvn2FormatMap;

// Map any NVNformat (0x00..0x9C) to pdirect format metadata. Always returns 1 for valid enums, 0 for unknown.
int pdirect_nvn2_format_map(int32_t nvn_format, PdirectNvn2FormatMap *out);

// Map an ASTC format to its decoded PdirectFormat (bc7=1 -> BC7, else RGBA8).
PdirectFormat pdirect_nvn2_astc_decoded_format(const PdirectNvn2FormatMap *fm, int decode_to_bc7);

// Whether an ASTC texture is worth compressing again: from 256 x 256 texels on, the layers of an array or a cube counted together
// unless one is under 64 x 64. The small ones are icons and lookup tables: BC7 costs them more quality than it saves memory. A sparse one
// always is, as its pages hold blocks. The rule, but for the sparse ones, is that of the first target's Vulkan backend.
int pdirect_nvn2_astc_is_large(const PdirectNvn2TexDesc *td);

// Translate NVN2 texture description to PdirectSurfaceDesc.
// astc_to_bc7: 0 -> RGBA8 for every ASTC texture, 1 -> BC7 for those of pdirect_nvn2_astc_is_large, RGBA8 for the others.
// htile_enable: 1 to enable HTILE on eligible depth surfaces.
// Returns 1 on success, 0 if format/dimensions cannot form a PdirectSurfaceDesc.
int pdirect_nvn2_surface_desc(const PdirectNvn2TexDesc *td, int astc_to_bc7, int htile_enable,
                              PdirectSurfaceDesc *out_desc, PdirectNvn2FormatMap *out_fmt);

// Translate NVN2 texture + optional view to PdirectTextureView, composing base swizzle, format remap,
// alpha-one clamping, and view overrides. Returns 1 on success, 0 on unsupported format/target.
int pdirect_nvn2_texture_view(const PdirectNvn2TexDesc *td, const PdirectNvn2View *view, int astc_to_bc7,
                              PdirectTextureView *out_view);

// Translate NVN2 sampler parameters to PdirectSamplerDesc.
void pdirect_nvn2_sampler_desc(const PdirectNvn2SampPar *sp, PdirectSamplerDesc *out);

// Enum translations.
PdirectCompare     pdirect_nvn2_compare(uint32_t nvn_func);
PdirectStencilOp   pdirect_nvn2_stencil_op(uint32_t nvn_op);
PdirectBlendFactor pdirect_nvn2_blend_factor(uint32_t nvn_bf);
PdirectBlendOp     pdirect_nvn2_blend_op(uint32_t nvn_eq);
uint8_t         pdirect_nvn2_logic_op_rop3(uint32_t nvn_logic_op);

// Translate NVNdrawPrimitive to PdirectTopology.
// Returns 1 on direct hardware topology; sets *out_needs_quad_emul = 1 for QUADS (returns PDIRECT_TRIANGLES).
int pdirect_nvn2_topology(int32_t nvn_prim, PdirectTopology *out_topo, int *out_needs_quad_emul);

// Pack full NVN2 graphics state into a PdirectPipelineDesc.
typedef struct {
    const PdirectShaderCode *vs;
    const PdirectShaderCode *ps;
    PdirectNvn2ColorSt            color_st;
    PdirectNvn2ChmaskSt           chmask_st;
    PdirectNvn2BlendSt            blend_st[8];
    PdirectNvn2MsSt               ms_st;
    PdirectNvn2PolySt             poly_st;
    PdirectNvn2DsSt               ds_st;
    int32_t               prim;
    int32_t               prim_restart;
    int32_t               depth_clamp;
    int32_t               color_target_count; // 0..8
    uint8_t               color_present_mask; // bit i = 1 if color[i] != NULL (handles MRT holes)
} PdirectNvn2GfxState;

int pdirect_nvn2_pipeline_desc(const PdirectNvn2GfxState *st, PdirectPipelineDesc *out, int *out_needs_quad_emul);

// Translate NVNbarrierBits into lean PdirectAccess (from, to) masks.
void pdirect_nvn2_barrier_access(int32_t nvn_barrier_bits, uint32_t *out_from, uint32_t *out_to);

// Images: how they lie in memory, and the words that describe them to the GPU. Pure functions, no device needed.
//
// Colour images and textures are 64KB_R_X, depth and stencil 64KB_Z_X, as docs/architecture.md section 8 decides; linear is
// for transfers. The results equal Mesa's addrlib and ac_descriptors.c (tests/host/test_surface.c).
#pragma once
#include <stdint.h>

#include "pdirect/formats.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { PDIRECT_2D, PDIRECT_3D, PDIRECT_CUBE } PdirectSurfaceType; // 1D is 2D with height 1
enum { PDIRECT_MAX_MIPS = 15 };

typedef struct {
    uint8_t format, type;           // PdirectFormat, PdirectSurfaceType
    uint8_t mips, samples;          // samples: 1, 2, 4 or 8, then one mip and PDIRECT_2D only
    uint8_t linear;                 // 2D, one mip, one sample, not depth
    uint8_t htile;                  // depth only: keep the compression data the depth unit writes. The texture unit reads it too
    uint32_t width, height;         // in pixels, up to 16384
    uint32_t depth;                 // slices of a 3D image, layers of the others (6 a cube), up to 8192
} PdirectSurfaceDesc;

typedef struct {                    // one plane; x, y and pitch count elements: pixels, or 4 x 4 blocks of a BC format
    uint64_t offset, slice_bytes;   // from the image's address; between two slices
    uint64_t mip_offset[PDIRECT_MAX_MIPS]; // in the slice. Mips from first_tail on share one block
    uint32_t mip_pitch[PDIRECT_MAX_MIPS];
    uint8_t sw_mode, bytes_log2, block_w_log2, block_h_log2, first_tail, samples_log2;
} PdirectPlane;

typedef struct {
    PdirectSurfaceDesc desc;
    PdirectPlane plane[2];          // colour or depth; stencil of D32_FLOAT_S8_UINT
    uint64_t htile_offset, htile_slice_bytes, htile_bytes;   // 0 without
    uint64_t bytes;
    uint32_t align, plane_count;
} PdirectSurface;

int pdirect_surface_layout(const PdirectSurfaceDesc *d, PdirectSurface *out); // 0 if the GPU has no such image

// The offset of one element from the image's address
uint64_t pdirect_surface_offset(const PdirectSurface *s, int plane, uint32_t mip, uint32_t x, uint32_t y, uint32_t slice, uint32_t sample);
void pdirect_mip_size(const PdirectSurface *s, int plane, uint32_t mip, uint32_t *w, uint32_t *h); // in elements
// One mip of one slice between plain rows and the image. For loading and tests: the CPU does it element by element.
void pdirect_surface_write(const PdirectSurface *s, int plane, uint32_t mip, uint32_t slice, void *image, const void *rows, uint32_t row_bytes);
void pdirect_surface_read(const PdirectSurface *s, int plane, uint32_t mip, uint32_t slice, const void *image, void *rows, uint32_t row_bytes);

// ---- descriptors ----

typedef enum { PDIRECT_SEL_SAME, PDIRECT_SEL_R, PDIRECT_SEL_G, PDIRECT_SEL_B, PDIRECT_SEL_A, PDIRECT_SEL_0, PDIRECT_SEL_1 } PdirectSel; // SAME: red for red, ...
typedef enum { PDIRECT_VIEW_2D, PDIRECT_VIEW_2D_ARRAY, PDIRECT_VIEW_3D, PDIRECT_VIEW_CUBE } PdirectViewType; // CUBE: arrays of cubes too
typedef struct {
    uint8_t type, format;           // PdirectViewType; format 0: the image's own. Another one must have the same element size
    uint8_t first_mip, mips;        // mips 0: all from first_mip on
    uint8_t stencil;                // read the stencil plane
    uint8_t sel[4];                 // PdirectSel, of the format's channels: those it lacks are 0, and alpha 1. Depth and stencil are red
    uint16_t first_layer, layers;   // layers 0: all from first_layer on
} PdirectTextureView;
int pdirect_texture_desc(uint32_t t[8], const PdirectSurface *s, uint64_t gpu, const PdirectTextureView *v); // T#; 0 if it cannot be
// One mip of one slice as an array of one layer, to load and store every bit: elements as unsigned integers, the blocks of a
// compressed format as texels. Its first element is at origin. Not for images with samples, HTILE, two planes or linear rows.
// A view of the whole image will not do: the GPU halves the blocks of mip 0, and for many sizes a mip has one more than that.
int pdirect_mip_desc(uint32_t t[8], const PdirectSurface *s, uint64_t gpu, uint32_t mip, uint32_t slice, uint32_t origin[2]);

typedef enum { PDIRECT_WRAP, PDIRECT_MIRROR, PDIRECT_CLAMP, PDIRECT_MIRROR_ONCE, PDIRECT_CLAMP_BORDER = 6 } PdirectWrap;
typedef enum { PDIRECT_MIP_NONE, PDIRECT_MIP_POINT, PDIRECT_MIP_LINEAR } PdirectMipFilter;
typedef enum { PDIRECT_BORDER_CLEAR, PDIRECT_BORDER_BLACK, PDIRECT_BORDER_WHITE } PdirectBorder;
typedef enum { PDIRECT_REDUCE_AVERAGE, PDIRECT_REDUCE_MIN, PDIRECT_REDUCE_MAX } PdirectReduce;
typedef struct {
    uint8_t wrap[3];                // PdirectWrap
    uint8_t mag_linear, min_linear, mip_filter;
    uint8_t aniso_log2;             // 0 to 4: 1x to 16x
    uint8_t compare;                // PdirectCompare, for shadow lookups
    uint8_t cube_seams;             // 1: do not filter across the edges of a cube
    uint8_t border, reduce;
    float min_lod, max_lod, lod_bias;
} PdirectSamplerDesc;
void pdirect_sampler_desc(uint32_t s[4], const PdirectSamplerDesc *d);

// ---- what the colour and depth units need: register values, for pdirect_set_targets ----

typedef struct { uint32_t base, view, info, attrib, attrib2, attrib3, base_hi; } PdirectColorRegs;
typedef struct { uint32_t z_base, s_base, view, size, z_info, s_info, htile_base, htile_surface, z_hi, s_hi, htile_hi; } PdirectDepthRegs;
int pdirect_color_regs(PdirectColorRegs *r, const PdirectSurface *s, uint64_t gpu, uint8_t format, uint32_t mip, uint32_t layer, uint32_t layers);
int pdirect_depth_regs(PdirectDepthRegs *r, const PdirectSurface *s, uint64_t gpu, uint32_t mip, uint32_t layer, uint32_t layers);

typedef struct { uint8_t bytes, block_log2, target, blend, depth, stencil; } PdirectFormatInfo;
PdirectFormatInfo pdirect_format_info(uint8_t format);

#ifdef __cplusplus
}
#endif

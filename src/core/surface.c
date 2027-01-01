// Layouts and descriptors. The rules are those of Mesa's addrlib (Gfx10Lib) for 16 pipes, 64 KiB blocks and thin tiling.
#include "pdirect/surface.h"
#include "pdirect/pdirect.h"

#include <string.h>

#include "../pm4/regs.h"

enum { TARGET = 1, BLEND = 2, DEPTH = 4, STENCIL = 8, NO_ALPHA = 16 };
typedef struct { uint8_t bytes, block; uint16_t image; uint8_t cb, number, swap, db, border, flags; uint16_t swizzle; } Format;
static const Format FORMAT[PDIRECT_FORMAT_COUNT_] = {
#define F(name, ...) [PDIRECT_FORMAT_##name] = {__VA_ARGS__},
#include "formats.inc"
#undef F
};
typedef struct { uint16_t x[10], y[10], slice[4], sample[3]; } Swizzle;
static const Swizzle SWIZZLE[2 * 5 * 4] = {                    // by tiling, element size and samples
#include "swizzle.inc"
};
enum { SW_LINEAR = 0, SW_64KB_Z_X = 24, SW_64KB_R_X = 27, BLOCK = 65536, TAIL_MIPS = 12, HTILE_W = 1024, HTILE_H = 512, HTILE_BLOCK = 32768 };

static uint32_t up(uint32_t v, uint32_t a) { return (v + a - 1) & ~(a - 1); }
static uint32_t log2_of(uint32_t v) { return 31 - (uint32_t)__builtin_clz(v); }
static uint32_t least1(uint32_t v) { return v ? v : 1; }

PdirectFormatInfo pdirect_format_info(uint8_t f) {
    if (f >= PDIRECT_FORMAT_COUNT_) f = 0;
    const Format *i = &FORMAT[f];
    return (PdirectFormatInfo){i->bytes, i->block, !!(i->flags & TARGET), !!(i->flags & BLEND), !!(i->flags & DEPTH), !!(i->flags & STENCIL)};
}

// A mip's place in memory rounds its size up at each halving, although the mip itself rounds down
static uint32_t halved(uint32_t v, uint32_t mip) { return (v + (1u << mip) - 1) >> mip; }
static uint32_t elements(uint32_t pixels, uint32_t block_log2) { return (pixels + (1u << block_log2) - 1) >> block_log2; }

static void plane_layout(const PdirectSurfaceDesc *d, PdirectPlane *p, uint32_t bytes, uint32_t block_log2, int zs) {
    uint32_t w = elements(d->width, block_log2), h = elements(d->height, block_log2);
    p->bytes_log2 = (uint8_t)log2_of(bytes), p->samples_log2 = (uint8_t)log2_of(d->samples);
    p->first_tail = d->mips;
    if (d->linear) {
        p->mip_pitch[0] = up(w, 256 / bytes);
        p->slice_bytes = (uint64_t)p->mip_pitch[0] * h * bytes;
        return;
    }
    p->sw_mode = zs ? SW_64KB_Z_X : SW_64KB_R_X;
    uint32_t in_block = 16u - p->bytes_log2 - p->samples_log2;
    p->block_w_log2 = (uint8_t)((in_block + !(p->samples_log2 & 1)) / 2), p->block_h_log2 = (uint8_t)(in_block - p->block_w_log2);
    uint32_t bw = 1u << p->block_w_log2, bh = 1u << p->block_h_log2;
    // Small enough mips share the last block. Depth units want 8 and 16-bit tails smaller than the block allows.
    uint32_t tail_w = bw / 2, tail_h = bh;
    if (zs && bytes <= 2) tail_w /= 2, tail_h /= bytes == 1 ? 2 : 1;
    if (d->mips > 1)
        for (uint32_t m = 0; m < d->mips; m++)
            if (halved(w, m) <= tail_w && halved(h, m) <= tail_h && d->mips - m <= TAIL_MIPS) {
                p->first_tail = (uint8_t)m;
                break;
            }
    uint64_t at = p->first_tail < d->mips ? BLOCK : 0;               // the tail comes first, then the mips, smallest first
    for (uint32_t m = d->mips; m--;) {
        p->mip_pitch[m] = up(halved(w, m), bw);
        if (m >= p->first_tail) continue;
        p->mip_offset[m] = at;
        at += (uint64_t)(p->mip_pitch[m] >> p->block_w_log2) * (up(halved(h, m), bh) >> p->block_h_log2) * BLOCK;
    }
    p->slice_bytes = at;
}

int pdirect_surface_layout(const PdirectSurfaceDesc *d, PdirectSurface *s) {
    memset(s, 0, sizeof *s);
    if (!d->format || d->format >= PDIRECT_FORMAT_COUNT_ || d->type > PDIRECT_CUBE || !d->width || !d->height || d->width > 16384 || d->height > 16384 ||
        !d->depth || d->depth > 8192 || !d->mips || d->mips > PDIRECT_MAX_MIPS || !d->samples || d->samples > 8 || d->samples & (d->samples - 1))
        return 0;
    const Format *f = &FORMAT[d->format];
    int zs = f->flags & (DEPTH | STENCIL);
    uint32_t largest = d->width > d->height ? d->width : d->height;
    if (d->type == PDIRECT_3D && d->depth > largest) largest = d->depth;
    if (d->mips > log2_of(largest) + 1) return 0;
    if (d->samples > 1 && (d->mips > 1 || d->type != PDIRECT_2D || f->block || d->linear)) return 0;
    if (d->linear && (d->mips > 1 || d->type != PDIRECT_2D || d->depth > 1 || zs)) return 0;
    if (d->type == PDIRECT_CUBE && (d->width != d->height || d->depth % 6)) return 0;
    if ((zs && d->type == PDIRECT_3D) || (d->htile && !(f->flags & DEPTH))) return 0;
    s->desc = *d;
    plane_layout(d, &s->plane[0], f->bytes, f->block, zs);
    s->plane_count = 1;
    s->bytes = s->plane[0].slice_bytes * d->depth;
    s->align = d->linear ? 256 : BLOCK;
    if ((f->flags & (DEPTH | STENCIL)) == (DEPTH | STENCIL)) {
        plane_layout(d, &s->plane[1], 1, 0, 1);
        s->plane[1].offset = s->bytes;
        s->bytes += s->plane[1].slice_bytes * d->depth;
        s->plane_count = 2;
    }
    if (d->htile) {                                                  // 4 bytes for each 8 x 8 pixels, in blocks of 32 KiB
        uint32_t tail = s->plane[0].first_tail, blocks = d->mips > 1 && tail < d->mips;
        for (uint32_t m = 0; m < tail; m++)
            blocks += up(halved(d->width, m), HTILE_W) / HTILE_W * (up(halved(d->height, m), HTILE_H) / HTILE_H);
        s->htile_offset = s->bytes;
        s->htile_slice_bytes = (uint64_t)blocks * HTILE_BLOCK;
        s->htile_bytes = s->htile_slice_bytes * d->depth;
        s->bytes += s->htile_bytes;
    }
    return 1;
}

void pdirect_mip_size(const PdirectSurface *s, int plane, uint32_t mip, uint32_t *w, uint32_t *h) {
    (void)plane;                                                     // both planes have the same size
    uint32_t b = FORMAT[s->desc.format].block;
    *w = elements(least1(s->desc.width >> mip), b), *h = elements(least1(s->desc.height >> mip), b);
}

static uint32_t mix(const uint16_t *terms, uint32_t n, uint32_t v) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < n; i++) r ^= v >> i & 1 ? terms[i] : 0;
    return r;
}
static const Swizzle *swizzle_of(const PdirectPlane *p) { return &SWIZZLE[(p->sw_mode == SW_64KB_R_X) * 20 + p->bytes_log2 * 4 + p->samples_log2]; }

// Where a mip of the shared block begins: its 256-byte tile, whose number's bits interleave x and y
static void tail_origin(const PdirectPlane *p, uint32_t mip, uint32_t *x, uint32_t *y) {
    uint32_t m = TAIL_MIPS - 1 - (mip - p->first_tail), tile = m > 6 ? (16u << m) >> 8 : m, tx = 0, ty = 0;
    for (uint32_t i = 0; i < 6; i++) ty |= (tile >> (2 * i) & 1) << i, tx |= (tile >> (2 * i + 1) & 1) << i;
    uint32_t in_tile = 8u - p->bytes_log2;
    *x = tx << ((in_tile + 1) / 2), *y = ty << (in_tile / 2);
}

uint64_t pdirect_surface_offset(const PdirectSurface *s, int plane, uint32_t mip, uint32_t x, uint32_t y, uint32_t slice, uint32_t sample) {
    const PdirectPlane *p = &s->plane[plane];
    uint64_t at = p->offset + p->slice_bytes * slice;
    if (!p->sw_mode) return at + (((uint64_t)y * p->mip_pitch[0] + x) << p->bytes_log2);
    if (mip >= p->first_tail) {
        uint32_t ox, oy;
        tail_origin(p, mip, &ox, &oy);
        x += ox, y += oy;
    } else {
        at += p->mip_offset[mip] + ((uint64_t)(y >> p->block_h_log2) * (p->mip_pitch[mip] >> p->block_w_log2) + (x >> p->block_w_log2)) * BLOCK;
    }
    const Swizzle *z = swizzle_of(p);
    return at + (mix(z->x, 10, x) ^ mix(z->y, 10, y) ^ mix(z->slice, 4, slice) ^ mix(z->sample, 3, sample));
}

static void copy_rows(const PdirectSurface *s, int plane, uint32_t mip, uint32_t slice, uint8_t *image, uint8_t *rows, uint32_t row_bytes, int write) {
    uint32_t w, h, bytes = 1u << s->plane[plane].bytes_log2;
    pdirect_mip_size(s, plane, mip, &w, &h);
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x = 0; x < w; x++) {
            uint8_t *a = image + pdirect_surface_offset(s, plane, mip, x, y, slice, 0), *b = rows + (uint64_t)y * row_bytes + x * bytes;
            memcpy(write ? a : b, write ? b : a, bytes);
        }
}
void pdirect_surface_write(const PdirectSurface *s, int plane, uint32_t mip, uint32_t slice, void *image, const void *rows, uint32_t row_bytes) {
    copy_rows(s, plane, mip, slice, image, (uint8_t *)(uintptr_t)rows, row_bytes, 1);
}
void pdirect_surface_read(const PdirectSurface *s, int plane, uint32_t mip, uint32_t slice, const void *image, void *rows, uint32_t row_bytes) {
    copy_rows(s, plane, mip, slice, (uint8_t *)(uintptr_t)image, rows, row_bytes, 0);
}

// ---- descriptors ----

static uint32_t raw_format(uint32_t bytes) {
    return bytes == 1 ? PDIRECT_FORMAT_R8_UINT : bytes == 2 ? PDIRECT_FORMAT_R16_UINT : bytes == 4 ? PDIRECT_FORMAT_R32_UINT : bytes == 8 ? PDIRECT_FORMAT_RG32_UINT : bytes == 16 ? PDIRECT_FORMAT_RGBA32_UINT : 0;
}
// Its channels in order, 0 or 1 for those it lacks. A store goes through the selection too: with XYZW on a format of two channels,
// w lands on y, and is 0 if the shader has none.
static uint32_t own_channels(uint32_t format) {
    uint32_t sel = 0;
    for (uint32_t i = 0; i < 4; i++) sel |= (uint32_t)(uint8_t[]){4, 5, 6, 7, 0, 1}[FORMAT[format].swizzle >> (12 - 4 * i) & 15] << 3 * i;
    return sel;
}
int pdirect_texel_buffer_desc(uint32_t v[4], uint64_t gpu, uint32_t bytes, uint32_t texels) {
    const uint32_t f = raw_format(bytes);
    if (!f || gpu >> 48 || gpu & ((bytes < 4 ? bytes : 4u) - 1)) return 0;
    // word 3 as pdirect_buffer_desc's with a stride: resource level 1, a check of the index
    v[0] = (uint32_t)gpu, v[1] = (uint32_t)(gpu >> 32) | bytes << 16, v[2] = texels, v[3] = 0x11000000 | own_channels(f) | (uint32_t)FORMAT[f].image << 12;
    return 1;
}
int pdirect_texture_desc(uint32_t t[8], const PdirectSurface *s, uint64_t gpu, const PdirectTextureView *v) {
    const PdirectSurfaceDesc *d = &s->desc;
    const Format *own = &FORMAT[d->format], *f = v->format ? &FORMAT[v->format < PDIRECT_FORMAT_COUNT_ ? v->format : 0] : own;
    int zs = own->flags & (DEPTH | STENCIL), plane = zs && v->stencil && (own->flags & DEPTH);
    if (v->stencil && d->htile && d->mips > 1) return 0;             // GFX10.1 reads it wrong (Mesa: has_htile_stencil_mipmap_bug)
    if (v->stencil) f = &FORMAT[PDIRECT_FORMAT_S8_UINT];
    else if (f->flags & STENCIL && f->flags & DEPTH) f = &FORMAT[PDIRECT_FORMAT_D32_FLOAT]; // its depth plane alone
    uint32_t mips = v->mips ? v->mips : (uint32_t)(d->mips - v->first_mip), layers = v->layers ? v->layers : d->depth - v->first_layer;
    if (gpu & (s->align - 1) || gpu >> 48 || v->first_mip >= d->mips || v->first_mip + mips > d->mips || v->first_layer >= d->depth || v->first_layer + layers > d->depth ||
        v->type > PDIRECT_VIEW_CUBE || (v->stencil && !(own->flags & STENCIL)) || !f->bytes || (!v->stencil && (f->bytes != own->bytes || f->block != own->block)) ||
        (v->type == PDIRECT_VIEW_CUBE && (layers % 6 || d->width != d->height || d->samples > 1)) || (v->type == PDIRECT_VIEW_3D) != (d->type == PDIRECT_3D) ||
        (v->type == PDIRECT_VIEW_3D && (v->first_layer || layers != d->depth)) || (v->type == PDIRECT_VIEW_2D && layers != 1))
        return 0;
    static const uint8_t TYPE[] = {9, 13, 10, 11}, SEL[] = {4, 5, 6, 7, 0, 1};
    // The texture unit counts channels from the lowest bit up and repeats them where a format has fewer than four.
    uint32_t sel[4];
    for (uint32_t i = 0; i < 4; i++) {
        uint32_t k = v->sel[i] ? v->sel[i] - 1u : i;
        if (k > 5) return 0;
        sel[i] = SEL[k < 4 ? f->swizzle >> (12 - 4 * k) & 15 : k];
    }
    uint32_t samples_log2 = log2_of(d->samples), w = d->width - 1, type = TYPE[v->type] + (d->samples > 1 ? v->type == PDIRECT_VIEW_2D ? 5u : 2u : 0);
    uint64_t at = gpu + s->plane[plane].offset;
    t[0] = (uint32_t)(at >> 8);
    t[1] = (uint32_t)(at >> 40) | (uint32_t)f->image << 20 | (w & 3) << 30;
    t[2] = w >> 2 | (d->height - 1) << 14 | 1u << 31;                // resource level 1
    t[3] = sel[0] | sel[1] << 3 | sel[2] << 6 | sel[3] << 9 | (uint32_t)s->plane[plane].sw_mode << 20 |
           (uint32_t)f->border << 25 | type << 28;
    t[3] |= d->samples > 1 ? samples_log2 << 16 : (uint32_t)v->first_mip << 12 | (v->first_mip + mips - 1) << 16;
    t[4] = v->type == PDIRECT_VIEW_3D ? d->depth - 1 : (v->first_layer + layers - 1) | (uint32_t)v->first_layer << 16;
    t[5] = (d->samples > 1 ? samples_log2 : d->mips - 1u) << 4 | 4u << 20;
    t[6] = t[7] = 0;
    if (d->htile) {                                                  // compressed, metadata pipe-aligned, and its address
        uint64_t meta = gpu + s->htile_offset;
        t[6] = 1u << 21 | 1u << 19 | (d->samples > 1 ? 1u << 10 : 0) | (uint32_t)(meta >> 8 & 0xff) << 24;
        t[7] = (uint32_t)(meta >> 16);
    }
    return 1;
}

static uint32_t fixed8(float v, float lo, float hi) {                // to 8 fraction bits
    v = v > lo ? v : lo;                                             // NaN becomes lo
    return (uint32_t)(int32_t)((v < hi ? v : hi) * 256);
}
int pdirect_mip_desc(uint32_t t[8], const PdirectSurface *s, uint64_t gpu, uint32_t mip, uint32_t slice, uint32_t origin[2]) {
    const PdirectPlane *p = &s->plane[0];
    const uint32_t f = raw_format(1u << p->bytes_log2), block = FORMAT[s->desc.format].block;
    if (!f || !p->sw_mode || s->plane_count > 1 || s->desc.samples > 1 || s->desc.htile || mip >= s->desc.mips || slice >= s->desc.depth) return 0;
    // An image of its own, with one mip: its blocks lie where this mip's do. One of the shared block is a part of that block.
    PdirectSurfaceDesc d = {.format = (uint8_t)f, .mips = 1, .samples = 1, .depth = 1, .width = halved(elements(s->desc.width, block), mip), .height = halved(elements(s->desc.height, block), mip)};
    uint64_t at = gpu + p->slice_bytes * slice;
    origin[0] = origin[1] = 0;
    if (mip >= p->first_tail) tail_origin(p, mip, &origin[0], &origin[1]), d.width += origin[0], d.height += origin[1];
    else at += p->mip_offset[mip];
    PdirectSurface one;
    if (!pdirect_surface_layout(&d, &one) || !pdirect_texture_desc(t, &one, at, &(PdirectTextureView){.type = PDIRECT_VIEW_2D_ARRAY})) return 0;
    t[0] |= mix(swizzle_of(p)->slice, 4, slice) >> 8;                // the slice's part of the tiling, which layer 0 has not: the address may carry it
    t[3] = (t[3] & ~(31u << 20 | 0xfffu)) | (uint32_t)p->sw_mode << 20 | own_channels(f);
    return 1;
}

void pdirect_sampler_desc(uint32_t s[4], const PdirectSamplerDesc *d) {
    uint32_t a = d->aniso_log2 > 4 ? 4 : d->aniso_log2, kind = a ? 2 : 0;
    uint32_t point = !d->mag_linear && !d->min_linear;               // round texel coordinates down, as nearest filtering wants
    s[0] = (d->wrap[0] & 7u) | (d->wrap[1] & 7u) << 3 | (d->wrap[2] & 7u) << 6 | a << 9 | (d->compare & 7u) << 12 | (a >> 1) << 16 | a << 21 |
           (uint32_t)point << 27 | (uint32_t)!!d->cube_seams << 28 | (d->reduce & 3u) << 29;
    s[1] = fixed8(d->min_lod, 0, 15) | fixed8(d->max_lod, 0, 15) << 12 | (a ? a + 6 : 0) << 24;
    s[2] = (fixed8(d->lod_bias, -32, 31) & 0x3fff) | (kind + !!d->mag_linear) << 20 | (kind + !!d->min_linear) << 22 | (d->mip_filter & 3u) << 26 | 1u << 29;
    s[3] = (d->border & 3u) << 30;
}

// ---- targets ----

int pdirect_color_regs(PdirectColorRegs *r, const PdirectSurface *s, uint64_t gpu, uint8_t format, uint32_t mip, uint32_t layer, uint32_t layers) {
    const PdirectSurfaceDesc *d = &s->desc;
    const Format *f = &FORMAT[format < PDIRECT_FORMAT_COUNT_ ? format ? format : d->format : 0], *own = &FORMAT[d->format];
    if (!(f->flags & TARGET) || f->bytes != own->bytes || own->block || own->flags & (DEPTH | STENCIL) || d->linear || gpu & (BLOCK - 1) || gpu >> 48 ||
        mip >= d->mips || !layers || layer >= d->depth || layers > d->depth - layer)
        return 0;
    enum { UNORM = 0, SNORM = 1, UINT = 4, SINT = 5, SRGB = 6 };
    uint32_t samples = log2_of(d->samples), norm = f->number == UNORM || f->number == SNORM || f->number == SRGB;
    r->base = (uint32_t)(gpu >> 8), r->base_hi = (uint32_t)(gpu >> 40);
    r->view = F_CB_COLOR0_VIEW__SLICE_START(layer) | F_CB_COLOR0_VIEW__SLICE_MAX(layer + layers - 1) | F_CB_COLOR0_VIEW__MIP_LEVEL(mip);
    r->info = F_CB_COLOR0_INFO__FORMAT(f->cb) | F_CB_COLOR0_INFO__NUMBER_TYPE(f->number) | F_CB_COLOR0_INFO__COMP_SWAP(f->swap) |
              F_CB_COLOR0_INFO__BLEND_CLAMP(norm) | F_CB_COLOR0_INFO__BLEND_BYPASS(f->number == UINT || f->number == SINT) |
              F_CB_COLOR0_INFO__SIMPLE_FLOAT(1) | F_CB_COLOR0_INFO__ROUND_MODE(!norm);
    r->attrib = F_CB_COLOR0_ATTRIB__NUM_SAMPLES(samples) | F_CB_COLOR0_ATTRIB__NUM_FRAGMENTS(samples) | F_CB_COLOR0_ATTRIB__FORCE_DST_ALPHA_1(!!(f->flags & NO_ALPHA));
    r->attrib2 = F_CB_COLOR0_ATTRIB2__MIP0_HEIGHT(d->height - 1) | F_CB_COLOR0_ATTRIB2__MIP0_WIDTH(d->width - 1) | F_CB_COLOR0_ATTRIB2__MAX_MIP(d->mips - 1);
    r->attrib3 = F_CB_COLOR0_ATTRIB3__MIP0_DEPTH(d->depth - 1) | F_CB_COLOR0_ATTRIB3__COLOR_SW_MODE(SW_64KB_R_X) | F_CB_COLOR0_ATTRIB3__FMASK_SW_MODE(SW_64KB_Z_X) |
                 F_CB_COLOR0_ATTRIB3__RESOURCE_TYPE(d->type == PDIRECT_3D ? 2 : 1) | F_CB_COLOR0_ATTRIB3__CMASK_PIPE_ALIGNED(1) | F_CB_COLOR0_ATTRIB3__RESOURCE_LEVEL(1);
    return 1;
}

int pdirect_depth_regs(PdirectDepthRegs *r, const PdirectSurface *s, uint64_t gpu, uint32_t mip, uint32_t layer, uint32_t layers) {
    const PdirectSurfaceDesc *d = &s->desc;
    const Format *f = &FORMAT[d->format];
    if (!(f->flags & (DEPTH | STENCIL)) || gpu & (BLOCK - 1) || gpu >> 48 || mip >= d->mips || !layers || layer >= d->depth || layers > d->depth - layer) return 0;
    memset(r, 0, sizeof *r);
    uint32_t samples = log2_of(d->samples), last = layer + layers - 1, many = samples > 0;
    uint64_t stencil = gpu + s->plane[s->plane_count - 1].offset, z = gpu;
    r->z_base = (uint32_t)(z >> 8), r->z_hi = (uint32_t)(z >> 40);
    r->s_base = (uint32_t)(stencil >> 8), r->s_hi = (uint32_t)(stencil >> 40);
    if (s->plane_count == 1 && f->flags & DEPTH) r->s_base = r->z_base, r->s_hi = r->z_hi;
    r->view = F_DB_DEPTH_VIEW__SLICE_START(layer) | F_DB_DEPTH_VIEW__SLICE_START_HI(layer >> 11) | F_DB_DEPTH_VIEW__SLICE_MAX(last) |
              F_DB_DEPTH_VIEW__SLICE_MAX_HI(last >> 11) | F_DB_DEPTH_VIEW__MIPID(mip);
    r->size = F_DB_DEPTH_SIZE_XY__X_MAX(d->width - 1) | F_DB_DEPTH_SIZE_XY__Y_MAX(d->height - 1);
    r->z_info = F_DB_Z_INFO__FORMAT(f->db) | F_DB_Z_INFO__NUM_SAMPLES(samples) | F_DB_Z_INFO__SW_MODE(SW_64KB_Z_X) | F_DB_Z_INFO__MAXMIP(d->mips - 1) |
                F_DB_Z_INFO__ZRANGE_PRECISION(1);
    r->s_info = F_DB_STENCIL_INFO__FORMAT(!!(f->flags & STENCIL)) | F_DB_STENCIL_INFO__SW_MODE(f->flags & STENCIL ? SW_64KB_Z_X : 0);
    if (d->htile) {
        // Always the encoding with room for stencil: with the other one this chip flips the clear value of tiles whose pixels
        // were all discarded (Mesa: has_htile_tc_z_clear_bug_without_stencil, which names gfx1013). pdirect_set_targets has the
        // other half. How many depth planes a compressed tile may hold: fewer for 16 bits, and one at 4x, which can hang.
        uint32_t planes = samples == 2 ? 1 : f->bytes == 2 && samples ? 2 : 4;
        uint64_t meta = gpu + s->htile_offset;
        r->z_info |= F_DB_Z_INFO__TILE_SURFACE_ENABLE(1) | F_DB_Z_INFO__DECOMPRESS_ON_N_ZPLANES(planes + 1) |
                     F_DB_Z_INFO__ITERATE_FLUSH(1) | F_DB_Z_INFO__ITERATE_256(many);
        r->s_info |= F_DB_STENCIL_INFO__ITERATE_FLUSH(1) | F_DB_STENCIL_INFO__ITERATE_256(many);
        r->htile_base = (uint32_t)(meta >> 8), r->htile_hi = (uint32_t)(meta >> 40);
        r->htile_surface = F_DB_HTILE_SURFACE__FULL_CACHE(1) | F_DB_HTILE_SURFACE__PIPE_ALIGNED(1);
    }
    return 1;
}

static const uint8_t EXTRA[][3] = {{74, 12, 3}, {72, 12, 3}, {73, 12, 3}, {51, 4, 4}, {55, 4, 4}};       // number, bytes, channels
uint32_t pdirect_vertex_bytes(uint8_t format) {
    if (format >= PDIRECT_VERTEX_RGB32_FLOAT && format < PDIRECT_VERTEX_END_) return EXTRA[format - PDIRECT_VERTEX_RGB32_FLOAT][1];
    const Format *f = &FORMAT[format < PDIRECT_FORMAT_COUNT_ ? format : 0];
    return !f->image || f->block || f->db ? 0 : f->bytes;
}
int pdirect_vertex_desc(uint32_t v[4], uint8_t format, uint64_t gpu, uint32_t stride, uint64_t bytes) {
    uint32_t number, element, select = 0;
    if (format >= PDIRECT_VERTEX_RGB32_FLOAT && format < PDIRECT_VERTEX_END_) {
        const uint8_t *e = EXTRA[format - PDIRECT_VERTEX_RGB32_FLOAT];
        number = e[0], element = e[1], select = e[2] == 3 ? 4 | 5 << 3 | 6 << 6 | 1 << 9 : 4 | 5 << 3 | 6 << 6 | 7 << 9;
    } else {
        const Format *f = &FORMAT[format < PDIRECT_FORMAT_COUNT_ ? format : 0];
        if (!f->image || f->block || f->db) return 0;
        number = f->image, element = f->bytes;
        for (int i = 0; i < 4; i++) {
            const uint32_t from = f->swizzle >> (12 - 4 * i) & 15;
            select |= (from < 4 ? from + 4 : from - 4) << 3 * i;
        }
    }
    if (stride > 0x3fff) return 0;
    // Whole elements only: with a stride the hardware checks the index against the number of records, without one the offset.
    const uint64_t records = bytes < element ? 0 : stride ? (bytes - element) / stride + 1 : bytes;
    v[0] = (uint32_t)gpu, v[1] = ((uint32_t)(gpu >> 32) & 0xffff) | stride << 16, v[2] = records > ~0u ? ~0u : (uint32_t)records;
    v[3] = select | number << 12 | 1u << 24 | (stride ? 1u : 3u) << 28;
    return 1;
}

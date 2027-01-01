// Asks Mesa's own code (MIT, tag 26.3.3, unmodified) for what our layouts and descriptors must equal.
//
//   tools/ref/build.sh MESA_CHECKOUT MESA_BUILD     builds and runs this, and writes
//     src/core/formats.inc             what the hardware calls each format of formats.def
//     include/pdirect/formats.h           their names
//     src/core/swizzle.inc             where each pixel of a 64 KiB block is
//     tests/golden/surfaces.txt        layouts and addresses, from addrlib
//     tests/golden/descriptors.txt     textures, targets and samplers, from ac_descriptors.c
//
// Each line of the golden files holds its own inputs, so the tests need no Mesa.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_descriptors.h"
#include "ac_formats.h"
#include "ac_gpu_info.h"
#include "ac_linux_drm.h"
#include "ac_surface.h"
#include "addrlib/inc/addrinterface.h"
#include "amdgfxregs.h"
#include "amdgpu_devices.h"
#include "gfx10_format_table.h"
#include "util/format/u_format.h"
#include "util/half_float.h"
#include "util/u_math.h"

static struct radeon_info info;
static ADDR_HANDLE addr;

typedef struct { const char *name; enum pipe_format p; } Fmt;
static const Fmt FMT[] = {
#define X(n, p) {#n, PIPE_FORMAT_##p},
#include "formats.def"
#undef X
};
enum { FMTS = sizeof FMT / sizeof *FMT };
enum { T2D, T3D, TCUBE };

static void chip(void) {                             // Navi10's data, with what the console reports in its place
    for (int i = 0; i < num_amdgpu_devices; i++) {
        if (strcmp(amdgpu_devices[i].name, "navi10")) continue;
        struct amdgpu_device dev = amdgpu_devices[i];
        struct amdgpu_gpu_info gpu = {.gb_addr_cfg = 0x00100044};
        dev.dev.device_id = 0x13fe, dev.dev.chip_rev = 2, dev.dev.external_rev = 0x82;
        dev.hw_ip_gfx.ip_discovery_version = dev.hw_ip_compute.ip_discovery_version = 0xa0103;
        info.kernel_has_modifiers = 1;
        ac_fill_hw_ip_info(&info, &dev.dev, AMD_IP_GFX, &dev.hw_ip_gfx);
        ac_fill_hw_ip_info(&info, &dev.dev, AMD_IP_COMPUTE, &dev.hw_ip_compute);
        ac_identify_chip(&info, &dev.dev);
        ac_fill_memory_info(&info, &dev.dev, &dev.mem);
        ac_fill_hw_info(&info, &dev.dev);
        ac_fill_tiling_info(&info, &gpu);
        ac_fill_feature_info(&info, &dev.dev);
        ac_fill_bug_info(&info);
        ac_fill_tess_info(&info);
        ac_fill_compiler_info(&info, &dev.dev, false);
        info.gb_addr_config = 0x00100044;
        fprintf(stderr, "family %d, gfx level %d, rev 0x%x\n", info.family, info.gfx_level, info.chip_external_rev);
        if (info.family != CHIP_GFX1013 || info.gfx_level != GFX10) exit(1);
        return;
    }
    exit(1);
}

static void format_names(FILE *f) {
    fprintf(f, "// Written by tools/ref/mesa_ref.c from tools/ref/formats.def. Do not edit.\n#pragma once\n\ntypedef enum {\n    PDIRECT_FORMAT_NONE,\n");
    for (int i = 0; i < FMTS; i++) fprintf(f, "    PDIRECT_FORMAT_%s,\n", FMT[i].name);
    fprintf(f, "    PDIRECT_FORMAT_COUNT_\n} PdirectFormat;\n");
}
static void formats(FILE *f) {
    fprintf(f, "// Written by tools/ref/mesa_ref.c from Mesa 26.3.3 (MIT). Do not edit.\n"
               "// name, bytes an element, block log2, T# format, CB format, number type, swap, DB format, border swizzle, flags, and which\n"
               "// channel in memory holds R, G, B and A, a digit each: 4 is a constant 0 and 5 a constant 1\n");
    for (int i = 0; i < FMTS; i++) {
        const struct util_format_description *d = util_format_description(FMT[i].p);
        int zs = d->colorspace == UTIL_FORMAT_COLORSPACE_ZS;
        int cb = !zs && d->block.width == 1 && ac_is_colorbuffer_format_supported(GFX10, FMT[i].p);
        int blend = cb && !util_format_is_pure_integer(FMT[i].p);
        enum pipe_format tex = FMT[i].p == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT ? PIPE_FORMAT_Z32_FLOAT : FMT[i].p;
        fprintf(f, "F(%s, %u, %u, 0x%03x, %u, %u, %u, %u, %u, %s%s%s%s%s, 0x%u%u%u%u)\n", FMT[i].name,
                FMT[i].p == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT ? 4 : d->block.bits / 8, d->block.width == 4 ? 2 : 0,
                ac_get_gfx10_format_table(GFX10)[tex].img_format, cb ? ac_get_cb_format(GFX10, FMT[i].p) : 0,
                cb ? ac_get_cb_number_type(FMT[i].p) : 0, cb ? ac_translate_colorswap(GFX10, FMT[i].p, false) : 0,
                zs && FMT[i].p != PIPE_FORMAT_S8_UINT ? ac_translate_dbformat(FMT[i].p) : 0, ac_border_color_swizzle(d),
                cb ? "TARGET" : "0", blend ? " | BLEND" : "", zs && util_format_has_depth(d) ? " | DEPTH" : "",
                zs && util_format_has_stencil(d) ? " | STENCIL" : "",
                cb && d->swizzle[3] == PIPE_SWIZZLE_1 ? " | NO_ALPHA" : "",
                zs ? 0 : d->swizzle[0], zs ? 4 : d->swizzle[1], zs ? 4 : d->swizzle[2], zs ? 5 : d->swizzle[3]);
    }
}

static uint32_t rnd(uint32_t *s) { return *s = *s * 1664525u + 1013904223u, *s >> 8; }

typedef struct { int f, type; uint32_t w, h, d, mips, samples; int linear; } Case;

// One plane, as addrlib lays it out
static int plane(FILE *f, const Case *c, int bpe, int blk, int sw, int depth, int stencil) {
    ADDR2_MIP_INFO mip[16] = {0};
    ADDR2_COMPUTE_SURFACE_INFO_INPUT in = {.size = sizeof in};
    ADDR2_COMPUTE_SURFACE_INFO_OUTPUT out = {.size = sizeof out, .pMipInfo = mip};
    in.flags.color = !depth && !stencil && blk == 1, in.flags.depth = depth, in.flags.stencil = stencil, in.flags.texture = 1;
    in.swizzleMode = sw;
    in.resourceType = c->type == T3D ? ADDR_RSRC_TEX_3D : ADDR_RSRC_TEX_2D;
    in.bpp = bpe * 8, in.width = DIV_ROUND_UP(c->w, blk), in.height = DIV_ROUND_UP(c->h, blk), in.numSlices = c->d;
    in.numMipLevels = c->mips, in.numSamples = in.numFrags = c->samples;
    ADDR_E_RETURNCODE r = Addr2ComputeSurfaceInfo(addr, &in, &out);
    if (r) return fprintf(stderr, "addrlib %d for %s %ux%ux%u\n", r, FMT[c->f].name, c->w, c->h, c->d), 0;
    uint32_t seed = 1;
    uint64_t hash = 14695981039346656037ull;
    for (int i = 0; i < 256; i++) {                  // tests/host/test_surface.c asks for the same places
        ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_INPUT a = {.size = sizeof a};
        ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_OUTPUT o = {.size = sizeof o};
        a.mipId = rnd(&seed) % c->mips;
        a.x = rnd(&seed) % MAX2(in.width >> a.mipId, 1), a.y = rnd(&seed) % MAX2(in.height >> a.mipId, 1);
        a.slice = rnd(&seed) % (c->type == T3D ? MAX2(c->d >> a.mipId, 1) : c->d), a.sample = rnd(&seed) % c->samples;
        a.swizzleMode = sw, a.flags = in.flags, a.resourceType = in.resourceType, a.bpp = in.bpp;
        a.unalignedWidth = in.width, a.unalignedHeight = in.height, a.numSlices = in.numSlices;
        a.numMipLevels = in.numMipLevels, a.numSamples = in.numSamples, a.numFrags = in.numFrags;
        r = Addr2ComputeSurfaceAddrFromCoord(addr, &a, &o);
        if (r) return fprintf(stderr, "address %d\n", r), 0;
        hash = (hash ^ o.addr) * 1099511628211ull;
    }
    fprintf(f, " %d %u %u %llu %llu %u %u", sw, out.blockWidth, out.blockHeight, (unsigned long long)out.sliceSize, (unsigned long long)out.surfSize,
            out.baseAlign, c->mips > 1 && sw ? out.firstMipIdInTail : c->mips);
    for (uint32_t m = 0; m < c->mips; m++)
        fprintf(f, " %llu:%u:%u:%u", (unsigned long long)mip[m].macroBlockOffset, mip[m].pitch, mip[m].mipTailCoordX, mip[m].mipTailCoordY);
    fprintf(f, " %016llx", (unsigned long long)hash);
    if (depth) {
        ADDR2_META_MIP_INFO mm[16] = {0};
        ADDR2_COMPUTE_HTILE_INFO_INPUT hi = {.size = sizeof hi};
        ADDR2_COMPUTE_HTILE_INFO_OUTPUT ho = {.size = sizeof ho, .pMipInfo = mm};
        hi.hTileFlags.pipeAligned = hi.hTileFlags.rbAligned = 1, hi.depthFlags = in.flags, hi.swizzleMode = sw;
        hi.unalignedWidth = in.width, hi.unalignedHeight = in.height, hi.numSlices = in.numSlices, hi.numMipLevels = in.numMipLevels;
        hi.firstMipIdInTail = c->mips > 1 ? out.firstMipIdInTail : 1;
        if (Addr2ComputeHtileInfo(addr, &hi, &ho)) return fprintf(stderr, "htile\n"), 0;
        fprintf(f, " H %u %u %u %u %u", ho.metaBlkWidth, ho.metaBlkHeight, ho.baseAlign, ho.sliceSize, ho.htileBytes);
        for (uint32_t m = 0; m < c->mips; m++) fprintf(f, " %u:%u", mm[m].offset, mm[m].sliceSize);
    }
    return 1;
}

// Inside a 64 KiB block an address is a XOR of terms, one for each bit of x, y, slice and sample. Ask for each bit alone.
static uint64_t at(int sw, int e, int smp, uint32_t x, uint32_t y, uint32_t z, uint32_t n) {
    ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_INPUT a = {.size = sizeof a};
    ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_OUTPUT o = {.size = sizeof o};
    a.x = x, a.y = y, a.slice = z, a.sample = n, a.swizzleMode = sw, a.flags.color = sw == ADDR_SW_64KB_R_X, a.flags.depth = !a.flags.color;
    a.resourceType = ADDR_RSRC_TEX_2D, a.bpp = 8 << e, a.unalignedWidth = a.unalignedHeight = 16384, a.numSlices = 1024;
    a.numMipLevels = 1, a.numSamples = a.numFrags = 1 << smp;
    if (Addr2ComputeSurfaceAddrFromCoord(addr, &a, &o)) exit(fprintf(stderr, "address\n"));
    return o.addr;
}
static int swizzle(FILE *f) {
    fprintf(f, "// Written by tools/ref/mesa_ref.c from Mesa 26.3.3's addrlib (MIT). Do not edit.\n"
               "// [Z_X, R_X][log2 bytes][log2 samples]: byte offsets to XOR for bits 0-9 of x and y, 0-3 of the slice, 0-2 of the sample\n");
    for (int m = 0; m < 2; m++)
        for (int e = 0; e < 5; e++)
            for (int n = 0; n < 4; n++) {
                int sw = m ? ADDR_SW_64KB_R_X : ADDR_SW_64KB_Z_X, wl = (16 - e - n + !(n & 1)) / 2, hl = 16 - e - n - wl;
                uint64_t across = 16384 >> wl, slice = 16384ull * 16384 << (e + n);
                if (!m && e > 2) {                   // no such depth format
                    fprintf(f, "{{0}, {0}, {0}, {0}},\n");
                    continue;
                }
                fprintf(f, "{");
                for (int part = 0; part < 4; part++) {
                    int bits = part < 2 ? 14 : part == 2 ? 10 : n, keep = part < 2 ? 10 : part == 2 ? 4 : 3;
                    fprintf(f, "%s{", part ? ", " : "");
                    for (int b = 0; b < MAX2(bits, keep); b++) {
                        uint32_t v = b < bits ? 1u << b : 0;
                        uint64_t o = at(sw, e, n, part == 0 ? v : 0, part == 1 ? v : 0, part == 2 ? v : 0, part == 3 ? v : 0);
                        if (part == 0) o -= (uint64_t)(v >> wl) << 16;
                        if (part == 1) o -= (v >> hl) * across << 16;
                        if (part == 2) o -= v * slice;
                        if (o > 65535 || (b >= keep && o)) return fprintf(stderr, "mode %d %d %d part %d bit %d: 0x%llx\n", sw, e, n, part, b, (unsigned long long)o), 0;
                        if (b < keep) fprintf(f, "%s0x%04x", b ? ", " : "", (unsigned)o);
                    }
                    fprintf(f, "}");
                }
                fprintf(f, "},\n");
            }
    return 1;
}

static int surface(FILE *f, Case c) {
    const struct util_format_description *d = util_format_description(FMT[c.f].p);
    int zs = d->colorspace == UTIL_FORMAT_COLORSPACE_ZS, has_z = zs && util_format_has_depth(d), has_s = zs && util_format_has_stencil(d);
    int bpe = has_z && has_s ? 4 : d->block.bits / 8;
    fprintf(f, "%s %d %u %u %u %u %u %d", FMT[c.f].name, c.type, c.w, c.h, c.d, c.mips, c.samples, c.linear);
    if (!has_s || has_z) {
        if (!plane(f, &c, bpe, d->block.width, c.linear ? ADDR_SW_LINEAR : zs ? ADDR_SW_64KB_Z_X : ADDR_SW_64KB_R_X, has_z, 0)) return 0;
    }
    if (has_s) {
        fprintf(f, " S");
        if (!plane(f, &c, 1, 1, ADDR_SW_64KB_Z_X, 0, 1)) return 0;
    }
    fprintf(f, "\n");
    return 1;
}

static int find(const char *name) {
    for (int i = 0; i < FMTS; i++)
        if (!strcmp(FMT[i].name, name)) return i;
    exit(1);
}
static uint32_t full_chain(uint32_t a, uint32_t b) { return util_logbase2(MAX2(a, b)) + 1; }

static int surfaces(FILE *f) {
    static const uint16_t SIZE[][2] = {{1, 1}, {4, 4}, {13, 7}, {64, 64}, {128, 128}, {129, 65}, {256, 256}, {320, 180}, {512, 512}, {1000, 3},
                                       {1024, 1024}, {1280, 720}, {1920, 1080}, {2048, 512}, {3, 2000}, {4096, 4096}, {16384, 16384}};
    static const char *const EACH[] = {"R8_UNORM", "RG8_UNORM", "RGBA8_UNORM", "RGBA16_FLOAT", "RGBA32_FLOAT", "BC1_UNORM", "BC7_UNORM", "D16_UNORM", "D32_FLOAT", "S8_UINT", "D32_FLOAT_S8_UINT"};
    for (int k = 0; k < (int)ARRAY_SIZE(EACH); k++)
        for (int s = 0; s < (int)ARRAY_SIZE(SIZE); s++) {
            int i = find(EACH[k]);
            int zs = util_format_description(FMT[i].p)->colorspace == UTIL_FORMAT_COLORSPACE_ZS, bc = util_format_description(FMT[i].p)->block.width == 4;
            uint32_t w = SIZE[s][0], h = SIZE[s][1], full = full_chain(w, h);
            if (!surface(f, (Case){i, T2D, w, h, 1, 1, 1, 0}) || !surface(f, (Case){i, T2D, w, h, 1, full, 1, 0})) return 0;
            if (w < 4096 && (!surface(f, (Case){i, T2D, w, h, 7, MIN2(full, 3), 1, 0}) || !surface(f, (Case){i, TCUBE, w, w, 6, full_chain(w, w), 1, 0}))) return 0;
            if (w <= 512 && !zs && !surface(f, (Case){i, T3D, w, h, 33, full_chain(MAX2(w, h), 33), 1, 0})) return 0;
            if (w < 4096 && !bc)
                for (int n = 2; n <= 8; n *= 2)
                    if (!surface(f, (Case){i, T2D, w, h, n == 4 ? 3 : 1, 1, n, 0})) return 0;
            if (!zs && w < 16384 && !surface(f, (Case){i, T2D, w, h, 1, 1, 1, 1})) return 0;
        }
    for (int i = 0; i < FMTS; i++)                   // and every format once
        if (!surface(f, (Case){i, T2D, 700, 300, 2, 10, 1, 0})) return 0;
    return 1;
}

static void words(FILE *f, const uint32_t *w, int n) {
    for (int i = 0; i < n; i++) fprintf(f, " %08x", w[i]);
}

static int descriptors(FILE *f, struct ac_addrlib *lib) {
    uint64_t dummy = 0x4012340000ull;
    static const struct { int type; uint32_t w, h, d, mips, samples; } SHAPE[] = {
        {T2D, 1920, 1080, 1, 1, 1}, {T2D, 1024, 512, 1, 11, 1}, {T2D, 256, 256, 9, 5, 1}, {TCUBE, 128, 128, 6, 8, 1}, {TCUBE, 64, 64, 18, 1, 1},
        {T3D, 64, 32, 16, 7, 1}, {T2D, 1280, 720, 1, 1, 4}, {T2D, 640, 360, 1, 1, 2}, {T2D, 333, 111, 1, 1, 8}, {T2D, 16384, 16384, 1, 15, 1}};
    for (int i = 0; i < FMTS; i++)
        for (int s = 0; s < (int)ARRAY_SIZE(SHAPE); s++) {
            const struct util_format_description *d = util_format_description(FMT[i].p);
            int zs = d->colorspace == UTIL_FORMAT_COLORSPACE_ZS, has_z = zs && util_format_has_depth(d), has_s = zs && util_format_has_stencil(d);
            if ((d->block.width == 4 && SHAPE[s].samples > 1) || (zs && SHAPE[s].type == T3D)) continue;
            for (int htile = 0; htile <= has_z; htile++) {
                struct radeon_surf surf = {0};
                struct ac_surf_config cfg = {.info = {.width = SHAPE[s].w, .height = SHAPE[s].h, .depth = SHAPE[s].type == T3D ? SHAPE[s].d : 1,
                    .array_size = SHAPE[s].type == T3D ? 1 : SHAPE[s].d, .levels = SHAPE[s].mips, .samples = SHAPE[s].samples,
                    .storage_samples = SHAPE[s].samples, .num_channels = d->nr_channels}, .is_3d = SHAPE[s].type == T3D, .is_array = SHAPE[s].type != T3D && SHAPE[s].d > 1};
                cfg.blk_w = d->block.width, cfg.blk_h = d->block.height, cfg.bpe = has_z && has_s ? 4 : d->block.bits / 8;
                cfg.modifier = ~0ull >> 8;          // DRM_FORMAT_MOD_INVALID
                cfg.surf_flags = RADEON_SURF_FORCE_SWIZZLE_MODE | RADEON_SURF_DISABLE_DCC | RADEON_SURF_NO_FMASK | (has_z ? RADEON_SURF_ZBUFFER : 0) |
                             (has_s ? RADEON_SURF_SBUFFER : 0) | (htile ? RADEON_SURF_TC_COMPATIBLE_HTILE : zs ? RADEON_SURF_NO_HTILE : 0);
                cfg.gfx9.swizzle_mode = zs ? ADDR_SW_64KB_Z_X : ADDR_SW_64KB_R_X;
                if (ac_compute_surface(lib, &info, &cfg, RADEON_SURF_MODE_2D, &surf)) return fprintf(stderr, "surface %s\n", FMT[i].name), 0;
                surf.tile_swizzle = 0;
                for (int plane = 0; plane < 1 + (has_z && has_s); plane++) {
                    int stencil = plane || !has_z;
                    enum pipe_format p = !zs ? FMT[i].p : stencil ? PIPE_FORMAT_S8_UINT : FMT[i].p == PIPE_FORMAT_Z16_UNORM ? PIPE_FORMAT_Z16_UNORM : PIPE_FORMAT_Z32_FLOAT;
                    uint32_t desc[8], lvl = SHAPE[s].mips > 3 ? 2 : 0, layer = SHAPE[s].type == T2D && SHAPE[s].d > 4 ? 3 : 0;
                    uint32_t last_layer = SHAPE[s].type == T3D ? 0 : SHAPE[s].d - 1;
                    struct ac_texture_state t = {.surf = &surf, .format = p, .img_format = p, .width = SHAPE[s].w, .height = SHAPE[s].h,
                        .depth = SHAPE[s].type == T3D ? SHAPE[s].d - 1 : last_layer,
                        .type = SHAPE[s].type == T3D ? V_008F1C_SQ_RSRC_IMG_3D : SHAPE[s].type == TCUBE ? V_008F1C_SQ_RSRC_IMG_CUBE :
                                SHAPE[s].samples > 1 ? V_008F1C_SQ_RSRC_IMG_2D_MSAA : SHAPE[s].d > 1 ? V_008F1C_SQ_RSRC_IMG_2D_ARRAY : V_008F1C_SQ_RSRC_IMG_2D,
                        .swizzle = {d->swizzle[0], d->swizzle[1], d->swizzle[2], d->swizzle[3]},
                        .num_samples = SHAPE[s].samples, .num_storage_samples = SHAPE[s].samples, .first_level = lvl, .last_level = SHAPE[s].mips - 1,
                        .num_levels = SHAPE[s].mips, .first_layer = layer, .last_layer = last_layer, .tc_compat_htile_enabled = htile};
                    if (zs) t.swizzle[0] = PIPE_SWIZZLE_X, t.swizzle[1] = t.swizzle[2] = PIPE_SWIZZLE_0, t.swizzle[3] = PIPE_SWIZZLE_1;
                    ac_build_texture_descriptor(&info, &t, desc);
                    struct ac_mutable_tex_state m = {.surf = &surf, .va = dummy,
                        .is_stencil = stencil && zs, .tc_compat_htile_enabled = htile, .gfx10.iterate_256 = htile && SHAPE[s].samples > 1};
                    ac_set_mutable_tex_desc_fields(&info, &m, desc);
                    fprintf(f, "T %s %d %u %u %u %u %u %d %d %u %u", FMT[i].name, SHAPE[s].type, SHAPE[s].w, SHAPE[s].h, SHAPE[s].d, SHAPE[s].mips,
                            SHAPE[s].samples, htile, stencil && zs, lvl, layer);
                    for (int k = 0; k < 4; k++) fprintf(f, " %d", t.swizzle[k]);
                    words(f, desc, 8);
                    fprintf(f, "\n");
                }
                uint32_t lvl = SHAPE[s].mips > 3 ? 2 : 0, layer = SHAPE[s].d > 4 ? 3 : 0;
                if (!zs && ac_is_colorbuffer_format_supported(GFX10, FMT[i].p) && d->block.width == 1) {
                    struct ac_cb_state cs = {.surf = &surf, .format = FMT[i].p, .width = SHAPE[s].w, .height = SHAPE[s].h, .first_layer = layer,
                        .last_layer = layer + 1 < SHAPE[s].d ? layer + 1 : layer, .num_layers = SHAPE[s].d - 1, .num_samples = SHAPE[s].samples,
                        .num_storage_samples = SHAPE[s].samples, .base_level = lvl, .num_levels = SHAPE[s].mips};
                    struct ac_cb_surface a = {0}, b = {0};
                    ac_init_cb_surface(&info, &cs, &a);
                    struct ac_mutable_cb_state ms = {.surf = &surf, .cb = &a, .va = dummy, .base_level = lvl, .num_samples = SHAPE[s].samples};
                    ac_set_mutable_cb_surface_fields(&info, &ms, &b);
                    uint32_t w[] = {(uint32_t)b.cb_color_base, b.cb_color_view, b.cb_color_info, b.cb_color_attrib, b.cb_color_attrib2, b.cb_color_attrib3};
                    fprintf(f, "C %s %d %u %u %u %u %u %u %u %u", FMT[i].name, SHAPE[s].type, SHAPE[s].w, SHAPE[s].h, SHAPE[s].d, SHAPE[s].mips,
                            SHAPE[s].samples, lvl, layer, cs.last_layer - layer + 1);
                    words(f, w, 6);
                    fprintf(f, "\n");
                }
                if (zs) {
                    struct ac_ds_state ds = {.surf = &surf, .va = dummy, .format = FMT[i].p, .width = SHAPE[s].w, .height = SHAPE[s].h, .level = lvl,
                        .num_levels = SHAPE[s].mips, .num_samples = SHAPE[s].samples, .first_layer = layer, .last_layer = SHAPE[s].d - 1,
                        .stencil_only = !has_z, .htile_enabled = htile, .htile_stencil_disabled = 0}   /* radv_image_tile_stencil_disabled: never on gfx1013 */;
                    struct ac_ds_surface a = {0}, b = {0};
                    ac_init_ds_surface(&info, &ds, &a);
                    struct ac_mutable_ds_state ms = {.ds = &a, .format = FMT[i].p, .tc_compat_htile_enabled = htile, .zrange_precision = 1};
                    ac_set_mutable_ds_surface_fields(&info, &ms, &b);
                    uint32_t w[] = {(uint32_t)b.db_depth_base, (uint32_t)b.db_stencil_base, b.db_depth_view, b.db_depth_size, b.db_z_info, b.db_stencil_info,
                                    (uint32_t)b.u.gfx6.db_htile_data_base, b.u.gfx6.db_htile_surface};
                    fprintf(f, "Z %s %d %u %u %u %u %u %d %u %u", FMT[i].name, SHAPE[s].type, SHAPE[s].w, SHAPE[s].h, SHAPE[s].d, SHAPE[s].mips,
                            SHAPE[s].samples, htile, lvl, layer);
                    words(f, w, 8);
                    fprintf(f, "\n");
                }
            }
        }
    uint32_t seed = 7;
    for (int i = 0; i < 64; i++) {                   // buffers: raw ones, and structured ones as RADV describes vertex buffers
        const uint64_t va = (uint64_t)(rnd(&seed) & 0xffff) << 32 | (rnd(&seed) << 8 & 0xfffffffc);
        const uint32_t stride = i & 1 ? rnd(&seed) % 2048 : 0, size = rnd(&seed);
        uint32_t w[4];
        ac_build_raw_buffer_descriptor(GFX10, true, va, size, w);
        const struct ac_buffer_state st = {.va = va, .size = size, .stride = stride, .format = PIPE_FORMAT_R32_UINT, .swizzle = {PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W},
                                           .gfx10_oob_select = V_008F0C_OOB_SELECT_STRUCTURED, .has_desc_resource_level = 1};
        if (stride) ac_build_buffer_descriptor(GFX10, &st, w);
        fprintf(f, "V %llu %u %u", (unsigned long long)va, stride, size);
        words(f, w, 4);
        fprintf(f, "\n");
    }
    for (int i = 0; i < 400; i++) {                  // samplers: random states
        uint32_t aniso = rnd(&seed) % 5, linear = rnd(&seed), wrap[3] = {rnd(&seed) % 8, rnd(&seed) % 8, rnd(&seed) % 8}, cmp = rnd(&seed) % 8;
        uint32_t mip = rnd(&seed) % 3, border = rnd(&seed) % 4, reduce = rnd(&seed) % 3;
        int lo = rnd(&seed) % 1024, hi = lo + rnd(&seed) % 3072, bias = (int)(rnd(&seed) % 4096) - 2048;
        struct ac_sampler_state st = {.address_mode_u = wrap[0], .address_mode_v = wrap[1], .address_mode_w = wrap[2], .max_aniso_ratio = aniso,
            .depth_compare_func = cmp, .cube_wrap = linear >> 2 & 1, .mag_filter = (linear & 1) + (aniso ? 2 : 0), .min_filter = (linear >> 1 & 1) + (aniso ? 2 : 0),
            .mip_filter = mip, .filter_mode = reduce, .border_color_type = border, .min_lod = lo / 256.0f, .max_lod = hi / 256.0f, .lod_bias = bias / 256.0f,
            .trunc_coord = !(linear & 3), .aniso_single_level = 0};
        uint32_t w[4];
        ac_build_sampler_descriptor(GFX10, &st, w);
        fprintf(f, "P %u %u %u %u %u %u %u %u %u %u %d %d %d", wrap[0], wrap[1], wrap[2], aniso, linear & 1, linear >> 1 & 1, mip, cmp, linear >> 2 & 1,
                border | reduce << 2, lo, hi, bias);
        words(f, w, 4);
        fprintf(f, "\n");
    }
    return 1;
}

// One element of random bits in each format and what Mesa reads from it: 32-bit floats, or integers. BC blocks go to a table
// of their own, each with its 16 texels as the 8-bit (BC6H: 16-bit float) numbers the block encodes.
static void texels(FILE *f, FILE *bc) {
    fprintf(bc, "// Written by tools/ref/mesa_ref.c: random blocks and the texels Mesa 26.3.3 decodes from them. Do not edit.\n");
    uint32_t s = 7;
    for (int i = 0; i < FMTS; i++) {
        const struct util_format_description *d = util_format_description(FMT[i].p);
        uint32_t bytes = d->block.bits / 8, is_bc = d->block.width == 4;
        if (util_format_is_depth_and_stencil(FMT[i].p) || (is_bc && d->colorspace == UTIL_FORMAT_COLORSPACE_SRGB)) continue;
        if (is_bc) fprintf(bc, "[PDIRECT_FORMAT_%s] = {{\n", FMT[i].name);
        for (int k = 0; k < (is_bc ? 32 : 64); k++) {
            uint8_t raw[16];
            for (int b = 0; b < 16; b++) raw[b] = rnd(&s);
            int bc7 = strstr(FMT[i].name, "BC7") != 0, bc6 = strstr(FMT[i].name, "BC6") != 0;
            if (bc7) raw[0] = (raw[0] & (0xfe << (k % 8))) | 1 << (k % 8);            // every mode as often
            if (bc6) { static const uint8_t M[] = {0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15}; raw[0] = (raw[0] & (M[k % 14] < 2 ? 0xfc : 0xe0)) | M[k % 14]; }
            if (!is_bc) {
                uint32_t out[4] = {0};
                if (d->format == PIPE_FORMAT_Z16_UNORM || d->format == PIPE_FORMAT_Z32_FLOAT) {
                    util_format_unpack_z_float(d->format, (float *)out, raw, 1);
                    out[3] = 0x3f800000;
                } else if (d->format == PIPE_FORMAT_S8_UINT) out[0] = raw[0], out[3] = 1;
                else util_format_unpack_rgba(FMT[i].p, out, raw, 1);
                fprintf(f, "%s ", FMT[i].name);
                for (uint32_t b = 0; b < bytes; b++) fprintf(f, "%02x", raw[b]);
                fprintf(f, " %08x %08x %08x %08x\n", out[0], out[1], out[2], out[3]);
                continue;
            }
            float px[4][4][4];
            const struct util_format_unpack_description *u = util_format_unpack_description(FMT[i].p);
            u->unpack_rgba_rect ? u->unpack_rgba_rect(px, 64, raw, bytes, 4, 4) : util_format_unpack_rgba_rect(FMT[i].p, px, 64, raw, bytes, 4, 4);
            fprintf(bc, "    {{");
            for (uint32_t b = 0; b < bytes; b++) fprintf(bc, "%u,", raw[b]);
            fprintf(bc, "}, {");
            int snorm = strstr(FMT[i].name, "SNORM") != 0;
            for (int t = 0; t < 16; t++)
                for (int c = 0; c < 4; c++) {
                    float v = px[t / 4][t % 4][c];
                    if (bc6) fprintf(bc, "%u,", c == 3 ? 0x3c00 : _mesa_float_to_half(v));
                    else fprintf(bc, "%ld,", snorm ? lroundf(v * 127) & 0xffff : lroundf(v * 255));
                }
            fprintf(bc, "}},\n");
        }
        if (is_bc) fprintf(bc, "}},\n");
    }
}

int main(int argc, char **argv) {
    if (argc != 8) return fprintf(stderr, "usage: mesa_ref FORMATS.h FORMATS.inc SWIZZLE.inc SURFACES.txt DESCRIPTORS.txt TEXELS.txt BC_BLOCKS.inc\n"), 2;
    chip();
    struct ac_addrlib *lib = ac_addrlib_create(&info, NULL);
    addr = ac_addrlib_get_handle(lib);
    FILE *n = fopen(argv[1], "w"), *a = fopen(argv[2], "w"), *z = fopen(argv[3], "w"), *b = fopen(argv[4], "w"), *c = fopen(argv[5], "w"), *x = fopen(argv[6], "w"), *y = fopen(argv[7], "w");
    if (!a || !b || !c || !z || !n) return perror("open"), 1;
    texels(x, y), fclose(x), fclose(y);
    format_names(n), formats(a);
    int ok = swizzle(z) && surfaces(b) && descriptors(c, lib);
    return fclose(n) | fclose(z) | fclose(a) | fclose(b) | fclose(c) | !ok;
}

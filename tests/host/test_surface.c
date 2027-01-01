#include <math.h>
// Layouts, addresses and descriptors against Mesa's (tests/golden, written by tools/ref/mesa_ref.c).
//   test_surface GOLDEN_DIR
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pdirect/pdirect.h"
#include "pdirect/surface.h"
#include "../../src/platform/texel.h"

static uint32_t checks, failures;
static const char *where = "";
#define CHECK(c, ...) do { \
        checks++; \
        if (!(c) && failures++ < 30) printf("%s:%d: %s: ", __FILE__, __LINE__, #c), printf(__VA_ARGS__), printf("\n    %.150s\n", where); \
    } while (0)

static const char *const NAME[] = {
    "",
#define F(name, ...) #name,
#include "../../src/core/formats.inc"
#undef F
};
static uint8_t format_of(const char *s, size_t n) {
    for (uint8_t i = 1; i < PDIRECT_FORMAT_COUNT_; i++)
        if (strlen(NAME[i]) == n && !memcmp(NAME[i], s, n)) return i;
    CHECK(0, "format %.*s", (int)n, s);
    return 0;
}

// Reads numbers from a line, whatever separates them
typedef struct { const char *at; } In;
static uint64_t num(In *in, int base) {
    while (*in->at == ' ' || *in->at == ':') in->at++;
    char *end;
    uint64_t v = strtoull(in->at, &end, base);
    CHECK(end != in->at, "number expected at %.20s", in->at);
    in->at = end;
    return v;
}
static int word(In *in, char c) {
    const char *p = in->at;
    while (*p == ' ') p++;
    if (*p != c || (p[1] != ' ' && p[1])) return 0;
    in->at = p + 1;
    return 1;
}
static uint8_t name(In *in) {
    while (*in->at == ' ') in->at++;
    size_t n = strcspn(in->at, " ");
    uint8_t f = format_of(in->at, n);
    in->at += n;
    return f;
}
static PdirectSurfaceDesc shape(In *in) {
    PdirectSurfaceDesc d = {0};
    d.format = name(in), d.type = (uint8_t)num(in, 10), d.width = (uint32_t)num(in, 10), d.height = (uint32_t)num(in, 10), d.depth = (uint32_t)num(in, 10);
    d.mips = (uint8_t)num(in, 10), d.samples = (uint8_t)num(in, 10);
    return d;
}

static uint32_t rnd(uint32_t *s) { return *s = *s * 1664525u + 1013904223u, *s >> 8; }

static void plane(In *in, const PdirectSurface *s, int i) {
    const PdirectPlane *p = &s->plane[i];
    const PdirectSurfaceDesc *d = &s->desc;
    CHECK(num(in, 10) == p->sw_mode, "tiling %u", p->sw_mode);
    uint64_t bw = num(in, 10), bh = num(in, 10), slice = num(in, 10), size = num(in, 10), align = num(in, 10), tail = num(in, 10);
    CHECK(d->linear || (bw == 1u << p->block_w_log2 && bh == 1u << p->block_h_log2), "block %u %u", 1u << p->block_w_log2, 1u << p->block_h_log2);
    CHECK(slice == p->slice_bytes && size == slice * d->depth, "slice %llu", (unsigned long long)p->slice_bytes);
    CHECK(align == s->align, "align %u", s->align);
    CHECK(tail == p->first_tail, "first mip of the tail %u", p->first_tail);
    for (uint32_t m = 0; m < d->mips; m++) {
        uint64_t at = num(in, 10), pitch = num(in, 10);
        num(in, 10), num(in, 10);                    // the tail's origin: the addresses below cover it
        CHECK(at == p->mip_offset[m], "mip %u at %llu", m, (unsigned long long)p->mip_offset[m]);
        CHECK(m >= tail || pitch == p->mip_pitch[m], "mip %u pitch %u", m, p->mip_pitch[m]);
    }
    uint32_t seed = 1, w, h;
    uint64_t hash = 14695981039346656037ull;
    pdirect_mip_size(s, i, 0, &w, &h);
    for (int k = 0; k < 256; k++) {                  // the same places as mesa_ref.c
        uint32_t m = rnd(&seed) % d->mips, x = rnd(&seed) % (w >> m ? w >> m : 1), y = rnd(&seed) % (h >> m ? h >> m : 1);
        uint32_t z = rnd(&seed) % (d->type == PDIRECT_3D ? (d->depth >> m ? d->depth >> m : 1) : d->depth), n = rnd(&seed) % d->samples;
        uint64_t at = pdirect_surface_offset(s, i, m, x, y, z, n);
        CHECK(at < s->bytes, "outside the image");
        hash = (hash ^ (at - p->offset)) * 1099511628211ull;
    }
    CHECK(num(in, 16) == hash, "addresses differ");
}

static void surfaces(FILE *f) {
    char line[2000];
    uint32_t n = 0;
    for (; fgets(line, sizeof line, f); n++) {
        line[strcspn(line, "\n")] = 0, where = line;
        In in = {line};
        PdirectSurfaceDesc d = shape(&in);
        d.linear = (uint8_t)num(&in, 10);
        PdirectFormatInfo fi = pdirect_format_info(d.format);
        d.htile = fi.depth;
        PdirectSurface s;
        CHECK(pdirect_surface_layout(&d, &s), "refused");
        CHECK(s.plane_count == 1u + (fi.depth && fi.stencil), "%u planes", s.plane_count);
        int i = 0;
        if (!word(&in, 'S')) plane(&in, &s, i++);
        else in.at = strstr(line, " S ") + 2, plane(&in, &s, i++);
        if (word(&in, 'H')) {
            num(&in, 10), num(&in, 10), num(&in, 10);
            uint64_t slice = num(&in, 10), size = num(&in, 10);
            CHECK(slice == s.htile_slice_bytes && size == s.htile_bytes, "HTILE %llu %llu", (unsigned long long)s.htile_slice_bytes, (unsigned long long)s.htile_bytes);
            CHECK(s.htile_offset % 32768 == 0 && s.htile_offset + size == s.bytes, "HTILE's place");
            for (uint32_t m = 0; m < d.mips; m++) num(&in, 10), num(&in, 10);
        }
        if (word(&in, 'S')) plane(&in, &s, i++);
        CHECK(!*in.at || strspn(in.at, " ") == strlen(in.at), "left over: %s", in.at);
    }
    printf("%u surfaces\n", n);
    CHECK(n > 1300, "%u surfaces", n);
}

static void same(In *in, const uint32_t *got, int n, const char *what) {
    for (int i = 0; i < n; i++) {
        uint32_t want = (uint32_t)num(in, 16);
        CHECK(want == got[i], "%s word %d: %08x, Mesa has %08x", what, i, got[i], want);
    }
}

static void descriptors(FILE *f) {
    const uint64_t gpu = 0x4012340000ull;
    char line[600];
    uint32_t count[5] = {0};
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\n")] = 0, where = line;
        In in = {line + 1};
        PdirectSurface s;
        if (*line == 'P') {
            PdirectSamplerDesc d = {0};
            for (int i = 0; i < 3; i++) d.wrap[i] = (uint8_t)num(&in, 10);
            d.aniso_log2 = (uint8_t)num(&in, 10), d.mag_linear = (uint8_t)num(&in, 10), d.min_linear = (uint8_t)num(&in, 10), d.mip_filter = (uint8_t)num(&in, 10);
            d.compare = (uint8_t)num(&in, 10), d.cube_seams = !num(&in, 10);
            uint64_t v = num(&in, 10);
            d.border = v & 3, d.reduce = (uint8_t)(v >> 2);
            d.min_lod = (float)num(&in, 10) / 256, d.max_lod = (float)num(&in, 10) / 256, d.lod_bias = (float)(int64_t)num(&in, 10) / 256;
            uint32_t w[4];
            pdirect_sampler_desc(w, &d);
            same(&in, w, 4, "sampler");
            count[3]++;
            continue;
        }
        if (*line == 'V') {
            const uint64_t va = num(&in, 10), stride = num(&in, 10), size = num(&in, 10);
            uint32_t w[4];
            pdirect_buffer_desc(w, va, (uint32_t)stride, (uint32_t)size);
            same(&in, w, 4, "buffer");
            count[4]++;
            continue;
        }
        PdirectSurfaceDesc d = shape(&in);
        if (*line == 'T') {
            PdirectTextureView v = {0};
            d.htile = (uint8_t)num(&in, 10), v.stencil = (uint8_t)num(&in, 10), v.first_mip = (uint8_t)num(&in, 10), v.first_layer = (uint16_t)num(&in, 10);
            uint8_t want[4];
            for (int i = 0; i < 4; i++) want[i] = (uint8_t)num(&in, 10);   // the format's own channels: what a plain view has to choose
            v.type = d.type == PDIRECT_3D ? PDIRECT_VIEW_3D : d.type == PDIRECT_CUBE ? PDIRECT_VIEW_CUBE : d.depth > 1 ? PDIRECT_VIEW_2D_ARRAY : PDIRECT_VIEW_2D;
            uint32_t w[8] = {0};
            CHECK(pdirect_surface_layout(&d, &s), "refused");
            if (d.htile && v.stencil && d.mips > 1) {
                CHECK(!pdirect_texture_desc(w, &s, gpu, &v), "compressed stencil with mips reads wrong on this chip");
                continue;
            }
            CHECK(pdirect_texture_desc(w, &s, gpu, &v), "refused");
            same(&in, w, 8, "texture");
            static const uint8_t HW[] = {4, 5, 6, 7, 0, 1};
            uint32_t w2[8];
            const int own = !v.stencil && !pdirect_format_info(d.format).depth;
            memcpy(v.sel, (const uint8_t[]){PDIRECT_SEL_A, PDIRECT_SEL_SAME, PDIRECT_SEL_1, PDIRECT_SEL_R}, 4);
            CHECK(pdirect_texture_desc(w2, &s, gpu, &v), "refused");
            for (int i = 0; i < 4; i++) CHECK(!own || (w[3] >> 3 * i & 7) == HW[want[i]], "channel %d of a plain view", i);
            CHECK((w2[3] & 7) == (w[3] >> 9 & 7) && (w2[3] >> 3 & 7) == (w[3] >> 3 & 7) && (w2[3] >> 6 & 7) == 1 && (w2[3] >> 9 & 7) == (w[3] & 7), "a view's own order: %03x of %03x",
                  w2[3] & 0xfff, w[3] & 0xfff);
            count[0]++;
        } else if (*line == 'C') {
            uint32_t mip = (uint32_t)num(&in, 10), layer = (uint32_t)num(&in, 10), layers = (uint32_t)num(&in, 10);
            PdirectColorRegs r = {0};
            CHECK(pdirect_surface_layout(&d, &s) && pdirect_color_regs(&r, &s, gpu, 0, mip, layer, layers), "refused");
            CHECK(r.base_hi == 0, "high half %x", r.base_hi);
            same(&in, &r.base, 6, "colour");
            count[1]++;
        } else {
            d.htile = (uint8_t)num(&in, 10);
            uint32_t mip = (uint32_t)num(&in, 10), layer = (uint32_t)num(&in, 10);
            PdirectDepthRegs r = {0};
            CHECK(pdirect_surface_layout(&d, &s) && pdirect_depth_regs(&r, &s, gpu, mip, layer, d.depth - layer), "refused");
            same(&in, &r.z_base, 8, "depth");
            count[2]++;
        }
    }
    printf("%u textures, %u colour targets, %u depth targets, %u samplers, %u buffers\n", count[0], count[1], count[2], count[3], count[4]);
    CHECK(count[0] > 600 && count[1] > 400 && count[2] > 60 && count[3] == 400 && count[4] == 64, "too few cases");
}

// Every element of an image has a place of its own, and what is written reads back
static void round_trip(void) {
    static const PdirectSurfaceDesc D[] = {
        {PDIRECT_FORMAT_RGBA8_UNORM, PDIRECT_2D, 9, 1, 0, 0, 300, 200, 3}, {PDIRECT_FORMAT_BC1_UNORM, PDIRECT_2D, 9, 1, 0, 0, 257, 131, 1},
        {PDIRECT_FORMAT_R8_UNORM, PDIRECT_3D, 7, 1, 0, 0, 100, 40, 17}, {PDIRECT_FORMAT_RGBA32_FLOAT, PDIRECT_CUBE, 7, 1, 0, 0, 64, 64, 6},
        {PDIRECT_FORMAT_D32_FLOAT_S8_UINT, PDIRECT_2D, 8, 1, 0, 1, 200, 150, 2}, {PDIRECT_FORMAT_RG8_UNORM, PDIRECT_2D, 1, 1, 1, 0, 77, 33, 1},
        {PDIRECT_FORMAT_RGBA16_FLOAT, PDIRECT_2D, 1, 4, 0, 0, 150, 99, 2}, {PDIRECT_FORMAT_R8_UNORM, PDIRECT_2D, 1, 8, 0, 0, 150, 99, 1}, {PDIRECT_FORMAT_D16_UNORM, PDIRECT_2D, 8, 1, 0, 1, 255, 255, 1}};
    for (size_t i = 0; i < sizeof D / sizeof *D; i++) {
        PdirectSurface s;
        char text[80];
        snprintf(text, sizeof text, "round trip %zu", i), where = text;
        CHECK(pdirect_surface_layout(&D[i], &s), "refused");
        uint8_t *used = calloc(1, s.bytes), *image = malloc(s.bytes);
        uint32_t clash = 0, outside = 0;
        for (uint32_t p = 0; p < s.plane_count; p++)
            for (uint32_t m = 0; m < s.desc.mips; m++)
                for (uint32_t z = 0; z < (s.desc.type == PDIRECT_3D ? (s.desc.depth >> m ? s.desc.depth >> m : 1) : s.desc.depth); z++) {
                    uint32_t w, h, b = 1u << s.plane[p].bytes_log2;
                    pdirect_mip_size(&s, (int)p, m, &w, &h);
                    for (uint32_t y = 0; y < h; y++)
                        for (uint32_t x = 0; x < w * s.desc.samples; x++) {
                            uint64_t at = pdirect_surface_offset(&s, (int)p, m, x / s.desc.samples, y, z, x % s.desc.samples);
                            if (at % b || at + b > (s.htile_bytes ? s.htile_offset : s.bytes)) outside++;
                            else clash += used[at]++;
                        }
                    uint8_t *rows = malloc((size_t)w * h * b), *back = calloc(w * h, b);
                    for (uint32_t k = 0; k < w * h * b; k++) rows[k] = (uint8_t)(k * 7 + m * 13 + z);
                    pdirect_surface_write(&s, (int)p, m, z, image, rows, w * b);
                    pdirect_surface_read(&s, (int)p, m, z, image, back, w * b);
                    CHECK(!memcmp(rows, back, (size_t)w * h * b), "mip %u slice %u", m, z);
                    free(rows), free(back);
                }
        CHECK(!clash && !outside, "%u share a place, %u outside", clash, outside);
        free(used), free(image);
    }
}

static void refusals(void) {
    where = "refusals";
    static const PdirectSurfaceDesc BAD[] = {
        {0, PDIRECT_2D, 1, 1, 0, 0, 4, 4, 1}, {200, PDIRECT_2D, 1, 1, 0, 0, 4, 4, 1}, {PDIRECT_FORMAT_R8_UNORM, 3, 1, 1, 0, 0, 4, 4, 1},
        {PDIRECT_FORMAT_R8_UNORM, PDIRECT_2D, 4, 1, 0, 0, 4, 4, 1}, {PDIRECT_FORMAT_R8_UNORM, PDIRECT_2D, 1, 3, 0, 0, 4, 4, 1}, {PDIRECT_FORMAT_R8_UNORM, PDIRECT_2D, 2, 4, 0, 0, 4, 4, 1},
        {PDIRECT_FORMAT_BC1_UNORM, PDIRECT_2D, 1, 2, 0, 0, 4, 4, 1}, {PDIRECT_FORMAT_R8_UNORM, PDIRECT_CUBE, 1, 1, 0, 0, 4, 8, 6}, {PDIRECT_FORMAT_R8_UNORM, PDIRECT_CUBE, 1, 1, 0, 0, 4, 4, 5},
        {PDIRECT_FORMAT_D32_FLOAT, PDIRECT_3D, 1, 1, 0, 0, 4, 4, 4}, {PDIRECT_FORMAT_R8_UNORM, PDIRECT_2D, 1, 1, 0, 1, 4, 4, 1}, {PDIRECT_FORMAT_D32_FLOAT, PDIRECT_2D, 1, 1, 1, 0, 4, 4, 1},
        {PDIRECT_FORMAT_R8_UNORM, PDIRECT_2D, 1, 1, 0, 0, 0, 4, 1}, {PDIRECT_FORMAT_R8_UNORM, PDIRECT_2D, 1, 1, 0, 0, 16385, 4, 1}, {PDIRECT_FORMAT_R8_UNORM, PDIRECT_2D, 1, 0, 0, 0, 4, 4, 1}};
    PdirectSurface s;
    for (size_t i = 0; i < sizeof BAD / sizeof *BAD; i++) CHECK(!pdirect_surface_layout(&BAD[i], &s), "case %zu taken", i);
    uint32_t t[8];
    PdirectColorRegs c;
    PdirectDepthRegs z;
    CHECK(pdirect_surface_layout(&(PdirectSurfaceDesc){PDIRECT_FORMAT_RGBA8_UNORM, PDIRECT_2D, 3, 1, 0, 0, 64, 64, 4}, &s), "refused");
    CHECK(pdirect_texture_desc(t, &s, 65536, &(PdirectTextureView){.type = PDIRECT_VIEW_2D_ARRAY, .format = PDIRECT_FORMAT_RGBA8_SRGB}), "sRGB view");
    CHECK(pdirect_texture_desc(t, &s, 65536, &(PdirectTextureView){.type = PDIRECT_VIEW_2D, .first_layer = 2, .layers = 1}), "one layer");
    CHECK(!pdirect_texture_desc(t, &s, 65536, &(PdirectTextureView){.type = PDIRECT_VIEW_2D}), "4 layers as one");
    CHECK(!pdirect_texture_desc(t, &s, 65536, &(PdirectTextureView){.type = PDIRECT_VIEW_2D_ARRAY, .format = PDIRECT_FORMAT_R8_UNORM}), "other size");
    CHECK(!pdirect_texture_desc(t, &s, 256, &(PdirectTextureView){.type = PDIRECT_VIEW_2D_ARRAY}), "alignment");
    CHECK(!pdirect_texture_desc(t, &s, 65536, &(PdirectTextureView){.type = PDIRECT_VIEW_2D_ARRAY, .first_mip = 3}), "mip 3 of 3");
    CHECK(!pdirect_texture_desc(t, &s, 65536, &(PdirectTextureView){.type = PDIRECT_VIEW_2D_ARRAY, .stencil = 1}), "no stencil");
    CHECK(!pdirect_color_regs(&c, &s, 65536, 0, 3, 0, 1) && !pdirect_color_regs(&c, &s, 65536, 0, 0, 3, 2) && !pdirect_color_regs(&c, &s, 65536, PDIRECT_FORMAT_BC1_UNORM, 0, 0, 1), "targets");
    CHECK(!pdirect_color_regs(&c, &s, 65536, PDIRECT_FORMAT_RGB9E5_FLOAT, 0, 0, 1), "RGB9E5 is no target on this chip");
    CHECK(!pdirect_depth_regs(&z, &s, 65536, 0, 0, 1), "colour as depth");
}

// The number formats of the software GPU against Mesa's, and back
static void texels(FILE *f) {
    char line[200];
    uint32_t n = 0;
    for (; fgets(line, sizeof line, f); n++) {
        line[strcspn(line, "\n")] = 0, where = line;
        In in = {line};
        uint8_t fmt = name(&in), raw[16] = {0}, back[16] = {0};
        uint32_t got[4], want, bytes = pdirect_format_info(fmt).bytes, nan = 0;
        while (*in.at == ' ') in.at++;
        for (uint32_t i = 0; i < bytes; i++, in.at += 2) {
            char two[3] = {in.at[0], in.at[1], 0};
            raw[i] = (uint8_t)strtoul(two, NULL, 16);
        }
        CHECK(texel_decode(fmt, raw, got), "not decoded");
        for (int c = 0; c < 4; c++) {
            want = (uint32_t)num(&in, 16);
            int is_nan = !texel_is_int(fmt) && (want & 0x7fffffff) > 0x7f800000;
            nan |= (uint32_t)is_nan;
            // Mesa's floats from fixed point may be one step off the nearest float, by the way it multiplies
            CHECK(is_nan ? (got[c] & 0x7fffffff) > 0x7f800000 : got[c] - want + 1 <= (texel_is_int(fmt) ? 1u : 2u) && (!texel_is_int(fmt) || got[c] == want),
                  "channel %d: %08x, Mesa has %08x", c, got[c], want);
        }
        if (nan || fmt == PDIRECT_FORMAT_RGB9E5_FLOAT) continue;
        CHECK(texel_encode(fmt, got, back), "not encoded");
        int lowest = strstr(NAME[fmt], "SNORM") != NULL;     // two codes mean -1
        CHECK(lowest || !memcmp(raw, back, bytes), "encoded as %02x%02x%02x%02x...", back[0], back[1], back[2], back[3]);
    }
    printf("%u texels\n", n);
    // The console's BC1 to BC5 round differently from Mesa's C code: by a step or two (Mesa cuts off where the console rounds)
    float most = 0;
    for (uint8_t fm = PDIRECT_FORMAT_BC1_UNORM; fm <= PDIRECT_FORMAT_BC5_SNORM; fm++)
        for (int k = 0; k < BC_BLOCKS && fm != PDIRECT_FORMAT_BC1_SRGB && fm != PDIRECT_FORMAT_BC2_SRGB && fm != PDIRECT_FORMAT_BC3_SRGB; k++)
            for (uint32_t t = 0; t < 16; t++) {
                uint32_t a[4], b[4];
                float x[4], y[4];
                bc_texel(fm, &bc_blocks(fm)[k], t, a);
                CHECK(texel_fetch(fm, bc_blocks(fm)[k].raw, t, b), "format %u", fm);
                memcpy(x, a, 16), memcpy(y, b, 16);
                for (int c = 0; c < 4; c++) most = fmaxf(most, fabsf(x[c] - y[c]) * (fm == PDIRECT_FORMAT_BC4_SNORM || fm == PDIRECT_FORMAT_BC5_SNORM ? 127 : 255));
            }
    CHECK(most < 2.5f, "BC1 to BC5 differ from Mesa by %f steps", (double)most);
    printf("BC1 to BC5 within %.2f steps of Mesa's C code\n", (double)most);
    CHECK(n > 3000 && bc_blocks(PDIRECT_FORMAT_BC7_SRGB) && !bc_blocks(PDIRECT_FORMAT_R8_UNORM), "%u texels", n);
}

// Vertex attributes against the words RADV would load: the format numbers are V_008F0C_GFX10_FORMAT_* of Mesa's amdgfxregs.h
static void vertex_descs(void) {
    static const struct { uint8_t format; uint32_t stride; uint64_t bytes; uint32_t records, word3; } T[] = {
        {PDIRECT_FORMAT_RGBA8_UNORM, 32, 320, 10, 0x11038fac}, {PDIRECT_VERTEX_RGB32_FLOAT, 12, 36, 3, 0x1104a3ac},
        {PDIRECT_VERTEX_RGB32_FLOAT, 16, 35, 2, 0x1104a3ac}, {PDIRECT_VERTEX_RGB32_FLOAT, 16, 11, 0, 0x1104a3ac},
        {PDIRECT_VERTEX_RGB10A2_SNORM, 0, 64, 64, 0x31033fac}, {PDIRECT_FORMAT_RG16_FLOAT, 4, 4, 1, 0x1101d22c},
        {PDIRECT_FORMAT_R8_UINT, 1, 5, 5, 0x11005204}, {PDIRECT_FORMAT_BGRA8_UNORM, 4, 8, 2, 0x11038f2e},
    };
    uint32_t v[4];
    for (size_t i = 0; i < sizeof T / sizeof *T; i++) {
        CHECK(pdirect_vertex_desc(v, T[i].format, 0x1234567890ull, T[i].stride, T[i].bytes), "format %u", T[i].format);
        CHECK(v[0] == 0x34567890 && v[1] == (0x12u | T[i].stride << 16) && v[2] == T[i].records && v[3] == T[i].word3,
              "format %u: %08x %08x %08x %08x", T[i].format, v[0], v[1], v[2], v[3]);
    }
    static const uint8_t NOT[] = {0, PDIRECT_FORMAT_BC1_UNORM, PDIRECT_FORMAT_D16_UNORM, PDIRECT_FORMAT_COUNT_, PDIRECT_VERTEX_END_, 255};
    for (size_t i = 0; i < sizeof NOT; i++) CHECK(!pdirect_vertex_desc(v, NOT[i], 0, 4, 4), "format %u", NOT[i]);
    CHECK(!pdirect_vertex_desc(v, PDIRECT_FORMAT_R8_UINT, 0, 0x4000, 4), "stride");
}

int main(int argc, char **argv) {
    vertex_descs();
    if (argc != 2) return fprintf(stderr, "usage: test_surface GOLDEN_DIR\n"), 2;
    char path[500];
    for (int i = 0; i < 3; i++) {
        snprintf(path, sizeof path, "%s/%s", argv[1], i == 2 ? "texels.txt" : i ? "descriptors.txt" : "surfaces.txt");
        FILE *f = fopen(path, "r");
        if (!f) return perror(path), 1;
        (i == 2 ? texels : i ? descriptors : surfaces)(f);
        fclose(f);
    }
    round_trip();
    refusals();
    printf("%u checks, %u failed\n", checks, failures);
    return !!failures;
}

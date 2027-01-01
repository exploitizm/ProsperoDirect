// M2: images, descriptors and the state of the 3D pipeline, each checked against what the CPU computes.
#include "rig.h"

#include "../src/platform/texel.h"
#include "color.ps.h"
#include "fetch.ps.h"
#include "fetch3d.ps.h"
#include "fetchms.ps.h"
#include "full.vs.h"
#include "sample.ps.h"

enum { FETCH, FETCH_3D, FETCH_MS, COLOR, SAMPLE, PS_COUNT, CELL_W = 128, CELL_H = 80, ACROSS = 8, DOWN = 12, POOL = 64 };
static struct {
    int ready;
    PdirectShaderCode vs, ps[PS_COUNT];
    PdirectPipeline copy[3][5];                      // by kind of image; to all samples, or to one of four
    PdirectSurface out;                              // RGBA32_UINT cells: what a shader read, bit for bit
    PdirectMem out_mem;
    PdirectMem images[32];                           // of the test that runs; the next one gives them back
    uint32_t image_count;
} rig;

typedef struct { PdirectSurface s; PdirectMem m; } Image;

static int rig_open(void) {
    if (!start(0)) return 0;
    while (rig.image_count) TRY(pdirect_mem_retire(&d, &rig.images[--rig.image_count], (PdirectFence){d.submitted}));
    pdirect_mem_poll(&d);
    if (rig.ready) return 1;
    static const struct { const void *p; size_t n; } PS[] = {{SH_FETCH_PS, sizeof SH_FETCH_PS}, {SH_FETCH3D_PS, sizeof SH_FETCH3D_PS},
        {SH_FETCHMS_PS, sizeof SH_FETCHMS_PS}, {SH_COLOR_PS, sizeof SH_COLOR_PS}, {SH_SAMPLE_PS, sizeof SH_SAMPLE_PS}};
    TRY(pdirect_shader_load(&d, SH_FULL_VS, sizeof SH_FULL_VS, &rig.vs));
    for (int i = 0; i < PS_COUNT; i++) TRY(pdirect_shader_load(&d, PS[i].p, PS[i].n, &rig.ps[i]));
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 5; k++)
            TRY(pdirect_pipeline_pack(&d, &(PdirectPipelineDesc){.vs = &rig.vs, .ps = &rig.ps[i], .hidden_samples = (uint16_t)(k ? ~(1u << (k - 1)) : 0)}, &rig.copy[i][k]));
    if (!pdirect_surface_layout(&(PdirectSurfaceDesc){.format = PDIRECT_FORMAT_RGBA32_UINT, .mips = 1, .samples = 1, .width = CELL_W * ACROSS, .height = CELL_H * DOWN, .depth = 1}, &rig.out)) return 0;
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, rig.out.bytes, rig.out.align, &rig.out_mem));
    return rig.ready = 1;
}
void surfaces_reset(void) { memset(&rig, 0, sizeof rig); }

static int image(Image *i, uint8_t format, PdirectSurfaceType type, uint32_t w, uint32_t h, uint32_t depth, uint32_t mips, uint32_t samples, int htile) {
    PdirectSurfaceDesc s = {.format = format, .type = (uint8_t)type, .mips = (uint8_t)mips, .samples = (uint8_t)samples, .htile = (uint8_t)htile, .width = w, .height = h, .depth = depth};
    if (!pdirect_surface_layout(&s, &i->s)) return say("  no layout for format %u, %u x %u", format, w, h), 0;
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, i->s.bytes, i->s.align, &i->m));
    if (rig.image_count == sizeof rig.images / sizeof *rig.images) return say("  too many images"), 0;
    rig.images[rig.image_count++] = i->m;
    return 1;
}
static uint32_t at_least_1(uint32_t v) { return v ? v : 1; }

static void push_full(PdirectCmd *c, const float rgba[4], float z0, float z1) {
    const float v[8] = {rgba[0], rgba[1], rgba[2], rgba[3], z0, z1, 0, 0};
    pdirect_set_user(c, 0, PDIRECT_US_PUSH_INLINE, (const uint32_t *)(const void *)v, 8);
}
// Copies a window of one mip, layer and sample of a texture to (x, y) of the bound target. sample -1: single-sampled.
static void fetch(PdirectCmd *c, const Image *i, int stencil, uint32_t mip, uint32_t layer, int sample, int only_sample,
                  uint32_t from_x, uint32_t from_y, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    static const float ZERO[4];
    int kind = i->s.desc.samples > 1 ? FETCH_MS : i->s.desc.type == PDIRECT_3D ? FETCH_3D : FETCH;
    uint32_t low = 0, *t = pdirect_table(c, 32, 32, &low);
    const uint32_t v[4] = {layer, sample >= 0 ? (uint32_t)sample : mip, from_x - x, from_y - y};
    PdirectTextureView view = {.type = kind == FETCH_3D ? PDIRECT_VIEW_3D : PDIRECT_VIEW_2D_ARRAY, .stencil = (uint8_t)stencil};
    if (!t || !pdirect_texture_desc(t, &i->s, i->m.gpu, &view)) {
        if (!c->error) c->error = PDIRECT_ERR_ARGUMENT;
        return;
    }
    const PdirectPipeline *p = &rig.copy[kind][only_sample ? sample + 1 : 0];
    if (c->pipeline != p) pdirect_bind_pipeline(c, p);
    push_full(c, ZERO, 0, 0);
    pdirect_set_user(c, 1, PDIRECT_US_TABLE_RES, &low, 1);
    pdirect_set_user(c, 1, PDIRECT_US_PUSH_INLINE, v, 4);
    pdirect_set_scissor(c, x, y, w, h);
    pdirect_draw(c, 3);
}
static int begin(PdirectFrame *f, uint32_t dwords, uint32_t labels) {
    PdirectChunkPlan plan = {.dwords = dwords, .table_bytes = 65536, .labels = (uint8_t)labels};
    TRY(pdirect_frame_begin(&d, &plan, 1, f));
    return 1;
}
static int finish(PdirectFrame *f) {
    PdirectFence fence;
    TRY(pdirect_submit(f, 0, 0, &fence));
    TRY(pdirect_fence_wait(&d, fence, 3000));
    return 1;
}
static void to_out(PdirectCmd *c) { pdirect_set_targets(c, &(PdirectTargets){.color[0] = {.surface = &rig.out, .gpu = rig.out_mem.gpu}}); }
static const uint32_t *out_at(uint32_t cell, uint32_t x, uint32_t y) {
    return (const uint32_t *)(const void *)(rig.out_mem.cpu + pdirect_surface_offset(&rig.out, 0, 0, cell % ACROSS * CELL_W + x, cell / ACROSS * CELL_H + y, 0, 0));
}

// ---- known elements ----

typedef struct { uint8_t raw[16]; uint32_t rgba[16][4]; } Element;   // rgba: of each texel of a block, or [0]
static uint32_t noise(uint32_t a, uint32_t b, uint32_t c, uint32_t e) {
    uint32_t h = a * 0x9e3779b1u ^ b * 0x85ebca77u ^ c * 0xc2b2ae3du ^ e * 0x27d4eb2fu;
    h ^= h >> 15, h *= 0x2c1b3c6du, h ^= h >> 12;
    return h ^ h >> 15;
}
static uint32_t pick(uint32_t mip, uint32_t x, uint32_t y, uint32_t layer, uint32_t sample) { return noise(x, y, mip * 64 + layer, sample + 1) % POOL; }

static void pool_of(uint8_t format, Element *e) {        // no NaN, and only codes that survive a round trip
    const BcBlock *b = bc_blocks(format);
    for (uint32_t k = 0; k < POOL; k++, e++) {
        memset(e, 0, sizeof *e);
        if (b) {
            memcpy(e->raw, b[k % BC_BLOCKS].raw, 16);
            for (uint32_t t = 0; t < 16; t++) texel_fetch(format, e->raw, t, e->rgba[t]);
            continue;
        }
        for (uint32_t tries = 0;; tries++) {
            uint8_t back[16] = {0};
            int bad = 0;
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t v = noise(k, i, format, tries);
                memcpy(e->raw + 4 * i, &v, 4);
            }
            if (!texel_decode(format, e->raw, e->rgba[0])) return;
            for (int c = 0; c < 4 && !texel_is_int(format); c++) {
                uint32_t a = e->rgba[0][c] & 0x7fffffff;
                bad |= a > 0x7f800000 || (a && a < 0x800000);    // a 32-bit denormal may be flushed on its way
            }
            uint32_t n = pdirect_format_info(format).bytes;
            if (!bad && (!texel_encode(format, e->rgba[0], back) || !memcmp(back, e->raw, n))) { texel_fetch(format, e->raw, 0, e->rgba[0]); break; }
        }
    }
}
// Every element of every mip, layer and sample of one plane gets one of the pool
static void fill_image(const Image *i, int plane, const Element *pool) {
    const PdirectSurfaceDesc *s = &i->s.desc;
    const uint32_t bytes = 1u << i->s.plane[plane].bytes_log2;
    for (uint32_t m = 0; m < s->mips; m++) {
        uint32_t w, h, layers = s->type == PDIRECT_3D ? at_least_1(s->depth >> m) : s->depth;
        pdirect_mip_size(&i->s, plane, m, &w, &h);
        for (uint32_t z = 0; z < layers; z++)
            for (uint32_t y = 0; y < h; y++)
                for (uint32_t x = 0; x < w; x++)
                    for (uint32_t k = 0; k < s->samples; k++)
                        memcpy(i->m.cpu + pdirect_surface_offset(&i->s, plane, m, x, y, z, k), pool[pick(m, x, y, z, k)].raw, bytes);
    }
}

// ---- texels: every format, read through a T# exactly where the CPU put it ----

typedef struct { uint32_t mip, layer, x, y, w, h; int sample; } Cell;
typedef struct { uint64_t exact, close, wrong; } Score;
static float as_float(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static int read_back(const Image *i, int stencil, const Element *pool, Score *score) {
    static Cell cell[ACROSS * DOWN];
    const PdirectSurfaceDesc *s = &i->s.desc;
    const uint8_t format = stencil ? PDIRECT_FORMAT_S8_UINT : s->format == PDIRECT_FORMAT_D32_FLOAT_S8_UINT ? PDIRECT_FORMAT_D32_FLOAT : s->format;
    uint32_t n = 0;
    for (uint32_t m = 0; m < s->mips; m++)
        for (uint32_t z = 0; z < (s->type == PDIRECT_3D ? at_least_1(s->depth >> m) : s->depth); z++)
            for (uint32_t k = 0; k < s->samples && n < ACROSS * DOWN; k++) {
                uint32_t w = at_least_1(s->width >> m), h = at_least_1(s->height >> m), cw = w < CELL_W ? w : CELL_W, ch = h < CELL_H ? h : CELL_H;
                cell[n++] = (Cell){m, z, w - cw, h - ch, cw, ch, s->samples > 1 ? (int)k : -1};   // the corner far from the origin
            }
    PdirectFrame f;
    if (!begin(&f, 65536, 1)) return 0;
    PdirectCmd *c = &f.chunk[0];
    pdirect_fill(c, rig.out_mem.gpu, rig.out.bytes, 0xdeadbeef);
    to_out(c);
    for (uint32_t k = 0; k < n; k++)
        fetch(c, i, stencil, cell[k].mip, cell[k].layer, cell[k].sample, 0, cell[k].x, cell[k].y, k % ACROSS * CELL_W, k / ACROSS * CELL_H, cell[k].w, cell[k].h);
    if (!finish(&f)) return 0;
    const uint32_t block = pdirect_format_info(format).block_log2, ints = (uint32_t)texel_is_int(format);
    uint64_t wrong = score->wrong;
    for (uint32_t k = 0; k < n; k++)
        for (uint32_t y = 0; y < cell[k].h; y++)
            for (uint32_t x = 0; x < cell[k].w; x++) {
                const uint32_t tx = cell[k].x + x, ty = cell[k].y + y, *got = out_at(k, x, y);
                const Element *e = &pool[pick(cell[k].mip, tx >> block, ty >> block, cell[k].layer, cell[k].sample > 0 ? (uint32_t)cell[k].sample : 0)];
                const uint32_t *want = e->rgba[block ? (ty & 3) * 4 + (tx & 3) : 0];
                if (!memcmp(got, want, 16)) { score->exact++; continue; }
                int close = !ints;                       // fixed point to float may round either way
                for (int ch = 0; ch < 4 && close; ch++) {
                    float a = as_float(got[ch]), b = as_float(want[ch]), diff = a > b ? a - b : b - a;
                    close = got[ch] == want[ch] || diff <= 1e-7f;
                }
                if (close) { score->close++; continue; }
                if (score->wrong++ == wrong)
                    say("  format %u mip %u layer %u sample %d at %u,%u: %08x %08x %08x %08x, expected %08x %08x %08x %08x", format, cell[k].mip, cell[k].layer,
                        cell[k].sample, tx, ty, got[0], got[1], got[2], got[3], want[0], want[1], want[2], want[3]);
            }
    return 1;
}

static const char *const FORMAT_NAME[] = {
    "",
#define F(name, ...) #name,
#include "../src/core/formats.inc"
#undef F
};

int step_texels(uint32_t only) {
    static Element pool[2][POOL];
    Score all = {0};
    uint32_t formats = 0;
    for (uint8_t f = 1; f < PDIRECT_FORMAT_COUNT_; f++) {
        if (only && only != f) continue;
        const PdirectFormatInfo info = pdirect_format_info(f);
        const int both = info.depth && info.stencil, zs = info.depth || info.stencil;
        const struct { PdirectSurfaceType type; uint32_t w, h, depth, mips, samples; } SHAPE[] = {
            {PDIRECT_2D, 600, 300, 2, 10, 1}, {PDIRECT_CUBE, 90, 90, 6, 7, 1}, {PDIRECT_3D, 70, 50, 9, 7, 1}, {PDIRECT_2D, 150, 100, 2, 1, 4}, {PDIRECT_2D, 90, 50, 1, 1, 2}};
        Score sc = {0};
        pool_of(both ? PDIRECT_FORMAT_D32_FLOAT : f, pool[0]), pool_of(PDIRECT_FORMAT_S8_UINT, pool[1]);
        for (int k = 0; k < 5; k++) {
            Image i;
            if ((zs && SHAPE[k].type == PDIRECT_3D) || (info.block_log2 && SHAPE[k].samples > 1)) continue;
            if (!rig_open() || !image(&i, f, SHAPE[k].type, SHAPE[k].w, SHAPE[k].h, SHAPE[k].depth, SHAPE[k].mips, SHAPE[k].samples, 0)) return 0;
            for (int p = 0; p <= both; p++) fill_image(&i, p, pool[p]);
            pdirect_mem_flush(&i.m);
            for (int p = 0; p <= both; p++) if (!read_back(&i, p, pool[p], &sc)) return 0;
        }
        formats++, all.exact += sc.exact, all.close += sc.close, all.wrong += sc.wrong;
        if (sc.close || sc.wrong) say("  %-20s exact %llu, within rounding %llu, wrong %llu", FORMAT_NAME[f], (unsigned long long)sc.exact, (unsigned long long)sc.close, (unsigned long long)sc.wrong);
    }
    say("  %u formats: %llu texels exact, %llu within rounding, %llu wrong", formats, (unsigned long long)all.exact, (unsigned long long)all.close, (unsigned long long)all.wrong);
    return formats && !all.wrong;
}

// ---- sample: what a sampler makes of the texels, at coordinates whose weights are exact ----

int step_sample(uint32_t arg) {
    (void)arg;
    static const struct { uint8_t wrap, border; } W[] = {{PDIRECT_WRAP, 0}, {PDIRECT_MIRROR, 0}, {PDIRECT_CLAMP, 0}, {PDIRECT_MIRROR_ONCE, 0},
                                                         {PDIRECT_CLAMP_BORDER, PDIRECT_BORDER_CLEAR}, {PDIRECT_CLAMP_BORDER, PDIRECT_BORDER_BLACK}, {PDIRECT_CLAMP_BORDER, PDIRECT_BORDER_WHITE}};
    static const uint8_t F[] = {PDIRECT_FORMAT_RGBA8_UNORM, PDIRECT_FORMAT_BC1_UNORM, PDIRECT_FORMAT_BC7_UNORM, PDIRECT_FORMAT_BGRA8_UNORM, PDIRECT_FORMAT_R8_UNORM, PDIRECT_FORMAT_RGBA8_SRGB};
    enum { WRAPS = sizeof W / sizeof *W, POINTS = 24, SIZE = 64, MIPS = 7, CASES = WRAPS * 2 * 3 * POINTS, ROW = 32 };
    static Element pool[POOL];
    static struct { float u, v; uint8_t wrap, linear, mip; } at[CASES];
    int ok = 1;
    for (uint32_t i = 0; i < sizeof F; i++) {
        Image tex, out;
        PdirectPipeline p;
        PdirectFrame f;
        if (!rig_open() || !image(&tex, F[i], PDIRECT_2D, SIZE, SIZE, 1, MIPS, 1, 0) || !image(&out, PDIRECT_FORMAT_RGBA16_FLOAT, PDIRECT_2D, ROW * 4, (CASES + ROW - 1) / ROW * 4, 1, 1, 1, 0)) return 0;
        pool_of(F[i], pool), fill_image(&tex, 0, pool), pdirect_mem_flush(&tex.m);
        TRY(pdirect_pipeline_pack(&d, &(PdirectPipelineDesc){.vs = &rig.vs, .ps = &rig.ps[SAMPLE]}, &p));
        if (!begin(&f, 65536, 1)) return 0;
        PdirectCmd *c = &f.chunk[0];
        pdirect_set_targets(c, &(PdirectTargets){.color[0] = {.surface = &out.s, .gpu = out.m.gpu}});
        pdirect_bind_pipeline(c, &p);
        for (uint32_t n = 0; n < CASES; n++) {
            const uint32_t set = n / POINTS, r = noise(n, i, 11, 12);
            at[n].wrap = (uint8_t)(set / 6), at[n].linear = set / 3 & 1, at[n].mip = (uint8_t)(set % 3 * 2);
            const float texels = (float)(SIZE >> at[n].mip), half = at[n].linear ? 0 : 0.5f / 256;     // nearest: never on an edge between two
            at[n].u = ((float)(int)(r % 1024) - 512) / 256 + half / texels, at[n].v = ((float)(int)(r >> 10 & 1023) - 512) / 256 + half / texels;
            if (n % POINTS == 0) {
                uint32_t low, *t = pdirect_table(c, 48, 32, &low);
                if (!t || !pdirect_texture_desc(t, &tex.s, tex.m.gpu, &(PdirectTextureView){.type = PDIRECT_VIEW_2D})) return 0;
                const uint8_t w = W[at[n].wrap].wrap;
                pdirect_sampler_desc(t + 8, &(PdirectSamplerDesc){.wrap = {w, w, w}, .mag_linear = at[n].linear, .min_linear = at[n].linear, .mip_filter = PDIRECT_MIP_POINT,
                                                                  .border = W[at[n].wrap].border, .min_lod = at[n].mip, .max_lod = at[n].mip});
                pdirect_set_user(c, 1, PDIRECT_US_TABLE_RES, &low, 1), pdirect_set_user(c, 1, PDIRECT_US_PUSH_INLINE, (const uint32_t *)(const void *)(const float[4]){1, 1, 1, 1}, 4);
            }
            push_full(c, (const float[4]){at[n].u, at[n].v, 0, 0}, 0, 0);
            pdirect_set_scissor(c, n % ROW * 4, n / ROW * 4, 4, 4);
            pdirect_draw(c, 3);
        }
        if (!finish(&f)) return 0;
        const uint32_t block = pdirect_format_info(F[i]).block_log2;
        uint32_t wrong = 0;
        float worst = 0;
        for (uint32_t n = 0; n < CASES; n++) {
            int x[2], y[2];
            float wx, wy, want[4] = {0}, got[4];
            uint32_t g[4];
            texel_coord(W[at[n].wrap].wrap, at[n].linear, at[n].u, SIZE >> at[n].mip, x, &wx), texel_coord(W[at[n].wrap].wrap, at[n].linear, at[n].v, SIZE >> at[n].mip, y, &wy);
            for (int k = 0; k < 4; k++) {
                const int tx = x[k & 1], ty = y[k >> 1], b = W[at[n].wrap].border;
                const float part = (k & 1 ? wx : 1 - wx) * (k & 2 ? wy : 1 - wy);
                for (int ch = 0; ch < 4; ch++) {
                    float v = b == PDIRECT_BORDER_WHITE || (b == PDIRECT_BORDER_BLACK && ch == 3) ? 1 : 0;
                    if (F[i] == PDIRECT_FORMAT_R8_UNORM && ch) v = ch == 3;          // channels a format lacks are 0, 0, 1 there as well
                    if (tx >= 0 && ty >= 0) v = as_float(pool[pick(at[n].mip, (uint32_t)tx >> block, (uint32_t)ty >> block, 0, 0)].rgba[block ? (ty & 3) * 4 + (tx & 3) : 0][ch]);
                    want[ch] += part * v;
                }
            }
            texel_decode(PDIRECT_FORMAT_RGBA16_FLOAT, out.m.cpu + pdirect_surface_offset(&out.s, 0, 0, n % ROW * 4 + 1, n / ROW * 4 + 1, 0, 0), g), memcpy(got, g, 16);
            float most = 0;
            for (int ch = 0; ch < 4; ch++) { float e = got[ch] - want[ch]; e = e < 0 ? -e : e; most = e > most ? e : most; }
            worst = most > worst ? most : worst;
            if (most > 1 / 512.0f && !wrong++) say("  %s wrap %u linear %u mip %u at %f %f: %f %f %f %f, expected %f %f %f %f", FORMAT_NAME[F[i]], W[at[n].wrap].wrap, at[n].linear, at[n].mip,
                (double)at[n].u, (double)at[n].v, (double)got[0], (double)got[1], (double)got[2], (double)got[3], (double)want[0], (double)want[1], (double)want[2], (double)want[3]);
        }
        say("  %-12s %u lookups, %u wrong, largest error %.5f", FORMAT_NAME[F[i]], CASES, wrong, (double)worst);
        ok &= !wrong;
    }
    return ok;
}

// ---- targets: the same images, drawn by the GPU and read by the CPU ----

int step_targets(uint32_t only) {
    static Element pool[POOL];
    uint64_t total = 0, wrong = 0;
    uint32_t formats = 0;
    for (uint8_t f = 1; f < PDIRECT_FORMAT_COUNT_; f++) {
        if (!pdirect_format_info(f).target || (only && only != f)) continue;
        const struct { PdirectSurfaceType type; uint32_t w, h, depth, mips, samples; } SHAPE[] = {
            {PDIRECT_2D, 300, 170, 2, 9, 1}, {PDIRECT_3D, 40, 50, 5, 6, 1}, {PDIRECT_2D, 150, 100, 2, 1, 4}, {PDIRECT_2D, 150, 100, 1, 1, 8}};
        pool_of(f, pool);
        uint64_t bad = 0;
        for (int k = 0; k < 3; k++) {
            Image from, to;
            if (!rig_open() || !image(&from, f, SHAPE[k].type, SHAPE[k].w, SHAPE[k].h, SHAPE[k].depth, SHAPE[k].mips, SHAPE[k].samples, 0) ||
                !image(&to, f, SHAPE[k].type, SHAPE[k].w, SHAPE[k].h, SHAPE[k].depth, SHAPE[k].mips, SHAPE[k].samples, 0)) return 0;
            fill_image(&from, 0, pool);
            memset(to.m.cpu, 0x5a, to.m.size);
            pdirect_mem_flush(&from.m), pdirect_mem_flush(&to.m);
            PdirectFrame fr;
            if (!begin(&fr, 65536, 1)) return 0;
            const PdirectSurfaceDesc *s = &to.s.desc;
            for (uint32_t m = 0; m < s->mips; m++)
                for (uint32_t z = 0; z < (s->type == PDIRECT_3D ? at_least_1(s->depth >> m) : s->depth); z++) {
                    pdirect_set_targets(&fr.chunk[0], &(PdirectTargets){.color[0] = {.surface = &to.s, .gpu = to.m.gpu, .mip = (uint8_t)m, .layer = (uint16_t)z}});
                    for (uint32_t n = 0; n < s->samples; n++)
                        fetch(&fr.chunk[0], &from, 0, m, z, s->samples > 1 ? (int)n : -1, s->samples > 1, 0, 0, 0, 0, at_least_1(s->width >> m), at_least_1(s->height >> m));
                }
            if (!finish(&fr)) return 0;
            const uint32_t bytes = pdirect_format_info(f).bytes;
            for (uint32_t m = 0; m < s->mips; m++) {
                uint32_t w, h;
                pdirect_mip_size(&to.s, 0, m, &w, &h);
                for (uint32_t z = 0; z < (s->type == PDIRECT_3D ? at_least_1(s->depth >> m) : s->depth); z++)
                    for (uint32_t y = 0; y < h; y++)
                        for (uint32_t x = 0; x < w; x++)
                            for (uint32_t n = 0; n < s->samples; n++) {
                                const uint64_t at = pdirect_surface_offset(&to.s, 0, m, x, y, z, n);
                                uint32_t g[4] = {0}, e[4] = {0};
                                total++;
                                if (!memcmp(to.m.cpu + at, from.m.cpu + at, bytes)) continue;
                                memcpy(g, to.m.cpu + at, bytes), memcpy(e, from.m.cpu + at, bytes);
                                if (!bad++) say("  %s shape %d mip %u layer %u sample %u at %u,%u: %08x %08x %08x %08x, drawn from %08x %08x %08x %08x", FORMAT_NAME[f], k, m, z, n, x, y,
                                                g[0], g[1], g[2], g[3], e[0], e[1], e[2], e[3]);
                            }
            }
        }
        if (bad) say("  %-20s %llu wrong", FORMAT_NAME[f], (unsigned long long)bad);
        wrong += bad, formats++;
    }
    say("  %u formats: %llu elements drawn, %llu not bit-exact", formats, (unsigned long long)total, (unsigned long long)wrong);
    return formats && !wrong;
}

// ---- blend ----

int step_blend(uint32_t arg) {
    (void)arg;
    static const PdirectBlend B[] = {
        {1, PDIRECT_BF_SRC_ALPHA, PDIRECT_BF_INV_SRC_ALPHA, PDIRECT_BO_ADD, PDIRECT_BF_ONE, PDIRECT_BF_INV_SRC_ALPHA, PDIRECT_BO_ADD, 0},
        {1, PDIRECT_BF_ONE, PDIRECT_BF_ONE, PDIRECT_BO_ADD, PDIRECT_BF_ONE, PDIRECT_BF_ONE, PDIRECT_BO_ADD, 0},
        {1, PDIRECT_BF_DST_COLOR, PDIRECT_BF_ZERO, PDIRECT_BO_ADD, PDIRECT_BF_DST_ALPHA, PDIRECT_BF_ZERO, PDIRECT_BO_ADD, 0},
        {1, PDIRECT_BF_ONE, PDIRECT_BF_ONE, PDIRECT_BO_SUBTRACT, PDIRECT_BF_ONE, PDIRECT_BF_ONE, PDIRECT_BO_REV_SUBTRACT, 0},
        {1, PDIRECT_BF_ONE, PDIRECT_BF_ONE, PDIRECT_BO_MIN, PDIRECT_BF_ONE, PDIRECT_BF_ONE, PDIRECT_BO_MAX, 0},
        {1, PDIRECT_BF_CONST_COLOR, PDIRECT_BF_INV_CONST_COLOR, PDIRECT_BO_ADD, PDIRECT_BF_CONST_ALPHA, PDIRECT_BF_INV_CONST_ALPHA, PDIRECT_BO_ADD, 0},
        {1, PDIRECT_BF_INV_DST_ALPHA, PDIRECT_BF_SRC_COLOR, PDIRECT_BO_ADD, PDIRECT_BF_SRC_ALPHA_SATURATE, PDIRECT_BF_ONE, PDIRECT_BO_ADD, 0},
        {1, PDIRECT_BF_INV_DST_COLOR, PDIRECT_BF_INV_SRC_COLOR, PDIRECT_BO_ADD, PDIRECT_BF_ZERO, PDIRECT_BF_ONE, PDIRECT_BO_ADD, 10}, // red and blue only
        {0, 0, 0, 0, 0, 0, 0, 5}};                                                                                 // green and alpha only
    enum { N = sizeof B / sizeof *B, W = 64, H = 64 };
    static const uint8_t F[] = {PDIRECT_FORMAT_RGBA8_UNORM, PDIRECT_FORMAT_BGRA8_UNORM, PDIRECT_FORMAT_RGBA16_FLOAT, PDIRECT_FORMAT_RGB10A2_UNORM, PDIRECT_FORMAT_RGBA8_SRGB, PDIRECT_FORMAT_R11G11B10_FLOAT};
    static const float SRC[4] = {0.75f, 0.3125f, 0.125f, 0.625f}, K[4] = {0.25f, 0.5f, 0.75f, 0.375f};   // exact as 16-bit floats
    int ok = 1;
    for (uint32_t i = 0; i < sizeof F; i++) {
        static uint8_t before[W * H][8];
        const uint32_t bytes = pdirect_format_info(F[i]).bytes, floats = F[i] == PDIRECT_FORMAT_RGBA16_FLOAT || F[i] == PDIRECT_FORMAT_R11G11B10_FLOAT;
        uint64_t exact = 0, near = 0, wrong = 0;
        for (uint32_t k = 0; k < N; k++) {
            Image t;
            PdirectPipeline p;
            PdirectFrame f;
            if (!rig_open() || !image(&t, F[i], PDIRECT_2D, W, H, 1, 1, 1, 0)) return 0;
            for (uint32_t n = 0; n < W * H; n++) {
                uint32_t v[4];
                for (uint32_t c = 0; c < 4; c++) { float x = (float)(noise(n, c, 3, 4) % 1024) / 1024; memcpy(&v[c], &x, 4); }
                texel_encode(F[i], v, before[n]);
                memcpy(t.m.cpu + pdirect_surface_offset(&t.s, 0, 0, n % W, n / W, 0, 0), before[n], bytes);
            }
            pdirect_mem_flush(&t.m);
            TRY(pdirect_pipeline_pack(&d, &(PdirectPipelineDesc){.vs = &rig.vs, .ps = &rig.ps[COLOR], .blend[0] = B[k]}, &p));
            if (!begin(&f, 4096, 1)) return 0;
            PdirectCmd *c = &f.chunk[0];
            pdirect_set_targets(c, &(PdirectTargets){.color[0] = {.surface = &t.s, .gpu = t.m.gpu}});
            pdirect_bind_pipeline(c, &p), pdirect_set_blend_color(c, K), push_full(c, SRC, 0, 0), pdirect_draw(c, 3);
            if (!finish(&f)) return 0;
            for (uint32_t n = 0; n < W * H; n++) {
                uint32_t old[4], got[4];
                float o[4], g[4], e[4];
                const uint8_t *raw = t.m.cpu + pdirect_surface_offset(&t.s, 0, 0, n % W, n / W, 0, 0);
                texel_decode(F[i], before[n], old), texel_decode(F[i], raw, got);
                memcpy(o, old, 16), memcpy(g, got, 16), memcpy(e, SRC, 16);
                if (B[k].enable) texel_blend(&B[k], !floats, SRC, o, K, e);
                int worst = 0;
                for (uint32_t c2 = 0; c2 < 4; c2++) {
                    if (B[k].no_write >> c2 & 1) e[c2] = o[c2];
                    if (F[i] == PDIRECT_FORMAT_R11G11B10_FLOAT && c2 == 3) continue;
                    if (F[i] == PDIRECT_FORMAT_R11G11B10_FLOAT && e[c2] < 0) e[c2] = 0;
                    if (!floats) e[c2] = e[c2] < 0 ? 0 : e[c2] > 1 ? 1 : e[c2];
                    // one step of the format: 1/255, 1/1023 and 1/3, or the last mantissa bit; sRGB steps are up to 1/110 wide
                    float step = F[i] == PDIRECT_FORMAT_RGBA8_SRGB && c2 < 3 ? 1 / 110.0f : F[i] == PDIRECT_FORMAT_RGB10A2_UNORM ? c2 == 3 ? 1 / 3.0f : 1 / 1023.0f : 1 / 255.0f;
                    if (floats) step = (e[c2] < 0 ? -e[c2] : e[c2]) / (bytes == 4 ? 32 : 1024) + 1e-6f;
                    float diff = (g[c2] > e[c2] ? g[c2] - e[c2] : e[c2] - g[c2]) / step;
                    int level = diff <= 0.5001f ? 0 : diff <= 1.001f ? 1 : 2;
                    if (level > worst) worst = level;
                    if (level == 2 && !wrong) say("  %s blend %u channel %u: %f with %f gave %f, expected %f", FORMAT_NAME[F[i]], k, c2, (double)SRC[c2], (double)o[c2], (double)g[c2], (double)e[c2]);
                }
                exact += !worst, near += worst == 1, wrong += worst == 2;
            }
        }
        say("  %-16s %u equations: %llu pixels rounded right, %llu one step off, %llu wrong", FORMAT_NAME[F[i]], N, (unsigned long long)exact, (unsigned long long)near, (unsigned long long)wrong);
        ok &= !wrong;
    }
    return ok;
}

// ---- depth, stencil and HTILE ----

enum { DW = 300, DH = 200 };
typedef struct { uint32_t x, y, w, h; float z0, z1; uint8_t pipeline, ref; } DepthDraw;

int step_depth(uint32_t arg) {
    (void)arg;
    static const uint8_t F[] = {PDIRECT_FORMAT_D16_UNORM, PDIRECT_FORMAT_D32_FLOAT, PDIRECT_FORMAT_D32_FLOAT_S8_UINT};
    static const float NONE[4] = {1, 1, 1, 0};
    int ok = 1;
    for (uint32_t fi = 0; fi < 3; fi++)
        for (uint32_t samples = 1; samples <= 4; samples *= 4)
            for (int one = 0; one < 2; one++) {
                const uint8_t format = F[fi];
                const int st = fi == 2;
                Image with, without, color;
                PdirectPipeline p[6], expand;
                if (!rig_open() || !image(&with, format, PDIRECT_2D, DW, DH, 2, 1, samples, 1) || !image(&without, format, PDIRECT_2D, DW, DH, 2, 1, samples, 0) ||
                    !image(&color, PDIRECT_FORMAT_RGBA8_UNORM, PDIRECT_2D, DW, DH, 1, 1, samples, 0)) return 0;
                // 0: the way a scene is drawn; 1: against it; 2: always, no write; 3: equal; 4: biased; 5: every pixel discarded by its alpha
                const PdirectCompare NEARER = one ? PDIRECT_CMP_LESS : PDIRECT_CMP_GREATER;
                for (int k = 0; k < 6; k++) {
                    PdirectPipelineDesc desc = {.vs = &rig.vs, .ps = &rig.ps[COLOR], .depth_test = 1, .depth_write = k != 2, .stencil_test = (uint8_t)st,
                        .depth_compare = (uint8_t)(k == 1 || k == 2 || k == 5 ? PDIRECT_CMP_ALWAYS : k == 3 ? PDIRECT_CMP_EQUAL : NEARER), .depth_bias = k == 4, .alpha_to_coverage = k == 5,
                        .front = {k == 1 ? PDIRECT_CMP_NOT_EQUAL : PDIRECT_CMP_ALWAYS, PDIRECT_ST_INVERT, PDIRECT_ST_INC_CLAMP, k == 2 ? PDIRECT_ST_INC_WRAP : PDIRECT_ST_REPLACE}};
                    desc.back = desc.front;
                    TRY(pdirect_pipeline_pack(&d, &desc, &p[k]));
                }
                TRY(pdirect_pipeline_pack(&d, &(PdirectPipelineDesc){.vs = &rig.vs, .ps = &rig.ps[COLOR], .color_targets = PDIRECT_NO_COLOR}, &expand));
                static const DepthDraw D[] = {
                    {10, 10, 200, 100, 0.5f, 0.5f, 0, 3}, {60, 40, 200, 120, 0.2f, 0.9f, 0, 9}, {0, 90, 150, 60, 0.8f, 0.1f, 1, 9}, {100, 100, 190, 90, 0.4f, 0.6f, 2, 200},
                    {17, 23, 91, 77, 0.5f, 0.5f, 3, 77}, {130, 20, 160, 160, 0.3f, 0.7f, 4, 5}, {240, 0, 60, 60, 1, 1, 5, 6}, {240, 0, 60, 30, 0, 0, 5, 6}};
                memset(with.m.cpu, 0x33, with.m.size), memset(without.m.cpu, 0x44, without.m.size);
                pdirect_mem_flush(&with.m), pdirect_mem_flush(&without.m);
                uint32_t hidden = 0, bad_read = 0, bad_plane = 0, bad_value = 0;
                for (int expanded = 0; expanded < 2; expanded++) {
                    PdirectFrame f;
                    if (!begin(&f, 32768, 16)) return 0;
                    PdirectCmd *c = &f.chunk[0];
                    pdirect_fill(c, rig.out_mem.gpu, rig.out.bytes, 0xdeadbeef);
                    if (!expanded) {
                        uint32_t v[4] = {fbits((float)one)}, raw = 0;
                        texel_encode(st ? PDIRECT_FORMAT_D32_FLOAT : format, v, &raw);
                        if (fi == 0) raw |= raw << 16;
                        pdirect_init_htile(c, &with.s, with.m.gpu, 0, 2);
                        pdirect_clear_htile(c, &with.s, with.m.gpu, 0, 2, !one);       // the wrong value first: a clear of a cleared image
                        pdirect_clear_htile(c, &with.s, with.m.gpu, 1, 1, one);
                        pdirect_fill(c, without.m.gpu, without.s.plane[0].slice_bytes * 2, raw);
                        if (st) pdirect_fill(c, without.m.gpu + without.s.plane[1].offset, without.s.plane[1].slice_bytes * 2, 0);
                        pdirect_barrier(c, PDIRECT_ACCESS_COPY_WRITE, PDIRECT_ACCESS_DEPTH);
                        for (int k = 0; k < 2; k++) {
                            const Image *i = k ? &without : &with;
                            pdirect_set_targets(c, &(PdirectTargets){.color[0] = {.surface = &color.s, .gpu = color.m.gpu}, .depth = {.surface = &i->s, .gpu = i->m.gpu, .layer = 1}, .clear_depth = (float)one});
                            pdirect_set_depth_bias(c, 100, 1.5f, 0);
                            for (uint32_t n = 0; n < sizeof D / sizeof *D; n++) {
                                pdirect_bind_pipeline(c, &p[D[n].pipeline]);
                                pdirect_set_stencil(c, D[n].ref, 0x0f, 0x7f);
                                push_full(c, NONE, D[n].z0, D[n].z1);
                                if (D[n].pipeline != 5) push_full(c, (const float[4]){1, 1, 1, 1}, D[n].z0, D[n].z1);
                                pdirect_set_scissor(c, D[n].x, D[n].y, D[n].w, D[n].h);
                                pdirect_draw(c, 3);
                            }
                        }
                    } else {
                        pdirect_set_targets(c, &(PdirectTargets){.depth = {.surface = &with.s, .gpu = with.m.gpu, .layer = 1}, .clear_depth = (float)one, .expand = 1});
                        pdirect_bind_pipeline(c, &expand), push_full(c, NONE, 0, 0), pdirect_draw(c, 3);
                    }
                    pdirect_barrier(c, PDIRECT_ACCESS_DEPTH, PDIRECT_ACCESS_SHADER_READ);
                    to_out(c);
                    uint32_t cells = 0;
                    for (int k = 0; k < 2; k++)                                // [with, without][plane][sample], 3 x 3 cells each
                        for (int s = 0; s <= st; s++)
                            for (uint32_t n = 0; n < samples; n++, cells++)
                                fetch(c, k ? &without : &with, s, 0, 1, samples > 1 ? (int)n : -1, 0, n % 2 * 40 + 90, n / 2 * 40 + 20, cells % ACROSS * CELL_W, cells / ACROSS * CELL_H, CELL_W, CELL_H);
                    if (!finish(&f)) return 0;
                    for (uint32_t k = 0; k < cells / 2; k++)                   // what a shader reads must not depend on HTILE
                        for (uint32_t n = 0; n < CELL_W * CELL_H; n++) {
                            int differs = memcmp(out_at(k, n % CELL_W, n / CELL_W), out_at(k + cells / 2, n % CELL_W, n / CELL_W), 16) != 0;
                            if (differs && !bad_read) say("  a shader read %08x with HTILE and %08x without, plane and sample %u at %u,%u%s", out_at(k, n % CELL_W, n / CELL_W)[0],
                                                          out_at(k + cells / 2, n % CELL_W, n / CELL_W)[0], k, n % CELL_W, n / CELL_W, expanded ? ", expanded" : "");
                            bad_read += (uint32_t)differs;
                        }
                    for (int s = 0; s <= st; s++)
                        for (uint32_t n = 0; n < DW * DH * samples; n++) {
                            const uint32_t x = n / samples % DW, y = n / samples / DW, bytes = 1u << with.s.plane[s].bytes_log2;
                            uint32_t a = 0, b = 0;
                            memcpy(&a, with.m.cpu + pdirect_surface_offset(&with.s, s, 0, x, y, 1, n % samples), bytes);
                            memcpy(&b, without.m.cpu + pdirect_surface_offset(&without.s, s, 0, x, y, 1, n % samples), bytes);
                            if (!expanded) { hidden += a != b; continue; }
                            if (a != b && !bad_plane++) say("  plane %d at %u,%u sample %u: %08x expanded, %08x without HTILE", s, x, y, n % samples, a, b);
                            if (s || (x >= 10 && y >= 10)) continue;           // no draw touched the edge: it must be the clear value
                            uint32_t v[4], want = fbits((float)one);
                            texel_decode(st ? PDIRECT_FORMAT_D32_FLOAT : format, &b, v);
                            if (y < 10 && x >= 240) want = v[0] == want ? want : ~v[0];   // only discarded pixels there
                            if ((y < 10 || y >= 150) && v[0] != want && !bad_value++) say("  %u,%u holds %08x and not the clear value", x, y, v[0]);
                        }
                }
                say("  %s %ux cleared to %d: %u values hidden from the CPU until expanded; shader reads that differ %u, planes %u, clear value %u", FORMAT_NAME[format], samples, one,
                    hidden, bad_read, bad_plane, bad_value);
                ok &= !bad_read && !bad_plane && !bad_value;
            }
    return ok;
}

// ---- barriers: each pair with its barrier, and without ----

typedef struct { PdirectPipeline flat, zflat, zread; Image a, z, buf; uint32_t w, h, times, cells; } Bar; // times, cells: how much work keeps the GPU busy

static void flat(PdirectCmd *c, const Bar *b, const Image *i, float v, uint32_t times) { // the last colour is v
    pdirect_set_targets(c, &(PdirectTargets){.color[0] = {.surface = &i->s, .gpu = i->m.gpu}});
    pdirect_bind_pipeline(c, &b->flat);
    for (uint32_t k = times; k--;) push_full(c, (const float[4]){k ? 0.5f : v, v, v, v}, 0, 0), pdirect_draw(c, 3);
}
static void show(PdirectCmd *c, const Image *i, uint32_t cells) {                       // reads the far corner: drawn last
    to_out(c);
    for (uint32_t k = 0; k < cells; k++) fetch(c, i, 0, 0, 0, -1, 0, i->s.desc.width - CELL_W, i->s.desc.height - CELL_H, k % ACROSS * CELL_W, k / ACROSS * CELL_H, CELL_W, CELL_H);
}
static void show_all(PdirectCmd *c, const Image *i, uint32_t times) {                   // the whole image, in draws that are long in flight
    to_out(c);
    const uint32_t w = i->s.desc.width, h = i->s.desc.height / 2;   // each half shows the other: a pixel at the same place would keep its order
    while (times--) fetch(c, i, 0, 0, 0, -1, 0, 0, h, 0, 0, w, h), fetch(c, i, 0, 0, 0, -1, 0, 0, 0, 0, h, w, h);
}
static void hide(PdirectCmd *c, uint32_t skip, uint32_t from, uint32_t to) { if (!skip) pdirect_barrier(c, from, to); }

// Records one try of a pair. Afterwards the first channel of cell 0 must be `want` everywhere; for 3 and 6 the buffer, for 4 and 5 the whole image.
static uint32_t pair(PdirectCmd *c, const Bar *b, int which, uint32_t skip, float v) {
    const uint32_t bits = fbits(v), old = fbits(0.25f);
    const uint64_t bytes = b->a.s.bytes;
    switch (which) {
    case 0: flat(c, b, &b->a, v, b->times), hide(c, skip, PDIRECT_ACCESS_COLOR, PDIRECT_ACCESS_SHADER_READ), show(c, &b->a, 1); return bits;
    case 1:
        pdirect_set_targets(c, &(PdirectTargets){.depth = {.surface = &b->z.s, .gpu = b->z.m.gpu}, .clear_depth = 1});
        pdirect_bind_pipeline(c, &b->zflat);
        for (uint32_t k = b->times; k--;) push_full(c, (const float[4]){0}, k ? 0.5f : v, k ? 0.6f : v), pdirect_draw(c, 3);
        hide(c, skip, PDIRECT_ACCESS_DEPTH, PDIRECT_ACCESS_SHADER_READ), show(c, &b->z, 1);
        return bits;
    case 2:                                                          // into every cache first, then changed behind their back
        pdirect_fill(c, b->a.m.gpu, bytes, old), pdirect_barrier(c, PDIRECT_ACCESS_COPY_WRITE, PDIRECT_ACCESS_SHADER_READ), show(c, &b->a, b->cells / 4);
        pdirect_barrier(c, PDIRECT_ACCESS_SHADER_READ, PDIRECT_ACCESS_COPY_WRITE);
        pdirect_fill(c, b->a.m.gpu, bytes, bits), hide(c, skip, PDIRECT_ACCESS_COPY_WRITE, PDIRECT_ACCESS_SHADER_READ), show(c, &b->a, 1);
        return bits;
    case 3: flat(c, b, &b->a, v, b->times), hide(c, skip, PDIRECT_ACCESS_COLOR, PDIRECT_ACCESS_COPY_READ), pdirect_copy(c, b->buf.m.gpu, b->a.m.gpu, (uint32_t)bytes); return bits;
    case 4:                                                          // the readers must still see v
        pdirect_fill(c, b->a.m.gpu, bytes, bits), pdirect_barrier(c, PDIRECT_ACCESS_COPY_WRITE, PDIRECT_ACCESS_SHADER_READ);
        show_all(c, &b->a, b->times);
        hide(c, skip, PDIRECT_ACCESS_SHADER_READ, PDIRECT_ACCESS_COPY_WRITE), pdirect_fill(c, b->a.m.gpu, bytes, old);
        return bits;
    case 5:
        pdirect_fill(c, b->a.m.gpu, bytes, bits), pdirect_barrier(c, PDIRECT_ACCESS_COPY_WRITE, PDIRECT_ACCESS_SHADER_READ);
        show_all(c, &b->a, b->times);
        hide(c, skip, PDIRECT_ACCESS_SHADER_READ, PDIRECT_ACCESS_COLOR), flat(c, b, &b->a, 0.25f, 1);
        return bits;
    case 6:                                                          // the fill must win over the draw before it
        flat(c, b, &b->a, 0.25f, b->times), hide(c, skip, PDIRECT_ACCESS_COLOR, PDIRECT_ACCESS_COPY_WRITE), pdirect_fill(c, b->a.m.gpu, bytes, bits);
        pdirect_barrier(c, PDIRECT_ACCESS_COLOR | PDIRECT_ACCESS_COPY_WRITE, PDIRECT_ACCESS_COPY_READ), pdirect_copy(c, b->buf.m.gpu, b->a.m.gpu, (uint32_t)bytes);
        return bits;
    case 7:                                                          // a clear of HTILE must win over the depth unit's own copy of it
        pdirect_set_targets(c, &(PdirectTargets){.depth = {.surface = &b->z.s, .gpu = b->z.m.gpu}, .clear_depth = 1});
        pdirect_bind_pipeline(c, &b->zflat);
        for (uint32_t k = 0; k < b->times; k++) push_full(c, (const float[4]){0}, 0.5f, 0.5f), pdirect_draw(c, 3);
        hide(c, skip, PDIRECT_ACCESS_DEPTH, PDIRECT_ACCESS_COPY_WRITE), pdirect_clear_htile(c, &b->z.s, b->z.m.gpu, 0, 1, 1);
        pdirect_barrier(c, PDIRECT_ACCESS_DEPTH | PDIRECT_ACCESS_COPY_WRITE, PDIRECT_ACCESS_SHADER_READ), show(c, &b->z, 1);
        return fbits(1);
    case 8:                                                          // the depth unit must see the clear: only what is nearer than 1 draws
        pdirect_set_targets(c, &(PdirectTargets){.depth = {.surface = &b->z.s, .gpu = b->z.m.gpu}, .clear_depth = 1});
        pdirect_bind_pipeline(c, &b->zflat), push_full(c, (const float[4]){0}, 0, 0), pdirect_draw(c, 3);
        pdirect_barrier(c, PDIRECT_ACCESS_DEPTH, PDIRECT_ACCESS_COPY_WRITE), pdirect_clear_htile(c, &b->z.s, b->z.m.gpu, 0, 1, 1), hide(c, skip, PDIRECT_ACCESS_COPY_WRITE, PDIRECT_ACCESS_DEPTH);
        pdirect_bind_pipeline(c, &b->zread), push_full(c, (const float[4]){0}, v, v), pdirect_draw(c, 3);
        pdirect_barrier(c, PDIRECT_ACCESS_DEPTH, PDIRECT_ACCESS_SHADER_READ), show(c, &b->z, 1);
        return bits;
    default:                                                         // colour over a fill
        pdirect_fill(c, b->a.m.gpu, bytes, old), hide(c, skip, PDIRECT_ACCESS_COPY_WRITE, PDIRECT_ACCESS_COLOR), flat(c, b, &b->a, v, 1);
        pdirect_barrier(c, PDIRECT_ACCESS_COLOR, PDIRECT_ACCESS_SHADER_READ), show(c, &b->a, 1);
        return bits;
    }
}

int step_barriers(uint32_t arg) {
    static const char *const NAME[] = {"colour to shader", "depth to shader", "copy to shader", "colour to copy source", "shader to copy target", "shader to colour",
                                       "colour to copy target", "depth to HTILE clear", "HTILE clear to depth", "copy to colour"};
    const int small = setup.width < 1000;
    const uint32_t rounds = arg ? arg : small ? 1 : 40;
    Bar b = {.w = small ? 256 : 1024, .h = small ? 128 : 512, .times = small ? 2 : 12, .cells = small ? 8 : ACROSS * DOWN};
    int ok = 1;
    if (!rig_open() || !image(&b.a, PDIRECT_FORMAT_R32_FLOAT, PDIRECT_2D, b.w, b.h, 1, 1, 1, 0) || !image(&b.z, PDIRECT_FORMAT_D32_FLOAT, PDIRECT_2D, b.w, b.h, 1, 1, 1, 1) ||
        !image(&b.buf, PDIRECT_FORMAT_R32_FLOAT, PDIRECT_2D, b.w, b.h, 1, 1, 1, 0)) return 0;
    TRY(pdirect_pipeline_pack(&d, &(PdirectPipelineDesc){.vs = &rig.vs, .ps = &rig.ps[COLOR]}, &b.flat));
    PdirectPipelineDesc z = {.vs = &rig.vs, .ps = &rig.ps[COLOR], .color_targets = PDIRECT_NO_COLOR, .depth_test = 1, .depth_write = 1, .depth_compare = PDIRECT_CMP_ALWAYS};
    TRY(pdirect_pipeline_pack(&d, &z, &b.zflat));
    z.depth_compare = PDIRECT_CMP_LESS;
    TRY(pdirect_pipeline_pack(&d, &z, &b.zread));
    for (int which = 0; which < 10; which++) {
        uint32_t wrong[2] = {0}, dwords = 0;
        uint64_t ticks[2] = {0};
        for (uint32_t r = 0; r < rounds * 2; r++) {
            const uint32_t skip = r & 1;
            const float v = (float)(1 + r % 7) / 16 + 0.5f;           // never the other values in use, exact in every format
            PdirectFrame f;
            if (!begin(&f, 200000, 8)) return 0;
            PdirectCmd *c = &f.chunk[0];
            pdirect_fill(c, rig.out_mem.gpu, rig.out.bytes, 0), pdirect_fill(c, b.buf.m.gpu, b.buf.s.bytes, 0);
            pdirect_init_htile(c, &b.z.s, b.z.m.gpu, 0, 1);
            pdirect_timestamp(c, scratch.gpu);
            uint32_t *at = c->cur;
            uint32_t want = pair(c, &b, which, skip, v);
            dwords = skip ? dwords - (uint32_t)(c->cur - at) : (uint32_t)(c->cur - at);
            pdirect_timestamp(c, scratch.gpu + 8);
            if (!finish(&f)) return 0;
            const uint64_t *t = (const uint64_t *)(const void *)scratch.cpu;
            ticks[skip] += t[1] - t[0];
            uint32_t bad = 0;
            if (which == 3 || which == 6) {
                const uint32_t *p = (const uint32_t *)(const void *)b.buf.m.cpu;
                for (uint32_t n = 0; n < b.w * b.h; n++) bad += p[n] != want;
            } else {
                const uint32_t w = which == 4 || which == 5 ? b.w : CELL_W, h = which == 4 || which == 5 ? b.h : CELL_H;
                for (uint32_t n = 0; n < w * h; n++) bad += out_at(0, n % w, n / w)[0] != want;
            }
            wrong[skip] += bad != 0;
        }
        say("  %-22s with: %u of %u wrong, %.1f us; without: %u of %u wrong, %.1f us; %u dwords", NAME[which], wrong[0], rounds, (double)ticks[0] / rounds / 100, wrong[1], rounds,
            (double)ticks[1] / rounds / 100, dwords);
        ok &= !wrong[0];
    }
    return ok;
}

// ---- a descriptor slot rewritten every frame under load ----

int step_slots(uint32_t careless) {                      // 1: rewrite the slot while the GPU may read it, to see that the test can fail
    enum { TEXTURES = 16, FRAMES = 600, DRAWS = 200 };
    Image t[TEXTURES];
    if (!rig_open()) return 0;
    for (uint32_t i = 0; i < TEXTURES; i++) {
        if (!image(&t[i], PDIRECT_FORMAT_R32_UINT, PDIRECT_2D, CELL_W, CELL_H, 1, 1, 1, 0)) return 0;
        for (uint32_t n = 0; n < t[i].m.size / 4; n++) ((uint32_t *)(void *)t[i].m.cpu)[n] = 1000 + i;
        pdirect_mem_flush(&t[i].m);
    }
    uint32_t wrong = 0, looked = 0, frames = setup.width < 1000 ? 30 : FRAMES, used[PDIRECT_MAX_FRAMES] = {0};
    PdirectFence done[PDIRECT_MAX_FRAMES] = {{0}};
    for (uint32_t n = 0; n < frames + d.cfg.frames; n++) {
        const uint32_t ring = n % d.cfg.frames, i = noise(n, 1, 2, 3) % TEXTURES, cell = ring;
        PdirectFrame f;
        if (!begin(&f, 65536, 1)) return 0;                                 // waits for the frame that used this place in the ring before
        if (done[ring].value) {
            TRY(pdirect_fence_wait(&d, done[ring], 3000));
            for (uint32_t k = 0; k < CELL_W * CELL_H; k++) wrong += out_at(cell, k % CELL_W, k / CELL_W)[0] != 1000 + used[ring];
            looked++;
        }
        if (n >= frames) continue;
        const uint32_t at = 4096 + (careless ? 0 : ring * 32), zero[4] = {0, 0, 0u - cell * CELL_W, 0}, low = lo32(scratch.gpu + at);
        uint32_t desc[8];
        if (!pdirect_texture_desc(desc, &t[i].s, t[i].m.gpu, &(PdirectTextureView){.type = PDIRECT_VIEW_2D_ARRAY})) return 0;
        memcpy(scratch.cpu + at, desc, 32);
        plat_flush_cpu(scratch.cpu + at, 32);
        PdirectCmd *c = &f.chunk[0];
        to_out(c);
        pdirect_bind_pipeline(c, &rig.copy[FETCH][0]);
        push_full(c, (const float[4]){0}, 0, 0);
        pdirect_set_user(c, 1, PDIRECT_US_TABLE_RES, &low, 1), pdirect_set_user(c, 1, PDIRECT_US_PUSH_INLINE, zero, 4);
        pdirect_set_scissor(c, cell * CELL_W, 0, CELL_W, CELL_H);
        for (uint32_t k = 0; k < (setup.width < 1000 ? 2 : DRAWS); k++) pdirect_draw(c, 3);
        TRY(pdirect_submit(&f, 0, 0, &done[ring]));
        used[ring] = i;
    }
    say("  %u frames, %u in flight, the slot's texture changed each time: %u wrong pixels", looked, d.cfg.frames, wrong);
    return careless ? 1 : !wrong && looked == frames;
}

// ---- many different draws ----

int step_varied(uint32_t seconds) {
    enum { PIPES = 24, TEX = 12, W = 1920, H = 1080 };
    static const uint8_t TF[TEX] = {PDIRECT_FORMAT_BC1_UNORM, PDIRECT_FORMAT_BC3_UNORM, PDIRECT_FORMAT_BC7_UNORM, PDIRECT_FORMAT_RGBA8_UNORM, PDIRECT_FORMAT_RGBA8_SRGB, PDIRECT_FORMAT_R11G11B10_FLOAT,
        PDIRECT_FORMAT_RGBA16_FLOAT, PDIRECT_FORMAT_BC5_UNORM, PDIRECT_FORMAT_R8_UNORM, PDIRECT_FORMAT_BC4_UNORM, PDIRECT_FORMAT_RGB10A2_UNORM, PDIRECT_FORMAT_B5G6R5_UNORM};
    static Element pool[POOL];
    const uint32_t small = setup.width < 1000, draws = small ? 200 : 7500, passes = small ? 4 : 30;
    Image tex[TEX], color[3], depth[2];
    PdirectPipeline p[PIPES];
    if (!rig_open()) return 0;
    for (uint32_t i = 0; i < TEX; i++) {
        if (!image(&tex[i], TF[i], PDIRECT_2D, 256, 256, 1, 9, 1, 0)) return 0;
        pool_of(TF[i], pool);
        for (uint32_t k = 0; k < POOL && !bc_blocks(TF[i]); k++)               // colours between 0 and 1: blending must stay finite
            for (;;) {
                uint32_t v[4];
                for (uint32_t c = 0; c < 4; c++) v[c] = fbits((float)(noise(k, c, i, 9) % 256) / 255);
                texel_encode(TF[i], v, pool[k].raw);
                break;
            }
        fill_image(&tex[i], 0, pool), pdirect_mem_flush(&tex[i].m);
    }
    static const uint8_t CF[3] = {PDIRECT_FORMAT_RGBA8_UNORM, PDIRECT_FORMAT_RGBA16_FLOAT, PDIRECT_FORMAT_RGBA8_UNORM};
    for (uint32_t i = 0; i < 3; i++) if (!image(&color[i], CF[i], PDIRECT_2D, W, H, 1, 1, i == 2 ? 4 : 1, 0)) return 0;
    for (uint32_t i = 0; i < 2; i++) if (!image(&depth[i], i ? PDIRECT_FORMAT_D32_FLOAT : PDIRECT_FORMAT_D32_FLOAT_S8_UINT, PDIRECT_2D, W, H, 1, 1, i ? 4 : 1, 1)) return 0;
    for (uint32_t i = 0; i < PIPES; i++) {
        PdirectPipelineDesc desc = {.vs = &rig.vs, .ps = &rig.ps[SAMPLE], .depth_test = i % 4 != 0, .depth_write = i % 3 != 0, .depth_compare = i & 1 ? PDIRECT_CMP_LEQUAL : PDIRECT_CMP_LESS,
                                    .depth_bias = i % 5 == 1, .cull_back = i % 7 == 3, .blend[0] = {i % 3 == 1, PDIRECT_BF_SRC_ALPHA, PDIRECT_BF_INV_SRC_ALPHA, (uint8_t)(i % 6 == 4 ? PDIRECT_BO_MAX : 0),
                                    PDIRECT_BF_ONE, PDIRECT_BF_INV_SRC_ALPHA, 0, (uint8_t)(i % 8 == 6 ? 8 : 0)}};
        TRY(pdirect_pipeline_pack(&d, &desc, &p[i]));
    }
    uint64_t first = 0, begin_ns = plat_now_ns(), frames = 0, gpu = 0, dwords = 0, rolls = 0, record = 0;
    uint32_t differ = 0;
    do {
        PdirectFrame f;
        const PdirectChunkPlan two[2] = {{.dwords = small ? 30000 : 380000, .table_bytes = 8192, .labels = 100}, {.dwords = small ? 30000 : 380000, .table_bytes = 8192, .labels = 100, .starts_part = 1}};
        TRY(pdirect_frame_begin(&d, two, 2, &f));                               // one submission cannot hold it all
        PdirectCmd *c = &f.chunk[0];
        uint32_t table[TEX * 2], pass = passes, mode = 0;
        uint64_t t0 = plat_now_ns();
        pdirect_timestamp(c, scratch.gpu);
        for (uint32_t i = 0; i < TEX * 2; i++) {
            uint32_t *t = pdirect_table(c, 48, 32, &table[i]);
            if (!t || !pdirect_texture_desc(t, &tex[i % TEX].s, tex[i % TEX].m.gpu, &(PdirectTextureView){.type = PDIRECT_VIEW_2D})) return 0;
            pdirect_sampler_desc(t + 8, &(PdirectSamplerDesc){.wrap = {PDIRECT_WRAP, (uint8_t)(i % 3), PDIRECT_CLAMP}, .mag_linear = i >= TEX, .min_linear = i >= TEX, .mip_filter = PDIRECT_MIP_LINEAR,
                                                              .aniso_log2 = i >= TEX ? 3 : 0, .max_lod = 15});
        }
        for (uint32_t i = 0; i < 3; i++) pdirect_fill(c, color[i].m.gpu, color[i].s.bytes, 0);
        for (uint32_t i = 0; i < 2; i++) pdirect_init_htile(c, &depth[i].s, depth[i].m.gpu, 0, 1), pdirect_clear_htile(c, &depth[i].s, depth[i].m.gpu, 0, 1, 1);
        uint32_t last_table = ~0u, changes = 0;
        for (uint32_t n = 0; n < draws; n++) {
            if (n == draws / 2) c = &f.chunk[1], pass = passes;
            if (n * passes / draws != pass) {                                   // another pass, another target; what was drawn may be read next
                pass = n * passes / draws, mode = pass % 3;
                pdirect_barrier(c, PDIRECT_ACCESS_COLOR | PDIRECT_ACCESS_DEPTH, PDIRECT_ACCESS_SHADER_READ);
                pdirect_set_targets(c, &(PdirectTargets){.color[0] = {.surface = &color[mode].s, .gpu = color[mode].m.gpu}, .depth = {.surface = &depth[mode == 2].s, .gpu = depth[mode == 2].m.gpu}, .clear_depth = 1});
                pdirect_set_stencil(c, 1, 255, 255), pdirect_set_depth_bias(c, 2, 1, 0), changes++;
                c->pipeline = NULL;
            }
            const uint32_t r = noise(n, 5, 6, 7), pipe = r % 5 ? n / 8 % PIPES : r / 5 % PIPES, tx = r >> 8 & 15, w = 8 + (r >> 12 & 63), h = 8 + (r >> 18 & 63);
            if (c->pipeline != &p[pipe]) pdirect_bind_pipeline(c, &p[pipe]), changes++, last_table = ~0u;
            const float uv[4] = {(float)(r >> 24) / 256, (float)(r >> 20 & 255) / 256, 0, 0};
            push_full(c, uv, (float)(r % 1000) / 1000, (float)(r % 997) / 997);
            if (table[(tx + n / 16) % (TEX * 2)] != last_table) last_table = table[(tx + n / 16) % (TEX * 2)], pdirect_set_user(c, 1, PDIRECT_US_TABLE_RES, &last_table, 1);
            const float k[4] = {1, 0.5f, (float)(r & 255) / 255, 0.75f};
            pdirect_set_user(c, 1, PDIRECT_US_PUSH_INLINE, (const uint32_t *)(const void *)k, 4);
            if (n % 4 == 0) pdirect_set_scissor(c, r % (W - 80), (r >> 7) % (H - 80), w, h), changes++;
            pdirect_draw(c, 3);
        }
        pdirect_timestamp(c, scratch.gpu + 8);
        record += plat_now_ns() - t0, dwords = (uint64_t)(c->cur - c->begin + f.chunk[0].cur - f.chunk[0].begin), rolls = changes;
        PdirectFence done;
        TRY(pdirect_submit(&f, 0, 0, &done));
        TRY(pdirect_submit(&f, 1, 0, &done));
        TRY(pdirect_fence_wait(&d, done, 20000));
        const uint64_t *t = (const uint64_t *)(const void *)scratch.cpu;
        gpu += t[1] - t[0];
        uint64_t hash = 1469598103934665603ull;                                 // the same words must draw the same picture every time
        for (uint32_t i = 0; i < 3; i++)
            for (uint64_t n = 0; n < color[i].s.bytes / 8; n += 7) hash = (hash ^ ((const uint64_t *)(const void *)color[i].m.cpu)[n]) * 1099511628211ull;
        if (!frames++) first = hash;
        differ += hash != first;
    } while (plat_now_ns() - begin_ns < seconds * 1000000000ull);
    say("  %llu frames of %u draws: %llu dwords, %.1f a draw; at most %llu context rolls; record %.0f us, GPU %.0f us; %u frames differ from the first", (unsigned long long)frames, draws,
        (unsigned long long)dwords, (double)dwords / draws, (unsigned long long)rolls, (double)record / (double)frames / 1000, (double)gpu / (double)frames / 100, differ);
    return !differ;
}

// ---- sparse ranges: an image whose pages come and go ----

enum { SP_PAGES = 16, SP_SOURCES = 2, SP_BLOCK = 128, SP_RING = 3 };   // 512 x 512 texels of 4 bytes: 4 x 4 pages of 128 x 128 texels
typedef struct { uint8_t shown, source, page, leaving; float is; uint32_t fence; } SparsePage;   // fence: of what is leaving
static float sparse_word(uint32_t source, uint32_t page) { return (float)(1000 + source * 100 + page); }

// Draws page p of the image at its place in the ring's part of rig.out; repeats keep the GPU reading for longer.
static void sparse_show(PdirectCmd *c, const Image *v, uint32_t p, uint32_t ring, uint32_t times) {
    const uint32_t x = p % 4 * SP_BLOCK, y = p / 4 * SP_BLOCK, to = p + ring * SP_PAGES;
    while (times--) fetch(c, v, 0, 0, 0, -1, 0, x, y, to % 8 * SP_BLOCK, to / 8 * SP_BLOCK, SP_BLOCK, SP_BLOCK);
}
static uint32_t sparse_wrong(uint32_t p, uint32_t ring, float want) {
    const uint32_t to = p + ring * SP_PAGES;
    uint32_t wrong = 0, first = 0;
    for (uint32_t y = 1; y < SP_BLOCK; y += 9)
        for (uint32_t x = 1; x < SP_BLOCK; x += 9) {
            const uint32_t got = *(const uint32_t *)(const void *)(rig.out_mem.cpu + pdirect_surface_offset(&rig.out, 0, 0, to % 8 * SP_BLOCK + x, to / 8 * SP_BLOCK + y, 0, 0));
            if (got != fbits(want) && !wrong++) first = got;
        }
    if (wrong) say("    page %u shows %08x, not %08x", p, first, fbits(want));
    return wrong;
}

static int sparse_cost(uint64_t va, const PdirectMem *big) {    // microseconds to bind and to give back, by size of the piece
    static const uint32_t N[] = {1, 4, 16, 64, 256};
    for (int i = 0; i < 5 && N[i] * 65536ull <= big->size; i++) {
        const uint64_t bytes = N[i] * 65536ull, calls = big->size / bytes < 64 ? big->size / bytes : 64;
        const PdirectFence passed = {d.submitted};
        uint64_t t[4];
        t[0] = plat_now_ns();
        for (uint64_t k = 0; k < calls; k++) TRY(pdirect_sparse_bind(&d, va + k * bytes, bytes, big, k * bytes));
        t[1] = plat_now_ns();
        pdirect_sparse_commit(&d);
        const uint64_t commit = plat_now_ns() - t[1];
        t[1] += commit;
        for (uint64_t k = 0; k < calls; k++) TRY(pdirect_sparse_unbind(&d, va + k * bytes, bytes, passed));
        t[2] = plat_now_ns();
        pdirect_mem_poll(&d);                                  // neighbours leave in one call
        t[3] = plat_now_ns();
        for (uint64_t k = 0; k < calls; k++) TRY(pdirect_sparse_bind(&d, va + k * bytes, bytes, big, k * bytes));
        uint64_t apart = plat_now_ns(), n = 0;
        for (uint64_t k = 0; k < calls; k += 2, n++) TRY(pdirect_sparse_unbind(&d, va + k * bytes, bytes, passed));
        pdirect_mem_poll(&d);                                  // every other piece: one call each
        apart = plat_now_ns() - apart;
        uint64_t again = plat_now_ns();                        // into 2 MiB that kept other pages, as while streaming
        for (uint64_t k = 0; k < calls; k += 2) TRY(pdirect_sparse_bind(&d, va + k * bytes, bytes, big, k * bytes));
        again = plat_now_ns() - again;
        TRY(pdirect_sparse_unbind(&d, va, calls * bytes, passed));
        pdirect_mem_poll(&d);
        say("  pieces of %3u pages: bind %6.1f us each, between others %6.1f us; commit %4.1f us; unbind %5.2f us, removing %6.1f us each apart, %6.1f us for all %u side by side", N[i],
            (double)(t[1] - commit - t[0]) / (double)calls / 1e3, (double)again / (double)n / 1e3, (double)commit / 1e3, (double)(t[2] - t[1]) / (double)calls / 1e3, (double)apart / (double)n / 1e3, (double)(t[3] - t[2]) / 1e3, (uint32_t)calls);
    }
    return 1;
}

int step_sparse(uint32_t frames) {
    const int small = setup.width < 1000;
    Image v = {0};
    PdirectMem src[SP_SOURCES], big;
    PdirectPipeline paint;
    PdirectSparseStats s0, s1;
    int c0, g0, c1, g1;
    if (!rig_open()) return 0;
    if (!frames) frames = small ? 40 : 1200;
    if (!pdirect_surface_layout(&(PdirectSurfaceDesc){.format = PDIRECT_FORMAT_R32_FLOAT, .mips = 1, .samples = 1, .width = 512, .height = 512, .depth = 1}, &v.s) || v.s.bytes != SP_PAGES * 65536) return 0;
    TRY(pdirect_pipeline_pack(&d, &(PdirectPipelineDesc){.vs = &rig.vs, .ps = &rig.ps[COLOR]}, &paint));
    for (uint32_t i = 0; i < SP_SOURCES; i++) {
        TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, v.s.bytes, 65536, &src[i]));
        for (uint32_t n = 0; n < v.s.bytes / 4; n++) ((float *)(void *)src[i].cpu)[n] = sparse_word(i, n / 16384);
        pdirect_mem_flush(&src[i]);
    }
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, small ? 1 << 20 : 64 << 20, 65536, &big));
    plat_page_units(&c0, &g0);
    uint64_t va, other;
    TRY(pdirect_sparse_create(&d, 4 << 20, &va));
    TRY(pdirect_sparse_create(&d, 64 << 20, &other));
    plat_page_units(&c1, &g1);
    say("  ranges at 0x%llx: %d CPU and %d GPU units without pages", (unsigned long long)va, c1 - c0, g1 - g0);
    v.m = (PdirectMem){.gpu = va, .size = v.s.bytes};

    // Nothing there; then every other page, painted over: only the pages that are there may change
    SparsePage page[SP_PAGES] = {{0}};
    uint32_t wrong = 0;
    for (int part = 0; part < 4; part++) {
        PdirectFrame f;
        if (part == 1) for (uint32_t p = 0; p < SP_PAGES; p += 2) { TRY(pdirect_sparse_bind(&d, va + p * 65536ull, 65536, &src[0], p * 65536ull)); page[p].is = sparse_word(0, p); }
        if (part == 3) {                             // the missing half gets memory nobody has painted
            for (uint32_t p = 1; p < SP_PAGES; p += 2) { TRY(pdirect_sparse_bind(&d, va + p * 65536ull, 65536, &src[0], p * 65536ull)); page[p].is = sparse_word(0, p); }
        }
        pdirect_sparse_commit(&d);
        if (!begin(&f, 65536, 2)) return 0;
        PdirectCmd *c = &f.chunk[0];
        if (part == 2) {
            pdirect_set_targets(c, &(PdirectTargets){.color[0] = {.surface = &v.s, .gpu = va}});
            pdirect_bind_pipeline(c, &paint);
            push_full(c, (const float[4]){0.5f, 0.5f, 0.5f, 0.5f}, 0, 0), pdirect_draw(c, 3), pdirect_full_barrier(c);
            for (uint32_t p = 0; p < SP_PAGES; p += 2) page[p].is = 0.5f;
        }
        to_out(c);
        for (uint32_t p = 0; p < SP_PAGES; p++) sparse_show(c, &v, p, 0, 1);
        if (!finish(&f)) return 0;
        for (uint32_t p = 0; p < SP_PAGES; p++) wrong += sparse_wrong(p, 0, page[p].is);
        static const char *const PART[] = {"no page there", "every other page there", "the whole image painted", "the other pages, too"};
        say("  %s: %s", PART[part], wrong ? "WRONG" : "ok");
        if (wrong) return 0;
    }
    TRY(pdirect_sparse_unbind(&d, va, v.s.bytes, (PdirectFence){d.submitted}));
    pdirect_mem_poll(&d);
    for (uint32_t n = 0; n < v.s.bytes / 4; n++) ((float *)(void *)src[0].cpu)[n] = sparse_word(0, n / 16384);
    pdirect_mem_flush(&src[0]);

    // Random pages under load. Pages on their way out are not looked at: when they go is up to the fence.
    SparsePage was[SP_RING][SP_PAGES];
    PdirectFence done[SP_RING] = {{0}};
    uint32_t looked = 0, busy = 0;
    int cm = c1, gm = g1;
    memset(page, 0, sizeof page), memset(was, 0, sizeof was);
    pdirect_sparse_stats(&d, &s0);
    for (uint32_t n = 0; n < frames + SP_RING; n++) {
        const uint32_t ring = n % SP_RING;
        PdirectFrame f;
        if (done[ring].value) {
            TRY(pdirect_fence_wait(&d, done[ring], 3000));
            for (uint32_t p = 0; p < SP_PAGES; p++) if (!was[ring][p].leaving) wrong += sparse_wrong(p, ring, was[ring][p].is), looked++;
            if (wrong) return say("    in frame %u", n - SP_RING), 0;
        }
        if (n >= frames) continue;
        for (uint32_t p = 0; p < SP_PAGES; p++) if (page[p].leaving && pdirect_fence_done(&d, (PdirectFence){page[p].fence})) page[p].leaving = 0; // gone with the next line
        pdirect_mem_poll(&d);
        for (uint32_t k = 0; k < 3; k++) {
            const uint32_t r = noise(n, k, 5, 6), run = 1 + r % 3, p = (r >> 4) % (SP_PAGES - run), from = (r >> 9) % SP_SOURCES, first = (r >> 12) % (SP_PAGES - run);
            const uint64_t at = va + p * 65536ull, bytes = run * 65536ull;
            if (r >> 20 & 1) {
                TRY(pdirect_sparse_unbind(&d, at, bytes, (PdirectFence){d.submitted}));
                for (uint32_t i = p; i < p + run; i++) if (page[i].shown) page[i] = (SparsePage){.leaving = 1, .fence = d.submitted};
                continue;
            }
            const PdirectResult e = pdirect_sparse_bind(&d, at, bytes, &src[from], first * 65536ull);
            if (e == PDIRECT_ERR_BUSY) { busy++; continue; }
            TRY(e);
            for (uint32_t i = p; i < p + run; i++)   // frames in flight that look at a missing page may or may not see this
                for (uint32_t k2 = 0; k2 < SP_RING; k2++) if (!was[k2][i].shown) was[k2][i].leaving = 1;
            for (uint32_t i = 0; i < run; i++) page[p + i] = (SparsePage){.shown = 1, .is = sparse_word(from, first + i)};
        }
        pdirect_sparse_commit(&d);
        if (plat_page_units(&c1, &g1)) cm = c1 > cm ? c1 : cm, gm = g1 > gm ? g1 : gm;
        if (!begin(&f, 65536, 2)) return 0;
        PdirectCmd *c = &f.chunk[0];
        pdirect_full_barrier(c);
        to_out(c);
        for (uint32_t p = 0; p < SP_PAGES; p++) if (!page[p].leaving) sparse_show(c, &v, p, ring, small ? 1 : 60);
        memcpy(was[ring], page, sizeof page);
        TRY(pdirect_submit(&f, 0, 0, &done[ring]));
    }
    pdirect_sparse_stats(&d, &s1);
    say("  %u frames: %u pages looked at, 0 wrong; %llu maps, %llu unmaps, %llu commits, %llu pages came back at once, %u binds had to wait; at most %d CPU and %d GPU units more", frames, looked,
        (unsigned long long)(s1.map_calls - s0.map_calls), (unsigned long long)(s1.unmap_calls - s0.unmap_calls), (unsigned long long)(s1.commits - s0.commits), (unsigned long long)(s1.returned_pages - s0.returned_pages), busy, cm - c0, gm - g0);
    if (!sparse_cost(other, &big)) return 0;

    const PdirectFence last = {d.submitted};
    TRY(pdirect_sparse_destroy(&d, va, last));
    TRY(pdirect_sparse_destroy(&d, other, last));
    pdirect_mem_poll(&d);
    plat_page_units(&c1, &g1);
    say("  without the ranges: %d CPU and %d GPU units more than before them", c1 - c0, g1 - g0);
    for (uint32_t i = 0; i < SP_SOURCES; i++) TRY(pdirect_mem_retire(&d, &src[i], last));
    TRY(pdirect_mem_retire(&d, &big, last));
    return c1 == c0 && g1 == g0 && looked;
}

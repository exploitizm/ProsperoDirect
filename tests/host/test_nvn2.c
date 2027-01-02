// Host tests for pdirect_nvn2 (M6 gates 1 and 2): runs nvn2_scene on the software GPU and tests
// op-log mechanics (memory maps, virtual pages, COPY_B2B, UPDATE_UB, CLEAR_BUF, SIGNAL_EVENT,
// REPORT_COUNTER + RENDER_COND, QUEUE switching, CALL/JUMP, ASTC decode, sparse page texels).
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../examples/nvn2_scene.h"
#include "pdirect/nvn2.h"
#include "pdirect/pdirect.h"
#include "../../src/nvn2/internal.h"
#include "../../src/nvn2/translate.h"
#include "../../probes/copies.h"
#include "../mesh/file.h"
#include "nvn2_quad.vs.h"
#include "nvn2_tex.ps.h"
#include "../../src/platform/host.h"
#include "../../src/pm4/regs.h"

#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

static int no_shader(void *ctx, const PdirectNvn2Prog *p, int st, const PdirectNvn2Variant *v, PdirectNvn2Shader *o) {
    (void)ctx; (void)p; (void)st; (void)v; (void)o;
    return 0;
}

static size_t put_op(uint8_t *buf, size_t at, uint32_t op, const void *pay, size_t psz) {
    const size_t sz = (sizeof(PdirectNvn2OpHdr) + psz + 7u) & ~7u;
    PdirectNvn2OpHdr h = {op, (uint32_t)sz};
    memcpy(buf + at, &h, sizeof h);
    if (psz) memcpy(buf + at + sizeof h, pay, psz);
    if (sz > sizeof h + psz) memset(buf + at + sizeof h + psz, 0, sz - sizeof h - psz);
    return at + sz;
}

static int test_scene(PdirectDevice *d, int watch) {
    Nvn2SceneResult res;
    int ok = nvn2_scene_run(d, 320, 180, 1, watch, NULL, &res);
    CHECK(ok, "nvn2_scene_run failed: %s (wrong=%u draws=%llu skipped=%llu/%llu)",
          res.error[0] ? res.error : d->error, res.pixels_wrong, (unsigned long long)res.stats.draws,
          (unsigned long long)res.stats.skipped_draws, (unsigned long long)res.stats.skipped_ops);
    CHECK(res.pixels_checked == 5 && res.pixels_wrong == 0, "expected 5/5 probes exact");
    CHECK(!(watch & 8) == !res.needed && res.needed < 8, "%u pages asked for", res.needed);   // geometry, the source of a copy; not all 32
    CHECK(watch != 1 || (res.passes >= 1 && res.pass_draws == 3 && res.steps == 3), "watched: %u passes with %u draws, %u steps", res.passes, res.pass_draws, res.steps);
    // The scene always draws with compressed depth, so every barrier must empty L2, asked to keep it or not.
    // Between decoding textures and writing them nothing touches depth.
    CHECK((res.stats.l2_drops == res.stats.barriers || (watch & 8 && res.stats.l2_drops)) && res.cull_asked == ((watch & 2) != 0) && !res.stats.cull_draws, "%llu of %llu barriers emptied L2, %u shaders asked to cull",
          (unsigned long long)res.stats.l2_drops, (unsigned long long)res.stats.barriers, res.cull_asked);
    if (watch != 1) { CHECK(!res.spans, "spans that nobody asked for"); return 0; }
    // Both clears, then the three draws as one pass, and nothing twice.
    static const PdirectNvn2Span WANT[] = {{.kind = PDIRECT_NVN2_SPAN_OTHER}, {.kind = PDIRECT_NVN2_SPAN_CLEAR, .w = 320, .h = 180, .id = 1}, {.kind = PDIRECT_NVN2_SPAN_CLEAR, .w = 320, .h = 180, .id = 3},
                                           {.kind = PDIRECT_NVN2_SPAN_PASS, .w = 320, .h = 180}};
    uint64_t ns = 0;
    CHECK(res.spans == 4, "%u spans", res.spans);
    for (uint32_t i = 0; i < 4; i++) {
        const PdirectNvn2Span *s = &res.span[i];
        CHECK(s->kind == WANT[i].kind && s->w == WANT[i].w && s->h == WANT[i].h && (s->kind == PDIRECT_NVN2_SPAN_PASS ? s->id > 0x100000000ull : s->id == WANT[i].id), "span %u: kind %u, %ux%u, id 0x%llx", i, s->kind, s->w, s->h, (unsigned long long)s->id);
        ns += s->ns;
    }
    CHECK(ns && ns <= res.stats.gpu_span_ns, "the spans take %llu ns of %llu", (unsigned long long)ns, (unsigned long long)res.stats.gpu_span_ns);
    return 0;
}

static int test_memory_and_ops(PdirectDevice *d, int keep_l2) {
    PdirectNvn2 *n = NULL;
    PdirectNvn2Host host = {.shader = no_shader};
    CHECK(!pdirect_nvn2_open(d, &(PdirectNvn2Config){.textures = 64, .samplers = 16, .parts = 4, .keep_l2 = (uint8_t)keep_l2}, &host, &n), "open");

    PdirectMem pool = {0};
    CHECK(!pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, 512 << 10, 65536, &pool), "alloc pool");
    memset(pool.cpu, 0, pool.size);
    const uint64_t BASE = 0x200000000ull;
    CHECK(!pdirect_nvn2_map(n, BASE, pool.size, pool.cpu, pool.gpu, 0), "map");

    // Virtual pool mapping over physical page at BASE + 0x10000
    const uint64_t VBASE = 0x8000000000ull;
    CHECK(!pdirect_nvn2_map_virtual(n, VBASE, BASE + 0x10000, 65536), "map_virtual");

    // Build a subroutine called via OP_CALL that does CLEAR_BUF + COPY_B2B + UPDATE_UB + SIGNAL_EVENT + REPORT_COUNTER
    uint8_t sub[4096], main_log[4096];
    size_t sl = 0, ml = 0;

    PdirectNvn2OpClearBuf cb = {.addr = BASE + 0x0000, .size = 256, .value = 0x12345678u};
    sl = put_op(sub, sl, PDIRECT_NVN2_OP_CLEAR_BUF, &cb, sizeof cb);

    PdirectNvn2OpCopyB2b cp = {.src = BASE + 0x0000, .dst = BASE + 0x0400, .size = 256};
    sl = put_op(sub, sl, PDIRECT_NVN2_OP_COPY_B2B, &cp, sizeof cp);

    struct { uint64_t dst, size; uint32_t words[4]; } ub = {
        .dst = BASE + 0x0800, .size = 16,
        .words = {0xAABBCCDDu, 0x11223344u, 0x55667788u, 0x9900AA11u}
    };
    sl = put_op(sub, sl, PDIRECT_NVN2_OP_UPDATE_UB, &ub, sizeof ub);

    PdirectNvn2OpEvent ev = {.val = BASE + 0x0C00, .mode = 0, .value = 42u};
    sl = put_op(sub, sl, PDIRECT_NVN2_OP_SIGNAL_EVENT, &ev, sizeof ev);

    PdirectNvn2OpReportCounter rc = {.type = 0, .addr = BASE + 0x0D00};
    sl = put_op(sub, sl, PDIRECT_NVN2_OP_REPORT_COUNTER, &rc, sizeof rc);
    sl = put_op(sub, sl, PDIRECT_NVN2_OP_END, NULL, 0);

    ml = put_op(main_log, ml, PDIRECT_NVN2_OP_BEGIN, NULL, 0);
    uint64_t sub_ptr = (uint64_t)(uintptr_t)sub;
    ml = put_op(main_log, ml, PDIRECT_NVN2_OP_CALL, &sub_ptr, sizeof sub_ptr);
    PdirectNvn2OpQueue q1 = {.id = 1, .cont = 0};
    ml = put_op(main_log, ml, PDIRECT_NVN2_OP_QUEUE, &q1, sizeof q1);
    PdirectNvn2OpQueue q0 = {.id = 0, .cont = 0};
    ml = put_op(main_log, ml, PDIRECT_NVN2_OP_QUEUE, &q0, sizeof q0);
    ml = put_op(main_log, ml, PDIRECT_NVN2_OP_END, NULL, 0);

    const void *logs[1] = {main_log};
    CHECK(!pdirect_nvn2_submit(n, logs, 1, NULL), "submit");
    CHECK(!pdirect_nvn2_finish(n), "finish");

    // Verify all GPU-executed memory side effects
    uint32_t w = 0;
    memcpy(&w, pool.cpu + 0x0000, 4); CHECK(w == 0x12345678u, "CLEAR_BUF got 0x%x", w);
    memcpy(&w, pool.cpu + 0x0400, 4); CHECK(w == 0x12345678u, "COPY_B2B got 0x%x", w);
    memcpy(&w, pool.cpu + 0x0800, 4); CHECK(w == 0xAABBCCDDu, "UPDATE_UB got 0x%x", w);
    memcpy(&w, pool.cpu + 0x0C00, 4); CHECK(w == 42u, "SIGNAL_EVENT got %u", w);

    // Sparse page_texels upload + unmap
    uint8_t page_rows[65536];
    memset(page_rows, 0x77, sizeof page_rows);
    CHECK(!pdirect_nvn2_page_texels(n, BASE + 0x10000, 0, PDIRECT_FORMAT_RGBA8_UNORM, page_rows), "page_texels");
    CHECK(!pdirect_nvn2_map_virtual(n, VBASE, 0, 65536), "unmap_virtual");
    pdirect_nvn2_guest_written(n, BASE, 4096);
    pdirect_nvn2_unmap(n, BASE);

    PdirectNvn2Stats st;
    pdirect_nvn2_stats(n, &st);
    CHECK(st.skipped_ops == 0 && st.skipped_draws == 0 && st.skipped_dispatches == 0,
          "unexpected skips: ops=%llu draws=%llu disp=%llu",
          (unsigned long long)st.skipped_ops, (unsigned long long)st.skipped_draws, (unsigned long long)st.skipped_dispatches);
    printf("keep_l2 %d: %llu barriers, %llu emptied L2\n", keep_l2, (unsigned long long)st.barriers, (unsigned long long)st.l2_drops);
    CHECK(st.barriers > 2 && (keep_l2 ? st.l2_drops >= 1 && st.l2_drops < st.barriers : st.l2_drops == st.barriers), "only the event and the counter, which the CPU may wait for, need L2 emptied");

    pdirect_nvn2_close(n);
    pdirect_mem_retire(d, &pool, (PdirectFence){d->submitted});
    pdirect_mem_poll(d);
    return 0;
}

// A packaged texture brings its texels in its storage, whatever the CPU may do with the pool; any other texture of a pool without
// CPU access is the GPU's, and what lies in its storage means nothing. Layer 1 is written so that the image gets made.
static int test_storage(PdirectDevice *d) {
    PdirectNvn2 *n = NULL;
    CHECK(!pdirect_nvn2_open(d, &(PdirectNvn2Config){.textures = 64, .samplers = 16, .parts = 4}, &(PdirectNvn2Host){.shader = no_shader}, &n), "open");
    PdirectMem pool = {0};
    CHECK(!pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, 128 << 10, 65536, &pool), "alloc pool");
    const uint64_t BASE = 0x300000000ull;
    for (int hidden = 0; hidden < 2; hidden++)
        for (int packaged = 0; packaged < 2; packaged++) {
            memset(pool.cpu, 0x5a, pool.size);
            CHECK(!pdirect_nvn2_map(n, BASE + hidden * 0x100000ull, 65536, pool.cpu + hidden * 65536, pool.gpu + (uint64_t)hidden * 65536, hidden), "map");
            pdirect_nvn2_guest_written(n, BASE + hidden * 0x100000ull, 65536);
            // 16 x 8 texels of 4 bytes: one block of 512 bytes a layer
            const PdirectNvn2Tex t = {.d = {.target = PDIRECT_NVN2_TARGET_2D_ARRAY, .format = 0x25, .width = 16, .height = 8, .depth = 2, .levels = 1, .samples = 1},
                                      .has_layout = (uint8_t)packaged, .L = {.size = 1024, .layer_size = 512, .align = 512, .layers = 2, .bpb = 4},
                                      .mem = BASE + hidden * 0x100000ull + (packaged ? 4096 : 0), .serial = 7};
            uint8_t rows[512], got[512];
            uint32_t format, w, h;
            memset(rows, 0x77, sizeof rows);
            CHECK(!pdirect_nvn2_write_image(n, &t, PDIRECT_FORMAT_RGBA8_UNORM, 0, 1, 1, rows, sizeof rows), "write_image");
            CHECK(pdirect_nvn2_read_image(n, &t, 0, 1, got, sizeof got, &format, &w, &h) == 512 && w == 16 && h == 8 && !memcmp(got, rows, 512), "the written layer");
            CHECK(pdirect_nvn2_read_image(n, &t, 0, 0, got, sizeof got, &format, &w, &h) == 512, "read_image");
            const uint8_t want = !hidden || packaged ? 0x5a : 0;
            for (int i = 0; i < 512; i++) CHECK(got[i] == want, "hidden %d packaged %d: byte %d is 0x%x, not 0x%x", hidden, packaged, i, got[i], want);
            pdirect_nvn2_unmap(n, BASE + hidden * 0x100000ull);
        }
    pdirect_nvn2_close(n);
    pdirect_mem_retire(d, &pool, (PdirectFence){d->submitted});
    pdirect_mem_poll(d);
    return 0;
}

// Sparse images: every block of an image must show its own page's texels, wherever it lies. With 8 and 16 bytes an element the order
// inside a block also depends on whether its column and its row are odd, and always on the layer.
static int test_sparse(PdirectDevice *d) {
    enum { SIDE = 1024, LAYERS = 3 };
    static const struct { uint32_t nvn; uint8_t format; uint32_t tile, texels, bytes; } CASE[] = {
        {0x50, PDIRECT_FORMAT_BC6H_UFLOAT, 256, 4, 16}, {0x8e, PDIRECT_FORMAT_BC7_SRGB, 512, 4, 16}, {0x25, PDIRECT_FORMAT_RGBA8_UNORM, 128, 1, 4}};
    static uint64_t rows[8192];
    for (uint32_t k = 0; k < sizeof CASE / sizeof *CASE; k++) {
        PdirectNvn2 *n = NULL;
        CHECK(!pdirect_nvn2_open(d, &(PdirectNvn2Config){.textures = 64, .samplers = 16, .parts = 4}, &(PdirectNvn2Host){.shader = no_shader}, &n), "open");
        const uint64_t virt = 0x8000000000ull, physical = 0x340000000ull;
        const uint32_t tile = CASE[k].tile, across = SIDE / tile, pages = across * across * LAYERS, el = CASE[k].bytes, side = SIDE / CASE[k].texels;
        const uint32_t block_w = el == 16 ? 64 : 128, split = tile / CASE[k].texels / block_w;      // elements across 64 KiB; blocks across a page
        CHECK(!pdirect_nvn2_map_virtual(n, virt, physical, (uint64_t)pages << 16), "map_virtual");
        CHECK(!pdirect_nvn2_map_virtual(n, virt + ((uint64_t)(pages - 1) << 16), physical, 65536), "map_virtual");            // the first page, once more
        for (int again = 0; again < 2; again++) {
        for (uint32_t pg = 0; pg < pages; pg++)
            for (uint32_t sub = 0; sub < split * split; sub++) {
                for (uint32_t i = 0; i < 65536 / 4; i++) ((uint32_t *)(void *)rows)[i] = ((pg * 16 + sub + 1) << 16 | i) ^ (again ? 0x5a5a5a5a : 0);
                CHECK(!pdirect_nvn2_page_texels(n, physical + ((uint64_t)pg << 16), sub, CASE[k].format, rows), "page_texels");
            }
        const PdirectNvn2Tex t = {.d = {.target = PDIRECT_NVN2_TARGET_2D_ARRAY, .format = (int)CASE[k].nvn, .flags = 0x20, .width = SIDE, .height = SIDE, .depth = LAYERS, .levels = 1, .samples = 1},
                                  .mem = virt, .serial = 9};
        const uint64_t bytes = (uint64_t)side * side * el;
        uint32_t *got = malloc(bytes), format, w, h, wrong = 0;
        CHECK(again || pdirect_nvn2_write_image(n, &t, CASE[k].format, 0, 0, 1, rows, 0), "a sparse image is not written this way"); // but it exists from here on
        uint8_t log[64];
        const void *logs[1] = {log};
        put_op(log, put_op(log, 0, PDIRECT_NVN2_OP_BEGIN, NULL, 0), PDIRECT_NVN2_OP_END, NULL, 0);
        CHECK(!pdirect_nvn2_submit(n, logs, 1, NULL) && !pdirect_nvn2_finish(n), "submit");                                     // shows the pages
        CHECK(got, "memory");
        for (uint32_t layer = 0; layer < LAYERS; layer++) {
            CHECK(pdirect_nvn2_read_image(n, &t, 0, layer, got, bytes, &format, &w, &h) == bytes, "format 0x%x: read_image", CASE[k].nvn);
            for (uint32_t y = 0; y < side; y++)
                for (uint32_t x = 0; x < side; x++) {
                    const uint32_t bx = x / block_w, by = y / block_w, at = layer * across * across + by / split * across + bx / split, pg = at == pages - 1 ? 0 : at, sub = by % split * split + bx % split;
                    wrong += got[((uint64_t)y * side + x) * (el / 4)] != (((pg * 16 + sub + 1) << 16 | (y % block_w * block_w + x % block_w) * (el / 4)) ^ (again ? 0x5a5a5a5a : 0));
                }
        }
        free(got);
        CHECK(!wrong, "sparse format 0x%x, load %d: %u of %u elements are not where they belong", CASE[k].nvn, again + 1, wrong, side * side * LAYERS);
        }
        pdirect_nvn2_close(n);
        pdirect_mem_poll(d);
    }
    return 0;
}

// NVN wrap modes 0..7 (nvn.h of the open headers): CLAMP goes to the edge, it does not repeat.
static int test_samplers(void) {
    static const uint8_t WANT[8] = {PDIRECT_CLAMP, PDIRECT_WRAP, PDIRECT_MIRROR_ONCE, PDIRECT_MIRROR_ONCE, PDIRECT_CLAMP_BORDER, PDIRECT_CLAMP_BORDER, PDIRECT_MIRROR, PDIRECT_CLAMP};
    for (uint8_t w = 0; w < 8; w++) {
        PdirectSamplerDesc s;
        pdirect_nvn2_sampler_desc(&(PdirectNvn2SampPar){.ws = w, .wt = 1, .wr = 7}, &s);
        CHECK(s.wrap[0] == WANT[w] && s.wrap[1] == PDIRECT_WRAP && s.wrap[2] == PDIRECT_CLAMP, "wrap mode %u became %u %u %u", w, s.wrap[0], s.wrap[1], s.wrap[2]);
    }
    return 0;
}

// Depth bias has a bit for each polygon mode: points, lines, filled. Only the one in use counts.
static int test_bias(void) {
    for (uint32_t mode = 0; mode < 3; mode++)
        for (uint32_t bits = 0; bits < 8; bits++) {
            PdirectPipelineDesc d;
            PdirectNvn2GfxState s;
            memset(&s, 0, sizeof s);
            s.poly_st.mode = mode & 3, s.poly_st.offset_en = bits & 7;
            pdirect_nvn2_pipeline_desc(&s, &d, NULL);
            CHECK(d.depth_bias == (bits >> mode & 1), "mode %u with bits %u: %u", mode, bits, d.depth_bias);
            CHECK(d.flat_last, "flat varyings are not taken from the last vertex");
        }
    return 0;
}

// Small ASTC textures are held as exact RGBA8, large ones as BC7; the image and the view of it must agree on which.
// The texels: blocks of one colour each (void extent: 0xfc 0xfd 0xff..., then four 16 bit values), whose first byte of a value counts.
static void one_colour(uint8_t b[16], uint8_t r, uint8_t g, uint8_t blue, uint8_t a) {
    const uint8_t c[4] = {r, g, blue, a};
    b[0] = 0xfc, b[1] = 0xfd, memset(b + 2, 0xff, 6);
    for (int i = 0; i < 4; i++) b[8 + i * 2] = b[9 + i * 2] = c[i];
}
static int test_astc(PdirectDevice *d) {
    enum { T2 = PDIRECT_NVN2_TARGET_2D, ARRAY = PDIRECT_NVN2_TARGET_2D_ARRAY, CUBE = PDIRECT_NVN2_TARGET_CUBEMAP, SPARSE = PDIRECT_NVN2_TEX_SPARSE };
    static const struct { int target, w, h, depth; uint32_t flags; int bc7; } CASE[] = {
        {T2, 16, 16, 1, 0, 0}, {T2, 255, 256, 1, 0, 0}, {T2, 256, 256, 1, 0, 1}, {T2, 512, 128, 1, 0, 1}, {T2, 1024, 32, 1, 0, 0},
        {ARRAY, 64, 64, 15, 0, 0}, {ARRAY, 64, 64, 16, 0, 1}, {ARRAY, 60, 64, 200, 0, 0}, {CUBE, 64, 64, 1, 0, 0}, {CUBE, 128, 128, 1, 0, 1},
        {T2, 128, 128, 40, 0, 0}, {T2, 128, 128, 1, SPARSE, 1}};
    for (size_t i = 0; i < sizeof CASE / sizeof *CASE; i++)
        for (int srgb = 0; srgb < 2; srgb++) {
            const PdirectNvn2TexDesc td = {.target = CASE[i].target, .format = srgb ? 0x87 : 0x79, .width = CASE[i].w, .height = CASE[i].h, .depth = CASE[i].depth, .levels = 1, .samples = 1, .flags = CASE[i].flags};
            const int want = CASE[i].bc7 ? srgb ? PDIRECT_FORMAT_BC7_SRGB : PDIRECT_FORMAT_BC7_UNORM : srgb ? PDIRECT_FORMAT_RGBA8_SRGB : PDIRECT_FORMAT_RGBA8_UNORM;
            const PdirectNvn2View other = {.set_format = 1, .format = srgb ? 0x79 : 0x87}; // the same texels, read the other way
            PdirectSurfaceDesc s;
            PdirectTextureView v, o;
            CHECK(pdirect_nvn2_surface_desc(&td, 1, 0, &s, NULL) && s.format == want, "case %zu: held in format %d, not %d", i, s.format, want);
            CHECK(pdirect_nvn2_texture_view(&td, NULL, 1, &v) && v.format == want, "case %zu: read in format %d, not %d", i, v.format, want);
            CHECK(pdirect_nvn2_texture_view(&td, &other, 1, &o) && pdirect_format_info(o.format).block_log2 == pdirect_format_info(s.format).block_log2 && o.format != v.format, "case %zu: a view of it", i);
        }

    PdirectNvn2 *n = NULL;
    CHECK(!pdirect_nvn2_open(d, &(PdirectNvn2Config){.textures = 64, .samplers = 16, .parts = 4}, &(PdirectNvn2Host){.shader = no_shader}, &n), "open");
    PdirectMem pool = {0};
    CHECK(!pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, 64 << 10, 65536, &pool), "alloc pool");
    memset(pool.cpu, 0, pool.size);
    const uint64_t BASE = 0x400000000ull;
    // 12 x 8 texels in blocks of 8 x 8, so the right one is cut. In a Switch 2 tile bytes 16 to 31 of a row lie at 64.
    one_colour(pool.cpu, 10, 20, 30, 255), one_colour(pool.cpu + 64, 201, 101, 3, 77);
    CHECK(!pdirect_nvn2_map(n, BASE, pool.size, pool.cpu, pool.gpu, 0), "map");
    pdirect_nvn2_guest_written(n, BASE, pool.size);
    const PdirectNvn2Tex t = {.d = {.target = T2, .format = 0x80, .width = 12, .height = 8, .depth = 1, .levels = 1, .samples = 1},
                              .has_layout = 1, .L = {.size = 512, .layer_size = 512, .align = 512, .layers = 1, .bpb = 16}, .mem = BASE, .serial = 9};
    uint8_t got[12 * 8 * 4], block[16];
    uint32_t format, w, h;
    one_colour(block, 5, 6, 7, 8);
    for (int pass = 0; pass < 2; pass++) {                               // as it lies in memory, then with the right block written by the CPU
        const PdirectNvn2CopyRegion r = {.xoffset = 8, .width = 4, .height = 8, .depth = 1};
        CHECK(!pass || !pdirect_nvn2_write_texels(n, &t, NULL, &r, block, 0, 0), "write_texels");
        CHECK(pass || !pdirect_nvn2_write_texels(n, &t, NULL, &(PdirectNvn2CopyRegion){.width = 8, .height = 8, .depth = 1}, pool.cpu, 0, 0), "the image gets made");
        CHECK(pdirect_nvn2_read_image(n, &t, 0, 0, got, sizeof got, &format, &w, &h) == sizeof got && format == PDIRECT_FORMAT_RGBA8_UNORM && w == 12 && h == 8, "read_image");
        for (int i = 0; i < 12 * 8; i++) {
            static const uint8_t L[4] = {10, 20, 30, 255}, R[2][4] = {{201, 101, 3, 77}, {5, 6, 7, 8}};
            const uint8_t *want = i % 12 < 8 ? L : R[pass];
            CHECK(!memcmp(got + i * 4, want, 4), "pass %d, texel %d,%d: %u %u %u %u", pass, i % 12, i / 12, got[i * 4], got[i * 4 + 1], got[i * 4 + 2], got[i * 4 + 3]);
        }
    }
    CHECK(!memcmp(pool.cpu + 64, block, 16) && memcmp(pool.cpu, block, 16), "the CPU's texels are in the storage, too");
    CHECK(pdirect_nvn2_write_image(n, &t, PDIRECT_FORMAT_BC7_UNORM, 0, 0, 1, got, 96) == PDIRECT_ERR_ARGUMENT, "it is not held as BC7");
    // A small texture that only WriteTexels filled, then something else is written on its page: it still holds what it held.
    const PdirectNvn2Tex small = {.d = {.target = T2, .format = 0x25, .width = 4, .height = 4, .depth = 1, .levels = 1, .samples = 1},
                                  .has_layout = 1, .L = {.size = 512, .layer_size = 512, .align = 512, .layers = 1, .bpb = 4}, .mem = BASE + 512, .serial = 10};
    uint8_t red[64], back[64];
    for (int i = 0; i < 64; i++) red[i] = i % 4 ? i % 4 == 3 ? 255 : 0 : 255;
    CHECK(!pdirect_nvn2_write_texels(n, &small, NULL, &(PdirectNvn2CopyRegion){.width = 4, .height = 4, .depth = 1}, red, 16, 64), "write a small one");
    pool.cpu[1024] = 1, pdirect_nvn2_guest_written(n, BASE + 1024, 1);
    CHECK(!pdirect_nvn2_write_texels(n, &small, NULL, &(PdirectNvn2CopyRegion){.width = 1, .height = 1, .depth = 1}, red, 4, 4), "one texel, which looks at the storage first");
    CHECK(pdirect_nvn2_read_image(n, &small, 0, 0, back, sizeof back, &format, &w, &h) == 64 && !memcmp(back, red, 64), "texels lost: %u %u %u %u", back[4], back[5], back[6], back[7]);
    pdirect_nvn2_unmap(n, BASE);
    pdirect_nvn2_close(n);
    pdirect_mem_retire(d, &pool, (PdirectFence){d->submitted});
    pdirect_mem_poll(d);
    return 0;
}

// Tiling is the way back of untiling, for any part of a level.
static int tiles(const PdirectDevice *d) {
    (void)d;
    static uint8_t a[1 << 16], b[1 << 16], rows[1 << 14], got[1 << 14];
    for (uint32_t c = 0; c < 200; c++) {
        const Level l = {.row_bytes = 16 + c * 5 % 200, .rows = 5 + c * 7 % 60, .slices = 4, .tile_h = (uint8_t)(c % 3), .tile_d = (uint8_t)(c % 2)};
        const uint32_t x = c * 3 % l.row_bytes, y = c % l.rows, bytes = l.row_bytes - x - c % (l.row_bytes - x), count = l.rows - y, slice = c % 4;
        for (uint32_t i = 0; i < sizeof rows; i++) rows[i] = (uint8_t)(i * 31 + c);
        memset(a, 0xee, sizeof a), memcpy(b, a, sizeof b);
        nvn2_tile_part(&l, slice, a, x, y, bytes, count, rows, 256);
        nvn2_untile_part(&l, slice, a, x, y, bytes, count, got, 256);
        for (uint32_t i = 0; i < count; i++) CHECK(!memcmp(got + i * 256, rows + i * 256, bytes), "case %u, row %u", c, i);
        uint32_t other = 0;
        for (uint32_t i = 0; i < sizeof a; i++) other += a[i] != 0xee;
        CHECK(other <= bytes * count, "case %u: %u bytes changed for %u", c, other, bytes * count);
    }
    return 0;
}
typedef struct { PdirectDevice *d; PdirectNvn2 *n; PdirectMem pool; uint8_t log[8192]; size_t at; } Small; // an adapter with 256 KiB of memory
enum { SMALL = 256 << 10 };
static const uint64_t SMALL_AT = 0x400000000ull;
static int small_open(Small *s, PdirectDevice *d, PdirectNvn2Config cfg, const PdirectNvn2Host *host) {
    memset(s, 0, sizeof *s);
    s->d = d, cfg.textures = 64, cfg.samplers = 16, cfg.parts = 4;
    CHECK(!pdirect_nvn2_open(d, &cfg, host, &s->n) && !pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, SMALL, 65536, &s->pool), "open: %s", d->error);
    memset(s->pool.cpu, 0, SMALL);
    CHECK(!pdirect_nvn2_map(s->n, SMALL_AT, SMALL, s->pool.cpu, s->pool.gpu, 0), "map");
    return 0;
}
static void small_close(Small *s) {
    pdirect_nvn2_close(s->n);
    pdirect_mem_retire(s->d, &s->pool, (PdirectFence){s->d->submitted});
    pdirect_mem_poll(s->d);
}
#define PUT(s, op, ...) ((s)->at = put_op((s)->log, (s)->at, (op), &(__VA_ARGS__), sizeof(__VA_ARGS__)))
static PdirectResult small_run(Small *s) {
    s->at = put_op(s->log, s->at, PDIRECT_NVN2_OP_END, NULL, 0);
    PdirectResult r = pdirect_nvn2_submit(s->n, (const void *[]){s->log}, 1, NULL);
    s->at = 0;
    return r ? r : pdirect_nvn2_finish(s->n);
}

// The storage of a texture is watched while a write there matters: not from its first write until the texture is read again.
static uint32_t watched, listed;
static void watches(void *ctx, uint64_t addr, uint64_t size) { (void)ctx, (void)size, watched += addr == SMALL_AT || addr == SMALL_AT + 0x10000; }
static void lists(void *ctx, uint64_t at, uint64_t bytes) { (void)bytes, listed += at == (ctx ? *(uint64_t *)ctx : SMALL_AT); }
static int test_watch(PdirectDevice *d) {
    const PdirectNvn2Host host = {.shader = no_shader, .guest_watch = watches};
    const PdirectNvn2Tex t = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x80, .width = 12, .height = 8, .depth = 1, .levels = 1, .samples = 1},
                              .has_layout = 1, .L = {.size = 512, .layer_size = 512, .align = 512, .layers = 1, .bpb = 16}, .mem = SMALL_AT, .serial = 9};
    Small s;
    if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = 1}, &host)) return 1;
    for (int way = 0; way < 2; way++) {                                  // read again by its next use, then by a write of the GPU
        watched = listed = 0;
        Image *im = nvn2_image(s.n, &t);
        CHECK(im && watched == (way ? 0u : 1u), "way %d: watched %u times", way, watched);
        pdirect_nvn2_list_watched(s.n, 0, lists, NULL);
        CHECK(listed == 1, "way %d: listed %u times", way, listed);
        watched = listed = 0;
        pdirect_nvn2_guest_written(s.n, SMALL_AT, 4096);
        for (int i = 0; i < 2; i++) pdirect_nvn2_list_watched(s.n, 0, lists, NULL);
        CHECK(!listed && !watched, "way %d: written, but listed %u and watched %u times", way, listed, watched);
        if (way) nvn2_image_gpu_wrote(s.n, im);
        else {
            CHECK(!small_run(&s), "an empty submission");
            CHECK(nvn2_image(s.n, &t) == im, "the same image");
        }
        CHECK(watched == 1, "way %d: watched again %u times", way, watched);
        pdirect_nvn2_list_watched(s.n, 0, lists, NULL);
        CHECK(listed == 1, "way %d: listed again %u times", way, listed);
    }
    // One that was not used for a while is left out, too. What is written meanwhile goes unreported, and its next use finds it.
    const Small *q = &s;
    PdirectNvn2Tex own = t;
    own.mem = SMALL_AT + 0x10000, own.serial = 10;
    uint8_t got[12 * 8 * 4];
    uint32_t format, w, h;
    PdirectNvn2Stats was, is;
    memset(q->pool.cpu + 0x10000, 0, 512), one_colour(q->pool.cpu + 0x10000, 10, 20, 30, 255), one_colour(q->pool.cpu + 0x10040, 10, 20, 30, 255);
    Image *im = nvn2_image(s.n, &own);
    CHECK(im, "an image");
    for (int way = 0; way < 4; way++) {                                  // never compared before; nothing written; written; released and written
        for (int i = 0; i < 6; i++) CHECK(!small_run(&s), "an empty submission");
        CHECK(nvn2_image(s.n, &own) == im, "still there");
        listed = 0, pdirect_nvn2_list_watched(s.n, 4, lists, &own.mem);
        CHECK(listed == 1, "way %d: in use, but listed %u times", way, listed);
        for (int i = 0; i < (way == 3 ? 1 : 6); i++) CHECK(!small_run(&s), "an empty submission");
        if (way == 3) pdirect_nvn2_texture_release(s.n, &own);
        for (int i = 0; i < 2; i++) {
            listed = 0, pdirect_nvn2_list_watched(s.n, 4, lists, &own.mem);
            CHECK(!listed, "way %d: idle, but listed %u times", way, listed);
        }
        if (way > 1) one_colour(q->pool.cpu + 0x10000, (uint8_t)(50 + way), 60, 70, 255);
        watched = 0, pdirect_nvn2_stats(s.n, &was);
        CHECK(nvn2_image(s.n, &own) == im && watched == 1, "way %d: watched again %u times", way, watched);
        pdirect_nvn2_stats(s.n, &is);
        CHECK(is.uploads - was.uploads == (way != 1 ? 1u : 0u), "way %d: %llu uploads", way, (unsigned long long)(is.uploads - was.uploads));
        CHECK(!small_run(&s), "an empty submission");
        CHECK(pdirect_nvn2_read_image(s.n, &own, 0, 0, got, sizeof got, &format, &w, &h) == sizeof got && got[0] == (way > 1 ? 50 + way : 10), "way %d: holds %u", way, got[0]);
    }
    // Dropped when memory is short: the longest unused first, not what was used lately, nor what the GPU wrote; and it comes back right.
    PdirectNvn2Tex late = t;
    late.serial = 11, late.mem = SMALL_AT + 0x18000;
    for (int i = 0; i < 5; i++) CHECK(!small_run(&s), "an empty submission");
    uint64_t could = 0;
    Image *new = nvn2_image(s.n, &late);
    CHECK(new && !small_run(&s), "another image");
    CHECK(!pdirect_nvn2_trim_images(s.n, 50, ~0ull, &could) && !could, "nothing is idle for that long");
    CHECK(!pdirect_nvn2_trim_images(s.n, 4, 0, &could) && could, "it could");
    pdirect_nvn2_stats(s.n, &was);
    CHECK(pdirect_nvn2_trim_images(s.n, 1, 1, NULL) && nvn2_find_image(s.n, &late) == new && !nvn2_find_image(s.n, &own) && nvn2_find_image(s.n, &t), "the longest unused, one, and not what the GPU wrote");
    CHECK(nvn2_image(s.n, &own) && !small_run(&s), "made anew");
    pdirect_nvn2_stats(s.n, &is);
    CHECK(is.trimmed == was.trimmed + 1 && is.remade == was.remade + 1 && is.trimmed_bytes > was.trimmed_bytes, "counted");
    CHECK(pdirect_nvn2_read_image(s.n, &own, 0, 0, got, sizeof got, &format, &w, &h) == sizeof got && got[0] == 53, "holds %u", got[0]);
    im = nvn2_find_image(s.n, &own);
    // The same through the texture heap, which has a short way for what did not change.
    CHECK(!pdirect_nvn2_texture_register(s.n, 7, &own, NULL) && nvn2_use_handle(s.n, 7, 0), "a handle");
    for (int i = 0; i < 6; i++) CHECK(!small_run(&s), "an empty submission");
    listed = 0, pdirect_nvn2_list_watched(s.n, 4, lists, &own.mem);
    CHECK(!listed, "idle, but listed");
    one_colour(q->pool.cpu + 0x10000, 77, 60, 70, 255);
    watched = 0;
    CHECK(nvn2_use_handle(s.n, 7, 0) && watched == 1 && !small_run(&s), "by its handle: watched again %u times", watched);
    CHECK(pdirect_nvn2_read_image(s.n, &own, 0, 0, got, sizeof got, &format, &w, &h) == sizeof got && got[0] == 77, "by its handle: holds %u", got[0]);
    small_close(&s);
    return 0;
}

// A report holds a time: the GPU's own, or what the caller writes when it says so. A report of samples is not the caller's.
static uint64_t reported;
static int takes_reports(void *ctx, uint64_t addr) { (void)ctx, reported = addr; return 1; }
static int test_time_reports(PdirectDevice *d) {
    for (int own = 0; own < 2; own++) {
        Small s;
        if (small_open(&s, d, (PdirectNvn2Config){0}, &(PdirectNvn2Host){.shader = no_shader, .time_report = own ? takes_reports : NULL})) return 1;
        uint64_t *at = (uint64_t *)(void *)s.pool.cpu;
        for (int i = 0; i < 8; i++) at[i] = 0x1111;
        reported = 0;
        PUT(&s, PDIRECT_NVN2_OP_REPORT_COUNTER, (PdirectNvn2OpReportCounter){.type = 1, .addr = SMALL_AT + 32});
        PUT(&s, PDIRECT_NVN2_OP_REPORT_COUNTER, (PdirectNvn2OpReportCounter){.type = 0, .addr = SMALL_AT});
        CHECK(!small_run(&s), "submit: %s", d->error);
        CHECK(own ? at[0] == 0x1111 && at[1] == 0x1111 && reported == SMALL_AT : at[0] == 0 && at[1] != 0x1111 && !reported, "own %d: %llx %llx, told 0x%llx", own,
              (unsigned long long)at[0], (unsigned long long)at[1], (unsigned long long)reported);
        CHECK(at[4] == 0x1111, "samples were reported");
        CHECK(pdirect_nvn2_ended(s.n, (PdirectFence){d->submitted}) && !pdirect_nvn2_ended(s.n, (PdirectFence){d->submitted + 1}), "the end of the last submission");
        small_close(&s);
    }
    return 0;
}

// The CPU may look at everything before an event once it sees the event. With keep_l2 a copy leaves its data in L2, and its own
// barriers are over by then: the event must still empty the cache.
static int test_event(PdirectDevice *d) {
    for (int keep = 0; keep < 2; keep++)
        for (int event = 0; event < 2; event++) {
            Small s;
            PdirectNvn2Stats st;
            if (small_open(&s, d, (PdirectNvn2Config){.keep_l2 = (uint8_t)keep}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
            PUT(&s, PDIRECT_NVN2_OP_COPY_B2B, (PdirectNvn2OpCopyB2b){.src = SMALL_AT, .dst = SMALL_AT + 0x400, .size = 256});
            if (event) PUT(&s, PDIRECT_NVN2_OP_SIGNAL_EVENT, (PdirectNvn2OpEvent){.val = SMALL_AT + 0xC00, .value = 42});
            CHECK(!small_run(&s), "submit");
            pdirect_nvn2_stats(s.n, &st);
            CHECK(st.barriers == (keep && event ? 2u : 1u) && st.l2_drops == (keep ? (unsigned)event : 1u), "keep_l2 %d, event %d: %llu barriers, %llu emptied L2", keep, event, (unsigned long long)st.barriers, (unsigned long long)st.l2_drops);
            small_close(&s);
        }
    return 0;
}

// Work goes on over the end of a part and of a submission: the barrier after it may not get lost there. Each event needs one for
// the event before it.
static int test_borders(PdirectDevice *d) {
    Small s;
    PdirectNvn2Stats st;
    const PdirectNvn2OpEvent event = {.val = SMALL_AT + 0xC00, .value = 42};
    if (small_open(&s, d, (PdirectNvn2Config){0}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    for (int i = 0; i < 2; i++) {
        PUT(&s, PDIRECT_NVN2_OP_SIGNAL_EVENT, event);
        s.at = put_op(s.log, s.at, PDIRECT_NVN2_OP_END, NULL, 0);
        CHECK(!pdirect_nvn2_submit(s.n, (const void *[]){s.log}, 1, NULL), "submit");
        s.at = 0;
    }
    pdirect_nvn2_stats(s.n, &st);
    CHECK(st.barriers == 1, "two submissions: %llu barriers", (unsigned long long)st.barriers);
    CHECK(!pdirect_nvn2_finish(s.n), "finish");
    int inside = 0;
    for (int k = 0; k < 2; k++) {                                        // so many that parts end inside
        const uint64_t before = st.barriers, had = st.parts, worked = st.gpu_ns, spanned = st.gpu_span_ns;
        uint32_t n = 0;
        for (; s.at + 64 < sizeof s.log; n++) PUT(&s, PDIRECT_NVN2_OP_SIGNAL_EVENT, event);
        const void *log[64];
        s.at = put_op(s.log, s.at, PDIRECT_NVN2_OP_END, NULL, 0), s.at = 0;
        for (int i = 0; i < 64; i++) log[i] = s.log;
        CHECK(!pdirect_nvn2_submit(s.n, log, 64, NULL) && !pdirect_nvn2_finish(s.n), "submit");
        pdirect_nvn2_stats(s.n, &st);
        CHECK(st.barriers - before == n * 64 - 1, "%u events in %llu parts: %llu barriers", n * 64, (unsigned long long)(st.parts - had), (unsigned long long)(st.barriers - before));
        inside += st.parts - had > 1;
        // The simulated GPU does a part when it gets it, then waits while the next one is recorded: that is no work.
        CHECK(st.gpu_ns > worked && st.gpu_ns - worked < st.gpu_span_ns - spanned, "%llu parts: %llu ns of work, %llu ns from start to end", (unsigned long long)(st.parts - had),
              (unsigned long long)(st.gpu_ns - worked), (unsigned long long)(st.gpu_span_ns - spanned));
    }
    CHECK(inside == 2, "no part ended inside a submission");
    if (d->display_width) {                                              // showing a picture waits for it, and what follows waits for the showing
        const PdirectNvn2Tex t = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .width = 4, .height = 4, .depth = 1, .levels = 1, .samples = 1}, .mem = SMALL_AT, .serial = 9};
        const uint64_t before = st.barriers;
        for (int i = 0; i < 2; i++) {
            PUT(&s, PDIRECT_NVN2_OP_SIGNAL_EVENT, event);
            s.at = put_op(s.log, s.at, PDIRECT_NVN2_OP_END, NULL, 0);
            CHECK(!pdirect_nvn2_submit(s.n, (const void *[]){s.log}, 1, NULL) && !pdirect_nvn2_present(s.n, &t), "present: %s", d->error);
            s.at = 0;
        }
        CHECK(!pdirect_nvn2_finish(s.n), "finish");
        pdirect_nvn2_stats(s.n, &st);
        CHECK(st.barriers - before == 3, "event, picture, event, picture: %llu barriers", (unsigned long long)(st.barriers - before));
    } else printf("borders: no display, showing a picture not tested\n");
    small_close(&s);
    return 0;
}

// A GPU that does not answer: nothing it may still use is written, and the caller hears of it.
static int test_hang(PdirectDevice *d) {
    Small s;
    if (small_open(&s, d, (PdirectNvn2Config){0}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    const PdirectNvn2Tex t = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .width = 4, .height = 4, .depth = 1, .levels = 1, .samples = 1}, .mem = SMALL_AT, .serial = 9};
    uint8_t rows[64], got[64];
    uint32_t format, w, h;
    memset(rows, 0x11, sizeof rows);
    CHECK(!pdirect_nvn2_write_image(s.n, &t, PDIRECT_FORMAT_RGBA8_UNORM, 0, 0, 1, rows, sizeof rows), "write_image");
    CHECK(!pdirect_nvn2_sampler_register(s.n, 1, &(PdirectNvn2SampPar){.ws = 7, .wt = 7, .wr = 7}), "sampler");
    const PdirectFence was = s.n->last;
    s.n->last.value = d->submitted + 1, s.n->wait_ms = 5;                 // a fence nobody will signal
    memset(rows, 0x22, sizeof rows);
    CHECK(pdirect_nvn2_write_image(s.n, &t, PDIRECT_FORMAT_RGBA8_UNORM, 0, 0, 1, rows, sizeof rows) == PDIRECT_ERR_TIMEOUT, "write_image");
    CHECK(pdirect_nvn2_write_texels(s.n, &t, NULL, &(PdirectNvn2CopyRegion){0, 0, 0, 4, 4, 1}, rows, 16, 64) == PDIRECT_ERR_TIMEOUT, "write_texels");
    CHECK(pdirect_nvn2_sampler_register(s.n, 1, &(PdirectNvn2SampPar){.ws = 2, .wt = 2, .wr = 2}) == PDIRECT_ERR_TIMEOUT, "sampler");
    CHECK(!pdirect_nvn2_read_image(s.n, &t, 0, 0, got, sizeof got, &format, &w, &h), "read_image");
    s.n->last = was;
    CHECK(pdirect_nvn2_read_image(s.n, &t, 0, 0, got, sizeof got, &format, &w, &h) == 64 && got[0] == 0x11 && got[63] == 0x11, "the texels changed under the GPU");
    small_close(&s);
    return 0;
}

// A shader that takes a texture's handle from uniform buffer 2: another buffer bound there brings another texture.
static _Alignas(8) uint8_t pointed_ps[sizeof SH_NVN2_TEX_PS];
static int pointed_shader(void *ctx, const PdirectNvn2Prog *p, int st, const PdirectNvn2Variant *v, PdirectNvn2Shader *o) {
    (void)ctx; (void)p; (void)v;
    if (st == PDIRECT_NVN2_STAGE_VS) o->agcsh = SH_NVN2_QUAD_VS, o->size = sizeof SH_NVN2_QUAD_VS;
    else o->agcsh = pointed_ps, o->size = sizeof pointed_ps;
    return 1;
}
static int test_pointed(PdirectDevice *d, int copies) {
    PdirectShader info;
    memcpy(pointed_ps, SH_NVN2_TEX_PS, sizeof pointed_ps);
    CHECK(!pdirect_sh_open(pointed_ps, sizeof pointed_ps, &info) && info.resource_count == 1 && info.resources[0].mode == PDIRECT_BIND_HEAP, "the pixel shader");
    PdirectShResource *q = (PdirectShResource *)(void *)(pointed_ps + ((const uint8_t *)info.resources - pointed_ps));
    q->handle_slot = SLOT_UNIFORMS + 2, q->offset = 0;
    ((PdirectShHeader *)(void *)pointed_ps)->crc32 = pdirect_sh_crc(pointed_ps, sizeof pointed_ps);
    Small s;
    PdirectNvn2Stats st;
    if (small_open(&s, d, (PdirectNvn2Config){.copy_uniforms = (uint8_t)copies}, &(PdirectNvn2Host){.shader = pointed_shader})) return 1;
    const PdirectNvn2TexDesc small = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .width = 4, .height = 4, .depth = 1, .levels = 1, .samples = 1};
    const PdirectNvn2Tex rt = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .flags = PDIRECT_NVN2_TEX_DISPLAY, .width = 64, .height = 64, .depth = 1, .levels = 1, .samples = 1}, .mem = SMALL_AT + 0x20000, .serial = 1};
    for (uint32_t i = 1; i < 3; i++) {
        CHECK(!pdirect_nvn2_texture_register(s.n, i, &(PdirectNvn2Tex){.d = small, .mem = SMALL_AT + 0x10000 * i, .serial = 1 + i}, NULL), "texture");
        memcpy(s.pool.cpu + 0x1000 * i, &(uint64_t){i}, 8);
    }
    const PdirectNvn2Prog prog = {.nstage = 2, .serial = 1};
    const PdirectNvn2VaSt va[2] = {{.fmt = 0x22}, {.fmt = 0x22, .offset = 12}};
    PdirectNvn2OpBindVattr attr = {.n = 2};
    memcpy(&attr.st, va, sizeof va);
    PUT(&s, PDIRECT_NVN2_OP_SET_RT, (PdirectNvn2OpSetRt){.n = 1, .color[0] = &rt});
    PUT(&s, PDIRECT_NVN2_OP_BIND_PROGRAM, (PdirectNvn2OpBindProgram){.prog = &prog, .stages = 1 << PDIRECT_NVN2_STAGE_VS | 1 << PDIRECT_NVN2_STAGE_FS});
    PUT(&s, PDIRECT_NVN2_OP_BIND_VATTR, attr);
    PUT(&s, PDIRECT_NVN2_OP_BIND_VSTREAM, (PdirectNvn2OpBindVstream){.n = 1, .st[0] = {.stride = 24}});
    PUT(&s, PDIRECT_NVN2_OP_BIND_VBUF, (PdirectNvn2OpBindVbuf){.n = 1, .r[0] = {SMALL_AT, 256}});
    PUT(&s, PDIRECT_NVN2_OP_BIND_UBO, (PdirectNvn2OpBindBuf){.stage = PDIRECT_NVN2_STAGE_VS, .addr = SMALL_AT + 0x4000, .size = 256});
    for (uint32_t i = 1; i < 3; i++) {
        PUT(&s, PDIRECT_NVN2_OP_BIND_UBO, (PdirectNvn2OpBindBuf){.stage = PDIRECT_NVN2_STAGE_FS, .index = 2, .addr = SMALL_AT + 0x1000 * i, .size = 256});
        PUT(&s, PDIRECT_NVN2_OP_DRAW, (PdirectNvn2OpDraw){.prim = 4, .count = 3, .instances = 1});
    }
    CHECK(!small_run(&s), "submit: %s", d->error);
    pdirect_nvn2_stats(s.n, &st);
    CHECK(st.draws == 2 && !st.skipped_draws, "%llu draws, %llu left out", (unsigned long long)st.draws, (unsigned long long)st.skipped_draws);
    CHECK(s.n->slot[1].image && s.n->slot[2].image, "textures read: %d and %d", s.n->slot[1].image != NULL, s.n->slot[2].image != NULL);
    // The game changes the handle with UPDATE_UB, where the buffer is bound already: storage has the new one only after the GPU ran
    const uint64_t third[2] = {3, 0};
    CHECK(!pdirect_nvn2_texture_register(s.n, 3, &(PdirectNvn2Tex){.d = small, .mem = SMALL_AT + 0x18000, .serial = 9}, NULL), "texture");
    uint8_t up[sizeof(PdirectNvn2OpUpdateUb) + 16];
    memcpy(up, &(PdirectNvn2OpUpdateUb){.dst = SMALL_AT + 0x2000, .size = 16}, sizeof(PdirectNvn2OpUpdateUb)), memcpy(up + sizeof(PdirectNvn2OpUpdateUb), third, 16);
    PUT(&s, PDIRECT_NVN2_OP_DRAW, (PdirectNvn2OpDraw){.prim = 4, .count = 3, .instances = 1}); // the shader is bound, too
    s.at = put_op(s.log, s.at, PDIRECT_NVN2_OP_UPDATE_UB, up, sizeof up);
    PUT(&s, PDIRECT_NVN2_OP_DRAW, (PdirectNvn2OpDraw){.prim = 4, .count = 3, .instances = 1});
    CHECK(!small_run(&s) && s.n->slot[3].image, "a handle from UPDATE_UB: the shader's texture was not read");
    pdirect_nvn2_stats(s.n, &st);
    // Each kind of step does its part of the work and no more, and only in its range
    static const struct { uint32_t every; uint64_t from, until; int how; unsigned parts, barriers; } CASE[] = {
        {0, 0, 0, PDIRECT_NVN2_STEP_WAIT, 1, 0}, {1, 0, 0, PDIRECT_NVN2_STEP_WAIT, 5, 0}, {1, 0, 0, PDIRECT_NVN2_STEP_SUBMIT, 5, 0}, {1, 0, 0, PDIRECT_NVN2_STEP_BARRIER, 1, 4},
        {1, 0, 0, PDIRECT_NVN2_STEP_STATE, 1, 0}, {1, 2, 3, PDIRECT_NVN2_STEP_SUBMIT, 3, 0}, {1, 4, 4, PDIRECT_NVN2_STEP_BARRIER, 1, 1}, {1, 2, 2, PDIRECT_NVN2_STEP_WAIT, 2, 0}, {1, 5, 0, PDIRECT_NVN2_STEP_WAIT, 1, 0}};
    for (unsigned c = 0; c < sizeof CASE / sizeof *CASE; c++) {
        const PdirectNvn2Stats was = st;
        pdirect_nvn2_set_steps(s.n, CASE[c].every, was.draws + CASE[c].from, CASE[c].until ? was.draws + CASE[c].until : 0, CASE[c].how);
        for (int i = 0; i < 4; i++) PUT(&s, PDIRECT_NVN2_OP_DRAW, (PdirectNvn2OpDraw){.prim = 4, .count = 3, .instances = 1});
        CHECK(!small_run(&s), "submit: %s", d->error);
        pdirect_nvn2_stats(s.n, &st);
        CHECK(st.draws - was.draws == 4 && st.parts - was.parts == CASE[c].parts && st.barriers - was.barriers == CASE[c].barriers, "steps, case %u: %llu draws, %llu parts, %llu barriers", c,
              (unsigned long long)(st.draws - was.draws), (unsigned long long)(st.parts - was.parts), (unsigned long long)(st.barriers - was.barriers));
    }
    // Left out: counted, no trace in the commands. Of four draws, leaving out one or all makes the stream shorter by as many draws
    uint64_t words[4];
    static const struct { uint64_t from, until; } OUT[4] = {{9, 9}, {2, 2}, {2, 3}, {1, 4}};   // the first: none of the four
    for (int c = 0; c < 4; c++) {
        const PdirectNvn2Stats was = st;
        pdirect_nvn2_set_steps(s.n, 1, was.draws + OUT[c].from, was.draws + OUT[c].until, PDIRECT_NVN2_STEP_LEAVE_OUT);
        for (int i = 0; i < 4; i++) PUT(&s, PDIRECT_NVN2_OP_DRAW, (PdirectNvn2OpDraw){.prim = 4, .count = 3, .instances = 1});
        CHECK(!small_run(&s), "submit: %s", d->error);
        pdirect_nvn2_stats(s.n, &st);
        words[c] = st.dwords - was.dwords;
        CHECK(st.draws - was.draws == 4 && st.parts - was.parts == 1, "left out, case %d: %llu draws, %llu parts", c, (unsigned long long)(st.draws - was.draws), (unsigned long long)(st.parts - was.parts));
    }
    CHECK(words[0] > words[1] && words[0] - words[2] == 2 * (words[0] - words[1]) && words[2] > words[3], "dwords %llu, %llu, %llu, %llu", (unsigned long long)words[0], (unsigned long long)words[1],
          (unsigned long long)words[2], (unsigned long long)words[3]);
    small_close(&s);
    return 0;
}

// The game has rewritten a uniform buffer since it made the submission: what the caller kept of it counts, memory only where it kept nothing.
typedef struct { _Alignas(8) uint8_t kept[256]; uint64_t from; int asked; } Kept;
static const void *kept_bytes(void *ctx, uint64_t addr, uint64_t size) {
    Kept *k = ctx;
    k->asked++;
    return k->from && addr >= k->from && addr + size <= k->from + sizeof k->kept ? k->kept + (addr - k->from) : NULL;
}
static int test_kept(PdirectDevice *d) {                                 // after test_pointed: pointed_ps takes the texture's handle from uniform buffer 2
    for (int kept = 0; kept < 2; kept++) {
        Small s;
        Kept k = {.from = kept ? SMALL_AT + 0x1000 : 0};
        memcpy(k.kept, &(uint64_t){1}, 8);
        if (small_open(&s, d, (PdirectNvn2Config){.copy_uniforms = 1}, &(PdirectNvn2Host){.ctx = &k, .shader = pointed_shader, .uniform_bytes = kept_bytes})) return 1;
        const PdirectNvn2TexDesc small = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .width = 4, .height = 4, .depth = 1, .levels = 1, .samples = 1};
        const PdirectNvn2Tex rt = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .flags = PDIRECT_NVN2_TEX_DISPLAY, .width = 64, .height = 64, .depth = 1, .levels = 1, .samples = 1}, .mem = SMALL_AT + 0x20000, .serial = 1};
        for (uint32_t i = 1; i < 3; i++) CHECK(!pdirect_nvn2_texture_register(s.n, i, &(PdirectNvn2Tex){.d = small, .mem = SMALL_AT + 0x10000 * i, .serial = 1 + i}, NULL), "texture");
        memcpy(s.pool.cpu + 0x1000, &(uint64_t){2}, 8);                  // the next frame's
        const PdirectNvn2Prog prog = {.nstage = 2, .serial = 1};
        PdirectNvn2OpBindVattr attr = {.n = 2};
        memcpy(&attr.st, (const PdirectNvn2VaSt[2]){{.fmt = 0x22}, {.fmt = 0x22, .offset = 12}}, 2 * sizeof(PdirectNvn2VaSt));
        PUT(&s, PDIRECT_NVN2_OP_SET_RT, (PdirectNvn2OpSetRt){.n = 1, .color[0] = &rt});
        PUT(&s, PDIRECT_NVN2_OP_BIND_PROGRAM, (PdirectNvn2OpBindProgram){.prog = &prog, .stages = 1 << PDIRECT_NVN2_STAGE_VS | 1 << PDIRECT_NVN2_STAGE_FS});
        PUT(&s, PDIRECT_NVN2_OP_BIND_VATTR, attr);
        PUT(&s, PDIRECT_NVN2_OP_BIND_VSTREAM, (PdirectNvn2OpBindVstream){.n = 1, .st[0] = {.stride = 24}});
        PUT(&s, PDIRECT_NVN2_OP_BIND_VBUF, (PdirectNvn2OpBindVbuf){.n = 1, .r[0] = {SMALL_AT, 256}});
        PUT(&s, PDIRECT_NVN2_OP_BIND_UBO, (PdirectNvn2OpBindBuf){.stage = PDIRECT_NVN2_STAGE_VS, .addr = SMALL_AT + 0x4000, .size = 256});
        PUT(&s, PDIRECT_NVN2_OP_BIND_UBO, (PdirectNvn2OpBindBuf){.stage = PDIRECT_NVN2_STAGE_FS, .index = 2, .addr = SMALL_AT + 0x1000, .size = 256});
        PUT(&s, PDIRECT_NVN2_OP_DRAW, (PdirectNvn2OpDraw){.prim = 4, .count = 3, .instances = 1});
        CHECK(!small_run(&s), "submit: %s", d->error);
        CHECK(k.asked > 0, "the caller was not asked");
        CHECK((s.n->slot[1].image != NULL) == kept && (s.n->slot[2].image != NULL) == !kept, "kept %d: textures read: %d and %d", kept, s.n->slot[1].image != NULL, s.n->slot[2].image != NULL);
        small_close(&s);
    }
    return 0;
}

// Vertices as the game packs them, of 26 bytes and from an address that is no multiple of 4: the picture must be the same.
static int scene_shader(void *ctx, const PdirectNvn2Prog *p, int st, const PdirectNvn2Variant *v, PdirectNvn2Shader *o) {
    (void)ctx; (void)p; (void)v;
    if (st == PDIRECT_NVN2_STAGE_VS) o->agcsh = SH_NVN2_QUAD_VS, o->size = sizeof SH_NVN2_QUAD_VS;
    else o->agcsh = SH_NVN2_TEX_PS, o->size = sizeof SH_NVN2_TEX_PS;
    return 1;
}
static int test_misaligned(PdirectDevice *d) {
    static const float V[3][6] = {{-1, -1, 0, 0, 0, 0}, {3, -1, 0, 2, 0, 0}, {-1, 3, 0, 0, 2, 0}};
    static uint8_t got[2][64 * 64 * 4];
    for (int odd = 0; odd < 2; odd++) {
        Small s;
        PdirectNvn2Stats st;
        const uint32_t stride = odd ? 26 : 24, at = odd ? 2 : 0;
        uint8_t rows[64];
        uint32_t format, w, h;
        if (small_open(&s, d, (PdirectNvn2Config){0}, &(PdirectNvn2Host){.shader = scene_shader})) return 1;
        const PdirectNvn2Tex rt = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .flags = PDIRECT_NVN2_TEX_DISPLAY, .width = 64, .height = 64, .depth = 1, .levels = 1, .samples = 1}, .mem = SMALL_AT + 0x20000, .serial = 1};
        const PdirectNvn2Tex t = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .width = 4, .height = 4, .depth = 1, .levels = 1, .samples = 1}, .mem = SMALL_AT + 0x10000, .serial = 2};
        for (uint32_t i = 0; i < 64; i++) rows[i] = (uint8_t)(i * 37 + 40);
        CHECK(!pdirect_nvn2_texture_register(s.n, 1, &t, NULL) && !pdirect_nvn2_write_image(s.n, &t, PDIRECT_FORMAT_RGBA8_UNORM, 0, 0, 1, rows, sizeof rows), "texture");
        CHECK(!pdirect_nvn2_sampler_register(s.n, 1, &(PdirectNvn2SampPar){.ws = 7, .wt = 7, .wr = 7}), "sampler");
        for (uint32_t i = 0; i < 3; i++) memcpy(s.pool.cpu + at + i * stride, V[i], 24);
        memcpy(s.pool.cpu + 0x4000, (const float[8]){1, 1, 0, 0, 1, 1, 1, 1}, 32);
        const PdirectNvn2Prog prog = {.nstage = 2, .serial = 1};
        PdirectNvn2OpBindVattr attr = {.n = 2};
        memcpy(&attr.st, (const PdirectNvn2VaSt[2]){{.fmt = 0x22}, {.fmt = 0x22, .offset = 12}}, 2 * sizeof(PdirectNvn2VaSt));
        PUT(&s, PDIRECT_NVN2_OP_SET_RT, (PdirectNvn2OpSetRt){.n = 1, .color[0] = &rt});
        PUT(&s, PDIRECT_NVN2_OP_BIND_PROGRAM, (PdirectNvn2OpBindProgram){.prog = &prog, .stages = 1 << PDIRECT_NVN2_STAGE_VS | 1 << PDIRECT_NVN2_STAGE_FS});
        PUT(&s, PDIRECT_NVN2_OP_BIND_VATTR, attr);
        PUT(&s, PDIRECT_NVN2_OP_BIND_VSTREAM, (PdirectNvn2OpBindVstream){.n = 1, .st[0] = {.stride = stride}});
        PUT(&s, PDIRECT_NVN2_OP_BIND_VBUF, (PdirectNvn2OpBindVbuf){.n = 1, .r[0] = {SMALL_AT + at, 3 * stride - (odd ? 2 : 0)}});
        PUT(&s, PDIRECT_NVN2_OP_BIND_UBO, (PdirectNvn2OpBindBuf){.stage = PDIRECT_NVN2_STAGE_VS, .addr = SMALL_AT + 0x4000, .size = 256});
        PUT(&s, PDIRECT_NVN2_OP_BIND_TEX, (PdirectNvn2OpBindHandles){.stage = PDIRECT_NVN2_STAGE_FS, .n = 1, .h[0] = 1 | 1 << 20});
        PUT(&s, PDIRECT_NVN2_OP_DRAW, (PdirectNvn2OpDraw){.prim = 4, .count = 3, .instances = 1});
        for (uint32_t i = 0; i < 3; i++) {                               // the bits no field has are not the game's to fill: still one pipeline
            PdirectNvn2OpBindState bs = {.kind = 0};
            uint64_t v = 0;
            memcpy(&v, &(PdirectNvn2BlendSt){0, 2, 1, 2, 1, 1, 1}, 8), v |= 0x5a5a5aull * (i + 1) << 40;
            memcpy(bs.bytes, &v, 8);
            PUT(&s, PDIRECT_NVN2_OP_BIND_STATE, bs);
            bs.kind = 5, v = 0, memcpy(&v, &(PdirectNvn2DsSt){.dw = 1, .df = 8, .sf_f = 8, .sf_b = 8}, 8), v |= 0x5a5a5aull * (i + 1) << 40;
            memcpy(bs.bytes, &v, 8);
            PUT(&s, PDIRECT_NVN2_OP_BIND_STATE, bs);
            PUT(&s, PDIRECT_NVN2_OP_BIND_STATE, (PdirectNvn2OpBindState){.kind = 1, .bytes = {1, 0x83}});
            PUT(&s, PDIRECT_NVN2_OP_DRAW, (PdirectNvn2OpDraw){.prim = 4, .count = 3, .instances = 1});
        }
        CHECK(!small_run(&s), "submit: %s", d->error);
        pdirect_nvn2_stats(s.n, &st);
        CHECK(st.draws == 4 && st.pipelines == 2 && !st.skipped_draws && st.vertex_copies == (odd ? 4 : 0) && st.vertex_bytes == (odd ? 144 : 0), "%llu pipelines, %llu copies of %llu bytes", (unsigned long long)st.pipelines, (unsigned long long)st.vertex_copies,
              (unsigned long long)st.vertex_bytes);
        CHECK(pdirect_nvn2_read_image(s.n, &rt, 0, 0, got[odd], sizeof got[odd], &format, &w, &h) == sizeof got[odd], "read_image");
        small_close(&s);
    }
    int lit = 0;
    for (size_t i = 0; i < sizeof got[0]; i++) lit += got[0][i] != 0;
    CHECK(lit > 4000 && !memcmp(got[0], got[1], sizeof got[0]), "the picture differs, or is empty (%d bytes)", lit);
    return 0;
}

// Memory that becomes the GPU's piece by piece. A shader may read behind what is bound of a storage buffer, and a vertex buffer of
// size 0 goes on to the end of its memory: those pages must be there, too, and only as many as that takes.
static const PdirectNvn2Storage behind = {.binding = 5, .slot = 0, .offset = 0x510};
static uint64_t asked_lo, asked_hi, asked;
static int asked_for(void *ctx, uint64_t lo, uint64_t size) {
    (void)ctx;
    asked_lo = lo < asked_lo ? lo : asked_lo, asked_hi = lo + size > asked_hi ? lo + size : asked_hi, asked += size;
    return 1;
}
static uint64_t idle_lo, idle_hi, idled;
static void told_idle(void *ctx, uint64_t lo, uint64_t size) {
    (void)ctx;
    idle_lo = lo < idle_lo ? lo : idle_lo, idle_hi = lo + size > idle_hi ? lo + size : idle_hi, idled += size;
}
static void say(void *ctx, const char *line) { (void)ctx; fprintf(stderr, "SAY %s\n", line); }
static int behind_shader(void *ctx, const PdirectNvn2Prog *p, int st, const PdirectNvn2Variant *v, PdirectNvn2Shader *o) {
    if (st == PDIRECT_NVN2_STAGE_FS) o->storage = &behind, o->storage_count = 1;
    return pointed_shader(ctx, p, st, v, o);
}
static int test_behind(PdirectDevice *d, int written, int vertices) {
    enum { LAZY = 4 << 20 };
    static const uint64_t AT = 0x7700000000ull;
    PdirectShader info;
    memcpy(pointed_ps, SH_NVN2_TEX_PS, sizeof pointed_ps);
    CHECK(!pdirect_sh_open(pointed_ps, sizeof pointed_ps, &info), "the pixel shader");
    PdirectShResource *q = (PdirectShResource *)(void *)(pointed_ps + ((const uint8_t *)info.resources - pointed_ps));
    q->kind = PDIRECT_RES_SSBO, q->handle_slot = 0, q->mode = PDIRECT_BIND_RES_TABLE, q->offset = 0, q->binding = 5, q->flags = written ? PDIRECT_RESF_WRITTEN : 0;
    for (uint32_t i = 0; i < info.user_sgpr_count; i++) {                // the register of the textures' heap becomes that of the storage table
        PdirectShUserSgpr *u = (PdirectShUserSgpr *)(void *)(pointed_ps + ((const uint8_t *)info.user_sgprs - pointed_ps)) + i;
        if (u->kind == PDIRECT_US_HEAP_TEX) u->kind = PDIRECT_US_TABLE_RES;
    }
    ((PdirectShHeader *)(void *)pointed_ps)->crc32 = pdirect_sh_crc(pointed_ps, sizeof pointed_ps);
    Small s;
    PdirectMem lazy;
    PdirectNvn2Stats st;
    if (small_open(&s, d, (PdirectNvn2Config){0}, &(PdirectNvn2Host){.shader = behind_shader, .guest_needed = asked_for, .guest_idle = told_idle, .log = say})) return 1;
    CHECK(!pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, LAZY, 65536, &lazy) && !pdirect_nvn2_map(s.n, AT, LAZY, lazy.cpu, lazy.gpu, PDIRECT_NVN2_MAP_LAZY), "map");
    asked_lo = ~0ull, asked_hi = asked = 0;
    const PdirectNvn2Tex rt = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .flags = PDIRECT_NVN2_TEX_DISPLAY, .width = 64, .height = 64, .depth = 1, .levels = 1, .samples = 1}, .mem = SMALL_AT + 0x20000, .serial = 1};
    const PdirectNvn2Prog prog = {.nstage = 2, .serial = 1};
    const PdirectNvn2VaSt va[2] = {{.fmt = 0x22}, {.fmt = 0x22, .offset = 12}};
    PdirectNvn2OpBindVattr attr = {.n = 2};
    memcpy(&attr.st, va, sizeof va);
    PUT(&s, PDIRECT_NVN2_OP_SET_RT, (PdirectNvn2OpSetRt){.n = 1, .color[0] = &rt});
    PUT(&s, PDIRECT_NVN2_OP_BIND_PROGRAM, (PdirectNvn2OpBindProgram){.prog = &prog, .stages = 1 << PDIRECT_NVN2_STAGE_VS | 1 << PDIRECT_NVN2_STAGE_FS});
    PUT(&s, PDIRECT_NVN2_OP_BIND_VATTR, attr);
    PUT(&s, PDIRECT_NVN2_OP_BIND_VSTREAM, (PdirectNvn2OpBindVstream){.n = 1, .st[0] = {.stride = 24}});
    PUT(&s, PDIRECT_NVN2_OP_BIND_UBO, (PdirectNvn2OpBindBuf){.stage = PDIRECT_NVN2_STAGE_VS, .addr = SMALL_AT + 0x4000, .size = 256});
    PUT(&s, PDIRECT_NVN2_OP_BIND_VBUF, (PdirectNvn2OpBindVbuf){.n = 1, .r[0] = {vertices ? AT + 0x30000 : SMALL_AT, vertices ? 0 : 256}});
    PUT(&s, PDIRECT_NVN2_OP_BIND_SSBO, (PdirectNvn2OpBindBuf){.stage = PDIRECT_NVN2_STAGE_FS, .addr = vertices ? SMALL_AT + 0x5000 : AT + 0x2ff00, .size = 256});
    PUT(&s, PDIRECT_NVN2_OP_DRAW, (PdirectNvn2OpDraw){.prim = 4, .count = 3, .instances = 1});
    CHECK(!small_run(&s), "submit: %s", d->error);
    pdirect_nvn2_stats(s.n, &st);
    const uint64_t from = vertices ? AT + 0x30000 : AT + 0x20000, to = written ? AT + 0x30000 : AT + 0x130000;
    CHECK(st.draws == 1 && !st.skipped_draws && asked_lo == from && asked_hi == to && asked == to - from, "written %d, vertices %d: %llu draws, asked for 0x%llx to 0x%llx, %llu bytes", written, vertices,
          (unsigned long long)st.draws, (unsigned long long)asked_lo, (unsigned long long)asked_hi, (unsigned long long)asked);
    if (vertices) CHECK(s.n->s->vbuf[0].gpu && nvn2_extent(&s.n->s->vbuf[0]) >= READ_PAST, "a vertex buffer of size 0");
    // What nothing looks up goes back, in two steps; what is bound is looked up by every submission after a call, and what the GPU wrote stays.
    PdirectNvn2Idle sum;
    idle_lo = ~0ull, idle_hi = idled = 0;
    for (int i = 0; i < 4; i++) {
        CHECK(!pdirect_nvn2_release_idle(s.n, 2, ~0ull, &sum) && sum.ready == to - from && !sum.idle && sum.wrote == (written ? to - from : 0), "call %d: in use, %llu ready, %llu idle, %llu written", i,
              (unsigned long long)sum.ready, (unsigned long long)sum.idle, (unsigned long long)sum.wrote);
        PUT(&s, PDIRECT_NVN2_OP_DRAW, (PdirectNvn2OpDraw){.prim = 4, .count = 3, .instances = 1});
        CHECK(!small_run(&s) && asked == to - from, "a draw again: asked for %llu", (unsigned long long)asked);
    }
    CHECK(!pdirect_nvn2_release_idle(s.n, 2, ~0ull, NULL) && !pdirect_nvn2_release_idle(s.n, 2, ~0ull, NULL), "too early");
    const uint64_t part = written ? 0 : 65536;
    CHECK(pdirect_nvn2_release_idle(s.n, 2, 65536, &sum) == part && sum.idle == (written ? 0 : to - from) && !idled, "one page: %llu idle, %llu told", (unsigned long long)sum.idle, (unsigned long long)idled);
    CHECK(pdirect_nvn2_release_idle(s.n, 2, ~0ull, NULL) == (written ? 0 : to - from - part) && idled == part, "the rest; told %llu", (unsigned long long)idled);
    asked_lo = ~0ull, asked_hi = asked = 0;
    PUT(&s, PDIRECT_NVN2_OP_DRAW, (PdirectNvn2OpDraw){.prim = 4, .count = 3, .instances = 1});
    CHECK(!small_run(&s), "submit: %s", d->error);
    if (!written) CHECK(asked_lo == from && asked_hi == to && asked == to - from, "used after all: asked for 0x%llx to 0x%llx, %llu bytes", (unsigned long long)asked_lo, (unsigned long long)asked_hi, (unsigned long long)asked);
    pdirect_nvn2_stats(s.n, &st);
    CHECK(st.draws == 6 && !st.skipped_draws, "%llu draws", (unsigned long long)st.draws);
    const uint64_t told = idled;
    pdirect_nvn2_unmap(s.n, AT);                                         // tells of what had left
    CHECK(written ? !idled : idled == to - from && told == part && idle_lo == from && idle_hi == to, "unmapped: told %llu of %llu", (unsigned long long)idled, (unsigned long long)(to - from));
    pdirect_mem_retire(d, &lazy, (PdirectFence){d->submitted});
    small_close(&s);
    return 0;
}

// A mesh draw behind a task shader, when the part has room for one more loan: the draw must be in the part of its tasks, whose
// memory goes back when that part has ended.
static _Alignas(8) uint8_t mesh_bin[1 << 18];
static size_t mesh_bytes;
static int mesh_shader(void *ctx, const PdirectNvn2Prog *p, int st, const PdirectNvn2Variant *v, PdirectNvn2Shader *o) {
    (void)ctx; (void)p; (void)v;
    o->agcsh = mesh_file(mesh_bin, mesh_bytes, st == PDIRECT_NVN2_STAGE_TASK ? "task" : st == PDIRECT_NVN2_STAGE_MESH ? "meshtask" : "frag", &o->size);
    return o->agcsh != NULL;
}
static int test_mesh_part(PdirectDevice *d, const char *path) {
    FILE *f = fopen(path, "rb");
    CHECK(f, "%s", path);
    mesh_bytes = fread(mesh_bin, 1, sizeof mesh_bin, f);
    fclose(f);
    Small s;
    PdirectNvn2Stats st;
    if (small_open(&s, d, (PdirectNvn2Config){0}, &(PdirectNvn2Host){.shader = mesh_shader})) return 1;
    const PdirectNvn2Tex rt = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .flags = PDIRECT_NVN2_TEX_DISPLAY, .width = 64, .height = 64, .depth = 1, .levels = 1, .samples = 1}, .mem = SMALL_AT + 0x20000, .serial = 1};
    const PdirectNvn2Prog prog = {.nstage = 3, .serial = 1};
    for (; s.n->loans < 1019; s.n->loans++) CHECK(!pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, 256, 256, &s.n->loan[s.n->loans]), "loan");
    PUT(&s, PDIRECT_NVN2_OP_SET_RT, (PdirectNvn2OpSetRt){.n = 1, .color[0] = &rt});
    PUT(&s, PDIRECT_NVN2_OP_BIND_PROGRAM, (PdirectNvn2OpBindProgram){.prog = &prog, .stages = 1 << PDIRECT_NVN2_STAGE_TASK | 1 << PDIRECT_NVN2_STAGE_MESH | 1 << PDIRECT_NVN2_STAGE_FS});
    PUT(&s, PDIRECT_NVN2_OP_DRAW_MESH, (PdirectNvn2OpDrawMesh){.count = 1});
    CHECK(!small_run(&s), "submit: %s", d->error);
    pdirect_nvn2_stats(s.n, &st);
    CHECK(st.draws == 1 && s.n->frame.chunk[0].draws == 1 && !s.n->frame.chunk[1].draws, "%llu draws, %u in the part of the tasks", (unsigned long long)st.draws, s.n->frame.chunk[0].draws);
    small_close(&s);
    return 0;
}

// The CPU's twins of shaders/astc.comp and bc7.comp, fed from the registers and tables the shaders get.
static int recode_twin(const Pm4State *s, const uint32_t groups[3]) {
    const PdirectNvn2 *n = copies_adapter ? copies_adapter : nvn2_scene_adapter;
    const uint64_t code = (uint64_t)s->sh[SH_COMPUTE_PGM_LO] << 8 | (uint64_t)(s->sh[SH_COMPUTE_PGM_HI] & 255) << 40;
    for (int k = 0; n && k < 3; k++) {
        const PdirectMem *m = &n->recode[k].code.mem;
        const PdirectPipeline *p = &n->recode[k].p;
        if (!m->size || code < m->gpu || code >= m->gpu + m->size) continue;
        const uint32_t *user = &s->sh[SH_COMPUTE_USER_DATA_0];
        uint32_t push[16] = {0};
        for (int i = 0; i < 8 && p->push[PDIRECT_STAGE_CS][i].count; i++) memcpy(push + p->push[PDIRECT_STAGE_CS][i].from, user + p->push[PDIRECT_STAGE_CS][i].first, 4u * p->push[PDIRECT_STAGE_CS][i].count);
        const uint32_t *t = host_cpu((uint64_t)n->d->address32_hi << 32 | user[p->first[PDIRECT_STAGE_CS][PDIRECT_US_TABLE_RES]], 64);
        if (!t) return 0;
#define V(at) host_cpu(t[at] | (uint64_t)(t[(at) + 1] & 0xffff) << 32, t[(at) + 2])
        const uint32_t w = push[0], h = push[1];
        if (!k) {
            const uint32_t bw = push[2], bh = push[3], across = bw * bh <= 64 ? 64 / (bw * bh) : 1, bx = (w + bw - 1) / bw;
            const uint8_t *in = V(0), *tab = V(8);
            uint8_t *out = V(4), want[NVN2_ASTC_TABLES];
            nvn2_astc_tables(want);
            if (!in || !out || !tab || memcmp(tab, want, sizeof want) || push[4] != bx || groups[0] != (bx + across - 1) / across || groups[1] != (h + bh - 1) / bh || t[2] != bx * groups[1] * 16 || t[6] != w * h * 4) return 0;
            nvn2_astc_decode(in, w, h, bw, bh, (int)push[5], out);
            return 1;
        }
        const uint8_t *in = V(0);
        static uint8_t blocks[320 * 256];
        if (!in || w * h > sizeof blocks || groups[0] != (w + 31) / 32 || groups[1] != (h + 31) / 32) return 0;
        const uint32_t block = k == 2 ? 8 : 16;
        if (k == 1) nvn2_bc7_encode(in, w, h, blocks);
        else
            for (uint32_t i = 0; i < (w + 3) / 4 * ((h + 3) / 4); i++) { // simple: the largest and the smallest value of its texels, each texel the nearer one
                uint32_t c[16], most = 0, least = 0xffff, bits = 0;
                for (uint32_t j = 0; j < 16; j++) {
                    const uint32_t x = i % ((w + 3) / 4) * 4 + j % 4, y = i / ((w + 3) / 4) * 4 + j / 4;
                    const uint8_t *px = in + 4 * ((y < h ? y : h - 1) * w + (x < w ? x : w - 1));
                    c[j] = (px[0] * 31u + 127) / 255 << 11 | (px[1] * 63u + 127) / 255 << 5 | (px[2] * 31u + 127) / 255;
                    if (c[j] > most) most = c[j];
                    if (c[j] < least) least = c[j];
                }
                for (uint32_t j = 0; j < 16; j++) bits |= (uint32_t)(c[j] - least < most - c[j]) << 2 * j;
                memcpy(blocks + 8 * i, &(uint32_t){most | least << 16}, 4), memcpy(blocks + 8 * i + 4, &bits, 4);
            }
        // The T# alone says where they go, as for the GPU: one mip, and the low bits of the address turn the tiling
        PdirectSurface to;
        const PdirectSurfaceDesc sd = {.format = block == 8 ? PDIRECT_FORMAT_RG32_UINT : PDIRECT_FORMAT_RGBA32_UINT, .mips = 1, .samples = 1, .width = (t[9] >> 30 | (t[10] & 0xfff) << 2) + 1, .height = (t[10] >> 14 & 0x3fff) + 1, .depth = 1};
        const uint64_t image = ((uint64_t)(t[8] & ~255u) | (uint64_t)(t[9] & 255) << 32) << 8;
        if (t[11] >> 12 & 255 || t[12] || (t[13] >> 4 & 15) || push[4] || !pdirect_surface_layout(&sd, &to)) return 0;
        for (uint32_t y = 0; y < (h + 3) / 4; y++)
            for (uint32_t x = 0; x < (w + 3) / 4; x++) {
                if (push[2] + x >= sd.width || push[3] + y >= sd.height) return 0;
                uint8_t *at = host_cpu(image + (pdirect_surface_offset(&to, 0, 0, push[2] + x, push[3] + y, 0, 0) ^ (t[8] & 255) << 8), block);
                if (!at) return 0;
                memcpy(at, blocks + block * (y * ((w + 3) / 4) + x), block);
            }
        return 1;
    }
    return 0;
}

// Many textures in one submission: from the third on all are hashed together, and each once. What the CPU writes later still counts.
static int test_ahead(PdirectDevice *d) {
    enum { MANY = 12, EACH = 16384 };
    Small s;
    if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = 1, .astc_bc1 = 1}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    PdirectNvn2Tex t[MANY];
    for (int i = 0; i < MANY; i++) {
        t[i] = (PdirectNvn2Tex){.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x80, .width = 256, .height = 256, .depth = 1, .levels = 1, .samples = 1},
                                .has_layout = 1, .L = {.size = EACH, .layer_size = EACH, .align = 512, .layers = 1, .bpb = 16}, .mem = SMALL_AT + 0x10000 + (uint64_t)i * EACH, .serial = 100 + (uint64_t)i};
        for (int k = 0; k < EACH; k += 16) one_colour(s.pool.cpu + 0x10000 + i * EACH + k, (uint8_t)(10 * i), 20, 30, i % 2 ? 255 : 128);
        CHECK(!pdirect_nvn2_texture_register(s.n, (uint32_t)i + 1, &t[i], NULL), "register");
    }
    static uint8_t got[256 * 256 * 4];
    for (int way = 0; way < 3; way++) {                                  // new; nothing changed; two of them written, of which the last had no alpha before and becomes another image
        PdirectNvn2Stats was, is;
        pdirect_nvn2_stats(s.n, &was);
        if (way == 2) {
            for (int i = 4; i < 12; i += 7)
                for (int k = 0; k < EACH; k += 16) one_colour(s.pool.cpu + 0x10000 + i * EACH + k, 200, 20, 30, 128);
        }
        if (way) pdirect_nvn2_guest_written(s.n, SMALL_AT + 0x10000, MANY * EACH);
        PdirectNvn2OpBindHandles b = {.stage = 1, .n = MANY};
        for (int i = 0; i < MANY; i++) b.h[i] = (uint64_t)i + 1;
        for (int i = 0; i < MANY; i++) {
            if (i == 4) PUT(&s, PDIRECT_NVN2_OP_BIND_TEX, b);
            PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.tex = &t[i], .r = {.width = 256, .height = 256, .depth = 1}, .src = SMALL_AT});
        }
        CHECK(!small_run(&s), "submit: %s", d->error);
        pdirect_nvn2_stats(s.n, &is);
        CHECK(is.hashes - was.hashes == MANY + (way == 2), "way %d: %llu hashes", way, (unsigned long long)(is.hashes - was.hashes));
        CHECK(way || s.n->aheads >= MANY - 3, "%u ahead", s.n->aheads);
        CHECK(is.part_checks - was.part_checks == (way ? MANY : 0), "way %d: %llu by parts", way, (unsigned long long)(is.part_checks - was.part_checks));
        CHECK(is.uploads - was.uploads == (way == 1 ? 0u : way ? 2u : MANY), "way %d: %llu uploads", way, (unsigned long long)(is.uploads - was.uploads));
        for (int i = 0; i < MANY; i++) {
            uint32_t format, w, h;
            CHECK(pdirect_nvn2_read_image(s.n, &t[i], 0, 0, got, sizeof got, &format, &w, &h), "read");
            CHECK((format == PDIRECT_FORMAT_BC1_UNORM) == (i % 2 && !(way == 2 && i == 11)), "way %d, texture %d: format %u", way, i, format);
        }
    }
    small_close(&s);
    return 0;
}

// Of a large texture only the parts written since then are read again; a change in any of them still counts, and so does one next to it.
static int test_parts(PdirectDevice *d) {
    enum { W = 256, H = 128, BYTES = W * H * 4, PART = 16384 };          // 8 parts
    Small s;
    if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = 1, .astc_bc1 = 1}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    const uint64_t at = SMALL_AT + 0x10000 + 4096;                       // not where a part of the memory's own begins
    uint8_t *cpu = s.pool.cpu + 0x10000 + 4096;
    const PdirectNvn2Tex t = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .width = W, .height = H, .depth = 1, .levels = 1, .samples = 1},
                              .has_layout = 1, .L = {.size = BYTES, .layer_size = BYTES, .align = 512, .layers = 1, .bpb = 4}, .mem = at, .serial = 7};
    memset(cpu, 1, BYTES);
    static uint8_t got[BYTES];
    static const struct { uint32_t write, bytes, told; int change; uint32_t parts, uploads; } way[] = {
        {0, 0, 0, 0, 0, 1},                                              // new
        {2 * PART + 100, 4, 4, 0, 8, 1},                                 // what it holds is not known yet: all of it
        {2 * PART + 100, 4, 4, 0, 1, 0},                                 // the same again
        {4 * PART - 4096, 4, 4, 1, 1, 1},
        {4 * PART - 4096, 4, 4, 0, 1, 0},                                // the new number is kept
        {BYTES - 4, 4, 4, 1, 1, 1},                                      // the last word
        {5 * PART - 8, 16, 16, 1, 2, 1},                                 // over an edge
        {0, BYTES, BYTES, 1, 8, 1},
        {BYTES, 4, 4, 1, 0, 0},                                          // behind it, on a page of its own
    };
    for (uint32_t i = 0; i < sizeof way / sizeof *way; i++) {
        PdirectNvn2Stats was, is;
        pdirect_nvn2_stats(s.n, &was);
        if (way[i].change) memset(cpu + way[i].write, 10 + (int)i, way[i].bytes);
        if (way[i].told) pdirect_nvn2_guest_written(s.n, at + way[i].write, way[i].told);
        PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.tex = &t, .r = {.width = 4, .height = 4, .depth = 1}, .src = SMALL_AT});
        CHECK(!small_run(&s), "submit: %s", d->error);
        pdirect_nvn2_stats(s.n, &is);
        CHECK(is.hash_bytes - was.hash_bytes == (uint64_t)way[i].parts * PART, "%u: %llu bytes read", i, (unsigned long long)(is.hash_bytes - was.hash_bytes));
        CHECK(is.uploads - was.uploads == way[i].uploads, "%u: %llu uploads", i, (unsigned long long)(is.uploads - was.uploads));
        uint32_t format, w, h;
        static uint8_t want[BYTES];                                      // the storage is tiled
        CHECK(pdirect_nvn2_read_image(s.n, &t, 0, 0, got, sizeof got, &format, &w, &h), "read");
        CHECK(nvn2_blocks(s.n, &t, 0, 0, 0, 0, W, H, want, 0) && !memcmp(got, want, BYTES), "%u: the image differs from its storage", i);
    }
    small_close(&s);
    return 0;
}

// A texture nobody uses stays for long, but goes soon while images take more and more memory. Its next use brings it back.
static int test_idle(PdirectDevice *d) {
    Small s;
    if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = 1}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    const PdirectNvn2Tex t = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x80, .width = 12, .height = 8, .depth = 1, .levels = 1, .samples = 1},
                              .has_layout = 1, .L = {.size = 512, .layer_size = 512, .align = 512, .layers = 1, .bpb = 16}, .mem = SMALL_AT, .serial = 9};
    for (int i = 0; i < 2; i++) one_colour(s.pool.cpu + 64 * i, 10, 20, 30, 255);
    CHECK(nvn2_image(s.n, &t), "an image");
    for (int i = 0; i < 400; i++) CHECK(!small_run(&s), "an empty submission");
    CHECK(nvn2_find_image(s.n, &t), "gone without need");
    s.n->st.image_bytes += 100u << 20;                                   // a scene loads
    for (int i = 0; i < 40; i++) CHECK(!small_run(&s), "an empty submission");
    CHECK(!nvn2_find_image(s.n, &t), "still there while memory grows");
    uint8_t got[12 * 8 * 4];
    uint32_t format, w, h;
    CHECK(nvn2_image(s.n, &t) && !small_run(&s) && pdirect_nvn2_read_image(s.n, &t, 0, 0, got, sizeof got, &format, &w, &h) == sizeof got && got[0] == 10, "not back as it was");
    for (int i = 0; i < 40; i++) CHECK(!small_run(&s), "an empty submission");
    CHECK(nvn2_find_image(s.n, &t), "used just now, but gone");
    s.n->st.image_bytes -= 100u << 20;
    small_close(&s);
    return 0;
}

// Texels the CPU hands over lie in memory of their own until the GPU has read them, also when a new part, or a new frame, begins between
// writing them there and the copy that reads them.
static int test_stage(PdirectDevice *d) {
    enum { LAYERS = 60, SIZE = 4096, STEP = 4096, COPIES = 60 };
    Small s;
    if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = 1}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    const uint32_t dwords = d->cfg.frame_dwords;
    d->cfg.frame_dwords = 20 << 10;                                      // small parts
    const PdirectNvn2Tex from = {.d = {.target = PDIRECT_NVN2_TARGET_2D_ARRAY, .format = 0x25, .width = 32, .height = 32, .depth = LAYERS, .levels = 1, .samples = 1},
                                 .has_layout = 1, .L = {.size = LAYERS * STEP, .layer_size = STEP, .align = 512, .layers = LAYERS, .bpb = 4}, .mem = SMALL_AT, .serial = 9};
    PdirectNvn2Tex to = from;
    to.mem = 0x9000000000ull, to.serial = 10;
    PdirectNvn2Stats was, is;
    pdirect_nvn2_stats(s.n, &was);
    for (uint32_t round = 0; round < 6; round++) {
        for (uint32_t i = 0; i < LAYERS; i++) memset(s.pool.cpu + i * STEP, (int)(1 + round * LAYERS + i), SIZE);
        pdirect_nvn2_guest_written(s.n, SMALL_AT, LAYERS * STEP);
        for (uint32_t i = 0; i < COPIES; i++) PUT(&s, PDIRECT_NVN2_OP_COPY_T2T, (PdirectNvn2OpCopyT2t){.src = &from, .dst = &to, .sr = {0, 0, 0, 32, 32, (int)(LAYERS - (COPIES - 1 - i) % 23)}, .dr = {0, 0, 0, 32, 32, (int)(LAYERS - (COPIES - 1 - i) % 23)}}); // parts end anywhere; the last copy is whole
        CHECK(!small_run(&s), "submit: %s", d->error);
        for (uint32_t i = 0; i < LAYERS; i++) {
            static uint8_t got[SIZE];
            uint32_t format, w, h;
            CHECK(pdirect_nvn2_read_image(s.n, &to, 0, i, got, sizeof got, &format, &w, &h) == SIZE, "reading layer %u", i);
            for (uint32_t k = 0; k < SIZE; k++) CHECK(got[k] == (uint8_t)(1 + round * LAYERS + i), "round %u, layer %u: 0x%x at %u", round, i, got[k], k);
        }
    }
    pdirect_nvn2_stats(s.n, &is);
    CHECK(is.parts - was.parts > 6 * 8, "only %llu parts", (unsigned long long)(is.parts - was.parts));
    d->cfg.frame_dwords = dwords;
    small_close(&s);
    return 0;
}

// A texture there is no memory for: its entry must not go on showing the image that was there before, which is gone some time later.
static int test_starved(PdirectDevice *d) {
    Small s;
    if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = 1}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    PdirectNvn2Tex t = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .width = 256, .height = 256, .depth = 1, .levels = 1, .samples = 1},
                        .has_layout = 1, .L = {.size = 262144, .layer_size = 262144, .align = 512, .layers = 1, .bpb = 4}, .mem = 0x9000000000ull, .serial = 20};
    const uint32_t *entry = (const uint32_t *)(const void *)(s.n->heap_t.cpu + 5 * 32);
    static const uint32_t none[8];
    CHECK(!small_run(&s), "submit: %s", d->error);
    CHECK(!pdirect_nvn2_texture_register(s.n, 5, &t, NULL) && nvn2_use_handle(s.n, 5, 0) && entry[3], "the small texture: %s", d->error);
    PdirectMemStats was, is;
    for (int round = 0; round < 3; round++) {
        PdirectNvn2Tex big = t;                                          // 256 MiB, twice what the heap may have
        big.d.width = big.d.height = 8192, big.L.size = big.L.layer_size = 256u << 20, big.mem = 0xa000000000ull, big.serial = 21;
        CHECK(!small_run(&s), "submit: %s", d->error);
        CHECK(!pdirect_nvn2_texture_register(s.n, 5, &big, NULL), "register");
        pdirect_mem_stats(d, PDIRECT_HEAP_COUNT_, &was);
        CHECK(!nvn2_use_handle(s.n, 5, 0) && !nvn2_use_handle(s.n, 5, 0), "there cannot be memory for it");
        CHECK(!memcmp(entry, none, 32), "the entry still shows 0x%llx", (unsigned long long)(entry[0] | (uint64_t)(entry[1] & 0xff) << 32) << 8);
        CHECK(!pdirect_nvn2_texture_register(s.n, 6, &big, NULL) && !nvn2_use_handle(s.n, 6, 0), "nor for the same again");
        pdirect_mem_stats(d, PDIRECT_HEAP_COUNT_, &is);
        CHECK(!round || is.kernel_map_calls == was.kernel_map_calls, "round %d asked the system again", round);
        CHECK(!pdirect_nvn2_texture_register(s.n, 5, &t, NULL) && nvn2_use_handle(s.n, 5, 0) && entry[3], "the small one again");
    }
    for (int i = 0; i < 30; i++) CHECK(!small_run(&s), "submit: %s", d->error);
    CHECK(s.n->starved && s.n->submission - s.n->starved > 20, "the time to wait");
    small_close(&s);
    return 0;
}

// No memory for a sparse image: nothing of it stays, and it is made later. None for the pages of one: they come when there is memory again.
static uint32_t hog(PdirectDevice *d, PdirectMem *m, uint32_t cap) {
    uint32_t n = 0;
    for (uint64_t size = 8u << 20; size >= 65536; size /= 2)
        while (n < cap && !pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, size, 65536, &m[n])) n++;
    return n;
}
static int test_sparse_starved(PdirectDevice *d) {
    enum { PAGES = 12, HOGS = 512 };
    static PdirectMem hogs[HOGS];
    for (int levels = 11; levels > 0; levels -= 10) {                        // with small levels, which need memory of their own; without
        Small s;
        const uint8_t trace = levels == 1;
        if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = 1, .drop_pages = 1, .trace_pages = trace}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
        const PdirectNvn2Tex t = {.d = {.target = PDIRECT_NVN2_TARGET_2D_ARRAY, .format = 0x8e, .flags = 0x20, .width = 1024, .height = 1024, .depth = 3, .levels = levels, .samples = 1},
                                  .mem = 0x8000000000ull, .serial = 9};
        CHECK(!pdirect_nvn2_map_virtual(s.n, t.mem, 0x340000000ull, 64ull << 16), "map_virtual");
        CHECK(!small_run(&s), "submit: %s", d->error);
        const uint32_t held = hog(d, hogs, HOGS);
        PdirectSparseStats st;
        PdirectMemStats was, is;
        Image *im = nvn2_image(s.n, &t);
        pdirect_mem_poll(d), pdirect_sparse_stats(d, &st), pdirect_mem_stats(d, PDIRECT_HEAP_COUNT_, &was);
        if (levels > 1) {
            CHECK(!im && !s.n->sparses && !st.ranges, "made without memory, or %u ranges are left", st.ranges);
            for (int i = 0; i < 50; i++) CHECK(!nvn2_image(s.n, &t), "there is still none");
        } else CHECK(im && !im->sparse->want[0], "an image that shows nothing yet");
        pdirect_mem_stats(d, PDIRECT_HEAP_COUNT_, &is);
        CHECK(is.kernel_map_calls == was.kernel_map_calls, "the system was asked again");
        for (uint32_t i = 0; i < held; i++) CHECK(!pdirect_mem_retire(d, &hogs[i], (PdirectFence){d->submitted}), "retire");
        for (int i = 0; i < 25; i++) CHECK(!small_run(&s), "submit: %s", d->error);
        im = nvn2_image(s.n, &t);
        CHECK(im && !small_run(&s), "no image when there is memory: %s", d->error);
        uint32_t lacks = 0;
        for (uint32_t b = 0; b < im->sparse->blocks * im->key.d; b++) lacks += !im->sparse->shown[b] || im->sparse->shown[b] != im->sparse->want[b];
        CHECK(!lacks && !s.n->lacking, "%u of %u blocks show nothing", lacks, im->sparse->blocks * im->key.d);
        PdirectNvn2Stats timing;
        pdirect_nvn2_stats(s.n, &timing);
        CHECK(trace ? timing.pages_zeroed && timing.page_zero_ns && timing.page_for_ns >= timing.page_zero_ns
                    : !timing.pages_zeroed && !timing.page_zero_ns && !timing.page_for_ns, "sparse page timing");
        small_close(&s);
        pdirect_sparse_stats(d, &st);
        CHECK(!st.ranges && !st.pages, "%u ranges and %u pages are left", st.ranges, st.pages);
    }
    return 0;
}

// No memory to hand texels to the GPU with: a submission of a thousand copies asks once, not a thousand times.
static int test_stage_starved(PdirectDevice *d) {
    Small s;
    uint64_t gpu;
    if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = 1}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    CHECK(!small_run(&s), "submit: %s", d->error);
    pdirect_mem_trim(d);
    host_refuse = 1, host_refused = 0;
    for (int i = 0; i < 1000; i++) CHECK(!nvn2_stage(s.n, 4096, &gpu), "a stage without memory");
    CHECK(host_refused && host_refused <= 4, "the system was asked %u times", host_refused);
    CHECK(!nvn2_stage(s.n, 8u << 20, &gpu) && host_refused <= 4, "more than what was refused: asked %u times", host_refused);
    host_refuse = 0;
    CHECK(!small_run(&s), "submit: %s", d->error);
    CHECK(nvn2_stage(s.n, 4096, &gpu), "the next submission asks again: %s", d->error);
    small_close(&s);
    return 0;
}

// The game is out of memory: an image that is not used goes after some tens of submissions, not hundreds, and new ones are still made.
static int test_low_memory(PdirectDevice *d) {
    int left[2];
    for (int low = 0; low < 2; low++) {
        Small s;
        if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = 1}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
        PdirectNvn2Tex t = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .width = 128, .height = 128, .depth = 1, .levels = 1, .samples = 1},
                            .has_layout = 1, .L = {.size = 65536, .layer_size = 65536, .align = 512, .layers = 1, .bpb = 4}, .mem = SMALL_AT, .serial = 20};
        CHECK(!small_run(&s), "submit: %s", d->error);
        CHECK(!pdirect_nvn2_texture_register(s.n, 5, &t, NULL) && nvn2_use_handle(s.n, 5, 0), "the texture: %s", d->error);
        for (int i = 0; i < 45; i++) CHECK(!small_run(&s), "submit: %s", d->error);
        if (low) {
            pdirect_nvn2_low_memory(s.n);
            PdirectNvn2Tex u = t;
            u.mem = SMALL_AT + 65536, u.serial = 21;
            CHECK(!pdirect_nvn2_texture_register(s.n, 6, &u, NULL) && nvn2_use_handle(s.n, 6, 0), "a new one at once: %s", d->error);
        }
        for (int i = 0; i < 36; i++) CHECK(!small_run(&s), "submit: %s", d->error);
        left[low] = nvn2_find_image(s.n, &t) != NULL;
        CHECK(!pdirect_nvn2_texture_register(s.n, 5, &t, NULL) && nvn2_use_handle(s.n, 5, 0), "the first again: %s", d->error);
        small_close(&s);
    }
    CHECK(left[0] && !left[1], "still there: %d without the call, %d with it", left[0], left[1]);
    return 0;
}

// Texels for which there was no memory come later: the image does not stay as it was until the game writes others. Until then an image
// that is new shows zeros, not what its memory held before.
static int refuse_next, error_next;
static void spoil(void *ctx, uint64_t addr, uint64_t size) { (void)addr, (void)size; if (error_next) error_next = 0, (*(PdirectNvn2 **)ctx)->error = PDIRECT_ERR_MEMORY; if (refuse_next) refuse_next = 0, host_refuse = 1; }
static int test_upload_starved(PdirectDevice *d) {
    enum { SIDE = 64, BYTES = SIDE * SIDE * 4, TO = 0x20000 };
    for (int way = 0; way < 3; way++) {                                  // an image that is there; a new one; one whose batch cannot be recorded
        Small s;
        PdirectNvn2Stats was, is;
        if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = 1}, &(PdirectNvn2Host){.shader = no_shader, .guest_read = spoil, .ctx = &s.n})) return 1;
        const PdirectNvn2Tex t = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .width = SIDE, .height = SIDE, .depth = 1, .levels = 1, .samples = 1},
                                  .has_layout = 1, .L = {.size = BYTES, .layer_size = BYTES, .align = 512, .layers = 1, .bpb = 4}, .mem = SMALL_AT, .serial = 9};
        const PdirectNvn2OpCopyB2t read = {.tex = &t, .r = {.width = SIDE, .height = SIDE, .depth = 1}, .src = SMALL_AT + TO};
        const uint8_t *const got = s.pool.cpu + TO;
        memset(s.pool.cpu, 0x11, BYTES);
        if (way != 1) {
            PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, read);
            CHECK(!small_run(&s) && got[0] == 0x11, "way %d: %s", way, d->error);
        }
        memset(s.pool.cpu, 0x22, BYTES), pdirect_nvn2_guest_written(s.n, SMALL_AT, BYTES);
        pdirect_nvn2_stats(s.n, &was);
        for (int i = 0; i < 2; i++) {                                    // refused twice
            pdirect_mem_trim(d);
            memset(s.pool.cpu + TO, 0x77, BYTES);
            refuse_next = way < 2, error_next = way == 2;
            PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, read);
            CHECK(!small_run(&s) == (way < 2), "way %d: %s", way, d->error);
            host_refuse = 0;
            pdirect_nvn2_stats(s.n, &is);
            CHECK(is.skipped_ops > was.skipped_ops, "way %d: nobody was told", way);
            was = is;
            if (way < 2) CHECK(got[0] == (way ? 0 : 0x11) && got[BYTES - 1] == got[0], "way %d: without its texels it shows 0x%x", way, got[0]);
        }
        PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, read);
        CHECK(!small_run(&s), "way %d: %s", way, d->error);
        for (uint32_t i = 0; i < BYTES; i++) CHECK(got[i] == 0x22, "way %d: with memory again it still shows 0x%x at %u", way, got[i], i);
        pdirect_nvn2_stats(s.n, &was);
        PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, read);
        CHECK(!small_run(&s), "way %d: %s", way, d->error);
        pdirect_nvn2_stats(s.n, &is);
        CHECK(is.uploads == was.uploads && is.skipped_ops == was.skipped_ops, "way %d: read again without need", way);
        small_close(&s);
    }
    return 0;
}

// Mapping that fails for want of memory changes nothing.
void *__real_calloc(size_t n, size_t size);
void *__wrap_calloc(size_t n, size_t size);
static int no_calloc;
void *__wrap_calloc(size_t n, size_t size) { return no_calloc ? NULL : __real_calloc(n, size); }
static int test_map_refused(PdirectDevice *d) {
    const uint64_t at = 0x8000000000ull, old = 0x340000000ull, other = 0x350000000ull;
    Small s;
    if (small_open(&s, d, (PdirectNvn2Config){0}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    CHECK(!pdirect_nvn2_map_virtual(s.n, at, old, 2000ull << 16), "map");
    const uint32_t changes = s.n->mem.changes;
    no_calloc = 1;
    const PdirectResult r = pdirect_nvn2_map_virtual(s.n, at, other, 4000ull << 16);
    no_calloc = 0;
    CHECK(r == PDIRECT_ERR_MEMORY, "mapped without memory for it");
    CHECK(nvn2_physical(&s.n->mem, at) == old && !nvn2_physical(&s.n->mem, at + (3000ull << 16)) && s.n->mem.changes == changes, "half of it was mapped, and nobody was told");
    CHECK(!pdirect_nvn2_map_virtual(s.n, at, other, 4000ull << 16) && nvn2_physical(&s.n->mem, at + (3999ull << 16)) == other + (3999ull << 16), "the next time");
    small_close(&s);
    return 0;
}

// Sparse pages came, and the GPU could not be told: the next submission tells it, though no page comes or goes.
static int test_forget_refused(PdirectDevice *d) {
    Small s;
    PdirectSparseStats was, is;
    if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = 1}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    const PdirectNvn2Tex t = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .flags = 0x20, .width = 1024, .height = 1024, .depth = 1, .levels = 1, .samples = 1}, .mem = 0x8000000000ull, .serial = 9};
    CHECK(!pdirect_nvn2_map_virtual(s.n, t.mem, 0x340000000ull, 64ull << 16) && !small_run(&s) && nvn2_image(s.n, &t), "a sparse image: %s", d->error);
    pdirect_sparse_stats(d, &was);
    host_refuse = 1;
    CHECK(!small_run(&s), "submit: %s", d->error);
    host_refuse = 0;
    pdirect_sparse_stats(d, &is);
    CHECK(is.map_calls > was.map_calls && is.commits == was.commits, "%llu commits while the system refuses", (unsigned long long)(is.commits - was.commits));
    CHECK(!small_run(&s), "submit: %s", d->error);
    pdirect_sparse_stats(d, &is);
    CHECK(is.commits == was.commits + 1, "the GPU was never told");
    small_close(&s);
    return 0;
}

int main(int argc, char **argv) {
    PdirectDevice d = {0};
    PdirectConfig cfg = {
        .flags = PDIRECT_CHECK,
        .frames = 3,
        .frame_dwords = 256u << 10,
        .frame_table_bytes = 2u << 20,
        .low_bytes = 16u << 20,
        .main_bytes = 128u << 20,
        .sparse_bytes = 256u << 20,
        .scratch_wave_bytes = 16u << 10,
        .scratch_waves = 64,
    };
    CHECK(!pdirect_open(&d, &cfg), "pdirect_open");
    CHECK(!pdirect_display_open(&d, 320, 180), "pdirect_display_open");

    int bad = 0;
    bad += tiles(&d);
    bad += test_scene(&d, 0);
    bad += test_scene(&d, 1);
    bad += test_scene(&d, 2);
    bad += test_scene(&d, 4);
    bad += test_scene(&d, 6);
    host_compute = recode_twin;
    bad += test_scene(&d, 8);
    bad += test_scene(&d, 14);
    bad += test_time_reports(&d);
    bad += test_watch(&d) || test_event(&d);
    bad += test_borders(&d);
    bad += test_hang(&d);
    bad += test_pointed(&d, 0);
    bad += test_pointed(&d, 1);
    bad += test_kept(&d);
    bad += test_misaligned(&d);
    bad += test_behind(&d, 0, 0);
    bad += test_behind(&d, 1, 0);
    bad += test_behind(&d, 0, 1);
    host_compute = recode_twin;
    char why[256] = "";
    if (copies_run(&d, why, sizeof why)) bad++, fprintf(stderr, "FAIL copies: %s\n", why);
    if (argc > 1) bad += test_mesh_part(&d, argv[1]);
    bad += test_samplers() + test_bias();
    bad += test_sparse(&d);
    bad += test_memory_and_ops(&d, 0);
    bad += test_memory_and_ops(&d, 1);
    bad += test_storage(&d);
    bad += test_astc(&d);
    bad += test_ahead(&d);
    bad += test_parts(&d);
    bad += test_idle(&d);
    bad += test_stage(&d);
    bad += test_starved(&d);
    bad += test_low_memory(&d);
    bad += test_sparse_starved(&d);
    bad += test_stage_starved(&d);
    bad += test_upload_starved(&d);
    bad += test_map_refused(&d);
    bad += test_forget_refused(&d);

    pdirect_close(&d);
    if (!bad) printf("test_nvn2: ALL PASSED\n");
    return bad != 0;
}

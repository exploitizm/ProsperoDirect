// Copies between textures and buffers with pdirect_nvn2, in every element size, checked byte by byte on the CPU. Runs as a host test, on
// the software GPU, and as the console step "copies".
#include "copies.h"

#include <stdio.h>
#include <string.h>

#include "../src/nvn2/internal.h"

static char *err;
static size_t err_size;
#define CHECK(c, ...) do { if (!(c)) { snprintf(err, err_size, __VA_ARGS__); return 1; } } while (0)
static int no_shader(void *ctx, const PdirectNvn2Prog *p, int st, const PdirectNvn2Variant *v, PdirectNvn2Shader *o) { return (void)ctx, (void)p, (void)st, (void)v, (void)o, 0; }

static size_t put_op(uint8_t *buf, size_t at, uint32_t op, const void *pay, size_t psz) {
    const size_t sz = (sizeof(PdirectNvn2OpHdr) + psz + 7u) & ~7u;
    PdirectNvn2OpHdr h = {op, (uint32_t)sz};
    memcpy(buf + at, &h, sizeof h);
    if (psz) memcpy(buf + at + sizeof h, pay, psz);
    if (sz > sizeof h + psz) memset(buf + at + sizeof h + psz, 0, sz - sizeof h - psz);
    return at + sz;
}

PdirectNvn2 *copies_adapter;
typedef struct { PdirectDevice *d; PdirectNvn2 *n; PdirectMem pool; uint8_t log[8192]; size_t at; } Small; // an adapter with 256 KiB of memory
enum { SMALL = 256 << 10 };
static const uint64_t SMALL_AT = 0x400000000ull;
static int small_open(Small *s, PdirectDevice *d, PdirectNvn2Config cfg, const PdirectNvn2Host *host) {
    memset(s, 0, sizeof *s);
    s->d = d, cfg.textures = 64, cfg.samplers = 16, cfg.parts = 4;
    CHECK(!pdirect_nvn2_open(d, &cfg, host, &s->n) && !pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, SMALL, 65536, &s->pool), "open: %s", d->error);
    memset(s->pool.cpu, 0, SMALL);
    copies_adapter = s->n;
    CHECK(!pdirect_nvn2_map(s->n, SMALL_AT, SMALL, s->pool.cpu, s->pool.gpu, 0), "map");
    return 0;
}
static void small_close(Small *s) {
    pdirect_nvn2_close(s->n), copies_adapter = NULL;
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


// What they should give is worked out here from the game's
// layout with nvn2_untile, or read back from the image.
static PdirectNvn2Tex made_tex(int format, int target, uint32_t w, uint32_t h, uint32_t depth, uint32_t levels, uint64_t at, uint64_t serial) {
    PdirectNvn2Tex t = {.d = {.target = target, .format = format, .width = w, .height = h, .depth = depth, .levels = levels, .samples = 1}, .L = {.tileH = 2}, .mem = SMALL_AT + at, .serial = serial};
    uint64_t size = 0;
    for (uint32_t i = 0; i < levels; i++) {
        Level l;
        if (nvn2_level(&t.d, &t.L, i, &l)) size = l.offset + nvn2_level_bytes(&l);
    }
    t.L.layer_size = (size + 0x1fff) & ~0x1fffull, t.L.size = t.L.layer_size * nvn2_layers(&t.d);
    return t;
}
static uint64_t texels_of(Small *s, const PdirectNvn2Tex *t, uint32_t level, uint32_t layer, uint8_t *to, uint32_t *w, uint32_t *h) {
    uint32_t format;
    return pdirect_nvn2_read_image(s->n, t, level, layer, to, 64 << 10, &format, w, h);
}
static int same_part(const uint8_t *a, uint32_t a_pitch, const uint8_t *b, uint32_t b_pitch, uint32_t bytes, uint32_t rows) {
    for (uint32_t y = 0; y < rows; y++)
        if (memcmp(a + (size_t)y * a_pitch, b + (size_t)y * b_pitch, bytes)) return 0;
    return 1;
}
// What a live game does and a replay does not: write next to a texture the GPU drew, and drop textures and their memory.
// What an image holds before anything was written to it, and that a clear lasts: with uploads and zeros that the GPU makes.
static int begins(PdirectDevice *d) {
    Small s;
    if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = 1}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    memset(s.pool.cpu + 0x10000, 0x77, 0x10000);
    for (int i = 0; i < 12; i++) {                                       // each lies where the one before did, in memory that one had
        PdirectNvn2Tex t = made_tex(0x25, PDIRECT_NVN2_TARGET_2D, 128, 128 - i, 1, 1, 0, 10 + (uint64_t)i);
        t.mem = 0x9000000000ull;
        memset(s.pool.cpu + 0x20000, 0xee, 0x10000);
        PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x20000, .tex = &t, .r = {0, 0, 0, 128, 64, 1}});
        PUT(&s, PDIRECT_NVN2_OP_COPY_B2T, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x10000, .tex = &t, .r = {0, 0, 0, 128, 64, 1}});
        CHECK(!small_run(&s), "submit: %s", d->error);
        for (int k = 0; k < 128 * 64 * 4; k++) CHECK(!s.pool.cpu[0x20000 + k], "image %d starts with 0x%x at %d", i, s.pool.cpu[0x20000 + k], k);
        for (int k = 0; k < 30; k++) CHECK(!small_run(&s), "submit");
    }
    memset(s.pool.cpu + 0x4000, 0x5a, 0x4000);
    const PdirectNvn2Tex t = made_tex(0x25, PDIRECT_NVN2_TARGET_2D, 32, 32, 1, 1, 0x4000, 30);
    PUT(&s, PDIRECT_NVN2_OP_SET_RT, (PdirectNvn2OpSetRt){.n = 1, .color[0] = &t});
    PUT(&s, PDIRECT_NVN2_OP_SCISSOR, (PdirectNvn2OpScissor){0, 0, 32, 32});
    PUT(&s, PDIRECT_NVN2_OP_CLEAR_COLOR, (PdirectNvn2OpClearColor){.mask = 15, .rgba = {1, 0, 0, 1}});
    PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x20000, .tex = &t, .r = {0, 0, 0, 32, 32, 1}});
    CHECK(!small_run(&s), "submit: %s", d->error);
    CHECK(!memcmp(s.pool.cpu + 0x20000 + 4000, (uint8_t[4]){255, 0, 0, 255}, 4), "after the first clear: %02x%02x%02x%02x", s.pool.cpu[0x20000 + 4000], s.pool.cpu[0x20000 + 4001], s.pool.cpu[0x20000 + 4002], s.pool.cpu[0x20000 + 4003]);
    // Marked as written, but it holds what it did: what the GPU made of it stays. Then one byte of it is another
    for (int round = 0; round < 3; round++) {
        PdirectNvn2Stats st;
        if (round) s.pool.cpu[round == 1 ? 0x4000 + 4095 : 0x4000] ^= 1;
        pdirect_nvn2_guest_written(s.n, SMALL_AT + 0x4000, 4096);
        PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x20000, .tex = &t, .r = {0, 0, 0, 32, 32, 1}});
        CHECK(!small_run(&s), "submit: %s", d->error);
        pdirect_nvn2_stats(s.n, &st);
        CHECK(st.same_uploads == 1 && s.pool.cpu[0x20000 + 4000 + 1] == (round ? 0x5a : 0), "round %d: %llu left alone, 0x%x", round, (unsigned long long)st.same_uploads, s.pool.cpu[0x20000 + 4001]);
        CHECK(s.pool.cpu[0x20000 + 4095] == (round ? 0x5b : 255) && s.pool.cpu[0x20000] == (round == 2 ? 0x5b : round ? 0x5a : 255), "round %d: 0x%x, 0x%x", round, s.pool.cpu[0x20000], s.pool.cpu[0x20000 + 4095]);
    }
    // The same memory as a texture of another format with as many bytes: drawn to as what it is now, not as what was there first
    const PdirectNvn2Tex other = made_tex(0x3F, PDIRECT_NVN2_TARGET_2D, 32, 32, 1, 1, 0x4000, 31);
    PUT(&s, PDIRECT_NVN2_OP_SET_RT, (PdirectNvn2OpSetRt){.n = 1, .color[0] = &other});
    PUT(&s, PDIRECT_NVN2_OP_SCISSOR, (PdirectNvn2OpScissor){0, 0, 32, 32});
    PUT(&s, PDIRECT_NVN2_OP_CLEAR_COLOR, (PdirectNvn2OpClearColor){.mask = 15, .rgba = {1, 1, 0, 1}});
    PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x20000, .tex = &other, .r = {0, 0, 0, 32, 32, 1}});
    CHECK(!small_run(&s), "submit: %s", d->error);
    uint32_t v;
    memcpy(&v, s.pool.cpu + 0x20000, 4);
    CHECK(v == (0x3c0 | 0x3c0 << 11), "R11G11B10 after RGBA8 at the same place: %08x", v);
    small_close(&s);
    return 0;
}
static int life(PdirectDevice *d) {
    static uint8_t got[64 << 10];
    Small s;
    PdirectNvn2Stats st;
    uint32_t w, h;
    if (small_open(&s, d, (PdirectNvn2Config){0}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    const PdirectNvn2Tex t = made_tex(0x25, PDIRECT_NVN2_TARGET_2D, 16, 16, 1, 1, 0x4000, 1);
    memset(s.pool.cpu + 0x20000, 0x5a, 1024);
    PUT(&s, PDIRECT_NVN2_OP_COPY_B2T, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x20000, .tex = &t, .r = {0, 0, 0, 16, 16, 1}});
    CHECK(!small_run(&s), "submit: %s", d->error);
    // The storage still holds zeros. A write 8 KiB further on is none of the texture's business; one inside it is
    for (int inside = 0; inside < 2; inside++) {
        pdirect_nvn2_guest_written(s.n, SMALL_AT + (inside ? 0x4000 : 0x8000), 16);
        PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x30000, .tex = &t, .r = {0, 0, 0, 16, 16, 1}});
        CHECK(!small_run(&s), "submit: %s", d->error);
        CHECK(s.pool.cpu[0x30000] == (inside ? 0 : 0x5a), "a CPU write %s the texture: 0x%x", inside ? "into" : "next to", s.pool.cpu[0x30000]);
    }
    pdirect_nvn2_stats(s.n, &st);
    CHECK(st.images == 1, "%llu images", (unsigned long long)st.images);
    pdirect_nvn2_texture_release(s.n, &t);
    for (int i = 0; i < 250; i++) CHECK(!small_run(&s), "submit");
    pdirect_nvn2_stats(s.n, &st);
    CHECK(st.images == 1 && texels_of(&s, &t, 0, 0, got, &w, &h), "gone too early");
    for (int i = 0; i < 200; i++) CHECK(!small_run(&s), "submit");
    pdirect_nvn2_stats(s.n, &st);
    CHECK(st.images == 0 && !texels_of(&s, &t, 0, 0, got, &w, &h), "%llu images long after the release", (unsigned long long)st.images);
    PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x30000, .tex = &t, .r = {0, 0, 0, 16, 16, 1}});
    CHECK(!small_run(&s), "submit");
    // Another texture over the same memory, which the GPU writes: the first is gone soon after it, but not while both are used
    PdirectNvn2Tex under = made_tex(0x25, PDIRECT_NVN2_TARGET_2D, 16, 16, 1, 1, 0, 3), over = made_tex(0x25, PDIRECT_NVN2_TARGET_2D, 32, 8, 1, 1, 0, 2);
    under.mem = over.mem = 0x9000000000ull;                              // no CPU provides its texels
    pdirect_nvn2_unmap(s.n, SMALL_AT);
    CHECK(!pdirect_nvn2_map(s.n, SMALL_AT, SMALL, s.pool.cpu, s.pool.gpu, 0), "map"); // t goes
    for (int round = 0; round < 3; round++)
        for (int i = 0; i < (round < 2 ? 100 : 30); i++) {
            const PdirectNvn2Tex *to = round ? &over : i & 1 ? &over : &under;
            if (!round || !i) PUT(&s, PDIRECT_NVN2_OP_COPY_B2T, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x20000, .tex = to, .r = {0, 0, 0, 8, 8, 1}});
            else PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x30000, .tex = &over, .r = {0, 0, 0, 8, 8, 1}});
            CHECK(!small_run(&s), "submit");
            pdirect_nvn2_stats(s.n, &st);
            CHECK(round || i < 1 || st.images == 2, "%llu images while both are used", (unsigned long long)st.images);
        }
    CHECK(st.images == 1 && texels_of(&s, &over, 0, 0, got, &w, &h) && !texels_of(&s, &under, 0, 0, got, &w, &h), "%llu images long after one was written over", (unsigned long long)st.images);
    // On the screen: left half red, right half green; all of it, and a part from the right half. Then parts that are not in it
    for (uint32_t i = 0; i < 256; i++) memcpy(s.pool.cpu + 0x20000 + 4 * i, i % 16 < 8 ? (uint8_t[4]){255, 0, 0, 255} : (uint8_t[4]){0, 255, 0, 255}, 4);
    PUT(&s, PDIRECT_NVN2_OP_COPY_B2T, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x20000, .tex = &t, .r = {0, 0, 0, 16, 16, 1}});
    CHECK(!small_run(&s), "submit: %s", d->error);
    static const struct { uint32_t part[4]; uint8_t left[4], right[4]; } SHOW[] = {   // the screen is BGRA
        {{0, 0, 16, 16}, {0, 0, 255, 255}, {0, 255, 0, 255}}, {{9, 2, 6, 5}, {0, 255, 0, 255}, {0, 255, 0, 255}}, {{1, 0, 6, 16}, {0, 0, 255, 255}, {0, 0, 255, 255}}};
    for (unsigned i = 0; i < sizeof SHOW / sizeof *SHOW; i++) {
        PdirectMem screen;
        CHECK(!pdirect_display_acquire(d, &screen), "the screen: %s", d->error);
        CHECK(!pdirect_nvn2_present_part(s.n, &t, SHOW[i].part) && !pdirect_nvn2_finish(s.n), "present: %s", d->error);
        const uint32_t sw = d->display_width, sh = d->display_height;
        for (uint32_t k = 0; k < 8; k++) {
            const uint32_t x = k & 1 ? sw - 1 - k * 3 : k * 3, y = k & 2 ? sh - 1 : sh / 3;
            const uint8_t *p = screen.cpu + pdirect_surface_offset(&d->display_surface, 0, 0, x, y, 0, 0), *want = k & 1 ? SHOW[i].right : SHOW[i].left;
            CHECK(!memcmp(p, want, 4), "part %u on the screen, %u, %u: %02x%02x%02x%02x", i, x, y, p[0], p[1], p[2], p[3]);
        }
    }
    CHECK(pdirect_nvn2_present_part(s.n, &t, (const uint32_t[4]){9, 0, 8, 16}) && pdirect_nvn2_present_part(s.n, &t, (const uint32_t[4]){0, 0, 0, 16}), "a part outside the texture");
    pdirect_nvn2_unmap(s.n, SMALL_AT), pdirect_nvn2_unmap(s.n, over.mem);
    pdirect_nvn2_stats(s.n, &st);
    CHECK(st.images == 1, "an image outlives its memory");   // the other is not in it
    small_close(&s);
    return 0;
}

// ASTC through compute shaders against the CPU's decoder and encoder: whole textures on their way in, and parts copied over them.
static uint32_t bits(const uint8_t *b, uint32_t at, uint32_t n) {
    uint32_t v = 0;
    for (uint32_t i = 0; i < n; i++) v |= (uint32_t)(b[(at + i) / 8] >> ((at + i) & 7) & 1) << i;
    return v;
}
static uint64_t bc7_error(const uint8_t *bc7, const uint8_t *rgba, uint32_t w, uint32_t h) {   // sum of squares. Mode 6 only
    static const uint8_t W[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};
    uint64_t sum = 0;
    for (uint32_t k = 0; k < (w + 3) / 4 * ((h + 3) / 4); k++) {
        const uint8_t *b = bc7 + 16 * k;
        if (bits(b, 0, 7) != 64) return ~0ull;
        for (uint32_t i = 0, at = 65; i < 16; at += i++ ? 4 : 3) {
            const uint32_t x = k % ((w + 3) / 4) * 4 + (i & 3), y = k / ((w + 3) / 4) * 4 + i / 4, wt = W[bits(b, at, i ? 4 : 3)];
            if (x >= w || y >= h) continue;
            for (uint32_t c = 0; c < 4; c++) {
                const uint32_t e0 = bits(b, 7 + 14 * c, 7) << 1 | bits(b, 63, 1), e1 = bits(b, 14 + 14 * c, 7) << 1 | bits(b, 64, 1);
                const int v = (int)(((64 - wt) * e0 + wt * e1 + 32) >> 6) - rgba[4 * (y * w + x) + c];
                sum += (uint64_t)(v * v);
            }
        }
    }
    return sum;
}
static int recoded(PdirectDevice *d) {
    static uint8_t got[2][3][2][64 << 10], rgba[256 * 256 * 4], rows[64 << 10];
    static const struct { int format; uint8_t bw, bh; uint16_t w, h; uint8_t layers, levels; } T[] = {
        {0x79, 4, 4, 64, 48, 2, 2}, {0x7D, 6, 6, 100, 70, 2, 3}, {0x80, 8, 8, 61, 33, 1, 1}, {0x86, 12, 12, 120, 60, 1, 2}, {0x8B, 6, 6, 90, 90, 1, 1},   // RGBA8
        {0x7D, 6, 6, 256, 256, 1, 1}, {0x8E, 8, 8, 256, 256, 1, 2}, {0x79, 4, 4, 256, 256, 1, 1}};                                                   // BC7
    enum { BUF = 0x20000 };
    for (unsigned i = 0; i < sizeof T / sizeof *T; i++) {
        const uint32_t bw = T[i].bw, bh = T[i].bh, W = T[i].w, H = T[i].h;
        const int bc7 = W == 256;
        uint64_t error[2] = {0};
        for (int gpu = 0; gpu < 2; gpu++) {
            Small s;
            PdirectNvn2Stats st;
            uint32_t w, h;
            if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = (uint8_t)gpu}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
            const PdirectNvn2Tex t = made_tex(T[i].format, PDIRECT_NVN2_TARGET_2D_ARRAY, W, H, T[i].layers, T[i].levels, 0, 1), from = made_tex(T[i].format, PDIRECT_NVN2_TARGET_2D, W, H, 1, 1, BUF, 2);
            CHECK(t.L.size <= BUF && from.L.size <= BUF, "too large");
            for (uint32_t k = 0; k < BUF * 2; k += 16) {                 // plain colours, and noise that is a legal block now and then
                uint8_t *b = s.pool.cpu + k;
                for (uint32_t j = 0; j < 16; j++) b[j] = (uint8_t)((k + j) * 2654435761u >> 24);
                if (k >> 4 & 1) memcpy(b, (uint8_t[8]){0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}, 8);
                else b[0] = (uint8_t)(b[0] & 0xf0) | 3, b[1] = (uint8_t)(b[1] & 0xe0) | 0;
            }
            // Its storage comes first (one block is copied over it, which makes the image), then a part from a buffer and one from another texture
            PUT(&s, PDIRECT_NVN2_OP_COPY_B2T, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + BUF, .tex = &t, .r = {0, 0, 0, bc7 ? (int)(bw * 4) : (int)bw, bc7 ? (int)(bh * 4) : (int)bh, 1}});
            const uint32_t x = 12 / bw * bw * (bw == 8 ? 0 : 1), y = bh == 8 ? 8 : 12;
            PUT(&s, PDIRECT_NVN2_OP_COPY_T2T, (PdirectNvn2OpCopyT2t){.src = &from, .dst = &t, .sr = {(int)(2 * bw), (int)bh, 0, (int)(4 * bw), (int)(2 * bh), 1}, .dr = {(int)x, (int)y, 0, (int)(4 * bw), (int)(2 * bh), 1}});
            CHECK(!small_run(&s), "submit: %s", d->error);
            for (uint32_t l = 0; l < T[i].levels; l++)
                for (uint32_t a = 0; a < T[i].layers; a++) CHECK(texels_of(&s, &t, l, a, got[gpu][l][a], &w, &h), "read_image");
            pdirect_nvn2_stats(s.n, &st);
            CHECK(!st.skipped_ops && !st.recoded_texels == !gpu && (!gpu || st.barriers <= 8), "format 0x%x: %llu left out, %llu texels decoded by the GPU, %llu barriers", T[i].format,
                  (unsigned long long)st.skipped_ops, (unsigned long long)st.recoded_texels, (unsigned long long)st.barriers);
            if (bc7) {
                Level l;
                const uint32_t row = (W + bw - 1) / bw * 16;
                CHECK(nvn2_level(&t.d, &t.L, 0, &l), "level");
                nvn2_untile(&l, 0, s.pool.cpu + l.offset, rows, row);
                nvn2_astc_decode(rows, W, H, bw, bh, T[i].format >= 0x87, rgba);
                error[gpu] = bc7_error(got[gpu][0][0], rgba, W, H);      // the parts copied over it count the same for both
            }
            small_close(&s);
        }
        if (bc7) CHECK(error[1] <= error[0] + error[0] / 100 + 1000, "format 0x%x to BC7: error %llu, the CPU's %llu", T[i].format, (unsigned long long)error[1], (unsigned long long)error[0]);
        else
            for (uint32_t l = 0; l < T[i].levels; l++)
                for (uint32_t a = 0; a < T[i].layers; a++)
                    for (uint32_t k = 0, w = W >> l; k < w * (H >> l) * 4; k++)
                        CHECK(got[0][l][a][k] == got[1][l][a][k], "format 0x%x, level %u, layer %u: texel %u, %u is 0x%x, not 0x%x", T[i].format, l, a, k / 4 % w, k / 4 / w, got[1][l][a][k], got[0][l][a][k]);
    }
    return 0;
}
// Sizes that are no powers of two, with all their levels: the GPU puts each where the CPU does, and reads each back.
static int odd_sizes(PdirectDevice *d) {
    static uint8_t got[2][8][4][100 << 10], rgba[300 * 300 * 4], rows[64 << 10];
    static const struct { int format, target; uint8_t bytes, bw, bh, layers, levels; uint16_t w, h; } T[] = {
        {0x25, PDIRECT_NVN2_TARGET_2D_ARRAY, 4, 1, 1, 2, 7, 75, 59}, {0x42, PDIRECT_NVN2_TARGET_2D_ARRAY, 8, 4, 4, 4, 8, 179, 90}, {0x4D, PDIRECT_NVN2_TARGET_2D_ARRAY, 16, 4, 4, 2, 7, 75, 101},
        {0x25, PDIRECT_NVN2_TARGET_3D, 4, 1, 1, 4, 6, 37, 45}, {0x03, PDIRECT_NVN2_TARGET_3D, 1, 1, 1, 3, 6, 61, 33},
        {0x7D, PDIRECT_NVN2_TARGET_2D, 16, 6, 6, 1, 8, 269, 259}, {0x79, PDIRECT_NVN2_TARGET_2D_ARRAY, 16, 4, 4, 2, 7, 74, 75}};
    enum { BUF = 0x30000 };
    for (unsigned i = 0; i < sizeof T / sizeof *T; i++) {
        const uint32_t by = T[i].bytes, bw = T[i].bw, bh = T[i].bh;
        const int is3d = T[i].target == PDIRECT_NVN2_TARGET_3D, bc7 = T[i].w > 255, astc = T[i].format >= 0x79;
        for (int gpu = 0; gpu < 2; gpu++) {
            Small s;
            PdirectNvn2Stats st;
            uint32_t w, h;
            if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = (uint8_t)gpu}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
            const PdirectNvn2Tex t = made_tex(T[i].format, T[i].target, T[i].w, T[i].h, T[i].layers, T[i].levels, 0, 1);
            CHECK(t.L.size <= BUF, "format 0x%x takes 0x%llx bytes", T[i].format, (unsigned long long)t.L.size);
            for (uint32_t k = 0; k < BUF; k++) s.pool.cpu[k] = (uint8_t)(k * 2654435761u >> 24);
            if (astc) for (uint32_t k = 0; k < BUF; k += 16) memcpy(s.pool.cpu + k, (uint8_t[16]){0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, (uint8_t)(k >> 4), (uint8_t)(k >> 9), 7, (uint8_t)(k >> 12), 9, 80, 0xff, 0xff}, 16);
            for (uint32_t l = 0; l < T[i].levels; l++) {                 // the first copy makes the image
                const PdirectNvn2View v = {.set_levels = 1, .base_level = (uint8_t)l};
                if (l && astc) break;
                PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + BUF, .tex = &t, .view = v, .has_view = 1, .r = {0, 0, 0, 0, 0, 1}});
                CHECK(!small_run(&s), "submit: %s", d->error);
                if (astc) break;
                const uint32_t lw = T[i].w >> l ? T[i].w >> l : 1, lh = T[i].h >> l ? T[i].h >> l : 1, across = (lw + bw - 1) / bw * by;
                CHECK(texels_of(&s, &t, l, 0, got[gpu][l][0], &w, &h) && same_part(s.pool.cpu + BUF, across, got[gpu][l][0], across, across, (lh + bh - 1) / bh), "format 0x%x, %u x %u: level %u to a buffer", T[i].format, T[i].w, T[i].h, l);
            }
            for (uint32_t l = 0; l < T[i].levels; l++)
                for (uint32_t a = 0; a < (is3d && l ? T[i].layers >> l ? (uint32_t)(T[i].layers >> l) : 1u : T[i].layers); a++) {
                    uint32_t format;
                    CHECK(pdirect_nvn2_read_image(s.n, &t, l, a, got[gpu][l][a], sizeof got[gpu][l][a], &format, &w, &h), "read_image");
                    if (bc7) {
                        Level lv;
                        const uint32_t W = T[i].w >> l, H = T[i].h >> l, row = (W + bw - 1) / bw * 16;
                        CHECK(nvn2_level(&t.d, &t.L, l, &lv), "level");
                        nvn2_untile(&lv, 0, s.pool.cpu + lv.offset, rows, row);
                        nvn2_astc_decode(rows, W, H, bw, bh, 0, rgba);
                        const uint64_t error = bc7_error(got[gpu][l][a], rgba, W, H);
                        CHECK(error <= 16ull * W * H, "ASTC %u x %u to BC7, level %u, by the %s: error %llu", T[i].w, T[i].h, l, gpu ? "GPU" : "CPU", (unsigned long long)error);
                    } else if (gpu) {
                        const uint32_t unit = astc ? 1 : bw, size = astc ? 4 : by, bytes = (w + unit - 1) / unit * ((h + unit - 1) / unit) * size;
                        for (uint32_t k = 0; k < bytes; k++)
                            CHECK(got[0][l][a][k] == got[1][l][a][k], "format 0x%x, %u x %u, level %u, layer %u: byte %u is 0x%x, not 0x%x", T[i].format, T[i].w, T[i].h, l, a, k, got[1][l][a][k], got[0][l][a][k]);
                    }
                }
            pdirect_nvn2_stats(s.n, &st);
            CHECK(st.skipped_ops == (astc ? 1u : 0u), "format 0x%x: %llu left out", T[i].format, (unsigned long long)st.skipped_ops);     // an image that is no ASTC any more cannot go to a buffer
            small_close(&s);
        }
    }
    return 0;
}
// ASTC without alpha as BC1: how far off plain blocks are. Then the CPU puts alpha into it.
static int opaque(PdirectDevice *d) {
    static uint8_t got[64 << 10];
    Small s;
    uint32_t w, h, format;
    if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = 1, .astc_bc1 = 1}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    const PdirectNvn2Tex t = made_tex(0x79, PDIRECT_NVN2_TARGET_2D, 256, 256, 1, 1, 0, 1);
    uint8_t *const p = s.pool.cpu;
    for (uint32_t k = 0; k < t.L.size; k += 16) {
        memcpy(p + k, (uint8_t[8]){0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}, 8);
        for (uint32_t c = 0; c < 3; c++) p[k + 8 + 2 * c] = p[k + 9 + 2 * c] = (uint8_t)((k + c) * 2654435761u >> 24);
        p[k + 14] = p[k + 15] = 255;
    }
    for (int alpha = 0; alpha < 2; alpha++) {
        if (alpha) p[14] = p[15] = 128, pdirect_nvn2_guest_written(s.n, SMALL_AT, 16);
        memcpy(p + 0x20000, p + 16, 16);                                 // one block over another makes the image be used
        PUT(&s, PDIRECT_NVN2_OP_COPY_B2T, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x20000, .tex = &t, .r = {4, 0, 0, 4, 4, 1}});
        CHECK(!small_run(&s), "submit: %s", d->error);
        const uint64_t bytes = pdirect_nvn2_read_image(s.n, &t, 0, 0, got, sizeof got, &format, &w, &h);
        CHECK(format == (alpha ? PDIRECT_FORMAT_BC7_UNORM : PDIRECT_FORMAT_BC1_UNORM) && bytes == (alpha ? 64u << 10 : 32u << 10), "%s alpha: format %u, %llu bytes", alpha ? "with" : "without", format, (unsigned long long)bytes);
        for (int srgb = 0; srgb < 2; srgb++) {                           // shaders can read it, also as sRGB
            const PdirectNvn2View v = {.set_format = 1, .format = srgb ? 0x87 : 0x79};
            CHECK(!pdirect_nvn2_texture_register(s.n, 1, &t, &v) && nvn2_use_handle(s.n, 1 | 1 << 20, 0), "no view of it");
        }
        if (alpha) break;
        Level l;
        static uint8_t rows[64 << 10];
        CHECK(nvn2_level(&t.d, &t.L, 0, &l), "level");
        nvn2_untile(&l, 0, p, rows, 64 * 16);
        for (uint32_t k = 0; k < 64 * 64; k++) {
            const uint32_t e = got[8 * k] | (uint32_t)got[8 * k + 1] << 8, f = got[8 * k + 2] | (uint32_t)got[8 * k + 3] << 8;
            const int have[3] = {(int)(e >> 11) * 255 / 31, (int)(e >> 5 & 63) * 255 / 63, (int)(e & 31) * 255 / 31};
            CHECK(e >= f, "block %u: endpoints 0x%x, 0x%x make a mode with alpha", k, e, f);
            if (k == 1) continue;                                        // the copied one
            for (int c = 0; c < 3; c++) {
                const int off = have[c] - rows[16 * k + 8 + 2 * c];
                CHECK(off >= -9 && off <= 9, "block %u, channel %d: %d, not %d", k, c, have[c], rows[16 * k + 8 + 2 * c]);
            }
        }
    }
    small_close(&s);
    return 0;
}
// ASTC blocks of 6 x 6 texels in one of two colours: most BC1 blocks hold both, and each texel must have its own.
static int two_colours(PdirectDevice *d) {
    static uint8_t got[64 << 10], rows[64 << 10];
    static const uint8_t COLOUR[2][3] = {{255, 0, 0}, {255, 255, 255}};
    Small s;
    Level l;
    uint32_t w, h, format;
    if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = 1, .astc_bc1 = 1}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    const PdirectNvn2Tex t = made_tex(0x7D, PDIRECT_NVN2_TARGET_2D, 258, 258, 1, 1, 0, 1);
    for (uint32_t k = 0; k < t.L.size; k += 16) {
        uint8_t *const b = s.pool.cpu + k;
        memcpy(b, (uint8_t[8]){0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}, 8);
        for (uint32_t c = 0; c < 3; c++) b[8 + 2 * c] = b[9 + 2 * c] = COLOUR[k / 16 * 2654435761u >> 31][c];
        b[14] = b[15] = 255;
    }
    memcpy(s.pool.cpu + 0x20000, s.pool.cpu, 16);
    PUT(&s, PDIRECT_NVN2_OP_COPY_B2T, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x20000, .tex = &t, .r = {0, 0, 0, 6, 6, 1}}); // the same again: the image is used
    CHECK(!small_run(&s), "submit: %s", d->error);
    CHECK(pdirect_nvn2_read_image(s.n, &t, 0, 0, got, sizeof got, &format, &w, &h) && format == PDIRECT_FORMAT_BC1_UNORM, "format %u", format);
    CHECK(nvn2_level(&t.d, &t.L, 0, &l), "level");
    nvn2_untile(&l, 0, s.pool.cpu, rows, 43 * 16);
    for (uint32_t y = 0; y < 258; y++)
        for (uint32_t x = 12; x < 258; x++) {
            const uint8_t *b = got + 8 * (y / 4 * 65 + x / 4), *want = rows + 16 * (y / 6 * 43 + x / 6) + 8;
            const uint32_t e[2] = {b[0] | (uint32_t)b[1] << 8, b[2] | (uint32_t)b[3] << 8}, k = b[4 + y % 4] >> 2 * (x % 4) & 3;
            for (int c = 0; c < 3; c++) {
                static const uint8_t SHIFT[3] = {11, 5, 0}, MOST[3] = {31, 63, 31};
                const int p0 = (int)(e[0] >> SHIFT[c] & MOST[c]) * 255 / MOST[c], p1 = (int)(e[1] >> SHIFT[c] & MOST[c]) * 255 / MOST[c];
                const int have = k == 0 ? p0 : k == 1 ? p1 : e[0] <= e[1] ? (k == 2 ? (p0 + p1) / 2 : 0) : k == 2 ? (2 * p0 + p1) / 3 : (p0 + 2 * p1) / 3;
                CHECK(have - want[2 * c] <= 9 && want[2 * c] - have <= 9, "texel %u, %u, channel %d: %d, not %d; block %08x %08x", x, y, c, have, want[2 * c], e[0] | e[1] << 16, b[4] | (uint32_t)b[5] << 8 | (uint32_t)b[6] << 16 | (uint32_t)b[7] << 24);
            }
        }
    small_close(&s);
    return 0;
}
// Uniform buffers: the copies shaders read, looked up while a submission is recorded.
static struct { PdirectNvn2 *n; const PdirectMem *pool; int calls; const char *wrong; } uniforms_seen;
static void look_at_uniforms(void *ctx, uint64_t addr, uint64_t size) {
    (void)ctx, (void)addr, (void)size;
    PdirectNvn2 *n = uniforms_seen.n;
    const uint8_t *pool = uniforms_seen.pool->cpu;
    const uint64_t gpu = uniforms_seen.pool->gpu, table = n->c->table_gpu, end = table + n->c->table_size;
    const Buffer one = {.addr = SMALL_AT + 0x30000, .size = 256, .gpu = gpu + 0x30000, .left = 0x1000}, two = {.addr = SMALL_AT + 0x32000, .size = 256, .gpu = gpu + 0x32000, .left = 0x1000};
    const uint64_t a = nvn2_uniforms(n, &one, 256, 0), b = nvn2_uniforms(n, &two, 256, 0);
#define SEE(what) if (!(what) && !uniforms_seen.wrong) uniforms_seen.wrong = #what
    if (!uniforms_seen.calls++) {
        SEE(a >= table && a < end && b >= table && b < end && a != b);
        if (uniforms_seen.wrong) return;                                 // nothing to compare there
        SEE(!memcmp(n->c->table_cpu + (a - table), pool + 0x30000, 256) && !memcmp(n->c->table_cpu + (b - table), pool + 0x32000, 256));
        SEE(nvn2_uniforms(n, &one, 256, 0) == a);
        SEE(nvn2_uniforms(n, &one, 128, 0) == a);
        memset(n->dirty_slots, 0, sizeof n->dirty_slots);
        nvn2_gpu_writes(n, SMALL_AT + 0x32080, 16);
        SEE(n->dirty_slots[0] && nvn2_uniforms(n, &two, 256, 0) == two.gpu && nvn2_uniforms(n, &one, 256, 0) == a);
        SEE(nvn2_uniforms(n, &(Buffer){.addr = SMALL_AT + 0x38000, .size = 256, .gpu = 5, .left = 256}, 256, ~0u) == 5);   // no room
    } else SEE(a >= table && a < end && (b == two.gpu) == (uniforms_seen.calls <= 17));
#undef SEE
}
static int uniforms(PdirectDevice *d) {
    Small s;
    if (small_open(&s, d, (PdirectNvn2Config){.copy_uniforms = 1}, &(PdirectNvn2Host){.shader = no_shader, .guest_read = look_at_uniforms})) return 1;
    uniforms_seen.n = s.n, uniforms_seen.pool = &s.pool, uniforms_seen.calls = 0, uniforms_seen.wrong = NULL;
    for (uint32_t k = 0; k < 0x4000; k++) s.pool.cpu[0x30000 + k] = (uint8_t)(k * 2654435761u >> 24);
    for (int i = 0; i < 18; i++) {                                       // a new texture each time: its memory is read
        const PdirectNvn2Tex t = made_tex(0x25, PDIRECT_NVN2_TARGET_2D, 16, 16 + (uint32_t)i, 1, 1, 0, 40 + (uint64_t)i);
        PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x20000, .tex = &t, .r = {0, 0, 0, 16, 16, 1}});
        CHECK(!small_run(&s), "submit: %s", d->error);
        CHECK(uniforms_seen.calls == i + 1 && !uniforms_seen.wrong, "submission %d: %d looks, %s", i, uniforms_seen.calls, uniforms_seen.wrong ? uniforms_seen.wrong : "");
    }
    small_close(&s);
    return 0;
}
// Pages of a sparse texture that go when nothing shows them, and are used again
static int pages(PdirectDevice *d) {
    Small s;
    PdirectNvn2Stats st;
    enum { LAYERS = 4 };
    const uint64_t virt = 0x8000000000ull, physical = 0x340000000ull;
    if (small_open(&s, d, (PdirectNvn2Config){.drop_pages = 1}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    const PdirectNvn2Tex t = {.d = {.target = PDIRECT_NVN2_TARGET_2D_ARRAY, .format = 0x25, .flags = PDIRECT_NVN2_TEX_SPARSE, .width = 256, .height = 256, .depth = LAYERS, .levels = 1, .samples = 1}, .has_layout = 1,
                              .L = {.size = LAYERS * 0x40000, .layer_size = 0x40000, .align = 0x10000, .layers = LAYERS, .bpb = 4}, .mem = virt, .serial = 7};
    for (uint32_t k = 0; k < 128 * 128; k++) memcpy(s.pool.cpu + 0x10000 + 4 * k, &(uint32_t){k * 2654435761u}, 4);
    for (uint32_t turn = 0; turn < 12; turn++) {                         // four physical pages wander through the layers
        const uint32_t layer = turn % LAYERS, was = (turn + LAYERS - 1) % LAYERS;
        if (turn) CHECK(!pdirect_nvn2_map_virtual(s.n, virt + was * 0x40000ull, 0, 0x40000), "map_virtual");
        CHECK(!pdirect_nvn2_map_virtual(s.n, virt + layer * 0x40000ull, physical, 0x40000), "map_virtual");
        s.pool.cpu[0x10000] = (uint8_t)turn;
        PUT(&s, PDIRECT_NVN2_OP_COPY_B2T, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x10000, .tex = &t, .r = {128, 128, (int)layer, 128, 128, 1}});
        PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x20000, .tex = &t, .r = {128, 128, (int)layer, 128, 128, 1}});
        CHECK(!small_run(&s), "submit: %s", d->error);
        CHECK(!memcmp(s.pool.cpu + 0x10000, s.pool.cpu + 0x20000, 65536), "turn %u: the page does not hold what was copied into it", turn);
        pdirect_nvn2_stats(s.n, &st);
        CHECK(!st.skipped_ops && st.page_bytes <= 2 << 20, "turn %u: %llu KiB of pages", turn, (unsigned long long)st.page_bytes >> 10);
    }
    // A ring of physical layers, mapped in one call each, that a texture's layers wander through. No call says that an older one is done with
    const PdirectNvn2Tex ring = {.d = {.target = PDIRECT_NVN2_TARGET_2D_ARRAY, .format = 0x25, .flags = PDIRECT_NVN2_TEX_SPARSE, .width = 1024, .height = 1024, .depth = 12, .levels = 1, .samples = 1}, .has_layout = 1,
                                 .L = {.size = 12 * 0x400000, .layer_size = 0x400000, .align = 0x10000, .layers = 12, .bpb = 4}, .mem = virt + 0x10000000, .serial = 8};
    pdirect_nvn2_stats(s.n, &st);
    const uint64_t others = st.page_bytes;
    for (uint32_t layer = 0; layer < 12; layer++) {
        CHECK(!pdirect_nvn2_map_virtual(s.n, ring.mem + layer * 0x400000ull, physical + 0x1000000 + layer % 2 * 0x400000ull, 0x400000), "map_virtual");
        s.pool.cpu[0x10000] = (uint8_t)(100 + layer);
        for (uint32_t k = layer ? layer - 1 : 0; k <= layer; k++) {      // the last one is still there
            if (k == layer) PUT(&s, PDIRECT_NVN2_OP_COPY_B2T, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x10000, .tex = &ring, .r = {512, 128, (int)layer, 128, 128, 1}});
            PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x20000, .tex = &ring, .r = {512, 128, (int)k, 128, 128, 1}});
            CHECK(!small_run(&s), "submit: %s", d->error);
            CHECK(s.pool.cpu[0x20000] == 100 + k && !memcmp(s.pool.cpu + 0x10001, s.pool.cpu + 0x20001, 65535), "layer %u of the ring, after %u", k, layer);
        }
        pdirect_nvn2_stats(s.n, &st);
        CHECK(!st.skipped_ops && st.page_bytes <= others + 2 * 0x400000, "layer %u: %llu KiB of pages", layer, (unsigned long long)(st.page_bytes - others) >> 10);
    }
    // The same, but all of it was mapped before the first use.
    PdirectNvn2Tex late = ring;
    late.mem = virt + 0x20000000, late.serial = 9;
    for (uint32_t layer = 0; layer < 12; layer++) CHECK(!pdirect_nvn2_map_virtual(s.n, late.mem + layer * 0x400000ull, physical + 0x1800000 + layer % 2 * 0x400000ull, 0x400000), "map_virtual");
    pdirect_nvn2_stats(s.n, &st);
    const uint64_t early = st.page_bytes;
    s.pool.cpu[0x10000] = 77;
    PUT(&s, PDIRECT_NVN2_OP_COPY_B2T, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x10000, .tex = &late, .r = {0, 0, 11, 128, 128, 1}});
    PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x20000, .tex = &late, .r = {0, 0, 11, 128, 128, 1}});
    CHECK(!small_run(&s), "submit: %s", d->error);
    pdirect_nvn2_stats(s.n, &st);
    CHECK(!st.skipped_ops && s.pool.cpu[0x20000] == 77 && st.page_bytes - early <= 2 * 0x400000, "%llu KiB of pages for 8 MiB mapped six times", (unsigned long long)(st.page_bytes - early) >> 10);
    // Another texture gets the memory, one layer further on. The first one lets go of it when it is not used for long, and has it again
    // when it is: with what the memory holds by then.
    PdirectNvn2Tex next = ring;
    next.mem = virt + 0x30000000, next.serial = 10;
    CHECK(!pdirect_nvn2_map_virtual(s.n, next.mem + 0x400000, physical + 0x1800000 + 0x400000, 0x400000), "map_virtual");
    s.pool.cpu[0x10000] = 78;
    PUT(&s, PDIRECT_NVN2_OP_COPY_B2T, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x10000, .tex = &next, .r = {0, 0, 1, 128, 128, 1}});
    CHECK(!small_run(&s), "submit: %s", d->error);
    pdirect_nvn2_stats(s.n, &st);
    const uint64_t both = st.page_bytes;
    for (int k = 0; k < 620; k++) CHECK(!small_run(&s), "submit: %s", d->error);
    pdirect_nvn2_stats(s.n, &st);
    CHECK(both - st.page_bytes >= 0x200000, "asleep: %llu of %llu KiB of pages", (unsigned long long)st.page_bytes >> 10, (unsigned long long)both >> 10);
    PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + 0x20000, .tex = &late, .r = {0, 0, 11, 128, 128, 1}});
    CHECK(!small_run(&s), "submit: %s", d->error);
    CHECK(s.pool.cpu[0x20000] == 78 && !memcmp(s.pool.cpu + 0x10001, s.pool.cpu + 0x20001, 65535), "awake: %u", s.pool.cpu[0x20000]);
    CHECK(!pdirect_nvn2_map_virtual(s.n, next.mem, 0, 12 * 0x400000), "map_virtual");
    CHECK(!pdirect_nvn2_map_virtual(s.n, ring.mem, 0, 12 * 0x400000) && !pdirect_nvn2_map_virtual(s.n, late.mem, 0, 12 * 0x400000) && !small_run(&s), "map_virtual");
    pdirect_nvn2_stats(s.n, &st);
    CHECK(st.page_bytes <= others, "%llu KiB of pages that nothing shows", (unsigned long long)(st.page_bytes - others) >> 10);
    small_close(&s);
    return 0;
}
int copies_run(PdirectDevice *d, char *error, size_t size) {
    err = error, err_size = size;
    static const struct { int format; uint8_t bytes, bw, bh, kept; } F[] = {   // kept: the image holds the game's own blocks
        {0x03, 1, 1, 1, 1}, {0x0F, 2, 1, 1, 1}, {0x25, 4, 1, 1, 1}, {0x38, 4, 1, 1, 1}, {0x29, 8, 1, 1, 1}, {0x2E, 16, 1, 1, 1}, {0x42, 8, 4, 4, 1}, {0x4D, 16, 4, 4, 1}, {0x7D, 16, 6, 6, 0}};
    static uint8_t a[64 << 10], b[64 << 10], c[64 << 10];
    enum { DST = 0x10000, BUF = 0x20000, THIRD = 0x30000 };
    for (unsigned k2 = 0; k2 < 2 * sizeof F / sizeof *F; k2++) {         // textures from the game's memory put in place by the CPU, then by the GPU
        const unsigned i = k2 / 2;
        Small s;
        PdirectNvn2Stats st;
        if (small_open(&s, d, (PdirectNvn2Config){.gpu_upload = F[i].kept && k2 & 1}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
        const uint32_t bw = F[i].bw, bh = F[i].bh, by = F[i].bytes, W = 16 * bw, H = 12 * bh;
        const PdirectNvn2Tex src = made_tex(F[i].format, PDIRECT_NVN2_TARGET_2D_ARRAY, W, H, 2, 2, 0, 1), dst = made_tex(F[i].format, PDIRECT_NVN2_TARGET_2D_ARRAY, W, H, 2, 2, DST, 2),
                          third = made_tex(F[i].format, PDIRECT_NVN2_TARGET_2D_ARRAY, W, H, 2, 2, THIRD, 3);
        CHECK(src.L.size <= DST, "format 0x%x takes 0x%llx bytes", F[i].format, (unsigned long long)src.L.size);
        for (uint32_t k = 0; k < src.L.size; k++) s.pool.cpu[k] = (uint8_t)(k * 2654435761u >> 24);
        if (!F[i].kept) for (uint32_t k = 0; k < src.L.size; k += 16) memcpy(s.pool.cpu + k, (uint8_t[16]){0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, (uint8_t)(k >> 4), (uint8_t)(k >> 12), 7, 9, 3, 1, 0, 0xff}, 16);   // one colour each
        // Out of the game's memory: level 1 of layer 1, 6 x 4 blocks from block 1, 2, to block 4, 8 of level 0 of layer 1
        const PdirectNvn2View from_view = {.set_levels = 1, .base_level = 1, .set_layers = 1, .min_layer = 1};
        const PdirectNvn2CopyRegion from = {(int)bw, (int)(2 * bh), 0, (int)(6 * bw), (int)(4 * bh), 1}, to = {(int)(4 * bw), (int)(8 * bh), 1, (int)(6 * bw), (int)(4 * bh), 1};
        PUT(&s, PDIRECT_NVN2_OP_COPY_T2T, (PdirectNvn2OpCopyT2t){.src = &src, .dst = &dst, .sv = from_view, .has_sv = 1, .sr = from, .dr = to});
        CHECK(!small_run(&s), "submit: %s", d->error);
        CHECK(!nvn2_find_image(s.n, &src), "a texture that is only copied from got an image");
        Level l;
        uint32_t w, h;
        CHECK(nvn2_level(&src.d, &src.L, 1, &l), "level");
        nvn2_untile(&l, 0, s.pool.cpu + src.L.layer_size + l.offset, a, l.row_bytes);
        CHECK(texels_of(&s, &dst, 0, 1, b, &w, &h), "read_image");
        if (F[i].kept) CHECK(same_part(a + 2 * l.row_bytes + by, l.row_bytes, b + (size_t)(8 * w + 4) * by, w * by, 6 * by, 4), "format 0x%x: copied from memory wrong", F[i].format);
        else {                                                           // against the CPU's way in, which has tests of its own
            const PdirectNvn2CopyRegion whole = to;
            for (uint32_t y = 0; y < 4; y++) memcpy(c + y * 6 * by, a + (2 + y) * l.row_bytes + by, 6 * by);
            CHECK(!pdirect_nvn2_write_texels(s.n, &third, NULL, &whole, c, 0, 0), "write_texels");
            const uint64_t bytes = texels_of(&s, &third, 0, 1, c, &w, &h);
            CHECK(!memcmp(b, c, bytes), "ASTC: copied from memory wrong");
        }
        pdirect_nvn2_stats(s.n, &st);
        CHECK(!st.skipped_ops, "format 0x%x: %llu operations left out", F[i].format, (unsigned long long)st.skipped_ops);
        if (!F[i].kept) { small_close(&s); continue; }
        // The first layer keeps what it had, the storage's zeros
        CHECK(texels_of(&s, &dst, 0, 0, c, &w, &h) && !c[0] && !memcmp(c, c + 1, (size_t)w * h * by - 1), "format 0x%x: the other layer changed", F[i].format);
        // To a buffer with room between the rows, and from there to another mip and layer; between two images; and it all at once
        const int64_t stride = 32 * by;
        PUT(&s, PDIRECT_NVN2_OP_COPY_STRIDE, (PdirectNvn2OpCopyStride){stride});
        PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + BUF, .tex = &dst, .r = {0, 0, 1, (int)W, (int)H, 1}});
        PUT(&s, PDIRECT_NVN2_OP_COPY_B2T, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + BUF + 8 * (uint64_t)stride + 4 * by, .tex = &dst, .view = from_view, .has_view = 1, .r = {(int)(2 * bw), (int)bh, 0, (int)(6 * bw), (int)(4 * bh), 1}});
        PUT(&s, PDIRECT_NVN2_OP_COPY_T2T, (PdirectNvn2OpCopyT2t){.src = &dst, .dst = &third, .sr = {0, 0, 0, (int)W, (int)H, 2}, .dr = {0, 0, 0, (int)W, (int)H, 2}});
        CHECK(!small_run(&s), "submit: %s", d->error);
        CHECK(same_part(s.pool.cpu + BUF, (uint32_t)stride, b, w * by, w * by, h), "format 0x%x: the buffer is wrong", F[i].format);
        for (uint32_t y = 0; y + 1 < h; y++) CHECK(!s.pool.cpu[BUF + (size_t)y * (size_t)stride + w * by], "format 0x%x: written between the rows", F[i].format);
        CHECK(texels_of(&s, &third, 0, 1, c, &w, &h) && !memcmp(b, c, (size_t)w * h * by), "format 0x%x: image to image wrong", F[i].format);
        CHECK(texels_of(&s, &dst, 1, 1, c, &w, &h) && same_part(c + (w + 2) * by, w * by, b + (size_t)(8 * 16 + 4) * by, 16 * by, 6 * by, 4), "format 0x%x: buffer to image wrong", F[i].format);
        pdirect_nvn2_stats(s.n, &st);
        CHECK(!st.skipped_ops && !st.write_backs, "format 0x%x: %llu operations left out", F[i].format, (unsigned long long)st.skipped_ops);
        // Scaling, and a region that leaves the texture, are left out and counted
        PUT(&s, PDIRECT_NVN2_OP_COPY_T2T, (PdirectNvn2OpCopyT2t){.src = &dst, .dst = &third, .sr = {0, 0, 0, (int)W, (int)H, 1}, .dr = {0, 0, 0, (int)(W / 2), (int)(H / 2), 1}});
        PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + BUF, .tex = &dst, .r = {(int)bw, 0, 0, (int)W, (int)H, 1}});
        CHECK(!small_run(&s), "submit: %s", d->error);
        pdirect_nvn2_stats(s.n, &st);
        CHECK(st.skipped_ops == 2, "%llu operations left out", (unsigned long long)st.skipped_ops);
        small_close(&s);
    }
    // 3D, slice by slice
    Small s;
    PdirectNvn2Stats st;
    if (small_open(&s, d, (PdirectNvn2Config){.write_back = 1, .keep_l2 = 1}, &(PdirectNvn2Host){.shader = no_shader})) return 1;
    const PdirectNvn2Tex deep = made_tex(0x25, PDIRECT_NVN2_TARGET_3D, 16, 16, 4, 1, 0, 1), deep2 = made_tex(0x25, PDIRECT_NVN2_TARGET_3D, 16, 16, 4, 1, DST, 2);
    for (uint32_t k = 0; k < 4096; k++) s.pool.cpu[BUF + k] = (uint8_t)(k * 2654435761u >> 24);
    PUT(&s, PDIRECT_NVN2_OP_COPY_B2T, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + BUF, .tex = &deep, .r = {0, 0, 0, 16, 16, 4}});
    PUT(&s, PDIRECT_NVN2_OP_COPY_T2T, (PdirectNvn2OpCopyT2t){.src = &deep, .dst = &deep2, .sr = {0, 0, 1, 16, 16, 3}, .dr = {0, 0, 0, 16, 16, 3}});
    PUT(&s, PDIRECT_NVN2_OP_COPY_T2B, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + THIRD, .tex = &deep2, .r = {0, 0, 0, 16, 16, 4}});
    CHECK(!small_run(&s), "submit: %s", d->error);
    CHECK(!memcmp(s.pool.cpu + THIRD, s.pool.cpu + BUF + 1024, 3072), "3D copies");
    // What the GPU writes into a pitch texture is in the game's memory when the submission has ended, and only once
    PdirectNvn2Tex flat = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x29, .flags = PDIRECT_NVN2_TEX_LINEAR, .width = 8, .height = 40, .depth = 1, .levels = 1, .samples = 1, .stride = 0x80}, .mem = SMALL_AT + 0x8000, .serial = 9};
    flat.L.size = flat.L.layer_size = 40 * 0x80;
    PUT(&s, PDIRECT_NVN2_OP_COPY_B2T, (PdirectNvn2OpCopyB2t){.src = SMALL_AT + BUF, .tex = &flat, .r = {0, 0, 0, 8, 40, 1}});
    CHECK(!small_run(&s), "submit: %s", d->error);
    CHECK(same_part(s.pool.cpu + 0x8000, 0x80, s.pool.cpu + BUF, 64, 64, 40) && !s.pool.cpu[0x8000 + 64], "written back wrong");
    const uint64_t drops = (pdirect_nvn2_stats(s.n, &st), st.l2_drops);
    CHECK(st.write_backs == 1 && !st.skipped_ops && drops, "%llu written back", (unsigned long long)st.write_backs);
    CHECK(!small_run(&s) && (pdirect_nvn2_stats(s.n, &st), st.write_backs == 1), "written back twice");
    small_close(&s);
    return recoded(d) || odd_sizes(d) || opaque(d) || two_colours(d) || uniforms(d) || pages(d) || begins(d) || life(d);
}

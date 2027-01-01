#include "player.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/platform/platform.h"

typedef struct { uint64_t guest, bytes; int gpu_only; PdirectMem mem; } Pool;
struct Player {
    PdirectDevice *d;
    PlayerHost h;
    PdirectNvn2 *n;
    CookedHeader head;
    const uint8_t *pack; const PdpackEntry *entry; uint32_t entries, *entry_at, entry_cap;
    Pool *pool; uint32_t pools, pool_cap;                                // sorted
    PdirectNvn2Tex *tex;
    CookedProg **prog;
    PdirectMem loop;                                                     // the records from the first submission on
    uint64_t *frame_at; uint32_t frames;
    PlayerResult r;
    int busy, said;                                                      // work was submitted since the last wait
    uint64_t shown;
    uint32_t passes, pixel;
    PdirectNvn2Tex look[8];
    CookedTexReg *all;                                                   // for empties()
    uint64_t all_count;
    struct { PdirectNvn2Span s; uint64_t n; } *span; uint32_t spans; uint64_t span_frames; // of the last player_play, by what they are
    uint8_t *ahead; uint64_t ahead_at, ahead_end;                        // read from the file already
};

static void say(Player *p, const char *fmt, ...) {
    char line[320];
    va_list v;
    va_start(v, fmt), vsnprintf(line, sizeof line, fmt, v), va_end(v);
    p->h.say(p->h.ctx, line);
}
static void failed(Player *p, const char *what, PdirectResult r) {
    p->r.failed++;
    if (p->said++ < 40) say(p, "%s: %s", what, pdirect_result_name(r));
}

// ---- shaders ----

static uint32_t entry_hash(const uint8_t key[32], uint32_t stage, uint32_t color, uint32_t alpha) {   // without the instance rate: pdpack_rate_fits compares it
    uint64_t h;
    memcpy(&h, key, 8);
    h ^= ((uint64_t)color << 32) + stage * 0x9E3779B97F4A7C15ull + alpha * 0xBF58476D1CE4E5B9ull;
    h *= 0x94D049BB133111EBull;
    return (uint32_t)(h >> 40);
}
static int open_pack(Player *p, const uint8_t *pack, uint64_t bytes) {
    if (!pack) return 1;
    const PdpackHeader *h = (const void *)pack;
    if (bytes < sizeof *h || memcmp(h->magic, PDPACK_MAGIC, 8) || sizeof *h + h->count * (uint64_t)sizeof(PdpackEntry) > bytes) return 0;
    p->pack = pack, p->entries = h->count, p->entry = (const void *)(h + 1), p->entry_cap = 1024;
    while (p->entry_cap < p->entries * 2) p->entry_cap *= 2;
    if (!(p->entry_at = calloc(p->entry_cap, 4))) return 0;
    for (uint32_t i = 0; i < p->entries; i++) {
        const PdpackEntry *e = &p->entry[i];
        if ((uint64_t)e->agcsh_off + e->agcsh_size > bytes || e->storage_off + (uint64_t)e->storage_count * sizeof(PdirectNvn2Storage) > bytes) return 0;
        uint32_t k = entry_hash(e->key, e->stage, e->color_format, e->alpha_func) & (p->entry_cap - 1);
        while (p->entry_at[k]) k = (k + 1) & (p->entry_cap - 1);
        p->entry_at[k] = i + 1;
    }
    return 1;
}
static int shader(void *ctx, const PdirectNvn2Prog *prog, int stage, const PdirectNvn2Variant *v, PdirectNvn2Shader *out) {
    Player *p = ctx;
    const CookedProg *c = NULL;
    for (uint32_t i = 0; i < p->head.programs && !c; i++)                // once for each variant only
        if (p->prog[i] && p->prog[i]->p.serial == prog->serial) c = p->prog[i];
    if (!c || !(c->stages >> stage & 1)) return -1;                      // the program does not have this stage
    const uint8_t *key = c->key[stage];
    PdirectNvn2Variant plain = *v;
    plain.cull = 0;
    for (uint32_t cull = v->cull; p->entry_cap; cull = 0) {               // a pack without the one that culls: the plain one will do
        for (uint32_t k = entry_hash(key, (uint32_t)stage, v->color_format, v->alpha_func) & (p->entry_cap - 1); p->entry_at[k]; k = (k + 1) & (p->entry_cap - 1)) {
            const PdpackEntry *e = &p->entry[p->entry_at[k] - 1];
            if (e->stage != (uint32_t)stage || e->color_format != v->color_format || !pdpack_rate_fits(e, v->instance_rate) || e->alpha_func != v->alpha_func || e->cull != cull || memcmp(e->key, key, 32)) continue;
            *out = (PdirectNvn2Shader){.agcsh = p->pack + e->agcsh_off, .size = e->agcsh_size, .constants = c->bytes[stage] ? (const uint8_t *)c + c->at[stage] : NULL, .constant_bytes = c->bytes[stage],
                                       .storage = e->storage_count ? (const void *)(p->pack + e->storage_off) : NULL, .storage_count = e->storage_count, .cs_push_dwords = e->has_reads ? 0 : e->cs_push_dwords,
                                       .cs_uniforms = e->has_reads ? 0 : e->cs_uniforms, .cs_storages = e->cs_storages, .cs_textures = e->cs_textures, .cs_images = e->cs_images};
            return 1;
        }
        if (!cull) break;
    }
    p->r.missing++;
    return p->h.missing && p->h.missing(p->h.ctx, key, stage, &plain, c->stages >> PDIRECT_NVN2_STAGE_TASK & 1, out);
}
static void nvn2_line(void *ctx, const char *line) { say(ctx, "  [nvn2] %s", line); }
// How many bytes of each level of an image are not 0, to tell an empty image from a wrong one.
static void contents(Player *p, const char *what, uint32_t id, const PdirectNvn2Tex *t) {
    char text[300];
    int at = snprintf(text, sizeof text, "  %s %u, %ux%u format 0x%x memory 0x%llx:", what, id, t->d.width, t->d.height, t->d.format, (unsigned long long)t->mem);
    for (uint32_t l = 0; l < t->d.levels || !l; l++) {
        uint32_t format, w, h;
        const uint64_t bytes = pdirect_nvn2_read_image(p->n, t, l, 0, NULL, 0, &format, &w, &h);
        uint8_t *m = bytes ? calloc(1, bytes) : NULL;
        uint64_t set = 0;
        if (!m || !pdirect_nvn2_read_image(p->n, t, l, 0, m, bytes, &format, &w, &h)) { free(m); break; }
        for (uint64_t i = 0; i < bytes; i++) set += m[i] != 0;
        free(m);
        if (at < (int)sizeof text - 24) at += snprintf(text + at, sizeof text - (size_t)at, " %llu", (unsigned long long)set);
    }
    say(p, "%s", text);
}
static void empties(Player *p) {
    static uint8_t done[1 << 17];                                        // the same storage is registered many times
    uint64_t seen = 0, empty = 0;
    memset(done, 0, sizeof done);
    for (uint64_t i = 0; i < p->all_count; i++) {
        const CookedTexReg *g = &p->all[i];
        const uint64_t key = (g->t.mem ^ (uint64_t)(uint32_t)g->t.d.format << 40 ^ (uint64_t)g->t.d.width << 20) * 0x9E3779B97F4A7C15ull >> 44;
        if (done[key >> 3] >> (key & 7) & 1 || g->t.d.width > 4096) continue;
        done[key >> 3] |= (uint8_t)(1u << (key & 7));
        uint32_t format, w, h;
        const uint64_t bytes = pdirect_nvn2_read_image(p->n, &g->t, 0, 0, NULL, 0, &format, &w, &h);
        uint8_t *m = bytes ? malloc(bytes) : NULL;
        if (m && pdirect_nvn2_read_image(p->n, &g->t, 0, 0, m, bytes, &format, &w, &h)) {
            uint64_t k = 0;
            while (k < bytes && !m[k]) k++;
            seen++;
            if (k == bytes)
                empty++, say(p, "  empty: texture %u, %ux%u, %u levels, %u deep, target %d format 0x%x flags 0x%x packaged %u memory 0x%llx", g->index, w, h, g->t.d.levels, g->t.d.depth, g->t.d.target,
                             g->t.d.format, g->t.d.flags, g->t.has_layout, (unsigned long long)g->t.mem);
        }
        free(m);
    }
    say(p, "  %llu of %llu textures with images are empty in their first level and layer", (unsigned long long)empty, (unsigned long long)seen);
}
static void passed(void *ctx, uint32_t submission, const PdirectNvn2OpSetRt *rt, uint32_t draws) {
    Player *p = ctx;
    for (int i = 0; p->h.look && i < 8 && p->h.look[i] && p->r.frames == p->h.pass_frame; i++)
        if (p->look[i].mem) {
            contents(p, "texture", p->h.look[i], &p->look[i]);
            uint32_t format, w, h;
            const uint64_t bytes = p->passes == p->h.look_pass ? pdirect_nvn2_read_image(p->n, &p->look[i], 0, 0, NULL, 0, &format, &w, &h) : 0;
            void *m = bytes ? malloc(bytes) : NULL;
            if (m && pdirect_nvn2_read_image(p->n, &p->look[i], 0, 0, m, bytes, &format, &w, &h)) p->h.pass(p->h.ctx, 900 + (uint32_t)i, 0, format, w, h, m, bytes);
            free(m);
        }
    if (p->h.look && rt->color[0] && p->r.frames == p->h.pass_frame) contents(p, "target of pass", p->passes, rt->color[0]);
    for (int i = 0; i < 9 && p->r.frames == p->h.pass_frame; i++) {
        const PdirectNvn2Tex *t = i < 8 ? rt->color[i] : rt->depth;
        if (!t) continue;
        const int has = i < 8 ? rt->has_cview[i] : rt->has_dview;
        const PdirectNvn2View *v = i < 8 ? &rt->cview[i] : &rt->dview;
        const uint32_t level = has && v->set_levels ? (uint32_t)v->base_level : 0, layer = has && v->set_layers ? (uint32_t)v->min_layer : 0;
        uint32_t format, w, h;
        const uint64_t bytes = pdirect_nvn2_read_image(p->n, t, level, layer, NULL, 0, &format, &w, &h);
        say(p, "pass %u target %d: %ux%u format %u level %u layer %u memory 0x%llx, submission %u, %u draws", p->passes, i, bytes ? w : 0, bytes ? h : 0, bytes ? format : 0, level, layer, (unsigned long long)t->mem, submission, draws);
        void *m = bytes ? malloc(bytes) : NULL;
        if (m && pdirect_nvn2_read_image(p->n, t, level, layer, m, bytes, &format, &w, &h)) p->h.pass(p->h.ctx, p->passes, i, format, w, h, m, bytes);
        free(m);
    }
    p->passes++;
}
enum { SPOT_BYTES = 16384, SPOTS_KEPT = 128 };
static void spot_image(Player *p, const PdirectNvn2Tex *t, PlayerSpot s, uint32_t least) {
    static struct { PlayerSpot at; uint8_t texels[SPOT_BYTES]; } was[SPOTS_KEPT];
    static uint32_t kept;
    static uint8_t now[SPOT_BYTES];
    if (t->d.width < least || !pdirect_nvn2_read_image(p->n, t, s.level, s.layer, NULL, 0, &s.format, &s.width, &s.height) || s.width < least) return;
    s.memory = t->mem;
    for (const uint32_t (*b)[4] = p->h.spots; (*b)[2]; b++, s.spot++) {
        const uint32_t w = s.width < 3840 && p->h.spots_of[0] ? p->h.spots_of[0] : 3840, h = s.width < 3840 && p->h.spots_of[1] ? p->h.spots_of[1] : 2160;
        const uint32_t x1 = ((*b)[0] + (*b)[2] - 1) * s.width / w + 2, y1 = ((*b)[1] + (*b)[3] - 1) * s.height / h + 2;
        s.x = (*b)[0] * s.width / w, s.y = (*b)[1] * s.height / h;
        if (s.x >= s.width || s.y >= s.height) continue;
        s.x -= s.x > 0, s.y -= s.y > 0;
        s.w = (x1 < s.width ? x1 : s.width) - s.x, s.h = (y1 < s.height ? y1 : s.height) - s.y;
        uint64_t bytes = 0;
        for (uint32_t k = 0; k < s.w * s.h; k++) {
            const uint32_t n = bytes + 16 <= SPOT_BYTES ? pdirect_nvn2_read_texel(p->n, t, s.level, s.layer, s.x + k % s.w, s.y + k / s.w, now + bytes) : 0;
            if (!n) { bytes = 0; break; }
            bytes += n, s.texel_bytes = n;
        }
        if (!bytes) continue;
        uint32_t k = 0;
        while (k < kept && (was[k].at.memory != s.memory || was[k].at.level != s.level || was[k].at.layer != s.layer || was[k].at.spot != s.spot || was[k].at.format != s.format || was[k].at.width != s.width)) k++;
        if (!p->h.spots_after && k < kept && !memcmp(was[k].texels, now, bytes)) continue;
        if (k < SPOTS_KEPT) was[k].at = s, memcpy(was[k].texels, now, bytes), kept += k == kept;
        p->h.spot(p->h.ctx, &s, now, bytes);
    }
}
static void spots(Player *p, uint64_t done, const PdirectNvn2OpSetRt *rt, uint64_t program) {
    for (uint32_t i = 0; i < 9; i++) {
        const PdirectNvn2Tex *t = i < 8 ? i < (uint32_t)rt->n ? rt->color[i] : NULL : rt->depth;
        const int has = t && (i < 8 ? rt->has_cview[i] : rt->has_dview);
        const PdirectNvn2View *v = i < 8 ? &rt->cview[i] : &rt->dview;
        if (t) spot_image(p, t, (PlayerSpot){.done = done, .program = program, .target = i, .level = has && v->set_levels ? (uint32_t)v->base_level : 0, .layer = has && v->set_layers ? (uint32_t)v->min_layer : 0}, 800);
    }
}
static void spots_after(Player *p) {                                     // the GPU is idle. program: the number of the picture
    const PdirectNvn2Tex *seen[64];
    uint32_t n = 0;
    for (uint64_t i = 0; i < p->head.textures && n < 64; i++) {
        const PdirectNvn2Tex *t = &p->tex[i];
        uint32_t k = 0;
        if (t->d.width < 1600 || t->d.width > 3840) continue;
        while (k < n && (seen[k]->mem != t->mem || seen[k]->d.format != t->d.format || seen[k]->d.width != t->d.width)) k++;
        if (k < n) continue;
        seen[n++] = t;
        spot_image(p, t, (PlayerSpot){.done = p->r.frames, .program = p->head.first_frame + p->shown}, 1600);
    }
}
static void stepped(void *ctx, uint64_t done, const PdirectNvn2OpSetRt *rt, uint64_t program) {
    Player *p = ctx;
    if (p->h.spots && !p->h.spots_after && p->r.frames == p->h.pass_frame) spots(p, done, rt, program);
    if (!p->h.pixel) return;
    if (p->r.frames != p->h.pass_frame || rt->n < 1 || !rt->color[0] || rt->color[0]->d.width < 1024) return;
    uint32_t now[4] = {0};
    if (!pdirect_nvn2_read_texel(p->n, rt->color[0], 0, 0, (uint32_t)p->h.pixel_x, (uint32_t)p->h.pixel_y, now)) return;
    if (now[0] != p->pixel) say(p, "pixel %d,%d: 0x%08x after draw or dispatch %llu, program %llu, %ux%u", p->h.pixel_x, p->h.pixel_y, now[0], (unsigned long long)done, (unsigned long long)program, rt->color[0]->d.width, rt->color[0]->d.height);
    p->pixel = now[0];
}
static void parallel(void *ctx, void (*work)(void *, uint32_t), void *arg, uint32_t count) { (void)ctx, plat_parallel(work, arg, count); }

// ---- memory ----

static uint32_t pool_from(const Player *p, uint64_t guest) {             // the first that ends after guest
    uint32_t lo = 0, hi = p->pools;
    while (lo < hi) {
        const uint32_t m = (lo + hi) / 2;
        if (p->pool[m].guest + p->pool[m].bytes <= guest) lo = m + 1;
        else hi = m;
    }
    return lo;
}
static int back(Player *p, Pool *q) {
    PdirectResult r = pdirect_mem_alloc(p->d, PDIRECT_HEAP_MAIN, q->bytes, 65536, &q->mem);
    if (r) return failed(p, "memory for a pool", r), 0;
    memset(q->mem.cpu, 0, q->bytes), pdirect_mem_flush(&q->mem);
    r = pdirect_nvn2_map(p->n, q->guest, q->bytes, q->mem.cpu, q->mem.gpu, q->gpu_only);
    if (r) return failed(p, "mapping a pool", r), 0;
    return 1;
}
static void pool(Player *p, const CookedPool *c) {
    if (p->pools == p->pool_cap) {
        const uint32_t cap = p->pool_cap ? p->pool_cap * 2 : 1024;
        Pool *q = realloc(p->pool, cap * sizeof *q);
        if (!q) return failed(p, "pool table", PDIRECT_ERR_MEMORY);
        p->pool = q, p->pool_cap = cap;
    }
    const uint32_t at = pool_from(p, c->guest);
    if (at < p->pools && p->pool[at].guest == c->guest && p->pool[at].bytes == c->bytes) return;   // made inside a frame, and this is another round
    memmove(p->pool + at + 1, p->pool + at, (p->pools - at) * sizeof *p->pool);
    p->pool[at] = (Pool){.guest = c->guest, .bytes = c->bytes, .gpu_only = (c->flags & POOL_GPU_ONLY) != 0};
    p->pools++;
    if (!(c->flags & POOL_LAZY)) back(p, &p->pool[at]);
}
static void idle(Player *p) {                                            // the game would have waited for its own fence here
    if (!p->busy) return;
    const uint64_t t = p->h.now();
    const PdirectResult r = pdirect_nvn2_finish(p->n);
    if (r) failed(p, "waiting for the GPU", r);
    p->busy = 0, p->r.wait_ns += p->h.now() - t;
}
static void memory(Player *p, uint64_t guest, uint64_t bytes, const uint8_t *from) {   // from NULL: zeros
    if (!p->h.overlap) idle(p);
    const uint64_t t = p->h.now(), end = guest + bytes;
    for (uint32_t i = pool_from(p, guest); i < p->pools && p->pool[i].guest < end; i++) {
        Pool *q = &p->pool[i];
        if (!q->mem.cpu && !back(p, q)) return;
        const uint64_t a = guest > q->guest ? guest : q->guest, b = end < q->guest + q->bytes ? end : q->guest + q->bytes;
        const PdirectMem m = {q->mem.cpu + (a - q->guest), q->mem.gpu + (a - q->guest), b - a};
        if (from) memcpy(m.cpu, from + (a - guest), b - a);
        else memset(m.cpu, 0, b - a);
        pdirect_mem_flush(&m);
        pdirect_nvn2_guest_written(p->n, a, b - a);
    }
    p->r.memory_ns += p->h.now() - t;
}
uint64_t player_guest(Player *p, uint64_t guest, void *to, uint64_t bytes) {
    const uint64_t end = guest + bytes;
    uint64_t n = 0;
    idle(p), memset(to, 0, bytes);
    for (uint32_t i = pool_from(p, guest); i < p->pools && p->pool[i].guest < end; i++) {
        const Pool *q = &p->pool[i];
        const uint64_t a = guest > q->guest ? guest : q->guest, b = end < q->guest + q->bytes ? end : q->guest + q->bytes;
        if (q->mem.cpu && b > a) memcpy((uint8_t *)to + (a - guest), q->mem.cpu + (a - q->guest), b - a), n += b - a;
    }
    return n;
}

// ---- records ----

static void fix(void *ctx, uint8_t *at, int program) {
    const Player *p = ctx;
    uint64_t v;
    memcpy(&v, at, 8);
    if (v) v = program ? v <= p->head.programs && p->prog[v - 1] ? (uint64_t)(uintptr_t)&p->prog[v - 1]->p : 0 : v <= p->head.textures ? (uint64_t)(uintptr_t)&p->tex[v - 1] : 0;
    memcpy(at, &v, 8);
}
static int present(Player *p, const PdirectNvn2Tex *t) {
    if (p->h.present) {
        const PdirectResult r = pdirect_nvn2_present(p->n, t);
        if (r) return failed(p, "present", r), 0;
        p->busy = 1;
    }
    if (p->h.image) {
        uint32_t format, w, h;
        idle(p);
        const uint64_t bytes = pdirect_nvn2_read_image(p->n, t, 0, 0, NULL, 0, &format, &w, &h);
        void *m = bytes ? malloc(bytes) : NULL;
        if (m && pdirect_nvn2_read_image(p->n, t, 0, 0, m, bytes, &format, &w, &h)) p->h.image(p->h.ctx, p->head.first_frame + p->shown, format, w, h, m);
        free(m);
    }
    if (p->h.spots && p->h.spots_after) idle(p), spots_after(p);
    p->shown++;
    return 1;
}
static int run(Player *p, const CookedRecord *c, uint8_t *a) {           // 0: stop
    PdirectResult r = PDIRECT_OK;
    switch (c->type) {
    case COOKED_POOL: pool(p, (const void *)a); break;
    case COOKED_MEM: { const CookedRange *m = (const void *)a; memory(p, m->guest, m->bytes, a + sizeof *m); break; }
    case COOKED_ZERO: { const CookedRange *m = (const void *)a; memory(p, m->guest, m->bytes, NULL); break; }
    case COOKED_VIRTUAL: {
        const CookedVirtual *v = (const void *)a;
        for (uint64_t i = 0; i < c->bytes / sizeof *v && !r; i++) r = pdirect_nvn2_map_virtual(p->n, v[i].guest, v[i].physical, v[i].bytes);
        break;
    }
    case COOKED_TEXREG: {
        const CookedTexReg *t = (const void *)a;
        if (p->h.empties) {
            CookedTexReg *all = realloc(p->all, (size_t)(p->all_count * sizeof *t + c->bytes));
            if (all) p->all = all, memcpy(all + p->all_count, t, c->bytes / sizeof *t * sizeof *t), p->all_count += c->bytes / sizeof *t;
        }
        for (uint64_t i = 0; p->h.look && i < c->bytes / sizeof *t; i++)
            for (int k = 0; k < 8 && p->h.look[k]; k++)
                if (t[i].index == p->h.look[k]) p->look[k] = t[i].t;
        for (uint64_t i = 0; i < c->bytes / sizeof *t && !r; i++) r = pdirect_nvn2_texture_register(p->n, t[i].index, &t[i].t, t[i].has_view ? &t[i].v : NULL);
        break;
    }
    case COOKED_SAMPREG: { const CookedSampReg *s = (const void *)a; r = pdirect_nvn2_sampler_register(p->n, s->index, &s->p); break; }
    case COOKED_TEXREL: pdirect_nvn2_texture_release(p->n, (const void *)a); break;
    case COOKED_WTEX: { const CookedTexels *t = (const void *)a; r = pdirect_nvn2_write_texels(p->n, &t->t, t->has_view ? &t->v : NULL, &t->r, a + sizeof *t, t->row, t->image); break; }
    case COOKED_WIMG: { const CookedTexels *t = (const void *)a; r = pdirect_nvn2_write_image(p->n, &t->t, (uint8_t)t->format, t->level, t->layer, t->layers, a + sizeof *t, t->bytes); break; }
    case COOKED_PAGE: { const CookedPage *g = (const void *)a; r = pdirect_nvn2_page_texels(p->n, g->physical, g->sub, (uint8_t)g->format, a + sizeof *g); break; }
    case COOKED_FLAT: {
        static uint64_t rows[8192];
        const CookedPage *g = (const void *)a;
        for (uint32_t i = 0; i < 4096; i++) memcpy(rows + i * 2, a + sizeof *g, 16);
        r = pdirect_nvn2_page_texels(p->n, g->physical, g->sub, (uint8_t)g->format, rows);
        break;
    }
    case COOKED_WRITTEN: { const CookedRange *m = (const void *)a; pdirect_nvn2_guest_written(p->n, m->guest, m->bytes); break; }
    case COOKED_TEX: case COOKED_PROG: break;                            // looked at when they were read
    case COOKED_SUBMIT: {
        const CookedSubmit *s = (const void *)a;
        const uint64_t *size = (const void *)(s + 1);
        const void *log[64];
        uint8_t *at = a + sizeof *s + s->logs * 8ull;
        if (s->logs > 64) return failed(p, "a submission of too many logs", PDIRECT_ERR_ARGUMENT), 0;
        for (uint32_t i = 0; i < s->logs; i++) log[i] = at, at += size[i];
        const int trace = p->r.submits < p->h.trace;
        if (trace) say(p, "  submission %llu: %u logs", (unsigned long long)p->r.submits, s->logs);
        r = pdirect_nvn2_submit(p->n, log, s->logs, NULL);
        p->r.submits++, p->busy = 1;
        if (trace) {
            PdirectNvn2Stats t;
            pdirect_nvn2_stats(p->n, &t);
            say(p, "    recorded: %s, %llu draws, %llu dispatches, %llu images, %llu uploads", pdirect_result_name(r), (unsigned long long)t.draws, (unsigned long long)t.dispatches, (unsigned long long)t.images, (unsigned long long)t.uploads);
            idle(p);
            say(p, "    done after %.1f ms", (double)p->r.wait_ns / 1e6);
        }
        if (r) return failed(p, "submit", r), 0;
        break;
    }
    case COOKED_PRESENT: return present(p, (const void *)a);
    default: break;
    }
    if (r) failed(p, (const char *const[]){"end", "pool", "mem", "zero", "virtual", "texture", "sampler", "release", "texels", "image", "page", "flat page", "written", "tex", "prog"}[c->type < 15 ? c->type : 0], r);
    return 1;
}
static uint64_t padded(uint64_t n) { return (n + 15) & ~15ull; }
static int look(Player *p, const CookedRecord *c, uint8_t *a) {          // once, when it is read: what the logs point to
    if (c->type == COOKED_TEX) {
        const CookedTex *t = (const void *)a;
        if (t->index < p->head.textures) p->tex[t->index] = t->t;
    } else if (c->type == COOKED_PROG) {
        const CookedProg *g = (const void *)a;
        if (g->index >= p->head.programs || p->prog[g->index]) return 1;
        if (!(p->prog[g->index] = malloc(c->bytes))) return 0;
        memcpy(p->prog[g->index], a, c->bytes);
    } else if (c->type == COOKED_SUBMIT) {
        const CookedSubmit *s = (const void *)a;
        const uint64_t *size = (const void *)(s + 1);
        uint8_t *at = a + sizeof *s + s->logs * 8ull;
        for (uint32_t i = 0; i < s->logs; i++) {
            cooked_pointers(at, size[i], fix, p);
            for (uint64_t o = 0; p->h.no_mesh && o + sizeof(PdirectNvn2OpHdr) <= size[i];) {
                const PdirectNvn2OpHdr *h = (const void *)(at + o);
                if (h->op == PDIRECT_NVN2_OP_END || h->size < sizeof *h) break;
                if (h->op == PDIRECT_NVN2_OP_DRAW_MESH) ((PdirectNvn2OpDrawMesh *)(void *)(at + o + sizeof *h))->count = 0, p->r.left_out++;
                o += (h->size + 7u) & ~7u;
            }
            at += size[i];
        }
    }
    return 1;
}
enum { AHEAD = 8 << 20 };                                               // most records are small
static int read_all(Player *p, void *to, uint64_t bytes) {
    uint8_t *out = to;
    while (bytes) {
        if (p->ahead_at == p->ahead_end) {
            if (bytes >= AHEAD) return p->h.read(p->h.ctx, out, bytes) == (int64_t)bytes;
            const int64_t n = p->h.read(p->h.ctx, p->ahead, AHEAD);
            if (n <= 0) return 0;
            p->ahead_at = 0, p->ahead_end = (uint64_t)n;
        }
        const uint64_t n = bytes < p->ahead_end - p->ahead_at ? bytes : p->ahead_end - p->ahead_at;
        memcpy(out, p->ahead + p->ahead_at, n);
        out += n, bytes -= n, p->ahead_at += n;
    }
    return 1;
}

enum { SPANS = 2048 };
static void timed(void *ctx, const PdirectNvn2Span *s, uint32_t count) {
    Player *p = ctx;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t k = 0;
        while (k < p->spans && (p->span[k].s.kind != s[i].kind || p->span[k].s.w != s[i].w || p->span[k].s.h != s[i].h || p->span[k].s.id != s[i].id)) k++;
        if (k == p->spans) {
            if (k == SPANS) { p->r.failed++; return; }
            p->span[p->spans++].s = s[i], p->span[k].s.ns = p->span[k].n = 0;
        }
        p->span[k].s.ns += s[i].ns, p->span[k].n++;
    }
}
void player_spans(Player *p) {
    static const char *const NAME[] = {"?", "other", "pass", "compute", "clear"};
    double sum[5] = {0}, all = 0;
    const double frames = p->span_frames ? (double)p->span_frames : 1;
    for (uint32_t i = 0; i < p->spans; i++) {
        const PdirectNvn2Span *s = &p->span[i].s;
        sum[s->kind] += (double)s->ns / 1e6 / frames, all += (double)s->ns / 1e6 / frames;
        const CookedProg *c = NULL;                                      // named by the start of its key, if the span is of one program
        for (uint32_t k = 0; k < p->head.programs && !c && (s->kind == PDIRECT_NVN2_SPAN_COMPUTE || (s->kind == PDIRECT_NVN2_SPAN_PASS && p->h.spans > 1)); k++)
            if (p->prog[k] && p->prog[k]->p.serial == s->id) c = p->prog[k];
        const int stage = !c ? 0 : c->stages >> PDIRECT_NVN2_STAGE_CS & 1 ? PDIRECT_NVN2_STAGE_CS : c->stages >> PDIRECT_NVN2_STAGE_FS & 1 ? PDIRECT_NVN2_STAGE_FS : c->stages >> PDIRECT_NVN2_STAGE_MESH & 1 ? PDIRECT_NVN2_STAGE_MESH : PDIRECT_NVN2_STAGE_VS;
        char key[17] = "";
        for (int k = 0; c && k < 8; k++) snprintf(key + 2 * k, 3, "%02x", c->key[stage][k]);
        say(p, "span %s %ux%u %llx %.4f ms %.2f %s", NAME[s->kind], s->w, s->h, (unsigned long long)s->id, (double)s->ns / 1e6 / frames, (double)p->span[i].n / frames, key);
    }
    say(p, "spans: all %.3f ms a frame: passes %.3f, compute %.3f, clears %.3f, other %.3f", all, sum[2], sum[3], sum[4], sum[1]);
}

PdirectConfig player_config(uint32_t flags) {
    return (PdirectConfig){.flags = flags, .frames = 2, .frame_dwords = 1u << 20, .frame_table_bytes = 32u << 20, .low_bytes = 256u << 20, .slab_bytes = 64u << 20, .sparse_bytes = 32ull << 30,
                           .scratch_wave_bytes = 16u << 10, .scratch_waves = 512};
}

Player *player_open(PdirectDevice *d, const PlayerHost *h, const void *pack, uint64_t pack_bytes) {
    Player *p = calloc(1, sizeof *p);
    const uint64_t start = h->now();
    uint64_t cap = 0, at = sizeof p->head;
    uint8_t *a = NULL;
    if (!p) return NULL;
    p->d = d, p->h = *h;
    if (!(p->ahead = malloc(AHEAD)) || (h->spans && !(p->span = calloc(SPANS, sizeof *p->span)))) goto bad;
    if (!open_pack(p, pack, pack_bytes)) { say(p, "the shader pack is damaged"); goto bad; }
    if (!read_all(p, &p->head, sizeof p->head) || p->head.magic != COOKED_MAGIC) { say(p, "not a cooked capture"); goto bad; }
    p->tex = calloc(p->head.textures + 1, sizeof *p->tex), p->prog = calloc(p->head.programs + 1, sizeof *p->prog), p->frame_at = calloc(p->head.frames + 2, 8);
    const PdirectNvn2Host nh = {.ctx = p, .shader = shader, .log = nvn2_line, .parallel = parallel, .passed = h->pass ? passed : NULL, .stepped = h->pixel || h->spots ? stepped : NULL, .timed = timed};
    const PdirectResult r = pdirect_nvn2_open(d, &(PdirectNvn2Config){.textures = 262144, .samplers = 4096, .parts = 16, .depth_minus_w = p->head.minus_w != 0, .no_htile = h->no_htile != 0, .time_spans = (uint8_t)h->spans, .keep_l2 = h->keep_l2 != 0, .cull = h->cull != 0, .rbplus = h->rbplus != 0, .gpu_upload = !!(h->like_game & 3), .copy_uniforms = !!(h->like_game & 17), .astc_bc1 = !!(h->like_game & 5), .drop_pages = !!(h->like_game & 9), .write_back = !!(h->like_game & 32), .step = h->step, .step_from = h->step_from}, &nh, &p->n);
    if (r || !p->tex || !p->prog || !p->frame_at) { say(p, "opening the adapter: %s (%s)", pdirect_result_name(r), d->error); goto bad; }
    while (at < p->head.loop_at) {                                       // what the game had before the first frame
        CookedRecord c;
        if (!read_all(p, &c, sizeof c)) { say(p, "the file ends at %llu", (unsigned long long)at); goto bad; }
        const uint64_t n = padded(c.bytes);
        if (n > cap) {
            free(a), cap = n < 8 << 20 ? 8 << 20 : n;
            if (!(a = malloc(cap))) { say(p, "no memory for a record of %llu bytes", (unsigned long long)n); goto bad; }
        }
        if (!read_all(p, a, n)) { say(p, "the file ends in a record at %llu", (unsigned long long)at); goto bad; }
        at += sizeof c + n;
        if (!look(p, &c, a) || !run(p, &c, a)) goto bad;
    }
    free(a), a = NULL;
    const uint64_t rest = p->head.bytes - p->head.loop_at;
    if (pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, rest, 65536, &p->loop) || !read_all(p, p->loop.cpu, rest)) { say(p, "no memory for %llu MiB of frames, or the file ends", (unsigned long long)(rest >> 20)); goto bad; }
    p->frame_at[0] = 0;
    for (uint64_t o = 0; o < rest;) {
        const CookedRecord *c = (const void *)(p->loop.cpu + o);
        if (o + sizeof *c + padded(c->bytes) > rest || !look(p, c, p->loop.cpu + o + sizeof *c)) { say(p, "a damaged record"); goto bad; }
        o += sizeof *c + padded(c->bytes);
        if (c->type == COOKED_FRAME && p->frames < p->head.frames) p->frame_at[++p->frames] = o;
    }
    free(p->ahead), p->ahead = NULL;
    p->r.load_ns = h->now() - start;
    return p;
bad:
    free(a);
    player_close(p);
    return NULL;
}

int player_play(Player *p, uint32_t from, uint32_t frames) {
    PdirectNvn2Stats was;
    pdirect_nvn2_stats(p->n, &was);
    p->r.memory_ns = p->r.wait_ns = 0, p->shown = from, p->spans = 0, p->span_frames = 0;
    const uint64_t start = p->h.now();
    int ok = 1;
    for (uint32_t f = from; ok && f < from + frames && f < p->frames; f++) {
        for (uint64_t o = p->frame_at[f]; ok && o < p->frame_at[f + 1];) {
            const CookedRecord *c = (const void *)(p->loop.cpu + o);
            ok = run(p, c, p->loop.cpu + o + sizeof *c);
            o += sizeof *c + padded(c->bytes);
        }
        if (p->h.empties) empties(p);
        p->r.frames++, p->span_frames++;
    }
    idle(p);
    pdirect_nvn2_stats(p->n, &p->r.stats);
    p->r.frame_ns = p->h.now() - start, p->r.record_ns = p->r.stats.record_ns - was.record_ns, p->r.gpu_ns = p->r.stats.gpu_ns - was.gpu_ns, p->r.gpu_span_ns = p->r.stats.gpu_span_ns - was.gpu_span_ns, p->r.draws = p->r.stats.draws - was.draws;
    return ok;
}
void player_steps(Player *p, uint32_t every, uint64_t from, uint64_t until, int how) {
    PdirectNvn2Stats s;
    pdirect_nvn2_stats(p->n, &s);
    const uint64_t done = s.draws + s.dispatches;
    pdirect_nvn2_set_steps(p->n, every, done + from, until ? done + until : 0, how);
}
void player_no_images(Player *p) { p->h.image = NULL; }
uint32_t player_frames(const Player *p) { return p->frames; }
void player_result(Player *p, PlayerResult *out) { pdirect_nvn2_stats(p->n, &p->r.stats), *out = p->r; }
void player_close(Player *p) {
    if (!p) return;
    const PdirectFence last = {p->d->submitted};
    if (p->n) pdirect_nvn2_close(p->n);
    for (uint32_t i = 0; i < p->pools; i++)
        if (p->pool[i].mem.size) pdirect_mem_retire(p->d, &p->pool[i].mem, last);
    if (p->loop.size) pdirect_mem_retire(p->d, &p->loop, last);
    pdirect_mem_poll(p->d);
    for (uint32_t i = 0; p->prog && i < p->head.programs; i++) free(p->prog[i]);
    free(p->pool), free(p->tex), free(p->prog), free(p->frame_at), free(p->entry_at), free(p->ahead), free(p->all), free(p->span), free(p);
}

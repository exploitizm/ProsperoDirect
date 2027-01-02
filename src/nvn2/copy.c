// Copies between buffers and textures, and the way back of what the GPU wrote into textures that the CPU reads.
// One small compute shader each (shaders/copy.inc) moves elements as integers: a texel, or a block of a compressed format.
#include <stdlib.h>
#include <string.h>

#include "internal.h"
#include "copy_b2t.cs.h"
#include "copy_t2b.cs.h"
#include "copy_t2t.cs.h"

enum { T2B, B2T, T2T, GO_DWORDS = 256, GO_TABLES = 192 };
typedef struct { uint32_t level, slice, slices, x, y, w, h; } Part;      // in texels

static uint32_t least1(uint32_t v) { return v ? v : 1; }
static int part_of(const PdirectNvn2Tex *t, const PdirectNvn2View *v, int has_view, const PdirectNvn2CopyRegion *r, Part *p) {
    if (!t || r->xoffset < 0 || r->yoffset < 0 || r->zoffset < 0) return 0;
    p->level = has_view && v->set_levels ? v->base_level : 0;
    p->slice = (has_view && v->set_layers ? v->min_layer : 0) + (uint32_t)r->zoffset, p->slices = r->depth > 0 ? (uint32_t)r->depth : 1;
    const uint32_t w = least1((uint32_t)t->d.width >> p->level), h = least1((uint32_t)t->d.height >> p->level);
    p->x = (uint32_t)r->xoffset, p->y = (uint32_t)r->yoffset;
    if (p->x >= w || p->y >= h) return 0;
    p->w = r->width > 0 ? (uint32_t)r->width : w - p->x, p->h = r->height > 0 ? (uint32_t)r->height : h - p->y;
    return p->x + p->w <= w && p->y + p->h <= h;
}
static int refused(PdirectNvn2 *n, uint32_t op, const char *why, const PdirectNvn2Tex *a, const PdirectNvn2Tex *b) {
    n->st.skipped_ops++;
    nvn2_log_once(n, 0x9000000 + ((uint64_t)op << 16) + (a ? (uint32_t)a->d.format : 0u), "copy (op %u) left out: %s; format 0x%x %d x %d x %d levels %d flags 0x%x, to 0x%x %d x %d x %d flags 0x%x", op, why,
                  a ? (unsigned)a->d.format : 0u, a ? (int)a->d.width : 0, a ? (int)a->d.height : 0, a ? (int)a->d.depth : 0, a ? (int)a->d.levels : 0, a ? (unsigned)a->d.flags : 0u,
                  b ? (unsigned)b->d.format : 0u, b ? (int)b->d.width : 0, b ? (int)b->d.height : 0, b ? (int)b->d.depth : 0, b ? (unsigned)b->d.flags : 0u);
    return 0;
}
static int in_image(const Image *im, const Part *p) { return p->level < im->key.levels && p->slice + p->slices <= (im->key.type ? least1(im->key.d >> p->level) : im->key.d); }
// at: where element x, y of the level lies in what t describes
static int view_of(uint32_t t[8], const Image *im, uint32_t level, uint32_t slice, uint32_t x, uint32_t y, uint32_t at[2]) {
    if (!pdirect_mip_desc(t, &im->s, im->gpu, level, slice, at)) return 0;
    at[0] += x, at[1] += y;
    return 1;
}
// from and to: x, y in elements; pitch: elements from row to row in the buffer
static int go(PdirectNvn2 *n, int i, const uint32_t desc[16], const uint32_t from[2], const uint32_t to[2], uint32_t w, uint32_t h, uint32_t pitch) {
    static const struct { const void *code; size_t size; } SHADER[3] = {
        {SH_COPY_T2B_CS, sizeof SH_COPY_T2B_CS}, {SH_COPY_B2T_CS, sizeof SH_COPY_B2T_CS}, {SH_COPY_T2T_CS, sizeof SH_COPY_T2T_CS}};
    if (!n->copy[i].ok) {
        if (pdirect_shader_load(n->d, SHADER[i].code, SHADER[i].size, &n->copy[i].code) || pdirect_compute_pack(n->d, &n->copy[i].code, &n->copy[i].p)) return 0;
        n->copy[i].ok = 1;
    }
    if (!nvn2_room(n, GO_DWORDS, GO_TABLES)) return 0;
    uint64_t gpu;
    void *table = nvn2_table(n, 64, 64, &gpu);
    if (!table) return 0;
    memcpy(table, desc, 64);
    pdirect_bind_pipeline(n->c, &n->copy[i].p);
    n->bound_pipe = NULL, n->bound[PDIRECT_STAGE_CS] = NULL;
    pdirect_set_user(n->c, PDIRECT_STAGE_CS, PDIRECT_US_TABLE_RES, (const uint32_t[]){(uint32_t)gpu}, 1);
    pdirect_set_push(n->c, PDIRECT_STAGE_CS, (const uint32_t[9]){from[0], from[1], 0, to[0], to[1], 0, w, h, pitch}, 9);
    pdirect_dispatch(n->c, (w + 7) / 8, (h + 7) / 8, 1);
    return n->worked = 1;
}

int nvn2_copy_rows(PdirectNvn2 *n, Image *im, uint32_t level, uint32_t slice, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint64_t gpu) {
    const uint32_t unit = 1u << im->key.block, bw = (w + unit - 1) / unit, bh = (h + unit - 1) / unit;
    uint32_t desc[16] = {0}, at[2];
    if (x % unit || y % unit || !pdirect_texel_buffer_desc(desc, gpu, im->bytes, bw * bh) || !view_of(desc + 8, im, level, slice, x / unit, y / unit, at)) return 0;
    return go(n, B2T, desc, (const uint32_t[2]){0}, at, bw, bh, bw);
}
// Rows for one slice of an image, through memory that goes back when the GPU has read it.
static int put(PdirectNvn2 *n, Image *im, const Part *to, uint32_t slice, const uint8_t *rows, uint32_t pitch) {
    const uint32_t unit = 1u << im->key.block, row = (to->w + unit - 1) / unit * im->bytes, h = (to->h + unit - 1) / unit;
    uint64_t gpu;
    if (!nvn2_room(n, GO_DWORDS, GO_TABLES)) return 0;                   // first: what lies on the stage goes with the part being recorded
    uint8_t *in = nvn2_stage(n, (uint64_t)row * h, &gpu);
    if (!in) return 0;
    for (uint32_t y = 0; y < h; y++) memcpy(in + (uint64_t)y * row, rows + (uint64_t)y * pitch, row);
    nvn2_flush(n, &(PdirectMem){in, gpu, (uint64_t)row * h});
    return nvn2_copy_rows(n, im, to->level, slice, to->x, to->y, to->w, to->h, gpu);
}
// ASTC blocks for one slice, which join the batch (recode.c). from: rows in memory, or NULL for t's storage at s
static int put_astc(PdirectNvn2 *n, Image *im, const Part *to, uint32_t slice, const PdirectNvn2Tex *t, const PdirectNvn2FormatMap *f, const uint8_t *from, uint64_t pitch, const Part *s, uint32_t from_slice) {
    const Block b = nvn2_block(t->d.format);
    const uint32_t row = (to->w + b.bw - 1) / b.bw * 16, h = (to->h + b.bh - 1) / b.bh;
    uint64_t gpu;
    uint8_t *in = nvn2_stage(n, (uint64_t)row * h, &gpu);
    if (!in) return 0;
    if (!from) { if (!nvn2_blocks(n, t, s->level, from_slice, s->x, s->y, s->w, s->h, in, 0)) return 0; }
    else for (uint32_t y = 0; y < h; y++) memcpy(in + (uint64_t)y * row, from + y * pitch, row);
    nvn2_flush(n, &(PdirectMem){in, gpu, (uint64_t)row * h});
    return nvn2_recode(n, im, to->level, slice, to->x, to->y, to->w, to->h, &b, f->is_srgb, gpu);
}

void nvn2_copy_buffer_image(PdirectNvn2 *n, const PdirectNvn2OpCopyB2t *c, int to_image) {
    const uint32_t op = to_image ? PDIRECT_NVN2_OP_COPY_B2T : PDIRECT_NVN2_OP_COPY_T2B;
    Part p;
    if (!part_of(c->tex, &c->view, c->has_view, &c->r, &p)) { refused(n, op, "the region", c->tex, NULL); return; }
    Image *im = nvn2_image(n, c->tex);
    const Block b = nvn2_block(c->tex->d.format);
    if (!im || !in_image(im, &p) || !b.bytes || p.x % b.bw || p.y % b.bh) { refused(n, op, "no such part of an image", c->tex, NULL); return; }
    const uint32_t bw = (p.w + b.bw - 1) / b.bw, bh = (p.h + b.bh - 1) / b.bh, unit = 1u << im->key.block;
    const uint64_t pitch = n->s->copy_stride > 0 ? (uint64_t)n->s->copy_stride : (uint64_t)bw * b.bytes, step = pitch * bh;
    const int same = b.bytes == im->bytes && b.bw == unit && b.bh == unit;
    PdirectNvn2FormatMap f;
    if (to_image && pdirect_nvn2_format_map(c->tex->d.format, &f) && nvn2_recodes(n, im, &f)) {
        uint32_t z = 0;
        for (; z < p.slices; z++) {
            const uint8_t *in = nvn2_cpu(&n->mem, c->src + z * step, pitch * (bh - 1) + (uint64_t)bw * b.bytes);
            if (!in || !put_astc(n, im, &p, p.slice + z, c->tex, &f, in, pitch, NULL, 0)) break;
        }
        if (z == p.slices) { nvn2_image_gpu_wrote(n, im); return; }
    }
    nvn2_recode_flush(n);
    nvn2_barrier(n);
    for (uint32_t z = 0; z < p.slices; z++) {
        const uint64_t at = c->src + z * step, size = pitch * (bh - 1) + (uint64_t)bw * b.bytes;
        uint64_t left, gpu = nvn2_gpu(n, at, size, &left);
        uint32_t xy[2], desc[16] = {0}, *image = desc + (to_image ? 8 : 0), *buffer = desc + (to_image ? 0 : 8);
        if (!same && to_image) {                                         // ASTC and three channels need the CPU
            uint32_t row = (uint32_t)pitch;
            const uint8_t *in = nvn2_cpu(&n->mem, at, size), *tight = in;
            uint8_t *rows = in && pitch != (uint64_t)bw * b.bytes ? nvn2_scratch(n, 1, (uint64_t)bw * b.bytes * bh) : NULL;
            if (rows) {
                for (uint32_t y = 0; y < bh; y++) memcpy(rows + (uint64_t)y * bw * b.bytes, in + y * pitch, (uint64_t)bw * b.bytes);
                tight = rows, row = bw * b.bytes;
            }
            const uint8_t *out = tight ? nvn2_rows(n, c->tex, im, p.level, p.slice + z, p.x, p.y, p.w, p.h, tight, &row) : NULL;
            if (!out || !put(n, im, &p, p.slice + z, out, row)) { refused(n, op, "its rows cannot be converted", c->tex, NULL); return; }
            continue;
        }
        if (!same || !gpu || left < size || pitch % b.bytes || !pdirect_texel_buffer_desc(buffer, gpu, b.bytes, (uint32_t)(size / b.bytes)) || !view_of(image, im, p.level, p.slice + z, p.x / unit, p.y / unit, xy)) {
            refused(n, op, !same ? "the image is of another format" : !gpu || left < size ? "the buffer" : "no view", c->tex, NULL);
            return;
        }
        const uint32_t none[2] = {0};
        if (!go(n, to_image ? B2T : T2B, desc, to_image ? none : xy, to_image ? xy : none, bw, bh, (uint32_t)(pitch / b.bytes))) { refused(n, op, "no room", c->tex, NULL); return; }
        if (!to_image) nvn2_gpu_writes(n, at, size);
        if (!to_image && n->host.guest_written) n->host.guest_written(n->host.ctx, at, size);
    }
    if (to_image) nvn2_image_gpu_wrote(n, im);
    nvn2_barrier(n);
}

void nvn2_copy_images(PdirectNvn2 *n, const PdirectNvn2OpCopyT2t *c) {
    const uint32_t op = PDIRECT_NVN2_OP_COPY_T2T;
    Part s, d;
    if (!part_of(c->src, &c->sv, c->has_sv, &c->sr, &s) || !part_of(c->dst, &c->dv, c->has_dv, &c->dr, &d)) { refused(n, op, "the region", c->src, c->dst); return; }
    Image *to = nvn2_image(n, c->dst), *from = nvn2_find_image(n, c->src);
    if (!to || !in_image(to, &d)) { refused(n, op, "no such part of an image", c->src, c->dst); return; }
    if (s.w != d.w || s.h != d.h || s.slices != d.slices) { refused(n, op, "it scales", c->src, c->dst); return; }
    // Texels that only the CPU wrote come from the game's memory, just this part: some games stream through textures that nothing draws with.
    PdirectNvn2FormatMap f;
    const int known = pdirect_nvn2_format_map(c->src->d.format, &f), mirrored = from ? from->mirrored : known && nvn2_is_mirrored(n, c->src, &f);
    uint32_t seen = from ? from->seen_write : 0;
    const int theirs = mirrored && (!from || nvn2_written_since(&n->mem, c->src->mem, c->src->L.size, &seen));
    if (theirs && known && nvn2_recodes(n, to, &f)) {
        uint32_t z = 0;
        if (n->host.guest_read) n->host.guest_read(n->host.ctx, c->src->mem, c->src->L.size);
        while (z < s.slices && put_astc(n, to, &d, d.slice + z, c->src, &f, NULL, 0, &s, s.slice + z)) z++;
        if (z == s.slices) { nvn2_image_gpu_wrote(n, to); return; }
    }
    nvn2_recode_flush(n);
    nvn2_barrier(n);
    if (theirs) {
        uint32_t z = 0;
        for (; z < s.slices; z++) {
            uint32_t pitch = 0;
            const uint8_t *rows = nvn2_rows(n, c->src, to, s.level, s.slice + z, s.x, s.y, s.w, s.h, NULL, &pitch);
            if (!rows || !put(n, to, &d, d.slice + z, rows, pitch)) break;
        }
        if (z == s.slices) { nvn2_image_gpu_wrote(n, to), nvn2_barrier(n); return; }
    }
    from = nvn2_image(n, c->src);
    if (n->jobs) nvn2_recode_flush(n);
    const uint32_t unit = 1u << to->key.block;
    if (!from || !in_image(from, &s) || from->bytes != to->bytes || from->key.block != to->key.block) { refused(n, op, "the images are too different", c->src, c->dst); return; }
    for (uint32_t z = 0; z < s.slices; z++) {
        uint32_t desc[16], a[2], b[2];
        if (!view_of(desc, from, s.level, s.slice + z, s.x / unit, s.y / unit, a) || !view_of(desc + 8, to, d.level, d.slice + z, d.x / unit, d.y / unit, b) ||
            !go(n, T2T, desc, a, b, (s.w + unit - 1) / unit, (s.h + unit - 1) / unit, 0)) { refused(n, op, "no view or no room", c->src, c->dst); return; }
    }
    nvn2_image_gpu_wrote(n, to);
    nvn2_barrier(n);
}

void nvn2_write_back(PdirectNvn2 *n) {
    if (n->backs) nvn2_barrier(n);
    for (uint32_t i = 0; i < n->backs; i++) {
        Image *im = n->back[i];
        const PdirectNvn2Tex *t = &im->tex;
        const Block b = nvn2_block(t->d.format);
        const uint32_t pitch = nvn2_linear_stride(&t->d), w = im->key.w, h = im->key.h;
        uint32_t desc[16] = {0}, at[2];
        uint64_t left, size = (uint64_t)pitch * (h - 1) + (uint64_t)w * b.bytes, gpu = nvn2_gpu(n, t->mem, size, &left);
        im->back = 0;
        nvn2_wrote(&n->mem, t->mem, size);
        if (n->error) continue;
        if (!gpu || left < size || b.bw != 1 || b.bytes != im->bytes || pitch % b.bytes || !view_of(desc, im, 0, 0, 0, 0, at) || !pdirect_texel_buffer_desc(desc + 8, gpu, b.bytes, (uint32_t)(size / b.bytes)) ||
            !go(n, T2B, desc, at, (const uint32_t[2]){0}, w, h, pitch / b.bytes))
            refused(n, 0, "it stays on the GPU", t, NULL);
        else n->st.write_backs++;
    }
    if (n->backs) n->drop_l2 = 1, nvn2_barrier(n);                       // the CPU reads it
    n->backs = 0;
}
void nvn2_copies_close(PdirectNvn2 *n) {
    for (int i = 0; i < 3; i++)
        if (n->copy[i].code.mem.size) pdirect_mem_retire(n->d, &n->copy[i].code.mem, n->last);
    free(n->back);
}

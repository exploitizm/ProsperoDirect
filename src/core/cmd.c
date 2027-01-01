// Recording, in place in the memory the GPU reads.
#include "core.h"

static uint32_t *room(PdirectCmd *c, uint32_t n) {   // NULL, once and for all, when the chunk is full
    if (c->error) return NULL;
    if ((size_t)(c->end - c->cur) < n) {
        c->error = PDIRECT_ERR_CHUNK_FULL;
        return NULL;
    }
    uint32_t *w = c->cur;
    c->cur += n;
    return w;
}

static void fill_nop(uint32_t *w, uint32_t n) {      // one packet skips at most 0x4000 dwords
    while (n) {
        uint32_t k = n > 0x4000 ? 0x4000 : n;
        w[0] = k == 1 ? PKT_NOP1 : PKT3(PKT_NOP, k - 1);
        w += k, n -= k;
    }
}

static PdirectResult wait_frame(PdirectDevice *d, uint32_t slot) {
    if (!d->frame_fence[slot].value || pdirect_fence_done(d, d->frame_fence[slot])) return PDIRECT_OK;
    const uint64_t start = plat_now_ns();
    const PdirectResult r = pdirect_fence_wait(d, d->frame_fence[slot], 5000);
    d->stats.wait_ns += plat_now_ns() - start;
    return r;
}
PdirectResult pdirect_frame_begin(PdirectDevice *d, const PdirectChunkPlan *plan, uint32_t chunks, PdirectFrame *f) {
    if (!chunks || chunks > PDIRECT_MAX_CHUNKS) return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "%u chunks", chunks);
    uint32_t slot = d->frame_count % d->cfg.frames;
    PdirectResult r = wait_frame(d, slot);
    if (r) return r;
    uint64_t word_at = (uint64_t)slot * d->cfg.frame_dwords, table_at = (uint64_t)slot * d->cfg.frame_table_bytes, label_at = (uint64_t)slot * LABELS_PER_FRAME * 4;
    if (d->cfg.ring_dwords) {
        word_at = d->word_at + d->cfg.frame_dwords <= d->cfg.ring_dwords ? d->word_at : 0;
        table_at = d->table_at + d->cfg.frame_table_bytes <= d->cfg.ring_table_bytes ? d->table_at : 0;
        for (uint32_t i = 1; i < d->cfg.frames; i++) {                   // the oldest first
            const uint32_t k = (slot + i) % d->cfg.frames;
            if ((d->frame_range[k].word < word_at + d->cfg.frame_dwords && word_at < d->frame_range[k].word_end) ||
                (d->frame_range[k].table < table_at + d->cfg.frame_table_bytes && table_at < d->frame_range[k].table_end))
                if ((r = wait_frame(d, k))) return r;
        }
        d->word_at = word_at, d->table_at = table_at;
    }
    d->frame_range[slot].word_end = d->frame_range[slot].table_end = 0;
    memset(f, 0, offsetof(PdirectFrame, chunk));                         // the chunks are large, and only what is planned gets used
    f->dev = d, f->slot = slot, f->chunk_count = chunks;
    uint64_t word = 0, table = 0, label = 0;
    uint32_t preamble = 0;
    uint64_t gpu = d->frame_words.gpu + word_at * 4;
    uint32_t *base = (uint32_t *)(void *)(d->frame_words.cpu + word_at * 4);
    for (uint32_t i = 0; i < chunks; i++) {
        int starts = !i || plan[i].starts_part, ends = i + 1 == chunks || plan[i + 1].starts_part;
        uint64_t need = word + (starts ? PREAMBLE_DWORDS_MAX + 1024 : 0) + plan[i].dwords + (ends ? TAIL_DWORDS : 0);
        if (need > d->cfg.frame_dwords || table + align_up(plan[i].table_bytes, 256) > d->cfg.frame_table_bytes ||
            label + plan[i].labels > LABELS_PER_FRAME)
            return pdirect_fail(d, PDIRECT_ERR_CHUNK_FULL, "the plan needs more than a frame has at chunk %u", i);
        if (starts) {
            word = align_up(word, 1024);             // a page-ish boundary keeps two parts off one cache line
            f->part_first[f->part_count] = (uint8_t)i;
            f->part_begin[f->part_count++] = base + word;
            if (f->part_count == 1) preamble = pdirect_preamble(d, base + word); // the others get theirs when they are submitted: few are
            word += preamble;
        }
        PdirectCmd *c = &f->chunk[i];
        memset(c, 0, offsetof(PdirectCmd, known)), c->drawing = NULL;    // `known` counts only where `seen` says so
        c->begin = c->cur = base + word, c->end = base + word + plan[i].dwords, c->gpu = gpu + word * 4;
        c->table_cpu = d->frame_tables.cpu + table_at + table, c->table_gpu = d->frame_tables.gpu + table_at + table;
        c->table_size = plan[i].table_bytes, c->dev = d;
        c->labels = (PdirectMem){d->frame_labels.cpu + label_at + label * 4, d->frame_labels.gpu + label_at + label * 4, plan[i].labels * 4u};
        word += plan[i].dwords, table += align_up(plan[i].table_bytes, 256), label += plan[i].labels;
        if (ends) f->part_tail[f->part_count - 1] = base + word, word += TAIL_DWORDS;
    }
    f->part_first[f->part_count] = (uint8_t)chunks;
    d->frame_count++;
    return PDIRECT_OK;
}

static void refuse_in(PdirectCmd *c, const char *who, int line) { if (!c->error) c->error = PDIRECT_ERR_ARGUMENT, c->refused = who, c->refused_line = line; }
#define refuse(c) refuse_in(c, __func__, __LINE__)

// Any change of a context register makes the GPU start a new set of all of them for the next draw, and it has room for 8 sets.
// So a value that is already there is not written again. A chunk starts knowing nothing. Registers are kept in groups of 8;
// those of no group here (the colour targets, set once a pass) are always written.
// A packet is written whole or not at all: the console takes a new viewport only if PA_CL_VPORT_XSCALE is written with it, even
// when that value stays the same (docs/hardware-findings.md).
static const uint8_t KNOWN_CX[128] = {
    [0x0] = 1, [0x1] = 2, [0x2] = 3, [0x3] = 4, [0x10] = 5, [0x11] = 6, [0x12] = 7, [0x16] = 8, [0x20] = 9,
    [0x21] = 10, [0x22] = 11, [0x32] = 12, [0x33] = 13, [0x34] = 14, [0x35] = 15, [0x36] = 16, [0x37] = 17, [0x38] = 18,
    [0x3a] = 19, [0x3b] = 20, [0x3c] = 21, [0x3f] = 22, [0x40] = 23, [0x52] = 24, [0x53] = 25, [0x54] = 26, [0x55] = 27,
    [0x59] = 28, [0x5a] = 29, [0x5b] = 30, [0x5c] = 31, [0x5e] = 32, [0x5f] = 33, [0x60] = 34, [0x61] = 35, [0x62] = 36,
};
static const uint8_t KNOWN_UC[128] = {[0x242 >> 3] = 37, [0x24b >> 3] = 38, [0x25b >> 3] = 39, [0x260 >> 3] = 40};
_Static_assert(PDIRECT_KNOWN_GROUPS == 40, "one for each group above");

// before: packets that are known to be in force, `there` dwords of them, in the same order. One that comes again is left out
// without a look at each register. They must hold registers that only such calls write.
static void put_after(PdirectCmd *c, const uint32_t *from, uint32_t n, const uint32_t *before, uint32_t there) {
    uint32_t *w = room(c, n), b = 0;
    if (!w) return;
    for (uint32_t i = 0; i < n;) {
        const uint32_t *p = from + i, op = p[0] >> 8 & 0xff, len = (p[0] >> 16 & 0x3fff) + 2;
        const uint8_t *map = op == PKT_SET_CONTEXT_REG ? KNOWN_CX : op == PKT_SET_UCONFIG_REG ? KNOWN_UC : NULL;
        i += len;
        if (b < there) {
            const uint32_t *q = before + b;
            const uint32_t size = (q[0] >> 16 & 0x3fff) + 2;
            if (q[0] == p[0] && q[1] == p[1]) {
                uint32_t differs = 0;
                b += size;
                if (map) {
                    for (uint32_t k = 2; k < len; k++) differs |= p[k] ^ q[k];
                    if (!differs) continue;
                }
            } else if ((q[0] >> 8 & 0xff) == op && q[1] <= p[1]) b += size;   // the other has a register more here
        }
        if (!map) { memcpy(w, p, len * 4ull), w += len; continue; }
        int same = 1;
        for (uint32_t k = 2; k < len; k++) {
            const uint32_t reg = p[1] + k - 2, group = reg < 1024 ? map[reg >> 3] : 0, bit = 1u << (reg & 7);
            if (!group) { same = 0; continue; }
            uint32_t *at = &c->known[group - 1][reg & 7];
            if (c->seen[group - 1] & bit && *at == p[k]) continue;
            c->seen[group - 1] |= (uint8_t)bit, *at = p[k], same = 0;
        }
        if (!same) memcpy(w, p, len * 4ull), w += len;
    }
    c->cur = w;
}
static void put(PdirectCmd *c, const uint32_t *from, uint32_t n) { put_after(c, from, n, NULL, 0); }

#define CXN(reg, ...) do { \
        const uint32_t v_[] = {__VA_ARGS__}; \
        *w++ = PKT3(PKT_SET_CONTEXT_REG, 1 + sizeof v_ / 4), *w++ = CX_##reg; \
        memcpy(w, v_, sizeof v_), w += sizeof v_ / 4; \
    } while (0)

static uint32_t *emit_viewport(uint32_t *w, float x, float y, float vw, float vh, float near, float far, int minus_w) {
    float hx = vw / 2, hy = vh / 2, cx = x + hx, cy = y + hy, ax = hx < 0 ? -hx : hx, ay = hy < 0 ? -hy : hy;
    CXN(PA_SC_VPORT_ZMIN_0, fbits(near < far ? near : far), fbits(near < far ? far : near));
    CXN(PA_CL_VPORT_XSCALE, fbits(hx), fbits(cx), fbits(hy), fbits(cy), fbits(minus_w ? (far - near) / 2 : far - near), fbits(minus_w ? (far + near) / 2 : near));
    // Guard band: how far past the viewport the rasterizer still reaches, in units of half the viewport. No screen offset.
    float gx = (32767 - (cx < 0 ? -cx : cx)) / ax, gy = (32767 - (cy < 0 ? -cy : cy)) / ay;
    CXN(PA_CL_GB_VERT_CLIP_ADJ, fbits(gy < 1 ? 1 : gy), fbits(1), fbits(gx < 1 ? 1 : gx), fbits(1));
    return w;
}
static uint32_t *emit_scissor(uint32_t *w, uint32_t x, uint32_t y, uint32_t x1, uint32_t y1) {
    CXN(PA_SC_VPORT_SCISSOR_0_TL, 0x80000000 | x | y << 16, x1 | y1 << 16);
    return w;
}

// Sample positions in 1/16 pixel from the centre, as Vulkan and Direct3D fix them: four samples a register, x then y
#define LOC4(a, b, c, d, e, f, g, h) ((a) & 15u) | ((b) & 15u) << 4 | ((c) & 15u) << 8 | ((d) & 15u) << 12 | ((e) & 15u) << 16 | \
    ((f) & 15u) << 20 | ((g) & 15u) << 24 | ((h) & 15u) << 28
static const struct { uint32_t loc[2], priority[2], distance; } SAMPLES[4] = {
    {{0, 0}, {0, 0}, 0},
    {{LOC4(4, 4, -4, -4, 0, 0, 0, 0), 0}, {0x10101010, 0x10101010}, 4},
    {{LOC4(-2, -6, 6, -2, -6, 2, 2, 6), 0}, {0x32103210, 0x32103210}, 6},
    {{LOC4(1, -3, -1, 3, 5, 1, -3, -5), LOC4(-5, 5, -7, -1, 3, 7, 7, -7)}, {0x76543210, 0x76543210}, 7},
};

// What the shader export unit makes of one target's colours so that two quads fit where one did (RB+). It must know the format
// the shader puts out and the target's. After Mesa's ac_set_sx_downconvert_state_for_mrt (src/amd/common/ac_formats.c, MIT).
static void squeeze(uint32_t i, uint32_t info, int no_alpha, uint32_t out, uint32_t mask, uint32_t sx[3]) {
    enum { R32 = 1, AR32 = 3, FP16 = 4, UNORM16 = 5, SNORM16 = 6, UINT16 = 7, SINT16 = 8, SRGB = 6 };
    if (!info) { sx[0] |= 1u << 4 * i; return; }                          // a hole counts as 32_R
    const uint32_t cb = info >> 2 & 31, number = info >> 8 & 7, swap = info >> 11 & 3;
    const int one = cb == 1 || cb == 2 || cb == 4, fp = out == FP16, whole = out == UINT16 || out == SINT16, norm = out == UNORM16 || out == SNORM16;
    const int alpha = !no_alpha && mask & 8 && out, rgb = (!one || no_alpha) && mask & 7 && out;
    uint32_t to = 0, epsilon = 0;
    switch (cb) {
    case 1: case 3: case 10: if (fp || whole) to = 5, epsilon = number != SRGB ? 6 : 0; break;               // 8, 8_8, 8_8_8_8
    case 2: case 5: if (fp || whole || norm) to = swap == 0 || swap == 2 ? 9 : 10; break;                    // 16, 16_16
    case 4: to = swap == 0 && out == R32 ? 1 : swap == 3 && out == AR32 ? 2 : 0; break;                      // 32
    case 16: if (fp) to = 6, epsilon = 10; break;                                                            // 5_6_5
    case 17: case 18: if (fp) to = 7, epsilon = 12; break;                                                   // 1_5_5_5
    case 19: if (fp) to = 8, epsilon = 14; break;                                                            // 4_4_4_4
    case 6: case 7: if (fp) to = 3; break;                                                                   // 10_11_11
    case 8: case 9: if (fp || whole) to = 4, epsilon = 2; break;                                             // 2_10_10_10
    case 24: if (fp && (mask == 15 || !mask)) to = 11; break;                // 9_9_9_E5: goes wrong with some channels only
    }
    sx[0] |= to << 4 * i, sx[1] |= epsilon << 4 * i, sx[2] |= (uint32_t)((!rgb) | (!alpha) << 1) << 4 * i;
}
// After the targets or the pipeline changed. Writes nothing in a program without rbplus.
static void set_exports(PdirectCmd *c) {
    const PdirectPipeline *p = c->pipeline;
    if (!p || p->dispatch || (!p->rbplus && !(c->has_sx ? c->sx[0] | c->sx[1] | c->sx[2] : c->dev->rbplus))) return;
    const int on = p->rbplus && c->has_targets;
    uint32_t sx[3] = {0};
    for (uint32_t i = 0; on && i < c->cb_count; i++) squeeze(i, c->cb_info[i], c->cb_no_alpha >> i & 1, p->exports >> 4 * i & 15, p->color_mask >> 4 * i & 15, sx);
    if (on && !sx[0]) sx[0] = 1;                                          // without colours: 32_R, too
    if (on && !c->cb_count && !c->depth_only) {
        uint32_t *w = room(c, 3);
        if (!w) return;
        emit_reg(w, PKT_SET_CONTEXT_REG, CX_CB_COLOR0_INFO, F_CB_COLOR0_INFO__FORMAT(4) | F_CB_COLOR0_INFO__NUMBER_TYPE(7)), c->depth_only = 1;
    }
    if (c->has_sx && !memcmp(sx, c->sx, sizeof sx)) return;
    const uint32_t w[6] = {PKT3(PKT_SET_CONTEXT_REG, 5), CX_SX_PS_DOWNCONVERT_CONTROL, 0xff, sx[0], sx[1], sx[2]};
    put(c, w, 6);
    memcpy(c->sx, sx, sizeof sx), c->has_sx = 1;
}

void pdirect_set_targets(PdirectCmd *c, const PdirectTargets *t) {
    uint32_t width = 0, height = 0, samples = 0, any = 0;
    PdirectColorRegs cb[8];
    PdirectDepthRegs db = {0};
    for (int i = 0; i < 9; i++) {
        const PdirectTarget *a = i < 8 ? &t->color[i] : &t->depth;
        if (!a->surface) continue;
        const PdirectSurfaceDesc *s = &a->surface->desc;
        uint32_t w = s->width >> a->mip, h = s->height >> a->mip, layers = a->layers ? a->layers : 1;
        w = w ? w : 1, h = h ? h : 1;
        if ((any && s->samples != samples) ||
            !(i < 8 ? pdirect_color_regs(&cb[i], a->surface, a->gpu, a->format, a->mip, a->layer, layers)
                    : pdirect_depth_regs(&db, a->surface, a->gpu, a->mip, a->layer, layers)))
            return refuse(c);
        width = any && width < w ? width : w, height = any && height < h ? height : h;    // what all of them have
        any |= 1u << i, samples = s->samples;
    }
    if (!any) width = t->width, height = t->height, samples = 1;
    if (!width || !height || width > 16384 || height > 16384 || (t->clear_depth != 0 && t->clear_depth != 1)) return refuse(c);
    uint32_t all[512], *w = all;
    c->cb_count = c->cb_no_alpha = c->depth_only = 0, c->has_targets = 1;
    for (uint32_t i = 0; i < 8; i++) {
        const uint32_t at = CX_CB_COLOR0_BASE + 15 * i;
        c->cb_info[i] = any >> i & 1 ? cb[i].info : 0;
        if (any >> i & 1) c->cb_count = (uint8_t)(i + 1), c->cb_no_alpha |= (uint8_t)((cb[i].attrib & F_CB_COLOR0_ATTRIB__FORCE_DST_ALPHA_1(1) ? 1u : 0u) << i);
        if (!(any >> i & 1)) {
            w = emit_reg(w, PKT_SET_CONTEXT_REG, at + CX_CB_COLOR0_INFO - CX_CB_COLOR0_BASE, 0);
            continue;
        }
        const PdirectColorRegs *r = &cb[i];          // no CMASK, FMASK or DCC: their addresses are the image's, as Mesa leaves them
        const uint32_t v[14] = {r->base, 0, 0, r->view, r->info, r->attrib, 0x00100028, r->base, 0, r->base};
        *w++ = PKT3(PKT_SET_CONTEXT_REG, 15), *w++ = at, memcpy(w, v, sizeof v), w += 14;
        w = emit_reg(w, PKT_SET_CONTEXT_REG, CX_CB_COLOR0_BASE_EXT + i, r->base_hi);
        w = emit_reg(w, PKT_SET_CONTEXT_REG, CX_CB_COLOR0_CMASK_BASE_EXT + i, r->base_hi);
        w = emit_reg(w, PKT_SET_CONTEXT_REG, CX_CB_COLOR0_FMASK_BASE_EXT + i, r->base_hi);
        w = emit_reg(w, PKT_SET_CONTEXT_REG, CX_CB_COLOR0_DCC_BASE_EXT + i, 0);
        w = emit_reg(w, PKT_SET_CONTEXT_REG, CX_CB_COLOR0_ATTRIB2 + i, r->attrib2);
        w = emit_reg(w, PKT_SET_CONTEXT_REG, CX_CB_COLOR0_ATTRIB3 + i, r->attrib3);
    }
    const uint32_t log2 = samples ? 31 - (uint32_t)__builtin_clz(samples) : 0;
    if (any >> 8) {
        const PdirectSurface *s = t->depth.surface;
        const PdirectFormatInfo f = pdirect_format_info(s->desc.format);
        const int raw = !s->desc.htile || t->expand;
        CXN(DB_RENDER_CONTROL, F_DB_RENDER_CONTROL__STENCIL_COMPRESS_DISABLE(raw) | F_DB_RENDER_CONTROL__DEPTH_COMPRESS_DISABLE(raw));
        CXN(DB_DEPTH_VIEW, db.view | F_DB_DEPTH_VIEW__STENCIL_READ_ONLY(!f.stencil) | F_DB_DEPTH_VIEW__Z_READ_ONLY(!f.depth));
        CXN(DB_RENDER_OVERRIDE2, F_DB_RENDER_OVERRIDE2__DECOMPRESS_Z_ON_FLUSH(samples >= 4), db.htile_base);
        CXN(DB_DEPTH_SIZE_XY, db.size);
        CXN(DB_STENCIL_CLEAR, 0, fbits(t->clear_depth));
        // The base of a tile's depth range is the end the clear value sits at, so that the range can grow without moving it
        // (see pdirect_depth_regs on the bug behind this).
        if (s->desc.htile && t->clear_depth == 0) db.z_info &= ~F_DB_Z_INFO__ZRANGE_PRECISION(1);
        CXN(DB_Z_INFO, db.z_info, db.s_info, db.z_base, db.s_base, db.z_base, db.s_base);
        CXN(DB_Z_READ_BASE_HI, db.z_hi, db.s_hi, db.z_hi, db.s_hi, db.htile_hi);
        CXN(DB_HTILE_SURFACE, db.htile_surface);
        CXN(PA_SU_POLY_OFFSET_DB_FMT_CNTL, f.bytes == 2 ? F_PA_SU_POLY_OFFSET_DB_FMT_CNTL__POLY_OFFSET_NEG_NUM_DB_BITS(-16)
            : F_PA_SU_POLY_OFFSET_DB_FMT_CNTL__POLY_OFFSET_NEG_NUM_DB_BITS(-23) | F_PA_SU_POLY_OFFSET_DB_FMT_CNTL__POLY_OFFSET_DB_IS_FLOAT_FMT(1));
    } else {
        CXN(DB_RENDER_CONTROL, 0);
        CXN(DB_RENDER_OVERRIDE2, 0, 0);
        CXN(DB_Z_INFO, 0, 0);
    }
    const uint32_t br = width | height << 16;
    CXN(PA_SC_SCREEN_SCISSOR_TL, 0, br);
    CXN(PA_SC_WINDOW_SCISSOR_TL, 0x80000000, br);
    CXN(PA_SC_GENERIC_SCISSOR_TL, 0x80000000, br);
    CXN(PA_SC_MODE_CNTL_0, 0x22u | F_PA_SC_MODE_CNTL_0__MSAA_ENABLE(log2 > 0));
    CXN(DB_EQAA, 0x00130000u | F_DB_EQAA__MAX_ANCHOR_SAMPLES(log2) | F_DB_EQAA__MASK_EXPORT_NUM_SAMPLES(log2) | F_DB_EQAA__ALPHA_TO_MASK_NUM_SAMPLES(log2));
    CXN(PA_SC_CENTROID_PRIORITY_0, SAMPLES[log2].priority[0], SAMPLES[log2].priority[1]);
    CXN(PA_SC_AA_CONFIG, F_PA_SC_AA_CONFIG__MSAA_NUM_SAMPLES(log2) | F_PA_SC_AA_CONFIG__MAX_SAMPLE_DIST(SAMPLES[log2].distance) |
        F_PA_SC_AA_CONFIG__MSAA_EXPOSED_SAMPLES(log2));
    const uint32_t a = SAMPLES[log2].loc[0], b = SAMPLES[log2].loc[1];
    CXN(PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0, a, b, 0, 0, a, b, 0, 0, a, b, 0, 0, a, b);   // the four pixels of a quad
    w = emit_scissor(w, 0, 0, width, height);
    w = emit_viewport(w, 0, 0, (float)width, (float)height, 0, 1, 0);
    put(c, all, (uint32_t)(w - all));
    set_exports(c);
}

static void set_viewport(PdirectCmd *c, float x, float y, float w, float h, float near, float far, int minus_w) {
    if (!(w > 0) || !(h > 0 || h < 0)) return refuse(c);
    uint32_t p[18];
    put(c, p, (uint32_t)(emit_viewport(p, x, y, w, h, near, far, minus_w) - p));
}
void pdirect_set_viewport(PdirectCmd *c, float x, float y, float w, float h, float near, float far) { set_viewport(c, x, y, w, h, near, far, 0); }
void pdirect_set_viewport_minus_w(PdirectCmd *c, float x, float y, float w, float h, float near, float far) { set_viewport(c, x, y, w, h, near, far, 1); }
void pdirect_set_scissor(PdirectCmd *c, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    if (x > 16384 || y > 16384 || w > 16384 - x || h > 16384 - y) return refuse(c);
    uint32_t p[4];
    put(c, p, (uint32_t)(emit_scissor(p, x, y, x + w, y + h) - p));
}
static uint32_t stencil_word(PdirectStencilRef r) {
    return F_DB_STENCILREFMASK__STENCILTESTVAL(r.ref) | F_DB_STENCILREFMASK__STENCILMASK(r.compare_mask) |
           F_DB_STENCILREFMASK__STENCILWRITEMASK(r.write_mask) | F_DB_STENCILREFMASK__STENCILOPVAL(1);
}
void pdirect_set_stencil_faces(PdirectCmd *c, PdirectStencilRef front, PdirectStencilRef back) {
    uint32_t p[4], *w = p;
    CXN(DB_STENCILREFMASK, stencil_word(front), stencil_word(back));
    put(c, p, 4);
}
void pdirect_set_stencil(PdirectCmd *c, uint8_t ref, uint8_t compare_mask, uint8_t write_mask) {
    const PdirectStencilRef r = {ref, compare_mask, write_mask};
    pdirect_set_stencil_faces(c, r, r);
}
void pdirect_set_blend_color(PdirectCmd *c, const float rgba[4]) {
    uint32_t p[6], *w = p;
    CXN(CB_BLEND_RED, fbits(rgba[0]), fbits(rgba[1]), fbits(rgba[2]), fbits(rgba[3]));
    put(c, p, 6);
}
void pdirect_set_depth_bias(PdirectCmd *c, float constant, float slope, float clamp) {
    uint32_t p[7], *w = p;
    CXN(PA_SU_POLY_OFFSET_CLAMP, fbits(clamp), fbits(slope * 16), fbits(constant), fbits(slope * 16), fbits(constant));
    put(c, p, 7);
}
#undef CXN

// An HTILE word: zmask (0 clear, 15 uncompressed), two stencil pretest results (3 unknown), smem (0 clear, 3 uncompressed),
// two unused bits, a 6-bit depth range and its 14-bit base. The texture unit takes a cleared tile's value from the base.
static void fill_htile(PdirectCmd *c, const PdirectSurface *s, uint64_t gpu, uint32_t layer, uint32_t layers, uint32_t word) {
    if (!s->desc.htile || !layers || layer >= s->desc.depth || layers > s->desc.depth - layer) return refuse(c);
    pdirect_fill(c, gpu + s->htile_offset + layer * s->htile_slice_bytes, layers * s->htile_slice_bytes, word);
}
void pdirect_init_htile(PdirectCmd *c, const PdirectSurface *s, uint64_t gpu, uint32_t layer, uint32_t layers) {
    fill_htile(c, s, gpu, layer, layers, 0xfffff3ff);
}
void pdirect_clear_htile(PdirectCmd *c, const PdirectSurface *s, uint64_t gpu, uint32_t layer, uint32_t layers, int one) {
    fill_htile(c, s, gpu, layer, layers, one ? 0xfffc00f0 : 0xf0);
}

void pdirect_bind_pipeline(PdirectCmd *c, const PdirectPipeline *p) {
    const PdirectPipeline *was = p->dispatch ? NULL : c->drawing;
    if (was == p) was = NULL;                                            // it may have been packed anew at the same place
    put_after(c, p->words, p->count, was ? was->words : NULL, was ? was->count : 0);
    if (c->error) return;
    c->pipeline = p;
    if (!p->dispatch) c->drawing = p;
    set_exports(c);
}

static void user_data(PdirectCmd *c, PdirectStage stage, uint32_t first, const uint32_t *v, uint32_t n) {
    static const uint16_t BASE[] = {SH_SPI_SHADER_USER_DATA_GS_0, SH_SPI_SHADER_USER_DATA_PS_0, SH_COMPUTE_USER_DATA_0};
    uint32_t *w = room(c, n + 2);
    if (!w) return;
    w[0] = PKT3(PKT_SET_SH_REG, n + 1), w[1] = BASE[stage] + first;
    memcpy(w + 2, v, n * 4ull);
}

void pdirect_set_user(PdirectCmd *c, PdirectStage stage, PdirectUserSgprKind kind, const uint32_t *v, uint32_t n) {
    if (!c->pipeline || (unsigned)stage > PDIRECT_STAGE_CS || (unsigned)kind >= PDIRECT_US_COUNT_ || c->pipeline->dwords[stage][kind] != n || !n) return refuse(c);
    user_data(c, stage, c->pipeline->first[stage][kind], v, n);
}

// The rules are those of RADV's radv_get_nggc_settings and radv_emit_nggc_viewport: bit 0 drops triangles with a negative
// determinant, bit 1 those with a positive one, bit 2 those between sample positions; bits 24-31 are log2 of the precision.
void pdirect_set_cull(PdirectCmd *c, float x, float y, float w, float h, uint32_t samples) {
    const PdirectPipeline *p = c->pipeline;
    if (!p || !samples || samples > 8 || samples & (samples - 1)) return refuse(c);
    if (!p->dwords[PDIRECT_STAGE_VS][PDIRECT_US_NGG_CULL]) return;
    uint32_t settings = 0, log2 = 0;
    while (samples >> (log2 + 1)) log2++;
    if (p->cull & 8) {
        const int flip = h < 0, ccw = (p->cull & 4 ? 0 : 1) != flip;
        const uint32_t front = p->cull & 1, back = p->cull >> 1 & 1;
        settings = (ccw ? back | front << 1 : front | back << 1) | 4 | (log2 - 8) << 24;
    }
    user_data(c, PDIRECT_STAGE_VS, p->first[PDIRECT_STAGE_VS][PDIRECT_US_NGG_CULL], &settings, 1);
    if (!p->cull_viewport) return;
    const float n = (float)samples, sign = h < 0 ? -1 : 1;
    const uint32_t v[4] = {fbits(w / 2 * n), fbits(h / 2 * n * sign), fbits((x + w / 2) * n), fbits((y + h / 2) * n * sign)};
    user_data(c, PDIRECT_STAGE_VS, p->cull_viewport - 1u, v, 4);
}

void pdirect_set_push(PdirectCmd *c, PdirectStage stage, const uint32_t *v, uint32_t n) {
    if (!c->pipeline || (unsigned)stage > PDIRECT_STAGE_CS) return refuse(c);
    for (int i = 0; i < 8 && c->pipeline->push[stage][i].count; i++) {
        const uint32_t from = c->pipeline->push[stage][i].from, count = c->pipeline->push[stage][i].count;
        if (from + count > n) return refuse(c);
        user_data(c, stage, c->pipeline->push[stage][i].first, v + from, count);
    }
}

void *pdirect_table(PdirectCmd *c, uint32_t bytes, uint32_t align, uint32_t *gpu_low) {
    uint64_t at = align_up(c->table_used, align);
    if (c->error || !align || align & (align - 1) || align > 256 || at + bytes > c->table_size) {
        if (!c->error) c->error = PDIRECT_ERR_TABLE_FULL;
        return NULL;
    }
    c->table_used = (uint32_t)(at + bytes);
    *gpu_low = lo32(c->table_gpu + at);
    return c->table_cpu + at;
}

void pdirect_buffer_desc(uint32_t v[4], uint64_t gpu, uint32_t stride, uint32_t records) {
    // word 3: XYZW, resource level 1, and format 32_UINT with a check of the index, or 32_FLOAT with one of the offset
    v[0] = lo32(gpu), v[1] = (hi32(gpu) & 0xffff) | (stride & 0x3fff) << 16, v[2] = records, v[3] = stride ? 0x11014fac : 0x31016fac;
}

void pdirect_dispatch(PdirectCmd *c, uint32_t x, uint32_t y, uint32_t z) {
    if (!c->pipeline || !c->pipeline->dispatch) return refuse(c);
    if (!x || !y || !z) return;
    uint32_t *w = room(c, 5);
    if (!w) return;
    w[0] = PKT3(PKT_DISPATCH_DIRECT, 4) | 2;                         // bit 1: the compute registers
    w[1] = x, w[2] = y, w[3] = z, w[4] = c->pipeline->dispatch;
}

void pdirect_draw(PdirectCmd *c, uint32_t vertices) {
    uint32_t *w = room(c, 5);
    if (!w) return;
    w[0] = PKT3(PKT_NUM_INSTANCES, 1), w[1] = 1;
    w[2] = PKT3(PKT_DRAW_INDEX_AUTO, 2), w[3] = vertices, w[4] = 2;
    c->draws++;
}

void pdirect_draw_indexed16(PdirectCmd *c, uint64_t indices, uint32_t max_indices, uint32_t count) {
    uint32_t *w = room(c, 11);
    if (!w) return;
    w[0] = PKT3(PKT_SET_UCONFIG_REG_INDEX, 2), w[1] = 2u << 28 | UC_VGT_INDEX_TYPE, w[2] = 0;
    w[3] = PKT3(PKT_NUM_INSTANCES, 1), w[4] = 1;
    w[5] = PKT3(PKT_DRAW_INDEX_2, 5), w[6] = max_indices, w[7] = lo32(indices), w[8] = hi32(indices), w[9] = count, w[10] = 0;
    c->draws++;
}

static uint32_t *emit_index_type(uint32_t *w, uint8_t type) {
    w[0] = PKT3(PKT_SET_UCONFIG_REG_INDEX, 2), w[1] = 2u << 28 | UC_VGT_INDEX_TYPE, w[2] = type;
    return w + 3;
}
static int bad_indices(const PdirectIndices *i) { return i->type > PDIRECT_INDEX_8 || !i->gpu || i->gpu & (i->type == PDIRECT_INDEX_16 ? 1 : i->type == PDIRECT_INDEX_32 ? 3 : 0); }

void pdirect_draw_instanced(PdirectCmd *c, const PdirectIndices *x, const PdirectDraw *a) {
    if (!c->pipeline || c->pipeline->api_stage != PDIRECT_API_VS || (x && bad_indices(x))) return refuse(c);
    if (!a->count || !a->instances) return;
    const uint8_t *has = c->pipeline->dwords[PDIRECT_STAGE_VS];    // a shader has registers only for what it reads
    if (has[PDIRECT_US_BASE_VERTEX]) pdirect_set_user(c, PDIRECT_STAGE_VS, PDIRECT_US_BASE_VERTEX, (const uint32_t *)&a->base_vertex, 1);
    if (has[PDIRECT_US_START_INSTANCE]) pdirect_set_user(c, PDIRECT_STAGE_VS, PDIRECT_US_START_INSTANCE, &a->first_instance, 1);
    if (has[PDIRECT_US_DRAW_ID]) pdirect_set_user(c, PDIRECT_STAGE_VS, PDIRECT_US_DRAW_ID, &(uint32_t){0}, 1);
    uint32_t *w = room(c, x ? 11 : 5);
    if (!w) return;
    if (x) w = emit_index_type(w, x->type);
    w[0] = PKT3(PKT_NUM_INSTANCES, 1), w[1] = a->instances;
    if (x) w[2] = PKT3(PKT_DRAW_INDEX_2, 5), w[3] = x->max, w[4] = lo32(x->gpu), w[5] = hi32(x->gpu), w[6] = a->count, w[7] = 0;
    else w[2] = PKT3(PKT_DRAW_INDEX_AUTO, 2), w[3] = a->count, w[4] = 2;
    c->draws++;
}

// ---- arguments from memory ----

enum { SH_BASE = 0x2c00 };                           // of the persistent-state registers, in dwords: COPY_DATA counts from 0

static uint32_t *emit_base(uint32_t *w, uint64_t at, uint32_t compute) {      // of the packets that follow; 4 dwords
    w[0] = PKT3(PKT_SET_BASE, 3) | compute, w[1] = 1, w[2] = lo32(at), w[3] = hi32(at);
    return w + 4;
}
// The register of a user SGPR of the vertex or mesh shader, or 0
static uint32_t vs_register(const PdirectPipeline *p, PdirectUserSgprKind kind) {
    return p->dwords[PDIRECT_STAGE_VS][kind] ? SH_SPI_SHADER_USER_DATA_GS_0 + p->first[PDIRECT_STAGE_VS][kind] : 0;
}
// The command processor writes the first vertex and first instance somewhere in any case. Mesa gives register 0, which does
// not exist, where a shader takes no first instance; the same is done here for both.
static uint32_t *emit_indirect(uint32_t *w, const PdirectPipeline *p, const PdirectIndirect *a, int indexed, uint32_t draw_id) { // at most 14
    w = emit_base(w, a->args, 0);
    const uint32_t vertex = vs_register(p, PDIRECT_US_BASE_VERTEX), instance = vs_register(p, PDIRECT_US_START_INSTANCE), source = indexed ? 0 : 2;
    if (a->draws == 1 && !a->count && !draw_id) {
        w[0] = PKT3(indexed ? PKT_DRAW_INDEX_INDIRECT : PKT_DRAW_INDIRECT, 4), w[1] = 0, w[2] = vertex, w[3] = instance, w[4] = source;
        return w + 5;
    }
    w[0] = PKT3(indexed ? PKT_DRAW_INDEX_INDIRECT_MULTI : PKT_DRAW_INDIRECT_MULTI, 9), w[1] = 0, w[2] = vertex, w[3] = instance;
    w[4] = draw_id | (draw_id ? 1u << 31 : 0) | (a->count ? 1u << 30 : 0);
    w[5] = a->draws, w[6] = lo32(a->count), w[7] = hi32(a->count), w[8] = a->stride ? a->stride : indexed ? 20 : 16, w[9] = source;
    return w + 10;
}
static void draw_indirect(PdirectCmd *c, const PdirectIndirect *a, const PdirectIndices *x) {
    if (!c->pipeline || c->pipeline->api_stage != PDIRECT_API_VS || (a->args | a->count | a->stride) & 3 || !a->args || (x && bad_indices(x))) return refuse(c);
    if (!a->draws) return;
    uint32_t *w = room(c, 32), *start = w;
    if (!w) return;
    if (x) {
        w = emit_index_type(w, x->type);
        w[0] = PKT3(PKT_INDEX_BASE, 2), w[1] = lo32(x->gpu), w[2] = hi32(x->gpu);
        w[3] = PKT3(PKT_INDEX_BUFFER_SIZE, 1), w[4] = x->max, w += 5;
    }
    w = emit_indirect(w, c->pipeline, a, !!x, vs_register(c->pipeline, PDIRECT_US_DRAW_ID));
    c->cur -= 32 - (w - start);
    c->draws++;
}
void pdirect_draw_indirect(PdirectCmd *c, const PdirectIndirect *a) { draw_indirect(c, a, NULL); }
void pdirect_draw_indexed16_indirect(PdirectCmd *c, uint64_t indices, uint32_t max_indices, const PdirectIndirect *a) { draw_indirect(c, a, &(PdirectIndices){indices, max_indices, PDIRECT_INDEX_16}); }
void pdirect_draw_indexed_indirect(PdirectCmd *c, const PdirectIndices *x, const PdirectIndirect *a) { x ? draw_indirect(c, a, x) : refuse(c); }

void pdirect_dispatch_indirect(PdirectCmd *c, uint64_t args) {
    const PdirectPipeline *p = c->pipeline;
    if (!p || !p->dispatch || p->api_stage != PDIRECT_API_CS || args & 3 || !args) return refuse(c);
    const int counts = p->dwords[PDIRECT_STAGE_CS][PDIRECT_US_GROUP_COUNT] != 0;
    uint32_t *w = room(c, 7 + (counts ? 18 : 0));
    if (!w) return;
    for (uint32_t i = 0; counts && i < 3; i++, w += 6) {              // memory to register, by the micro engine
        const uint64_t from = args + 4 * i;
        w[0] = PKT3(PKT_COPY_DATA, 5), w[1] = 1, w[2] = lo32(from), w[3] = hi32(from);
        w[4] = SH_BASE + SH_COMPUTE_USER_DATA_0 + p->first[PDIRECT_STAGE_CS][PDIRECT_US_GROUP_COUNT] + i, w[5] = 0;
    }
    w = emit_base(w, args, PKT3_COMPUTE);
    w[0] = PKT3(PKT_DISPATCH_INDIRECT, 2) | PKT3_COMPUTE, w[1] = 0, w[2] = p->dispatch;
}

// ---- mesh and task shaders ----

void pdirect_draw_mesh(PdirectCmd *c, uint32_t x, uint32_t y, uint32_t z) {
    const PdirectPipeline *p = c->pipeline;
    if (!p || p->api_stage != PDIRECT_API_MESH || p->dwords[PDIRECT_STAGE_VS][PDIRECT_US_TASK_RING_ENTRY] || x > PDIRECT_MESH_GROUPS_MAX || y > PDIRECT_MESH_GROUPS_MAX ||
        (uint64_t)x * y > PDIRECT_MESH_GROUPS_MAX || (uint64_t)x * y * z > PDIRECT_MESH_GROUPS_MAX) return refuse(c);
    if (!x || !y || !z) return;
    const uint32_t v[3] = {x, y, z};
    if (p->dwords[PDIRECT_STAGE_VS][PDIRECT_US_GROUP_COUNT]) user_data(c, PDIRECT_STAGE_VS, p->first[PDIRECT_STAGE_VS][PDIRECT_US_GROUP_COUNT], v, 3);
    pdirect_draw(c, x * y * z);
}

// What the compiler's task shaders write for each of their groups (tools/shaderc/patches): the arguments of an indirect
// draw with one vertex a mesh group, then the three sizes of the grid for the mesh shader. Payloads follow all of these.
enum { TASK_ENTRY = 32, RING_DRAW = 7 * 16, RING_PAYLOAD = 8 * 16, RINGS_BYTES = 9 * 16 };
static uint32_t entries(uint32_t groups) { return groups < 2 ? 1 : 1u << (32 - __builtin_clz(groups - 1)); }   // the shaders mask with it
uint64_t pdirect_task_bytes(uint32_t groups, uint32_t payload_bytes) { return align_up((uint64_t)entries(groups) * TASK_ENTRY, 256) + (uint64_t)entries(groups) * payload_bytes; }

void pdirect_task_batch(PdirectCmd *c, PdirectTaskBatch *out, uint64_t gpu, uint32_t groups, uint32_t payload_bytes) {
    memset(out, 0, sizeof *out);
    if (!gpu || gpu & 255 || !groups || groups > PDIRECT_TASK_GROUPS_MAX || payload_bytes > 16384 || payload_bytes & 3) return refuse(c);
    uint32_t low;
    uint8_t *t = pdirect_table(c, RINGS_BYTES, 16, &low);
    if (!t) return;
    const uint32_t n = entries(groups);
    memset(t, 0, RINGS_BYTES);
    if (c->dev->scratch_size) memcpy(t, c->dev->sync.cpu + SYNC_SCRATCH, 8);      // the mesh shader finds its scratch memory here, too
    pdirect_buffer_desc((uint32_t *)(void *)(t + RING_DRAW), gpu, 0, n * TASK_ENTRY);
    pdirect_buffer_desc((uint32_t *)(void *)(t + RING_PAYLOAD), gpu + align_up((uint64_t)n * TASK_ENTRY, 256), 0, n * payload_bytes);
    *out = (PdirectTaskBatch){.draws = gpu, .rings = (uint64_t)c->dev->address32_hi << 32 | low, .groups = groups, .payload_bytes = (uint16_t)payload_bytes};
}

void pdirect_dispatch_tasks(PdirectCmd *c, const PdirectTaskBatch *t, uint32_t x, uint32_t y, uint32_t z) {
    const PdirectPipeline *p = c->pipeline;
    if (!p || p->api_stage != PDIRECT_API_TASK || !t->rings || p->payload_bytes > t->payload_bytes || x > t->groups || y > t->groups || z > t->groups ||
        (uint64_t)x * y * z != t->groups) return refuse(c);
    const uint32_t rings[2] = {lo32(t->rings), hi32(t->rings)}, size[3] = {x, y, z}, first = 0;
    pdirect_set_user(c, PDIRECT_STAGE_CS, PDIRECT_US_TASK_RINGS, rings, 2);
    pdirect_set_user(c, PDIRECT_STAGE_CS, PDIRECT_US_TASK_RING_ENTRY, &first, 1);
    if (p->dwords[PDIRECT_STAGE_CS][PDIRECT_US_GROUP_COUNT]) pdirect_set_user(c, PDIRECT_STAGE_CS, PDIRECT_US_GROUP_COUNT, size, 3);
    pdirect_dispatch(c, x, y, z);
}

void pdirect_draw_tasks(PdirectCmd *c, const PdirectTaskBatch *t) {
    const PdirectPipeline *p = c->pipeline;
    if (!p || p->api_stage != PDIRECT_API_MESH || !p->dwords[PDIRECT_STAGE_VS][PDIRECT_US_TASK_RING_ENTRY] || !t->rings || p->payload_bytes > t->payload_bytes) return refuse(c);
    if (p->dwords[PDIRECT_STAGE_VS][PDIRECT_US_DRAW_ID]) pdirect_set_user(c, PDIRECT_STAGE_VS, PDIRECT_US_DRAW_ID, &(uint32_t){0}, 1);
    uint32_t *w = room(c, 4 + 14 + 4), *start = w;
    if (!w) return;
    // One draw for each task group, all in one packet. The number of the draw is the task group's, and so where its payload is.
    w[0] = PKT3(PKT_SET_SH_REG, 3), w[1] = SH_SPI_SHADER_USER_DATA_ADDR_LO_GS, w[2] = lo32(t->rings), w[3] = hi32(t->rings);
    w = emit_indirect(w + 4, p, &(PdirectIndirect){.args = t->draws, .draws = t->groups, .stride = TASK_ENTRY}, 0, vs_register(p, PDIRECT_US_TASK_RING_ENTRY));
    if (c->dev->scratch_size) {                                       // what the preamble put there, for other shaders
        const uint64_t at = c->dev->sync.gpu + SYNC_SCRATCH;
        w[0] = PKT3(PKT_SET_SH_REG, 3), w[1] = SH_SPI_SHADER_USER_DATA_ADDR_LO_GS, w[2] = lo32(at), w[3] = hi32(at), w += 4;
    }
    c->cur -= 22 - (w - start);
    c->draws++;
}

void pdirect_fill(PdirectCmd *c, uint64_t gpu, uint64_t bytes, uint32_t value) {
    if (!bytes || (gpu | bytes) & 3) return refuse(c);
    while (bytes) {
        const uint32_t max = 32u << 20;              // the field holds 26 bits
        uint32_t n = bytes > max ? max : (uint32_t)bytes, *w = room(c, 7);
        if (!w) return;
        // Engine ME, destination L2, source immediate; the CP waits for the last piece.
        w[0] = PKT3(PKT_DMA_DATA, 6), w[1] = 2u << 29 | 3u << 20 | (n == bytes ? 1u << 31 : 0), w[2] = value, w[3] = 0;
        w[4] = lo32(gpu), w[5] = hi32(gpu), w[6] = n;
        gpu += n, bytes -= n;
    }
}

void pdirect_copy(PdirectCmd *c, uint64_t to, uint64_t from, uint32_t bytes) {
    if (!bytes || bytes >= 1u << 26) return refuse(c);
    uint32_t *w = room(c, 7);
    if (!w) return;
    w[0] = PKT3(PKT_DMA_DATA, 6), w[1] = 3u << 29 | 3u << 20 | 1u << 31;   // both sides through L2; wait for it
    w[2] = lo32(from), w[3] = hi32(from), w[4] = lo32(to), w[5] = hi32(to), w[6] = bytes;
}

// Flush with an end-of-pipe event, wait until it wrote its label, then drop the caches only the command processor can.
static void flush_and_wait(PdirectCmd *c, uint32_t before, uint32_t event, uint32_t release_gcr, uint32_t acquire_gcr) {
    if (c->labels_used * 4 >= c->labels.size) {
        if (!c->error) c->error = PDIRECT_ERR_TABLE_FULL;
        return;
    }
    uint32_t *w = room(c, (before ? 2 : 0) + 8 + 7 + 8);
    if (!w) return;
    if (before) *w++ = PKT3(PKT_EVENT_WRITE, 1), *w++ = before;
    // The label's memory still holds an older frame's number, so this frame's number is new to it.
    uint64_t label = c->labels.gpu + 4ull * c->labels_used++;
    uint32_t value = c->dev->frame_count;
    w = emit_release(w, event, release_gcr, 1, label, value);
    w[0] = PKT3(PKT_WAIT_REG_MEM, 6), w[1] = 3 | 1u << 4, w[2] = lo32(label), w[3] = hi32(label), w[4] = value, w[5] = ~0u, w[6] = 10;
    emit_acquire(w + 7, acquire_gcr);
}
void pdirect_full_barrier(PdirectCmd *c) { flush_and_wait(c, 0, EVENT_FLUSH_INV_TS, RELEASE_GCR_ALL, ACQUIRE_GCR_ALL); }

static void sync_parser(PdirectCmd *c) {
    uint32_t *w = room(c, 2);
    if (w) w[0] = PKT3(PKT_PFP_SYNC_ME, 1), w[1] = 0;
}

void pdirect_barrier(PdirectCmd *c, uint32_t from, uint32_t to) {
    enum { FLUSH_CB_META = 0x2e, FLUSH_DB_META = 0x2c, CB_DATA_TS = 0x2d, DB_DATA_TS = 0x2b, VS_DONE = 0x40f, PS_DONE = 0x410, CS_DONE = 0x407,
           REL_GLM = 3, REL_GLV_GL1 = 12, REL_L2 = 0x300, REL_IN_ORDER = 0x400, ACQ_GLK = 0x80, ACQ_GLV_GL1 = 0x300 };
    const int keep_l2 = (from & PDIRECT_ACCESS_KEEP_L2) != 0;
    from &= ~(uint32_t)PDIRECT_ACCESS_KEEP_L2;
    if (!from || !to || (from | to) & ~(uint32_t)PDIRECT_ACCESS_ALL_) return refuse(c);
    // Shaders, copies and the colour and depth units all read and write through L2, so only the caches in front of it matter.
    uint32_t cb = from & PDIRECT_ACCESS_COLOR && to & ~(uint32_t)PDIRECT_ACCESS_COLOR, db = from & PDIRECT_ACCESS_DEPTH && to & ~(uint32_t)PDIRECT_ACCESS_DEPTH;
    uint32_t read = to & (PDIRECT_ACCESS_SHADER_READ | PDIRECT_ACCESS_SHADER_WRITE);    // a storage buffer may be read, too
    const uint32_t shaders = PDIRECT_ACCESS_SHADER_READ | PDIRECT_ACCESS_SHADER_WRITE, writes = PDIRECT_ACCESS_SHADER_WRITE | PDIRECT_ACCESS_COPY_WRITE;
    const uint32_t reads = PDIRECT_ACCESS_SHADER_READ | PDIRECT_ACCESS_COPY_READ | PDIRECT_ACCESS_INDIRECT;
    // Readers must have finished before a write, and writers before anything.
    const int finish = from & PDIRECT_ACCESS_SHADER_WRITE || (from & PDIRECT_ACCESS_SHADER_READ && to & ~reads);
    // The prefetch parser runs ahead of the rest of the command processor, and it is what reads indirect arguments.
    const int indirect = to & PDIRECT_ACCESS_INDIRECT && from & ~reads;
    if (cb || db) {
        // The one exception: the texture unit and the depth unit may keep compression data in different channels of L2.
        // Colour targets have none here (no DCC, CMASK or FMASK); with it they would need REL_GLM, too.
        if (from & shaders && finish) {                               // the event below waits for pixels, not for compute
            uint32_t *w = room(c, 2);
            if (w) w[0] = PKT3(PKT_EVENT_WRITE, 1), w[1] = CS_DONE;
        }
        uint32_t gcr = REL_IN_ORDER | (read ? REL_GLV_GL1 : 0) | (db ? REL_GLM : 0) | (db && !keep_l2 ? REL_L2 : 0);
        flush_and_wait(c, cb && db ? 0 : cb ? FLUSH_CB_META : FLUSH_DB_META, cb && db ? EVENT_FLUSH_INV_TS : cb ? CB_DATA_TS : DB_DATA_TS, gcr,
                       read ? from & writes ? ACQ_GLK | ACQ_GLV_GL1 : ACQ_GLK : 0);
        if (indirect) sync_parser(c);
        return;
    }
    // Nothing to flush, but readers must not find old lines after a write.
    int stale = from & writes && read;
    uint32_t *w = room(c, (finish ? 6 : 0) + (stale ? 8 : 0));
    if (!w) return;
    if (finish) w[0] = PKT3(PKT_EVENT_WRITE, 1), w[1] = VS_DONE, w[2] = PKT3(PKT_EVENT_WRITE, 1), w[3] = PS_DONE, w[4] = PKT3(PKT_EVENT_WRITE, 1), w[5] = CS_DONE, w += 6;
    if (stale) emit_acquire(w, ACQ_GLK | ACQ_GLV_GL1);
    if (indirect) sync_parser(c);
}

void pdirect_timestamp(PdirectCmd *c, uint64_t gpu) {
    uint32_t *w = room(c, 8);
    if (w) emit_release(w, EVENT_BOTTOM_TS, 0, 3, gpu, 0);
}

void pdirect_crumb_begin(PdirectCmd *c, uint32_t pass) {
    uint32_t *w = room(c, 5);
    if (!w) return;
    uint64_t at = c->dev->sync.gpu + SYNC_CRUMB_START;
    w[0] = PKT3(PKT_WRITE_DATA, 4), w[1] = 5u << 8 | 1u << 20, w[2] = lo32(at), w[3] = hi32(at), w[4] = pass;
}

void pdirect_crumb_end(PdirectCmd *c, uint32_t pass) {
    uint32_t *w = room(c, 8);
    if (w) emit_release(w, EVENT_BOTTOM_TS, RELEASE_GCR_ALL, 1, c->dev->sync.gpu + SYNC_CRUMB_END, pass);
}

static PdirectResult submit(PdirectFrame *f, uint32_t part, int flip, PdirectFence *fence) {
    PdirectDevice *d = f->dev;
    if (part >= f->part_count || (flip && !d->display_width)) return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "part %u of %u", part, f->part_count);
    uint32_t first = f->part_first[part], last = f->part_first[part + 1];
    for (uint32_t i = first; i < last; i++) {
        PdirectCmd *c = &f->chunk[i];
        if (c->error) return pdirect_fail(d, c->error, "chunk %u: %s", i, pdirect_result_name(c->error));
        if (i + 1 < last) fill_nop(c->cur, (uint32_t)(c->end - c->cur));   // the next one lies behind it
        d->stats.draws += c->draws;
    }
    // The tail follows the last chunk at once. The hardware reads command buffers in units of 8 dwords.
    uint32_t *begin = f->part_begin[part], *w = f->chunk[last - 1].cur;
    if (part) pdirect_preamble(d, begin);
    const uint32_t tail = (flip ? 8 + PLAT_FLIP_DWORDS : 0) + 8, pad = (uint32_t)-((uint32_t)(w - begin) + tail) & 7;
    if (pad) fill_nop(w, pad), w += pad;
    // The end: write the picture back so the display sees all of it, flip, fence.
    if (flip) {
        w = emit_release(w, EVENT_FLUSH_INV_TS, RELEASE_GCR_ALL, 1, d->sync.gpu + SYNC_FLUSH, (uint32_t)d->flips);
        if (!plat_display_flip_packet(w, (int)(d->flips % PDIRECT_DISPLAY_BUFFERS), (int64_t)d->flips))
            return pdirect_fail(d, PDIRECT_ERR_PLATFORM, "flip packet");
        w += PLAT_FLIP_DWORDS;
    }
    uint32_t value = d->submitted + 1 ? d->submitted + 1 : 1;    // 0 means "never submitted"
    w = emit_release(w, EVENT_FLUSH_INV_TS, RELEASE_GCR_ALL, 1, d->sync.gpu + SYNC_FENCE, value);
    f->part_tail[part] = w;                                              // where it ends
    uint32_t n = (uint32_t)(w - begin);
    if (n > PDIRECT_PART_DWORDS_MAX) return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "part of %u dwords", n);
    if (d->cfg.flags & PDIRECT_CHECK) {
        d->stats.checks++;
        // The flip packet comes from the system and is not ours to judge.
        uint32_t own = n - 8 - (flip ? PLAT_FLIP_DWORDS : 0);
        if (!pm4_check(begin, own, pdirect_memory_mapped, d, d->error, sizeof d->error)) return PDIRECT_ERR_STREAM;
    }
    PdirectMem m = {(uint8_t *)begin, d->frame_words.gpu + (uint64_t)((uint8_t *)begin - d->frame_words.cpu), n * 4ull};
    uint64_t t0 = plat_now_ns();
    if (!(d->cfg.flags & PDIRECT_NO_CPU_FLUSH)) {
        plat_flush_cpu(begin, n * 4ull);
        for (uint32_t i = first; i < last; i++)
            if (f->chunk[i].table_used) plat_flush_cpu(f->chunk[i].table_cpu, f->chunk[i].table_used);
    }
    uint64_t t1 = plat_now_ns();
    if (!plat_submit(&m, n, d->error, sizeof d->error)) return PDIRECT_ERR_PLATFORM;
    d->stats.flush_ns += t1 - t0, d->stats.submit_ns += plat_now_ns() - t1 + plat_pump_submit_ns();
    d->stats.submits++, d->stats.dwords += n;
    __atomic_store_n(&d->submitted, value, __ATOMIC_RELEASE);
    d->flips += !!flip;
    d->frame_fence[f->slot].value = value;
    if (d->cfg.ring_dwords) {                                            // what it did not use is the next one's
        const uint64_t word_end = align_up((uint64_t)(w - (uint32_t *)(void *)d->frame_words.cpu), 1024);
        const PdirectCmd *c = &f->chunk[last - 1];
        const uint64_t table_end = align_up((uint64_t)(c->table_cpu - d->frame_tables.cpu) + c->table_used, 4096);
        if (!d->frame_range[f->slot].word_end) d->frame_range[f->slot].word = d->word_at, d->frame_range[f->slot].table = d->table_at;
        if (word_end > d->word_at) d->word_at = word_end;
        if (table_end > d->table_at) d->table_at = table_end;
        d->frame_range[f->slot].word_end = d->word_at, d->frame_range[f->slot].table_end = d->table_at;
    }
    if (fence) fence->value = value;
    if (d->cfg.flags & PDIRECT_SUSPEND_INLINE) {
        t0 = plat_now_ns();
        plat_suspend_point();
        d->stats.suspend_calls++, d->stats.suspend_ns += plat_now_ns() - t0;
    } else if (!(d->cfg.flags & PDIRECT_NO_SUSPEND)) {
        plat_pump_wake();
    }
    return PDIRECT_OK;
}
PdirectResult pdirect_submit(PdirectFrame *f, uint32_t part, int flip, PdirectFence *fence) {
    pdirect_memory_submitting(f->dev, 1);
    const PdirectResult r = submit(f, part, flip, fence);
    pdirect_memory_submitting(f->dev, 0);
    return r;
}

// The GPU's side of the game's textures: an image of its own for each shape of each piece of storage, the pages of sparse ones,
// what the heaps say about them, and texels on their way in and out.
//
// Two texture objects share an image when only format details differ (sRGB, swizzle, flags), so what one writes the other reads.
#include "internal.h"

#include <stdlib.h>
#include <string.h>
#include <wmmintrin.h>

enum { CHUNK = 2 << 20 };
enum { AGAIN = 20 };                                                     // submissions, see create()

static uint64_t hash_of(const void *p, size_t bytes) {
    const uint8_t *b = p;
    uint64_t h = bytes, w;
    for (; bytes >= 8; bytes -= 8, b += 8) memcpy(&w, b, 8), h = (h ^ w) * 0x9E3779B97F4A7C15ull, h ^= h >> 32;
    for (w = 0; bytes; bytes--) w = w << 8 | *b++;
    h = (h ^ w) * 0xBF58476D1CE4E5B9ull;
    return h ^ h >> 29;
}

static int is_virtual(const PdirectNvn2 *n, uint64_t addr) { return !nvn2_range(&n->mem, addr); }

// The image a texture needs. ASTC: BC7, or RGBA8 for a small one (pdirect_nvn2_astc_is_large).
static int describe(PdirectNvn2 *n, const PdirectNvn2Tex *t, ImageKey *k, PdirectSurfaceDesc *d, PdirectNvn2FormatMap *f) {
    const int sparse = (t->d.flags & PDIRECT_NVN2_TEX_SPARSE) && is_virtual(n, t->mem);
    if (!t->mem || !pdirect_nvn2_surface_desc(&t->d, 1, !sparse && !n->cfg.no_htile, d, f)) return 0;
    if (d->htile && f->is_stencil && d->mips > 1) d->htile = 0;          // the texture unit reads that combination wrong
    if (d->linear) d->linear = 0;                                        // pitch storage is how the CPU sees it, not we
    const PdirectFormatInfo i = pdirect_format_info(d->format);
    memset(k, 0, sizeof *k);
    *k = (ImageKey){t->mem, d->width, d->height, d->depth, d->type == PDIRECT_3D, d->mips, d->samples, i.bytes, i.block_log2,
                    (uint8_t)(i.depth | i.stencil << 1), (uint8_t)sparse, 0, f->kind == PDIRECT_NVN2_FMT_ASTC, {0}};
    return 1;
}
int nvn2_is_mirrored(const PdirectNvn2 *n, const PdirectNvn2Tex *t, const PdirectNvn2FormatMap *f) { // the CPU provides its texels in guest memory
    const Range *r = nvn2_range(&n->mem, t->mem);
    if (!r) return 0;
    if (t->has_layout) return 1;                                         // packaged: its file was read into the storage
    if (r->gpu_only) return 0;
    if (t->d.flags & (PDIRECT_NVN2_TEX_DISPLAY | PDIRECT_NVN2_TEX_COMPRESSIBLE | PDIRECT_NVN2_TEX_ADAPTIVE_ZCULL | PDIRECT_NVN2_TEX_D16_FAST_CLEAR | PDIRECT_NVN2_TEX_ZCULL_STENCIL)) return 0;
    return t->d.samples <= 1 && t->d.target != PDIRECT_NVN2_TARGET_BUFFER && !f->is_depth && !f->is_stencil;
}

enum { REMADE = 2000 };                                                  // submissions after which a trimmed image is no longer missed
static struct Gone *gone_at(PdirectNvn2 *n, uint64_t addr) { return &n->gone[(addr >> 9 ^ addr >> 21) % (sizeof n->gone / sizeof *n->gone)]; }
static int wait_idle(PdirectNvn2 *n) {                                   // 0: the GPU hangs, and nothing it uses may be touched
    const uint64_t start = nvn2_now();
    const PdirectResult r = n->last.value ? pdirect_fence_wait(n->d, n->last, n->error == PDIRECT_ERR_TIMEOUT ? 0 : n->wait_ms) : PDIRECT_OK;
    n->waited_ns += nvn2_now() - start;
    if (r) return n->error = r, nvn2_log_once(n, 0x800, "waiting for the GPU: %s", n->d->error), 0;
    pdirect_mem_poll(n->d);
    return 1;
}

// ---- pages of sparse images ----

static uint8_t page_kind(const PdirectSurface *s) { return (uint8_t)(s->plane[0].sw_mode << 3 | s->plane[0].bytes_log2); }
// All of a page's copies, which differ in flip alone, follow one another from the same place on, so that a page may be turned in place.
static uint64_t page_hash(uint64_t physical, uint32_t sub, uint8_t kind) { return hash_of((const uint64_t[]){physical, (uint64_t)sub << 32 | kind}, 16); }
static Page *find_page(const PdirectNvn2 *n, uint64_t physical, uint32_t sub, uint8_t kind, uint32_t flip) {
    if (!n->page_cap) return NULL;
    for (uint32_t i = (uint32_t)page_hash(physical, sub, kind) & (n->page_cap - 1); n->page[i]; i = (i + 1) & (n->page_cap - 1)) {
        Page *p = n->page[i];
        if (p->physical == physical && p->sub == sub && p->kind == kind && p->flip == flip) return p;
    }
    return NULL;
}
static void put_page(PdirectNvn2 *n, Page *p) {
    uint32_t i = (uint32_t)page_hash(p->physical, p->sub, p->kind) & (n->page_cap - 1);
    while (n->page[i]) i = (i + 1) & (n->page_cap - 1);
    n->page[i] = p;
}
static void rehash_pages(PdirectNvn2 *n, uint32_t cap) {
    Page **old = n->page;
    const uint32_t was = n->page_cap;
    Page **table = calloc(cap, sizeof *table);
    if (!table) return;
    n->page = table, n->page_cap = cap;
    for (uint32_t i = 0; i < was; i++)
        if (old[i]) put_page(n, old[i]);
    free(old);
}
static void link_chunk(PdirectNvn2 *n, PageChunk *c) {
    c->next = n->page_chunk, c->link = &n->page_chunk;
    if (c->next) c->next->link = &c->next;
    n->page_chunk = c;
}
static void unlink_chunk(PageChunk *c) {
    *c->link = c->next;
    if (c->next) c->next->link = c->link;
}
static void free_chunk(PageChunk *c) {
    for (Page *p = c->spare, *next; p; p = next) next = p->next, free(p);
    free(c);
}
static Page *new_page(PdirectNvn2 *n, uint64_t physical, uint32_t sub, uint8_t kind, uint32_t flip) {
    if ((n->pages + 1) * 2 > n->page_cap) rehash_pages(n, n->page_cap ? n->page_cap * 2 : 4096);
    if ((n->pages + 1) * 2 > n->page_cap) return NULL;
    PageChunk *in = n->page_chunk;
    if (!in) {
        if (n->page_failed && n->page_failed == n->submission) return NULL;   // a scene asks for ten thousands, and a failure costs milliseconds
        in = calloc(1, sizeof *in);
        if (!in || pdirect_mem_alloc(n->d, PDIRECT_HEAP_MAIN, CHUNK, GUEST_PAGE, &in->mem)) {
            nvn2_log_once(n, 0x5002, "no memory for sparse pages: %s", n->d->error);
            return n->page_failed = n->submission, free(in), NULL;
        }
        link_chunk(n, in), n->st.page_bytes += CHUNK;
    }
    Page *p = in->spare;
    if (p) in->spare = p->next;
    else if (!(p = malloc(sizeof *p))) return NULL;
    else p->at = in->made, in->made += GUEST_PAGE;
    *p = (Page){.physical = physical, .sub = (uint16_t)sub, .flip = (uint16_t)flip, .kind = kind, .in = in, .at = p->at};
    n->pages++;
    if (++in->used == CHUNK / GUEST_PAGE) unlink_chunk(in);
    put_page(n, p);
    return p;
}
static void drop_page(PdirectNvn2 *n, Page *p) {                         // the GPU is done with it
    uint32_t i = (uint32_t)page_hash(p->physical, p->sub, p->kind) & (n->page_cap - 1);
    while (n->page[i] != p) if (!n->page[i]) return; else i = (i + 1) & (n->page_cap - 1);
    n->page[i] = NULL, n->pages--;
    for (i = (i + 1) & (n->page_cap - 1); n->page[i]; i = (i + 1) & (n->page_cap - 1)) {   // what stood behind it may move up
        Page *q = n->page[i];
        n->page[i] = NULL, put_page(n, q);
    }
    PageChunk *in = p->in;
    if (in->used == CHUNK / GUEST_PAGE) link_chunk(n, in);
    p->next = in->spare, in->spare = p;
    if (--in->used) return;
    unlink_chunk(in), n->st.page_bytes -= CHUNK;
    pdirect_mem_retire(n->d, &in->mem, n->last);
    free_chunk(in);
}
static uint8_t *page_cpu(const Page *p) { return p->in->mem.cpu + p->at; }
static void page_flush(const PdirectNvn2 *n, const Page *p) { nvn2_flush(n, &(PdirectMem){page_cpu(p), p->in->mem.gpu + p->at, GUEST_PAGE}); }

static void turned(uint64_t *to, const uint64_t *from, uint32_t turn) {
    for (uint32_t i = 0; i < GUEST_PAGE / 8; i++) to[i ^ turn >> 3] = from[i];
}

// The page an image shows in a block. Its texels lie as the block's place wants them: the layer flips addresses inside a block by a
// constant, and with 8 or 16 bytes an element so do an odd column and an odd row (terms of SWIZZLE above the block's own bits).
// A page loaded for another place is turned around, or copied if something shows it already.
// What the GPU writes to one copy, the others do not see.
static Page *page_for(PdirectNvn2 *n, const Image *im, uint64_t physical, uint32_t sub, uint32_t flip) {
    const uint8_t kind = page_kind(&im->s);
    Page *p = find_page(n, physical, sub, kind, flip);
    if (p) return p;
    Page *from = NULL;
    for (uint32_t f = 0; f < 16 && !from; f++) {                         // the layers' constants are all there are; 0 is what loading makes
        const uint32_t other = (uint32_t)pdirect_surface_offset(&im->s, 0, 0, 0, 0, f, 0) & 0xffff;
        from = find_page(n, physical, sub, kind, other);
    }
    if (from && !from->users && !from->wanted) {
        uint64_t *at = (uint64_t *)(void *)page_cpu(from);
        const uint32_t turn = (from->flip ^ flip) >> 3;
        for (uint32_t i = 0; i < GUEST_PAGE / 8; i++)
            if (i < (i ^ turn)) { const uint64_t v = at[i]; at[i] = at[i ^ turn], at[i ^ turn] = v; }
        from->flip = (uint16_t)flip, page_flush(n, from);
        return from;
    }
    p = new_page(n, physical, sub, kind, flip);
    if (!p) return NULL;
    const uint64_t start = n->cfg.trace_pages && !from ? nvn2_now() : 0;
    if (from) turned((uint64_t *)(void *)page_cpu(p), (const uint64_t *)(const void *)page_cpu(from), from->flip ^ flip);
    else memset(page_cpu(p), 0, GUEST_PAGE);
    page_flush(n, p);
    if (n->cfg.trace_pages && !from) n->st.page_zero_ns += nvn2_now() - start, n->st.pages_zeroed++;
    return p;
}

static int move_block(PdirectNvn2 *n, Image *im, uint32_t block, Page *want) { // 0: no memory, and all is as it was
    Sparse *sp = im->sparse;
    if (sp->want[block] == want) return 1;
    if (n->moves == n->move_cap) {                                       // before anything is counted
        const uint32_t cap = n->move_cap ? n->move_cap * 2 : 4096;
        void *m = realloc(n->moved, cap * sizeof *n->moved);
        if (!m) return 0;
        n->moved = m, n->move_cap = cap;
    }
    Page *was = sp->want[block];
    if (was && !--was->wanted && !was->users && n->cfg.drop_pages) drop_page(n, was);   // the GPU never saw it
    if (want) want->wanted++;
    if (!want && sp->shown[block]) n->leaving++;
    if (sp->want[block] == sp->shown[block]) {                           // else it is on the list already
        n->moved[n->moves].image = im, n->moved[n->moves++].block = block;
    }
    return sp->want[block] = want, 1;
}
static void show_page(PdirectNvn2 *n, Image *im, uint64_t page) {        // what the game's page number `page` of the storage shows now
    Sparse *sp = im->sparse;
    const uint32_t layer = (uint32_t)(page / sp->stride), rel = (uint32_t)(page % sp->stride);
    if (layer >= im->key.d) return;
    uint32_t l = 0;
    while (l + 1 < sp->levels && rel >= sp->first[l + 1]) l++;
    if (rel >= sp->first[sp->levels]) return;
    const uint32_t t = rel - sp->first[l], x = t % sp->across[l] * sp->split_x, y = t / sp->across[l] * sp->split_y;
    const uint64_t at = im->key.addr + page * GUEST_PAGE;
    const int lent = im->asleep && nvn2_elsewhere(n, at, im->key.addr, im->key.addr + (uint64_t)sp->stride * im->key.d * GUEST_PAGE);
    const uint64_t physical = lent ? 0 : nvn2_physical(&n->mem, at);
    const PdirectPlane *p = &im->s.plane[0];
    const uint32_t down = (sp->block_first[l + 1] - sp->block_first[l]) / sp->block_across[l];
    for (uint32_t i = 0; i < (uint32_t)sp->split_x * sp->split_y; i++) {
        const uint32_t bx = x + i % sp->split_x, by = y + i / sp->split_x;
        if (bx >= sp->block_across[l] || by >= down) continue;
        const uint32_t flip = (uint32_t)pdirect_surface_offset(&im->s, 0, l, bx << p->block_w_log2, by << p->block_h_log2, layer, 0) & 0xffff;
        const uint64_t start = physical && n->cfg.trace_pages ? nvn2_now() : 0;
        Page *shows = physical ? page_for(n, im, physical, i, flip) : NULL;
        if (physical && n->cfg.trace_pages) n->st.page_for_ns += nvn2_now() - start;
        if (!move_block(n, im, layer * sp->blocks + sp->block_first[l] + by * sp->block_across[l] + bx, shows) || (physical && !shows)) sp->lacks = n->lacking = 1;
    }
}
int nvn2_same_sparse(const PdirectNvn2 *n, uint64_t a, uint64_t b) {
    for (uint32_t i = 0; i < n->sparses; i++) {
        const Image *im = n->sparse[i];
        const uint64_t lo = im->key.addr, bytes = (uint64_t)im->sparse->stride * im->key.d * GUEST_PAGE;
        if (a - lo < bytes && b - lo < bytes) return 1;
    }
    return 0;
}
void nvn2_sparse_moved(PdirectNvn2 *n, uint64_t guest, uint64_t size) {
    for (uint32_t i = 0; i < n->sparses; i++) {
        Image *im = n->sparse[i];
        const uint64_t bytes = (uint64_t)im->sparse->stride * im->key.d * GUEST_PAGE, end = im->key.addr + bytes;
        if (guest >= end || guest + size <= im->key.addr) continue;
        const uint64_t from = guest > im->key.addr ? guest : im->key.addr, to = guest + size < end ? guest + size : end;
        for (uint64_t at = from; at < to; at += GUEST_PAGE) show_page(n, im, (at - im->key.addr) / GUEST_PAGE);
    }
    if (n->cfg.drop_pages && !n->c && n->leaving >= 1024) nvn2_sparse_commit(n);   // 64 MiB: before others are made
}
static uint64_t block_gpu(const Image *im, uint32_t block) {
    const Sparse *sp = im->sparse;
    const uint32_t layer = block / sp->blocks, rel = block % sp->blocks;
    uint32_t l = 0;
    while (l + 1 < sp->levels && rel >= sp->block_first[l + 1]) l++;
    const uint32_t b = rel - sp->block_first[l], bx = b % sp->block_across[l], by = b / sp->block_across[l];
    const PdirectPlane *p = &im->s.plane[0];
    return im->gpu + (pdirect_surface_offset(&im->s, 0, l, bx << p->block_w_log2, by << p->block_h_log2, layer, 0) & ~0xffffull);
}
static void commit(PdirectNvn2 *n);
void nvn2_sparse_commit(PdirectNvn2 *n) {
    if (!n->moves && !n->untold) return;
    const uint64_t start = nvn2_now(), waited = n->waited_ns;
    commit(n);
    n->st.page_ns += nvn2_now() - start - (n->waited_ns - waited);
}
static void commit(PdirectNvn2 *n) {
    int leaving = 0;
    for (uint32_t i = 0; i < n->moves; i++) {
        Image *im = n->moved[i].image;
        const uint32_t b = n->moved[i].block;
        Page *now = im->sparse->shown[b];
        if (!now || now == im->sparse->want[b]) continue;
        leaving = 1;
        if (pdirect_sparse_unbind(n->d, block_gpu(im, b), GUEST_PAGE, n->last) && (!wait_idle(n) || pdirect_sparse_unbind(n->d, block_gpu(im, b), GUEST_PAGE, n->last))) return; // the list of those that leave is full
    }
    if (leaving && !wait_idle(n)) return;                                // another page can only follow when the first is gone
    uint32_t left = 0;
    for (uint32_t i = 0; i < n->moves; i++) {
        Image *im = n->moved[i].image;
        const uint32_t b = n->moved[i].block;
        Page *want = im->sparse->want[b];
        if (want == im->sparse->shown[b]) continue;
        const PdirectResult r = want ? pdirect_sparse_bind(n->d, block_gpu(im, b), GUEST_PAGE, &want->in->mem, want->at) : PDIRECT_OK;
        if (r) nvn2_log_once(n, 0x5001, "a sparse page could not be bound: %s", pdirect_result_name(r)), n->moved[left++] = n->moved[i]; // again next time; until then zeros
        else if (want) want->users++;
        Page *gone = im->sparse->shown[b];
        im->sparse->shown[b] = r ? NULL : want;
        if (gone && !--gone->users && !gone->wanted && n->cfg.drop_pages) drop_page(n, gone);
    }
    n->moves = left, n->leaving = 0;
    n->untold = pdirect_sparse_commit(n->d) != PDIRECT_OK;                 // the system refused: again before the next part, or what came shows zeros
    if (n->untold) nvn2_log_once(n, 0x5003, "the GPU was not told of sparse pages: %s", n->d->error);
}

static void undo_sparse(PdirectNvn2 *n, Image *im) {                     // what make_sparse had done when it failed; no page is shown yet
    Sparse *sp = im->sparse;
    if (!sp) return;
    if (im->gpu) pdirect_sparse_destroy(n->d, im->gpu, n->last), im->gpu = 0;
    if (sp->own.size) pdirect_mem_retire(n->d, &sp->own, n->last);
    free(sp->want), free(sp->shown), free(sp), im->sparse = NULL;
}
static int make_sparse(PdirectNvn2 *n, Image *im) {
    const Block nb = nvn2_block(im->tex.d.format);
    const PdirectPlane *p = &im->s.plane[0];
    uint32_t log2 = 0;
    while (1u << log2 < nb.bytes) log2++;
    if (im->key.type || log2 > 4 || im->key.samples > 1) return 0;       // 3D: not seen
    const uint32_t tw = (256u >> log2 / 2) * nb.bw, th = (256u >> (log2 + 1) / 2) * nb.bh;   // a page of the game's, in texels
    const uint32_t bw = 1u << (p->block_w_log2 + im->key.block), bh = 1u << (p->block_h_log2 + im->key.block);
    if (tw % bw || th % bh) return 0;
    Sparse *sp = calloc(1, sizeof *sp);
    if (!sp) return 0;
    im->sparse = sp;
    sp->split_x = (uint8_t)(tw / bw), sp->split_y = (uint8_t)(th / bh);
    for (uint32_t l = 0; l < im->key.levels; l++) {
        const uint32_t w = im->key.w >> l ? im->key.w >> l : 1, h = im->key.h >> l ? im->key.h >> l : 1;
        if (w < tw || h < th || l >= p->first_tail) break;
        sp->across[l] = (w + tw - 1) / tw;
        sp->first[l + 1] = sp->first[l] + sp->across[l] * ((h + th - 1) / th);
        sp->block_across[l] = (w + bw - 1) / bw;
        sp->block_first[l + 1] = sp->block_first[l] + sp->block_across[l] * ((h + bh - 1) / bh);
        sp->levels = l + 1;
    }
    if (!sp->levels) return 0;
    sp->stride = sp->first[sp->levels], sp->blocks = sp->block_first[sp->levels];
    sp->want = calloc((size_t)sp->blocks * im->key.d, sizeof *sp->want), sp->shown = calloc((size_t)sp->blocks * im->key.d, sizeof *sp->shown);
    Image **list = realloc(n->sparse, (n->sparses + 1) * sizeof *list);
    if (list) n->sparse = list;
    n->sparse_failed = n->submission ? n->submission : 1;                // until all that can fail has not
    if (!sp->want || !sp->shown || !list) return 0;
    PdirectResult r = pdirect_sparse_create(n->d, (im->s.bytes + CHUNK - 1) & ~(uint64_t)(CHUNK - 1), &im->gpu);
    if (r) return im->gpu = 0, nvn2_log(n, "no address space for %llu MiB of a sparse image", (unsigned long long)(im->s.bytes >> 20)), 0;
    // The small levels are not in the game's pages: they get memory of their own. One block holds all from first_tail on.
    for (uint32_t l = sp->levels; l < im->key.levels; l++) {
        const uint32_t w = im->key.w >> l ? im->key.w >> l : 1, h = im->key.h >> l ? im->key.h >> l : 1;
        const int tail = l >= p->first_tail;
        sp->block_across[l] = tail ? 1 : (w + bw - 1) / bw;
        sp->block_first[l + 1] = sp->block_first[l] + (tail ? l == p->first_tail || l == sp->levels : sp->block_across[l] * ((h + bh - 1) / bh));
    }
    const uint32_t own = sp->block_first[im->key.levels] - sp->blocks;
    if (own) {
        if (pdirect_mem_alloc(n->d, PDIRECT_HEAP_MAIN, (uint64_t)own * im->key.d * GUEST_PAGE, GUEST_PAGE, &sp->own)) return sp->own.size = 0, 0;
        memset(sp->own.cpu, 0, sp->own.size), nvn2_flush(n, &sp->own);
    }
    for (uint32_t layer = 0; layer < im->key.d; layer++)
        for (uint32_t l = sp->levels; l < im->key.levels; l++)
            for (uint32_t b = sp->block_first[l]; b < sp->block_first[l + 1]; b++) {
                const uint32_t k = b - sp->block_first[l], across = sp->block_across[l];
                const uint64_t to = pdirect_surface_offset(&im->s, 0, l, k % across << p->block_w_log2, k / across << p->block_h_log2, layer, 0) & ~0xffffull;
                if (pdirect_sparse_bind(n->d, im->gpu + to, GUEST_PAGE, &sp->own, ((uint64_t)layer * own + b - sp->blocks) * GUEST_PAGE)) return 0;
            }
    n->sparse[n->sparses++] = im, n->sparse_failed = 0;
    if (n->cfg.drop_pages) nvn2_leave_older(n, im->key.addr, (uint64_t)sp->stride * im->key.d * GUEST_PAGE);
    for (uint64_t page = 0; page < (uint64_t)sp->stride * im->key.d; page++) show_page(n, im, page);
    return 1;
}

PdirectResult pdirect_nvn2_page_texels(PdirectNvn2 *n, uint64_t physical, uint32_t sub, uint8_t format, const void *rows) {
    const PdirectFormatInfo i = pdirect_format_info(format);
    if (!i.bytes || physical & 0xfff) return PDIRECT_ERR_ARGUMENT;
    uint32_t log2 = 0;
    while (1u << log2 < i.bytes) log2++;
    const uint32_t w = 256u >> log2 / 2, h = 256u >> (log2 + 1) / 2;
    PdirectSurface s;
    if (!pdirect_surface_layout(&(PdirectSurfaceDesc){.format = format, .mips = 1, .samples = 1, .width = w << i.block_log2, .height = h << i.block_log2, .depth = 1}, &s) || s.bytes != GUEST_PAGE) return PDIRECT_ERR_ARGUMENT;
    _Static_assert(sizeof n->page_made == GUEST_PAGE, "one page");
    uint64_t *const made = n->page_made;
    const uint8_t kind = page_kind(&s);
    const uint32_t at = n->page_cap ? (uint32_t)page_hash(physical, sub, kind) & (n->page_cap - 1) : 0;
    int known = 0;
    pdirect_surface_write(&s, 0, 0, 0, (uint8_t *)made, rows, w * i.bytes);
    for (uint32_t k = at; n->page_cap && n->page[k]; k = (k + 1) & (n->page_cap - 1)) {
        Page *p = n->page[k];
        if (p->physical != physical || p->sub != sub || p->kind != kind) continue;
        turned((uint64_t *)(void *)page_cpu(p), made, p->flip), page_flush(n, p), known = 1;
    }
    if (known) return PDIRECT_OK;
    if (i.block_log2) {                                                  // zeros read as a missing page does
        uint32_t k = 0;
        while (k < GUEST_PAGE / 8 && !made[k]) k++;
        if (k == GUEST_PAGE / 8) return PDIRECT_OK;
    }
    Page *p = new_page(n, physical, sub, kind, 0);
    if (!p) return PDIRECT_ERR_MEMORY;
    memcpy(page_cpu(p), made, GUEST_PAGE), page_flush(n, p);
    return PDIRECT_OK;
}

// ---- texels in ----

static void put_rows(const Image *im, uint32_t level, uint32_t slice, const uint8_t *rows, uint32_t pitch) {
    pdirect_surface_write(&im->s, 0, level, slice, im->mem.cpu, rows, pitch);
}
typedef struct { const uint8_t *in; uint8_t *rgba, *bc7; uint32_t w, h, bw, bh, in_pitch, out_pitch; int srgb; } Astc;
static void astc_rows(void *arg, uint32_t i) {                           // one row of ASTC blocks
    const Astc *a = arg;
    const uint32_t y = i * a->bh, h = a->h - y < a->bh ? a->h - y : a->bh;
    nvn2_astc_decode(a->in + (uint64_t)i * a->in_pitch, a->w, h, a->bw, a->bh, a->srgb, a->rgba + (uint64_t)y * a->w * 4);
}
static void bc7_rows(void *arg, uint32_t i) {                            // one row of BC7 blocks
    const Astc *a = arg;
    const uint32_t y = i * 4;
    nvn2_bc7_encode(a->rgba + (uint64_t)y * a->w * 4, a->w, a->h - y < 4 ? a->h - y : 4, a->bc7 + (uint64_t)i * a->out_pitch);
}
static void in_parallel(PdirectNvn2 *n, void (*work)(void *, uint32_t), void *arg, uint32_t count) {
    if (n->host.parallel && count > 1) n->host.parallel(n->host.ctx, work, arg, count);
    else for (uint32_t i = 0; i < count; i++) work(arg, i);
}
// Rows of the game's format to rows of the image's, which block says is compressed. Returns the rows to use and their pitch.
static const uint8_t *convert(PdirectNvn2 *n, const PdirectNvn2FormatMap *f, const Block *b, int block, uint32_t w, uint32_t h, const uint8_t *rows, uint32_t *pitch) {
    if (f->kind == PDIRECT_NVN2_FMT_ASTC) {
        const uint32_t bx = (w + b->bw - 1) / b->bw, bx4 = (w + 3) / 4, by4 = (h + 3) / 4;
        uint8_t *rgba = nvn2_scratch(n, 2, (uint64_t)w * h * 4), *bc7 = block ? nvn2_scratch(n, 3, (uint64_t)bx4 * by4 * 16) : rgba;
        if (*pitch != bx * 16 || !rgba || !bc7) return NULL;
        Astc a = {rows, rgba, bc7, w, h, b->bw, b->bh, bx * 16, bx4 * 16, f->is_srgb};
        in_parallel(n, astc_rows, &a, (h + b->bh - 1) / b->bh);
        if (!block) return *pitch = w * 4, rgba;
        in_parallel(n, bc7_rows, &a, by4);
        *pitch = bx4 * 16;
        return bc7;
    }
    if (f->kind == PDIRECT_NVN2_FMT_RGB3_EXPAND) {
        const uint32_t from = b->bytes, to = from / 3 * 4;
        uint8_t *out = nvn2_scratch(n, 2, (uint64_t)w * h * to);
        if (!out) return NULL;
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < w; x++) {
                uint8_t *o = out + ((uint64_t)y * w + x) * to;
                memcpy(o, rows + (uint64_t)y * *pitch + x * from, from), memset(o + from, 0, to - from);
            }
        *pitch = w * to;
        return out;
    }
    return rows;
}
// What a texture's storage holds, in one number. No single changed word goes unnoticed: each step is a bijection of its lane.
// With test, the same pass finds out whether an ASTC texture has alpha: reading it a second time costs as much as the first.
enum { HASHED = 16 << 10 };                                              // a multiple of a block's 16 bytes
typedef struct { const uint8_t *in; uint64_t bytes, sum, *parts; uint32_t bw, bh; int test, alpha, any; } Hash;
__attribute__((target("aes"))) static uint64_t sum_of(const uint8_t *in, uint64_t bytes, uint32_t i) {   // of part i
    __m128i a[8];
    for (int k = 0; k < 8; k++) a[k] = _mm_set_epi64x(k + 2, i + 1);
    uint64_t at = 0;
    for (; at + 128 <= bytes; at += 128) {                               // a round of AES: 16 bytes in half a cycle
        _mm_prefetch((const char *)in + at + 1024, _MM_HINT_T0), _mm_prefetch((const char *)in + at + 1088, _MM_HINT_T0);
        for (int k = 0; k < 8; k++) a[k] = _mm_aesenc_si128(a[k], _mm_loadu_si128((const __m128i *)(const void *)(in + at + 16 * k)));
    }
    uint8_t last[128] = {0};
    memcpy(last, in + at, bytes - at);
    __m128i r = _mm_set_epi64x((int64_t)bytes, i);
    for (int k = 0; k < 8; k++) r = _mm_aesenc_si128(_mm_xor_si128(r, a[k]), _mm_loadu_si128((const __m128i *)(const void *)(last + 16 * k)));
    for (int k = 0; k < 3; k++) r = _mm_aesenc_si128(r, _mm_set1_epi8(0x5a));
    return (uint64_t)_mm_cvtsi128_si64(r) ^ (uint64_t)_mm_cvtsi128_si64(_mm_unpackhi_epi64(r, r));
}
static void hash_part(void *arg, uint32_t i) {
    Hash *h = arg;
    const uint64_t from = (uint64_t)i * HASHED, bytes = h->bytes - from < HASHED ? h->bytes - from : HASHED;
    const uint8_t *in = h->in + from;
    const uint64_t sum = sum_of(in, bytes, i);
    if (h->parts) h->parts[i] = sum;
    if (h->test && !__atomic_load_n(&h->alpha, __ATOMIC_RELAXED)) {
        const int is = nvn2_astc_opaque(in, bytes, h->bw, h->bh);
        if (is) __atomic_store_n(is < 0 ? &h->alpha : &h->any, 1, __ATOMIC_RELAXED);
    }
    __atomic_fetch_add(&h->sum, sum, __ATOMIC_RELAXED);
}
static uint32_t parts_of(uint64_t bytes) { return (uint32_t)((bytes + HASHED - 1) / HASHED); }
// A game writes a page or two of a large texture's storage, or next to it, and most of the time what was there already. Only the parts
// written since then are read again. Not after a doubt, nor when nobody watched: then more may have been written than was reported.
enum { FEW_PARTS = 64 };                                                 // more are better read by all helpers together
static uint64_t part_contents(PdirectNvn2 *n, Image *im, const PdirectNvn2Tex *t, uint32_t seen) { // as contents(); 0: not known this way
    const uint8_t *in = im->parts && im->contents && im->stored == t->mem && im->part_bytes == t->L.size ? nvn2_cpu(&n->mem, t->mem, t->L.size) : NULL;
    if (!in) return 0;
    const uint64_t begun = nvn2_now();
    const uint32_t parts = parts_of(t->L.size);
    int same = 1;
    for (uint32_t i = 0; (i = nvn2_written_parts(&n->mem, t->mem, t->L.size, seen, HASHED, i)) < parts; i++) {
        const uint64_t from = (uint64_t)i * HASHED, bytes = t->L.size - from < HASHED ? t->L.size - from : HASHED;
        if (n->host.guest_read) n->host.guest_read(n->host.ctx, t->mem + from, bytes);
        const uint64_t sum = sum_of(in + from, bytes, i);
        if (sum != im->parts[i]) im->parts[i] = sum, same = 0;
        n->st.hash_bytes += bytes;
    }
    uint64_t sum = im->contents;
    if (!same) {
        sum = 0;
        for (uint32_t i = 0; i < parts; i++) sum += im->parts[i];
        if (!sum) sum = 1;
    }
    const uint64_t took = nvn2_now() - begun;
    n->st.resolve_ns += took, n->st.hash_ns += took, n->st.hashes++, n->st.part_checks++;
    return sum;
}
static int few_parts(const PdirectNvn2 *n, const Image *im, const PdirectNvn2Tex *t, uint32_t seen) { // part_contents will do, without the helpers
    if (!im->parts || im->doubt || im->unwatched || im->part_bytes != t->L.size || !nvn2_cpu(&n->mem, t->mem, t->L.size)) return 0;
    const uint32_t parts = parts_of(t->L.size);
    uint32_t written = 0;
    for (uint32_t i = 0; written <= FEW_PARTS && (i = nvn2_written_parts(&n->mem, t->mem, t->L.size, seen, HASHED, i)) < parts; i++) written++;
    return written <= FEW_PARTS;
}
static void keep_parts(Image *im, uint64_t *parts, uint64_t bytes) { free(im->parts), im->parts = parts, im->part_bytes = bytes; }
static uint64_t *opaque_answer(PdirectNvn2 *n, const Block *b, uint64_t *holds) { // by contents: textures come and go
    enum { KNOWN = 8192 };
    if (!n->opaque) n->opaque = calloc(KNOWN, 8);
    if (*holds) *holds += (uint64_t)(b->bw << 8 | b->bh) << 40;
    return n->opaque && *holds ? &n->opaque[*holds >> 1 & (KNOWN - 1)] : NULL;
}
// When a scene begins, one submission brings hundreds of textures, most too small to be shared among threads, and each was hashed when its
// draw came: 50 to 70 ms. So the third hash of a submission looks through the rest of its operations for textures that will need theirs,
// and all helpers hash those together. The GPU has nothing to do with it, and what the game writes meanwhile is reported as ever.
enum { AHEAD = 2048, AHEAD_AFTER = 3, AHEAD_PART = 8 };                  // AHEAD_PART: of HASHED bytes, what a helper takes at once
static Image *find_image(const PdirectNvn2 *n, const ImageKey *k);
typedef struct { Hash *h; struct { uint32_t hash, from, to; } *part; } AheadWork;
static void ahead_part(void *arg, uint32_t i) {
    const AheadWork *w = arg;
    for (uint32_t k = w->part[i].from; k < w->part[i].to; k++) hash_part(&w->h[w->part[i].hash], k);
}
static void ahead_add(PdirectNvn2 *n, const PdirectNvn2Tex *t, int test) {
    if (n->aheads < AHEAD && t->L.size) n->ahead[n->aheads++] = (struct Ahead){.mem = t->mem, .bytes = t->L.size, .test = (uint8_t)test, .alpha = nvn2_block(t->d.format).bw, .any = nvn2_block(t->d.format).bh};
}
static void ahead_slot(PdirectNvn2 *n, uint32_t i) {
    if (i >= n->cfg.textures || n->ahead_slot[i] == n->submission) return;
    n->ahead_slot[i] = n->submission;
    const PdirectNvn2Tex *t = &n->slot[i].t;
    ImageKey k;
    PdirectSurfaceDesc d;
    PdirectNvn2FormatMap f;
    if (!n->slot[i].used || t->mem == n->ahead[0].mem || !describe(n, t, &k, &d, &f) || k.sparse || !nvn2_is_mirrored(n, t, &f)) return;
    const Image *im = find_image(n, &k);
    if (!im) {                                                           // as create()
        if (n->cfg.gpu_upload && n->cfg.astc_bc1 && f.kind == PDIRECT_NVN2_FMT_ASTC && k.block && !k.type && k.w < 4096 && k.h < 4096) ahead_add(n, t, 1);
    } else if (im->checked != n->submission && im->contents && (im->doubt || nvn2_last_write(&n->mem, t->mem, t->L.size) > im->seen_write) && !few_parts(n, im, t, im->seen_write)) ahead_add(n, t, 0);
}
static void ahead_walk(PdirectNvn2 *n, const void *log, int depth) {
    for (const PdirectNvn2OpHdr *h = log; h && h->op != PDIRECT_NVN2_OP_END && h->op < PDIRECT_NVN2_OP_COUNT && n->aheads < AHEAD;) {
        uint64_t target;
        if (h->op == PDIRECT_NVN2_OP_JUMP) { memcpy(&target, h + 1, 8), h = (const void *)(uintptr_t)target; continue; }
        if (h->size < sizeof *h) return;                                 // run() will say so
        if (h->op == PDIRECT_NVN2_OP_CALL && depth < 8) memcpy(&target, h + 1, 8), ahead_walk(n, (const void *)(uintptr_t)target, depth + 1);
        else if (h->op == PDIRECT_NVN2_OP_BIND_TEX) {
            const PdirectNvn2OpBindHandles *b = (const void *)(h + 1);
            for (int i = 0; i < b->n && i < 32; i++) {
                uint64_t v;
                memcpy(&v, (const uint8_t *)b->h + 8 * i, 8);
                if (v) ahead_slot(n, (uint32_t)(v & 0xfffff));
            }
        }
        h = (const void *)((const uint8_t *)h + ((h->size + 7) & ~7u));
    }
}
static void look_ahead(PdirectNvn2 *n, const PdirectNvn2Tex *t, int test) {
    if (!n->ahead) n->ahead = malloc(AHEAD * sizeof *n->ahead);
    if (!n->ahead_slot) n->ahead_slot = calloc(n->cfg.textures, sizeof *n->ahead_slot);
    if (!n->ahead || !n->ahead_slot) return;
    ahead_add(n, t, test);                                               // the first: ahead_slot leaves it out
    for (int s = 0; s < STAGES; s++)                                     // bound already, for this draw or a later one
        for (int i = 0; i < TEXTURES; i++) if (n->s->handle[s].t[i]) ahead_slot(n, (uint32_t)(n->s->handle[s].t[i] & 0xfffff));
    ahead_walk(n, n->op_at, n->op_depth);
    for (int d = n->op_depth; d-- > 0;) ahead_walk(n, n->op_back[d], d);
    for (uint32_t i = 0; i < n->log_left; i++) ahead_walk(n, n->logs[i], 0);
    Hash *h = calloc(n->aheads, sizeof *h);
    uint32_t parts = 0, made = 0;
    for (uint32_t i = 0; i < n->aheads; i++) parts += (uint32_t)((n->ahead[i].bytes + AHEAD_PART * HASHED - 1) / (AHEAD_PART * HASHED));
    AheadWork w = {.h = h, .part = malloc(parts * sizeof *w.part)};
    if (!h || !w.part) { free(h), free(w.part), n->aheads = 0; return; }
    for (uint32_t i = 0; i < n->aheads; i++) {
        struct Ahead *a = &n->ahead[i];
        h[i] = (Hash){.in = nvn2_cpu(&n->mem, a->mem, a->bytes), .bytes = a->bytes, .bw = a->alpha, .bh = a->any, .test = a->test, .parts = a->parts = malloc(parts_of(a->bytes) * sizeof *a->parts)};
        a->writes = nvn2_last_write(&n->mem, a->mem, a->bytes);
        if (!h[i].in) { a->bytes = 0; continue; }
        if (n->host.guest_read) n->host.guest_read(n->host.ctx, a->mem, a->bytes);
        const uint32_t all = (uint32_t)((a->bytes + HASHED - 1) / HASHED);
        for (uint32_t at = 0; at < all; at += AHEAD_PART) w.part[made].hash = i, w.part[made].from = at, w.part[made++].to = at + AHEAD_PART < all ? at + AHEAD_PART : all;
    }
    in_parallel(n, ahead_part, &w, made);
    for (uint32_t i = 0; i < n->aheads; i++) {
        struct Ahead *a = &n->ahead[i];
        a->sum = h[i].sum ? h[i].sum : 1, a->alpha = (uint8_t)h[i].alpha, a->any = (uint8_t)h[i].any;
        if (a->bytes) n->st.hashes++, n->st.hash_bytes += a->bytes;
    }
    free(h), free(w.part);
}
static struct Ahead *known_ahead(PdirectNvn2 *n, const PdirectNvn2Tex *t, int test) {
    if (n->looked != n->submission) {
        for (uint32_t i = 0; i < n->aheads; i++) free(n->ahead[i].parts);
        n->looked = n->submission, n->hashed = n->aheads = 0;
    }
    if (++n->hashed == AHEAD_AFTER && n->op_at) look_ahead(n, t, test);
    for (uint32_t i = 0; i < n->aheads; i++) {
        struct Ahead *a = &n->ahead[i];
        if (a->mem == t->mem && a->bytes == t->L.size && a->test >= test) return nvn2_last_write(&n->mem, a->mem, a->bytes) == a->writes ? a : NULL;
    }
    return NULL;
}
static uint64_t contents(PdirectNvn2 *n, Image *im, const PdirectNvn2Tex *t, int test) { // 0: not known. test: opaque() will be asked next
    const Block b = nvn2_block(t->d.format);
    const uint64_t begun = nvn2_now();
    struct Ahead *a = known_ahead(n, t, test);
    keep_parts(im, NULL, 0);
    if (a) {
        keep_parts(im, a->parts, a->bytes), a->parts = NULL;
        if (test) {
            uint64_t key = a->sum, *known = opaque_answer(n, &b, &key);
            if (known) *known = (key & ~1ull) | (uint64_t)(!a->alpha && a->any);
        }
        const uint64_t took = nvn2_now() - begun;
        n->st.resolve_ns += took, n->st.hash_ns += took;
        return a->sum;
    }
    Hash h = {.in = nvn2_cpu(&n->mem, t->mem, t->L.size), .bytes = t->L.size, .bw = b.bw, .bh = b.bh, .test = test};
    if (!h.in) return 0;
    const uint64_t start = begun;
    if (n->host.guest_read) n->host.guest_read(n->host.ctx, t->mem, t->L.size);
    const uint32_t parts = parts_of(h.bytes);
    keep_parts(im, h.parts = malloc(parts * sizeof *h.parts), h.bytes);
    if (parts >= 8) in_parallel(n, hash_part, &h, parts);
    else for (uint32_t i = 0; i < parts; i++) hash_part(&h, i);
    const uint64_t sum = h.sum ? h.sum : 1, took = nvn2_now() - start;
    if (test) {
        uint64_t key = sum, *known = opaque_answer(n, &b, &key);
        if (known) *known = (key & ~1ull) | (uint64_t)(!h.alpha && h.any);
    }
    n->st.resolve_ns += took, n->st.hash_ns += took, n->st.hashes++, n->st.hash_bytes += h.bytes;
    return sum;
}
// Without memory for the way there an image would stay as it is until the game writes its storage again, which it may never do. So it is
// in doubt: the next submission that uses it reads all of it again. One that fails time after time is tried less often: each time costs.
// What the GPU wrote into it since stays.
void nvn2_image_lost(PdirectNvn2 *n, Image *im) {
    if (!im->mirrored || im->sparse || im->gpu_wrote) return;
    if (im->lost_at != n->submission || !im->tries) im->lost_at = n->submission, im->tries = (uint8_t)(im->tries < 255 ? im->tries + 1 : 255);
    im->doubt = 1, im->contents = 0, keep_parts(im, NULL, 0);
}
enum { TRIES = 4 };                                                      // tries in submissions that follow each other
static int too_early(const PdirectNvn2 *n, const Image *im) {            // to try again; also where this submission got no memory for a texture before
    return im->tries && (n->stage_failed == n->submission + 1 || (im->tries >= TRIES && n->submission - im->lost_at < AGAIN));
}
static int upload(PdirectNvn2 *n, Image *im, const PdirectNvn2FormatMap *f) { // all of it? BC1 needs the GPU: its caller sees to that
    const PdirectNvn2Tex *t = &im->tex;
    const Block b = nvn2_block(t->d.format);
    const uint32_t layers = nvn2_layers(&t->d), levels = t->d.levels ? t->d.levels : 1;
    const uint64_t start = nvn2_now();
    int whole = 1;
    if (n->host.guest_read) n->host.guest_read(n->host.ctx, t->mem, t->L.size);
    const int astc = nvn2_recodes(n, im, f);
    if (astc || nvn2_takes_rows(n, im, f, &b)) {
        for (uint32_t layer = 0; layer < layers; layer++)
            for (uint32_t l = 0; l < levels; l++) {
                const uint32_t w = im->key.w >> l ? im->key.w >> l : 1, h = im->key.h >> l ? im->key.h >> l : 1, d = im->key.type && im->key.d >> l ? im->key.d >> l : 1;
                uint64_t gpu, bytes = (uint64_t)((w + b.bw - 1) / b.bw) * ((h + b.bh - 1) / b.bh) * b.bytes;
                for (uint32_t z = 0; z < d; z++) {
                    uint8_t *in = nvn2_stage(n, bytes, &gpu);
                    const int read = in && nvn2_blocks(n, t, l, im->key.type ? z : layer, 0, 0, w, h, in, gpu);
                    if (read && nvn2_recode(n, im, l, layer + z, 0, 0, w, h, &b, astc ? f->is_srgb : -1, gpu)) continue;
                    whole = 0, n->st.skipped_ops++;
                    nvn2_log_once(n, 0xb000000 + (uint64_t)t->d.format, "texels that were not taken over: format 0x%x, %u x %u, level %u: %s", t->d.format, im->key.w, im->key.h, l, !in ? "no staging memory" : !read ? "the storage" : "no job");
                }
            }
        goto done;
    }
    if (nvn2_is_linear(&t->d)) {
        const uint32_t stride = nvn2_linear_stride(&t->d), rows = (t->d.height + b.bh - 1) / b.bh;
        uint8_t *in = nvn2_scratch(n, 0, (uint64_t)stride * rows);
        uint32_t pitch = stride;
        if (in && !nvn2_copy_out(&n->mem, t->mem, in, (uint64_t)stride * rows)) return 1;   // no storage: nothing to take over
        const uint8_t *out = in ? convert(n, f, &b, im->key.block, t->d.width, t->d.height, in, &pitch) : NULL;
        if (out) put_rows(im, 0, 0, out, pitch);
        else whole = 0;
    } else {
        const uint64_t size = t->L.layer_size;
        uint8_t *in = nvn2_scratch(n, 0, size);
        whole = in || !size;                                             // a texture without a layout has no storage
        for (uint32_t layer = 0; in && layer < layers; layer++) {
            if (!nvn2_copy_out(&n->mem, t->mem + layer * size, in, size)) continue;         // no storage: nothing to take over
            for (uint32_t l = 0; l < levels; l++) {
                Level lv;
                if (!nvn2_level(&t->d, &t->L, l, &lv) || lv.offset >= size) break;
                uint8_t *rows = nvn2_scratch(n, 1, (uint64_t)lv.row_bytes * lv.rows);
                const uint32_t w = im->key.w >> l ? im->key.w >> l : 1, h = im->key.h >> l ? im->key.h >> l : 1;
                whole &= rows != NULL;
                for (uint32_t z = 0; rows && z < lv.slices; z++) {
                    uint32_t pitch = lv.row_bytes;
                    nvn2_untile(&lv, z, in + lv.offset, rows, pitch);
                    const uint8_t *out = convert(n, f, &b, im->key.block, w, h, rows, &pitch);
                    if (out) put_rows(im, l, layer + z, out, pitch);
                    else whole = 0;
                }
            }
        }
    }
    nvn2_flush(n, &im->mem);
    if (!whole) n->st.skipped_ops++, nvn2_log_once(n, 0xc000000 + (uint64_t)t->d.format, "texels the CPU did not take over: format 0x%x, %u x %u", t->d.format, im->key.w, im->key.h);
done:
    n->st.resolve_ns += nvn2_now() - start, n->st.upload_ns += nvn2_now() - start;
    if (!whole) return nvn2_image_lost(n, im), 0;
    im->tries = 0;
    n->st.uploads++, n->st.upload_bytes += t->L.size;
    return 1;
}

// ---- images ----

static uint32_t bucket(const PdirectNvn2 *n, const ImageKey *k) { return (uint32_t)hash_of(k, sizeof *k) & (n->image_cap - 1); }
uint8_t nvn2_format(const Image *im, int format) {
    PdirectNvn2FormatMap m;
    return pdirect_nvn2_format_map(format, &m) && m.pdirect_fmt && pdirect_format_info((uint8_t)m.pdirect_fmt).bytes == im->bytes ? (uint8_t)m.pdirect_fmt : im->s.desc.format;
}
static Image *find_image(const PdirectNvn2 *n, const ImageKey *k) {
    if (!n->image_cap) return NULL;
    for (Image *i = n->image[bucket(n, k)]; i; i = i->next)
        if (!memcmp(&i->key, k, sizeof *k)) return i;
    return NULL;
}
Image *nvn2_find_image(PdirectNvn2 *n, const PdirectNvn2Tex *t) {
    ImageKey k;
    PdirectSurfaceDesc d;
    PdirectNvn2FormatMap f;
    return describe(n, t, &k, &d, &f) ? find_image(n, &k) : NULL;
}
enum { OPAQUE = 32 << 10 };
typedef struct { const uint8_t *in; uint64_t bytes; uint32_t bw, bh; int alpha, any; } Opaque;
static void opaque_part(void *arg, uint32_t i) {
    Opaque *o = arg;
    const uint64_t at = (uint64_t)i * OPAQUE;
    if (__atomic_load_n(&o->alpha, __ATOMIC_RELAXED)) return;
    const int r = nvn2_astc_opaque(o->in + at, o->bytes - at < OPAQUE ? o->bytes - at : OPAQUE, o->bw, o->bh);
    if (r < 0) __atomic_store_n(&o->alpha, 1, __ATOMIC_RELAXED);
    else if (r) __atomic_store_n(&o->any, 1, __ATOMIC_RELAXED);
}
// Whether an ASTC texture fits into BC1. Larger ones (4096) are mostly there to be copied from, into images that have BC7.
static int looks_opaque(PdirectNvn2 *n, const PdirectNvn2Tex *t) {
    const Block b = nvn2_block(t->d.format);
    const uint8_t *in = nvn2_cpu(&n->mem, t->mem, t->L.size);
    if (!in) return 0;
    if (n->host.guest_read) n->host.guest_read(n->host.ctx, t->mem, t->L.size);
    Opaque o = {in, t->L.size, b.bw, b.bh, 0, 0};
    if (t->L.size >= 256 << 10) in_parallel(n, opaque_part, &o, (uint32_t)((t->L.size + OPAQUE - 1) / OPAQUE));
    else return nvn2_astc_opaque(in, t->L.size, b.bw, b.bh) == 1;
    return !o.alpha && o.any;
}
static int opaque(PdirectNvn2 *n, const PdirectNvn2Tex *t, uint64_t holds) {
    const Block b = nvn2_block(t->d.format);
    uint64_t *known = opaque_answer(n, &b, &holds);
    if (known && *known >> 1 == holds >> 1) return *known & 1;
    const uint64_t start = nvn2_now();
    const int is = looks_opaque(n, t);
    n->st.opaque_ns += nvn2_now() - start;
    if (known) *known = (holds & ~1ull) | (uint64_t)is;
    return is;
}
static void drop(PdirectNvn2 *n, Image *im);
static void bury(PdirectNvn2 *n, const Image *by);
static void unlink_image(PdirectNvn2 *n, Image *im) {
    Image **at = &n->image[bucket(n, &im->key)];
    while (*at && *at != im) at = &(*at)->next;
    if (*at) *at = im->next;
}
// An image that is gone stays an Image without a serial number: a texture slot that still points to it can tell.
static void spare(PdirectNvn2 *n, Image *im) { if (n->dozing == im) n->dozing = NULL; im->serial = 0, keep_parts(im, NULL, 0), im->next = n->image_spare, n->image_spare = im; }
static Image *create(PdirectNvn2 *n, const PdirectNvn2Tex *t, const ImageKey *k, const PdirectSurfaceDesc *d, const PdirectNvn2FormatMap *f) {
    if (n->images >= n->image_cap / 2) {
        const uint32_t cap = n->image_cap ? n->image_cap * 2 : 1024, was = n->image_cap;
        Image **old = n->image, **table = calloc(cap, sizeof *table);
        if (!table) return NULL;
        n->image = table, n->image_cap = cap;
        for (uint32_t i = 0; i < was; i++)
            for (Image *im = old[i], *next; im; im = next) next = im->next, im->next = table[bucket(n, &im->key)], table[bucket(n, &im->key)] = im;
        free(old);
    }
    Image *im = n->image_spare;
    if (im) n->image_spare = im->next, memset(im, 0, sizeof *im);
    else im = calloc(1, sizeof *im);
    if (!im) return NULL;
    im->key = *k, im->tex = *t, im->stored = t->mem, im->stored_bytes = t->L.size, im->direct = nvn2_range(&n->mem, t->mem) != NULL, im->mirrored = (uint8_t)nvn2_is_mirrored(n, t, f);
    PdirectSurfaceDesc own = *d;
    im->bytes = 8;
    // Hashed before it is read, and only where the answer helps now: a scene brings hundreds of textures at once, few are written again.
    const int small = n->cfg.astc_bc1 && im->mirrored && nvn2_recodes(n, im, f) && f->kind == PDIRECT_NVN2_FMT_ASTC && k->block && !k->sparse && !k->type && k->w < 4096 && k->h < 4096;
    const uint64_t holds = small && n->cfg.gpu_upload ? contents(n, im, t, 1) : 0;
    if (small && opaque(n, t, holds))
        own.format = own.format == PDIRECT_FORMAT_BC7_SRGB ? PDIRECT_FORMAT_BC1_SRGB : PDIRECT_FORMAT_BC1_UNORM;
    im->bytes = pdirect_format_info(own.format).bytes;
    if (!pdirect_surface_layout(&own, &im->s)) {
        nvn2_log_once(n, 0x1000 + (uint64_t)t->d.format, "no image for format 0x%x, %u x %u x %u, %u levels", t->d.format, d->width, d->height, d->depth, d->mips);
        spare(n, im);
        return NULL;
    }
    if (k->sparse) {
        if (n->sparse_failed && n->submission - n->sparse_failed < AGAIN) return spare(n, im), NULL;   // as below
        if (!make_sparse(n, im)) return undo_sparse(n, im), nvn2_log_once(n, 0x2000 + (uint64_t)t->d.format, "no sparse image for format 0x%x, %u x %u", t->d.format, d->width, d->height), spare(n, im), NULL;
    } else {
        // A failure costs milliseconds, and a game asks again at every draw: the next try is AGAIN submissions later, when what was idle is gone.
        const int wait = n->starved && im->s.bytes >= n->starved_bytes && n->submission - n->starved < AGAIN;
        if (wait || pdirect_mem_alloc(n->d, PDIRECT_HEAP_MAIN, im->s.bytes, im->s.align, &im->mem)) {
            if (!wait) {
                if (!n->starved || n->submission - n->starved >= AGAIN || im->s.bytes < n->starved_bytes) n->starved_bytes = im->s.bytes;
                n->starved = n->submission ? n->submission : 1;
                nvn2_log_once(n, 0x3000, "no memory for an image of %llu bytes: %s", (unsigned long long)im->s.bytes, n->d->error);
            }
            return spare(n, im), NULL;
        }
        im->gpu = im->mem.gpu;
        const struct Gone *g = gone_at(n, im->key.addr);
        if (g->addr == im->key.addr && g->addr && n->submission - g->at < REMADE) n->st.remade++;
        const Block b = nvn2_block(t->d.format);
        const int filled = im->mirrored && (nvn2_recodes(n, im, f) || nvn2_takes_rows(n, im, f, &b)), later = !filled && !im->mirrored && nvn2_zero_later(n, im);
        if (!filled && !later) memset(im->mem.cpu, 0, im->s.bytes);
        if (im->s.htile_bytes) {
            uint32_t *h = (uint32_t *)(void *)(im->mem.cpu + im->s.htile_offset);
            for (uint64_t i = 0; i < im->s.htile_bytes / 4; i++) h[i] = 0xfffff3ff;        // as pdirect_init_htile
            im->htile_fresh = 1;
        }
        if (im->mirrored && n->host.guest_watch) n->host.guest_watch(n->host.ctx, t->mem, t->L.size);
        if (im->mirrored) im->seen_write = nvn2_last_write(&n->mem, t->mem, t->L.size), im->contents = holds;
        if (im->mirrored && !upload(n, im, f) && filled && !nvn2_zero_later(n, im)) memset(im->mem.cpu, 0, im->s.bytes), nvn2_flush(n, &im->mem);   // not what lay in this memory before
        if (!im->mirrored && !later) nvn2_flush(n, &im->mem);
        else if (!im->mirrored && im->s.htile_bytes) nvn2_flush(n, &(PdirectMem){im->mem.cpu + im->s.htile_offset, im->mem.gpu + im->s.htile_offset, im->s.htile_bytes});
    }
    im->next = n->image[bucket(n, k)], n->image[bucket(n, k)] = im;
    if (!im->mirrored && !k->sparse) {
        if (n->places == n->place_cap) {
            const uint32_t cap = n->place_cap ? n->place_cap * 2 : 256;
            struct Placed *p = realloc(n->placed, cap * sizeof *p);
            if (p) n->placed = p, n->place_cap = cap;
        }
        if (n->places < n->place_cap) n->placed[n->places++] = (struct Placed){t->mem, t->mem + t->L.size, im, 0}, im->place = n->places;
    }
    n->images++, n->st.images++, n->st.image_bytes += im->mem.size, im->serial = ++n->serials;
    return im;
}
static Image *make_image(PdirectNvn2 *n, const PdirectNvn2Tex *t, const ImageKey *k, const PdirectSurfaceDesc *d, const PdirectNvn2FormatMap *f) {
    const uint64_t start = nvn2_now(), resolved = n->st.resolve_ns;
    Image *im = create(n, t, k, d, f);
    n->st.image_ns += nvn2_now() - start - (n->st.resolve_ns - resolved);
    return im;
}

static void watch_again(PdirectNvn2 *n, Image *im, const PdirectNvn2Tex *t) {
    if (im->unwatched && n->host.guest_watch) n->host.guest_watch(n->host.ctx, t->mem, t->L.size);
    im->unwatched = 0;
}
Image *nvn2_image(PdirectNvn2 *n, const PdirectNvn2Tex *t) {
    ImageKey k;
    PdirectSurfaceDesc d;
    PdirectNvn2FormatMap f;
    if (!describe(n, t, &k, &d, &f)) return NULL;
    Image *im = find_image(n, &k);
    if (!im) im = make_image(n, t, &k, &d, &f);
    if (!im || im->checked == n->submission) return im;
    im->checked = n->submission, im->released = 0;
    if (im->dead) im->dead = 0, n->placed[im->place - 1].dead = 0;
    if (im->asleep) im->asleep = 0, nvn2_sparse_moved(n, im->key.addr, (uint64_t)im->sparse->stride * im->key.d * GUEST_PAGE);
    if (im->mirrored && !too_early(n, im)) {
        // The CPU wrote after what the image holds. No waiting: a game writes to a texture's storage when the GPU has read it, and
        // what it did not write comes out as it was.
        const uint32_t seen = im->seen_write;
        const int sure = !im->doubt && !im->unwatched, written = nvn2_written_since(&n->mem, t->mem, t->L.size, &im->seen_write) || im->doubt;
        im->doubt = 0;
        watch_again(n, im, t);                                           // before anything is read
        if (written) {
            uint64_t holds = 0;
            if (n->cfg.gpu_upload && !im->sparse) {
                if (sure && few_parts(n, im, t, seen)) holds = part_contents(n, im, t, seen);
                if (!holds) holds = contents(n, im, t, 0);
            }
            if (holds && holds == im->contents) return n->st.same_uploads++, im;   // a neighbour on its pages, or the same again
            im->contents = holds;
            if (im->bytes != k.bytes && !(n->c && opaque(n, t, holds))) {                 // no longer without alpha
                unlink_image(n, im), drop(n, im);
                im = make_image(n, t, &k, &d, &f);
                if (im) im->checked = n->submission;
                return im;
            }
            im->tex = *t, im->stored = t->mem, im->stored_bytes = t->L.size, im->gpu_wrote = 0;
            upload(n, im, &f);
        }
    }
    return im;
}
void nvn2_image_gpu_wrote(PdirectNvn2 *n, Image *i) {                    // from now on only a later CPU write brings the storage back
    i->htile_fresh = 0, i->gpu_wrote = 1, i->doubt = 0, i->tries = 0;
    if (!i->mirrored && i->wrote != n->submission) i->wrote = n->submission, bury(n, i);
    if (i->mirrored) {
        const uint32_t last = nvn2_last_write(&n->mem, i->tex.mem, i->tex.L.size);
        if (i->unwatched || last != i->seen_write) keep_parts(i, NULL, 0);   // the storage may differ from what they say
        watch_again(n, i, &i->tex), i->seen_write = last;
    }
    if (i->mirrored && !i->contents && n->cfg.gpu_upload && !i->sparse) i->contents = contents(n, i, &i->tex, 0);   // or a neighbour's write would undo the GPU's
    if (!n->cfg.write_back || i->back || !i->mirrored || !nvn2_is_linear(&i->tex.d)) return;
    if (n->backs == n->back_cap) {
        const uint32_t cap = n->back_cap ? n->back_cap * 2 : 64;
        Image **b = realloc(n->back, cap * sizeof *b);
        if (!b) return;
        n->back = b, n->back_cap = cap;
    }
    n->back[n->backs++] = i, i->back = 1;
}
enum { BAND = 32 };                                                      // rows of blocks for one thread at a time
typedef struct Untile { Level l; const uint8_t *in; uint8_t *out; uint64_t gpu; uint32_t slice, x, y, row, rows; } Untile;
static void untile_band(void *arg, uint32_t i) {
    const Untile *u = arg;
    const uint32_t from = i * BAND, count = u->rows - from < BAND ? u->rows - from : BAND;
    nvn2_untile_part(&u->l, u->slice, u->in, u->x, u->y + from, u->row, count, u->out + (uint64_t)from * u->row, u->row);
}
// A scene brings hundreds of textures in one submission. Their pieces are collected and shared out at its end: the GPU needs them
// only then, and most textures alone are too small to share.
static void untile_piece(void *arg, uint32_t i) {
    const Untile *u = &((const Untile *)arg)[i];
    nvn2_untile_part(&u->l, u->slice, u->in, u->x, u->y, u->row, u->rows, u->out, u->row);
}
static int put_off(PdirectNvn2 *n, const Untile *u) {
    const uint32_t pieces = (u->rows + BAND - 1) / BAND;
    if (n->laters + pieces > n->later_cap) {
        const uint32_t cap = (n->laters + pieces) * 2 + 256;
        Untile *l = realloc(n->later, cap * sizeof *l);
        if (!l) return 0;
        n->later = l, n->later_cap = cap;
    }
    for (uint32_t i = 0; i < pieces; i++) {
        Untile *p = &n->later[n->laters++];
        *p = *u, p->y += i * BAND, p->out += (uint64_t)i * BAND * u->row, p->gpu += (uint64_t)i * BAND * u->row;
        p->rows = u->rows - i * BAND < BAND ? u->rows - i * BAND : BAND;
    }
    return 1;
}
void nvn2_untile_later(PdirectNvn2 *n) {
    if (!n->laters) return;
    const uint64_t start = nvn2_now();
    in_parallel(n, untile_piece, n->later, n->laters);
    for (uint32_t i = 0; i < n->laters; i++) nvn2_flush(n, &(PdirectMem){n->later[i].out, n->later[i].gpu, (uint64_t)n->later[i].row * n->later[i].rows});
    const uint64_t took = nvn2_now() - start;
    n->laters = 0, n->st.resolve_ns += took, n->st.untile_ns += took;
}
int nvn2_blocks(PdirectNvn2 *n, const PdirectNvn2Tex *t, uint32_t level, uint32_t slice, uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint8_t *rows, uint64_t gpu) {
    const Block b = nvn2_block(t->d.format);
    if (!b.bytes || x % b.bw || y % b.bh) return 0;
    const uint32_t row = (w + b.bw - 1) / b.bw * b.bytes, by = (h + b.bh - 1) / b.bh;
    if (nvn2_is_linear(&t->d)) {
        const uint32_t stride = nvn2_linear_stride(&t->d);
        if (level || slice) return 0;
        for (uint32_t i = 0; i < by; i++)
            if (!nvn2_copy_out(&n->mem, t->mem + (uint64_t)(y / b.bh + i) * stride + x / b.bw * b.bytes, rows + (uint64_t)i * row, row)) return 0;
        if (gpu) nvn2_flush(n, &(PdirectMem){rows, gpu, (uint64_t)row * by});
        return 1;
    }
    Level l;
    if (!nvn2_level(&t->d, &t->L, level, &l)) return 0;
    const int is3d = t->d.target == PDIRECT_NVN2_TARGET_3D;
    const uint64_t at = t->mem + (is3d ? 0 : slice * t->L.layer_size) + l.offset, size = nvn2_level_bytes(&l);
    if (x / b.bw * b.bytes + row > l.row_bytes || y / b.bh + by > l.rows || (is3d && slice >= l.slices)) return 0;
    const uint8_t *in = nvn2_cpu(&n->mem, at, size);
    uint8_t *whole = NULL;
    if (!in) {
        whole = nvn2_scratch(n, 0, size);
        if (!whole || !nvn2_copy_out(&n->mem, at, whole, size)) return 0;
        in = whole;
    }
    Untile u = {l, in, rows, gpu, is3d ? slice : 0, x / b.bw * b.bytes, y / b.bh, row, by};
    if (gpu && !whole && put_off(n, &u)) return 1;
    if ((uint64_t)row * by >= 2 << 20) in_parallel(n, untile_band, &u, (by + BAND - 1) / BAND);
    else nvn2_untile_part(&l, u.slice, in, u.x, u.y, row, by, rows, row);
    if (gpu) nvn2_flush(n, &(PdirectMem){rows, gpu, (uint64_t)row * by});
    return 1;
}
const uint8_t *nvn2_rows(PdirectNvn2 *n, const PdirectNvn2Tex *t, const Image *like, uint32_t level, uint32_t slice, uint32_t x, uint32_t y, uint32_t w, uint32_t h, const uint8_t *from, uint32_t *pitch) {
    ImageKey k;
    PdirectSurfaceDesc d;
    PdirectNvn2FormatMap f;
    const Block b = nvn2_block(t->d.format);
    if (!describe(n, t, &k, &d, &f) || !b.bytes || x % b.bw || y % b.bh) return NULL;
    if ((k.block != like->key.block && f.kind != PDIRECT_NVN2_FMT_ASTC) || like->bytes != like->key.bytes) return NULL;
    if (!from) {
        *pitch = (w + b.bw - 1) / b.bw * b.bytes;
        uint8_t *rows = nvn2_scratch(n, 1, (uint64_t)*pitch * ((h + b.bh - 1) / b.bh));
        if (!rows || !nvn2_blocks(n, t, level, slice, x, y, w, h, rows, 0)) return NULL;
        from = rows;
    }
    return convert(n, &f, &b, like->key.block, w, h, from, pitch);
}

void pdirect_nvn2_list_watched(PdirectNvn2 *n, uint32_t idle, void (*each)(void *ctx, uint64_t addr, uint64_t size), void *ctx) {
    for (uint32_t k = 0; k < n->image_cap; k++)
        for (Image *im = n->image[k]; im; im = im->next) {
            if (!im->mirrored || im->sparse) continue;
            // Its storage was written already: the next use reads it again, whatever is written until then.
            im->unwatched = im->doubt || nvn2_last_write(&n->mem, im->stored, im->stored_bytes) > im->seen_write;
            // What the GPU wrote into an image must not be lost to a doubt, so such images stay.
            if (idle && !im->unwatched && !im->gpu_wrote && im->checked != n->submission && (im->released || n->submission - im->checked > idle)) im->unwatched = im->doubt = 1;
            if (!im->unwatched) each(ctx, im->stored, im->stored_bytes);
        }
}
void pdirect_nvn2_list_images(const PdirectNvn2 *n, void (*each)(void *ctx, const PdirectNvn2Tex *t, uint64_t bytes, uint32_t format, uint32_t idle, int released), void *ctx) {
    for (uint32_t i = 0; i < n->image_cap; i++)
        for (const Image *im = n->image[i]; im; im = im->next) {
            uint64_t bytes = im->mem.size;
            if (im->sparse) {                                            // the pages it shows, each counted once for every image
                const Sparse *sp = im->sparse;
                bytes = sp->own.size;
                for (uint64_t b = 0; b < (uint64_t)sp->blocks * im->key.d; b++) bytes += sp->want[b] ? GUEST_PAGE : 0;
            }
            each(ctx, &im->tex, bytes, im->s.desc.format, n->submission - im->checked, im->released);
        }
}
void pdirect_nvn2_low_memory(PdirectNvn2 *n) {
    if (!n->starved || n->submission - n->starved >= AGAIN) n->starved_bytes = UINT64_MAX;    // no image was refused: none has to wait
    n->starved = n->submission ? n->submission : 1;
    pdirect_mem_trim(n->d);
}
void pdirect_nvn2_texture_release(PdirectNvn2 *n, const PdirectNvn2Tex *t) {
    Image *im = nvn2_find_image(n, t);
    if (im) im->released = 1;
}

// An image that is no longer in the table, and no work recorded from now on uses.
static void drop(PdirectNvn2 *n, Image *im) {
    if (im->place) {
        struct Placed *p = &n->placed[im->place - 1];
        *p = n->placed[--n->places], p->image->place = im->place, im->place = 0;
    }
    nvn2_forget_jobs(n, im);
    n->st.image_bytes -= im->mem.size;
    if (im->mem.size) pdirect_mem_retire(n->d, &im->mem, n->last);
    spare(n, im);
    n->generation++, n->st.images--, n->images--;
    for (uint32_t q = 0; q < n->queues; q++) memset(n->queue[q]->s.rt_image, 0, sizeof n->queue[q]->s.rt_image);
    n->dirty |= D_RT;
}
// Games place textures that are never alive at the same time in the same memory, often at other addresses each frame. An image is
// dead once the GPU writes another one over its memory, in a later submission than the last that used it.
static void bury(PdirectNvn2 *n, const Image *by) {
    const uint64_t lo = by->key.addr, hi = lo + by->tex.L.size;
    for (uint32_t i = 0; i < n->places; i++)
        if (n->placed[i].lo < hi && lo < n->placed[i].hi && !n->placed[i].dead && n->placed[i].image->checked != n->submission) n->placed[i].dead = n->placed[i].image->dead = 1;
}
// In submissions without use. SOON: long enough for what a game does every few frames. STORED: a texture that the CPU provides can
// come back from its storage. RELEASED: a game may make a new texture object for the same texels.
enum { SOON = 20, STORED = 1500, RELEASED = 300, RELEASED_WRITTEN = 7200, SLEEP = 600 };
// While a new scene loads, what is left of the last one makes the peak. So once images grew by GREW bytes, what can come back from its
// storage goes after 300 submissions, for HURRY submissions. Always as early costs a game 40 % more uploads.
enum { GREW = 64 << 20, HURRY = 512, STORED_GROWING = 300 };
// Without memory for an image, what was not used for STORED_STARVED submissions goes, until STARVED submissions after the last time.
enum { STORED_STARVED = 40, STARVED = 64 };
// A game moves the memory of a whole scene to another texture and never says that the old one is done with. Once that has not been used
// for SLEEP submissions, it lets go of what is mapped elsewhere by now, and asks for it again when it is used after all.
// A few pages before every submission: a scene has ten thousands, and all at once they would hold up a frame.
enum { SLEEP_PAGES = 256 };
static void sleep_sparse(PdirectNvn2 *n) {
    Image *im = n->dozing;
    const uint64_t pages = (uint64_t)im->sparse->stride * im->key.d, lo = im->key.addr, hi = lo + pages * GUEST_PAGE;
    for (uint32_t k = 0; k < SLEEP_PAGES && im->asleep && n->doze_page < pages; k++, n->doze_page++)
        if (nvn2_elsewhere(n, lo + n->doze_page * GUEST_PAGE, lo, hi)) show_page(n, im, n->doze_page);
    if (!im->asleep || n->doze_page == pages) im->slept = n->submission, n->dozing = NULL;
}
void nvn2_images_sweep(PdirectNvn2 *n) {
    if (n->lacking && !n->c && n->submission - n->page_failed >= AGAIN) {   // there may be memory by now
        n->lacking = 0;
        for (uint32_t i = 0; i < n->sparses; i++) {
            Image *im = n->sparse[i];
            if (!im->sparse->lacks) continue;
            im->sparse->lacks = 0;
            for (uint64_t page = 0; page < (uint64_t)im->sparse->stride * im->key.d; page++) show_page(n, im, page);
        }
    }
    for (uint32_t i = 0; n->cfg.drop_pages && !n->c && !n->dozing && n->submission % 8 == 0 && i < n->sparses; i++)
        if (n->sparse[i]->asleep ? n->sparse[i]->slept_moves != n->mem.moves && n->submission - n->sparse[i]->slept >= SLEEP : n->submission - n->sparse[i]->checked >= SLEEP)
            n->dozing = n->sparse[i], n->dozing->asleep = 1, n->dozing->slept_moves = n->mem.moves, n->doze_page = 0;
    if (n->cfg.drop_pages && !n->c && n->dozing) sleep_sparse(n);
    for (uint32_t i = 0; n->submission % 8 == 0 && i < n->places; i++) {               // the dead can wait a little: looking costs time
        if (!n->placed[i].dead) continue;
        Image *im = n->placed[i].image;
        if (n->submission - im->checked >= SOON) unlink_image(n, im), drop(n, im), i--;
    }
    const uint64_t bytes = n->st.image_bytes + n->st.page_bytes;
    if (bytes < n->image_low) n->image_low = bytes;
    if (bytes > n->image_low + GREW) n->image_low = bytes, n->grew = n->submission;
    const int starved = n->starved && n->submission - n->starved < STARVED, hurry = starved || (n->grew && n->submission - n->grew < HURRY);
    const uint32_t stored = starved ? STORED_STARVED : !hurry ? STORED : n->cfg.idle_images ? n->cfg.idle_images : STORED_GROWING, share = hurry ? 32 : 256;
    // All of the table in 256 submissions (32), however large it grew: at a fixed number of buckets what is idle stayed for thousands.
    for (uint32_t k = 0; k < (n->image_cap > 1024 ? n->image_cap / share : 1024 / share) && n->image_cap; k++) {
        Image **at = &n->image[n->swept++ & (n->image_cap - 1)];
        while (*at) {
            Image *im = *at;
            const uint32_t idle = n->submission - im->checked;
            const int kept = im->gpu_wrote || !im->mirrored;             // its texels are nowhere else
            if (im->sparse || !((im->released && idle >= (uint32_t)(kept ? RELEASED_WRITTEN : RELEASED)) || (!kept && idle >= stored))) { at = &im->next; continue; }
            *at = im->next, drop(n, im);
        }
    }
}
uint64_t pdirect_nvn2_trim_images(PdirectNvn2 *n, uint32_t idle, uint64_t most, uint64_t *eligible) {
    uint64_t all = 0, went = 0;
    uint32_t count = 0;
    Image **list = n->c || !n->images ? NULL : malloc(n->images * sizeof *list);
    for (uint32_t k = 0; list && k < n->image_cap; k++)
        for (Image *im = n->image[k]; im && count < n->images; im = im->next) {
            im->trim_idle = n->submission - im->checked;
            if (im->sparse || im->gpu_wrote || !im->mirrored || im->trim_idle < (idle ? idle : 1)) continue;
            all += im->mem.size, list[count++] = im;
        }
    for (uint32_t gap = count / 2; gap; gap /= 2)                        // the longest unused first. The console's library has no qsort
        for (uint32_t i = gap; i < count; i++) {
            Image *im = list[i];
            uint32_t j = i;
            for (; j >= gap && list[j - gap]->trim_idle < im->trim_idle; j -= gap) list[j] = list[j - gap];
            list[j] = im;
        }
    for (uint32_t i = 0; i < count && went < most; i++) {
        Image *im = list[i];
        *gone_at(n, im->key.addr) = (struct Gone){im->key.addr, n->submission};
        went += im->mem.size, n->st.trimmed++, n->st.trimmed_bytes += im->mem.size;
        unlink_image(n, im), drop(n, im);
    }
    free(list);
    if (eligible) *eligible = all;
    return went;
}
void nvn2_images_unmap(PdirectNvn2 *n, uint64_t guest, uint64_t size) {
    for (uint32_t k = 0; k < n->image_cap; k++)
        for (Image **at = &n->image[k]; *at;) {
            Image *im = *at;
            if (im->sparse || im->key.addr < guest || im->key.addr >= guest + size) { at = &im->next; continue; }
            *at = im->next, drop(n, im);
        }
}

// ---- heaps ----

PdirectResult pdirect_nvn2_texture_register(PdirectNvn2 *n, uint32_t index, const PdirectNvn2Tex *t, const PdirectNvn2View *v) {
    if (index >= n->cfg.textures) return PDIRECT_ERR_ARGUMENT;
    TextureSlot *s = &n->slot[index];
    if (s->used && !memcmp(&s->t, t, sizeof *t) && s->has_view == !!v && (!v || !memcmp(&s->v, v, sizeof *v))) return PDIRECT_OK;
    n->slot_ok[index] = 0;
    *s = (TextureSlot){.t = *t, .used = 1, .has_view = !!v, .fresh = 1};     // a game registers when the GPU is done with what was there
    if (v) s->v = *v;
    return PDIRECT_OK;
}
PdirectResult pdirect_nvn2_sampler_register(PdirectNvn2 *n, uint32_t index, const PdirectNvn2SampPar *p) {
    if (index >= n->cfg.samplers) return PDIRECT_ERR_ARGUMENT;
    PdirectSamplerDesc d;
    uint32_t w[4], *to = (uint32_t *)(void *)(n->heap_s.cpu + index * 16ull);
    pdirect_nvn2_sampler_desc(p, &d);
    pdirect_sampler_desc(w, &d);
    if (!memcmp(to, w, 16)) return PDIRECT_OK;
    if ((to[0] | to[1] | to[2] | to[3]) && !wait_idle(n)) return n->error;   // the GPU may be reading the old one
    memcpy(to, w, 16);
    nvn2_flush(n, &(PdirectMem){(uint8_t *)to, n->heap_s.gpu + index * 16ull, 16});
    return PDIRECT_OK;
}

static int in_use(const PdirectNvn2 *n, uint32_t submission) {           // whether the GPU may still work on that one
    if (n->submission - submission >= FENCES) return 0;
    return submission == n->submission || !pdirect_fence_done(n->d, n->fence_of[submission % FENCES]);
}
static int write_slot(PdirectNvn2 *n, uint32_t index, TextureSlot *s, Image *im, uint32_t used) { // used: the submission that last read it
    for (int image = 0; image < 2; image++) {                            // the second heap is for storage images
        PdirectTextureView v;
        uint32_t w[8], *to = (uint32_t *)(void *)(n->heap_t.cpu + (index + (uint64_t)image * n->cfg.textures) * 32);
        if (!pdirect_nvn2_texture_view(&s->t.d, s->has_view ? &s->v : NULL, 1, &v)) return 0;
        if (image) {
            if (v.type == PDIRECT_VIEW_CUBE) v.type = PDIRECT_VIEW_2D_ARRAY;
            memset(v.sel, 0, sizeof v.sel);
            if (v.first_mip + v.mips > im->key.levels || !v.mips) v.mips = 1;
        }
        if (im->bytes == 8 && v.format == PDIRECT_FORMAT_BC7_UNORM) v.format = PDIRECT_FORMAT_BC1_UNORM;  // ASTC without alpha
        else if (im->bytes == 8 && v.format == PDIRECT_FORMAT_BC7_SRGB) v.format = PDIRECT_FORMAT_BC1_SRGB;
        if (!pdirect_texture_desc(w, &im->s, im->gpu, &v)) {
            if (image) { memset(w, 0, sizeof w); if (!to[3]) continue; }
            else return 0;
        }
        if (!memcmp(to, w, 32)) continue;
        if (to[3] && !s->fresh && in_use(n, used) && !wait_idle(n)) return 0;
        memcpy(to, w, 32);
        nvn2_flush(n, &(PdirectMem){(uint8_t *)to, n->heap_t.gpu + (index + (uint64_t)image * n->cfg.textures) * 32, 32});
    }
    s->fresh = 0;
    return 1;
}
// What cannot be read now reads as 0. The entry would still show the image that was there before, whose memory may be gone, and a read of
// that ends the program: the draw goes on, since most of what it does is right.
static void clear_slot(PdirectNvn2 *n, uint32_t index, TextureSlot *s, uint32_t used) {
    for (int image = 0; image < 2; image++) {
        const uint64_t at = (index + (uint64_t)image * n->cfg.textures) * 32;
        uint32_t *to = (uint32_t *)(void *)(n->heap_t.cpu + at);
        if (!to[3]) continue;
        if (!s->fresh && in_use(n, used) && !wait_idle(n)) return;
        memset(to, 0, 32), nvn2_flush(n, &(PdirectMem){(uint8_t *)to, n->heap_t.gpu + at, 32});
    }
    s->fresh = 0;
}
int nvn2_use_handle(PdirectNvn2 *n, uint64_t handle, int image) {
    const uint32_t index = handle & 0xfffff;
    if (index >= n->cfg.textures) return nvn2_log_once(n, 0x4000, "texture index %u is past the heap", index), 0;
    if (!image && n->slot_ok[index] == ((uint64_t)n->submission << 32 | n->generation)) return 1;
    TextureSlot *s = &n->slot[index];
    Image *const had = s->image && s->image->serial && s->image->serial == s->serial ? s->image : NULL;
    if (s->checked == n->submission && (had || s->bad)) {
        if (image && had) nvn2_image_gpu_wrote(n, had);
        return !s->bad;
    }
    // Nothing came or went since it was last right, and the CPU wrote nothing there: only the image's date changes.
    if (had && !s->bad && !had->asleep && !had->doubt && (had->checked == n->submission || !had->mirrored || (had->direct && nvn2_quiet(&n->mem, had->stored, had->stored_bytes, had->seen_write)) || nvn2_last_write(&n->mem, had->stored, had->stored_bytes) <= had->seen_write)) {
        had->checked = s->checked = n->submission, had->released = 0;
        if (had->dead) had->dead = 0, n->placed[had->place - 1].dead = 0;
        n->slot_ok[index] = (uint64_t)n->submission << 32 | n->generation;
        if (image) nvn2_image_gpu_wrote(n, had);
        return 1;
    }
    const uint32_t used = s->checked;
    s->checked = n->submission, s->bad = 1;
    if (!s->used) return 0;
    Image *im = nvn2_image(n, &s->t);
    if (!im || !write_slot(n, index, s, im, used)) {
        clear_slot(n, index, s, used);
        nvn2_log_once(n, 0x6000 + (uint64_t)s->t.d.format, "texture %u cannot be read: format 0x%x, target %d, view target %d format 0x%x", index, s->t.d.format, s->t.d.target,
                      s->has_view && s->v.set_target ? s->v.target : -1, s->has_view && s->v.set_format ? s->v.format : 0u);
        return 0;
    }
    s->image = im, s->serial = im->serial, s->bad = 0;
    if (!image && !im->mirrored && !im->gpu_wrote && !im->sparse && !im->told) {
        const PdirectNvn2TexDesc *q = &s->t.d;
        im->told = 1;
        nvn2_log(n, "read before the GPU wrote it: format 0x%x, target %d, %d x %d x %d, %d levels, flags 0x%x at 0x%llx + 0x%llx", q->format, q->target, q->width, q->height, q->depth, q->levels, q->flags,
                 (unsigned long long)s->t.mem, (unsigned long long)s->t.L.size);
        for (uint32_t i = 0, k = 0; i < n->places && k < 4; i++)
            if (n->placed[i].lo < s->t.mem + s->t.L.size && s->t.mem < n->placed[i].hi && n->placed[i].image != im && n->placed[i].image->gpu_wrote) {
                const Image *o = n->placed[i].image;
                nvn2_log(n, "  there: format 0x%x, target %d, %d x %d x %d, %d levels, flags 0x%x at 0x%llx + 0x%llx, written %u submissions ago", o->tex.d.format, o->tex.d.target, o->tex.d.width, o->tex.d.height, o->tex.d.depth,
                         o->tex.d.levels, o->tex.d.flags, (unsigned long long)o->tex.mem, (unsigned long long)o->tex.L.size, n->submission - o->wrote), k++;
            }
    }
    n->slot_ok[index] = (uint64_t)n->submission << 32 | n->generation;
    if (image) nvn2_image_gpu_wrote(n, im);
    return 1;
}

PdirectResult nvn2_images_open(PdirectNvn2 *n) {
    n->slot = calloc(n->cfg.textures, sizeof *n->slot);
    n->slot_ok = calloc(n->cfg.textures, sizeof *n->slot_ok);
    if (!n->slot || !n->slot_ok) return PDIRECT_ERR_MEMORY;
    PdirectResult r = pdirect_mem_alloc(n->d, PDIRECT_HEAP_LOW, n->cfg.textures * 64ull, 256, &n->heap_t);
    if (!r) r = pdirect_mem_alloc(n->d, PDIRECT_HEAP_LOW, n->cfg.samplers * 16ull, 256, &n->heap_s);
    if (r) return r;
    memset(n->heap_t.cpu, 0, n->cfg.textures * 64ull), memset(n->heap_s.cpu, 0, n->cfg.samplers * 16ull);
    nvn2_flush(n, &n->heap_t), nvn2_flush(n, &n->heap_s);
    return PDIRECT_OK;
}
void nvn2_images_close(PdirectNvn2 *n) {
    for (uint32_t i = 0; i < n->sparses; i++) {
        Image *im = n->sparse[i];
        pdirect_sparse_destroy(n->d, im->gpu, n->last);
    }
    pdirect_mem_poll(n->d);
    for (uint32_t i = 0; i < n->image_cap; i++)
        for (Image *im = n->image[i], *next; im; im = next) {
            next = im->next;
            if (im->mem.size) pdirect_mem_retire(n->d, &im->mem, n->last);
            if (im->sparse) {
                if (im->sparse->own.size) pdirect_mem_retire(n->d, &im->sparse->own, n->last);
                free(im->sparse->want), free(im->sparse->shown), free(im->sparse);
            }
            free(im->parts), free(im);
        }
    for (uint32_t i = 0; i < n->page_cap; i++) {
        Page *p = n->page[i];
        if (!p) continue;
        if (p->in->used-- == CHUNK / GUEST_PAGE) link_chunk(n, p->in);
        p->next = p->in->spare, p->in->spare = p;
    }
    for (PageChunk *c = n->page_chunk, *next; c; c = next) next = c->next, pdirect_mem_retire(n->d, &c->mem, n->last), free_chunk(c);
    if (n->heap_t.size) pdirect_mem_retire(n->d, &n->heap_t, n->last);
    if (n->heap_s.size) pdirect_mem_retire(n->d, &n->heap_s, n->last);
    for (Image *im = n->image_spare, *next; im; im = next) next = im->next, free(im);
    for (uint32_t i = 0; i < n->aheads; i++) free(n->ahead[i].parts);
    free(n->opaque), free(n->ahead), free(n->ahead_slot), free(n->placed), free(n->image), free(n->page), free(n->sparse), free(n->moved), free(n->slot), free(n->slot_ok);
}

// ---- texels for the CPU ----

static uint8_t *texel(const Image *im, uint32_t level, uint32_t x, uint32_t y, uint32_t slice) {
    const uint64_t at = pdirect_surface_offset(&im->s, 0, level, x, y, slice, 0);
    if (!im->sparse) return im->mem.cpu + at;
    const Sparse *sp = im->sparse;
    const PdirectPlane *p = &im->s.plane[0];
    if (level < sp->levels) {
        const Page *page = sp->shown[slice * sp->blocks + sp->block_first[level] + (y >> p->block_h_log2) * sp->block_across[level] + (x >> p->block_w_log2)];
        return page ? page_cpu(page) + (at & 0xffff) : NULL;
    }
    const uint32_t own = sp->block_first[im->key.levels] - sp->blocks;
    const uint32_t b = level >= p->first_tail ? own - 1 : sp->block_first[level] - sp->blocks + (y >> p->block_h_log2) * sp->block_across[level] + (x >> p->block_w_log2);
    return sp->own.cpu + ((uint64_t)slice * own + b) * GUEST_PAGE + (at & 0xffff);
}

// Texels the CPU writes go to the texture's storage, too, as on the game's own machine: the image comes from there again once something
// near it was written, or after it was not used for a while.
static void store_texels(PdirectNvn2 *n, const PdirectNvn2Tex *t, const Block *b, uint32_t level, uint32_t slice, const PdirectNvn2CopyRegion *r, const uint8_t *rows, uint32_t pitch) {
    const uint32_t x = (uint32_t)r->xoffset / b->bw * b->bytes, y = (uint32_t)r->yoffset / b->bh, bytes = ((uint32_t)r->width + b->bw - 1) / b->bw * b->bytes, count = ((uint32_t)r->height + b->bh - 1) / b->bh;
    if (nvn2_is_linear(&t->d)) {
        const uint32_t stride = nvn2_linear_stride(&t->d);
        for (uint32_t i = 0; i < count && !level && !slice; i++) nvn2_copy_in(&n->mem, t->mem + (uint64_t)(y + i) * stride + x, rows + (uint64_t)i * pitch, bytes);
        return;
    }
    Level lv;
    const int deep = t->d.target == PDIRECT_NVN2_TARGET_3D;
    const uint64_t size = t->L.layer_size, at = deep ? t->mem : t->mem + slice * size;
    if (!nvn2_level(&t->d, &t->L, level, &lv) || lv.offset >= size) return;
    uint8_t *to = nvn2_cpu(&n->mem, at, size), *part = to ? to : nvn2_scratch(n, 0, size);
    if (!part || (!to && !nvn2_copy_out(&n->mem, at, part, size))) return;
    nvn2_tile_part(&lv, deep ? slice : 0, part + lv.offset, x, y, bytes, count, rows, pitch);
    if (!to) nvn2_copy_in(&n->mem, at, part, size);
}
PdirectResult pdirect_nvn2_write_texels(PdirectNvn2 *n, const PdirectNvn2Tex *t, const PdirectNvn2View *v, const PdirectNvn2CopyRegion *r, const void *from, uint64_t row, uint64_t image) {
    ImageKey k;
    PdirectSurfaceDesc d;
    PdirectNvn2FormatMap f;
    const Block b = nvn2_block(t->d.format);
    if (!describe(n, t, &k, &d, &f) || !b.bytes || r->width <= 0 || r->height <= 0 || r->xoffset < 0 || r->yoffset < 0 || r->zoffset < 0 || r->xoffset % b.bw || r->yoffset % b.bh) return PDIRECT_ERR_ARGUMENT;
    if (f.is_depth && f.is_stencil) return PDIRECT_OK;                   // packed depth and stencil: the game cannot know either
    Image *im = nvn2_image(n, t);
    if (im && im->bytes != k.bytes) {                                    // BC1, which only the GPU makes
        unlink_image(n, im), drop(n, im);
        im = make_image(n, t, &k, &d, &f);
    }
    if (!im) return n->error == PDIRECT_ERR_TIMEOUT ? n->error : PDIRECT_ERR_ARGUMENT;
    if (!wait_idle(n)) return n->error;
    const uint32_t level = v && v->set_levels ? v->base_level : 0, layer = v && v->set_layers ? v->min_layer : 0;
    const uint32_t w = (uint32_t)r->width, h = (uint32_t)r->height, slices = r->depth > 0 ? (uint32_t)r->depth : 1;
    const uint64_t pitch = row ? row : (uint64_t)((w + b.bw - 1) / b.bw) * b.bytes, step = image ? image : pitch * ((h + b.bh - 1) / b.bh);
    const uint32_t unit = 1u << im->key.block, bytes = im->bytes, ex = (uint32_t)r->xoffset / unit, ey = (uint32_t)r->yoffset / unit, ew = (w + unit - 1) / unit, eh = (h + unit - 1) / unit;
    if (level >= im->key.levels || layer + (uint32_t)r->zoffset + slices > im->key.d) return PDIRECT_ERR_ARGUMENT;
    if (im->s.htile_bytes && !im->htile_fresh) return nvn2_log_once(n, 0x7000, "texels written into a compressed depth image are lost"), PDIRECT_ERR_ARGUMENT;
    if (im->sparse) nvn2_sparse_commit(n);
    if (n->error == PDIRECT_ERR_TIMEOUT) return n->error;
    for (uint32_t z = 0; z < slices; z++) {
        uint32_t out_pitch = (uint32_t)pitch;
        if (im->mirrored) store_texels(n, t, &b, level, layer + (uint32_t)r->zoffset + z, r, (const uint8_t *)from + z * step, (uint32_t)pitch);
        const uint8_t *rows = convert(n, &f, &b, im->key.block, w, h, (const uint8_t *)from + z * step, &out_pitch);
        if (!rows) return PDIRECT_ERR_ARGUMENT;
        const uint32_t slice = layer + (uint32_t)r->zoffset + z;
        for (uint32_t y = 0; y < eh; y++)
            for (uint32_t x = 0; x < ew; x++) {
                uint8_t *to = texel(im, level, ex + x, ey + y, slice);
                if (to) memcpy(to, rows + (uint64_t)y * out_pitch + x * bytes, bytes);
            }
    }
    if (im->mem.size) nvn2_flush(n, &im->mem);
    else if (level >= im->sparse->levels) nvn2_flush(n, &im->sparse->own);
    else
        for (uint32_t i = im->sparse->block_first[level]; i < im->sparse->block_first[level + 1]; i++)
            for (uint32_t z = 0; z < slices; z++) {
                const Page *p = im->sparse->shown[(layer + (uint32_t)r->zoffset + z) * im->sparse->blocks + i];
                if (p) page_flush(n, p);
            }
    if (im->mirrored) keep_parts(im, NULL, 0), watch_again(n, im, t), im->seen_write = nvn2_last_write(&n->mem, t->mem, t->L.size);
    im->told = 1;                                                        // it holds something
    return PDIRECT_OK;
}

PdirectResult pdirect_nvn2_write_image(PdirectNvn2 *n, const PdirectNvn2Tex *t, uint8_t format, uint32_t level, uint32_t layer, uint32_t layers, const void *rows, uint64_t bytes) {
    Image *im = nvn2_image(n, t);
    if (!im || !im->mem.size || nvn2_format(im, t->d.format) != format || im->key.type || level >= im->key.levels || layer + layers > im->key.d || (im->s.htile_bytes && !im->htile_fresh)) return PDIRECT_ERR_ARGUMENT;
    uint32_t w, h;
    pdirect_mip_size(&im->s, 0, level, &w, &h);
    const uint64_t slice = (uint64_t)w * h * im->bytes;
    if (bytes != slice * layers) return PDIRECT_ERR_ARGUMENT;
    if (!wait_idle(n)) return n->error;
    for (uint32_t i = 0; i < layers; i++) put_rows(im, level, layer + i, (const uint8_t *)rows + i * slice, w * im->bytes);
    nvn2_flush(n, &im->mem);
    return PDIRECT_OK;
}

uint32_t pdirect_nvn2_read_texel(PdirectNvn2 *n, const PdirectNvn2Tex *t, uint32_t level, uint32_t layer, uint32_t x, uint32_t y, void *to) {
    const Image *im = nvn2_find_image(n, t);
    uint32_t w, h;
    if (!im || (!im->mem.size && !im->sparse) || im->s.htile_bytes || level >= im->key.levels || layer >= im->key.d) return 0;
    pdirect_mip_size(&im->s, 0, level, &w, &h);
    if (x >= w || y >= h) return 0;
    if (!wait_idle(n)) return 0;
    const uint8_t *from = texel(im, level, x, y, layer);
    if (from) memcpy(to, from, im->bytes);
    return from ? im->bytes : 0;
}
uint64_t pdirect_nvn2_read_image(PdirectNvn2 *n, const PdirectNvn2Tex *t, uint32_t level, uint32_t layer, void *to, uint64_t size, uint32_t *format, uint32_t *w, uint32_t *h) {
    const Image *im = nvn2_find_image(n, t);
    if (!im || (!im->mem.size && !im->sparse) || im->s.htile_bytes || level >= im->key.levels || layer >= im->key.d) return 0;
    pdirect_mip_size(&im->s, 0, level, w, h), *format = nvn2_format(im, t->d.format);
    const uint64_t bytes = (uint64_t)*w * *h * im->bytes;
    if (!to || bytes > size) return bytes;
    if (!wait_idle(n)) return 0;
    if (im->sparse) {                                                    // texel by texel, a page that is not there as 0
        uint8_t *out = to;
        for (uint32_t y = 0; y < *h; y++)
            for (uint32_t x = 0; x < *w; x++, out += im->bytes) {
                const uint8_t *from = texel(im, level, x, y, layer);
                if (from) memcpy(out, from, im->bytes);
                else memset(out, 0, im->bytes);
            }
    } else pdirect_surface_read(&im->s, 0, level, layer, im->mem.cpu, to, *w * im->bytes);
    return bytes;
}

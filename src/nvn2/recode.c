// ASTC textures decoded by the GPU (PdirectNvn2Config.gpu_upload): the CPU only hands over the blocks. Regions wait in a list and go in
// one batch before the next work that may read them: all are decoded to RGBA8, a barrier, all are written to their images (encoded
// as BC7 or BC1, or as they are), a barrier.
#include <stdlib.h>
#include <string.h>

#include "internal.h"
#include "../../shaders/compiled/astc.cs.h"
#include "../../shaders/compiled/bc7.cs.h"
#include "../../shaders/compiled/bc1.cs.h"

enum { STAGE = 2 << 20, TEXELS = 8 << 20, AT_ONCE = 128 };

void *nvn2_stage(PdirectNvn2 *n, uint64_t bytes, uint64_t *gpu) {
    bytes = (bytes + 255) & ~255ull;
    if (!n->stages || n->stage_used + bytes > n->stage[n->stages - 1].size) {
        const uint64_t size = bytes > STAGE ? bytes : STAGE;
        if (n->stages == sizeof n->stage / sizeof *n->stage) return NULL;
        if (n->stage_failed == n->submission + 1 && size >= n->stage_refused) return NULL;   // a submission may ask a thousand times, and a failure costs milliseconds
        if (pdirect_mem_alloc(n->d, PDIRECT_HEAP_MAIN, size, 256, &n->stage[n->stages])) return n->stage_failed = n->submission + 1, n->stage_refused = size, NULL;
        n->stages++, n->stage_used = 0;
    }
    const PdirectMem *m = &n->stage[n->stages - 1];
    const uint64_t at = n->stage_used;
    n->stage_used += bytes, *gpu = m->gpu + at;
    return m->cpu + at;
}
void nvn2_stage_sent(PdirectNvn2 *n, PdirectFence f) {
    if (n->jobs) return;                                                 // a batch that is still to come reads it
    for (uint32_t i = 0; i < n->stages; i++) pdirect_mem_retire(n->d, &n->stage[i], f);
    n->stages = 0, n->stage_used = 0;
}

static int ready(PdirectNvn2 *n) {
    if (n->recode_state) return n->recode_state > 0;
    n->recode_state = -1;
    if (pdirect_shader_load(n->d, SH_ASTC_CS, sizeof SH_ASTC_CS, &n->recode[0].code) || pdirect_compute_pack(n->d, &n->recode[0].code, &n->recode[0].p) ||
        pdirect_shader_load(n->d, SH_BC7_CS, sizeof SH_BC7_CS, &n->recode[1].code) || pdirect_compute_pack(n->d, &n->recode[1].code, &n->recode[1].p) ||
        pdirect_shader_load(n->d, SH_BC1_CS, sizeof SH_BC1_CS, &n->recode[2].code) || pdirect_compute_pack(n->d, &n->recode[2].code, &n->recode[2].p) ||
        pdirect_mem_alloc(n->d, PDIRECT_HEAP_MAIN, TEXELS * 4ull, 65536, &n->rgba) || pdirect_mem_alloc(n->d, PDIRECT_HEAP_MAIN, NVN2_ASTC_TABLES, 256, &n->astc_tables))
        return nvn2_log(n, "ASTC stays on the CPU: %s", n->d->error), 0;
    nvn2_astc_tables(n->astc_tables.cpu);
    nvn2_flush(n, &n->astc_tables);
    return n->recode_state = 1;
}
int nvn2_recodes(PdirectNvn2 *n, const Image *im, const PdirectNvn2FormatMap *f) {
    return f->kind == PDIRECT_NVN2_FMT_ASTC && n->cfg.gpu_upload && n->c && !im->key.type && (im->key.block ? im->bytes == 16 || im->bytes == 8 : im->bytes == 4) && ready(n);
}

static Recode *new_job(PdirectNvn2 *n) {
    if (n->jobs == n->job_cap) {
        const uint32_t cap = n->job_cap ? n->job_cap * 2 : 256;
        Recode *j = realloc(n->job, cap * sizeof *j);
        if (!j) return NULL;
        n->job = j, n->job_cap = cap;
    }
    return &n->job[n->jobs++];
}
int nvn2_takes_rows(PdirectNvn2 *n, const Image *im, const PdirectNvn2FormatMap *f, const Block *b) {
    return f->kind != PDIRECT_NVN2_FMT_ASTC && f->kind != PDIRECT_NVN2_FMT_RGB3_EXPAND && n->cfg.gpu_upload && n->c && !im->s.htile_bytes && im->key.samples <= 1 && b->bytes == im->bytes && !(b->bytes & (b->bytes - 1)) && b->bytes <= 16 && b->bw == 1u << im->key.block;
}

static int run(PdirectNvn2 *n, const uint32_t *table, uint32_t words, const uint32_t *push, uint32_t pushes, uint32_t x, uint32_t y) {
    uint64_t gpu;
    void *t = nvn2_table(n, words * 4, 64, &gpu);
    if (!t) return 0;
    memcpy(t, table, words * 4);
    pdirect_set_user(n->c, PDIRECT_STAGE_CS, PDIRECT_US_TABLE_RES, (const uint32_t[]){(uint32_t)gpu}, 1);
    pdirect_set_push(n->c, PDIRECT_STAGE_CS, push, pushes);
    pdirect_dispatch(n->c, x, y, 1);
    return 1;
}
static void lost(PdirectNvn2 *n, const Recode *j) {
    n->st.skipped_ops++, nvn2_image_lost(n, j->im);
    nvn2_log_once(n, 0xa000000 + j->im->s.desc.format, "texels that did not reach their image: format %u, %u x %u, level %u", j->im->s.desc.format, j->im->key.w, j->im->key.h, j->level);
}
static int batch(PdirectNvn2 *n, const Recode *job, uint32_t jobs) {      // 0: none of them can be relied on
    const PdirectCmd *c = NULL;
    int bound = 0;
    for (uint32_t i = 0; i < jobs; i++) {
        const Recode *j = &job[i];
        if (!j->bw) continue;
        if (!nvn2_room(n, 256, 256)) return 0;
        if (c != n->c) pdirect_bind_pipeline(n->c, &n->recode[0].p), c = n->c;
        uint32_t t[12];
        const uint32_t bx = (j->w + j->bw - 1) / j->bw, by = (j->h + j->bh - 1) / j->bh, texels = (uint32_t)j->bw * j->bh, across = texels <= 64 ? 64 / texels : 1;
        pdirect_buffer_desc(t, j->blocks, 0, bx * by * 16), pdirect_buffer_desc(t + 4, n->rgba.gpu + j->rgba * 4ull, 0, j->w * j->h * 4), pdirect_buffer_desc(t + 8, n->astc_tables.gpu, 0, NVN2_ASTC_TABLES);
        if (!run(n, t, 12, (const uint32_t[]){j->w, j->h, j->bw, j->bh, bx, j->srgb}, 6, (bx + across - 1) / across, by)) return 0;
        n->worked = 1;
    }
    if (!nvn2_room(n, 256, 256)) return 0;
    nvn2_barrier(n);                                                     // also: earlier work has read what the images held
    c = NULL;
    for (uint32_t i = 0; i < jobs; i++) {
        const Recode *j = &job[i];
        if (!nvn2_room(n, 256, 256)) return 0;
        if (!j->bw) {
            c = NULL;
            if (!nvn2_copy_rows(n, j->im, j->level, j->slice, j->x, j->y, j->w, j->h, j->blocks)) lost(n, j);
        } else if (j->im->key.block) {
            uint32_t t[16] = {0}, at[2];
            const int which = j->im->bytes == 8 ? 2 : 1;
            if (c != n->c || bound != which) pdirect_bind_pipeline(n->c, &n->recode[which].p), c = n->c, bound = which;
            pdirect_buffer_desc(t, n->rgba.gpu + j->rgba * 4ull, 0, j->w * j->h * 4);
            if (!pdirect_mip_desc(t + 8, &j->im->s, j->im->gpu, j->level, j->slice, at)) { lost(n, j); continue; }
            if (!run(n, t, 16, (const uint32_t[]){j->w, j->h, at[0] + j->x / 4, at[1] + j->y / 4, 0}, 5, (j->w + 31) / 32, (j->h + 31) / 32)) return 0;
        } else {
            c = NULL;
            if (!nvn2_copy_rows(n, j->im, j->level, j->slice, j->x, j->y, j->w, j->h, n->rgba.gpu + j->rgba * 4ull)) lost(n, j);
        }
        n->worked = 1;
    }
    nvn2_barrier(n);
    return !n->error;
}
int nvn2_zero_later(PdirectNvn2 *n, Image *im) {
    Recode *j = n->cfg.gpu_upload && n->c ? new_job(n) : NULL;
    if (j) *j = (Recode){.im = im};                                      // w 0
    return j != NULL;
}
void nvn2_forget_jobs(PdirectNvn2 *n, const Image *im) {
    uint32_t left = 0;
    for (uint32_t i = 0; i < n->jobs; i++)
        if (n->job[i].im != im) n->job[left++] = n->job[i];
    n->jobs = left;
}
static void zero(PdirectNvn2 *n) {                                       // the images that start as zeros, but for their compression data
    uint32_t left = 0, some = 0;
    for (uint32_t i = 0; i < n->jobs; i++) {
        const Recode j = n->job[i];
        if (j.w) { n->job[left++] = j; continue; }
        const uint64_t bytes = j.im->s.htile_bytes ? j.im->s.htile_offset : j.im->s.bytes;
        if (!nvn2_room(n, 256, 0)) {                                     // nothing recorded uses it yet: the CPU can do it
            memset(j.im->mem.cpu, 0, bytes), nvn2_flush(n, &(PdirectMem){j.im->mem.cpu, j.im->gpu, bytes});
            continue;
        }
        if (!some++) nvn2_barrier(n);
        pdirect_fill(n->c, j.im->gpu, bytes, 0);
    }
    n->jobs = left;
    if (some) n->worked = 1, nvn2_barrier(n);
}
void nvn2_recode_flush(PdirectNvn2 *n) {
    if (!n->jobs) return;
    n->bound_pipe = NULL, n->bound[PDIRECT_STAGE_CS] = NULL;
    zero(n);
    for (uint32_t from = 0, to = 0; from < n->jobs; from = to) {         // as many at once as have room, and none that writes over another
        uint32_t used = 0;
        for (; to < n->jobs; to++) {
            Recode *j = &n->job[to];
            int meets = (j->bw && used + (uint64_t)j->w * j->h > TEXELS) || to - from == AT_ONCE;
            for (uint32_t i = from; i < to && !meets; i++) {
                const Recode *k = &n->job[i];
                meets = k->im == j->im && k->level == j->level && k->slice == j->slice && j->x < k->x + k->w && k->x < j->x + j->w && j->y < k->y + k->h && k->y < j->y + j->h;
            }
            if (meets) break;
            if (j->bw) j->rgba = used, used += (j->w * j->h + 63) & ~63u;
        }
        if (batch(n, n->job + from, to - from)) continue;
        for (uint32_t i = from; i < n->jobs; i++) lost(n, &n->job[i]);   // the rest has no room either
        break;
    }
    n->jobs = 0;
}

int nvn2_recode(PdirectNvn2 *n, Image *im, uint32_t level, uint32_t slice, uint32_t x, uint32_t y, uint32_t w, uint32_t h, const Block *b, int srgb, uint64_t blocks) {
    const int astc = srgb >= 0;
    if (im->key.block && (x % 4 || y % 4)) return 0;
    const uint32_t step = b->bh * 4u, row = (w + b->bw - 1) / b->bw * 16u, most = astc ? TEXELS / w / step * step : h;   // rows of texels in one piece: whole blocks of both formats
    if (!most) return 0;
    for (uint32_t at = 0; at < h; at += most) {
        const uint32_t part = h - at < most ? h - at : most;
        Recode *j = new_job(n);
        if (!j) return 0;
        *j = (Recode){im, blocks + (uint64_t)(at / b->bh) * row, 0, slice, x, y + at, w, part, astc ? b->bw : 0, b->bh, (uint8_t)srgb, (uint8_t)level};
        if (astc) n->st.recoded_texels += (uint64_t)w * part;
    }
    return 1;
}
void nvn2_recode_close(PdirectNvn2 *n) {
    n->jobs = 0, free(n->job), free(n->later);
    nvn2_stage_sent(n, n->last);
    for (int i = 0; i < 3; i++)
        if (n->recode[i].code.mem.size) pdirect_mem_retire(n->d, &n->recode[i].code.mem, n->last);
    if (n->rgba.size) pdirect_mem_retire(n->d, &n->rgba, n->last);
    if (n->astc_tables.size) pdirect_mem_retire(n->d, &n->astc_tables, n->last);
}

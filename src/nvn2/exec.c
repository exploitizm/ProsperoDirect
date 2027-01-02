// The op loop: reads logs in place, keeps each queue's state, cuts the work into parts and submits them.
#define _POSIX_C_SOURCE 200809L
#include "internal.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "fetch.ps.h"
#include "scale.ps.h"

enum { CALLS_MAX = 8, LABELS = 240 };

uint64_t nvn2_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}
void nvn2_log(PdirectNvn2 *n, const char *fmt, ...) {
    char line[300];
    va_list v;
    if (!n->host.log) return;
    va_start(v, fmt), vsnprintf(line, sizeof line, fmt, v), va_end(v);
    n->host.log(n->host.ctx, line);
}
void nvn2_log_once(PdirectNvn2 *n, uint64_t key, const char *fmt, ...) {
    char line[300];
    va_list v;
    for (uint32_t i = 0; i < n->log_count; i++)
        if (n->logged[i] == key) return;
    if (!n->host.log || n->log_count == sizeof n->logged / sizeof *n->logged) return;
    n->logged[n->log_count++] = key;
    va_start(v, fmt), vsnprintf(line, sizeof line, fmt, v), va_end(v);
    n->host.log(n->host.ctx, line);
}
void *nvn2_scratch(PdirectNvn2 *n, int which, uint64_t size) {
    if (n->scratch_size[which] < size) {
        free(n->scratch[which]);
        n->scratch[which] = malloc(size), n->scratch_size[which] = n->scratch[which] ? size : 0;
    }
    return n->scratch[which];
}

// ---- parts ----

void nvn2_forget(PdirectNvn2 *n) {
    n->dirty |= D_ALL & ~D_RT, n->bound_pipe = NULL, n->c0_fresh = n->support_fresh = 0, n->c0_gpu = 0;
    memset(n->bound, 0, sizeof n->bound), memset(n->push_gpu, 0, sizeof n->push_gpu), memset(n->dirty_slots, 0xff, sizeof n->dirty_slots);
    memset(n->handles_size, 0, sizeof n->handles_size), memset(n->table_size, 0, sizeof n->table_size);
    memset(n->handles_dirty, 1, sizeof n->handles_dirty), memset(n->storage_dirty, 1, sizeof n->storage_dirty);
}
// The GPU has ended all that was submitted, and the next part's preamble empties the caches. Only then is there nothing to wait
// for: the start of a part alone does not wait for the parts before it.
static void idle(PdirectNvn2 *n) { n->worked = n->drop_l2 = n->kept_l2 = 0; }
// The GPU gets a submission in parts while the rest is still being recorded, and may have to wait for the next one. So each part has a
// start and an end of its own. A submission of more than TIMED_PARTS counts as a whole.
static uint64_t part_time(uint32_t which, uint32_t part) { return TIMES * 16ull + (which % TIMES * (uint64_t)TIMED_PARTS + part) * 16; }
static void part_begins(PdirectNvn2 *n) {
    if (!n->timing) return;
    const uint32_t which = n->timing - 1, part = n->part_times[which]++;
    if (part >= TIMED_PARTS) return;
    memset(n->times.cpu + part_time(which, part), 0, 16), pdirect_timestamp(n->c, n->times.gpu + part_time(which, part));
}
static void part_ends(PdirectNvn2 *n) {
    if (n->timing && n->part_times[n->timing - 1] <= TIMED_PARTS) pdirect_timestamp(n->c, n->times.gpu + part_time(n->timing - 1, n->part_times[n->timing - 1] - 1) + 8);
}
static int begin(PdirectNvn2 *n) {
    PdirectChunkPlan plan[16];
    const PdirectConfig *c = &n->d->cfg;
    // A part also takes its preamble, alignment and tail: 1800 dwords are more than those.
    const uint32_t dwords = c->frame_dwords / n->cfg.parts, words = dwords > PDIRECT_PART_DWORDS_MAX ? PDIRECT_PART_DWORDS_MAX : dwords;
    for (uint32_t i = 0; i < n->cfg.parts; i++)
        plan[i] = (PdirectChunkPlan){.dwords = words - 1800, .table_bytes = (c->frame_table_bytes / n->cfg.parts) & ~255u, .starts_part = 1, .labels = LABELS};
    n->error = pdirect_frame_begin(n->d, plan, n->cfg.parts, &n->frame), n->frame_begun++;
    n->part = 0, n->c = &n->frame.chunk[0];
    pdirect_mem_poll(n->d);
    nvn2_forget(n);
    if (!n->error) part_begins(n);
    return !n->error;
}
static int send(PdirectNvn2 *n, int flip) {                              // the current part
    nvn2_untile_later(n);
    if (n->error) return 0;
    part_ends(n);
    if (n->c->error) return n->error = n->c->error, nvn2_log(n, "recording failed: %s (%s:%d)", pdirect_result_name(n->error), n->c->refused ? n->c->refused : "", n->c->refused_line), 0;
    n->st.dwords += (uint64_t)(n->c->cur - n->c->begin), n->st.table_bytes += n->c->table_used, n->st.parts++;
    nvn2_sparse_commit(n);
    if (n->error) return 0;                                              // the GPU still shows the old pages
    PdirectFence f = n->last;
    n->error = pdirect_submit(&n->frame, n->part, flip, &f);
    if (n->error) return nvn2_log(n, "submitting failed: %s: %s", pdirect_result_name(n->error), n->d->error), 0;
    n->last = f;
    for (uint32_t i = 0; i < n->loans; i++) pdirect_mem_retire(n->d, &n->loan[i], f);
    n->loans = 0;
    nvn2_stage_sent(n, f);
    return 1;
}
int nvn2_room(PdirectNvn2 *n, uint32_t dwords, uint32_t table_bytes) {
    const PdirectCmd *c = n->c;
    if (n->error || c->error) return 0;
    dwords += TIME_DWORDS;                                               // the end of the part
    if (n->whole && (uint64_t)(c->end - c->cur) >= dwords && c->table_size - c->table_used >= table_bytes) return 1;
    if (n->whole) return nvn2_log_once(n, 0x700, "a mesh draw takes more than %u dwords or %u table bytes", dwords - TIME_DWORDS, table_bytes), 0;
    if ((uint64_t)(c->end - c->cur) >= dwords && c->table_size - c->table_used >= table_bytes && c->labels_used * 4 + 32 < c->labels.size && n->loans < sizeof n->loan / sizeof *n->loan - 4) return 1;
    if (!send(n, 0)) return 0;
    if (++n->part == n->cfg.parts) return begin(n);
    n->c = &n->frame.chunk[n->part];
    nvn2_forget(n);
    part_begins(n);
    return 1;
}
void *nvn2_table(PdirectNvn2 *n, uint32_t bytes, uint32_t align, uint64_t *gpu) {
    uint32_t low = 0;
    void *p = pdirect_table(n->c, bytes, align, &low);
    *gpu = (uint64_t)n->d->address32_hi << 32 | low;
    return p;
}
void nvn2_barrier(PdirectNvn2 *n) {
    if (!n->worked) return;
    if (n->mark && !n->presenting) nvn2_span(n, PDIRECT_NVN2_SPAN_OTHER, 0, 0, 0);
    // All meets in L2 but the compression data of depth, which the chip may keep in two of its channels (docs/hardware-findings.md,
    // Caches), and memory the CPU looks at before the submission ends.
    const int keep = n->cfg.keep_l2 && !n->drop_l2;
    pdirect_barrier(n->c, PDIRECT_ACCESS_ALL_ | (keep ? PDIRECT_ACCESS_KEEP_L2 : 0), PDIRECT_ACCESS_ALL_);
    n->st.barriers++, n->st.l2_drops += !keep;
    n->worked = n->drop_l2 = 0, n->kept_l2 = keep;
}
static void for_cpu(PdirectNvn2 *n) {                                    // the CPU may look at all of it once it sees what follows
    if (n->worked || n->kept_l2) n->worked = n->drop_l2 = 1;
    nvn2_barrier(n);
}

// ---- spans ----

void nvn2_span(PdirectNvn2 *n, int kind, uint32_t w, uint32_t h, uint64_t id) {
    const PdirectNvn2Span to = {.kind = (uint8_t)kind, .w = (uint16_t)w, .h = (uint16_t)h, .id = id}, *was = n->marked ? &n->mark[n->marked - 1] : NULL;
    if (n->error || (kind != PDIRECT_NVN2_SPAN_COMPUTE && was && was->kind == to.kind && was->w == to.w && was->h == to.h && was->id == to.id)) return;
    if (n->marked == MARKS) return nvn2_log_once(n, 0x600, "more than %d spans before a finish: the last one takes the rest", MARKS);
    pdirect_timestamp(n->c, n->marks.gpu + n->marked * 8ull);
    n->mark[n->marked++] = to;
}
void nvn2_span_pass(PdirectNvn2 *n) {
    const State *s = n->s;
    int i = 0;
    while (i < 8 && !s->rt.color[i]) i++;
    const int by = s->has_prog[PDIRECT_NVN2_STAGE_FS] ? PDIRECT_NVN2_STAGE_FS : s->has_prog[PDIRECT_NVN2_STAGE_MESH] ? PDIRECT_NVN2_STAGE_MESH : PDIRECT_NVN2_STAGE_VS;
    nvn2_span(n, PDIRECT_NVN2_SPAN_PASS, s->pass_w, s->pass_h, n->cfg.time_spans > 1 ? s->prog[by].serial : i < 8 ? s->rt.color[i]->mem : s->rt.depth ? s->rt.depth->mem : 0);
}
static void read_marks(PdirectNvn2 *n) {                                 // the GPU is idle
    const uint64_t *t = (const uint64_t *)(const void *)n->marks.cpu;
    uint32_t count = 0;
    for (uint32_t i = 0; i + 1 < n->marked; i++) {                       // the last mark ends a submission
        if (!n->mark[i].kind) continue;
        PdirectNvn2Span to = n->mark[i];
        to.ns = t[i + 1] > t[i] ? (t[i + 1] - t[i]) * 10 : 0;
        n->mark[count++] = to;
    }
    n->marked = 0;
    if (count && n->host.timed) n->host.timed(n->host.ctx, n->mark, count);
}

// ---- state ----

void nvn2_state_defaults(State *s) {
    memset(s, 0, sizeof *s);
    for (int i = 0; i < 8; i++) s->key.blend[i] = (PdirectNvn2BlendSt){(uint64_t)i & 7, 2, 1, 2, 1, 1, 1}; // one, zero, add
    s->key.color = (PdirectNvn2ColorSt){0, 3, 8};                        // copy, always
    s->key.mask.mask = 0xffffffffu, s->key.ms.enable = 1;
    s->key.poly = (PdirectNvn2PolySt){0, 1, 2, 0};
    s->key.ds = (PdirectNvn2DsSt){.dw = 1, .df = 2, .sf_f = 8, .sf_b = 8, .fail_f = 1, .zfail_f = 1, .zpass_f = 1, .fail_b = 1, .zfail_b = 1, .zpass_b = 1};
    s->depth_range[1] = 1, s->stencil[0] = s->stencil[1] = (PdirectStencilRef){0, 0xff, 0xff};
}
static void queue(PdirectNvn2 *n, uint64_t id) {
    for (uint32_t i = 0; i < n->queues; i++)
        if (n->queue[i]->id == id) {
            if (n->s == &n->queue[i]->s) return;
            n->s = &n->queue[i]->s;
            goto other;
        }
    if (n->queues == sizeof n->queue / sizeof *n->queue) return nvn2_log_once(n, 0x100, "more than %u queues", n->queues);
    Queue *q = malloc(sizeof *q);
    if (!q) { n->error = PDIRECT_ERR_MEMORY; return; }
    q->id = id, nvn2_state_defaults(&q->s);
    n->queue[n->queues++] = q, n->s = &q->s;
other:
    if (n->c) nvn2_barrier(n), nvn2_forget(n);
    n->dirty |= D_RT;
}
void nvn2_resolve_buffer(PdirectNvn2 *n, Buffer *b) {
    b->left = 0;
    b->gpu = b->addr ? nvn2_gpu(n, b->addr, b->size ? b->size : READ_PAST, &b->left) : 0;
}
static void resolve_all(PdirectNvn2 *n) {                                // memory may have come and gone since the last submission
    if (n->resolved == n->mem.changes) return;
    n->resolved = n->mem.changes;
    for (uint32_t q = 0; q < n->queues; q++) {
        State *s = &n->queue[q]->s;
        for (int st = 0; st < STAGES; st++) {
            for (int i = 0; i < UNIFORMS; i++) nvn2_resolve_buffer(n, &s->ubo[st][i]);
            for (int i = 0; i < STORAGES; i++) nvn2_resolve_buffer(n, &s->ssbo[st][i]);
        }
        for (int i = 0; i < 16; i++) nvn2_resolve_buffer(n, &s->vbuf[i]);
    }
}
static int bad(PdirectNvn2 *n, uint32_t op) {
    n->st.skipped_ops++;
    nvn2_log_once(n, 0x200 + op, "op %u has arguments out of range", op);
    return 0;
}

// The game leaves whatever was there in the bits that its state objects do not use. They must not make another pipeline.
_Static_assert(sizeof(PdirectNvn2BlendSt) == 8 && sizeof(PdirectNvn2DsSt) == 8, "state objects of 8 bytes");
static uint64_t low_bits(const uint8_t *bytes, uint32_t bits) {
    uint64_t v;
    memcpy(&v, bytes, sizeof v);
    return v & ((1ull << bits) - 1);
}
static void set_state(PdirectNvn2 *n, void *to, const void *from, size_t bytes) { // games bind the same again and again
    if (memcmp(to, from, bytes)) memcpy(to, from, bytes), n->dirty |= D_STATE;
}
static int bind_state(PdirectNvn2 *n, const PdirectNvn2OpBindState *b) {
    PipeKey *k = &n->s->key;
    switch (b->kind) {
    case 0: {
        PdirectNvn2BlendSt v;
        memcpy(&v, &(uint64_t){low_bits(b->bytes, 37)}, sizeof v);
        set_state(n, &k->blend[v.target], &v, sizeof v);
        break;
    }
    case 1: {
        PdirectNvn2ColorSt v;
        memcpy(&v, b->bytes, sizeof v);
        v = (PdirectNvn2ColorSt){v.blend_en, v.logic_op, v.alpha_func};
        if (v.alpha_func != k->color.alpha_func) n->dirty |= D_PROGRAM;
        set_state(n, &k->color, &v, sizeof v);
        break;
    }
    case 2: set_state(n, &k->mask, b->bytes, sizeof k->mask); break;
    case 3: set_state(n, &k->ms, b->bytes, sizeof k->ms); break;
    case 4: {
        PdirectNvn2PolySt v;
        memcpy(&v, b->bytes, sizeof v);
        v = (PdirectNvn2PolySt){v.cull, v.front, v.mode, v.offset_en};
        set_state(n, &k->poly, &v, sizeof v);
        break;
    }
    case 5: set_state(n, &k->ds, &(uint64_t){low_bits(b->bytes, 39)}, sizeof k->ds); break;
    case 6: memcpy(&n->s->point_size, b->bytes, 4), n->support_fresh = 0; break;
    default: return bad(n, PDIRECT_NVN2_OP_BIND_STATE);
    }
    return 1;
}
static int in(int first, int count, int cap) { return first >= 0 && count >= 0 && first <= cap && count <= cap - first; }

static void end_pass(PdirectNvn2 *n) {                                   // for PdirectNvn2Host.passed
    const uint32_t draws = (uint32_t)(n->st.draws - n->pass_from);
    n->pass_from = n->st.draws;
    if (!n->host.passed || !draws || n->error || !send(n, 0)) return;
    n->error = pdirect_fence_wait(n->d, n->last, n->wait_ms);
    if (n->error) return;
    n->host.passed(n->host.ctx, n->submission, &n->s->rt, draws);
    idle(n);
    if (++n->part == n->cfg.parts) begin(n);
    else n->c = &n->frame.chunk[n->part], nvn2_forget(n);
}
void pdirect_nvn2_set_passed(PdirectNvn2 *n, void (*passed)(void *ctx, uint32_t submission, const PdirectNvn2OpSetRt *targets, uint32_t draws)) { n->host.passed = passed, n->pass_from = n->st.draws; }
static void set_targets(PdirectNvn2 *n, const PdirectNvn2OpSetRt *r) {
    State *s = n->s;
    end_pass(n);
    s->rt = *r;
    if (s->rt.n < 0) s->rt.n = 0;
    if (s->rt.n > 8) s->rt.n = 8;
    for (int i = 0; i < 9; i++) {                                        // the log's textures are not ours to keep
        const PdirectNvn2Tex **t = i < 8 ? &s->rt.color[i] : &s->rt.depth;
        if (i < 8 && i >= s->rt.n) *t = NULL;
        if (*t) s->rt_tex[i] = **t, *t = &s->rt_tex[i];
    }
    n->dirty |= D_RT;
}

// The game's condition is evaluated here, not on the GPU: a counter that the GPU has not written yet counts as the reference
// backend sees it. Timestamps leave 0 in the counter; samples are unknown, and an unknown counter draws.
static int counter(PdirectNvn2 *n, uint64_t addr, uint64_t *v) {         // 0: unreadable, 1: read, 2: unknown
    *v = 0;
    for (uint32_t i = 0; i < n->reports; i++)
        if (n->report[i].addr == addr) return n->report[i].unknown ? 2 : 1;
    const void *p = nvn2_cpu(&n->mem, addr, 8);
    if (!p) return 0;
    memcpy(v, p, 8);
    return 1;
}
static void report(PdirectNvn2 *n, uint64_t type, uint64_t addr) {
    uint32_t i = 0;
    while (i < n->reports && n->report[i].addr != addr) i++;
    if (i == sizeof n->report / sizeof *n->report) memmove(n->report, n->report + 1, sizeof n->report - sizeof *n->report), i--;
    else if (i == n->reports) n->reports++;
    n->report[i].addr = addr, n->report[i].unknown = type == 1;
    uint64_t left, gpu = nvn2_gpu(n, addr, 16, &left);
    if (!gpu || left < 16 || gpu & 7) return;
    if (type != 1 && !(n->host.time_report && n->host.time_report(n->host.ctx, addr))) {
        nvn2_wrote(&n->mem, addr, 16);
        pdirect_fill(n->c, gpu, 8, 0);
        pdirect_timestamp(n->c, gpu + 8);
        n->worked = n->drop_l2 = 1;
    }
}

static void update_uniforms(PdirectNvn2 *n, const PdirectNvn2OpUpdateUb *u) {
    uint64_t left, gpu = nvn2_gpu(n, u->dst, u->size, &left), from;
    if (!u->size) return;
    if (!gpu || left < u->size || u->size > 65536 || (gpu | u->size) & 3) { bad(n, PDIRECT_NVN2_OP_UPDATE_UB); return; }
    if (!nvn2_room(n, 256, (uint32_t)u->size + 256)) return;
    void *t = nvn2_table(n, (uint32_t)u->size, 64, &from);
    if (!t) return;
    memcpy(t, u->data, u->size);
    nvn2_gpu_writes(n, u->dst, u->size), nvn2_updated(n, u->dst, u->size, u->data);
    nvn2_barrier(n);
    pdirect_copy(n->c, gpu, from, (uint32_t)u->size);
    pdirect_barrier(n->c, PDIRECT_ACCESS_COPY_WRITE, PDIRECT_ACCESS_ALL_ & ~PDIRECT_ACCESS_COLOR & ~PDIRECT_ACCESS_DEPTH);
}
static void copy_buffer(PdirectNvn2 *n, uint64_t to, uint64_t from, uint64_t size) {
    nvn2_gpu_writes(n, to, size);
    nvn2_barrier(n);
    while (size) {
        uint64_t to_left, from_left, a = nvn2_gpu(n, to, size, &to_left), b = nvn2_gpu(n, from, size, &from_left), part = size;
        if (!a || !b || !nvn2_room(n, 256, 0)) { bad(n, PDIRECT_NVN2_OP_COPY_B2B); return; }
        part = part < to_left ? part : to_left, part = part < from_left ? part : from_left, part = part < 32u << 20 ? part : 32u << 20;
        pdirect_copy(n->c, a, b, (uint32_t)part);
        to += part, from += part, size -= part, n->worked = 1;
    }
    nvn2_barrier(n);
}

static void run(PdirectNvn2 *n, const void *log, int depth);
static int op(PdirectNvn2 *n, const PdirectNvn2OpHdr *h, int depth) {    // 0: the log ends
    State *s = n->s;
    const void *a = h + 1;
    switch (h->op) {
    case PDIRECT_NVN2_OP_END: return 0;
    case PDIRECT_NVN2_OP_BEGIN: if (!depth) s->copy_stride = 0; break;
    case PDIRECT_NVN2_OP_WAIT_EVENT: case PDIRECT_NVN2_OP_SET_TEX_POOL: case PDIRECT_NVN2_OP_SET_SAMP_POOL:
    case PDIRECT_NVN2_OP_RESET_COUNTER: break;
    case PDIRECT_NVN2_OP_COPY_STRIDE: s->copy_stride = ((const PdirectNvn2OpCopyStride *)a)->stride; break;
    case PDIRECT_NVN2_OP_COPY_B2T: nvn2_copy_buffer_image(n, a, 1); break;
    case PDIRECT_NVN2_OP_COPY_T2B: nvn2_copy_buffer_image(n, a, 0); break;
    case PDIRECT_NVN2_OP_COPY_T2T: nvn2_copy_images(n, a); break;
    case PDIRECT_NVN2_OP_CALL: {
        uint64_t target;
        memcpy(&target, a, 8);
        if (depth >= CALLS_MAX) return bad(n, h->op), 1;
        n->op_back[depth] = (const uint8_t *)h + ((h->size + 7) & ~7u);
        run(n, (const void *)(uintptr_t)target, depth + 1);
        break;
    }
    case PDIRECT_NVN2_OP_SIGNAL_EVENT: {
        const PdirectNvn2OpEvent *e = a;
        uint64_t left, gpu = nvn2_gpu(n, e->val, 4, &left);
        for_cpu(n);
        nvn2_wrote(&n->mem, e->val, 4);
        if (gpu && left >= 4 && !(gpu & 3)) pdirect_fill(n->c, gpu, 4, e->value), n->worked = n->drop_l2 = 1;
        break;
    }
    case PDIRECT_NVN2_OP_REPORT_COUNTER: report(n, ((const PdirectNvn2OpReportCounter *)a)->type, ((const PdirectNvn2OpReportCounter *)a)->addr); break;
    case PDIRECT_NVN2_OP_COPY_B2B: { const PdirectNvn2OpCopyB2b *c = a; copy_buffer(n, c->dst, c->src, c->size); break; }
    case PDIRECT_NVN2_OP_UPDATE_UB: update_uniforms(n, a); break;
    case PDIRECT_NVN2_OP_SET_RT: set_targets(n, a); break;
    case PDIRECT_NVN2_OP_CLEAR_COLOR: nvn2_clear_color(n, a); break;
    case PDIRECT_NVN2_OP_CLEAR_DS: nvn2_clear_depth(n, a); break;
    case PDIRECT_NVN2_OP_VIEWPORTS: {
        const PdirectNvn2OpViewports *v = a;
        if (v->first > 0 || v->n < 1) break;                             // only the first is there
        if (v->n > 1) nvn2_log_once(n, 0x300, "%d viewports: only the first is used", v->n);
        memcpy(s->viewport, v->v[0], sizeof s->viewport), s->has_viewport = 1;
        n->dirty |= D_VIEWPORT, n->support_fresh = 0;
        if (!s->key.present && !s->rt_image[8]) n->dirty |= D_RT;        // it gives the pass its size
        break;
    }
    case PDIRECT_NVN2_OP_SCISSOR: memcpy(s->scissor, a, sizeof s->scissor), s->has_scissor = 1, n->dirty |= D_SCISSOR; break;
    case PDIRECT_NVN2_OP_DEPTH_RANGE: memcpy(s->depth_range, a, sizeof s->depth_range), n->dirty |= D_VIEWPORT; break;
    case PDIRECT_NVN2_OP_BIND_PROGRAM: {
        const PdirectNvn2OpBindProgram *b = a;
        for (int st = 0; st < STAGES; st++) {
            if (!(b->stages >> st & 1) || (b->prog && s->has_prog[st] && !memcmp(&s->prog[st], b->prog, sizeof *b->prog))) continue;
            n->dirty |= D_PROGRAM;
            s->has_prog[st] = b->prog != NULL;
            if (b->prog) s->prog[st] = *b->prog;
        }
        break;
    }
    case PDIRECT_NVN2_OP_BIND_STATE: bind_state(n, a); break;
    case PDIRECT_NVN2_OP_BIND_VATTR: {
        const PdirectNvn2OpBindVattr *b = a;
        if (!in(b->first, b->n, 16)) return bad(n, h->op), 1;
        uint8_t v[sizeof s->vattr] = {0};
        memcpy(v + b->first * sizeof *s->vattr, b->st, (size_t)b->n * sizeof *s->vattr);
        if (memcmp(s->vattr, v, sizeof v)) memcpy(s->vattr, v, sizeof v), n->dirty |= D_VERTEX | D_LAYOUT;
        break;
    }
    case PDIRECT_NVN2_OP_BIND_VSTREAM: {
        const PdirectNvn2OpBindVstream *b = a;
        if (!in(b->first, b->n, 16)) return bad(n, h->op), 1;
        uint8_t v[sizeof s->vstream] = {0};
        memcpy(v + b->first * sizeof *b->st, b->st, (size_t)b->n * sizeof *b->st);
        if (memcmp(s->vstream, v, sizeof v)) memcpy(s->vstream, v, sizeof v), n->dirty |= D_VERTEX | D_LAYOUT;
        break;
    }
    case PDIRECT_NVN2_OP_BIND_VBUF: {
        const PdirectNvn2OpBindVbuf *b = a;
        if (!in(b->first, b->n, 16)) return bad(n, h->op), 1;
        for (int i = 0; i < b->n; i++) {
            Buffer *to = &s->vbuf[b->first + i];
            if (to->addr == b->r[i].address && to->size == b->r[i].size) continue;
            to->addr = b->r[i].address, to->size = b->r[i].size, nvn2_resolve_buffer(n, to);
            n->dirty |= D_VERTEX;
        }
        break;
    }
    case PDIRECT_NVN2_OP_BIND_UBO: case PDIRECT_NVN2_OP_BIND_SSBO: {
        const PdirectNvn2OpBindBuf *b = a;
        const int uniform = h->op == PDIRECT_NVN2_OP_BIND_UBO;
        if (b->stage < 0 || b->stage >= STAGES || b->index < 0 || b->index >= (uniform ? (int)UNIFORMS : (int)STORAGES)) return bad(n, h->op), 1;
        Buffer *to = uniform ? &s->ubo[b->stage][b->index] : &s->ssbo[b->stage][b->index];
        if (to->addr == b->addr && to->size == b->size) break;
        to->addr = b->addr, to->size = b->size, nvn2_resolve_buffer(n, to);
        if (uniform) n->dirty_slots[b->stage] |= 1u << (SLOT_UNIFORMS + b->index), n->ubo_moved[b->stage] |= 1u << b->index;
        else n->c0_fresh = 0, n->storage_dirty[b->stage] = 1;
        break;
    }
    case PDIRECT_NVN2_OP_BIND_TEX: case PDIRECT_NVN2_OP_BIND_IMG: {
        const PdirectNvn2OpBindHandles *b = a;
        const int image = h->op == PDIRECT_NVN2_OP_BIND_IMG;
        if (b->stage < 0 || b->stage >= STAGES || b->n > 32 || !in(b->first, b->n, image ? IMAGES : TEXTURES)) return bad(n, h->op), 1;
        uint64_t *to = image ? &s->handle[b->stage].i[b->first] : &s->handle[b->stage].t[b->first];
        uint64_t changed = 0;                                            // mostly it is one handle: no calls for that
        for (int i = 0; i < b->n; i++) {
            uint64_t v;
            memcpy(&v, (const uint8_t *)b->h + 8 * i, 8);
            changed |= to[i] ^ v, to[i] = v;
            if (!image && (v & 0xfffff) < n->cfg.textures) __builtin_prefetch(&n->slot_ok[v & 0xfffff]);
        }
        if (changed) n->handles_dirty[b->stage] = 1;
        break;
    }
    case PDIRECT_NVN2_OP_BIND_SAMP: break;                               // shaders take their sampler from the texture's handle
    case PDIRECT_NVN2_OP_STENCIL: {
        const PdirectNvn2OpStencil *t = a;
        for (int f = 0; f < 2; f++) {
            if (!(t->face >> f & 1)) continue;
            if (t->which == 0) s->stencil[f].compare_mask = (uint8_t)t->value_mask;
            else if (t->which == 1) s->stencil[f].write_mask = (uint8_t)t->mask;
            else s->stencil[f].ref = (uint8_t)t->ref;
        }
        n->dirty |= D_STENCIL;
        break;
    }
    case PDIRECT_NVN2_OP_POLY_OFFSET: memcpy(s->bias, a, sizeof s->bias), n->dirty |= D_BIAS; break;
    case PDIRECT_NVN2_OP_BLEND_COLOR: memcpy(s->blend_color, a, sizeof s->blend_color), n->dirty |= D_BLEND_COLOR; break;
    case PDIRECT_NVN2_OP_ALPHA_REF: memcpy(&s->alpha_ref, a, 4), n->support_fresh = 0; break;
    case PDIRECT_NVN2_OP_DEPTH_CLAMP: s->key.clamp = ((const PdirectNvn2OpFlag *)a)->value != 0, n->dirty |= D_STATE; break;
    case PDIRECT_NVN2_OP_RASTER_DISCARD: s->discard = ((const PdirectNvn2OpFlag *)a)->value != 0; break;
    case PDIRECT_NVN2_OP_PRIM_RESTART: s->restart_on = ((const PdirectNvn2OpPrimRestart *)a)->enable != 0, s->restart_index = ((const PdirectNvn2OpPrimRestart *)a)->index; break;
    case PDIRECT_NVN2_OP_RENDER_ENABLE: s->render_off = !((const PdirectNvn2OpFlag *)a)->value; break;
    case PDIRECT_NVN2_OP_RENDER_COND: {
        const PdirectNvn2OpRenderCond *c = a;
        uint64_t x, y;
        const int rx = counter(n, c->addr, &x), ry = counter(n, c->addr + 16, &y);
        s->render_off = rx == 1 && ry == 1 && (c->mode ? x == y : x != y);
        break;
    }
    case PDIRECT_NVN2_OP_PUSH_CONST: {
        const PdirectNvn2OpPushConst *p = a;
        if (p->stage < 0 || p->stage >= STAGES || !in(p->offset, p->size, C24_BYTES)) return bad(n, h->op), 1;
        for (int st = 0; st < STAGES; st++)                              // a graphics push reaches every graphics stage
            if ((st == PDIRECT_NVN2_STAGE_CS) == (p->stage == PDIRECT_NVN2_STAGE_CS))
                memcpy(s->push[st] + p->offset, p->data, (size_t)p->size), n->push_gpu[st] = 0, n->dirty_slots[st] |= 1u << SLOT_PUSH;
        break;
    }
    case PDIRECT_NVN2_OP_BARRIER: nvn2_barrier(n); break;
    case PDIRECT_NVN2_OP_QUEUE: queue(n, ((const PdirectNvn2OpQueue *)a)->id); break;
    case PDIRECT_NVN2_OP_DRAW: nvn2_draw(n, a); break;
    case PDIRECT_NVN2_OP_DRAW_IDX: nvn2_draw_indexed(n, a); break;
    case PDIRECT_NVN2_OP_DRAW_IDX_IND: nvn2_draw_indirect(n, a); break;
    case PDIRECT_NVN2_OP_DRAW_MESH: nvn2_draw_mesh(n, a); break;
    case PDIRECT_NVN2_OP_DISPATCH: nvn2_dispatch(n, a, 0); break;
    case PDIRECT_NVN2_OP_DISPATCH_IND: nvn2_dispatch(n, &(PdirectNvn2OpDispatch){0}, ((const PdirectNvn2OpDispatchInd *)a)->ind); break;
    case PDIRECT_NVN2_OP_CLEAR_BUF: {
        const PdirectNvn2OpClearBuf *c = a;
        uint64_t left, gpu = nvn2_gpu(n, c->addr, c->size, &left);
        if (!gpu || left < c->size || (gpu | c->size) & 3) return bad(n, h->op), 1;
        nvn2_gpu_writes(n, c->addr, c->size);
        nvn2_barrier(n), pdirect_fill(n->c, gpu, c->size, c->value), n->worked = 1, nvn2_barrier(n);
        break;
    }
    default:                                                             // clears of textures
        n->st.skipped_ops++;
        nvn2_log_once(n, 0x400 + h->op, "op %u is not there yet", h->op);
    }
    return 1;
}
static void step(PdirectNvn2 *n, uint64_t before, const PdirectNvn2OpHdr *h) {
    const uint64_t done = n->st.draws + n->st.dispatches;
    if (done == before || done < n->cfg.step_from || (n->step_until && done > n->step_until) || done / n->cfg.step == before / n->cfg.step) return;
    if (n->step_how == PDIRECT_NVN2_STEP_BARRIER) { n->worked = n->drop_l2 = 1, nvn2_barrier(n); return; }
    if (n->step_how == PDIRECT_NVN2_STEP_STATE) { nvn2_forget(n); return; }
    if (!send(n, 0)) return;
    if (n->step_how == PDIRECT_NVN2_STEP_SUBMIT) {
        if (++n->part == n->cfg.parts) begin(n);
        else n->c = &n->frame.chunk[n->part], nvn2_forget(n);
        return;
    }
    n->error = pdirect_fence_wait(n->d, n->last, 1000);
    if (n->error) {
        const State *s = n->s;
        nvn2_log(n, "the GPU did not end draw or dispatch %llu (op %u, submission %u): %s", (unsigned long long)done, h->op, n->submission, n->d->error);
        for (int i = 0; i < STAGES; i++)
            if (s->has_prog[i]) nvn2_log(n, "  stage %d: program %llu", i, (unsigned long long)s->prog[i].serial);
        return;
    }
    if (n->host.stepped) {
        const int stage = n->st.draws == n->step_draws ? PDIRECT_NVN2_STAGE_CS : PDIRECT_NVN2_STAGE_FS;
        n->step_draws = n->st.draws;
        n->host.stepped(n->host.ctx, done, &n->s->rt, n->s->has_prog[stage] ? n->s->prog[stage].serial : 0);
    }
    idle(n);
    if (++n->part == n->cfg.parts) begin(n);
    else n->c = &n->frame.chunk[n->part], nvn2_forget(n);
}
static int left_out(const PdirectNvn2 *n, uint32_t op, uint64_t number) {
    if (!n->cfg.step || n->step_how != PDIRECT_NVN2_STEP_LEAVE_OUT || number < n->cfg.step_from || (n->step_until && number > n->step_until)) return 0;
    return op == PDIRECT_NVN2_OP_DRAW || op == PDIRECT_NVN2_OP_DRAW_IDX || op == PDIRECT_NVN2_OP_DRAW_IDX_IND || op == PDIRECT_NVN2_OP_DRAW_MESH;
}
#define BIT(name) (1ull << PDIRECT_NVN2_OP_##name)
static const uint64_t STATE_OPS = BIT(BIND_PROGRAM) | BIT(BIND_STATE) | BIT(BIND_VATTR) | BIT(BIND_VSTREAM) | BIT(BIND_VBUF) | BIT(BIND_UBO) | BIT(BIND_SSBO) | BIT(BIND_TEX) | BIT(BIND_SAMP) | BIT(BIND_IMG);
_Static_assert(PDIRECT_NVN2_OP_COUNT <= 64, "a bit for each operation");
static void run(PdirectNvn2 *n, const void *log, int depth) {
    const PdirectNvn2OpHdr *h = log;
    while (h && !n->error) {
        n->st.ops++;
        if (h->op == PDIRECT_NVN2_OP_JUMP) {
            uint64_t target;
            memcpy(&target, h + 1, 8);
            h = (const void *)(uintptr_t)target;
            continue;
        }
        if (h->size < sizeof *h || h->op >= PDIRECT_NVN2_OP_COUNT) { n->error = PDIRECT_ERR_STREAM; nvn2_log(n, "a damaged op log: op %u, %u bytes", h->op, h->size); return; }
        __builtin_prefetch((const uint8_t *)h + 512), __builtin_prefetch((const uint8_t *)h + 576);   // a log is read once, from cold memory
        // Most operations only change the state: they need no room.
        if ((1ull << h->op & STATE_OPS)) { if (!op(n, h, depth)) return; h = (const void *)((const uint8_t *)h + ((h->size + 7) & ~7u)); continue; }
        if (!nvn2_room(n, 1024, 4096)) return;
        const uint64_t before = n->st.draws + n->st.dispatches;
        n->op_at = h, n->op_depth = depth;
        if (left_out(n, h->op, before + 1)) n->st.draws++;
        else if (!op(n, h, depth)) return;
        else if (n->cfg.step && n->step_how != PDIRECT_NVN2_STEP_LEAVE_OUT && !n->error) step(n, before, h);
        h = (const void *)((const uint8_t *)h + ((h->size + 7) & ~7u));
    }
}

// ---- the interface ----

void pdirect_nvn2_set_steps(PdirectNvn2 *n, uint32_t every, uint64_t from, uint64_t until, int how) {
    n->cfg.step = every, n->cfg.step_from = from, n->step_until = until, n->step_how = how;
}

static void read_times(PdirectNvn2 *n) {                                 // of what the GPU has done
    for (; n->times_read != n->timed; n->times_read++) {
        const uint64_t *t = (const uint64_t *)(const void *)(n->times.cpu + n->times_read % TIMES * 16ull);
        if (!__atomic_load_n(&t[1], __ATOMIC_ACQUIRE)) break;
        const uint32_t which = n->times_read % TIMES, parts = n->part_times[which];
        const uint64_t *of = parts > TIMED_PARTS ? t : (const uint64_t *)(const void *)(n->times.cpu + part_time(which, 0));
        if (parts && parts <= TIMED_PARTS && !__atomic_load_n(&of[2 * parts - 1], __ATOMIC_ACQUIRE)) break;   // the last thing the GPU writes
        if (t[1] > t[0]) n->st.gpu_span_ns += (t[1] - t[0]) * 10;        // 100 MHz
        for (uint32_t i = 0; i < (parts > TIMED_PARTS ? 1 : parts); i++) {   // where two overlap, once
            const uint64_t from = of[2 * i] > n->busy_until ? of[2 * i] : n->busy_until, to = of[2 * i + 1];
            if (to > from) n->st.gpu_ns += (to - from) * 10, n->busy_until = to;
        }
    }
}

PdirectResult pdirect_nvn2_submit(PdirectNvn2 *n, const void *const *logs, uint32_t count, PdirectFence *fence) {
    const uint64_t start = nvn2_now(), resolved = n->st.resolve_ns, waited = n->waited_ns + n->d->stats.wait_ns;
    read_times(n);
    n->submission++, n->updates = 0, n->reports = 0, n->error = PDIRECT_OK;
    nvn2_images_sweep(n), n->st.keep_ns += nvn2_now() - start;
    resolve_all(n);
    const uint64_t time_at = n->times.gpu + n->timed % TIMES * 16ull;
    const int timed = n->timed - n->times_read < TIMES;
    n->timing = timed ? n->timed % TIMES + 1 : 0;
    if (timed) n->part_times[n->timing - 1] = 0;
    if (!begin(n)) return n->timing = 0, n->error;
    n->dirty |= D_RT;
    if (timed) memset(n->times.cpu + n->timed % TIMES * 16ull, 0, 16), pdirect_timestamp(n->c, time_at);
    if (n->mark) nvn2_span(n, PDIRECT_NVN2_SPAN_OTHER, 0, 0, 0);
    for (uint32_t i = 0; i < count && !n->error; i++) n->logs = logs + i + 1, n->log_left = count - i - 1, run(n, logs[i], 0);
    n->op_at = NULL, n->log_left = 0;
    end_pass(n);
    nvn2_recode_flush(n);
    nvn2_write_back(n);
    if (n->mark && nvn2_room(n, 64, 0)) nvn2_span(n, 0, 0, 0, 0);
    if (timed && nvn2_room(n, 64, 0)) pdirect_timestamp(n->c, time_at + 8), n->timed++;
    send(n, 0);
    n->timing = 0;
    if (timed && !n->error) __atomic_store_n(&n->times_fence[(n->timed - 1) % TIMES], n->last.value, __ATOMIC_RELEASE);
    n->c = NULL;
    n->fence_of[n->submission % FENCES] = n->last;
    if (fence) *fence = n->last;
    const uint64_t wait = n->waited_ns + n->d->stats.wait_ns - waited;
    n->st.wait_ns += wait, n->st.record_ns += nvn2_now() - start - (n->st.resolve_ns - resolved) - wait;
    return n->error;
}
uint64_t pdirect_nvn2_ended(const PdirectNvn2 *n, PdirectFence f) {
    for (uint32_t i = 0; f.value && i < TIMES; i++)
        if (__atomic_load_n(&n->times_fence[i], __ATOMIC_ACQUIRE) == f.value) return __atomic_load_n((const uint64_t *)(const void *)(n->times.cpu + i * 16ull + 8), __ATOMIC_ACQUIRE);
    return 0;
}
PdirectResult pdirect_nvn2_finish(PdirectNvn2 *n) {
    const PdirectResult r = n->last.value ? pdirect_fence_wait(n->d, n->last, n->wait_ms) : PDIRECT_OK;
    pdirect_mem_poll(n->d);
    if (!r) idle(n), read_times(n);
    if (!r && n->mark) read_marks(n);
    return r;
}

PdirectResult pdirect_nvn2_present(PdirectNvn2 *n, const PdirectNvn2Tex *t) { return pdirect_nvn2_present_part(n, t, NULL); }
PdirectResult pdirect_nvn2_present_part(PdirectNvn2 *n, const PdirectNvn2Tex *t, const uint32_t part[4]) {
    if (part && (!part[2] || !part[3] || part[2] > t->d.width || part[3] > t->d.height || part[0] > t->d.width - part[2] || part[1] > t->d.height - part[3])) return PDIRECT_ERR_ARGUMENT;
    PdirectMem screen;
    PdirectResult r = pdirect_display_acquire(n->d, &screen);
    if (r) return r;
    n->submission++, n->updates = 0, n->error = PDIRECT_OK;
    if (!begin(n)) return n->error;
    Image *im = nvn2_image(n, t);
    nvn2_recode_flush(n);
    n->presenting = 1, nvn2_barrier(n), n->presenting = 0;               // the picture may still be in the making
    PdirectTargets to = {.color[0] = {.surface = &n->d->display_surface, .gpu = screen.gpu}};
    pdirect_set_targets(n->c, &to);
    if (!im || im->sparse || im->key.type) nvn2_log_once(n, 0x500, "the presented texture has no image");
    else {
        uint32_t v[8];
        uint64_t gpu;
        PdirectTextureView view = {.type = PDIRECT_VIEW_2D_ARRAY, .mips = 1, .layers = 1}; // texels as they are: sRGB stays encoded
        view.format = nvn2_format(im, t->d.format);
        view.format = view.format == PDIRECT_FORMAT_RGBA8_SRGB ? PDIRECT_FORMAT_RGBA8_UNORM : view.format == PDIRECT_FORMAT_BGRA8_SRGB ? PDIRECT_FORMAT_BGRA8_UNORM : view.format;
        const uint32_t sw = n->d->display_width, sh = n->d->display_height;
        const int scaled = part && (part[0] || part[1] || part[2] != sw || part[3] != sh);
        if (scaled) view.type = PDIRECT_VIEW_2D;
        uint8_t *at = nvn2_table(n, 48, 64, &gpu);
        if (scaled && !n->has_scale_pipe) {
            r = pdirect_shader_load(n->d, SH_SCALE_PS, sizeof SH_SCALE_PS, &n->scale_ps);
            if (!r) r = pdirect_pipeline_pack(n->d, &(PdirectPipelineDesc){.vs = &n->full_vs, .ps = &n->scale_ps}, &n->scale_pipe);
            if (r) return r;
            n->has_scale_pipe = 1;
        }
        if (!n->has_copy_pipe) {
            r = pdirect_shader_load(n->d, SH_FETCH_PS, sizeof SH_FETCH_PS, &n->copy_ps);
            if (!r) r = pdirect_pipeline_pack(n->d, &(PdirectPipelineDesc){.vs = &n->full_vs, .ps = &n->copy_ps}, &n->copy_pipe);
            if (r) return r;
            n->has_copy_pipe = 1;
        }
        if (!at || !pdirect_texture_desc(v, &im->s, im->gpu, &view)) return PDIRECT_ERR_ARGUMENT;
        memcpy(at, v, 32);
        const uint32_t w = scaled || im->key.w > sw ? sw : im->key.w, h = scaled || im->key.h > sh ? sh : im->key.h;
        if (scaled) {
            pdirect_sampler_desc(v, &(PdirectSamplerDesc){.wrap = {PDIRECT_CLAMP, PDIRECT_CLAMP, PDIRECT_CLAMP}, .mag_linear = 1, .min_linear = 1});
            memcpy(at + 32, v, 16);
        }
        pdirect_set_scissor(n->c, 0, 0, w, h);
        pdirect_bind_pipeline(n->c, scaled ? &n->scale_pipe : &n->copy_pipe);
        pdirect_set_user(n->c, PDIRECT_STAGE_PS, PDIRECT_US_TABLE_RES, (const uint32_t[]){(uint32_t)gpu}, 1);
        pdirect_set_push(n->c, PDIRECT_STAGE_VS, (const uint32_t[8]){0}, 8);
        const float map[4] = {scaled ? (float)part[2] / (float)sw / (float)im->key.w : 0, scaled ? (float)part[3] / (float)sh / (float)im->key.h : 0,
                             scaled ? (float)part[0] / (float)im->key.w : 0, scaled ? (float)part[1] / (float)im->key.h : 0};
        uint32_t push[4];
        memcpy(push, map, 16);
        pdirect_set_push(n->c, PDIRECT_STAGE_PS, push, 4);
        pdirect_draw(n->c, 3);
        n->worked = 1;                                                   // it still reads the texture when the next submission starts
    }
    send(n, 1);
    n->c = NULL, n->dirty |= D_RT;
    return n->error;
}

PdirectResult pdirect_nvn2_open(PdirectDevice *d, const PdirectNvn2Config *cfg, const PdirectNvn2Host *host, PdirectNvn2 **out) {
    *out = NULL;
    if (!host || !host->shader || (cfg && (cfg->parts > 16 || cfg->textures > 1 << 19 || cfg->samplers > 4096))) return PDIRECT_ERR_ARGUMENT;
    PdirectNvn2 *n = calloc(1, sizeof *n);
    if (!n) return PDIRECT_ERR_MEMORY;
    n->d = d, n->host = *host, n->wait_ms = 5000;
    if (cfg) n->cfg = *cfg;
    if (!n->cfg.textures) n->cfg.textures = 65536;
    if (!n->cfg.samplers) n->cfg.samplers = 4096;
    if (!n->cfg.parts) n->cfg.parts = 8;
    PdirectResult r = d->cfg.frame_dwords / n->cfg.parts < 16384 || d->cfg.frame_table_bytes / n->cfg.parts < 131072 ? PDIRECT_ERR_ARGUMENT : PDIRECT_OK;
    if (!r) r = nvn2_images_open(n);
    if (!r) r = nvn2_draws_open(n);
    if (!r) r = pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, TIMES * 16 * (1 + TIMED_PARTS), 256, &n->times);
    if (!r && n->cfg.time_spans) r = pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, MARKS * 8, 256, &n->marks);
    if (!r && n->cfg.time_spans && !(n->mark = calloc(MARKS, sizeof *n->mark))) r = PDIRECT_ERR_MEMORY;
    if (!r) queue(n, 0), r = n->error;
    if (r) { pdirect_nvn2_close(n); return r; }
    *out = n;
    return PDIRECT_OK;
}
void pdirect_nvn2_close(PdirectNvn2 *n) {
    if (!n) return;
    pdirect_nvn2_finish(n);
    if (n->times.size) pdirect_mem_retire(n->d, &n->times, n->last);
    if (n->marks.size) pdirect_mem_retire(n->d, &n->marks, n->last);
    nvn2_recode_close(n), nvn2_copies_close(n), nvn2_images_close(n), nvn2_draws_close(n);
    pdirect_mem_poll(n->d);
    for (uint32_t i = 0; i < n->queues; i++) free(n->queue[i]);
    for (int i = 0; i < 4; i++) free(n->scratch[i]);
    for (uint32_t i = 0; i < n->mem.ranges; i++) free(n->mem.range[i].written), free(n->mem.range[i].part), free(n->mem.range[i].ready), free(n->mem.range[i].used), free(n->mem.range[i].wrote);
    free(n->mem.leaving), free(n->mem.range), free(n->mem.vpage), free(n->mem.owner), free(n->mark), free(n);
}
void pdirect_nvn2_stats(const PdirectNvn2 *n, PdirectNvn2Stats *out) { *out = n->st; }

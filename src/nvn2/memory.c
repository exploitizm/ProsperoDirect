// Guest addresses: which memory lies behind them.
#include "internal.h"

#include <stdlib.h>
#include <string.h>

static uint32_t find(const Memory *m, uint64_t guest) {                  // the first range that ends after guest
    uint32_t lo = 0, hi = m->ranges;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2;
        if (m->range[mid].guest + m->range[mid].size <= guest) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
const Range *nvn2_range(const Memory *m, uint64_t guest) {
    uint16_t *hint = &((Memory *)m)->recent[(guest >> 24 ^ guest >> 30) % 256];   // hints only: every NVN2 context has one thread
    if (*hint < m->ranges && guest - m->range[*hint].guest < m->range[*hint].size) return &m->range[*hint];
    const uint32_t i = find(m, guest);
    if (i == m->ranges || m->range[i].guest > guest) return NULL;
    if (i <= UINT16_MAX) *hint = (uint16_t)i;
    return &m->range[i];
}

static uint32_t page_at(const Memory *m, uint64_t page) {                // its entry, or the free one where it would go
    uint32_t i = (uint32_t)(page * 0x9E3779B97F4A7C15ull >> 40) & (m->vpage_cap - 1);
    while (m->vpage[i].page && m->vpage[i].page != page) i = (i + 1) & (m->vpage_cap - 1);
    return i;
}
uint64_t nvn2_physical(const Memory *m, uint64_t guest) {
    if (nvn2_range(m, guest)) return guest;
    if (!m->vpage_cap) return 0;
    const uint64_t p = m->vpage[page_at(m, guest >> 16)].physical;
    return p ? p + (guest & 0xffff) : 0;
}

uint64_t nvn2_gpu(PdirectNvn2 *n, uint64_t guest, uint64_t need, uint64_t *left) {
    const Memory *m = &n->mem;
    Range *r = (Range *)nvn2_range(m, guest);
    uint64_t most = ~0ull;
    if (!r) {
        const uint64_t p = nvn2_physical(m, guest);
        if (!p || !(r = (Range *)nvn2_range(m, p))) return 0;
        most = GUEST_PAGE - (guest & 0xffff), guest = p;
    }
    uint64_t rest = r->guest + r->size - guest;
    if (rest > most) rest = most;
    if (r->ready) {
        const uint64_t base = r->guest >> 16, last = (r->guest + r->size - 1) >> 16;
        uint64_t p = guest >> 16, end = (guest + (need < rest ? need : rest) + 0xffff) >> 16;   // the pages needed, and those after them that are there already
        while (p < end) {
            if (p >= r->run_lo && p < r->run_hi) { p = r->run_hi; continue; }   // a pointer may ask for all of a pool
            if (r->ready[p - base]) { p++; continue; }
            uint64_t to = p + 1;
            while (to < end && !r->ready[to - base]) to++;
            const uint64_t lo = p << 16 > r->guest ? p << 16 : r->guest, hi = to << 16 < r->guest + r->size ? to << 16 : r->guest + r->size;
            const uint64_t start = nvn2_now();
            const int ok = n->host.guest_needed && n->host.guest_needed(n->host.ctx, lo, hi - lo);
            n->st.guest_ns += nvn2_now() - start;
            if (!ok) { nvn2_log_once(n, 0x900, "no memory for the GPU at 0x%llx", (unsigned long long)lo); break; }
            memset(r->ready + (p - base), 1, to - p), p = to, n->mem.changes++;
        }
        // What is ready stays so, and pools have ten thousands of pages: the run found last is not counted again.
        const uint64_t from = p;
        while (p <= last && r->ready[p - base]) {
            uint64_t eight = 0;
            if (p >= r->run_lo && p < r->run_hi) { p = r->run_hi; continue; }
            if (p + 7 <= last) memcpy(&eight, r->ready + (p - base), 8);
            p += eight == 0x0101010101010101ull ? 8 : 1;
        }
        if (p > from) {
            if (from <= r->run_hi && p >= r->run_lo && r->run_hi) r->run_lo = from < r->run_lo ? from : r->run_lo, r->run_hi = p > r->run_hi ? p : r->run_hi;
            else if (p - from > r->run_hi - r->run_lo) r->run_lo = from, r->run_hi = p;
        }
        if (p << 16 <= guest) return 0;
        if ((p << 16) - guest < rest) rest = (p << 16) - guest;
    }
    *left = rest;
    return r->gpu + (guest - r->guest);
}
void *nvn2_cpu(const Memory *m, uint64_t guest, uint64_t size) {
    const uint64_t p = nvn2_physical(m, guest);
    const Range *r = p ? nvn2_range(m, p) : NULL;
    if (!r || size > r->guest + r->size - p || (p != guest && size > GUEST_PAGE - (guest & 0xffff))) return NULL;
    return r->cpu + (p - r->guest);
}
int nvn2_copy_out(const Memory *m, uint64_t guest, void *to, uint64_t size) {
    uint8_t *out = to;
    int any = 0;
    while (size) {
        const uint64_t p = nvn2_physical(m, guest);
        const Range *r = p ? nvn2_range(m, p) : NULL;
        uint64_t part = r && p == guest ? r->guest + r->size - p : GUEST_PAGE - (guest & 0xffff);
        if (r && part > r->guest + r->size - p) part = r->guest + r->size - p;
        if (part > size) part = size;
        if (r) memcpy(out, r->cpu + (p - r->guest), part), any = 1;
        else memset(out, 0, part);
        out += part, guest += part, size -= part;
    }
    return any;
}
void nvn2_copy_in(const Memory *m, uint64_t guest, const void *from, uint64_t size) {
    const uint8_t *in = from;
    while (size) {
        const uint64_t p = nvn2_physical(m, guest);
        const Range *r = p ? nvn2_range(m, p) : NULL;
        uint64_t part = r && p == guest ? r->guest + r->size - p : GUEST_PAGE - (guest & 0xffff);
        if (r && part > r->guest + r->size - p) part = r->guest + r->size - p;
        if (part > size) part = size;
        if (r) memcpy(r->cpu + (p - r->guest), in, part);
        in += part, guest += part, size -= part;
    }
}
uint32_t nvn2_last_write(const Memory *m, uint64_t guest, uint64_t size) {
    uint32_t last = 0;
    for (uint64_t at = guest, part; at < guest + size; at += part) {
        const uint64_t p = nvn2_physical(m, at);
        const Range *r = p ? nvn2_range(m, p) : NULL;
        part = r && p == at ? r->guest + r->size - at : GUEST_PAGE - (at & 0xffff);   // one range, or one page of the virtual space
        if (part > guest + size - at) part = guest + size - at;
        if (!r) continue;
        const uint64_t end = p + (part < r->guest + r->size - p ? part : r->guest + r->size - p) - 1;
        const uint32_t *w = r->written - (r->guest >> 16);
        for (uint64_t i = p >> 16; i <= end >> 16; i++) last = w[i] > last ? w[i] : last;
    }
    return last;
}

int nvn2_written_since(const Memory *m, uint64_t guest, uint64_t size, uint32_t *seen) {
    const uint32_t last = nvn2_last_write(m, guest, size), was = *seen;
    if (last <= was) return 0;
    *seen = last;
    for (uint64_t at = guest & ~0xfffull; at < guest + size; at += 4096) {
        const uint64_t p = nvn2_physical(m, at < guest ? guest : at);
        const Range *r = p ? nvn2_range(m, p) : NULL;
        if (r && r->part[(p >> 12) - (r->guest >> 12)] > was) return 1;
    }
    return 0;
}

uint32_t nvn2_written_parts(const Memory *m, uint64_t guest, uint64_t size, uint32_t seen, uint32_t part, uint32_t from) {
    const uint32_t parts = (uint32_t)((size + part - 1) / part);
    const uint64_t p = nvn2_physical(m, guest);
    const Range *r = p ? nvn2_range(m, p) : NULL;
    if (!r) return from;
    for (uint32_t i = from; i < parts; i++) {
        const uint64_t lo = p - r->guest + (uint64_t)i * part, end = p - r->guest + ((uint64_t)(i + 1) * part < size ? (uint64_t)(i + 1) * part : size);
        for (uint64_t k = lo >> 12; k <= (end - 1) >> 12; k++)
            if (r->part[k] > seen) return i;
    }
    return parts;
}

PdirectResult pdirect_nvn2_map(PdirectNvn2 *n, uint64_t guest, uint64_t size, void *cpu, uint64_t gpu, int how) {
    Memory *m = &n->mem;
    if (!size || (guest | size | gpu) & 4095 || !cpu || !gpu || guest + size < guest) return PDIRECT_ERR_ARGUMENT;
    const uint32_t i = find(m, guest);
    if (i < m->ranges && m->range[i].guest < guest + size) return PDIRECT_ERR_BUSY;
    if (m->ranges == m->range_cap) {
        const uint32_t cap = m->range_cap ? m->range_cap * 2 : 64;
        Range *r = realloc(m->range, cap * sizeof *r);
        if (!r) return PDIRECT_ERR_MEMORY;
        m->range = r, m->range_cap = cap;
    }
    uint32_t *written = calloc((size_t)(((guest + size - 1) >> 16) - (guest >> 16) + 1), 4);
    uint32_t *part = calloc((size_t)(size >> 12), 4);
    uint8_t *ready = how & PDIRECT_NVN2_MAP_LAZY ? calloc((size_t)(((guest + size - 1) >> 16) - (guest >> 16) + 1), 1) : NULL;
    if (!written || !part || (how & PDIRECT_NVN2_MAP_LAZY && !ready)) return free(written), free(part), free(ready), PDIRECT_ERR_MEMORY;
    memmove(m->range + i + 1, m->range + i, (m->ranges - i) * sizeof *m->range);
    m->range[i] = (Range){guest, size, gpu, cpu, written, part, ready, how & PDIRECT_NVN2_MAP_GPU_ONLY, 0, 0};
    m->ranges++, m->changes++;
    return PDIRECT_OK;
}
void pdirect_nvn2_unmap(PdirectNvn2 *n, uint64_t guest) {
    Memory *m = &n->mem;
    const uint32_t i = find(m, guest);
    if (i == m->ranges || m->range[i].guest != guest) return;
    nvn2_images_unmap(n, guest, m->range[i].size);
    free(m->range[i].written), free(m->range[i].part), free(m->range[i].ready);
    m->ranges--, m->changes++;
    memmove(m->range + i, m->range + i + 1, (m->ranges - i) * sizeof *m->range);
}

enum { LARGE = 2 << 20 };
static PageOwner *owner_of(Memory *m, uint64_t physical) {               // its entry, or a new one with call 0; NULL: no memory
    if (m->owners * 2 >= m->owner_cap) {
        const uint32_t cap = m->owner_cap ? m->owner_cap * 2 : 4096, was = m->owner_cap;
        PageOwner *old = m->owner, *o = calloc(cap, sizeof *o);
        if (!o) return NULL;
        m->owner = o, m->owner_cap = cap, m->owners = 0;
        for (uint32_t i = 0; i < was; i++)
            if (old[i].physical) *owner_of(m, old[i].physical) = old[i];
        free(old);
    }
    uint32_t i = (uint32_t)((physical >> 12) * 0x9E3779B97F4A7C15ull >> 40) & (m->owner_cap - 1);
    while (m->owner[i].physical && m->owner[i].physical != physical) i = (i + 1) & (m->owner_cap - 1);
    if (!m->owner[i].physical) m->owner[i].physical = physical, m->owners++;
    return &m->owner[i];
}
// See PdirectNvn2Config.drop_pages.
static void leave_older(PdirectNvn2 *n, uint64_t guest, uint64_t physical, uint64_t size) {
    Memory *m = &n->mem;
    if (!physical || size < LARGE) return;
    if (!++m->calls) m->calls = 1;
    int left = 0;
    for (uint64_t at = 0; at < size; at += GUEST_PAGE) {
        PageOwner *o = owner_of(m, physical + at);
        if (!o) return;
        const uint64_t page = (guest + at) >> 16;
        if (o->call && o->page != page && nvn2_same_sparse(n, o->page << 16, guest + at)) {
            VirtualPage *v = &m->vpage[page_at(m, o->page)];
            if (v->page && v->physical == physical + at) v->physical = 0, nvn2_sparse_moved(n, o->page << 16, GUEST_PAGE), left = 1;
        }
        o->page = page, o->call = m->calls;
    }
    if (left && !n->c) nvn2_sparse_commit(n);                            // its memory serves the new place
}
int nvn2_elsewhere(PdirectNvn2 *n, uint64_t guest, uint64_t lo, uint64_t hi) {
    Memory *m = &n->mem;
    if (!m->owners || !m->vpages) return 0;
    const VirtualPage *v = &m->vpage[page_at(m, guest >> 16)];
    if (!v->page || !v->physical || !v->call) return 0;
    const PageOwner *o = owner_of(m, v->physical);
    return o && o->call > v->call && (o->page << 16 < lo || o->page << 16 >= hi);
}
void nvn2_leave_older(PdirectNvn2 *n, uint64_t guest, uint64_t size) {
    Memory *m = &n->mem;
    if (!m->owners || !m->vpages) return;
    for (uint64_t at = guest; at < guest + size; at += GUEST_PAGE) {
        VirtualPage *v = &m->vpage[page_at(m, at >> 16)];
        if (!v->page || !v->physical || !v->call) continue;
        const PageOwner *o = owner_of(m, v->physical);
        if (o && o->call > v->call && (o->page << 16) - guest < size) v->physical = 0;
    }
}
PdirectResult pdirect_nvn2_map_virtual(PdirectNvn2 *n, uint64_t guest, uint64_t physical, uint64_t size) {
    Memory *m = &n->mem;
    if ((guest | size) & 0xffff || physical & 0xfff || !guest) return PDIRECT_ERR_ARGUMENT;
    if (n->cfg.drop_pages) leave_older(n, guest, physical, size);
    for (uint64_t at = 0; at < size; at += GUEST_PAGE) {
        if (m->vpages * 2 >= m->vpage_cap) {
            const uint32_t cap = m->vpage_cap ? m->vpage_cap * 2 : 4096, was = m->vpage_cap;
            VirtualPage *old = m->vpage, *v = calloc(cap, sizeof *v);
            if (!v) return PDIRECT_ERR_MEMORY;
            m->vpage = v, m->vpage_cap = cap;
            for (uint32_t i = 0; i < was; i++)
                if (old[i].page) v[page_at(m, old[i].page)] = old[i];
            free(old);
        }
        VirtualPage *e = &m->vpage[page_at(m, (guest + at) >> 16)];
        if (!e->page) e->page = (guest + at) >> 16, m->vpages++;
        e->physical = physical ? physical + at : 0, e->call = n->cfg.drop_pages && physical && size >= LARGE ? m->calls : 0;
    }
    m->changes++, m->moves++;
    nvn2_sparse_moved(n, guest, size);
    return PDIRECT_OK;
}

void pdirect_nvn2_guest_written(PdirectNvn2 *n, uint64_t guest, uint64_t size) {
    Memory *m = &n->mem;
    if (!size) return;
    m->writes++;
    for (uint64_t at = guest, part; at < guest + size; at += part) {
        const uint64_t p = nvn2_physical(m, at);
        const Range *r = p ? nvn2_range(m, p) : NULL;
        part = r && p == at ? r->guest + r->size - at : GUEST_PAGE - (at & 0xffff);   // one range, or one page of the virtual space
        if (part > guest + size - at) part = guest + size - at;
        if (!r) continue;
        const uint64_t end = p + (part < r->guest + r->size - p ? part : r->guest + r->size - p) - 1;
        for (uint64_t i = p >> 20; i <= end >> 20; i++) m->wrote[i % 4096] = m->writes;
        for (uint64_t i = p >> 16; i <= end >> 16; i++) r->written[i - (r->guest >> 16)] = m->writes;
        for (uint64_t i = p >> 12; i <= end >> 12; i++) r->part[i - (r->guest >> 12)] = m->writes;
    }
}

// ---- copies of uniform buffers ----

enum { UNIFORM_COPIES = 4096, UNIFORM_PAGES = 16384, WRITTEN_FOR = 16 }; // WRITTEN_FOR: submissions after which a write has long reached memory
static int uniforms_ready(PdirectNvn2 *n) {
    if (!n->uniform) n->uniform = calloc(UNIFORM_COPIES, sizeof *n->uniform);
    if (!n->uniform_page) n->uniform_page = calloc(UNIFORM_PAGES, sizeof *n->uniform_page);
    return n->uniform && n->uniform_page;
}
void nvn2_gpu_writes(PdirectNvn2 *n, uint64_t guest, uint64_t size) {    // from here on, shaders read these bytes in place
    if (!n->cfg.copy_uniforms || !size || !uniforms_ready(n)) return;
    const uint64_t first = guest >> 12, last = (guest + size - 1) >> 12;
    int copied = 0;
    for (uint64_t p = first; p <= last && p - first < UNIFORM_PAGES; p++) {
        n->uniform_page[p % UNIFORM_PAGES].written = n->submission + 1;  // 0: never
        copied |= n->uniform_page[p % UNIFORM_PAGES].copied == n->frame_begun;
    }
    if (!copied) return;
    copied = 0;
    for (uint32_t k = 0; k < n->uniform_lives; k++) {
        const uint32_t i = n->uniform_live[k];
        if (n->uniform[i].frame != n->frame_begun) continue;
        if (n->uniform[i].addr < guest + size && guest < n->uniform[i].addr + n->uniform[i].bytes) n->uniform[i].frame = 0, copied = 1;
    }
    if (!copied) return;                                                 // only next to one
    for (int st = 0; st < STAGES; st++) n->dirty_slots[st] = ~0u;
}
uint64_t nvn2_uniforms(PdirectNvn2 *n, const Buffer *b, uint32_t bytes, uint32_t spare) {
    if (!n->cfg.copy_uniforms || !bytes || bytes > 65536 || !uniforms_ready(n)) return b->gpu;
    const uint32_t at = (uint32_t)(b->addr >> 4 ^ b->addr >> 16) % UNIFORM_COPIES;
    if (n->uniform[at].addr == b->addr && n->uniform[at].bytes >= bytes && n->uniform[at].frame == n->frame_begun) return n->uniform[at].gpu;
    const uint64_t first = b->addr >> 12, last = (b->addr + bytes - 1) >> 12;
    if (n->c->table_size - n->c->table_used < (uint64_t)bytes + 256 + spare) return b->gpu;   // no room
    for (uint64_t p = first; p <= last; p++) {
        const uint32_t w = n->uniform_page[p % UNIFORM_PAGES].written;
        if (w && n->submission + 1 - w <= WRITTEN_FOR) return b->gpu;
    }
    const void *from = nvn2_cpu(&n->mem, b->addr, bytes);
    uint64_t copy;
    void *to = from ? nvn2_table(n, bytes, 256, &copy) : NULL;
    if (!to) return b->gpu;
    memcpy(to, from, bytes), n->st.uniform_copies++, n->st.uniform_bytes += bytes;
    for (uint64_t p = first; p <= last; p++) n->uniform_page[p % UNIFORM_PAGES].copied = n->frame_begun;
    if (n->uniform_frame != n->frame_begun) n->uniform_frame = n->frame_begun, n->uniform_lives = 0;
    if (n->uniform[at].frame != n->frame_begun) {                        // else its place is on the list, unless a write ended it
        if (n->uniform_lives == UNIFORM_COPIES) return b->gpu;
        n->uniform_live[n->uniform_lives++] = (uint16_t)at;
    }
    n->uniform[at].addr = b->addr, n->uniform[at].bytes = bytes, n->uniform[at].frame = n->frame_begun, n->uniform[at].gpu = copy;
    return copy;
}
// Addresses and handles that a shader takes from a uniform buffer are read here, while the submission is recorded. Some games put
// them there with UPDATE_UB before every draw, always at one address: storage has the new ones only after the GPU ran.
void nvn2_updated(PdirectNvn2 *n, uint64_t guest, uint64_t size, const void *data) {
    n->update[n->updates % UPDATES].lo = guest, n->update[n->updates % UPDATES].hi = guest + size, n->update[n->updates % UPDATES].data = data, n->updates++;
    for (int st = 0; st < STAGES; st++)
        for (int i = 0; i < UNIFORMS; i++)
            if (n->s->ubo[st][i].addr < guest + size && guest < n->s->ubo[st][i].addr + n->s->ubo[st][i].size) n->ubo_moved[st] |= 1u << i;
}
void nvn2_read_uniform(PdirectNvn2 *n, const Buffer *b, uint32_t offset, void *to, uint32_t size) {
    const uint64_t at = b->addr + offset;
    memset(to, 0, size);
    if (!b->addr || nvn2_extent(b) < (uint64_t)offset + size) return;
    const uint64_t bytes = nvn2_extent(b), gpu = nvn2_uniforms(n, b, bytes < 1u << 20 ? (uint32_t)bytes : 0, 32768);
    if (gpu != b->gpu && bytes >= (uint64_t)offset + size) memcpy(to, n->d->frame_tables.cpu + (gpu - n->d->frame_tables.gpu) + offset, size);
    else nvn2_copy_out(&n->mem, at, to, size);
    for (uint32_t k = n->updates > UPDATES ? n->updates - UPDATES : 0; k < n->updates; k++) {   // the newest last
        const uint64_t lo = n->update[k % UPDATES].lo, hi = n->update[k % UPDATES].hi, from = lo > at ? lo : at, end = hi < at + size ? hi : at + size;
        if (from < end) memcpy((uint8_t *)to + (from - at), n->update[k % UPDATES].data + (from - lo), end - from);
    }
}

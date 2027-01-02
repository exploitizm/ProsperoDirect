// Address ranges in the PRT aperture, where pages of 64 KiB can be missing: a read of a missing page gives 0, a write is lost.
//
// A page shows memory the caller has from pdirect_mem_alloc, and several pages may show the same memory. Removing one waits for
// its fence. A page that is still waiting can come back with the same memory at no cost; other memory has to wait.
//
// The GPU keeps what it learned about a page, missing or not, until it is told to forget: neither mapping nor unmapping does that
// (docs/hardware-findings.md, PRT). So a batch of binds ends with sparse_commit, and memory of removed pages is free only after that.
// The system can refuse either. Then the pages stay where they are, with their memory and addresses, until a later call succeeds.
#include "mem.h"

#include <stdio.h>

#include "va.h"

enum { MISSING, SHOWN, LEAVING, GONE, PAGES_PER_UNIT = MEM_UNIT / SPARSE_PAGE, NO_SLOT = 0x1fffffff };

typedef struct {
    uint32_t phys;                                   // in pages
    uint32_t block;                                  // of the memory, for mem_bound and mem_hold
    uint32_t fence;                                  // the newest it ever waited for, while `held`: coming back does not shorten that
    uint32_t state : 2, held : 1, slot : 29;         // slot: in leaving[], where a page is LEAVING and, once unmapped, GONE until the GPU forgot it
} Page;
typedef struct { uint32_t page, fence; } Leaving;
typedef struct { uint64_t va, size; uint32_t shown, leaving, fence; uint8_t used, dying; } Range;

struct Sparse {
    MemOps ops;
    Mem *mem;
    VaRange va;
    Page *pages;
    uint8_t *in_unit;                                // pages shown or leaving in each 2 MiB: such a unit costs page tables
    uint16_t *owner;                                 // range + 1 of each 2 MiB
    Range *ranges;
    Leaving *leaving;
    uint32_t max_ranges, max_leaving, leaving_count, oldest, dying, gone;
    uint32_t shown, units, peak_shown, peak_units;
    uint64_t map_calls, unmap_calls, returned, commits;
    int changed;                                     // since the GPU was last told to forget
};

static int reached(uint32_t completed, uint32_t fence) { return (int32_t)(completed - fence) >= 0; }
static size_t cut(size_t *at, size_t bytes) { size_t v = *at; *at += (bytes + 63) & ~(size_t)63; return v; }

static size_t place(const SparseConfig *c, size_t at[7]) {
    const size_t units = (size_t)(c->bytes / MEM_UNIT), pages = units * PAGES_PER_UNIT;
    size_t n = 0;
    at[0] = cut(&n, sizeof(Sparse)), at[1] = cut(&n, pages * sizeof(Page)), at[2] = cut(&n, units), at[3] = cut(&n, units * 2);
    at[4] = cut(&n, (c->max_ranges ? c->max_ranges : 1024) * sizeof(Range));
    at[5] = cut(&n, (c->max_retired ? c->max_retired : 65536) * sizeof(Leaving)), at[6] = cut(&n, (units + 63) / 64 * 8);
    return n;
}
size_t sparse_state_bytes(const SparseConfig *c) { size_t at[7]; return place(c, at); }

PdirectResult sparse_open(Sparse **out, void *state, size_t bytes, const SparseConfig *c, const MemOps *ops, Mem *mem) {
    size_t at[7];
    if (!c->bytes || c->bytes % MEM_UNIT || c->base % MEM_UNIT || c->bytes > 128ull << 30 || c->max_ranges > 65534 || bytes < place(c, at) || !ops->sparse_map || !ops->sparse_unmap || !ops->gpu_forget)
        return PDIRECT_ERR_ARGUMENT;
    uint8_t *p = state;
    memset(p, 0, place(c, at));
    Sparse *m = (void *)p;
    m->ops = *ops, m->mem = mem;
    m->pages = (void *)(p + at[1]), m->in_unit = p + at[2], m->owner = (void *)(p + at[3]), m->ranges = (void *)(p + at[4]), m->leaving = (void *)(p + at[5]);
    m->va = (VaRange){.base = c->base, .units = (uint32_t)(c->bytes / MEM_UNIT), .bits = (void *)(p + at[6])};
    m->max_ranges = c->max_ranges ? c->max_ranges : 1024, m->max_leaving = c->max_retired ? c->max_retired : 65536;
    *out = m;
    return PDIRECT_OK;
}

static uint32_t page_of(const Sparse *m, uint64_t va) { return (uint32_t)((va - m->va.base) / SPARSE_PAGE); }
static uint64_t va_of(const Sparse *m, uint32_t page) { return m->va.base + (uint64_t)page * SPARSE_PAGE; }
static Range *range_at(const Sparse *m, uint64_t va) {
    if (va < m->va.base || va - m->va.base >= (uint64_t)m->va.units * MEM_UNIT) return NULL;
    const uint16_t o = m->owner[(va - m->va.base) / MEM_UNIT];
    return o ? &m->ranges[o - 1] : NULL;
}
static Range *check(const Sparse *m, uint64_t va, uint64_t size) {   // whole pages of one living range
    Range *r = range_at(m, va);
    return r && !r->dying && size && !(va % SPARSE_PAGE) && !(size % SPARSE_PAGE) && va - r->va < r->size && size <= r->size - (va - r->va) ? r : NULL;
}
int sparse_inside(const Sparse *m, uint64_t gpu, uint64_t size) {
    const Range *r = range_at(m, gpu);
    return r && size <= r->size - (gpu - r->va);
}

PdirectResult sparse_create(Sparse *m, uint64_t size, uint64_t *va) {
    uint32_t i = 0;
    while (i < m->max_ranges && m->ranges[i].used) i++;
    if (!size) return PDIRECT_ERR_ARGUMENT;
    if (i == m->max_ranges || size > (uint64_t)m->va.units * MEM_UNIT || !(*va = va_take(&m->va, size))) return PDIRECT_ERR_MEMORY;
    size = (size + MEM_UNIT - 1) / MEM_UNIT * MEM_UNIT;
    m->ranges[i] = (Range){.va = *va, .size = size, .used = 1};
    for (uint64_t k = 0; k < size / MEM_UNIT; k++) m->owner[(*va - m->va.base) / MEM_UNIT + k] = (uint16_t)(i + 1);
    return PDIRECT_OK;
}

static void drop_slot(Sparse *m, uint32_t slot) {
    m->leaving[slot] = m->leaving[--m->leaving_count];
    if (slot < m->leaving_count) m->pages[m->leaving[slot].page].slot = slot & NO_SLOT;
}

PdirectResult sparse_bind(Sparse *m, uint64_t va, uint64_t size, const PdirectMem *from, uint64_t at) {
    Range *r = check(m, va, size);
    uint32_t block;
    uint64_t phys;
    if (!r || !mem_source(m->mem, from, at, size, &block, &phys) || phys % SPARSE_PAGE) return PDIRECT_ERR_ARGUMENT;
    Page *p = &m->pages[page_of(m, va)];
    const uint32_t n = (uint32_t)(size / SPARSE_PAGE), first = (uint32_t)(phys / SPARSE_PAGE);
    for (uint32_t i = 0; i < n; i++)
        if (p[i].state == GONE || (p[i].state != MISSING && p[i].phys != first + i)) return PDIRECT_ERR_BUSY;
    for (uint32_t i = 0, run; i < n; i += run) {
        run = 1;
        if (p[i].state == SHOWN) continue;
        if (p[i].state == LEAVING) {
            drop_slot(m, p[i].slot), mem_leaving(m->mem, block, -1);
            r->leaving--, m->returned++;
        } else {
            while (i + run < n && p[i + run].state == MISSING) run++;
            m->map_calls++, m->changed = 1;
            if (!m->ops.sparse_map(m->ops.user, va + (uint64_t)i * SPARSE_PAGE, (uint64_t)run * SPARSE_PAGE, phys + (uint64_t)i * SPARSE_PAGE)) return PDIRECT_ERR_PLATFORM;
            for (uint32_t k = i; k < i + run; k++) {
                p[k].held = 0;
                if (!m->in_unit[(page_of(m, va) + k) / PAGES_PER_UNIT]++) m->units++;
            }
        }
        for (uint32_t k = i; k < i + run; k++) p[k].phys = first + k, p[k].block = block, p[k].state = SHOWN, p[k].slot = NO_SLOT;
        mem_bound(m->mem, block, (int)run);
        m->shown += run, r->shown += run;
    }
    if (m->shown > m->peak_shown) m->peak_shown = m->shown;
    if (m->units > m->peak_units) m->peak_units = m->units;
    return PDIRECT_OK;
}

static void missing(Sparse *m, uint32_t i) {
    mem_leaving(m->mem, m->pages[i].block, -1);
    m->pages[i] = (Page){.slot = NO_SLOT};
    if (!--m->in_unit[i / PAGES_PER_UNIT]) m->units--;
}
static uint32_t settle(Sparse *m) {                  // the GPU forgot the pages that are GONE: how many
    uint32_t total = 0, oldest = 0;
    int any = 0;
    for (uint32_t i = 0; i < m->leaving_count;) {
        const Leaving l = m->leaving[i];
        if (m->pages[l.page].state == GONE) {
            drop_slot(m, i), range_at(m, va_of(m, l.page))->leaving--, missing(m, l.page), total++;
            continue;
        }
        if (!any || !reached(l.fence, oldest)) oldest = l.fence, any = 1;
        i++;
    }
    m->oldest = oldest, m->gone = 0;
    return total;
}
static PdirectResult commit(Sparse *m, uint32_t *settled) {
    if (!m->changed) return PDIRECT_OK;
    if (!m->ops.gpu_forget(m->ops.user)) return PDIRECT_ERR_PLATFORM;
    m->changed = 0, m->commits++;
    if (m->gone) *settled = settle(m);
    return PDIRECT_OK;
}
PdirectResult sparse_commit(Sparse *m) { uint32_t unused; return commit(m, &unused); }

static PdirectResult unbind(Sparse *m, Range *r, uint64_t va, uint64_t size, uint32_t after) {
    const uint32_t first = page_of(m, va), n = (uint32_t)(size / SPARSE_PAGE);
    uint32_t more = 0;
    for (uint32_t i = first; i < first + n; i++) more += m->pages[i].state == SHOWN;
    if (more > m->max_leaving - m->leaving_count) return PDIRECT_ERR_MEMORY;
    for (uint32_t i = first; i < first + n; i++) {
        Page *p = &m->pages[i];
        if (p->state == MISSING || p->state == GONE) continue;
        if (!p->held || !reached(p->fence, after)) p->fence = after, p->held = 1;
        mem_hold(m->mem, p->block, p->fence);
        if (p->state == LEAVING) {
            m->leaving[p->slot].fence = p->fence;
            continue;
        }
        if (!m->leaving_count || !reached(p->fence, m->oldest)) m->oldest = p->fence;
        p->state = LEAVING, p->slot = m->leaving_count & NO_SLOT;
        m->leaving[m->leaving_count++] = (Leaving){i, p->fence};
        mem_bound(m->mem, p->block, -1), mem_leaving(m->mem, p->block, 1);
        m->shown--, r->shown--, r->leaving++;
    }
    return PDIRECT_OK;
}
PdirectResult sparse_unbind(Sparse *m, uint64_t va, uint64_t size, PdirectFence after) {
    Range *r = check(m, va, size);
    return r ? unbind(m, r, va, size, after.value) : PDIRECT_ERR_ARGUMENT;
}

PdirectResult sparse_destroy(Sparse *m, uint64_t va, PdirectFence after) {
    Range *r = range_at(m, va);
    if (!r || r->va != va || r->dying) return PDIRECT_ERR_ARGUMENT;
    const PdirectResult e = unbind(m, r, va, r->size, after.value);
    if (e) return e;
    r->dying = 1, r->fence = after.value, m->dying++;
    return PDIRECT_OK;
}

static void sort(uint32_t *v, uint32_t n) {          // Shell's; mostly sorted already, one way or the other
    static const uint32_t GAPS[] = {301, 132, 57, 23, 10, 4, 1};
    for (size_t g = 0; g < sizeof GAPS / sizeof *GAPS; g++)
        for (uint32_t i = GAPS[g]; i < n; i++) {
            const uint32_t x = v[i];
            uint32_t k = i;
            for (; k >= GAPS[g] && v[k - GAPS[g]] > x; k -= GAPS[g]) v[k] = v[k - GAPS[g]];
            v[k] = x;
        }
}

static int unmap(Sparse *m, uint32_t first, uint32_t n) {
    m->unmap_calls++, m->changed = 1;                // also when it fails: it may have been done in part
    return m->ops.sparse_unmap(m->ops.user, va_of(m, first), (uint64_t)n * SPARSE_PAGE);
}

uint32_t sparse_reclaim(Sparse *m, uint32_t completed) {
    uint32_t total = 0;
    for (uint32_t at = 0; m->leaving_count && reached(completed, m->oldest) && at < m->leaving_count;) {
        uint32_t ready[1024], n = 0;
        for (; at < m->leaving_count && n < 1024; at++) {
            const Leaving l = m->leaving[at];
            if (reached(completed, l.fence) && m->pages[l.page].state == LEAVING) ready[n++] = l.page;
        }
        sort(ready, n);
        for (uint32_t i = 0, run; i < n; i += run) { // neighbours of one range in one call
            const Range *r = range_at(m, va_of(m, ready[i]));
            for (run = 1; i + run < n && ready[i + run] == ready[i] + run && range_at(m, va_of(m, ready[i + run])) == r;) run++;
            if (!unmap(m, ready[i], run)) continue;  // it stays, and the next call tries again
            for (uint32_t k = ready[i]; k < ready[i] + run; k++) m->pages[k].state = GONE;
            m->gone += run;
        }
    }
    if (m->gone) commit(m, &total);                  // now: the caller lets others have that memory
    for (uint32_t i = 0; m->dying && i < m->max_ranges; i++) {
        Range *r = &m->ranges[i];
        if (!r->used || !r->dying || r->leaving || !reached(completed, r->fence)) continue;
        for (uint64_t k = 0; k < r->size / MEM_UNIT; k++) m->owner[(r->va - m->va.base) / MEM_UNIT + k] = 0;
        va_give(&m->va, r->va, r->size);
        *r = (Range){0};
        m->dying--;
    }
    return total;
}

void sparse_close(Sparse *m) {
    const uint32_t pages = m->va.units * PAGES_PER_UNIT;
    for (uint32_t i = 0, run; i < pages; i += run) {
        if (!m->in_unit[i / PAGES_PER_UNIT]) { run = PAGES_PER_UNIT - i % PAGES_PER_UNIT; continue; }
        for (run = 1; m->pages[i].state != MISSING && i + run < pages && m->pages[i + run].state != MISSING;) run++;
        if (m->pages[i].state == MISSING) continue;
        unmap(m, i, run);
        for (uint32_t k = i; k < i + run; k++) {
            if (m->pages[k].state == SHOWN) mem_bound(m->mem, m->pages[k].block, -1), mem_leaving(m->mem, m->pages[k].block, 1);
            missing(m, k);
        }
    }
    if (m->changed) m->ops.gpu_forget(m->ops.user);
}

void sparse_stats(const Sparse *m, PdirectSparseStats *out) {
    *out = (PdirectSparseStats){.pages = m->shown, .leaving_pages = m->leaving_count, .peak_pages = m->peak_shown, .pt_units = m->units, .peak_pt_units = m->peak_units,
                                .map_calls = m->map_calls, .unmap_calls = m->unmap_calls, .returned_pages = m->returned, .commits = m->commits};
    for (uint32_t i = 0; i < m->max_ranges; i++) out->ranges += m->ranges[i].used;
}

int sparse_validate(const Sparse *m, char *why, size_t cap) {
    uint32_t shown = 0, leaving = 0, units = 0, gone = 0;
    for (uint32_t u = 0; u < m->va.units; u++) {
        uint32_t in = 0;
        for (uint32_t i = u * PAGES_PER_UNIT; i < (u + 1) * PAGES_PER_UNIT; i++) {
            const Page *p = &m->pages[i];
            const int waits = p->state == LEAVING || p->state == GONE;
            shown += p->state == SHOWN, leaving += waits, gone += p->state == GONE, in += p->state != MISSING;
            if (waits && (p->slot >= m->leaving_count || m->leaving[p->slot].page != i)) return snprintf(why, cap, "page %u: slot %u", i, p->slot), 0;
            if (p->state == LEAVING && !reached(m->leaving[p->slot].fence, m->oldest)) return snprintf(why, cap, "page %u leaves before the oldest", i), 0;
        }
        if (in != m->in_unit[u] || (in && !m->owner[u]) || (m->owner[u] != 0) != va_taken(&m->va, u)) return snprintf(why, cap, "unit %u: %u pages, not %u", u, in, m->in_unit[u]), 0;
        units += in != 0;
    }
    uint32_t in_ranges = 0;
    for (uint32_t i = 0; i < m->max_ranges; i++) in_ranges += m->ranges[i].shown + m->ranges[i].leaving;
    if (gone != m->gone) return snprintf(why, cap, "%u gone, not %u", gone, m->gone), 0;
    if (shown != m->shown || leaving != m->leaving_count || units != m->units || in_ranges != shown + leaving)
        return snprintf(why, cap, "%u shown (%u), %u leaving (%u), %u units (%u), %u in ranges", shown, m->shown, leaving, m->leaving_count, units, m->units, in_ranges), 0;
    return 1;
}

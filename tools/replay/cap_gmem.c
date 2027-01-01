#define _GNU_SOURCE
#include <sys/mman.h>
#include "cap_gmem.h"

#include <stdlib.h>
#include <string.h>

#define GMEM_PAGE_SHIFT 12u
#define GMEM_PAGE_SIZE  (1ULL << GMEM_PAGE_SHIFT)
#define GMEM_PAGE_MASK  (GMEM_PAGE_SIZE - 1ULL)
#define GMEM_SLAB_PAGES 1024u /* 4 MiB per slab */

#define GMEM_TOMB ((uint8_t *)(uintptr_t)1)

typedef struct {
    uint64_t page_key;
    uint8_t *page; // NULL = empty, GMEM_TOMB = deleted, else 4 KiB page
} GmemSlot;

typedef struct GmemSlab {
    struct GmemSlab *next;
    uint32_t used;
    uint8_t *base;
} GmemSlab;

struct CapGmem {
    GmemSlot *slots;
    size_t    cap;       // power of two
    size_t    live;
    size_t    tombstones;
    GmemSlab *slabs;
    void     *free_list; // singly-linked recycled 4 KiB pages
    CapGmemStats stats;
};

static inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static int buf_is_zero(const uint8_t *p, size_t n) {
    size_t i = 0;
    uint64_t acc = 0;
    while (i + 8 <= n) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        acc |= w;
        if (acc) return 0;
        i += 8;
    }
    while (i < n) {
        if (p[i]) return 0;
        i++;
    }
    return 1;
}

static uint8_t *alloc_page(CapGmem *g) {
    if (g->free_list) {
        uint8_t *p = (uint8_t *)g->free_list;
        void *next = NULL;
        memcpy(&next, p, sizeof next);
        g->free_list = next;
        memset(p, 0, GMEM_PAGE_SIZE);
        return p;
    }
    if (!g->slabs || g->slabs->used >= GMEM_SLAB_PAGES) {
        GmemSlab *s = (GmemSlab *)calloc(1, sizeof *s);
        if (!s) return NULL;
        size_t bytes = (size_t)GMEM_SLAB_PAGES * (size_t)GMEM_PAGE_SIZE;
        void *mb = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        s->base = (mb == MAP_FAILED) ? NULL : (uint8_t *)mb;
        if (!s->base) {
            free(s);
            return NULL;
        }
        s->next = g->slabs;
        g->slabs = s;
        g->stats.slab_bytes += (uint64_t)bytes;
    }
    uint8_t *p = g->slabs->base + (size_t)g->slabs->used * (size_t)GMEM_PAGE_SIZE;
    g->slabs->used++;
    return p;
}

static void recycle_page(CapGmem *g, uint8_t *p) {
    void *next = g->free_list;
    memcpy(p, &next, sizeof next);
    g->free_list = p;
}

static int rehash(CapGmem *g, size_t new_cap) {
    GmemSlot *ns = (GmemSlot *)calloc(new_cap, sizeof *ns);
    if (!ns) return -1;
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < g->cap; i++) {
        uint8_t *p = g->slots[i].page;
        if (!p || p == GMEM_TOMB) continue;
        size_t idx = (size_t)hash_u64(g->slots[i].page_key) & mask;
        while (ns[idx].page) idx = (idx + 1) & mask;
        ns[idx] = g->slots[i];
    }
    free(g->slots);
    g->slots = ns;
    g->cap = new_cap;
    g->tombstones = 0;
    return 0;
}

static int ensure_load(CapGmem *g) {
    if (g->cap == 0) return rehash(g, 16384);
    if ((g->live + g->tombstones + 1) * 10 >= g->cap * 7) {
        size_t next_cap = g->live * 4 >= g->cap ? g->cap * 2 : g->cap;
        return rehash(g, next_cap);
    }
    return 0;
}

static GmemSlot *find_slot(const CapGmem *g, uint64_t page_key) {
    if (!g->cap) return NULL;
    size_t mask = g->cap - 1;
    size_t idx = (size_t)hash_u64(page_key) & mask;
    for (;;) {
        uint8_t *p = g->slots[idx].page;
        if (!p) return NULL;
        if (p != GMEM_TOMB && g->slots[idx].page_key == page_key) return &g->slots[idx];
        idx = (idx + 1) & mask;
    }
}

static int insert_page(CapGmem *g, uint64_t page_key, uint8_t *page) {
    if (ensure_load(g) != 0) return -1;
    size_t mask = g->cap - 1;
    size_t idx = (size_t)hash_u64(page_key) & mask;
    size_t first_tomb = SIZE_MAX;
    for (;;) {
        uint8_t *p = g->slots[idx].page;
        if (!p) {
            size_t dst = first_tomb != SIZE_MAX ? first_tomb : idx;
            if (first_tomb != SIZE_MAX) g->tombstones--;
            g->slots[dst].page_key = page_key;
            g->slots[dst].page = page;
            g->live++;
            g->stats.live_pages = g->live;
            return 0;
        }
        if (p == GMEM_TOMB) {
            if (first_tomb == SIZE_MAX) first_tomb = idx;
        } else if (g->slots[idx].page_key == page_key) {
            g->slots[idx].page = page;
            return 0;
        }
        idx = (idx + 1) & mask;
    }
}

static void remove_slot(CapGmem *g, GmemSlot *slot) {
    recycle_page(g, slot->page);
    slot->page = GMEM_TOMB;
    g->live--;
    g->tombstones++;
    g->stats.live_pages = g->live;
}

CapGmem *cap_gmem_create(void) {
    return (CapGmem *)calloc(1, sizeof(CapGmem));
}

void cap_gmem_destroy(CapGmem *g) {
    if (!g) return;
    GmemSlab *s = g->slabs;
    while (s) {
        GmemSlab *next = s->next;
        munmap(s->base, (size_t)GMEM_SLAB_PAGES * (size_t)GMEM_PAGE_SIZE);
        free(s);
        s = next;
    }
    free(g->slots);
    free(g);
}

int cap_gmem_write(CapGmem *g, uint64_t addr, const void *data, uint64_t len) {
    if (!g) return -1;
    if (len == 0) return 0;
    if (!data || len > UINT64_MAX - addr) return -1;

    g->stats.write_bytes += len;
    const uint8_t *src = (const uint8_t *)data;
    uint64_t cur = addr;
    uint64_t rem = len;

    while (rem > 0) {
        uint64_t page_key = cur >> GMEM_PAGE_SHIFT;
        uint64_t off = cur & GMEM_PAGE_MASK;
        uint64_t chunk = GMEM_PAGE_SIZE - off;
        if (chunk > rem) chunk = rem;

        GmemSlot *slot = find_slot(g, page_key);
        if (off == 0 && chunk == GMEM_PAGE_SIZE) {
            if (buf_is_zero(src, GMEM_PAGE_SIZE)) {
                g->stats.zero_pages_elided++;
                if (slot) remove_slot(g, slot);
            } else if (slot) {
                memcpy(slot->page, src, GMEM_PAGE_SIZE);
            } else {
                uint8_t *p = alloc_page(g);
                if (!p) return -1;
                memcpy(p, src, GMEM_PAGE_SIZE);
                if (insert_page(g, page_key, p) != 0) {
                    recycle_page(g, p);
                    return -1;
                }
            }
        } else {
            if (slot) {
                memcpy(slot->page + off, src, (size_t)chunk);
                if (buf_is_zero(slot->page, GMEM_PAGE_SIZE)) {
                    g->stats.zero_pages_elided++;
                    remove_slot(g, slot);
                }
            } else if (!buf_is_zero(src, (size_t)chunk)) {
                uint8_t *p = alloc_page(g);
                if (!p) return -1;
                memcpy(p + off, src, (size_t)chunk);
                if (insert_page(g, page_key, p) != 0) {
                    recycle_page(g, p);
                    return -1;
                }
            } else {
                g->stats.zero_pages_elided++;
            }
        }

        cur += chunk;
        src += chunk;
        rem -= chunk;
    }
    return 0;
}

int cap_gmem_zero(CapGmem *g, uint64_t addr, uint64_t len) {
    if (!g) return -1;
    if (len == 0) return 0;
    if (len > UINT64_MAX - addr) return -1;

    g->stats.zero_bytes += len;
    uint64_t cur = addr;
    uint64_t rem = len;

    while (rem > 0) {
        uint64_t page_key = cur >> GMEM_PAGE_SHIFT;
        uint64_t off = cur & GMEM_PAGE_MASK;
        uint64_t chunk = GMEM_PAGE_SIZE - off;
        if (chunk > rem) chunk = rem;

        GmemSlot *slot = find_slot(g, page_key);
        if (slot) {
            if (off == 0 && chunk == GMEM_PAGE_SIZE) {
                remove_slot(g, slot);
            } else {
                memset(slot->page + off, 0, (size_t)chunk);
                if (buf_is_zero(slot->page, GMEM_PAGE_SIZE)) {
                    remove_slot(g, slot);
                }
            }
        }
        cur += chunk;
        rem -= chunk;
    }
    return 0;
}

uint64_t cap_gmem_read(const CapGmem *g, uint64_t addr, void *out, uint64_t len) {
    if (!out || len == 0) return 0;
    if (!g || len > UINT64_MAX - addr) {
        memset(out, 0, (size_t)len);
        return 0;
    }
    uint8_t *dst = (uint8_t *)out;
    uint64_t cur = addr;
    uint64_t rem = len;
    uint64_t populated = 0;

    while (rem > 0) {
        uint64_t page_key = cur >> GMEM_PAGE_SHIFT;
        uint64_t off = cur & GMEM_PAGE_MASK;
        uint64_t chunk = GMEM_PAGE_SIZE - off;
        if (chunk > rem) chunk = rem;

        GmemSlot *slot = find_slot(g, page_key);
        if (slot) {
            memcpy(dst, slot->page + off, (size_t)chunk);
            populated += chunk;
        } else {
            memset(dst, 0, (size_t)chunk);
        }
        cur += chunk;
        dst += chunk;
        rem -= chunk;
    }
    return populated;
}

int cap_gmem_has_any(const CapGmem *g, uint64_t addr, uint64_t len) {
    if (!g || len == 0 || len > UINT64_MAX - addr) return 0;
    uint64_t cur = addr;
    uint64_t rem = len;
    while (rem > 0) {
        uint64_t page_key = cur >> GMEM_PAGE_SHIFT;
        uint64_t off = cur & GMEM_PAGE_MASK;
        uint64_t chunk = GMEM_PAGE_SIZE - off;
        if (chunk > rem) chunk = rem;
        if (find_slot(g, page_key)) return 1;
        cur += chunk;
        rem -= chunk;
    }
    return 0;
}

void cap_gmem_stats(const CapGmem *g, CapGmemStats *out) {
    if (!out) return;
    if (!g) {
        memset(out, 0, sizeof *out);
        return;
    }
    *out = g->stats;
}

CapGmem *cap_gmem_compact(CapGmem *g) {
    if (!g) return NULL;
    CapGmem *ng = cap_gmem_create();
    if (!ng) return g;
    for (size_t i = 0; i < g->cap; i++) {
        uint8_t *p = g->slots[i].page;
        if (!p || p == GMEM_TOMB) continue;
        if (cap_gmem_write(ng, g->slots[i].page_key << GMEM_PAGE_SHIFT, p, GMEM_PAGE_SIZE) != 0) {
            cap_gmem_destroy(ng);
            return g;
        }
    }
    cap_gmem_destroy(g);
    return ng;
}

uint64_t cap_gmem_take(CapGmem *g, uint64_t addr, void *out, uint64_t len) {
    if (!g || !out || !len || len > UINT64_MAX - addr) return 0;
    uint8_t *dst = (uint8_t *)out;
    uint64_t cur = addr, rem = len, copied = 0;
    while (rem > 0) {
        uint64_t page_key = cur >> GMEM_PAGE_SHIFT;
        uint64_t off = cur & GMEM_PAGE_MASK;
        uint64_t chunk = GMEM_PAGE_SIZE - off;
        if (chunk > rem) chunk = rem;
        GmemSlot *slot = find_slot(g, page_key);
        if (slot) {
            memcpy(dst, slot->page + off, (size_t)chunk);
            copied += chunk;
            if (off == 0 && chunk == GMEM_PAGE_SIZE) {
                uint8_t *pg = slot->page;
                madvise(pg, GMEM_PAGE_SIZE, MADV_DONTNEED);
                remove_slot(g, slot);
            }
        }
        cur += chunk;
        dst += chunk;
        rem -= chunk;
    }
    return copied;
}

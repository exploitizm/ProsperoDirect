// Slabs of direct memory, cut by a two-level segregated fit (TLSF): both allocating and freeing take constant time.
//
// - 256 bytes at least, 32 bins for each power of two, neighbours merged at once, what alignment skips goes back.
// - Allocations of a slab's size or more, and near multiples of 2 MiB, get a mapping of their own.
// - Main memory up to 64 KiB has slabs of its own, 2 MiB each, so that small buffers do not pin large slabs.
// - A hash table finds a block by its GPU address. All tables lie in one piece of memory the caller gives.
#include "mem.h"

#include <stdio.h>
#include <string.h>

enum {
    FL_COUNT         = 22u,             // fl=0: [256, 8192) linear; fl=1..21: [8 KiB .. 16 GiB)
    SL_BITS          = 5u,
    SL_COUNT         = 1u << SL_BITS,   // 32 sub-bins per first-level class
    FL_LINEAR_MAX    = 8192u,           // 32 * 256 B
    SMALL_CUTOFF     = 64u << 10,       // MAIN <= 64 KiB goes to 2 MiB small slabs so tiny buffers never pin 8 MiB texture slabs
    BLK_NONE         = 0xffffffffu,
    SLAB_NONE        = 0xffffu,
    DOM_LOW          = 0u,
    DOM_MAIN_SMALL   = 1u,
    DOM_MAIN_MED     = 2u,
    DOM_COUNT        = 3u,
};

typedef enum {
    BLK_UNUSED   = 0,
    BLK_FREE     = 1,
    BLK_LIVE     = 2,
    BLK_RETIRING = 3,
    BLK_KEPT     = 4,                   // all of a dedicated slab that waits for the next allocation of its size
} BlockState;

typedef struct {
    uint64_t offset;                    // byte offset inside slab
    uint64_t size;                      // allocated/free span in bytes (multiple of 256 for sub-allocs)
    uint64_t req_size;                  // caller's requested size (for exact match on retire & live_bytes accounting)
    uint32_t bound, floor;              // sparse pages that show this block, and the newest fence one of them waited for
    uint32_t leaving;                   // sparse pages that do not show it any more, but the GPU may still know them
    uint32_t phys_prev, phys_next;      // physical neighbors in the same slab (for O(1) coalescing)
    uint32_t free_prev, free_next;      // intrusive TLSF free-list links (or unused-node free list via free_next)
    uint16_t slab;                      // index into a->slabs[]
    uint8_t  state;                     // BlockState
    uint8_t  fl;                        // cached TLSF bin (valid when BLK_FREE)
    uint8_t  sl;
    uint8_t  has_floor;
    uint8_t  pad[2];
} MemBlock;

typedef struct {
    PdirectMem  mem;                    // L0 mapping (cpu, gpu, size; size is a 2 MiB multiple)
    uint64_t phys;                 // L0 opaque physical handle
    uint32_t first_block;               // physically first block in slab
    uint32_t live_blocks;               // count of BLK_LIVE + BLK_RETIRING blocks in slab
    uint64_t free_bytes;                // in its free blocks
    uint8_t  active;
    uint8_t  heap;                      // PdirectHeapId (LOW or MAIN)
    uint8_t  dom;                       // internal TLSF domain (DOM_LOW, DOM_MAIN_SMALL, DOM_MAIN_MED)
    uint8_t  dedicated;                 // 1: dedicated mapping for a single large allocation
    uint8_t  cached_empty;              // 1: empty standard slab kept in reserve
} MemSlab;

typedef struct {
    uint32_t block_idx;
    uint32_t fence;
} RetiredEntry;

typedef struct {
    uint64_t gpu;                       // 0 = empty slot
    uint32_t block_idx;
    uint32_t pad;
} LiveSlot;

typedef struct {
    uint32_t fl_bitmap;
    uint32_t sl_bitmap[FL_COUNT];
    uint32_t heads[FL_COUNT][SL_COUNT];
    uint64_t mapped_bytes;
    uint64_t live_bytes;
    uint64_t retired_bytes;
    uint64_t free_bytes;
    uint64_t peak_mapped_bytes;
    uint64_t peak_live_bytes;
    uint32_t slab_count;
    uint32_t empty_slab_count;
    uint32_t dedicated_count;
    uint32_t live_allocs;
    uint32_t retired_count;
    uint32_t cpu_pt_units;
    uint32_t peak_cpu_pt_units;
    uint64_t kernel_map_calls;
    uint64_t kernel_unmap_calls;
    uint64_t alloc_count;
    uint64_t retire_count;
    uint64_t reclaim_count;
} HeapState;

enum { KEPT_MOST = 64, KEPT_FROM = 1 << 20, KEPT_FOR = 256 };          // slabs; bytes, below which a mapping costs next to nothing; reclaims
typedef struct { uint16_t slab; uint32_t since; } Kept;

struct Mem {
    MemConfig cfg;
    MemOps    ops;
    int           submitting;
    uint64_t      submit_kernel_calls;

    HeapState     doms[DOM_COUNT];
    MemSlab      *slabs;
    uint32_t      slabs_used;           // no slab at or after this index was ever used
    uint32_t      free_slab_hint;       // no free one before it

    // Metadata pools carved out of the single backing buffer.
    MemBlock     *blocks;
    uint32_t      max_blocks;
    uint32_t      free_block_head;      // O(1) pool of unused MemBlock indices
    uint32_t      blocks_used;

    LiveSlot     *live_map;             // open-addressed hash table (gpu -> block_idx), backward-shift delete
    uint32_t      live_mask;            // power-of-2 size - 1

    RetiredEntry *retired;
    uint32_t      max_retired;
    uint32_t      retired_count;
    uint32_t      retired_min_fence;    // minimum fence among retired[] (valid when retired_count > 0)

    Kept          kept[KEPT_MOST];      // the oldest first
    uint32_t      kept_count, reclaims;
    uint64_t      kept_bytes;
};

// ---- helpers ----

static inline uint64_t align_up_u64(uint64_t v, uint64_t a) { return (v + a - 1u) & ~(a - 1u); }

static inline uint32_t log2_floor_u64(uint64_t v) { return 63u - (uint32_t)__builtin_clzll(v); }

static inline int fence_reached(uint32_t completed, uint32_t target) {
    return (int32_t)(completed - target) >= 0;
}

static inline uint32_t pt_units_for(uint64_t bytes) {
    return (uint32_t)((bytes + MEM_UNIT - 1u) / MEM_UNIT);
}

static MemConfig normalize_cfg(const MemConfig *in) {
    MemConfig c;
    if (in) c = *in;
    else memset(&c, 0, sizeof c);

    if (!c.slab_bytes[PDIRECT_HEAP_LOW])  c.slab_bytes[PDIRECT_HEAP_LOW]  = 4ull << 20;
    if (!c.slab_bytes[PDIRECT_HEAP_MAIN]) c.slab_bytes[PDIRECT_HEAP_MAIN] = 8ull << 20;
    for (int i = 0; i < PDIRECT_HEAP_COUNT_; i++)
        c.slab_bytes[i] = align_up_u64(c.slab_bytes[i], MEM_UNIT);

    if (!c.pt_cpu_budget) c.pt_cpu_budget = 16384u;
    if (!c.max_blocks)    c.max_blocks    = 65536u;
    if (!c.max_retired)   c.max_retired   = c.max_blocks;
    if (!c.max_slabs || c.max_slabs > 65535u) c.max_slabs = 8192u;
    if (!in)              c.keep_empty_slabs = 1u;
    return c;
}

static uint32_t hash_table_size(uint32_t max_blocks) {
    uint64_t need = (uint64_t)max_blocks * 2u;
    uint32_t cap = 64u;
    while ((uint64_t)cap < need && cap < (1u << 26)) cap <<= 1;
    return cap;
}

// ---- TLSF mapping ----

static inline void tlsf_map_insert(uint64_t size, uint32_t *fl_out, uint32_t *sl_out) {
    if (size < FL_LINEAR_MAX) {
        *fl_out = 0u;
        *sl_out = (uint32_t)((size >> 8) - 1u);
        return;
    }
    uint32_t msb = log2_floor_u64(size);
    uint32_t fl  = msb - 12u;
    if (fl >= FL_COUNT) {
        *fl_out = FL_COUNT - 1u;
        *sl_out = SL_COUNT - 1u;
        return;
    }
    *fl_out = fl;
    *sl_out = (uint32_t)((size >> (msb - SL_BITS)) & (SL_COUNT - 1u));
}

static inline int tlsf_map_search(uint64_t size, uint32_t *fl_out, uint32_t *sl_out) {
    uint64_t s = align_up_u64(size, MEM_MIN_ALIGN);
    if (s < FL_LINEAR_MAX) {
        *fl_out = 0u;
        *sl_out = (uint32_t)((s >> 8) - 1u);
        return 1;
    }
    uint32_t msb = log2_floor_u64(s);
    uint64_t round = (1ull << (msb - SL_BITS)) - 1u;
    if (s > UINT64_MAX - round) return 0;
    s += round;
    msb = log2_floor_u64(s);
    uint32_t fl = msb - 12u;
    if (fl >= FL_COUNT) return 0;
    *fl_out = fl;
    *sl_out = (uint32_t)((s >> (msb - SL_BITS)) & (SL_COUNT - 1u));
    return 1;
}

static inline uint32_t tlsf_find_suitable(const HeapState *h, uint32_t fl, uint32_t sl) {
    uint32_t sl_map = h->sl_bitmap[fl] & (~0u << sl);
    if (!sl_map) {
        uint32_t fl_map = (fl + 1u < FL_COUNT) ? (h->fl_bitmap & (~0u << (fl + 1u))) : 0u;
        if (!fl_map) return BLK_NONE;
        fl = (uint32_t)__builtin_ctz(fl_map);
        sl_map = h->sl_bitmap[fl];
    }
    sl = (uint32_t)__builtin_ctz(sl_map);
    return h->heads[fl][sl];
}

static void tlsf_insert(Mem *a, uint8_t dom, uint32_t idx) {
    HeapState *h = &a->doms[dom];
    MemBlock *b = &a->blocks[idx];
    uint32_t fl = 0, sl = 0;
    tlsf_map_insert(b->size, &fl, &sl);
    uint32_t head = h->heads[fl][sl];
    b->state = BLK_FREE;
    b->fl = (uint8_t)fl;
    b->sl = (uint8_t)sl;
    b->free_prev = BLK_NONE;
    b->free_next = head;
    if (head != BLK_NONE) a->blocks[head].free_prev = idx;
    h->heads[fl][sl] = idx;
    h->fl_bitmap |= 1u << fl;
    h->sl_bitmap[fl] |= 1u << sl;
    h->free_bytes += b->size;
    a->slabs[b->slab].free_bytes += b->size;
}

static void tlsf_remove(Mem *a, uint8_t dom, uint32_t idx) {
    HeapState *h = &a->doms[dom];
    MemBlock *b = &a->blocks[idx];
    uint32_t fl = b->fl, sl = b->sl;
    uint32_t prev = b->free_prev, next = b->free_next;
    if (prev != BLK_NONE) a->blocks[prev].free_next = next;
    else h->heads[fl][sl] = next;
    if (next != BLK_NONE) a->blocks[next].free_prev = prev;
    if (h->heads[fl][sl] == BLK_NONE) {
        h->sl_bitmap[fl] &= ~(1u << sl);
        if (!h->sl_bitmap[fl]) h->fl_bitmap &= ~(1u << fl);
    }
    b->free_prev = b->free_next = BLK_NONE;
    h->free_bytes -= b->size;
    a->slabs[b->slab].free_bytes -= b->size;
}

// ---- internal block pool ----

static uint32_t blk_alloc_node(Mem *a) {
    uint32_t idx = a->free_block_head;
    if (idx == BLK_NONE) return BLK_NONE;
    a->free_block_head = a->blocks[idx].free_next;
    memset(&a->blocks[idx], 0, sizeof a->blocks[idx]);
    a->blocks[idx].phys_prev = a->blocks[idx].phys_next = BLK_NONE;
    a->blocks[idx].free_prev = a->blocks[idx].free_next = BLK_NONE;
    a->blocks[idx].slab = SLAB_NONE;
    a->blocks_used++;
    return idx;
}

static void blk_free_node(Mem *a, uint32_t idx) {
    a->blocks[idx].state = BLK_UNUSED;
    a->blocks[idx].slab = SLAB_NONE;
    a->blocks[idx].free_next = a->free_block_head;
    a->free_block_head = idx;
    a->blocks_used--;
}

// ---- live/retiring GPU VA hash table (backward-shift deletion, zero tombstones) ----

static inline uint32_t va_hash(uint64_t gpu, uint32_t mask) {
    return (uint32_t)(((gpu >> 8) * 11400714819323198485ull) >> 32) & mask;
}

static int live_map_insert(Mem *a, uint64_t gpu, uint32_t block_idx) {
    uint32_t mask = a->live_mask;
    uint32_t pos = va_hash(gpu, mask);
    for (uint32_t step = 0; step <= mask; step++) {
        LiveSlot *s = &a->live_map[pos];
        if (!s->gpu) {
            s->gpu = gpu;
            s->block_idx = block_idx;
            return 1;
        }
        if (s->gpu == gpu) return 0; // duplicate live address (should never happen)
        pos = (pos + 1u) & mask;
    }
    return 0;
}

static uint32_t live_map_find(const Mem *a, uint64_t gpu) {
    if (!gpu) return BLK_NONE;
    uint32_t mask = a->live_mask;
    uint32_t pos = va_hash(gpu, mask);
    for (uint32_t step = 0; step <= mask; step++) {
        const LiveSlot *s = &a->live_map[pos];
        if (!s->gpu) return BLK_NONE;
        if (s->gpu == gpu) return s->block_idx;
        pos = (pos + 1u) & mask;
    }
    return BLK_NONE;
}

static void live_map_remove(Mem *a, uint64_t gpu) {
    uint32_t mask = a->live_mask;
    uint32_t pos = va_hash(gpu, mask);
    for (uint32_t step = 0; step <= mask; step++) {
        if (!a->live_map[pos].gpu) return;
        if (a->live_map[pos].gpu == gpu) {
            // Backward-shift deletion preserves probe chains without tombstones.
            uint32_t hole = pos;
            uint32_t cur = (hole + 1u) & mask;
            while (a->live_map[cur].gpu) {
                uint32_t home = va_hash(a->live_map[cur].gpu, mask);
                uint32_t dist_cur  = (cur - home) & mask;
                uint32_t dist_hole = (hole - home) & mask;
                if (dist_hole < dist_cur) {
                    a->live_map[hole] = a->live_map[cur];
                    hole = cur;
                }
                cur = (cur + 1u) & mask;
            }
            a->live_map[hole].gpu = 0;
            a->live_map[hole].block_idx = BLK_NONE;
            return;
        }
        pos = (pos + 1u) & mask;
    }
}

// ---- slab lifecycle ----

static uint32_t total_cpu_pt_units(const Mem *a) {
    return a->doms[DOM_LOW].cpu_pt_units + a->doms[DOM_MAIN_SMALL].cpu_pt_units + a->doms[DOM_MAIN_MED].cpu_pt_units;
}

static uint64_t heap_mapped_bytes(const Mem *a, PdirectHeapId heap) {
    if (heap == PDIRECT_HEAP_LOW) return a->doms[DOM_LOW].mapped_bytes;
    return a->doms[DOM_MAIN_SMALL].mapped_bytes + a->doms[DOM_MAIN_MED].mapped_bytes;
}

static uint8_t pick_domain(PdirectHeapId heap, uint64_t need) {
    if (heap == PDIRECT_HEAP_LOW) return DOM_LOW;
    return need <= SMALL_CUTOFF ? DOM_MAIN_SMALL : DOM_MAIN_MED;
}

static uint64_t domain_slab_bytes(const Mem *a, uint8_t dom) {
    if (dom == DOM_LOW) return a->cfg.slab_bytes[PDIRECT_HEAP_LOW];
    if (dom == DOM_MAIN_SMALL) return MEM_UNIT; // 2 MiB small slabs = 1 exact PT unit
    return a->cfg.slab_bytes[PDIRECT_HEAP_MAIN];
}

static void count_call(Mem *a) { if (__atomic_load_n(&a->submitting, __ATOMIC_RELAXED)) a->submit_kernel_calls++; }

static uint16_t slab_create(Mem *a, PdirectHeapId heap, uint8_t dom, uint64_t bytes, int dedicated) {
    HeapState *h = &a->doms[dom];
    uint64_t map_bytes = align_up_u64(bytes, dedicated && a->cfg.own_bytes ? SPARSE_PAGE : MEM_UNIT);
    uint32_t pt_need = pt_units_for(map_bytes);

    if (a->cfg.max_bytes[heap] && heap_mapped_bytes(a, heap) + map_bytes > a->cfg.max_bytes[heap]) return SLAB_NONE;
    if (total_cpu_pt_units(a) + pt_need > a->cfg.pt_cpu_budget) return SLAB_NONE;

    uint16_t sid = SLAB_NONE;
    for (uint32_t i = a->free_slab_hint; i < a->cfg.max_slabs; i++) {
        if (!a->slabs[i].active) { sid = (uint16_t)i; break; }
    }
    if (sid == SLAB_NONE) return SLAB_NONE;
    a->free_slab_hint = sid;

    uint32_t bidx = blk_alloc_node(a);
    if (bidx == BLK_NONE) return SLAB_NONE;

    PdirectMem m = {0};
    uint64_t handle = 0;
    count_call(a);
    h->kernel_map_calls++;
    if (!a->ops.map(a->ops.user, map_bytes, heap == PDIRECT_HEAP_LOW, &m, &handle)) {
        blk_free_node(a, bidx);
        return SLAB_NONE;
    }
    // Enforce 32-bit window invariant on PDIRECT_HEAP_LOW and 2 MiB alignment on all slabs.
    if (!m.cpu || !m.gpu || m.size < map_bytes || (m.gpu & (MEM_UNIT - 1u)) ||
        (heap == PDIRECT_HEAP_LOW && (m.gpu >> 32) != ((m.gpu + m.size - 1u) >> 32))) {
        count_call(a);
        h->kernel_unmap_calls++;
        a->ops.unmap(a->ops.user, &m, handle);
        blk_free_node(a, bidx);
        return SLAB_NONE;
    }

    MemSlab *s = &a->slabs[sid];
    if (sid >= a->slabs_used) a->slabs_used = sid + 1u;
    memset(s, 0, sizeof *s);
    s->mem = m;
    s->phys = handle;
    s->first_block = bidx;
    s->live_blocks = 0;
    s->active = 1;
    s->heap = (uint8_t)heap;
    s->dom = dom;
    s->dedicated = (uint8_t)(dedicated != 0);
    s->cached_empty = 0;

    MemBlock *b = &a->blocks[bidx];
    b->offset = 0;
    b->size = m.size;
    b->slab = sid;
    b->phys_prev = BLK_NONE;
    b->phys_next = BLK_NONE;

    h->mapped_bytes += m.size;
    if (h->mapped_bytes > h->peak_mapped_bytes) h->peak_mapped_bytes = h->mapped_bytes;
    h->cpu_pt_units += pt_units_for(m.size);
    if (h->cpu_pt_units > h->peak_cpu_pt_units) h->peak_cpu_pt_units = h->cpu_pt_units;
    if (dedicated) {
        h->dedicated_count++;
    } else {
        h->slab_count++;
        tlsf_insert(a, dom, bidx);
    }
    return sid;
}

static void slab_destroy(Mem *a, uint16_t sid) {
    MemSlab *s = &a->slabs[sid];
    if (!s->active) return;
    HeapState *h = &a->doms[s->dom];

    if (s->cached_empty) {
        s->cached_empty = 0;
        h->empty_slab_count--;
    }

    // Free every block node still in the slab (usually 1 coalesced free block, or several on forced teardown).
    uint32_t cur = s->first_block;
    while (cur != BLK_NONE) {
        uint32_t next = a->blocks[cur].phys_next;
        if (a->blocks[cur].state == BLK_FREE) {
            if (!s->dedicated) tlsf_remove(a, s->dom, cur);
        } else if (a->blocks[cur].state == BLK_LIVE || a->blocks[cur].state == BLK_RETIRING) {
            live_map_remove(a, s->mem.gpu + a->blocks[cur].offset);
        }
        blk_free_node(a, cur);
        cur = next;
    }

    h->mapped_bytes -= s->mem.size;
    h->cpu_pt_units -= pt_units_for(s->mem.size);
    if (s->dedicated) h->dedicated_count--;
    else h->slab_count--;

    count_call(a);
    h->kernel_unmap_calls++;
    a->ops.unmap(a->ops.user, &s->mem, s->phys);
    memset(s, 0, sizeof *s);
    if (sid < a->free_slab_hint) a->free_slab_hint = sid;
}

static void unkeep(Mem *a, uint32_t i) {
    a->kept_bytes -= a->slabs[a->kept[i].slab].mem.size;
    memmove(&a->kept[i], &a->kept[i + 1], (--a->kept_count - i) * sizeof *a->kept);
}
static void destroy_kept(Mem *a, uint32_t i) {
    const uint16_t sid = a->kept[i].slab;
    unkeep(a, i), slab_destroy(a, sid);
}
// Render targets die and come back every frame, some of them in other places: a mapping of the same size serves again.
static int keep(Mem *a, uint16_t sid, uint32_t block) {
    const uint64_t size = a->slabs[sid].mem.size;
    if (size < KEPT_FROM || size > a->cfg.keep_own_bytes) return 0;
    while (a->kept_count == KEPT_MOST || a->kept_bytes + size > a->cfg.keep_own_bytes) destroy_kept(a, 0);
    a->blocks[block].state = BLK_KEPT, a->blocks[block].has_floor = 0;
    a->kept[a->kept_count++] = (Kept){sid, a->reclaims}, a->kept_bytes += size;
    return 1;
}
static uint16_t take_kept(Mem *a, uint64_t size) {
    for (uint32_t i = a->kept_count; i--;) {
        const uint16_t sid = a->kept[i].slab;
        if (a->slabs[sid].mem.size == size) return unkeep(a, i), sid;
    }
    return SLAB_NONE;
}

// Release a single block back to its slab (coalescing with neighbors) or destroy dedicated/excess empty slab.
static void free_block_now(Mem *a, uint32_t idx) {
    MemBlock *b = &a->blocks[idx];
    uint16_t sid = b->slab;
    MemSlab *s = &a->slabs[sid];
    uint8_t dom = s->dom;
    HeapState *h = &a->doms[dom];

    live_map_remove(a, s->mem.gpu + b->offset);
    s->live_blocks--;

    if (s->dedicated) {
        // Dedicated slab belongs solely to this allocation: back to L0, unless it is kept for the next one.
        if (!keep(a, sid, idx)) slab_destroy(a, sid);
        return;
    }

    // Coalesce with physical predecessor if free.
    uint32_t prev = b->phys_prev;
    if (prev != BLK_NONE && a->blocks[prev].state == BLK_FREE) {
        tlsf_remove(a, dom, prev);
        a->blocks[prev].size += b->size;
        a->blocks[prev].phys_next = b->phys_next;
        if (b->phys_next != BLK_NONE) a->blocks[b->phys_next].phys_prev = prev;
        blk_free_node(a, idx);
        idx = prev;
        b = &a->blocks[idx];
    }

    // Coalesce with physical successor if free.
    uint32_t next = b->phys_next;
    if (next != BLK_NONE && a->blocks[next].state == BLK_FREE) {
        tlsf_remove(a, dom, next);
        b->size += a->blocks[next].size;
        b->phys_next = a->blocks[next].phys_next;
        if (b->phys_next != BLK_NONE) a->blocks[b->phys_next].phys_prev = idx;
        blk_free_node(a, next);
    }

    tlsf_insert(a, dom, idx);

    if (s->live_blocks == 0) {
        // Whole slab is now empty. Keep up to keep_empty_slabs cached to avoid map/unmap thrash.
        if (h->empty_slab_count < a->cfg.keep_empty_slabs) {
            s->cached_empty = 1;
            h->empty_slab_count++;
        } else {
            slab_destroy(a, sid);
        }
    }
}

// ---- public API ----

size_t mem_state_bytes(const MemConfig *cfg) {
    MemConfig c = normalize_cfg(cfg);
    uint32_t lcap = hash_table_size(c.max_blocks);
    size_t sz = align_up_u64(sizeof(Mem), 64u);
    sz += align_up_u64((size_t)c.max_blocks * sizeof(MemBlock), 64u);
    sz += align_up_u64((size_t)c.max_slabs * sizeof(MemSlab), 64u);
    sz += align_up_u64((size_t)lcap * sizeof(LiveSlot), 64u);
    sz += align_up_u64((size_t)c.max_retired * sizeof(RetiredEntry), 64u);
    return sz;
}

PdirectResult mem_open(Mem **out, void *backing, size_t backing_bytes, const MemConfig *cfg, const MemOps *ops) {
    if (!out || !backing || !ops || !ops->map || !ops->unmap) return PDIRECT_ERR_ARGUMENT;
    *out = NULL;
    MemConfig c = normalize_cfg(cfg);
    const size_t need = mem_state_bytes(&c);
    if (backing_bytes < need) return PDIRECT_ERR_ARGUMENT;
    memset(backing, 0, need);

    uint8_t *p = (uint8_t *)backing;
    Mem *a = (Mem *)(void *)p;
    p += align_up_u64(sizeof(Mem), 64u);

    a->cfg = c;
    a->ops = *ops;
    a->max_blocks = c.max_blocks;
    a->blocks = (MemBlock *)(void *)p;
    p += align_up_u64((size_t)c.max_blocks * sizeof(MemBlock), 64u);

    a->slabs = (MemSlab *)(void *)p;
    p += align_up_u64((size_t)c.max_slabs * sizeof(MemSlab), 64u);

    uint32_t lcap = hash_table_size(c.max_blocks);
    a->live_map = (LiveSlot *)(void *)p;
    a->live_mask = lcap - 1u;
    p += align_up_u64((size_t)lcap * sizeof(LiveSlot), 64u);

    a->retired = (RetiredEntry *)(void *)p;
    a->max_retired = c.max_retired;

    // Initialize TLSF head lists to BLK_NONE.
    for (uint32_t di = 0; di < DOM_COUNT; di++)
        for (uint32_t fl = 0; fl < FL_COUNT; fl++)
            for (uint32_t sl = 0; sl < SL_COUNT; sl++)
                a->doms[di].heads[fl][sl] = BLK_NONE;

    // Initialize O(1) free-node list.
    for (uint32_t i = 0; i < c.max_blocks; i++) {
        a->blocks[i].free_next = (i + 1u < c.max_blocks) ? (i + 1u) : BLK_NONE;
        a->blocks[i].slab = SLAB_NONE;
    }
    a->free_block_head = 0u;

    *out = a;
    return PDIRECT_OK;
}

PdirectResult mem_close(Mem *a) {
    if (!a) return PDIRECT_OK;
    uint32_t live = a->retired_count;
    for (uint32_t i = 0; i < DOM_COUNT; i++) live += a->doms[i].live_allocs;
    for (uint32_t i = 0; i < a->slabs_used; i++)
        if (a->slabs[i].active) slab_destroy(a, (uint16_t)i);
    return live ? PDIRECT_ERR_MEMORY : PDIRECT_OK;
}

PdirectResult mem_prewarm(Mem *a, PdirectHeapId heap, uint32_t slabs) {
    if (!a || (unsigned)heap >= PDIRECT_HEAP_COUNT_) return PDIRECT_ERR_ARGUMENT;
    uint8_t dom = (heap == PDIRECT_HEAP_LOW) ? DOM_LOW : DOM_MAIN_MED;
    for (uint32_t i = 0; i < slabs; i++) {
        uint16_t sid = slab_create(a, heap, dom, domain_slab_bytes(a, dom), 0);
        if (sid == SLAB_NONE) return PDIRECT_ERR_MEMORY;
        a->slabs[sid].cached_empty = 1;
        a->doms[dom].empty_slab_count++;
    }
    return PDIRECT_OK;
}

// Try to carve [align_up(gpu, align), +need) from free block `idx`, splitting any prologue/epilogue cleanly.
static int try_carve(Mem *a, uint8_t dom, uint32_t idx, uint64_t need, uint64_t req_size,
                     uint32_t align, PdirectMem *out) {
    MemBlock *b = &a->blocks[idx];
    uint16_t sid = b->slab;
    MemSlab *s = &a->slabs[sid];

    uint64_t base_gpu = s->mem.gpu + b->offset;
    uint64_t aligned_gpu = align_up_u64(base_gpu, align);
    uint64_t pad_front = aligned_gpu - base_gpu;
    if (pad_front > b->size || need > b->size - pad_front) return 0;

    uint64_t pad_back = b->size - pad_front - need;
    // Need up to 2 extra block nodes if splitting both front and back.
    uint32_t p_node = BLK_NONE, e_node = BLK_NONE;
    if (pad_front) {
        p_node = blk_alloc_node(a);
        if (p_node == BLK_NONE) return 0;
    }
    if (pad_back) {
        e_node = blk_alloc_node(a);
        if (e_node == BLK_NONE) {
            if (p_node != BLK_NONE) blk_free_node(a, p_node);
            return 0;
        }
    }

    // Reserve hash slot before mutating lists so allocation never fails mid-split.
    if (!live_map_insert(a, aligned_gpu, idx)) {
        if (p_node != BLK_NONE) blk_free_node(a, p_node);
        if (e_node != BLK_NONE) blk_free_node(a, e_node);
        return 0;
    }

    tlsf_remove(a, dom, idx);
    if (s->cached_empty) {
        s->cached_empty = 0;
        a->doms[dom].empty_slab_count--;
    }

    uint64_t orig_off = b->offset;
    uint32_t orig_prev = b->phys_prev;
    uint32_t orig_next = b->phys_next;

    // Split front alignment padding back into the free list.
    if (p_node != BLK_NONE) {
        MemBlock *pb = &a->blocks[p_node];
        pb->offset = orig_off;
        pb->size = pad_front;
        pb->slab = sid;
        pb->phys_prev = orig_prev;
        pb->phys_next = idx;
        if (orig_prev != BLK_NONE) a->blocks[orig_prev].phys_next = p_node;
        else s->first_block = p_node;
        b->phys_prev = p_node;
        b->offset = orig_off + pad_front;
        tlsf_insert(a, dom, p_node);
    }

    b->size = need;
    b->req_size = req_size;
    b->state = BLK_LIVE;
    b->bound = b->floor = b->leaving = b->has_floor = 0;

    // Split tail remainder back into the free list.
    if (e_node != BLK_NONE) {
        MemBlock *eb = &a->blocks[e_node];
        eb->offset = b->offset + need;
        eb->size = pad_back;
        eb->slab = sid;
        eb->phys_prev = idx;
        eb->phys_next = orig_next;
        if (orig_next != BLK_NONE) a->blocks[orig_next].phys_prev = e_node;
        b->phys_next = e_node;
        tlsf_insert(a, dom, e_node);
    }

    s->live_blocks++;
    HeapState *h = &a->doms[dom];
    h->live_allocs++;
    h->live_bytes += req_size;
    if (h->live_bytes > h->peak_live_bytes) h->peak_live_bytes = h->live_bytes;
    h->alloc_count++;

    *out = (PdirectMem){s->mem.cpu + b->offset, aligned_gpu, req_size};
    return 1;
}

// Of the blocks that fit, one in the fullest slab: the others can become empty then, and go back to the system. A game's textures come
// and go for minutes, and with the nearest size alone a quarter of the memory lay in holes. LOOKS bounds the time.
enum { LOOKS = 64 };
static uint32_t find_block_for(const Mem *a, uint8_t dom, uint64_t need, uint32_t align) {
    const HeapState *h = &a->doms[dom];
    uint32_t fl = 0, sl = 0, best = BLK_NONE, looks = 0;
    uint64_t least = ~0ull;
    if (tlsf_map_search(need, &fl, &sl)) {
        uint32_t map = h->sl_bitmap[fl] & (~0u << sl);
        for (;;) {
            for (; map && looks < LOOKS; map &= map - 1u)
                for (uint32_t cur = h->heads[fl][__builtin_ctz(map)]; cur != BLK_NONE && looks < LOOKS; cur = a->blocks[cur].free_next, looks++) {
                    const MemBlock *b = &a->blocks[cur];
                    const MemSlab *s = &a->slabs[b->slab];
                    const uint64_t gpu = s->mem.gpu + b->offset, pad = align_up_u64(gpu, align) - gpu;
                    if (s->free_bytes < least && pad <= b->size && need <= b->size - pad) best = cur, least = s->free_bytes;
                }
            const uint32_t more = fl + 1u < FL_COUNT ? h->fl_bitmap & (~0u << (fl + 1u)) : 0u;
            if (!more || looks >= LOOKS) break;
            fl = (uint32_t)__builtin_ctz(more), map = h->sl_bitmap[fl];
        }
    }
    if (best != BLK_NONE || align <= MEM_MIN_ALIGN) return best;

    // Any block of need + (align - 256) can always satisfy `align`.
    const uint64_t extra = (uint64_t)align - MEM_MIN_ALIGN;
    if (need > UINT64_MAX - extra || !tlsf_map_search(need + extra, &fl, &sl)) return BLK_NONE;
    return tlsf_find_suitable(h, fl, sl);
}

static int use_dedicated(const Mem *a, PdirectHeapId heap, uint64_t size, uint32_t align) {
    if (heap == PDIRECT_HEAP_LOW) return 0;  // its slabs must share one 4 GiB window, so a device gives it just one
    uint64_t slab_sz = a->cfg.slab_bytes[heap];
    // Any allocation >= slab_sz or requiring >= 2 MiB alignment goes dedicated.
    // Exact/near-exact 2 MiB multiples (>= 2 MiB, <= 3% slack) also go dedicated: on PS5, 2 MiB is
    // already 1 exact CPU PT unit, so dedicated costs 0 extra PT units and leaves 0 holes in shared slabs.
    if (size >= slab_sz || align >= MEM_UNIT) return 1;
    if (a->cfg.own_bytes && size >= a->cfg.own_bytes) return 1;   // even whole 64 KiB: textures nearly always are
    if (size >= MEM_UNIT) {
        uint64_t rounded = align_up_u64(size, MEM_UNIT);
        if ((rounded - size) * 32u <= rounded) return 1;
    }
    return 0;
}

PdirectResult mem_alloc(Mem *a, PdirectHeapId heap, uint64_t size, uint32_t align, PdirectMem *out) {
    if (!a || !out || (unsigned)heap >= PDIRECT_HEAP_COUNT_ || !size || !align || (align & (align - 1u)))
        return PDIRECT_ERR_ARGUMENT;

    if (align < MEM_MIN_ALIGN) align = MEM_MIN_ALIGN;
    uint64_t need = align_up_u64(size, MEM_MIN_ALIGN);

    uint8_t dom = pick_domain(heap, need);

    // Large or 2 MiB-aligned allocations get a clean dedicated 2 MiB-multiple mapping.
    if (use_dedicated(a, heap, need, align)) {
        uint8_t ddom = DOM_MAIN_MED;
        uint64_t map_need = align > MEM_UNIT ? (need + align) : need;
        uint16_t sid = take_kept(a, align_up_u64(map_need, a->cfg.own_bytes ? SPARSE_PAGE : MEM_UNIT));
        if (sid == SLAB_NONE) sid = slab_create(a, heap, ddom, map_need, 1);
        if (sid == SLAB_NONE) {
            // Trim cached empty slabs and retry once.
            mem_trim(a);
            sid = slab_create(a, heap, ddom, map_need, 1);
            if (sid == SLAB_NONE) return PDIRECT_ERR_MEMORY;
        }
        MemSlab *s = &a->slabs[sid];
        uint32_t bidx = s->first_block;
        MemBlock *b = &a->blocks[bidx];
        uint64_t aligned_gpu = align_up_u64(s->mem.gpu, align);
        uint64_t off = aligned_gpu - s->mem.gpu;
        if (off > s->mem.size || size > s->mem.size - off || !live_map_insert(a, aligned_gpu, bidx)) {
            slab_destroy(a, sid);
            return PDIRECT_ERR_MEMORY;
        }
        b->offset = off;
        b->size = s->mem.size - off;
        b->req_size = size;
        b->state = BLK_LIVE;
        s->live_blocks = 1;
        HeapState *h = &a->doms[ddom];
        h->live_allocs++;
        h->live_bytes += size;
        if (h->live_bytes > h->peak_live_bytes) h->peak_live_bytes = h->live_bytes;
        h->alloc_count++;
        *out = (PdirectMem){s->mem.cpu + off, aligned_gpu, size};
        return PDIRECT_OK;
    }

    uint32_t idx = find_block_for(a, dom, need, align);
    if (idx != BLK_NONE && try_carve(a, dom, idx, need, size, align, out)) return PDIRECT_OK;

    // Need a new standard slab.
    uint64_t slab_sz = domain_slab_bytes(a, dom);
    uint16_t sid = slab_create(a, heap, dom, slab_sz, 0);
    if (sid == SLAB_NONE) {
        // Free any empty slabs cached on other domains if PT budget is tight, then retry.
        mem_trim(a);
        sid = slab_create(a, heap, dom, slab_sz, 0);
        if (sid == SLAB_NONE) return PDIRECT_ERR_MEMORY;
    }
    idx = find_block_for(a, dom, need, align);
    if (idx != BLK_NONE && try_carve(a, dom, idx, need, size, align, out)) return PDIRECT_OK;
    return PDIRECT_ERR_MEMORY;
}

PdirectResult mem_retire(Mem *a, PdirectMem mem, PdirectFence after) {
    if (!a || !mem.gpu || !mem.size) return PDIRECT_ERR_ARGUMENT;

    uint32_t idx = live_map_find(a, mem.gpu);
    if (idx == BLK_NONE) return PDIRECT_ERR_ARGUMENT;

    MemBlock *b = &a->blocks[idx];
    if (b->state != BLK_LIVE) return PDIRECT_ERR_ARGUMENT; // catches double-retire!

    const MemSlab *s = &a->slabs[b->slab];
    if (b->req_size != mem.size || s->mem.cpu + b->offset != mem.cpu) return PDIRECT_ERR_ARGUMENT;

    if (b->bound) return PDIRECT_ERR_ARGUMENT; // sparse pages still show it
    if (b->has_floor && !fence_reached(after.value, b->floor)) after.value = b->floor;
    if (a->retired_count >= a->max_retired) return PDIRECT_ERR_MEMORY;

    b->state = BLK_RETIRING;
    HeapState *h = &a->doms[s->dom];
    h->live_allocs--;
    h->live_bytes -= b->req_size;
    h->retired_count++;
    h->retired_bytes += b->req_size;
    h->retire_count++;

    if (a->retired_count == 0 || !fence_reached(after.value, a->retired_min_fence))
        a->retired_min_fence = after.value;
    a->retired[a->retired_count++] = (RetiredEntry){idx, after.value};
    return PDIRECT_OK;
}

uint32_t mem_reclaim(Mem *a, uint32_t completed_fence) {
    if (!a) return 0u;
    a->reclaims++;
    while (a->kept_count && a->reclaims - a->kept[0].since > KEPT_FOR) destroy_kept(a, 0);
    if (!a->retired_count) return 0u;
    if (!fence_reached(completed_fence, a->retired_min_fence)) return 0u;

    uint32_t reclaimed = 0u;
    uint32_t i = 0u;
    int have_min = 0;
    uint32_t new_min = 0u;

    while (i < a->retired_count) {
        RetiredEntry e = a->retired[i];
        if (fence_reached(completed_fence, e.fence) && !a->blocks[e.block_idx].leaving) {
            a->retired[i] = a->retired[--a->retired_count];
            MemBlock *b = &a->blocks[e.block_idx];
            HeapState *h = &a->doms[a->slabs[b->slab].dom];
            h->retired_count--;
            h->retired_bytes -= b->req_size;
            h->reclaim_count++;
            free_block_now(a, e.block_idx);
            reclaimed++;
        } else {
            if (!have_min || !fence_reached(e.fence, new_min)) {
                new_min = e.fence;
                have_min = 1;
            }
            i++;
        }
    }
    if (have_min) a->retired_min_fence = new_min;
    return reclaimed;
}

uint32_t mem_trim(Mem *a) {
    if (!a) return 0u;
    uint32_t trimmed = 0u;
    for (; a->kept_count; trimmed++) destroy_kept(a, a->kept_count - 1);
    for (uint32_t i = 0; i < a->slabs_used; i++) {
        if (a->slabs[i].active && !a->slabs[i].dedicated && a->slabs[i].live_blocks == 0) {
            slab_destroy(a, (uint16_t)i);
            trimmed++;
        }
    }
    return trimmed;
}

void mem_submit(Mem *a, int begin) { __atomic_store_n(&a->submitting, begin, __ATOMIC_RELAXED); }

int mem_mapped(const Mem *a, uint64_t gpu, uint64_t size) {
    for (uint32_t i = 0; i < a->slabs_used; i++) {
        const PdirectMem *m = &a->slabs[i].mem;
        if (m->cpu && gpu >= m->gpu && gpu - m->gpu <= m->size && size <= m->size - (gpu - m->gpu)) return 1;
    }
    return 0;
}

int mem_source(const Mem *a, const PdirectMem *from, uint64_t at, uint64_t size, uint32_t *block, uint64_t *phys) {
    const uint32_t idx = live_map_find(a, from->gpu);
    if (idx == BLK_NONE || a->blocks[idx].state != BLK_LIVE) return 0;
    const MemBlock *b = &a->blocks[idx];
    if (at > b->size || size > b->size - at) return 0;
    const uint64_t all = a->slabs[b->slab].phys, from_at = b->offset + at;
    if (all >> 63) {                                                     // in several pieces (platform.h): these pages must lie in one, or in neighbours
        if (!a->ops.piece || from_at % SPARSE_PAGE) return 0;
        *phys = a->ops.piece(a->ops.user, all, from_at);
        for (uint64_t k = SPARSE_PAGE; k < size; k += SPARSE_PAGE) if (a->ops.piece(a->ops.user, all, from_at + k) != *phys + k) return 0;
    } else *phys = all + from_at;
    *block = idx;
    return 1;
}
void mem_bound(Mem *a, uint32_t block, int by) { a->blocks[block].bound += (uint32_t)by; }
void mem_leaving(Mem *a, uint32_t block, int by) { a->blocks[block].leaving += (uint32_t)by; }
void mem_hold(Mem *a, uint32_t block, uint32_t fence) {
    MemBlock *b = &a->blocks[block];
    if (!b->has_floor || !fence_reached(b->floor, fence)) b->floor = fence, b->has_floor = 1;
}

static uint64_t dom_largest_free(const Mem *a, uint8_t dom) {
    const HeapState *h = &a->doms[dom];
    if (!h->fl_bitmap) return 0;
    uint32_t fl = 31u - (uint32_t)__builtin_clz(h->fl_bitmap);
    uint32_t sl = 31u - (uint32_t)__builtin_clz(h->sl_bitmap[fl]);
    uint64_t best = 0;
    for (uint32_t idx = h->heads[fl][sl]; idx != BLK_NONE; idx = a->blocks[idx].free_next)
        if (a->blocks[idx].size > best) best = a->blocks[idx].size;
    return best;
}

static void add_dom_stats(const Mem *a, uint8_t dom, PdirectMemStats *out) {
    const HeapState *h = &a->doms[dom];
    out->mapped_bytes      += h->mapped_bytes;
    out->live_bytes        += h->live_bytes;
    out->retired_bytes     += h->retired_bytes;
    out->free_bytes        += h->free_bytes;
    out->peak_mapped_bytes += h->peak_mapped_bytes;
    out->peak_live_bytes   += h->peak_live_bytes;
    uint64_t lf = dom_largest_free(a, dom);
    if (lf > out->largest_free_block) out->largest_free_block = lf;
    out->slab_count        += h->slab_count;
    out->empty_slab_count  += h->empty_slab_count;
    out->dedicated_count   += h->dedicated_count;
    out->live_allocs       += h->live_allocs;
    out->retired_count     += h->retired_count;
    out->cpu_pt_units      += h->cpu_pt_units;
    out->peak_cpu_pt_units += h->peak_cpu_pt_units;
    out->kernel_map_calls  += h->kernel_map_calls;
    out->kernel_unmap_calls += h->kernel_unmap_calls;
    out->alloc_count       += h->alloc_count;
    out->retire_count      += h->retire_count;
    out->reclaim_count     += h->reclaim_count;
}

void mem_stats(const Mem *a, PdirectHeapId heap, PdirectMemStats *out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (!a) return;
    if (heap == PDIRECT_HEAP_LOW) {
        add_dom_stats(a, DOM_LOW, out);
    } else if (heap == PDIRECT_HEAP_MAIN) {
        add_dom_stats(a, DOM_MAIN_SMALL, out);
        add_dom_stats(a, DOM_MAIN_MED, out);
    } else if (heap == PDIRECT_HEAP_COUNT_) {
        add_dom_stats(a, DOM_LOW, out);
        add_dom_stats(a, DOM_MAIN_SMALL, out);
        add_dom_stats(a, DOM_MAIN_MED, out);
    }
    uint64_t used = out->live_bytes + out->retired_bytes;
    out->held_unused_bytes = out->mapped_bytes > used ? (out->mapped_bytes - used) : 0;
    out->held_unused_pct = out->mapped_bytes ? (100.0 * (double)out->held_unused_bytes / (double)out->mapped_bytes) : 0.0;
    out->submit_kernel_calls = a->submit_kernel_calls;
}

int mem_validate(const Mem *a, char *why, size_t why_cap) {
    if (!a) return 0;
    uint64_t chk_mapped[DOM_COUNT] = {0};
    uint64_t chk_free[DOM_COUNT] = {0};
    uint64_t chk_live[DOM_COUNT] = {0};
    uint64_t chk_ret[DOM_COUNT] = {0};
    uint32_t chk_live_n[DOM_COUNT] = {0};
    uint32_t chk_ret_n[DOM_COUNT] = {0};
    uint32_t chk_empty[DOM_COUNT] = {0};
    uint32_t chk_nodes = 0, chk_kept = 0;

    for (uint32_t sid = 0; sid < a->slabs_used; sid++) {
        const MemSlab *s = &a->slabs[sid];
        if (!s->active) continue;
        chk_mapped[s->dom] += s->mem.size;
        if (s->cached_empty) chk_empty[s->dom]++;
        uint64_t cursor = 0;
        uint32_t prev = BLK_NONE;
        uint32_t slab_live = 0;
        for (uint32_t cur = s->first_block; cur != BLK_NONE; cur = a->blocks[cur].phys_next) {
            if (cur >= a->max_blocks) {
                if (why) snprintf(why, why_cap, "slab %u: bad block idx %u", sid, cur);
                return 0;
            }
            const MemBlock *b = &a->blocks[cur];
            chk_nodes++;
            if (b->slab != sid || b->phys_prev != prev) {
                if (why) snprintf(why, why_cap, "slab %u block %u: broken phys link", sid, cur);
                return 0;
            }
            if (!s->dedicated && b->offset != cursor) {
                if (why) snprintf(why, why_cap, "slab %u block %u: gap/overlap (%llu != %llu)",
                                  sid, cur, (unsigned long long)b->offset, (unsigned long long)cursor);
                return 0;
            }
            if (b->state == BLK_FREE) {
                if (prev != BLK_NONE && a->blocks[prev].state == BLK_FREE) {
                    if (why) snprintf(why, why_cap, "slab %u block %u: uncoalesced adjacent free blocks", sid, cur);
                    return 0;
                }
                chk_free[s->dom] += b->size;
            } else if (b->state == BLK_LIVE) {
                slab_live++;
                chk_live[s->dom] += b->req_size;
                chk_live_n[s->dom]++;
                if (live_map_find(a, s->mem.gpu + b->offset) != cur) {
                    if (why) snprintf(why, why_cap, "slab %u block %u: missing from live_map", sid, cur);
                    return 0;
                }
            } else if (b->state == BLK_RETIRING) {
                slab_live++;
                chk_ret[s->dom] += b->req_size;
                chk_ret_n[s->dom]++;
                if (live_map_find(a, s->mem.gpu + b->offset) != cur) {
                    if (why) snprintf(why, why_cap, "slab %u block %u: retiring block missing from live_map", sid, cur);
                    return 0;
                }
            } else if (b->state == BLK_KEPT && s->dedicated) {
                chk_kept++;
            } else {
                if (why) snprintf(why, why_cap, "slab %u block %u: invalid state %u", sid, cur, b->state);
                return 0;
            }
            cursor = b->offset + b->size;
            prev = cur;
        }
        if (cursor != s->mem.size) {
            if (why) snprintf(why, why_cap, "slab %u: size mismatch (%llu != %llu)",
                              sid, (unsigned long long)cursor, (unsigned long long)s->mem.size);
            return 0;
        }
        if (slab_live != s->live_blocks) {
            if (why) snprintf(why, why_cap, "slab %u: live_blocks mismatch (%u != %u)", sid, slab_live, s->live_blocks);
            return 0;
        }
    }

    if (chk_kept != a->kept_count) {
        if (why) snprintf(why, why_cap, "%u kept slabs, not %u", chk_kept, a->kept_count);
        return 0;
    }
    if (chk_nodes != a->blocks_used) {
        if (why) snprintf(why, why_cap, "blocks_used leak (%u != %u)", chk_nodes, a->blocks_used);
        return 0;
    }

    uint32_t total_ret = 0;
    for (uint32_t di = 0; di < DOM_COUNT; di++) {
        const HeapState *h = &a->doms[di];
        total_ret += chk_ret_n[di];
        if (chk_mapped[di] != h->mapped_bytes || chk_free[di] != h->free_bytes ||
            chk_live[di] != h->live_bytes || chk_ret[di] != h->retired_bytes ||
            chk_live_n[di] != h->live_allocs || chk_ret_n[di] != h->retired_count ||
            chk_empty[di] != h->empty_slab_count) {
            if (why) snprintf(why, why_cap, "dom %u accounting mismatch", di);
            return 0;
        }
        // Verify TLSF free-list bitmaps match actual free lists.
        uint64_t tlsf_sum = 0;
        for (uint32_t fl = 0; fl < FL_COUNT; fl++) {
            int any_sl = 0;
            for (uint32_t sl = 0; sl < SL_COUNT; sl++) {
                uint32_t head = h->heads[fl][sl];
                int bit = (h->sl_bitmap[fl] >> sl) & 1u;
                if ((head != BLK_NONE) != bit) {
                    if (why) snprintf(why, why_cap, "dom %u fl=%u sl=%u bitmap mismatch", di, fl, sl);
                    return 0;
                }
                if (bit) any_sl = 1;
                uint32_t prev = BLK_NONE;
                for (uint32_t cur = head; cur != BLK_NONE; cur = a->blocks[cur].free_next) {
                    const MemBlock *b = &a->blocks[cur];
                    if (b->state != BLK_FREE || b->free_prev != prev || b->fl != fl || b->sl != sl) {
                        if (why) snprintf(why, why_cap, "dom %u fl=%u sl=%u corrupt free list", di, fl, sl);
                        return 0;
                    }
                    tlsf_sum += b->size;
                    prev = cur;
                }
            }
            if (((h->fl_bitmap >> fl) & 1u) != (uint32_t)any_sl) {
                if (why) snprintf(why, why_cap, "dom %u fl=%u fl_bitmap mismatch", di, fl);
                return 0;
            }
        }
        if (tlsf_sum != h->free_bytes) {
            if (why) snprintf(why, why_cap, "dom %u tlsf_sum %llu != free_bytes %llu",
                              di, (unsigned long long)tlsf_sum, (unsigned long long)h->free_bytes);
            return 0;
        }
    }

    if (a->retired_count != total_ret) {
        if (why) snprintf(why, why_cap, "retired_count mismatch (%u != %u)", a->retired_count, total_ret);
        return 0;
    }
    return 1;
}

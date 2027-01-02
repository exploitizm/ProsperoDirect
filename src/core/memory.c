// pdirect_mem_* and pdirect_sparse_*: src/mem behind one lock, with the platform's system calls under it.
#include "core.h"

#include "../mem/mem.h"

// Held for a table update, or for a system call that maps memory: tens of microseconds at most, and never by pdirect_submit.
static void lock(PdirectDevice *d) { while (__atomic_exchange_n(&d->mem_lock, 1, __ATOMIC_ACQUIRE)) plat_sleep_us(5); }
static void unlock(PdirectDevice *d) { __atomic_store_n(&d->mem_lock, 0, __ATOMIC_RELEASE); }

static void timed(PdirectDevice *d, uint64_t since) { d->stats.kernel_calls++, d->stats.kernel_ns += plat_now_ns() - since; }
static void event(const PdirectDevice *d, PdirectMemWhat what, uint64_t gpu, uint64_t size, uint32_t fence, const void *caller) {
    if (d->cfg.mem_event) d->cfg.mem_event(d->cfg.mem_ctx, &(PdirectMemEvent){.gpu = gpu, .size = size, .caller = caller, .what = what, .fence = fence});
}
static uint32_t seen(PdirectDevice *d) { return d->cfg.mem_event && d->mem && d->sync.cpu ? pdirect_fence_seen(d) : 0; }
static int os_map(void *user, uint64_t size, int low, PdirectMem *out, uint64_t *phys) {
    const uint64_t t = plat_now_ns();
    const int ok = plat_map(size, low, out, phys);
    if (ok) event(user, PDIRECT_MEM_MAPPED, out->gpu, size, seen(user), NULL);
    return timed(user, t), ok;
}
static void os_unmap(void *user, PdirectMem *m, uint64_t phys) {
    event(user, PDIRECT_MEM_UNMAPPED, m->gpu, m->size, seen(user), NULL);
    const uint64_t t = plat_now_ns();
    plat_unmap(m, phys);
    timed(user, t);
}
static int os_sparse_map(void *user, uint64_t va, uint64_t size, uint64_t phys) {
    const uint64_t t = plat_now_ns();
    const int ok = plat_sparse_map(va, size, phys);
    return timed(user, t), ok;
}
static int os_sparse_unmap(void *user, uint64_t va, uint64_t size) {
    const uint64_t t = plat_now_ns();
    const int ok = plat_sparse_unmap(va, size);
    return timed(user, t), ok;
}

static uint64_t os_piece(void *user, uint64_t phys, uint64_t at) { return (void)user, plat_piece(phys, at); }
static int os_forget(void *user) {
    const uint64_t t = plat_now_ns();
    const int ok = plat_gpu_forget();
    return timed(user, t), ok;
}

PdirectResult pdirect_memory_open(PdirectDevice *d) {
    const PdirectConfig *c = &d->cfg;
    const MemOps ops = {os_map, os_unmap, os_sparse_map, os_sparse_unmap, os_forget, d, os_piece};
    const uint64_t low = align_up(c->low_bytes, MEM_UNIT);
    const MemConfig mc = {.slab_bytes = {low, c->slab_bytes}, .max_bytes = {low, c->main_bytes ? align_up(c->main_bytes, MEM_UNIT) : 0}, .keep_empty_slabs = 1, .own_bytes = c->own_bytes, .keep_own_bytes = c->keep_own_bytes, .max_blocks = c->max_blocks};
    const SparseConfig sc = {.base = PLAT_SPARSE_BASE, .bytes = align_up(c->sparse_bytes, MEM_UNIT)};
    const uint64_t first = align_up(mem_state_bytes(&mc), 4096), all = first + (c->sparse_bytes ? sparse_state_bytes(&sc) : 0);
    if (c->sparse_bytes > PLAT_SPARSE_BYTES) return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "sparse address space");
    if (!plat_map(align_up(all, MEM_UNIT), 0, &d->mem_state, &d->mem_state_phys)) return pdirect_fail(d, PDIRECT_ERR_MEMORY, "%llu bytes of tables", (unsigned long long)all);
    PdirectResult r = mem_open(&d->mem, d->mem_state.cpu, first, &mc, &ops);
    if (!r) r = mem_prewarm(d->mem, PDIRECT_HEAP_LOW, 1);
    if (r) return pdirect_fail(d, r, "low heap of %llu bytes", (unsigned long long)low);
    if (!c->sparse_bytes) return PDIRECT_OK;
    if (!plat_sparse_open()) return pdirect_fail(d, PDIRECT_ERR_PLATFORM, "sparse aperture");
    r = sparse_open(&d->sparse, d->mem_state.cpu + first, all - first, &sc, &ops, d->mem);
    return r ? pdirect_fail(d, r, "sparse") : PDIRECT_OK;
}
void pdirect_memory_close(PdirectDevice *d) {
    if (d->sparse) sparse_close(d->sparse);
    Mem *const mem = d->mem;
    d->mem = NULL;                                   // the fence goes with it: see seen()
    if (mem) mem_close(mem);
    if (d->mem_state.cpu) plat_unmap(&d->mem_state, d->mem_state_phys);
    d->sparse = NULL;
}
void pdirect_memory_submitting(PdirectDevice *d, int begin) { mem_submit(d->mem, begin); }
int pdirect_memory_mapped(void *device, uint64_t gpu, uint64_t size) {
    PdirectDevice *d = device;
    lock(d);
    const int ok = mem_mapped(d->mem, gpu, size) || (d->sparse && sparse_inside(d->sparse, gpu, size));
    unlock(d);
    return ok;
}

static void poll(PdirectDevice *d) {
    if (!d->sync.cpu) return;                        // still opening: no fence yet
    // Sparse pages first: memory they show must not be used again before they are gone
    const uint32_t done = pdirect_fence_seen(d);
    if (d->sparse) sparse_reclaim(d->sparse, done);
    mem_reclaim(d->mem, done);
}
void pdirect_mem_poll(PdirectDevice *d) { lock(d), poll(d), unlock(d); }
void pdirect_mem_trim(PdirectDevice *d) { lock(d), poll(d), mem_trim(d->mem), unlock(d); }

__attribute__((noinline)) PdirectResult pdirect_mem_alloc(PdirectDevice *d, PdirectHeapId heap, uint64_t size, uint32_t align, PdirectMem *out) {
    lock(d);
    PdirectResult r = mem_alloc(d->mem, heap, size, align, out);
    if (r == PDIRECT_ERR_MEMORY) poll(d), r = mem_alloc(d->mem, heap, size, align, out);
    if (!r) event(d, PDIRECT_MEM_ALLOCATED, out->gpu, size, 0, __builtin_return_address(0));
    unlock(d);
    return r ? pdirect_fail(d, r, "%llu bytes, aligned to %u, in heap %d", (unsigned long long)size, align, heap) : r;
}
__attribute__((noinline)) PdirectResult pdirect_mem_retire(PdirectDevice *d, const PdirectMem *m, PdirectFence after) {
    lock(d);
    PdirectResult r = mem_retire(d->mem, *m, after);
    if (r == PDIRECT_ERR_MEMORY) poll(d), r = mem_retire(d->mem, *m, after);
    if (!r) event(d, PDIRECT_MEM_RETIRED, m->gpu, m->size, after.value, __builtin_return_address(0));
    unlock(d);
    return r ? pdirect_fail(d, r, "retiring 0x%llx: not allocated, retired before, or still shown by sparse pages", (unsigned long long)m->gpu) : r;
}
void pdirect_mem_stats(PdirectDevice *d, PdirectHeapId heap, PdirectMemStats *out) { lock(d), mem_stats(d->mem, heap, out), unlock(d); }

#define SPARSE(call, ...) do { \
    if (!d->sparse) return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "opened without sparse_bytes"); \
    lock(d); \
    PdirectResult r_ = call; \
    if (r_ == PDIRECT_ERR_BUSY || r_ == PDIRECT_ERR_MEMORY) poll(d), r_ = call; \
    unlock(d); \
    return r_ ? pdirect_fail(d, r_, __VA_ARGS__) : r_; \
} while (0)
PdirectResult pdirect_sparse_create(PdirectDevice *d, uint64_t size, uint64_t *gpu) { SPARSE(sparse_create(d->sparse, size, gpu), "sparse range of %llu bytes", (unsigned long long)size); }
PdirectResult pdirect_sparse_destroy(PdirectDevice *d, uint64_t gpu, PdirectFence after) { SPARSE(sparse_destroy(d->sparse, gpu, after), "no sparse range at 0x%llx", (unsigned long long)gpu); }
PdirectResult pdirect_sparse_bind(PdirectDevice *d, uint64_t gpu, uint64_t size, const PdirectMem *from, uint64_t at) {
    SPARSE(sparse_bind(d->sparse, gpu, size, from, at), "binding %llu bytes at 0x%llx", (unsigned long long)size, (unsigned long long)gpu);
}
PdirectResult pdirect_sparse_commit(PdirectDevice *d) {
    if (!d->sparse) return PDIRECT_OK;
    lock(d);
    const PdirectResult r = sparse_commit(d->sparse);
    unlock(d);
    return r ? pdirect_fail(d, r, "the GPU was not told of the new sparse pages: call it again") : r;
}
PdirectResult pdirect_sparse_unbind(PdirectDevice *d, uint64_t gpu, uint64_t size, PdirectFence after) {
    SPARSE(sparse_unbind(d->sparse, gpu, size, after), "unbinding %llu bytes at 0x%llx", (unsigned long long)size, (unsigned long long)gpu);
}
void pdirect_sparse_stats(PdirectDevice *d, PdirectSparseStats *out) {
    memset(out, 0, sizeof *out);
    if (d->sparse) lock(d), sparse_stats(d->sparse, out), unlock(d);
}

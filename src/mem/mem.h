// The memory behind pdirect_mem_* and pdirect_sparse_*. Neither part locks: pdirect's device does (src/core/memory.c).
//
// mem: slabs of direct memory, cut by a two-level segregated fit; memory is retired with a fence and free once that has passed.
// sparse: address ranges in which 64 KiB pages of such memory appear and disappear, also behind fences.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "pdirect/pdirect.h"

typedef struct {                                     // the system calls; tests put a fake kernel here
    int (*map)(void *user, uint64_t size, int low, PdirectMem *out, uint64_t *phys);     // size: a multiple of 2 MiB, or of 64 KiB with own_bytes
    void (*unmap)(void *user, PdirectMem *mem, uint64_t phys);
    int (*sparse_map)(void *user, uint64_t va, uint64_t size, uint64_t phys);
    int (*sparse_unmap)(void *user, uint64_t va, uint64_t size);
    int (*gpu_forget)(void *user);                   // what the GPU knows about addresses
    void *user;
    uint64_t (*piece)(void *user, uint64_t phys, uint64_t at);   // where the 64 KiB at `at` of a mapping in several pieces (bit 63 of phys) are; NULL: there are none
} MemOps;

enum { MEM_UNIT = 2 << 20, MEM_MIN_ALIGN = 256, SPARSE_PAGE = 64 << 10 };

typedef struct {
    uint64_t slab_bytes[PDIRECT_HEAP_COUNT_];        // multiples of 2 MiB; 0: 4 MiB and 8 MiB
    uint64_t max_bytes[PDIRECT_HEAP_COUNT_];         // what a heap may map; 0: no limit
    uint64_t own_bytes;                              // allocations from this size on get a mapping of their own, cut to 64 KiB; 0: from a slab's size on, cut to 2 MiB
    uint64_t keep_own_bytes;                         // of such mappings from 1 MiB on, how much stays mapped for a while after it is free; 0: none
    uint32_t keep_empty_slabs;                       // kept per kind of slab, so that one allocation does not map and unmap for ever
    uint32_t pt_cpu_budget;                          // 2 MiB units of CPU page tables; 0: 16384, all a title has
    uint32_t max_blocks, max_slabs, max_retired;     // sizes of the tables; 0: 65536, 8192, max_blocks
} MemConfig;

typedef struct Mem Mem;
size_t mem_state_bytes(const MemConfig *cfg);
PdirectResult mem_open(Mem **out, void *state, size_t bytes, const MemConfig *cfg, const MemOps *ops);
PdirectResult mem_close(Mem *a);                     // unmaps all: only when the GPU is idle. PDIRECT_ERR_MEMORY: something was still in use
PdirectResult mem_prewarm(Mem *a, PdirectHeapId heap, uint32_t slabs);
PdirectResult mem_alloc(Mem *a, PdirectHeapId heap, uint64_t size, uint32_t align, PdirectMem *out);
PdirectResult mem_retire(Mem *a, PdirectMem mem, PdirectFence after);
uint32_t mem_reclaim(Mem *a, uint32_t completed);    // returns how many
uint32_t mem_trim(Mem *a);                           // unmaps the empty slabs, too
void mem_submit(Mem *a, int begin);                  // system calls between begin and end are counted as errors
void mem_stats(const Mem *a, PdirectHeapId heap, PdirectMemStats *out); // PDIRECT_HEAP_COUNT_: both
int mem_mapped(const Mem *a, uint64_t gpu, uint64_t size);
int mem_validate(const Mem *a, char *why, size_t n);

// For sparse: memory with pages bound somewhere cannot be retired, and is not free before the last of them is gone.
int mem_source(const Mem *a, const PdirectMem *from, uint64_t at, uint64_t size, uint32_t *block, uint64_t *phys);
void mem_bound(Mem *a, uint32_t block, int by);
void mem_leaving(Mem *a, uint32_t block, int by);    // pages on their way out: not free before they are gone, whatever its fence says
void mem_hold(Mem *a, uint32_t block, uint32_t fence);

typedef struct {
    uint64_t base, bytes;                            // the aperture, or as much of it as will be used
    uint32_t max_ranges, max_retired;                // 0: 1024 ranges, 65536 pages
} SparseConfig;
typedef struct Sparse Sparse;
size_t sparse_state_bytes(const SparseConfig *cfg);
PdirectResult sparse_open(Sparse **out, void *state, size_t bytes, const SparseConfig *cfg, const MemOps *ops, Mem *mem);
void sparse_close(Sparse *m);                        // unmaps all: only when the GPU is idle
PdirectResult sparse_create(Sparse *m, uint64_t size, uint64_t *va);
PdirectResult sparse_destroy(Sparse *m, uint64_t va, PdirectFence after);
PdirectResult sparse_bind(Sparse *m, uint64_t va, uint64_t size, const PdirectMem *from, uint64_t at);
PdirectResult sparse_unbind(Sparse *m, uint64_t va, uint64_t size, PdirectFence after);
PdirectResult sparse_commit(Sparse *m);              // after binding, before the GPU looks. An error: it may still know the old pages; call again
uint32_t sparse_reclaim(Sparse *m, uint32_t completed);
void sparse_stats(const Sparse *m, PdirectSparseStats *out);
int sparse_inside(const Sparse *m, uint64_t gpu, uint64_t size);
int sparse_validate(const Sparse *m, char *why, size_t n);

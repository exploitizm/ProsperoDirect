// Sparse 4 KiB guest-memory page map for host-side capture reading and analysis.
// Stores arbitrary 64-bit guest addresses without requiring MAP_FIXED virtual address reservations.
// Unpopulated and all-zero pages occupy no storage and read back as zero.
#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct CapGmem CapGmem;

typedef struct {
    uint64_t live_pages;
    uint64_t zero_pages_elided;
    uint64_t write_bytes;
    uint64_t zero_bytes;
    uint64_t slab_bytes;
} CapGmemStats;

CapGmem *cap_gmem_create(void);
void     cap_gmem_destroy(CapGmem *g);

// Copy len bytes from data into guest address [addr, addr + len).
// Returns 0 on success, -1 on OOM or overflow.
int cap_gmem_write(CapGmem *g, uint64_t addr, const void *data, uint64_t len);

// Zero [addr, addr + len), releasing pages that become completely zero.
int cap_gmem_zero(CapGmem *g, uint64_t addr, uint64_t len);

// Read len bytes from [addr, addr + len) into out. Unpopulated bytes read as 0.
// Returns the number of bytes that came from populated (non-zero) pages.
uint64_t cap_gmem_read(const CapGmem *g, uint64_t addr, void *out, uint64_t len);

// Returns 1 if at least one page overlapping [addr, addr + len) is populated.
int cap_gmem_has_any(const CapGmem *g, uint64_t addr, uint64_t len);

void cap_gmem_stats(const CapGmem *g, CapGmemStats *out);
CapGmem *cap_gmem_compact(CapGmem *g);
uint64_t cap_gmem_take(CapGmem *g, uint64_t addr, void *out, uint64_t len);

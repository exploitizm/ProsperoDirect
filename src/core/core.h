// Shared by the core's files.
#pragma once
#include <string.h>

#include "../platform/platform.h"
#include "../pm4/pm4.h"
#include "../pm4/regs.h"
#include "pdirect/pdirect.h"

enum {
    SYNC_FENCE = 0, SYNC_CRUMB_START = 64, SYNC_CRUMB_END = 128, SYNC_FLUSH = 192, SYNC_SCRATCH = 256,   // byte offsets in PdirectDevice.sync, a cache line each
    TAIL_DWORDS = 8 + 8 + PLAT_FLIP_DWORDS + 8,                    // up to a unit of 8, flush, flip, fence
    PREAMBLE_DWORDS_MAX = 384,
    LABELS_PER_FRAME = 4096,
};
uint32_t pdirect_preamble(const PdirectDevice *d, uint32_t *w);                         // returns its length, at most PREAMBLE_DWORDS_MAX
PdirectResult pdirect_memory_open(PdirectDevice *d);
void pdirect_memory_close(PdirectDevice *d);                                           // only when the GPU is idle
void pdirect_memory_submitting(PdirectDevice *d, int begin);
int pdirect_memory_mapped(void *device, uint64_t gpu, uint64_t size);                   // a Pm4Mapped
uint32_t pdirect_fence_seen(const PdirectDevice *d);
PdirectResult pdirect_fail(PdirectDevice *d, PdirectResult r, const char *fmt, ...) __attribute__((format(printf, 3, 4)));

static inline uint32_t lo32(uint64_t v) { return (uint32_t)v; }
static inline uint32_t hi32(uint64_t v) { return (uint32_t)(v >> 32); }
static inline uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

// Release: when all earlier work is done, flush CB/DB, write back and invalidate L2, then write. 8 dwords.
static inline uint32_t *emit_release(uint32_t *w, uint32_t event, uint32_t gcr, uint32_t data_sel, uint64_t va, uint64_t data) {
    w[0] = PKT3(PKT_RELEASE_MEM, 7), w[1] = event | 5u << 8 | gcr << 12, w[2] = data_sel << 29;
    w[3] = lo32(va), w[4] = hi32(va), w[5] = lo32(data), w[6] = hi32(data), w[7] = 0;
    return w + 8;
}
enum { EVENT_FLUSH_INV_TS = 0x14, EVENT_BOTTOM_TS = 0x28, RELEASE_GCR_ALL = 0x30c, ACQUIRE_GCR_ALL = 0xc3b1 };
static inline uint32_t *emit_acquire(uint32_t *w, uint32_t gcr) {   // the command processor waits for the invalidation; 8 dwords
    w[0] = PKT3(PKT_ACQUIRE_MEM, 7), w[1] = 0x80000000, w[2] = ~0u, w[3] = 0xff, w[4] = 0, w[5] = 0, w[6] = 10, w[7] = gcr;
    return w + 8;
}

static inline uint32_t *emit_reg(uint32_t *w, uint32_t op, uint32_t reg, uint32_t value) {
    w[0] = PKT3(op, 2), w[1] = reg, w[2] = value;
    return w + 3;
}

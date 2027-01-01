// Address ranges in units of 2 MiB: the lowest free run first, so addresses are used again.
#pragma once
#include <stdint.h>
#include <string.h>

typedef struct { uint64_t base; uint32_t units, first_free; uint64_t *bits; } VaRange;   // bits: one per unit, set when taken
enum { VA_UNIT = 2 << 20 };

static inline int va_taken(const VaRange *r, uint32_t i) { return (int)(r->bits[i / 64] >> i % 64 & 1); }
static inline void va_mark(VaRange *r, uint32_t first, uint32_t n, int taken) {
    for (uint32_t i = first; i < first + n; i++) r->bits[i / 64] = (r->bits[i / 64] & ~(1ull << i % 64)) | (uint64_t)taken << i % 64;
}
static inline uint64_t va_take(VaRange *r, uint64_t bytes) {         // 0 if there is no such run
    const uint64_t need = (bytes + VA_UNIT - 1) / VA_UNIT;
    int lowest = 1;
    if (!need || need > r->units) return 0;
    for (uint32_t i = r->first_free, run = 0; i < r->units; i++) {
        if (!(i % 64) && !run && r->bits[i / 64] == ~0ull) { i += 63; continue; }
        if (va_taken(r, i)) { run = 0; continue; }
        if (lowest) r->first_free = i, lowest = 0;
        if (++run < need) continue;
        const uint32_t at = i + 1 - run;
        va_mark(r, at, run, 1);
        if (at == r->first_free) r->first_free = i + 1;
        return r->base + (uint64_t)at * VA_UNIT;
    }
    return 0;
}
static inline void va_give(VaRange *r, uint64_t va, uint64_t bytes) {
    const uint32_t at = (uint32_t)((va - r->base) / VA_UNIT);
    va_mark(r, at, (uint32_t)((bytes + VA_UNIT - 1) / VA_UNIT), 0);
    if (at < r->first_free) r->first_free = at;
}

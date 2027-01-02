// The allocator and the sparse ranges of src/mem, on the fake console's memory: memory unmapped too early is a crash here,
// and memory handed out again too early shows in its marks. Started from the tests written with the allocator (docs/research.md).
//   test_mem unit | stress SEED OPS | sparse SEED OPS | device | trace FILE
// A trace has lines "a KEY BYTES ALIGN", "f KEY" and "F" (end of frame). Traces of games stay outside this repository.
#define _GNU_SOURCE
#include <inttypes.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/core/core.h"
#include "../../src/mem/mem.h"
#include "../../src/mem/va.h"
#include "../../src/platform/host.h"
#include "../../src/platform/pieces.h"

_Noreturn static void failed(int line, const char *what, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void failed(int line, const char *what, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "test_mem.c:%d: %s: ", line, what), vfprintf(stderr, fmt, ap), fputc('\n', stderr);
    exit(1);
}
#define CHECK(c, ...) ((c) ? (void)0 : failed(__LINE__, #c, __VA_ARGS__))
#define OK(e) CHECK((e) == PDIRECT_OK, "failed")
static uint64_t seed = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void) { seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; return seed * 0x2545f4914f6cdd1dull; }

// ---- the kernel under it ----
static uint32_t map_calls;
static uint64_t budget = ~0ull, in_use;
static int k_map(void *u, uint64_t size, int low, PdirectMem *out, uint64_t *phys) {
    (void)u, map_calls++;
    if (in_use + size > budget || !plat_map(size, low, out, phys)) return 0;
    return in_use += size, 1;
}
static void k_unmap(void *u, PdirectMem *m, uint64_t phys) { (void)u, map_calls++, in_use -= m->size, plat_unmap(m, phys); }
static int k_sparse_map(void *u, uint64_t va, uint64_t size, uint64_t phys) { (void)u, map_calls++; return plat_sparse_map(va, size, phys); }
static int unmap_fails, forget_fails;
static int k_sparse_unmap(void *u, uint64_t va, uint64_t size) { (void)u, map_calls++; return !unmap_fails && plat_sparse_unmap(va, size); }
static int k_forget(void *u) { (void)u, map_calls++; return !forget_fails && plat_gpu_forget(); }
static const MemOps OPS = {k_map, k_unmap, k_sparse_map, k_sparse_unmap, k_forget, NULL, NULL};

static Mem *open_mem(const MemConfig *c, void **state) {
    Mem *a;
    const size_t n = mem_state_bytes(c);
    *state = malloc(n);
    CHECK(mem_open(&a, *state, n - 1, c, &OPS) == PDIRECT_ERR_ARGUMENT, "tables too small");
    OK(mem_open(&a, *state, n, c, &OPS));
    return a;
}
static void valid(const Mem *a) { char why[160] = ""; CHECK(mem_validate(a, why, sizeof why), "%s", why); }
static void valid_sparse(const Sparse *m) { char why[160] = ""; CHECK(sparse_validate(m, why, sizeof why), "%s", why); }
static int unit_count(void) { int c = 0, g = 0; plat_page_units(&c, &g); return c; }

// ---- one thing after the other ----

static void ranges(void) {                           // va.h against a plain array
    enum { N = 300 };
    uint64_t bits[N / 64 + 1] = {0};
    uint8_t taken[N] = {0};
    VaRange r = {.base = 1ull << 40, .units = N, .bits = bits};
    for (int k = 0; k < 200000; k++) {
        const uint32_t n = 1 + (uint32_t)(rnd() % (rnd() % 8 ? 9 : 90));
        if (rnd() & 1) {
            uint32_t want = 0, run = 0;
            while (want < N && run < n) run = taken[want++] ? 0 : run + 1;
            const uint64_t got = va_take(&r, (uint64_t)n * VA_UNIT - (rnd() & 1));
            CHECK(got == (run == n ? r.base + (uint64_t)(want - n) * VA_UNIT : 0), "%u units", n);
            if (got) memset(taken + want - n, 1, n);
        } else {
            uint32_t at = (uint32_t)(rnd() % N), len = 0;
            while (at + len < N && taken[at + len] && len < n) len++;
            if (len) va_give(&r, r.base + (uint64_t)at * VA_UNIT, (uint64_t)len * VA_UNIT), memset(taken + at, 0, len);
        }
    }
}

static void basics(void) {
    void *state;
    Mem *a = open_mem(&(MemConfig){.slab_bytes = {16 << 20, 8 << 20}, .keep_empty_slabs = 1, .max_bytes = {16 << 20, 0}}, &state);
    PdirectMem m[20], bad;
    PdirectMemStats s;
    CHECK(mem_alloc(a, PDIRECT_HEAP_MAIN, 0, 256, &bad) && mem_alloc(a, PDIRECT_HEAP_MAIN, 256, 0, &bad) && mem_alloc(a, PDIRECT_HEAP_MAIN, 256, 300, &bad) &&
          mem_alloc(a, PDIRECT_HEAP_COUNT_, 256, 256, &bad) && mem_retire(a, (PdirectMem){0}, (PdirectFence){1}), "nonsense accepted");
    static const uint64_t SIZE[10] = {37, 256, 1024, 4097, 65536, 131072, 300000, 1500000, 2 << 20, 4 << 20};
    for (uint32_t i = 0; i < 20; i++) {
        const uint32_t align = i < 10 ? 1u << (i * 5 / 2) : 65536;
        OK(mem_alloc(a, i < 10 ? PDIRECT_HEAP_MAIN : PDIRECT_HEAP_LOW, i < 10 ? SIZE[i] : (i - 9) * 65536, align, &m[i]));
        CHECK(!(m[i].gpu & (align - 1)) && !(m[i].gpu & 255) && m[i].size == (i < 10 ? SIZE[i] : (i - 9) * 65536), "allocation %u", i);
        CHECK(i < 10 || m[i].gpu >> 32 == 2, "low memory at 0x%" PRIx64, m[i].gpu);
        memset(m[i].cpu, (int)i, m[i].size);
    }
    CHECK(mem_alloc(a, PDIRECT_HEAP_LOW, 14 << 20, 256, &bad) == PDIRECT_ERR_MEMORY, "the low heap grew");
    for (int i = 0; i < 20; i++) OK(mem_retire(a, m[i], (PdirectFence){5}));
    CHECK(!mem_reclaim(a, 4) && mem_reclaim(a, 5) == 20, "reclaimed too early or not at all");
    valid(a), mem_trim(a), mem_stats(a, PDIRECT_HEAP_COUNT_, &s);
    CHECK(!s.mapped_bytes && !s.cpu_pt_units && !s.live_allocs && !unit_count(), "%" PRIu64 " bytes left", s.mapped_bytes);
    OK(mem_close(a)), free(state);

    // Fences out of order and across the end of their 32 bits, and memory given back wrongly
    a = open_mem(&(MemConfig){.slab_bytes = {4 << 20, 4 << 20}}, &state);
    for (int i = 0; i < 3; i++) OK(mem_alloc(a, PDIRECT_HEAP_MAIN, 4 << 20, 65536, &m[i]));
    OK(mem_alloc(a, PDIRECT_HEAP_MAIN, 65536, 4096, &m[3]));
    OK(mem_retire(a, m[0], (PdirectFence){1}));
    CHECK(mem_retire(a, m[0], (PdirectFence){1}) == PDIRECT_ERR_ARGUMENT, "retired twice");
    bad = m[1], bad.size--;
    CHECK(mem_retire(a, bad, (PdirectFence){1}) == PDIRECT_ERR_ARGUMENT, "wrong size");
    OK(mem_retire(a, m[1], (PdirectFence){0xfffffffe})), OK(mem_retire(a, m[2], (PdirectFence){0})), OK(mem_retire(a, m[3], (PdirectFence){0xffffffff}));
    CHECK(!mem_reclaim(a, 0xfffffffd) && mem_reclaim(a, 0xfffffffe) == 1 && mem_reclaim(a, 0) == 2 && mem_reclaim(a, 1) == 1, "order");
    valid(a);
    CHECK(!unit_count(), "%d units left", unit_count());
    OK(mem_alloc(a, PDIRECT_HEAP_MAIN, 4096, 256, &m[0]));
    CHECK(mem_close(a) == PDIRECT_ERR_MEMORY && !unit_count(), "closing with memory in use");
    free(state);

    // Mappings of their own, cut to 64 KiB: what is freed goes back at once, and nothing is mapped that nobody uses
    a = open_mem(&(MemConfig){.slab_bytes = {4 << 20, 8 << 20}, .own_bytes = 256 << 10}, &state);
    for (uint32_t i = 0; i < 16; i++) OK(mem_alloc(a, PDIRECT_HEAP_MAIN, (256 << 10) + i * (192 << 10), 65536, &m[i])), memset(m[i].cpu, (int)i, m[i].size);
    mem_stats(a, PDIRECT_HEAP_COUNT_, &s);
    CHECK(s.mapped_bytes == s.live_bytes && s.dedicated_count == 16, "%" PRIu64 " mapped for %" PRIu64, s.mapped_bytes, s.live_bytes);
    for (int i = 0; i < 16; i += 2) OK(mem_retire(a, m[i], (PdirectFence){1}));
    CHECK(mem_reclaim(a, 1) == 8, "eight");
    mem_stats(a, PDIRECT_HEAP_COUNT_, &s);
    CHECK(s.mapped_bytes == s.live_bytes && !s.held_unused_bytes, "%" PRIu64 " held", s.held_unused_bytes);
    for (uint32_t i = 1; i < 16; i += 2) CHECK(m[i].cpu[0] == i && m[i].cpu[m[i].size - 1] == i, "block %u", i);
    valid(a), mem_close(a), free(state);

    // Such a mapping stays for the next of its size, up to a limit and for a while; never below 1 MiB
    a = open_mem(&(MemConfig){.slab_bytes = {4 << 20, 8 << 20}, .own_bytes = 256 << 10, .keep_own_bytes = 8 << 20}, &state);
    OK(mem_alloc(a, PDIRECT_HEAP_MAIN, 3 << 20, 65536, &m[0])), OK(mem_alloc(a, PDIRECT_HEAP_MAIN, 512 << 10, 65536, &m[1]));
    OK(mem_retire(a, m[0], (PdirectFence){1})), OK(mem_retire(a, m[1], (PdirectFence){1}));
    CHECK(mem_reclaim(a, 0) == 0 && mem_reclaim(a, 1) == 2, "two");
    valid(a), mem_stats(a, PDIRECT_HEAP_COUNT_, &s);
    CHECK(s.mapped_bytes == 3 << 20 && s.kernel_map_calls == 2 && s.kernel_unmap_calls == 1, "%" PRIu64 " mapped", s.mapped_bytes);
    OK(mem_alloc(a, PDIRECT_HEAP_MAIN, (3 << 20) - 100, 65536, &m[2])), OK(mem_alloc(a, PDIRECT_HEAP_MAIN, 3 << 20, 65536, &m[3]));
    valid(a), mem_stats(a, PDIRECT_HEAP_COUNT_, &s);
    CHECK(m[2].gpu == m[0].gpu && m[3].gpu != m[2].gpu && s.kernel_map_calls == 3 && s.live_allocs == 2, "not taken again");
    OK(mem_alloc(a, PDIRECT_HEAP_MAIN, 4 << 20, 65536, &m[4])), OK(mem_alloc(a, PDIRECT_HEAP_MAIN, 9 << 20, 65536, &m[5]));
    for (int i = 2; i < 6; i++) OK(mem_retire(a, m[i], (PdirectFence){2}));
    CHECK(mem_reclaim(a, 2) == 4, "four");
    valid(a), mem_stats(a, PDIRECT_HEAP_COUNT_, &s);
    CHECK(s.mapped_bytes <= 8 << 20 && s.mapped_bytes >= 7 << 20, "%" PRIu64 " kept", s.mapped_bytes);
    for (int i = 0; i < 300; i++) mem_reclaim(a, 2);
    valid(a), mem_stats(a, PDIRECT_HEAP_COUNT_, &s);
    CHECK(!s.mapped_bytes && !unit_count(), "%" PRIu64 " kept for ever", s.mapped_bytes);
    OK(mem_close(a)), free(state);

    // A budget of page-table units; no system call where there is room already
    a = open_mem(&(MemConfig){.slab_bytes = {4 << 20, 16 << 20}, .pt_cpu_budget = 16, .keep_empty_slabs = 1}, &state);
    OK(mem_prewarm(a, PDIRECT_HEAP_MAIN, 1)), OK(mem_prewarm(a, PDIRECT_HEAP_LOW, 1));
    mem_submit(a, 1);
    for (int i = 0; i < 16; i++) OK(mem_alloc(a, PDIRECT_HEAP_MAIN, 256 << 10, 65536, &m[i]));
    OK(mem_alloc(a, PDIRECT_HEAP_LOW, 4096, 256, &m[16]));
    mem_stats(a, PDIRECT_HEAP_COUNT_, &s);
    CHECK(!s.submit_kernel_calls, "%" PRIu64 " system calls", s.submit_kernel_calls);
    OK(mem_alloc(a, PDIRECT_HEAP_MAIN, 4096, 256, &m[17]));     // small ones have their own slab, not there yet
    mem_stats(a, PDIRECT_HEAP_COUNT_, &s);
    CHECK(s.submit_kernel_calls == 1, "%" PRIu64 " system calls counted, not one", s.submit_kernel_calls);
    mem_submit(a, 0);
    CHECK(mem_alloc(a, PDIRECT_HEAP_MAIN, 16 << 20, 65536, &bad) == PDIRECT_ERR_MEMORY, "over the budget");
    for (int i = 16; i < 18; i++) OK(mem_retire(a, m[i], (PdirectFence){1}));
    CHECK(mem_reclaim(a, 1) == 2, "two");
    OK(mem_alloc(a, PDIRECT_HEAP_MAIN, 16 << 20, 65536, &bad)); // fits once the empty slabs are gone
    mem_close(a), free(state);
}

typedef struct { void *state, *sparse_state; Mem *a; Sparse *s; } Both;
static Both open_both(uint64_t bytes, uint32_t leaving) {
    Both b;
    const SparseConfig sc = {.base = PLAT_SPARSE_BASE, .bytes = bytes, .max_retired = leaving};
    CHECK(plat_sparse_open(), "aperture");
    b.a = open_mem(&(MemConfig){.keep_empty_slabs = 1}, &b.state);
    b.sparse_state = malloc(sparse_state_bytes(&sc));
    OK(sparse_open(&b.s, b.sparse_state, sparse_state_bytes(&sc), &sc, &OPS, b.a));
    return b;
}
static void close_both(Both *b, PdirectResult want) {
    sparse_close(b->s);
    CHECK(mem_close(b->a) == want, "left in use, or not");
    CHECK(!unit_count(), "%d units left", unit_count());
    free(b->state), free(b->sparse_state);
}

// Memory from several pieces, out of a memory of 64 KiB pages with holes: nothing twice, nothing lost, and all there is can be had.
enum { PP = 8192 };                                                      // 512 MiB
static uint8_t pp_used[PP];
static int pp_free, pp_race;
static int pp_look(void *ctx, uint64_t align, uint64_t *phys, uint64_t *size) {
    const int step = (int)(align >> 16);
    int best = 0, at = 0;
    (void)ctx;
    for (int i = 0; i < PP;) {
        if (pp_used[i]) { i++; continue; }
        int end = i;
        while (end < PP && !pp_used[end]) end++;
        const int from = (i + step - 1) / step * step;
        if (end - from > best) best = end - from, at = from;
        i = end;
    }
    return *phys = (uint64_t)at << 16, *size = (uint64_t)best << 16, best > 0;
}
static int pp_take(void *ctx, uint64_t *phys, uint64_t size, uint64_t align) {
    (void)ctx;
    CHECK(size && !(size & 65535) && !(*phys % align), "0x%" PRIx64 " bytes at 0x%" PRIx64, size, *phys);
    if (pp_race && rnd() % 4 == 0) return pp_race--, 0;
    for (uint64_t i = *phys >> 16; i < (*phys + size) >> 16; i++) CHECK(!pp_used[i], "page %" PRIu64 " twice", i), pp_used[i] = 1, pp_free--;
    return 1;
}
static void pp_give(void *ctx, uint64_t phys, uint64_t size) {
    (void)ctx;
    for (uint64_t i = phys >> 16; i < (phys + size) >> 16; i++) CHECK(pp_used[i], "page %" PRIu64 " was not taken", i), pp_used[i] = 0, pp_free++;
}
static int pp_asked;
static int pp_any(void *ctx, uint64_t *phys, uint64_t size, uint64_t align) {
    uint64_t at, most;
    pp_asked++;
    return pp_look(ctx, align, &at, &most) && most >= size && pp_take(ctx, &at, size, align) ? *phys = at, 1 : 0;
}
// Issue 119 of mkw-pit-stop: 184 MiB were free, the largest piece 1 MiB, and every request for 2 MiB failed, at 2 ms a call.
static void split_2mib(void) {
    static Pieces l;
    static const PiecesOps ops = {pp_look, pp_take, pp_give, NULL, pp_any};
    const uint64_t unit = 2u << 20;
    PiecesTried tried = {0};
    uint64_t held[256], phys;
    int n = 0;
    pp_race = 0, pp_free = 0;
    for (int i = 0; i < PP; i++) pp_free += !(pp_used[i] = i % 17 == 16);              // pieces of 1 MiB
    const int all = pp_free;
    while (n < 256 && pieces_get(&l, &ops, &tried, unit, 0, unit, 65536, &held[n])) n++;
    CHECK(n == all / 32, "%d times 2 MiB out of %d MiB in pieces of 1 MiB", n, all / 16);
    CHECK(pp_asked <= 4, "one piece of 2 MiB was asked for %d times", pp_asked);
    for (int i = 0; i < n; i++) CHECK(held[i] & PIECES_HANDLE, "the handle"), pieces_give(&l, &ops, held[i]);
    CHECK(pp_free == all && !pieces_get(&l, &ops, &tried, unit, 1, unit, 65536, &phys) && pp_free == all, "what must be whole is not made of pieces");
    memset(pp_used, 0, sizeof pp_used), pp_free = PP, tried = (PiecesTried){0};
    CHECK(pieces_get(&l, &ops, &tried, unit, 0, unit, 65536, &phys) && !(phys & PIECES_HANDLE) && !(phys % unit), "whole where there is room");
    pp_give(NULL, phys, unit);
}
static void split(void) {
    static Pieces l;
    static const PiecesOps ops = {pp_look, pp_take, pp_give, NULL, pp_any};
    enum { HELD = 40 };
    uint64_t held[HELD] = {0}, bytes[HELD] = {0};
    int failures = 0, many = 0;
    pp_free = PP;
    for (int i = 0; i < PP; i++) if (rnd() % 24 == 0) pp_used[i] = 1, pp_free--;       // for good
    for (int k = 0; k < 20000; k++) {
        const int i = (int)(rnd() % HELD);
        if (held[i]) { pieces_give(&l, &ops, held[i]), held[i] = 0; continue; }
        bytes[i] = (rnd() % 700 + 1) << 16, pp_race = rnd() % 8 ? 0 : 3;
        const int before = pp_free;
        held[i] = pieces_take(&l, &ops, bytes[i], 2u << 20, 65536);
        CHECK(!held[i] || held[i] & PIECES_HANDLE, "the handle");
        if (!held[i]) { failures++; CHECK(pp_free == before && (uint64_t)before << 16 < bytes[i], "%d pages free, and not %" PRIu64, before, bytes[i] >> 16); continue; }
        uint64_t sum = 0;
        int n = 0;
        for (uint32_t p = (uint32_t)held[i]; p; p = l.at[p - 1].next) sum += l.at[p - 1].size, n++;
        sum = 0;
        for (uint32_t p = (uint32_t)held[i]; p; sum += l.at[p - 1].size, p = l.at[p - 1].next)
            CHECK(pieces_at(&l, held[i], sum) == l.at[p - 1].phys && pieces_at(&l, held[i], sum + l.at[p - 1].size - 65536) == l.at[p - 1].phys + l.at[p - 1].size - 65536, "where a piece is");
        CHECK(sum == bytes[i] && pp_free == before - (int)(bytes[i] >> 16), "the size");
        many += n > 1;
    }
    for (int i = 0; i < HELD; i++) if (held[i]) pieces_give(&l, &ops, held[i]);
    int used = 0;
    for (int i = 0; i < PP; i++) used += pp_used[i];
    CHECK(used == PP - pp_free && many > 1000 && failures > 100, "%d left, %d in several pieces, %d failures", used, many, failures);
    // too many of the smallest: given back, not half taken
    for (int i = 0; i < PP; i++) pp_used[i] = i & 1;
    pp_free = PP / 2;
    CHECK(!pieces_take(&l, &ops, 1100ull << 16, 2u << 20, 65536) && pp_free == PP / 2, "more than %d pieces", PIECES_ONE);
}
// Sparse pages show memory that is in several pieces: here the second 128 KiB of a mapping are said to lie elsewhere.
static int in_pieces(void *u, uint64_t size, int low, PdirectMem *out, uint64_t *phys) { return k_map(u, size, low, out, phys) && (low || (*phys |= 1ull << 63, 1)); }
static void of_pieces(void *u, PdirectMem *m, uint64_t phys) { k_unmap(u, m, phys & ~(1ull << 63)); }
static uint64_t elsewhere(void *u, uint64_t phys, uint64_t at) { return (void)u, (phys & ~(1ull << 63)) + (at >= 2 * SPARSE_PAGE ? at + (1 << 20) : at); }
static void sparse_pieces(void) {
    static uint8_t state[2][64 << 20];
    const MemOps ops = {in_pieces, of_pieces, k_sparse_map, k_sparse_unmap, k_forget, NULL, elsewhere};
    const MemConfig c = {.own_bytes = 256 << 10};
    Mem *a;
    Sparse *s;
    PdirectMem m;
    uint64_t va;
    CHECK(mem_state_bytes(&c) <= sizeof state[0], "the tables");
    OK(mem_open(&a, state[0], sizeof state[0], &c, &ops)), CHECK(plat_sparse_open(), "sparse");
    const SparseConfig sc = {.base = PLAT_SPARSE_BASE, .bytes = 64 << 20};
    OK(sparse_open(&s, state[1], sizeof state[1], &sc, &ops, a));
    OK(mem_alloc(a, PDIRECT_HEAP_MAIN, 4 << 20, SPARSE_PAGE, &m)), OK(sparse_create(s, 2 << 20, &va));
    memset(m.cpu + SPARSE_PAGE, 0x44, SPARSE_PAGE);
    OK(sparse_bind(s, va, 2 * SPARSE_PAGE, &m, 0)), sparse_commit(s);
    CHECK(*(uint32_t *)host_shader(va + SPARSE_PAGE, 4) == 0x44444444, "the page of one piece");
    CHECK(sparse_bind(s, va + 2 * SPARSE_PAGE, 2 * SPARSE_PAGE, &m, SPARSE_PAGE) == PDIRECT_ERR_ARGUMENT, "two pieces in one call");
    OK(sparse_destroy(s, va, (PdirectFence){1})), sparse_reclaim(s, 1), OK(mem_retire(a, m, (PdirectFence){1})), mem_reclaim(a, 1);
    sparse_close(s), OK(mem_close(a));
}
static void sparse_basics(void) {
    enum { K64 = SPARSE_PAGE };
    Both b = open_both(256 << 20, 64);
    PdirectMem m, other;
    uint64_t va, second, again;
    PdirectSparseStats s;
    OK(mem_alloc(b.a, PDIRECT_HEAP_MAIN, 8 * K64, K64, &m)), OK(mem_alloc(b.a, PDIRECT_HEAP_MAIN, 8 * K64, K64, &other));
    const int before = unit_count();
    OK(sparse_create(b.s, 60 << 20, &va)), OK(sparse_create(b.s, 100 << 20, &second));
    CHECK(sparse_create(b.s, 100 << 20, &again) == PDIRECT_ERR_MEMORY, "more than there is");
    CHECK(unit_count() == before && va >= PLAT_SPARSE_BASE, "a range without pages costs %d units", unit_count() - before);
    CHECK(!host_cpu(va, 4) && !*(uint32_t *)host_shader(va, 4), "a missing page");
    CHECK(sparse_bind(b.s, va + 1, K64, &m, 0) && sparse_bind(b.s, va, K64 + 1, &m, 0) && sparse_bind(b.s, va, K64, &m, 256) && sparse_bind(b.s, va, 9 * K64, &m, 0) &&
          sparse_bind(b.s, va + (60 << 20) - K64, 2 * K64, &m, 0) && sparse_bind(b.s, va + (200 << 20), K64, &m, 0), "nonsense accepted");

    // The same memory at two addresses
    OK(sparse_bind(b.s, va, 4 * K64, &m, 0)), OK(sparse_bind(b.s, second, 2 * K64, &m, 2 * K64));
    memset(host_cpu(va + 2 * K64, 4), 0x5a, 4);
    CHECK(*(uint32_t *)host_cpu(second, 4) == 0x5a5a5a5a && *(uint32_t *)(void *)(m.cpu + 2 * K64) == 0x5a5a5a5a, "not the same memory");
    memset(host_cpu(va, 4), 0x33, 4);
    CHECK(!*(uint32_t *)host_shader(va, 4), "the fake GPU should still remember a missing page");
    sparse_commit(b.s);
    CHECK(*(uint32_t *)host_shader(va, 4) == 0x33333333, "a new page after the commit");
    sparse_stats(b.s, &s);
    CHECK(s.pages == 6 && s.map_calls == 2 && s.pt_units == 2 && unit_count() == before + 2, "%u pages, %d units", s.pages, unit_count() - before);
    CHECK(mem_retire(b.a, m, (PdirectFence){1}) == PDIRECT_ERR_ARGUMENT, "retired while pages show it");

    // Behind a fence; back with the same memory at once, with other memory only after it
    OK(sparse_unbind(b.s, va, 4 * K64, (PdirectFence){10}));
    CHECK(!sparse_reclaim(b.s, 9) && host_cpu(va, 4 * K64), "gone too early");
    CHECK(sparse_bind(b.s, va, K64, &other, 0) == PDIRECT_ERR_BUSY, "other memory where the GPU may still read");
    OK(sparse_bind(b.s, va, K64, &m, 0));
    sparse_stats(b.s, &s);
    CHECK(s.map_calls == 2 && s.returned_pages == 1 && s.leaving_pages == 3, "%" PRIu64 " calls", s.map_calls);
    OK(sparse_unbind(b.s, va, K64, (PdirectFence){7}));         // an earlier fence does not shorten the wait
    CHECK(!sparse_reclaim(b.s, 9) && sparse_reclaim(b.s, 10) == 4 && !host_cpu(va, 4), "the wait for fence 10");
    CHECK(!*(uint32_t *)host_shader(va, 4), "the GPU still sees memory that may be used again");
    OK(sparse_bind(b.s, va, K64, &other, 0));

    // Memory shown by leaving pages is retired with the later of the two fences
    OK(sparse_unbind(b.s, second, 2 * K64, (PdirectFence){20})), OK(mem_retire(b.a, m, (PdirectFence){12}));
    CHECK(!mem_reclaim(b.a, 19) && sparse_reclaim(b.s, 20) == 2 && mem_reclaim(b.a, 20) == 1, "memory free while a page shows it");

    OK(sparse_destroy(b.s, va, (PdirectFence){30}));
    CHECK(sparse_bind(b.s, va, K64, &other, 0) && sparse_destroy(b.s, va, (PdirectFence){30}), "a destroyed range");
    OK(mem_retire(b.a, other, (PdirectFence){30}));
    sparse_reclaim(b.s, 30), mem_reclaim(b.a, 30);
    OK(sparse_create(b.s, 60 << 20, &again));
    CHECK(again == va, "addresses are not used again");
    valid(b.a), valid_sparse(b.s);

    // More pages than can wait at once
    OK(mem_alloc(b.a, PDIRECT_HEAP_MAIN, 100 * K64, K64, &m)), OK(sparse_bind(b.s, va, 100 * K64, &m, 0));
    CHECK(sparse_unbind(b.s, va, 65 * K64, (PdirectFence){40}) == PDIRECT_ERR_MEMORY, "65 of 64");
    OK(sparse_unbind(b.s, va, 64 * K64, (PdirectFence){40}));
    close_both(&b, PDIRECT_ERR_MEMORY);
}

// The system refuses to take pages away, or to make the GPU forget them: their memory stays theirs until it did both.
static void sparse_refused(void) {
    enum { K64 = SPARSE_PAGE };
    Both b = open_both(64 << 20, 0);
    PdirectMem m, other;
    uint64_t va;
    OK(mem_alloc(b.a, PDIRECT_HEAP_MAIN, 8 * K64, K64, &m)), OK(mem_alloc(b.a, PDIRECT_HEAP_MAIN, 8 * K64, K64, &other)), OK(sparse_create(b.s, 4 << 20, &va));
    memset(m.cpu, 0x33, 8 * K64);
    CHECK(!*(uint32_t *)host_shader(va, 4), "a missing page");
    OK(sparse_bind(b.s, va, 4 * K64, &m, 0));
    forget_fails = 1;
    CHECK(sparse_commit(b.s) && sparse_commit(b.s), "nobody was told that the GPU remembers");
    forget_fails = 0;
    OK(sparse_commit(b.s));
    CHECK(*(uint32_t *)host_shader(va, 4) == 0x33333333, "the next commit asks again");
    OK(sparse_unbind(b.s, va, 4 * K64, (PdirectFence){5})), OK(mem_retire(b.a, m, (PdirectFence){5}));
    for (int way = 0; way < 2; way++) {
        unmap_fails = !way, forget_fails = way;
        for (int i = 0; i < 2; i++) CHECK(!sparse_reclaim(b.s, 5 + (uint32_t)i) && !mem_reclaim(b.a, 5 + (uint32_t)i), "way %d: memory the GPU still sees is free", way);
        CHECK(*(uint32_t *)host_shader(va, 4) == 0x33333333, "way %d: this test needs a GPU that remembers", way);
        CHECK(sparse_bind(b.s, va, K64, &other, 0) == PDIRECT_ERR_BUSY, "way %d: other memory too early", way);
        valid(b.a), valid_sparse(b.s);
    }
    forget_fails = 0;
    CHECK(sparse_reclaim(b.s, 7) == 4 && mem_reclaim(b.a, 7) == 1 && !*(uint32_t *)host_shader(va, 4), "free at last");
    OK(sparse_bind(b.s, va, K64, &other, 0)), OK(sparse_commit(b.s)), valid_sparse(b.s);
    // A range that goes: nobody gets its addresses before
    uint64_t again;
    OK(sparse_destroy(b.s, va, (PdirectFence){9})), OK(mem_retire(b.a, other, (PdirectFence){9}));
    forget_fails = 1;
    CHECK(!sparse_reclaim(b.s, 9) && !mem_reclaim(b.a, 9), "the memory of a range");
    OK(sparse_create(b.s, 4 << 20, &again));
    CHECK(again != va, "the addresses of a range");
    forget_fails = 0;
    CHECK(sparse_reclaim(b.s, 9) == 1 && mem_reclaim(b.a, 9) == 1, "free at last");
    close_both(&b, PDIRECT_OK);
}

// ---- many random things ----

typedef struct { PdirectMem m; uint64_t tag; uint32_t fence; } Block;
static void mark(const Block *b) { memcpy(b->m.cpu, &b->tag, 8), memcpy(b->m.cpu + b->m.size - 8, &b->tag, 8); }
static int marked(const Block *b) { return !memcmp(b->m.cpu, &b->tag, 8) && !memcmp(b->m.cpu + b->m.size - 8, &b->tag, 8); }
static int by_address(const void *a, const void *b) {
    const uint64_t x = ((const Block *)a)->m.gpu, y = ((const Block *)b)->m.gpu;
    return (x > y) - (x < y);
}

static void stress(uint32_t ops) {
    enum { LIVE = 2048, LEFT = 8192 };
    static const uint32_t ALIGN[] = {256, 256, 4096, 4096, 65536, 262144};
    static Block live[LIVE], left[LEFT], sorted[LIVE + LEFT];
    uint32_t count = 0, gone = 0, fence = 0xffffff00, full = 0, samples = 0;
    void *state;
    double unused = 0;
    budget = 2ull << 30;
    const uint32_t own = seed & 2 ? 256 << 10 : 0;                       // half of the seeds with mappings cut to 64 KiB
    Mem *a = open_mem(&(MemConfig){.slab_bytes = {64 << 20, 16 << 20}, .max_bytes = {64 << 20, 0}, .keep_empty_slabs = 1, .pt_cpu_budget = own ? 4096 : 1024, .max_blocks = 32768, .max_retired = LEFT, .own_bytes = own, .keep_own_bytes = seed & 4 ? 48 << 20 : 0}, &state);
    for (uint32_t op = 0; op < ops; op++) {
        const uint64_t r = rnd(), v = r >> 32;
        Block *b = &live[r % LIVE];
        if (!b->tag && (count < LIVE * 3 / 4 || r >> 12 & 1)) {
            const uint32_t kind = (uint32_t)(r >> 13 & 127), align = ALIGN[(r >> 20) % 6];
            const PdirectHeapId heap = kind < 100 && (r >> 24) % 8 == 0 ? PDIRECT_HEAP_LOW : PDIRECT_HEAP_MAIN;
            const uint64_t size = kind < 58 ? 64 + v % 4096 : kind < 103 ? 4096 + v % (128 << 10) : kind < 124 ? (128 << 10) + v % (1536 << 10) : (4 << 20) + v % (12 << 20);
            if (mem_alloc(a, heap, size, align, &b->m)) { full++; continue; }
            CHECK(!(b->m.gpu & (align - 1)) && b->m.size == size && (heap || b->m.gpu >> 32 == 2), "operation %u", op);
            b->tag = r | 1, mark(b), count++;
        } else if (b->tag) {
            CHECK(marked(b), "operation %u: marks overwritten", op);
            b->fence = fence + 1 + (uint32_t)(v % 4);
            OK(mem_retire(a, b->m, (PdirectFence){b->fence}));
            CHECK(gone < LEFT, "test");
            left[gone++] = *b, b->tag = 0, count--;
        }
        if (op % 256 == 255) {
            fence++;
            for (uint32_t i = 0; i < gone;) {        // the GPU could read these until now: they must be as they were
                if ((int32_t)(fence - left[i].fence) < 0) { i++; continue; }
                CHECK(marked(&left[i]), "operation %u: used again before its fence", op);
                left[i] = left[--gone];
            }
            mem_reclaim(a, fence);
        }
        if (op % 0x40000 == 0x3ffff) {
            uint32_t n = 0;
            for (uint32_t i = 0; i < LIVE; i++) if (live[i].tag) sorted[n++] = live[i];
            memcpy(sorted + n, left, gone * sizeof *left), n += gone;
            qsort(sorted, n, sizeof *sorted, by_address);
            for (uint32_t i = 1; i < n; i++) CHECK(sorted[i - 1].m.gpu + sorted[i - 1].m.size <= sorted[i].m.gpu, "operation %u: overlap", op);
            PdirectMemStats s;
            valid(a), mem_stats(a, PDIRECT_HEAP_COUNT_, &s);
            CHECK(s.live_allocs == count && s.retired_count == gone && (int)s.cpu_pt_units == unit_count(), "statistics");
            unused += s.held_unused_pct, samples++;
        }
    }
    for (uint32_t i = 0; i < LIVE; i++) if (live[i].tag) { CHECK(marked(&live[i]), "marks"); OK(mem_retire(a, live[i].m, (PdirectFence){fence + 4})); }
    mem_reclaim(a, fence + 4), mem_trim(a), valid(a);
    PdirectMemStats s;
    mem_stats(a, PDIRECT_HEAP_COUNT_, &s);
    CHECK(!s.mapped_bytes && !s.live_allocs && !s.retired_count && !s.free_bytes && !unit_count(), "leak");
    OK(mem_close(a)), free(state);
    printf("%u operations: %" PRIu64 " allocations, %u refused at the budget, %u system calls, %.0f of %.0f MiB used at the peak, %.1f %% held unused\n", ops, s.alloc_count, full,
           map_calls, (double)s.peak_live_bytes / 1048576, (double)s.peak_mapped_bytes / 1048576, samples ? unused / samples : 0);
}

static void sparse_stress(uint32_t ops, int few) {            // random binds against a simple model of every page
    enum { RANGES = 3, PAGES = 1024, SOURCES = 6, EACH = 256 };
    typedef struct { uint8_t state; uint8_t source; uint16_t page; uint32_t fence; } Model;      // 0 missing, 1 shown, 2 leaving
    static Model model[RANGES][PAGES];
    Both b = open_both(1ull << 30, 0);
    uint64_t va[RANGES];
    PdirectMem source[SOURCES];
    uint32_t fence = 0xfffffff0, busy = 0, bound = 0;
    for (int i = 0; i < RANGES; i++) OK(sparse_create(b.s, PAGES * (uint64_t)SPARSE_PAGE, &va[i]));
    for (uint32_t i = 0; i < SOURCES; i++) {
        OK(mem_alloc(b.a, PDIRECT_HEAP_MAIN, EACH * SPARSE_PAGE, SPARSE_PAGE, &source[i]));
        for (uint32_t p = 0; p < EACH; p++) *(uint32_t *)(void *)(source[i].cpu + p * SPARSE_PAGE) = (i + 1) << 16 | p;
    }
    const int before = unit_count();
    for (uint32_t op = 0; op < ops; op++) {
        const uint64_t r = rnd();
        const uint32_t range = (uint32_t)(r >> 8) % RANGES, n = 1 + (few && !(r >> 50 & 3) ? r >> 12 & 127 : r >> 12 & 7), at = (uint32_t)((r >> 19) % (PAGES - n));
        Model *m = &model[range][at];
        const uint64_t to = va[range] + (uint64_t)at * SPARSE_PAGE;
        if (few ? r % 7 == 0 : r & 1) {
            uint32_t s = (uint32_t)(r >> 32) % SOURCES, p = (uint32_t)(r >> 40) % (EACH - n);
            if (r & 2 && m->state) s = m->source, p = m->page < EACH - n ? m->page : EACH - n;             // often the memory that was there
            int fits = 1;
            for (uint32_t i = 0; i < n; i++) fits &= !m[i].state || (m[i].source == s && m[i].page == p + i);
            const PdirectResult got = sparse_bind(b.s, to, n * (uint64_t)SPARSE_PAGE, &source[s], p * (uint64_t)SPARSE_PAGE);
            CHECK(got == (fits ? PDIRECT_OK : PDIRECT_ERR_BUSY), "operation %u: %d", op, got);
            for (uint32_t i = 0; i < n && fits; i++) {
                if (!m[i].state) m[i].fence = fence - 1000;
                m[i].state = 1, m[i].source = (uint8_t)s, m[i].page = (uint16_t)(p + i);
            }
            busy += !fits, bound += fits ? n : 0;
        } else {
            const uint32_t after = fence + (uint32_t)(r >> 32) % 4;
            OK(sparse_unbind(b.s, to, n * (uint64_t)SPARSE_PAGE, (PdirectFence){after}));
            for (uint32_t i = 0; i < n; i++) if (m[i].state) m[i].state = 2, m[i].fence = (int32_t)(after - m[i].fence) > 0 ? after : m[i].fence;
        }
        const uint32_t page = (uint32_t)(r >> 44) % PAGES, there = model[range][page].state;     // a shader may read any page at any time
        const Model *lm = &model[range][page];
        sparse_commit(b.s);
        const uint32_t sees = *(const uint32_t *)host_shader(va[range] + (uint64_t)page * SPARSE_PAGE, 4);
        CHECK(sees == (there ? (uint32_t)(lm->source + 1) << 16 | lm->page : 0), "operation %u: shaders see %08x in page %u of range %u", op, sees, page, range);
        if (op % 32 == 31) {
            fence++;
            sparse_reclaim(b.s, fence);
            for (int i = 0; i < RANGES; i++) for (int p = 0; p < PAGES; p++) if (model[i][p].state == 2 && (int32_t)(fence - model[i][p].fence) >= 0) model[i][p].state = 0;
        }
        if (op % 4096 == 4095) {
            int units[RANGES * PAGES / 32] = {0}, sum = 0;
            for (uint32_t i = 0; i < RANGES; i++) for (uint32_t p = 0; p < PAGES; p++) {
                const uint32_t *w = host_cpu(va[i] + (uint64_t)p * SPARSE_PAGE, 4);
                CHECK(!w == !model[i][p].state && (!w || *w == ((uint32_t)(model[i][p].source + 1) << 16 | model[i][p].page)), "operation %u: page %u of range %u", op, p, i);
                units[(i * PAGES + p) / 32] |= w != NULL;
            }
            for (int i = 0; i < RANGES * PAGES / 32; i++) sum += units[i];
            CHECK(unit_count() == before + sum, "%d units, not %d", unit_count() - before, sum);
            valid_sparse(b.s);
        }
    }
    PdirectSparseStats s;
    sparse_stats(b.s, &s);
    for (int i = 0; i < RANGES; i++) OK(sparse_destroy(b.s, va[i], (PdirectFence){fence + 3}));
    for (int i = 0; i < SOURCES; i++) OK(mem_retire(b.a, source[i], (PdirectFence){fence}));
    CHECK(!mem_reclaim(b.a, fence - 1), "early");
    sparse_reclaim(b.s, fence + 3);
    CHECK(unit_count() == before && mem_reclaim(b.a, fence + 3) == SOURCES, "%d units above the start", unit_count() - before);
    close_both(&b, PDIRECT_OK);
    printf("%u operations: %u pages bound, %" PRIu64 " of them came back while leaving, %u binds had to wait, %" PRIu64 " maps, %" PRIu64 " unmaps, %" PRIu64 " commits, at most %u units, 0 at the end\n",
           ops, bound, s.returned_pages, busy, s.map_calls, s.unmap_calls, s.commits, s.peak_pt_units);
}

// ---- through the public functions ----

static PdirectDevice d;
static int stop;
static void *other_thread(void *arg) {               // allocates and retires while the main thread records and submits
    uint64_t v = (uintptr_t)arg * 7919 + 1;
    PdirectMem m[64] = {{0}};
    for (uint32_t n = 0; !__atomic_load_n(&stop, __ATOMIC_RELAXED); n++) {
        PdirectMem *x = &m[(v = v * 6364136223846793005ull + 1442695040888963407ull) >> 58];
        if (x->gpu) {
            CHECK(*(uint64_t *)(void *)x->cpu == x->gpu, "marks");
            OK(pdirect_mem_retire(&d, x, (PdirectFence){__atomic_load_n(&d.submitted, __ATOMIC_RELAXED) + 1})), x->gpu = 0;
        } else {
            OK(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, 256 + (v >> 20) % 300000, 256, x));
            *(uint64_t *)(void *)x->cpu = x->gpu;
        }
        if (n % 64 == 0) pdirect_mem_poll(&d);
    }
    for (int i = 0; i < 64; i++) if (m[i].gpu) OK(pdirect_mem_retire(&d, &m[i], (PdirectFence){d.submitted}));
    return NULL;
}
static void device(void) {
    enum { K64 = SPARSE_PAGE };
    const PdirectConfig cfg = {.flags = PDIRECT_CHECK, .frames = 2, .frame_dwords = 16384, .frame_table_bytes = 65536, .low_bytes = 4 << 20, .sparse_bytes = 1ull << 30};
    CHECK(!pdirect_open(&d, &cfg), "%s", d.error);
    const int before = unit_count();
    PdirectMem page;
    uint64_t va;
    CHECK(!pdirect_sparse_create(&d, 64 << 20, &va) && !pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, 2 * K64, K64, &page), "%s", d.error);
    pthread_t t[3];
    for (uintptr_t i = 0; i < 3; i++) pthread_create(&t[i], NULL, other_thread, (void *)(i + 1));
    PdirectFence last = {0};
    for (uint32_t n = 0; n < 2000; n++) {            // a page that the GPU fills each frame moves through the range
        PdirectFrame f;
        const uint64_t at = va + (uint64_t)(n * 37 % 1024) * K64;
        CHECK(!pdirect_sparse_bind(&d, at, K64, &page, n % 2 * K64), "%s", d.error);
        CHECK(!pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 64}, 1, &f), "%s", d.error);
        pdirect_fill(&f.chunk[0], at, 64, n);
        CHECK(!pdirect_submit(&f, 0, 0, &last) && !pdirect_sparse_unbind(&d, at, K64, last), "%s", d.error);
        CHECK(!pdirect_fence_wait(&d, last, 1000) && *(uint32_t *)(void *)(page.cpu + n % 2 * K64) == n, "frame %u", n);
        pdirect_mem_poll(&d);
    }
    __atomic_store_n(&stop, 1, __ATOMIC_RELAXED);
    for (int i = 0; i < 3; i++) pthread_join(t[i], NULL);
    PdirectFrame f;                                  // the threads retired with the fence after the last one
    CHECK(!pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 64}, 1, &f) && !pdirect_submit(&f, 0, 0, &last) && !pdirect_fence_wait(&d, last, 1000), "%s", d.error);
    CHECK(!pdirect_sparse_destroy(&d, va, last) && !pdirect_mem_retire(&d, &page, last), "%s", d.error);
    PdirectMemStats s;
    pdirect_mem_trim(&d), pdirect_mem_stats(&d, PDIRECT_HEAP_MAIN, &s);
    CHECK(s.live_allocs == 1 && !s.retired_count && unit_count() <= before, "%u live, %u retired, %d units more", s.live_allocs, s.retired_count, unit_count() - before);
    pdirect_close(&d);
    CHECK(!unit_count(), "%d units after closing", unit_count());
}
static void submits(void) {                          // one thread, so that the count means something: submitting makes no system calls
    const PdirectConfig cfg = {.frames = 2, .frame_dwords = 16384, .frame_table_bytes = 65536, .low_bytes = 4 << 20};
    CHECK(!pdirect_open(&d, &cfg), "%s", d.error);
    PdirectMem m[32] = {{0}};
    PdirectFence fence;
    for (uint32_t n = 0; n < 5000; n++) {
        PdirectFrame f;
        PdirectMem *x = &m[rnd() % 32];
        if (x->gpu) OK(pdirect_mem_retire(&d, x, (PdirectFence){d.submitted + 1})), x->gpu = 0;
        else OK(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, 4096 + rnd() % (12 << 20), 65536, x));
        CHECK(!pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 64}, 1, &f), "%s", d.error);
        if (x->gpu) pdirect_fill(&f.chunk[0], x->gpu, 64, n);
        const uint64_t calls = d.stats.kernel_calls;
        CHECK(!pdirect_submit(&f, 0, 0, &fence) && d.stats.kernel_calls == calls, "submission %u made system calls", n);
        pdirect_mem_poll(&d);
    }
    PdirectMemStats s;
    pdirect_mem_stats(&d, PDIRECT_HEAP_COUNT_, &s);
    CHECK(!s.submit_kernel_calls && d.stats.kernel_calls > 100, "%" PRIu64 " calls while submitting", s.submit_kernel_calls);
    printf("5000 submissions, %" PRIu64 " system calls between them, none inside\n", d.stats.kernel_calls);
    pdirect_close(&d);
}

// ---- a recorded trace ----

static void trace(const char *path) {
    enum { KEYS = 1 << 18, DELAY = 3 };
    static PdirectMem m[KEYS];
    FILE *f = fopen(path, "r");
    CHECK(f, "%s", path);
    void *state;
    Mem *a = open_mem(&(MemConfig){.slab_bytes = {4 << 20, 8 << 20}, .keep_empty_slabs = 1}, &state);
    PdirectMemStats s;
    uint32_t frame = 0, key, align;
    uint64_t bytes;
    double worst = 0, sum = 0;
    char line[128];
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "a %u %" SCNu64 " %u", &key, &bytes, &align) == 3) {
            CHECK(key < KEYS && !m[key].gpu, "key %u", key);
            OK(mem_alloc(a, PDIRECT_HEAP_MAIN, bytes, align, &m[key]));
        } else if (sscanf(line, "f %u", &key) == 1) {
            CHECK(key < KEYS && m[key].gpu, "key %u", key);
            OK(mem_retire(a, m[key], (PdirectFence){frame + DELAY})), m[key].gpu = 0;
        } else if (line[0] == 'F') {
            frame++, mem_reclaim(a, frame), valid(a), mem_stats(a, PDIRECT_HEAP_COUNT_, &s);
            sum += s.held_unused_pct, worst = s.held_unused_pct > worst ? s.held_unused_pct : worst;
        }
    }
    fclose(f);
    CHECK(frame, "no frames");
    printf("%u frames: %" PRIu64 " allocations, %u live in %.0f MiB, %.0f MiB mapped in %u slabs and %u mappings of one, %u units, %" PRIu64 " system calls\n", frame, s.alloc_count, s.live_allocs,
           (double)s.live_bytes / 1048576, (double)s.mapped_bytes / 1048576, s.slab_count, s.dedicated_count, s.cpu_pt_units, s.kernel_map_calls + s.kernel_unmap_calls);
    printf("held but unused: %.2f %% at worst, %.2f %% on average\n", worst, sum / frame);
    mem_close(a), free(state);
    CHECK(worst <= 5, "more than 5 %%");
}

int main(int argc, char **argv) {
    const char *what = argc > 1 ? argv[1] : "unit";
    if (argc > 3) seed ^= (uint64_t)atol(argv[2]) * 0xbf58476d1ce4e5b9ull;
    const uint32_t ops = argc > 3 ? (uint32_t)atol(argv[3]) : 100000;
    if (!strcmp(what, "unit")) ranges(), basics(), split(), split_2mib(), sparse_basics(), sparse_refused(), sparse_pieces();
    else if (!strcmp(what, "stress")) stress(ops);
    else if (!strcmp(what, "sparse")) sparse_stress(ops, argc > 2 && atol(argv[2]) % 2 == 0);
    else if (!strcmp(what, "device")) submits(), device();
    else if (!strcmp(what, "trace") && argc > 2) trace(argv[2]);
    else return fprintf(stderr, "unknown test %s\n", what), 2;
    printf("%s passed\n", what);
    return 0;
}

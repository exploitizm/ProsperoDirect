// Memory for one mapping from several pieces, for when enough is free but no piece of it is as large as was asked for.
// The caller says how to look for free memory and to take it, so that the host tests run the same code. Not thread safe: the device's lock.
#pragma once
#include <stdint.h>

#define PIECES_HANDLE (1ull << 63)                   // a handle with this bit is a list of pieces, not an address
enum { PIECES = 32768, PIECES_ONE = 1024 };          // in all, and of one mapping
typedef struct { uint64_t phys, size; uint32_t next; } Piece;   // next: index + 1
typedef struct {
    int (*look)(void *ctx, uint64_t align, uint64_t *phys, uint64_t *size);     // the largest free piece that begins at a multiple of align; 0: none
    int (*take)(void *ctx, uint64_t *phys, uint64_t size, uint64_t align);      // at *phys if that is still free, else anywhere; 0: no
    void (*give)(void *ctx, uint64_t phys, uint64_t size);
    void *ctx;
    int (*any)(void *ctx, uint64_t *phys, uint64_t size, uint64_t align);       // one piece of that size, wherever there is one; 0: none
} PiecesOps;
typedef struct { uint64_t too_large; uint32_t skip; } PiecesTried;
typedef struct { Piece at[PIECES]; uint32_t used, spare; } Pieces;

static inline void pieces_give(Pieces *l, const PiecesOps *o, uint64_t handle) {
    for (uint32_t i = (uint32_t)handle, next; i; i = next) {
        Piece *p = &l->at[i - 1];
        o->give(o->ctx, p->phys, p->size);
        next = p->next, p->next = l->spare, l->spare = i;
    }
}
static inline uint64_t pieces_at(const Pieces *l, uint64_t handle, uint64_t at) {   // the memory behind the mapping's byte `at`
    uint32_t i = (uint32_t)handle;
    while (at >= l->at[i - 1].size) at -= l->at[i - 1].size, i = l->at[i - 1].next;
    return l->at[i - 1].phys + at;
}
// size and grain: multiples of 64 KiB, grain the smallest piece. As long as there are any, pieces of `unit` and its multiples. 0: not enough.
static inline uint64_t pieces_take(Pieces *l, const PiecesOps *o, uint64_t size, uint64_t unit, uint64_t grain) {
    uint32_t first = 0, *link = &first, n = 0, misses = 0;
    for (uint64_t left = size, align = unit; left;) {
        if (left < align) align = grain;
        uint64_t phys = 0, got = 0;
        const int found = o->look(o->ctx, align, &phys, &got) && got >= align;
        if (!found && align > grain) { align = grain; continue; }
        const uint32_t i = l->spare ? l->spare : l->used < PIECES ? l->used + 1 : 0;
        if (!found || !i || n == PIECES_ONE) break;
        got = got < left ? got / align * align : left;
        if (!o->take(o->ctx, &phys, got, align)) {                       // somebody else was faster
            if (++misses > 16) break;
            continue;
        }
        if (l->spare) l->spare = l->at[i - 1].next;
        else l->used++;
        l->at[i - 1] = (Piece){phys, got, 0};
        *link = i, link = &l->at[i - 1].next, n++, left -= got;
        if (!left) return PIECES_HANDLE | first;
    }
    pieces_give(l, o, PIECES_HANDLE | first);
    return 0;
}
// In one piece if there is one, else in several, if it need not be whole. *phys: an address or a handle. 0: not enough.
// After hours the free memory is in small pieces, and a request for a large one fails at once with a gigabyte free. That answer takes
// longer than all the rest, so for a while after one, requests of that size are not tried whole.
static inline int pieces_get(Pieces *l, const PiecesOps *o, PiecesTried *t, uint64_t size, int whole, uint64_t unit, uint64_t grain, uint64_t *phys) {
    const int split = !whole && size > grain;
    if (split && t->skip && size >= t->too_large) t->skip--;
    else {
        if (o->any(o->ctx, phys, size, size < unit ? grain : unit) || (size == unit && !whole && o->any(o->ctx, phys, size, grain))) return 1;
        if (split) t->too_large = size, t->skip = 256;
    }
    return split && (*phys = pieces_take(l, o, size, unit, grain)) != 0;
}

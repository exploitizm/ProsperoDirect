// memcpy, memset, memmove and memcmp for code full of small copies: a title without a C library needs them, and in one that has
// its own they can stay inside this library (recording makes many small copies: docs/hardware-findings.md).
// Build with -fno-builtin, or a loop here becomes a call to itself.
#include <stddef.h>
#include <stdint.h>

// Sizes up to 32 overlap two moves; up to 1 KiB goes in vectors; beyond that the chip's own string moves are as good as any.
typedef uint8_t V32 __attribute__((vector_size(32), aligned(1), may_alias));
typedef uint8_t V16 __attribute__((vector_size(16), aligned(1), may_alias));
typedef uint64_t U64 __attribute__((aligned(1), may_alias));
typedef uint32_t U32 __attribute__((aligned(1), may_alias));
typedef uint16_t U16 __attribute__((aligned(1), may_alias));
#define AT(T, p, o) (*(T *)((uint8_t *)(p) + (o)))
#define FROM(T, p, o) (*(const T *)((const uint8_t *)(p) + (o)))
void *memcpy(void *d, const void *s, size_t n) {
    if (n >= 32) {
        if (n > 1024) {
            void *to = d;
            __asm__ volatile("rep movsb" : "+D"(to), "+S"(s), "+c"(n)::"memory");
            return d;
        }
        const V32 end = FROM(V32, s, n - 32);
        for (size_t i = 0; i + 32 < n; i += 32) AT(V32, d, i) = FROM(V32, s, i);
        AT(V32, d, n - 32) = end;
    } else if (n >= 16) { const V16 a = FROM(V16, s, 0), b = FROM(V16, s, n - 16); AT(V16, d, 0) = a, AT(V16, d, n - 16) = b; }
    else if (n >= 8) { const uint64_t a = FROM(U64, s, 0), b = FROM(U64, s, n - 8); AT(U64, d, 0) = a, AT(U64, d, n - 8) = b; }
    else if (n >= 4) { const uint32_t a = FROM(U32, s, 0), b = FROM(U32, s, n - 4); AT(U32, d, 0) = a, AT(U32, d, n - 4) = b; }
    else if (n >= 2) { const uint16_t a = FROM(U16, s, 0), b = FROM(U16, s, n - 2); AT(U16, d, 0) = a, AT(U16, d, n - 2) = b; }
    else if (n) *(uint8_t *)d = *(const uint8_t *)s;
    return d;
}
void *memset(void *d, int c, size_t n) {
    const uint64_t v = (uint8_t)c * 0x0101010101010101ull;
    if (n >= 32) {
        if (n > 1024) {
            void *to = d;
            __asm__ volatile("rep stosb" : "+D"(to), "+c"(n) : "a"(c) : "memory");
            return d;
        }
        typedef uint64_t W __attribute__((vector_size(32), aligned(1), may_alias));
        const W w = {v, v, v, v};
        for (size_t i = 0; i + 32 < n; i += 32) AT(W, d, i) = w;
        AT(W, d, n - 32) = w;
    } else if (n >= 16) AT(U64, d, 0) = v, AT(U64, d, 8) = v, AT(U64, d, n - 16) = v, AT(U64, d, n - 8) = v;
    else if (n >= 8) AT(U64, d, 0) = v, AT(U64, d, n - 8) = v;
    else if (n >= 4) AT(U32, d, 0) = (uint32_t)v, AT(U32, d, n - 4) = (uint32_t)v;
    else if (n >= 2) AT(U16, d, 0) = (uint16_t)v, AT(U16, d, n - 2) = (uint16_t)v;
    else if (n) *(uint8_t *)d = (uint8_t)c;
    return d;
}
void *memmove(void *d, const void *s, size_t n) {
    uint8_t *a = d;
    const uint8_t *b = s;
    if (a + n <= b || a >= b + n) return memcpy(d, s, n);
    if (a <= b) {
        size_t i = 0;
        for (; i + 8 <= n; i += 8) { const uint64_t v = FROM(U64, b, i); AT(U64, a, i) = v; }
        for (; i < n; i++) *(volatile uint8_t *)(a + i) = b[i];
        return d;
    }
    for (; n >= 8; n -= 8) { const uint64_t v = FROM(U64, b, n - 8); AT(U64, a, n - 8) = v; }
    while (n) n--, *(volatile uint8_t *)(a + n) = b[n];
    return d;
}
int memcmp(const void *a, const void *b, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint64_t x = FROM(U64, a, i), y = FROM(U64, b, i);
        if (x != y) { const uint64_t p = __builtin_bswap64(x), q = __builtin_bswap64(y); return p < q ? -1 : 1; }
    }
    for (; i < n; i++) if (FROM(uint8_t, a, i) != FROM(uint8_t, b, i)) return FROM(uint8_t, a, i) - FROM(uint8_t, b, i);
    return 0;
}

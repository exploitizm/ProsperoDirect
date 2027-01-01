// Start-up code and the few C library functions a title here needs, so that it links no foreign runtime.
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

_Noreturn void _exit(int code);
int title_main(void);
int sceKernelAllocateDirectMemory(int64_t start, int64_t end, size_t size, size_t align, int type, int64_t *phys);
int sceKernelMapDirectMemory(void **va, size_t size, int prot, int flags, int64_t phys, size_t align);
size_t sceKernelGetDirectMemorySize(void);
uint64_t sceKernelGetTscFrequency(void);

// The loader calls this with the relocations done. params: argc, then argv; not needed.
__attribute__((force_align_arg_pointer, used)) void _start(void *params, void (*teardown)(void)) {
    (void)params, (void)teardown;
    _exit(title_main());
}

size_t strlen(const char *s) {
    size_t n = 0;
    while (((const volatile char *)s)[n]) n++;
    return n;
}
int strncmp(const char *a, const char *b, size_t n) {
    for (; n; n--, a++, b++) if (*a != *b || !*a) return (uint8_t)*a - (uint8_t)*b;
    return 0;
}
int strcmp(const char *a, const char *b) { return strncmp(a, b, SIZE_MAX); }

float sqrtf(float x) {
    __asm__("sqrtss %0, %0" : "+x"(x));
    return x;
}
float sinf(float x) {                               // to about 1e-6, for |x| up to some thousands of turns
    double t = (double)x * 0.15915494309189535;     // turns
    t -= (double)(long long)(t + (t < 0 ? -0.5 : 0.5));
    if (t > 0.25) t = 0.5 - t;
    if (t < -0.25) t = -0.5 - t;
    double r = t * 6.283185307179586, q = r * r;
    return (float)(r * (1 + q * (-1.0 / 6 + q * (1.0 / 120 + q * (-1.0 / 5040 + q * (1.0 / 362880 - q / 39916800))))));
}
float cosf(float x) { return sinf(x + 1.57079632679f); }

int vsnprintf(char *out, size_t cap, const char *f, va_list ap) {   // %[-0][width][.prec][l|ll|z] d u x p c s f %
    size_t n = 0;
#define PUT(c) do { char c_ = (c); if (n + 1 < cap) out[n] = c_; n++; } while (0)
    for (; *f; f++) {
        if (*f != '%') { PUT(*f); continue; }
        int left = 0, zero = 0, width = 0, prec = -1, lng = 0, neg = 0;
        for (f++; *f == '-' || *f == '0'; f++) *f == '-' ? (left = 1) : (zero = 1);
        for (; *f >= '0' && *f <= '9'; f++) width = width * 10 + *f - '0';
        if (*f == '.') for (prec = 0, f++; *f >= '0' && *f <= '9'; f++) prec = prec * 10 + *f - '0';
        for (; *f == 'l' || *f == 'z'; f++) lng = 1;
        char tmp[48];
        const char *s = tmp;
        size_t len = 0;
        uint64_t v = 0;
        unsigned base = 10;
        switch (*f) {
        case 'c': tmp[0] = (char)va_arg(ap, int), len = 1; break;
        case 's':
            s = va_arg(ap, const char *);
            if (!s) s = "(null)";
            while ((prec < 0 || len < (size_t)prec) && s[len]) len++;
            break;
        case 'f': {
            double d = va_arg(ap, double);
            if (prec < 0) prec = 6;
            if (prec > 9) prec = 9;
            uint64_t p = 1;
            for (int i = 0; i < prec; i++) p *= 10;
            neg = d < 0;
            if (neg) d = -d;
            if (!(d < 1e9)) { s = "big", len = 3, neg = 0; break; }
            v = (uint64_t)(d * (double)p + 0.5);
            char *e = tmp + sizeof tmp;
            for (int i = 0; i < prec; i++) *--e = (char)('0' + v % 10), v /= 10;
            if (prec) *--e = '.';
            do *--e = (char)('0' + v % 10), v /= 10; while (v);
            if (neg) *--e = '-';
            s = e, len = (size_t)(tmp + sizeof tmp - e);
            break;
        }
        case 'd': case 'u': case 'x': case 'p': {
            if (*f == 'd') {
                int64_t i = lng ? va_arg(ap, long long) : va_arg(ap, int);
                neg = i < 0, v = neg ? 0 - (uint64_t)i : (uint64_t)i;
            } else {
                v = lng || *f == 'p' ? va_arg(ap, unsigned long long) : va_arg(ap, unsigned);
                base = *f == 'u' ? 10 : 16;
            }
            char *e = tmp + sizeof tmp;
            do *--e = "0123456789abcdef"[v % base], v /= base; while (v);
            if (zero && !left) while (tmp + sizeof tmp - e < width - neg && e > tmp + 1) *--e = '0';
            if (neg) *--e = '-';
            s = e, len = (size_t)(tmp + sizeof tmp - e);
            break;
        }
        case '%': tmp[0] = '%', len = 1; break;
        default: tmp[0] = '?', len = 1;
        }
        int pad = width - (int)len;
        if (!left) for (; pad > 0; pad--) PUT(' ');
        for (size_t i = 0; i < len; i++) PUT(s[i]);
        for (; pad > 0; pad--) PUT(' ');
        if (!*f) break;
    }
    if (cap) out[n < cap ? n : cap - 1] = 0;
    return (int)n;
#undef PUT
}
int snprintf(char *out, size_t cap, const char *f, ...) {
    va_list ap;
    va_start(ap, f);
    int n = vsnprintf(out, cap, f, ap);
    va_end(ap);
    return n;
}

float fabsf(float x) { return x < 0 ? -x : x; }
float fminf(float a, float b) { return a < b ? a : b; }
float fmaxf(float a, float b) { return a > b ? a : b; }
float ceilf(float x) {
    int64_t i = (int64_t)x;
    return (float)i < x ? (float)(i + 1) : (float)i;
}
int abs(int x) { return x < 0 ? -x : x; }

int clock_gettime(clockid_t id, struct timespec *ts) {
    (void)id;
    static uint64_t hz;
    if (!hz) hz = sceKernelGetTscFrequency();
    uint64_t ticks = __builtin_ia32_rdtsc();
    uint64_t sec = hz ? ticks / hz : 0;
    uint64_t rem = hz ? ticks % hz : 0;
    ts->tv_sec = (int64_t)sec;
    ts->tv_nsec = (int64_t)(hz ? (rem * 1000000000ull) / hz : 0);
    return 0;
}

// Coalescing CPU heap backed by direct memory mapped at 0x20_0000_0000 (between low 0x2 and main 0x40).
typedef struct HeapBlk {
    size_t size;
    uint64_t free;
    struct HeapBlk *next, *prev;
} HeapBlk;
_Static_assert(sizeof(HeapBlk) == 32, "16-byte alignment for payload");

static uint32_t heap_lock;
static HeapBlk *heap_head;
static uint64_t heap_next_va = 0x2000000000ull;

static void heap_acquire(void) { while (__atomic_exchange_n(&heap_lock, 1u, __ATOMIC_ACQUIRE)) __builtin_ia32_pause(); }
static void heap_release(void) { __atomic_store_n(&heap_lock, 0u, __ATOMIC_RELEASE); }

static HeapBlk *heap_grow(size_t need) {
    const size_t min_chunk = 32u << 20;
    size_t sz = (need + sizeof(HeapBlk) + (2u << 20) - 1) & ~((size_t)(2u << 20) - 1);
    if (sz < min_chunk) sz = min_chunk;
    int64_t phys = 0;
    if (sceKernelAllocateDirectMemory(0, (int64_t)sceKernelGetDirectMemorySize(), sz, 2u << 20, 12, &phys)) return NULL;
    void *va = (void *)(uintptr_t)heap_next_va;
    if (sceKernelMapDirectMemory(&va, sz, 0x33, 0x10, phys, 2u << 20)) return NULL;
    heap_next_va += sz;
    HeapBlk *b = (HeapBlk *)va;
    b->size = sz - sizeof(HeapBlk);
    b->free = 1;
    b->next = heap_head;
    b->prev = NULL;
    if (heap_head) heap_head->prev = b;
    heap_head = b;
    return b;
}

void *malloc(size_t size) {
    if (!size) size = 16;
    size = (size + 15u) & ~(size_t)15u;
    heap_acquire();
    HeapBlk *b = heap_head;
    while (b && (!b->free || b->size < size)) b = b->next;
    if (!b) b = heap_grow(size);
    if (!b) { heap_release(); return NULL; }
    if (b->size >= size + sizeof(HeapBlk) + 32) {
        HeapBlk *rem = (HeapBlk *)((uint8_t *)(b + 1) + size);
        rem->size = b->size - size - sizeof(HeapBlk);
        rem->free = 1;
        rem->next = b->next;
        rem->prev = b;
        if (b->next) b->next->prev = rem;
        b->next = rem;
        b->size = size;
    }
    b->free = 0;
    heap_release();
    return b + 1;
}

void *calloc(size_t n, size_t sz) {
    if (n && sz > SIZE_MAX / n) return NULL;
    size_t total = n * sz;
    void *p = malloc(total);
    if (p) memset(p, 0, total);
    return p;
}

void free(void *p) {
    if (!p) return;
    heap_acquire();
    HeapBlk *b = ((HeapBlk *)p) - 1;
    b->free = 1;
    // Coalesce with physically contiguous neighbors only
    if (b->next && b->next->free && (uint8_t *)(b + 1) + b->size == (uint8_t *)b->next) {
        b->size += sizeof(HeapBlk) + b->next->size;
        b->next = b->next->next;
        if (b->next) b->next->prev = b;
    }
    if (b->prev && b->prev->free && (uint8_t *)(b->prev + 1) + b->prev->size == (uint8_t *)b) {
        b->prev->size += sizeof(HeapBlk) + b->size;
        b->prev->next = b->next;
        if (b->next) b->next->prev = b->prev;
    }
    heap_release();
}

void *realloc(void *p, size_t size) {
    if (!p) return malloc(size);
    if (!size) { free(p); return NULL; }
    HeapBlk *b = ((HeapBlk *)p) - 1;
    if (b->size >= size) return p;
    void *q = malloc(size);
    if (!q) return NULL;
    memcpy(q, p, b->size);
    free(p);
    return q;
}

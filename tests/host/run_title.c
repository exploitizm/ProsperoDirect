// Runs the console title's linked image (build/ps5/work/llvm-pie.elf) on Linux: loads its segments, applies its
// relocations, binds each import to a stand-in, and lets the software GPU execute what it submits. This tests the start-up
// code, the mini C library and src/platform/ps5.c, which nothing else on a PC can.   run_title IMAGE "steps"
#define _GNU_SOURCE
#include <elf.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../../src/platform/host.h"
#include "../../src/platform/platform.h"

static const char *steps;
static int submits, suspends;
#define SYSV(ret) static ret
static void *ptr_mutex(void **m) {                       // FreeBSD's mutex is a pointer that starts as NULL
    if (!__atomic_load_n(m, __ATOMIC_ACQUIRE)) {
        pthread_mutex_t *n = malloc(sizeof *n);
        void *zero = NULL;
        pthread_mutex_init(n, NULL);
        if (!__atomic_compare_exchange_n(m, &zero, n, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) free(n);
    }
    return *m;
}
static void *ptr_cond(void **c) {
    if (!__atomic_load_n(c, __ATOMIC_ACQUIRE)) {
        pthread_cond_t *n = malloc(sizeof *n);
        void *zero = NULL;
        pthread_cond_init(n, NULL);
        if (!__atomic_compare_exchange_n(c, &zero, n, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) free(n);
    }
    return *c;
}
SYSV(int) x_lock(void **m) { return pthread_mutex_lock(ptr_mutex(m)); }
SYSV(int) x_unlock(void **m) { return pthread_mutex_unlock(ptr_mutex(m)); }
SYSV(int) x_wait(void **c, void **m) { return pthread_cond_wait(ptr_cond(c), ptr_mutex(m)); }
SYSV(int) x_signal(void **c) { return pthread_cond_signal(ptr_cond(c)); }
SYSV(int) x_create(void **t, const void *a, void *(*fn)(void *), void *arg) { (void)a; return pthread_create((pthread_t *)t, NULL, fn, arg); }
SYSV(int) x_join(void *t, void **r) { return pthread_join((pthread_t)t, r); }

SYSV(int) x_alloc(int64_t s, int64_t e, size_t n, size_t al, int type, int64_t *phys) {
    if (s || !e || !n || n % 0x4000 || al % 0x4000 || type != 12) return (int)0x80020016;
    *phys = (int64_t)host_phys_take(n);
    return *phys ? 0 : (int)0x8002000c;
}
SYSV(int) x_release(int64_t p, size_t n) { return p <= 0 || !n ? (int)0x80020016 : (host_phys_give((uint64_t)p, n), 0); }
static int in_aperture(uint64_t va, size_t n) { return va >= PLAT_SPARSE_BASE && va - PLAT_SPARSE_BASE + n <= PLAT_SPARSE_BYTES; }
SYSV(int) x_map(void **va, size_t n, int prot, int flags, int64_t phys, size_t al) {
    static uint64_t low = 0x200000000ull;
    if (prot != 0x33 || phys <= 0 || (*va && flags != 0x10) || (!*va && flags)) return (int)0x80020016;
    uint64_t at = *va ? (uint64_t)*va : low;
    if (in_aperture(at, n)) return at % 0x10000 || n % 0x10000 || !host_show(*va, (uint64_t)phys, n) ? (int)0x80020016 : (host_sparse_mark(at, n, 1, (uint64_t)phys), 0);
    if (!*va) low = (at + n + al - 1) & ~(uint64_t)(al - 1);
    void *p = mmap((void *)at, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED || !host_show(p, (uint64_t)phys, n) || !host_map_at(p, at, n)) return (int)0x8002000c;
    *va = p;
    return 0;
}
SYSV(int) x_unmap(void *va, size_t n) {
    if (in_aperture((uint64_t)va, n)) host_sparse_mark((uint64_t)va, n, 0, 0);
    else host_unmap_at((uint64_t)va);
    return munmap(va, n);
}
SYSV(int) x_reserve(void **va, size_t n, int flags, size_t al) {
    if (!*va || (flags && flags != 0x10) || !in_aperture((uint64_t)*va, n) || (uint64_t)*va % al) return (int)0x80020016;
    return mmap(*va, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0) == *va ? 0 : (int)0x8002000c;
}
SYSV(int) x_aperture(int id, void *va, size_t n) {
    static int set;
    if (id || (uint64_t)va != PLAT_SPARSE_BASE || n != PLAT_SPARSE_BYTES || set++) return (int)0x80020016;
    host_sparse_at(va);
    return 0;
}
SYSV(int) x_avail(int64_t s, int64_t e, size_t al, int64_t *phys, size_t *n) {   // a piece that is free, not the largest
    const size_t piece = 64u << 20;
    if (s || !e || !al || !(*phys = (int64_t)host_phys_take(piece))) return (int)0x8002000c;
    return host_phys_give((uint64_t)*phys, piece), *n = piece, 0;
}
SYSV(size_t) x_dmem(void) { return 12408ull << 20; }
SYSV(int) x_pages(int *a, int *b, int *c, int *d) { int u, v; plat_page_units(&u, &v); *a = *c = 16384, *b = 16000 - u, *d = 16100 - v; return 0; }
SYSV(uint64_t) x_hz(void) {
    static uint64_t hz;
    if (!hz) {
        uint64_t t = plat_now_ns(), c = __builtin_ia32_rdtsc();
        usleep(50000);
        hz = (uint64_t)((double)(__builtin_ia32_rdtsc() - c) * 1e9 / (double)(plat_now_ns() - t));
    }
    return hz;
}
SYSV(int) x_sleep(unsigned us) { return usleep(us); }
SYSV(int) x_open(const char *path, int flags, int mode) {
    if (flags == 0x601) return strcmp(path, "/data/pagc/log.txt") || mode != 0666 ? -1 : 100;
    return strcmp(path, "/data/pagc/steps.txt") ? -1 : 101;
}
SYSV(int64_t) x_read(int fd, void *p, size_t n) { return fd != 101 || strlen(steps) > n ? -1 : (memcpy(p, steps, strlen(steps)), (int64_t)strlen(steps)); }
SYSV(int64_t) x_write(int fd, const void *p, size_t n) { return fd != 100 ? -1 : (int64_t)fwrite(p, 1, n, stdout); }
SYSV(int) x_ok(void) { return 0; }
SYSV(int) x_agc_init(uint64_t a, uint64_t b) { return a != 8 && b != 8 ? (int)0x8a6c0004 : 0; }
SYSV(int) x_suspend(void) { __atomic_add_fetch(&suspends, 1, __ATOMIC_RELAXED); return 0; }
SYSV(int) x_submit(const struct { uint64_t words; uint32_t n; uint8_t flag, pad[3]; } *d) {
    char err[200] = "";
    if (d->flag || !plat_submit(&(PdirectMem){(void *)d->words, d->words, d->n * 4ull}, d->n, err, sizeof err)) {
        fprintf(stderr, "software GPU: %s\n", err);
        exit(3);
    }
    submits++;
    return 0;
}
SYSV(int) x_submit_acb(uint32_t queue, const void *d) { return queue < 0x20 || queue > 0x57 ? (int)0x80020016 : x_submit(d); }
typedef struct { uint32_t *bottom, *top, *up, *down; void *full, *user; uint32_t reserved, pad; } Writer;
SYSV(void *) x_flip(Writer *w, int video, int buffer, int mode, int64_t arg) {
    if (video != 1 || mode != 1 || w->down - w->up < PLAT_FLIP_DWORDS || !w->full) return NULL;
    uint32_t *at = w->up;
    plat_display_flip_packet(at, buffer, arg);
    w->up += PLAT_FLIP_DWORDS;
    return at;
}
SYSV(int) x_video_open(int a, int b, int c, const void *p) {
    static int opened;
    return a != 0xff || b || c || p || opened++ ? (int)0x80290009 : 1;
}
SYSV(int) x_register(int v, int set, int first, const void *b, int n, const void *attr, int cat, const void *opt) {
    if (v != 1 || set || first || n != 3 || !attr || cat || opt) return (int)0x80290013;
    for (int i = 0; i < n; i++) if (((const uint64_t *)b)[i * 4] & 0x1fffff) return (int)0x80290002;
    return 0;
}
SYSV(int) x_status(int v, uint64_t s[16]) { int64_t n = plat_display_shown(); memset(s, 0, 128); s[3] = (uint64_t)(n < 0 ? 0 : n); return v != 1; }
_Noreturn static void x_exit(int code) {
    printf("exit %d, %d submissions, %d suspend points\n", code, submits, suspends);
    fflush(stdout);
    _exit(code);
}

static const struct { const char *name; void *fn; } IMPORTS[] = {
    {"_exit", (void *)x_exit}, {"pthread_create", (void *)x_create}, {"pthread_join", (void *)x_join}, {"pthread_mutex_lock", (void *)x_lock},
    {"pthread_mutex_unlock", (void *)x_unlock}, {"pthread_cond_wait", (void *)x_wait}, {"pthread_cond_signal", (void *)x_signal},
    {"sceKernelAllocateDirectMemory", (void *)x_alloc}, {"sceKernelReleaseDirectMemory", (void *)x_release}, {"sceKernelMapDirectMemory", (void *)x_map},
    {"sceKernelMunmap", (void *)x_unmap}, {"sceKernelReserveVirtualRange", (void *)x_reserve}, {"sceKernelSetPrtAperture", (void *)x_aperture}, {"sceKernelGetDirectMemorySize", (void *)x_dmem}, {"sceKernelAvailableDirectMemorySize", (void *)x_avail}, {"sceKernelGetPageTableStats", (void *)x_pages},
    {"sceKernelGetTscFrequency", (void *)x_hz}, {"sceKernelUsleep", (void *)x_sleep}, {"sceKernelOpen", (void *)x_open}, {"sceKernelRead", (void *)x_read},
    {"sceKernelWrite", (void *)x_write}, {"sceKernelClose", (void *)x_ok}, {"sceKernelMkdir", (void *)x_ok}, {"sceKernelDebugOutText", (void *)x_ok},
    {"sceAgcInit", (void *)x_agc_init}, {"sceAgcSuspendPoint", (void *)x_suspend}, {"sceAgcDcbSetFlip", (void *)x_flip}, {"sceAgcDriverSubmitDcb", (void *)x_submit}, {"sceAgcDriverSubmitAcb", (void *)x_submit_acb},
    {"sceVideoOutOpen", (void *)x_video_open}, {"sceVideoOutSetFlipRate", (void *)x_ok}, {"sceVideoOutSetBufferAttribute2", (void *)x_ok},
    {"sceVideoOutRegisterBuffers2", (void *)x_register}, {"sceVideoOutGetFlipStatus", (void *)x_status}, {"sceSystemServiceHideSplashScreen", (void *)x_ok},
};

int main(int argc, char **argv) {
    if (argc != 3) return fprintf(stderr, "usage: run_title IMAGE STEPS\n"), 2;
    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) return perror(argv[1]), 1;
    const uint8_t *e = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    steps = argv[2];
    const Elf64_Ehdr *h = (const void *)e;
    const Elf64_Phdr *ph = (const void *)(e + h->e_phoff);
    uint8_t *base = mmap(NULL, 64u << 20, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    char err[8];
    if (base == MAP_FAILED || !plat_open(err, sizeof err)) return 1;
    const Elf64_Dyn *dyn = NULL;
    for (int i = 0; i < h->e_phnum; i++) {
        if (ph[i].p_type == PT_LOAD) memcpy(base + ph[i].p_vaddr, e + ph[i].p_offset, ph[i].p_filesz);
        if (ph[i].p_type == PT_DYNAMIC) dyn = (const void *)(base + ph[i].p_vaddr);
    }
    uint64_t tag[64] = {0};
    for (; dyn && dyn->d_tag; dyn++) if (dyn->d_tag < 64) tag[dyn->d_tag] = dyn->d_un.d_val;
    const Elf64_Sym *sym = (const void *)(base + tag[DT_SYMTAB]);
    for (int k = 0; k < 2; k++) {
        const Elf64_Rela *r = (const void *)(base + tag[k ? DT_JMPREL : DT_RELA]);
        for (size_t i = 0, n = tag[k ? DT_PLTRELSZ : DT_RELASZ] / sizeof *r; i < n; i++, r++) {
            uint64_t v = 0;
            if (ELF64_R_TYPE(r->r_info) == R_X86_64_RELATIVE) v = (uint64_t)base + (uint64_t)r->r_addend;
            else {
                const char *name = (const char *)base + tag[DT_STRTAB] + sym[ELF64_R_SYM(r->r_info)].st_name;
                for (size_t j = 0; j < sizeof IMPORTS / sizeof *IMPORTS; j++) if (!strcmp(IMPORTS[j].name, name)) v = (uint64_t)IMPORTS[j].fn;
                if (!v) return fprintf(stderr, "no stand-in for %s\n", name), 1;
            }
            memcpy(base + r->r_offset, &v, 8);
        }
    }
    ((void (*)(void *, void (*)(void)))(void *)(base + h->e_entry))(NULL, NULL);
    return 1;
}

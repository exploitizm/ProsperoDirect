// L0 for tests on a PC: memory at made-up GPU addresses, and submissions executed at once by the software GPU.
#define _GNU_SOURCE
#include "host.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "../mem/va.h"
#include "../pm4/pm4.h"
#include "../pm4/regs.h"
#include "host_gpu.h"
#include "platform.h"

HostGpu host_gpu;
static int64_t shown;
static const uint32_t FLIP_MAGIC = 0x50494c46;       // "FLIP": the fake flip packet is a NOP that carries it

// ---- memory: "physical" memory is one sparse file, so that it can appear at several addresses, as on the console ----
enum { MAPS = 8192, UNIT = 2 << 20, PAGE = 64 << 10, PHYS_FIRST = 16 << 20 };
static PdirectMem maps[MAPS];
static uint32_t maps_used, last_hit;                 // no map at or after maps_used
static int units, sparse_units;                      // page-table units: 2 MiB of addresses each
static uint64_t phys_bits[6204 / 64 + 1], va_bits[2][131072 / 64];
static VaRange phys_free = {.base = PHYS_FIRST, .units = 6204, .bits = phys_bits};       // 12408 MiB, as a title has
static VaRange windows[2] = {{.base = 0x4000000000ull, .units = 131072, .bits = va_bits[0]}, {.base = 0x200000000ull, .units = 2048, .bits = va_bits[1]}};
static uint8_t *sparse;                              // where the aperture is here
static uint64_t sparse_there[PLAT_SPARSE_BYTES / PAGE / 64];
static uint32_t sparse_phys[PLAT_SPARSE_BYTES / PAGE];
static struct { uint32_t age, phys; } known[PLAT_SPARSE_BYTES / PAGE];                    // what shaders remember of each page; phys 0: missing
static uint32_t age = 1;                             // what is older than this is forgotten

static int phys_file(void) {
    static int fd = -1;
    if (fd < 0 && ((fd = memfd_create("phys", 0)) < 0 || ftruncate(fd, PHYS_FIRST + 12408ll * 1048576))) abort();
    return fd;
}
uint64_t host_phys_take(uint64_t size) { return va_take(&phys_free, size); }
void host_phys_give(uint64_t phys, uint64_t size) {
    __atomic_add_fetch(&age, 1, __ATOMIC_RELAXED);   // as measured (docs/hardware-findings.md): this, and nothing else, makes the GPU forget
    size = (size + UNIT - 1) / UNIT * UNIT;
    if (fallocate(phys_file(), FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)phys, (off_t)size)) abort();
    va_give(&phys_free, phys, size);
}
void *host_show(void *at, uint64_t phys, uint64_t size) {
    void *p = mmap(at, size, PROT_READ | PROT_WRITE, MAP_SHARED | (at ? MAP_FIXED : 0), phys_file(), (off_t)phys);
    return p == MAP_FAILED ? NULL : p;
}

static int sparse_missing(uint64_t gpu, uint64_t size) {   // 0: all there, 1: some or all pages are not
    for (uint64_t p = (gpu - PLAT_SPARSE_BASE) / PAGE; p <= (gpu - PLAT_SPARSE_BASE + size - !!size) / PAGE; p++)
        if (!(sparse_there[p / 64] >> p % 64 & 1)) return 1;
    return 0;
}
static int in_sparse(uint64_t gpu, uint64_t size) {
    return sparse && gpu >= PLAT_SPARSE_BASE && gpu - PLAT_SPARSE_BASE < PLAT_SPARSE_BYTES && size <= PLAT_SPARSE_BYTES - (gpu - PLAT_SPARSE_BASE);
}
void host_sparse_at(void *cpu) { sparse = cpu; }
void host_sparse_mark(uint64_t va, uint64_t size, int there, uint64_t phys) {
    for (uint64_t p = (va - PLAT_SPARSE_BASE) / PAGE, end = p + size / PAGE; p < end; p++) {
        const uint64_t first = p / 32 * 32, unit = sparse_there[first / 64] >> first % 64 & 0xffffffff;
        sparse_there[p / 64] = (sparse_there[p / 64] & ~(1ull << p % 64)) | (uint64_t)!!there << p % 64;
        sparse_phys[p] = there ? (uint32_t)(phys / PAGE + p - (va - PLAT_SPARSE_BASE) / PAGE) : 0;
        sparse_units += !!(sparse_there[first / 64] >> first % 64 & 0xffffffff) - !!unit;
    }
}
void *host_shader(uint64_t gpu, uint64_t size) {
    static _Thread_local uint8_t nothing[1024];
    static uint8_t *all;
    if (!in_sparse(gpu, size)) return host_cpu(gpu, size);
    const uint64_t p = (gpu - PLAT_SPARSE_BASE) / PAGE, at = (gpu - PLAT_SPARSE_BASE) % PAGE;
    if (size > sizeof nothing || size > PAGE - at) return NULL;
    if (known[p].age != age) known[p].age = age, known[p].phys = sparse_phys[p];
    if (!known[p].phys) return memset(nothing, 0, sizeof nothing);
    if (!all && !(all = host_show(NULL, 0, PHYS_FIRST + 12408ull * 1048576))) abort();
    return all + (uint64_t)known[p].phys * PAGE + at;
}

static int holds(uint32_t i, uint64_t gpu, uint64_t size) {
    const PdirectMem *m = &maps[i];
    return m->cpu && gpu >= m->gpu && gpu - m->gpu <= m->size && size <= m->size - (gpu - m->gpu);
}
void *host_cpu(uint64_t gpu, uint64_t size) {
    if (in_sparse(gpu, size)) return sparse_missing(gpu, size) ? NULL : sparse + (gpu - PLAT_SPARSE_BASE);
    if (holds(last_hit, gpu, size)) return maps[last_hit].cpu + (gpu - maps[last_hit].gpu);
    for (uint32_t i = 0; i < maps_used; i++)
        if (holds(i, gpu, size)) return last_hit = i, maps[i].cpu + (gpu - maps[i].gpu);
    return NULL;
}
int host_map_at(void *cpu, uint64_t gpu, uint64_t size) {
    uint32_t i = 0;
    while (i < MAPS && maps[i].cpu) i++;
    if (i == MAPS) return 0;
    maps[i] = (PdirectMem){cpu, gpu, size}, units += (int)((size + UNIT - 1) / UNIT);
    if (i >= maps_used) maps_used = i + 1;
    return 1;
}
void host_unmap_at(uint64_t gpu) {
    for (uint32_t i = 0; i < maps_used; i++)
        if (maps[i].cpu && maps[i].gpu == gpu) units -= (int)((maps[i].size + UNIT - 1) / UNIT), memset(&maps[i], 0, sizeof maps[i]);
}
int plat_page_units(int *cpu_used, int *gpu_used) { return *cpu_used = *gpu_used = units + sparse_units, 1; }

int plat_open(char *err, size_t errn) {
    (void)err, (void)errn;
    shown = -1;
    return 1;
}
void plat_close(void) {}
uint32_t plat_split;                                                 // no effect here: tests/host/test_mem.c tests the pieces
uint32_t host_refuse, host_refused;                                  // tests: the system has no memory left; how often it said so
int plat_map(uint64_t size, int low, PdirectMem *out, uint64_t *phys) {
    if (host_refuse) return host_refused++, 0;
    const uint64_t room = (size + UNIT - 1) / UNIT * UNIT;
    if (!size || size % 65536 || !(*phys = host_phys_take(size))) return 0;
    const uint64_t gpu = va_take(&windows[!!low], room);             // the console's windows
    void *p = gpu ? host_show(NULL, *phys, size) : NULL;
    if (p && host_map_at(p, gpu, size)) return *out = (PdirectMem){p, gpu, size}, 1;
    if (p) munmap(p, size);
    if (gpu) va_give(&windows[!!low], gpu, room);
    host_phys_give(*phys, size);
    return 0;
}
void plat_unmap(PdirectMem *m, uint64_t phys) {
    host_unmap_at(m->gpu);
    munmap(m->cpu, m->size);
    va_give(&windows[m->gpu < windows[0].base], m->gpu, (m->size + UNIT - 1) / UNIT * UNIT);
    host_phys_give(phys, m->size);
    memset(m, 0, sizeof *m);
}
uint64_t plat_piece(uint64_t phys, uint64_t at) { return phys + at; }   // never in pieces here
int plat_sparse_open(void) {
    if (sparse) return 1;
    void *p = mmap(NULL, PLAT_SPARSE_BYTES, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p != MAP_FAILED && (sparse = p, 1);
}
int plat_sparse_map(uint64_t va, uint64_t size, uint64_t phys) {
    if (!in_sparse(va, size) || (va | size | phys) % PAGE || !host_show(sparse + (va - PLAT_SPARSE_BASE), phys, size)) return 0;
    return host_sparse_mark(va, size, 1, phys), 1;
}
int plat_sparse_unmap(uint64_t va, uint64_t size) {
    if (!in_sparse(va, size) || mmap(sparse + (va - PLAT_SPARSE_BASE), size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) == MAP_FAILED) return 0;
    return host_sparse_mark(va, size, 0, 0), 1;
}
int plat_gpu_forget(void) { return !host_refuse && __atomic_add_fetch(&age, 1, __ATOMIC_RELAXED); }

static void put32(uint64_t gpu, uint32_t v) {
    uint32_t *p = host_cpu(gpu, 4);
    if (p) __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

int plat_submit(const PdirectMem *words, uint32_t dwords, char *err, size_t errn) {
    static Pm4State s;
    static uint64_t counted;                                         // samples, as the render backends count them
    static const uint32_t COUNTING = F_DB_COUNT_CONTROL__PERFECT_ZPASS_COUNTS(1) | F_DB_COUNT_CONTROL__ZPASS_ENABLE(1) |
                                     F_DB_COUNT_CONTROL__SLICE_EVEN_ENABLE(1) | F_DB_COUNT_CONTROL__SLICE_ODD_ENABLE(1);
    const uint32_t *w = host_cpu(words->gpu, dwords * 4ull);
    Pkt p;
    uint32_t at = 0;
    int r;
    if (!w || !dwords || dwords >= 1u << 20) return snprintf(err, errn, "submission of %u dwords", dwords), 0;
    host_gpu.submits++, host_gpu.last_words = dwords;
    if (host_gpu.stream_fd > 0 && write(host_gpu.stream_fd, w, dwords * 4ull) != (ssize_t)(dwords * 4ull)) return snprintf(err, errn, "stream file"), 0;
    if (host_gpu.hang) return 1;
    memset(&s, 0, sizeof s);                                         // every submission starts from reset state
    while ((r = pm4_next(w, dwords, &at, &p)) > 0) {
        const uint32_t *b = p.body;
        pm4_apply(&s, &p);
        switch (p.op) {
        case PKT_NOP:
            if (p.len == PLAT_FLIP_DWORDS && b[0] == FLIP_MAGIC) shown = (int64_t)(b[2] | (uint64_t)b[3] << 32);
            break;
        case PKT_WRITE_DATA:
            for (uint32_t i = 0; i + 4 < p.len; i++) put32((b[1] | (uint64_t)b[2] << 32) + 4ull * i, b[3 + i]);
            break;
        case PKT_WAIT_REG_MEM: {
            const uint32_t *m = host_cpu(b[1] | (uint64_t)b[2] << 32, 4);
            if (!m || (*m & b[4]) != b[3]) return snprintf(err, errn, "dword 0x%x waits for ever", p.at), 0;
            break;
        }
        case PKT_RELEASE_MEM: {
            uint64_t to = b[2] | (uint64_t)b[3] << 32;
            uint32_t sel = b[1] >> 29;
            struct timespec t;
            clock_gettime(CLOCK_MONOTONIC, &t);
            uint64_t ticks = (uint64_t)t.tv_sec * 100000000 + (uint64_t)t.tv_nsec / 10;      // 100 MHz, like the console
            if (sel == 1) put32(to, b[4]);
            if (sel == 3) put32(to, (uint32_t)ticks), put32(to + 4, (uint32_t)(ticks >> 32));
            break;
        }
        case PKT_DMA_DATA: {
            uint32_t *to = host_cpu(b[3] | (uint64_t)b[4] << 32, b[5] & 0x3ffffff);
            uint32_t from = b[0] >> 29 & 3, bytes = b[5] & 0x3ffffff;
            const void *data = from == 3 ? host_cpu(b[1] | (uint64_t)b[2] << 32, bytes) : NULL;
            if ((from != 2 && !data) || (b[0] >> 20 & 3) != 3 || !to) return snprintf(err, errn, "DMA at dword 0x%x", p.at), 0;
            if (data) {
                memmove(to, data, bytes);
                break;
            }
            for (uint32_t i = 0; i < (b[5] & 0x3ffffff) / 4; i++) to[i] = b[1];
            break;
        }
        case PKT_EVENT_WRITE:
            if ((b[0] & 63) == 0x15 && p.len == 4)                   // ZPASS_DONE: a count for each of 16 render backends
                for (uint32_t i = 0; i < 16; i++) {
                    uint64_t n = 1ull << 63 | (counted / 16 + (i < counted % 16)), at_ = (b[1] | (uint64_t)b[2] << 32) + 16ull * i;
                    put32(at_, (uint32_t)n), put32(at_ + 4, (uint32_t)(n >> 32));
                }
            break;
        case PKT_DISPATCH_DIRECT: {
            char why[128] = "";
            if (!host_dispatch(&s, b, &host_gpu.texels, why, sizeof why)) return snprintf(err, errn, "dispatch at dword 0x%x: %s", p.at, why), 0;
            break;
        }
        case PKT_DRAW_INDEX_AUTO: case PKT_DRAW_INDEX_2: case PKT_DRAW_INDEX_OFFSET_2: case PKT_DRAW_INDIRECT: case PKT_DRAW_INDEX_INDIRECT:
        case PKT_DRAW_INDIRECT_MULTI: case PKT_DRAW_INDEX_INDIRECT_MULTI: {
            char why[128] = "";
            const int fast = host_exports(&s, why, sizeof why);
            if (fast < 0) return snprintf(err, errn, "draw at dword 0x%x: %s", p.at, why), 0;
            host_gpu.rbplus_draws += (uint64_t)fast;
            if (host_gpu.skip_draws || (p.op != PKT_DRAW_INDEX_AUTO && p.op != PKT_DRAW_INDEX_2)) break;
            int indexed = p.op == PKT_DRAW_INDEX_2;
            uint64_t before = host_gpu.draw.pixels;
            if (!host_draw(&s, indexed ? b[3] : b[0], indexed ? b[1] | (uint64_t)b[2] << 32 : 0, &host_gpu.draw, why, sizeof why))
                return snprintf(err, errn, "draw at dword 0x%x: %s", p.at, why), 0;
            host_gpu.draws++;
            // The console counts nothing unless both slice fields are on too (probe P1.9)
            if ((s.cx[CX_DB_COUNT_CONTROL] & COUNTING) == COUNTING) counted += host_gpu.draw.pixels - before;
            break;
        }
        }
    }
    return r < 0 ? (snprintf(err, errn, "broken packet at dword 0x%x", at), 0) : 1;
}
int plat_submit_compute(uint32_t queue, const PdirectMem *words, uint32_t dwords, char *err, size_t errn) {
    if (queue < 0x20 || queue > 0x57) return snprintf(err, errn, "compute queue 0x%x", queue), 0;
    return plat_submit(words, dwords, err, errn);                    // one after the other here
}

void plat_suspend_point(void) { __atomic_add_fetch(&host_gpu.suspends, 1, __ATOMIC_RELAXED); }
void plat_flush_cpu(const void *p, size_t n) { (void)p, host_gpu.flushed += n; }
uint64_t plat_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
}
void plat_sleep_us(uint32_t us) { usleep(us); }
void plat_log(const char *line) { fprintf(stderr, "%s\n", line); }

static pthread_t pump;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cond = PTHREAD_COND_INITIALIZER;
static int pump_on, pump_work;
static void (*pump_fn)(void *);
static void *pump_arg;
static void *pump_main(void *unused) {
    (void)unused;
    pthread_mutex_lock(&lock);
    for (;;) {
        while (pump_on && !pump_work) pthread_cond_wait(&cond, &lock);
        if (!pump_work) break;                       // told to stop, and nothing left to do
        pump_work = 0;
        pthread_mutex_unlock(&lock);
        pump_fn(pump_arg);
        pthread_mutex_lock(&lock);
    }
    pthread_mutex_unlock(&lock);
    return NULL;
}
typedef struct { void (*work)(void *, uint32_t); void *arg; uint32_t count, next; } Share;
static void *share_main(void *a) {
    Share *s = a;
    for (uint32_t i; (i = __atomic_fetch_add(&s->next, 1, __ATOMIC_RELAXED)) < s->count;) s->work(s->arg, i);
    return NULL;
}
void plat_parallel(void (*work)(void *arg, uint32_t i), void *arg, uint32_t count) {
    Share s = {work, arg, count, 0};
    pthread_t t[5];
    int n = 0;
    while (n < 5 && count >= 8 && !pthread_create(&t[n], NULL, share_main, &s)) n++;
    share_main(&s);
    while (n) pthread_join(t[--n], NULL);
}
int plat_pump_start(void (*fn)(void *), void *arg) {
    pump_fn = fn, pump_arg = arg, pump_on = 1, pump_work = 0;
    if (pthread_create(&pump, NULL, pump_main, NULL)) pump_on = 0;
    return pump_on;
}
uint64_t plat_pump_submit_ns(void) { return 0; }
void plat_pump_wake(void) {
    pthread_mutex_lock(&lock);
    pump_work = 1;
    pthread_cond_signal(&cond);
    pthread_mutex_unlock(&lock);
}
void plat_pump_stop(void) {
    if (!pump_on) return;
    pthread_mutex_lock(&lock);
    pump_on = 0;
    pthread_cond_signal(&cond);
    pthread_mutex_unlock(&lock);
    pthread_join(pump, NULL);
}

int plat_display_open(uint32_t width, uint32_t height, const PdirectMem *buffers, int count, char *err, size_t errn) {
    for (int i = 0; i < count; i++)
        if (buffers[i].gpu & 0x1fffff) return snprintf(err, errn, "display buffer %d is not 2 MiB aligned", i), 0;
    return width && height;
}
void plat_display_close(void) {}
int plat_display_flip_packet(uint32_t *w, int buffer, int64_t arg) {
    memset(w, 0, PLAT_FLIP_DWORDS * 4);
    w[0] = PKT3(PKT_NOP, PLAT_FLIP_DWORDS - 1), w[1] = FLIP_MAGIC, w[2] = (uint32_t)buffer;
    w[3] = (uint32_t)arg, w[4] = (uint32_t)((uint64_t)arg >> 32);
    return 1;
}
int64_t plat_display_shown(void) { return shown; }

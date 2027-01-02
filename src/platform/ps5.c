// L0 on the console. Every declaration here is our own, written from the facts in docs/hardware-findings.md.
#include <immintrin.h>
#include <stdio.h>
#include <string.h>

#include "pieces.h"
#include "../mem/va.h"
#include "ps5.h"

// ---- libkernel ----
int sceKernelAllocateDirectMemory(int64_t start, int64_t end, size_t size, size_t align, int type, int64_t *phys);
int sceKernelReleaseDirectMemory(int64_t phys, size_t size);
int sceKernelAvailableDirectMemorySize(int64_t start, int64_t end, size_t align, int64_t *phys, size_t *size);
int sceKernelMapDirectMemory(void **va, size_t size, int prot, int flags, int64_t phys, size_t align);
int sceKernelMunmap(void *va, size_t size);
int sceKernelReserveVirtualRange(void **va, size_t size, int flags, size_t align);
int sceKernelSetPrtAperture(int id, void *va, size_t size);
size_t sceKernelGetDirectMemorySize(void);
int sceKernelGetPageTableStats(int *cpu_total, int *cpu_free, int *gpu_total, int *gpu_free);
uint64_t sceKernelGetTscFrequency(void);
int sceKernelUsleep(unsigned us);
int sceKernelOpen(const char *path, int flags, int mode);
int64_t sceKernelRead(int fd, void *p, size_t n);
int64_t sceKernelWrite(int fd, const void *p, size_t n);
int sceKernelClose(int fd);
int sceKernelMkdir(const char *path, int mode);
int sceKernelDebugOutText(int channel, const char *text);
// FreeBSD's pthreads: mutex and condition are pointers, and NULL is their static initializer
typedef void *Thread, *Mutex, *Cond;
int pthread_create(Thread *, const void *attr, void *(*fn)(void *), void *arg);
int pthread_join(Thread, void **);
int pthread_mutex_lock(Mutex *);
int pthread_mutex_unlock(Mutex *);
int pthread_cond_wait(Cond *, Mutex *);
int pthread_cond_signal(Cond *);
// ---- GPU and display ----
typedef struct { const uint32_t *words; uint32_t dwords; uint8_t flag, pad[3]; } SubmitDesc;
_Static_assert(sizeof(SubmitDesc) == 16, "submit description");
typedef struct {
    uint32_t *bottom, *top, *up, *down;
    int (*full)(void *writer, uint32_t dwords, void *user);
    void *user;
    uint32_t reserved, pad;
} Writer;
_Static_assert(sizeof(Writer) == 0x38, "command writer");
int sceAgcInit(uintptr_t a, uint64_t b);           // its arguments differ between reports: plat_agc_init
int sceAgcSuspendPoint(void);
void *sceAgcDcbSetFlip(Writer *w, int video, int buffer, int mode, int64_t arg);
int sceAgcDriverSubmitDcb(const SubmitDesc *d);
int sceAgcDriverSubmitAcb(uint32_t queue, const SubmitDesc *d);
int sceVideoOutOpen(int user, int bus, int index, const void *param);
int sceVideoOutSetFlipRate(int video, int rate);
void sceVideoOutSetBufferAttribute2(void *attr, uint64_t format, uint32_t tiling, uint32_t w, uint32_t h, uint64_t option, uint32_t dcc, uint64_t dcc_clear);
int sceVideoOutRegisterBuffers2(int video, int set, int first, const void *buffers, int count, const void *attr, int category, const void *option);
int sceVideoOutGetFlipStatus(int video, uint64_t status[16]);
int sceSystemServiceHideSplashScreen(void);

enum { PAGE = 0x4000, UNIT = 2 << 20, SPARSE_PAGE = 64 << 10, TYPE_WB = 12, PROT_CPU_GPU_RW = 0x33, MAP_FIXED = 0x10, O_WRITE_NEW = 0x601, PARALLEL_HELPERS = 10 };

static uint64_t main_bits[131072 / 64], tsc_hz;
static VaRange main_va = {.base = 0x4000000000ull, .units = 131072, .bits = main_bits};   // 256 GiB, below the sparse aperture
static int log_fd = -1, video = -1;

void plat_log(const char *line) {
    char text[400];
    int n = snprintf(text, sizeof text, "%s\n", line);
    if (n >= (int)sizeof text) n = sizeof text - 1;
    if (log_fd >= 0) sceKernelWrite(log_fd, text, (size_t)n);
    sceKernelDebugOutText(0, text);
}
int plat_log_open(const char *folder, const char *name) {
    char path[200];
    sceKernelMkdir(folder, 0777);
    snprintf(path, sizeof path, "%s/%s", folder, name);
    log_fd = sceKernelOpen(path, O_WRITE_NEW, 0666);
    return log_fd >= 0;
}
int plat_read_file(const char *path, char *out, size_t cap) {
    int fd = sceKernelOpen(path, 0, 0);
    if (fd < 0) return -1;
    int64_t n = sceKernelRead(fd, out, cap - 1);
    sceKernelClose(fd);
    out[n > 0 ? n : 0] = 0;
    return (int)n;
}
int plat_file_open(const char *path) { return sceKernelOpen(path, 0, 0); }
int64_t plat_file_read(int fd, void *p, uint64_t n) {
    uint64_t at = 0;
    while (at < n) {
        const int64_t k = sceKernelRead(fd, (char *)p + at, n - at < 16u << 20 ? n - at : 16u << 20);
        if (k <= 0) break;
        at += (uint64_t)k;
    }
    return (int64_t)at;
}
void plat_file_close(int fd) { sceKernelClose(fd); }
int plat_write_file(const char *path, const void *p, size_t n) {
    int fd = sceKernelOpen(path, O_WRITE_NEW, 0666);
    if (fd < 0) return 0;
    size_t at = 0;
    while (at < n) {
        int64_t k = sceKernelWrite(fd, (const char *)p + at, n - at < 1u << 20 ? n - at : 1u << 20);
        if (k <= 0) break;
        at += (size_t)k;
    }
    return !sceKernelClose(fd) && at == n;
}
uint64_t plat_direct_memory(void) { return sceKernelGetDirectMemorySize(); }

uint64_t plat_now_ns(void) {
    if (!tsc_hz) tsc_hz = sceKernelGetTscFrequency();
    uint64_t t = __rdtsc();
    return t / tsc_hz * 1000000000 + t % tsc_hz * 1000000000 / tsc_hz;
}
void plat_sleep_us(uint32_t us) { sceKernelUsleep(us); }

int plat_agc_init(int form, uint32_t *code) {
    static uint64_t state[16];
    *code = (uint32_t)(form == 0 ? sceAgcInit(8, 0) : sceAgcInit((uintptr_t)state, form == 1 ? 8 : 13));
    return !*code;
}
int plat_open(char *err, size_t errn) {
    static int ready;                                // once a process
    uint32_t code[3];
    for (int form = 0; form < 3 && !ready; form++) {
        ready = plat_agc_init(form, &code[form]);
        char line[80];
        snprintf(line, sizeof line, "sceAgcInit form %d: 0x%x", form, code[form]);
        plat_log(line);
    }
    if (!ready) snprintf(err, errn, "sceAgcInit: 0x%x 0x%x 0x%x", code[0], code[1], code[2]);
    return ready;
}
void plat_close(void) {}

static int failed(const char *what, uint64_t at, uint64_t size, int rc) {
    char line[160];
    snprintf(line, sizeof line, "%s of 0x%llx bytes at 0x%llx: 0x%x", what, (unsigned long long)size, (unsigned long long)at, (uint32_t)rc);
    return plat_log(line), 0;
}
uint32_t plat_split;
static int look_free(void *ctx, uint64_t align, uint64_t *phys, uint64_t *size) {
    int64_t at = 0;
    size_t n = 0;
    (void)ctx;
    if (sceKernelAvailableDirectMemorySize(0, (int64_t)sceKernelGetDirectMemorySize(), align, &at, &n)) return 0;
    *phys = (uint64_t)at, *size = n;
    if (plat_split && n > plat_split) *phys += (n - plat_split) / align * align, *size = plat_split;
    return 1;
}
static int take_free(void *ctx, uint64_t *phys, uint64_t size, uint64_t align) {
    int64_t at = 0;
    (void)ctx;
    if (sceKernelAllocateDirectMemory((int64_t)*phys, (int64_t)(*phys + size), size, align, TYPE_WB, &at)) return 0;
    return *phys = (uint64_t)at, 1;
}
static void give_free(void *ctx, uint64_t phys, uint64_t size) {
    (void)ctx;
    const int rc = sceKernelReleaseDirectMemory((int64_t)phys, size);
    if (rc) failed("release", phys, size, rc);
}
static Pieces pieces;
static int any_rc;
static int any_free(void *ctx, uint64_t *phys, uint64_t size, uint64_t align) {
    int64_t at = 0;
    (void)ctx;
    if ((any_rc = sceKernelAllocateDirectMemory(0, (int64_t)sceKernelGetDirectMemorySize(), size, align, TYPE_WB, &at))) return 0;
    return *phys = (uint64_t)at, 1;
}
static const PiecesOps PIECES_OF = {look_free, take_free, give_free, NULL, any_free};
static PiecesTried tried;
// The memory of one mapping need not be in one piece, only the low heap's.
int plat_map(uint64_t size, int low, PdirectMem *out, uint64_t *phys_out) {
    // Addresses go in units of 2 MiB, each has page tables of its own; the memory behind them in pieces of 64 KiB.
    const uint64_t room = (size + UNIT - 1) / UNIT * UNIT;
    uint64_t got = 0;
    int rc = 0;
    if (plat_split && !low && size > SPARSE_PAGE && size != UNIT) got = pieces_take(&pieces, &PIECES_OF, size, UNIT, SPARSE_PAGE), rc = got ? 0 : -1;
    else if (!pieces_get(&pieces, &PIECES_OF, &tried, size, low, UNIT, SPARSE_PAGE, &got)) rc = any_rc ? any_rc : -1;
    if (rc) return failed("allocation", 0, size, rc);
    const uint64_t list = got & PIECES_HANDLE ? got : 0;
    const int64_t phys = (int64_t)got;
    const uint64_t main_at = low ? 0 : va_take(&main_va, room);
    void *va = (void *)main_at;                      // without a hint the kernel picks the window at 0x2_0000_0000
    uint64_t done = 0;
    if (!list) rc = low || main_at ? sceKernelMapDirectMemory(&va, size, PROT_CPU_GPU_RW, low ? 0 : MAP_FIXED, phys, UNIT) : -1;
    else {
        rc = main_at ? 0 : -1;
        for (uint32_t i = (uint32_t)list; i && !rc; i = pieces.at[i - 1].next) {
            void *at = (void *)(main_at + done);
            rc = sceKernelMapDirectMemory(&at, pieces.at[i - 1].size, PROT_CPU_GPU_RW, MAP_FIXED, (int64_t)pieces.at[i - 1].phys, SPARSE_PAGE);
            if (!rc) done += pieces.at[i - 1].size;
        }
    }
    const uint64_t at = (uint64_t)va;
    if (!rc && low && (at >> 32) != ((at + size - 1) >> 32)) rc = sceKernelMunmap(va, size), rc = -1;   // needs one 4 GiB window
    if (rc) {
        if (done) sceKernelMunmap((void *)main_at, done);
        if (main_at) va_give(&main_va, main_at, room);
        if (list) pieces_give(&pieces, &PIECES_OF, list);
        else sceKernelReleaseDirectMemory(phys, size);
        return failed("mapping", at, size, rc);
    }
    *out = (PdirectMem){va, at, size}, *phys_out = list ? list : (uint64_t)phys;
    return 1;
}
void plat_unmap(PdirectMem *m, uint64_t phys) {
    const int split = (phys & PIECES_HANDLE) != 0;
    int rc = 0;
    uint64_t done = 0;
    if (!split) rc = sceKernelMunmap(m->cpu, m->size);
    for (uint32_t i = split ? (uint32_t)phys : 0; i && !rc; done += pieces.at[i - 1].size, i = pieces.at[i - 1].next) rc = sceKernelMunmap(m->cpu + done, pieces.at[i - 1].size);
    if (rc) failed("unmapping", m->gpu, m->size, rc);                // then its addresses are not used again
    else if (m->gpu >= main_va.base) va_give(&main_va, m->gpu, (m->size + UNIT - 1) / UNIT * UNIT);
    if (split) pieces_give(&pieces, &PIECES_OF, phys);
    else if ((rc = sceKernelReleaseDirectMemory((int64_t)phys, m->size))) failed("release", phys, m->size, rc);
    memset(m, 0, sizeof *m);
}

uint64_t plat_piece(uint64_t phys, uint64_t at) { return pieces_at(&pieces, phys, at); }

// The aperture cannot be taken back or set twice in one process, so it stays. Sequence: docs/hardware-findings.md
int plat_sparse_open(void) {
    static int ready;
    void *at = (void *)PLAT_SPARSE_BASE;
    if (ready) return 1;
    int rc = sceKernelReserveVirtualRange(&at, PLAT_SPARSE_BYTES, 0, UNIT);
    if (rc || (uint64_t)at != PLAT_SPARSE_BASE) return failed("reservation", (uint64_t)at, PLAT_SPARSE_BYTES, rc);
    if ((rc = sceKernelSetPrtAperture(0, at, PLAT_SPARSE_BYTES))) return failed("aperture", (uint64_t)at, PLAT_SPARSE_BYTES, rc);
    return ready = 1;
}
int plat_sparse_map(uint64_t va, uint64_t size, uint64_t phys) {
    void *at = (void *)va;
    const int rc = sceKernelMapDirectMemory(&at, size, PROT_CPU_GPU_RW, MAP_FIXED, (int64_t)phys, SPARSE_PAGE);
    return rc ? failed("sparse mapping", va, size, rc) : 1;
}
int plat_sparse_unmap(uint64_t va, uint64_t size) {
    void *at = (void *)va;
    int rc = sceKernelMunmap(at, size);
    if (!rc) rc = sceKernelReserveVirtualRange(&at, size, MAP_FIXED, SPARSE_PAGE);      // or something else could be mapped here
    return rc ? failed("sparse unmapping", va, size, rc) : 1;
}
// Releasing direct memory is the only call found that does it, mapped before or not: 13 us (docs/hardware-findings.md)
int plat_gpu_forget(void) {
    static int64_t kept;                                                 // a page for when there is no memory left: then this one is released
    static int have;
    int64_t phys = 0;
    int rc = sceKernelAllocateDirectMemory(0, (int64_t)sceKernelGetDirectMemorySize(), PAGE, PAGE, TYPE_WB, &phys);
    if (rc && have) phys = kept, have = 0, rc = 0;
    else if (!rc && !have) {
        kept = phys, have = 1;
        if (sceKernelAllocateDirectMemory(0, (int64_t)sceKernelGetDirectMemorySize(), PAGE, PAGE, TYPE_WB, &phys)) phys = kept, have = 0;
    }
    if (!rc) rc = sceKernelReleaseDirectMemory(phys, PAGE);
    return rc ? failed("allocation and release", (uint64_t)phys, PAGE, rc) : 1;
}
int plat_page_units(int *cpu_used, int *gpu_used) {
    int ct = 0, cf = 0, gt = 0, gf = 0;
    if (sceKernelGetPageTableStats(&ct, &cf, &gt, &gf)) return 0;
    *cpu_used = ct - cf, *gpu_used = gt - gf;
    return 1;
}

__attribute__((target("clflushopt"))) void plat_flush_cpu(const void *p, size_t n) {
    uintptr_t at = (uintptr_t)p & ~63ull, end = (uintptr_t)p + n;
    _mm_mfence();
    for (; at < end; at += 64) _mm_clflushopt((void *)at);
    _mm_mfence();
}
// The pump's work: a submission that comes while the suspend point runs on another thread spins for 0.2 ms in the driver, so the
// same thread does both (docs/hardware-findings.md).
enum { HANDED = 64 };
static SubmitDesc handed[HANDED];
static uint32_t handed_in, handed_out;
static int handed_rc;
static uint64_t handed_ns;
static int hand_over(const SubmitDesc *d);
int plat_submit(const PdirectMem *words, uint32_t dwords, char *err, size_t errn) {
    SubmitDesc d = {(const uint32_t *)words->gpu, dwords, 0, {0}};
    int rc = hand_over(&d);
    if (rc < 0) rc = sceAgcDriverSubmitDcb(&d);
    else rc = __atomic_exchange_n(&handed_rc, 0, __ATOMIC_RELAXED);      // of an earlier one
    if (rc) snprintf(err, errn, "sceAgcDriverSubmitDcb: 0x%x", (uint32_t)rc);
    return !rc;
}
int plat_submit_compute(uint32_t queue, const PdirectMem *words, uint32_t dwords, char *err, size_t errn) {
    if (queue < 0x20 || queue > 0x57) return snprintf(err, errn, "compute queue 0x%x", queue), 0;
#ifdef PDIRECT_NO_COMPUTE_QUEUE                                             // for a title that does not import the call
    return (void)words, (void)dwords, snprintf(err, errn, "built without compute queues"), 0;
#else
    SubmitDesc d = {(const uint32_t *)words->gpu, dwords, 0, {0}};
    int rc = sceAgcDriverSubmitAcb(queue, &d);
    if (rc) snprintf(err, errn, "sceAgcDriverSubmitAcb: 0x%x", (uint32_t)rc);
    return !rc;
#endif
}
void plat_suspend_point(void) { sceAgcSuspendPoint(); }

typedef struct { void (*work)(void *, uint32_t); void *arg; uint32_t count, next; } Share;
static void share_run(Share *s) {
    for (uint32_t i; (i = __atomic_fetch_add(&s->next, 1, __ATOMIC_RELAXED)) < s->count;) s->work(s->arg, i);
}
// The helpers stay: starting ten threads takes longer than most of the work. One piece of work at a time; whoever comes while
// another has them does its own alone.
static Mutex share_lock;
static Cond share_more, share_done;
static Share *share_now;
static uint32_t share_number;
static int share_helpers, share_busy;
static void *share_main(void *unused) {
    (void)unused;
    uint32_t last = 0;
    pthread_mutex_lock(&share_lock);
    for (;;) {
        while (!share_now || share_number == last) pthread_cond_wait(&share_more, &share_lock);
        Share *s = share_now;
        last = share_number, share_busy++;
        pthread_mutex_unlock(&share_lock);
        share_run(s);
        pthread_mutex_lock(&share_lock);
        if (!--share_busy) pthread_cond_signal(&share_done);
    }
    return NULL;
}
void plat_parallel(void (*work)(void *arg, uint32_t i), void *arg, uint32_t count) {
    Share s = {work, arg, count, 0};
    pthread_mutex_lock(&share_lock);
    const int mine = count >= 8 && !share_now && !share_busy;
    if (mine) {
        for (Thread t; share_helpers < PARALLEL_HELPERS && !pthread_create(&t, NULL, share_main, NULL);) share_helpers++;
        share_now = &s, share_number++;
        // Waking a helper takes the caller about as long as a piece of work: a profile of a game showed 9 % of the recording thread's
        // time here with all of them woken each time. Few pieces, few helpers: the wakes and the work left are then about equal.
        int want = 1;
        while (want < share_helpers && (uint32_t)(want * want) < count) want++;
        for (int i = 0; i < want; i++) pthread_cond_signal(&share_more);
    }
    pthread_mutex_unlock(&share_lock);
    share_run(&s);
    if (!mine) return;
    pthread_mutex_lock(&share_lock);
    share_now = NULL;                                                    // who has not started yet need not
    while (share_busy) pthread_cond_wait(&share_done, &share_lock);
    pthread_mutex_unlock(&share_lock);
}

static Thread pump;
static Mutex lock;
static Cond cond;
static int pump_on, pump_work;
static void (*pump_fn)(void *);
static void *pump_arg;
static int hand_over(const SubmitDesc *d) {                              // -1: there is no pump
    if (!pump_on) return -1;
    pthread_mutex_lock(&lock);
    while (handed_in - handed_out == HANDED) {                           // it is stuck; so would the caller be
        pthread_mutex_unlock(&lock);
        plat_sleep_us(100);
        pthread_mutex_lock(&lock);
    }
    handed[handed_in++ % HANDED] = *d;
    pthread_mutex_unlock(&lock);
    return 0;
}
uint64_t plat_pump_submit_ns(void) { return __atomic_exchange_n(&handed_ns, 0, __ATOMIC_RELAXED); }
static void *pump_main(void *unused) {
    (void)unused;
    pthread_mutex_lock(&lock);
    for (;;) {
        while (pump_on && !pump_work && handed_in == handed_out) pthread_cond_wait(&cond, &lock);
        if (!pump_work && handed_in == handed_out) break;
        pump_work = 0;
        while (handed_in != handed_out) {
            const SubmitDesc d = handed[handed_out % HANDED];
            pthread_mutex_unlock(&lock);
            const uint64_t start = plat_now_ns();
            const int rc = sceAgcDriverSubmitDcb(&d);
            __atomic_fetch_add(&handed_ns, plat_now_ns() - start, __ATOMIC_RELAXED);
            if (rc) __atomic_store_n(&handed_rc, rc, __ATOMIC_RELAXED);
            pthread_mutex_lock(&lock);
            handed_out++;
        }
        pthread_mutex_unlock(&lock);
        pump_fn(pump_arg);
        pthread_mutex_lock(&lock);
    }
    pthread_mutex_unlock(&lock);
    return NULL;
}
int plat_pump_start(void (*fn)(void *), void *arg) {
    pump_fn = fn, pump_arg = arg, pump_on = 1, pump_work = 0;
    if (pthread_create(&pump, NULL, pump_main, NULL)) pump_on = 0;
    return pump_on;
}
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
    struct { const void *data; uint64_t rest[3]; } b[8] = {0};
    uint8_t attr[256] = {0};                         // 80 bytes are used; 64 were once too few
    if (count > 8) return 0;
    if (video < 0) video = sceVideoOutOpen(0xff, 0, 0, NULL);      // only ever one open: a second can panic the console
    if (video < 0) return snprintf(err, errn, "sceVideoOutOpen: 0x%x", (uint32_t)video), 0;
    sceVideoOutSetFlipRate(video, 0);
    for (int i = 0; i < count; i++) b[i].data = buffers[i].cpu;
    sceVideoOutSetBufferAttribute2(attr, 0x8000000000000000ull, 0, width, height, 0, 0, 0);   // BGRA8, 64KB_R_X
    int rc = sceVideoOutRegisterBuffers2(video, 0, 0, b, count, attr, 0, NULL);
    if (rc) return snprintf(err, errn, "sceVideoOutRegisterBuffers2: 0x%x", (uint32_t)rc), 0;
    sceSystemServiceHideSplashScreen();
    return 1;
}
void plat_display_close(void) {}                     // the display keeps its buffers until the process ends
static int writer_full(void *w, uint32_t dwords, void *user) { (void)w, (void)dwords, (void)user; return 0; }
int plat_display_flip_packet(uint32_t *words, int buffer, int64_t arg) {
    for (int i = 0; i < PLAT_FLIP_DWORDS; i++) words[i] = 0xffff1000;
    Writer w = {words, words + PLAT_FLIP_DWORDS, words, words + PLAT_FLIP_DWORDS, writer_full, NULL, 0, 0};
    return sceAgcDcbSetFlip(&w, video, buffer, 1, arg + 1) != NULL;   // 0 is what the status says before the first flip
}
int64_t plat_display_shown(void) {
    uint64_t s[16] = {0};
    if (video < 0 || sceVideoOutGetFlipStatus(video, s)) return -1;
    return (int64_t)s[3] < 1 ? -1 : (int64_t)s[3] - 1;
}

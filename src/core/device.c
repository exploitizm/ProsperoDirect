// Device, memory and fences.
#include "core.h"

#include <stdarg.h>
#include <stdio.h>

const char *pdirect_result_name(PdirectResult r) {
    static const char *const N[PDIRECT_ERR_COUNT_] = {"ok", "platform", "out of memory", "bad argument", "bad shader", "chunk full",
                                                      "table space full", "bad command stream", "timeout", "still in use"};
    return (unsigned)r < PDIRECT_ERR_COUNT_ ? N[r] : "?";
}

PdirectResult pdirect_fail(PdirectDevice *d, PdirectResult r, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(d->error, sizeof d->error, fmt, ap);
    va_end(ap);
    return r;
}

static void suspend_point(void *arg) {
    PdirectDevice *d = arg;
    uint64_t t = plat_now_ns();
    plat_suspend_point();
    __atomic_add_fetch(&d->stats.suspend_ns, plat_now_ns() - t, __ATOMIC_RELAXED);
    __atomic_add_fetch(&d->stats.suspend_calls, 1, __ATOMIC_RELAXED);
}

PdirectResult pdirect_open(PdirectDevice *d, const PdirectConfig *cfg) {
    memset(d, 0, sizeof *d);
    if (!cfg->frames || cfg->frames > PDIRECT_MAX_FRAMES || cfg->frame_dwords < 4096 || !cfg->frame_table_bytes ||
        cfg->frame_table_bytes & 255 || !cfg->low_bytes || cfg->slab_bytes % (2u << 20))
        return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "configuration");
    d->cfg = *cfg;
    if (!cfg->ring_dwords != !cfg->ring_table_bytes || (cfg->ring_dwords && (cfg->ring_dwords < cfg->frame_dwords || cfg->ring_table_bytes < cfg->frame_table_bytes)))
        return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "rings");
    if (!plat_open(d->error, sizeof d->error)) return PDIRECT_ERR_PLATFORM;
    PdirectResult r = pdirect_memory_open(d);
    if (!r) r = pdirect_mem_alloc(d, PDIRECT_HEAP_LOW, 4096, 4096, &d->sync);
    d->address32_hi = hi32(d->sync.gpu);
    if (!r) r = pdirect_mem_alloc(d, PDIRECT_HEAP_LOW, cfg->ring_table_bytes ? cfg->ring_table_bytes : (uint64_t)cfg->frames * cfg->frame_table_bytes, 4096, &d->frame_tables);
    if (!r) r = pdirect_mem_alloc(d, PDIRECT_HEAP_LOW, (uint64_t)cfg->frames * LABELS_PER_FRAME * 4, 4096, &d->frame_labels);
    if (!r) r = pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, (cfg->ring_dwords ? cfg->ring_dwords : (uint64_t)cfg->frames * cfg->frame_dwords) * 4, 4096, &d->frame_words);
    if (!r && cfg->scratch_wave_bytes) {
        // An odd number of KiB spreads the waves over the memory channels (Mesa: ac_compute_scratch_wavesize).
        const uint64_t wave = align_up(cfg->scratch_wave_bytes, 1024) | 1024;
        if (cfg->scratch_waves < 32 || cfg->scratch_waves > 4095 || wave > 8191 * 1024) r = pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "scratch");
        for (int i = 0; i < 2 && !r; i++) r = pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, wave * cfg->scratch_waves, 65536, &d->scratch[i]);
        if (!r) {
            d->scratch_size = cfg->scratch_waves | (uint32_t)(wave / 1024) << 12;
            const uint32_t at[2] = {lo32(d->scratch[0].gpu), hi32(d->scratch[0].gpu) | 1u << 31};   // V# words 0 and 1, swizzled
            memcpy(d->sync.cpu + SYNC_SCRATCH, at, 8);
            plat_flush_cpu(d->sync.cpu + SYNC_SCRATCH, 8);
        }
    }
    if (!r && !(cfg->flags & (PDIRECT_NO_SUSPEND | PDIRECT_SUSPEND_INLINE)) && !plat_pump_start(suspend_point, d))
        r = pdirect_fail(d, PDIRECT_ERR_PLATFORM, "pump thread");
    if (r) pdirect_close(d);
    return r;
}

void pdirect_close(PdirectDevice *d) {
    int idle = !d->submitted || !pdirect_fence_wait(d, (PdirectFence){d->submitted}, 2000);
    plat_pump_stop();              // it holds `d`, so it ends in any case
    if (!idle) return;             // unmapping what the GPU still uses can take the whole system down
    plat_display_close();
    pdirect_memory_close(d);
    plat_close();
}

void pdirect_mem_flush(const PdirectMem *m) { plat_flush_cpu(m->cpu, m->size); }

uint32_t pdirect_fence_seen(const PdirectDevice *d) { return __atomic_load_n((const uint32_t *)(const void *)(d->sync.cpu + SYNC_FENCE), __ATOMIC_ACQUIRE); }
int pdirect_fence_done(PdirectDevice *d, PdirectFence f) {
    return (int32_t)(pdirect_fence_seen(d) - f.value) >= 0;
}

PdirectResult pdirect_fence_wait(PdirectDevice *d, PdirectFence f, uint32_t timeout_ms) {
    uint64_t end = plat_now_ns() + timeout_ms * 1000000ull;
    while (!pdirect_fence_done(d, f)) {
        if (plat_now_ns() >= end) {
            uint32_t a, b;
            pdirect_crumbs(d, &a, &b);
            return pdirect_fail(d, PDIRECT_ERR_TIMEOUT, "fence %u; the GPU started pass %u and finished pass %u", f.value, a, b);
        }
        plat_sleep_us(100);
    }
    return PDIRECT_OK;
}

void pdirect_crumbs(const PdirectDevice *d, uint32_t *started, uint32_t *finished) {
    *started = __atomic_load_n((const uint32_t *)(const void *)(d->sync.cpu + SYNC_CRUMB_START), __ATOMIC_ACQUIRE);
    *finished = __atomic_load_n((const uint32_t *)(const void *)(d->sync.cpu + SYNC_CRUMB_END), __ATOMIC_ACQUIRE);
}

// ---- display ----

PdirectResult pdirect_display_open(PdirectDevice *d, uint32_t width, uint32_t height) {
    if (d->display_width) return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "the display is open");
    if (!pdirect_surface_layout(&(PdirectSurfaceDesc){.format = PDIRECT_FORMAT_BGRA8_UNORM, .mips = 1, .samples = 1, .width = width, .height = height, .depth = 1},
                                &d->display_surface))
        return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "display of %u x %u", width, height);
    for (int i = 0; i < PDIRECT_DISPLAY_BUFFERS; i++) {
        PdirectResult r = pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, d->display_surface.bytes, 2u << 20, &d->display[i]);
        if (r) return r;
    }
    if (!plat_display_open(width, height, d->display, PDIRECT_DISPLAY_BUFFERS, d->error, sizeof d->error)) return PDIRECT_ERR_PLATFORM;
    d->display_width = width, d->display_height = height;
    return PDIRECT_OK;
}

int pdirect_display_ready(const PdirectDevice *d, uint32_t ahead) {
    const int64_t need = (int64_t)d->flips + ahead - (PDIRECT_DISPLAY_BUFFERS - 1);
    return need < 0 || plat_display_shown() >= need;
}
PdirectResult pdirect_display_acquire(PdirectDevice *d, PdirectMem *out) {
    if (!d->display_width) return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "no display");
    // Flip n (from 0) shows buffer n % 3. That buffer is free once a later flip, n - 2 or newer, is on screen.
    int64_t need = (int64_t)d->flips - (PDIRECT_DISPLAY_BUFFERS - 1);
    uint64_t end = plat_now_ns() + 2000000000ull;
    while (need >= 0 && plat_display_shown() < need) {
        if (plat_now_ns() >= end) return pdirect_fail(d, PDIRECT_ERR_TIMEOUT, "flip %lld never happened", (long long)need);
        plat_sleep_us(100);
    }
    *out = d->display[d->flips % PDIRECT_DISPLAY_BUFFERS];
    return PDIRECT_OK;
}

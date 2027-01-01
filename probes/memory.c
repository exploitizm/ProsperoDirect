// M5: memory allocated, filled by the GPU, retired and used again while frames are in flight.
#include "rig.h"

int step_memory(uint32_t seconds) {
    enum { SLOTS = 1024 };
    static struct { PdirectMem m; uint32_t tag; PdirectFence filled; } slot[SLOTS];
    static const uint32_t KIB[] = {16, 64, 64, 88, 176, 344, 700, 1400, 2800, 8192};
    const int small = setup.width < 1000;
    const uint64_t cap = small ? 48 << 20 : 768 << 20, limit = (seconds ? seconds : small ? 1 : 5) * 1000000000ull, begun = plat_now_ns();
    uint64_t live = 0, filled = 0, checked = 0, kernel = 0, kernel_most = 0;
    uint32_t v = 12345, wrong = 0, frames = 0;
    int c, g, c0, g0, low[2] = {1 << 30, 1 << 30}, high[2] = {0, 0}, settled = 0;
    if (!start(0)) return 0;
    TRY(pdirect_fence_wait(&d, (PdirectFence){d.submitted}, 3000));
    pdirect_mem_trim(&d);
    plat_page_units(&c0, &g0);
    PdirectMemStats s;
    memset(slot, 0, sizeof slot);
    while (plat_now_ns() - begun < limit) {
        PdirectFrame f;
        TRY(pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 8192, .table_bytes = 256}, 1, &f)); // waits for the frame three before this one
        const uint64_t calls_ns = d.stats.kernel_ns;
        pdirect_mem_poll(&d);
        for (int k = 0; k < 16; k++) {
            v = v * 1664525 + 1013904223;
            const uint32_t i = (v >> 8) % SLOTS;
            const PdirectFence next = {d.submitted + 1};
            if (slot[i].m.gpu) {
                if (!pdirect_fence_done(&d, slot[i].filled)) continue;
                const uint32_t last = (uint32_t)(slot[i].m.size / 4 - 1);
                for (uint32_t at = 0, more = 1; more; at = at + 16384 < last ? at + 16384 : last) {   // one of each page, and the last
                    more = at != last;
                    const uint32_t *w = (const uint32_t *)(const void *)slot[i].m.cpu + at;
                    plat_flush_cpu(w, 4);
                    if (*w != slot[i].tag && !wrong++) say("    0x%llx + 0x%x holds %08x, not %08x", (unsigned long long)slot[i].m.gpu, at * 4, *w, slot[i].tag);
                }
                live -= slot[i].m.size, checked++;
                TRY(pdirect_mem_retire(&d, &slot[i].m, next));
                slot[i].m.gpu = 0;
                settled = 1;
            } else if (live < cap) {
                TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, KIB[v % 10] * 1024ull, 65536, &slot[i].m));
                slot[i].tag = v, slot[i].filled = next, live += slot[i].m.size, filled += slot[i].m.size;
                pdirect_fill(&f.chunk[0], slot[i].m.gpu, slot[i].m.size, v);
            }
        }
        const uint64_t took = d.stats.kernel_ns - calls_ns;
        kernel += took, kernel_most = took > kernel_most ? took : kernel_most;
        TRY(pdirect_submit(&f, 0, 0, NULL));
        frames++;
        if (settled && plat_now_ns() - begun > limit / 2 && plat_page_units(&c, &g)) {   // full by now: from here on the units may not grow
            low[0] = c < low[0] ? c : low[0], high[0] = c > high[0] ? c : high[0], low[1] = g < low[1] ? g : low[1], high[1] = g > high[1] ? g : high[1];
        }
        if (wrong) break;
    }
    pdirect_mem_stats(&d, PDIRECT_HEAP_COUNT_, &s);
    say("  %u frames: %llu MiB filled by the GPU, %llu allocations checked and retired, %u words wrong", frames, (unsigned long long)filled >> 20, (unsigned long long)checked, wrong);
    say("  %u live in %llu MiB, %llu MiB mapped, %.1f %% unused; %llu maps and %llu unmaps, %llu of them while submitting", s.live_allocs, (unsigned long long)s.live_bytes >> 20,
        (unsigned long long)s.mapped_bytes >> 20, s.held_unused_pct, (unsigned long long)s.kernel_map_calls, (unsigned long long)s.kernel_unmap_calls, (unsigned long long)s.submit_kernel_calls);
    say("  mapping took %.0f us a frame, %.0f at most; second half: %d to %d CPU and %d to %d GPU units", (double)kernel / frames / 1000, (double)kernel_most / 1000, low[0] - c0, high[0] - c0, low[1] - g0, high[1] - g0);
    for (int i = 0; i < SLOTS; i++) if (slot[i].m.gpu) TRY(pdirect_mem_retire(&d, &slot[i].m, (PdirectFence){d.submitted}));
    TRY(pdirect_fence_wait(&d, (PdirectFence){d.submitted}, 3000));
    pdirect_mem_trim(&d);
    plat_page_units(&c, &g);
    say("  all given back: %d CPU and %d GPU units more than at the start", c - c0, g - g0);
    return !wrong && !s.submit_kernel_calls && checked && c <= c0 && g <= g0;
}

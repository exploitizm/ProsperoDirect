// Each step writes a line before it starts and one with its result, so the last line of the log names what hung.
#include "rig.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "../examples/demo.h"
#include "../examples/nvn2_scene.h"
#include "copies.h"

PdirectDevice d;
static Demo demo;
static int is_open;
ProbeSetup setup;
PdirectMem scratch;
int replaying;

void say(const char *f, ...) {
    char line[300];
    va_list ap;
    va_start(ap, f);
    vsnprintf(line, sizeof line, f, ap);
    va_end(ap);
    plat_log(line);
}
#define US(ns) ((double)(ns) / 1000)
enum { FRAME_DWORDS = 768 << 10 };

int start(uint32_t flags) {                          // (re)opens the device; the display stays with the process
    if (replaying) return say("  one process, one device: run the replay alone"), 0;
    if (is_open && d.cfg.flags == (setup.flags | flags)) return 1;
    if (is_open) return say("  one process, one device: run this step alone"), 0;
    PdirectConfig cfg = {.flags = setup.flags | flags, .frames = 3, .frame_dwords = FRAME_DWORDS, .frame_table_bytes = 2u << 20,
                         .low_bytes = 16u << 20, .main_bytes = 3ull << 29, .sparse_bytes = 4ull << 30, .scratch_wave_bytes = 64u << 10, .scratch_waves = 256};
    TRY(pdirect_open(&d, &cfg));
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_LOW, 1u << 20, 65536, &scratch));
    return is_open = 1;
}
static int start_demo(void) {
    if (!start(0)) return 0;
    if (demo.width) return 1;
    TRY(pdirect_display_open(&d, setup.width, setup.height));
    TRY(demo_init(&demo, &d, setup.width, setup.height));
    return 1;
}
static uint64_t load64(const PdirectMem *m, uint32_t at) { return __atomic_load_n((const uint64_t *)(const void *)(m->cpu + at), __ATOMIC_ACQUIRE); }

typedef struct { uint64_t min, max, sum, n; } Range;
static void add(Range *r, uint64_t v) {
    if (!r->n || v < r->min) r->min = v;
    if (v > r->max) r->max = v;
    r->sum += v, r->n++;
}
#define RANGE(r) US((r).min), US((r).n ? (r).sum / (r).n : 0), US((r).max)

// One part with `pad` dwords of NOP between two timestamps; returns GPU ticks, or 0
static uint64_t small(uint32_t pad, uint64_t *submit_to_done) {
    PdirectFrame f;
    PdirectFence fence;
    PdirectChunkPlan plan[3] = {{.dwords = 64}, {.dwords = pad ? pad : 1}, {.dwords = 64}};
    TRY(pdirect_frame_begin(&d, plan, 3, &f));
    pdirect_timestamp(&f.chunk[0], scratch.gpu), pdirect_timestamp(&f.chunk[2], scratch.gpu + 8);
    TRY(pdirect_submit(&f, 0, 0, &fence));
    uint64_t t0 = plat_now_ns(), end = t0 + 2000000000ull;
    while (!pdirect_fence_done(&d, fence) && plat_now_ns() < end) __builtin_ia32_pause();
    TRY(pdirect_fence_wait(&d, fence, 1));
    if (submit_to_done) *submit_to_done = plat_now_ns() - t0;
    uint64_t t = load64(&scratch, 8) - load64(&scratch, 0);
    return t ? t : 1;
}

// ---- steps; the argument is the number after the colon, or 0 ----

static int hello(uint32_t arg) {                     // P1.0: does a title without a foreign libc start at all
    (void)arg;
    int c = -1, g = -1;
    plat_page_units(&c, &g);
    say("  running; page-table units in use: CPU %d, GPU %d", c, g);
    return 1;
}
static int submit(uint32_t arg) {                    // the smallest submission: preamble, two timestamps, fence
    (void)arg;
    uint64_t ns = 0;
    if (!start(0) || !small(0, &ns)) return 0;
    say("  first submission done after %.1f us, %llu dwords", US(ns), (unsigned long long)d.stats.dwords);
    return 1;
}
static int suspend(uint32_t arg) {                   // P1.4: submit to fence, by kind of suspend point. 0 pump, 1 inline, 2 none
    static const uint32_t FLAGS[] = {0, PDIRECT_SUSPEND_INLINE, PDIRECT_NO_SUSPEND};
    if (arg > 2 || !start(FLAGS[arg])) return 0;
    Range done = {0};
    uint64_t s0 = d.stats.submit_ns, n0 = d.stats.submits, p0 = d.stats.suspend_ns, c0 = d.stats.suspend_calls;
    for (int i = 0; i < 300; i++) {
        uint64_t ns;
        if (!small(0, &ns)) return 0;
        add(&done, ns);
        plat_sleep_us(500 + (uint32_t)i % 7 * 700);  // at every phase of the display's refresh
    }
    uint64_t n = d.stats.submits - n0, c = d.stats.suspend_calls - c0;
    say("  submit to fence: min %.1f mean %.1f max %.1f us; SubmitDcb %.1f us; suspend point %.1f us, %llu calls", RANGE(done),
        US((d.stats.submit_ns - s0) / n), US(c ? (d.stats.suspend_ns - p0) / c : 0), (unsigned long long)c);
    return 1;
}
static int stamps(uint32_t arg) {                    // P1.5: is the GPU clock 100 MHz
    (void)arg;
    if (!start(0) || !small(0, NULL)) return 0;
    uint64_t g0 = load64(&scratch, 8), c0 = plat_now_ns();
    plat_sleep_us(1000000);
    if (!small(0, NULL)) return 0;
    uint64_t g1 = load64(&scratch, 8), c1 = plat_now_ns();
    double mhz = (double)(g1 - g0) * 1000 / (double)(c1 - c0);
    say("  %llu ticks in %.0f us: %.3f MHz", (unsigned long long)(g1 - g0), US(c1 - c0), mhz);
    return mhz > 99 && mhz < 101;
}
static int commands(uint32_t arg) {                  // P1.3a: does the GPU read command words the CPU did not flush
    const uint32_t rounds = arg ? arg : 2000;
    if (!start(PDIRECT_NO_CPU_FLUSH)) return 0;
    uint64_t stale = 0;
    for (uint32_t i = 1; i <= rounds; i++) {           // the same words in place each round, only the number differs
        PdirectFrame f;
        PdirectFence fence;
        PdirectChunkPlan plan = {.dwords = 4096};
        TRY(pdirect_frame_begin(&d, &plan, 1, &f));
        for (uint32_t k = 0; k < 256; k++) {
            uint32_t *w = f.chunk[0].cur;
            uint64_t at = scratch.gpu + 4096 + 4 * k;
            w[0] = PKT3(PKT_WRITE_DATA, 4), w[1] = 5u << 8 | 1u << 20, w[2] = lo32(at), w[3] = hi32(at), w[4] = i * 1000 + k;
            f.chunk[0].cur += 5;
        }
        TRY(pdirect_submit(&f, 0, 0, &fence));
        TRY(pdirect_fence_wait(&d, fence, 2000));
        const uint32_t *got = (const uint32_t *)(const void *)(scratch.cpu + 4096);
        for (uint32_t k = 0; k < 256; k++) stale += __atomic_load_n(&got[k], __ATOMIC_ACQUIRE) != i * 1000 + k;
    }
    say("  %llu of %llu words were stale without a CPU flush", (unsigned long long)stale, 256ull * rounds);
    return 1;                                        // either answer is a result
}
static int data(uint32_t arg) {                      // P1.3b and c: CPU to GPU to CPU, no flush on either side
    (void)arg;
    if (!start(0)) return 0;
    enum { N = 65536 };
    uint32_t stale = 0, *from = (uint32_t *)(void *)(scratch.cpu + 262144);
    const uint32_t *to = (const uint32_t *)(const void *)(scratch.cpu + 524288);
    for (uint32_t i = 1; i <= 500; i++) {
        PdirectFrame f;
        PdirectFence fence;
        PdirectChunkPlan plan = {.dwords = 64};
        for (uint32_t k = 0; k < N; k++) from[k] = i * 100000 + k;
        TRY(pdirect_frame_begin(&d, &plan, 1, &f));
        pdirect_copy(&f.chunk[0], scratch.gpu + 524288, scratch.gpu + 262144, N * 4);
        TRY(pdirect_submit(&f, 0, 0, &fence));
        TRY(pdirect_fence_wait(&d, fence, 2000));
        for (uint32_t k = 0; k < N; k++) stale += __atomic_load_n(&to[k], __ATOMIC_RELAXED) != i * 100000 + k;
    }
    say("  %u of %u words were stale after CPU to GPU to CPU", stale, 500u * N);
    return 1;
}
static int nops(uint32_t arg) {                      // P1.7: what padding costs the command processor
    (void)arg;
    if (!start(0)) return 0;
    static const uint32_t PAD[] = {0, 1000, 16384, 100000, 200000, 400000};
    for (int i = 0; i < 6; i++) {
        Range r = {0};
        for (int k = 0; k < 20; k++) {
            uint64_t t = small(PAD[i], NULL);
            if (!t) return 0;
            add(&r, t * 10);
        }
        say("  %6u dwords of NOP: min %.2f mean %.2f max %.2f us", PAD[i], RANGE(r));
    }
    return 1;
}
static int windows(uint32_t arg) {                   // P1.8: addresses and page-table units of a mapping
    static const struct { uint32_t mib; int low; } TRY_[] = {{2, 0}, {64, 0}, {1024, 0}, {2, 1}, {512, 1}};
    (void)arg;
    if (!start(0)) return 0;
    say("  low heap 0x%llx, main heap 0x%llx", (unsigned long long)d.sync.gpu, (unsigned long long)d.frame_words.gpu);
    for (int i = 0; i < 5; i++) {
        PdirectMem m = {0};
        uint64_t phys;
        int c0, g0, c1, g1, c2, g2;
        if (!plat_page_units(&c0, &g0) || !plat_map((uint64_t)TRY_[i].mib << 20, TRY_[i].low, &m, &phys) || !plat_page_units(&c1, &g1)) return 0;
        // the GPU must reach both ends
        PdirectFrame f;
        PdirectFence fence;
        PdirectChunkPlan plan = {.dwords = 64};
        TRY(pdirect_frame_begin(&d, &plan, 1, &f));
        pdirect_fill(&f.chunk[0], m.gpu, 64, 0x11223344), pdirect_fill(&f.chunk[0], m.gpu + m.size - 64, 64, 0x55667788);
        d.cfg.flags &= ~(uint32_t)PDIRECT_CHECK;     // the check knows the device's heaps only, and this memory is beside them
        PdirectResult sent = pdirect_submit(&f, 0, 0, &fence);
        d.cfg.flags = setup.flags;
        TRY(sent);
        TRY(pdirect_fence_wait(&d, fence, 2000));
        int ok = (uint32_t)load64(&m, 0) == 0x11223344 && (uint32_t)load64(&m, (uint32_t)(m.size - 64)) == 0x55667788;
        say("  %4u MiB %s at 0x%llx: %d CPU and %d GPU units, both ends %s", TRY_[i].mib, TRY_[i].low ? "low " : "main", (unsigned long long)m.gpu,
            c1 - c0, g1 - g0, ok ? "written" : "NOT WRITTEN");
        plat_unmap(&m, phys);
        if (!ok || !plat_page_units(&c2, &g2)) return 0;
        if (c2 != c0 || g2 != g0) say("  after unmapping: %d CPU and %d GPU units more than before", c2 - c0, g2 - g0);
    }
    return 1;
}

static int scene(DemoScene s, uint32_t seconds) {
    if (!start_demo()) return 0;
    uint64_t begin = plat_now_ns(), last = begin, report = begin, frames = 0, first = d.flips;
    PdirectStats was = d.stats;
    Range frame = {0}, gpu = {0}, record = {0};
    uint32_t slow = 0;
    do {
        PdirectMem color;
        uint64_t ns = 0;
        TRY(pdirect_display_acquire(&d, &color));
        // this slot's timestamps from last time are complete: frame_begin waited for them in the frame before
        uint32_t slot = d.frame_count % d.cfg.frames;
        if (d.frame_fence[slot].value) {
            TRY(pdirect_fence_wait(&d, d.frame_fence[slot], 2000));
            if (frames >= d.cfg.frames) add(&gpu, (load64(&demo.stamps, slot * 16 + 8) - load64(&demo.stamps, slot * 16)) * 10);
        }
        TRY(demo_frame(&demo, &d, s, color.gpu, (float)(plat_now_ns() - begin) / 1e9f, 3, 1, NULL, &ns));
        uint64_t now = plat_now_ns();
        if (frames++) add(&frame, now - last), slow += now - last > 20000000;
        add(&record, ns);
        last = now;
        if (now - report > 60000000000ull) report = now, say("  %llu frames, %u slow", (unsigned long long)frames, slow);
    } while (plat_now_ns() - begin < seconds * 1000000000ull || frames < 60);
    TRY(pdirect_fence_wait(&d, (PdirectFence){d.submitted}, 2000));
    uint64_t wait = plat_now_ns() + 1000000000;
    while (plat_display_shown() < (int64_t)d.flips - 1 && plat_now_ns() < wait) plat_sleep_us(1000);
    uint64_t n = d.stats.submits - was.submits;
    say("  %llu frames, %.2f a second; frame min %.0f mean %.0f max %.0f us, %u over 20 ms", (unsigned long long)frames,
        (double)frames * 1e9 / (double)(last - begin), RANGE(frame), slow);
    say("  GPU min %.1f mean %.1f max %.1f us; record 3 draws %.2f us; flush %.2f us; SubmitDcb %.2f us; %llu dwords a frame", RANGE(gpu),
        US(record.sum / record.n), US((d.stats.flush_ns - was.flush_ns) / n), US((d.stats.submit_ns - was.submit_ns) / n),
        (unsigned long long)((d.stats.dwords - was.dwords) / n));
    say("  flips submitted %llu, last shown %lld", (unsigned long long)(d.flips - first), (long long)plat_display_shown());
    return plat_display_shown() == (int64_t)d.flips - 1;
}
static int clear(uint32_t arg) { return scene(DEMO_CLEAR, arg ? arg : 3); }
static int triangle(uint32_t arg) { return scene(DEMO_TRIANGLE, arg ? arg : 5); }
static int gears(uint32_t arg) { return scene(DEMO_GEARS, arg ? arg : 10); }

// Gears with the flip's number in binary along the bottom, one 128 x 128 block a bit. Each frame looks at the buffer on
// screen: it must still hold its own number, so nothing wrote to it while it was shown.
static int counter(uint32_t seconds) {
    if (!start_demo()) return 0;
    const uint32_t across = (setup.width + 127) / 128, bits = across < 15 ? across : 15, row = (setup.height - 1) / 128;
    const uint64_t first = d.flips, begin = plat_now_ns();
    uint64_t last = begin, report = begin, frames = 0, looked = 0, wrong = 0, skipped = 0;
    int64_t seen = -1;
    int c0 = 0, g0 = 0, c1 = 0, g1 = 0;
    uint32_t slow = 0;
    Range frame = {0};
    if (!seconds) seconds = 5;
    plat_page_units(&c0, &g0);
    do {
        PdirectMem color;
        PdirectFrame f;
        TRY(pdirect_display_acquire(&d, &color));
        int64_t on = plat_display_shown();
        if (on >= (int64_t)first) {
            const PdirectMem *b = &d.display[on % PDIRECT_DISPLAY_BUFFERS];
            uint32_t n = 0;
            for (uint32_t i = 0; i < bits; i++) n |= (uint32_t)((load64(b, (row * across + i) << 16) & 0xffffff) == 0xffffff) << i;
            if (plat_display_shown() == on) looked++, wrong += n != ((uint32_t)on & ((1u << bits) - 1));
            if (seen >= 0 && on > seen + 1) skipped += (uint64_t)(on - seen - 1);
            seen = on;
        }
        uint32_t number = (uint32_t)d.flips;
        TRY(demo_frame(&demo, &d, DEMO_GEARS, color.gpu, (float)(plat_now_ns() - begin) / 1e9f, 3, 0, NULL, NULL));
        PdirectChunkPlan plan = {.dwords = 1024};
        TRY(pdirect_frame_begin(&d, &plan, 1, &f));
        for (uint32_t i = 0; i < bits; i++)
            pdirect_fill(&f.chunk[0], color.gpu + ((uint64_t)(row * across + i) << 16), 65536, number >> i & 1 ? 0xffffffff : 0xff000000);
        TRY(pdirect_submit(&f, 0, 1, NULL));
        uint64_t now = plat_now_ns();
        if (frames++) add(&frame, now - last), slow += now - last > 20000000;
        last = now;
        if (now - report > 60000000000ull) {
            report = now;
            say("  %llu frames, %u over 20 ms; %llu looks, %llu wrong", (unsigned long long)frames, slow, (unsigned long long)looked, (unsigned long long)wrong);
        }
    } while (plat_now_ns() - begin < seconds * 1000000000ull || frames < 60);
    TRY(pdirect_fence_wait(&d, (PdirectFence){d.submitted}, 2000));
    plat_page_units(&c1, &g1);
    say("  %llu frames, %.3f a second; frame min %.0f mean %.0f max %.0f us, %u over 20 ms", (unsigned long long)frames,
        (double)frames * 1e9 / (double)(last - begin), RANGE(frame), slow);
    say("  %llu looks at the buffer on screen, %llu wrong; %llu flips not seen between two looks", (unsigned long long)looked,
        (unsigned long long)wrong, (unsigned long long)skipped);
    say("  page-table units before and after: CPU %d %d, GPU %d %d", c0, c1, g0, g1);
    return looked && !wrong && c0 == c1 && g0 == g1;
}

static int image(uint32_t arg) {                     // one fixed frame of each scene, for tools/compare_image.py
    static const char *const NAME[] = {"clear.raw", "triangle.raw", "gears.raw"};
    (void)arg;
    if (!start_demo()) return 0;
    for (int s = 0; s < DEMO_COUNT_; s++) {
        PdirectMem color;
        PdirectFence fence;
        TRY(pdirect_display_acquire(&d, &color));
        TRY(demo_frame(&demo, &d, (DemoScene)s, color.gpu, 0.4f, 3, 1, &fence, NULL));
        TRY(pdirect_fence_wait(&d, fence, 2000));
        size_t n = (size_t)d.display_surface.bytes;
        if (setup.save && !setup.save(NAME[s], color.cpu, n)) return say("  could not save %s", NAME[s]), 0;
    }
    return 1;
}

static int draws(uint32_t arg) {                     // P1.2 and the gate: CPU cost of a draw, in place against a copy
    if (!start_demo()) return 0;
    uint32_t n = arg ? arg : 10000;
    Range in_place = {0}, copy = {0}, submit_ns = {0}, gpu = {0};
    if (demo_frame_dwords(n) + PREAMBLE_DWORDS_MAX + 2048 > FRAME_DWORDS) return say("  too many"), 0;
    static uint8_t staging[FRAME_DWORDS * 4];        // ordinary memory, where a driver would record first
    for (int i = 0; i < 12; i++) {
        PdirectMem color;
        PdirectFence fence;
        uint64_t ns = 0, s0 = d.stats.submit_ns + d.stats.flush_ns;
        TRY(pdirect_display_acquire(&d, &color));
        uint32_t slot = d.frame_count % d.cfg.frames;
        TRY(demo_frame(&demo, &d, DEMO_GEARS, color.gpu, 0, n, 1, &fence, &ns));
        if (i >= 3) add(&in_place, ns), add(&submit_ns, d.stats.submit_ns + d.stats.flush_ns - s0);
        TRY(pdirect_fence_wait(&d, fence, 5000));
        if (i >= 3) add(&gpu, (load64(&demo.stamps, slot * 16 + 8) - load64(&demo.stamps, slot * 16)) * 10);
        uint64_t t = plat_now_ns();                  // the GPU is idle: its command memory may be overwritten
        memcpy(d.frame_words.cpu + (uint64_t)slot * FRAME_DWORDS * 4, staging, demo_frame_dwords(n) * 4ull);
        if (i >= 3) add(&copy, plat_now_ns() - t);
    }
    double per = (double)(in_place.sum / in_place.n) / n;
    say("  %u draws with new matrices: %.1f ns a draw in place; flush and submit min %.1f mean %.1f max %.1f us", n, per, RANGE(submit_ns));
    say("  a copy of the same words would add %.1f us; GPU min %.0f mean %.0f max %.0f us", US(copy.sum / copy.n), RANGE(gpu));
    return per <= 250;
}
static int backends(uint32_t arg) {                  // P1.9: which render backends count pixels
    (void)arg;
    if (!start_demo()) return 0;
    PdirectFrame f;
    PdirectFence fence;
    PdirectMem color;
    PdirectChunkPlan plan = {.dwords = 4096, .labels = 2};
    memset(scratch.cpu + 8192, 0, 512);
    plat_flush_cpu(scratch.cpu + 8192, 512);
    TRY(pdirect_display_acquire(&d, &color));
    TRY(pdirect_frame_begin(&d, &plan, 1, &f));
    PdirectCmd *c = &f.chunk[0];
    pdirect_fill(c, color.gpu, d.display_surface.bytes, 0xff203040);
    pdirect_set_targets(c, &(PdirectTargets){.color[0] = {.surface = &d.display_surface, .gpu = color.gpu}});
    // count samples: enable, and one 16-byte slot for each backend at the begin and end address
    c->cur = emit_reg(c->cur, PKT_SET_CONTEXT_REG, CX_DB_COUNT_CONTROL, F_DB_COUNT_CONTROL__PERFECT_ZPASS_COUNTS(1) |
                      F_DB_COUNT_CONTROL__DISABLE_CONSERVATIVE_ZPASS_COUNTS(1) | F_DB_COUNT_CONTROL__ZPASS_ENABLE(1) |
                      F_DB_COUNT_CONTROL__SLICE_EVEN_ENABLE(1) | F_DB_COUNT_CONTROL__SLICE_ODD_ENABLE(1));   // without these two it counts 0
    for (int end = 0; end < 2; end++) {
        uint64_t at = scratch.gpu + 8192 + 8 * end;
        if (end) {
            const float rgba[4] = {0.2f, 0.9f, 0.4f, 1};
            pdirect_bind_pipeline(c, &demo.tri);
            pdirect_set_user(c, 0, PDIRECT_US_PUSH_INLINE, (const uint32_t *)(const void *)rgba, 4);
            pdirect_draw(c, 3);
        }
        uint32_t *w = c->cur;
        w[0] = PKT3(PKT_EVENT_WRITE, 3), w[1] = 0x15 | 1u << 8, w[2] = lo32(at), w[3] = hi32(at);
        c->cur += 4;
    }
    TRY(pdirect_submit(&f, 0, 1, &fence));
    TRY(pdirect_fence_wait(&d, fence, 2000));
    uint32_t found = 0;
    uint64_t total = 0;
    for (uint32_t i = 0; i < 32; i++) {
        uint64_t a = load64(&scratch, 8192 + i * 16), b = load64(&scratch, 8200 + i * 16);
        if (!(a >> 63) || !(b >> 63)) continue;
        found++, total += b - a;
        say("  backend %2u: %llu samples", i, (unsigned long long)(b - a));
    }
    say("  %u backends, %llu samples of a triangle that covers %u", found, (unsigned long long)total, setup.width * setup.height / 8);
    return found && total;
}

static int step_nvn2(uint32_t arg) {                 // M6 gate 2: game-free pdirect_nvn2 op-log scene. arg: 2 keep_l2 and cull, 4 rbplus
    if (!start_demo()) return 0;
    Nvn2SceneResult res;
    int ok = nvn2_scene_run(&d, setup.width, setup.height, 1, (int)(arg & 14), NULL, &res);
    say("  %ux%u: %u/%u probes ok (%u wrong), %llu draws, %llu skipped, %.1f us record%s%s",
        res.width, res.height, res.pixels_checked - res.pixels_wrong, res.pixels_checked, res.pixels_wrong,
        (unsigned long long)res.stats.draws,
        (unsigned long long)(res.stats.skipped_draws + res.stats.skipped_ops),
        (double)res.stats.record_ns / 1000.0,
        res.error[0] ? "; error: " : "", res.error);
    return ok;
}

static int step_copies(uint32_t arg) {               // copies between textures and buffers, byte by byte
    (void)arg;
    char why[256] = "";
    if (!start_demo()) return 0;
    const int bad = copies_run(&d, why, sizeof why);
    say("  %s", bad ? why : "all copies are right");
    return !bad;
}

static int small_size(uint32_t arg) { return setup.width = arg ? arg : 320, setup.height = setup.width * 9 / 16, 1; }   // the next steps at the PC's size
static int split_memory(uint32_t arg) { return plat_split = arg * 65536, 1; }   // the next steps' memory in pieces of so many times 64 KiB
static const struct { const char *name; int (*fn)(uint32_t); } STEPS[] = {
    {"hello", hello}, {"submit", submit}, {"suspend", suspend}, {"stamps", stamps}, {"commands", commands}, {"data", data}, {"nops", nops},
    {"windows", windows}, {"clear", clear}, {"triangle", triangle}, {"gears", gears}, {"image", image}, {"counter", counter},
    {"draws", draws}, {"backends", backends},
    {"texels", step_texels}, {"sample", step_sample}, {"targets", step_targets}, {"blend", step_blend}, {"depth", step_depth}, {"barriers", step_barriers},
    {"small", small_size}, {"slots", step_slots}, {"varied", step_varied}, {"compute", step_compute}, {"hazards", step_hazards}, {"vfetch", step_vfetch}, {"culling", step_culling},
    {"indirect", step_indirect}, {"multi", step_multi}, {"restart", step_restart}, {"nan", step_nan}, {"mesh", step_mesh}, {"tasks", step_tasks}, {"acb", step_acb}, {"split", split_memory}, {"memory", step_memory}, {"sparse", step_sparse},
    {"nvn2", step_nvn2}, {"copies", step_copies}, {"replay", step_replay}, {"pictures", step_pictures}, {"frames", step_frames}, {"unchecked", step_unchecked},
    {"nomesh", step_nomesh}, {"spans", step_spans}, {"keepl2", step_keepl2}, {"cull", step_cull}, {"rbplus", step_rbplus}, {"likegame", step_likegame}, {"sums", step_sums}, {"narrow", step_narrow}, {"leaveout", step_leaveout}, {"cutto", step_cutto}, {"memat", step_memat}, {"mempages", step_mempages}, {"spotat", step_spotat}, {"spotsafter", step_spotsafter}, {"spotsof", step_spotsof}, {"spotsize", step_spotsize}, {"cropat", step_cropat}, {"cropsize", step_cropsize}, {"nohtile", step_nohtile}, {"passes", step_passes}, {"look", step_look}, {"pixel", step_pixel}, {"stepping", step_stepping}, {"stepfrom", step_stepfrom},
};

int probes_run(const char *s, const ProbeSetup *with) {
    int failed = 0;
    setup = *with;
    while (*s) {
        while (*s == ' ' || *s == '\n' || *s == '\r') s++;
        size_t n = 0;
        while ((s[n] >= 'a' && s[n] <= 'z') || (n && s[n] >= '0' && s[n] <= '9')) n++;
        if (!*s) break;
        const char *name = s;
        uint32_t arg = 0;
        s += n;
        if (*s == ':') for (s++; *s >= '0' && *s <= '9'; s++) arg = arg * 10 + (uint32_t)(*s - '0');
        size_t i = 0;
        while (i < sizeof STEPS / sizeof *STEPS && (strlen(STEPS[i].name) != n || strncmp(STEPS[i].name, name, n))) i++;
        if (!n || i == sizeof STEPS / sizeof *STEPS) return say("unknown step at \"%.20s\"", name), failed + 1;
        say("[%s:%u] start", STEPS[i].name, arg);
        int ok = STEPS[i].fn(arg);
        say("[%s:%u] %s", STEPS[i].name, arg, ok ? "ok" : "FAILED");
        failed += !ok;
        if (!ok && is_open && !pdirect_fence_done(&d, (PdirectFence){d.submitted})) return say("the GPU is not idle: stopping here"), failed;
    }
    if (is_open) pdirect_close(&d);
    is_open = 0, memset(&demo, 0, sizeof demo), surfaces_reset();
    say("done, %d failed", failed);
    return failed;
}

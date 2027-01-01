// M4, optional: does a compute queue beside the graphics queue take work from homebrew? docs/hardware-findings.md section 5
// says what was known before: the call's shape from two sources, one label-only run by someone else, and that queue 0x1f crashes.
#include "rig.h"
#include "../src/platform/platform.h"

enum { QUEUE = 0x20, GROUPS_X = 4, GROUPS_Y = 2, GROUPS_Z = 2, COUNT = GROUPS_X * GROUPS_Y * GROUPS_Z, BASE = 2016 };
enum { AT_DIRECT = 0, AT_END = 64, AT_OUT = 4096, AT_WORDS = 65536, WORDS_MAX = 1024 };       // inside `scratch`

static uint32_t peek(uint64_t at) { return __atomic_load_n((const uint32_t *)(const void *)(scratch.cpu + at), __ATOMIC_ACQUIRE); }
static uint32_t *put(uint32_t *w, uint64_t at, uint32_t value) {     // the command processor writes a word itself
    const uint64_t to = scratch.gpu + at;
    *w++ = PKT3(PKT_WRITE_DATA, 4), *w++ = 5u << 8 | 1u << 20, *w++ = lo32(to), *w++ = hi32(to), *w++ = value;
    return w;
}
static int wait_for(uint64_t at, uint32_t value, uint32_t ms, uint64_t since, const char *what) {
    while (peek(at) != value) {
        if (plat_now_ns() - since > ms * 1000000ull) return 0;
        plat_sleep_us(50);
    }
    say("    %s after %.0f us", what, (double)(plat_now_ns() - since) / 1000);
    return 1;
}
// Graphics must go on as before, whatever the compute queue did.
static int graphics_alive(PdirectFrame *f) {
    PdirectFence fence;
    TRY(pdirect_submit(f, 0, 0, &fence));
    TRY(pdirect_fence_wait(&d, fence, 3000));
    say("    the graphics queue still works");
    return 1;
}

int step_acb(uint32_t what) {                        // 1: labels only; 2: one dispatch, too
    static const uint16_t REGS[][2] = {
        {SH_COMPUTE_START_X, 0}, {SH_COMPUTE_START_Y, 0}, {SH_COMPUTE_START_Z, 0}, {SH_COMPUTE_PIPELINESTAT_ENABLE, 0}, {SH_COMPUTE_PERFCOUNT_ENABLE, 0},
        {SH_COMPUTE_DESTINATION_EN_SE0, 0xffff}, {SH_COMPUTE_DESTINATION_EN_SE1, 0xffff}, {SH_COMPUTE_DESTINATION_EN_SE2, 0}, {SH_COMPUTE_DESTINATION_EN_SE3, 0},
        {SH_COMPUTE_USER_ACCUM_0, 0}, {SH_COMPUTE_USER_ACCUM_1, 0}, {SH_COMPUTE_USER_ACCUM_2, 0}, {SH_COMPUTE_USER_ACCUM_3, 0}, {SH_COMPUTE_DISPATCH_TUNNEL, 0}};
    PdirectPipeline fill;
    PdirectFrame f;
    char err[200] = "";
    if (what != 1 && what != 2) return say("  acb:1 writes labels, acb:2 dispatches"), 0;
    if (!start(0) || (what == 2 && !load_compute("fill", &fill))) return 0;
    TRY(pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 256, .table_bytes = 256}, 1, &f));
    memset(scratch.cpu, 0, AT_WORDS), pdirect_mem_flush(&scratch);
    uint32_t *const words = (uint32_t *)(void *)(scratch.cpu + AT_WORDS), *w = put(words, AT_DIRECT, 0x600d0001);
    if (what == 2) {
        for (size_t i = 0; i < sizeof REGS / sizeof *REGS; i++) w = emit_reg(w, PKT_SET_SH_REG, REGS[i][0], REGS[i][1] == 0xffff ? ~0u : REGS[i][1]);
        w = emit_acquire(w, ACQUIRE_GCR_ALL);        // the CPU has just written the tables and the code
        // The library records for the graphics queue. The packets of a dispatch are the same, so take them from there.
        PdirectCmd *c = &f.chunk[0];
        bind_compute(c, &fill, scratch.gpu + AT_OUT, 4096, (const uint32_t[]){GROUPS_X, GROUPS_Y, BASE}, 3);
        pdirect_dispatch(c, GROUPS_X, GROUPS_Y, GROUPS_Z);
        if (c->error) return say("  recording: %s", pdirect_result_name(c->error)), 0;
        const size_t n = (size_t)(c->cur - c->begin);
        memcpy(w, c->begin, n * 4), w += n, c->cur = c->begin;
        plat_flush_cpu(c->table_cpu, c->table_used);
    }
    w = emit_release(w, EVENT_BOTTOM_TS, RELEASE_GCR_ALL, 1, scratch.gpu + AT_END, 0x600d0002);
    const uint32_t n = (uint32_t)(w - words);
    // The checker knows the graphics queue, where work follows the preamble. Give it a copy that has one.
    static uint32_t copy[PREAMBLE_DWORDS_MAX + WORDS_MAX];
    if (n > WORDS_MAX) return say("  %u dwords", n), 0;
    const uint32_t before = pdirect_preamble(&d, copy);
    memcpy(copy + before, words, n * 4ull);
    if (!pm4_check(copy, before + n - 8, pdirect_memory_mapped, &d, err, sizeof err)) return say("  %u dwords: %s", n, err), 0;
    plat_flush_cpu(words, n * 4ull);

    say("  submitting %u dwords to queue 0x%x", n, QUEUE);      // logged first: the call may not come back
    const uint64_t t0 = plat_now_ns();
    if (!plat_submit_compute(QUEUE, &(PdirectMem){(uint8_t *)words, scratch.gpu + AT_WORDS, n * 4ull}, n, err, sizeof err))
        return say("  refused: %s", err), graphics_alive(&f), 0;
    say("    the call returned after %.0f us", (double)(plat_now_ns() - t0) / 1000);
    int ok = wait_for(AT_DIRECT, 0x600d0001, 100, t0, "first label");
    if (!ok) {
        say("    no label after 100 ms; now a suspend point");
        plat_suspend_point();
        ok = wait_for(AT_DIRECT, 0x600d0001, 1000, t0, "first label");
    }
    if (!ok) return say("  the queue never started"), graphics_alive(&f), 0;
    if (!wait_for(AT_END, 0x600d0002, 1000, t0, "end of the work")) return say("  the queue started and never finished"), graphics_alive(&f), 0;
    if (what == 2 && !setup.no_gpu) {
        uint32_t bad = peek(AT_OUT) != COUNT * 64;
        for (uint32_t g = 0; g < 1023; g++) bad += peek(AT_OUT + 4 + 4ull * g) != (g < COUNT ? 2016 + 64 * BASE : 0);
        say("    %u of %u threads ran, %u words wrong", peek(AT_OUT), COUNT * 64, bad);
        ok = !bad;
    }
    return graphics_alive(&f) && ok;
}

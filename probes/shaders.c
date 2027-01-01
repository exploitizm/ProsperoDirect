// M3: probes for the shader compiler's assumptions. `hazards` runs hand-written programs, `culling` compiled ones from
// tests/compute/gen.py (cull_off, cull_on and cull_ps.agcsh in /data/pagc).
#include "rig.h"

#include "hazard_exec0.cs.h"
#include "hazard_exec1.cs.h"
#include "hazard_smem0.cs.h"
#include "hazard_smem1.cs.h"
#include "hazard_vmem0.cs.h"
#include "hazard_vmem1.cs.h"
#include "vfetch.cs.h"
#include "vfetch1.cs.h"
#include "vfetch2.cs.h"

// Two of GFX10.1's hazards, each without and with the instruction that prevents it (shaders/hazard.inc).
int step_hazards(uint32_t only) {                    // 0: all; n: program n - 1 alone
    enum { GROUPS = 256, WORDS = GROUPS * 64, IN = 2048, LOOPS = 1024, MARK = 0xa5 };
    static const struct { const char *name; const void *p; size_t n; int fixed; } RUN[] = {
        {"vector load, scalar write", SH_HAZARD_VMEM0_CS, sizeof SH_HAZARD_VMEM0_CS, 0}, {"  with the work-around", SH_HAZARD_VMEM1_CS, sizeof SH_HAZARD_VMEM1_CS, 1},
        {"vector load, mask write", SH_HAZARD_EXEC0_CS, sizeof SH_HAZARD_EXEC0_CS, 0}, {"  with the work-around", SH_HAZARD_EXEC1_CS, sizeof SH_HAZARD_EXEC1_CS, 1},
        {"scalar load, vector write", SH_HAZARD_SMEM0_CS, sizeof SH_HAZARD_SMEM0_CS, 0}, {"  with the work-around", SH_HAZARD_SMEM1_CS, sizeof SH_HAZARD_SMEM1_CS, 1}};
    if (!start(0)) return 0;
    PdirectMem in, out;
    int ok = 1;
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, IN * 4, 4096, &in));
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, WORDS * 4, 4096, &out));
    for (uint32_t i = 0; i < IN; i++) memcpy(in.cpu + i * 4, &i, 4);
    pdirect_mem_flush(&in);
    for (uint32_t k = only ? only - 1 : 0; k < (only ? only : 6) && k < 6; k++) {
        PdirectShaderCode code;
        PdirectPipeline p;
        PdirectFrame f;
        PdirectFence fence;
        TRY(pdirect_shader_load(&d, RUN[k].p, RUN[k].n, &code));
        TRY(pdirect_compute_pack(&d, &code, &p));
        memset(out.cpu, 0, out.size), pdirect_mem_flush(&out);
        TRY(pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 512, .table_bytes = 256, .labels = 1}, 1, &f));
        PdirectCmd *c = &f.chunk[0];
        uint32_t low = 0, *t = pdirect_table(c, 32, 32, &low);
        pdirect_buffer_desc(t, in.gpu, 0, (uint32_t)in.size), pdirect_buffer_desc(t + 4, out.gpu, 0, (uint32_t)out.size);
        pdirect_bind_pipeline(c, &p);
        pdirect_set_user(c, PDIRECT_STAGE_CS, PDIRECT_US_TABLE_RES, &low, 1);
        pdirect_dispatch(c, GROUPS, 1, 1);
        pdirect_full_barrier(c);
        const uint64_t begun = plat_now_ns();
        TRY(pdirect_submit(&f, 0, 0, &fence));
        TRY(pdirect_fence_wait(&d, fence, 3000));
        const unsigned ms = (unsigned)((plat_now_ns() - begun) / 1000000);
        if (setup.no_gpu) continue;
        uint64_t wrong = 0;
        uint32_t threads = 0, missing = 0;
        for (uint32_t i = 0; i < WORDS; i++) {
            uint32_t v;
            memcpy(&v, out.cpu + i * 4, 4);
            if (v >> 24 != MARK) missing++;
            else wrong += v & 0xffffff, threads += (v & 0xffffff) != 0;
        }
        say("  %-26s %llu of %llu reads wrong, in %u threads; %u threads left no result (%u ms)", RUN[k].name, (unsigned long long)wrong, (unsigned long long)WORDS * LOOPS, threads, missing, ms);
        if (missing || (RUN[k].fixed && wrong)) ok = 0;       // without the work-around either result is an answer
    }
    return ok;
}

// Where may a vertex attribute lie? For every kind of format, each address modulo 8 is read in one load and one component at a time.
int step_vfetch(uint32_t arg) {
    (void)arg;
    enum { N = 64, BYTES = 4096 };
    static const struct { const char *name; uint8_t format, one, parts, size; } F[] = {     // one: the format of a component
        {"R8", PDIRECT_FORMAT_R8_UINT, 0, 1, 1}, {"RG8", PDIRECT_FORMAT_RG8_UINT, PDIRECT_FORMAT_R8_UINT, 2, 1}, {"RGBA8", PDIRECT_FORMAT_RGBA8_UINT, PDIRECT_FORMAT_R8_UINT, 4, 1},
        {"R16", PDIRECT_FORMAT_R16_UINT, 0, 1, 2}, {"RG16", PDIRECT_FORMAT_RG16_UINT, PDIRECT_FORMAT_R16_UINT, 2, 2}, {"RGBA16", PDIRECT_FORMAT_RGBA16_UINT, PDIRECT_FORMAT_R16_UINT, 4, 2},
        {"R32", PDIRECT_FORMAT_R32_UINT, 0, 1, 4}, {"RG32", PDIRECT_FORMAT_RG32_UINT, 0, 2, 4}, {"RGB32", PDIRECT_VERTEX_RGB32_UINT, 0, 3, 4}, {"RGBA32", PDIRECT_FORMAT_RGBA32_UINT, 0, 4, 4}};
    static const struct { const void *p; size_t n; } CODE[3] = {{SH_VFETCH_CS, sizeof SH_VFETCH_CS}, {SH_VFETCH1_CS, sizeof SH_VFETCH1_CS}, {SH_VFETCH2_CS, sizeof SH_VFETCH2_CS}};
    if (!start(0)) return 0;
    PdirectPipeline p[3];
    PdirectMem in, out;
    int ok = 1;
    for (int i = 0; i < 3; i++) {
        PdirectShaderCode code;
        TRY(pdirect_shader_load(&d, CODE[i].p, CODE[i].n, &code));
        TRY(pdirect_compute_pack(&d, &code, &p[i]));
    }
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, BYTES, 4096, &in));
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, 8 * N * 16, 4096, &out));
    for (uint32_t i = 0; i < BYTES; i++) in.cpu[i] = (uint8_t)(i * 167 + (i >> 8) * 59 + 13);
    pdirect_mem_flush(&in);
    for (size_t k = 0; k < sizeof F / sizeof *F; k++)
        for (int parts = 0; parts < (F[k].one ? 2 : 1); parts++) {
            const uint32_t size = F[k].parts * F[k].size, stride = size + 1;    // so 64 vertices from each of 8 places meet every address
            uint32_t right[8] = {0}, wrong[8] = {0};
            PdirectFrame f;
            PdirectFence fence;
            memset(out.cpu, 0xee, out.size), pdirect_mem_flush(&out);
            TRY(pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 1024, .table_bytes = 1024, .labels = 1}, 1, &f));
            PdirectCmd *c = &f.chunk[0];
            pdirect_bind_pipeline(c, &p[parts ? F[k].size : 0]);
            for (uint32_t from = 0; from < 8; from++) {
                uint32_t low = 0, *t = pdirect_table(c, 32, 32, &low);
                if (!t || !pdirect_vertex_desc(t, parts ? F[k].one : F[k].format, in.gpu + from, stride, BYTES - from)) return 0;
                pdirect_buffer_desc(t + 4, out.gpu + from * N * 16, 0, N * 16);
                pdirect_set_user(c, PDIRECT_STAGE_CS, PDIRECT_US_TABLE_RES, &low, 1);
                pdirect_dispatch(c, 1, 1, 1);
            }
            pdirect_full_barrier(c);
            TRY(pdirect_submit(&f, 0, 0, &fence));
            TRY(pdirect_fence_wait(&d, fence, 3000));
            if (setup.no_gpu) continue;
            for (uint32_t from = 0; from < 8; from++)
                for (uint32_t i = 0; i < N; i++) {
                    const uint32_t at = from + i * stride;
                    uint32_t got[4];
                    int same = 1;
                    memcpy(got, out.cpu + (from * N + i) * 16, 16);
                    for (uint32_t q = 0; q < F[k].parts; q++) {
                        uint32_t want = 0;
                        memcpy(&want, in.cpu + at + q * F[k].size, F[k].size);
                        same &= got[q] == want;
                    }
                    if (same) right[at & 7]++; else wrong[at & 7]++;
                }
            char seen[9] = {0};
            for (int i = 0; i < 8; i++) seen[i] = !wrong[i] ? '.' : right[i] ? '?' : 'X', ok &= !parts || F[k].size == 1 || i & 1 || !wrong[i];
            say("  %-7s %-22s address & 7 = 0..7: %s", F[k].name, parts ? "one component a load" : "in one load", seen);
        }
    return ok;
}

// The same triangles through a vertex shader that culls and one that leaves it to the hardware: the pictures must be equal.
int step_culling(uint32_t only) {                    // 1: only the shader without culling
    enum { W = 1920, H = 1080, TRIANGLES = 60000, CASES = 6 };
    static uint8_t file[3][16384];
    static const char *const NAME[] = {"cull_off.agcsh", "cull_on.agcsh", "cull_ps.agcsh"};
    static const struct { const char *name; uint8_t front, back, cw, flip, force; } CASE[CASES] = {
        {"no faces", 0, 0, 0, 0, 0}, {"back faces", 0, 1, 0, 0, 0}, {"front faces, clockwise", 1, 0, 1, 0, 0}, {"back faces, flipped", 0, 1, 0, 1, 0}, {"both faces", 1, 1, 0, 0, 0},
        {"shader told to drop all", 0, 0, 0, 0, 1}};   // the proof that the shader culls: only its picture is empty
    if (!start(0)) return 0;
    PdirectShaderCode code[3];
    for (int i = 0; i < 3; i++) {
        const int n = setup.load ? setup.load(NAME[i], file[i], sizeof file[i]) : -1;
        if (n <= 0) return say("  %s is missing", NAME[i]), 0;
        TRY(pdirect_shader_load(&d, file[i], (size_t)n, &code[i]));
    }
    PdirectSurface s;
    PdirectMem image[2];
    if (!pdirect_surface_layout(&(PdirectSurfaceDesc){.format = PDIRECT_FORMAT_RGBA8_UNORM, .mips = 1, .samples = 1, .width = W, .height = H, .depth = 1}, &s)) return 0;
    for (int i = 0; i < 2; i++) TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, s.bytes, s.align, &image[i]));
    int ok = 1;
    for (int k = 0; k < CASES; k++) {
        uint64_t ns[2] = {0, 0};
        for (int on = 0; on < (only == 1 ? 1 : 2); on++) {
            PdirectPipeline p;
            PdirectFrame f;
            PdirectFence fence;
            TRY(pdirect_pipeline_pack(&d, &(PdirectPipelineDesc){.vs = &code[on], .ps = &code[2], .cull_front = CASE[k].front, .cull_back = CASE[k].back, .front_cw = CASE[k].cw}, &p));
            TRY(pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 2048, .labels = 2}, 1, &f));
            PdirectCmd *c = &f.chunk[0];
            const float y = CASE[k].flip ? (float)H : 0, h = CASE[k].flip ? -(float)H : (float)H;
            pdirect_fill(c, image[on].gpu, s.bytes, 0);
            pdirect_set_targets(c, &(PdirectTargets){.color[0] = {.surface = &s, .gpu = image[on].gpu}});
            pdirect_set_viewport(c, 0, y, W, h, 0, 1);
            pdirect_bind_pipeline(c, &p);
            pdirect_set_cull(c, 0, y, W, h, 1);
            if (on && CASE[k].force) pdirect_set_user(c, PDIRECT_STAGE_VS, PDIRECT_US_NGG_CULL, &(uint32_t){3}, 1);
            pdirect_timestamp(c, scratch.gpu);
            pdirect_draw(c, TRIANGLES * 3);
            pdirect_full_barrier(c);
            pdirect_timestamp(c, scratch.gpu + 8);
            TRY(pdirect_submit(&f, 0, 0, &fence));
            TRY(pdirect_fence_wait(&d, fence, 3000));
            uint64_t t[2];
            memcpy(t, scratch.cpu, 16), ns[on] = (t[1] - t[0]) * 10;
        }
        if (setup.no_gpu) continue;
        uint32_t differ = 0, drawn[2] = {0, 0};
        for (uint32_t y = 0; y < H; y++)
            for (uint32_t x = 0; x < W; x++) {
                uint32_t v[2] = {0, 0};
                for (int i = 0; i < 2; i++) memcpy(&v[i], image[i].cpu + pdirect_surface_offset(&s, 0, 0, x, y, 0, 0), 4), drawn[i] += v[i] != 0;
                if (v[0] != v[1] && only != 1 && !differ++ && !CASE[k].force) say("  %s: at %u,%u %08x, without culling %08x", CASE[k].name, x, y, v[1], v[0]);
            }
        say("  %-24s %u pixels drawn, %u differ; %u us, %u us with culling", CASE[k].name, drawn[0], differ, (unsigned)(ns[0] / 1000), (unsigned)(ns[1] / 1000));
        const int empty = CASE[k].front && CASE[k].back;
        if ((drawn[0] == 0) != empty || (only != 1 && (CASE[k].force ? drawn[1] != 0 : differ != 0))) ok = 0;
    }
    return ok;
}

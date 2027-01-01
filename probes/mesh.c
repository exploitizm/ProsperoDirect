// M4: arguments from GPU memory, mesh shaders and task shaders. /data/pagc/mesh.bin comes from tests/mesh/gen.py.
#include "rig.h"

#include "../tests/mesh/file.h"

enum { W = 1920, H = 1080, ACROSS = 32, DOWN = 20, PATCHES = ACROSS * DOWN, VERTICES = 96 };

static struct { _Alignas(8) uint8_t data[1 << 18]; size_t size; } bin;
static int load_shader(const char *name, PdirectShaderCode *out) {
    if (!bin.size) {
        const int n = setup.load ? setup.load("mesh.bin", bin.data, sizeof bin.data) : -1;
        if (n <= 0) return say("  mesh.bin is missing"), 0;
        bin.size = (size_t)n;
    }
    size_t n;
    const void *p = mesh_file(bin.data, bin.size, name, &n);
    if (!p) return say("  mesh.bin is damaged or has no %s", name), 0;
    TRY(pdirect_shader_load(&d, p, n, out));
    return 1;
}
int load_compute(const char *name, PdirectPipeline *out) {
    PdirectShaderCode code;
    if (!load_shader(name, &code)) return 0;
    TRY(pdirect_compute_pack(&d, &code, out));
    return 1;
}
static uint32_t word(const PdirectMem *m, uint64_t i) { return __atomic_load_n((const uint32_t *)(const void *)m->cpu + i, __ATOMIC_ACQUIRE); }

// A compute pipeline with one storage buffer and push constants
void bind_compute(PdirectCmd *c, const PdirectPipeline *p, uint64_t buffer, uint32_t bytes, const uint32_t *push, uint32_t n) {
    uint32_t low, *t = pdirect_table(c, 16, 16, &low);
    if (!t) return;
    pdirect_buffer_desc(t, buffer, 0, bytes);
    pdirect_bind_pipeline(c, p);
    pdirect_set_user(c, PDIRECT_STAGE_CS, PDIRECT_US_TABLE_RES, &low, 1);
    pdirect_set_push(c, PDIRECT_STAGE_CS, push, n);
}

// Every round, a shader writes the size of the next dispatch over the last one's. What ran is counted.
int step_indirect(uint32_t what) {                   // 0: with and without the barrier; 2: the shader asks for the group count, too
    enum { ROUNDS = 128, WORDS = 256, SPIN = 20000 };
    PdirectPipeline args, fill;
    PdirectMem out, arg;
    int ok = 1;
    if (!start(0) || !load_compute("args", &args) || !load_compute(what == 2 ? "fill_count" : "fill", &fill)) return 0;
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, ROUNDS * WORDS * 4, 4096, &out));
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, 4096, 4096, &arg));
    for (int skip = 0; skip < (what == 2 ? 1 : 2); skip++) {
        PdirectFrame f;
        PdirectFence fence;
        memset(out.cpu, 0, out.size), pdirect_mem_flush(&out);
        memset(arg.cpu, 0, arg.size), pdirect_mem_flush(&arg);
        TRY(pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 256 * ROUNDS, .table_bytes = 32 * ROUNDS + 256}, 1, &f));
        PdirectCmd *c = &f.chunk[0];
        uint32_t size[ROUNDS][3];
        for (uint32_t r = 0; r < ROUNDS; r++) {
            size[r][0] = r * 7 % 9, size[r][1] = 1 + r % 4, size[r][2] = r % 11 == 5 ? 0 : 1 + r / 3 % 5;      // some of them nothing at all
            bind_compute(c, &args, arg.gpu, 64, (const uint32_t[]){size[r][0], size[r][1], size[r][2], SPIN}, 4);
            pdirect_dispatch(c, 1, 1, 1);
            if (!skip) pdirect_barrier(c, PDIRECT_ACCESS_SHADER_WRITE, PDIRECT_ACCESS_INDIRECT);
            bind_compute(c, &fill, out.gpu + r * WORDS * 4, WORDS * 4, (const uint32_t[]){size[r][0], size[r][1], r}, 3);
            pdirect_dispatch_indirect(c, arg.gpu);
            if (!skip) pdirect_barrier(c, PDIRECT_ACCESS_SHADER_WRITE, PDIRECT_ACCESS_SHADER_WRITE);
        }
        pdirect_barrier(c, PDIRECT_ACCESS_SHADER_WRITE, PDIRECT_ACCESS_COPY_READ);
        const uint64_t t0 = plat_now_ns();
        TRY(pdirect_submit(&f, 0, 0, &fence));
        TRY(pdirect_fence_wait(&d, fence, 3000));
        const unsigned us = (unsigned)((plat_now_ns() - t0) / 1000);
        if (setup.no_gpu) continue;
        uint32_t wrong = 0, first = 0;
        for (uint32_t r = 0; r < ROUNDS; r++) {
            const uint32_t groups = size[r][0] * size[r][1] * size[r][2];
            uint32_t bad = word(&out, r * WORDS) != groups * 64;
            for (uint32_t g = 0; g + 1 < WORDS; g++) bad += word(&out, r * WORDS + 1 + g) != (g < groups ? 2016 + 64 * r : 0);
            if (bad && !wrong++) first = r;
        }
        say("  %s barrier%s: %u of %u rounds wrong (%u us)", skip ? "without" : "with", what == 2 ? ", with the group count" : "", wrong, ROUNDS, us);
        if (wrong) say("    round %u of %u x %u x %u groups ran %u threads", first, size[first][0], size[first][1], size[first][2], word(&out, first * WORDS));
        if (wrong && !skip) ok = 0;
    }
    return ok;
}

// ---- the scene of tests/mesh, drawn in several ways ----

static PdirectSurface surface;
static PdirectMem image[2];
static PdirectShaderCode frag;
static int scene_open(void) {
    if (!start(0) || !load_shader("frag", &frag)) return 0;
    if (!pdirect_surface_layout(&(PdirectSurfaceDesc){.format = PDIRECT_FORMAT_RGBA8_UNORM, .mips = 1, .samples = 1, .width = W, .height = H, .depth = 1}, &surface)) return 0;
    for (int i = 0; i < 2; i++) TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, surface.bytes, surface.align, &image[i]));
    return 1;
}
static uint8_t clamped;                              // the next pipeline does not clip at the near and far plane
static uint8_t strips;                               // the next pipeline draws strips that an index of all ones ends
static int load_graphics(const char *name, PdirectPipeline *out) {
    const int careful = !strcmp(name, "meshcareful");                 // meshloose, but no group starts before there is room for its output
    const int broken = !strcmp(name, "meshbroken") ? 64 : !strcmp(name, "meshhalf") ? 256 : 0;    // meshwaste with other PA_SC_NGG_MODE_CNTL
    const int roomy = !strcmp(name, "meshroomy");                     // meshloose, but the GPU is told of up to 64 vertices a group
    PdirectShaderCode code;
    PdirectShReg regs[48];
    if (!load_shader(broken ? "meshwaste" : careful || roomy ? "meshloose" : name, &code)) return 0;
    if (careful || roomy || broken) {
        if (code.info.reg_count > 47) return 0;
        for (uint32_t i = 0; i < code.info.reg_count; i++) {
            regs[i] = code.info.regs[i];
            if (roomy && regs[i].space == SPACE_CX && regs[i].offset == CX_GE_MAX_OUTPUT_PER_SUBGROUP) regs[i].value = 64;
            if (careful && regs[i].space == SPACE_UC && regs[i].offset == UC_GE_PC_ALLOC) regs[i].value = 0;
        }
        if (broken) {                                                  // the preamble says 512, AMD's PAL 256 for this family
            regs[code.info.reg_count] = code.info.regs[0];
            regs[code.info.reg_count].space = SPACE_CX, regs[code.info.reg_count].offset = CX_PA_SC_NGG_MODE_CNTL;
            regs[code.info.reg_count++].value = (uint32_t)broken;
        }
        code.info.regs = regs;
        if (careful) code.info.program.scratch_bytes_per_wave = 1024;       // the pipeline leaves late allocation off with scratch
    }
    // The library refuses mesh shaders with 64-thread waves until the steps mesh:64 and tasks:64 have passed on a console.
    if (code.info.header.api_stage == PDIRECT_API_MESH) code.info.header.wave_size = 32;
    TRY(pdirect_pipeline_pack(&d, &(PdirectPipelineDesc){.vs = &code, .ps = &frag, .topology = strips ? PDIRECT_TRIANGLE_STRIP : 0, .restart = strips, .depth_clamp = clamped}, out));
    return 1;
}
static void target(PdirectCmd *c, int i) {
    pdirect_fill(c, image[i].gpu, surface.bytes, 0);
    pdirect_barrier(c, PDIRECT_ACCESS_COPY_WRITE, PDIRECT_ACCESS_COLOR);
    pdirect_set_targets(c, &(PdirectTargets){.color[0] = {.surface = &surface, .gpu = image[i].gpu}});
}
static void bind_scene(PdirectCmd *c, const PdirectPipeline *p, uint32_t down, uint32_t only, uint32_t seed) {
    static const uint32_t zero = 0;
    pdirect_bind_pipeline(c, p);
    pdirect_set_push(c, PDIRECT_STAGE_VS, (const uint32_t[]){ACROSS, down, only, seed}, 4);
    if (p->api_stage != PDIRECT_API_VS) return;
    pdirect_set_user(c, PDIRECT_STAGE_VS, PDIRECT_US_BASE_VERTEX, &zero, 1);
    if (p->dwords[PDIRECT_STAGE_VS][PDIRECT_US_START_INSTANCE]) pdirect_set_user(c, PDIRECT_STAGE_VS, PDIRECT_US_START_INSTANCE, &zero, 1);
    if (p->dwords[PDIRECT_STAGE_VS][PDIRECT_US_DRAW_ID]) pdirect_set_user(c, PDIRECT_STAGE_VS, PDIRECT_US_DRAW_ID, &zero, 1);
}
static int finish(PdirectFrame *f, uint32_t *us) {
    PdirectFence fence;
    pdirect_full_barrier(&f->chunk[0]);
    const uint64_t t0 = plat_now_ns();
    TRY(pdirect_submit(f, 0, 0, &fence));
    TRY(pdirect_fence_wait(&d, fence, 3000));
    if (us) *us = (uint32_t)((plat_now_ns() - t0) / 1000);
    return 1;
}
// image 1 against image 0, the picture of the vertex shader
static int same(const char *name, uint32_t us, int may_be_empty) {
    if (setup.no_gpu) return 1;
    uint32_t differ = 0, drawn[2] = {0, 0}, at[2] = {0, 0}, seen[2] = {0, 0};
    for (uint32_t y = 0; y < H; y++)
        for (uint32_t x = 0; x < W; x++) {
            uint32_t v[2];
            const uint64_t o = pdirect_surface_offset(&surface, 0, 0, x, y, 0, 0);
            for (int i = 0; i < 2; i++) memcpy(&v[i], image[i].cpu + o, 4), drawn[i] += v[i] != 0;
            if (v[0] != v[1] && !differ++) at[0] = x, at[1] = y, seen[0] = v[0], seen[1] = v[1];
        }
    say("  %-34s %7u pixels drawn, %u differ from the vertex shader's (%u us)", name, drawn[1], differ, us);
    if (differ) say("    at %u,%u %08x, not %08x; the vertex shader drew %u", at[0], at[1], seen[1], seen[0], drawn[0]);
    return !differ && (drawn[0] || may_be_empty);
}

int step_multi(uint32_t rounds) {                    // draws from memory: one, several, a number from the GPU, instances, draw numbers, indices
    enum { PART = 8, DRAWS = PATCHES / PART };
    static const char *const NAME[] = {"one draw", "80 draws", "count from a shader", "instances from 0 and 300", "640 draws by number", "80 indexed draws"};
    PdirectPipeline direct, instance, number, args;
    PdirectMem arg;
    int ok = 1;
    if (!scene_open() || !load_graphics("vert", &direct) || !load_graphics("vert_instance", &instance) || !load_graphics("vert_draw", &number) || !load_compute("args", &args)) return 0;
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, 1 << 16, 4096, &arg));
    uint32_t *a = (uint32_t *)(void *)arg.cpu;
    enum { ONE = 0, SOME = 256, INSTANCES = 4096, NUMBERS = 8192, INDEXED = 24576, COUNT = 32768, INDICES = 40960 };    // bytes
    memset(a, 0, arg.size);
    a[ONE / 4] = PATCHES * VERTICES, a[ONE / 4 + 1] = 1;
    for (uint32_t i = 0; i < DRAWS; i++) memcpy(arg.cpu + SOME + i * 16, (const uint32_t[]){PART * VERTICES, 1, i * PART * VERTICES, 0}, 16);
    for (uint32_t i = 0; i < 2; i++) memcpy(arg.cpu + INSTANCES + i * 32, (const uint32_t[]){VERTICES, i ? PATCHES - 300 : 300, 0, i ? 300 : 0}, 16);
    for (uint32_t i = 0; i < PATCHES; i++) memcpy(arg.cpu + NUMBERS + i * 16, (const uint32_t[]){VERTICES, 1, 0, 0}, 16);
    for (uint32_t i = 0; i < DRAWS; i++) memcpy(arg.cpu + INDEXED + i * 20, (const uint32_t[]){PART * VERTICES, 1, 5, i * PART * VERTICES, 0}, 20);     // from index 5 on
    for (uint32_t i = 0; i < PART * VERTICES; i++) { const uint16_t v = (uint16_t)i; memcpy(arg.cpu + INDICES + 2 * (i + 5), &v, 2); }
    pdirect_mem_flush(&arg);
    for (uint32_t r = 0; r < (rounds ? rounds : 2); r++)
        for (int k = -1; k < 6; k++) {                               // -1: the picture to compare with
            PdirectFrame f;
            uint32_t us;
            TRY(pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 4096, .table_bytes = 256, .labels = 4}, 1, &f));
            PdirectCmd *c = &f.chunk[0];
            if (k == 2) {
                bind_compute(c, &args, arg.gpu + COUNT, 64, (const uint32_t[]){DRAWS, 0, 0, 20000}, 4), pdirect_dispatch(c, 1, 1, 1);
                pdirect_barrier(c, PDIRECT_ACCESS_SHADER_WRITE, PDIRECT_ACCESS_INDIRECT);
            }
            target(c, k >= 0);
            bind_scene(c, k == 3 ? &instance : k == 4 ? &number : &direct, DOWN, 0, 7 + r);
            const uint64_t at = arg.gpu;
            if (k < 0) pdirect_draw(c, PATCHES * VERTICES);
            else if (k == 0) pdirect_draw_indirect(c, &(PdirectIndirect){at + ONE, 1, 0, 0});
            else if (k == 1) pdirect_draw_indirect(c, &(PdirectIndirect){at + SOME, DRAWS, 0, 0});
            else if (k == 2) pdirect_draw_indirect(c, &(PdirectIndirect){at + SOME, 200, 0, at + COUNT}); // the rest draws nothing
            else if (k == 3) pdirect_draw_indirect(c, &(PdirectIndirect){at + INSTANCES, 2, 32, 0});
            else if (k == 4) pdirect_draw_indirect(c, &(PdirectIndirect){at + NUMBERS, PATCHES, 0, 0});
            else pdirect_draw_indexed16_indirect(c, at + INDICES, PART * VERTICES + 5, &(PdirectIndirect){at + INDEXED, DRAWS, 0, 0});
            if (!finish(&f, &us)) return 0;
            if (k >= 0) ok &= same(NAME[k], us, 0);
        }
    return ok;
}

int step_restart(uint32_t arg) {                     // each triangle as a strip of its own, with indices of 1, 2 and 4 bytes
    (void)arg;
    enum { COUNT = PATCHES * VERTICES, AT_ONCE = 2 * VERTICES };
    static const struct { const char *name; uint8_t type, size; uint32_t count; } CASE[] = {
        {"strips by 16-bit indices", PDIRECT_INDEX_16, 2, COUNT}, {"strips by 32-bit indices", PDIRECT_INDEX_32, 4, COUNT}, {"strips by 8-bit indices", PDIRECT_INDEX_8, 1, AT_ONCE}};
    PdirectPipeline list, strip;
    PdirectMem m;
    int ok = 1;
    if (!scene_open() || !load_graphics("vert", &list)) return 0;
    strips = 1;
    const int loaded = load_graphics("vert", &strip);
    strips = 0;
    if (!loaded) return 0;
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, COUNT / 3 * 4 * 4, 4096, &m));
    for (int k = -1; k < 3; k++) {                                   // -1: the picture to compare with
        PdirectFrame f;
        uint32_t us, n = 0;
        const uint32_t count = k < 0 ? 0 : CASE[k].count;
        for (uint32_t i = 0; i < count; i += 3)
            for (uint32_t j = 0; j < 4; j++, n++) {
                const uint32_t v = j < 3 ? i + j : ~0u;
                memcpy(m.cpu + (uint64_t)n * CASE[k].size, &v, CASE[k].size);
            }
        pdirect_mem_flush(&m);
        TRY(pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 32768, .table_bytes = 256, .labels = 4}, 1, &f));
        PdirectCmd *c = &f.chunk[0];
        target(c, k >= 0);
        bind_scene(c, k < 0 ? &list : &strip, DOWN, 0, 7);
        if (k < 0) pdirect_draw(c, COUNT);
        else for (uint32_t i = 0; i < COUNT; i += count) pdirect_draw_instanced(c, &(PdirectIndices){m.gpu, n, CASE[k].type}, &(PdirectDraw){n, 1, 0, (int32_t)i});
        if (!finish(&f, &us)) return 0;
        if (k >= 0) ok &= same(CASE[k].name, us, 0);
    }
    return ok;
}

int step_nan(uint32_t arg) {                         // triangles whose positions are no numbers must not be drawn; games rely on it
    (void)arg;
    static const char *const KIND[] = {"all NaN", "all -NaN", "w NaN", "x NaN", "z NaN", "all infinite"};
    int ok = 1;
    if (!scene_open()) return 0;
    for (uint32_t way = 0; way < 4; way++) {                         // 1: strips of 4 vertices, not lists; 2: depth is clamped, not clipped
        PdirectPipeline p;
        strips = way & 1, clamped = (uint8_t)(way >> 1);
        const int loaded = load_graphics("vert_bad", &p);
        strips = clamped = 0;
        if (!loaded) return 0;
        for (uint32_t kind = 0; kind <= sizeof KIND / sizeof *KIND; kind++) {   // 0: those triangles are empty, the picture to compare with
            PdirectFrame f;
            uint32_t us;
            char name[64];
            TRY(pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 4096, .labels = 4}, 1, &f));
            PdirectCmd *c = &f.chunk[0];
            target(c, kind > 0);
            bind_scene(c, &p, DOWN, 1 | kind << 8 | (way & 1) << 16, 7);
            pdirect_draw_instanced(c, NULL, &(PdirectDraw){way & 1 ? 4 : VERTICES, PATCHES, 0, 0});
            if (!finish(&f, &us)) return 0;
            if (!kind) continue;
            snprintf(name, sizeof name, "%s, %s%s", KIND[kind - 1], way & 1 ? "strips" : "lists", way & 2 ? ", clamped" : "");
            ok &= same(name, us, 0) || kind > 2;                      // the others are only reported
        }
    }
    return ok;
}

// 64: with 64 threads a wave; 2: groups of two waves; 3: many outputs and shared memory; 4: both. These may hang the GPU; else one wave of 32.
int step_mesh(uint32_t arg) {                          // arg: which shader, plus 100 times the only case to draw, 0 for all
    const uint32_t wave = arg % 100, one = arg / 100;
    const uint32_t big = wave == 20 ? 4 : wave == 21 ? 5 : wave == 22 ? 2 : 1;     // patches a group puts out: groups of up to 128 and 256 vertices
    const char *const name = wave == 20 ? "meshbig" : wave == 21 ? "meshhuge" : wave == 22 ? "meshown" : wave == 64 ? "mesh64" : wave == 2 ? "meshwide" : wave == 3 ? "meshfat" : wave == 4 ? "meshboth" : wave == 5 ? "meshloose" : wave == 6 ? "meshcareful" : wave == 7 ? "meshlean" : wave == 8 ? "mesh31" : wave == 9 ? "meshroomy" : wave == 10 ? "meshone" : wave == 11 ? "meshidle" : wave == 12 ? "meshbroken" : wave == 13 ? "meshhalf" : "mesh";
    PdirectPipeline vertex, mesh;
    int ok = 1;
    if (!scene_open() || !load_graphics("vert", &vertex) || !load_graphics(name, &mesh)) return 0;
    static const struct { const char *name; uint32_t only, x, y, z; } CASE[] = {
        {"one group", 0, 1, 1, 1}, {"one row of groups", 0, PATCHES, 1, 1}, {"a grid of 8 x 5 x 16 groups", 0, 8, 5, 16}, {"some groups without output", 1, 8, 5, 16}, {"no group", 0, 0, 1, 1},
        {"no group with output", 2, 8, 5, 16}, {"one group without output", 2, 1, 1, 1}, {"a grid after those", 0, 8, 5, 16},
        {"few triangles a group", 3, 8, 5, 16}};
    for (uint32_t k = 0; k < sizeof CASE / sizeof *CASE; k++) {
        const int none = !CASE[k].x;
        const uint32_t full = CASE[k].x * CASE[k].y * CASE[k].z == PATCHES;       // as many patches as with small groups
        const uint32_t x = full && (big == 4 || big == 2 || CASE[k].x == PATCHES) ? CASE[k].x / big : CASE[k].x, y = full && big == 5 && CASE[k].y == 5 ? 1 : CASE[k].y, z = CASE[k].z;
        if (one && k + 1 != one) continue;
        uint32_t us = 0;
        for (int i = 0; i < 2; i++) {
            PdirectFrame f;
            TRY(pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 4096, .labels = 4}, 1, &f));
            PdirectCmd *c = &f.chunk[0];
            target(c, i);
            bind_scene(c, i ? &mesh : &vertex, DOWN, CASE[k].only, 7 + k);
            if (i) pdirect_draw_mesh(c, x, y, z);
            else if (!none) pdirect_draw(c, x * y * z * big * VERTICES);
            if (!finish(&f, &us)) return 0;
        }
        if (!same(CASE[k].name, us, none || CASE[k].only == 2)) return 0;
    }
    return ok;
}

int step_tasks(uint32_t wave) {
    enum { GROUPS = PATCHES / 32, BATCHES = 8, ROUNDS = 10 };
    PdirectPipeline vertex, task, mesh;
    PdirectMem ring;
    int ok = 1;
    if (!scene_open() || !load_graphics("vert", &vertex) || !load_graphics(wave == 64 ? "meshtask64" : "meshtask", &mesh) || !load_compute(wave == 64 ? "task64" : "task", &task)) return 0;
    const uint64_t each = align_up(pdirect_task_bytes(GROUPS, task.payload_bytes), 256);
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, each * BATCHES, 65536, &ring));
    for (uint32_t r = 0; r < 2 + ROUNDS; r++) {                      // the scene; nothing kept anywhere; then eight at once, each time others
        const uint32_t batches = r < 2 ? 1 : BATCHES, down = r == 1 ? 0 : DOWN;
        uint32_t us = 0;
        if (!r) memset(ring.cpu, 0xff, ring.size), pdirect_mem_flush(&ring);     // what no task shader wrote must not be drawn
        for (int i = 0; i < 2; i++) {
            PdirectFrame f;
            PdirectTaskBatch batch[BATCHES];
            TRY(pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 16384, .table_bytes = 4096, .labels = 4}, 1, &f));
            PdirectCmd *c = &f.chunk[0];
            for (uint32_t b = 0; i && b < batches; b++) {
                pdirect_task_batch(c, &batch[b], ring.gpu + b * each, GROUPS, task.payload_bytes);
                pdirect_bind_pipeline(c, &task);
                pdirect_set_push(c, PDIRECT_STAGE_CS, (const uint32_t[]){ACROSS, down, 1, 7 + r * 8 + b}, 4);
                pdirect_dispatch_tasks(c, &batch[b], GROUPS / 2, 2, 1);
            }
            if (i) pdirect_barrier(c, PDIRECT_ACCESS_SHADER_WRITE, PDIRECT_ACCESS_SHADER_READ | PDIRECT_ACCESS_INDIRECT);
            target(c, i);
            for (uint32_t b = 0; b < batches; b++) {
                bind_scene(c, i ? &mesh : &vertex, DOWN, 1, 7 + r * 8 + b);
                if (batches > 1) pdirect_set_viewport(c, (float)(b % 4 * (W / 4)), (float)(b / 4 * (H / 2)), W / 4, H / 2, 0, 1);
                if (i) pdirect_draw_tasks(c, &batch[b]);
                else if (down) pdirect_draw(c, PATCHES * VERTICES);
            }
            if (!finish(&f, &us)) return 0;
        }
        ok &= same(!r ? "20 task groups" : r == 1 ? "task groups that launch nothing" : "8 task draws, one barrier", us, r == 1);
    }
    if (!setup.no_gpu) {                                             // the counts the GPU decided in the first batch of the last round
        uint32_t most = 0, none = 0, all = 0;
        for (uint32_t g = 0; g < GROUPS; g++) { const uint32_t n = word(&ring, g * 8); all += n, most = n > most ? n : most, none += !n; }
        say("  the last draw: %u mesh groups from %u task groups, up to %u from one, none from %u", all, (unsigned)GROUPS, most, none);
    }
    return ok;
}

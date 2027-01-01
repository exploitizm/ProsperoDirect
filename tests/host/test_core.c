// The library against the software GPU: clear, triangle and gears are recorded, checked, executed and looked at.
//   test_core GOLDEN_DIR [--update] [--images DIR]
//   test_core GOLDEN_DIR --dispatch FILE.agcsh      the compute test "scratch memory", compiled
//   test_core GOLDEN_DIR --mesh FILE                build/mesh/mesh.bin: mesh, task and indirect calls
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>

#include "../../examples/demo.h"
#include "../../src/platform/host.h"
#include "../../src/platform/platform.h"
#include "../../src/pm4/regs.h"
#include "../mesh/file.h"

static int checks;
#define CHECK(c, ...) do { checks++; if (!(c)) { fprintf(stderr, "%s:%d: %s: ", __FILE__, __LINE__, #c); \
        fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } } while (0)

enum { W = 640, H = 360 };
static const char *golden_dir, *image_dir, *scratch_file, *mesh_bin;
static int update;

static void open_device(PdirectDevice *d, uint32_t flags, uint32_t dwords) {
    PdirectConfig cfg = {.flags = PDIRECT_CHECK | flags, .frames = 2, .frame_dwords = dwords, .frame_table_bytes = 65536,
                         .low_bytes = 8u << 20, .main_bytes = 64u << 20};
    PdirectResult r = pdirect_open(d, &cfg);
    CHECK(!r, "%s: %s", pdirect_result_name(r), d->error);
}

static uint64_t image_hash(const uint32_t *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

static void golden(const char *name, const uint32_t *words, uint32_t n) {      // byte for byte
    char path[512];
    snprintf(path, sizeof path, "%s/%s.pm4", golden_dir, name);
    if (update) {
        FILE *f = fopen(path, "wb");
        CHECK(f && fwrite(words, 4, n, f) == n, "%s", path);
        fclose(f);
        return;
    }
    FILE *f = fopen(path, "rb");
    CHECK(f, "%s is missing; run with --update", path);
    uint32_t *old = malloc(4u << 20), m = (uint32_t)fread(old, 4, 1u << 20, f);
    fclose(f);
    for (uint32_t i = 0; i < n && i < m; i++) CHECK(words[i] == old[i], "%s: dword 0x%x is %08x, was %08x", name, i, words[i], old[i]);
    CHECK(m == n, "%s: %u dwords, were %u", name, n, m);
    free(old);
}

static void save_image(const char *name, const uint32_t *p) {
    if (!image_dir) return;
    char path[512];
    snprintf(path, sizeof path, "%s/%s.ppm", image_dir, name);
    FILE *f = fopen(path, "wb");
    CHECK(f, "%s", path);
    fprintf(f, "P6 %d %d 255\n", W, H);
    for (int i = 0; i < W * H; i++) fputc(p[i] >> 16 & 255, f), fputc(p[i] >> 8 & 255, f), fputc(p[i] & 255, f);
    fclose(f);
}

static void scenes(void) {
    PdirectDevice d;
    Demo m;
    open_device(&d, 0, 16384);
    PdirectResult r = pdirect_display_open(&d, W, H);
    if (!r) r = demo_init(&m, &d, W, H);
    CHECK(!r, "%s: %s", pdirect_result_name(r), d.error);
    static const char *const NAME[] = {"clear", "triangle", "gears"};
    for (int s = 0; s < DEMO_COUNT_; s++) {
        PdirectMem color;
        PdirectFence fence;
        r = pdirect_display_acquire(&d, &color);
        CHECK(!r, "%s", d.error);
        memset(&host_gpu.draw, 0, sizeof host_gpu.draw);
        char tmp[] = "/tmp/pdirect_stream_XXXXXX";
        host_gpu.stream_fd = mkstemp(tmp);
        r = demo_frame(&m, &d, (DemoScene)s, color.gpu, 0.4f, 3, 1, &fence, NULL);
        CHECK(!r, "%s: %s: %s", NAME[s], pdirect_result_name(r), d.error);
        CHECK(!pdirect_fence_wait(&d, fence, 100), "%s", d.error);
        CHECK(plat_display_shown() == s, "flip %lld", (long long)plat_display_shown());
        uint32_t *words = malloc(4u << 20);
        ssize_t got = pread(host_gpu.stream_fd, words, 4u << 20, 0);
        close(host_gpu.stream_fd), unlink(tmp), host_gpu.stream_fd = 0;
        CHECK(got == (ssize_t)(host_gpu.last_words * 4), "%zd", got);
        golden(NAME[s], words, host_gpu.last_words);
        if (s == DEMO_GEARS) {                     // no barrier needed inside, no state left to chance
            Pkt p;
            uint32_t at = 0;
            static Pm4State st;
            memset(&st, 0, sizeof st);
            while (pm4_next(words, host_gpu.last_words, &at, &p) > 0) pm4_apply(&st, &p);
            CHECK(st.draws == 3 && st.rolls == 1, "%u draws, %u context rolls", st.draws, st.rolls);
        }
        free(words);

        static uint32_t px[W * H];
        pdirect_surface_read(&d.display_surface, 0, 0, 0, color.cpu, px, W * 4);
        uint32_t back = 0, orange = 0, other = 0;
        for (int i = 0; i < W * H; i++) px[i] == 0xff203040 ? back++ : px[i] == 0xffff7f19 || px[i] == 0xffff8019 ? orange++ : other++;
        printf("%-8s %5u dwords, %llu vertices, %llu triangles (%llu culled), %llu pixels, hash %016llx\n", NAME[s], host_gpu.last_words,
               (unsigned long long)host_gpu.draw.vertices, (unsigned long long)host_gpu.draw.triangles, (unsigned long long)host_gpu.draw.culled,
               (unsigned long long)host_gpu.draw.pixels, (unsigned long long)image_hash(px, W * H));
        if (s == DEMO_CLEAR) CHECK(back == W * H, "%u", back);
        if (s == DEMO_TRIANGLE) {                  // half of a box of W/2 x H/2
            CHECK(!other, "%u pixels of a wrong colour, for example %08x", other, px[W * H / 2 + W / 2]);
            CHECK(abs((int)orange - W * H / 8) < H, "%u pixels", orange);
            CHECK(px[(H / 4 + 2) * W + W / 2] != 0xff203040 && px[(H / 4 + 2) * W + W / 4] == 0xff203040, "the tip is not up");
        }
        if (s == DEMO_GEARS) CHECK(other > W * H / 10 && back > W * H / 4, "%u gear pixels", other);
        save_image(NAME[s], px);
        const uint64_t *t = (const uint64_t *)(const void *)(m.stamps.cpu + (d.frame_count - 1) % 2 * 16);
        CHECK(t[0] && t[1] >= t[0], "timestamps");
        uint32_t a, b;
        pdirect_crumbs(&d, &a, &b);
        CHECK(a == b && a == (s ? 2u : 1u), "crumbs %u %u", a, b);
    }
    for (int i = 0; i < 10; i++) {                 // more frames than buffers and slots
        PdirectMem color;
        CHECK(!pdirect_display_acquire(&d, &color), "%s", d.error);
        CHECK(pdirect_display_ready(&d, 0), "acquired, but not ready");
        CHECK(!pdirect_display_ready(&d, 2), "ready two flips early, though no flip has happened since");
        d.flips += PDIRECT_DISPLAY_BUFFERS;                              // as if as many flips had not been shown yet
        CHECK(!pdirect_display_ready(&d, 0), "ready while the display still reads the buffer");
        d.flips -= PDIRECT_DISPLAY_BUFFERS;
        r = demo_frame(&m, &d, DEMO_TRIANGLE, color.gpu, 0, 0, 1, NULL, NULL);
        CHECK(!r, "%s", d.error);
    }
    CHECK(d.stats.checks == 13 && d.stats.submits == 13, "%u", d.stats.checks);
    pdirect_close(&d);
    CHECK(__atomic_load_n(&host_gpu.suspends, __ATOMIC_RELAXED) >= 1, "the suspend point was never called");
}

// The registers a gear draw sees must equal what upstream RADV 26.3.3 programs for the same scene on gfx1013. The list of
// known differences is short and each has a reason. tests/golden/radv_gears.txt: "space register value" lines.
static int verbose;
static void against_radv(const Pm4State *s, const char *file, int rich) {
    static const struct { int space; uint32_t reg; const char *why; } DIFFERENT[] = {
        {SPACE_CX, CX_PA_SU_HARDWARE_SCREEN_OFFSET, "0 here, so the guard band differs too"},
        {SPACE_CX, CX_PA_CL_GB_VERT_CLIP_ADJ, ""}, {SPACE_CX, CX_PA_CL_GB_HORZ_CLIP_ADJ, ""},
        {SPACE_CX, CX_PA_SC_WINDOW_SCISSOR_TL, "window offset disabled, it is 0 anyway"},
        {SPACE_CX, CX_DB_DEPTH_CONTROL, "LESS here, and no stencil bits"},
        {SPACE_CX, CX_PA_SU_SC_MODE_CNTL, "back faces culled here"},
        {SPACE_CX, CX_SPI_PS_IN_CONTROL, ""},
        {SPACE_SH, SH_SPI_SHADER_PGM_RSRC4_GS, "late allocation for 9 compute units an array, the shim has 10"},
        {SPACE_SH, SH_SPI_SHADER_PGM_RSRC1_PS, "register count"}, {SPACE_SH, SH_SPI_SHADER_PGM_RSRC2_PS, "RADV passes 2 unused SGPRs"},
    };
    // Legacy VS, tessellation, compute and blend targets 1-7: not used, so not written.
    static const struct { int space; uint32_t lo, hi; } UNUSED[] = {
        {SPACE_SH, 0x40, 0x7f}, {SPACE_SH, 0x100, 0x17f}, {SPACE_SH, 0x200, 0x27f}, {SPACE_CX, 0x1e1, 0x1e7},
        {SPACE_CX, CX_VGT_HOS_MAX_TESS_LEVEL, CX_VGT_HOS_MAX_TESS_LEVEL}, {SPACE_CX, CX_VGT_TESS_DISTRIBUTION, CX_VGT_TESS_DISTRIBUTION},
        {SPACE_UC, 0x380, 0x381},
    };
    // The state-rich scene: RADV compresses 4x colour (FMASK, CMASK, DCC); this library does not yet.
    static const uint32_t RICH[] = {CX_CB_COLOR0_INFO, CX_PA_SC_BINNER_CNTL_0, CX_PA_SC_WINDOW_SCISSOR_TL,
                                    CX_PA_SU_HARDWARE_SCREEN_OFFSET, CX_PA_CL_GB_VERT_CLIP_ADJ, CX_PA_CL_GB_HORZ_CLIP_ADJ,
                                    CX_CB_COLOR0_ATTRIB3, CX_VGT_SHADER_STAGES_EN, CX_DB_STENCILREFMASK_BF};   // DCC, culling shader, masks of the back face
    char path[512];
    uint32_t same = 0;
    snprintf(path, sizeof path, "%s/%s", golden_dir, file);
    FILE *f = fopen(path, "r");
    CHECK(f, "%s", path);
    int space, bad = 0;
    uint32_t reg, value;
    while (fscanf(f, "%d %x %x", &space, &reg, &value) == 3) {
        const uint32_t *v = space == SPACE_CX ? s->cx : space == SPACE_SH ? s->sh : s->uc;
        const uint8_t *set = space == SPACE_CX ? s->cx_set : space == SPACE_SH ? s->sh_set : s->uc_set;
        const char *name = pm4_reg_name(space, reg);
        int skip = space == SPACE_SH && ((reg >= 0x0c && reg < 0x2c) || (reg >= 0x8c && reg < 0xac));   // user data
        skip |= strstr(name, "PGM_LO") || strstr(name, "PGM_HI") || strstr(name, "_BASE") || strstr(name, "0_CMASK") || strstr(name, "0_FMASK");                                    // addresses
        for (size_t i = 0; i < sizeof UNUSED / sizeof *UNUSED; i++) skip |= UNUSED[i].space == space && reg >= UNUSED[i].lo && reg <= UNUSED[i].hi;
        for (size_t i = 0; !rich && i < sizeof DIFFERENT / sizeof *DIFFERENT; i++) skip |= DIFFERENT[i].space == space && DIFFERENT[i].reg == reg;
        for (size_t i = 0; rich && i < sizeof RICH / sizeof *RICH; i++) skip |= space == SPACE_CX && RICH[i] == reg;
        skip |= rich && (space == SPACE_SH || (space == SPACE_UC && (reg == UC_VGT_INDEX_TYPE || reg == UC_GE_PC_ALLOC)));   // compared in the gear scene
        // the target's size appears in some; the scene here is smaller
        skip |= strstr(name, "SCISSOR_BR") || strstr(name, "SCISSOR_0_BR") || strstr(name, "VPORT_XSCALE") || strstr(name, "VPORT_YSCALE") ||
                strstr(name, "VPORT_XOFFSET") || strstr(name, "VPORT_YOFFSET") || strstr(name, "ATTRIB2") || strstr(name, "DEPTH_SIZE_XY");
        checks++;
        if (skip) {
            if (verbose && (!set[reg] || v[reg] != value)) printf("  (accepted) %s: RADV %08x, here %08x\n", name, value, v[reg]);
            continue;
        }
        if (!set[reg] || v[reg] != value) printf("  %s: RADV %08x, here %s%08x\n", name, value, set[reg] ? "" : "not set ", v[reg]), bad++;
        else same++;
    }
    fclose(f);
    CHECK(!bad && same > 100, "%d registers differ from RADV, %u agree", bad, same);
    printf("%u registers equal to RADV's in %s\n", same, file);
}

// The registers the first draw of a stream sees
static void state_of(Pm4State *s, const uint32_t *w, uint32_t n) {
    Pkt p;
    uint32_t at = 0;
    memset(s, 0, sizeof *s);
    while (!s->draws && pm4_next(w, n, &at, &p) > 0) pm4_apply(s, &p);
    CHECK(s->draws == 1, "no draw");
}
static void radv(void) {
    static Pm4State s;
    static uint32_t w[65536];
    char path[512];
    snprintf(path, sizeof path, "%s/gears.pm4", golden_dir);
    FILE *f = fopen(path, "rb");
    CHECK(f, "%s", path);
    state_of(&s, w, (uint32_t)fread(w, 4, 65536, f));
    fclose(f);
    against_radv(&s, "radv_gears.txt", 0);

    // Everything M2 added at once: 4x, RGBA16F, D32F with stencil and HTILE, blending, both stencil faces, bias, coverage
    PdirectDevice d;
    Demo m;
    open_device(&d, 0, 16384);
    CHECK(!demo_init(&m, &d, W, H), "%s", d.error);
    PdirectPipeline p;
    PdirectPipelineDesc desc = {.vs = &m.gear_vs, .ps = &m.color_ps, .depth_test = 1, .depth_write = 1, .depth_compare = PDIRECT_CMP_GEQUAL, .depth_bias = 1, .stencil_test = 1,
        .front = {PDIRECT_CMP_LEQUAL, PDIRECT_ST_KEEP, PDIRECT_ST_REPLACE, PDIRECT_ST_ZERO}, .back = {PDIRECT_CMP_GEQUAL, PDIRECT_ST_INC_CLAMP, PDIRECT_ST_INVERT, PDIRECT_ST_DEC_CLAMP},
        .cull_back = 1, .front_cw = 1, .alpha_to_coverage = 1,
        .blend[0] = {1, PDIRECT_BF_SRC_ALPHA, PDIRECT_BF_INV_SRC_ALPHA, PDIRECT_BO_ADD, PDIRECT_BF_CONST_ALPHA, PDIRECT_BF_DST_ALPHA, PDIRECT_BO_REV_SUBTRACT, 8}};
    CHECK(!pdirect_pipeline_pack(&d, &desc, &p), "%s", d.error);
    PdirectPipeline last;                                               // flat varyings from the last vertex: one bit of one register
    desc.flat_last = 1;
    CHECK(!pdirect_pipeline_pack(&d, &desc, &last), "%s", d.error);
    uint32_t differ = 0, bits = 0;
    for (uint32_t k = 0; k < p.count; k++) differ += last.words[k] != p.words[k], bits |= last.words[k] ^ p.words[k];
    CHECK(last.count == p.count && differ == 1 && bits == F_PA_SU_SC_MODE_CNTL__PROVOKING_VTX_LAST(1), "flat_last: %u words differ, bits %#x", differ, bits);
    desc.flat_last = 0;
    PdirectSurface color, depth;
    PdirectMem image;
    CHECK(pdirect_surface_layout(&(PdirectSurfaceDesc){PDIRECT_FORMAT_RGBA16_FLOAT, PDIRECT_2D, 1, 4, 0, 0, 1920, 1080, 1}, &color), "layout");
    CHECK(pdirect_surface_layout(&(PdirectSurfaceDesc){PDIRECT_FORMAT_D32_FLOAT_S8_UINT, PDIRECT_2D, 1, 4, 0, 1, 1920, 1080, 1}, &depth), "layout");
    CHECK(!pdirect_mem_alloc(&d, PDIRECT_HEAP_LOW, 65536, 65536, &image), "%s", d.error); // nothing is drawn: the addresses need not hold it all
    PdirectFrame fr;
    PdirectChunkPlan plan = {.dwords = 2048, .labels = 1};
    CHECK(!pdirect_frame_begin(&d, &plan, 1, &fr), "%s", d.error);
    PdirectCmd *c = &fr.chunk[0];
    pdirect_set_targets(c, &(PdirectTargets){.color[0] = {.surface = &color, .gpu = image.gpu}, .depth = {.surface = &depth, .gpu = image.gpu}, .clear_depth = 0}); // RADV's last write is the one for a clear to 0
    pdirect_bind_pipeline(c, &p);
    pdirect_set_stencil(c, 0x55, 0xf0, 0x3c);
    pdirect_set_blend_color(c, (const float[4]){0.25f, 0.5f, 0.75f, 1});
    pdirect_set_depth_bias(c, 3, 1.5f, 0.5f);
    CHECK(!c->error, "%s", pdirect_result_name(c->error));
    pdirect_draw(c, 3);
    state_of(&s, fr.part_begin[0], (uint32_t)(c->cur - fr.part_begin[0]));
    against_radv(&s, "radv_msaa4.txt", 1);
    pdirect_close(&d);
}

// The export registers of RB+ for one target of each kind, as Mesa's ac_set_sx_downconvert_state_for_mrt gives them, and that
// nothing of them is there without the switch or stays behind after it.
static void rbplus(void) {
    static const struct { uint8_t format, no_write; uint32_t down, epsilon, control; } CASE[] = {
        {PDIRECT_FORMAT_RGBA8_UNORM, 0, 5, 6, 0}, {PDIRECT_FORMAT_RGBA8_SRGB, 0, 5, 0, 0}, {PDIRECT_FORMAT_R8_UNORM, 0, 5, 6, 2}, {PDIRECT_FORMAT_RG16_FLOAT, 0, 9, 0, 2},
        {PDIRECT_FORMAT_R11G11B10_FLOAT, 0, 3, 0, 2}, {PDIRECT_FORMAT_RGB10A2_UNORM, 0, 4, 2, 0}, {PDIRECT_FORMAT_RGBA16_FLOAT, 0, 1, 0, 0}, // 64 bits: no gain
        {PDIRECT_FORMAT_RGBA8_UNORM, 7, 5, 6, 1}, {PDIRECT_FORMAT_RGBA8_UNORM, 15, 5, 6, 3}, {0, 0, 1, 0, 0}};                        // the last: depth alone
    PdirectDevice d;
    Demo m;
    open_device(&d, 0, 65536);
    CHECK(!demo_init(&m, &d, W, H), "%s", d.error);
    PdirectMem image;
    PdirectSurface color, depth;
    CHECK(!pdirect_mem_alloc(&d, PDIRECT_HEAP_LOW, 65536, 65536, &image), "%s", d.error);
    CHECK(pdirect_surface_layout(&(PdirectSurfaceDesc){PDIRECT_FORMAT_D32_FLOAT, PDIRECT_2D, 1, 1, 0, 0, 64, 64, 1}, &depth), "layout");
    for (uint32_t i = 0; i < sizeof CASE / sizeof *CASE; i++) {
        PdirectPipeline plain, fast;
        PdirectShaderCode ps = m.color_ps;
        PdirectShReg regs[48];
        if (!CASE[i].format) {                       // the same shader without its colours
            memcpy(regs, ps.info.regs, ps.info.reg_count * sizeof *regs), ps.info.regs = regs;
            for (uint32_t k = 0; k < ps.info.reg_count; k++)
                if (regs[k].space == SPACE_CX && (regs[k].offset == CX_SPI_SHADER_COL_FORMAT || regs[k].offset == CX_CB_SHADER_MASK)) regs[k].value = 0;
        }
        PdirectPipelineDesc desc = {.vs = &m.gear_vs, .ps = &ps, .color_targets = CASE[i].format ? 1 : PDIRECT_NO_COLOR, .blend[0].no_write = CASE[i].no_write};
        CHECK(!pdirect_pipeline_pack(&d, &desc, &plain), "%s", d.error);
        desc.rbplus = 1;
        CHECK(!pdirect_pipeline_pack(&d, &desc, &fast), "%s", d.error);
        PdirectTargets to = {.depth = {.surface = &depth, .gpu = image.gpu}};
        if (CASE[i].format) {
            CHECK(pdirect_surface_layout(&(PdirectSurfaceDesc){CASE[i].format, PDIRECT_2D, 1, 1, 0, 0, 64, 64, 1}, &color), "layout");
            to.color[0] = (PdirectTarget){.surface = &color, .gpu = image.gpu};
        }
        for (int late = 0; late < 2; late++) {       // targets before the pipeline, and after it
            PdirectFrame fr;
            Pm4State s;
            CHECK(!pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 4096, .labels = 1}, 1, &fr), "%s", d.error);
            PdirectCmd *c = &fr.chunk[0];
            if (!late) pdirect_set_targets(c, &to);
            pdirect_bind_pipeline(c, &fast);
            if (late) pdirect_set_targets(c, &to);
            pdirect_draw(c, 3);
            state_of(&s, fr.part_begin[0], (uint32_t)(c->cur - fr.part_begin[0]));
            CHECK(!c->error && s.cx[CX_SX_PS_DOWNCONVERT_CONTROL] == 0xff && s.cx[CX_SX_PS_DOWNCONVERT] == CASE[i].down && s.cx[CX_SX_BLEND_OPT_EPSILON] == CASE[i].epsilon &&
                  s.cx[CX_SX_BLEND_OPT_CONTROL] == CASE[i].control, "case %u: %x %x %x", i, s.cx[CX_SX_PS_DOWNCONVERT], s.cx[CX_SX_BLEND_OPT_EPSILON], s.cx[CX_SX_BLEND_OPT_CONTROL]);
            CHECK(!(s.cx[CX_DB_SHADER_CONTROL] >> 15 & 1), "case %u: DUAL_QUAD_DISABLE", i);
            CHECK(CASE[i].format || (s.cx[CX_CB_COLOR0_INFO] == 0x710 && s.cx[CX_SPI_SHADER_COL_FORMAT] == 1 && !s.cx[CX_CB_SHADER_MASK]), "depth alone: %x %x", s.cx[CX_CB_COLOR0_INFO], s.cx[CX_SPI_SHADER_COL_FORMAT]);
            const uint32_t *was = c->cur;
            pdirect_bind_pipeline(c, &fast);
            CHECK(c->cur - was < fast.count, "case %u: the same pipeline again writes %u dwords", i, (uint32_t)(c->cur - was));
            Pkt again;
            s.rolled = 0;
            for (uint32_t at = 0, all = (uint32_t)(c->cur - was); pm4_next(was, all, &at, &again) > 0;) pm4_apply(&s, &again);
            CHECK(!s.rolled, "case %u: the same pipeline again changes context registers", i);
            pdirect_set_viewport(c, 0, 0, 32, 32, 0, 1), pdirect_set_scissor(c, 0, 0, 32, 32), pdirect_set_stencil(c, 1, 2, 3), pdirect_set_depth_bias(c, 1, 2, 0);
            was = c->cur;
            pdirect_set_viewport(c, 0, 0, 32, 32, 0, 1), pdirect_set_scissor(c, 0, 0, 32, 32), pdirect_set_stencil(c, 1, 2, 3), pdirect_set_depth_bias(c, 1, 2, 0);
            CHECK(c->cur == was, "case %u: the same state again writes %u dwords", i, (uint32_t)(c->cur - was));
            pdirect_set_scissor(c, 0, 0, 16, 32), pdirect_set_scissor(c, 0, 0, 32, 32);
            CHECK(c->cur - was == 8, "case %u: a scissor there and back writes %u dwords", i, (uint32_t)(c->cur - was));
            was = c->cur;
            pdirect_set_viewport(c, 0, 8, 32, 16, 0, 1); // the same x scale, which the console must see again all the same
            uint32_t scales = 0;
            for (uint32_t at = 0, all = (uint32_t)(c->cur - was); pm4_next(was, all, &at, &again) > 0;)
                scales += again.op == PKT_SET_CONTEXT_REG && again.body[0] == CX_PA_CL_VPORT_XSCALE && again.len == 8;
            CHECK(scales == 1, "case %u: a new viewport writes its scale %u times", i, scales);
            pdirect_bind_pipeline(c, &plain);
            pdirect_draw(c, 3);
            Pkt pk;
            for (uint32_t at = 0, all = (uint32_t)(c->cur - fr.part_begin[0]); pm4_next(fr.part_begin[0], all, &at, &pk) > 0;) pm4_apply(&s, &pk);
            CHECK(!s.cx[CX_SX_PS_DOWNCONVERT] && !s.cx[CX_SX_BLEND_OPT_EPSILON] && !s.cx[CX_SX_BLEND_OPT_CONTROL] && s.cx[CX_DB_SHADER_CONTROL] >> 15 & 1, "case %u: left behind: %x %x %x, %x", i, s.cx[CX_SX_PS_DOWNCONVERT], s.cx[CX_SX_BLEND_OPT_EPSILON], s.cx[CX_SX_BLEND_OPT_CONTROL], s.cx[CX_DB_SHADER_CONTROL]);
        }
    }
    pdirect_close(&d);
}

// A compute dispatch with scratch memory against RADV's for the same shader (tests/compute/gen.py, "scratch memory").
static void dispatch(void) {
    PdirectDevice d;
    PdirectConfig cfg = {.flags = PDIRECT_CHECK | PDIRECT_NO_SUSPEND, .frames = 1, .frame_dwords = 16384, .frame_table_bytes = 65536,
                         .low_bytes = 1u << 20, .main_bytes = 256u << 20, .scratch_wave_bytes = 65536, .scratch_waves = 1280};
    CHECK(!pdirect_open(&d, &cfg), "%s", d.error);
    static _Alignas(8) uint8_t file[8192];
    char path[512];
    FILE *f = fopen(scratch_file, "rb");
    CHECK(f, "%s", scratch_file);
    const size_t n = fread(file, 1, sizeof file, f);
    fclose(f);
    PdirectShaderCode code;
    PdirectPipeline p;
    CHECK(!pdirect_shader_load(&d, file, n, &code) && !pdirect_compute_pack(&d, &code, &p), "%s", d.error);
    PdirectFrame fr;
    PdirectChunkPlan plan = {.dwords = 512, .table_bytes = 256, .labels = 1};
    CHECK(!pdirect_frame_begin(&d, &plan, 1, &fr), "%s", d.error);
    PdirectCmd *c = &fr.chunk[0];
    pdirect_dispatch(c, 1, 1, 1);
    CHECK(c->error, "a dispatch without a pipeline");
    c->error = 0;
    pdirect_bind_pipeline(c, &p);
    pdirect_dispatch(c, 4, 1, 1);
    CHECK(!c->error, "%s", pdirect_result_name(c->error));
    static const uint32_t PACKET[] = {0xc0031502, 4, 1, 1, 0x2045};
    CHECK(!memcmp(c->cur - 5, PACKET, sizeof PACKET), "%08x %08x", c->cur[-5], c->cur[-1]);
    static Pm4State s;
    Pkt pk;
    uint32_t at_dword = 0;
    while (pm4_next(fr.part_begin[0], (uint32_t)(c->cur - fr.part_begin[0]), &at_dword, &pk) > 0) pm4_apply(&s, &pk);
    CHECK(s.dispatches == 1 && !s.draws, "%u dispatches", s.dispatches);
    CHECK(s.cx[CX_VGT_MULTI_PRIM_IB_RESET_INDX] == ~0u, "the index that ends a strip: %x", s.cx[CX_VGT_MULTI_PRIM_IB_RESET_INDX]);
    snprintf(path, sizeof path, "%s/radv_dispatch.txt", golden_dir);
    f = fopen(path, "r");
    CHECK(f, "%s", path);
    uint32_t reg, value, same = 0;
    while (fscanf(f, "2 %x %x ", &reg, &value) == 2) {
        CHECK(s.sh_set[reg] && s.sh[reg] == value, "%s: RADV %08x, here %s%08x", pm4_reg_name(SPACE_SH, reg), value, s.sh_set[reg] ? "" : "not set ", s.sh[reg]);
        same++;
    }
    fclose(f);
    CHECK(same == 18, "%u registers", same);
    // RADV: 01000000 on the fake GPU's 20 compute units a shader engine; on 18 it also spreads the waves (FORCE_SIMD_DIST)
    CHECK(s.sh[SH_COMPUTE_RESOURCE_LIMITS] == 0x01800000, "%08x", s.sh[SH_COMPUTE_RESOURCE_LIMITS]);
    const uint64_t at = d.scratch[1].gpu;
    CHECK(s.sh[SH_COMPUTE_USER_DATA_0] == (uint32_t)at && s.sh[SH_COMPUTE_USER_DATA_0 + 1] == ((uint32_t)(at >> 32) | 1u << 31), "scratch address");
    CHECK(d.scratch[1].size == 66560ull * 1280 && s.cx[CX_SPI_TMPRING_SIZE] == s.sh[SH_COMPUTE_TMPRING_SIZE], "scratch size");
    pdirect_full_barrier(c);
    CHECK(!pdirect_submit(&fr, 0, 0, NULL), "%s", d.error);
    file[0] ^= 1;
    CHECK(pdirect_shader_load(&d, file, n, &code) == PDIRECT_ERR_SHADER, "a damaged file");
    pdirect_close(&d);
}

// The registers of a mesh pipeline and the packets of the indirect calls against RADV's (tools/ref/vk_mesh.c on Mesa's
// drm-shim, a Navi 21: RADV has no mesh shaders on GFX10.1).
#define LAST(why, ...) do { \
        const uint32_t v_[] = {__VA_ARGS__}, n_ = sizeof v_ / 4; \
        CHECK(!c->error, "%s: %s", why, pdirect_result_name(c->error)); \
        for (uint32_t i_ = 0; i_ < n_; i_++) CHECK(c->cur[(int)i_ - (int)n_] == v_[i_], "%s: dword %u is %08x, not %08x", why, i_, c->cur[(int)i_ - (int)n_], v_[i_]); \
    } while (0)
#define REFUSED(call) do { uint32_t *was_ = c->cur; call; CHECK(c->error == PDIRECT_ERR_ARGUMENT && c->cur == was_, "%s", #call); c->error = 0; } while (0)
static void mesh(void) {
    PdirectDevice d;
    PdirectConfig cfg = {.flags = PDIRECT_CHECK | PDIRECT_NO_SUSPEND, .frames = 1, .frame_dwords = 16384, .frame_table_bytes = 65536,
                         .low_bytes = 1u << 20, .main_bytes = 256u << 20, .scratch_wave_bytes = 65536, .scratch_waves = 1280};
    CHECK(!pdirect_open(&d, &cfg), "%s", d.error);
    static _Alignas(8) uint8_t file[1 << 18];
    FILE *f = fopen(mesh_bin, "rb");
    CHECK(f, "%s", mesh_bin);
    const size_t n = fread(file, 1, sizeof file, f);
    fclose(f);
    enum { VERT, INSTANCE, DRAW, MESH, MESHTASK, FRAG, TASK, FILL, COUNT, SHADERS };
    static const char *const NAME[SHADERS] = {"vert", "vert_instance", "vert_draw", "mesh", "meshtask", "frag", "task", "fill", "fill_count"};
    static PdirectShaderCode code[SHADERS];
    static PdirectPipeline p[SHADERS];
    for (int i = 0; i < SHADERS; i++) {
        size_t bytes;
        const void *at = mesh_file(file, n, NAME[i], &bytes);
        CHECK(at && !pdirect_shader_load(&d, at, bytes, &code[i]), "%s: %s", NAME[i], d.error);
    }
    for (int i = 0; i < FRAG; i++) CHECK(!pdirect_pipeline_pack(&d, &(PdirectPipelineDesc){.vs = &code[i], .ps = &code[FRAG]}, &p[i]), "%s: %s", NAME[i], d.error);
    for (int i = TASK; i < SHADERS; i++) CHECK(!pdirect_compute_pack(&d, &code[i], &p[i]), "%s: %s", NAME[i], d.error);
    CHECK(pdirect_pipeline_pack(&d, &(PdirectPipelineDesc){.vs = &code[MESH], .ps = &code[FRAG], .topology = PDIRECT_TRIANGLE_STRIP}, &(PdirectPipeline){0}) == PDIRECT_ERR_ARGUMENT, "strips");
    PdirectShaderCode wide = code[MESH];
    wide.info.header.wave_size = 64;
    CHECK(pdirect_pipeline_pack(&d, &(PdirectPipelineDesc){.vs = &wide, .ps = &code[FRAG]}, &(PdirectPipeline){0}) == PDIRECT_ERR_SHADER, "64-thread mesh waves");

    static Pm4State s;
    Pkt pk;
    uint32_t at = 0, reg, value, same = 0;
    int space;
    while (pm4_next(p[MESH].words, p[MESH].count, &at, &pk) > 0) pm4_apply(&s, &pk);
    char path[512];
    snprintf(path, sizeof path, "%s/radv_mesh.txt", golden_dir);
    f = fopen(path, "r");
    CHECK(f, "%s", path);
    while (fscanf(f, "%d %x %x ", &space, &reg, &value) == 3) {
        const uint32_t *v = space == SPACE_CX ? s.cx : space == SPACE_SH ? s.sh : s.uc;
        const uint8_t *set = space == SPACE_CX ? s.cx_set : space == SPACE_SH ? s.sh_set : s.uc_set;
        CHECK(set[reg] && v[reg] == value, "%s: RADV %08x, here %s%08x", pm4_reg_name(space, reg), value, set[reg] ? "" : "not set ", v[reg]);
        same++;
    }
    fclose(f);
    CHECK(same == 15, "%u registers", same);

    PdirectMem m;
    CHECK(!pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, 1 << 20, 65536, &m), "%s", d.error);
    const uint32_t lo = (uint32_t)m.gpu, hi = (uint32_t)(m.gpu >> 32);
    PdirectFrame fr;
    CHECK(!pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 4096, .table_bytes = 4096, .labels = 4}, 1, &fr), "%s", d.error);
    PdirectCmd *c = &fr.chunk[0];
    pdirect_bind_pipeline(c, &p[VERT]);
    pdirect_draw_indirect(c, &(PdirectIndirect){m.gpu, 1, 0, 0});
    LAST("one draw", 0xc0021100, 1, lo, hi, 0xc0032400, 0, 0x8c, 0, 2);
    pdirect_draw_indirect(c, &(PdirectIndirect){m.gpu, 3, 0, 0});
    LAST("draws", 0xc0021100, 1, lo, hi, 0xc0082c00, 0, 0x8c, 0, 0, 3, 0, 0, 16, 2);
    pdirect_draw_indexed16_indirect(c, m.gpu + 1024, 1536, &(PdirectIndirect){m.gpu, 1, 0, 0});
    LAST("indexed", 0xc0017a00, 0x20000243, 0, 0xc0012600, lo + 1024, hi, 0xc0001300, 0x600, 0xc0021100, 1, lo, hi, 0xc0032500, 0, 0x8c, 0, 0);
    pdirect_draw_indexed16_indirect(c, m.gpu + 1024, 1536, &(PdirectIndirect){m.gpu, 5, 0, m.gpu + 48});
    LAST("indexed, counted", 0xc0021100, 1, lo, hi, 0xc0083800, 0, 0x8c, 0, 0x40000000, 5, lo + 48, hi, 20, 0);
    pdirect_draw_indexed_indirect(c, &(PdirectIndices){m.gpu + 1024, 700, PDIRECT_INDEX_32}, &(PdirectIndirect){m.gpu, 1, 0, 0});
    LAST("32-bit indices", 0xc0017a00, 0x20000243, 1, 0xc0012600, lo + 1024, hi, 0xc0001300, 700, 0xc0021100, 1, lo, hi, 0xc0032500, 0, 0x8c, 0, 0);
    pdirect_draw_instanced(c, &(PdirectIndices){m.gpu + 1024, 1000, PDIRECT_INDEX_32}, &(PdirectDraw){900, 7, 0, -3});
    LAST("instanced", 0xc0017600, 0x8c, 0xfffffffd, 0xc0017a00, 0x20000243, 1, 0xc0002f00, 7, 0xc0042700, 1000, lo + 1024, hi, 900, 0);
    pdirect_draw_instanced(c, &(PdirectIndices){m.gpu + 1027, 1000, PDIRECT_INDEX_8}, &(PdirectDraw){900, 1, 0, 0});
    LAST("8-bit indices", 0xc0017a00, 0x20000243, 2, 0xc0002f00, 1, 0xc0042700, 1000, lo + 1027, hi, 900, 0);
    pdirect_draw_instanced(c, NULL, &(PdirectDraw){4, 2, 0, 12});
    LAST("not indexed", 0xc0017600, 0x8c, 12, 0xc0002f00, 2, 0xc0012d00, 4, 2);
    uint32_t *before = c->cur;
    pdirect_draw_instanced(c, NULL, &(PdirectDraw){4, 0, 0, 12}), pdirect_draw_instanced(c, NULL, &(PdirectDraw){0, 1, 0, 12});
    CHECK(c->cur == before && !c->error, "nothing to draw");
    REFUSED(pdirect_draw_instanced(c, &(PdirectIndices){m.gpu + 1026, 10, PDIRECT_INDEX_32}, &(PdirectDraw){3, 1, 0, 0}));
    REFUSED(pdirect_draw_instanced(c, &(PdirectIndices){m.gpu + 1, 10, PDIRECT_INDEX_16}, &(PdirectDraw){3, 1, 0, 0}));
    REFUSED(pdirect_draw_instanced(c, &(PdirectIndices){m.gpu, 10, 3}, &(PdirectDraw){3, 1, 0, 0}));
    pdirect_bind_pipeline(c, &p[INSTANCE]);
    pdirect_draw_instanced(c, NULL, &(PdirectDraw){3, 2, 5, 0});
    LAST("first instance, direct", 0xc0017600, 0x8d, 5, 0xc0002f00, 2, 0xc0012d00, 3, 2);
    pdirect_draw_indirect(c, &(PdirectIndirect){m.gpu, 1, 0, 0});
    LAST("first instance", 0xc0032400, 0, 0x8c, 0x8d, 2);
    pdirect_bind_pipeline(c, &p[DRAW]);                              // one draw, but its number is asked for
    pdirect_draw_indirect(c, &(PdirectIndirect){m.gpu, 1, 32, 0});
    LAST("draw number", 0xc0082c00, 0, 0x8c, 0, 0x8000008d, 1, 0, 0, 32, 2);
    REFUSED(pdirect_draw_indirect(c, &(PdirectIndirect){m.gpu + 2, 1, 0, 0}));
    REFUSED(pdirect_draw_mesh(c, 1, 1, 1));
    REFUSED(pdirect_dispatch_indirect(c, m.gpu));
    pdirect_bind_pipeline(c, &p[FILL]);
    pdirect_barrier(c, PDIRECT_ACCESS_SHADER_WRITE, PDIRECT_ACCESS_INDIRECT);
    LAST("barrier", 0xc0004600, 0x40f, 0xc0004600, 0x410, 0xc0004600, 0x407, 0xc0004200, 0);
    pdirect_dispatch_indirect(c, m.gpu);
    LAST("dispatch", 0xc0021102, 1, lo, hi, 0xc0011602, 0, 0x2045);
    pdirect_bind_pipeline(c, &p[COUNT]);
    pdirect_dispatch_indirect(c, m.gpu);
    LAST("group count", 0xc0044000, 1, lo, hi, 0x2e44, 0, 0xc0044000, 1, lo + 4, hi, 0x2e45, 0, 0xc0044000, 1, lo + 8, hi, 0x2e46, 0, 0xc0021102, 1, lo, hi, 0xc0011602, 0, 0x2045);
    REFUSED(pdirect_dispatch_indirect(c, m.gpu + 1));

    // The full barrier, then the one that leaves L2 alone: the release differs in the two bits that write L2 back and empty it.
    for (int keep = 0; keep < 2; keep++) {
        uint32_t *from = c->cur;
        pdirect_barrier(c, PDIRECT_ACCESS_ALL_ | (keep ? PDIRECT_ACCESS_KEEP_L2 : 0), PDIRECT_ACCESS_ALL_);
        while (from < c->cur && from[0] != 0xc0064900) from++;
        CHECK(from < c->cur && (from[1] >> 12 & 0xfff) == (keep ? 0x40fu : 0x70fu), "keep %d: release %08x", keep, from[1]);
    }
    REFUSED(pdirect_barrier(c, PDIRECT_ACCESS_KEEP_L2, PDIRECT_ACCESS_ALL_));
    REFUSED(pdirect_barrier(c, PDIRECT_ACCESS_DEPTH, PDIRECT_ACCESS_ALL_ | PDIRECT_ACCESS_KEEP_L2));

    pdirect_bind_pipeline(c, &p[MESH]);
    pdirect_draw_mesh(c, 8, 5, 16);
    LAST("mesh", 0xc0037600, 0x8c, 8, 5, 16, PKT3(PKT_NUM_INSTANCES, 1), 1, 0xc0012d00, 640, 2);
    uint32_t *was = c->cur;
    pdirect_draw_mesh(c, 8, 0, 16);
    CHECK(c->cur == was && !c->error, "a mesh draw without groups");
    REFUSED(pdirect_draw_mesh(c, 1 << 12, 1 << 11, 1));
    REFUSED(pdirect_draw_mesh(c, ~0u, ~0u, ~0u));

    CHECK(pdirect_task_bytes(1, 0) == 256 && pdirect_task_bytes(20, 256) == 32 * 32 + 32 * 256 && pdirect_task_bytes(33, 4096) == 64 * 32 + 64 * 4096, "sizes");
    PdirectTaskBatch b;
    REFUSED(pdirect_task_batch(c, &b, m.gpu + 16, 20, 256));
    REFUSED(pdirect_task_batch(c, &b, m.gpu, PDIRECT_TASK_GROUPS_MAX + 1, 256));
    CHECK(p[TASK].payload_bytes == 256 && p[MESHTASK].payload_bytes == 256, "%u", p[TASK].payload_bytes);
    pdirect_task_batch(c, &b, m.gpu, 20, 256);
    CHECK(!c->error && b.groups == 20, "%s", pdirect_result_name(c->error));
    const uint32_t *ring = (const uint32_t *)(const void *)(c->table_cpu + (b.rings - c->table_gpu));
    CHECK(!memcmp(ring, d.sync.cpu + 256, 8) && ring[1] >> 31, "the way to scratch memory");
    CHECK(ring[28] == lo && ring[30] == 32 * 32 && ring[32] == lo + 1024 && ring[34] == 32 * 256 && ring[31] == 0x31016fac, "%x %x %x %x", ring[28], ring[30], ring[32], ring[34]);
    REFUSED(pdirect_draw_tasks(c, &b));
    REFUSED(pdirect_draw_mesh(c, 0, 0, 0); pdirect_dispatch_tasks(c, &b, 20, 1, 1));
    pdirect_bind_pipeline(c, &p[TASK]);
    REFUSED(pdirect_dispatch_tasks(c, &b, 19, 1, 1));
    REFUSED(pdirect_dispatch_indirect(c, m.gpu));
    pdirect_dispatch_tasks(c, &b, 10, 2, 1);
    LAST("tasks", 0xc0037600, 0x240u + p[TASK].first[PDIRECT_STAGE_CS][PDIRECT_US_GROUP_COUNT], 10, 2, 1, 0xc0031502, 10, 2, 1, 0xa045); // 32 threads a wave
    pdirect_barrier(c, PDIRECT_ACCESS_SHADER_WRITE, PDIRECT_ACCESS_SHADER_READ | PDIRECT_ACCESS_INDIRECT);
    pdirect_bind_pipeline(c, &p[MESHTASK]);
    REFUSED(pdirect_draw_mesh(c, 1, 1, 1));
    REFUSED(pdirect_draw_tasks(c, &(PdirectTaskBatch){0}));
    pdirect_draw_tasks(c, &b);
    const uint64_t scratch = d.sync.gpu + 256;
    LAST("task draw", 0xc0027600, 0x82, (uint32_t)b.rings, (uint32_t)(b.rings >> 32), 0xc0021100, 1, lo, hi, 0xc0082c00, 0, 0, 0, 0x8000008f, 20, 0, 0, 32, 2,
         0xc0027600, 0x82, (uint32_t)scratch, (uint32_t)(scratch >> 32));
    host_gpu.skip_draws = 1;
    CHECK(!pdirect_submit(&fr, 0, 0, NULL), "%s", d.error);
    host_gpu.skip_draws = 0;
    pdirect_close(&d);
}

// A vertex shader with scratch memory must switch late allocation off, and the next pipeline must switch it on again.
static void late_allocation(void) {
    PdirectDevice d;
    Demo m;
    PdirectConfig cfg = {.flags = PDIRECT_CHECK | PDIRECT_NO_SUSPEND, .frames = 1, .frame_dwords = 16384, .frame_table_bytes = 65536,
                         .low_bytes = 8u << 20, .main_bytes = 64u << 20, .scratch_wave_bytes = 1024, .scratch_waves = 256};
    CHECK(!pdirect_open(&d, &cfg) && !demo_init(&m, &d, W, H), "%s", d.error);
    PdirectShaderCode vs = m.gear_vs;
    vs.info.program.scratch_bytes_per_wave = 1024;
    PdirectPipeline with, without;
    PdirectPipelineDesc desc = {.vs = &vs, .ps = &m.color_ps};
    CHECK(!pdirect_pipeline_pack(&d, &desc, &with), "%s", d.error);
    desc.vs = &m.gear_vs;
    CHECK(!pdirect_pipeline_pack(&d, &desc, &without), "%s", d.error);
    static const uint32_t WANT[2][2] = {{0xffff, 0x3fffff}, {0x24ffff, 0x3ffff3}};      // RSRC4, RSRC3: with, then without
    static Pm4State s;
    Pkt p;
    for (int i = 0; i < 2; i++) {
        const PdirectPipeline *l = i ? &without : &with;
        uint32_t at = 0;
        while (pm4_next(l->words, l->count, &at, &p) > 0) pm4_apply(&s, &p);
        CHECK(s.sh[SH_SPI_SHADER_PGM_RSRC4_GS] == WANT[i][0] && s.sh[SH_SPI_SHADER_PGM_RSRC3_GS] == WANT[i][1], "%d: %08x %08x", i,
              s.sh[SH_SPI_SHADER_PGM_RSRC4_GS], s.sh[SH_SPI_SHADER_PGM_RSRC3_GS]);
    }
    pdirect_close(&d);
}

static void failures(void) {
    PdirectDevice d;
    Demo m;
    PdirectFrame f;
    open_device(&d, PDIRECT_NO_SUSPEND, 65536);
    CHECK(!demo_init(&m, &d, W, H), "%s", d.error);
    PdirectMem color;
    CHECK(!pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, m.color_surface.bytes, 65536, &color), "%s", d.error);
    // a chunk that outgrows its slot stops, and its neighbour is untouched
    PdirectChunkPlan plan[3] = {{.dwords = 64, .labels = 1}, {.dwords = 64}, {.dwords = 20000, .starts_part = 1, .labels = 2}};
    CHECK(!pdirect_frame_begin(&d, plan, 3, &f) && f.part_count == 2, "%s", d.error);
    f.chunk[1].begin[0] = 0x12345678;
    pdirect_bind_pipeline(&f.chunk[0], &m.gear);
    CHECK(f.chunk[0].error == PDIRECT_ERR_CHUNK_FULL && f.chunk[1].begin[0] == 0x12345678, "%d", f.chunk[0].error);
    CHECK(pdirect_submit(&f, 0, 0, NULL) == PDIRECT_ERR_CHUNK_FULL, "%s", d.error);
    // padding of 19,000 dwords needs two NOPs; two barriers in one chunk use two labels
    pdirect_full_barrier(&f.chunk[2]), pdirect_full_barrier(&f.chunk[2]);
    CHECK(!pdirect_submit(&f, 1, 0, NULL), "%s", d.error);
    CHECK(!pdirect_frame_begin(&d, plan, 3, &f), "%s", d.error);
    pdirect_full_barrier(&f.chunk[0]), pdirect_full_barrier(&f.chunk[0]);
    CHECK(f.chunk[0].error == PDIRECT_ERR_TABLE_FULL, "%d", f.chunk[0].error);
    // the checker refuses an address outside the heaps, before the GPU sees it
    CHECK(!pdirect_frame_begin(&d, plan, 3, &f), "%s", d.error);
    pdirect_fill(&f.chunk[0], 0x123456789000ull, 4096, 0);
    CHECK(pdirect_submit(&f, 0, 0, NULL) == PDIRECT_ERR_STREAM && strstr(d.error, "not mapped"), "%s", d.error);
    CHECK(!pdirect_frame_begin(&d, plan, 3, &f), "%s", d.error);
    CHECK(pdirect_table(&f.chunk[0], 16, 16, &plan[0].dwords) == NULL && f.chunk[0].error == PDIRECT_ERR_TABLE_FULL, "tables");
    CHECK(!pdirect_submit(&f, 1, 0, NULL), "%s", d.error);
    // a GPU that stops: the wait ends, and the breadcrumb names the pass
    uint32_t *start = (uint32_t *)(void *)(d.sync.cpu + 64);
    host_gpu.hang = 1;
    PdirectFence fence;
    CHECK(!demo_frame(&m, &d, DEMO_TRIANGLE, color.gpu, 0, 0, 0, &fence, NULL), "%s", d.error);
    *start = 2;                                    // what the command processor would have written on its way in
    CHECK(pdirect_fence_wait(&d, fence, 5) == PDIRECT_ERR_TIMEOUT && strstr(d.error, "started pass 2 and finished pass 0"), "%s", d.error);
    host_gpu.hang = 0;
    __atomic_store_n((uint32_t *)(void *)d.sync.cpu, fence.value, __ATOMIC_RELEASE);
    pdirect_close(&d);
}

static void draw_cost(void) {                      // not a gate on a PC, but a regression here is one there
    PdirectDevice d;
    Demo m;
    open_device(&d, 0, demo_frame_dwords(10000) + 4096);
    CHECK(!demo_init(&m, &d, W, H), "%s", d.error);
    PdirectMem color;
    CHECK(!pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, m.color_surface.bytes, 65536, &color), "%s", d.error);
    host_gpu.hang = 1;                             // do not rasterize 10,000 gears
    uint64_t ns = 0;
    PdirectFence fence;
    PdirectResult r = demo_frame(&m, &d, DEMO_GEARS, color.gpu, 0, 10000, 0, &fence, &ns);
    CHECK(!r, "%s", d.error);
    printf("10,000 uniform-only draws: %.0f ns a draw, %.0f dwords a draw (sanitizers on: only the second number counts)\n",
           (double)ns / 10000, (double)d.stats.dwords / 10000);
    CHECK(d.stats.dwords < 450000, "%llu dwords", (unsigned long long)d.stats.dwords);
    host_gpu.hang = 0;
    __atomic_store_n((uint32_t *)(void *)d.sync.cpu, fence.value, __ATOMIC_RELEASE);
    pdirect_close(&d);
}

static uint32_t bits_of(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void adapter_state(void) {           // what pdirect_nvn2 needs beyond the demos
    PdirectDevice d;
    Demo m;
    PdirectFrame f;
    PdirectChunkPlan plan = {.dwords = 8192, .table_bytes = 4096, .labels = 1};
    static Pm4State s;
    open_device(&d, PDIRECT_NO_SUSPEND, 65536);
    CHECK(!demo_init(&m, &d, W, H), "%s", d.error);
    PdirectSurface small;
    PdirectMem mem;
    const PdirectSurfaceDesc small_desc = {.format = PDIRECT_FORMAT_RGBA8_UNORM, .width = 512, .height = 1024, .depth = 1, .mips = 1, .samples = 1};
    CHECK(pdirect_surface_layout(&small_desc, &small), "surface");
    CHECK(!pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, small.bytes > m.color_surface.bytes ? small.bytes : m.color_surface.bytes, 65536, &mem), "%s", d.error);
    // targets of different sizes: the area both have
    CHECK(!pdirect_frame_begin(&d, &plan, 1, &f), "%s", d.error);
    PdirectCmd *c = &f.chunk[0];
    pdirect_set_targets(c, &(PdirectTargets){.color = {{.surface = &m.color_surface, .gpu = mem.gpu}, {.surface = &small, .gpu = mem.gpu}}});
    pdirect_set_viewport_minus_w(c, 10, 20, 100, -50, 0.25f, 0.75f);
    pdirect_set_stencil_faces(c, (PdirectStencilRef){1, 2, 3}, (PdirectStencilRef){4, 5, 6});
    CHECK(!c->error, "%s", pdirect_result_name(c->error));
    Pkt k;
    uint32_t at = 0;
    memset(&s, 0, sizeof s);
    while (at < (uint32_t)(c->cur - c->begin) && pm4_next(c->begin, (uint32_t)(c->cur - c->begin), &at, &k) > 0) pm4_apply(&s, &k);
    CHECK(s.cx[CX_PA_SC_SCREEN_SCISSOR_TL + 1] == (512u | (uint32_t)H << 16), "%08x", s.cx[CX_PA_SC_SCREEN_SCISSOR_TL + 1]);
    const uint32_t *v = &s.cx[CX_PA_CL_VPORT_XSCALE];
    CHECK(v[0] == bits_of(50) && v[1] == bits_of(60) && v[2] == bits_of(-25) && v[3] == bits_of(-5), "%08x %08x %08x %08x", v[0], v[1], v[2], v[3]);
    CHECK(v[4] == bits_of(0.25f) && v[5] == bits_of(0.5f), "z = -w at 0.25, z = w at 0.75: %08x %08x", v[4], v[5]);
    CHECK(s.cx[CX_PA_SC_VPORT_ZMIN_0] == bits_of(0.25f) && s.cx[CX_PA_SC_VPORT_ZMIN_0 + 1] == bits_of(0.75f), "depth range");
    CHECK(s.cx[CX_DB_STENCILREFMASK] == 0x01030201 && s.cx[CX_DB_STENCILREFMASK + 1] == 0x01060504, "%08x %08x", s.cx[CX_DB_STENCILREFMASK], s.cx[CX_DB_STENCILREFMASK + 1]);
    // no targets: the size given, and no colour or depth
    at = (uint32_t)(c->cur - c->begin);
    pdirect_set_targets(c, &(PdirectTargets){.width = 300, .height = 200});
    pdirect_set_viewport(c, 0, 0, 300, 200, 0, 1);
    while (at < (uint32_t)(c->cur - c->begin) && pm4_next(c->begin, (uint32_t)(c->cur - c->begin), &at, &k) > 0) pm4_apply(&s, &k);
    CHECK(s.cx[CX_PA_SC_SCREEN_SCISSOR_TL + 1] == (300u | 200u << 16) && v[4] == bits_of(1) && v[5] == 0, "%08x", s.cx[CX_PA_SC_SCREEN_SCISSOR_TL + 1]);
    CHECK(!s.cx[CX_CB_COLOR0_INFO] && !s.cx[CX_CB_COLOR0_INFO + 15] && !s.cx[CX_DB_Z_INFO] && !s.cx[CX_DB_Z_INFO + 1], "a target is left");
    pdirect_set_targets(c, &(PdirectTargets){0});
    CHECK(c->error == PDIRECT_ERR_ARGUMENT, "no targets and no size: %s", pdirect_result_name(c->error));
    // logic op 0 clears when it is on, and copies when it is not; clip space from -w
    PdirectPipelineDesc desc = {.vs = &m.gear_vs, .ps = &m.color_ps};
    for (int i = 0; i < 4; i++) {
        PdirectPipeline p;
        desc.rop3 = i == 2 ? 0x66 : 0, desc.rop3_on = i == 1 || i == 2, desc.depth_minus_w = i == 3;
        CHECK(!pdirect_pipeline_pack(&d, &desc, &p), "%s", d.error);
        memset(&s, 0, sizeof s), at = 0;
        while (pm4_next(p.words, p.count, &at, &k) > 0) pm4_apply(&s, &k);
        static const uint8_t WANT[4] = {0xcc, 0, 0x66, 0xcc};
        CHECK((s.cx[CX_CB_COLOR_CONTROL] >> 16 & 0xff) == WANT[i], "%d: %08x", i, s.cx[CX_CB_COLOR_CONTROL]);
        CHECK(!(s.cx[CX_PA_CL_CLIP_CNTL] & F_PA_CL_CLIP_CNTL__DX_CLIP_SPACE_DEF(1)) == (i == 3), "%d: %08x", i, s.cx[CX_PA_CL_CLIP_CNTL]);
    }
    pdirect_close(&d);
}

static void review_fixes(void) {            // each of these was once wrong
    PdirectDevice d;
    PdirectFrame f;
    PdirectFence fence;
    PdirectChunkPlan plan = {.dwords = 256, .table_bytes = 4096};
    open_device(&d, 0, 16384);
    CHECK(!pdirect_frame_begin(&d, &plan, 1, &f), "%s", d.error);
    uint64_t dwords = d.stats.dwords;
    uint32_t table;
    CHECK(pdirect_table(&f.chunk[0], 1000, 16, &table), "table");
    uint64_t before = host_gpu.flushed;
    d.submitted = UINT32_MAX;                // the next fence must not be 0, which means "never submitted"
    __atomic_store_n((uint32_t *)(void *)d.sync.cpu, UINT32_MAX, __ATOMIC_RELEASE);
    CHECK(!pdirect_submit(&f, 0, 0, &fence), "%s", d.error);
    CHECK(fence.value == 1 && d.frame_fence[f.slot].value == 1, "fence %u", fence.value);
    CHECK(host_gpu.flushed - before == (d.stats.dwords - dwords) * 4 + 1000, "%llu bytes flushed", (unsigned long long)(host_gpu.flushed - before));
    CHECK(pdirect_display_open(&d, 1u << 31, 1u << 31) == PDIRECT_ERR_ARGUMENT, "a size that overflows");
    pdirect_close(&d);
}

static void ring(void) {                   // frames of uneven size out of rings; the GPU is up to three behind. Three, the end that is too short, and the new one: five times the largest
    PdirectDevice d;
    PdirectConfig cfg = {.flags = PDIRECT_CHECK, .frames = 8, .frame_dwords = 32768, .frame_table_bytes = 65536, .ring_dwords = 5 * 32768, .ring_table_bytes = 5 * 65536, .low_bytes = 4 << 20};
    CHECK(!pdirect_open(&d, &cfg), "%s", d.error);
    struct { uint8_t *table; uint32_t *word, words, bytes, fence; } was[400];
    uint32_t noise = 1, most = 0, done = 0, *seen = (uint32_t *)(void *)d.sync.cpu;
    host_gpu.hang = 1;
    for (uint32_t i = 0; i < 400; i++) {
        noise = noise * 1103515245 + 12345;
        const uint32_t behind = noise >> 16 & 3;
        while (i - done > behind) done++;
        __atomic_store_n(seen, done, __ATOMIC_RELEASE);
        PdirectFrame f;
        const PdirectChunkPlan plan[2] = {{.dwords = 8000, .table_bytes = 32768, .starts_part = 1}, {.dwords = 8000, .table_bytes = 32768, .starts_part = 1}};
        CHECK(!pdirect_frame_begin(&d, plan, 2, &f), "%s", d.error);
        const uint32_t parts = 1 + (noise >> 20 & 1);
        for (uint32_t k = 0; k < parts; k++) {
            uint32_t at;
            was[i].bytes = 256 + (noise >> 8 & 0x7e00);
            was[i].table = pdirect_table(&f.chunk[k], was[i].bytes, 256, &at);
            CHECK(was[i].table, "table");
            memset(was[i].table, (int)i, was[i].bytes);
            for (uint32_t n = 0; n < (noise >> 12 & 63); n++) pdirect_fill(&f.chunk[k], d.sync.gpu + 2048, 4, i);
            PdirectFence fence;
            was[i].word = f.part_begin[k];
            CHECK(!pdirect_submit(&f, k, 0, &fence), "%s", d.error);
            was[i].words = (uint32_t)(f.part_tail[k] - f.part_begin[k]);
            // the fence counts parts here, the test frames
            d.frame_fence[f.slot].value = i + 1;
        }
        for (uint32_t j = done; j < i; j++) {
            CHECK(was[j].table[0] == (uint8_t)j && was[j].table[was[j].bytes - 1] == (uint8_t)j, "frame %u wrote over the tables of %u, which the GPU still reads", i, j);
            CHECK(was[j].word >= was[i].word + was[i].words || was[i].word >= was[j].word + was[j].words, "the commands of %u and %u", i, j);
        }
        if (i - done > most) most = i - done;
    }
    CHECK(most == 3 && !d.stats.wait_ns, "%u behind, waited %llu", most, (unsigned long long)d.stats.wait_ns);
    host_gpu.hang = 0;
    __atomic_store_n(seen, d.submitted, __ATOMIC_RELEASE);
    pdirect_close(&d);
}

// Who mapped, handed out, freed and unmapped what: in this order, and as much of it back as there was.
static struct { uint32_t of[4]; int64_t mapped; PdirectMemEvent last[4]; } events;
static void on_event(void *ctx, const PdirectMemEvent *e) {
    CHECK(ctx == &events && e->what < 4 && e->gpu && e->size && !e->caller == (e->what <= PDIRECT_MEM_UNMAPPED), "event %u of 0x%llx", e->what, (unsigned long long)e->gpu);
    events.of[e->what]++, events.last[e->what] = *e;
    events.mapped += e->what == PDIRECT_MEM_MAPPED ? (int64_t)e->size : e->what == PDIRECT_MEM_UNMAPPED ? -(int64_t)e->size : 0;
}
static void memory_events(void) {
    PdirectDevice d = {0};
    PdirectMem m;
    const PdirectConfig c = {.frames = 3, .frame_dwords = 64 << 10, .frame_table_bytes = 1 << 20, .low_bytes = 16 << 20, .own_bytes = 256 << 10, .scratch_wave_bytes = 16 << 10, .scratch_waves = 64, .mem_event = on_event, .mem_ctx = &events};
    CHECK(!pdirect_open(&d, &c), "%s", d.error);
    CHECK(!pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, 1 << 20, 256, &m), "%s", d.error);
    const uint32_t unmapped = events.of[PDIRECT_MEM_UNMAPPED];
    const uint64_t at = m.gpu;
    CHECK(events.last[PDIRECT_MEM_MAPPED].gpu == at && events.last[PDIRECT_MEM_ALLOCATED].gpu == at && events.last[PDIRECT_MEM_ALLOCATED].size == 1 << 20, "no events for 0x%llx", (unsigned long long)at);
    CHECK(!pdirect_mem_retire(&d, &m, (PdirectFence){d.submitted}), "%s", d.error);
    CHECK(events.last[PDIRECT_MEM_RETIRED].gpu == at && events.last[PDIRECT_MEM_RETIRED].fence == d.submitted && events.of[PDIRECT_MEM_UNMAPPED] == unmapped, "its retirement");
    pdirect_mem_poll(&d);
    CHECK(events.last[PDIRECT_MEM_UNMAPPED].gpu == at && events.of[PDIRECT_MEM_UNMAPPED] == unmapped + 1, "it is still mapped");
    pdirect_close(&d);
    CHECK(!events.mapped && events.of[PDIRECT_MEM_MAPPED] == events.of[PDIRECT_MEM_UNMAPPED], "%lld bytes are left", (long long)events.mapped);
}

int main(int argc, char **argv) {
    if (argc < 2) return fprintf(stderr, "usage: test_core GOLDEN_DIR [--update] [--images DIR]\n"), 2;
    golden_dir = argv[1];
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--update")) update = 1;
        if (!strcmp(argv[i], "--verbose")) verbose = 1;                     // also the accepted differences to RADV
        if (!strcmp(argv[i], "--images") && i + 1 < argc) image_dir = argv[++i];
        if (!strcmp(argv[i], "--dispatch") && i + 1 < argc) scratch_file = argv[++i];
        if (!strcmp(argv[i], "--mesh") && i + 1 < argc) mesh_bin = argv[++i];
    }
    if (scratch_file) return dispatch(), printf("%d checks\n", checks), 0;
    if (mesh_bin) return mesh(), printf("%d checks\n", checks), 0;
    scenes();
    radv();
    late_allocation();
    rbplus();
    failures();
    review_fixes();
    adapter_state();
    ring();
    memory_events();
    draw_cost();
    printf("%d checks\n", checks);
    return 0;
}

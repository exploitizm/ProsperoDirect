// Game-free standalone multi-pass NVN2 op-log scene (M6 gate 2).
// Exercises pdirect_nvn2 end-to-end using only public headers (pdirect/pdirect.h, pdirect/nvn2.h):
//   - Guest memory mapping (CPU-visible pool for vertices, indices, UBOs, and texture staging)
//   - Global texture & sampler descriptor heaps (T# + S# indexed by combined NVN2 handle)
//   - Pass 0: Colour clear (deep blue) + HTILE depth clear (1.0)
//   - Pass 1: Indexed textured quad at z=0.5 (4x4 green/white checkerboard)
//   - Pass 2: Occluded red quad at z=0.8 (must be rejected by depth test LESS)
//   - Pass 3: Semi-transparent orange QUADS draw at z=0.2 with alpha blend + scissor clip
//   - Readback verification at 5 probe points + optional present to display.
#include "nvn2_scene.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nvn2_quad.vs.h"
#include "nvn2_tex.ps.h"

typedef struct {
    uint8_t *buf;
    size_t   len, cap;
} OpLog;

static int emit(OpLog *l, uint32_t op, const void *pay, size_t psz) {
    const size_t sz = (sizeof(PdirectNvn2OpHdr) + psz + 7u) & ~7u;
    if (l->len + sz > l->cap) {
        size_t nc = l->cap ? l->cap * 2 : 8192;
        while (nc < l->len + sz) nc *= 2;
        uint8_t *nb = realloc(l->buf, nc);
        if (!nb) return 0;
        l->buf = nb, l->cap = nc;
    }
    PdirectNvn2OpHdr h = {op, (uint32_t)sz};
    memcpy(l->buf + l->len, &h, sizeof h);
    if (psz) memcpy(l->buf + l->len + sizeof h, pay, psz);
    if (sz > sizeof h + psz) memset(l->buf + l->len + sizeof h + psz, 0, sz - sizeof h - psz);
    l->len += sz;
    return 1;
}

static int provide_shader(void *ctx, const PdirectNvn2Prog *prog, int stage, const PdirectNvn2Variant *v, PdirectNvn2Shader *out) {
    ((Nvn2SceneResult *)ctx)->cull_asked += v->cull;   // the plain shader will do
    memset(out, 0, sizeof *out);
    if (prog->serial == 1 && stage == PDIRECT_NVN2_STAGE_VS) {
        out->agcsh = SH_NVN2_QUAD_VS, out->size = sizeof SH_NVN2_QUAD_VS;
        return 1;
    }
    if (prog->serial == 1 && stage == PDIRECT_NVN2_STAGE_FS) {
        out->agcsh = SH_NVN2_TEX_PS, out->size = sizeof SH_NVN2_TEX_PS;
        return 1;
    }
    return 0;
}

static void scene_log(void *ctx, const char *line) {
    Nvn2SceneResult *out = ctx;
    if (out && !out->error[0]) snprintf(out->error, sizeof out->error, "%s", line);
}

static int near_rgb(const uint8_t px[4], int er, int eg, int eb, int tol) {
    return abs((int)px[0] - er) <= tol && abs((int)px[1] - eg) <= tol && abs((int)px[2] - eb) <= tol;
}

typedef struct { float pos[3], uv[3]; } SceneVert;
typedef struct { float scale[2], offset[2], tint[4]; } SceneUbo;

static void scene_passed(void *ctx, uint32_t submission, const PdirectNvn2OpSetRt *targets, uint32_t draws) {
    Nvn2SceneResult *r = ctx;
    (void)submission, (void)targets;
    r->passes++, r->pass_draws += draws;
}
static void scene_stepped(void *ctx, uint64_t done, const PdirectNvn2OpSetRt *targets, uint64_t program) {
    (void)done, (void)targets, (void)program;
    ((Nvn2SceneResult *)ctx)->steps++;
}

static void scene_timed(void *ctx, const PdirectNvn2Span *spans, uint32_t count) {
    Nvn2SceneResult *r = ctx;
    for (uint32_t i = 0; i < count; i++, r->spans++)
        if (r->spans < sizeof r->span / sizeof *r->span) r->span[r->spans] = spans[i];
}

PdirectNvn2 *nvn2_scene_adapter;
static int scene_needed(void *ctx, uint64_t addr, uint64_t size) {       // all of it is there; a part twice would be a mistake
    static uint64_t seen;
    if (!((Nvn2SceneResult *)ctx)->needed) seen = 0;                     // another run
    const uint64_t first = (addr - 0x100000000ull) >> 16, pages = (size + 0xffff) >> 16, mask = (pages < 64 ? (1ull << pages) - 1 : ~0ull) << first;
    if (seen & mask) snprintf(((Nvn2SceneResult *)ctx)->error, 160, "memory asked for twice: 0x%llx", (unsigned long long)addr);
    seen |= mask, ((Nvn2SceneResult *)ctx)->needed += (uint32_t)pages;
    return 1;
}
int nvn2_scene_run(PdirectDevice *d, uint32_t width, uint32_t height, int present, int watch, uint8_t *save_rgba, Nvn2SceneResult *out) {
    Nvn2SceneResult local = {0};
    if (!out) out = &local;
    memset(out, 0, sizeof *out);
    out->width = width, out->height = height;

    PdirectNvn2 *n = NULL;
    PdirectNvn2Config cfg = {.textures = 256, .samplers = 64, .parts = 4, .depth_minus_w = 0};
    PdirectNvn2Host host = {.ctx = out, .shader = provide_shader, .log = scene_log};
    if (watch & 2) cfg.keep_l2 = cfg.cull = 1;
    if (watch & 4) cfg.rbplus = cfg.copy_uniforms = 1;
    if (watch & 8) cfg.gpu_upload = cfg.astc_bc1 = cfg.drop_pages = 1, host.guest_needed = scene_needed;
    if (watch & 1) cfg.step = 1, cfg.time_spans = 1, host.timed = scene_timed, host.passed = scene_passed, host.stepped = scene_stepped;
    PdirectResult r = pdirect_nvn2_open(d, &cfg, &host, &n);
    if (r) { snprintf(out->error, sizeof out->error, "pdirect_nvn2_open: %s", pdirect_result_name(r)); return 0; }
    nvn2_scene_adapter = n;

    // One 2 MiB guest pool for geometry, uniforms, and textures (CPU + GPU visible).
    enum { POOL_BYTES = 2 << 20 };
    const uint64_t GUEST_BASE = 0x100000000ull;
    PdirectMem pool = {0};
    r = pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, POOL_BYTES, 65536, &pool);
    if (r) { snprintf(out->error, sizeof out->error, "pool alloc: %s", pdirect_result_name(r)); pdirect_nvn2_close(n); return 0; }
    memset(pool.cpu, 0, POOL_BYTES);

    // Offsets inside the guest pool (64 KiB aligned for textures, 256 B aligned for UBOs/geometry).
    enum {
        OFF_VB       = 0x00000,
        OFF_IB       = 0x01000,
        OFF_UBO0     = 0x02000,
        OFF_UBO1     = 0x02100,
        OFF_UBO2     = 0x02200,
        OFF_TEX_CHK  = 0x10000,
        OFF_TEX_WHT  = 0x20000,
        OFF_ASTC     = 0x30000,
        OFF_RT_COLOR = 0x40000,
        OFF_RT_DEPTH = 0xC0000,
    };

    // Geometry: 4 vertices for an indexed unit quad [-1, 1] at z=0.5, plus 4 vertices at z=0.8, plus 4 at z=0.2.
    static const SceneVert VERTS[12] = {
        // Quad 0 (z = 0.5, indexed, UVs cover 0..1)
        {{-0.75f, -0.75f, 0.5f}, {0.0f, 0.0f, 0.0f}},
        {{ 0.75f, -0.75f, 0.5f}, {1.0f, 0.0f, 0.0f}},
        {{ 0.75f,  0.75f, 0.5f}, {1.0f, 1.0f, 0.0f}},
        {{-0.75f,  0.75f, 0.5f}, {0.0f, 1.0f, 0.0f}},
        // Quad 1 (z = 0.8, occluded behind Quad 0)
        {{-0.50f, -0.50f, 0.8f}, {0.0f, 0.0f, 0.0f}},
        {{ 0.50f, -0.50f, 0.8f}, {1.0f, 0.0f, 0.0f}},
        {{ 0.50f,  0.50f, 0.8f}, {1.0f, 1.0f, 0.0f}},
        {{-0.50f,  0.50f, 0.8f}, {0.0f, 1.0f, 0.0f}},
        // Quad 2 (z = 0.2, in front, drawn as QUADS with alpha blend + scissor)
        {{-0.40f, -0.40f, 0.2f}, {0.0f, 0.0f, 0.0f}},
        {{ 0.40f, -0.40f, 0.2f}, {1.0f, 0.0f, 0.0f}},
        {{ 0.40f,  0.40f, 0.2f}, {1.0f, 1.0f, 0.0f}},
        {{-0.40f,  0.40f, 0.2f}, {0.0f, 1.0f, 0.0f}},
    };
    static const uint16_t INDICES[6] = {0, 1, 2, 0, 2, 3};
    const SceneUbo ubo0 = {{1.0f, 1.0f}, {0.0f, 0.0f}, {1.0f, 1.0f, 1.0f, 1.0f}};
    const SceneUbo ubo1 = {{1.0f, 1.0f}, {0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 1.0f}};   // red (should stay occluded)
    const SceneUbo ubo2 = {{1.0f, 1.0f}, {0.0f, 0.0f}, {1.0f, 0.5f, 0.0f, 0.5f}};   // 50% orange blend

    memcpy(pool.cpu + OFF_VB, VERTS, sizeof VERTS);
    memcpy(pool.cpu + OFF_IB, INDICES, sizeof INDICES);
    memcpy(pool.cpu + OFF_UBO0, &ubo0, sizeof ubo0);
    memcpy(pool.cpu + OFF_UBO1, &ubo1, sizeof ubo1);
    memcpy(pool.cpu + OFF_UBO2, &ubo2, sizeof ubo2);
    pdirect_mem_flush(&pool);

    r = pdirect_nvn2_map(n, GUEST_BASE, POOL_BYTES, pool.cpu, pool.gpu, watch & 8 ? PDIRECT_NVN2_MAP_LAZY : 0);
    if (r) { snprintf(out->error, sizeof out->error, "pdirect_nvn2_map: %s", pdirect_result_name(r)); goto done; }

    // Texture 1: 4x4 RGBA8 2x2-quadrant checkerboard (top-left/bottom-right = bright green, other = dark slate).
    uint8_t chk_px[4 * 4 * 4];
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) {
            const int bright = ((x >> 1) ^ (y >> 1)) == 0;
            uint8_t *p = chk_px + (y * 4 + x) * 4;
            p[0] = bright ? 40 : 20, p[1] = bright ? 220 : 40, p[2] = bright ? 80 : 60, p[3] = 255;
        }
    uint8_t wht_px[4 * 4 * 4];
    memset(wht_px, 255, sizeof wht_px);
    for (int i = 0; i < 16; i++) {                                       // the same picture as 4 x 4 plain ASTC blocks of 4 x 4 texels
        uint8_t *b = pool.cpu + OFF_ASTC + i * 16;
        b[0] = 0xfc, b[1] = 0xfd, memset(b + 2, 0xff, 6);
        for (int c = 0; c < 4; c++) b[8 + 2 * c] = b[9 + 2 * c] = chk_px[i * 4 + c];
    }

    PdirectNvn2Tex tex_chk = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .width = 4, .height = 4, .depth = 1, .levels = 1, .samples = 1},
                              .mem = GUEST_BASE + OFF_TEX_CHK, .serial = 1};
    PdirectNvn2Tex tex_wht = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .width = 4, .height = 4, .depth = 1, .levels = 1, .samples = 1},
                              .mem = GUEST_BASE + OFF_TEX_WHT, .serial = 2};
    PdirectNvn2Tex rt_col  = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x25, .flags = PDIRECT_NVN2_TEX_DISPLAY, .width = width, .height = height, .depth = 1, .levels = 1, .samples = 1},
                              .mem = GUEST_BASE + OFF_RT_COLOR, .serial = 3};
    PdirectNvn2Tex rt_dep  = {.d = {.target = PDIRECT_NVN2_TARGET_2D, .format = 0x34, .flags = PDIRECT_NVN2_TEX_COMPRESSIBLE, .width = width, .height = height, .depth = 1, .levels = 1, .samples = 1},
                              .mem = GUEST_BASE + OFF_RT_DEPTH, .serial = 4};

    if (watch & 8) tex_chk.d.format = 0x79, tex_chk.d.width = tex_chk.d.height = 16;
    PdirectNvn2CopyRegion reg4 = {0, 0, 0, 4, 4, 1};
    if ((!(watch & 8) && (r = pdirect_nvn2_write_texels(n, &tex_chk, NULL, &reg4, chk_px, 16, 64))) ||
        (r = pdirect_nvn2_write_texels(n, &tex_wht, NULL, &reg4, wht_px, 16, 64)) ||
        (r = pdirect_nvn2_texture_register(n, 1, &tex_chk, NULL)) ||
        (r = pdirect_nvn2_texture_register(n, 2, &tex_wht, NULL))) {
        snprintf(out->error, sizeof out->error, "texture setup: %s", pdirect_result_name(r));
        goto done;
    }
    PdirectNvn2SampPar sp = {.minf = 0, .magf = 0, .ws = 7, .wt = 7, .wr = 7, .lod_max = 0.0f}; // NEAREST, CLAMP_TO_EDGE
    if ((r = pdirect_nvn2_sampler_register(n, 1, &sp))) {
        snprintf(out->error, sizeof out->error, "sampler setup: %s", pdirect_result_name(r));
        goto done;
    }

    // Build the op log
    OpLog log = {0};
    PdirectNvn2Prog prog = {.nstage = 2, .serial = 1};
    const uint64_t h_chk = 1ull | (1ull << 20);
    const uint64_t h_wht = 2ull | (1ull << 20);

    emit(&log, PDIRECT_NVN2_OP_BEGIN, NULL, 0);

    // Set colour + depth targets, viewport, scissor, and clear both
    PdirectNvn2OpSetRt rt = {.n = 1, .color[0] = &rt_col, .depth = &rt_dep};
    emit(&log, PDIRECT_NVN2_OP_SET_RT, &rt, sizeof rt);

    PdirectNvn2OpViewports vp = {.first = 0, .n = 1, .v[0] = {0.0f, 0.0f, (float)width, (float)height, 0.0f, 1.0f}};
    emit(&log, PDIRECT_NVN2_OP_VIEWPORTS, &vp, sizeof vp);
    PdirectNvn2OpDepthRange dr = {0.0f, 1.0f};
    emit(&log, PDIRECT_NVN2_OP_DEPTH_RANGE, &dr, sizeof dr);
    PdirectNvn2OpScissor sc_full = {0, 0, (int32_t)width, (int32_t)height};
    emit(&log, PDIRECT_NVN2_OP_SCISSOR, &sc_full, sizeof sc_full);

    PdirectNvn2OpClearColor cc = {.index = 0, .mask = 0xf, .rgba = {0.1f, 0.2f, 0.5f, 1.0f}};
    emit(&log, PDIRECT_NVN2_OP_CLEAR_COLOR, &cc, sizeof cc);
    PdirectNvn2OpClearDs cds = {.depth = 1.0f, .depth_mask = 1};
    emit(&log, PDIRECT_NVN2_OP_CLEAR_DS, &cds, sizeof cds);
    if (watch & 8) {
        const PdirectNvn2OpCopyStride st = {64};
        const PdirectNvn2OpCopyB2t up = {.src = GUEST_BASE + OFF_ASTC, .tex = &tex_chk, .r = {0, 0, 0, 16, 16, 1}};
        emit(&log, PDIRECT_NVN2_OP_COPY_STRIDE, &st, sizeof st);
        emit(&log, PDIRECT_NVN2_OP_COPY_B2T, &up, sizeof up);
    }

    // Bind shaders, vertex format (loc 0 = RGB32F @ 0, loc 1 = RGB32F @ 12, stride 24), and depth test LESS
    PdirectNvn2OpBindProgram bp = {.prog = &prog, .stages = (1 << PDIRECT_NVN2_STAGE_VS) | (1 << PDIRECT_NVN2_STAGE_FS)};
    emit(&log, PDIRECT_NVN2_OP_BIND_PROGRAM, &bp, sizeof bp);

    PdirectNvn2VaSt va0 = {.fmt = 0x22, .offset = 0,  .stream = 0}; // RGB32F pos
    PdirectNvn2VaSt va1 = {.fmt = 0x22, .offset = 12, .stream = 0}; // RGB32F uv
    PdirectNvn2OpBindVattr bva = {.first = 0, .n = 2};
    memcpy(&bva.st[0], &va0, 4);
    memcpy(&bva.st[1], &va1, 4);
    emit(&log, PDIRECT_NVN2_OP_BIND_VATTR, &bva, sizeof bva);

    PdirectNvn2OpBindVstream bvs = {.first = 0, .n = 1, .st[0] = {.stride = sizeof(SceneVert), .divisor = 0}};
    emit(&log, PDIRECT_NVN2_OP_BIND_VSTREAM, &bvs, sizeof bvs);
    PdirectNvn2OpBindVbuf bvb = {.first = 0, .n = 1, .r[0] = {GUEST_BASE + OFF_VB, sizeof VERTS}};
    emit(&log, PDIRECT_NVN2_OP_BIND_VBUF, &bvb, sizeof bvb);

    PdirectNvn2DsSt ds = {.dt = 1, .dw = 1, .df = 2}; // LESS
    PdirectNvn2OpBindState bs_ds = {.kind = 5};
    memcpy(bs_ds.bytes, &ds, sizeof ds);
    emit(&log, PDIRECT_NVN2_OP_BIND_STATE, &bs_ds, sizeof bs_ds);

    // Draw 1: Indexed checkerboard quad at z=0.5
    PdirectNvn2OpBindBuf ubo = {.stage = PDIRECT_NVN2_STAGE_VS, .index = 0, .addr = GUEST_BASE + OFF_UBO0, .size = sizeof ubo0};
    emit(&log, PDIRECT_NVN2_OP_BIND_UBO, &ubo, sizeof ubo);
    PdirectNvn2OpBindHandles btex = {.stage = PDIRECT_NVN2_STAGE_FS, .first = 0, .n = 1, .h[0] = h_chk};
    emit(&log, PDIRECT_NVN2_OP_BIND_TEX, &btex, sizeof btex);
    PdirectNvn2OpDrawIdx d1 = {.prim = 4, .itype = 1, .count = 6, .base_vertex = 0, .base_instance = 0, .instances = 1, .ibuf = GUEST_BASE + OFF_IB};
    emit(&log, PDIRECT_NVN2_OP_DRAW_IDX, &d1, sizeof d1);

    // Draw 2: Occluded red quad at z=0.8 (must be fully rejected by depth buffer!)
    ubo.addr = GUEST_BASE + OFF_UBO1;
    emit(&log, PDIRECT_NVN2_OP_BIND_UBO, &ubo, sizeof ubo);
    btex.h[0] = h_wht;
    emit(&log, PDIRECT_NVN2_OP_BIND_TEX, &btex, sizeof btex);
    PdirectNvn2OpDrawIdx d2 = {.prim = 4, .itype = 1, .count = 6, .base_vertex = 4, .base_instance = 0, .instances = 1, .ibuf = GUEST_BASE + OFF_IB};
    emit(&log, PDIRECT_NVN2_OP_DRAW_IDX, &d2, sizeof d2);

    // Draw 3: Front 50% alpha-blended orange quad at z=0.2 via QUADS emulation, scissored to right half of screen!
    PdirectNvn2ColorSt col_st = {.blend_en = 1, .logic_op = 3, .alpha_func = 8};
    PdirectNvn2OpBindState bs_col = {.kind = 1};
    memcpy(bs_col.bytes, &col_st, sizeof col_st);
    emit(&log, PDIRECT_NVN2_OP_BIND_STATE, &bs_col, sizeof bs_col);

    PdirectNvn2BlendSt bl = {.target = 0, .src_rgb = 5, .dst_rgb = 6, .src_a = 2, .dst_a = 1, .eq_rgb = 1, .eq_a = 1}; // SRC_ALPHA / 1-SRC_ALPHA
    PdirectNvn2OpBindState bs_bl = {.kind = 0};
    memcpy(bs_bl.bytes, &bl, sizeof bl);
    emit(&log, PDIRECT_NVN2_OP_BIND_STATE, &bs_bl, sizeof bs_bl);

    PdirectNvn2OpScissor sc_right = {(int32_t)(width / 2), 0, (int32_t)(width - width / 2), (int32_t)height};
    emit(&log, PDIRECT_NVN2_OP_SCISSOR, &sc_right, sizeof sc_right);

    ubo.addr = GUEST_BASE + OFF_UBO2;
    emit(&log, PDIRECT_NVN2_OP_BIND_UBO, &ubo, sizeof ubo);
    PdirectNvn2OpDraw d3 = {.prim = 7, .first = 8, .count = 4, .base_instance = 0, .instances = 1}; // QUADS!
    emit(&log, PDIRECT_NVN2_OP_DRAW, &d3, sizeof d3);

    emit(&log, PDIRECT_NVN2_OP_END, NULL, 0);

    // Submit and wait
    const void *logs[1] = {log.buf};
    PdirectFence fence = {0};
    r = pdirect_nvn2_submit(n, logs, 1, &fence);
    free(log.buf);
    if (r) { snprintf(out->error, sizeof out->error, "pdirect_nvn2_submit: %s: %.100s", pdirect_result_name(r), d->error); goto done; }
    if (cfg.copy_uniforms) {                                             // some games use them again at once
        static const uint32_t UBO[] = {OFF_UBO0, OFF_UBO1, OFF_UBO2};
        for (int i = 0; i < 3; i++) memset(pool.cpu + UBO[i], 0x7f, sizeof ubo0);
        pdirect_mem_flush(&pool);
        PdirectNvn2Stats st;
        pdirect_nvn2_stats(n, &st);
        if (st.uniform_copies < 3) { snprintf(out->error, sizeof out->error, "%llu uniform buffers copied", (unsigned long long)st.uniform_copies); goto done; }
    }
    if (present) {
        r = pdirect_nvn2_present(n, &rt_col);
        if (r) { snprintf(out->error, sizeof out->error, "pdirect_nvn2_present: %s", pdirect_result_name(r)); goto done; }
    }
    r = pdirect_nvn2_finish(n);
    if (r) { snprintf(out->error, sizeof out->error, "pdirect_nvn2_finish: %s", pdirect_result_name(r)); goto done; }

    pdirect_nvn2_stats(n, &out->stats);

    // Read back colour target and verify 5 regions
    uint32_t fmt = 0, rw = 0, rh = 0;
    uint8_t *rgba = save_rgba ? save_rgba : malloc((size_t)width * height * 4);
    if (!rgba) { snprintf(out->error, sizeof out->error, "oom for readback"); goto done; }
    uint64_t got = pdirect_nvn2_read_image(n, &rt_col, 0, 0, rgba, (uint64_t)width * height * 4, &fmt, &rw, &rh);
    if (!got || rw != width || rh != height) {
        snprintf(out->error, sizeof out->error, "read_image failed (got %llu, %ux%u)", (unsigned long long)got, rw, rh);
        if (!save_rgba) free(rgba);
        goto done;
    }

    // Probe points (remember NVN2 viewport flips Y: ndc y=-1 is bottom of image, y=+1 is top).
    // 1) Corner (4, 4): clear colour ~(26, 51, 128)
    // 2) Inside Quad 0, upper-left quadrant (30% x, 30% y): checkerboard dark (20, 40, 60) or bright (40, 220, 80), NOT red!
    // 3) Inside Quad 0, left of center (45% x, 55% y): scissored out of Quad 2 -> bright green (40, 220, 80) (proves scissor + depth rejection of red Quad 1!)
    // 4) Inside Quad 2, right of center (55% x, 55% y): 50% orange (255,128,0) over dark (20,40,60) -> ~(138, 84, 30)
    // 5) Inside Quad 2, upper-right (55% x, 45% y): 50% orange over bright green (40,220,80) -> ~(148, 174, 40)
    const struct { uint32_t x, y; int r, g, b; const char *name; } probes[5] = {
        {4,                 4,                  26,  51, 128, "clear corner"},
        {width * 30 / 100,  height * 70 / 100,  40, 220,  80, "checker bright"},
        {width * 45 / 100,  height * 55 / 100,  40, 220,  80, "depth+scissor left"},
        {width * 55 / 100,  height * 55 / 100, 138,  84,  30, "blend over dark"},
        {width * 55 / 100,  height * 45 / 100, 148, 174,  40, "blend over bright"},
    };
    for (int i = 0; i < 5; i++) {
        const uint8_t *px = rgba + ((size_t)probes[i].y * width + probes[i].x) * 4;
        out->pixels_checked++;
        if (!near_rgb(px, probes[i].r, probes[i].g, probes[i].b, 8)) {
            out->pixels_wrong++;
            if (!out->error[0])
                snprintf(out->error, sizeof out->error, "probe '%s' at (%u,%u): got (%u,%u,%u) expected (%d,%d,%d)",
                         probes[i].name, probes[i].x, probes[i].y, px[0], px[1], px[2], probes[i].r, probes[i].g, probes[i].b);
        }
    }
    if (!save_rgba) free(rgba);

done:
    pdirect_nvn2_close(n), nvn2_scene_adapter = NULL;
    if (pool.size) pdirect_mem_retire(d, &pool, (PdirectFence){d->submitted});
    pdirect_mem_poll(d);
    return !out->error[0] && out->pixels_wrong == 0 && out->stats.draws == 3 &&
           out->stats.skipped_draws == 0 && out->stats.skipped_ops == 0;
}

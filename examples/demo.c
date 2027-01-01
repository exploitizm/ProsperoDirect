#include "demo.h"

#include <math.h>
#include <string.h>

#include "../src/platform/platform.h"
#include "color.ps.h"
#include "gear.vs.h"
#include "tri.vs.h"

enum { TEETH_MAX = 20, VERTEX_BYTES = 24 };
typedef struct { float pos[3], normal[3]; } Vertex;
typedef struct { Vertex *v; uint16_t *i; uint32_t nv, ni, base, cap_v, cap_i; } Mesh;

static void quad(Mesh *m, const float p[4][3], const float n[4][3]) {   // corners counter-clockwise seen from outside
    if (m->nv + 4 > m->cap_v || m->ni + 6 > m->cap_i) return;
    uint32_t b = m->nv - m->base;
    static const uint8_t I[6] = {0, 1, 2, 0, 2, 3};
    for (int k = 0; k < 4; k++) memcpy(m->v[m->nv].pos, p[k], 12), memcpy(m->v[m->nv++].normal, n[k], 12);
    for (int k = 0; k < 6; k++) m->i[m->ni++] = (uint16_t)(b + I[k]);
}

// A gear around the z axis: hole radius r0, root r1, tip r2. Each tooth is four steps: root, rise, tip, fall.
static DemoMesh gear(Mesh *m, float r0, float r1, float r2, float width, int teeth) {
    DemoMesh out = {m->ni, 0, (int32_t)m->nv};
    m->base = m->nv;
    float z = width / 2, step = 6.28318531f / (float)(teeth * 4);
    for (int s = 0; s < teeth * 4; s++) {
        float a = step * (float)s, b = a + step;
        float ra = (s & 3) == 2 || (s & 3) == 3 ? r2 : r1, rb = (s & 3) == 1 || (s & 3) == 2 ? r2 : r1;
        if ((s & 3) == 3) ra = r2, rb = r1;
        float ca = cosf(a), sa = sinf(a), cb = cosf(b), sb = sinf(b);
        float ia[2] = {r0 * ca, r0 * sa}, ib[2] = {r0 * cb, r0 * sb}, oa[2] = {ra * ca, ra * sa}, ob[2] = {rb * cb, rb * sb};
        static const float F[4][3] = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}}, B[4][3] = {{0, 0, -1}, {0, 0, -1}, {0, 0, -1}, {0, 0, -1}};
        quad(m, (const float[4][3]){{ia[0], ia[1], z}, {oa[0], oa[1], z}, {ob[0], ob[1], z}, {ib[0], ib[1], z}}, F);
        quad(m, (const float[4][3]){{ib[0], ib[1], -z}, {ob[0], ob[1], -z}, {oa[0], oa[1], -z}, {ia[0], ia[1], -z}}, B);
        float ex = ob[0] - oa[0], ey = ob[1] - oa[1], l = 1 / sqrtf(ex * ex + ey * ey), n[3] = {ey * l, -ex * l, 0};
        quad(m, (const float[4][3]){{oa[0], oa[1], -z}, {ob[0], ob[1], -z}, {ob[0], ob[1], z}, {oa[0], oa[1], z}},
             (const float[4][3]){{n[0], n[1], 0}, {n[0], n[1], 0}, {n[0], n[1], 0}, {n[0], n[1], 0}});
        quad(m, (const float[4][3]){{ib[0], ib[1], -z}, {ia[0], ia[1], -z}, {ia[0], ia[1], z}, {ib[0], ib[1], z}},
             (const float[4][3]){{-cb, -sb, 0}, {-ca, -sa, 0}, {-ca, -sa, 0}, {-cb, -sb, 0}});
    }
    out.index_count = m->ni - out.first_index;
    return out;
}

PdirectResult demo_init(Demo *m, PdirectDevice *d, uint32_t width, uint32_t height) {
    memset(m, 0, sizeof *m);
    m->width = width, m->height = height;
    PdirectResult r = pdirect_shader_load(d, SH_TRI_VS, sizeof SH_TRI_VS, &m->tri_vs);
    if (!r) r = pdirect_shader_load(d, SH_GEAR_VS, sizeof SH_GEAR_VS, &m->gear_vs);
    if (!r) r = pdirect_shader_load(d, SH_COLOR_PS, sizeof SH_COLOR_PS, &m->color_ps);
    if (!r) r = pdirect_pipeline_pack(d, &(PdirectPipelineDesc){.vs = &m->tri_vs, .ps = &m->color_ps}, &m->tri);
    // The projection flips y for a screen that counts down, so a face that was counter-clockwise is clockwise there.
    if (!r) r = pdirect_pipeline_pack(d, &(PdirectPipelineDesc){.vs = &m->gear_vs, .ps = &m->color_ps, .depth_test = 1, .depth_write = 1,
                                                         .depth_compare = PDIRECT_CMP_LESS, .cull_back = 1}, &m->gear);
    Mesh g = {.cap_v = 3 * TEETH_MAX * 4 * 16, .cap_i = 3 * TEETH_MAX * 4 * 24};
    if (!r) r = pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, g.cap_v * VERTEX_BYTES, 256, &m->vertices);
    if (!r) r = pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, g.cap_i * 2, 256, &m->indices);
    PdirectSurfaceDesc image = {.format = PDIRECT_FORMAT_BGRA8_UNORM, .mips = 1, .samples = 1, .width = width, .height = height, .depth = 1};
    if (!r && !pdirect_surface_layout(&image, &m->color_surface)) r = PDIRECT_ERR_ARGUMENT;
    image.format = PDIRECT_FORMAT_D32_FLOAT;
    if (!r && !pdirect_surface_layout(&image, &m->depth_surface)) r = PDIRECT_ERR_ARGUMENT;
    if (!r) r = pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, m->depth_surface.bytes, m->depth_surface.align, &m->depth);
    if (!r) r = pdirect_mem_alloc(d, PDIRECT_HEAP_MAIN, PDIRECT_MAX_FRAMES * 16, 256, &m->stamps);
    if (r) return r;
    g.v = (void *)m->vertices.cpu, g.i = (void *)m->indices.cpu;
    m->gear_mesh[0] = gear(&g, 1.0f, 3.65f, 4.35f, 1.0f, 20);
    m->gear_mesh[1] = gear(&g, 0.5f, 1.65f, 2.35f, 2.0f, 10);
    m->gear_mesh[2] = gear(&g, 1.3f, 1.65f, 2.35f, 0.5f, 10);
    m->vertex_count = g.nv, m->index_count = g.ni;
    pdirect_mem_flush(&m->vertices), pdirect_mem_flush(&m->indices);
    return PDIRECT_OK;
}

typedef struct { float m[16]; } Mat;                  // columns, as the shader takes them
static Mat mul(Mat a, Mat b) {
    Mat r;
    for (int c = 0; c < 4; c++)
        for (int k = 0; k < 4; k++) {
            float s = 0;
            for (int j = 0; j < 4; j++) s += a.m[j * 4 + k] * b.m[c * 4 + j];
            r.m[c * 4 + k] = s;
        }
    return r;
}
static Mat move(float x, float y, float z) { return (Mat){{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1}}; }
static Mat turn(float angle, int axis) {              // axis: 0 x, 1 y, 2 z
    float c = cosf(angle), s = sinf(angle);
    int i = (axis + 1) % 3, j = (axis + 2) % 3;
    Mat r = {{0}};
    r.m[15] = r.m[axis * 5] = 1, r.m[i * 5] = r.m[j * 5] = c, r.m[i * 4 + j] = s, r.m[j * 4 + i] = -s;
    return r;
}

uint32_t demo_frame_dwords(uint32_t copies) { return 2048 + copies * 40; }   // 3 + 26 + 11 a draw

PdirectResult demo_frame(Demo *m, PdirectDevice *d, DemoScene scene, uint64_t color, float seconds, uint32_t copies, int flip,
                         PdirectFence *fence, uint64_t *record_ns) {
    PdirectFrame f;
    PdirectChunkPlan plan = {.dwords = demo_frame_dwords(copies), .table_bytes = 256, .labels = 1};
    PdirectResult r = pdirect_frame_begin(d, &plan, 1, &f);
    if (r) return r;
    PdirectCmd *c = &f.chunk[0];
    uint64_t stamp = m->stamps.gpu + f.slot * 16;
    pdirect_timestamp(c, stamp);
    pdirect_crumb_begin(c, 1);
    pdirect_fill(c, color, m->color_surface.bytes, 0xff203040);
    if (scene == DEMO_GEARS) pdirect_fill(c, m->depth.gpu, m->depth_surface.bytes, 0x3f800000); // 1.0
    pdirect_crumb_end(c, 1);
    if (scene != DEMO_CLEAR) {
        pdirect_crumb_begin(c, 2);
        PdirectTargets to = {.color[0] = {.surface = &m->color_surface, .gpu = color}};
        if (scene == DEMO_GEARS) to.depth = (PdirectTarget){.surface = &m->depth_surface, .gpu = m->depth.gpu};
        pdirect_set_targets(c, &to);
    }
    if (scene == DEMO_TRIANGLE) {
        const float rgba[4] = {1, 0.5f, 0.1f, 1};
        pdirect_bind_pipeline(c, &m->tri);
        pdirect_set_user(c, 0, PDIRECT_US_PUSH_INLINE, (const uint32_t *)(const void *)rgba, 4);
        pdirect_draw(c, 3);
    } else if (scene == DEMO_GEARS) {
        uint32_t table = 0, *v = pdirect_table(c, 16, 16, &table);
        if (v) pdirect_buffer_desc(v, m->vertices.gpu, VERTEX_BYTES, m->vertex_count);
        pdirect_bind_pipeline(c, &m->gear);
        pdirect_set_user(c, 0, PDIRECT_US_TABLE_VERTEX, &table, 1);
        float n = 5, far = 60, w = (float)m->width / (float)m->height;
        Mat proj = {{n / w, 0, 0, 0, 0, -n, 0, 0, 0, 0, far / (n - far), -1, 0, 0, n * far / (n - far), 0}};
        Mat view = mul(mul(proj, move(0, 0, -40)), mul(turn(0.35f, 0), turn(0.5f, 1)));
        float a = seconds * 1.2f, tooth = 6.28318531f / 20;
        static const float AT[3][2] = {{-3, -2}, {3.1f, -2}, {-3.1f, 4.2f}}, RGB[3][3] = {{0.9f, 0.15f, 0.1f}, {0.1f, 0.8f, 0.25f}, {0.2f, 0.35f, 1}};
        const float spin[3] = {a, -2 * a - tooth, -2 * a - tooth * 1.4f};
        uint64_t t0 = plat_now_ns();
        for (uint32_t k = 0; k < copies; k++) {
            const int g = (int)(k % 3);
            struct { Mat mvp; float light[4], rgba[4]; } push;
            if (k < 3 || copies <= 3) {
                push.mvp = mul(mul(view, move(AT[g][0], AT[g][1], 0)), turn(spin[g], 2));
                // The light is fixed in the scene; turn it back into the gear's own space.
                float cs = cosf(spin[g]), sn = sinf(spin[g]), lx = 0.45f, ly = 0.45f, lz = 0.77f;
                push.light[0] = cs * lx + sn * ly, push.light[1] = cs * ly - sn * lx, push.light[2] = lz, push.light[3] = 0.2f;
                memcpy(push.rgba, RGB[g], 12), push.rgba[3] = 1;
            }
            uint32_t base = (uint32_t)m->gear_mesh[g].base_vertex;
            pdirect_set_user(c, 0, PDIRECT_US_BASE_VERTEX, &base, 1);
            pdirect_set_user(c, 0, PDIRECT_US_PUSH_INLINE, (const uint32_t *)(const void *)&push, 24);
            pdirect_draw_indexed16(c, m->indices.gpu + m->gear_mesh[g].first_index * 2ull,
                                   m->index_count - m->gear_mesh[g].first_index, m->gear_mesh[g].index_count);
        }
        if (record_ns) *record_ns = plat_now_ns() - t0;
    }
    if (scene != DEMO_CLEAR) pdirect_crumb_end(c, 2);
    pdirect_timestamp(c, stamp + 8);
    return pdirect_submit(&f, 0, flip, fence);
}

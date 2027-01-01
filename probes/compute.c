// M3: compiled compute shaders against a reference. /data/pagc/compute.bin comes from tests/compute/gen.py.
#include "rig.h"

#include "../tests/compute/content.h"

static int descriptor(uint32_t *v, const PdirectShResource *r, uint32_t kind_words, const PdirectMem *constants, const PdirectMem *in, const PdirectMem *out,
                      const PdirectSurface *surface, const PdirectMem *image) {
    if (r->kind == PDIRECT_RES_UBO || r->kind == PDIRECT_RES_SSBO) {
        const PdirectMem *m = r->binding == 0 ? constants : r->binding == 1 ? in : r->binding == 2 ? out : NULL;
        if (!m) return 0;
        pdirect_buffer_desc(v, m->gpu, 0, (uint32_t)m->size);
        return 1;
    }
    for (int i = 0; i < IMAGE_COUNT; i++) {
        const TestImage *t = &IMAGES[i];
        if (t->binding != r->binding) continue;
        static const uint8_t VIEW[] = {PDIRECT_VIEW_2D, PDIRECT_VIEW_2D_ARRAY, PDIRECT_VIEW_3D, PDIRECT_VIEW_CUBE, PDIRECT_VIEW_CUBE};
        if (!pdirect_texture_desc(v, &surface[i], image[i].gpu, &(PdirectTextureView){.type = VIEW[t->shape]})) return 0;
        const uint8_t wrap = t->clamp ? PDIRECT_CLAMP : PDIRECT_WRAP;
        if (kind_words == 12)
            pdirect_sampler_desc(v + 8, &(PdirectSamplerDesc){.wrap = {wrap, wrap, wrap}, .mag_linear = t->linear, .min_linear = t->linear,
                                                              .mip_filter = t->mips == 1 ? PDIRECT_MIP_NONE : t->linear ? PDIRECT_MIP_LINEAR : PDIRECT_MIP_POINT,
                                                              .compare = t->kind == TEX_DEPTH ? PDIRECT_CMP_LEQUAL : 0, .max_lod = 15});
        return 1;
    }
    return 0;
}

static void fill_image(const TestImage *t, const PdirectSurface *s, const PdirectMem *m) {
    for (uint32_t mip = 0; mip < t->mips; mip++) {
        const uint32_t n = mip_size(t, mip);
        for (uint32_t z = 0; z < t->layers; z++)
            for (uint32_t y = 0; y < n; y++)
                for (uint32_t x = 0; x < n; x++) {
                    const uint32_t v = texel(t, mip, x, y, z);
                    memcpy(m->cpu + pdirect_surface_offset(s, 0, mip, x, y, z, 0), &v, 4);
                }
    }
    plat_flush_cpu(m->cpu, m->size);
}

static uint32_t compare(const ComputeTest *t, const uint32_t *got, const uint32_t *want, uint32_t *first) {
    uint32_t bad = 0;
    for (uint32_t i = 0; i < t->out_words; i++) {
        int same = got[i] == want[i];
        if (!same && t->compare == CMP_FLOAT) {
            float a, b;
            memcpy(&a, &got[i], 4), memcpy(&b, &want[i], 4);
            const float size = b < 0 ? -b : b, diff = a < b ? b - a : a - b;
            same = (a != a && b != b) || a == b || diff <= t->tolerance * (size > 1 ? size : 1);   // false for one NaN
        }
        if (!same && t->compare == CMP_HALVES) {
            const uint32_t lo = (got[i] - want[i] + 1) & 0xffff, hi = ((got[i] >> 16) - (want[i] >> 16) + 1) & 0xffff;
            same = lo <= 2 && hi <= 2;
        }
        if (!same && !bad++) *first = i;
    }
    return bad;
}

int step_compute(uint32_t only) {                    // 0: all; n: test n - 1 alone
    if (!start(0)) return 0;
    enum { FILE_MAX = 24 << 20, KEEP = 4096 };
    PdirectMem file_mem, all;                        // all: what came out, the first words of each test, for the PC
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, FILE_MAX, 4096, &file_mem));
    uint8_t *file = file_mem.cpu;
    const int size = setup.load ? setup.load("compute.bin", file, FILE_MAX) : -1;
    const ComputeFile *h = (const void *)file;
    if (size < (int)sizeof *h || h->magic != COMPUTE_MAGIC || h->bytes != (uint32_t)size) return say("  compute.bin is missing or damaged (%d bytes)", size), 0;
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, (uint64_t)h->count * KEEP, 4096, &all));
    const ComputeTest *tests = (const void *)(file + h->tests);

    PdirectSurface surface[IMAGE_COUNT];
    PdirectMem image[IMAGE_COUNT], in, out, constants;
    for (int i = 0; i < IMAGE_COUNT; i++) {
        const TestImage *t = &IMAGES[i];
        const PdirectSurfaceDesc sd = {.format = t->kind == TEX_RGBA8 ? PDIRECT_FORMAT_RGBA8_UNORM : t->kind == TEX_DEPTH ? PDIRECT_FORMAT_R32_FLOAT : PDIRECT_FORMAT_R32_UINT,
                                       .type = t->shape == IMG_3D ? PDIRECT_3D : t->shape >= IMG_CUBE ? PDIRECT_CUBE : PDIRECT_2D,
                                       .mips = t->mips, .samples = 1, .width = t->size, .height = t->size, .depth = t->layers};
        if (!pdirect_surface_layout(&sd, &surface[i])) return say("  no layout for image %d", i), 0;
        TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, surface[i].bytes, surface[i].align, &image[i]));
        fill_image(t, &surface[i], &image[i]);
    }
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, IN_WORDS * 4, 4096, &in));
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, CONST_WORDS * 4, 4096, &constants));
    TRY(pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, OUT_WORDS_MAX * 4, 4096, &out));
    for (uint32_t i = 0; i < IN_WORDS; i++) { const uint32_t v = input_word(i); memcpy(in.cpu + i * 4, &v, 4); }
    memcpy(constants.cpu, in.cpu, CONST_WORDS * 4);  // the constants are the first input words
    pdirect_mem_flush(&in), pdirect_mem_flush(&constants);

    uint32_t failed = 0, ran = 0;
    memset(all.cpu, 0, all.size);
    const uint64_t begun = plat_now_ns();
    for (uint32_t k = only ? only - 1 : 0; k < (only ? only : h->count) && k < h->count; k++) {
        const ComputeTest *t = &tests[k];
        static PdirectPipeline p;
        PdirectShaderCode code;
        TRY(pdirect_shader_load(&d, file + t->agcsh, t->agcsh_bytes, &code));
        TRY(pdirect_compute_pack(&d, &code, &p));
        for (int i = 0; i < IMAGE_COUNT; i++) if (IMAGES[i].storage) fill_image(&IMAGES[i], &surface[i], &image[i]);
        memset(out.cpu, 0xcd, t->out_words * 4ull);
        plat_flush_cpu(out.cpu, t->out_words * 4ull);
        PdirectFrame f;
        PdirectFence fence;
        TRY(pdirect_frame_begin(&d, &(PdirectChunkPlan){.dwords = 512, .table_bytes = 8192, .labels = 1}, 1, &f));
        PdirectCmd *c = &f.chunk[0];
        uint32_t const_low, res_low;
        uint8_t *const_table = pdirect_table(c, 512, 32, &const_low), *res_table = pdirect_table(c, 4096, 32, &res_low);
        for (uint32_t i = 0; i < code.info.resource_count; i++) {
            const PdirectShResource *r = &code.info.resources[i];
            uint32_t v[12];
            const uint32_t words = r->kind == PDIRECT_RES_UBO || r->kind == PDIRECT_RES_SSBO ? 4 : r->kind == PDIRECT_RES_TEXTURE_SAMPLER ? 12 : 8;
            if (!descriptor(v, r, words, &constants, &in, &out, surface, image) || r->offset + words * 4u > (r->mode == PDIRECT_BIND_CONST_TABLE ? 512u : 4096u))
                return say("  %s: resource %u.%u", t->name, r->set, r->binding), 0;
            memcpy((r->mode == PDIRECT_BIND_CONST_TABLE ? const_table : res_table) + r->offset, v, words * 4ull);
        }
        pdirect_bind_pipeline(c, &p);
        if (p.dwords[PDIRECT_STAGE_CS][PDIRECT_US_TABLE_CONST]) pdirect_set_user(c, PDIRECT_STAGE_CS, PDIRECT_US_TABLE_CONST, &const_low, 1);
        if (p.dwords[PDIRECT_STAGE_CS][PDIRECT_US_TABLE_RES]) pdirect_set_user(c, PDIRECT_STAGE_CS, PDIRECT_US_TABLE_RES, &res_low, 1);
        if (p.dwords[PDIRECT_STAGE_CS][PDIRECT_US_GROUP_COUNT]) pdirect_set_user(c, PDIRECT_STAGE_CS, PDIRECT_US_GROUP_COUNT, t->groups, 3);
        pdirect_dispatch(c, t->groups[0], t->groups[1], t->groups[2]);
        pdirect_full_barrier(c);
        TRY(pdirect_submit(&f, 0, 0, &fence));
        const PdirectResult r = pdirect_fence_wait(&d, fence, 3000);
        if (r) return say("  %3u %s: %s: %s", k + 1, t->name, pdirect_result_name(r), d.error), 0;
        uint32_t first = 0;
        const uint32_t *got = (const void *)out.cpu, *want = (const void *)(file + t->expect);
        if (setup.no_gpu) got = want;                // the PC's software GPU does not run compute code
        const uint32_t bad = compare(t, got, want, &first);
        memcpy(all.cpu + (size_t)k * KEEP, out.cpu, t->out_words * 4ull < KEEP ? t->out_words * 4ull : KEEP);
        ran++;
        if (bad) failed++, say("  %3u %s: %u of %u words differ, word %u is %08x, not %08x", k + 1, t->name, bad, t->out_words, first, got[first], want[first]);
        TRY(pdirect_mem_retire(&d, &code.mem, fence));
        pdirect_mem_poll(&d);
    }
    if (setup.save) setup.save("compute.out", all.cpu, (size_t)all.size);
    if (setup.no_gpu) return say("  %u compute tests recorded and submitted, not executed: no GPU here", ran), ran != 0;
    say("  %u of %u compute tests agree with the reference (%u ms)", ran - failed, ran, (unsigned)((plat_now_ns() - begun) / 1000000));
    return ran && !failed;
}

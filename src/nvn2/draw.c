// Draws, dispatches and clears: from a queue's state to packets.
#include "internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "color32.ps.h"
#include "full.vs.h"
#include "none.ps.h"

enum { VS = PDIRECT_NVN2_STAGE_VS, FS = PDIRECT_NVN2_STAGE_FS, CS = PDIRECT_NVN2_STAGE_CS, TASK = PDIRECT_NVN2_STAGE_TASK, MESH = PDIRECT_NVN2_STAGE_MESH,
       DRAW_DWORDS = 2048, DRAW_TABLES = 16384, QUADS = 65536, MESH_PRIM = 255,
       TEX_COMBINED = 0x20, TEX_IMAGE = 0x120, TEX_SEPARATE = 0x168 };
static const uint16_t C0_STORAGE[STAGES] = {[VS] = 0x110, [FS] = 0x510, [TASK] = 0x670, [MESH] = 0x770};

static uint32_t f32(float f) { uint32_t v; memcpy(&v, &f, 4); return v; }
static uint64_t hash_of(const void *p, size_t bytes) {
    const uint8_t *b = p;
    uint64_t h = bytes, w;
    for (; bytes >= 8; bytes -= 8, b += 8) memcpy(&w, b, 8), h = (h ^ w) * 0x9E3779B97F4A7C15ull, h ^= h >> 32;
    for (w = 0; bytes; bytes--) w = w << 8 | *b++;
    h = (h ^ w) * 0xBF58476D1CE4E5B9ull;
    return h ^ h >> 29;
}

// ---- shaders ----

static uint32_t shader_bucket(const PdirectNvn2 *n, uint64_t serial, int stage, const PdirectNvn2Variant *v) {
    const uint64_t k[3] = {serial, (uint64_t)stage << 32 | v->color_format, (uint64_t)v->instance_rate << 32 | v->alpha_func};
    return (uint32_t)hash_of(k, sizeof k) & (n->shader_cap - 1);
}
static int load(PdirectNvn2 *n, Shader *sh, const PdirectNvn2Prog *prog) {
    PdirectNvn2Shader in = {0};
    const int sr = n->host.shader(n->host.ctx, prog, sh->stage, &sh->v, &in);
    if (sr < 0) return sh->absent = 1, 1;
    if (!sr) return nvn2_log_once(n, 0x8000 + sh->serial * 8 + (uint64_t)sh->stage, "program %llu has no compiled shader for stage %d, colour format %x, rate %x", (unsigned long long)sh->serial, sh->stage, sh->v.color_format, sh->v.instance_rate), 0;
    const PdirectResult r = pdirect_shader_load(n->d, in.agcsh, in.size, &sh->code);
    if (r) return nvn2_log(n, "program %llu stage %d: %s", (unsigned long long)sh->serial, sh->stage, n->d->error), 0;
    const PdirectShader *s = &sh->code.info;
    sh->handle = calloc(s->resource_count + 1, sizeof *sh->handle), sh->storage = calloc(s->resource_count + 1, sizeof *sh->storage);
    if (!sh->handle || !sh->storage) return 0;
    for (uint32_t i = 0; i < s->resource_count; i++) {
        const PdirectShResource *q = &s->resources[i];
        if (q->mode == PDIRECT_BIND_CONST_TABLE) sh->slots |= 1u << (q->offset / 16 & 31);
        else if (q->mode == PDIRECT_BIND_HEAP) {
            sh->slots |= 1u << (q->handle_slot & 31);
            sh->handle[sh->handles++] = (struct NvnHandle){q->offset, (uint8_t)q->handle_slot, q->kind == PDIRECT_RES_IMAGE || q->kind == PDIRECT_RES_IMAGE_BUFFER};
            if (q->handle_slot >= SLOT_UNIFORMS && q->handle_slot < SLOT_UNIFORMS + UNIFORMS) sh->pointed |= 1u << (q->handle_slot - SLOT_UNIFORMS);
            if (q->handle_slot == SLOT_HANDLES && q->offset + 8 > sh->handle_bytes) sh->handle_bytes = q->offset + 8;
            if (q->handle_slot == SLOT_HANDLES && q->offset / 8 < 128) sh->handle_mask[q->offset / 512] |= 1ull << (q->offset / 8 % 64);
        } else {
            const PdirectNvn2Storage *from = NULL;
            for (uint32_t k = 0; k < in.storage_count; k++)
                if (in.storage[k].binding == q->binding) from = &in.storage[k];
            if (!from) return nvn2_log(n, "program %llu stage %d: nothing says where buffer %u is", (unsigned long long)sh->serial, sh->stage, q->binding), 0;
            sh->storage[sh->storages++] = (struct NvnStorage){q->offset, from->offset, from->slot, from->written || q->flags & PDIRECT_RESF_WRITTEN};
            if (from->slot >= SLOT_UNIFORMS && from->slot < SLOT_UNIFORMS + UNIFORMS) sh->pointed |= 1u << (from->slot - SLOT_UNIFORMS);
            if (q->offset + 16 > sh->storage_bytes) sh->storage_bytes = q->offset + 16;
        }
    }
    if (sh->slots >> SLOTS) return nvn2_log(n, "program %llu stage %d reads constant buffer %d", (unsigned long long)sh->serial, sh->stage, 31 - __builtin_clz(sh->slots)), 0;
    sh->table_bytes = sh->slots ? (32 - (uint32_t)__builtin_clz(sh->slots)) * 16 : 0;
    for (uint32_t i = 0; i < s->vertex_input_count; i++) sh->input_mask |= 1u << (s->vertex_inputs[i].location & 15);
    if (in.constant_bytes) {
        if (pdirect_mem_alloc(n->d, PDIRECT_HEAP_MAIN, in.constant_bytes, 256, &sh->constants)) return 0;
        memcpy(sh->constants.cpu, in.constants, in.constant_bytes), nvn2_flush(n, &sh->constants);
        sh->constant_bytes = in.constant_bytes;
    }
    sh->cs_push = in.cs_push_dwords, sh->cs_uniforms = in.cs_uniforms, sh->cs_storages = in.cs_storages, sh->cs_textures = in.cs_textures, sh->cs_images = in.cs_images;
    sh->cs_packed = (in.cs_push_dwords | in.cs_uniforms | in.cs_storages | in.cs_textures | in.cs_images) != 0;
    if (sh->stage == CS || sh->stage == TASK) {
        sh->compute = malloc(sizeof *sh->compute);
        if (!sh->compute || pdirect_compute_pack(n->d, &sh->code, sh->compute)) return nvn2_log(n, "program %llu stage %d: %s", (unsigned long long)sh->serial, sh->stage, n->d->error), 0;
    }
    return 1;
}
static const Shader *shader_for(PdirectNvn2 *n, int stage, const PdirectNvn2Variant *v) { // NULL: there is no usable one
    const PdirectNvn2Prog *prog = &n->s->prog[stage];
    if (!n->s->has_prog[stage]) return NULL;
    if (n->shaders * 2 >= n->shader_cap) {
        const uint32_t cap = n->shader_cap ? n->shader_cap * 2 : 1024, was = n->shader_cap;
        Shader **old = n->shader, **t = calloc(cap, sizeof *t);
        if (!t) return NULL;
        n->shader = t, n->shader_cap = cap;
        for (uint32_t i = 0; i < was; i++)
            if (old[i]) {
                uint32_t k = shader_bucket(n, old[i]->serial, old[i]->stage, &old[i]->v);
                while (t[k]) k = (k + 1) & (cap - 1);
                t[k] = old[i];
            }
        free(old);
    }
    Shader **hint = &n->shader_hint[(prog->serial * 8 + (uint64_t)stage) % 256], *h = *hint;
    if (h && h->serial == prog->serial && h->stage == stage && !memcmp(&h->v, v, sizeof *v)) return h->ok ? h : NULL;
    uint32_t k = shader_bucket(n, prog->serial, stage, v);
    for (Shader *s; (s = n->shader[k]); k = (k + 1) & (n->shader_cap - 1))
        if (s->serial == prog->serial && s->stage == stage && !memcmp(&s->v, v, sizeof *v)) return *hint = s, s->ok ? s : NULL;
    Shader *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    const uint64_t start = nvn2_now();
    s->serial = prog->serial, s->stage = stage, s->v = *v, s->id = ++n->shaders;
    n->shader[k] = s;
    s->ok = load(n, s, prog);
    const uint64_t took = nvn2_now() - start;
    n->st.shaders++, n->st.resolve_ns += took, n->st.shader_ns += took;
    return s->ok ? s : NULL;
}

// ---- targets ----

static uint32_t export_format(uint8_t f) {                               // SPI_SHADER_COL_FORMAT for a target: enough bits and no more
    switch (f) {
    case PDIRECT_FORMAT_NONE: return 0;
    case PDIRECT_FORMAT_R32_FLOAT: case PDIRECT_FORMAT_R32_UINT: case PDIRECT_FORMAT_R32_SINT: return 1;
    case PDIRECT_FORMAT_RG32_FLOAT: case PDIRECT_FORMAT_RG32_UINT: case PDIRECT_FORMAT_RG32_SINT: return 2;
    case PDIRECT_FORMAT_RGBA32_FLOAT: case PDIRECT_FORMAT_RGBA32_UINT: case PDIRECT_FORMAT_RGBA32_SINT: return 9;
    case PDIRECT_FORMAT_R16_UNORM: case PDIRECT_FORMAT_RG16_UNORM: case PDIRECT_FORMAT_RGBA16_UNORM: return 5;
    case PDIRECT_FORMAT_R16_SNORM: case PDIRECT_FORMAT_RG16_SNORM: case PDIRECT_FORMAT_RGBA16_SNORM: return 6;
    case PDIRECT_FORMAT_R8_UINT: case PDIRECT_FORMAT_RG8_UINT: case PDIRECT_FORMAT_RGBA8_UINT: case PDIRECT_FORMAT_R16_UINT: case PDIRECT_FORMAT_RG16_UINT:
    case PDIRECT_FORMAT_RGBA16_UINT: case PDIRECT_FORMAT_RGB10A2_UINT: return 7;
    case PDIRECT_FORMAT_R8_SINT: case PDIRECT_FORMAT_RG8_SINT: case PDIRECT_FORMAT_RGBA8_SINT: case PDIRECT_FORMAT_R16_SINT: case PDIRECT_FORMAT_RG16_SINT:
    case PDIRECT_FORMAT_RGBA16_SINT: return 8;
    default: return 4;                                                   // FP16
    }
}
static int target_of(PdirectNvn2 *n, int i, const PdirectNvn2View *v, PdirectTarget *out) {
    State *s = n->s;
    const PdirectNvn2Tex *t = &s->rt_tex[i];
    Image *im = nvn2_image(n, t);
    if (!im) return 0;
    const PdirectFormatInfo f = pdirect_format_info(im->s.desc.format);
    const uint32_t level = v && v->set_levels ? v->base_level : 0, all = im->key.type ? (im->key.d >> level ? im->key.d >> level : 1) : im->key.d;
    uint32_t first = v && v->set_layers ? v->min_layer : 0, layers = v && v->set_layers && v->nlayers ? v->nlayers : all - (first < all ? first : all);
    if (level >= im->key.levels || first >= all) return nvn2_log_once(n, 0x9000, "a target view past its texture"), 0;
    if (first + layers > all) layers = all - first;
    const uint8_t format = i < 8 ? nvn2_format(im, v && v->set_format ? v->format : t->d.format) : 0;
    if (f.block_log2 || (i < 8 ? f.depth || f.stencil : !f.depth && !f.stencil)) return nvn2_log_once(n, 0x9100 + (uint64_t)t->d.format, "format 0x%x cannot be a target", t->d.format), 0;
    s->rt_image[i] = im;
    *out = (PdirectTarget){&im->s, im->gpu, format, (uint8_t)level, (uint16_t)first, (uint16_t)layers};
    return 1;
}
static void find_targets(PdirectNvn2 *n) {
    State *s = n->s;
    const PdirectNvn2OpSetRt *r = &s->rt;
    uint32_t w = 0, h = 0, any = 0;
    memset(&s->pass, 0, sizeof s->pass), memset(s->rt_image, 0, sizeof s->rt_image);
    s->key.present = 0, s->key.targets = (uint8_t)(r->n < 0 ? 0 : r->n > 8 ? 8 : r->n), s->color_format = 0;
    for (int i = 0; i < 9; i++) {
        PdirectTarget *t = i < 8 ? &s->pass.color[i] : &s->pass.depth;
        if (i < 8 ? i >= s->key.targets || !r->color[i] : !r->depth) continue;
        if (!target_of(n, i, i < 8 ? r->has_cview[i] ? &r->cview[i] : NULL : r->has_dview ? &r->dview : NULL, t)) continue;
        uint32_t tw = s->rt_image[i]->key.w >> t->mip, th = s->rt_image[i]->key.h >> t->mip;
        tw = tw ? tw : 1, th = th ? th : 1;
        w = any && w < tw ? w : tw, h = any && h < th ? h : th, any = 1;
        if (i < 8) s->key.present |= (uint8_t)(1u << i), s->color_format |= export_format(t->format ? t->format : s->rt_image[i]->s.desc.format) << 4 * i;
    }
    if (!any) {                                                          // the shaders write elsewhere: what the viewport covers
        w = h = 1;
        if (s->has_viewport) w = (uint32_t)fminf(16384, fmaxf(1, ceilf(s->viewport[0] + s->viewport[2]))), h = (uint32_t)fminf(16384, fmaxf(1, ceilf(s->viewport[1] + s->viewport[3])));
        else if (s->has_scissor) w = (uint32_t)fminf(16384, fmaxf(1, (float)(s->scissor[0] + s->scissor[2]))), h = (uint32_t)fminf(16384, fmaxf(1, (float)(s->scissor[1] + s->scissor[3])));
        s->pass.width = (uint16_t)w, s->pass.height = (uint16_t)h;
    }
    if (s->pass_w != w || s->pass_h != h) n->support_fresh = 0;
    s->pass_w = w, s->pass_h = h;
    n->dirty = (n->dirty & ~(uint32_t)D_RT) | D_TARGETS | D_STATE | D_PROGRAM;
}
static void emit_targets(PdirectNvn2 *n) {
    State *s = n->s;
    for (int i = 0; i < 9; i++)
        if (s->rt_image[i]) nvn2_image_gpu_wrote(n, s->rt_image[i]);
    if (s->rt_image[8]) s->pass.clear_depth = s->rt_image[8]->clear_depth;
    pdirect_set_targets(n->c, &s->pass);
    n->dirty = (n->dirty & ~(uint32_t)D_TARGETS) | D_VIEWPORT | D_SCISSOR;
}
static void scissor_in(const State *s, uint32_t w, uint32_t h, uint32_t out[4]) {
    int64_t x0 = 0, y0 = 0, x1 = w, y1 = h;
    if (s->has_scissor) {
        x0 = s->scissor[0], y0 = s->scissor[1], x1 = x0 + s->scissor[2], y1 = y0 + s->scissor[3];
        x0 = x0 < 0 ? 0 : x0, y0 = y0 < 0 ? 0 : y0, x1 = x1 > w ? w : x1, y1 = y1 > h ? h : y1;
        if (x1 <= x0 || y1 <= y0) x0 = y0 = x1 = y1 = 0;
    }
    out[0] = (uint32_t)x0, out[1] = (uint32_t)y0, out[2] = (uint32_t)(x1 - x0), out[3] = (uint32_t)(y1 - y0);
}

// ---- tables ----

static void put_buffer(uint32_t *v, uint64_t gpu, uint64_t bytes) { pdirect_buffer_desc(v, gpu, 0, (uint32_t)(bytes > 0xffffffffu ? 0xffffffffu : bytes)); }
static void put64(uint8_t *to, uint64_t v) { memcpy(to, &v, 8); }

static int graphics_c0(PdirectNvn2 *n, uint32_t first_instance) {
    if (n->c0_fresh && n->c0_instance == first_instance) return 1;
    uint8_t *c0 = nvn2_table(n, C0_BYTES, 256, &n->c0_gpu);
    if (!c0) return 0;
    memset(c0, 0, C0_BYTES);
    static const uint8_t WHICH[] = {VS, FS, TASK, MESH};
    for (int k = 0; k < 4; k++)
        for (uint32_t i = 0; i < STORAGES && C0_STORAGE[WHICH[k]] + i * 16 + 16 <= C0_BYTES; i++) {
            const Buffer *b = &n->s->ssbo[WHICH[k]][i];
            if (b->gpu) put64(c0 + C0_STORAGE[WHICH[k]] + i * 16, b->gpu), put64(c0 + C0_STORAGE[WHICH[k]] + i * 16 + 8, (uint32_t)b->size);
        }
    memcpy(c0 + 0x610, &(const float){2047.0f}, 4), memcpy(c0 + 0x644, &first_instance, 4);
    n->c0_instance = first_instance, n->c0_fresh = 1;
    for (int st = 0; st < STAGES; st++) n->dirty_slots[st] |= 1;
    return 1;
}
static int support(PdirectNvn2 *n) {
    const State *s = n->s;
    if (n->support_fresh) return 1;
    uint8_t *to = nvn2_table(n, SUPPORT_BYTES, 64, &n->support_gpu);
    if (!to) return 0;
    const float w = s->has_viewport ? s->viewport[2] : (float)s->pass_w, h = s->has_viewport ? s->viewport[3] : (float)s->pass_h;
    memset(to, 0, SUPPORT_BYTES);
    float *f = (float *)(void *)to;
    f[0] = s->alpha_ref;
    f[36] = 2 / w, f[37] = 2 / h, f[40] = w, f[41] = h;
    for (int i = 0; i < 73; i++) f[48 + 4 * i] = 1;
    f[348] = s->point_size;
    n->support_fresh = 1;
    for (int st = 0; st < STAGES; st++) n->dirty_slots[st] |= 1u << SLOT_SUPPORT;
    return 1;
}

// The handle a shader finds at an offset of buffer 2, or of a compute shader's buffer 0. The images' heap follows the textures'.
static uint64_t handle_at(const PdirectNvn2 *n, const Shader *sh, uint32_t offset, int image) {
    const Handles *h = &n->s->handle[sh->stage];
    uint32_t i;
    if (sh->stage == CS && sh->cs_packed) {
        const uint32_t from = 16 + 4u * sh->cs_push + 16u * (sh->cs_uniforms + sh->cs_storages) + (image ? 8u * sh->cs_textures : 0);
        i = (offset - from) / 8;
    } else i = (offset - (image ? TEX_IMAGE : offset >= TEX_SEPARATE ? TEX_SEPARATE : TEX_COMBINED)) / 8;
    if (i >= (image ? (uint32_t)IMAGES : (uint32_t)TEXTURES)) return 0;
    return image ? (h->i[i] & 0xfffff) + n->cfg.textures : h->t[i];
}
static int use_handles(PdirectNvn2 *n, const Shader *sh) {
    for (uint32_t i = 0; i < sh->handles; i++) {
        const struct NvnHandle *h = &sh->handle[i];
        uint64_t v = 0;
        if (h->slot == SLOT_HANDLES || (h->slot == 0 && sh->stage == CS)) v = handle_at(n, sh, h->offset, h->image);
        else if (h->slot >= SLOT_UNIFORMS && h->slot < SLOT_UNIFORMS + UNIFORMS && !h->image) {   // the game put it in a buffer itself
            const Buffer *b = &n->s->ubo[sh->stage][h->slot - SLOT_UNIFORMS];
            nvn2_read_uniform(n, b, h->offset, &v, 4);
        } else return nvn2_log_once(n, 0xa000 + h->slot, "a shader reads a handle from constant buffer %u", h->slot), 0;
        nvn2_use_handle(n, h->image ? v - n->cfg.textures : v, h->image);
    }
    return 1;
}
static Buffer storage_at(PdirectNvn2 *n, const Shader *sh, const struct NvnStorage *q) {
    const State *s = n->s;
    const int st = sh->stage;
    if (q->slot == 0) {
        if (st == CS) {
            const uint32_t from = 16 + 4u * sh->cs_push;
            if (!sh->cs_packed) return q->offset >= 0x310 ? s->ssbo[CS][(q->offset - 0x310) / 16 % STORAGES] : s->ubo[CS][(q->offset - 0x210) / 16 % UNIFORMS];
            const uint32_t i = (q->offset - from) / 16;
            if (i < sh->cs_uniforms) return s->ubo[CS][i % UNIFORMS];
            return i - sh->cs_uniforms < STORAGES ? s->ssbo[CS][i - sh->cs_uniforms] : (Buffer){0};
        }
        const uint32_t i = (q->offset - C0_STORAGE[st]) / 16;
        return i < STORAGES ? s->ssbo[st][i] : (Buffer){0};
    }
    Buffer b = {0};
    if (q->slot >= SLOT_UNIFORMS && q->slot < SLOT_UNIFORMS + UNIFORMS) {
        nvn2_read_uniform(n, &s->ubo[st][q->slot - SLOT_UNIFORMS], q->offset, &b.addr, 8);
        b.size = ~0u;
        nvn2_resolve_buffer(n, &b);
    }
    return b;
}

static int bind_stage(PdirectNvn2 *n, PdirectStage hw, const Shader *sh, uint32_t groups[3]) {
    State *s = n->s;
    const PdirectPipeline *p = n->c->pipeline;
    const int st = sh->stage, fresh = n->bound[hw] != sh;
    if (n->ubo_moved[st] & sh->pointed) n->storage_dirty[st] = n->handles_dirty[st] = 1;
    n->ubo_moved[st] = 0;                                                // another shader reads its pointers anyway
    if (fresh || n->storage_dirty[st] || (st == CS && sh->storages)) {
        if (sh->storages) {
            uint64_t gpu;
            uint8_t *t = nvn2_table(n, sh->storage_bytes, 64, &gpu);
            if (!t) return 0;
            for (uint32_t i = 0; i < sh->storages; i++) {
                Buffer b = storage_at(n, sh, &sh->storage[i]);
                // Reads may go past what was bound: a global load knows no size, and games bind 256 bytes and read a record for
                // each instance. In a pool that the GPU gets piece by piece (PDIRECT_NVN2_MAP_LAZY) those bytes must be there, too.
                if (b.gpu && !sh->storage[i].written && b.left < READ_PAST) nvn2_gpu(n, b.addr, READ_PAST, &b.left);
                nvn2_used_past(n, &b);
                const uint32_t lead = b.gpu & 15;
                uint32_t *v = (uint32_t *)(void *)(t + sh->storage[i].at);
                if (!b.gpu) { memset(v, 0, 16); continue; }
                const uint64_t bytes = sh->storage[i].written ? nvn2_extent(&b) : b.left;
                put_buffer(v, b.gpu - lead, bytes + lead);
                if (!sh->storage[i].written) continue;
                nvn2_gpu_writes(n, b.addr, bytes);
                if (n->host.guest_written) n->host.guest_written(n->host.ctx, b.addr, bytes);
            }
            if (p->dwords[hw][PDIRECT_US_TABLE_RES]) pdirect_set_user(n->c, hw, PDIRECT_US_TABLE_RES, (const uint32_t[]){(uint32_t)gpu}, 1);
        }
        n->storage_dirty[st] = 0;
    }
    if (fresh) {
        if (p->dwords[hw][PDIRECT_US_HEAP_TEX]) pdirect_set_user(n->c, hw, PDIRECT_US_HEAP_TEX, (const uint32_t[]){(uint32_t)n->heap_t.gpu}, 1);
        if (p->dwords[hw][PDIRECT_US_HEAP_SAMP]) pdirect_set_user(n->c, hw, PDIRECT_US_HEAP_SAMP, (const uint32_t[]){(uint32_t)n->heap_s.gpu}, 1);
    }
    if (sh->handles && (fresh || n->handles_dirty[st] || st == CS)) {
        if (!use_handles(n, sh)) return 0;
        const int there = st != CS && !n->handles_dirty[st] && n->handles_size[st] >= sh->handle_bytes && !(sh->handle_mask[0] & ~n->handles_mask[st][0]) && !(sh->handle_mask[1] & ~n->handles_mask[st][1]);
        if (sh->handle_bytes && !there) {
            uint8_t *t = nvn2_table(n, sh->handle_bytes, 64, &n->handles_gpu[st]);
            if (!t) return 0;
            n->handles_size[st] = sh->handle_bytes, memcpy(n->handles_mask[st], sh->handle_mask, sizeof sh->handle_mask), n->dirty_slots[st] |= 1u << SLOT_HANDLES;
            for (uint32_t i = 0; i < sh->handles; i++)
                if (sh->handle[i].slot == SLOT_HANDLES) put64(t + sh->handle[i].offset, handle_at(n, sh, sh->handle[i].offset, sh->handle[i].image));
        }
        if (n->handles_dirty[st] && !sh->handle_bytes) n->handles_size[st] = 0;   // the last table is of other handles
        n->handles_dirty[st] = 0;
    }
    if (st == CS) {
        uint64_t gpu;
        const uint32_t args = 16 + 4u * sh->cs_push, tex = args + 16u * (sh->cs_uniforms + sh->cs_storages);
        const uint32_t bytes = sh->cs_packed ? tex + 8u * (sh->cs_textures + sh->cs_images) : 0x410;
        uint8_t *c0 = nvn2_table(n, bytes, 256, &gpu);
        if (!c0) return 0;
        memset(c0, 0, bytes), memcpy(c0 + 4, groups, 12);
        if (sh->cs_packed) memcpy(c0 + 16, s->push[CS], sh->cs_push * 4u < C24_BYTES ? sh->cs_push * 4u : C24_BYTES);
        const uint32_t u = sh->cs_packed ? sh->cs_uniforms : 16, b = sh->cs_packed ? sh->cs_storages : 16, at = sh->cs_packed ? args : 0x210;
        for (uint32_t i = 0; i < u && i < UNIFORMS; i++) put64(c0 + at + 16 * i, s->ubo[CS][i].gpu), put64(c0 + at + 16 * i + 8, (uint32_t)s->ubo[CS][i].size);
        for (uint32_t i = 0; i < b && i < STORAGES; i++) put64(c0 + at + 16 * (u + i), s->ssbo[CS][i].gpu), put64(c0 + at + 16 * (u + i) + 8, (uint32_t)s->ssbo[CS][i].size);
        for (uint32_t i = 0; sh->cs_packed && i < sh->cs_textures && i < TEXTURES; i++) put64(c0 + tex + 8 * i, s->handle[CS].t[i]);
        for (uint32_t i = 0; sh->cs_packed && i < sh->cs_images && i < IMAGES; i++) put64(c0 + tex + 8 * (sh->cs_textures + i), (s->handle[CS].i[i] & 0xfffff) + n->cfg.textures);
        n->c0_gpu = gpu, n->c0_fresh = 0;
    }
    if (sh->slots && (fresh || st == CS || n->dirty_slots[st] & sh->slots)) {
        uint64_t gpu;
        if (sh->slots >> SLOT_SUPPORT & 1 && !support(n)) return 0;
        if (sh->slots >> SLOT_PUSH & 1 && !n->push_gpu[st]) {
            uint8_t *t = nvn2_table(n, C24_BYTES, 64, &n->push_gpu[st]);
            if (!t) return 0;
            memcpy(t, s->push[st], C24_BYTES);
        }
        const uint32_t need = sh->slots & (n->dirty_slots[st] | (fresh ? 2u : 0) | (st == CS ? 3u : 0));
        for (uint32_t left = need; left; left &= left - 1) {
            const uint32_t i = (uint32_t)__builtin_ctz(left);
            uint32_t *e = &n->entry[st][4 * i];
            if (i >= SLOT_UNIFORMS && i < SLOT_UNIFORMS + UNIFORMS) {
                const Buffer *b = &s->ubo[st][i - SLOT_UNIFORMS];
                if (b->gpu) {
                    const uint64_t bytes = nvn2_extent(b);
                    put_buffer(e, nvn2_uniforms(n, b, bytes < 1u << 20 ? (uint32_t)bytes : 0, 2 * DRAW_TABLES), bytes);
                } else memset(e, 0, 16);
            } else if (i == 0) put_buffer(e, n->c0_gpu, C0_BYTES);
            else if (i == 1 && sh->constant_bytes) put_buffer(e, sh->constants.gpu, sh->constant_bytes);
            else if (i == SLOT_HANDLES && sh->handle_bytes) put_buffer(e, n->handles_gpu[st], n->handles_size[st]);
            else if (i == SLOT_SUPPORT) put_buffer(e, n->support_gpu, SUPPORT_BYTES);
            else if (i == SLOT_PUSH) put_buffer(e, n->push_gpu[st], C24_BYTES);
            else memset(e, 0, 16);
        }
        gpu = n->table_at[st];
        if (need || n->table_size[st] < sh->table_bytes) {
            uint32_t *t = nvn2_table(n, sh->table_bytes, 64, &gpu);
            if (!t) return 0;
            memcpy(t, n->entry[st], sh->table_bytes), n->table_at[st] = gpu, n->table_size[st] = sh->table_bytes;
        }
        if (p->dwords[hw][PDIRECT_US_TABLE_CONST]) pdirect_set_user(n->c, hw, PDIRECT_US_TABLE_CONST, (const uint32_t[]){(uint32_t)gpu}, 1);
        n->dirty_slots[st] &= ~need;
    }
    n->bound[hw] = sh;
    return 1;
}

static uint8_t vertex_format(int f) {
    switch (f) {                                                         // what only vertices have
    case 0x22: return PDIRECT_VERTEX_RGB32_FLOAT;
    case 0x23: return PDIRECT_VERTEX_RGB32_UINT;
    case 0x24: return PDIRECT_VERTEX_RGB32_SINT;
    case 0x69: return PDIRECT_VERTEX_RGB10A2_SNORM;
    case 0x6a: return PDIRECT_VERTEX_RGB10A2_SINT;
    default: break;
    }
    PdirectNvn2FormatMap m;
    return pdirect_nvn2_format_map(f, &m) && m.kind != PDIRECT_NVN2_FMT_RGB3_EXPAND ? (uint8_t)m.pdirect_fmt : PDIRECT_FORMAT_NONE;
}
// The GPU cannot read an element of 4 or more bytes that is not at a multiple of 4, or one of 2 at an odd address. The Switch can, and
// games pack vertices that way: such an attribute is copied, tightly, for this draw. 0: no memory for it.
static uint64_t aligned_vertices(PdirectNvn2 *n, const Buffer *b, uint32_t offset, uint32_t element, uint32_t *stride, uint64_t *bytes) {
    enum { MOST = 65536 };                                               // vertices; all that 16-bit indices reach
    const uint32_t was = *stride, step = (element + 3) & ~3u;
    uint64_t count = *bytes < element ? 0 : was ? (*bytes - element) / was + 1 : 1, gpu = 0;
    if (count > MOST) count = MOST, nvn2_log_once(n, 0xb200, "misaligned vertices: only the first %u are there", MOST);
    const uint8_t *from = count ? nvn2_cpu(&n->mem, b->addr + offset, (count - 1) * was + element) : NULL;
    const uint32_t size = (uint32_t)count * step;
    uint8_t *to = NULL;
    if (!from) return 0;
    if (n->c->table_size - n->c->table_used >= (uint64_t)size + 256 + 2 * DRAW_TABLES) to = nvn2_table(n, size, 64, &gpu);
    if (!to) {
        PdirectMem m;
        if (n->loans == sizeof n->loan / sizeof *n->loan || pdirect_mem_alloc(n->d, PDIRECT_HEAP_MAIN, size, 256, &m)) return 0;
        n->loan[n->loans++] = m, to = m.cpu, gpu = m.gpu;
        for (uint64_t i = 0; i < count; i++) memcpy(to + i * step, from + i * was, element);
        nvn2_flush(n, &m);
    } else {
        for (uint64_t i = 0; i < count; i++) memcpy(to + i * step, from + i * was, element);
    }
    n->st.vertex_copies++, n->st.vertex_bytes += size;
    *stride = was ? step : 0, *bytes = size;
    return gpu;
}
static int bind_vertices(PdirectNvn2 *n, const Shader *vs) {
    const State *s = n->s;
    n->dirty &= ~(uint32_t)D_VERTEX;
    if (!vs->input_mask || !n->c->pipeline->dwords[PDIRECT_STAGE_VS][PDIRECT_US_TABLE_VERTEX]) return 1;
    uint64_t gpu;
    const uint32_t count = 32 - (uint32_t)__builtin_clz(vs->input_mask);
    uint32_t *t = nvn2_table(n, count * 16, 64, &gpu);
    if (!t) return 0;
    for (uint32_t i = 0; i < count; i++, t += 4) {
        const PdirectNvn2VaSt a = s->vattr[i];
        const Buffer *b = &s->vbuf[a.stream & 15];
        const uint64_t bytes = nvn2_extent(b);
        memset(t, 0, 16);
        if (!(vs->input_mask >> i & 1) || !a.fmt || !b->gpu || a.offset >= bytes) continue;
        const uint8_t format = vertex_format((int)a.fmt);
        const uint32_t element = pdirect_vertex_bytes(format), low = element >= 4 ? 3 : element == 2;
        uint32_t stride = s->vstream[a.stream & 15].stride;
        uint64_t at = b->gpu + a.offset, left = bytes - a.offset;
        if ((at | stride) & low && !(at = aligned_vertices(n, b, a.offset, element, &stride, &left))) {
            nvn2_log_once(n, 0xb300, "no aligned copy of vertices at 0x%llx", (unsigned long long)(b->addr + a.offset));
            at = b->gpu + a.offset;
        }
        if (!pdirect_vertex_desc(t, format, at, stride, left))
            nvn2_log_once(n, 0xb000 + a.fmt, "vertex format 0x%x is not there", a.fmt);
        if (s->vstream[a.stream & 15].divisor > 1) nvn2_log_once(n, 0xb100, "an attribute that steps every %u instances", s->vstream[a.stream & 15].divisor);
    }
    pdirect_set_user(n->c, PDIRECT_STAGE_VS, PDIRECT_US_TABLE_VERTEX, (const uint32_t[]){(uint32_t)gpu}, 1);
    return 1;
}

// ---- pipelines ----

static const Pipe *pipe_for(PdirectNvn2 *n, const Shader *vs, const Shader *ps, int prim, int restart) {
    PipeKey k = n->s->key;
    k.vs = vs->id, k.ps = ps ? ps->id : 0, k.prim = (uint8_t)prim, k.restart = (uint8_t)restart, k.pad = 0;
    const Image *z = n->s->rt_image[8];
    if (!z || !(z->key.zs & 1)) k.ds.dt = 0;
    if (!z || !(z->key.zs & 2)) k.ds.st = 0;
    k.color.blend_en &= k.present;                                       // what no target of the pass sees makes no other pipeline
    for (uint32_t i = 0; i < 8; i++) {
        if (!(k.color.blend_en >> i & 1)) memset(&k.blend[i], 0, sizeof k.blend[i]);
        if (!(k.present >> i & 1)) k.mask.mask &= ~(15u << 4 * i);
    }
    if (n->bound_pipe && !memcmp(&n->bound_pipe->key, &k, sizeof k)) return n->bound_pipe;
    Pipe **hint = &n->pipe_hint[(k.vs * 37 + k.ps * 5 + (uint32_t)k.blend[0].target + k.color.blend_en * 3 + k.prim) % 1024];
    if (*hint && !memcmp(&(*hint)->key, &k, sizeof k)) return *hint;
    if (n->pipes * 2 >= n->pipe_cap) {
        const uint32_t cap = n->pipe_cap ? n->pipe_cap * 2 : 2048, was = n->pipe_cap;
        Pipe **old = n->pipe, **t = calloc(cap, sizeof *t);
        if (!t) return NULL;
        n->pipe = t, n->pipe_cap = cap;
        for (uint32_t i = 0; i < was; i++)
            if (old[i]) {
                uint32_t at = (uint32_t)hash_of(&old[i]->key, sizeof k) & (cap - 1);
                while (t[at]) at = (at + 1) & (cap - 1);
                t[at] = old[i];
            }
        free(old);
    }
    uint32_t at = (uint32_t)hash_of(&k, sizeof k) & (n->pipe_cap - 1);
    for (Pipe *p; (p = n->pipe[at]); at = (at + 1) & (n->pipe_cap - 1))
        if (!memcmp(&p->key, &k, sizeof k)) return *hint = p;
    Pipe *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    n->pipe[at] = p, n->pipes++, n->st.pipelines++;
    p->key = k, p->vs = vs, p->ps = ps;
    PdirectNvn2GfxState g = {.vs = &vs->code, .ps = ps ? &ps->code : &n->no_ps, .color_st = k.color, .chmask_st = k.mask, .ms_st = k.ms, .poly_st = k.poly, .ds_st = k.ds,
                             .prim = prim == MESH_PRIM ? 4 : prim, .prim_restart = restart, .depth_clamp = k.clamp, .color_target_count = k.targets, .color_present_mask = k.present};
    memcpy(g.blend_st, k.blend, sizeof g.blend_st);
    PdirectPipelineDesc d;
    int quads;
    p->ok = pdirect_nvn2_pipeline_desc(&g, &d, &quads);
    d.depth_minus_w = n->cfg.depth_minus_w, d.rbplus = n->cfg.rbplus;
    if (!p->ok) nvn2_log_once(n, 0xc000 + (uint64_t)prim, "primitive %d is not there", prim);
    else if (pdirect_pipeline_pack(n->d, &d, &p->p)) p->ok = 0, nvn2_log_once(n, 0xd000 + n->pipes, "a pipeline (shaders %u and %u): %s", k.vs, k.ps, n->d->error);
    return p;
}

static uint32_t target_samples(const State *s) {
    for (int i = 0; i < 9; i++)
        if (s->rt_image[i]) return s->rt_image[i]->key.samples ? s->rt_image[i]->key.samples : 1;
    return 1;
}

// A frame binds nearly the same pipelines in the same order as the last one, and between two frames they fall out of the cache:
// each one brings in the one after the next, and what the shaders of the next point to.
static void bring(const void *at, uint32_t bytes) { for (uint32_t i = 0; i < bytes; i += 64) __builtin_prefetch((const uint8_t *)at + i); }
static void foresee(PdirectNvn2 *n, Pipe *p) {
    if (n->last_pipe) n->last_pipe->next = p;
    n->last_pipe = p;
    const Pipe *q = p->next, *r = q ? q->next : NULL;
    if (!q) return;
    const Shader *of[2] = {q->vs, q->ps};
    for (int i = 0; i < 2; i++)
        if (of[i]) bring(of[i]->handle, of[i]->handles * (uint32_t)sizeof *of[i]->handle), bring(of[i]->storage, of[i]->storages * (uint32_t)sizeof *of[i]->storage);
    if (!r) return;
    bring(r, (uint32_t)offsetof(Pipe, p) + 4 * 160), bring(&r->p.count, 192);
    __builtin_prefetch(&r->next);
    if (r->vs) bring(r->vs, 64), bring(&r->vs->id, 128);
    if (r->ps) bring(r->ps, 64), bring(&r->ps->id, 128);
}

// Everything up to the draw itself. prim MESH_PRIM: the mesh program. 0: this draw cannot be done.
static int prepare(PdirectNvn2 *n, int prim, int restart, uint32_t first_instance) {
    State *s = n->s;
    if (!nvn2_room(n, DRAW_DWORDS, DRAW_TABLES)) return 0;
    if (n->dirty & D_RT) find_targets(n);
    const int front = prim == MESH_PRIM ? MESH : VS;
    PdirectNvn2Variant vv = {0}, pv = {.color_format = s->color_format, .alpha_func = s->key.color.alpha_func == 8 ? 0 : s->key.color.alpha_func};
    if (front == VS)
        for (uint32_t i = 0; i < 16; i++) vv.instance_rate |= (uint32_t)(s->vattr[i].fmt && s->vstream[s->vattr[i].stream & 15].divisor) << i;
    vv.cull = front == VS && n->cfg.cull && prim >= 4;                   // strips, fans, quads and polygons are triangles by now
    const Pipe *p = n->bound_pipe;
    if (!p || n->dirty & (D_PROGRAM | D_STATE | D_LAYOUT) || p->key.prim != prim || p->key.restart != restart) {
        const Shader *vs = shader_for(n, front, &vv), *ps = shader_for(n, FS, &pv);
        if (!vs || vs->absent || (s->has_prog[FS] && !ps)) return 0;
        if (ps && ps->absent) ps = NULL;
        p = pipe_for(n, vs, ps, prim, restart);
        if (!p || !p->ok) return 0;
    }
    int new_pipe = 0;
    if (n->mark) nvn2_span_pass(n);
    if (n->dirty & D_TARGETS) emit_targets(n);
    if (p != n->bound_pipe) foresee(n, (Pipe *)(uintptr_t)p), pdirect_bind_pipeline(n->c, &p->p), n->bound[PDIRECT_STAGE_VS] = n->bound[PDIRECT_STAGE_PS] = NULL, n->bound_pipe = p, n->dirty |= D_VERTEX, new_pipe = 1;
    const int culls = p->p.dwords[PDIRECT_STAGE_VS][PDIRECT_US_NGG_CULL] != 0;
    if (n->dirty & D_VIEWPORT || (culls && (new_pipe || n->dirty & D_TARGETS))) {
        float x = 0, y = 0, w = (float)s->pass_w, h = (float)s->pass_h;
        if (s->has_viewport) x = s->viewport[0], y = s->viewport[1], w = fmaxf(1, s->viewport[2]), h = fmaxf(1, s->viewport[3]);
        if (n->dirty & D_VIEWPORT) (n->cfg.depth_minus_w ? pdirect_set_viewport_minus_w : pdirect_set_viewport)(n->c, x, y + h, w, -h, s->depth_range[0], s->depth_range[1]);
        if (culls) pdirect_set_cull(n->c, x, y + h, w, -h, target_samples(s));
    }
    if (n->dirty & D_SCISSOR) {
        uint32_t r[4];
        scissor_in(s, s->pass_w, s->pass_h, r);
        pdirect_set_scissor(n->c, r[0], r[1], r[2], r[3]);
    }
    if (n->dirty & D_STENCIL) pdirect_set_stencil_faces(n->c, s->stencil[0], s->stencil[1]);
    if (n->dirty & D_BIAS) pdirect_set_depth_bias(n->c, s->bias[1], s->bias[0], s->bias[2]);
    if (n->dirty & D_BLEND_COLOR) pdirect_set_blend_color(n->c, s->blend_color);
    if ((p->vs->slots | (p->ps ? p->ps->slots : 0)) & 1) {
        if (!graphics_c0(n, first_instance)) return 0;
    }
    if (!n->support_fresh) n->dirty_slots[front] |= 1u << SLOT_SUPPORT, n->dirty_slots[FS] |= 1u << SLOT_SUPPORT;
    if (!bind_stage(n, PDIRECT_STAGE_VS, p->vs, NULL) || (p->ps && !bind_stage(n, PDIRECT_STAGE_PS, p->ps, NULL))) return 0;
    if (n->dirty & D_VERTEX && front == VS && !bind_vertices(n, p->vs)) return 0;
    if (n->jobs && n->whole) return 0;                                   // the caller starts again
    if (n->jobs) {                                                       // textures that this draw is the first to read
        nvn2_recode_flush(n);
        n->bound_pipe = NULL;                                            // the pipelines above went, with a new part all of the state
        return n->jobs ? 0 : prepare(n, prim, restart, first_instance);
    }
    n->dirty = 0, n->st.cull_draws += (uint64_t)culls;
    n->worked = 1, n->drop_l2 |= s->rt_image[8] && s->rt_image[8]->s.htile_bytes;
    return 1;
}

// ---- draws ----

static int wanted(PdirectNvn2 *n, int any) {
    if (!any || n->s->render_off || n->s->discard) return n->st.condition_draws++, 0;
    return 1;
}
static void drawn(PdirectNvn2 *n, int ok) { if (ok) n->st.draws++; else n->st.skipped_draws++; }
static int restarts(const PdirectNvn2 *n, int type) {
    static const uint32_t ONES[] = {0xff, 0xffff, 0xffffffff};
    return n->s->restart_on && n->s->restart_index == ONES[type];
}

void nvn2_draw(PdirectNvn2 *n, const PdirectNvn2OpDraw *d) {
    if (!wanted(n, d->count > 0 && d->instances > 0)) return;
    const int quads = d->prim == 7, ok = prepare(n, d->prim, 0, (uint32_t)d->base_instance);
    if (ok && quads && d->count / 4 * 4 > QUADS) return nvn2_log_once(n, 0xe000, "%d vertices of quads in one draw", d->count), drawn(n, 0);
    if (ok) pdirect_draw_instanced(n->c, quads ? &(PdirectIndices){n->quads.gpu, QUADS / 4 * 6, PDIRECT_INDEX_32} : NULL,
                                   &(PdirectDraw){quads ? (uint32_t)d->count / 4 * 6 : (uint32_t)d->count, (uint32_t)d->instances, (uint32_t)d->base_instance, d->first});
    drawn(n, ok);
}

void nvn2_draw_indexed(PdirectNvn2 *n, const PdirectNvn2OpDrawIdx *d) {
    static const uint8_t TYPE[] = {PDIRECT_INDEX_8, PDIRECT_INDEX_16, PDIRECT_INDEX_32};
    if (!wanted(n, d->count > 0 && d->instances > 0)) return;
    uint64_t left = 0, gpu = nvn2_gpu(n, d->ibuf, (uint64_t)d->count << (d->itype & 3), &left);
    if (d->itype < 0 || d->itype > 2 || !gpu) return nvn2_log_once(n, 0xe100, "a draw without its indices (type %d at 0x%llx)", d->itype, (unsigned long long)d->ibuf), drawn(n, 0);
    const uint32_t size = 1u << d->itype;
    uint32_t count = (uint32_t)d->count, max = (uint32_t)(left / size < 0x0fffffff ? left / size : 0x0fffffff);
    uint8_t type = TYPE[d->itype];
    int ok = prepare(n, d->prim, restarts(n, d->itype), (uint32_t)d->base_instance);
    if (ok && d->prim == 7) {
        const uint8_t *from = nvn2_cpu(&n->mem, d->ibuf, (uint64_t)count * size);
        PdirectMem m;
        ok = from && n->loans < sizeof n->loan / sizeof *n->loan && !pdirect_mem_alloc(n->d, PDIRECT_HEAP_MAIN, (uint64_t)count / 4 * 24 + 4, 256, &m);
        if (ok) {
            uint32_t *to = (uint32_t *)(void *)m.cpu;
            for (uint32_t q = 0; q < count / 4; q++)
                for (uint32_t k = 0; k < 6; k++) {
                    static const uint8_t OF[6] = {0, 1, 2, 0, 2, 3};
                    uint32_t v = 0;
                    memcpy(&v, from + (q * 4 + OF[k]) * size, size);
                    to[q * 6 + k] = v;
                }
            nvn2_flush(n, &m);
            n->loan[n->loans++] = m;
            gpu = m.gpu, count = max = count / 4 * 6, type = PDIRECT_INDEX_32;
        }
    }
    if (ok) pdirect_draw_instanced(n->c, &(PdirectIndices){gpu, max, type}, &(PdirectDraw){count, (uint32_t)d->instances, (uint32_t)d->base_instance, d->base_vertex});
    drawn(n, ok);
}

void nvn2_draw_indirect(PdirectNvn2 *n, const PdirectNvn2OpDrawIdxInd *d) {
    const int indexed = d->itype >= 0;
    uint64_t left = 0, args_left = 0, count_left = 0;
    const uint32_t max = d->count ? (uint32_t)(d->max > 0 ? d->max : 0) : 1, one = indexed ? 20 : 16;
    if (!wanted(n, max != 0)) return;
    const uint64_t args = nvn2_gpu(n, d->ind, (uint64_t)max * (d->count ? (uint32_t)d->stride : one), &args_left), counts = d->count ? nvn2_gpu(n, d->count, 4, &count_left) : 0, indices = indexed ? nvn2_gpu(n, d->ibuf, ~0ull, &left) : 0;
    const uint32_t stride = d->count ? (uint32_t)d->stride : one;
    if (!args || (d->count && !counts) || (indexed && !indices) || d->itype > 2 || d->prim == 7 || stride < one || (uint64_t)(max - 1) * stride + one > args_left)
        return nvn2_log_once(n, 0xe200, "an indirect draw that cannot be done (primitive %d, index type %d, stride %u)", d->prim, d->itype, stride), drawn(n, 0);
    static const uint8_t TYPE[] = {PDIRECT_INDEX_8, PDIRECT_INDEX_16, PDIRECT_INDEX_32};
    const int ok = prepare(n, d->prim, indexed && restarts(n, d->itype), 0);
    const PdirectIndirect in = {args, max, stride, counts};
    if (ok && indexed) pdirect_draw_indexed_indirect(n->c, &(PdirectIndices){indices, (uint32_t)(left >> d->itype < 0x0fffffff ? left >> d->itype : 0x0fffffff), TYPE[d->itype]}, &in);
    else if (ok) pdirect_draw_indirect(n->c, &in);
    drawn(n, ok);
}

void nvn2_draw_mesh(PdirectNvn2 *n, const PdirectNvn2OpDrawMesh *d) {
    State *s = n->s;
    if (!wanted(n, d->count > 0)) return;
    if (d->first) nvn2_log_once(n, 0xe300, "a mesh draw that starts at group %d: drawn from 0", d->first);
    const Shader *task = s->has_prog[TASK] ? shader_for(n, TASK, &(PdirectNvn2Variant){0}) : NULL;
    if (!s->has_prog[TASK] || (task && task->absent)) {
        const int ok = prepare(n, MESH_PRIM, 0, 0);
        if (ok) pdirect_draw_mesh(n->c, (uint32_t)d->count, 1, 1);
        return drawn(n, ok);
    }
    // The task shader runs as compute first. Its results need memory until the draw is done.
    PdirectMem m;
    PdirectTaskBatch batch;
    if (!task || (uint32_t)d->count > PDIRECT_TASK_GROUPS_MAX || n->loans == sizeof n->loan / sizeof *n->loan || !nvn2_room(n, 2 * DRAW_DWORDS, 2 * DRAW_TABLES)) return drawn(n, 0);
    if (pdirect_mem_alloc(n->d, PDIRECT_HEAP_MAIN, pdirect_task_bytes((uint32_t)d->count, task->compute->payload_bytes), 256, &m)) return drawn(n, 0);
    n->loan[n->loans++] = m;
    if (n->dirty & D_RT) find_targets(n);
    if (n->mark) nvn2_span_pass(n);
    pdirect_task_batch(n->c, &batch, m.gpu, (uint32_t)d->count, task->compute->payload_bytes);
    pdirect_bind_pipeline(n->c, task->compute);
    n->bound_pipe = NULL, n->bound[PDIRECT_STAGE_CS] = NULL, n->dirty_slots[TASK] = ~0u;
    int ok = graphics_c0(n, 0) && bind_stage(n, PDIRECT_STAGE_CS, task, NULL);
    n->bound[PDIRECT_STAGE_CS] = NULL;
    if (n->jobs) { nvn2_recode_flush(n); if (!n->jobs && !n->error) nvn2_draw_mesh(n, d); return; }   // textures that it is the first to read: all over again
    if (ok) {
        pdirect_dispatch_tasks(n->c, &batch, (uint32_t)d->count, 1, 1);
        pdirect_barrier(n->c, PDIRECT_ACCESS_SHADER_WRITE, PDIRECT_ACCESS_SHADER_READ | PDIRECT_ACCESS_INDIRECT);
        n->whole = 1;                                                    // the batch lies in this part's tables, its memory goes with this part
        ok = prepare(n, MESH_PRIM, 0, 0);
        n->whole = 0;
        if (n->jobs) { nvn2_recode_flush(n); if (!n->jobs && !n->error) nvn2_draw_mesh(n, d); return; }
    }
    if (ok) pdirect_draw_tasks(n->c, &batch);
    drawn(n, ok);
}

void nvn2_dispatch(PdirectNvn2 *n, const PdirectNvn2OpDispatch *d, uint64_t indirect) {
    uint64_t left = 0;
    uint32_t groups[3] = {(uint32_t)d->x, (uint32_t)d->y, (uint32_t)d->z};
    const uint64_t from = indirect ? nvn2_gpu(n, indirect, 12, &left) : 0;
    if (!indirect && (d->x <= 0 || d->y <= 0 || d->z <= 0)) return;
    if ((indirect && left < 12) || !nvn2_room(n, DRAW_DWORDS, DRAW_TABLES)) { n->st.skipped_dispatches++; return; }
    if (indirect) groups[0] = groups[1] = groups[2] = 0;
    const Shader *cs = shader_for(n, CS, &(PdirectNvn2Variant){0});
    if (!cs || cs->absent) { n->st.skipped_dispatches++; return; }
    nvn2_barrier(n);
    if (n->mark) nvn2_span(n, PDIRECT_NVN2_SPAN_COMPUTE, 0, 0, n->s->prog[CS].serial);
    pdirect_bind_pipeline(n->c, cs->compute);
    n->bound_pipe = NULL, n->bound[PDIRECT_STAGE_CS] = NULL;
    if (!bind_stage(n, PDIRECT_STAGE_CS, cs, groups)) { n->st.skipped_dispatches++; return; }
    if (n->jobs) {                                                       // textures that it is the first to read
        nvn2_recode_flush(n);
        if (!nvn2_room(n, DRAW_DWORDS, DRAW_TABLES)) { n->st.skipped_dispatches++; return; }
        pdirect_bind_pipeline(n->c, cs->compute);
        n->bound_pipe = NULL, n->bound[PDIRECT_STAGE_CS] = NULL;
        if (!bind_stage(n, PDIRECT_STAGE_CS, cs, groups)) { n->st.skipped_dispatches++; return; }
    }
    if (indirect && cs->slots & 1) {                                     // the shader reads the counts, too
        pdirect_copy(n->c, n->c0_gpu + 4, from, 12);
        pdirect_barrier(n->c, PDIRECT_ACCESS_COPY_WRITE, PDIRECT_ACCESS_SHADER_READ | PDIRECT_ACCESS_INDIRECT);
    }
    if (indirect) pdirect_dispatch_indirect(n->c, from);
    else pdirect_dispatch(n->c, groups[0], groups[1], groups[2]);
    n->worked = 1, n->st.dispatches++;
}

// ---- clears ----

enum { CLEAR_COLOR = 1, CLEAR_DEPTH = 2, CLEAR_STENCIL = 4 };
static const PdirectPipeline *clear_pipe(PdirectNvn2 *n, uint32_t what) {
    for (uint32_t i = 0; i < n->clear_pipes; i++)
        if (n->clear_pipe[i].key == what) return &n->clear_pipe[i].p;
    // Not rbplus for colours: the shader puts out 32 bits a channel, for which the export unit has no packing.
    PdirectPipelineDesc d = {.vs = &n->full_vs, .ps = what & CLEAR_COLOR ? &n->clear_ps : &n->no_ps, .color_targets = what & CLEAR_COLOR ? 1 : PDIRECT_NO_COLOR, .depth_clamp = 1, .rbplus = n->cfg.rbplus && !(what & CLEAR_COLOR)};
    if (what & CLEAR_DEPTH) d.depth_test = d.depth_write = 1, d.depth_compare = PDIRECT_CMP_ALWAYS;
    if (what & CLEAR_STENCIL) d.stencil_test = 1, d.front = d.back = (PdirectStencilFace){PDIRECT_CMP_ALWAYS, PDIRECT_ST_REPLACE, PDIRECT_ST_REPLACE, PDIRECT_ST_REPLACE};
    const uint32_t i = n->clear_pipes;
    if (i == sizeof n->clear_pipe / sizeof *n->clear_pipe || pdirect_pipeline_pack(n->d, &d, &n->clear_pipe[i].p)) return NULL;
    n->clear_pipe[n->clear_pipes++].key = what;
    return &n->clear_pipe[i].p;
}
static int clear_area(const State *s, const Image *im, const PdirectTarget *t, uint32_t r[4]) { // returns: all of the mip
    uint32_t w = im->key.w >> t->mip, h = im->key.h >> t->mip;
    w = w ? w : 1, h = h ? h : 1;
    scissor_in(s, w, h, r);
    if (r[2] == w && r[3] == h) return 1;
    scissor_in(s, s->pass_w, s->pass_h, r);
    return 0;
}
static int clear_draw(PdirectNvn2 *n, Image *im, const PdirectTarget *t, uint32_t what, const uint32_t r[4], const uint32_t color[4], float depth, uint8_t stencil) {
    const PdirectPipeline *p = clear_pipe(n, what);
    if (!p || !nvn2_room(n, DRAW_DWORDS, 256)) return 0;
    const uint32_t layers = t->layers ? t->layers : 1;
    if (n->mark) nvn2_span(n, PDIRECT_NVN2_SPAN_CLEAR, im->key.w, im->key.h, what & CLEAR_COLOR ? 1 : 2);
    for (uint32_t i = 0; i < layers; i++) {
        if (!nvn2_room(n, 1024, 256)) return 0;
        PdirectTargets one = {.clear_depth = im->clear_depth};
        PdirectTarget *to = what & CLEAR_COLOR ? &one.color[0] : &one.depth;
        *to = *t, to->layer = (uint16_t)(t->layer + i), to->layers = 1;
        pdirect_set_targets(n->c, &one);
        pdirect_set_scissor(n->c, r[0], r[1], r[2], r[3]);
        pdirect_bind_pipeline(n->c, p);
        if (what & CLEAR_STENCIL) pdirect_set_stencil(n->c, stencil, 0xff, 0xff);
        pdirect_set_push(n->c, PDIRECT_STAGE_VS, (const uint32_t[8]){0, 0, 0, 0, f32(depth), f32(depth)}, 8);
        if (what & CLEAR_COLOR) pdirect_set_push(n->c, PDIRECT_STAGE_PS, color, 4);
        pdirect_draw(n->c, 3);
    }
    n->bound_pipe = NULL, n->dirty |= D_TARGETS | D_VIEWPORT | D_SCISSOR | D_STENCIL;
    n->worked = 1, n->drop_l2 |= !(what & CLEAR_COLOR) && im->s.htile_bytes;
    nvn2_image_gpu_wrote(n, im);
    return 1;
}
void nvn2_clear_color(PdirectNvn2 *n, const PdirectNvn2OpClearColor *c) {
    State *s = n->s;
    if (s->render_off) return;
    if (n->dirty & D_RT) find_targets(n);
    nvn2_recode_flush(n);                                                // what they start with comes before
    const int i = c->index;
    if (i < 0 || i >= 8 || !s->rt_image[i] || (c->mask & 15) != 15) { n->st.skipped_ops++; return nvn2_log_once(n, 0xf000, "a colour clear of target %d, mask %x", i, c->mask); }
    uint32_t r[4], color[4];
    clear_area(s, s->rt_image[i], &s->pass.color[i], r);
    memcpy(color, c->rgba, 16);
    if (r[2] && !clear_draw(n, s->rt_image[i], &s->pass.color[i], CLEAR_COLOR, r, color, 0, 0)) n->st.skipped_ops++;
    n->st.clears++;
}
void nvn2_clear_depth(PdirectNvn2 *n, const PdirectNvn2OpClearDs *c) {
    State *s = n->s;
    if (s->render_off) return;
    if (n->dirty & D_RT) find_targets(n);
    nvn2_recode_flush(n);                                                // what they start with comes before
    Image *im = s->rt_image[8];
    if (!im) return;
    const PdirectTarget *t = &s->pass.depth;
    const uint32_t mask = (uint32_t)c->stencil_mask & 0xff, layers = t->layers ? t->layers : 1;
    uint32_t what = (c->depth_mask && im->key.zs & 1 ? (uint32_t)CLEAR_DEPTH : 0) | (mask && im->key.zs & 2 ? (uint32_t)CLEAR_STENCIL : 0), r[4];
    if (what & CLEAR_STENCIL && mask != 0xff) what &= ~(uint32_t)CLEAR_STENCIL, n->st.skipped_ops++, nvn2_log_once(n, 0xf100, "a stencil clear with mask %x", mask);
    const float z = c->depth < 0 ? 0 : c->depth > 1 ? 1 : c->depth;
    const int whole = clear_area(s, im, t, r);
    if (!what || !r[2]) return;
    n->st.clears++;
    const int all = !t->layer && layers == im->key.d;
    if (whole && im->s.htile_bytes && im->key.levels == 1 && what & CLEAR_DEPTH && (z == 0 || z == 1) &&
        (!(im->key.zs & 2) || (what & CLEAR_STENCIL && !(c->stencil & 0xff))) && (z == im->clear_depth || !im->htile_cleared || all)) {
        if (!nvn2_room(n, DRAW_DWORDS, 256)) return;
        if (n->mark) nvn2_span(n, PDIRECT_NVN2_SPAN_CLEAR, im->key.w, im->key.h, 3);
        if (n->worked) pdirect_barrier(n->c, PDIRECT_ACCESS_DEPTH | PDIRECT_ACCESS_SHADER_READ, PDIRECT_ACCESS_COPY_WRITE);
        pdirect_clear_htile(n->c, &im->s, im->gpu, t->layer, layers, z == 1);
        pdirect_barrier(n->c, PDIRECT_ACCESS_COPY_WRITE, PDIRECT_ACCESS_DEPTH | PDIRECT_ACCESS_SHADER_READ);
        im->clear_depth = z, im->htile_cleared = 1;
        n->dirty |= D_TARGETS, n->worked = n->drop_l2 = 1;
        nvn2_image_gpu_wrote(n, im);
        return;
    }
    if (!clear_draw(n, im, t, what, r, NULL, z, (uint8_t)c->stencil)) n->st.skipped_ops++;
}

// ---- open and close ----

PdirectResult nvn2_draws_open(PdirectNvn2 *n) {
    PdirectResult r = pdirect_shader_load(n->d, SH_FULL_VS, sizeof SH_FULL_VS, &n->full_vs);
    if (!r) r = pdirect_shader_load(n->d, SH_COLOR32_PS, sizeof SH_COLOR32_PS, &n->clear_ps);
    if (!r) r = pdirect_shader_load(n->d, SH_NONE_PS, sizeof SH_NONE_PS, &n->no_ps);
    if (!r) r = pdirect_mem_alloc(n->d, PDIRECT_HEAP_MAIN, QUADS / 4 * 6 * 4, 256, &n->quads);
    if (r) return r;
    static const uint8_t OF[6] = {0, 1, 2, 0, 2, 3};
    for (uint32_t i = 0; i < QUADS / 4 * 6; i++) ((uint32_t *)(void *)n->quads.cpu)[i] = i / 6 * 4 + OF[i % 6];
    nvn2_flush(n, &n->quads);
    return PDIRECT_OK;
}
void nvn2_draws_close(PdirectNvn2 *n) {
    for (uint32_t i = 0; i < n->shader_cap; i++) {
        Shader *s = n->shader[i];
        if (!s) continue;
        if (s->code.mem.size) pdirect_mem_retire(n->d, &s->code.mem, n->last);
        if (s->constants.size) pdirect_mem_retire(n->d, &s->constants, n->last);
        free(s->handle), free(s->storage), free(s->compute), free(s);
    }
    for (uint32_t i = 0; i < n->pipe_cap; i++) free(n->pipe[i]);
    PdirectMem *own[] = {&n->full_vs.mem, &n->clear_ps.mem, &n->copy_ps.mem, &n->scale_ps.mem, &n->no_ps.mem, &n->quads};
    for (size_t i = 0; i < sizeof own / sizeof *own; i++)
        if (own[i]->size) pdirect_mem_retire(n->d, own[i], n->last);
    free(n->shader), free(n->pipe), free(n->uniform), free(n->uniform_page);
}

// Loading .agcsh code and packing pipelines into finished packets.
#include "core.h"

PdirectResult pdirect_shader_load(PdirectDevice *d, const void *agcsh, size_t size, PdirectShaderCode *out) {
    PdirectShResult r = pdirect_sh_open(agcsh, size, &out->info);
    if (r) return pdirect_fail(d, PDIRECT_ERR_SHADER, "%s", pdirect_sh_result_name(r));
    const PdirectShader *s = &out->info;
    if (s->header.address32_hi != d->address32_hi)
        return pdirect_fail(d, PDIRECT_ERR_SHADER, "built for high address half %u, the low heap is in %u", s->header.address32_hi, d->address32_hi);
    if (s->program.scratch_bytes_per_wave > (d->scratch_size >> 12) * 1024)
        return pdirect_fail(d, PDIRECT_ERR_SHADER, "needs %u bytes of scratch per wave, the device has %u", s->program.scratch_bytes_per_wave, (d->scratch_size >> 12) * 1024);
    PdirectMem m;
    uint32_t bytes = s->program.code_size + s->program.const_size;
    PdirectResult e = pdirect_mem_alloc(d, PDIRECT_HEAP_LOW, bytes, PDIRECT_SH_CODE_ALIGN, &m);
    if (e) return e;
    memcpy(m.cpu, s->code, bytes);
    plat_flush_cpu(m.cpu, bytes);
    out->code = m.gpu, out->mem = m;
    return PDIRECT_OK;
}

typedef struct { uint8_t space; uint32_t reg, value; } Set;

static uint32_t pack(const Set *in, uint32_t n, uint32_t *w, uint32_t cap) {   // 0 if it does not fit
    static const uint8_t OP[] = {0, PKT_SET_CONTEXT_REG, PKT_SET_SH_REG, PKT_SET_UCONFIG_REG};
    Set s[160];
    if (n > sizeof s / sizeof *s) return 0;
    for (uint32_t i = 0; i < n; i++) {               // insertion sort: neighbours then share a packet
        uint32_t j = i;
        for (; j && (s[j - 1].space > in[i].space || (s[j - 1].space == in[i].space && s[j - 1].reg > in[i].reg)); j--) s[j] = s[j - 1];
        s[j] = in[i];
    }
    uint32_t at = 0;
    for (uint32_t i = 0, k; i < n; i += k) {
        for (k = 1; i + k < n && s[i + k].space == s[i].space && s[i + k].reg == s[i].reg + k; k++) {}
        if (at + 2 + k > cap) return 0;
        w[at++] = PKT3(OP[s[i].space], 1 + k), w[at++] = s[i].reg;
        for (uint32_t j = 0; j < k; j++) w[at++] = s[i + j].value;
    }
    return at;
}

// The registers and user SGPRs of one shader.
static PdirectResult add_shader(PdirectDevice *d, const PdirectShaderCode *c, PdirectStage stage, PdirectPipeline *out, Set *s, uint32_t *n) {
    if (c->info.reg_count > 48) return pdirect_fail(d, PDIRECT_ERR_SHADER, "%u registers", c->info.reg_count);
    for (uint32_t i = 0; i < c->info.reg_count; i++) {
        const PdirectShReg *r = &c->info.regs[i];
        uint32_t v = r->value;
        if (r->kind == PDIRECT_REGK_CODE_LO) v = lo32(c->code >> 8);
        else if (r->kind == PDIRECT_REGK_CODE_HI) v |= lo32(c->code >> 40) & r->mask;
        s[(*n)++] = (Set){r->space, r->offset, v};
    }
    uint32_t pushes = 0;
    for (uint32_t i = 0; i < c->info.user_sgpr_count; i++) {
        const PdirectShUserSgpr *u = &c->info.user_sgprs[i];
        if (u->kind == PDIRECT_US_PUSH_INLINE) {
            if (pushes == 8) return pdirect_fail(d, PDIRECT_ERR_SHADER, "push constants in more than 8 pieces");
            out->push[stage][pushes].from = (uint8_t)u->index, out->push[stage][pushes].first = u->first, out->push[stage][pushes++].count = u->count;
        } else if (u->kind == PDIRECT_US_SCRATCH_PTR) {                 // never changes, so it is part of the pipeline
            const uint64_t at = stage == PDIRECT_STAGE_CS ? d->scratch[1].gpu | 1ull << 63 : d->sync.gpu + SYNC_SCRATCH;
            const uint32_t reg = (stage == PDIRECT_STAGE_CS ? SH_COMPUTE_USER_DATA_0 : SH_SPI_SHADER_USER_DATA_PS_0) + u->first;
            s[(*n)++] = (Set){SPACE_SH, reg, lo32(at)}, s[(*n)++] = (Set){SPACE_SH, reg + 1, hi32(at)};
        }
        if (u->kind == PDIRECT_US_NGG_CULL && u->index == 1) out->cull_viewport = (uint8_t)(u->first + 1);
        if (u->index) continue;                                         // reached through pdirect_set_push, or viewport culling
        out->first[stage][u->kind] = u->first, out->dwords[stage][u->kind] = u->count;
    }
    return PDIRECT_OK;
}

PdirectResult pdirect_compute_pack(PdirectDevice *d, const PdirectShaderCode *cs, PdirectPipeline *out) {
    if (!cs || cs->info.header.hw_stage != PDIRECT_HW_CS || (cs->info.header.api_stage != PDIRECT_API_CS && cs->info.header.api_stage != PDIRECT_API_TASK))
        return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "a compute pipeline needs a compute or task shader");
    Set s[64];
    uint32_t n = 0;
    memset(out, 0, sizeof *out);
    PdirectResult r = add_shader(d, cs, PDIRECT_STAGE_CS, out, s, &n);
    if (r) return r;
    out->api_stage = (uint8_t)cs->info.header.api_stage, out->payload_bytes = cs->info.program.payload_bytes;
    out->dispatch = F_COMPUTE_DISPATCH_INITIATOR__COMPUTE_SHADER_EN(1) | F_COMPUTE_DISPATCH_INITIATOR__FORCE_START_AT_000(1) |
                    F_COMPUTE_DISPATCH_INITIATOR__ORDER_MODE(1) | F_COMPUTE_DISPATCH_INITIATOR__TUNNEL_ENABLE(1) | F_COMPUTE_DISPATCH_INITIATOR__CS_W32_EN(cs->info.header.wave_size == 32);
    out->count = pack(s, n, out->words, sizeof out->words / 4);
    return out->count ? PDIRECT_OK : pdirect_fail(d, PDIRECT_ERR_SHADER, "pipeline of %u registers does not fit", n);
}

// For which source values a blend factor makes its side vanish (SX_MRT0_BLEND_OPT; after Mesa's radv_pipeline_graphics.h):
// 0 always, 1 never, 2 colour 0, 3 colour 1, 4 alpha 0, 5 alpha 1, 7 unknown
static uint32_t matters(uint32_t f, int alpha) {
    static const uint8_t C[] = {0, 1, 2, 3, 4, 5, 7, 7, 7, 7, 6}, A[] = {0, 1, 4, 5, 4, 5, 7, 7, 7, 7, 1};
    return f < sizeof C ? (alpha ? A : C)[f] : 7;
}
// 1: the factor reads the target; 2: a second colour of the shader
static int blends(uint32_t f) { return f >= PDIRECT_BF_DST_ALPHA && f <= PDIRECT_BF_SRC_ALPHA_SATURATE ? 1 : f >= PDIRECT_BF_SRC1_COLOR && f <= PDIRECT_BF_INV_SRC1_ALPHA ? 2 : 0; }

PdirectResult pdirect_pipeline_pack(PdirectDevice *d, const PdirectPipelineDesc *desc, PdirectPipeline *out) {
    if (!desc->vs || !desc->ps || desc->vs->info.header.hw_stage != PDIRECT_HW_NGG || desc->ps->info.header.hw_stage != PDIRECT_HW_PS)
        return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "a pipeline needs an NGG shader and a pixel shader");
    if ((desc->depth_compare | desc->front.compare | desc->back.compare) > PDIRECT_CMP_ALWAYS || desc->topology > PDIRECT_RECTS ||
        (desc->color_targets > 8 && desc->color_targets != PDIRECT_NO_COLOR))
        return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "pipeline state");
    const int mesh = desc->vs->info.header.api_stage == PDIRECT_API_MESH;
    if (mesh && desc->topology > PDIRECT_LINES) return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "a mesh shader puts out triangles, lines or points");
    // The first mesh draw on the console hung. It had 64-thread waves and a wrong GE_CNTL; only the register was tried since.
    if (mesh && desc->vs->info.header.wave_size != 32) return pdirect_fail(d, PDIRECT_ERR_SHADER, "mesh shaders with 64-thread waves are not proven on this GPU");
    Set s[160];
    uint32_t n = 0;
    memset(out, 0, sizeof *out);
    out->api_stage = (uint8_t)desc->vs->info.header.api_stage, out->payload_bytes = desc->vs->info.program.payload_bytes;
    for (int st = 0; st < 2; st++) {
        PdirectResult r = add_shader(d, st ? desc->ps : desc->vs, st ? PDIRECT_STAGE_PS : PDIRECT_STAGE_VS, out, s, &n);
        if (r) return r;
    }
    uint32_t formats = 0, written = 0, wants_all = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (s[i].space != SPACE_CX) continue;
        if (s[i].reg == CX_DB_SHADER_CONTROL) {
            wants_all = s[i].value & F_DB_SHADER_CONTROL__EXEC_ON_NOOP(1);     // writes memory
            if (desc->rbplus) s[i].value &= ~F_DB_SHADER_CONTROL__DUAL_QUAD_DISABLE(1);
        } else if (s[i].reg == CX_SPI_SHADER_COL_FORMAT) formats = s[i].value;
        else if (s[i].reg == CX_CB_SHADER_MASK) written = s[i].value;
    }
    if (desc->rbplus && !formats && !wants_all) {                              // depth alone goes twice as fast only as if it were 32_R
        formats = 1;
        for (uint32_t i = 0; i < n; i++)
            if (s[i].space == SPACE_CX && s[i].reg == CX_SPI_SHADER_COL_FORMAT) s[i].value = 1;
    }
    out->rbplus = desc->rbplus != 0, out->exports = written ? 0 : formats;
    if (desc->rbplus) __atomic_store_n(&d->rbplus, 1, __ATOMIC_RELAXED);
    for (uint32_t i = 0; i < 8 && written; i++)                                // the register skips targets the shader leaves out
        if (written >> 4 * i & 15) out->exports |= (formats & 15) << 4 * i, formats >>= 4;
    // Late allocation lets vertex waves start before there is room for their output. With scratch in both stages that can lock
    // up the GPU: vertex waves hold all the scratch and wait for pixel waves that need some (Mesa: ac_compute_late_alloc). The
    // other two values keep vertex waves off compute units 2 and 3, which late allocation needs on GFX10.1.
    const int late = !desc->vs->info.program.scratch_bytes_per_wave;
    s[n++] = (Set){SPACE_SH, SH_SPI_SHADER_PGM_RSRC4_GS, F_SPI_SHADER_PGM_RSRC4_GS__CU_EN(0xffff) | F_SPI_SHADER_PGM_RSRC4_GS__SPI_SHADER_LATE_ALLOC_GS(late ? 36 : 0)};
    s[n++] = (Set){SPACE_SH, SH_SPI_SHADER_PGM_RSRC3_GS, F_SPI_SHADER_PGM_RSRC3_GS__CU_EN(late ? 0xfff3 : 0xffff) | F_SPI_SHADER_PGM_RSRC3_GS__WAVE_LIMIT(63)};
    // Each pixel input reads the parameter the vertex stage exported for the same location.
    const PdirectShader *vs = &desc->vs->info, *ps = &desc->ps->info;
    for (uint32_t i = 0; i < ps->varying_count; i++) {
        const PdirectShVarying *in = &ps->varyings[i], *from = NULL;
        for (uint32_t j = 0; j < vs->varying_count; j++)
            if (vs->varyings[j].location == in->location) from = &vs->varyings[j];
        if ((in->flags | (from ? from->flags : 0)) & PDIRECT_VARF_PER_PRIMITIVE)
            return pdirect_fail(d, PDIRECT_ERR_SHADER, "per-primitive inputs read 0 on this GPU");
        uint32_t v = from ? F_SPI_PS_INPUT_CNTL_0__OFFSET(from->slot)
                          : F_SPI_PS_INPUT_CNTL_0__OFFSET(0x20) | F_SPI_PS_INPUT_CNTL_0__DEFAULT_VAL(in->default_bits);
        if (in->flags & PDIRECT_VARF_FLAT) v |= F_SPI_PS_INPUT_CNTL_0__FLAT_SHADE(1);
        if (in->flags & PDIRECT_VARF_FP16) v |= F_SPI_PS_INPUT_CNTL_0__FP16_INTERP_MODE(1) | F_SPI_PS_INPUT_CNTL_0__ATTR0_VALID(1);
        s[n++] = (Set){SPACE_CX, CX_SPI_PS_INPUT_CNTL_0 + in->slot, v};
    }
    uint32_t depth = F_DB_DEPTH_CONTROL__Z_ENABLE(desc->depth_test) | F_DB_DEPTH_CONTROL__Z_WRITE_ENABLE(desc->depth_test && desc->depth_write) |
                     F_DB_DEPTH_CONTROL__ZFUNC(desc->depth_test ? desc->depth_compare : 0);
    if (desc->stencil_test)
        depth |= F_DB_DEPTH_CONTROL__STENCIL_ENABLE(1) | F_DB_DEPTH_CONTROL__BACKFACE_ENABLE(1) |
                 F_DB_DEPTH_CONTROL__STENCILFUNC(desc->front.compare) | F_DB_DEPTH_CONTROL__STENCILFUNC_BF(desc->back.compare);
    const PdirectStencilFace *sf = &desc->front, *sb = &desc->back;
    uint32_t stencil = F_DB_STENCIL_CONTROL__STENCILFAIL(sf->fail) | F_DB_STENCIL_CONTROL__STENCILZPASS(sf->pass) |
                       F_DB_STENCIL_CONTROL__STENCILZFAIL(sf->depth_fail) | F_DB_STENCIL_CONTROL__STENCILFAIL_BF(sb->fail) |
                       F_DB_STENCIL_CONTROL__STENCILZPASS_BF(sb->pass) | F_DB_STENCIL_CONTROL__STENCILZFAIL_BF(sb->depth_fail);
    const int triangles = desc->topology == PDIRECT_TRIANGLES || desc->topology == PDIRECT_TRIANGLE_STRIP || desc->topology == PDIRECT_TRIANGLE_FAN;
    out->cull = (uint8_t)((desc->cull_front ? 1 : 0) | (desc->cull_back ? 2 : 0) | (desc->front_cw ? 4 : 0) | (triangles ? 8 : 0));
    uint32_t cull = F_PA_SU_SC_MODE_CNTL__CULL_FRONT(desc->cull_front) | F_PA_SU_SC_MODE_CNTL__CULL_BACK(desc->cull_back) |
                    F_PA_SU_SC_MODE_CNTL__FACE(desc->front_cw) | F_PA_SU_SC_MODE_CNTL__POLYMODE_FRONT_PTYPE(2) |
                    F_PA_SU_SC_MODE_CNTL__POLYMODE_BACK_PTYPE(2) | F_PA_SU_SC_MODE_CNTL__POLY_OFFSET_FRONT_ENABLE(desc->depth_bias) |
                    F_PA_SU_SC_MODE_CNTL__POLY_OFFSET_BACK_ENABLE(desc->depth_bias) | F_PA_SU_SC_MODE_CNTL__POLY_OFFSET_PARA_ENABLE(desc->depth_bias) |
                    F_PA_SU_SC_MODE_CNTL__PROVOKING_VTX_LAST(desc->flat_last);
    const uint32_t rop3 = desc->rop3 || desc->rop3_on ? desc->rop3 : 0xcc;
    uint32_t targets = desc->color_targets == PDIRECT_NO_COLOR ? 0 : desc->color_targets ? desc->color_targets : 1, mask = 0;
    for (uint32_t i = 0; i < targets; i++) {
        const PdirectBlend *b = &desc->blend[i];
        // Minimum and maximum take no factors; the hardware would apply them.
        const int one = b->op == PDIRECT_BO_MIN || b->op == PDIRECT_BO_MAX, one_a = b->op_alpha == PDIRECT_BO_MIN || b->op_alpha == PDIRECT_BO_MAX;
        const uint32_t src = one ? PDIRECT_BF_ONE : b->src, dst = one ? PDIRECT_BF_ONE : b->dst, src_a = one_a ? PDIRECT_BF_ONE : b->src_alpha, dst_a = one_a ? PDIRECT_BF_ONE : b->dst_alpha;
        const int own_alpha = src != src_a || dst != dst_a || b->op != b->op_alpha;
        if (src > 20 || dst > 20 || src_a > 20 || dst_a > 20 || b->op > 4 || b->op_alpha > 4) return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "blend state");
        if (blends(src) == 2 || blends(dst) == 2 || blends(src_a) == 2 || blends(dst_a) == 2) return pdirect_fail(d, PDIRECT_ERR_ARGUMENT, "a second source colour is not supported yet");
        const int on = b->enable && rop3 == 0xcc;
        uint32_t v = !on ? 0 : F_CB_BLEND0_CONTROL__ENABLE(1) | F_CB_BLEND0_CONTROL__COLOR_SRCBLEND(src) |
                     F_CB_BLEND0_CONTROL__COLOR_DESTBLEND(dst) | F_CB_BLEND0_CONTROL__COLOR_COMB_FCN(b->op) |
                     (own_alpha ? F_CB_BLEND0_CONTROL__SEPARATE_ALPHA_BLEND(1) | F_CB_BLEND0_CONTROL__ALPHA_SRCBLEND(src_a) |
                      F_CB_BLEND0_CONTROL__ALPHA_DESTBLEND(dst_a) | F_CB_BLEND0_CONTROL__ALPHA_COMB_FCN(b->op_alpha) : 0);
        s[n++] = (Set){SPACE_CX, CX_CB_BLEND0_CONTROL + i, v};
        // The shader export unit must be told the same (RB+): it drops what it thinks will not matter, and blending with it.
        s[n++] = (Set){SPACE_CX, CX_SX_MRT0_BLEND_OPT + i, !on ? 0x06000600 :
                       F_SX_MRT0_BLEND_OPT__COLOR_SRC_OPT(matters(src, 0)) | F_SX_MRT0_BLEND_OPT__COLOR_DST_OPT(blends(src) ? 7 : src == PDIRECT_BF_SRC_ALPHA_SATURATE &&
                           (dst == PDIRECT_BF_ZERO || dst == PDIRECT_BF_SRC_ALPHA || dst == PDIRECT_BF_SRC_ALPHA_SATURATE) ? 6 : matters(dst, 0)) |
                       F_SX_MRT0_BLEND_OPT__COLOR_COMB_FCN(b->op + 1u) | F_SX_MRT0_BLEND_OPT__ALPHA_SRC_OPT(matters(src_a, 1)) |
                       F_SX_MRT0_BLEND_OPT__ALPHA_DST_OPT(blends(src_a) ? 7 : matters(dst_a, 1)) | F_SX_MRT0_BLEND_OPT__ALPHA_COMB_FCN(b->op_alpha + 1u)};
        mask |= (~b->no_write & 15u) << 4 * i;
    }
    out->color_mask = mask;
    // A mesh group is one point to the geometry engine, which starts its threads without a vertex shader (fast launch).
    uint32_t samples = 0xffffu & ~desc->hidden_samples;
    static const uint8_t TOPOLOGY[] = {4, 1, 2, 3, 6, 5, 17}, OUT[] = {2, 0, 1, 1, 2, 2, 3};
    const Set state[] = {
        {SPACE_CX, CX_DB_DEPTH_CONTROL, depth}, {SPACE_CX, CX_PA_SU_SC_MODE_CNTL, cull},
        {SPACE_CX, CX_DB_STENCIL_CONTROL, stencil},
        {SPACE_CX, CX_CB_COLOR_CONTROL, F_CB_COLOR_CONTROL__MODE(!!mask) | F_CB_COLOR_CONTROL__ROP3(rop3) |
         F_CB_COLOR_CONTROL__DISABLE_DUAL_QUAD(rop3 != 0xcc)},
        {SPACE_CX, CX_CB_TARGET_MASK, mask}, {SPACE_CX, CX_PA_CL_CLIP_CNTL, 0x01000000 | F_PA_CL_CLIP_CNTL__DX_CLIP_SPACE_DEF(!desc->depth_minus_w) | F_PA_CL_CLIP_CNTL__ZCLIP_NEAR_DISABLE(desc->depth_clamp) |
         F_PA_CL_CLIP_CNTL__ZCLIP_FAR_DISABLE(desc->depth_clamp)},
        {SPACE_CX, CX_DB_ALPHA_TO_MASK, 0x18700u | !!desc->alpha_to_coverage},
        {SPACE_CX, CX_PA_SC_AA_MASK_X0Y0_X1Y0, samples | samples << 16}, {SPACE_CX, CX_PA_SC_AA_MASK_X0Y1_X1Y1, samples | samples << 16},
        {SPACE_CX, CX_VGT_GS_OUT_PRIM_TYPE, OUT[desc->topology]}, {SPACE_UC, UC_VGT_PRIMITIVE_TYPE, TOPOLOGY[mesh ? PDIRECT_POINTS : desc->topology]},
        {SPACE_UC, UC_GE_MULTI_PRIM_IB_RESET_EN, !!desc->restart},
    };
    memcpy(s + n, state, sizeof state);
    n += sizeof state / sizeof *state;
    out->count = pack(s, n, out->words, sizeof out->words / 4);
    return out->count ? PDIRECT_OK : pdirect_fail(d, PDIRECT_ERR_SHADER, "pipeline of %u registers does not fit", n);
}

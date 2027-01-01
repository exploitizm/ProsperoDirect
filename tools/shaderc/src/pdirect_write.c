// Turns a compiled RADV binary into an .agcsh file: registers, user SGPRs, resources, varyings, code.
// Register values follow radv_precompute_registers_hw_{ngg,ms,fs,cs} and radv_emit_* of Mesa 26.3.3 (MIT), reduced to
// this GPU.
#include "pdirect_cc.h"
#include "ac_shader_util.h"
#include "regs.h"

#define CX 1
#define SH 2
#define UC 3

typedef struct {
    PdirectShReg reg[64];
    PdirectShUserSgpr user[32];
    PdirectShResource res[MAX_BINDS];
    PdirectShVarying var[32];
    PdirectShVertexInput in[32];
    uint32_t regs, users, ress, vars, ins;
} Tables;

static void set(Tables *t, uint8_t space, uint32_t offset, uint32_t value) {
    t->reg[t->regs++] = (PdirectShReg){.space = space, .kind = PDIRECT_REGK_LITERAL, .offset = offset, .value = value, .mask = ~0u};
}

static void code_address(Tables *t, uint32_t lo) {
    t->reg[t->regs++] = (PdirectShReg){.space = SH, .kind = PDIRECT_REGK_CODE_LO, .offset = lo, .mask = ~0u};
    t->reg[t->regs++] = (PdirectShReg){.space = SH, .kind = PDIRECT_REGK_CODE_HI, .offset = lo + 1, .mask = 0xff};
}

static int reg_order(const void *a, const void *b) {
    const PdirectShReg *x = a, *y = b;
    return x->space != y->space ? (int)x->space - y->space : (int)x->offset - (int)y->offset;
}

static void user(Tables *t, uint32_t kind, uint32_t index, uint32_t first, uint32_t count) {
    if (t->users < 32) t->user[t->users++] = (PdirectShUserSgpr){.kind = kind, .index = index, .first = first, .count = count};
}

static bool user_sgprs(Tables *t, Job *job, const struct radv_shader_info *info, const struct radv_shader_args *args, uint32_t scratch) {
    const struct radv_userdata_locations *l = &args->user_sgprs_locs;
    static const uint8_t SET_KIND[] = {PDIRECT_US_TABLE_CONST, PDIRECT_US_TABLE_RES, PDIRECT_US_HEAP_TEX, PDIRECT_US_HEAP_SAMP};
    for (uint32_t i = 0; i < SET_COUNT_; i++)
        if (l->descriptor_sets_enabled & 1u << i) user(t, SET_KIND[i], 0, l->descriptor_sets[i].sgpr_idx, 1);
    for (uint32_t i = 0; i < AC_UD_MAX_UD; i++) {
        const struct radv_userdata_info *u = &l->shader_data[i];
        if (u->sgpr_idx < 0) continue;
        const uint32_t at = u->sgpr_idx, n = u->num_sgprs;
        const bool cs = info->stage == MESA_SHADER_COMPUTE || info->stage == MESA_SHADER_TASK, vs = info->stage == MESA_SHADER_VERTEX;
        if (i == AC_UD_SCRATCH_RING_OFFSETS) {
            // NGG gets it in s0-s1 from SPI_SHADER_USER_DATA_ADDR_LO/HI_GS, which is no user SGPR.
            if (scratch && !info->is_ngg) user(t, PDIRECT_US_SCRATCH_PTR, 0, at, n);
        } else if (i == AC_UD_PUSH_CONSTANTS) {
            user(t, PDIRECT_US_PUSH_PTR, 0, at, n);
        } else if (i == AC_UD_INLINE_PUSH_CONSTANTS) {
            uint64_t mask = args->ac.inline_push_const_mask;
            uint32_t sgpr = at;
            while (mask) {
                int first, count;
                u_bit_scan_consecutive_range64(&mask, &first, &count);
                user(t, PDIRECT_US_PUSH_INLINE, first, sgpr, count);
                sgpr += count;
            }
        } else if (i == AC_UD_NGG_LDS_LAYOUT) {
            user(t, PDIRECT_US_NGG_LDS_LAYOUT, 0, at, n);
        } else if (i == AC_UD_NGGC_SETTINGS || i == AC_UD_NGGC_VIEWPORT) {
            user(t, PDIRECT_US_NGG_CULL, i == AC_UD_NGGC_VIEWPORT, at, n);
        } else if (i == AC_UD_TASK_RING_ENTRY) {
            user(t, PDIRECT_US_TASK_RING_ENTRY, 0, at, n);
        } else if (cs && i == AC_UD_CS_TASK_RING_OFFSETS) {
            user(t, PDIRECT_US_TASK_RINGS, 0, at, n);
        } else if (cs && i == AC_UD_CS_GRID_SIZE) {
            user(t, PDIRECT_US_GROUP_COUNT, 0, at, n);
        } else if (cs && i == AC_UD_CS_TASK_DRAW_ID) {
            user(t, PDIRECT_US_DRAW_ID, 0, at, n);
        } else if (vs && i == AC_UD_VS_VERTEX_BUFFERS) {
            user(t, PDIRECT_US_TABLE_VERTEX, 0, at, n);
        } else if (vs && i == AC_UD_VS_BASE_VERTEX_START_INSTANCE) {
            uint32_t k = at;
            user(t, PDIRECT_US_BASE_VERTEX, 0, k++, 1);
            if (info->vs.needs_draw_id) user(t, PDIRECT_US_DRAW_ID, 0, k++, 1);
            if (info->vs.needs_base_instance) user(t, PDIRECT_US_START_INSTANCE, 0, k++, 1);
            if (k != at + n) return snprintf(job->error, sizeof job->error, "vertex user data: %u registers, not %u", k - at, n), false;
        } else if (info->stage == MESA_SHADER_MESH && i == AC_UD_VS_BASE_VERTEX_START_INSTANCE) {
            uint32_t k = at;                                    // the group count, then the draw's number
            if (info->cs.uses_grid_size) user(t, PDIRECT_US_GROUP_COUNT, 0, k, 3), k += 3;
            if (info->vs.needs_draw_id) user(t, PDIRECT_US_DRAW_ID, 0, k++, 1);
            if (k != at + n) return snprintf(job->error, sizeof job->error, "mesh user data: %u registers, not %u", k - at, n), false;
        } else {
            return snprintf(job->error, sizeof job->error, "user data %u is not supported", i), false;
        }
    }
    return true;
}

static void ngg(Tables *t, const struct radv_shader_info *i, const struct ac_shader_config *c) {
    const struct radv_vs_output_info *o = &i->outinfo;
    const struct gfx10_ngg_info *g = &i->ngg_info;
    const bool mesh = i->stage == MESA_SHADER_MESH;
    code_address(t, SH_SPI_SHADER_PGM_LO_ES);
    set(t, SH, SH_SPI_SHADER_PGM_RSRC1_GS, c->rsrc1);
    set(t, SH, SH_SPI_SHADER_PGM_RSRC2_GS, c->rsrc2);
    set(t, CX, CX_SPI_VS_OUT_CONFIG, F_SPI_VS_OUT_CONFIG__VS_EXPORT_COUNT(MAX2(o->param_exports, 1) - 1) |
        F_SPI_VS_OUT_CONFIG__PRIM_EXPORT_COUNT(o->prim_param_exports) |
        F_SPI_VS_OUT_CONFIG__NO_PC_EXPORT(!o->param_exports && !o->prim_param_exports));
    const bool two = o->writes_layer_per_primitive || o->writes_viewport_index_per_primitive;
    set(t, CX, CX_SPI_SHADER_IDX_FORMAT, two ? 2 : 1);
    const uint32_t clip = util_bitcount(o->clip_dist_mask), cull = i->has_ngg_culling ? 0 : util_bitcount(o->cull_dist_mask);
    const uint32_t clip_mask = BITFIELD_MASK(clip), all = BITFIELD_MASK(clip + cull);
    const bool misc = o->writes_pointsize || o->writes_layer || o->writes_viewport_index;
    const uint32_t pos = 1 + misc + !!(all & 0x0f) + !!(all & 0xf0);
    set(t, CX, CX_SPI_SHADER_POS_FORMAT, 0x4444 & ((1u << 4 * pos) - 1));           // 4 components each
    set(t, CX, CX_PA_CL_VS_OUT_CNTL, F_PA_CL_VS_OUT_CNTL__USE_VTX_POINT_SIZE(o->writes_pointsize) |
        F_PA_CL_VS_OUT_CNTL__USE_VTX_RENDER_TARGET_INDX(o->writes_layer) |
        F_PA_CL_VS_OUT_CNTL__USE_VTX_VIEWPORT_INDX(o->writes_viewport_index) |
        F_PA_CL_VS_OUT_CNTL__VS_OUT_MISC_VEC_ENA(misc) | F_PA_CL_VS_OUT_CNTL__VS_OUT_MISC_SIDE_BUS_ENA(misc || pos > 1) |
        F_PA_CL_VS_OUT_CNTL__VS_OUT_CCDIST0_VEC_ENA(!!(all & 0x0f)) | F_PA_CL_VS_OUT_CNTL__VS_OUT_CCDIST1_VEC_ENA(!!(all & 0xf0)) |
        (all & ~clip_mask) << 8 | clip_mask << 8 | clip_mask);
    set(t, CX, CX_VGT_PRIMITIVEID_EN, F_VGT_PRIMITIVEID_EN__NGG_DISABLE_PROVOK_REUSE(i->stage == MESA_SHADER_VERTEX && o->export_prim_id));
    set(t, CX, CX_VGT_ESGS_RING_ITEMSIZE, 1);
    set(t, CX, CX_GE_MAX_OUTPUT_PER_SUBGROUP, g->max_out_verts);
    set(t, CX, CX_GE_NGG_SUBGRP_CNTL, F_GE_NGG_SUBGRP_CNTL__PRIM_AMP_FACTOR(g->prim_amp_factor));
    set(t, CX, CX_VGT_GS_MAX_VERT_OUT, mesh ? i->workgroup_size : i->gs.vertices_out);
    set(t, CX, CX_VGT_GS_ONCHIP_CNTL, F_VGT_GS_ONCHIP_CNTL__ES_VERTS_PER_SUBGRP(g->hw_max_esverts) |
        F_VGT_GS_ONCHIP_CNTL__GS_PRIMS_PER_SUBGRP(g->max_gsprims) | F_VGT_GS_ONCHIP_CNTL__GS_INST_PRIMS_IN_SUBGRP(g->max_gsprims));
    set(t, CX, CX_VGT_GS_INSTANCE_CNT, F_VGT_GS_INSTANCE_CNT__CNT(1) |
        F_VGT_GS_INSTANCE_CNT__EN_MAX_VERT_OUT_PER_GS_INSTANCE(g->max_vert_out_per_gs_instance));
    set(t, CX, CX_VGT_SHADER_STAGES_EN, F_VGT_SHADER_STAGES_EN__ES_EN(mesh ? 0 : 2) | F_VGT_SHADER_STAGES_EN__GS_EN(mesh) |
        F_VGT_SHADER_STAGES_EN__GS_FAST_LAUNCH(mesh) | F_VGT_SHADER_STAGES_EN__PRIMGEN_EN(1) |
        F_VGT_SHADER_STAGES_EN__NGG_WAVE_ID_EN(i->ngg_wave_id_en) | F_VGT_SHADER_STAGES_EN__PRIMGEN_PASSTHRU_EN(i->is_ngg_passthrough) |
        F_VGT_SHADER_STAGES_EN__MAX_PRIMGRP_IN_WAVE(2) | F_VGT_SHADER_STAGES_EN__GS_W32_EN(i->wave_size == 32) |
        F_VGT_SHADER_STAGES_EN__VS_W32_EN(i->wave_size == 32));
    // Vertices - 5: the GFX10.1 work-around for fully culled subgroups. Not for mesh shaders: a group there is one vertex, and
    // with 0 in this field the console hung (30/12/2026).
    const uint32_t verts = g->hw_max_esverts == 256 || mesh ? g->hw_max_esverts : g->hw_max_esverts > 5 ? g->hw_max_esverts - 5 : 0;
    set(t, UC, UC_GE_CNTL, F_GE_CNTL__PRIM_GRP_SIZE(g->max_gsprims) | F_GE_CNTL__VERT_GRP_SIZE(verts));
    uint32_t lines = 1024 / 4;                                                      // a quarter of the parameter cache
    if (i->has_ngg_culling) lines *= o->param_exports > 4 ? 4 : o->param_exports > 2 ? 3 : 2;
    if (c->scratch_bytes_per_wave) lines = 0;                                       // no late allocation then, see pdirect_pipeline_pack
    set(t, UC, UC_GE_PC_ALLOC, F_GE_PC_ALLOC__OVERSUB_EN(lines != 0) | F_GE_PC_ALLOC__NUM_PC_LINES(lines - 1));
    static const struct { uint8_t slot, location; } BUILTIN[] = {
        {VARYING_SLOT_PRIMITIVE_ID, PDIRECT_VAR_PRIMITIVE_ID}, {VARYING_SLOT_LAYER, PDIRECT_VAR_LAYER}, {VARYING_SLOT_VIEWPORT, PDIRECT_VAR_VIEWPORT},
        {VARYING_SLOT_CLIP_DIST0, PDIRECT_VAR_CLIP_DIST0}, {VARYING_SLOT_CLIP_DIST1, PDIRECT_VAR_CLIP_DIST1}};
    for (uint32_t v = 0; v < 32 + ARRAY_SIZE(BUILTIN); v++) {
        const uint32_t at = o->vs_output_param_offset[v < 32 ? VARYING_SLOT_VAR0 + v : BUILTIN[v - 32].slot];
        if (at >= 32) continue;
        t->var[t->vars++] = (PdirectShVarying){.location = v < 32 ? v : BUILTIN[v - 32].location, .slot = at, .components = 15,
                                               .flags = at >= o->param_exports ? PDIRECT_VARF_PER_PRIMITIVE : 0};
    }
}

static uint32_t compact(uint32_t col) {                     // the register lists only targets that are written
    uint32_t out = 0, n = 0;
    for (; col; col >>= 4)
        if (col & 15) out |= (col & 15) << 4 * n++;
    return out;
}

static bool ps(Tables *t, Job *job, const struct radv_shader_info *i, const struct ac_shader_config *c) {
    code_address(t, SH_SPI_SHADER_PGM_LO_PS);
    set(t, SH, SH_SPI_SHADER_PGM_RSRC1_PS, c->rsrc1);
    set(t, SH, SH_SPI_SHADER_PGM_RSRC2_PS, c->rsrc2);
    const uint32_t conservative = i->ps.depth_layout == FRAG_DEPTH_LAYOUT_GREATER ? 2 : i->ps.depth_layout == FRAG_DEPTH_LAYOUT_LESS ? 1 : 0;
    set(t, CX, CX_DB_SHADER_CONTROL, F_DB_SHADER_CONTROL__Z_EXPORT_ENABLE(i->ps.writes_z) |
        F_DB_SHADER_CONTROL__STENCIL_TEST_VAL_EXPORT_ENABLE(i->ps.writes_stencil) | F_DB_SHADER_CONTROL__MASK_EXPORT_ENABLE(i->ps.writes_sample_mask) |
        F_DB_SHADER_CONTROL__KILL_ENABLE(i->ps.can_discard) | F_DB_SHADER_CONTROL__CONSERVATIVE_Z_EXPORT(conservative) |
        F_DB_SHADER_CONTROL__Z_ORDER(i->ps.early_fragment_test || !i->ps.writes_memory ? 1 : 0) |
        F_DB_SHADER_CONTROL__DEPTH_BEFORE_SHADER(i->ps.early_fragment_test) |
        F_DB_SHADER_CONTROL__PRE_SHADER_DEPTH_COVERAGE_ENABLE(i->ps.post_depth_coverage) |
        F_DB_SHADER_CONTROL__EXEC_ON_HIER_FAIL(i->ps.writes_memory) | F_DB_SHADER_CONTROL__EXEC_ON_NOOP(i->ps.writes_memory) |
        F_DB_SHADER_CONTROL__DUAL_QUAD_DISABLE(1) | F_DB_SHADER_CONTROL__PRIMITIVE_ORDERED_PIXEL_SHADER(i->ps.pops));
    set(t, CX, CX_SPI_PS_INPUT_ENA, c->spi_ps_input_ena);
    set(t, CX, CX_SPI_PS_INPUT_ADDR, c->spi_ps_input_addr);
    set(t, CX, CX_SPI_BARYC_CNTL, F_SPI_BARYC_CNTL__POS_FLOAT_LOCATION(i->ps.uses_sample_shading ? 2 : 0));
    set(t, CX, CX_SPI_PS_IN_CONTROL, F_SPI_PS_IN_CONTROL__NUM_INTERP(i->ps.num_inputs) | F_SPI_PS_IN_CONTROL__PS_W32_EN(i->wave_size == 32));
    set(t, CX, CX_SPI_SHADER_Z_FORMAT, ac_get_spi_shader_z_format(i->ps.writes_z, i->ps.writes_stencil, i->ps.writes_sample_mask,
                                                                  i->ps.writes_mrt0_alpha_to_mrtz));
    // Without any export the hardware still wants one target's format, or it drops kills and memory writes.
    uint32_t col = i->ps.spi_shader_col_format, mask = i->ps.cb_shader_mask;
    if (!col && !radv_ps_writes_mrtz(i) && (i->ps.can_discard || i->ps.writes_memory)) col = 1;
    set(t, CX, CX_SPI_SHADER_COL_FORMAT, compact(col));
    set(t, CX, CX_CB_SHADER_MASK, mask);
    set(t, CX, CX_PA_SC_SHADER_CONTROL, F_PA_SC_SHADER_CONTROL__LOAD_COLLISION_WAVEID(i->ps.pops));

    // The input order of radv_emit_ps_inputs.
    if (i->ps.explicit_shaded_mask | i->ps.explicit_strict_shaded_mask | i->ps.input_per_primitive_mask)
        return snprintf(job->error, sizeof job->error, "per-vertex or per-primitive pixel inputs"), false;
    uint32_t n = 0;
#define IN(loc, f) t->var[t->vars++] = (PdirectShVarying){.location = (loc), .slot = n++, .components = 15, .flags = (f)}
    if (i->ps.has_pcoord) IN(PDIRECT_VAR_POINT_COORD, 0);
    if (i->ps.input_clips_culls_mask & 0x0f) IN(PDIRECT_VAR_CLIP_DIST0, 0);
    if (i->ps.input_clips_culls_mask & 0xf0) IN(PDIRECT_VAR_CLIP_DIST1, 0);
    u_foreach_bit (v, i->ps.input_mask) {
        const uint32_t bit = 1u << n;
        IN(v, i->ps.float16_shaded_mask & bit ? PDIRECT_VARF_FP16 : i->ps.float32_shaded_mask & bit ? 0 : PDIRECT_VARF_FLAT);
        if (i->ps.float16_hi_shaded_mask & bit) return snprintf(job->error, sizeof job->error, "packed 16-bit inputs"), false;
    }
    if (i->ps.viewport_index_input) IN(PDIRECT_VAR_VIEWPORT, PDIRECT_VARF_FLAT);
    if (i->ps.prim_id_input) IN(PDIRECT_VAR_PRIMITIVE_ID, PDIRECT_VARF_FLAT);
#undef IN
    if (n != i->ps.num_inputs) return snprintf(job->error, sizeof job->error, "%u pixel inputs, %u expected", n, i->ps.num_inputs), false;
    return true;
}

static void cs(Tables *t, const struct radv_shader_info *i, const struct ac_shader_config *c) {
    code_address(t, SH_COMPUTE_PGM_LO);
    set(t, SH, SH_COMPUTE_PGM_RSRC1, c->rsrc1);
    set(t, SH, SH_COMPUTE_PGM_RSRC2, c->rsrc2);
    set(t, SH, SH_COMPUTE_PGM_RSRC3, c->rsrc3);
    set(t, SH, SH_COMPUTE_NUM_THREAD_X, i->cs.block_size[0]);
    set(t, SH, SH_COMPUTE_NUM_THREAD_Y, i->cs.block_size[1]);
    set(t, SH, SH_COMPUTE_NUM_THREAD_Z, i->cs.block_size[2]);
    const uint32_t threads = i->cs.block_size[0] * i->cs.block_size[1] * i->cs.block_size[2];
    // As ac_get_compute_resource_limits for 18 compute units a shader engine: spread groups of one wave evenly, two to a unit.
    const uint32_t waves = DIV_ROUND_UP(threads, i->wave_size);
    set(t, SH, SH_COMPUTE_RESOURCE_LIMITS, F_COMPUTE_RESOURCE_LIMITS__SIMD_DEST_CNTL(waves % 4 == 0) |
        F_COMPUTE_RESOURCE_LIMITS__FORCE_SIMD_DIST(waves == 1) | F_COMPUTE_RESOURCE_LIMITS__CU_GROUP_COUNT(waves == 1));
}

void *pdirect_write(Job *job, const struct radv_compiler_info *ci, const struct radv_shader_stage *stage,
                    const struct radv_shader_binary *bin, const VsInput inputs[32], const uint8_t source_hash[32],
                    const uint8_t options_hash[32], uint32_t *size) {
    const struct radv_shader_info *info = &bin->info;
    const struct ac_shader_config *c = &bin->config;
    const struct radv_shader_binary_legacy *b = (const void *)bin;
    static const uint8_t API[] = {[MESA_SHADER_VERTEX] = PDIRECT_API_VS, [MESA_SHADER_FRAGMENT] = PDIRECT_API_FS, [MESA_SHADER_COMPUTE] = PDIRECT_API_CS,
                                  [MESA_SHADER_TASK] = PDIRECT_API_TASK, [MESA_SHADER_MESH] = PDIRECT_API_MESH};
    Tables t = {0};
    uint8_t hw;
    uint16_t user_reg;
    if (info->is_ngg) ngg(&t, info, c), hw = PDIRECT_HW_NGG, user_reg = SH_SPI_SHADER_USER_DATA_GS_0;
    else if (info->stage == MESA_SHADER_FRAGMENT) {
        if (!ps(&t, job, info, c)) return NULL;
        hw = PDIRECT_HW_PS, user_reg = SH_SPI_SHADER_USER_DATA_PS_0;
    } else cs(&t, info, c), hw = PDIRECT_HW_CS, user_reg = SH_COMPUTE_USER_DATA_0;
    qsort(t.reg, t.regs, sizeof *t.reg, reg_order);
    if (!user_sgprs(&t, job, info, &stage->args, c->scratch_bytes_per_wave)) return NULL;

    // Resources the code still reaches: those whose table pointers it takes.
    const uint32_t sets = stage->args.user_sgprs_locs.descriptor_sets_enabled;
    for (uint32_t i = 0; i < job->bind_count; i++) {
        const Bind *d = &job->bind[i];
        const bool samp = d->kind == PDIRECT_RES_SAMPLER || d->kind == PDIRECT_RES_TEXTURE_SAMPLER, tex = d->kind != PDIRECT_RES_SAMPLER;
        const uint32_t need = d->mode == PDIRECT_BIND_CONST_TABLE ? 1u << SET_CONST : d->mode == PDIRECT_BIND_RES_TABLE ? 1u << SET_RES :
                              (tex ? 1u << SET_HEAP_TEX : 0) | (samp ? 1u << SET_HEAP_SAMP : 0);
        if (!d->kind || (d->mode != PDIRECT_BIND_HEAP && (sets & need) != need) || !(sets & need)) continue;
        const bool heap = d->mode == PDIRECT_BIND_HEAP;
        PdirectShResource r = {.binding = d->binding, .set = d->set, .kind = d->kind, .mode = d->mode, .count = d->count, .flags = d->flags,
                               .offset = d->mode == PDIRECT_BIND_CONST_TABLE ? d->slot * 16 : d->offset, .handle_slot = heap ? d->slot : 0};
        // A lookup without its sampler (texelFetch) needs only the texture heap.
        if (heap && r.kind == PDIRECT_RES_TEXTURE_SAMPLER && !(sets & 1u << SET_HEAP_SAMP)) r.kind = PDIRECT_RES_TEXTURE;
        t.res[t.ress++] = r;
    }
    for (uint32_t i = 0; i < 32; i++)
        if (info->stage == MESA_SHADER_VERTEX && info->vs.vb_desc_usage_mask >> i & 1)
            t.in[t.ins++] = (PdirectShVertexInput){.location = i, .components = inputs[i].mask ? inputs[i].mask : 15, .base_type = inputs[i].base};

    const uint8_t *code = b->data + b->stats_size;
    const uint32_t exec = b->exec_size, total = b->code_size;
    const uint32_t padded = align(total + 48 * 4, 64);                              // the fetch unit reads ahead
    const bool groups = hw == PDIRECT_HW_CS || info->stage == MESA_SHADER_MESH;
    const PdirectShProgram program = {
        .code_size = exec, .const_size = padded - exec, .sgprs = MIN2(c->num_sgprs, 108), .vgprs = c->num_vgprs,
        .user_sgpr_count = stage->args.num_user_sgprs, .user_data_reg = user_reg, .lds_bytes = c->lds_size,
        .scratch_bytes_per_wave = c->scratch_bytes_per_wave,
        .workgroup = {groups ? info->cs.block_size[0] : 0, groups ? info->cs.block_size[1] : 0, groups ? info->cs.block_size[2] : 0},
        .payload_bytes = stage->nir->info.task_payload_size};
    const struct { uint32_t type, bytes; const void *data; } sec[] = {
        {PDIRECT_SEC_PROGRAM, sizeof program, &program}, {PDIRECT_SEC_REGS, t.regs * sizeof *t.reg, t.reg},
        {PDIRECT_SEC_USER_SGPRS, t.users * sizeof *t.user, t.user}, {PDIRECT_SEC_RESOURCES, t.ress * sizeof *t.res, t.res},
        {PDIRECT_SEC_VARYINGS, t.vars * sizeof *t.var, t.var}, {PDIRECT_SEC_VERTEX_INPUTS, t.ins * sizeof *t.in, t.in},
        {PDIRECT_SEC_COMPILER, strlen(pdirect_compiler_name) + 1, pdirect_compiler_name}, {PDIRECT_SEC_CODE, padded, NULL}};
    uint32_t count = 0, at = sizeof(PdirectShHeader);
    for (uint32_t i = 0; i < ARRAY_SIZE(sec); i++) count += !!sec[i].bytes;
    at += count * sizeof(PdirectShSection);
    uint8_t *file = calloc(1, at + padded + 8192 + sizeof t);
    PdirectShSection *table = (PdirectShSection *)(file + sizeof(PdirectShHeader));
    for (uint32_t i = 0; i < ARRAY_SIZE(sec); i++) {
        if (!sec[i].bytes) continue;
        at = align(at, sec[i].type == PDIRECT_SEC_CODE ? PDIRECT_SH_CODE_ALIGN : 4);
        *table++ = (PdirectShSection){.type = sec[i].type, .offset = at, .size = sec[i].bytes};
        if (sec[i].data) {
            memcpy(file + at, sec[i].data, sec[i].bytes);
        } else {
            memcpy(file + at, code, total);
            for (uint32_t w = total; w < padded; w += 4) memcpy(file + at + w, &(uint32_t){0xbf9f0000}, 4);    // s_code_end
        }
        at += sec[i].bytes;
    }
    PdirectShHeader h = {
        .magic = PDIRECT_SH_MAGIC, .major = PDIRECT_SH_MAJOR, .minor = PDIRECT_SH_MINOR, .file_size = at, .chip = PDIRECT_SH_CHIP_GFX1013,
        .isa_flags = PDIRECT_ISA_ALL, .address32_hi = ci->hw.address32_hi, .api_stage = API[info->stage], .hw_stage = hw,
        .wave_size = info->wave_size, .section_count = count};
    memcpy(h.source_hash, source_hash, 16);
    memcpy(&h.options_hash, options_hash, 8);
    memcpy(file, &h, sizeof h);
    h.crc32 = pdirect_sh_crc(file, at);
    memcpy(file, &h, sizeof h);
    job->code_bytes = exec, job->sgprs = program.sgprs, job->vgprs = program.vgprs, job->scratch = program.scratch_bytes_per_wave;
    job->lds = program.lds_bytes, job->file_bytes = at, job->culls = info->has_ngg_culling;
    *size = at;
    return file;
}

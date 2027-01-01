// State at the start of a part. A submission starts from reset state, so every register a draw depends on and that
// neither pdirect_set_targets nor a pipeline writes is written here.
//
// Values follow Mesa 26.3.3's RADV for gfx1013 (ac_cmdbuf.c gfx10_init_graphics_preamble_state, radv_queue.c
// radv_emit_graphics; MIT), read from its command stream on drm-shim. tests/host/test_core.c holds the comparison.
#include "core.h"

typedef struct { uint8_t op; uint16_t reg; uint32_t value; } Init;
#define C(r, v) {PKT_SET_CONTEXT_REG, CX_##r, v}
#define S(r, v) {PKT_SET_SH_REG, SH_##r, v}
#define U(r, v) {PKT_SET_UCONFIG_REG, UC_##r, v}
static const Init INIT[] = {   // sorted by space and register: neighbours share a packet
    S(SPI_SHADER_PGM_RSRC4_PS, 0xffff), S(SPI_SHADER_PGM_RSRC3_PS, 0x3fffff), S(SPI_SHADER_REQ_CTRL_PS, 7),
    S(SPI_SHADER_USER_ACCUM_PS_0, 0), S(SPI_SHADER_USER_ACCUM_PS_1, 0), S(SPI_SHADER_USER_ACCUM_PS_2, 0),
    S(SPI_SHADER_USER_ACCUM_PS_3, 0),
    // Late allocation: 4 waves for each of the 9 compute units of a shader array, and keep 2 units free of these waves:
    // GFX10.1 can deadlock otherwise (ac_compute_late_alloc).
    S(SPI_SHADER_PGM_RSRC4_GS, F_SPI_SHADER_PGM_RSRC4_GS__CU_EN(0xffff) | F_SPI_SHADER_PGM_RSRC4_GS__SPI_SHADER_LATE_ALLOC_GS(36)),
    S(SPI_SHADER_PGM_RSRC3_GS, F_SPI_SHADER_PGM_RSRC3_GS__CU_EN(0xfff3) | F_SPI_SHADER_PGM_RSRC3_GS__WAVE_LIMIT(63)),
    S(SPI_SHADER_USER_ACCUM_ESGS_0, 0), S(SPI_SHADER_USER_ACCUM_ESGS_1, 0), S(SPI_SHADER_USER_ACCUM_ESGS_2, 0),
    S(SPI_SHADER_USER_ACCUM_ESGS_3, 0),
    // Compute: every unit of both shader engines
    S(COMPUTE_START_X, 0), S(COMPUTE_START_Y, 0), S(COMPUTE_START_Z, 0), S(COMPUTE_PIPELINESTAT_ENABLE, 0), S(COMPUTE_PERFCOUNT_ENABLE, 0),
    S(COMPUTE_DESTINATION_EN_SE0, ~0u), S(COMPUTE_DESTINATION_EN_SE1, ~0u), S(COMPUTE_DESTINATION_EN_SE2, 0), S(COMPUTE_DESTINATION_EN_SE3, 0),
    S(COMPUTE_USER_ACCUM_0, 0), S(COMPUTE_USER_ACCUM_1, 0), S(COMPUTE_USER_ACCUM_2, 0), S(COMPUTE_USER_ACCUM_3, 0), S(COMPUTE_DISPATCH_TUNNEL, 0),

    C(VGT_MULTI_PRIM_IB_RESET_INDX, ~0u),                             // only as many bits as an index has are compared
    C(DB_COUNT_CONTROL, F_DB_COUNT_CONTROL__ZPASS_INCREMENT_DISABLE(1)), C(DB_RENDER_OVERRIDE, 0), C(DB_RENDER_OVERRIDE2, 0),
    C(DB_DEPTH_BOUNDS_MIN, 0), C(DB_DEPTH_BOUNDS_MAX, 0), C(DB_STENCIL_CLEAR, 0), C(DB_DEPTH_CLEAR, 0),
    C(DB_DFSM_CONTROL, F_DB_DFSM_CONTROL__PUNCHOUT_MODE(2)), C(DB_RESERVED_REG_2, 0x10000000),
    C(DB_RMI_L2_CACHE_CONTROL, 0x00150055), C(TA_BC_BASE_ADDR, 0), C(TA_BC_BASE_ADDR_HI, 0),
    C(PA_SC_WINDOW_OFFSET, 0), C(PA_SC_CLIPRECT_RULE, 0xffff), C(PA_SU_HARDWARE_SCREEN_OFFSET, 0),
    C(CB_RMI_GL2_CACHE_CONTROL, 0x00550055), C(CB_DCC_CONTROL, 0x418),
    C(SPI_INTERP_CONTROL_0, 0x86b),
    C(SX_MRT0_BLEND_OPT, 0x06000600), C(SX_MRT1_BLEND_OPT, 0x06000600), C(SX_MRT2_BLEND_OPT, 0x06000600),
    C(SX_MRT3_BLEND_OPT, 0x06000600), C(SX_MRT4_BLEND_OPT, 0x06000600), C(SX_MRT5_BLEND_OPT, 0x06000600),
    C(SX_MRT6_BLEND_OPT, 0x06000600), C(SX_MRT7_BLEND_OPT, 0x06000600),
    C(DB_EQAA, 0x00130000), C(PA_CL_CLIP_CNTL, 0x01080000), C(PA_CL_VTE_CNTL, 0x43f), C(PA_CL_NANINF_CNTL, 0),
    C(PA_SU_LINE_STIPPLE_CNTL, 0), C(PA_SU_LINE_STIPPLE_SCALE, 0x3f800000), C(PA_SU_PRIM_FILTER_CNTL, 0xc0000000),
    C(PA_SU_SMALL_PRIM_FILTER_CNTL, 0x41), C(PA_CL_NGG_CNTL, 0),
    C(PA_SU_POINT_SIZE, 0x00080008), C(PA_SU_POINT_MINMAX, 0xffff0000), C(PA_SU_LINE_CNTL, 8), C(PA_SC_LINE_STIPPLE, 0x40ff0000),
    C(PA_SC_MODE_CNTL_0, 0x22), C(PA_SC_MODE_CNTL_1, 0x760201bc),
    C(DB_HTILE_SURFACE, 0), C(DB_ALPHA_TO_MASK, 0x18700), C(PA_SU_POLY_OFFSET_DB_FMT_CNTL, 0x1e9),
    C(PA_SU_POLY_OFFSET_CLAMP, 0), C(PA_SU_POLY_OFFSET_FRONT_SCALE, 0), C(PA_SU_POLY_OFFSET_FRONT_OFFSET, 0),
    C(PA_SU_POLY_OFFSET_BACK_SCALE, 0), C(PA_SU_POLY_OFFSET_BACK_OFFSET, 0),
    C(PA_SC_CENTROID_PRIORITY_0, 0), C(PA_SC_CENTROID_PRIORITY_1, 0), C(PA_SC_LINE_CNTL, 0), C(PA_SC_AA_CONFIG, 0),
    C(PA_SU_VTX_CNTL, 0x2d),
    C(PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0, 0), C(PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y0_0, 0),
    C(PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y1_0, 0), C(PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y1_0, 0),
    C(PA_SC_AA_MASK_X0Y0_X1Y0, 0xffffffff), C(PA_SC_AA_MASK_X0Y1_X1Y1, 0xffffffff),
    C(PA_SC_BINNER_CNTL_0, 0x19fc01b0), C(PA_SC_BINNER_CNTL_1, 0x03ff0154),
    C(PA_SC_CONSERVATIVE_RASTERIZATION_CNTL, 0x00100000), C(PA_SC_NGG_MODE_CNTL, 0x200), C(VGT_VERTEX_REUSE_BLOCK_CNTL, 14),

    U(CP_COHER_START_DELAY, 0x20), U(GE_MIN_VTX_INDX, 0), U(GE_INDX_OFFSET, 0), U(GE_MULTI_PRIM_IB_RESET_EN, 0),
    U(GE_MAX_VTX_INDX, 0xffffffff), U(VGT_INSTANCE_BASE_ID, 0), U(GE_STEREO_CNTL, 0), U(GE_USER_VGPR_EN, 0),
    U(PA_SU_LINE_STIPPLE_VALUE, 0), U(PA_SC_LINE_STIPPLE_STATE, 0),
    U(TA_CS_BC_BASE_ADDR, 0), U(TA_CS_BC_BASE_ADDR_HI, 0),
};

uint32_t pdirect_preamble(const PdirectDevice *d, uint32_t *w) {
    uint32_t *p = w;
    *p++ = PKT3(PKT_CONTEXT_CONTROL, 2), *p++ = 0x80000000, *p++ = 0x80000000;
    *p++ = PKT3(PKT_CLEAR_STATE, 1), *p++ = 0;
    for (size_t i = 0, n; i < sizeof INIT / sizeof *INIT; i += n) {
        for (n = 1; i + n < sizeof INIT / sizeof *INIT && INIT[i + n].op == INIT[i].op && INIT[i + n].reg == INIT[i].reg + n; n++) {}
        *p++ = PKT3(INIT[i].op, 1 + n), *p++ = INIT[i].reg;
        for (size_t k = 0; k < n; k++) *p++ = INIT[i + k].value;
    }
    if (d->scratch_size) {
        const uint64_t at = d->sync.gpu + SYNC_SCRATCH;               // the hardware hands NGG waves this in s0-s1
        *p++ = PKT3(PKT_SET_SH_REG, 3), *p++ = SH_SPI_SHADER_USER_DATA_ADDR_LO_GS, *p++ = lo32(at), *p++ = hi32(at);
        p = emit_reg(p, PKT_SET_CONTEXT_REG, CX_SPI_TMPRING_SIZE, d->scratch_size);
        p = emit_reg(p, PKT_SET_SH_REG, SH_COMPUTE_TMPRING_SIZE, d->scratch_size);
    }
    // The CPU wrote tables, vertices and perhaps code since the last part: drop every GPU cache of them.
    p = emit_acquire(p, ACQUIRE_GCR_ALL);
    return (uint32_t)(p - w);
}

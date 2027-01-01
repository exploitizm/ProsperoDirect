// One interpolated colour. On entry s0 = primitive mask (no user SGPRs), v0/v1 = perspective centre I/J.
//@ stage fs
//@ wave 64
//@ sgprs 16
//@ vgprs 4
//@ varying location 0 slot 0 components 15
//@ reg CX_SPI_PS_INPUT_ENA 0x2             perspective centre
//@ reg CX_SPI_PS_INPUT_ADDR 0x2
//@ reg CX_SPI_BARYC_CNTL 0
//@ reg CX_SPI_SHADER_Z_FORMAT 0
//@ reg CX_SPI_SHADER_COL_FORMAT 0x4        FP16_ABGR
//@ reg CX_CB_SHADER_MASK 0xf
//@ reg CX_DB_SHADER_CONTROL 0x8010         early Z then late; DUAL_QUAD_DISABLE as on every chip without RB+
//@ reg CX_PA_SC_SHADER_CONTROL 0
    s_mov_b32 m0, s0
    v_interp_p1_f32 v2, v0, attr0.x
    v_interp_p1_f32 v3, v0, attr0.y
    v_interp_p2_f32 v2, v1, attr0.x
    v_interp_p2_f32 v3, v1, attr0.y
    v_cvt_pkrtz_f16_f32 v2, v2, v3
    v_interp_p1_f32 v3, v0, attr0.z
    v_interp_p1_f32 v0, v0, attr0.w
    v_interp_p2_f32 v3, v1, attr0.z
    v_interp_p2_f32 v0, v1, attr0.w
    v_cvt_pkrtz_f16_f32 v3, v3, v0
    exp mrt0 v2, v2, v3, v3 done compr vm
    s_endpgm

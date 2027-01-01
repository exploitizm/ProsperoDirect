// One colour, all 32 bits of each channel, for clears: from user SGPRs, so that nothing is interpolated.
//@ stage fs
//@ wave 64
//@ sgprs 16
//@ vgprs 4
//@ user PUSH_INLINE 0 4                    colour
//@ reg CX_SPI_PS_INPUT_ENA 0x2             perspective centre: one input has to be on
//@ reg CX_SPI_PS_INPUT_ADDR 0x2
//@ reg CX_SPI_BARYC_CNTL 0
//@ reg CX_SPI_SHADER_Z_FORMAT 0
//@ reg CX_SPI_SHADER_COL_FORMAT 0x9        32_ABGR
//@ reg CX_CB_SHADER_MASK 0xf
//@ reg CX_DB_SHADER_CONTROL 0x8010         early Z then late; DUAL_QUAD_DISABLE as on every chip without RB+
//@ reg CX_PA_SC_SHADER_CONTROL 0
    v_mov_b32 v0, s0
    v_mov_b32 v1, s1
    v_mov_b32 v2, s2
    v_mov_b32 v3, s3
    exp mrt0 v0, v1, v2, v3 done vm
    s_endpgm

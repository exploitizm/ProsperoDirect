// A texture over the whole screen, larger or smaller than it is, with the sampler's filter.
//@ stage fs
//@ wave 64
//@ sgprs 32
//@ vgprs 8
//@ user TABLE_RES 0 1                      T#, then S#
//@ user PUSH_INLINE 1 4                    from the pixel to texture coordinates: scale x, y, then what to add
//@ reg CX_SPI_PS_INPUT_ENA 0x302           perspective centre (the hardware wants one), position x and y
//@ reg CX_SPI_PS_INPUT_ADDR 0x302
//@ reg CX_SPI_BARYC_CNTL 0
//@ reg CX_SPI_SHADER_Z_FORMAT 0
//@ reg CX_SPI_SHADER_COL_FORMAT 0x9        32_ABGR
//@ reg CX_CB_SHADER_MASK 0xf
//@ reg CX_DB_SHADER_CONTROL 0x8010
//@ reg CX_PA_SC_SHADER_CONTROL 0
    s_mov_b32 s20, s0
    s_mov_b32 s21, 2                        // address32_hi
    s_load_dwordx8 s[8:15], s[20:21], 0
    s_load_dwordx4 s[16:19], s[20:21], 32
    v_mul_f32 v2, s1, v2
    v_mul_f32 v3, s2, v3
    v_add_f32 v2, s3, v2
    v_add_f32 v3, s4, v3
    s_waitcnt lgkmcnt(0)
    image_sample_lz v[0:3], v[2:3], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
    s_waitcnt vmcnt(0)
    exp mrt0 v0, v1, v2, v3 done vm
    s_endpgm

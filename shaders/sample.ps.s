// Samples a 2D texture where the first two components of the interpolated colour say, and multiplies with a constant.
//@ stage fs
//@ wave 64
//@ sgprs 32
//@ vgprs 8
//@ user TABLE_RES 0 1                      T#, then S#
//@ user PUSH_INLINE 1 4                    factor
//@ varying location 0 slot 0 components 3
//@ reg CX_SPI_PS_INPUT_ENA 0x2             perspective centre
//@ reg CX_SPI_PS_INPUT_ADDR 0x2
//@ reg CX_SPI_BARYC_CNTL 0
//@ reg CX_SPI_SHADER_Z_FORMAT 0
//@ reg CX_SPI_SHADER_COL_FORMAT 0x4        FP16_ABGR
//@ reg CX_CB_SHADER_MASK 0xf
//@ reg CX_DB_SHADER_CONTROL 0x8010
//@ reg CX_PA_SC_SHADER_CONTROL 0
    s_mov_b64 s[20:21], exec
    s_wqm_b64 exec, exec                    // whole quads, or there are no derivatives
    s_mov_b32 m0, s5                        // the primitive mask follows the 5 user SGPRs
    s_mov_b32 s22, s0
    s_mov_b32 s23, 2                        // address32_hi
    s_load_dwordx8 s[8:15], s[22:23], 0
    s_load_dwordx4 s[16:19], s[22:23], 32
    v_interp_p1_f32 v2, v0, attr0.x
    v_interp_p1_f32 v3, v0, attr0.y
    v_interp_p2_f32 v2, v1, attr0.x
    v_interp_p2_f32 v3, v1, attr0.y
    s_waitcnt lgkmcnt(0)
    image_sample v[0:3], v[2:3], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
    s_mov_b64 exec, s[20:21]
    s_waitcnt vmcnt(0)
    v_mul_f32 v0, s1, v0
    v_mul_f32 v1, s2, v1
    v_mul_f32 v2, s3, v2
    v_mul_f32 v3, s4, v3
    v_cvt_pkrtz_f16_f32 v0, v0, v1
    v_cvt_pkrtz_f16_f32 v1, v2, v3
    exp mrt0 v0, v0, v1, v1 done compr vm
    s_endpgm

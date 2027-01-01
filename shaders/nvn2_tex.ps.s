// NVN2 example pixel shader: reads combined texture/sampler handle from constant buffer 2 (offset 0x20),
// fetches T# from HEAP_TEX and S# from HEAP_SAMP, samples UV (param0), and multiplies by tint (param1).
//@ stage fs
//@ wave 64
//@ sgprs 32
//@ vgprs 12
//@ user TABLE_CONST 0 1                    s0
//@ user HEAP_TEX 1 1                       s1
//@ user HEAP_SAMP 2 1                      s2
//@ res texsamp 0 heap 2 32                 combined handle 0 at byte 0x20 of slot 2
//@ varying location 0 slot 0 components 3
//@ varying location 1 slot 1 components 15
//@ reg CX_SPI_PS_INPUT_ENA 0x2
//@ reg CX_SPI_PS_INPUT_ADDR 0x2
//@ reg CX_SPI_BARYC_CNTL 0
//@ reg CX_SPI_SHADER_Z_FORMAT 0
//@ reg CX_SPI_SHADER_COL_FORMAT 0x4        FP16_ABGR
//@ reg CX_CB_SHADER_MASK 0xf
//@ reg CX_DB_SHADER_CONTROL 0x8010
//@ reg CX_PA_SC_SHADER_CONTROL 0
    s_mov_b64 s[28:29], exec
    s_wqm_b64 exec, exec
    s_mov_b32 m0, s3                        // primitive mask follows the 3 user SGPRs
    s_mov_b32 s24, s1                       // save HEAP_TEX low
    s_mov_b32 s25, s2                       // save HEAP_SAMP low
    s_mov_b32 s1, 2                         // address32_hi for TABLE_CONST (s[0:1])
    s_load_dwordx4 s[4:7], s[0:1], 32       // V# of slot 2 (SLOT_HANDLES, 2 * 16 = 32)
    s_waitcnt lgkmcnt(0)
    s_and_b32 s5, s5, 0xffff                // SLOT_HANDLES buffer base in s[4:5]
    s_load_dwordx2 s[8:9], s[4:5], 32       // combined handle at offset 0x20
    s_waitcnt lgkmcnt(0)
    s_and_b32 s10, s8, 0xfffff              // texture index (bits 0..19)
    s_lshl_b32 s10, s10, 5                  // * 32 bytes per T#
    s_add_u32 s26, s24, s10                 // T# address low
    s_mov_b32 s27, 2                        // address32_hi
    s_bfe_u32 s11, s8, 0x000c0014           // sampler index: 12 bits from bit 20
    s_lshl_b32 s11, s11, 4                  // * 16 bytes per S#
    s_add_u32 s24, s25, s11                 // S# address low
    s_mov_b32 s25, 2                        // address32_hi
    s_load_dwordx8 s[12:19], s[26:27], 0    // T#
    s_load_dwordx4 s[20:23], s[24:25], 0    // S#
    v_interp_p1_f32 v2, v0, attr0.x
    v_interp_p1_f32 v3, v0, attr0.y
    v_interp_p1_f32 v4, v0, attr1.x
    v_interp_p1_f32 v5, v0, attr1.y
    v_interp_p1_f32 v6, v0, attr1.z
    v_interp_p1_f32 v7, v0, attr1.w
    v_interp_p2_f32 v2, v1, attr0.x
    v_interp_p2_f32 v3, v1, attr0.y
    v_interp_p2_f32 v4, v1, attr1.x
    v_interp_p2_f32 v5, v1, attr1.y
    v_interp_p2_f32 v6, v1, attr1.z
    v_interp_p2_f32 v7, v1, attr1.w
    s_waitcnt lgkmcnt(0)
    image_sample v[8:11], v[2:3], s[12:19], s[20:23] dmask:0xf dim:SQ_RSRC_IMG_2D
    s_mov_b64 exec, s[28:29]
    s_waitcnt vmcnt(0)
    v_mul_f32 v0, v8, v4
    v_mul_f32 v1, v9, v5
    v_mul_f32 v2, v10, v6
    v_mul_f32 v3, v11, v7
    v_cvt_pkrtz_f16_f32 v0, v0, v1
    v_cvt_pkrtz_f16_f32 v1, v2, v3
    exp mrt0 v0, v0, v1, v1 done compr vm
    s_endpgm

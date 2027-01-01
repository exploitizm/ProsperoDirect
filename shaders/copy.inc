// Copies a rectangle of one layer between images and buffers, element by element: a texel, or a block of a compressed format. The
// descriptors read and write them as unsigned integers, so every bit survives. s10, s11: the workgroup; v0, v1: the thread in it.
.macro COPY_BEGIN
    s_mov_b32 s12, s0
    s_mov_b32 s13, 2                        // address32_hi
    s_load_dwordx8 s[16:23], s[12:13], 0
    s_load_dwordx8 s[24:31], s[12:13], 32
    s_lshl_b32 s10, s10, 3
    s_lshl_b32 s11, s11, 3
    v_add_nc_u32 v0, s10, v0
    v_add_nc_u32 v1, s11, v1
    v_cmp_gt_u32 vcc, s7, v0
    v_cmp_gt_u32 s[14:15], s8, v1
    s_and_b64 vcc, vcc, s[14:15]
    s_and_b64 exec, exec, vcc
    s_cbranch_execz done
.endm
.macro LOAD_IMAGE dim
    v_add_nc_u32 v4, s1, v0
    v_add_nc_u32 v5, s2, v1
    v_mov_b32 v6, s3
    s_waitcnt lgkmcnt(0)
    image_load v[12:15], v[4:6], s[16:23] dmask:0xf dim:\dim unorm
    s_waitcnt vmcnt(0)
.endm
.macro STORE_IMAGE dim
    v_add_nc_u32 v4, s4, v0
    v_add_nc_u32 v5, s5, v1
    v_mov_b32 v6, s6
    image_store v[12:15], v[4:6], s[24:31] dmask:0xf dim:\dim unorm glc
.endm
.macro BUFFER_INDEX
    v_mul_lo_u32 v8, v1, s9
    v_add_nc_u32 v8, v8, v0
.endm
.macro COPY_END
done:
    s_endpgm
.endm

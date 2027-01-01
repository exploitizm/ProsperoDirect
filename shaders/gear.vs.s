// Position and normal from a vertex buffer, one directional light, one colour.
//@ stage vs
//@ wave 64
//@ sgprs 40
//@ vgprs 12
//@ user TABLE_VERTEX 0 1
//@ user BASE_VERTEX 1 1
//@ user PUSH_INLINE 2 24                   mat4 mvp (columns), vec4 light (direction, ambient), vec4 colour
//@ input location 0 components 7 float
//@ input location 1 components 7 float
//@ varying location 0 slot 0 components 15
//@ include ngg.regs
.include "common.inc"
    NGG_PROLOGUE done
    v_add_nc_u32 v5, s9, v5                 // base vertex
    s_mov_b32 s9, 2                         // address32_hi: the high half of every 32-bit pointer
    s_load_dwordx4 s[4:7], s[8:9], 0
    s_waitcnt lgkmcnt(0)
    buffer_load_dwordx3 v[0:2], v5, s[4:7], 0 idxen
    buffer_load_dwordx3 v[8:10], v5, s[4:7], 0 idxen offset:12
    s_waitcnt vmcnt(0)
    v_mul_f32 v3, s18, v2                   // mvp * (x, y, z, 1), summed from the last column
    v_mul_f32 v4, s19, v2
    v_mul_f32 v6, s20, v2
    v_mul_f32 v7, s21, v2
    v_add_f32 v3, s22, v3
    v_add_f32 v4, s23, v4
    v_add_f32 v6, s24, v6
    v_add_f32 v7, s25, v7
    v_fmac_f32 v3, s14, v1
    v_fmac_f32 v4, s15, v1
    v_fmac_f32 v6, s16, v1
    v_fmac_f32 v7, s17, v1
    v_fmac_f32 v3, s10, v0
    v_fmac_f32 v4, s11, v0
    v_fmac_f32 v6, s12, v0
    v_fmac_f32 v7, s13, v0
    v_mul_f32 v8, s26, v8                   // n . l
    v_fmac_f32 v8, s27, v9
    v_fmac_f32 v8, s28, v10
    v_max_f32 v8, 0, v8
    v_add_f32 v8, s29, v8                   // + ambient
    v_mul_f32 v0, s30, v8
    v_mul_f32 v1, s31, v8
    v_mul_f32 v2, s32, v8
    v_mov_b32 v5, s33
    exp pos0 v3, v4, v6, v7 done vm
    exp param0 v0, v1, v2, v5
done:
    s_endpgm

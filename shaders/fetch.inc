// Copies texels as they are: pixel (x, y) shows texel (x + dx, y + dy) of one mip and layer, or sample and layer, with all
// 32 bits a channel. The three shaders differ in the kind of image.
.macro FETCH op dim
    s_mov_b32 s6, s1
    s_mov_b32 s1, 2                         // address32_hi
    s_load_dwordx8 s[8:15], s[0:1], 0
    v_cvt_u32_f32 v2, v2
    v_cvt_u32_f32 v3, v3
    v_add_nc_u32 v2, s3, v2
    v_add_nc_u32 v3, s4, v3
    v_mov_b32 v4, s6
    v_mov_b32 v5, s2
    s_waitcnt lgkmcnt(0)
    \op v[0:3], v[2:5], s[8:15] dmask:0xf dim:\dim unorm
    s_waitcnt vmcnt(0)
    exp mrt0 v0, v1, v2, v3 done vm
    s_endpgm
.endm

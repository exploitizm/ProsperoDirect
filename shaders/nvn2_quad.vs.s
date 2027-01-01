// NVN2 example vertex shader: reads position (loc 0) and UV (loc 1) from TABLE_VERTEX,
// and scale/offset + tint color from UBO 0 (constant table slot 3, offset 48).
//@ stage vs
//@ wave 64
//@ sgprs 40
//@ vgprs 12
//@ user TABLE_CONST 0 1                    s8
//@ user TABLE_VERTEX 1 1                   s9
//@ user BASE_VERTEX 2 1                    s10
//@ res ubo 0 const 48                      slot 3 = game UBO 0
//@ input location 0 components 7 float
//@ input location 1 components 7 float
//@ varying location 0 slot 0 components 15
//@ varying location 1 slot 1 components 15
//@ include ngg.regs
.include "common.inc"
    NGG_PROLOGUE done
    v_add_nc_u32 v5, s10, v5                // vertex_id + base_vertex
    s_mov_b32 s11, s9                       // save TABLE_VERTEX low
    s_mov_b32 s9, 2                         // address32_hi for TABLE_CONST (s[8:9])
    s_load_dwordx4 s[4:7], s[8:9], 48       // V# of UBO 0 (slot 3 * 16 = 48)
    s_mov_b32 s12, s11
    s_mov_b32 s13, 2                        // address32_hi for TABLE_VERTEX (s[12:13])
    s_load_dwordx4 s[20:23], s[12:13], 0    // V# of vertex input 0 (pos: vec3)
    s_load_dwordx4 s[24:27], s[12:13], 16   // V# of vertex input 1 (uv: vec3)
    s_waitcnt lgkmcnt(0)
    s_and_b32 s5, s5, 0xffff                // UBO 0 48-bit GPU address in s[4:5]
    s_load_dwordx4 s[12:15], s[4:5], 0      // scale_x, scale_y, off_x, off_y
    s_load_dwordx4 s[16:19], s[4:5], 16     // tint rgba
    buffer_load_dwordx3 v[0:2], v5, s[20:23], 0 idxen
    buffer_load_dwordx3 v[6:8], v5, s[24:27], 0 idxen
    s_waitcnt lgkmcnt(0)
    s_waitcnt vmcnt(0)
    v_mul_f32 v0, s12, v0                   // pos.x * sx + ox
    v_add_f32 v0, s14, v0
    v_mul_f32 v1, s13, v1                   // pos.y * sy + oy
    v_add_f32 v1, s15, v1
    v_mov_b32 v3, 1.0
    v_mov_b32 v9, 1.0
    v_mov_b32 v4, s16
    v_mov_b32 v10, s17
    v_mov_b32 v11, s18
    v_mov_b32 v5, s19
    exp pos0 v0, v1, v2, v3 done vm
    exp param0 v6, v7, v8, v9
    exp param1 v4, v10, v11, v5
done:
    s_endpgm

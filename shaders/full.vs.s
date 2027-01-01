// A triangle that covers the whole viewport, at one depth, with one colour. The viewport and scissor cut out the rest.
//@ stage vs
//@ wave 64
//@ sgprs 16
//@ vgprs 8
//@ user PUSH_INLINE 0 8                    colour, then: depth at the left edge, depth at the right edge, two unused
//@ varying location 0 slot 0 components 15
//@ include ngg.regs
.include "common.inc"
    NGG_PROLOGUE done
    v_cmp_eq_u32 vcc, 1, v5                 // positions (-1, -1), (3, -1), (-1, 3)
    v_cndmask_b32 v1, -1.0, 0x40400000, vcc
    v_mov_b32 v3, s12
    v_mov_b32 v4, s13                       // depth at x = 3 is z0 + 2 (z1 - z0)
    v_sub_f32 v4, v4, v3
    v_mul_f32 v4, 2.0, v4
    v_add_f32 v4, v4, v3
    v_cndmask_b32 v3, v3, v4, vcc
    v_cmp_eq_u32 vcc, 2, v5
    v_cndmask_b32 v2, -1.0, 0x40400000, vcc
    v_mov_b32 v4, 1.0
    v_mov_b32 v0, s8
    v_mov_b32 v5, s9
    v_mov_b32 v6, s10
    v_mov_b32 v7, s11
    exp pos0 v1, v2, v3, v4 done vm
    exp param0 v0, v5, v6, v7
done:
    s_endpgm

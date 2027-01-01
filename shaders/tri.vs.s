// The first draw: a triangle from the vertex index alone. It reads no memory, so if it fails, no descriptor is to blame.
//@ stage vs
//@ wave 64
//@ sgprs 16
//@ vgprs 8
//@ user PUSH_INLINE 0 4                    colour
//@ varying location 0 slot 0 components 15
//@ include ngg.regs
.include "common.inc"
    NGG_PROLOGUE done
    v_cmp_eq_u32 vcc, 1, v5                 // positions (-0.5, 0.5), (0.5, 0.5), (0, -0.5)
    v_cndmask_b32 v1, -0.5, 0.5, vcc
    v_mov_b32 v2, 0.5
    v_cmp_eq_u32 vcc, 2, v5
    v_cndmask_b32 v1, v1, 0, vcc
    v_cndmask_b32 v2, v2, -0.5, vcc
    v_mov_b32 v3, 0.5
    v_mov_b32 v4, 1.0
    v_mov_b32 v0, s8
    v_mov_b32 v5, s9
    v_mov_b32 v6, s10
    v_mov_b32 v7, s11
    exp pos0 v1, v2, v3, v4 done vm
    exp param0 v0, v5, v6, v7
done:
    s_endpgm

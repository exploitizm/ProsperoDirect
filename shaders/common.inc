// NGG passthrough prologue shared by the vertex shaders. Own code; the protocol (allocate, export primitives, export
// vertices) is the public one: AMD's GPUOpen NGG material, Mesa ac_nir_lower_ngg and ACO's output for the same job.
//
// Position exports carry `vm`: GFX10.1 skips a pos0 export with an empty exec and no vm bit, and then hangs.
//
// On entry: s2 = vertices (bits 12-20) and primitives (22-30) of the subgroup, s3 = this wave's vertices (0-7) and
// primitives (8-15) and its number in the subgroup (24-27), user SGPRs from s8; v0 = packed primitive, v5 = vertex index.
.macro NGG_PROLOGUE done
    s_barrier                               // GFX10.1 bug: every wave must have launched before the allocation message
    s_and_b32 s0, s3, 0x0f000000            // only the first wave of the subgroup allocates
    s_cbranch_scc1 1f
    s_bfe_u32 s0, s2, 0x00090016            // primitives
    s_lshl_b32 s0, s0, 12
    s_bfe_u32 s1, s2, 0x0009000c            // vertices
    s_or_b32 m0, s0, s1
    s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
1:  s_lshl_b32 s0, s3, 8                    // count field (bits 16-22) = primitives of this wave
    s_bfe_u64 exec, -1, s0
    s_cbranch_execz 2f
    exp prim v0, off, off, off done
2:  s_waitcnt expcnt(0)
    s_pack_ll_b32_b16 s0, 0, s3             // the same with its vertices
    s_bfe_u64 exec, -1, s0
    s_cbranch_execz \done
.endm

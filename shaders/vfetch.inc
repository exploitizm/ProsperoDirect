// Reads one vertex attribute the way vertex shaders do, for 64 vertices, and stores the four values it got.
// whole: in one load, with the attribute's format. Else one load for each component, `size` bytes apart, with the format of one.
// s0 = table (V# of the attribute, output buffer), v0 = vertex
.macro VFETCH whole size
    s_mov_b32 s1, 2                         // address32_hi
    s_load_dwordx8 s[4:11], s[0:1], 0
    v_lshlrev_b32 v1, 4, v0
    s_waitcnt lgkmcnt(0)
    .if \whole
    buffer_load_format_xyzw v[4:7], v0, s[4:7], 0 idxen
    .else
    buffer_load_format_x v4, v0, s[4:7], 0 idxen
    buffer_load_format_x v5, v0, s[4:7], 0 idxen offset:\size
    buffer_load_format_x v6, v0, s[4:7], 0 idxen offset:2*\size
    buffer_load_format_x v7, v0, s[4:7], 0 idxen offset:3*\size
    .endif
    s_waitcnt vmcnt(0)
    buffer_store_dwordx4 v[4:7], v1, s[8:11], 0 offen
    s_endpgm
.endm

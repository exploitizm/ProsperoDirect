// Does this GPU have two of GFX10.1's hazards? Each program provokes one of them ITERATIONS times and counts wrong results;
// its twin differs only by the instruction that prevents it (Mesa src/amd/compiler/README-ISA.md describes both).
// Word i of the input holds i. A read with the wrong offset therefore shows itself, and stays inside the buffer.
//
// The hazard needs a memory instruction that waits before it reads its registers. So 16 loads that bypass the caches (glc dlc)
// go first, each to its own cache line, and nothing between them and the pair under test makes the wave wait.
//
// s0 = table (input buffer, output buffer), s1 = workgroup, v0 = thread. Output word: 0xa5000000 + wrong results.
.set ITERATIONS, 1024
.macro HAZARD_BEGIN
    s_mov_b32 s28, s1
    s_mov_b32 s1, 2                         // address32_hi
    s_load_dwordx8 s[4:11], s[0:1], 0
    s_mov_b64 s[12:13], exec
    v_mov_b32 v1, 0                         // wrong results
    v_mov_b32 v8, 0
    v_lshlrev_b32 v11, 7, v0                // 64 threads, 64 cache lines: up to byte 8064 of 8192
    s_mov_b32 s20, 0
    s_waitcnt lgkmcnt(0)
next:
    s_and_b32 s24, s20, 0xff
    s_lshl_b32 s24, s24, 2                  // the right offset
    s_add_u32 s25, s24, 0x1000              // the offset a hazard would use instead
    s_mov_b32 s22, s24
    s_lshr_b32 s26, s24, 2                  // what the right offset holds
.endm
.macro HAZARD_END
    v_cmp_ne_u32 vcc, s26, v3
    v_add_co_ci_u32 v1, vcc, 0, v1, vcc
    s_add_u32 s20, s20, 1
    s_cmp_lt_u32 s20, ITERATIONS
    s_cbranch_scc1 next
    s_lshl_b32 s28, s28, 6
    v_add_nc_u32 v2, s28, v0
    v_lshlrev_b32 v2, 2, v2
    v_add_nc_u32 v1, 0xa5000000, v1
    buffer_store_dword v1, v2, s[8:11], 0 offen
    s_endpgm
.endm
.macro BUSY_VMEM
    .irp r, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27
    buffer_load_dword v\r, v11, s[4:7], 0 offen glc dlc
    .endr
.endm

// A buffer load reads s22; the next scalar instruction overwrites it.
.macro VMEM_TO_SCALAR_WRITE fixed
    HAZARD_BEGIN
    BUSY_VMEM
    buffer_load_dword v3, v8, s[4:7], s22 offen glc dlc
    .if \fixed
    v_mov_b32 v9, v8
    .endif
    s_mov_b32 s22, s25
    s_waitcnt vmcnt(0)
    HAZARD_END
.endm

// The same with the execution mask: a hazard would lose the load, and v3 keep -1.
.macro VMEM_TO_EXEC_WRITE fixed
    HAZARD_BEGIN
    v_mov_b32 v3, -1
    BUSY_VMEM
    buffer_load_dword v3, v8, s[4:7], s22 offen glc dlc
    .if \fixed
    v_mov_b32 v9, v8
    .endif
    s_mov_b64 exec, 0
    s_waitcnt vmcnt(0)
    s_mov_b64 exec, s[12:13]
    HAZARD_END
.endm

// A scalar load reads s22; the next vector instruction overwrites it, with 1 << 12, the bit of thread 12.
.macro SMEM_TO_VECTOR_WRITE fixed
    HAZARD_BEGIN
    .irp r, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47
    s_buffer_load_dword s\r, s[4:7], (\r - 32) * 64 glc dlc
    .endr
    s_buffer_load_dword s30, s[4:7], s22 glc dlc
    .if \fixed
    s_mov_b32 null, 0
    .endif
    v_cmp_eq_u32 s[22:23], 12, v0
    s_waitcnt lgkmcnt(0)
    v_mov_b32 v3, s30
    HAZARD_END
.endm

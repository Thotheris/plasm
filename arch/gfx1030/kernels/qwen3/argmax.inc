// Current winner (key, ID) = (v2, v3); challenger = (v4, v1).
// Keys increase with score; equal keys favor the smallest unsigned ID.
.macro q_argmax_merge
    v_min_u32 v6, v1, v3
    v_cmp_eq_u32_e32 vcc_lo, v4, v2
    v_cndmask_b32_e32 v3, v3, v6, vcc_lo
    v_cmp_gt_u32_e32 vcc_lo, v4, v2
    v_cndmask_b32_e32 v3, v3, v1, vcc_lo
    v_max_u32 v2, v4, v2
.endm

// An out-of-range ID is an empty lane in stage one, a nonfinite
// sentinel in stage two. Neither may issue a memory access.
.macro q_argmax_score invalid_key
    v_mov_b32 v4, \invalid_key
    v_cmp_gt_u32_e32 vcc_lo, s12, v1
    s_waitcnt_depctr 0
    s_mov_b32 exec_lo, vcc_lo
    s_nop 3
    v_add_nc_u32 v5, s9, v1
    v_lshlrev_b32 v5, 2, v5
    global_load_dword v5, v5, s[6:7]
    s_waitcnt vmcnt(0)

    // Interpret sign-magnitude bits as a signed integer, then bias by
    // 2^31. Both zeros map to 0x80000000; no FP operation flushes a
    // subnormal. Finite keys lie in [0x00800001, 0xff7fffff].
    v_and_b32 v6, 0x7fffffff, v5
    v_sub_nc_u32 v7, 0, v6
    v_cmp_lt_i32_e32 vcc_lo, 0, v5
    v_cndmask_b32_e32 v4, v7, v6, vcc_lo
    v_xor_b32 v4, 0x80000000, v4
    v_cmp_gt_u32_e32 vcc_lo, 0x7f800000, v6
    v_cndmask_b32_e32 v4, -1, v4, vcc_lo
    s_waitcnt_depctr 0
    s_mov_b32 exec_lo, -1
    s_nop 3
    q_argmax_merge
.endm

// Full-EXEC butterfly exchanges both fields from the same peer lane.
// s8 is the output float offset; IDs and the sentinel fit exactly in F32.
.macro q_argmax_finish
    .irp distance, 16, 8, 4, 2, 1
        v_xor_b32 v5, \distance, v0
        v_lshlrev_b32 v5, 2, v5
        ds_bpermute_b32 v4, v5, v2
        ds_bpermute_b32 v1, v5, v3
        s_waitcnt lgkmcnt(0)
        q_argmax_merge
    .endr
    v_mov_b32 v8, s12
    v_cmp_eq_u32_e32 vcc_lo, -1, v2
    v_cndmask_b32_e32 v3, v3, v8, vcc_lo
    v_cvt_f32_u32 v3, v3
    s_lshl_b32 s18, s8, 2
    v_mov_b32 v5, s18
    s_waitcnt_depctr 0
    s_mov_b32 exec_lo, 1
    s_nop 3
    global_store_dword v5, v3, s[6:7]
    s_waitcnt_vscnt null, 0
    s_mov_b32 exec_lo, -1
.endm

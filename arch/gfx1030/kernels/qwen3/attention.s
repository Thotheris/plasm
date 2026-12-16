.include "kernels/qwen3/common.inc"

// Form an arena pointer from two float offsets. Validation bounds the whole
// span in 32-bit bytes; the addition to the arena VA still needs its carry.
.macro attention_base lo, hi, start, head
    s_add_u32 s24, \start, \head
    s_lshl_b32 s24, s24, 2
    s_add_u32 \lo, s6, s24
    s_addc_u32 \hi, s7, 0
.endm

// One wave per query head. Specialize the number of 32-column stripes so
// the narrow head never issues a load or store for columns 64..127.
.macro attention_head width, group_shift, scale
    s_mul_i32 s25, s2, s12
    s_lshr_b32 s26, s2, \group_shift         // floor(h / (m / aux))
    s_mul_i32 s26, s26, s12
    attention_base s16, s17, s9, s25        // Q
    attention_base s18, s19, s8, s25        // output
    attention_base s20, s21, s10, s26       // K at time zero
    attention_base s22, s23, s11, s26       // V at time zero
    s_mul_i32 s27, s15, s12
    s_lshl_b32 s27, s27, 2                  // bytes per cache time step
    s_add_u32 s28, s14, 1

    v_lshlrev_b32 v1, 2, v0
    v_mov_b32 v2, v1
    global_load_dword v3, v1, s[16:17]
    global_load_dword v4, v1, s[16:17] offset:128
.if \width == 128
    global_load_dword v5, v1, s[16:17] offset:256
    global_load_dword v6, v1, s[16:17] offset:384
.endif
    v_mov_b32 v15, 0
    v_mov_b32 v16, 0
.if \width == 128
    v_mov_b32 v17, 0
    v_mov_b32 v18, 0
.endif
    v_mov_b32 v19, 0xff7fffff               // running maximum
    v_mov_b32 v20, 0                        // denominator

.Lattention_time_\width:
    global_load_dword v7, v2, s[20:21]
    global_load_dword v8, v2, s[20:21] offset:128
.if \width == 128
    global_load_dword v9, v2, s[20:21] offset:256
    global_load_dword v10, v2, s[20:21] offset:384
.endif
    global_load_dword v11, v2, s[22:23]
    global_load_dword v12, v2, s[22:23] offset:128
.if \width == 128
    global_load_dword v13, v2, s[22:23] offset:256
    global_load_dword v14, v2, s[22:23] offset:384
.endif
    s_waitcnt vmcnt(0)
    v_mul_f32 v21, v3, v7
    v_fma_f32 v21, v4, v8, v21
.if \width == 128
    v_fma_f32 v21, v5, v9, v21
    v_fma_f32 v21, v6, v10, v21
.endif
    q_sum v21, v22, v23
    v_mul_f32 v21, \scale, v21

    // Shift both contributions to the new maximum. Neither exponential
    // has a positive argument, and at least one factor is exactly one.
    v_max_f32 v24, v19, v21
    v_sub_f32 v25, v19, v24
    v_sub_f32 v26, v21, v24
    v_mul_f32 v25, 0x3fb8aa3b, v25          // log2(e)
    v_mul_f32 v26, 0x3fb8aa3b, v26
    v_exp_f32 v25, v25
    v_exp_f32 v26, v26
    v_mov_b32 v19, v24
    v_mul_f32 v15, v25, v15
    v_mul_f32 v16, v25, v16
.if \width == 128
    v_mul_f32 v17, v25, v17
    v_mul_f32 v18, v25, v18
.endif
    v_fma_f32 v20, v25, v20, v26
    v_fma_f32 v15, v26, v11, v15
    v_fma_f32 v16, v26, v12, v16
.if \width == 128
    v_fma_f32 v17, v26, v13, v17
    v_fma_f32 v18, v26, v14, v18
.endif
    v_add_nc_u32 v2, s27, v2
    s_sub_u32 s28, s28, 1
    s_cmp_lg_u32 s28, 0
    s_cbranch_scc1 .Lattention_time_\width

    v_rcp_f32 v20, v20
    v_mul_f32 v15, v20, v15
    v_mul_f32 v16, v20, v16
.if \width == 128
    v_mul_f32 v17, v20, v17
    v_mul_f32 v18, v20, v18
.endif
    global_store_dword v1, v15, s[18:19]
    global_store_dword v1, v16, s[18:19] offset:128
.if \width == 128
    global_store_dword v1, v17, s[18:19] offset:256
    global_store_dword v1, v18, s[18:19] offset:384
.endif
.endm

q_begin k_attention
    s_cmp_eq_u32 s12, 64
    s_cbranch_scc1 .Lattention_narrow
    attention_head 128, 1, 0x3db504f3       // 16:8, 1/sqrt(128)
    s_branch .Lattention_done
.Lattention_narrow:
    attention_head 64, 2, 0x3e000000        // 8:2, 1/sqrt(64)
.Lattention_done:
q_end k_attention

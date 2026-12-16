// One full wave per vector. Both supported widths are multiples of 32.
.include "kernels/qwen3/common.inc"

q_begin k_norm
    s_mul_i32 s16, s2, s12
    s_add_u32 s17, s16, s8
    s_add_u32 s16, s16, s9
    s_lshl_b32 s16, s16, 2                 // x row, bytes
    s_lshl_b32 s17, s17, 2                 // dst row, bytes
    s_lshr_b32 s18, s12, 5
    v_lshlrev_b32 v1, 2, v0                // column, bytes
    v_mov_b32 v4, 0
.Lnorm_squares:
    v_add_nc_u32 v2, s16, v1
    global_load_dword v3, v2, s[6:7]
    v_add_nc_u32 v1, 128, v1
    s_waitcnt vmcnt(0)
    v_fma_f32 v4, v3, v3, v4
    s_sub_u32 s18, s18, 1
    s_cmp_lg_u32 s18, 0
    s_cbranch_scc1 .Lnorm_squares

    q_sum v4, v5, v6
    v_cvt_f32_u32 v7, s12
    v_rcp_f32 v7, v7
    v_fma_f32 v4, v4, v7, 0x358637bd       // sum / n + 1e-6
    v_rsq_f32 v4, v4

    // The reduction consumed every input. On the second pass each lane
    // owns distinct elements and reads them before any in-place store.
    s_lshr_b32 s18, s12, 5
    v_lshlrev_b32 v1, 2, v0
.Lnorm_scale:
    v_add_nc_u32 v2, s16, v1
    v_add_nc_u32 v5, s11, v1               // shared weights, no row offset
    global_load_dword v3, v2, s[6:7]
    global_load_dword v6, v5, s[4:5]
    v_add_nc_u32 v7, s17, v1
    v_add_nc_u32 v1, 128, v1
    s_waitcnt vmcnt(0)
    v_mul_f32 v3, v3, v4
    v_mul_f32 v3, v3, v6
    global_store_dword v7, v3, s[6:7]
    s_waitcnt_vscnt null, 0
    s_sub_u32 s18, s18, 1
    s_cmp_lg_u32 s18, 0
    s_cbranch_scc1 .Lnorm_scale
q_end k_norm

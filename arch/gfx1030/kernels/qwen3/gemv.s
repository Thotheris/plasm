// One wave per row. Lane i accumulates columns i, i+32, ... in order.
.include "kernels/qwen3/common.inc"

q_begin k_gemv
    // Keep the tensor byte offset in the 64-bit base. Even the largest
    // row offset (151935 * 96 * 34) fits in the vector byte index.
    s_add_u32 s16, s4, s11
    s_addc_u32 s17, s5, 0
    s_lshr_b32 s18, s12, 5
    s_mul_i32 s19, s2, s18
    s_mul_i32 s19, s19, 34
    v_mov_b32 v1, s19
    v_add_nc_u32 v2, s19, v0
    v_add_nc_u32 v3, s9, v0
    v_lshlrev_b32 v3, 2, v3
    v_mov_b32 v4, 0

.Lgemv_block:
    // A Q8_0 block is only halfword aligned, including on odd blocks.
    global_load_ushort v5, v1, s[16:17]
    global_load_sbyte v6, v2, s[16:17] offset:2
    global_load_dword v7, v3, s[6:7]
    s_sub_u32 s18, s18, 1
    s_waitcnt vmcnt(0)
    v_cvt_f32_f16 v5, v5
    v_cvt_f32_i32 v6, v6
    v_mul_f32 v6, v5, v6
    v_fma_f32 v4, v6, v7, v4
    v_add_nc_u32 v1, 34, v1
    v_add_nc_u32 v2, 34, v2
    v_add_nc_u32 v3, 128, v3
    s_cmp_lg_u32 s18, 0
    s_cbranch_scc1 .Lgemv_block

    q_sum v4, v5, v6
    s_add_u32 s20, s8, s2
    s_lshl_b32 s20, s20, 2
    v_mov_b32 v7, s20
    s_waitcnt_depctr 0
    s_mov_b32 exec_lo, 1
    s_nop 3
    global_store_dword v7, v4, s[6:7]
    s_waitcnt_vscnt null, 0
    s_mov_b32 exec_lo, -1
q_end k_gemv

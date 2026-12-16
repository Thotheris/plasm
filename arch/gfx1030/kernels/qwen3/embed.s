// One wave expands block group_x of token pos. All supported widths are
// multiples of 32; the last lane reads exactly the last byte of the block.
.include "kernels/qwen3/common.inc"

q_begin k_embed
    s_add_u32 s16, s4, s11
    s_addc_u32 s17, s5, 0
    s_lshr_b32 s18, s12, 5
    s_mul_i32 s18, s14, s18
    s_add_u32 s18, s18, s2
    s_mul_i32 s18, s18, 34

    // Adjacent scales alternate between offsets 0 and 2 mod 4.
    v_mov_b32 v1, s18
    v_add_nc_u32 v2, s18, v0
    global_load_ushort v3, v1, s[16:17]
    global_load_sbyte v4, v2, s[16:17] offset:2

    s_lshl_b32 s19, s2, 5
    s_add_u32 s19, s8, s19
    v_add_nc_u32 v5, s19, v0
    v_lshlrev_b32 v5, 2, v5
    s_waitcnt vmcnt(0)
    v_cvt_f32_f16 v3, v3
    v_cvt_f32_i32 v4, v4
    v_mul_f32 v4, v3, v4
    global_store_dword v5, v4, s[6:7]
q_end k_embed

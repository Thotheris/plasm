// One wave rereads the 128 winning IDs at dst + 1 through dst + 128.
.include "kernels/qwen3/common.inc"
.include "kernels/qwen3/argmax.inc"

q_begin k_argmax_s2
    s_add_u32 s16, s8, 1
    s_add_u32 s17, s16, s13
    v_mov_b32 v2, 0
    v_mov_b32 v3, 0
.Largmax_candidates:
    v_add_nc_u32 v9, s16, v0
    v_lshlrev_b32 v9, 2, v9
    global_load_dword v1, v9, s[6:7]
    s_waitcnt vmcnt(0)
    v_cvt_u32_f32 v1, v1
    q_argmax_score -1
    s_add_u32 s16, s16, 32
    s_cmp_lt_u32 s16, s17
    s_cbranch_scc1 .Largmax_candidates

    q_argmax_finish
q_end k_argmax_s2

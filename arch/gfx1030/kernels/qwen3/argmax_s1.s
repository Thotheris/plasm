// 128 waves scan consecutive tiles at a stride of 128 * 32 logits.
.include "kernels/qwen3/common.inc"
.include "kernels/qwen3/argmax.inc"

q_begin k_argmax_s1
    s_lshl_b32 s16, s2, 5
    v_mov_b32 v2, 0
    v_mov_b32 v3, 0
.Largmax_tile:
    v_add_nc_u32 v1, s16, v0
    q_argmax_score 0
    s_add_u32 s16, s16, 4096
    s_cmp_lt_u32 s16, s12
    s_cbranch_scc1 .Largmax_tile

    s_add_u32 s8, s8, 1
    s_add_u32 s8, s8, s2
    q_argmax_finish
q_end k_argmax_s1

.include "kernels/qwen3/common.inc"

q_begin k_swiglu
    q_tile_load
    // sigmoid(x) = 1 / (1 + exp2(-log2(e) * x))
    v_mul_f32 v5, 0xbfb8aa3b, v3
    v_exp_f32 v5, v5
    v_add_f32 v5, 1.0, v5
    v_rcp_f32 v5, v5
    v_mul_f32 v3, v3, v5
    v_mul_f32 v3, v3, v4
    q_tile_store v3
q_end k_swiglu

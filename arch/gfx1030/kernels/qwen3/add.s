.include "kernels/qwen3/common.inc"

q_begin k_add
    q_tile_load
    v_add_f32 v3, v3, v4
    q_tile_store v3
q_end k_add

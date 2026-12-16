// NeoX pairs i and i+64. Each lane handles i=lane and i=lane+32.
.include "kernels/qwen3/common.inc"

// Multiply turns (v1 + v2) by (v4 + v5). Preserve the high product's
// rounding error with a fused subtraction, then accumulate both cross terms.
.macro rope_mul
    v_mul_f32 v6, v1, v4
    v_fma_f32 v7, v1, v4, -v6
    v_fma_f32 v7, v2, v4, v7
    v_fma_f32 v2, v1, v5, v7
    v_mov_b32 v1, v6
.endm

// Select 10^(-6 * 2^bit / 64) or unity. For every split coefficient,
// hi = round_f32(value), lo = round_f32(value - hi).
.macro rope_bit bit, hi, lo
    v_bfe_i32 v3, v0, \bit, 1               // sign extend to a full mask
    v_bfi_b32 v4, v3, \hi, 1.0
    v_and_b32 v5, \lo, v3
    rope_mul
.endm

.macro rope_rotate a, b
    // Adding the residual only after removing whole turns keeps sub-ulp
    // phase information even for pos=2047 (over 325 turns at i=0).
    v_fract_f32 v6, v1
    v_add_f32 v6, v6, v2
    v_cos_f32 v7, v6
    v_sin_f32 v8, v6
    v_mul_f32 v9, \b, v8
    v_mul_f32 v10, \a, v8
    v_fma_f32 \a, \a, v7, -v9
    v_fma_f32 \b, \b, v7, v10
.endm

q_begin k_rope
    s_lshl_b32 s16, s2, 7
    s_add_u32 s16, s16, s9
    v_add_nc_u32 v11, s16, v0
    v_lshlrev_b32 v11, 2, v11
    global_load_dword v12, v11, s[6:7]
    global_load_dword v13, v11, s[6:7] offset:256
    global_load_dword v14, v11, s[6:7] offset:128
    global_load_dword v15, v11, s[6:7] offset:384

    // Start at pos / (2*pi) turns, then apply the five lane bits.
    v_cvt_f32_u32 v3, s14
    v_mul_f32 v1, 0x3e22f983, v3
    v_fma_f32 v2, v3, 0x3e22f983, -v1
    v_fma_f32 v2, v3, 0x31dc9c88, v2
    rope_bit 0, 0x3f4e4bac, 0x32e45866
    rope_bit 1, 0x3f263de0, 0xb1ce0e71
    rope_bit 2, 0x3ed7e89b, 0xb233bf2b
    rope_bit 3, 0x3e361887, 0x30dda7d0
    rope_bit 4, 0x3d0186e2, 0x30ea03a7
    s_waitcnt vmcnt(0)
    rope_rotate v12, v13

    // Advancing by 32 pairs multiplies the unreduced turns by 10^-3.
    v_mov_b32 v4, 0x3a83126f
    v_mov_b32 v5, 0xae50e560
    rope_mul
    rope_rotate v14, v15

    global_store_dword v11, v12, s[6:7]
    global_store_dword v11, v13, s[6:7] offset:256
    global_store_dword v11, v14, s[6:7] offset:128
    global_store_dword v11, v15, s[6:7] offset:384
q_end k_rope

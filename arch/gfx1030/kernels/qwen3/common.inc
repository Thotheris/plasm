.include "kernels.s.inc"

.macro q_begin name
.text
.p2align 8
.globl \name
.protected \name
.type \name,@function
\name:
    // s2 = group X, v0 = lane. Keep the two 64-bit bases intact.
    s_load_dwordx4 s[4:7], s[0:1], KA_WEIGHTS  // weights, arena
    s_load_dwordx8 s[8:15], s[0:1], KA_DST     // dst, x, y, w, n, m, pos, aux
    s_waitcnt lgkmcnt(0)
.endm

// Full EXEC, v0 = lane ID. Each partner reads the old partial sum
// before either lane adds. The byte address selects a lane in this wave.
.macro q_sum_step reg, addr, tmp, bit
    v_xor_b32 \addr, \bit, v0
    v_lshlrev_b32 \addr, 2, \addr
    ds_bpermute_b32 \tmp, \addr, \reg
    s_waitcnt lgkmcnt(0)
    v_add_f32 \reg, \reg, \tmp
.endm

// Three distinct VGPRs other than v0. Return the sum in every lane.
.macro q_sum reg, addr, tmp
    q_sum_step \reg, \addr, \tmp, 16
    q_sum_step \reg, \addr, \tmp, 8
    q_sum_step \reg, \addr, \tmp, 4
    q_sum_step \reg, \addr, \tmp, 2
    q_sum_step \reg, \addr, \tmp, 1
.endm

// Elementwise pair: save EXEC in s17, return dst byte offset in v2,
// x and y in v3 and v4. Both reads finish before either alias can change.
.macro q_tile_load
    s_lshl_b32 s16, s2, 5
    v_add_nc_u32 v1, s16, v0
    v_cmp_gt_u32 vcc_lo, s12, v1
    s_waitcnt_depctr 0x0000
    s_and_saveexec_b32 s17, vcc_lo
    s_nop 3
    v_add_nc_u32 v2, s9, v1
    v_lshlrev_b32 v2, 2, v2
    global_load_dword v3, v2, s[6:7]
    v_add_nc_u32 v2, s10, v1
    v_lshlrev_b32 v2, 2, v2
    global_load_dword v4, v2, s[6:7]
    v_add_nc_u32 v2, s8, v1
    v_lshlrev_b32 v2, 2, v2
    s_waitcnt vmcnt(0)
.endm

.macro q_tile_store result
    global_store_dword v2, \result, s[6:7]
    // Retire the store's EXEC read before the scalar restore.
    s_waitcnt_depctr 0x0000
    s_mov_b32 exec_lo, s17
.endm

.macro q_end name
    s_waitcnt_vscnt null, 0
    s_endpgm
.size \name, .-\name

.section .rodata,"a",@progbits
.p2align 6
.amdhsa_kernel \name
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size KERNARG_SIZE
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_private_segment_buffer 0
    .amdhsa_user_sgpr_dispatch_ptr 0
    .amdhsa_user_sgpr_queue_ptr 0
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_dispatch_id 0
    .amdhsa_user_sgpr_flat_scratch_init 0
    .amdhsa_user_sgpr_private_segment_size 0
    .amdhsa_system_sgpr_private_segment_wavefront_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 0
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_sgpr_workgroup_info 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_wavefront_size32 1
    .amdhsa_next_free_vgpr 32
    .amdhsa_next_free_sgpr 48
    .amdhsa_reserve_vcc 1
    .amdhsa_reserve_flat_scratch 0
    .amdhsa_float_round_mode_32 0
    .amdhsa_float_round_mode_16_64 0
    .amdhsa_float_denorm_mode_32 0
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_dx10_clamp 1
    .amdhsa_ieee_mode 1
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 0
.end_amdhsa_kernel
.endm

// Four groups of 64 threads: two full Wave32s per group, no masked tails.
.include "kernels.s.inc"

.text
.p2align 8
.globl k_index
.protected k_index
.type k_index,@function
k_index:
    // s[0:1] is the only user data. Hardware supplies group X in s2
    // and local X (0..63, not the lane number) in v0.
    s_load_dwordx2 s[4:5], s[0:1], KA_ARENA
    s_load_dword s3, s[0:1], KA_AUX

    // Independent of both SMEM results. No carry-out, VCC or EXEC writes.
    s_lshl_b32 s6, s2, 6
    v_add_nc_u32 v1, s6, v0             // i = 64 * group + local
    v_lshlrev_b32 v2, 2, v1            // byte offset into output
    v_lshlrev_b32 v3, 1, v1
    v_add_nc_u32 v3, v1, v3            // 3*i

    // SMEM can return out of order: require both s3 and s[4:5].
    s_waitcnt lgkmcnt(0)
    v_add_nc_u32 v3, s3, v3
    global_store_dword v2, v3, s[4:5]
    // Disjoint words need no group barrier. Drain stores (not vmcnt);
    // the queue release fence separately establishes host visibility.
    s_waitcnt_vscnt null, 0
    s_endpgm
.size k_index, .-k_index

.section .rodata,"a",@progbits
.p2align 6
.amdhsa_kernel k_index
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
    .amdhsa_next_free_vgpr 8
    .amdhsa_next_free_sgpr 7
    .amdhsa_reserve_vcc 0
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

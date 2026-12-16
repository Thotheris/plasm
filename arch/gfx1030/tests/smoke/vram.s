// Each group covers 256 bytes per iteration. The checked launch supplies
// a positive uniform count and a byte stride spanning the entire grid.
.include "kernels.s.inc"

.text
.p2align 8
.globl k_vram
.protected k_vram
.type k_vram,@function
k_vram:
    s_load_dwordx2 s[4:5], s[0:1], KA_WEIGHTS  // source
    s_load_dwordx2 s[6:7], s[0:1], KA_ARENA    // destination
    s_load_dword s8, s[0:1], KA_N
    s_load_dword s9, s[0:1], KA_M
    s_load_dword s10, s[0:1], KA_AUX          // zero for the copy

    s_lshl_b32 s3, s2, 6
    v_add_nc_u32 v1, s3, v0
    v_lshlrev_b32 v1, 2, v1                    // 4 * (64 * group + local)
    s_waitcnt lgkmcnt(0)
.Ltransfer:
    global_load_dword v2, v1, s[4:5]
    s_waitcnt vmcnt(0)
    v_xor_b32 v2, s10, v2
    global_store_dword v1, v2, s[6:7]
    // Drain before reusing the address and data registers. Queue barriers
    // separately order the producer, consumer and host readback.
    s_waitcnt_vscnt null, 0
    v_add_nc_u32 v1, s9, v1
    s_sub_u32 s8, s8, 1
    s_cmp_lg_u32 s8, 0
    s_cbranch_scc1 .Ltransfer
    s_endpgm
.size k_vram, .-k_vram

.section .rodata,"a",@progbits
.p2align 6
.amdhsa_kernel k_vram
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
    .amdhsa_next_free_sgpr 11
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

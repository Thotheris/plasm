; SysV, write-only into a contiguous unpublished queue reservation.
; queue.asm validates all spans, image bytes and launch geometry first.
bits 64
default rel
%define KFD_IMPLEMENTATION
%include "runtime/kfd.inc"
%include "runtime/gfx10.inc"

; AMDHSA kernel_descriptor_t (code object v5), byte offsets.
KD_RSRC3 equ 44
KD_RSRC1 equ 48   ; followed by RSRC2

; Assembly-time dword cursor. Adjacent low/high pairs are little-endian.
%macro emit32 1-*
    %rep %0
        mov dword [rdi + 4 * cursor], %1
        %assign cursor cursor + 1
        %rotate 1
    %endrep
%endmacro

%macro emit64 1
    mov qword [rdi + 4 * cursor], %1
    %assign cursor cursor + 2
%endmacro

%macro set_sh 2
    emit32 SET_SH_REG | (%2 << 16), %1
%endmacro

; ac_emit_cp_release_mem: gfx10 needs a TS event for GCR ops, not CS_DONE.
; Write the immediate after cache writeback, without an interrupt.
%macro emit_release 3  ; data selector, destination VA, immediate
    emit32 RELEASE_MEM, BOTTOM_OF_PIPE_TS | REL_GCR
    emit32 EOP_DST_MEM | EOP_AFTER_WR_CONFIRM | %1
    emit64 %2
    %ifidni %1, EOP_VALUE_32BIT
        emit32 %3, 0  ; immediate high DW unused, not part of the ticket
    %else
        emit64 %3
    %endif
    emit32 0  ; unused interrupt context ID
%endmacro

section .text
%ifdef DENSE
global gfx_dispatch:function hidden
global gfx_fence:function hidden
%else
global gfx_dispatch:function
global gfx_fence:function
%endif

; rdi = dst, rsi = kfd_launch *, rdx = kernarg slot GPU VA
; rcx = scratch GPU VA, r8d = one-based ticket within this batch
; rax = next free dword (57 dwords emitted)
gfx_dispatch:
    %assign cursor 0
    ; ACQUIRE_MEM does not wait for idle. Use PAL's EOP fallback even on
    ; the first launch: older gfx10.3 firmware can return early with CWSR
    ; (AMD PAL c5e800072a32f68b6ccc4422936d96167c6e0728, gfx9CmdUtil.cpp
    ; CanUseCsPartialFlush / BuildWaitCsIdle). As in ac_gfx10_emit_barrier
    ; and ac_emit_cp_wait_mem, poll all bits at interval 4.
    emit_release EOP_VALUE_32BIT, rcx, r8d
    emit32 WAIT_REG_MEM, WAIT_MEMORY_EQUAL
    emit64 rcx
    emit32 r8d, 0xffffffff, 4

    ; ac_emit_cp_acquire_mem (gfx10 compute): engine bits zero, 40-bit
    ; size in 256-byte units, base zero, poll interval 10. Invalidate
    ; instructions and scalar args too, including on the first launch.
    emit32 ACQUIRE_MEM, 0, 0xffffffff, 0xff, 0, 0, 10, ACQ_GCR

    ; vulkan/radv_queue.c radv_emit_compute + si_compute.c. START_X/Y/Z
    ; and NUM_THREAD_X/Y/Z are contiguous. Leave STATIC_THREAD_MGMT_SE*
    ; masks to Linux amdkfd/kfd_mqd_manager_v10.c, including any CU limits.
    mov eax, [rsi + kfd_launch.local_x]
    set_sh SH_START_X, 6
    emit32 0, 0, 0, eax, 1, 1

    ; PGM_LO = entry[39:8], PGM_HI.DATA = entry[47:40]. Unlike a driver
    ; using a fixed VA aperture, set both halves on every dispatch.
    mov rcx, [rsi + kfd_launch.image]
    mov rax, [rcx + kfd_buffer.va]
    add rax, KFD_CODE_OFFSET
    shr rax, 8
    set_sh SH_PGM_LO, 2
    emit64 rax

    ; Verified descriptor: two user SGPRs, group X, local X only, no
    ; scratch. On gfx1030 RSRC3 contains only
    ; SHARED_VGPR_CNT[3:0], not the later generations' prefetch fields.
    mov rcx, [rcx + kfd_buffer.cpu]
    mov rax, [rcx + KD_RSRC1]
    set_sh SH_PGM_RSRC1, 2
    emit64 rax
    set_sh SH_RESOURCE_LIMITS, 1
%ifdef DENSE
    ; Mesa fec8830e9c94, ac_gpu_info.c:2498-2535 and gfx103.json:
    ; WAVES_PER_SH[9:0] counts waves directly. Keep at most 64 per SH
    ; (512 across Navi21's eight arrays) for the 0x7000 CWSR stack.
    emit32 64
%else
    emit32 0
%endif
    set_sh SH_TMPRING_SIZE, 1
    emit32 0
    mov eax, [rcx + KD_RSRC3]
    set_sh SH_PGM_RSRC3, 1
    emit32 eax
    set_sh SH_USER_DATA_0, 2
    emit64 rdx

    ; USE_THREAD_DIMENSIONS and PARTIAL_TG_EN clear: counts are groups.
    mov eax, [rsi + kfd_launch.groups_x]
    emit32 DISPATCH_DIRECT, eax, 1, 1
    emit32 COMPUTE_SHADER_EN | FORCE_START_AT_000 | ORDER_MODE | CS_W32_EN
    lea rax, [rdi + 4 * cursor]
    ret

; rdi = dst, rsi = coherent signal GPU VA, rdx = sequence
; rax = next free dword (8 dwords emitted, also valid without a dispatch)
gfx_fence:
    %assign cursor 0
    emit_release EOP_VALUE_64BIT, rsi, rdx
    lea rax, [rdi + 4 * cursor]
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

; One serial queue. The same prepublication and completion checks apply
; with or without an external supervisor. Only the byte stream is optional.
bits 64
default rel
%define KFD_IMPLEMENTATION
%include "runtime/kfd.inc"

extern q3_wire, q3_seq, q3_read, q3_write, q3_residency
extern q3_weights, q3_arena, q3_calls, q3_count, q3_images
extern gfx_state, gfx_tail, gfx_seq, gfx_signal, gfx_wptr, gfx_rptr
extern gfx_ring, gfx_args, gfx_hdp, gfx_eop, gfx_cwsr, gfx_doorbell
extern gfx_info, gfx_queue_id, gfx_kfd_major, gfx_kfd_minor
extern kfd_cleanup_errno, kfd_error_stage, kfd_cleanup_stage

global q3_baseline:function, q3_before:function
global q3_acquired:function, q3_closed:function

DATA_GUARD  equ 4096
CALL_BYTES  equ 36
FULL_CALLS  equ 479
IMAGE_COUNT equ 9
DISPATCH_DW equ 57
FENCE_DW    equ 8
NOP_DW      equ 0xffff1000
EPROTO      equ 71

; Fixed little-endian wire layout. All fields, even u32 observations, are
; qwords. The three variable sections follow directly without alignment.
struc before
    .seq:           resq 1
    .launches:      resq 1
    .calls:         resq 1
    .pad:           resq 1
    .resident:      resq 1
    .requested:     resq 1
    .hdp_va:        resq 1
    .signal_va:     resq 1
    .signal:        resq 1
    .ticket:        resq 1
    .wptr:          resq 1
    .rptr:          resq 1
    .ptrs_va:       resq 1
    .args_va:       resq 1
    .eop_va:        resq 1
    .cwsr_va:       resq 1
    .ring_va:       resq 1
    .ring_bytes:    resq 1
    .queue_id:      resq 1
    .gpu_id:        resq 1
    .minor:         resq 1
    .cwsr_size:     resq 1
    .ctl_stack:     resq 1
    .cwsr_total:    resq 1
    .kfd_major:     resq 1
    .kfd_minor:     resq 1
    .doorbell_va:   resq 1
    .weights_va:    resq 1
    .arena_va:      resq 1
    .weight_bytes:  resq 1
    .arena_floats:  resq 1
    .code:          resq IMAGE_COUNT
    .blobs:         resq IMAGE_COUNT
endstruc

struc acquired
    .seq:       resq 1
    .signal:    resq 1
    .ticket:    resq 1
    .wptr:      resq 1
    .tail:      resq 1
    .rptr:      resq 1
    .guards_ok: resq 1
endstruc

INITIAL equ 0
READY   equ 1
GRANTED equ 2
FAILED  equ 3
DONE    equ 4

section .bss align=8
header:         resb before_size
completion:     resb acquired_size
base_resident:  resq 1
base_requested: resq 1
expected_seq:   resq 1
batches:        resq 1
phase:          resb 1
grant:          resb 1

section .text
; Default every transition to terminal failure, including a partial frame,
; a denied grant, or any out-of-order entry. No retries after publication.
%macro enter_phase 1
    cld
    cmp byte [phase], %1
    mov byte [phase], FAILED
    jne .fail
%endmacro

q3_baseline:
    sub rsp, 8
    enter_phase INITIAL
    cmp dword [gfx_state], IDLE
    jne .fail
    mov rax, [gfx_tail]
    or rax, [gfx_seq]
    jnz .fail
    mov rax, [q3_seq]
    cmp eax, 1
    jne .fail
    mov [expected_seq], rax
    lea rdi, [base_resident]
    lea rsi, [base_requested]
    call q3_residency
    test rax, rax
    jnz .fail
    mov byte [phase], READY
    add rsp, 8
    ret
.fail:
    mov rax, -EPROTO
    add rsp, 8
    ret

; q3_run has already checked ownership, separation and all shader spans.
; Bind each reported payload to its actual guarded allocation. Accumulate
; the two independently rounded BO extents in R8 (bytes, not KiB).
%macro data_mapping 3
    mov rax, [%1 + kfd_buffer.va]
    test rax, rax
    jz .fail
    test rax, DATA_GUARD - 1
    jnz .fail
    cmp rax, [%1 + kfd_buffer.cpu]
    jne .fail
    add rax, DATA_GUARD
    mov [rbx + %2], rax
    mov rcx, [%1 + kfd_buffer.size]
    mov rax, rcx
    sub rax, 2 * DATA_GUARD
    jbe .fail
    mov edx, eax
    cmp rax, rdx
    jne .fail
    mov [rbx + %3], rax
    add rcx, 4095
    and rcx, -4096
    add r8, rcx
%endmacro

%macro field64 2
    mov rax, [%2]
    mov [rbx + %1], rax
%endmacro
%macro field32 2
    mov eax, [%2]
    mov [rbx + %1], rax
%endmacro

; Called by gfx_submit_dense under EXCLUSIVE after the queue's mfence.
; RDI points to the first PM4 packet, RSI counts dwords excluding NOPs.
q3_before:
    push rbx
    push r12
    push r13
    push r14
    push r15
    enter_phase READY
    cmp dword [gfx_state], EXCLUSIVE
    jne .fail
    lea rbx, [header]
    mov r12, rdi
    mov r13, rsi
    field64 before.seq, q3_seq
    test eax, eax
    jz .fail
    cmp rax, [expected_seq]
    jne .fail

    ; A full step is 479 one-stage calls. Greedy appends one two-stage
    ; Argmax. Check the entire 64-bit PM4 count, not just its low dword.
    field32 before.calls, q3_count
    sub eax, FULL_CALLS
    cmp eax, 1
    ja .fail
    lea eax, [rax * 2 + FULL_CALLS]
    mov [rbx + before.launches], rax
    imul edx, eax, DISPATCH_DW
    add edx, FENCE_DW
    cmp r13, rdx
    jne .fail

    ; Reservation uses conservative 64/16 budgets; the tail advances by
    ; the actual 57/8 packet lengths plus any full physical ring suffix.
    mov rdx, [completion + acquired.tail]
    cmp rdx, [gfx_tail]
    jne .fail
    mov esi, edx
    and esi, RING_MASK
    mov rdi, [gfx_ring]
    lea rdi, [rdi + rsi * 4]
    mov ecx, RING_DW
    sub ecx, esi
    shl eax, 6
    add eax, 16
    mov qword [rbx + before.pad], 0
    cmp ecx, eax
    jae .contiguous
    mov [rbx + before.pad], rcx
    add rdx, rcx
    jc .fail
    mov eax, NOP_DW
    repe scasd
    jne .fail
    mov rdi, [gfx_ring]
.contiguous:
    cmp rdi, r12
    jne .fail
    add rdx, r13
    jc .fail
    mov r15, rdx

    xor r8d, r8d
    data_mapping q3_weights, before.weights_va, before.weight_bytes
    data_mapping q3_arena, before.arena_va, before.arena_floats
    test eax, 3
    jnz .fail
    shr qword [rbx + before.arena_floats], 2
    ; Keep the required KiB across the syscall-backed residency sample.
    mov r14, r8
    shr r14, 10
    lea rdi, [rbx + before.resident]
    lea rsi, [rbx + before.requested]
    call q3_residency
    test rax, rax
    jnz .fail
    mov rax, [base_resident]
    sub [rbx + before.resident], rax
    jc .fail
    cmp [rbx + before.resident], r14
    jb .fail
    mov rax, [base_requested]
    sub [rbx + before.requested], rax
    jc .fail
    cmp [rbx + before.requested], r14
    jb .fail

    field64 before.signal_va, gfx_signal
    mov rcx, rax
    field64 before.signal, rcx
    test rax, rax
    jnz .fail
    field32 before.ticket, rcx + SYNC_OFFSET
    test eax, eax
    jnz .fail
    field64 before.ptrs_va, gfx_wptr
    field64 before.wptr, rax
    cmp rax, [completion + acquired.tail]
    jne .fail
    ; Check the destination and immediate in the final 8-DW RELEASE_MEM.
    cmp [r12 + r13 * 4 - 5 * 4], rcx
    jne .fail
    mov rax, [rbx + before.seq]
    cmp [r12 + r13 * 4 - 3 * 4], rax
    jne .fail

    cmp dword [q3_wire], 0
    je .granted
    jl .fail
    mov rax, [gfx_rptr]
    field32 before.rptr, rax
    field64 before.hdp_va, gfx_hdp
    field64 before.args_va, gfx_args
    field64 before.eop_va, gfx_eop
    field64 before.cwsr_va, gfx_cwsr
    field64 before.ring_va, gfx_ring
    mov qword [rbx + before.ring_bytes], RING_BYTES
    field32 before.queue_id, gfx_queue_id
    field32 before.gpu_id, gfx_info + gfx_device.gpu_id
    field32 before.minor, gfx_info + gfx_device.drm_minor
    field32 before.cwsr_size, gfx_info + gfx_device.cwsr_size
    field32 before.ctl_stack, gfx_info + gfx_device.ctl_stack_size
    field32 before.cwsr_total, gfx_info + gfx_device.cwsr_total
    field32 before.kfd_major, gfx_kfd_major
    field32 before.kfd_minor, gfx_kfd_minor
    field64 before.doorbell_va, gfx_doorbell
    lea rdx, [q3_images]
    xor ecx, ecx
.image:
    mov rax, [rdx + kfd_buffer.va]
    mov [rbx + before.code + rcx * 8], rax
    mov rax, [rdx + kfd_buffer.size]
    sub rax, KFD_CODE_GUARD
    mov [rbx + before.blobs + rcx * 8], rax
    add rdx, kfd_buffer_size
    inc ecx
    cmp ecx, IMAGE_COUNT
    jb .image

    mov edi, [q3_wire]
    mov rsi, rbx
    mov edx, before_size
    call q3_write
    test rax, rax
    jnz .fail
    mov edi, [q3_wire]
    lea rsi, [q3_calls]
    imul edx, [rbx + before.calls], CALL_BYTES
    call q3_write
    test rax, rax
    jnz .fail
    mov edi, [q3_wire]
    mov rsi, [rbx + before.args_va]
    imul edx, [rbx + before.launches], KFD_KERNARG_SIZE
    call q3_write
    test rax, rax
    jnz .fail
    mov edi, [q3_wire]
    mov rsi, r12
    lea rdx, [r13 * 4]
    call q3_write
    test rax, rax
    jnz .fail
    xor edi, edi
    lea rsi, [grant]
    mov edx, 1
    call q3_read
    test rax, rax
    jnz .fail
    cmp byte [grant], 'G'
    jne .fail
.granted:
    mov [completion + acquired.tail], r15
    mov byte [phase], GRANTED
    xor eax, eax
    jmp .out
.fail:
    mov rax, -EPROTO
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; session.asm calls only after wait, HDP acquire, both VRAM guard pairs
; and q3_check_images. RPTR is evidence of progress, never completion.
q3_acquired:
    push rbx
    enter_phase GRANTED
    cmp dword [gfx_state], IDLE
    jne .fail
    lea rbx, [completion]
    field64 acquired.seq, q3_seq
    cmp rax, [expected_seq]
    jne .fail
    cmp rax, [gfx_seq]
    jne .fail
    mov rcx, [gfx_signal]
    field64 acquired.signal, rcx
    cmp rax, [expected_seq]
    jne .fail
    field32 acquired.ticket, rcx + SYNC_OFFSET
    cmp rax, [header + before.launches]
    jne .fail
    mov rax, [gfx_wptr]
    field64 acquired.wptr, rax
    cmp rax, [rbx + acquired.tail]
    jne .fail
    cmp rax, [gfx_tail]
    jne .fail
    mov edi, [q3_wire]
    test edi, edi
    jz .complete
    mov rax, [gfx_rptr]
    field32 acquired.rptr, rax
    mov qword [rbx + acquired.guards_ok], 1
    mov rsi, rbx
    mov edx, acquired_size
    call q3_write
    test rax, rax
    jnz .fail
.complete:
    inc qword [expected_seq]
    inc qword [batches]
    mov byte [phase], READY
    xor eax, eax
    pop rbx
    ret
.fail:
    mov rax, -EPROTO
    pop rbx
    ret

q3_closed:
    sub rsp, 8
    enter_phase READY
    cmp dword [gfx_state], CLOSED
    jne .fail
    cmp qword [batches], 0
    je .fail
    mov rax, [expected_seq]
    cmp rax, [q3_seq]
    jne .fail
    mov eax, [kfd_error_stage]
    or eax, [kfd_cleanup_stage]
    or rax, [kfd_cleanup_errno]
    jnz .fail
    mov edi, [q3_wire]
    test edi, edi
    jz .closed
    lea rsi, [batches]
    mov edx, 8
    call q3_write
    test rax, rax
    jnz .fail
.closed:
    mov byte [phase], DONE
    xor eax, eax
    add rsp, 8
    ret
.fail:
    mov rax, -EPROTO
    add rsp, 8
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

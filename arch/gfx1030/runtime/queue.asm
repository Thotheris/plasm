bits 64
default rel
%define KFD_IMPLEMENTATION
%include "runtime/kfd.inc"
%include "build/kernels.inc"

extern gfx_state, kfd_error_stage, gfx_seq, gfx_tail
extern gfx_ring, gfx_wptr, gfx_rptr, gfx_doorbell, gfx_signal, gfx_args
extern gfx_image_owned, gfx_dispatch, gfx_fence, gfx_sys
global kfd_begin, kfd_wait
%ifdef N8_TRACE
extern bench_sampling, bench_observe
%endif
%ifdef DENSE
%ifdef N4
    %error Dense and diagnostic queues cannot share a ring
%endif
extern q3_images
global gfx_emit_dense:function hidden
global gfx_submit_dense:function hidden
%define AUDITED_BATCH
%else
extern gfx_output_owned
global kfd_emit, kfd_submit
global gfx_submit_fence
global gfx_submit_smoke:function hidden
global gfx_index_blob:data hidden
global gfx_index_end:data hidden
%endif

EBUSY           equ 16
EINVAL          equ 22
EAGAIN          equ 11
EOVERFLOW       equ 75
ETIMEDOUT       equ 110
CLOCK_MONOTONIC equ 1
SYS_clock_gettime equ 228

DISPATCH_DW     equ 64              ; upper bounds, not packet strides
FENCE_DW        equ 16
NOP_DW          equ 0xffff1000      ; PACKET3 NOP with count -1
%ifndef DENSE
INDEX_GROUPS    equ 4
INDEX_LOCAL     equ 64
OUTPUT_BYTES    equ INDEX_GROUPS * INDEX_LOCAL * 4

section .rodata align=256
; The build verifies the linked gfx1030 image before assembling this object.
; Compare descriptor, padding and instructions, not just the entry offset.
gfx_index_blob: incbin "build/k_index.bin"
gfx_index_end:
INDEX_BYTES equ gfx_index_end - gfx_index_blob

%ifdef N4
%define AUDITED_BATCH
extern gfx_data_owned
global gfx_emit_vram:function hidden
global gfx_submit_vram:function hidden
global gfx_vram_blob:data hidden
global gfx_vram_end:data hidden
align 256
gfx_vram_blob: incbin "build/k_vram.bin"
gfx_vram_end:
VRAM_BYTES equ gfx_vram_end - gfx_vram_blob
VRAM_BATCH_DW equ 2 * 57 + 8
%endif
%endif

section .bss align=8
; Private to a recording. Reinitialized by each successful reservation.
cursor:     resq 1                  ; next CPU write address
ring_base:  resq 1                  ; monotonic dword number at ring[0]
reserved:   resd 1
emitted:    resd 1
%ifdef AUDITED_BATCH
batch_start: resq 1                 ; first packet after any wrap padding
%endif
%ifdef N4
vram_code:   resq 1
vram_target: resq 1                 ; producer destination = consumer source
vram_size:   resd 1                 ; nonzero only for a VRAM recording
%endif

section .text
; Claim just this operation. A competing call must not discard the batch or
; release someone else's claim. The public ABI still requires serialization.
%macro claim 2
    mov eax, %1
    mov edx, EXCLUSIVE
    lock cmpxchg [gfx_state], edx
    je %%claimed
    mov rax, -EBUSY
    mov edx, %2
    xor ecx, ecx
    jmp fail
%%claimed:
%endmacro

; RAX = -errno, EDX = operation, ECX = next state or zero if not claimed.
fail:
    mov r8, rax
    xor eax, eax
    lock cmpxchg [kfd_error_stage], edx
    test ecx, ecx
    jz .return
    mov [gfx_state], ecx
.return:
    mov rax, r8
    ret

; Check non-null lower-half CPU (47 bits) / GPU (48 bits) spans by
; subtraction, including the complete last byte. Caller-provided host
; objects must be mapped for the call; the GPU BOs also need ownership.
; Arguments: base register, length, address bits, alignment, failure label.
%macro span 5
    cmp %1, 4096
    jb %5
%if %4 > 1
    test %1, %4 - 1
    jnz %5
%endif
    mov rax, 1 << %3
    sub rax, %1
    jc %5
    cmp rax, %2
    jb %5
%endmacro

kfd_begin:
    claim IDLE, KFD_STAGE_BEGIN
%ifdef DENSE
    test edi, edi
    jz .invalid
%endif
    cmp edi, MAX_LAUNCHES
    ja .invalid
    cmp qword [gfx_seq], -1
    je .overflow

    mov rsi, [gfx_ring]
    span rsi, RING_BYTES, 47, 4, .invalid
    mov rsi, [gfx_signal]
    span rsi, SYNC_OFFSET + 4, 47, 8, .invalid
    mov rsi, [gfx_wptr]
    span rsi, 8, 47, 8, .invalid
    mov rsi, [gfx_doorbell]
    span rsi, 8, 47, 8, .invalid
    test edi, edi
    jz .no_args
    mov esi, edi
    imul esi, KFD_KERNARG_SIZE
    mov rdx, [gfx_args]
    span rdx, rsi, 47, 16, .invalid
.no_args:
    mov rsi, [gfx_rptr]
    span rsi, 4, 47, 4, .invalid

    ; If the worst case crosses the end, account for the entire suffix
    ; before writing a single NOP. The fence ends the contiguous region.
    mov r8, [gfx_tail]
    mov r9d, r8d
    and r9d, RING_MASK
    imul edx, edi, DISPATCH_DW
    add edx, FENCE_DW
    mov ecx, RING_DW
    sub ecx, r9d
    cmp edx, ecx
    ja .wrap
    xor ecx, ecx
.wrap:
    add edx, ecx                    ; total reservation including padding
    mov rax, r8
    add rax, rdx
    jc .overflow

    ; Linux c03c1a14507d kfd_mqd_manager_v10.c: PM4 queue size is in
    ; dwords and non-AQL wptr_shift is zero. RPTR reports a ring position;
    ; extend it to tail - ((tail - rptr) mod RING_DW). Leaving one dword
    ; empty makes that extension unique, including across 32-bit rollover.
    mov r10d, 256
.poll:
    mov eax, r8d
    sub eax, [rsi]
    and eax, RING_MASK
    cmp rax, r8                     ; consumer cannot predate queue creation
    ja .stalled
    add eax, edx
    cmp eax, RING_DW
    jb .space
.stalled:
    pause
    dec r10d
    jnz .poll
    mov rax, -EAGAIN
    jmp .error
.space:
    lfence
    mov [reserved], edi
    mov dword [emitted], 0
    mov rdi, [gfx_ring]
    sub r8, r9
    test ecx, ecx
    jz .start
    lea rdi, [rdi + 4*r9]
    mov eax, NOP_DW
    rep stosd
    add r8, RING_DW
    mov rdi, [gfx_ring]
    xor r9d, r9d
.start:
    lea rdi, [rdi + 4*r9]
    mov [cursor], rdi
    mov [ring_base], r8
%ifdef AUDITED_BATCH
    mov [batch_start], rdi
%endif
%ifdef N4
    mov dword [vram_size], 0
%endif
    mov dword [gfx_state], RECORDING
    xor eax, eax
    ret
.invalid:
    mov rax, -EINVAL
    jmp .error
.overflow:
    mov rax, -EOVERFLOW
.error:
    mov edx, KFD_STAGE_BEGIN
    mov ecx, IDLE
    jmp fail

; Leave launch, image and record in RBX, R12 and R13 for role checks.
%macro claim_launch 0
    claim RECORDING, KFD_STAGE_EMIT
    push rbx
    push r12
    push r13
    mov eax, [emitted]
    cmp eax, [reserved]
    jae .invalid
    mov rbx, rdi
    span rbx, kfd_launch_size, 47, 1, .invalid
    mov r12, [rbx + kfd_launch.image]
    mov r13, [rbx + kfd_launch.kernarg]
    span r13, KFD_KERNARG_SIZE, 47, 1, .invalid
%endmacro

%ifdef DENSE
; q3_run preflights the entire typed batch and compares all nine owned
; images and guards before begin. No allocation or teardown while recording.
; Accept only the actual table entries, not even copies of their descriptors.
gfx_emit_dense:
    claim_launch
    mov eax, [rbx + kfd_launch.groups_x]
    dec eax
    cmp eax, 151936
    jae .invalid
    cmp dword [rbx + kfd_launch.local_x], 32
    jne .invalid
    lea rdi, [q3_images]
    mov ecx, INDEX_K_ARGMAX_S2 + 1
.slot:
    cmp r12, rdi
    je .image
    add rdi, kfd_buffer_size
    dec ecx
    jnz .slot
    jmp .invalid
.image:
    call gfx_image_owned
    test rax, rax
    jnz .invalid
    mov rcx, [r12 + kfd_buffer.size]
    sub rcx, KFD_CODE_GUARD
    jbe .invalid
    cmp rcx, [rbx + kfd_launch.blob_bytes]
    jne .invalid
    mov rax, [r13 + KA_RESERVED]
    or rax, [r13 + KA_RESERVED + 8]
    jz emit_record
.invalid:
%else
; Validate against the entry point's trusted blob, never caller selection.
%macro checked_launch 2-3
    claim_launch
%if %0 = 3
    cmp dword [rbx + kfd_launch.groups_x], %3
    jne .invalid
%endif
    cmp dword [rbx + kfd_launch.local_x], INDEX_LOCAL
    jne .invalid
    cmp qword [rbx + kfd_launch.blob_bytes], %2
    jne .invalid
    span r12, kfd_buffer_size, 47, 1, .invalid
    mov rdi, r12
    call gfx_image_owned
    test rax, rax
    jnz .invalid
    mov rcx, [r12 + kfd_buffer.size]
    cmp rcx, %2 + KFD_CODE_GUARD
    jb .invalid
    mov rdi, [r12 + kfd_buffer.va]
    span rdi, rcx, 48, KFD_CODE_OFFSET, .invalid
    mov rdi, [r12 + kfd_buffer.cpu]
    span rdi, rcx, 47, KFD_CODE_OFFSET, .invalid
    lea rsi, [%1]
    mov ecx, %2
    repe cmpsb
    jne .invalid
    xor eax, eax
    mov ecx, KFD_CODE_GUARD / 8
    repe scasq
    jne .invalid

    mov rax, [r13 + KA_RESERVED]
    or rax, [r13 + KA_RESERVED + 8]
    jnz .invalid
%endmacro

%ifdef N4
gfx_emit_vram:
    checked_launch gfx_vram_blob, VRAM_BYTES
    cmp dword [reserved], 2
    jne .invalid
    mov rax, [r13 + KA_DST]
    or rax, [r13 + KA_Y]
    jnz .invalid
    cmp dword [r13 + KA_POS], 0
    jnz .invalid

    ; Only the three audited shapes. Each iteration covers groups*64
    ; consecutive words, so stride * iterations is the entire BO span.
    mov eax, [rbx + kfd_launch.groups_x]
    mov ecx, 1
    cmp eax, 1
    je .shape
    cmp eax, 16
    je .shape
    cmp eax, 64
    jne .invalid
    mov ecx, 64
.shape:
    shl eax, 8
    cmp [r13 + KA_M], eax
    jne .invalid
    cmp [r13 + KA_N], ecx
    jne .invalid
    imul eax, ecx
    mov rdx, [r12 + kfd_buffer.va]
    mov r12d, eax
    mov rdi, [r13 + KA_WEIGHTS]
    span rdi, r12, 48, 4, .invalid
    mov rsi, [r13 + KA_ARENA]
    span rsi, r12, 48, 4, .invalid
    cmp dword [emitted], 0
    jne .consumer
    cmp dword [r13 + KA_AUX], 0xa53cc35a
    jne .invalid
    mov [vram_code], rdx
    mov [vram_target], rsi
    mov [vram_size], r12d
    sub rsi, rdi
    jnc .distance
    neg rsi
.distance:
    cmp rsi, r12
    jb .invalid
    mov rsi, r12
    mov edx, KFD_VRAM
    call gfx_data_owned
    test rax, rax
    jnz .invalid
    mov edx, KFD_VRAM
    jmp .destination
.consumer:
    ; Matching the private producer proof also proves live VRAM ownership
    ; of this source: no allocation or teardown while recording.
    cmp r12d, [vram_size]
    jne .invalid
    cmp rdx, [vram_code]
    jne .invalid
    cmp rdi, [vram_target]
    jne .invalid
    cmp dword [r13 + KA_AUX], 0
    jne .invalid
    mov edx, KFD_GTT
.destination:
    mov rdi, [r13 + KA_ARENA]
    mov rsi, r12
    call gfx_data_owned
    test rax, rax
    jz emit_record
.invalid:
    jmp emit_invalid
%endif

kfd_emit:
    checked_launch gfx_index_blob, INDEX_BYTES, INDEX_GROUPS
%ifdef N4
    cmp dword [vram_size], 0
    jne .invalid
%endif
    mov rdi, [r13 + KA_ARENA]
    span rdi, OUTPUT_BYTES, 48, 4, .invalid
    mov esi, OUTPUT_BYTES
    call gfx_output_owned
    test rax, rax
    jz emit_record
.invalid:
%endif
emit_invalid:
    pop r13
    pop r12
    pop rbx
    mov rax, -EINVAL
    mov edx, KFD_STAGE_EMIT
    mov ecx, IDLE                   ; abandon the whole unpublished batch
    jmp fail

emit_record:
    mov edx, [emitted]
    lea r8d, [rdx + 1]               ; one-based ticket for this release/wait
    imul edx, KFD_KERNARG_SIZE
    add rdx, [gfx_args]
    mov rdi, rdx
    mov rsi, r13
    mov ecx, KFD_KERNARG_SIZE / 8
    rep movsq
    mov rdi, [cursor]
    mov rsi, rbx
    mov rcx, [gfx_signal]
    add rcx, SYNC_OFFSET
    call gfx_dispatch
    mov [cursor], rax
    inc dword [emitted]
    pop r13
    pop r12
    pop rbx
    mov dword [gfx_state], RECORDING
    xor eax, eax
    ret

%ifdef DENSE
; Only q3_run submits here. The supervisor sequence spans queue lifetimes;
; a newly opened queue need not begin at the process's original ticket.
gfx_submit_dense:
    mov r8, rdx
    claim RECORDING, KFD_STAGE_SUBMIT
    span r8, 1, 47, 1, submit_invalid
    mov eax, [emitted]
    cmp eax, [reserved]
    jne submit_invalid
    cmp rsi, [gfx_seq]
    jbe submit_invalid
%else
%ifdef N4
; Unlike the virgin-queue diagnostics, allow successive acquired batches.
gfx_submit_vram:
    mov r8, rdx
    claim RECORDING, KFD_STAGE_SUBMIT
    span r8, 1, 47, 1, submit_invalid
    cmp dword [vram_size], 0
    je submit_invalid
    cmp dword [reserved], 2
    jne submit_invalid
    cmp dword [emitted], 2
    jne submit_invalid
    test esi, esi
    jz submit_invalid
    mov rax, rsi
    shr rax, 32
    jz submit_invalid
    mov rax, [gfx_seq]
    test rax, rax
    jz .first
    inc rax
    cmp rsi, rax
    jne submit_invalid
    jmp submit_fence
.first:
    cmp qword [gfx_tail], 0
    jne submit_invalid
    jmp submit_fence
%endif

; Private diagnostics: (out, sequence, before). Only k_index can pass
; kfd_emit. Require the exact stage's complete recording at ring[0].
gfx_submit_fence:
    xor r9d, r9d
    jmp submit_diagnostic
gfx_submit_smoke:
    mov r9d, 1
submit_diagnostic:
    mov r8, rdx                     ; claim uses EDX
    claim RECORDING, KFD_STAGE_SUBMIT
    span r8, 1, 47, 1, submit_invalid
    test rsi, rsi
    jz submit_invalid
    mov rax, [gfx_seq]
    or rax, [gfx_tail]
    jnz submit_invalid
    cmp [reserved], r9d
    jne submit_invalid
    cmp [emitted], r9d
    jne submit_invalid
    jmp submit_fence

kfd_submit:
    claim RECORDING, KFD_STAGE_SUBMIT
%ifdef N4
    cmp dword [vram_size], 0
    jne submit_invalid
%endif
    mov eax, [emitted]
    cmp eax, [reserved]
    jne submit_invalid
    mov rsi, [gfx_seq]
    inc rsi
    xor r8d, r8d                    ; normal submission has no callback
%endif

submit_fence:
    span rdi, 8, 47, 1, submit_invalid
    push rdi
    push rsi
    push r8
    mov rdx, rsi
    mov rdi, [cursor]
    mov rsi, [gfx_signal]
    mov qword [rsi], 0              ; poison: a published sequence is nonzero
    mov dword [rsi + SYNC_OFFSET], 0 ; no ticket from a previous batch can match
    call gfx_fence
    pop r8
%ifdef AUDITED_BATCH
    mov rsi, rax
    sub rsi, [batch_start]
%ifdef DENSE
    imul edx, [emitted], 57
    lea rdx, [rdx * 4 + 8 * 4]
    cmp rsi, rdx                    ; exact byte span, before rounding to DW
%else
    cmp dword [vram_size], 0
    je .count_ok
    cmp rsi, VRAM_BATCH_DW * 4
%endif
    je .count_ok
    mov rax, -EINVAL
    jmp .cancel
.count_ok:
    shr rsi, 2
%endif

    ; Derive the new counter from actual packet ends, never the budget.
    ; An end exactly at the physical boundary advances to the next lap.
    sub rax, [gfx_ring]
    shr rax, 2
    add rax, [ring_base]
%ifndef DENSE
    test r8, r8
    jz .publish
%endif
    push rax
%ifdef AUDITED_BATCH
    mov rdi, [batch_start]          ; callback sees packets, not wrap padding
%else
    mov rdi, [gfx_ring]
    mov rsi, rax                    ; on the virgin queue, tail = DW count
%endif
    mfence                          ; read back the actual GTT stores
    call r8                         ; before(words, count), still EXCLUSIVE
    pop rcx
    test rax, rax
    js .cancel
%ifdef DENSE
    jz .publish_granted
    mov rax, -EINVAL                ; only an explicit zero grants publication
    jmp .cancel
.publish_granted:
%endif
    mov rax, rcx
.publish:
    pop rsi
    pop rdi
    mov rcx, [gfx_wptr]
    mov rdx, [gfx_doorbell]
    sfence                          ; args, poison and PM4 before polled wptr
    mov [rcx], rax
    sfence                          ; wptr before the 64-bit doorbell
    mov [rdx], rax
    sfence
    mov [gfx_tail], rax
    mov [gfx_seq], rsi
    mov [rdi], rsi
    mov dword [gfx_state], SUBMITTED
    xor eax, eax
    ret
.cancel:
    add rsp, 16                     ; discard sequence and output pointer
    jmp submit_error
submit_invalid:
    mov rax, -EINVAL
submit_error:
    mov edx, KFD_STAGE_SUBMIT
    mov ecx, IDLE
    jmp fail

kfd_wait:
    claim SUBMITTED, KFD_STAGE_WAIT
    cmp rdi, [gfx_seq]
    jne .wrong_fence
    mov r8, [gfx_signal]
    mov r9, rdi
    cmp [r8], r9
    je .complete

    ; gfx_sys preserves all but RAX/RCX/R11. Keep the absolute deadline
    ; as (sec, nsec) to avoid converting an arbitrary uptime to nanoseconds.
    sub rsp, 24
    mov edi, CLOCK_MONOTONIC
    mov rsi, rsp
    mov eax, SYS_clock_gettime
    call gfx_sys
    test rax, rax
    js .uncertain
    mov r10, [rsp]
    add r10, 2
    jo .overflow
    mov rdx, [rsp + 8]
.poll:
    mov ecx, 128
.spin:
    pause
%ifdef N8_TRACE
    ; Diagnostic only: sample the coherent progress word, never results.
    ; The exact fence comparison below remains the sole completion test.
    cmp dword [bench_sampling], 1
    jne .check_fence
    mov eax, [r8 + SYNC_OFFSET]
    call bench_observe              ; clobbers only RAX, R11 and flags
.check_fence:
%endif
    cmp [r8], r9
    je .check_time
    dec ecx
    jnz .spin
.check_time:
    mov [rsp + 16], ecx             ; nonzero only on an exact match, across gfx_sys
    mov eax, SYS_clock_gettime
    call gfx_sys
    test rax, rax
    js .uncertain
    cmp [rsp], r10
    jl .in_time
    jg .expired
    cmp [rsp + 8], rdx
    jb .in_time
.expired:
    mov rax, -ETIMEDOUT
    jmp .uncertain
.overflow:
    mov rax, -EOVERFLOW
.uncertain:
    add rsp, 24
    mov edx, KFD_STAGE_WAIT
    mov ecx, POISONED
    jmp fail
.wrong_fence:
    mov rax, -EINVAL
    mov edx, KFD_STAGE_WAIT
    mov ecx, SUBMITTED              ; the actual fence still needs draining
    jmp fail
.in_time:
    cmp dword [rsp + 16], 0
    je .poll
    add rsp, 24
.complete:
    lfence                          ; acquire coherent results, not RPTR
    mov dword [gfx_state], IDLE
    xor eax, eax
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

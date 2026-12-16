bits 64
default rel
%define KFD_IMPLEMENTATION
%include "runtime/kfd.inc"
%include "build/kernels.inc"

extern kfd_alloc, kfd_begin, kfd_wait
extern gfx_state, gfx_seq, gfx_image_owned, gfx_data_owned
extern gfx_emit_dense, gfx_submit_dense, q3_validate
global q3_images:data
global q3_load:function, q3_check_images:function, q3_run:function

EINVAL      equ 22
EBUSY       equ 16
DATA_GUARD  equ 4096
IMAGE_COUNT equ INDEX_K_INDEX      ; smoke follows all engine stages

struc q3_call
    .op:   resd 1
    .args: resd 8
endstruc

section .rodata align=256
GFX1030_TABLES
GFX1030_BLOBS

section .bss align=8
q3_images: resb IMAGE_COUNT * kfd_buffer_size

section .text
; The BO stack owns all allocations, even if a later allocation fails.
q3_load:
    push rbx
    push r12
    push r13
    lea rbx, [q3_images]
    lea r12, [dense_blobs]
    xor r13d, r13d
.next:
    mov edi, [r12 + r13*8 + 4]
    add rdi, KFD_CODE_GUARD
    mov esi, KFD_GTT | KFD_EXEC
    mov rdx, rbx
    call kfd_alloc
    test rax, rax
    jnz .out
    mov rdi, [rbx + kfd_buffer.cpu]
    mov esi, [r12 + r13*8]
    add rsi, r12
    mov ecx, [r12 + r13*8 + 4]
    rep movsb
    mov ecx, KFD_CODE_GUARD / 8
    rep stosq                       ; RAX = 0 from kfd_alloc
    add rbx, kfd_buffer_size
    inc r13d
    cmp r13d, IMAGE_COUNT
    jb .next
    mfence                          ; complete uploads before readback
.out:
    pop r13
    pop r12
    pop rbx
    ret

; Never inspect a stale mapping before checking its live allocation. Like
; the rest of the session, uploads, validation and submission are serialized.
q3_check_images:
    cmp dword [gfx_state], IDLE
    jne .busy
    push rbx
    push r12
    push r13
    lea rbx, [q3_images]
    lea r12, [dense_blobs]
    xor r13d, r13d
.next:
    mov rdi, rbx
    call gfx_image_owned
    test rax, rax
    jnz .out
    mov ecx, [r12 + r13*8 + 4]
    lea rdx, [rcx + KFD_CODE_GUARD]
    cmp [rbx + kfd_buffer.size], rdx
    jne .invalid
    mov rdi, [rbx + kfd_buffer.cpu]
    mov esi, [r12 + r13*8]
    add rsi, r12
    repe cmpsb
    jne .invalid
    mov ecx, KFD_CODE_GUARD / 8
    repe scasq                      ; RAX = 0 from gfx_image_owned
    jne .invalid
    add rbx, kfd_buffer_size
    inc r13d
    cmp r13d, IMAGE_COUNT
    jb .next
    jmp .out
.invalid:
    mov rax, -EINVAL
.out:
    pop r13
    pop r12
    pop rbx
    ret
.busy:
    mov rax, -EBUSY
    ret

; Host objects must be mapped by the caller. Reject null and wrapping spans.
%macro host_span 3
    cmp %1, 4096
    jb %3
    mov rax, 1 << 47
    sub rax, %1
    jc %3
    cmp rax, %2
    jb %3
%endmacro

; RDI = descriptor, RSI = slot for payload VA. Return payload bytes or -errno.
; The queue owns the full guarded range; shader offsets are 32-bit bytes.
data_view:
    host_span rdi, kfd_buffer_size, .invalid
    mov r8, [rdi + kfd_buffer.va]
    cmp r8, [rdi + kfd_buffer.cpu]
    jne .invalid
    test r8, DATA_GUARD - 1
    jnz .invalid
    mov rcx, [rdi + kfd_buffer.size]
    sub rcx, DATA_GUARD * 2
    jbe .invalid
    mov eax, ecx
    cmp rax, rcx
    jne .invalid
    push rax
    lea rax, [r8 + DATA_GUARD]
    mov [rsi], rax
    mov rsi, [rdi + kfd_buffer.size]
    mov rdi, r8
    mov edx, KFD_VRAM
    call gfx_data_owned
    pop rcx
    test rax, rax
    cmovz rax, rcx
    ret
.invalid:
    mov rax, -EINVAL
    ret

; One reusable launch and record: emit copies the record to a distinct
; queue slot before returning. Nothing is allocated during recording.
struc batch
    .args:   resb KFD_KERNARG_SIZE
    .launch: resb kfd_launch_size
    .seq:    resq 1
    .before: resq 1
    .fence:  resq 1
    .calls:  resq 1
endstruc

q3_run:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, batch_size
    test r9, r9
    jz .invalid
    cmp r8, [gfx_seq]
    jbe .invalid
    test esi, esi
    jz .invalid
    cmp esi, MAX_LAUNCHES
    ja .invalid
    imul esi, q3_call_size
    host_span rdi, rsi, .invalid
    mov [rsp + batch.seq], r8
    mov [rsp + batch.before], r9
    mov [rsp + batch.calls], rdi
    mov rbx, rdi
    lea r12, [rdi + rsi]
    mov r15, rcx
    mov rdi, rdx
    lea rsi, [rsp + batch.args + KA_WEIGHTS]
    call data_view
    test rax, rax
    js .out
    mov r14, rax
    mov rdi, r15
    lea rsi, [rsp + batch.args + KA_ARENA]
    call data_view
    test rax, rax
    js .out
    test eax, 3
    jnz .invalid
    mov r15, rax

    ; Distinct data roles, including both pairs of guards. Compare the
    ; distance between payload bases with the lower buffer's full size.
    mov rdx, [rsp + batch.args + KA_WEIGHTS]
    sub rdx, [rsp + batch.args + KA_ARENA]
    jnc .distance
    neg rdx
    mov rax, r14
.distance:
    add rax, DATA_GUARD * 2
    cmp rdx, rax
    jb .invalid
    shr r15, 2                      ; arena floats

    ; Pass one validates every call (including the op ID) and counts the
    ; generated stage ranges. No ring or argument slots touched on rejection.
    xor r13d, r13d
.validate:
    mov rdi, rbx
    mov rsi, r14
    mov rdx, r15
    call q3_validate
    test rax, rax
    jnz .out
    mov eax, [rbx + q3_call.op]
    lea rcx, [op_first]
    mov edx, [rcx + rax*4 + 4]
    sub edx, [rcx + rax*4]
    add r13d, edx
    cmp r13d, MAX_LAUNCHES
    ja .invalid
    add rbx, q3_call_size
    cmp rbx, r12
    jb .validate
    call q3_check_images
    test rax, rax
    jnz .out
    mov edi, r13d
    call kfd_begin
    test rax, rax
    jnz .out

    ; Pass two expands each immutable call in order. Both Argmax stages
    ; receive identical arguments and differ only in code and grid.
    lea r15, [rsp + batch.launch]
    lea rax, [rsp + batch.args]
    mov [r15 + kfd_launch.kernarg], rax
    pxor xmm0, xmm0
    movdqa [rsp + batch.args + KA_RESERVED], xmm0
    mov rbx, [rsp + batch.calls]
.next_call:
    movdqu xmm0, [rbx + q3_call.args]
    movdqu xmm1, [rbx + q3_call.args + 16]
    movdqa [rsp + batch.args + KA_DST], xmm0
    movdqa [rsp + batch.args + KA_DST + 16], xmm1
    mov eax, [rbx + q3_call.op]
    lea rcx, [op_first]
    mov r13d, [rcx + rax*4]
    mov r14d, [rcx + rax*4 + 4]
.stage:
    lea rcx, [q3_images]
    imul eax, r13d, kfd_buffer_size
    add rax, rcx
    mov [r15 + kfd_launch.image], rax
    lea rcx, [dense_blobs]
    mov eax, [rcx + r13*8 + 4]
    mov [r15 + kfd_launch.blob_bytes], rax
    lea rcx, [kernel_info]
    imul eax, r13d, KI_SIZE
    mov edx, [rcx + rax + KI_LOCAL]
    mov [r15 + kfd_launch.local_x], edx
    mov ecx, [rcx + rax + KI_GRID]
    mov eax, [rsp + batch.args + KA_M]
    cmp ecx, GRID_ROWS
    je .emit
    mov eax, ARGMAX_GROUPS
    cmp ecx, GRID_ARGMAX_GROUPS
    je .emit
    mov eax, 1
    cmp ecx, GRID_ONE
    je .emit
    ; Blocks have exact multiples of 32; tiles may have a final tail.
    mov eax, [rsp + batch.args + KA_N]
    cmp ecx, GRID_BLOCKS
    je .blocks
    cmp ecx, GRID_TILES
    jne .invalid
    add eax, 31
.blocks:
    shr eax, 5
.emit:
    mov [r15 + kfd_launch.groups_x], eax
    mov rdi, r15
    call gfx_emit_dense
    test rax, rax
    jnz .out
    inc r13d
    cmp r13d, r14d
    jb .stage
    add rbx, q3_call_size
    cmp rbx, r12
    jb .next_call

    lea rdi, [rsp + batch.fence]
    mov rsi, [rsp + batch.seq]
    mov rdx, [rsp + batch.before]
    call gfx_submit_dense
    test rax, rax
    jnz .out
    mov rdi, [rsp + batch.fence]
    call kfd_wait
    jmp .out
.invalid:
    mov rax, -EINVAL
.out:
    add rsp, batch_size
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

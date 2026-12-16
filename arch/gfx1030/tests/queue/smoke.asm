bits 64
default rel
%include "runtime/kfd.inc"
%include "build/kernels.inc"

extern gfx_index_blob, gfx_index_end, gfx_args
global smoke_prepare, smoke_validate, smoke_image, smoke_output

EIO             equ 5
INDEX_GROUPS    equ 4
INDEX_LOCAL     equ 64
PAYLOAD_WORDS   equ INDEX_GROUPS * INDEX_LOCAL
OUTPUT_WORDS    equ 4096 / 4
GUARD_WORDS     equ (OUTPUT_WORDS - PAYLOAD_WORDS) / 2
POISON          equ 0xa5a5a5a5
BIAS            equ 0x1000

section .bss align=16
expected:     resb KERNARG_SIZE      ; CPU-only source, retained across the wait
smoke_image:  resb kfd_buffer_size
smoke_output: resb kfd_buffer_size

section .text
; The caller owns the session and closes it even on partial preparation.
smoke_prepare:
    sub rsp, kfd_launch_size + 8
    lea rdi, [gfx_index_end]
    lea rax, [gfx_index_blob]
    sub rdi, rax
    mov [rsp + kfd_launch.blob_bytes], rdi
    add rdi, KFD_CODE_GUARD
    mov esi, KFD_GTT | KFD_EXEC
    lea rdx, [smoke_image]
    mov [rsp + kfd_launch.image], rdx
    call kfd_alloc
    test rax, rax
    jnz .return

    mov edi, OUTPUT_WORDS * 4
    mov esi, KFD_GTT
    lea rdx, [smoke_output]
    call kfd_alloc
    test rax, rax
    jnz .return

    mov rdi, [smoke_image + kfd_buffer.cpu]
    lea rsi, [gfx_index_blob]
    mov rcx, [rsp + kfd_launch.blob_bytes]
    rep movsb
    xor eax, eax
    mov ecx, KFD_CODE_GUARD / 8
    rep stosq

    mov rdi, [smoke_output + kfd_buffer.cpu]
    mov eax, POISON
    mov ecx, OUTPUT_WORDS
    rep stosd

    lea rdi, [expected]
    mov [rsp + kfd_launch.kernarg], rdi
    xor eax, eax
    mov ecx, KERNARG_SIZE / 8
    rep stosq
    mov rax, [smoke_output + kfd_buffer.va]
    add rax, GUARD_WORDS * 4
    mov [expected + KA_ARENA], rax
    mov dword [expected + KA_AUX], BIAS
    mov dword [rsp + kfd_launch.groups_x], INDEX_GROUPS
    mov dword [rsp + kfd_launch.local_x], INDEX_LOCAL

    mov edi, 1
    call kfd_begin
    test rax, rax
    jnz .return
    mov rdi, rsp
    call kfd_emit
.return:
    add rsp, kfd_launch_size + 8
    ret

; Only before publication (0) or after kfd_wait acquired completion (1).
smoke_validate:
    mov edx, edi
    mov rdi, [smoke_image + kfd_buffer.cpu]
    lea rsi, [gfx_index_blob]
    lea rcx, [gfx_index_end]
    sub rcx, rsi
    repe cmpsb
    jne .mismatch
    xor eax, eax
    mov ecx, KFD_CODE_GUARD / 8
    repe scasq
    jne .mismatch

    ; The dispatch consumes slot zero, not the CPU source passed to emit.
    mov rdi, [gfx_args]
    lea rsi, [expected]
    mov ecx, KERNARG_SIZE / 8
    repe cmpsq
    jne .mismatch

    mov rdi, [smoke_output + kfd_buffer.cpu]
    mov eax, POISON
    mov ecx, OUTPUT_WORDS
    test edx, edx
    jz .check_poison
    mov ecx, GUARD_WORDS
    repe scasd
    jne .mismatch
    mov eax, BIAS
    mov ecx, PAYLOAD_WORDS
.payload:
    scasd
    jne .mismatch
    add eax, 3
    dec ecx
    jnz .payload
    mov eax, POISON
    mov ecx, GUARD_WORDS
.check_poison:
    repe scasd
    jne .mismatch
    xor eax, eax
    ret
.mismatch:
    mov rax, -EIO
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

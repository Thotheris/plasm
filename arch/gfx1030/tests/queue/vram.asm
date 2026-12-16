bits 64
default rel
%include "runtime/kfd.inc"
%include "build/kernels.inc"

extern gfx_vram_blob, gfx_vram_end, gfx_args, gfx_emit_vram
global vram_prepare, vram_record, vram_validate
global vram_image, vram_weights, vram_arena, vram_copy

EIO           equ 5
EINVAL        equ 22
DATA_GUARD    equ 4096
MAX_BYTES     equ 1048576
DATA_BYTES    equ MAX_BYTES + 2 * DATA_GUARD
LOCAL_X       equ 64
XOR_MASK      equ 0xa53cc35a

section .bss align=16
vram_image:    resb kfd_buffer_size
vram_weights:  resb kfd_buffer_size
vram_arena:    resb kfd_buffer_size
vram_copy:     resb kfd_buffer_size
producer:      resb KERNARG_SIZE     ; adjacent CPU-only records retained across wait
consumer:      resb KERNARG_SIZE
recorded:      resd 1

section .text
; The caller closes the session even if only some allocations succeeded.
vram_prepare:
    push rbx
    mov dword [recorded], 0
    lea rbx, [gfx_vram_end]
    lea rax, [gfx_vram_blob]
    sub rbx, rax
    lea rdi, [rbx + KFD_CODE_GUARD]
    mov esi, KFD_GTT | KFD_EXEC
    lea rdx, [vram_image]
    call kfd_alloc
    test rax, rax
    jnz .return

    mov edi, DATA_BYTES
    mov esi, KFD_VRAM
    lea rdx, [vram_weights]
    call kfd_alloc
    test rax, rax
    jnz .return

    mov edi, DATA_BYTES
    mov esi, KFD_VRAM
    lea rdx, [vram_arena]
    call kfd_alloc
    test rax, rax
    jnz .return

    mov edi, DATA_BYTES
    mov esi, KFD_GTT
    lea rdx, [vram_copy]
    call kfd_alloc
    test rax, rax
    jnz .return

    mov rdi, [vram_image + kfd_buffer.cpu]
    lea rsi, [gfx_vram_blob]
    mov rcx, rbx
    rep movsb
    xor eax, eax
    mov ecx, KFD_CODE_GUARD / 8
    rep stosq
.return:
    pop rbx
    ret

; Reserve only approved shapes. Never publish here: the caller must validate
; the actual ring and mappings in the supervised pre-submit callback.
vram_record:
    cmp edi, 256
    je .valid
    cmp edi, 4096
    je .valid
    cmp edi, MAX_BYTES
    jne .invalid
.valid:
    push rbx
    sub rsp, kfd_launch_size
    mov ebx, edi
    mov edi, 2
    call kfd_begin
    test rax, rax
    jnz .return

    mov [recorded], eax
    lea rdi, [producer]
    mov [rsp + kfd_launch.kernarg], rdi
    mov ecx, 2 * KERNARG_SIZE / 8
    rep stosq
    mov rax, [vram_weights + kfd_buffer.va]
    add rax, DATA_GUARD
    mov [producer + KA_WEIGHTS], rax
    mov rax, [vram_arena + kfd_buffer.va]
    add rax, DATA_GUARD
    mov [producer + KA_ARENA], rax
    mov [consumer + KA_WEIGHTS], rax
    mov rax, [vram_copy + kfd_buffer.va]
    add rax, DATA_GUARD
    mov [consumer + KA_ARENA], rax
    mov dword [producer + KA_AUX], XOR_MASK

    ; Each iteration covers groups_x * 64 dwords, at most 64 groups.
    mov eax, 1
    mov edx, ebx
    cmp ebx, MAX_BYTES
    jne .shape
    mov eax, 64
    mov edx, MAX_BYTES / 64
.shape:
    mov [producer + KA_N], eax
    mov [consumer + KA_N], eax
    mov [producer + KA_M], edx
    mov [consumer + KA_M], edx
    shr edx, 8
    mov [rsp + kfd_launch.groups_x], edx
    mov dword [rsp + kfd_launch.local_x], LOCAL_X
    lea rax, [vram_image]
    mov [rsp + kfd_launch.image], rax
    lea rax, [gfx_vram_end]
    lea rdx, [gfx_vram_blob]
    sub rax, rdx
    mov [rsp + kfd_launch.blob_bytes], rax
    mov rdi, rsp
    call gfx_emit_vram
    test rax, rax
    jnz .return
    lea rax, [consumer]
    mov [rsp + kfd_launch.kernarg], rax
    mov rdi, rsp
    call gfx_emit_vram
    test rax, rax
    jnz .return
    mov [recorded], ebx
.return:
    add rsp, kfd_launch_size
    pop rbx
    ret
.invalid:
    mov rax, -EINVAL
    ret

; Only before publication or after acquired completion. A nonzero recorded
; size identifies the exact whitelisted shape of the successful pair.
vram_validate:
    test edi, edi
    jz .invalid
    cmp edi, [recorded]
    jne .invalid
    mov rdi, [vram_image + kfd_buffer.cpu]
    lea rsi, [gfx_vram_blob]
    lea rcx, [gfx_vram_end]
    sub rcx, rsi
    repe cmpsb
    jne .mismatch
    xor eax, eax
    mov ecx, KFD_CODE_GUARD / 8
    repe scasq
    jne .mismatch

    ; Compare both consecutive GPU slots, including all reserved bytes.
    mov rdi, [gfx_args]
    lea rsi, [producer]
    mov ecx, 2 * KERNARG_SIZE / 8
    repe cmpsq
    jne .mismatch
    ret
.invalid:
    mov rax, -EINVAL
    ret
.mismatch:
    mov rax, -EIO
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

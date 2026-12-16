bits 64
default rel
%include "build/kernels.inc"

global q3_validate:function

EINVAL      equ 22
VOCAB       equ 151936
MAX_CONTEXT equ 2048

; q3_call starts with a dword op instead of the two kernarg base pointers.
%define DST [rdi + 4 + KA_DST - KA_DST]
%define X   [rdi + 4 + KA_X   - KA_DST]
%define Y   [rdi + 4 + KA_Y   - KA_DST]
%define W   [rdi + 4 + KA_W   - KA_DST]
%define N   [rdi + 4 + KA_N   - KA_DST]
%define M   [rdi + 4 + KA_M   - KA_DST]
%define POS [rdi + 4 + KA_POS - KA_DST]
%define AUX [rdi + 4 + KA_AUX - KA_DST]

; Keep the half-open output interval in r10:r11. Arena intervals count
; floats; all offset + length calculations widen before addition.
%macro output_span 1
    lea r11, [r10 + %1]
    cmp r11, rdx
    ja .invalid
%endmacro

; Read-only inputs may overlap one another. Only equal-length pointwise
; operations and per-vector normalization/rotation allow an exact alias.
%macro input_span 2-3
    mov eax, %1
    lea rcx, [rax + %2]
    cmp rcx, rdx
    ja .invalid
    cmp rax, r11
    jae %%safe
%ifidni %3, inplace
    cmp rax, r10
    je %%safe
%endif
    cmp rcx, r10
    ja .invalid
%%safe:
%endmacro

section .text
; int64_t q3_validate(call, weight_bytes, arena_floats)
q3_validate:
    test rdi, rdi
    jz .invalid
    mov eax, [rdi]
    cmp eax, OP_COUNT
    jae .invalid
    ; Both shaders' byte offsets and the payload sizes must fit uint32.
    mov ecx, 0xffffffff
    cmp rsi, rcx
    ja .invalid
    cmp rdx, 0x3fffffff
    ja .invalid
    mov r8d, N
    mov r9d, M
    mov r10d, DST
    cmp eax, OP_EMBED
    je .embed
    cmp eax, OP_GEMV
    je .gemv
    cmp eax, OP_NORM
    je .norm
    cmp eax, OP_ROPE
    je .rope
    cmp eax, OP_ATTENTION
    je .attention
    cmp eax, OP_ADD
    je .elementwise
    cmp eax, OP_SWIGLU
    je .elementwise
    cmp eax, OP_ARGMAX
    jne .invalid

    mov eax, Y
    or eax, W
    or eax, POS
    or eax, AUX
    jnz .invalid
    cmp r8d, VOCAB
    jne .invalid
    cmp r9d, ARGMAX_GROUPS
    jne .invalid
    output_span 1 + ARGMAX_GROUPS
    input_span X, r8
    jmp .valid

.elementwise:
    mov eax, W
    or eax, r9d
    or eax, POS
    or eax, AUX
    jnz .invalid
    lea eax, [r8 - 1]
    cmp eax, 3072 - 1
    ja .invalid
    output_span r8
    input_span X, r8, inplace
    input_span Y, r8, inplace
    jmp .valid

.embed:
    mov eax, X
    or eax, r9d
    jnz .invalid
    mov ecx, POS
    cmp ecx, VOCAB
    jae .invalid
    inc ecx                         ; through the selected row, inclusive
    output_span r8
    jmp .packed
.gemv:
    cmp dword POS, 0
    jne .invalid
    lea eax, [r9 - 1]
    cmp eax, VOCAB - 1
    ja .invalid
    output_span r9
    input_span X, r8
    mov ecx, r9d
.packed:
    mov eax, Y
    or eax, AUX
    jnz .invalid
    cmp r8d, 256
    je .q8
    cmp r8d, 1024
    je .q8
    cmp r8d, 2048
    je .q8
    cmp r8d, 3072
    jne .invalid
.q8:
    ; Q8_0: halfword scale followed by 32 signed bytes per block.
    mov eax, W
    test al, 1
    jnz .invalid
    shr r8d, 5
    imul r8, r8, 34
    imul r8, rcx
    add rax, r8
    cmp rax, rsi
    ja .invalid
    jmp .valid

.norm:
    cmp dword POS, 0
    jne .invalid
    mov eax, W
    test al, 3
    jnz .invalid
    lea rax, [rax + 4*r8]           ; one shared FP32 scale vector
    cmp rax, rsi
    ja .invalid
    cmp r8d, 1024
    jne .heads
    cmp r9d, 1
    jne .invalid
    jmp .vectors
.rope:
    cmp dword W, 0
    jne .invalid
    cmp dword POS, MAX_CONTEXT
    jae .invalid
    cmp r10d, X
    jne .invalid
.heads:
    cmp r8d, 128
    jne .invalid
    cmp r9d, 2
    je .vectors
    cmp r9d, 8
    je .vectors
    cmp r9d, 16
    jne .invalid
.vectors:
    mov eax, Y
    or eax, AUX
    jnz .invalid
    imul r9, r8
    output_span r9
    input_span X, r9, inplace
    jmp .valid

.attention:
    cmp dword POS, MAX_CONTEXT
    jae .invalid
    cmp r8d, 64
    jne .model_heads
    cmp r9d, 8
    jne .invalid
    cmp dword AUX, 2
    jne .invalid
    jmp .query
.model_heads:
    cmp r8d, 128
    jne .invalid
    cmp r9d, 16
    jne .invalid
    cmp dword AUX, 8
    jne .invalid
.query:
    imul r9, r8
    output_span r9
    input_span X, r9
    ; K and V each span (pos + 1) * aux * n floats, including time pos.
    ; Only here does W name an arena offset rather than a weight byte.
    mov r9d, AUX
    imul r9, r8
    mov eax, POS
    inc eax
    imul r9, rax
    input_span Y, r9
    input_span W, r9
.valid:
    xor eax, eax
    ret
.invalid:
    mov rax, -EINVAL
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

bits 64
default rel

global q3_tensors:function
global q3_offsets:data

EINVAL       equ 22
PAYLOAD      equ 633495552
COLUMNS      equ 0
ROWS         equ 4
NBYTES       equ 8
NAME_LEN     equ 12
NAME_BYTES   equ 16
ENTRY_SIZE   equ NAME_BYTES + 32

; Descriptor order is the Model / Layer ABI, NOT the order in the file.
; A zero row count denotes an F32 vector. Matrices have one 34-byte
; Q8_0 block per 32 columns; never compute a stride from untrusted dims.
%macro tensor 3
    dd %2, %3
%if %3
    dd (%2 / 32) * 34 * %3
%else
    dd %2 * 4
%endif
    dd %%end - %%name
%%name:
%if layer >= 0
    db 'blk.'
%if layer >= 10
    db '0' + layer / 10
%endif
    db '0' + layer % 10, '.'
%endif
    db %1, '.weight'
%%end:
    times 32 - (%%end - %%name) db 0
%endmacro

section .rodata align=16
profile:
%assign layer -1
    tensor 'token_embd',   1024, 151936
    tensor 'output_norm',  1024, 0
%assign layer 0
%rep 28
    tensor 'attn_norm',    1024, 0
    tensor 'attn_q',       1024, 2048
    tensor 'attn_k',       1024, 1024
    tensor 'attn_v',       1024, 1024
    tensor 'attn_q_norm',   128, 0
    tensor 'attn_k_norm',   128, 0
    tensor 'attn_output',  2048, 1024
    tensor 'ffn_norm',     1024, 0
    tensor 'ffn_gate',     1024, 3072
    tensor 'ffn_up',       1024, 3072
    tensor 'ffn_down',     3072, 1024
%assign layer layer + 1
%endrep
TENSOR_COUNT equ ($ - profile) / ENTRY_SIZE

section .bss align=16
q3_offsets: resd TENSOR_COUNT

section .text
; q3_tensors(cursor after KV, mapped EOF) -> payload pointer or -EINVAL.
; q3_open checks the file size, header budget and u64 count before entry.
; The mmap base is page-aligned, so pointer and file alignment agree.
q3_tensors:
    push rbx
    cld
    mov r10, rdi
    mov r8, rsi
    sub r8, PAYLOAD                 ; only possible payload start
    jc .invalid
    test r8b, 31
    jnz .invalid
    lea r9, [q3_offsets]
    mov rdi, r9
    mov eax, -1                     ; impossible offset marks an unseen name
    mov ecx, TENSOR_COUNT
    rep stosd
    mov ebx, TENSOR_COUNT
.record:
    ; Need u64 name size, name bytes, and at least a rank-one trailer
    ; (u32 rank, u64 columns, u32 type, u64 offset) before the payload.
    mov rcx, r8
    sub rcx, r10
    jb .invalid
    sub rcx, 8 + 24
    jb .invalid
    mov r11, [r10]
    cmp r11, 64
    ja .invalid
    cmp r11, rcx
    ja .invalid
    add r10, 8
    lea rdx, [profile]
    xor eax, eax
.lookup:
    cmp r11d, [rdx + NAME_LEN]
    jne .next_name
    mov ecx, r11d
    mov rsi, r10
    lea rdi, [rdx + NAME_BYTES]
    repe cmpsb
    je .found
.next_name:
    add rdx, ENTRY_SIZE
    inc eax
    cmp eax, TENSOR_COUNT
    jb .lookup
    jmp .invalid

.found:
    ; Exactly TENSOR_COUNT distinct matches also proves completeness.
    cmp dword [r9 + 4*rax], -1
    jne .invalid
    mov ecx, [rdx + COLUMNS]
    cmp [rsi + 4], rcx
    jne .invalid
    mov ecx, [rdx + ROWS]
    test ecx, ecx
    jz .vector
    lea rdi, [rsi + 32]             ; rank two adds a u64 row count
    cmp rdi, r8
    ja .invalid
    cmp dword [rsi], 2
    jne .invalid
    cmp [rsi + 12], rcx
    jne .invalid
    add rsi, 8
    cmp dword [rsi + 12], 8         ; GGML_TYPE_Q8_0
    jne .invalid
    jmp .offset
.vector:
    cmp dword [rsi], 1
    jne .invalid
    cmp dword [rsi + 12], 0         ; GGML_TYPE_F32
    jne .invalid
.offset:
    mov rdi, [rsi + 16]
    test dil, 31
    jnz .invalid
    mov ecx, PAYLOAD
    mov edx, [rdx + NBYTES]
    sub rcx, rdx
    cmp rdi, rcx                    ; bound before narrowing or adding
    ja .invalid
    mov [r9 + 4*rax], edi
    lea r10, [rsi + 24]
    dec ebx
    jnz .record
    sub r10, r8                     ; cursor <= aligned start, at most 31 pad bytes
    cmp r10, -31
    jl .invalid

    ; Walk the physical partition from offset zero. Each positive-length
    ; step must find its exact start. No index can be visited twice, so
    ; 310 steps ending at EOF exclude gaps, duplicate starts and overlaps.
    lea r10, [profile]
    mov ebx, TENSOR_COUNT
    xor eax, eax
.span:
    mov rdi, r9
    mov ecx, TENSOR_COUNT
    repne scasd
    jne .invalid
    mov edx, TENSOR_COUNT - 1
    sub edx, ecx
    imul edx, ENTRY_SIZE
    lea rsi, [r8 + rax]
    mov ecx, [r10 + rdx + NBYTES]
    add rax, rcx
    lea rdi, [r8 + rax]
    cmp dword [r10 + rdx + ROWS], 0
    je .norm
.scale:
    movzx ecx, word [rsi]
    and ecx, 0x7c00                 ; all exponent bits set: infinity or NaN
    cmp ecx, 0x7c00
    je .invalid
    add rsi, 34
    cmp rsi, rdi
    jne .scale
    jmp .next_span
.norm:
    mov ecx, [rsi]
    and ecx, 0x7f800000
    cmp ecx, 0x7f800000
    je .invalid
    add rsi, 4
    cmp rsi, rdi
    jne .norm
.next_span:
    dec ebx
    jnz .span
    cmp rax, PAYLOAD
    jne .invalid
    mov rax, r8
    pop rbx
    ret
.invalid:
    mov rax, -EINVAL
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

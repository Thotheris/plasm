bits 64
default rel

extern q3_tokens, q3_types
extern q3_utf8, q3_split, q3_bpe
global q3_init_specials:function, q3_encode:function

VOCAB       equ 151936
ARG_BYTES   equ 131072              ; Linux x86-64 single argument, including NUL
EINVAL      equ 22

section .rodata
prefix: db '<|im_start|>user', 10
PREFIX_LEN equ $ - prefix
suffix: db '<|im_end|>', 10, '<|im_start|>assistant', 10, '<think>', 10, 10, '</think>', 10, 10
SUFFIX_LEN equ $ - suffix

section .bss align=16
; One active tokenizer. Each special belongs to exactly one first-byte chain.
heads:      resd 256
links:      resd VOCAB
wrapped:    resb PREFIX_LEN + ARG_BYTES - 1 + SUFFIX_LEN

section .text
; Last stage of q3_tokenizer_init. GGUF has checked nonempty spellings and
; 1..4096 byte bounds. Validate special UTF-8 here so matching a byte string
; in a validated prompt can never leave an ordinary span mid-codepoint.
q3_init_specials:
    cld
    push rbx
    push r12
    push r13
    lea rdi, [heads]
    mov eax, -1
    mov ecx, 256
    rep stosd
    mov r12, [q3_types]
    lea r13, [q3_tokens + VOCAB*16]
    mov ebx, VOCAB
.next:
    dec ebx
    sub r13, 16
    mov eax, [r12 + rbx*4]
    sub eax, 2
    cmp eax, 2                      ; unknown, control, user-defined
    ja .skip
    mov rdi, [r13]
    mov rsi, [r13 + 8]
    call q3_utf8
    test rax, rax
    js .out
    mov rdi, [r13]
    movzx eax, byte [rdi]
    lea rdi, [heads]
    lea rsi, [links]
    mov edx, [rdi + rax*4]
    mov [rsi + rbx*4], edx
    mov [rdi + rax*4], ebx
.skip:
    test ebx, ebx
    jnz .next
    xor eax, eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

; q3_encode(prompt, chat, uint32_t *out, uint32_t capacity) -> count or error.
; RBX is the first unencoded byte, RBP the special scan cursor, R12 the end.
; R13 advances through output, R14D holds free slots, R15D original capacity.
q3_encode:
    cld
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24                     ; mode, matched ID, match length, word length
    mov [rsp], esi
    mov r13, rdx
    mov r14d, ecx
    mov r15d, ecx
    mov rbx, rdi
    mov ecx, ARG_BYTES
    xor eax, eax
    repne scasb
    jne .invalid
    lea r12, [rdi - 1]
    test esi, esi
    jz .validate

    ; Match over the complete template, including both joins with user text.
    lea rdi, [wrapped]
    lea rsi, [prefix]
    mov ecx, PREFIX_LEN
    rep movsb
    mov rsi, rbx
    mov rcx, r12
    sub rcx, rbx
    rep movsb
    lea rsi, [suffix]
    mov ecx, SUFFIX_LEN
    rep movsb
    lea rbx, [wrapped]
    mov r12, rdi
.validate:
    cmp rbx, r12
    je .done
    mov rdi, rbx
    mov rsi, r12
    sub rsi, rbx
    call q3_utf8
    test rax, rax
    js .out

.span:
    mov rbp, rbx
    lea r8, [heads]
    lea r9, [links]
    lea r10, [q3_tokens]
    mov r11, [q3_types]
    xor edx, edx                    ; longest match at this byte, or zero
.scan:
    cmp rbp, r12
    je .ordinary
    movzx eax, byte [rbp]
    mov eax, [r8 + rax*4]
    test eax, eax
    js .advance
.candidate:
    cmp dword [rsp], 0
    jne .eligible
    cmp dword [r11 + rax*4], 4      ; raw still recognizes user-defined tokens
    jne .next
.eligible:
    mov esi, eax
    shl esi, 4
    mov rcx, [r10 + rsi + 8]
    cmp rcx, rdx
    jbe .next
    lea rdi, [rbp + rcx]
    cmp rdi, r12
    ja .next
    mov rsi, [r10 + rsi]
    mov rdi, rbp
    repe cmpsb
    jne .next
    mov [rsp + 4], eax
    mov rdx, rdi
    sub rdx, rbp
.next:
    mov eax, [r9 + rax*4]
    test eax, eax
    jns .candidate
    test rdx, rdx
    jnz .ordinary
.advance:
    inc rbp
    jmp .scan

.ordinary:
    mov [rsp + 8], rdx
.word:
    cmp rbx, rbp
    je .special
    test r14d, r14d
    jz .invalid
    mov rdi, rbx
    mov rsi, rbp
    sub rsi, rbx
    call q3_split
    test rax, rax
    jle .invalid
    mov [rsp + 16], rax
    mov rdi, rbx
    mov rsi, rax
    mov rdx, r13
    mov ecx, r14d
    call q3_bpe
    cmp rax, r14                    ; includes negative errors
    ja .invalid
    lea r13, [r13 + rax*4]
    sub r14d, eax
    add rbx, [rsp + 16]
    jmp .word
.special:
    cmp rbx, r12
    je .done
    test r14d, r14d
    jz .invalid
    mov eax, [rsp + 4]
    mov [r13], eax
    add r13, 4
    dec r14d
    add rbx, [rsp + 8]
    jmp .span
.done:
    mov eax, r15d
    sub eax, r14d
    jmp .out
.invalid:
    mov rax, -EINVAL
.out:
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

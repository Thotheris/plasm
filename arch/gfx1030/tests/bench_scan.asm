; Full-logit PP/TG endpoints only. The session lends the mapping until the
; next step; measure the single readback separately from host selection.
bits 64
default rel

extern bench_now
%define VOCAB 151936

section .bss align=64
logits: resd VOCAB
global bench_readback_ns
bench_readback_ns: resq 1

section .text
global bench_endpoint
bench_endpoint:
    push rbx
    mov rbx, rdi
    call bench_now
    mov rsi, rbx
    mov rbx, rax
    lea rdi, [logits]
    mov ecx, VOCAB / 2
    rep movsq
    call bench_now
    sub rax, rbx
    pop rbx
    jbe .invalid
    add [bench_readback_ns], rax
    jc .invalid

    ; Signed magnitude bits -> signed integer ordering. This treats both
    ; zeros alike and preserves subnormals regardless of the caller's MXCSR.
    lea rsi, [logits]
    xor ecx, ecx
    mov r8d, 0x80000000             ; below every finite key
.scan:
    mov edx, [rsi + rcx*4]
    mov edi, edx
    and edx, 0x7fffffff
    cmp edx, 0x7f800000
    jae .invalid
    test edi, edi
    jns .compare
    neg edx
.compare:
    cmp edx, r8d
    cmovg r8d, edx
    cmovg eax, ecx                  ; strict improvement: first tie wins
    inc ecx
    cmp ecx, VOCAB
    jb .scan
    ret
.invalid:
    mov rax, -1
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

; Test-only replacement for runtime/sys.asm. No path to a real syscall.
default rel
section .text
global gfx_sys
extern test_sys

gfx_sys:
    push rbp
    mov rbp, rsp
    pushfq
    push rdi
    push rsi
    push rdx
    push r10
    push r8
    push r9
    and rsp, -16
    sub rsp, 16 + 512
    fxsave64 [rsp + 16]

    ; Linux nr,a,b,c,d,e,f -> SysV test_sys(nr,a,b,c,d,e,f)
    mov [rsp], r9
    mov r9, r8
    mov r8, r10
    mov rcx, rdx
    mov rdx, rsi
    mov rsi, rdi
    mov rdi, rax
    cld
    call test_sys

    fxrstor64 [rsp + 16]
    lea rsp, [rbp - 7*8]
    pop r9
    pop r8
    pop r10
    pop rdx
    pop rsi
    pop rdi
    popfq
    pop rbp
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

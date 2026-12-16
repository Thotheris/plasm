; Linux x86-64 raw syscall ABI; only RAX, RCX and R11 are clobbered.
; Offline harnesses link their own gfx_sys instead of this object.
default rel
section .text
global gfx_sys
gfx_sys:
    syscall
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

bits 64
default rel

extern bench_now, bench_fault
global bench_sampling, bench_ticket_origin, bench_tickets
global bench_observe:function hidden

LAST_TICKET equ 481

section .bss align=8
bench_ticket_origin: resq 1
bench_tickets:       resq LAST_TICKET + 1  ; slot zero belongs to the wait wrapper
bench_sampling:      resd 1

section .text
; Private wait-loop ABI: EAX = observed ticket, clobbers RAX, R11, flags.
; A single diagnostic wait per process. Keep only first sightings; never
; interpolate tickets skipped while the host was off CPU or reading time.
bench_observe:
    test eax, eax
    jz .return
    cmp eax, LAST_TICKET
    ja .return
    lea r11, [bench_tickets]
    lea r11, [r11 + rax*8]
    cmp qword [r11], 0
    jne .return

    ; Preserve spin count, absolute deadline, clock arguments, signal and
    ; expected fence across an ordinary SysV call. Save the slot in RBX.
    push rbx
    mov rbx, r11
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    sub rsp, 8
    call bench_now
    add rsp, 8
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    sub rax, [bench_ticket_origin]
    jbe .bad_clock
    mov [rbx], rax
    pop rbx
.return:
    ret
.bad_clock:
    mov dword [bench_fault], 1
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

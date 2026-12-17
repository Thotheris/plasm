; Single-threaded N8 client. Clock faults invalidate the result, but never
; replace a runtime status or interrupt the supervised queue cleanup path.
bits 64
default rel

%define SYS_clock_gettime 228
%define CLOCK_MONOTONIC_RAW 4
%define NS_PER_SEC 1000000000

extern bench_sampling, bench_ticket_origin, bench_tickets
global bench_now, bench_stamp, bench_elapsed, bench_fault
global bench_wire_ns, bench_submit_ns, bench_wait_ns, bench_run_ns
global bench_uploaded_at

section .bss align=8
bench_wire_ns:     resq 1
bench_submit_ns:   resq 1
bench_wait_ns:     resq 1
bench_run_ns:      resq 1
bench_uploaded_at: resq 1
last_ns:           resq 1
bench_fault:       resd 1

section .text
; Return raw nanoseconds in RAX. Both clock readers preserve all six integer
; arguments (including q3_run's RCX) and R10 for the wrappers below.
bench_now:
    push rdi
    push rsi
    push rcx
    sub rsp, 16
    mov edi, CLOCK_MONOTONIC_RAW
    mov rsi, rsp
    mov eax, SYS_clock_gettime
    syscall
    test rax, rax
    jnz .bad
    mov rax, [rsp]
    test rax, rax
    js .bad
    imul rax, NS_PER_SEC
    jo .bad
    mov r11, [rsp + 8]
    cmp r11, NS_PER_SEC
    jae .bad
    add rax, r11
    jo .bad
    cmp rax, [last_ns]
    jb .bad
    mov [last_ns], rax
    jmp .out
.bad:
    mov dword [bench_fault], 1
    xor eax, eax
.out:
    add rsp, 16
    pop rcx
    pop rsi
    pop rdi
    ret

; R11 = wall, RAX = active. Sampling this same adjusted clock at each
; nesting level excludes a grant or frame from both submit and its parent
; run, without subtracting that transfer twice from either interval.
active_now:
    sub rsp, 8
    call bench_now
    add rsp, 8
    mov r11, rax
    sub rax, [bench_wire_ns]
    jc clock_fault
    ret

bench_stamp:
    sub rsp, 8
    call active_now
    add rsp, 8
    mov [rdi], rax
    mov [rdi + 8], r11
    ret

bench_elapsed:
    sub rsp, 8
    call active_now
    add rsp, 8
    sub rax, [rdi]
    jc clock_fault
    sub r11, [rdi + 8]
    jc clock_fault
    mov [rdi], rax
    mov [rdi + 8], r11
    ret

clock_fault:
    mov dword [bench_fault], 1
    ret

; One callee-saved start per frame also aligns RSP for each call. The
; real function's return value stays in R10 across the second timestamp.
%macro timed 3
extern __real_%1
global __wrap_%1
__wrap_%1:
    push rbx
    call %2
    mov rbx, rax
%ifidn %1, kfd_wait
    cmp dword [bench_sampling], 0
    je %%start
    mov [bench_ticket_origin], rax
%%start:
%endif
    call __real_%1
    mov r10, rax
    call %2
    sub rax, rbx
    jc %%bad
%ifidn %1, kfd_wait
    cmp dword [bench_sampling], 0
    je %%sum
    mov [bench_tickets], rax
%%sum:
%endif
    add [%3], rax
    jno %%out
%%bad:
    mov dword [bench_fault], 1
%%out:
    mov rax, r10
    pop rbx
    ret
%endmacro

timed q3_read,          bench_now,  bench_wire_ns
timed q3_write,         bench_now,  bench_wire_ns
timed gfx_submit_dense, active_now, bench_submit_ns
timed kfd_wait,         bench_now,  bench_wait_ns
timed q3_run,           active_now, bench_run_ns

extern __real_q3_load
global __wrap_q3_load
__wrap_q3_load:
    sub rsp, 8
    call __real_q3_load
    mov r10, rax
    call bench_now
    mov [bench_uploaded_at], rax
    mov rax, r10
    add rsp, 8
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

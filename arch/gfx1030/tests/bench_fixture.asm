; Test-only N8 session. No device, queue or wire frames. Keep the real clock
; wrappers in the call chain even though their targets live in this object.
bits 64
default rel

extern __wrap_q3_load, __wrap_q3_run, __wrap_gfx_submit_dense, __wrap_kfd_wait
extern bench_sampling, bench_observe

global q3_session_open, q3_reset, q3_step, q3_session_close, q3_pos
global q3_load, q3_run, gfx_submit_dense, kfd_wait

section .rodata align=8
; Prompt pointer, number of full steps, total steps. Row zero precedes reset.
work:
    dq 0
    dd 0, 0
    dq raw
    dd 5, 5
    dq raw
    dd 4, 5
    dq serial
    dd 512, 512
    dq serial + 512*4
    dd 128, 128
    dq raw
    dd 4, 9
    dq rain
    dd 15, 20
    dq topic
    dd 12, 141
    dq raw
    dd 4, 5
raw:   dd 785, 6722, 315, 9625, 374
rain:  dd 151644, 872, 198, 3838, 374, 11174, 30, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271
topic: dd 151644, 872, 198, 0, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271

section .bss align=8
row:      resq 1
q3_pos:   resd 1
previous: resd 1
stop_id:  resd 1
serial:   resd 640
logits:   resd 151936

section .text
q3_session_open:
    cmp edi, 512
    jne unexpected
    cmp qword [row], 0
    jne unexpected
    lea rax, [work]
    mov [row], rax
    jmp __wrap_q3_load

q3_load:
    lea rdi, [serial]
    mov eax, 1000
.next:
    stosd
    inc eax
    cmp eax, 1640
    jb .next
    xor eax, eax
    ret

q3_reset:
    mov rdx, [row]
    lea rax, [work + 8*16]
    cmp rdx, rax
    jae unexpected
    mov eax, [rdx + 12]
    cmp eax, [q3_pos]
    jne unexpected
    add qword [row], 16
    mov dword [q3_pos], 0
    xor eax, eax
    ret

q3_step:
    mov rdx, [row]
    mov ecx, [q3_pos]
    cmp ecx, [rdx + 12]
    jae unexpected
    xor eax, eax
    cmp ecx, [rdx + 8]
    setae al
    cmp esi, eax
    jne unexpected
    mov r8, [rdx]
    cmp ecx, [rdx + 8]
    ja .feedback
    lea rax, [topic]
    cmp r8, rax
    jne .prompt
    cmp ecx, 3
    jne .prompt
    ; Normally '!'. Single digits '2' and '3' request the two stop IDs.
    mov eax, 151643
    cmp edi, 17
    je .stop
    mov eax, 151645
    cmp edi, 18
    jne .prompt
.stop:
    mov [stop_id], eax
    jmp .run
.prompt:
    cmp edi, [r8 + rcx*4]
    jne unexpected
    jmp .run
.feedback:
    cmp edi, [previous]
    jne unexpected
.run:
    lea rax, [work]
    sub rdx, rax
    shr edx, 4                       ; section 1..8
    xor eax, eax
    cmp edx, 8
    cmove eax, esi
    cmp [bench_sampling], eax
    jne unexpected
    push rdx
    push rcx
    push rsi
    call __wrap_q3_run
    pop rsi
    pop rcx
    pop rdx
    test rax, rax
    jnz unexpected
    inc dword [q3_pos]
    test esi, esi
    jnz .greedy
    ; Both endpoints have ties. The next full call invalidates the winner,
    ; exposing any delayed scan of a borrowed buffer.
    lea rax, [logits]
    mov qword [rax + 42*4], 0
    mov qword [rax + 151934*4], 0
    mov r8, [row]
    inc ecx
    cmp ecx, [r8 + 12]
    jne .done
    mov edi, 42
    cmp edx, 3
    je .winner
    mov edi, 151934
    cmp edx, 4
    jne .done
.winner:
    mov dword [rax + rdi*4], __float32__(1.0)
    mov dword [rax + rdi*4 + 4], __float32__(1.0)
.done:
    ret
.greedy:
    imul eax, edx, 1000
    add eax, ecx
    cmp dword [stop_id], 0
    cmovne eax, [stop_id]
    mov [previous], eax
    ret

q3_run:
    sub rsp, 8
    call __wrap_gfx_submit_dense
    add rsp, 8
    jmp __wrap_kfd_wait

gfx_submit_dense:
    xor eax, eax
    ret

kfd_wait:
    cmp dword [bench_sampling], 0
    je .done
    sub rsp, 8
    mov eax, 1
    call bench_observe
    mov eax, 481
    call bench_observe
    add rsp, 8
.done:
    xor eax, eax
    ret

q3_session_close:
    cmp dword [bench_sampling], 0
    jne unexpected
    lea rax, [work + 8*16]
    mov ecx, 5
    cmp dword [stop_id], 0
    je .check
    sub rax, 16
    mov ecx, 13
.check:
    cmp [row], rax
    jne unexpected
    cmp [q3_pos], ecx
    jne unexpected
    xor eax, eax
    ret

; Distinguish a fixture violation from a normal benchmark rejection (exit 1).
unexpected:
    mov edi, 2
    mov eax, 60
    syscall

section .note.GNU-stack noalloc noexec nowrite progbits

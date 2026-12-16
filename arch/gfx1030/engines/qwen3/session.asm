bits 64
default rel
%include "runtime/kfd.inc"

extern gfx_hdp_init, gfx_hdp_flush, gfx_signal
extern q3_data, q3_offsets, q3_bdf, q3_seq
extern q3_graph, q3_arena_floats, q3_logits_offset, q3_scratch_offset
extern q3_load, q3_run, q3_check_images
extern q3_baseline, q3_before, q3_acquired, q3_closed

global q3_session_open:function, q3_session_close:function
global q3_step:function, q3_reset:function
global q3_weights:data, q3_arena:data, q3_calls:data, q3_count:data, q3_pos:data

WEIGHT_BYTES equ 633495552
GUARD        equ 4096
CANARY       equ 0xa5a5a5a5a5a5a5a5
FULL_CALLS   equ 479
CALL_BYTES   equ 36
TICKET       equ 64

; Serialized, single-use process session. Only READY can start a step;
; from the first transport operation through result validation, any failure
; leaves the runtime owned but usable only for teardown.
NEW          equ 0
READY        equ 1
FAILED       equ 2
CLOSED       equ 3

section .bss align=8
q3_weights: resb kfd_buffer_size
q3_arena:   resb kfd_buffer_size
q3_calls:   resb (FULL_CALLS + 1) * CALL_BYTES
q3_count:   resd 1
q3_pos:     resd 1
capacity:   resd 1
state:      resd 1

section .text
; RDI = payload bytes (fixed profile, < 2^30), RDX = kfd_buffer *.
; The runtime owns the entire allocation, including both guard pages.
allocate:
    push rbx
    mov rbx, rdx
    add rdi, 2 * GUARD
    mov esi, KFD_VRAM
    call kfd_alloc
    test rax, rax
    jnz .out
    mov rdi, [rbx + kfd_buffer.cpu]
    mov rax, CANARY
    mov ecx, GUARD / 8
    rep stosq
    add rdi, [rbx + kfd_buffer.size]
    sub rdi, 2 * GUARD
    mov ecx, GUARD / 8
    rep stosq
    xor eax, eax
.out:
    pop rbx
    ret

; RDI = kfd_buffer *. Only after acquisition, never on uncertain completion.
check_guards:
    mov rdx, [rdi + kfd_buffer.size]
    mov rdi, [rdi + kfd_buffer.cpu]
    mov rax, CANARY
    mov ecx, GUARD / 8
    repe scasq
    jne .bad
    lea rdi, [rdi + rdx - 2 * GUARD]
    mov ecx, GUARD / 8
    repe scasq
    jne .bad
    xor eax, eax
    ret
.bad:
    mov rax, -1
    ret

; EDI = context. The graph layout owns the 1..2048 capacity bound.
q3_session_open:
    cld
    push rbx
    cmp dword [state], NEW
    jne .bad
    cmp qword [q3_data], 0
    je .bad
    mov [capacity], edi
    call q3_arena_floats
    test rax, rax
    jle .bad
    lea rbx, [rax * 4]

    ; Failed init unwinds itself; in particular, never close another owner
    ; on EBUSY. After successful init close owns every partial allocation.
    mov dword [state], CLOSED
    mov rdi, [q3_bdf]
    call kfd_init
    test rax, rax
    jnz .bad
    call gfx_hdp_init
    test rax, rax
    jnz .unwind
    call q3_baseline
    test rax, rax
    jnz .unwind
    mov edi, WEIGHT_BYTES
    lea rdx, [q3_weights]
    call allocate
    test rax, rax
    jnz .unwind
    mov rdi, rbx
    lea rdx, [q3_arena]
    call allocate
    test rax, rax
    jnz .unwind
    call q3_load
    test rax, rax
    jnz .unwind
    mov rsi, [q3_data]
    mov rdi, [q3_weights + kfd_buffer.cpu]
    add rdi, GUARD
    mov ecx, WEIGHT_BYTES / 8
    rep movsq
    mov dword [state], READY
    xor eax, eax
    pop rbx
    ret
.unwind:
    sfence
    call kfd_close
.bad:
    mov rax, -1
    pop rbx
    ret

q3_session_close:
    push rbx
    mov ebx, [state]
    cmp ebx, READY
    je .owned
    cmp ebx, FAILED
    jne .bad
.owned:
    mov dword [state], CLOSED
    sfence                          ; drain any outstanding WC stores
    call kfd_close
    test rax, rax
    jnz .bad
    cmp qword [kfd_cleanup_errno], 0
    jne .bad
    ; A failed step already returned its error. Report only teardown status
    ; here, without emitting a successful close frame for a failed batch.
    cmp ebx, READY
    pop rbx
    je q3_closed
    ret                             ; RAX = 0 from kfd_close
.bad:
    mov rax, -1
    pop rbx
    ret

; No cache clearing: every new prefix overwrites exactly the KV it uses.
q3_reset:
    cmp dword [state], READY
    jne .bad
    mov dword [q3_pos], 0
    xor eax, eax
    ret
.bad:
    mov rax, -1
    ret

; EDI = token, ESI = greedy (0/1). Return a borrowed logits pointer until
; the next step/close, or the greedy ID. Graph input rejection is recoverable:
; no publication, sequence consumption, position change or transport poison.
q3_step:
    cld
    push rbx
    cmp dword [state], READY
    jne .bad
    mov ebx, esi
    mov esi, [q3_pos]
    mov edx, [capacity]
    mov ecx, ebx
    lea r8, [q3_offsets]
    lea r9, [q3_calls]
    call q3_graph
    test rax, rax
    js .bad
    mov dword [state], FAILED
    lea edx, [rbx + FULL_CALLS]
    cmp rax, rdx
    jne .bad
    mov [q3_count], eax
    cmp dword [q3_seq], 0
    je .bad
    cmp qword [q3_seq], -1
    je .bad

    sfence
    mov rdi, [q3_weights + kfd_buffer.va]
    call gfx_hdp_flush
    test rax, rax
    jnz .bad
    lea rdi, [q3_calls]
    mov esi, [q3_count]
    lea rdx, [q3_weights]
    lea rcx, [q3_arena]
    mov r8, [q3_seq]
    lea r9, [q3_before]
    call q3_run
    test rax, rax
    jnz .bad

    ; q3_run acquired the exact fence. Invalidate before any VRAM reads.
    mfence
    mov rdi, [q3_weights + kfd_buffer.va]
    call gfx_hdp_flush
    test rax, rax
    jnz .bad
    mov rdx, [gfx_signal]
    mov eax, [q3_count]
    add eax, ebx                    ; Argmax is one call but two launches
    cmp [rdx + TICKET], eax
    jne .bad
    lea rdi, [q3_weights]
    call check_guards
    test rax, rax
    jnz .bad
    lea rdi, [q3_arena]
    call check_guards
    test rax, rax
    jnz .bad
    call q3_check_images
    test rax, rax
    jnz .bad
    call q3_acquired
    test rax, rax
    jnz .bad
    inc qword [q3_seq]

    mov rdx, [q3_arena + kfd_buffer.cpu]
    test ebx, ebx
    jnz .greedy
    mov eax, [q3_logits_offset]
    lea rax, [rdx + GUARD + rax * 4]
    jmp .commit
.greedy:
    ; Read exactly one word. Unsigned FP32 bit order excludes the nonfinite
    ; sentinel float(vocab), negatives, infinities and NaNs before conversion.
    ; Require an exact integer round trip, not just a truncated in-range ID.
    mov eax, [q3_scratch_offset]
    mov ecx, [rdx + GUARD + rax * 4]
    cmp ecx, __float32__(151936.0)
    jae .bad
    movd xmm0, ecx
    cvttss2si eax, xmm0
    cvtsi2ss xmm0, eax
    movd edx, xmm0
    cmp edx, ecx
    jne .bad
.commit:
    inc dword [q3_pos]
    mov dword [state], READY
    pop rbx
    ret
.bad:
    mov rax, -1
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

; Supervised forced-ID parity. The production session owns all queue traffic.
bits 64
default rel

extern q3_startup, q3_read, q3_write, q3_print, q3_seq
extern q3_open, q3_tokenizer_init, q3_close
extern q3_session_open, q3_step, q3_pos, q3_reset, q3_session_close

%define VOCAB       151936
%define RAW_COUNT   7
%define CHAT_COUNT  19
%define INPUT_COUNT (RAW_COUNT + CHAT_COUNT)

section .bss align=4
inputs: resd INPUT_COUNT

section .rodata
newline: db 10

; Keep the failure status through both cleanup calls, including when a
; diagnostic itself cannot be written to the private stderr file.
%macro error 1-2 10
section .rodata
%%msg: db "qwen3_replay: ", %1, %2
%%len equ $ - %%msg
section .text
    mov r15d, 1
    mov edi, 2
    lea rsi, [%%msg]
    mov edx, %%len
    call q3_write
%endmacro

section .text
global _start
_start:
    cld
    mov rdi, rsp
    mov esi, 1
    call q3_startup
    test rax, rax
    js .startup_error
    cmp qword [rsp], 2
    jne .usage

    ; Startup consumed A. Read only the fixed little-endian ID frame;
    ; subsequent bytes on this pipe are the session's per-batch grants.
    xor edi, edi
    lea rsi, [inputs]
    mov edx, INPUT_COUNT * 4
    call q3_read
    test rax, rax
    js .read_error
    lea rbp, [inputs]
    xor r12d, r12d
.validate:
    cmp dword [rbp + r12*4], VOCAB
    jae .input_error
    inc r12d
    cmp r12d, INPUT_COUNT
    jb .validate

    mov rdi, [rsp + 16]
    call q3_open
    test rax, rax
    js .model_error
    call q3_tokenizer_init
    test rax, rax
    js .tokenizer_error
    mov edi, 128
    call q3_session_open
    test rax, rax
    js .session_error

    xor r15d, r15d                  ; exit status
    xor r12d, r12d                  ; index across both prefixes
    mov r14d, 4                     ; first raw checkpoint (zero-based)
.begin_prefix:
    xor r13d, r13d                  ; expected session position
    cmp dword [q3_pos], 0
    jne .position_error
.step:
    mov edi, [rbp + r12*4]
    xor esi, esi                    ; full logits, never greedy feedback
    call q3_step
    test rax, rax
    jle .step_error
    inc r13d
    cmp [q3_pos], r13d
    jne .position_error
    test r12d, r12d
    jz .invalid_ids
    cmp r13d, r14d                  ; post-step position > checkpoint start
    jbe .next
    mov rsi, rax
    mov edi, 1
    mov edx, VOCAB * 4
    call q3_write
    test rax, rax
    js .write_error
.next:
    inc r12d
    cmp r12d, INPUT_COUNT
    je .close_session
    cmp r12d, RAW_COUNT
    jne .step
    call q3_reset
    mov r14d, 14                    ; first chat checkpoint
    jmp .begin_prefix

.invalid_ids:
    ; At raw position 1 neither rejection may consume a position or ticket.
    mov rbx, [q3_seq]
    mov edi, VOCAB
    xor esi, esi
    call q3_step
    test rax, rax
    jns .full_accepted
    cmp [q3_pos], r13d
    jne .full_changed
    cmp [q3_seq], rbx
    jne .full_changed
    mov edi, -1
    mov esi, 1
    call q3_step
    test rax, rax
    jns .greedy_accepted
    cmp [q3_pos], r13d
    jne .greedy_changed
    cmp [q3_seq], rbx
    jne .greedy_changed
    jmp .next

.full_accepted:
    error "full step accepted token 151936"
    jmp .close_session
.full_changed:
    error "rejecting token 151936 changed position or sequence"
    jmp .close_session
.greedy_accepted:
    error "greedy step accepted token 4294967295"
    jmp .close_session
.greedy_changed:
    error "rejecting token 4294967295 changed position or sequence"
    jmp .close_session
.position_error:
    error "unexpected session position at input index", ' '
    jmp .index
.step_error:
    error "full step failed at input index", ' '
    jmp .index
.write_error:
    error "cannot write logits at input index", ' '
.index:
    call print_index
.close_session:
    call q3_session_close
    test rax, rax
    jns .close_model
    error "session cleanup failed"
.close_model:
    call q3_close
    test rax, rax
    jns .close_result
    error "model cleanup failed"
.close_result:
    mov eax, 3                      ; close(1): report delayed write errors
    mov edi, 1
    syscall
    test rax, rax
    jns .exit
    error "cannot close logits file"
.exit:
    mov edi, r15d
    mov eax, 60
    syscall

.session_error:
    error "cannot open session"
    jmp .close_model
.tokenizer_error:
    error "tokenizer initialization failed"
    jmp .close_model
.model_error:
    error "cannot open or validate model"
    jmp .exit
.input_error:
    error "invalid forced token at input index", ' '
    call print_index
    jmp .exit
.read_error:
    error "cannot read 26 forced token IDs"
    jmp .exit
.usage:
    error "expected one MODEL argument"
    jmp .exit
.startup_error:
    error "supervised startup failed"
    jmp .exit

print_index:
    sub rsp, 8
    mov edi, 2
    mov esi, r12d
    call q3_print
    add rsp, 8
    mov edi, 2
    lea rsi, [newline]
    mov edx, 1
    jmp q3_write

section .note.GNU-stack noalloc noexec nowrite progbits

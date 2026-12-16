bits 64
default rel

extern q3_startup, q3_number, q3_write, q3_print
extern q3_open, q3_close, q3_tokenizer_init, q3_encode, q3_piece
extern q3_session_open, q3_session_close, q3_step
global _start:function

MAX_CONTEXT equ 2048
EOS         equ 151645
EOT         equ 151643

section .rodata
usage:
    db 'Usage: qwen3_kfd -m MODEL -p PROMPT [-n COUNT] [-c CONTEXT] [--chat] [--ids]', 10
    db '  -m MODEL       Qwen3-0.6B Q8_0 GGUF file', 10
    db '  -p PROMPT      Nonempty prompt, raw by default', 10
    db '  -n COUNT       Maximum new tokens (default 32, 0 for tokenization only)', 10
    db '  -c CONTEXT     Token positions available for input and decoding (1..2048, default 2048)', 10
    db '  --chat         Format one non-thinking chat turn', 10
    db '  --ids          Print prompt and generated token IDs to stderr, including stop tokens', 10
    db '  -h, --help     Show this help', 10
usage_len equ $ - usage
prompt_ids:    db 'prompt:'
prompt_ids_len equ $ - prompt_ids
generated:     db 'generated:'
generated_len equ $ - generated
space:         db ' '
newline:       db 10

empty:         db 0
prefix:        db 'qwen3_kfd: ', 0
hint:          db 10, 'Try qwen3_kfd --help for usage.', 10, 0
bad_start:     db 'startup failed', 0
unknown:       db 'unknown option: ', 0
missing:       db 'missing argument for ', 0
bad_number:    db ' requires a nonnegative integer', 0
no_model:      db '-m requires a model path', 0
no_prompt:     db '-p requires a nonempty prompt', 0
bad_context:   db '-c must be between 1 and 2048', 0
bad_model:     db 'cannot load model', 0
bad_tokenizer: db 'invalid tokenizer', 0
bad_prompt:    db 'cannot encode prompt', 0
no_tokens:     db 'prompt produced no tokens', 0
budget_begin:  db 'prompt (', 0
budget_end:    db ' tokens) and requested decoding exceed context; reduce -n or increase -c', 0
bad_ids:       db 'failed to write token IDs', 0
bad_session:   db 'cannot start KFD session', 0
bad_step:      db 'inference failed', 0
bad_piece:     db 'cannot decode generated token', 0
bad_output:    db 'failed to write generated text', 0
bad_shutdown:  db 'failed to close KFD session', 0
bad_unmap:     db 'failed to close model', 0

section .bss align=4
chat:      resd 1
show_ids:  resd 1
tokens:    resd MAX_CONTEXT
piece:     resb 4096

; Include the terminating NUL in each comparison. A shorter argv string
; differs at its NUL, so even the last argument needs no readable padding.
%macro option 2
    section .rodata
%%name: db %1, 0
%%size equ $ - %%name
    section .text
    mov rdi, rbx
    lea rsi, [%%name]
    mov ecx, %%size
    repe cmpsb
    je %2
%endmacro

%macro emit 3
    mov edi, %1
    lea rsi, [%2]
    mov edx, %3
    call q3_write
%endmacro

section .text
_start:
    cld
    mov rdi, rsp
    xor esi, esi
    call q3_startup
    lea rbx, [bad_start]
    test rax, rax
    js .error

    ; Startup has removed any supervisor tail. RBP walks the remaining
    ; NUL-terminated argv, consuming option values verbatim, even '-...'.
    lea r12, [empty]                 ; model path
    mov r13, r12                     ; prompt
    mov r14d, 32                     ; new token count
    mov r15d, MAX_CONTEXT
    cmp qword [rsp], 1
    jbe .parsed
    lea rbp, [rsp + 16]
.next:
    mov rbx, [rbp]
    add rbp, 8
    test rbx, rbx
    jz .parsed
    option '-h', .help
    option '--help', .help
    option '--chat', .chat
    option '--ids', .ids
    option '-m', .value
    option '-p', .value
    option '-n', .value
    option '-c', .value
    lea r12, [unknown]
    jmp .pair_error
.chat:
    mov dword [chat], 1
    jmp .next
.ids:
    mov dword [show_ids], 1
    jmp .next
.value:
    mov rdi, [rbp]
    add rbp, 8
    test rdi, rdi
    jz .missing
    cmp byte [rbx + 1], 'm'
    cmove r12, rdi
    je .next
    cmp byte [rbx + 1], 'p'
    cmove r13, rdi
    je .next
    call q3_number
    test rax, rax
    js .bad_number
    cmp byte [rbx + 1], 'n'
    cmove r14d, eax
    cmovne r15d, eax
    jmp .next
.help:
    emit 1, usage, usage_len
    test rax, rax
    js .failure
    jmp .success

.parsed:
    lea rbx, [no_model]
    cmp byte [r12], 0
    je .error
    lea rbx, [no_prompt]
    cmp byte [r13], 0
    je .error
    lea rbx, [bad_context]
    lea eax, [r15 - 1]
    cmp eax, MAX_CONTEXT - 1
    ja .error

    lea rbx, [bad_model]
    mov rdi, r12
    call q3_open
    test rax, rax
    js .error
    lea rbx, [bad_tokenizer]
    call q3_tokenizer_init
    test rax, rax
    js .close_model
    mov rdi, r13
    mov esi, [chat]
    lea rdx, [tokens]
    mov ecx, MAX_CONTEXT
    call q3_encode
    lea rbx, [bad_prompt]
    test rax, rax
    js .close_model
    lea rbx, [no_tokens]
    jz .close_model

    ; The final prediction isn't fed back. Compare against the available
    ; positions by subtraction so even UINT32_MAX new tokens cannot wrap.
    mov rbp, rax
    mov ecx, r15d
    sub rcx, rax
    jc .budget
    test r14d, r14d
    jz .fits
    lea edx, [r14 - 1]
    cmp edx, ecx
    ja .budget
.fits:
    lea r12, [tokens]
    lea r13, [r12 + rax*4 - 4]      ; last prompt ID seeds greedy decoding
    cmp dword [show_ids], 0
    je .prompt_done
    lea rbx, [bad_ids]
    emit 2, prompt_ids, prompt_ids_len
    test rax, rax
    js .close_model
    mov rbp, r12
.print_prompt:
    mov edi, [rbp]
    call print_id
    test rax, rax
    js .close_model
    add rbp, 4
    cmp rbp, r13
    jbe .print_prompt
    emit 2, newline, 1
    test rax, rax
    js .close_model
.prompt_done:
    xor ebx, ebx
    test r14d, r14d
    jz .close_model
    lea rbx, [bad_session]
    mov edi, r15d
    call q3_session_open
    test rax, rax
    js .close_model

.prefill:
    cmp r12, r13
    je .last
    mov edi, [r12]
    xor esi, esi
    call q3_step
    test rax, rax
    js .step_error
    add r12, 4
    jmp .prefill
.last:
    mov ebp, [r13]
    cmp dword [show_ids], 0
    je .greedy
    emit 2, generated, generated_len
    test rax, rax
    js .ids_error
.greedy:
    mov edi, ebp
    mov esi, 1
    call q3_step
    test rax, rax
    js .step_error
    mov ebp, eax
    cmp dword [show_ids], 0
    je .decode
    mov edi, ebp
    call print_id
    test rax, rax
    js .ids_error
.decode:
    cmp ebp, EOS
    je .done
    cmp ebp, EOT
    je .done
    lea rbx, [bad_piece]
    mov edi, ebp
    lea rsi, [piece]
    call q3_piece
    test rax, rax
    js .close_session
    lea rbx, [bad_output]
    emit 1, piece, eax
    test rax, rax
    js .close_session
    dec r14d
    jnz .greedy
.done:
    cmp dword [show_ids], 0
    je .finish
    emit 2, newline, 1
    test rax, rax
    js .ids_error
.finish:
    xor ebx, ebx
    jmp .close_session
.step_error:
    lea rbx, [bad_step]
    jmp .close_session
.ids_error:
    lea rbx, [bad_ids]

    ; RBX is the first error message, or NULL on success. Open functions
    ; unwind their own failures; close only successfully acquired resources.
.close_session:
    call q3_session_close
    test rax, rax
    jns .close_model
    test rbx, rbx
    jnz .close_model
    lea rbx, [bad_shutdown]
.close_model:
    call q3_close
    test rbx, rbx
    jnz .error
    test rax, rax
    js .unmap_error
.success:
    xor edi, edi
    jmp .exit
.unmap_error:
    lea rbx, [bad_unmap]
.error:
    lea rsi, [prefix]
    call diagnostic
    jmp .detail
.missing:
    lea r12, [missing]
    jmp .pair_error
.bad_number:
    mov r12, rbx
    lea rbx, [bad_number]
.pair_error:
    lea rsi, [prefix]
    call diagnostic
    mov rsi, r12
    call diagnostic
    jmp .detail
.budget:
    call q3_close
    lea rsi, [prefix]
    call diagnostic
    lea rsi, [budget_begin]
    call diagnostic
    mov edi, 2
    mov rsi, rbp
    call q3_print
    lea rbx, [budget_end]
.detail:
    mov rsi, rbx
    call diagnostic
    lea rsi, [hint]
    call diagnostic
.failure:
    mov edi, 1
.exit:
    mov eax, 60                      ; SYS_exit
    syscall

; EDI = unsigned token. Include the leading space in both ID streams.
print_id:
    push rdi
    emit 2, space, 1
    pop rsi
    test rax, rax
    js .out
    mov edi, 2
    jmp q3_print
.out:
    ret

; RSI = NUL-terminated diagnostic fragment. Exit is already unsuccessful.
diagnostic:
    mov rdi, rsi
    xor eax, eax
    mov rcx, -1
    repne scasb
    lea rdx, [rdi - 1]
    sub rdx, rsi
    mov edi, 2
    jmp q3_write

section .note.GNU-stack noalloc noexec nowrite progbits

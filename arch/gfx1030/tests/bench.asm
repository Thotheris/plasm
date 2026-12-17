; N8: one supervised process, one model/session and one topic. Only the
; serial workload comes from the pipe. All prompts use the native tokenizer.
bits 64
default rel

extern q3_startup, q3_read, q3_write, q3_wire
extern q3_open, q3_tokenizer_init, q3_encode, q3_close
extern q3_session_open, q3_reset, q3_step, q3_session_close
extern bench_stamp, bench_elapsed, bench_fault, bench_uploaded_at
extern bench_submit_ns, bench_wait_ns, bench_run_ns
extern bench_endpoint, bench_readback_ns, bench_sampling, bench_tickets

CONTEXT equ 512
TG      equ 128
VOCAB   equ 151936
EOT     equ 151643
EOS     equ 151645
TICKETS equ 482

section .rodata
raw:  db 'The capital of France is', 0
rain: db 'What is rain?', 0

section .bss align=8
; Each clock pair holds active, wall. Transpose only after teardown.
clocks:
load_time:   resq 2
pp_time:     resq 2
tg_time:     resq 2
ttft:        resq 2
first_step:  resq 2
greedy_time: resq 2
decode_time: resq 2
N_TIMES equ ($ - clocks) / 16

; Private packed result. Never serialize a borrowed address or session state.
result:
active:     resq N_TIMES
wall:       resq N_TIMES
submit:     resq 1
waiting:    resq 1
record:     resq 1
upload:     resq 1
readback:   resq 1
tickets:    resq TICKETS
pp_id:      resd 1
tg_id:      resd 1
short_ids:  resd 5
generated:  resd 129
RESULT_SIZE equ $ - result

serial:     resd CONTEXT + TG
prompt:     resd CONTEXT
warm_ids:   resd 5

%macro start_timer 1
    lea rdi, [%1]
    call bench_stamp
%endmacro

%macro end_timer 1
    lea rdi, [%1]
    call bench_elapsed
%endmacro

%macro reset_session 0
    call q3_reset
    test rax, rax
    jnz .close_session
%endmacro

; R12 walks the full steps, R13 points just past them (at the final
; prompt token when predicting). Reserve room for all feedback positions.
%macro encode 3
    mov rdi, %1
    mov esi, %2
    lea rdx, [prompt]
    mov ecx, CONTEXT - %3
    call q3_encode
    test rax, rax
    jle .close_session
    lea r12, [prompt]
    lea r13, [r12 + rax*4 - 4]
%endmacro

%macro encode_raw 0
    lea rax, [raw]
    encode rax, 0, 4
    cmp eax, 5
    jne .close_session
%endmacro

%macro prefill 0
    call full_steps
    test rax, rax
    js .close_session
%endmacro

%macro serial_run 4
    reset_session
    lea r12, [serial + %1 * 4]
    lea r13, [r12 + %2 * 4]
    start_timer %3
    prefill
    mov rbp, rax
    end_timer %3
    mov rdi, rbp
    call bench_endpoint
    cmp rax, VOCAB
    jae .close_session
    mov [%4], eax
%endmacro

%macro predict 1
    lea rbx, [%1]
    mov edi, [r13]
    call greedy
    test rax, rax
    jnz .close_session
%endmacro

; RBX points one past the previous prediction. Stop tokens are valid as
; final outputs but must never silently shorten a timed or warmup run.
%macro feedback 1
    mov ebp, %1
%%next:
    mov edi, [rbx - 4]
    cmp edi, EOT
    je .close_session
    cmp edi, EOS
    je .close_session
    call greedy
    test rax, rax
    jnz .close_session
    dec ebp
    jnz %%next
%endmacro

section .text
global _start:function
_start:
    cld
    mov r15d, 1                     ; fail until all workloads complete
    mov rdi, rsp
    mov esi, 1
    call q3_startup
    test rax, rax
    jnz .exit
    cmp qword [rsp], 3
    jne .exit
    xor edi, edi
    lea rsi, [serial]
    mov edx, (CONTEXT + TG) * 4
    call q3_read
    test rax, rax
    jnz .exit
    lea rsi, [serial]
    mov ecx, CONTEXT + TG
.validate:
    lodsd
    cmp eax, EOT
    jae .exit
    dec ecx
    jnz .validate

    start_timer load_time
    mov r14, [load_time + 8]        ; save wall start before elapsed overwrites it
    mov rdi, [rsp + 16]
    call q3_open
    test rax, rax
    js .exit
    call q3_tokenizer_init
    test rax, rax
    js .close_model
    mov edi, CONTEXT
    call q3_session_open
    test rax, rax
    jnz .close_model
    end_timer load_time
    mov rax, [load_time + 8]
    add rax, r14                    ; same endpoint for load and upload
    sub rax, [bench_uploaded_at]
    jbe .close_session
    mov [upload], rax

    reset_session
    encode_raw
    add r13, 4                      ; full-logits warmup includes token 5
    prefill
    reset_session
    encode_raw
    prefill
    predict warm_ids

    serial_run 0, CONTEXT, pp_time, pp_id
    serial_run CONTEXT, TG, tg_time, tg_id

    reset_session
    start_timer ttft
    encode_raw
    prefill
    start_timer first_step
    predict short_ids
    end_timer first_step
    end_timer ttft
    start_timer greedy_time
    feedback 4
    end_timer greedy_time

    reset_session
    lea rax, [rain]
    encode rax, 1, 4
    prefill
    predict warm_ids
    feedback 4

    reset_session
    encode [rsp + 24], 1, 128
    prefill
    predict generated
    xor eax, eax
    mov [bench_submit_ns], rax
    mov [bench_wait_ns], rax
    mov [bench_run_ns], rax
    start_timer decode_time
    feedback 128
    end_timer decode_time
    mov rax, [bench_run_ns]
    mov rcx, [bench_submit_ns]
    mov rdx, [bench_wait_ns]
    sub rax, rcx
    jc .close_session
    sub rax, rdx
    jc .close_session
    mov [submit], rcx
    mov [waiting], rdx
    mov [record], rax
    mov rax, [bench_readback_ns]
    mov [readback], rax

    ; Observe tickets only on a separate last-prompt greedy step.
    reset_session
    encode_raw
    prefill
    mov dword [bench_sampling], 1
    predict warm_ids
    xor r15d, r15d
.close_session:
    mov dword [bench_sampling], 0
    call q3_session_close
    or r15, rax
.close_model:
    call q3_close
    or r15, rax
    jnz .failed
    cmp dword [bench_fault], 0
    jne .failed

    lea rsi, [clocks]
    lea rdi, [active]
    mov ecx, N_TIMES
.pack:
    lodsq
    stosq
    lodsq
    mov [rdi + (N_TIMES - 1) * 8], rax
    dec ecx
    jnz .pack
    lea rsi, [bench_tickets]
    lea rdi, [tickets]
    mov ecx, TICKETS
    rep movsq
    mov edi, 1
    lea rsi, [result]
    mov edx, RESULT_SIZE
    call q3_write
    test rax, rax
    jnz .failed
    mov eax, 3                      ; surface delayed output errors
    mov edi, 1
    syscall
    test rax, rax
    jnz .failed
    cmp dword [bench_fault], 0
    je .exit
.failed:
    mov r15d, 1
.exit:
    mov edi, r15d
    mov eax, 60
    syscall

; Return the last borrowed logits pointer (zero for an empty prefix).
full_steps:
    sub rsp, 8
    xor eax, eax
    cmp r12, r13
    je .out
.next:
    mov edi, [r12]
    xor esi, esi
    call q3_step
    test rax, rax
    jle .bad
    add r12, 4
    cmp r12, r13
    jb .next
.out:
    add rsp, 8
    ret
.bad:
    mov rax, -1
    jmp .out

; EDI = input. Send exactly one prediction after ACQUIRED and before any
; further frame. The same stored word is the next input on feedback steps.
greedy:
    sub rsp, 8
    mov esi, 1
    call q3_step
    add rsp, 8
    cmp rax, VOCAB
    jae .bad
    mov [rbx], eax
    mov edi, [q3_wire]
    mov rsi, rbx
    add rbx, 4
    mov edx, 4
    jmp q3_write
.bad:
    mov rax, -1
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

; Test-only replacement for session.asm. Consume actual prompt IDs in order,
; require full prefill and greedy feedback, and return real Qwen3 IDs. No KFD.
bits 64
default rel

section .rodata align=4
; Single digits "2" and "3" stop immediately. "1" starts the raw prefill.
eot:    dd 17, 151643
eos:    dd 18, 151645
; Prompt "123" -> "The capital\n" and <|im_end|>.
raw:    dd 16, 17, 18, 785, 6722, 198, 151645
; Chat "!" -> <|im_start|> (not a stop), "!" (ID zero), <|endoftext|>.
chat:   dd 151644, 872, 198, 0, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271
        dd 151644, 0, 151643

section .bss
stream:   resq 1
capacity: resd 1
position: resd 1
prefill:  resd 1
logits:   resd 151936

section .text
global q3_session_open, q3_session_close, q3_step

q3_session_open:
    lea eax, [rdi - 1]
    cmp eax, 2047
    ja invalid
    cmp dword [capacity], 0
    jne invalid
    mov [capacity], edi
    xor eax, eax
    ret

q3_step:
    mov ecx, [position]
    cmp ecx, [capacity]
    jae invalid
    mov rdx, [stream]
    test ecx, ecx
    jnz .selected
    test edi, edi
    jz .repeat
    lea rdx, [eot]
    cmp edi, 17
    je .select
    lea rdx, [eos]
    cmp edi, 18
    je .select
    lea rdx, [raw]
    mov dword [prefill], 2
    cmp edi, 16
    je .select
    lea rdx, [chat]
    mov dword [prefill], 12
.select:
    mov [stream], rdx
.selected:
    test rdx, rdx
    jz .repeat
    cmp edi, [rdx + rcx*4]
    jne invalid
    cmp ecx, [prefill]
    jb .full
    ; Controls can appear in prefill, but a generated stop must end the stream.
    cmp edi, 151643
    je invalid
    cmp edi, 151645
    je invalid
    cmp esi, 1
    jne invalid
    mov eax, [rdx + rcx*4 + 4]
    jmp .advance
.full:
    test esi, esi
    jnz invalid
    lea rax, [logits]
    jmp .advance
.repeat:
    ; Raw "!" has one token and predicts itself for any legal count.
    test edi, edi
    jnz invalid
    cmp esi, 1
    jne invalid
    xor eax, eax
.advance:
    inc dword [position]
    ret

q3_session_close:
    cmp dword [position], 0
    je invalid
    xor eax, eax
    ret

invalid:
    mov rax, -1
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

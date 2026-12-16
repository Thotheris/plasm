bits 64
default rel

extern gfx_render_fd
global q3_residency:function
global q3_parse_residency:function

EINTR  equ 4
EBADF  equ 9
ENOSPC equ 28
EPROTO equ 71

; A sample must fit in 64 KiB, with every line (including LF) fitting
; the 511-byte payload of tests/queue/residency.c's fgets buffer.
MAX_SAMPLE equ 64 * 1024
MAX_LINE   equ 511

section .rodata
prefix:    db '/proc/self/fdinfo/'
.len       equ $ - prefix
resident:  db 'drm-memory-vram:'
.len       equ $ - resident
requested: db 'amd-requested-vram:'
.len       equ $ - requested
evicted:   db 'amd-evicted-vram:'
.len       equ $ - evicted

section .bss
sample: resb MAX_SAMPLE + 1          ; extra byte distinguishes EOF from overflow

section .text
; int64_t q3_residency(uint64_t *resident_kib, uint64_t *requested_kib)
; One serial session. Reuse the start of the sample buffer for the path.
q3_residency:
    cld
    mov r8, rdi
    mov r9, rsi
    mov eax, [gfx_render_fd]
    test eax, eax
    js .bad_fd
    lea rdi, [sample + prefix.len + 10]
    mov byte [rdi], 0
    mov ecx, 10
.decimal:
    xor edx, edx
    div ecx
    add dl, '0'
    dec rdi
    mov [rdi], dl
    test eax, eax
    jnz .decimal
    sub rdi, prefix.len
    lea rsi, [prefix]
    mov ecx, prefix.len
    rep movsb
    sub rdi, prefix.len
    mov esi, 0x80000                ; O_RDONLY | O_CLOEXEC
.open:
    mov eax, 2                      ; open
    syscall
    cmp rax, -EINTR
    je .open
    test rax, rax
    js .return
    mov edi, eax
    lea rsi, [sample]
    mov edx, MAX_SAMPLE + 1
.read:
    xor eax, eax                    ; read through short reads to EOF
    syscall
    cmp rax, -EINTR
    je .read
    test rax, rax
    jle .close
    add rsi, rax
    sub edx, eax
    jnz .read
    mov rax, -EPROTO
.close:
    mov r10, rax
    mov eax, 3                      ; close once, even on read failure
    syscall
    test r10, r10
    js .read_error
    test rax, rax
    js .return
    lea rdi, [sample]
    sub rsi, rdi
    mov rdx, r8
    mov rcx, r9
    jmp q3_parse_residency
.read_error:
    mov rax, r10
.return:
    ret
.bad_fd:
    mov rax, -EBADF
    ret

; Compare only within the current line. Unknown keys are not evidence.
%macro counter 2
    cmp edx, %1 %+ .len
    jb %%next
    mov rdi, r9
    lea rsi, [%1]
    mov ecx, %1 %+ .len
    repe cmpsb
    jne %%next
    bts r10d, %2
    jc .invalid
    mov r9d, %2
    jmp .value
%%next:
%endmacro

; int64_t q3_parse_residency(const char *data, size_t len,
;                            uint64_t *resident_kib, uint64_t *requested_kib)
; Leaf: stage three u64 values in the red zone, commit only on success.
q3_parse_residency:
    cld
    cmp rsi, MAX_SAMPLE
    ja .invalid
    mov r8, rdi
    add r8, rsi                     ; exclusive end of sample
    jc .invalid
    mov [rsp - 32], rdx
    mov [rsp - 40], rcx
    xor r10d, r10d                  ; seen mask
.line:
    cmp rdi, r8
    je .done
    mov r9, rdi
.scan:
    cmp rdi, r8
    je .invalid                     ; unterminated, even for unrelated keys
    mov al, [rdi]
    inc rdi
    test al, al
    jz .invalid
    cmp al, 10
    jne .scan
    mov r11, rdi                    ; start of next line
    mov rdx, rdi
    sub rdx, r9
    cmp edx, MAX_LINE
    ja .invalid
    counter resident, 0
    counter requested, 1
    counter evicted, 2
.next:
    mov rdi, r11
    jmp .line
.value:
    lea rcx, [r11 - 5]              ; exactly " KiB" before LF
    cmp dword [rcx], ' KiB'
    jne .invalid
.space:
    cmp rdi, rcx
    jae .invalid                    ; need at least one digit
    mov al, [rdi]
    cmp al, ' '
    je .skip
    cmp al, 9
    jne .number
.skip:
    inc rdi
    jmp .space
.number:
    xor eax, eax
    mov esi, 10
.digit:
    mul rsi
    jc .invalid
    movzx edx, byte [rdi]
    sub edx, '0'
    cmp edx, 9
    ja .invalid
    add rax, rdx
    jc .invalid
    inc rdi
    cmp rdi, rcx
    jb .digit
    mov [rsp + r9*8 - 24], rax
    jmp .next
.done:
    cmp r10d, 7
    jne .invalid
    cmp qword [rsp - 8], 0
    jne .eviction
    mov rdx, [rsp - 32]
    mov rcx, [rsp - 40]
    mov rax, [rsp - 24]
    mov [rdx], rax
    mov rax, [rsp - 16]
    mov [rcx], rax
    xor eax, eax
    ret
.invalid:
    mov rax, -EPROTO
    ret
.eviction:
    mov rax, -ENOSPC
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

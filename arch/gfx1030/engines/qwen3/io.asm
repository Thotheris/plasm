bits 64
default rel

global q3_startup:function, q3_read:function, q3_write:function
global q3_number:function, q3_print:function
global q3_bdf:data, q3_seq:data, q3_wire:data

SYS_read         equ 0
SYS_write        equ 1
SYS_close        equ 3
SYS_fstat        equ 5
SYS_rt_sigaction equ 13
SYS_dup2         equ 33
SYS_fcntl        equ 72
SYS_openat       equ 257

EINTR           equ 4
EIO             equ 5
EINVAL          equ 22
SIGPIPE         equ 13
F_DUPFD_CLOEXEC equ 1030
AT_FDCWD        equ -100
O_WRONLY        equ 1
O_CREAT         equ 0o100
O_EXCL          equ 0o200
S_IFMT          equ 0o170000
S_IFIFO         equ 0o010000

section .rodata align=8
ignore_pipe: dq 1, 0, 0, 0           ; SIG_IGN, flags, restorer, kernel sigset
marker: db 'PLASM_N7_SUPERVISED'
marker_len equ $ - marker
bdf_pattern: db 'hhhh:hh:hh.h', 0

section .data align=8
q3_seq: dq 1

section .bss align=8
q3_bdf:  resq 1
q3_wire: resd 1

section .text
; Exact transfers: consume partial progress, retry EINTR, reject EOF/stall.
; RDI = fd, RSI = buffer, RDX = byte count. Return 0 or -errno.
q3_read:
    mov r8d, SYS_read
    jmp transfer
q3_write:
    mov r8d, SYS_write
transfer:
    test rdx, rdx
    jz .done
.more:
    mov eax, r8d
    syscall
    cmp rax, -EINTR
    je .more
    test rax, rax
    js .out
    jz .short
    add rsi, rax
    sub rdx, rax
    jnz .more
.done:
    xor eax, eax
.out:
    ret
.short:
    mov rax, -EIO
    ret

; RDI = nonempty decimal C string, no whitespace or sign. CF marks failure
; so the sequence parser can use the entire uint64_t range, including bit 63.
decimal:
    xor eax, eax
    mov esi, 10
    cmp byte [rdi], 0
    je .bad
.digit:
    movzx ecx, byte [rdi]
    sub ecx, '0'
    cmp ecx, 9
    ja .bad
    mul rsi
    jc .bad
    add rax, rcx
    jc .bad
    inc rdi
    cmp byte [rdi], 0
    jne .digit
    ret                              ; equal comparison clears CF
.bad:
    stc
    ret

q3_number:
    sub rsp, 8
    call decimal
    lea rsp, [rsp + 8]
    jc .bad
    mov edx, eax
    cmp rax, rdx
    jne .bad
    ret
.bad:
    mov rax, -EINVAL
    ret

; RDI = fd, RSI = unsigned value, at most 20 decimal digits.
q3_print:
    sub rsp, 24
    mov rax, rsi
    lea rsi, [rsp + 24]
    mov ecx, 10
.next:
    xor edx, edx
    div rcx
    add dl, '0'
    dec rsi
    mov [rsi], dl
    test rax, rax
    jnz .next
    lea rdx, [rsp + 24]
    sub rdx, rsi
    call q3_write
    add rsp, 24
    ret

; Match the supervisor's canonical lowercase dddd:bb:ss.f, slot <= 31,
; function <= 7. Check the full shape before indexing the slot/function.
check_bdf:
    lea rsi, [bdf_pattern]
    xor ecx, ecx
.next:
    mov al, [rdi + rcx]
    mov dl, [rsi + rcx]
    cmp dl, 'h'
    jne .literal
    cmp al, '0'
    jb .bad
    cmp al, '9'
    jbe .advance
    cmp al, 'a'
    jb .bad
    cmp al, 'f'
    ja .bad
.advance:
    inc ecx
    jmp .next
.literal:
    cmp al, dl
    jne .bad
    test dl, dl
    jnz .advance
    cmp byte [rdi + 8], '1'
    ja .bad
    cmp byte [rdi + 11], '7'
    ja .bad
    xor eax, eax
    ret
.bad:
    mov rax, -EINVAL
    ret

; RSI = absolute path, EDI = target descriptor. Never truncate or follow
; an existing destination. If dup2 fails, still close the temporary fd.
redirect:
    mov r8d, edi
    mov eax, SYS_openat
    mov edi, AT_FDCWD
    mov edx, O_WRONLY | O_CREAT | O_EXCL
    mov r10d, 0o600
    syscall
    test rax, rax
    js .out
    cmp eax, r8d
    je .installed
    mov edi, eax
    mov esi, r8d
    mov eax, SYS_dup2
    syscall
    mov r9, rax
    mov eax, SYS_close
    syscall
    test r9, r9
    cmovs rax, r9
    ret
.installed:
    xor eax, eax
.out:
    ret

; Called once at process entry. RDI = Linux initial stack, ESI != 0 for
; replay. Only an exact, unique environment marker enables the private ABI;
; ordinary invocations neither interpret a tail nor inspect or read stdin.
q3_startup:
    cld
    push rbx
    push r12
    push r13
    sub rsp, 144                     ; x86-64 struct stat, then grant byte
    mov rbx, rdi
    mov r13d, esi
    mov eax, SYS_rt_sigaction
    mov edi, SIGPIPE
    lea rsi, [ignore_pipe]
    xor edx, edx
    mov r10d, 8
    syscall
    test rax, rax
    js .out

    xor r12d, r12d
    mov rax, [rbx]
    lea r8, [rbx + rax*8 + 16]       ; envp after argv[argc] = NULL
.env:
    mov rdi, [r8]
    add r8, 8
    test rdi, rdi
    jz .mode
    lea rsi, [marker]
    mov ecx, marker_len
    repe cmpsb
    jne .env
    cmp byte [rdi], 0
    je .bad
    cmp byte [rdi], '='
    jne .env                         ; unrelated longer key
    cmp byte [rdi + 1], '1'
    jne .bad
    cmp byte [rdi + 2], 0
    jne .bad
    test r12d, r12d
    jnz .bad
    inc r12d
    jmp .env
.mode:
    test r12d, r12d
    jnz .supervised
    test r13d, r13d
    jnz .bad
    xor eax, eax
    jmp .out

.supervised:
    mov rax, [rbx]
    cmp rax, 5                       ; executable plus four private arguments
    jb .bad
    lea r12, [rbx + rax*8 - 24]      ; &argv[argc - 4]
    mov rdi, [r12]
    cmp byte [rdi], '/'
    jne .bad
    mov rdi, [r12 + 8]
    cmp byte [rdi], '/'
    jne .bad
    mov rdi, [r12 + 16]
    call check_bdf
    test rax, rax
    js .out
    mov rdi, [r12 + 24]
    call decimal
    jc .bad
    cmp eax, 1
    jne .bad
    mov r13, rax
    shr rax, 32
    jz .bad

    mov eax, SYS_fstat
    xor edi, edi
    mov rsi, rsp
    syscall
    test rax, rax
    js .out
    mov eax, [rsp + 24]              ; st_mode
    and eax, S_IFMT
    cmp eax, S_IFIFO
    jne .bad
    xor edi, edi
    mov rsi, rsp
    mov edx, 1
    call q3_read
    test rax, rax
    js .out
    cmp byte [rsp], 'A'
    jne .bad

    mov eax, SYS_fcntl
    mov edi, 1
    mov esi, F_DUPFD_CLOEXEC
    mov edx, 3
    syscall
    test rax, rax
    js .out
    mov [q3_wire], eax
    mov edi, 1
    mov rsi, [r12]
    call redirect
    test rax, rax
    js .out
    mov edi, 2
    mov rsi, [r12 + 8]
    call redirect
    test rax, rax
    js .out

    mov rax, [r12 + 16]
    mov [q3_bdf], rax
    mov [q3_seq], r13
    sub qword [rbx], 4
    mov qword [r12], 0
    xor eax, eax
    jmp .out
.bad:
    mov rax, -EINVAL
.out:
    add rsp, 144
    pop r13
    pop r12
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

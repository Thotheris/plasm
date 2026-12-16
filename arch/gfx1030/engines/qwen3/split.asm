bits 64
default rel

global q3_utf8:function
global q3_split:function

; Class codes are capture indices in tools/unicode_table.py; other = 0.
LETTER equ 1
NUMBER equ 2
SPACE  equ 3
EINVAL equ 22

section .rodata align=16
%include "q3_unicode.inc"

section .text
; Consume one scalar in nonempty [rdi,rsi), returning eax or CF on error.
; Never read past the supplied end, even in an incomplete multibyte suffix.
; Scratch: ecx, edx, r11d.
scalar:
    movzx eax, byte [rdi]
    inc rdi
    cmp eax, 0x80
    jb .ok
    cmp eax, 0xc2
    jb .bad
    cmp eax, 0xe0
    jb .two
    cmp eax, 0xf0
    jb .three
    cmp eax, 0xf5
    jae .bad
    and eax, 7
    mov ecx, 3
    mov r11d, 0x10000
    jmp .continuation
.three:
    and eax, 15
    mov ecx, 2
    mov r11d, 0x800
    jmp .continuation
.two:
    and eax, 31
    mov ecx, 1
    mov r11d, 0x80
.continuation:
    cmp rdi, rsi
    je .bad
    movzx edx, byte [rdi]
    inc rdi
    sub edx, 0x80
    cmp edx, 63
    ja .bad
    shl eax, 6
    or eax, edx
    dec ecx
    jnz .continuation
    cmp eax, r11d                 ; overlong encoding
    jb .bad
    lea edx, [rax - 0xd800]
    cmp edx, 0x800                ; surrogate
    jb .bad
    cmp eax, 0x10ffff
    ja .bad
.ok:
    clc
    ret
.bad:
    stc
    ret

; int64_t q3_utf8(ptr, len): validate the entire byte span once, before
; recognizing special tokens. An empty span is valid. No NUL required.
q3_utf8:
    cld
    sub rsp, 8
    add rsi, rdi
    jc .bad
.loop:
    cmp rdi, rsi
    je .ok
    call scalar
    jnc .loop
.bad:
    mov rax, -EINVAL
    add rsp, 8
    ret
.ok:
    xor eax, eax
    add rsp, 8
    ret

; As scalar, plus edx = property, r9 = start of this scalar. The first
; interned page is Latin-1, so ASCII needs only the final byte lookup.
classified:
    push rdi
    call scalar
    pop r9
    jc .return
    movzx edx, al
    cmp eax, 256
    jb .lookup
    mov ecx, eax
    shr ecx, 8
    lea r11, [page_index]
    movzx ecx, word [r11 + rcx*2]
    shl ecx, 8
    or edx, ecx
.lookup:
    lea rcx, [page_data]
    movzx edx, byte [rcx + rdx]
    clc
.return:
    ret

%macro advance 0
    cmp rdi, rsi
    je .done
    call classified
    jc .bad
%endmacro

; int64_t q3_split(ptr, len): anchored first match in a validated, nonempty
; ordinary span. r8 = start, rsi = exclusive end. Reject malformed scalars
; encountered during matching without revalidating the unconsumed suffix.
q3_split:
    cld
    push rbx
    test rsi, rsi
    jz .bad
    add rsi, rdi
    jc .bad
    mov r8, rdi

    ; (?i:'s|'t|'re|'ve|'m|'ll|'d). U+017F folds to s; U+0130 is
    ; a letter, not an ASCII byte to lowercase or decompose.
    cmp byte [rdi], 39
    jne .first
    lea rcx, [rdi + 1]
    cmp rcx, rsi
    je .first
    mov al, [rcx]
    or al, 0x20
    cmp al, 's'
    je .short_suffix
    cmp al, 't'
    je .short_suffix
    cmp al, 'm'
    je .short_suffix
    cmp al, 'd'
    je .short_suffix
    inc rcx
    cmp rcx, rsi
    je .first
    mov ax, [rdi + 1]
    cmp ax, 0xbfc5
    je .long_suffix
    or ax, 0x2020
    cmp ax, 're'
    je .long_suffix
    cmp ax, 've'
    je .long_suffix
    cmp ax, 'll'
    jne .first
.long_suffix:
    mov eax, 3
    pop rbx
    ret
.short_suffix:
    mov eax, 2
    pop rbx
    ret

.first:
    xor ebx, ebx
    call classified
    jc .bad
    cmp edx, NUMBER              ; \p{N} consumes exactly one scalar
    je .done
    cmp edx, LETTER
    je .letters
    cmp eax, 13
    je .newline
    cmp eax, 10
    je .newline

    ; [^\r\n\p{L}\p{N}]?\p{L}+: a single prefix may itself be a
    ; multibyte space, symbol, combining mark, or punctuation character.
    mov ebx, edx
    advance
    cmp edx, LETTER
    je .letters
    test ebx, ebx
    jz .punct_current
    xor ebx, ebx
    mov r10, r8
    cmp byte [r8], ' '           ; only literal ASCII space prefixes symbols
    jne .space_current
    test edx, edx
    jnz .space_current
    jmp .punct

.letters:
    advance
    cmp edx, LETTER
    je .letters
    jmp .before

    ;  ?[^\s\p{L}\p{N}]+[\r\n]*
.punct:
    advance
.punct_current:
    test edx, edx
    jz .punct
.tail_current:
    cmp eax, 13
    je .tail
    cmp eax, 10
    jne .before
.tail:
    advance
    jmp .tail_current

    ; \s*[\r\n]+ | \s+(?!\S) | \s+. Scan once and remember the
    ; last CR/LF end (rbx) and the last whitespace start (r10).
.space_current:
    cmp edx, SPACE
    jne .nonspace
    cmp eax, 13
    je .newline
    cmp eax, 10
    jne .space_more
.newline:
    mov rbx, rdi
.space_more:
    mov r10, r9
    cmp rdi, rsi
    je .space_end
    call classified
    jc .bad
    jmp .space_current
.nonspace:
    ; Leave one space before a non-space unless that would match nothing.
    mov rdi, r9
    cmp r10, r8
    cmovne rdi, r10
.space_end:
    test rbx, rbx
    cmovnz rdi, rbx
    jmp .done
.before:
    mov rdi, r9
.done:
    mov rax, rdi
    sub rax, r8
    pop rbx
    ret
.bad:
    mov rax, -EINVAL
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

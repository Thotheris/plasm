; Single-model GPT-2 byte alphabet and ranked Qwen2 BPE. All string views
; point into q3_open's validated, read-only mapping. Not reentrant.
bits 64
default rel

extern q3_tokens, q3_types, q3_merges, q3_init_specials
global q3_tokenizer_init, q3_bpe, q3_piece

%define VOCAB       151936
%define RULES       151387
%define SLOTS       (1 << 19)
%define MAX_TEXT    4096
%define MAX_WORD    131200
%define NONE        -1

section .bss align=64
; Open addressing, zero empty, otherwise id+1 or rank+1. Fewer than 30%
; of slots can be occupied; an odd step visits every slot before repeating.
vocab_slots: resd SLOTS
pair_slots:  resd SLOTS
rule_pair:   resq RULES
rule_result: resd RULES
byte_ids:    resd 256
inverse:     resw 324
joined:      resb MAX_TEXT

; Indices are original byte positions. A merge retains its left index.
alignb 64
symbols:     resd MAX_WORD
previous:    resd MAX_WORD
following:   resd MAX_WORD
; One-based min-heap. At most n-1 initial offers; each successful pop
; adds at most two and consumes a symbol, each stale pop only shrinks it.
candidates:  resq 2 * MAX_WORD + 1
heap_size:   resd 1

section .text
; (ptr, len) -> eax = first matching ID or NONE, edx = slot for insertion.
; FNV-1a selects a probe sequence; collisions always compare full views.
find_token:
    mov r8, rdi
    mov r9, rsi
    mov eax, 2166136261
    xor ecx, ecx
.hash:
    movzx edx, byte [r8 + rcx]
    xor eax, edx
    imul eax, eax, 16777619
    inc rcx
    cmp rcx, r9
    jb .hash
    mov edx, eax
    shr eax, 13
    or eax, 1
    mov r10d, eax
    lea r11, [q3_tokens]
.probe:
    and edx, SLOTS - 1
    mov eax, [abs vocab_slots + rdx*4]
    dec eax
    js .done
    mov ecx, eax
    shl ecx, 4
    cmp [r11 + rcx + 8], r9
    jne .next
    mov rdi, [r11 + rcx]
    mov rsi, r8
    mov rcx, r9
    repe cmpsb
    je .done
.next:
    add edx, r10d
    jmp .probe
.done:
    ret

; rdi = left ID : right ID -> eax = rank or NONE, edx = slot.
find_pair:
    mov rax, 0x9e3779b97f4a7c15
    imul rax, rdi
    mov rdx, rax
    shr rdx, 45
    shr rax, 26
    or eax, 1
    mov ecx, eax
.probe:
    mov eax, [abs pair_slots + rdx*4]
    dec eax
    js .done
    cmp [abs rule_pair + rax*8], rdi
    je .done
    add edx, ecx
    and edx, SLOTS - 1
    jmp .probe
.done:
    ret

q3_tokenizer_init:
    cld
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor eax, eax
    lea rdi, [vocab_slots]
    mov ecx, SLOTS / 2
    rep stosq
    lea rdi, [pair_slots]
    mov ecx, SLOTS / 2
    rep stosq
    lea rdi, [inverse]
    mov eax, NONE
    mov ecx, 324 / 2
    rep stosd

    xor r12d, r12d
    lea r13, [q3_tokens]
.vocab:
    mov rdi, [r13]
    mov rsi, [r13 + 8]
    lea rax, [rsi - 1]
    cmp rax, MAX_TEXT - 1
    ja .bad
    call find_token
    test eax, eax
    jns .bad
    inc r12d
    mov [abs vocab_slots + rdx*4], r12d
    add r13, 16
    cmp r12d, VOCAB
    jb .vocab

    ; Printable Latin-1 keeps its code point. The other 68 bytes get
    ; consecutive code points U+0100..U+0143 (including the soft hyphen).
    xor ebx, ebx
    mov r12d, 256
.byte:
    mov eax, ebx
    cmp ebx, 33
    jb .extra
    cmp ebx, 126
    jbe .spell
    cmp ebx, 161
    jb .extra
    cmp ebx, 173
    jne .spell
.extra:
    mov eax, r12d
    inc r12d
.spell:
    mov [abs inverse + rax*2], bx
    lea rdi, [joined]
    mov esi, 1
    cmp eax, 128
    jb .last
    mov edx, eax
    shr edx, 6
    or dl, 0xc0
    mov [rdi], dl
    and al, 63
    or al, 0x80
    inc esi
.last:
    mov [rdi + rsi - 1], al
    call find_token
    test eax, eax
    js .bad
    mov [abs byte_ids + rbx*4], eax
    inc ebx
    cmp ebx, 256
    jb .byte

    xor r12d, r12d
.rule:
    mov eax, r12d
    shl eax, 4
    lea rdx, [q3_merges]
    mov r13, [rdx + rax]
    mov r14, [rdx + rax + 8]
    cmp r14, 3
    jb .bad
    cmp r14, MAX_TEXT
    ja .bad
    mov rdi, r13
    mov rcx, r14
    mov al, ' '
    repne scasb
    ; No separator, or one at the very end, leaves zero bytes.
    test ecx, ecx
    jz .bad
    mov r15, r14
    sub r15, rcx
    dec r15
    jz .bad
    mov rdi, r13
    mov rsi, r15
    call find_token
    test eax, eax
    js .bad
    mov ebx, eax
    shl rbx, 32
    lea rdi, [r13 + r15 + 1]
    mov rsi, r14
    sub rsi, r15
    dec rsi
    call find_token
    test eax, eax
    js .bad
    or rbx, rax
    mov rdi, rbx
    call find_pair
    test eax, eax
    jns .bad
    lea eax, [r12 + 1]
    mov [abs pair_slots + rdx*4], eax
    mov [abs rule_pair + r12*8], rbx

    ; Resolve the concatenation once at load, never in the merge loop.
    lea rdi, [joined]
    mov rsi, r13
    mov rcx, r15
    rep movsb
    inc rsi
    mov rcx, r14
    sub rcx, r15
    dec rcx
    rep movsb
    lea rdi, [joined]
    lea rsi, [r14 - 1]
    call find_token
    test eax, eax
    js .bad
    mov [abs rule_result + r12*4], eax
    inc r12d
    cmp r12d, RULES
    jb .rule
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    jmp q3_init_specials
.bad:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    mov rax, -1
    ret

; Offer the current adjacency starting at edi. Priority is the unsigned
; packed (rank, left position) so equal ranks always merge leftmost.
offer:
    mov eax, [abs following + rdi*4]
    cmp eax, NONE
    je .done
    push rdi
    mov edi, [abs symbols + rdi*4]
    shl rdi, 32
    mov eax, [abs symbols + rax*4]
    or rdi, rax
    call find_pair
    pop rdi
    test eax, eax
    js .done
    shl rax, 32
    or rax, rdi
    mov ecx, [heap_size]
    inc ecx
    mov [heap_size], ecx
    lea r8, [candidates]
.up:
    mov edx, ecx
    shr edx, 1
    jz .store
    mov rsi, [r8 + rdx*8]
    cmp rsi, rax
    jbe .store
    mov [r8 + rcx*8], rsi
    mov ecx, edx
    jmp .up
.store:
    mov [r8 + rcx*8], rax
.done:
    ret

; Nonempty heap -> rax = minimum. Move the final element down from root.
pop_candidate:
    lea r8, [candidates]
    mov rax, [r8 + 8]
    mov ecx, [heap_size]
    mov rdi, [r8 + rcx*8]
    dec ecx
    mov [heap_size], ecx
    mov edx, 1
.down:
    lea esi, [rdx + rdx]
    cmp esi, ecx
    ja .store
    mov r9, [r8 + rsi*8]
    je .child
    cmp r9, [r8 + rsi*8 + 8]
    jbe .child
    inc esi
    mov r9, [r8 + rsi*8]
.child:
    cmp rdi, r9
    jbe .store
    mov [r8 + rdx*8], r9
    mov edx, esi
    jmp .down
.store:
    mov [r8 + rdx*8], rdi
    ret

; (bytes, size_t length, uint32_t *out, uint32_t remaining) -> count/-1.
; One ordinary word, at most Linux argv's 131071 bytes plus chat framing.
q3_bpe:
    cld
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor eax, eax
    test rsi, rsi
    jz .done
    cmp rsi, MAX_WORD
    ja .bad
    mov r12d, esi
    mov r13, rdx
    mov r14d, ecx
    xor ebx, ebx
.seed:
    movzx eax, byte [rdi + rbx]
    mov eax, [abs byte_ids + rax*4]
    mov [abs symbols + rbx*4], eax
    lea eax, [rbx - 1]
    mov [abs previous + rbx*4], eax
    lea eax, [rbx + 1]
    mov [abs following + rbx*4], eax
    inc ebx
    cmp ebx, r12d
    jb .seed
    mov dword [abs following + rbx*4 - 4], NONE
    mov dword [heap_size], 0
    xor ebx, ebx
    lea r15d, [r12 - 1]
    test r15d, r15d
    jz .emit
.initial:
    mov edi, ebx
    call offer
    inc ebx
    cmp ebx, r15d
    jb .initial
.merge:
    cmp dword [heap_size], 0
    je .emit
    call pop_candidate
    mov ebx, eax
    shr rax, 32
    mov ecx, [abs following + rbx*4]
    cmp ecx, NONE
    je .merge
    ; Consumed nodes have no successor. Either live neighbor can also
    ; have grown since the offer. Each merge strictly grows its spelling,
    ; so checking both IDs against the ranked rule proves it is current.
    mov edx, [abs symbols + rbx*4]
    shl rdx, 32
    mov esi, [abs symbols + rcx*4]
    or rdx, rsi
    cmp [abs rule_pair + rax*8], rdx
    jne .merge
    mov eax, [abs rule_result + rax*4]
    mov [abs symbols + rbx*4], eax
    mov edx, [abs following + rcx*4]
    mov [abs following + rbx*4], edx
    mov dword [abs following + rcx*4], NONE
    dec r12d
    cmp edx, NONE
    je .left
    mov [abs previous + rdx*4], ebx
    mov edi, ebx
    call offer
.left:
    mov edi, [abs previous + rbx*4]
    cmp edi, NONE
    je .merge
    call offer
    jmp .merge
.emit:
    cmp r12d, r14d
    ja .bad
    xor ebx, ebx
    xor eax, eax
.write:
    mov edx, [abs symbols + rbx*4]
    mov [r13 + rax*4], edx
    inc eax
    mov ebx, [abs following + rbx*4]
    cmp ebx, NONE
    jne .write
    jmp .done
.bad:
    mov rax, -1
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; (uint32_t id, char out[4096]) -> byte length/-1. No terminator; a
; decoded piece can contain arbitrary bytes, including NUL or partial UTF-8.
q3_piece:
    cld
    cmp edi, VOCAB
    jae .bad
    mov eax, edi
    mov rdx, [q3_types]
    mov edx, [rdx + rax*4]
    shl eax, 4
    lea r8, [q3_tokens]
    mov rdi, rsi
    mov rsi, [r8 + rax]
    mov rcx, [r8 + rax + 8]
    lea rax, [rcx - 1]
    cmp rax, MAX_TEXT - 1
    ja .bad
    cmp edx, 1
    je .normal
    mov eax, ecx
    rep movsb
    ret
.normal:
    xor eax, eax
.next:
    movzx edx, byte [rsi]
    inc rsi
    dec ecx
    cmp edx, 128
    jb .map
    cmp edx, 0xc2
    jb .bad
    cmp edx, 0xc5
    ja .bad
    test ecx, ecx
    jz .bad
    movzx r8d, byte [rsi]
    inc rsi
    dec ecx
    sub r8d, 0x80
    cmp r8d, 63
    ja .bad
    and edx, 31
    shl edx, 6
    or edx, r8d
    cmp edx, 324
    jae .bad
.map:
    movzx edx, word [abs inverse + rdx*2]
    cmp edx, 255
    ja .bad
    mov [rdi + rax], dl
    inc eax
    test ecx, ecx
    jnz .next
    ret
.bad:
    mov rax, -1
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

bits 64
default rel

global q3_open:function, q3_close:function
global q3_data:data, q3_tokens:data, q3_merges:data, q3_types:data
extern q3_tensors

PAYLOAD      equ 633495552
HEADER_LIMIT equ 64 * 1024 * 1024
MAX_FIELDS   equ 4096
VOCAB        equ 151936
MERGES       equ 151387

%define UINT32_T  4
%define INT32_T   5
%define FLOAT32_T 6
%define BOOL_T    7
%define STRING_T  8
%define ARRAY_T   9

TOKENS_ARRAY equ 0
MERGES_ARRAY equ 1
TYPES_ARRAY  equ 2

section .bss align=16
; The two span arrays borrow bytes from the mapping, as does the packed
; int32 type vector. They are valid only between successful open and close.
q3_tokens: resq 2 * VOCAB
q3_merges: resq 2 * MERGES
q3_types:  resq 1
q3_data:   resq 1
mapping:   resq 1
file_size: resq 1
keys:      resq MAX_FIELDS           ; sorted pointers to length-prefixed keys

section .rodata align=8
; Record: u32 key length, u32 GGUF type, 8 bytes of expected value or
; array selector, 40 bytes of key. Compare FP32 bitwise (positive finite).
FIELD_SIZE equ 56
%macro field 3
    %strlen %%keylen %1
%%record:
    dd %%keylen, %2
%if %2 = STRING_T
    %strlen %%len %3
    db %%len, %3
    times 7 - %%len db 0
%else
    dd %3, 0
%endif
    db %1
    times FIELD_SIZE - ($ - %%record) db 0
%endmacro

profile:
    field 'general.file_type',                     UINT32_T, 7
    field 'qwen3.context_length',                  UINT32_T, 40960
    field 'qwen3.block_count',                     UINT32_T, 28
    field 'qwen3.embedding_length',                UINT32_T, 1024
    field 'qwen3.feed_forward_length',             UINT32_T, 3072
    field 'qwen3.attention.head_count',           UINT32_T, 16
    field 'qwen3.attention.head_count_kv',        UINT32_T, 8
    field 'qwen3.attention.key_length',           UINT32_T, 128
    field 'qwen3.attention.value_length',         UINT32_T, 128
    field 'tokenizer.ggml.eos_token_id',          UINT32_T, 151645
    field 'tokenizer.ggml.padding_token_id',      UINT32_T, 151643
    field 'tokenizer.ggml.bos_token_id',          UINT32_T, 151643
    field 'general.architecture',                 STRING_T, 'qwen3'
    field 'tokenizer.ggml.model',                 STRING_T, 'gpt2'
    field 'tokenizer.ggml.pre',                   STRING_T, 'qwen2'
    field 'qwen3.rope.freq_base',                 FLOAT32_T, 1000000.0
    field 'qwen3.attention.layer_norm_rms_epsilon', FLOAT32_T, 1.0e-6
    field 'tokenizer.ggml.tokens',                ARRAY_T, TOKENS_ARRAY
    field 'tokenizer.ggml.merges',                ARRAY_T, MERGES_ARRAY
    field 'tokenizer.ggml.token_type',            ARRAY_T, TYPES_ARRAY
optional:
    field 'general.alignment',                    UINT32_T, 32
    field 'general.quantization_version',         UINT32_T, 2
    field 'qwen3.rope.dimension_count',           UINT32_T, 128
    field 'qwen3.vocab_size',                     UINT32_T, VOCAB
    field 'tokenizer.ggml.add_bos_token',         BOOL_T, 0
    field 'tokenizer.ggml.add_eos_token',         BOOL_T, 0
profile_end:
REQUIRED_FIELDS equ (optional - profile) / FIELD_SIZE

widths: db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
WIDTH_COUNT equ $ - widths

%macro control 1
    %strlen %%len %1
    db %%len, %1
%endmacro
controls:
    control '<|endoftext|>'
    control '<|im_start|>'
    control '<|im_end|>'

section .text
; int64_t q3_close(void). A failed munmap leaves ownership intact.
q3_close:
    cld
    xor eax, eax
    mov rsi, [file_size]
    test rsi, rsi
    jz .done
    mov rdi, [mapping]
    mov eax, 11                      ; munmap
    syscall
    test rax, rax
    js .done
    mov [file_size], rax
    mov [mapping], rax
    mov [q3_data], rax
    mov [q3_types], rax
.done:
    ret

; r12 = cursor, r13 = EOF minus the exact tensor payload. Compare against
; remaining bytes before advancing, including for untrusted u64 lengths.
%macro take 1
    mov rdx, r13
    sub rdx, r12
    cmp rdx, %1
    jb .invalid
    add r12, %1
%endmacro

; int64_t q3_open(const char *path). One active, immutable model file.
q3_open:
    cld
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 144                     ; Linux x86-64 struct stat
    cmp qword [file_size], 0
    jne .error
    mov esi, 0x80900                 ; O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOCTTY
    mov eax, 2                       ; open
    syscall
    test rax, rax
    js .error
    mov rbx, rax
    mov rdi, rax
    mov rsi, rsp
    mov eax, 5                       ; fstat
    syscall
    test rax, rax
    js .close_error
    mov eax, [rsp + 24]
    and eax, 0xf000                  ; S_IFMT
    cmp eax, 0x8000                  ; S_IFREG
    jne .close_error
    mov r13, [rsp + 48]              ; st_size
    cmp r13, PAYLOAD + 24
    jb .close_error
    cmp r13, PAYLOAD + HEADER_LIMIT
    ja .close_error
    xor edi, edi
    mov rsi, r13
    mov edx, 1                       ; PROT_READ
    mov r10d, 2                      ; MAP_PRIVATE
    mov r8, rbx
    xor r9d, r9d
    mov eax, 9                       ; mmap
    syscall
    test rax, rax
    js .close_error
    mov [mapping], rax
    mov [file_size], r13
    mov r12, rax
    lea r13, [rax + r13 - PAYLOAD]
    mov rdi, rbx
    mov eax, 3                       ; close
    syscall
    test rax, rax
    js .invalid

    cmp dword [r12], 'GGUF'
    jne .invalid
    cmp dword [r12 + 4], 3
    jne .invalid
    cmp qword [r12 + 8], 310
    jne .invalid
    mov r14, [r12 + 16]
    cmp r14, MAX_FIELDS
    ja .invalid
    cmp r14, REQUIRED_FIELDS
    jb .invalid
    add r12, 24
    mov r15d, REQUIRED_FIELDS
    xor ebx, ebx                     ; number of unique keys so far
.field:
    take 8
    mov r8, [r12 - 8]
    test r8, r8
    jz .invalid
    cmp r8, 65535
    ja .invalid
    mov r9, r12
    take r8

    ; Binary search by length then bytes, including unknown fields and
    ; embedded NULs. Only shift pointers, never copy file-supplied strings.
    lea r10, [keys]
    xor r11d, r11d
    mov edx, ebx
.search:
    cmp r11d, edx
    je .insert
    lea eax, [r11 + rdx]
    shr eax, 1
    mov rdi, [r10 + rax*8]
    cmp r8, [rdi]
    jb .less
    ja .greater
    add rdi, 8
    mov rsi, r9
    mov rcx, r8
    repe cmpsb
    je .invalid
    jb .less
.greater:
    lea r11d, [rax + 1]
    jmp .search
.less:
    mov edx, eax
    jmp .search
.insert:
    mov ecx, ebx
    sub ecx, r11d
    jz .store
    lea rdi, [r10 + rbx*8]
    lea rsi, [rdi - 8]
    std
    rep movsq
    cld
.store:
    lea rax, [r9 - 8]
    mov [r10 + r11*8], rax
    inc ebx

    take 4
    mov eax, [r12 - 4]
    lea r10, [profile]
    lea r11, [profile_end]
.lookup:
    cmp r8d, [r10]
    jne .advance
    mov rsi, r9
    lea rdi, [r10 + 16]
    mov rcx, r8
    repe cmpsb
    je .known
.advance:
    add r10, FIELD_SIZE
    cmp r10, r11
    jb .lookup

    ; Reject unrecognized architecture settings, skip other supported
    ; scalars and flat arrays just as in model.cpp's skip_field.
    cmp r8, 6
    jb .unknown
    cmp dword [r9], 'qwen'
    jne .unknown
    cmp word [r9 + 4], '3.'
    je .invalid
.unknown:
    mov r8d, 1
    cmp eax, ARRAY_T
    jne .skip
    take 12
    mov eax, [r12 - 12]
    mov r8, [r12 - 8]
    cmp r8, VOCAB
    ja .invalid
.skip:
    cmp eax, STRING_T
    je .skip_strings
    cmp eax, WIDTH_COUNT
    jae .invalid
    lea rdi, [widths]
    movzx eax, byte [rdi + rax]
    test eax, eax                   ; nested arrays are unsupported, even empty
    jz .invalid
    imul rax, r8                    ; at most 8 * VOCAB
    take rax
    jmp .next
.skip_strings:
    test r8, r8
    jz .next
.skip_string:
    take 8
    mov rax, [r12 - 8]
    take rax
    dec r8
    jnz .skip_string
    jmp .next

.known:
    cmp eax, [r10 + 4]
    jne .invalid
    lea r11, [optional]
    cmp r10, r11
    jae .value
    dec r15d                        ; uniqueness makes a counter sufficient
.value:
    cmp eax, ARRAY_T
    je .array
    cmp eax, STRING_T
    je .string
    cmp eax, BOOL_T
    je .flag
    take 4
    mov eax, [r12 - 4]
    cmp eax, [r10 + 8]
    jne .invalid
    jmp .next
.flag:
    take 1
    cmp byte [r12 - 1], 0
    jne .invalid
    jmp .next
.string:
    take 8
    movzx ecx, byte [r10 + 8]
    cmp rcx, [r12 - 8]
    jne .invalid
    mov rsi, r12
    take rcx
    lea rdi, [r10 + 9]
    repe cmpsb
    jne .invalid
    jmp .next

.array:
    take 12
    mov eax, [r12 - 12]
    mov r8, [r12 - 8]
    mov r10d, [r10 + 8]
    cmp r10d, TYPES_ARRAY
    je .types
    cmp eax, STRING_T
    jne .invalid
    lea r9, [q3_tokens]
    mov ecx, VOCAB
    cmp r10d, TOKENS_ARRAY
    je .strings
    lea r9, [q3_merges]
    mov ecx, MERGES
.strings:
    cmp r8, rcx
    jne .invalid
.item:
    take 8
    mov rcx, [r12 - 8]
    test rcx, rcx
    jz .invalid
    cmp rcx, 4096
    ja .invalid
    mov rdi, r12
    take rcx
    mov [r9], rdi
    mov [r9 + 8], rcx
    cmp r10d, MERGES_ARRAY
    jne .stored
    ; Exactly one ASCII space, neither leading nor trailing.
    mov al, ' '
    cmp [rdi], al
    je .invalid
    repne scasb
    test rcx, rcx                   ; zero if missing or final
    jz .invalid
    repne scasb
    je .invalid
.stored:
    add r9, 16
    dec r8
    jnz .item
    jmp .next
.types:
    cmp eax, INT32_T
    jne .invalid
    cmp r8, VOCAB
    jne .invalid
    mov rsi, r12
    take VOCAB * 4
    mov [q3_types], rsi
.type:
    lodsd
    dec eax
    cmp eax, 5                      ; unsigned: accepts only 1..6
    ja .invalid
    dec r8
    jnz .type
.next:
    dec r14
    jnz .field
    test r15d, r15d
    jnz .invalid

    ; Check controls only after all three arrays have been seen, in any order.
    mov r8, [q3_types]
    lea r9, [q3_tokens + 151643 * 16]
    lea rsi, [controls]
    mov eax, 151643
.control:
    cmp dword [r8 + rax*4], 3
    jne .invalid
    movzx ecx, byte [rsi]
    inc rsi
    cmp rcx, [r9 + 8]
    jne .invalid
    mov rdi, [r9]
    repe cmpsb
    jne .invalid
    add r9, 16
    inc eax
    cmp eax, 151645
    jbe .control

    mov rdi, r12
    lea rsi, [r13 + PAYLOAD]
    call q3_tensors
    test rax, rax
    js .invalid
    mov [q3_data], rax
    xor eax, eax
    jmp .done
.close_error:
    mov rdi, rbx
    mov eax, 3
    syscall
    jmp .error
.invalid:
    call q3_close
.error:
    mov rax, -1
.done:
    add rsp, 144
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

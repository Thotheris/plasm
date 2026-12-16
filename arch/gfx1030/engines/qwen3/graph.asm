bits 64
default rel

; dispatch.h: op followed by dst, x, y, w, n, m, pos, aux (all u32).
%macro Q3_CALL 9
    %assign %%offset 0
    %rep 9
        mov dword [r9 + %%offset], %1
        %assign %%offset %%offset + 4
        %rotate 1
    %endrep
    add r9, %%offset
%endmacro

%include "qwen3_graph.inc"

section .rodata align=4
global q3_logits_offset, q3_scratch_offset
q3_logits_offset:  dd Q3_LOGITS
q3_scratch_offset: dd Q3_SCRATCH

section .text
global q3_arena_floats, q3_graph

; int64_t q3_arena_floats(uint32_t context)
q3_arena_floats:
    cld
    test edi, edi
    jz .invalid
    cmp edi, Q3_MAX_CONTEXT
    ja .invalid
    imul eax, edi, Q3_KV_PER_POS
    add eax, Q3_CACHE
    ret
.invalid:
    mov rax, -1
    ret

; int64_t q3_graph(u32 token, u32 pos, u32 context, u32 greedy,
;                  const u32 offsets[310], struct q3_call calls[480])
; Caller supplies disjoint, valid buffers. Reject bad scalar inputs before
; touching either buffer. All arena arithmetic fits u32 through max_context.
q3_graph:
    cld
    cmp edi, Q3_VOCAB
    jae .invalid
    cmp edx, Q3_MAX_CONTEXT
    ja .invalid
    cmp esi, edx                    ; also rejects context == 0
    jae .invalid
    cmp ecx, 1
    ja .invalid
    push rbx
    push rbp
    Q3_EMIT_BEGIN

    ; edx = stride, r10d = keys, r11d = key. Advance both by a K/V pair.
    add r8, Q3_MODEL_BYTES
    imul edx, edx, Q3_KV_SIZE
    mov r10d, Q3_CACHE
    imul r11d, esi, Q3_KV_SIZE
    add r11d, r10d
    mov ebp, Q3_LAYERS
.layer:
    lea ebx, [r10 + rdx]            ; values
    lea edi, [r11 + rdx]            ; value
    Q3_EMIT_LAYER
    add r8, Q3_BLOCK_BYTES
    lea r10d, [r10 + rdx*2]
    lea r11d, [r11 + rdx*2]
    dec ebp
    jnz .layer

    sub r8, Q3_MODEL_BYTES + Q3_LAYERS * Q3_BLOCK_BYTES
    Q3_EMIT_END
    test ecx, ecx
    jz .done
    Q3_EMIT_GREEDY
.done:
    mov eax, Q3_BEGIN_COUNT + Q3_LAYERS * Q3_LAYER_COUNT + Q3_END_COUNT
    add eax, ecx
    pop rbp
    pop rbx
    ret
.invalid:
    mov rax, -1
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

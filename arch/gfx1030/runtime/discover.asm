; Linux x86-64. Called under kfd_init's exclusive session lock.
; Linux c03c1a14507d: amdkfd/kfd_topology.c node_show, sysprops_show;
; amdkfd/kfd_queue.c kfd_queue_ctx_save_restore_size, kfd_queue_acquire_buffers.
default rel
%define KFD_IMPLEMENTATION
%include "runtime/kfd.inc"
extern gfx_sys, kfd_cleanup_errno, kfd_cleanup_stage
global gfx_discover

SYS_read       equ 0
SYS_close      equ 3
SYS_fstat      equ 5
SYS_getdents64 equ 217
SYS_openat     equ 257
AT_FDCWD       equ -100
O_CLOEXEC      equ 0x80000
O_DIRECTORY    equ 0x10000
O_NOFOLLOW     equ 0x20000
O_RDWR         equ 2
PAGE           equ 4096
MAX_NODES      equ 1024             ; count bound, never a bound on node IDs

struc node
    .number:  resd 1
    .gpu:     resd 1
    ; In property_names order
    .gfx:     resd 1
    .vendor:  resd 1
    .device:  resd 1
    .minor:   resd 1
    .domain:  resd 1
    .loc:     resd 1
    .simd:    resd 1
    .per_cu:  resd 1
    .xcc:     resd 1
    .cwsr:    resd 1
    .ctl:     resd 1
    .seen:    resd 1
endstruc

section .rodata
gen_path:   db '/sys/class/kfd/kfd/topology/generation_id',0
nodes_path: db '/sys/class/kfd/kfd/topology/nodes',0
props:      db '/properties',0
props_len   equ $-props
render:     db '/dev/dri/renderD'
render_len  equ $-render
char_dev:   db '/sys/dev/char/226:'
char_len    equ $-char_dev
uevent:     db '/device/uevent',0
uevent_len  equ $-uevent
bdf_format: db '####:##:##.#',0
pci_format: db '####:####',0
property_names:
    db 'gfx_target_version ',0,'vendor_id ',0,'device_id ',0,'drm_render_minor ',0
    db 'domain ',0,'location_id ',0,'simd_count ',0,'simd_per_cu ',0
    db 'num_xcc ',0,'cwsr_size ',0,'ctl_stack_size ',0,0
pci_names: db 'DRIVER=',0,'PCI_ID=',0,'PCI_SLOT_NAME=',0,0
amdgpu: db 'amdgpu',10

section .bss
alignb 8
records:    resb MAX_NODES * node_size
candidate:  resb node_size
count:      resd 1
recheck:    resd 1
generation: resd 1
path:       resb 64                ; longest: char_len + 7 digits + uevent_len
alignb 8
dents:      resb PAGE
text:       resb PAGE              ; also scratch for struct stat

section .text
; r12 = caller's result, r13 = active DRM fd, r14 = requested domain:location
; or -1, r15 = selected immutable snapshot record. Commit only after re-scan.
gfx_discover:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push qword -1                   ; only a newly opened fd goes on the rollback stack
    mov r12,rsi
    mov r13,rdx
    mov r14,-1
    xor r15d,r15d
    cmp r13,-1
    jl .invalid
    cmp r13,0x7fffffff
    jg .invalid
    test r12,r12
    jz .invalid
    test rdi,rdi
    jz .start
    mov rsi,rdi
    call parse_bdf
    jc .invalid
    cmp byte [rsi],0
    jne .invalid
    mov r14,rax
.start:
    mov dword [count],0
    mov dword [recheck],0
    call read_generation
    test rax,rax
    js .out
    mov [generation],eax
    call scan
    test rax,rax
    js .out
    mov rax,-19                     ; ENODEV
    test r15,r15
    jz .out

    ; gfx10.3: one XCC, 32 waves/CU. Workgroup context per CU is
    ; VGPR + SGPR + LDS + HW regs, already a multiple of GPU page size.
    cmp dword [r15+node.xcc],1
    jne .invalid
    mov ecx,[r15+node.per_cu]
    test ecx,ecx
    jz .invalid
    mov eax,[r15+node.simd]
    xor edx,edx
    div ecx
    test edx,edx
    jnz .invalid
    test eax,eax
    jz .invalid
    ; Widen before multiplication: even UINT32_MAX CUs fit these intermediates.
    imul rcx,rax,32*12
    add rcx,40+8+PAGE-1
    and rcx,-PAGE
    mov edx,0x7000                  ; gfx10 control stack HW cap
    cmp rcx,rdx
    cmova rcx,rdx
    cmp ecx,[r15+node.ctl]
    jne .invalid
    imul rdx,rax,0x40000+0x4000+0x10000+0x1000
    add rdx,rcx
    mov ecx,[r15+node.cwsr]
    cmp rdx,rcx
    jne .invalid
    shl rax,10                      ; 32 waves * 32 bytes, already 64-aligned
    mov ebx,eax                     ; debugger bytes
    lea rbp,[rdx+rax+PAGE-1]
    and rbp,-PAGE
    mov eax,ebp
    cmp rbp,rax                     ; result contract is u32
    jne .invalid

    test r13,r13
    jns .validate
    lea rsi,[render]
    mov ecx,render_len
    call minor_path
    mov byte [rdi],0
    mov edi,AT_FDCWD
    lea rsi,[path]
    mov edx,O_CLOEXEC | O_NOFOLLOW | O_RDWR
    mov eax,SYS_openat
    call gfx_sys
    test rax,rax
    js .out
    mov [rsp],rax
    mov r13,rax
.validate:
    mov edi,r13d
    lea rsi,[text]
    mov eax,SYS_fstat
    call gfx_sys
    test rax,rax
    js .out
    mov eax,[text+24]               ; x86-64 stat.st_mode
    and eax,0xf000
    cmp eax,0x2000                  ; S_IFCHR
    jne .stale
    mov eax,[r15+node.minor]        ; Linux new_encode_dev(226, minor)
    movzx edx,al
    and eax,-256
    shl eax,12
    or eax,226 << 8
    or eax,edx
    cmp rax,[text+40]               ; st_rdev, not the filesystem device
    jne .stale
    ; Resolve through the opened character device's dev_t, not a guessed card.
    lea rsi,[char_dev]
    mov ecx,char_len
    call minor_path
    lea rsi,[uevent]
    mov ecx,uevent_len
    rep movsb
    mov edi,AT_FDCWD
    lea rsi,[path]
    call read_file
    test rax,rax
    js .out
    lea rdi,[pci_names]
    call fields
    test rax,rax
    js .out
    mov dword [recheck],1
    call scan
    test rax,rax
    js .out
    call read_generation
    test rax,rax
    js .out
    cmp eax,[generation]
    jne .stale
    mov eax,[r15+node.gpu]
    mov [r12+gfx_device.gpu_id],eax
    mov eax,[r15+node.minor]
    mov [r12+gfx_device.drm_minor],eax
    mov eax,[r15+node.cwsr]
    mov [r12+gfx_device.cwsr_size],eax
    mov eax,[r15+node.ctl]
    mov [r12+gfx_device.ctl_stack_size],eax
    mov [r12+gfx_device.debug_size],ebx
    mov [r12+gfx_device.cwsr_total],ebp
    mov rax,r13
    jmp .return
.stale:
    mov rax,-116                    ; ESTALE
    jmp .out
.invalid:
    mov rax,-22
.out:
    mov rdi,[rsp]
    test rdi,rdi
    js .return
    call close_owned
.return:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Close edi exactly once. Keep the first cleanup error separately, and
; return it to the caller only if the operation in rax succeeded.
close_owned:
    push rax
    mov eax,SYS_close
    call gfx_sys
    pop rdx
    test rax,rax
    jns .status
    cmp qword [kfd_cleanup_errno],0
    jne .status
    mov [kfd_cleanup_errno],rax
    mov dword [kfd_cleanup_stage],KFD_STAGE_CLOSE
.status:
    test rdx,rdx
    cmovs rax,rdx
    ret

; Append up to seven decimal digits to the prefix (rsi,ecx). Return end in rdi.
minor_path:
    lea rdi,[path]
    rep movsb
    mov eax,[r15+node.minor]
    mov r8d,10
.digit:
    xor edx,edx
    div r8d
    add dl,'0'
    push rdx
    inc ecx
    test eax,eax
    jnz .digit
.copy:
    pop rax
    stosb
    dec ecx
    jnz .copy
    ret

; Enumerate twice. The second pass consumes each snapshot entry exactly once,
; irrespective of getdents ordering or buffer boundaries.
scan:
    push rbx
    push rbp
    sub rsp,24                      ; end of batch, suffix, count this pass
    mov dword [rsp+16],0
    mov edi,AT_FDCWD
    lea rsi,[nodes_path]
    mov edx,O_DIRECTORY | O_CLOEXEC
    mov eax,SYS_openat
    call gfx_sys
    test rax,rax
    js .return
    mov ebx,eax
.batch:
    mov edi,ebx
    lea rsi,[dents]
    mov edx,PAGE
    mov eax,SYS_getdents64
    call gfx_sys
    test rax,rax
    js .done
    jz .eof
    cmp rax,PAGE
    ja .bad
    mov rbp,rsi
    add rax,rsi
    mov [rsp],rax
.next:
    mov rcx,[rsp]
    sub rcx,rbp
    jz .batch
    cmp rcx,24                      ; linux_dirent64.d_name at offset 19
    jb .bad
    movzx eax,word [rbp+16]
    cmp eax,24
    jb .bad
    test al,7
    jnz .bad
    cmp rax,rcx
    ja .bad
    lea rsi,[rbp+19]
    add rbp,rax
    cmp word [rsi],'.'
    je .next
    cmp word [rsi],'..'
    jne .numeric
    cmp byte [rsi+2],0
    je .next
.bad:
    mov rax,-22
    jmp .done
.numeric:
    lea rdi,[path]
    mov r8,rsi
    cmp byte [rsi],'0'
    jne .digits
    cmp byte [rsi+1],0              ; canonical sysfs integer node name
    jne .bad
.digits:
    xor eax,eax
.loop:
    cmp rsi,rbp
    jae .bad
    movzx edx,byte [rsi]
    test dl,dl
    jz .node
    mov [rdi],dl
    inc rdi
    inc rsi
    sub edx,'0'
    cmp edx,9
    ja .bad
    imul rax,rax,10
    add rax,rdx
    mov edx,eax
    cmp rdx,rax
    jne .bad
    jmp .loop
.node:
    cmp rsi,r8
    je .bad
    mov [rsp+8],rdi
    mov rdx,'/gpu_id'
    mov [rdi],rdx
    mov [candidate+node.number],eax
    lea rdi,[candidate+node.gpu]
    xor eax,eax
    mov ecx,node_size/4-1
    rep stosd
    mov edi,ebx
    lea rsi,[path]
    call read_num
    test rax,rax
    js .done
    jz .save                        ; CPU node
    mov [candidate+node.gpu],eax
    mov rdi,[rsp+8]
    lea rsi,[props]
    mov ecx,props_len
    rep movsb
    mov edi,ebx
    lea rsi,[path]
    call read_file
    test rax,rax
    js .done
    lea rdi,[property_names]
    call fields
    test rax,rax
    js .done
.save:
    call snapshot
    test rax,rax
    js .done
    inc dword [rsp+16]
    jmp .next
.eof:
    mov edx,[rsp+16]
    cmp edx,[count]
    je .done
    mov rax,-116
.done:
    mov edi,ebx
    call close_owned
.return:
    add rsp,24
    pop rbp
    pop rbx
    ret

snapshot:
    lea rsi,[candidate]
    lea rdi,[records]
    mov ecx,[count]
    mov edx,[rsi+node.gpu]
    mov eax,[rsi+node.number]
.find:
    test ecx,ecx
    jz .new
    cmp eax,[rdi+node.number]
    je .existing
    test edx,edx
    jz .next
    cmp dword [rdi+node.gpu],0
    je .next
    cmp edx,[rdi+node.gpu]
    je .duplicate
    mov r8d,[rsi+node.minor]
    cmp r8d,[rdi+node.minor]
    je .duplicate
    mov r8,[rsi+node.domain]
    cmp r8,[rdi+node.domain]
    je .duplicate
.next:
    add rdi,node_size
    dec ecx
    jmp .find
.existing:
    cmp dword [recheck],0
    je .duplicate
    mov ecx,node_size/4             ; includes seen=0; duplicate visits fail
    repe cmpsd
    jne .stale
    mov dword [rdi-4],1
    jmp .ok
.new:
    cmp dword [recheck],0
    jne .stale
    mov rax,-75                     ; EOVERFLOW
    cmp dword [count],MAX_NODES
    jae .return
    inc dword [count]
    mov r8,rdi
    mov ecx,node_size/4
    rep movsd
    test edx,edx
    jz .ok
    cmp dword [r8+node.gfx],100300
    jne .ok
    cmp dword [r8+node.vendor],0x1002
    jne .ok
    mov eax,[r8+node.domain]
    mov edx,[r8+node.loc]
    cmp eax,65535
    ja .stale
    cmp edx,65535
    ja .stale
    shl eax,16
    or eax,edx
    cmp r14,-1
    je .match
    cmp rax,r14
    jne .ok
.match:
    test r15,r15
    jnz .duplicate
    mov eax,[r8+node.minor]
    sub eax,128
    cmp eax,0xfffff-128
    ja .stale
    mov eax,[r8+node.device]
    dec eax
    cmp eax,65534
    ja .stale
    mov r15,r8
.ok:
    xor eax,eax
.return:
    ret
.duplicate:
    mov rax,-76                     ; ENOTUNIQ
    ret
.stale:
    mov rax,-116
    ret

; openat(dirfd, path), consume short reads to EOF. Sysfs text attributes
; must fit *below* PAGE_SIZE with a final LF and no embedded NULs.
read_file:
    sub rsp,8
    mov edx,O_CLOEXEC | O_NOFOLLOW
    mov eax,SYS_openat
    call gfx_sys
    test rax,rax
    js .return
    mov edi,eax
    lea rsi,[text]
    mov edx,PAGE
.read:
    mov eax,SYS_read
    call gfx_sys
    test rax,rax
    js .close
    jz .end
    add rsi,rax
    sub rdx,rax
    ja .read
.invalid:
    mov rax,-22
    jmp .close
.end:
    cmp edx,PAGE
    je .invalid
    cmp byte [rsi-1],10
    jne .invalid
    mov byte [rsi],0
    mov r8d,edi
    lea rdi,[text]
    mov ecx,PAGE
    sub ecx,edx
    repne scasb
    mov edi,r8d
    je .invalid
.close:
    add rsp,8
    jmp close_owned
.return:
    add rsp,8
    ret

read_generation:
    mov edi,AT_FDCWD
    lea rsi,[gen_path]
read_num:
    sub rsp,8
    call read_file
    test rax,rax
    js .return
    lea rsi,[text]
    call decimal
    jc .invalid
    cmp byte [rsi],0
    jne .invalid
    mov edx,eax
    cmp rdx,rax
    jne .invalid
.return:
    add rsp,8
    ret
.invalid:
    mov rax,-22
    jmp .return

; Consume unsigned decimal through LF, including 64-bit properties that we
; don't use (notably unique_id). Return CF on syntax or arithmetic overflow.
decimal:
    xor eax,eax
    mov ecx,10
.digit:
    movzx r11d,byte [rsi]
    sub r11d,'0'
    cmp r11d,9
    ja .bad
    mul rcx
    jc .bad
    add rax,r11
    jc .bad
    inc rsi
    cmp byte [rsi],10
    jne .digit
    inc rsi
    clc
    ret
.bad:
    stc
    ret

; Parse exactly the requested fields, once each, in any order. rdi is a
; table of NUL-terminated prefixes including the actual Linux separator.
fields:
    push rbx
    mov rbx,rdi
    lea r10,[pci_names]
    lea rsi,[text]
    xor r9d,r9d                     ; found mask
.line:
    mov rdi,rbx
    xor r8d,r8d                     ; key index
.key:
    xor ecx,ecx
.compare:
    mov al,[rdi+rcx]
    test al,al
    jz .found
    cmp al,[rsi+rcx]
    jne .skip_key
    inc ecx
    jmp .compare
.skip_key:
    inc rdi
    cmp byte [rdi-1],0
    jne .skip_key
    inc r8d
    cmp byte [rdi],0
    jne .key
    cmp rbx,r10                     ; PCI uevent contains other free-form values
    je .skip_line
    mov rdi,rsi
.unknown:
    lodsb
    cmp al,' '
    je .value
    cmp al,'_'
    je .unknown
    sub al,'0'
    cmp al,9
    jbe .unknown
    sub al,'a'-'0'
    cmp al,25
    jbe .unknown
    jmp .bad
.value:
    inc rdi
    cmp rdi,rsi
    je .bad
    call decimal
    jc .bad
    jmp .next
.skip_line:
    lodsb
    cmp al,10
    jne .skip_line
    jmp .next
.found:
    bts r9d,r8d
    jc .bad
    add rsi,rcx
    cmp rbx,r10
    je .pci
    call decimal
    jc .bad
    mov edx,eax
    cmp rdx,rax
    jne .bad
    lea rdi,[candidate+node.gfx]
    mov [rdi+r8*4],eax
    jmp .next
.pci:
    test r8d,r8d
    jnz .id
    lea rdi,[amdgpu]
    mov ecx,7
    repe cmpsb
    jne .bad
    jmp .next
.id:
    cmp r8d,1
    jne .slot
    lea rdi,[pci_format]
    call parse_hex
    jc .bad
    mov edx,[r15+node.device]
    or edx,0x10020000
    cmp eax,edx
    jne .bad
    jmp .lf
.slot:
    call parse_bdf
    jc .bad
    mov edx,[r15+node.domain]
    shl edx,16
    or edx,[r15+node.loc]
    cmp eax,edx
    jne .bad
.lf:
    lodsb
    cmp al,10
    jne .bad
.next:
    cmp byte [rsi],0
    jne .line
    mov eax,(1 << ((node.seen-node.gfx)/4))-1
    cmp rbx,r10
    jne .mask
    mov eax,7
.mask:
    cmp eax,r9d
    jne .bad
    xor eax,eax
    pop rbx
    ret
.bad:
    mov rax,-22
    pop rbx
    ret

; PCI dddd:bb:dd.f -> domain<<16 | pci_dev_id. No aliases, suffixes or
; short names. The caller checks for either NUL (argument) or LF (uevent).
parse_bdf:
    lea rdi,[bdf_format]
    sub rsp,8
    call parse_hex
    lea rsp,[rsp+8]
    jc .return
    test eax,0xe08                  ; device < 32 and function < 8
    jnz .bad
    mov edx,eax
    and edx,7
    mov ecx,eax
    shr ecx,1                       ; device occupies bits [8:4] in the text
    and ecx,0xf8
    or edx,ecx
    shr rax,12
    shl eax,8
    or eax,edx
.return:
    ret
.bad:
    stc
    ret

parse_hex:
    xor eax,eax
.next:
    mov cl,[rdi]
    test cl,cl
    jz .done
    inc rdi
    movzx edx,byte [rsi]
    inc rsi
    cmp cl,'#'
    je .digit
    cmp dl,cl
    jne .bad
    jmp .next
.digit:
    sub edx,'0'
    cmp edx,9
    jbe .append
    or edx,32
    sub edx,'a'-'0'
    cmp edx,5
    ja .bad
    add edx,10
.append:
    shl rax,4
    or rax,rdx
    jmp .next
.done:
    clc
    ret
.bad:
    stc
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

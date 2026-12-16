; Linux x86-64, gfx1030 direct PM4. See kfd_consts.inc for the UAPI pin.
; No queue packet, write-pointer advance or doorbell write belongs here.
default rel
%define KFD_IMPLEMENTATION
%include "runtime/kfd.inc"
%include "runtime/kfd_consts.inc"

extern gfx_sys, gfx_discover, kfd_wait
global kfd_init, kfd_alloc, kfd_close, gfx_image_owned, gfx_output_owned
global gfx_data_owned:function hidden
global gfx_render_fd:data hidden
global gfx_hdp_init:function hidden
global gfx_hdp_flush:function hidden
global gfx_hdp:data hidden
global kfd_error_stage, kfd_cleanup_stage, kfd_cleanup_errno
global gfx_state, gfx_ring, gfx_wptr, gfx_rptr, gfx_signal, gfx_args
global gfx_doorbell, gfx_tail, gfx_seq, gfx_eop, gfx_cwsr
global gfx_info, gfx_queue_id, gfx_kfd_major, gfx_kfd_minor

SYS_close   equ 3
SYS_mmap    equ 9
SYS_munmap  equ 11
SYS_ioctl   equ 16
SYS_openat  equ 257
PROT_RW     equ 3
MAP_SHARED  equ 1
MAP_PRIVATE equ 2
MAP_FIXED   equ 0x10
MAP_ANON    equ 0x20

EIO             equ 5
EFAULT          equ 14
EBUSY           equ 16
EINVAL          equ 22
ENOSPC          equ 28
EOVERFLOW       equ 75
EPROTONOSUPPORT equ 93
ESTALE          equ 116

VA_LIMIT    equ 1 << 47     ; low canonical half, even on LA57 hosts
WRITE_BO    equ KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
GTT_BO      equ WRITE_BO | KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
EXEC_BO     equ GTT_BO | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
VRAM_BO     equ WRITE_BO | KFD_IOC_ALLOC_MEM_FLAGS_VRAM
; The command processor fetches the EOP ring from private, executable VRAM.
EOP_BO      equ VRAM_BO | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
HDP_BO      equ KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT

; A successful MAP_FIXED replaces the reservation, so exactly one munmap
; releases either kind of VA. Neither handle nor queue ID uses a sentinel.
RESERVED    equ 1
ALLOCATED   equ 2
CPU_MAPPED  equ 3
GPU_MAPPED  equ 4
UNCERTAIN   equ 5
struc bo
    .va:        resq 1
    .capacity:  resq 1
    .requested: resq 1
    .handle:    resq 1
    .api_flags: resd 1       ; zero for private runtime resources
    .phase:     resd 1
endstruc

section .rodata
kfd_path: db '/dev/kfd', 0

section .data
gfx_render_fd: dd -1
kfd_fd:    dd -1

section .bss align=16
gfx_state:         resd 1
kfd_error_stage:   resd 1
kfd_cleanup_stage: resd 1
gfx_queue_id:      resd 1
kfd_cleanup_errno: resq 1
queue_live:        resd 1
doorbell_live:     resd 1
doorbell_base:     resq 1
session_ptrs:
gfx_ring:          resq 1
gfx_wptr:          resq 1
gfx_rptr:          resq 1
gfx_signal:        resq 1
gfx_args:          resq 1
gfx_doorbell:      resq 1
gfx_tail:          resq 1
gfx_seq:           resq 1
gfx_eop:           resq 1
gfx_cwsr:          resq 1
gfx_hdp:           resq 1
session_end:

; ACQUIRE_VM binds the process to the DRM file, not the KFD descriptor.
; A zero GPU ID means gfx_render_fd is still a session-owned candidate.
bound_gpu_id:      resd 1
bound_minor:       resd 1
gfx_info:          resb gfx_device_size
gfx_kfd_major:     resd 1
gfx_kfd_minor:     resd 1

; Only the EXCLUSIVE owner touches ioctl scratch or changes the BO stack.
ioargs:            resb KFD_CREATE_ARGS_SIZE
bo_end:            resq 1
bos:               resb 6 * bo_size
; Optional CPU-only HDP mapping occupies the first slot before any user
; allocations. Keep the same 4096 caller slots with or without it.
hdp_slot:
user_bos:          resb 4096 * bo_size
bos_limit:         resb bo_size

section .text
; All ioctl records have qword-multiple sizes. Zero padding and all in/out
; fields including n_success, even when reusing a record after an error.
%macro clear_args 1
    lea rdi, [ioargs]
    mov ecx, %1 / 8
    xor eax, eax
    rep stosq
    lea rdx, [ioargs]
%endmacro

%macro kfd_ioctl 1
    mov eax, SYS_ioctl
    mov edi, [kfd_fd]
    mov esi, %1
    call gfx_sys
%endmacro

; Preserve the first operation failure independently of unwind failures.
; RAX = original error, EDX = stage. Safe also for a competing caller.
operation_error:
    mov r8, rax
    xor eax, eax
    lock cmpxchg [kfd_error_stage], edx
    mov rax, r8
    ret

busy:
    mov rax, -EBUSY
    jmp operation_error

; RAX = cleanup result. On any unresolved dependency retain the remaining
; stack and descriptors until process exit. Never retry close(2) on Linux.
quarantine:
    mov [kfd_cleanup_errno], rax
    mov dword [kfd_cleanup_stage], KFD_STAGE_CLOSE
    mov dword [gfx_state], POISONED
    ret

; rdi = requested bytes, esi = Linux allocation flags, edx = API flags.
; Return 0 and the common VA in rdx. The caller owns rollback to its mark
; even on failure: a failed map can have already installed the GPU PTEs.
acquire_bo:
    push rbx
    mov rbx, [bo_end]
    lea rax, [bos_limit]
    cmp rbx, rax
    jb .space
    ja .full
    cmp qword [gfx_hdp], 0
    je .full
.space:
    mov [rbx + bo.requested], rdi
    mov [rbx + bo.api_flags], edx
    mov r10d, esi
    mov rsi, rdi
    add rsi, KFD_PAGE_SIZE - 1
    jc .overflow
    and rsi, -KFD_PAGE_SIZE
    mov rax, VA_LIMIT
    cmp rsi, rax
    jae .overflow
    mov [rbx + bo.capacity], rsi
    clear_args KFD_ALLOC_ARGS_SIZE
    mov [rdx + KFD_ALLOC_FLAGS], r10d
    mov [rdx + KFD_ALLOC_SIZE], rsi
    mov eax, [gfx_info + gfx_device.gpu_id]
    mov [rdx + KFD_ALLOC_GPU_ID], eax

    ; Never MAP_FIXED into a guessed hole. The private EOP BO retains this
    ; PROT_NONE reservation rather than exposing private VRAM to the CPU.
    mov eax, SYS_mmap
    xor edi, edi
    xor edx, edx
    mov r10d, MAP_PRIVATE | MAP_ANON
    mov r8, -1
    xor r9d, r9d
    call gfx_sys
    cmp rax, -4095
    jae .out
    mov [rbx + bo.va], rax
    mov dword [rbx + bo.phase], RESERVED
    add qword [bo_end], bo_size
    test rax, rax
    jz .overflow
    test eax, KFD_PAGE_SIZE - 1
    jnz .overflow
    mov rcx, VA_LIMIT
    sub rcx, rsi
    cmp rax, rcx
    ja .overflow
    lea rdx, [ioargs]
    mov [rdx + KFD_ALLOC_VA_ADDR], rax
    mov r10d, [rdx + KFD_ALLOC_FLAGS]
    kfd_ioctl AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    ; kfd_ioctl copies IOWR results back AFTER the driver operation. On
    ; EFAULT neither the returned handle nor a map count can be trusted.
    cmp rax, -EFAULT
    je .copy_fault
    test rax, rax
    js .out
    mov rax, [rdx + KFD_ALLOC_HANDLE]
    mov [rbx + bo.handle], rax
    mov dword [rbx + bo.phase], ALLOCATED
    ; KFD returns the input flags unchanged. Reject a changed domain or
    ; lost PUBLIC access; actual residency is checked separately via fdinfo.
    cmp [rdx + KFD_ALLOC_FLAGS], r10d
    jne .bad_map
    cmp r10d, EOP_BO
    je .gpu
    mov r9, [rdx + KFD_ALLOC_MMAP_OFFSET]
    test r9, r9
    jz .bad_map
    test r9d, KFD_PAGE_SIZE - 1
    jnz .bad_map
    mov r8d, [gfx_render_fd]
    cmp r10d, HDP_BO
    jne .cpu_map
    ; kfd_chardev.c returns a KFD MMIO token, not a DRM BO offset.
    ; Require the exact device and page with no additional type/offset bits.
    mov eax, [gfx_info + gfx_device.gpu_id]
    shl rax, KFD_MMAP_GPU_ID_SHIFT
    cmp r9, rax
    jne .bad_map
    mov r8d, [kfd_fd]
.cpu_map:
    mov eax, SYS_mmap
    mov rdi, [rbx + bo.va]
    mov rsi, [rbx + bo.capacity]
    mov edx, PROT_RW
    mov r10d, MAP_SHARED | MAP_FIXED
    call gfx_sys
    cmp rax, -4095
    jae .out
    cmp rax, [rbx + bo.va]
    jne .bad_map
    mov dword [rbx + bo.phase], CPU_MAPPED
    cmp dword [ioargs + KFD_ALLOC_FLAGS], HDP_BO
    jne .gpu
    mov rdx, rax                 ; CPU only: never install a GPU mapping
    xor eax, eax
    jmp .out
.gpu:
    clear_args KFD_MAP_ARGS_SIZE
    mov rax, [rbx + bo.handle]
    mov [rdx + KFD_MAP_HANDLE], rax
    lea rax, [gfx_info + gfx_device.gpu_id]
    mov [rdx + KFD_MAP_DEVICE_IDS_ARRAY_PTR], rax
    mov dword [rdx + KFD_MAP_N_DEVICES], 1
    kfd_ioctl AMDKFD_IOC_MAP_MEMORY_TO_GPU
    cmp rax, -EFAULT
    je .copy_fault
    ; kfd_chardev.c increments n_success BEFORE sync_memory, which can
    ; still fail. Never free that handle without a successful unmap.
    cmp dword [rdx + KFD_MAP_N_SUCCESS], 1
    ja .unknown
    jb .incomplete
    mov dword [rbx + bo.phase], GPU_MAPPED
    mov rdx, [rbx + bo.va]
.out:
    pop rbx
    ret
.copy_fault:
    mov dword [gfx_state], POISONED
    jmp .out
.unknown:
    mov dword [rbx + bo.phase], UNCERTAIN
.incomplete:
    test rax, rax
    js .out
.bad_map:
    mov rax, -EIO
    jmp .out
.full:
    mov rax, -ENOSPC
    jmp .out
.overflow:
    mov rax, -EOVERFLOW
    jmp .out

; rdi = saved stack end. Keep the VA unavailable for reuse until the GPU
; mapping and handle are gone. One unmap releases the CPU view/reservation.
release_to:
    push rbx
    push r12
    sub rsp, 8
    mov r12, rdi
.next:
    mov rbx, [bo_end]
    cmp rbx, r12
    je .done
    sub rbx, bo_size
    cmp dword [rbx + bo.phase], GPU_MAPPED
    ja .unknown
    jb .handle
    clear_args KFD_UNMAP_ARGS_SIZE
    mov rax, [rbx + bo.handle]
    mov [rdx + KFD_UNMAP_HANDLE], rax
    lea rax, [gfx_info + gfx_device.gpu_id]
    mov [rdx + KFD_UNMAP_DEVICE_IDS_ARRAY_PTR], rax
    mov dword [rdx + KFD_UNMAP_N_DEVICES], 1
    kfd_ioctl AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU
    test rax, rax
    js .out
    cmp dword [rdx + KFD_UNMAP_N_SUCCESS], 1
    jne .unknown
.handle:
    cmp dword [rbx + bo.phase], RESERVED
    je .va
    clear_args KFD_FREE_ARGS_SIZE
    mov rax, [rbx + bo.handle]
    mov [rdx + KFD_FREE_HANDLE], rax
    kfd_ioctl AMDKFD_IOC_FREE_MEMORY_OF_GPU
    test rax, rax
    js .out
    mov dword [rbx + bo.phase], RESERVED
.va:
    mov eax, SYS_munmap
    mov rdi, [rbx + bo.va]
    mov rsi, [rbx + bo.capacity]
    call gfx_sys
    test rax, rax
    js .out
    mov [bo_end], rbx
    jmp .next
.unknown:
    mov rax, -EIO
    jmp .out
.done:
    xor eax, eax
.out:
    add rsp, 8
    pop r12
    pop rbx
    ret

%macro private_bo 3
    mov edi, %1
    mov esi, %2
    xor edx, edx
    call acquire_bo
    test rax, rax
    js .failed
    mov [%3], rdx
%endmacro

kfd_init:
    xor eax, eax
    mov ecx, EXCLUSIVE
    mov edx, KFD_STAGE_INIT
    lock cmpxchg [gfx_state], ecx
    jne busy
    push rbx
    mov dword [kfd_error_stage], KFD_STAGE_NONE
    mov dword [kfd_cleanup_stage], KFD_STAGE_NONE
    mov qword [kfd_cleanup_errno], 0
    lea rax, [bos]
    mov [bo_end], rax
    lea rsi, [gfx_info]
    movsxd rdx, [gfx_render_fd]
    call gfx_discover
    ; Discovery has already recorded any close failure during its unwind.
    cmp qword [kfd_cleanup_errno], 0
    jne .poison
    test rax, rax
    js .failed
    mov [gfx_render_fd], eax
    mov eax, [bound_gpu_id]
    test eax, eax
    jz .open
    cmp eax, [gfx_info + gfx_device.gpu_id]
    jne .stale
    mov eax, [bound_minor]
    cmp eax, [gfx_info + gfx_device.drm_minor]
    jne .stale
.open:
    mov eax, SYS_openat
    mov rdi, -100              ; AT_FDCWD
    lea rsi, [kfd_path]
    mov edx, 0x80002           ; O_CLOEXEC | O_RDWR
    xor r10d, r10d
    call gfx_sys
    test rax, rax
    js .failed
    mov [kfd_fd], eax
    clear_args KFD_VERSION_ARGS_SIZE
    kfd_ioctl AMDKFD_IOC_GET_VERSION
    test rax, rax
    js .failed
    ; Require the audited UAPI baseline, allowing additive minor versions.
    mov eax, [rdx + KFD_VERSION_MAJOR_VERSION]
    mov [gfx_kfd_major], eax
    cmp eax, KFD_IOCTL_MAJOR_VERSION
    jne .version
    mov eax, [rdx + KFD_VERSION_MINOR_VERSION]
    mov [gfx_kfd_minor], eax
    cmp eax, KFD_IOCTL_MINOR_VERSION
    jb .version
    clear_args KFD_ACQUIRE_ARGS_SIZE
    mov eax, [gfx_render_fd]
    mov [rdx + KFD_ACQUIRE_DRM_FD], eax
    mov eax, [gfx_info + gfx_device.gpu_id]
    mov [rdx + KFD_ACQUIRE_GPU_ID], eax
    kfd_ioctl AMDKFD_IOC_ACQUIRE_VM
    test rax, rax
    js .failed
    mov eax, [gfx_info + gfx_device.gpu_id]
    mov [bound_gpu_id], eax
    mov eax, [gfx_info + gfx_device.drm_minor]
    mov [bound_minor], eax

    ; CPF fetches PM4 as instructions, even for a fence-only queue.
    private_bo RING_BYTES, EXEC_BO, gfx_ring
    ; Both pointers share a page-sized BO, satisfying kfd_queue.c's span checks.
    private_bo KFD_PAGE_SIZE, GTT_BO, gfx_wptr
    add rdx, 64
    mov [gfx_rptr], rdx
    private_bo KFD_PAGE_SIZE, GTT_BO, gfx_signal
    private_bo ARG_BYTES, GTT_BO, gfx_args
    private_bo KFD_EOP_SIZE, EOP_BO, gfx_eop
    private_bo [gfx_info + gfx_device.cwsr_total], EXEC_BO, gfx_cwsr

    ; kfd_context_save_area_header, one XCC. Debug storage follows the
    ; reported save area, not the page-rounded end of its allocation.
    mov rdi, rdx
    mov ecx, 8
    xor eax, eax
    rep stosq
    mov eax, [gfx_info + gfx_device.cwsr_size]
    mov [rdx + KFD_CWSR_DEBUG_OFFSET], eax
    mov eax, [gfx_info + gfx_device.debug_size]
    mov [rdx + KFD_CWSR_DEBUG_SIZE], eax
    mov rdi, [gfx_wptr]
    mov qword [rdi], 0
    mov qword [rdi + 64], 0
    mov rdi, [gfx_signal]
    mov qword [rdi], 0
    mov rdi, [gfx_ring]
    mov ecx, RING_BYTES / 8
    xor eax, eax
    rep stosq
    sfence

    clear_args KFD_CREATE_ARGS_SIZE
    mov rax, [gfx_ring]
    mov [rdx + KFD_CREATE_RING_BASE_ADDRESS], rax
    mov rax, [gfx_wptr]
    mov [rdx + KFD_CREATE_WRITE_POINTER_ADDRESS], rax
    mov rax, [gfx_rptr]
    mov [rdx + KFD_CREATE_READ_POINTER_ADDRESS], rax
    mov dword [rdx + KFD_CREATE_RING_SIZE], RING_BYTES
    mov eax, [gfx_info + gfx_device.gpu_id]
    mov [rdx + KFD_CREATE_GPU_ID], eax
    mov dword [rdx + KFD_CREATE_QUEUE_TYPE], KFD_IOC_QUEUE_TYPE_COMPUTE
    mov dword [rdx + KFD_CREATE_QUEUE_PERCENTAGE], KFD_MAX_QUEUE_PERCENTAGE
    mov dword [rdx + KFD_CREATE_QUEUE_PRIORITY], 7
    mov rax, [gfx_eop]
    mov [rdx + KFD_CREATE_EOP_BUFFER_ADDRESS], rax
    mov qword [rdx + KFD_CREATE_EOP_BUFFER_SIZE], KFD_EOP_SIZE
    mov rax, [gfx_cwsr]
    mov [rdx + KFD_CREATE_CTX_SAVE_RESTORE_ADDRESS], rax
    mov eax, [gfx_info + gfx_device.cwsr_size]
    mov [rdx + KFD_CREATE_CTX_SAVE_RESTORE_SIZE], eax
    mov eax, [gfx_info + gfx_device.ctl_stack_size]
    mov [rdx + KFD_CREATE_CTL_STACK_SIZE], eax
    kfd_ioctl AMDKFD_IOC_CREATE_QUEUE
    cmp rax, -EFAULT          ; queue may be live with no usable ID
    je .poison
    test rax, rax
    js .failed
    mov eax, [rdx + KFD_CREATE_QUEUE_ID]
    mov [gfx_queue_id], eax
    mov dword [queue_live], 1

    ; kfd_chardev.c: SOC15 returns the process-frame offset ORed into
    ; the opaque mmap token. Keep ALL high bits for the KFD fd, including
    ; bit 63. kfd_doorbell.c requires mapping the entire 2-page slice.
    mov r9, [rdx + KFD_CREATE_DOORBELL_OFFSET]
    test r9b, 7
    jnz .bad_doorbell
    mov ebx, r9d
    and ebx, KFD_DOORBELL_SLICE - 1
    and r9, -KFD_DOORBELL_SLICE
    mov eax, SYS_mmap
    xor edi, edi
    mov esi, KFD_DOORBELL_SLICE
    mov edx, PROT_RW
    mov r10d, MAP_SHARED
    mov r8d, [kfd_fd]
    call gfx_sys
    cmp rax, -4095
    jae .failed
    mov [doorbell_base], rax
    mov dword [doorbell_live], 1
    test rax, rax
    jz .bad_doorbell
    test eax, KFD_PAGE_SIZE - 1
    jnz .bad_doorbell
    add rax, rbx
    mov [gfx_doorbell], rax
    mov dword [gfx_state], IDLE
    xor eax, eax
    pop rbx
    ret
.stale:
    mov rax, -ESTALE
    jmp .failed
.poison:
    mov dword [gfx_state], POISONED
    jmp .failed
.version:
    mov rax, -EPROTONOSUPPORT
    jmp .failed
.bad_doorbell:
    mov rax, -EIO
.failed:
    mov edx, KFD_STAGE_INIT
    call operation_error
    cmp dword [gfx_state], POISONED
    je .out
    mov rbx, rax
    call release_session
    mov rax, rbx
.out:
    pop rbx
    ret

kfd_alloc:
    mov eax, IDLE
    mov ecx, EXCLUSIVE
    lock cmpxchg [gfx_state], ecx
    je .owned
    mov edx, KFD_STAGE_ALLOC
    jmp busy
.owned:
    push rbx
    push r12
    push r13
    mov rbx, rdx
    mov r12, [bo_end]
    test rdi, rdi
    jz .invalid
    test rbx, rbx
    jz .invalid
    mov edx, esi
    mov esi, GTT_BO
    cmp edx, KFD_GTT
    je .allocate
    mov esi, EXEC_BO
    cmp edx, KFD_GTT | KFD_EXEC
    je .allocate
    mov esi, VRAM_BO | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC
    cmp edx, KFD_VRAM
    jne .invalid
.allocate:
    call acquire_bo
    test rax, rax
    js .failed
    mov [rbx + kfd_buffer.va], rdx
    mov [rbx + kfd_buffer.cpu], rdx
    mov rcx, [r12 + bo.requested]
    mov [rbx + kfd_buffer.size], rcx
.idle:
    mov dword [gfx_state], IDLE
.out:
    pop r13
    pop r12
    pop rbx
    ret
.invalid:
    mov rax, -EINVAL
.failed:
    mov edx, KFD_STAGE_ALLOC
    call operation_error
    cmp dword [gfx_state], POISONED
    je .out
    mov r13, rax
    mov rdi, r12
    call release_to
    test rax, rax
    js .cleanup_failure
    mov rax, r13
    jmp .idle
.cleanup_failure:
    call quarantine
    mov rax, r13
    jmp .out

; The remapped page is a private journal entry, acquired once before any
; caller BO. Share kfd_alloc's stack frame and rollback to the saved mark.
gfx_hdp_init:
    mov eax, IDLE
    mov ecx, EXCLUSIVE
    lock cmpxchg [gfx_state], ecx
    je .owned
    mov edx, KFD_STAGE_ALLOC
    jmp busy
.owned:
    push rbx
    push r12
    push r13
    mov r12, [bo_end]
    lea rax, [hdp_slot]
    cmp r12, rax
    jne kfd_alloc.invalid
    mov eax, [gfx_info + gfx_device.gpu_id]
    dec eax
    cmp eax, 65534
    ja kfd_alloc.invalid
    mov edi, KFD_PAGE_SIZE
    mov esi, HDP_BO
    xor edx, edx
    call acquire_bo
    test rax, rax
    js kfd_alloc.failed
    mov [gfx_hdp], rdx
    jmp kfd_alloc.idle

; IDLE excludes any outstanding submission. Hold the claim through the
; posted-write drain so neither the remap nor the guard can be released.
gfx_hdp_flush:
    mov eax, IDLE
    mov ecx, EXCLUSIVE
    lock cmpxchg [gfx_state], ecx
    je .owned
    mov edx, KFD_STAGE_SUBMIT
    jmp busy
.owned:
    push rbx
    mov rbx, rdi
    mov esi, 4
    mov edx, KFD_VRAM
    call gfx_data_owned
    test rax, rax
    js .out
    mov rax, -EINVAL
    mov rcx, [gfx_hdp]
    test rcx, rcx
    jz .out
    cmp rcx, [hdp_slot + bo.va]
    jne .out
    cmp dword [hdp_slot + bo.phase], CPU_MAPPED
    jne .out
    ; Flush WC stores, trigger HDP flush/invalidate, then drain the posted
    ; PCIe write via a passive same-device guard read, never MMIO readback.
    sfence
    mov dword [rcx + KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL], 0
    mfence
    mov eax, [rbx]
    mfence
    xor eax, eax
.out:
    mov dword [gfx_state], IDLE
    pop rbx
    ret

; Called under the queue's exclusive claim. Scan only caller allocations,
; not queue storage. A copied descriptor is fine; modified fields are not.
gfx_image_owned:
    test rdi, rdi
    jz not_owned
    mov rdx, [rdi + kfd_buffer.va]
    cmp rdx, [rdi + kfd_buffer.cpu]
    jne not_owned
    mov rcx, [bo_end]
    lea r8, [user_bos]
.next:
    cmp rcx, r8
    jbe not_owned
    sub rcx, bo_size
    cmp rdx, [rcx + bo.va]
    jne .next
    cmp dword [rcx + bo.api_flags], KFD_GTT | KFD_EXEC
    jne not_owned
    mov rax, [rdi + kfd_buffer.size]
    cmp rax, [rcx + bo.requested]
    jne not_owned
    jmp check_live

; N3 accepts either non-executable data domain. Only this entry point can
; use the wildcard; domain-specific callers must name exactly one domain.
gfx_output_owned:
    xor edx, edx
    jmp data_span

gfx_data_owned:
    cmp edx, KFD_GTT
    je data_span
    cmp edx, KFD_VRAM
    jne not_owned
data_span:
    test rdi, rdi
    jz not_owned
    test rsi, rsi
    jz not_owned
    mov rcx, [bo_end]
    lea r8, [user_bos]
.next:
    cmp rcx, r8
    jbe not_owned
    sub rcx, bo_size
    cmp dword [rcx + bo.api_flags], 0
    je not_owned                 ; private HDP slot, below all caller BOs
    test dword [rcx + bo.api_flags], KFD_EXEC
    jnz .next
    test edx, edx
    jz .span
    cmp edx, [rcx + bo.api_flags]
    jne .next
.span:
    ; Subtract from the requested extent; never form a wrapping end VA.
    mov rax, rdi
    sub rax, [rcx + bo.va]
    jc .next
    mov r9, [rcx + bo.requested]
    sub r9, rax
    jc .next
    cmp rsi, r9
    ja .next
check_live:
    cmp dword [rcx + bo.phase], GPU_MAPPED
    jne not_owned
    cmp dword [gfx_state], POISONED
    je not_owned
    xor eax, eax
    ret
not_owned:
    mov rax, -EINVAL
    ret

kfd_close:
    mov eax, [gfx_state]
    test eax, eax
    jz .out
    cmp eax, POISONED
    je .poisoned
    cmp eax, SUBMITTED
    je .drain
    cmp eax, RECORDING
    ja .busy
.claim:
    mov ecx, EXCLUSIVE
    lock cmpxchg [gfx_state], ecx
    je release_session
.busy:
    mov edx, KFD_STAGE_CLOSE
    jmp busy
.drain:
    sub rsp, 8
    mov rdi, [gfx_seq]
    call kfd_wait
    add rsp, 8
    test rax, rax
    js .out                 ; wait owns the failure stage and poison state
    mov eax, IDLE
    jmp .claim
.poisoned:
    mov rax, -EIO
.out:
    ret

; One path for partial initialization and normal close. Queue destruction
; precedes *any* resource release; a missing completion never comes here.
release_session:
    push rbx
    cmp dword [queue_live], 0
    je .doorbell
    clear_args KFD_DESTROY_ARGS_SIZE
    mov eax, [gfx_queue_id]
    mov [rdx + KFD_DESTROY_QUEUE_ID], eax
    kfd_ioctl AMDKFD_IOC_DESTROY_QUEUE
    test rax, rax
    js .failed
    mov dword [queue_live], 0
.doorbell:
    cmp dword [doorbell_live], 0
    je .buffers
    mov eax, SYS_munmap
    mov rdi, [doorbell_base]
    mov esi, KFD_DOORBELL_SLICE
    call gfx_sys
    test rax, rax
    js .failed
    mov dword [doorbell_live], 0
.buffers:
    lea rdi, [session_ptrs]
    mov ecx, (session_end - session_ptrs) / 8
    xor eax, eax
    rep stosq
    lea rdi, [bos]
    call release_to
    test rax, rax
    js .failed
    mov edi, [kfd_fd]
    test edi, edi
    js .render
    mov dword [kfd_fd], -1
    mov eax, SYS_close
    call gfx_sys
.render:
    ; Before binding, close the independent candidate even if KFD close
    ; failed. Linux releases the fd on close error; never retry either.
    cmp dword [bound_gpu_id], 0
    jne .closed
    mov edi, [gfx_render_fd]
    test edi, edi
    js .closed
    mov rbx, rax
    mov dword [gfx_render_fd], -1
    mov eax, SYS_close
    call gfx_sys
    test rbx, rbx
    cmovs rax, rbx
.closed:
    test rax, rax
    js .failed
    mov dword [gfx_state], CLOSED
    pop rbx
    ret
.failed:
    pop rbx
    jmp quarantine

section .note.GNU-stack noalloc noexec nowrite progbits

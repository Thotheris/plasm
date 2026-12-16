%ifndef GFX1030_KFD_INC
%define GFX1030_KFD_INC

; Linux x86-64 SysV, signed RAX = 0 or -errno. See kfd.h for lifetimes.
struc kfd_buffer
    .va:        resq 1
    .size:      resq 1
    .cpu:       resq 1
endstruc

struc kfd_launch
    .image:      resq 1   ; const kfd_buffer *, owned GTT | EXEC allocation
    .blob_bytes: resq 1   ; exact extent excluding zero guard
    .groups_x:   resd 1
    .local_x:    resd 1
    .kernarg:    resq 1   ; const void *, copied by emit
endstruc

KFD_GTT          equ 1
KFD_VRAM         equ 2
KFD_EXEC         equ 4
KFD_CODE_OFFSET  equ 256
KFD_CODE_GUARD   equ 4096
KFD_KERNARG_SIZE equ 64

KFD_STAGE_NONE   equ 0
KFD_STAGE_INIT   equ 1
KFD_STAGE_ALLOC  equ 2
KFD_STAGE_BEGIN  equ 3
KFD_STAGE_EMIT   equ 4
KFD_STAGE_SUBMIT equ 5
KFD_STAGE_WAIT   equ 6
KFD_STAGE_CLOSE  equ 7

%ifdef KFD_IMPLEMENTATION
; Private discovery result and session state shared by the runtime.
struc gfx_device
    .gpu_id:         resd 1
    .drm_minor:      resd 1
    .cwsr_size:      resd 1
    .ctl_stack_size: resd 1
    .debug_size:     resd 1
    .cwsr_total:     resd 1
endstruc

CLOSED        equ 0
IDLE          equ 1
RECORDING     equ 2
SUBMITTED     equ 3
POISONED      equ 4
EXCLUSIVE     equ 5

%ifdef N4
RING_BYTES    equ 16 * 1024      ; force physical wrap in the VRAM diagnostic
%else
RING_BYTES    equ 512 * 1024
%endif
RING_DW       equ RING_BYTES / 4
RING_MASK     equ RING_DW - 1
MAX_LAUNCHES  equ 512
ARG_BYTES     equ MAX_LAUNCHES * KFD_KERNARG_SIZE
SYNC_OFFSET   equ 64             ; dispatch ticket, separate from fence at +0
%else
extern kfd_init            ; rdi = BDF string or NULL
extern kfd_alloc           ; rdi = bytes, esi = flags, rdx = kfd_buffer *out
extern kfd_begin           ; edi = exact launch count (0 for fence only)
extern kfd_emit            ; rdi = const kfd_launch *
extern kfd_submit          ; rdi = uint64_t *fence
extern kfd_wait            ; rdi = fence value
extern kfd_close           ; void
extern kfd_error_stage     ; uint32_t
extern kfd_cleanup_stage   ; uint32_t
extern kfd_cleanup_errno   ; int64_t
%endif

%endif

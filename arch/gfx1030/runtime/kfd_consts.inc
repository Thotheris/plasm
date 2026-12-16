%ifndef GFX1030_KFD_CONSTS_INC
%define GFX1030_KFD_CONSTS_INC

; Linux v7.3 (c03c1a14507dfaf8b856c2608f9ac216021fc222), x86-64
; include/uapi/linux/kfd_ioctl.h, installed linux/kfd_ioctl.h SHA256
; db48398039c14702df2b51b2461d80d36f7160479d45700b7e826051b1d2a997
; tests/queue/uapi.c checks these against the compiled header, including
; the size and direction bits in each request. Offsets and sizes are bytes.
KFD_IOCTL_MAJOR_VERSION equ 1
KFD_IOCTL_MINOR_VERSION equ 23

AMDKFD_IOC_GET_VERSION           equ 0x80084b01
AMDKFD_IOC_CREATE_QUEUE          equ 0xc0604b02
AMDKFD_IOC_DESTROY_QUEUE         equ 0xc0084b03
AMDKFD_IOC_ACQUIRE_VM            equ 0x40084b15
AMDKFD_IOC_ALLOC_MEMORY_OF_GPU   equ 0xc0284b16
AMDKFD_IOC_FREE_MEMORY_OF_GPU    equ 0x40084b17
AMDKFD_IOC_MAP_MEMORY_TO_GPU     equ 0xc0184b18
AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU equ 0xc0184b19

KFD_IOC_QUEUE_TYPE_COMPUTE equ 0
KFD_MAX_QUEUE_PERCENTAGE   equ 100
KFD_MAX_QUEUE_PRIORITY     equ 15
KFD_MIN_QUEUE_RING_SIZE    equ 1024

KFD_IOC_ALLOC_MEM_FLAGS_VRAM          equ 1 << 0
KFD_IOC_ALLOC_MEM_FLAGS_GTT           equ 1 << 1
KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP    equ 1 << 4
KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE      equ 1 << 31
KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE    equ 1 << 30
KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC        equ 1 << 29
KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE equ 1 << 28
KFD_IOC_ALLOC_MEM_FLAGS_COHERENT      equ 1 << 26

KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL equ 0

KFD_VERSION_MAJOR_VERSION equ 0
KFD_VERSION_MINOR_VERSION equ 4
KFD_VERSION_ARGS_SIZE     equ 8

KFD_CREATE_RING_BASE_ADDRESS        equ 0
KFD_CREATE_WRITE_POINTER_ADDRESS    equ 8
KFD_CREATE_READ_POINTER_ADDRESS     equ 16
KFD_CREATE_DOORBELL_OFFSET          equ 24
KFD_CREATE_RING_SIZE                equ 32
KFD_CREATE_GPU_ID                   equ 36
KFD_CREATE_QUEUE_TYPE               equ 40
KFD_CREATE_QUEUE_PERCENTAGE         equ 44
KFD_CREATE_QUEUE_PRIORITY           equ 48
KFD_CREATE_QUEUE_ID                 equ 52
KFD_CREATE_EOP_BUFFER_ADDRESS       equ 56
KFD_CREATE_EOP_BUFFER_SIZE          equ 64
KFD_CREATE_CTX_SAVE_RESTORE_ADDRESS equ 72
KFD_CREATE_CTX_SAVE_RESTORE_SIZE    equ 80
KFD_CREATE_CTL_STACK_SIZE           equ 84
KFD_CREATE_SDMA_ENGINE_ID           equ 88
KFD_CREATE_METADATA_RING_SIZE       equ 92
KFD_CREATE_ARGS_SIZE                equ 96

KFD_DESTROY_QUEUE_ID  equ 0
KFD_DESTROY_PAD       equ 4
KFD_DESTROY_ARGS_SIZE equ 8

KFD_ACQUIRE_DRM_FD    equ 0
KFD_ACQUIRE_GPU_ID    equ 4
KFD_ACQUIRE_ARGS_SIZE equ 8

KFD_ALLOC_VA_ADDR     equ 0
KFD_ALLOC_SIZE        equ 8
KFD_ALLOC_HANDLE      equ 16
KFD_ALLOC_MMAP_OFFSET equ 24
KFD_ALLOC_GPU_ID      equ 32
KFD_ALLOC_FLAGS       equ 36
KFD_ALLOC_ARGS_SIZE   equ 40

KFD_FREE_HANDLE    equ 0
KFD_FREE_ARGS_SIZE equ 8

KFD_MAP_HANDLE               equ 0
KFD_MAP_DEVICE_IDS_ARRAY_PTR equ 8
KFD_MAP_N_DEVICES            equ 16
KFD_MAP_N_SUCCESS            equ 20
KFD_MAP_ARGS_SIZE            equ 24

KFD_UNMAP_HANDLE               equ 0
KFD_UNMAP_DEVICE_IDS_ARRAY_PTR equ 8
KFD_UNMAP_N_DEVICES            equ 16
KFD_UNMAP_N_SUCCESS            equ 20
KFD_UNMAP_ARGS_SIZE            equ 24

; kfd_context_save_area_header: four wave_state dwords precede debug info.
KFD_CWSR_DEBUG_OFFSET equ 16
KFD_CWSR_DEBUG_SIZE   equ 20

; drivers/gpu/drm/amd/amdkfd at the same revision, gfx version 100300:
; kfd_queue.c sets 4096 for >=80000 except Tonga, validates the minimum
; and looks up a page-rounded BO. kfd_mqd_manager_v10.c programs EOP
; control min(10, ffs(bytes / 16)) = 9 for this one-page buffer.
KFD_PAGE_SIZE equ 4096
KFD_EOP_SIZE  equ 4096

; kfd_device.c: 8-byte doorbells. kfd_doorbell.c (non-MES) rounds
; 8 * KFD_MAX_NUM_OF_QUEUES_PER_PROCESS up to PAGE_SIZE and requires
; exactly that mmap length. kfd_chardev.c folds the within-slice byte
; offset into CREATE_QUEUE's mmap token: split at bit 13, not bit 12.
KFD_DOORBELL_SLICE equ 8 * 1024

; amdkfd/kfd_priv.h:59-81 at the pinned revision (not UAPI).
; GPU ID starts at bit 46 of the returned mmap byte offset.
KFD_MMAP_GPU_ID_SHIFT equ 46

%endif

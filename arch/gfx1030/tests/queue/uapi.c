// Offline x86-64 Linux UAPI oracle. No ioctl or device discovery.
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

#include <linux/kfd_ioctl.h>

_Static_assert(sizeof(void *) == 8 && sizeof(long) == 8, "requires LP64");
_Static_assert(KFD_IOCTL_MAJOR_VERSION == 1 && KFD_IOCTL_MINOR_VERSION == 23,
               "requires Linux v7.3 KFD UAPI 1.23");

static int failed;

static void compare(const char *name, uint64_t assembled, uint64_t expected) {
    if (assembled != expected) {
        fprintf(stderr, "%s: NASM %#" PRIx64 ", expected %#" PRIx64 "\n",
                name, assembled, expected);
        failed = 1;
    }
}

#define CHECK(name, expected) do {                         \
    extern const uint64_t probe_##name;                    \
    compare(#name, probe_##name, (expected));              \
} while (0)

// Keep the unexpanded identifier for the NASM symbol. Allocation flags
// (including the header's signed bit 31) occupy a __u32, not a long.
#define HEADER(name) do {                                  \
    extern const uint64_t probe_##name;                    \
    compare(#name, probe_##name, (uint32_t)(name));        \
} while (0)

#define FIELD(name, type, member, width) do {                              \
    _Static_assert(sizeof(((struct type *)0)->member) == (width),          \
                   #type "." #member " width");                           \
    CHECK(name, offsetof(struct type, member));                            \
} while (0)

int main(void) {
    HEADER(KFD_IOCTL_MAJOR_VERSION);
    HEADER(KFD_IOCTL_MINOR_VERSION);
    HEADER(AMDKFD_IOC_GET_VERSION);
    HEADER(AMDKFD_IOC_CREATE_QUEUE);
    HEADER(AMDKFD_IOC_DESTROY_QUEUE);
    HEADER(AMDKFD_IOC_ACQUIRE_VM);
    HEADER(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU);
    HEADER(AMDKFD_IOC_FREE_MEMORY_OF_GPU);
    HEADER(AMDKFD_IOC_MAP_MEMORY_TO_GPU);
    HEADER(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU);
    HEADER(KFD_IOC_QUEUE_TYPE_COMPUTE);
    HEADER(KFD_MAX_QUEUE_PERCENTAGE);
    HEADER(KFD_MAX_QUEUE_PRIORITY);
    HEADER(KFD_MIN_QUEUE_RING_SIZE);
    HEADER(KFD_IOC_ALLOC_MEM_FLAGS_VRAM);
    HEADER(KFD_IOC_ALLOC_MEM_FLAGS_GTT);
    HEADER(KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP);
    HEADER(KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE);
    HEADER(KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE);
    HEADER(KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC);
    HEADER(KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE);
    HEADER(KFD_IOC_ALLOC_MEM_FLAGS_COHERENT);
    HEADER(KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL);

    CHECK(KFD_VERSION_ARGS_SIZE, sizeof(struct kfd_ioctl_get_version_args));
    FIELD(KFD_VERSION_MAJOR_VERSION, kfd_ioctl_get_version_args, major_version, 4);
    FIELD(KFD_VERSION_MINOR_VERSION, kfd_ioctl_get_version_args, minor_version, 4);

    CHECK(KFD_CREATE_ARGS_SIZE, sizeof(struct kfd_ioctl_create_queue_args));
    FIELD(KFD_CREATE_RING_BASE_ADDRESS, kfd_ioctl_create_queue_args, ring_base_address, 8);
    FIELD(KFD_CREATE_WRITE_POINTER_ADDRESS, kfd_ioctl_create_queue_args, write_pointer_address, 8);
    FIELD(KFD_CREATE_READ_POINTER_ADDRESS, kfd_ioctl_create_queue_args, read_pointer_address, 8);
    FIELD(KFD_CREATE_DOORBELL_OFFSET, kfd_ioctl_create_queue_args, doorbell_offset, 8);
    FIELD(KFD_CREATE_RING_SIZE, kfd_ioctl_create_queue_args, ring_size, 4);
    FIELD(KFD_CREATE_GPU_ID, kfd_ioctl_create_queue_args, gpu_id, 4);
    FIELD(KFD_CREATE_QUEUE_TYPE, kfd_ioctl_create_queue_args, queue_type, 4);
    FIELD(KFD_CREATE_QUEUE_PERCENTAGE, kfd_ioctl_create_queue_args, queue_percentage, 4);
    FIELD(KFD_CREATE_QUEUE_PRIORITY, kfd_ioctl_create_queue_args, queue_priority, 4);
    FIELD(KFD_CREATE_QUEUE_ID, kfd_ioctl_create_queue_args, queue_id, 4);
    FIELD(KFD_CREATE_EOP_BUFFER_ADDRESS, kfd_ioctl_create_queue_args, eop_buffer_address, 8);
    FIELD(KFD_CREATE_EOP_BUFFER_SIZE, kfd_ioctl_create_queue_args, eop_buffer_size, 8);
    FIELD(KFD_CREATE_CTX_SAVE_RESTORE_ADDRESS, kfd_ioctl_create_queue_args, ctx_save_restore_address, 8);
    FIELD(KFD_CREATE_CTX_SAVE_RESTORE_SIZE, kfd_ioctl_create_queue_args, ctx_save_restore_size, 4);
    FIELD(KFD_CREATE_CTL_STACK_SIZE, kfd_ioctl_create_queue_args, ctl_stack_size, 4);
    FIELD(KFD_CREATE_SDMA_ENGINE_ID, kfd_ioctl_create_queue_args, sdma_engine_id, 4);
    FIELD(KFD_CREATE_METADATA_RING_SIZE, kfd_ioctl_create_queue_args, metadata_ring_size, 4);

    CHECK(KFD_DESTROY_ARGS_SIZE, sizeof(struct kfd_ioctl_destroy_queue_args));
    FIELD(KFD_DESTROY_QUEUE_ID, kfd_ioctl_destroy_queue_args, queue_id, 4);
    FIELD(KFD_DESTROY_PAD, kfd_ioctl_destroy_queue_args, pad, 4);

    CHECK(KFD_ACQUIRE_ARGS_SIZE, sizeof(struct kfd_ioctl_acquire_vm_args));
    FIELD(KFD_ACQUIRE_DRM_FD, kfd_ioctl_acquire_vm_args, drm_fd, 4);
    FIELD(KFD_ACQUIRE_GPU_ID, kfd_ioctl_acquire_vm_args, gpu_id, 4);

    CHECK(KFD_ALLOC_ARGS_SIZE, sizeof(struct kfd_ioctl_alloc_memory_of_gpu_args));
    FIELD(KFD_ALLOC_VA_ADDR, kfd_ioctl_alloc_memory_of_gpu_args, va_addr, 8);
    FIELD(KFD_ALLOC_SIZE, kfd_ioctl_alloc_memory_of_gpu_args, size, 8);
    FIELD(KFD_ALLOC_HANDLE, kfd_ioctl_alloc_memory_of_gpu_args, handle, 8);
    FIELD(KFD_ALLOC_MMAP_OFFSET, kfd_ioctl_alloc_memory_of_gpu_args, mmap_offset, 8);
    FIELD(KFD_ALLOC_GPU_ID, kfd_ioctl_alloc_memory_of_gpu_args, gpu_id, 4);
    FIELD(KFD_ALLOC_FLAGS, kfd_ioctl_alloc_memory_of_gpu_args, flags, 4);

    CHECK(KFD_FREE_ARGS_SIZE, sizeof(struct kfd_ioctl_free_memory_of_gpu_args));
    FIELD(KFD_FREE_HANDLE, kfd_ioctl_free_memory_of_gpu_args, handle, 8);

    CHECK(KFD_MAP_ARGS_SIZE, sizeof(struct kfd_ioctl_map_memory_to_gpu_args));
    FIELD(KFD_MAP_HANDLE, kfd_ioctl_map_memory_to_gpu_args, handle, 8);
    FIELD(KFD_MAP_DEVICE_IDS_ARRAY_PTR, kfd_ioctl_map_memory_to_gpu_args, device_ids_array_ptr, 8);
    FIELD(KFD_MAP_N_DEVICES, kfd_ioctl_map_memory_to_gpu_args, n_devices, 4);
    FIELD(KFD_MAP_N_SUCCESS, kfd_ioctl_map_memory_to_gpu_args, n_success, 4);

    CHECK(KFD_UNMAP_ARGS_SIZE, sizeof(struct kfd_ioctl_unmap_memory_from_gpu_args));
    FIELD(KFD_UNMAP_HANDLE, kfd_ioctl_unmap_memory_from_gpu_args, handle, 8);
    FIELD(KFD_UNMAP_DEVICE_IDS_ARRAY_PTR, kfd_ioctl_unmap_memory_from_gpu_args, device_ids_array_ptr, 8);
    FIELD(KFD_UNMAP_N_DEVICES, kfd_ioctl_unmap_memory_from_gpu_args, n_devices, 4);
    FIELD(KFD_UNMAP_N_SUCCESS, kfd_ioctl_unmap_memory_from_gpu_args, n_success, 4);

    FIELD(KFD_CWSR_DEBUG_OFFSET, kfd_context_save_area_header, debug_offset, 4);
    FIELD(KFD_CWSR_DEBUG_SIZE, kfd_context_save_area_header, debug_size, 4);

    CHECK(KFD_PAGE_SIZE, 4096);
    CHECK(KFD_PAGE_SIZE, sysconf(_SC_PAGESIZE));
    CHECK(KFD_EOP_SIZE, 4096);
    CHECK(KFD_DOORBELL_SLICE, 8192);
    return failed;
}

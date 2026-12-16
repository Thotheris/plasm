// Link the production lifecycle and queue with sys.asm here, never runtime/sys.asm.
#include "runtime/kfd.h"
#include "device.h"
#include "golden.h"
#include <linux/kfd_ioctl.h>

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern int fence_main(int, char **);
extern int smoke_main(int, char **);
extern const struct kfd_buffer smoke_image, smoke_output;
extern const unsigned char gfx_index_blob[], gfx_index_end[];
extern uint32_t gfx_state;
extern uint64_t gfx_ring, gfx_wptr, gfx_rptr, gfx_doorbell, gfx_signal, gfx_args;
extern uint64_t gfx_seq, gfx_tail, gfx_eop, gfx_cwsr;
extern int64_t gfx_image_owned(const struct kfd_buffer *);
extern int64_t gfx_output_owned(uint64_t, uint64_t);

enum {
    DRM = 73, KFD = 91, GPU = 0x8acd, QUEUE = 39,
    PAGE = 4096,
#ifdef N4
    RING = 16 * 1024, ARENA_BYTES = 8 * 1024 * 1024,
#else
    RING = 512 * 1024, ARENA_BYTES = 4 * 1024 * 1024,
#endif
    CUS = 6, STACK = PAGE, CTX = CUS * 0x55000 + STACK,
    DEBUG_BYTES = CUS * 32 * 32, CTX_TOTAL = (CTX + DEBUG_BYTES + PAGE - 1) & -PAGE,
    SLICE = 8192, BELL = SLICE - 8, INTERNAL = 6,
};
// Linux v7.3 kfd_priv.h: DOORBELL = 3 in [63:62], GPU ID in [61:46].
static const uint64_t slice_offset = UINT64_C(0xe2b3400000000000);
static const char bdf[] = "0001:04:00.0";
static const uint32_t common = KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                               KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
static const uint32_t gtt = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
static const uint32_t vram = KFD_IOC_ALLOC_MEM_FLAGS_VRAM;
static const uint32_t exec = KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
static const uint32_t visible = KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;

// The only mapped addresses are ordinary test memory. Track the reservation
// independently of its replacement by a render mapping and the GPU binding.
static _Alignas(PAGE) unsigned char arena[ARENA_BYTES];
static _Alignas(PAGE) unsigned char bells[SLICE];
struct bo {
    uint64_t va, bytes, handle, offset;
    uint32_t flags;
    bool cpu, gpu;
};
enum fault {
    NORMAL, BAD_MAJOR, OLD_MINOR, NULL_VA, UNALIGNED_VA, CROSS_LIMIT,
    BAD_OFFSET, BAD_BELL, PARTIAL_MAP, SHORT_MAP, EXCESS_MAP, SHORT_UNMAP,
    OTHER_GPU, OTHER_MINOR, DISCOVERY_CLOSE,
    COPY_ALLOC, COPY_MAP, COPY_MAP_COUNT, COPY_CREATE, COPY_DESTROY, COPY_UNMAP,
#ifdef N4
    VR_MAP, VR_PLACEMENT, VR_RANGE, VR_DIRECT, VR_COPY, VR_GUARD, VR_TICKET,
    VR_TIMEOUT, VR_WRAP, VR_TEARDOWN, VR_HDP_MAP, VR_HDP_TOKEN,
#endif
};

// Linux keeps the PDD's struct file reference across KFD closes. The fd
// number is reusable; a fresh open of DRM always gets a new file identity.
static struct {
    unsigned opens, closes, file, bound;
} process;

static struct driver {
    enum fault fault;
    unsigned acquire, release, fail_acquire, fail_release, clocks;
    bool kfd, version, vm, queue, doorbell, stopped;
    struct bo bos[12];
    unsigned count;
    uint64_t used;
    struct kfd_ioctl_create_queue_args created;
} dev;

static enum { NO_CLIENT, FENCE_CLIENT, SMOKE_CLIENT, VRAM_CLIENT } client;

#ifdef N4
extern struct kfd_buffer vram_image, vram_weights, vram_arena, vram_copy;
extern uint64_t gfx_hdp;
enum { VR_USER = INTERNAL + 1 };
static const uint32_t hdp_flags = KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP |
                                  KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                                  KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
static const uint64_t hdp_token = (uint64_t)GPU << 46;

static bool prepublication_fault(void) {
    return dev.fault == VR_MAP || dev.fault == VR_PLACEMENT || dev.fault == VR_RANGE ||
           dev.fault == VR_HDP_MAP || dev.fault == VR_HDP_TOKEN;
}

static void check_hdp_teardown(void);
#endif

static bool acquiring(void) {
    assert(!dev.stopped);
    return ++dev.acquire != dev.fail_acquire;
}

static bool releasing(void) {
    assert(!dev.stopped);
    dev.stopped = ++dev.release == dev.fail_release;
    return !dev.stopped;
}

// Simulate copy_to_user failing after the driver's side effects. No
// subsequent syscall may touch the resources with indeterminate ownership.
static bool copy_failed(enum fault fault) {
    if (dev.fault != fault) return false;
    dev.stopped = true;
    return true;
}

int64_t gfx_discover(const char *selector, struct gfx_device *out, int64_t retained_fd) {
    assert(selector && !strcmp(selector, bdf));
    assert(retained_fd == (process.bound ? DRM : -1));
    assert(process.file == process.bound);
    if (!acquiring()) return -ENOSPC;
    if (dev.fault == DISCOVERY_CLOSE) {
        kfd_cleanup_stage = KFD_STAGE_CLOSE;
        kfd_cleanup_errno = -EIO;
        dev.stopped = true;
        return -ENODEV;
    }
    if (retained_fd == -1) process.file = ++process.opens;
    *out = (struct gfx_device){
        .gpu_id = GPU + (dev.fault == OTHER_GPU),
        .drm_minor = 137 + (dev.fault == OTHER_MINOR),
        .cwsr_size = CTX,
        .ctl_stack_size = STACK,
        .debug_size = DEBUG_BYTES,
        .cwsr_total = CTX_TOTAL,
    };
    return DRM;
}

static struct bo *top(void) {
    assert(dev.count);
    return &dev.bos[dev.count - 1];
}

static void check_bo(uint64_t va, uint64_t bytes, uint32_t flags) {
    for (unsigned i = 0; i < dev.count; i++) {
        const struct bo *bo = &dev.bos[i];
        if (bo->va != va) continue;
        assert(bo->gpu && bo->handle && bo->bytes == bytes);
        assert(bo->flags == (common | flags));
        return;
    }
    assert(!"not a live BO base");
}

static long map_memory(uint64_t addr, uint64_t bytes, int prot, int flags, int fd, uint64_t off) {
    assert(dev.vm && bytes && bytes % PAGE == 0);
    if (flags & MAP_ANONYMOUS) {
        assert(!addr && prot == PROT_NONE && (flags & MAP_PRIVATE) && fd == -1 && !off);
        assert(dev.count < sizeof dev.bos / sizeof dev.bos[0]);
        assert(bytes <= sizeof arena - dev.used);
        if (!acquiring()) return -ENOSPC;
        uint64_t va = (uintptr_t)&arena[dev.used];
        // Require clients to initialize user allocations, including the code guard.
        bool poison = client == SMOKE_CLIENT || client == VRAM_CLIENT;
        memset((void *)va, poison && dev.count >= INTERNAL ? 0xcc : 0, bytes);
        if (dev.fault == NULL_VA) va = 0;
        if (dev.fault == UNALIGNED_VA) va++;
        if (dev.fault == CROSS_LIMIT) va = (UINT64_C(1) << 47) - bytes + PAGE;
        dev.bos[dev.count++] = (struct bo){.va = va, .bytes = bytes};
        dev.used += bytes;
        return va;
    }
    assert(prot == (PROT_READ | PROT_WRITE));
#ifdef N4
    if (client == VRAM_CLIENT && dev.count == VR_USER && top()->flags == hdp_flags) {
        struct bo *bo = top();
        assert(fd == KFD && flags == (MAP_SHARED | MAP_FIXED) && dev.queue && dev.doorbell);
        assert(bo->handle && !bo->cpu && !bo->gpu && bo->va == addr && bytes == PAGE);
        assert(off == hdp_token && off == bo->offset && dev.fault != VR_HDP_TOKEN);
        if (!acquiring() || dev.fault == VR_HDP_MAP) return -ENOMEM;
        bo->cpu = true;
        return addr;
    }
#endif
    if (fd == KFD) {
        assert(dev.queue && !dev.doorbell && !addr && flags == MAP_SHARED);
        assert(off >> 62 == 3 && ((off >> 46) & UINT16_MAX) == GPU);
        assert(!(off & ((UINT64_C(1) << 46) - 1)) && bytes == SLICE && dev.fault != BAD_BELL);
        if (!acquiring()) return -ENOSPC;
        memset(bells, 0xa5, sizeof bells);
        dev.doorbell = true;
        return (long)bells;
    }
    struct bo *bo = top();
    assert(fd == DRM && flags == (MAP_SHARED | MAP_FIXED));
    assert(bo->handle && !bo->cpu && !bo->gpu && bo->offset == off && off % PAGE == 0);
    assert(bo->va == addr && bo->bytes == bytes);
    if (!acquiring()) return -ENOSPC;
#ifdef N4
    if (dev.fault == VR_MAP && bo->flags == (common | vram | visible)) return -ENOMEM;
    if (dev.fault == VR_RANGE && dev.count == VR_USER + 4) {
        // Corrupt only the GPU descriptor, not the mapping or allocation ledger.
        // The first 256-byte read would straddle two adjacent PUBLIC VRAM BOs.
        vram_weights.va += vram_weights.size - PAGE - 256 + 4;
    }
#endif
    bo->cpu = true;
    return addr;
}

static long create_queue(struct kfd_ioctl_create_queue_args *q) {
    assert(!dev.queue && dev.count == INTERNAL && q->gpu_id == GPU);
    assert(q->queue_type == KFD_IOC_QUEUE_TYPE_COMPUTE);
    assert(q->queue_percentage == 100 && q->queue_priority <= KFD_MAX_QUEUE_PRIORITY);
    assert(!q->doorbell_offset && !q->queue_id && !q->sdma_engine_id && !q->metadata_ring_size);
    assert(q->ring_size == RING && q->eop_buffer_size == PAGE);
    assert(q->read_pointer_address == q->write_pointer_address + 64);
    assert(q->ctx_save_restore_size == CTX && q->ctl_stack_size == STACK);
    check_bo(q->ring_base_address, RING, gtt | exec);
    check_bo(q->write_pointer_address, PAGE, gtt);
    assert(q->eop_buffer_address == gfx_eop && q->ctx_save_restore_address == gfx_cwsr);
    check_bo(q->eop_buffer_address, PAGE, vram | exec);
    check_bo(q->ctx_save_restore_address, CTX_TOTAL, gtt | exec);
    const struct kfd_context_save_area_header *h = (void *)q->ctx_save_restore_address;
    assert(h->debug_offset == CTX && h->debug_size == DEBUG_BYTES && !h->reserved1);
    if (!acquiring()) return -ENOSPC;
    dev.created = *q;
    dev.created.queue_id = QUEUE;
    dev.created.doorbell_offset = slice_offset + BELL + (dev.fault == BAD_BELL);
    dev.queue = true;
    if (copy_failed(COPY_CREATE)) return -EFAULT;
    *q = dev.created;
    return 0;
}

static long gpu_ioctl(unsigned long op, void *arg) {
    assert(dev.kfd);
    if (op == AMDKFD_IOC_GET_VERSION) {
        struct kfd_ioctl_get_version_args *v = arg;
        assert(!dev.version && !dev.vm);
        if (!acquiring()) return -ENOSPC;
        v->major_version = KFD_IOCTL_MAJOR_VERSION + (dev.fault == BAD_MAJOR);
        v->minor_version = KFD_IOCTL_MINOR_VERSION - (dev.fault == OLD_MINOR);
        dev.version = true;
        return 0;
    }
    if (op == AMDKFD_IOC_ACQUIRE_VM) {
        struct kfd_ioctl_acquire_vm_args *vm = arg;
        assert(dev.version && !dev.vm && vm->drm_fd == DRM && vm->gpu_id == GPU);
        assert(dev.fault != BAD_MAJOR && dev.fault != OLD_MINOR);
        if (!acquiring()) return -ENOSPC;
        assert(process.file);
        if (process.bound && process.bound != process.file) return -EBUSY;
        process.bound = process.file;
        dev.vm = true;
        return 0;
    }
    assert(dev.vm);
    switch (op) {
    case AMDKFD_IOC_ALLOC_MEMORY_OF_GPU: {
        struct kfd_ioctl_alloc_memory_of_gpu_args *a = arg;
        struct bo *bo = top();
        assert(bo->va && bo->va % PAGE == 0 && bo->va + bo->bytes <= (UINT64_C(1) << 47));
        assert(!bo->handle && a->gpu_id == GPU && !a->handle && !a->mmap_offset);
        assert(a->size == bo->bytes && a->va_addr == bo->va);
        if (!acquiring()) return -ENOSPC;
        bo->flags = a->flags;
        bo->handle = UINT64_C(0x1234567800000000) + dev.count;
        bo->offset = UINT64_C(0x32100000000) + dev.used + (dev.fault == BAD_OFFSET);
#ifdef N4
        if (client == VRAM_CLIENT && dev.count == VR_USER) {
            assert(dev.queue && dev.doorbell && !gfx_hdp);
            assert(bo->bytes == PAGE && bo->flags == hdp_flags);
            // An aligned, nonzero token for another GPU must still be rejected.
            bo->offset = hdp_token ^ ((uint64_t)(dev.fault == VR_HDP_TOKEN) << 46);
        } else {
            assert(!(bo->flags & KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP));
        }
#endif
        if (copy_failed(COPY_ALLOC)) return -EFAULT;
        a->handle = bo->handle;
        a->mmap_offset = bo->offset;
        return 0;
    }
    case AMDKFD_IOC_MAP_MEMORY_TO_GPU: {
        struct kfd_ioctl_map_memory_to_gpu_args *m = arg;
        struct bo *bo = top();
        assert(bo->handle && bo->handle == m->handle && !bo->gpu);
#ifdef N4
        assert(bo->flags != hdp_flags);
#endif
        // Private VRAM has only a host VA reservation, regardless of GPU execute permission.
        assert(bo->cpu == ((bo->flags & (vram | visible)) != vram));
        assert(m->n_devices == 1 && !m->n_success && *(uint32_t *)m->device_ids_array_ptr == GPU);
        if (!acquiring()) return -ENOSPC;
        if (dev.fault == SHORT_MAP) return 0;
        bo->gpu = true;
        if (copy_failed(COPY_MAP)) return -EFAULT;
        m->n_success = dev.fault == EXCESS_MAP ? 2 : 1;
        if (copy_failed(COPY_MAP_COUNT)) return -EFAULT;
        if (dev.fault == EXCESS_MAP) dev.stopped = true;
        return dev.fault == PARTIAL_MAP ? -ENOSPC : 0;
    }
    case AMDKFD_IOC_CREATE_QUEUE:
        return create_queue(arg);
    case AMDKFD_IOC_DESTROY_QUEUE: {
        struct kfd_ioctl_destroy_queue_args *q = arg;
        assert(dev.queue && q->queue_id == QUEUE && !q->pad);
#ifdef N4
        if (client == VRAM_CLIENT) check_hdp_teardown();
        if (prepublication_fault()) {
            assert(!gfx_tail && !gfx_seq && !*(uint64_t *)dev.created.write_pointer_address);
            for (unsigned i = BELL; i < SLICE; i++) assert(bells[i] == 0xa5);
        }
#endif
        if (!releasing()) return -EBUSY;
        dev.queue = false;
        return copy_failed(COPY_DESTROY) ? -EFAULT : 0;
    }
    case AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU: {
        struct kfd_ioctl_unmap_memory_from_gpu_args *m = arg;
        struct bo *bo = top();
        assert(!dev.queue || dev.count > INTERNAL);
        assert(bo->gpu && bo->handle == m->handle && dev.doorbell == dev.queue);
        assert(m->n_devices == 1 && !m->n_success && *(uint32_t *)m->device_ids_array_ptr == GPU);
        if (!releasing()) return -EBUSY;
        if (dev.fault == SHORT_UNMAP) {
            dev.stopped = true;
            return 0;
        }
        bo->gpu = false;
        if (copy_failed(COPY_UNMAP)) return -EFAULT;
        m->n_success = 1;
        return 0;
    }
    case AMDKFD_IOC_FREE_MEMORY_OF_GPU: {
        struct kfd_ioctl_free_memory_of_gpu_args *f = arg;
        struct bo *bo = top();
        assert(!bo->gpu && bo->handle && bo->handle == f->handle);
#ifdef N4
        if (bo->flags == hdp_flags) {
            bool rollback = dev.fault == VR_HDP_MAP || dev.fault == VR_HDP_TOKEN;
            assert(dev.count == VR_USER && !gfx_hdp && bo->cpu == !rollback);
            assert(dev.queue == rollback && dev.doorbell == rollback);
        }
#endif
        if (!releasing()) return -EBUSY;
        bo->handle = 0;
        return 0;
    }
    default: assert(!"unexpected KFD ioctl");
    }
}

static uint64_t pair(const uint32_t *dw) {
    return dw[0] | (uint64_t)dw[1] << 32;
}

// Model only the reviewed k_index stream. The fake driver's independent
// allocation ledger bounds every packet-derived address before use.
static bool consume_dispatch(struct stream *s) {
    enum { BLOB = 316, PREFIX = 384, WORDS = 256 };
    const uint64_t image = dev.bos[INTERNAL].va, output = dev.bos[INTERNAL + 1].va;
    check_bo(image, 2 * PAGE, gtt | exec);
    check_bo(output, PAGE, gtt);
    assert(output != gfx_signal);
    assert(smoke_image.va == image && (uintptr_t)smoke_image.cpu == image);
    assert(smoke_output.va == output && (uintptr_t)smoke_output.cpu == output);
    assert(smoke_image.size == BLOB + KFD_CODE_GUARD && smoke_output.size == PAGE);
    assert((uintptr_t)gfx_index_end - (uintptr_t)gfx_index_blob == BLOB);
    assert(!memcmp((void *)image, gfx_index_blob, BLOB));
    unsigned char *guard = (unsigned char *)(image + BLOB);
    for (unsigned i = 0; i < KFD_CODE_GUARD; i++) assert(!guard[i]);

    check_bo(gfx_args, 512 * 64, gtt);
    decode_dispatch(s, image, gfx_args, gfx_signal + 64, 1);
    assert(s->next == s->start + DISPATCH_DW);
    uint32_t *ticket = (uint32_t *)pair(s->start + 3);
    assert(!*ticket);
    *ticket = s->start[5];
    assert(*ticket == s->start[12]); // WAIT_REG_MEM reference

    // USER_DATA_0..1 immediately precede the five-DW DISPATCH_DIRECT.
    const uint32_t *args = (const uint32_t *)pair(s->next - 7);
    uint32_t *payload = (uint32_t *)pair(args + 2);
    assert(payload == (uint32_t *)output + PREFIX);
    for (unsigned i = 0; i < 16; i++) {
        if (i != 2 && i != 3) assert(args[i] == (i == 11 ? 0x1000u : 0));
    }
    for (unsigned i = 0; i < PAGE / 4; i++) assert(((uint32_t *)output)[i] == 0xa5a5a5a5);
    for (unsigned group = 0; group < s->next[-4]; group++) {
        for (unsigned lane = 0; lane < 64; lane++) {
            unsigned i = 64 * group + lane;
            payload[i] = 3 * i + args[11];
        }
    }

    const char *fault = getenv("N3_FIXTURE_SMOKE_FAULT");
    if (!fault) return true;
    if (!strcmp(fault, "first")) payload[0] ^= 1;
    else if (!strcmp(fault, "last")) payload[WORDS - 1] ^= 1;
    else if (!strcmp(fault, "prefix")) payload[-1] ^= 1;
    else if (!strcmp(fault, "suffix")) payload[WORDS] ^= 1;
    else if (!strcmp(fault, "code_guard")) guard[KFD_CODE_GUARD - 1] ^= 1;
    else if (!strcmp(fault, "ticket")) *ticket = 0;
    else if (!strcmp(fault, "timeout")) return false;
    else assert(!"unknown smoke fault");
    return true;
}

// Consume only the published dwords, using the queue created by the driver.
// The completion comes from the packet, never the client's requested value.
static void consume_release(void) {
    const struct kfd_ioctl_create_queue_args *q = &dev.created;
    bool smoke = client == SMOKE_CLIENT;
    unsigned count = FENCE_DW + (smoke ? DISPATCH_DW : 0);
    assert(dev.queue && dev.doorbell && dev.count == INTERNAL + (smoke ? 2u : 0u));
    assert(gfx_tail == count && gfx_doorbell == (uintptr_t)&bells[BELL]);
    assert(*(uint64_t *)q->write_pointer_address == count && !*(uint32_t *)q->read_pointer_address);
    uint64_t bell;
    memcpy(&bell, &bells[BELL], sizeof bell);
    assert(bell == count);
    check_bo(gfx_signal, PAGE, gtt);
    assert(gfx_signal != q->write_pointer_address && !*(uint64_t *)gfx_signal);
    const uint32_t *dw = (const uint32_t *)q->ring_base_address;
    struct stream s = {dw, dw, dw + count};
    bool complete;
    if (smoke) {
        complete = consume_dispatch(&s);
    } else {
        const char *timeout = getenv("N3_FIXTURE_TIMEOUT");
        complete = !timeout || strcmp(timeout, "1");
    }
    const uint32_t *release = s.next;
    decode_fence(&s, gfx_signal, gfx_seq);
    assert(release[5] && release[6]);
    *(uint32_t *)q->read_pointer_address = count;
    // Progress alone must not satisfy kfd_wait.
    if (complete) *(uint64_t *)pair(release + 3) = pair(release + 5);
}

#ifdef N4
#include "vram_fixture.inc"
#endif

long test_sys(long nr, long a, long b, long c, long d, long e, long f) {
    assert(!dev.stopped);
    switch (nr) {
    case SYS_openat:
        assert(process.file && !dev.kfd && (int)a == AT_FDCWD && !strcmp((char *)b, "/dev/kfd"));
        assert(c == (O_RDWR | O_CLOEXEC));
        if (!acquiring()) return -ENOSPC;
        dev.kfd = true;
        return KFD;
    case SYS_ioctl:
        assert(a == KFD);
        return gpu_ioctl(b, (void *)c);
    case SYS_mmap:
        return map_memory(a, b, c, d, e, f);
    case SYS_munmap:
        if (a == (long)bells) {
            assert(dev.doorbell && !dev.queue && b == SLICE);
            if (!releasing()) return -EBUSY;
            dev.doorbell = false;
        } else {
            struct bo *bo = top();
            assert(!bo->gpu && !bo->handle && bo->va == (uint64_t)a && bo->bytes == (uint64_t)b);
            if (!releasing()) return -EBUSY;
            dev.used -= bo->bytes;
            dev.count--;
        }
        return 0;
    case SYS_close:
        assert(!dev.queue && !dev.doorbell && !dev.count && process.file);
        assert(a == (dev.kfd ? KFD : DRM));
        // Linux consumes the descriptor even when close reports an error.
        dev.release++;
        if (dev.kfd) {
            dev.kfd = dev.vm = false;
            return dev.release == dev.fail_release ? -EBUSY : 0;
        }
        assert(!process.bound);
        process.file = 0;
        process.closes++;
        return dev.fail_release && dev.release >= dev.fail_release ? -EIO : 0;
    case SYS_clock_gettime:
        assert(a == CLOCK_MONOTONIC && dev.queue);
#ifdef N4
        if (client == VRAM_CLIENT) {
            if (gfx_tail != consumed) consume_vram();
            assert(dev.clocks < rounds * 10);
        } else
#endif
        {
            assert(dev.clocks < 10);
            if (client != NO_CLIENT && !dev.clocks) consume_release();
        }
        *(struct timespec *)b = (struct timespec){
            .tv_sec = dev.clocks / 4, .tv_nsec = (dev.clocks % 4) * 250000000
        };
        dev.clocks++;
        return 0;
    default: assert(!"unexpected syscall");
    }
}

static void empty(void) {
    assert(process.file == process.bound && process.opens == process.closes + !!process.bound);
    assert(!dev.kfd && !dev.vm && !dev.count && !dev.used && !dev.queue && !dev.doorbell);
    assert(!gfx_state && !gfx_seq && !gfx_tail && !gfx_ring && !gfx_wptr && !gfx_rptr);
    assert(!gfx_signal && !gfx_args && !gfx_doorbell);
#ifdef N4
    assert(!gfx_hdp);
#endif
    assert(!kfd_cleanup_stage && !kfd_cleanup_errno);
    assert(kfd_close() == 0);
}

static void start(void) {
    dev = (struct driver){0};
    assert(kfd_init(bdf) == 0 && dev.doorbell && gfx_state == 1);
    assert(dev.vm && process.file && process.file == process.bound);
    assert(!kfd_error_stage && !kfd_cleanup_stage && !kfd_cleanup_errno);
    assert(gfx_ring == dev.created.ring_base_address && gfx_wptr == dev.created.write_pointer_address);
    assert(gfx_rptr == dev.created.read_pointer_address && gfx_signal != gfx_wptr);
    check_bo(gfx_signal, PAGE, gtt);
    check_bo(gfx_args, 512 * 64, gtt);
    assert(gfx_doorbell == (uintptr_t)&bells[BELL]);
    assert(!gfx_tail && !gfx_seq && !*(uint64_t *)gfx_signal);
    assert(!*(uint64_t *)gfx_wptr && !*(uint32_t *)gfx_rptr);
    for (unsigned i = 0; i < RING / 4; i++) assert(!((uint32_t *)gfx_ring)[i]);
    for (unsigned i = 0; i < SLICE; i++) assert(bells[i] == 0xa5);
}

// Fail each fresh-init operation through the first one after ACQUIRE_VM.
// No file may survive a pre-bind error; the post-bind failure must retain
// exactly the file we then reuse across successful and failed sessions.
static void bind_process(void) {
    for (unsigned i = 1; !process.bound; i++) {
        dev = (struct driver){.fail_acquire = i};
        assert(kfd_init(bdf) == -ENOSPC && dev.acquire == i);
        assert(kfd_error_stage == KFD_STAGE_INIT);
        empty();
    }
    unsigned bound = process.bound;
    start();
    assert(kfd_close() == 0);
    empty();
    for (enum fault fault = OTHER_GPU; fault <= OTHER_MINOR; fault++) {
        dev = (struct driver){.fault = fault};
        assert(kfd_init(bdf) == -ESTALE && kfd_error_stage == KFD_STAGE_INIT);
        empty();
    }
    start();
    assert(kfd_close() == 0);
    empty();
    assert(process.bound == bound && process.opens == bound);
}

static struct kfd_buffer allocate(uint32_t flags, uint32_t expected) {
    struct kfd_buffer b;
    assert(kfd_alloc(PAGE + 37, flags, &b) == 0);
    assert(b.size == PAGE + 37 && b.va == (uintptr_t)b.cpu);
    check_bo(b.va, 2 * PAGE, expected);
    return b;
}

static void ownership(void) {
    start();
    assert(kfd_init(bdf) == -EBUSY && gfx_state == 1 && kfd_error_stage == KFD_STAGE_INIT);
    struct kfd_buffer image = allocate(KFD_GTT | KFD_EXEC, gtt | exec);
    struct kfd_buffer data = allocate(KFD_GTT, gtt);
    struct kfd_buffer local = allocate(KFD_VRAM, vram | visible);
    assert(!gfx_image_owned(&image) && gfx_image_owned(&data) < 0 && gfx_image_owned(&local) < 0);
    struct kfd_buffer forged = image;
    forged.cpu = data.cpu;
    assert(gfx_image_owned(&forged) < 0);
    forged = image;
    forged.size--;
    assert(gfx_image_owned(&forged) < 0);
    forged = image;
    forged.va += PAGE;
    assert(gfx_image_owned(&forged) < 0);
    assert(!gfx_output_owned(data.va, data.size) && !gfx_output_owned(local.va + PAGE, 37));
    assert(gfx_output_owned(local.va + PAGE, 38) < 0 && gfx_output_owned(data.va - 1, 4) < 0);
    assert(gfx_output_owned(data.va, UINT64_MAX) < 0 && gfx_output_owned(image.va, 4) < 0);
    assert(gfx_output_owned(gfx_args, 4) < 0 && gfx_output_owned(gfx_signal, 4) < 0);
    unsigned calls = dev.acquire;
    const uint32_t bad[] = {0, KFD_EXEC, KFD_GTT | KFD_VRAM, KFD_VRAM | KFD_EXEC, KFD_GTT | 8};
    for (unsigned i = 0; i < sizeof bad / sizeof bad[0]; i++)
        assert(kfd_alloc(1, bad[i], &image) == -EINVAL);
    assert(kfd_alloc(0, KFD_GTT, &image) == -EINVAL);
    assert(kfd_alloc(UINT64_MAX, KFD_GTT, &image) == -EOVERFLOW);
    assert(kfd_alloc(1, KFD_GTT, NULL) == -EINVAL && !gfx_image_owned(&image));
    assert(kfd_begin(1) == 0 && kfd_alloc(1, KFD_GTT, &image) == -EBUSY && calls == dev.acquire);
    assert(kfd_close() == 0 && kfd_error_stage == KFD_STAGE_INIT);
    empty();
    assert(gfx_image_owned(&image) < 0 && gfx_output_owned(data.va, 4) < 0);
}

// Sweep the actual trace rather than guessing how many syscall sites run.
static unsigned init_ops, all_ops, releases;
static void acquisition_failures(void) {
    start();
    init_ops = dev.acquire;
    allocate(KFD_VRAM, vram | visible);
    all_ops = dev.acquire;
    assert(kfd_close() == 0);
    empty();
    releases = dev.release;
    for (unsigned i = 1; i <= all_ops; i++) {
        dev = (struct driver){.fail_acquire = i};
        if (i <= init_ops) {
            assert(kfd_init(bdf) == -ENOSPC && kfd_error_stage == KFD_STAGE_INIT);
        } else {
            assert(kfd_init(bdf) == 0);
            struct kfd_buffer out = {1, 2, arena};
            assert(kfd_alloc(PAGE + 37, KFD_VRAM, &out) == -ENOSPC);
            assert(out.va == 1 && out.size == 2 && out.cpu == arena);
            assert(kfd_error_stage == KFD_STAGE_ALLOC && dev.count == INTERNAL && dev.queue);
            assert(kfd_close() == 0 && kfd_error_stage == KFD_STAGE_ALLOC);
        }
        assert(dev.acquire == i);
        empty();
    }
    for (enum fault fault = BAD_MAJOR; fault <= SHORT_MAP; fault++) {
        dev = (struct driver){.fault = fault};
        int64_t result = kfd_init(bdf);
        assert(result < 0 && kfd_error_stage == KFD_STAGE_INIT);
        if (fault == BAD_MAJOR || fault == OLD_MINOR) assert(result == -EPROTONOSUPPORT);
        if (fault == PARTIAL_MAP) assert(result == -ENOSPC);
        if (fault == SHORT_MAP) assert(result == -EIO);
        empty();
    }
}

static void quarantined(void) {
    assert(gfx_state == 4);
    dev.stopped = true;
    struct kfd_buffer out;
    assert(kfd_close() < 0 && kfd_init(bdf) < 0 && kfd_begin(0) < 0);
    assert(kfd_alloc(PAGE, KFD_GTT, &out) < 0 && gfx_state == 4);
}

static void discovery_cleanup(unsigned bound) {
    assert(!!process.bound == bound);
    dev = (struct driver){.fault = DISCOVERY_CLOSE};
    assert(kfd_init(bdf) == -ENODEV && kfd_error_stage == KFD_STAGE_INIT);
    assert(kfd_cleanup_stage == KFD_STAGE_CLOSE && kfd_cleanup_errno == -EIO);
    assert(process.file == process.bound);
    quarantined();
}

static void unbound_close_failure(unsigned step) {
    dev = (struct driver){.fault = BAD_MAJOR, .fail_release = step};
    assert(kfd_init(bdf) == -EPROTONOSUPPORT && kfd_error_stage == KFD_STAGE_INIT);
    // Both closes fail at step 1, only the render close at step 2.
    assert(kfd_cleanup_stage == KFD_STAGE_CLOSE && kfd_cleanup_errno == (step == 1 ? -EBUSY : -EIO));
    assert(dev.release == 2 && !dev.kfd && !process.file && process.opens == process.closes);
    quarantined();
}

static void copy_failure(unsigned fault) {
    if (fault == COPY_DESTROY || fault == COPY_UNMAP) {
        start();
        dev.fault = fault;
        assert(kfd_close() == -EFAULT && !kfd_error_stage);
        assert(kfd_cleanup_stage == KFD_STAGE_CLOSE && kfd_cleanup_errno == -EFAULT);
        assert(!dev.queue && (fault != COPY_UNMAP || !top()->gpu));
    } else {
        dev = (struct driver){.fault = fault};
        assert(kfd_init(bdf) == -EFAULT && kfd_error_stage == KFD_STAGE_INIT);
        assert(!dev.release && !kfd_cleanup_stage && !kfd_cleanup_errno);
        assert(dev.queue == (fault == COPY_CREATE));
        assert(top()->handle && top()->gpu == (fault != COPY_ALLOC));
    }
    assert(dev.stopped && dev.kfd && process.file == process.bound);
    quarantined();
}

static void user_copy_failure(unsigned fault) {
    start();
    dev.fault = fault;
    struct kfd_buffer out = {1, 2, arena};
    assert(kfd_alloc(PAGE, KFD_GTT, &out) == -EFAULT && kfd_error_stage == KFD_STAGE_ALLOC);
    assert(out.va == 1 && out.size == 2 && out.cpu == arena);
    assert(dev.stopped && !dev.release && dev.queue && dev.count == INTERNAL + 1);
    assert(top()->handle && top()->gpu == (fault != COPY_ALLOC));
    quarantined();
}

static void release_failure(unsigned step) {
    start();
    allocate(KFD_VRAM, vram | visible);
    dev.fail_release = step;
    assert(kfd_close() == -EBUSY && dev.release == step);
    assert(!kfd_error_stage && kfd_cleanup_stage == KFD_STAGE_CLOSE && kfd_cleanup_errno == -EBUSY);
    quarantined();
}

static void failed_rollback(unsigned step) {
    // Doorbell mmap fails after queue creation. Destroy fails independently.
    dev = (struct driver){.fail_acquire = init_ops, .fail_release = step};
    assert(kfd_init(bdf) == -ENOSPC && dev.queue && kfd_error_stage == KFD_STAGE_INIT);
    assert(kfd_cleanup_stage == KFD_STAGE_CLOSE && kfd_cleanup_errno == -EBUSY);
    quarantined();
}

static void bad_counts(unsigned fault) {
    if (fault == EXCESS_MAP) {
        dev = (struct driver){.fault = fault};
        assert(kfd_init(bdf) < 0 && kfd_error_stage == KFD_STAGE_INIT);
    } else {
        start();
        dev.fault = fault;
        assert(kfd_close() < 0 && kfd_cleanup_stage == KFD_STAGE_CLOSE && kfd_cleanup_errno < 0);
    }
    quarantined();
}

static void drain(unsigned timeout) {
    start();
    uint64_t fence;
    assert(kfd_begin(0) == 0 && kfd_submit(&fence) == 0 && fence == 1 && gfx_state == 3);
    assert(gfx_tail && *(uint64_t *)gfx_wptr == gfx_tail && *(uint64_t *)gfx_doorbell == gfx_tail);
    if (!timeout) {
        *(uint64_t *)gfx_signal = fence;
        assert(kfd_close() == 0);
        empty();
    } else {
        assert(kfd_close() < 0 && dev.clocks && !dev.release && dev.queue);
        assert(kfd_error_stage == KFD_STAGE_WAIT);
        quarantined();
    }
}

// A poisoned session is deliberately unrecoverable within one process.
static void isolated(void (*run)(unsigned), unsigned arg) {
    pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        run(arg);
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child);
    if (!WIFEXITED(status) || WEXITSTATUS(status)) {
        fprintf(stderr, "lifecycle: child failed for argument %u\n", arg);
        assert(0);
    }
}

int main(int argc, char **argv) {
#ifdef N4
    if (argc == 4 && !strcmp(argv[1], "vram") && !strcmp(argv[2], bdf)) {
        client = VRAM_CLIENT;
        dev.fault = vram_fault();
        if (dev.fault == VR_TEARDOWN) dev.fail_release = 1;
        first_seq = strtoull(argv[3], NULL, 10);
        int rc = vram_main(argc - 1, argv + 1);
        if (!rc) {
            assert(rounds == 192 && wraps == 5 && process.bound);
            empty();
        } else if (dev.fault == VR_TIMEOUT && consumed) {
            assert(rounds == 1 && !dev.release && dev.queue && kfd_error_stage == KFD_STAGE_WAIT);
            quarantined();
        } else if (dev.fault == VR_TEARDOWN && dev.stopped) {
            assert(dev.release == 1 && dev.queue && kfd_cleanup_errno == -EBUSY);
            quarantined();
        } else {
            if (prepublication_fault()) assert(!consumed && !dev.clocks);
            empty();
        }
        return rc;
    }
#endif
    if (argc == 4 && !strcmp(argv[1], "smoke") && !strcmp(argv[2], bdf)) {
        client = SMOKE_CLIENT;
        int rc = smoke_main(argc - 1, argv + 1);
        if (!rc) {
            assert(dev.clocks && process.bound);
            empty();
        }
        return rc;
    }
    if (argc == 3 && !strcmp(argv[1], bdf)) {
        client = FENCE_CLIENT;
        return fence_main(argc, argv);
    }
    if (argc != 1) return 2;
    empty();
    isolated(discovery_cleanup, 0);
    isolated(unbound_close_failure, 1);
    isolated(unbound_close_failure, 2);
    bind_process();
    isolated(discovery_cleanup, 1);
    for (enum fault fault = COPY_ALLOC; fault <= COPY_UNMAP; fault++) isolated(copy_failure, fault);
    for (enum fault fault = COPY_ALLOC; fault <= COPY_MAP_COUNT; fault++) isolated(user_copy_failure, fault);
    ownership();
    acquisition_failures();
    drain(0);
    isolated(drain, 1);
    isolated(bad_counts, EXCESS_MAP);
    isolated(bad_counts, SHORT_UNMAP);
    isolated(failed_rollback, 1);
    for (unsigned i = 1; i <= releases; i++) isolated(release_failure, i);
    printf("lifecycle: %u acquisition and %u release faults, geometry, ownership and quarantine passed\n",
           all_ops, releases);
    return 0;
}

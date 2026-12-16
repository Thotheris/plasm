#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Linux x86-64 SysV. One session per process. Serialize calls; a second
// init or overlapping batch is rejected, not joined. All functions return
// zero or a negative errno. Output pointers are required and written only
// on success. Handles and mapping lifetimes belong to the runtime.
struct kfd_buffer {
    uint64_t va;
    uint64_t size; // requested bytes, not page-rounded capacity
    void *cpu;
};

// Exactly one placement, CPU mapped without fallback. EXEC requires GTT.
// These are API flags, not Linux ioctl bits. Reject unknown bits.
enum { KFD_GTT = 1, KFD_VRAM = 2, KFD_EXEC = 4 };
enum { KFD_CODE_OFFSET = 256, KFD_CODE_GUARD = 4096, KFD_KERNARG_SIZE = 64 };

struct kfd_launch {
    const struct kfd_buffer *image;
    uint64_t blob_bytes; // descriptor + padding + code, excluding guard
    uint32_t groups_x;   // workgroups, not threads; Y and Z are one
    uint32_t local_x;    // threads per group, matching the verified kernel
    const void *kernarg;
};

// First operation and cleanup failures are retained separately through
// close, cleared on a fresh init. NONE means no failure in that category.
enum kfd_stage {
    KFD_STAGE_NONE = 0,
    KFD_STAGE_INIT = 1,
    KFD_STAGE_ALLOC = 2,
    KFD_STAGE_BEGIN = 3,
    KFD_STAGE_EMIT = 4,
    KFD_STAGE_SUBMIT = 5,
    KFD_STAGE_WAIT = 6,
    KFD_STAGE_CLOSE = 7,
};
extern uint32_t kfd_error_stage, kfd_cleanup_stage;
extern int64_t kfd_cleanup_errno; // negative errno or zero

// Open without submitting. NULL requires a unique gfx1030; otherwise
// select the exact PCI domain:bus:device.function. Once ACQUIRE_VM succeeds,
// the process owns one CLOEXEC render fd until exit, even if the rest of
// init fails. Later sessions revalidate and reuse that same device and file.
// Do not close the fd externally or use inherited runtime state after fork.
int64_t kfd_init(const char *bdf_or_null);

// Allocate nonzero bytes only while idle. Do not access mappings while
// work is outstanding.
int64_t kfd_alloc(uint64_t bytes, uint32_t flags, struct kfd_buffer *out);

// Reserve the whole batch, including wrap and fence. Zero is fence-only.
// Neither begin nor emit publishes anything. Emit borrows input records
// only for the call, copying 64 bytes into a distinct slot until completion.
// Dense callers zero bytes [48,64). No caller packets or entry addresses.
int64_t kfd_begin(uint32_t launches);

// Require positive dimensions and an unchanged live GTT|EXEC allocation
// containing one verified image at its 256-aligned base: 64-byte descriptor,
// zero padding, nonempty dword code at +256, then 4096 zero bytes. Check
// blob_bytes <= size - guard without underflow. Freeze image and guard
// from emit through completion. A failed recording must never be published.
int64_t kfd_emit(const struct kfd_launch *launch);

// Publish exactly the reserved launch count once. Wait for the returned
// sequence (not ring progress) and acquire results before reusing storage
// or beginning another batch. Uncertain completion poisons the session.
int64_t kfd_submit(uint64_t *fence);
int64_t kfd_wait(uint64_t fence);

// Discard unpublished work, drain published work and release in reverse
// dependency order, including partial init. Never recycle possibly live
// memory. Close is also valid with no session. It does not release the
// process VM or render fd. Uncertain ownership or completion permanently
// poisons the runtime; only process exit can reclaim quarantined resources.
int64_t kfd_close(void);

#ifdef __cplusplus
}
#endif

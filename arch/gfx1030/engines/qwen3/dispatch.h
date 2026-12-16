#pragma once

#include "runtime/kfd.h"

#ifdef __cplusplus
extern "C" {
#endif

struct q3_call {
    uint32_t op;
    uint32_t args[8]; // dst, x, y, w, n, m, pos, aux
};

// Payload lengths, excluding guards. Offsets in the arena count floats.
int64_t q3_validate(const struct q3_call *call, uint64_t weight_bytes, uint64_t arena_floats);

// Load once per KFD session. The images remain runtime-owned until close,
// including on partial load failure. Treat these descriptors as read-only.
extern struct kfd_buffer q3_images[9];
int64_t q3_load(void);
int64_t q3_check_images(void);

// One nonempty, immutable batch; both public VRAM buffers include 4096
// guard bytes at each end. The caller handles HDP flushes and data guards.
// before sees the contiguous packet dwords and must return zero to publish.
// On success the exact sequence has completed. Close on transport failure.
int64_t q3_run(const struct q3_call *calls, uint32_t count, const struct kfd_buffer *weights,
               const struct kfd_buffer *arena, uint64_t seq,
               int64_t (*before)(const uint32_t *, uint64_t));

#ifdef __cplusplus
}
#endif

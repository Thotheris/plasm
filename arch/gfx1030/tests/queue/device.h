#pragma once

#include <stdint.h>

// Private discovery result, matching gfx_device in runtime/kfd.inc.
struct gfx_device {
    uint32_t gpu_id;
    uint32_t drm_minor;
    uint32_t cwsr_size;
    uint32_t ctl_stack_size;
    uint32_t debug_size;
    uint32_t cwsr_total;
};

// -1 requests a new render fd. Otherwise revalidate and return the borrowed fd.
int64_t gfx_discover(const char *selector, struct gfx_device *out, int64_t retained_fd);

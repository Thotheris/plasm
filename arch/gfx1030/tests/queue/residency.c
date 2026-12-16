#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const int gfx_render_fd;
int n4_residency(uint64_t *resident_kib, uint64_t *requested_kib);

// Linux c03c1a14507d amdgpu_fdinfo.c: these three legacy counters are
// resident, requested and evicted KiB for the VM on this exact DRM file.
int n4_residency(uint64_t *resident_kib, uint64_t *requested_kib) {
    static const char *const keys[] = {
        "drm-memory-vram:", "amd-requested-vram:", "amd-evicted-vram:",
    };
    char path[64], line[512];
    snprintf(path, sizeof path, "/proc/self/fdinfo/%d", gfx_render_fd);
    FILE *fp = fopen(path, "re");
    if (!fp) return -errno;
    unsigned seen = 0;
    uint64_t value[3] = {0};
    int rc = -EPROTO;
    while (fgets(line, sizeof line, fp)) {
        if (!strchr(line, '\n')) goto done;
        for (unsigned i = 0; i < 3; ++i) {
            size_t n = strlen(keys[i]);
            if (strncmp(line, keys[i], n)) continue;
            char *start = line + n, *end;
            start += strspn(start, " \t");
            if ((seen & (1u << i)) || *start < '0' || *start > '9') goto done;
            errno = 0;
            value[i] = strtoull(start, &end, 10);
            if (errno || strcmp(end, " KiB\n")) goto done;
            seen |= 1u << i;
        }
    }
    if (ferror(fp) || seen != 7) goto done;
    if (value[2]) {
        rc = -ENOSPC;
        goto done;
    }
    *resident_kib = value[0];
    *requested_kib = value[1];
    rc = 0;
done:
    if (fclose(fp) && !rc) rc = -EIO;
    return rc;
}

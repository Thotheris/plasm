#define _DEFAULT_SOURCE
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

// Link the production sampler without the KFD runtime or any device access.
const int gfx_render_fd = -1;
int64_t q3_residency(uint64_t *resident, uint64_t *requested);
int64_t q3_parse_residency(const char *data, size_t len, uint64_t *resident, uint64_t *requested);

#define RES "drm-memory-vram:\t4294967297 KiB\n"
#define REQ "amd-requested-vram:  18446744073709551615 KiB\n"
#define EVI "amd-evicted-vram:\t 0 KiB\n"
#define SAMPLE "pos:\t0\n" REQ "drm-memory-vram-extra: 42 MiB\n" EVI RES

static void check(const char *data, size_t len, int64_t expected) {
    uint64_t resident = 17, requested = 19;
    assert(q3_parse_residency(data, len, &resident, &requested) == expected);
    assert(resident == (expected ? 17 : UINT64_C(4294967297)));
    assert(requested == (expected ? 19 : UINT64_MAX));
}

#define DENY(text) check(text, sizeof(text) - 1, -EPROTO)

static void truncation(void) {
    // The parser must not need a terminator or read past even a partial key.
    long page = sysconf(_SC_PAGESIZE);
    assert(page >= (long)sizeof(SAMPLE));
    char *buf = mmap(NULL, 2 * (size_t)page, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(buf != MAP_FAILED);
    assert(mprotect(buf + page, (size_t)page, PROT_NONE) == 0);
    for (size_t len = 0; len < sizeof(SAMPLE); ++len) {
        char *data = buf + page - len;
        if (len) memcpy(data, SAMPLE, len);
        check(data, len, len == sizeof(SAMPLE) - 1 ? 0 : -EPROTO);
    }
    assert(munmap(buf, 2 * (size_t)page) == 0);
}

static void bounds(void) {
    static char data[64 * 1024 + 1];
    const size_t n = sizeof(SAMPLE) - 1;
    memcpy(data, SAMPLE, n);
    memset(data + n, 'x', 510);
    data[n + 510] = '\n';
    check(data, n + 511, 0);
    data[n + 510] = 'x';
    data[n + 511] = '\n';
    check(data, n + 512, -EPROTO);
    memset(data + n, '\n', sizeof(data) - n);
    check(data, sizeof(data) - 1, 0);
    check(data, sizeof(data), -EPROTO);
}

int main(void) {
    uint64_t resident, requested;
    assert(q3_residency(&resident, &requested) == -EBADF);
    check(RES REQ EVI, sizeof(RES REQ EVI) - 1, 0);
    DENY(REQ EVI);
    DENY(RES EVI);
    DENY(RES REQ);
    DENY(SAMPLE RES);
    DENY(SAMPLE REQ);
    DENY(SAMPLE EVI);
    DENY(SAMPLE "other: 1");
    DENY(SAMPLE "other:\0hidden\n");
    DENY(REQ EVI "drm-memory-vram: 1 MiB\n");
    DENY(RES EVI "amd-requested-vram: 42 kB\n");
    DENY(RES REQ "amd-evicted-vram: 0 KiB \n");
    DENY(REQ EVI "drm-memory-vram:  KiB\n");
    DENY(REQ EVI "drm-memory-vram:\n");
    DENY(REQ EVI "drm-memory-vram: +1 KiB\n");
    DENY(REQ EVI "drm-memory-vram: -1 KiB\n");
    DENY(REQ EVI "drm-memory-vram: 1.0 KiB\n");
    // Decimal addition and multiplication can overflow independently.
    DENY(REQ EVI "drm-memory-vram: 18446744073709551616 KiB\n");
    DENY(RES EVI "amd-requested-vram: 20000000000000000000 KiB\n");
    DENY(RES REQ "amd-evicted-vram: 18446744073709551616 KiB\n");
    static const char evicted[] = RES REQ "amd-evicted-vram: 4294967296 KiB\n";
    check(evicted, sizeof(evicted) - 1, -ENOSPC);
    truncation();
    bounds();
    return 0;
}

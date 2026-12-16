// Link with the real discover.o and tests/queue/sys.asm, never runtime/sys.o.
#undef NDEBUG
#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>

#include "device.h"
#include "runtime/kfd.h"

int64_t kfd_cleanup_errno;
uint32_t kfd_cleanup_stage;

#define TOPO "/sys/class/kfd/kfd/topology/"
#define IDENTITY "vendor_id 4098\ndevice_id 29615\ndomain 0\nlocation_id 768\ndrm_render_minor 128\n"
#define TARGET "gfx_target_version 100300\n"
#define SIZING "num_xcc 1\nsimd_count 160\nsimd_per_cu 2\ncwsr_size 27881472\nctl_stack_size 28672\n"
#define CARD TARGET IDENTITY SIZING
#define DRIVER "DRIVER=amdgpu\n"
#define PCI_ID "PCI_ID=1002:73AF\n"
#define SLOT "PCI_SLOT_NAME=0000:03:00.0\n"

static const char first[] = "cpu_cores_count 0\n" CARD "unique_id 18446744073709551615\n";
static const char other[] = "gfx_target_version 100306\nvendor_id 4098\ndevice_id 5710\n"
                            "domain 0\nlocation_id 4096\ndrm_render_minor 129\n" SIZING;
static const char second[] = "simd_count 2\nnum_xcc 1\nsimd_per_cu 2\n" TARGET
                             "ctl_stack_size 4096\ncwsr_size 352256\nvendor_id 4098\n"
                             "device_id 29615\ndomain 43981\nlocation_id 44799\ndrm_render_minor 300\n";
static const char uevent[] = DRIVER "PCI_CLASS=30000\n" PCI_ID SLOT "MODALIAS=pci:v00001002d000073AF\n";

struct node {
    const char *name, *gpu, *props;
};

// Zero is a valid render fd, whether opened or borrowed.
enum { ATTR = 4, DIRFD = 9, DRM = 0 };
static int64_t retained_fd = -1;
static struct {
    struct node nodes[5];
    unsigned available, pass, cursor, generation_reads, calls, fail_at;
    int dir_open, drm_open;
    int cascade, fail_render_close, first_close_error;
    const char *data, *event, *after, *generation;
    size_t left, chunk;
    mode_t mode;
    dev_t dev;
    unsigned minor;
    enum { STABLE, ADD, REMOVE, CHANGE_ID, CHANGE_PROPS, BROKEN_DIR, MISSING_FILE } change;
} fs;

static void reset(void)
{
    memset(&fs, 0, sizeof(fs));
    kfd_cleanup_errno = 0;
    kfd_cleanup_stage = KFD_STAGE_NONE;
    fs.drm_open = retained_fd >= 0;
    fs.nodes[0] = (struct node){"0", "0\n", NULL};
    fs.nodes[1] = (struct node){"6", "222\n", other};
    fs.nodes[2] = (struct node){"4099", "54321\n", first};
    fs.nodes[3] = (struct node){"81001", "42\n", second};
    fs.available = 3;
    fs.minor = 128;
    fs.mode = S_IFCHR | 0660;
    fs.dev = makedev(226, 128);
    fs.chunk = 4096;
    fs.event = uevent;
    fs.generation = "18\n";
}

static long attribute(const char *value)
{
    assert(!fs.data && value);
    fs.data = value;
    fs.left = strlen(value);
    return ATTR;
}

static long open_path(int dir, const char *path, int flags)
{
    char expected[80];
    assert(flags & O_CLOEXEC);
    if (dir == AT_FDCWD) {
        if (!strcmp(path, TOPO "generation_id"))
            return attribute(fs.generation_reads++ ? fs.generation : "18\n");
        if (!strcmp(path, TOPO "nodes")) {
            assert(!fs.dir_open && (flags & O_DIRECTORY));
            fs.dir_open = 1;
            fs.cursor = 0;
            if (++fs.pass == 2) {
                assert(fs.drm_open);
                switch (fs.change) {
                case ADD: ++fs.available; break;
                case REMOVE: --fs.available; break;
                case CHANGE_ID: fs.nodes[2].gpu = "17\n"; break;
                case CHANGE_PROPS: fs.nodes[2].props = fs.after; break;
                default: break;
                }
            }
            return DIRFD;
        }
        snprintf(expected, sizeof(expected), "/dev/dri/renderD%u", fs.minor);
        if (!strcmp(path, expected)) {
            assert(!fs.drm_open && (flags & O_ACCMODE) == O_RDWR && (flags & O_NOFOLLOW));
            fs.drm_open = 1;
            return DRM;
        }
        snprintf(expected, sizeof(expected), "/sys/dev/char/226:%u/device/uevent", fs.minor);
        assert(fs.drm_open && !strcmp(path, expected));
        return attribute(fs.event);
    }
    assert(dir == DIRFD && fs.dir_open);
    for (unsigned i = 0; i < fs.available; ++i) {
        const struct node *n = &fs.nodes[i];
        snprintf(expected, sizeof(expected), "%s/gpu_id", n->name);
        if (!strcmp(path, expected))
            return attribute(n->gpu);
        snprintf(expected, sizeof(expected), "%s/properties", n->name);
        if (!strcmp(path, expected)) {
            if (fs.change == MISSING_FILE && i == 2)
                return -ENOENT;
            return attribute(n->props);
        }
    }
    assert(0 && "unexpected attribute");
}

// Linux x86-64 getdents64 records. Split into multiple batches and reverse
// node order on revalidation: neither directory order nor dense IDs are ABI.
static long getdents_fixture(char *buf, size_t size)
{
    struct entry {
        uint64_t ino, off;
        uint16_t reclen;
        uint8_t type;
        char name[32];
    };
    _Static_assert(offsetof(struct entry, name) == 19, "linux_dirent64");
    size_t used = 0;
    for (int j = 0; j < 2 && fs.cursor < 2 + fs.available; ++j) {
        unsigned i = fs.cursor++;
        const char *name = i == 0 ? "." : i == 1 ? ".." :
            fs.nodes[fs.pass == 1 ? i - 2 : fs.available - (i - 1)].name;
        size_t len = (19 + strlen(name) + 1 + 7) & ~(size_t)7;
        assert(used + len <= size && len <= sizeof(struct entry));
        struct entry e = {.ino = i + 1, .off = i + 1, .reclen = len, .type = DT_DIR};
        strcpy(e.name, name);
        if (fs.change == BROKEN_DIR && i == 2)
            e.reclen = 0;
        memcpy(buf + used, &e, len);
        used += len;
    }
    return (long)used;
}

long test_sys(long nr, long a, long b, long c, long d, long e, long f)
{
    (void)d;
    (void)e;
    (void)f;
    int fail = ++fs.calls == fs.fail_at;
    if (nr == SYS_close) {
        // Even on error Linux releases the fd; retrying can close another file.
        // Distinct rollback errors expose overwriting the first cleanup error.
        int rollback = fs.cascade && fs.calls > fs.fail_at;
        int error = 0;
        switch (a) {
        case ATTR:
            assert(fs.data);
            fs.data = NULL;
            if (rollback)
                error = -EINTR;
            break;
        case DIRFD:
            assert(fs.dir_open && !fs.data);
            fs.dir_open = 0;
            if (rollback)
                error = -ENOSPC;
            break;
        case DRM:
            assert(retained_fd == -1 && fs.drm_open && !fs.dir_open && !fs.data);
            fs.drm_open = 0;
            if (rollback || fs.fail_render_close)
                error = -EBADF;
            break;
        default: assert(0 && "unexpected close");
        }
        if (fail)
            error = -EIO;
        if (!fs.first_close_error)
            fs.first_close_error = error;
        return error;
    }
    if (fail)
        return -EIO;
    switch (nr) {
    case SYS_openat:
        return open_path((int)a, (const char *)b, (int)c);
    case SYS_getdents64:
        assert(a == DIRFD && fs.dir_open);
        return getdents_fixture((char *)b, c);
    case SYS_read: {
        assert(a == ATTR && fs.data && c > 0);
        size_t n = fs.left < (size_t)c ? fs.left : (size_t)c;
        if (n > fs.chunk)
            n = fs.chunk;
        memcpy((void *)b, fs.data, n);
        fs.left -= n;
        fs.data += n;
        return (long)n;
    }
    case SYS_fstat: {
        assert(a == (retained_fd == -1 ? DRM : retained_fd) && fs.drm_open);
        struct stat *st = (struct stat *)b;
        *st = (struct stat){.st_mode = fs.mode, .st_rdev = fs.dev};
        return 0;
    }
    default: assert(0 && "unexpected syscall");
    }
}

struct result {
    struct gfx_device device;
    uint32_t guard;
};

static int64_t reject(const char *bdf)
{
    struct result original;
    memset(&original, 0xa5, sizeof(original));
    struct result out = original;
    int64_t rc = gfx_discover(bdf, &out.device, retained_fd);
    assert(rc < 0 && (!fs.fail_at || rc == -EIO));
    assert(!fs.data && !fs.dir_open && fs.drm_open == (retained_fd >= 0));
    assert(!memcmp(&out, &original, sizeof(out)));
    assert(kfd_cleanup_errno == fs.first_close_error);
    assert(kfd_cleanup_stage == (fs.first_close_error ? KFD_STAGE_CLOSE : KFD_STAGE_NONE));
    return rc;
}

static void accept(const char *bdf, const struct gfx_device *expected)
{
    struct result out = {.guard = 99};
    assert(gfx_discover(bdf, &out.device, retained_fd) == (retained_fd == -1 ? DRM : retained_fd));
    assert(!memcmp(&out.device, expected, sizeof(*expected)) && out.guard == 99);
    assert(!fs.data && !fs.dir_open && fs.drm_open && fs.pass == 2 && fs.generation_reads == 2);
    assert(!kfd_cleanup_errno && kfd_cleanup_stage == KFD_STAGE_NONE);
}

static void selection(void)
{
    const struct gfx_device expected = {
        .gpu_id = 54321, .drm_minor = 128, .cwsr_size = 6807 * 4096,
        .ctl_stack_size = 7 * 4096, .debug_size = 80 * 1024, .cwsr_total = 6827 * 4096,
    };
    reset();
    accept(NULL, &expected);
    unsigned calls = fs.calls;
    // Fail every syscall alone, then also fail all closes during unwinding.
    for (unsigned i = 1; i <= calls; ++i) {
        for (int cascade = 0; cascade <= 1; ++cascade) {
            reset();
            fs.fail_at = i;
            fs.cascade = cascade;
            reject(NULL);
        }
    }
    reset();
    fs.chunk = 3;
    fs.available = 4;
    accept("0000:03:00.0", &expected);
    reset();
    fs.available = 4;
    reject(NULL);
    reset();
    fs.available = 4;
    fs.minor = 300;
    fs.dev = makedev(226, 300);
    fs.event = "PCI_SLOT_NAME=abcd:ae:1f.7\n" PCI_ID DRIVER;
    accept("ABCD:AE:1F.7", &(const struct gfx_device){
        .gpu_id = 42, .drm_minor = 300, .cwsr_size = 86 * 4096,
        .ctl_stack_size = 4096, .debug_size = 1024, .cwsr_total = 87 * 4096,
    });
    reset();
    fs.available = 2; // CPU plus gfx1036 only
    reject(NULL);
    reset();
    fs.nodes[2].gpu = "0\n";
    reject(NULL);
    const char *bad[] = {"", "0000:10:00.0", "0000:03:00.1", "0000:03:00.8", "0000:03:20.0",
                         "0000:03:00.0x", "0:03:00.0", "0000-03:00.0", "0000:0g:00.0"};
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
        reset();
        reject(bad[i]);
    }
}

static void malformed(void)
{
    const char *bad[] = {
        "", TARGET IDENTITY, IDENTITY SIZING, "gfx_target_version 100306\n" IDENTITY SIZING,
        "gfx_target_version 1003000\n" IDENTITY SIZING, "xgfx_target_version 100300\n" IDENTITY SIZING,
        "gfx_target_version  100300\n" IDENTITY SIZING, "gfx_target_version 100300x\n" IDENTITY SIZING,
        "gfx_target_version 4295067596\n" IDENTITY SIZING, CARD TARGET, CARD "num_xcc 1\n",
        CARD "unknown 18446744073709551616\n", CARD "unknown 2", CARD "invalid\n",
        TARGET SIZING "vendor_id 123\ndevice_id 29615\ndomain 0\nlocation_id 768\ndrm_render_minor 128\n",
        TARGET SIZING "vendor_id 4098\ndevice_id 29615\ndomain 0\nlocation_id 768\ndrm_render_minor 0\n",
        TARGET IDENTITY "num_xcc 0\nsimd_count 160\nsimd_per_cu 2\ncwsr_size 27881472\nctl_stack_size 28672\n",
        TARGET IDENTITY "num_xcc 2\nsimd_count 320\nsimd_per_cu 2\ncwsr_size 27881472\nctl_stack_size 28672\n",
        TARGET IDENTITY "num_xcc 1\nsimd_count 161\nsimd_per_cu 2\ncwsr_size 27881472\nctl_stack_size 28672\n",
        TARGET IDENTITY "num_xcc 1\nsimd_count 160\nsimd_per_cu 0\ncwsr_size 27881472\nctl_stack_size 28672\n",
        TARGET IDENTITY "num_xcc 1\nsimd_count 0\nsimd_per_cu 2\ncwsr_size 4096\nctl_stack_size 4096\n",
        TARGET IDENTITY "num_xcc 1\nsimd_count 160\nsimd_per_cu 2\ncwsr_size 27881473\nctl_stack_size 28672\n",
        TARGET IDENTITY "num_xcc 1\nsimd_count 160\nsimd_per_cu 2\ncwsr_size 27885568\nctl_stack_size 32768\n",
        TARGET IDENTITY "num_xcc 1\nsimd_count 4294967295\nsimd_per_cu 1\ncwsr_size 4096\nctl_stack_size 28672\n",
        // 12336 CUs: the context alone fits in u32, but the debugger allowance does not.
        TARGET IDENTITY "num_xcc 1\nsimd_count 24672\nsimd_per_cu 2\ncwsr_size 4294930432\nctl_stack_size 28672\n"
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
        reset();
        fs.nodes[2].props = bad[i];
        reject(NULL);
    }
    char page[4097];
    memset(page, 'a', 4096);
    memcpy(page, CARD, sizeof(CARD) - 1);
    memcpy(page + 4093, " 1\n", 4);
    reset();
    fs.nodes[2].props = page;
    reject(NULL);
    reset();
    fs.nodes[2].gpu = "4294967297\n";
    reject(NULL);
    reset();
    fs.nodes[2].gpu = "123\n4\n";
    reject(NULL);
    reset();
    fs.nodes[2].name = "4294967296";
    reject(NULL);
}

static void stale(void)
{
    for (int change = ADD; change <= MISSING_FILE; ++change) {
        reset();
        fs.change = change;
        fs.after = TARGET IDENTITY "simd_count 2\nnum_xcc 1\nsimd_per_cu 2\n"
               "ctl_stack_size 4096\ncwsr_size 352256\n";
        reject("0000:03:00.0");
    }
    reset();
    fs.generation = "19\n";
    reject(NULL);
    reset();
    fs.nodes[1].gpu = fs.nodes[2].gpu;
    reject(NULL);
    reset();
    fs.available = 4;
    fs.nodes[3] = fs.nodes[2];
    reject("0000:03:00.0");
    reset();
    fs.available = 4;
    fs.nodes[3].props = first;
    reject("0000:03:00.0");
    reset();
    fs.mode = S_IFREG;
    reject(NULL);
    reset();
    fs.dev = makedev(226, 129);
    fs.fail_render_close = 1;
    assert(reject(NULL) == -ESTALE);
    assert(kfd_cleanup_errno == (retained_fd == -1 ? -EBADF : 0));
    reset();
    fs.dev = makedev(225, 128);
    reject(NULL);
    const char *bad[] = {
        DRIVER PCI_ID "PCI_SLOT_NAME=0000:10:00.0\n", DRIVER PCI_ID SLOT SLOT,
        DRIVER PCI_ID "PCI_SLOT_NAME=0000:03:00.0x\n", DRIVER PCI_ID,
        DRIVER "PCI_ID=1002:73FE\n" SLOT, "DRIVER=other\n" PCI_ID SLOT,
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
        reset();
        fs.event = bad[i];
        reject(NULL);
    }
}

int main(void)
{
    const int64_t descriptors[] = {-1, 0, 17};
    for (size_t i = 0; i < sizeof(descriptors) / sizeof(*descriptors); ++i) {
        retained_fd = descriptors[i];
        reset();
        assert(gfx_discover(NULL, NULL, retained_fd) == -EINVAL && !fs.calls);
        selection();
        malformed();
        stale();
    }
    retained_fd = -2;
    reset();
    assert(reject(NULL) == -EINVAL && !fs.calls);
    retained_fd = INT64_C(1) << 32;
    reset();
    assert(reject(NULL) == -EINVAL && !fs.calls);
    puts("gfx1030: discovery fixtures passed");
    return 0;
}

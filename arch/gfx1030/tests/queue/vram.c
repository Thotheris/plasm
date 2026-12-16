// One supervised queue. Never touch the data mappings between publish and acquire.
#define _POSIX_C_SOURCE 200809L
#include "runtime/kfd.h"
#include "device.h"
#include <errno.h>
#include <inttypes.h>
#include <signal.h>
#include <smmintrin.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

extern const struct gfx_device gfx_info;
extern const uint32_t gfx_queue_id, gfx_kfd_major, gfx_kfd_minor;
extern uint64_t gfx_ring, gfx_wptr, gfx_rptr, gfx_doorbell, gfx_signal, gfx_tail;
extern uint64_t gfx_args, gfx_eop, gfx_cwsr;
extern uint64_t gfx_hdp;
extern int64_t gfx_hdp_init(void), gfx_hdp_flush(uint64_t guard_va);
extern const struct kfd_buffer vram_image, vram_weights, vram_arena, vram_copy;
extern int64_t vram_prepare(void), vram_record(uint32_t), vram_validate(uint32_t);
extern int64_t gfx_submit_vram(uint64_t *, uint64_t, int64_t (*)(const uint32_t *, uint64_t));

enum {
    ROUNDS = 192, GUARD = 4096, MAX_BYTES = 1048576, BO_BYTES = MAX_BYTES + 2 * GUARD,
    VRAM_KIB = 2 * BO_BYTES / 1024, RING_DW = 4096, RESERVE_DW = 144, PACKET_DW = 122,
};
static struct {
    uint64_t base_resident, base_requested, seq, tail;
    unsigned round, bytes, pad;
    bool approved;
} batch;

int n4_residency(uint64_t *resident_kib, uint64_t *requested_kib);
#ifdef N4_FIXTURE
extern void n4_check_invalidation(void);
#endif

static bool authorized(char expected) {
    char byte;
    return read(STDIN_FILENO, &byte, 1) == 1 && byte == expected;
}

static bool valid_bdf(const char *s) {
    const char *hex = "0123456789abcdef";
    return strlen(s) == 12 && strspn(s, hex) == 4 && s[4] == ':' &&
           strspn(s + 5, hex) == 2 && s[7] == ':' && strspn(s + 8, hex) == 2 &&
           s[8] <= '1' && s[10] == '.' && s[11] >= '0' && s[11] <= '7';
}

static int64_t initialize(int argc, char **argv) {
    if (argc != 3 || !valid_bdf(argv[1]) || argv[2][strspn(argv[2], "0123456789")])
        return -EINVAL;
    errno = 0;
    batch.seq = strtoull(argv[2], NULL, 10);
    if (errno || !(batch.seq >> 32) || !(uint32_t)batch.seq ||
        (uint32_t)batch.seq > UINT32_MAX - (ROUNDS - 1)) return -EINVAL;
    struct stat st;
    if (fstat(STDIN_FILENO, &st) || !S_ISFIFO(st.st_mode) || !authorized('A')) return -ECANCELED;
    int64_t rc = kfd_init(argv[1]);
    if (!rc) rc = gfx_hdp_init();
    if (!rc) rc = n4_residency(&batch.base_resident, &batch.base_requested);
    if (!rc) rc = vram_prepare();
    if (rc) return rc;
    const struct kfd_buffer *buffers[] = {&vram_weights, &vram_arena, &vram_copy};
    for (unsigned i = 0; i < 3; ++i) {
        const struct kfd_buffer *bo = buffers[i];
        if (!bo->cpu || (uintptr_t)bo->cpu % GUARD || bo->size != BO_BYTES)
            return -EFAULT;
    }
    return 0;
}

static unsigned char *payload(const struct kfd_buffer *bo) {
    return (unsigned char *)bo->cpu + GUARD;
}

static uint32_t pattern(unsigned i) {
    return (i * 0x9e3779b9u) ^ ((batch.round >> 1) * 0x10204081u) ^
           ((batch.round & 1) ? UINT32_MAX : 0);
}

static void upload(void) {
    memset(vram_weights.cpu, 0xa5, GUARD);
    uint32_t *weights = (uint32_t *)payload(&vram_weights);
    for (unsigned i = 0; i < batch.bytes / 4; ++i) weights[i] = pattern(i);
    memset(payload(&vram_weights) + batch.bytes, 0xa5, GUARD);
    memset(vram_arena.cpu, 0xa5, batch.bytes + 2 * GUARD);
    memset(vram_copy.cpu, 0xa5, batch.bytes + 2 * GUARD);
    _mm_sfence(); // Drain sequential WC writes before recording either dispatch.
}

// MOVNTDQA permits line-sized fetches from WC BAR mappings. Consume each
// aligned vector once, in address order; never re-read PCIe words to localize.
static __m128i load16(unsigned char *p, bool wc) {
    return wc ? _mm_stream_load_si128((__m128i *)p) : _mm_load_si128((__m128i *)p);
}

static bool guards(const struct kfd_buffer *bo, bool wc) {
    unsigned char *p = bo->cpu;
    for (unsigned side = 0; side < 2; ++side) {
        for (unsigned i = 0; i < GUARD; i += 16) {
            __m128i v = load16(p + i, wc);
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_set1_epi8((char)0xa5))) != 0xffff)
                return false;
        }
        p = payload(bo) + batch.bytes;
    }
    return true;
}

static int mismatch(const struct kfd_buffer *bo, bool wc, uint32_t mask) {
    unsigned char *p = payload(bo);
    for (unsigned i = 0; i < batch.bytes / 4; i += 4) {
        __m128i input = _mm_setr_epi32(pattern(i), pattern(i + 1), pattern(i + 2), pattern(i + 3));
        __m128i expected = _mm_xor_si128(input, _mm_set1_epi32(mask));
        __m128i equal = _mm_cmpeq_epi32(load16(p + 4 * i, wc), expected);
        unsigned bad = (unsigned)_mm_movemask_epi8(equal) ^ 0xffffu;
        if (bad) return (int)i + __builtin_ctz(bad) / 4;
    }
    return -1;
}

static void print_words(const uint32_t *words, size_t count) {
    putchar('[');
    for (size_t i = 0; i < count; ++i) printf("%s%u", i ? "," : "", words[i]);
    putchar(']');
}

static bool finish_line(void) {
    return puts("}") >= 0 && !fflush(stdout) && !ferror(stdout);
}

static uint32_t read_ticket(void) {
    return *(volatile uint32_t *)(gfx_signal + 64);
}

static uint32_t read_position(void) {
    return *(volatile uint32_t *)gfx_rptr % RING_DW;
}

static int64_t before(const uint32_t *words, uint64_t count) {
    if ((uintptr_t)vram_weights.cpu != vram_weights.va ||
        (uintptr_t)vram_arena.cpu != vram_arena.va ||
        (uintptr_t)vram_copy.cpu != vram_copy.va) return -EFAULT;
    unsigned offset = batch.tail % RING_DW;
    unsigned remaining = RING_DW - offset;
    batch.pad = remaining < RESERVE_DW ? remaining : 0;
    if (batch.approved || count != PACKET_DW || gfx_tail != batch.tail ||
        (uintptr_t)words != gfx_ring + 4 * (batch.pad ? 0 : offset)) return -EPROTO;
    const volatile uint32_t *ring = (const volatile uint32_t *)gfx_ring;
    for (unsigned i = 0; i < batch.pad; ++i)
        if (ring[offset + i] != 0xffff1000u) return -EPROTO;
    int64_t rc = vram_validate(batch.bytes);
    if (rc) return rc;
    uint64_t resident, requested;
    rc = n4_residency(&resident, &requested);
    if (rc) return rc;
    if (resident < batch.base_resident || requested < batch.base_requested) return -ENOSPC;
    resident -= batch.base_resident;
    requested -= batch.base_requested;
    if (resident < VRAM_KIB || requested < VRAM_KIB) return -ENOSPC;

    uint64_t observed = *(volatile uint64_t *)gfx_signal;
    uint64_t wptr = *(volatile uint64_t *)gfx_wptr;
    uint32_t rptr = read_position(), ticket = read_ticket();
    printf("{\"phase\":\"before\",\"seq\":%" PRIu64 ",\"round\":%u,\"bytes\":%u,\"pad\":%u,"
           "\"resident_kib\":%" PRIu64 ",\"requested_kib\":%" PRIu64
           ",\"hdp_va\":%" PRIu64 ",\"hdp_flushed\":true,\"packet\":",
           batch.seq, batch.round, batch.bytes, batch.pad, resident, requested, gfx_hdp);
    print_words(words, count);
    printf(",\"signal_va\":%" PRIu64 ",\"signal\":%" PRIu64 ",\"wptr\":%" PRIu64 ",\"rptr\":%u,"
           "\"ptrs_va\":%" PRIu64 ",\"args_va\":%" PRIu64 ","
           "\"eop_va\":%" PRIu64 ",\"cwsr_va\":%" PRIu64 ","
           "\"ring_va\":%" PRIu64 ",\"ring_bytes\":%u,\"queue_id\":%u,\"gpu_id\":%u,"
           "\"minor\":%u,\"cwsr_size\":%u,\"ctl_stack_size\":%u,\"cwsr_total\":%u,"
           "\"kfd_major\":%u,\"kfd_minor\":%u,\"doorbell_va\":%" PRIu64,
           gfx_signal, observed, wptr, rptr, gfx_wptr, gfx_args, gfx_eop, gfx_cwsr,
           gfx_ring, RING_DW * 4, gfx_queue_id, gfx_info.gpu_id, gfx_info.drm_minor,
           gfx_info.cwsr_size, gfx_info.ctl_stack_size, gfx_info.cwsr_total,
           gfx_kfd_major, gfx_kfd_minor, gfx_doorbell);
    printf(",\"code_va\":%" PRIu64 ",\"blob_bytes\":%" PRIu64 ",\"weights_va\":%" PRIu64
           ",\"arena_va\":%" PRIu64 ",\"copy_va\":%" PRIu64 ",\"ticket\":%u,\"kernarg\":",
           vram_image.va, vram_image.size - KFD_CODE_GUARD, vram_weights.va + GUARD,
           vram_arena.va + GUARD, vram_copy.va + GUARD, ticket);
    print_words((const uint32_t *)gfx_args, 2 * KFD_KERNARG_SIZE / sizeof(uint32_t));
    if (!finish_line()) return -EIO;
    if (observed || ticket || wptr != batch.tail || rptr != offset) return -EPROTO;
    batch.approved = authorized('G');
    return batch.approved ? 0 : -ECANCELED;
}

// RPTR writeback may lag the fence. It proves traversal, not completion.
static int64_t progress(uint32_t *position) {
    struct timespec start, now;
    if (clock_gettime(CLOCK_MONOTONIC, &start)) return -errno;
    while ((*position = read_position()) != batch.tail % RING_DW) {
        _mm_pause();
        if (clock_gettime(CLOCK_MONOTONIC, &now)) return -errno;
        if ((now.tv_sec - start.tv_sec) * 1000000000L + now.tv_nsec - start.tv_nsec >= 100000000L)
            return -ETIMEDOUT;
    }
    return 0;
}

static int64_t run_batch(void) {
    upload();
    // Drain the HDP flush via the leading VRAM guard, never via the payload.
    int64_t rc = gfx_hdp_flush((uint64_t)vram_weights.cpu);
    if (rc) return rc;
    rc = vram_record(batch.bytes);
    if (rc) return rc;
    uint64_t seq = 0;
    batch.approved = false;
    rc = gfx_submit_vram(&seq, batch.seq, before);
    if (rc) return rc;
    if (!batch.approved || seq != batch.seq) return -EPROTO;
    rc = kfd_wait(seq);
    if (rc) return rc;
    _mm_mfence(); // Order streaming WC loads after the runtime's signal acquire.
    rc = gfx_hdp_flush((uint64_t)vram_weights.cpu);
    bool hdp_invalidated = !rc;
#ifdef N4_FIXTURE
    if (hdp_invalidated) n4_check_invalidation();
#endif
    batch.tail += batch.pad + PACKET_DW;
    uint64_t observed = *(volatile uint64_t *)gfx_signal;
    uint64_t wptr = *(volatile uint64_t *)gfx_wptr;
    uint32_t ticket = read_ticket(), rptr = read_position();
    if (!rc && (observed != seq || ticket != 2 || wptr != batch.tail || gfx_tail != batch.tail))
        rc = -EPROTO;
    if (!rc) rc = progress(&rptr);
    if (!rc) rc = vram_validate(batch.bytes);
    bool guards_ok = !rc && guards(&vram_weights, true) && guards(&vram_arena, true) &&
                     guards(&vram_copy, false);
    if (!rc && !guards_ok) rc = -EILSEQ;
    unsigned direct_bytes = 0, copy_bytes = 0;
    int first_bad = -1;
    if (!rc) first_bad = mismatch(&vram_weights, true, 0);
    if (!rc && first_bad < 0) {
        first_bad = mismatch(&vram_arena, true, 0xa53cc35au);
        if (first_bad < 0) direct_bytes = batch.bytes;
    }
    if (direct_bytes) {
        first_bad = mismatch(&vram_copy, false, 0xa53cc35au);
        if (first_bad < 0) copy_bytes = batch.bytes;
    }
    if (first_bad >= 0) rc = -EILSEQ;
    _mm_mfence(); // Finish WC reads before reusing any line for the next upload.
    printf("{\"phase\":\"round\",\"round\":%u,\"bytes\":%u,\"seq\":%" PRIu64
           ",\"signal\":%" PRIu64 ",\"wptr\":%" PRIu64 ",\"tail\":%" PRIu64
           ",\"rptr\":%u,\"ticket\":%u,\"rc\":%" PRId64 ",\"guards_ok\":%s,"
           "\"hdp_invalidated\":%s,\"direct_bytes\":%u,\"copy_bytes\":%u,\"first_bad\":%d",
           batch.round, batch.bytes, seq, observed, wptr, gfx_tail, rptr, ticket, rc,
           guards_ok ? "true" : "false", hdp_invalidated ? "true" : "false",
           direct_bytes, copy_bytes, first_bad);
    return finish_line() ? rc : -EIO;
}

int main(int argc, char **argv) {
    static const unsigned sizes[] = {256, 4096, MAX_BYTES};
    unsigned wraps = 0;
    int64_t rc = signal(SIGPIPE, SIG_IGN) == SIG_ERR ? -errno : initialize(argc, argv);
    while (!rc && batch.round < ROUNDS) {
        batch.bytes = sizes[batch.round / 64];
        rc = run_batch();
        if (rc) break;
        if (batch.pad) ++wraps;
        ++batch.round;
        ++batch.seq;
    }
    if (!rc && wraps != 5) rc = -EPROTO;
    int64_t close_rc = kfd_close();
    printf("{\"phase\":\"result\",\"rounds\":%u,\"wraps\":%u,\"rc\":%" PRId64 ",\"close_rc\":%" PRId64
           ",\"stage\":%u,\"cleanup_stage\":%u,\"cleanup_errno\":%" PRId64,
           batch.round, wraps, rc, close_rc, kfd_error_stage, kfd_cleanup_stage, kfd_cleanup_errno);
    return !finish_line() || rc || close_rc || kfd_error_stage || kfd_cleanup_stage || kfd_cleanup_errno;
}

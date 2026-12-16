// Real queue and emitters; all device-visible storage is private guarded RAM.
#include "runtime/kfd.h"
#include "golden.h"

#include <errno.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>

#define CHECK(expr) do {                                                       \
    if (!(expr)) {                                                             \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);              \
        exit(1);                                                               \
    }                                                                          \
} while (0)

enum { PAGE = 4096, RING = 131072, SLOTS = 512, OUTPUT_BYTES = 256 * 4, SYNC_OFFSET = 64 };
enum { IDLE = 1, RECORDING, SUBMITTED, POISONED, EXCLUSIVE };
static const uint32_t untouched = 0xa5a5a5a5;

struct record {
    uint64_t weights, arena;
    uint32_t args[8], reserved[4];
};
_Static_assert(sizeof(struct record) == KFD_KERNARG_SIZE, "kernarg ABI");

uint32_t gfx_state, kfd_error_stage;
uint64_t gfx_seq, gfx_tail;
uint32_t *gfx_ring, *gfx_rptr;
uint64_t *gfx_wptr, *gfx_signal, *gfx_doorbell;
struct record *gfx_args;

extern uint32_t *gfx_dispatch(uint32_t *, const struct kfd_launch *, uint64_t, uint64_t, uint32_t);
extern uint32_t *gfx_fence(uint32_t *, uint64_t, uint64_t);
typedef int64_t (*audit_fn)(const uint32_t *, uint64_t);
extern int64_t gfx_submit_fence(uint64_t *, uint64_t, audit_fn);
extern int64_t gfx_submit_smoke(uint64_t *, uint64_t, audit_fn);
typedef int64_t (*diagnostic_fn)(uint64_t *, uint64_t, audit_fn);

static struct kfd_buffer owned;
static struct record *input;
static struct kfd_launch launch;
static uint64_t output;

int64_t gfx_image_owned(const struct kfd_buffer *b)
{
    return b && b->cpu == owned.cpu && b->va == owned.va && b->size == owned.size
        ? 0 : -EINVAL;
}

int64_t gfx_output_owned(uint64_t va, uint64_t bytes)
{
    CHECK(bytes == OUTPUT_BYTES);
    return va >= output && va - output <= PAGE - bytes ? 0 : -EINVAL;
}

// No syscall falls through to Linux. Start late in a second to exercise
// nanosecond borrow; cap the number of polls even on a stalled signal.
static unsigned ticks, fail_tick, complete_tick;
static long deadline_offset_ns;
long test_sys(long nr, long a, long b, long c, long d, long e, long f)
{
    (void)c; (void)d; (void)e; (void)f;
    CHECK(nr == SYS_clock_gettime && a == CLOCK_MONOTONIC);
    CHECK(++ticks <= 8);
    if (ticks == fail_tick)
        return -EIO;
    unsigned ms = 750 + (ticks - 1) * 500;
    *(struct timespec *)b = (struct timespec){10 + ms / 1000, (ms % 1000) * 1000000};
    if (ticks == 5)
        ((struct timespec *)b)->tv_nsec += deadline_offset_ns;
    if (ticks == complete_tick)
        *gfx_signal = gfx_seq;
    return 0;
}

// Right-justify to fault on even a single extra read/write at the end.
static void *guarded(size_t bytes)
{
    size_t n = (bytes + PAGE - 1) & ~(size_t)(PAGE - 1);
    unsigned char *p = mmap(NULL, n + 2 * PAGE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(p != MAP_FAILED);
    CHECK(!mprotect(p + PAGE, n, PROT_READ | PROT_WRITE));
    return p + PAGE + n - bytes;
}

static struct record record(unsigned i)
{
    // End exactly at the allocation boundary. Distinct values through AUX
    // catch aliases, short copies and deferring the copy until submit.
    return (struct record){.arena = output + PAGE - OUTPUT_BYTES, .args = {[7] = 0x1000 + i}};
}

static void setup(const char *path)
{
    gfx_ring = guarded(RING * sizeof(*gfx_ring));
    gfx_wptr = guarded(PAGE);
    gfx_rptr = (uint32_t *)(gfx_wptr + 8);
    gfx_doorbell = guarded(sizeof(*gfx_doorbell));
    gfx_signal = guarded(PAGE);
    gfx_args = guarded(SLOTS * sizeof(*gfx_args));
    input = guarded(sizeof(*input));
    output = (uintptr_t)guarded(PAGE);
    *input = record(0);

    FILE *fp = fopen(path, "rb");
    CHECK(fp && !fseek(fp, 0, SEEK_END));
    long n = ftell(fp);
    CHECK(n > KFD_CODE_OFFSET && n <= PAGE && !(n % 4));
    rewind(fp);
    size_t size = n + KFD_CODE_GUARD;
    uint32_t *blob = guarded((size + 255) & ~(size_t)255);
    CHECK(fread(blob, 1, n, fp) == (size_t)n && !fclose(fp));
    // Reconcile the verified HSA .kd with the independent SH golden.
    CHECK(blob[2] == 64 && blob[4] == 256 && blob[5] == 0);
    CHECK(blob[11] == RSRC3 && blob[12] == RSRC1 && blob[13] == RSRC2);
    CHECK((blob[14] & 0xffff) == 0x408); // kernarg pointer + Wave32
    owned = (struct kfd_buffer){(uintptr_t)blob, size, blob};
    launch = (struct kfd_launch){&owned, n, 4, 64, input};
}

static void emitters(void)
{
    // Carry from PGM_LO into PGM_HI at +256, and nontrivial high dwords
    // even when the host happens to give us low mappings.
    struct kfd_buffer b = owned;
    b.va = 0x23ffffffff00ULL;
    struct kfd_launch l = launch;
    l.image = &b;
    uint64_t args = 0x612389abcd40ULL, signal = 0x4a0187654320ULL, seq = 0x98765432abcdef01ULL;
    uint32_t *p = guarded((DISPATCH_DW + FENCE_DW) * sizeof(*p));
    struct stream s = {p, p, p + DISPATCH_DW + FENCE_DW};
    uint64_t sync_va = signal + SYNC_OFFSET;
    uint32_t ticket = 0x12345678;
    CHECK(gfx_dispatch(p, &l, args, sync_va, ticket) == p + DISPATCH_DW);
    decode_dispatch(&s, b.va, args, sync_va, ticket);
    CHECK(s.next == p + DISPATCH_DW);
    CHECK(gfx_fence(p + DISPATCH_DW, signal, seq) == s.end);
    decode_fence(&s, signal, seq);
}

static void fresh(uint64_t tail, uint64_t seq)
{
    gfx_state = IDLE;
    kfd_error_stage = KFD_STAGE_NONE;
    gfx_tail = *gfx_wptr = *gfx_doorbell = tail;
    *gfx_rptr = tail % RING; // report ring-relative progress, not a 64-bit tail
    memset(gfx_signal, 0xa5, PAGE);
    gfx_seq = *gfx_signal = seq;
    ((uint32_t *)gfx_signal)[SYNC_OFFSET / 4] = 1; // stale match for the first wait
    ticks = fail_tick = complete_tick = 0;
    deadline_offset_ns = 0;
    memset(gfx_ring, 0xa5, RING * sizeof(*gfx_ring));
    memset(gfx_args, 0xa5, SLOTS * sizeof(*gfx_args));
}

static void published(uint64_t tail, uint64_t seq)
{
    CHECK(*gfx_wptr == tail && *gfx_doorbell == tail && gfx_tail == tail && gfx_seq == seq);
}

static void pristine(unsigned first, unsigned end)
{
    for (unsigned i = first; i < end; i++)
        CHECK(gfx_ring[i] == untouched);
}

// Catch even transient writes to the polled pointer or mock MMIO.
static void protect_publication(int prot)
{
    void *bell_page = (unsigned char *)(gfx_doorbell + 1) - PAGE;
    CHECK(!mprotect(gfx_wptr, PAGE, prot));
    CHECK(!mprotect(bell_page, PAGE, prot));
}

// Validate the entire published interval, not just recognizable packets.
// Caller specifies expected padding independently of actual stream length.
static uint64_t submit(unsigned count, unsigned pad)
{
    uint64_t old = gfx_tail, seq = gfx_seq, fence = 0;
    unsigned start = old % RING;
    unsigned words = count * DISPATCH_DW + FENCE_DW;
    protect_publication(PROT_READ);
    CHECK(!mprotect(gfx_signal, PAGE, PROT_READ));
    CHECK(!kfd_begin(count) && gfx_state == RECORDING);
    published(old, seq);
    for (unsigned i = 0; i < count; i++) {
        *input = record(i);
        CHECK(!kfd_emit(&launch));
        memset(input, 0xdd, sizeof(*input));
        published(old, seq);
        struct record expected = record(i);
        CHECK(!memcmp(&gfx_args[i], &expected, sizeof(expected)));
    }
    *input = record(0);
    protect_publication(PROT_READ | PROT_WRITE);
    CHECK(!mprotect(gfx_signal, PAGE, PROT_READ | PROT_WRITE));
    CHECK(!kfd_submit(&fence) && gfx_state == SUBMITTED && fence == seq + 1);
    published(old + pad + words, fence);
    CHECK(*gfx_signal == 0);
    // Poison exactly one ticket dword, leaving the rest of the page alone.
    for (unsigned i = 2; i < PAGE / 4; i++)
        CHECK(((uint32_t *)gfx_signal)[i] == (i == SYNC_OFFSET / 4 ? 0 : untouched));
    if (pad) {
        CHECK(start + pad == RING);
        for (unsigned i = start; i < RING; i++)
            CHECK(gfx_ring[i] == NOP_PAD);
        pristine(words, start);
        start = 0;
    } else {
        pristine(0, start);
        pristine(start + words, RING);
    }
    CHECK(start + words <= RING);
    const uint32_t *p = gfx_ring + start;
    struct stream s = {p, p, p + words};
    for (unsigned i = 0; i < count; i++) {
        struct record expected = record(i);
        CHECK(!memcmp(&gfx_args[i], &expected, sizeof(expected)));
        decode_dispatch(&s, owned.va, (uintptr_t)&gfx_args[i],
                        (uintptr_t)gfx_signal + SYNC_OFFSET, i + 1);
    }
    decode_fence(&s, (uintptr_t)gfx_signal, fence);
    return fence;
}

static void finish(uint64_t seq)
{
    *gfx_signal = seq;
    unsigned before_wait = ticks;
    CHECK(!kfd_wait(seq) && gfx_state == IDLE && ticks == before_wait);
}

static void rollover(void)
{
    fresh(0, 0);
    finish(submit(0, 0));
    fresh(RING - 16, UINT32_MAX);
    finish(submit(0, 0)); // exact reservation fits, no padding
    fresh(RING - 15, 0);
    finish(submit(0, 15));
    fresh(UINT32_MAX, UINT32_MAX);
    finish(submit(2, 1)); // both 64-bit counters carry
    fresh((1ULL << 34) - 79, 8);
    finish(submit(1, 79)); // actual packets fit, worst case doesn't
    fresh(0, 0);
    finish(submit(SLOTS, 0));
    CHECK(kfd_error_stage == KFD_STAGE_NONE);
}

static void capacity(void)
{
    fresh(0, 0);
    CHECK(kfd_begin(SLOTS + 1) < 0 && kfd_begin(UINT32_MAX) < 0);
    CHECK(gfx_state == IDLE && kfd_error_stage == KFD_STAGE_BEGIN);
    pristine(0, RING);
    published(0, 0);
    // Invalid internal spans fail before reserving or dereferencing them.
    struct record *slots = gfx_args;
    gfx_args = (void *)((1ULL << 47) - sizeof(*slots));
    CHECK(kfd_begin(2) == -EINVAL && gfx_state == IDLE);
    gfx_args = slots;
    uint64_t *signal = gfx_signal;
    gfx_signal = (void *)((1ULL << 47) - SYNC_OFFSET); // fence fits, ticket does not
    CHECK(kfd_begin(0) == -EINVAL && gfx_state == IDLE);
    gfx_signal = signal;
    uint32_t *ring = gfx_ring;
    gfx_ring = (void *)(UINTPTR_MAX - 3);
    CHECK(kfd_begin(0) == -EINVAL && gfx_state == IDLE);
    gfx_ring = ring;
    published(0, 0);
    fresh(UINT64_MAX - 15, 0);
    CHECK(kfd_begin(0) == -EOVERFLOW);
    published(UINT64_MAX - 15, 0);
    fresh(0, UINT64_MAX);
    CHECK(kfd_begin(0) == -EOVERFLOW);
    published(0, UINT64_MAX);

    // At most RING-1 pending DW. Require space for ALL padding + 2*64
    // + 16, even though the final stream will occupy fewer dwords.
    uint64_t tail = (1ULL << 33) - 73;
    fresh(tail, 17);
    *gfx_rptr = (uint32_t)(tail + 1); // full, high bits not part of the index
    CHECK(kfd_begin(0) == -EAGAIN);
    *gfx_rptr = 144;
    for (int i = 0; i < 3; i++) {
        CHECK(kfd_begin(2) == -EAGAIN && gfx_state == IDLE);
        published(tail, 17);
        pristine(0, RING);
        CHECK(*gfx_rptr == 144 && *gfx_signal == 17);
    }
    *gfx_rptr = 145;
    finish(submit(2, 73));
}

static void aborted(uint32_t stage)
{
    uint64_t fence = 0xfeed;
    CHECK(gfx_state == IDLE && kfd_error_stage == stage);
    CHECK(kfd_submit(&fence) < 0 && fence == 0xfeed && kfd_error_stage == stage);
    published(0, 0);
}

static uint64_t requested;
static unsigned audit_words;
static uint64_t audit_out;
static unsigned audits;
static int64_t audit_rc;

static int64_t before(const uint32_t *words, uint64_t count)
{
    CHECK(++audits == 1 && gfx_state == EXCLUSIVE);
    CHECK(words == gfx_ring && count == audit_words);
    CHECK(audit_out == 0xfeed && *gfx_signal == 0);
    CHECK(((uint32_t *)gfx_signal)[SYNC_OFFSET / 4] == 0);
    published(0, 0);
    struct stream s = {words, words, words + count};
    if (audit_words != FENCE_DW) {
        CHECK(!memcmp(gfx_args, input, sizeof(*input)));
        decode_dispatch(&s, owned.va, (uintptr_t)gfx_args,
                        (uintptr_t)gfx_signal + SYNC_OFFSET, 1);
    }
    decode_fence(&s, (uintptr_t)gfx_signal, requested);
    pristine(audit_words, RING);
    if (!audit_rc)
        protect_publication(PROT_READ | PROT_WRITE);
    return audit_rc;
}

static void record_diagnostic(unsigned reserved, unsigned emitted)
{
    protect_publication(PROT_READ);
    CHECK(!kfd_begin(reserved));
    for (unsigned i = 0; i < emitted; i++)
        CHECK(!kfd_emit(&launch));
}

static void audited_submit(diagnostic_fn submit_diag, unsigned n, uint64_t sequence)
{
    requested = sequence;
    audit_words = n * DISPATCH_DW + FENCE_DW;
    audit_out = 0xfeed;
    audits = 0;
    const struct {
        uint64_t tail, seq;
        unsigned reserved, emitted;
        uint64_t *out, value;
        audit_fn callback;
    } invalid[] = {
        {1, 0, n, n, &audit_out, requested, before},
        {0, 1, n, n, &audit_out, requested, before},
        {0, 0, 1 - n, 1 - n, &audit_out, requested, before}, // other stage
        {0, 0, 1, 0, &audit_out, requested, before},
        {0, 0, 2, 1, &audit_out, requested, before},
        {0, 0, 2, 2, &audit_out, requested, before},
        {0, 0, n, n, NULL, requested, before},
        {0, 0, n, n, (void *)((1ULL << 47) - 7), requested, before},
        {0, 0, n, n, &audit_out, 0, before},
        {0, 0, n, n, &audit_out, requested, NULL},
    };
    for (size_t i = 0; i < sizeof(invalid) / sizeof(*invalid); i++) {
        fresh(invalid[i].tail, invalid[i].seq);
        CHECK(!mprotect(gfx_signal, PAGE, PROT_READ));
        record_diagnostic(invalid[i].reserved, invalid[i].emitted);
        CHECK(submit_diag(invalid[i].out, invalid[i].value, invalid[i].callback) == -EINVAL);
        CHECK(gfx_state == IDLE && kfd_error_stage == KFD_STAGE_SUBMIT);
        CHECK(!audits && audit_out == 0xfeed);
        published(invalid[i].tail, invalid[i].seq);
        pristine(invalid[i].tail + invalid[i].emitted * DISPATCH_DW, RING);
        CHECK(!mprotect(gfx_signal, PAGE, PROT_READ | PROT_WRITE));
        protect_publication(PROT_READ | PROT_WRITE);
    }

    // Losing the claim must not release another owner's complete recording.
    fresh(0, 0);
    record_diagnostic(n, n);
    gfx_state = EXCLUSIVE;
    CHECK(submit_diag(&audit_out, requested, before) == -EBUSY);
    CHECK(gfx_state == EXCLUSIVE && kfd_error_stage == KFD_STAGE_SUBMIT);
    CHECK(!audits && audit_out == 0xfeed);
    published(0, 0);
    pristine(n * DISPATCH_DW, RING);
    protect_publication(PROT_READ | PROT_WRITE);

    fresh(0, 0);
    *gfx_signal = requested; // stale match must be poisoned before inspection
    audit_rc = -ECANCELED;
    record_diagnostic(n, n);
    CHECK(submit_diag(&audit_out, requested, before) == -ECANCELED);
    CHECK(audits == 1 && audit_out == 0xfeed);
    aborted(KFD_STAGE_SUBMIT);
    protect_publication(PROT_READ | PROT_WRITE);

    fresh(0, 0);
    audits = audit_rc = 0;
    record_diagnostic(n, n);
    CHECK(!submit_diag(&audit_out, requested, before));
    CHECK(audits == 1 && audit_out == requested && gfx_state == SUBMITTED);
    published(audit_words, requested);
    finish(audit_out);
    CHECK(kfd_error_stage == KFD_STAGE_NONE);
}

static void reject(const struct kfd_launch *bad)
{
    fresh(0, 0);
    CHECK(!kfd_begin(1));
    CHECK(kfd_emit(bad) < 0);
    aborted(KFD_STAGE_EMIT);
}

static void invalid_launches(void)
{
    reject(NULL);
    struct kfd_launch bad = launch;
    bad.image = NULL;
    reject(&bad);
    bad = launch;
    bad.kernarg = NULL;
    reject(&bad);
    bad.kernarg = (void *)((1ULL << 47) - 32);
    reject(&bad);
    bad = launch;
    const uint32_t shapes[] = {0, 1, 2, 32, 128, UINT32_MAX};
    for (size_t i = 0; i < sizeof(shapes) / sizeof(*shapes); i++) {
        bad.groups_x = shapes[i];
        reject(&bad);
        bad.groups_x = 4;
        bad.local_x = shapes[i];
        reject(&bad);
        bad.local_x = 64;
    }
    uint64_t n = launch.blob_bytes;
    const uint64_t spans[] = {0, 255, 256, n - 4, n - 1, n + 4, UINT64_MAX};
    for (size_t i = 0; i < sizeof(spans) / sizeof(*spans); i++) {
        bad.blob_bytes = spans[i];
        reject(&bad);
    }

    // A foreign allocation must be rejected before descriptor dereference.
    struct kfd_buffer forged = owned;
    bad = launch;
    bad.image = &forged;
    forged.va = (uintptr_t)(gfx_ring + RING);
    forged.cpu = gfx_ring + RING; // PROT_NONE
    reject(&bad);
    forged = owned;
    forged.size++;
    reject(&bad);

    // Vary the live allocation itself so ownership can't mask a bad span.
    struct kfd_buffer saved = owned;
    owned.size = KFD_CODE_GUARD - 1;
    reject(&launch);
    owned.size = saved.size - 1;
    reject(&launch);
    owned = saved;
    owned.va++;
    reject(&launch);
    owned.va = 0;
    reject(&launch);
    owned.va = (1ULL << 48) - 256;
    reject(&launch);
    owned.va = UINT64_MAX - 255;
    reject(&launch);
    owned = saved;
    owned.cpu = (unsigned char *)saved.cpu + 1;
    reject(&launch);
    owned.cpu = (void *)(UINTPTR_MAX - 255);
    reject(&launch);
    owned = saved;

    // Descriptor sizes, entry, resource enables, code object properties,
    // padding, body (including endpgm), first and last bytes of guard.
    const size_t offsets[] = {0, 4, 8, 16, 23, 44, 48, 52, 56, 63, 64, 255, 256, n - 1, n, owned.size - 1};
    unsigned char *bytes = owned.cpu;
    for (size_t i = 0; i < sizeof(offsets) / sizeof(*offsets); i++) {
        bytes[offsets[i]] ^= 1;
        reject(&launch);
        bytes[offsets[i]] ^= 1;
    }
    const uint64_t outputs[] = {0, output + 1, output + PAGE - OUTPUT_BYTES + 4, owned.va, UINT64_MAX - 3};
    for (size_t i = 0; i < sizeof(outputs) / sizeof(*outputs); i++) {
        input->arena = outputs[i];
        reject(&launch);
    }
    *input = record(0);
}

static void recording(void)
{
    fresh(0, 0);
    CHECK(!kfd_begin(2) && !kfd_emit(&launch));
    CHECK(kfd_begin(1) == -EBUSY && gfx_state == RECORDING);
    CHECK(kfd_emit(NULL) < 0);
    aborted(KFD_STAGE_BEGIN); // first error persists
    fresh(0, 0);
    CHECK(!kfd_begin(2) && !kfd_emit(&launch));
    uint64_t seq = 123;
    CHECK(kfd_submit(&seq) < 0 && seq == 123);
    aborted(KFD_STAGE_SUBMIT);
    fresh(0, 0);
    CHECK(!kfd_begin(1) && !kfd_emit(&launch) && kfd_emit(&launch) < 0);
    aborted(KFD_STAGE_EMIT);
    fresh(0, 0);
    CHECK(!kfd_begin(0) && kfd_submit(NULL) < 0);
    aborted(KFD_STAGE_SUBMIT);
    // A bad second record must abandon the first without emitting another
    // packet, touching the ticket or advancing the next batch's cursor.
    const unsigned padding[] = {48, 63};
    for (size_t i = 0; i < sizeof(padding) / sizeof(*padding); i++) {
        fresh(0, 0);
        CHECK(!kfd_begin(2) && !kfd_emit(&launch));
        ((unsigned char *)input)[padding[i]] = 1;
        CHECK(kfd_emit(&launch) == -EINVAL);
        aborted(KFD_STAGE_EMIT);
        pristine(DISPATCH_DW, RING);
        CHECK(((uint32_t *)gfx_signal)[SYNC_OFFSET / 4] == 1);
        finish(submit(2, 0));
    }
}

static void completion(void)
{
    fresh(0, 1ULL << 32);
    uint64_t seq = submit(1, 0), tail = gfx_tail, other = 42;
    *gfx_rptr = tail; // ring progress is not completion
    CHECK(kfd_wait(seq - 1) == -EINVAL && gfx_state == SUBMITTED);
    CHECK(kfd_begin(0) < 0 && kfd_submit(&other) < 0 && other == 42);
    CHECK(kfd_emit(&launch) < 0 && gfx_state == SUBMITTED);
    published(tail, seq);
    *gfx_signal = (uint32_t)seq; // stale high half
    complete_tick = 3;
    CHECK(!kfd_wait(seq) && ticks == complete_tick + 1 && gfx_state == IDLE);
    CHECK(kfd_wait(seq) < 0);
    CHECK(!kfd_begin(0) && !kfd_submit(&other) && other == seq + 1);
    published(tail + FENCE_DW, other);
    finish(other);

    // A signal set during tick 4 is observed before the tick 5 deadline check.
    fresh(0, 0);
    seq = submit(1, 0);
    complete_tick = 4;
    deadline_offset_ns = -1;
    CHECK(!kfd_wait(seq) && ticks == 5 && gfx_state == IDLE);

    const struct {
        unsigned fail, complete;
        long offset_ns;
    } failures[] = {
        {0, 0, 0}, // stalled
        {1, 0, 0}, // initial clock
        {2, 0, 0}, // polling clock
        {2, 1, 0}, // clock after observation
        {0, 4, 0}, // exact deadline
        {0, 4, 1}, // after deadline
    };
    for (size_t i = 0; i < sizeof(failures) / sizeof(*failures); i++) {
        fresh(0, 0);
        seq = submit(1, 0);
        tail = gfx_tail;
        *gfx_rptr = tail;
        *gfx_signal = seq + 1; // even a greater signal is not this submission
        fail_tick = failures[i].fail;
        complete_tick = failures[i].complete;
        deadline_offset_ns = failures[i].offset_ns;
        CHECK(kfd_wait(seq) == (fail_tick ? -EIO : -ETIMEDOUT));
        CHECK(ticks == (fail_tick ? fail_tick : 5) && kfd_error_stage == KFD_STAGE_WAIT);
        CHECK(*gfx_signal == (complete_tick ? seq : seq + 1));
        unsigned polls = ticks;
        *gfx_signal = seq; // too late: no retry, replay, or storage reuse
        CHECK(gfx_state == POISONED && kfd_wait(seq) < 0 && ticks == polls);
        CHECK(kfd_begin(1) < 0 && kfd_emit(&launch) < 0 && kfd_submit(&other) < 0);
        CHECK(gfx_state == POISONED);
        published(tail, seq);
    }
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    setup(argv[1]);
    emitters();
    rollover();
    capacity();
    invalid_launches();
    recording();
    audited_submit(gfx_submit_fence, 0, 0x98765432abcdef01ULL);
    audited_submit(gfx_submit_smoke, 1, 0x8123456789abcdefULL);
    completion();
    puts("gfx1030: guarded PM4 streams and queue transitions passed");
    return 0;
}

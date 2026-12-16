// One fresh queue, one submission. Only the supervisor authorizes init and publish.
#include "runtime/kfd.h"
#include "device.h"
#include <errno.h>
#include <inttypes.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

extern const struct gfx_device gfx_info;
extern const uint32_t gfx_queue_id, gfx_kfd_major, gfx_kfd_minor;
extern uint64_t gfx_ring, gfx_wptr, gfx_rptr, gfx_doorbell, gfx_signal, gfx_tail;
extern uint64_t gfx_args, gfx_eop, gfx_cwsr;
typedef int64_t audited_submit(uint64_t *, uint64_t, int64_t (*)(const uint32_t *, uint64_t));
#ifdef SMOKE
extern audited_submit gfx_submit_smoke;
extern int64_t smoke_prepare(void), smoke_validate(int completed);
extern const struct kfd_buffer smoke_image, smoke_output;
enum { PACKET_DW = 65, PAYLOAD_OFFSET = 1536, OUTPUT_DW = 256 };

static uint32_t read_ticket(void) {
    return *(volatile uint32_t *)(gfx_signal + 64);
}
#else
extern audited_submit gfx_submit_fence;
enum { PACKET_DW = 8 };
#endif

static uint64_t requested;
static bool approved;

static void print_words(const uint32_t *words, size_t count) {
    putchar('[');
    for (size_t i = 0; i < count; ++i)
        printf("%s%u", i ? "," : "", words[i]);
    putchar(']');
}

static bool finish_line(void) {
    return puts("}") >= 0 && !fflush(stdout) && !ferror(stdout);
}

static bool valid_bdf(const char *s) {
    const char *hex = "0123456789abcdef";
    return strlen(s) == 12 && strspn(s, hex) == 4 && s[4] == ':' &&
           strspn(s + 5, hex) == 2 && s[7] == ':' && strspn(s + 8, hex) == 2 &&
           s[8] <= '1' && s[10] == '.' && s[11] >= '0' && s[11] <= '7';
}

static bool authorized(char expected) {
    char byte;
    return read(STDIN_FILENO, &byte, 1) == 1 && byte == expected;
}

static int64_t before(const uint32_t *words, uint64_t count) {
    const uint32_t expected[] = {
        0xc0064900, 0x0070f528, 0x43000000, (uint32_t)gfx_signal, gfx_signal >> 32,
        (uint32_t)requested, requested >> 32, 0,
    };
    if (approved || count != PACKET_DW || (uintptr_t)words != gfx_ring) return -EPROTO;
    uint64_t observed = *(volatile uint64_t *)gfx_signal;
    uint64_t wptr = *(volatile uint64_t *)gfx_wptr;
    uint32_t rptr = *(volatile uint32_t *)gfx_rptr;
    printf("{\"phase\":\"before\",\"seq\":%" PRIu64 ",\"packet\":", requested);
    print_words(words, count);
    printf(",\"signal_va\":%" PRIu64 ",\"signal\":%" PRIu64 ",\"wptr\":%" PRIu64 ",\"rptr\":%u,"
           "\"ptrs_va\":%" PRIu64 ",\"args_va\":%" PRIu64 ","
           "\"eop_va\":%" PRIu64 ",\"cwsr_va\":%" PRIu64 ","
           "\"ring_va\":%" PRIu64 ",\"ring_bytes\":524288,\"queue_id\":%u,\"gpu_id\":%u,"
           "\"minor\":%u,\"cwsr_size\":%u,\"ctl_stack_size\":%u,\"cwsr_total\":%u,"
           "\"kfd_major\":%u,\"kfd_minor\":%u,\"doorbell_va\":%" PRIu64,
           gfx_signal, observed, wptr, rptr, gfx_wptr, gfx_args, gfx_eop, gfx_cwsr,
           gfx_ring, gfx_queue_id, gfx_info.gpu_id, gfx_info.drm_minor, gfx_info.cwsr_size,
           gfx_info.ctl_stack_size, gfx_info.cwsr_total, gfx_kfd_major, gfx_kfd_minor, gfx_doorbell);
#ifdef SMOKE
    uint32_t ticket = read_ticket();
    printf(",\"code_va\":%" PRIu64 ",\"blob_bytes\":%" PRIu64 ",\"output_va\":%" PRIu64
           ",\"ticket\":%u,\"kernarg\":", smoke_image.va, smoke_image.size - KFD_CODE_GUARD,
           smoke_output.va + PAYLOAD_OFFSET, ticket);
    print_words((const uint32_t *)gfx_args, KFD_KERNARG_SIZE / sizeof(uint32_t));
#endif
    if (!finish_line()) return -EIO;
    if (observed || wptr || rptr ||
        memcmp(words + count - sizeof expected / sizeof *expected, expected, sizeof expected))
        return -EPROTO;
#ifdef SMOKE
    if (ticket) return -EPROTO;
    int64_t rc = smoke_validate(0);
    if (rc) return rc;
#endif
    // G attests the supervisor audited the entire stream, not just its final fence.
    approved = authorized('G');
    return approved ? 0 : -ECANCELED;
}

static int64_t initialize(int argc, char **argv) {
    if (argc != 3 || !valid_bdf(argv[1]) || argv[2][strspn(argv[2], "0123456789")])
        return -EINVAL;
    errno = 0;
    requested = strtoull(argv[2], NULL, 10);
    if (errno || !(uint32_t)requested || !(requested >> 32)) return -EINVAL;
    struct stat st;
    if (fstat(STDIN_FILENO, &st) || !S_ISFIFO(st.st_mode) || !authorized('A')) return -ECANCELED;
    return kfd_init(argv[1]);
}

int main(int argc, char **argv) {
    uint64_t seq = 0, observed = 0, wptr = 0, tail = 0;
    uint32_t rptr = 0;
    int64_t close_rc = 0;
#ifdef SMOKE
    uint32_t output[OUTPUT_DW], ticket = 0;
    bool acquired = false, guards_ok = false;
#endif
    approved = false;
    // A closed supervisor pipe must abort the batch, not interrupt cleanup.
    int64_t rc = signal(SIGPIPE, SIG_IGN) == SIG_ERR ? -errno : initialize(argc, argv);
    if (!rc) {
#ifdef SMOKE
        rc = smoke_prepare();
        if (!rc) rc = gfx_submit_smoke(&seq, requested, before);
#else
        rc = kfd_begin(0);
        if (!rc) rc = gfx_submit_fence(&seq, requested, before);
#endif
        if (!rc && (!approved || seq != requested)) rc = -EPROTO;
        if (!rc) rc = kfd_wait(seq);
#ifdef SMOKE
        ticket = read_ticket();
        if (!rc) {
            // Preserve acquired evidence across teardown, including mismatched words.
            acquired = true;
            memcpy(output, (const char *)smoke_output.cpu + PAYLOAD_OFFSET, sizeof output);
            rc = smoke_validate(1);
            guards_ok = !rc;
            if (!rc && ticket != 1) rc = -EPROTO;
        }
#endif
        observed = *(volatile uint64_t *)gfx_signal;
        wptr = *(volatile uint64_t *)gfx_wptr;
        rptr = *(volatile uint32_t *)gfx_rptr;
        tail = gfx_tail;
        close_rc = kfd_close();
    }
    printf("{\"phase\":\"result\",\"seq\":%" PRIu64 ",\"signal\":%" PRIu64 ",\"wptr\":%" PRIu64
           ",\"rptr\":%u,\"tail\":%" PRIu64 ",\"rc\":%" PRId64 ",\"close_rc\":%" PRId64
           ",\"stage\":%u,\"cleanup_stage\":%u,\"cleanup_errno\":%" PRId64,
           seq, observed, wptr, rptr, tail, rc, close_rc, kfd_error_stage,
           kfd_cleanup_stage, kfd_cleanup_errno);
#ifdef SMOKE
    printf(",\"ticket\":%u,\"guards_ok\":%s,\"output\":", ticket, guards_ok ? "true" : "false");
    print_words(output, acquired ? OUTPUT_DW : 0);
#endif
    return !finish_line() || rc || close_rc || kfd_error_stage || kfd_cleanup_stage ||
           kfd_cleanup_errno || seq != requested || observed != requested ||
           wptr != PACKET_DW || tail != PACKET_DW;
}

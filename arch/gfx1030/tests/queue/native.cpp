#include "native.h"
#include "device.h"
#include <cerrno>
#include <cinttypes>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

extern "C" {
extern const gfx_device gfx_info;
extern const uint32_t gfx_queue_id, gfx_kfd_major, gfx_kfd_minor;
extern uint64_t gfx_ring, gfx_wptr, gfx_rptr, gfx_doorbell, gfx_signal, gfx_tail;
extern uint64_t gfx_args, gfx_eop, gfx_cwsr, gfx_hdp;
int n4_residency(uint64_t *resident_kib, uint64_t *requested_kib);
}

namespace native_test {
namespace {
constexpr uint64_t guard = 4096;
constexpr unsigned ring_dw = 131072;
static_assert(sizeof(q3_call) == 36 && KFD_KERNARG_SIZE == 64);

enum class Phase { initial, ready, idle, prepared, granted, failed, done };
Phase phase = Phase::initial;
const char *selector;
uint64_t seq, sessions, batches, in_session, tail, base_resident, base_requested;
unsigned launches;
const kfd_buffer *weights, *arena;
std::span<const q3_call> calls;

// Restore cout even on an early exit from the fixture harness.
struct Report {
    std::ofstream file;
    std::streambuf *original = nullptr;
    ~Report() {
        if (original) std::cout.rdbuf(original);
    }
} report;

void require(bool ok, const char *message) {
    if (!ok) {
        phase = Phase::failed;
        throw std::runtime_error(message);
    }
}

bool authorized(char expected) noexcept {
    char byte;
    return read(STDIN_FILENO, &byte, 1) == 1 && byte == expected;
}

bool valid_bdf(const char *s) {
    const char *hex = "0123456789abcdef";
    return s && strlen(s) == 12 && strspn(s, hex) == 4 && s[4] == ':' &&
           strspn(s + 5, hex) == 2 && s[7] == ':' && strspn(s + 8, hex) == 2 &&
           s[8] <= '1' && s[10] == '.' && s[11] >= '0' && s[11] <= '7';
}

bool data_mapping(const kfd_buffer &bo) {
    return bo.va && reinterpret_cast<uintptr_t>(bo.cpu) == bo.va &&
           bo.size > 2 * guard && bo.size - 2 * guard <= UINT32_MAX;
}

uint64_t rounded_kib(const kfd_buffer &bo) noexcept {
    return ((bo.size + 4095) / 4096) * 4;
}

uint64_t load64(uint64_t va) noexcept { return *reinterpret_cast<volatile uint64_t *>(va); }
uint32_t load32(uint64_t va) noexcept { return *reinterpret_cast<volatile uint32_t *>(va); }

bool flushed() noexcept { return fflush(stdout) == 0 && !ferror(stdout); }
} // namespace

void start(const char *device, const char *first) {
    const char *path = getenv("PLASM_NATIVE_REPORT");
    require(phase == Phase::initial && path && *path && valid_bdf(device) && first &&
            !first[strspn(first, "0123456789")], "invalid native supervisor arguments");
    errno = 0;
    seq = strtoull(first, nullptr, 10);
    require(!errno && (seq >> 32) && uint32_t(seq) == 1, "invalid first native sequence");
    struct stat st;
    require(signal(SIGPIPE, SIG_IGN) != SIG_ERR && !fstat(STDIN_FILENO, &st) &&
            S_ISFIFO(st.st_mode) && authorized('A'), "native startup not authorized");
    report.file.open(path);
    require(report.file.is_open(), "cannot open native report");
    report.original = std::cout.rdbuf(report.file.rdbuf());
    selector = device;
    phase = Phase::ready;
}

const char *bdf() {
    require(phase == Phase::ready, "native session not authorized");
    return selector;
}

void baseline() {
    require(phase == Phase::ready && !gfx_tail && !n4_residency(&base_resident, &base_requested),
            "missing native queue or VRAM baseline");
    tail = in_session = 0;
    phase = Phase::idle;
}

uint64_t prepare(const kfd_buffer &w, const kfd_buffer &a, std::span<const q3_call> batch) {
    require(phase == Phase::idle && uint32_t(seq) && !batch.empty() && batch.size() <= 512 &&
            data_mapping(w) && data_mapping(a) && !(a.size % 4), "invalid native batch");
    weights = &w;
    arena = &a;
    calls = batch;
    phase = Phase::prepared;
    return seq;
}

// Called by NASM before publication. Only the supervisor can grant this exact
// frame; a partially written frame or denied grant cannot be retried.
extern "C" int64_t before(const uint32_t *words, uint64_t count) noexcept {
    if (phase != Phase::prepared) return -EPROTO;
    phase = Phase::failed;
    if (count < 65 || count > 57 * 512 + 8 || (count - 8) % 57) return -EPROTO;
    launches = unsigned((count - 8) / 57);
    const unsigned offset = tail % ring_dw;
    const unsigned remaining = ring_dw - offset;
    const unsigned pad = remaining < 64 * launches + 16 ? remaining : 0;
    if (launches < calls.size() || launches > 2 * calls.size() || gfx_tail != tail ||
        reinterpret_cast<uintptr_t>(words) != gfx_ring + 4 * (pad ? 0 : offset)) return -EPROTO;
    for (unsigned i = 0; i < pad; ++i)
        if (load32(gfx_ring + 4 * (offset + i)) != 0xffff1000u) return -EPROTO;

    uint64_t resident, requested;
    const int rc = n4_residency(&resident, &requested);
    if (rc) return rc;
    if (resident < base_resident || requested < base_requested) return -ENOSPC;
    resident -= base_resident;
    requested -= base_requested;
    const uint64_t needed = rounded_kib(*weights) + rounded_kib(*arena);
    if (resident < needed || requested < needed) return -ENOSPC;

    const uint64_t observed = load64(gfx_signal), wptr = load64(gfx_wptr);
    const uint32_t ticket = load32(gfx_signal + 64), rptr = load32(gfx_rptr);
    if (observed || ticket || wptr != tail) return -EPROTO;
    printf("{\"phase\":\"before\",\"seq\":%" PRIu64 ",\"launches\":%u,\"calls\":%zu,\"pad\":%u,"
           "\"resident_kib\":%" PRIu64 ",\"requested_kib\":%" PRIu64 ",\"hdp_va\":%" PRIu64
           ",\"signal_va\":%" PRIu64 ",\"signal\":%" PRIu64 ",\"ticket\":%u,\"wptr\":%" PRIu64
           ",\"rptr\":%u,\"ptrs_va\":%" PRIu64 ",\"args_va\":%" PRIu64 ",\"eop_va\":%" PRIu64
           ",\"cwsr_va\":%" PRIu64 ",\"ring_va\":%" PRIu64 ",\"ring_bytes\":%u,\"queue_id\":%u,"
           "\"gpu_id\":%u,\"minor\":%u,\"cwsr_size\":%u,\"ctl_stack_size\":%u,\"cwsr_total\":%u,"
           "\"kfd_major\":%u,\"kfd_minor\":%u,\"doorbell_va\":%" PRIu64 ",\"weights_va\":%" PRIu64
           ",\"arena_va\":%" PRIu64 ",\"weight_bytes\":%" PRIu64 ",\"arena_floats\":%" PRIu64 ",\"code\":[",
           seq, launches, calls.size(), pad, resident, requested, gfx_hdp, gfx_signal, observed,
           ticket, wptr, rptr, gfx_wptr, gfx_args, gfx_eop, gfx_cwsr, gfx_ring, ring_dw * 4,
           gfx_queue_id, gfx_info.gpu_id, gfx_info.drm_minor, gfx_info.cwsr_size,
           gfx_info.ctl_stack_size, gfx_info.cwsr_total, gfx_kfd_major, gfx_kfd_minor,
           gfx_doorbell, weights->va + guard, arena->va + guard, weights->size - 2 * guard,
           (arena->size - 2 * guard) / 4);
    for (unsigned i = 0; i < 9; ++i) printf("%s%" PRIu64, i ? "," : "", q3_images[i].va);
    printf("],\"blobs\":[");
    for (unsigned i = 0; i < 9; ++i)
        printf("%s%" PRIu64, i ? "," : "", q3_images[i].size - KFD_CODE_GUARD);
    if (puts("]}") < 0 || ferror(stdout) ||
        fwrite(calls.data(), sizeof(q3_call), calls.size(), stdout) != calls.size() ||
        fwrite(reinterpret_cast<const void *>(gfx_args), KFD_KERNARG_SIZE, launches, stdout) != launches ||
        fwrite(words, sizeof(*words), count, stdout) != count || !flushed()) return -EIO;
    if (!authorized('G')) return -ECANCELED;
    tail += pad + count;
    phase = Phase::granted;
    return 0;
}

void acquired() {
    require(phase == Phase::granted, "native batch was not granted");
    const uint64_t observed = load64(gfx_signal), wptr = load64(gfx_wptr);
    const uint32_t ticket = load32(gfx_signal + 64);
    require(observed == seq && ticket == launches && wptr == tail && gfx_tail == tail,
            "native completion mismatch");
    printf("{\"phase\":\"acquired\",\"seq\":%" PRIu64 ",\"signal\":%" PRIu64 ",\"ticket\":%u,"
           "\"wptr\":%" PRIu64 ",\"tail\":%" PRIu64 ",\"rptr\":%u,\"guards_ok\":true}\n",
           seq, observed, ticket, wptr, gfx_tail, load32(gfx_rptr));
    require(flushed(), "cannot report native completion");
    ++seq;
    ++in_session;
    ++batches;
    phase = Phase::idle;
}

void closed() {
    require(phase == Phase::idle && in_session && !kfd_cleanup_errno && !kfd_error_stage &&
            !kfd_cleanup_stage, "unclean native queue close");
    printf("{\"phase\":\"closed\",\"batches\":%" PRIu64 "}\n", in_session);
    require(flushed(), "cannot report native close");
    ++sessions;
    phase = Phase::ready;
}

void done() {
    require(phase == Phase::ready && sessions && batches, "incomplete native run");
    std::cout.flush();
    const bool good = std::cout.good();
    std::cout.rdbuf(report.original);
    report.original = nullptr;
    report.file.close();
    require(good && report.file.good(), "cannot finish native report");
    printf("{\"phase\":\"done\",\"sessions\":%" PRIu64 ",\"batches\":%" PRIu64 "}\n", sessions, batches);
    require(flushed(), "cannot report native run");
    phase = Phase::done;
}
} // namespace native_test

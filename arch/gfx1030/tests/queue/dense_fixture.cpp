// Offline only. Link the shipping validator, dispatcher, queue and PM4 with
// tests/queue/sys.asm. No device, KFD runtime or live syscall entry point.
#include "engines/qwen3/dispatch.h"
#include "engine.hpp"

#include <bit>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <source_location>
#include <sys/mman.h>
#include <sys/syscall.h>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
    std::exit(1); \
} } while (0)

using rdna2::Args;
using rdna2::Op;
using rdna2::U;
using enum rdna2::Op;

struct Record {
    uint64_t weights, arena;
    U args[8], reserved[4];
};
static_assert(sizeof(Record) == KFD_KERNARG_SIZE && sizeof(q3_call) == 36);

extern "C" {
U gfx_state, kfd_error_stage;
uint64_t gfx_seq, gfx_tail;
U *gfx_ring, *gfx_rptr;
uint64_t *gfx_wptr, *gfx_signal, *gfx_doorbell;
Record *gfx_args;
int64_t gfx_emit_dense(const kfd_launch *);
int64_t gfx_submit_dense(uint64_t *, uint64_t, int64_t (*)(const U *, uint64_t));
}

namespace {
constexpr U page = 4096, ring = 131072, slots = 512, idle = 1, exclusive = 5;
constexpr U stride = 57, fence = 8, untouched = 0xa5a5a5a5;
constexpr U vocab = 151936, cache = 2048 * 8 * 128, floats = 4096 + 2 * cache;
constexpr U bytes = 32 + vocab * (1024 / 32) * 34;
constexpr uint64_t first = 0x12345678abcdef01ULL;
constexpr const char *names[] = {"embed", "gemv", "norm", "rope", "attention", "add",
                                 "swiglu", "argmax_s1", "argmax_s2"};

constexpr q3_call call(Op op, Args a) {
    return {U(op), {a.dst, a.x, a.y, a.w, a.n, a.m, a.pos, a.aux}};
}

// One of each, including the last tied row, last inclusive KV time and
// vectors ending at the last payload float. Argmax depends on both stages.
constexpr q3_call sample[] = {
    call(Embed, Args::embedding(floats - 1024, 32, vocab - 1, 1024)),
    call(Gemv, {.dst = floats - vocab, .x = 8, .w = 32, .n = 1024, .m = vocab}),
    call(Norm, {.dst = 0, .x = 0, .w = 32, .n = 128, .m = 16}),
    call(Rope, {.dst = 0, .x = 0, .n = 128, .m = 16, .pos = 2047}),
    call(Attention, Args::attention(2048, 0, 4096, 4096 + cache, 2047, 16, 8, 128)),
    call(Add, {.dst = 8, .x = 8, .y = 265, .n = 257}),
    call(Swiglu, {.dst = 3072, .x = 0, .y = 3072, .n = 3072}),
    call(Argmax, {.dst = 0, .x = floats - vocab, .n = vocab, .m = 128}),
};

// Sparse private mappings with inaccessible pages on either side. Only
// images, queue storage and doorbell are ever touched by the CPU runtime.
template<class T> T *mapping(size_t count) {
    size_t size = (count * sizeof(T) + page - 1) & ~size_t(page - 1);
    auto p = static_cast<char *>(mmap(nullptr, size + 2 * page, PROT_NONE,
                                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    CHECK(p != MAP_FAILED && !mprotect(p + page, size, PROT_READ | PROT_WRITE));
    return reinterpret_cast<T *>(p + page);
}

kfd_buffer buffer(size_t size) {
    auto p = mapping<unsigned char>(size);
    return {uintptr_t(p), size, p};
}

kfd_buffer images[9], weights, arena;
U loaded, weight_domain = KFD_VRAM, arena_domain = KFD_VRAM;

void setup() {
    gfx_state = idle;
    gfx_ring = mapping<U>(ring);
    gfx_args = mapping<Record>(slots);
    gfx_signal = mapping<uint64_t>(page / 8);
    gfx_wptr = mapping<uint64_t>(1);
    gfx_rptr = mapping<U>(1);
    gfx_doorbell = mapping<uint64_t>(1);
    weights = buffer(bytes + 2 * page);
    arena = buffer(4 * floats + 2 * page);
    CHECK(!q3_load() && loaded == 9 && !q3_check_images());
    for (U i = 0; i < loaded; ++i) {
        std::string path = std::string("build/k_") + names[i] + ".bin";
        auto fp = std::fopen(path.c_str(), "rb");
        unsigned char blob[page];
        CHECK(fp);
        size_t size = std::fread(blob, 1, page, fp);
        CHECK(size > 256 && std::fgetc(fp) == EOF && !std::ferror(fp) && !std::fclose(fp));
        auto p = static_cast<unsigned char *>(q3_images[i].cpu);
        CHECK(q3_images[i].size == size + page && !std::memcmp(p, blob, size));
        CHECK(std::all_of(p + size, p + size + page, [](auto b) { return b == 0; }));
    }
}

void validate(q3_call c, bool valid, uint64_t w = bytes, uint64_t a = floats,
              std::source_location where = std::source_location::current()) {
    if (q3_validate(&c, w, a) != (valid ? 0 : -EINVAL)) {
        std::fprintf(stderr, "%s:%u: unexpected validation result for op %u\n",
                     where.file_name(), where.line(), c.op);
        std::exit(1);
    }
}

enum Field : U { dst, x, y, w, n, m, pos, aux };

q3_call change(Op op, U field, U value) {
    auto c = sample[U(op)];
    c.args[field] = value;
    return c;
}

void validation() {
    constexpr U used[] = {0x59, 0x3b, 0x3b, 0x73, 0xff, 0x17, 0x17, 0x33};
    CHECK(q3_validate(nullptr, bytes, floats) == -EINVAL);
    validate({8, {}}, false);
    validate({UINT32_MAX, {}}, false);
    for (auto c : sample) {
        validate(c, true);
        auto op = Op(c.op);
        for (U j = 0; j < 8; ++j)
            if (!(used[c.op] & (1u << j)))
                validate(change(op, j, 1), false);
        validate(change(op, n, 0), false);
        validate(change(op, n, UINT32_MAX), false);
        validate(change(op, dst, UINT32_MAX), false);
        if (c.args[m]) validate(change(op, m, 0), false);
        if (op != Embed) validate(change(op, x, UINT32_MAX), false);
    }
    validate(sample[U(Add)], false, 1ULL << 32);
    validate(sample[U(Add)], false, bytes, 1ULL << 30);
    for (auto op : {Embed, Gemv}) {
        validate(sample[U(op)], false, bytes - 1);
        validate(sample[U(op)], false, bytes, floats - 1);
        validate(change(op, n, 255), false);
        validate(change(op, w, 1), false);
        validate(change(op, w, 0xfffffffe), false, UINT32_MAX);
    }
    validate(change(Embed, pos, vocab), false, UINT32_MAX);
    validate(change(Embed, pos, UINT32_MAX), false);
    validate(change(Gemv, m, vocab + 1), false, UINT32_MAX, floats + 1);
    validate(change(Gemv, dst, 8), false);
    validate(change(Gemv, dst, 8 + 1023), false);
    for (U cols : {256u, 1024u, 2048u, 3072u}) {
        U size = 32 + 64 * (cols / 32) * 34;
        auto e = call(Embed, Args::embedding(8, 32, 63, cols));
        auto g = call(Gemv, {.dst = 8 + cols, .x = 8, .w = 32, .n = cols, .m = 64});
        validate(e, true, size, 8 + cols);
        validate(g, true, size, 8 + cols + 64);
        validate(e, false, size - 1);
        validate(g, false, size - 1);
    }
    validate(sample[U(Norm)], true, 32 + 128 * 4, 2048);
    validate(sample[U(Norm)], false, 32 + 128 * 4 - 1);
    validate(change(Norm, w, 2), false);
    validate(change(Norm, x, 2047), false);
    validate(change(Norm, n, 1024), false);
    validate(call(Norm, {.dst = 1024, .n = 1024, .m = 1}), true, 4096, 2048);
    validate(change(Rope, dst, 2048), false);
    validate(change(Rope, n, 127), false);
    for (auto op : {Rope, Attention}) {
        validate(change(op, pos, 2048), false, bytes, 2 * floats);
        validate(change(op, pos, UINT32_MAX), false);
        validate(change(op, m, 3), false);
    }
    validate(call(Attention, Args::attention(0, 512, 1024, 1152, 0, 8, 2, 64)), true, 32, 1280);
    validate(sample[U(Attention)], true, 32); // W is an arena offset, not a weight byte
    validate(sample[U(Attention)], false, bytes, floats - 1);
    validate(change(Attention, aux, 0), false);
    validate(change(Attention, aux, 3), false);
    validate(change(Attention, n, 64), false);
    for (U field : {y, w}) {
        validate(change(Attention, field, floats - cache + 1), false);
        validate(change(Attention, field, 4095), false);
        validate(change(Attention, field, UINT32_MAX), false);
    }
    validate(change(Attention, dst, 2047), false);
    for (auto op : {Add, Swiglu}) {
        Args a{.dst = 265, .x = 8, .y = 265, .n = 257};
        validate(call(op, a), true, 32, 522);
        a.dst = 8;
        validate(call(op, a), true, 32, 522);
        validate(call(op, a), false, 32, 521);
        for (U d : {7u, 9u, 264u, 266u}) {
            a.dst = d;
            validate(call(op, a), false);
        }
        validate(change(op, n, 3073), false);
    }
    validate(change(Argmax, n, vocab - 1), false);
    validate(change(Argmax, m, 127), false);
    validate(change(Argmax, x, 129), true, 32, vocab + 129);
    validate(change(Argmax, x, 128), false);
    validate(change(Argmax, dst, floats - vocab - 128), false);
    auto end = call(Argmax, {.dst = vocab, .n = vocab, .m = 128});
    validate(end, true, 32, vocab + 129);
    validate(end, false, 32, vocab + 128);
    --end.args[dst];
    validate(end, false);
}

struct Batch {
    std::span<const q3_call> calls;
    uint64_t old_tail, old_seq, sequence;
    U launches, pad;
    bool cancel, capture;
    U audits, ticks;
    U words() const { return launches * stride + fence; }
    uint64_t tail() const { return old_tail + pad + words(); }
} batch;

void protect(int mode) {
    CHECK(!mprotect(gfx_wptr, page, mode));
    CHECK(!mprotect(gfx_doorbell, page, mode));
}

void published(uint64_t tail, uint64_t seq) {
    CHECK(gfx_tail == tail && *gfx_wptr == tail && *gfx_doorbell == tail && gfx_seq == seq);
}

void poison_queue() {
    protect(PROT_READ);
    std::memset(gfx_args, 0xa5, slots * sizeof(Record));
    std::fill_n(gfx_ring, ring, untouched);
}

void fresh(uint64_t tail = ring - 1, uint64_t seq = first) {
    batch = {};
    gfx_state = idle;
    kfd_error_stage = 0;
    gfx_seq = *gfx_signal = seq;
    gfx_signal[8] = UINT64_MAX;
    *gfx_rptr = U(tail);
    protect(PROT_READ | PROT_WRITE);
    *gfx_wptr = *gfx_doorbell = gfx_tail = tail;
    poison_queue();
}

void dump(const char *label, const U *data, U count) {
    std::printf("%s", label);
    for (U i = 0; i < count; ++i) std::printf(" %08x", data[i]);
    std::putchar('\n');
}

// Independent golden words (same gfx103.json/pkt3.json pins as golden.h).
// The per-launch release/wait must reference the same one-based ticket,
// including the dependency between the two reductions of one Argmax call.
#define PAIR(v) U(v), U(uint64_t(v) >> 32)
void dispatch(const U *p, U slot, U kernel, U groups, const q3_call &c) {
    uint64_t image = q3_images[kernel].va, record = uintptr_t(gfx_args + slot);
    uint64_t sync = uintptr_t(gfx_signal) + 64, pgm = (image + 256) >> 8;
    U ticket = slot + 1;
    const U expected[] = {
        0xc0064900, 0x70f528, 0x23000000, PAIR(sync), ticket, 0, 0,
        0xc0053c00, 0x13, PAIR(sync), ticket, UINT32_MAX, 4,
        0xc0065800, 0, UINT32_MAX, 0xff, 0, 0, 10, 0xc3b1,
        0xc0067602, 0x204, 0, 0, 0, 32, 1, 1,
        0xc0027602, 0x20c, PAIR(pgm),
        0xc0027602, 0x212, 0x60ac0003, 0x84,
        0xc0017602, 0x215, 64,
        0xc0017602, 0x218, 0,
        0xc0017602, 0x228, 0,
        0xc0027602, 0x240, PAIR(record),
        0xc0031502, groups, 1, 1, 0x8045,
    };
    static_assert(std::size(expected) == stride);
    CHECK(!std::memcmp(p, expected, sizeof expected));
    const Record &r = gfx_args[slot];
    CHECK(r.weights == weights.va + page && r.arena == arena.va + page);
    CHECK(!std::memcmp(r.args, c.args, sizeof c.args));
    for (U value : r.reserved) CHECK(value == 0);
    if (batch.capture) {
        std::printf("k_%s op=%u ticket=%u grid=%ux1x1 local=32x1x1 image=%#" PRIx64
                    " entry=%#" PRIx64 " args=%#" PRIx64 " sync=%#" PRIx64 "\n",
                    names[kernel], c.op, ticket, groups, image, image + 256, record, sync);
        dump("record", std::bit_cast<std::array<U, 16>>(r).data(), 16);
        dump("pm4", p, stride);
    }
}

int64_t before(const U *p, uint64_t count) {
    CHECK(++batch.audits == 1 && gfx_state == exclusive);
    published(batch.old_tail, batch.old_seq);
    CHECK(!*gfx_signal && !U(gfx_signal[8]));
    U start = batch.old_tail % ring;
    CHECK(count == batch.words() && p == gfx_ring + (batch.pad ? 0 : start));
    if (batch.pad) CHECK(start + batch.pad == ring);
    CHECK(p + count <= gfx_ring + ring);
    for (U i = 0; i < ring; ++i) {
        if (batch.pad && i >= start) CHECK(gfx_ring[i] == 0xffff1000);
        else if (gfx_ring + i < p || gfx_ring + i >= p + count) CHECK(gfx_ring[i] == untouched);
    }
    U slot = 0;
    for (const auto &c : batch.calls) {
        U n = c.args[4], m = c.args[5];
        U groups = m;
        switch (Op(c.op)) {
        case Embed: groups = n / 32; break;
        case Add: case Swiglu: groups = (n + 31) / 32; break;
        case Gemv: case Norm: case Rope: case Attention: case Argmax: break;
        }
        dispatch(p + stride * slot, slot, c.op, groups, c);
        ++slot;
        if (Op(c.op) == Argmax) {
            dispatch(p + stride * slot, slot, 8, 1, c);
            ++slot;
        }
    }
    CHECK(slot == batch.launches);
    auto rest = reinterpret_cast<const unsigned char *>(gfx_args + slot);
    CHECK(std::all_of(rest, rest + (slots - slot) * sizeof(Record), [](auto b) { return b == 0xa5; }));
    U last[] = {0xc0064900, 0x70f528, 0x43000000, PAIR(uintptr_t(gfx_signal)), PAIR(batch.sequence), 0};
    CHECK(!std::memcmp(p + count - fence, last, sizeof last));
    if (batch.capture) {
        std::printf("signal=%#" PRIxPTR " seq=%#" PRIx64 " words=%" PRIu64 "\n",
                    uintptr_t(gfx_signal), batch.sequence, count);
        dump("fence", p + count - fence, fence);
    }
    if (batch.cancel) return -ECANCELED;
    protect(PROT_READ | PROT_WRITE);
    return 0;
}
#undef PAIR

void run(std::span<const q3_call> calls, U launches, U pad, bool cancel = false, bool capture = false) {
    uint64_t seq = gfx_seq ? gfx_seq + 1 : first;
    batch = {calls, gfx_tail, gfx_seq, seq, launches, pad, cancel, capture, 0, 0};
    int64_t rc = q3_run(calls.data(), calls.size(), &weights, &arena, seq, before);
    CHECK(batch.audits == 1 && gfx_state == idle);
    if (cancel) {
        CHECK(rc == -ECANCELED && !batch.ticks && kfd_error_stage == KFD_STAGE_SUBMIT);
        published(batch.old_tail, batch.old_seq);
    } else {
        CHECK(!rc && batch.ticks == 3 && *gfx_signal == seq && !kfd_error_stage);
        published(batch.tail(), seq);
    }
}

// A one-DW suffix forces kfd_begin to leave evidence (a NOP) even before
// the first emit. Protect both publication targets throughout every rejection.
void reject(const q3_call *calls, U count, const kfd_buffer &w, const kfd_buffer &a) {
    fresh();
    CHECK(q3_run(calls, count, &w, &a, first + 1, before) < 0);
    CHECK(!batch.audits && !batch.ticks && gfx_state == idle && !kfd_error_stage);
    published(ring - 1, first);
    CHECK(*gfx_signal == first && gfx_signal[8] == UINT64_MAX);
    CHECK(std::all_of(gfx_ring, gfx_ring + ring, [](U v) { return v == untouched; }));
}

void preflight() {
    reject(sample, 0, weights, arena);
    reject(nullptr, 1, weights, arena);
    q3_call late[] = {sample[0], sample[7], change(Attention, pos, 2048)};
    reject(late, 3, weights, arena);
    weight_domain = KFD_GTT;
    reject(sample, 1, weights, arena);
    weight_domain = KFD_VRAM;
    arena_domain = KFD_GTT;
    reject(sample, 1, weights, arena);
    arena_domain = KFD_VRAM;
    auto bad = weights;
    ++bad.size;
    reject(sample, 1, bad, arena);
    bad = arena;
    ++bad.size;
    reject(sample, 1, weights, bad);
    bad = arena;
    bad.cpu = weights.cpu;
    reject(sample + 5, 1, weights, bad);
    reject(sample + 5, 1, arena, arena);
    bad = arena;
    --bad.size;
    reject(sample + 5, 1, weights, bad);
    bad.size = 2 * page;
    reject(sample + 5, 1, weights, bad);

    // Even corruption in an unused image must fail before kfd_begin.
    auto &image = q3_images[8];
    size_t size = image.size - page;
    auto data = static_cast<unsigned char *>(image.cpu);
    for (size_t at : {size_t(0), size_t(256), size - 1, size, size + page - 1}) {
        data[at] ^= 1;
        CHECK(q3_check_images() < 0);
        reject(sample, 1, weights, arena);
        data[at] ^= 1;
    }
    std::swap(q3_images[0], image);
    CHECK(q3_check_images() < 0);
    reject(sample, 1, weights, arena);
    std::swap(q3_images[0], image);
    CHECK(!q3_check_images());
}

// Exercise the private role checks independently of the typed dispatcher.
// These malformed recordings must never reach the publication callback.
void invalid_launches() {
    Record args{weights.va + page, arena.va + page, {8, 8, 265, 0, 257}, {}};
    auto &image = q3_images[5];
    const kfd_launch launch{&image, image.size - page, 9, 32, &args};
    auto invalid = [](kfd_launch bad) {
        fresh(0);
        CHECK(!kfd_begin(1));
        CHECK(gfx_emit_dense(&bad) == -EINVAL && kfd_error_stage == KFD_STAGE_EMIT);
        CHECK(gfx_state == idle && gfx_ring[0] == untouched);
        published(0, first);
    };
    auto bad = launch;
    bad.groups_x = 0;
    invalid(bad);
    bad.groups_x = vocab + 1;
    invalid(bad);
    bad = launch;
    bad.local_x = 64;
    invalid(bad);
    bad = launch;
    --bad.blob_bytes;
    invalid(bad);
    bad = launch;
    bad.image = &images[5]; // Same owned BO, not a slot in the trusted table.
    invalid(bad);
    args.reserved[3] = 1;
    invalid(launch);
    args.reserved[3] = 0;
    fresh(0);
    uint64_t result = UINT64_MAX;
    CHECK(!kfd_begin(2) && !gfx_emit_dense(&launch));
    CHECK(gfx_submit_dense(&result, first + 1, before) == -EINVAL);
    CHECK(gfx_state == idle && !batch.audits && result == UINT64_MAX);
    published(0, first);
}

void queue_cases() {
    q3_call many[slots + 1];
    for (U i = 0; i <= slots; ++i)
        many[i] = call(Add, {.dst = i, .x = i, .y = 1024 + i, .n = 257});
    reject(many, slots + 1, weights, arena);
    many[0] = sample[7];
    reject(many, slots, weights, arena); // 512 calls, 513 launches
    fresh(0, 0);
    run({many, 480}, 481, 0);
    fresh(17, first);
    run({many, 511}, slots, 0);
    fresh((1ULL << 32) - 79);
    run({sample + 5, 1}, 1, 79); // packet fits; reservation does not
    fresh(ring - 144);
    run({sample + 7, 1}, 2, 0); // exact reservation
    fresh(ring - 1);
    run(sample, 9, 1, true);
    for (uint64_t seq : {uint64_t(0), first - 1, first, first + 1}) {
        fresh();
        CHECK(q3_run(sample, 1, &weights, &arena, seq, seq > first ? nullptr : before) < 0);
        CHECK(!batch.audits && !batch.ticks && gfx_state == idle);
        published(ring - 1, first);
    }
    fresh(ring - 1);
    *gfx_rptr = 80; // used + padding + 80 DW would leave no empty word
    CHECK(q3_run(sample, 1, &weights, &arena, first + 1, before) == -EAGAIN);
    CHECK(kfd_error_stage == KFD_STAGE_BEGIN && gfx_ring[ring - 1] == untouched);
    published(ring - 1, first);
    fresh(ring - 1);
    *gfx_rptr = 81;
    run({sample, 1}, 1, 1);
}

} // namespace

#include "model_fixture.inc"

extern "C" int64_t kfd_alloc(uint64_t size, U flags, kfd_buffer *out) {
    CHECK(gfx_state == idle && loaded < 9 && flags == (KFD_GTT | KFD_EXEC));
    CHECK(size > page + 256 && size <= 2 * page);
    *out = images[loaded++] = buffer(size);
    std::memset(out->cpu, 0xa5, size);
    return 0;
}

extern "C" int64_t gfx_image_owned(const kfd_buffer *b) {
    for (U i = 0; i < loaded; ++i)
        if (b && b->cpu == images[i].cpu && b->va == images[i].va && b->size == images[i].size)
            return 0;
    return -EINVAL;
}

extern "C" int64_t gfx_data_owned(uint64_t va, uint64_t size, U flags) {
    CHECK(flags == KFD_VRAM);
    auto contains = [&](kfd_buffer b) {
        return size && size <= b.size && va >= b.va && va - b.va <= b.size - size;
    };
    return (weight_domain == flags && contains(weights)) || (arena_domain == flags && contains(arena))
        ? 0 : -EINVAL;
}

extern "C" long test_sys(long nr, long clock, long output, long, long, long, long) {
    CHECK(nr == SYS_clock_gettime && clock == CLOCK_MONOTONIC && batch.audits == 1);
    CHECK(++batch.ticks <= 3);
    published(batch.tail(), batch.sequence);
    *reinterpret_cast<timespec *>(output) = {10, long(batch.ticks)};
    // Make RPTR current and match only the low half first. A proper wait
    // must poll again for the full sequence and check the deadline.
    *gfx_rptr = U(gfx_tail);
    *gfx_signal = batch.ticks == 1 ? U(gfx_seq) : gfx_seq;
    return 0;
}

int main(int argc, char **argv) {
    bool capture = argc == 2 && !std::strcmp(argv[1], "--capture");
    bool capture_model = argc == 2 && !std::strcmp(argv[1], "--capture-model");
    CHECK(argc == 1 || capture || capture_model);
    setup();
    validation();
    preflight();
    invalid_launches();
    queue_cases();
    fresh(0, 0);
    run(sample, 9, 0, false, capture);
    model_cases(capture_model);
    CHECK(!std::fflush(stdout) && !std::ferror(stdout));
}

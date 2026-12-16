#include "gfx1030.hpp"

#include "engines/qwen3/dispatch.h"
#include "tests/queue/native.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <system_error>
#include <emmintrin.h>

extern "C" {
int64_t gfx_hdp_init(void);
int64_t gfx_hdp_flush(uint64_t guard_va);
extern uint64_t gfx_signal;
}

namespace rdna2 {
namespace {

constexpr size_t guard = 4096;
constexpr unsigned char canary = 0xa5;

void check(int64_t result, const char *operation) {
    if (result)
        throw std::system_error(int(-result), std::generic_category(), operation);
}

unsigned char *payload(const kfd_buffer &buffer) {
    return static_cast<unsigned char *>(buffer.cpu) + guard;
}

void allocate(kfd_buffer &buffer, size_t bytes) {
    check(kfd_alloc(bytes + 2 * guard, KFD_VRAM, &buffer), "allocate resident VRAM");
    std::memset(buffer.cpu, canary, guard);
    std::memset(payload(buffer) + bytes, canary, guard);
}

void check_guards(const kfd_buffer &buffer) {
    const auto *first = static_cast<const volatile unsigned char *>(buffer.cpu);
    const auto *last = first + buffer.size - guard;
    for (size_t i = 0; i < guard; ++i)
        if (first[i] != canary || last[i] != canary)
            throw std::runtime_error("gfx1030 VRAM guard mismatch");
}

bool close_runtime() noexcept {
    _mm_sfence(); // The last finish may have exposed writable WC storage.
    const int64_t result = kfd_close();
    if (!result && !kfd_cleanup_errno)
        return true;
    std::fprintf(stderr, "gfx1030 teardown failed: close=%lld cleanup=%lld\n",
                 static_cast<long long>(result), static_cast<long long>(kfd_cleanup_errno));
    return false;
}

class Gfx1030 final : public Backend {
    enum class State { idle, recording, failed };
    State state = State::idle;
    kfd_buffer weights{}, arena{};
    std::vector<q3_call> calls;
    U launches = 0;

  public:
    Gfx1030(const Model &model, U arena_size) {
        if (model.weights.empty() || model.weights.size() > UINT32_MAX || !arena_size ||
            arena_size > UINT32_MAX / sizeof(float))
            throw std::invalid_argument("invalid gfx1030 payload size");
        calls.reserve(481);
        // Failed init unwinds itself. In particular, EBUSY belongs to another session.
        check(kfd_init(native_test::bdf()), "initialize KFD session");
        try {
            check(gfx_hdp_init(), "qualify HDP mapping");
            native_test::baseline();
            allocate(weights, model.weights.size());
            allocate(arena, arena_size * sizeof(float));
            check(q3_load(), "load gfx1030 kernels");
            std::memcpy(payload(weights), model.weights.data(), model.weights.size());
        } catch (...) {
            close_runtime();
            throw;
        }
    }

    Gfx1030(const Gfx1030 &) = delete;
    Gfx1030 &operator=(const Gfx1030 &) = delete;

    ~Gfx1030() override {
        const bool clean = close_runtime();
        // Preserve the original failure; the protocol may still be awaiting acquisition.
        if (std::uncaught_exceptions())
            return;
        if (!clean || state == State::failed)
            std::terminate();
        native_test::closed();
    }

    void begin() override {
        if (state != State::idle)
            throw std::logic_error("gfx1030 backend not idle");
        calls.clear();
        launches = 0;
        state = State::recording;
    }

    void run(Op op, Args a) override {
        if (state != State::recording)
            throw std::logic_error("gfx1030 run outside batch");
        state = State::failed;
        launches += op == Op::Argmax ? 2 : 1;
        if (launches > 512)
            throw std::length_error("gfx1030 batch exceeds queue capacity");
        calls.push_back({U(op), {a.dst, a.x, a.y, a.w, a.n, a.m, a.pos, a.aux}});
        state = State::recording;
    }

    std::span<float> finish() override {
        if (state != State::recording)
            throw std::logic_error("gfx1030 finish outside batch");
        state = State::failed;
        if (!calls.empty()) {
            _mm_sfence();
            check(gfx_hdp_flush(weights.va), "publish VRAM writes");
            const uint64_t seq = native_test::prepare(weights, arena, calls);
            check(q3_run(calls.data(), U(calls.size()), &weights, &arena, seq, native_test::before),
                  "dispatch gfx1030 batch");
            // q3_run has acquired the exact fence. Invalidate before reading any result.
            _mm_mfence();
            check(gfx_hdp_flush(weights.va), "acquire VRAM writes");
            if (*reinterpret_cast<volatile U *>(gfx_signal + 64) != launches)
                throw std::runtime_error("gfx1030 completion ticket mismatch");
            check_guards(weights);
            check_guards(arena);
            check(q3_check_images(), "check gfx1030 kernel images");
            native_test::acquired();
        }
        state = State::idle;
        return {reinterpret_cast<float *>(payload(arena)), (arena.size - 2 * guard) / sizeof(float)};
    }
};

} // namespace

std::unique_ptr<Backend> make_gfx1030(const Model &model, U arena_size) {
    return std::make_unique<Gfx1030>(model, arena_size);
}

} // namespace rdna2

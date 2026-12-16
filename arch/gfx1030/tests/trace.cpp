// Model-free graph parity. Link Session and the runner's graph, not a GPU backend.
#include "engine.hpp"
#include "engines/qwen3/dispatch.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using rdna2::U;

extern "C" {
int64_t q3_graph(U token, U position, U context, U greedy, const U *offsets, q3_call *calls);
int64_t q3_arena_floats(U context);
extern const U q3_logits_offset, q3_scratch_offset;
}

namespace {
using namespace rdna2;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
    std::exit(1); \
} } while (0)

static_assert(sizeof(q3_call) == 36);
constexpr U full = 479, logits = 2 * dim, cache = logits + vocab;
using Offsets = std::array<U, 310>;

// Bind the flat tensor ABI independently of the generated graph. Start at a
// nonzero offset so even a dropped embedding binding changes the trace.
Model layout(Offsets &offsets) {
    Model model{};
    U index = 0, end = 32;
    auto tensor = [&](U cols, U rows = 0) {
        U offset = end;
        end += rows ? cols / 32 * 34 * rows : cols * sizeof(float);
        offsets.at(index++) = offset;
        return offset;
    };
    model.embedding = tensor(dim, vocab);
    model.output_norm = tensor(dim);
    for (Layer &b : model.blocks) {
        b.attn_norm = tensor(dim);
        b.q = tensor(dim, heads * width);
        b.k = tensor(dim, kv_heads * width);
        b.v = tensor(dim, kv_heads * width);
        b.q_norm = tensor(width);
        b.k_norm = tensor(width);
        b.o = tensor(heads * width, dim);
        b.ffn_norm = tensor(dim);
        b.gate = tensor(dim, hidden);
        b.up = tensor(dim, hidden);
        b.down = tensor(hidden, dim);
    }
    CHECK(index == offsets.size());
    return model;
}

// Only the result prefix is accessed on the host. Don't allocate a KV cache
// or weight data just to record the maximum-context step.
std::array<float, cache> results;
std::array<q3_call, full + 1> expected;
U count, arena_size;

class Recording final : public Backend {
    void begin() override { count = 0; }

    void run(Op op, Args a) override {
        expected.at(count++) = {U(op), {a.dst, a.x, a.y, a.w, a.n, a.m, a.pos, a.aux}};
    }

    std::span<float> finish() override { return results; }
};

std::unique_ptr<Backend> record(const Model &, U size) {
    arena_size = size;
    return std::make_unique<Recording>();
}

// One guard call on either side of the largest legal output. A full step
// must also leave the optional Argmax slot untouched; errors write nothing.
void compare(const Offsets &offsets, U token, U pos, U context, U greedy, U n) {
    std::array<q3_call, full + 3> buffer;
    std::memset(buffer.data(), 0xa5, sizeof buffer);
    q3_call guard;
    std::memset(&guard, 0xa5, sizeof guard);
    const auto got = q3_graph(token, pos, context, greedy, offsets.data(), buffer.data() + 1);
    CHECK(n ? got == n : got < 0);
    for (U i = 0; i < buffer.size(); ++i) {
        const auto &want = i && i <= n ? expected[i - 1] : guard;
        if (std::memcmp(&buffer[i], &want, sizeof want)) {
            std::fprintf(stderr, "trace mismatch: context=%u pos=%u token=%u greedy=%u "
                                 "call=%d (expected %u calls)\n",
                         context, pos, token, greedy, int(i) - 1, n);
            std::exit(1);
        }
    }
}

// Both emitters share a layout definition. Independently anchor the last
// layer's final value projection at the very end of the allocated KV cache.
void check_last_slot(U context) {
    constexpr U row = kv_heads * width;
    auto calls = std::span(expected).first(count);
    auto attention = std::find_if(calls.rbegin(), calls.rend(),
                                  [](const auto &c) { return c.op == U(Op::Attention); });
    CHECK(attention != calls.rend());
    CHECK(attention->args[2] == arena_size - 2 * context * row);
    CHECK(attention->args[3] == arena_size - context * row);
    CHECK(attention->args[6] == context - 1);
    auto value = std::find_if(attention, calls.rend(),
                              [](const auto &c) { return c.op == U(Op::Gemv); });
    CHECK(value != calls.rend());
    CHECK(value->args[0] == arena_size - row && value->args[5] == row);
}

void exercise(const Model &model, const Offsets &offsets, U context) {
    Session session(model, context, record);
    CHECK(arena_size == cache + 2 * layers * context * kv_heads * width);
    CHECK(q3_arena_floats(context) == arena_size);
    for (U greedy : {0u, 1u}) {
        session.reset();
        for (U pos = 0; pos < context; ++pos) {
            const U token = pos + 1 == context ? vocab - 1 : (pos * 7919) % vocab;
            CHECK(session.position() == pos);
            if (greedy) {
                results[q3_scratch_offset] = float(pos + 1);
                CHECK(session.step_greedy(token) == pos + 1);
                CHECK(expected.back().op == U(Op::Argmax));
                CHECK(expected.back().args[0] == q3_scratch_offset);
                CHECK(expected.back().args[1] == q3_logits_offset);
            } else {
                auto output = session.step(token);
                CHECK(output.size() == vocab && output.data() == results.data() + q3_logits_offset);
            }
            CHECK(session.position() == pos + 1 && count == full + greedy);
            CHECK(expected[full - 1].op == U(Op::Gemv));
            CHECK(expected[full - 1].args[0] == q3_logits_offset);
            CHECK(expected[full - 1].args[3] == model.embedding);
            if (pos + 1 == context)
                check_last_slot(context);
            compare(offsets, token, pos, context, greedy, count);
        }
        compare(offsets, 0, context, context, greedy, 0);
        compare(offsets, 0, UINT32_MAX, context, greedy, 0);
        compare(offsets, vocab, 0, context, greedy, 0);
        compare(offsets, UINT32_MAX, 0, context, greedy, 0);
    }
}
} // namespace

int main() {
    Offsets offsets;
    const auto model = layout(offsets);
    CHECK(q3_logits_offset == logits && q3_scratch_offset == 0);
    for (U context : {1u, 2u, 128u, 2048u})
        exercise(model, offsets, context);
    for (U context : {0u, 2049u, UINT32_MAX}) {
        CHECK(q3_arena_floats(context) < 0);
        compare(offsets, 0, 0, context, 0, 0);
    }
    for (U greedy : {2u, UINT32_MAX})
        compare(offsets, 0, 0, 1, greedy, 0);
    std::puts("Qwen3 graph: full and greedy Session traces match through context 2048");
}

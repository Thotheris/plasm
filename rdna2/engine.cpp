#include "engine.hpp"

#include <cmath>
#include <stdexcept>

namespace rdna2 {
namespace {

constexpr U query_size = heads * width, kv_size = kv_heads * width;
// Arena layout in floats. Query and attention output die before gate and up;
// the final tied projection can reuse all four vectors for its logits.
constexpr U residual = 0, work = residual + dim, logits = work + dim;
constexpr U query = logits, attention = query + query_size;
constexpr U gate = logits, up = gate + hidden;
constexpr U cache = logits + vocab;
static_assert(residual + 1 + argmax_groups <= work);
static_assert(attention + query_size <= cache && up + hidden <= cache);
static_assert(cache + 2ULL * layers * max_context * kv_size <= UINT32_MAX);

} // namespace

U Backend::finish_greedy(U logits, U scratch) {
    run(Op::Argmax, {.dst = scratch, .x = logits, .n = vocab, .m = argmax_groups});
    const float id = finish()[scratch];
    if (id == float(vocab))
        throw std::runtime_error("non-finite logit");
    return U(id);
}

Session::Session(const Model &model, U context, Factory factory) : model(model), capacity(context) {
    if (context == 0 || context > max_context)
        throw std::invalid_argument("context must be in 1..2048");
    if (!factory)
        throw std::invalid_argument("missing backend factory");
    backend = factory(model, cache + 2 * layers * context * kv_size);
    if (!backend)
        throw std::runtime_error("backend creation failed");
}

void Session::record_step(U token) {
    if (token >= vocab)
        throw std::out_of_range("token outside vocabulary");
    if (pos >= capacity)
        throw std::out_of_range("context full");

    auto gemv = [&](U dst, U x, U w, U n, U m) {
        backend->run(Op::Gemv, {.dst = dst, .x = x, .w = w, .n = n, .m = m});
    };
    auto normalize = [&](U w) {
        backend->run(Op::Norm, {.dst = work, .x = residual, .w = w, .n = dim, .m = 1});
    };
    auto rotate = [&](U x, U w, U count) {
        backend->run(Op::Norm, {.dst = x, .x = x, .w = w, .n = width, .m = count});
        backend->run(Op::Rope, {.dst = x, .x = x, .n = width, .m = count, .pos = pos});
    };
    auto add_projection = [&](U x, U w, U n) {
        gemv(work, x, w, n, dim);
        backend->run(Op::Add, {.dst = residual, .x = residual, .y = work, .n = dim});
    };

    backend->begin();
    backend->run(Op::Embed, Args::embedding(residual, model.embedding, token, dim));
    const U stride = capacity * kv_size;
    for (U i = 0; i < layers; ++i) {
        const Layer &b = model.blocks[i];
        const U keys = cache + 2 * i * stride, values = keys + stride;
        const U key = keys + pos * kv_size, value = values + pos * kv_size;

        normalize(b.attn_norm);
        gemv(query, work, b.q, dim, query_size);
        gemv(key, work, b.k, dim, kv_size);
        gemv(value, work, b.v, dim, kv_size);
        rotate(query, b.q_norm, heads);
        rotate(key, b.k_norm, kv_heads);
        backend->run(Op::Attention,
                     Args::attention(attention, query, keys, values, pos, heads, kv_heads, width));
        add_projection(attention, b.o, query_size);

        normalize(b.ffn_norm);
        gemv(gate, work, b.gate, dim, hidden);
        gemv(up, work, b.up, dim, hidden);
        backend->run(Op::Swiglu, {.dst = gate, .x = gate, .y = up, .n = hidden});
        add_projection(gate, b.down, hidden);
    }
    normalize(model.output_norm);
    gemv(logits, work, model.embedding, dim, vocab);
}

std::span<const float> Session::step(U token) {
    record_step(token);
    auto arena = backend->finish();
    ++pos;
    return arena.subspan(logits, vocab);
}

U Session::step_greedy(U token) {
    record_step(token);
    const U prediction = backend->finish_greedy(logits, residual);
    ++pos;
    return prediction;
}

void Session::reset() {
    pos = 0;
}
U Session::position() const {
    return pos;
}

U greedy(std::span<const float> logits) {
    if (logits.size() != vocab)
        throw std::invalid_argument("expected one logit per token");
    U best = 0;
    for (U i = 0; i < vocab; ++i) {
        if (!std::isfinite(logits[i]))
            throw std::runtime_error("non-finite logit");
        if (logits[i] > logits[best])
            best = i;
    }
    return best;
}

bool is_stop(U token) {
    return token == eos || token == eot;
}

} // namespace rdna2

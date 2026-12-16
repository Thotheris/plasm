#include "engine.hpp"
#include "qwen3_graph.hpp"

#include <cmath>
#include <stdexcept>

namespace rdna2 {
namespace graph {

static_assert(scratch + 1 + argmax_groups <= work);
static_assert(attention + query_size <= cache && up + hidden <= cache);
static_assert(cache + 1ULL * kv_per_pos * max_context <= UINT32_MAX);

} // namespace graph

U Backend::finish_greedy(U logits, U scratch) {
    graph::argmax(*this, logits, scratch);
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
    backend = factory(model, graph::cache + context * graph::kv_per_pos);
    if (!backend)
        throw std::runtime_error("backend creation failed");
}

void Session::record_step(U token) {
    if (token >= vocab)
        throw std::out_of_range("token outside vocabulary");
    if (pos >= capacity)
        throw std::out_of_range("context full");

    graph::record(*backend, model, token, pos, capacity);
}

std::span<const float> Session::step(U token) {
    record_step(token);
    auto arena = backend->finish();
    ++pos;
    return arena.subspan(graph::logits, vocab);
}

U Session::step_greedy(U token) {
    record_step(token);
    const U prediction = backend->finish_greedy(graph::logits, graph::scratch);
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

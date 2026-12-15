#include "tests/reference.hpp"
#include <omp.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace rdna2;
using Clock = std::chrono::steady_clock;
constexpr std::string_view prompt = "The capital of France is";
constexpr std::array<U, 5> expected{785, 6722, 315, 9625, 374};

U number(std::string_view text) {
    U value;
    auto end = text.data() + text.size();
    auto [ptr, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || ptr != end)
        throw std::invalid_argument("expected an unsigned 32-bit integer");
    return value;
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Case {
    std::string_view engine, backend;
    U pp, tg, reps, offset;
};

void measure(Case c, double load_ms, auto &session, auto encode, auto step, auto step_greedy) {
    // Both step APIs return synchronized, host-readable logits for the current position.
    auto forward = [&](std::span<const U> ids) {
        std::span<const float> scores;
        for (U pos = 0; pos < ids.size(); ++pos)
            scores = step(ids[pos], pos);
        return scores;
    };
    auto serial = [&](std::span<const U> ids) {
        session.reset();
        auto start = Clock::now();
        auto scores = forward(ids);
        double ms = elapsed_ms(start);
        return std::pair{1000.0 * ids.size() / ms, greedy(scores)};
    };
    struct First {
        double ttft_ms, first_step_ms;
        U id;
    };
    auto first = [&] {
        session.reset();
        auto start = Clock::now();
        auto ids = encode();
        if (ids.size() != expected.size())
            throw std::runtime_error("unexpected prompt length");
        forward(std::span(ids).first(expected.size() - 1));
        auto step_start = Clock::now();
        U id = step_greedy(ids.back(), expected.size() - 1);
        auto end = Clock::now();
        if (!std::ranges::equal(ids, expected) || id != 12095)
            throw std::runtime_error("unexpected prompt tokens or first prediction (expected Paris)");
        using Milliseconds = std::chrono::duration<double, std::milli>;
        return First{Milliseconds(end - start).count(), Milliseconds(end - step_start).count(), id};
    };
    serial(expected);
    first();

    std::cout << std::setprecision(12) << "{\"engine\":\"" << c.engine << "\",\"backend\":\"" << c.backend
              << "\",\"pp\":" << c.pp << ",\"tg\":" << c.tg << ",\"load_ms\":" << load_ms << ",\"samples\":[";
    std::vector<U> ids(c.pp + c.tg);
    for (U i = 0; i < c.reps; ++i) {
        U index = c.offset + i;
        std::mt19937 rng(index);
        std::uint64_t hash = 14695981039346656037ULL;
        for (U &id : ids) {
            id = rng() % eot; // Ordinary tokens only, PP followed by TG.
            hash = (hash ^ id) * 1099511628211ULL;
        }
        auto [pp_ts, pp_id] = serial(std::span(ids).first(c.pp));
        auto [tg_ts, tg_id] = serial(std::span(ids).last(c.tg));
        std::array<U, 5> generated;
        auto [ttft_ms, first_step_ms, first_id] = first();
        generated[0] = first_id;
        auto start = Clock::now();
        for (U j = 1; j < generated.size(); ++j) {
            if (is_stop(generated[j - 1]))
                throw std::runtime_error("greedy generation stopped before the fifth token");
            generated[j] = step_greedy(generated[j - 1], expected.size() + j - 1);
        }
        double greedy_ts = 1000.0 * (generated.size() - 1) / elapsed_ms(start);
        std::cout << (i ? "," : "") << "{\"index\":" << index << ",\"pp_ts\":" << pp_ts
                  << ",\"tg_ts\":" << tg_ts << ",\"ttft_ms\":" << ttft_ms << ",\"first_id\":" << first_id
                  << ",\"first_step_ms\":" << first_step_ms << ",\"greedy_ts\":" << greedy_ts
                  << ",\"generated\":[" << first_id;
        for (U id : std::span(generated).subspan(1))
            std::cout << ',' << id;
        std::cout << "],\"pp_id\":" << pp_id << ",\"tg_id\":" << tg_id << ",\"input_hash\":\"" << std::hex
                  << std::setfill('0') << std::setw(16) << hash << std::dec << "\"}";
    }
    std::cout << "]}\n";
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 8)
        throw std::invalid_argument("usage: bench MODEL plasm|llama cpu|vulkan PP TG REPS OFFSET");
    Case c{argv[2], argv[3], number(argv[4]), number(argv[5]), number(argv[6]), number(argv[7])};
    bool gpu = c.backend == "vulkan";
    if ((c.engine != "plasm" && c.engine != "llama") || (!gpu && c.backend != "cpu"))
        throw std::invalid_argument("expected plasm|llama and cpu|vulkan");
    if (!c.pp || !c.tg || std::max(c.pp, c.tg) > max_context)
        throw std::invalid_argument("PP and TG must be in 1..2048");
    if (!c.reps || c.reps - 1 > std::numeric_limits<U>::max() - c.offset)
        throw std::invalid_argument("REPS must be positive and sample indices must fit in uint32");
    U capacity = (std::max(c.pp, c.tg) + 255) / 256 * 256;
    omp_set_dynamic(0);
    omp_set_num_threads(8);
    auto start = Clock::now();
    if (c.engine == "plasm") {
        auto model = load_model(argv[1]);
        Tokenizer tokenizer(model);
        Session session(model, capacity, gpu ? make_vulkan : make_cpu);
        measure(
            c, elapsed_ms(start), session, [&] { return tokenizer.encode(prompt); },
            [&](U id, U) { return session.step(id); }, [&](U id, U) { return session.step_greedy(id); });
    } else {
        reference::Runtime runtime;
        reference::Oracle oracle(argv[1], gpu ? reference::amd_vulkan() : nullptr, capacity, false);
        auto encode = [&] {
            std::array<llama_token, prompt.size()> tokens;
            int n = llama_tokenize(oracle.dictionary, prompt.data(), prompt.size(), tokens.data(),
                                   tokens.size(), false, false);
            if (n != int(expected.size()))
                throw std::runtime_error("unexpected libllama prompt length");
            std::array<U, expected.size()> ids;
            std::copy_n(tokens.begin(), n, ids.begin());
            return ids;
        };
        measure(
            c, elapsed_ms(start), oracle, encode, [&](U id, U pos) { return oracle.step(id, pos); },
            [&](U id, U pos) { return greedy(oracle.step(id, pos)); });
    }
} catch (const std::exception &e) {
    std::cerr << "bench: " << e.what() << '\n';
    return 1;
}

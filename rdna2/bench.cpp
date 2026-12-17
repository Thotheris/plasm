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
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace rdna2;
using Clock = std::chrono::steady_clock;
constexpr std::string_view prompt = "The capital of France is";
constexpr std::array<U, 5> expected{785, 6722, 315, 9625, 374};
constexpr std::string_view rain = "What is rain?";
constexpr std::array<std::string_view, 6> topics{"the water cycle", "how bicycles work", "photosynthesis",
                                                 "the phases of the moon", "how bread rises",
                                                 "the history of printing"};

std::string question(U index) {
    std::string text = "Write a detailed 500-word explanation of ";
    text.append(topics.at(index));
    text += " for a curious student. Use concrete examples.";
    return text;
}

U number(std::string_view text) {
    U value;
    auto end = text.data() + text.size();
    auto [ptr, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || ptr != end)
        throw std::invalid_argument("expected an unsigned 32-bit integer");
    return value;
}

std::int64_t elapsed_ns(Clock::time_point start, Clock::time_point end = Clock::now()) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

std::uint64_t seed_inputs(U index, std::span<U> ids) {
    std::mt19937 rng(index);
    std::uint64_t hash = 14695981039346656037ULL;
    for (U &id : ids) {
        id = rng() % eot; // Ordinary tokens only, PP followed by TG.
        hash = (hash ^ id) * 1099511628211ULL;
    }
    return hash;
}

void print_ids(std::span<const U> ids) {
    std::cout << '[';
    for (std::size_t i = 0; i < ids.size(); ++i)
        std::cout << (i ? "," : "") << ids[i];
    std::cout << ']';
}

void print_hash(std::uint64_t hash) {
    std::cout << ",\"input_hash\":\"" << std::hex << std::setfill('0') << std::setw(16) << hash << std::dec << '"';
}

void panel(const char *path) {
    auto model = load_model(path);
    Tokenizer tokenizer(model);
    auto raw_ids = tokenizer.encode(prompt);
    auto rain_ids = tokenizer.encode(chat_prompt(rain), true);
    std::array<U, 512 + 128> serial;
    std::cout << '[';
    for (U i = 0; i < topics.size(); ++i) {
        auto user = question(i);
        auto hash = seed_inputs(i, serial);
        std::cout << (i ? "," : "") << "{\"index\":" << i << ",\"topic\":" << std::quoted(topics[i])
                  << ",\"user\":" << std::quoted(user) << ",\"raw_ids\":";
        print_ids(raw_ids);
        std::cout << ",\"rain_ids\":";
        print_ids(rain_ids);
        std::cout << ",\"prompt_ids\":";
        print_ids(tokenizer.encode(chat_prompt(user), true));
        std::cout << ",\"serial_ids\":";
        print_ids(serial);
        print_hash(hash);
        std::cout << '}';
    }
    std::cout << "]\n";
}

struct Case {
    std::string_view engine, backend;
    U pp, tg, reps, offset;
    bool n8;
};

void measure(Case c, std::int64_t load_ns, auto &session, auto encode, auto step, auto step_greedy) {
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
        auto ns = elapsed_ns(start);
        return std::pair{ns, greedy(scores)};
    };
    struct First {
        std::int64_t ttft_ns, first_step_ns;
        U id;
    };
    auto first = [&] {
        session.reset();
        auto start = Clock::now();
        auto ids = encode(prompt, false);
        if (ids.size() != expected.size())
            throw std::runtime_error("unexpected prompt length");
        forward(std::span(ids).first(expected.size() - 1));
        auto step_start = Clock::now();
        U id = step_greedy(ids.back(), expected.size() - 1);
        auto end = Clock::now();
        if (!std::ranges::equal(ids, expected) || id >= vocab)
            throw std::runtime_error("invalid raw prompt tokens or prediction");
        if (!c.n8 && id != 12095)
            throw std::runtime_error("unexpected first prediction (expected Paris)");
        return First{elapsed_ns(start, end), elapsed_ns(step_start, end), id};
    };
    auto feedback = [&](U position, std::span<U> output) {
        auto start = Clock::now();
        for (U j = 1; j < output.size(); ++j) {
            if (is_stop(output[j - 1]))
                throw std::runtime_error("greedy generation stopped before completing feedback");
            output[j] = step_greedy(output[j - 1], position++);
        }
        auto ns = elapsed_ns(start);
        if (output.back() >= vocab)
            throw std::runtime_error("prediction outside vocabulary");
        return ns;
    };
    auto chat = [&](std::string_view user, std::span<U> output) {
        session.reset();
        auto ids = encode(chat_prompt(user), true);
        if (ids.empty() || ids.size() + output.size() - 1 > c.pp)
            throw std::runtime_error("chat prompt does not fit context");
        forward(std::span(ids).first(ids.size() - 1));
        output.front() = step_greedy(ids.back(), ids.size() - 1);
        auto ns = feedback(ids.size(), output);
        return std::pair{ns, std::move(ids)};
    };
    session.reset();
    forward(expected);
    first();

    if (!c.n8)
        std::cout << std::setprecision(12) << "{\"engine\":\"" << c.engine << "\",\"backend\":\"" << c.backend
                  << "\",\"pp\":" << c.pp << ",\"tg\":" << c.tg << ",\"load_ms\":" << load_ns / 1e6 << ",\"samples\":[";
    std::vector<U> ids(c.pp + c.tg);
    for (U i = 0; i < c.reps; ++i) {
        U index = c.offset + i;
        auto hash = seed_inputs(index, ids);
        auto [pp_ns, pp_id] = serial(std::span(ids).first(c.pp));
        auto [tg_ns, tg_id] = serial(std::span(ids).last(c.tg));
        std::array<U, 5> generated;
        auto [ttft_ns, first_step_ns, first_id] = first();
        generated[0] = first_id;
        auto greedy_ns = feedback(expected.size(), generated);
        if (c.n8) {
            std::array<U, 5> warmup;
            chat(rain, warmup);
            std::array<U, 129> reply;
            auto [decode_ns, prompt_ids] = chat(question(index), reply);
            std::cout << "{\"engine\":\"" << c.engine << "\",\"index\":" << index << ",\"timings_ns\":{\"load\":"
                      << load_ns << ",\"pp\":" << pp_ns << ",\"tg\":" << tg_ns << ",\"ttft\":" << ttft_ns
                      << ",\"first_step\":" << first_step_ns << ",\"greedy\":" << greedy_ns << ",\"decode\":"
                      << decode_ns << "},\"prompt_ids\":";
            print_ids(prompt_ids);
            std::cout << ",\"generated\":";
            print_ids(reply);
            std::cout << ",\"short_ids\":";
        } else {
            std::cout << (i ? "," : "") << "{\"index\":" << index << ",\"pp_ts\":" << 1e9 * c.pp / pp_ns
                      << ",\"tg_ts\":" << 1e9 * c.tg / tg_ns << ",\"ttft_ms\":" << ttft_ns / 1e6
                      << ",\"first_id\":" << first_id << ",\"first_step_ms\":" << first_step_ns / 1e6
                      << ",\"greedy_ts\":" << 1e9 * (generated.size() - 1) / greedy_ns << ",\"generated\":";
        }
        print_ids(generated);
        std::cout << ",\"pp_id\":" << pp_id << ",\"tg_id\":" << tg_id;
        print_hash(hash);
        std::cout << '}';
    }
    std::cout << (c.n8 ? "\n" : "]}\n");
}
} // namespace

int main(int argc, char **argv) try {
    if (argc == 3 && std::string_view(argv[2]) == "panel") {
        panel(argv[1]);
        return 0;
    }
    bool n8 = argc == 9 && std::string_view(argv[8]) == "--n8";
    if (argc != 8 && !n8)
        throw std::invalid_argument("usage: bench MODEL panel | MODEL plasm|llama cpu|vulkan PP TG REPS OFFSET [--n8]");
    Case c{argv[2], argv[3], number(argv[4]), number(argv[5]), number(argv[6]), number(argv[7]), n8};
    if (n8 && (c.pp != 512 || c.tg != 128 || c.reps != 1 || c.offset >= topics.size()))
        throw std::invalid_argument("--n8 requires 512 128 1 INDEX with INDEX in 0..5");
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
            c, elapsed_ns(start), session, [&](std::string_view text, bool chat) { return tokenizer.encode(text, chat); },
            [&](U id, U) { return session.step(id); }, [&](U id, U) { return session.step_greedy(id); });
    } else {
        reference::Runtime runtime;
        // The supervisor checks PCI selection and full offload in stderr, without a timed graph callback.
        reference::Oracle oracle(argv[1], gpu ? reference::amd_vulkan() : nullptr, capacity, false);
        std::array<U, 512> ids;
        auto encode = [&](std::string_view text, bool chat) {
            std::array<llama_token, 512> tokens;
            int n = llama_tokenize(oracle.dictionary, text.data(), text.size(), tokens.data(), tokens.size(),
                                   false, chat);
            if (n <= 0)
                throw std::runtime_error("libllama prompt tokenization failed");
            std::copy_n(tokens.begin(), n, ids.begin());
            return std::span(ids).first(n);
        };
        measure(
            c, elapsed_ns(start), oracle, encode, [&](U id, U pos) { return oracle.step(id, pos); },
            [&](U id, U pos) { return greedy(oracle.step(id, pos)); });
    }
} catch (const std::exception &e) {
    std::cerr << "bench: " << e.what() << '\n';
    return 1;
}

#include "engine.hpp"
#if defined(PLASM_NATIVE_SESSIONS) && (!defined(PLASM_NATIVE_GFX1030) || defined(PLASM_CPU_FIXTURES))
#error "native sessions require the gfx1030 backend"
#endif
#if defined(PLASM_NATIVE_GFX1030) && !defined(PLASM_CPU_FIXTURES)
#include "gfx1030.hpp"
#include "tests/queue/native.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {
using namespace rdna2;

void require(bool ok, const std::string &what) {
    if (!ok)
        throw std::runtime_error(what);
}

float error(std::span<const float> actual, std::span<const float> expected) {
    require(actual.size() == expected.size(), "wrong output size");
    float peak = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        float d = std::abs(actual[i] - expected[i]);
        if (!std::isfinite(d))
            throw std::runtime_error("nonfinite result at " + std::to_string(i));
        peak = std::max(peak, d);
    }
    return peak;
}

#ifndef PLASM_NATIVE_SESSIONS
#if defined(PLASM_NATIVE_GFX1030) && defined(PLASM_CPU_FIXTURES)
constexpr Factory fixtures[] = {make_cpu};
constexpr auto gpu_name = "";
#elif defined(PLASM_NATIVE_GFX1030)
constexpr Factory fixtures[] = {make_cpu, make_gfx1030};
constexpr auto gpu_name = "gfx1030 ";
#else
constexpr Factory fixtures[] = {make_cpu, make_vulkan};
constexpr auto gpu_name = "vulkan ";
#endif

void rejects(const char *what, auto action) {
    try {
        action();
    } catch (const std::runtime_error &) {
        return;
    } catch (const std::invalid_argument &) {
        return;
    } catch (const std::out_of_range &) {
        return;
    }
    throw std::runtime_error(std::string("accepted ") + what);
}

void fixture(const Model &model, Op op, Args args, std::span<const float> inputs,
             std::span<const float> expected) {
    constexpr const char *names[] = {"embed", "gemv", "norm", "rope", "attention", "add", "swiglu", "argmax"};
    static_assert(std::size(names) == op_count);
    const auto size = std::max(inputs.size(), args.dst + expected.size());
    for (Factory factory : fixtures) {
        auto backend = factory(model, size);
        backend->begin();
        auto arena = backend->finish();
        std::copy(inputs.begin(), inputs.end(), arena.begin());
        std::fill(arena.begin() + inputs.size(), arena.end(), std::numeric_limits<float>::quiet_NaN());
        backend->begin();
        backend->run(op, args);
        float peak = error(backend->finish().subspan(args.dst, expected.size()), expected);
        std::cout << (factory == make_cpu ? "cpu " : gpu_name) << names[static_cast<U>(op)] << ' ' << args.m
                  << 'x' << args.n << " pos=" << args.pos << " max_abs=" << peak << '\n';
        require(peak < 1e-4f, "operator mismatch");
    }
}

void packed_ops(U rows, U cols) {
    constexpr U base = 32, x = 8;
    const U token = rows == vocab ? vocab - 1 : 1;
    Model model{};
    model.weights.resize(base + rows * (cols / 32) * 34);
    std::vector<float> inputs(x + cols), expected(rows), embedding(cols);
    std::mt19937 rng(42);
    for (U i = 0; i < cols; ++i)
        inputs[x + i] = (int(rng() % 513) - 256) / 1024.f;
    // The scalar dot uses the original samples, not a decoder of the packed buffer.
    // Alternating halfword alignment and distinct scales exercise odd blocks.
    constexpr U bits[] = {0x1800, 0x9a00, 0x1400, 0x1c00};
    constexpr double scales[] = {1. / 512, -1.5 / 512, 1. / 1024, 1. / 256};
    auto p = model.weights.data() + base;
    for (U r = 0; r < rows; ++r) {
        double dot = 0;
        for (U c = 0; c < cols; c += 32) {
            U s = rng() % 4;
            *p++ = std::byte(bits[s] & 255);
            *p++ = std::byte(bits[s] >> 8);
            for (U i = 0; i < 32; ++i) {
                int q = int(rng() % 256) - 128;
                *p++ = std::byte(q & 255);
                const double weight = scales[s] * q;
                if (r == token)
                    embedding[c + i] = float(weight);
                dot += weight * inputs[x + c + i];
            }
        }
        expected[r] = float(dot);
    }
    fixture(model, Op::Embed, Args::embedding(x, base, token, cols), {}, embedding);
    fixture(model, Op::Gemv, {.dst = x + cols, .x = x, .w = base, .n = cols, .m = rows}, inputs, expected);
}

template <U n, U count>
void head_ops(std::initializer_list<U> positions) {
    constexpr U base = 32, x = 8;
    Model model{};
    float weights[n];
    for (U i = 0; i < n; ++i)
        weights[i] = (int(i % 37) - 16) / 16.f;
    model.weights.resize(base + sizeof weights);
    std::memcpy(model.weights.data() + base, weights, sizeof weights);

    std::vector<float> inputs(x + count * n), normalized(count * n);
    for (U h = 0; h < count; ++h) {
        double squares = 0;
        for (U i = 0; i < n; ++i) {
            // The small second head makes epsilon significant.
            float v = (int((i * 19 + h) % 101) - 50) / (h ? 32768.f : 64.f);
            inputs[x + h * n + i] = v;
            squares += double(v) * v;
        }
        double rms = std::sqrt(squares / n + 1e-6);
        for (U i = 0; i < n; ++i)
            normalized[h * n + i] = float(inputs[x + h * n + i] / rms * weights[i]);
    }
    for (U dst : {x, x + count * n})
        fixture(model, Op::Norm, {.dst = dst, .x = x, .w = base, .n = n, .m = count}, inputs, normalized);

    if (!positions.size())
        return;
    // Rotate the reference values, not the backend's norm output. NeoX pairs split halves.
    std::vector<float> rotated(count * n);
    std::copy(normalized.begin(), normalized.end(), inputs.begin() + x);
    for (U pos : positions) {
        for (U i = 0; i < n / 2; ++i) {
            double angle = pos / std::pow(1000000., 2. * i / n);
            double c = std::cos(angle), s = std::sin(angle);
            for (U j = i; j < count * n; j += n) {
                double a = normalized[j], b = normalized[j + n / 2];
                rotated[j] = float(a * c - b * s);
                rotated[j + n / 2] = float(b * c + a * s);
            }
        }
        fixture(model, Op::Rope, {.dst = x, .x = x, .n = n, .m = count, .pos = pos}, inputs, rotated);
    }
}

void elementwise() {
    constexpr U x = 8, n = 257, y = x + n;
    Model model{};
    model.weights.resize(32);
    std::vector<float> inputs(y + n), sum(n), product(n);
    for (U i = 0; i < n; ++i) {
        double gate = inputs[x + i] = (int(i) - 128) / 16.f;
        double up = inputs[y + i] = (int(i % 29) - 14) / 8.f;
        sum[i] = float(gate + up);
        product[i] = float(gate * up * (1 + std::tanh(gate / 2)) / 2);
    }
    for (U dst : {x, y}) {
        Args args{.dst = dst, .x = x, .y = y, .n = n};
        fixture(model, Op::Add, args, inputs, sum);
        fixture(model, Op::Swiglu, args, inputs, product);
    }
}

void attention(U h, U kv, U n, std::initializer_list<U> lengths) {
    Model model{};
    model.weights.resize(32); // Nonempty Vulkan descriptor; attention reads only the arena.
    U q = 8, k = q + h * n, cache = *std::max_element(lengths.begin(), lengths.end()) * kv * n;
    U v = k + cache, dst = v + cache;
    std::vector<float> inputs(dst), expected(h * n);
    std::mt19937 rng(17);
    for (float &x : inputs)
        x = (int(rng() % 1025) - 512) / 1024.f;
    for (U len : lengths) {
        std::vector<double> scores(len);
        for (U i = 0; i < h; ++i) {
            auto offset = [&](U t) { return (t * kv + i * kv / h) * n; };
            for (U t = 0; t < len; ++t) {
                double dot = 0;
                for (U d = 0; d < n; ++d)
                    dot += double(inputs[q + i * n + d]) * inputs[k + offset(t) + d];
                scores[t] = dot / std::sqrt(double(n));
            }
            double high = *std::max_element(scores.begin(), scores.end()), sum = 0;
            for (double &s : scores) {
                s = std::exp(s - high);
                sum += s;
            }
            for (U d = 0; d < n; ++d) {
                double out = 0;
                for (U t = 0; t < len; ++t)
                    out += scores[t] * inputs[v + offset(t) + d];
                expected[i * n + d] = float(out / sum);
            }
        }
        fixture(model, Op::Attention, Args::attention(dst, q, k, v, len - 1, h, kv, n), inputs, expected);
    }
}

#ifndef PLASM_NATIVE_GFX1030
void malformed(const std::string &path, Model &model) {
    // Preserve the genuine metadata and file bounds without duplicating the weights.
    std::ifstream src(path, std::ios::binary | std::ios::ate);
    src.exceptions(std::ios::failbit | std::ios::badbit);
    const off_t size = src.tellg();
    std::string header(size - model.weights.size(), '\0');
    src.seekg(0).read(header.data(), header.size());
    const std::string name = "token_embd.weight";
    auto at = header.rfind(name);
    require(at != std::string::npos && at + name.size() + 32 <= header.size(),
            "missing embedding descriptor");
    // GGUF v3 tensor info after the name: rank, two uint64 extents, type, offset.
    const size_t rank = at + name.size();
    char tmp[] = "/tmp/rdna2-check-XXXXXX";
    int fd = mkstemp(tmp);
    require(fd >= 0, "mkstemp failed");
    struct Cleanup {
        int fd;
        const char *path;
        ~Cleanup() {
            close(fd);
            unlink(path);
        }
    } cleanup{fd, tmp};
    require(write(fd, header.data(), header.size()) == ssize_t(header.size()), "writing GGUF header");
    rejects("truncated tensor data", [&] { load_model(tmp); });
    require(ftruncate(fd, size) == 0, "sizing sparse GGUF");
    auto corrupt = [&](const char *what, size_t index, char mask = 1) {
        char bad = header[index] ^ mask;
        require(pwrite(fd, &bad, 1, index) == 1, "corrupting GGUF");
        rejects(what, [&] { load_model(tmp); });
        require(pwrite(fd, &header[index], 1, index) == 1, "restoring GGUF");
    };
    corrupt("bad magic", 0);
    corrupt("wrong embedding width", rank + 4);
    corrupt("wrong matrix type", rank + 20);
    corrupt("unaligned matrix", rank + 24);
    corrupt("out-of-range matrix", rank + 31);

    // Array type, element type and uint64 count precede the int32 payload.
    const std::string key = "tokenizer.ggml.token_type";
    auto key_at = header.find(key);
    require(key_at != std::string::npos, "missing token types");
    const size_t types = key_at + key.size() + 16;
    require(types + vocab * sizeof(std::int32_t) <= header.size(), "short token types");
    for (U id : {eot, eos - 1, eos}) {
        const size_t index = types + id * sizeof(std::int32_t);
        require(header[index] == 3, "expected control token");
        corrupt("ordinary token at special marker", index, 2); // CONTROL (3) -> NORMAL (1)
    }

    auto saved = std::exchange(model.merges[1], model.merges[0]);
    rejects("duplicate BPE merge", [&] { Tokenizer tokenizer(model); });
    model.merges[1] = std::move(saved);
}
#endif

void rejects_nonfinite(auto action) {
    try {
        action();
    } catch (const std::runtime_error &error) {
        if (std::strcmp(error.what(), "non-finite logit") != 0)
            throw;
        return;
    }
    throw std::runtime_error("accepted nonfinite logit");
}

void sampling() {
    require(is_stop(151645) && is_stop(151643) && !is_stop(151644) && !is_stop(0), "stop ids");
    std::vector<float> logits(vocab, -3);
    logits[7] = logits.back() = -1;
    require(greedy(logits) == 7, "greedy tie");
    rejects("short logits", [&] { greedy(std::span(logits).first(vocab - 1)); });
    logits.push_back(0);
    rejects("long logits", [&] { greedy(logits); });
    logits.pop_back();
    constexpr float inf = std::numeric_limits<float>::infinity();
    for (float bad : {inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
        logits.back() = bad;
        rejects_nonfinite([&] { greedy(logits); });
    }
}

void argmax() {
    constexpr U scratch = 8, x = scratch + 1 + argmax_groups, stride = 128 * argmax_groups;
    constexpr float low = std::numeric_limits<float>::lowest(), high = std::numeric_limits<float>::max();
    constexpr float inf = std::numeric_limits<float>::infinity();
    Model model{};
    model.weights.resize(32);
    std::vector<float> logits(vocab);
    for (Factory factory : fixtures) {
        auto backend = factory(model, x + vocab);
        auto select = [&] {
            backend->begin();
            std::copy(logits.begin(), logits.end(), backend->finish().subspan(x, vocab).begin());
            backend->begin();
            return backend->finish_greedy(x, scratch);
        };
        std::fill(logits.begin(), logits.end(), low);
        require(select() == 0, "argmax all lowest");
        logits.back() = std::nextafter(low, 0.f);
        require(select() == vocab - 1, "argmax near lowest");
        logits[1] = std::nextafter(high, 0.f);
        logits.back() = high;
        require(select() == vocab - 1, "argmax near highest");

        // Group zero and lane zero each see the larger tied ID first in reduction order.
        std::fill(logits.begin(), logits.end(), -1.f);
        logits[stride] = logits[stride - 1] = 1.f;
        require(select() == stride - 1, "argmax cross-group tie");
        logits[stride - 1] = -1.f;
        logits[127] = 1.f;
        require(select() == 127, "argmax cross-stride tie");
        logits[127] = -0.f;
        logits[stride] = 0.f;
        require(select() == 127, "argmax signed zero");
        logits.back() = std::numeric_limits<float>::denorm_min();
        require(select() == vocab - 1, "argmax positive subnormal over signed zeros");
#ifdef PLASM_NATIVE_GFX1030
        constexpr float tiny = std::numeric_limits<float>::denorm_min();
        logits[127] = -2 * tiny;
        logits[stride] = -1.f;
        logits.back() = -tiny;
        require(select() == vocab - 1, "argmax negative subnormal ordering");
        logits[stride] = -0.f;
        require(select() == stride, "argmax signed zero over negative subnormal");
#endif
        logits.back() = -1.f;

        logits[42] = 2.f;
        for (U id : {0u, stride + stride / 2, vocab - 1}) {
            for (float bad : {inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
                logits[id] = bad;
                rejects_nonfinite(select);
                logits[id] = -1.f;
                require(select() == 42, "argmax reuse after rejection");
            }
        }
    }
}

#ifdef PLASM_NATIVE_GFX1030
void native_ops(std::string_view group) {
    if (group == "elementwise") {
        elementwise();
    } else if (group == "packed") {
        packed_ops(64, 256);
        packed_ops(2048, 1024);
        packed_ops(64, 2048);
        packed_ops(64, 3072);
        packed_ops(vocab, 1024);
    } else if (group == "heads") {
        head_ops<128, 2>({0, 17, 2047});
        head_ops<1024, 1>({});
    } else if (group == "attention") {
        const std::initializer_list<U> lengths = {1, 7, 16, 129, max_context};
        attention(8, 2, 64, lengths);
        attention(16, 8, 128, lengths);
    } else if (group == "argmax") {
        sampling();
        argmax();
    } else {
        throw std::invalid_argument("unknown gfx1030 operator group");
    }
}
#endif
#endif // !PLASM_NATIVE_SESSIONS

#if !defined(PLASM_NATIVE_GFX1030) || defined(PLASM_NATIVE_SESSIONS)
template <class Exception>
void rejects_session(const char *what, auto action) {
    try {
        action();
    } catch (const Exception &) {
        return;
    }
    throw std::runtime_error(std::string("accepted ") + what);
}

U compare_logits(U pos, U id, const char *label, std::span<const float> ref,
                 std::span<const float> actual) {
    std::cout << "step=" << pos << " input=" << id << ' ' << label;
    float peak = error(actual, ref);
    U next = greedy(ref), winner = greedy(actual);
    std::cout << " max_abs=" << peak << " next=" << next << " actual=" << winner << '\n';
    if (peak > 0.005f || next != winner) {
        U worst = 0;
        float second = std::numeric_limits<float>::lowest();
        for (U i = 0; i < vocab; ++i) {
            if (std::abs(ref[i] - actual[i]) > std::abs(ref[worst] - actual[worst]))
                worst = i;
            if (i != next)
                second = std::max(second, ref[i]);
        }
        std::cout << "worst=" << worst << " ref_gap=" << ref[next] - second << '\n';
        throw std::runtime_error("decoder mismatch at step " + std::to_string(pos));
    }
    return next;
}

struct Snapshot {
    U token;
    std::vector<float> cpu, reset;
};

void exercise_sessions(const Model &model, std::span<const U> prompt, U capacity, Factory factory,
                       std::span<Snapshot> snapshots = {}) {
    Session cpu(model, capacity, make_cpu), gpu(model, capacity, factory);
    U pos = 0;
    auto position = [&] { require(cpu.position() == pos && gpu.position() == pos, "session position"); };
    auto step = [&](U id) {
        auto a = cpu.step(id), b = gpu.step(id);
        ++pos;
        position();
        return compare_logits(pos, id, "CPU/GPU", a, b);
    };
    position();
    U next = step(prompt.front());
    for (Session *s : {&cpu, &gpu}) {
        rejects_session<std::out_of_range>("invalid token", [&] { s->step(vocab); });
        position();
        rejects_session<std::out_of_range>("invalid greedy token", [&] { s->step_greedy(vocab); });
        position();
    }
    for (size_t i = 1; i < prompt.size(); ++i)
        next = step(prompt[i]);
    step(next);
    for (Session *s : {&cpu, &gpu}) {
        rejects_session<std::out_of_range>("context overflow", [&] { s->step(0); });
        position();
        rejects_session<std::out_of_range>("greedy context overflow", [&] { s->step_greedy(0); });
        position();
    }
    std::cout << "invalid IDs and context overflow rejected at unchanged positions\n";
    cpu.reset();
    gpu.reset();
    pos = 0;
    position();
    Session fresh(model, capacity, make_cpu);
    U expected[2];
    for (U id : {next, prompt.front()}) {
        auto a = cpu.step(id), b = gpu.step(id), ref = fresh.step(id);
        ++pos;
        position();
        require(fresh.position() == pos, "fresh CPU position");
        expected[pos - 1] = compare_logits(pos, id, "fresh CPU/reset CPU", ref, a);
        compare_logits(pos, id, "fresh CPU/reset GPU", ref, b);
        compare_logits(pos, id, "reset CPU/reset GPU", a, b);
        if (!snapshots.empty()) {
            // Both spans expire on the next step, before the second queue can open.
            auto &saved = snapshots[pos - 1];
            saved.token = id;
            saved.cpu.assign(ref.begin(), ref.end());
            saved.reset.assign(b.begin(), b.end());
        }
    }
    cpu.reset();
    gpu.reset();
    pos = 0;
    position();
    auto check_greedy = [&](U id, U winner) {
        U a = cpu.step_greedy(id), b = gpu.step_greedy(id);
        ++pos;
        position();
        std::cout << "mixed step=" << pos << " input=" << id << " greedy=" << winner << " cpu=" << a
                  << " gpu=" << b << '\n';
        require(a == winner && b == winner, "greedy step mismatch");
    };
    check_greedy(next, expected[0]);
    require(step(prompt.front()) == expected[1], "full step after greedy");
    check_greedy(expected[1], greedy(fresh.step(expected[1])));
    require(fresh.position() == pos, "mixed reference position");
}

void sessions(const Model &model) {
    auto invalid_contexts = [&](Factory factory) {
        rejects_session<std::invalid_argument>("zero context", [&] { Session s(model, 0, factory); });
        rejects_session<std::invalid_argument>("oversized context",
                                               [&] { Session s(model, max_context + 1, factory); });
    };
    invalid_contexts(make_cpu);
    auto prompt = Tokenizer(model).encode("The capital of France is");
    require(!prompt.empty(), "empty prompt ids");
#ifdef PLASM_NATIVE_SESSIONS
    invalid_contexts(make_gfx1030);
    constexpr U capacity = 6;
    require(prompt.size() + 1 == capacity, "unexpected raw prompt length");
    constexpr Factory native = [](const Model &weights, U size) {
        require(size == 153984 + 57344 * capacity, "wrong native session arena size");
        return make_gfx1030(weights, size);
    };
    std::array<Snapshot, 2> snapshots;
    exercise_sessions(model, prompt, capacity, native, snapshots);

    // The first session has released the process-wide KFD queue.
    Session fresh(model, capacity, native);
    U pos = 0;
    require(fresh.position() == pos, "fresh native initial position");
    for (const auto &saved : snapshots) {
        auto logits = fresh.step(saved.token);
        require(fresh.position() == ++pos, "fresh native position");
        compare_logits(pos, saved.token, "fresh CPU/fresh gfx1030", saved.cpu, logits);
        compare_logits(pos, saved.token, "reset gfx1030/fresh gfx1030", saved.reset, logits);
    }
#else
    exercise_sessions(model, prompt, prompt.size() + 1, make_vulkan);
#endif
}
#endif
} // namespace

int main(int argc, char **argv) try {
#if defined(PLASM_NATIVE_SESSIONS)
    require(argc == 5 && std::string_view(argv[1]) == "--gfx1030" && argv[2][0] == '/',
            "usage: native-sessions --gfx1030 /path/to/MODEL BDF SEQ");
    native_test::start(argv[3], argv[4]);
    sessions(rdna2::load_model(argv[2]));
    std::cout << "native sessions passed\n";
    native_test::done();
#elif defined(PLASM_NATIVE_GFX1030) && defined(PLASM_CPU_FIXTURES)
    require(argc == 2, "usage: cpu-ops GROUP");
    native_ops(argv[1]);
    std::cout << "CPU checks passed\n";
#elif defined(PLASM_NATIVE_GFX1030)
    require(argc == 5 && std::string_view(argv[1]) == "--gfx1030-ops",
            "usage: native-check --gfx1030-ops GROUP BDF SEQ");
    native_test::start(argv[3], argv[4]);
    native_ops(argv[2]);
    std::cout << "checks passed\n";
    native_test::done();
#else
    require(argc == 2, "usage: check MODEL");
    sampling();
    argmax();
    packed_ops(64, 256);
    packed_ops(2048, 1024);
    head_ops<128, 2>({17});
    elementwise();
    attention(8, 2, 64, {16});
    attention(16, 8, 128, {1, 7, 16, 129, rdna2::max_context});
    auto model = rdna2::load_model(argv[1]);
    malformed(argv[1], model);
    sessions(model);
    std::cout << "checks passed\n";
#endif
} catch (const std::exception &e) {
    std::cerr << "check: " << e.what() << '\n';
    return 1;
}

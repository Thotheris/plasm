#include "engine.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <omp.h>
#include <stdexcept>

namespace rdna2 {
namespace {

constexpr U block = 32;
constexpr U block_bytes = 34;

template <class T> T load(const std::byte *p) {
    T value;
    std::memcpy(&value, p, sizeof value);
    return value;
}

float weight(const std::byte *p, U i, float scale) {
    return scale * std::bit_cast<std::int8_t>(p[2 + i]);
}

void embed(float *dst, const std::byte *p, U n) {
    for (U j = 0; j < n; j += block, p += block_bytes) {
        const float scale = load<_Float16>(p);
#pragma omp simd
        for (U i = 0; i < block; ++i)
            dst[j + i] = weight(p, i, scale);
    }
}

float dot_q8(const std::byte *p, const float *x, U n) {
    float sum = 0;
    for (U j = 0; j < n; j += block, p += block_bytes) {
        const float scale = load<_Float16>(p);
        float partial = 0;
#pragma omp simd reduction(+ : partial)
        for (U i = 0; i < block; ++i)
            partial += weight(p, i, scale) * x[j + i];
        sum += partial;
    }
    return sum;
}

float dot(const float *x, const float *y, U n) {
    float sum = 0;
#pragma omp simd reduction(+ : sum)
    for (U i = 0; i < n; ++i)
        sum += x[i] * y[i];
    return sum;
}

void norm(float *dst, const float *x, const std::byte *w, U n, U m) {
    for (U group = 0; group < m; ++group, x += n, dst += n) {
        const float scale = 1.f / std::sqrt(dot(x, x, n) / n + epsilon);
#pragma omp simd
        for (U i = 0; i < n; ++i)
            dst[i] = x[i] * scale * load<float>(w + i * sizeof(float));
    }
}

void rope(float *dst, const float *x, U n, U m, U pos) {
    const U half = n / 2;
    for (U i = 0; i < half; ++i) {
        const float angle = pos * std::pow(theta, -float(i) / half);
        const float c = std::cos(angle), s = std::sin(angle);
        for (U h = 0; h < m; ++h) {
            const U j = h * n + i;
            const float lo = x[j], hi = x[j + half];
            dst[j] = lo * c - hi * s;
            dst[j + half] = lo * s + hi * c;
        }
    }
}

void attend(float *dst, const float *q, const float *keys, const float *values, U n, U stride, U count,
            float scale) {
    float scores[max_context];
    float peak = -std::numeric_limits<float>::infinity();
    for (U t = 0; t < count; ++t) {
        scores[t] = dot(q, keys + t * stride, n) * scale;
        peak = std::max(peak, scores[t]);
    }
    float total = 0;
    for (U t = 0; t < count; ++t) {
        scores[t] = std::exp(scores[t] - peak);
        total += scores[t];
    }
    const float inv = 1.f / total;
    std::fill_n(dst, n, 0.f);
    for (U t = 0; t < count; ++t) {
        const float prob = scores[t] * inv;
        const float *v = values + t * stride;
#pragma omp simd
        for (U i = 0; i < n; ++i)
            dst[i] += prob * v[i];
    }
}

class Cpu final : public Backend {
    const std::byte *weights;
    std::vector<float> arena;
    const int threads = std::min(8, omp_get_max_threads());

  public:
    Cpu(const Model &model, U size) : weights(model.weights.data()), arena(size) {}

    void begin() override {}
    std::span<float> finish() override { return arena; }

    void run(Op op, Args a) override {
        float *dst = arena.data() + a.dst;
        const float *x = arena.data() + a.x;
        const U n = a.n;
        switch (op) {
        case Op::Embed:
            embed(dst, weights + a.w + a.pos * (n / block) * block_bytes, n);
            return;
        case Op::Gemv: {
            const U stride = n / block * block_bytes;
            const auto *matrix = weights + a.w;
#pragma omp parallel for schedule(static) num_threads(threads)
            for (U r = 0; r < a.m; ++r)
                dst[r] = dot_q8(matrix + r * stride, x, n);
            return;
        }
        case Op::Norm:
            norm(dst, x, weights + a.w, n, a.m);
            return;
        case Op::Rope:
            rope(dst, x, n, a.m, a.pos);
            return;
        case Op::Attention: {
            const U stride = a.aux * n;
            const float scale = 1.f / std::sqrt(float(n));
#pragma omp parallel for schedule(static) num_threads(threads) if (a.pos >= 16)
            for (U h = 0; h < a.m; ++h) {
                const U kv = h / (a.m / a.aux) * n;
                attend(dst + h * n, x + h * n, arena.data() + a.y + kv, arena.data() + a.w + kv, n, stride,
                       a.pos + 1, scale);
            }
            return;
        }
        case Op::Add:
#pragma omp simd
            for (U i = 0; i < n; ++i)
                dst[i] = x[i] + arena[a.y + i];
            return;
        case Op::Swiglu:
            for (U i = 0; i < n; ++i)
                dst[i] = (x[i] / (1.f + std::exp(-x[i]))) * arena[a.y + i];
            return;
        case Op::Argmax:
            *dst = float(greedy({x, n}));
            return;
        }
        throw std::invalid_argument("Unknown CPU operation");
    }
};

} // namespace

std::unique_ptr<Backend> make_cpu(const Model &model, U arena_size) {
    return std::make_unique<Cpu>(model, arena_size);
}

} // namespace rdna2

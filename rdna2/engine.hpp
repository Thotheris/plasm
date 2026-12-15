#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rdna2 {

using U = std::uint32_t;
inline constexpr U dim = 1024, hidden = 3072, heads = 16, kv_heads = 8, width = 128, layers = 28,
                   vocab = 151936, max_context = 2048, eos = 151645, eot = 151643;
inline constexpr float epsilon = 1e-6f, theta = 1000000.f;
inline constexpr U argmax_groups = 128;

struct Layer {
    U attn_norm, q, k, v, q_norm, k_norm, o, ffn_norm, gate, up, down;
};

// Tensor offsets are bytes from the start of the original GGUF data area.
struct Model {
    std::vector<std::byte> weights;
    U embedding, output_norm;
    std::array<Layer, layers> blocks;
    std::vector<std::string> tokens, merges;
    std::vector<std::int32_t> types;
};

Model load_model(const std::string &path);

class Tokenizer {
  public:
    explicit Tokenizer(const Model &);
    ~Tokenizer();
    std::vector<U> encode(std::string_view text, bool special = false) const;
    std::string piece(U token) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

std::string chat_prompt(std::string_view user);

// Shader specialization IDs, also used as pipeline indices.
enum class Op : U {
#define RDNA2_OP(name, id) name = id,
#include "ops.inc"
#undef RDNA2_OP
};
inline constexpr U op_count = 1 + std::max<U>({
#define RDNA2_OP(name, id) id,
#include "ops.inc"
#undef RDNA2_OP
                                  });

// Push constants. Arena offsets count floats; w is a byte offset into
// weights except for Attention's value cache.
struct Args {
    U dst = 0, x = 0, y = 0, w = 0, n = 0, m = 0, pos = 0, aux = 0;

    static constexpr Args embedding(U dst, U weights, U token, U cols) {
        return {.dst = dst, .w = weights, .n = cols, .pos = token};
    }

    static constexpr Args attention(U dst, U query, U keys, U values, U position, U query_heads,
                                    U cache_heads, U head_width) {
        return {.dst = dst,
                .x = query,
                .y = keys,
                .w = values,
                .n = head_width,
                .m = query_heads,
                .pos = position,
                .aux = cache_heads};
    }
};
static_assert(sizeof(Args) == 32);

class Backend {
  public:
    virtual ~Backend() = default;
    virtual void begin() = 0;
    virtual void run(Op, Args) = 0;
    // Coherent arena, valid until the next begin().
    virtual std::span<float> finish() = 0;
    // Requires 1 + argmax_groups scratch floats disjoint from the logits and KV cache.
    U finish_greedy(U logits, U scratch);
};

std::unique_ptr<Backend> make_cpu(const Model &, U arena_size);
std::unique_ptr<Backend> make_vulkan(const Model &, U arena_size);
std::string vulkan_pci_address();
using Factory = std::unique_ptr<Backend> (*)(const Model &, U);

// The model must outlive its tokenizer, backends and sessions.
class Session {
  public:
    Session(const Model &, U context, Factory);
    // Consumes one token. The returned logits remain valid until the next step.
    std::span<const float> step(U token);
    // Consumes one token and returns the greedy prediction instead of logits.
    U step_greedy(U token);
    void reset();
    U position() const;

  private:
    void record_step(U token);

    const Model &model;
    U capacity, pos = 0;
    std::unique_ptr<Backend> backend;
};

U greedy(std::span<const float> logits);
bool is_stop(U token);

} // namespace rdna2

#include "engine.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

namespace rdna2 {
namespace {
using Size = std::uint64_t;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

void require(bool ok, std::string_view what) {
    if (!ok)
        throw std::runtime_error("Invalid Qwen3 GGUF: " + std::string(what));
}

// Bound metadata separately from the fixed-size tensor payload. Never allocate
// from a file-supplied length before checking it against the remaining budget.
struct Reader {
    std::ifstream file;
    Size size, pos = 0;
    static constexpr Size header_limit = 64 * 1024 * 1024;

    explicit Reader(const std::string &path) : file(path, std::ios::binary | std::ios::ate) {
        const std::streamoff end = file.tellg();
        if (end < 0 || !file.seekg(0))
            throw std::runtime_error("Cannot open model: " + path);
        size = static_cast<Size>(end);
    }

    void take(Size n) {
        require(n <= std::min(size, header_limit) - pos, "truncated or excessive header");
        pos += n;
    }
    void read(void *dst, Size n) {
        if (!file.read(static_cast<char *>(dst), n))
            throw std::runtime_error("Cannot read GGUF");
    }
    template <class T> T get() {
        T value;
        take(sizeof value);
        read(&value, sizeof value);
        return value;
    }
    void skip(Size n) {
        take(n);
        file.ignore(n);
        require(static_cast<Size>(file.gcount()) == n, "truncated metadata");
    }
    std::string text(Size limit) {
        const Size n = get<Size>();
        require(n <= limit, "string too large");
        take(n);
        std::string s(n, '\0');
        read(s.data(), n);
        return s;
    }
};

enum Field : U { UInt32 = 4, Int32 = 5, Float32 = 6, Bool = 7, String = 8, Array = 9 };

void skip_field(Reader &r, U type) {
    Size count = 1;
    if (type == Array) {
        type = r.get<U>();
        count = r.get<Size>();
        require(count <= vocab, "excessive metadata array");
    }
    constexpr U bytes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == String) {
        for (Size i = 0; i < count; ++i)
            r.skip(r.get<Size>());
    } else {
        require(type < std::size(bytes) && bytes[type], "unsupported metadata type");
        r.skip(count * bytes[type]);
    }
}

void metadata(Reader &r, Model &m) {
    const Size count = r.get<Size>();
    require(count <= 4096, "excessive metadata count");
    std::map<std::string_view, U> integers = {
        {"general.file_type", 7},
        {"qwen3.context_length", 40960},
        {"qwen3.block_count", layers},
        {"qwen3.embedding_length", dim},
        {"qwen3.feed_forward_length", hidden},
        {"qwen3.attention.head_count", heads},
        {"qwen3.attention.head_count_kv", kv_heads},
        {"qwen3.attention.key_length", width},
        {"qwen3.attention.value_length", width},
        {"tokenizer.ggml.eos_token_id", eos},
        {"tokenizer.ggml.padding_token_id", eot},
        {"tokenizer.ggml.bos_token_id", eot},
    };
    std::map<std::string_view, std::string_view> strings = {
        {"general.architecture", "qwen3"},
        {"tokenizer.ggml.model", "gpt2"},
        {"tokenizer.ggml.pre", "qwen2"},
    };
    std::map<std::string_view, float> floats = {
        {"qwen3.rope.freq_base", theta},
        {"qwen3.attention.layer_norm_rms_epsilon", epsilon},
    };
    std::set<std::string> keys;
    for (Size i = 0; i < count; ++i) {
        const auto &[it, inserted] = keys.insert(r.text(65535));
        const auto &key = *it;
        require(inserted && !key.empty(), "duplicate or empty metadata key");
        const U type = r.get<U>();
        if (auto p = integers.find(key); p != integers.end()) {
            require(type == UInt32 && r.get<U>() == p->second, key);
            integers.erase(p);
        } else if (auto p = strings.find(key); p != strings.end()) {
            require(type == String && r.text(64) == p->second, key);
            strings.erase(p);
        } else if (auto p = floats.find(key); p != floats.end()) {
            require(type == Float32 && r.get<float>() == p->second, key);
            floats.erase(p);
        } else if (key == "general.alignment") {
            require(type == UInt32 && r.get<U>() == 32, key);
        } else if (key == "general.quantization_version") {
            require(type == UInt32 && r.get<U>() == 2, key);
        } else if (key == "qwen3.rope.dimension_count") {
            require(type == UInt32 && r.get<U>() == width, key);
        } else if (key == "qwen3.vocab_size") {
            require(type == UInt32 && r.get<U>() == vocab, key);
        } else if (key == "tokenizer.ggml.add_bos_token" || key == "tokenizer.ggml.add_eos_token") {
            require(type == Bool && !r.get<std::uint8_t>(), key);
        } else if (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges") {
            const bool tokens = key == "tokenizer.ggml.tokens";
            const U n = tokens ? vocab : 151387;
            require(type == Array && r.get<U>() == String && r.get<Size>() == n, key);
            auto &items = tokens ? m.tokens : m.merges;
            items.reserve(n);
            for (U j = 0; j < n; ++j) {
                const auto &s = items.emplace_back(r.text(4096));
                require(!s.empty(), key);
                if (!tokens) {
                    const auto space = s.find(' ');
                    require(space > 0 && space < s.size() - 1 && space == s.rfind(' '), key);
                }
            }
        } else if (key == "tokenizer.ggml.token_type") {
            require(type == Array && r.get<U>() == Int32 && r.get<Size>() == vocab, key);
            m.types.resize(vocab);
            const Size bytes = vocab * sizeof(std::int32_t);
            r.take(bytes);
            r.read(m.types.data(), bytes);
            for (auto t : m.types)
                require(t >= 1 && t <= 6, key);
        } else {
            require(!key.starts_with("qwen3."), key);
            skip_field(r, type);
        }
    }
    if (!integers.empty())
        require(false, integers.begin()->first);
    if (!strings.empty())
        require(false, strings.begin()->first);
    if (!floats.empty())
        require(false, floats.begin()->first);
    require(!m.tokens.empty() && !m.merges.empty() && !m.types.empty(), "missing tokenizer data");
    auto require_control = [&](U id, std::string_view spelling) {
        constexpr int control = 3;
        require(m.tokens[id] == spelling && m.types[id] == control, spelling);
    };
    require_control(eot, "<|endoftext|>");
    require_control(151644, "<|im_start|>");
    require_control(eos, "<|im_end|>");
}

struct Tensor {
    U &offset;
    U columns, rows; // zero rows denotes a rank-one F32 norm
    bool seen = false;
    Size bytes() const { return rows ? Size(columns / 32) * rows * 34 : columns * sizeof(float); }
};

std::map<std::string, Tensor> layout(Model &m) {
    std::map<std::string, Tensor> tensors;
    auto add = [&](std::string name, U &offset, U columns, U rows = 0) {
        tensors.emplace(name + ".weight", Tensor{offset, columns, rows});
    };
    add("token_embd", m.embedding, dim, vocab);
    add("output_norm", m.output_norm, dim);
    for (U i = 0; i < layers; ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
        Layer &b = m.blocks[i];
        add(prefix + "attn_norm", b.attn_norm, dim);
        add(prefix + "attn_q", b.q, dim, heads * width);
        add(prefix + "attn_k", b.k, dim, kv_heads * width);
        add(prefix + "attn_v", b.v, dim, kv_heads * width);
        add(prefix + "attn_q_norm", b.q_norm, width);
        add(prefix + "attn_k_norm", b.k_norm, width);
        add(prefix + "attn_output", b.o, heads * width, dim);
        add(prefix + "ffn_norm", b.ffn_norm, dim);
        add(prefix + "ffn_gate", b.gate, dim, hidden);
        add(prefix + "ffn_up", b.up, dim, hidden);
        add(prefix + "ffn_down", b.down, hidden, dim);
    }
    return tensors;
}

void validate(const std::byte *p, const Tensor &t, std::string_view name) {
    const auto end = p + t.bytes();
    if (t.rows) {
        for (; p != end; p += 34) {
            std::uint16_t scale;
            std::memcpy(&scale, p, sizeof scale);
            require((scale & 0x7c00) != 0x7c00, name);
        }
    } else {
        for (; p != end; p += sizeof(float)) {
            float value;
            std::memcpy(&value, p, sizeof value);
            require(std::isfinite(value), name);
        }
    }
}
} // namespace

Model load_model(const std::string &path) {
    Reader r(path);
    Model model{};
    auto tensors = layout(model);
    Size payload = 0;
    for (const auto &[name, t] : tensors)
        payload += t.bytes();
    require(r.size >= payload && r.size - payload <= Reader::header_limit, "file size");
    require(r.get<U>() == 0x46554747 && r.get<U>() == 3, "expected GGUF v3");
    require(r.get<Size>() == tensors.size(), "tensor count");
    metadata(r, model);

    std::vector<std::pair<Size, Size>> spans;
    spans.reserve(tensors.size());
    for (Size i = 0; i < tensors.size(); ++i) {
        const auto name = r.text(64);
        const auto it = tensors.find(name);
        if (it == tensors.end())
            require(false, "unknown tensor: " + name);
        auto &t = it->second;
        if (t.seen)
            require(false, "duplicate tensor: " + name);
        t.seen = true;
        require(r.get<U>() == (t.rows ? 2u : 1u) && r.get<Size>() == t.columns &&
                    (!t.rows || r.get<Size>() == t.rows),
                name);
        require(r.get<U>() == (t.rows ? 8u : 0u), name);
        const Size offset = r.get<Size>();
        require(offset % 32 == 0 && offset <= payload - t.bytes(), name);
        spans.emplace_back(offset, t.bytes());
        t.offset = static_cast<U>(offset);
    }
    // Every supported tensor occupies a multiple of 32 bytes. In offset order
    // these must partition the data area exactly, with no gaps or aliases.
    std::sort(spans.begin(), spans.end());
    Size next = 0;
    for (auto [offset, bytes] : spans) {
        require(offset == next, "overlapping or missing tensor data");
        next += bytes;
    }
    r.skip((32 - r.pos % 32) % 32);
    require(r.size - r.pos == payload, "incorrect data size");
    model.weights.resize(payload);
    r.read(model.weights.data(), payload);
    for (const auto &[name, t] : tensors) {
        validate(model.weights.data() + t.offset, t, name);
    }
    return model;
}
} // namespace rdna2

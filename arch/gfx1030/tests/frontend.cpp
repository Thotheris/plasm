// Model-backed CPU differential gate. Link only the production NASM frontend.
#include "engine.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

using rdna2::U;

struct Spelling {
    const char *data;
    std::size_t length;
};

extern "C" {
std::int64_t q3_open(const char *path);
std::int64_t q3_close();
extern const std::byte *q3_data;
extern const U q3_offsets[310];
extern const Spelling q3_tokens[rdna2::vocab], q3_merges[151387];
extern const std::byte *q3_types;
std::int64_t q3_tokenizer_init();
std::int64_t q3_encode(const char *prompt, U chat, U *ids, U capacity);
std::int64_t q3_bpe(const char *word, std::size_t bytes, U *ids, U remaining);
std::int64_t q3_piece(U id, char *out);
}

namespace {
using namespace rdna2;
using std::to_string;

void compare_model(const Model &model) {
    if (!q3_data || std::memcmp(q3_data, model.weights.data(), model.weights.size()))
        throw std::runtime_error("GGUF tensor payload differs");
    std::size_t index = 0;
    auto binding = [&](U expected) {
        if (q3_offsets[index] != expected)
            throw std::runtime_error("tensor binding " + to_string(index) + ": expected offset " +
                                     to_string(expected) + ", got " + to_string(q3_offsets[index]));
        ++index;
    };
    static_assert(2 + 11 * layers == std::size(q3_offsets));
    binding(model.embedding);
    binding(model.output_norm);
    for (const auto &b : model.blocks)
        for (U offset : {b.attn_norm, b.q, b.k, b.v, b.q_norm, b.k_norm, b.o, b.ffn_norm, b.gate, b.up, b.down})
            binding(offset);

    // token_type is packed in the GGUF header and need not be naturally aligned.
    if (!q3_types || std::memcmp(q3_types, model.types.data(), vocab * sizeof(std::int32_t)))
        throw std::runtime_error("token types differ");
    auto spellings = [](const char *name, const auto &native, const auto &expected) {
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const auto &[p, length] = native[i];
            if (!p || length != expected[i].size() || std::memcmp(p, expected[i].data(), length))
                throw std::runtime_error(std::string(name) + " spelling differs at " + to_string(i));
        }
    };
    spellings("token", q3_tokens, model.tokens);
    spellings("merge", q3_merges, model.merges);
}

void compare_pieces(const Tokenizer &cpu) {
    std::array<char, 4098> buf{};
    buf.front() = buf.back() = '!';
    for (U id = 0; id < vocab; ++id) {
        const auto n = q3_piece(id, buf.data() + 1);
        if (buf.front() != '!' || buf.back() != '!')
            throw std::runtime_error("piece buffer overflow for token " + to_string(id));
        std::string expected;
        try {
            expected = cpu.piece(id);
        } catch (const std::runtime_error &) {
            if (n < 0)
                continue;
            throw;
        } catch (const std::out_of_range &) {
            if (n < 0)
                continue;
            throw;
        }
        if (n != std::int64_t(expected.size()) || n > 4096 ||
            std::memcmp(buf.data() + 1, expected.data(), expected.size()))
            throw std::runtime_error("decoded bytes differ for token " + to_string(id));
    }
    for (U id : {vocab, UINT32_MAX})
        if (q3_piece(id, buf.data() + 1) >= 0)
            throw std::runtime_error("accepted invalid token " + to_string(id));

    // The byte alphabet includes NUL and bytes which cannot stand alone in UTF-8.
    for (U b = 0; b < 256; ++b) {
        const char byte = char(b);
        U id = vocab;
        if (q3_bpe(&byte, 1, &id, 1) != 1 || id >= vocab || cpu.piece(id) != std::string_view(&byte, 1))
            throw std::runtime_error("BPE byte mapping differs for " + to_string(b));
    }
}

void compare_prompt(const Tokenizer &cpu, const std::string &text, bool chat, const std::string &name) {
    const auto expected = chat ? cpu.encode(chat_prompt(text), true) : cpu.encode(text);
    const auto label = name + (chat ? " chat" : " raw");
    auto compare = [&](U capacity) {
        std::array<U, max_context + 2> ids;
        ids.fill(UINT32_MAX);
        const auto n = q3_encode(text.c_str(), chat, ids.data() + 1, capacity);
        if (ids.front() != UINT32_MAX || ids[capacity + 1] != UINT32_MAX)
            throw std::runtime_error(label + ": wrote outside capacity " + to_string(capacity));
        if (expected.size() > capacity) {
            if (n >= 0)
                throw std::runtime_error(label + ": accepted insufficient capacity " + to_string(capacity));
            return;
        }
        if (n != std::int64_t(expected.size()))
            throw std::runtime_error(label + ": expected " + to_string(expected.size()) + " IDs, got " + to_string(n));
        for (std::size_t i = 0; i < expected.size(); ++i)
            if (ids[i + 1] != expected[i])
                throw std::runtime_error(label + ": ID " + to_string(i) + " expected " + to_string(expected[i]) +
                                         ", got " + to_string(ids[i + 1]));
    };
    compare(max_context);
    if (expected.size() < max_context)
        compare(U(expected.size()));
    if (!expected.empty() && expected.size() <= max_context)
        compare(U(expected.size() - 1));
}

void compare_prompts(const Tokenizer &cpu) {
    constexpr const char *cases[] = {
        "", "a", "The capital of France is", " Paris.", "Say hello.",
        "I'm I'LL we'd can't 123456.78\t  \r\n\n  ",
        "'s'T'Re'vE'M'lL'd 'ſaid he'she didn't DON’T you'll've",
        "你好，世界！ مرحبا café e\u0301 𝄞 हिन्दी ไทย 한글 Привет κόσμος",
        "\U0001f469\u200d\U0001f4bb!\U0001f44d\U0001f3fd \U0001f1ef\U0001f1f5 \u2764\ufe0f",
        "abc1234567890.42-X９٣१२Ⅲ²½𝟙xyz",
        " \tfoo  bar\r\nbaz\n  \n \t!?!\r\n\n \v\f  ",
        "\u00a0a\u1680\u2003\u2028\u2029\u202f\u205f\u3000b\u200b\ufeff",
        ("\x01\x1f\x7f\xc2\x80\xdf\xbf\xe0\xa0\x80\xed\x9f\xbf\xee\x80\x80\xef\xbf\xbf"
         "\xf0\x90\x80\x80\xf4\x8f\xbf\xbf"),
        "<|im_start|>user\n<|im_end|><|endoftext|>",
        "a<|endoftext|>b<|im_end|>c<|im_start|><|im_end|><|im_end|>",
        "<|im_en<|im_end|><|IM_START|> <|im_start| <|endoftext|",
        "<think>\n\n</think>\n\n<tool_call>hello</tool_call><|vision_start|><|image_pad|><|vision_end|>",
        "ababababababa banana mississippi aaaabaaaaaa---===...\n",
    };
    for (bool chat : {false, true}) {
        for (std::size_t i = 0; i < std::size(cases); ++i)
            compare_prompt(cpu, cases[i], chat, "case " + to_string(i));
        compare_prompt(cpu, std::string(8191, 'a'), chat, "overlapping merges");
        // A single long, highly mergeable word exercises the argv limit independently of token count.
        constexpr std::size_t max_prompt = 131071;
        compare_prompt(cpu, std::string(max_prompt, ' '), chat, "maximum argv");
        std::array<U, max_context> ids;
        const std::string oversized(max_prompt + 1, ' ');
        if (q3_encode(oversized.c_str(), chat, ids.data(), max_context) >= 0)
            throw std::runtime_error("accepted overlong prompt");

        for (const char *bad : {"\x80", "\xc0\x80", "\xc2", "\xe0\x80\x80", "\xed\xa0\x80", "\xe2\x82",
                                "\xf0\x8f\xbf\xbf", "\xf0\x9f\x92", "\xf4\x90\x80\x80", "\xf5\x80\x80\x80",
                                "a\xe2(\xa1", "<|im_start|>a\xff<|im_end|>", "x\xc2<|im_end|>\x80"}) {
            try {
                if (chat)
                    cpu.encode(chat_prompt(bad), true);
                else
                    cpu.encode(bad);
            } catch (const std::runtime_error &) {
                if (q3_encode(bad, chat, ids.data(), max_context) < 0)
                    continue;
                throw std::runtime_error("NASM accepted malformed UTF-8");
            }
            throw std::runtime_error("CPU accepted malformed UTF-8 fixture");
        }
    }
    // Qwen2 splits every digit separately, so the two cases straddle the exact context bound.
    compare_prompt(cpu, std::string(max_context, '9'), false, "full context");
    compare_prompt(cpu, std::string(max_context + 1, '9'), false, "context overflow");
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 2)
        throw std::runtime_error("usage: q3_frontend MODEL");
    const auto model = rdna2::load_model(argv[1]);
    const rdna2::Tokenizer cpu(model);
    if (q3_open(argv[1]) != 0)
        throw std::runtime_error("q3_open failed");
    compare_model(model);
    if (q3_tokenizer_init() != 0)
        throw std::runtime_error("q3_tokenizer_init failed");
    compare_pieces(cpu);
    compare_prompts(cpu);
    if (q3_close() != 0)
        throw std::runtime_error("q3_close failed");
    std::puts("Qwen3 NASM frontend matches CPU: tensor bindings, vocabulary, raw and chat prompts");
} catch (const std::exception &e) {
    std::fprintf(stderr, "q3_frontend: %s\n", e.what());
    return 1;
}

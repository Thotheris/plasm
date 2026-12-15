#include "engine.hpp"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace rdna2 {
namespace {
using View = std::string_view;
constexpr int normal = 1, unknown = 2, control = 3, user_defined = 4;
constexpr View pattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

pcre2_code *compile_pattern() {
    int error;
    PCRE2_SIZE offset;
    auto *code = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern.data()), pattern.size(),
                               PCRE2_UTF | PCRE2_UCP | PCRE2_ANCHORED, &error, &offset, nullptr);
    if (!code)
        throw std::runtime_error("Qwen regex compilation failed at " + std::to_string(offset));
    return code;
}

std::uint64_t pair_key(U a, U b) {
    return (std::uint64_t(a) << 32) | b;
}

struct Symbol {
    U id;
    std::size_t prev, next;
};

struct Candidate {
    U rank;
    std::size_t left, right;
    U result;
    bool operator<(const Candidate &other) const {
        return std::tie(rank, left) > std::tie(other.rank, other.left);
    }
};
} // namespace

struct Tokenizer::Impl {
    const Model &model;
    std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> regex{compile_pattern(), pcre2_code_free};
    std::array<U, 256> byte_ids{};
    std::array<unsigned char, 324> bytes{};
    std::array<std::vector<U>, 256> specials;
    struct Merge {
        U rank, result;
    };
    std::unordered_map<std::uint64_t, Merge> merges;

    explicit Impl(const Model &m) : model(m) {
        std::unordered_map<View, U> ids;
        ids.reserve(m.tokens.size());
        for (U id = 0; id < m.tokens.size(); ++id) {
            const auto &text = m.tokens[id];
            ids.emplace(text, id);
            const auto type = m.types[id];
            if (type == control || type == unknown || type == user_defined) {
                if (text.empty())
                    throw std::runtime_error("Empty special token");
                specials[static_cast<unsigned char>(text.front())].push_back(id);
            }
        }
        for (auto &bucket : specials) {
            std::sort(bucket.begin(), bucket.end(),
                      [&](U a, U b) { return m.tokens[a].size() > m.tokens[b].size(); });
        }
        auto lookup = [&](View token) {
            auto it = ids.find(token);
            if (it == ids.end())
                throw std::runtime_error("Missing BPE token: " + std::string(token));
            return it->second;
        };

        // GPT-2 keeps printable Latin-1 and maps the remaining bytes to U+0100 onwards.
        U extra = 256;
        for (U b = 0; b < 256; ++b) {
            const U cp = (b < 33 || (b > 126 && b < 161) || b == 173) ? extra++ : b;
            bytes[cp] = static_cast<unsigned char>(b);
            const char utf8[] = {char(0xc0 | (cp >> 6)), char(0x80 | (cp & 63))};
            const char ascii = char(cp);
            byte_ids[b] = lookup(cp < 128 ? View(&ascii, 1) : View(utf8, 2));
        }
        merges.reserve(m.merges.size());
        std::string joined;
        for (U rank = 0; rank < m.merges.size(); ++rank) {
            View rule = m.merges[rank];
            const auto split = rule.find(' ');
            if (split == View::npos)
                throw std::runtime_error("Invalid BPE merge");
            View a = rule.substr(0, split), b = rule.substr(split + 1);
            joined.assign(a).append(b);
            const auto key = pair_key(lookup(a), lookup(b));
            if (!merges.emplace(key, Merge{rank, lookup(joined)}).second)
                throw std::runtime_error("Duplicate BPE merge at rank " + std::to_string(rank));
        }
    }

    std::vector<U> encode(View text, bool special) const {
        std::vector<U> output;
        std::vector<Symbol> symbols;
        std::vector<Candidate> heap;
        auto offer = [&](std::size_t left) {
            const auto right = symbols[left].next;
            if (right == symbols.size())
                return;
            auto it = merges.find(pair_key(symbols[left].id, symbols[right].id));
            if (it == merges.end())
                return;
            heap.push_back({it->second.rank, left, right, it->second.result});
            std::push_heap(heap.begin(), heap.end());
        };
        auto bpe = [&](View word) {
            symbols.clear();
            symbols.reserve(word.size());
            for (unsigned char b : word) {
                const auto i = symbols.size();
                symbols.push_back({byte_ids[b], i == 0 ? word.size() : i - 1, i + 1});
            }
            for (std::size_t i = 0; i + 1 < word.size(); ++i)
                offer(i);
            while (!heap.empty()) {
                std::pop_heap(heap.begin(), heap.end());
                const auto c = heap.back();
                heap.pop_back();
                auto &a = symbols[c.left];
                auto &b = symbols[c.right];
                // A consumed left or an extended left changes its next link. An
                // extended right stays in place, so also check the current rule.
                if (a.next != c.right)
                    continue;
                auto rule = merges.find(pair_key(a.id, b.id));
                if (rule == merges.end() || rule->second.rank != c.rank)
                    continue;
                a.id = c.result;
                a.next = b.next;
                b.next = word.size();
                if (a.next != word.size())
                    symbols[a.next].prev = c.left;
                if (a.prev != word.size())
                    offer(a.prev);
                offer(c.left);
            }
            for (std::size_t i = 0; i < word.size(); i = symbols[i].next)
                output.push_back(symbols[i].id);
        };

        std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> match(
            pcre2_match_data_create_from_pattern(regex.get(), nullptr), pcre2_match_data_free);
        if (!match)
            throw std::runtime_error("Cannot allocate Qwen regex match data");
        auto ordinary = [&](View part) {
            for (std::size_t pos = 0; pos < part.size();) {
                // The first match validates the whole UTF-8 subject.
                int rc = pcre2_match(regex.get(), reinterpret_cast<PCRE2_SPTR>(part.data()), part.size(), pos,
                                     pos ? PCRE2_NO_UTF_CHECK : 0, match.get(), nullptr);
                if (rc < 0)
                    throw std::runtime_error("Qwen pretokenization failed: " + std::to_string(rc));
                const auto end = pcre2_get_ovector_pointer(match.get())[1];
                bpe(part.substr(pos, end - pos));
                pos = end;
            }
        };
        // User-defined added tokens remain atomic even when control parsing is off.
        std::size_t start = 0;
        for (std::size_t i = 0; i < text.size(); ++i) {
            for (U id : specials[static_cast<unsigned char>(text[i])]) {
                if (!special && model.types[id] != user_defined)
                    continue;
                if (!text.substr(i).starts_with(model.tokens[id]))
                    continue;
                ordinary(text.substr(start, i - start));
                output.push_back(id);
                start = i + model.tokens[id].size();
                i = start - 1;
                break;
            }
        }
        ordinary(text.substr(start));
        return output;
    }

    std::string piece(U id) const {
        const auto &token = model.tokens.at(id);
        if (model.types[id] != normal)
            return token;
        std::string result;
        result.reserve(token.size());
        for (std::size_t i = 0; i < token.size();) {
            U cp = static_cast<unsigned char>(token[i++]);
            if (cp >= 128) {
                if (cp < 0xc2 || cp > 0xc5 || i == token.size() || (token[i] & 0xc0) != 0x80)
                    throw std::runtime_error("Invalid GPT-2 byte spelling");
                cp = ((cp & 31) << 6) | (token[i++] & 63);
            }
            result.push_back(char(bytes.at(cp)));
        }
        return result;
    }
};

Tokenizer::Tokenizer(const Model &model) : impl(std::make_unique<Impl>(model)) {}
Tokenizer::~Tokenizer() = default;
std::vector<U> Tokenizer::encode(std::string_view text, bool special) const {
    return impl->encode(text, special);
}
std::string Tokenizer::piece(U token) const {
    return impl->piece(token);
}

std::string chat_prompt(std::string_view user) {
    std::string prompt = "<|im_start|>user\n";
    prompt.append(user);
    prompt += "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    return prompt;
}
} // namespace rdna2

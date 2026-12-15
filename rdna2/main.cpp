#include "engine.hpp"

#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace rdna2;

constexpr auto usage =
    "Usage: rdna2 -m MODEL -p PROMPT [--backend vulkan|cpu] [-n COUNT] [-c CONTEXT] [--chat] [--ids]\n"
    "  -m MODEL       Qwen3-0.6B Q8_0 GGUF file\n"
    "  -p PROMPT      Nonempty prompt, raw by default\n"
    "  --backend      Vulkan (default) or CPU; use lowercase names\n"
    "  -n COUNT       Maximum new tokens (default 32, 0 for tokenization only)\n"
    "  -c CONTEXT     Token positions available for input and decoding (1..2048, default 2048)\n"
    "  --chat         Format one non-thinking chat turn\n"
    "  --ids          Print prompt and generated token IDs to stderr, including stop tokens\n"
    "  -h, --help     Show this help\n";

U number(std::string_view option, std::string_view text) {
    U value;
    const auto end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || ptr != end)
        throw std::invalid_argument(std::string(option) + " requires a nonnegative integer");
    return value;
}
} // namespace

int main(int argc, char **argv) try {
    using namespace rdna2;
    std::string path;
    std::string_view prompt;
    Factory factory = make_vulkan;
    U count = 32, context = max_context;
    bool chat = false, ids = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option = argv[i];
        auto argument = [&]() -> std::string_view {
            if (++i == argc)
                throw std::invalid_argument("missing argument for " + std::string(option));
            return argv[i];
        };
        if (option == "--help" || option == "-h") {
            std::cout << usage;
            return 0;
        } else if (option == "-m")
            path = argument();
        else if (option == "-p")
            prompt = argument();
        else if (option == "-n")
            count = number(option, argument());
        else if (option == "-c")
            context = number(option, argument());
        else if (option == "--chat")
            chat = true;
        else if (option == "--ids")
            ids = true;
        else if (option == "--backend") {
            const auto backend = argument();
            if (backend == "cpu")
                factory = make_cpu;
            else if (backend == "vulkan")
                factory = make_vulkan;
            else
                throw std::invalid_argument("--backend must be cpu or vulkan");
        } else
            throw std::invalid_argument("unknown option: " + std::string(option));
    }
    if (path.empty())
        throw std::invalid_argument("-m requires a model path");
    if (prompt.empty())
        throw std::invalid_argument("-p requires a nonempty prompt");
    if (!context || context > max_context)
        throw std::invalid_argument("-c must be between 1 and " + std::to_string(max_context));

    const Model model = load_model(path);
    const Tokenizer tokenizer(model);
    const auto input = chat ? tokenizer.encode(chat_prompt(prompt), true) : tokenizer.encode(prompt);
    if (input.empty())
        throw std::runtime_error("prompt produced no tokens");
    // The final sampled token is emitted without consuming another cache position.
    if (input.size() > context || (count && count - 1 > context - input.size()))
        throw std::invalid_argument(
            "prompt (" + std::to_string(input.size()) +
            " tokens) and requested decoding exceed context; reduce -n or increase -c");
    if (ids) {
        std::cerr << "prompt:";
        for (U token : input)
            std::cerr << ' ' << token;
        std::cerr << '\n';
    }
    if (!count)
        return 0;

    Session session(model, context, factory);
    std::span<const float> logits;
    for (U token : input)
        logits = session.step(token);
    if (ids)
        std::cerr << "generated:";
    for (U remaining = count; remaining; --remaining) {
        const U token = greedy(logits);
        if (ids)
            std::cerr << ' ' << token;
        if (is_stop(token))
            break;
        std::cout << tokenizer.piece(token) << std::flush;
        if (!std::cout)
            throw std::runtime_error("failed to write generated text");
        if (remaining > 1)
            logits = session.step(token);
    }
    if (ids)
        std::cerr << '\n';
    return 0;
} catch (const std::exception &error) {
    std::cerr << "rdna2: " << error.what() << "\nTry rdna2 --help for usage.\n";
    return 1;
}

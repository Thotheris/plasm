#include "engine.hpp"
#include <ggml-backend.h>
#include <ggml-vulkan.h>
#include <llama.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {
using namespace rdna2;
using Scores = std::span<const float>;
constexpr U context = 128;

struct Runtime {
    Runtime() {
        ggml_backend_load_all();
        llama_backend_init();
    }
    ~Runtime() { llama_backend_free(); }
};

struct Expansion {
    char path[64] = "/tmp/rdna2-parity-XXXXXX.gguf";
    Expansion() {
        int fd = mkstemps(path, 5);
        if (fd < 0)
            throw std::runtime_error("cannot create temporary GGUF");
        close(fd);
    }
    ~Expansion() { unlink(path); }

    void expand(const char *source) const {
        auto p = llama_model_quantize_default_params();
        p.ftype = LLAMA_FTYPE_ALL_F32;
        p.allow_requantize = true;
        p.pure = true;
        if (llama_model_quantize(source, path, &p) != 0)
            throw std::runtime_error("Q8_0 to F32 expansion failed");
    }
};

ggml_backend_dev_t amd_vulkan() {
    const auto address = vulkan_pci_address();
    auto reg = ggml_backend_reg_by_name(GGML_VK_NAME);
    if (!reg)
        throw std::runtime_error("libllama Vulkan backend unavailable");
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
        auto dev = ggml_backend_reg_dev_get(reg, i);
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        if (props.device_id && props.device_id == address) {
            std::cerr << "libllama Q8_0: " << props.name << ' ' << props.description << " at " << address
                      << '\n';
            return dev;
        }
    }
    throw std::runtime_error("libllama Vulkan backend missing PCI device " + address);
}

struct Oracle {
    ggml_backend_dev_t devices[2];
    ggml_backend_buffer_type_t gpu_buffer{};
    bool saw_projection = false, wrong_device = false;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};
    const llama_vocab *dictionary;

    explicit Oracle(const char *path, ggml_backend_dev_t gpu = nullptr) : devices{gpu, nullptr} {
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.main_gpu = 0;
        mp.n_gpu_layers = gpu ? -1 : 0;
        mp.use_extra_bufts = false;
        model.reset(llama_model_load_from_file(path, mp));
        if (!model)
            throw std::runtime_error("libllama model load failed");
        dictionary = llama_model_get_vocab(model.get());
        if (llama_vocab_n_tokens(dictionary) != int(vocab))
            throw std::runtime_error("vocabulary size mismatch");
        auto cp = llama_context_default_params();
        cp.n_ctx = context;
        cp.n_batch = cp.n_ubatch = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k = cp.type_v = GGML_TYPE_F32;
        cp.offload_kqv = cp.op_offload = gpu != nullptr;
        if (gpu) {
            // Inspect scheduling without splitting the graph or reading tensors back.
            gpu_buffer = ggml_backend_dev_buffer_type(gpu);
            cp.cb_eval_user_data = this;
            cp.cb_eval = [](ggml_tensor *t, bool ask, void *data) {
                if (ask && t->op == GGML_OP_MUL_MAT && t->src[0]->type == GGML_TYPE_Q8_0) {
                    auto &oracle = *static_cast<Oracle *>(data);
                    oracle.saw_projection = true;
                    oracle.wrong_device |= ggml_backend_buffer_get_type(t->buffer) != oracle.gpu_buffer;
                }
                return !ask;
            };
        }
        ctx.reset(llama_init_from_model(model.get(), cp));
        if (!ctx)
            throw std::runtime_error("libllama context creation failed");
        batch.reset(llama_batch_ext_init(ctx.get()));
        if (!batch)
            throw std::runtime_error("libllama batch allocation failed");
    }

    void reset() { llama_memory_clear(llama_get_memory(ctx.get()), true); }

    Scores step(U id, llama_pos pos) {
        saw_projection = wrong_device = false;
        auto b = batch.get();
        llama_batch_ext_clear(b);
        if (llama_batch_ext_add_token(b, 0, id) != 0 || !llama_batch_ext_set_pos(b, 0, &pos) ||
            !llama_batch_ext_set_output_logits(b, 0, true) ||
            llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b) != 0)
            throw std::runtime_error("libllama decode failed at position " + std::to_string(pos));
        if (devices[0] && (!saw_projection || wrong_device))
            throw std::runtime_error("libllama Q8_0 projections not offloaded to selected Vulkan GPU at " +
                                     std::to_string(pos));
        auto scores = llama_get_logits_ith(ctx.get(), 0);
        if (!scores)
            throw std::runtime_error("missing libllama logits");
        return {scores, vocab};
    }
};

std::vector<U> check_text(const Tokenizer &tok, const llama_vocab *dict, std::string_view text,
                          bool special) {
    std::vector<llama_token> ids(text.size() + 1);
    int n = llama_tokenize(dict, text.data(), text.size(), ids.data(), ids.size(), false, special);
    auto actual = tok.encode(text, special);
    if (n < 0 || actual.size() != size_t(n))
        throw std::runtime_error("token count mismatch: " + std::string(text));
    std::string decoded;
    std::vector<char> buf(text.size() + 1);
    for (int i = 0; i < n; ++i) {
        if (actual[i] != U(ids[i]))
            throw std::runtime_error("token mismatch at " + std::to_string(i) + ": " + std::string(text));
        int len = llama_token_to_piece(dict, ids[i], buf.data(), buf.size(), 0, true);
        auto piece = tok.piece(actual[i]);
        if (len < 0 || piece != std::string_view(buf.data(), len))
            throw std::runtime_error("piece mismatch for token " + std::to_string(ids[i]));
        decoded += piece;
    }
    if (decoded != text)
        throw std::runtime_error("token round trip failed: " + std::string(text));
    return actual;
}

struct Prediction {
    const char *name;
    Scores logits;
    U token;
};

void compare(U pos, const Prediction &ref, const Prediction &actual, double limit, double rms_limit) {
    double peak = 0, sum = 0;
    U worst = 0;
    for (U i = 0; i < vocab; ++i) {
        double d = std::abs(double(ref.logits[i]) - actual.logits[i]);
        if (!std::isfinite(d))
            throw std::runtime_error(std::string(ref.name) + "/" + actual.name + " nonfinite logit " +
                                     std::to_string(i) + " at position " + std::to_string(pos));
        if (d > peak) {
            peak = d;
            worst = i;
        }
        sum += d * d;
    }
    double rms = std::sqrt(sum / vocab);
    if (peak > limit || rms > rms_limit || ref.token != actual.token) {
        float second = ref.logits[ref.token == 0 ? 1 : 0];
        for (U i = 0; i < vocab; ++i)
            if (i != ref.token)
                second = std::max(second, ref.logits[i]);
        std::ostringstream error;
        error << ref.name << '/' << actual.name << " position=" << pos << " greedy=" << ref.token << '/'
              << actual.token << " ref_gap=" << double(ref.logits[ref.token]) - second << " worst=" << worst
              << " ref=" << ref.logits[worst] << " actual=" << actual.logits[worst] << " max_abs=" << peak
              << " rmse=" << rms;
        throw std::runtime_error(error.str());
    }
    std::cout << "  " << ref.name << '/' << actual.name << " max_abs=" << peak << " rmse=" << rms << '\n';
}

void run(const char *path, bool offload) {
    Runtime runtime;
    auto model = load_model(path);
    Tokenizer tok(model);
    Oracle q8(path);
    auto dict = q8.dictionary;
    for (auto text : {"", "I'm I'LL we'd can't 123456.78\t  \r\n\n  ", "你好，世界！ مرحبا café é 𝄞",
                      "<|im_start|>user\n<|im_end|><|endoftext|>", "<think>\n\n</think>\n\n"})
        for (bool special : {false, true})
            check_text(tok, dict, text, special);
    constexpr std::string_view chat = "<|im_start|>user\nSay hello.<|im_end|>\n"
                                      "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    if (chat_prompt("Say hello.") != chat)
        throw std::runtime_error("chat template mismatch");
    auto raw = check_text(tok, dict, "The capital of France is", false);
    auto forced = check_text(tok, dict, " Paris.", false);
    auto dialogue = check_text(tok, dict, chat, true);

    Expansion temp;
    temp.expand(path);
    Oracle f32(temp.path);
    std::unique_ptr<Oracle> gpu;
    if (offload)
        gpu = std::make_unique<Oracle>(path, amd_vulkan());
    Session cpu(model, context, make_cpu), vk(model, context, make_vulkan);
    auto step = [&](U id) {
        U pos = cpu.position();
        return std::array{cpu.step(id), vk.step(id), f32.step(id, pos), q8.step(id, pos),
                          gpu ? gpu->step(id, pos) : Scores{}};
    };
    auto checkpoint = [&](U id) {
        U pos = cpu.position();
        auto [a, b, exact, quant, offloaded] = step(id);
        std::cout << "position=" << pos << " input=" << id;
        const Prediction host{"CPU", a, greedy(a)}, device{"Vulkan", b, greedy(b)};
        std::cout << " greedy=" << host.token << '\n';
        compare(pos, host, device, 0.005, 0.005);
        auto check_oracle = [&](const char *name, Scores logits, double limit, double rms_limit) {
            U best = U(std::max_element(logits.begin(), logits.end()) - logits.begin());
            const Prediction ref{name, logits, best};
            compare(pos, ref, host, limit, rms_limit);
            compare(pos, ref, device, limit, rms_limit);
        };
        check_oracle("F32", exact, 0.01, 0.01);
        check_oracle("Q8", quant, 2.0, 0.25);
        if (gpu)
            check_oracle("Q8-Vulkan", offloaded, 2.0, 0.25);
        return host.token;
    };
    auto prefill = [&](std::span<const U> ids) {
        for (U id : ids.first(ids.size() - 1))
            step(id);
        return checkpoint(ids.back());
    };
    std::cout << "raw + forced suffix\n";
    prefill(raw);
    for (U id : forced)
        checkpoint(id);
    cpu.reset();
    vk.reset();
    f32.reset();
    q8.reset();
    if (gpu)
        gpu->reset();
    std::cout << "chat + greedy decode\n";
    U next = prefill(dialogue);
    for (int i = 0; i < 4 && !is_stop(next); ++i)
        next = checkpoint(next);
    std::cout << "parity passed\n";
}
} // namespace

int main(int argc, char **argv) try {
    if (argc < 2 || argc > 3 || (argc == 3 && std::string_view(argv[2]) != "vulkan"))
        throw std::invalid_argument("usage: parity MODEL [vulkan]");
    run(argv[1], argc == 3);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "parity: " << e.what() << '\n';
    return 1;
}

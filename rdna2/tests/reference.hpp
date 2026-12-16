#pragma once

#include "engine.hpp"
#include <ggml-backend.h>
#ifndef PLASM_NATIVE_GFX1030
#include <ggml-vulkan.h>
#endif
#include <llama.h>

#include <cstddef>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace reference {

struct Runtime {
    Runtime() {
#ifdef PLASM_NATIVE_GFX1030
        // llama_backend_init() searches for plugins if the registry is empty.
        if (ggml_backend_reg_count() != 1 || !ggml_backend_reg_by_name("CPU"))
            throw std::runtime_error("native parity requires a CPU-only libllama build");
#else
        ggml_backend_load_all();
#endif
        llama_backend_init();
    }
    ~Runtime() { llama_backend_free(); }
};

#ifndef PLASM_NATIVE_GFX1030
inline ggml_backend_dev_t amd_vulkan() {
    const auto address = rdna2::vulkan_pci_address();
    auto reg = ggml_backend_reg_by_name(GGML_VK_NAME);
    if (!reg)
        throw std::runtime_error("libllama Vulkan backend unavailable");
    for (std::size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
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
#endif

struct Oracle {
    ggml_backend_dev_t devices[2];
    ggml_backend_buffer_type_t gpu_buffer{};
    bool saw_projection = false, wrong_device = false;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};
    const llama_vocab *dictionary;

    explicit Oracle(const char *path, ggml_backend_dev_t gpu = nullptr, rdna2::U ctx_length = 128,
                    bool check_placement = true)
        : devices{gpu, nullptr} {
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
        if (llama_vocab_n_tokens(dictionary) != int(rdna2::vocab))
            throw std::runtime_error("vocabulary size mismatch");
        auto cp = llama_context_default_params();
        cp.n_ctx = ctx_length;
        cp.n_batch = cp.n_ubatch = 1;
        cp.n_threads = cp.n_threads_batch = 8;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k = cp.type_v = GGML_TYPE_F32;
        cp.offload_kqv = cp.op_offload = gpu != nullptr;
        if (gpu && check_placement) {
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

    std::span<const float> step(rdna2::U id, llama_pos pos) {
        saw_projection = wrong_device = false;
        auto b = batch.get();
        llama_batch_ext_clear(b);
        if (llama_batch_ext_add_token(b, 0, id) != 0 || !llama_batch_ext_set_pos(b, 0, &pos) ||
            !llama_batch_ext_set_output_logits(b, 0, true) ||
            llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b) != 0)
            throw std::runtime_error("libllama decode failed at position " + std::to_string(pos));
        if (gpu_buffer && (!saw_projection || wrong_device))
            throw std::runtime_error("libllama Q8_0 projections not offloaded to selected Vulkan GPU at " +
                                     std::to_string(pos));
        auto scores = llama_get_logits_ith(ctx.get(), 0);
        if (!scores)
            throw std::runtime_error("missing libllama logits");
        return {scores, rdna2::vocab};
    }
};

} // namespace reference

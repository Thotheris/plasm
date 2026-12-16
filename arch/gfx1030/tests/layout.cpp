#include "layout.hpp"
#include "../runtime/kfd.h"
#include "../engines/qwen3/dispatch.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iterator>

extern "C" {
extern const std::uint64_t nasm_layout[], nasm_layout_count;
}

using gfx1030::Kernarg;
static_assert(sizeof(Kernarg) == KFD_KERNARG_SIZE);
static_assert(offsetof(q3_call, op) == 0);
static_assert(offsetof(q3_call, args) == sizeof(std::uint32_t));
static_assert(sizeof(q3_call::args) == sizeof(rdna2::Args));
static_assert(sizeof(q3_call) == sizeof(std::uint32_t) + sizeof(rdna2::Args));

struct Entry {
    const char *name;
    std::uint64_t value;
};

#define VALUE(expr) {#expr, static_cast<std::uint64_t>(expr)}
#define ARG(field) VALUE(offsetof(Kernarg, args) + offsetof(rdna2::Args, field))
constexpr Entry expected[] = {
    VALUE(sizeof(kfd_buffer)), VALUE(offsetof(kfd_buffer, va)), VALUE(offsetof(kfd_buffer, size)),
    VALUE(offsetof(kfd_buffer, cpu)), VALUE(sizeof(kfd_launch)), VALUE(offsetof(kfd_launch, image)),
    VALUE(offsetof(kfd_launch, blob_bytes)), VALUE(offsetof(kfd_launch, groups_x)),
    VALUE(offsetof(kfd_launch, local_x)), VALUE(offsetof(kfd_launch, kernarg)),
    VALUE(KFD_GTT), VALUE(KFD_VRAM), VALUE(KFD_EXEC),
    VALUE(KFD_CODE_OFFSET), VALUE(KFD_CODE_GUARD), VALUE(KFD_KERNARG_SIZE),
    VALUE(KFD_STAGE_NONE), VALUE(KFD_STAGE_INIT), VALUE(KFD_STAGE_ALLOC), VALUE(KFD_STAGE_BEGIN),
    VALUE(KFD_STAGE_EMIT), VALUE(KFD_STAGE_SUBMIT), VALUE(KFD_STAGE_WAIT), VALUE(KFD_STAGE_CLOSE),
    VALUE(sizeof(Kernarg)), VALUE(offsetof(Kernarg, weights)), VALUE(offsetof(Kernarg, arena)),
    ARG(dst), ARG(x), ARG(y), ARG(w), ARG(n), ARG(m), ARG(pos), ARG(aux),
    VALUE(offsetof(Kernarg, reserved)),
    VALUE(rdna2::Op::Embed), VALUE(rdna2::Op::Gemv), VALUE(rdna2::Op::Norm), VALUE(rdna2::Op::Rope),
    VALUE(rdna2::Op::Attention), VALUE(rdna2::Op::Add), VALUE(rdna2::Op::Swiglu),
    VALUE(rdna2::Op::Argmax), VALUE(rdna2::op_count),
};
#undef ARG
#undef VALUE

int main() {
    if (nasm_layout_count != std::size(expected)) {
        std::fprintf(stderr, "ABI entry count: NASM %zu, C++ %zu\n", nasm_layout_count, std::size(expected));
        return 1;
    }
    for (std::size_t i = 0; i < std::size(expected); ++i) {
        if (nasm_layout[i] != expected[i].value) {
            std::fprintf(stderr, "%s: NASM %zu, C++ %zu\n", expected[i].name, nasm_layout[i], expected[i].value);
            return 1;
        }
    }
}

#pragma once

#include "engines/qwen3/dispatch.h"
#include <span>

namespace native_test {
void start(const char *bdf, const char *seq);
const char *bdf();
void baseline();
uint64_t prepare(const kfd_buffer &weights, const kfd_buffer &arena, std::span<const q3_call> calls);
extern "C" int64_t before(const uint32_t *words, uint64_t count) noexcept;
void acquired();
void closed();
void done();
} // namespace native_test

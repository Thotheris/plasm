#pragma once

#include "engine.hpp"

namespace rdna2 {

std::unique_ptr<Backend> make_gfx1030(const Model &, U arena_size);

} // namespace rdna2

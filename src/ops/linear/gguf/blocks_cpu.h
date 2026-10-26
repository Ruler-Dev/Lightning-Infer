#pragma once

#include "core/weight.h"

#include <cstddef>
#include <span>

namespace infernix::ops::gguf {

void decode_blocks(QType format, std::span<const std::byte> encoded, std::span<float> decoded);

} // namespace infernix::ops::gguf

#pragma once

#include "core/weight.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::models::deepseek_v41::cpu {

inline constexpr std::size_t gguf_projection_tile_rows = 8;

[[nodiscard]] bool gguf_projection_avx2_available() noexcept;

void gguf_projection_tile_avx2(QType format, std::span<const std::byte> weights,
                               std::span<const std::uint16_t> input, std::span<float> output);

} // namespace infernix::models::deepseek_v41::cpu

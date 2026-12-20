#pragma once

#include "core/weight.h"

#include <cstddef>

namespace infernix::models::deepseek_v41::cpu::detail {

// Decodes 256 values: one 256-value block, or eight consecutive 32-value MXFP4 blocks.
using CanonicalBlockDecoderAvx2 = void (*)(const std::byte* encoded_block,
                                          float* decoded_256) noexcept;

[[nodiscard]] CanonicalBlockDecoderAvx2 canonical_block_decoder_avx2_unchecked(QType format) noexcept;

}

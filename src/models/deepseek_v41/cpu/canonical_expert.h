#pragma once

#include "models/deepseek_v41/cpu/canonical_projection.h"

namespace infernix::models::deepseek_v41::cpu {

void canonical_expert_avx2(const Weight& gate, const Weight& up, const Weight& down,
                           std::span<const std::uint16_t> input_tk,
                           std::span<float> output_tn, std::size_t tokens_t,
                           float swiglu_limit, unsigned workers = 1, bool fast_blocks = false);

}

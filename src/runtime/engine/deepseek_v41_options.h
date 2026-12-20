#pragma once

#include "infernix/types.h"

namespace infernix::runtime {

void validate_deepseek_v41_options(const EngineOptions& options);
[[nodiscard]] EngineOptions normalize_deepseek_v41_options(EngineOptions options);

} // namespace infernix::runtime

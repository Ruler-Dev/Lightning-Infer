#pragma once

#include "models/deepseek_v41/frontend/execution_adapter.h"
#include <filesystem>

namespace infernix::models::deepseek_v41 {

[[nodiscard]] Frontend make_artifact_frontend(const std::filesystem::path& artifact,
                                              std::uint32_t vocab_size, std::uint32_t max_context,
                                              const std::filesystem::path& chat_template,
                                              bool require_tokenizer);

} // namespace infernix::models::deepseek_v41

#pragma once

#include "models/deepseek_v41/frontend/chat_template.h"
#include "models/deepseek_v41/frontend/output_session.h"
#include "models/qwen3_5/ngram.h"

#include <functional>
#include <memory>

namespace infernix::models::deepseek_v41 {

struct FrontendTokenAdapter {
    using Encoder = std::function<std::vector<TokenId>(
        std::string_view, std::span<const text::ByteSpan>, std::size_t, const PreparationControl&)>;

    Encoder encode;
    OutputTokenDecoder decode;
};

struct FrontendOptions {
    std::uint32_t vocab_size  = 0;
    std::uint32_t max_context = 0;
    std::string tokenizer_config_json;
    std::string chat_template_jinja;
    FrontendTokenAdapter tokens;
    StopPolicy default_stop;
    ModelSamplingDefaults sampling;
};

class PreparedPrompt {
public:
    PreparedPrompt() noexcept                            = default;
    PreparedPrompt(PreparedPrompt&&) noexcept            = default;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept = default;
    PreparedPrompt(const PreparedPrompt&)                = delete;
    PreparedPrompt& operator=(const PreparedPrompt&)     = delete;

    [[nodiscard]] PromptSummary summary() const noexcept;
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept;

    [[nodiscard]] bool prefix_reuse_allowed() const noexcept { return allow_prefix_identity_; }

    [[nodiscard]] std::unique_ptr<qwen3_5::NgramArchive::Request>
    bind_ngram(qwen3_5::NgramArchive&, const NgramSessionHints&);

private:
    std::vector<TokenId> tokens_;
    PromptSummary summary_;
    PromptPreparationStats preparation_;
    bool has_tools_             = false;
    bool allow_prefix_identity_ = true;
    friend class Frontend;
};

class Frontend {
public:
    explicit Frontend(FrontendOptions options);
    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> tokens,
                                                bool allow_prefix_identity = true) const;
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] OutputSession
    make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                        const OutputOptions& output                       = {},
                        const ThinkingControlOptions& thinking            = {},
                        const std::optional<OutputConstraint>& constraint = {},
                        const ToolChoice& tool_choice                     = {}) const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const noexcept;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

struct ScoringTypes {
    using PreparedPrompt = deepseek_v41::PreparedPrompt;
};

} // namespace infernix::models::deepseek_v41

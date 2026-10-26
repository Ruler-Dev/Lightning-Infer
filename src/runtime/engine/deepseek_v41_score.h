#pragma once

#include "infernix/types.h"

#include <span>
#include <stdexcept>

namespace infernix::runtime {

void append_deepseek_v41_scores(std::span<const float> logits, TokenId target, std::uint32_t top_k,
                                std::span<const TokenId> candidates, ScoreResult& result);

template <class NativeProgram>
[[nodiscard]] ScoreResult
score_deepseek_v41_sequence(NativeProgram& program, std::span<const TokenId> tokens,
                            std::uint32_t capacity, std::uint32_t vocab_size,
                            std::uint32_t first_target, const ScoreOptions& options) {
    if (tokens.size() < 2 || tokens.size() > capacity || first_target == 0 ||
        first_target >= tokens.size() || options.top_k > kMaximumScoreTopTokens ||
        options.top_k > vocab_size || options.candidates_per_position > kMaximumScoreTopTokens ||
        options.candidates.size() !=
            (tokens.size() - first_target) * options.candidates_per_position) {
        throw std::invalid_argument("invalid DeepSeek causal score request");
    }
    const auto validate_token = [vocab_size](TokenId token) {
        if (token < 0 || static_cast<std::uint64_t>(token) >= vocab_size) {
            throw std::invalid_argument(
                "DeepSeek causal score token is outside the model vocabulary");
        }
    };
    for (const auto token : tokens) { validate_token(token); }
    for (const auto token : options.candidates) { validate_token(token); }
    program.reset();
    auto logits = program.prefill(tokens.first(first_target));
    ScoreResult result;
    for (std::size_t target = first_target; target < tokens.size(); ++target) {
        if (logits.size() != vocab_size) {
            throw std::logic_error("DeepSeek native Program returned an invalid logits domain");
        }
        const auto candidate_offset = (target - first_target) * options.candidates_per_position;
        append_deepseek_v41_scores(logits, tokens[target], options.top_k,
                                   std::span<const TokenId>(options.candidates)
                                       .subspan(candidate_offset, options.candidates_per_position),
                                   result);
        if (target + 1 < tokens.size()) { logits = program.step(tokens[target]); }
    }
    return result;
}

} // namespace infernix::runtime

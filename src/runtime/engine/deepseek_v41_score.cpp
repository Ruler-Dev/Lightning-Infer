#include "runtime/engine/deepseek_v41_score.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace infernix::runtime {

void append_deepseek_v41_scores(std::span<const float> logits, TokenId target, std::uint32_t top_k,
                                std::span<const TokenId> candidates, ScoreResult& result) {
    if (logits.empty() ||
        logits.size() > static_cast<std::uint64_t>(std::numeric_limits<TokenId>::max()) ||
        top_k > kMaximumScoreTopTokens || top_k > logits.size() ||
        candidates.size() > kMaximumScoreTopTokens) {
        throw std::invalid_argument("invalid DeepSeek causal score geometry");
    }
    const auto valid = [&](TokenId token) {
        return token >= 0 && static_cast<std::uint64_t>(token) < logits.size();
    };
    if (!valid(target) || !std::ranges::all_of(candidates, valid)) {
        throw std::invalid_argument("DeepSeek causal score token is outside the model vocabulary");
    }
    if (!std::ranges::all_of(logits, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("DeepSeek causal scoring received non-finite logits");
    }
    const double maximum = *std::ranges::max_element(logits);
    double partition     = 0;
    for (const auto value : logits) { partition += std::exp(static_cast<double>(value) - maximum); }
    const double normalization = std::log(partition);
    const auto logprob         = [&](TokenId token) {
        return static_cast<float>((static_cast<double>(logits[token]) - maximum) - normalization);
    };
    std::vector<TokenId> ranked;
    if (top_k != 0) {
        ranked.resize(logits.size());
        std::iota(ranked.begin(), ranked.end(), TokenId{0});
        std::partial_sort(
            ranked.begin(), ranked.begin() + top_k, ranked.end(), [&](TokenId left, TokenId right) {
                return logits[left] != logits[right] ? logits[left] > logits[right] : left < right;
            });
    }
    result.logprobs.push_back(logprob(target));
    for (std::uint32_t index = 0; index < top_k; ++index) {
        result.top_ids.push_back(ranked[index]);
        result.top_logprobs.push_back(logprob(ranked[index]));
    }
    for (const auto candidate : candidates) {
        result.candidate_logprobs.push_back(logprob(candidate));
    }
}

} // namespace infernix::runtime

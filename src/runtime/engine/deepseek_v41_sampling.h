#pragma once

#include "infernix/types.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::runtime {

inline void validate_deepseek_sampling(const ResolvedSamplingParameters& options) {
    if (!std::isfinite(options.temperature) || options.temperature < 0 || options.top_k < 0 ||
        !std::isfinite(options.top_p) || options.top_p <= 0 || options.top_p > 1 ||
        !std::isfinite(options.min_p) || options.min_p < 0 || options.min_p > 1 ||
        !std::isfinite(options.presence_penalty) || !std::isfinite(options.frequency_penalty)) {
        throw std::invalid_argument("DeepSeek sampling parameters are outside their domain");
    }
}

inline TokenId sample_deepseek_logits(std::span<const float> logits,
                                      const ResolvedSamplingParameters& options,
                                      std::span<const std::uint32_t> frequencies,
                                      std::mt19937_64& random) {
    validate_deepseek_sampling(options);
    if (logits.empty() || logits.size() != frequencies.size()) {
        throw std::invalid_argument("DeepSeek sampler vocabulary mismatch");
    }
    const auto adjusted = [&](std::size_t token) {
        if (!std::isfinite(logits[token])) {
            throw std::runtime_error("DeepSeek nonfinite logits");
        }
        return static_cast<double>(logits[token]) -
               (frequencies[token] ? options.presence_penalty : 0.0) -
               static_cast<double>(options.frequency_penalty) * frequencies[token];
    };
    std::size_t best = 0;
    double maximum   = adjusted(0);
    for (std::size_t token = 1; token < logits.size(); ++token) {
        const double value = adjusted(token);
        if (value > maximum) {
            best    = token;
            maximum = value;
        }
    }
    if (options.temperature == 0) { return static_cast<TokenId>(best); }
    std::vector<std::size_t> candidates(logits.size());
    std::iota(candidates.begin(), candidates.end(), 0);
    const auto precedes = [&](std::size_t left, std::size_t right) {
        const double first = adjusted(left), second = adjusted(right);
        return first > second || (first == second && left < right);
    };
    if (options.top_k > 0 && static_cast<std::size_t>(options.top_k) < candidates.size()) {
        const auto end = candidates.begin() + options.top_k;
        std::partial_sort(candidates.begin(), end, candidates.end(), precedes);
        candidates.resize(options.top_k);
    } else {
        std::sort(candidates.begin(), candidates.end(), precedes);
    }
    std::vector<double> weights;
    weights.reserve(candidates.size());
    double sum = 0;
    for (const auto token : candidates) {
        const double weight = std::exp((adjusted(token) - maximum) / options.temperature);
        if (weight < options.min_p) { break; }
        weights.push_back(weight);
        sum += weight;
    }
    const double threshold = sum * options.top_p;
    double cumulative      = 0;
    std::size_t retained   = 0;
    do {
        cumulative += weights.at(retained++);
    } while (retained < weights.size() && cumulative < threshold);
    weights.resize(retained);
    std::discrete_distribution<std::size_t> distribution(weights.begin(), weights.end());
    return static_cast<TokenId>(candidates[distribution(random)]);
}

// Both DSpark selectors run synchronously on the owning generation. Publication
// alone commits counts. Undo each occurrence, including duplicates, on every exit.
inline TokenId sample_deepseek_prefix(std::span<const float> logits,
                                      const ResolvedSamplingParameters& options,
                                      std::vector<std::uint32_t>& frequencies,
                                      std::span<const TokenId> prefix,
                                      std::mt19937_64& random) {
    struct RestoreCounts {
        std::vector<std::uint32_t>& counts;
        std::span<const TokenId> tokens;
        std::size_t applied = 0;
        ~RestoreCounts() {
            while (applied) { --counts[tokens[--applied]]; }
        }
    } restore{frequencies, prefix};
    for (const auto token : prefix) {
        ++frequencies.at(token);
        ++restore.applied;
    }
    return sample_deepseek_logits(logits, options, frequencies, random);
}

} // namespace infernix::runtime

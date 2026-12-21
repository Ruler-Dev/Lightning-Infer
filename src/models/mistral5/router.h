// Host-side expert selection for prefill, decode and MTP.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::models::mistral5 {

// Bias affects selection only. Callers normalize the original, unbiased logits.
// Keep the Flash path free of a sigmoid pass and allocate Nano scratch once per batch.
inline void rank_experts(std::vector<std::uint32_t>& ids, std::vector<float>& selection,
                         const float* logits, std::span<const float> bias, std::uint32_t count,
                         std::uint32_t used, bool score_bias, bool partial) {
    if (bias.size() != count || used > count) {
        throw std::invalid_argument("Mistral 5: inconsistent router dimensions");
    }
    ids.resize(count);
    std::iota(ids.begin(), ids.end(), 0U);
    if (score_bias) {
        selection.resize(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            const float e = std::exp(-std::abs(logits[i]));
            selection[i] = (logits[i] < 0 ? e : 1.0F) / (1.0F + e) + bias[i];
        }
    }
    const auto key = [&](std::uint32_t i) {
        return score_bias ? selection[i] : logits[i] + bias[i];
    };
    const auto higher = [&](std::uint32_t l, std::uint32_t r) {
        const float left = key(l), right = key(r);
        return left == right ? l < r : left > right;
    };
    if (partial) {
        std::partial_sort(ids.begin(), ids.begin() + used, ids.end(), higher);
    } else {
        std::stable_sort(ids.begin(), ids.end(), higher);
    }
    ids.resize(used);
}

} // namespace infernix::models::mistral5

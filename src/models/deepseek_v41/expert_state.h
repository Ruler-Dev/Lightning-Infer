#pragma once

#include "models/deepseek_v41/expert_class_cache.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::models::deepseek_v41 {

inline ExpertClassCache::SavedState
merge_expert_device_states(std::span<const ExpertClassCache::SavedState> states,
                           std::uint32_t layers, std::uint32_t experts) {
    const auto keys = std::uint64_t(layers) * experts;
    if (!layers || !experts || keys > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("DeepSeek expert state: invalid geometry");
    }
    ExpertClassCache::SavedState result;
    result.counts.resize(static_cast<std::size_t>(keys));
    std::vector<bool> ranked(static_cast<std::size_t>(keys));
    for (const auto& state : states) {
        if (!state.counts.empty() && state.counts.size() != keys) {
            throw std::invalid_argument("DeepSeek expert state: global key extent required");
        }
        for (std::size_t key = 0; key < state.counts.size(); ++key) {
            result.counts[key] = std::max(result.counts[key], state.counts[key]);
        }
        for (const auto key : state.ranked) {
            if (key >= keys) { throw std::invalid_argument("DeepSeek expert state: invalid key"); }
            if (!ranked[key]) {
                ranked[key] = true;
                result.ranked.push_back(key);
            }
        }
    }
    std::stable_sort(result.ranked.begin(), result.ranked.end(), [&](auto first, auto second) {
        return result.counts[first] > result.counts[second];
    });
    return result;
}

} // namespace infernix::models::deepseek_v41

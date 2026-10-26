#pragma once

#include "models/deepseek_v41/expert_class_cache.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {

inline ExpertClassCache::SavedState
expert_initial_state(const ExpertClassCache::SavedState& profile, std::uint32_t layers,
                     std::uint32_t experts) {
    const auto total = std::uint64_t(layers) * experts;
    if (!layers || !experts || total > std::numeric_limits<std::uint32_t>::max() ||
        (!profile.counts.empty() && profile.counts.size() != total)) {
        throw std::invalid_argument("DeepSeek initial expert profile geometry");
    }
    ExpertClassCache::SavedState result;
    result.counts = profile.counts;
    if (result.counts.empty()) { result.counts.resize(static_cast<std::size_t>(total)); }
    std::vector<bool> seen(static_cast<std::size_t>(total));
    result.ranked.reserve(static_cast<std::size_t>(total));
    for (auto key : profile.ranked) {
        if (key >= total) { throw std::invalid_argument("DeepSeek initial expert profile key"); }
        if (!seen[key]) {
            result.ranked.push_back(key);
            seen[key] = true;
        }
    }
    const auto fallback_begin = result.ranked.size();
    for (std::uint32_t expert = 0; expert < experts; ++expert) {
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            const auto key = layer * experts + expert;
            if (!seen[key]) { result.ranked.push_back(key); }
        }
    }
    std::stable_sort(
        result.ranked.begin() + fallback_begin, result.ranked.end(),
        [&](auto left, auto right) { return result.counts[left] > result.counts[right]; });
    return result;
}

} // namespace infernix::models::deepseek_v41

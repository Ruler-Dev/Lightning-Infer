#pragma once

#include "models/deepseek_v41/expert_class_cache.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace infernix::models::deepseek_v41 {

template <class SeedSegment, class LoadKey>
std::uint32_t fill_initial_expert_tiers(const ExpertClassCache::SavedState& state,
                                      std::size_t segments, SeedSegment&& seed_segment,
                                      LoadKey&& load_key) {
    for (std::size_t segment = 0; segment < segments; ++segment) { seed_segment(segment); }
    std::uint32_t loaded = 0;
    for (auto key : state.ranked) { loaded += load_key(key); }
    return loaded;
}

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
    for (std::uint32_t expert = 0; expert < experts; ++expert) {
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            const auto key = layer * experts + expert;
            if (!seen[key]) { result.ranked.push_back(key); }
        }
    }
    std::stable_sort(
        result.ranked.begin(), result.ranked.end(),
        [&](auto left, auto right) { return result.counts[left] > result.counts[right]; });
    return result;
}

// INFERNIX_DEEPSEEK_EXPERT_CPU_COST_RANK (ProgramToggles::expert_cpu_cost_rank): reorders an
// initial ranking (expert_initial_state) before the tiers are filled in that order, so that the
// VRAM tiers hold the experts whose CPU runs would cost the most. Mode 1 ranks by
// count x cpu_seconds(key) (count alone when every expert costs the same), mode 2 by
// count x cpu_seconds(key) / bytes(key) (CPU time saved per VRAM byte: the greedy order of the
// knapsack the fixed-size tiers solve). Stable (ties keep the count order); mode 0 changes
// nothing. Placement only: no expert's arithmetic depends on the order.
template <class CpuSeconds, class Bytes>
void rank_experts_by_cpu_cost(ExpertClassCache::SavedState& state, std::uint32_t mode,
                              CpuSeconds&& cpu_seconds, Bytes&& bytes) {
    if (mode == 0) { return; }
    if (mode > 2) { throw std::invalid_argument("DeepSeek EXPERT_CPU_COST_RANK must be 0, 1 or 2"); }
    std::vector<double> value(state.counts.size());
    for (const auto key : state.ranked) {
        if (key >= value.size()) { throw std::invalid_argument("DeepSeek cost rank key"); }
        auto score = double(state.counts[key]) * double(cpu_seconds(key));
        if (mode == 2) { score /= double(std::max<std::uint64_t>(1, bytes(key))); }
        value[key] = score;
    }
    std::stable_sort(state.ranked.begin(), state.ranked.end(),
                     [&](auto left, auto right) { return value[left] > value[right]; });
}

} // namespace infernix::models::deepseek_v41

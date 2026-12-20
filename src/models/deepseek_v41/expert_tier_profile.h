#pragma once

#include "models/deepseek_v41/expert_residency.h"

#include <cstdio>
#include <span>

namespace infernix::models::deepseek_v41 {

inline void emit_expert_tier_profile(std::span<const ExpertTierUsage> segments) {
    for (std::size_t segment = 0; segment < segments.size(); ++segment) {
        const auto& usage = segments[segment];
        std::fprintf(stderr,
                     "deepseek_expert_coverage segment=%zu unique_keys=%llu unique_bytes=%llu duplicate_bytes=%llu\n",
                     segment, static_cast<unsigned long long>(usage.unique_keys),
                     static_cast<unsigned long long>(usage.unique_bytes),
                     static_cast<unsigned long long>(usage.duplicate_bytes));
        const std::array tiers{std::span<const ExpertClassCache::ClassUsage>(usage.device),
                               std::span<const ExpertClassCache::ClassUsage>(usage.host)};
        const std::array capacities{usage.device_capacity, usage.host_capacity};
        for (std::size_t tier = 0; tier < tiers.size(); ++tier) {
            std::uint64_t ready_bytes = 0, loading_bytes = 0, ready = 0, loading = 0;
            for (const auto& entry : tiers[tier]) {
                ready_bytes += entry.ready_bytes;
                loading_bytes += entry.loading_bytes;
                ready += entry.ready;
                loading += entry.loading;
                std::fprintf(stderr,
                             "deepseek_expert_class segment=%zu tier=%s frame_bytes=%llu "
                             "ready=%u loading=%u readers=%u ready_bytes=%llu loading_bytes=%llu\n",
                             segment, tier ? "RAM" : "VRAM",
                             static_cast<unsigned long long>(entry.frame_bytes), entry.ready,
                             entry.loading, entry.readers,
                             static_cast<unsigned long long>(entry.ready_bytes),
                             static_cast<unsigned long long>(entry.loading_bytes));
            }
            std::fprintf(
                stderr,
                "deepseek_expert_tier segment=%zu tier=%s capacity_bytes=%llu "
                "ready=%llu loading=%llu ready_bytes=%llu loading_bytes=%llu\n",
                segment, tier ? "RAM" : "VRAM", static_cast<unsigned long long>(capacities[tier]),
                static_cast<unsigned long long>(ready), static_cast<unsigned long long>(loading),
                static_cast<unsigned long long>(ready_bytes),
                static_cast<unsigned long long>(loading_bytes));
        }
    }
}

} // namespace infernix::models::deepseek_v41

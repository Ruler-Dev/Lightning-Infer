#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models::deepseek_v41 {

// Exclusive layer limit for one complete internal chunk. Run the first ratio-one
// source in full, including its compressor. Later indexers only select from this
// bank for their current column. Each skipped layer expands a dependency by W-1.
// Retain another W full columns so every ring is valid at this call's checkpoint.
inline std::uint32_t prompt_layer_limit(std::span<const std::uint32_t> ratios,
                                        const std::vector<bool>& kv_source,
                                        std::span<const std::uint32_t> engram,
                                        std::uint32_t window, std::uint32_t remaining) {
    const auto layers = static_cast<std::uint32_t>(ratios.size());
    if (!window || kv_source.size() != layers) { return layers; }
    std::uint32_t source = 0;
    while (source < layers && ratios[source] != 1) { ++source; }
    if (!source || source == layers || !kv_source[source]) { return layers; }
    const auto limit = source + 1;
    for (auto layer = limit; layer < layers; ++layer) {
        if (ratios[layer] != 1 || kv_source[layer]) { return layers; }
    }
    for (auto layer : engram) {
        if (layer >= limit) { return layers; }
    }
    const auto required = std::uint64_t(layers - limit) * (window - 1) + window;
    return remaining >= required ? limit : layers;
}

struct ExpertRoute {
    std::uint32_t column, rank;
    bool operator==(const ExpertRoute&) const = default;
};

inline std::vector<std::vector<ExpertRoute>> group_expert_routes(std::span<const std::int32_t> ids,
                                                                 std::uint32_t columns,
                                                                 std::uint32_t top_k,
                                                                 std::uint32_t experts) {
    if (!columns || !top_k || top_k > experts || ids.size() != std::uint64_t(columns) * top_k) {
        throw std::invalid_argument("DeepSeek prefill: inconsistent routing extent");
    }
    std::vector<std::vector<ExpertRoute>> groups(experts);
    for (std::uint32_t column = 0; column < columns; ++column) {
        for (std::uint32_t rank = 0; rank < top_k; ++rank) {
            const auto id = ids[std::size_t(column) * top_k + rank];
            if (id < 0 || std::uint32_t(id) >= experts) {
                throw std::invalid_argument("DeepSeek prefill: invalid expert ID");
            }
            for (std::uint32_t earlier = 0; earlier < rank; ++earlier) {
                if (ids[std::size_t(column) * top_k + earlier] == id) {
                    throw std::invalid_argument("DeepSeek prefill: duplicate expert in one token");
                }
            }
            groups[id].push_back({column, rank});
        }
    }
    return groups;
}

// Residency-aware layer-walk placement (ProgramToggles::prefill_local_moe). Every routed job
// (column, rank) gets one packed output slot: the jobs of experts computed by the owner device first,
// then those computed by the MoE worker, each part in (expert ascending, job) order, which is the
// order execute_prompt_experts visits them. The owner combines column by column in rank order
// reading slot[column * top_k + rank], so the routed sum keeps the order of the single-device path.
struct PrefillPlacement {
    std::vector<std::uint8_t> on_owner;  // per expert ID: computed on the owner device
    std::vector<std::uint32_t> slot;     // per (column * top_k + rank): packed output slot
    std::uint32_t owner_slots = 0, worker_slots = 0;
};

inline PrefillPlacement place_prefill_routes(const std::vector<std::vector<ExpertRoute>>& groups,
                                             std::span<const std::uint8_t> owner_resident,
                                             std::uint32_t columns, std::uint32_t top_k) {
    if (owner_resident.size() != groups.size() || !columns || !top_k) {
        throw std::invalid_argument("DeepSeek prefill placement: inconsistent extent");
    }
    PrefillPlacement result;
    result.on_owner.assign(groups.size(), 0);
    constexpr auto unassigned = std::uint32_t(-1);
    result.slot.assign(std::size_t(columns) * top_k, unassigned);
    for (std::size_t id = 0; id < groups.size(); ++id) {
        result.on_owner[id] = owner_resident[id] != 0 && !groups[id].empty();
    }
    std::uint32_t next = 0;
    for (const bool owner : {true, false}) {
        const auto first = next;
        for (std::size_t id = 0; id < groups.size(); ++id) {
            if ((result.on_owner[id] != 0) != owner) { continue; }
            for (const auto job : groups[id]) {
                if (job.column >= columns || job.rank >= top_k) {
                    throw std::invalid_argument("DeepSeek prefill placement: job outside extent");
                }
                auto& target = result.slot[std::size_t(job.column) * top_k + job.rank];
                if (target != unassigned) {
                    throw std::invalid_argument("DeepSeek prefill placement: duplicate job");
                }
                target = next++;
            }
        }
        (owner ? result.owner_slots : result.worker_slots) = next - first;
    }
    if (next != result.slot.size()) {
        throw std::invalid_argument("DeepSeek prefill placement: incomplete routing");
    }
    return result;
}

inline std::pair<std::uint32_t, std::uint32_t>
compressed_rows(std::uint32_t begin, std::uint32_t end, std::uint32_t ratio) {
    if (end < begin || (ratio != 1 && ratio != 2)) {
        throw std::invalid_argument("DeepSeek: invalid compressed transfer interval");
    }
    return {begin / ratio, end / ratio};
}

} // namespace infernix::models::deepseek_v41

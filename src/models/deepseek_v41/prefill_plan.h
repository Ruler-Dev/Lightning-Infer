#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models::deepseek_v41 {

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

inline std::pair<std::uint32_t, std::uint32_t>
compressed_rows(std::uint32_t begin, std::uint32_t end, std::uint32_t ratio) {
    if (end < begin || (ratio != 1 && ratio != 2)) {
        throw std::invalid_argument("DeepSeek: invalid compressed transfer interval");
    }
    return {begin / ratio, end / ratio};
}

} // namespace infernix::models::deepseek_v41

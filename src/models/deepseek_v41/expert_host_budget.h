#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::models::deepseek_v41 {

struct ExpertHostBudget {
    std::uint64_t requested_bytes = 0;
    std::uint64_t useful_bytes    = 0;
    bool automatic                = false;
};

[[nodiscard]] inline std::uint64_t expert_host_tracking_allowance(std::uint64_t usable) {
    return usable / 65 + (usable % 65 != 0);
}

namespace expert_host_budget_detail {

inline void add_bytes(std::uint64_t& total, std::uint64_t bytes) {
    if (bytes > (std::numeric_limits<std::uint64_t>::max)() - total) {
        throw std::overflow_error("DeepSeek host budget: byte sum overflow");
    }
    total += bytes;
}

struct Share {
    std::uint64_t bytes     = 0;
    std::uint64_t remainder = 0;
};

inline Share proportional_share(std::uint64_t budget, std::uint64_t weight,
                                std::uint64_t total) noexcept {
    Share result;
    for (unsigned bit = 64; bit != 0; --bit) {
        result.bytes *= 2;
        if (result.remainder >= total - result.remainder) {
            result.remainder -= total - result.remainder;
            ++result.bytes;
        } else {
            result.remainder += result.remainder;
        }
        if ((weight >> (bit - 1)) & 1U) {
            if (result.remainder >= total - budget) {
                result.remainder -= total - budget;
                ++result.bytes;
            } else {
                result.remainder += budget;
            }
        }
    }
    return result;
}

} // namespace expert_host_budget_detail

[[nodiscard]] inline std::vector<std::uint64_t>
plan_expert_host_budgets(std::uint64_t available, std::uint64_t reserve,
                         std::span<const ExpertHostBudget> segments) {
    constexpr std::uint64_t gib              = 1024ULL * 1024 * 1024;
    constexpr std::uint64_t maximum_headroom = 256ULL * 1024 * 1024;
    if (reserve < 4 * gib || reserve > 64 * gib) {
        throw std::invalid_argument("DeepSeek host budget: reserve must be 4..64 GiB");
    }
    if (segments.empty()) { throw std::invalid_argument("DeepSeek host budget: no segments"); }
    if (available < reserve) {
        throw std::invalid_argument("DeepSeek host budget: reserve exceeds available memory");
    }
    const auto after_reserve     = available - reserve;
    const auto headroom          = (std::min)(maximum_headroom, after_reserve / 16);
    const auto capacity          = after_reserve - headroom;
    std::uint64_t explicit_bytes = 0, automatic_useful = 0;
    for (const auto& segment : segments) {
        if (segment.automatic) {
            if (segment.requested_bytes || !segment.useful_bytes) {
                throw std::invalid_argument("DeepSeek host budget: automatic requires positive "
                                            "useful bytes and no request");
            }
            expert_host_budget_detail::add_bytes(automatic_useful, segment.useful_bytes);
        } else {
            expert_host_budget_detail::add_bytes(explicit_bytes, segment.requested_bytes);
        }
    }
    if (explicit_bytes > capacity) {
        throw std::invalid_argument(
            "DeepSeek host budget: explicit budgets exceed available capacity");
    }
    std::vector<std::uint64_t> result(segments.size());
    const auto automatic_budget = (std::min)(capacity - explicit_bytes, automatic_useful);

    struct Remainder {
        std::size_t index;
        std::uint64_t bytes;
    };

    std::vector<Remainder> remainders;
    std::uint64_t assigned = 0;
    for (std::size_t index = 0; index < segments.size(); ++index) {
        const auto& segment = segments[index];
        if (!segment.automatic) {
            result[index] = segment.requested_bytes;
        } else if (automatic_budget == automatic_useful) {
            result[index] = segment.useful_bytes;
        } else if (automatic_budget) {
            const auto share = expert_host_budget_detail::proportional_share(
                automatic_budget, segment.useful_bytes, automatic_useful);
            result[index] = share.bytes;
            assigned += share.bytes;
            remainders.push_back({index, share.remainder});
        }
    }
    if (!remainders.empty()) {
        std::sort(remainders.begin(), remainders.end(), [](const auto& left, const auto& right) {
            return left.bytes != right.bytes ? left.bytes > right.bytes : left.index < right.index;
        });
        auto remaining = automatic_budget - assigned;
        for (const auto& remainder : remainders) {
            if (!remaining) { break; }
            ++result[remainder.index];
            --remaining;
        }
    }
    return result;
}

} // namespace infernix::models::deepseek_v41

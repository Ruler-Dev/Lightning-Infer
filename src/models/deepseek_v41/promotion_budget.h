#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {

// Per-round (one decode token) allowance for expert promotions on one device. Zero means
// unlimited for each limit. The time limit is charged with the measured duration of the copies
// a promotion adds, so it is link-speed aware by construction: the same seconds admit about
// seven times fewer promotions on the PRO 4000's Gen3 x4 link (~3.1 GB/s) than on the 5080's
// Gen4 x16 link (~23 GB/s). The count limit bounds promotions per round independently of size.
class ExpertPromotionBudget {
public:
    ExpertPromotionBudget(std::uint64_t bytes, double seconds, std::uint32_t count = 0)
        : byte_limit_(bytes), time_limit_(seconds), count_limit_(count) {
        if (!std::isfinite(seconds) || seconds < 0) {
            throw std::invalid_argument("DeepSeek: invalid promotion time budget");
        }
    }

    bool admits(std::uint64_t bytes) const noexcept {
        return (!byte_limit_ ||
                (used_bytes_ <= byte_limit_ && bytes <= byte_limit_ - used_bytes_)) &&
               (!time_limit_ || used_seconds_ < time_limit_) &&
               (!count_limit_ || used_count_ < count_limit_);
    }

    // Charges completed transfer bytes and seconds; `promotions` (0 or 1) charges the count.
    void complete(std::uint64_t bytes, double seconds, std::uint32_t promotions = 0) {
        if (!admits(bytes) || !std::isfinite(seconds) || seconds < 0 || promotions > 1 ||
            bytes > std::numeric_limits<std::uint64_t>::max() - used_bytes_ ||
            seconds > std::numeric_limits<double>::max() - used_seconds_) {
            throw std::invalid_argument("DeepSeek: invalid completed promotion");
        }
        used_bytes_ += bytes;
        used_seconds_ += seconds;
        used_count_ += promotions;
    }

    // Charges what a committed promotion actually cost even when it overran the remaining
    // allowance (a promotion is admitted before its copies are timed); the round then admits
    // nothing more.
    void charge(std::uint64_t bytes, double seconds, std::uint32_t promotions) noexcept {
        used_bytes_ = bytes > std::numeric_limits<std::uint64_t>::max() - used_bytes_
                          ? std::numeric_limits<std::uint64_t>::max()
                          : used_bytes_ + bytes;
        if (std::isfinite(seconds) && seconds > 0) { used_seconds_ += seconds; }
        used_count_ = promotions > std::numeric_limits<std::uint32_t>::max() - used_count_
                          ? std::numeric_limits<std::uint32_t>::max()
                          : used_count_ + promotions;
    }

    void begin_round() noexcept {
        used_bytes_   = 0;
        used_seconds_ = 0;
        used_count_   = 0;
    }

    std::uint32_t used_count() const noexcept { return used_count_; }

private:
    std::uint64_t byte_limit_, used_bytes_ = 0;
    double time_limit_, used_seconds_      = 0;
    std::uint32_t count_limit_, used_count_ = 0;
};

} // namespace infernix::models::deepseek_v41

#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {

class ExpertPromotionBudget {
public:
    ExpertPromotionBudget(std::uint64_t bytes, double seconds)
        : byte_limit_(bytes), time_limit_(seconds) {
        if (!std::isfinite(seconds) || seconds < 0) {
            throw std::invalid_argument("DeepSeek: invalid promotion time budget");
        }
    }

    bool admits(std::uint64_t bytes) const noexcept {
        return (!byte_limit_ ||
                (used_bytes_ <= byte_limit_ && bytes <= byte_limit_ - used_bytes_)) &&
               (!time_limit_ || used_seconds_ < time_limit_);
    }

    void complete(std::uint64_t bytes, double seconds) {
        if (!admits(bytes) || !std::isfinite(seconds) || seconds < 0 ||
            bytes > std::numeric_limits<std::uint64_t>::max() - used_bytes_ ||
            seconds > std::numeric_limits<double>::max() - used_seconds_) {
            throw std::invalid_argument("DeepSeek: invalid completed promotion");
        }
        used_bytes_ += bytes;
        used_seconds_ += seconds;
    }

    void begin_round() noexcept {
        used_bytes_   = 0;
        used_seconds_ = 0;
    }

private:
    std::uint64_t byte_limit_, used_bytes_ = 0;
    double time_limit_, used_seconds_      = 0;
};

} // namespace infernix::models::deepseek_v41

#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {

struct ExpertReuseCosts {
    double cpu_seconds_per_use = 0;
    double upload_seconds = 0;
    double gpu_seconds_per_use = 0;
};

struct ExpertReuseDecision {
    bool force_upload = false;
};

[[nodiscard]] inline ExpertReuseDecision expert_reuse_decision(std::uint64_t observed_uses,
                                                              ExpertReuseCosts costs) {
    if (!std::isfinite(costs.cpu_seconds_per_use) || costs.cpu_seconds_per_use < 0 ||
        !std::isfinite(costs.upload_seconds) || costs.upload_seconds < 0 ||
        !std::isfinite(costs.gpu_seconds_per_use) || costs.gpu_seconds_per_use < 0) {
        throw std::invalid_argument("DeepSeek expert reuse: invalid observed costs");
    }
    if (observed_uses < 2 || costs.cpu_seconds_per_use == 0 || costs.upload_seconds == 0 ||
        costs.cpu_seconds_per_use <= costs.gpu_seconds_per_use) {
        return {};
    }
    const double upload_seconds_per_use = costs.upload_seconds / static_cast<double>(observed_uses);
    const double saved_seconds_per_use = costs.cpu_seconds_per_use - costs.gpu_seconds_per_use;
    return {upload_seconds_per_use < saved_seconds_per_use};
}

}

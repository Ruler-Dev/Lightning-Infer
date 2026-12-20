#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace infernix::runtime {

struct AttentionLogitMetrics {
    double max_abs = 0;
    double max_kl = 0;
    double min_margin = std::numeric_limits<double>::infinity();
    std::uint64_t positions = 0;
    std::uint64_t greedy_mismatches = 0;
};

namespace attention_metrics_detail {

struct Distribution {
    double maximum;
    double log_partition;
    double margin;
    std::size_t argmax;
};

inline Distribution distribution(std::span<const float> logits) {
    if (logits.empty()) { throw std::invalid_argument("attention logits must be nonempty"); }
    double maximum = -std::numeric_limits<double>::infinity();
    double second = -std::numeric_limits<double>::infinity();
    std::size_t argmax = 0;
    for (std::size_t index = 0; index < logits.size(); ++index) {
        const double value = logits[index];
        if (!std::isfinite(value)) {
            throw std::invalid_argument("attention logits must be finite");
        }
        if (value > maximum) {
            second = maximum;
            maximum = value;
            argmax = index;
        } else if (value > second) {
            second = value;
        }
    }
    double partition = 0;
    for (const float value : logits) {
        partition += std::exp(static_cast<double>(value) - maximum);
    }
    return {maximum, std::log(partition), maximum - second, argmax};
}

}

inline void observe_attention_logits(AttentionLogitMetrics& metrics,
                                     std::span<const float> reference,
                                     std::span<const float> candidate) {
    if (reference.size() != candidate.size()) {
        throw std::invalid_argument("attention logit widths must match");
    }
    const auto baseline = attention_metrics_detail::distribution(reference);
    const auto observed = attention_metrics_detail::distribution(candidate);
    double max_abs = 0;
    double divergence = 0;
    for (std::size_t index = 0; index < reference.size(); ++index) {
        const double reference_value = reference[index];
        const double candidate_value = candidate[index];
        max_abs = std::max(max_abs, std::abs(reference_value - candidate_value));
        const double reference_log_probability =
            (reference_value - baseline.maximum) - baseline.log_partition;
        const double candidate_log_probability =
            (candidate_value - observed.maximum) - observed.log_partition;
        divergence += std::exp(reference_log_probability) *
                      (reference_log_probability - candidate_log_probability);
    }
    metrics.max_abs = std::max(metrics.max_abs, max_abs);
    metrics.max_kl = std::max(metrics.max_kl, std::max(0.0, divergence));
    metrics.min_margin = std::min(metrics.min_margin, baseline.margin);
    ++metrics.positions;
    if (baseline.argmax != observed.argmax) { ++metrics.greedy_mismatches; }
}

inline double attention_negative_log_likelihood(std::span<const float> logits,
                                                std::int32_t target) {
    if (target < 0 || static_cast<std::size_t>(target) >= logits.size()) {
        throw std::invalid_argument("attention target is outside the logit width");
    }
    const auto normalized = attention_metrics_detail::distribution(logits);
    return (normalized.maximum - static_cast<double>(logits[static_cast<std::size_t>(target)])) +
           normalized.log_partition;
}

inline bool attention_logits_pass(const AttentionLogitMetrics& metrics) {
    return metrics.positions > 0 && metrics.greedy_mismatches == 0 && metrics.max_abs <= 0.05 &&
           metrics.max_kl <= 1e-5;
}

}

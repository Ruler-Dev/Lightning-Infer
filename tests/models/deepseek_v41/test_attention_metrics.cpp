#include "runtime/engine/deepseek_v41_attention_metrics.h"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>

namespace {

using namespace infernix::runtime;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <typename Function>
void rejects(Function function) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

void identical_and_shifted() {
    AttentionLogitMetrics metrics;
    require(!attention_logits_pass(metrics), "empty metrics must fail");
    require(std::isinf(metrics.min_margin), "initial margin must be infinite");
    const std::array<float, 3> reference{2, 0, -2};
    observe_attention_logits(metrics, reference, reference);
    require(metrics.positions == 1 && metrics.greedy_mismatches == 0, "identical counts");
    require(metrics.max_abs == 0 && metrics.max_kl == 0, "identical errors");
    require(metrics.min_margin == 2 && attention_logits_pass(metrics), "identical gate");
    const std::array<float, 3> shifted{10, 8, 6};
    observe_attention_logits(metrics, reference, shifted);
    require(metrics.positions == 2 && metrics.max_abs == 8, "shift accumulates absolute error");
    require(metrics.max_kl == 0 && metrics.greedy_mismatches == 0, "shift preserves distribution");
    require(!attention_logits_pass(metrics), "uniform shift must fail absolute gate");
}

void margins_and_ties() {
    AttentionLogitMetrics metrics;
    const std::array<float, 3> reference{1, 1.0001f, -4};
    const std::array<float, 3> candidate{1.0002f, 1, -4};
    observe_attention_logits(metrics, reference, candidate);
    require(metrics.greedy_mismatches == 1 && !attention_logits_pass(metrics), "near-tie mismatch");
    require(metrics.min_margin == static_cast<double>(reference[1]) - reference[0],
            "margin comes from reference");
    const std::array<float, 3> tied{3, 3, -4};
    const std::array<float, 3> first_wins{3, 2, -4};
    AttentionLogitMetrics ties;
    observe_attention_logits(ties, tied, first_wins);
    observe_attention_logits(ties, first_wins, tied);
    require(ties.greedy_mismatches == 0 && ties.min_margin == 0, "lower index wins ties");
    const std::array<float, 1> singleton{7};
    AttentionLogitMetrics single;
    observe_attention_logits(single, singleton, singleton);
    require(std::isinf(single.min_margin) && attention_logits_pass(single), "singleton margin");
}

void distribution_and_extremes() {
    const std::array<float, 2> reference{0, 0};
    const std::array<float, 2> candidate{static_cast<float>(std::log(3.0)), 0};
    AttentionLogitMetrics metrics;
    observe_attention_logits(metrics, reference, candidate);
    const double expected = 0.5 * std::log(2.0 / 3.0) + 0.5 * std::log(2.0);
    require(std::abs(metrics.max_kl - expected) < 1e-8, "KL uses reference-to-candidate direction");
    require(metrics.max_kl > 1e-5 && !attention_logits_pass(metrics), "meaningful KL fails");
    const float largest = std::numeric_limits<float>::max();
    const std::array<float, 2> huge{largest, largest};
    AttentionLogitMetrics equal_huge;
    observe_attention_logits(equal_huge, huge, huge);
    require(equal_huge.max_kl == 0 && attention_logits_pass(equal_huge), "huge identical logits");
    require(std::abs(attention_negative_log_likelihood(huge, 0) - std::log(2.0)) < 1e-15,
            "huge equal logits retain normalization");
    const std::array<float, 2> extremes{largest, -largest};
    const std::array<float, 2> reversed{-largest, largest};
    AttentionLogitMetrics opposite;
    observe_attention_logits(opposite, extremes, reversed);
    const double distance = 2.0 * static_cast<double>(largest);
    require(opposite.max_abs == distance && opposite.max_kl == distance,
            "extreme finite logits must not overflow or produce NaN");
    require(opposite.min_margin == distance && opposite.greedy_mismatches == 1,
            "extreme margin and argmax");
    require(attention_negative_log_likelihood(extremes, 0) == 0 &&
                attention_negative_log_likelihood(extremes, 1) == distance,
            "extreme NLL remains finite");
}

void invalid_inputs() {
    const std::array<float, 2> valid{1, 0};
    const std::array<float, 1> short_row{0};
    const std::span<const float> empty;
    AttentionLogitMetrics metrics;
    rejects([&] { observe_attention_logits(metrics, empty, empty); });
    rejects([&] { observe_attention_logits(metrics, valid, short_row); });
    rejects([&] { observe_attention_logits(metrics, empty, valid); });
    const std::array<float, 3> invalid_values{std::numeric_limits<float>::quiet_NaN(),
                                            std::numeric_limits<float>::infinity(),
                                            -std::numeric_limits<float>::infinity()};
    for (const float bad : invalid_values) {
        const std::array<float, 2> invalid{0, bad};
        rejects([&] { observe_attention_logits(metrics, invalid, valid); });
        rejects([&] { observe_attention_logits(metrics, valid, invalid); });
        rejects([&] { attention_negative_log_likelihood(invalid, 0); });
    }
    rejects([&] { attention_negative_log_likelihood(empty, 0); });
    rejects([&] { attention_negative_log_likelihood(valid, -1); });
    rejects([&] { attention_negative_log_likelihood(valid, 2); });
    rejects([&] {
        attention_negative_log_likelihood(valid, std::numeric_limits<std::int32_t>::max());
    });
    require(metrics.positions == 0 && metrics.greedy_mismatches == 0 && metrics.max_abs == 0 &&
                metrics.max_kl == 0 && std::isinf(metrics.min_margin),
            "rejected observations must not mutate metrics");
}

void likelihood_and_thresholds() {
    const std::array<float, 4> uniform{0, 0, 0, 0};
    require(attention_negative_log_likelihood(uniform, 2) == std::log(4.0), "uniform NLL");
    const std::array<float, 2> weighted{0, static_cast<float>(std::log(3.0))};
    require(std::abs(attention_negative_log_likelihood(weighted, 0) - std::log(4.0)) < 1e-7,
            "known unlikely-target NLL");
    require(std::abs(attention_negative_log_likelihood(weighted, 1) - std::log(4.0 / 3.0)) < 1e-7,
            "known likely-target NLL");
    AttentionLogitMetrics boundary;
    boundary.positions = 1;
    boundary.max_abs = 0.05;
    boundary.max_kl = 1e-5;
    require(attention_logits_pass(boundary), "provisional native-relative thresholds are inclusive");
    boundary.max_abs = std::nextafter(0.05, std::numeric_limits<double>::infinity());
    require(!attention_logits_pass(boundary), "absolute error just above threshold fails");
    boundary.max_abs = 0.05;
    boundary.max_kl = std::nextafter(1e-5, std::numeric_limits<double>::infinity());
    require(!attention_logits_pass(boundary), "KL just above threshold fails");
    boundary.max_kl = 1e-5;
    boundary.greedy_mismatches = 1;
    require(!attention_logits_pass(boundary), "greedy mismatch fails threshold gate");
}

}

int main() {
    try {
        identical_and_shifted();
        margins_and_ties();
        distribution_and_extremes();
        invalid_inputs();
        likelihood_and_thresholds();
        std::cout << "DeepSeek attention metrics CPU checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

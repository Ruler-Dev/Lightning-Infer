#include "models/deepseek_v41/expert_reuse_policy.h"
#include "models/deepseek_v41/promotion_budget.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

using namespace infernix::models::deepseek_v41;

namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Function>
void rejects(Function function) {
    try {
        function();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid reuse costs admitted");
}

void repeated_miss_break_even() {
    const ExpertReuseCosts costs{6.0 / 4096, 14.0 / 4096, 1.0 / 4096};
    require(!expert_reuse_decision(0, costs).force_upload, "unseen expert cannot force upload");
    require(!expert_reuse_decision(1, costs).force_upload, "one miss cannot force upload");
    require(!expert_reuse_decision(2, costs).force_upload, "two uses cannot repay this upload");
    require(expert_reuse_decision(3, costs).force_upload, "three uses must repay one upload");
    require(expert_reuse_decision(8, costs).force_upload, "repeated hot expert must upload");
    require(!expert_reuse_decision(1, {1, .125, 0}).force_upload,
            "cheap transfer alone is not evidence of repeated use");
    require(!expert_reuse_decision(64, {1, .125, 2}).force_upload,
            "reuse cannot repay slower GPU execution");
    require(!expert_reuse_decision(64, {1, .125, 1}).force_upload,
            "equal per-use CPU and GPU costs cannot repay transfer");
}

void segment_and_expert_isolation() {
    const ExpertReuseCosts slow_segment{1.0 / 1024, 8.0 / 1024, 1.0 / 4096};
    const ExpertReuseCosts fast_segment{1.0 / 1024, 1.0 / 4096, 1.0 / 4096};
    require(!expert_reuse_decision(4, slow_segment).force_upload, "slow segment must stay CPU");
    require(expert_reuse_decision(4, fast_segment).force_upload, "fast segment must upload");
    require(expert_reuse_decision(16, slow_segment).force_upload,
            "slow segment still benefits from enough repeated use");
    require(!expert_reuse_decision(1, slow_segment).force_upload,
            "another expert must not inherit hot expert reuse");
    const ExpertReuseCosts faster_cpu{1.0 / 8192, fast_segment.upload_seconds,
                                     fast_segment.gpu_seconds_per_use};
    require(!expert_reuse_decision(16, faster_cpu).force_upload,
            "observed CPU speed must affect the decision independently per segment");
}

void independent_cost_oracle() {
    const std::array<std::uint64_t, 9> use_counts{0, 1, 2, 3, 4, 8, 16, 64, 1024};
    const std::array<double, 3> cpu_samples{1.0 / 1024, 3.0 / 1024, 8.0 / 1024};
    const std::array<double, 3> upload_samples{1.0 / 1024, 4.0 / 1024, 16.0 / 1024};
    const std::array<double, 3> gpu_samples{0, 1.0 / 4096, 4.0 / 4096};
    for (const auto observed_uses : use_counts) {
        for (const auto cpu_seconds : cpu_samples) {
            for (const auto upload_seconds : upload_samples) {
                for (const auto gpu_seconds : gpu_samples) {
                    long double repeated_cpu = 0;
                    long double retained_gpu = upload_seconds;
                    for (std::uint64_t execution = 0; execution < observed_uses; ++execution) {
                        repeated_cpu += cpu_seconds;
                        retained_gpu += gpu_seconds;
                    }
                    const bool expected = observed_uses >= 2 && repeated_cpu > retained_gpu;
                    const auto decision = expert_reuse_decision(
                        observed_uses, {cpu_seconds, upload_seconds, gpu_seconds});
                    require(decision.force_upload == expected, "independent total-cost oracle");
                }
            }
        }
    }
    require(!expert_reuse_decision(4, {1, 3, .25}).force_upload,
            "exact break-even must not force a promotion");
    require(expert_reuse_decision(4, {1, std::nextafter(3.0, 0.0), .25}).force_upload,
            "strictly cheaper upload must force a promotion");
    require(!expert_reuse_decision(4, {1, std::nextafter(3.0, 4.0), .25}).force_upload,
            "strictly more expensive upload must not force a promotion");
}

void admission_is_external() {
    const auto recommendation = expert_reuse_decision(8, {1, 2, .25});
    require(recommendation.force_upload, "economic recommendation must favor upload");
    constexpr std::uint64_t bytes = 1024;
    const auto opted_in_and_admitted = [&](bool enabled, const ExpertPromotionBudget& budget) {
        return enabled && budget.admits(bytes) && recommendation.force_upload;
    };
    ExpertPromotionBudget byte_budget(bytes, 0);
    require(!opted_in_and_admitted(false, byte_budget), "disabled policy must remain inactive");
    require(opted_in_and_admitted(true, byte_budget), "opt-in and admission permit upload");
    byte_budget.complete(bytes, .125);
    require(!opted_in_and_admitted(true, byte_budget), "reuse must not bypass byte budget");
    ExpertPromotionBudget time_budget(0, .125);
    time_budget.complete(bytes, .125);
    require(!opted_in_and_admitted(true, time_budget), "reuse must not bypass time budget");
    require(recommendation.force_upload, "external denial must not mutate economic advice");
}

// Per-round promotion count (WP2): independent of bytes and seconds, reset by begin_round;
// transfers charged without a promotion do not count; charge() records an overrun.
void promotion_count_budget() {
    ExpertPromotionBudget count_only(0, 0, 2);
    require(count_only.admits(1ULL << 40), "count budget must not limit bytes");
    count_only.complete(1ULL << 30, 5.0); // a streamed upload: no promotion charged
    require(count_only.admits(1) && count_only.used_count() == 0, "transfers consumed the count");
    count_only.complete(8, 0.001, 1);
    count_only.charge(8, 0.001, 1);
    require(!count_only.admits(1) && count_only.used_count() == 2, "count limit not enforced");
    rejects([&] { count_only.complete(1, 0, 1); });
    count_only.begin_round();
    require(count_only.admits(1) && count_only.used_count() == 0, "round did not reset count");
    rejects([&] { count_only.complete(1, 0, 2); });
    ExpertPromotionBudget unlimited(0, 0);
    for (int promotion = 0; promotion < 1000; ++promotion) { unlimited.charge(1 << 20, 0.0004, 1); }
    require(unlimited.admits(1ULL << 40), "zero count limit must stay unlimited");
    // Link-speed awareness: one time budget admits about seven times fewer promotions on a link
    // that is seven times slower (PRO 4000 Gen3 x4 vs RTX 5080 Gen4 x16, measured 2.80 / 0.31 ms
    // per 8.6 MB frame).
    const auto admitted = [](double seconds_per_promotion) {
        ExpertPromotionBudget budget(0, 0.003);
        unsigned promotions = 0;
        while (budget.admits(8663040) && promotions < 100) {
            budget.charge(8663040, seconds_per_promotion, 1);
            ++promotions;
        }
        return promotions;
    };
    require(admitted(0.0028) == 2 && admitted(0.00031) == 10,
            "time budget did not scale with the link speed");
    // charge() never wraps.
    ExpertPromotionBudget huge(0, 0, 0);
    huge.charge(std::numeric_limits<std::uint64_t>::max(), 0, 0);
    huge.charge(std::numeric_limits<std::uint64_t>::max(), 0, 0);
    ExpertPromotionBudget capped(1, 0, 0);
    capped.charge(std::numeric_limits<std::uint64_t>::max(), 0, 0);
    capped.charge(std::numeric_limits<std::uint64_t>::max(), 0, 0);
    require(!capped.admits(0) || !capped.admits(1), "saturated byte charge was admitted");
}

void invalid_and_missing_costs() {
    const std::array invalid_values{-1.0, -std::numeric_limits<double>::infinity(),
                                    std::numeric_limits<double>::infinity(),
                                    std::numeric_limits<double>::quiet_NaN()};
    for (const auto invalid_value : invalid_values) {
        rejects([&] { (void)expert_reuse_decision(4, {invalid_value, 1, .25}); });
        rejects([&] { (void)expert_reuse_decision(4, {1, invalid_value, .25}); });
        rejects([&] { (void)expert_reuse_decision(4, {1, 1, invalid_value}); });
        rejects([&] { (void)expert_reuse_decision(0, {invalid_value, 1, .25}); });
    }
    require(!expert_reuse_decision(64, {}).force_upload, "missing samples must not force upload");
    require(!expert_reuse_decision(64, {0, 1, .25}).force_upload,
            "missing CPU sample must not force upload");
    require(!expert_reuse_decision(64, {1, 0, .25}).force_upload,
            "missing transfer sample must not force upload");
}

void large_costs_and_counts() {
    const auto maximum_cost = std::numeric_limits<double>::max();
    const auto maximum_uses = std::numeric_limits<std::uint64_t>::max();
    require(expert_reuse_decision(2, {maximum_cost, maximum_cost, 0}).force_upload,
            "finite costs must not overflow through multiplication by uses");
    require(!expert_reuse_decision(maximum_uses, {maximum_cost, maximum_cost, maximum_cost})
                 .force_upload,
            "large counts cannot compensate for no per-use saving");
    require(expert_reuse_decision(maximum_uses, {1, 1, .5}).force_upload,
            "large observed count must not wrap");
    require(!expert_reuse_decision(2, {maximum_cost / 4, maximum_cost, 0}).force_upload,
            "large transfer must not become spuriously cheap");
}

}

int main() {
    try {
        repeated_miss_break_even();
        segment_and_expert_isolation();
        independent_cost_oracle();
        admission_is_external();
        promotion_count_budget();
        invalid_and_missing_costs();
        large_costs_and_counts();
        std::puts("PASS expert reuse costs, observed segment inputs, opt-in and external budgets");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

#include "models/deepseek_v41/expert_host_budget.h"

#include <array>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using infernix::models::deepseek_v41::ExpertHostBudget;
using infernix::models::deepseek_v41::plan_expert_host_budgets;

namespace {

constexpr std::uint64_t gib     = 1024ULL * 1024 * 1024;
constexpr std::uint64_t mib     = 1024ULL * 1024;
constexpr std::uint64_t maximum = (std::numeric_limits<std::uint64_t>::max)();

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Exception, class Function>
void rejects(Function&& function) {
    bool rejected = false;
    try {
        function();
    } catch (const Exception&) { rejected = true; }
    require(rejected, "expected exception was not thrown");
}

void test_physical_tracking_allowance() {
    using infernix::models::deepseek_v41::expert_host_tracking_allowance;
    const std::array<std::uint64_t, 9> cases{0, 1, 64, 65, 66, 4096, 100 * gib,
                                           maximum - 1, maximum};
    for (const auto usable : cases) {
        const auto tracking = expert_host_tracking_allowance(usable);
        require(tracking <= usable, "tracking allowance exceeds usable RAM");
        const auto payload = usable - tracking;
        require(tracking >= payload / 64 + (payload % 64 != 0),
                "tracking allowance omitted per-page physical overhead");
        require(payload <= tracking * 64 &&
                    (tracking == 0 || payload + 1 > (tracking - 1) * 64),
                "tracking allowance does not minimally bound 1/64 payload overhead");
    }
}

void test_typical_and_mixed() {
    const std::array<ExpertHostBudget, 2> automatic{{{0, 24 * gib, true}, {0, 16 * gib, true}}};
    require(plan_expert_host_budgets(128 * gib, 8 * gib, automatic) ==
                std::vector<std::uint64_t>{24 * gib, 16 * gib},
            "128 GiB host must satisfy both useful caps, not give first cache all RAM");
    require(plan_expert_host_budgets(8 * gib + 16000, 8 * gib, automatic) ==
                std::vector<std::uint64_t>{9000, 6000},
            "proportional 24:16 split");
    const std::array<ExpertHostBudget, 3> mixed{{{1000, 1, false}, {0, 24, true}, {0, 16, true}}};
    require(plan_expert_host_budgets(4 * gib + 1088, 4 * gib, mixed) ==
                std::vector<std::uint64_t>{1000, 12, 8},
            "explicit budget preserved before auto division");
    const std::array<ExpertHostBudget, 2> fixed{{{123, 1, false}, {0, 0, false}}};
    require(plan_expert_host_budgets(128 * gib, 4 * gib, fixed) ==
                std::vector<std::uint64_t>{123, 0},
            "explicit need not be capped at useful");
    const std::array<ExpertHostBudget, 1> single{{{0, maximum, true}}};
    require(plan_expert_host_budgets(128 * gib, 8 * gib, single)[0] == 120 * gib - 256 * mib,
            "global headroom must be deducted only once");
}

void test_exhaustion_and_rounding() {
    const std::array<ExpertHostBudget, 3> equal{{{0, 1, true}, {0, 1, true}, {0, 1, true}}};
    require(plan_expert_host_budgets(4 * gib, 4 * gib, equal) ==
                std::vector<std::uint64_t>{0, 0, 0},
            "exhausted automatic budgets may be zero");
    require(plan_expert_host_budgets(4 * gib + 2, 4 * gib, equal) ==
                std::vector<std::uint64_t>{1, 1, 0},
            "rounding ties use segment order");
    const std::array<ExpertHostBudget, 2> uneven{{{0, 1, true}, {0, 2, true}}};
    require(plan_expert_host_budgets(4 * gib + 1, 4 * gib, uneven) ==
                std::vector<std::uint64_t>{0, 1},
            "largest remainder gets final byte");
    const std::array<ExpertHostBudget, 2> fixed_full{{{15, 0, false}, {0, 4, true}}};
    require(plan_expert_host_budgets(4 * gib + 16, 4 * gib, fixed_full) ==
                std::vector<std::uint64_t>{15, 0},
            "explicit can exhaust capacity exactly");
    const std::array<ExpertHostBudget, 1> boundary{{{0, maximum, true}}};
    require(plan_expert_host_budgets(4 * gib + 16, 4 * gib, boundary)[0] == 15,
            "small global headroom uses integer floor");
    require(plan_expert_host_budgets(8 * gib, 4 * gib, boundary)[0] == 4 * gib - 256 * mib,
            "headroom cap boundary");
}

void test_invalid_and_overflow() {
    const std::array<ExpertHostBudget, 1> valid{{{0, 1, true}}};
    rejects<std::invalid_argument>(
        [&] { (void)plan_expert_host_budgets(128 * gib, 4 * gib - 1, valid); });
    rejects<std::invalid_argument>(
        [&] { (void)plan_expert_host_budgets(128 * gib, 64 * gib + 1, valid); });
    rejects<std::invalid_argument>(
        [&] { (void)plan_expert_host_budgets(4 * gib - 1, 4 * gib, valid); });
    rejects<std::invalid_argument>([&] { (void)plan_expert_host_budgets(128 * gib, 4 * gib, {}); });
    const std::array<ExpertHostBudget, 1> conflict{{{1, 1, true}}}, useless{{{0, 0, true}}};
    rejects<std::invalid_argument>(
        [&] { (void)plan_expert_host_budgets(128 * gib, 4 * gib, conflict); });
    rejects<std::invalid_argument>(
        [&] { (void)plan_expert_host_budgets(128 * gib, 4 * gib, useless); });
    const std::array<ExpertHostBudget, 1> over_capacity{{{16, 0, false}}};
    rejects<std::invalid_argument>(
        [&] { (void)plan_expert_host_budgets(4 * gib + 16, 4 * gib, over_capacity); });
    const std::array<ExpertHostBudget, 2> explicit_overflow{{{maximum, 0, false}, {1, 0, false}}};
    const std::array<ExpertHostBudget, 2> useful_overflow{{{0, maximum, true}, {0, 1, true}}};
    rejects<std::overflow_error>(
        [&] { (void)plan_expert_host_budgets(maximum, 4 * gib, explicit_overflow); });
    rejects<std::overflow_error>(
        [&] { (void)plan_expert_host_budgets(maximum, 4 * gib, useful_overflow); });
    const std::array<ExpertHostBudget, 2> huge_equal{
        {{0, maximum / 2, true}, {0, maximum / 2, true}}};
    const auto capacity = maximum - 4 * gib - 256 * mib;
    require(plan_expert_host_budgets(maximum, 4 * gib, huge_equal) ==
                std::vector<std::uint64_t>{capacity / 2 + capacity % 2, capacity / 2},
            "proportional multiplication must not overflow near UINT64_MAX");
    const std::array<ExpertHostBudget, 2> huge_unequal{{{0, maximum - 1, true}, {0, 1, true}}};
    require(plan_expert_host_budgets(4 * gib + 16, 4 * gib, huge_unequal) ==
                std::vector<std::uint64_t>{15, 0},
            "maximum useful sum with tiny capacity");
}

std::vector<std::uint64_t> small_oracle(std::uint64_t capacity,
                                        const std::vector<ExpertHostBudget>& segments) {
    std::vector<std::uint64_t> result(segments.size()), residual(segments.size());
    std::uint64_t fixed = 0, useful = 0;
    for (std::size_t index = 0; index < segments.size(); ++index) {
        if (segments[index].automatic) {
            useful += segments[index].useful_bytes;
        } else {
            result[index] = segments[index].requested_bytes;
            fixed += result[index];
        }
    }
    const auto budget = (std::min)(capacity - fixed, useful);
    auto remaining    = budget;
    for (std::size_t index = 0; index < segments.size(); ++index) {
        if (!segments[index].automatic || !useful) { continue; }
        const auto product = budget * segments[index].useful_bytes;
        result[index]      = product / useful;
        residual[index]    = product % useful;
        remaining -= result[index];
    }
    while (remaining) {
        std::size_t best = 0;
        for (std::size_t index = 1; index < segments.size(); ++index) {
            if (residual[index] > residual[best]) { best = index; }
        }
        ++result[best];
        residual[best] = 0;
        --remaining;
    }
    return result;
}

void test_randomized_oracle() {
    std::mt19937_64 random(0x484f535442554447ULL);
    for (unsigned trial = 0; trial < 3000; ++trial) {
        const auto gross    = random() % 100000 + 64;
        const auto capacity = gross - gross / 16;
        std::vector<ExpertHostBudget> segments(static_cast<std::size_t>(random() % 8 + 1));
        auto explicit_room = capacity;
        for (auto& segment : segments) {
            segment.automatic    = random() % 3 != 0;
            segment.useful_bytes = random() % 10000 + 1;
            if (!segment.automatic) {
                segment.requested_bytes = random() % (explicit_room + 1);
                explicit_room -= segment.requested_bytes;
            }
        }
        const auto result = plan_expert_host_budgets(4 * gib + gross, 4 * gib, segments);
        require(result == small_oracle(capacity, segments),
                "independent small integer oracle mismatch");
        std::uint64_t allocated = 0;
        for (std::size_t index = 0; index < segments.size(); ++index) {
            allocated += result[index];
            require(segments[index].automatic ? result[index] <= segments[index].useful_bytes
                                              : result[index] == segments[index].requested_bytes,
                    "automatic cap or explicit preservation violated");
        }
        require(allocated <= capacity, "planner exceeded global capacity");
    }
}

} // namespace

int main() {
    try {
        test_physical_tracking_allowance();
        test_typical_and_mixed();
        test_exhaustion_and_rounding();
        test_invalid_and_overflow();
        test_randomized_oracle();
        std::puts("expert host budget tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "expert host budget tests failed: %s\n", error.what());
        return 1;
    }
}

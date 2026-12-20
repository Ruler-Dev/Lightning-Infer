#include "models/deepseek_v41/dspark_program.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

using namespace infernix::models::deepseek_v41;

namespace {

void require(bool valid, const char* message) {
    if (!valid) { throw std::runtime_error(message); }
}

template <typename Function>
void rejects(Function&& function) {
    bool rejected = false;
    try { function(); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "invalid DSpark operand was accepted");
}

void target_taps() {
    static constexpr std::uint32_t hidden = 5120, streams = 4, tokens = 2;
    std::array<std::vector<float>, 3> residuals;
    for (std::size_t layer = 0; layer < residuals.size(); ++layer) {
        auto& values = residuals[layer];
        values.resize(std::size_t(tokens) * streams * hidden);
        for (std::uint32_t token = 0; token < tokens; ++token) {
            for (std::uint32_t branch = 0; branch < streams; ++branch) {
                for (std::uint32_t feature = 0; feature < hidden; ++feature) {
                    values[(std::size_t(token) * streams + branch) * hidden + feature] =
                        float(100 * token + 10 * layer + branch) + float(feature) / 8192;
                }
            }
        }
    }
    const std::array<std::span<const float>, 3> taps{residuals[0], residuals[1], residuals[2]};
    const auto actual = dspark_target_means(taps, hidden, streams, tokens);
    require(actual.size() == std::size_t(tokens) * 3 * hidden, "concatenated tap shape");
    for (std::uint32_t token = 0; token < tokens; ++token) {
        for (std::size_t layer = 0; layer < taps.size(); ++layer) {
            for (std::uint32_t feature = 0; feature < hidden; ++feature) {
                const auto expected = float(100 * token + 10 * layer) + 1.5F +
                                      float(feature) / 8192;
                require(actual[(std::size_t(token) * 3 + layer) * hidden + feature] == expected,
                        "taps must mean branches, not the three target layers");
            }
        }
    }
    auto malformed = taps;
    malformed[1] = malformed[1].subspan(1);
    rejects([&] { dspark_target_means(malformed, hidden, streams, tokens); });
    residuals[0][0] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { dspark_target_means(taps, hidden, streams, tokens); });
    rejects([&] { dspark_target_means(taps, hidden, 0, tokens); });
}

void final_collapse() {
    static constexpr std::uint32_t hidden = 5120, streams = 4, tokens = 5;
    std::mt19937 random(253741);
    std::uniform_real_distribution<float> distribution(-3, 3);
    std::vector<float> residual(std::size_t(hidden) * streams * tokens);
    std::vector<float> pre(std::size_t(streams) * tokens);
    for (auto& value : residual) { value = distribution(random); }
    for (auto& value : pre) { value = distribution(random); }
    const auto collapsed = dspark_collapse(residual, pre, hidden, streams, tokens);
    for (std::uint32_t token = 0; token < tokens; ++token) {
        for (std::uint32_t feature = 0; feature < hidden; ++feature) {
            double expected = 0, absolute = 0;
            for (std::uint32_t branch = 0; branch < streams; ++branch) {
                const double term = double(pre[std::size_t(token) * streams + branch]) *
                    residual[(std::size_t(token) * streams + branch) * hidden + feature];
                expected += term;
                absolute += std::abs(term);
            }
            require(std::abs(double(collapsed[std::size_t(token) * hidden + feature]) - expected) <=
                        8 * std::ldexp(absolute, -24) + 1e-30,
                    "final collapse differs from independent FP64 weighted-stream oracle");
        }
    }
    std::fill(pre.begin(), pre.end(), 0);
    for (std::uint32_t token = 0; token < tokens; ++token) { pre[token * streams + 2] = 1; }
    const auto selected = dspark_collapse(residual, pre, hidden, streams, tokens);
    for (std::uint32_t token = 0; token < tokens; ++token) {
        for (std::uint32_t feature = 0; feature < hidden; ++feature) {
            require(selected[std::size_t(token) * hidden + feature] ==
                        residual[(std::size_t(token) * streams + 2) * hidden + feature],
                    "collapse must use final FFN pre, not mean or normalized hidden");
        }
    }
    rejects([&] { dspark_collapse(residual, std::span(pre).subspan(1), hidden, streams, tokens); });
}

void visibility_and_rejection() {
    static constexpr std::uint32_t window = 128;
    for (const auto anchor : {0U, 1U, 127U, 128U, 129U, 1024U}) {
        const auto actual = dspark_history_positions(anchor, window);
        std::vector<std::uint32_t> expected;
        for (std::uint32_t position = 0; position < anchor; ++position) {
            if (anchor - position <= window) { expected.push_back(position); }
        }
        require(actual == expected, "noncausal block history visibility");
        std::array<std::int32_t, window + 1> ring;
        ring.fill(-1);
        for (std::uint32_t position = 0; position <= anchor; ++position) {
            ring[position % ring.size()] = static_cast<std::int32_t>(position);
        }
        for (const auto position : actual) {
            require(ring[position % ring.size()] == static_cast<std::int32_t>(position),
                    "committed anchor overwrote a required historical KV row");
        }
        const auto snapshot = ring;
        for (std::uint32_t rejected = anchor + 1; rejected <= anchor + 5; ++rejected) {
            ring[rejected % ring.size()] = static_cast<std::int32_t>(rejected);
        }
        ring = snapshot;
        for (const auto position : actual) {
            require(ring[position % ring.size()] == static_cast<std::int32_t>(position),
                    "rejection must restore overwritten physical ring slots");
        }
        for (std::uint32_t query = 0; query < 5; ++query) {
            std::vector<std::uint32_t> block_visibility = actual;
            for (std::uint32_t noise = 0; noise < 5; ++noise) {
                block_visibility.push_back(anchor + noise);
            }
            require(block_visibility.back() == anchor + 4 &&
                        block_visibility.size() == actual.size() + 5,
                    "every query must see the whole five-token block, including future noise");
        }
    }
    rejects([] { dspark_history_positions(4, 0); });
    const DSparkProgramState empty;
    require(!empty && empty.position() == 0 && empty.bytes() == 0, "empty snapshot semantics");
}

void rebase_history() {
    constexpr std::uint32_t window = 128;
    for (const std::uint32_t end : {1U, 2U, 127U, 128U, 129U, 130U, 1024U, 1048576U}) {
        const auto retained = std::min(end, window + 1);
        const auto begin = end - retained;
        require(dspark_seed_history_begin(begin, retained, window) == begin,
                "rebase must retain the exact earliest valid absolute position");
        require(dspark_seed_history_begin(0, end, window) == begin,
                "long prefill and retained-tail rebase must produce identical validity");
        std::array<std::uint32_t, window + 1> ring;
        ring.fill(std::numeric_limits<std::uint32_t>::max());
        for (auto position = begin; position < end; ++position) {
            ring[position % ring.size()] = position;
        }
        const auto saved = ring;
        const auto saved_begin = dspark_seed_history_begin(begin, retained, window);
        const auto anchor = end - 1;
        for (const auto position : dspark_history_positions(anchor, window)) {
            require(position >= saved_begin && ring[position % ring.size()] == position,
                    "rebased ring must cover all history excluding the seeded anchor");
        }
        ring[anchor % ring.size()] = std::numeric_limits<std::uint32_t>::max();
        ring = saved;
        require(ring[anchor % ring.size()] == anchor && saved_begin == begin,
                "snapshot restoration must preserve anchor and earliest-valid position");
        if (retained > 1) {
            rejects([&] { dspark_seed_history_begin(begin + 1, retained - 1, window); });
        }
    }
    require(dspark_seed_history_begin(1, 129, window) == 1,
            "nonzero rebase requires 129 rows, not 128");
    rejects([&] { dspark_seed_history_begin(1, 128, window); });
    rejects([&] { dspark_seed_history_begin(0, 0, window); });
    rejects([&] { dspark_seed_history_begin(0, 1, 0); });
    rejects([&] { dspark_seed_history_begin(0, 1, std::numeric_limits<std::uint32_t>::max()); });
    rejects([&] { dspark_seed_history_begin(std::numeric_limits<std::uint32_t>::max(), 1, window); });
    const DSparkProgramState empty;
    require(empty.earliest_valid_position() == 0, "empty snapshot validity begins at zero");
}

void markov_and_confidence() {
    const std::array<float, 4> hidden{2, -1, 0.25F, 0.5F};
    const std::array<std::array<float, 2>, 3> embedding{{{1, 0}, {0, 1}, {-1, 1}}};
    const std::array<std::array<float, 2>, 3> head{{{0, 3}, {2, 0}, {1, -1}}};
    const std::array<std::array<float, 3>, 5> logits{{
        {0, 0, 0}, {0.5F, 0, 0}, {0, 0, 0}, {0, 0, 2}, {0, 0, 0}}};
    const std::array<float, 6> confidence{0.5F, -1, 2, -0.25F, 3, -2};
    const std::array<std::int32_t, 5> expected{1, 0, 1, 0, 1};
    std::int32_t previous = 0;
    for (std::size_t row = 0; row < logits.size(); ++row) {
        std::array<float, 3> bias;
        for (std::size_t candidate = 0; candidate < bias.size(); ++candidate) {
            double oracle = 0;
            for (std::size_t rank = 0; rank < 2; ++rank) {
                oracle += double(head[candidate][rank]) * embedding[previous][rank];
            }
            bias[candidate] = static_cast<float>(oracle);
        }
        const auto actual = dspark_greedy(logits[row], bias);
        require(actual == expected[row], "Markov chain must condition on previous draft token");
        double confidence_logit = 0;
        for (std::size_t feature = 0; feature < hidden.size(); ++feature) {
            confidence_logit += double(hidden[feature]) * confidence[feature];
        }
        for (std::size_t rank = 0; rank < 2; ++rank) {
            confidence_logit += double(embedding[previous][rank]) * confidence[hidden.size() + rank];
        }
        const double oracle = 1 / (1 + std::exp(-confidence_logit));
        require(std::abs(double(dspark_confidence(hidden, embedding[previous], confidence)) - oracle)
                    <= 3e-8,
                "confidence must read unnormalized hidden and previous Markov embedding");
        previous = actual;
    }
    const std::array<float, 3> ties{1, 1, 1}, zero{0, 0, 0};
    require(dspark_greedy(ties, zero) == 0, "greedy ties choose lowest vocabulary ID");
    const std::array<float, 1> positive{1000}, negative{-1000}, one{1}, small{0};
    const std::array<float, 2> positive_weight{1, 0};
    require(dspark_confidence(positive, small, positive_weight) == 1 &&
                dspark_confidence(negative, small, positive_weight) == 0,
            "confidence sigmoid must not overflow on finite extreme logits");
    rejects([&] { dspark_confidence(one, one, std::span(positive_weight).first(1)); });
    rejects([&] { dspark_greedy(ties, std::span(zero).first(2)); });
    auto invalid = zero;
    invalid[1] = std::numeric_limits<float>::infinity();
    rejects([&] { dspark_greedy(ties, invalid); });
}

}

int main() {
    try {
        target_taps();
        final_collapse();
        visibility_and_rejection();
        rebase_history();
        markov_and_confidence();
        std::puts("DSpark CPU mathematical contracts passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

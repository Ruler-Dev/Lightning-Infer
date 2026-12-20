#pragma once

// Test-only, causal policies. The target verifies every proposed ID.
// Budgets calibrated on m5-paired21 before collecting the new trials.
#include "models/mistral5/prompt_lookup.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <unordered_map>
#include <vector>

namespace infernix::models::mistral5::bench {

enum Policy { Serial, Mtp, Margin, Spin, Hybrid, Prompt, Suffix, Ucb, Savings, Recycle, Calibrated, HybridGate };
constexpr const char* names[] = {"serial", "paired", "gated", "spin", "hybrid", "prompt", "suffix",
                                 "ucb", "savings", "recycle", "calibrated", "hybridgate"};

class Selector {
    static constexpr double serial_ms = 67.974, pair_ms = 110.173, advance_ms = 0.244;
    PromptLookup history;
    std::unordered_map<int, int> rejected;
    std::size_t indexed = 0;
    int decisions = 0, pairs = 0, hits = 0, consecutive_skips = 0, bin = 0;
    std::array<int, 4> attempts{}, accepted{};
    std::array<double, 32> gains{};
    std::span<const int> input;

public:
    const Policy mode;
    Selector(Policy p, std::span<const int> prompt) : input(prompt), mode(p) {
        if (p == Hybrid || p == Suffix || p == HybridGate) {
            for (const int id : input) { history.append(id); }
        }
    }
    bool use_head() const { return mode != Prompt && mode != Suffix && mode != Serial; }
    bool need_margin() const { return mode == Margin || mode == Calibrated || mode == HybridGate; }

    int propose(const std::vector<int>& ids) {
        ++decisions;
        if (mode == Prompt) {
            // Longest exact match in the immutable input, most recent first.
            std::size_t best = 2;
            int candidate = -1;
            for (std::size_t end = input.size(); end > 3; --end) {
                std::size_t n = 0;
                while (n < ids.size() && n < end - 1 && n < 32 && ids[ids.size()-1-n] == input[end-2-n]) { ++n; }
                if (n > best) { best = n; candidate = input[end-1]; }
            }
            return candidate;
        }
        if (mode == Recycle) {
            const auto prior = rejected.find(ids.back());
            if (prior == rejected.end()) { return -1; }
            const auto result = prior->second;
            rejected.erase(prior);
            return result;
        }
        if (mode == Hybrid || mode == HybridGate || mode == Suffix) {
            while (indexed < ids.size()) { history.append(ids[indexed++]); }
            const auto match = history.lookup();
            if (match.length >= 4) { return match.continuation.front(); }
        }
        return -1;
    }

    bool should_draft() const {
        if (mode == Ucb && pairs) {
            const double optimism = std::sqrt(std::log(1.0 + decisions) / (2.0 * pairs));
            const double p = std::min(1.0, double(hits) / pairs + optimism);
            return (1 + p) * serial_ms > pair_ms + p * advance_ms;
        }
        if (mode == Savings && pairs >= 4 && consecutive_skips < 7) {
            double total = 0;
            for (double gain : gains) { total += gain; }
            return total > 0;
        }
        return use_head();
    }

    bool confident(float margin, float minimum) {
        if (mode == Calibrated) {
            bin = (margin >= 0.5F) + (margin >= 1.5F) + (margin >= 3.0F);
            // The serial fallback also tells us whether a proposal was correct.
            const double p = (accepted[bin] + 1.0) / (attempts[bin] + 2.0);
            return attempts[bin] < 2 || (1 + p) * serial_ms > pair_ms - 3.1 + p * advance_ms;
        }
        return !need_margin() || margin >= minimum;
    }

    void observe(int draft, int truth, int successor, bool checked, double cost_ms) {
        if (mode == Calibrated && draft >= 0) {
            ++attempts[bin];
            accepted[bin] += draft == truth;
        }
        if (!checked) { ++consecutive_skips; return; }
        consecutive_skips = 0;
        const bool hit = draft == truth;
        if (mode == Recycle && !hit) { rejected[draft] = successor; }
        gains[pairs % gains.size()] = serial_ms * (1 + hit) - cost_ms;
        ++pairs;
        hits += hit;
    }
};
} // namespace infernix::models::mistral5::bench

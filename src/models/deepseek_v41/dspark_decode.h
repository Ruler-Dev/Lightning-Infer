#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models::deepseek_v41 {

// Prompt-lookup drafting (INFERNIX_DEEPSEEK_LOOKUP_DRAFT): the longest suffix of `history`
// (max_ngram down to min_ngram tokens) that also occurs earlier, at its most recent earlier
// occurrence, proposes the up to `maximum` tokens that followed it. Empty without a match. Only
// the last `search_window` tokens are searched.
inline std::vector<std::int32_t> dspark_lookup_draft(std::span<const std::int32_t> history,
                                                    std::size_t max_ngram, std::size_t min_ngram,
                                                    std::size_t maximum,
                                                    std::size_t search_window = 1U << 16) {
    std::vector<std::int32_t> result;
    if (!maximum || !min_ngram || min_ngram > max_ngram) { return result; }
    if (history.size() > search_window) { history = history.last(search_window); }
    const auto size = history.size();
    for (auto n = (std::min)(max_ngram, size ? size - 1 : 0); n >= min_ngram; --n) {
        const auto suffix = history.last(n);
        for (auto start = size - n; start-- > 0;) {
            if (!std::equal(suffix.begin(), suffix.end(), history.begin() + start)) { continue; }
            const auto first = start + n;
            const auto last = (std::min)(size, first + maximum);
            result.assign(history.begin() + first, history.begin() + last);
            return result;
        }
    }
    return result;
}

// Leading drafts whose confidence reaches `threshold` (INFERNIX_DEEPSEEK_DSPARK_MIN_CONFIDENCE;
// ds4's cutoff: stop at the first row below it). threshold <= 0 keeps every draft.
inline std::size_t dspark_confident_prefix(std::span<const float> confidence, float threshold) {
    if (!(threshold > 0)) { return confidence.size(); }
    std::size_t count = 0;
    while (count < confidence.size() && confidence[count] >= threshold) { ++count; }
    return count;
}

enum class DsparkStop { None, Eos, Context, OutputBudget, Grammar, Cancelled, OrdinaryDecodeRequired };

struct DsparkDecodeLimits {
    std::size_t position = 0;
    std::size_t context_capacity = 0;
    std::size_t output_remaining = 0;
    std::int32_t eos_token = 1;
};

struct DsparkDecodeResult {
    std::vector<std::int32_t> tokens;
    std::size_t drafted = 0;
    std::size_t accepted = 0;
    bool correction = false;
    bool bonus = false;
    DsparkStop stop = DsparkStop::None;
};

struct DsparkVerification {
    std::vector<std::vector<float>> next_logits;
};

template <typename TargetState, typename DraftState, typename PolicyState>
struct DsparkDecodeCallbacks {
    bool supports_batch_verification = false;
    bool supports_policy = false;
    bool fixed_draft_window = false;
    // Batched round (INFERNIX_DEEPSEEK_DSPARK_BATCHED): the anchor (the previous round's last
    // token) has not been fed to the target. verify_batch feeds it together with the drafts and
    // returns proposals.size() + 1 rows: row 0 follows the anchor, row i + 1 follows draft i.
    // initial_logits is unused. After selection restore_target(state, n) keeps the first n
    // verification columns (n = emitted tokens: the anchor and every emitted token except the
    // last; 0 restores the round start) and append_target is never called: the round's last
    // token is the next round's anchor.
    bool anchor_in_verification = false;
    std::span<const float> initial_logits;
    std::function<TargetState()> snapshot_target;
    std::function<void(const TargetState&, std::size_t)> restore_target;
    std::function<DraftState()> snapshot_draft;
    std::function<void(const DraftState&)> restore_draft;
    std::function<PolicyState()> snapshot_policy;
    std::function<void(const PolicyState&)> restore_policy;
    std::function<std::vector<std::int32_t>(std::size_t)> draft;
    std::function<DsparkVerification(std::span<const std::int32_t>)> verify_batch;
    std::function<std::int32_t(std::span<const float>, std::span<const std::int32_t>)> select;
    std::function<void(std::int32_t)> append_target;
    std::function<void(std::span<const std::int32_t>)> synchronize_draft;
    std::function<bool(std::span<const std::int32_t>)> grammar_finished;
    std::function<bool()> cancelled;
};

struct DsparkLengthMeasurement {
    std::uint64_t rounds = 0;
    double accepted = 0;
    double emitted = 0;
    double seconds = 0;
};

struct DsparkDecodeCounters {
    std::uint64_t attempts = 0, rounds = 0, fallback_rounds = 0;
    std::uint64_t drafted = 0, accepted = 0, emitted = 0;
    std::uint64_t corrections = 0, bonuses = 0, verify_calls = 0;
    std::uint64_t cancellations = 0, failures = 0, rollbacks = 0, rollback_failures = 0;
    std::array<std::uint64_t, 5> proposed_at{};
    std::array<std::uint64_t, 5> accepted_at{};
    // rollback_seconds: restore_target, append_target, restore_draft and synchronize_draft of a
    // completed round (the truncation or replay after verification).
    double draft_seconds = 0, verify_seconds = 0, round_seconds = 0, rollback_seconds = 0;
};

class DsparkRollbackError : public std::runtime_error {
public:
    DsparkRollbackError(std::exception_ptr operation, std::exception_ptr restoration)
        : std::runtime_error("DSpark rollback failed; discard target, draft and policy state"),
          operation(std::move(operation)), restoration(std::move(restoration)) {}

    std::exception_ptr operation;
    std::exception_ptr restoration;
};

class DsparkDecodeController {
public:
    static constexpr std::size_t kMaximumDraft = 5;
    using Clock = std::function<double()>;

    explicit DsparkDecodeController(std::size_t maximum_draft = kMaximumDraft, Clock clock = {})
        : maximum_draft_(maximum_draft), clock_(std::move(clock)) {
        if (maximum_draft == 0 || maximum_draft > kMaximumDraft) {
            throw std::invalid_argument("DSpark draft length must be in [1, 5]");
        }
        if (!clock_) {
            clock_ = [] {
                return std::chrono::duration<double>(
                           std::chrono::steady_clock::now().time_since_epoch()).count();
            };
        }
    }

    const DsparkDecodeCounters& counters() const noexcept { return counters_; }
    const std::array<DsparkLengthMeasurement, kMaximumDraft + 1>& measurements() const noexcept {
        return measurements_;
    }
    bool usable() const noexcept { return usable_; }

    std::size_t choose_draft_length(std::size_t capacity) const noexcept {
        const auto limit = (std::min)(capacity, maximum_draft_);
        if (limit == 0) { return 0; }
        for (std::size_t length = limit; length > 0; --length) {
            if (measurements_[length].rounds == 0) { return length; }
        }
        if (counters_.rounds % 16 == 0) {
            return 1 + (counters_.rounds / 16) % limit;
        }
        std::size_t best = 1;
        for (std::size_t length = 2; length <= limit; ++length) {
            if (rate(length) > rate(best)) { best = length; }
        }
        return best;
    }

    template <typename TargetState, typename DraftState, typename PolicyState>
    DsparkDecodeResult run(DsparkDecodeCallbacks<TargetState, DraftState, PolicyState>& callbacks,
                          const DsparkDecodeLimits& limits, double pre_round_seconds = 0) {
        if (!usable_) { throw std::logic_error("DSpark controller has failed rollback"); }
        if (!std::isfinite(pre_round_seconds) || pre_round_seconds < 0) {
            throw std::invalid_argument("DSpark invalid pre-round duration");
        }
        if (limits.position > limits.context_capacity || limits.eos_token < 0) {
            throw std::invalid_argument("DSpark invalid decode limits");
        }
        if (limits.output_remaining == 0) { return stopped(DsparkStop::OutputBudget); }
        if (limits.position == limits.context_capacity) { return stopped(DsparkStop::Context); }
        if (!callbacks.supports_batch_verification || !callbacks.supports_policy) {
            ++counters_.fallback_rounds;
            return stopped(DsparkStop::OrdinaryDecodeRequired);
        }
        const bool anchored = callbacks.anchor_in_verification;
        if (!callbacks.snapshot_target || !callbacks.restore_target || !callbacks.snapshot_draft ||
            !callbacks.restore_draft || !callbacks.snapshot_policy || !callbacks.restore_policy ||
            !callbacks.draft || !callbacks.verify_batch || !callbacks.select ||
            (!anchored && !callbacks.append_target) || !callbacks.synchronize_draft ||
            (!anchored && callbacks.initial_logits.empty())) {
            throw std::invalid_argument("DSpark incomplete transactional callbacks");
        }
        const auto available = (std::min)(limits.output_remaining,
                                          limits.context_capacity - limits.position);
        // Anchored: k drafts need k + 1 verification columns (the anchor first) and may emit
        // k + 1 tokens, so k <= available - 1 (available >= 1 here).
        const auto draft_room = anchored ? available - 1 : available;
        const auto requested = callbacks.fixed_draft_window
                                   ? (std::min)(draft_room, maximum_draft_)
                                   : choose_draft_length(draft_room);
        std::optional<TargetState> target;
        std::optional<DraftState> draft_state;
        std::optional<PolicyState> policy;
        bool active = false;
        const auto check_cancelled = [&] {
            if (callbacks.cancelled && callbacks.cancelled()) { throw Cancelled{}; }
        };
        const auto rollback = [&](std::exception_ptr cause) {
            if (!active) { return; }
            ++counters_.rollbacks;
            std::exception_ptr failure;
            const auto restore = [&](auto&& function) {
                try {
                    function();
                } catch (...) {
                    ++counters_.rollback_failures;
                    if (!failure) { failure = std::current_exception(); }
                }
            };
            restore([&] { callbacks.restore_target(*target, 0); });
            restore([&] { callbacks.restore_draft(*draft_state); });
            restore([&] { callbacks.restore_policy(*policy); });
            if (failure) {
                usable_ = false;
                throw DsparkRollbackError(std::move(cause), std::move(failure));
            }
        };
        ++counters_.attempts;
        try {
            check_cancelled();
            if (callbacks.grammar_finished && callbacks.grammar_finished({})) {
                return stopped(DsparkStop::Grammar);
            }
            const double begin = now();
            target.emplace(callbacks.snapshot_target());
            draft_state.emplace(callbacks.snapshot_draft());
            policy.emplace(callbacks.snapshot_policy());
            active = true;
            check_cancelled();
            const double draft_begin = now();
            auto proposals = callbacks.draft(requested);
            const double draft_seconds = elapsed(draft_begin, now());
            check_cancelled();
            if (proposals.size() > requested ||
                std::any_of(proposals.begin(), proposals.end(),
                            [](std::int32_t token) { return token < 0; })) {
                throw std::runtime_error("DSpark invalid draft tokens or length");
            }
            const auto eos = std::find(proposals.begin(), proposals.end(), limits.eos_token);
            if (eos != proposals.end()) { proposals.erase(eos + 1, proposals.end()); }
            if (anchored && proposals.size() > draft_room) {
                throw std::runtime_error("DSpark draft exceeds the verification room");
            }
            DsparkVerification verification;
            double verify_seconds = 0;
            const auto verify = [&] {
                const double verify_begin = now();
                ++counters_.verify_calls;
                verification = callbacks.verify_batch(proposals);
                verify_seconds = elapsed(verify_begin, now());
                check_cancelled();
                if (verification.next_logits.size() != proposals.size() + (anchored ? 1 : 0)) {
                    throw std::runtime_error("DSpark requires one next-logit row per draft token");
                }
            };
            if (anchored) { verify(); }
            const auto vocabulary = anchored ? verification.next_logits.front().size()
                                             : callbacks.initial_logits.size();
            if (!vocabulary) { throw std::runtime_error("DSpark empty target vocabulary"); }
            for (const auto token : proposals) {
                if (static_cast<std::size_t>(token) >= vocabulary) {
                    throw std::runtime_error("DSpark draft token outside target vocabulary");
                }
            }
            const auto check_rows = [&] {
                for (const auto& row : verification.next_logits) {
                    if (row.empty() || row.size() != vocabulary) {
                        throw std::runtime_error("DSpark inconsistent verification vocabulary");
                    }
                }
            };
            if (anchored) { check_rows(); }
            DsparkDecodeResult result;
            result.drafted = proposals.size();
            for (std::size_t index = 0; index <= proposals.size(); ++index) {
                check_cancelled();
                if (result.tokens.size() == available) { break; }
                if (callbacks.grammar_finished && callbacks.grammar_finished(result.tokens)) {
                    result.stop = DsparkStop::Grammar;
                    break;
                }
                if (index == 1 && !anchored) {
                    verify();
                    check_rows();
                }
                const auto row = anchored ? std::span<const float>(verification.next_logits[index])
                                 : index == 0 ? callbacks.initial_logits
                                              : std::span<const float>(verification.next_logits[index - 1]);
                const auto token = callbacks.select(row, result.tokens);
                if (token < 0 || static_cast<std::size_t>(token) >= vocabulary) {
                    throw std::runtime_error("DSpark selector returned invalid token");
                }
                const bool accepted = index < proposals.size() && token == proposals[index];
                if (accepted) {
                    ++result.accepted;
                } else {
                    result.correction = index < proposals.size();
                    result.bonus = !result.correction;
                }
                result.tokens.push_back(token);
                if (token == limits.eos_token) {
                    result.stop = DsparkStop::Eos;
                    break;
                }
                if (!accepted) { break; }
            }
            check_cancelled();
            const double rollback_begin = now();
            if (anchored) {
                // Fed: the anchor and every emitted token but the last (the next anchor).
                callbacks.restore_target(*target, result.tokens.size());
            } else {
                const auto verified_prefix =
                    verification.next_logits.empty() ? 0 : result.accepted;
                callbacks.restore_target(*target, verified_prefix);
                if (result.tokens.size() > verified_prefix) {
                    check_cancelled();
                    callbacks.append_target(result.tokens.back());
                }
            }
            check_cancelled();
            callbacks.restore_draft(*draft_state);
            callbacks.synchronize_draft(result.tokens);
            const double rollback_seconds = elapsed(rollback_begin, now());
            check_cancelled();
            if (result.stop == DsparkStop::None && callbacks.grammar_finished &&
                callbacks.grammar_finished(result.tokens)) {
                result.stop = DsparkStop::Grammar;
            }
            if (result.stop == DsparkStop::None && result.tokens.size() == available) {
                result.stop = available == limits.output_remaining ? DsparkStop::OutputBudget
                                                                  : DsparkStop::Context;
            }
            const double seconds = elapsed(begin, now()) + pre_round_seconds;
            if (!std::isfinite(seconds)) {
                throw std::runtime_error("DSpark nonfinite round duration");
            }
            check_cancelled();
            observe(result, seconds);
            ++counters_.rounds;
            counters_.drafted += result.drafted;
            counters_.accepted += result.accepted;
            counters_.emitted += result.tokens.size();
            counters_.corrections += result.correction;
            counters_.bonuses += result.bonus;
            counters_.draft_seconds += draft_seconds;
            counters_.verify_seconds += verify_seconds;
            counters_.rollback_seconds += rollback_seconds;
            counters_.round_seconds += seconds;
            for (std::size_t index = 0; index < result.drafted; ++index) {
                ++counters_.proposed_at[index];
                if (index < result.accepted) { ++counters_.accepted_at[index]; }
            }
            return result;
        } catch (const Cancelled&) {
            ++counters_.cancellations;
            rollback(std::current_exception());
            return stopped(DsparkStop::Cancelled);
        } catch (...) {
            ++counters_.failures;
            const auto failure = std::current_exception();
            rollback(failure);
            std::rethrow_exception(failure);
        }
    }

private:
    struct Cancelled {};

    static DsparkDecodeResult stopped(DsparkStop stop) {
        DsparkDecodeResult result;
        result.stop = stop;
        return result;
    }

    double now() const {
        const double value = clock_();
        if (!std::isfinite(value)) { throw std::runtime_error("DSpark nonfinite clock"); }
        return value;
    }

    static double elapsed(double begin, double end) {
        if (end < begin) { throw std::runtime_error("DSpark clock moved backwards"); }
        return end - begin;
    }

    double rate(std::size_t length) const noexcept {
        const auto& measurement = measurements_[length];
        return measurement.seconds > 0 ? measurement.emitted / measurement.seconds : 0;
    }

    void observe(const DsparkDecodeResult& result, double seconds) noexcept {
        if (seconds <= 0) { return; }
        auto& measurement = measurements_[result.drafted];
        const double weight = measurement.rounds == 0 ? 1.0 : 0.25;
        measurement.accepted += weight * (result.accepted - measurement.accepted);
        measurement.emitted += weight * (result.tokens.size() - measurement.emitted);
        measurement.seconds += weight * (seconds - measurement.seconds);
        ++measurement.rounds;
    }

    std::size_t maximum_draft_;
    Clock clock_;
    bool usable_ = true;
    DsparkDecodeCounters counters_;
    std::array<DsparkLengthMeasurement, kMaximumDraft + 1> measurements_{};
};

}

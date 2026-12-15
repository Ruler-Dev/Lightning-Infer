#include "models/deepseek_v41/dspark_decode.h"
#include "runtime/engine/deepseek_v41_sampling.h"

#include <cstdio>
#include <limits>
#include <random>
#include <string>

using namespace infernix::models::deepseek_v41;

namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <typename Function>
void fails(Function&& function, const char* message = "expected exception") {
    bool failed = false;
    try {
        function();
    } catch (const std::exception&) { failed = true; }
    require(failed, message);
}

struct State {
    std::vector<std::int32_t> tokens;
    std::vector<std::uint64_t> taps;
    std::array<std::uint64_t, 8> ring{};

    void append(std::int32_t token) {
        const auto position = tokens.size();
        ring[position % ring.size()] = 131 * ring[(position + 7) % ring.size()] + token + 1;
        tokens.push_back(token);
        taps.push_back(ring[position % ring.size()]);
    }

    bool operator==(const State&) const = default;
};

struct PolicyState {
    std::mt19937_64 random{1234};
    std::size_t draws = 0;
    bool operator==(const PolicyState&) const = default;
};

using Callbacks = DsparkDecodeCallbacks<State, State, PolicyState>;

std::vector<float> model_logits(const State& state) {
    std::vector<float> result(8);
    const auto last = state.tokens.empty() ? 0 : state.tokens.back();
    const auto best = (last + 1) % 8;
    for (std::size_t token = 0; token < result.size(); ++token) {
        result[token] = token == static_cast<std::size_t>(best) ? 3.0F : -0.25F * float(token);
    }
    return result;
}

struct Fixture {
    State target, draft_state, round_base;
    PolicyState policy;
    infernix::ResolvedSamplingParameters sampling{};
    std::vector<State> verified;
    std::vector<float> initial_logits;
    std::vector<std::int32_t> proposals{3, 4, 5, 6, 7};
    std::string failure_stage, cancel_stage;
    bool cancelled = false, fail_target_rollback = false, fail_draft_rollback = false;
    bool fail_policy_rollback = false, malformed_rows = false;
    std::size_t draft_calls = 0, verify_calls = 0, append_calls = 0, synchronize_calls = 0;
    std::size_t target_restores = 0, draft_restores = 0, policy_restores = 0, requested = 0;
    double seconds = 0, draft_cost = 1, verify_cost = 1;

    Fixture() {
        target.append(2);
        draft_state = target;
        initial_logits = model_logits(target);
        sampling.temperature = 0;
        sampling.top_k = 0;
        sampling.top_p = 1;
        sampling.min_p = 0;
        sampling.presence_penalty = 0;
        sampling.frequency_penalty = 0;
    }

    void hit(const char* stage) {
        if (cancel_stage == stage) { cancelled = true; }
        if (failure_stage == stage) {
            failure_stage.clear();
            throw std::runtime_error(stage);
        }
    }

    DsparkDecodeController controller(std::size_t maximum = 5) {
        return DsparkDecodeController(maximum, [&] { return seconds; });
    }

    DsparkDecodeLimits limits(std::size_t output = 100, std::size_t capacity = 1000,
                              std::int32_t eos = 99) const {
        return {target.tokens.size(), capacity, output, eos};
    }

    Callbacks callbacks(bool fixed_window = false) {
        Callbacks result;
        result.supports_batch_verification = true;
        result.supports_policy = true;
        result.fixed_draft_window = fixed_window;
        result.initial_logits = initial_logits;
        result.snapshot_target = [&] {
            hit("snapshot_target");
            round_base = target;
            const auto current = model_logits(target);
            std::copy(current.begin(), current.end(), initial_logits.begin());
            return target;
        };
        result.restore_target = [&](const State& state, std::size_t prefix) {
            ++target_restores;
            if (prefix == 0 && fail_target_rollback) {
                throw std::runtime_error("target rollback");
            }
            target = prefix == 0 ? state : verified.at(prefix);
            hit("restore_target");
        };
        result.snapshot_draft = [&] {
            hit("snapshot_draft");
            return draft_state;
        };
        result.restore_draft = [&](const State& state) {
            ++draft_restores;
            if (fail_draft_rollback) { throw std::runtime_error("draft rollback"); }
            draft_state = state;
            hit("restore_draft");
        };
        result.snapshot_policy = [&] {
            hit("snapshot_policy");
            return policy;
        };
        result.restore_policy = [&](const PolicyState& state) {
            ++policy_restores;
            if (fail_policy_rollback) { throw std::runtime_error("policy rollback"); }
            policy = state;
        };
        result.draft = [&](std::size_t maximum) {
            ++draft_calls;
            requested = maximum;
            draft_state.append(7);
            seconds += draft_cost;
            hit("draft");
            return std::vector<std::int32_t>(proposals.begin(),
                proposals.begin() + (std::min)(maximum, proposals.size()));
        };
        result.verify_batch = [&](std::span<const std::int32_t> tokens) {
            ++verify_calls;
            DsparkVerification verification;
            verified = {target};
            for (const auto token : tokens) {
                target.append(token);
                verified.push_back(target);
                verification.next_logits.push_back(model_logits(target));
            }
            seconds += verify_cost * tokens.size();
            hit("verify");
            if (malformed_rows) { verification.next_logits.pop_back(); }
            return verification;
        };
        result.select = [&](std::span<const float> logits, std::span<const std::int32_t> prefix) {
            std::vector<std::uint32_t> counts(logits.size());
            for (const auto token : round_base.tokens) { ++counts.at(token); }
            for (const auto token : prefix) { ++counts.at(token); }
            const auto token = infernix::runtime::sample_deepseek_logits(
                logits, sampling, counts, policy.random);
            ++policy.draws;
            hit("select");
            return token;
        };
        result.append_target = [&](std::int32_t token) {
            ++append_calls;
            target.append(token);
            hit("append");
        };
        result.synchronize_draft = [&](std::span<const std::int32_t> tokens) {
            ++synchronize_calls;
            for (const auto token : tokens) { draft_state.append(token); }
            require(draft_state == target, "committed rings/taps differ");
            hit("synchronize");
        };
        result.cancelled = [&] { return cancelled; };
        return result;
    }

    void pristine(const State& initial, const PolicyState& initial_policy) const {
        require(target == initial && draft_state == initial, "model state leaked speculative suffix");
        require(policy == initial_policy, "policy RNG leaked speculative draws");
    }
};

void greedy_prefixes(bool fixed_window) {
    for (std::size_t accepted = 0; accepted <= 5; ++accepted) {
        Fixture fixture;
        auto oracle = fixture.target;
        auto oracle_policy = fixture.policy;
        if (accepted < 5) { fixture.proposals[accepted] = 0; }
        auto controller = fixture.controller();
        auto callbacks = fixture.callbacks(fixed_window);
        const auto result = controller.run(callbacks, fixture.limits());
        std::vector<std::int32_t> expected;
        for (std::size_t index = 0; index <= accepted; ++index) {
            expected.push_back(std::int32_t((3 + index) % 8));
            oracle.append(expected.back());
        }
        oracle_policy.draws = expected.size();
        require(fixture.target == oracle && fixture.draft_state == oracle &&
                    fixture.policy == oracle_policy, "greedy prefix retained speculative state");
        require(result.tokens == expected && result.accepted == accepted, "longest prefix wrong");
        require(result.correction == (accepted < 5) && result.bonus == (accepted == 5),
                "correction/bonus classification wrong");
        require(fixture.verify_calls == std::size_t(accepted != 0) && fixture.append_calls == 1,
                "root rejection verified an unreachable suffix or accepted prefix lost its batch");
        const auto& counts = controller.counters();
        require(counts.accepted == accepted && counts.emitted == expected.size() &&
                    counts.drafted == 5 && counts.rounds == 1 && counts.rollbacks == 0,
                "success counters wrong");
        for (std::size_t index = 0; index < 5; ++index) {
            require(counts.proposed_at[index] == 1 &&
                        counts.accepted_at[index] == std::uint64_t(index < accepted),
                    "per-position counters wrong");
        }
    }
    Fixture tied;
    auto controller = tied.controller(1);
    auto callbacks = tied.callbacks(fixed_window);
    const auto snapshot = callbacks.snapshot_target;
    callbacks.snapshot_target = [&] {
        const auto result = snapshot();
        tied.initial_logits.assign(8, 0);
        return result;
    };
    require(controller.run(callbacks, tied.limits()).tokens == std::vector<std::int32_t>{0},
            "public greedy tie-breaking changed");
}

void boundaries(bool fixed_window) {
    for (const bool context_boundary : {false, true}) {
        for (std::size_t remaining = 0; remaining <= 6; ++remaining) {
            Fixture fixture;
            auto oracle = fixture.target;
            auto controller = fixture.controller();
            auto callbacks = fixture.callbacks(fixed_window);
            const auto limits = context_boundary ? fixture.limits(100, 1 + remaining)
                                                 : fixture.limits(remaining);
            const auto result = controller.run(callbacks, limits);
            for (std::size_t index = 0; index < remaining; ++index) {
                oracle.append(std::int32_t((3 + index) % 8));
            }
            require(fixture.target == oracle && fixture.draft_state == oracle,
                    "budget/context boundary retained speculative state");
            require(result.tokens.size() == remaining, "budget/context overrun or lost output");
            require(fixture.policy.draws == remaining, "sampler drew beyond output/context cap");
            require(result.stop == (context_boundary ? DsparkStop::Context : DsparkStop::OutputBudget),
                    "boundary stop reason wrong");
            require(fixture.draft_calls == std::size_t(remaining != 0), "zero budget drafted");
            require(fixture.append_calls == std::size_t(remaining == 1 || remaining == 6),
                    "boundary root/bonus append wrong");
            require(fixture.requested <= remaining, "verification exceeded context/budget");
        }
    }
    for (const auto eos : {3, 4, 5, 6, 7, 0}) {
        Fixture fixture;
        auto oracle = fixture.target;
        auto controller = fixture.controller();
        auto callbacks = fixture.callbacks(fixed_window);
        const auto result = controller.run(callbacks, fixture.limits(100, 1000, eos));
        const auto count = eos == 0 ? 6 : std::size_t(eos - 2);
        for (std::size_t index = 0; index < count; ++index) {
            oracle.append(std::int32_t((3 + index) % 8));
        }
        require(fixture.target == oracle && fixture.draft_state == oracle,
                "EOS retained speculative state after the greedy terminal token");
        require(result.stop == DsparkStop::Eos && result.tokens.size() == count &&
                    result.tokens.back() == eos, "accepted/bonus EOS handling wrong");
        require(fixture.policy.draws == count, "sampler drew after EOS");
        require(result.drafted == (std::min)(count, std::size_t(5)), "draft went past EOS");
    }
    Fixture rejected_eos;
    rejected_eos.proposals = {1, 3, 4};
    auto controller = rejected_eos.controller();
    auto callbacks = rejected_eos.callbacks(fixed_window);
    auto result = controller.run(callbacks, rejected_eos.limits(100, 1000, 1));
    require(result.tokens == std::vector<std::int32_t>{3} && result.stop == DsparkStop::None &&
                result.drafted == 1, "rejected EOS ended generation");
    Fixture correction_eos;
    correction_eos.proposals = {0};
    controller = correction_eos.controller();
    callbacks = correction_eos.callbacks(fixed_window);
    result = controller.run(callbacks, correction_eos.limits(100, 1000, 3));
    require(result.stop == DsparkStop::Eos && result.correction && result.accepted == 0,
            "correction EOS ignored");

    Fixture grammar;
    controller = grammar.controller();
    callbacks = grammar.callbacks(fixed_window);
    callbacks.grammar_finished = [](auto prefix) { return prefix.size() >= 2; };
    result = controller.run(callbacks, grammar.limits());
    require(result.stop == DsparkStop::Grammar && result.accepted == 2 &&
                result.tokens == std::vector<std::int32_t>{3, 4} && grammar.append_calls == 0,
            "grammar terminal retained speculative suffix");
    require(grammar.policy.draws == 2, "sampler drew beyond grammar terminal");
    Fixture terminal;
    controller = terminal.controller();
    callbacks = terminal.callbacks(fixed_window);
    callbacks.grammar_finished = [](auto) { return true; };
    require(controller.run(callbacks, terminal.limits()).stop == DsparkStop::Grammar &&
                terminal.draft_calls == 0 && terminal.verify_calls == 0 && terminal.policy.draws == 0,
            "finished grammar invoked model");

    Fixture empty;
    empty.proposals.clear();
    controller = empty.controller();
    callbacks = empty.callbacks(fixed_window);
    result = controller.run(callbacks, empty.limits());
    require(result.tokens == std::vector<std::int32_t>{3} && result.drafted == 0 && result.bonus,
            "empty draft did not use current logits");
}

void malformed_results() {
    for (int variant = 0; variant < 9; ++variant) {
        Fixture fixture;
        const State initial = fixture.target;
        const PolicyState initial_policy = fixture.policy;
        auto controller = fixture.controller();
        auto callbacks = fixture.callbacks();
        const auto verify = callbacks.verify_batch;
        if (variant == 0) {
            fixture.malformed_rows = true;
        } else if (variant == 1) {
            callbacks.verify_batch = [&](auto tokens) {
                auto result = verify(tokens);
                result.next_logits[1].pop_back();
                return result;
            };
        } else if (variant == 2) {
            callbacks.verify_batch = [&](auto tokens) {
                auto result = verify(tokens);
                for (auto& row : result.next_logits) { row.clear(); }
                return result;
            };
        } else if (variant == 3) {
            callbacks.verify_batch = [&](auto tokens) {
                auto result = verify(tokens);
                result.next_logits.front()[0] = std::numeric_limits<float>::quiet_NaN();
                return result;
            };
        } else if (variant == 4) {
            fixture.proposals[0] = -1;
        } else if (variant == 5) {
            fixture.proposals[0] = 8;
        } else if (variant == 6) {
            callbacks.select = [](auto, auto) { return -1; };
        } else if (variant == 7) {
            callbacks.select = [](auto, auto) { return 8; };
        } else {
            callbacks.draft = [](std::size_t maximum) {
                return std::vector<std::int32_t>(maximum + 1, 3);
            };
        }
        fails([&] { controller.run(callbacks, fixture.limits()); },
              ("malformed result variant " + std::to_string(variant) + " did not throw").c_str());
        fixture.pristine(initial, initial_policy);
        require(controller.counters().failures == 1 && controller.counters().rollbacks == 1,
                "malformed native result escaped rollback");
    }
    Fixture clock_failure;
    const State initial = clock_failure.target;
    std::size_t clock_calls = 0;
    DsparkDecodeController controller(5, [&] {
        return ++clock_calls == 3 ? -1.0 : clock_failure.seconds;
    });
    auto callbacks = clock_failure.callbacks();
    fails([&] { controller.run(callbacks, clock_failure.limits()); });
    clock_failure.pristine(initial, PolicyState{});
    require(controller.counters().rollbacks == 1, "timing failure leaked draft state");
}

void root_rejection() {
    Fixture fixture;
    fixture.proposals[0] = 0;
    auto controller = fixture.controller();
    auto callbacks = fixture.callbacks();
    callbacks.verify_batch = [](auto) -> DsparkVerification {
        throw std::runtime_error("root rejection invoked target verification");
    };
    const auto result = controller.run(callbacks, fixture.limits());
    require(result.tokens == std::vector<std::int32_t>{3} && result.accepted == 0 &&
                result.drafted == 5 && result.correction && !result.bonus &&
                fixture.target.tokens == std::vector<std::int32_t>({2, 3}) &&
                fixture.draft_state == fixture.target && fixture.policy.draws == 1,
            "root rejection lost the exact correction, policy draw or committed state");
    require(controller.counters().verify_calls == 0 && controller.counters().verify_seconds == 0 &&
                controller.counters().rounds == 1 && controller.counters().accepted == 0 &&
                fixture.append_calls == 1 && fixture.synchronize_calls == 1,
            "root rejection performed target batch work or lost round accounting");
    for (const auto* stage : {"select", "restore_target", "append", "restore_draft", "synchronize"}) {
        for (const bool cancel : {false, true}) {
            Fixture interrupted;
            interrupted.proposals[0] = 0;
            const State initial = interrupted.target;
            const PolicyState policy = interrupted.policy;
            if (cancel) { interrupted.cancel_stage = stage; }
            else { interrupted.failure_stage = stage; }
            auto interrupted_controller = interrupted.controller();
            auto interrupted_callbacks = interrupted.callbacks();
            if (cancel) {
                const auto stopped = interrupted_controller.run(interrupted_callbacks,
                                                                  interrupted.limits());
                require(stopped.stop == DsparkStop::Cancelled && stopped.tokens.empty(),
                        "interrupted root rejection published output");
            } else {
                fails([&] { interrupted_controller.run(interrupted_callbacks, interrupted.limits()); });
            }
            interrupted.pristine(initial, policy);
            require(interrupted.verify_calls == 0 && interrupted_controller.counters().rounds == 0 &&
                        interrupted_controller.counters().rollbacks == 1,
                    "interrupted root rejection verified a suffix or escaped rollback");
        }
    }
}

void root_boundaries() {
    for (int variant = 0; variant < 3; ++variant) {
        Fixture fixture;
        auto controller = fixture.controller();
        auto callbacks = fixture.callbacks();
        callbacks.verify_batch = [](auto) -> DsparkVerification {
            throw std::runtime_error("terminal root invoked target verification");
        };
        if (variant == 2) {
            callbacks.grammar_finished = [](auto prefix) { return !prefix.empty(); };
        }
        const auto result = controller.run(callbacks,
            fixture.limits(variant == 0 ? 1 : 100, 1000, variant == 1 ? 3 : 99));
        const auto stop = variant == 0 ? DsparkStop::OutputBudget :
                          variant == 1 ? DsparkStop::Eos : DsparkStop::Grammar;
        require(result.tokens == std::vector<std::int32_t>{3} && result.accepted == 1 &&
                    result.stop == stop && fixture.verify_calls == 0 && fixture.append_calls == 1 &&
                    fixture.policy.draws == 1 && fixture.target == fixture.draft_state &&
                    fixture.target.tokens == std::vector<std::int32_t>({2, 3}),
                "terminal accepted root was verified, lost, sampled twice or misclassified");
    }
    Fixture grammar;
    const State initial = grammar.target;
    const PolicyState policy = grammar.policy;
    auto controller = grammar.controller();
    auto callbacks = grammar.callbacks();
    const auto draft = callbacks.draft;
    bool complete = false;
    callbacks.draft = [&](std::size_t maximum) {
        auto result = draft(maximum);
        complete = true;
        return result;
    };
    callbacks.grammar_finished = [&](auto) { return complete; };
    const auto result = controller.run(callbacks, grammar.limits());
    require(result.stop == DsparkStop::Grammar && result.tokens.empty() &&
                grammar.verify_calls == 0 && grammar.policy.draws == 0,
            "grammar completion during drafting consumed a draw or verified a suffix");
    grammar.pristine(initial, policy);
}

void fallback_and_validation() {
    for (const bool policy : {false, true}) {
        Fixture fixture;
        auto controller = fixture.controller();
        auto callbacks = fixture.callbacks();
        callbacks.supports_policy = policy;
        callbacks.supports_batch_verification = !policy;
        callbacks.snapshot_target = []() -> State { throw std::runtime_error("must not run"); };
        require(controller.run(callbacks, fixture.limits()).stop == DsparkStop::OrdinaryDecodeRequired,
                "unsupported policy/batch did not explicitly decline");
        require(controller.counters().fallback_rounds == 1 && fixture.draft_calls == 0 &&
                    fixture.verify_calls == 0, "fallback mutated state");
    }
    fails([] { DsparkDecodeController invalid(0); });
    fails([] { DsparkDecodeController invalid(6); });
    Fixture fixture;
    auto controller = fixture.controller();
    auto callbacks = fixture.callbacks();
    fails([&] { controller.run(callbacks, {2, 1, 1, 1}); });
    fails([&] { controller.run(callbacks, {1, 10, 1, -1}); });
    callbacks.initial_logits = {};
    fails([&] { controller.run(callbacks, fixture.limits()); });
    callbacks.initial_logits = fixture.initial_logits;
    callbacks.select = {};
    fails([&] { controller.run(callbacks, fixture.limits()); });
    require(fixture.draft_calls == 0 && fixture.verify_calls == 0, "invalid API ran model");
}

void failure_and_cancel_rollback() {
    for (const auto* stage : {"draft", "verify", "select", "restore_target", "append",
                              "restore_draft", "synchronize"}) {
        for (const bool cancel : {false, true}) {
            Fixture fixture;
            fixture.sampling.temperature = 0.8F;
            auto preview_random = fixture.policy.random;
            std::vector<std::uint32_t> counts(fixture.initial_logits.size());
            for (const auto token : fixture.target.tokens) { ++counts.at(token); }
            fixture.proposals.front() = infernix::runtime::sample_deepseek_logits(
                fixture.initial_logits, fixture.sampling, counts, preview_random);
            const State initial = fixture.target;
            const PolicyState initial_policy = fixture.policy;
            if (cancel) { fixture.cancel_stage = stage; }
            else { fixture.failure_stage = stage; }
            auto controller = fixture.controller();
            auto callbacks = fixture.callbacks();
            if (cancel) {
                const auto result = controller.run(callbacks, fixture.limits());
                require(result.stop == DsparkStop::Cancelled && result.tokens.empty(),
                        "cancel published provisional output");
                require(controller.counters().cancellations == 1, "cancel counter wrong");
            } else {
                fails([&] { controller.run(callbacks, fixture.limits()); }, stage);
                require(controller.counters().failures == 1, "failure counter wrong");
            }
            fixture.pristine(initial, initial_policy);
            require(controller.usable() && controller.counters().rollbacks == 1 &&
                        controller.counters().emitted == 0 && controller.counters().rounds == 0 &&
                        controller.measurements()[5].rounds == 0,
                    "failed round committed metrics/adaptation");
        }
    }
    for (const auto* stage : {"snapshot_target", "snapshot_draft", "snapshot_policy"}) {
        Fixture fixture;
        const State initial = fixture.target;
        fixture.failure_stage = stage;
        auto controller = fixture.controller();
        auto callbacks = fixture.callbacks();
        fails([&] { controller.run(callbacks, fixture.limits()); });
        fixture.pristine(initial, PolicyState{});
        require(fixture.draft_calls == 0 && controller.counters().rollbacks == 0,
                "read-only snapshot failure entered transaction");
    }
    Fixture before;
    before.cancelled = true;
    auto controller = before.controller();
    auto callbacks = before.callbacks();
    require(controller.run(callbacks, before.limits()).stop == DsparkStop::Cancelled &&
                before.draft_calls == 0 && controller.counters().rollbacks == 0,
            "pre-round cancellation mutated model");

    Fixture broken;
    broken.failure_stage = "verify";
    broken.fail_target_rollback = broken.fail_draft_rollback = broken.fail_policy_rollback = true;
    controller = broken.controller();
    callbacks = broken.callbacks();
    bool rollback_error = false;
    try {
        controller.run(callbacks, broken.limits());
    } catch (const DsparkRollbackError& error) {
        rollback_error = bool(error.operation) && bool(error.restoration);
    }
    require(rollback_error && !controller.usable() && controller.counters().rollback_failures == 3,
            "rollback failure swallowed or state reusable");
    require(broken.target_restores == 1 && broken.draft_restores == 1 && broken.policy_restores == 1,
            "rollback did not attempt every owner");
    fails([&] { controller.run(callbacks, broken.limits()); });
}

void public_sampling_parity(bool fixed_window) {
    for (int variant = 0; variant < 6; ++variant) {
        Fixture fixture;
        fixture.sampling.temperature = variant == 0 ? 0.0F : 0.9F;
        fixture.sampling.presence_penalty = 0.7F;
        fixture.sampling.frequency_penalty = 0.2F;
        if (variant == 2) { fixture.sampling.top_k = 3; }
        if (variant == 3) { fixture.sampling.top_p = 0.65F; }
        if (variant == 4) { fixture.sampling.min_p = 0.1F; }
        if (variant == 5) {
            fixture.sampling.top_k = 4;
            fixture.sampling.top_p = 0.8F;
            fixture.sampling.min_p = 0.05F;
        }
        auto controller = fixture.controller();
        auto callbacks = fixture.callbacks(fixed_window);
        State oracle = fixture.target;
        auto oracle_random = fixture.policy.random;
        std::size_t produced = 0;
        while (produced < 128) {
            const auto result = controller.run(callbacks, fixture.limits(128 - produced));
            require(!result.tokens.empty(), "supported sampler made no progress");
            for (const auto actual : result.tokens) {
                const auto logits = model_logits(oracle);
                std::vector<std::uint32_t> counts(logits.size());
                for (const auto token : oracle.tokens) { ++counts.at(token); }
                const auto expected = infernix::runtime::sample_deepseek_logits(
                    logits, fixture.sampling, counts, oracle_random);
                require(actual == expected, "speculation changed native seeded sampling stream");
                oracle.append(expected);
            }
            produced += result.tokens.size();
            require(fixture.target == oracle && fixture.draft_state == oracle &&
                        fixture.policy.random == oracle_random && fixture.policy.draws == produced,
                    "sampler consumed extra draws, counts or speculative state");
        }
        require(controller.counters().emitted == 128, "sampled output budget wrong");
    }
    Fixture point_mass;
    point_mass.sampling.temperature = 1;
    point_mass.sampling.top_k = 1;
    auto controller = point_mass.controller();
    auto callbacks = point_mass.callbacks(fixed_window);
    const auto result = controller.run(callbacks, point_mass.limits());
    require(result.accepted == 5 && result.bonus && point_mass.policy.draws == 6,
            "public sampled all-accept path did not draw bonus once");
}

void adaptation() {
    for (const bool reject : {false, true}) {
        Fixture fixture;
        fixture.verify_cost = 0.1;
        auto controller = fixture.controller();
        auto callbacks = fixture.callbacks();
        for (std::size_t round = 0; round < 5; ++round) {
            const auto first = fixture.target.tokens.back() + 1;
            for (std::size_t index = 0; index < 5; ++index) {
                fixture.proposals[index] = (first + std::int32_t(index)) % 8;
            }
            if (reject) { fixture.proposals[0] = (fixture.proposals[0] + 1) % 8; }
            const auto result = controller.run(callbacks, fixture.limits());
            require(result.drafted == 5 - round, "unmeasured lengths not explored");
        }
        require(controller.choose_draft_length(5) == (reject ? 1U : 5U),
                "length choice ignored measured acceptance/cost");
        require(controller.choose_draft_length(1) == 1 && controller.choose_draft_length(0) == 0,
                "adaptive length ignored boundary cap");
        for (std::size_t length = 1; length <= 5; ++length) {
            const auto& measurement = controller.measurements()[length];
            require(measurement.rounds == 1 && measurement.seconds > 0 &&
                        measurement.accepted == (reject ? 0.0 : double(length)),
                    "accepted lengths/timings not exposed");
        }
        require(controller.counters().verify_calls == (reject ? 0U : 5U) &&
                    controller.counters().round_seconds >= controller.counters().draft_seconds &&
                    std::abs(controller.counters().verify_seconds - (reject ? 0.0 : 1.5)) < 1e-12,
                "batch/timing counters wrong");
    }
    Fixture zero_time;
    zero_time.draft_cost = zero_time.verify_cost = 0;
    auto controller = zero_time.controller();
    auto callbacks = zero_time.callbacks();
    controller.run(callbacks, zero_time.limits());
    require(controller.measurements()[5].rounds == 0 && controller.choose_draft_length(5) == 5,
            "zero timing invented a throughput measurement");
}

void fixed_window_adaptation() {
    require(!Callbacks{}.fixed_draft_window, "fixed draft window must be opt-in");
    for (std::size_t maximum = 1; maximum <= 5; ++maximum) {
        Fixture fixture;
        auto controller = fixture.controller(maximum);
        auto callbacks = fixture.callbacks();
        auto oracle = fixture.target;
        auto oracle_policy = fixture.policy;
        const auto rounds = maximum + 34;
        for (std::size_t round = 0; round < rounds; ++round) {
            const bool resume_adaptive = round == maximum + 32;
            const bool all_accept = round + 1 == rounds;
            if (round == maximum || resume_adaptive) {
                require(controller.choose_draft_length(5) == 1,
                        "root rejections did not retain adaptive length preference");
            }
            if (resume_adaptive) {
                for (std::size_t length = 1; length <= maximum; ++length) {
                    const auto& measurement = controller.measurements()[length];
                    require(measurement.rounds == (length == maximum ? 33U : 1U) &&
                                measurement.accepted == 0 && measurement.emitted == 1 &&
                                measurement.seconds == 3,
                            "fixed window stopped recording meaningful adaptive observations");
                }
            }
            callbacks.fixed_draft_window = round >= maximum && !resume_adaptive;
            const auto first = fixture.target.tokens.back() + 1;
            for (std::size_t index = 0; index < fixture.proposals.size(); ++index) {
                fixture.proposals[index] = (first + std::int32_t(index)) % 8;
            }
            if (!all_accept) { fixture.proposals[0] = (fixture.proposals[0] + 1) % 8; }
            const auto result = controller.run(callbacks, fixture.limits(), 2);
            const auto expected_length = round < maximum ? maximum - round :
                (resume_adaptive ? std::size_t(1) : maximum);
            require(fixture.requested == expected_length && result.drafted == expected_length,
                    "fixed window shrank or switching modes lost adaptive selection");
            require(result.accepted == (all_accept ? maximum : 0) &&
                        result.correction == !all_accept && result.bonus == all_accept &&
                        result.tokens.size() == (all_accept ? maximum + 1 : 1) &&
                        result.stop == DsparkStop::None,
                    "window selection changed correction/bonus semantics");
            for (const auto actual : result.tokens) {
                const auto logits = model_logits(oracle);
                const auto expected = std::int32_t(
                    std::max_element(logits.begin(), logits.end()) - logits.begin());
                require(actual == expected, "window switching changed greedy target tokens");
                oracle.append(expected);
                ++oracle_policy.draws;
            }
            require(fixture.target == oracle && fixture.draft_state == oracle &&
                        fixture.policy == oracle_policy && controller.usable(),
                    "window switching leaked speculative rings/taps or policy state");
        }
        const auto& counts = controller.counters();
        require(counts.attempts == rounds && counts.rounds == rounds &&
                    counts.drafted == maximum * (maximum + 1) / 2 + 33 * maximum + 1 &&
                    counts.accepted == maximum && counts.emitted == rounds + maximum &&
                    counts.corrections == rounds - 1 && counts.bonuses == 1 &&
                    counts.verify_calls == 1 && fixture.verify_calls == 1 &&
                    counts.failures == 0 && counts.rollbacks == 0 && counts.fallback_rounds == 0,
                "fixed/adaptive switching reset counters or misreported actual work");
        require(counts.draft_seconds == double(rounds) &&
                    counts.verify_seconds == double(maximum) &&
                    counts.round_seconds == 3 * double(rounds) + double(maximum),
                "fixed-window counters lost draft/verify cost or adapter overhead");
        for (std::size_t index = 0; index < 5; ++index) {
            const auto proposed = index < maximum ? maximum - index + 33 + (index == 0) : 0;
            require(counts.proposed_at[index] == proposed &&
                        counts.accepted_at[index] == std::uint64_t(index < maximum),
                    "fixed-window position counters ignored actual proposals/acceptance");
        }
    }
}

void fixed_window_controller_bounds() {
    for (std::size_t maximum = 1; maximum <= 5; ++maximum) {
        for (const bool context_boundary : {false, true}) {
            for (std::size_t remaining = 0; remaining <= 6; ++remaining) {
                Fixture fixture;
                auto oracle = fixture.target;
                auto oracle_policy = fixture.policy;
                auto controller = fixture.controller(maximum);
                auto callbacks = fixture.callbacks(true);
                const auto limits = context_boundary ? fixture.limits(100, 1 + remaining)
                                                     : fixture.limits(remaining);
                const auto result = controller.run(callbacks, limits);
                const auto emitted = (std::min)(remaining, maximum + 1);
                for (std::size_t index = 0; index < emitted; ++index) {
                    oracle.append(std::int32_t((3 + index) % 8));
                }
                oracle_policy.draws = emitted;
                require(fixture.target == oracle && fixture.draft_state == oracle &&
                            fixture.policy == oracle_policy,
                        "bounded fixed window changed greedy model/policy state");
                require(fixture.requested == (std::min)(maximum, remaining) &&
                            result.drafted == fixture.requested && result.accepted == result.drafted &&
                            result.tokens.size() == emitted,
                        "fixed window ignored controller/context/output maximum");
                const auto stop = emitted < remaining ? DsparkStop::None :
                    (context_boundary ? DsparkStop::Context : DsparkStop::OutputBudget);
                require(result.stop == stop && result.bonus == (remaining > maximum) &&
                            !result.correction,
                        "bounded fixed window changed stop/bonus semantics");
                const auto& counts = controller.counters();
                require(counts.emitted == emitted && counts.drafted == fixture.requested &&
                            counts.accepted == fixture.requested &&
                            counts.rounds == std::uint64_t(remaining != 0) &&
                            fixture.draft_calls == counts.rounds &&
                            counts.verify_calls == std::uint64_t(remaining > 1) &&
                            counts.rollbacks == 0 && controller.usable(),
                        "bounded fixed-window counters included unperformed work");
            }
        }
    }
}

void adapter_overhead_adaptation() {
    for (const double overhead : {0.0, 10.0}) {
        Fixture fixture;
        fixture.draft_cost = 0;
        fixture.verify_cost = 1;
        auto controller = fixture.controller();
        auto callbacks = fixture.callbacks();
        for (std::size_t round = 0; round < 5; ++round) {
            const auto first = fixture.target.tokens.back() + 1;
            for (std::size_t index = 0; index < fixture.proposals.size(); ++index) {
                fixture.proposals[index] = (first + std::int32_t(index)) % 8;
            }
            fixture.proposals[2] = (fixture.proposals[2] + 1) % 8;
            const auto result = controller.run(callbacks, fixture.limits(), overhead);
            require(result.drafted == 5 - round, "overhead changed initial exploration");
        }
        require(controller.choose_draft_length(5) == (overhead == 0 ? 1U : 2U),
                "adaptive ranking omitted adapter round overhead");
        for (std::size_t length = 1; length <= 5; ++length) {
            const auto& measurement = controller.measurements()[length];
            require(measurement.rounds == 1 && measurement.seconds == double(length) + overhead,
                    "adapter overhead missing or counted twice");
        }
        require(fixture.seconds == 15 && controller.counters().draft_seconds == 0 &&
                    controller.counters().verify_seconds == 15 &&
                    controller.counters().round_seconds == 15 + 5 * overhead,
                "adapter overhead changed deterministic clock subintervals");
    }
    for (const double overhead : {-1.0, std::numeric_limits<double>::infinity(),
                                  -std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::quiet_NaN()}) {
        Fixture fixture;
        const auto initial = fixture.target;
        const auto policy = fixture.policy;
        auto controller = fixture.controller();
        auto callbacks = fixture.callbacks();
        fails([&] { controller.run(callbacks, fixture.limits(), overhead); });
        fixture.pristine(initial, policy);
        require(fixture.draft_calls == 0 && fixture.verify_calls == 0 &&
                    controller.counters().attempts == 0 && controller.usable(),
                "invalid adapter timing performed speculative work");
    }
    Fixture overhead_only;
    overhead_only.draft_cost = overhead_only.verify_cost = 0;
    auto controller = overhead_only.controller();
    auto callbacks = overhead_only.callbacks();
    controller.run(callbacks, overhead_only.limits(), 2.5);
    require(controller.measurements()[5].rounds == 1 &&
                controller.measurements()[5].seconds == 2.5 && overhead_only.seconds == 0,
            "positive adapter overhead lost a zero-inner-time observation");
    Fixture overflow;
    overflow.draft_cost = std::numeric_limits<double>::max();
    overflow.verify_cost = 0;
    const auto initial = overflow.target;
    const auto policy = overflow.policy;
    controller = overflow.controller();
    callbacks = overflow.callbacks();
    fails([&] {
        controller.run(callbacks, overflow.limits(), std::numeric_limits<double>::max());
    });
    overflow.pristine(initial, policy);
    require(controller.counters().rounds == 0 && controller.counters().rollbacks == 1 &&
                controller.usable(), "overflowed adapter duration escaped rollback");
}

}

// Batched rounds (DsparkDecodeCallbacks::anchor_in_verification): the anchor is not fed before
// the round; verification feeds it with the drafts and returns one more row; the target keeps
// the anchor and every emitted token but the last; append_target is never called.
struct AnchoredFixture {
    Fixture base;
    std::int32_t anchor = 2;
    State start;

    AnchoredFixture() {
        base.target = State{};
        base.target.append(1);
        base.draft_state = base.target;
        start = base.target;
    }

    Callbacks callbacks(bool fixed_window) {
        auto result = base.callbacks(fixed_window);
        result.anchor_in_verification = true;
        result.initial_logits = {};
        result.verify_batch = [this](std::span<const std::int32_t> tokens) {
            ++base.verify_calls;
            DsparkVerification verification;
            base.verified = {base.target};
            base.target.append(anchor);
            base.verified.push_back(base.target);
            verification.next_logits.push_back(model_logits(base.target));
            for (const auto token : tokens) {
                base.target.append(token);
                base.verified.push_back(base.target);
                verification.next_logits.push_back(model_logits(base.target));
            }
            base.seconds += base.verify_cost;
            base.hit("verify");
            if (base.malformed_rows) { verification.next_logits.pop_back(); }
            return verification;
        };
        result.append_target = [this](std::int32_t) {
            ++base.append_calls;
            throw std::runtime_error("anchored round appended a target token");
        };
        result.synchronize_draft = [this](std::span<const std::int32_t>) {
            ++base.synchronize_calls;
            base.draft_state = base.target;
            base.hit("synchronize");
        };
        return result;
    }

    // The target after feeding the anchor and the first `fed` - 1 emitted tokens 3, 4, ...
    State expected(std::size_t fed) const {
        auto state = start;
        if (fed) { state.append(anchor); }
        for (std::size_t index = 0; index + 1 < fed; ++index) {
            state.append(std::int32_t((3 + index) % 8));
        }
        return state;
    }
};

void anchored_rounds() {
    for (const bool fixed : {false, true}) {
        for (std::size_t accepted = 0; accepted <= 5; ++accepted) {
            AnchoredFixture fixture;
            if (accepted < 5) { fixture.base.proposals[accepted] = 0; }
            auto controller = fixture.base.controller();
            auto callbacks = fixture.callbacks(fixed);
            const auto result = controller.run(callbacks, fixture.base.limits());
            std::vector<std::int32_t> tokens;
            for (std::size_t index = 0; index <= accepted; ++index) {
                tokens.push_back(std::int32_t((3 + index) % 8));
            }
            require(result.tokens == tokens && result.accepted == accepted &&
                        result.drafted == 5, "anchored greedy prefix wrong");
            require(fixture.base.target == fixture.expected(tokens.size()) &&
                        fixture.base.draft_state == fixture.base.target,
                    "anchored round kept a rejected column or lost an accepted one");
            require(fixture.base.verify_calls == 1 && fixture.base.append_calls == 0,
                    "anchored round must verify once and never append");
            require(fixture.base.policy.draws == tokens.size(), "anchored sampler draws wrong");
            const auto& counts = controller.counters();
            require(counts.rounds == 1 && counts.emitted == tokens.size() &&
                        counts.verify_calls == 1 && counts.rollback_seconds >= 0,
                    "anchored counters wrong");
        }
    }
    // Output/context boundaries: k <= available - 1 drafts, at most `available` tokens.
    for (const bool context_boundary : {false, true}) {
        for (std::size_t remaining = 1; remaining <= 7; ++remaining) {
            AnchoredFixture fixture;
            auto controller = fixture.base.controller();
            auto callbacks = fixture.callbacks(false);
            const auto limits =
                context_boundary ? fixture.base.limits(100, fixture.start.tokens.size() + remaining)
                                 : fixture.base.limits(remaining);
            const auto result = controller.run(callbacks, limits);
            const auto emitted = (std::min)(remaining, std::size_t(6));
            require(result.tokens.size() == emitted, "anchored boundary overrun or lost output");
            require(fixture.base.requested <= remaining - 1,
                    "anchored verification exceeded its room");
            require(fixture.base.target == fixture.expected(emitted),
                    "anchored boundary retained a speculative column");
            require(fixture.base.target.tokens.size() <= limits.context_capacity,
                    "anchored round fed beyond the context");
            if (remaining <= 6) {
                require(result.stop == (context_boundary ? DsparkStop::Context
                                                         : DsparkStop::OutputBudget),
                        "anchored boundary stop reason wrong");
            }
        }
    }
    // Failures roll the target, the drafter and the policy back to the round start.
    for (const auto* stage : {"draft", "verify", "select", "restore_target", "synchronize"}) {
        AnchoredFixture fixture;
        const auto initial_policy = fixture.base.policy;
        fixture.base.failure_stage = stage;
        auto controller = fixture.base.controller();
        auto callbacks = fixture.callbacks(false);
        fails([&] { (void)controller.run(callbacks, fixture.base.limits()); });
        require(fixture.base.target == fixture.start && fixture.base.draft_state == fixture.start &&
                    fixture.base.policy == initial_policy,
                "anchored failure leaked speculative state");
        require(controller.usable(), "anchored rollback must keep the controller usable");
    }
    AnchoredFixture malformed;
    malformed.base.malformed_rows = true;
    auto controller = malformed.base.controller();
    auto callbacks = malformed.callbacks(false);
    fails([&] { (void)controller.run(callbacks, malformed.base.limits()); },
          "anchored verification must return proposals + 1 rows");
    require(malformed.base.target == malformed.start, "malformed anchored rows leaked state");
    // The classic round still requires its initial logits and append callback.
    AnchoredFixture incomplete;
    auto strict = incomplete.callbacks(false);
    strict.anchor_in_verification = false;
    auto classic = incomplete.base.controller();
    fails([&] { (void)classic.run(strict, incomplete.base.limits()); },
          "classic rounds need initial logits");
}

void lookup_and_confidence() {
    using Tokens = std::vector<std::int32_t>;
    const Tokens history{7, 1, 2, 3, 4, 5, 9, 1, 2, 3};
    require(dspark_lookup_draft(history, 4, 3, 5) == Tokens{4, 5, 9, 1, 2},
            "3-gram suffix proposes the tokens after its earlier occurrence");
    require(dspark_lookup_draft(history, 4, 3, 2) == Tokens{4, 5}, "lookup bounded by maximum");
    const Tokens recent{1, 2, 3, 8, 1, 2, 3, 6, 1, 2, 3};
    require(dspark_lookup_draft(recent, 3, 3, 1) == Tokens{6}, "most recent occurrence wins");
    const Tokens longer{5, 1, 2, 3, 7, 0, 1, 2, 3, 8, 5, 1, 2, 3};
    require(dspark_lookup_draft(longer, 4, 3, 1) == Tokens{7}, "longest n-gram first");
    require(dspark_lookup_draft(Tokens{1, 2, 3, 4}, 4, 3, 5).empty(), "no match, no proposals");
    require(dspark_lookup_draft(Tokens{}, 4, 3, 5).empty(), "empty history");
    require(dspark_lookup_draft(Tokens{1, 2, 3, 1, 2, 3}, 4, 3, 5) == Tokens{1, 2, 3},
            "the continuation stops at the end of the context");
    const std::vector<float> confidence{0.9F, 0.5F, 0.39F, 0.8F};
    require(dspark_confident_prefix(confidence, 0) == 4, "zero threshold keeps every draft");
    require(dspark_confident_prefix(confidence, 0.4F) == 2, "first low confidence stops");
    require(dspark_confident_prefix(confidence, 0.95F) == 0, "all below");
}

int main() {
    try {
        lookup_and_confidence();
        anchored_rounds();
        greedy_prefixes(false);
        greedy_prefixes(true);
        boundaries(false);
        boundaries(true);
        fallback_and_validation();
        malformed_results();
        root_rejection();
        root_boundaries();
        failure_and_cancel_rollback();
        public_sampling_parity(false);
        public_sampling_parity(true);
        adaptation();
        fixed_window_adaptation();
        fixed_window_controller_bounds();
        adapter_overhead_adaptation();
        std::puts("DeepSeek DSpark controller host tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "DeepSeek DSpark controller: %s\n", error.what());
        return 1;
    }
}

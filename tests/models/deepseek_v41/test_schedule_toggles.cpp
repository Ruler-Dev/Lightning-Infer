// WP3 schedule switches (ProgramToggles): environment parsing, defaults (previous behaviour),
// the DECODE_PIPELINE convenience default with per-key overrides, rejection of malformed values,
// and listing as runtime-switchable keys (WP5 reload passes can A/B them in one process).
#include "runtime/engine/deepseek_v41_native_options.h"
#include "models/deepseek_v41/finite_guard.h"

#include <array>
#include <cstdio>
#include <exception>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>

using namespace infernix;

namespace {

void require(bool value, const char* message) {
    if (!value) { throw std::runtime_error(message); }
}

bool same(const models::deepseek_v41::ProgramToggles& toggles, bool event, bool step, bool finite,
          bool async, bool io, bool overlap, bool prefill, bool verify_cpu_experts) {
    return toggles.event_profile == event && toggles.step_profile == step &&
           toggles.device_finite_check == finite && toggles.async_routing == async &&
           toggles.cpu_lane_io == io && toggles.cpu_lane_overlap == overlap &&
           toggles.prefill_local_moe == prefill &&
           toggles.verify_cpu_experts == verify_cpu_experts;
}

struct FiniteSegment {
    bool finite_armed = true, finite_readback = true;
    int bad_layer = -1, inspections = 0;
    struct Events {
        int discards = 0;
        void discard() noexcept { ++discards; }
    } scope_events;

    bool finite_failure(std::string& message) {
        ++inspections;
        if (!finite_armed) { return false; }
        finite_armed = finite_readback = false;
        if (bad_layer < 0) { return false; }
        message = "DeepSeek: nonfinite residual at layer " + std::to_string(bad_layer);
        return true;
    }
};

void finite_guard_errors() {
    namespace finite = models::deepseek_v41::detail;
    std::array<FiniteSegment, 3> storage;
    std::array<FiniteSegment*, 3> segments{&storage[0], &storage[1], &storage[2]};
    const auto reset = [&] {
        for (auto& segment : storage) { segment = FiniteSegment{}; }
    };
    const auto arm = [&] {
        for (auto& segment : storage) { segment.finite_armed = segment.finite_readback = true; }
    };
    const auto discarded = [&] {
        for (const auto& segment : storage) {
            require(segment.scope_events.discards == 1, "every segment's pending scopes discarded");
        }
    };

    const auto result = finite::guard_finite(segments, [&] {
        for (const auto& segment : storage) {
            require(!segment.finite_armed && !segment.finite_readback,
                    "stale finite state cleared before execution");
        }
        return 47;
    });
    require(result == 47, "finite guard preserves successful return value");
    for (const auto& segment : storage) {
        require(segment.inspections == 0 && segment.scope_events.discards == 0,
                "successful default path neither reads guard words nor discards scopes");
    }

    for (std::size_t failing = 0; failing < 2; ++failing) {
        reset();
        const auto message = "DeepSeek: nonfinite residual at layer " +
                             std::to_string(failing == 0 ? 5 : 31);
        bool caught = false;
        try {
            finite::guard_finite(segments, [&]() -> int {
                arm();
                for (auto& segment : storage) { segment.bad_layer = 60; }
                for (std::size_t checked = 0; checked <= failing; ++checked) {
                    storage[checked].finite_armed = storage[checked].finite_readback = false;
                }
                throw finite::NonfiniteResidual(message);
            });
        } catch (const finite::NonfiniteResidual& error) {
            caught = true;
            require(error.what() == message, "later segment must not replace checked finite error");
        }
        require(caught, "checked finite error rethrown");
        discarded();
        for (const auto& segment : storage) {
            require(segment.inspections == 0, "checked finite error never rescans later segments");
        }
    }

    for (std::size_t failing = 0; failing < 2; ++failing) {
        reset();
        const auto layer = failing == 0 ? 5 : 31;
        bool caught = false;
        try {
            finite::guard_finite(segments, [&]() -> int {
                arm();
                storage[failing].bad_layer = layer;
                storage[failing + 1].bad_layer = 60;
                throw std::logic_error("later operation failed");
            });
        } catch (const finite::NonfiniteResidual& error) {
            caught = true;
            require(error.what() == "DeepSeek: nonfinite residual at layer " + std::to_string(layer),
                    "unrelated failure maps to earliest armed finite error");
        }
        require(caught, "earlier finite error takes precedence over later operation error");
        discarded();
        require(storage[failing].inspections == 1 && storage[failing + 1].inspections == 0,
                "fallback scan stops at the earliest flagged segment");
    }

    for (const bool enabled : {false, true}) {
        reset();
        std::exception_ptr original;
        try {
            throw std::logic_error("original operation error");
        } catch (...) { original = std::current_exception(); }
        bool caught = false;
        try {
            finite::guard_finite(segments, [&]() -> int {
                if (enabled) { arm(); }
                std::rethrow_exception(original);
            });
        } catch (const std::logic_error& error) {
            caught = true;
            require(std::string(error.what()) == "original operation error",
                    "unflagged failure preserves the original exception type and value");
        }
        require(caught, "original failure rethrown");
        discarded();
    }
}

} // namespace

int main() {
    try {
        finite_guard_errors();
        EngineOptions engine;
        engine.devices = {0, 1};
        std::map<std::string, std::string> environment;
        const auto read = [&](std::string_view name) -> std::optional<std::string> {
            const auto found = environment.find(std::string(name));
            return found == environment.end() ? std::nullopt : std::optional(found->second);
        };
        const auto parse = [&] { return runtime::deepseek_v41_native_options(engine, read).toggles; };
        require(same(parse(), false, false, false, false, false, false, false, true),
                "only qualified verification CPU experts default on");
        require(parse().prefill_em.span == 0, "wide generation spans default off");
        environment["INFERNIX_DEEPSEEK_PREFILL_EM_SPAN"] = "8192";
        require(parse().prefill_em.span == 8192 &&
                    runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_PREFILL_EM_SPAN"),
                "expert-major generation span");
        environment.clear();
        environment["INFERNIX_DEEPSEEK_DECODE_PIPELINE"] = "1";
        require(same(parse(), true, false, true, true, true, true, false, true),
                "DECODE_PIPELINE enables the sync-free decode set only");
        environment["INFERNIX_DEEPSEEK_CPU_LANE_OVERLAP"] = "0";
        environment["INFERNIX_DEEPSEEK_EVENT_PROFILE"]    = "0";
        require(same(parse(), false, false, true, true, true, false, false, true),
                "individual keys override the pipeline default");
        environment.clear();
        const char* keys[] = {"INFERNIX_DEEPSEEK_EVENT_PROFILE", "INFERNIX_DEEPSEEK_STEP_PROFILE",
                              "INFERNIX_DEEPSEEK_DEVICE_FINITE_CHECK",
                              "INFERNIX_DEEPSEEK_ASYNC_ROUTING", "INFERNIX_DEEPSEEK_CPU_LANE_IO",
                              "INFERNIX_DEEPSEEK_CPU_LANE_OVERLAP",
                              "INFERNIX_DEEPSEEK_PREFILL_LOCAL_MOE",
                              "INFERNIX_DEEPSEEK_DSPARK_VERIFY_CPU_EXPERTS"};
        for (std::size_t index = 0; index < std::size(keys); ++index) {
            environment.clear();
            environment[keys[index]] = "1";
            const auto toggles = parse();
            require(same(toggles, index == 0, index == 1, index == 2, index == 3, index == 4,
                         index == 5, index == 6, true),
                    "each key sets exactly its switch");
            require(runtime::deepseek_v41_runtime_switchable(keys[index]),
                    "schedule switch must be runtime-switchable");
            environment[keys[index]] = "0";
            require(same(parse(), false, false, false, false, false, false, false, index != 7),
                    "each key can be switched off again");
            environment[keys[index]] = "2";
            bool rejected = false;
            try {
                (void)parse();
            } catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "non-boolean schedule switch accepted");
        }
        require(runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DECODE_PIPELINE"),
                "DECODE_PIPELINE must be runtime-switchable");
        require(!runtime::deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_CPU_LANE_IO_0"),
                "schedule switches are global, not per segment");
        std::puts("schedule_toggles=PASS");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "schedule_toggles: %s\n", error.what());
        return 1;
    }
}

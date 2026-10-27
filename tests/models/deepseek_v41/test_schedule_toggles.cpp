// WP3 schedule switches (ProgramToggles): environment parsing, defaults (previous behaviour),
// the DECODE_PIPELINE convenience default with per-key overrides, rejection of malformed values,
// and listing as runtime-switchable keys (WP5 reload passes can A/B them in one process).
#include "runtime/engine/deepseek_v41_native_options.h"

#include <cstdio>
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
          bool async, bool io, bool overlap, bool prefill) {
    return toggles.event_profile == event && toggles.step_profile == step &&
           toggles.device_finite_check == finite && toggles.async_routing == async &&
           toggles.cpu_lane_io == io && toggles.cpu_lane_overlap == overlap &&
           toggles.prefill_local_moe == prefill;
}

} // namespace

int main() {
    try {
        EngineOptions engine;
        engine.devices = {0, 1};
        std::map<std::string, std::string> environment;
        const auto read = [&](std::string_view name) -> std::optional<std::string> {
            const auto found = environment.find(std::string(name));
            return found == environment.end() ? std::nullopt : std::optional(found->second);
        };
        const auto parse = [&] { return runtime::deepseek_v41_native_options(engine, read).toggles; };
        require(same(parse(), false, false, false, false, false, false, false),
                "every schedule switch defaults to the previous behaviour");
        environment["INFERNIX_DEEPSEEK_DECODE_PIPELINE"] = "1";
        require(same(parse(), true, false, true, true, true, true, false),
                "DECODE_PIPELINE enables the sync-free decode set only");
        environment["INFERNIX_DEEPSEEK_CPU_LANE_OVERLAP"] = "0";
        environment["INFERNIX_DEEPSEEK_EVENT_PROFILE"]    = "0";
        require(same(parse(), false, false, true, true, true, false, false),
                "individual keys override the pipeline default");
        environment.clear();
        const char* keys[] = {"INFERNIX_DEEPSEEK_EVENT_PROFILE", "INFERNIX_DEEPSEEK_STEP_PROFILE",
                              "INFERNIX_DEEPSEEK_DEVICE_FINITE_CHECK",
                              "INFERNIX_DEEPSEEK_ASYNC_ROUTING", "INFERNIX_DEEPSEEK_CPU_LANE_IO",
                              "INFERNIX_DEEPSEEK_CPU_LANE_OVERLAP",
                              "INFERNIX_DEEPSEEK_PREFILL_LOCAL_MOE"};
        for (std::size_t index = 0; index < std::size(keys); ++index) {
            environment.clear();
            environment[keys[index]] = "1";
            const auto toggles = parse();
            require(same(toggles, index == 0, index == 1, index == 2, index == 3, index == 4,
                         index == 5, index == 6),
                    "each key sets exactly its switch");
            require(runtime::deepseek_v41_runtime_switchable(keys[index]),
                    "schedule switch must be runtime-switchable");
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

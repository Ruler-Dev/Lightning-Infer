#include "infernix/engine.h"

#include "runtime/engine/deepseek_v41_instance.h"
#include "runtime/engine/deepseek_v41_native_options.h"
#include "runtime/engine/deepseek_v41_profile.h"
#include "product/speculative_options.h"

#include <nlohmann/json.hpp>
#include <cuda_profiler_api.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

// Resident two-GPU public Engine decode benchmark (WP5): one Engine/fill, a token-ID conversation,
// and optional A/B variant passes switched in-process through the DeepSeek runtime-option reload
// hook (see deepseek_v41_instance.h). Records go to stdout (and --output); boundaries and the
// Engine's cumulative counter snapshots go to stderr. The parser lives outside the repository
// (ds-claude-notes/bench/parse_bench.py).

namespace {
using namespace infernix;
using Json       = nlohmann::json;
using Clock      = std::chrono::steady_clock;
namespace native = infernix::models::deepseek_v41;

constexpr std::uint32_t max_turn_output = 4096;
constexpr std::string_view variants_kind = "deepseek-v41-variants-v1";
constexpr std::string_view ids_kind      = "deepseek-v41-bench-ids-v1";

struct Turn {
    std::string name;
    std::vector<TokenId> prompt_ids;
    std::uint32_t max_tokens = 8;
    bool append_previous     = false;
    bool measure             = true;
    // Token appended after the previous turn's output unless that output already ends with it
    // (closes a truncated assistant reply, e.g. EOS=1, without doubling a natural stop).
    std::optional<TokenId> close_previous;
    // Exact expected output (gate turn); checked in every pass.
    std::optional<std::vector<TokenId>> expect_ids;
};

struct Variant {
    std::string name;
    std::map<std::string, std::optional<std::string>> overrides;
};

struct Pass {
    std::size_t index = 0;
    std::string variant;
    std::string kind = "single"; // single | prime | measured
    bool reload = false, gate = false, clear_prefix_cache = false, canonical = false;
};

struct Plan {
    std::vector<Variant> variants;
    std::vector<Pass> passes;
    std::optional<std::size_t> warmup_turn;
    std::uint32_t warmup_tokens = 0;
    std::string prefix_cache    = "keep";
    bool gate_each_pass         = false;
    // "prime": every pass must equal the prime pass. "per_variant": each pass must equal the first
    // pass of its own variant (arithmetic that differs between variants, e.g. CPU_GGML, is allowed
    // to change greedy tokens at near-ties); the match against the prime is recorded, not gated.
    std::string gate_mode = "prime";
    bool from_file              = false;

    const Variant& variant(const std::string& name) const {
        for (const auto& item : variants) {
            if (item.name == name) { return item; }
        }
        throw std::logic_error("unknown variant " + name);
    }
};

struct Options {
    EngineOptions engine;
    std::filesystem::path fixture, conversation, variants, output, reference_ids, ids_out;
    std::uint32_t max_tokens        = 8;
    std::uint32_t repeats           = 2;
    std::uint64_t context_cache_mib = 0;
    bool validate_only = false, list = false, dry_run = false, self_test = false;
    bool token_timeline = false;
    std::string dry_run_diverge;
};

std::uint32_t positive(std::string_view text) {
    std::uint32_t value = 0;
    const auto parsed   = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || !value) {
        throw std::invalid_argument("expected a positive uint32: " + std::string(text));
    }
    return value;
}

Json read_json(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot open JSON: " + path.string()); }
    return Json::parse(input);
}

std::vector<TokenId> token_ids(const Json& value, bool allow_empty = false) {
    if (!value.is_array() || (value.empty() && !allow_empty)) {
        throw std::invalid_argument("token IDs must be a nonempty integer array");
    }
    std::vector<TokenId> result;
    result.reserve(value.size());
    for (const auto& item : value) {
        if (!item.is_number_integer() || item < 0 || item > (std::numeric_limits<TokenId>::max)()) {
            throw std::invalid_argument("token ID outside the nonnegative TokenId domain");
        }
        result.push_back(item.get<TokenId>());
    }
    return result;
}

// FNV-1a 64 over the little-endian int32 IDs.
std::uint64_t ids_hash(std::span<const TokenId> ids, std::uint64_t hash = 14695981039346656037ULL) {
    for (const auto id : ids) {
        const auto value = static_cast<std::uint32_t>(id);
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= (value >> shift) & 0xffu;
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

std::string hex(std::uint64_t value) {
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(value));
    return text;
}

bool valid_name(std::string_view name) {
    return !name.empty() && name.size() <= 48 &&
           std::all_of(name.begin(), name.end(), [](char c) {
               return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                      c == '-' || c == '_' || c == '.';
           });
}

std::optional<std::string> getenv_string(const std::string& key) {
    if (const auto* value = std::getenv(key.c_str()); value && *value) { return std::string(value); }
    return {};
}

Options parse_options(int argc, char** argv) {
    Options options;
    int first_argument = 1;
    if (argc > 1 && !std::string_view(argv[1]).starts_with("--")) {
        options.engine.artifact_path = argv[1];
        first_argument               = 2;
    }
    options.engine.devices         = {0, 1};
    options.engine.device          = 0;
    options.engine.layer_split     = 24;
    options.engine.max_context     = 0;
    options.engine.max_concurrency = 1;
    options.engine.expert_ram_bytes.reset();
    options.engine.context_cache.enabled = true;
    for (int index = first_argument; index < argc; ++index) {
        const std::string_view flag(argv[index]);
        const auto equal = flag.find('=');
        const auto key   = flag.substr(0, equal);
        auto value = equal == std::string_view::npos ? std::string_view{} : flag.substr(equal + 1);
        if (flag == "--validate-only") {
            options.validate_only = true;
        } else if (flag == "--list") {
            options.list = true;
        } else if (flag == "--dry-run") {
            options.dry_run = true;
        } else if (flag == "--self-test") {
            options.self_test = true;
        } else if (flag == "--token-timeline") {
            options.token_timeline = true;
        } else if (value.empty()) {
            throw std::invalid_argument("expected --option=value: " + std::string(flag));
        } else if (key == "--fixture") {
            options.fixture = std::string(value);
        } else if (key == "--conversation") {
            options.conversation = std::string(value);
        } else if (key == "--variants") {
            options.variants = std::string(value);
        } else if (key == "--reference-ids") {
            options.reference_ids = std::string(value);
        } else if (key == "--ids-out") {
            options.ids_out = std::string(value);
        } else if (key == "--dry-run-diverge") {
            options.dry_run_diverge = std::string(value);
        } else if (key == "--context-cache-mib") {
            options.context_cache_mib = positive(value);
        } else if (key == "--expert-state-file") {
            options.engine.expert_state_path = std::string(value);
        } else if (key == "--ram-reserve-mib") {
            options.engine.ram_headroom_bytes = std::uint64_t(positive(value)) << 20;
        } else if (key == "--vram-headroom-mib") {
            // Per-device VRAM kept free beyond the expert pool (prefill scratch); default 1024.
            options.engine.vram_headroom_bytes = std::uint64_t(positive(value)) << 20;
        } else if (key == "--output") {
            options.output = std::string(value);
        } else if (key == "--max-tokens") {
            options.max_tokens = positive(value);
        } else if (key == "--spec") {
            options.engine.speculative.backend = product::parse_speculative_backend(value);
        } else if (key == "--draft-model") {
            options.engine.speculative.draft_model = std::string(value);
        } else if (key == "--draft-tokens") {
            options.engine.speculative.draft_tokens = positive(value);
        } else if (key == "--repeats") {
            options.repeats = positive(value);
        } else if (key == "--max-context") {
            options.engine.max_context = positive(value);
        } else if (key == "--prefill-chunk") {
            options.engine.prefill_chunk = positive(value);
        } else if (key == "--layer-split") {
            options.engine.layer_split = positive(value);
        } else if (key == "--chat-template") {
            options.engine.chat_template_path = std::string(value);
        } else if (key == "--devices") {
            options.engine.devices.clear();
            while (!value.empty()) {
                const auto comma = value.find(',');
                const auto field = value.substr(0, comma);
                int ordinal      = -1;
                const auto parsed =
                    std::from_chars(field.data(), field.data() + field.size(), ordinal);
                if (parsed.ec != std::errc{} || parsed.ptr != field.data() + field.size() ||
                    ordinal < 0) {
                    throw std::invalid_argument("invalid --devices ordinal");
                }
                options.engine.devices.push_back(ordinal);
                if (comma == std::string_view::npos) { break; }
                value.remove_prefix(comma + 1);
                if (value.empty()) { throw std::invalid_argument("empty --devices ordinal"); }
            }
            if (options.engine.devices.size() != 2 ||
                options.engine.devices[0] == options.engine.devices[1]) {
                throw std::invalid_argument("resident split profile requires two distinct devices");
            }
            options.engine.device = options.engine.devices.front();
        } else {
            throw std::invalid_argument("unknown option: " + std::string(key));
        }
    }
    if (options.self_test) { return options; }
    if (options.fixture.empty() == options.conversation.empty()) {
        throw std::invalid_argument("supply exactly one of --fixture or --conversation");
    }
    if (!options.variants.empty() && !options.fixture.empty()) {
        throw std::invalid_argument("--variants requires --conversation");
    }
    if (!options.dry_run_diverge.empty() && !options.dry_run) {
        throw std::invalid_argument("--dry-run-diverge requires --dry-run");
    }
    if (!options.list && !options.validate_only && !options.dry_run &&
        options.engine.artifact_path.empty()) {
        throw std::invalid_argument("GPU profiling requires an explicit ARTIFACT");
    }
    if (options.context_cache_mib) {
        options.engine.context_cache.host_capacity_bytes = options.context_cache_mib << 20;
    }
    return options;
}

std::vector<Turn> load_turns(Options& options) {
    std::vector<Turn> turns;
    if (!options.fixture.empty()) {
        const auto fixture   = read_json(options.fixture);
        const auto short_ids = token_ids(fixture.at("short_english_ids"));
        const auto long_ids  = token_ids(fixture.at("prose_4k_ids"));
        if (long_ids.size() != 4096) {
            throw std::invalid_argument("4K fixture must have 4096 IDs");
        }
        if (options.max_tokens > 16) {
            throw std::invalid_argument("fixture output budget must be 1..16 tokens");
        }
        for (const auto& workload : {std::pair{"short", short_ids}, std::pair{"4096", long_ids}}) {
            for (std::uint32_t repeat = 0; repeat < options.repeats; ++repeat) {
                Turn turn;
                turn.name       = std::string(workload.first) + "-" + std::to_string(repeat);
                turn.prompt_ids = workload.second;
                turn.max_tokens = options.max_tokens;
                turns.push_back(std::move(turn));
            }
        }
    } else {
        const auto document = read_json(options.conversation);
        const auto& records = document.is_array() ? document : document.at("turns");
        if (!records.is_array() || records.empty()) {
            throw std::invalid_argument("conversation requires a nonempty turns array");
        }
        std::set<std::string> names;
        for (const auto& record : records) {
            Turn turn;
            turn.name       = "turn-" + std::to_string(turns.size());
            turn.max_tokens = options.max_tokens;
            if (record.is_array()) {
                turn.prompt_ids = token_ids(record);
            } else {
                turn.name            = record.value("name", turn.name);
                turn.append_previous = record.value("append_previous", false);
                turn.measure         = record.value("measure", true);
                if (record.contains("close_previous_with")) {
                    const auto close = token_ids(Json::array({record.at("close_previous_with")}));
                    turn.close_previous = close.front();
                    if (!turn.append_previous) {
                        throw std::invalid_argument("close_previous_with requires append_previous");
                    }
                }
                turn.prompt_ids = token_ids(record.at("prompt_ids"), turn.close_previous.has_value());
                if (record.contains("expect_ids")) { turn.expect_ids = token_ids(record.at("expect_ids")); }
                if (record.contains("max_tokens")) {
                    const auto& count = record.at("max_tokens");
                    if (!count.is_number_integer() || count <= 0 ||
                        count > (std::numeric_limits<std::uint32_t>::max)()) {
                        throw std::invalid_argument("invalid turn max_tokens");
                    }
                    turn.max_tokens = count.get<std::uint32_t>();
                }
            }
            if (!valid_name(turn.name) || !names.insert(turn.name).second) {
                throw std::invalid_argument("turn names must be unique [A-Za-z0-9._-]{1,48}: " +
                                            turn.name);
            }
            if (turn.append_previous && turns.empty()) {
                throw std::invalid_argument("first turn cannot append previous history");
            }
            if (turn.expect_ids && turn.expect_ids->size() > turn.max_tokens) {
                throw std::invalid_argument("expect_ids longer than the turn output budget");
            }
            turns.push_back(std::move(turn));
        }
    }
    std::uint64_t previous = 0;
    std::uint64_t required = 2;
    for (const auto& turn : turns) {
        if (turn.max_tokens > max_turn_output) {
            throw std::invalid_argument("resident profile output budget must be 1..4096 tokens");
        }
        const auto prompt = turn.prompt_ids.size() +
                            (turn.append_previous ? previous + (turn.close_previous ? 1 : 0) : 0);
        previous = prompt + turn.max_tokens;
        required = (std::max)(required, previous);
        if (required > (std::numeric_limits<std::uint32_t>::max)()) {
            throw std::invalid_argument("conversation exceeds uint32 context domain");
        }
    }
    if (!options.engine.max_context) {
        options.engine.max_context = static_cast<std::uint32_t>(required);
    } else if (options.engine.max_context < required) {
        throw std::invalid_argument("--max-context cannot hold prompts and requested output");
    }
    return turns;
}

// Environment seen by the DeepSeek option parser with `overrides` applied on top of the process.
runtime::DeepSeekEnvironment overlay_environment(
    const std::map<std::string, std::optional<std::string>>& overrides) {
    return [&overrides](std::string_view key) -> std::optional<std::string> {
        const auto found = overrides.find(std::string(key));
        if (found != overrides.end()) {
            if (!found->second || found->second->empty()) { return {}; }
            return found->second;
        }
        if (const auto* value = std::getenv(std::string(key).c_str())) { return std::string(value); }
        return {};
    };
}

Plan load_plan(const Options& options, const std::vector<Turn>& turns) {
    Plan plan;
    if (options.variants.empty()) {
        plan.variants.push_back({"default", {}});
        Pass pass;
        pass.variant   = "default";
        pass.canonical = true;
        plan.passes.push_back(pass);
        return plan;
    }
    plan.from_file      = true;
    const auto document = read_json(options.variants);
    if (document.value("kind", "") != variants_kind) {
        throw std::invalid_argument("variants file kind must be " + std::string(variants_kind));
    }
    const auto& variants = document.at("variants");
    if (!variants.is_array() || variants.empty()) {
        throw std::invalid_argument("variants requires a nonempty array");
    }
    std::set<std::string> names;
    for (const auto& record : variants) {
        Variant variant;
        variant.name = record.at("name").get<std::string>();
        if (!valid_name(variant.name) || !names.insert(variant.name).second) {
            throw std::invalid_argument("variant names must be unique [A-Za-z0-9._-]{1,48}: " +
                                        variant.name);
        }
        if (record.contains("overrides")) {
            for (const auto& [key, value] : record.at("overrides").items()) {
                if (!runtime::deepseek_v41_runtime_switchable(key)) {
                    throw std::invalid_argument(
                        "variant " + variant.name + ": " + key +
                        " is not runtime-switchable (construction-only options need a separate "
                        "process; to make an option switchable copy it in "
                        "Program::update_runtime_options and list it in "
                        "deepseek_v41_runtime_switchable)");
                }
                if (value.is_null()) {
                    variant.overrides[key] = std::nullopt;
                } else if (value.is_string()) {
                    variant.overrides[key] = value.get<std::string>();
                } else {
                    throw std::invalid_argument("variant override values must be strings or null");
                }
            }
        }
        // Validate values with the real parser and require every key to be read by it.
        try {
            const auto parsed = runtime::parse_deepseek_v41_environment(
                options.engine, overlay_environment(variant.overrides));
            for (const auto& item : variant.overrides) {
                if (!parsed.keys.contains(item.first)) {
                    throw std::invalid_argument(item.first +
                                                " is not read for this device configuration");
                }
            }
        } catch (const std::exception& error) {
            throw std::invalid_argument("variant " + variant.name + ": " + error.what());
        }
        plan.variants.push_back(std::move(variant));
    }
    std::vector<std::string> order;
    if (document.contains("order")) {
        for (const auto& name : document.at("order")) { order.push_back(name.get<std::string>()); }
    } else {
        for (const auto& variant : plan.variants) { order.push_back(variant.name); }
    }
    if (order.empty()) { throw std::invalid_argument("variants order is empty"); }
    for (const auto& name : order) {
        if (!names.contains(name)) { throw std::invalid_argument("order names unknown variant " + name); }
    }
    std::optional<std::string> prime = order.front();
    if (document.contains("prime")) {
        if (document.at("prime").is_null()) {
            prime.reset();
        } else {
            prime = document.at("prime").get<std::string>();
            if (!names.contains(*prime)) { throw std::invalid_argument("prime names unknown variant"); }
        }
    }
    plan.prefix_cache = document.value("prefix_cache", std::string("keep"));
    if (plan.prefix_cache != "keep" && plan.prefix_cache != "clear") {
        throw std::invalid_argument("prefix_cache must be keep or clear");
    }
    plan.gate_each_pass = document.value("archived_gate_each_pass", true);
    plan.gate_mode      = document.value("gate", std::string("prime"));
    if (plan.gate_mode != "prime" && plan.gate_mode != "per_variant") {
        throw std::invalid_argument("gate must be prime or per_variant");
    }
    if (document.contains("warmup") && !document.at("warmup").is_null()) {
        const auto& warmup = document.at("warmup");
        const auto name    = warmup.at("turn").get<std::string>();
        const auto found   = std::find_if(turns.begin(), turns.end(),
                                          [&](const Turn& turn) { return turn.name == name; });
        if (found == turns.end()) { throw std::invalid_argument("warmup names unknown turn " + name); }
        plan.warmup_turn   = static_cast<std::size_t>(found - turns.begin());
        plan.warmup_tokens = warmup.at("max_tokens").get<std::uint32_t>();
        if (!plan.warmup_tokens || plan.warmup_tokens > found->max_tokens) {
            throw std::invalid_argument("warmup max_tokens must be 1..turn max_tokens");
        }
        if (!prime) { throw std::invalid_argument("warmup requires a prime pass"); }
    }
    const auto add = [&](const std::string& variant, const std::string& kind) {
        Pass pass;
        pass.index              = plan.passes.size();
        pass.variant            = variant;
        pass.kind               = kind;
        pass.reload             = true;
        pass.gate               = plan.gate_each_pass;
        pass.clear_prefix_cache = plan.prefix_cache == "clear";
        pass.canonical          = plan.passes.empty();
        plan.passes.push_back(pass);
    };
    if (prime) { add(*prime, "prime"); }
    for (const auto& name : order) { add(name, "measured"); }
    return plan;
}

// Sets every key named by any variant to that variant's override or back to its startup value.
class EnvironmentController {
public:
    explicit EnvironmentController(const Plan& plan) {
        for (const auto& variant : plan.variants) {
            for (const auto& item : variant.overrides) {
                if (!startup_.contains(item.first)) { startup_[item.first] = getenv_string(item.first); }
            }
        }
    }

    void apply(const Variant* variant) const {
        for (const auto& [key, startup] : startup_) {
            std::optional<std::string> value = startup;
            if (variant) {
                const auto found = variant->overrides.find(key);
                if (found != variant->overrides.end()) { value = found->second; }
            }
            runtime::set_deepseek_v41_process_environment(key, value);
        }
    }

private:
    std::map<std::string, std::optional<std::string>> startup_;
};

void boundary(const Json& record) {
    std::cout.flush();
    std::cerr << "resident_decode_boundary " << record.dump() << '\n' << std::flush;
}

Json rate(std::uint64_t tokens, double seconds) {
    return seconds > 0 && tokens ? Json(static_cast<double>(tokens) / seconds) : Json(nullptr);
}

struct Outcome {
    GenerationResult result;
    double request_wall_seconds = 0;
    std::vector<std::pair<std::uint32_t, std::uint64_t>> timeline;
};

class Runner {
public:
    virtual ~Runner()                     = default;
    virtual Json snapshot()               = 0;
    virtual void reload()                 = 0;
    virtual void begin_pass(const Pass&) {}
    virtual Outcome generate(const std::vector<TokenId>& prompt, std::uint32_t max_tokens,
                             bool timeline) = 0;
};

RequestOptions greedy_request(std::uint32_t max_tokens) {
    RequestOptions request;
    request.execution.requested_output_tokens    = max_tokens;
    request.execution.sampling.temperature       = 0;
    request.execution.sampling.top_k             = 1;
    request.execution.sampling.top_p             = 1;
    request.execution.sampling.min_p             = 0;
    request.execution.sampling.presence_penalty  = 0;
    request.execution.sampling.frequency_penalty = 0;
    request.execution.sampling.seed              = 0;
    request.execution.allow_prefix_reuse         = true;
    return request;
}

class TimelineSink final : public OutputSink {
public:
    void start(GenerationStart) override {}
    void progress(PromptProgress) override {}
    void timing(GenerationTimingObservation timing) override {
        points.emplace_back(timing.generated_tokens, timing.generation_elapsed_ns);
    }
    void publish(OutputDelta) override {}
    std::vector<std::pair<std::uint32_t, std::uint64_t>> points;
};

class EngineRunner final : public Runner {
public:
    explicit EngineRunner(Engine& engine) : engine_(engine) {}

    Json snapshot() override {
        const auto stats  = engine_.runtime_stats();
        const auto memory = engine_.memory_summary();
        return {{"prompt_tokens", stats.prompt_tokens},
                {"generated_tokens", stats.generated_tokens},
                {"computed_prefill_tokens", stats.computed_prefill_tokens},
                {"committed_decode_tokens", stats.committed_decode_tokens},
                {"decode_rounds", stats.decode_rounds},
                {"reused_prompt_tokens", stats.reused_prompt_tokens},
                {"state_d2h_bytes", stats.state_d2h_bytes},
                {"state_h2d_bytes", stats.state_h2d_bytes},
                {"state_d2d_bytes", stats.state_d2d_bytes},
                {"host_context_capacity_bytes", memory.host_context_capacity_bytes},
                {"host_context_occupied_bytes", memory.host_context_occupied_bytes},
                {"kv_payload_bytes", memory.kv_payload_bytes},
                {"expert_residency", nullptr}};
    }

    void reload() override { engine_.reset_memory_peaks(); }

    Outcome generate(const std::vector<TokenId>& prompt, std::uint32_t max_tokens,
                     bool timeline) override {
        auto prepared = engine_.prepare_tokens(prompt, true);
        GenerationObservationOptions observation;
        observation.phase_timings = true;
        observation.live_timings  = timeline;
        Outcome outcome;
        const auto started = Clock::now();
        if (timeline) {
            TimelineSink sink;
            auto handle = engine_.submit(std::move(prepared), greedy_request(max_tokens),
                                         OutputConsumerMode::Streaming, observation);
            outcome.result   = handle.wait(&sink);
            outcome.timeline = std::move(sink.points);
        } else {
            auto handle = engine_.submit(std::move(prepared), greedy_request(max_tokens),
                                         OutputConsumerMode::Aggregate, observation);
            outcome.result = handle.wait();
        }
        outcome.request_wall_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        return outcome;
    }

private:
    Engine& engine_;
};

// CPU-only stand-in for the Engine (--dry-run): mirrors the DeepSeek reload hook with the same
// helpers, keeps an exact-prefix cache like the native Generation, and prints the same stderr
// record formats from synthetic cumulative counters, so the variant/reload logic and the
// external parser can be exercised without a model. Its timings are fabricated, not measured.
class FakeRunner final : public Runner {
public:
    FakeRunner(const EngineOptions& engine, std::string diverge)
        : engine_(engine), diverge_(std::move(diverge)) {
        auto parsed = runtime::parse_deepseek_v41_environment(
            engine_, runtime::deepseek_v41_process_environment());
        startup_  = parsed.keys;
        options_  = parsed.options;
        counters_ = parsed.profile_counters;
        segments_.resize(2);
        tiers_.resize(2);
        reshuffle(0);
        std::fprintf(stderr, "deepseek_initial_fill keys=15360 read_bytes=0 seconds=0.000000 dry_run=1\n");
        emit("initial");
    }

    void begin_pass(const Pass& pass) override { variant_ = pass.variant; }

    Json snapshot() override {
        return {{"prompt_tokens", prompt_tokens_},
                {"generated_tokens", generated_tokens_},
                {"computed_prefill_tokens", computed_tokens_},
                {"committed_decode_tokens", decode_tokens_},
                {"decode_rounds", decode_tokens_},
                {"reused_prompt_tokens", reused_tokens_},
                {"host_context_capacity_bytes", 536870912},
                {"host_context_occupied_bytes", cache_.size() * 4096},
                {"kv_payload_bytes", 31507456},
                {"expert_residency", nullptr},
                {"dry_run", true}};
    }

    void reload() override {
        const auto* requested = std::getenv(runtime::deepseek_v41_reload_token_key);
        if (!requested || !*requested || token_ == requested) { return; }
        token_      = requested;
        std::string status = token_ + " ok";
        try {
            auto parsed = runtime::parse_deepseek_v41_environment(
                engine_, runtime::deepseek_v41_process_environment());
            const auto changes = runtime::deepseek_v41_environment_changes(startup_, parsed.keys);
            const auto join    = [](const std::vector<std::string>& keys) {
                std::string text;
                for (const auto& key : keys) { text += (text.empty() ? "" : ",") + key; }
                return text.empty() ? std::string("-") : text;
            };
            if (!changes.construction.empty()) {
                throw std::invalid_argument("construction-only DeepSeek options changed: " +
                                            join(changes.construction));
            }
            const auto control = [](const char* key) {
                const auto* value = std::getenv(key);
                if (!value || !*value || std::string_view(value) == "0") { return false; }
                if (std::string_view(value) == "1") { return true; }
                throw std::invalid_argument(std::string(key) + " must be 0 or 1");
            };
            const bool clear = control(runtime::deepseek_v41_reload_clear_key);
            const bool gate  = control(runtime::deepseek_v41_reload_gate_key);
            options_         = parsed.options;
            counters_        = parsed.profile_counters;
            if (clear) { cache_.clear(); }
            ++reloads_;
            reshuffle(reloads_);
            std::fprintf(stderr,
                         "deepseek_runtime_reload token=%s phase=applied profile=%d event_profile=%d "
                         "profile_counters=%d clear_prefix_cache=%d gate=%d changed=%s runtime=%s\n",
                         token_.c_str(), options_.profile ? 1 : 0,
                         options_.toggles.event_profile ? 1 : 0, counters_ ? 1 : 0, clear ? 1 : 0,
                         gate ? 1 : 0, join(changes.runtime).c_str(),
                         runtime::describe_deepseek_v41_runtime_environment(parsed.keys).c_str());
            if (gate) {
                for (int position = 0; position < 6; ++position) {
                    std::fprintf(stderr, "deepseek_archived_gate position=%d bitwise=PASS width=129280 dry_run=1\n",
                                 position);
                }
                std::fprintf(stderr, "deepseek_runtime_reload token=%s phase=gate result=PASS records=6\n",
                             token_.c_str());
            }
            if (options_.profile || counters_) { emit("reload"); }
        } catch (const std::exception& error) {
            status = token_ + " error " + error.what();
            std::fprintf(stderr, "deepseek_runtime_reload token=%s phase=failed reason=%s\n",
                         token_.c_str(), error.what());
        }
        std::fflush(stderr);
        runtime::set_deepseek_v41_process_environment(runtime::deepseek_v41_reload_status_key, status);
    }

    Outcome generate(const std::vector<TokenId>& prompt, std::uint32_t max_tokens,
                     bool timeline) override {
        if (prompt.empty() || max_tokens == 0) { throw std::invalid_argument("fake request"); }
        Outcome outcome;
        auto& result = outcome.result;
        result.engine_request_id = ++requests_;
        std::size_t reused       = 0;
        for (const auto& entry : cache_) {
            if (entry.size() < prompt.size() && entry.size() > reused &&
                std::equal(entry.begin(), entry.end(), prompt.begin())) {
                reused = entry.size();
            }
        }
        const auto computed = prompt.size() - reused;
        if (reused < prompt.size() - 1) {
            cache_.emplace_back(prompt.begin(), prompt.end() - 1);
            if (cache_.size() > 8) { cache_.erase(cache_.begin()); }
        }
        const double prefill_seconds = 0.010 + 0.35 * static_cast<double>(computed);
        segments_[0].attention_seconds += profiled() ? 0.03 * computed : 0;
        segments_[1].attention_seconds += profiled() ? 0.02 * computed : 0;
        emit("prefill");
        // Generated IDs: the known short-gate answer, else a deterministic function of the prompt.
        static const std::vector<TokenId> gate_prompt{0, 671, 6102, 294, 8760, 344};
        static const std::vector<TokenId> gate_answer{11111, 16, 660, 270};
        std::vector<TokenId> ids;
        if (prompt == gate_prompt) {
            ids.assign(gate_answer.begin(),
                       gate_answer.begin() + (std::min<std::size_t>)(max_tokens, gate_answer.size()));
        } else {
            const auto seed = ids_hash(prompt);
            for (std::uint32_t index = 0; index < max_tokens; ++index) {
                ids.push_back(static_cast<TokenId>(2 + (seed + 7919ULL * index) % 120000ULL));
            }
            if (!diverge_.empty() && diverge_ == variant_) { ids.back() ^= 1; }
        }
        const auto steps   = ids.size() - 1;
        const auto workers = static_cast<double>(
            options_.segment_cpu_miss.empty() ? options_.cpu_miss.workers
                                              : options_.segment_cpu_miss.front().workers);
        // Fabricated per-token component costs (seconds), loosely shaped like run 074530.
        const double context    = static_cast<double>(prompt.size());
        const double inflate    = profiled() ? 1.04 : 1.0;
        const double attention  = (0.0728 + 2e-6 * context) * inflate;
        const double shared     = 0.0062 * inflate, gpu = 0.0265 * inflate;
        const double cpu        = 0.0547 * 6.0 / (std::max)(1.0, workers) *
                           (options_.cpu_miss.fused_kernel ? 0.3 : 1.0);
        const double transfer   = 0.0025, upload = 0.0143, demotion = 0.0112, wait = 0.0016;
        const double handoff    = 0.0019 * inflate;
        const double trace      = options_.check_layer_finite ? 0.004 : 0.0;
        const double untraced   = 0.030;
        const double step       = attention + shared + gpu + cpu + transfer + upload + demotion +
                                  wait + handoff + trace + untraced;
        const double compute    = step + 0.0003;
        const double wall       = compute + 0.0002;
        for (std::size_t index = 0; index < steps; ++index) {
            auto& front = segments_[0];
            auto& back  = segments_[1];
            if (profiled()) {
                front.attention_seconds += attention * 0.6;
                back.attention_seconds += attention * 0.4;
                front.shared_expert_seconds += shared * 0.6;
                back.shared_expert_seconds += shared * 0.4;
                front.routed_compute_seconds += gpu * 0.5;
                back.routed_compute_seconds += gpu * 0.5;
                total_.handoff_seconds += handoff;
                total_.handoff_borrowed_seconds += handoff * 0.9;
                total_.handoff_boundary_seconds += handoff * 0.05;
                total_.handoff_kv_seconds += handoff * 0.05;
                front.trace_seconds += trace;
            }
            ++total_.handoff_calls;
            front.cpu_miss_seconds += cpu;
            front.cpu_misses += 33;
            front.cpu_transfer_seconds += transfer;
            back.experts.upload_seconds += upload;
            back.experts.upload_bytes += 247'100'000;
            back.experts.demotion_seconds += demotion;
            back.experts.demotions += 33;
            front.experts.wait_seconds += wait;
            total_.steps += 1;
            total_.step_wall_seconds += step;
            total_.host_syncs += 420;
            ++decode_tokens_;
            if (profiled() && (options_.toggles.event_profile || options_.toggles.step_profile)) {
                const double traced = step - untraced;
                std::fprintf(stderr,
                             "deepseek_step_profile position=%zu wall_s=%.6f traced_s=%.6f "
                             "untraced_s=%.6f handoff_s=%.6f event_scopes=%d host_syncs=420 "
                             "expert_loads=200\n",
                             prompt.size() + index, step, traced, step - traced, handoff,
                             options_.toggles.event_profile ? 1 : 0);
            }
            std::fprintf(stderr, "expert_decode_read_bytes=0 decode_tokens=%llu request=%llu\n",
                         static_cast<unsigned long long>(decode_tokens_),
                         static_cast<unsigned long long>(requests_));
        }
        emit("finish");
        prompt_tokens_ += prompt.size();
        reused_tokens_ += reused;
        computed_tokens_ += computed;
        generated_tokens_ += ids.size();
        result.prompt.prompt_tokens             = static_cast<std::uint32_t>(prompt.size());
        result.reused_prompt_tokens             = static_cast<std::uint32_t>(reused);
        result.computed_prefill_tokens          = static_cast<std::uint32_t>(computed);
        result.generated_token_ids              = ids;
        result.finish_reason                    = FinishReason::OutputLimit;
        result.timings.prompt_wall_seconds      = prefill_seconds;
        result.timings.prefill_seconds          = prefill_seconds - 0.001;
        result.timings.decode_seconds           = compute * static_cast<double>(steps);
        result.timings.generation_wall_seconds  = wall * static_cast<double>(steps);
        outcome.request_wall_seconds            = prefill_seconds + wall * static_cast<double>(steps) + 0.002;
        if (timeline) {
            for (std::size_t index = 0; index < ids.size(); ++index) {
                outcome.timeline.emplace_back(static_cast<std::uint32_t>(index + 1),
                                              static_cast<std::uint64_t>(wall * 1e9 * index));
            }
        }
        return outcome;
    }

private:
    bool profiled() const { return options_.profile; }

    void reshuffle(std::uint64_t round) {
        for (std::size_t segment = 0; segment < tiers_.size(); ++segment) {
            auto& tier = tiers_[segment];
            tier.resident_keys.clear();
            tier.device.clear();
            std::uint32_t gpu = 0;
            for (std::uint32_t key = 0; key < 15360; ++key) {
                if ((key % 2) != segment) { continue; }
                if ((key + round) % 3 == 0) {
                    tier.resident_keys.push_back(key);
                    ++gpu;
                }
            }
            for (std::uint32_t key = 0; key < 15360; ++key) {
                if ((key % 2) == segment && (key + round) % 3 != 0) { tier.resident_keys.push_back(key); }
            }
            native::ExpertClassCache::ClassUsage usage{8'600'000};
            usage.ready = gpu;
            tier.device.push_back(usage);
            tier.unique_keys = tier.resident_keys.size();
        }
    }

    void emit(const char* phase) {
        if (!(options_.profile || counters_)) { return; }
        runtime::emit_deepseek_v41_profile_records(segments_, total_, tiers_, phase);
    }

    EngineOptions engine_;
    std::string diverge_, variant_, token_;
    runtime::DeepSeekRecordedEnvironment startup_;
    native::ProgramOptions options_;
    bool counters_ = false;
    std::vector<native::ProgramStats> segments_;
    native::ProgramStats total_;
    std::vector<native::ExpertTierUsage> tiers_;
    std::vector<std::vector<TokenId>> cache_;
    std::uint64_t requests_ = 0, reloads_ = 0, decode_tokens_ = 0;
    std::uint64_t prompt_tokens_ = 0, reused_tokens_ = 0, computed_tokens_ = 0, generated_tokens_ = 0;
};

std::string request_reload(Runner& runner, const Pass& pass) {
    runtime::set_deepseek_v41_process_environment(runtime::deepseek_v41_reload_gate_key,
                                                  std::string(pass.gate ? "1" : "0"));
    runtime::set_deepseek_v41_process_environment(runtime::deepseek_v41_reload_clear_key,
                                                  std::string(pass.clear_prefix_cache ? "1" : "0"));
    std::string status;
    // A request's lane is released by the Engine worker; retry briefly if it is not idle yet.
    for (int attempt = 0; attempt < 5; ++attempt) {
        const auto token = "p" + std::to_string(pass.index) + "-" + pass.variant +
                           (attempt ? "-r" + std::to_string(attempt) : std::string());
        runtime::set_deepseek_v41_process_environment(runtime::deepseek_v41_reload_status_key, {});
        runtime::set_deepseek_v41_process_environment(runtime::deepseek_v41_reload_token_key, token);
        runner.reload();
        status = getenv_string(runtime::deepseek_v41_reload_status_key).value_or("<none>");
        if (status == token + " ok") { return status; }
        if (status.find("idle lane") == std::string::npos) { break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    throw std::runtime_error("runtime reload for pass " + std::to_string(pass.index) +
                             " failed: " + status);
}

std::map<std::string, std::vector<TokenId>> load_reference(const std::filesystem::path& path) {
    std::map<std::string, std::vector<TokenId>> result;
    if (path.empty()) { return result; }
    const auto document = read_json(path);
    if (document.value("kind", "") != ids_kind) {
        throw std::invalid_argument("reference IDs kind must be " + std::string(ids_kind));
    }
    for (const auto& turn : document.at("turns")) {
        result[turn.at("name").get<std::string>()] = token_ids(turn.at("generated_ids"));
    }
    return result;
}

struct Canon {
    std::vector<TokenId> prompt, generated;
    bool present = false;
};

std::vector<TokenId> turn_prompt(const std::vector<Turn>& turns, const std::vector<Canon>& canon,
                                 std::size_t index) {
    const auto& turn = turns[index];
    std::vector<TokenId> prompt;
    if (turn.append_previous) {
        const auto& previous = canon.at(index - 1);
        if (!previous.present) { throw std::logic_error("previous canonical turn missing"); }
        prompt = previous.prompt;
        prompt.insert(prompt.end(), previous.generated.begin(), previous.generated.end());
        if (turn.close_previous && (prompt.empty() || prompt.back() != *turn.close_previous)) {
            prompt.push_back(*turn.close_previous);
        }
    }
    prompt.insert(prompt.end(), turn.prompt_ids.begin(), turn.prompt_ids.end());
    return prompt;
}

Json timings_json(const GenerationEngineTiming& timing) {
    return {{"queue_wait_seconds", timing.queue_wait_seconds},
            {"engine_boundary_exposed_seconds", timing.engine_boundary_exposed_seconds},
            {"program_submit_exposed_seconds", timing.program_submit_exposed_seconds},
            {"program_post_exposed_seconds", timing.program_post_exposed_seconds},
            {"engine_commit_output_exposed_seconds", timing.engine_commit_output_exposed_seconds},
            {"engine_maintenance_exposed_seconds", timing.engine_maintenance_exposed_seconds},
            {"device_wait_exposed_seconds", timing.device_wait_exposed_seconds},
            {"decode_host_exposed_seconds", timing.decode_host_exposed_seconds},
            {"decode_device_wait_exposed_seconds", timing.decode_device_wait_exposed_seconds},
            {"prefill_units", timing.prefill_units},
            {"decode_rounds", timing.decode_rounds}};
}

struct Totals {
    std::uint64_t intervals = 0, computed = 0;
    double decode_wall = 0, decode_compute = 0, prefill_wall = 0;
    std::uint64_t hash = 14695981039346656037ULL;
};

// Runs every pass of `plan`; returns 0 when all exactness gates pass, 3 otherwise.
int run_benchmark(Runner& runner, const Options& options, const std::vector<Turn>& turns,
                  const Plan& plan, const std::function<void(const Json&)>& emit) {
    const auto reference = load_reference(options.reference_ids);
    EnvironmentController environment(plan);
    std::vector<Canon> canon(turns.size());
    std::map<std::string, std::map<std::size_t, std::vector<TokenId>>> variant_reference;
    bool gate_ok = true;
    std::vector<std::string> failures;
    std::map<std::string, Totals> per_variant;
    std::uint64_t second_half_tokens = 0;
    double second_half_seconds       = 0;
    for (const auto& pass : plan.passes) {
        const auto& variant = plan.variant(pass.variant);
        environment.apply(&variant);
        runner.begin_pass(pass);
        Json overrides = Json::object();
        for (const auto& [key, value] : variant.overrides) {
            overrides[key] = value ? Json(*value) : Json(nullptr);
        }
        Json begin{{"event", "pass_begin"},   {"pass", pass.index},
                   {"variant", pass.variant}, {"kind", pass.kind},
                   {"overrides", overrides},  {"reload", pass.reload},
                   {"gate", pass.gate},       {"clear_prefix_cache", pass.clear_prefix_cache},
                   {"canonical", pass.canonical}};
        boundary({{"event", "pass_begin"}, {"pass", pass.index}, {"variant", pass.variant},
                  {"kind", pass.kind}});
        if (pass.reload) { begin["reload_status"] = request_reload(runner, pass); }
        emit(begin);
        Totals totals;
        std::vector<std::string> mismatched;
        const auto run_turn = [&](std::size_t index, bool warmup) {
            const auto& turn = turns[index];
            const auto prompt =
                warmup ? canon.at(index).prompt : turn_prompt(turns, canon, index);
            const auto max_tokens = warmup ? plan.warmup_tokens : turn.max_tokens;
            const auto before     = runner.snapshot();
            boundary({{"event", "turn_begin"}, {"turn", index}, {"pass", pass.index},
                      {"warmup", warmup}});
            emit({{"event", "turn_begin"}, {"turn", index}, {"pass", pass.index},
                  {"variant", pass.variant}, {"name", turn.name}, {"warmup", warmup},
                  {"prompt_tokens", prompt.size()}, {"runtime_before", before}});
            // INFERNIX_PROFILE_CAPTURE_TURN=<n>: cudaProfilerStart/Stop around turn n of the
            // first pass (Nsight Systems --capture-range=cudaProfilerApi).
            const char* capture_env = std::getenv("INFERNIX_PROFILE_CAPTURE_TURN");
            const bool capture      = capture_env && !warmup && pass.index == 0 &&
                                 std::strtoul(capture_env, nullptr, 10) == index;
            // INFERNIX_PROFILE_SLEEP_BEFORE_TURN=<turn>:<seconds>[,<turn>:<seconds>...]: idle sleep
            // before measured turn <turn> of the first pass (drive-window timing experiments).
            if (const char* sleeps = std::getenv("INFERNIX_PROFILE_SLEEP_BEFORE_TURN");
                sleeps && !warmup && pass.index == 0) {
                std::stringstream list(sleeps);
                std::string item;
                while (std::getline(list, item, ',')) {
                    const auto colon = item.find(':');
                    if (colon == std::string::npos) { continue; }
                    if (std::stoul(item.substr(0, colon)) != index) { continue; }
                    const auto seconds = std::stoul(item.substr(colon + 1));
                    std::fprintf(stderr, "resident_decode_sleep turn=%zu seconds=%lu\n", index, seconds);
                    std::this_thread::sleep_for(std::chrono::seconds(seconds));
                }
            }
            if (capture) { cudaProfilerStart(); }
            auto outcome       = runner.generate(prompt, max_tokens, options.token_timeline);
            if (capture) { cudaProfilerStop(); }
            const auto& result = outcome.result;
            boundary({{"event", "turn_end"}, {"turn", index}, {"pass", pass.index},
                      {"warmup", warmup}});
            if (result.generated_token_ids.empty() || result.finish_reason == FinishReason::None) {
                throw std::runtime_error("Engine turn did not commit a completed output");
            }
            const auto& ids    = result.generated_token_ids;
            const auto decoded = ids.size() - 1;
            const bool measure = turn.measure && !warmup;
            Json canonical_match = nullptr, expect_match = nullptr, reference_match = nullptr;
            Json variant_match = nullptr;
            if (plan.gate_mode == "per_variant" && !warmup) {
                auto& seen = variant_reference[pass.variant];
                if (const auto found = seen.find(index); found != seen.end()) {
                    variant_match = ids == found->second;
                } else {
                    seen.emplace(index, ids);
                }
            }
            if (pass.canonical && !warmup) {
                canon[index] = {prompt, ids, true};
            } else {
                const auto& expected = canon.at(index).generated;
                const auto count     = warmup ? (std::min)(ids.size(), expected.size()) : expected.size();
                canonical_match      = ids.size() >= count && (warmup || ids.size() == count) &&
                                  std::equal(expected.begin(), expected.begin() + count, ids.begin());
            }
            if (turn.expect_ids && !warmup) { expect_match = ids == *turn.expect_ids; }
            if (pass.canonical && !warmup && reference.contains(turn.name)) {
                reference_match = ids == reference.at(turn.name);
            }
            const Json no_check = nullptr;
            const Json* gated_canonical = plan.gate_mode == "per_variant" ? &no_check : &canonical_match;
            for (const Json* check : std::initializer_list<const Json*>{gated_canonical, &expect_match, &reference_match, &variant_match}) {
                if (check->is_boolean() && !check->get<bool>()) {
                    gate_ok = false;
                    mismatched.push_back(turn.name + (warmup ? "(warmup)" : ""));
                    break;
                }
            }
            const auto hash = ids_hash(ids);
            Json record{{"event", "turn"},
                        {"turn", index},
                        {"pass", pass.index},
                        {"variant", pass.variant},
                        {"kind", pass.kind},
                        {"name", turn.name},
                        {"warmup", warmup},
                        {"measure", measure},
                        {"engine_request_id", result.engine_request_id},
                        {"prompt_tokens", result.prompt.prompt_tokens},
                        {"reused_tokens", result.reused_prompt_tokens},
                        {"computed_prefill_tokens", result.computed_prefill_tokens},
                        {"committed_tokens", ids.size()},
                        {"decode_token_intervals", decoded},
                        {"prefill_wall_seconds", result.timings.prompt_wall_seconds},
                        {"decode_wall_seconds", result.timings.generation_wall_seconds},
                        {"prefill_compute_seconds", result.timings.prefill_seconds},
                        {"decode_compute_seconds", result.timings.decode_seconds},
                        {"request_wall_seconds", outcome.request_wall_seconds},
                        {"tok_per_second", rate(decoded, result.timings.generation_wall_seconds)},
                        {"generated_ids", ids},
                        {"ids_hash", hex(hash)},
                        {"canonical_match", canonical_match},
                        {"variant_match", variant_match},
                        {"expect_match", expect_match},
                        {"reference_match", reference_match},
                        {"finish_reason", static_cast<unsigned>(result.finish_reason)},
                        {"engine_timing", timings_json(result.engine_timing)},
                        {"speculative", {{"backend", product::speculative_backend_name(
                                                         result.speculative.backend)},
                                         {"enabled", result.speculative.enabled},
                                         {"draft_window", result.speculative.draft_window},
                                         {"rounds", result.speculative.rounds},
                                         {"drafted_tokens", result.speculative.drafted_tokens},
                                         {"accepted_tokens", result.speculative.accepted_tokens},
                                         {"accepted_per_position", result.speculative.accepted_per_position},
                                         {"fallback_steps", result.speculative.fallback_steps}}},
                        {"runtime_before", before},
                        {"runtime_after", runner.snapshot()},
                        {"expert_cache", nullptr},
                        {"ssd_bytes_per_token", nullptr}};
            if (!outcome.timeline.empty()) { record["timeline"] = outcome.timeline; }
            if (result.expert_cache) {
                record["expert_cache"] = {{"routed", result.expert_cache->routed},
                                          {"hits", result.expert_cache->hits}};
            }
            emit(record);
            if (measure) {
                totals.intervals += decoded;
                totals.decode_wall += result.timings.generation_wall_seconds;
                totals.decode_compute += result.timings.decode_seconds;
                totals.prefill_wall += result.timings.prompt_wall_seconds;
                totals.computed += result.computed_prefill_tokens;
                totals.hash = ids_hash(ids, totals.hash);
                if (!plan.from_file && index >= turns.size() / 2) {
                    second_half_tokens += decoded;
                    second_half_seconds += result.timings.generation_wall_seconds;
                }
            }
        };
        if (plan.warmup_turn && !pass.canonical) { run_turn(*plan.warmup_turn, true); }
        for (std::size_t index = 0; index < turns.size(); ++index) { run_turn(index, false); }
        boundary({{"event", "pass_end"}, {"pass", pass.index}, {"variant", pass.variant}});
        const bool pass_ok = mismatched.empty();
        for (const auto& name : mismatched) {
            failures.push_back("pass " + std::to_string(pass.index) + " " + name);
        }
        emit({{"event", "pass_end"},
              {"pass", pass.index},
              {"variant", pass.variant},
              {"kind", pass.kind},
              {"measured_decode_intervals", totals.intervals},
              {"measured_decode_wall_seconds", totals.decode_wall},
              {"measured_decode_compute_seconds", totals.decode_compute},
              {"measured_prefill_wall_seconds", totals.prefill_wall},
              {"measured_computed_prefill_tokens", totals.computed},
              {"tok_per_second", rate(totals.intervals, totals.decode_wall)},
              {"ids_hash", hex(totals.hash)},
              {"gate", pass_ok ? "PASS" : "FAIL"},
              {"mismatched_turns", mismatched}});
        if (pass.kind != "prime") {
            auto& sum = per_variant[pass.variant];
            sum.intervals += totals.intervals;
            sum.decode_wall += totals.decode_wall;
            sum.decode_compute += totals.decode_compute;
        }
    }
    environment.apply(nullptr);
    if (!options.ids_out.empty()) {
        if (std::filesystem::exists(options.ids_out)) {
            throw std::invalid_argument("refusing to overwrite existing --ids-out");
        }
        Json document{{"kind", ids_kind}, {"turns", Json::array()}};
        for (std::size_t index = 0; index < turns.size(); ++index) {
            if (!canon[index].present) { continue; }
            document["turns"].push_back({{"name", turns[index].name},
                                         {"prompt_hash", hex(ids_hash(canon[index].prompt))},
                                         {"generated_ids", canon[index].generated}});
        }
        std::ofstream file(options.ids_out, std::ios::binary);
        file << document.dump(1) << '\n';
        if (!file) { throw std::runtime_error("cannot write --ids-out"); }
    }
    Json variants = Json::object();
    for (const auto& [name, sum] : per_variant) {
        variants[name] = {{"decode_intervals", sum.intervals},
                          {"decode_wall_seconds", sum.decode_wall},
                          {"tok_per_second", rate(sum.intervals, sum.decode_wall)},
                          {"ms_per_token", sum.intervals ? Json(1e3 * sum.decode_wall / sum.intervals)
                                                         : Json(nullptr)}};
    }
    emit({{"event", "summary"},
          {"completed_turns", turns.size()},
          {"passes", plan.passes.size()},
          {"initializations", options.dry_run ? 0 : 1},
          {"dry_run", options.dry_run},
          {"workload", options.conversation.empty() ? "mixed_fixture_attribution" : "conversation"},
          {"second_half_begin", turns.size() / 2},
          {"second_half_decode_token_intervals", second_half_tokens},
          {"second_half_decode_seconds", second_half_seconds},
          {"second_half_tok_per_second", rate(second_half_tokens, second_half_seconds)},
          {"variants", variants},
          {"gate", gate_ok ? "PASS" : "FAIL"},
          {"gate_failures", failures}});
    boundary({{"event", "complete"}, {"gate", gate_ok ? "PASS" : "FAIL"}});
    if (!gate_ok) {
        std::cerr << "resident_decode_profile GATE FAIL: generated IDs differ across passes or "
                     "from expected/reference IDs\n";
    }
    return gate_ok ? 0 : 3;
}

void require_resident_profile(const Plan& plan) {
    const auto* profile = std::getenv("INFERNIX_DEEPSEEK_PROFILE");
    if (!profile || std::string_view(profile) != "1") {
        throw std::invalid_argument(
            "set INFERNIX_DEEPSEEK_PROFILE=1 for cumulative tier diagnostics");
    }
    for (const auto* field : {"EXPERT_RAM_BYTES", "EXPERT_VRAM_BYTES"}) {
        for (const auto* suffix : {"", "_0", "_1"}) {
            const auto key = "INFERNIX_DEEPSEEK_" + std::string(field) + suffix;
            if (std::getenv(key.c_str())) {
                throw std::invalid_argument("resident profile requires automatic tiers; unset " +
                                            key);
            }
        }
    }
    if (!plan.from_file) { return; }
    const bool gated = std::any_of(plan.passes.begin(), plan.passes.end(),
                                   [](const Pass& pass) { return pass.gate; });
    if (gated && (!getenv_string("INFERNIX_DEEPSEEK_ARCHIVED_LOGITS") ||
                  !getenv_string("INFERNIX_DEEPSEEK_ARCHIVED_IDS"))) {
        throw std::invalid_argument("archived_gate_each_pass requires INFERNIX_DEEPSEEK_ARCHIVED_"
                                    "LOGITS and INFERNIX_DEEPSEEK_ARCHIVED_IDS");
    }
    for (const auto& variant : plan.variants) {
        const auto found = variant.overrides.find("INFERNIX_DEEPSEEK_PROFILE");
        if (found != variant.overrides.end() && (!found->second || *found->second == "0") &&
            getenv_string("INFERNIX_DEEPSEEK_PROFILE_COUNTERS").value_or("0") != "1") {
            throw std::invalid_argument("variant " + variant.name +
                                        " turns timing scopes off; set "
                                        "INFERNIX_DEEPSEEK_PROFILE_COUNTERS=1 to keep its counters");
        }
    }
}

Json plan_json(const Plan& plan, const std::vector<Turn>& turns) {
    // Prefill/decode token upper bounds per pass, assuming the native prefix cache behaviour:
    // a turn reuses its longest cached prefix up to prompt-1 tokens.
    Json passes = Json::array();
    std::vector<std::uint64_t> prompts(turns.size());
    std::uint64_t previous = 0;
    for (std::size_t index = 0; index < turns.size(); ++index) {
        const auto& turn = turns[index];
        prompts[index]   = turn.prompt_ids.size() +
                         (turn.append_previous ? previous + (turn.close_previous ? 1 : 0) : 0);
        previous = prompts[index] + turn.max_tokens;
    }
    for (const auto& pass : plan.passes) {
        std::uint64_t prefill = 0, decode = 0, cached = 0;
        const bool warm = !pass.canonical && plan.prefix_cache == "keep";
        if (plan.warmup_turn && !pass.canonical) {
            prefill += 1;
            decode += plan.warmup_tokens;
        }
        for (std::size_t index = 0; index < turns.size(); ++index) {
            const auto& turn = turns[index];
            const auto reuse = warm ? prompts[index] - 1
                                    : (turn.append_previous && cached ? cached : 0);
            prefill += prompts[index] - (std::min)(reuse, prompts[index] - 1);
            decode += turn.max_tokens;
            cached = prompts[index] - 1;
        }
        passes.push_back({{"pass", pass.index},
                          {"variant", pass.variant},
                          {"kind", pass.kind},
                          {"prefill_tokens_upper_bound", prefill},
                          {"decode_tokens_upper_bound", decode},
                          {"reload", pass.reload},
                          {"gate", pass.gate},
                          {"clear_prefix_cache", pass.clear_prefix_cache}});
    }
    return passes;
}

// ---- self-test (CPU only) -----------------------------------------------------------------------
int self_test() {
    int failures   = 0;
    const auto check = [&](bool condition, const char* what) {
        if (!condition) {
            ++failures;
            std::cerr << "SELF-TEST FAIL: " << what << '\n';
        }
    };
    const auto throws = [](auto&& function) {
        try {
            function();
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    using runtime::deepseek_v41_runtime_switchable;
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_PROFILE"), "PROFILE switchable");
    check(!deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_PROFILE_ATTENTION_OPS"),
          "attention ops construction-only");
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_CPU_WORKERS_1"), "CPU_WORKERS_1");
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_CPU_MISS"), "CPU_MISS");
    check(!deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_CPU_WORKERS_x"), "CPU_WORKERS_x");
    check(!deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_CPU_WORKERS_"), "CPU_WORKERS_");
    check(!deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_EXPERT_VRAM_BYTES_0"), "VRAM bytes");
    check(!deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_EXCLUSIVE_TIERS"), "exclusive tiers");
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_CPU_FUSED"), "CPU_FUSED switchable");
    check(!deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_CPU_FUSED_0"), "CPU_FUSED is global");
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_CPU_BYTES_PER_SECOND_0"),
          "CPU_BYTES_PER_SECOND_0 switchable");
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DECODE_PIPELINE"), "WP3 pipeline");
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_LEAN_DECODE"), "lean decode switchable");
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DSPARK_BATCHED"),
          "DSPARK_BATCHED switchable");
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DSPARK_VERIFY_OVERLAP"),
          "DSPARK_VERIFY_OVERLAP switchable");
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_CPU_HOST_UPLOAD_ADVANTAGE_1"),
          "CPU_HOST_UPLOAD_ADVANTAGE_1 switchable");
    check(!deepseek_v41_runtime_switchable("INFERNIX_QWEN_PROFILE"), "foreign prefix");

    EngineOptions engine;
    engine.devices = {0, 1};
    std::map<std::string, std::optional<std::string>> values;
    const runtime::DeepSeekEnvironment fake = [&](std::string_view key) -> std::optional<std::string> {
        const auto found = values.find(std::string(key));
        return found == values.end() ? std::nullopt : found->second;
    };
    const auto base = runtime::parse_deepseek_v41_environment(engine, fake);
    check(base.options.check_layer_finite, "CHECK_LAYER_FINITE defaults to 1");
    check(!base.options.toggles.lean_decode, "LEAN_DECODE defaults to 0");
    values["INFERNIX_DEEPSEEK_LEAN_DECODE"] = "1";
    check(runtime::parse_deepseek_v41_environment(engine, fake).options.toggles.lean_decode,
          "LEAN_DECODE=1 parsed");
    check(runtime::deepseek_v41_environment_changes(
              base.keys, runtime::parse_deepseek_v41_environment(engine, fake).keys)
              .construction.empty(),
          "LEAN_DECODE is a runtime change");
    values["INFERNIX_DEEPSEEK_LEAN_DECODE"] = "2";
    check(throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "LEAN_DECODE=2 rejected");
    values.erase("INFERNIX_DEEPSEEK_LEAN_DECODE");
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_SYNC_LEAN"), "sync lean switchable");
    check(!base.options.toggles.sync_lean, "SYNC_LEAN defaults to 0");
    values["INFERNIX_DEEPSEEK_SYNC_LEAN"] = "1";
    check(runtime::parse_deepseek_v41_environment(engine, fake).options.toggles.sync_lean,
          "SYNC_LEAN=1 parsed");
    check(runtime::deepseek_v41_environment_changes(
              base.keys, runtime::parse_deepseek_v41_environment(engine, fake).keys)
              .construction.empty(),
          "SYNC_LEAN is a runtime change");
    values.erase("INFERNIX_DEEPSEEK_SYNC_LEAN");
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_LANE_PREFETCH"),
          "lane prefetch switchable");
    check(!base.options.toggles.lane_prefetch, "LANE_PREFETCH defaults to 0");
    values["INFERNIX_DEEPSEEK_LANE_PREFETCH"] = "1";
    check(runtime::parse_deepseek_v41_environment(engine, fake).options.toggles.lane_prefetch,
          "LANE_PREFETCH=1 parsed");
    check(runtime::deepseek_v41_environment_changes(
              base.keys, runtime::parse_deepseek_v41_environment(engine, fake).keys)
              .construction.empty(),
          "LANE_PREFETCH is a runtime change");
    values["INFERNIX_DEEPSEEK_LANE_PREFETCH"] = "2";
    check(throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "LANE_PREFETCH=2 rejected");
    values.erase("INFERNIX_DEEPSEEK_LANE_PREFETCH");
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_ENGRAM_DIRECT"),
          "Engram direct reads switchable");
    check(!base.options.toggles.engram_direct && base.options.engram_queue_depth == 64,
          "ENGRAM_DIRECT defaults to 0, ENGRAM_QD to 64");
    values["INFERNIX_DEEPSEEK_ENGRAM_DIRECT"] = "1";
    check(runtime::parse_deepseek_v41_environment(engine, fake).options.toggles.engram_direct,
          "ENGRAM_DIRECT=1 parsed");
    check(runtime::deepseek_v41_environment_changes(
              base.keys, runtime::parse_deepseek_v41_environment(engine, fake).keys)
              .construction.empty(),
          "ENGRAM_DIRECT is a runtime change");
    values["INFERNIX_DEEPSEEK_ENGRAM_DIRECT"] = "2";
    check(throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "ENGRAM_DIRECT=2 rejected");
    values.erase("INFERNIX_DEEPSEEK_ENGRAM_DIRECT");
    values["INFERNIX_DEEPSEEK_ENGRAM_QD"] = "32";
    values["INFERNIX_DEEPSEEK_ENGRAM_CACHE_MIB"] = "256";
    {
        const auto parsed = runtime::parse_deepseek_v41_environment(engine, fake);
        check(parsed.options.engram_queue_depth == 32 &&
                  parsed.options.engram_hot_bytes.value_or(0) == (256ULL << 20),
              "ENGRAM_QD and ENGRAM_CACHE_MIB parsed");
    }
    values["INFERNIX_DEEPSEEK_ENGRAM_QD"] = "0";
    check(throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "ENGRAM_QD=0 rejected");
    values.erase("INFERNIX_DEEPSEEK_ENGRAM_QD");
    values.erase("INFERNIX_DEEPSEEK_ENGRAM_CACHE_MIB");
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_ENGRAM_SPEC_LAYER") &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_ENGRAM_SPEC_TOPK") &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_ENGRAM_SPEC_QD") &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_ENGRAM_SPEC_FINAL") &&
              !deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_ENGRAM_STATE_FILE"),
          "Engram speculation switchable, state file construction-only");
    check(base.options.toggles.engram_spec_layer == 0 && base.options.toggles.engram_spec_topk == 3 &&
              !base.options.toggles.engram_spec_all && base.options.engram_state_file.empty() &&
              base.options.toggles.engram_spec_qd == 4 && !base.options.toggles.engram_spec_final &&
              base.options.toggles.engram_hedge_us == 0 && base.options.engram_trace_file.empty() &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_ENGRAM_HEDGE_US") &&
              !base.options.toggles.engram_project_early && !base.options.toggles.engram_spec_gate &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_ENGRAM_SPEC_GATE") &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_ENGRAM_PROJECT_EARLY"),
          "Engram speculation off by default");
    check(!base.options.toggles.attention_graph && !base.options.toggles.index_score_int &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_ATTENTION_GRAPH") &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_INDEX_SCORE_INT") &&
              !base.options.toggles.routed_grouped &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_ROUTED_GROUPED") &&
              !base.options.toggles.prefill_columns_batched &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_PREFILL_COLUMNS_BATCHED") &&
              !base.options.toggles.hc_tail_parallel &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_HC_TAIL_PARALLEL") &&
              !base.options.toggles.head_gemv_v2 &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_HEAD_GEMV_V2") &&
              !base.options.toggles.prefill_engram_batched &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_PREFILL_ENGRAM_BATCHED") &&
              !base.options.toggles.prefill_compressor_batched &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_PREFILL_COMPRESSOR_BATCHED") &&
              !base.options.toggles.prefill_direct_columns &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_PREFILL_DIRECT_COLUMNS") &&
              !base.options.toggles.prefill_indexer_batched &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_PREFILL_INDEXER_BATCHED") &&
              !base.options.toggles.prefill_attention_tiled &&
              deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_PREFILL_ATTENTION_TILED"),
          "attention graph, integer index scores, grouped routes off by default, switchable");
    values["INFERNIX_DEEPSEEK_ENGRAM_SPEC_LAYER"] = "36";
    values["INFERNIX_DEEPSEEK_ENGRAM_SPEC_TOPK"]  = "2";
    values["INFERNIX_DEEPSEEK_ENGRAM_SPEC_ALL"]   = "1";
    values["INFERNIX_DEEPSEEK_ENGRAM_STATE_FILE"] = "engram.state";
    values["INFERNIX_DEEPSEEK_ENGRAM_SPEC_QD"]    = "0";
    values["INFERNIX_DEEPSEEK_ENGRAM_SPEC_FINAL"] = "1";
    values["INFERNIX_DEEPSEEK_ENGRAM_HEDGE_US"]   = "3000";
    values["INFERNIX_DEEPSEEK_ENGRAM_PROJECT_EARLY"] = "1";
    values["INFERNIX_DEEPSEEK_ENGRAM_SPEC_GATE"]      = "1";
    values["INFERNIX_DEEPSEEK_ENGRAM_TRACE"]      = "F:/trace.csv";
    {
        const auto parsed = runtime::parse_deepseek_v41_environment(engine, fake);
        check(parsed.options.toggles.engram_spec_layer == 36 &&
                  parsed.options.toggles.engram_spec_topk == 2 &&
                  parsed.options.toggles.engram_spec_all &&
                  parsed.options.engram_state_file == "engram.state" &&
                  parsed.options.toggles.engram_spec_qd == 0 &&
                  parsed.options.toggles.engram_spec_final &&
                  parsed.options.toggles.engram_hedge_us == 3000 &&
                  parsed.options.toggles.engram_project_early &&
                  parsed.options.toggles.engram_spec_gate &&
                  parsed.options.engram_trace_file == "F:/trace.csv",
              "Engram speculation and state file parsed");
    }
    values["INFERNIX_DEEPSEEK_ENGRAM_SPEC_QD"] = "1025";
    check(throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "ENGRAM_SPEC_QD=1025 rejected");
    values["INFERNIX_DEEPSEEK_ENGRAM_SPEC_QD"]   = "0";
    values["INFERNIX_DEEPSEEK_ENGRAM_SPEC_TOPK"] = "0";
    check(throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "ENGRAM_SPEC_TOPK=0 rejected");
    for (const auto* key : {"INFERNIX_DEEPSEEK_ENGRAM_SPEC_LAYER", "INFERNIX_DEEPSEEK_ENGRAM_SPEC_TOPK",
                            "INFERNIX_DEEPSEEK_ENGRAM_SPEC_ALL", "INFERNIX_DEEPSEEK_ENGRAM_STATE_FILE",
                            "INFERNIX_DEEPSEEK_ENGRAM_SPEC_QD", "INFERNIX_DEEPSEEK_ENGRAM_SPEC_FINAL",
                            "INFERNIX_DEEPSEEK_ENGRAM_HEDGE_US", "INFERNIX_DEEPSEEK_ENGRAM_TRACE",
                            "INFERNIX_DEEPSEEK_ENGRAM_PROJECT_EARLY", "INFERNIX_DEEPSEEK_ENGRAM_SPEC_GATE"}) {
        values.erase(key);
    }
    check(!base.options.toggles.verify_cpu_overlap && !base.dspark.batched,
          "batched DSpark rounds and verification overlap default off");
    values["INFERNIX_DEEPSEEK_CPU_MISS_1"] = "host";
    check(runtime::parse_deepseek_v41_environment(engine, fake)
                  .options.segment_cpu_miss.at(1).mode == models::deepseek_v41::CpuMissMode::host,
          "CPU_MISS_1=host parsed");
    values.erase("INFERNIX_DEEPSEEK_CPU_MISS_1");
    values["INFERNIX_DEEPSEEK_DSPARK_BATCHED"] = "1";
    check(throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "DSPARK_BATCHED=1 without a drafter rejected");
    values["INFERNIX_DEEPSEEK_DSPARK_BATCHED"] = "2";
    check(throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "DSPARK_BATCHED=2 rejected");
    values.erase("INFERNIX_DEEPSEEK_DSPARK_BATCHED");
    // Decode-shaped verification (ProgramToggles::verify_lean).
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DSPARK_VERIFY_LEAN") &&
              deepseek_v41_runtime_switchable(
                  "INFERNIX_DEEPSEEK_DSPARK_VERIFY_LEAN_COLUMN_ATTENTION"),
          "DSPARK_VERIFY_LEAN switchable");
    check(!base.options.toggles.verify_lean && !base.options.toggles.verify_lean_column_attention,
          "DSPARK_VERIFY_LEAN defaults to 0");
    values["INFERNIX_DEEPSEEK_DSPARK_VERIFY_LEAN"] = "1";
    {
        const auto lean = runtime::parse_deepseek_v41_environment(engine, fake);
        check(lean.options.toggles.verify_lean && !lean.dspark.batched,
              "DSPARK_VERIFY_LEAN=1 parsed; nothing to verify without a drafter or lookup");
        check(runtime::deepseek_v41_environment_changes(base.keys, lean.keys).construction.empty(),
              "DSPARK_VERIFY_LEAN is a runtime change");
    }
    values["INFERNIX_DEEPSEEK_LOOKUP_DRAFT"] = "1";
    {
        const auto lean = runtime::parse_deepseek_v41_environment(engine, fake);
        check(lean.dspark.batched && lean.dspark.lookup,
              "DSPARK_VERIFY_LEAN=1 implies batched rounds for LOOKUP_DRAFT=1");
    }
    values.erase("INFERNIX_DEEPSEEK_LOOKUP_DRAFT");
    check(deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DSPARK_MAX_DRAFTS") &&
              base.dspark.max_drafts == 0,
          "DSPARK_MAX_DRAFTS switchable, default off");
    values["INFERNIX_DEEPSEEK_DSPARK_MAX_DRAFTS"] = "3";
    check(runtime::parse_deepseek_v41_environment(engine, fake).dspark.max_drafts == 3,
          "DSPARK_MAX_DRAFTS=3 parsed");
    values["INFERNIX_DEEPSEEK_DSPARK_MAX_DRAFTS"] = "6";
    check(throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "DSPARK_MAX_DRAFTS=6 rejected");
    values.erase("INFERNIX_DEEPSEEK_DSPARK_MAX_DRAFTS");
    check(base.dspark.expert_cache_mib == 0 && !base.dspark.profile &&
              !deepseek_v41_runtime_switchable("INFERNIX_DEEPSEEK_DSPARK_EXPERT_CACHE_MIB"),
          "DSPARK_EXPERT_CACHE_MIB / DSPARK_PROFILE default off, construction-only");
    values["INFERNIX_DEEPSEEK_DSPARK_EXPERT_CACHE_MIB"] = "20000";
    check(throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "DSPARK_EXPERT_CACHE_MIB=20000 rejected");
    values["INFERNIX_DEEPSEEK_DSPARK_EXPERT_CACHE_MIB"] = "2048";
    check(base.dspark.enabled ||
              throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "DSPARK_EXPERT_CACHE_MIB without a drafter rejected");
    values.erase("INFERNIX_DEEPSEEK_DSPARK_EXPERT_CACHE_MIB");
    values["INFERNIX_DEEPSEEK_DSPARK_PROFILE"] = "2";
    check(throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "DSPARK_PROFILE=2 rejected");
    values["INFERNIX_DEEPSEEK_DSPARK_PROFILE"] = "1";
    check(runtime::parse_deepseek_v41_environment(engine, fake).dspark.profile,
          "DSPARK_PROFILE=1 parsed");
    values.erase("INFERNIX_DEEPSEEK_DSPARK_PROFILE");
    values["INFERNIX_DEEPSEEK_DSPARK_VERIFY_LEAN"] = "2";
    check(throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "DSPARK_VERIFY_LEAN=2 rejected");
    values.erase("INFERNIX_DEEPSEEK_DSPARK_VERIFY_LEAN");
    check(!base.profile_counters, "PROFILE_COUNTERS defaults to 0");
    check(base.keys.contains("INFERNIX_DEEPSEEK_CPU_WORKERS_1"), "per-segment key recorded");
    check(base.keys.contains("INFERNIX_DEEPSEEK_EXCLUSIVE_TIERS"), "construction key recorded");
    values["INFERNIX_DEEPSEEK_CHECK_LAYER_FINITE"] = "0";
    values["INFERNIX_DEEPSEEK_CPU_WORKERS_0"]      = "3";
    values["INFERNIX_DEEPSEEK_PROFILE_COUNTERS"]   = "1";
    const auto changed = runtime::parse_deepseek_v41_environment(engine, fake);
    check(!changed.options.check_layer_finite, "CHECK_LAYER_FINITE=0 parsed");
    check(changed.options.segment_cpu_miss.at(0).workers == 3, "CPU_WORKERS_0 parsed");
    check(changed.profile_counters, "PROFILE_COUNTERS=1 parsed");
    auto changes = runtime::deepseek_v41_environment_changes(base.keys, changed.keys);
    check(changes.construction.empty() && changes.runtime.size() == 3, "runtime-only changes");
    values["INFERNIX_DEEPSEEK_EXCLUSIVE_TIERS"] = "1";
    changes = runtime::deepseek_v41_environment_changes(
        base.keys, runtime::parse_deepseek_v41_environment(engine, fake).keys);
    check(changes.construction == std::vector<std::string>{"INFERNIX_DEEPSEEK_EXCLUSIVE_TIERS"},
          "construction change detected");
    values["INFERNIX_DEEPSEEK_PROFILE_COUNTERS"] = "2";
    check(throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "PROFILE_COUNTERS=2 rejected");
    values.erase("INFERNIX_DEEPSEEK_PROFILE_COUNTERS");
    values["INFERNIX_DEEPSEEK_CPU_WORKERS_0"] = "0";
    check(throws([&] { (void)runtime::parse_deepseek_v41_environment(engine, fake); }),
          "CPU_WORKERS_0=0 rejected");
    check(runtime::describe_deepseek_v41_runtime_environment(changed.keys).find("CPU_WORKERS_0=3") !=
              std::string::npos,
          "runtime description");

    const std::string scratch = "INFERNIX_DEEPSEEK_SELF_TEST_SCRATCH";
    runtime::set_deepseek_v41_process_environment(scratch, std::string("abc"));
    check(getenv_string(scratch) == std::optional<std::string>("abc"), "environment set");
    runtime::set_deepseek_v41_process_environment(scratch, std::nullopt);
    check(!getenv_string(scratch), "environment removal");

    check(runtime::deepseek_v41_key_bitmap({0, 5, 6}) == "16", "bitmap layout");
    check(runtime::deepseek_v41_key_bitmap({}) == "-", "empty bitmap");
    check(runtime::deepseek_v41_key_set_hash({3, 1, 2}) == runtime::deepseek_v41_key_set_hash({1, 2, 3}),
          "set hash is order independent");
    native::ExpertTierUsage tier;
    tier.resident_keys = {9, 4, 7, 1};
    tier.device.push_back(native::ExpertClassCache::ClassUsage{100});
    tier.device.back().ready = 2;
    const auto [gpu, host]   = runtime::deepseek_v41_tier_keys(tier);
    check(gpu == std::vector<std::uint32_t>{9, 4} && host == std::vector<std::uint32_t>{7, 1},
          "tier split");
    check(hex(ids_hash(std::vector<TokenId>{})) == "cbf29ce484222325", "FNV offset basis");
    check(ids_hash(std::vector<TokenId>{1, 2}) == ids_hash(std::vector<TokenId>{2}, ids_hash(std::vector<TokenId>{1})),
          "hash chaining");

    // End-to-end dry run of a two-variant ABBA plan, then with an injected divergence.
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("infernix-resident-self-test-" + std::to_string(Clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(directory);
    const auto conversation = directory / "conversation.json";
    const auto variants     = directory / "variants.json";
    {
        std::ofstream(conversation)
            << Json{{"turns",
                     {{{"name", "gate"},
                       {"prompt_ids", {0, 671, 6102, 294, 8760, 344}},
                       {"max_tokens", 4},
                       {"measure", false},
                       {"expect_ids", {11111, 16, 660, 270}}},
                      {{"name", "first"}, {"prompt_ids", {0, 5, 6, 7}}, {"max_tokens", 6}},
                      {{"name", "second"},
                       {"prompt_ids", {9, 10}},
                       {"max_tokens", 5},
                       {"append_previous", true},
                       {"close_previous_with", 1}}}}}
                   .dump();
        std::ofstream(variants)
            << Json{{"kind", variants_kind},
                    {"variants",
                     {{{"name", "base"}, {"overrides", Json::object()}},
                      {{"name", "nofinite"},
                       {"overrides", {{"INFERNIX_DEEPSEEK_CHECK_LAYER_FINITE", "0"}}}}}},
                    {"order", {"base", "nofinite", "nofinite", "base"}},
                    {"warmup", {{"turn", "first"}, {"max_tokens", 2}}}}
                   .dump();
    }
    for (const auto& diverge : {std::string(), std::string("nofinite")}) {
        Options options;
        options.engine.devices         = {0, 1};
        options.engine.max_context     = 0;
        options.conversation           = conversation;
        options.variants               = variants;
        options.dry_run                = true;
        options.token_timeline         = true;
        options.dry_run_diverge        = diverge;
        const auto turns               = load_turns(options);
        const auto plan                = load_plan(options, turns);
        check(plan.passes.size() == 5 && plan.passes[0].kind == "prime", "prime + ABBA passes");
        check(options.engine.max_context == 4 + 6 + 1 + 2 + 5, "context sizing with close token");
        FakeRunner runner(options.engine, diverge);
        std::vector<Json> records;
        const auto code = run_benchmark(runner, options, turns, plan,
                                        [&](const Json& record) { records.push_back(record); });
        check(code == (diverge.empty() ? 0 : 3), diverge.empty() ? "clean gate" : "divergence gate");
        std::size_t turns_seen = 0, warmups = 0;
        for (const auto& record : records) {
            if (record.at("event") != "turn") { continue; }
            ++turns_seen;
            warmups += record.at("warmup").get<bool>();
            if (record.at("name") == "second" && record.at("pass") != 0) {
                check(record.at("reused_tokens") == record.at("prompt_tokens").get<int>() - 1,
                      "measured pass reuses the primed prefix");
            }
            if (record.at("name") == "gate") { check(record.at("expect_match") == true, "gate IDs"); }
        }
        check(turns_seen == 5 * 3 + 4 && warmups == 4, "turn count");
        check(!getenv_string("INFERNIX_DEEPSEEK_CHECK_LAYER_FINITE"), "environment restored");
    }
    // A construction-only override is rejected before any model work.
    {
        std::ofstream(variants) << Json{{"kind", variants_kind},
                                        {"variants",
                                         {{{"name", "bad"},
                                           {"overrides", {{"INFERNIX_DEEPSEEK_EXCLUSIVE_TIERS", "1"}}}}}}}
                                       .dump();
        Options options;
        options.engine.devices = {0, 1};
        options.engine.max_context = 0;
        options.conversation   = conversation;
        options.variants       = variants;
        const auto turns       = load_turns(options);
        check(throws([&] { (void)load_plan(options, turns); }), "construction override rejected");
    }
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
    std::cout << Json{{"event", "self_test"}, {"failures", failures}}.dump() << '\n';
    return failures ? 1 : 0;
}

void help() {
    std::cout
        << R"(Resident two-GPU public Engine decode benchmark (--help/--list/--validate-only/--dry-run/--self-test are CPU-only).
Usage: infernix_deepseek_v41_resident_decode_profile [ARTIFACT]
  --fixture=phase4-prompts-20261026.json | --conversation=conversation.json
  [--variants=variants.json] [--token-timeline] [--reference-ids=IDS.json] [--ids-out=IDS.json]
  [--devices=0,1] [--layer-split=24] [--max-tokens=8] [--repeats=2] [--context-cache-mib=N]
  [--max-context=N] [--prefill-chunk=N] [--chat-template=ISTA_TEMPLATE]
  [--spec=dspark --draft-model=DRAFTER.gguf --draft-tokens=5]
  [--output=RESULTS.jsonl] [--list | --validate-only | --dry-run [--dry-run-diverge=VARIANT] | --self-test]
ARTIFACT is required only for a GPU run. --list prints turn and pass plans (token upper
bounds), --validate-only one summary; both return before Engine construction and CUDA.
--dry-run executes the full pass/reload/gate logic against a CPU fake that prints the same
stderr formats with fabricated timings (for parser tests); --self-test runs unit checks.
Conversation: {"turns":[{"name":"gate","prompt_ids":[0,671,6102,294,8760,344],"max_tokens":4,
 "measure":false,"expect_ids":[11111,16,660,270]},{"name":"t1","prompt_ids":[0,...],"max_tokens":128},
 {"name":"t2","prompt_ids":[128803,...],"append_previous":true,"close_previous_with":1,"max_tokens":128}]}.
An array of full prompt ID arrays is also accepted. No template/BOS is inserted.
append_previous concatenates the previous turn's prompt and the CANONICAL pass's generated IDs
(close_previous_with is appended unless they already end with it), then the supplied IDs, so
every pass sees identical inputs. Output budget: 1..4096 tokens per turn.
DSpark loads the public backend once; use runtime variant overrides
INFERNIX_DEEPSEEK_DSPARK_ACTIVE="0" for baseline and "1" for candidate, with
archived_gate_each_pass=true. The draft ceiling is 1..5 tokens.
Variants (in-process A/B, one fill): {"kind":"deepseek-v41-variants-v1",
 "variants":[{"name":"base","overrides":{}},{"name":"x","overrides":{"INFERNIX_DEEPSEEK_KEY":"v"}}],
 "order":["base","x","x","base"],"prime":"base","prefix_cache":"keep","archived_gate_each_pass":true,
 "warmup":{"turn":"t1","max_tokens":16}}. Only runtime-switchable keys are accepted
(runtime::deepseek_v41_runtime_switchable); values are validated by the real option parser.
Each pass: apply overrides (others restored to startup values), reload through
Engine::reset_memory_peaks (INFERNIX_DEEPSEEK_RUNTIME_RELOAD protocol), optionally rerun the
archived bitwise logit gate and clear the prefix cache, optional warm-up turn, then all turns.
The first pass (prime) defines canonical outputs; later passes must reproduce them exactly
(expect_ids and --reference-ids also gate). Exit 3 on any ID mismatch.
Set INFERNIX_DEEPSEEK_PROFILE=1 (startup); INFERNIX_DEEPSEEK_PROFILE_COUNTERS=1 keeps counter
snapshots in passes that set PROFILE=0. The owner sets INFERNIX_NUMERICS_SMS=70.
Run only under the main GPU/disk/lock guard. stderr carries resident_decode_boundary markers
(pass_begin/turn_begin/turn_end/pass_end), deepseek_runtime_reload lines, cumulative
deepseek_profile snapshots (phase=initial/reload/prefill/finish) and residency fingerprints.
Per-turn decode deltas are finish minus prefill snapshots of the same turn. Decode tok/s uses
N-1 committed token intervals / generation_wall_seconds. Parse with
ds-claude-notes/bench/parse_bench.py.
)";
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        help();
        return 77;
    }
    for (int index = 1; index < argc; ++index) {
        if (std::string_view(argv[index]) == "--help") {
            help();
            return 0;
        }
    }
    try {
        auto options = parse_options(argc, argv);
        if (options.self_test) { return self_test(); }
        const auto turns = load_turns(options);
        const auto plan  = load_plan(options, turns);
        if (options.list || options.validate_only) {
            if (options.list) {
                std::uint64_t previous = 0;
                for (std::size_t index = 0; index < turns.size(); ++index) {
                    const auto& turn = turns[index];
                    const auto prompt =
                        turn.prompt_ids.size() +
                        (turn.append_previous ? previous + (turn.close_previous ? 1 : 0) : 0);
                    previous = prompt + turn.max_tokens;
                    std::cout << Json{{"event", "turn_plan"},
                                      {"turn", index},
                                      {"name", turn.name},
                                      {"input_token_count", turn.prompt_ids.size()},
                                      {"prompt_tokens_upper_bound", prompt},
                                      {"append_previous", turn.append_previous},
                                      {"measure", turn.measure},
                                      {"max_tokens", turn.max_tokens}}
                                     .dump()
                              << '\n';
                }
                for (const auto& pass : plan_json(plan, turns)) {
                    std::cout << Json{{"event", "pass_plan"}, {"plan", pass}}.dump() << '\n';
                }
            }
            std::cout << Json{{"event", options.list ? "listed" : "validated"},
                              {"turns", turns.size()},
                              {"passes", plan.passes.size()},
                              {"max_context", options.engine.max_context},
                              {"initializations", 0},
                              {"artifact_opened", false},
                              {"cuda_used", false}}
                             .dump()
                      << '\n';
            return 0;
        }
        std::ofstream file;
        if (!options.output.empty()) {
            if (std::filesystem::exists(options.output)) {
                throw std::invalid_argument("refusing to overwrite existing --output");
            }
            file.open(options.output, std::ios::binary);
            if (!file) { throw std::runtime_error("cannot create --output"); }
            file.exceptions(std::ios::badbit | std::ios::failbit);
        }
        const auto emit = [&](const Json& record) {
            const auto text = record.dump();
            std::cout << text << '\n' << std::flush;
            if (file.is_open()) { file << text << '\n' << std::flush; }
        };
        runtime::set_deepseek_v41_process_environment(runtime::deepseek_v41_reload_token_key, {});
        if (options.dry_run) {
            boundary({{"event", "initialization_begin"}, {"dry_run", true}});
            FakeRunner runner(options.engine, options.dry_run_diverge);
            boundary({{"event", "initialization_end"}, {"dry_run", true}});
            emit({{"event", "engine_ready"},
                  {"initializations", 0},
                  {"dry_run", true},
                  {"load_wall_seconds", 0.0},
                  {"devices", options.engine.devices},
                  {"layer_split", *options.engine.layer_split},
                  {"max_context", options.engine.max_context},
                  {"prefix_cache", true},
                  {"passes", plan_json(plan, turns)},
                  {"runtime", runner.snapshot()}});
            return run_benchmark(runner, options, turns, plan, emit);
        }
        require_resident_profile(plan);
        boundary({{"event", "initialization_begin"}});
        const auto started = Clock::now();
        Engine engine(options.engine);
        const auto load_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        boundary({{"event", "initialization_end"}});
        EngineRunner runner(engine);
        emit({{"event", "engine_ready"},
              {"initializations", 1},
              {"load_wall_seconds", load_seconds},
              {"devices", options.engine.devices},
              {"layer_split", *options.engine.layer_split},
              {"max_context", options.engine.max_context},
              {"prefix_cache", true},
              {"passes", plan_json(plan, turns)},
              {"resident_counters_source", "stderr:deepseek_profile cumulative=1"},
              {"runtime", runner.snapshot()}});
        return run_benchmark(runner, options, turns, plan, emit);
    } catch (const std::exception& error) {
        std::cerr << "resident_decode_profile FAIL: " << error.what() << '\n';
        return 1;
    }
}

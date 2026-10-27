#include "infernix/engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace infernix;
using Json  = nlohmann::json;
using Clock = std::chrono::steady_clock;

struct Turn {
    std::string name;
    std::vector<TokenId> prompt_ids;
    std::uint32_t max_tokens = 8;
    bool append_previous     = false;
};

struct Options {
    EngineOptions engine;
    std::filesystem::path fixture;
    std::filesystem::path conversation;
    std::filesystem::path output;
    std::uint32_t max_tokens = 8;
    std::uint32_t repeats    = 2;
    bool validate_only       = false;
    bool list                = false;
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

std::vector<TokenId> token_ids(const Json& value) {
    if (!value.is_array() || value.empty()) {
        throw std::invalid_argument("prompt IDs must be a nonempty integer array");
    }
    std::vector<TokenId> result;
    result.reserve(value.size());
    for (const auto& item : value) {
        if (!item.is_number_integer() || item < 0 || item > (std::numeric_limits<TokenId>::max)()) {
            throw std::invalid_argument("prompt ID outside the nonnegative TokenId domain");
        }
        result.push_back(item.get<TokenId>());
    }
    return result;
}

Options parse_options(int argc, char** argv) {
    Options options;
    int first_argument = 1;
    if (!std::string_view(argv[1]).starts_with("--")) {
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
        } else if (value.empty()) {
            throw std::invalid_argument("expected --option=value: " + std::string(flag));
        } else if (key == "--fixture") {
            options.fixture = std::string(value);
        } else if (key == "--conversation") {
            options.conversation = std::string(value);
        } else if (key == "--expert-state-file") {
            options.engine.expert_state_path = std::string(value);
        } else if (key == "--ram-reserve-mib") {
            options.engine.ram_headroom_bytes = std::uint64_t(positive(value)) << 20;
        } else if (key == "--output") {
            options.output = std::string(value);
        } else if (key == "--max-tokens") {
            options.max_tokens = positive(value);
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
    if (options.fixture.empty() == options.conversation.empty()) {
        throw std::invalid_argument("supply exactly one of --fixture or --conversation");
    }
    if (!options.list && !options.validate_only && options.engine.artifact_path.empty()) {
        throw std::invalid_argument("GPU profiling requires an explicit ARTIFACT");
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
        for (const auto& workload : {std::pair{"short", short_ids}, std::pair{"4096", long_ids}}) {
            for (std::uint32_t repeat = 0; repeat < options.repeats; ++repeat) {
                turns.push_back({std::string(workload.first) + "-" + std::to_string(repeat),
                                 workload.second, options.max_tokens, false});
            }
        }
    } else {
        const auto document = read_json(options.conversation);
        const auto& records = document.is_array() ? document : document.at("turns");
        if (!records.is_array() || records.empty()) {
            throw std::invalid_argument("conversation requires a nonempty turns array");
        }
        for (const auto& record : records) {
            Turn turn;
            turn.name       = "turn-" + std::to_string(turns.size());
            turn.max_tokens = options.max_tokens;
            if (record.is_array()) {
                turn.prompt_ids = token_ids(record);
            } else {
                turn.prompt_ids      = token_ids(record.at("prompt_ids"));
                turn.name            = record.value("name", turn.name);
                turn.append_previous = record.value("append_previous", false);
                if (record.contains("max_tokens")) {
                    const auto& count = record.at("max_tokens");
                    if (!count.is_number_integer() || count <= 0 ||
                        count > (std::numeric_limits<std::uint32_t>::max)()) {
                        throw std::invalid_argument("invalid turn max_tokens");
                    }
                    turn.max_tokens = count.get<std::uint32_t>();
                }
            }
            if (turn.append_previous && turns.empty()) {
                throw std::invalid_argument("first turn cannot append previous history");
            }
            turns.push_back(std::move(turn));
        }
    }
    std::uint64_t previous = 0;
    std::uint64_t required = 2;
    for (const auto& turn : turns) {
        if (turn.max_tokens > 16) {
            throw std::invalid_argument("resident profile output budget must be 1..16 tokens");
        }
        const auto prompt = turn.prompt_ids.size() + (turn.append_previous ? previous : 0);
        previous          = prompt + turn.max_tokens;
        required          = (std::max)(required, previous);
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

Json snapshot(const Engine& engine) {
    const auto stats  = engine.runtime_stats();
    const auto memory = engine.memory_summary();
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

void boundary(std::string_view event, std::optional<std::size_t> turn = {}) {
    Json record{{"event", event}};
    if (turn) { record["turn"] = *turn; }
    std::cout.flush();
    std::cerr << "resident_decode_boundary " << record.dump() << '\n' << std::flush;
}

Json rate(std::uint64_t tokens, double seconds) {
    return seconds > 0 && tokens ? Json(static_cast<double>(tokens) / seconds) : Json(nullptr);
}

void require_resident_profile() {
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
}

void help() {
    std::cout
        << R"(Resident two-GPU public Engine decode profile (--help/--list/--validate-only are CPU-only).
Usage: infernix_deepseek_v41_resident_decode_profile [ARTIFACT]
  --fixture=phase4-prompts-20261026.json | --conversation=conversation.json
  [--devices=0,1] [--layer-split=24] [--max-tokens=8] [--repeats=2]
  [--max-context=N] [--prefill-chunk=N] [--chat-template=ISTA_TEMPLATE]
  [--output=RESULTS.jsonl] [--list | --validate-only]
ARTIFACT is required only for a GPU run. --list validates the fixture and prints
turn plans plus upper-bound context sizing; --validate-only prints one summary.
Both modes return before Engine construction, profile/environment checks, CUDA
or artifact access, and write only to stdout. No guard/lock is acquired here.
Fixture keys: short_english_ids and prose_4k_ids (exactly 4096 IDs).
Conversation: {"turns":[{"name":"first","prompt_ids":[0,123],"max_tokens":8},
 {"name":"next","prompt_ids":[456],"append_previous":true}]}.
An array of full prompt ID arrays is also accepted. No template/BOS is inserted.
append_previous concatenates the prior prompt and its actual generated IDs, then
supplied IDs; include all desired chat delimiters in those IDs yourself.
One Engine/initial resident fill and prefix cache live across every turn.
RAM/VRAM automatic budgets and the native 16 GiB reserve are not overridden.
Set INFERNIX_DEEPSEEK_PROFILE=1; the owner sets INFERNIX_NUMERICS_SMS=70.
Run only under the main GPU/disk/lock guard with a wall limit below 20 minutes.
Capture stderr: deepseek_initial_fill, cumulative deepseek_profile/engram and
deepseek_expert_tier/class records are bracketed by resident_decode_boundary
markers. Difference successive
turn-end records (subtract initial fill bytes for the first turn). Scopes overlap;
do not add them as a disjoint timing partition. First-turn cumulative timing
scopes can include initial fill; use later-turn deltas for steady-state costs.
Expert source read bytes are not
physical SSD bytes; measure physical disk traffic in the main guard.
Public expert/cache details unavailable through Engine are reported as null.
Decode tok/s uses N-1 committed token intervals / generation_wall_seconds,
not N / request wall time. Mixed fixture repetitions are attribution, not a
representative multi-turn conversation benchmark. Summary reports weighted
second-half decode rate; partial/failed runs have no successful summary.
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
        auto options     = parse_options(argc, argv);
        const auto turns = load_turns(options);
        if (options.list || options.validate_only) {
            if (options.list) {
                std::uint64_t previous = 0;
                for (std::size_t index = 0; index < turns.size(); ++index) {
                    const auto& turn = turns[index];
                    const auto prompt =
                        turn.prompt_ids.size() + (turn.append_previous ? previous : 0);
                    previous = prompt + turn.max_tokens;
                    std::cout << Json{{"event", "turn_plan"},
                                      {"turn", index},
                                      {"name", turn.name},
                                      {"input_token_count", turn.prompt_ids.size()},
                                      {"prompt_tokens_upper_bound", prompt},
                                      {"append_previous", turn.append_previous},
                                      {"max_tokens", turn.max_tokens}}
                                     .dump()
                              << '\n';
                }
            }
            std::cout << Json{{"event", options.list ? "listed" : "validated"},
                              {"turns", turns.size()},
                              {"max_context", options.engine.max_context},
                              {"initializations", 0},
                              {"artifact_opened", false},
                              {"cuda_used", false}}
                             .dump()
                      << '\n';
            return 0;
        }
        require_resident_profile();
        std::ofstream file;
        if (!options.output.empty()) {
            if (std::filesystem::exists(options.output)) {
                throw std::invalid_argument("refusing to overwrite existing --output");
            }
            file.open(options.output, std::ios::binary);
            if (!file) { throw std::runtime_error("cannot create --output"); }
            file.exceptions(std::ios::badbit | std::ios::failbit);
        }
        auto& output    = file.is_open() ? static_cast<std::ostream&>(file) : std::cout;
        const auto emit = [&](const Json& record) {
            output << record.dump() << '\n' << std::flush;
        };
        boundary("initialization_begin");
        const auto started = Clock::now();
        Engine engine(options.engine);
        const auto load_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        boundary("initialization_end");
        emit({{"event", "engine_ready"},
              {"initializations", 1},
              {"load_wall_seconds", load_seconds},
              {"devices", options.engine.devices},
              {"layer_split", *options.engine.layer_split},
              {"max_context", options.engine.max_context},
              {"prefix_cache", true},
              {"resident_counters_source", "stderr:deepseek_profile cumulative=1"},
              {"runtime", snapshot(engine)}});
        std::vector<TokenId> history;
        std::uint64_t second_half_tokens = 0;
        double second_half_seconds       = 0;
        for (std::size_t index = 0; index < turns.size(); ++index) {
            const auto& turn = turns[index];
            auto prompt      = turn.append_previous ? history : std::vector<TokenId>{};
            prompt.insert(prompt.end(), turn.prompt_ids.begin(), turn.prompt_ids.end());
            RequestOptions request;
            request.execution.requested_output_tokens    = turn.max_tokens;
            request.execution.sampling.temperature       = 0;
            request.execution.sampling.top_k             = 1;
            request.execution.sampling.top_p             = 1;
            request.execution.sampling.min_p             = 0;
            request.execution.sampling.presence_penalty  = 0;
            request.execution.sampling.frequency_penalty = 0;
            request.execution.sampling.seed              = 0;
            request.execution.allow_prefix_reuse         = true;
            const auto before                            = snapshot(engine);
            boundary("turn_begin", index);
            emit({{"event", "turn_begin"},
                  {"turn", index},
                  {"name", turn.name},
                  {"prompt_tokens", prompt.size()},
                  {"runtime_before", before}});
            const auto turn_started = Clock::now();
            auto prepared           = engine.prepare_tokens(prompt, true);
            GenerationObservationOptions observation;
            observation.phase_timings = true;
            auto handle = engine.submit(std::move(prepared), request, OutputConsumerMode::Aggregate,
                                        observation);
            const auto result = handle.wait();
            const auto wall_seconds =
                std::chrono::duration<double>(Clock::now() - turn_started).count();
            boundary("turn_end", index);
            if (result.generated_token_ids.empty() || result.finish_reason == FinishReason::None) {
                throw std::runtime_error("Engine turn did not commit a completed output");
            }
            const auto after   = snapshot(engine);
            const auto decoded = result.generated_token_ids.size() - 1;
            Json record{{"event", "turn"},
                        {"turn", index},
                        {"name", turn.name},
                        {"engine_request_id", result.engine_request_id},
                        {"prompt_tokens", result.prompt.prompt_tokens},
                        {"reused_tokens", result.reused_prompt_tokens},
                        {"computed_prefill_tokens", result.computed_prefill_tokens},
                        {"committed_tokens", result.generated_token_ids.size()},
                        {"decode_token_intervals", decoded},
                        {"prefill_wall_seconds", result.timings.prompt_wall_seconds},
                        {"decode_wall_seconds", result.timings.generation_wall_seconds},
                        {"prefill_compute_seconds", result.timings.prefill_seconds},
                        {"decode_compute_seconds", result.timings.decode_seconds},
                        {"request_wall_seconds", wall_seconds},
                        {"tok_per_second", rate(decoded, result.timings.generation_wall_seconds)},
                        {"generated_ids", result.generated_token_ids},
                        {"finish_reason", static_cast<unsigned>(result.finish_reason)},
                        {"runtime_before", before},
                        {"runtime_after", after},
                        {"expert_cache", nullptr},
                        {"ssd_bytes_per_token", nullptr}};
            if (result.expert_cache) {
                record["expert_cache"] = {{"routed", result.expert_cache->routed},
                                          {"hits", result.expert_cache->hits}};
            }
            emit(record);
            if (index >= turns.size() / 2) {
                second_half_tokens += decoded;
                second_half_seconds += result.timings.generation_wall_seconds;
            }
            history = std::move(prompt);
            history.insert(history.end(), result.generated_token_ids.begin(),
                           result.generated_token_ids.end());
        }
        emit({{"event", "summary"},
              {"completed_turns", turns.size()},
              {"initializations", 1},
              {"workload",
               options.conversation.empty() ? "mixed_fixture_attribution" : "conversation"},
              {"second_half_begin", turns.size() / 2},
              {"second_half_decode_token_intervals", second_half_tokens},
              {"second_half_decode_seconds", second_half_seconds},
              {"second_half_tok_per_second", rate(second_half_tokens, second_half_seconds)}});
        boundary("complete");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "resident_decode_profile FAIL: " << error.what() << '\n';
        return 1;
    }
}

#include "models/deepseek_v41/program.h"
#include "models/deepseek_v41/expert_tier_profile.h"
#include "forward_boundary_oracle.h"
#include "models/qwen4_exp/program/expert_cache/expert_state.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <type_traits>

using namespace infernix;
using namespace infernix::models::deepseek_v41;
namespace expert_state_io = infernix::models::qwen4_exp::expert_cache;

static_assert(!std::is_copy_constructible_v<Model>);
static_assert(!std::is_move_constructible_v<Model>);

int main(int argc, char** argv) {
    if (argc < 3) { return 77; }
    try {
        const auto* ordinal = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        std::vector<int> ordinals{ordinal ? std::stoi(ordinal) : 0};
        std::uint32_t split = 0;
        for (int index = 4; index < argc; ++index) {
            const std::string_view argument(argv[index]);
            if (argument.starts_with("--devices=")) {
                ordinals.clear();
                std::stringstream list(std::string(argument.substr(10)));
                std::string value;
                while (std::getline(list, value, ',')) { ordinals.push_back(std::stoi(value)); }
            }
            if (argument.starts_with("--layer-split=")) {
                split = static_cast<std::uint32_t>(std::stoul(std::string(argument.substr(14))));
            }
        }
        if ((ordinals.size() == 1 && split != 0) || ordinals.empty() || ordinals.size() > 2 ||
            (ordinals.size() == 2 && (split == 0 || split >= 40 || ordinals[0] == ordinals[1]))) {
            throw std::invalid_argument(
                "expected one GPU or two distinct GPUs with split in [1,39]");
        }
        std::vector<std::unique_ptr<DeviceContext>> owned_devices;
        std::vector<DeviceContext*> devices;
        std::vector<std::uint32_t> ends;
        for (std::size_t index = 0; index < ordinals.size(); ++index) {
            owned_devices.push_back(std::make_unique<DeviceContext>(ordinals[index]));
            devices.push_back(owned_devices.back().get());
            ends.push_back(index + 1 == ordinals.size() ? 40 : split);
        }
        auto& device       = *devices.front();
        const auto started = std::chrono::steady_clock::now();
        Model model(argv[1], devices, ends);
        std::printf(
            "model_loaded device=%d bytes=%llu seconds=%.3f\n", device.device,
            static_cast<unsigned long long>(model.stats().device_capacity_bytes),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        std::fflush(stdout);
        std::vector<std::int32_t> prompt;
        std::stringstream input(argv[2]);
        std::string word;
        while (std::getline(input, word, ',')) { prompt.push_back(std::stoi(word)); }
        const int generated = argc >= 4 ? std::stoi(argv[3]) : 1;
        if (generated < 1 || generated > 64 || prompt.empty()) {
            throw std::invalid_argument("invalid prompt/generation extent");
        }
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint64_t> hashes;
        const bool audit_enabled =
            std::any_of(argv + std::min(argc, 4), argv + argc, [](const char* argument) {
                return std::string_view(argument) == "--audit-boundaries";
            });
        std::ofstream trace_output, logits_output;
        bool quiet_layers = false, prefix_replay = false;
        ProgramOptions execution_options;
        // WP3 in-process A/B: --toggles=LIST sets the first pass, --toggle-ab=LIST the second.
        std::optional<ProgramToggles> toggle_ab;
        const auto parse_toggles = [](std::string_view list) {
            ProgramToggles toggles;
            std::stringstream names{std::string(list)};
            std::string name;
            while (std::getline(names, name, ',')) {
                const bool all = name == "all";
                bool known     = all || name == "none";
                const auto set = [&](const char* key, bool& field) {
                    if (all || name == key) {
                        field = true;
                        known = true;
                    }
                };
                set("event_profile", toggles.event_profile);
                set("step_profile", toggles.step_profile);
                set("device_finite_check", toggles.device_finite_check);
                set("async_routing", toggles.async_routing);
                set("cpu_lane_io", toggles.cpu_lane_io);
                set("cpu_lane_overlap", toggles.cpu_lane_overlap);
                set("prefill_local_moe", toggles.prefill_local_moe);
                if (!known) { throw std::invalid_argument("unknown toggle: " + name); }
            }
            return toggles;
        };
        for (int index = 4; index < argc; ++index) {
            const std::string_view argument(argv[index]);
            if (argument.starts_with("--toggles=")) {
                execution_options.toggles = parse_toggles(argument.substr(10));
            }
            if (argument.starts_with("--toggle-ab=")) { toggle_ab = parse_toggles(argument.substr(12)); }
        }
        std::vector<std::uint64_t> segment_upload_bytes;
        std::vector<double> segment_upload_seconds;
        std::filesystem::path expert_state_path;
        bool expert_initialize           = false;
        bool expert_checkpoint_per_step  = false;
        std::uint64_t initial_read_bytes = 0;
        const bool replay_enabled        = argc >= 5 && std::string_view(argv[4]) == "--replay";
        if (replay_enabled && audit_enabled) {
            throw std::invalid_argument("boundary audit and chunk replay must run separately");
        }
        for (int index = 4; index < argc; ++index) {
            const std::string_view argument(argv[index]);
            const auto bytes_option = [&](std::string_view value) {
                std::size_t consumed = 0;
                const auto mib       = std::stoull(std::string(value), &consumed);
                if (consumed != value.size() || value.empty() || value.front() == '-' ||
                    mib > std::numeric_limits<std::uint64_t>::max() / (1ULL << 20)) {
                    throw std::invalid_argument("invalid expert cache MiB budget");
                }
                return std::uint64_t(mib * (1ULL << 20));
            };
            if (argument.starts_with("--expert-device-mib=")) {
                execution_options.experts.device_bytes = bytes_option(argument.substr(20));
            }
            if (argument.starts_with("--expert-host-mib=")) {
                execution_options.experts.host_bytes = bytes_option(argument.substr(18));
            }
            if (argument == "--expert-host-auto") { execution_options.experts.host_auto = true; }
            if (argument == "--expert-initialize") { expert_initialize = true; }
            if (argument == "--expert-fast") { execution_options.fast_experts = true; }
            if (argument == "--dense-fast") { execution_options.fast_dense = true; }
            if (argument == "--cpu-fast-blocks") { execution_options.cpu_miss.fast_blocks = true; }
            if (argument == "--expert-device-auto") {
                execution_options.experts.device_auto = true;
            }
            if (argument == "--expert-prefetch") { execution_options.experts.prefetch = true; }
            if (argument.starts_with("--engram-hot-mib=")) {
                execution_options.engram_hot_bytes = bytes_option(argument.substr(17));
            }
            if (argument.starts_with("--prefill-moe-device=")) {
                execution_options.prefill_moe_device = std::stoi(std::string(argument.substr(21)));
            }
            if (argument.starts_with("--cpu-miss=")) {
                const auto mode = argument.substr(std::string_view("--cpu-miss=").size());
                if (mode == "off") {
                    execution_options.cpu_miss.mode = CpuMissMode::disabled;
                } else if (mode == "auto") {
                    execution_options.cpu_miss.mode = CpuMissMode::automatic;
                } else if (mode == "cpu") {
                    execution_options.cpu_miss.mode = CpuMissMode::cpu;
                } else if (mode == "upload") {
                    execution_options.cpu_miss.mode = CpuMissMode::upload;
                } else {
                    throw std::invalid_argument("invalid CPU miss mode");
                }
            }
            if (argument.starts_with("--cpu-workers=")) {
                execution_options.cpu_miss.workers = static_cast<std::uint32_t>(std::stoul(
                    std::string(argument.substr(std::string_view("--cpu-workers=").size()))));
            }
            if (argument.starts_with("--cpu-gflops=")) {
                execution_options.cpu_miss.cpu_gflops = std::stod(
                    std::string(argument.substr(std::string_view("--cpu-gflops=").size())));
            }
            if (argument.starts_with("--cpu-load=")) {
                execution_options.cpu_miss.cpu_load =
                    std::stod(std::string(argument.substr(std::string_view("--cpu-load=").size())));
            }
            if (argument.starts_with("--pcie-gbps=")) {
                execution_options.cpu_miss.pcie_bytes_per_second =
                    1e9 * std::stod(std::string(
                              argument.substr(std::string_view("--pcie-gbps=").size())));
            }
            if (argument.starts_with("--trickle-mib=")) {
                execution_options.experts.promotion_bytes_per_round =
                    bytes_option(argument.substr(std::string_view("--trickle-mib=").size()));
            }
            if (argument.starts_with("--trickle-ms=")) {
                execution_options.experts.promotion_seconds_per_round =
                    .001 * std::stod(std::string(
                               argument.substr(std::string_view("--trickle-ms=").size())));
            }
            if (argument.starts_with("--segment-trickle-mib=")) {
                std::stringstream list(std::string(
                    argument.substr(std::string_view("--segment-trickle-mib=").size())));
                std::string value;
                while (std::getline(list, value, ',')) {
                    segment_upload_bytes.push_back(bytes_option(value));
                }
            }
            if (argument.starts_with("--segment-trickle-ms=")) {
                std::stringstream list(
                    std::string(argument.substr(std::string_view("--segment-trickle-ms=").size())));
                std::string value;
                while (std::getline(list, value, ',')) {
                    const auto milliseconds = std::stod(value);
                    if (!std::isfinite(milliseconds) || milliseconds < 0) {
                        throw std::invalid_argument("invalid segment upload time budget");
                    }
                    segment_upload_seconds.push_back(.001 * milliseconds);
                }
            }
            if (argument.starts_with("--prefill-scratch-mib=")) {
                execution_options.prefill_scratch_bytes = bytes_option(
                    argument.substr(std::string_view("--prefill-scratch-mib=").size()));
            }
            if (argument.starts_with("--prefill-headroom-mib=")) {
                execution_options.prefill_headroom_bytes = bytes_option(
                    argument.substr(std::string_view("--prefill-headroom-mib=").size()));
            }
            if (argument == "--prefix-replay") { prefix_replay = true; }
            if (argument == "--no-borrowed-decode") {
                execution_options.reuse_borrowed_decode = false;
            }
            if (argument == "--profile") { execution_options.profile = true; }
            if (argument == "--profile-attention-ops") {
                execution_options.profile = true;
                execution_options.profile_attention_ops = true;
            }
            if (argument == "--quiet-layers") { quiet_layers = true; }
            if (argument.starts_with("--logits-file=")) {
                const std::filesystem::path path(argument.substr(14));
                if (std::filesystem::exists(path)) {
                    throw std::invalid_argument("logit output exists");
                }
                logits_output.open(path, std::ios::binary);
                if (!logits_output) { throw std::runtime_error("cannot create logit output"); }
            }
            if (argument == "--layer-walk-prefill") { execution_options.layer_walk_prefill = true; }
            // WP3: production residency paths for the in-process toggle A/B.
            if (argument == "--exclusive-tiers") { execution_options.experts.exclusive_tiers = true; }
            if (argument == "--batch-borrowed-decode") {
                execution_options.batch_borrowed_decode = true;
            }
            if (argument == "--no-layer-checks") { execution_options.check_layer_finite = false; }
            if (argument.starts_with("--expert-state-file=")) {
                expert_state_path = std::string(argument.substr(20));
                if (expert_state_path.empty()) {
                    throw std::invalid_argument("empty expert state path");
                }
            }
            if (argument == "--expert-state-checkpoint-per-step") {
                expert_checkpoint_per_step = true;
            }
            if (argument.starts_with("--trace-file=")) {
                if (replay_enabled || trace_output.is_open()) {
                    throw std::invalid_argument("one trace file without chunk replay is required");
                }
                const std::filesystem::path path(argument.substr(13));
                if (std::filesystem::exists(path)) {
                    throw std::invalid_argument("trace output already exists");
                }
                trace_output.open(path, std::ios::binary);
                if (!trace_output) { throw std::runtime_error("cannot create trace output"); }
                const auto& config = model.config();
                const std::array<std::uint32_t, 4> dimensions{config.hidden_size, config.hc_mult,
                                                              config.num_hidden_layers,
                                                              config.vocab_size};
                trace_output.write("DS41TRC1", 8);
                trace_output.write(reinterpret_cast<const char*>(dimensions.data()),
                                   sizeof(dimensions));
            }
        }
        if (expert_checkpoint_per_step && (expert_state_path.empty() || !expert_initialize)) {
            throw std::invalid_argument(
                "per-step expert checkpoint requires --expert-state-file and --expert-initialize");
        }
        if ((!segment_upload_bytes.empty() && segment_upload_bytes.size() != devices.size()) ||
            (!segment_upload_seconds.empty() && segment_upload_seconds.size() != devices.size())) {
            throw std::invalid_argument("segment upload budgets must match the device count");
        }
        if (!segment_upload_bytes.empty() || !segment_upload_seconds.empty()) {
            execution_options.segment_experts.assign(devices.size(), execution_options.experts);
            for (std::size_t index = 0; index < devices.size(); ++index) {
                auto& options = execution_options.segment_experts[index];
                if (!segment_upload_bytes.empty()) {
                    options.promotion_bytes_per_round = segment_upload_bytes[index];
                }
                if (!segment_upload_seconds.empty()) {
                    options.promotion_seconds_per_round = segment_upload_seconds[index];
                }
            }
        }
        const auto emit = [&](std::uint32_t kind, std::uint32_t position, std::uint32_t layer,
                              std::span<const float> values) {
            if (!trace_output.is_open()) { return; }
            const std::array<std::uint32_t, 4> header{kind, position, layer,
                                                      static_cast<std::uint32_t>(values.size())};
            trace_output.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
            trace_output.write(reinterpret_cast<const char*>(values.data()), values.size_bytes());
            if (!trace_output) { throw std::runtime_error("cannot write native trace"); }
        };
        ForwardBoundaryOracle oracle(model);
        bool replaying           = false;
        std::size_t replay_index = 0;
        if (!expert_state_path.empty() && !execution_options.experts.device_bytes &&
            !execution_options.experts.host_bytes && !execution_options.experts.host_auto) {
            throw std::invalid_argument("expert state requires an enabled expert cache");
        }
        if (quiet_layers && replay_enabled) {
            throw std::invalid_argument("chunk replay needs layer traces");
        }
        Program program(
            model, devices, static_cast<std::uint32_t>(prompt.size() + generated),
            quiet_layers ? Program::Trace{} : Program::Trace([&](const LayerTrace& trace) {
                emit(1, trace.position, trace.layer, trace.residual);
                std::uint64_t hash = 14695981039346656037ULL;
                double squares     = 0;
                for (const auto value : trace.residual) {
                    hash ^= std::bit_cast<std::uint32_t>(value);
                    hash *= 1099511628211ULL;
                    squares += double(value) * value;
                }
                if (replaying) {
                    const auto found = hashes.find({trace.position, trace.layer});
                    if (found == hashes.end() || found->second != hash) {
                        throw std::runtime_error("layer trace differs after reset/chunk replay");
                    }
                    ++replay_index;
                } else {
                    hashes.emplace(std::make_pair(trace.position, trace.layer), hash);
                }
                std::printf("position=%u segment=%u layer=%u hash=%016llx rms=%.9g\n",
                            trace.position, trace.segment, trace.layer,
                            static_cast<unsigned long long>(hash),
                            std::sqrt(squares / trace.residual.size()));
                std::fflush(stdout);
            }),
            (audit_enabled || trace_output.is_open())
                ? Program::Audit([&](const SublayerTrace& trace) {
                      if (audit_enabled) { oracle.check(trace); }
                      if (trace.attention) {
                          emit(4, trace.position, trace.layer, trace.after);
                          emit(5, trace.position, trace.layer, trace.before);
                      } else {
                          std::vector<float> routes;
                          for (const auto id : trace.routes) {
                              routes.push_back(static_cast<float>(id));
                          }
                          routes.insert(routes.end(), trace.route_weights.begin(),
                                        trace.route_weights.end());
                          emit(3, trace.position, trace.layer, routes);
                      }
                  })
                : Program::Audit{},
            execution_options);
        std::string expert_identity;
        ExpertClassCache::SavedState initial_profile;
        if (!expert_state_path.empty()) {
            artifact::Reader identity_reader(argv[1]);
            expert_identity             = "deepseek_v41:";
            static constexpr char hex[] = "0123456789abcdef";
            for (auto byte : identity_reader.artifact_id()) {
                const auto value = std::to_integer<unsigned>(byte);
                expert_identity += hex[value >> 4];
                expert_identity += hex[value & 15];
            }
            const auto state = expert_state_io::load_expert_state(
                expert_state_path, expert_identity,
                model.config().num_hidden_layers * model.config().num_experts);
            if (state.state && expert_initialize) {
                initial_profile = *state.state;
            } else if (state.state) {
                const auto loaded = program.warm_start_experts(*state.state, 64,
                                                               model.config().num_hidden_layers *
                                                                   model.config().num_experts);
                std::printf("expert_warm_start=%u\n", loaded);
            } else {
                std::printf("expert_warm_start=none reason=%s\n", state.message.c_str());
            }
        }
        if (expert_initialize) {
            const auto started = std::chrono::steady_clock::now();
            const auto loaded  = program.initialize_experts(initial_profile);
            initial_read_bytes = program.expert_read_bytes();
            std::printf(
                "expert_initial_fill keys=%u read_bytes=%llu seconds=%.6f\n", loaded,
                static_cast<unsigned long long>(initial_read_bytes),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
            std::fflush(stdout);
        }
        const auto checkpoint_experts = [&] {
            if (!expert_checkpoint_per_step) { return; }
            const auto error = expert_state_io::save_expert_state(
                expert_state_path, expert_identity, program.expert_state());
            if (!error.empty()) { throw std::runtime_error(error); }
        };
        const auto write_logits = [&](std::uint32_t position, const std::vector<float>& values) {
            emit(2, position, std::numeric_limits<std::uint32_t>::max(), values);
            if (trace_output.is_open()) {
                trace_output.flush();
                if (!trace_output) { throw std::runtime_error("cannot flush native trace"); }
            }
            if (logits_output.is_open()) {
                const std::array<std::uint32_t, 2> header{
                    position, static_cast<std::uint32_t>(values.size())};
                logits_output.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
                logits_output.write(reinterpret_cast<const char*>(values.data()),
                                    values.size() * sizeof(float));
                logits_output.flush();
                if (!logits_output) { throw std::runtime_error("cannot write logit output"); }
            }
        };
        std::vector<std::vector<float>> pass_logits; // first-pass logits for --toggle-ab
        const auto forward = [&](std::int32_t token, const char* phase) {
            const auto position     = program.position();
            const auto started      = std::chrono::steady_clock::now();
            const auto bytes_before = program.expert_read_bytes();
            auto result             = program.step(token);
            const auto seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            if (toggle_ab) { pass_logits.push_back(result); }
            write_logits(position, result);
            checkpoint_experts();
            if (expert_initialize) {
                std::printf(
                    "expert_step_spill position=%u phase=%s bytes=%llu\n", position, phase,
                    static_cast<unsigned long long>(program.expert_read_bytes() - bytes_before));
                std::fflush(stdout);
            }
            if (execution_options.profile) {
                std::printf("forward_wall position=%u seconds=%.6f\n", position, seconds);
            }
            return result;
        };
        std::vector<float> logits;
        double negative_log_likelihood = 0;
        const auto prompt_started      = std::chrono::steady_clock::now();
        if (execution_options.layer_walk_prefill && !replay_enabled) {
            logits = program.prefill(prompt);
            if (toggle_ab) { pass_logits.push_back(logits); }
            write_logits(static_cast<std::uint32_t>(prompt.size() - 1), logits);
            checkpoint_experts();
            std::puts("prompt_scoring=last_logits_only_layer_walk");
        } else {
            for (std::size_t index = 0; index < prompt.size(); ++index) {
                if (index > 0) {
                    const double maximum = *std::max_element(logits.begin(), logits.end());
                    double denominator   = 0;
                    for (const auto logit : logits) {
                        denominator += std::exp(double(logit) - maximum);
                    }
                    const double loss = maximum + std::log(denominator) - logits.at(prompt[index]);
                    negative_log_likelihood += loss;
                    std::printf("prompt_target position=%zu id=%d nll=%.9g probability=%.9g\n",
                                index, prompt[index], loss, std::exp(-loss));
                }
                logits = forward(prompt[index], "prefill");
            }
            if (prompt.size() > 1) {
                std::printf("prompt_perplexity=%.9g scored_tokens=%zu nll=%.9g\n",
                            std::exp(negative_log_likelihood / (prompt.size() - 1)),
                            prompt.size() - 1, negative_log_likelihood);
            }
        }
        std::printf("prompt_tokens=%zu prompt_seconds=%.6f\n", prompt.size(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - prompt_started)
                        .count());
        const auto prompt_logits = logits;
        const auto prefix_state  = prefix_replay ? program.save_state() : ProgramState{};
        const auto tokenizer     = artifact::Json::parse(model.tokenizer());
        std::map<int, std::string> spellings;
        for (const auto& [spelling, id] : tokenizer.at("model").at("vocab").items()) {
            spellings.emplace(id.get<int>(), spelling);
        }
        for (const auto& added : tokenizer.at("added_tokens")) {
            spellings[added.at("id").get<int>()] = added.at("content").get<std::string>();
        }
        std::vector<int> greedy_ids;
        for (int index = 0; index < generated; ++index) {
            std::vector<int> order(logits.size());
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(
                order.begin(), order.begin() + 10, order.end(), [&](int left, int right) {
                    return logits[left] == logits[right] ? left < right
                                                         : logits[left] > logits[right];
                });
            for (int rank = 0; rank < 10; ++rank) {
                const int id = order[rank];
                std::printf("generation=%d rank=%d id=%d logit=%.9g spelling=%s\n", index, rank, id,
                            logits[id],
                            artifact::Json(spellings.at(id)).dump(-1, ' ', true).c_str());
            }
            greedy_ids.push_back(order[0]);
            std::fflush(stdout);
            if (order[0] == 1 || index + 1 == generated) { break; }
            logits = forward(order[0], "decode");
        }
        std::printf("greedy_ids=%s\n", artifact::Json(greedy_ids).dump().c_str());
        if (prefix_replay) {
            const auto next_token = greedy_ids.front();
            program.restore_state(prefix_state);
            const auto restored = program.current_logits();
            if (restored.size() != prompt_logits.size() ||
                std::memcmp(restored.data(), prompt_logits.data(), restored.size() * 4) != 0) {
                throw std::runtime_error("prefix restore readout differs");
            }
            const auto continuation = program.step(next_token);
            checkpoint_experts();
            program.reset();
            program.restore_state(prefix_state);
            const auto repeated = program.step(next_token);
            checkpoint_experts();
            if (continuation.size() != repeated.size() ||
                std::memcmp(continuation.data(), repeated.data(), repeated.size() * 4) != 0) {
                throw std::runtime_error("prefix restore continuation differs");
            }
            std::printf("prefix_restore=BIT_IDENTICAL frontier=%u bytes=%llu segments=%zu\n",
                        prefix_state.position(),
                        static_cast<unsigned long long>(prefix_state.bytes()),
                        model.segments().size());
        }
        if (audit_enabled) { oracle.report(); }
        if (replay_enabled) {
            program.reset();
            replaying = true;
            std::vector<float> repeated;
            for (std::size_t first = 0; first < prompt.size();) {
                const auto chunk = std::min<std::size_t>(first % 3 + 1, prompt.size() - first);
                repeated =
                    program.prefill(std::span<const std::int32_t>(prompt).subspan(first, chunk));
                checkpoint_experts();
                first += chunk;
            }
            if (std::memcmp(repeated.data(), prompt_logits.data(), repeated.size() * 4) != 0 ||
                replay_index != prompt.size() * model.config().num_hidden_layers) {
                throw std::runtime_error(
                    "vocabulary logits or layer traces differ across chunk replay");
            }
            std::puts("reset_and_irregular_chunks=BIT_IDENTICAL");
        }
        if (toggle_ab) {
            // Same prompt and greedy continuation again with the second toggle set (after the
            // first pass changed the expert tiers): every vocabulary logit must match bitwise and,
            // unless --quiet-layers, every layer residual hash (the trace hook compares them).
            const auto first = program.toggles();
            program.reset();
            program.set_toggles(*toggle_ab);
            replaying = !quiet_layers;
            std::size_t record = 0;
            const auto compare = [&](const std::vector<float>& actual) {
                if (record >= pass_logits.size() || actual.size() != pass_logits[record].size() ||
                    std::memcmp(actual.data(), pass_logits[record].data(), actual.size() * 4) != 0) {
                    throw std::runtime_error("toggle A/B logits differ at record " +
                                             std::to_string(record));
                }
                ++record;
            };
            if (execution_options.layer_walk_prefill && !replay_enabled) {
                compare(program.prefill(prompt));
            } else {
                for (const auto token : prompt) { compare(program.step(token)); }
            }
            for (std::size_t index = 0; index + 1 < greedy_ids.size(); ++index) {
                compare(program.step(greedy_ids[index]));
            }
            if (record != pass_logits.size()) {
                throw std::runtime_error("toggle A/B replayed a different record count");
            }
            const auto& second = *toggle_ab;
            std::printf("toggle_ab=BIT_IDENTICAL records=%zu layer_traces=%d first=%d%d%d%d%d%d%d "
                        "second=%d%d%d%d%d%d%d (event,step,finite,async,lane_io,overlap,prefill)\n",
                        record, replaying ? 1 : 0, first.event_profile, first.step_profile,
                        first.device_finite_check, first.async_routing, first.cpu_lane_io,
                        first.cpu_lane_overlap, first.prefill_local_moe, second.event_profile,
                        second.step_profile, second.device_finite_check, second.async_routing,
                        second.cpu_lane_io, second.cpu_lane_overlap, second.prefill_local_moe);
            std::fflush(stdout);
            replaying = false;
        }
        std::printf(
            "expert_runtime_read_bytes=%llu initial_read_bytes=%llu\n",
            static_cast<unsigned long long>(program.expert_read_bytes() - initial_read_bytes),
            static_cast<unsigned long long>(initial_read_bytes));
        const auto profile = program.stats();
        const auto& cache  = profile.experts;
        std::printf("engram_hot bytes=%llu hits=%llu misses=%llu mapped_row_bytes=%llu "
                    "physical_disk_bytes=unknown\n",
                    static_cast<unsigned long long>(profile.engram_hot_bytes),
                    static_cast<unsigned long long>(profile.engram_hits),
                    static_cast<unsigned long long>(profile.engram_misses),
                    static_cast<unsigned long long>(profile.engram_mapped_bytes));
        std::printf(
            "expert_cache requests=%llu gpu_hits=%llu host_hits=%llu source_loads=%llu "
            "gpu_capacity=%llu host_capacity=%llu upload_bytes=%llu landing_each_tier=%llu\n",
            static_cast<unsigned long long>(cache.requests),
            static_cast<unsigned long long>(cache.device_hits),
            static_cast<unsigned long long>(cache.host_hits),
            static_cast<unsigned long long>(cache.source_loads),
            static_cast<unsigned long long>(cache.device_capacity),
            static_cast<unsigned long long>(cache.host_capacity),
            static_cast<unsigned long long>(cache.upload_bytes),
            static_cast<unsigned long long>(cache.landing_bytes));
        if (execution_options.profile) {
            const auto tiers = program.expert_tiers();
            emit_expert_tier_profile(tiers);
            const auto operation_segments = program.segment_stats();
            for (std::size_t index = 0; index < operation_segments.size(); ++index) {
                for (const auto& operation : operation_segments[index].attention_ops) {
                    std::printf("deepseek_attention_op cumulative=1 phase=finish segment=%zu "
                                "op=%s calls=%llu gpu_stream_s=%.9f nested_scopes=1\n",
                                index, operation.label.c_str(),
                                static_cast<unsigned long long>(operation.calls), operation.seconds);
                }
            }
            std::printf(
                "profile_host_wall_seconds attention=%.6f shared_experts=%.6f routed_compute=%.6f "
                "source=%.6f upload=%.6f expert_wait=%.6f layer_trace=%.6f "
                "handoff=%.6f handoff_bytes=%llu\n",
                profile.attention_seconds, profile.shared_expert_seconds,
                profile.routed_compute_seconds, cache.source_seconds, cache.upload_seconds,
                cache.wait_seconds, profile.trace_seconds, profile.handoff_seconds,
                static_cast<unsigned long long>(profile.handoff_bytes));
            std::printf(
                "cpu_miss_profile count=%llu budget=%llu calibrations=%llu compute=%.6f "
                "transfer=%.6f transfer_bytes=%llu predicted_cpu=%.6f predicted_upload=%.6f "
                "borrowed_decode_hits=%llu upload_budget_overrides=%llu prefill_chunks=%llu "
                "max_chunk=%llu\n",
                static_cast<unsigned long long>(profile.cpu_misses),
                static_cast<unsigned long long>(profile.cpu_budget_misses),
                static_cast<unsigned long long>(profile.cpu_calibrations), profile.cpu_miss_seconds,
                profile.cpu_transfer_seconds,
                static_cast<unsigned long long>(profile.cpu_transfer_bytes),
                profile.predicted_cpu_seconds, profile.predicted_upload_seconds,
                static_cast<unsigned long long>(profile.borrowed_decode_hits),
                static_cast<unsigned long long>(cache.upload_budget_overrides),
                static_cast<unsigned long long>(profile.prefill_chunks),
                static_cast<unsigned long long>(profile.maximum_prefill_chunk));
            const auto segments = program.segment_stats();
            for (std::size_t index = 0; index < segments.size(); ++index) {
                const auto& current = segments[index];
                std::printf(
                    "segment_profile index=%zu device=%d attention=%.6f shared=%.6f routed=%.6f "
                    "source=%.6f upload=%.6f wait=%.6f reads=%llu upload_bytes=%llu "
                    "prefetch_hits=%llu prefetch_waits=%llu promotion_bytes=%llu skipped=%llu\n",
                    index, devices[index]->device, current.attention_seconds,
                    current.shared_expert_seconds, current.routed_compute_seconds,
                    current.experts.source_seconds, current.experts.upload_seconds,
                    current.experts.wait_seconds,
                    static_cast<unsigned long long>(current.experts.read_bytes),
                    static_cast<unsigned long long>(current.experts.upload_bytes),
                    static_cast<unsigned long long>(current.experts.prefetch_hits),
                    static_cast<unsigned long long>(current.experts.prefetch_waits),
                    static_cast<unsigned long long>(current.experts.promotion_bytes),
                    static_cast<unsigned long long>(current.experts.promotion_skipped));
                std::printf("segment_cpu index=%zu count=%llu compute=%.6f transfer=%.6f "
                            "load=%.6f calibrated_gflops=%.6f borrowed_hits=%llu\n",
                            index, static_cast<unsigned long long>(current.cpu_misses),
                            current.cpu_miss_seconds, current.cpu_transfer_seconds,
                            current.observed_cpu_load, current.calibrated_cpu_gflops,
                            static_cast<unsigned long long>(current.borrowed_decode_hits));
            }
        }
        if (!expert_state_path.empty()) {
            const auto error = expert_state_io::save_expert_state(
                expert_state_path, expert_identity, program.expert_state());
            if (!error.empty()) { throw std::runtime_error(error); }
            std::puts("expert_state_saved=PASS");
        }
        std::printf(
            "full_forward=PASS vocab=%zu position=%u expert_read_bytes=%llu elapsed=%.3f\n",
            logits.size(), program.position(),
            static_cast<unsigned long long>(program.expert_read_bytes()),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "full_forward=FAIL %s\n", error.what());
        return 1;
    }
}

#include "runtime/engine/deepseek_v41_instance.h"

#include "artifact/reader.h"
#include "core/startup.h"
#include "models/registry.h"
#include "models/deepseek_v41/frontend/artifact_adapter.h"
#include "runtime/engine/deepseek_v41_options.h"
#include "runtime/engine/deepseek_v41_score.h"
#include "runtime/engine/deepseek_v41_profile.h"
#include "runtime/engine/deepseek_v41_native_options.h"
#include "runtime/engine/deepseek_v41_archived_gate.h"
#include "runtime/engine/deepseek_v41_attention_gate.h"
#include "runtime/engine/deepseek_v41_prefill_attention_gate.h"
#include "models/qwen4_exp/program/expert_cache/expert_state.h"
#include "runtime/engine/device_set.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace infernix::runtime {

bool artifact_is_deepseek_v41(const std::filesystem::path& path) {
    const artifact::Reader reader(path);
    const auto& config = reader.directory().component("text").config;
    return config.value("model_type", "") == "deepseek_v41" &&
           config.at("architectures") == artifact::Json::array({"DeepseekV41ForCausalLM"});
}

DeepSeekV41Program::DeepSeekV41Program(const models::deepseek_v41::Model& model,
                                       std::span<DeviceContext* const> devices,
                                       const EngineOptions& options)
    : capacity_(options.max_context), vocab_size_(model.config().vocab_size) {
    namespace native = models::deepseek_v41;
    auto parsed      = parse_deepseek_v41_environment(options, deepseek_v41_process_environment());
    auto program_options    = std::move(parsed.options);
    runtime_engine_options_ = options;
    startup_environment_    = std::move(parsed.keys);
    profile_counters_       = parsed.profile_counters;
    profile_                = program_options.profile || profile_counters_;
    const bool attention_fp32 = program_options.attention_fp32;
    const auto* diagnostic_value = std::getenv("INFERNIX_DEEPSEEK_ATTENTION_DIAGNOSTIC");
    if (diagnostic_value && *diagnostic_value && std::string_view(diagnostic_value) != "0" &&
        std::string_view(diagnostic_value) != "1") {
        throw std::invalid_argument("DeepSeek attention diagnostic option must be 0 or 1");
    }
    const bool attention_diagnostic = diagnostic_value && std::string_view(diagnostic_value) == "1";
    if (attention_diagnostic) {
        std::fprintf(stderr, "deepseek_attention_diagnostic_only enabled=1 promotion_allowed=0\n");
    }
    const bool attention_prefill_batch = program_options.attention_prefill_batch;
    apply_speculative_options(parsed.dspark);
    dspark_draft_tokens_ = options.speculative.draft_tokens ? options.speculative.draft_tokens : 5;
    if (parsed.dspark.enabled) {
        dspark_draft_tokens_ = options.speculative.draft_tokens
                                   ? options.speculative.draft_tokens : 5;
        const auto head_device = model.segments().back().device;
        const auto found = std::find_if(devices.begin(), devices.end(), [&](const auto* device) {
            return device && device->device == head_device;
        });
        if (found == devices.end()) {
            throw std::invalid_argument("DeepSeek DSpark head device is unavailable");
        }
        native::DSparkLoadOptions load;
        load.device = *found;
        load.resident_dense = true;
        load.max_device_bytes = 2ULL << 30;
        load.host_residency = native::DSparkHostResidency::Required;
        load.max_host_resident_bytes = 8ULL << 30;
        if (parsed.dspark.experts_device >= 0) {
            const auto expert_found = std::find_if(devices.begin(), devices.end(),
                [&](const auto* device) {
                    return device && device->device == parsed.dspark.experts_device;
                });
            if (expert_found == devices.end()) {
                throw std::invalid_argument("DeepSeek DSpark experts device is unavailable");
            }
            // Everything is device resident: the mapping need not be locked in RAM.
            load.expert_device = *expert_found;
            load.max_expert_device_bytes = 12ULL << 30;
            load.host_residency = native::DSparkHostResidency::Pageable;
        }
        load.min_host_headroom_bytes =
            (std::max<std::uint64_t>)(4ULL << 30, program_options.experts.host_reserve_bytes);
        for (const auto& budget : program_options.segment_experts) {
            load.min_host_headroom_bytes =
                (std::max)(load.min_host_headroom_bytes, budget.host_reserve_bytes);
        }
        dspark_model_ = std::make_unique<native::DSparkModel>(parsed.dspark.path, load);
        native::DSparkProgramOptions draft_options;
        draft_options.expert_upload_pipeline = parsed.dspark.expert_upload_pipeline;
        draft_options.expert_cache_bytes = std::uint64_t(parsed.dspark.expert_cache_mib) << 20;
        draft_options.profile = parsed.dspark.profile;
        dspark_ = std::make_unique<native::DSparkProgram>(
            *dspark_model_, model, **found, capacity_, draft_options);
        std::fprintf(stderr,
                     "deepseek_dspark enabled=1 active=%d blocks=%u window=%u mapped_bytes=%llu "
                     "host_resident_bytes=%llu device_resident_bytes=%llu program_bytes=%llu "
                     "expert_device=%d expert_device_bytes=%llu\n",
                     dspark_active_ ? 1 : 0, dspark_model_->config().num_hidden_layers,
                     dspark_model_->config().block_size,
                     static_cast<unsigned long long>(dspark_model_->mapped_bytes()),
                     static_cast<unsigned long long>(dspark_model_->host_resident_bytes()),
                     static_cast<unsigned long long>(dspark_model_->device_bytes()),
                     static_cast<unsigned long long>(dspark_->device_bytes()),
                     dspark_model_->expert_device(),
                     static_cast<unsigned long long>(dspark_model_->expert_device_bytes()));
    }
    native_ =
        std::make_unique<native::Program>(model, devices, capacity_, native::Program::Trace{},
                                          native::Program::Audit{}, std::move(program_options));
    initialize_generation(options);
    native::ExpertClassCache::SavedState initial_profile;
    expert_state_path_ = options.expert_state_path;
    if (!expert_state_path_.empty()) {
        artifact::Reader identity_reader(options.artifact_path);
        expert_identity_               = "deepseek_v41:";
        static constexpr char digits[] = "0123456789abcdef";
        for (const auto byte : identity_reader.artifact_id()) {
            const auto value = std::to_integer<unsigned>(byte);
            expert_identity_ += digits[value >> 4];
            expert_identity_ += digits[value & 15];
        }
        const auto keys  = model.config().num_hidden_layers * model.config().num_experts;
        const auto saved = models::qwen4_exp::expert_cache::load_expert_state(
            expert_state_path_, expert_identity_, keys);
        if (saved.state) { initial_profile = *saved.state; }
    }
    bool trained_profile = false;
    if (const auto* path = std::getenv("INFERNIX_DEEPSEEK_CODING_PROFILE_IDS");
        path && *path && initial_profile.counts.empty()) {
        if (expert_state_path_.empty() || std::filesystem::exists(expert_state_path_)) {
            throw std::invalid_argument("coding routing profile requires a new expert-state path");
        }
        if (std::filesystem::file_size(path) > (1ULL << 20)) {
            throw std::invalid_argument("coding profile token file exceeds 1 MiB");
        }
        std::ifstream input(path, std::ios::binary);
        if (!input) { throw std::runtime_error("cannot open coding profile token file"); }
        const auto json = artifact::Json::parse(input);
        if (!json.is_array() || json.empty() || json.size() > capacity_) {
            throw std::invalid_argument("coding profile token extent exceeds context");
        }
        std::vector<std::int32_t> tokens;
        tokens.reserve(json.size());
        for (const auto& token : json) {
            if (!token.is_number_integer() || token < 0 || token >= vocab_size_) {
                throw std::invalid_argument("coding profile token outside vocabulary");
            }
            tokens.push_back(token.get<std::int32_t>());
        }
        const auto started = std::chrono::steady_clock::now();
        initial_profile = native_->profile_expert_routes(tokens);
        const auto error = models::qwen4_exp::expert_cache::save_expert_state(
            expert_state_path_, expert_identity_, initial_profile);
        if (!error.empty()) { throw std::runtime_error(error); }
        trained_profile = true;
        std::fprintf(stderr, "deepseek_coding_profile tokens=%zu active_keys=%zu seconds=%.6f path=%s\n",
                     tokens.size(), initial_profile.ranked.size(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
                     expert_state_path_.string().c_str());
    }
    const auto fill_started = std::chrono::steady_clock::now();
    const auto initialized  = native_->initialize_experts(initial_profile, trained_profile);
    if (const auto* reference = std::getenv("INFERNIX_DEEPSEEK_ARCHIVED_LOGITS");
        reference && *reference) {
        const auto* ids_path = std::getenv("INFERNIX_DEEPSEEK_ARCHIVED_IDS");
        if (!ids_path || std::filesystem::file_size(ids_path) > (1ULL << 20)) {
            throw std::invalid_argument("archived logit gate requires bounded token IDs");
        }
        std::ifstream input(ids_path, std::ios::binary);
        const auto ids = artifact::Json::parse(input).get<std::vector<std::int32_t>>();
        const auto check_archive = [&] {
            if (attention_fp32) {
                native_->reset();
                native_->set_attention_fp32(false);
                check_deepseek_archived_logits(*native_, reference, ids, vocab_size_);
                native_->reset();
                native_->set_attention_fp32(true);
            }
            check_deepseek_archived_logits(*native_, reference, ids, vocab_size_, attention_fp32,
                                           attention_diagnostic);
        };
        check_archive();
        if (const auto* warmup = std::getenv("INFERNIX_DEEPSEEK_ARCHIVED_AFTER_PREFILL_IDS");
            warmup && *warmup) {
            if (std::filesystem::file_size(warmup) > (1ULL << 20)) {
                throw std::invalid_argument("post-prefill archived gate token file exceeds 1 MiB");
            }
            std::ifstream warm_input(warmup, std::ios::binary);
            const auto warm_ids = artifact::Json::parse(warm_input).get<std::vector<std::int32_t>>();
            if (warm_ids.empty() || warm_ids.size() > capacity_ ||
                std::any_of(warm_ids.begin(), warm_ids.end(), [&](auto token) {
                    return token < 0 || token >= static_cast<std::int32_t>(vocab_size_);
                })) {
                throw std::invalid_argument("post-prefill archived gate invalid token extent");
            }
            (void)native_->prefill(warm_ids);
            native_->reset();
            const auto before_borrowed = native_->stats().borrowed_decode_hits;
            std::fprintf(stderr, "deepseek_archived_after_prefill tokens=%zu phase=begin\n",
                         warm_ids.size());
            check_archive();
            std::fprintf(stderr,
                         "deepseek_archived_after_prefill phase=%s borrowed_experts=%llu\n",
                         attention_diagnostic ? "diagnostic_complete_not_qualified" : "pass",
                         static_cast<unsigned long long>(native_->stats().borrowed_decode_hits -
                                                          before_borrowed));
        }
    }
    if (profile_) {
        std::fprintf(
            stderr, "deepseek_initial_fill keys=%u read_bytes=%llu seconds=%.6f\n", initialized,
            static_cast<unsigned long long>(native_->expert_read_bytes()),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - fill_started).count());
        emit_deepseek_v41_profile(*native_, "initial");
    }
    if (const auto* gate = std::getenv("INFERNIX_DEEPSEEK_PREFILL_ATTENTION_GATE"); gate && *gate) {
        qualify_deepseek_prefill_attention(*native_, gate, capacity_, vocab_size_,
                                           attention_fp32, attention_prefill_batch);
        if (profile_) { emit_deepseek_v41_profile(*native_, "prefill_attention_gate_finish"); }
    }
    if (const auto* gate = std::getenv("INFERNIX_DEEPSEEK_ATTENTION_GATE"); gate && *gate) {
        try {
            qualify_deepseek_attention(*native_, gate, capacity_, vocab_size_, attention_fp32,
                                       attention_diagnostic);
        } catch (const models::deepseek_v41::ProgramStateCapacityError& error) {
            if (!attention_diagnostic) { throw; }
            const auto event = artifact::Json{
                {"event", "stage_incomplete"}, {"pass", false}, {"diagnostic_only", true},
                {"reason", error.what()}, {"full_coverage_not_implied", true}}.dump();
            std::fprintf(stderr, "deepseek_attention_gate %s\n", event.c_str());
            std::fflush(stderr);
            native_->reset();
            native_->set_attention_fp32(attention_fp32);
        }
        if (profile_) { emit_deepseek_v41_profile(*native_, "attention_gate_finish"); }
    }
}

ScoreResult DeepSeekV41Program::causal_score(models::deepseek_v41::PreparedPrompt&& prompt,
                                             std::uint32_t first_target,
                                             const ScoreOptions& options) {
    return score_deepseek_v41_sequence(*native_, prompt.token_ids(), capacity_, vocab_size_,
                                       first_target, options);
}

MemorySummary DeepSeekV41Program::memory_summary() const {
    auto summary      = native_->memory_summary();
    if (dspark_model_) {
        const auto bytes = dspark_model_->device_bytes();
        summary.weights.capacity_bytes += bytes;
        summary.weights.used_bytes += bytes;
        summary.weights.peak_used_bytes += bytes;
    }
    if (dspark_) {
        const auto bytes = dspark_->device_bytes();
        summary.workspace.capacity_bytes += bytes;
        summary.workspace.used_bytes += bytes;
        summary.workspace.peak_used_bytes += bytes;
        summary.workspace_logical_peak_bytes += bytes;
        summary.runtime_reservation_bytes += bytes;
    }
    const auto prefix = physical_usage();
    summary.host_context_capacity_bytes += prefix.capacity.host_bytes;
    summary.host_context_occupied_bytes += prefix.occupied.host_bytes;
    return summary;
}

void DeepSeekV41Program::reset_memory_peaks() noexcept {
    try {
        native_->reset_memory_peaks();
    } catch (...) {}
    poll_runtime_reload();
}

// ---- WP5 between-request runtime option reload ---------------------------------------------
DeepSeekEnvironment deepseek_v41_process_environment() {
    return [](std::string_view key) -> std::optional<std::string> {
        const std::string name(key);
        if (const auto* value = std::getenv(name.c_str())) { return std::string(value); }
        return {};
    };
}

void set_deepseek_v41_process_environment(const std::string& key,
                                          const std::optional<std::string>& value) {
#ifdef _WIN32
    if (_putenv_s(key.c_str(), value ? value->c_str() : "") != 0) {
        throw std::runtime_error("cannot update process environment: " + key);
    }
#else
    if ((value && !value->empty() ? ::setenv(key.c_str(), value->c_str(), 1)
                                  : ::unsetenv(key.c_str())) != 0) {
        throw std::runtime_error("cannot update process environment: " + key);
    }
#endif
}

DeepSeekParsedEnvironment parse_deepseek_v41_environment(const EngineOptions& options,
                                                         const DeepSeekEnvironment& environment) {
    DeepSeekParsedEnvironment result;
    const DeepSeekEnvironment recording =
        [&](std::string_view key) -> std::optional<std::string> {
        auto value = environment(key);
        result.keys.insert_or_assign(std::string(key), value);
        return value;
    };
    result.options      = deepseek_v41_native_options(options, recording);
    result.dspark       = deepseek_v41_dspark_options(recording, &options);
    result.options.dspark_taps = result.dspark.enabled;
    const auto counters = recording("INFERNIX_DEEPSEEK_PROFILE_COUNTERS");
    if (counters && *counters != "0" && *counters != "1") {
        throw std::invalid_argument("INFERNIX_DEEPSEEK_PROFILE_COUNTERS must be 0 or 1");
    }
    result.profile_counters = counters && *counters == "1";
    return result;
}

DeepSeekEnvironmentChanges
deepseek_v41_environment_changes(const DeepSeekRecordedEnvironment& startup,
                                 const DeepSeekRecordedEnvironment& requested) {
    DeepSeekEnvironmentChanges changes;
    const auto value = [](const DeepSeekRecordedEnvironment& keys, const std::string& key) {
        const auto found = keys.find(key);
        return found == keys.end() ? std::optional<std::string>{} : found->second;
    };
    std::set<std::string> keys;
    for (const auto& item : startup) { keys.insert(item.first); }
    for (const auto& item : requested) { keys.insert(item.first); }
    for (const auto& key : keys) {
        if (value(startup, key) == value(requested, key)) { continue; }
        (deepseek_v41_runtime_switchable(key) ? changes.runtime : changes.construction)
            .push_back(key);
    }
    return changes;
}

std::string describe_deepseek_v41_runtime_environment(const DeepSeekRecordedEnvironment& keys) {
    std::string text;
    for (const auto& [key, value] : keys) {
        if (!value || !deepseek_v41_runtime_switchable(key)) { continue; }
        if (!text.empty()) { text += ','; }
        text += key.substr(std::string_view("INFERNIX_DEEPSEEK_").size()) + "=" + *value;
    }
    return text.empty() ? "-" : text;
}

void DeepSeekV41Program::apply_speculative_options(const DeepSeekDSparkOptions& options) {
    dspark_active_ = options.enabled && options.active;
    dspark_fixed_draft_window_ = options.fixed_draft_window;
    dspark_batched_ = options.batched;
    dspark_min_confidence_ = options.min_confidence;
    lookup_draft_ = options.lookup;
    lookup_ngram_ = options.lookup_ngram;
    lookup_max_ = options.lookup_max;
    dspark_max_drafts_ = options.max_drafts;
}

void DeepSeekV41Program::reload_runtime_options(const std::string& token) {
    if (physical_usage().occupied.state_slots) {
        throw std::logic_error("DeepSeek runtime reload requires an idle lane");
    }
    auto parsed = parse_deepseek_v41_environment(runtime_engine_options_,
                                                 deepseek_v41_process_environment());
    const auto changes = deepseek_v41_environment_changes(startup_environment_, parsed.keys);
    const auto join    = [](const std::vector<std::string>& keys) {
        std::string text;
        for (const auto& key : keys) { text += (text.empty() ? "" : ",") + key; }
        return text.empty() ? std::string("-") : text;
    };
    if (!changes.construction.empty()) {
        throw std::invalid_argument("construction-only DeepSeek options changed: " +
                                    join(changes.construction));
    }
    if (parsed.dspark.expert_upload_pipeline &&
        (!dspark_ || !dspark_->expert_upload_pipeline_available())) {
        throw std::invalid_argument("DeepSeek DSpark upload pipeline was not reserved at startup");
    }
    const auto control = [](const char* key) {
        const auto* value = std::getenv(key);
        if (!value || !*value || std::string_view(value) == "0") { return false; }
        if (std::string_view(value) == "1") { return true; }
        throw std::invalid_argument(std::string(key) + " must be 0 or 1");
    };
    const bool clear = control(deepseek_v41_reload_clear_key);
    const bool gate  = control(deepseek_v41_reload_gate_key);
    std::filesystem::path reference;
    std::vector<std::int32_t> gate_ids;
    if (gate) {
        const auto* logits = std::getenv("INFERNIX_DEEPSEEK_ARCHIVED_LOGITS");
        const auto* ids    = std::getenv("INFERNIX_DEEPSEEK_ARCHIVED_IDS");
        if (!logits || !*logits || !ids || !*ids ||
            std::filesystem::file_size(ids) > (1ULL << 20)) {
            throw std::invalid_argument("reload gate requires ARCHIVED_LOGITS and bounded IDS");
        }
        std::ifstream input(ids, std::ios::binary);
        gate_ids  = artifact::Json::parse(input).get<std::vector<std::int32_t>>();
        reference = logits;
    }
    const auto attention_profile = (parsed.options.attention_fp32 ? 1U : 0U) |
                                   (parsed.options.attention_fp64_partitioned ? 2U : 0U);
    if (dspark_) { dspark_->set_expert_upload_pipeline(parsed.dspark.expert_upload_pipeline); }
    if (attention_profile != native_->attention_profile()) { native_->reset(); }
    native_->update_runtime_options(parsed.options);
    apply_speculative_options(parsed.dspark);
    profile_counters_ = parsed.profile_counters;
    profile_          = parsed.options.profile || profile_counters_;
    if (clear) { (void)recover_after_failure(true); }
    std::fprintf(stderr,
                 "deepseek_runtime_reload token=%s phase=applied profile=%d event_profile=%d "
                 "profile_counters=%d clear_prefix_cache=%d gate=%d changed=%s runtime=%s\n",
                 token.c_str(), parsed.options.profile ? 1 : 0,
                 parsed.options.toggles.event_profile ? 1 : 0, profile_counters_ ? 1 : 0,
                 clear ? 1 : 0, gate ? 1 : 0, join(changes.runtime).c_str(),
                 describe_deepseek_v41_runtime_environment(parsed.keys).c_str());
    std::fflush(stderr);
    if (gate) {
        native_->reset();
        check_deepseek_archived_logits(*native_, reference, gate_ids, vocab_size_);
        std::fprintf(stderr, "deepseek_runtime_reload token=%s phase=gate result=PASS records=%zu\n",
                     token.c_str(), gate_ids.size());
        std::fflush(stderr);
    }
    if (profile_) { emit_deepseek_v41_profile(*native_, "reload"); }
}

void DeepSeekV41Program::poll_runtime_reload() noexcept {
    try {
        const auto* requested = std::getenv(deepseek_v41_reload_token_key);
        if (!requested || !*requested || runtime_reload_token_ == requested) { return; }
        const std::string token(requested);
        runtime_reload_token_ = token;
        std::string status    = token + " ok";
        try {
            reload_runtime_options(token);
        } catch (const std::exception& error) {
            status = token + " error " + error.what();
            std::fprintf(stderr, "deepseek_runtime_reload token=%s phase=failed reason=%s\n",
                         token.c_str(), error.what());
            std::fflush(stderr);
        }
        set_deepseek_v41_process_environment(deepseek_v41_reload_status_key, status);
    } catch (...) {}
}
// ---- end WP5 runtime option reload ---------------------------------------------------------

void DeepSeekV41Program::persist_expert_state() noexcept {
    if (expert_state_path_.empty() || expert_state_saved_ || !native_) { return; }
    // INFERNIX_DEEPSEEK_ROUTE_COUNTS=<prefix>: this process's routes per key by phase, in the
    // expert-state format (counts = tokens routed to the key), as <prefix>.prefill.state and
    // <prefix>.decode.state.
    if (const auto* prefix = std::getenv("INFERNIX_DEEPSEEK_ROUTE_COUNTS"); prefix && *prefix) {
        for (const int phase : {0, 1}) {
            try {
                const auto path = std::string(prefix) + (phase ? ".decode.state" : ".prefill.state");
                const auto counts = native_->route_counts(phase);
                const auto error  = models::qwen4_exp::expert_cache::save_expert_state(
                    path, expert_identity_, counts);
                std::uint64_t routes = 0;
                for (const auto count : counts.counts) { routes += count; }
                std::fprintf(stderr, "deepseek_route_counts phase=%s routes=%llu keys=%zu path=%s%s%s\n",
                             phase ? "decode" : "prefill", static_cast<unsigned long long>(routes),
                             counts.ranked.size(), path.c_str(), error.empty() ? "" : " error=",
                             error.c_str());
            } catch (...) {}
        }
    }
    try {
        const auto error = models::qwen4_exp::expert_cache::save_expert_state(
            expert_state_path_, expert_identity_, native_->expert_state());
        expert_state_saved_ = error.empty();
    } catch (...) {}
}

DeepSeekV41Instance::DeepSeekV41Instance(std::unique_ptr<models::deepseek_v41::Model> source,
                                         std::span<DeviceContext* const> devices,
                                         const EngineOptions& options)
    : model(std::move(source)),
      frontend(models::deepseek_v41::make_artifact_frontend(
          options.artifact_path, model->config().vocab_size, options.max_context,
          options.chat_template_path, options.purpose == EnginePurpose::Generation)),
      capacity(options.max_context),
      program(std::make_unique<DeepSeekV41Program>(*model, devices, options)) {
    const auto memory                               = program->memory_summary();
    kv_capacity_resolution.mode                     = memory.kv_capacity_mode;
    kv_capacity_resolution.resolved_tokens          = memory.kv_capacity;
    kv_capacity_resolution.main_page_groups         = memory.kv_capacity_page_groups;
    kv_capacity_resolution.maximum_main_page_groups = memory.kv_capacity_max_page_groups;
    kv_capacity_resolution.minimum_runtime_reservation_bytes =
        memory.minimum_runtime_reservation_bytes;
    kv_capacity_resolution.bytes_per_additional_main_page_group =
        memory.kv_capacity_increment_bytes;
    kv_capacity_resolution.runtime_reservation_bytes     = memory.runtime_reservation_bytes;
    kv_capacity_resolution.available_after_weights_bytes = memory.available_after_weights_bytes;
    kv_capacity_resolution.available_after_startup_bytes = memory.available_after_startup_bytes;
    kv_capacity_resolution.automatic_headroom_bytes      = memory.vram_headroom_bytes;
    kv_capacity_resolution.planned_slack_bytes           = memory.planned_slack_bytes;
}

ConstructedDeepSeekV41 construct_deepseek_v41(const EngineOptions& options,
                                              std::span<DeviceContext* const> devices) {
    validate_deepseek_v41_options(options);
    if (devices.empty() || devices.size() != options.devices.size()) {
        throw std::invalid_argument(
            "DeepSeek Engine device contexts do not match selected devices");
    }
    const auto started = std::chrono::steady_clock::now();
    StartupPhaseScope phase(options.startup_observer, StartupPhase::TargetPlan);
    artifact::Reader reader(options.artifact_path);
    const auto config =
        models::deepseek_v41::parse_text_config(reader.directory().component("text").config);
    if (options.max_context > config.max_position_embeddings) {
        throw std::invalid_argument("DeepSeek max_context exceeds the artifact context limit");
    }
    auto ends = layer_split_ends(options, config.num_hidden_layers);
    if (ends.empty()) { ends.push_back(config.num_hidden_layers); }
    auto model =
        std::make_unique<models::deepseek_v41::Model>(options.artifact_path, devices, ends);
    auto instance     = std::make_unique<DeepSeekV41Instance>(std::move(model), devices, options);
    const auto& stats = instance->model->stats();
    LoadSummary load;
    load.architecture = models::architecture_name(models::Architecture::DeepSeekV41);
    load.model_name   = "deepseek-v4.1-flash";
    load.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    load.upload_seconds       = stats.upload_seconds;
    load.artifact_bytes_read  = stats.read_bytes;
    load.host_to_device_bytes = stats.h2d_bytes;
    load.peak_staging_bytes   = stats.peak_staging_bytes;
    load.device_object_count  = stats.device_object_count;
    load.host_object_count    = stats.host_object_count;
    std::set<std::string> formats;
    for (const auto& object : reader.directory().objects) {
        if (const auto* tensor = std::get_if<artifact::TensorObject>(&object)) {
            formats.insert(tensor->format);
        }
    }
    load.weight_formats.assign(formats.begin(), formats.end());
    ModelMetadata metadata;
    metadata.model_id       = load.model_name;
    metadata.vocab_size     = config.vocab_size;
    metadata.embedding_size = config.hidden_size;
    metadata.native_context = config.max_position_embeddings;
    phase.complete();
    return {std::move(instance), std::move(load), std::move(metadata)};
}

} // namespace infernix::runtime

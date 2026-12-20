#pragma once

#include "models/deepseek_v41/frontend/execution_adapter.h"
#include "models/deepseek_v41/program.h"
#include "models/deepseek_v41/dspark_program.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/deepseek_v41_native_options.h"
#include "runtime/engine/deepseek_v41_runtime_types.h"

#include <chrono>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace infernix::runtime {

[[nodiscard]] bool artifact_is_deepseek_v41(const std::filesystem::path& path);

// ---- WP5 between-request runtime option reload ---------------------------------------------
// Protocol (benchmark variant passes in one process; no effect unless the token key is set):
// the caller sets INFERNIX_DEEPSEEK_* option keys in the process environment, then a new token in
// INFERNIX_DEEPSEEK_RUNTIME_RELOAD, then calls Engine::reset_memory_peaks(). With the lane idle,
// DeepSeekV41Program re-parses the environment exactly as at construction, rejects any change to
// a construction-only key, applies the runtime-switchable ones (deepseek_v41_runtime_switchable)
// through Program::update_runtime_options, optionally clears the prefix cache
// (..._RELOAD_CLEAR_PREFIX_CACHE=1) and reruns the archived bitwise logit gate
// (..._RELOAD_GATE=1, same ARCHIVED_LOGITS/IDS files as startup), and publishes
// "<token> ok" or "<token> error <reason>" in INFERNIX_DEEPSEEK_RUNTIME_RELOAD_STATUS.
inline constexpr const char* deepseek_v41_reload_token_key = "INFERNIX_DEEPSEEK_RUNTIME_RELOAD";
inline constexpr const char* deepseek_v41_reload_status_key =
    "INFERNIX_DEEPSEEK_RUNTIME_RELOAD_STATUS";
inline constexpr const char* deepseek_v41_reload_gate_key = "INFERNIX_DEEPSEEK_RUNTIME_RELOAD_GATE";
inline constexpr const char* deepseek_v41_reload_clear_key =
    "INFERNIX_DEEPSEEK_RUNTIME_RELOAD_CLEAR_PREFIX_CACHE";

// Every key the option parser queried, with its value (nullopt: unset).
using DeepSeekRecordedEnvironment = std::map<std::string, std::optional<std::string>, std::less<>>;

struct DeepSeekParsedEnvironment {
    models::deepseek_v41::ProgramOptions options;
    DeepSeekDSparkOptions dspark;
    DeepSeekRecordedEnvironment keys;
    // INFERNIX_DEEPSEEK_PROFILE_COUNTERS=1: emit cumulative counter snapshots even when timing
    // scopes (INFERNIX_DEEPSEEK_PROFILE) are off.
    bool profile_counters = false;
};

struct DeepSeekEnvironmentChanges {
    std::vector<std::string> runtime, construction;
};

[[nodiscard]] DeepSeekParsedEnvironment
parse_deepseek_v41_environment(const EngineOptions& options, const DeepSeekEnvironment& environment);
[[nodiscard]] DeepSeekEnvironmentChanges
deepseek_v41_environment_changes(const DeepSeekRecordedEnvironment& startup,
                                 const DeepSeekRecordedEnvironment& requested);
// "KEY=VALUE,..." for the runtime-switchable recorded keys (prefix stripped, unset keys omitted).
[[nodiscard]] std::string describe_deepseek_v41_runtime_environment(
    const DeepSeekRecordedEnvironment& keys);
[[nodiscard]] DeepSeekEnvironment deepseek_v41_process_environment();
// Sets (or removes, for nullopt/empty) a variable in the CRT environment seen by std::getenv.
void set_deepseek_v41_process_environment(const std::string& key,
                                          const std::optional<std::string>& value);
// ---- end WP5 runtime option reload ---------------------------------------------------------

class DeepSeekV41Program {
public:
    DeepSeekV41Program(const models::deepseek_v41::Model& model,
                       std::span<DeviceContext* const> devices, const EngineOptions& options);
    [[nodiscard]] ScoreResult causal_score(models::deepseek_v41::PreparedPrompt&& prompt,
                                           std::uint32_t first_target, const ScoreOptions& options);
    [[nodiscard]] MemorySummary memory_summary() const;
    void reset_memory_peaks() noexcept;
    ~DeepSeekV41Program();
    deepseek_v41_contract::RequestBasePlan plan_request(models::deepseek_v41::PreparedPrompt&&,
                                                        const ResolvedExecutionOptions&);
    std::optional<deepseek_v41_contract::SourceCandidate>
    inspect_source(const deepseek_v41_contract::RequestBasePlan&,
                   std::optional<deepseek_v41_contract::CheckpointHandle>, bool = false,
                   std::span<const deepseek_v41_contract::CheckpointHandle> = {},
                   std::span<const deepseek_v41_contract::CheckpointHandle> = {}) const;
    deepseek_v41_contract::BindingReservation start_binding(
        const deepseek_v41_contract::RequestBasePlan&, LaneId,
        const deepseek_v41_contract::SourceCandidate&,
        deepseek_v41_contract::ResumeState*      = nullptr,
        deepseek_v41_contract::ExecutionUnitKind = deepseek_v41_contract::ExecutionUnitKind::Decode,
        std::uint32_t                            = 1);
    deepseek_v41_contract::ContextProgress poll_context(CancellationFlagView);
    bool has_context_transaction() const noexcept;
    bool context_blocks(deepseek_v41_contract::SequenceHandle) const noexcept;

    bool recovery_pending(deepseek_v41_contract::SequenceHandle) const noexcept { return false; }

    ResourceReservation reserve_units(std::span<const deepseek_v41_contract::ExecutionUnit>);

    void release_units(std::span<const deepseek_v41_contract::SequenceHandle>) noexcept {}

    deepseek_v41_contract::PrefillProgress advance_prefill(deepseek_v41_contract::SequenceHandle,
                                                           ExecutionTiming*   = nullptr,
                                                           TokenMaskProvider* = nullptr);
    deepseek_v41_contract::PendingBatch
    decode(std::span<const deepseek_v41_contract::SequenceHandle>, std::span<const RoundBudget>,
           ExecutionTiming* = nullptr, TokenMaskProvider* = nullptr);
    deepseek_v41_contract::CommitResult commit(deepseek_v41_contract::PendingBatch&&,
                                               std::span<const CommitDecision>,
                                               CommitObservation = CommitObservation::AllRows,
                                               ExecutionTiming*  = nullptr);
    deepseek_v41_contract::DiscardResult
    abort_pending(deepseek_v41_contract::PendingBatch&&) noexcept;
    deepseek_v41_contract::FinishResult finish(deepseek_v41_contract::SequenceHandle) noexcept;
    deepseek_v41_contract::AbortResult abort(deepseek_v41_contract::SequenceHandle) noexcept;
    void fail_all_cleanup() noexcept;
    void shutdown_cleanup() noexcept;
    bool recover_after_failure(bool);
    deepseek_v41_contract::PhysicalUsageSnapshot physical_usage() const noexcept;
    deepseek_v41_contract::ReplayProgress advance_replay(deepseek_v41_contract::SequenceHandle,
                                                         ExecutionTiming* = nullptr);
    ExecutionTiming append_forced_tokens(std::span<const deepseek_v41_contract::SequenceHandle>,
                                         std::span<const TokenId>, std::uint32_t,
                                         std::span<const std::optional<std::uint32_t>>,
                                         ExecutionTiming* = nullptr);

    bool valid_checkpoint(deepseek_v41_contract::CheckpointHandle) const noexcept { return false; }

    bool release_checkpoint(deepseek_v41_contract::CheckpointHandle) noexcept { return false; }

    deepseek_v41_contract::CheckpointMetadata
        checkpoint_metadata(deepseek_v41_contract::CheckpointHandle) const;
    deepseek_v41_contract::PrefixShortlistKey
    checkpoint_key(deepseek_v41_contract::CheckpointHandle, std::uint32_t) const;

    ContextResourceUsage
    checkpoint_footprint(std::span<const deepseek_v41_contract::CheckpointHandle>) const {
        return {};
    }

    std::uint32_t checkpoint_recovery_frontier(deepseek_v41_contract::CheckpointHandle,
                                               const deepseek_v41_contract::RequestBasePlan&,
                                               std::uint32_t) const {
        return 0;
    }

    std::uint64_t
    checkpoint_recovery_loss(std::span<const deepseek_v41_contract::CheckpointHandle>,
                             std::span<const deepseek_v41_contract::CheckpointHandle>) const {
        return 0;
    }

    bool revoke_snapshot(deepseek_v41_contract::ResumeState&) noexcept { return false; }

    ContextResourceUsage snapshot_resources(const deepseek_v41_contract::ResumeState&) const {
        return {};
    }

    std::size_t
    host_bytes_released(std::span<const deepseek_v41_contract::CheckpointHandle>) const {
        return 0;
    }

    std::optional<std::size_t> pause_host_bytes(deepseek_v41_contract::SequenceHandle) const {
        return {};
    }

    std::size_t release_redundant_host(std::span<const deepseek_v41_contract::CheckpointHandle>,
                                       std::optional<deepseek_v41_contract::SequenceHandle> = {}) {
        return 0;
    }

    bool reclaim_capture_reservation(ContextResourceUsage) { return false; }

    bool start_capture(deepseek_v41_contract::SequenceHandle) { return false; }

    bool capture_is_input(deepseek_v41_contract::SequenceHandle) const { return false; }

    std::optional<deepseek_v41_contract::CapturePreparation>
    prepare_capture(deepseek_v41_contract::SequenceHandle) {
        return {};
    }

    void skip_capture(deepseek_v41_contract::SequenceHandle) {}

    deepseek_v41_contract::ContextReclaimPlan
    plan_reclaim(std::span<const deepseek_v41_contract::CheckpointHandle>,
                 std::span<const deepseek_v41_contract::CheckpointHandle>,
                 ContextResourceUsage) const {
        return {};
    }

    std::vector<deepseek_v41_contract::ContextRelease>
    plan_releases(std::span<const deepseek_v41_contract::CheckpointHandle>,
                  std::span<const deepseek_v41_contract::CheckpointHandle>,
                  ContextResourceUsage) const {
        return {};
    }

    bool start_demote(const deepseek_v41_contract::ContextDemotion&) { return false; }

    bool start_pause(deepseek_v41_contract::SequenceHandle, bool, ExecutionTiming* = nullptr);

    // WP5: applies the runtime-option reload described above for `token`; throws on any
    // rejection. Normally reached through reset_memory_peaks().
    void reload_runtime_options(const std::string& token);

private:
    struct Generation;
    std::shared_ptr<Generation> generation_;
    void initialize_generation(const EngineOptions&);
    void persist_expert_state() noexcept;
    void poll_runtime_reload() noexcept;
    std::filesystem::path expert_state_path_;
    std::string expert_identity_;
    bool expert_state_saved_ = false;
    bool profile_            = false;
    bool profile_counters_   = false;
    EngineOptions runtime_engine_options_;
    DeepSeekRecordedEnvironment startup_environment_;
    std::string runtime_reload_token_;
    void require_sequence(deepseek_v41_contract::SequenceHandle) const;
    deepseek_v41_contract::PendingBatch sample_pending(std::span<const float>);
    // One INFERNIX_DEEPSEEK_DSPARK_BATCHED round (deepseek_v41_generation.cpp); nullopt when the
    // controller requires an ordinary decode step.
    std::optional<deepseek_v41_contract::PendingBatch>
    decode_batched_round(std::chrono::steady_clock::time_point round_started,
                         std::size_t remaining);
    const std::uint32_t capacity_;
    const std::uint32_t vocab_size_;
    bool dspark_active_ = false;
    bool dspark_fixed_draft_window_ = false;
    bool dspark_batched_ = false; // INFERNIX_DEEPSEEK_DSPARK_BATCHED
    float dspark_min_confidence_ = 0;   // INFERNIX_DEEPSEEK_DSPARK_MIN_CONFIDENCE
    bool lookup_draft_ = false;         // INFERNIX_DEEPSEEK_LOOKUP_DRAFT
    std::uint32_t lookup_ngram_ = 4;    // INFERNIX_DEEPSEEK_LOOKUP_NGRAM
    std::uint32_t lookup_max_ = 5;      // INFERNIX_DEEPSEEK_LOOKUP_MAX
    std::uint32_t dspark_max_drafts_ = 0; // INFERNIX_DEEPSEEK_DSPARK_MAX_DRAFTS (0: off)
    void apply_speculative_options(const DeepSeekDSparkOptions& options);
    std::uint32_t dspark_draft_tokens_ = 5;
    std::unique_ptr<models::deepseek_v41::DSparkModel> dspark_model_;
    std::unique_ptr<models::deepseek_v41::DSparkProgram> dspark_;
    std::unique_ptr<models::deepseek_v41::Program> native_;
};

struct DeepSeekV41Instance {
    using ModelContract = deepseek_v41_contract::RuntimeTypes;

    std::unique_ptr<models::deepseek_v41::Model> model;
    models::deepseek_v41::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<DeepSeekV41Program> program;

    DeepSeekV41Instance(std::unique_ptr<models::deepseek_v41::Model> source,
                        std::span<DeviceContext* const> devices, const EngineOptions& options);
};

struct ConstructedDeepSeekV41 {
    std::unique_ptr<DeepSeekV41Instance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

[[nodiscard]] ConstructedDeepSeekV41
construct_deepseek_v41(const EngineOptions& options, std::span<DeviceContext* const> devices);

} // namespace infernix::runtime

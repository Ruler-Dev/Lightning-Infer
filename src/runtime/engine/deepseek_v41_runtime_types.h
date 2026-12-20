#pragma once

#include "models/deepseek_v41/frontend/execution_adapter.h"
#include "models/deepseek_v41/program.h"
#include "models/qwen3_5/ngram.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"

#include <array>
#include <utility>

namespace infernix::runtime {
class DeepSeekV41Program;

namespace deepseek_v41_contract {

struct PrefixShortlistKey {
    std::uint64_t tokens                                                    = 0;
    friend bool operator==(PrefixShortlistKey, PrefixShortlistKey) noexcept = default;
};

struct PreparedContextCache {
    std::optional<std::string> session_key;
    bool update_session_index = false;
};

struct RequestBasePlan {
    std::vector<TokenId> tokens;
    runtime::ResolvedExecutionOptions options;
    runtime::RequestPlanSummary facts;
    PreparedContextCache cache;

    const runtime::RequestPlanSummary& summary() const noexcept { return facts; }

    const PreparedContextCache& context_cache() const noexcept { return cache; }

    std::vector<std::uint32_t> capture_frontiers() const { return {}; }

    std::optional<PrefixShortlistKey> prefix_shortlist_key(std::uint32_t frontier) const noexcept {
        if (frontier > tokens.size()) { return {}; }
        std::uint64_t hash = 14695981039346656037ULL;
        for (std::uint32_t position = 0; position < frontier; ++position) {
            hash ^= static_cast<std::uint32_t>(tokens[position]);
            hash *= 1099511628211ULL;
        }
        return PrefixShortlistKey{hash};
    }
};

struct SequenceHandle {
    const void* owner                                               = nullptr;
    std::uint64_t epoch                                             = 0;
    friend bool operator==(SequenceHandle, SequenceHandle) noexcept = default;
};

struct CheckpointHandle {
    const void* owner                                                   = nullptr;
    std::uint32_t index                                                 = 0;
    std::uint64_t generation                                            = 0;
    friend bool operator==(CheckpointHandle, CheckpointHandle) noexcept = default;
};

struct CheckpointMetadata {
    std::uint32_t frontier       = 0;
    runtime::CheckpointRole role = runtime::CheckpointRole::Continuation;
    bool leased                  = false;
};

struct CheckpointSummary {
    PrefixShortlistKey key;
    std::uint32_t frontier       = 0;
    runtime::CheckpointRole role = runtime::CheckpointRole::Continuation;
    bool leased                  = false;

    runtime::ContextResourceUsage evictable_resources;
};

struct SourceCandidate {
    std::optional<CheckpointHandle> checkpoint;
    std::uint32_t reused_tokens = 0;
    runtime::PrefillWork remaining_work;
    std::vector<runtime::ContextTransferRequirement> transfers;
    bool consume_source = false;
    bool take_private   = false;
    bool move_state     = false;
    bool move_history   = false;
    bool split_state    = false;
    bool backup_state   = false;

    std::vector<CheckpointHandle> private_points;

    std::vector<CheckpointHandle> retired_points;

    std::optional<models::deepseek_v41::ProgramState> prefix_state;
    PrefixReusePath reuse_path = PrefixReusePath::Checkpoint;
};

struct BindingReservation {
    bool reserved          = false;
    bool source_valid      = true;
    bool capacity_possible = true;
    runtime::ContextResourceUsage shortage;
    std::vector<CheckpointHandle> retired_points;
    std::optional<CheckpointHandle> consumed_source;

    explicit operator bool() const noexcept { return reserved; }
};

struct ContextRelease {
    std::vector<CheckpointHandle> sources;
    runtime::ContextResourceUsage released;
};

struct ContextDemotion : ContextRelease {
    std::size_t host_bytes = 0;
};

struct ContextDemotionBatch {
    bool append(const ContextDemotion&) { return false; }

    bool covers(const ContextRelease&) const { return false; }

    std::optional<ContextDemotion> finish() const { return {}; }
};

struct ContextReclaimPlan {
    std::vector<ContextDemotion> demotions;
    std::vector<ContextRelease> releases;

    ContextDemotionBatch begin_kv_batch(runtime::ContextResourceUsage) const { return {}; }

    std::uint64_t recovery_loss(std::span<const CheckpointHandle>,
                                std::span<const CheckpointHandle>) const {
        return 0;
    }
};

struct ResumeState {
    bool has_snapshot() const noexcept { return false; }

    std::optional<CheckpointHandle> snapshot_handle() const noexcept { return {}; }

    std::uint32_t frontier() const noexcept { return 0; }
};
enum class ExecutionUnitKind : std::uint8_t { Prefill, Replay, Decode, Control, Normalize };

struct ExecutionUnit {
    SequenceHandle sequence;
    ExecutionUnitKind kind = ExecutionUnitKind::Decode;

    std::uint32_t tokens = 0;
};

class PendingBatch {
public:
    PendingBatch() noexcept = default;
    ~PendingBatch()         = default;

    PendingBatch(PendingBatch&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          transaction_(std::exchange(other.transaction_, 0)), rows_(other.rows_),
          row_count_(std::exchange(other.row_count_, 0)), tokens_(other.tokens_),
          row_counts_(other.row_counts_), row_stride_(other.row_stride_), timing_(other.timing_),
          constraint_failed_(other.constraint_failed_) {
        other.tokens_     = {};
        other.row_counts_ = {};
        other.row_stride_ = 0;
        other.timing_     = {};
    }

    PendingBatch& operator=(PendingBatch&&)      = delete;
    PendingBatch(const PendingBatch&)            = delete;
    PendingBatch& operator=(const PendingBatch&) = delete;

    [[nodiscard]] std::size_t row_count() const noexcept { return row_count_; }

    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return tokens_; }

    [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept { return row_counts_; }

    [[nodiscard]] std::uint32_t row_stride() const noexcept { return row_stride_; }

    [[nodiscard]] bool constraint_failed(std::size_t row) const {
        return constraint_failed_.at(row);
    }

    [[nodiscard]] runtime::ExecutionTiming execution_timing() const noexcept { return timing_; }

public:
    const void* owner_         = nullptr;
    std::uint64_t transaction_ = 0;
    std::array<SequenceHandle, kMaximumConcurrency> rows_{};
    std::size_t row_count_ = 0;
    std::span<const TokenId> tokens_;
    std::span<const std::int32_t> row_counts_;
    std::uint32_t row_stride_ = 0;
    runtime::ExecutionTiming timing_;
    std::array<bool, kMaximumConcurrency> constraint_failed_{};
};

struct PrefillProgress {
    runtime::BeginSummary summary;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete                         = false;
    runtime::ExecutionTiming timing;
    std::optional<PendingBatch> pending;
    bool capture_ready = false;
    std::optional<PromptReadout> readout;
};

struct CommitRowResult {
    runtime::CommitDisposition disposition = runtime::CommitDisposition::Active;
    GenerationTimings timings;
    SpeculativeStats speculative;

    struct SpeculativeCounters {
        std::uint64_t rounds          = 0;
        std::uint64_t drafted_tokens  = 0;
        std::uint64_t accepted_tokens = 0;
        std::uint64_t fallback_steps  = 0;
    } speculative_counters;
};

struct CommitResult {
    std::array<CommitRowResult, kMaximumConcurrency> rows{};
    std::array<bool, kMaximumConcurrency> capture_ready{};
    std::size_t row_count = 0;
    runtime::ExecutionTiming timing;
};

struct DiscardResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    std::size_t row_count         = 0;
};

struct FinishResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
    std::vector<ConstrainedDraw> constrained_draws;
    std::optional<CheckpointHandle> checkpoint;
};

struct AbortResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
};

struct ReplayProgress {
    bool capture_ready             = false;
    std::uint32_t processed_tokens = 0;
    bool complete                  = false;
    runtime::ExecutionTiming timing;
};

struct CapturePreparation {
    std::uint32_t frontier = 0;
    bool reserved          = false;
    runtime::ContextResourceUsage shortage;
    std::size_t host_bytes = 0;
};
enum class ContextOperationKind : std::uint8_t { Bind, Capture, Demote, Pause };

struct ContextProgress {
    ContextOperationKind kind = ContextOperationKind::Bind;
    bool advanced             = false;
    bool complete             = false;
    bool published            = false;
    std::optional<SequenceHandle> sequence;
    std::optional<ResumeState> paused;
    bool replaying = false;
    std::vector<CheckpointHandle> private_points;
    std::vector<CheckpointHandle> retired_checkpoints;
    std::vector<CheckpointHandle> captured_checkpoints;
    std::vector<runtime::ContextTransferObservation> transfers;
    runtime::ContextOperationCounts operations;
    std::optional<GenerationTimings> request_timings;
    SpeculativeStats request_speculative;
};

struct PhysicalUsageSnapshot {
    runtime::ContextResourceUsage occupied;
    runtime::ContextResourceUsage capacity;
    std::size_t host_reserved_bytes      = 0;
    std::size_t host_peak_occupied_bytes = 0;
    std::uint32_t host_state_slots       = 0;
    std::size_t host_kv_bytes            = 0;
};

struct RuntimeTypes {
    using Frontend          = models::deepseek_v41::Frontend;
    using PreparedPrompt    = models::deepseek_v41::PreparedPrompt;
    using OutputSession     = models::deepseek_v41::OutputSession;
    using PublishedOutput   = models::deepseek_v41::PublishedOutput;
    using NgramArchive      = models::qwen3_5::NgramArchive;
    using CacheSessionKey   = std::string;
    using Program           = runtime::DeepSeekV41Program;
    using RequestBasePlan   = deepseek_v41_contract::RequestBasePlan;
    using SequenceHandle    = deepseek_v41_contract::SequenceHandle;
    using CheckpointHandle  = deepseek_v41_contract::CheckpointHandle;
    using CheckpointSummary = deepseek_v41_contract::CheckpointSummary;
    using SourceCandidate   = deepseek_v41_contract::SourceCandidate;
    using ResumeState       = deepseek_v41_contract::ResumeState;
    using ExecutionUnit     = deepseek_v41_contract::ExecutionUnit;
    using ExecutionUnitKind = deepseek_v41_contract::ExecutionUnitKind;
    using ContextProgress   = deepseek_v41_contract::ContextProgress;
    using PendingBatch      = deepseek_v41_contract::PendingBatch;
    using PrefillProgress   = deepseek_v41_contract::PrefillProgress;
    using ReplayProgress    = deepseek_v41_contract::ReplayProgress;
    using CommitResult      = deepseek_v41_contract::CommitResult;
    using DiscardResult     = deepseek_v41_contract::DiscardResult;
    using FinishResult      = deepseek_v41_contract::FinishResult;
    using AbortResult       = deepseek_v41_contract::AbortResult;
};

} // namespace deepseek_v41_contract
} // namespace infernix::runtime

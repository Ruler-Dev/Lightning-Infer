#include "runtime/engine/deepseek_v41_instance.h"

#include "models/deepseek_v41/prefix_state_cache.h"
#include "runtime/engine/deepseek_v41_sampling.h"
#include "runtime/engine/deepseek_v41_profile.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <random>
#include <stdexcept>

namespace infernix::runtime {
namespace contract = deepseek_v41_contract;
namespace native   = models::deepseek_v41;

struct DeepSeekV41Program::Generation {
    explicit Generation(const EngineOptions& options)
        : chunk(options.prefill_chunk),
          cache_bytes(options.context_cache.enabled
                          ? options.context_cache.host_capacity_bytes.value_or(512ULL << 20)
                          : 0),
          cache(cache_bytes, 8) {}

    std::uint32_t chunk;
    std::size_t cache_bytes;
    native::PrefixStateCache<native::ProgramState> cache;
    std::optional<contract::RequestBasePlan> binding;
    contract::SourceCandidate source;
    contract::RequestBasePlan base;
    contract::SequenceHandle sequence;
    std::uint64_t epoch       = 0;
    std::uint64_t transaction = 0;
    bool active               = false;
    bool pending              = false;
    bool finishable           = false;
    std::uint32_t frontier    = 0;
    std::uint32_t reused      = 0;
    std::uint32_t generated   = 0;
    std::uint64_t profile_decode_tokens = 0, profile_decode_bytes = 0;
    std::vector<std::uint32_t> frequencies;
    std::mt19937_64 random;
    std::array<TokenId, 1> sampled{};
    std::array<std::int32_t, 1> counts{1};
    GenerationTimings timings;
};

void DeepSeekV41Program::initialize_generation(const EngineOptions& options) {
    generation_ = std::make_shared<Generation>(options);
}

DeepSeekV41Program::~DeepSeekV41Program() { persist_expert_state(); }

contract::RequestBasePlan
DeepSeekV41Program::plan_request(native::PreparedPrompt&& prompt,
                                 const ResolvedExecutionOptions& options) {
    const auto tokens = prompt.token_ids();
    if (tokens.empty() || tokens.size() > capacity_) {
        throw std::invalid_argument("DeepSeek prompt exceeds its resident lane capacity");
    }
    if (!options.constraint.empty() || !options.readout_tokens.empty()) {
        throw std::invalid_argument(
            "DeepSeek generation does not support token constraints or prompt readout");
    }
    validate_deepseek_sampling(options.sampling);
    contract::RequestBasePlan base;
    base.tokens.assign(tokens.begin(), tokens.end());
    for (const auto token : tokens) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= vocab_size_) {
            throw std::invalid_argument("DeepSeek prompt token is outside its vocabulary");
        }
    }
    base.options                    = options;
    base.options.allow_prefix_reuse = options.allow_prefix_reuse && prompt.prefix_reuse_allowed();
    const auto available            = capacity_ - static_cast<std::uint32_t>(tokens.size()) + 1;
    base.facts = {.prompt_tokens           = static_cast<std::uint32_t>(tokens.size()),
                  .requested_output_tokens = options.requested_output_tokens,
                  .effective_output_tokens = (std::min)(available, options.requested_output_tokens),
                  .effective_limit_reason  = options.requested_output_tokens > available
                                                 ? FinishReason::ContextCapacity
                                                 : FinishReason::OutputLimit,
                  .publish_continuation    = false};
    return base;
}

std::optional<contract::SourceCandidate>
DeepSeekV41Program::inspect_source(const contract::RequestBasePlan& base,
                                   std::optional<contract::CheckpointHandle> checkpoint, bool,
                                   std::span<const contract::CheckpointHandle>,
                                   std::span<const contract::CheckpointHandle>) const {
    if (checkpoint) { return {}; }
    contract::SourceCandidate source;
    if (base.options.allow_prefix_reuse) {
        if (auto match = generation_->cache.lookup(base.tokens, native_->attention_profile())) {
            source.reused_tokens = match->reused_tokens;
        }
    }
    source.reuse_path = source.reused_tokens ? PrefixReusePath::Checkpoint : PrefixReusePath::Root;
    source.remaining_work = make_prefill_work(
        source.reused_tokens, base.tokens.size() - source.reused_tokens, 0, 0, generation_->chunk);
    return source;
}

contract::BindingReservation DeepSeekV41Program::start_binding(
    const contract::RequestBasePlan& base, LaneId lane, const contract::SourceCandidate& source,
    contract::ResumeState* resume, contract::ExecutionUnitKind, std::uint32_t) {
    auto& state = *generation_;
    if (lane.value != 0 || resume) {
        throw std::invalid_argument(
            "DeepSeek native execution supports one resident lane without preemption");
    }
    if (state.active || state.binding) {
        return {.reserved = false, .shortage = {.state_slots = 1}};
    }
    if (source.checkpoint || source.reused_tokens >= base.tokens.size()) {
        return {.reserved = false, .source_valid = false};
    }
    std::optional<native::ProgramState> protected_state;
    if (source.reused_tokens) {
        auto match = state.cache.lookup(base.tokens, native_->attention_profile());
        if (!match || match->reused_tokens != source.reused_tokens) {
            return {.reserved = false, .source_valid = false};
        }
        protected_state = std::move(match->state);
    }
    state.source              = source;
    state.source.prefix_state = std::move(protected_state);
    state.binding             = base;
    return {.reserved = true};
}

contract::ContextProgress DeepSeekV41Program::poll_context(CancellationFlagView cancellation) {
    auto& state = *generation_;
    if (!state.binding) { throw std::logic_error("DeepSeek has no pending binding"); }
    contract::ContextProgress result;
    result.advanced = true;
    result.complete = true;
    if (cancellation.requested()) {
        state.binding.reset();
        state.source = {};
        return result;
    }
    state.frequencies.assign(vocab_size_, 0);
    for (const auto token : state.binding->tokens) { ++state.frequencies.at(token); }
    if (state.source.prefix_state) {
        native_->restore_state(*state.source.prefix_state);
    } else {
        native_->reset();
    }
    state.base = std::move(*state.binding);
    state.binding.reset();
    state.reused    = state.source.reused_tokens;
    state.source    = {};
    state.frontier  = state.reused;
    state.generated = 0;
    state.random.seed(state.base.options.sampling.seed);
    state.timings = {};
    state.pending = state.finishable = false;
    state.sequence                   = {this, ++state.epoch};
    state.active                     = true;
    result.published                 = true;
    result.sequence                  = state.sequence;
    return result;
}

bool DeepSeekV41Program::has_context_transaction() const noexcept {
    return generation_->binding.has_value();
}

bool DeepSeekV41Program::context_blocks(contract::SequenceHandle) const noexcept {
    return has_context_transaction();
}

void DeepSeekV41Program::require_sequence(contract::SequenceHandle sequence) const {
    if (!generation_->active || sequence != generation_->sequence) {
        throw std::logic_error("DeepSeek stale execution sequence");
    }
}

ResourceReservation
DeepSeekV41Program::reserve_units(std::span<const contract::ExecutionUnit> units) {
    if (units.size() != 1) {
        throw std::logic_error("DeepSeek requires a singleton execution unit");
    }
    require_sequence(units.front().sequence);
    return {.reserved = true};
}

contract::PendingBatch DeepSeekV41Program::sample_pending(std::span<const float> logits) {
    auto& state = *generation_;
    if (state.pending || logits.size() != vocab_size_) {
        throw std::logic_error("DeepSeek pending transaction or logits mismatch");
    }
    state.sampled[0] = sample_deepseek_logits(logits, state.base.options.sampling,
                                              state.frequencies, state.random);
    contract::PendingBatch batch;
    batch.owner_       = this;
    batch.transaction_ = ++state.transaction;
    batch.rows_[0]     = state.sequence;
    batch.row_count_   = 1;
    batch.tokens_      = state.sampled;
    batch.row_counts_  = state.counts;
    batch.row_stride_  = 1;
    state.pending      = true;
    return batch;
}

contract::PrefillProgress DeepSeekV41Program::advance_prefill(contract::SequenceHandle sequence,
                                                              ExecutionTiming* failed,
                                                              TokenMaskProvider* masks) {
    require_sequence(sequence);
    auto& state = *generation_;
    if (state.pending || state.frontier >= state.base.tokens.size() ||
        (masks && masks->constrained(0))) {
        throw std::logic_error("DeepSeek invalid prefill transaction");
    }
    ExecutionTimingRecorder recorder(ExecutionTimingPhase::Submit, failed);
    const auto prompt_tokens  = static_cast<std::uint32_t>(state.base.tokens.size());
    const bool capture_prefix = state.cache_bytes && state.base.options.allow_prefix_reuse;
    const auto boundary =
        capture_prefix && state.frontier < prompt_tokens - 1 ? prompt_tokens - 1 : prompt_tokens;
    const auto count = (std::min)(state.chunk, boundary - state.frontier);
    auto logits      = native_->prefill(
        std::span<const TokenId>(state.base.tokens).subspan(state.frontier, count));
    state.frontier += count;
    contract::PrefillProgress progress;
    progress.summary = {.prompt_tokens        = state.base.facts.prompt_tokens,
                        .reused_prompt_tokens = state.reused,
                        .prefix_reuse_path =
                            state.reused ? PrefixReusePath::Checkpoint : PrefixReusePath::Root};
    progress.processed_prompt_tokens = count;
    progress.complete                = state.frontier == state.base.tokens.size();
    if (capture_prefix && !progress.complete) {
        try {
            const auto snapshot = native_->save_state();
            state.cache.capture(std::span<const TokenId>(state.base.tokens).first(state.frontier),
                                snapshot, native_->attention_profile());
        } catch (const std::bad_alloc&) {
        } catch (const native::ProgramStateCapacityError&) {}
    }
    if (progress.complete) {
        progress.pending.emplace(sample_pending(logits));
        if (profile_) { emit_deepseek_v41_profile(*native_, "prefill"); }
    }
    progress.timing = recorder.finish();
    state.timings.prefill_seconds += progress.timing.elapsed_ns() * 1e-9;
    if (progress.pending) { progress.pending->timing_ = progress.timing; }
    return progress;
}

contract::PendingBatch
DeepSeekV41Program::decode(std::span<const contract::SequenceHandle> sequences,
                           std::span<const RoundBudget> budgets, ExecutionTiming* failed,
                           TokenMaskProvider* masks) {
    if (sequences.size() != 1 || budgets.size() != 1 || !budgets[0].generated_tokens_remaining) {
        throw std::logic_error("DeepSeek decode requires one nonempty output budget");
    }
    require_sequence(sequences[0]);
    auto& state = *generation_;
    if (!state.generated || state.pending || state.finishable || (masks && masks->constrained(0))) {
        throw std::logic_error("DeepSeek invalid decode transaction");
    }
    ExecutionTimingRecorder recorder(ExecutionTimingPhase::Submit, failed);
    const auto read_before = profile_ ? native_->expert_read_bytes() : 0;
    auto logits   = native_->step(state.sampled[0]);
    if (profile_) {
        state.profile_decode_bytes += native_->expert_read_bytes() - read_before;
        ++state.profile_decode_tokens;
        std::fprintf(stderr,
                     "expert_decode_read_bytes=%llu decode_tokens=%llu request=%llu\n",
                     static_cast<unsigned long long>(state.profile_decode_bytes),
                     static_cast<unsigned long long>(state.profile_decode_tokens),
                     static_cast<unsigned long long>(state.epoch));
        std::fflush(stderr);
    }
    auto batch    = sample_pending(logits);
    batch.timing_ = recorder.finish();
    state.timings.decode_seconds += batch.timing_.elapsed_ns() * 1e-9;
    state.timings.decode_share_seconds = state.timings.decode_seconds;
    return batch;
}

contract::CommitResult DeepSeekV41Program::commit(contract::PendingBatch&& pending,
                                                  std::span<const CommitDecision> decisions,
                                                  CommitObservation, ExecutionTiming*) {
    auto& state = *generation_;
    if (pending.owner_ != this || pending.transaction_ != state.transaction || !state.pending ||
        pending.row_count_ != 1 || decisions.size() != 1 || pending.rows_[0] != state.sequence ||
        decisions[0].accepted_tokens > 1) {
        throw std::logic_error("DeepSeek pending commit invariant mismatch");
    }
    const auto& decision = decisions[0];
    if ((decision.prefix_execution_split_after &&
         *decision.prefix_execution_split_after != decision.accepted_tokens) ||
        (!decision.terminal && !decision.cancelled && !decision.failed &&
         !decision.accepted_tokens)) {
        throw std::logic_error("DeepSeek unsupported execution split or empty active commit");
    }
    contract::CommitResult result;
    result.row_count = 1;
    auto& row        = result.rows[0];
    row.timings      = state.timings;
    if (decision.cancelled || decision.failed) {
        row.disposition = decision.cancelled ? CommitDisposition::CancelledReleased
                                             : CommitDisposition::FailedReleased;
        state.active    = false;
    } else {
        if (decision.accepted_tokens) {
            ++state.frequencies.at(state.sampled[0]);
            ++state.generated;
        }
        state.finishable = decision.terminal;
        row.disposition =
            decision.terminal ? CommitDisposition::Finishable : CommitDisposition::Active;
    }
    pending.owner_     = nullptr;
    pending.row_count_ = 0;
    state.pending      = false;
    return result;
}

contract::DiscardResult
DeepSeekV41Program::abort_pending(contract::PendingBatch&& pending) noexcept {
    auto& state = *generation_;
    if (pending.owner_ != this || pending.transaction_ != state.transaction || !state.pending ||
        pending.row_count_ != 1) {
        return {};
    }
    pending.owner_     = nullptr;
    pending.row_count_ = 0;
    state.pending      = false;
    return {.status = ConsumeStatus::Consumed, .row_count = 1};
}

contract::FinishResult DeepSeekV41Program::finish(contract::SequenceHandle sequence) noexcept {
    auto& state = *generation_;
    if (!state.active || sequence != state.sequence || state.pending) { return {}; }
    state.active = false;
    if (profile_) { emit_deepseek_v41_profile(*native_); }
    return {.status = ConsumeStatus::Consumed, .timings = state.timings};
}

contract::AbortResult DeepSeekV41Program::abort(contract::SequenceHandle sequence) noexcept {
    auto& state = *generation_;
    if (!state.active || sequence != state.sequence) { return {}; }
    state.active = state.pending = false;
    return {.status = ConsumeStatus::Consumed, .timings = state.timings};
}

void DeepSeekV41Program::fail_all_cleanup() noexcept {
    auto& state  = *generation_;
    state.active = state.pending = false;
    state.binding.reset();
    state.source = {};
}

void DeepSeekV41Program::shutdown_cleanup() noexcept {
    fail_all_cleanup();
    generation_->cache.clear();
    persist_expert_state();
}

bool DeepSeekV41Program::recover_after_failure(bool discard_history) {
    fail_all_cleanup();
    if (discard_history) { generation_->cache.clear(); }
    native_->reset();
    return true;
}

contract::PhysicalUsageSnapshot DeepSeekV41Program::physical_usage() const noexcept {
    contract::PhysicalUsageSnapshot result;
    result.capacity.state_slots = 1;
    result.occupied.state_slots = generation_->active || generation_->binding ? 1 : 0;
    result.capacity.host_bytes  = generation_->cache_bytes;
    result.occupied.host_bytes  = generation_->cache.stats().bytes;
    return result;
}

contract::ReplayProgress DeepSeekV41Program::advance_replay(contract::SequenceHandle,
                                                            ExecutionTiming*) {
    throw std::logic_error("DeepSeek single resident lane does not support replay");
}

ExecutionTiming DeepSeekV41Program::append_forced_tokens(
    std::span<const contract::SequenceHandle>, std::span<const TokenId>, std::uint32_t,
    std::span<const std::optional<std::uint32_t>>, ExecutionTiming*) {
    throw std::invalid_argument(
        "DeepSeek native generation does not support forced control suffixes");
}

contract::CheckpointMetadata
DeepSeekV41Program::checkpoint_metadata(contract::CheckpointHandle) const {
    throw std::logic_error("DeepSeek has no scheduler-owned checkpoint handle");
}

contract::PrefixShortlistKey DeepSeekV41Program::checkpoint_key(contract::CheckpointHandle,
                                                                std::uint32_t) const {
    throw std::logic_error("DeepSeek has no scheduler-owned checkpoint key");
}

bool DeepSeekV41Program::start_pause(contract::SequenceHandle, bool, ExecutionTiming*) {
    throw std::logic_error("DeepSeek single resident lane cannot be preempted");
}

} // namespace infernix::runtime

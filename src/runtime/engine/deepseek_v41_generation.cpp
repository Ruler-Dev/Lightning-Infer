#include "runtime/engine/deepseek_v41_instance.h"

#include "models/deepseek_v41/prefix_state_cache.h"
#include "models/deepseek_v41/dspark_decode.h"
#include "runtime/engine/deepseek_v41_sampling.h"
#include "runtime/engine/deepseek_v41_profile.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <exception>
#include <limits>
#include <random>
#include <stdexcept>

namespace infernix::runtime {
namespace contract = deepseek_v41_contract;
namespace native   = models::deepseek_v41;

struct DeepSeekV41Program::Generation {
    struct FrontierLogits {
        std::vector<float> values;
        std::uint32_t position = 0;
    };

    struct PendingProfile {
        std::uint64_t read_before = 0;
        std::uint32_t produced_count = 0;
        std::uint64_t request = 0;
    };

    struct PhaseProfile {
        native::DsparkDecodeCounters controller_begin;
        double target_restore_replay_seconds = 0;
        double snapshot_pending_seconds = 0;
        double synchronize_drafter_seconds = 0;
        std::uint64_t batched_rounds = 0;
        // Batched rounds drafted by prompt lookup (INFERNIX_DEEPSEEK_LOOKUP_DRAFT), and DSpark
        // drafts dropped by the confidence cutoff (INFERNIX_DEEPSEEK_DSPARK_MIN_CONFIDENCE).
        std::uint64_t lookup_rounds = 0, lookup_drafted = 0, lookup_accepted = 0;
        std::uint64_t confidence_cut = 0;
    };

    struct ScopedPhaseTimer {
        double* seconds;
        std::chrono::steady_clock::time_point started =
            seconds ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        ~ScopedPhaseTimer() noexcept {
            if (seconds) {
                *seconds += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - started).count();
            }
        }
    };

    struct PendingState {
        native::ProgramRollbackState target;
        native::DSparkProgramState draft;
        std::mt19937_64 random;
        std::array<std::mt19937_64, 6> random_after;
        TokenId anchor = 0;
        bool anchor_fed = false;
        bool anchor_already_fed = false;
        bool outputs_fed = false;
        // Batched round (INFERNIX_DEEPSEEK_DSPARK_BATCHED): the anchor and every emitted token
        // but the last are fed; the last emitted token is the next round's unfed anchor.
        bool folded = false;
        bool decode = false;
        std::size_t draws = 0;
        native::DsparkDecodeResult speculative;
        FrontierLogits next_logits;
    };

    Generation(const EngineOptions& options, native::Program& program,
               native::DSparkProgram* draft_program, std::uint32_t draft_tokens)
        : chunk(options.prefill_chunk),
          cache_bytes(options.context_cache.enabled
                          ? options.context_cache.host_capacity_bytes.value_or(512ULL << 20)
                          : 0),
          cache(cache_bytes, 8), target(program), drafter(draft_program), controller(draft_tokens) {}

    // The drafter takes part in this request (DSpark active); prompt lookup alone needs none.
    bool drafter_live() const noexcept { return drafter && drafter_active; }

    void snapshot_pending(bool decode) {
        if (!proposals_active || publication) { return; }
        ScopedPhaseTimer timer{profile_enabled ? &phase_profile.snapshot_pending_seconds : nullptr};
        PendingState pending;
        pending.target = target.save_rollback_state();
        if (drafter_live()) { pending.draft = drafter->save_state(); }
        pending.random = random;
        pending.anchor = last_sampled;
        pending.anchor_already_fed = sampled_already_fed;
        pending.decode = decode;
        publication.emplace(std::move(pending));
    }

    void synchronize_drafter() {
        if (!drafter_live()) { return; }
        const auto position = target.position();
        if (position && drafter->position() == position) { return; }
        ScopedPhaseTimer timer{profile_enabled ? &phase_profile.synchronize_drafter_seconds : nullptr};
        const auto taps = target.dspark_taps();
        const auto end = std::uint64_t(taps.begin) + taps.tokens;
        if (!taps.tokens || end != target.position() ||
            taps.values.size() % taps.tokens != 0) {
            throw std::logic_error("DeepSeek DSpark requires settled target hidden taps");
        }
        auto begin = drafter->position();
        if (begin < taps.begin || begin > end) {
            drafter->seed_rebase(taps.begin, taps.values, taps.tokens);
            return;
        }
        if (begin < end) {
            const auto width = taps.values.size() / taps.tokens;
            drafter->seed(begin, std::span<const float>(taps.values).subspan(
                                     std::size_t(begin - taps.begin) * width),
                          static_cast<std::uint32_t>(end - begin));
        }
    }

    void restore_pending(std::size_t accepted, bool retain_anchor) {
        cached_logits = {};
        if (!publication) { return; }
        auto& pending = *publication;
        std::exception_ptr failure;
        try { target.restore_rollback_state(pending.target); }
        catch (...) { failure = std::current_exception(); }
        try { if (drafter_live()) { drafter->restore_state(pending.draft); } }
        catch (...) { if (!failure) { failure = std::current_exception(); } }
        random = accepted ? pending.random_after.at(accepted - 1) : pending.random;
        if (failure) {
            std::rethrow_exception(failure);
        }
        if (retain_anchor && pending.anchor_fed) { target.step(pending.anchor); }
        if (pending.outputs_fed) {
            for (std::size_t index = 0; index < accepted; ++index) {
                target.step(sampled[index]);
            }
        } else if (pending.folded && accepted && retain_anchor) {
            for (std::size_t index = 0; index + 1 < accepted; ++index) {
                target.step(sampled[index]);
            }
        }
        sampled_already_fed = accepted ? pending.outputs_fed : pending.anchor_already_fed;
        last_sampled = accepted ? sampled[accepted - 1] : pending.anchor;
        if (drafter_live() && retain_anchor && (pending.anchor_fed || accepted)) {
            synchronize_drafter();
        }
    }

    void finalize_pending_profile() noexcept {
        if (!pending_profile) { return; }
        profile_decode_bytes += target.expert_read_bytes() - pending_profile->read_before;
        profile_decode_tokens += pending_profile->produced_count;
        const auto& counters = controller.counters();
        const auto& begin = phase_profile.controller_begin;
        // Controller rounds of this request (committed or not) and their per-round split:
        // draft, verify (the batched pass or the per-column verification), rollback (target
        // truncation or restore/replay, the appended step of the classic round, drafter restore
        // and seeding). round = from the round's start (anchor step of the classic round
        // included) to its end.
        const auto rounds = counters.rounds - begin.rounds;
        const auto per_round = [&](double seconds) {
            return rounds ? 1e3 * seconds / static_cast<double>(rounds) : 0.0;
        };
        const auto emitted = counters.emitted - begin.emitted;
        // Per draft position this request: proposals and accepted proposals ("a/b/c/d/e"); the
        // conditional acceptance at position i is accepted[i] / proposed[i].
        const auto positions = [](const auto& now, const auto& then) {
            std::string text;
            for (std::size_t index = 0; index < now.size(); ++index) {
                if (index) { text += '/'; }
                text += std::to_string(now[index] - then[index]);
            }
            return text;
        };
        std::fprintf(stderr,
                     "expert_decode_read_bytes=%llu decode_tokens=%llu request=%llu "
                     "spec_rounds=%llu spec_drafted=%llu spec_accepted=%llu spec_fallback=%llu "
                     "spec_draft_seconds_request_cumulative=%.6f "
                     "spec_verify_seconds_request_cumulative=%.6f "
                     "spec_round_seconds_request_cumulative=%.6f "
                     "spec_target_restore_replay_seconds_request_cumulative=%.6f "
                     "spec_snapshot_pending_seconds_request_cumulative=%.6f "
                     "spec_synchronize_drafter_seconds_request_cumulative=%.6f "
                     "spec_rollback_seconds_request_cumulative=%.6f spec_controller_rounds=%llu "
                     "spec_controller_drafted=%llu spec_controller_accepted=%llu "
                     "spec_emitted=%llu spec_tokens_per_round=%.4f spec_ms_per_round=%.3f "
                     "spec_draft_ms_per_round=%.3f spec_verify_ms_per_round=%.3f "
                     "spec_rollback_ms_per_round=%.3f spec_batched_rounds=%llu "
                     "spec_proposed_at=%s spec_accepted_at=%s spec_lookup_rounds=%llu "
                     "spec_lookup_drafted=%llu spec_lookup_accepted=%llu "
                     "spec_confidence_cut=%llu\n",
                     static_cast<unsigned long long>(profile_decode_bytes),
                     static_cast<unsigned long long>(profile_decode_tokens),
                     static_cast<unsigned long long>(pending_profile->request),
                     static_cast<unsigned long long>(speculative.rounds),
                     static_cast<unsigned long long>(speculative.drafted_tokens),
                     static_cast<unsigned long long>(speculative.accepted_tokens),
                     static_cast<unsigned long long>(speculative.fallback_steps),
                     counters.draft_seconds - begin.draft_seconds,
                     counters.verify_seconds - begin.verify_seconds,
                     counters.round_seconds - begin.round_seconds,
                     phase_profile.target_restore_replay_seconds,
                     phase_profile.snapshot_pending_seconds,
                     phase_profile.synchronize_drafter_seconds,
                     counters.rollback_seconds - begin.rollback_seconds,
                     static_cast<unsigned long long>(rounds),
                     static_cast<unsigned long long>(counters.drafted - begin.drafted),
                     static_cast<unsigned long long>(counters.accepted - begin.accepted),
                     static_cast<unsigned long long>(emitted),
                     rounds ? static_cast<double>(emitted) / static_cast<double>(rounds) : 0.0,
                     per_round(counters.round_seconds - begin.round_seconds),
                     per_round(counters.draft_seconds - begin.draft_seconds),
                     per_round(counters.verify_seconds - begin.verify_seconds),
                     per_round(counters.rollback_seconds - begin.rollback_seconds),
                     static_cast<unsigned long long>(phase_profile.batched_rounds),
                     positions(counters.proposed_at, begin.proposed_at).c_str(),
                     positions(counters.accepted_at, begin.accepted_at).c_str(),
                     static_cast<unsigned long long>(phase_profile.lookup_rounds),
                     static_cast<unsigned long long>(phase_profile.lookup_drafted),
                     static_cast<unsigned long long>(phase_profile.lookup_accepted),
                     static_cast<unsigned long long>(phase_profile.confidence_cut));
        std::fflush(stderr);
        pending_profile.reset();
    }

    void discard_pending() {
        cached_logits = {};
        if (publication) {
            restore_pending(0, false);
            publication.reset();
        }
        if (pending_profile) { pending_profile->produced_count = 0; }
        finalize_pending_profile();
    }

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
    std::array<TokenId, 6> sampled{};
    std::array<std::int32_t, 1> counts{1};
    GenerationTimings timings;
    native::Program& target;
    native::DSparkProgram* drafter = nullptr;
    native::DsparkDecodeController controller;
    bool profile_enabled = false;
    PhaseProfile phase_profile;
    bool proposals_active = false;
    bool drafter_active = false;
    // Prompt and committed tokens of the active request (prompt-lookup drafting).
    std::vector<TokenId> history;
    TokenId last_sampled = 0;
    bool sampled_already_fed = false;
    std::optional<PendingProfile> pending_profile;
    std::optional<PendingState> publication;
    FrontierLogits cached_logits;
    SpeculativeStats speculative;
};

void DeepSeekV41Program::initialize_generation(const EngineOptions& options) {
    generation_ = std::make_shared<Generation>(options, *native_, dspark_.get(),
                                                dspark_draft_tokens_);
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
    state.sampled_already_fed = false;
    state.publication.reset();
    state.cached_logits = {};
    if (state.drafter) { state.drafter->reset(); }
    state.drafter_active = dspark_ && dspark_active_;
    state.proposals_active = (state.drafter_active || (lookup_draft_ && dspark_batched_)) &&
                             state.base.options.sampling.temperature == 0;
    state.history.assign(state.base.tokens.begin(), state.base.tokens.end());
    state.speculative = {};
    state.profile_enabled = profile_;
    state.phase_profile = {state.controller.counters()};
    if (state.proposals_active) {
        state.speculative.backend = SpeculativeBackend::DSpark;
        state.speculative.enabled = true;
        state.speculative.draft_window = dspark_draft_tokens_;
        state.speculative.accepted_per_position.assign(dspark_draft_tokens_, 0);
    }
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
    state.snapshot_pending(false);
    try {
        state.sampled[0] = sample_deepseek_logits(logits, state.base.options.sampling,
                                                  state.frequencies, state.random);
        // INFERNIX_DEEPSEEK_TRACE_MARGIN=1: top-2 logit margin per sampled token (gate diagnosis).
        static const bool trace_margin = [] {
            const char* v = std::getenv("INFERNIX_DEEPSEEK_TRACE_MARGIN");
            return v != nullptr && v[0] == '1';
        }();
        if (trace_margin) {
            std::size_t a = 0, b = 1;
            if (logits[b] > logits[a]) std::swap(a, b);
            for (std::size_t i = 2; i < logits.size(); ++i) {
                if (logits[i] > logits[a]) { b = a; a = i; }
                else if (logits[i] > logits[b]) { b = i; }
            }
            std::fprintf(stderr, "deepseek_margin token=%u top1=%zu top2=%zu margin=%.6f\n",
                         static_cast<unsigned>(state.sampled[0]), a, b, logits[a] - logits[b]);
        }
        if (state.publication) {
            state.publication->random_after[0] = state.random;
            state.publication->draws = 1;
        }
    } catch (...) {
        state.discard_pending();
        throw;
    }
    state.counts[0] = 1;
    contract::PendingBatch batch;
    batch.owner_       = this;
    batch.transaction_ = ++state.transaction;
    batch.rows_[0]     = state.sequence;
    batch.row_count_   = 1;
    batch.tokens_      = std::span<const TokenId>(state.sampled).first(1);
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
        // Prompt-adaptive expert placement (ProgramToggles::expert_replace_alpha); placement only.
        const auto replaced = native_->replace_experts(state.base.facts.effective_output_tokens);
        if (replaced.enabled) {
            std::fprintf(stderr,
                         "deepseek_expert_replace reason=%s prompt_tokens=%.0f max_tokens=%u "
                         "before=%.1f cv_after=%.1f target_after=%.1f saving_ms=%.3f "
                         "copy_ms_est=%.1f wanted=%u moved=%u failed=%u bytes=%llu seconds=%.3f\n",
                         replaced.reason, replaced.prompt_tokens,
                         static_cast<unsigned>(state.base.facts.effective_output_tokens),
                         replaced.before, replaced.cv_after, replaced.target_after,
                         replaced.saving_ms_per_token, replaced.copy_ms_estimate, replaced.wanted,
                         replaced.moved, replaced.failed,
                         static_cast<unsigned long long>(replaced.bytes), replaced.seconds);
        }
        progress.pending.emplace(sample_pending(logits));
        if (profile_) { emit_deepseek_v41_profile(*native_, "prefill"); }
    }
    progress.timing = recorder.finish();
    state.timings.prefill_seconds += progress.timing.elapsed_ns() * 1e-9;
    if (progress.pending) { progress.pending->timing_ = progress.timing; }
    return progress;
}

// One batched DSpark round (INFERNIX_DEEPSEEK_DSPARK_BATCHED). The target sits at position Q
// with the anchor (the last emitted token) unfed and the drafter seeded through Q - 1. The
// drafter proposes k tokens from the anchor (block at Q, the same proposals as after feeding
// it), one verification pass feeds [anchor, d1..dk] at Q..Q+k and returns k + 1 logit rows,
// selection accepts a prefix, and the target keeps exactly the fed columns of the emitted
// tokens (Program::retain_verified, no replay); the round's last token stays unfed.
std::optional<contract::PendingBatch>
DeepSeekV41Program::decode_batched_round(std::chrono::steady_clock::time_point round_started,
                                         std::size_t remaining) {
    auto& state = *generation_;
    if (!state.publication) {
        throw std::logic_error("DeepSeek DSpark batched round without a pending publication");
    }
    auto& publication = *state.publication;
    publication.folded = true;
    if (!remaining) { throw std::logic_error("DeepSeek DSpark output budget exhausted"); }
    state.synchronize_drafter();
    using PolicyState = std::pair<std::mt19937_64, std::size_t>;
    struct TargetCheckpoint {
        native::ProgramRollbackState state;
    };
    native::DsparkDecodeCallbacks<TargetCheckpoint, native::DSparkProgramState, PolicyState>
        callbacks;
    callbacks.supports_batch_verification = true;
    callbacks.supports_policy = true;
    // Lookup proposes as many tokens as it finds; the adaptive length then applies to DSpark only.
    callbacks.fixed_draft_window = dspark_fixed_draft_window_ || lookup_draft_;
    callbacks.anchor_in_verification = true;
    bool lookup_round = false;
    const auto anchor = state.last_sampled;
    const auto base_position = native_->position();
    std::vector<TokenId> columns;
    bool verify_started = false, verified = false, recorded = false;
    callbacks.snapshot_target = [&] { return TargetCheckpoint{publication.target}; };
    callbacks.restore_target = [&](const TargetCheckpoint& checkpoint, std::size_t keep) {
        const auto& snapshot = checkpoint.state;
        if (!verify_started && native_->position() == snapshot.position()) { return; }
        if (verified && keep == columns.size() &&
            native_->position() == snapshot.position() + columns.size()) {
            return;
        }
        Generation::ScopedPhaseTimer timer{state.profile_enabled
            ? &state.phase_profile.target_restore_replay_seconds : nullptr};
        if (verified && recorded && keep && keep < columns.size() &&
            native_->position() == snapshot.position() + columns.size()) {
            native_->retain_verified(static_cast<std::uint32_t>(keep));
            return;
        }
        native_->restore_rollback_state(snapshot);
        for (std::size_t index = 0; index < keep; ++index) { native_->step(columns.at(index)); }
    };
    callbacks.snapshot_draft = [&] {
        if (!state.drafter_live()) { return native::DSparkProgramState{}; }
        return publication.draft.position() == state.drafter->position()
                   ? publication.draft : state.drafter->save_state();
    };
    callbacks.restore_draft = [&](const native::DSparkProgramState& snapshot) {
        if (state.drafter_live()) { state.drafter->restore_state(snapshot); }
    };
    callbacks.snapshot_policy = [&] { return PolicyState{state.random, publication.draws}; };
    callbacks.restore_policy = [&](const PolicyState& snapshot) {
        state.random = snapshot.first;
        publication.draws = snapshot.second;
    };
    callbacks.draft = [&](std::size_t maximum) {
        if (dspark_max_drafts_) {
            maximum = (std::min<std::size_t>)(maximum, dspark_max_drafts_);
        }
        if (!maximum) { return std::vector<std::int32_t>{}; }
        if (lookup_draft_ && !state.history.empty() && state.history.back() == anchor) {
            auto found = native::dspark_lookup_draft(state.history, lookup_ngram_,
                                                     (std::min)(lookup_ngram_, 3U),
                                                     (std::min<std::size_t>)(maximum, lookup_max_));
            if (!found.empty()) {
                lookup_round = true;
                return found;
            }
        }
        if (!state.drafter_live()) { return std::vector<std::int32_t>{}; }
        if (lookup_draft_ && !dspark_fixed_draft_window_) {
            maximum = state.controller.choose_draft_length(maximum);
        }
        auto proposed = state.drafter->draft(anchor, static_cast<std::uint32_t>(maximum), false);
        if (proposed.block_position != native_->position()) {
            throw std::logic_error("DeepSeek DSpark batched anchor/tap alignment mismatch");
        }
        const auto keep = native::dspark_confident_prefix(proposed.confidence,
                                                          dspark_min_confidence_);
        if (keep < proposed.tokens.size()) {
            state.phase_profile.confidence_cut += proposed.tokens.size() - keep;
            proposed.tokens.resize(keep);
        }
        return std::move(proposed.tokens);
    };
    callbacks.verify_batch = [&](std::span<const TokenId> drafts) {
        verify_started = true;
        publication.anchor_fed = true;
        columns.assign(1, anchor);
        columns.insert(columns.end(), drafts.begin(), drafts.end());
        native::DsparkVerification result;
        if (columns.size() == 1) {
            result.next_logits.push_back(native_->step(anchor));
        } else {
            auto rows = native_->verify_columns(columns);
            recorded = true;
            for (auto& row : rows) { result.next_logits.push_back(std::move(row)); }
        }
        verified = true;
        return result;
    };
    callbacks.select = [&](std::span<const float> row, std::span<const TokenId> prefix) {
        auto counts = state.frequencies;
        for (const auto token : prefix) { ++counts.at(token); }
        if (publication.draws != prefix.size() || prefix.size() >= 6) {
            throw std::logic_error("DeepSeek DSpark sampling prefix mismatch");
        }
        const auto token = sample_deepseek_logits(row, state.base.options.sampling, counts,
                                                  state.random);
        publication.random_after[prefix.size()] = state.random;
        ++publication.draws;
        return token;
    };
    callbacks.synchronize_draft = [&](std::span<const TokenId>) { state.synchronize_drafter(); };
    const auto pre_round_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - round_started).count();
    auto result = state.controller.run(callbacks,
        {base_position, capacity_, remaining, static_cast<TokenId>(vocab_size_)},
        pre_round_seconds);
    if (result.stop == native::DsparkStop::OrdinaryDecodeRequired) { return std::nullopt; }
    if (result.tokens.empty() || result.tokens.size() > state.sampled.size() ||
        result.tokens.size() != publication.draws ||
        native_->position() != base_position + result.tokens.size()) {
        throw std::logic_error("DeepSeek DSpark produced an invalid pending extent");
    }
    ++state.phase_profile.batched_rounds;
    if (lookup_round) {
        ++state.phase_profile.lookup_rounds;
        state.phase_profile.lookup_drafted += result.drafted;
        state.phase_profile.lookup_accepted += result.accepted;
    }
    state.counts[0] = static_cast<std::int32_t>(result.tokens.size());
    std::copy(result.tokens.begin(), result.tokens.end(), state.sampled.begin());
    publication.outputs_fed = false;
    publication.speculative = std::move(result);
    contract::PendingBatch batch;
    batch.owner_ = this;
    batch.transaction_ = ++state.transaction;
    batch.rows_[0] = state.sequence;
    batch.row_count_ = 1;
    batch.tokens_ = std::span<const TokenId>(state.sampled).first(state.counts[0]);
    batch.row_counts_ = state.counts;
    batch.row_stride_ = static_cast<std::uint32_t>(state.counts[0]);
    state.pending = true;
    return batch;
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
    if (!state.generated || state.generated >= state.base.facts.effective_output_tokens ||
        state.pending || state.finishable || (masks && masks->constrained(0))) {
        throw std::logic_error("DeepSeek invalid decode transaction");
    }
    ExecutionTimingRecorder recorder(ExecutionTimingPhase::Submit, failed);
    const auto read_before = profile_ ? native_->expert_read_bytes() : 0;
    std::vector<float> logits;
    std::optional<contract::PendingBatch> speculative_batch;
    if (state.proposals_active) {
        const auto round_started = std::chrono::steady_clock::now();
        auto cached_logits = std::move(state.cached_logits);
        state.cached_logits = {};
        // Batched round: the unfed anchor is verified with its drafts in one pass.
        const bool folded = dspark_batched_ && !state.sampled_already_fed &&
                            native_->position() < capacity_;
        state.snapshot_pending(true);
        try {
            if (folded) {
                const auto remaining = (std::min)(budgets[0].generated_tokens_remaining,
                    state.base.facts.effective_output_tokens - state.generated);
                if (auto batch = decode_batched_round(round_started, remaining)) {
                    speculative_batch.emplace(std::move(*batch));
                }
            } else if (!state.sampled_already_fed) {
                state.publication->anchor_fed = true;
                logits = native_->step(state.last_sampled);
            } else if (cached_logits.position == native_->position() &&
                       cached_logits.values.size() == vocab_size_) {
                logits = std::move(cached_logits.values);
            } else {
                logits = native_->current_logits();
            }
            auto remaining = (std::min)(budgets[0].generated_tokens_remaining,
                state.base.facts.effective_output_tokens - state.generated);
            if (!remaining) { throw std::logic_error("DeepSeek DSpark output budget exhausted"); }
            if (!folded && state.drafter_live() && native_->position() < capacity_) {
                state.synchronize_drafter();
                using PolicyState = std::pair<std::mt19937_64, std::size_t>;
                struct TargetCheckpoint {
                    native::ProgramRollbackState state;
                    const std::uint64_t* round_identity = nullptr;
                    std::uint64_t mutation_epoch = 0;
                };
                std::uint64_t target_mutation_epoch = 0;
                native::DsparkDecodeCallbacks<TargetCheckpoint,
                    native::DSparkProgramState, PolicyState> callbacks;
                callbacks.supports_batch_verification = true;
                callbacks.supports_policy = true;
                callbacks.fixed_draft_window = dspark_fixed_draft_window_;
                callbacks.initial_logits = logits;
                std::vector<TokenId> verified_drafts;
                bool verify_started = false;
                bool verified_complete = false;
                bool append_attempted = false;
                callbacks.snapshot_target = [&] {
                    auto snapshot = state.publication->anchor_already_fed
                                        ? state.publication->target : native_->save_rollback_state();
                    return TargetCheckpoint{std::move(snapshot), &target_mutation_epoch,
                                            target_mutation_epoch};
                };
                callbacks.restore_target = [&](const TargetCheckpoint& checkpoint,
                                                std::size_t prefix) {
                    const auto& snapshot = checkpoint.state;
                    if (prefix == 0 && !verify_started && !append_attempted && snapshot &&
                        checkpoint.round_identity == &target_mutation_epoch &&
                        checkpoint.mutation_epoch == target_mutation_epoch &&
                        native_->position() == snapshot.position()) {
                        return;
                    }
                    if (verified_complete && !append_attempted && prefix > 0 &&
                        prefix == verified_drafts.size() &&
                        native_->position() == snapshot.position() + prefix) {
                        return;
                    }
                    Generation::ScopedPhaseTimer timer{state.profile_enabled
                        ? &state.phase_profile.target_restore_replay_seconds : nullptr};
                    ++target_mutation_epoch;
                    native_->restore_rollback_state(snapshot);
                    for (std::size_t index = 0; index < prefix; ++index) {
                        ++target_mutation_epoch;
                        native_->step(verified_drafts.at(index));
                    }
                };
                callbacks.snapshot_draft = [&] {
                    return state.publication->draft.position() == state.drafter->position()
                               ? state.publication->draft : state.drafter->save_state();
                };
                callbacks.restore_draft = [&](const native::DSparkProgramState& snapshot) {
                    state.drafter->restore_state(snapshot);
                };
                callbacks.snapshot_policy = [&] {
                    return PolicyState{state.random, state.publication->draws};
                };
                callbacks.restore_policy = [&](const PolicyState& snapshot) {
                    state.random = snapshot.first;
                    state.publication->draws = snapshot.second;
                };
                callbacks.draft = [&](std::size_t maximum) {
                    auto proposed = state.drafter->draft(state.last_sampled,
                                                         static_cast<std::uint32_t>(maximum));
                    if (proposed.block_position + 1 != native_->position()) {
                        throw std::logic_error("DeepSeek DSpark anchor/tap alignment mismatch");
                    }
                    const auto keep = native::dspark_confident_prefix(proposed.confidence,
                                                                      dspark_min_confidence_);
                    if (keep < proposed.tokens.size()) {
                        state.phase_profile.confidence_cut += proposed.tokens.size() - keep;
                        proposed.tokens.resize(keep);
                    }
                    return std::move(proposed.tokens);
                };
                callbacks.verify_batch = [&](std::span<const TokenId> drafts) {
                    verify_started = true;
                    ++target_mutation_epoch;
                    native::DsparkVerification result;
                    verified_drafts.assign(drafts.begin(), drafts.end());
                    if (!drafts.empty()) {
                        auto verified = native_->verify_batch(drafts);
                        for (auto& row : verified) {
                            result.next_logits.push_back(std::move(row));
                        }
                    }
                    verified_complete = true;
                    return result;
                };
                callbacks.select = [&](std::span<const float> row,
                                        std::span<const TokenId> prefix) {
                    auto counts = state.frequencies;
                    for (const auto token : prefix) { ++counts.at(token); }
                    if (state.publication->draws != prefix.size() || prefix.size() >= 6) {
                        throw std::logic_error("DeepSeek DSpark sampling prefix mismatch");
                    }
                    const auto token = sample_deepseek_logits(row, state.base.options.sampling,
                                                               counts, state.random);
                    state.publication->random_after[prefix.size()] = state.random;
                    ++state.publication->draws;
                    return token;
                };
                callbacks.append_target = [&](TokenId token) {
                    append_attempted = true;
                    ++target_mutation_epoch;
                    state.publication->next_logits.values = native_->step(token);
                    state.publication->next_logits.position = native_->position();
                };
                callbacks.synchronize_draft = [&](std::span<const TokenId>) {
                    state.synchronize_drafter();
                };
                const auto pre_round_seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - round_started).count();
                auto result = state.controller.run(callbacks,
                    {native_->position(), capacity_, remaining, static_cast<TokenId>(vocab_size_)},
                    pre_round_seconds);
                if (result.stop != native::DsparkStop::OrdinaryDecodeRequired) {
                    if (result.tokens.empty() || result.tokens.size() > state.sampled.size() ||
                        result.tokens.size() != state.publication->draws) {
                        throw std::logic_error("DeepSeek DSpark produced an invalid pending extent");
                    }
                    state.counts[0] = static_cast<std::int32_t>(result.tokens.size());
                    std::copy(result.tokens.begin(), result.tokens.end(), state.sampled.begin());
                    state.publication->outputs_fed = true;
                    state.publication->speculative = std::move(result);
                    contract::PendingBatch batch;
                    batch.owner_ = this;
                    batch.transaction_ = ++state.transaction;
                    batch.rows_[0] = state.sequence;
                    batch.row_count_ = 1;
                    batch.tokens_ = std::span<const TokenId>(state.sampled).first(state.counts[0]);
                    batch.row_counts_ = state.counts;
                    batch.row_stride_ = static_cast<std::uint32_t>(state.counts[0]);
                    state.pending = true;
                    speculative_batch.emplace(std::move(batch));
                }
            }
            if (!speculative_batch) {
                if (folded) {
                    // The controller declined before touching the target: ordinary step.
                    if (native_->position() != state.publication->target.position()) {
                        throw std::logic_error("DeepSeek DSpark batched fallback moved the target");
                    }
                    state.publication->folded = false;
                    state.publication->anchor_fed = true;
                    logits = native_->step(state.last_sampled);
                }
                speculative_batch.emplace(sample_pending(logits));
            }
        } catch (...) {
            state.discard_pending();
            throw;
        }
    } else {
        logits = native_->step(state.last_sampled);
    }
    auto batch = speculative_batch ? std::move(*speculative_batch) : sample_pending(logits);
    if (profile_) {
        state.pending_profile = Generation::PendingProfile{
            read_before, static_cast<std::uint32_t>(state.counts[0]), state.epoch};
    }
    batch.timing_ = recorder.finish();
    state.timings.decode_seconds += batch.timing_.elapsed_ns() * 1e-9;
    state.timings.decode_share_seconds = state.timings.decode_seconds;
    return batch;
}

contract::CommitResult DeepSeekV41Program::commit(contract::PendingBatch&& pending,
                                                  std::span<const CommitDecision> decisions,
                                                  CommitObservation, ExecutionTiming* failed) {
    auto& state = *generation_;
    if (pending.owner_ != this || pending.transaction_ != state.transaction || !state.pending ||
        pending.row_count_ != 1 || decisions.size() != 1 || pending.rows_[0] != state.sequence ||
        state.counts[0] < 1 || state.counts[0] > static_cast<std::int32_t>(state.sampled.size()) ||
        pending.row_stride_ != static_cast<std::uint32_t>(state.counts[0]) ||
        decisions[0].accepted_tokens > static_cast<std::uint32_t>(state.counts[0])) {
        throw std::logic_error("DeepSeek pending commit invariant mismatch");
    }
    const auto& decision = decisions[0];
    if ((decision.prefix_execution_split_after &&
         (*decision.prefix_execution_split_after == 0 ||
          *decision.prefix_execution_split_after > decision.accepted_tokens)) ||
        (!decision.terminal && !decision.cancelled && !decision.failed &&
         !decision.accepted_tokens)) {
        throw std::logic_error("DeepSeek unsupported execution split or empty active commit");
    }
    contract::CommitResult result;
    result.row_count = 1;
    auto& row        = result.rows[0];
    row.timings      = state.timings;
    row.speculative  = state.speculative;
    const auto accepted = decision.cancelled || decision.failed ? 0U : decision.accepted_tokens;
    state.cached_logits = {};
    if (state.publication && accepted != static_cast<std::uint32_t>(state.counts[0])) {
        ExecutionTimingRecorder recorder(ExecutionTimingPhase::Submit, failed);
        state.restore_pending(accepted, accepted != 0);
        result.timing = recorder.finish();
        if (state.publication->decode) {
            state.timings.decode_seconds += result.timing.elapsed_ns() * 1e-9;
            state.timings.decode_share_seconds = state.timings.decode_seconds;
            row.timings = state.timings;
        }
    }
    if (state.proposals_active && state.publication && state.publication->decode) {
        const auto& round = state.publication->speculative;
        if (state.publication->outputs_fed || state.publication->folded) {
            ++state.speculative.rounds;
            state.speculative.drafted_tokens += round.drafted;
            const auto draft_accepted = (std::min)(round.accepted, std::size_t(accepted));
            state.speculative.accepted_tokens += draft_accepted;
            for (std::size_t index = 0; index < draft_accepted; ++index) {
                ++state.speculative.accepted_per_position[index];
            }
        } else if (state.publication->draws) {
            ++state.speculative.fallback_steps;
        }
        row.speculative.rounds = state.speculative.rounds;
        row.speculative.drafted_tokens = state.speculative.drafted_tokens;
        row.speculative.accepted_tokens = state.speculative.accepted_tokens;
        row.speculative.fallback_steps = state.speculative.fallback_steps;
        std::copy(state.speculative.accepted_per_position.begin(),
                  state.speculative.accepted_per_position.end(),
                  row.speculative.accepted_per_position.begin());
    }
    row.speculative_counters = {state.speculative.rounds, state.speculative.drafted_tokens,
                                state.speculative.accepted_tokens,
                                state.speculative.fallback_steps};
    if (decision.cancelled || decision.failed) {
        row.disposition = decision.cancelled ? CommitDisposition::CancelledReleased
                                             : CommitDisposition::FailedReleased;
        state.active    = false;
    } else {
        for (std::size_t index = 0; index < accepted; ++index) {
            ++state.frequencies.at(state.sampled[index]);
            state.history.push_back(state.sampled[index]);
        }
        state.generated += accepted;
        if (accepted) {
            state.last_sampled = state.sampled[accepted - 1];
            state.sampled_already_fed = state.publication && state.publication->outputs_fed;
        }
        state.finishable = decision.terminal;
        row.disposition =
            decision.terminal ? CommitDisposition::Finishable : CommitDisposition::Active;
    }
    if (accepted == static_cast<std::uint32_t>(state.counts[0]) && state.publication &&
        state.publication->outputs_fed &&
        state.publication->next_logits.position == native_->position() &&
        state.publication->next_logits.values.size() == vocab_size_) {
        state.cached_logits = std::move(state.publication->next_logits);
    }
    if (state.pending_profile) { state.pending_profile->produced_count = accepted; }
    state.finalize_pending_profile();
    pending.owner_     = nullptr;
    pending.row_count_ = 0;
    state.pending      = false;
    state.publication.reset();
    return result;
}

contract::DiscardResult
DeepSeekV41Program::abort_pending(contract::PendingBatch&& pending) noexcept {
    auto& state = *generation_;
    if (pending.owner_ != this || pending.transaction_ != state.transaction || !state.pending ||
        pending.row_count_ != 1) {
        return {};
    }
    try { state.discard_pending(); }
    catch (...) {
        state.active = false;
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
    state.cached_logits = {};
    state.active = false;
    if (profile_) { emit_deepseek_v41_profile(*native_); }
    return {.status = ConsumeStatus::Consumed, .timings = state.timings,
            .speculative = std::move(state.speculative)};
}

contract::AbortResult DeepSeekV41Program::abort(contract::SequenceHandle sequence) noexcept {
    auto& state = *generation_;
    if (!state.active || sequence != state.sequence) { return {}; }
    try { state.discard_pending(); }
    catch (...) {
        state.active = state.pending = false;
        return {};
    }
    state.active = state.pending = false;
    return {.status = ConsumeStatus::Consumed, .timings = state.timings,
            .speculative = std::move(state.speculative)};
}

void DeepSeekV41Program::fail_all_cleanup() noexcept {
    auto& state  = *generation_;
    try { state.discard_pending(); }
    catch (...) {
        state.publication.reset();
        state.pending_profile.reset();
    }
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
    if (generation_->drafter) {
        generation_->drafter->reset();
        generation_->controller = native::DsparkDecodeController(dspark_draft_tokens_);
        generation_->phase_profile = {};
    }
    return true;
}

contract::PhysicalUsageSnapshot DeepSeekV41Program::physical_usage() const noexcept {
    contract::PhysicalUsageSnapshot result;
    result.capacity.state_slots = 1;
    result.occupied.state_slots = generation_->active || generation_->binding ? 1 : 0;
    result.capacity.host_bytes  = generation_->cache_bytes;
    result.occupied.host_bytes  = generation_->cache.stats().bytes;
    const auto logit_bytes = generation_->cached_logits.values.capacity() * sizeof(float);
    result.capacity.host_bytes += logit_bytes;
    result.occupied.host_bytes += logit_bytes;
    if (generation_->publication) {
        const auto& publication = *generation_->publication;
        const auto bytes = publication.target.bytes() + publication.draft.bytes() +
                           sizeof(Generation::PendingState) +
                           publication.next_logits.values.capacity() * sizeof(float);
        result.capacity.host_bytes += bytes;
        result.occupied.host_bytes += bytes;
    }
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

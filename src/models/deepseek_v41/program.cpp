#include "models/deepseek_v41/program.h"
#include "models/deepseek_v41/gguf_relocation.h"
#include "models/deepseek_v41/expert_cpu_cost.h"
#include "models/deepseek_v41/expert_initial_state.h"
#include "models/deepseek_v41/expert_reuse_policy.h"
#include "models/deepseek_v41/finite_guard.h"
#include "models/deepseek_v41/kv_expert_layout.h"

#include "core/read_only_file.h"
#include "core/handoff.h"
#include "core/device_guard.h"
#include "core/host_memory.h"
#include "models/deepseek_v41/compressor.h"
#include "models/deepseek_v41/decode_layer_fast.h"
#include "models/deepseek_v41/prefill_gemm.h"
#include "models/deepseek_v41/attention_op_profile.h"
#include "models/deepseek_v41/engram.h"
#include "models/deepseek_v41/engram_rows.h"
#include "models/deepseek_v41/expert.h"
#include "models/deepseek_v41/expert_state.h"
#include "models/deepseek_v41/expert_host_budget.h"
#include "models/deepseek_v41/cpu/canonical_expert.h"
#include "models/deepseek_v41/cpu/canonical_team.h"
#include "models/deepseek_v41/prefill_plan.h"
#include "models/deepseek_v41/prefill_memory.h"
#include "models/deepseek_v41/prefill_expert_major.h"
#include "models/deepseek_v41/prefill_experts.h"
#include "ops/gguf_decode_fast/projection.h"
#include "ops/gguf_decode_fast/gemv_v2.h"
#include "ops/sparse_mqa/candidate.h"
#include "infernix/ops/block_float_round.h"
#include "infernix/ops/cast.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/latent_compress.h"
#include "infernix/ops/manifold_hyper_connection.h"
#include "infernix/ops/moe_gates.h"
#include "infernix/ops/prefix_topk.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/rotary_tail.h"
#include "infernix/ops/sparse_mqa.h"
#include "infernix/ops/sparse_mqa_prefill.h"
#include "infernix/ops/scalar.h"
#include "infernix/ops/weighted_relu_scores.h"

#include "core/arena.h"
#include "models/deepseek_v41/cpu_lane.h"
#include "models/deepseek_v41/decode_lean.h"
#include "models/deepseek_v41/ds4_experts.h"
#include "models/deepseek_v41/lane_gate.h"
#include "models/deepseek_v41/verification_undo.h"
#include "models/deepseek_v41/verify_lean.h"
#include "ops/manifold_hyper_connection/residual_finite.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <mutex>
#include <new>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace infernix::models::deepseek_v41 {
namespace {

// ---- WP3 helpers: event-timed scopes and the CPU lane thread ---------------------------------

// Restores the caller's current device after recording on `device` (events belong to a device).
class CurrentDevice {
public:
    explicit CurrentDevice(int device) {
        CUDA_CHECK(cudaGetDevice(&previous_));
        if (previous_ != device) {
            CUDA_CHECK(cudaSetDevice(device));
            switched_ = true;
        }
    }
    ~CurrentDevice() noexcept {
        if (switched_) { (void)cudaSetDevice(previous_); }
    }
    CurrentDevice(const CurrentDevice&)            = delete;
    CurrentDevice& operator=(const CurrentDevice&) = delete;

private:
    int previous_  = 0;
    bool switched_ = false;
};

// timed() without host synchronization: each scope records a reused CUDA event pair on the
// segment's stream; collect() waits for the recorded events (once per step/prefill, when the
// device is idle anyway) and adds their stream-elapsed seconds to the scope targets. Durations are
// stream spans: they include host enqueue gaps inside the scope, never other scopes' kernels.
class ScopeEvents {
public:
    explicit ScopeEvents(int device) noexcept : device_(device) {}

    ~ScopeEvents() noexcept {
        if (samples_.empty()) { return; }
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess) { return; }
        if (previous != device_ && cudaSetDevice(device_) != cudaSuccess) { return; }
        for (const auto& sample : samples_) {
            if (sample.begin) { (void)cudaEventDestroy(sample.begin); }
            if (sample.end) { (void)cudaEventDestroy(sample.end); }
        }
        if (previous != device_) { (void)cudaSetDevice(previous); }
    }

    ScopeEvents(const ScopeEvents&)            = delete;
    ScopeEvents& operator=(const ScopeEvents&) = delete;

    template <typename Function>
    void measure(double* first, double* second, cudaStream_t stream, Function&& function) {
        std::size_t index = 0;
        {
            const CurrentDevice device(device_);
            if (used_ == samples_.size()) { samples_.emplace_back(); }
            index        = used_++;
            auto& sample = samples_[index];
            sample.first = first;
            sample.second   = second;
            sample.complete = false;
            if (!sample.begin) { CUDA_CHECK(cudaEventCreate(&sample.begin)); }
            if (!sample.end) { CUDA_CHECK(cudaEventCreate(&sample.end)); }
            CUDA_CHECK(cudaEventRecord(sample.begin, stream));
        }
        ++active_;
        try {
            std::forward<Function>(function)();
        } catch (...) {
            --active_;
            throw;
        }
        --active_;
        const CurrentDevice device(device_);
        CUDA_CHECK(cudaEventRecord(samples_[index].end, stream));
        samples_[index].complete = true;
    }

    bool pending() const noexcept { return used_ != 0; }

    void collect() {
        if (!used_) { return; }
        if (active_) { throw std::logic_error("DeepSeek scope events: collect inside a scope"); }
        const CurrentDevice device(device_);
        for (std::size_t index = 0; index < used_; ++index) {
            auto& sample = samples_[index];
            if (!sample.complete) { continue; }
            CUDA_CHECK(cudaEventSynchronize(sample.end));
            float milliseconds = 0;
            CUDA_CHECK(cudaEventElapsedTime(&milliseconds, sample.begin, sample.end));
            const double seconds = static_cast<double>(milliseconds) * 1e-3;
            if (sample.first) { *sample.first += seconds; }
            if (sample.second) { *sample.second += seconds; }
            sample.complete = false;
        }
        used_ = 0;
    }

    // Forget recorded scopes (after a failed step; the device may be unusable).
    void discard() noexcept {
        for (std::size_t index = 0; index < used_; ++index) { samples_[index].complete = false; }
        used_ = 0;
    }

private:
    struct Sample {
        cudaEvent_t begin = nullptr, end = nullptr;
        double *first = nullptr, *second = nullptr;
        bool complete = false;
    };

    int device_;
    std::vector<Sample> samples_;
    std::size_t used_ = 0, active_ = 0;
};

// ---- end WP3 helpers ---------------------------------------------------------------------------

void add_expert_stats(ExpertCacheStats& target, const ExpertCacheStats& source) {
    target.miss_staged += source.miss_staged;
    target.miss_staged_used += source.miss_staged_used;
    target.miss_stage_dropped += source.miss_stage_dropped;
    target.lookahead_issued += source.lookahead_issued;
    target.lookahead_hits += source.lookahead_hits;
    target.lookahead_wasted_bytes += source.lookahead_wasted_bytes;
    target.miss_wasted_bytes += source.miss_wasted_bytes;
    target.miss_staged_waits += source.miss_staged_waits;
    target.miss_unstaged_reads += source.miss_unstaged_reads;
    target.miss_wait_seconds += source.miss_wait_seconds;
    target.miss_read_seconds += source.miss_read_seconds;
    target.staged_copy_seconds += source.staged_copy_seconds;
    target.requests += source.requests;
    target.device_hits += source.device_hits;
    target.host_hits += source.host_hits;
    target.host_requests += source.host_requests;
    target.host_ready_hits += source.host_ready_hits;
    target.source_loads += source.source_loads;
    target.read_bytes += source.read_bytes;
    target.upload_bytes += source.upload_bytes;
    target.device_capacity += source.device_capacity;
    target.host_capacity += source.host_capacity;
    target.host_pinned_bytes += source.host_pinned_bytes;
    target.host_pageable_bytes += source.host_pageable_bytes;
    target.landing_bytes += source.landing_bytes;
    target.source_seconds += source.source_seconds;
    target.upload_seconds += source.upload_seconds;
    target.wait_seconds += source.wait_seconds;
    target.prefetch_submitted += source.prefetch_submitted;
    target.prefetch_deduplicated += source.prefetch_deduplicated;
    target.prefetch_dropped += source.prefetch_dropped;
    target.prefetch_cancelled += source.prefetch_cancelled;
    target.prefetch_hits += source.prefetch_hits;
    target.prefetch_misses += source.prefetch_misses;
    target.prefetch_reads += source.prefetch_reads;
    target.prefetch_waits += source.prefetch_waits;
    target.prefetch_errors += source.prefetch_errors;
    target.prefetch_queued += source.prefetch_queued;
    target.prefetch_loading += source.prefetch_loading;
    target.prefetch_wait_seconds += source.prefetch_wait_seconds;
    target.promotion_bytes += source.promotion_bytes;
    target.promotion_skipped += source.promotion_skipped;
    target.upload_budget_overrides += source.upload_budget_overrides;
    target.promotion_seconds += source.promotion_seconds;
    target.demotion_bytes += source.demotion_bytes;
    target.demotions += source.demotions;
    target.demotion_denials += source.demotion_denials;
    target.demotion_seconds += source.demotion_seconds;
    target.peer_device_read_bytes += source.peer_device_read_bytes;
    target.peer_device_read_seconds += source.peer_device_read_seconds;
}

Tensor matrix(void* pointer, DType dtype, int width) { return Tensor(pointer, dtype, {width, 1}); }

std::vector<float> frequencies(const TextConfig& config, bool compressed) {
    const double base = compressed ? config.compress_rope_theta : config.rope_theta;
    std::vector<float> result(config.rope_dim / 2);
    const auto correction = [&](double rotations) {
        return config.rope_dim *
               std::log(config.yarn_original / (rotations * 2 * std::numbers::pi)) /
               (2 * std::log(base));
    };
    double low = 0, high = 0;
    if (compressed && config.yarn_original > 0) {
        low  = std::max(std::floor(correction(config.yarn_beta_fast)), 0.0);
        high = std::min(std::ceil(correction(config.yarn_beta_slow)), double(config.rope_dim - 1));
    }
    for (std::size_t index = 0; index < result.size(); ++index) {
        double value = 1 / std::pow(base, double(2 * index) / config.rope_dim);
        if (compressed && config.yarn_original > 0) {
            const double ramp =
                std::clamp((double(index) - low) / std::max(high - low, 1e-3), 0.0, 1.0);
            value = value / config.yarn_factor * ramp + value * (1 - ramp);
        }
        result[index] = static_cast<float>(value);
    }
    return result;
}

Weight record_weight(const StoredMatrix& stored, void* pointer) {
    const auto geometry = weight_geometry(stored.format, QuantLayout::GgufBlocks, stored.shape);
    if (geometry.bytes != stored.bytes) {
        throw std::runtime_error("DeepSeek: invalid expert byte extent");
    }
    const WeightParent parent{geometry, static_cast<const std::byte*>(pointer)};
    return native_weight({geometry.shape, {{&parent, 0, geometry.elements}}});
}

std::size_t workspace_capacity(const Model& model, DeviceContext& device, std::uint32_t context) {
    if (context == 0 || context > model.config().max_position_embeddings ||
        std::none_of(model.segments().begin(), model.segments().end(),
                     [&](const auto& segment) { return segment.device == device.device; })) {
        throw std::invalid_argument("DeepSeek Program: invalid execution device or context");
    }
    device.bind_to_current_thread();
    return 16 * 1024 * 1024;
}

} // namespace

struct ProgramState::Impl {
    struct Segment {
        std::vector<std::byte> carry, metadata;
        std::vector<std::array<std::vector<std::byte>, 5>> layers;
        EngramHasher::History history;
        std::vector<std::uint64_t> hashes;
        std::vector<std::vector<std::int32_t>> predictions;
        std::vector<DSparkTap> dspark_taps;
        bool has_previous = false;
    };

    const Model* model     = nullptr;
    std::uint32_t capacity = 0, position = 0;
    bool attention_fp32 = false;
    bool attention_fp64_partitioned = false;
    bool dspark_taps = false;
    std::uint64_t payload_bytes = 0;
    std::vector<Segment> segments;
};

std::uint32_t ProgramState::position() const noexcept { return impl_ ? impl_->position : 0; }

std::uint64_t ProgramState::bytes() const noexcept { return impl_ ? impl_->payload_bytes : 0; }

struct ProgramRollbackState::Impl {
    struct HostState {
        EngramHasher::History history;
        std::vector<std::uint64_t> hashes;
        std::vector<std::vector<std::int32_t>> route_prediction;
        std::vector<DSparkTap> dspark_taps;
        bool has_previous = false;

        template <typename Source>
        static std::uint64_t estimate(const Source& source) {
            std::uint64_t bytes = sizeof(HostState) + 65536 +
                source.hashes.size() * sizeof(std::uint64_t) +
                source.route_prediction.size() * sizeof(std::vector<std::int32_t>) +
                source.dspark_taps.size() * sizeof(DSparkTap);
            for (const auto& prediction : source.route_prediction) {
                bytes += prediction.size() * sizeof(std::int32_t);
            }
            for (const auto& tap : source.dspark_taps) {
                for (const auto& mean : tap.means) { bytes += mean.size() * sizeof(float); }
            }
            return bytes;
        }
    };

    struct Segment {
        std::vector<std::byte> carry, metadata;
        std::vector<std::array<std::vector<std::byte>, 3>> layers;
        HostState host;
    };

    std::uint32_t position = 0, gemv_v2_mode = 0;
    bool attention_fp32 = false, dspark_taps = false, valid = true;
    bool attention_fp64_partitioned = false;
    std::uint64_t payload_bytes = 0;
    std::vector<Segment> segments;

    static void require_host_memory(const ProgramOptions& options, std::uint64_t bytes) {
        auto reserve = (std::max<std::uint64_t>)(options.experts.host_reserve_bytes, 4ULL << 30);
        for (const auto& segment : options.segment_experts) {
            reserve = std::max(reserve, segment.host_reserve_bytes);
        }
        const auto available = available_host_memory_bytes();
        if (available < reserve || bytes > available - reserve) {
            throw ProgramStateCapacityError(
                "DeepSeek rollback: host reserve would be consumed; available=" +
                std::to_string(available) + " reserve=" + std::to_string(reserve) +
                " requested=" + std::to_string(bytes));
        }
    }
};

std::uint32_t ProgramRollbackState::position() const noexcept {
    return impl_ ? impl_->position : 0;
}

std::uint64_t ProgramRollbackState::bytes() const noexcept {
    return impl_ ? impl_->payload_bytes : 0;
}

ProgramRollbackState::operator bool() const noexcept { return impl_ && impl_->valid; }

struct SegmentExecution {
    using Trace = Program::Trace;
    using Audit = Program::Audit;

    struct LayerState {
        DeviceBuffer window, latents, keys, tail_values, tail_logits;
    };

    struct Coefficients {
        Tensor pre, post, comb;
    };

    const Model& model;
    DeviceContext& device;
    const TextConfig& c;
    DeviceSegment ownership;
    std::uint32_t ordinal;
    DeviceBuffer carry;
    Tensor residual, previous, topk, candidates;
    bool has_previous = false;
    std::vector<std::vector<std::int32_t>> route_prediction;
    std::vector<DSparkTap> dspark_taps;
    DeviceBuffer dspark_device;
    std::uint32_t dspark_begin = 0, dspark_count = 0;
    SegmentExecution* following = nullptr;
    std::uint32_t capacity, next = 0;
    bool poisoned = false;
    Trace trace;
    Audit audit;
    ProgramOptions options;
    ProgramStats counters;
    AttentionOpProfile attention_ops;
    std::unique_ptr<ExpertResidency> residency;
    std::unique_ptr<PinnedHostBuffer> verify_host_buffer;
    std::unique_ptr<CpuMissPolicy> cpu_policy;
    CpuLoadMeter cpu_load_meter;
    std::vector<std::uint64_t> expert_observed_uses;
    std::function<bool(std::uint32_t, std::uint32_t, const Tensor&, Tensor&)> remote_expert;
    std::function<std::vector<std::uint8_t>(std::uint32_t, std::span<const std::int32_t>,
                                             const Tensor&, Tensor&)> remote_expert_batch;
    // WP3: remote_expert_batch split into its residency plan and its execution.
    std::function<std::vector<std::uint8_t>(std::uint32_t, std::span<const std::int32_t>)>
        remote_expert_plan;
    std::function<void(std::uint32_t, std::span<const std::int32_t>, std::span<const std::uint8_t>,
                       const Tensor&, Tensor&)> remote_expert_run;
    // Decode-shaped verification (verify_lean): whether the worker serves an expert of this
    // segment from its VRAM (the decode borrowed-route predicate), and the run of such experts:
    // `rows` packed BF16 input rows (this device) -> the same FP32 rows of `output` (this device),
    // each expert of `experts` once on its rows (rows relative to experts.front().first).
    std::function<bool(std::uint32_t, std::uint32_t)> remote_verify_plan;
    std::function<void(std::uint32_t, std::span<const VerifyLeanPlan::Expert>, std::uint32_t,
                       const void*, float*)> remote_verify_run;
    std::vector<LayerState> layers;
    // Experts lent the unwritten tails of `latents` and `keys` (ExpertCacheOptions::
    // kv_tail_experts). compressed_written: a pass may have written those banks since they were
    // last cleared. kv_high_water: the largest token end reserved since the slots were attached,
    // failed and rolled back passes included; never lowered. No KV row at or above
    // kv_high_water / ratio has been written, and once that end is reserved no slot below it
    // is lent.
    bool kv_tails_attached = false, compressed_written = true;
    std::uint32_t kv_high_water = 0;
    DeviceArena workspace;
    DeviceBuffer metadata{64}, frequency_window, frequency_compressed, expert_device, engram_device;
    // engram_prompt_tile: a tile's packed rows and the row ids 0..n-1 (grown on demand).
    DeviceBuffer engram_tile_rows, engram_tile_ids;
    // Fast decode layer (ProgramToggles::fast_layer): zero-initialized scratch of the fused HC
    // kernel (tickets + collapsed norm values).
    DeviceBuffer fast_hc_scratch;
    // ProgramToggles::fast_layer_check state.
    DeviceBuffer fast_check_words;
    std::uint64_t fast_check_calls = 0;
    bool fast_check_dumped = false;
    EngramRows engram_rows;
    EngramRows::Workspace engram_workspace;
    EngramHasher::History history;
    std::vector<std::uint64_t> hashes;
    std::vector<std::byte> engram_host, expert_host, read_ring;
    std::map<std::size_t, ReadOnlyFile> files;
    std::uint64_t read_bytes = 0;
    Tensor token, position, sequence, count, group_position, compressed_position, source_row, one;
    Tensor row_ids;
    // ---- WP3 state (ProgramToggles) ------------------------------------------------------------
    // Pinned host words of the CPU lane and the device guards, allocated on first use. Layout:
    // routing ids [top_k] | layer input BF16 [hidden] | packed CPU outputs FP32 [hidden, top_k] |
    // first non-finite layer word.
    struct LaneBuffers {
        PinnedHostBuffer host;
        std::int32_t* ids        = nullptr;
        std::uint16_t* input     = nullptr;
        float* outputs           = nullptr;
        std::int32_t* finite     = nullptr;
        explicit LaneBuffers(std::size_t bytes) : host(bytes) {}
    };
    ScopeEvents scope_events{device.device};
    std::unique_ptr<LaneBuffers> lane_storage;
    std::unique_ptr<CpuLaneThread> lane_thread;
    cudaEvent_t route_event = nullptr, cpu_out_event = nullptr, finite_event = nullptr;
    bool cpu_out_pending = false, finite_armed = false, finite_readback = false;
    DeviceBuffer finite_word;
    // VRAM ledger (deepseek_vram_ledger, profile): free device bytes at construction start,
    // before and after the expert pool, the frame headroom used, and once at the first decode step.
    struct VramLedger {
        std::uint64_t start = 0, before_pool = 0, after_pool = 0, frame_headroom = 1ULL << 30;
        bool decode_logged = false;
    };
    mutable VramLedger vram;
    // ---- end WP3 state -------------------------------------------------------------------------
    // ---- source-miss staging and route lookahead (ExpertCacheOptions::miss_prefetch) -----------
    // The predicted routes of lookahead_layer land in lookahead_host (pinned) behind
    // lookahead_event; lookahead_routes[layer] keeps a prediction until the layer's real routing
    // scores it (ProgramStats::route_predictions / route_prediction_hits).
    std::unique_ptr<PinnedHostBuffer> lookahead_host;
    cudaEvent_t lookahead_event       = nullptr;
    std::uint32_t lookahead_layer     = 0;
    bool lookahead_enqueued           = false;
    std::vector<std::vector<std::int32_t>> lookahead_routes;
    // ---- lean decode state (ProgramToggles::lean_decode) ----------------------------------------
    // lean_step: set by Program::step for the duration of one lean step (prefill and verification
    // keep their schedule). Engram rows of the token are staged in engram_stage_host (pinned) and
    // uploaded to engram_stage_device in one copy behind engram_stage_event; engram_staged marks
    // the current token's rows as staged. The logits leave through logits_host behind logits_event.
    bool lean_step = false;
    // ATTENTION_GRAPH (ProgramToggles::attention_graph): a decode layer's pre (HC coefficients),
    // attention and FFN-pre kernels are stream-captured each step and run as one CUDA graph
    // (the same kernels with the same arguments, without per-kernel launch gaps). Per layer a
    // few executable graphs are kept (the compressor runs on some steps only) and updated in
    // place; a topology no kept graph accepts is instantiated.
    bool graph_capture = false;
    std::vector<std::vector<cudaGraphExec_t>> layer_graphs;
    std::uint64_t graph_updates = 0, graph_instantiations = 0, graph_launches = 0;
    EngramStagingLayout engram_stage_layout;
    std::unique_ptr<PinnedHostBuffer> engram_stage_host;
    DeviceBuffer engram_stage_device;
    cudaEvent_t engram_stage_event = nullptr;
    bool engram_stage_pending = false, engram_staged = false;
    // Decode-shaped verification (verify_lean): the column whose staged rows engram() reads.
    std::uint32_t engram_column = 0;
    // Direct Engram reads (ProgramToggles::engram_direct). Decode: engram_direct_start (step start,
    // right after the token's hashes are known) starts the reads of every Engram layer of the
    // segment into its own pinned block; engram() waits for one layer's rows right before that
    // layer's Engram op and uploads that slot (engram_direct_event after each upload).
    struct EngramDirectStage {
        EngramStagingLayout layout;
        bool laid_out = false, active = false, upload_pending = false;
        std::vector<EngramRows::Gather> gathers; // per slot of `layout`
        std::vector<std::uint8_t> uploaded;      // per slot, this token
        // ENGRAM_PROJECT_EARLY: per slot, the rows were projected early into early_keys (this
        // token); engram() of the layer then only gates.
        std::vector<std::uint8_t> projected;
        std::unique_ptr<PinnedHostBuffer> host;
        DeviceBuffer device, early_vectors, early_keys;
        std::uint64_t early = 0; // early projections (counter)
    } engram_direct;
    cudaEvent_t engram_direct_event = nullptr;
    std::chrono::steady_clock::time_point engram_direct_started{}; // engram_direct_start
    std::int32_t engram_token = -1;                // token of the last begin_token
    // Speculative next-token reads (ProgramToggles::engram_spec_layer). Owner side (the segment
    // with the Engram layers): prefetch gathers of the candidates of the running step, resolved
    // at the next step start. Head side (last segment): the early-exit logits.
    struct EngramSpec {
        std::vector<EngramRows::Gather> gathers;
        std::vector<std::int32_t> tokens; // candidate of each gather
        std::vector<std::uint8_t> final;  // issued from the final logits (engram_spec_final)
        // The current token's prefetches (promoted at step start), one per layer at most: begin()
        // does not read their rows again, engram() harvests them before the layer's finish().
        std::vector<EngramRows::Gather> matched;
        std::uint64_t steps = 0, hits = 0, misses = 0, late = 0, dropped = 0;
        std::uint64_t final_steps = 0, final_hits = 0;
        double wait_seconds = 0;
        int last = -1; // last resolved step: 1 hit, 0 miss, -1 no candidates
    } engram_spec;
    DeviceBuffer engram_spec_logits;
    std::unique_ptr<PinnedHostBuffer> engram_spec_host;
    cudaEvent_t engram_spec_event = nullptr;
    bool engram_spec_enqueued     = false;
    bool engram_spec_done         = false; // the early head ran this step (once per step)
    std::function<void(std::uint32_t)> engram_spec_hook; // called at each layer start (head)
    std::function<void(std::uint32_t)> engram_spec_gate_hook; // at a layer's lane gate (head)
    // Prefill (direct): every column's rows of each Engram layer of the segment, read in one
    // batch per layer when the prompt pass starts; engram() takes a column's rows from here when
    // the column's hashes match.
    struct EngramPromptRows {
        std::uint32_t begin = 0, count = 0;
        std::vector<std::uint32_t> layers;
        std::vector<std::vector<std::uint64_t>> rows;  // per layer: count x columns
        std::vector<std::vector<std::byte>> bytes;     // per layer: count x columns rows
        std::vector<EngramRows::Gather> gathers;       // per layer
    } engram_prompt;
    std::unique_ptr<PinnedHostBuffer> logits_host;
    cudaEvent_t logits_event = nullptr;
    // ---- sync-lean decode (ProgramToggles::sync_lean) and the sync profile ---------------------
    // Host blocking sites of a decode step: count, how often the host really blocked, wall seconds.
    // Reset at the start of every profiled step and printed as deepseek_sync_profile.
    enum SyncSite : std::size_t {
        sync_route,         // routing readback of a layer (ffn_pipelined, route_event)
        sync_lane_join,     // host waits for the CPU lane of the layer (lean schedule)
        sync_lane_deferred, // sync-lean: deferred lane join (next routing readback / segment end)
        sync_cpu_out,       // reuse of the pinned CPU outputs (previous upload)
        sync_engram,        // reuse of the pinned Engram staging block (previous upload)
        sync_finite,        // device finite guard word
        sync_logits,        // logits readback
        sync_device,        // whole-stream synchronizations (wait_device: profile collection etc.)
        sync_site_count
    };
    struct SyncProfile {
        std::array<std::uint64_t, sync_site_count> calls{}, blocked{};
        std::array<double, sync_site_count> seconds{};
        double engram_read_seconds = 0, attention_enqueue_seconds = 0, ffn_seconds = 0;
        // Engram rows of the step: host seconds blocked waiting for direct reads, and the
        // workspace counters when the step started (rows / hits / pages of the step).
        double engram_wait_seconds = 0;
        EngramRows::Workspace::Counters engram_before;
        bool engram_started = false; // engram_before was taken (decode steps)
        // Direct decode: host seconds blocked on the first staged Engram layer (layer 1) and on
        // the others (layer 14), and the slack between the step-start issue and layer 1's need.
        double engram_wait_first_seconds = 0, engram_wait_rest_seconds = 0;
        double engram_slack_seconds = 0;
        // Event-timed device spans (event profile only) of the kernels outside the existing
        // attention / shared / routed scopes: Engram + HC coefficients (pre), norm + router +
        // top-k + readbacks + lookahead router (route), the lane gate (device waiting for the
        // CPU lane), and the CPU-output upload + route-order combine (combine).
        double gpu_pre_seconds = 0, gpu_route_seconds = 0, gpu_gate_seconds = 0,
               gpu_combine_seconds = 0;
        std::uint64_t layers = 0, cpu_layers = 0, gated_layers = 0, cpu_routes = 0;
        // Host-mode split upload (CpuMissOptions::host_split_upload): CPU routes sent to the GPU.
        std::uint64_t split_routes = 0;
    } sync_profile;
    // Lane prefetch (ProgramToggles::lane_prefetch) statistics, cumulative (also per step in
    // `step`): predicted routes and how many were real routes; predicted host-tier experts read
    // by the lane and how many became real CPU routes; real CPU routes and how many of them were
    // prefetched; bytes read, lane seconds spent reading, rounds cut short by the join, and host
    // seconds waiting for the prediction to reach the host.
    struct LanePrefetchStats {
        std::uint64_t predictions = 0, prediction_hits = 0, prefetched = 0, prefetch_hits = 0,
                      cpu_routes = 0, cpu_routes_prefetched = 0, bytes = 0, stopped = 0,
                      rounds = 0;
        double lane_seconds = 0, wait_seconds = 0;
        void add(const LanePrefetchStats& other) {
            predictions += other.predictions;
            prediction_hits += other.prediction_hits;
            prefetched += other.prefetched;
            prefetch_hits += other.prefetch_hits;
            cpu_routes += other.cpu_routes;
            cpu_routes_prefetched += other.cpu_routes_prefetched;
            bytes += other.bytes;
            stopped += other.stopped;
            rounds += other.rounds;
            lane_seconds += other.lane_seconds;
            wait_seconds += other.wait_seconds;
        }
    } prefetch_step, prefetch_total;
    // Per-layer decode routing counters (cumulative): tokens, tokens with >= 1 CPU route, CPU
    // routes. Printed as deepseek_layer_host_profile.
    std::vector<std::uint64_t> layer_tokens, layer_cpu_tokens, layer_cpu_routes;
    // The device-side lane gate (lane_gate.h) and the lane job it guards.
    std::unique_ptr<PinnedHostBuffer> gate_host;
    LaneGateWords* gate_words  = nullptr;
    LaneGateWords* gate_device = nullptr;
    std::uint32_t gate_sequence = 0;
    bool gate_pending           = false; // a lane job whose gate is not enqueued yet
    bool gate_checked = false, gate_usable = false; // one-time lane_gate_self_test result
    struct DeferredLane {
        bool pending = false;
        std::uint32_t sequence = 0;
        std::uint64_t work     = 0;
        std::vector<std::array<Weight, 3>> weights;
        std::vector<std::uint32_t> slots;
        std::vector<double> seconds;
        // Decode-shaped verification (verify_lean): job n computes rows[n] packed rows of
        // verify_input starting at row first[n] into the same rows of verify_output; its timing
        // sample has works[n] multiply-adds.
        bool verify = false;
        std::vector<std::uint32_t> first, rows;
        std::vector<std::uint64_t> works;
        const std::uint16_t* verify_input = nullptr;
        float* verify_output = nullptr;
    } deferred_lane;
    // Lane prefetch: the pending deferred job, once published, waits for `ready` and reads
    // `experts` (layer `layer`'s predicted host-tier routes) with the CPU team until `stop` (set
    // by the join). `predicted`/`read` stay until layer `layer`'s routing scores them.
    struct LanePrefetch {
        bool armed          = false; // the pending deferred job prefetches after publishing
        std::uint32_t layer = 0;
        std::vector<std::int32_t> predicted;
        std::vector<std::uint8_t> read; // predicted[i] was handed to the lane
        std::vector<cpu::CanonicalExpertWeights> experts;
        std::atomic<bool> ready{false}, stop{false}, stopped{false};
        std::uint64_t bytes = 0; // lane-written, read after the join
        double seconds      = 0;
    } lane_prefetch;
    bool lane_prefetch_only = false; // the lane runs a prefetch round without a CPU job
    // ---- batched DSpark verification undo (Program::verify_columns, verification_undo.h) -----
    // window: per window layer, verification_max_columns ring rows saved before the pass;
    // tails: per ratio-2 tail layer, verification_max_columns copies of both tail planes taken
    // after each column; histories: Engram history before the pass and after each column.
    struct VerifyUndo {
        bool recording = false, recorded = false;
        std::uint32_t begin = 0, count = 0;
        DeviceBuffer window, tails;
        std::vector<int> window_index, tail_index;
        std::vector<std::uint8_t> tail_written; // per layer: its compressor ran in this pass
        std::size_t window_row = 0, tail_bytes = 0;
        std::vector<EngramHasher::History> histories;
    } verify_undo;

    SegmentExecution(const Model& source, DeviceContext& execution_device, DeviceSegment range,
                     std::uint32_t segment, std::uint32_t context, Trace hook, Audit audit_hook,
                     ProgramOptions execution_options, bool source_service)
        : model(source), device(execution_device), c(source.config()), ownership(range),
          ordinal(segment), route_prediction(c.num_hidden_layers), capacity(context),
          trace(std::move(hook)), audit(std::move(audit_hook)), options(execution_options),
          attention_ops(options.profile_attention_ops, execution_device.device),
          workspace(workspace_capacity(source, execution_device, context)),
          engram_rows(source.storage(), c.engram),
          engram_workspace(c.engram.columns(),
                           static_cast<std::size_t>(options.engram_hot_bytes.value_or(0)),
                           engram_rows.row_bytes()),
          hashes(source.hasher().rows_per_token()),
          engram_host(c.engram.columns() * engram_rows.row_bytes()), read_ring(65 * 4096) {
        options.profile = options.profile || options.profile_attention_ops;
        device.bind_to_current_thread();
        vram.start          = device.free_bytes();
        auto* words         = static_cast<std::int32_t*>(metadata.p);
        token               = Tensor(words, DType::I32, {1});
        position            = Tensor(words + 1, DType::I32, {1});
        sequence            = Tensor(words + 2, DType::I32, {1});
        count               = Tensor(words + 3, DType::I32, {1});
        group_position      = Tensor(words + 4, DType::I32, {1});
        compressed_position = Tensor(words + 5, DType::I32, {1});
        source_row          = Tensor(words + 6, DType::I32, {1});
        one                 = Tensor(words + 7, DType::FP32, {1, 1});
        std::array<std::int32_t, 16> initial{};
        const float unit = 1;
        std::memcpy(&initial[7], &unit, 4);
        metadata.copy_from_host(initial.data(), sizeof(initial));
        std::vector<std::int32_t> ids(c.engram.columns());
        for (std::size_t index = 0; index < ids.size(); ++index) {
            ids[index] = static_cast<int>(index);
        }
        engram_device = DeviceBuffer(engram_host.size() + ids.size() * 4 + 256);
        auto* ids_pointer =
            static_cast<std::byte*>(engram_device.p) + ((engram_host.size() + 255) / 256) * 256;
        engram_device.copy_from_host(ids.data(), ids.size() * 4,
                                     ids_pointer - static_cast<std::byte*>(engram_device.p));
        row_ids             = Tensor(ids_pointer, DType::I32, {static_cast<int>(ids.size()), 1});
        const auto window_f = frequencies(c, false), compressed_f = frequencies(c, true);
        frequency_window     = DeviceBuffer(window_f.size() * 4);
        frequency_compressed = DeviceBuffer(compressed_f.size() * 4);
        frequency_window.copy_from_host(window_f.data(), window_f.size() * 4);
        frequency_compressed.copy_from_host(compressed_f.data(), compressed_f.size() * 4);
        const auto aligned        = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
        const auto residual_bytes = aligned(std::size_t(c.hc_mult) * c.hidden_size * 4);
        const auto previous_bytes = aligned(std::size_t(c.hc_mult) * 4);
        const auto topk_bytes     = aligned(std::size_t(c.index_topk) * 4);
        const auto blocks = (capacity + c.candidate_block_size - 1) / c.candidate_block_size;
        const auto candidate_bytes = aligned(std::size_t((blocks + 31) / 32) * 4);
        carry = DeviceBuffer(residual_bytes + previous_bytes + topk_bytes + candidate_bytes);
        auto* carry_bytes = static_cast<std::byte*>(carry.p);
        residual          = matrix(carry_bytes, DType::FP32, c.hc_mult * c.hidden_size);
        previous          = matrix(carry_bytes + residual_bytes, DType::FP32, c.hc_mult);
        topk = matrix(carry_bytes + residual_bytes + previous_bytes, DType::I32, c.index_topk);
        candidates = matrix(carry_bytes + residual_bytes + previous_bytes + topk_bytes, DType::I32,
                            (blocks + 31) / 32);
        std::vector<bool> needed(c.num_hidden_layers, false);
        for (auto layer = ownership.begin; layer < ownership.end; ++layer) {
            const auto source_layer = c.kv_source_of(layer);
            if (source_layer >= 0) { needed[source_layer] = true; }
        }
        std::size_t largest = 0;
        for (std::uint32_t layer = 0; layer < c.num_hidden_layers; ++layer) {
            LayerState state;
            const bool local = layer >= ownership.begin && layer < ownership.end;
            if (local) {
                state.window = DeviceBuffer(std::size_t(c.head_dim) * c.sliding_window * 2);
            }
            if (c.kv_source[layer] && needed[layer]) {
                state.latents = DeviceBuffer(std::size_t(c.head_dim) * capacity * 2);
                state.keys    = DeviceBuffer(std::size_t(c.index_head_dim) * capacity * 2);
                if (c.compress_ratios[layer] == 2) {
                    state.tail_values = DeviceBuffer(std::size_t(c.head_dim) * 2 * 4);
                    state.tail_logits = DeviceBuffer(state.tail_values.bytes);
                }
            }
            layers.push_back(std::move(state));
            if (local) {
                largest = std::max<std::size_t>(largest, model.storage().expert(layer, 0).bytes());
            }
        }
        vram.before_pool = device.free_bytes();
        if (source_service) {
            if (options.experts.device_auto) {
                std::size_t free = 0, total = 0;
                CUDA_CHECK(cudaMemGetInfo(&free, &total));
                // INFERNIX_DEEPSEEK_EXPERT_FRAME_HEADROOM_MIB (default 1024): VRAM left free
                // beside prefill_headroom_bytes when the automatic expert pool is sized. Decode
                // allocates little after construction; prefill sizes its chunks to the free
                // VRAM (deepseek_prefill_plan), so a smaller headroom means a larger pool and
                // smaller prefill chunks. Capacity only.
                std::uint64_t frame_headroom = 1ULL << 30;
                if (const char* text = std::getenv("INFERNIX_DEEPSEEK_EXPERT_FRAME_HEADROOM_MIB");
                    text && *text) {
                    char* end        = nullptr;
                    const auto value = std::strtoull(text, &end, 10);
                    if (*end || value > 8192) {
                        throw std::invalid_argument(
                            "DeepSeek EXPERT_FRAME_HEADROOM_MIB must be 0..8192");
                    }
                    frame_headroom = value << 20;
                }
                vram.frame_headroom = frame_headroom;
                const auto reserve                     = options.prefill_headroom_bytes;
                if (reserve > std::numeric_limits<std::uint64_t>::max() - frame_headroom ||
                    free <= reserve + frame_headroom) {
                    throw std::runtime_error("DeepSeek: insufficient free VRAM for expert pool");
                }
                options.experts.device_bytes = (free - reserve - frame_headroom) / 256 * 256;
                options.experts.device_auto  = false;
                // INFERNIX_DEEPSEEK_EXPERT_VRAM_PIN_<cuda device>: pin this device's expert
                // pool (placement then no longer depends on the free VRAM at startup). Capped at
                // the automatic budget so a busier GPU cannot run out of memory.
                const auto pin_key =
                    "INFERNIX_DEEPSEEK_EXPERT_VRAM_PIN_" + std::to_string(device.device);
                if (const char* pin = std::getenv(pin_key.c_str()); pin && *pin) {
                    const auto pinned = std::strtoull(pin, nullptr, 10) / 256 * 256;
                    if (pinned > options.experts.device_bytes) {
                        std::fprintf(stderr,
                                     "expert_tier_pin device=%d requested=%llu capped=%llu\n",
                                     device.device, static_cast<unsigned long long>(pinned),
                                     static_cast<unsigned long long>(options.experts.device_bytes));
                    } else if (pinned) {
                        options.experts.device_bytes = pinned;
                    }
                }
            }
            if (options.profile) {
                std::fprintf(stderr,
                             "expert_tier_plan device=%d host_budget=%llu automatic=%d "
                             "free_host=%llu reserve=%llu device_budget=%llu engram_hot=%llu\n",
                             device.device,
                             static_cast<unsigned long long>(options.experts.host_bytes),
                             options.experts.host_auto || options.experts.host_planned_auto,
                             static_cast<unsigned long long>(available_host_memory_bytes()),
                             static_cast<unsigned long long>(options.experts.host_reserve_bytes),
                             static_cast<unsigned long long>(options.experts.device_bytes),
                             static_cast<unsigned long long>(engram_workspace.hot_cache_bytes()));
                std::fflush(stderr);
            }
            residency = std::make_unique<ExpertResidency>(model.storage(), 0, c.num_hidden_layers,
                                                          c.num_experts, device, options.experts);
            if (options.profile) {
                const auto allocated = residency->stats();
                std::fprintf(stderr,
                             "expert_tier_allocated device=%d host_capacity=%llu "
                             "device_capacity=%llu free_host=%llu\n",
                             device.device,
                             static_cast<unsigned long long>(allocated.host_capacity),
                             static_cast<unsigned long long>(allocated.device_capacity),
                             static_cast<unsigned long long>(available_host_memory_bytes()));
                std::fflush(stderr);
            }
        } else {
            expert_device = DeviceBuffer(largest + 512);
            expert_host.resize(largest);
        }
        vram.after_pool = device.free_bytes();
        if (options.cpu_miss.mode != CpuMissMode::disabled) {
            if (!cpu::canonical_projection_avx2_available()) {
                throw std::runtime_error("DeepSeek CPU miss: canonical AVX2 is unavailable");
            }
            auto costs = options.cpu_miss;
            if (costs.pcie_bytes_per_second == 0) {
                costs.pcie_bytes_per_second =
                    std::string_view(device.props.name).find("PRO") != std::string_view::npos
                        ? 3.1e9
                        : 28e9;
            }
            cpu_policy = std::make_unique<CpuMissPolicy>(costs);
            sample_system_cpu_load(cpu_load_meter);
        }
        reset();
    }

    ~SegmentExecution() {
        // A deferred lane job reads deferred_lane and publishes to gate_host (declared after
        // lane_thread, so destroyed before it joins).
        join_deferred_lane_noexcept();
        device.bind_to_current_thread_noexcept();
        cudaStreamSynchronize(device.stream);
        if (kv_tails_attached) {
            // `layers` is destroyed before `residency`, which must not keep frames inside it.
            try {
                log_kv_tails("final");
                residency->retire_kv_tails();
            } catch (...) {}
        }
        drop_layer_graphs();
        for (auto* event : {route_event, cpu_out_event, finite_event, lookahead_event,
                            engram_stage_event, engram_direct_event, engram_spec_event,
                            logits_event,
                            verify_route_event,
                            verify_out_event, verify_logits_event}) {
            if (event) { (void)cudaEventDestroy(event); }
        }
    }

    cudaStream_t stream() const { return device.stream; }

    // ---- WP3: event scopes, host-wait accounting, lane buffers, device finite guard ------------
    bool event_scopes() const noexcept { return options.profile && options.toggles.event_profile; }

    using SyncClock = std::chrono::steady_clock;

    // A device span for the sync profile (event profile only; otherwise just runs `function`).
    template <typename Function>
    void gpu_scope(double& seconds, Function&& function) {
        if (event_scopes() && !graph_capture) {
            scope_events.measure(&seconds, nullptr, stream(), std::forward<Function>(function));
        } else {
            function();
        }
    }

    void note_sync(SyncSite site, SyncClock::time_point started, bool blocked) noexcept {
        ++sync_profile.calls[site];
        sync_profile.blocked[site] += blocked ? 1 : 0;
        sync_profile.seconds[site] +=
            std::chrono::duration<double>(SyncClock::now() - started).count();
    }

    void wait_device() {
        const auto started = SyncClock::now();
        device.synchronize();
        ++counters.host_syncs;
        note_sync(sync_device, started, true);
    }

    void wait_event(cudaEvent_t event) {
        CUDA_CHECK(cudaEventSynchronize(event));
        ++counters.host_syncs;
    }

    // Lean decode: waits for `event` only if it has not completed yet (a completed event costs a
    // query, not a host sync). Returns whether the host had to block.
    bool await_event(cudaEvent_t event) {
        const auto status = cudaEventQuery(event);
        if (status == cudaSuccess) { return false; }
        if (status != cudaErrorNotReady) { CUDA_CHECK(status); }
        (void)cudaGetLastError();
        wait_event(event);
        return true;
    }

    cudaEvent_t make_event() {
        device.bind_to_current_thread();
        cudaEvent_t event = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        return event;
    }

    LaneBuffers& lane_buffers() {
        if (!lane_storage) {
            const auto aligned = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
            const auto ids     = aligned(std::size_t(c.top_k_experts) * 4);
            const auto input   = aligned(std::size_t(c.hidden_size) * 2);
            const auto outputs = aligned(std::size_t(c.hidden_size) * c.top_k_experts * 4);
            device.bind_to_current_thread();
            auto storage    = std::make_unique<LaneBuffers>(ids + input + outputs + 256);
            auto* base      = static_cast<std::byte*>(storage->host.data());
            storage->ids    = reinterpret_cast<std::int32_t*>(base);
            storage->input  = reinterpret_cast<std::uint16_t*>(base + ids);
            storage->outputs = reinterpret_cast<float*>(base + ids + input);
            storage->finite = reinterpret_cast<std::int32_t*>(base + ids + input + outputs);
            if (!route_event) { route_event = make_event(); }
            if (!cpu_out_event) { cpu_out_event = make_event(); }
            if (!finite_event) { finite_event = make_event(); }
            lane_storage = std::move(storage);
        }
        return *lane_storage;
    }

    CpuLaneThread& cpu_lane() {
        if (!lane_thread) { lane_thread = std::make_unique<CpuLaneThread>(); }
        return *lane_thread;
    }

    // ---- sync-lean decode (ProgramToggles::sync_lean) -------------------------------------------
    // A gate that holds the device behind a CPU lane job gives up after this long (WDDM resets a
    // device whose kernel runs ~2 s); the step then fails (check_lane_gate) instead of using the
    // unfinished outputs.
    static constexpr std::uint64_t lane_gate_timeout_ns = 1'000'000'000ULL;

    // Whether a lean layer may leave its CPU lane running behind a device gate: nothing may touch
    // a host frame the lane reads between the lease release and the join (next routing readback
    // or segment end), and the CPU-or-GPU choice of later routes must not depend on the lane's
    // timing samples (host mode, never upload).
    bool sync_lean_ready() const noexcept {
        return lean_step && options.toggles.sync_lean && residency && cpu_policy && !trace &&
               !audit && options.cpu_miss.mode == CpuMissMode::host &&
               !(options.cpu_miss.host_upload_advantage > 0) && !options.experts.prefetch &&
               !options.experts.miss_prefetch && !options.experts.background_promotions;
    }

    // Creates the gate words and checks the gate once on this device (one stream
    // synchronization, first sync-lean layer only). A device where the check fails keeps the
    // lean schedule (reported once on stderr).
    bool lane_gate_usable() {
        if (gate_checked) { return gate_usable; }
        gate_checked = true;
        device.bind_to_current_thread();
        auto host   = std::make_unique<PinnedHostBuffer>(sizeof(LaneGateWords));
        auto* words = new (host->data()) LaneGateWords{};
        gate_device = lane_gate_device_alias(words);
        gate_words  = words;
        gate_host   = std::move(host);
        const auto failure = lane_gate_self_test(gate_words, gate_device, stream());
        gate_usable        = failure.empty();
        if (!gate_usable) {
            std::fprintf(stderr, "deepseek_sync_lean device=%d disabled: lane gate self-test: %s\n",
                         device.device, failure.c_str());
            std::fflush(stderr);
        }
        return gate_usable;
    }

    // One CPU expert of a decode layer: pinned layer input -> pinned output slot `slot` (the
    // lean schedules' lane computation, also used by the deferred lane).
    double cpu_expert_column(const std::array<Weight, 3>& weights_on_host, std::uint32_t slot) {
        const auto hidden = std::size_t(c.hidden_size);
        const std::span<const std::uint16_t> host_input(lane_storage->input, hidden);
        const std::span<float> host_output(lane_storage->outputs + std::size_t(slot) * hidden,
                                           hidden);
        const auto started = std::chrono::steady_clock::now();
        cpu::canonical_expert_avx2(weights_on_host[0], weights_on_host[1], weights_on_host[2],
                                   host_input, host_output, 1, c.swiglu_limit,
                                   options.cpu_miss.workers, options.cpu_miss.fast_blocks);
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }

    // CPU_LAYER_BATCH: the CPU experts of a decode layer in one call (one team round, the input
    // quantized once); every expert's output is bitwise cpu_expert_column's. The call's time is
    // split evenly over the experts (the policy's timing samples).
    void cpu_expert_columns(std::span<const std::array<Weight, 3>> weights,
                            std::span<const std::uint32_t> slots, std::span<double> seconds) {
        const auto hidden = std::size_t(c.hidden_size);
        const std::span<const std::uint16_t> host_input(lane_storage->input, hidden);
        std::vector<cpu::CanonicalExpertJob> jobs;
        jobs.reserve(weights.size());
        for (std::size_t n = 0; n < weights.size(); ++n) {
            jobs.push_back({weights[n][0], weights[n][1], weights[n][2], host_input,
                            std::span<float>(lane_storage->outputs + std::size_t(slots[n]) * hidden,
                                             hidden)});
        }
        const auto started = std::chrono::steady_clock::now();
        cpu::canonical_experts_avx2(jobs, 1, c.swiglu_limit,
                                    {options.cpu_miss.workers, options.cpu_miss.fast_blocks,
                                     cpu::canonical_cpu_default_kernel(),
                                     cpu::canonical_cpu_default_batch_reuse()});
        const auto total =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        for (auto& value : seconds) { value = total / double(seconds.size()); }
    }

    void observe_cpu_seconds(std::uint64_t work, double seconds) {
        counters.cpu_miss_seconds += seconds;
        cpu_policy->observe(work, std::max(seconds, 1e-9));
        counters.calibrated_cpu_gflops = cpu_policy->cpu_gflops();
    }

    // Lane thread: computes the deferred job, then publishes its sequence number to the gate
    // (also when a computation throws; the join rethrows that error).
    void run_deferred_lane(std::uint32_t sequence) {
        {
            struct Publish {
                LaneGateWords& words;
                std::uint32_t sequence;
                ~Publish() { lane_gate_publish(words, sequence); }
            } publish{*gate_words, sequence};
            auto& job = deferred_lane;
            if (job.verify) {
                for (std::size_t n = 0; n < job.weights.size(); ++n) {
                    job.seconds[n] = cpu_expert_rows(job.weights[n], job.verify_input,
                                                     job.verify_output, job.first[n], job.rows[n]);
                }
                return;
            }
            if (options.toggles.cpu_layer_batch && job.weights.size() > 1) {
                cpu_expert_columns(job.weights, job.slots, job.seconds);
                return;
            }
            for (std::size_t n = 0; n < job.weights.size(); ++n) {
                job.seconds[n] = cpu_expert_column(job.weights[n], job.slots[n]);
            }
        }
        // Published: the device runs on (combine, the next layer's attention) while the lane
        // reads the next layer's predicted host experts. Reads only.
        run_lane_prefetch();
    }

    // Lane thread: waits for publish_lane_prefetch, then reads the predicted experts.
    void run_lane_prefetch() {
        auto& ahead = lane_prefetch;
        if (!ahead.armed) { return; }
        // The host releases the round right after its launches; the deadline only guards an
        // error path that never reaches publish_lane_prefetch (the join would wait on it).
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
        while (!ahead.ready.load(std::memory_order_acquire)) {
            if (ahead.stop.load(std::memory_order_acquire) ||
                std::chrono::steady_clock::now() > deadline) {
                return;
            }
            std::this_thread::yield();
        }
        if (ahead.experts.empty() || ahead.stop.load(std::memory_order_acquire)) { return; }
        const auto started = std::chrono::steady_clock::now();
        try {
            ahead.bytes = cpu::canonical_experts_prefetch(ahead.experts, options.cpu_miss.workers,
                                                          &ahead.stop);
        } catch (...) {
            ahead.bytes = 0; // a hint only: never fails the step
        }
        ahead.seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        ahead.stopped.store(ahead.stop.load(std::memory_order_acquire),
                            std::memory_order_relaxed);
    }

    // Decode-shaped verification: one CPU expert on `rows` packed rows (BF16 [hidden, rows] at
    // row `first` of `input`) into the same rows of `output` (FP32), all columns in one call.
    double cpu_expert_rows(const std::array<Weight, 3>& weights_on_host, const std::uint16_t* input,
                           float* output, std::uint32_t first, std::uint32_t rows) {
        const auto hidden   = std::size_t(c.hidden_size);
        const auto elements = std::size_t(rows) * hidden;
        const std::span<const std::uint16_t> host_input(input + std::size_t(first) * hidden,
                                                        elements);
        const std::span<float> host_output(output + std::size_t(first) * hidden, elements);
        const auto started = std::chrono::steady_clock::now();
        cpu::canonical_expert_avx2(weights_on_host[0], weights_on_host[1], weights_on_host[2],
                                   host_input, host_output, rows, c.swiglu_limit,
                                   options.cpu_miss.workers, options.cpu_miss.fast_blocks);
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }

    void check_lane_gate() {
        if (!gate_words) { return; }
        if (const auto sequence = lane_gate_timed_out(*gate_words)) {
            throw std::runtime_error("DeepSeek sync-lean: CPU lane gate " +
                                     std::to_string(sequence) + " timed out");
        }
    }

    // Joins the deferred lane job (rethrows its error) and books its timing samples.
    void join_deferred_lane() {
        if (lane_prefetch_only) {
            // A layer without CPU routes left only a prefetch round on the lane.
            lane_prefetch_only = false;
            lane_prefetch.stop.store(true, std::memory_order_release);
            const auto started = SyncClock::now();
            const bool busy    = cpu_lane().busy();
            cpu_lane().wait();
            note_sync(sync_lane_deferred, started, busy);
            finish_lane_prefetch();
        }
        if (!deferred_lane.pending) { return; }
        deferred_lane.pending = false;
        lane_prefetch.stop.store(true, std::memory_order_release);
        const auto started    = SyncClock::now();
        const bool busy       = cpu_lane().busy();
        cpu_lane().wait();
        note_sync(sync_lane_deferred, started, busy);
        const auto waited = std::chrono::duration<double>(SyncClock::now() - started).count();
        counters.cpu_lane_wait_seconds += waited;
        finish_lane_prefetch();
        check_lane_gate();
        if (deferred_lane.verify) {
            counters.verify_lane_wait_seconds += waited;
            for (std::size_t n = 0; n < deferred_lane.seconds.size(); ++n) {
                observe_cpu_seconds(deferred_lane.works[n], deferred_lane.seconds[n]);
                counters.verify_cpu_seconds += deferred_lane.seconds[n];
            }
            return;
        }
        for (const auto seconds : deferred_lane.seconds) {
            observe_cpu_seconds(deferred_lane.work, seconds);
        }
    }

    void join_deferred_lane_noexcept() noexcept {
        if (lane_prefetch_only) {
            lane_prefetch_only = false;
            lane_prefetch.stop.store(true, std::memory_order_release);
            if (lane_thread) { lane_thread->wait_noexcept(); }
            lane_prefetch.armed = false;
        }
        if (!deferred_lane.pending) { return; }
        deferred_lane.pending = false;
        gate_pending          = false;
        lane_prefetch.stop.store(true, std::memory_order_release);
        if (lane_thread) { lane_thread->wait_noexcept(); }
        lane_prefetch.armed = false;
        lane_prefetch.predicted.clear();
    }

    // ---- lane prefetch (ProgramToggles::lane_prefetch) ------------------------------------------
    bool lane_prefetch_ready() const noexcept {
        return options.toggles.lane_prefetch && sync_lean_ready();
    }

    // After the join: books the lane's prefetch round (the prediction stays for scoring).
    void finish_lane_prefetch() {
        auto& ahead = lane_prefetch;
        if (!ahead.armed) { return; }
        ahead.armed = false;
        prefetch_step.bytes += ahead.bytes;
        prefetch_step.lane_seconds += ahead.seconds;
        prefetch_step.rounds += ahead.bytes ? 1 : 0;
        prefetch_step.stopped += ahead.stopped.load(std::memory_order_relaxed) ? 1 : 0;
        ahead.experts.clear();
    }

    // The deferred job of this layer will prefetch layer + 1 (prediction enqueued by
    // enqueue_lookahead): reset the handoff before the job starts.
    void arm_lane_prefetch(std::uint32_t next_layer) {
        auto& ahead = lane_prefetch;
        ahead.armed = true;
        ahead.layer = next_layer;
        ahead.predicted.clear();
        ahead.read.clear();
        ahead.experts.clear();
        ahead.bytes   = 0;
        ahead.seconds = 0;
        ahead.ready.store(false, std::memory_order_relaxed);
        ahead.stop.store(false, std::memory_order_relaxed);
        ahead.stopped.store(false, std::memory_order_relaxed);
    }

    // Host thread, after this layer's launches: reads the prediction of layer + 1 (the router
    // ran right after this layer's routing readback, so the wait is short), picks the predicted
    // routes that are not in VRAM and whose RAM frame is ready, and releases the lane to read
    // them. Never touches residency state (no lease is kept, no statistic changes).
    void publish_lane_prefetch() {
        auto& ahead = lane_prefetch;
        if (!ahead.armed) { return; }
        if (lookahead_enqueued) {
            const auto started = SyncClock::now();
            CUDA_CHECK(cudaEventSynchronize(lookahead_event));
            prefetch_step.wait_seconds +=
                std::chrono::duration<double>(SyncClock::now() - started).count();
            lookahead_enqueued = false;
            ahead.predicted.resize(c.top_k_experts);
            std::memcpy(ahead.predicted.data(), lookahead_host->data(),
                        ahead.predicted.size() * 4);
            ahead.read.assign(ahead.predicted.size(), 0);
            for (std::size_t n = 0; n < ahead.predicted.size(); ++n) {
                const auto id = ahead.predicted[n];
                if (id < 0 || id >= static_cast<int>(c.num_experts) ||
                    residency->device_resident(ahead.layer, static_cast<std::uint32_t>(id))) {
                    continue;
                }
                if (const auto weights =
                        residency->host_weights_hint(ahead.layer, static_cast<std::uint32_t>(id))) {
                    ahead.experts.push_back({(*weights)[0], (*weights)[1], (*weights)[2]});
                    ahead.read[n] = 1;
                }
            }
        }
        ahead.ready.store(true, std::memory_order_release);
    }

    // At layer `layer`'s real routing (after the join): scores its prediction.
    void score_lane_prefetch(std::uint32_t layer, std::span<const std::int32_t> chosen,
                             std::span<const DecodeRouteKind> kinds) {
        auto& ahead = lane_prefetch;
        for (std::size_t route = 0; route < chosen.size(); ++route) {
            if (kinds[route] != DecodeRouteKind::cpu) { continue; }
            ++prefetch_step.cpu_routes;
            if (ahead.layer != layer || ahead.predicted.empty()) { continue; }
            for (std::size_t n = 0; n < ahead.predicted.size(); ++n) {
                if (ahead.read[n] && ahead.predicted[n] == chosen[route]) {
                    ++prefetch_step.cpu_routes_prefetched;
                    break;
                }
            }
        }
        if (ahead.layer != layer || ahead.predicted.empty()) { return; }
        for (std::size_t n = 0; n < ahead.predicted.size(); ++n) {
            const bool hit = std::find(chosen.begin(), chosen.end(), ahead.predicted[n]) !=
                             chosen.end();
            ++prefetch_step.predictions;
            prefetch_step.prediction_hits += hit;
            prefetch_step.prefetched += ahead.read[n];
            prefetch_step.prefetch_hits += hit && ahead.read[n];
        }
        ahead.predicted.clear();
    }
    // ---- end lane prefetch ----------------------------------------------------------------------

    // Collects event-timed scopes (and deferred attention-op events) once the device is idle.
    void collect_profile() {
        if (!options.profile) { return; }
        if (scope_events.pending() || (options.profile_attention_ops && event_scopes())) {
            device.bind_to_current_thread();
            wait_device();
            scope_events.collect();
            attention_ops.collect_after_sync();
        }
    }

    // Arms the on-device first-non-finite-layer word for one step or prefill segment.
    void arm_finite_check() {
        finite_armed = !trace && options.check_layer_finite &&
                       (options.toggles.device_finite_check || lean_step);
        finite_readback = false;
        if (!finite_armed) { return; }
        if (!finite_word.bytes) { finite_word = DeviceBuffer(256); }
        (void)lane_buffers();
        Tensor word(finite_word.p, DType::I32, {1});
        scalar(word, std::numeric_limits<std::int32_t>::max());
    }

    // Enqueues the copy of the guard word behind this segment's layers (no host wait).
    void enqueue_finite_readback() {
        if (!finite_armed || finite_readback) { return; }
        auto& buffers = lane_buffers();
        CUDA_CHECK(cudaMemcpyAsync(buffers.finite, finite_word.p, 4, cudaMemcpyDeviceToHost,
                                   stream()));
        CUDA_CHECK(cudaEventRecord(finite_event, stream()));
        finite_readback = true;
    }

    // Throws exactly the synchronous check's error for the first non-finite layer, if any.
    void check_finite() {
        if (!finite_armed) { return; }
        device.bind_to_current_thread();
        enqueue_finite_readback();
        const auto started = std::chrono::steady_clock::now();
        bool blocked       = true;
        if (lean_step) {
            blocked = await_event(finite_event);
        } else {
            wait_event(finite_event);
        }
        note_sync(sync_finite, started, blocked);
        finite_armed = finite_readback = false;
        const auto layer = *lane_storage->finite;
        if (options.profile) {
            counters.trace_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        }
        if (layer != std::numeric_limits<std::int32_t>::max()) {
            throw detail::NonfiniteResidual("DeepSeek: nonfinite residual at layer " +
                                            std::to_string(layer));
        }
    }

    // After a failure inside an armed step: report a non-finite residual that preceded it, as the
    // synchronous per-layer check would have thrown first. Returns false when none is known.
    bool finite_failure(std::string& message) noexcept {
        if (!finite_armed || !lane_storage) { return false; }
        try {
            device.bind_to_current_thread();
            CUDA_CHECK(cudaMemcpyAsync(lane_storage->finite, finite_word.p, 4,
                                       cudaMemcpyDeviceToHost, stream()));
            CUDA_CHECK(cudaStreamSynchronize(stream()));
            finite_armed = finite_readback = false;
            const auto layer = *lane_storage->finite;
            if (layer == std::numeric_limits<std::int32_t>::max()) { return false; }
            message = "DeepSeek: nonfinite residual at layer " + std::to_string(layer);
            return true;
        } catch (...) { return false; }
    }
    // ---- end WP3 --------------------------------------------------------------------------------

    template <typename Function>
    void timed(double& seconds, Function&& function) {
        if (!options.profile || graph_capture) {
            function();
            return;
        }
        if (options.toggles.event_profile) {
            scope_events.measure(&seconds, nullptr, stream(), std::forward<Function>(function));
            return;
        }
        device.synchronize();
        const auto started = std::chrono::steady_clock::now();
        function();
        device.synchronize();
        seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }

    Tensor alloc(DType type, int width) { return workspace.alloc(type, {width, 1}); }

    Tensor vector(const std::string& name) const { return model.tensor(name); }

    Tensor frequencies_for(std::uint32_t layer) {
        return Tensor(c.compress_ratios[layer] ? frequency_compressed.p : frequency_window.p,
                      DType::FP32, {static_cast<int>(c.rope_dim / 2)});
    }

    Tensor bank(DeviceBuffer& buffer, int width, int rows, DType type = DType::BF16) {
        return Tensor(buffer.p, type, {width, rows, 1});
    }

    void scalar(Tensor target, std::int32_t value) { ops::set_i32_scalar(target, value, stream()); }

    // ---- experts in the compressed KV tails (ExpertCacheOptions::kv_tail_experts) -------------
    // Lends every compressed bank of this device, mirrored sources included. The sliding window,
    // the compressor tails and the undo buffers are rewritten in place and are never lent.
    void attach_kv_tails() {
        if (kv_tails_attached || !options.experts.kv_tail_experts) { return; }
        if (!residency) {
            throw std::logic_error("DeepSeek KV tail experts require the expert residency");
        }
        if (next || poisoned || compressed_written) {
            throw std::logic_error("DeepSeek KV tail experts must be attached to cleared KV banks");
        }
        std::vector<CompressedKvBank> banks;
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            const auto add = [&](const DeviceBuffer& buffer, std::size_t width) {
                if (!buffer.bytes) { return; }
                banks.push_back({static_cast<std::byte*>(buffer.p), buffer.bytes, width * 2,
                                 c.compress_ratios[layer]});
            };
            add(layers[layer].latents, c.head_dim);
            add(layers[layer].keys, c.index_head_dim);
        }
        if (banks.empty()) { return; }
        device.bind_to_current_thread();
        residency->attach_kv_tails(banks, capacity);
        // Both banks are zero here: rows of earlier passes need neither a reserve nor a clear.
        kv_high_water     = 0;
        kv_tails_attached = true;
    }

    // Before any work of a pass that feeds positions below `end` is enqueued. The mark rises
    // first and is reserved whole: a reserve that threw may have left a slot below it lent, and
    // the next call (reset and restore included) must finish that retirement or throw as well.
    void reserve_kv_positions(std::uint32_t end) {
        compressed_written = true;
        if (!kv_tails_attached) { return; }
        if (end > capacity) { // would leave a mark no later call can reserve
            throw std::invalid_argument("DeepSeek KV tail experts: reservation beyond the context");
        }
        kv_high_water = std::max(kv_high_water, end);
        const DeviceGuard guard(device.device);
        device.bind_to_current_thread();
        residency->reserve_kv_positions(kv_high_water);
    }

    // Bytes of a compressed bank that reset and restore clear: all of it, or while experts are
    // lent only the rows below the high-water mark, which must have been reserved. Above it are
    // zeros, lent experts and the bytes of retired ones, which no kernel reads: a row is visible
    // only after it has been written.
    std::size_t compressed_clear_bytes(const DeviceBuffer& bank, std::size_t row_bytes,
                                       std::uint32_t ratio) const {
        if (!kv_tails_attached || !bank.bytes) { return bank.bytes; }
        return std::min(bank.bytes, std::size_t(kv_high_water / ratio) * row_bytes);
    }

    void log_kv_tails(const char* phase) const {
        if (!kv_tails_attached) { return; }
        const auto tails = residency->kv_tail_stats();
        std::fprintf(stderr,
                     "deepseek_kv_tails cumulative=1 phase=%s segment=%u device=%d position=%u "
                     "slots=%u lendable=%u resident=%u hits=%llu uploads=%llu upload_bytes=%llu "
                     "upload_s=%.6f retired=%llu fence_s=%.6f\n",
                     phase, ordinal, device.device, next, tails.slots, tails.lendable,
                     tails.resident, static_cast<unsigned long long>(tails.hits),
                     static_cast<unsigned long long>(tails.uploads),
                     static_cast<unsigned long long>(tails.upload_bytes), tails.upload_seconds,
                     static_cast<unsigned long long>(tails.retired), tails.fence_seconds);
        std::fflush(stderr);
    }
    // ---- end experts in the compressed KV tails -----------------------------------------------

    void reset() {
        if (graph_capture) { // an error inside an ATTENTION_GRAPH capture: discard it
            cudaGraph_t graph = nullptr;
            (void)cudaStreamEndCapture(stream(), &graph);
            if (graph) { (void)cudaGraphDestroy(graph); }
            (void)cudaGetLastError();
            graph_capture = false;
        }
        join_deferred_lane_noexcept();
        if (gate_words) {
            std::atomic_ref<std::uint32_t>(gate_words->timed_out).store(0, std::memory_order_release);
        }
        device.bind_to_current_thread();
        device.synchronize();
        scope_events.discard();
        finite_armed = finite_readback = cpu_out_pending = false;
        if (residency) { residency->cancel_prefetch(); }
        // Finishes a retirement an earlier failed pass left open; if it throws, nothing has been
        // cleared. Slots above the high-water mark keep their experts.
        if (kv_tails_attached) {
            reserve_kv_positions(0);
            log_kv_tails("reset");
        }
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            auto& state      = layers[layer];
            const auto ratio = c.compress_ratios[layer];
            const auto clear = [&](DeviceBuffer& buffer, std::size_t bytes) {
                if (bytes) { CUDA_CHECK(cudaMemsetAsync(buffer.p, 0, bytes, stream())); }
            };
            clear(state.window, state.window.bytes);
            clear(state.latents,
                  compressed_clear_bytes(state.latents, std::size_t(c.head_dim) * 2, ratio));
            clear(state.keys,
                  compressed_clear_bytes(state.keys, std::size_t(c.index_head_dim) * 2, ratio));
            clear(state.tail_values, state.tail_values.bytes);
            clear(state.tail_logits, state.tail_logits.bytes);
        }
        device.synchronize();
        compressed_written = false;
        next     = 0;
        poisoned = false;
        history  = {};
        carry.fill();
        for (auto& prediction : route_prediction) { prediction.clear(); }
        lookahead_enqueued = false;
        for (auto& prediction : lookahead_routes) { prediction.clear(); }
        lane_prefetch.predicted.clear();
        engram_staged = engram_stage_pending = false;
        dspark_taps.clear();
        dspark_begin = dspark_count = 0;
    }

    void capture_dspark_taps(std::uint32_t layer, const Tensor& values, std::uint32_t begin) {
        const auto columns = static_cast<std::uint32_t>(values.ne[1]);
        const auto retained = std::min(columns, dspark_tap_history);
        const auto first = columns - retained;
        if (!dspark_device.bytes) {
            const auto bytes = std::size_t(dspark_tap_history) * 3 * c.hidden_size * sizeof(float);
            const auto free = device.free_bytes();
            if (free < options.prefill_headroom_bytes ||
                bytes > free - options.prefill_headroom_bytes) {
                throw ProgramStateCapacityError(
                    "DeepSeek DSpark taps: device headroom would be consumed");
            }
            dspark_device = DeviceBuffer(bytes);
        }
        dspark_begin = begin + first;
        dspark_count = retained;
        Tensor suffix(static_cast<std::byte*>(values.data) + std::size_t(first) * values.nb[1],
                      DType::FP32, {values.ne[0], static_cast<int>(retained)});
        suffix.nb[1] = values.nb[1];
        Tensor output(static_cast<float*>(dspark_device.p) +
                          std::size_t(layer - 37) * c.hidden_size,
                      DType::FP32, {static_cast<int>(c.hidden_size), static_cast<int>(retained)});
        output.nb[1] = std::int64_t(3) * c.hidden_size * sizeof(float);
        ops::manifold_hc_mean(suffix, c.hc_mult, output, stream());
    }

    void flush_dspark_taps() {
        if (!dspark_count) { return; }
        device.bind_to_current_thread();
        const auto width = std::size_t(3) * c.hidden_size;
        const auto bytes = std::uint64_t(dspark_count) *
                           (2 * width * sizeof(float) + sizeof(DSparkTap));
        const auto available = available_host_memory_bytes();
        const auto reserve =
            (std::max<std::uint64_t>)(options.experts.host_reserve_bytes, 4ULL << 30);
        if (available < reserve || bytes > available - reserve) {
            throw ProgramStateCapacityError(
                "DeepSeek DSpark taps flush: host reserve would be consumed; available=" +
                std::to_string(available) + " requested=" + std::to_string(bytes) +
                " reserve=" + std::to_string(reserve));
        }
        std::vector<float> host(std::size_t(dspark_count) * width);
        CUDA_CHECK(cudaMemcpyAsync(host.data(), dspark_device.p, host.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream()));
        device.synchronize();
        for (std::uint32_t column = 0; column < dspark_count; ++column) {
            const auto position = dspark_begin + column;
            auto found = std::find_if(dspark_taps.begin(), dspark_taps.end(),
                                     [&](const auto& tap) { return tap.position == position; });
            if (found == dspark_taps.end()) {
                if (dspark_taps.size() == dspark_tap_history) {
                    dspark_taps.erase(dspark_taps.begin());
                }
                dspark_taps.push_back({position, {}});
                found = dspark_taps.end() - 1;
            }
            for (auto layer = (std::max)(ownership.begin, 37U);
                 layer < (std::min)(ownership.end, 40U); ++layer) {
                const auto offset = std::size_t(column) * width +
                                    std::size_t(layer - 37) * c.hidden_size;
                found->means[layer - 37].assign(host.begin() + offset,
                                               host.begin() + offset + c.hidden_size);
            }
        }
        dspark_count = 0;
    }

    // ProgramToggles::fast_layer restricted to the fusions of fast_layer_mask (FastLayerBit).
    bool fast_layer(FastLayerBit bit) const noexcept {
        return options.toggles.fast_layer &&
               (options.toggles.fast_layer_mask & static_cast<std::uint32_t>(bit)) != 0;
    }

    void* fast_scratch(DeviceBuffer& buffer, std::size_t bytes) {
        if (buffer.bytes < bytes) {
            buffer = DeviceBuffer(bytes);
            CUDA_CHECK(cudaMemsetAsync(buffer.p, 0, bytes, stream()));
        }
        return buffer.p;
    }

    void project(const Tensor& input, const std::string& name, Tensor& out) {
        const auto& weight = model.weight(name);
        // Fast layer: native FP32 weights (HC, router, indexer) at T=1, bitwise the direct kernel.
        if (fast_layer(FastLayerBit::projection_f32) && weight.qtype == QType::FP32 &&
            fast::projection_f32(input, weight, out, stream())) {
            return;
        }
        // HEAD_GEMV_V2 (ProgramToggles::head_gemv_v2): the T=1 vocabulary head (Q5_K) on GEMV
        // v2 too (bitwise projection_fp32 by its contract; multi-column calls fall through).
        if (options.gemv_v2_mode &&
            (name.ends_with("/attention/query_a") || name.ends_with("/attention/query_b") ||
             name.ends_with("/attention/kv") || name.ends_with("/attention/output_b") ||
             (options.toggles.head_gemv_v2 && name == "text/output_head")) &&
            ops::detail::try_gguf_gemv_v2(
                input, weight, out, stream(),
                static_cast<ops::detail::GemvV2Mode>(options.gemv_v2_mode))) {
            return;
        }
        if (options.fast_dense && input.dtype == DType::BF16 && input.ne[1] == 1) {
            const bool query_a = name.ends_with("/attention/query_a") &&
                                 weight.qtype == QType::GGUF_Q8_0 && weight.n == 1280 &&
                                 weight.k == 5120;
            const bool kv = name.ends_with("/attention/kv") &&
                            weight.qtype == QType::GGUF_Q8_0 && weight.n == 512 &&
                            weight.k == 5120;
            const bool query_b = name.ends_with("/attention/query_b") &&
                                 weight.qtype == QType::GGUF_Q5_K && weight.n == 32768 &&
                                 weight.k == 1280;
            const bool output_b = name.ends_with("/attention/output_b") &&
                                  weight.qtype == QType::GGUF_Q5_K && weight.n == 5120 &&
                                  weight.k == 8192;
            if ((query_a || kv || query_b || output_b) &&
                ops::detail::try_gguf_projection_fp32(input, weight, out, stream(), false)) {
                return;
            }
        }
        ops::projection_fp32(input, weight, out, stream());
    }

    std::vector<float> snapshot(const Tensor& value) {
        device.synchronize();
        std::vector<float> result(value.numel());
        if (value.dtype == DType::FP32) {
            CUDA_CHECK(
                cudaMemcpy(result.data(), value.data, value.bytes(), cudaMemcpyDeviceToHost));
        } else if (value.dtype == DType::BF16) {
            std::vector<std::uint16_t> bits(value.numel());
            CUDA_CHECK(cudaMemcpy(bits.data(), value.data, value.bytes(), cudaMemcpyDeviceToHost));
            for (std::size_t index = 0; index < bits.size(); ++index) {
                result[index] = std::bit_cast<float>(std::uint32_t(bits[index]) << 16);
            }
        } else {
            throw std::logic_error("DeepSeek audit: unsupported snapshot dtype");
        }
        return result;
    }

    void audit_sublayer(std::uint32_t layer, bool attention, std::span<const float> before,
                        const Tensor& input, const Tensor& output, const Coefficients& coefficients,
                        const Tensor& after, const Tensor* route_ids = nullptr,
                        const Tensor* route_weights = nullptr) {
        if (!audit) { return; }
        const auto x = snapshot(input), y = snapshot(output), pre = snapshot(coefficients.pre),
                   post = snapshot(coefficients.post), comb = snapshot(coefficients.comb),
                   residual = snapshot(after);
        std::vector<std::int32_t> ids;
        std::vector<float> weights;
        if (route_ids != nullptr && route_weights != nullptr) {
            ids.resize(route_ids->numel());
            CUDA_CHECK(cudaMemcpy(ids.data(), route_ids->data, route_ids->bytes(),
                                  cudaMemcpyDeviceToHost));
            weights = snapshot(*route_weights);
        }
        audit({next, layer, attention, before, x, y, pre, post, comb, residual, ids, weights});
    }

    Tensor normalize(const Tensor& input, const std::string& name, Tensor* wide = nullptr,
                     const Tensor* mix = nullptr, int streams = 1) {
        auto result = alloc(DType::BF16, static_cast<int>(model.tensor(name).numel()));
        ops::manifold_hc_pre_norm(input, mix, vector(name), streams, c.rms_norm_eps, result, wide,
                                  stream());
        return result;
    }

    // Fast layer: the HC coefficients of a site and that sublayer's input norm
    // (normalize(residual, norm, &wide, norm_mix, hc_mult)) in one launch, bitwise identical to
    // coefficients() followed by normalize(). nullopt when not served.
    std::optional<Coefficients> fused_coefficients(const Tensor& residual,
                                                   const std::string& prefix,
                                                   const Tensor* norm_mix,
                                                   const std::string& norm, Tensor& out,
                                                   Tensor& wide) {
        if (!fast_layer(FastLayerBit::hc_pre) || residual.ne[1] != 1) { return std::nullopt; }
        Coefficients result{alloc(DType::FP32, c.hc_mult), alloc(DType::FP32, c.hc_mult),
                            alloc(DType::FP32, c.hc_mult * c.hc_mult)};
        auto mixes        = alloc(DType::FP32, c.hc_mixes());
        const auto weight = vector(norm);
        if (!fast::hc_pre(residual, model.weight(prefix + "fn"), vector(prefix + "scale"),
                          vector(prefix + "base"), c.hc_mult, c.rms_norm_eps, c.hc_eps,
                          c.hc_sinkhorn_iters, mixes, result.pre, result.post, result.comb,
                          norm_mix, &weight, c.rms_norm_eps, &out, &wide,
                          fast_scratch(fast_hc_scratch, fast::kHcScratchBytes), stream())) {
            return std::nullopt;
        }
        return result;
    }

    Coefficients coefficients(const Tensor& residual, const std::string& prefix) {
        Coefficients result{alloc(DType::FP32, c.hc_mult), alloc(DType::FP32, c.hc_mult),
                            alloc(DType::FP32, c.hc_mult * c.hc_mult)};
        auto mixes = alloc(DType::FP32, c.hc_mixes());
        project(residual, prefix + "fn", mixes);
        ops::manifold_hc_coefficients(residual, mixes, vector(prefix + "scale"),
                                      vector(prefix + "base"), c.hc_mult, c.rms_norm_eps, c.hc_eps,
                                      c.hc_sinkhorn_iters, result.pre, result.post, result.comb,
                                      stream());
        return result;
    }

    void rotate(Tensor& values, const Tensor& positions, const Tensor& freq, int heads,
                bool inverse = false) {
        Tensor shaped(values.data, values.dtype, {values.ne[0] / heads, heads, 1});
        ops::rotary_tail(shaped, positions, freq, c.rope_dim, inverse, shaped, stream());
    }

    // cast_fp32_to_bf16(raw, out) then rotate(out): fast layer reads the FP32 input in the
    // rotary kernel itself (rotary_tail rounds FP32 input to BF16 first: the same bits).
    void cast_rotate(const Tensor& raw, Tensor& out, const Tensor& positions, const Tensor& freq,
                     int heads) {
        if (fast_layer(FastLayerBit::rope_fp32)) {
            const Tensor shaped_in(raw.data, raw.dtype, {raw.ne[0] / heads, heads, 1});
            Tensor shaped_out(out.data, out.dtype, {out.ne[0] / heads, heads, 1});
            ops::rotary_tail(shaped_in, positions, freq, c.rope_dim, false, shaped_out, stream());
            return;
        }
        ops::cast_fp32_to_bf16(raw, out, stream());
        rotate(out, positions, freq, heads);
    }

    void round(Tensor& values, ops::BlockFloatRounding type) {
        ops::block_float_round(values, type, values, stream());
    }

    // Lean decode: reads the current token's rows of every Engram layer of this segment (the
    // same EngramRows::read calls engram() makes, from the same hashes) into pinned memory and
    // enqueues one upload. The pinned block is rewritten only after the previous upload completed.
    void stage_engram() {
        if (engram_direct.active) { return; } // rows already requested (engram_direct_start)
        stage_engram_columns(std::span<const std::vector<std::uint64_t>>(&hashes, 1));
    }

    // Direct Engram reads on or off as the toggle says (switchable between steps).
    // Only segments that own an Engram layer open readers.
    void engram_direct_mode() {
        const bool owns = std::any_of(c.engram.layers.begin(), c.engram.layers.end(),
                                      [&](std::uint32_t layer) {
                                          return layer >= ownership.begin && layer < ownership.end;
                                      });
        const bool want = options.toggles.engram_direct && owns;
        if (engram_hedge != options.toggles.engram_hedge_us) {
            engram_rows.set_hedge_us(options.toggles.engram_hedge_us);
            engram_hedge = options.toggles.engram_hedge_us;
        }
        if (engram_spec_depth != options.toggles.engram_spec_qd) {
            engram_rows.set_speculative_depth(options.toggles.engram_spec_qd);
            engram_spec_depth = options.toggles.engram_spec_qd;
        }
        if (engram_rows.direct() != want) {
            engram_rows.set_direct(want, options.engram_queue_depth);
        }
    }
    std::uint32_t engram_spec_depth = ~0U; // speculative depth applied to engram_rows
    std::uint32_t engram_hedge      = 0;   // hedge threshold applied to engram_rows

    void engram_direct_reset() noexcept {
        for (auto& gather : engram_direct.gathers) { engram_rows.discard(gather); }
        for (auto& gather : engram_spec.matched) { engram_rows.discard(gather); }
        engram_spec.matched.clear();
        engram_direct.active = false;
    }

    // Decode step start (the token's hashes are known): requests the rows of every Engram layer of
    // the segment at once; engram() collects each layer's rows right before its Engram op.
    void engram_direct_start() {
        engram_direct_reset();
        sync_profile.engram_before  = engram_workspace.counters();
        sync_profile.engram_started = true;
        engram_spec_resolve();
        engram_direct_started = SyncClock::now();
        engram_direct_mode();
        if (!engram_rows.direct()) { return; }
        for (auto& gather : engram_prompt.gathers) { engram_rows.discard(gather); }
        engram_prompt = {};
        auto& stage = engram_direct;
        if (!stage.laid_out) {
            stage.layout   = engram_staging_layout(c.engram.layers, ownership.begin, ownership.end,
                                                   engram_host.size());
            stage.laid_out = true;
            if (!stage.layout.layers.empty()) {
                device.bind_to_current_thread();
                stage.host   = std::make_unique<PinnedHostBuffer>(stage.layout.total_bytes);
                stage.device = DeviceBuffer(stage.layout.total_bytes);
                engram_direct_event = make_event();
                stage.gathers.resize(stage.layout.layers.size());
            }
        }
        if (stage.layout.layers.empty()) { return; }
        if (options.toggles.engram_project_early && !stage.early_keys.p) { engram_early_buffers(); }
        if (stage.upload_pending) {
            // The pinned block is rewritten only after the previous token's uploads completed.
            const auto started = SyncClock::now();
            note_sync(sync_engram, started, await_event(engram_direct_event));
            stage.upload_pending = false;
        }
        const auto reading = SyncClock::now();
        auto* host         = static_cast<std::byte*>(stage.host->data());
        for (std::size_t slot = 0; slot < stage.layout.layers.size(); ++slot) {
            const auto layer = stage.layout.layers[slot];
            const auto index = c.engram.index(layer);
            const auto rows  = std::span<const std::uint64_t>(hashes).subspan(
                std::size_t(index) * c.engram.columns(), c.engram.columns());
            const EngramRows::Gather* pending = nullptr;
            for (const auto& matched : engram_spec.matched) {
                if (matched.layer == layer && matched.active) { pending = &matched; }
            }
            stage.gathers[slot] = engram_rows.begin(
                layer, rows, {host + stage.layout.offset(layer), stage.layout.slot_bytes},
                engram_workspace, pending);
        }
        stage.uploaded.assign(stage.layout.layers.size(), 0);
        stage.projected.assign(stage.layout.layers.size(), 0);
        stage.active = true;
        sync_profile.engram_read_seconds +=
            std::chrono::duration<double>(SyncClock::now() - reading).count();
    }

    // ---- speculative next-token Engram reads (owner side) ----------------------------------
    // Reads the hot-cache misses among the rows of each candidate next token (first Engram layer
    // of the segment, or every one with engram_spec_all) into the hot cache.
    // Candidates with the same compressed id have the same rows: only the first is read.
    // `final`: from the final logits (every Engram layer, demand priority, see
    // engram_spec_final); otherwise early-exit candidates (speculative priority).
    void engram_spec_issue(std::span<const std::int32_t> candidates, bool final = false) {
        if (!engram_rows.direct()) { return; }
        const auto stride  = model.hasher().rows_per_token();
        const auto columns = std::size_t(c.engram.columns());
        std::vector<std::uint64_t> rows(stride);
        std::vector<std::int32_t> compressed;
        bool any = false;
        for (const auto candidate : candidates) {
            if (candidate < 0 || std::uint32_t(candidate) >= c.vocab_size) { continue; }
            const auto id = model.hasher().compressed(candidate);
            if (std::find(compressed.begin(), compressed.end(), id) != compressed.end()) {
                continue;
            }
            compressed.push_back(id);
            auto speculative = history; // the candidate would follow the current token
            model.hasher().rows(speculative, {&candidate, 1}, rows, false);
            for (const auto layer : c.engram.layers) {
                if (layer < ownership.begin || layer >= ownership.end) { continue; }
                // A final candidate skips the layers an early prefetch of it already covers.
                bool covered = false;
                for (std::size_t index = 0; final && index < engram_spec.gathers.size(); ++index) {
                    covered |= engram_spec.tokens[index] == candidate &&
                               engram_spec.gathers[index].layer == layer &&
                               engram_spec.gathers[index].active;
                }
                if (!covered) {
                    const auto index = std::size_t(c.engram.index(layer));
                    engram_spec.gathers.push_back(engram_rows.prefetch(
                        layer,
                        std::span<const std::uint64_t>(rows).subspan(index * columns, columns),
                        engram_workspace, !final));
                    engram_spec.tokens.push_back(candidate);
                    engram_spec.final.push_back(final);
                    any = true;
                }
                if (!final && !options.toggles.engram_spec_all) { break; }
            }
        }
        (final ? engram_spec.final_steps : engram_spec.steps) += any;
    }

    // Final logits (engram_spec_final): the argmax is taken as the next token (greedy decoding):
    // its early prefetches are promoted, the other early ones dropped (reads in flight
    // cancelled), and its remaining layers are read at demand priority.
    void engram_spec_final(std::int32_t token) {
        if (!engram_rows.direct()) { return; }
        auto& spec = engram_spec;
        for (std::size_t index = 0; index < spec.gathers.size(); ++index) {
            if (spec.final[index]) { continue; }
            if (spec.tokens[index] == token) {
                engram_rows.promote(spec.gathers[index]);
            } else if (spec.gathers[index].active && !engram_rows.ready(spec.gathers[index])) {
                engram_rows.discard(spec.gathers[index]);
                ++spec.dropped;
            }
        }
        engram_spec_issue(std::span<const std::int32_t>(&token, 1), true);
    }

    // Step start: the candidates' reads of the previous step. The actual token's are waited for
    // and put into the hot cache (begin() then hits them); finished others are kept too,
    // unfinished others are dropped.
    void engram_spec_resolve() {
        auto& spec = engram_spec;
        if (spec.gathers.empty()) {
            spec.last = -1;
            return;
        }
        bool hit = false, early = false, final_hit = false;
        for (std::size_t index = 0; index < spec.gathers.size(); ++index) {
            auto& gather = spec.gathers[index];
            early |= !spec.final[index];
            if (spec.tokens[index] == engram_token) {
                // The actual token: its reads become demand reads and are not issued again.
                (spec.final[index] ? final_hit : hit) = true;
                if (!gather.active) { continue; }
                engram_rows.promote(gather);
                const bool taken = std::any_of(spec.matched.begin(), spec.matched.end(),
                                               [&](const auto& other) { return other.layer == gather.layer; });
                if (taken) {
                    engram_rows.harvest(gather, engram_workspace);
                } else {
                    spec.matched.push_back(std::move(gather));
                }
            } else if (!gather.active) {
                continue; // dropped by engram_spec_final
            } else if (engram_rows.ready(gather)) {
                engram_rows.harvest(gather, engram_workspace);
            } else {
                engram_rows.discard(gather); // queued reads skipped, reads in flight cancelled
                ++spec.dropped;
            }
        }
        if (early) {
            (hit ? spec.hits : spec.misses) += 1;
            spec.last = hit ? 1 : 0;
        } else {
            spec.last = -1;
        }
        spec.final_hits += final_hit;
        spec.gathers.clear();
        spec.tokens.clear();
        spec.final.clear();
    }

    // ---- speculative next-token Engram reads (head side: early-exit logits) -----------------
    void engram_spec_enqueue() {
        device.bind_to_current_thread();
        if (!engram_spec_event) {
            engram_spec_logits = DeviceBuffer(std::size_t(c.vocab_size) * sizeof(float));
            engram_spec_host   = std::make_unique<PinnedHostBuffer>(engram_spec_logits.bytes);
            engram_spec_event  = make_event();
        }
        auto final = normalize(residual, "text/final_norm", nullptr, &previous, c.hc_mult);
        Tensor output(engram_spec_logits.p, DType::FP32, {static_cast<int>(c.vocab_size)});
        project(final, "text/output_head", output);
        CUDA_CHECK(cudaMemcpyAsync(engram_spec_host->data(), engram_spec_logits.p,
                                   engram_spec_logits.bytes, cudaMemcpyDeviceToHost, stream()));
        CUDA_CHECK(cudaEventRecord(engram_spec_event, stream()));
        engram_spec_enqueued = true;
        engram_spec_done     = true;
    }

    bool engram_spec_ready() {
        if (!engram_spec_enqueued) { return false; }
        const auto status = cudaEventQuery(engram_spec_event);
        if (status == cudaErrorNotReady) { return false; }
        CUDA_CHECK(status);
        return true;
    }

    // The top `count` tokens of the early-exit logits (highest first).
    std::vector<std::int32_t> engram_spec_candidates(std::uint32_t count) {
        engram_spec_enqueued = false;
        const auto* values   = static_cast<const float*>(engram_spec_host->data());
        std::vector<std::pair<float, std::int32_t>> best;
        for (std::uint32_t id = 0; id < c.vocab_size; ++id) {
            const auto value = values[id];
            if (!(value == value)) { continue; }
            if (best.size() < count) {
                best.emplace_back(value, std::int32_t(id));
                std::sort(best.begin(), best.end(), std::greater<>());
            } else if (value > best.back().first) {
                best.back() = {value, std::int32_t(id)};
                std::sort(best.begin(), best.end(), std::greater<>());
            }
        }
        std::vector<std::int32_t> ids;
        for (const auto& [value, id] : best) { ids.push_back(id); }
        return ids;
    }

    // Prompt pass start (direct): one gather per Engram layer of the segment with every column's
    // rows (pages deduplicated, sorted and coalesced by the reader), before any layer runs.
    void engram_prompt_start(std::uint32_t begin, std::uint32_t count,
                             const std::vector<std::vector<std::uint64_t>>& hashes_of) {
        for (auto& gather : engram_prompt.gathers) { engram_rows.discard(gather); }
        engram_prompt = {};
        engram_direct_mode();
        if (!engram_rows.direct() || count == 0) { return; }
        EngramDirectReader::trace_mark(begin, true);
        const auto columns = std::size_t(c.engram.columns());
        engram_prompt.begin = begin;
        engram_prompt.count = count;
        engram_prompt.gathers.reserve(c.engram.layers.size());
        engram_prompt.bytes.reserve(c.engram.layers.size());
        for (const auto layer : c.engram.layers) {
            if (layer < ownership.begin || layer >= ownership.end) { continue; }
            const auto index = std::size_t(c.engram.index(layer));
            std::vector<std::uint64_t> rows;
            rows.reserve(count * columns);
            for (std::uint32_t column = 0; column < count; ++column) {
                const auto& column_rows = hashes_of.at(column);
                rows.insert(rows.end(), column_rows.begin() + index * columns,
                            column_rows.begin() + (index + 1) * columns);
            }
            engram_prompt.layers.push_back(layer);
            engram_prompt.bytes.emplace_back(rows.size() * engram_rows.row_bytes());
            engram_prompt.rows.push_back(std::move(rows));
            // Start the earliest layer while packing and probing the next layer's cache.
            engram_prompt.gathers.push_back(engram_rows.begin(
                layer, engram_prompt.rows.back(), engram_prompt.bytes.back(), engram_workspace));
        }
    }

    // The current column's rows of `layer` from the prompt gather into engram_host, when it
    // holds them (same position, same hashes).
    bool engram_prompt_rows(std::uint32_t layer, std::span<const std::uint64_t> rows) {
        const auto found =
            std::find(engram_prompt.layers.begin(), engram_prompt.layers.end(), layer);
        if (found == engram_prompt.layers.end() || next < engram_prompt.begin ||
            next - engram_prompt.begin >= engram_prompt.count) {
            return false;
        }
        const auto slot   = std::size_t(found - engram_prompt.layers.begin());
        const auto column = std::size_t(next - engram_prompt.begin);
        const auto stored = std::span<const std::uint64_t>(engram_prompt.rows[slot])
                                .subspan(column * rows.size(), rows.size());
        if (!std::equal(stored.begin(), stored.end(), rows.begin(), rows.end())) { return false; }
        if (engram_prompt.gathers[slot].active) {
            const auto started = SyncClock::now();
            engram_rows.finish(engram_prompt.gathers[slot], engram_workspace);
            sync_profile.engram_wait_seconds +=
                std::chrono::duration<double>(SyncClock::now() - started).count();
        }
        std::memcpy(engram_host.data(),
                    engram_prompt.bytes[slot].data() + column * engram_host.size(),
                    engram_host.size());
        return true;
    }

    // Batched prefill (the prefill front's tile path): the Engram update of `columns`
    // consecutive prompt columns at once, from column `first` of the pass that starts at
    // `frame_begin` (engram_prompt_start's gather). `residuals` is the tile's FP32
    // [hc_mult * hidden, columns] residual, updated in place. Bitwise the per-column engram():
    // the same rows, the gather and gate are column-independent, and the T = columns projection
    // (projection_fp32) accumulates each column in the T = 1 order (test_engram checks the batch
    // against the per-column GEMV v2 path). Returns false (nothing done) when the pass gather
    // does not hold these columns (the caller then runs engram() per column).
    bool engram_prompt_tile(std::uint32_t layer, std::uint32_t frame_begin, std::uint32_t first,
                            std::uint32_t columns, Tensor& residuals, const std::string& prefix) {
        const auto found =
            std::find(engram_prompt.layers.begin(), engram_prompt.layers.end(), layer);
        if (columns == 0 || found == engram_prompt.layers.end() ||
            engram_prompt.begin != frame_begin || first + columns > engram_prompt.count ||
            residuals.dtype != DType::FP32 || residuals.ne[1] != int(columns) ||
            residuals.ne[0] != int(c.hc_mult * c.hidden_size)) {
            return false;
        }
        const auto slot = std::size_t(found - engram_prompt.layers.begin());
        if (engram_prompt.gathers[slot].active) {
            const auto started = SyncClock::now();
            engram_rows.finish(engram_prompt.gathers[slot], engram_workspace);
            sync_profile.engram_wait_seconds +=
                std::chrono::duration<double>(SyncClock::now() - started).count();
        }
        const auto per_column = engram_host.size(); // one column's packed rows
        const auto bytes      = per_column * columns;
        const auto rows       = std::size_t(c.engram.columns()) * columns;
        if (engram_tile_rows.bytes < bytes) { engram_tile_rows = DeviceBuffer(bytes); }
        if (engram_tile_ids.bytes < rows * 4) {
            std::vector<std::int32_t> ids(rows);
            std::iota(ids.begin(), ids.end(), 0);
            engram_tile_ids = DeviceBuffer(rows * 4);
            engram_tile_ids.copy_from_host(ids.data(), rows * 4);
        }
        // The pageable source is copied before cudaMemcpyAsync returns; stream-ordered after
        // the kernels that read the previous tile.
        CUDA_CHECK(cudaMemcpyAsync(engram_tile_rows.p,
                                   engram_prompt.bytes[slot].data() + std::size_t(first) * per_column,
                                   bytes, cudaMemcpyHostToDevice, stream()));
        const StoredMatrix stored{0, 0, bytes, engram_rows.format(),
                                  {std::uint64_t(rows), std::uint64_t(c.engram.head_dim)}};
        const auto packed = record_weight(stored, engram_tile_rows.p);
        const Tensor ids(engram_tile_ids.p, DType::I32, {int(rows), 1});
        auto scope        = workspace.scope();
        auto row_vectors  = workspace.alloc(DType::BF16, {int(rows * c.engram.head_dim / columns),
                                                          int(columns)});
        auto keys_values  = workspace.alloc(DType::FP32, {int((c.hc_mult + 1) * c.hidden_size),
                                                          int(columns)});
        const EngramBlock block(model.weight(prefix + "projection"), vector(prefix + "gate"),
                                c.hc_mult, c.rms_norm_eps);
        block.execute(packed, ids, residuals, row_vectors, keys_values, stream(),
                      engram_gemv_mode());
        return true;
    }

    // The same staging for the consecutive columns of a decode-shaped verification pass
    // (verify_lean): column n's rows land in block n (engram() reads block engram_column); one
    // upload for all columns. The blocks are sized for verification_max_columns columns.
    void stage_engram_columns(std::span<const std::vector<std::uint64_t>> columns) {
        engram_staged = false;
        if (columns.empty() || columns.size() > verification_max_columns) {
            throw std::invalid_argument("DeepSeek Engram staging: column count");
        }
        if (engram_stage_layout.slot_bytes == 0) {
            engram_stage_layout = engram_staging_layout(c.engram.layers, ownership.begin,
                                                        ownership.end, engram_host.size());
            if (engram_stage_layout.layers.empty()) {
                engram_stage_layout.slot_bytes = engram_host.size(); // nothing to stage
                return;
            }
            device.bind_to_current_thread();
            const auto blocks   = engram_stage_layout.total_bytes * verification_max_columns;
            engram_stage_host   = std::make_unique<PinnedHostBuffer>(blocks);
            engram_stage_device = DeviceBuffer(blocks);
            engram_stage_event  = make_event();
        }
        if (engram_stage_layout.layers.empty()) { return; }
        if (engram_stage_pending) {
            const auto started = SyncClock::now();
            note_sync(sync_engram, started, await_event(engram_stage_event));
            engram_stage_pending = false;
        }
        const auto reading = SyncClock::now();
        auto* host = static_cast<std::byte*>(engram_stage_host->data());
        for (std::size_t column = 0; column < columns.size(); ++column) {
            auto* block = host + column * engram_stage_layout.total_bytes;
            for (const auto layer : engram_stage_layout.layers) {
                const auto index = c.engram.index(layer);
                const auto rows  = std::span<const std::uint64_t>(columns[column]).subspan(
                    std::size_t(index) * c.engram.columns(), c.engram.columns());
                engram_rows.read(layer, rows,
                                 {block + engram_stage_layout.offset(layer),
                                  engram_stage_layout.slot_bytes},
                                 engram_workspace);
            }
        }
        sync_profile.engram_read_seconds +=
            std::chrono::duration<double>(SyncClock::now() - reading).count();
        CUDA_CHECK(cudaMemcpyAsync(engram_stage_device.p, host,
                                   engram_stage_layout.total_bytes * columns.size(),
                                   cudaMemcpyHostToDevice, stream()));
        CUDA_CHECK(cudaEventRecord(engram_stage_event, stream()));
        engram_stage_pending = engram_staged = true;
    }

    void engram(std::uint32_t layer, Tensor& residual, const std::string& prefix) {
        const auto index = c.engram.index(layer);
        if (index < 0) { return; }
        if (engram_direct.active && engram_column == 0 && engram_direct.layout.slot(layer) >= 0) {
            // Direct decode: this layer's rows were requested at step start; wait for them now.
            auto& stage     = engram_direct;
            const auto slot = std::size_t(stage.layout.slot(layer));
            if (!stage.uploaded[slot]) { engram_direct_upload(layer, slot); }
            const EngramBlock block(model.weight(prefix + "projection"), vector(prefix + "gate"),
                                    c.hc_mult, c.rms_norm_eps);
            if (stage.projected[slot]) {
                // ENGRAM_PROJECT_EARLY: projected at the previous layer; the gate is all left.
                block.gate(engram_early_keys(slot), residual, stream());
                return;
            }
            auto row_vectors = alloc(DType::BF16, c.engram.columns() * c.engram.head_dim);
            auto keys_values = alloc(DType::FP32, (c.hc_mult + 1) * c.hidden_size);
            block.execute(engram_direct_packed(layer), row_ids, residual, row_vectors,
                          keys_values, stream(), engram_gemv_mode());
            return;
        }
        if (engram_staged && engram_stage_layout.slot(layer) >= 0) {
            // Lean decode: the rows of this token were uploaded by stage_engram().
            const StoredMatrix staged{0, 0, engram_stage_layout.slot_bytes, engram_rows.format(),
                                      {c.engram.columns(), c.engram.head_dim}};
            const auto packed = record_weight(
                staged, static_cast<std::byte*>(engram_stage_device.p) +
                            std::size_t(engram_column) * engram_stage_layout.total_bytes +
                            engram_stage_layout.offset(layer));
            auto row_vectors = alloc(DType::BF16, c.engram.columns() * c.engram.head_dim);
            auto keys_values = alloc(DType::FP32, (c.hc_mult + 1) * c.hidden_size);
            const EngramBlock block(model.weight(prefix + "projection"), vector(prefix + "gate"),
                                    c.hc_mult, c.rms_norm_eps);
            block.execute(packed, row_ids, residual, row_vectors, keys_values, stream(),
                          engram_gemv_mode());
            return;
        }
        const auto rows = std::span<const std::uint64_t>(hashes).subspan(
            std::size_t(index) * c.engram.columns(), c.engram.columns());
        if (!engram_prompt_rows(layer, rows)) {
            engram_direct_mode();
            engram_rows.read(layer, rows, engram_host, engram_workspace);
        }
        device.synchronize();
        engram_device.copy_from_host(engram_host.data(), engram_host.size());
        const StoredMatrix stored{
            0, 0, engram_host.size(), engram_rows.format(), {c.engram.columns(), c.engram.head_dim}};
        const auto packed = record_weight(stored, engram_device.p);
        auto row_vectors  = alloc(DType::BF16, c.engram.columns() * c.engram.head_dim);
        auto keys_values  = alloc(DType::FP32, (c.hc_mult + 1) * c.hidden_size);
        const EngramBlock block(model.weight(prefix + "projection"), vector(prefix + "gate"),
                                c.hc_mult, c.rms_norm_eps);
        block.execute(packed, row_ids, residual, row_vectors, keys_values, stream(),
                      engram_gemv_mode());
    }

    // Direct decode: waits for the rows of `layer` (staging slot `slot`) and uploads them.
    void engram_direct_upload(std::uint32_t layer, std::size_t slot) {
        auto& stage        = engram_direct;
        const auto offset  = stage.layout.offset(layer);
        const auto waiting = SyncClock::now();
        if (slot == 0) {
            sync_profile.engram_slack_seconds +=
                std::chrono::duration<double>(waiting - engram_direct_started).count();
        }
        for (auto& matched : engram_spec.matched) {
            if (matched.layer != layer || !matched.active) { continue; }
            const auto harvesting = SyncClock::now();
            engram_rows.harvest(matched, engram_workspace); // the token's prefetch
            engram_spec.wait_seconds +=
                std::chrono::duration<double>(SyncClock::now() - harvesting).count();
        }
        engram_rows.finish(stage.gathers[slot], engram_workspace);
        const auto waited = std::chrono::duration<double>(SyncClock::now() - waiting).count();
        sync_profile.engram_wait_seconds += waited;
        (slot == 0 ? sync_profile.engram_wait_first_seconds
                   : sync_profile.engram_wait_rest_seconds) += waited;
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(stage.device.p) + offset,
                                   static_cast<std::byte*>(stage.host->data()) + offset,
                                   stage.layout.slot_bytes, cudaMemcpyHostToDevice, stream()));
        CUDA_CHECK(cudaEventRecord(engram_direct_event, stream()));
        stage.upload_pending = true;
        stage.uploaded[slot] = 1;
    }

    Weight engram_direct_packed(std::uint32_t layer) {
        const StoredMatrix staged{0, 0, engram_direct.layout.slot_bytes, engram_rows.format(),
                                  {c.engram.columns(), c.engram.head_dim}};
        return record_weight(staged, static_cast<std::byte*>(engram_direct.device.p) +
                                         engram_direct.layout.offset(layer));
    }

    void engram_early_buffers() {
        auto& stage        = engram_direct;
        const auto slots   = stage.layout.layers.size();
        const auto vectors = std::size_t(c.engram.columns()) * c.engram.head_dim;
        const auto width   = std::size_t(c.hc_mult + 1) * c.hidden_size;
        stage.early_vectors = DeviceBuffer(slots * vectors * 2);
        stage.early_keys    = DeviceBuffer(slots * width * 4);
    }

    Tensor engram_early_keys(std::size_t slot) {
        const auto width = int((c.hc_mult + 1) * c.hidden_size);
        return Tensor(static_cast<std::byte*>(engram_direct.early_keys.p) +
                          slot * std::size_t(width) * 4,
                      DType::FP32, {width, 1});
    }

    // ENGRAM_PROJECT_EARLY (ProgramToggles::engram_project_early): called where the device
    // would otherwise idle before `layer` (the previous layer's CPU-lane gate). When the direct
    // rows of `layer` are complete (no host wait), they are uploaded and gathered + projected
    // now (EngramBlock::project, which does not read the residual) into a step-scoped slot;
    // engram(layer) then only runs the gate. The same kernels on the same inputs: bitwise.
    void engram_project_early(std::uint32_t layer) {
        auto& stage = engram_direct;
        if (!options.toggles.engram_project_early || !lean_step || !stage.active ||
            engram_column != 0 || layer >= ownership.end) {
            return;
        }
        const auto index = stage.layout.slot(layer);
        if (index < 0) { return; }
        const auto slot = std::size_t(index);
        if (stage.uploaded[slot] || stage.projected[slot] ||
            !engram_rows.ready(stage.gathers[slot])) {
            return;
        }
        for (const auto& matched : engram_spec.matched) {
            if (matched.layer == layer && matched.active && !engram_rows.ready(matched)) {
                return;
            }
        }
        if (!stage.early_keys.p) { return; } // allocated at step start (engram_direct_start)
        const auto vectors = std::size_t(c.engram.columns()) * c.engram.head_dim;
        engram_direct_upload(layer, slot);
        const auto prefix = "text/layers/" + std::to_string(layer) + "/engram/";
        const EngramBlock block(model.weight(prefix + "projection"), vector(prefix + "gate"),
                                c.hc_mult, c.rms_norm_eps);
        Tensor row_vectors(static_cast<std::byte*>(stage.early_vectors.p) + slot * vectors * 2,
                           DType::BF16, {int(vectors), 1});
        auto keys_values = engram_early_keys(slot);
        block.project(engram_direct_packed(layer), row_ids, 1, row_vectors, keys_values,
                      stream(), engram_gemv_mode());
        stage.projected[slot] = 1;
        ++stage.early;
    }

    // Fast layer: the Engram projection runs on GEMV v2 (bitwise projection_fp32 at T=1).
    int engram_gemv_mode() const noexcept {
        return fast_layer(FastLayerBit::engram_gemv) ? int(options.gemv_v2_mode ? options.gemv_v2_mode : 1) : 0;
    }

    // ---- batched DSpark verification undo (Program::verify_columns / retain_verified) --------
    // Allocates the undo buffers once (a few MiB at most) and saves the ring rows that a
    // `count`-column pass from position `begin` overwrites; stream-ordered before the pass.
    void begin_verify_undo(std::uint32_t begin, std::uint32_t count) {
        device.bind_to_current_thread();
        auto& undo = verify_undo;
        if (undo.window_index.empty()) {
            undo.window_index.assign(layers.size(), -1);
            undo.tail_index.assign(layers.size(), -1);
            int windows = 0, tails = 0;
            for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                if (layers[layer].window.bytes) { undo.window_index[layer] = windows++; }
                if (layers[layer].tail_values.bytes) {
                    if (layers[layer].tail_logits.bytes != layers[layer].tail_values.bytes) {
                        throw std::logic_error("DeepSeek verify undo: tail plane extents differ");
                    }
                    undo.tail_index[layer] = tails++;
                    undo.tail_bytes = layers[layer].tail_values.bytes;
                }
            }
            undo.window_row = std::size_t(c.head_dim) * 2;
            const auto window_bytes =
                std::size_t(windows) * verification_max_columns * undo.window_row;
            const auto tail_bytes =
                std::size_t(tails) * verification_max_columns * 2 * undo.tail_bytes;
            if (window_bytes) { undo.window = DeviceBuffer(window_bytes); }
            if (tail_bytes) { undo.tails = DeviceBuffer(tail_bytes); }
        }
        if (!count || count > verification_max_columns) {
            throw std::invalid_argument("DeepSeek verify undo: column count");
        }
        undo.recorded  = false;
        undo.recording = true;
        undo.begin     = begin;
        undo.count     = count;
        undo.histories.clear();
        undo.tail_written.assign(layers.size(), 0);
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            const auto index = undo.window_index[layer];
            if (index < 0) { continue; }
            auto* saved = static_cast<std::byte*>(undo.window.p) +
                          std::size_t(index) * verification_max_columns * undo.window_row;
            const auto* ring = static_cast<const std::byte*>(layers[layer].window.p);
            for (const auto& span : ring_spans(begin, count, c.sliding_window)) {
                CUDA_CHECK(cudaMemcpyAsync(saved + std::size_t(span.offset) * undo.window_row,
                                           ring + std::size_t(span.slot) * undo.window_row,
                                           std::size_t(span.count) * undo.window_row,
                                           cudaMemcpyDeviceToDevice, stream()));
            }
        }
    }

    // Copies both tail planes of `layer` after the current column's compressor (compress()).
    void snapshot_verify_tails(std::uint32_t layer) {
        auto& undo = verify_undo;
        const auto index = undo.tail_index.at(layer);
        if (index < 0 || next < undo.begin) {
            throw std::logic_error("DeepSeek verify undo: tail outside the recorded pass");
        }
        const auto column = next - undo.begin;
        if (column >= undo.count) {
            throw std::logic_error("DeepSeek verify undo: tail outside the recorded pass");
        }
        if (column == 0) { undo.tail_written.at(layer) = 1; }
        if (!verification_tail_snapshot(column, undo.count)) { return; }
        auto* saved = static_cast<std::byte*>(undo.tails.p) +
                      (std::size_t(index) * verification_max_columns + column) * 2 * undo.tail_bytes;
        CUDA_CHECK(cudaMemcpyAsync(saved, layers[layer].tail_values.p, undo.tail_bytes,
                                   cudaMemcpyDeviceToDevice, stream()));
        CUDA_CHECK(cudaMemcpyAsync(saved + undo.tail_bytes, layers[layer].tail_logits.p,
                                   undo.tail_bytes, cudaMemcpyDeviceToDevice, stream()));
    }

    void end_verify_undo(bool completed) noexcept {
        verify_undo.recording = false;
        verify_undo.recorded  = completed &&
                               verify_undo.histories.size() == std::size_t(verify_undo.count) + 1;
    }

    // Keeps the first `keep` columns of the recorded pass (see verification_undo.h).
    void retain_verified(std::uint32_t keep) {
        auto& undo = verify_undo;
        check_verification_retain(keep, undo.count, undo.recorded);
        device.bind_to_current_thread();
        if (keep < undo.count) {
            const auto end = undo.begin + keep;
            for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                const auto index = undo.window_index[layer];
                if (index >= 0) {
                    const auto* saved = static_cast<const std::byte*>(undo.window.p) +
                        std::size_t(index) * verification_max_columns * undo.window_row;
                    auto* ring = static_cast<std::byte*>(layers[layer].window.p);
                    for (const auto& span : ring_spans(end, undo.count - keep, c.sliding_window)) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            ring + std::size_t(span.slot) * undo.window_row,
                            saved + std::size_t(keep + span.offset) * undo.window_row,
                            std::size_t(span.count) * undo.window_row, cudaMemcpyDeviceToDevice,
                            stream()));
                    }
                }
                const auto tail = undo.tail_index[layer];
                if (tail >= 0 && undo.tail_written[layer]) {
                    const auto* saved = static_cast<const std::byte*>(undo.tails.p) +
                        (std::size_t(tail) * verification_max_columns + keep - 1) * 2 *
                            undo.tail_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(layers[layer].tail_values.p, saved, undo.tail_bytes,
                                               cudaMemcpyDeviceToDevice, stream()));
                    CUDA_CHECK(cudaMemcpyAsync(layers[layer].tail_logits.p, saved + undo.tail_bytes,
                                               undo.tail_bytes, cudaMemcpyDeviceToDevice,
                                               stream()));
                }
            }
            history = undo.histories.at(keep);
            std::erase_if(dspark_taps, [&](const DSparkTap& tap) { return tap.position >= end; });
            next = end;
        }
        undo.recorded = false;
    }
    // ---- end batched DSpark verification undo --------------------------------------------------

    // projected_values/projected_logits (batched prefill): this column's compressor projections,
    // already computed (prefill::direct_gemm, bitwise the projections of execute).
    void compress(std::uint32_t layer, const Tensor& input, const std::string& prefix,
                  const Tensor& freq, const Tensor& at,
                  const Tensor* projected_values = nullptr,
                  const Tensor* projected_logits = nullptr) {
        const int ratio = c.compress_ratios[layer];
        auto& state     = layers[layer];
        auto values = projected_values ? *projected_values : alloc(DType::FP32, c.head_dim),
             logits = projected_logits ? *projected_logits : alloc(DType::FP32, c.head_dim),
             latent        = alloc(DType::BF16, c.head_dim);
        auto tail_values   = bank(state.tail_values, c.head_dim, 2, DType::FP32),
             tail_logits   = bank(state.tail_logits, c.head_dim, 2, DType::FP32);
        const Weight* gate = ratio == 2 ? &model.weight(prefix + "compressor/gate") : nullptr;
        const CompressorBlock compressor(model.weight(prefix + "compressor/kv"), gate,
                                         vector(prefix + "compressor/norm"), ratio, c.rms_norm_eps);
        compressor.execute(input, at, sequence, ratio == 2 ? &tail_values : nullptr,
                           ratio == 2 ? &tail_logits : nullptr, values,
                           ratio == 2 ? &logits : nullptr, latent, stream(), fast_layer(FastLayerBit::projection_f32),
                           projected_values != nullptr);
        if (ratio == 2) {
            ops::paired_ring_write(values, logits, at, sequence, source_row, tail_values,
                                   tail_logits, stream());
            if (verify_undo.recording) { snapshot_verify_tails(layer); }
        }
        if ((next + 1) % ratio != 0) { return; }
        auto key_raw = alloc(DType::FP32, c.index_head_dim);
        project(latent, prefix + "indexer/key", key_raw);
        auto key      = normalize(key_raw, prefix + "indexer/key_norm");
        const int row = static_cast<int>((next + 1) / ratio - 1);
        scalar(group_position, row * ratio);
        scalar(compressed_position, row);
        rotate(key, group_position, freq, 1);
        round(key, ops::BlockFloatRounding::E2M1_E8M0);
        rotate(latent, group_position, freq, 1);
        round(latent, ops::BlockFloatRounding::E2M1_E4M3);
        auto keys    = bank(state.keys, c.index_head_dim, capacity),
             latents = bank(state.latents, c.head_dim, capacity);
        ops::mqa_ring_write(key, compressed_position, sequence, keys, stream());
        ops::mqa_ring_write(latent, compressed_position, sequence, latents, stream());
    }

    // projected_query/projected_weights (batched prefill): this column's indexer query and weight
    // projections, already computed (prefill::direct_gemm, bitwise project()).
    void index(std::uint32_t layer, const Tensor& qr, const Tensor& input,
               const std::string& prefix, const Tensor& freq, const Tensor& at,
               Tensor& topk, Tensor& candidates,
               const Tensor* projected_query = nullptr,
               const Tensor* projected_weights = nullptr) {
        const auto source = c.kv_source_of(layer);
        if (source < 0) { throw std::runtime_error("DeepSeek: missing compressed cache owner"); }
        auto query_raw = projected_query ? *projected_query
                                         : alloc(DType::FP32, c.index_heads * c.index_head_dim),
             query     = alloc(DType::BF16, c.index_heads * c.index_head_dim),
             weights   = projected_weights ? *projected_weights : alloc(DType::FP32, c.index_heads),
             scores    = alloc(DType::FP32, capacity);
        if (!projected_query) {
            attention_ops.measure("indexer_query", stream(), [&] {
                project(qr, prefix + "indexer/query", query_raw);
            });
        }
        cast_rotate(query_raw, query, at, freq, c.index_heads);
        round(query, ops::BlockFloatRounding::E2M1_E8M0);
        if (!projected_weights) {
            attention_ops.measure("indexer_weights", stream(), [&] {
                project(input, prefix + "indexer/weights", weights);
            });
        }
        scalar(count, static_cast<int>((next + 1) / c.compress_ratios[layer]));
        const auto keys = bank(layers[source].keys, c.index_head_dim, capacity);
        const auto shaped =
            query.reshape({static_cast<int>(c.index_head_dim), static_cast<int>(c.index_heads), 1});
        const Tensor* mask = static_cast<int>(layer) > c.candidate_source && c.candidate_source >= 0
                                 ? &candidates
                                 : nullptr;
        attention_ops.measure("weighted_relu_scores", stream(), [&] {
            ops::weighted_relu_scores(shaped, weights, keys, count, sequence,
                                      1 / std::sqrt(float(c.index_head_dim)) /
                                          std::sqrt(float(c.index_heads)),
                                      mask, c.candidate_block_size, scores, stream(),
                                      static_cast<int>((next + 1) / c.compress_ratios[layer]));
        });
        if (static_cast<int>(layer) == c.candidate_source) {
            auto scratch = alloc(DType::FP32,
                                 (capacity + c.candidate_block_size - 1) / c.candidate_block_size);
            attention_ops.measure("prefix_block_candidates", stream(), [&] {
                ops::prefix_block_candidates(scores, count, c.candidate_block_size, c.candidate_blocks,
                                             candidates, scratch, stream());
            });
        }
        attention_ops.measure("prefix_topk", stream(), [&] {
            ops::prefix_topk(scores, count, topk, stream());
        });
    }

    struct AttentionInput {
        Tensor input, query, kv;
    };

    // fused_input/fused_input32: the attention input norm already computed with the HC
    // coefficients (fast layer, fused_coefficients); otherwise it is normalized here.
    AttentionInput attention_input(std::uint32_t layer, Tensor& residual,
                                   const Tensor* previous, Tensor& topk, Tensor& candidates,
                                   const std::string& prefix, bool write_window,
                                   const Tensor* fused_input = nullptr,
                                   const Tensor* fused_input32 = nullptr) {
        const auto attention = prefix + "attention/";
        const auto freq      = frequencies_for(layer);
        Tensor input, input32;
        if (fused_input != nullptr && fused_input32 != nullptr) {
            input   = *fused_input;
            input32 = *fused_input32;
        } else {
            input32 = alloc(DType::FP32, c.hidden_size);
            attention_ops.measure("input_norm", stream(), [&] {
                input = normalize(residual, prefix + "attention_norm", &input32, previous,
                                  c.hc_mult);
            });
        }
        auto query_a = alloc(DType::FP32, c.q_lora_rank), kv_raw = alloc(DType::FP32, c.head_dim);
        bool grouped = false;
        if (fast_layer(FastLayerBit::grouped_qkv) && options.gemv_v2_mode && input.ne[1] == 1) {
            // query_a and kv share format and K: one GEMV v2 launch (bitwise each projection)
            attention_ops.measure("query_a_kv", stream(), [&] {
                const auto& weight_a  = model.weight(attention + "query_a");
                const auto& weight_kv = model.weight(attention + "kv");
                const ops::detail::GgufGemvProblem problems[2] = {{&weight_a, &input, &query_a},
                                                                  {&weight_kv, &input, &kv_raw}};
                grouped = ops::detail::try_gguf_gemv_v2_grouped(
                    problems, stream(), static_cast<ops::detail::GemvV2Mode>(options.gemv_v2_mode));
            });
        }
        if (!grouped) {
            attention_ops.measure("query_a", stream(), [&] {
                project(input, attention + "query_a", query_a);
            });
            attention_ops.measure("kv_projection", stream(), [&] {
                project(input, attention + "kv", kv_raw);
            });
        }
        auto qr32 = alloc(DType::FP32, c.q_lora_rank);
        Tensor qr, kv;
        auto window = bank(layers[layer].window, c.head_dim, c.sliding_window);
        bool fused_kv = false;
        if (fast_layer(FastLayerBit::qkv_norm) && write_window && input.ne[1] == 1) {
            // query_a/kv norms, kv rope + E4M3 round and the window write in one launch
            qr = alloc(DType::BF16, c.q_lora_rank);
            kv = alloc(DType::BF16, c.head_dim);
            attention_ops.measure("query_kv_norm", stream(), [&] {
                fused_kv = fast::query_kv_norm(
                    query_a, vector(attention + "query_a_norm"), kv_raw,
                    vector(attention + "kv_norm"), c.rms_norm_eps, position, sequence, freq,
                    static_cast<int>(c.rope_dim), qr, qr32, kv, window, stream());
            });
        }
        if (!fused_kv) {
            attention_ops.measure("query_kv_norm", stream(), [&] {
                qr = normalize(query_a, attention + "query_a_norm", &qr32);
                kv = normalize(kv_raw, attention + "kv_norm");
            });
            attention_ops.measure("kv_rope_round", stream(), [&] {
                rotate(kv, position, freq, 1);
                round(kv, ops::BlockFloatRounding::E4M3_E8M0);
            });
            if (write_window) {
                attention_ops.measure("window_write", stream(), [&] {
                    ops::mqa_ring_write(kv, position, sequence, window, stream());
                });
            }
        }
        auto query_raw = alloc(DType::FP32, c.num_attention_heads * c.head_dim),
             query     = alloc(DType::BF16, c.num_attention_heads * c.head_dim);
        attention_ops.measure("query_b", stream(), [&] {
            project(qr, attention + "query_b", query_raw);
        });
        attention_ops.measure("query_rope_cast", stream(), [&] {
            cast_rotate(query_raw, query, position, freq, c.num_attention_heads);
        });
        if (c.kv_source[layer]) {
            attention_ops.measure("compressor", stream(), [&] {
                compress(layer, input, attention, freq, position);
            });
        }
        if (c.index_source[layer]) {
            attention_ops.measure("indexer_total", stream(), [&] {
                index(layer, qr32, input32, attention, freq, position, topk, candidates);
            });
        }
        return {input, query, kv};
    }

    // rotated: the attention kernel already applied the inverse rope and the E4M3 round.
    void attention_output(std::uint32_t layer, Tensor& residual,
                          const Coefficients& coefficients, const std::string& prefix,
                          const Tensor& input, Tensor& output, std::span<const float> before,
                          bool rotated = false) {
        const auto attention = prefix + "attention/";
        const auto freq = frequencies_for(layer);
        if (!rotated) {
            attention_ops.measure("output_rope_round", stream(), [&] {
                rotate(output, position, freq, c.num_attention_heads, true);
                round(output, ops::BlockFloatRounding::E4M3_E8M0);
            });
        }
        auto latent           = alloc(DType::FP32, c.o_groups * c.o_lora_rank);
        const auto& whole     = model.weight(attention + "output_a");
        const int group_width = c.num_attention_heads * c.head_dim / c.o_groups;
        attention_ops.measure("output_a", stream(), [&] {
            if (options.gemv_v2_mode && c.o_groups <= 8) {
                std::array<Weight, 8> weights;
                std::array<Tensor, 8> inputs;
                std::array<Tensor, 8> outputs;
                std::array<ops::detail::GgufGemvProblem, 8> problems;
                for (std::uint32_t group = 0; group < c.o_groups; ++group) {
                    auto& part           = weights[group];
                    part                 = whole;
                    const auto row_bytes = whole.payload_bytes / whole.n;
                    part.qdata           = static_cast<const std::byte*>(whole.qdata) +
                                           group * c.o_lora_rank * row_bytes;
                    part.n = part.shape[0] = part.padded_shape[0] = c.o_lora_rank;
                    inputs[group] =
                        Tensor(static_cast<std::uint16_t*>(output.data) + group * group_width,
                               DType::BF16, {group_width, 1});
                    outputs[group] =
                        matrix(static_cast<float*>(latent.data) + group * c.o_lora_rank,
                               DType::FP32, c.o_lora_rank);
                    problems[group] = {&part, &inputs[group], &outputs[group]};
                }
                if (ops::detail::try_gguf_gemv_v2_grouped(
                        std::span(problems).first(c.o_groups), stream(),
                        static_cast<ops::detail::GemvV2Mode>(options.gemv_v2_mode))) {
                    return;
                }
            }
            if (options.fast_dense && c.o_groups == 8 && group_width == 4096 &&
                c.o_lora_rank == 1024) {
                auto grouped = output.reshape({4096, 8});
                auto result  = latent.reshape({1024, 8});
                if (ops::detail::try_gguf_grouped_projection_fp32(grouped, whole, result, 8,
                                                                  stream(), false)) {
                    return;
                }
            }
            for (std::uint32_t group = 0; group < c.o_groups; ++group) {
                auto part            = whole;
                const auto row_bytes = whole.payload_bytes / whole.n;
                part.qdata =
                    static_cast<const std::byte*>(whole.qdata) + group * c.o_lora_rank * row_bytes;
                part.n = part.shape[0] = part.padded_shape[0] = c.o_lora_rank;
                Tensor grouped(static_cast<std::uint16_t*>(output.data) + group * group_width,
                               DType::BF16, {group_width, 1});
                auto result = matrix(static_cast<float*>(latent.data) + group * c.o_lora_rank,
                                     DType::FP32, c.o_lora_rank);
                ops::projection_fp32(grouped, part, result, stream());
            }
        });
        auto latent16 = alloc(DType::BF16, c.o_groups * c.o_lora_rank),
             result   = alloc(DType::FP32, c.hidden_size);
        attention_ops.measure("output_b", stream(), [&] {
            ops::cast_fp32_to_bf16(latent, latent16, stream());
            project(latent16, attention + "output_b", result);
        });
        attention_ops.measure("hc_post", stream(), [&] {
            ops::manifold_hc_post(result, coefficients.post, coefficients.comb, c.hc_mult, residual,
                                  stream());
        });
        audit_sublayer(layer, true, before, input, result, coefficients, residual);
    }

    // ProgramToggles::fast_layer_check: the reference sparse_mqa (+ output rope/round) of the
    // decode step into shadow buffers, compared bitwise with the fast kernel's output; also
    // the bare attention (no epilogue) of both kernels. Synchronizes; logs mismatches and dumps
    // the first mismatching call's inputs (INFERNIX_DEEPSEEK_FAST_LAYER_CHECK_DUMP).
    void check_fast_attention(std::uint32_t layer, const Tensor& query, const Tensor& window,
                              const Tensor* latents, const Tensor* selected,
                              const std::string& sinks_name, const Tensor& output) {
        const auto freq   = frequencies_for(layer);
        const auto sinks  = vector(sinks_name);
        const float scale = 1 / std::sqrt(float(c.head_dim));
        const int heads   = static_cast<int>(c.num_attention_heads);
        auto make = [&] {
            return alloc(DType::BF16, heads * static_cast<int>(c.head_dim))
                .reshape({static_cast<int>(c.head_dim), heads, 1});
        };
        auto reference = make(), bare_reference = make(), bare_fast = make();
        ops::sparse_mqa(query, window, position, sequence, sinks, c.sliding_window, latents,
                        selected, scale, reference, stream(), ops::SparseMqaPrecision::fp32);
        CUDA_CHECK(cudaMemcpyAsync(bare_reference.data, reference.data, reference.bytes(),
                                   cudaMemcpyDeviceToDevice, stream()));
        // rotate()/round() take the flat [heads * head_dim] vector, as attention_output does
        Tensor flat(reference.data, DType::BF16, {heads * static_cast<int>(c.head_dim)});
        rotate(flat, position, freq, heads, true);
        round(flat, ops::BlockFloatRounding::E4M3_E8M0);
        if (!fast::sparse_mqa_fp32(query, window, position, sequence, sinks,
                                   int(c.sliding_window), latents, selected, scale, bare_fast,
                                   nullptr, int(c.rope_dim), stream())) {
            throw std::runtime_error("fast_layer_check: bare fast attention not served");
        }
        if (fast_check_words.bytes < 64) { fast_check_words = DeviceBuffer(64); }
        auto* words             = static_cast<unsigned*>(fast_check_words.p);
        const unsigned initial[4] = {0, 0xFFFFFFFFU, 0, 0xFFFFFFFFU};
        CUDA_CHECK(cudaMemcpy(words, initial, sizeof(initial), cudaMemcpyHostToDevice));
        if (!fast::compare_bf16(output, reference, words, stream()) ||
            !fast::compare_bf16(bare_fast, bare_reference, words + 2, stream())) {
            throw std::runtime_error("fast_layer_check: compare not served");
        }
        CUDA_CHECK(cudaStreamSynchronize(stream()));
        unsigned result[4];
        CUDA_CHECK(cudaMemcpy(result, words, sizeof(result), cudaMemcpyDeviceToHost));
        ++fast_check_calls;
        if (result[0] == 0 && result[2] == 0) { return; }
        const int selected_count = selected ? selected->ne[0] : 0;
        std::vector<std::int32_t> rows(static_cast<std::size_t>(selected_count), 0);
        if (selected_count) {
            CUDA_CHECK(cudaMemcpy(rows.data(), selected->data, rows.size() * 4,
                                  cudaMemcpyDeviceToHost));
        }
        std::int32_t meta[2]{};
        CUDA_CHECK(cudaMemcpy(&meta[0], position.data, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&meta[1], sequence.data, 4, cudaMemcpyDeviceToHost));
        const auto negative =
            std::count_if(rows.begin(), rows.end(), [](std::int32_t r) { return r < 0; });
        const auto pos          = std::int64_t(meta[0]);
        const auto first        = std::max<std::int64_t>(0, pos - c.sliding_window + 1);
        const auto window_count = pos - first + 1;
        const auto count        = window_count + selected_count;
        auto element = [&](const Tensor& t, unsigned index) {
            std::uint16_t bits = 0;
            CUDA_CHECK(cudaMemcpy(&bits, static_cast<const std::uint16_t*>(t.data) + index, 2,
                                  cudaMemcpyDeviceToHost));
            return unsigned(bits);
        };
        const unsigned index = result[0] ? result[1] : result[3];
        std::fprintf(stderr,
                     "fast_layer_check layer=%u position=%d sequence=%d mismatches=%u "
                     "bare_mismatches=%u first=%u head=%u feature=%u fast=0x%04x ref=0x%04x "
                     "bare_fast=0x%04x bare_ref=0x%04x window_count=%lld ring=%d wrapped=%d "
                     "selected=%d negative=%lld count=%lld part_size=%lld calls=%llu\n",
                     layer, meta[0], meta[1], result[0], result[2], index,
                     index / unsigned(c.head_dim), index % unsigned(c.head_dim),
                     element(output, index), element(reference, index),
                     element(bare_fast, index), element(bare_reference, index),
                     static_cast<long long>(window_count), window.ne[1],
                     int(pos >= window.ne[1]), selected_count, static_cast<long long>(negative),
                     static_cast<long long>(count), static_cast<long long>(count / 8),
                     static_cast<unsigned long long>(fast_check_calls));
        std::fflush(stderr);
        const char* dump = std::getenv("INFERNIX_DEEPSEEK_FAST_LAYER_CHECK_DUMP");
        if (dump == nullptr || fast_check_dumped) { return; }
        fast_check_dumped = true;
        const std::string root(dump);
        auto write = [&](const char* name, const void* device_data, std::size_t bytes) {
            std::vector<std::uint8_t> host(bytes);
            CUDA_CHECK(cudaMemcpy(host.data(), device_data, bytes, cudaMemcpyDeviceToHost));
            if (auto* f = std::fopen((root + "/" + name).c_str(), "wb")) {
                std::fwrite(host.data(), 1, bytes, f);
                std::fclose(f);
            }
        };
        write("query.bin", query.data, query.bytes());
        write("window.bin", window.data, window.bytes());
        if (latents) { write("latents.bin", latents->data, latents->bytes()); }
        if (selected_count) { write("selected.bin", selected->data, rows.size() * 4); }
        write("sinks.bin", sinks.data, sinks.bytes());
        write("freq.bin", freq.data, freq.bytes());
        write("fast.bin", output.data, output.bytes());
        write("reference.bin", reference.data, reference.bytes());
        write("bare_fast.bin", bare_fast.data, bare_fast.bytes());
        write("bare_reference.bin", bare_reference.data, bare_reference.bytes());
        if (auto* f = std::fopen((root + "/meta.txt").c_str(), "w")) {
            std::fprintf(f,
                         "layer %u\nposition %d\nsequence %d\nwindow_size %d\nring %d\n"
                         "selected %d\ncapacity %d\nheads %d\nwidth %d\nrotary_dim %d\n",
                         layer, meta[0], meta[1], int(c.sliding_window), window.ne[1],
                         selected_count, latents ? latents->ne[1] : 0, heads, int(c.head_dim),
                         int(c.rope_dim));
            std::fclose(f);
        }
        std::fprintf(stderr, "fast_layer_check dumped layer=%u to %s\n", layer, dump);
        std::fflush(stderr);
    }

    void attention(std::uint32_t layer, Tensor& residual, const Tensor* previous,
                   const Coefficients& coefficients, Tensor& topk, Tensor& candidates,
                   const std::string& prefix, const Tensor* fused_input = nullptr,
                   const Tensor* fused_input32 = nullptr) {
        auto scope = workspace.scope();
        const auto before = audit ? snapshot(residual) : std::vector<float>{};
        const auto prepared = attention_input(layer, residual, previous, topk, candidates, prefix,
                                              true, fused_input, fused_input32);
        const auto attention = prefix + "attention/";
        const auto window = bank(layers[layer].window, c.head_dim, c.sliding_window);
        const auto& query = prepared.query;
        const auto source = c.kv_source_of(layer);
        Tensor latents;
        if (c.compress_ratios[layer]) {
            latents = bank(layers[source].latents, c.head_dim, capacity);
        }
        const auto selected_count = c.compress_ratios[layer]
            ? std::min(c.index_topk, (next + 1) / c.compress_ratios[layer]) : 0U;
        Tensor selected_rows;
        if (selected_count) {
            selected_rows = Tensor(topk.data, DType::I32, {static_cast<int>(selected_count), 1});
        }
        auto output             = alloc(DType::BF16, c.num_attention_heads * c.head_dim);
        const auto shaped_query = query.reshape(
            {static_cast<int>(c.head_dim), static_cast<int>(c.num_attention_heads), 1});
        auto shaped_output = output.reshape(
            {static_cast<int>(c.head_dim), static_cast<int>(c.num_attention_heads), 1});
        bool rotated = false;
        attention_ops.measure("sparse_mqa", stream(), [&] {
            if (options.attention_fp64_partitioned) {
                ops::detail::sparse_mqa_candidate(
                    false, shaped_query, window, position, sequence, vector(attention + "sinks"),
                    c.sliding_window, selected_count ? &latents : nullptr,
                    selected_count ? &selected_rows : nullptr, 1 / std::sqrt(float(c.head_dim)),
                    shaped_output, stream(), false, false, false, true);
                return;
            }
            if (fast_layer(FastLayerBit::sparse_mqa) && options.attention_fp32) {
                // FP32 partitioned kernel + output rope/round epilogue (bitwise identical)
                const auto freq = frequencies_for(layer);
                rotated         = fast::sparse_mqa_fp32(
                    shaped_query, window, position, sequence, vector(attention + "sinks"),
                    int(c.sliding_window), selected_count ? &latents : nullptr,
                    selected_count ? &selected_rows : nullptr, 1 / std::sqrt(float(c.head_dim)),
                    shaped_output, &freq, int(c.rope_dim), stream());
                if (rotated) { return; }
            }
            ops::sparse_mqa(shaped_query, window, position, sequence, vector(attention + "sinks"),
                            c.sliding_window, selected_count ? &latents : nullptr,
                            selected_count ? &selected_rows : nullptr,
                            1 / std::sqrt(float(c.head_dim)), shaped_output, stream(),
                            options.attention_fp32 ? ops::SparseMqaPrecision::fp32
                                                   : ops::SparseMqaPrecision::fp64);
        });
        if (rotated && options.toggles.fast_layer_check) {
            check_fast_attention(layer, shaped_query, window, selected_count ? &latents : nullptr,
                                 selected_count ? &selected_rows : nullptr, attention + "sinks",
                                 shaped_output);
        }
        attention_output(layer, residual, coefficients, prefix, prepared.input, output, before,
                         rotated);
    }

    void read_matrix(const StoredMatrix& stored, std::span<std::byte> destination) {
        auto found = files.find(stored.file);
        if (found == files.end()) {
            found = files
                        .emplace(stored.file, ReadOnlyFile(model.storage().file_path(stored.file),
                                                           FileMapping::None))
                        .first;
        }
        auto& file = found->second;
        if (destination.size() != stored.bytes || stored.offset > file.current_bytes() ||
            stored.bytes > file.current_bytes() - stored.offset) {
            throw std::runtime_error("DeepSeek: original expert matrix outside GGUF source");
        }
        const auto address = reinterpret_cast<std::uintptr_t>(read_ring.data());
        auto* aligned      = read_ring.data() + ((4096 - address % 4096) % 4096);
        std::size_t copied = 0;
        while (copied < destination.size()) {
            const auto at    = stored.offset + copied;
            const auto block = at / 4096 * 4096;
            const auto skip  = static_cast<std::size_t>(at - block);
            const auto wanted =
                std::min<std::size_t>(destination.size() - copied, 64 * 4096 - skip);
            const auto requested = (skip + wanted + 4095) / 4096 * 4096;
            const auto received  = file.read_direct(block, {aligned, requested});
            if (received < skip + wanted) {
                throw std::runtime_error("DeepSeek: short original expert read");
            }
            std::memcpy(destination.data() + copied, aligned + skip, wanted);
            copied += wanted;
            read_bytes += received;
        }
    }

    // CPU_MISS=host: a decode upload of an expert that is not VRAM-resident moves nothing
    // between tiers (no per-token promotion or demotion).
    bool hold_decode_tiers() const noexcept {
        return cpu_policy && options.cpu_miss.mode == CpuMissMode::host;
    }

    ExpertBlock expert(std::uint32_t layer, std::uint32_t id, bool hold_tiers = false) {
        if (residency) {
            ++counters.expert_loads;
            const auto weights = residency->load(layer, id, lean_step, hold_tiers);
            return ExpertBlock(weights[0], weights[1], weights[2], c.swiglu_limit, options.fast_experts);
        }
        const auto stored = model.storage().expert(layer, id);
        std::array<Weight, 3> weights;
        std::size_t host_offset = 0, device_offset = 0, role = 0;
        ++counters.experts.requests;
        ++counters.experts.source_loads;
        const auto waited = std::chrono::steady_clock::now();
        device.synchronize();
        if (options.profile) {
            counters.experts.wait_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - waited).count();
        }
        for (const auto* part : {&stored.gate, &stored.up, &stored.down}) {
            auto destination = std::span<std::byte>(expert_host).subspan(host_offset, part->bytes);
            const auto reading = std::chrono::steady_clock::now();
            read_matrix(*part, destination);
            const auto uploading = std::chrono::steady_clock::now();
            expert_device.copy_from_host(destination.data(), destination.size(), device_offset);
            if (options.profile) {
                counters.experts.source_seconds +=
                    std::chrono::duration<double>(uploading - reading).count();
                counters.experts.upload_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - uploading)
                        .count();
            }
            counters.experts.upload_bytes += destination.size();
            weights[role++] =
                record_weight(*part, static_cast<std::byte*>(expert_device.p) + device_offset);
            host_offset += part->bytes;
            device_offset = (device_offset + part->bytes + 255) / 256 * 256;
        }
        return ExpertBlock(weights[0], weights[1], weights[2], c.swiglu_limit, options.fast_experts);
    }

    std::uint64_t cpu_expert_work(const Tensor& input) const {
        return std::uint64_t(3) * c.hidden_size * c.moe_intermediate_size * input.ne[1];
    }

    // The CPU-or-GPU decision of execute_cpu_expert (cost policy, reuse promotions, counters).
    bool choose_cpu_route(std::uint32_t layer, std::uint32_t id, const Tensor& input) {
        if (!cpu_policy || !residency) { return false; }
        const auto stored = model.storage().expert(layer, id);
        const auto work   = cpu_expert_work(input);
        const auto resident = residency->device_resident(layer, id);
        const auto admitted = residency->promotion_allowed(layer, id);
        auto choice = cpu_policy->choose(stored.bytes(), work, resident, admitted,
                                         counters.observed_cpu_load);
        if (options.reuse_promotions) {
            if (expert_observed_uses.empty()) {
                expert_observed_uses.resize(std::size_t(c.num_hidden_layers) * c.num_experts);
            }
            auto& uses = expert_observed_uses.at(std::size_t(layer) * c.num_experts + id);
            if (uses != UINT64_MAX) { ++uses; }
            if (choice.cpu && options.cpu_miss.mode == CpuMissMode::automatic && admitted &&
                !choice.calibration && !resident) {
                const auto cache = residency->stats();
                const auto gpu_seconds = 2.0 * work / (options.cpu_miss.gpu_gflops * 1e9);
                const auto upload_seconds = cache.upload_bytes && cache.upload_seconds > 0
                    ? stored.bytes() * cache.upload_seconds / cache.upload_bytes
                    : std::max(0.0, choice.upload_seconds - gpu_seconds);
                if (cache.device_capacity >= stored.bytes() &&
                    expert_reuse_decision(std::min<std::uint64_t>(uses, 32),
                        {choice.cpu_seconds, upload_seconds, gpu_seconds}).force_upload) {
                    choice.cpu = false;
                    ++counters.cpu_reuse_promotions;
                }
            }
        }
        counters.predicted_cpu_seconds += choice.cpu_seconds;
        counters.predicted_upload_seconds += choice.upload_seconds;
        if (!choice.cpu) {
            ++counters.gpu_expert_choices;
            return false;
        }
        ++counters.cpu_misses;
        counters.cpu_budget_misses += choice.budget_limited;
        counters.cpu_calibrations += choice.calibration;
        return true;
    }

    // Host-mode split upload (CpuMissOptions::host_split_upload, sync-lean decode): of this
    // layer's CPU routes whose RAM frame is ready, the last `count` in route order run on the GPU
    // instead (streamed staging upload with the tiers held: no promotion, no tier change) while
    // the lane computes the others. A fixed setting moves up to that many; auto (-1) picks the
    // count that minimizes max(lane time of the routes left, upload + GPU time of the moved
    // ones) from the configured rates only, so the placement does not depend on timing samples.
    void split_host_routes(std::uint32_t layer, std::span<const std::int32_t> chosen,
                           const Tensor& input, std::vector<DecodeRouteKind>& kinds) {
        const auto setting = options.cpu_miss.host_split_upload;
        if (!setting || !sync_lean_ready()) { return; }
        std::vector<std::uint32_t> movable;
        std::size_t cpu_routes = 0;
        double movable_bytes   = 0;
        for (std::uint32_t route = 0; route < kinds.size(); ++route) {
            if (kinds[route] != DecodeRouteKind::cpu) { continue; }
            ++cpu_routes;
            const auto id = static_cast<std::uint32_t>(chosen[route]);
            if (residency->host_resident(layer, id)) {
                movable.push_back(route);
                movable_bytes += double(model.storage().expert(layer, id).bytes());
            }
        }
        if (movable.empty()) { return; }
        std::size_t count = 0;
        if (setting > 0) {
            count = std::min<std::size_t>(std::size_t(setting), movable.size());
        } else {
            const auto& costs  = options.cpu_miss;
            const double bytes = movable_bytes / double(movable.size());
            const double work  = double(cpu_expert_work(input));
            const double cpu_seconds = costs.cpu_bytes_per_second > 0
                                           ? bytes / costs.cpu_bytes_per_second
                                           : 2.0 * work / (costs.cpu_gflops * 1e9);
            if (!(costs.pcie_bytes_per_second > 0) || !(cpu_seconds > 0)) { return; }
            const double gpu_seconds =
                bytes / costs.pcie_bytes_per_second + 2.0 * work / (costs.gpu_gflops * 1e9);
            double best = double(cpu_routes) * cpu_seconds;
            for (std::size_t moved = 1; moved <= movable.size(); ++moved) {
                const double cost = std::max(double(cpu_routes - moved) * cpu_seconds,
                                             double(moved) * gpu_seconds);
                if (cost < best) {
                    best  = cost;
                    count = moved;
                }
            }
        }
        for (std::size_t n = 0; n < count; ++n) {
            kinds[movable[movable.size() - 1 - n]] = DecodeRouteKind::gpu;
            ++sync_profile.split_routes;
        }
    }

    // ---- source-miss staging (INFERNIX_DEEPSEEK_MISS_PREFETCH) --------------------------------
    // Decode only: one column, a residency whose stager exists.
    bool miss_staging(const Tensor& input) const {
        return options.experts.miss_prefetch && residency && residency->miss_prefetch() &&
               input.ne[1] == 1;
    }

    // Predicts layer + 1's routes from the residual stream after this layer's attention: layer
    // + 1's ffn_norm (mixed with this layer's FFN coefficients `mix`, which layer + 1's own are
    // not known yet) and its router with its bias and the same sqrt-softplus top-k as ffn(). Only
    // fresh workspace buffers are written: the real step's values are untouched.
    void enqueue_lookahead(std::uint32_t layer, const Tensor& residual, const Tensor& mix,
                           bool force = false) {
        lookahead_enqueued = false;
        if ((!options.experts.miss_lookahead && !force) || layer + 1 >= ownership.end) { return; }
        const auto prefix = "text/layers/" + std::to_string(layer + 1) + "/";
        auto wide         = alloc(DType::FP32, c.hidden_size);
        (void)normalize(residual, prefix + "ffn_norm", &wide, &mix, c.hc_mult);
        auto logits  = alloc(DType::FP32, c.num_experts), ids = alloc(DType::I32, c.top_k_experts),
             weights = alloc(DType::FP32, c.top_k_experts);
        project(wide, prefix + "moe/router", logits);
        ops::sqrt_softplus_topk(logits, vector(prefix + "moe/router_bias"), c.top_k_experts,
                                c.routed_scaling_factor, ids, weights, stream());
        if (!lookahead_host) {
            device.bind_to_current_thread();
            lookahead_host = std::make_unique<PinnedHostBuffer>(
                (std::size_t(c.top_k_experts) * 4 + 255) / 256 * 256);
        }
        if (!lookahead_event) { lookahead_event = make_event(); }
        CUDA_CHECK(cudaMemcpyAsync(lookahead_host->data(), ids.data,
                                   std::size_t(c.top_k_experts) * 4, cudaMemcpyDeviceToHost,
                                   stream()));
        CUDA_CHECK(cudaEventRecord(lookahead_event, stream()));
        lookahead_layer    = layer + 1;
        lookahead_enqueued = true;
    }

    // Stages the predicted misses once the prediction reached the host; `block` waits for it.
    void collect_lookahead(bool block) {
        if (!lookahead_enqueued) { return; }
        if (block) {
            CUDA_CHECK(cudaEventSynchronize(lookahead_event));
        } else {
            const auto status = cudaEventQuery(lookahead_event);
            if (status == cudaErrorNotReady) {
                (void)cudaGetLastError();
                return;
            }
            CUDA_CHECK(status);
        }
        lookahead_enqueued = false;
        if (lookahead_routes.size() != c.num_hidden_layers) {
            lookahead_routes.assign(c.num_hidden_layers, {});
        }
        auto& predicted = lookahead_routes.at(lookahead_layer);
        predicted.resize(c.top_k_experts);
        std::memcpy(predicted.data(), lookahead_host->data(), predicted.size() * 4);
        residency->stage_misses(lookahead_layer, predicted, true);
    }

    // At the real routing of `layer`: scores its prediction and stages its misses.
    void stage_routes(std::uint32_t layer, std::span<const std::int32_t> chosen) {
        if (layer < lookahead_routes.size() && !lookahead_routes[layer].empty()) {
            for (const auto id : lookahead_routes[layer]) {
                ++counters.route_predictions;
                counters.route_prediction_hits +=
                    std::find(chosen.begin(), chosen.end(), id) != chosen.end();
            }
            lookahead_routes[layer].clear();
        }
        residency->stage_misses(layer, chosen, false);
    }
    // ---- end source-miss staging ----------------------------------------------------------------

    bool execute_cpu_expert(std::uint32_t layer, std::uint32_t id, const Tensor& input,
                            Tensor& output) {
        if (!choose_cpu_route(layer, id, input)) { return false; }
        const auto work = cpu_expert_work(input);
        std::vector<std::uint16_t> host_input(input.numel());
        std::vector<float> host_output(output.numel());
        auto transfer_started = std::chrono::steady_clock::now();
        device.synchronize();
        counters.host_syncs += 3;
        CUDA_CHECK(
            cudaMemcpy(host_input.data(), input.data, input.bytes(), cudaMemcpyDeviceToHost));
        counters.cpu_transfer_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - transfer_started)
                .count();
        residency->on_host(layer, id, [&](const std::array<Weight, 3>& weights) {
            const auto started = std::chrono::steady_clock::now();
            cpu::canonical_expert_avx2(weights[0], weights[1], weights[2], host_input, host_output,
                                       static_cast<std::size_t>(input.ne[1]), c.swiglu_limit,
                                       options.cpu_miss.workers, options.cpu_miss.fast_blocks);
            const auto seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            counters.cpu_miss_seconds += seconds;
            cpu_policy->observe(work, std::max(seconds, 1e-9));
            counters.calibrated_cpu_gflops = cpu_policy->cpu_gflops();
        });
        transfer_started = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaMemcpyAsync(output.data, host_output.data(), output.bytes(),
                                   cudaMemcpyHostToDevice, stream()));
        device.synchronize();
        counters.cpu_transfer_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - transfer_started)
                .count();
        counters.cpu_transfer_bytes += input.bytes() + output.bytes();
        return true;
    }

    // fused_input/fused_input32: the FFN input norm computed with the HC coefficients (fast
    // layer); used by the pipelined path, ignored by the reference path (which normalizes).
    void ffn(std::uint32_t layer, Tensor& residual, const Tensor& previous,
             const Coefficients& coefficients, const std::string& prefix,
             const Tensor* fused_input = nullptr, const Tensor* fused_input32 = nullptr) {
        if (options.toggles.async_routing || options.toggles.cpu_lane_io ||
            options.toggles.cpu_lane_overlap || lean_step) {
            ffn_pipelined(layer, residual, previous, coefficients, prefix, fused_input,
                          fused_input32);
            return;
        }
        auto scope        = workspace.scope();
        const auto before = audit ? snapshot(residual) : std::vector<float>{};
        const auto moe    = prefix + "moe/";
        auto input32      = alloc(DType::FP32, c.hidden_size);
        auto input  = normalize(residual, prefix + "ffn_norm", &input32, &previous, c.hc_mult);
        auto logits = alloc(DType::FP32, c.num_experts), ids = alloc(DType::I32, c.top_k_experts),
             weights = alloc(DType::FP32, c.top_k_experts);
        project(input32, moe + "router", logits);
        ops::sqrt_softplus_topk(logits, vector(moe + "router_bias"), c.top_k_experts,
                                c.routed_scaling_factor, ids, weights, stream());
        const bool staging = miss_staging(input);
        if (staging) { enqueue_lookahead(layer, residual, previous); }
        auto gate_up    = alloc(DType::FP32, 2 * c.moe_intermediate_size),
             activation = alloc(DType::BF16, c.moe_intermediate_size),
             result = alloc(DType::FP32, c.hidden_size), routed = alloc(DType::FP32, c.hidden_size);
        const ExpertBlock shared(model.weight(moe + "shared_gate"), model.weight(moe + "shared_up"),
                                 model.weight(moe + "shared_down"), c.swiglu_limit, options.fast_experts);
        timed(counters.shared_expert_seconds, [&] {
            shared.execute(input, gate_up, activation, result, stream(), options.gemv_v2_mode);
        });
        device.synchronize();
        counters.host_syncs += 2;
        std::vector<std::int32_t> chosen(c.top_k_experts);
        CUDA_CHECK(cudaMemcpy(chosen.data(), ids.data, chosen.size() * 4, cudaMemcpyDeviceToHost));
        if (residency) { residency->touch(layer, chosen); }
        if (staging) {
            stage_routes(layer, chosen);
            collect_lookahead(true); // the device is idle: no wait
        }
        route_prediction[layer] = chosen;
        const bool batch_remote = options.batch_borrowed_decode &&
                                  options.cpu_miss.mode != CpuMissMode::cpu && remote_expert_batch;
        Tensor routed_batch;
        std::vector<std::uint8_t> borrowed_routes;
        if (batch_remote) {
            for (const auto id : chosen) {
                if (id < 0 || id >= static_cast<int>(c.num_experts)) {
                    throw std::runtime_error("DeepSeek: routing selected invalid expert");
                }
            }
            routed_batch = workspace.alloc(DType::FP32,
                                           {int(c.hidden_size), int(c.top_k_experts)});
            borrowed_routes = remote_expert_batch(layer, chosen, input, routed_batch);
        }
        int packed_index = 0;
        for (std::uint32_t route = 0; route < c.top_k_experts; ++route) {
            if (chosen[route] < 0 || chosen[route] >= static_cast<int>(c.num_experts)) {
                throw std::runtime_error("DeepSeek: routing selected invalid expert");
            }
            const auto id     = static_cast<std::uint32_t>(chosen[route]);
            const bool remote = batch_remote
                                    ? borrowed_routes[route] != 0
                                    : options.cpu_miss.mode != CpuMissMode::cpu && remote_expert &&
                                          remote_expert(layer, id, input, routed);
            if (!remote && !execute_cpu_expert(layer, id, input, routed)) {
                const auto block = expert(layer, id, hold_decode_tiers());
                timed(counters.routed_compute_seconds, [&] {
                    block.execute(input, gate_up, activation, routed, stream(),
                                  options.gemv_v2_mode);
                });
            }
            const auto scale = matrix(static_cast<float*>(weights.data) + route, DType::FP32, 1);
            auto contribution = batch_remote && remote
                                    ? routed_batch.slice(1, packed_index++, 1)
                                    : routed;
            ops::manifold_hc_post(contribution, scale, one, 1, result, stream());
        }
        ops::manifold_hc_post(result, coefficients.post, coefficients.comb, c.hc_mult, residual,
                              stream());
        audit_sublayer(layer, false, before, input, result, coefficients, residual, &ids, &weights);
    }

    // ---- WP3 pipelined MoE decode (ProgramToggles async_routing / cpu_lane_io / overlap) -------
    // Same router, shared expert, per-route expert computations and routed accumulation order as
    // ffn(); only the host waits, the CPU lane I/O and the order in which routes are launched
    // differ. Each route writes its own output column and the six weighted contributions are added
    // to `result` afterwards in route order, exactly the sequence of manifold_hc_post calls of
    // ffn(). CPU outputs are produced by the same canonical code from the same input bytes.
    void ffn_pipelined(std::uint32_t layer, Tensor& residual, const Tensor& previous,
                       const Coefficients& coefficients, const std::string& prefix,
                       const Tensor* fused_input = nullptr,
                       const Tensor* fused_input32 = nullptr) {
        const auto ffn_started = SyncClock::now();
        struct FfnClock {
            double& seconds;
            SyncClock::time_point started;
            ~FfnClock() {
                seconds += std::chrono::duration<double>(SyncClock::now() - started).count();
            }
        } ffn_clock{sync_profile.ffn_seconds, ffn_started};
        auto scope        = workspace.scope();
        const auto before = audit ? snapshot(residual) : std::vector<float>{};
        const auto moe    = prefix + "moe/";
        const bool fused_norm = fused_input != nullptr && fused_input32 != nullptr;
        auto input32 = fused_norm ? *fused_input32 : alloc(DType::FP32, c.hidden_size);
        auto logits = alloc(DType::FP32, c.num_experts), ids = alloc(DType::I32, c.top_k_experts),
             weights = alloc(DType::FP32, c.top_k_experts);
        std::optional<Tensor> normalized;
        if (fused_norm) { normalized = *fused_input; }
        gpu_scope(sync_profile.gpu_route_seconds, [&] {
            if (!fused_norm) {
                normalized =
                    normalize(residual, prefix + "ffn_norm", &input32, &previous, c.hc_mult);
            }
            project(input32, moe + "router", logits);
            ops::sqrt_softplus_topk(logits, vector(moe + "router_bias"), c.top_k_experts,
                                    c.routed_scaling_factor, ids, weights, stream());
        });
        auto input = *normalized;
        auto gate_up    = alloc(DType::FP32, 2 * c.moe_intermediate_size),
             activation = alloc(DType::BF16, c.moe_intermediate_size),
             result     = alloc(DType::FP32, c.hidden_size);
        const auto top_k      = c.top_k_experts;
        const auto hidden     = std::size_t(c.hidden_size);
        const bool async      = options.toggles.async_routing || lean_step;
        const bool lane       = options.toggles.cpu_lane_io || options.toggles.cpu_lane_overlap ||
                          lean_step;
        const bool lane_input = lane && cpu_policy && residency && input.ne[1] == 1;
        LaneBuffers* pinned   = async || lane_input ? &lane_buffers() : nullptr;
        // Routing ids and (for the CPU lane) the layer input leave the device before the shared
        // expert is enqueued; the host then waits for these copies only.
        if (async) {
            CUDA_CHECK(cudaMemcpyAsync(pinned->ids, ids.data, std::size_t(top_k) * 4,
                                       cudaMemcpyDeviceToHost, stream()));
        }
        if (lane_input) {
            CUDA_CHECK(cudaMemcpyAsync(pinned->input, input.data, input.bytes(),
                                       cudaMemcpyDeviceToHost, stream()));
            counters.cpu_transfer_bytes += input.bytes();
        }
        if (pinned) { CUDA_CHECK(cudaEventRecord(route_event, stream())); }
        // The lookahead router runs after the routing readback point, so it never delays it.
        const bool staging = miss_staging(input);
        if (staging) { enqueue_lookahead(layer, residual, previous); }
        // Lane prefetch: layer + 1's routes predicted on the device for the lane (whole sync-lean
        // layers of this segment only; ProgramToggles::lane_prefetch).
        const bool prefetch_ahead =
            !staging && lane_input && lean_step && layer + 1 < ownership.end &&
            lane_prefetch_ready() && lane_gate_usable();
        if (lane_input && lean_step && cpu::canonical_team_affinity() != lane_prefetch_ready()) {
            cpu::set_canonical_team_affinity(lane_prefetch_ready());
        }
        if (prefetch_ahead) { enqueue_lookahead(layer, residual, previous, true); }
        const ExpertBlock shared(model.weight(moe + "shared_gate"), model.weight(moe + "shared_up"),
                                 model.weight(moe + "shared_down"), c.swiglu_limit, options.fast_experts);
        timed(counters.shared_expert_seconds, [&] {
            shared.execute(input, gate_up, activation, result, stream(), options.gemv_v2_mode);
        });
        std::vector<std::int32_t> chosen(top_k);
        if (async) {
            device.flush();
            const auto started = SyncClock::now();
            wait_event(route_event);
            note_sync(sync_route, started, true);
            std::memcpy(chosen.data(), pinned->ids, chosen.size() * 4);
        } else {
            wait_device();
            CUDA_CHECK(
                cudaMemcpy(chosen.data(), ids.data, chosen.size() * 4, cudaMemcpyDeviceToHost));
            ++counters.host_syncs;
        }
        // Sync-lean: the previous layer's lane job is past its gate on the device (this layer's
        // routing follows it in stream order); join it before any residency call of this layer.
        join_deferred_lane();
        if (residency) { residency->touch(layer, chosen); }
        if (staging) {
            // Every source miss of this layer is read now, in parallel; the lookahead reads of
            // layer + 1 follow as soon as its prediction reaches the host.
            stage_routes(layer, chosen);
            collect_lookahead(!async);
        }
        route_prediction[layer] = chosen;
        const bool batch_remote = options.batch_borrowed_decode &&
                                  options.cpu_miss.mode != CpuMissMode::cpu && remote_expert_batch;
        Tensor routed_batch;
        std::vector<std::uint8_t> borrowed_routes;
        if (batch_remote) {
            for (const auto id : chosen) {
                if (id < 0 || id >= static_cast<int>(c.num_experts)) {
                    throw std::runtime_error("DeepSeek: routing selected invalid expert");
                }
            }
            routed_batch = workspace.alloc(DType::FP32, {int(c.hidden_size), int(top_k)});
            if (lane && remote_expert_plan && remote_expert_run) {
                borrowed_routes = remote_expert_plan(layer, chosen); // run below
            } else {
                borrowed_routes = remote_expert_batch(layer, chosen, input, routed_batch);
            }
        }
        bool remote_pending = batch_remote && lane && remote_expert_plan && remote_expert_run &&
                              std::find(borrowed_routes.begin(), borrowed_routes.end(),
                                        std::uint8_t{1}) != borrowed_routes.end();
        // Worker GPU computes the borrowed routes (VRAM hits there) while this segment works.
        const auto run_remote = [&] {
            if (!remote_pending) { return; }
            remote_pending = false;
            remote_expert_run(layer, chosen, borrowed_routes, input, routed_batch);
        };
        if (!lane) {
            // ffn()'s per-route loop; only the routing readback above differs.
            auto routed      = alloc(DType::FP32, c.hidden_size);
            int packed_index = 0;
            for (std::uint32_t route = 0; route < top_k; ++route) {
                if (chosen[route] < 0 || chosen[route] >= static_cast<int>(c.num_experts)) {
                    throw std::runtime_error("DeepSeek: routing selected invalid expert");
                }
                const auto id     = static_cast<std::uint32_t>(chosen[route]);
                const bool remote = batch_remote ? borrowed_routes[route] != 0
                                                 : options.cpu_miss.mode != CpuMissMode::cpu &&
                                                       remote_expert &&
                                                       remote_expert(layer, id, input, routed);
                if (!remote && !execute_cpu_expert(layer, id, input, routed)) {
                    const auto block = expert(layer, id, hold_decode_tiers());
                    timed(counters.routed_compute_seconds, [&] {
                        block.execute(input, gate_up, activation, routed, stream(),
                                      options.gemv_v2_mode);
                    });
                }
                const auto scale =
                    matrix(static_cast<float*>(weights.data) + route, DType::FP32, 1);
                auto contribution =
                    batch_remote && remote ? routed_batch.slice(1, packed_index++, 1) : routed;
                ops::manifold_hc_post(contribution, scale, one, 1, result, stream());
                if (staging) { collect_lookahead(false); }
            }
            if (staging) { collect_lookahead(true); }
            ops::manifold_hc_post(result, coefficients.post, coefficients.comb, c.hc_mult,
                                  residual, stream());
            audit_sublayer(layer, false, before, input, result, coefficients, residual, &ids,
                           &weights);
            return;
        }
        using Kind      = DecodeRouteKind;
        auto routed_all = workspace.alloc(DType::FP32, {int(c.hidden_size), int(top_k)});
        const auto column = [&](std::uint32_t route) { return routed_all.slice(1, int(route), 1); };
        std::vector<Kind> decided(top_k, Kind::gpu);
        for (std::uint32_t route = 0; route < top_k; ++route) {
            if (chosen[route] < 0 || chosen[route] >= static_cast<int>(c.num_experts)) {
                throw std::runtime_error("DeepSeek: routing selected invalid expert");
            }
            const auto id = static_cast<std::uint32_t>(chosen[route]);
            auto slot     = column(route);
            if (batch_remote && borrowed_routes[route] != 0) {
                decided[route] = Kind::packed_remote;
            } else if (!batch_remote && options.cpu_miss.mode != CpuMissMode::cpu &&
                       remote_expert && remote_expert(layer, id, input, slot)) {
                decided[route] = Kind::slot_remote;
            } else if (lane_input && choose_cpu_route(layer, id, input)) {
                decided[route] = Kind::cpu;
            }
        }
        if (lane_input && lean_step && !staging) { split_host_routes(layer, chosen, input, decided); }
        DecodeRoutePlan plan;
        for (const auto kind : decided) { plan.push(kind); }
        const auto& kinds         = plan.kind;
        const auto& index         = plan.index;
        const std::uint32_t cpu_count = plan.cpu;
        if (lane_input) {
            if (layer_tokens.size() != c.num_hidden_layers) {
                layer_tokens.assign(c.num_hidden_layers, 0);
                layer_cpu_tokens.assign(c.num_hidden_layers, 0);
                layer_cpu_routes.assign(c.num_hidden_layers, 0);
            }
            ++layer_tokens[layer];
            layer_cpu_tokens[layer] += cpu_count ? 1 : 0;
            layer_cpu_routes[layer] += cpu_count;
            ++sync_profile.layers;
            sync_profile.cpu_layers += cpu_count ? 1 : 0;
            sync_profile.cpu_routes += cpu_count;
            score_lane_prefetch(layer, chosen, kinds);
        }
        if (prefetch_ahead) { arm_lane_prefetch(layer + 1); }
        std::vector<std::uint8_t> done(top_k, 0);
        const auto run_gpu = [&](std::uint32_t route) {
            const auto block = expert(layer, static_cast<std::uint32_t>(chosen[route]),
                                      hold_decode_tiers());
            auto slot        = column(route);
            timed(counters.routed_compute_seconds, [&] {
                block.execute(input, gate_up, activation, slot, stream(), options.gemv_v2_mode);
            });
            done[route] = 1;
        };
        // INFERNIX_DEEPSEEK_DS4_EXPERTS=1: the layer's not yet run VRAM-resident GPU routes in
        // one ds4 launch set (Q8_1 integer dots, not bitwise), each into its own column; the
        // route-order combine below is unchanged. Hit loads touch no landing frame, and the
        // kernels are issued before any later load of this layer can write a VRAM frame.
        // ROUTED_GROUPED (ProgramToggles::routed_grouped, GEMV v2 on): the layer's not yet run
        // VRAM-resident GPU routes run as three launches (one grouped GEMV v2 gate+up of all of
        // them, one clamped SwiGLU over their columns, one grouped down projection) instead of
        // three per route. GEMV v2 grouped outputs are bitwise the single-problem results and
        // the SwiGLU is elementwise per column, so every route's column is bitwise what
        // ExpertBlock::execute (T = 1, GEMV v2) writes; a launch GEMV v2 does not serve falls
        // back to the per-route path before anything of that route was written.
        const auto run_grouped_gpus = [&] {
            if (!options.toggles.routed_grouped || options.gemv_v2_mode == 0 ||
                input.ne[1] != 1) {
                return;
            }
            std::vector<std::uint32_t> group;
            for (std::uint32_t route = 0; route < top_k && group.size() < 8; ++route) {
                if (kinds[route] == Kind::gpu && !done[route] &&
                    residency->device_resident(layer, static_cast<std::uint32_t>(chosen[route]))) {
                    group.push_back(route);
                }
            }
            if (group.size() < 2) { return; }
            const auto mode  = static_cast<ops::detail::GemvV2Mode>(options.gemv_v2_mode);
            const int width  = int(c.moe_intermediate_size);
            const int count  = int(group.size());
            auto gate_up_all = workspace.alloc(DType::FP32, {2 * width, count});
            auto active_all  = workspace.alloc(DType::BF16, {width, count});
            std::vector<ExpertBlock> blocks;
            std::vector<Tensor> gates, ups, actives, slots;
            blocks.reserve(group.size());
            for (int n = 0; n < count; ++n) {
                blocks.push_back(expert(layer, static_cast<std::uint32_t>(chosen[group[n]]),
                                        hold_decode_tiers()));
                auto* projected = static_cast<float*>(gate_up_all.data) + std::size_t(n) * 2 * width;
                gates.push_back(Tensor(projected, DType::FP32, {width, 1}));
                ups.push_back(Tensor(projected + width, DType::FP32, {width, 1}));
                actives.push_back(active_all.slice(1, n, 1));
                slots.push_back(column(group[n]));
            }
            if (blocks.front().limit() != c.swiglu_limit) { return; }
            std::vector<ops::detail::GgufGemvProblem> first, second;
            for (int n = 0; n < count; ++n) {
                first.push_back({&blocks[n].gate(), &input, &gates[n]});
                first.push_back({&blocks[n].up(), &input, &ups[n]});
                second.push_back({&blocks[n].down(), &actives[n], &slots[n]});
            }
            timed(counters.routed_compute_seconds, [&] {
                if (!ops::detail::try_gguf_gemv_v2_grouped(first, stream(), mode)) { return; }
                ops::clamped_swiglu(gate_up_all, c.swiglu_limit, nullptr, 1, active_all,
                                    stream());
                if (ops::detail::try_gguf_gemv_v2_grouped(second, stream(), mode)) {
                    for (const auto route : group) { done[route] = 1; }
                    return;
                }
                for (int n = 0; n < count; ++n) {
                    if (ops::detail::try_gguf_gemv_v2(actives[n], blocks[n].down(), slots[n],
                                                      stream(), mode)) {
                        done[group[n]] = 1;
                    }
                }
            });
        };
        const auto run_resident_gpus = [&] {
            if (!residency) { return; }
            if (!ds4_experts_enabled()) {
                run_grouped_gpus();
                return;
            }
            std::vector<std::uint32_t> group;
            for (std::uint32_t route = 0; route < top_k; ++route) {
                if (kinds[route] == Kind::gpu && !done[route] &&
                    residency->device_resident(layer, static_cast<std::uint32_t>(chosen[route]))) {
                    group.push_back(route);
                }
            }
            if (group.size() < 2) { return; }
            std::vector<ExpertBlock> blocks;
            std::vector<Ds4ExpertWeights> experts;
            std::vector<Tensor> slots;
            std::vector<Tensor*> columns;
            blocks.reserve(group.size());
            slots.reserve(group.size());
            for (const auto route : group) {
                blocks.push_back(expert(layer, static_cast<std::uint32_t>(chosen[route]),
                                        hold_decode_tiers()));
                slots.push_back(column(route));
            }
            for (std::size_t n = 0; n < group.size(); ++n) {
                experts.push_back({&blocks[n].gate(), &blocks[n].up(), &blocks[n].down()});
                columns.push_back(&slots[n]);
            }
            const auto bytes = ds4_experts_workspace_bytes(
                int(c.hidden_size), int(c.moe_intermediate_size), 1, int(group.size()));
            auto scratch = workspace.alloc(DType::FP32, {int((bytes + 3) / 4)});
            bool ran     = false;
            timed(counters.routed_compute_seconds, [&] {
                ran = ds4_expert_columns(input, experts, columns, c.swiglu_limit, scratch.data,
                                         scratch.bytes(), stream());
            });
            if (ran) {
                for (const auto route : group) { done[route] = 1; }
            }
        };
        const auto work = cpu_expert_work(input);
        const auto observe_cpu = [&](double seconds) { observe_cpu_seconds(work, seconds); };
        const auto compute = [&](const std::array<Weight, 3>& weights_on_host,
                                 std::uint32_t slot) {
            return cpu_expert_column(weights_on_host, slot);
        };
        if (cpu_count && cpu_out_pending) {
            // The previous upload from the pinned outputs must be done before they are rewritten.
            // Lean decode: it was enqueued before this layer's routing readback, which the host
            // has waited for, so the event has completed and only a query remains.
            const auto started = SyncClock::now();
            bool blocked       = true;
            if (lean_step) {
                blocked = await_event(cpu_out_event);
            } else {
                wait_event(cpu_out_event);
            }
            note_sync(sync_cpu_out, started, blocked);
            cpu_out_pending = false;
        }
        // Lean decode overlaps every CPU route of the layer (the staged-miss path keeps its own
        // first-expert overlap and route order).
        const bool whole   = lean_step && cpu_count && !staging;
        // Sync-lean: the lane job of this layer is left running behind a device gate.
        const bool gated   = whole && sync_lean_ready() && lane_gate_usable();
        bool deferred      = false;
        const bool overlap = !whole && (options.toggles.cpu_lane_overlap || lean_step) && cpu_count;
        std::vector<std::uint8_t> cpu_done(top_k, 0);
        std::uint32_t first_cpu = 0;
        while (overlap && kinds[first_cpu] != Kind::cpu) { ++first_cpu; }
        if (overlap && staging) {
            // Overlap a CPU route whose bytes are not still being read, when there is one.
            for (std::uint32_t route = first_cpu; route < top_k; ++route) {
                if (kinds[route] == Kind::cpu &&
                    !residency->stage_pending(layer, static_cast<std::uint32_t>(chosen[route]))) {
                    first_cpu = route;
                    break;
                }
            }
        }
        if (overlap) {
            // One host lease at a time: the first CPU expert runs on the lane thread while this
            // thread launches the layer's VRAM-resident experts (hit loads touch no host frame
            // and no landing buffer). Experts that are not resident run after the lease.
            residency->on_host(layer, static_cast<std::uint32_t>(chosen[first_cpu]),
                               [&](const std::array<Weight, 3>& weights_on_host) {
                auto& thread        = cpu_lane();
                double lane_seconds = 0;
                thread.start([&, weights_on_host] {
                    lane_seconds = compute(weights_on_host, index[first_cpu]);
                });
                CpuLaneJoin join(thread);
                run_resident_gpus();
                for (std::uint32_t route = 0; route < top_k; ++route) {
                    if (kinds[route] == Kind::gpu && !done[route] &&
                        residency->device_resident(layer,
                                                   static_cast<std::uint32_t>(chosen[route]))) {
                        run_gpu(route);
                    }
                }
                device.flush();
                run_remote();
                const auto waited = std::chrono::steady_clock::now();
                const bool busy   = thread.busy();
                join.wait();
                note_sync(sync_lane_join, waited, busy);
                counters.cpu_lane_wait_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - waited)
                        .count();
                observe_cpu(lane_seconds);
            });
            ++counters.cpu_lane_overlaps;
            cpu_done[first_cpu] = 1;
        }
        if (whole) {
            // Lean decode: every CPU route's host lease is taken (route order) before the lane
            // starts; the lane computes them in route order while this thread launches every GPU
            // route, VRAM hits first, and the borrowed batch. A route whose bytes landed in the
            // shared landing frame (no RAM frame holds it) is computed at once on this thread,
            // because later leases and loads reuse that frame. Each result goes to its own pinned
            // slot, so the route-order combine below reads exactly the previous values.
            const auto cpu_routes = lean_cpu_routes(kinds);
            std::vector<std::uint8_t> resident(top_k, 0);
            for (std::uint32_t route = 0; route < top_k; ++route) {
                resident[route] = kinds[route] == Kind::gpu &&
                                  residency->device_resident(
                                      layer, static_cast<std::uint32_t>(chosen[route]));
            }
            const auto gpu_order = lean_gpu_launch_order(kinds, resident);
            std::vector<std::array<Weight, 3>> held(cpu_routes.size());
            std::vector<std::uint8_t> on_lane(cpu_routes.size(), 0);
            std::vector<double> cpu_seconds(cpu_routes.size(), 0.0);
            (void)hold_nested(
                cpu_routes.size(),
                [&](std::size_t n, const std::function<void()>& inner) {
                    const auto route = cpu_routes[n];
                    residency->on_host(layer, static_cast<std::uint32_t>(chosen[route]),
                                       [&](const std::array<Weight, 3>& weights_on_host) {
                        if (residency->landing_contains(weights_on_host[0].payload)) {
                            cpu_seconds[n] = compute(weights_on_host, index[route]);
                        } else {
                            held[n]    = weights_on_host;
                            on_lane[n] = 1;
                        }
                        inner();
                    });
                },
                [&] {
                    auto& thread = cpu_lane();
                    const bool lane_work =
                        std::find(on_lane.begin(), on_lane.end(), std::uint8_t{1}) != on_lane.end();
                    if (lane_work && gated) {
                        // The job owns copies of its weights and slots: this scope may end first.
                        auto& job = deferred_lane;
                        job.verify = false;
                        job.weights.clear();
                        job.slots.clear();
                        for (std::size_t n = 0; n < cpu_routes.size(); ++n) {
                            if (on_lane[n]) {
                                job.weights.push_back(held[n]);
                                job.slots.push_back(index[cpu_routes[n]]);
                            }
                        }
                        job.seconds.assign(job.weights.size(), 0.0);
                        job.work = work;
                        if (++gate_sequence == 0) { ++gate_sequence; }
                        job.sequence = gate_sequence;
                        thread.start([this, sequence = job.sequence] { run_deferred_lane(sequence); });
                        job.pending = deferred = gate_pending = true;
                    } else if (lane_work) {
                        thread.start([&] {
                            for (std::size_t n = 0; n < cpu_routes.size(); ++n) {
                                if (on_lane[n]) {
                                    cpu_seconds[n] = compute(held[n], index[cpu_routes[n]]);
                                }
                            }
                        });
                    }
                    CpuLaneJoin join(thread);
                    run_resident_gpus();
                    std::size_t launched = 0;
                    for (; launched < gpu_order.size() && resident[gpu_order[launched]];
                         ++launched) {
                        if (!done[gpu_order[launched]]) { run_gpu(gpu_order[launched]); }
                    }
                    device.flush();
                    run_remote();
                    for (; launched < gpu_order.size(); ++launched) {
                        if (!done[gpu_order[launched]]) { run_gpu(gpu_order[launched]); }
                    }
                    device.flush();
                    if (deferred) {
                        // Joined after the next routing readback (join_deferred_lane); the
                        // upload of its outputs waits for the gate enqueued below.
                        join.detach();
                        return;
                    }
                    const auto waited = std::chrono::steady_clock::now();
                    const bool busy   = thread.busy();
                    join.wait();
                    note_sync(sync_lane_join, waited, busy);
                    counters.cpu_lane_wait_seconds +=
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - waited)
                            .count();
                });
            for (std::size_t n = 0; n < cpu_routes.size(); ++n) {
                // A deferred lane route is observed when the lane is joined.
                if (!(deferred && on_lane[n])) { observe_cpu(cpu_seconds[n]); }
                cpu_done[cpu_routes[n]] = 1;
            }
            ++counters.cpu_lane_overlaps;
        }
        run_remote();
        const auto pending_work = [&](std::uint32_t route) {
            return (kinds[route] == Kind::gpu && !done[route]) ||
                   (kinds[route] == Kind::cpu && !cpu_done[route]);
        };
        const auto run_route = [&](std::uint32_t route) {
            if (kinds[route] == Kind::gpu && !done[route]) {
                run_gpu(route);
            } else if (kinds[route] == Kind::cpu && !cpu_done[route]) {
                residency->on_host(layer, static_cast<std::uint32_t>(chosen[route]),
                                   [&](const std::array<Weight, 3>& weights_on_host) {
                                       observe_cpu(compute(weights_on_host, index[route]));
                                   });
            }
        };
        run_resident_gpus();
        if (!staging) {
            for (std::uint32_t route = 0; route < top_k; ++route) { run_route(route); }
        } else {
            // Routes whose bytes are at hand first (route order), then the staged source misses
            // in the order their reads land. Each route writes its own column or CPU slot and
            // the contributions are still added below in route order, so the sums are unchanged.
            std::vector<std::uint32_t> waiting;
            for (std::uint32_t route = 0; route < top_k; ++route) {
                if (pending_work(route) &&
                    residency->stage_pending(layer, static_cast<std::uint32_t>(chosen[route]))) {
                    waiting.push_back(route);
                    continue;
                }
                run_route(route);
                collect_lookahead(false);
            }
            std::vector<std::uint32_t> waiting_ids;
            while (!waiting.empty()) {
                waiting_ids.clear();
                for (const auto route : waiting) {
                    waiting_ids.push_back(static_cast<std::uint32_t>(chosen[route]));
                }
                const auto pick = std::min(residency->wait_staged_any(layer, waiting_ids),
                                           waiting.size() - 1);
                run_route(waiting[pick]);
                waiting.erase(waiting.begin() + static_cast<std::ptrdiff_t>(pick));
                collect_lookahead(false);
            }
            collect_lookahead(true);
        }
        if (prefetch_ahead) {
            if (!deferred) {
                // No deferred CPU job (no CPU route, or it was joined): a prefetch-only round,
                // joined at the next routing readback like a deferred job.
                auto& thread = cpu_lane();
                thread.wait();
                thread.start([this] { run_lane_prefetch(); });
                lane_prefetch_only = true;
            }
            publish_lane_prefetch();
        }
        if (gate_pending) {
            // Engram work that does not need this layer's output runs in the device's gate wait
            // (toggles): the next layer's projection, the early-exit head of speculation.
            engram_project_early(layer + 1);
            if (engram_spec_gate_hook) { engram_spec_gate_hook(layer); }
            // Sync-lean: the device waits here (not the host) until the lane published.
            gpu_scope(sync_profile.gpu_gate_seconds, [&] {
                enqueue_lane_gate(gate_device, deferred_lane.sequence, lane_gate_timeout_ns,
                                  stream());
            });
            gate_pending = false;
            ++sync_profile.gated_layers;
        }
        Tensor cpu_columns;
        gpu_scope(sync_profile.gpu_combine_seconds, [&] {
        if (cpu_count) {
            const auto started = std::chrono::steady_clock::now();
            cpu_columns = workspace.alloc(DType::FP32, {int(c.hidden_size), int(cpu_count)});
            CUDA_CHECK(cudaMemcpyAsync(cpu_columns.data, pinned->outputs,
                                       std::size_t(cpu_count) * hidden * 4,
                                       cudaMemcpyHostToDevice, stream()));
            CUDA_CHECK(cudaEventRecord(cpu_out_event, stream()));
            cpu_out_pending = true;
            counters.cpu_transfer_bytes += std::uint64_t(cpu_count) * hidden * 4;
            counters.cpu_transfer_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        }
        const float* columns[fast::kMaxCombineColumns]{};
        bool combined = false;
        if (fast_layer(FastLayerBit::combine) && top_k <= std::uint32_t(fast::kMaxCombineColumns)) {
            // the route-order accumulation and the HC post update in one launch (bitwise)
            for (std::uint32_t route = 0; route < top_k; ++route) {
                const auto contribution =
                    kinds[route] == Kind::packed_remote
                        ? routed_batch.slice(1, int(index[route]), 1)
                    : kinds[route] == Kind::cpu ? cpu_columns.slice(1, int(index[route]), 1)
                                                : column(route);
                columns[route] = static_cast<const float*>(contribution.data);
            }
            combined = fast::routed_combine(columns, int(top_k), weights, one, result,
                                            coefficients.post, coefficients.comb, c.hc_mult,
                                            residual, stream());
        }
        if (!combined) {
        for (std::uint32_t route = 0; route < top_k; ++route) {
            const auto scale  = matrix(static_cast<float*>(weights.data) + route, DType::FP32, 1);
            auto contribution = kinds[route] == Kind::packed_remote
                                    ? routed_batch.slice(1, int(index[route]), 1)
                                : kinds[route] == Kind::cpu ? cpu_columns.slice(1, int(index[route]), 1)
                                                            : column(route);
            ops::manifold_hc_post(contribution, scale, one, 1, result, stream());
        }
        ops::manifold_hc_post(result, coefficients.post, coefficients.comb, c.hc_mult, residual,
                              stream());
        }
        });
        // Sync-lean: submit the gate, the upload and the combine now (WDDM batches launches), so
        // the device runs them as soon as the lane publishes.
        if (deferred) { device.flush(); }
        audit_sublayer(layer, false, before, input, result, coefficients, residual, &ids, &weights);
    }
    // ---- end WP3 pipelined MoE decode ------------------------------------------------------------

    struct PromptFrame {
        explicit PromptFrame(DeviceContext& context) : owner(context) {}

        ~PromptFrame() {
            int previous = -1;
            (void)cudaGetDevice(&previous);
            owner.bind_to_current_thread_noexcept();
            columns = DeviceBuffer{};
            if (previous >= 0 && previous != owner.device) { (void)cudaSetDevice(previous); }
        }

        DeviceContext& owner;
        DeviceBuffer columns;
        std::vector<std::vector<std::uint64_t>> hashes;
        std::uint32_t begin, count;
    };

    enum class PromptExecutionPhase { Prefill, DecodeVerification };

    bool early_engram_prompt(PromptExecutionPhase phase) const {
        return options.toggles.prefill_early_engram && phase == PromptExecutionPhase::Prefill &&
               options.toggles.engram_direct &&
               std::any_of(c.engram.layers.begin(), c.engram.layers.end(), [&](std::uint32_t layer) {
                   return layer >= ownership.begin && layer < ownership.end;
               });
    }

    std::unique_ptr<PromptFrame> prepare_prompt(std::span<const std::int32_t> tokens,
                                               PromptExecutionPhase phase) {
        device.bind_to_current_thread();
        auto frame = std::make_unique<PromptFrame>(device);
        if (residency) {
            residency->cancel_prefetch();
            if (phase == PromptExecutionPhase::DecodeVerification) {
                residency->set_prompt_phase(false);
            }
        }
        frame->begin   = next;
        frame->count   = static_cast<std::uint32_t>(tokens.size());
        const bool early = early_engram_prompt(phase);
        frame->hashes.reserve(tokens.size());
        if (verify_undo.recording) {
            verify_undo.histories.clear();
            verify_undo.histories.push_back(history);
        }
        if (early) {
            // Advance history once, before enqueueing the per-column embedding work.
            for (const auto id : tokens) {
                model.hasher().rows(history, {&id, 1}, hashes);
                if (verify_undo.recording) { verify_undo.histories.push_back(history); }
                frame->hashes.push_back(hashes);
            }
            engram_direct_reset();
            engram_prompt_start(frame->begin, frame->count, frame->hashes);
        }
        frame->columns = DeviceBuffer(carry.bytes * tokens.size());
        for (std::size_t column = 0; column < tokens.size(); ++column) {
            next = frame->begin + static_cast<std::uint32_t>(column);
            if (early) {
                begin_token(tokens[column], true);
            } else {
                begin_token(tokens[column]);
                if (verify_undo.recording) { verify_undo.histories.push_back(history); }
                frame->hashes.push_back(hashes);
            }
            CUDA_CHECK(
                cudaMemcpyAsync(static_cast<std::byte*>(frame->columns.p) + column * carry.bytes,
                                carry.p, carry.bytes, cudaMemcpyDeviceToDevice, stream()));
        }
        next = frame->begin;
        return frame;
    }

    struct PromptAttention {
        DeviceBuffer query, kv, output, coefficients, pre, metadata;
        DeviceBuffer input, input32, query_a, qr, qr32, kv_raw, query_raw;
        // PREFILL_ATTENTION_BATCHED (allocated on first use): the hyper-streams of a tile
        // [hc_mult * hidden, tile] and the tile's HC scratch (mixes | previous | post | comb).
        DeviceBuffer residuals, hc_tile;
        // PREFILL_ATTENTION_BATCHED: compressor values | logits, indexer query | weights of a tile
        DeviceBuffer projected;
        // PREFILL_INDEXER_BATCHED (allocated on first use), per sub-tile of
        // prefill_indexer_columns: BF16 indexer query, FP32 scores [capacity], block maxima
        // scratch and (verification only) the I32 visible key counts.
        DeviceBuffer index_query, index_scores, index_blocks, index_counts;

        static std::size_t bytes(std::uint64_t width, std::uint64_t columns,
                                 std::uint64_t element_bytes) {
            const auto result = prefill_memory_detail::multiply(
                prefill_memory_detail::multiply(width, columns), element_bytes);
            if (result > (std::numeric_limits<std::size_t>::max)()) {
                throw std::overflow_error("DeepSeek prefill attention: allocation size overflow");
            }
            return static_cast<std::size_t>(result);
        }

        // verify_lean: per-layer metadata of the pass (positions | counts | sequences), uploaded
        // once per pass, and the decode attention's FP64 profile (partitioned when the decode
        // step uses ATTENTION_FP64_PARTITIONED) instead of ATTENTION_BATCH_FP64.
        std::int32_t* metadata_view = nullptr;
        bool verify_lean = false;

        // PREFILL_ATTENTION_TILED: query and output hold one tile (front, sparse MQA and output
        // run tile by tile); otherwise every column of the chunk.
        bool tiled = false;
        bool group_positions = false;
        // Uncapped causal counts for the indexer, after the optional group positions.
        std::size_t index_count_offset = 0;

        PromptAttention(const TextConfig& config, std::uint32_t columns,
                        std::uint32_t tile = prefill_attention_tile_columns, bool tiles = false,
                        bool groups = false, bool index_counts_in_metadata = false)
            : query(bytes(std::uint64_t(config.head_dim) * config.num_attention_heads,
                          tiles ? (std::min)(columns, tile) : columns, 2)),
              kv(bytes(config.head_dim, columns, 2)), output(query.bytes),
              coefficients(bytes(2 * std::uint64_t(config.hc_mult) +
                                     std::uint64_t(config.hc_mult) * config.hc_mult, columns, 4)),
              pre(bytes(config.hc_mult, columns, 4)),
              metadata(bytes(3 + groups + index_counts_in_metadata, columns, sizeof(std::int32_t))),
              input(bytes(config.hidden_size, tile, 2)),
              input32(bytes(config.hidden_size, tile, 4)),
              query_a(bytes(config.q_lora_rank, tile, 4)),
              qr(bytes(config.q_lora_rank, tile, 2)),
              qr32(bytes(config.q_lora_rank, tile, 4)),
              kv_raw(bytes(config.head_dim, tile, 4)),
              query_raw(bytes(std::uint64_t(config.head_dim) * config.num_attention_heads,
                              tile, 4)) {
            if (!tile || tile > prefill_attention_tile_columns ||
                (tile < prefill_attention_tile_columns && columns > tile)) {
                throw std::invalid_argument("DeepSeek prompt attention: tile extent");
            }
            tiled = tiles;
            group_positions = groups;
            if (index_counts_in_metadata) { index_count_offset = std::size_t(columns) * (3 + groups); }
        }
    };

    // Projection of the batched attention. verify_lean (`columns`, 1..6 columns): the GGUF
    // register kernel that decodes each stored weight once for all columns
    // (try_gguf_projection_fp32: T=1 on GEMV v2, T=2..6 one accumulator per column; every column
    // bitwise the single-column projection of the decode step). Prefill keeps projection_fp32.
    void prompt_projection(const Tensor& input, const Weight& weight, Tensor& output,
                           bool columns) {
        if (columns && input.ne[1] <= 6 &&
            ops::detail::try_gguf_projection_fp32(input, weight, output, stream(), true)) {
            return;
        }
        // PREFILL_ATTENTION_BATCHED: every weight block decoded once per 16 or 32 columns, each output
        // bitwise gguf::linear_dispatch (the per-column projection_fp32 below).
        if (!columns && options.toggles.prefill_attention_batched &&
            prefill::gguf_gemm(input, weight, output, stream(), options.toggles.prefill_q5)) {
            return;
        }
        ops::projection_fp32(input, weight, output, stream());
    }

    static std::int32_t* prompt_metadata(PromptAttention& batch) {
        return batch.metadata_view ? batch.metadata_view
                                   : static_cast<std::int32_t*>(batch.metadata.p);
    }

    // PREFILL_ATTENTION_TILED needs the batched front (its tile loop and tile buffers).
    bool prompt_tiled() const noexcept {
        return options.toggles.prefill_attention_tiled && options.toggles.prefill_attention_batched;
    }

    bool prompt_batched(const PromptAttention& batch) const noexcept {
        return options.toggles.prefill_attention_batched && !batch.verify_lean;
    }

    // PREFILL_ATTENTION_BATCHED: the stored hyper-streams of columns first..first+columns-1 of
    // the frame, gathered into (store=false) or scattered from (store=true) batch.residuals.
    Tensor prompt_residuals(PromptFrame& frame, PromptAttention& batch, std::uint32_t first,
                            std::uint32_t columns, bool store) {
        const auto width = std::size_t(c.hc_mult) * c.hidden_size;
        if (!batch.residuals.p) {
            const auto sizes = prefill_batched_bytes(c, capacity);
            batch.residuals = DeviceBuffer(sizes.residuals);
            batch.hc_tile   = DeviceBuffer(sizes.hc);
        }
        if (columns > prefill_attention_tile_columns) {
            throw std::logic_error("DeepSeek prefill attention: batched tile extent");
        }
        auto* stored = static_cast<std::byte*>(frame.columns.p) + std::size_t(first) * carry.bytes;
        if (store) {
            CUDA_CHECK(cudaMemcpy2DAsync(stored, carry.bytes, batch.residuals.p, width * 4,
                                         width * 4, columns, cudaMemcpyDeviceToDevice, stream()));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(batch.residuals.p, width * 4, stored, carry.bytes,
                                         width * 4, columns, cudaMemcpyDeviceToDevice, stream()));
        }
        return Tensor(batch.residuals.p, DType::FP32,
                      {static_cast<int>(width), static_cast<int>(columns)});
    }

    // PREFILL_ATTENTION_BATCHED front of a tile: Engram by tile or per column (layers with Engram), then the
    // HC coefficients (fn projection + coefficients kernel) and the attention input norm of every
    // column in one launch each; every column bitwise coefficients()/manifold_hc_pre_norm of the
    // per-column loop (per-token independent kernels with the same reduction order).
    void attention_prompt_front_batched(PromptFrame& frame, std::span<const std::int32_t> tokens,
                                        std::uint32_t layer, const std::string& prefix,
                                        PromptAttention& batch, std::uint32_t first,
                                        std::uint32_t columns, Tensor& input, Tensor& input32) {
        const int streams = static_cast<int>(c.hc_mult);
        const auto coefficient_width = 2 * c.hc_mult + c.hc_mult * c.hc_mult;
        const bool has_engram = c.engram.index(layer) >= 0;
        const bool tiled = has_engram && options.toggles.prefill_engram_batched;
        workspace.reset();
        Tensor residuals;
        if (tiled) { residuals = prompt_residuals(frame, batch, first, columns, false); }
        const bool packed = tiled && engram_prompt_tile(layer, frame.begin, first, columns,
                                                        residuals, prefix + "engram/");
        if (packed) {
            // The attention tail reloads the residual from the strided frame.
            prompt_residuals(frame, batch, first, columns, true);
        } else if (has_engram) {
            for (std::uint32_t local = 0; local < columns; ++local) {
                const auto column = first + local;
                workspace.reset();
                next = frame.begin + column;
                scalar(token, tokens[column]);
                scalar(position, next);
                hashes = frame.hashes[column];
                prompt_column(frame, column, false);
                engram_column = column;
                engram(layer, residual, prefix + "engram/");
                engram_column = 0;
                prompt_column(frame, column, true);
            }
        }
        workspace.reset();
        if (!packed) { residuals = prompt_residuals(frame, batch, first, columns, false); }
        auto* scratch  = static_cast<float*>(batch.hc_tile.p);
        const auto tile = std::size_t(prefill_attention_tile_columns);
        Tensor mixes(scratch, DType::FP32, {static_cast<int>(c.hc_mixes()), static_cast<int>(columns)});
        Tensor mix(scratch + tile * c.hc_mixes(), DType::FP32, {streams, static_cast<int>(columns)});
        Tensor post(scratch + tile * (c.hc_mixes() + c.hc_mult), DType::FP32,
                    {streams, static_cast<int>(columns)});
        Tensor comb(scratch + tile * (c.hc_mixes() + 2 * c.hc_mult), DType::FP32,
                    {streams * streams, static_cast<int>(columns)});
        Tensor pre(static_cast<float*>(batch.pre.p) + std::size_t(first) * c.hc_mult, DType::FP32,
                   {streams, static_cast<int>(columns)});
        if (layer) {
            const auto offset = static_cast<std::byte*>(previous.data) -
                                static_cast<std::byte*>(carry.p);
            CUDA_CHECK(cudaMemcpy2DAsync(
                mix.data, std::size_t(c.hc_mult) * 4,
                static_cast<std::byte*>(frame.columns.p) + std::size_t(first) * carry.bytes + offset,
                carry.bytes, std::size_t(c.hc_mult) * 4, columns, cudaMemcpyDeviceToDevice,
                stream()));
        }
        attention_ops.measure("hc_coefficients", stream(), [&] {
            const auto site = prefix + "hc_attention/";
            ops::projection_fp32(residuals, model.weight(site + "fn"), mixes, stream());
            ops::manifold_hc_coefficients(residuals, mixes, vector(site + "scale"),
                                          vector(site + "base"), c.hc_mult, c.rms_norm_eps,
                                          c.hc_eps, c.hc_sinkhorn_iters, pre, post, comb,
                                          stream());
        });
        attention_ops.measure("input_norm", stream(), [&] {
            ops::manifold_hc_pre_norm(residuals, layer ? &mix : nullptr,
                                      vector(prefix + "attention_norm"), c.hc_mult,
                                      c.rms_norm_eps, input, &input32, stream());
        });
        // saved layout of the per-column loop: [pre | post | comb] per column
        auto* saved = static_cast<float*>(batch.coefficients.p) +
                      std::size_t(first) * coefficient_width;
        const auto interleave = [&](float* destination, const Tensor& source, std::size_t width) {
            CUDA_CHECK(cudaMemcpy2DAsync(destination, std::size_t(coefficient_width) * 4,
                                         source.data, width * 4, width * 4, columns,
                                         cudaMemcpyDeviceToDevice, stream()));
        };
        interleave(saved, pre, c.hc_mult);
        interleave(saved + c.hc_mult, post, c.hc_mult);
        interleave(saved + 2 * c.hc_mult, comb, std::size_t(c.hc_mult) * c.hc_mult);
    }

    // A tile belongs to one contiguous sequence. The pooling kernel reads adjacent
    // columns from the projections and consults the old ring only at the left edge.
    // Finish the cache before indexing: each index query has its own causal count.
    void compress_prompt_tile(PromptFrame& frame, std::uint32_t layer, const std::string& prefix,
                              const Tensor& freq, PromptAttention& batch, std::uint32_t first,
                              const Tensor& input, const Tensor& positions, Tensor& values,
                              Tensor& logits) {
        workspace.reset();
        const int n = input.ne[1], ratio = c.compress_ratios[layer];
        const int begin = static_cast<int>(frame.begin + first);
        const int row = begin / ratio;
        auto& state = layers[layer];
        auto old_values = bank(state.tail_values, c.head_dim, 2, DType::FP32);
        auto old_logits = bank(state.tail_logits, c.head_dim, 2, DType::FP32);
        Tensor seq(prompt_metadata(batch) + 2 * std::size_t(frame.count) + first, DType::I32, {n});
        auto latent = workspace.alloc(DType::BF16, {int(c.head_dim), n});
        const Weight* gate = ratio == 2 ? &model.weight(prefix + "compressor/gate") : nullptr;
        const CompressorBlock compressor(model.weight(prefix + "compressor/kv"), gate,
                                         vector(prefix + "compressor/norm"), ratio, c.rms_norm_eps);
        auto latents = bank(state.latents, c.head_dim, capacity);
        const int count = compressor.prompt(input, positions, seq, source_row, begin, values,
            ratio == 2 ? &logits : nullptr, ratio == 2 ? &old_values : nullptr,
            ratio == 2 ? &old_logits : nullptr, latent, latents, stream());
        if (!count) { return; }
        auto completed = latents.slice(1, row, count);
        auto keys = bank(state.keys, c.index_head_dim, capacity).slice(1, row, count);
        auto raw = workspace.alloc(DType::FP32, {int(c.index_head_dim), count});
        const auto& weight = model.weight(prefix + "indexer/key");
        if (!prefill::direct_gemm(completed, weight, raw, stream())) {
            ops::projection_fp32(completed, weight, raw, stream());
        }
        ops::manifold_hc_pre_norm(raw, nullptr, vector(prefix + "indexer/key_norm"),
                                  1, c.rms_norm_eps, keys, nullptr, stream());
        Tensor groups(prompt_metadata(batch) + 3 * std::size_t(frame.count) +
                          (row - frame.begin / ratio), DType::I32, {count});
        const auto finish = [&](Tensor& v, ops::BlockFloatRounding type) {
            auto shaped = v.reshape({v.ne[0], 1, count});
            ops::rotary_tail(shaped, groups, freq, c.rope_dim, false, shaped, stream());
            round(v, type);
        };
        finish(keys, ops::BlockFloatRounding::E2M1_E8M0);
        finish(completed, ops::BlockFloatRounding::E2M1_E4M3);
        scalar(group_position, (row + count - 1) * ratio);
        scalar(compressed_position, row + count - 1);
    }

    void attention_prompt_front(PromptFrame& frame, std::span<const std::int32_t> tokens,
                                std::uint32_t layer, const std::string& prefix,
                                PromptAttention& batch, std::uint32_t first,
                                std::uint32_t columns) {
        const auto attention = prefix + "attention/";
        const auto freq = frequencies_for(layer);
        const auto query_width = c.head_dim * c.num_attention_heads;
        const auto coefficient_width = 2 * c.hc_mult + c.hc_mult * c.hc_mult;
        const auto copy = [&](void* destination, const Tensor& source) {
            CUDA_CHECK(cudaMemcpyAsync(destination, source.data, source.bytes(),
                                       cudaMemcpyDeviceToDevice, stream()));
        };
        auto input = Tensor(batch.input.p, DType::BF16,
                            {static_cast<int>(c.hidden_size), static_cast<int>(columns)});
        auto input32 = Tensor(batch.input32.p, DType::FP32,
                              {static_cast<int>(c.hidden_size), static_cast<int>(columns)});
        auto query_a = Tensor(batch.query_a.p, DType::FP32,
                              {static_cast<int>(c.q_lora_rank), static_cast<int>(columns)});
        auto qr = Tensor(batch.qr.p, DType::BF16,
                         {static_cast<int>(c.q_lora_rank), static_cast<int>(columns)});
        auto qr32 = Tensor(batch.qr32.p, DType::FP32,
                           {static_cast<int>(c.q_lora_rank), static_cast<int>(columns)});
        auto kv_raw = Tensor(batch.kv_raw.p, DType::FP32,
                             {static_cast<int>(c.head_dim), static_cast<int>(columns)});
        auto query_raw = Tensor(batch.query_raw.p, DType::FP32,
                                {static_cast<int>(query_width), static_cast<int>(columns)});
        auto kv = Tensor(static_cast<std::uint16_t*>(batch.kv.p) + std::size_t(first) * c.head_dim,
                         DType::BF16, {static_cast<int>(c.head_dim), static_cast<int>(columns)});
        auto query = Tensor(static_cast<std::uint16_t*>(batch.query.p) +
                                std::size_t(batch.tiled ? 0 : first) * query_width,
                            DType::BF16, {static_cast<int>(query_width), static_cast<int>(columns)});
        Tensor positions(prompt_metadata(batch) + first, DType::I32, {static_cast<int>(columns)});
        if (prompt_batched(batch)) {
            attention_prompt_front_batched(frame, tokens, layer, prefix, batch, first, columns,
                                           input, input32);
        }
        for (std::uint32_t local = 0; local < columns && !prompt_batched(batch); ++local) {
            const auto column = first + local;
            workspace.reset();
            next = frame.begin + column;
            scalar(token, tokens[column]);
            scalar(position, next);
            hashes = frame.hashes[column];
            prompt_column(frame, column, false);
            engram_column = column; // staged rows of this column (verify_lean)
            engram(layer, residual, prefix + "engram/");
            engram_column = 0;
            const auto coefficients = this->coefficients(residual, prefix + "hc_attention/");
            auto input_column = input.slice(1, local, 1);
            auto input32_column = input32.slice(1, local, 1);
            attention_ops.measure("input_norm", stream(), [&] {
                ops::manifold_hc_pre_norm(residual, layer ? &previous : nullptr,
                    vector(prefix + "attention_norm"), c.hc_mult, c.rms_norm_eps,
                    input_column, &input32_column, stream());
            });
            auto* saved = static_cast<float*>(batch.coefficients.p) +
                          std::size_t(column) * coefficient_width;
            copy(saved, coefficients.pre);
            copy(saved + c.hc_mult, coefficients.post);
            copy(saved + 2 * c.hc_mult, coefficients.comb);
            copy(static_cast<float*>(batch.pre.p) + std::size_t(column) * c.hc_mult,
                 coefficients.pre);
            prompt_column(frame, column, true);
        }
        attention_ops.measure("query_a", stream(), [&] {
            prompt_projection(input, model.weight(attention + "query_a"), query_a,
                              batch.verify_lean);
        });
        attention_ops.measure("kv_projection", stream(), [&] {
            prompt_projection(input, model.weight(attention + "kv"), kv_raw, batch.verify_lean);
        });
        attention_ops.measure("query_kv_norm", stream(), [&] {
            ops::manifold_hc_pre_norm(query_a, nullptr, vector(attention + "query_a_norm"),
                                      1, c.rms_norm_eps, qr, &qr32, stream());
            ops::manifold_hc_pre_norm(kv_raw, nullptr, vector(attention + "kv_norm"),
                                      1, c.rms_norm_eps, kv, nullptr, stream());
        });
        attention_ops.measure("kv_rope_round", stream(), [&] {
            auto shaped = kv.reshape({static_cast<int>(c.head_dim), 1, static_cast<int>(columns)});
            ops::rotary_tail(shaped, positions, freq, c.rope_dim, false, shaped, stream());
            round(kv, ops::BlockFloatRounding::E4M3_E8M0);
        });
        attention_ops.measure("query_b", stream(), [&] {
            prompt_projection(qr, model.weight(attention + "query_b"), query_raw,
                              batch.verify_lean);
        });
        attention_ops.measure("query_rope_cast", stream(), [&] {
            ops::cast_fp32_to_bf16(query_raw, query, stream());
            auto shaped = query.reshape({static_cast<int>(c.head_dim),
                                         static_cast<int>(c.num_attention_heads),
                                         static_cast<int>(columns)});
            ops::rotary_tail(shaped, positions, freq, c.rope_dim, false, shaped, stream());
        });
        // PREFILL_ATTENTION_BATCHED: the compressor and indexer projections of the tile, one
        // launch each (prefill::direct_gemm, every column bitwise its per-column projection)
        Tensor compressor_values, compressor_logits, indexer_query, indexer_weights;
        bool batched_projections = false;
        if (prompt_batched(batch) && (c.kv_source[layer] || c.index_source[layer])) {
            const auto tile = std::size_t(prefill_attention_tile_columns);
            const auto index_width = std::size_t(c.index_heads) * c.index_head_dim;
            if (!batch.projected.p) {
                batch.projected = DeviceBuffer(prefill_batched_bytes(c, capacity).projected);
            }
            auto* base = static_cast<float*>(batch.projected.p);
            const int n = static_cast<int>(columns);
            compressor_values = Tensor(base, DType::FP32, {static_cast<int>(c.head_dim), n});
            compressor_logits = Tensor(base + tile * c.head_dim, DType::FP32,
                                       {static_cast<int>(c.head_dim), n});
            indexer_query = Tensor(base + tile * 2 * c.head_dim, DType::FP32,
                                   {static_cast<int>(index_width), n});
            indexer_weights = Tensor(base + tile * (2 * c.head_dim + index_width), DType::FP32,
                                     {static_cast<int>(c.index_heads), n});
            batched_projections = true;
            attention_ops.measure("compressor_indexer_projections", stream(), [&] {
                const auto served = [&](const Tensor& in, const std::string& name, Tensor& out) {
                    const auto& weight = model.weight(name);
                    if (weight.n != out.ne[0]) { return false; }
                    return prefill::direct_gemm(in, weight, out, stream());
                };
                if (c.kv_source[layer]) {
                    batched_projections =
                        served(input, attention + "compressor/kv", compressor_values) &&
                        (c.compress_ratios[layer] != 2 ||
                         served(input, attention + "compressor/gate", compressor_logits));
                }
                if (batched_projections && c.index_source[layer]) {
                    batched_projections =
                        served(qr32, attention + "indexer/query", indexer_query) &&
                        served(input32, attention + "indexer/weights", indexer_weights);
                }
            });
        }
        // PREFILL_INDEXER_BATCHED: the loop below runs only the (stateful) compressor per column;
        // the indexer of the whole tile follows in prompt_index_batched.
        const bool index_batched = options.toggles.prefill_indexer_batched &&
                                   batched_projections && c.index_source[layer] &&
                                   prompt_batched(batch);
        // Compressor state lives in layers[], not in the per-token carry. The scalar
        // indexer only touches topk and candidates. Address those words directly in
        // the frame and read the absolute position from the tile metadata.
        const bool scalar_index = c.index_source[layer] && !index_batched;
        const bool direct = (options.toggles.prefill_direct_columns ||
                             (options.toggles.prefill_skip_carry && !scalar_index)) &&
                            prompt_batched(batch) && !verify_undo.recording && !audit && !trace;
        const bool tiled_compressor = batch.group_positions && batched_projections &&
                                      c.kv_source[layer] && !verify_undo.recording &&
                                      !audit && !trace;
        if (tiled_compressor) {
            attention_ops.measure("compressor", stream(), [&] {
                compress_prompt_tile(frame, layer, attention, freq, batch, first, input,
                                     positions, compressor_values, compressor_logits);
            });
        }
        const bool scalar_compressor = c.kv_source[layer] && !tiled_compressor;
        const auto work = direct && !scalar_compressor && !scalar_index ? 0U : columns;
        for (std::uint32_t local = 0; local < work; ++local) {
            const auto column = first + local;
            workspace.reset();
            next = frame.begin + column;
            Tensor at = position, selected = topk, mask = candidates;
            if (direct) {
                if (options.toggles.prefill_direct_columns) {
                    at.data = prompt_metadata(batch) + column;
                } else {
                    scalar(position, next);
                }
                if (scalar_index) {
                    const auto address = [&](const Tensor& field) {
                        const auto offset = static_cast<std::byte*>(field.data) -
                                            static_cast<std::byte*>(carry.p);
                        return static_cast<std::byte*>(frame.columns.p) +
                               std::size_t(column) * carry.bytes + offset;
                    };
                    selected.data = address(topk);
                    mask.data = address(candidates);
                }
            } else {
                scalar(token, tokens[column]);
                scalar(position, next);
                hashes = frame.hashes[column];
                prompt_column(frame, column, false);
            }
            const auto input_column = input.slice(1, local, 1);
            if (scalar_compressor) {
                attention_ops.measure("compressor", stream(), [&] {
                    if (batched_projections) {
                        const auto values = compressor_values.slice(1, local, 1);
                        const auto logits = compressor_logits.slice(1, local, 1);
                        compress(layer, input_column, attention, freq, at, &values,
                                 c.compress_ratios[layer] == 2 ? &logits : nullptr);
                    } else {
                        compress(layer, input_column, attention, freq, at);
                    }
                });
            }
            if (c.index_source[layer] && !index_batched) {
                const auto qr32_column = qr32.slice(1, local, 1);
                const auto input32_column = input32.slice(1, local, 1);
                attention_ops.measure("indexer_total", stream(), [&] {
                    if (batched_projections) {
                        const auto query_column = indexer_query.slice(1, local, 1);
                        const auto weights_column = indexer_weights.slice(1, local, 1);
                        index(layer, qr32_column, input32_column, attention, freq, at,
                              selected, mask, &query_column, &weights_column);
                    } else {
                        index(layer, qr32_column, input32_column, attention, freq, at,
                              selected, mask);
                    }
                });
            }
            if (!direct) { prompt_column(frame, column, true); }
        }
        // Preserve the last-column postcondition even when this layer had no work.
        // prompt_index_batched refreshes the carry itself after updating the frame.
        if (direct && columns) {
            const auto last = first + columns - 1;
            next = frame.begin + last;
            scalar(token, tokens[last]);
            scalar(position, next);
            hashes = frame.hashes[last];
            if (!index_batched) { prompt_column(frame, last, false); }
        }
        if (index_batched) {
            prompt_index_batched(frame, layer, attention, freq, batch, first, columns,
                                 indexer_query, indexer_weights);
        }
    }

    // PREFILL_INDEXER_BATCHED (ProgramToggles::prefill_indexer_batched): index() of every
    // column of a tile, in sub-tiles of prefill_indexer_columns, after the tile's compressor ran
    // per column (an indexer column only reads compressed keys of rows < (position + 1) / ratio,
    // which are final once written). Per sub-tile: the query cast + rope + E2M1 rounding,
    // weighted_relu_scores with per-column visible counts (batch/column bit-identical by its
    // contract), prefix_block_candidates on the candidate source layer and prefix_topk (both
    // exact selections over the same scores), writing straight into every column's topk /
    // candidate words of the frame. Each column gets exactly its per-column index() results.
    void prompt_index_batched(PromptFrame& frame, std::uint32_t layer, const std::string& prefix,
                              const Tensor& freq, PromptAttention& batch, std::uint32_t first,
                              std::uint32_t columns, const Tensor& projected_query,
                              const Tensor& projected_weights) {
        const auto source = c.kv_source_of(layer);
        if (source < 0) { throw std::runtime_error("DeepSeek: missing compressed cache owner"); }
        const auto ratio       = c.compress_ratios[layer];
        const auto sub         = std::size_t(prefill_indexer_columns);
        const auto index_width = std::size_t(c.index_heads) * c.index_head_dim;
        const auto blocks = (std::size_t(capacity) + c.candidate_block_size - 1) / c.candidate_block_size;
        if (!batch.index_query.p) {
            const auto sizes = prefill_batched_bytes(c, capacity);
            batch.index_query  = DeviceBuffer(sizes.query);
            batch.index_scores = DeviceBuffer(sizes.scores);
            batch.index_blocks = DeviceBuffer(sizes.blocks);
            if (!batch.index_count_offset) { batch.index_counts = DeviceBuffer(sizes.counts); }
        }
        const auto topk_offset = static_cast<std::size_t>(static_cast<std::byte*>(topk.data) -
                                                          static_cast<std::byte*>(carry.p));
        const auto candidates_offset = static_cast<std::size_t>(
            static_cast<std::byte*>(candidates.data) - static_cast<std::byte*>(carry.p));
        const auto keys = bank(layers[source].keys, c.index_head_dim, capacity);
        const bool masked = static_cast<int>(layer) > c.candidate_source && c.candidate_source >= 0;
        const auto words  = static_cast<int>(candidates.ne[0]);
        const float scale = 1 / std::sqrt(float(c.index_head_dim)) / std::sqrt(float(c.index_heads));
        std::vector<std::int32_t> counts_host(batch.index_count_offset ? 0 : sub);
        std::int32_t last_count = 0;
        for (std::uint32_t offset = 0; offset < columns;) {
            const auto n      = std::min<std::uint32_t>(prefill_indexer_columns, columns - offset);
            const auto column = first + offset;
            const int width   = static_cast<int>(n);
            last_count = static_cast<std::int32_t>((frame.begin + column + n) / ratio);
            void* visible = batch.index_counts.p;
            if (batch.index_count_offset) {
                visible = prompt_metadata(batch) + batch.index_count_offset + column;
            } else {
                for (std::uint32_t j = 0; j < n; ++j) {
                    counts_host[j] = static_cast<std::int32_t>((frame.begin + column + j + 1) / ratio);
                }
                CUDA_CHECK(cudaMemcpyAsync(visible, counts_host.data(), std::size_t(n) * 4,
                                           cudaMemcpyHostToDevice, stream()));
            }
            Tensor counts(visible, DType::I32, {width});
            Tensor positions(prompt_metadata(batch) + column, DType::I32, {width});
            Tensor sequences(prompt_metadata(batch) + 2 * std::size_t(frame.count) + column,
                             DType::I32, {width});
            const auto query_raw = projected_query.slice(1, static_cast<int>(offset), width);
            const auto weights   = projected_weights.slice(1, static_cast<int>(offset), width);
            Tensor query(batch.index_query.p, DType::BF16, {static_cast<int>(index_width), width});
            auto* stored = static_cast<std::byte*>(frame.columns.p) + std::size_t(column) * carry.bytes;
            Tensor topk_out(stored + topk_offset, DType::I32, {static_cast<int>(c.index_topk), width});
            topk_out.nb[1] = static_cast<std::int64_t>(carry.bytes);
            Tensor mask(stored + candidates_offset, DType::I32, {words, width});
            mask.nb[1] = static_cast<std::int64_t>(carry.bytes);
            Tensor scores(batch.index_scores.p, DType::FP32, {static_cast<int>(capacity), width});
            attention_ops.measure("indexer_batched", stream(), [&] {
                ops::cast_fp32_to_bf16(query_raw, query, stream());
                auto shaped = query.reshape({static_cast<int>(c.index_head_dim),
                                             static_cast<int>(c.index_heads), width});
                ops::rotary_tail(shaped, positions, freq, c.rope_dim, false, shaped, stream());
                round(query, ops::BlockFloatRounding::E2M1_E8M0);
                ops::weighted_relu_scores(shaped, weights, keys, counts, sequences, scale,
                                          masked ? &mask : nullptr, c.candidate_block_size, scores,
                                          stream(), last_count);
                if (static_cast<int>(layer) == c.candidate_source) {
                    Tensor scratch(batch.index_blocks.p, DType::FP32,
                                   {static_cast<int>(blocks), width});
                    ops::prefix_block_candidates(scores, counts, c.candidate_block_size,
                                                 c.candidate_blocks, mask, scratch, stream());
                }
                ops::prefix_topk(scores, counts, topk_out, stream());
            });
            offset += n;
        }
        (void)prefix;
        // The per-column loop's final state: the last column (its new topk / candidates) in the
        // carry and its visible key count in `count`.
        prompt_column(frame, first + columns - 1, false);
        scalar(count, last_count);
    }

    bool tensor_prompt_attention(const PromptAttention& batch) const {
        return options.toggles.prefill_mma_mqa && !batch.verify_lean &&
               options.attention_fp32 && c.head_dim == 512 && c.num_attention_heads % 16 == 0;
    }

    bool fuse_prompt_inverse(const PromptAttention& batch) const {
        return options.toggles.prefill_pair_mqa && !batch.verify_lean &&
               options.attention_fp32 && c.head_dim == 512 &&
               c.rope_dim == 64 && c.num_attention_heads % 2 == 0;
    }

    void attention_prompt_output(PromptFrame& frame, std::uint32_t layer,
                                 const std::string& prefix, PromptAttention& batch,
                                 std::uint32_t first, std::uint32_t columns) {
        const auto attention = prefix + "attention/";
        const auto query_width = c.head_dim * c.num_attention_heads;
        const auto group_width = query_width / c.o_groups;
        const auto latent_width = c.o_groups * c.o_lora_rank;
        const auto coefficient_width = 2 * c.hc_mult + c.hc_mult * c.hc_mult;
        if (group_width > c.hidden_size || c.o_lora_rank > c.hidden_size ||
            latent_width > query_width) {
            throw std::logic_error("DeepSeek prefill attention: output tile exceeds arena");
        }
        Tensor output(static_cast<std::uint16_t*>(batch.output.p) +
                          std::size_t(batch.tiled ? 0 : first) * query_width,
                      DType::BF16, {static_cast<int>(query_width), static_cast<int>(columns)});
        Tensor positions(prompt_metadata(batch) + first, DType::I32, {static_cast<int>(columns)});
        attention_ops.measure("output_rope_round", stream(), [&] {
            if (!fuse_prompt_inverse(batch)) {
                auto shaped = output.reshape({static_cast<int>(c.head_dim),
                    static_cast<int>(c.num_attention_heads), static_cast<int>(columns)});
                ops::rotary_tail(shaped, positions, frequencies_for(layer), c.rope_dim,
                                 true, shaped, stream());
            }
            round(output, ops::BlockFloatRounding::E4M3_E8M0);
        });
        Tensor packed(batch.input.p, DType::BF16,
                      {static_cast<int>(group_width), static_cast<int>(columns)});
        Tensor group_result(batch.input32.p, DType::FP32,
                            {static_cast<int>(c.o_lora_rank), static_cast<int>(columns)});
        Tensor latent(batch.query_raw.p, DType::FP32,
                      {static_cast<int>(latent_width), static_cast<int>(columns)});
        attention_ops.measure("output_a", stream(), [&] {
            const auto& whole = model.weight(attention + "output_a");
            if (options.toggles.prefill_q5 && prompt_batched(batch) && c.o_groups == 8 &&
                prefill::grouped_output_a(output, whole, latent, stream())) {
                return;
            }
            const auto row_bytes = whole.payload_bytes / whole.n;
            for (std::uint32_t group = 0; group < c.o_groups; ++group) {
                CUDA_CHECK(cudaMemcpy2DAsync(packed.data, std::size_t(group_width) * 2,
                    static_cast<std::uint16_t*>(output.data) + std::size_t(group) * group_width,
                    std::size_t(query_width) * 2, std::size_t(group_width) * 2, columns,
                    cudaMemcpyDeviceToDevice, stream()));
                auto part = whole;
                part.qdata = static_cast<const std::byte*>(whole.qdata) +
                             std::size_t(group) * c.o_lora_rank * row_bytes;
                part.n = part.shape[0] = part.padded_shape[0] = c.o_lora_rank;
                prompt_projection(packed, part, group_result, batch.verify_lean);
                CUDA_CHECK(cudaMemcpy2DAsync(
                    static_cast<float*>(latent.data) + std::size_t(group) * c.o_lora_rank,
                    std::size_t(latent_width) * 4, group_result.data,
                    std::size_t(c.o_lora_rank) * 4, std::size_t(c.o_lora_rank) * 4, columns,
                    cudaMemcpyDeviceToDevice, stream()));
            }
        });
        Tensor latent16(batch.query.p, DType::BF16,
                        {static_cast<int>(latent_width), static_cast<int>(columns)});
        Tensor result(batch.input32.p, DType::FP32,
                      {static_cast<int>(c.hidden_size), static_cast<int>(columns)});
        attention_ops.measure("output_b", stream(), [&] {
            ops::cast_fp32_to_bf16(latent, latent16, stream());
            prompt_projection(latent16, model.weight(attention + "output_b"), result,
                              batch.verify_lean);
        });
        if (prompt_batched(batch)) {
            // HC post of the tile in one launch (element-wise: bitwise the per-column launches)
            workspace.reset();
            auto residuals = prompt_residuals(frame, batch, first, columns, false);
            auto* scratch  = static_cast<float*>(batch.hc_tile.p);
            const auto tile = std::size_t(prefill_attention_tile_columns);
            Tensor post(scratch + tile * (c.hc_mixes() + c.hc_mult), DType::FP32,
                        {static_cast<int>(c.hc_mult), static_cast<int>(columns)});
            Tensor comb(scratch + tile * (c.hc_mixes() + 2 * c.hc_mult), DType::FP32,
                        {static_cast<int>(c.hc_mult * c.hc_mult), static_cast<int>(columns)});
            const auto* saved = static_cast<const float*>(batch.coefficients.p) +
                                std::size_t(first) * coefficient_width;
            CUDA_CHECK(cudaMemcpy2DAsync(post.data, std::size_t(c.hc_mult) * 4, saved + c.hc_mult,
                                         std::size_t(coefficient_width) * 4,
                                         std::size_t(c.hc_mult) * 4, columns,
                                         cudaMemcpyDeviceToDevice, stream()));
            CUDA_CHECK(cudaMemcpy2DAsync(comb.data, std::size_t(c.hc_mult) * c.hc_mult * 4,
                                         saved + 2 * c.hc_mult,
                                         std::size_t(coefficient_width) * 4,
                                         std::size_t(c.hc_mult) * c.hc_mult * 4, columns,
                                         cudaMemcpyDeviceToDevice, stream()));
            attention_ops.measure("hc_post", stream(), [&] {
                ops::manifold_hc_post(result, post, comb, c.hc_mult, residuals, stream());
            });
            prompt_residuals(frame, batch, first, columns, true);
            return;
        }
        for (std::uint32_t local = 0; local < columns; ++local) {
            const auto column = first + local;
            workspace.reset();
            next = frame.begin + column;
            scalar(position, next);
            prompt_column(frame, column, false);
            auto* saved = static_cast<float*>(batch.coefficients.p) +
                          std::size_t(column) * coefficient_width;
            auto column_result = result.slice(1, local, 1);
            auto post = matrix(saved + c.hc_mult, DType::FP32, c.hc_mult);
            auto comb = matrix(saved + 2 * c.hc_mult, DType::FP32, c.hc_mult * c.hc_mult);
            attention_ops.measure("hc_post", stream(), [&] {
                ops::manifold_hc_post(column_result, post, comb, c.hc_mult, residual, stream());
            });
            prompt_column(frame, column, true);
        }
    }

    // PREFILL_ATTENTION_TILED (ProgramToggles::prefill_attention_tiled): attention_prompt tile
    // by tile: the front of a tile, then the sparse MQA of that tile's columns
    // (sparse_mqa_prefill_tile: the chunk's kv rows written so far, every column bitwise its
    // whole-chunk result, since a column only attends rows at or before it and compressed rows
    // below its visible count), then the tile's output. Only the window write waits for the
    // whole chunk (the ring keeps the rows before the chunk until then). Query and output need
    // one tile instead of the whole chunk, which bounds the per-column VRAM of a chunk.
    void attention_prompt_tiled(PromptFrame& frame, std::span<const std::int32_t> tokens,
                                std::uint32_t layer, const std::string& prefix,
                                PromptAttention& batch) {
        const auto columns = frame.count;
        auto window        = bank(layers[layer].window, c.head_dim, c.sliding_window);
        const auto topk_offset =
            static_cast<std::byte*>(topk.data) - static_cast<std::byte*>(carry.p);
        Tensor latents;
        if (c.compress_ratios[layer]) {
            latents = bank(layers[c.kv_source_of(layer)].latents, c.head_dim, capacity);
        }
        for (std::uint32_t first = 0; first < columns;) {
            const auto tile_columns = std::min(prefill_attention_tile_columns, columns - first);
            const int n             = static_cast<int>(tile_columns);
            attention_prompt_front(frame, tokens, layer, prefix, batch, first, tile_columns);
            auto query  = Tensor(batch.query.p, DType::BF16,
                                 {static_cast<int>(c.head_dim),
                                  static_cast<int>(c.num_attention_heads), n});
            auto output = Tensor(batch.output.p, DType::BF16,
                                 {static_cast<int>(c.head_dim),
                                  static_cast<int>(c.num_attention_heads), n});
            auto chunk_kv = Tensor(batch.kv.p, DType::BF16,
                                   {static_cast<int>(c.head_dim),
                                    static_cast<int>(first + tile_columns)});
            Tensor selected(static_cast<std::byte*>(frame.columns.p) +
                                std::size_t(first) * carry.bytes + topk_offset,
                            DType::I32, {static_cast<int>(c.index_topk), n});
            selected.nb[1] = static_cast<std::int64_t>(carry.bytes);
            Tensor counts(prompt_metadata(batch) + columns + first, DType::I32, {n});
            attention_ops.measure("sparse_mqa", stream(), [&] {
                const auto frequency = frequencies_for(layer);
                (tensor_prompt_attention(batch) ? ops::sparse_mqa_prefill_tile_mma
                                                : ops::sparse_mqa_prefill_tile)(
                    query, window, chunk_kv, frame.begin,
                    static_cast<std::int32_t>(first), vector(prefix + "attention/sinks"),
                    c.sliding_window, c.compress_ratios[layer] ? &latents : nullptr,
                    c.compress_ratios[layer] ? &selected : nullptr,
                    c.compress_ratios[layer] ? &counts : nullptr,
                    1 / std::sqrt(float(c.head_dim)), output, stream(),
                    options.attention_fp32 ? ops::SparseMqaPrecision::fp32
                                           : ops::SparseMqaPrecision::fp64,
                    batch.verify_lean ? options.attention_fp64_partitioned
                                      : options.toggles.attention_batch_fp64,
                    fuse_prompt_inverse(batch) ? &frequency : nullptr);
            });
            attention_prompt_output(frame, layer, prefix, batch, first, tile_columns);
            first += tile_columns;
        }
        auto chunk_kv = Tensor(batch.kv.p, DType::BF16,
                               {static_cast<int>(c.head_dim), static_cast<int>(columns)});
        const auto retained = std::min(columns, c.sliding_window);
        const auto first    = columns - retained;
        auto suffix         = chunk_kv.slice(1, first, retained);
        Tensor positions(prompt_metadata(batch) + first, DType::I32, {static_cast<int>(retained)});
        Tensor sequences(prompt_metadata(batch) + 2 * columns, DType::I32,
                         {static_cast<int>(retained)});
        attention_ops.measure("window_write", stream(), [&] {
            ops::mqa_ring_write(suffix, positions, sequences, window, stream());
        });
        next = frame.begin;
        workspace.reset();
    }

    void attention_prompt(PromptFrame& frame, std::span<const std::int32_t> tokens,
                          std::uint32_t layer, const std::string& prefix,
                          PromptAttention& batch) {
        const auto columns = frame.count;
        if (!batch.metadata_view) {
            std::vector<std::int32_t> host_metadata(batch.metadata.bytes / sizeof(std::int32_t));
            for (std::uint32_t column = 0; column < columns; ++column) {
                const auto at = frame.begin + column;
                host_metadata[column] = static_cast<std::int32_t>(at);
                const auto visible = c.compress_ratios[layer] ? (at + 1) / c.compress_ratios[layer] : 0U;
                host_metadata[columns + column] = static_cast<std::int32_t>(std::min(c.index_topk, visible));
                if (batch.index_count_offset && c.index_source[layer]) {
                    host_metadata[batch.index_count_offset + column] = static_cast<std::int32_t>(visible);
                }
            }
            if (batch.group_positions && c.kv_source[layer]) {
                const auto ratio = c.compress_ratios[layer];
                const auto row = frame.begin / ratio;
                const auto complete = (frame.begin + columns) / ratio - row;
                for (std::size_t i = 0; i < complete; ++i) {
                    host_metadata[3 * std::size_t(columns) + i] =
                        static_cast<std::int32_t>((row + i) * ratio);
                }
            }
            batch.metadata.copy_from_host(host_metadata.data(), batch.metadata.bytes);
        }
        if (batch.tiled) {
            attention_prompt_tiled(frame, tokens, layer, prefix, batch);
            return;
        }
        for (std::uint32_t first = 0; first < columns;) {
            const auto tile_columns = std::min(prefill_attention_tile_columns, columns - first);
            attention_prompt_front(frame, tokens, layer, prefix, batch, first, tile_columns);
            first += tile_columns;
        }
        auto query = Tensor(batch.query.p, DType::BF16,
                            {static_cast<int>(c.head_dim), static_cast<int>(c.num_attention_heads),
                             static_cast<int>(columns)});
        auto output = Tensor(batch.output.p, DType::BF16,
                             {static_cast<int>(c.head_dim), static_cast<int>(c.num_attention_heads),
                              static_cast<int>(columns)});
        auto chunk_kv = Tensor(batch.kv.p, DType::BF16,
                               {static_cast<int>(c.head_dim), static_cast<int>(columns)});
        auto window = bank(layers[layer].window, c.head_dim, c.sliding_window);
        const auto topk_offset = static_cast<std::byte*>(topk.data) -
                                 static_cast<std::byte*>(carry.p);
        Tensor selected(static_cast<std::byte*>(frame.columns.p) + topk_offset, DType::I32,
                        {static_cast<int>(c.index_topk), static_cast<int>(columns)});
        selected.nb[1] = static_cast<std::int64_t>(carry.bytes);
        Tensor counts(prompt_metadata(batch) + columns, DType::I32, {static_cast<int>(columns)});
        Tensor latents;
        if (c.compress_ratios[layer]) {
            latents = bank(layers[c.kv_source_of(layer)].latents, c.head_dim, capacity);
        }
        attention_ops.measure("sparse_mqa", stream(), [&] {
            const auto frequency = frequencies_for(layer);
            (tensor_prompt_attention(batch) ? ops::sparse_mqa_prefill_tile_mma
                                                : ops::sparse_mqa_prefill_tile)(
                    query, window, chunk_kv, frame.begin, 0,
                vector(prefix + "attention/sinks"), c.sliding_window,
                c.compress_ratios[layer] ? &latents : nullptr,
                c.compress_ratios[layer] ? &selected : nullptr,
                c.compress_ratios[layer] ? &counts : nullptr,
                1 / std::sqrt(float(c.head_dim)), output, stream(),
                options.attention_fp32 ? ops::SparseMqaPrecision::fp32
                                       : ops::SparseMqaPrecision::fp64,
                batch.verify_lean ? options.attention_fp64_partitioned
                                  : options.toggles.attention_batch_fp64,
                fuse_prompt_inverse(batch) ? &frequency : nullptr);
        });
        const auto retained = std::min(columns, c.sliding_window);
        const auto first = columns - retained;
        auto suffix = chunk_kv.slice(1, first, retained);
        Tensor positions(prompt_metadata(batch) + first, DType::I32, {static_cast<int>(retained)});
        Tensor sequences(prompt_metadata(batch) + 2 * columns, DType::I32,
                         {static_cast<int>(retained)});
        attention_ops.measure("window_write", stream(), [&] {
            ops::mqa_ring_write(suffix, positions, sequences, window, stream());
        });
        for (std::uint32_t first = 0; first < columns;) {
            const auto tile_columns = std::min(prefill_attention_tile_columns, columns - first);
            attention_prompt_output(frame, layer, prefix, batch, first, tile_columns);
            first += tile_columns;
        }
        next = frame.begin;
        workspace.reset();
    }

    void prompt_column(PromptFrame& frame, std::uint32_t column, bool store) {
        auto* address =
            static_cast<std::byte*>(frame.columns.p) + std::size_t(column) * carry.bytes;
        CUDA_CHECK(cudaMemcpyAsync(store ? address : carry.p, store ? carry.p : address,
                                   carry.bytes, cudaMemcpyDeviceToDevice, stream()));
    }

    struct PromptMoe {
        DeviceBuffer input, ids, weights, result, routed, coefficients;
        std::vector<std::int32_t> chosen;
        std::uint32_t columns;

        PromptMoe(const TextConfig& config, std::uint32_t count, bool route_storage = true)
            : input(std::size_t(count) * config.hidden_size * 2),
              ids(std::size_t(count) * config.top_k_experts * 4), weights(ids.bytes),
              result(std::size_t(count) * config.hidden_size * 4),
              routed(route_storage ? result.bytes * config.top_k_experts : 0),
              coefficients(std::size_t(count) * (config.hc_mult + config.hc_mult * config.hc_mult) *
                           4),
              chosen(std::size_t(count) * config.top_k_experts), columns(count) {}
    };

    struct PromptCpu {
        std::vector<std::uint16_t> packed_input;
        const std::uint16_t* input = nullptr;
        float* output = nullptr;
        std::size_t output_rows = 0;
    };

    template <typename Slot>
    bool prompt_cpu_expert(std::uint32_t layer, std::uint32_t id,
                           std::span<const ExpertRoute> jobs, const void* input,
                           std::uint32_t columns, float* routed, ExpertResidency* cache,
                           PromptCpu& host, Slot&& slot) {
        if (!cache || cache->device_resident(layer, id) || !cpu_policy) { return false; }
        if (!columns || columns > verification_max_columns || jobs.empty() ||
            jobs.size() > columns) {
            throw std::logic_error("DeepSeek verify CPU: invalid grouped extent");
        }
        const auto hidden = std::size_t(c.hidden_size);
        if (!host.input) {
            const auto input_bytes = std::size_t(columns) * hidden * sizeof(std::uint16_t);
            const auto output_bytes = std::size_t(columns) * c.top_k_experts * hidden * sizeof(float);
            if (!verify_host_buffer || verify_host_buffer->size() < input_bytes + output_bytes) {
                device.synchronize();
                ++counters.host_syncs;
                verify_host_buffer = std::make_unique<PinnedHostBuffer>(input_bytes + output_bytes);
            }
            auto* destination = static_cast<std::byte*>(verify_host_buffer->data());
            const auto started = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaMemcpyAsync(destination, input, input_bytes, cudaMemcpyDeviceToHost, stream()));
            CUDA_CHECK(cudaStreamSynchronize(stream()));
            ++counters.host_syncs;
            counters.cpu_transfer_bytes += input_bytes;
            counters.cpu_transfer_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            host.input = reinterpret_cast<const std::uint16_t*>(destination);
            host.output = reinterpret_cast<float*>(destination + input_bytes);
            host.packed_input.resize(std::size_t(columns) * hidden);
        }
        if (host.output_rows + jobs.size() > std::size_t(columns) * c.top_k_experts) {
            throw std::logic_error("DeepSeek verify CPU: output staging extent exceeded");
        }
        for (std::size_t row = 0; row < jobs.size(); ++row) {
            if (jobs[row].column >= columns) {
                throw std::logic_error("DeepSeek verify CPU: input column outside extent");
            }
            std::copy_n(host.input + std::size_t(jobs[row].column) * hidden, hidden,
                        host.packed_input.data() + row * hidden);
        }
        const auto elements = jobs.size() * hidden;
        const std::span<float> output(host.output + host.output_rows * hidden, elements);
        cache->on_host(layer, id, [&](const std::array<Weight, 3>& weights) {
            const auto started = std::chrono::steady_clock::now();
            cpu::canonical_expert_avx2(weights[0], weights[1], weights[2],
                std::span<const std::uint16_t>(host.packed_input).first(elements), output,
                jobs.size(), c.swiglu_limit, options.cpu_miss.workers, options.cpu_miss.fast_blocks);
            counters.cpu_miss_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        });
        const auto started = std::chrono::steady_clock::now();
        for (std::size_t row = 0; row < jobs.size(); ++row) {
            CUDA_CHECK(cudaMemcpyAsync(routed + std::size_t(slot(jobs[row])) * hidden,
                output.data() + row * hidden, hidden * sizeof(float), cudaMemcpyHostToDevice, stream()));
        }
        counters.cpu_transfer_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        counters.cpu_transfer_bytes += elements * sizeof(float);
        counters.cpu_misses += jobs.size();
        host.output_rows += jobs.size();
        return true;
    }

    // Verification MoE with the CPU lane (ProgramToggles::verify_cpu_overlap): the experts of
    // `cpu_ids` (not VRAM-resident in `cache`) run on the CPU lane, each once on all the columns
    // that selected it (grouped canonical kernel, the computation of prompt_cpu_expert), while
    // this thread runs `gpu` (the shared expert and the VRAM-resident experts). Host leases are
    // taken first, in expert order (an expert read into the shared landing frame is computed at
    // once on this thread, as in the lean decode lane). Every job's output row is uploaded to its
    // own routed slot afterwards, so the combine reads the values of the serial path.
    template <typename Slot, typename Gpu>
    void prompt_cpu_overlap(std::uint32_t layer, const std::vector<std::vector<ExpertRoute>>& groups,
                            std::span<const std::uint32_t> cpu_ids, const void* input,
                            std::uint32_t columns, float* routed, ExpertResidency& cache,
                            Slot&& slot, Gpu&& gpu) {
        if (!columns || columns > verification_max_columns) {
            throw std::logic_error("DeepSeek verify CPU: invalid grouped extent");
        }
        const auto hidden = std::size_t(c.hidden_size);
        std::vector<std::size_t> first_row(cpu_ids.size() + 1, 0);
        for (std::size_t n = 0; n < cpu_ids.size(); ++n) {
            const auto& jobs = groups.at(cpu_ids[n]);
            if (jobs.empty() || jobs.size() > columns) {
                throw std::logic_error("DeepSeek verify CPU: invalid grouped extent");
            }
            first_row[n + 1] = first_row[n] + jobs.size();
        }
        const auto rows = first_row.back();
        if (rows > std::size_t(columns) * c.top_k_experts) {
            throw std::logic_error("DeepSeek verify CPU: output staging extent exceeded");
        }
        const auto input_bytes  = std::size_t(columns) * hidden * sizeof(std::uint16_t);
        const auto output_bytes = std::size_t(columns) * c.top_k_experts * hidden * sizeof(float);
        if (!verify_host_buffer || verify_host_buffer->size() < input_bytes + output_bytes) {
            device.synchronize();
            ++counters.host_syncs;
            verify_host_buffer = std::make_unique<PinnedHostBuffer>(input_bytes + output_bytes);
        }
        auto* staging = static_cast<std::byte*>(verify_host_buffer->data());
        const auto* host_input = reinterpret_cast<const std::uint16_t*>(staging);
        auto* host_output = reinterpret_cast<float*>(staging + input_bytes);
        {
            // Also orders the previous layer's uploads from host_output before it is rewritten.
            const auto started = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaMemcpyAsync(staging, input, input_bytes, cudaMemcpyDeviceToHost,
                                       stream()));
            CUDA_CHECK(cudaStreamSynchronize(stream()));
            ++counters.host_syncs;
            counters.cpu_transfer_bytes += input_bytes;
            counters.cpu_transfer_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        }
        std::vector<std::uint16_t> packed(rows * hidden);
        for (std::size_t n = 0; n < cpu_ids.size(); ++n) {
            const auto& jobs = groups[cpu_ids[n]];
            for (std::size_t row = 0; row < jobs.size(); ++row) {
                if (jobs[row].column >= columns) {
                    throw std::logic_error("DeepSeek verify CPU: input column outside extent");
                }
                std::copy_n(host_input + std::size_t(jobs[row].column) * hidden, hidden,
                            packed.data() + (first_row[n] + row) * hidden);
            }
        }
        std::vector<double> seconds(cpu_ids.size(), 0.0);
        const auto compute = [&](std::size_t n, const std::array<Weight, 3>& weights) {
            const auto count    = first_row[n + 1] - first_row[n];
            const auto elements = count * hidden;
            const auto started  = std::chrono::steady_clock::now();
            cpu::canonical_expert_avx2(
                weights[0], weights[1], weights[2],
                std::span<const std::uint16_t>(packed).subspan(first_row[n] * hidden, elements),
                std::span<float>(host_output + first_row[n] * hidden, elements), count,
                c.swiglu_limit, options.cpu_miss.workers, options.cpu_miss.fast_blocks);
            seconds[n] =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        };
        std::vector<std::array<Weight, 3>> held(cpu_ids.size());
        std::vector<std::uint8_t> on_lane(cpu_ids.size(), 0);
        bool gpu_ran = false;
        (void)hold_nested(
            cpu_ids.size(),
            [&](std::size_t n, const std::function<void()>& inner) {
                cache.on_host(layer, cpu_ids[n], [&](const std::array<Weight, 3>& weights) {
                    if (cache.landing_contains(weights[0].payload)) {
                        compute(n, weights);
                    } else {
                        held[n]    = weights;
                        on_lane[n] = 1;
                    }
                    inner();
                });
            },
            [&] {
                auto& thread = cpu_lane();
                if (std::find(on_lane.begin(), on_lane.end(), std::uint8_t{1}) != on_lane.end()) {
                    thread.start([&] {
                        for (std::size_t n = 0; n < cpu_ids.size(); ++n) {
                            if (on_lane[n]) { compute(n, held[n]); }
                        }
                    });
                }
                CpuLaneJoin join(thread);
                gpu();
                gpu_ran = true;
                device.flush();
                const auto waited = std::chrono::steady_clock::now();
                join.wait();
                counters.cpu_lane_wait_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - waited)
                        .count();
            });
        if (!gpu_ran) { throw std::logic_error("DeepSeek verify CPU: host lease not granted"); }
        for (const auto value : seconds) { counters.cpu_miss_seconds += value; }
        const auto started = std::chrono::steady_clock::now();
        for (std::size_t n = 0; n < cpu_ids.size(); ++n) {
            const auto& jobs = groups[cpu_ids[n]];
            for (std::size_t row = 0; row < jobs.size(); ++row) {
                CUDA_CHECK(cudaMemcpyAsync(routed + std::size_t(slot(jobs[row])) * hidden,
                                           host_output + (first_row[n] + row) * hidden,
                                           hidden * sizeof(float), cudaMemcpyHostToDevice,
                                           stream()));
            }
        }
        counters.cpu_transfer_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        counters.cpu_transfer_bytes += rows * hidden * sizeof(float);
        counters.cpu_misses += rows;
        ++counters.cpu_lane_overlaps;
    }

    // The experts of `groups` (restricted by `include`) a verification computes on the CPU.
    template <typename Include>
    std::vector<std::uint32_t> prompt_cpu_ids(std::uint32_t layer,
                                              const std::vector<std::vector<ExpertRoute>>& groups,
                                              ExpertResidency* cache, Include&& include) const {
        std::vector<std::uint32_t> ids;
        if (!cache || !cpu_policy) { return ids; }
        for (std::uint32_t id = 0; id < c.num_experts; ++id) {
            if (!groups[id].empty() && include(id) && !cache->device_resident(layer, id)) {
                ids.push_back(id);
            }
        }
        return ids;
    }

    void execute_prompt_experts(std::uint32_t layer, PromptMoe& moe,
                                const std::array<Weight, 3>& shared_weights,
                                ExpertResidency* borrowed = nullptr, bool verify_cpu = false) {
        device.bind_to_current_thread();
        workspace.reset();
        const auto groups =
            group_expert_routes(moe.chosen, moe.columns, c.top_k_experts, c.num_experts);
        constexpr std::uint32_t tile = 128;
        auto input   = workspace.alloc(DType::BF16, {static_cast<int>(c.hidden_size), int(tile)});
        auto gate_up = workspace.alloc(DType::FP32, {int(2 * c.moe_intermediate_size), int(tile)});
        auto activation = workspace.alloc(DType::BF16, {int(c.moe_intermediate_size), int(tile)});
        auto output     = workspace.alloc(DType::FP32, {int(c.hidden_size), int(tile)});
        const ExpertBlock shared(shared_weights[0], shared_weights[1], shared_weights[2],
                                 c.swiglu_limit, options.fast_experts);
        const auto run_shared = [&] {
            for (std::uint32_t begin = 0; begin < moe.columns; begin += tile) {
                const auto count = std::min(tile, moe.columns - begin);
                Tensor batch(static_cast<std::byte*>(moe.input.p) +
                                 std::size_t(begin) * c.hidden_size * 2,
                             DType::BF16, {int(c.hidden_size), int(count)});
                Tensor result(static_cast<std::byte*>(moe.result.p) +
                                  std::size_t(begin) * c.hidden_size * 4,
                              DType::FP32, {int(c.hidden_size), int(count)});
                auto gate_batch       = gate_up.slice(1, 0, count);
                auto activation_batch = activation.slice(1, 0, count);
                timed(counters.shared_expert_seconds, [&] {
                    shared.execute(batch, gate_batch, activation_batch, result, stream(),
                                   options.gemv_v2_mode);
                });
            }
        };
        auto* cache = borrowed ? borrowed : residency.get();
        const auto cpu_slot = [&](const ExpertRoute& job) {
            return std::size_t(job.column) * c.top_k_experts + job.rank;
        };
        // Verification overlap: the CPU experts are known before any launch (the routes are
        // touched in the same order below, before the residency is read again).
        std::vector<std::uint32_t> lane_ids;
        const bool overlap = verify_cpu && options.toggles.verify_cpu_overlap && cache;
        if (overlap) {
            for (std::uint32_t column = 0; column < moe.columns; ++column) {
                cache->touch(layer,
                             std::span<const std::int32_t>(moe.chosen)
                                 .subspan(std::size_t(column) * c.top_k_experts, c.top_k_experts));
            }
            lane_ids = prompt_cpu_ids(layer, groups, cache, [](std::uint32_t) { return true; });
        } else {
            run_shared();
            if (cache) {
                for (std::uint32_t column = 0; column < moe.columns; ++column) {
                    cache->touch(layer, std::span<const std::int32_t>(moe.chosen)
                                            .subspan(std::size_t(column) * c.top_k_experts,
                                                     c.top_k_experts));
                }
            }
        }
        std::vector<std::uint8_t> on_cpu(c.num_experts, 0);
        for (const auto id : lane_ids) { on_cpu[id] = 1; }
        PromptCpu host;
        const auto run_gpu = [&](std::uint32_t id) {
            const auto& jobs = groups[id];
            const auto block = borrowed ? [&] {
                const auto weights = borrowed->load(layer, id);
                return ExpertBlock(weights[0], weights[1], weights[2], c.swiglu_limit, options.fast_experts);
            }()
                                        : expert(layer, id);
            for (std::size_t begin = 0; begin < jobs.size(); begin += tile) {
                const auto count = std::min<std::size_t>(tile, jobs.size() - begin);
                for (std::size_t row = 0; row < count; ++row) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::byte*>(input.data) + row * c.hidden_size * 2,
                        static_cast<std::byte*>(moe.input.p) +
                            std::size_t(jobs[begin + row].column) * c.hidden_size * 2,
                        std::size_t(c.hidden_size) * 2, cudaMemcpyDeviceToDevice, stream()));
                }
                auto batch       = input.slice(1, 0, static_cast<int>(count));
                auto gates       = gate_up.slice(1, 0, static_cast<int>(count));
                auto activations = activation.slice(1, 0, static_cast<int>(count));
                auto result      = output.slice(1, 0, static_cast<int>(count));
                timed(counters.routed_compute_seconds, [&] {
                    block.execute(batch, gates, activations, result, stream(),
                                  options.gemv_v2_mode);
                });
                for (std::size_t row = 0; row < count; ++row) {
                    const auto job = jobs[begin + row];
                    const auto target =
                        (std::size_t(job.column) * c.top_k_experts + job.rank) * c.hidden_size;
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<float*>(moe.routed.p) + target,
                        static_cast<float*>(output.data) + row * c.hidden_size,
                        std::size_t(c.hidden_size) * 4, cudaMemcpyDeviceToDevice, stream()));
                }
            }
        };
        if (!lane_ids.empty()) {
            prompt_cpu_overlap(layer, groups, lane_ids, moe.input.p, moe.columns,
                               static_cast<float*>(moe.routed.p), *cache, cpu_slot, [&] {
                                   run_shared();
                                   for (std::uint32_t id = 0; id < c.num_experts; ++id) {
                                       if (!groups[id].empty() && !on_cpu[id]) { run_gpu(id); }
                                   }
                               });
        } else {
            if (overlap) { run_shared(); } // no CPU expert in this layer
            for (std::uint32_t id = 0; id < c.num_experts; ++id) {
                const auto& jobs = groups[id];
                if (jobs.empty()) { continue; }
                if (verify_cpu && !overlap &&
                    prompt_cpu_expert(layer, id, jobs, moe.input.p, moe.columns,
                                      static_cast<float*>(moe.routed.p), cache, host, cpu_slot)) {
                    continue;
                }
                run_gpu(id);
            }
        }
        for (std::uint32_t column = 0; column < moe.columns; ++column) {
            auto result =
                matrix(static_cast<float*>(moe.result.p) + std::size_t(column) * c.hidden_size,
                       DType::FP32, c.hidden_size);
            for (std::uint32_t rank = 0; rank < c.top_k_experts; ++rank) {
                auto routed =
                    matrix(static_cast<float*>(moe.routed.p) +
                               (std::size_t(column) * c.top_k_experts + rank) * c.hidden_size,
                           DType::FP32, c.hidden_size);
                const auto scale = matrix(static_cast<float*>(moe.weights.p) +
                                              std::size_t(column) * c.top_k_experts + rank,
                                          DType::FP32, 1);
                ops::manifold_hc_post(routed, scale, one, 1, result, stream());
            }
        }
    }

    // ---- WP3 residency-aware prefill MoE (ProgramToggles::prefill_local_moe) -------------------
    // The pieces of execute_prompt_experts, split so that the owner device and the MoE worker can
    // each run a part: identical tiles (128 columns), identical per-expert job batches and kernels;
    // only the output slot of a job changes (PrefillPlacement) and prompt_combine reads it back in
    // the same column/rank order.
    struct PromptTiles {
        Tensor input, gate_up, activation, output;
    };

    static constexpr std::uint32_t prompt_tile = 128;

    PromptTiles prompt_tiles() {
        device.bind_to_current_thread();
        PromptTiles tiles;
        tiles.input = workspace.alloc(DType::BF16, {int(c.hidden_size), int(prompt_tile)});
        tiles.gate_up =
            workspace.alloc(DType::FP32, {int(2 * c.moe_intermediate_size), int(prompt_tile)});
        tiles.activation =
            workspace.alloc(DType::BF16, {int(c.moe_intermediate_size), int(prompt_tile)});
        tiles.output = workspace.alloc(DType::FP32, {int(c.hidden_size), int(prompt_tile)});
        return tiles;
    }

    void prompt_shared(const PromptTiles& tiles, void* input, void* result,
                       std::uint32_t columns, const std::array<Weight, 3>& shared_weights) {
        device.bind_to_current_thread();
        const ExpertBlock shared(shared_weights[0], shared_weights[1], shared_weights[2],
                                 c.swiglu_limit, options.fast_experts);
        for (std::uint32_t begin = 0; begin < columns; begin += prompt_tile) {
            const auto count = std::min(prompt_tile, columns - begin);
            Tensor batch(static_cast<std::byte*>(input) + std::size_t(begin) * c.hidden_size * 2,
                         DType::BF16, {int(c.hidden_size), int(count)});
            Tensor result_batch(static_cast<std::byte*>(result) +
                                    std::size_t(begin) * c.hidden_size * 4,
                                DType::FP32, {int(c.hidden_size), int(count)});
            auto gate_batch       = tiles.gate_up.slice(1, 0, count);
            auto activation_batch = tiles.activation.slice(1, 0, count);
            timed(counters.shared_expert_seconds, [&] {
                shared.execute(batch, gate_batch, activation_batch, result_batch, stream(),
                               options.gemv_v2_mode);
            });
        }
    }

    // Runs the experts placed on this side (`owner_side`), writing each job to
    // routed[(slot - slot_base) * hidden].
    void prompt_routed(std::uint32_t layer, const PromptTiles& tiles,
                       const std::vector<std::vector<ExpertRoute>>& groups, const void* input,
                       float* routed, const PrefillPlacement& placement, bool owner_side,
                       std::uint32_t slot_base, ExpertResidency* borrowed, bool verify_cpu = false,
                       std::uint32_t columns = 0) {
        device.bind_to_current_thread();
        PromptCpu host;
        auto* cache = borrowed ? borrowed : residency.get();
        const auto side = [&](std::uint32_t id) {
            return (placement.on_owner[id] != 0) == owner_side;
        };
        const auto cpu_slot = [&](const ExpertRoute& job) {
            return placement.slot[std::size_t(job.column) * c.top_k_experts + job.rank] - slot_base;
        };
        const bool overlap = verify_cpu && options.toggles.verify_cpu_overlap && cache;
        const auto lane_ids =
            overlap ? prompt_cpu_ids(layer, groups, cache, side) : std::vector<std::uint32_t>{};
        std::vector<std::uint8_t> on_cpu(c.num_experts, 0);
        for (const auto id : lane_ids) { on_cpu[id] = 1; }
        const auto run_gpu = [&](std::uint32_t id) {
            const auto& jobs = groups[id];
            const auto block = borrowed ? [&] {
                const auto weights = borrowed->load(layer, id);
                return ExpertBlock(weights[0], weights[1], weights[2], c.swiglu_limit,
                                   options.fast_experts);
            }()
                                        : expert(layer, id);
            for (std::size_t begin = 0; begin < jobs.size(); begin += prompt_tile) {
                const auto count = std::min<std::size_t>(prompt_tile, jobs.size() - begin);
                for (std::size_t row = 0; row < count; ++row) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::byte*>(tiles.input.data) + row * c.hidden_size * 2,
                        static_cast<const std::byte*>(input) +
                            std::size_t(jobs[begin + row].column) * c.hidden_size * 2,
                        std::size_t(c.hidden_size) * 2, cudaMemcpyDeviceToDevice, stream()));
                }
                auto batch       = tiles.input.slice(1, 0, static_cast<int>(count));
                auto gates       = tiles.gate_up.slice(1, 0, static_cast<int>(count));
                auto activations = tiles.activation.slice(1, 0, static_cast<int>(count));
                auto result      = tiles.output.slice(1, 0, static_cast<int>(count));
                timed(counters.routed_compute_seconds, [&] {
                    block.execute(batch, gates, activations, result, stream(),
                                  options.gemv_v2_mode);
                });
                for (std::size_t row = 0; row < count; ++row) {
                    const auto job  = jobs[begin + row];
                    const auto slot = placement.slot[std::size_t(job.column) * c.top_k_experts +
                                                     job.rank];
                    CUDA_CHECK(cudaMemcpyAsync(
                        routed + std::size_t(slot - slot_base) * c.hidden_size,
                        static_cast<float*>(tiles.output.data) + row * c.hidden_size,
                        std::size_t(c.hidden_size) * 4, cudaMemcpyDeviceToDevice, stream()));
                }
            }
        };
        if (!lane_ids.empty()) {
            prompt_cpu_overlap(layer, groups, lane_ids, input, columns, routed, *cache, cpu_slot,
                               [&] {
                                   for (std::uint32_t id = 0; id < c.num_experts; ++id) {
                                       if (!groups[id].empty() && side(id) && !on_cpu[id]) {
                                           run_gpu(id);
                                       }
                                   }
                               });
            return;
        }
        for (std::uint32_t id = 0; id < c.num_experts; ++id) {
            const auto& jobs = groups[id];
            if (jobs.empty() || !side(id)) { continue; }
            if (verify_cpu && !overlap &&
                prompt_cpu_expert(layer, id, jobs, input, columns, routed, cache, host,
                                  cpu_slot)) {
                continue;
            }
            run_gpu(id);
        }
    }

    void prompt_combine(void* result, const float* routed, const void* route_weights,
                        std::uint32_t columns, const PrefillPlacement& placement) {
        device.bind_to_current_thread();
        for (std::uint32_t column = 0; column < columns; ++column) {
            auto sum = matrix(static_cast<float*>(result) + std::size_t(column) * c.hidden_size,
                              DType::FP32, c.hidden_size);
            for (std::uint32_t rank = 0; rank < c.top_k_experts; ++rank) {
                const auto slot = placement.slot[std::size_t(column) * c.top_k_experts + rank];
                auto contribution =
                    matrix(const_cast<float*>(routed) + std::size_t(slot) * c.hidden_size,
                           DType::FP32, c.hidden_size);
                const auto scale = matrix(const_cast<float*>(static_cast<const float*>(route_weights)) +
                                              std::size_t(column) * c.top_k_experts + rank,
                                          DType::FP32, 1);
                ops::manifold_hc_post(contribution, scale, one, 1, sum, stream());
            }
        }
    }
    // ---- end WP3 residency-aware prefill MoE ----------------------------------------------------

    // PREFILL_COLUMNS_BATCHED (ProgramToggles::prefill_columns_batched): run_prompt's per-column
    // FFN front (HC ffn coefficients, FFN input norm, router, top-k, MoE staging copies) and the
    // per-column HC post after the MoE run over tiles of prefill_attention_tile_columns columns
    // with one launch per op. Every op is per-column independent with the same arithmetic
    // (projection_fp32 and manifold_hc_* as in attention_prompt_front_batched, the router kernel
    // one block per column), so every column is bitwise the per-column loop. Needs the batched
    // attention of the pass (its tile buffers and its attention pre of every column).
    bool prompt_columns_batched(const PromptAttention* batch) const noexcept {
        return options.toggles.prefill_columns_batched && batch && prompt_batched(*batch) &&
               !audit && !trace && (!options.check_layer_finite || finite_armed) &&
               batch->query_a.bytes >=
                   std::size_t(c.num_experts) * prefill_attention_tile_columns * 4;
    }

    void prompt_ffn_front_batched(PromptFrame& frame, std::span<const std::int32_t> tokens,
                                  std::uint32_t layer, const std::string& prefix,
                                  PromptAttention& batch, PromptMoe& moe) {
        const int streams          = static_cast<int>(c.hc_mult);
        const auto hidden          = std::size_t(c.hidden_size);
        const auto top_k           = std::size_t(c.top_k_experts);
        const auto saved_width     = std::size_t(c.hc_mult) + std::size_t(c.hc_mult) * c.hc_mult;
        const auto tile            = std::size_t(prefill_attention_tile_columns);
        const auto previous_offset = static_cast<std::size_t>(
            static_cast<std::byte*>(previous.data) - static_cast<std::byte*>(carry.p));
        const auto site = prefix + "hc_ffn/";
        for (std::uint32_t first = 0; first < frame.count;) {
            const auto columns = std::min(prefill_attention_tile_columns, frame.count - first);
            const int width    = static_cast<int>(columns);
            workspace.reset();
            auto residuals = prompt_residuals(frame, batch, first, columns, false);
            auto* scratch  = static_cast<float*>(batch.hc_tile.p);
            Tensor mixes(scratch, DType::FP32, {static_cast<int>(c.hc_mixes()), width});
            Tensor pre(scratch + tile * c.hc_mixes(), DType::FP32, {streams, width});
            Tensor post(scratch + tile * (c.hc_mixes() + c.hc_mult), DType::FP32, {streams, width});
            Tensor comb(scratch + tile * (c.hc_mixes() + 2 * c.hc_mult), DType::FP32,
                        {streams * streams, width});
            Tensor attention_pre(static_cast<float*>(batch.pre.p) + std::size_t(first) * c.hc_mult,
                                 DType::FP32, {streams, width});
            ops::projection_fp32(residuals, model.weight(site + "fn"), mixes, stream());
            ops::manifold_hc_coefficients(residuals, mixes, vector(site + "scale"),
                                          vector(site + "base"), c.hc_mult, c.rms_norm_eps,
                                          c.hc_eps, c.hc_sinkhorn_iters, pre, post, comb,
                                          stream());
            // the FFN input goes straight to the MoE staging (moe.input column order)
            Tensor input(static_cast<std::uint16_t*>(moe.input.p) + std::size_t(first) * hidden,
                         DType::BF16, {static_cast<int>(hidden), width});
            Tensor input32(batch.input32.p, DType::FP32, {static_cast<int>(hidden), width});
            ops::manifold_hc_pre_norm(residuals, &attention_pre, vector(prefix + "ffn_norm"),
                                      c.hc_mult, c.rms_norm_eps, input, &input32, stream());
            Tensor logits(batch.query_a.p, DType::FP32, {static_cast<int>(c.num_experts), width});
            ops::projection_fp32(input32, model.weight(prefix + "moe/router"), logits, stream());
            Tensor ids(static_cast<std::int32_t*>(moe.ids.p) + std::size_t(first) * top_k,
                       DType::I32, {static_cast<int>(top_k), width});
            Tensor weights(static_cast<float*>(moe.weights.p) + std::size_t(first) * top_k,
                           DType::FP32, {static_cast<int>(top_k), width});
            ops::sqrt_softplus_topk(logits, vector(prefix + "moe/router_bias"), c.top_k_experts,
                                    c.routed_scaling_factor, ids, weights, stream());
            // moe.coefficients per column [post | comb]; previous (the FFN pre) of every column
            auto* saved = static_cast<float*>(moe.coefficients.p) + std::size_t(first) * saved_width;
            CUDA_CHECK(cudaMemcpy2DAsync(saved, saved_width * 4, post.data,
                                         std::size_t(c.hc_mult) * 4, std::size_t(c.hc_mult) * 4,
                                         columns, cudaMemcpyDeviceToDevice, stream()));
            CUDA_CHECK(cudaMemcpy2DAsync(saved + c.hc_mult, saved_width * 4, comb.data,
                                         std::size_t(c.hc_mult) * c.hc_mult * 4,
                                         std::size_t(c.hc_mult) * c.hc_mult * 4, columns,
                                         cudaMemcpyDeviceToDevice, stream()));
            CUDA_CHECK(cudaMemcpy2DAsync(
                static_cast<std::byte*>(frame.columns.p) + std::size_t(first) * carry.bytes +
                    previous_offset,
                carry.bytes, pre.data, std::size_t(c.hc_mult) * 4, std::size_t(c.hc_mult) * 4,
                columns, cudaMemcpyDeviceToDevice, stream()));
            first += columns;
        }
        // The per-column loop's final state: the last column (with its previous) in the carry.
        const auto last = frame.count - 1;
        workspace.reset();
        next = frame.begin + last;
        scalar(token, tokens[last]);
        scalar(position, next);
        hashes = frame.hashes[last];
        prompt_column(frame, last, false);
    }

    void prompt_hc_post_batched(PromptFrame& frame, std::uint32_t layer, PromptAttention& batch,
                                PromptMoe& moe) {
        const int streams      = static_cast<int>(c.hc_mult);
        const auto hidden      = std::size_t(c.hidden_size);
        const auto saved_width = std::size_t(c.hc_mult) + std::size_t(c.hc_mult) * c.hc_mult;
        const auto tile        = std::size_t(prefill_attention_tile_columns);
        for (std::uint32_t first = 0; first < frame.count;) {
            const auto columns = std::min(prefill_attention_tile_columns, frame.count - first);
            const int width    = static_cast<int>(columns);
            workspace.reset();
            auto residuals = prompt_residuals(frame, batch, first, columns, false);
            auto* scratch  = static_cast<float*>(batch.hc_tile.p);
            Tensor post(scratch + tile * (c.hc_mixes() + c.hc_mult), DType::FP32, {streams, width});
            Tensor comb(scratch + tile * (c.hc_mixes() + 2 * c.hc_mult), DType::FP32,
                        {streams * streams, width});
            const auto* saved =
                static_cast<const float*>(moe.coefficients.p) + std::size_t(first) * saved_width;
            CUDA_CHECK(cudaMemcpy2DAsync(post.data, std::size_t(c.hc_mult) * 4, saved,
                                         saved_width * 4, std::size_t(c.hc_mult) * 4, columns,
                                         cudaMemcpyDeviceToDevice, stream()));
            CUDA_CHECK(cudaMemcpy2DAsync(comb.data, std::size_t(c.hc_mult) * c.hc_mult * 4,
                                         saved + c.hc_mult, saved_width * 4,
                                         std::size_t(c.hc_mult) * c.hc_mult * 4, columns,
                                         cudaMemcpyDeviceToDevice, stream()));
            Tensor result(static_cast<float*>(moe.result.p) + std::size_t(first) * hidden,
                          DType::FP32, {static_cast<int>(hidden), width});
            ops::manifold_hc_post(result, post, comb, c.hc_mult, residuals, stream());
            if (options.check_layer_finite && finite_armed) {
                // record_layer's device guard over the tile (an atomic minimum of the layer)
                ops::detail::record_first_nonfinite(residuals, static_cast<std::int32_t>(layer),
                                                    static_cast<std::int32_t*>(finite_word.p),
                                                    stream());
            }
            prompt_residuals(frame, batch, first, columns, true);
            first += columns;
        }
        const auto last = frame.count - 1;
        workspace.reset();
        next = frame.begin + last;
        prompt_column(frame, last, false);
    }

    template <typename Execute>
    void run_prompt(PromptFrame& frame, std::span<const std::int32_t> tokens, bool local_moe,
                    PromptExecutionPhase phase, PromptMoe* shared_moe,
                    std::uint32_t layer_limit, Execute&& execute) {
        device.bind_to_current_thread();
        arm_finite_check();
        std::optional<PromptMoe> owned_moe;
        if (!shared_moe) { owned_moe.emplace(c, frame.count, local_moe); }
        auto& moe = shared_moe ? *shared_moe : *owned_moe;
        if (!early_engram_prompt(phase)) {
            engram_prompt_start(frame.begin, frame.count, frame.hashes);
        }
        std::unique_ptr<PromptAttention> attention_batch;
        if (options.attention_prefill_batch &&
            (phase == PromptExecutionPhase::Prefill || options.toggles.attention_batch_fp64) &&
            !audit) {
            attention_batch = std::make_unique<PromptAttention>(
                c, frame.count, prefill_attention_tile_columns,
                prompt_tiled() && phase == PromptExecutionPhase::Prefill,
                options.toggles.prefill_compressor_batched &&
                    phase == PromptExecutionPhase::Prefill,
                options.toggles.prefill_attention_batched && options.toggles.prefill_indexer_batched &&
                    phase == PromptExecutionPhase::Prefill);
        }
        for (auto layer = ownership.begin; layer < ownership.end && layer < layer_limit; ++layer) {
            const auto prefix = "text/layers/" + std::to_string(layer) + "/";
            if (options.dspark_taps && layer >= 37 && layer <= 39) {
                Tensor incoming(frame.columns.p, DType::FP32,
                    {static_cast<int>(c.hc_mult * c.hidden_size), static_cast<int>(frame.count)});
                incoming.nb[1] = static_cast<std::int64_t>(carry.bytes);
                capture_dspark_taps(layer, incoming, frame.begin);
            }
            if (attention_batch) {
                timed(counters.attention_seconds, [&] {
                    attention_prompt(frame, tokens, layer, prefix, *attention_batch);
                });
                attention_ops.collect_after_sync();
            }
            const bool columns_batched =
                frame.count != 0 && prompt_columns_batched(attention_batch.get());
            if (columns_batched) {
                prompt_ffn_front_batched(frame, tokens, layer, prefix, *attention_batch, moe);
            }
            for (std::uint32_t column = 0; !columns_batched && column < frame.count; ++column) {
                workspace.reset();
                next = frame.begin + column;
                scalar(token, tokens[column]);
                scalar(position, next);
                hashes = frame.hashes[column];
                prompt_column(frame, column, false);
                Coefficients attention_coefficients;
                if (attention_batch) {
                    attention_coefficients.pre = matrix(
                        static_cast<float*>(attention_batch->pre.p) +
                            std::size_t(column) * c.hc_mult, DType::FP32, c.hc_mult);
                } else {
                    engram(layer, residual, prefix + "engram/");
                    attention_coefficients = coefficients(residual, prefix + "hc_attention/");
                    timed(counters.attention_seconds, [&] {
                        attention(layer, residual, layer ? &previous : nullptr, attention_coefficients,
                                  topk, candidates, prefix);
                    });
                    if (!event_scopes()) { attention_ops.collect_after_sync(); }
                }
                const auto ffn_coefficients = coefficients(residual, prefix + "hc_ffn/");
                auto input32                = alloc(DType::FP32, c.hidden_size);
                auto input                  = normalize(residual, prefix + "ffn_norm", &input32,
                                                        &attention_coefficients.pre, c.hc_mult);
                auto logits                 = alloc(DType::FP32, c.num_experts);
                auto ids                    = alloc(DType::I32, c.top_k_experts);
                auto weights                = alloc(DType::FP32, c.top_k_experts);
                project(input32, prefix + "moe/router", logits);
                ops::sqrt_softplus_topk(logits, vector(prefix + "moe/router_bias"), c.top_k_experts,
                                        c.routed_scaling_factor, ids, weights, stream());
                const auto copy = [&](void* target, const Tensor& source) {
                    CUDA_CHECK(cudaMemcpyAsync(target, source.data, source.bytes(),
                                               cudaMemcpyDeviceToDevice, stream()));
                };
                copy(static_cast<std::uint16_t*>(moe.input.p) + std::size_t(column) * c.hidden_size,
                     input);
                copy(static_cast<std::int32_t*>(moe.ids.p) + std::size_t(column) * c.top_k_experts,
                     ids);
                copy(static_cast<float*>(moe.weights.p) + std::size_t(column) * c.top_k_experts,
                     weights);
                auto* coefficients = static_cast<float*>(moe.coefficients.p) +
                                     std::size_t(column) * (c.hc_mult + c.hc_mult * c.hc_mult);
                copy(coefficients, ffn_coefficients.post);
                copy(coefficients + c.hc_mult, ffn_coefficients.comb);
                copy(previous.data, ffn_coefficients.pre);
                prompt_column(frame, column, true);
            }
            device.synchronize();
            if (event_scopes()) {
                // The device is idle here anyway: keeps the event pools bounded by one layer.
                scope_events.collect();
                attention_ops.collect_after_sync();
            }
            CUDA_CHECK(
                cudaMemcpy(moe.chosen.data(), moe.ids.p, moe.ids.bytes, cudaMemcpyDeviceToHost));
            execute(layer, moe);
            device.bind_to_current_thread();
            if (columns_batched) { prompt_hc_post_batched(frame, layer, *attention_batch, moe); }
            for (std::uint32_t column = 0; !columns_batched && column < frame.count; ++column) {
                workspace.reset();
                next = frame.begin + column;
                prompt_column(frame, column, false);
                const auto before = audit ? snapshot(residual) : std::vector<float>{};
                auto input        = matrix(static_cast<std::uint16_t*>(moe.input.p) +
                                               std::size_t(column) * c.hidden_size,
                                           DType::BF16, c.hidden_size);
                auto result =
                    matrix(static_cast<float*>(moe.result.p) + std::size_t(column) * c.hidden_size,
                           DType::FP32, c.hidden_size);

                auto* saved = static_cast<float*>(moe.coefficients.p) +
                              std::size_t(column) * (c.hc_mult + c.hc_mult * c.hc_mult);
                const Coefficients coefficients{
                    previous, matrix(saved, DType::FP32, c.hc_mult),
                    matrix(saved + c.hc_mult, DType::FP32, c.hc_mult * c.hc_mult)};
                ops::manifold_hc_post(result, coefficients.post, coefficients.comb, c.hc_mult,
                                      residual, stream());
                auto ids     = matrix(static_cast<std::int32_t*>(moe.ids.p) +
                                          std::size_t(column) * c.top_k_experts,
                                      DType::I32, c.top_k_experts);
                auto weights = matrix(static_cast<float*>(moe.weights.p) +
                                          std::size_t(column) * c.top_k_experts,
                                      DType::FP32, c.top_k_experts);
                audit_sublayer(layer, false, before, input, result, coefficients, residual, &ids,
                               &weights);
                record_layer(layer);
                prompt_column(frame, column, true);
            }
            route_prediction[layer].assign(moe.chosen.end() - c.top_k_experts, moe.chosen.end());
        }
        next = frame.begin + frame.count;
        workspace.reset();
        enqueue_finite_readback();
    }

    void begin_token(std::int32_t id, bool hashed = false) {
        device.bind_to_current_thread();
        workspace.reset();
        engram_staged = false; // staged rows belong to one token (stage_engram)
        engram_direct_reset(); // so do the direct decode rows (engram_direct_start)
        engram_token         = id;
        engram_spec_enqueued = false; // an early head of an unfinished step is stale
        engram_spec_done     = false;
        scalar(token, id);
        scalar(position, static_cast<std::int32_t>(next));
        if (!hashed) { model.hasher().rows(history, {&id, 1}, hashes); }
        has_previous = ownership.begin != 0;
        if (ownership.begin == 0) {
            auto embedding = alloc(DType::FP32, c.hidden_size);
            ops::embedding(token, model.weight("text/token_embedding"), embedding, stream());
            ops::manifold_hc_expand(embedding, c.hc_mult, residual, stream());
        }
    }

    // ATTENTION_GRAPH: decode steps only (lean), after the first step (lazy buffers allocated),
    // not on Engram layers (host-staged rows and events) or with per-op attention events, the
    // fast-attention shadow check, a trace or an audit.
    bool attention_graph_layer(std::uint32_t layer) const noexcept {
        return options.toggles.attention_graph && lean_step && counters.steps > 0 &&
               c.engram.index(layer) < 0 && !options.profile_attention_ops &&
               !options.toggles.fast_layer_check && !trace && !audit && !options.dspark_taps;
    }

    // Releases the kept ATTENTION_GRAPH executables (after the stream has drained: a launched
    // graph may still run).
    void drop_layer_graphs() noexcept {
        if (layer_graphs.empty()) { return; }
        device.bind_to_current_thread_noexcept();
        (void)cudaStreamSynchronize(device.stream);
        for (auto& execs : layer_graphs) {
            for (auto exec : execs) { (void)cudaGraphExecDestroy(exec); }
        }
        layer_graphs.clear();
    }

    void begin_layer_capture() {
        if (layer_graphs.empty()) { layer_graphs.resize(c.num_hidden_layers); }
        CUDA_CHECK(cudaStreamBeginCapture(stream(), cudaStreamCaptureModeRelaxed));
        graph_capture = true;
    }

    // Ends the capture and launches the layer's graph: the first kept executable graph that
    // accepts the new one (cudaGraphExecUpdate: same topology, new arguments) runs; otherwise
    // a new one is instantiated (at most 4 kept per layer, most recent first).
    void end_layer_capture(std::uint32_t layer) {
        graph_capture = false;
        cudaGraph_t graph = nullptr;
        const auto ended  = cudaStreamEndCapture(stream(), &graph);
        if (ended != cudaSuccess || !graph) {
            (void)cudaGetLastError();
            throw std::runtime_error(std::string("DeepSeek ATTENTION_GRAPH: capture failed at layer ") +
                                     std::to_string(layer) + ": " + cudaGetErrorString(ended));
        }
        auto& execs           = layer_graphs.at(layer);
        cudaGraphExec_t chosen = nullptr;
        for (std::size_t index = 0; index < execs.size(); ++index) {
            cudaGraphExecUpdateResultInfo info{};
            if (cudaGraphExecUpdate(execs[index], graph, &info) == cudaSuccess) {
                chosen = execs[index];
                std::rotate(execs.begin(), execs.begin() + std::ptrdiff_t(index),
                            execs.begin() + std::ptrdiff_t(index) + 1);
                ++graph_updates;
                break;
            }
            (void)cudaGetLastError();
        }
        if (!chosen) {
            const auto status = cudaGraphInstantiate(&chosen, graph, 0);
            if (status != cudaSuccess) {
                (void)cudaGraphDestroy(graph);
                throw std::runtime_error(std::string("DeepSeek ATTENTION_GRAPH: instantiate: ") +
                                         cudaGetErrorString(status));
            }
            execs.insert(execs.begin(), chosen);
            ++graph_instantiations;
            if (execs.size() > 4) {
                (void)cudaGraphExecDestroy(execs.back());
                execs.pop_back();
            }
        }
        CUDA_CHECK(cudaGraphDestroy(graph));
        // Profile: the whole graph (pre + attention + FFN pre) is booked as attention.
        timed(counters.attention_seconds,
              [&] { CUDA_CHECK(cudaGraphLaunch(chosen, stream())); });
        ++graph_launches;
    }

    void run_layers() {
        device.bind_to_current_thread();
        arm_finite_check();
        const auto started = std::chrono::steady_clock::now();
        if (event_scopes()) {
            scope_events.measure(&counters.span_seconds, nullptr, stream(),
                                 [&] { run_layer_range(); });
        } else {
            run_layer_range();
            counters.span_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        }
        // Sync-lean: the last layer's lane job is joined before the segment hands off (the next
        // segment's residency may serve this segment's host frames).
        join_deferred_lane();
        enqueue_finite_readback();
    }

    void run_layer_range() {
        for (auto layer = ownership.begin; layer < ownership.end; ++layer) {
            auto* lookahead = layer + 1 < ownership.end ? this : following;
            if (lookahead && lookahead->residency) {
                lookahead->residency->prefetch(layer + 1, lookahead->route_prediction[layer + 1]);
            }
            auto scope        = workspace.scope();
            const auto prefix = "text/layers/" + std::to_string(layer) + "/";
            if (options.dspark_taps && layer >= 37 && layer <= 39) {
                capture_dspark_taps(layer, residual, next);
            }
            if (engram_spec_hook) { engram_spec_hook(layer); } // speculative Engram reads
            if (lean_step && !engram_staged && c.engram.index(layer) >= 0) { stage_engram(); }
            std::optional<Coefficients> pre_coefficients;
            // Fast layer: the attention input norm is computed with the HC coefficients.
            std::optional<Tensor> fused_input, fused_input32;
            const bool graphed = attention_graph_layer(layer);
            if (graphed) { begin_layer_capture(); }
            gpu_scope(sync_profile.gpu_pre_seconds, [&] {
                engram(layer, residual, prefix + "engram/");
                if (fast_layer(FastLayerBit::hc_pre)) {
                    auto input = alloc(DType::BF16, c.hidden_size),
                         wide  = alloc(DType::FP32, c.hidden_size);
                    pre_coefficients = fused_coefficients(
                        residual, prefix + "hc_attention/", has_previous ? &previous : nullptr,
                        prefix + "attention_norm", input, wide);
                    if (pre_coefficients) {
                        fused_input   = input;
                        fused_input32 = wide;
                    }
                }
                if (!pre_coefficients) {
                    pre_coefficients = coefficients(residual, prefix + "hc_attention/");
                }
            });
            const auto& attention_coefficients = *pre_coefficients;
            const auto enqueue_started = SyncClock::now();
            timed(counters.attention_seconds, [&] {
                attention(layer, residual, has_previous ? &previous : nullptr,
                          attention_coefficients, topk, candidates, prefix,
                          fused_input ? &*fused_input : nullptr,
                          fused_input32 ? &*fused_input32 : nullptr);
            });
            sync_profile.attention_enqueue_seconds +=
                std::chrono::duration<double>(SyncClock::now() - enqueue_started).count();
            // Sync-lean: the attention queued behind a lane gate is submitted at once.
            if (deferred_lane.pending && !graph_capture) { device.flush(); }
            if (!event_scopes() && !graph_capture) { attention_ops.collect_after_sync(); }
            std::optional<Coefficients> post_coefficients;
            // Fast layer: the FFN input norm (mixed by this layer's attention pre) is computed
            // with the FFN HC coefficients; ffn_pipelined then skips its normalize.
            std::optional<Tensor> ffn_input, ffn_input32;
            gpu_scope(sync_profile.gpu_pre_seconds, [&] {
                if (fast_layer(FastLayerBit::hc_pre)) {
                    auto input = alloc(DType::BF16, c.hidden_size),
                         wide  = alloc(DType::FP32, c.hidden_size);
                    post_coefficients = fused_coefficients(
                        residual, prefix + "hc_ffn/", &attention_coefficients.pre,
                        prefix + "ffn_norm", input, wide);
                    if (post_coefficients) {
                        ffn_input   = input;
                        ffn_input32 = wide;
                    }
                }
                if (!post_coefficients) {
                    post_coefficients = coefficients(residual, prefix + "hc_ffn/");
                }
            });
            const auto& ffn_coefficients = *post_coefficients;
            if (graphed) {
                end_layer_capture(layer);
                if (deferred_lane.pending) { device.flush(); }
            }
            if (lean_step && !engram_staged && layer + 1 < ownership.end &&
                c.engram.index(layer + 1) >= 0) {
                // Lean decode: the host reads the next layer's Engram rows while the device runs
                // this layer's attention (before the routing wait of ffn()).
                stage_engram();
            }
            ffn(layer, residual, attention_coefficients.pre, ffn_coefficients, prefix,
                ffn_input ? &*ffn_input : nullptr, ffn_input32 ? &*ffn_input32 : nullptr);
            CUDA_CHECK(cudaMemcpyAsync(previous.data, ffn_coefficients.pre.data, previous.bytes(),
                                       cudaMemcpyDeviceToDevice, stream()));
            has_previous = true;
            record_layer(layer);
        }
    }

    void record_layer(std::uint32_t layer) {
        if (!trace && !options.check_layer_finite) { return; }
        if (finite_armed) {
            // Device guard: the first non-finite layer is read once per step/prefill segment.
            ops::detail::record_first_nonfinite(residual, static_cast<std::int32_t>(layer),
                                                static_cast<std::int32_t*>(finite_word.p),
                                                stream());
            return;
        }
        counters.host_syncs += 2;
        const auto started = std::chrono::steady_clock::now();
        const auto values  = snapshot(residual);
        if (!std::all_of(values.begin(), values.end(),
                         [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("DeepSeek: nonfinite residual at layer " +
                                     std::to_string(layer));
        }
        if (trace) { trace({next, ordinal, layer, values}); }
        if (options.profile) {
            counters.trace_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        }
    }

    std::vector<float> prompt_logits(PromptFrame& frame,
                                     std::vector<std::vector<float>>& all_logits) {
        const auto columns = frame.count;
        const auto host_bytes = std::uint64_t(columns) * c.vocab_size * sizeof(float) * 3;
        const auto available = available_host_memory_bytes();
        const auto reserve =
            (std::max<std::uint64_t>)(options.experts.host_reserve_bytes, 4ULL << 30);
        if (available < reserve || host_bytes > available - reserve) {
            throw ProgramStateCapacityError("DeepSeek verify: host reserve would be consumed");
        }
        DeviceBuffer previous_storage(std::size_t(columns) * c.hc_mult * sizeof(float));
        DeviceBuffer normalized_storage(std::size_t(columns) * c.hidden_size * 2);
        DeviceBuffer output_storage(std::size_t(columns) * c.vocab_size * sizeof(float));
        Tensor incoming(frame.columns.p, DType::FP32,
                        {static_cast<int>(c.hc_mult * c.hidden_size), static_cast<int>(columns)});
        incoming.nb[1] = static_cast<std::int64_t>(carry.bytes);
        Tensor previous_mix(previous_storage.p, DType::FP32,
                            {static_cast<int>(c.hc_mult), static_cast<int>(columns)});
        const auto previous_offset = static_cast<std::byte*>(previous.data) -
                                     static_cast<std::byte*>(carry.p);
        CUDA_CHECK(cudaMemcpy2DAsync(previous_mix.data, std::size_t(c.hc_mult) * sizeof(float),
            static_cast<std::byte*>(frame.columns.p) + previous_offset, carry.bytes,
            std::size_t(c.hc_mult) * sizeof(float), columns, cudaMemcpyDeviceToDevice, stream()));
        Tensor normalized(normalized_storage.p, DType::BF16,
                          {static_cast<int>(c.hidden_size), static_cast<int>(columns)});
        Tensor output(output_storage.p, DType::FP32,
                      {static_cast<int>(c.vocab_size), static_cast<int>(columns)});
        ops::manifold_hc_pre_norm(incoming, &previous_mix, vector("text/final_norm"), c.hc_mult,
                                  c.rms_norm_eps, normalized, nullptr, stream());
        ops::projection_fp32(normalized, model.weight("text/output_head"), output, stream());
        const auto flat = snapshot(output);
        counters.host_syncs += 2;
        if (!std::all_of(flat.begin(), flat.end(),
                         [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("DeepSeek verify: nonfinite vocabulary logits");
        }
        all_logits.reserve(columns);
        for (std::uint32_t column = 0; column < columns; ++column) {
            const auto first = flat.begin() + std::size_t(column) * c.vocab_size;
            all_logits.emplace_back(first, first + c.vocab_size);
        }
        return all_logits.back();
    }

    // ---- decode-shaped verification (ProgramToggles::verify_lean) ------------------------------
    // Buffers of one segment, allocated on its first pass and reused (verification_max_columns
    // columns): the column frame, the batched attention scratch (6-column tile), the MoE staging,
    // the per-layer attention metadata of a pass (pinned; one upload per pass), the packed routed
    // rows and GPU-job inputs of a layer, the pinned CPU-lane block (layer input BF16 [hidden, C]
    // | routing ids [C * top_k] | packed CPU outputs FP32 [hidden, rows]) and the head output.
    struct VerifyLeanBuffers {
        static std::size_t align(std::size_t bytes) { return (bytes + 255) / 256 * 256; }
        static std::size_t input_bytes(const TextConfig& config) {
            return align(std::size_t(config.hidden_size) * verification_max_columns * 2);
        }
        static std::size_t ids_bytes(const TextConfig& config) {
            return align(std::size_t(verification_max_columns) * config.top_k_experts * 4);
        }

        VerifyLeanBuffers(const TextConfig& config, DeviceContext& context, std::size_t carry_bytes,
                          std::uint32_t layers)
            : frame(context),
              attention(config, verification_max_columns, verification_max_columns),
              moe(config, verification_max_columns, false),
              metadata_host(std::size_t(layers) * 3 * verification_max_columns * 4 + 256),
              metadata_device(metadata_host.size()),
              routed(std::size_t(config.hidden_size) * verify_lean_max_rows * 4),
              gathered(std::size_t(config.hidden_size) * verify_lean_max_rows * 2),
              host(input_bytes(config) + ids_bytes(config) +
                   align(std::size_t(config.hidden_size) * verify_lean_max_rows * 4)),
              previous(std::size_t(config.hc_mult) * verification_max_columns * 4),
              normalized(std::size_t(config.hidden_size) * verification_max_columns * 2),
              logits(std::size_t(config.vocab_size) * verification_max_columns * 4),
              logits_host(logits.bytes),
              packed(std::size_t(config.hidden_size) * verify_lean_max_rows) {
            if (std::size_t(config.top_k_experts) * verification_max_columns >
                verify_lean_max_rows) {
                throw std::invalid_argument("DeepSeek verify lean: top_k exceeds the row budget");
            }
            frame.columns = DeviceBuffer(carry_bytes * verification_max_columns);
            attention.verify_lean = true;
            auto* base = static_cast<std::byte*>(host.data());
            input   = reinterpret_cast<std::uint16_t*>(base);
            ids     = reinterpret_cast<std::int32_t*>(base + input_bytes(config));
            outputs = reinterpret_cast<float*>(base + input_bytes(config) + ids_bytes(config));
        }

        PromptFrame frame;
        PromptAttention attention;
        PromptMoe moe;
        PinnedHostBuffer metadata_host;
        DeviceBuffer metadata_device, routed, gathered;
        PinnedHostBuffer host;
        std::uint16_t* input = nullptr;
        std::int32_t* ids    = nullptr;
        float* outputs       = nullptr;
        DeviceBuffer previous, normalized, logits;
        PinnedHostBuffer logits_host;
        std::vector<std::uint16_t> packed; // CPU jobs' input rows (read by the lane)
    };

    std::unique_ptr<VerifyLeanBuffers> verify_lean_buffers;
    cudaEvent_t verify_route_event = nullptr, verify_out_event = nullptr,
                verify_logits_event = nullptr;
    bool verify_out_pending = false;
    // Cumulative per layer over verify_lean passes: distinct routed experts and CPU-lane experts.
    std::vector<std::uint64_t> verify_layer_union, verify_layer_union_cpu;

    VerifyLeanBuffers& verify_buffers() {
        if (!verify_lean_buffers) {
            device.bind_to_current_thread();
            verify_lean_buffers = std::make_unique<VerifyLeanBuffers>(
                c, device, carry.bytes, ownership.end - ownership.begin);
            if (!verify_route_event) { verify_route_event = make_event(); }
            if (!verify_out_event) { verify_out_event = make_event(); }
            if (!verify_logits_event) { verify_logits_event = make_event(); }
            verify_layer_union.assign(c.num_hidden_layers, 0);
            verify_layer_union_cpu.assign(c.num_hidden_layers, 0);
        }
        return *verify_lean_buffers;
    }

    // Feeds the pass's tokens into the column frame (begin_token per column and the undo
    // histories, as prepare_prompt), stages every column's Engram rows with one upload and
    // uploads the attention metadata of every layer of the segment once.
    void prepare_verify_lean(std::span<const std::int32_t> tokens) {
        device.bind_to_current_thread();
        auto& buffers      = verify_buffers();
        auto& frame        = buffers.frame;
        const auto columns = static_cast<std::uint32_t>(tokens.size());
        if (!columns || columns > verification_max_columns) {
            throw std::invalid_argument("DeepSeek verify lean: column count");
        }
        if (residency) {
            residency->cancel_prefetch();
            residency->set_prompt_phase(false);
        }
        frame.begin = next;
        frame.count = columns;
        frame.hashes.clear();
        if (verify_undo.recording) {
            verify_undo.histories.clear();
            verify_undo.histories.push_back(history);
        }
        for (std::uint32_t column = 0; column < columns; ++column) {
            next = frame.begin + column;
            begin_token(tokens[column]);
            if (verify_undo.recording) { verify_undo.histories.push_back(history); }
            frame.hashes.push_back(hashes);
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<std::byte*>(frame.columns.p) + std::size_t(column) * carry.bytes,
                carry.p, carry.bytes, cudaMemcpyDeviceToDevice, stream()));
        }
        next = frame.begin;
        stage_engram_columns(frame.hashes);
        auto* words = static_cast<std::int32_t*>(buffers.metadata_host.data());
        for (auto layer = ownership.begin; layer < ownership.end; ++layer) {
            auto* layer_words = words + std::size_t(layer - ownership.begin) * 3 * columns;
            const auto ratio  = c.compress_ratios[layer];
            for (std::uint32_t column = 0; column < columns; ++column) {
                const auto at = frame.begin + column;
                layer_words[column] = static_cast<std::int32_t>(at);
                layer_words[columns + column] =
                    ratio ? static_cast<std::int32_t>(std::min(c.index_topk, (at + 1) / ratio)) : 0;
                layer_words[2 * columns + column] = 0;
            }
        }
        // The previous pass's upload of this block completed before its first routing readback.
        CUDA_CHECK(cudaMemcpyAsync(buffers.metadata_device.p, words,
                                   std::size_t(ownership.end - ownership.begin) * 3 * columns * 4,
                                   cudaMemcpyHostToDevice, stream()));
    }

    // The segment's layers for the pass's columns: the lean decode step generalized to C
    // consecutive positions (see ProgramToggles::verify_lean).
    void run_verify_lean(std::span<const std::int32_t> tokens) {
        device.bind_to_current_thread();
        arm_finite_check();
        auto& buffers         = verify_buffers();
        auto& frame           = buffers.frame;
        auto& moe             = buffers.moe;
        const auto columns    = frame.count;
        const auto top_k      = c.top_k_experts;
        const auto hidden     = std::size_t(c.hidden_size);
        moe.columns           = columns;
        moe.chosen.assign(std::size_t(columns) * top_k, 0);
        const bool batched    = !audit && !options.toggles.verify_lean_column_attention &&
                                (options.attention_fp32 || options.attention_fp64_partitioned);
        const bool lane_input = cpu_policy && residency;
        for (auto layer = ownership.begin; layer < ownership.end; ++layer) {
            const auto prefix = "text/layers/" + std::to_string(layer) + "/";
            if (options.dspark_taps && layer >= 37 && layer <= 39) {
                Tensor incoming(frame.columns.p, DType::FP32,
                    {static_cast<int>(c.hc_mult * c.hidden_size), static_cast<int>(columns)});
                incoming.nb[1] = static_cast<std::int64_t>(carry.bytes);
                capture_dspark_taps(layer, incoming, frame.begin);
            }
            const auto enqueue_started = SyncClock::now();
            if (batched) {
                buffers.attention.metadata_view =
                    static_cast<std::int32_t*>(buffers.metadata_device.p) +
                    std::size_t(layer - ownership.begin) * 3 * columns;
                timed(counters.verify_attention_seconds, [&] {
                    attention_prompt(frame, tokens, layer, prefix, buffers.attention);
                });
                if (!event_scopes()) { attention_ops.collect_after_sync(); }
            }
            for (std::uint32_t column = 0; column < columns; ++column) {
                workspace.reset();
                next = frame.begin + column;
                scalar(token, tokens[column]);
                scalar(position, next);
                hashes = frame.hashes[column];
                prompt_column(frame, column, false);
                Coefficients attention_coefficients;
                if (batched) {
                    attention_coefficients.pre = matrix(
                        static_cast<float*>(buffers.attention.pre.p) +
                            std::size_t(column) * c.hc_mult, DType::FP32, c.hc_mult);
                } else {
                    engram_column = column;
                    engram(layer, residual, prefix + "engram/");
                    engram_column = 0;
                    attention_coefficients = coefficients(residual, prefix + "hc_attention/");
                    timed(counters.verify_attention_seconds, [&] {
                        attention(layer, residual, layer ? &previous : nullptr,
                                  attention_coefficients, topk, candidates, prefix);
                    });
                    if (!event_scopes()) { attention_ops.collect_after_sync(); }
                }
                Coefficients ffn_coefficients;
                Tensor input32, input, ids, weights;
                attention_ops.measure("column_router", stream(), [&] {
                    ffn_coefficients = coefficients(residual, prefix + "hc_ffn/");
                    input32 = alloc(DType::FP32, c.hidden_size);
                    input   = normalize(residual, prefix + "ffn_norm", &input32,
                                        &attention_coefficients.pre, c.hc_mult);
                    auto logits = alloc(DType::FP32, c.num_experts);
                    ids         = alloc(DType::I32, top_k);
                    weights     = alloc(DType::FP32, top_k);
                    project(input32, prefix + "moe/router", logits);
                    ops::sqrt_softplus_topk(logits, vector(prefix + "moe/router_bias"), top_k,
                                            c.routed_scaling_factor, ids, weights, stream());
                });
                const auto copy = [&](void* target, const Tensor& source) {
                    CUDA_CHECK(cudaMemcpyAsync(target, source.data, source.bytes(),
                                               cudaMemcpyDeviceToDevice, stream()));
                };
                copy(static_cast<std::uint16_t*>(moe.input.p) + std::size_t(column) * hidden, input);
                copy(static_cast<std::int32_t*>(moe.ids.p) + std::size_t(column) * top_k, ids);
                copy(static_cast<float*>(moe.weights.p) + std::size_t(column) * top_k, weights);
                auto* saved = static_cast<float*>(moe.coefficients.p) +
                              std::size_t(column) * (c.hc_mult + c.hc_mult * c.hc_mult);
                copy(saved, ffn_coefficients.post);
                copy(saved + c.hc_mult, ffn_coefficients.comb);
                copy(previous.data, ffn_coefficients.pre);
                prompt_column(frame, column, true);
            }
            sync_profile.attention_enqueue_seconds +=
                std::chrono::duration<double>(SyncClock::now() - enqueue_started).count();
            // One readback of every column's routing ids (and the layer input for the CPU lane).
            CUDA_CHECK(cudaMemcpyAsync(buffers.ids, moe.ids.p, std::size_t(columns) * top_k * 4,
                                       cudaMemcpyDeviceToHost, stream()));
            if (lane_input) {
                CUDA_CHECK(cudaMemcpyAsync(buffers.input, moe.input.p, hidden * columns * 2,
                                           cudaMemcpyDeviceToHost, stream()));
                counters.cpu_transfer_bytes += hidden * columns * 2;
            }
            CUDA_CHECK(cudaEventRecord(verify_route_event, stream()));
            device.flush();
            {
                const auto started = SyncClock::now();
                wait_event(verify_route_event);
                note_sync(sync_route, started, true);
                counters.verify_route_wait_seconds +=
                    std::chrono::duration<double>(SyncClock::now() - started).count();
            }
            std::memcpy(moe.chosen.data(), buffers.ids, moe.chosen.size() * 4);
            // Sync-lean: the previous layer's lane job is past its gate (this readback follows it).
            join_deferred_lane();
            verify_lean_moe(layer, buffers);
            device.bind_to_current_thread();
            for (std::uint32_t column = 0; column < columns; ++column) {
                workspace.reset();
                next = frame.begin + column;
                prompt_column(frame, column, false);
                auto result =
                    matrix(static_cast<float*>(moe.result.p) + std::size_t(column) * hidden,
                           DType::FP32, c.hidden_size);
                auto* saved = static_cast<float*>(moe.coefficients.p) +
                              std::size_t(column) * (c.hc_mult + c.hc_mult * c.hc_mult);
                attention_ops.measure("column_hc_post", stream(), [&] {
                    ops::manifold_hc_post(result, matrix(saved, DType::FP32, c.hc_mult),
                                          matrix(saved + c.hc_mult, DType::FP32,
                                                 c.hc_mult * c.hc_mult),
                                          c.hc_mult, residual, stream());
                });
                record_layer(layer);
                prompt_column(frame, column, true);
            }
            // Sync-lean: submit the gate, the upload, the combine and the column updates now.
            if (deferred_lane.pending) { device.flush(); }
            route_prediction[layer].assign(moe.chosen.end() - top_k, moe.chosen.end());
            ++counters.verify_layers;
        }
        // The last layer's lane job is joined before the segment hands off (the next segment's
        // residency may serve this segment's host frames).
        join_deferred_lane();
        next = frame.begin + columns;
        workspace.reset();
        enqueue_finite_readback();
    }

    // One layer's routed and shared experts for all columns of the pass (verify_lean): each
    // expert of the union once on the columns that selected it, placed as the decode step places
    // it; the CPU lane runs concurrently with the GPU work; the routed contributions are added per
    // column in rank order (verify_routed_combine).
    void verify_lean_moe(std::uint32_t layer, VerifyLeanBuffers& buffers) {
        auto& moe = buffers.moe;
        device.bind_to_current_thread();
        workspace.reset();
        const auto columns = moe.columns;
        const auto top_k   = c.top_k_experts;
        const auto hidden  = std::size_t(c.hidden_size);
        const auto width   = static_cast<int>(c.moe_intermediate_size);
        const auto prefix  = "text/layers/" + std::to_string(layer) + "/moe/";
        if (residency) {
            for (std::uint32_t column = 0; column < columns; ++column) {
                residency->touch(layer, std::span<const std::int32_t>(moe.chosen)
                                            .subspan(std::size_t(column) * top_k, top_k));
            }
        }
        // The decode step's placement (ffn_pipelined): the worker's VRAM experts that are not in
        // this device's VRAM are borrowed, then the CPU policy (CPU_MISS=host: every expert that
        // is not VRAM-resident), otherwise this GPU (a non-resident one is uploaded, as in decode).
        const Tensor one_column(moe.input.p, DType::BF16, {static_cast<int>(c.hidden_size), 1});
        const bool remote_ok = options.cpu_miss.mode != CpuMissMode::cpu && remote_verify_plan &&
                               remote_verify_run;
        const bool lane_ok = cpu_policy && residency;
        const auto plan = plan_verify_lean(
            moe.chosen, columns, top_k, c.num_experts, [&](std::uint32_t id) {
                if (remote_ok && remote_verify_plan(layer, id)) { return VerifyPlacement::remote; }
                if (lane_ok && choose_cpu_route(layer, id, one_column)) {
                    return VerifyPlacement::cpu;
                }
                return VerifyPlacement::gpu;
            });
        constexpr auto gpu_group    = static_cast<std::size_t>(VerifyPlacement::gpu);
        constexpr auto remote_group = static_cast<std::size_t>(VerifyPlacement::remote);
        constexpr auto cpu_group    = static_cast<std::size_t>(VerifyPlacement::cpu);
        counters.verify_union += plan.experts.size();
        counters.verify_union_gpu += plan.experts_of[gpu_group];
        counters.verify_union_remote += plan.experts_of[remote_group];
        counters.verify_union_cpu += plan.experts_of[cpu_group];
        counters.verify_jobs += plan.rows;
        verify_layer_union.at(layer) += plan.experts.size();
        verify_layer_union_cpu.at(layer) += plan.experts_of[cpu_group];
        auto* routed   = static_cast<float*>(buffers.routed.p);
        auto* gathered = static_cast<std::uint16_t*>(buffers.gathered.p);
        const auto device_rows = plan.rows_of[gpu_group] + plan.rows_of[remote_group];
        const auto cpu_first   = plan.first_of[cpu_group];
        const auto cpu_rows    = plan.rows_of[cpu_group];
        std::vector<std::size_t> cpu_experts;
        std::size_t remote_begin = plan.experts.size(), remote_end = 0;
        for (std::size_t n = 0; n < plan.experts.size(); ++n) {
            if (plan.experts[n].placement == VerifyPlacement::cpu) { cpu_experts.push_back(n); }
            if (plan.experts[n].placement == VerifyPlacement::remote) {
                remote_begin = std::min(remote_begin, n);
                remote_end   = n + 1;
            }
        }
        if (cpu_rows) {
            if (verify_out_pending) {
                // The previous layer's upload from the pinned outputs preceded this layer's
                // routing readback, which the host has waited for: a query only.
                const auto started = SyncClock::now();
                note_sync(sync_cpu_out, started, await_event(verify_out_event));
                verify_out_pending = false;
            }
            for (std::uint32_t row = 0; row < cpu_rows; ++row) {
                std::copy_n(buffers.input + std::size_t(plan.column[cpu_first + row]) * hidden,
                            hidden, buffers.packed.data() + std::size_t(row) * hidden);
            }
        }
        const auto work_per_row = cpu_expert_work(one_column);
        const auto compute = [&](const std::array<Weight, 3>& weights_on_host, std::size_t n) {
            const auto& job = plan.experts[cpu_experts[n]];
            return cpu_expert_rows(weights_on_host, buffers.packed.data(), buffers.outputs,
                                   job.first - cpu_first, job.rows);
        };
        auto gate_up    = workspace.alloc(DType::FP32, {2 * width, static_cast<int>(columns)});
        auto activation = workspace.alloc(DType::BF16, {width, static_cast<int>(columns)});
        const auto run_gpu = [&] {
            const ExpertBlock shared(model.weight(prefix + "shared_gate"),
                                     model.weight(prefix + "shared_up"),
                                     model.weight(prefix + "shared_down"), c.swiglu_limit,
                                     options.fast_experts);
            Tensor input(moe.input.p, DType::BF16,
                         {static_cast<int>(c.hidden_size), static_cast<int>(columns)});
            Tensor result(moe.result.p, DType::FP32,
                          {static_cast<int>(c.hidden_size), static_cast<int>(columns)});
            timed(counters.verify_shared_seconds, [&] {
                shared.execute(input, gate_up, activation, result, stream(), options.gemv_v2_mode,
                               true);
            });
            if (!device_rows) { return; }
            // Packed inputs of the GPU and borrowed jobs: one copy kernel.
            std::vector<std::int32_t> targets(device_rows);
            for (std::uint32_t row = 0; row < device_rows; ++row) {
                targets[row] = static_cast<std::int32_t>(row);
            }
            verify_copy_columns(moe.input.p, hidden * 2, gathered, hidden * 2, hidden * 2,
                                std::span<const std::int32_t>(plan.column).first(device_rows),
                                targets, stream());
            if (remote_end > remote_begin) {
                // The worker starts on its experts while this device runs its own.
                const auto first = plan.first_of[remote_group];
                remote_verify_run(layer,
                                  std::span<const VerifyLeanPlan::Expert>(plan.experts)
                                      .subspan(remote_begin, remote_end - remote_begin),
                                  plan.rows_of[remote_group], gathered + std::size_t(first) * hidden,
                                  routed + std::size_t(first) * hidden);
                device.bind_to_current_thread();
            }
            for (const auto& job : plan.experts) {
                if (job.placement != VerifyPlacement::gpu) { continue; }
                const auto block = expert(layer, job.id, hold_decode_tiers());
                Tensor rows_in(gathered + std::size_t(job.first) * hidden, DType::BF16,
                               {static_cast<int>(c.hidden_size), static_cast<int>(job.rows)});
                Tensor rows_out(routed + std::size_t(job.first) * hidden, DType::FP32,
                                {static_cast<int>(c.hidden_size), static_cast<int>(job.rows)});
                auto gates       = gate_up.slice(1, 0, static_cast<int>(job.rows));
                auto activations = activation.slice(1, 0, static_cast<int>(job.rows));
                timed(counters.verify_gpu_seconds, [&] {
                    block.execute(rows_in, gates, activations, rows_out, stream(),
                                  options.gemv_v2_mode, true);
                });
            }
        };
        std::vector<std::array<Weight, 3>> held(cpu_experts.size());
        std::vector<std::uint8_t> on_lane(cpu_experts.size(), 0);
        std::vector<double> seconds(cpu_experts.size(), 0.0);
        const bool gated = cpu_rows && sync_lean_ready() && lane_gate_usable();
        bool deferred = false, gpu_ran = false;
        (void)hold_nested(
            cpu_experts.size(),
            [&](std::size_t n, const std::function<void()>& inner) {
                residency->on_host(layer, plan.experts[cpu_experts[n]].id,
                                   [&](const std::array<Weight, 3>& weights_on_host) {
                    if (residency->landing_contains(weights_on_host[0].payload)) {
                        // The landing frame is reused by the next lease: computed at once here.
                        seconds[n] = compute(weights_on_host, n);
                    } else {
                        held[n]    = weights_on_host;
                        on_lane[n] = 1;
                    }
                    inner();
                });
            },
            [&] {
                auto& thread = cpu_lane();
                const bool lane_work =
                    std::find(on_lane.begin(), on_lane.end(), std::uint8_t{1}) != on_lane.end();
                if (lane_work && gated) {
                    // The job owns copies of its weights; it reads `packed` and writes `outputs`
                    // until it is joined after the next routing readback.
                    auto& job = deferred_lane;
                    job.verify = true;
                    job.weights.clear();
                    job.slots.clear();
                    job.first.clear();
                    job.rows.clear();
                    job.works.clear();
                    for (std::size_t n = 0; n < cpu_experts.size(); ++n) {
                        if (!on_lane[n]) { continue; }
                        const auto& expert_job = plan.experts[cpu_experts[n]];
                        job.weights.push_back(held[n]);
                        job.first.push_back(expert_job.first - cpu_first);
                        job.rows.push_back(expert_job.rows);
                        job.works.push_back(work_per_row * expert_job.rows);
                    }
                    job.seconds.assign(job.weights.size(), 0.0);
                    job.work          = work_per_row;
                    job.verify_input  = buffers.packed.data();
                    job.verify_output = buffers.outputs;
                    if (++gate_sequence == 0) { ++gate_sequence; }
                    job.sequence = gate_sequence;
                    thread.start([this, sequence = job.sequence] { run_deferred_lane(sequence); });
                    job.pending = deferred = gate_pending = true;
                } else if (lane_work) {
                    thread.start([&] {
                        for (std::size_t n = 0; n < cpu_experts.size(); ++n) {
                            if (on_lane[n]) { seconds[n] = compute(held[n], n); }
                        }
                    });
                }
                CpuLaneJoin join(thread);
                run_gpu();
                gpu_ran = true;
                device.flush();
                if (deferred) {
                    join.detach(); // joined after the next routing readback
                    return;
                }
                if (!lane_work) { return; }
                const auto waited = SyncClock::now();
                const bool busy   = thread.busy();
                join.wait();
                note_sync(sync_lane_join, waited, busy);
                const auto wait_seconds =
                    std::chrono::duration<double>(SyncClock::now() - waited).count();
                counters.cpu_lane_wait_seconds += wait_seconds;
                counters.verify_lane_wait_seconds += wait_seconds;
            });
        if (!gpu_ran) {
            // A host lease was not granted (as in decode, the routes then run one by one here).
            run_gpu();
            for (std::size_t n = 0; n < cpu_experts.size(); ++n) {
                if (on_lane[n] || seconds[n] > 0) { continue; }
                residency->on_host(layer, plan.experts[cpu_experts[n]].id,
                                   [&](const std::array<Weight, 3>& weights_on_host) {
                                       seconds[n] = compute(weights_on_host, n);
                                   });
            }
            for (std::size_t n = 0; n < cpu_experts.size(); ++n) {
                if (!on_lane[n]) { continue; }
                on_lane[n] = 0; // its lease was released: computed again under a new lease
                residency->on_host(layer, plan.experts[cpu_experts[n]].id,
                                   [&](const std::array<Weight, 3>& weights_on_host) {
                                       seconds[n] = compute(weights_on_host, n);
                                   });
            }
        }
        for (std::size_t n = 0; n < cpu_experts.size(); ++n) {
            if (deferred && on_lane[n]) { continue; } // booked when the lane is joined
            observe_cpu_seconds(work_per_row * plan.experts[cpu_experts[n]].rows, seconds[n]);
            counters.verify_cpu_seconds += seconds[n];
        }
        if (!cpu_experts.empty()) { ++counters.cpu_lane_overlaps; }
        if (cpu_rows) {
            const auto started = std::chrono::steady_clock::now();
            if (gate_pending) {
                // Sync-lean: the device (not the host) waits here until the lane published.
                enqueue_lane_gate(gate_device, deferred_lane.sequence, lane_gate_timeout_ns,
                                  stream());
                gate_pending = false;
                ++sync_profile.gated_layers;
            }
            CUDA_CHECK(cudaMemcpyAsync(routed + std::size_t(cpu_first) * hidden, buffers.outputs,
                                       std::size_t(cpu_rows) * hidden * 4,
                                       cudaMemcpyHostToDevice, stream()));
            CUDA_CHECK(cudaEventRecord(verify_out_event, stream()));
            verify_out_pending = true;
            counters.cpu_transfer_bytes += std::uint64_t(cpu_rows) * hidden * 4;
            counters.cpu_transfer_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        }
        verify_routed_combine(static_cast<float*>(moe.result.p), routed,
                              static_cast<const float*>(moe.weights.p), plan.slot,
                              static_cast<int>(c.hidden_size), static_cast<int>(columns),
                              static_cast<int>(top_k), stream());
        ++sync_profile.layers;
        sync_profile.cpu_layers += cpu_rows ? 1 : 0;
        sync_profile.cpu_routes += cpu_rows;
    }

    // The head for every column of the pass: one projection, one pinned readback.
    void enqueue_verify_logits() {
        device.bind_to_current_thread();
        auto& buffers      = verify_buffers();
        auto& frame        = buffers.frame;
        const auto columns = frame.count;
        Tensor incoming(frame.columns.p, DType::FP32,
                        {static_cast<int>(c.hc_mult * c.hidden_size), static_cast<int>(columns)});
        incoming.nb[1] = static_cast<std::int64_t>(carry.bytes);
        Tensor previous_mix(buffers.previous.p, DType::FP32,
                            {static_cast<int>(c.hc_mult), static_cast<int>(columns)});
        const auto previous_offset =
            static_cast<std::byte*>(previous.data) - static_cast<std::byte*>(carry.p);
        CUDA_CHECK(cudaMemcpy2DAsync(previous_mix.data, std::size_t(c.hc_mult) * sizeof(float),
            static_cast<std::byte*>(frame.columns.p) + previous_offset, carry.bytes,
            std::size_t(c.hc_mult) * sizeof(float), columns, cudaMemcpyDeviceToDevice, stream()));
        Tensor normalized(buffers.normalized.p, DType::BF16,
                          {static_cast<int>(c.hidden_size), static_cast<int>(columns)});
        Tensor output(buffers.logits.p, DType::FP32,
                      {static_cast<int>(c.vocab_size), static_cast<int>(columns)});
        ops::manifold_hc_pre_norm(incoming, &previous_mix, vector("text/final_norm"), c.hc_mult,
                                  c.rms_norm_eps, normalized, nullptr, stream());
        prompt_projection(normalized, model.weight("text/output_head"), output, true);
        CUDA_CHECK(cudaMemcpyAsync(buffers.logits_host.data(), output.data, output.bytes(),
                                   cudaMemcpyDeviceToHost, stream()));
        CUDA_CHECK(cudaEventRecord(verify_logits_event, stream()));
        device.flush();
    }

    void read_verify_logits(std::vector<std::vector<float>>& all_logits) {
        device.bind_to_current_thread();
        auto& buffers      = verify_buffers();
        const auto columns = buffers.frame.count;
        const auto started = SyncClock::now();
        note_sync(sync_logits, started, await_event(verify_logits_event));
        counters.verify_logits_seconds +=
            std::chrono::duration<double>(SyncClock::now() - started).count();
        const auto* values = static_cast<const float*>(buffers.logits_host.data());
        const auto count   = std::size_t(columns) * c.vocab_size;
        if (!std::all_of(values, values + count, [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("DeepSeek verify: nonfinite vocabulary logits");
        }
        all_logits.clear();
        all_logits.reserve(columns);
        for (std::uint32_t column = 0; column < columns; ++column) {
            const auto* first = values + std::size_t(column) * c.vocab_size;
            all_logits.emplace_back(first, first + c.vocab_size);
        }
    }
    // ---- end decode-shaped verification -------------------------------------------------------

    std::vector<float> logits() { return read_logits(enqueue_logits()); }

    Tensor enqueue_logits() {
        device.bind_to_current_thread();
        auto final  = normalize(residual, "text/final_norm", nullptr, &previous, c.hc_mult);
        auto output = alloc(DType::FP32, c.vocab_size);
        project(final, "text/output_head", output);
        return output;
    }

    // Lean decode: the head's output leaves through pinned memory behind logits_event; the host
    // waits once, in read_logits.
    bool logits_readback = false;

    void enqueue_logits_readback(const Tensor& output) {
        device.bind_to_current_thread();
        if (!logits_host || logits_host->size() < output.bytes()) {
            logits_host = std::make_unique<PinnedHostBuffer>(output.bytes());
        }
        if (!logits_event) { logits_event = make_event(); }
        CUDA_CHECK(cudaMemcpyAsync(logits_host->data(), output.data, output.bytes(),
                                   cudaMemcpyDeviceToHost, stream()));
        CUDA_CHECK(cudaEventRecord(logits_event, stream()));
        device.flush();
        logits_readback = true;
    }

    std::vector<float> read_logits(const Tensor& output) {
        device.bind_to_current_thread();
        std::vector<float> result;
        if (logits_readback) {
            const auto started = SyncClock::now();
            note_sync(sync_logits, started, await_event(logits_event));
            logits_readback = false;
            const auto* values = static_cast<const float*>(logits_host->data());
            result.assign(values, values + output.numel());
        } else {
            result = snapshot(output);
            counters.host_syncs += 2;
        }
        if (!std::all_of(result.begin(), result.end(),
                         [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("DeepSeek: nonfinite vocabulary logits");
        }
        return result;
    }
};

struct Program::Impl {
    const Model& model;
    const TextConfig& c;
    std::uint32_t capacity, next = 0;
    bool poisoned = false;
    bool local_profile_prefill = false;
    // Prompt-adaptive placement (Program::replace_experts): the initial profile's route shares
    // and the prefill route counts (even / odd columns) at the previous call.
    std::vector<double> placement_prior;
    std::array<std::vector<std::uint32_t>, 2> replace_snapshot;
    ProgramOptions options;
    std::vector<std::unique_ptr<SegmentExecution>> segments;
    std::vector<std::unique_ptr<HandoffChannel>> handoffs;
    std::map<std::pair<std::size_t, std::size_t>, std::unique_ptr<BulkHandoff>> bulk_links;
    std::vector<std::weak_ptr<ProgramRollbackState::Impl>> rollback_states;

    void invalidate_rollback_states(std::uint32_t retained_position = 0) {
        std::erase_if(rollback_states, [&](const auto& reference) {
            const auto state = reference.lock();
            if (!state) { return true; }
            if (state->position <= retained_position) { return false; }
            state->valid = false;
            return true;
        });
    }



    double handoff_seconds      = 0;
    std::uint64_t handoff_bytes = 0;
    std::uint64_t steps         = 0;
    double step_wall_seconds    = 0;
    double verify_wall_seconds  = 0; // verify_lean passes (host wall)
    bool local_prefill_chunk    = false; // WP3: this prefill chunk uses prompt_moe_local

    // Experts in the compressed KV tails (ExpertCacheOptions::kv_tail_experts). A lent expert
    // moves from the GPU to the RAM tier as the context grows, so the option is accepted only
    // when no expert kernel makes the output depend on where the expert is computed.
    static bool kv_tails_enabled(const ProgramOptions& options) {
        return options.segment_experts.empty()
                   ? options.experts.kv_tail_experts
                   : std::any_of(options.segment_experts.begin(), options.segment_experts.end(),
                                 [](const auto& experts) { return experts.kv_tail_experts; });
    }

    static void validate_kv_tail_toggles(const ProgramToggles& toggles) {
        if (toggles.prefill_expert_major && toggles.prefill_em.cpu) {
            throw std::invalid_argument(
                "DeepSeek KV_TAIL_EXPERTS requires PREFILL_EM_CPU=0 with PREFILL_EXPERT_MAJOR=1");
        }
    }

    static void validate_kv_tail_cpu(const ProgramOptions& options) {
        if (options.cpu_miss.ggml_kernel ||
            std::any_of(options.segment_cpu_miss.begin(), options.segment_cpu_miss.end(),
                        [](const auto& cpu) { return cpu.ggml_kernel; })) {
            throw std::invalid_argument(
                "DeepSeek KV_TAIL_EXPERTS requires CPU_GGML=0 (not bitwise equal to the GPU)");
        }
    }

    static void validate_kv_tails(const ProgramOptions& options) {
        validate_kv_tail_toggles(options.toggles);
        validate_kv_tail_cpu(options);
        // The CPU library also reads CPU_GGML itself when no option set its default.
        if (cpu::canonical_cpu_default_kernel() == cpu::CanonicalCpuKernel::ggml) {
            throw std::invalid_argument(
                "DeepSeek KV_TAIL_EXPERTS requires CPU_GGML=0 (not bitwise equal to the GPU)");
        }
        if (ds4_experts_enabled()) {
            throw std::invalid_argument(
                "DeepSeek KV_TAIL_EXPERTS requires DS4_EXPERTS=0 (not bitwise equal to the CPU)");
        }
        if (!options.layer_walk_prefill) {
            throw std::invalid_argument(
                "DeepSeek KV_TAIL_EXPERTS requires LAYER_WALK_PREFILL=1 (no CPU experts in "
                "prefill)");
        }
    }

    // Before the first enqueue of a pass that feeds positions [next, end): retires on every
    // segment the lent experts those rows reach. All segments go first: a later one also
    // receives the sources' new rows (import_sources) and serves experts of an earlier one.
    void reserve_kv_positions(std::uint32_t end) {
        for (auto& segment : segments) { segment->reserve_kv_positions(end); }
    }

    // Before an expert tier is first filled, and after it: the lent slots take experts the RAM
    // tier already holds, longest-lived slot first.
    void attach_kv_tails() {
        for (auto& segment : segments) {
            const DeviceGuard guard(segment->device.device);
            segment->attach_kv_tails();
        }
    }

    void fill_kv_tails() {
        constexpr double max_seconds = 60; // bounds startup; an unfilled slot is only unused
        for (auto& segment : segments) {
            if (!segment->kv_tails_attached) { continue; }
            const DeviceGuard guard(segment->device.device);
            segment->device.bind_to_current_thread();
            (void)segment->residency->fill_kv_tails(std::numeric_limits<std::uint32_t>::max(),
                                                    max_seconds);
            segment->log_kv_tails("fill");
        }
    }

    // Any state change but verify_columns makes the recorded verification undo unusable.
    void discard_verify_undo() noexcept {
        for (auto& segment : segments) { segment->end_verify_undo(false); }
    }
    enum class HandoffKind { boundary, borrowed, kv };
    struct HandoffCounters {
        double seconds = 0;
        std::uint64_t bytes = 0, calls = 0;
    };
    std::array<HandoffCounters, 3> handoff_counters{};

    Impl(const Model& source, std::span<DeviceContext* const> devices, std::uint32_t context,
         Trace trace, Audit audit, ProgramOptions execution_options)
        : model(source), c(source.config()), capacity(context), options(execution_options) {
        options.toggles.validate_attention_batch_fp64(options.attention_prefill_batch,
                                                      options.attention_fp64_partitioned,
                                                      options.attention_fp32);
        if (options.gemv_v2_mode > 2 ||
            (options.attention_fp32 && options.attention_fp64_partitioned)) {
            throw std::invalid_argument("DeepSeek Program: invalid experimental kernel options");
        }
        if (kv_tails_enabled(options)) { validate_kv_tails(options); }
        if (devices.size() != model.segments().size() || devices.empty() ||
            (!options.segment_experts.empty() &&
             options.segment_experts.size() != devices.size()) ||
            (!options.segment_cpu_miss.empty() &&
             options.segment_cpu_miss.size() != devices.size())) {
            throw std::invalid_argument(
                "DeepSeek Program: one context and cache budget per segment required");
        }
        if (options.dspark_taps && c.num_hidden_layers < 40) {
            throw std::invalid_argument("DeepSeek DSpark taps: layers 37..39 required");
        }
        if (options.dspark_taps) {
            options.host_runtime_bytes =
                prefill_memory_detail::add(options.host_runtime_bytes, 8ULL << 20);
        }
        std::vector<ExpertCacheOptions> budgets = options.segment_experts;
        const bool inherited_host_budgets       = budgets.empty();
        if (budgets.empty()) { budgets.assign(devices.size(), options.experts); }
        auto host_reserve =
            (std::max<std::uint64_t>)(options.experts.host_reserve_bytes, 4ULL << 30);
        for (auto& budget : budgets) {
            budget.host_reserve_bytes =
                (std::max<std::uint64_t>)(budget.host_reserve_bytes, 4ULL << 30);
            host_reserve = std::max(host_reserve, budget.host_reserve_bytes);
        }
        const auto host_available = available_host_memory_bytes();
        std::vector<bool> has_engram(devices.size());
        std::uint64_t engram_owners = 0;
        for (std::size_t index = 0; index < devices.size(); ++index) {
            const auto range = model.segments()[index];
            has_engram[index] =
                std::any_of(c.engram.layers.begin(), c.engram.layers.end(),
                            [&](auto layer) { return layer >= range.begin && layer < range.end; });
            engram_owners += has_engram[index];
        }
        const auto host_usable = host_available > host_reserve ? host_available - host_reserve : 0;
        const auto expected_hot_bytes = std::uint64_t(context) * c.engram.columns() *
                                        (EngramRows::max_row_bytes + 32) * engram_owners;
        const auto hot_total =
            options.engram_hot_bytes.value_or(std::min(host_usable / 64, expected_hot_bytes));
        if (hot_total > host_usable || options.host_runtime_bytes > host_usable - hot_total ||
            (hot_total && !engram_owners)) {
            throw std::invalid_argument(
                "DeepSeek Engram hot-row budget exceeds shared Host ledger");
        }
        std::vector<std::uint64_t> hot_budgets(devices.size());
        auto hot_remaining    = hot_total;
        auto owners_remaining = engram_owners;
        for (std::size_t index = 0; index < devices.size(); ++index) {
            if (!has_engram[index]) { continue; }
            hot_budgets[index] = hot_remaining / owners_remaining;
            hot_remaining -= hot_budgets[index];
            --owners_remaining;
        }
        if (std::any_of(budgets.begin(), budgets.end(),
                        [](const auto& budget) { return budget.host_auto || budget.host_bytes; })) {
            std::vector<std::uint64_t> useful(devices.size());
            std::uint64_t total_useful = 0;
            auto reserve               = host_reserve;
            for (std::size_t index = 0; index < devices.size(); ++index) {
                const auto range = model.segments()[index];
                for (auto layer = range.begin; layer < range.end; ++layer) {
                    useful[index] += model.storage().expert(layer, 0).bytes() * c.num_experts;
                }
                total_useful += useful[index];
                reserve = std::max(reserve, budgets[index].host_reserve_bytes);
            }
            if (inherited_host_budgets && options.experts.host_bytes &&
                !options.experts.host_auto) {
                auto remaining = options.experts.host_bytes;
                for (std::size_t index = 0; index < devices.size(); ++index) {
                    const auto share = index + 1 == devices.size()
                                           ? remaining
                                           : std::uint64_t(static_cast<long double>(remaining) *
                                                           useful[index] / total_useful);
                    budgets[index].host_bytes = share;
                    remaining -= share;
                    total_useful -= useful[index];
                }
            }
            std::vector<ExpertHostBudget> requests;
            for (std::size_t index = 0; index < devices.size(); ++index) {
                requests.push_back(
                    {budgets[index].host_bytes, useful[index], budgets[index].host_auto});
            }
            const auto after_runtime = host_available - hot_total - options.host_runtime_bytes;
            const auto tracking = expert_host_tracking_allowance(after_runtime - reserve);
            const auto planned =
                plan_expert_host_budgets(after_runtime - tracking, reserve, requests);
            if (options.profile) {
                std::fprintf(stderr, "deepseek_host_ledger available=%llu reserve=%llu runtime_allowance=%llu tracking_allowance=%llu\n",
                    static_cast<unsigned long long>(host_available),
                    static_cast<unsigned long long>(reserve),
                    static_cast<unsigned long long>(options.host_runtime_bytes),
                    static_cast<unsigned long long>(tracking));
            }
            for (std::size_t index = 0; index < devices.size(); ++index) {
                budgets[index].host_planned_auto = budgets[index].host_auto;
                budgets[index].host_auto         = false;
                budgets[index].host_bytes        = planned[index];
            }
        }
        const bool source_service =
            options.cpu_miss.mode != CpuMissMode::disabled ||
            std::any_of(
                options.segment_cpu_miss.begin(), options.segment_cpu_miss.end(),
                [](const CpuMissOptions& cpu) { return cpu.mode != CpuMissMode::disabled; }) ||
            ((options.layer_walk_prefill || options.dspark_taps) && devices.size() > 1) ||
            std::any_of(budgets.begin(), budgets.end(), [](const ExpertCacheOptions& budget) {
                return budget.device_bytes || budget.device_auto || budget.host_bytes ||
                       budget.host_auto || budget.prefetch;
            });
        for (std::size_t index = 0; index < devices.size(); ++index) {
            if (!devices[index] || devices[index]->device != model.segments()[index].device) {
                throw std::invalid_argument(
                    "DeepSeek Program: contexts differ from Model segments");
            }
            auto per_segment             = options;
            per_segment.experts          = budgets[index];
            per_segment.engram_hot_bytes = hot_budgets[index];
            if (!options.segment_cpu_miss.empty()) {
                per_segment.cpu_miss = options.segment_cpu_miss[index];
            }
            segments.push_back(std::make_unique<SegmentExecution>(
                model, *devices[index], model.segments()[index], static_cast<std::uint32_t>(index),
                context, trace, audit, per_segment, source_service));
            if (index) {
                segments[index - 1]->following = segments[index].get();
                handoffs.push_back(std::make_unique<HandoffChannel>(devices[index - 1]->device,
                                                                    devices[index]->device,
                                                                    segments[index]->carry.bytes));
            }
        }
        engram_setup();
        if (options.profile) {
            // deepseek_vram_ledger phase=init (MiB): per segment device, the free VRAM before
            // and after the dense weights (Model), the segment's own buffers (KV/latents, window
            // rings, carry, workspace, Engram), the expert pool, and what is left free after
            // construction (frame headroom + prefill headroom + slack). total - free_before_model
            // is the CUDA context, the driver reserve and other processes (desktop).
            const auto mib = [](double bytes) { return bytes / 1048576.0; };
            for (std::size_t index = 0; index < segments.size(); ++index) {
                auto& segment     = *segments[index];
                const auto& load  = model.vram_load(index);
                const auto now    = segment.device.free_bytes();
                const auto& vram  = segment.vram;
                const auto pool   = segment.residency ? segment.residency->stats().device_capacity : 0;
                std::fprintf(stderr,
                             "deepseek_vram_ledger phase=init segment=%zu device=%d total_mib=%.1f "
                             "free_before_model_mib=%.1f dense_mib=%.1f other_mib=%.1f "
                             "segment_buffers_mib=%.1f pool_alloc_mib=%.1f pool_capacity_mib=%.1f "
                             "free_after_init_mib=%.1f frame_headroom_mib=%.1f "
                             "prefill_headroom_mib=%.1f capacity_tokens=%u\n",
                             index, segment.device.device, mib(double(load.total)),
                             mib(double(load.free_before)),
                             mib(double(load.free_before) - double(load.free_after)),
                             mib(double(load.free_after) - double(vram.start)),
                             mib(double(vram.start) - double(vram.before_pool)),
                             mib(double(vram.before_pool) - double(vram.after_pool)),
                             mib(double(pool)), mib(double(now)), mib(double(vram.frame_headroom)),
                             mib(double(segment.options.prefill_headroom_bytes)), context);
            }
            std::fflush(stderr);
        }
        for (std::size_t index = 0; index < segments.size(); ++index) {
            if (!segments[index]->residency) { continue; }
            segments[index]->residency->set_host_reader([this, index](std::uint32_t layer,
                                                                      std::uint32_t expert,
                                                                      std::span<std::byte> target) {
                for (std::size_t peer = 0; peer < segments.size(); ++peer) {
                    if (peer == index || !segments[peer]->residency) { continue; }
                    if (segments[peer]->residency->copy_host_resident(layer, expert, target)) {
                        return true;
                    }
                }
                return false;
            });
        }
        for (std::size_t index = 0; index < segments.size(); ++index) {
            if (!segments[index]->residency || !segments[index]->residency->miss_prefetch()) {
                continue;
            }
            // A miss another segment holds is served from there (peer RAM copy, borrowed route
            // or peer VRAM copy), never from the original GGUF: do not stage it.
            segments[index]->residency->set_stage_skip(
                [this, index](std::uint32_t layer, std::uint32_t expert) {
                    for (std::size_t peer = 0; peer < segments.size(); ++peer) {
                        if (peer == index || !segments[peer]->residency) { continue; }
                        auto& cache = *segments[peer]->residency;
                        if (cache.device_resident(layer, expert) ||
                            cache.host_resident(layer, expert)) {
                            return true;
                        }
                    }
                    return false;
                });
        }
        for (std::size_t index = 0; index < segments.size(); ++index) {
            if (!segments[index]->residency || !segments[index]->options.experts.exclusive_tiers) {
                continue;
            }
            ExpertResidency::PeerServices peers;
            peers.ready = [this, index](std::uint32_t layer, std::uint32_t expert) {
                for (std::size_t peer = 0; peer < segments.size(); ++peer) {
                    if (peer == index || !segments[peer]->residency) { continue; }
                    auto& cache = *segments[peer]->residency;
                    if (cache.device_resident(layer, expert) || cache.host_resident(layer, expert)) {
                        return true;
                    }
                }
                return false;
            };
            peers.copy_device = [this, index](std::uint32_t layer, std::uint32_t expert,
                                               std::span<std::byte> output) {
                for (std::size_t peer = 0; peer < segments.size(); ++peer) {
                    if (peer == index || !segments[peer]->residency) { continue; }
                    if (segments[peer]->residency->copy_device_resident(layer, expert, output)) {
                        return true;
                    }
                }
                return false;
            };
            peers.store_host = [this, index](std::uint32_t layer, std::uint32_t expert,
                                              const ExpertResidency::HostWriter& writer) {
                for (std::size_t peer = 0; peer < segments.size(); ++peer) {
                    if (peer == index || !segments[peer]->residency) { continue; }
                    if (segments[peer]->residency->store_host(layer, expert, writer)) { return true; }
                }
                return false;
            };
            peers.retire = [this, index](std::uint32_t layer, std::uint32_t expert,
                                          bool include_device) {
                for (std::size_t peer = 0; peer < segments.size(); ++peer) {
                    if (peer == index || !segments[peer]->residency) { continue; }
                    segments[peer]->residency->discard_copy(layer, expert, include_device);
                }
            };
            peers.execute_host = [this, index](std::uint32_t layer, std::uint32_t expert,
                                                const ExpertResidency::HostExecute& execute) {
                for (std::size_t peer = 0; peer < segments.size(); ++peer) {
                    if (peer == index || !segments[peer]->residency) { continue; }
                    if (segments[peer]->residency->execute_host_resident(layer, expert, execute)) {
                        return true;
                    }
                }
                return false;
            };
            segments[index]->residency->set_peer_services(std::move(peers));
        }
        std::size_t worker = segments.size() - 1;
        if (options.prefill_moe_device >= 0) {
            const auto found =
                std::find_if(segments.begin(), segments.end(), [&](const auto& segment) {
                    return segment->device.device == options.prefill_moe_device;
                });
            if (found == segments.end()) {
                throw std::invalid_argument("DeepSeek: MoE worker must own a segment");
            }
            worker = static_cast<std::size_t>(found - segments.begin());
        }
        if (options.reuse_borrowed_decode) {
            for (std::size_t owner = 0; owner < segments.size(); ++owner) {
                if (owner == worker) { continue; }
                segments[owner]->remote_expert = [this, owner,
                                                  worker](std::uint32_t layer, std::uint32_t expert,
                                                          const Tensor& input, Tensor& output) {
                    return decode_borrowed_expert(owner, worker, layer, expert, input, output);
                };
                if (options.batch_borrowed_decode) {
                    segments[owner]->remote_expert_batch =
                        [this, owner, worker](std::uint32_t layer,
                                              std::span<const std::int32_t> chosen,
                                              const Tensor& input, Tensor& output) {
                            return decode_borrowed_experts(owner, worker, layer, chosen, input, output);
                        };
                    // WP3: the same batch as plan + run, so the CPU lane can overlap the run.
                    segments[owner]->remote_expert_plan =
                        [this, owner, worker](std::uint32_t layer,
                                              std::span<const std::int32_t> chosen) {
                            return plan_borrowed_experts(owner, worker, layer, chosen);
                        };
                    segments[owner]->remote_expert_run =
                        [this, owner, worker](std::uint32_t layer,
                                              std::span<const std::int32_t> chosen,
                                              std::span<const std::uint8_t> handled,
                                              const Tensor& input, Tensor& output) {
                            run_borrowed_experts(owner, worker, layer, chosen, handled, input,
                                                 output);
                            segments[worker]->device.flush();
                        };
                    // Decode-shaped verification: the same borrowed routes, grouped by expert.
                    segments[owner]->remote_verify_plan = [this, owner, worker](std::uint32_t layer,
                                                                                std::uint32_t id) {
                        const std::array<std::int32_t, 1> chosen{static_cast<std::int32_t>(id)};
                        return plan_borrowed_experts(owner, worker, layer, chosen)[0] != 0;
                    };
                    segments[owner]->remote_verify_run =
                        [this, owner, worker](std::uint32_t layer,
                                              std::span<const VerifyLeanPlan::Expert> experts,
                                              std::uint32_t rows, const void* input,
                                              float* output) {
                            verify_remote_run(owner, worker, layer, experts, rows, input, output);
                        };
                }
            }
        }
    }

    ~Impl() {
        engram_save_state();
        for (auto& segment : segments) {
            if (segment->residency) {
                try {
                    segment->residency->cancel_prefetch();
                } catch (...) {}
            }
        }
        for (auto& segment : segments) {
            segment->device.bind_to_current_thread_noexcept();
            cudaStreamSynchronize(segment->stream());
        }
    }

    // ---- Engram: hot-row state file and speculative next-token reads ------------------------
    // The segment owning the first Engram layer (speculation target), or null.
    SegmentExecution* engram_owner() const {
        if (c.engram.layers.empty()) { return nullptr; }
        for (const auto& segment : segments) {
            if (c.engram.layers.front() >= segment->ownership.begin &&
                c.engram.layers.front() < segment->ownership.end) {
                return segment.get();
            }
        }
        return nullptr;
    }

    std::filesystem::path engram_state_path(std::size_t index) const {
        std::filesystem::path path(options.engram_state_file);
        if (index) { path += "." + std::to_string(index); }
        return path;
    }

    void engram_setup() {
        if (!options.engram_trace_file.empty()) {
            EngramDirectReader::trace_open(options.engram_trace_file);
        }
        if (!options.engram_state_file.empty()) {
            for (std::size_t index = 0; index < segments.size(); ++index) {
                auto& segment = *segments[index];
                if (!segment.engram_workspace.hot_rows_capacity()) { continue; }
                const auto loaded =
                    segment.engram_rows.load_hot(engram_state_path(index), segment.engram_workspace);
                if (options.profile) {
                    std::fprintf(stderr, "deepseek_engram_state load segment=%zu rows=%llu path=%s\n",
                                 index, static_cast<unsigned long long>(loaded),
                                 engram_state_path(index).string().c_str());
                }
            }
        }
        auto& head = *segments.back();
        head.engram_spec_hook = [this](std::uint32_t layer) { engram_spec_layer(layer, false); };
        head.engram_spec_gate_hook = [this](std::uint32_t layer) { engram_spec_layer(layer, true); };
    }

    void engram_save_state() noexcept {
        if (!options.engram_trace_file.empty()) { EngramDirectReader::trace_close(); }
        if (options.engram_state_file.empty()) { return; }
        for (std::size_t index = 0; index < segments.size(); ++index) {
            auto& segment = *segments[index];
            if (!segment.engram_workspace.hot_rows_capacity()) { continue; }
            try {
                segment.engram_rows.save_hot(engram_state_path(index), segment.engram_workspace);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "deepseek_engram_state save failed: %s\n", error.what());
            }
        }
    }

    // Head-segment layer start: enqueue the early-exit head at engram_spec_layer, then issue the
    // candidates' reads as soon as its logits reached the host.
    // engram_spec_gate: the head is enqueued at the first lane gate of a layer >= spec_layer
    // (the device idles there; the residual is then mid-layer, which only changes the guesses),
    // or at the start of layer spec_layer + 4 when no gate came.
    void engram_spec_layer(std::uint32_t layer, bool at_gate) {
        auto& head      = *segments.back();
        auto* owner     = engram_owner();
        const auto& tog = options.toggles;
        if (!owner || !tog.engram_spec_layer || !head.lean_step || !owner->engram_rows.direct()) {
            return;
        }
        if (layer >= tog.engram_spec_layer && layer > head.ownership.begin &&
            !head.engram_spec_enqueued && !head.engram_spec_done) {
            const bool now = tog.engram_spec_gate
                                 ? (at_gate || layer >= tog.engram_spec_layer + 4)
                                 : (!at_gate && layer == tog.engram_spec_layer);
            if (now) {
                head.engram_spec_enqueue();
                return;
            }
        }
        if (at_gate) { return; }
        if (head.engram_spec_ready()) {
            owner->engram_spec_issue(head.engram_spec_candidates(tog.engram_spec_topk));
        }
    }

    // Step end (logits read): an early head whose candidates were not issued yet issues now.
    // With engram_spec_final, the argmax of the final logits is read at demand priority now
    // (exact under greedy decoding; otherwise it only costs reads).
    void engram_spec_step_end(const std::vector<float>& logits) {
        auto& head  = *segments.back();
        auto* owner = engram_owner();
        if (head.engram_spec_enqueued) {
            const auto candidates = head.engram_spec_candidates(options.toggles.engram_spec_topk);
            if (owner && owner->engram_rows.direct()) {
                ++owner->engram_spec.late;
                owner->engram_spec_issue(candidates);
            }
        }
        if (options.toggles.engram_spec_final && owner && owner->engram_rows.direct() &&
            head.lean_step && !logits.empty()) {
            const auto best = std::max_element(logits.begin(), logits.end());
            owner->engram_spec_final(static_cast<std::int32_t>(best - logits.begin()));
        }
    }

    void apply_toggles(const ProgramToggles& toggles) {
        if (poisoned) {
            throw std::logic_error("DeepSeek toggles: reset required after failed execution");
        }
        for (auto& segment : segments) {
            segment->device.bind_to_current_thread();
            segment->collect_profile();
            // ATTENTION_GRAPH off: the kept per-layer graphs are released (on again: re-captured
            // and re-instantiated on the next decode step).
            if (!toggles.attention_graph) { segment->drop_layer_graphs(); }
            segment->options.toggles = toggles;
        }
        options.toggles = toggles;
        cpu::set_canonical_cpu_default_batch_reuse(toggles.cpu_batch_reuse);
        ops::set_weighted_relu_scores_exact_integer(toggles.index_score_int);
        fast::set_hc_tail_parallel(toggles.hc_tail_parallel);
    }

    BulkHandoff& bulk(std::size_t sender, std::size_t receiver) {
        const auto key = std::make_pair(sender, receiver);
        auto found     = bulk_links.find(key);
        if (found == bulk_links.end()) {
            found = bulk_links
                        .emplace(key, std::make_unique<BulkHandoff>(
                                          segments[sender]->device.device,
                                          segments[receiver]->device.device, 1ULL << 20, 2))
                        .first;
        }
        return *found->second;
    }

    void transfer(std::size_t sender, std::size_t receiver, const void* source, void* target,
                  std::size_t bytes, HandoffKind kind = HandoffKind::kv) {
        auto& attributed = handoff_counters[static_cast<std::size_t>(kind)];
        if (options.profile && options.toggles.event_profile) {
            // Receiver-stream span (includes waiting for the sender's earlier work); no host wait.
            segments[receiver]->scope_events.measure(
                &handoff_seconds, &attributed.seconds, segments[receiver]->stream(), [&] {
                    bulk(sender, receiver)
                        .transfer(source, target, bytes, segments[sender]->stream(),
                                  segments[receiver]->stream());
                });
            handoff_bytes += bytes;
            attributed.bytes += bytes;
            ++attributed.calls;
            return;
        }
        if (options.profile) {
            const DeviceGuard guard(segments[sender]->device.device);
            segments[sender]->device.synchronize();
        }
        const auto started = std::chrono::steady_clock::now();
        bulk(sender, receiver)
            .transfer(source, target, bytes, segments[sender]->stream(),
                      segments[receiver]->stream());
        handoff_bytes += bytes;
        if (options.profile) {
            const DeviceGuard guard(segments[receiver]->device.device);
            segments[receiver]->device.synchronize();
            const auto seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            handoff_seconds += seconds;
            attributed.seconds += seconds;
        }
        attributed.bytes += bytes;
        ++attributed.calls;
    }

    void import_sources(std::size_t receiver, std::uint32_t begin, std::uint32_t end) {
        auto& destination = *segments[receiver];
        for (std::uint32_t layer = 0; layer < destination.ownership.begin; ++layer) {
            auto& target = destination.layers[layer];
            if (!target.latents.bytes) { continue; }
            const auto ratio                = c.compress_ratios[layer];
            const auto [first_row, end_row] = compressed_rows(begin, end, ratio);
            if (first_row == end_row) { continue; }
            const auto owner =
                std::find_if(segments.begin(), segments.end(), [&](const auto& segment) {
                    return layer >= segment->ownership.begin && layer < segment->ownership.end;
                });
            if (owner == segments.end()) { throw std::logic_error("DeepSeek: missing KV owner"); }
            const auto sender = std::size_t(owner - segments.begin());
            auto& source      = (*owner)->layers[layer];
            for (auto item : {std::make_pair(&source.latents, &target.latents),
                              std::make_pair(&source.keys, &target.keys)}) {
                const auto row_bytes =
                    item.first == &source.latents ? c.head_dim * 2 : c.index_head_dim * 2;
                transfer(sender, receiver,
                         static_cast<const std::byte*>(item.first->p) + first_row * row_bytes,
                         static_cast<std::byte*>(item.second->p) + first_row * row_bytes,
                         std::size_t(end_row - first_row) * row_bytes);
            }
        }
    }

    bool decode_borrowed_expert(std::size_t owner, std::size_t worker, std::uint32_t layer,
                                std::uint32_t id, const Tensor& input, Tensor& output) {
        auto& source = *segments[owner];
        auto& target = *segments[worker];
        if (!target.residency || !target.residency->device_resident(layer, id) ||
            (source.residency && source.residency->device_resident(layer, id))) {
            return false;
        }
        const DeviceGuard restore(target.device.device);
        target.device.bind_to_current_thread();
        target.workspace.reset();
        auto activation_input = target.alloc(DType::BF16, c.hidden_size);
        auto gates            = target.alloc(DType::FP32, 2 * c.moe_intermediate_size);
        auto activated        = target.alloc(DType::BF16, c.moe_intermediate_size);
        auto result           = target.alloc(DType::FP32, c.hidden_size);
        transfer(owner, worker, input.data, activation_input.data, input.bytes(), HandoffKind::borrowed);
        const std::array<std::int32_t, 1> used{static_cast<std::int32_t>(id)};
        target.residency->touch(layer, used);
        const auto block = target.expert(layer, id);
        target.timed(target.counters.routed_compute_seconds, [&] {
            block.execute(activation_input, gates, activated, result, target.stream(),
                          target.options.gemv_v2_mode);
        });
        transfer(worker, owner, result.data, output.data, output.bytes(), HandoffKind::borrowed);
        ++source.counters.borrowed_decode_hits;
        return true;
    }

    std::vector<std::uint8_t> decode_borrowed_experts(
        std::size_t owner, std::size_t worker, std::uint32_t layer,
        std::span<const std::int32_t> chosen, const Tensor& input, Tensor& output) {
        auto handled = plan_borrowed_experts(owner, worker, layer, chosen);
        run_borrowed_experts(owner, worker, layer, chosen, handled, input, output);
        return handled;
    }

    // Which routes the worker serves from its VRAM (pure residency predicate, no side effects).
    std::vector<std::uint8_t> plan_borrowed_experts(std::size_t owner, std::size_t worker,
                                                    std::uint32_t layer,
                                                    std::span<const std::int32_t> chosen) {
        auto& source = *segments[owner];
        auto& target = *segments[worker];
        std::vector<std::uint8_t> handled(chosen.size(), 0);
        if (!target.residency) { return handled; }
        for (std::size_t route = 0; route < chosen.size(); ++route) {
            const auto id = static_cast<std::uint32_t>(chosen[route]);
            if (target.residency->device_resident(layer, id) &&
                (!source.residency || !source.residency->device_resident(layer, id))) {
                handled[route] = 1;
            }
        }
        return handled;
    }

    // Computes the planned routes on the worker; results packed in route order into `output`.
    void run_borrowed_experts(std::size_t owner, std::size_t worker, std::uint32_t layer,
                              std::span<const std::int32_t> chosen,
                              std::span<const std::uint8_t> handled, const Tensor& input,
                              Tensor& output) {
        auto& source = *segments[owner];
        auto& target = *segments[worker];
        const auto hits =
            static_cast<std::uint64_t>(std::count(handled.begin(), handled.end(), std::uint8_t{1}));
        if (!hits) { return; }
        const DeviceGuard restore(target.device.device);
        target.device.bind_to_current_thread();
        target.workspace.reset();
        auto activation_input = target.alloc(DType::BF16, c.hidden_size);
        auto gates            = target.alloc(DType::FP32, 2 * c.moe_intermediate_size);
        auto activated        = target.alloc(DType::BF16, c.moe_intermediate_size);
        auto results = target.workspace.alloc(DType::FP32,
                                               {int(c.hidden_size), int(hits)});
        CUDA_CHECK(cudaMemsetAsync(results.data, 0, results.bytes(), target.stream()));
        transfer(owner, worker, input.data, activation_input.data, input.bytes(), HandoffKind::borrowed);
        int packed_index = 0;
        for (std::size_t route = 0; route < chosen.size(); ++route) {
            if (!handled[route]) { continue; }
            const std::array<std::int32_t, 1> used{chosen[route]};
            target.residency->touch(layer, used);
            const auto block = target.expert(layer, static_cast<std::uint32_t>(chosen[route]));
            auto result = results.slice(1, packed_index++, 1);
            target.timed(target.counters.routed_compute_seconds, [&] {
                block.execute(activation_input, gates, activated, result, target.stream(),
                              target.options.gemv_v2_mode);
            });
        }
        auto output_prefix = output.slice(1, 0, static_cast<int>(hits));
        transfer(worker, owner, results.data, output_prefix.data, output_prefix.bytes(),
                 HandoffKind::borrowed);
        source.counters.borrowed_decode_hits += hits;
    }

    void prompt_moe(std::size_t owner, std::size_t worker, std::uint32_t layer,
                    SegmentExecution::PromptMoe& work, bool verification = false) {
        const auto prefix = "text/layers/" + std::to_string(layer) + "/moe/";
        std::array<Weight, 3> shared{model.weight(prefix + "shared_gate"),
                                     model.weight(prefix + "shared_up"),
                                     model.weight(prefix + "shared_down")};
        auto& executor = *segments[worker];
        const bool verify_cpu = verification && options.toggles.verify_cpu_experts;
        if (owner == worker) {
            executor.execute_prompt_experts(layer, work, shared, nullptr, verify_cpu);
            return;
        }
        if (local_prefill_chunk) {
            prompt_moe_local(owner, worker, layer, work, shared, verify_cpu);
            return;
        }
        const DeviceGuard worker_guard(executor.device.device);
        executor.device.bind_to_current_thread();
        if (!executor.residency) {
            throw std::logic_error("DeepSeek prefill: unified expert pool is unavailable");
        }
        SegmentExecution::PromptMoe borrowed(c, work.columns);
        borrowed.chosen = work.chosen;
        transfer(owner, worker, work.input.p, borrowed.input.p, work.input.bytes, HandoffKind::borrowed);
        transfer(owner, worker, work.weights.p, borrowed.weights.p, work.weights.bytes, HandoffKind::borrowed);
        std::size_t bytes = 0;
        for (const auto& weight : shared) { bytes += (weight.payload_bytes + 255) / 256 * 256; }
        DeviceBuffer shared_storage(bytes);
        std::size_t offset = 0;
        for (auto& weight : shared) {
            if (!is_gguf(weight.qtype) || weight.layout != QuantLayout::GgufBlocks) {
                throw std::logic_error(
                    "DeepSeek prefill: borrowed shared expert must retain GGUF bytes");
            }
            auto* destination = static_cast<std::byte*>(shared_storage.p) + offset;
            const auto relocated = relocate_gguf_payload(weight, destination, weight.payload_bytes);
            transfer(owner, worker, weight.payload, destination, weight.payload_bytes, HandoffKind::borrowed);
            weight = relocated;
            offset += (weight.payload_bytes + 255) / 256 * 256;
        }
        executor.execute_prompt_experts(layer, borrowed, shared, executor.residency.get(), verify_cpu);
        transfer(worker, owner, borrowed.result.p, work.result.p, work.result.bytes, HandoffKind::borrowed);
        executor.device.synchronize();
        {
            const DeviceGuard guard(segments[owner]->device.device);
            segments[owner]->device.synchronize();
        }
    }

    // ---- WP3 residency-aware prefill MoE (ProgramToggles::prefill_local_moe) -------------------
    // The owner computes its shared expert and every routed expert resident in its VRAM; the MoE
    // worker computes the rest from its own tiers. Only the layer input (to the worker) and the
    // worker's packed outputs (back) cross the link; no expert or shared weights are shipped. The
    // owner combines column by column in rank order (prompt_combine), the order of the
    // single-device path, so the result is bitwise that of execute_prompt_experts given
    // device-independent expert kernels (the decode borrowed path relies on the same property).
    void prompt_moe_local(std::size_t owner, std::size_t worker, std::uint32_t layer,
                          SegmentExecution::PromptMoe& work, const std::array<Weight, 3>& shared,
                          bool verify_cpu = false) {
        auto& local    = *segments[owner];
        auto& executor = *segments[worker];
        if (!executor.residency) {
            throw std::logic_error("DeepSeek prefill: unified expert pool is unavailable");
        }
        if (work.routed.bytes < std::size_t(work.columns) * c.top_k_experts * c.hidden_size * 4) {
            throw std::logic_error("DeepSeek prefill: owner routed storage is unavailable");
        }
        const DeviceGuard restore(local.device.device);
        const auto groups =
            group_expert_routes(work.chosen, work.columns, c.top_k_experts, c.num_experts);
        std::vector<std::uint8_t> resident(c.num_experts, 0);
        if (local.residency) {
            for (std::uint32_t id = 0; id < c.num_experts; ++id) {
                resident[id] = !groups[id].empty() && local.residency->device_resident(layer, id);
            }
        }
        const auto placement = place_prefill_routes(groups, resident, work.columns, c.top_k_experts);
        auto* owner_routed   = static_cast<float*>(work.routed.p);
        DeviceBuffer worker_input, worker_routed;
        if (placement.worker_slots) {
            // The input leaves before the owner's shared expert is enqueued on the same stream.
            executor.device.bind_to_current_thread();
            worker_input  = DeviceBuffer(work.input.bytes);
            worker_routed = DeviceBuffer(std::size_t(placement.worker_slots) * c.hidden_size * 4);
            transfer(owner, worker, work.input.p, worker_input.p, work.input.bytes,
                     HandoffKind::borrowed);
        }
        local.workspace.reset();
        const auto owner_tiles = local.prompt_tiles();
        local.prompt_shared(owner_tiles, work.input.p, work.result.p, work.columns, shared);
        // Same ranking update as the borrowed path (the worker's cache sees every route).
        for (std::uint32_t column = 0; column < work.columns; ++column) {
            executor.residency->touch(layer, std::span<const std::int32_t>(work.chosen).subspan(
                                                 std::size_t(column) * c.top_k_experts,
                                                 c.top_k_experts));
        }
        if (placement.worker_slots) {
            executor.workspace.reset();
            const auto worker_tiles = executor.prompt_tiles();
            executor.prompt_routed(layer, worker_tiles, groups, worker_input.p,
                                   static_cast<float*>(worker_routed.p), placement, false,
                                   placement.owner_slots, executor.residency.get(), verify_cpu, work.columns);
        }
        local.prompt_routed(layer, owner_tiles, groups, work.input.p, owner_routed, placement, true,
                            0, nullptr);
        if (placement.worker_slots) {
            transfer(worker, owner, worker_routed.p,
                     owner_routed + std::size_t(placement.owner_slots) * c.hidden_size,
                     worker_routed.bytes, HandoffKind::borrowed);
        }
        local.prompt_combine(work.result.p, owner_routed, work.weights.p, work.columns, placement);
        if (placement.worker_slots) {
            // Release the worker's buffers on its device once every copy from them completed.
            executor.device.bind_to_current_thread();
            executor.device.synchronize();
            worker_input  = DeviceBuffer{};
            worker_routed = DeviceBuffer{};
            local.device.bind_to_current_thread();
            local.device.synchronize();
        }
        local.device.bind_to_current_thread();
    }
    // ---- end WP3 residency-aware prefill MoE --------------------------------------------------

    // ---- expert-major prefill MoE (ProgramToggles::prefill_expert_major) ----------------------
    // One layer of a chunk: route groups over all columns, every routed expert of the union run
    // once over its columns on the lane chosen by place_expert_major (prefill_expert_major.h):
    // VRAM experts on the GPU holding them, the others uploaded once from a RAM frame into a
    // staging ring (two halves, uploads of batch k+1 overlap batch k) or run on the CPU lane from
    // the RAM frame. Leases only: no promotion, no demotion, no ranking change but touch(), and
    // a source read only for an expert no tier holds. Rows land in the owner's routed buffer
    // (remote rows through the bulk handoff, CPU rows in one upload) and one kernel combines
    // them per column in rank order onto the shared expert's output.
    struct ExpertMajorScratch {
        int device = -1;
        DeviceBuffer staging, xq, mid, plan;
        // A segment never owns a layer and serves another owner concurrently. Remote
        // transfers finish at settle.run() before the next layer uses these buffers.
        std::unique_ptr<SegmentExecution::PromptMoe> moe;
        std::unique_ptr<PinnedHostBuffer> plan_host;
        std::uint64_t row_capacity = 0, mid_rows = 0;
        cudaStream_t copy = nullptr;
        std::array<cudaEvent_t, 2> uploaded{}, consumed{};
        std::array<cudaEvent_t, 4> timing{}; // compute begin/end, upload begin/end

        ExpertMajorScratch() = default;
        ExpertMajorScratch(const ExpertMajorScratch&)            = delete;
        ExpertMajorScratch& operator=(const ExpertMajorScratch&) = delete;

        void release() noexcept {
            if (device < 0) { return; }
            try {
                const DeviceGuard guard(device);
                if (copy) {
                    cudaStreamSynchronize(copy);
                    cudaStreamDestroy(copy);
                    copy = nullptr;
                }
                for (auto* events : {&uploaded, &consumed}) {
                    for (auto& event : *events) {
                        if (event) { cudaEventDestroy(event); }
                        event = nullptr;
                    }
                }
                for (auto& event : timing) {
                    if (event) { cudaEventDestroy(event); }
                    event = nullptr;
                }
                staging = DeviceBuffer{};
                xq      = DeviceBuffer{};
                mid     = DeviceBuffer{};
                moe.reset();
                plan    = DeviceBuffer{};
            } catch (...) {}
            plan_host.reset();
            device = -1;
        }
        ~ExpertMajorScratch() { release(); }
    };

    struct ExpertMajorStats {
        static constexpr std::size_t max_devices = PrefillExpertMajorOptions::max_devices;
        std::uint64_t layers = 0, experts = 0, vram = 0, remote_vram = 0, cpu = 0, source = 0;
        std::uint64_t rows = 0, cpu_rows = 0, remote_rows = 0, source_bytes = 0;
        std::array<std::uint64_t, max_devices> uploaded{}, upload_bytes{}, grouped{}, exact{};
        std::array<double, max_devices> gpu_ms{}, upload_ms{};
        double moe_seconds = 0, cpu_seconds = 0, cpu_wait_seconds = 0, sync_seconds = 0;
        double predicted_seconds = 0, source_seconds = 0;
    };

    std::vector<std::unique_ptr<ExpertMajorScratch>> em_scratch;
    std::unique_ptr<PinnedHostBuffer> em_host_input, em_host_output;
    std::vector<std::uint16_t> em_packed;
    bool em_chunk = false;
    ExpertMajorStats em_stats;

    bool expert_major_enabled(bool verification) const noexcept {
        return options.toggles.prefill_expert_major && !verification &&
               segments.size() <= PrefillExpertMajorOptions::max_devices;
    }

    double em_link(std::size_t index) const {
        const auto& em = options.toggles.prefill_em;
        if (em.link_bytes_per_second[index] > 0) { return em.link_bytes_per_second[index]; }
        const auto& segment = *segments[index];
        if (segment.options.cpu_miss.pcie_bytes_per_second > 0) {
            return segment.options.cpu_miss.pcie_bytes_per_second;
        }
        return std::string_view(segment.device.props.name).find("PRO") != std::string_view::npos
                   ? 3.1e9
                   : 25e9;
    }

    double em_row_seconds(std::size_t index) const {
        const auto& em = options.toggles.prefill_em;
        if (em.gpu_row_seconds[index] > 0) { return em.gpu_row_seconds[index]; }
        return std::string_view(segments[index]->device.props.name).find("PRO") !=
                       std::string_view::npos
                   ? 10e-6
                   : 5e-6;
    }

    double em_expert_seconds(std::size_t index) const {
        return std::string_view(segments[index]->device.props.name).find("PRO") !=
                       std::string_view::npos
                   ? 15e-6
                   : 10e-6;
    }

    // A GPU whose host link beats some other segment's may compute that segment's host experts.
    bool em_remote_capable(std::size_t index) const {
        const auto& em = options.toggles.prefill_em;
        if (!em.remote || !em.remote_rows_per_column || segments.size() < 2) { return false; }
        for (std::size_t other = 0; other < segments.size(); ++other) {
            if (other != index && em_link(index) > em_link(other)) { return true; }
        }
        return false;
    }

    std::uint64_t em_plan_bytes(std::uint32_t columns) const {
        const auto rows    = std::uint64_t(columns) * c.top_k_experts;
        const auto experts = std::uint64_t(c.num_experts) + 2;
        const auto ints    = 3 * (rows + experts + columns + 2) + 2 * rows + 2 * columns;
        return ints * 4 + 3 * experts * sizeof(void*) + 16 * 256;
    }

    // Planner terms of one segment's scratch: {fixed bytes, bytes per column}.
    std::pair<std::uint64_t, std::uint64_t> em_memory() const {
        const auto& em    = options.toggles.prefill_em;
        const auto hidden = int(c.hidden_size);
        const auto width  = int(c.moe_intermediate_size);
        std::uint64_t per_column = prefill_q8_bytes(hidden, 1) +
                                   prefill_mid_bytes(width, int(c.top_k_experts)) +
                                   (em_plan_bytes(1024) - em_plan_bytes(0)) / 1024 + 1;
        // The owner-routed term already charges this device's full PromptMoe.
        return {em.staging_bytes + em_plan_bytes(0), per_column};
    }

    void em_begin(std::uint32_t columns) {
        em_end();
        const auto& em = options.toggles.prefill_em;
        em_stats       = ExpertMajorStats{};
        for (std::size_t index = 0; index < segments.size(); ++index) {
            auto& segment = *segments[index];
            const DeviceGuard guard(segment.device.device);
            segment.device.bind_to_current_thread();
            auto scratch      = std::make_unique<ExpertMajorScratch>();
            scratch->device   = segment.device.device;
            scratch->staging  = DeviceBuffer(em.staging_bytes);
            scratch->xq       = DeviceBuffer(prefill_q8_bytes(int(c.hidden_size), int(columns)));
            scratch->mid_rows = std::uint64_t(columns) * c.top_k_experts;
            scratch->mid      = DeviceBuffer(
                prefill_mid_bytes(int(c.moe_intermediate_size), int(scratch->mid_rows)));
            if (em_remote_capable(index)) {
                scratch->row_capacity = (std::min)(scratch->mid_rows,
                    std::uint64_t(columns) * em.remote_rows_per_column);
                scratch->moe = std::make_unique<SegmentExecution::PromptMoe>(c, columns);
            }
            scratch->plan      = DeviceBuffer(em_plan_bytes(columns));
            scratch->plan_host = std::make_unique<PinnedHostBuffer>(em_plan_bytes(columns));
            CUDA_CHECK(cudaStreamCreateWithFlags(&scratch->copy, cudaStreamNonBlocking));
            for (auto* events : {&scratch->uploaded, &scratch->consumed}) {
                for (auto& event : *events) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
                }
            }
            for (auto& event : scratch->timing) { CUDA_CHECK(cudaEventCreate(&event)); }
            em_scratch.push_back(std::move(scratch));
        }
        em_chunk = true;
    }

    void em_end() noexcept {
        for (auto& scratch : em_scratch) {
            if (scratch) { scratch->release(); }
        }
        em_scratch.clear();
        em_chunk = false;
    }

    struct PromptTiming {
        double attention, engram_wait, engram_batch;
    };

    // Engram timings live in the workspace and direct reader, not the segment's ProgramStats.
    static PromptTiming prompt_timing(const SegmentExecution& segment) {
        return {segment.counters.attention_seconds,
                segment.engram_workspace.counters().direct_wait_seconds,
                segment.engram_rows.direct_counters().batch_seconds};
    }

    void em_report(std::size_t begin, std::uint32_t columns, double wall,
                   const std::vector<PromptTiming>& before) const {
        const auto& s    = em_stats;
        double attention = 0, engram_wait = 0, engram_batch = 0;
        for (std::size_t index = 0; index < segments.size(); ++index) {
            const auto now = prompt_timing(*segments[index]);
            const auto& then = before[index];
            attention += now.attention - then.attention;
            engram_wait += now.engram_wait - then.engram_wait;
            engram_batch += now.engram_batch - then.engram_batch;
        }
        std::string devices;
        for (std::size_t index = 0; index < segments.size(); ++index) {
            char text[320];
            std::snprintf(text, sizeof(text),
                          " d%zu_gpu_ms=%.1f d%zu_upload_ms=%.1f d%zu_uploaded=%llu "
                          "d%zu_upload_mb=%.1f d%zu_grouped=%llu d%zu_exact=%llu",
                          index, s.gpu_ms[index], index, s.upload_ms[index], index,
                          static_cast<unsigned long long>(s.uploaded[index]), index,
                          double(s.upload_bytes[index]) / 1048576.0, index,
                          static_cast<unsigned long long>(s.grouped[index]), index,
                          static_cast<unsigned long long>(s.exact[index]));
            devices += text;
        }
        std::fprintf(stderr,
                     "deepseek_prefill_em begin=%zu columns=%u wall_ms=%.1f tokens_per_s=%.1f "
                     "moe_ms=%.1f non_moe_ms=%.1f attention_ms=%.1f engram_wait_ms=%.1f "
                     "engram_batch_ms=%.1f layers=%llu experts=%llu vram=%llu remote_vram=%llu "
                     "cpu_experts=%llu cpu_rows=%llu remote_rows=%llu rows=%llu cpu_ms=%.1f "
                     "cpu_wait_ms=%.1f sync_ms=%.1f predicted_ms=%.1f source_experts=%llu "
                     "source_mb=%.1f source_ms=%.1f%s\n",
                     begin, columns, wall * 1e3, wall > 0 ? columns / wall : 0.0,
                     s.moe_seconds * 1e3, (wall - s.moe_seconds) * 1e3, attention * 1e3,
                     engram_wait * 1e3, engram_batch * 1e3,
                     static_cast<unsigned long long>(s.layers),
                     static_cast<unsigned long long>(s.experts),
                     static_cast<unsigned long long>(s.vram),
                     static_cast<unsigned long long>(s.remote_vram),
                     static_cast<unsigned long long>(s.cpu),
                     static_cast<unsigned long long>(s.cpu_rows),
                     static_cast<unsigned long long>(s.remote_rows),
                     static_cast<unsigned long long>(s.rows), s.cpu_seconds * 1e3,
                     s.cpu_wait_seconds * 1e3, s.sync_seconds * 1e3, s.predicted_seconds * 1e3,
                     static_cast<unsigned long long>(s.source),
                     double(s.source_bytes) / 1048576.0, s.source_seconds * 1e3, devices.c_str());
        std::fflush(stderr);
    }

    void prompt_moe_expert_major(std::size_t owner, std::uint32_t layer,
                                 SegmentExecution::PromptMoe& work) {
        const auto started = std::chrono::steady_clock::now();
        const auto& em     = options.toggles.prefill_em;
        const auto count   = segments.size();
        auto& local        = *segments[owner];
        if (em_scratch.size() != count) {
            throw std::logic_error("DeepSeek expert-major prefill: scratch is unavailable");
        }
        const DeviceGuard restore(local.device.device);
        const auto hidden    = std::size_t(c.hidden_size);
        const auto width     = int(c.moe_intermediate_size);
        const auto top_k     = c.top_k_experts;
        const auto columns   = work.columns;
        const auto row_bytes = hidden * sizeof(float);
        const auto routes    = std::size_t(columns) * top_k;
        if (!columns || work.routed.bytes < routes * row_bytes ||
            em_scratch[owner]->mid_rows < routes ||
            em_scratch[owner]->xq.bytes < prefill_q8_bytes(int(hidden), int(columns))) {
            throw std::logic_error("DeepSeek expert-major prefill: chunk exceeds its scratch");
        }
        const auto prefix = "text/layers/" + std::to_string(layer) + "/moe/";
        const std::array<Weight, 3> shared{model.weight(prefix + "shared_gate"),
                                           model.weight(prefix + "shared_up"),
                                           model.weight(prefix + "shared_down")};
        const auto groups = group_expert_routes(work.chosen, columns, top_k, c.num_experts);
        if (local.residency) {
            for (std::uint32_t column = 0; column < columns; ++column) {
                local.residency->touch(layer, std::span<const std::int32_t>(work.chosen).subspan(
                                                  std::size_t(column) * top_k, top_k));
            }
        }
        const bool grouped_kernel =
            em.gpu_kernel == 1 || (em.gpu_kernel < 0 && ds4_experts_enabled());
        const bool tile_ok = prefill_grouped_shape_supported(em.tile_tokens, em.down_rows);

        // ---- leases ----------------------------------------------------------------------
        struct Held {
            std::uint32_t id = 0, rows = 0;
            std::uint64_t bytes     = 0;
            int vram                = -1;
            ExpertResidency* holder = nullptr;
            std::optional<ExpertResidency::PrefillLease> lease;
            std::vector<std::byte> source;
            std::array<Weight, 3> host{};
            const std::byte* host_bytes = nullptr;
        };
        std::vector<Held> held;
        held.reserve(c.num_experts);
        std::vector<std::size_t> order{owner};
        for (std::size_t index = 0; index < count; ++index) {
            if (index != owner) { order.push_back(index); }
        }
        std::vector<std::uint8_t> used_device(count, 0);
        used_device[owner] = 1;
        // Releases the leases once every stream that may read them is idle (also on failure).
        struct Settle {
            Impl& impl;
            std::vector<Held>& held;
            std::vector<std::uint8_t>& used;
            bool done = false;
            void run() {
                done = true;
                for (std::size_t index = 0; index < used.size(); ++index) {
                    if (!used[index]) { continue; }
                    auto& segment = *impl.segments[index];
                    const DeviceGuard guard(segment.device.device);
                    CUDA_CHECK(cudaStreamSynchronize(segment.stream()));
                    CUDA_CHECK(cudaStreamSynchronize(impl.em_scratch[index]->copy));
                }
                for (auto& item : held) {
                    if (item.lease) {
                        item.holder->release_prefill(*item.lease);
                        item.lease.reset();
                    }
                }
            }
            ~Settle() {
                if (done) { return; }
                for (std::size_t index = 0; index < used.size(); ++index) {
                    if (!used[index]) { continue; }
                    auto& segment = *impl.segments[index];
                    segment.device.bind_to_current_thread_noexcept();
                    cudaStreamSynchronize(segment.stream());
                    if (impl.em_scratch.size() > index && impl.em_scratch[index]->copy) {
                        cudaStreamSynchronize(impl.em_scratch[index]->copy);
                    }
                }
                for (auto& item : held) {
                    if (!item.lease) { continue; }
                    try {
                        item.holder->release_prefill(*item.lease);
                    } catch (...) {}
                }
            }
        } settle{*this, held, used_device};
        std::vector<std::uint64_t> remote_vram_rows(count, 0);
        for (std::uint32_t id = 0; id < c.num_experts; ++id) {
            if (groups[id].empty()) { continue; }
            auto& item = held.emplace_back();
            item.id    = id;
            item.rows  = static_cast<std::uint32_t>(groups[id].size());
            for (const auto index : order) {
                auto* cache = segments[index]->residency.get();
                if (!cache) { continue; }
                if (!item.bytes) { item.bytes = cache->expert_bytes(layer, id); }
                auto lease = cache->acquire_prefill(layer, id, true);
                if (!lease) { continue; }
                if (index != owner &&
                    remote_vram_rows[index] + item.rows > em_scratch[index]->row_capacity) {
                    cache->release_prefill(*lease);
                    continue;
                }
                if (index != owner) { remote_vram_rows[index] += item.rows; }
                item.vram   = static_cast<int>(index);
                item.holder = cache;
                item.lease  = std::move(lease);
                break;
            }
            if (item.vram >= 0) { continue; }
            for (const auto index : order) {
                auto* cache = segments[index]->residency.get();
                if (!cache) { continue; }
                auto lease = cache->acquire_prefill(layer, id, false);
                if (!lease) { continue; }
                item.holder     = cache;
                item.host       = lease->weights;
                item.host_bytes = lease->bytes;
                item.lease      = std::move(lease);
                break;
            }
            if (item.lease) { continue; }
            // No tier holds it: one source read into this layer's private buffer.
            for (const auto index : order) {
                if (segments[index]->residency) {
                    item.holder = segments[index]->residency.get();
                    break;
                }
            }
            if (!item.holder) {
                throw std::logic_error("DeepSeek expert-major prefill: expert pool unavailable");
            }
            const auto read_started = std::chrono::steady_clock::now();
            item.source.resize(item.bytes);
            item.holder->read_prefill_source(layer, id, item.source);
            item.host       = item.holder->weights_at(layer, id, item.source.data());
            item.host_bytes = item.source.data();
            em_stats.source_seconds += std::chrono::duration<double>(
                                           std::chrono::steady_clock::now() - read_started)
                                           .count();
            ++em_stats.source;
            em_stats.source_bytes += item.bytes;
        }

        // ---- placement and packing -------------------------------------------------------
        std::vector<ExpertMajorExpert> experts(held.size());
        for (std::size_t index = 0; index < held.size(); ++index) {
            experts[index] = {held[index].id, held[index].rows, held[index].bytes,
                              held[index].vram};
        }
        std::vector<ExpertMajorDevice> lanes(count);
        for (std::size_t index = 0; index < count; ++index) {
            auto& lane                 = lanes[index];
            lane.link_bytes_per_second = em_link(index);
            lane.row_seconds           = em_row_seconds(index);
            lane.expert_seconds        = em_expert_seconds(index);
            lane.uploads               = em_scratch[index]->staging.bytes > 0;
            lane.remote = index != owner && em_scratch[index]->row_capacity > 0 &&
                          lane.link_bytes_per_second > em_link(owner);
            lane.row_capacity = index == owner ? std::numeric_limits<std::uint64_t>::max()
                                               : em_scratch[index]->row_capacity;
        }
        ExpertMajorCosts costs;
        if (em.cpu && cpu::canonical_projection_avx2_available()) {
            costs.cpu_row_seconds =
                em.cpu_row_seconds > 0
                    ? em.cpu_row_seconds
                    : 0.28e-3 * 11.0 / double(std::max(1U, local.options.cpu_miss.workers));
            costs.cpu_expert_seconds = 20e-6;
        }
        costs.row_bytes      = double(row_bytes);
        costs.input_bytes    = double(columns) * double(hidden) * 2;
        const auto placement = place_expert_major(experts, owner, lanes, costs);
        const auto layout = layout_expert_major(groups, experts, placement, count, columns, top_k);
        em_stats.predicted_seconds += placement.makespan;

        // Per-device plan: lane experts in layout order, their weights, tiles and launches.
        struct Launch {
            int phase               = -1;
            std::int32_t tile_begin = 0, tiles = 0;
            QType gate = QType::GGUF_IQ2_XXS, down = QType::GGUF_IQ2_XXS;
        };
        struct LanePlan {
            std::vector<std::size_t> item;              // per lane expert: index into held
            std::vector<std::uint32_t> first, rows;     // lane-local rows
            // Phase -1 (resident) starts at boundary[0], batch b at boundary[b + 1].
            std::vector<std::size_t> boundary;
            std::vector<std::uint64_t> offset;          // inside the batch's staging half
            std::vector<std::array<Weight, 3>> weights; // on the lane's device
            std::vector<std::uint8_t> grouped;
            std::vector<std::int32_t> tile_expert, tile_row, tile_rows, row_column;
            std::vector<const void*> gate, up, down;
            std::vector<Launch> launches;
            std::vector<std::int32_t> shared_expert, shared_row, shared_rows, shared_column;
            std::vector<Launch> shared_launches;
            std::uint32_t batches = 0;
            std::uint64_t half    = 0;
            bool any_grouped = false, any_exact = false;
            const std::int32_t *d_tile_expert = nullptr, *d_tile_row = nullptr,
                               *d_tile_rows = nullptr, *d_row_column = nullptr;
            const std::int32_t *d_shared_expert = nullptr, *d_shared_row = nullptr,
                               *d_shared_rows = nullptr, *d_shared_column = nullptr;
            const std::int32_t* d_slots = nullptr;
            const void* const* d_gate   = nullptr;
            const void* const* d_up     = nullptr;
            const void* const* d_down   = nullptr;
        };
        const auto tile      = std::uint32_t(em.tile_tokens);
        const auto add_tiles = [&](LanePlan& plan, std::vector<std::int32_t>& expert_of,
                                   std::vector<std::int32_t>& row_of,
                                   std::vector<std::int32_t>& rows_of, std::vector<Launch>& out,
                                   int phase, std::span<const std::uint32_t> members) {
            // One launch per (gate, down) format pair, in first-appearance order.
            std::vector<std::pair<QType, QType>> formats;
            for (const auto e : members) {
                const std::pair format{plan.weights[e][0].qtype, plan.weights[e][2].qtype};
                if (std::find(formats.begin(), formats.end(), format) == formats.end()) {
                    formats.push_back(format);
                }
            }
            for (const auto& format : formats) {
                Launch launch{phase, static_cast<std::int32_t>(expert_of.size()), 0, format.first,
                              format.second};
                for (const auto e : members) {
                    if (plan.weights[e][0].qtype != format.first ||
                        plan.weights[e][2].qtype != format.second) {
                        continue;
                    }
                    for (std::uint32_t row = 0; row < plan.rows[e]; row += tile) {
                        if (launch.tiles == 65535) {
                            out.push_back(launch);
                            launch.tile_begin = static_cast<std::int32_t>(expert_of.size());
                            launch.tiles      = 0;
                        }
                        expert_of.push_back(static_cast<std::int32_t>(e));
                        row_of.push_back(static_cast<std::int32_t>(plan.first[e] + row));
                        rows_of.push_back(
                            static_cast<std::int32_t>(std::min(tile, plan.rows[e] - row)));
                        ++launch.tiles;
                    }
                }
                if (launch.tiles) { out.push_back(launch); }
            }
        };
        std::vector<LanePlan> plans(count);
        for (std::size_t d = 0; d < count; ++d) {
            const auto& lane = layout.lanes[d];
            auto& plan       = plans[d];
            auto& scratch    = *em_scratch[d];
            if (!lane.rows && d != owner) { continue; }
            used_device[d] = 1;
            plan.half      = scratch.staging.bytes / 2 / 256 * 256;
            std::vector<std::uint64_t> upload_bytes;
            for (std::size_t k = lane.resident; k < lane.experts.size(); ++k) {
                upload_bytes.push_back(held[lane.experts[k]].bytes);
            }
            const auto batches = batch_expert_uploads(upload_bytes, plan.half);
            plan.batches       = batches.count;
            plan.boundary.reserve(std::size_t(plan.batches) + 2);
            plan.boundary.push_back(0);
            auto* staging      = static_cast<std::byte*>(scratch.staging.p);
            for (std::size_t k = 0; k < lane.experts.size(); ++k) {
                const auto index = lane.experts[k];
                auto& item       = held[index];
                plan.item.push_back(index);
                plan.first.push_back(layout.expert_row[index] - lane.first_row);
                plan.rows.push_back(item.rows);
                if (k < lane.resident) {
                    plan.offset.push_back(0);
                    plan.weights.push_back(item.lease->weights);
                } else {
                    const auto upload = k - lane.resident;
                    const auto batch  = batches.batch[upload];
                    if (!upload || batches.batch[upload - 1] != batch) {
                        plan.boundary.push_back(k);
                    }
                    plan.offset.push_back(batches.offset[upload]);
                    plan.weights.push_back(item.holder->weights_at(
                        layer, item.id,
                        staging + (batch % 2) * plan.half + batches.offset[upload]));
                }
                const auto& w   = plan.weights.back();
                const bool fits = grouped_kernel && tile_ok &&
                                  prefill_grouped_supported(w[0], w[1], w[2]);
                plan.grouped.push_back(fits ? 1 : 0);
                plan.any_grouped = plan.any_grouped || fits;
                plan.any_exact   = plan.any_exact || !fits;
                plan.gate.push_back(w[0].qdata);
                plan.up.push_back(w[1].qdata);
                plan.down.push_back(w[2].qdata);
            }
            plan.boundary.push_back(plan.item.size());
            plan.row_column.assign(layout.column.begin() + lane.first_row,
                                   layout.column.begin() + lane.first_row + lane.rows);
            for (int phase = -1; phase < static_cast<int>(plan.batches); ++phase) {
                std::vector<std::uint32_t> members;
                for (auto e = plan.boundary[phase + 1]; e < plan.boundary[phase + 2]; ++e) {
                    if (plan.grouped[e]) {
                        members.push_back(static_cast<std::uint32_t>(e));
                    }
                }
                add_tiles(plan, plan.tile_expert, plan.tile_row, plan.tile_rows, plan.launches,
                          phase, members);
            }
        }
        // Shared expert on the owner (grouped kernel when served, else the exact block).
        auto& owner_plan          = plans[owner];
        const bool shared_grouped = grouped_kernel && tile_ok && em.shared_grouped &&
                                    prefill_grouped_supported(shared[0], shared[1], shared[2]);
        if (shared_grouped) {
            const auto e = static_cast<std::uint32_t>(owner_plan.weights.size());
            owner_plan.weights.push_back(shared);
            owner_plan.first.push_back(0);
            owner_plan.rows.push_back(columns);
            owner_plan.gate.push_back(shared[0].qdata);
            owner_plan.up.push_back(shared[1].qdata);
            owner_plan.down.push_back(shared[2].qdata);
            const std::array<std::uint32_t, 1> members{e};
            add_tiles(owner_plan, owner_plan.shared_expert, owner_plan.shared_row,
                      owner_plan.shared_rows, owner_plan.shared_launches, -1, members);
            owner_plan.shared_column.resize(columns);
            for (std::uint32_t column = 0; column < columns; ++column) {
                owner_plan.shared_column[column] = static_cast<std::int32_t>(column);
            }
        } else {
            owner_plan.any_exact = true;
        }

        // ---- packed plan upload ----------------------------------------------------------
        for (std::size_t d = 0; d < count; ++d) {
            if (!used_device[d]) { continue; }
            auto& plan        = plans[d];
            auto& scratch     = *em_scratch[d];
            auto* host        = static_cast<std::byte*>(scratch.plan_host->data());
            auto* device_base = static_cast<std::byte*>(scratch.plan.p);
            std::size_t used  = 0;
            const auto put    = [&](const void* data, std::size_t bytes) -> const void* {
                used = (used + 255) / 256 * 256;
                if (used + bytes > scratch.plan.bytes || used + bytes > scratch.plan_host->size()) {
                    throw std::logic_error("DeepSeek expert-major prefill: plan exceeds scratch");
                }
                if (bytes) { std::memcpy(host + used, data, bytes); }
                const void* target = device_base + used;
                used += bytes;
                return target;
            };
            const auto ints = [&](const std::vector<std::int32_t>& values) {
                return static_cast<const std::int32_t*>(
                    put(values.data(), values.size() * sizeof(std::int32_t)));
            };
            const auto pointers = [&](const std::vector<const void*>& values) {
                return static_cast<const void* const*>(
                    put(values.data(), values.size() * sizeof(void*)));
            };
            plan.d_tile_expert   = ints(plan.tile_expert);
            plan.d_tile_row      = ints(plan.tile_row);
            plan.d_tile_rows     = ints(plan.tile_rows);
            plan.d_row_column    = ints(plan.row_column);
            plan.d_shared_expert = ints(plan.shared_expert);
            plan.d_shared_row    = ints(plan.shared_row);
            plan.d_shared_rows   = ints(plan.shared_rows);
            plan.d_shared_column = ints(plan.shared_column);
            if (d == owner) { plan.d_slots = ints(layout.slot); }
            plan.d_gate   = pointers(plan.gate);
            plan.d_up     = pointers(plan.up);
            plan.d_down   = pointers(plan.down);
            auto& segment = *segments[d];
            const DeviceGuard guard(segment.device.device);
            if (em.profile) { CUDA_CHECK(cudaEventRecord(scratch.timing[0], segment.stream())); }
            CUDA_CHECK(cudaMemcpyAsync(scratch.plan.p, host, used, cudaMemcpyHostToDevice,
                                       segment.stream()));
        }

        // ---- CPU lane --------------------------------------------------------------------
        const auto& cpu_lane = layout.lanes[count];
        std::vector<double> cpu_seconds(cpu_lane.experts.size(), 0.0);
        std::optional<CpuLaneJoin> cpu_join;
        float* cpu_output = nullptr;
        if (cpu_lane.rows) {
            const auto input_bytes = std::size_t(columns) * hidden * 2;
            if (!em_host_input || em_host_input->size() < input_bytes) {
                em_host_input = std::make_unique<PinnedHostBuffer>(input_bytes);
            }
            const auto output_bytes = std::size_t(cpu_lane.rows) * row_bytes;
            if (!em_host_output || em_host_output->size() < output_bytes) {
                em_host_output = std::make_unique<PinnedHostBuffer>(output_bytes);
            }
            CUDA_CHECK(cudaMemcpyAsync(em_host_input->data(), work.input.p, input_bytes,
                                       cudaMemcpyDeviceToHost, local.stream()));
            CUDA_CHECK(cudaStreamSynchronize(local.stream()));
            const auto* host_input = static_cast<const std::uint16_t*>(em_host_input->data());
            em_packed.resize(std::size_t(cpu_lane.rows) * hidden);
            for (std::uint32_t row = 0; row < cpu_lane.rows; ++row) {
                std::copy_n(host_input +
                                std::size_t(layout.column[cpu_lane.first_row + row]) * hidden,
                            hidden, em_packed.data() + std::size_t(row) * hidden);
            }
            cpu_output   = static_cast<float*>(em_host_output->data());
            auto& thread = local.cpu_lane();
            thread.start([&, cpu_output] {
                for (std::size_t n = 0; n < cpu_lane.experts.size(); ++n) {
                    const auto index    = cpu_lane.experts[n];
                    const auto& item    = held[index];
                    const auto row      = layout.expert_row[index] - cpu_lane.first_row;
                    const auto elements = std::size_t(item.rows) * hidden;
                    const auto begin    = std::chrono::steady_clock::now();
                    cpu::canonical_expert_avx2(
                        item.host[0], item.host[1], item.host[2],
                        std::span<const std::uint16_t>(em_packed).subspan(
                            std::size_t(row) * hidden, elements),
                        std::span<float>(cpu_output + std::size_t(row) * hidden, elements),
                        item.rows, c.swiglu_limit, local.options.cpu_miss.workers,
                        local.options.cpu_miss.fast_blocks);
                    cpu_seconds[n] = std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - begin)
                                         .count();
                }
            });
            cpu_join.emplace(thread);
        }

        // ---- GPU lanes -------------------------------------------------------------------
        const auto launch_grouped = [&](LanePlan& plan, const Launch& launch, const void* xq,
                                        void* mid, float* out, bool shared_tiles,
                                        cudaStream_t stream) {
            PrefillGroupedLaunch grouped;
            grouped.tile_expert = shared_tiles ? plan.d_shared_expert : plan.d_tile_expert;
            grouped.tile_row    = shared_tiles ? plan.d_shared_row : plan.d_tile_row;
            grouped.tile_rows   = shared_tiles ? plan.d_shared_rows : plan.d_tile_rows;
            grouped.row_column  = shared_tiles ? plan.d_shared_column : plan.d_row_column;
            grouped.gate        = plan.d_gate;
            grouped.up          = plan.d_up;
            grouped.down        = plan.d_down;
            grouped.tile_begin  = launch.tile_begin;
            grouped.tiles       = launch.tiles;
            grouped.gate_format = launch.gate;
            grouped.down_format = launch.down;
            prefill_grouped_experts(grouped, xq, mid, out, int(hidden), width, c.swiglu_limit,
                                    em.tile_tokens, em.down_rows, stream);
        };
        auto* routed = static_cast<float*>(work.routed.p);
        // Prime remote weights independently of the input and resident kernels.
        // Each lane still submits batches in order and waits before reusing a half.
        const auto upload = [&](std::size_t d, std::uint32_t batch) {
            const auto& plan = plans[d];
            auto& scratch    = *em_scratch[d];
            auto* staging    = static_cast<std::byte*>(scratch.staging.p);
            if (!batch && em.profile) {
                CUDA_CHECK(cudaEventRecord(scratch.timing[2], scratch.copy));
            }
            const auto half = batch % 2;
            if (batch >= 2) {
                CUDA_CHECK(cudaStreamWaitEvent(scratch.copy, scratch.consumed[half], 0));
            }
            for (auto e = plan.boundary[batch + 1]; e < plan.boundary[batch + 2]; ++e) {
                const auto& item = held[plan.item[e]];
                CUDA_CHECK(cudaMemcpyAsync(staging + half * plan.half + plan.offset[e],
                                           item.host_bytes, item.bytes,
                                           cudaMemcpyHostToDevice, scratch.copy));
                ++em_stats.uploaded[d];
                em_stats.upload_bytes[d] += item.bytes;
            }
            CUDA_CHECK(cudaEventRecord(scratch.uploaded[half], scratch.copy));
        };
        // Remote inputs leave before the owner's own expert work is enqueued on its stream.
        for (std::size_t d = 0; d < count; ++d) {
            if (!used_device[d] || d == owner) { continue; }
            bulk(owner, d).transfer(work.input.p, em_scratch[d]->moe->input.p,
                                    std::size_t(columns) * hidden * 2, segments[owner]->stream(),
                                    segments[d]->stream());
            handoff_bytes += std::size_t(columns) * hidden * 2;
            if (options.toggles.prefill_early_upload && plans[d].batches) {
                const DeviceGuard guard(segments[d]->device.device);
                upload(d, 0);
            }
        }
        for (std::size_t d = 0; d < count; ++d) {
            if (!used_device[d]) { continue; }
            auto& plan       = plans[d];
            auto& scratch    = *em_scratch[d];
            auto& segment    = *segments[d];
            const auto& lane = layout.lanes[d];
            const DeviceGuard guard(segment.device.device);
            segment.device.bind_to_current_thread();
            const auto stream = segment.stream();
            const void* input = work.input.p;
            float* out        = routed + std::size_t(lane.first_row) * hidden;
            if (d != owner) {
                input = scratch.moe->input.p;
                out   = static_cast<float*>(scratch.moe->routed.p);
                em_stats.remote_rows += lane.rows;
            }
            if (plan.any_grouped || (d == owner && shared_grouped)) {
                prefill_quantize_input(input, int(hidden), int(columns), scratch.xq.p, stream);
            }
            std::optional<SegmentExecution::PromptTiles> tiles;
            if (plan.any_exact) {
                segment.workspace.reset();
                tiles = segment.prompt_tiles();
            }
            if (d == owner) {
                if (shared_grouped) {
                    for (const auto& launch : plan.shared_launches) {
                        launch_grouped(plan, launch, scratch.xq.p, scratch.mid.p,
                                       static_cast<float*>(work.result.p), true, stream);
                    }
                } else {
                    segment.prompt_shared(*tiles, work.input.p, work.result.p, columns, shared);
                }
            }
            const auto run_exact = [&](std::size_t e) {
                const auto& w = plan.weights[e];
                const ExpertBlock block(w[0], w[1], w[2], c.swiglu_limit,
                                        segment.options.fast_experts);
                const auto tile_columns = SegmentExecution::prompt_tile;
                for (std::uint32_t begin = 0; begin < plan.rows[e]; begin += tile_columns) {
                    const auto n = std::min(tile_columns, plan.rows[e] - begin);
                    prefill_gather_columns(input, hidden * 2, tiles->input.data, hidden * 2,
                                           hidden * 2, plan.d_row_column + plan.first[e] + begin,
                                           int(n), stream);
                    auto batch       = tiles->input.slice(1, 0, int(n));
                    auto gates       = tiles->gate_up.slice(1, 0, int(n));
                    auto activations = tiles->activation.slice(1, 0, int(n));
                    Tensor result(out + std::size_t(plan.first[e] + begin) * hidden, DType::FP32,
                                  {int(hidden), int(n)});
                    block.execute(batch, gates, activations, result, stream,
                                  segment.options.gemv_v2_mode);
                }
            };
            const auto run_phase = [&](int phase) {
                for (const auto& launch : plan.launches) {
                    if (launch.phase == phase) {
                        launch_grouped(plan, launch, scratch.xq.p, scratch.mid.p, out, false,
                                       stream);
                    }
                }
                for (auto e = plan.boundary[phase + 1]; e < plan.boundary[phase + 2]; ++e) {
                    if (!plan.grouped[e]) { run_exact(e); }
                }
            };
            for (std::size_t e = 0; e < plan.item.size(); ++e) {
                ++(plan.grouped[e] ? em_stats.grouped[d] : em_stats.exact[d]);
                if (e < lane.resident) {
                    ++(held[plan.item[e]].vram == int(owner) ? em_stats.vram
                                                             : em_stats.remote_vram);
                }
            }
            run_phase(-1);
            if (plan.batches) {
                if (d == owner || !options.toggles.prefill_early_upload) { upload(d, 0); }
                for (std::uint32_t batch = 0; batch < plan.batches; ++batch) {
                    if (batch + 1 < plan.batches) { upload(d, batch + 1); }
                    CUDA_CHECK(cudaStreamWaitEvent(stream, scratch.uploaded[batch % 2], 0));
                    run_phase(static_cast<int>(batch));
                    CUDA_CHECK(cudaEventRecord(scratch.consumed[batch % 2], stream));
                }
                if (em.profile) { CUDA_CHECK(cudaEventRecord(scratch.timing[3], scratch.copy)); }
            }
            if (em.profile) { CUDA_CHECK(cudaEventRecord(scratch.timing[1], stream)); }
            if (d != owner && lane.rows) {
                bulk(d, owner).transfer(scratch.moe->routed.p,
                                        routed + std::size_t(lane.first_row) * hidden,
                                        std::size_t(lane.rows) * row_bytes, stream,
                                        segments[owner]->stream());
                handoff_bytes += std::size_t(lane.rows) * row_bytes;
            }
            segment.device.flush(); // WDDM: submit now, the host may wait on the CPU lane next
        }

        // ---- CPU rows, combine -----------------------------------------------------------
        local.device.bind_to_current_thread();
        if (cpu_join) {
            const auto waited = std::chrono::steady_clock::now();
            cpu_join->wait();
            em_stats.cpu_wait_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - waited).count();
            for (const auto value : cpu_seconds) { em_stats.cpu_seconds += value; }
            CUDA_CHECK(cudaMemcpyAsync(routed + std::size_t(cpu_lane.first_row) * hidden,
                                       cpu_output, std::size_t(cpu_lane.rows) * row_bytes,
                                       cudaMemcpyHostToDevice, local.stream()));
            em_stats.cpu += cpu_lane.experts.size();
            em_stats.cpu_rows += cpu_lane.rows;
        }
        prefill_routed_combine(static_cast<float*>(work.result.p), routed,
                               static_cast<const float*>(work.weights.p), owner_plan.d_slots,
                               int(hidden), int(columns), int(top_k), local.stream());
        const auto synced = std::chrono::steady_clock::now();
        settle.run();
        em_stats.sync_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - synced).count();
        if (em.profile) {
            for (std::size_t d = 0; d < count; ++d) {
                if (!used_device[d]) { continue; }
                const DeviceGuard guard(segments[d]->device.device);
                auto& scratch = *em_scratch[d];
                float ms      = 0;
                CUDA_CHECK(cudaEventElapsedTime(&ms, scratch.timing[0], scratch.timing[1]));
                em_stats.gpu_ms[d] += ms;
                if (plans[d].batches) {
                    CUDA_CHECK(cudaEventElapsedTime(&ms, scratch.timing[2], scratch.timing[3]));
                    em_stats.upload_ms[d] += ms;
                }
            }
        }
        ++em_stats.layers;
        em_stats.experts += held.size();
        em_stats.rows += layout.rows;
        em_stats.moe_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        local.device.bind_to_current_thread();
    }
    // ---- end expert-major prefill MoE ---------------------------------------------------------

    std::vector<float> prefill(std::span<const std::int32_t> tokens,
                               std::vector<std::vector<float>>* all_logits,
                               std::uint32_t layer_limit) {
        poisoned           = true;
        const auto phase = all_logits ? SegmentExecution::PromptExecutionPhase::DecodeVerification
                                      : SegmentExecution::PromptExecutionPhase::Prefill;
        std::size_t worker = segments.size() - 1;
        if (options.prefill_moe_device >= 0) {
            const auto found =
                std::find_if(segments.begin(), segments.end(), [&](const auto& segment) {
                    return segment->device.device == options.prefill_moe_device;
                });
            if (found == segments.end()) {
                throw std::invalid_argument("DeepSeek prefill: MoE device must own a segment");
            }
            worker = std::size_t(found - segments.begin());
        }
        std::vector<std::unique_ptr<SegmentExecution::PromptFrame>> frames;
        auto result = guard_finite([&] {
            for (std::size_t index = 0; index < segments.size(); ++index) {
                auto& segment = *segments[index];
                // Even a segment past the limit advances Engram history and imports
                // new compressed keys and latents for all future columns.
                frames.push_back(segment.prepare_prompt(tokens, phase));
                if (index) {
                    transfer(index - 1, index, frames[index - 1]->columns.p,
                             frames[index]->columns.p, frames[index]->columns.bytes,
                             HandoffKind::boundary);
                    import_sources(index, next, next + static_cast<std::uint32_t>(tokens.size()));
                }
                const bool expert_major = em_chunk && !all_logits;
                segment.run_prompt(*frames[index], tokens,
                                   local_profile_prefill || index == worker ||
                                       local_prefill_chunk || expert_major,
                                   phase, expert_major ? em_scratch[index]->moe.get() : nullptr,
                                   layer_limit,
                                   [&](std::uint32_t layer, SegmentExecution::PromptMoe& moe) {
                                       if (expert_major) {
                                           prompt_moe_expert_major(index, layer, moe);
                                           return;
                                       }
                                       prompt_moe(index, worker, layer, moe, all_logits != nullptr);
                                   });
                segment.check_finite();
            }
            if (layer_limit < c.num_hidden_layers) { return std::vector<float>{}; }
            auto& last = *segments.back();
            last.device.bind_to_current_thread();
            last.prompt_column(*frames.back(), static_cast<std::uint32_t>(tokens.size() - 1),
                               false);
            return all_logits ? last.prompt_logits(*frames.back(), *all_logits) : last.logits();
        });
        for (auto& segment : segments) { segment->collect_profile(); }
        if (options.dspark_taps) {
            for (auto& segment : segments) { segment->flush_dspark_taps(); }
        }
        next += static_cast<std::uint32_t>(tokens.size());
        poisoned = false;
        return result;
    }

    // ---- WP3: device finite guard error mapping and per-step attribution ---------------------
    // Runs `function`; if it fails while a device finite guard is armed, a non-finite residual
    // recorded before the failure is reported instead (the synchronous check would have stopped
    // there first). Segments are inspected in layer order.
    template <typename Function>
    auto guard_finite(Function&& function) {
        return detail::guard_finite(segments, std::forward<Function>(function));
    }

    struct StepSnapshot {
        std::vector<ProgramStats> counters;
        std::vector<ExpertCacheStats> caches;
        double handoff = 0;
    };

    StepSnapshot step_snapshot() const {
        StepSnapshot snapshot;
        snapshot.handoff = handoff_seconds;
        for (const auto& segment : segments) {
            snapshot.counters.push_back(segment->counters);
            snapshot.caches.push_back(segment->residency ? segment->residency->stats()
                                                         : ExpertCacheStats{});
        }
        return snapshot;
    }

    // One line per step plus one per segment (profile + event_profile or step_profile). traced_s
    // sums every scope: device-stream spans in event mode, host spans otherwise; CPU-lane compute
    // overlaps GPU scopes when the lane runs concurrently, so traced_s may exceed wall_s there.
    // gap_s = span_s minus that segment's scopes: launch/enqueue gaps and untimed kernels.
    void emit_step_profile(std::uint32_t position, double wall, const StepSnapshot& before) const {
        const auto after = step_snapshot();
        double traced    = after.handoff - before.handoff;
        std::vector<std::array<double, 4>> device_spans; // span, attention, shared, routed
        std::uint64_t syncs = 0, loads = 0;
        for (std::size_t index = 0; index < segments.size(); ++index) {
            const auto& now  = after.counters[index];
            const auto& then = before.counters[index];
            const auto& cache_now  = after.caches[index];
            const auto& cache_then = before.caches[index];
            const auto span      = now.span_seconds - then.span_seconds;
            const auto attention = now.attention_seconds - then.attention_seconds;
            const auto shared    = now.shared_expert_seconds - then.shared_expert_seconds;
            const auto gpu       = now.routed_compute_seconds - then.routed_compute_seconds;
            device_spans.push_back({span, attention, shared, gpu});
            const auto cpu       = now.cpu_miss_seconds - then.cpu_miss_seconds;
            const auto transfer  = now.cpu_transfer_seconds - then.cpu_transfer_seconds;
            const auto lane_wait = now.cpu_lane_wait_seconds - then.cpu_lane_wait_seconds;
            const auto upload    = cache_now.upload_seconds - cache_then.upload_seconds;
            const auto demotion  = cache_now.demotion_seconds - cache_then.demotion_seconds;
            const auto peer = cache_now.peer_device_read_seconds - cache_then.peer_device_read_seconds;
            const auto settle = cache_now.wait_seconds - cache_then.wait_seconds;
            const auto trace  = now.trace_seconds - then.trace_seconds;
            const auto scopes =
                attention + shared + gpu + cpu + transfer + upload + demotion + peer + trace;
            traced += scopes;
            syncs += now.host_syncs - then.host_syncs;
            loads += now.expert_loads - then.expert_loads;
            std::fprintf(stderr,
                         "deepseek_step_segment position=%u segment=%zu span_s=%.6f attention_s=%.6f "
                         "shared_s=%.6f gpu_experts_s=%.6f cpu_miss_s=%.6f cpu_transfer_s=%.6f "
                         "lane_wait_s=%.6f upload_s=%.6f demotion_s=%.6f peer_read_s=%.6f "
                         "settle_wait_s=%.6f finite_trace_s=%.6f gap_s=%.6f cpu_misses=%llu "
                         "expert_loads=%llu host_syncs=%llu lane_overlaps=%llu\n",
                         position, index, span, attention, shared, gpu, cpu, transfer, lane_wait,
                         upload, demotion, peer, settle, trace, span - scopes,
                         static_cast<unsigned long long>(now.cpu_misses - then.cpu_misses),
                         static_cast<unsigned long long>(now.expert_loads - then.expert_loads),
                         static_cast<unsigned long long>(now.host_syncs - then.host_syncs),
                         static_cast<unsigned long long>(now.cpu_lane_overlaps -
                                                         then.cpu_lane_overlaps));
        }
        emit_sync_profile(position, &device_spans, wall);
        std::fprintf(stderr,
                     "deepseek_step_profile position=%u wall_s=%.6f traced_s=%.6f untraced_s=%.6f "
                     "handoff_s=%.6f event_scopes=%d host_syncs=%llu expert_loads=%llu\n",
                     position, wall, traced, wall - traced, after.handoff - before.handoff,
                     options.toggles.event_profile ? 1 : 0, static_cast<unsigned long long>(syncs),
                     static_cast<unsigned long long>(loads));
        std::fflush(stderr);
    }
    // Host blocking per segment for the step (SegmentExecution::SyncProfile): for each site the
    // number of waits, how many really blocked, and the wall milliseconds the host spent in them;
    // plus host milliseconds reading Engram rows, enqueueing attention and inside the MoE (waits
    // included), and the step's layer mix (CPU layers, gated layers, CPU routes). Every 32 steps a
    // cumulative per-layer line follows: tokens with >= 1 CPU route / CPU routes per layer.
    // device_spans (event profile): per segment the step's span and attention / shared / routed
    // scopes; with them a deepseek_gpu_profile line splits the segment's device span into busy
    // (every timed kernel scope), gate (device waiting for the CPU lane) and unscoped (the device
    // idle between scopes: waiting for host launches) milliseconds. Kernel spans that include
    // launch gaps inside a scope (e.g. a launch-bound attention) still count as busy.
    bool event_profile_on() const noexcept {
        return options.profile && options.toggles.event_profile;
    }

    void emit_sync_profile(std::uint32_t position,
                           const std::vector<std::array<double, 4>>* device_spans = nullptr,
                           double wall = 0) const {
        static constexpr const char* names[] = {"route", "lane_join", "lane_deferred", "cpu_out",
                                                "engram", "finite", "logits", "device"};
        static_assert(std::size(names) == SegmentExecution::sync_site_count);
        for (std::size_t index = 0; index < segments.size(); ++index) {
            const auto& profile = segments[index]->sync_profile;
            // Engram rows / hot hits / distinct 4 KiB pages of missed rows during the step.
            const auto engram_now  = segments[index]->engram_workspace.counters();
            const auto engram_then = profile.engram_started ? profile.engram_before : engram_now;
            std::string line;
            char item[160];
            double blocked_ms = 0;
            for (std::size_t site = 0; site < SegmentExecution::sync_site_count; ++site) {
                std::snprintf(item, sizeof(item), " %s=%llu/%llu/%.3f", names[site],
                              static_cast<unsigned long long>(profile.calls[site]),
                              static_cast<unsigned long long>(profile.blocked[site]),
                              profile.seconds[site] * 1e3);
                line += item;
                blocked_ms += profile.seconds[site] * 1e3;
            }
            std::fprintf(stderr,
                         "deepseek_sync_profile position=%u segment=%zu sites(calls/blocked/ms):%s "
                         "wait_ms=%.3f engram_read_ms=%.3f attention_enqueue_ms=%.3f ffn_ms=%.3f "
                         "layers=%llu cpu_layers=%llu gated_layers=%llu cpu_routes=%llu "
                         "sync_lean=%d engram_wait_ms=%.3f engram_rows=%llu engram_hits=%llu "
                         "engram_pages=%llu engram_direct=%d engram_wait_first_ms=%.3f "
                         "engram_wait_rest_ms=%.3f engram_slack_ms=%.3f engram_spec=%d\n",
                         position, index, line.c_str(), blocked_ms,
                         profile.engram_read_seconds * 1e3, profile.attention_enqueue_seconds * 1e3,
                         profile.ffn_seconds * 1e3, static_cast<unsigned long long>(profile.layers),
                         static_cast<unsigned long long>(profile.cpu_layers),
                         static_cast<unsigned long long>(profile.gated_layers),
                         static_cast<unsigned long long>(profile.cpu_routes),
                         options.toggles.sync_lean ? 1 : 0, profile.engram_wait_seconds * 1e3,
                         static_cast<unsigned long long>(engram_now.rows - engram_then.rows),
                         static_cast<unsigned long long>(engram_now.cache_hits -
                                                         engram_then.cache_hits),
                         static_cast<unsigned long long>(engram_now.blocks - engram_then.blocks),
                         segments[index]->engram_rows.direct() ? 1 : 0,
                         profile.engram_wait_first_seconds * 1e3,
                         profile.engram_wait_rest_seconds * 1e3,
                         profile.engram_slack_seconds * 1e3, segments[index]->engram_spec.last);
            if (device_spans && index < device_spans->size() && event_profile_on()) {
                const auto& spans = (*device_spans)[index];
                const double busy = spans[1] + spans[2] + spans[3] + profile.gpu_pre_seconds +
                                    profile.gpu_route_seconds + profile.gpu_combine_seconds;
                const double gate = profile.gpu_gate_seconds;
                std::fprintf(stderr,
                             "deepseek_gpu_profile position=%u segment=%zu wall_ms=%.3f "
                             "span_ms=%.3f busy_ms=%.3f gate_ms=%.3f unscoped_ms=%.3f "
                             "idle_ms=%.3f attention_ms=%.3f shared_ms=%.3f routed_ms=%.3f "
                             "pre_ms=%.3f route_ms=%.3f combine_ms=%.3f\n",
                             position, index, wall * 1e3, spans[0] * 1e3, busy * 1e3, gate * 1e3,
                             (spans[0] - busy - gate) * 1e3, (spans[0] - busy) * 1e3,
                             spans[1] * 1e3, spans[2] * 1e3, spans[3] * 1e3,
                             profile.gpu_pre_seconds * 1e3, profile.gpu_route_seconds * 1e3,
                             profile.gpu_combine_seconds * 1e3);
            }
            const auto& segment = *segments[index];
            if (!segment.vram.decode_logged) {
                // deepseek_vram_ledger phase=decode: free VRAM at the first profiled decode step
                // (after the first prefill released its chunk buffers).
                segment.vram.decode_logged = true;
                std::fprintf(stderr,
                             "deepseek_vram_ledger phase=decode position=%u segment=%zu device=%d "
                             "free_mib=%.1f\n",
                             position, index, segment.device.device,
                             double(segment.device.free_bytes()) / 1048576.0);
            }
            if (profile.split_routes || segment.options.cpu_miss.host_split_upload) {
                std::fprintf(stderr, "deepseek_split_upload position=%u segment=%zu routes=%llu\n",
                             position, index,
                             static_cast<unsigned long long>(profile.split_routes));
            }
            if (options.toggles.lane_prefetch) {
                const auto& step  = segment.prefetch_step;
                auto total        = segment.prefetch_total;
                total.add(step);
                const auto ratio = [](std::uint64_t part, std::uint64_t whole) {
                    return whole ? double(part) / double(whole) : 0.0;
                };
                std::fprintf(
                    stderr,
                    "deepseek_lane_prefetch position=%u segment=%zu step(pred=%llu hit=%llu "
                    "read=%llu read_hit=%llu cpu_routes=%llu cpu_prefetched=%llu mb=%.2f "
                    "lane_ms=%.3f stopped=%llu rounds=%llu wait_ms=%.3f) "
                    "total(hit_rate=%.4f read_precision=%.4f cpu_coverage=%.4f mb_per_round=%.2f "
                    "lane_ms_per_round=%.3f stopped=%llu rounds=%llu)\n",
                    position, index, static_cast<unsigned long long>(step.predictions),
                    static_cast<unsigned long long>(step.prediction_hits),
                    static_cast<unsigned long long>(step.prefetched),
                    static_cast<unsigned long long>(step.prefetch_hits),
                    static_cast<unsigned long long>(step.cpu_routes),
                    static_cast<unsigned long long>(step.cpu_routes_prefetched),
                    double(step.bytes) / 1e6, step.lane_seconds * 1e3,
                    static_cast<unsigned long long>(step.stopped),
                    static_cast<unsigned long long>(step.rounds), step.wait_seconds * 1e3,
                    ratio(total.prediction_hits, total.predictions),
                    ratio(total.prefetch_hits, total.prefetched),
                    ratio(total.cpu_routes_prefetched, total.cpu_routes),
                    total.rounds ? double(total.bytes) / 1e6 / double(total.rounds) : 0.0,
                    total.rounds ? total.lane_seconds * 1e3 / double(total.rounds) : 0.0,
                    static_cast<unsigned long long>(total.stopped),
                    static_cast<unsigned long long>(total.rounds));
            }
        }
        if (steps % 32 != 0) { return; }
        for (std::size_t index = 0; index < segments.size(); ++index) {
            const auto& segment = *segments[index];
            if (segment.layer_tokens.empty()) { continue; }
            std::string line;
            char item[96];
            std::uint64_t tokens = 0, all_vram = 0;
            for (auto layer = segment.ownership.begin; layer < segment.ownership.end; ++layer) {
                std::snprintf(item, sizeof(item), " L%u=%llu/%llu/%llu", layer,
                              static_cast<unsigned long long>(segment.layer_tokens[layer]),
                              static_cast<unsigned long long>(segment.layer_cpu_tokens[layer]),
                              static_cast<unsigned long long>(segment.layer_cpu_routes[layer]));
                line += item;
                tokens += segment.layer_tokens[layer];
                all_vram += segment.layer_tokens[layer] - segment.layer_cpu_tokens[layer];
            }
            std::fprintf(stderr,
                         "deepseek_layer_host_profile segment=%zu steps=%llu "
                         "gpu_only_fraction=%.4f layers(tokens/cpu_tokens/cpu_routes):%s\n",
                         index, static_cast<unsigned long long>(steps),
                         tokens ? double(all_vram) / double(tokens) : 0.0, line.c_str());
        }
    }
    // ---- end WP3 --------------------------------------------------------------------------------

    void reset() {
        invalidate_rollback_states();
        poisoned = true; // a segment that throws leaves the others already reset
        for (auto& segment : segments) { segment->reset(); }
        next     = 0;
        poisoned = false;
    }

    // ---- decode-shaped verification (ProgramToggles::verify_lean) ------------------------------
    // The owner's experts that only the worker holds in VRAM (decode borrowed routes): the packed
    // input rows go to the worker, each expert runs once on its rows there with the decode
    // kernels, and the packed outputs come back into the owner's routed rows. Enqueue only.
    void verify_remote_run(std::size_t owner, std::size_t worker, std::uint32_t layer,
                           std::span<const VerifyLeanPlan::Expert> experts, std::uint32_t rows,
                           const void* input, float* output) {
        if (experts.empty() || !rows) { return; }
        auto& source = *segments[owner];
        auto& target = *segments[worker];
        const auto first  = experts.front().first;
        const auto hidden = static_cast<int>(c.hidden_size);
        const auto width  = static_cast<int>(c.moe_intermediate_size);
        const DeviceGuard restore(target.device.device);
        target.device.bind_to_current_thread();
        target.workspace.reset();
        auto inputs  = target.workspace.alloc(DType::BF16, {hidden, static_cast<int>(rows)});
        auto outputs = target.workspace.alloc(DType::FP32, {hidden, static_cast<int>(rows)});
        auto gates   = target.workspace.alloc(DType::FP32,
                                              {2 * width, static_cast<int>(verification_max_columns)});
        auto activated = target.workspace.alloc(DType::BF16,
                                                {width, static_cast<int>(verification_max_columns)});
        transfer(owner, worker, input, inputs.data, std::size_t(rows) * hidden * 2,
                 HandoffKind::borrowed);
        for (const auto& job : experts) {
            if (job.first < first || job.first - first + job.rows > rows ||
                job.rows > verification_max_columns) {
                throw std::logic_error("DeepSeek verify lean: borrowed rows outside the batch");
            }
            const std::array<std::int32_t, 1> used{static_cast<std::int32_t>(job.id)};
            for (std::uint32_t row = 0; row < job.rows; ++row) {
                target.residency->touch(layer, used);
            }
            const auto block = target.expert(layer, job.id);
            auto rows_in  = inputs.slice(1, static_cast<int>(job.first - first), static_cast<int>(job.rows));
            auto rows_out = outputs.slice(1, static_cast<int>(job.first - first), static_cast<int>(job.rows));
            auto gate_up  = gates.slice(1, 0, static_cast<int>(job.rows));
            auto middle   = activated.slice(1, 0, static_cast<int>(job.rows));
            target.timed(source.counters.verify_remote_seconds, [&] {
                block.execute(rows_in, gate_up, middle, rows_out, target.stream(),
                              target.options.gemv_v2_mode, true);
            });
        }
        transfer(worker, owner, outputs.data, output, std::size_t(rows) * hidden * 4,
                 HandoffKind::borrowed);
        source.counters.borrowed_decode_hits += rows;
        target.device.flush();
    }

    // One decode-shaped verification pass of `tokens` (1..6 columns at positions next..):
    // per segment prepare_verify_lean + run_verify_lean (the lean step generalized to C
    // columns), the columns handed to the next segment in one copy, then the head of all
    // columns with one readback. The undo record (verification_undo.h) is kept by the caller.
    void verify_lean(std::span<const std::int32_t> tokens,
                     std::vector<std::vector<float>>& all_logits) {
        poisoned = true;
        const auto pass_started = std::chrono::steady_clock::now();
        const auto columns      = static_cast<std::uint32_t>(tokens.size());
        const bool lines =
            options.profile && (options.toggles.event_profile || options.toggles.step_profile);
        std::vector<ProgramStats> before;
        for (auto& segment : segments) {
            before.push_back(segment->counters);
            segment->sync_profile = {};
        }
        // Lean schedule for the pass (stream-ordered expert loads, device finite guard, sync-lean
        // lane gate); cleared on every exit.
        struct LeanScope {
            std::vector<std::unique_ptr<SegmentExecution>>& segments;
            explicit LeanScope(std::vector<std::unique_ptr<SegmentExecution>>& all) : segments(all) {
                for (auto& segment : segments) {
                    segment->lean_step = true;
                    // PROFILE_ATTENTION_OPS: this pass's ops are booked as verify_<op>.
                    segment->attention_ops.set_prefix("verify_");
                }
            }
            ~LeanScope() {
                for (auto& segment : segments) {
                    segment->attention_ops.set_prefix({});
                    segment->lean_step       = false;
                    segment->engram_staged   = false;
                    segment->engram_column   = 0;
                    segment->logits_readback = false;
                    if (segment->verify_lean_buffers) {
                        segment->verify_lean_buffers->attention.metadata_view = nullptr;
                    }
                }
            }
        } lean_scope(segments);
        std::vector<double> segment_seconds(segments.size(), 0.0);
        guard_finite([&] {
            for (std::size_t index = 0; index < segments.size(); ++index) {
                auto& segment = *segments[index];
                const auto segment_started = std::chrono::steady_clock::now();
                if (segment.residency) { segment.residency->begin_round(); }
                if (segment.cpu_policy) {
                    segment.counters.observed_cpu_load =
                        sample_system_cpu_load(segment.cpu_load_meter);
                }
                segment.prepare_verify_lean(tokens);
                if (index) {
                    auto& sender = *segments[index - 1];
                    transfer(index - 1, index, sender.verify_lean_buffers->frame.columns.p,
                             segment.verify_lean_buffers->frame.columns.p,
                             std::size_t(segment.carry.bytes) * columns, HandoffKind::boundary);
                    {
                        // Submit the sender's tail now (WDDM batches launches).
                        const DeviceGuard guard(sender.device.device);
                        sender.device.flush();
                    }
                    import_sources(index, next, next + columns);
                }
                segment.run_verify_lean(tokens);
                segment_seconds[index] = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - segment_started).count();
            }
            auto& last = *segments.back();
            last.enqueue_verify_logits();
            for (auto& segment : segments) { segment->check_finite(); }
            last.read_verify_logits(all_logits);
            for (auto& segment : segments) { segment->check_lane_gate(); }
            return 0;
        });
        for (auto& segment : segments) { segment->collect_profile(); }
        if (options.dspark_taps) {
            for (auto& segment : segments) { segment->flush_dspark_taps(); }
        }
        next += columns;
        const auto wall =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - pass_started).count();
        verify_wall_seconds += wall;
        for (std::size_t index = 0; index < segments.size(); ++index) {
            auto& counters = segments[index]->counters;
            ++counters.verify_passes;
            counters.verify_columns += columns;
            counters.verify_wall_seconds += segment_seconds[index];
        }
        if (lines) { emit_verify_profile(next, columns, wall, before, segment_seconds); }
        poisoned = false;
    }

    // One line per segment and pass (profile + event_profile or step_profile): the segment's
    // host span and its split (milliseconds), the union of routed experts summed over its layers
    // and the routed jobs; the sync profile of the pass follows; every 32 passes the cumulative
    // mean union per layer (all / CPU lane).
    void emit_verify_profile(std::uint32_t position, std::uint32_t columns, double wall,
                             const std::vector<ProgramStats>& before,
                             const std::vector<double>& segment_seconds) const {
        for (std::size_t index = 0; index < segments.size(); ++index) {
            const auto& now  = segments[index]->counters;
            const auto& then = before[index];
            const auto layers = now.verify_layers - then.verify_layers;
            const auto per_layer = [&](std::uint64_t value) {
                return layers ? double(value) / double(layers) : 0.0;
            };
            std::fprintf(stderr,
                         "deepseek_verify_lean position=%u columns=%u segment=%zu wall_ms=%.3f "
                         "segment_ms=%.3f attention_ms=%.3f shared_ms=%.3f gpu_experts_ms=%.3f "
                         "borrowed_ms=%.3f cpu_lane_ms=%.3f lane_wait_ms=%.3f route_wait_ms=%.3f "
                         "logits_wait_ms=%.3f union=%llu union_gpu=%llu union_borrowed=%llu "
                         "union_cpu=%llu jobs=%llu layers=%llu union_per_layer=%.2f "
                         "cpu_union_per_layer=%.2f\n",
                         position, columns, index, wall * 1e3, segment_seconds[index] * 1e3,
                         (now.verify_attention_seconds - then.verify_attention_seconds) * 1e3,
                         (now.verify_shared_seconds - then.verify_shared_seconds) * 1e3,
                         (now.verify_gpu_seconds - then.verify_gpu_seconds) * 1e3,
                         (now.verify_remote_seconds - then.verify_remote_seconds) * 1e3,
                         (now.verify_cpu_seconds - then.verify_cpu_seconds) * 1e3,
                         (now.verify_lane_wait_seconds - then.verify_lane_wait_seconds) * 1e3,
                         (now.verify_route_wait_seconds - then.verify_route_wait_seconds) * 1e3,
                         (now.verify_logits_seconds - then.verify_logits_seconds) * 1e3,
                         static_cast<unsigned long long>(now.verify_union - then.verify_union),
                         static_cast<unsigned long long>(now.verify_union_gpu - then.verify_union_gpu),
                         static_cast<unsigned long long>(now.verify_union_remote -
                                                         then.verify_union_remote),
                         static_cast<unsigned long long>(now.verify_union_cpu - then.verify_union_cpu),
                         static_cast<unsigned long long>(now.verify_jobs - then.verify_jobs),
                         static_cast<unsigned long long>(layers),
                         per_layer(now.verify_union - then.verify_union),
                         per_layer(now.verify_union_cpu - then.verify_union_cpu));
        }
        emit_sync_profile(position);
        const auto passes = segments.front()->counters.verify_passes;
        if (passes % 32 == 0) {
            for (std::size_t index = 0; index < segments.size(); ++index) {
                const auto& segment = *segments[index];
                if (segment.verify_layer_union.empty()) { continue; }
                std::string line;
                char item[64];
                for (auto layer = segment.ownership.begin; layer < segment.ownership.end; ++layer) {
                    std::snprintf(item, sizeof(item), " L%u=%.2f/%.2f", layer,
                                  double(segment.verify_layer_union[layer]) / double(passes),
                                  double(segment.verify_layer_union_cpu[layer]) / double(passes));
                    line += item;
                }
                std::fprintf(stderr,
                             "deepseek_verify_union segment=%zu passes=%llu "
                             "mean_columns=%.3f layers(union/cpu):%s\n",
                             index, static_cast<unsigned long long>(passes),
                             double(segment.counters.verify_columns) / double(passes),
                             line.c_str());
            }
        }
        std::fflush(stderr);
    }
    // ---- end decode-shaped verification -------------------------------------------------------

    std::vector<float> step(std::int32_t id) {
        if (poisoned || next >= capacity || id < 0 || id >= static_cast<int>(c.vocab_size)) {
            throw std::invalid_argument(
                "DeepSeek Program: reset required, context full or invalid token");
        }
        poisoned = true;
        const auto step_started = std::chrono::steady_clock::now();
        reserve_kv_positions(next + 1);
        const bool step_lines =
            options.profile && (options.toggles.event_profile || options.toggles.step_profile);
        const auto before = step_lines ? step_snapshot() : StepSnapshot{};
        for (auto& segment : segments) {
            segment->sync_profile = {};
            segment->prefetch_total.add(segment->prefetch_step);
            segment->prefetch_step = {};
        }
        // Lean decode (ProgramToggles::lean_decode) for this step only; cleared on every exit.
        const bool lean = options.toggles.lean_decode;
        struct LeanScope {
            std::vector<std::unique_ptr<SegmentExecution>>& segments;
            LeanScope(std::vector<std::unique_ptr<SegmentExecution>>& all, bool on) : segments(all) {
                for (auto& segment : segments) { segment->lean_step = on; }
            }
            ~LeanScope() {
                for (auto& segment : segments) {
                    segment->lean_step     = false;
                    segment->engram_staged = false;
                    segment->logits_readback = false;
                }
            }
        } lean_scope(segments, lean);
        EngramDirectReader::trace_mark(next, false);
        auto result = guard_finite([&] {
            for (std::size_t index = 0; index < segments.size(); ++index) {
                auto& segment = *segments[index];
                if (segment.residency) { segment.residency->begin_round(); }
                if (segment.cpu_policy) {
                    segment.counters.observed_cpu_load = sample_system_cpu_load(segment.cpu_load_meter);
                }
                segment.begin_token(id);
                segment.engram_direct_start(); // direct Engram reads start now (toggle)
                if (index) {
                    auto& sender = *segments[index - 1];
                    auto& attributed =
                        handoff_counters[static_cast<std::size_t>(HandoffKind::boundary)];
                    const bool event_scope = options.profile && options.toggles.event_profile;
                    if (options.profile && !event_scope) {
                        const DeviceGuard guard(sender.device.device);
                        sender.device.synchronize();
                    }
                    const auto started = std::chrono::steady_clock::now();
                    auto& channel      = *handoffs[index - 1];
                    const auto handoff = [&] {
                        channel.send(sender.carry.p, sender.carry.bytes, HandoffMode::Event, nullptr,
                                     sender.stream());
                        channel.record_sent(sender.stream());
                        channel.wait_sent(segment.stream());
                        channel.receive(segment.carry.p, segment.carry.bytes, HandoffMode::Event,
                                        nullptr, PinnedGateBound{}, nullptr, segment.stream());
                    };
                    if (event_scope) {
                        // Receiver-stream span, collected with the step's other scopes.
                        segment.scope_events.measure(&handoff_seconds, &attributed.seconds,
                                                     segment.stream(), handoff);
                    } else {
                        handoff();
                    }
                    if (lean) {
                        // Submit the sender's tail (last layer, residual download) now: under
                        // WDDM it may otherwise wait in the command buffer until the sender's
                        // next blocking call, while the receiver's stream waits for it.
                        const DeviceGuard guard(sender.device.device);
                        sender.device.flush();
                    }
                    handoff_bytes += sender.carry.bytes;
                    if (options.profile && !event_scope) {
                        segment.device.synchronize();
                        const auto seconds =
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                                .count();
                        handoff_seconds += seconds;
                        attributed.seconds += seconds;
                    }
                    attributed.bytes += sender.carry.bytes;
                    ++attributed.calls;
                    import_sources(index, next, next + 1);
                }
                segment.run_layers();
            }
            // The head is enqueued before the guards are read, so the device keeps working while the
            // host checks them; a non-finite residual is reported before non-finite logits.
            auto& last        = *segments.back();
            const auto output = last.enqueue_logits();
            if (lean) { last.enqueue_logits_readback(output); }
            for (auto& segment : segments) { segment->check_finite(); }
            auto logits = last.read_logits(output);
            engram_spec_step_end(logits); // speculative Engram reads not issued yet go out now
            // Sync-lean: every lane gate of the step is behind the logits; none may have timed out.
            for (auto& segment : segments) { segment->check_lane_gate(); }
            return logits;
        });
        for (auto& segment : segments) { segment->collect_profile(); }
        if (options.dspark_taps) {
            for (auto& segment : segments) { segment->flush_dspark_taps(); }
        }
        for (auto& segment : segments) { ++segment->next; }
        ++steps;
        const auto wall =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - step_started).count();
        step_wall_seconds += wall;
        for (auto& segment : segments) {
            ++segment->counters.steps;
            segment->counters.step_wall_seconds += wall;
        }
        if (step_lines) { emit_step_profile(next, wall, before); }
        ++next;
        poisoned = false;
        return result;
    }
};

Program::Program(const Model& model, DeviceContext& device, std::uint32_t context, Trace trace,
                 Audit audit, ProgramOptions options)
    : impl_{} {
    DeviceContext* pointer = &device;
    impl_ = std::make_unique<Impl>(model, std::span<DeviceContext* const>(&pointer, 1), context,
                                   std::move(trace), std::move(audit), std::move(options));
    cpu::set_canonical_cpu_default_batch_reuse(impl_->options.toggles.cpu_batch_reuse);
    ops::set_weighted_relu_scores_exact_integer(impl_->options.toggles.index_score_int);
    fast::set_hc_tail_parallel(impl_->options.toggles.hc_tail_parallel);
}

Program::Program(const Model& model, std::span<DeviceContext* const> devices, std::uint32_t context,
                 Trace trace, Audit audit, ProgramOptions options)
    : impl_(std::make_unique<Impl>(model, devices, context, std::move(trace), std::move(audit),
                                   std::move(options))) {
    cpu::set_canonical_cpu_default_batch_reuse(impl_->options.toggles.cpu_batch_reuse);
    ops::set_weighted_relu_scores_exact_integer(impl_->options.toggles.index_score_int);
    fast::set_hc_tail_parallel(impl_->options.toggles.hc_tail_parallel);
}

Program::~Program() = default;

void Program::reset() {
    impl_->discard_verify_undo();
    impl_->reset();
}

std::uint32_t Program::attention_profile() const noexcept {
    return (impl_->options.attention_fp32 ? 1U : 0U) |
           (impl_->options.attention_fp64_partitioned ? 2U : 0U);
}

void Program::set_attention_fp32(bool enabled) {
    impl_->options.toggles.validate_attention_batch_fp64(impl_->options.attention_prefill_batch,
                                                        impl_->options.attention_fp64_partitioned,
                                                        enabled);
    if (enabled && impl_->options.attention_fp64_partitioned) {
        throw std::invalid_argument("DeepSeek FP32 and partitioned FP64 attention are exclusive");
    }
    if (impl_->next || impl_->poisoned) {
        throw std::logic_error("DeepSeek precision change requires reset");
    }
    impl_->options.attention_fp32 = enabled;
    for (auto& segment : impl_->segments) { segment->options.attention_fp32 = enabled; }
}

void Program::set_attention_prefill_batch(bool enabled) {
    impl_->options.toggles.validate_attention_batch_fp64(enabled,
                                                        impl_->options.attention_fp64_partitioned,
                                                        impl_->options.attention_fp32);
    if (impl_->next || impl_->poisoned) {
        throw std::logic_error("DeepSeek prefill profile change requires reset");
    }
    impl_->options.attention_prefill_batch = enabled;
    for (auto& segment : impl_->segments) { segment->options.attention_prefill_batch = enabled; }
}

void Program::enable_dspark_taps(bool enabled) {
    if (impl_->poisoned || (enabled && impl_->c.num_hidden_layers < 40)) {
        throw std::logic_error("DeepSeek DSpark taps: settled program with layers 37..39 required");
    }
    if (impl_->options.dspark_taps == enabled) { return; }
    if (enabled) {
        const auto available = available_host_memory_bytes();
        auto reserve =
            (std::max<std::uint64_t>)(impl_->options.experts.host_reserve_bytes, 4ULL << 30);
        for (const auto& options : impl_->options.segment_experts) {
            reserve = std::max(reserve, options.host_reserve_bytes);
        }
        if (available < reserve || (8ULL << 20) > available - reserve) {
            throw ProgramStateCapacityError(
                "DeepSeek DSpark taps enable: host reserve would be consumed; available=" +
                std::to_string(available) + " requested=" + std::to_string(8ULL << 20) +
                " reserve=" + std::to_string(reserve));
        }
        impl_->options.host_runtime_bytes =
            prefill_memory_detail::add(impl_->options.host_runtime_bytes, 8ULL << 20);
    } else {
        impl_->options.host_runtime_bytes -= 8ULL << 20;
    }
    impl_->options.dspark_taps = enabled;
    impl_->invalidate_rollback_states();
    for (auto& segment : impl_->segments) {
        const DeviceGuard guard(segment->device.device);
        segment->options.dspark_taps = enabled;
        segment->dspark_taps.clear();
        segment->dspark_count = 0;
        if (!enabled) { segment->dspark_device = DeviceBuffer{}; }
    }
}

DSparkTargetTaps Program::dspark_taps() const {
    if (impl_->poisoned) { throw std::logic_error("DeepSeek DSpark taps: reset required"); }
    if (!impl_->options.dspark_taps) { return {}; }
    std::uint64_t bytes = 65536;
    for (const auto& segment : impl_->segments) {
        bytes += segment->dspark_taps.size() * sizeof(DSparkTap);
        for (const auto& tap : segment->dspark_taps) {
            for (const auto& mean : tap.means) { bytes += mean.size() * sizeof(float); }
        }
    }
    const auto available = available_host_memory_bytes();
    auto reserve = (std::max<std::uint64_t>)(impl_->options.experts.host_reserve_bytes, 4ULL << 30);
    for (const auto& options : impl_->options.segment_experts) {
        reserve = std::max(reserve, options.host_reserve_bytes);
    }
    if (available < reserve || bytes > available - reserve) {
        throw ProgramStateCapacityError(
            "DeepSeek DSpark taps snapshot: host reserve would be consumed; available=" +
            std::to_string(available) + " requested=" + std::to_string(bytes) +
            " reserve=" + std::to_string(reserve));
    }
    DSparkTargetTaps result;
    auto begin = impl_->next;
    for (const auto& segment : impl_->segments) {
        if (!segment->dspark_taps.empty()) {
            begin = (std::min)(begin, segment->dspark_taps.front().position);
        }
    }
    if (begin == impl_->next) { return result; }
    result.begin = begin;
    result.tokens = impl_->next - begin;
    result.values.resize(std::size_t(result.tokens) * 3 * impl_->c.hidden_size);
    for (const auto& segment : impl_->segments) {
        for (const auto& tap : segment->dspark_taps) {
            for (std::size_t layer = 0; layer < tap.means.size(); ++layer) {
                if (!tap.means[layer].empty()) {
                    const auto offset = (std::size_t(tap.position - begin) * 3 + layer) *
                                        impl_->c.hidden_size;
                    std::copy(tap.means[layer].begin(), tap.means[layer].end(),
                              result.values.begin() + offset);
                }
            }
        }
    }
    return result;
}

std::vector<float> Program::step(std::int32_t token) {
    ExpertResidency::set_route_phase(1);
    impl_->discard_verify_undo();
    return impl_->step(token);
}

std::uint32_t Program::generation_prefill_span(std::uint32_t chunk) const noexcept {
    const auto& em = impl_->options.toggles.prefill_em;
    if (!impl_->options.layer_walk_prefill || !impl_->expert_major_enabled(false) || em.cpu) {
        return chunk;
    }
    return (std::max)(chunk, em.span);
}

std::vector<float> Program::prefill(std::span<const std::int32_t> tokens) {
    ExpertResidency::set_route_phase(0);
    impl_->discard_verify_undo();
    return prefill_impl(tokens, nullptr);
}

std::vector<std::vector<float>> Program::verify_columns(std::span<const std::int32_t> tokens) {
    ExpertResidency::set_route_phase(1);
    if (tokens.empty() || tokens.size() > verification_max_columns || !impl_->next ||
        impl_->poisoned ||
        std::any_of(impl_->segments.begin(), impl_->segments.end(),
                    [](const auto& segment) { return bool(segment->audit); })) {
        throw std::invalid_argument(
            "DeepSeek verify: 1..6 columns after a settled prefix, without audit required");
    }
    if (impl_->segments.size() > 1 &&
        std::any_of(impl_->segments.begin(), impl_->segments.end(),
                    [](const auto& segment) { return !segment->residency; })) {
        throw std::logic_error(
            "DeepSeek verify: multi-device expert service must be planned at construction");
    }
    if (tokens.size() > impl_->capacity - impl_->next) {
        throw std::invalid_argument("DeepSeek verify: columns must fit the remaining context");
    }
    impl_->discard_verify_undo();
    const auto begin = impl_->next;
    const auto count = static_cast<std::uint32_t>(tokens.size());
    std::vector<std::vector<float>> result;
    try {
        // Drafts included: a rejected column's rows are written too, and truncating them
        // (retain_verified) never lends a slot again.
        impl_->reserve_kv_positions(begin + count);
        for (auto& segment : impl_->segments) {
            const DeviceGuard guard(segment->device.device);
            segment->begin_verify_undo(begin, count);
        }
        if (impl_->options.toggles.verify_lean) {
            // Decode-shaped pass (ProgramToggles::verify_lean); same undo record.
            impl_->verify_lean(tokens, result);
        } else {
            prefill_impl(tokens, &result);
        }
    } catch (...) {
        impl_->discard_verify_undo();
        throw;
    }
    bool complete = impl_->next == begin + count;
    for (auto& segment : impl_->segments) {
        segment->end_verify_undo(complete);
        complete = complete && segment->verify_undo.recorded && segment->next == begin + count;
    }
    if (!complete) {
        impl_->discard_verify_undo();
        throw std::logic_error("DeepSeek verify: incomplete verification undo record");
    }
    return result;
}

void Program::retain_verified(std::uint32_t keep) {
    if (impl_->poisoned || impl_->segments.empty()) {
        throw std::logic_error("DeepSeek verify: retain after a failed execution");
    }
    const auto& first = impl_->segments.front()->verify_undo;
    check_verification_retain(keep, first.count, first.recorded);
    const auto begin = first.begin, count = first.count;
    for (const auto& segment : impl_->segments) {
        const auto& undo = segment->verify_undo;
        if (!undo.recorded || undo.begin != begin || undo.count != count ||
            segment->next != begin + count) {
            throw std::logic_error("DeepSeek verify: segments disagree on the verification record");
        }
    }
    if (impl_->next != begin + count) {
        throw std::logic_error("DeepSeek verify: the program moved after verification");
    }
    if (keep == count) {
        impl_->discard_verify_undo();
        return;
    }
    impl_->poisoned = true;
    for (auto& segment : impl_->segments) {
        const DeviceGuard guard(segment->device.device);
        segment->retain_verified(keep);
    }
    impl_->next = begin + keep;
    impl_->invalidate_rollback_states(impl_->next);
    impl_->discard_verify_undo();
    impl_->poisoned = false;
}

std::vector<std::vector<float>> Program::verify_batch(std::span<const std::int32_t> drafts) {
    impl_->discard_verify_undo();
    if (drafts.empty() || drafts.size() > 5 || !impl_->next || impl_->poisoned ||
        std::any_of(impl_->segments.begin(), impl_->segments.end(),
                    [](const auto& segment) { return bool(segment->audit); })) {
        throw std::invalid_argument(
            "DeepSeek verify: 1..5 drafts after a settled prefix, without audit required");
    }
    if (impl_->segments.size() > 1 &&
        std::any_of(impl_->segments.begin(), impl_->segments.end(),
                    [](const auto& segment) { return !segment->residency; })) {
        throw std::logic_error(
            "DeepSeek verify: multi-device expert service must be planned at construction");
    }
    std::vector<std::vector<float>> result;
    prefill_impl(drafts, &result);
    return result;
}

std::vector<float> Program::prefill_impl(std::span<const std::int32_t> tokens,
                                        std::vector<std::vector<float>>* all_logits) {
    if (tokens.empty() || tokens.size() > impl_->capacity - impl_->next) {
        throw std::invalid_argument("DeepSeek Program: nonempty prompt must fit remaining context");
    }
    for (const auto token : tokens) {
        if (token < 0 || token >= static_cast<int>(impl_->c.vocab_size)) {
            throw std::invalid_argument("DeepSeek Program: invalid prompt token");
        }
    }
    if (impl_->poisoned) {
        throw std::logic_error("DeepSeek: reset required after failed execution");
    }
    if (impl_->options.layer_walk_prefill || all_logits) {
        std::size_t worker = impl_->segments.size() - 1;
        if (impl_->options.prefill_moe_device >= 0) {
            for (std::size_t index = 0; index < impl_->segments.size(); ++index) {
                if (impl_->segments[index]->device.device == impl_->options.prefill_moe_device) {
                    worker = index;
                }
            }
        }
        const auto& config = impl_->c;
        PrefillMemoryGeometry geometry{config.hidden_size,   config.hc_mult,
                                             config.top_k_experts, config.moe_intermediate_size,
                                             config.index_topk,    config.candidate_block_size,
                                             impl_->capacity};
        if (impl_->options.attention_prefill_batch &&
            (!all_logits || impl_->options.toggles.attention_batch_fp64) &&
            !impl_->segments.front()->audit) {
            geometry.attention_scratch_bytes_per_column = prefill_attention_scratch_bytes(
                config.head_dim, config.num_attention_heads, config.hc_mult,
                !all_logits && impl_->options.toggles.prefill_compressor_batched);
            if (!all_logits && impl_->options.toggles.prefill_attention_batched &&
                impl_->options.toggles.prefill_indexer_batched) {
                geometry.attention_scratch_bytes_per_column = prefill_memory_detail::add(
                    geometry.attention_scratch_bytes_per_column, sizeof(std::int32_t));
            }
            geometry.attention_tile_scratch_bytes = prefill_attention_tile_scratch_bytes(
                config.hidden_size, config.q_lora_rank, config.head_dim, config.num_attention_heads);
            if (!all_logits && impl_->segments.front()->prompt_tiled()) {
                // PREFILL_ATTENTION_TILED: query + output (BF16 [head_dim * heads]) per tile
                const auto query_output = std::uint64_t(config.head_dim) *
                                          config.num_attention_heads * 4;
                geometry.attention_scratch_bytes_per_column -= query_output;
                geometry.attention_tile_scratch_bytes = prefill_memory_detail::add(
                    geometry.attention_tile_scratch_bytes,
                    prefill_memory_detail::multiply(query_output, prefill_attention_tile_columns));
            }
        }
        if (all_logits) {
            const auto readout_bytes = prefill_memory_detail::add(
                prefill_memory_detail::multiply(config.hc_mult, sizeof(float)),
                prefill_memory_detail::add(
                    prefill_memory_detail::multiply(config.hidden_size, sizeof(std::uint16_t)),
                    prefill_memory_detail::multiply(config.vocab_size, sizeof(float))));
            geometry.attention_scratch_bytes_per_column = prefill_memory_detail::add(
                geometry.attention_scratch_bytes_per_column, readout_bytes);
        }
        const bool local_moe = all_logits != nullptr || impl_->options.toggles.prefill_local_moe;
        // Expert-major MoE (ProgramToggles::prefill_expert_major): owner-routed storage on every
        // segment plus its scratch (em_memory) in the plan; no borrowed shared weights.
        const bool expert_major = impl_->expert_major_enabled(all_logits != nullptr);
        const auto& toggles = impl_->options.toggles;
        const bool skip_distant = toggles.prefill_prompt_skip && expert_major &&
            !toggles.prefill_em.cpu && !toggles.expert_replace_alpha && !impl_->local_profile_prefill &&
            !impl_->options.dspark_taps &&
            std::none_of(impl_->segments.begin(), impl_->segments.end(), [](const auto& segment) {
                return segment->audit || segment->trace || segment->verify_undo.recording;
            });
        std::uint64_t shared_bytes = 0;
        for (std::size_t index = 0; index < impl_->segments.size(); ++index) {
            if (index == worker) { continue; }
            const auto range = impl_->segments[index]->ownership;
            for (auto layer = range.begin; layer < range.end; ++layer) {
                const auto prefix = "text/layers/" + std::to_string(layer) + "/moe/";
                shared_bytes      = std::max(
                    shared_bytes, prefill_borrowed_shared_bytes(
                                      {impl_->model.weight(prefix + "shared_gate").payload_bytes,
                                       impl_->model.weight(prefix + "shared_up").payload_bytes,
                                       impl_->model.weight(prefix + "shared_down").payload_bytes}));
            }
        }
        std::vector<float> result;
        for (std::size_t begin = 0; begin < tokens.size();) {
            std::vector<PrefillMemoryDevice> devices;
            for (std::size_t index = 0; index < impl_->segments.size(); ++index) {
                auto& segment = *impl_->segments[index];
                segment.device.bind_to_current_thread();
                segment.device.synchronize();
                const bool is_worker = index == worker;
                const bool needs_taps = impl_->options.dspark_taps &&
                                        segment.ownership.begin < 40 && segment.ownership.end > 37 &&
                                        !segment.dspark_device.bytes;
                const auto tap_bytes = needs_taps
                                           ? std::uint64_t(dspark_tap_history) * 3 *
                                                 config.hidden_size * 4
                                           : 0;
                const auto finite_bytes = !segment.trace && segment.options.check_layer_finite &&
                                                  segment.options.toggles.device_finite_check &&
                                                  !segment.finite_word.bytes
                                              ? 256ULL
                                              : 0;
                devices.push_back({segment.device.device, 1, is_worker, segment.device.free_bytes(),
                                   segment.workspace.capacity(),
                                   prefill_memory_detail::add(tap_bytes, finite_bytes),
                                   is_worker ? shared_bytes : 0});
                const auto& toggles = segment.options.toggles;
                if (geometry.attention_tile_scratch_bytes && toggles.prefill_attention_batched) {
                    bool projections = false, indexer = false, engram = false;
                    for (auto layer = segment.ownership.begin; layer < segment.ownership.end; ++layer) {
                        projections |= config.kv_source[layer] || config.index_source[layer];
                        indexer |= toggles.prefill_indexer_batched && config.index_source[layer];
                        engram |= config.engram.index(layer) >= 0;
                    }
                    auto& fixed = devices.back().unallocated_persistent_bytes;
                    const auto sizes = prefill_batched_bytes(config, impl_->capacity);
                    const auto counts_in_metadata = indexer && !all_logits ? sizes.counts : 0;
                    fixed = prefill_memory_detail::add(
                        fixed, sizes.total(projections, indexer) - counts_in_metadata);
                    if (engram && toggles.engram_direct && toggles.prefill_engram_batched) {
                        fixed = prefill_memory_detail::add(fixed, prefill_engram_growth(
                            tokens.size() - begin, segment.engram_host.size(),
                            config.engram.columns(), segment.engram_tile_rows.bytes,
                            segment.engram_tile_ids.bytes));
                    }
                }
                if (expert_major) {
                    const auto [fixed, per_column] = impl_->em_memory();
                    devices.back().unallocated_persistent_bytes = prefill_memory_detail::add(
                        devices.back().unallocated_persistent_bytes, fixed);
                    devices.back().extra_bytes_per_column = per_column;
                    devices.back().borrowed_shared_weights_bytes = 0;
                }
            }
            const auto remaining = static_cast<std::uint32_t>(tokens.size() - begin);
            auto plan            = plan_prefill_memory(
                geometry, devices, remaining,
                {impl_->options.prefill_headroom_bytes, impl_->options.prefill_scratch_bytes});
            impl_->local_prefill_chunk = false;
            if (expert_major) {
                plan = plan_prefill_memory(
                    geometry, devices, remaining,
                    {impl_->options.prefill_headroom_bytes, impl_->options.prefill_scratch_bytes,
                     true, impl_->options.toggles.prefill_balance && !impl_->options.toggles.prefill_em.cpu});
            } else if (local_moe) {
                auto local_devices = devices;
                for (auto& device : local_devices) { device.borrowed_shared_weights_bytes = 0; }
                const auto local = plan_prefill_memory(
                    geometry, local_devices, remaining,
                    {impl_->options.prefill_headroom_bytes, impl_->options.prefill_scratch_bytes,
                     true});
                if (local.chunk_columns >= plan.chunk_columns) {
                    plan                       = local;
                    impl_->local_prefill_chunk = true;
                }
            }
            if (impl_->options.profile) {
                for (const auto& memory : plan.devices) {
                    std::fprintf(stderr,
                                 "deepseek_prefill_plan begin=%zu remaining=%zu chunk=%u "
                                 "device=%d budget_bytes=%llu fixed_bytes=%llu "
                                 "bytes_per_column=%llu column_capacity=%llu local_moe=%d "
                                 "expert_major=%d\n",
                                 begin, tokens.size() - begin, plan.chunk_columns, memory.device,
                                 static_cast<unsigned long long>(memory.budget_bytes),
                                 static_cast<unsigned long long>(memory.fixed_bytes),
                                 static_cast<unsigned long long>(memory.bytes_per_column),
                                 static_cast<unsigned long long>(memory.column_capacity),
                                 impl_->local_prefill_chunk ? 1 : 0, expert_major ? 1 : 0);
                }
                std::fflush(stderr);
            }
            if (!plan.chunk_columns) {
                throw std::runtime_error("DeepSeek prefill: scratch budget cannot fit one column");
            }
            if (all_logits && plan.chunk_columns != tokens.size()) {
                throw ProgramStateCapacityError(
                    "DeepSeek verify: scratch budget cannot fit the whole batch");
            }
            // Per native chunk, so the experts above it still serve this chunk from VRAM.
            impl_->reserve_kv_positions(impl_->next + plan.chunk_columns);
            for (auto& segment : impl_->segments) {
                if (segment->residency) { segment->residency->begin_round(); }
            }
            std::vector<Impl::PromptTiming> chunk_counters;
            const bool report = impl_->options.toggles.prefill_em.profile || impl_->options.profile;
            const auto chunk_started = std::chrono::steady_clock::now();
            if (expert_major) {
                if (report) {
                    for (const auto& segment : impl_->segments) {
                        chunk_counters.push_back(Impl::prompt_timing(*segment));
                    }
                }
                impl_->em_begin(plan.chunk_columns);
                try {
                    // Never rely on future prefill calls: the caller may snapshot or
                    // branch immediately after the final column of this span.
                    const auto remaining = static_cast<std::uint32_t>(tokens.size() - begin - plan.chunk_columns);
                    const auto limit = skip_distant
                        ? prompt_layer_limit(config.compress_ratios, config.kv_source,
                                             config.engram.layers, config.sliding_window, remaining)
                        : config.num_hidden_layers;
                    result = impl_->prefill(tokens.subspan(begin, plan.chunk_columns), all_logits, limit);
                } catch (...) {
                    impl_->em_end();
                    throw;
                }
                impl_->em_end();
                if (report) {
                    impl_->em_report(begin, plan.chunk_columns,
                                     std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - chunk_started)
                                         .count(),
                                     chunk_counters);
                }
            } else {
                result = impl_->prefill(tokens.subspan(begin, plan.chunk_columns), all_logits,
                                        config.num_hidden_layers);
            }
            impl_->local_prefill_chunk = false;
            for (auto& segment : impl_->segments) {
                ++segment->counters.prefill_chunks;
                segment->counters.maximum_prefill_chunk = std::max<std::uint64_t>(
                    segment->counters.maximum_prefill_chunk, plan.chunk_columns);
            }
            begin += plan.chunk_columns;
        }
        return result;
    }
    std::vector<float> result;
    for (const auto token : tokens) { result = step(token); }
    return result;
}

ProgramRollbackState Program::save_rollback_state() const {
    if (impl_->poisoned || !impl_->next) {
        throw std::logic_error("DeepSeek rollback: a settled nonempty prefix is required");
    }
    using Saved = ProgramRollbackState::Impl;
    std::uint64_t estimate = sizeof(Saved) + 65536;
    for (const auto& segment : impl_->segments) {
        if (segment->poisoned || segment->next != impl_->next || segment->dspark_count) {
            throw std::logic_error("DeepSeek rollback: segment is not settled");
        }
        estimate += sizeof(Saved::Segment) + Saved::HostState::estimate(*segment) +
            segment->carry.bytes + segment->metadata.bytes +
            segment->layers.size() * sizeof(std::array<std::vector<std::byte>, 3>);
        for (const auto& layer : segment->layers) {
            estimate += layer.window.bytes + layer.tail_values.bytes + layer.tail_logits.bytes;
        }
    }
    Saved::require_host_memory(impl_->options, estimate);
    auto state = std::make_shared<Saved>();
    state->position = impl_->next;
    state->attention_fp32 = impl_->options.attention_fp32;
    state->gemv_v2_mode = impl_->options.gemv_v2_mode;
    state->attention_fp64_partitioned = impl_->options.attention_fp64_partitioned;
    state->dspark_taps = impl_->options.dspark_taps;
    state->payload_bytes = estimate;
    state->segments.reserve(impl_->segments.size());
    for (const auto& segment : impl_->segments) {
        const DeviceGuard guard(segment->device.device);
        segment->device.synchronize();
        auto& saved = state->segments.emplace_back();
        const auto download = [&](const DeviceBuffer& source, std::vector<std::byte>& target) {
            if (source.bytes) {
                CUDA_CHECK(cudaMemcpyAsync(target.data(), source.p, source.bytes,
                                           cudaMemcpyDeviceToHost, segment->stream()));
            }
        };
        saved.layers.resize(segment->layers.size());
        saved.host.history = segment->history;
        saved.host.hashes = segment->hashes;
        saved.host.route_prediction = segment->route_prediction;
        saved.host.dspark_taps = segment->dspark_taps;
        saved.host.has_previous = segment->has_previous;
        saved.carry.resize(segment->carry.bytes);
        saved.metadata.resize(segment->metadata.bytes);
        for (std::size_t layer = 0; layer < segment->layers.size(); ++layer) {
            const auto& source = segment->layers[layer];
            auto& target = saved.layers[layer];
            target[0].resize(source.window.bytes);
            target[1].resize(source.tail_values.bytes);
            target[2].resize(source.tail_logits.bytes);
        }
        try {
            download(segment->carry, saved.carry);
            download(segment->metadata, saved.metadata);
            for (std::size_t layer = 0; layer < segment->layers.size(); ++layer) {
                const auto& source = segment->layers[layer];
                auto& target = saved.layers[layer];
                download(source.window, target[0]);
                download(source.tail_values, target[1]);
                download(source.tail_logits, target[2]);
            }
            segment->device.synchronize();
        } catch (...) {
            (void)cudaStreamSynchronize(segment->stream());
            throw;
        }
    }
    std::erase_if(impl_->rollback_states, [](const auto& reference) { return reference.expired(); });
    impl_->rollback_states.push_back(state);
    return ProgramRollbackState(std::move(state));
}

ProgramState Program::save_state() const {
    if (impl_->poisoned || !impl_->next) {
        throw std::logic_error("DeepSeek snapshot: a settled nonempty prefix is required");
    }
    auto state             = std::make_shared<ProgramState::Impl>();
    state->model           = &impl_->model;
    state->capacity        = impl_->capacity;
    state->attention_fp32  = impl_->options.attention_fp32;
    state->attention_fp64_partitioned = impl_->options.attention_fp64_partitioned;
    state->dspark_taps     = impl_->options.dspark_taps;
    state->position        = impl_->next;
    std::uint64_t estimate = sizeof(ProgramState::Impl) + 65536;
    state->payload_bytes   = estimate;
    state->segments.reserve(impl_->segments.size());
    for (const auto& segment : impl_->segments) {
        const auto metadata_bytes =
            sizeof(ProgramState::Impl::Segment) + 65536 +
            segment->layers.size() * sizeof(std::array<std::vector<std::byte>, 5>) +
            segment->hashes.size() * sizeof(std::uint64_t) +
            segment->route_prediction.size() * sizeof(std::vector<std::int32_t>);
        estimate += metadata_bytes;
        state->payload_bytes += metadata_bytes;
        auto tap_bytes = segment->dspark_taps.size() * sizeof(DSparkTap);
        for (const auto& tap : segment->dspark_taps) {
            for (const auto& mean : tap.means) { tap_bytes += mean.size() * sizeof(float); }
        }
        estimate += tap_bytes;
        state->payload_bytes += tap_bytes;
        for (const auto& prediction : segment->route_prediction) {
            estimate += prediction.size() * sizeof(std::int32_t);
            state->payload_bytes += prediction.size() * sizeof(std::int32_t);
        }
        estimate += segment->carry.bytes + segment->metadata.bytes;
        for (std::uint32_t layer = 0; layer < segment->layers.size(); ++layer) {
            const auto& buffers = segment->layers[layer];
            const auto ratio    = impl_->c.compress_ratios[layer];
            const auto rows     = ratio ? impl_->next / ratio : 0;
            estimate +=
                buffers.window.bytes + buffers.tail_values.bytes + buffers.tail_logits.bytes;
            estimate += std::min<std::uint64_t>(buffers.latents.bytes,
                                                std::uint64_t(rows) * impl_->c.head_dim * 2);
            estimate += std::min<std::uint64_t>(buffers.keys.bytes,
                                                std::uint64_t(rows) * impl_->c.index_head_dim * 2);
        }
    }
    const auto available = available_host_memory_bytes();
    auto reserve = (std::max<std::uint64_t>)(impl_->options.experts.host_reserve_bytes, 4ULL << 30);
    for (const auto& options : impl_->options.segment_experts) {
        reserve = std::max(reserve, options.host_reserve_bytes);
    }
    if (available < reserve || estimate > available - reserve) {
        throw ProgramStateCapacityError(
            "DeepSeek snapshot: host reserve would be consumed; available=" +
            std::to_string(available) + " reserve=" + std::to_string(reserve) +
            " requested=" + std::to_string(estimate));
    }
    const auto download = [&](const DeviceBuffer& source, std::vector<std::byte>& target,
                              std::size_t bytes) {
        target.resize(bytes);
        if (bytes) {
            CUDA_CHECK(cudaMemcpy(target.data(), source.p, bytes, cudaMemcpyDeviceToHost));
        }
        state->payload_bytes += bytes;
    };
    for (const auto& segment : impl_->segments) {
        const DeviceGuard guard(segment->device.device);
        segment->device.synchronize();
        auto& saved = state->segments.emplace_back();
        saved.layers.reserve(segment->layers.size());
        download(segment->carry, saved.carry, segment->carry.bytes);
        download(segment->metadata, saved.metadata, segment->metadata.bytes);
        saved.history      = segment->history;
        saved.hashes       = segment->hashes;
        saved.predictions  = segment->route_prediction;
        saved.dspark_taps  = segment->dspark_taps;
        saved.has_previous = segment->has_previous;
        for (std::uint32_t layer = 0; layer < segment->layers.size(); ++layer) {
            const auto& buffers = segment->layers[layer];
            auto& output        = saved.layers.emplace_back();
            const auto ratio    = impl_->c.compress_ratios[layer];
            const auto rows     = ratio ? impl_->next / ratio : 0;
            download(buffers.window, output[0], buffers.window.bytes);
            download(buffers.latents, output[1],
                     std::min<std::uint64_t>(buffers.latents.bytes,
                                             std::uint64_t(rows) * impl_->c.head_dim * 2));
            download(buffers.keys, output[2],
                     std::min<std::uint64_t>(buffers.keys.bytes,
                                             std::uint64_t(rows) * impl_->c.index_head_dim * 2));
            download(buffers.tail_values, output[3], buffers.tail_values.bytes);
            download(buffers.tail_logits, output[4], buffers.tail_logits.bytes);
        }
    }
    return ProgramState(std::move(state));
}

void Program::restore_rollback_state(const ProgramRollbackState& state) {
    impl_->discard_verify_undo();
    using Saved = ProgramRollbackState::Impl;
    const auto* saved = state.impl_.get();
    if (!saved || !saved->valid || !saved->position || saved->position > impl_->next ||
        saved->attention_fp32 != impl_->options.attention_fp32 ||
        saved->gemv_v2_mode != impl_->options.gemv_v2_mode ||
        saved->attention_fp64_partitioned !=
            impl_->options.attention_fp64_partitioned ||
        saved->dspark_taps != impl_->options.dspark_taps ||
        saved->segments.size() != impl_->segments.size() ||
        std::none_of(impl_->rollback_states.begin(), impl_->rollback_states.end(),
                     [&](const auto& reference) { return reference.lock() == state.impl_; })) {
        throw std::invalid_argument("DeepSeek rollback: incompatible or invalidated checkpoint");
    }
    std::uint64_t estimate = 65536 + saved->segments.size() * sizeof(Saved::HostState);
    for (std::size_t index = 0; index < impl_->segments.size(); ++index) {
        const auto& segment = *impl_->segments[index];
        const auto& source = saved->segments[index];
        if (source.carry.size() != segment.carry.bytes ||
            source.metadata.size() != segment.metadata.bytes ||
            source.layers.size() != segment.layers.size()) {
            throw std::invalid_argument("DeepSeek rollback: incompatible buffer extent");
        }
        for (std::size_t layer = 0; layer < segment.layers.size(); ++layer) {
            const auto& buffers = segment.layers[layer];
            const auto& input = source.layers[layer];
            if (input[0].size() != buffers.window.bytes ||
                input[1].size() != buffers.tail_values.bytes ||
                input[2].size() != buffers.tail_logits.bytes) {
                throw std::invalid_argument("DeepSeek rollback: incompatible layer extent");
            }
        }
        estimate += Saved::HostState::estimate(source.host);
    }
    Saved::require_host_memory(impl_->options, estimate);
    std::vector<Saved::HostState> host;
    host.reserve(saved->segments.size());
    for (const auto& segment : saved->segments) { host.push_back(segment.host); }
    impl_->invalidate_rollback_states(saved->position);
    impl_->poisoned = true;
    for (std::size_t index = 0; index < impl_->segments.size(); ++index) {
        auto& segment = *impl_->segments[index];
        const auto& source = saved->segments[index];
        const DeviceGuard guard(segment.device.device);
        if (segment.lane_thread) { segment.lane_thread->wait_noexcept(); }
        segment.device.synchronize();
        if (segment.residency) { segment.residency->cancel_prefetch(); }
        segment.scope_events.discard();
        segment.attention_ops.collect_after_sync();
        const auto upload = [&](DeviceBuffer& target, const std::vector<std::byte>& bytes) {
            if (!bytes.empty()) {
                CUDA_CHECK(cudaMemcpyAsync(target.p, bytes.data(), bytes.size(),
                                           cudaMemcpyHostToDevice, segment.stream()));
            }
        };
        try {
            upload(segment.carry, source.carry);
            upload(segment.metadata, source.metadata);
            for (std::size_t layer = 0; layer < segment.layers.size(); ++layer) {
                auto& buffers = segment.layers[layer];
                const auto& input = source.layers[layer];
                upload(buffers.window, input[0]);
                upload(buffers.tail_values, input[1]);
                upload(buffers.tail_logits, input[2]);
            }
            segment.device.synchronize();
        } catch (...) {
            (void)cudaStreamSynchronize(segment.stream());
            throw;
        }
        auto& restored = host[index];
        segment.workspace.reset();
        segment.history = restored.history;
        segment.hashes = std::move(restored.hashes);
        segment.route_prediction = std::move(restored.route_prediction);
        segment.dspark_taps = std::move(restored.dspark_taps);
        segment.dspark_begin = saved->position;
        segment.dspark_count = 0;
        segment.has_previous = restored.has_previous;
        segment.finite_armed = segment.finite_readback = false;
        segment.cpu_out_pending = false;
        segment.next = saved->position;
        segment.poisoned = false;
    }
    impl_->next = saved->position;
    impl_->poisoned = false;
}

void Program::restore_state(const ProgramState& state) {
    impl_->discard_verify_undo();
    const auto* saved = state.impl_.get();
    if (!saved || saved->model != &impl_->model || saved->capacity != impl_->capacity ||
        saved->attention_fp32 != impl_->options.attention_fp32 ||
        saved->attention_fp64_partitioned != impl_->options.attention_fp64_partitioned ||
        saved->dspark_taps != impl_->options.dspark_taps ||
        saved->segments.size() != impl_->segments.size() || !saved->position ||
        saved->position > impl_->capacity) {
        throw std::invalid_argument("DeepSeek snapshot: incompatible model/segments/context");
    }
    if (saved->dspark_taps) {
        std::uint64_t bytes = 0;
        for (const auto& segment : saved->segments) {
            bytes += segment.dspark_taps.size() * sizeof(DSparkTap);
            for (const auto& tap : segment.dspark_taps) {
                for (const auto& mean : tap.means) { bytes += mean.size() * sizeof(float); }
            }
        }
        const auto available = available_host_memory_bytes();
        auto reserve =
            (std::max<std::uint64_t>)(impl_->options.experts.host_reserve_bytes, 4ULL << 30);
        for (const auto& options : impl_->options.segment_experts) {
            reserve = std::max(reserve, options.host_reserve_bytes);
        }
        if (available < reserve || bytes > available - reserve) {
            throw ProgramStateCapacityError(
                "DeepSeek DSpark restore: host reserve would be consumed");
        }
    }
    // Every payload must have exactly the extent save_state gives it at this position. Checked
    // on all segments before anything is written.
    const auto& config           = impl_->c;
    const std::size_t latent_row = std::size_t(config.head_dim) * 2;
    const std::size_t key_row    = std::size_t(config.index_head_dim) * 2;
    for (std::size_t index = 0; index < impl_->segments.size(); ++index) {
        const auto& segment = *impl_->segments[index];
        const auto& source  = saved->segments[index];
        bool valid          = source.carry.size() == segment.carry.bytes &&
                     source.metadata.size() == segment.metadata.bytes &&
                     source.layers.size() == segment.layers.size();
        for (std::size_t layer = 0; valid && layer < segment.layers.size(); ++layer) {
            const auto& buffers    = segment.layers[layer];
            const auto& input      = source.layers[layer];
            const auto ratio       = config.compress_ratios[layer];
            const std::size_t rows = ratio ? saved->position / ratio : 0;
            valid = input[0].size() == buffers.window.bytes &&
                    input[1].size() == std::min(buffers.latents.bytes, rows * latent_row) &&
                    input[2].size() == std::min(buffers.keys.bytes, rows * key_row) &&
                    input[3].size() == buffers.tail_values.bytes &&
                    input[4].size() == buffers.tail_logits.bytes;
        }
        if (!valid) {
            throw std::invalid_argument("DeepSeek snapshot: incompatible buffer extent");
        }
    }
    impl_->invalidate_rollback_states();
    impl_->poisoned = true;
    // The restored rows are KV writes: every segment retires the experts they reach first, with
    // the work and the prefetch of an abandoned pass settled.
    for (auto& segment : impl_->segments) {
        if (!segment->kv_tails_attached) { continue; }
        const DeviceGuard guard(segment->device.device);
        segment->device.synchronize();
        segment->residency->cancel_prefetch();
    }
    impl_->reserve_kv_positions(saved->position);
    for (std::size_t index = 0; index < impl_->segments.size(); ++index) {
        auto& segment      = *impl_->segments[index];
        const auto& source = saved->segments[index];
        const DeviceGuard guard(segment.device.device);
        segment.device.synchronize();
        if (segment.residency) { segment.residency->cancel_prefetch(); }
        segment.log_kv_tails("restore");
        const auto upload_prefix = [&](DeviceBuffer& target, const std::vector<std::byte>& bytes,
                                       std::size_t clear) {
            if (clear) { CUDA_CHECK(cudaMemsetAsync(target.p, 0, clear, segment.stream())); }
            if (!bytes.empty()) {
                CUDA_CHECK(cudaMemcpyAsync(target.p, bytes.data(), bytes.size(),
                                           cudaMemcpyHostToDevice, segment.stream()));
            }
        };
        const auto upload = [&](DeviceBuffer& target, const std::vector<std::byte>& bytes) {
            upload_prefix(target, bytes, target.bytes);
        };
        upload(segment.carry, source.carry);
        upload(segment.metadata, source.metadata);
        for (std::size_t layer = 0; layer < segment.layers.size(); ++layer) {
            auto& buffers     = segment.layers[layer];
            const auto& input = source.layers.at(layer);
            upload(buffers.window, input[0]);
            const auto ratio = config.compress_ratios[layer];
            upload_prefix(buffers.latents, input[1],
                          segment.compressed_clear_bytes(buffers.latents, latent_row, ratio));
            upload_prefix(buffers.keys, input[2],
                          segment.compressed_clear_bytes(buffers.keys, key_row, ratio));
            upload(buffers.tail_values, input[3]);
            upload(buffers.tail_logits, input[4]);
        }
        segment.device.synchronize();
        segment.workspace.reset();
        segment.history          = source.history;
        segment.hashes           = source.hashes;
        segment.route_prediction = source.predictions;
        segment.dspark_taps      = source.dspark_taps;
        segment.dspark_begin     = saved->position;
        segment.dspark_count     = 0;
        segment.finite_armed = segment.finite_readback = segment.cpu_out_pending = false;
        segment.scope_events.discard();
        segment.has_previous     = source.has_previous;
        segment.next             = saved->position;
        segment.poisoned         = false;
    }
    impl_->next     = saved->position;
    impl_->poisoned = false;
}

std::vector<float> Program::current_logits() {
    if (impl_->poisoned || !impl_->next) {
        throw std::logic_error("DeepSeek readout: no settled token");
    }
    auto& segment = *impl_->segments.back();
    segment.workspace.reset();
    return segment.logits();
}

std::uint32_t Program::position() const noexcept { return impl_->next; }

std::uint64_t Program::expert_read_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& segment : impl_->segments) {
        bytes += segment->residency ? segment->residency->stats().read_bytes : segment->read_bytes;
    }
    return bytes;
}

std::vector<ProgramStats> Program::segment_stats() const {
    std::vector<ProgramStats> result;
    for (const auto& segment : impl_->segments) {
        auto counters                = segment->counters;
        for (const auto& [label, timing] : segment->attention_ops.totals()) {
            counters.attention_ops.push_back({label, timing.calls, timing.seconds});
        }
        const auto engram            = segment->engram_workspace.counters();
        counters.engram_hot_bytes    = segment->engram_workspace.hot_cache_bytes();
        counters.engram_hits         = engram.cache_hits;
        counters.engram_misses       = engram.cache_misses;
        counters.engram_mapped_bytes = engram.bytes;
        const auto direct                 = segment->engram_rows.direct_counters();
        counters.engram_direct_rows       = engram.direct_rows;
        counters.engram_direct_pages      = direct.pages;
        counters.engram_direct_reads      = direct.reads;
        counters.engram_direct_max_depth  = direct.max_in_flight;
        counters.engram_direct_depth_sum  = direct.in_flight_sum;
        counters.engram_direct_gathers    = engram.direct_gathers;
        counters.engram_direct_blocked    = engram.direct_blocked;
        counters.engram_direct_wait_seconds  = engram.direct_wait_seconds;
        counters.engram_direct_batch_seconds = direct.batch_seconds;
        counters.engram_direct_issue_seconds = direct.issue_seconds;
        counters.engram_direct_max_issue_seconds = direct.max_issue_seconds;
        counters.engram_direct_read_seconds  = direct.read_seconds;
        counters.engram_spec_steps        = segment->engram_spec.steps;
        counters.engram_spec_hits         = segment->engram_spec.hits;
        counters.engram_spec_misses       = segment->engram_spec.misses;
        counters.engram_spec_late         = segment->engram_spec.late;
        counters.engram_spec_rows         = engram.prefetch_rows;
        counters.engram_spec_inserted     = engram.prefetch_inserted;
        counters.engram_spec_wait_seconds = segment->engram_spec.wait_seconds;
        counters.engram_spec_final_steps  = segment->engram_spec.final_steps;
        counters.engram_spec_final_hits   = segment->engram_spec.final_hits;
        counters.engram_spec_dropped      = segment->engram_spec.dropped;
        counters.engram_spec_used         = engram.prefetch_used;
        counters.engram_spec_cancelled    = direct.cancelled_reads;
        counters.engram_spec_max_depth    = direct.max_speculative_in_flight;
        counters.engram_hedged_reads      = direct.hedged_reads;
        counters.engram_hedge_wins        = direct.hedge_wins;
        counters.engram_early_projections = segment->engram_direct.early;
        counters.engram_loaded_rows       = engram.loaded_rows;
        if (segment->residency) {
            counters.experts = segment->residency->stats();
            if (segment->kv_tails_attached) {
                counters.kv_tails = segment->residency->kv_tail_stats();
            }
        } else {
            counters.experts.read_bytes = segment->read_bytes;
        }
        result.push_back(counters);
    }
    return result;
}

MemorySummary Program::memory_summary() const {
    MemorySummary result;
    result.device      = impl_->segments.front()->device.device;
    result.max_context = result.kv_capacity = impl_->capacity;
    result.kv_cache                         = KvCacheStorage::BFloat16;
    result.weights.capacity_bytes           = impl_->model.stats().device_capacity_bytes;
    for (const auto& segment : impl_->segments) {
        result.sequence.capacity_bytes += segment->carry.bytes + segment->metadata.bytes +
                                          segment->dspark_device.bytes;
        result.weights.capacity_bytes +=
            segment->frequency_window.bytes + segment->frequency_compressed.bytes;
        const auto scratch = segment->expert_device.bytes + segment->engram_device.bytes;
        result.workspace.capacity_bytes += segment->workspace.capacity() + scratch;
        result.workspace.used_bytes += segment->workspace.used() + scratch;
        result.workspace.peak_used_bytes += segment->workspace.peak_used() + scratch;
        if (segment->residency) {
            const auto cache = segment->residency->stats();
            result.weights.capacity_bytes += cache.device_capacity;
            result.workspace.capacity_bytes += cache.landing_bytes;
            result.workspace.used_bytes += cache.landing_bytes;
            result.workspace.peak_used_bytes += cache.landing_bytes;
        }
        for (const auto& layer : segment->layers) {
            const auto bytes = layer.window.bytes + layer.latents.bytes + layer.keys.bytes +
                               layer.tail_values.bytes + layer.tail_logits.bytes;
            result.kv_payload_bytes += bytes;
            result.sequence.capacity_bytes += bytes;
        }
    }
    result.weights.used_bytes = result.weights.peak_used_bytes = result.weights.capacity_bytes;
    result.sequence.used_bytes = result.sequence.peak_used_bytes = result.sequence.capacity_bytes;
    result.workspace_logical_peak_bytes                          = result.workspace.peak_used_bytes;
    result.runtime_reservation_bytes =
        result.sequence.capacity_bytes + result.workspace.capacity_bytes;
    return result;
}

void Program::reset_memory_peaks() noexcept {
    for (const auto& segment : impl_->segments) { segment->workspace.reset_peak(); }
}

std::vector<ExpertTierUsage> Program::expert_tiers() const {
    std::vector<ExpertTierUsage> result;
    result.reserve(impl_->segments.size());
    for (const auto& segment : impl_->segments) {
        result.push_back(segment->residency ? segment->residency->tier_usage() : ExpertTierUsage{});
    }
    return result;
}

ProgramStats Program::stats() const {
    ProgramStats result;
    result.handoff_seconds = impl_->handoff_seconds;
    result.handoff_bytes   = impl_->handoff_bytes;
    const auto& boundary =
        impl_->handoff_counters[static_cast<std::size_t>(Impl::HandoffKind::boundary)];
    const auto& borrowed =
        impl_->handoff_counters[static_cast<std::size_t>(Impl::HandoffKind::borrowed)];
    const auto& kv = impl_->handoff_counters[static_cast<std::size_t>(Impl::HandoffKind::kv)];
    result.handoff_boundary_seconds = boundary.seconds;
    result.handoff_borrowed_seconds = borrowed.seconds;
    result.handoff_kv_seconds = kv.seconds;
    result.handoff_boundary_bytes = boundary.bytes;
    result.handoff_borrowed_bytes = borrowed.bytes;
    result.handoff_kv_bytes = kv.bytes;
    result.handoff_boundary_calls = boundary.calls;
    result.handoff_borrowed_calls = borrowed.calls;
    result.handoff_kv_calls = kv.calls;
    result.handoff_calls = boundary.calls + borrowed.calls + kv.calls;
    for (const auto& counters : segment_stats()) {
        result.engram_hot_bytes += counters.engram_hot_bytes;
        result.engram_hits += counters.engram_hits;
        result.engram_misses += counters.engram_misses;
        result.engram_mapped_bytes += counters.engram_mapped_bytes;
        result.engram_direct_rows += counters.engram_direct_rows;
        result.engram_direct_pages += counters.engram_direct_pages;
        result.engram_direct_reads += counters.engram_direct_reads;
        result.engram_direct_max_depth =
            std::max(result.engram_direct_max_depth, counters.engram_direct_max_depth);
        result.engram_direct_depth_sum += counters.engram_direct_depth_sum;
        result.engram_direct_gathers += counters.engram_direct_gathers;
        result.engram_direct_blocked += counters.engram_direct_blocked;
        result.engram_direct_wait_seconds += counters.engram_direct_wait_seconds;
        result.engram_direct_batch_seconds += counters.engram_direct_batch_seconds;
        result.engram_direct_issue_seconds += counters.engram_direct_issue_seconds;
        result.engram_direct_max_issue_seconds =
            std::max(result.engram_direct_max_issue_seconds, counters.engram_direct_max_issue_seconds);
        result.engram_direct_read_seconds += counters.engram_direct_read_seconds;
        result.engram_spec_steps += counters.engram_spec_steps;
        result.engram_spec_hits += counters.engram_spec_hits;
        result.engram_spec_misses += counters.engram_spec_misses;
        result.engram_spec_late += counters.engram_spec_late;
        result.engram_spec_rows += counters.engram_spec_rows;
        result.engram_spec_inserted += counters.engram_spec_inserted;
        result.engram_spec_wait_seconds += counters.engram_spec_wait_seconds;
        result.engram_loaded_rows += counters.engram_loaded_rows;
        result.engram_spec_final_steps += counters.engram_spec_final_steps;
        result.engram_spec_final_hits += counters.engram_spec_final_hits;
        result.engram_spec_dropped += counters.engram_spec_dropped;
        result.engram_spec_used += counters.engram_spec_used;
        result.engram_spec_cancelled += counters.engram_spec_cancelled;
        result.engram_spec_max_depth =
            std::max(result.engram_spec_max_depth, counters.engram_spec_max_depth);
        result.engram_hedged_reads += counters.engram_hedged_reads;
        result.engram_hedge_wins += counters.engram_hedge_wins;
        result.engram_early_projections += counters.engram_early_projections;
        result.attention_seconds += counters.attention_seconds;
        for (const auto& operation : counters.attention_ops) {
            auto found = std::find_if(result.attention_ops.begin(), result.attention_ops.end(),
                                      [&](const auto& total) { return total.label == operation.label; });
            if (found == result.attention_ops.end()) {
                result.attention_ops.push_back(operation);
            } else {
                found->calls += operation.calls;
                found->seconds += operation.seconds;
            }
        }
        result.shared_expert_seconds += counters.shared_expert_seconds;
        result.routed_compute_seconds += counters.routed_compute_seconds;
        result.trace_seconds += counters.trace_seconds;
        result.cpu_misses += counters.cpu_misses;
        result.cpu_budget_misses += counters.cpu_budget_misses;
        result.cpu_calibrations += counters.cpu_calibrations;
        result.cpu_reuse_promotions += counters.cpu_reuse_promotions;
        result.cpu_transfer_bytes += counters.cpu_transfer_bytes;
        result.gpu_expert_choices += counters.gpu_expert_choices;
        result.borrowed_decode_hits += counters.borrowed_decode_hits;
        result.cpu_miss_seconds += counters.cpu_miss_seconds;
        result.cpu_transfer_seconds += counters.cpu_transfer_seconds;
        result.predicted_cpu_seconds += counters.predicted_cpu_seconds;
        result.predicted_upload_seconds += counters.predicted_upload_seconds;
        result.observed_cpu_load = std::max(result.observed_cpu_load, counters.observed_cpu_load);
        result.calibrated_cpu_gflops += counters.calibrated_cpu_gflops;
        result.prefill_chunks = std::max(result.prefill_chunks, counters.prefill_chunks);
        result.maximum_prefill_chunk =
            std::max(result.maximum_prefill_chunk, counters.maximum_prefill_chunk);
        add_expert_stats(result.experts, counters.experts);
        result.host_syncs += counters.host_syncs;
        result.expert_loads += counters.expert_loads;
        result.span_seconds += counters.span_seconds;
        result.cpu_lane_wait_seconds += counters.cpu_lane_wait_seconds;
        result.cpu_lane_overlaps += counters.cpu_lane_overlaps;
        result.route_predictions += counters.route_predictions;
        result.route_prediction_hits += counters.route_prediction_hits;
        // Decode-shaped verification: passes/columns per pass (every segment runs each), the
        // rest summed over segments (layers, unions, jobs and device/host spans).
        result.verify_passes  = std::max(result.verify_passes, counters.verify_passes);
        result.verify_columns = std::max(result.verify_columns, counters.verify_columns);
        result.verify_layers += counters.verify_layers;
        result.verify_union += counters.verify_union;
        result.verify_union_cpu += counters.verify_union_cpu;
        result.verify_union_gpu += counters.verify_union_gpu;
        result.verify_union_remote += counters.verify_union_remote;
        result.verify_jobs += counters.verify_jobs;
        result.verify_attention_seconds += counters.verify_attention_seconds;
        result.verify_shared_seconds += counters.verify_shared_seconds;
        result.verify_gpu_seconds += counters.verify_gpu_seconds;
        result.verify_remote_seconds += counters.verify_remote_seconds;
        result.verify_cpu_seconds += counters.verify_cpu_seconds;
        result.verify_lane_wait_seconds += counters.verify_lane_wait_seconds;
        result.verify_route_wait_seconds += counters.verify_route_wait_seconds;
        result.verify_logits_seconds += counters.verify_logits_seconds;
    }
    result.verify_wall_seconds = impl_->verify_wall_seconds;
    result.steps             = impl_->steps;
    result.step_wall_seconds = impl_->step_wall_seconds;
    return result;
}

// ---- WP3 exact schedule switches ------------------------------------------------------------
void Program::set_toggles(const ProgramToggles& toggles) {
    auto& impl = *impl_;
    toggles.validate_attention_batch_fp64(impl.options.attention_prefill_batch,
                                          impl.options.attention_fp64_partitioned,
                                          impl.options.attention_fp32);
    if (Impl::kv_tails_enabled(impl.options)) { Impl::validate_kv_tail_toggles(toggles); }
    impl.apply_toggles(toggles);
}

ProgramToggles Program::toggles() const noexcept { return impl_->options.toggles; }
// ---- end WP3 ----------------------------------------------------------------------------------

ExpertClassCache::SavedState Program::expert_state() const {
    std::vector<ExpertClassCache::SavedState> states;
    for (const auto& segment : impl_->segments) {
        if (!segment->residency) { throw std::logic_error("DeepSeek: expert cache is disabled"); }
        states.push_back(segment->residency->saved_state());
    }
    return merge_expert_device_states(states, impl_->c.num_hidden_layers, impl_->c.num_experts);
}

ExpertClassCache::SavedState Program::route_counts(int phase) const {
    ExpertClassCache::SavedState result;
    for (const auto& segment : impl_->segments) {
        if (!segment->residency) { continue; }
        const auto counts = segment->residency->route_counts(phase);
        if (result.counts.size() < counts.size()) { result.counts.resize(counts.size()); }
        for (std::size_t key = 0; key < counts.size(); ++key) {
            result.counts[key] = std::max(result.counts[key], counts[key]); // owner sees all
        }
    }
    for (std::uint32_t key = 0; key < result.counts.size(); ++key) {
        if (result.counts[key]) { result.ranked.push_back(key); }
    }
    std::stable_sort(result.ranked.begin(), result.ranked.end(), [&](auto a, auto b) {
        return result.counts[a] > result.counts[b];
    });
    return result;
}

Program::ExpertReplaceReport Program::replace_experts(std::uint32_t max_tokens) {
    auto& impl        = *impl_;
    const auto& tog   = impl.options.toggles;
    const auto keys   = std::size_t(impl.c.num_hidden_layers) * impl.c.num_experts;
    const auto experts = impl.c.num_experts;
    ExpertReplaceReport report;
    // The prompt's routes since the previous call, as two halves (alternate columns).
    std::array<std::vector<double>, 2> half;
    for (int parity = 0; parity < 2; ++parity) {
        const auto now = route_counts(2 + parity).counts;
        auto& last     = impl.replace_snapshot[parity];
        half[parity].assign(keys, 0.0);
        for (std::size_t key = 0; key < keys && key < now.size(); ++key) {
            const auto before = key < last.size() ? last[key] : 0U;
            half[parity][key] = double(now[key] - before);
        }
        last = now;
    }
    if (tog.expert_replace_alpha == 0) { return report; }
    report.enabled = true;
    if (impl.placement_prior.size() != keys ||
        std::any_of(impl.segments.begin(), impl.segments.end(),
                    [](const auto& segment) { return !segment->residency; })) {
        report.reason = "no_profile";
        return report;
    }
    const double per_token = double(impl.c.num_hidden_layers) * impl.c.top_k_experts;
    std::vector<double> both(keys);
    for (std::size_t key = 0; key < keys; ++key) { both[key] = half[0][key] + half[1][key]; }
    const auto total_of = [](const std::vector<double>& counts) {
        double total = 0;
        for (const auto value : counts) { total += value; }
        return total;
    };
    report.prompt_tokens = total_of(both) / per_token;
    if (report.prompt_tokens < tog.expert_replace_min_tokens || total_of(half[0]) <= 0 ||
        total_of(half[1]) <= 0) {
        report.reason = "short_prompt";
        return report;
    }
    const double alpha = std::min(tog.expert_replace_alpha, 100U) / 100.0;
    const auto bytes_of = [&](std::uint32_t key) {
        return impl.model.storage().expert(key / experts, key % experts).bytes();
    };
    // The keys of each segment, highest blended score first.
    const auto ranking = [&](const std::vector<double>& counts) {
        const double total = total_of(counts);
        std::vector<double> score(keys);
        for (std::size_t key = 0; key < keys; ++key) {
            score[key] = alpha * counts[key] / total + (1 - alpha) * impl.placement_prior[key];
        }
        std::vector<std::uint32_t> order(keys);
        std::iota(order.begin(), order.end(), 0U);
        std::stable_sort(order.begin(), order.end(),
                         [&](auto a, auto b) { return score[a] > score[b]; });
        return order;
    };
    // The VRAM set a ranking fills: each segment's own layers up to its tier capacity.
    const auto target_of = [&](const std::vector<std::uint32_t>& order) {
        std::vector<std::uint8_t> device(keys);
        std::vector<std::uint64_t> left;
        for (const auto& segment : impl.segments) {
            left.push_back(segment->residency->device_capacity_bytes());
        }
        for (const auto key : order) {
            const auto layer = key / experts;
            for (std::size_t index = 0; index < impl.segments.size(); ++index) {
                const auto& own = impl.segments[index]->ownership;
                if (layer < own.begin || layer >= own.end) { continue; }
                const auto bytes = bytes_of(key);
                if (bytes <= left[index]) {
                    device[key] = 1;
                    left[index] -= bytes;
                }
                break;
            }
        }
        return device;
    };
    const auto cpu_routes = [&](const std::vector<double>& counts,
                                const std::vector<std::uint8_t>& device) {
        double off = 0;
        for (std::size_t key = 0; key < keys; ++key) { off += device[key] ? 0 : counts[key]; }
        return off / (total_of(counts) / per_token);
    };
    std::vector<std::uint8_t> current(keys);
    for (std::size_t key = 0; key < keys; ++key) {
        const auto layer = std::uint32_t(key / experts);
        for (const auto& segment : impl.segments) {
            if (layer >= segment->ownership.begin && layer < segment->ownership.end) {
                current[key] = segment->residency->device_resident(
                    layer, static_cast<std::uint32_t>(key % experts));
                break;
            }
        }
    }
    report.before = cpu_routes(both, current);
    // Cross-validated: a placement fitted on one half of the prompt, scored on the other.
    report.cv_after = 0.5 * (cpu_routes(half[1], target_of(ranking(half[0]))) +
                             cpu_routes(half[0], target_of(ranking(half[1]))));
    const auto order  = ranking(both);
    const auto target = target_of(order);
    report.target_after = cpu_routes(both, target);
    report.saving_ms_per_token = (report.before - report.cv_after) *
                                 tog.expert_replace_transfer_pct / 100.0 *
                                 tog.expert_replace_route_us / 1000.0;
    // Incoming (wanted, in RAM) best first; outgoing (in VRAM, unwanted) worst first.
    std::vector<std::uint32_t> incoming, outgoing;
    for (const auto key : order) {
        if (target[key] && !current[key]) { incoming.push_back(key); }
    }
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        if (current[*it] && !target[*it]) { outgoing.push_back(*it); }
    }
    report.wanted = std::uint32_t(incoming.size());
    const std::uint64_t max_bytes = std::uint64_t(tog.expert_replace_max_mib) << 20U;
    std::uint64_t planned = 0;
    for (const auto key : incoming) {
        if (planned + bytes_of(key) > max_bytes) { break; }
        planned += bytes_of(key);
    }
    report.copy_ms_estimate =
        2.0 * double(planned) / (double(std::max(tog.expert_replace_gbps, 1U)) * 1e9) * 1e3;
    if (incoming.empty() || report.saving_ms_per_token <= 0 ||
        report.saving_ms_per_token * max_tokens <= report.copy_ms_estimate) {
        report.reason = incoming.empty() ? "placed" : "not_worth";
        return report;
    }
    const auto started = std::chrono::steady_clock::now();
    std::vector<std::uint8_t> used(keys);
    for (const auto key : incoming) {
        const auto bytes = bytes_of(key);
        if (report.bytes + bytes > max_bytes) { break; }
        const auto layer = std::uint32_t(key / experts);
        auto owner       = std::find_if(impl.segments.begin(), impl.segments.end(),
                                        [&](const auto& segment) {
                                      return layer >= segment->ownership.begin &&
                                             layer < segment->ownership.end;
                                  });
        if (owner == impl.segments.end()) { continue; }
        // The least wanted VRAM expert of the same segment and frame size.
        std::optional<std::uint32_t> victim;
        for (const auto candidate : outgoing) {
            const auto victim_layer = std::uint32_t(candidate / experts);
            if (used[candidate] || victim_layer < (*owner)->ownership.begin ||
                victim_layer >= (*owner)->ownership.end || bytes_of(candidate) != bytes) {
                continue;
            }
            victim = candidate;
            break;
        }
        if (!victim) {
            ++report.failed;
            continue;
        }
        used[*victim] = 1;
        (*owner)->device.bind_to_current_thread();
        if ((*owner)->residency->swap_into_device(layer, key % experts,
                                                  std::uint32_t(*victim / experts),
                                                  *victim % experts)) {
            ++report.moved;
            report.bytes += bytes;
        } else {
            ++report.failed;
        }
    }
    report.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    report.applied = report.moved != 0;
    report.reason  = report.applied ? "applied" : "no_swap";
    return report;
}

ExpertClassCache::SavedState
Program::profile_expert_routes(std::span<const std::int32_t> tokens) {
    if (impl_->next != 0 || impl_->poisoned || tokens.empty()) {
        throw std::logic_error("DeepSeek routing profile requires an unused Program");
    }
    impl_->local_profile_prefill = true;
    try {
        (void)prefill(tokens);
        auto result = expert_state();
        reset();
        impl_->local_profile_prefill = false;
        return result;
    } catch (...) {
        impl_->local_profile_prefill = false;
        throw;
    }
}

std::uint32_t Program::initialize_experts(const ExpertClassCache::SavedState& profile,
                                           bool preserve_live_counts) {
    if (impl_->next != 0 || impl_->poisoned) {
        throw std::logic_error("DeepSeek: initial expert fill requires an unused Program");
    }
    auto ranked =
        expert_initial_state(profile, impl_->c.num_hidden_layers, impl_->c.num_experts);
    {
        auto& prior = impl_->placement_prior;
        prior.assign(ranked.counts.begin(), ranked.counts.end());
        double total = 0;
        for (const auto value : prior) { total += value; }
        for (auto& value : prior) { value = total > 0 ? value / total : 0.0; }
    }
    if (const auto mode = impl_->options.toggles.expert_cpu_cost_rank) {
        const auto experts = impl_->c.num_experts;
        const auto stored  = [&](std::uint32_t key) {
            return impl_->model.storage().expert(key / experts, key % experts);
        };
        rank_experts_by_cpu_cost(
            ranked, mode, [&](std::uint32_t key) { return expert_cpu_seconds(stored(key)); },
            [&](std::uint32_t key) { return stored(key).bytes(); });
    }
    for (const auto& segment : impl_->segments) {
        if (!segment->residency) {
            throw std::logic_error("DeepSeek: initial expert fill requires residency");
        }
    }
    impl_->attach_kv_tails();
    ExpertClassCache::SavedState single;
    single.ranked.resize(1);
    const auto loaded = fill_initial_expert_tiers(
        ranked, impl_->segments.size(),
        [&](std::size_t index) {
            impl_->segments[index]->residency->warm_start(ranked, 64, 0,
                                                         !preserve_live_counts);
        },
        [&](std::uint32_t key) {
            const auto layer = key / impl_->c.num_experts;
            const auto owner = std::find_if(
                impl_->segments.begin(), impl_->segments.end(), [&](const auto& segment) {
                    return layer >= segment->ownership.begin && layer < segment->ownership.end;
                });
            if (owner == impl_->segments.end()) {
                throw std::logic_error("DeepSeek: initial expert has no owning segment");
            }
            single.ranked[0] = key;
            return (*owner)->residency->warm_start(single, 64, 1, false);
        });
    impl_->fill_kv_tails();
    return loaded;
}

std::uint32_t Program::warm_start_experts(const ExpertClassCache::SavedState& state,
                                          std::uint32_t count_cap, std::uint32_t max_keys) {
    if (impl_->next != 0 || impl_->poisoned) {
        throw std::logic_error("DeepSeek: warm start requires a cache before the first token");
    }
    for (const auto& segment : impl_->segments) {
        if (!segment->residency) { throw std::logic_error("DeepSeek: expert cache is disabled"); }
    }
    impl_->attach_kv_tails();
    std::uint32_t loaded = 0;
    for (std::size_t index = 0; index < impl_->segments.size(); ++index) {
        const auto& segment      = impl_->segments[index];
        auto local               = state;
        const auto worker_device = impl_->options.prefill_moe_device < 0
                                       ? impl_->segments.back()->device.device
                                       : impl_->options.prefill_moe_device;
        if (segment->device.device != worker_device) {
            std::erase_if(local.ranked, [&](std::uint32_t key) {
                const auto layer = key / impl_->c.num_experts;
                return layer < segment->ownership.begin || layer >= segment->ownership.end;
            });
        }
        loaded += segment->residency->warm_start(local, count_cap, max_keys - loaded);
    }
    impl_->fill_kv_tails();
    return loaded;
}

// ---- WP5 runtime option reload (between requests only) ------------------------------------
// Copies only fields that Impl/SegmentExecution read at use time; everything else is
// construction-only and ignored here (runtime::deepseek_v41_runtime_switchable lists the
// environment keys a reload may change). To make another option switchable, copy it in
// `apply` below and list its key there. All checks run before the first mutation.
void Program::update_runtime_options(const ProgramOptions& requested) {
    auto& impl = *impl_;
    requested.toggles.validate_attention_batch_fp64(impl.options.attention_prefill_batch,
                                                    requested.attention_fp64_partitioned,
                                                    impl.options.attention_fp32);
    if (Impl::kv_tails_enabled(impl.options)) {
        Impl::validate_kv_tail_toggles(requested.toggles);
        Impl::validate_kv_tail_cpu(requested);
    }
    if (impl.next &&
        (requested.attention_fp64_partitioned != impl.options.attention_fp64_partitioned ||
         requested.attention_fp32 != impl.options.attention_fp32)) {
        throw std::logic_error("DeepSeek attention profile change requires reset");
    }
    if (requested.gemv_v2_mode > 2 ||
        (requested.attention_fp32 && requested.attention_fp64_partitioned)) {
        throw std::invalid_argument(
            "DeepSeek runtime options: invalid experimental kernel options");
    }
    if (impl.poisoned) {
        throw std::logic_error("DeepSeek runtime options: reset required after failed execution");
    }
    if (requested.profile_attention_ops != impl.options.profile_attention_ops) {
        throw std::invalid_argument("DeepSeek runtime options: attention-op profiling is fixed");
    }
    if (!requested.segment_cpu_miss.empty() &&
        requested.segment_cpu_miss.size() != impl.segments.size()) {
        throw std::invalid_argument("DeepSeek runtime options: one CPU miss option per segment");
    }
    std::vector<std::unique_ptr<CpuMissPolicy>> policies(impl.segments.size());
    for (std::size_t index = 0; index < impl.segments.size(); ++index) {
        const auto& segment = *impl.segments[index];
        if (requested.batch_borrowed_decode && segment.remote_expert &&
            !segment.remote_expert_batch) {
            throw std::invalid_argument(
                "DeepSeek runtime options: batched borrowed decode must be enabled at startup");
        }
        const auto& cpu = requested.segment_cpu_miss.empty() ? requested.cpu_miss
                                                             : requested.segment_cpu_miss[index];
        if (cpu.mode == CpuMissMode::disabled) { continue; }
        if (!cpu::canonical_projection_avx2_available()) {
            throw std::runtime_error("DeepSeek CPU miss: canonical AVX2 is unavailable");
        }
        auto costs = cpu;
        if (costs.pcie_bytes_per_second == 0) {
            costs.pcie_bytes_per_second =
                std::string_view(segment.device.props.name).find("PRO") != std::string_view::npos
                    ? 3.1e9
                    : 28e9;
        }
        policies[index] = std::make_unique<CpuMissPolicy>(costs);
    }
    const auto apply = [&](ProgramOptions& target) {
        target.profile               = requested.profile || target.profile_attention_ops;
        target.fast_experts          = requested.fast_experts;
        target.fast_dense            = requested.fast_dense;
        target.gemv_v2_mode               = requested.gemv_v2_mode;
        target.attention_fp64_partitioned = requested.attention_fp64_partitioned;
        target.attention_fp32             = requested.attention_fp32;
        target.reuse_promotions      = requested.reuse_promotions;
        target.check_layer_finite    = requested.check_layer_finite;
        target.batch_borrowed_decode = requested.batch_borrowed_decode;
    };
    // WP3 schedule switches through their own setter (collects pending event profiles first and
    // assigns options.toggles on the program and every segment); may throw before the copies below.
    impl.apply_toggles(requested.toggles);
    // WP1 fused / ggml CPU expert kernel: a process-wide CPU-library default that is otherwise
    // read from the environment once, on first use, so a reload has to set it explicitly.
    cpu::set_canonical_cpu_default_kernel(requested.cpu_miss.ggml_kernel ? cpu::CanonicalCpuKernel::ggml
                                          : requested.cpu_miss.fused_kernel
                                              ? cpu::CanonicalCpuKernel::fused
                                              : cpu::CanonicalCpuKernel::tile);
    apply(impl.options);
    impl.options.cpu_miss         = requested.cpu_miss;
    impl.options.segment_cpu_miss = requested.segment_cpu_miss;
    for (std::size_t index = 0; index < impl.segments.size(); ++index) {
        auto& segment = *impl.segments[index];
        apply(segment.options);
        segment.options.cpu_miss = requested.segment_cpu_miss.empty()
                                       ? requested.cpu_miss
                                       : requested.segment_cpu_miss[index];
        segment.cpu_policy = std::move(policies[index]);
        if (segment.cpu_policy) { sample_system_cpu_load(segment.cpu_load_meter); }
    }
}
// ---- end WP5 runtime option reload --------------------------------------------------------

} // namespace infernix::models::deepseek_v41

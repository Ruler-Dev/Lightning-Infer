#pragma once

#include "models/deepseek_v41/model.h"
#include "models/deepseek_v41/expert_residency.h"
#include "models/deepseek_v41/cpu_miss_policy.h"
#include "infernix/types.h"

#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace infernix::models::deepseek_v41 {

struct LayerTrace {
    std::uint32_t position, segment, layer;
    std::span<const float> residual;
};

struct SublayerTrace {
    std::uint32_t position, layer;
    bool attention;
    std::span<const float> before, input, output, pre, post, comb, after;
    std::span<const std::int32_t> routes;
    std::span<const float> route_weights;
};

struct ProgramOptions {
    ExpertCacheOptions experts;
    CpuMissOptions cpu_miss;
    std::vector<CpuMissOptions> segment_cpu_miss;
    std::optional<std::uint64_t> engram_hot_bytes;
    std::uint64_t host_runtime_bytes     = 3ULL << 30;
    std::uint64_t prefill_scratch_bytes  = 0;
    std::uint64_t prefill_headroom_bytes = 1ULL << 30;
    bool profile                         = false;
    bool profile_attention_ops           = false;
    bool fast_experts                    = false;
    bool fast_dense                      = false;
    bool attention_fp32                  = false;
    bool attention_prefill_batch         = false;
    bool reuse_promotions                = false;
    bool layer_walk_prefill              = false;
    int prefill_moe_device               = -1;
    bool check_layer_finite              = true;
    bool reuse_borrowed_decode           = true;
    bool batch_borrowed_decode           = false;
    std::vector<ExpertCacheOptions> segment_experts;
};

struct AttentionOpTiming {
    std::string label;
    std::uint64_t calls = 0;
    double seconds = 0;
};

struct ProgramStats {
    std::vector<AttentionOpTiming> attention_ops;
    ExpertCacheStats experts;
    std::uint64_t engram_hot_bytes = 0, engram_hits = 0, engram_misses = 0, engram_mapped_bytes = 0;
    double attention_seconds = 0, shared_expert_seconds = 0, routed_compute_seconds = 0;
    double trace_seconds = 0, handoff_seconds = 0;
    std::uint64_t handoff_bytes = 0;
    std::uint64_t handoff_calls = 0;
    double handoff_boundary_seconds = 0, handoff_borrowed_seconds = 0, handoff_kv_seconds = 0;
    std::uint64_t handoff_boundary_bytes = 0, handoff_borrowed_bytes = 0, handoff_kv_bytes = 0;
    std::uint64_t handoff_boundary_calls = 0, handoff_borrowed_calls = 0, handoff_kv_calls = 0;
    std::uint64_t cpu_misses = 0, cpu_budget_misses = 0, cpu_calibrations = 0;
    std::uint64_t cpu_reuse_promotions = 0;
    std::uint64_t cpu_transfer_bytes = 0, gpu_expert_choices = 0, borrowed_decode_hits = 0;
    double cpu_miss_seconds = 0, cpu_transfer_seconds = 0;
    double predicted_cpu_seconds = 0, predicted_upload_seconds = 0;
    double observed_cpu_load = 0, calibrated_cpu_gflops = 0;
    std::uint64_t prefill_chunks = 0, maximum_prefill_chunk = 0;
};

class ProgramStateCapacityError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class ProgramState {
public:
    ProgramState() = default;
    std::uint32_t position() const noexcept;
    std::uint64_t bytes() const noexcept;

    explicit operator bool() const noexcept { return bool(impl_); }
private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;

    explicit ProgramState(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
    friend class Program;
};

class Program {
public:
    using Trace = std::function<void(const LayerTrace&)>;
    using Audit = std::function<void(const SublayerTrace&)>;
    Program(const Model& model, DeviceContext& device, std::uint32_t context, Trace trace = {},
            Audit audit = {}, ProgramOptions options = {});
    Program(const Model& model, std::span<DeviceContext* const> devices, std::uint32_t context,
            Trace trace = {}, Audit audit = {}, ProgramOptions options = {});
    ~Program();
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;
    void reset();
    void set_attention_fp32(bool enabled);
    void set_attention_prefill_batch(bool enabled);
    ProgramState save_state() const;
    void restore_state(const ProgramState& state);
    std::vector<float> current_logits();
    std::vector<float> step(std::int32_t token);
    std::vector<float> prefill(std::span<const std::int32_t> tokens);
    std::uint32_t position() const noexcept;
    std::uint64_t expert_read_bytes() const noexcept;
    MemorySummary memory_summary() const;
    void reset_memory_peaks() noexcept;
    ProgramStats stats() const;
    std::vector<ProgramStats> segment_stats() const;
    std::vector<ExpertTierUsage> expert_tiers() const;
    ExpertClassCache::SavedState expert_state() const;
    ExpertClassCache::SavedState profile_expert_routes(std::span<const std::int32_t> tokens);
    std::uint32_t initialize_experts(const ExpertClassCache::SavedState& profile = {},
                                     bool preserve_live_counts = false);
    std::uint32_t warm_start_experts(const ExpertClassCache::SavedState& state,
                                     std::uint32_t count_cap, std::uint32_t max_keys);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::deepseek_v41

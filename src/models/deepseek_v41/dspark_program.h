#pragma once

#include "models/deepseek_v41/dspark_model.h"
#include "models/deepseek_v41/model.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace infernix::models::deepseek_v41 {

std::vector<float> dspark_target_means(const std::array<std::span<const float>, 3>& residuals,
                                      std::uint32_t hidden, std::uint32_t streams,
                                      std::uint32_t tokens);
std::vector<float> dspark_collapse(std::span<const float> residual,
                                  std::span<const float> coefficients, std::uint32_t hidden,
                                  std::uint32_t streams, std::uint32_t tokens);
std::vector<std::uint32_t> dspark_history_positions(std::uint32_t block_position,
                                                  std::uint32_t window);
std::uint32_t dspark_seed_history_begin(std::uint32_t begin, std::uint32_t tokens,
                                       std::uint32_t window);
std::int32_t dspark_greedy(std::span<const float> logits, std::span<const float> markov_bias);
float dspark_confidence(std::span<const float> hidden, std::span<const float> previous_embedding,
                        std::span<const float> coefficients);

struct DSparkDraft {
    std::uint32_t block_position = 0;
    std::vector<std::int32_t> tokens;
    std::vector<float> confidence;
};

struct DSparkProgramOptions {
    std::uint64_t workspace_bytes = 32ULL << 20;
    std::uint64_t staging_bytes   = 96ULL << 20;
    bool expert_upload_pipeline = false;
    // Device cache of routed expert triples behind the upload pipeline (0: off; each entry is one
    // upload slot, ~18.8 MB for the MXFP4 1214 drafter; 384 entries hold every expert).
    std::uint64_t expert_cache_bytes = 0;
    // Per-phase draft timing on stderr (deepseek_dspark_profile every 32 drafts).
    bool profile = false;
};

class DSparkProgramState {
public:
    DSparkProgramState() = default;
    std::uint32_t position() const noexcept;
    std::uint32_t earliest_valid_position() const noexcept;
    std::uint64_t bytes() const noexcept;
    explicit operator bool() const noexcept { return bool(impl_); }

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
    explicit DSparkProgramState(std::shared_ptr<const Impl> state) : impl_(std::move(state)) {}
    friend class DSparkProgram;
};

class DSparkProgram {
public:
    DSparkProgram(const DSparkModel& model, const Model& trunk, DeviceContext& device,
                  std::uint32_t context, DSparkProgramOptions options = {});
    ~DSparkProgram();
    DSparkProgram(const DSparkProgram&)            = delete;
    DSparkProgram& operator=(const DSparkProgram&) = delete;

    void seed(std::uint32_t begin, std::span<const float> target_means, std::uint32_t tokens);
    void seed_streams(std::uint32_t begin,
                      const std::array<std::span<const float>, 3>& target_residuals,
                      std::uint32_t tokens);
    void seed_rebase(std::uint32_t begin, std::span<const float> target_means,
                     std::uint32_t tokens);
    void seed_streams_rebase(std::uint32_t begin,
                             const std::array<std::span<const float>, 3>& target_residuals,
                             std::uint32_t tokens);
    DSparkDraft draft(std::int32_t last_committed_token, std::uint32_t maximum_drafts = 5);
    // anchor_seeded false: the anchor is the token at position() whose target taps do not exist
    // yet (it has not been fed to the target; batched verification feeds it together with the
    // drafts). The block then starts at position() instead of position() - 1. A draft only
    // attends the taps before its block position, so the proposals equal those of draft() after
    // feeding the anchor and seeding its taps.
    DSparkDraft draft(std::int32_t last_committed_token, std::uint32_t maximum_drafts,
                      bool anchor_seeded);
    DSparkProgramState save_state() const;
    void restore_state(const DSparkProgramState& state);
    void reset();
    void set_expert_upload_pipeline(bool enabled);
    bool expert_upload_pipeline_available() const noexcept;
    bool expert_upload_pipeline_enabled() const noexcept;
    std::uint64_t expert_upload_pipeline_host_bytes() const noexcept;
    std::uint64_t expert_upload_pipeline_device_bytes() const noexcept;
    std::uint32_t position() const noexcept;
    std::uint32_t earliest_valid_position() const noexcept;
    std::uint64_t device_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}

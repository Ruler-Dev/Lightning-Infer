#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix {
struct DeviceContext;
}

namespace infernix::models::deepseek_v41 {

struct DSparkConfig {
    std::uint32_t num_hidden_layers = 0;
    std::uint32_t hidden_size = 0;
    std::uint32_t intermediate_size = 0;
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t rope_dim = 0;
    std::uint32_t q_lora_rank = 0;
    std::uint32_t o_lora_rank = 0;
    std::uint32_t o_groups = 0;
    std::uint32_t sliding_window = 0;
    std::uint32_t context_length = 0;
    std::uint32_t num_experts = 0;
    std::uint32_t experts_per_token = 0;
    std::uint32_t num_shared_experts = 0;
    std::uint32_t block_size = 0;
    std::uint32_t hc_mult = 0;
    std::uint32_t hc_sinkhorn_iters = 0;
    std::uint32_t vocab_size = 0;
    std::uint32_t markov_rank = 0;
    std::uint32_t noise_token_id = 0;
    float rms_norm_eps = 0.0F;
    float hc_eps = 0.0F;
    float rope_theta = 0.0F;
    float routed_scaling_factor = 0.0F;
    bool normalize_expert_weights = false;
    bool sample_from_anchor = false;
    bool has_confidence_head = false;
    bool hc_single_pass = false;
    std::uint32_t expert_gating_func = 0;
    std::vector<std::uint32_t> target_layers;
    std::vector<float> swiglu_clamp_exp;
    std::vector<float> swiglu_clamp_shexp;

    void validate() const;
};

struct DSparkTensor {
    std::string name;
    Weight weight;
    std::span<const std::byte> stored_bytes;
    int device = -1;

    [[nodiscard]] bool device_resident() const noexcept { return device >= 0; }
    [[nodiscard]] Tensor tensor() const;
};

struct DSparkHyperConnectionWeights {
    DSparkTensor fn;
    DSparkTensor base;
    DSparkTensor scale;
};

struct DSparkAttentionWeights {
    DSparkTensor query_a;
    DSparkTensor query_b;
    DSparkTensor kv;
    DSparkTensor output_a;
    DSparkTensor output_b;
    DSparkTensor query_norm;
    DSparkTensor kv_norm;
    DSparkTensor sinks;
};

struct DSparkExpertBank {
    std::string name;
    QType format = QType::GGUF_MXFP4;
    std::uint32_t experts = 0;
    std::uint32_t rows = 0;
    std::uint32_t columns = 0;
    std::span<const std::byte> stored_bytes;
};

struct DSparkMoeWeights {
    DSparkTensor router;
    DSparkTensor router_bias;
    DSparkTensor shared_gate;
    DSparkTensor shared_up;
    DSparkTensor shared_down;
    DSparkExpertBank gate_experts;
    DSparkExpertBank up_experts;
    DSparkExpertBank down_experts;
};

struct DSparkBlockWeights {
    DSparkTensor attention_norm;
    DSparkTensor ffn_norm;
    DSparkAttentionWeights attention;
    DSparkHyperConnectionWeights hc_attention;
    DSparkHyperConnectionWeights hc_ffn;
    DSparkMoeWeights moe;
};

struct DSparkExpertWeights {
    DSparkTensor gate;
    DSparkTensor up;
    DSparkTensor down;
};

struct DSparkExpertId {
    std::uint32_t block = 0;
    std::uint32_t expert = 0;
};

enum class DSparkHostResidency { Pageable, Required };

struct DSparkLoadOptions {
    DeviceContext* device = nullptr;
    bool resident_dense = false;
    std::vector<std::string> resident_tensors;
    std::vector<DSparkExpertId> resident_experts;
    std::uint64_t max_device_bytes = 0;
    DSparkHostResidency host_residency = DSparkHostResidency::Pageable;
    std::uint64_t max_host_resident_bytes = 0;
    std::uint64_t min_host_headroom_bytes = 4ULL << 30;
    // Every routed expert of every block resident on this device, in its own buffer (budget
    // max_expert_device_bytes, independent of max_device_bytes). Null keeps the original
    // host-resident experts uploaded per draft. INFERNIX_DEEPSEEK_DSPARK_EXPERTS_DEVICE.
    DeviceContext* expert_device = nullptr;
    std::uint64_t max_expert_device_bytes = 0;

    [[nodiscard]] std::uint64_t required_host_resident_bytes(
        std::uint64_t mapped_bytes, std::uint64_t page_bytes,
        std::uint64_t available_bytes) const;
};

class DSparkModel {
public:
    explicit DSparkModel(const std::filesystem::path& path,
                         const DSparkLoadOptions& options = {});
    ~DSparkModel();
    DSparkModel(const DSparkModel&) = delete;
    DSparkModel& operator=(const DSparkModel&) = delete;
    DSparkModel(DSparkModel&&) = delete;
    DSparkModel& operator=(DSparkModel&&) = delete;

    [[nodiscard]] const DSparkConfig& config() const noexcept;
    [[nodiscard]] const DSparkBlockWeights& block(std::uint32_t index) const;
    [[nodiscard]] DSparkExpertWeights expert(std::uint32_t block, std::uint32_t index) const;
    [[nodiscard]] const DSparkTensor& main_proj() const;
    [[nodiscard]] const DSparkTensor& main_norm() const;
    [[nodiscard]] const DSparkTensor& output_norm() const;
    [[nodiscard]] const DSparkTensor& confidence() const;
    [[nodiscard]] const DSparkTensor& markov_first() const;
    [[nodiscard]] const DSparkTensor& markov_second() const;
    [[nodiscard]] const DSparkTensor& tensor(std::string_view name) const;
    [[nodiscard]] std::uint64_t mapped_bytes() const noexcept;
    [[nodiscard]] std::uint64_t header_bytes() const noexcept;
    [[nodiscard]] std::uint64_t device_bytes() const noexcept;
    [[nodiscard]] std::uint64_t host_resident_bytes() const noexcept;
    // Bytes and device of the all-experts resident buffer (0 / -1 without expert_device).
    [[nodiscard]] std::uint64_t expert_device_bytes() const noexcept;
    [[nodiscard]] int expert_device() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}

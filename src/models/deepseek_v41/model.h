#pragma once

#include "artifact/binder.h"
#include "models/deepseek_v41/config.h"
#include "models/deepseek_v41/engram_hash.h"
#include "models/deepseek_v41/gguf_storage.h"

#include "core/arena.h"

#include <deque>
#include <map>
#include <memory>
#include <span>

namespace infernix::models::deepseek_v41 {

struct DeviceSegment {
    std::uint32_t begin, end;
    int device;
};

class Model {
public:
    Model(const std::filesystem::path& path, std::span<DeviceContext* const> devices,
          std::span<const std::uint32_t> segment_ends);
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&)                 = delete;
    Model& operator=(Model&&)      = delete;

    const TextConfig& config() const noexcept { return config_; }

    const GgufStorage& storage() const noexcept { return *storage_; }

    const EngramHasher& hasher() const noexcept { return *hasher_; }

    std::span<const DeviceSegment> segments() const noexcept { return segments_; }

    const Weight& weight(const std::string& name) const { return weights_.at(name); }

    Tensor tensor(const std::string& name) const { return tensors_.at(name); }

    const artifact::MaterializationStats& stats() const noexcept { return backing_.stats(); }

    const std::string& tokenizer() const noexcept { return tokenizer_; }

    // Free device bytes (cudaMemGetInfo) of segment `index`'s device just before the dense
    // weights were materialized and just after (FP32 widenings included): the VRAM ledger's
    // dense-weight and pre-load terms.
    struct VramLoad {
        std::uint64_t total = 0, free_before = 0, free_after = 0;
    };
    const VramLoad& vram_load(std::size_t index) const { return vram_load_.at(index); }

private:
    TextConfig config_;
    std::vector<DeviceSegment> segments_;
    artifact::MaterializedArtifact backing_;
    std::map<std::string, Weight, std::less<>> weights_;
    std::map<std::string, Tensor, std::less<>> tensors_;
    // FP32 widenings of BF16-stored floating parameters, owned for the model's lifetime.
    std::deque<DeviceBuffer> widened_buffers_;
    std::deque<WeightParent> widened_parents_;
    std::unique_ptr<GgufStorage> storage_;
    std::unique_ptr<EngramHasher> hasher_;
    std::string tokenizer_;
    std::vector<VramLoad> vram_load_;
};

} // namespace infernix::models::deepseek_v41

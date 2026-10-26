#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "models/deepseek_v41/expert_class_cache.h"
#include "models/deepseek_v41/gguf_storage.h"

#include <array>
#include <memory>

namespace infernix::models::deepseek_v41 {

struct ExpertCacheOptions {
    std::uint64_t device_bytes = 0, host_bytes = 0;
    std::uint64_t host_reserve_bytes = 8ULL << 30;
    bool host_auto                   = false;
};

struct ExpertCacheStats {
    std::uint64_t requests = 0, device_hits = 0, host_hits = 0, source_loads = 0;
    std::uint64_t read_bytes = 0, upload_bytes = 0, device_capacity = 0, host_capacity = 0;
    std::uint64_t landing_bytes = 0;
    double source_seconds = 0, upload_seconds = 0, wait_seconds = 0;
};

class ExpertResidency {
public:
    ExpertResidency(const GgufStorage& storage, std::uint32_t begin, std::uint32_t end,
                    std::uint32_t experts, DeviceContext& device,
                    const ExpertCacheOptions& options);
    ~ExpertResidency();
    ExpertResidency(const ExpertResidency&)            = delete;
    ExpertResidency& operator=(const ExpertResidency&) = delete;
    void touch(std::uint32_t layer, std::span<const std::int32_t> experts);
    std::array<Weight, 3> load(std::uint32_t layer, std::uint32_t expert);
    ExpertClassCache::SavedState saved_state() const;
    std::uint32_t warm_start(const ExpertClassCache::SavedState& state, std::uint32_t count_cap,
                             std::uint32_t max_keys);
    ExpertCacheStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::deepseek_v41

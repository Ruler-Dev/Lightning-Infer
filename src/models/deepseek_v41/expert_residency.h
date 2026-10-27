#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "models/deepseek_v41/expert_class_cache.h"
#include "models/deepseek_v41/gguf_storage.h"

#include <array>
#include <functional>
#include <memory>

namespace infernix::models::deepseek_v41 {

struct ExpertCacheOptions {
    std::uint64_t device_bytes = 0, host_bytes = 0;
    std::uint64_t host_reserve_bytes        = 4ULL << 30;
    bool host_auto                          = false;
    bool host_planned_auto                  = false;
    bool device_auto                        = false;
    bool prefetch                           = false;
    bool exclusive_tiers                    = false;
    std::uint32_t prefetch_queue_capacity   = 32;
    std::uint64_t promotion_bytes_per_round = 0;
    double promotion_seconds_per_round      = 0;
};

struct ExpertCacheStats {
    std::uint64_t requests = 0, device_hits = 0, host_hits = 0, source_loads = 0;
    std::uint64_t read_bytes = 0, upload_bytes = 0, device_capacity = 0, host_capacity = 0;
    std::uint64_t host_requests = 0, host_ready_hits = 0;
    std::uint64_t host_pinned_bytes = 0, host_pageable_bytes = 0;
    std::uint64_t landing_bytes      = 0;
    std::uint64_t prefetch_submitted = 0, prefetch_deduplicated = 0, prefetch_dropped = 0;
    std::uint64_t prefetch_cancelled = 0, prefetch_hits = 0, prefetch_misses = 0;
    std::uint64_t prefetch_reads = 0, prefetch_waits = 0, prefetch_errors = 0;
    std::uint64_t prefetch_queued = 0, prefetch_loading = 0;
    std::uint64_t promotion_bytes = 0, promotion_skipped = 0;
    std::uint64_t upload_budget_overrides = 0;
    std::uint64_t demotion_bytes = 0, demotions = 0, demotion_denials = 0;
    double demotion_seconds = 0;
    std::uint64_t peer_device_read_bytes = 0;
    double peer_device_read_seconds = 0;
    double prefetch_wait_seconds = 0, promotion_seconds = 0;
    double source_seconds = 0, upload_seconds = 0, wait_seconds = 0;
};

struct ExpertTierUsage {
    std::uint64_t device_capacity = 0, host_capacity = 0;
    std::vector<ExpertClassCache::ClassUsage> device, host;
    std::uint64_t unique_keys = 0, unique_bytes = 0, duplicate_bytes = 0;
    std::vector<std::uint32_t> resident_keys;
};

class ExpertResidency {
public:
    using HostWriter = std::function<void(std::span<std::byte>)>;
    using HostExecute = std::function<void(const std::array<Weight, 3>&)>;
    struct PeerServices {
        std::function<bool(std::uint32_t, std::uint32_t)> ready;
        std::function<bool(std::uint32_t, std::uint32_t, std::span<std::byte>)> copy_device;
        std::function<bool(std::uint32_t, std::uint32_t, const HostWriter&)> store_host;
        std::function<void(std::uint32_t, std::uint32_t, bool)> retire;
        std::function<bool(std::uint32_t, std::uint32_t, const HostExecute&)> execute_host;
    };
    ExpertResidency(const GgufStorage& storage, std::uint32_t begin, std::uint32_t end,
                    std::uint32_t experts, DeviceContext& device,
                    const ExpertCacheOptions& options);
    ~ExpertResidency();
    ExpertResidency(const ExpertResidency&)            = delete;
    ExpertResidency& operator=(const ExpertResidency&) = delete;
    void touch(std::uint32_t layer, std::span<const std::int32_t> experts);
    void prefetch(std::uint32_t layer, std::span<const std::int32_t> experts);
    void cancel_prefetch();
    void drain_prefetch();
    void begin_round();
    using HostReader = std::function<bool(std::uint32_t, std::uint32_t, std::span<std::byte>)>;
    void set_host_reader(HostReader reader);
    void set_peer_services(PeerServices services);
    bool host_resident(std::uint32_t layer, std::uint32_t expert) const;
    bool store_host(std::uint32_t layer, std::uint32_t expert, const HostWriter& writer);
    bool copy_device_resident(std::uint32_t layer, std::uint32_t expert,
                              std::span<std::byte> destination);
    void discard_copy(std::uint32_t layer, std::uint32_t expert, bool include_device);
    bool execute_host_resident(std::uint32_t layer, std::uint32_t expert,
                                const HostExecute& execute);
    bool copy_host_resident(std::uint32_t layer, std::uint32_t expert,
                            std::span<std::byte> destination);
    void reset_stats();
    std::array<Weight, 3> load(std::uint32_t layer, std::uint32_t expert);
    bool device_resident(std::uint32_t layer, std::uint32_t expert) const;
    bool promotion_allowed(std::uint32_t layer, std::uint32_t expert) const;
    void on_host(std::uint32_t layer, std::uint32_t expert,
                 const std::function<void(const std::array<Weight, 3>&)>& execute);
    ExpertClassCache::SavedState saved_state() const;
    std::uint32_t warm_start(const ExpertClassCache::SavedState& state, std::uint32_t count_cap,
                             std::uint32_t max_keys, bool seed_counts = true);
    ExpertCacheStats stats() const;
    ExpertTierUsage tier_usage() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::deepseek_v41

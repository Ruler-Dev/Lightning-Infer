#pragma once

#include "models/deepseek_v41/expert_class_cache.h"

#include <cstddef>
#include <functional>
#include <memory>

namespace infernix::models::deepseek_v41 {

class ExpertPrefetch {
public:
    using Lease      = ExpertClassCache::Lease;
    using SavedState = ExpertClassCache::SavedState;
    using Reader     = std::function<std::uint64_t(std::uint32_t, std::span<std::byte>)>;
    using Writer     = std::function<void(std::span<std::byte>)>;

    struct Stats {
        std::uint64_t submitted = 0, deduplicated = 0, dropped = 0, cancelled = 0;
        std::uint64_t hits = 0, misses = 0, reads = 0, waits = 0, errors = 0;
        std::uint64_t source_loads = 0, read_bytes = 0, host_hits = 0;
        std::uint64_t demand_requests = 0, ready_hits = 0;
        std::uint64_t queued = 0, loading = 0, used_bytes = 0, capacity_bytes = 0;
        double source_seconds = 0, wait_seconds = 0;
    };

    ExpertPrefetch(std::span<const std::uint64_t> sizes,
                   std::span<const std::span<std::byte>> regions, Reader reader,
                   std::uint32_t queue_capacity = 0);
    ~ExpertPrefetch();
    ExpertPrefetch(const ExpertPrefetch&)            = delete;
    ExpertPrefetch& operator=(const ExpertPrefetch&) = delete;

    void prefetch(std::span<const std::uint32_t> keys, std::span<const std::uint32_t> protect = {});
    std::optional<Lease> acquire_ready(std::uint32_t key);
    bool contains(std::uint32_t key) const;
    std::optional<Lease> load(std::uint32_t key, std::span<const std::uint32_t> protect = {},
                              bool allow_eviction = true);
    bool store(std::uint32_t key, Writer writer, std::span<const std::uint32_t> protect = {},
               bool allow_eviction = false);
    void read_into(std::uint32_t key, std::span<std::byte> destination);
    bool copy_resident(std::uint32_t key, std::span<std::byte> destination);
    bool discard_ready(std::uint32_t key);
    std::span<std::byte> bytes(const Lease& lease) const;
    void release(const Lease& lease);
    void touch(std::span<const std::uint32_t> keys);
    void drain();
    void cancel();
    void check_error() const;
    void reset_stats();
    Stats stats() const;
    std::vector<ExpertClassCache::ClassUsage> classes() const;
    SavedState saved_state() const;
    void seed_counts(const SavedState& state, std::uint32_t count_cap);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::deepseek_v41

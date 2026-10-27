#pragma once

#include "models/qwen4_exp/program/expert_cache/expert_cache.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace infernix::models::deepseek_v41 {

std::vector<std::uint64_t> plan_expert_host_blocks(std::uint64_t available, std::uint64_t reserve,
                                                   std::uint64_t requested, bool automatic,
                                                   std::uint64_t useful_bytes);

class ExpertClassCache {
public:
    using SavedState = qwen4_exp::expert_cache::SavedState;

    struct Lease {
        std::uint32_t key, region;
        std::uint64_t offset, bytes, serial;
        bool operator==(const Lease&) const = default;
    };

    struct ClassUsage {
        std::uint64_t frame_bytes, ready_bytes = 0, loading_bytes = 0;
        std::uint32_t ready = 0, loading = 0, readers = 0;
    };

    ExpertClassCache(std::span<const std::uint64_t> frame_bytes,
                     std::span<const std::uint64_t> regions);
    void touch(std::span<const std::uint32_t> keys);
    std::optional<Lease> acquire(std::uint32_t key);
    std::optional<Lease> reserve(std::uint32_t key, std::span<const std::uint32_t> protect = {},
                                 bool allow_eviction = true,
                                 const std::function<bool(const Lease&)>& before_eviction = {});
    void publish(const Lease& lease);
    void cancel(const Lease& lease);
    void release(const Lease& lease);
    bool discard_ready(std::uint32_t key);
    SavedState saved_state() const;
    void seed_counts(const SavedState& state, std::uint32_t count_cap);
    std::vector<ClassUsage> classes() const;

    std::uint64_t used_bytes() const noexcept { return used_bytes_; }

    std::uint64_t capacity_bytes() const noexcept { return capacity_bytes_; }

private:
    enum class State { absent, loading, ready };

    struct Entry {
        State state          = State::absent;
        std::uint32_t region = 0, readers = 0;
        std::uint64_t offset = 0, serial = 0;
    };

    struct Range {
        std::uint32_t region;
        std::uint64_t offset, bytes;
    };

    static std::optional<Range> take(std::vector<Range>& free, std::uint64_t bytes);
    static void put(std::vector<Range>& free, Range range);
    Entry& checked(const Lease& lease);
    void check_key(std::uint32_t key) const;
    std::vector<std::uint64_t> sizes_;
    std::vector<Entry> entries_;
    std::vector<Range> free_;
    qwen4_exp::expert_cache::LfruPolicy policy_;
    std::uint64_t capacity_bytes_ = 0, used_bytes_ = 0, serial_ = 0;
    bool touched_ = false, seeded_ = false;
};

} // namespace infernix::models::deepseek_v41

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
    // reserve without eviction from a free range of exactly key's bytes if one exists, else from
    // the largest free range, so the free frames other classes left behind are not cut into
    // fragments no frame fits (background demotions spend RAM slack this way).
    std::optional<Lease> reserve_exact_or_largest(std::uint32_t key);
    void publish(const Lease& lease);
    void cancel(const Lease& lease);
    void release(const Lease& lease);
    bool discard_ready(std::uint32_t key);
    SavedState saved_state() const;
    void seed_counts(const SavedState& state, std::uint32_t count_cap);
    std::vector<ClassUsage> classes() const;

    // Transactional same-class exchange (exclusive tiers). A frame class is the set of keys whose
    // frames have the same byte size; a victim of the incoming key's own class frees exactly the
    // frame the incoming key needs, so one victim always suffices and no free-list search runs.
    //
    // plan_victim mutates nothing: it returns the ready, reader-free resident of `key`'s class
    // that is outside `protect` and has the lowest LFRU score (ties: lowest key), provided its
    // score times `margin` (>= 1) is below `key`'s. The scan visits that class's residents only
    // (an index kept on publication and eviction), never the whole tier, and sorts nothing.
    // The returned Lease is a plan, not a reader: it carries the victim's frame and serial so that
    // exchange can verify that nothing changed in between.
    std::optional<Lease> plan_victim(std::uint32_t key, std::span<const std::uint32_t> protect = {},
                                     double margin = 1) const;
    // Whether a free range admits `key` without eviction (no mutation).
    bool fits_free(std::uint32_t key) const;
    // The ready, reader-free frame of `key` as a plan Lease (no reader is taken), or nothing.
    std::optional<Lease> idle(std::uint32_t key) const;
    bool absent(std::uint32_t key) const;
    // Commits a plan atomically: the planned victim (still ready, reader-free, same frame and
    // serial, same frame bytes as `key`) leaves the tier and `key` (absent) takes that exact
    // frame in the loading state with a fresh serial; returns key's exclusive loading lease
    // (publish or cancel it). No byte moves: the caller must have written the victim's bytes back
    // before and must write key's bytes before publication. Throws std::logic_error on a stale plan.
    Lease exchange(const Lease& victim, std::uint32_t key);
    std::uint32_t frame_class(std::uint32_t key) const;
    std::size_t class_count() const noexcept { return class_bytes_.size(); }
    // The LFRU score plan_victim compares (count / (ticks since last use + 1)).
    double score(std::uint32_t key) const {
        check_key(key);
        return policy_.score(key);
    }
    std::uint32_t count(std::uint32_t key) const {
        check_key(key);
        return policy_.count(key);
    }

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

    static constexpr std::uint32_t kUnindexed = 0xFFFFFFFFU;
    static std::optional<Range> take(std::vector<Range>& free, std::uint64_t bytes);
    static void put(std::vector<Range>& free, Range range);
    Entry& checked(const Lease& lease);
    void check_key(std::uint32_t key) const;
    void index_ready(std::uint32_t key);
    void unindex_ready(std::uint32_t key);
    std::vector<std::uint64_t> sizes_;
    std::vector<Entry> entries_;
    std::vector<Range> free_;
    qwen4_exp::expert_cache::LfruPolicy policy_;
    // Ready residents per frame class: class_residents_[class_of_[key]] holds key at
    // class_slot_[key] while it is ready.
    std::vector<std::uint32_t> class_of_, class_slot_;
    std::vector<std::uint64_t> class_bytes_;
    std::vector<std::vector<std::uint32_t>> class_residents_;
    std::uint64_t capacity_bytes_ = 0, used_bytes_ = 0, serial_ = 0;
    bool touched_ = false, seeded_ = false;
};

} // namespace infernix::models::deepseek_v41

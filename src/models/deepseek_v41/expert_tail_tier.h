#pragma once

// Bookkeeping of the experts lent the unwritten tails of the compressed KV banks
// (kv_expert_layout.h) on one device. CUDA-free: the residency supplies the fence and owns every
// byte copy.
//
// A tail resident is a REPLICA: its RAM frame stays ready under a reader lease for as long as the
// replica exists, so giving a slot back to the KV cache copies nothing and needs no free RAM.
// Slots only ever shrink: once the context has reached a slot, or retire_all() ran, it is never
// lent again. Not thread-safe, like ExpertClassCache.

#include "models/deepseek_v41/expert_class_cache.h"
#include "models/deepseek_v41/kv_expert_layout.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace infernix::models::deepseek_v41 {

struct KvTailStats {
    // slots: lent at attachment; lendable: not yet given back; resident: holding an expert.
    std::uint32_t slots = 0, lendable = 0, resident = 0;
    // retired: residents removed because the KV cache took their slot back.
    std::uint64_t hits = 0, uploads = 0, upload_bytes = 0, retired = 0;
    double upload_seconds = 0, fence_seconds = 0;
};

class ExpertTailTier {
public:
    using Lease = ExpertClassCache::Lease;

    struct Io {
        // Completes all device work that may read a slot, and releases the reader of the expert
        // loaded last. Runs before a resident's slot is reused.
        std::function<void()> fence;
        // Ends the RAM lease taken for publish().
        std::function<void(const Lease&)> release_ram;
    };

    ExpertTailTier(std::size_t keys, Io io);
    ExpertTailTier(const ExpertTailTier&)            = delete;
    ExpertTailTier& operator=(const ExpertTailTier&) = delete;

    // Once, before any reserve(). max_slots 0: no limit.
    void attach(std::span<const CompressedKvBank> banks, std::uint32_t capacity,
                std::size_t slot_bytes, std::uint32_t max_slots);

    // Gives back every slot that rows of positions below `end` reach. An `end` at or below an
    // earlier one changes nothing. Throws std::logic_error while a reader still holds a reached
    // slot: that slot stays resident, and the call may be repeated after the release.
    void reserve(std::uint32_t end);
    // Gives back every slot for good (same reader rule).
    void retire_all();

    // The resident frame, or null. acquire() adds a reader; every one needs a release().
    std::byte* find(std::uint32_t key) const;
    std::byte* acquire(std::uint32_t key, bool count_hit = true);
    void release(std::uint32_t key);

    // The longest-lived empty slot, or null; publish() makes `ram.key` resident in exactly that
    // slot, once its bytes are there, and takes over the RAM lease (not when it throws).
    std::byte* vacant() const;
    void publish(const Lease& ram, double upload_seconds);

    // Removes a replica whose RAM copy is about to leave this tier or move to VRAM; its slot can
    // be filled again. False when `key` is not resident. Throws while a reader holds it.
    bool drop(std::uint32_t key);

    KvTailStats stats() const;
    void reset_stats(); // the counters; slots, lendable and resident are gauges

private:
    struct Resident {
        Lease ram;
        std::uint32_t readers = 0;
    };

    std::optional<std::size_t> slot(std::uint32_t key) const;
    std::size_t first_vacant() const;
    void fence();
    void evict(std::size_t index);
    void retire_last(bool& fenced);

    static constexpr std::uint32_t kAbsent = 0xFFFFFFFFU;
    Io io_;
    std::vector<KvExpertSlot> slots_;                // longest-lived first; safe_rows are tokens
    std::vector<std::optional<Resident>> residents_; // parallel to slots_
    std::vector<std::uint32_t> slot_of_;             // key -> index in slots_, or kAbsent
    std::size_t slot_bytes_ = 0;
    std::uint32_t capacity_ = 0, reserved_ = 0;
    bool attached_ = false;
    KvTailStats counters_;
};

} // namespace infernix::models::deepseek_v41

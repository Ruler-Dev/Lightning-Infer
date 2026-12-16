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
    // acquire_ready after waiting for a pending prefetch or writer of `key`; never reserves,
    // reads the source or evicts (a miss returns nothing).
    std::optional<Lease> acquire_settled(std::uint32_t key);
    // Exchanges one ready, reader-free RAM frame in place: `outgoing` leaves the tier and
    // `incoming` (absent, same frame bytes) takes that exact frame, filled by `writer` before
    // publication. Returns false without any change or writer call when outgoing is not ready
    // and reader-free, incoming is not absent, or their frame bytes differ. If the writer throws,
    // the frame is released and both keys are absent (the caller still owns outgoing's bytes
    // elsewhere and can store them back). The frame never passes through the free list, so no
    // other reservation can take it in between.
    bool exchange(std::uint32_t outgoing, std::uint32_t incoming, Writer writer);
    // Background-move primitives (ExpertBackgroundMover). They neither count demand traffic nor
    // hold demand reads, so drain() never waits for a move that spans several rounds.
    // A reader lease on a ready frame without demand statistics.
    std::optional<Lease> lease_ready(std::uint32_t key);
    // A free frame for an absent key, without eviction (an exact-size free range first, else the
    // largest: ExpertClassCache::reserve_exact_or_largest), left loading for an asynchronous
    // writer: publish_frame or cancel_frame it. Lookups of the key miss until publication.
    std::optional<Lease> reserve_frame(std::uint32_t key);
    void publish_frame(const Lease& lease);
    void cancel_frame(const Lease& lease);
    // Discards a ready frame only when nobody reads it; false (no change) otherwise.
    bool try_discard(std::uint32_t key);
    bool fits_free(std::uint32_t key) const;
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

// Transactional same-class exchange for exclusive tiers (every expert lives in exactly one of
// VRAM or RAM). It is CUDA-free: the byte movement is delegated to `ExpertExchangeIo`, which the
// residency implements with copies on its device stream and the tests with memcpy. Every
// callback completes its copy before returning (the residency synchronizes), so a later callback
// may overwrite what an earlier one read.
//
// Order of one GPU miss of `key` that the budget lets promote:
//   1. Plan without side effects: a free VRAM range that fits key, else a same-class victim
//      (ExpertClassCache::plan_victim). No plan: the miss is streamed through staging and
//      nothing is copied back, discarded or retired (a denial costs no copy at all).
//   2. Upload key's RAM bytes once, under a lease: to the free frame, else to staging.
//   3. Free frame: publish it, then retire key's RAM copy (a move; RAM gains a free frame).
//      Victim: write the victim back into key's own RAM frame, exchanged in place
//      (ExpertPrefetch::exchange; key's bytes are already in staging), then exchange the VRAM
//      frame (ExpertClassCache::exchange) and copy staging into it. With a peer RAM source, the
//      peer frame is retired first and the victim is stored into a free RAM frame (local first,
//      then the peer's just-freed frame of the same size); if that unexpectedly fails, key is
//      restored from staging and the miss stays streamed.
// key's RAM copy is never retired before the exchange is committed, and no host memcpy runs.
struct ExpertExchangeIo {
    // key's RAM bytes -> the planned VRAM frame, or the staging frame when there is none.
    std::function<void(std::span<const std::byte>, const std::optional<ExpertClassCache::Lease>&)>
        upload;
    // A victim's VRAM frame -> a RAM frame (the writeback).
    std::function<void(const ExpertClassCache::Lease&, std::span<std::byte>)> write_back;
    // Staging -> the VRAM frame key took over from its victim.
    std::function<void(const ExpertClassCache::Lease&)> commit;
    // Staging -> a RAM frame (restores key after a failed writeback).
    std::function<void(std::span<std::byte>)> restore;
};

// The RAM tiers of the other segments; every member is optional.
struct ExpertExchangePeers {
    // Calls `use` with the bytes of key's ready peer RAM frame while the peer holds a lease on it.
    std::function<bool(std::uint32_t, const std::function<void(std::span<const std::byte>)>&)>
        read;
    std::function<void(std::uint32_t)> retire;
    std::function<bool(std::uint32_t, const ExpertPrefetch::Writer&)> store;
};

struct ExpertExchangeRequest {
    std::uint32_t key = 0;
    std::span<const std::uint32_t> protect;
    bool promote  = false; // the promotion budget and phase admit a promotion
    double margin = 1;     // a victim's score times margin must be below key's
    // false: promote only into free VRAM (background promotions own the exchanges).
    bool allow_victim = true;
    // An explicit victim (prompt-adaptive placement): when there is no free frame, exactly this
    // resident of key's frame class is exchanged (ready and reader-free, regardless of scores),
    // or nothing is.
    std::optional<std::uint32_t> victim;
};

struct ExpertExchangeResult {
    enum class Source { none, local, peer };
    enum class Outcome { unavailable, streamed, moved, exchanged };
    Source source   = Source::none;
    Outcome outcome = Outcome::unavailable;
    // The published VRAM frame (moved or exchanged), still holding the reservation's reader:
    // release it once the work reading it has completed.
    std::optional<ExpertClassCache::Lease> frame;
    std::optional<std::uint32_t> victim;
    bool denied      = false; // promote was set but neither a free frame nor a victim existed
    bool rolled_back = false; // a writeback could not be stored and key was restored to RAM
};

// Neither the local nor a peer RAM tier holds key ready: returns `unavailable` with no change
// (a reserved free frame is cancelled). Exceptions from the callbacks propagate after the caches
// are made consistent: leases released, loading frames cancelled, and key restored to RAM from
// staging when its RAM frame was already given to the victim (always possible after a failed
// writeback; after a failed commit with every tier full key is left unbacked, so its next miss
// reads the original bytes again; a key is never duplicated).
ExpertExchangeResult exchange_expert(ExpertClassCache& gpu, ExpertPrefetch& host,
                                     const ExpertExchangePeers& peers,
                                     const ExpertExchangeRequest& request,
                                     const ExpertExchangeIo& io);

// Copy engine of a background mover: asynchronous copies on a stream separate from compute.
struct ExpertBackgroundIo {
    // Enqueues bytes [offset, offset + bytes) of one expert: RAM -> VRAM when `up`, else
    // VRAM -> RAM. Copies are executed in issue order.
    std::function<void(bool up, const ExpertClassCache::Lease& vram, std::span<std::byte> ram,
                       std::uint64_t offset, std::uint64_t bytes)>
        copy;
    std::function<bool()> done; // every enqueued copy has completed (non-blocking)
    std::function<void()> wait; // blocks until every enqueued copy has completed
    // Orders copies enqueued from now on after the compute work enqueued so far, so a VRAM frame
    // freed by a commit is not overwritten while an already enqueued kernel still reads it.
    std::function<void()> fence;
    // Whether a RAM frame may be copied asynchronously (pinned); other frames are not moved.
    std::function<bool(const ExpertClassCache::Lease&)> async_ram;
};

// Background promotions for exclusive tiers: experts change tier off the critical path while
// every key stays readable in exactly one tier at every instant.
//
// Two moves, each into a free frame, one at a time:
//   up(K):   K ready in RAM (held by a reader lease, still usable by the CPU) is copied into a
//            free VRAM frame reserved for K (loading, invisible). Commit: K's RAM frame is
//            discarded (only when no reader holds it) and its VRAM frame published.
//   down(V): V ready in VRAM (held by a reader lease, still computed from VRAM) is copied into a
//            free RAM frame reserved for V (loading, invisible). Commit: V's VRAM frame is
//            discarded (only when no reader holds it) and its RAM frame published.
// A miss of K with no free VRAM frame first moves down a colder same-class resident V (the
// plan of ExpertClassCache::plan_victim, with `margin`), then moves K up into V's frame, so
// the frame classes and the free RAM slack are preserved. Copies are issued in chunks only
// after the previous batch completed, at most `allowance` bytes per step, so a step issued
// before a known idle window (a CPU expert, an attention block) does not delay the
// critical-path copies that follow it. A commit happens at a later step once the copies are
// done; bytes never change, only which tier serves them.
class ExpertBackgroundMover {
public:
    struct Options {
        std::uint64_t chunk_bytes     = 1ULL << 20;
        double margin                 = 2;
        std::uint32_t min_count       = 2; // LFRU uses before K is worth a promotion
        std::uint64_t bytes_per_round = 0; // 0: unlimited
        std::size_t candidates        = 64;
    };
    struct Stats {
        std::uint64_t started_up = 0, started_down = 0, committed_up = 0, committed_down = 0;
        std::uint64_t bytes_up = 0, bytes_down = 0, chunks = 0, deferred_commits = 0;
        std::uint64_t aborted = 0, dropped = 0, noted = 0;
    };

    ExpertBackgroundMover(ExpertClassCache& gpu, ExpertPrefetch& host, Options options,
                          ExpertBackgroundIo io);
    ExpertBackgroundMover(const ExpertBackgroundMover&)            = delete;
    ExpertBackgroundMover& operator=(const ExpertBackgroundMover&) = delete;
    // A key that missed VRAM (served by the CPU or streamed); the most recent are tried first.
    void note(std::uint32_t key);
    // Commits a completed move whose frames are idle and whose key is not in `protect`, then
    // issues up to `allowance` bytes of copies (continuing the move in flight or starting the
    // next one). `protect` (the routed group being served) also stays out of victim plans. A zero
    // allowance only polls and commits.
    void step(std::uint64_t allowance, std::span<const std::uint32_t> protect = {});
    void begin_round() noexcept { round_bytes_ = 0; }
    // Waits for the move in flight and commits it (cancels it if its frames are still read).
    void finish();
    // When `key` takes part in the move in flight: waits for its copies and cancels it (no tier
    // changes). Returns whether a move was cancelled.
    bool abort(std::uint32_t key);
    // Cancels the move in flight whatever its key, and forgets every candidate.
    void abort_all();
    bool involves(std::uint32_t key) const noexcept;
    bool busy() const noexcept { return move_.has_value(); }
    const Stats& stats() const noexcept { return stats_; }

private:
    struct Move {
        bool up = false;
        std::uint32_t key = 0;
        ExpertClassCache::Lease vram{};
        ExpertPrefetch::Lease ram{};
        std::uint64_t issued = 0;
        std::optional<std::uint32_t> follow; // a demotion's candidate, promoted next
    };
    bool try_commit(std::span<const std::uint32_t> protect);
    void cancel();
    bool start(std::span<const std::uint32_t> protect);
    ExpertClassCache& gpu_;
    ExpertPrefetch& host_;
    Options options_;
    ExpertBackgroundIo io_;
    std::optional<Move> move_;
    std::optional<std::uint32_t> follow_up_;
    std::vector<std::uint32_t> candidates_;
    std::uint64_t round_bytes_ = 0;
    Stats stats_;
};

} // namespace infernix::models::deepseek_v41

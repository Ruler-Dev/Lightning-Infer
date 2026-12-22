#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "models/deepseek_v41/expert_class_cache.h"
#include "models/deepseek_v41/expert_tail_tier.h"
#include "models/deepseek_v41/gguf_storage.h"

#include <array>
#include <optional>
#include <span>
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
    // Promotions per round (0: unlimited). INFERNIX_DEEPSEEK_PROMOTION_COUNT[_n].
    std::uint32_t promotion_count_per_round = 0;
    // Exclusive tiers only: plan a same-class exchange before any copy (ExpertExchange in
    // expert_prefetch.h); denials cost nothing, the incoming RAM copy is retired only when the
    // exchange commits, and no host memcpy runs. Streamed misses are not charged to the budget.
    // INFERNIX_DEEPSEEK_TRANSACTIONAL_EXCHANGE[_n]; OFF keeps the original exchange.
    bool transactional_exchange = false;
    // A victim's LFRU score times this margin (>= 1) must be below the incoming key's.
    // INFERNIX_DEEPSEEK_PROMOTION_MARGIN[_n].
    double promotion_margin = 1;
    // No promotion, demotion or RAM-tier move while a prompt is prefilled: cancel_prefetch()
    // (which Program calls when it prepares a prompt, resets or restores a state) starts the
    // prompt phase and begin_round() (each decode token) ends it. The phase is shared by every
    // residency over the same GGUF storage, so the worker that runs the first segment's prefill
    // MoE is frozen too. INFERNIX_DEEPSEEK_PREFILL_FREEZE.
    bool freeze_prompt = false;
    // Exclusive tiers only: promotions leave the critical path (ExpertBackgroundMover in
    // expert_prefetch.h). Misses served by the CPU or streamed become candidates; a colder
    // same-class VRAM resident moves down into free RAM and the candidate moves up into the freed
    // frame, as chunked copies on a low-priority copy stream issued into idle link windows (a CPU
    // expert's run, a layer start before attention) and committed between routes. Demand misses
    // then promote only into free VRAM, and promotion_allowed() reports false so the CPU policy
    // never forces a synchronous upload. A segment whose misses must be uploaded instead of run on
    // the CPU (the 5080) also needs INFERNIX_DEEPSEEK_CPU_MISS_<n>=upload.
    // INFERNIX_DEEPSEEK_BACKGROUND_PROMOTIONS[_n].
    bool background_promotions = false;
    std::uint64_t background_chunk_bytes = 1ULL << 20;     // _BACKGROUND_CHUNK_BYTES[_n]
    // Link time a layer-start step may fill (before attention). Both GPUs expose one copy engine
    // under WDDM, so a small copy issued behind a batch waits for all of it: keep it short.
    // _BACKGROUND_LINK_SECONDS[_n].
    double background_link_seconds = 0.0003;
    // Share of a CPU expert's measured run that its step may fill with copies.
    double background_cpu_fraction = 0.75;
    // 0: the link rate measured by demand uploads (3 GB/s until one is measured).
    double background_link_bytes_per_second = 0;
    double background_margin             = 2;              // _BACKGROUND_MARGIN[_n]
    std::uint32_t background_min_count   = 2;              // LFRU uses before a promotion
    std::uint64_t background_bytes_per_round = 0;          // _BACKGROUND_BYTES[_n]; 0: unlimited
    // Decode source-miss staging (ExpertMissStager, INFERNIX_DEEPSEEK_MISS_PREFETCH): Program
    // calls stage_misses() with each layer's routes as soon as they are known and with a
    // predicted next layer's routes (lookahead); the experts no tier holds are read in parallel
    // into a host slot pool shared by every residency over the same GGUF storage, and the source
    // reader consumes them. Bytes never change. The pool is allocated before the RAM tiers are
    // planned and is shrunk (or dropped) to keep host_reserve_bytes free.
    bool miss_prefetch                      = false;
    std::uint64_t miss_prefetch_bytes       = 256ULL << 20; // _MISS_PREFETCH_BYTES (<= 1 GiB)
    std::uint32_t miss_prefetch_depth       = 8;            // _MISS_PREFETCH_DEPTH (1..64)
    std::uint64_t miss_prefetch_piece_bytes = 4ULL << 20;   // _MISS_PREFETCH_PIECE_BYTES
    // With miss_prefetch, Program also predicts layer L+1's routes after layer L's attention and
    // stages their misses (INFERNIX_DEEPSEEK_MISS_LOOKAHEAD, default 1).
    bool miss_lookahead = true;
    // Replicas of RAM-resident experts in the unwritten tails of the compressed KV banks
    // (ExpertTailTier): extra VRAM hits that end as the context grows. Placement only, so it
    // needs a CPU kernel whose results equal the GPU's (not ggml). Not with
    // background_promotions. INFERNIX_DEEPSEEK_KV_TAIL_EXPERTS[_n].
    bool kv_tail_experts            = false;
    // Per-segment expert pinning only. Leave room for mandatory CUDA transfer buffers.
    std::uint64_t pin_limit_bytes = UINT64_MAX;
    std::uint32_t kv_tail_max_slots = 0; // _KV_TAIL_MAX_SLOTS[_n]; 0: no limit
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
    // Committed promotions: moves into free VRAM and same-class exchanges (transactional mode),
    // or every published promotion (original mode).
    std::uint64_t promotion_count = 0, exchange_moves = 0, exchange_swaps = 0;
    // Victim writebacks thrown away by a denied original-mode exchange (0 in transactional mode).
    std::uint64_t wasted_writebacks = 0, wasted_writeback_bytes = 0;
    // Host memcpy of expert bytes: landing/store-back copies and peer RAM reads into landing.
    std::uint64_t host_copy_bytes = 0, host_copy_count = 0;
    double host_copy_seconds = 0;
    // Promotions not attempted because a prompt was being prefilled (freeze_prompt).
    std::uint64_t prompt_frozen = 0;
    // Transactional exchanges whose writeback found no RAM frame and restored the incoming key.
    std::uint64_t exchange_rollbacks = 0;
    // Bytes uploaded straight from a peer's leased RAM frame (no landing memcpy).
    std::uint64_t peer_host_dma_bytes = 0;
    // Background promotions: committed moves, bytes copied on the copy stream, commits deferred
    // because a frame was still read, moves cancelled (prompt start, peer retire, warm start).
    std::uint64_t background_up = 0, background_down = 0, background_bytes = 0;
    std::uint64_t background_deferred = 0, background_aborted = 0, background_chunks = 0;
    // Source-miss staging (miss_prefetch). miss_staged: demand experts whose reads were issued
    // at routing time; lookahead_issued: predicted experts read ahead; *_used/lookahead_hits:
    // staged experts the source reader consumed (a lookahead hit is a consumed prediction);
    // miss_stage_dropped: no free slot; *_wasted_bytes: staged bytes retired unconsumed.
    // miss_wait_seconds: the reader blocked on staged reads still in flight; miss_read_seconds:
    // synchronous source reads of misses that were not staged. Their sum is the time the step
    // still waited on SSD misses (the reader runs on the compute thread unless the RAM prefetch
    // queue is on). staged_copy_seconds: frame assembly memcpy of consumed stages.
    std::uint64_t miss_staged = 0, miss_staged_used = 0, miss_stage_dropped = 0;
    std::uint64_t lookahead_issued = 0, lookahead_hits = 0, lookahead_wasted_bytes = 0;
    std::uint64_t miss_wasted_bytes = 0, miss_staged_waits = 0, miss_unstaged_reads = 0;
    double miss_wait_seconds = 0, miss_read_seconds = 0, staged_copy_seconds = 0;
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
    // Also starts the prompt phase when freeze_prompt is set (see ExpertCacheOptions).
    void cancel_prefetch();
    // Explicit prompt-phase control (freeze_prompt only); begin_round() also ends it.
    void set_prompt_phase(bool prompt);
    bool prompt_phase() const noexcept;
    void drain_prefetch();
    void begin_round();
    using HostReader = std::function<bool(std::uint32_t, std::uint32_t, std::span<std::byte>)>;
    void set_host_reader(HostReader reader);
    void set_peer_services(PeerServices services);
    bool host_resident(std::uint32_t layer, std::uint32_t expert) const;
    // Lane prefetch hint: the expert's weights in its local RAM frame, if one is ready, read
    // without a lease, a use count or any statistic. The frame may be reused after this returns,
    // so the pointers are only good for reads whose result does not matter (cache warming).
    std::optional<std::array<Weight, 3>> host_weights_hint(std::uint32_t layer,
                                                           std::uint32_t expert) const;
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
    // Lean decode (ProgramToggles::lean_decode): the same load, but the previous expert's VRAM
    // lease is released without a device synchronization, and a promotion's staging-to-frame copy
    // is not waited for. Every later write to a VRAM frame (upload, staging copy, demotion read)
    // is issued on this residency's stream, so it stays ordered after the kernels that read the
    // released frame. Falls back to load() with background promotions (their copy stream is not
    // the compute stream).
    std::array<Weight, 3> load(std::uint32_t layer, std::uint32_t expert, bool stream_ordered);
    // The same load, but a miss is only streamed into the staging frame: no VRAM promotion, no
    // demotion and no exchange (CPU_MISS=host decode uploads). A VRAM hit is unchanged.
    std::array<Weight, 3> load(std::uint32_t layer, std::uint32_t expert, bool stream_ordered,
                               bool hold_tiers);
    // Whether `address` lies inside the single landing frame that on_host() and load() reuse
    // for experts that no RAM frame holds (a caller must not keep such weights across a later
    // on_host() or load()).
    bool landing_contains(const void* address) const noexcept;
    bool device_resident(std::uint32_t layer, std::uint32_t expert) const;
    bool promotion_allowed(std::uint32_t layer, std::uint32_t expert) const;
    void on_host(std::uint32_t layer, std::uint32_t expert,
                 const std::function<void(const std::array<Weight, 3>&)>& execute);
    ExpertClassCache::SavedState saved_state() const;
    // Route counts by phase (INFERNIX_DEEPSEEK_ROUTE_COUNTS): every touch() adds 1 per key to the
    // counts of the phase set with set_route_phase (process-wide; 0 prefill, 1 decode), keyed
    // like saved_state() (segment-local keys from the residency's first layer). route_counts:
    // 0 prefill, 1 decode, 2 / 3 the prefill routes of alternate per-layer touches (the even /
    // odd prompt columns, a split for cross-validation).
    static void set_route_phase(int phase) noexcept;
    std::vector<std::uint32_t> route_counts(int phase) const;
    // Prompt-adaptive placement (ProgramToggles::expert_replace_alpha): the VRAM tier's capacity,
    // and a same-size swap that moves `incoming` (held by a RAM tier) into the VRAM frame of
    // `victim` (VRAM resident, ready, no reader), writing the victim back to RAM through the
    // transactional exchange. Placement only; returns false (nothing changed) when the swap is
    // not possible. Only between steps (no work in flight on this residency).
    std::uint64_t device_capacity_bytes() const;
    bool swap_into_device(std::uint32_t layer, std::uint32_t expert, std::uint32_t victim_layer,
                          std::uint32_t victim_expert);
    std::uint32_t warm_start(const ExpertClassCache::SavedState& state, std::uint32_t count_cap,
                             std::uint32_t max_keys, bool seed_counts = true);
    ExpertCacheStats stats() const;
    ExpertTierUsage tier_usage() const;
    // ---- source-miss staging (ExpertCacheOptions::miss_prefetch; no-ops when it is off) ----
    bool miss_prefetch() const noexcept;
    // Issues reads of the experts among `experts` of `layer` that neither this residency nor a
    // peer (PeerServices::ready, set_stage_skip) holds. A demand call (lookahead false) first
    // retires this residency's staged experts of other layers than `layer` and `layer + 1`.
    void stage_misses(std::uint32_t layer, std::span<const std::int32_t> experts, bool lookahead);
    // Whether a staged read of the expert is still in flight.
    bool stage_pending(std::uint32_t layer, std::uint32_t expert) const;
    // Blocks until one of `experts` of `layer` has no staged read in flight; returns its index.
    std::size_t wait_staged_any(std::uint32_t layer, std::span<const std::uint32_t> experts);
    // Extra holder test for stage_misses (e.g. another segment's tiers in non-exclusive mode).
    void set_stage_skip(std::function<bool(std::uint32_t, std::uint32_t)> held_elsewhere);

    // ---- expert-major prefill (ProgramToggles::prefill_expert_major) ------------------------
    // Read-only leases: no tier move, no ranking update, no statistic. `device` asks for the
    // VRAM frame (device pointers on this residency's device), otherwise a ready RAM frame
    // (host pointers; pinned unless the block fell back to pageable memory). Nothing is read
    // from the source. Release every lease (release_prefill) once the work reading it completed.
    struct PrefillLease {
        std::array<Weight, 3> weights{};
        const std::byte* bytes = nullptr; // the expert's packed gate | up | down bytes
        std::uint64_t size     = 0;       // expert_bytes()
        bool device            = false;
        bool tail              = false; // the frame is a KV-tail replica (only lease.key is set)
        ExpertClassCache::Lease lease{};
    };
    std::optional<PrefillLease> acquire_prefill(std::uint32_t layer, std::uint32_t expert,
                                                bool device);
    void release_prefill(const PrefillLease& lease);
    // Bytes of the expert's packed frame (gate | up | down).
    std::uint64_t expert_bytes(std::uint32_t layer, std::uint32_t expert) const;
    // The expert's weights as they sit in a packed copy at `base` (e.g. a staging upload).
    std::array<Weight, 3> weights_at(std::uint32_t layer, std::uint32_t expert,
                                     const void* base) const;
    // Reads an expert that no tier holds (a peer RAM copy first, else the original GGUF) into
    // `destination` (expert_bytes() bytes). No tier change.
    void read_prefill_source(std::uint32_t layer, std::uint32_t expert,
                             std::span<std::byte> destination);

    // ---- experts in the KV tails (ExpertCacheOptions::kv_tail_experts; no-ops when off) ------
    // A replica counts as device resident everywhere above (load, device_resident,
    // copy_device_resident, acquire_prefill), while its RAM copy stays host resident.
    // tier_usage, saved_state and device_capacity_bytes describe the two owning tiers only.
    bool kv_tails_enabled() const noexcept;
    // Once, before any reservation, with this device's append-only compressed banks (they must
    // outlive the lending). The banks must already be cleared: a clear destroys replicas.
    void attach_kv_tails(std::span<const CompressedKvBank> banks, std::uint32_t capacity);
    // Before any work of a pass that writes rows of positions below `end` is enqueued, drafts
    // included. Waits for this residency's stream when a replica has to go.
    void reserve_kv_positions(std::uint32_t end);
    // Before a bank is cleared or written as a whole. The slots are not lent again.
    void retire_kv_tails();
    // Copies the highest-ranked experts of the local RAM tier that are not in VRAM into the empty
    // slots; returns how many. An explicit placement like warm_start, so the prompt phase does
    // not block it; call it between passes. max_seconds is checked before each upload.
    std::uint32_t fill_kv_tails(std::uint32_t max_uploads, double max_seconds);
    KvTailStats kv_tail_stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::deepseek_v41

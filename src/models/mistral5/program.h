// Mistral 5 on the GPU: one sequence, one token per step (stage 1 of the port).
//
// Correctness first: every dense product is ops::projection_fp32 over the weights as stored,
// activations stay FP32, the router and the index top-k are resolved on the host, and routed
// experts are uploaded on demand into a per-device cache. Prefill is this step repeated.
#pragma once

#include "models/mistral5/model.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::mistral5 {

struct DecodeOptions {
    bool overlap_cpu = false;
    bool fast_router = false;
    bool short_tiles = false;
    bool overlap_warm = false;
    bool group_experts = false;
    bool early_mixer = false;
    bool flush_lane = false;
    bool candidate_q8 = false;
    bool events = false;
    bool graph_mixer = false;
    // Test stream submission while the independent AVX2 lane is running.
    unsigned lane_fence = 0;
    bool mapped_experts = false;
    bool flush_experts = false;
    bool merge_experts = false;
    bool active_lane = false;
    bool graph_experts = false;
    bool threaded_experts = false;
};

struct ProgramOptions {
    std::uint32_t max_context = 4096;
    // Tokens Program::prefill advances per pass (0 or 1: one at a time). Every pass reads the
    // weights once for all its tokens; the scratch is about 650 KB of device memory per token
    // and segment on Flash.
    std::uint32_t prefill_tokens = 0;
    // Tokens one prefill forward takes (at least prefill_tokens): each block runs over the whole
    // span in chunks of prefill_tokens, so a block's non-resident experts are loaded once per span.
    std::uint32_t span_tokens = 0;
    // Static residency, prefill: a host expert routed by at least this many tokens of a pass is
    // uploaded to transient device frames for that block instead of running on the CPU.
    std::uint32_t prefill_upload_min = 3;
    // Passes of 4 or more tokens multiply on tensor cores: weights and activations rounded to
    // binary16, FP32 sums. About 5e-4 relative per product, so a prefilled state is close to, not
    // equal to, the one-token path's.
    bool tensor_prefill = false;
    // The segment that runs uploaded host experts in prefill: an index, -1 to take the one with
    // the fastest measured host link, -2 to keep every block's experts on its own segment.
    int prefill_helper = -1;
    // Prefill of several spans on two segments: the segments work at once on consecutive spans.
    bool parallel_segments = true;
    // Bytes of the experts' RAM to page-lock (0: none). Locked experts reach a device without
    // the staging copy. Host frames follow expert_priority when pinning is enabled.
    // The operating system can no longer page them out.
    std::uint64_t pinned_expert_bytes = 0;
    // Device bytes for cached routed experts, per segment.
    std::uint64_t expert_cache_bytes = 1ULL << 30;
    // Optional per-segment budgets; a segment without an entry uses expert_cache_bytes.
    // kAllFree: whatever the device has free once the context caches exist, minus the segment's
    // entry in segment_reserve_bytes (1 GiB without one).
    static constexpr std::uint64_t kAllFree = ~0ULL;
    std::vector<std::uint64_t> segment_cache_bytes;
    // Optional reproducible slot counts, checked against free memory after
    // the configured reserve. Never consume desktop headroom to meet a cap.
    std::vector<std::size_t> fixed_slots;
    std::vector<std::uint64_t> segment_reserve_bytes;
    // Attention keys, values and index keys kept as FP16 rows instead of FP32: 15.4 KB instead
    // of 30.7 KB of device memory per context row on Flash.
    bool half_caches = false;
    std::uint32_t nano_kv_slots = 0; // optional temporary experts in unused INT8 rows
    bool int8_caches = false; // Nano only, mutually exclusive with half_caches
    // Host-RAM tier: once a segment's device cache is full, further experts are computed on the
    // CPU straight from the mapped GGUF (AVX2 lane) instead of evicting and uploading.
    // Synchronise around every projection and report time per kind (slow; diagnosis only).
    bool profile         = false;
    // Model-owned one-token kernels for Q8_0 and FP32 matrices instead of ops::projection_fp32.
    bool fast_matvec     = true;
    bool nano_local_cache = false;
    bool nano_stripe_cache = false;
    std::uint32_t nano_local_limit = 0;
    int nano_expert_device = -1; // Fixed-placement Nano only, separate from a single dense device
    int nano_fp4_terms = 0; // 0: exact SIMT, 2 or 8: residual NVFP4 MMA for resident expert decode
    bool overlap_nano_experts = false;
    bool four_row_verification = false;
    bool paired_verification = false; // reserve rollback buffers before sizing the expert cache
    bool cpu_experts     = false;
    unsigned cpu_workers = 11;
    // Static residency (implies the CPU lane): at construction each segment's device cache is
    // filled with routed experts and every other expert is read into process RAM with large
    // unbuffered reads. Nothing is read from the file while generating.
    bool host_experts = false;
    // Static residency: experts to put on the devices, most wanted first, as (block << 32) | id.
    // Slots the list leaves free are filled in block and expert order.
    std::vector<std::uint64_t> expert_priority;
    // Static residency, warming: after each token up to this many experts per segment that ran
    // on the CPU and are used more than the segment's coldest device experts change places with
    // them (0 = the placement never changes).
    std::uint32_t expert_swaps_per_token = 0;
};

struct ProgramCounters {
    std::size_t borrowed_slots = 0;
    std::uint64_t kv_reloads = 0;
    std::uint64_t tokens = 0, expert_hits = 0, expert_misses = 0, expert_bytes_read = 0, cpu_experts = 0;
    std::uint64_t host_bytes = 0, device_expert_bytes = 0; // static residency
    std::uint64_t pinned_expert_bytes = 0;                 // of host_bytes, page-locked
    std::vector<double> link_gib_per_second;               // per segment, when the helper was measured
    std::uint64_t uploaded_experts = 0;                    // prefill: host experts run from transient frames
    std::uint64_t direct_uploads = 0;                      // subset sent directly from registered RAM
    double upload_seconds = 0;
    std::uint64_t expert_swaps = 0;                        // warming exchanges
    std::uint64_t device_cache_bytes = 0;                  // expert slots allocated on the devices
    double residency_seconds = 0;
    std::uint64_t grouped_experts = 0, expert_groups = 0;
    double warm_async_seconds = 0; // first segment background promotion work
    double warm_wait_seconds = 0; // inline exchanges and final wait for asynchronous exchanges
    double lane_fence_seconds = 0;
    double cpu_join_seconds = 0; // decode wall time waiting for the host expert result
    double cpu_seconds = 0, route_wait_seconds = 0; // CPU lane; waiting for router logits
};

class Program {
public:
    Program(const Model& model, std::span<DeviceContext* const> devices, ProgramOptions options = {});
    ~Program();

    // Advances by one token. `hidden` receives the normed final state, `logits` the vocabulary
    // logits; either may be null (the output head is skipped without `logits`).
    void step(std::int32_t token, std::vector<float>* hidden, std::vector<float>* logits, DecodeOptions decode = {});
    // Advances by all of `tokens` without outputs, prefill_tokens at a time: the same state as
    // calling step for each, up to FP32 rounding (sums are associated differently).
    // A nonzero span_limit can shorten spans within the allocated capacity.
    void prefill(std::span<const std::int32_t> tokens, std::size_t span_limit = 0);
    // Greedy verification with fixed host/device placement. Always commit token,
    // and commit draft only if the first row predicts it. Return the last committed row.
    bool verify_pair(std::int32_t token, std::int32_t draft, std::vector<float>& hidden, std::vector<float>& logits,
                     std::vector<float>& first_hidden, DecodeOptions decode, std::int32_t* rejected_successor = nullptr);
    // Anchor followed by 1..3 proposals. Returns the committed row count, including
    // the anchor, and the corresponding hidden rows plus final target logits.
    std::size_t window_limit() const;
    // With greedy_pick the full vocabulary stays on device and logits is cleared.
    std::size_t verify_window(std::span<const std::int32_t> tokens, std::vector<float>& rows,
                              std::vector<float>& logits, DecodeOptions decode,
                              std::int32_t* rejected_successor = nullptr, std::int32_t* greedy_pick = nullptr);
    // One in-process prefix checkpoint with fixed expert placement. The KV
    // prefix stays resident. reset() invalidates the checkpoint.
    void save_prefix();
    void restore_prefix();
    std::vector<std::size_t> resident_slots() const;
    // Promote from committed routing history between turns. Invalidates the prefix.
    std::uint64_t warm_turn(std::uint32_t swaps_per_segment);
    // Give KV rows priority over borrowed expert storage. Monotonic over the program lifetime.
    void reserve_rows(std::size_t rows);
    void reset();
    // Reads every routed expert of the mapped GGUF into RAM with large sequential reads (the
    // host tier would otherwise fault them in piecemeal while generating). Blocking; returns the
    // bytes covered. `threads` reads overlap on the device.
    std::uint64_t prefetch_experts(unsigned threads = 4);
    [[nodiscard]] std::uint32_t position() const noexcept;
    [[nodiscard]] const ProgramCounters& counters() const noexcept;
    // With ProgramOptions::profile: seconds and calls per projection kind since construction.
    [[nodiscard]] std::vector<std::pair<std::string, std::pair<double, std::uint64_t>>> profile() const;
    // Routed experts of each MoE block for the last token, in rank order.
    [[nodiscard]] const std::vector<std::vector<std::uint32_t>>& routed() const noexcept;
    // How often each expert was routed since construction: [blocks][experts], row-major.
    [[nodiscard]] std::span<const std::uint32_t> route_counts() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::mistral5

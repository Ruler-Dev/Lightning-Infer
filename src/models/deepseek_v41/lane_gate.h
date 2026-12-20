#pragma once

// Sync-lean decode (ProgramToggles::sync_lean, INFERNIX_DEEPSEEK_SYNC_LEAN): a device-side gate
// for the CPU lane. The host enqueues a one-thread kernel that polls a pinned host word (mapped,
// read with system-scope acquire loads) until it reaches a sequence number; the CPU lane publishes
// that number (release store) after it wrote its outputs to pinned memory. Work enqueued behind
// the gate (the upload of the CPU outputs, the combine, the next layer) therefore starts as soon
// as the lane is done, without the host thread waiting for the lane.
//
// Safety: the kernel gives up after `timeout_ns` (WDDM would reset a device whose kernel runs for
// ~2 s) and then stores the sequence number into `timeout_word` (pinned, mapped); the host checks
// that word when it joins the lane and fails the step instead of using unfinished outputs.

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <string>

namespace infernix::models::deepseek_v41 {

// Pinned host words of one gate (allocated by the caller with cudaMallocHost; one cache line each
// so the polled word does not share a line with the lane's outputs).
struct alignas(64) LaneGateWords {
    std::uint32_t published = 0; // last sequence number published by the lane
    std::uint32_t pad0[15]{};
    std::uint32_t timed_out = 0; // sequence number of a gate that timed out (0: none)
    std::uint32_t pad1[15]{};
};

// Sequence numbers wrap; `published` has reached `sequence` when the signed distance is >= 0.
constexpr bool lane_gate_reached(std::uint32_t published, std::uint32_t sequence) noexcept {
    return static_cast<std::int32_t>(published - sequence) >= 0;
}

// Lane side: publishes `sequence` after every earlier write of this thread (release).
inline void lane_gate_publish(LaneGateWords& words, std::uint32_t sequence) noexcept {
    std::atomic_ref<std::uint32_t>(words.published).store(sequence, std::memory_order_release);
}

inline std::uint32_t lane_gate_published(LaneGateWords& words) noexcept {
    return std::atomic_ref<std::uint32_t>(words.published).load(std::memory_order_acquire);
}

inline std::uint32_t lane_gate_timed_out(LaneGateWords& words) noexcept {
    return std::atomic_ref<std::uint32_t>(words.timed_out).load(std::memory_order_acquire);
}

// The device alias of pinned (cudaMallocHost) host words on the current device (throws when the
// memory is not mapped).
LaneGateWords* lane_gate_device_alias(LaneGateWords* host_words);

// One-time check on `stream` (synchronizes it; no lane job may be running): an open gate passes
// and a closed one holds the stream until its (3 ms) timeout and reports it. Returns an empty
// string when the gate works on this device, otherwise what failed.
std::string lane_gate_self_test(LaneGateWords* host_words, LaneGateWords* device_words,
                                cudaStream_t stream);

// Enqueues the gate on `stream`; `device_words` from lane_gate_device_alias.
void enqueue_lane_gate(LaneGateWords* device_words, std::uint32_t sequence,
                       std::uint64_t timeout_ns, cudaStream_t stream);

} // namespace infernix::models::deepseek_v41

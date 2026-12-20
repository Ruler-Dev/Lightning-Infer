#pragma once

// Batched DSpark verification with truncation (Program::verify_columns / retain_verified).
// Host-only helpers of program.cpp, free of CUDA so they can be unit tested.
//
// A verification pass feeds n columns at positions [begin, begin + n). Keeping the first `keep`
// columns afterwards must leave exactly the state that feeding those `keep` tokens alone leaves.
// The cross-token state of a segment and how each part is rolled back:
//   - sliding-window KV rings (slot = position % window): the slots of the discarded positions
//     are restored from a copy taken before the pass (ring_spans gives the contiguous slot runs);
//   - ratio-2 compressor tails (slot = position % 2): a copy of both tail planes is taken after
//     every column but the last (stream-ordered after that column's compressor), and the copy
//     after column keep - 1 is written back;
//   - compressed latent / indexer rows: append-only by row; a row emitted by a discarded position
//     is rewritten when that position is computed again, before any read of it;
//   - Engram n-gram history (host): the history after each column is kept;
//   - DSpark taps (host): the taps of discarded positions are erased.
// Everything else (residual carry, routing ids, metadata words, Engram row hashes) is per token.

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace infernix::models::deepseek_v41 {

// At most 1 anchor + 5 drafts.
inline constexpr std::uint32_t verification_max_columns = 6;

// A contiguous run of ring slots: positions [begin + offset, begin + offset + count) live in
// slots [slot, slot + count).
struct RingSpan {
    std::uint32_t slot = 0, count = 0, offset = 0;
    bool operator==(const RingSpan&) const = default;
};

// The slot runs of positions [begin, begin + count) in a ring of `ring` slots (at most two runs
// when count <= ring). count == 0 gives no run.
inline std::vector<RingSpan> ring_spans(std::uint64_t begin, std::uint32_t count,
                                        std::uint32_t ring) {
    if (!ring || count > ring) {
        throw std::invalid_argument("DeepSeek verification undo: ring extent");
    }
    std::vector<RingSpan> spans;
    std::uint32_t offset = 0;
    while (offset < count) {
        const auto slot = static_cast<std::uint32_t>((begin + offset) % ring);
        const auto run  = (std::min)(count - offset, ring - slot);
        spans.push_back({slot, run, offset});
        offset += run;
    }
    return spans;
}

// The verification columns whose state a later retain_verified may need: the tail copy taken
// after column `column` of an n-column pass is needed only when a strict prefix can be kept.
inline bool verification_tail_snapshot(std::uint32_t column, std::uint32_t columns) noexcept {
    return column + 1 < columns;
}

// Validates a retain request against the recorded pass.
inline void check_verification_retain(std::uint32_t keep, std::uint32_t columns, bool recorded) {
    if (!recorded || !keep || keep > columns || columns > verification_max_columns) {
        throw std::invalid_argument(
            "DeepSeek verify: retain needs 1..n columns of the last recorded verification");
    }
}

} // namespace infernix::models::deepseek_v41

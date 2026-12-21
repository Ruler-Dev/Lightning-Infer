#pragma once

// Expert slots lent from the unwritten tails of the compressed KV banks (core/kv_expert_slots.h).
// Host-only geometry: Program owns routing, device ordering and the clearing of the banks.
//
// Only the append-only banks of a KV source layer (latents, index keys) may be lent. After
// `fed_end` tokens such a bank holds rows [0, fed_end / ratio), and no kernel reads past them.
// Sliding windows, compressor tails, DSpark rings and verification undo buffers wrap or are
// rewritten in place: they must never be described as a CompressedKvBank. The size check below
// cannot recognize a ring that happens to have `capacity` rows.

#include "core/kv_expert_slots.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models::deepseek_v41 {

// One append-only compressed bank on one device. Never a ring, tail or undo buffer.
struct CompressedKvBank {
    std::byte* data     = nullptr;
    std::size_t bytes   = 0; // exactly capacity * stride
    std::size_t stride  = 0; // bytes per row
    std::uint32_t ratio = 0; // 1 or 2
};

// Largest fed-token count (exclusive end) that leaves rows >= first_row unwritten: a row
// completes on the last token of its group, so fed_end / ratio <= first_row holds up to
// first_row * ratio + ratio - 1. A Program never feeds past `capacity`, which caps the result.
constexpr std::uint32_t kv_safe_tokens(std::size_t first_row, std::uint32_t ratio,
                                       std::uint32_t capacity) {
    if (ratio != 1 && ratio != 2) {
        throw std::invalid_argument("DeepSeek KV expert layout: compression ratio");
    }
    if (first_row >= capacity) { return capacity; }
    const auto tokens = std::uint64_t(first_row) * ratio + ratio - 1;
    return static_cast<std::uint32_t>((std::min)(tokens, std::uint64_t(capacity)));
}

// Slots of ONE device, longest-lived first. In the result, KvExpertSlot::safe_rows holds
// TOKENS: reserve with reserve_kv_tokens, never with a row count. limit == 0 (lending off)
// returns an empty list without looking at the banks.
inline std::vector<KvExpertSlot> kv_expert_layout(std::span<const CompressedKvBank> banks,
                                                  std::uint32_t capacity, std::size_t slot_bytes,
                                                  std::size_t limit) {
    std::vector<KvExpertSlot> slots;
    if (!limit) { return slots; }
    const auto address = [](const CompressedKvBank& bank) {
        return reinterpret_cast<std::uintptr_t>(bank.data);
    };
    for (std::size_t index = 0; index < banks.size(); ++index) {
        const auto& bank = banks[index];
        if (!bank.data || address(bank) % 256 || !bank.stride || bank.bytes % bank.stride ||
            bank.bytes / bank.stride != capacity) {
            throw std::invalid_argument("DeepSeek KV expert layout: malformed compressed bank");
        }
        for (const auto& other : banks.first(index)) {
            if (address(bank) < address(other) + other.bytes &&
                address(other) < address(bank) + bank.bytes) {
                throw std::invalid_argument("DeepSeek KV expert layout: overlapping banks");
            }
        }
        const auto first = slots.size();
        append_kv_slots(slots, bank.data, bank.bytes, bank.stride, slot_bytes);
        for (auto slot = first; slot < slots.size(); ++slot) {
            slots[slot].safe_rows = kv_safe_tokens(slots[slot].safe_rows, bank.ratio, capacity);
        }
    }
    rank_kv_slots(slots, limit);
    return slots;
}

// Call before any write of a pass that feeds tokens up to fed_end, drafts included. Keeping
// fewer tokens afterwards never lends a slot again. `retire` switches the expert's routing and
// finishes the device work that reads the slot; if it throws, the slot stays in the list.
template <class Retire>
void reserve_kv_tokens(std::vector<KvExpertSlot>& slots, std::uint32_t fed_end, Retire retire) {
    reserve_kv_rows(slots, fed_end, std::move(retire));
}

// Bytes from the bank start to its first lent slot: the only range reset/restore may clear.
// The whole bank once none of its slots is lent.
inline std::size_t kv_clearable_bytes(const CompressedKvBank& bank,
                                      std::span<const KvExpertSlot> slots) {
    const auto begin = reinterpret_cast<std::uintptr_t>(bank.data);
    auto clearable   = bank.bytes;
    for (const auto& slot : slots) {
        const auto at = reinterpret_cast<std::uintptr_t>(slot.address);
        if (at >= begin && at - begin < clearable) { clearable = at - begin; }
    }
    return clearable;
}

} // namespace infernix::models::deepseek_v41

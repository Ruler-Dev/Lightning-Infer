#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>
#include <stdexcept>

namespace infernix {

// Each expert occupies an aligned interval wholly inside one cache.
// A cache with R live rows can retain a slot iff R <= safe_rows.
struct KvExpertSlot {
    std::byte* address;
    std::size_t safe_rows;
    int backup = 0; // opaque host reference owned by the model
};

inline void append_kv_slots(std::vector<KvExpertSlot>& slots, std::byte* data,
                            std::size_t bytes, std::size_t stride, std::size_t slot_bytes) {
    if (!stride || !slot_bytes || slot_bytes % 256 || (!data && bytes))
        throw std::invalid_argument("invalid KV expert slot geometry");
    const auto aligned_end = bytes / 256 * 256;
    for (auto end = aligned_end; end >= slot_bytes; end -= slot_bytes) {
        const auto start = end - slot_bytes;
        slots.push_back({data + start, start / stride});
    }
}

// Most popular experts survive the longest. Preserve the order of buffers on ties.
inline void rank_kv_slots(std::vector<KvExpertSlot>& slots, std::size_t limit) {
    std::stable_sort(slots.begin(), slots.end(), [](const auto& a, const auto& b) {
        return a.safe_rows > b.safe_rows;
    });
    if (slots.size() > limit) slots.resize(limit);
}

// Adapters with compressed rows must convert safe_rows to their logical
// position limit before ranking. Never lend circular or non-prefix buffers.
// Caller fences earlier users and switches routing before reusing the range.
template<class Retire>
inline void reserve_kv_rows(std::vector<KvExpertSlot>& slots, std::size_t rows, Retire retire) {
    while (!slots.empty() && rows > slots.back().safe_rows) {
        retire(slots.back());
        slots.pop_back();
    }
}

} // namespace infernix

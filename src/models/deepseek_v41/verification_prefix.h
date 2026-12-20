#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::models::deepseek_v41 {

class VerificationPrefixMetadata {
public:
    static constexpr std::size_t maximum_columns = 5;
    static constexpr std::size_t words = 16;
    static constexpr std::size_t bytes = words * sizeof(std::int32_t);

    void record(std::size_t column, std::size_t word, std::int32_t value) {
        if (column >= maximum_columns || word >= words) {
            throw std::out_of_range("DeepSeek verify metadata: invalid scalar boundary");
        }
        values_[column][word] = value;
        masks_[column] |= std::uint32_t(1) << word;
    }

    std::array<std::byte, bytes> prefix(std::span<const std::byte> base,
                                       std::size_t count) const {
        if (base.size() != bytes || count > maximum_columns) {
            throw std::invalid_argument("DeepSeek verify metadata: invalid prefix extent");
        }
        std::array<std::byte, bytes> result;
        std::memcpy(result.data(), base.data(), bytes);
        for (std::size_t column = 0; column < count; ++column) {
            for (std::size_t word = 0; word < words; ++word) {
                if (masks_[column] & (std::uint32_t(1) << word)) {
                    std::memcpy(result.data() + word * sizeof(std::int32_t),
                                &values_[column][word], sizeof(std::int32_t));
                }
            }
        }
        return result;
    }

private:
    std::array<std::array<std::int32_t, words>, maximum_columns> values_{};
    std::array<std::uint32_t, maximum_columns> masks_{};
};

template <typename Tap>
void merge_verification_prefix_taps(std::vector<Tap>& base, std::span<const Tap> completed,
                                     std::uint32_t begin, std::size_t prefix,
                                     std::size_t capacity) {
    if (!capacity || base.size() > capacity ||
        prefix > VerificationPrefixMetadata::maximum_columns ||
        std::any_of(base.begin(), base.end(),
                    [&](const auto& tap) { return tap.position >= begin; })) {
        throw std::invalid_argument("DeepSeek verify taps: invalid base history");
    }
    for (std::size_t column = 0; column < prefix; ++column) {
        const auto position = std::uint64_t(begin) + column;
        const auto found = std::find_if(completed.begin(), completed.end(),
            [&](const auto& tap) { return tap.position == position; });
        if (found == completed.end()) {
            throw std::logic_error("DeepSeek verify taps: missing accepted boundary");
        }
        if (base.size() == capacity) { base.erase(base.begin()); }
        base.push_back(*found);
    }
}

}

/* Adapted from ninfer-all 7c80f1553e41c207eff762073f74822accdc832b,
 * src/models/deepseek_v41/engram.{h,cpp}, Apache-2.0 (repository LICENSE).
 * Lightning-Infer changes: checked geometry, caller-owned bounded history,
 * exact output spans and layer-local rows into the original external GGUF tables.
 */
#include "models/deepseek_v41/engram_hash.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace infernix::models::deepseek_v41 {

EngramHasher::EngramHasher(const EngramHash& hash, std::vector<std::int32_t> token_map)
    : hash_(hash), token_map_(std::move(token_map)) {
    if (hash_.ngram_size < 2 || hash_.ngram_size > 9 || !hash_.heads ||
        hash_.heads > std::numeric_limits<std::uint32_t>::max() / (hash_.ngram_size - 1) ||
        hash_.pad_id < 0 || token_map_.empty() || hash_.layers.empty() ||
        hash_.layer_rows.size() != hash_.layers.size() ||
        hash_.multipliers.size() != hash_.layers.size() ||
        hash_.primes.size() != hash_.layers.size() || hash_.offsets.size() != hash_.layers.size()) {
        throw std::invalid_argument(
            "Engram hash requires complete positive geometry and token map");
    }
    largest_id_ = hash_.pad_id;
    for (const auto id : token_map_) {
        if (id < 0) {
            throw std::invalid_argument("Engram compressed token ids must be nonnegative");
        }
        largest_id_ = std::max(largest_id_, id);
    }
    const auto columns = hash_.columns();
    if (hash_.layers.size() > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::overflow_error("Engram rows per token overflow size_t");
    }
    for (std::size_t layer = 0; layer < hash_.layers.size(); ++layer) {
        if ((layer && hash_.layers[layer] <= hash_.layers[layer - 1]) ||
            hash_.multipliers[layer].size() != hash_.ngram_size ||
            hash_.primes[layer].size() != columns || hash_.offsets[layer].size() != columns) {
            throw std::invalid_argument("Engram hash layer arrays differ from configured geometry");
        }
        for (const auto multiplier : hash_.multipliers[layer]) {
            if (!multiplier ||
                (largest_id_ &&
                 multiplier > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) /
                                  largest_id_)) {
                throw std::invalid_argument("Engram hash products must remain below 2^63");
            }
        }
        for (std::uint32_t column = 0; column < columns; ++column) {
            const auto offset = hash_.offsets[layer][column];
            const auto prime  = hash_.primes[layer][column];
            if (!prime || offset > hash_.layer_rows[layer] ||
                prime > hash_.layer_rows[layer] - offset) {
                throw std::invalid_argument("Engram hash column exceeds its original table");
            }
        }
    }
}

std::size_t EngramHasher::rows_per_token() const noexcept {
    return hash_.layers.size() * hash_.columns();
}

std::int32_t EngramHasher::compressed(std::int32_t token) const {
    if (token < 0 || static_cast<std::size_t>(token) >= token_map_.size()) {
        throw std::out_of_range("Engram token is outside the configured token map");
    }
    return token_map_[static_cast<std::size_t>(token)];
}

void EngramHasher::rows(History& history, std::span<const std::int32_t> tokens,
                        std::span<std::uint64_t> local_rows, bool advance) const {
    const auto stride = rows_per_token();
    if (local_rows.size() % stride || local_rows.size() / stride != tokens.size() ||
        history.count >= hash_.ngram_size) {
        throw std::invalid_argument("Engram rows require exact output size and bounded history");
    }
    for (std::uint32_t index = 0; index < history.count; ++index) {
        if (history.ids[index] < 0 || history.ids[index] > largest_id_) {
            throw std::invalid_argument("Engram history contains an invalid compressed token");
        }
    }
    auto working = history;
    std::array<std::uint64_t, 9> window;
    for (std::size_t token = 0; token < tokens.size(); ++token) {
        window[0] = static_cast<std::uint64_t>(compressed(tokens[token]));
        for (std::uint32_t distance = 1; distance < hash_.ngram_size; ++distance) {
            window[distance] =
                distance <= working.count ? working.ids[working.count - distance] : hash_.pad_id;
        }
        for (std::size_t layer = 0; layer < hash_.layers.size(); ++layer) {
            auto rolling = window[0] * hash_.multipliers[layer][0];
            for (std::uint32_t distance = 1; distance < hash_.ngram_size; ++distance) {
                rolling ^= window[distance] * hash_.multipliers[layer][distance];
                for (std::uint32_t head = 0; head < hash_.heads; ++head) {
                    const auto column = (distance - 1) * hash_.heads + head;
                    local_rows[token * stride + layer * hash_.columns() + column] =
                        hash_.offsets[layer][column] + rolling % hash_.primes[layer][column];
                }
            }
        }
        const auto keep = hash_.ngram_size - 1;
        if (working.count == keep) {
            std::copy(working.ids.begin() + 1, working.ids.begin() + keep, working.ids.begin());
        } else {
            ++working.count;
        }
        working.ids[working.count - 1] = static_cast<std::int32_t>(window[0]);
    }
    if (advance) { history = working; }
}

}

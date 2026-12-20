#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace infernix::models::mistral5 {

// Only index committed tokens. Match the longest suffix among the eight
// most recent occurrences of its last two tokens, with recency breaking ties.
// Each index entry points at an already observed continuation.
class PromptLookup {
    struct Recent {
        std::array<std::size_t, 8> pos{};
        std::size_t count = 0;
    };
    std::vector<std::int32_t> history_;
    std::unordered_map<std::uint64_t, Recent> index_;

    std::uint64_t key() const {
        const auto n = history_.size();
        return (std::uint64_t(std::uint32_t(history_[n - 2])) << 32) | std::uint32_t(history_[n - 1]);
    }

public:
    void append(std::int32_t token) {
        if (history_.size() >= 2) {
            auto& recent = index_[key()];
            recent.pos[recent.count++ % recent.pos.size()] = history_.size();
        }
        history_.push_back(token);
    }

    struct Match {
        std::size_t length = 0;
        std::span<const std::int32_t> continuation; // valid until append
    };

    Match lookup() const {
        const auto n = history_.size();
        if (n < 3) { return {}; }
        const auto it = index_.find(key());
        if (it == index_.end()) { return {}; }
        const auto& recent = it->second;
        Match best;
        for (std::size_t i = 0; i < std::min(recent.count, recent.pos.size()); ++i) {
            const auto end = recent.pos[(recent.count - i - 1) % recent.pos.size()];
            std::size_t length = 2;
            while (length < end && length < 64 && history_[n - 1 - length] == history_[end - 1 - length]) {
                ++length;
            }
            if (length > best.length) {
                best = {length, std::span<const std::int32_t>(history_).subspan(end)};
            }
        }
        return best;
    }
};

} // namespace infernix::models::mistral5

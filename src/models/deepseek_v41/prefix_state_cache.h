#pragma once

#include "runtime/engine/context_cache/prefix_index.h"
#include "runtime/engine/context_cache/types.h"
#include "runtime/prefix_cache/block_hash.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models::deepseek_v41 {

struct PrefixStateCacheStats {
    std::uint64_t hits = 0, misses = 0, captured = 0, evicted = 0, bytes = 0;
    std::size_t entries = 0;
};

template <class State>
class PrefixStateCache {
public:
    struct Match {
        State state;
        std::uint32_t reused_tokens;
    };

    using LookupHash = std::uint64_t (*)(std::uint64_t, std::span<const std::int32_t>,
                                        std::uint64_t) noexcept;

    PrefixStateCache(std::uint64_t max_bytes, std::size_t max_entries,
                     LookupHash hash = runtime::prefix_cache::block_lookup_hash)
        : max_bytes_(max_bytes), max_entries_(max_entries), hash_(hash) {
        if (!hash_) { throw std::invalid_argument("DeepSeek prefix cache: null lookup hash"); }
    }

    PrefixStateCache(const PrefixStateCache&) = delete;
    PrefixStateCache& operator=(const PrefixStateCache&) = delete;

    bool capture(std::span<const std::int32_t> tokens, const State& state,
                 std::uint64_t domain = 0) {
        if (!max_entries_ || !max_bytes_ || !valid_tokens(tokens) ||
            state.position() != tokens.size() || !state.bytes() ||
            last_handle_ == (std::numeric_limits<std::uint64_t>::max)()) {
            return false;
        }
        const auto charge = charged_bytes(tokens.size(), state.bytes());
        if (!charge) { return false; }
        auto prepared = std::make_unique<Entry>(state);
        if (prepared->state.position() != tokens.size() || prepared->state.bytes() != state.bytes()) {
            return false;
        }
        prepared->tokens.assign(tokens.begin(), tokens.end());
        prepared->domain    = domain;
        prepared->path = hash_path(tokens);
        prepared->charge = *charge;
        const auto frontier = static_cast<std::uint32_t>(tokens.size());
        const LookupBase base{tokens, prepared->path, {frontier}};
        for (const auto handle : index_.matches(*this, base)) {
            const auto found = entries_.find(handle);
            if (found != entries_.end() && found->second->domain == domain &&
                found->second->tokens == prepared->tokens) {
                return false;
            }
        }
        const auto handle = ++last_handle_;
        const auto inserted = entries_.emplace(handle, std::move(prepared)).first;
        try {
            index_.insert(*this, handle, frontier);
        } catch (...) {
            index_.erase(handle);
            entries_.erase(inserted);
            throw;
        }
        while (entries_.size() > max_entries_ || stats_.bytes > max_bytes_ - *charge) {
            auto victim = entries_.end();
            for (auto current = entries_.begin(); current != entries_.end(); ++current) {
                if (current->first == handle) { continue; }
                if (victim == entries_.end() || less_retained(*current, *victim)) {
                    victim = current;
                }
            }
            index_.erase(victim->first);
            stats_.bytes -= victim->second->charge;
            entries_.erase(victim);
            increment(stats_.evicted);
        }
        stats_.bytes += *charge;
        stats_.entries = entries_.size();
        increment(stats_.captured);
        return true;
    }

    [[nodiscard]] std::optional<Match> lookup(std::span<const std::int32_t> prompt,
                                              std::uint64_t domain = 0) {
        if (prompt.size() <= 1 || !valid_tokens(prompt) || entries_.empty()) {
            increment(stats_.misses);
            return std::nullopt;
        }
        std::uint32_t frontier = 0;
        for (const auto& [handle, entry] : entries_) {
            if (entry->domain != domain) { continue; }
            frontier = (std::max)(frontier, static_cast<std::uint32_t>(entry->tokens.size()));
        }
        frontier = (std::min)(frontier, static_cast<std::uint32_t>(prompt.size() - 1));
        if (!frontier) {
            increment(stats_.misses);
            return std::nullopt;
        }
        const auto path = hash_path(prompt.first(frontier));
        const LookupBase base{prompt, path, {frontier}};
        auto best = entries_.end();
        for (const auto handle : index_.matches(*this, base)) {
            const auto found = entries_.find(handle);
            if (found == entries_.end() || found->second->domain != domain) { continue; }
            const auto& tokens = found->second->tokens;
            if (tokens.size() > frontier ||
                !std::equal(tokens.begin(), tokens.end(), prompt.begin())) {
                continue;
            }
            if (best == entries_.end() || tokens.size() > best->second->tokens.size()) {
                best = found;
            }
        }
        if (best == entries_.end()) {
            increment(stats_.misses);
            return std::nullopt;
        }
        std::optional<Match> result(std::in_place, Match{
            best->second->state, static_cast<std::uint32_t>(best->second->tokens.size())});
        increment(clock_);
        best->second->priority = {.reused = true, .last_demand = clock_};
        increment(stats_.hits);
        return result;
    }

    void clear() noexcept {
        index_.clear();
        entries_.clear();
        stats_.bytes = 0;
        stats_.entries = 0;
    }

    [[nodiscard]] PrefixStateCacheStats stats() const noexcept { return stats_; }

private:
    struct Entry {
        explicit Entry(const State& protected_state) : state(protected_state) {}
        State state;
        std::uint64_t domain = 0;
        std::vector<std::int32_t> tokens;
        std::vector<std::uint64_t> path;
        std::uint64_t charge = 0;
        runtime::CacheRetentionPriority priority;
    };

    struct IndexKey {
        std::uint64_t hash;
        std::span<const std::int32_t> tokens;
        bool operator==(const IndexKey& other) const noexcept {
            return hash == other.hash && tokens.size() == other.tokens.size() &&
                   std::equal(tokens.begin(), tokens.end(), other.tokens.begin());
        }
    };

    struct LookupBase {
        struct Summary { std::uint32_t prompt_tokens; };
        std::span<const std::int32_t> tokens;
        std::span<const std::uint64_t> path;
        Summary bounds;
        [[nodiscard]] Summary summary() const noexcept { return bounds; }
        [[nodiscard]] std::optional<IndexKey> prefix_shortlist_key(std::uint32_t frontier) const {
            if (!frontier || frontier >= path.size()) { return std::nullopt; }
            return IndexKey{path[frontier], tokens.first(frontier)};
        }
    };

    struct IndexTraits {
        using CheckpointHandle = std::uint64_t;
        using Program = PrefixStateCache;
        using RequestBasePlan = LookupBase;
    };

    friend class runtime::PrefixIndex<IndexTraits>;

    [[nodiscard]] IndexKey checkpoint_key(std::uint64_t handle, std::uint32_t frontier) const {
        const auto found = entries_.find(handle);
        if (found == entries_.end() || !frontier || frontier >= found->second->path.size()) {
            throw std::logic_error("DeepSeek prefix cache: stale handle or invalid frontier");
        }
        return {found->second->path[frontier],
                std::span<const std::int32_t>(found->second->tokens).first(frontier)};
    }

    static bool valid_tokens(std::span<const std::int32_t> tokens) noexcept {
        return !tokens.empty() && tokens.size() <= (std::numeric_limits<std::uint32_t>::max)() &&
               tokens.size() < (std::numeric_limits<std::size_t>::max)() &&
               std::all_of(tokens.begin(), tokens.end(), [](auto token) { return token >= 0; });
    }

    [[nodiscard]] std::optional<std::uint64_t> charged_bytes(std::size_t tokens,
                                                           std::uint64_t state_bytes) const {
        if (state_bytes > max_bytes_) { return std::nullopt; }
        const auto identity_bytes = std::uint64_t(tokens) * sizeof(std::int32_t) +
                                    (std::uint64_t(tokens) + 1) * sizeof(std::uint64_t);
        if (identity_bytes > max_bytes_ - state_bytes) { return std::nullopt; }
        return state_bytes + identity_bytes;
    }

    [[nodiscard]] std::vector<std::uint64_t>
    hash_path(std::span<const std::int32_t> tokens) const {
        std::vector<std::uint64_t> path(tokens.size() + 1);
        path[0] = runtime::prefix_cache::kRootLookupHash;
        for (std::size_t index = 0; index < tokens.size(); ++index) {
            path[index + 1] = hash_(path[index], tokens.subspan(index, 1), 0);
        }
        return path;
    }

    using Entries = std::map<std::uint64_t, std::unique_ptr<Entry>>;

    static bool less_retained(const typename Entries::value_type& left,
                              const typename Entries::value_type& right) noexcept {
        const auto& first = left.second->priority;
        const auto& second = right.second->priority;
        if (first.reused != second.reused) { return !first.reused; }
        if (first.reused && first.last_demand != second.last_demand) {
            return first.last_demand < second.last_demand;
        }
        return left.first < right.first;
    }

    static void increment(std::uint64_t& value) noexcept {
        if (value != (std::numeric_limits<std::uint64_t>::max)()) { ++value; }
    }

    std::uint64_t max_bytes_;
    std::size_t max_entries_;
    LookupHash hash_;
    std::uint64_t last_handle_ = 0, clock_ = 0;
    PrefixStateCacheStats stats_;
    Entries entries_;
    runtime::PrefixIndex<IndexTraits> index_;
};

}

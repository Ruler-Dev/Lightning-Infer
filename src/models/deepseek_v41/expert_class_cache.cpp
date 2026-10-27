#include "models/deepseek_v41/expert_class_cache.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace infernix::models::deepseek_v41 {
std::vector<std::uint64_t> plan_expert_host_blocks(std::uint64_t available, std::uint64_t reserve,
                                                   std::uint64_t requested, bool automatic,
                                                   std::uint64_t useful_bytes) {
    if (reserve < (4ULL << 30) || reserve > (64ULL << 30)) {
        throw std::invalid_argument("DeepSeek pinned RAM: reserve must be 4..64 GiB");
    }
    const auto allowed = available > reserve ? available - reserve : 0;
    if (!automatic && requested > allowed) {
        throw std::invalid_argument("DeepSeek pinned RAM: requested budget consumes reserve");
    }
    const auto budget =
        automatic ? (requested ? std::min(allowed, requested) : allowed) : requested;
    auto remaining = std::min(budget, useful_bytes) / 256 * 256;
    std::vector<std::uint64_t> blocks;
    while (remaining) {
        const auto bytes = std::min<std::uint64_t>(remaining, 8ULL << 30);
        blocks.push_back(bytes);
        remaining -= bytes;
    }
    return blocks;
}

namespace {
std::uint32_t key_count(std::size_t count) {
    if (count == 0 || count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("DeepSeek class cache: invalid key count");
    }
    return static_cast<std::uint32_t>(count);
}
} // namespace

ExpertClassCache::ExpertClassCache(std::span<const std::uint64_t> frame_bytes,
                                   std::span<const std::uint64_t> regions)
    : sizes_(frame_bytes.begin(), frame_bytes.end()), entries_(frame_bytes.size()),
      policy_(key_count(frame_bytes.size()), key_count(frame_bytes.size())),
      class_of_(frame_bytes.size()), class_slot_(frame_bytes.size(), kUnindexed) {
    if (regions.size() > std::numeric_limits<std::uint32_t>::max() ||
        std::any_of(sizes_.begin(), sizes_.end(), [](auto bytes) { return bytes == 0; })) {
        throw std::invalid_argument("DeepSeek class cache: invalid frame geometry");
    }
    for (std::size_t key = 0; key < sizes_.size(); ++key) {
        const auto found = std::find(class_bytes_.begin(), class_bytes_.end(), sizes_[key]);
        class_of_[key]   = static_cast<std::uint32_t>(found - class_bytes_.begin());
        if (found == class_bytes_.end()) { class_bytes_.push_back(sizes_[key]); }
    }
    class_residents_.resize(class_bytes_.size());
    for (std::size_t index = 0; index < regions.size(); ++index) {
        const auto bytes = regions[index];
        if (bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - capacity_bytes_) {
            throw std::invalid_argument("DeepSeek class cache: invalid region capacity");
        }
        free_.push_back({static_cast<std::uint32_t>(index), 0, bytes});
        capacity_bytes_ += bytes;
    }
}

void ExpertClassCache::check_key(std::uint32_t key) const {
    if (key >= sizes_.size()) { throw std::out_of_range("DeepSeek class cache: key"); }
}

void ExpertClassCache::touch(std::span<const std::uint32_t> keys) {
    std::vector<std::uint32_t> unique(keys.begin(), keys.end());
    std::sort(unique.begin(), unique.end());
    for (auto key : unique) { check_key(key); }
    if (std::adjacent_find(unique.begin(), unique.end()) != unique.end()) {
        throw std::invalid_argument("DeepSeek class cache: duplicate routed key");
    }
    if (std::any_of(unique.begin(), unique.end(), [&](auto key) {
            return policy_.count(key) == std::numeric_limits<std::uint32_t>::max();
        })) {
        throw std::overflow_error("DeepSeek class cache: frequency overflow");
    }
    qwen4_exp::expert_cache::LfruPolicy::Step step;
    policy_.step(keys, step, 0);
    touched_ = true;
}

std::optional<ExpertClassCache::Range> ExpertClassCache::take(std::vector<Range>& free,
                                                              std::uint64_t bytes) {
    auto best = free.end();
    for (auto found = free.begin(); found != free.end(); ++found) {
        if (found->bytes >= bytes && (best == free.end() || found->bytes < best->bytes)) {
            best = found;
        }
    }
    if (best == free.end()) { return {}; }
    Range result{best->region, best->offset, bytes};
    best->offset += bytes;
    best->bytes -= bytes;
    if (best->bytes == 0) { free.erase(best); }
    return result;
}

void ExpertClassCache::put(std::vector<Range>& free, Range range) {
    free.push_back(range);
    std::sort(free.begin(), free.end(), [](const auto& left, const auto& right) {
        return std::tie(left.region, left.offset) < std::tie(right.region, right.offset);
    });
    std::size_t output = 0;
    for (const auto current : free) {
        if (output && free[output - 1].region == current.region &&
            free[output - 1].offset + free[output - 1].bytes == current.offset) {
            free[output - 1].bytes += current.bytes;
        } else {
            free[output++] = current;
        }
    }
    free.resize(output);
}

std::optional<ExpertClassCache::Lease> ExpertClassCache::acquire(std::uint32_t key) {
    check_key(key);
    auto& entry = entries_[key];
    if (entry.state != State::ready) { return {}; }
    if (entry.readers == std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("DeepSeek class cache: reader overflow");
    }
    ++entry.readers;
    return Lease{key, entry.region, entry.offset, sizes_[key], entry.serial};
}

std::optional<ExpertClassCache::Lease>
ExpertClassCache::reserve(std::uint32_t key, std::span<const std::uint32_t> protect,
                          bool allow_eviction,
                          const std::function<bool(const Lease&)>& before_eviction) {
    check_key(key);
    for (auto protected_key : protect) { check_key(protected_key); }
    if (entries_[key].state != State::absent) { return {}; }
    if (serial_ == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("DeepSeek class cache: serial overflow");
    }
    auto planned = free_;
    auto range   = take(planned, sizes_[key]);
    std::vector<std::uint32_t> candidates, victims;
    if (!range && !allow_eviction) { return {}; }
    if (!range) {
        for (const auto candidate : policy_.residents()) {
            const auto& entry = entries_[candidate];
            if (entry.state == State::ready && entry.readers == 0 &&
                std::find(protect.begin(), protect.end(), candidate) == protect.end() &&
                policy_.score(candidate) < policy_.score(key)) {
                candidates.push_back(candidate);
            }
        }
        std::sort(candidates.begin(), candidates.end(), [&](auto left, auto right) {
            const auto left_score = policy_.score(left), right_score = policy_.score(right);
            return left_score != right_score ? left_score < right_score : left < right;
        });
        for (auto victim : candidates) {
            const auto& entry = entries_[victim];
            put(planned, {entry.region, entry.offset, sizes_[victim]});
            victims.push_back(victim);
            range = take(planned, sizes_[key]);
            if (range) { break; }
        }
    }
    if (!range) { return {}; }
    if (before_eviction) {
        for (auto victim : victims) {
            const auto& entry = entries_[victim];
            if (!before_eviction({victim, entry.region, entry.offset, sizes_[victim], entry.serial})) {
                return {};
            }
        }
    }
    for (auto victim : victims) {
        policy_.evict(victim);
        unindex_ready(victim);
        entries_[victim].state = State::absent;
        used_bytes_ -= sizes_[victim];
    }
    free_.swap(planned);
    auto& entry = entries_[key];
    entry       = {State::loading, range->region, 1, range->offset, ++serial_};
    used_bytes_ += sizes_[key];
    return Lease{key, entry.region, entry.offset, sizes_[key], entry.serial};
}

std::optional<ExpertClassCache::Lease> ExpertClassCache::reserve_exact_or_largest(std::uint32_t key) {
    check_key(key);
    if (entries_[key].state != State::absent) { return {}; }
    if (serial_ == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("DeepSeek class cache: serial overflow");
    }
    const auto bytes = sizes_[key];
    auto chosen      = free_.end();
    for (auto found = free_.begin(); found != free_.end(); ++found) {
        if (found->bytes == bytes) {
            chosen = found;
            break;
        }
        if (found->bytes > bytes && (chosen == free_.end() || found->bytes > chosen->bytes)) {
            chosen = found;
        }
    }
    if (chosen == free_.end()) { return {}; }
    const Range range{chosen->region, chosen->offset, bytes};
    chosen->offset += bytes;
    chosen->bytes -= bytes;
    if (chosen->bytes == 0) { free_.erase(chosen); }
    auto& entry = entries_[key];
    entry       = {State::loading, range.region, 1, range.offset, ++serial_};
    used_bytes_ += bytes;
    return Lease{key, entry.region, entry.offset, bytes, entry.serial};
}

ExpertClassCache::Entry& ExpertClassCache::checked(const Lease& lease) {
    check_key(lease.key);
    auto& entry = entries_[lease.key];
    if (entry.state == State::absent || entry.region != lease.region ||
        entry.offset != lease.offset || entry.serial != lease.serial ||
        sizes_[lease.key] != lease.bytes || entry.readers == 0) {
        throw std::logic_error("DeepSeek class cache: stale or invalid lease");
    }
    return entry;
}

void ExpertClassCache::publish(const Lease& lease) {
    auto& entry = checked(lease);
    if (entry.state != State::loading || entry.readers != 1) {
        throw std::logic_error("DeepSeek class cache: publication without an exclusive load");
    }
    policy_.promote(lease.key, {});
    entry.state = State::ready;
    index_ready(lease.key);
}

void ExpertClassCache::cancel(const Lease& lease) {
    auto& entry = checked(lease);
    if (entry.state != State::loading || entry.readers != 1) {
        throw std::logic_error("DeepSeek class cache: cancellation without an exclusive load");
    }
    put(free_, {entry.region, entry.offset, lease.bytes});
    entry.state   = State::absent;
    entry.readers = 0;
    used_bytes_ -= lease.bytes;
}

void ExpertClassCache::release(const Lease& lease) {
    auto& entry = checked(lease);
    if (entry.state != State::ready) {
        throw std::logic_error("DeepSeek class cache: release before publication");
    }
    --entry.readers;
}

bool ExpertClassCache::discard_ready(std::uint32_t key) {
    check_key(key);
    auto& entry = entries_[key];
    if (entry.state == State::absent) { return false; }
    if (entry.state != State::ready || entry.readers) {
        throw std::logic_error("DeepSeek class cache: discard requires an idle ready frame");
    }
    put(free_, {entry.region, entry.offset, sizes_[key]});
    policy_.evict(key);
    unindex_ready(key);
    entry.state = State::absent;
    used_bytes_ -= sizes_[key];
    return true;
}

void ExpertClassCache::index_ready(std::uint32_t key) {
    if (class_slot_[key] != kUnindexed) {
        throw std::logic_error("DeepSeek class cache: ready key indexed twice");
    }
    auto& residents  = class_residents_[class_of_[key]];
    class_slot_[key] = static_cast<std::uint32_t>(residents.size());
    residents.push_back(key);
}

void ExpertClassCache::unindex_ready(std::uint32_t key) {
    const auto slot = class_slot_[key];
    if (slot == kUnindexed) { throw std::logic_error("DeepSeek class cache: ready key not indexed"); }
    auto& residents        = class_residents_[class_of_[key]];
    const auto tail        = residents.back();
    residents[slot]        = tail;
    class_slot_[tail]      = slot;
    residents.pop_back();
    class_slot_[key] = kUnindexed;
}

std::uint32_t ExpertClassCache::frame_class(std::uint32_t key) const {
    check_key(key);
    return class_of_[key];
}

bool ExpertClassCache::fits_free(std::uint32_t key) const {
    check_key(key);
    return std::any_of(free_.begin(), free_.end(),
                       [&](const Range& range) { return range.bytes >= sizes_[key]; });
}

bool ExpertClassCache::absent(std::uint32_t key) const {
    check_key(key);
    return entries_[key].state == State::absent;
}

std::optional<ExpertClassCache::Lease> ExpertClassCache::idle(std::uint32_t key) const {
    check_key(key);
    const auto& entry = entries_[key];
    if (entry.state != State::ready || entry.readers) { return {}; }
    return Lease{key, entry.region, entry.offset, sizes_[key], entry.serial};
}

std::optional<ExpertClassCache::Lease>
ExpertClassCache::plan_victim(std::uint32_t key, std::span<const std::uint32_t> protect,
                              double margin) const {
    check_key(key);
    for (auto protected_key : protect) { check_key(protected_key); }
    if (!(margin >= 1) || !std::isfinite(margin)) {
        throw std::invalid_argument("DeepSeek class cache: exchange margin must be finite and >= 1");
    }
    if (entries_[key].state != State::absent) { return {}; }
    const double incoming = policy_.score(key);
    std::uint32_t best    = kUnindexed;
    double best_score     = 0;
    for (const auto candidate : class_residents_[class_of_[key]]) {
        const auto& entry = entries_[candidate];
        if (entry.readers ||
            std::find(protect.begin(), protect.end(), candidate) != protect.end()) {
            continue;
        }
        const double score = policy_.score(candidate);
        if (!(score * margin < incoming)) { continue; }
        if (best == kUnindexed || score < best_score || (score == best_score && candidate < best)) {
            best       = candidate;
            best_score = score;
        }
    }
    if (best == kUnindexed) { return {}; }
    const auto& entry = entries_[best];
    return Lease{best, entry.region, entry.offset, sizes_[best], entry.serial};
}

ExpertClassCache::Lease ExpertClassCache::exchange(const Lease& victim, std::uint32_t key) {
    check_key(key);
    check_key(victim.key);
    auto& old = entries_[victim.key];
    if (victim.key == key || entries_[key].state != State::absent || old.state != State::ready ||
        old.readers || old.region != victim.region || old.offset != victim.offset ||
        old.serial != victim.serial || sizes_[victim.key] != victim.bytes ||
        sizes_[victim.key] != sizes_[key]) {
        throw std::logic_error("DeepSeek class cache: stale or mismatched exchange plan");
    }
    if (serial_ == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("DeepSeek class cache: serial overflow");
    }
    policy_.evict(victim.key);
    unindex_ready(victim.key);
    old.state   = State::absent;
    auto& entry = entries_[key];
    entry       = {State::loading, victim.region, 1, victim.offset, ++serial_};
    return Lease{key, entry.region, entry.offset, sizes_[key], entry.serial};
}

ExpertClassCache::SavedState ExpertClassCache::saved_state() const {
    SavedState state;
    state.counts.resize(sizes_.size());
    for (std::uint32_t key = 0; key < sizes_.size(); ++key) {
        state.counts[key] = policy_.count(key);
        if (entries_[key].state == State::ready) { state.ranked.push_back(key); }
    }
    std::sort(state.ranked.begin(), state.ranked.end(), [&](auto left, auto right) {
        const auto left_score = policy_.score(left), right_score = policy_.score(right);
        return left_score != right_score ? left_score > right_score : left < right;
    });
    return state;
}

void ExpertClassCache::seed_counts(const SavedState& state, std::uint32_t count_cap) {
    if (touched_ || seeded_ || used_bytes_ ||
        (!state.counts.empty() && state.counts.size() != sizes_.size())) {
        throw std::invalid_argument("DeepSeek class cache: seed must precede use");
    }
    std::vector<std::uint32_t> counts = state.counts;
    for (auto& count : counts) { count = std::min(count, count_cap); }
    for (auto key : state.ranked) { check_key(key); }
    auto ranked = state.ranked;
    std::sort(ranked.begin(), ranked.end());
    if (std::adjacent_find(ranked.begin(), ranked.end()) != ranked.end()) {
        throw std::invalid_argument("DeepSeek class cache: duplicate saved key");
    }
    policy_.seed({}, counts);
    seeded_ = true;
}

std::vector<ExpertClassCache::ClassUsage> ExpertClassCache::classes() const {
    std::vector<ClassUsage> result;
    for (std::size_t key = 0; key < sizes_.size(); ++key) {
        auto found = std::find_if(result.begin(), result.end(), [&](const auto& usage) {
            return usage.frame_bytes == sizes_[key];
        });
        if (found == result.end()) {
            result.push_back({sizes_[key]});
            found = result.end() - 1;
        }
        const auto& entry = entries_[key];
        if (entry.state == State::loading) {
            found->loading_bytes += sizes_[key];
            ++found->loading;
        } else if (entry.state == State::ready) {
            found->ready_bytes += sizes_[key];
            ++found->ready;
            found->readers += entry.readers;
        }
    }
    std::sort(result.begin(), result.end(), [](const auto& left, const auto& right) {
        return left.frame_bytes < right.frame_bytes;
    });
    return result;
}

} // namespace infernix::models::deepseek_v41

#include "models/deepseek_v41/expert_class_cache.h"
#include "models/deepseek_v41/expert_initial_state.h"
#include "models/deepseek_v41/expert_host_block.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

using infernix::models::deepseek_v41::ExpertClassCache;

namespace {
void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <typename Function>
void rejects(Function&& function) {
    bool rejected = false;
    try {
        function();
    } catch (const std::exception&) { rejected = true; }
    require(rejected, "invalid operation accepted");
}

void use(ExpertClassCache& cache, std::uint32_t key) {
    const std::array keys{key};
    cache.touch(keys);
}

ExpertClassCache::Lease fill(ExpertClassCache& cache, std::uint32_t key) {
    const auto lease = cache.reserve(key);
    require(lease.has_value(), "expected frame reservation");
    cache.publish(*lease);
    cache.release(*lease);
    return *lease;
}

int host_unpins = 0;

void host_block_fallback() {
    using infernix::models::deepseek_v41::ExpertHostBlock;
    const auto pin = +[](std::size_t bytes) -> void* { return new std::byte[bytes]; };
    const auto unpin = +[](std::byte* pointer) { ++host_unpins; delete[] pointer; };
    const auto unavailable = +[](std::size_t) -> void* { return nullptr; };
    {
        ExpertHostBlock pinned(256, pin, unpin);
        require(pinned.pinned() && pinned.size() == 256 && pinned.data(), "pinned host owner");
        ExpertHostBlock moved(std::move(pinned));
        require(moved.pinned() && moved.data(), "pinned host move lost bytes");
        ExpertHostBlock limited(256, pin, unpin, 255);
        require(!limited.pinned() && limited.data(), "pin budget exceeded");
        ExpertHostBlock pageable(512, unavailable, unpin);
        require(!pageable.pinned() && pageable.size() == 512 && pageable.data(),
                "pageable fallback was not allocated");
        const auto* bytes = static_cast<const std::byte*>(pageable.data());
        require(std::all_of(bytes, bytes + 512, [](auto value) { return value == std::byte{}; }),
                "pageable reserve was not physically initialized");
    }
    require(host_unpins == 1, "pageable used CUDA free or pinned buffer leaked after move");
    rejects([&] { ExpertHostBlock invalid(0, pin, unpin); });
    rejects([&] { ExpertHostBlock invalid((8ULL << 30) + 1, pin, unpin); });
    rejects([&] { ExpertHostBlock invalid(256, nullptr, unpin); });
    rejects([&] { ExpertHostBlock invalid(256, pin, nullptr); });
}

void cpu_cost_rank() {
    using infernix::models::deepseek_v41::rank_experts_by_cpu_cost;
    ExpertClassCache::SavedState state;
    state.counts = {10, 9, 8, 0, 4};
    state.ranked = {0, 1, 2, 4, 3};
    const auto cost  = [](std::uint32_t key) { return key == 1 ? 2.0 : 1.0; };
    const auto bytes = [](std::uint32_t key) { return std::uint64_t(key == 2 ? 2 : 8); };
    auto same = state;
    rank_experts_by_cpu_cost(same, 0, cost, bytes);
    require(same.ranked == state.ranked, "cost rank mode 0 reordered");
    auto by_cost = state;
    rank_experts_by_cpu_cost(by_cost, 1, cost, bytes);
    require(by_cost.ranked == std::vector<std::uint32_t>({1, 0, 2, 4, 3}),
            "cost rank mode 1: count x cost order");
    auto per_byte = state;
    rank_experts_by_cpu_cost(per_byte, 2, cost, bytes);
    require(per_byte.ranked == std::vector<std::uint32_t>({2, 1, 0, 4, 3}),
            "cost rank mode 2: count x cost / bytes order");
    require(per_byte.counts == state.counts, "cost rank changed counts");
    rejects([&] { rank_experts_by_cpu_cost(same, 3, cost, bytes); });
}

void initial_tier_fill() {
    using infernix::models::deepseek_v41::expert_initial_state;
    ExpertClassCache::SavedState profile;
    profile.counts     = {1, 2, 3, 4, 5, 6};
    profile.ranked     = {5, 1, 5};
    const auto planned = expert_initial_state(profile, 2, 3);
    require(planned.ranked == std::vector<std::uint32_t>({5, 4, 3, 2, 1, 0}),
            "initial fill did not prioritize measured routing frequency");
    require(planned.counts == profile.counts, "initial profile counts changed");
    require(expert_initial_state({}, 2, 3).ranked == std::vector<std::uint32_t>({0, 3, 1, 4, 2, 5}),
            "cold initial fill was not distributed across layers");
    rejects([&] { expert_initial_state(profile, 1, 3); });
    profile.ranked.push_back(6);
    rejects([&] { expert_initial_state(profile, 2, 3); });
    rejects([&] { expert_initial_state({}, 0, 3); });
    const std::array<std::uint64_t, 2> sizes{8, 8};
    const std::array<std::uint64_t, 1> capacity{8};
    ExpertClassCache cache(sizes, capacity);
    fill(cache, 0);
    const std::array<std::uint32_t, 1> hot{1};
    for (int round = 0; round < 8; ++round) { cache.touch(hot); }
    require(!cache.reserve(1, {}, false), "initial fill evicted resident bytes");
    ExpertClassCache duplicate(sizes, capacity);
    fill(duplicate, 0);
    duplicate.touch(hot);
    const auto borrowed = duplicate.acquire(0);
    rejects([&] { duplicate.discard_ready(0); });
    duplicate.release(*borrowed);
    require(duplicate.discard_ready(0) && !duplicate.discard_ready(0) && duplicate.used_bytes() == 0,
            "discard did not release the duplicate frame exactly once");
    require(duplicate.saved_state().counts[1] == 1, "discard changed routing frequency");
    const auto reused = fill(duplicate, 1);
    require(reused.bytes == 8 && duplicate.used_bytes() == 8,
            "discarded host capacity was not reusable across keys");
    const auto original = cache.acquire(0);
    require(original.has_value(), "initial fill lost original resident");
    cache.release(*original);
    require(cache.reserve(1).has_value(), "runtime adaptive replacement was disabled");
}

void initial_peer_tier_fill() {
    using infernix::models::deepseek_v41::expert_initial_state;
    using infernix::models::deepseek_v41::fill_initial_expert_tiers;
    const std::array<std::uint64_t, 4> sizes{8, 8, 8, 8};
    const std::array<std::uint64_t, 1> capacity{8};
    std::array<ExpertClassCache, 2> caches{
        ExpertClassCache(sizes, capacity), ExpertClassCache(sizes, capacity)};
    ExpertClassCache::SavedState profile;
    profile.counts = {1, 20, 30, 2};
    const auto state = expert_initial_state(profile, 2, 2);
    std::array<bool, 2> seeded{};
    std::vector<std::uint32_t> visited;
    const auto loaded = fill_initial_expert_tiers(
        state, caches.size(),
        [&](std::size_t segment) {
            caches[segment].seed_counts(state, 64);
            seeded[segment] = true;
        },
        [&](std::uint32_t key) -> std::uint32_t {
            require(seeded[0] && seeded[1], "peer fill began before all caches were seeded");
            visited.push_back(key);
            const auto owner = key / 2;
            for (auto target : {owner, 1U - owner}) {
                if (auto lease = caches[target].reserve(key, {}, false)) {
                    caches[target].publish(*lease);
                    caches[target].release(*lease);
                    return 1;
                }
            }
            return 0;
        });
    require(loaded == 2 && visited == state.ranked, "global initial fill priority changed");
    require(caches[0].saved_state().ranked == std::vector<std::uint32_t>{1} &&
                caches[1].saved_state().ranked == std::vector<std::uint32_t>{2},
            "cold owner overflow displaced hotter peer experts");
}

void budgets_and_lifetimes() {
    const std::array<std::uint64_t, 5> sizes{8, 8, 16, 24, 24};
    const std::array<std::uint64_t, 1> capacity{32};
    ExpertClassCache cache(sizes, capacity);
    use(cache, 0);
    const auto first = fill(cache, 0);
    use(cache, 1);
    fill(cache, 1);
    use(cache, 2);
    fill(cache, 2);
    require(cache.used_bytes() == 32, "byte accounting");
    const auto reader = cache.acquire(0);
    require(reader.has_value(), "ready lookup");
    use(cache, 3);
    auto loading = cache.reserve(3);
    require(loading.has_value() && loading->bytes == 24, "cross-class rebalance");
    require(!cache.acquire(1) && !cache.acquire(2), "rebalance victims");
    require(!cache.acquire(3), "loading expert published early");
    use(cache, 4);
    require(!cache.reserve(4), "reader or in-flight upload was evicted");
    cache.release(*reader);
    cache.cancel(*loading);
    rejects([&] { cache.publish(*loading); });
    use(cache, 3);
    const auto replacement = fill(cache, 3);
    require(replacement.serial != loading->serial, "ABA serial was reused");
    rejects([&] { cache.release(*loading); });
    const auto classes = cache.classes();
    require(classes.size() == 3 && classes[0].ready_bytes == 8 && classes[2].ready_bytes == 24,
            "class accounting");
    require(cache.used_bytes() <= cache.capacity_bytes(), "capacity exceeded");
    rejects([&] { cache.release(first); });
}

void failed_admission_is_atomic() {
    const std::array<std::uint64_t, 4> sizes{8, 8, 24, 40};
    const std::array<std::uint64_t, 2> regions{16, 16};
    ExpertClassCache cache(sizes, regions);
    use(cache, 0);
    fill(cache, 0);
    use(cache, 1);
    fill(cache, 1);
    use(cache, 2);
    require(!cache.reserve(2) && cache.used_bytes() == 16, "fragmented admission mutated cache");
    auto reader = cache.acquire(0);
    require(reader.has_value(), "failed admission evicted resident");
    cache.release(*reader);
    use(cache, 3);
    require(!cache.reserve(3) && cache.used_bytes() == 16, "oversize admission mutated cache");
    const std::array protect{0U, 1U};
    require(!cache.reserve(2, protect), "protected group evicted");
}

void warm_and_segment_state() {
    const std::array<std::uint64_t, 4> sizes{8, 16, 8, 16};
    const std::array<std::uint64_t, 1> regions{64};
    ExpertClassCache cache(sizes, regions);
    ExpertClassCache::SavedState state{{99, 3, 2, 1}, {0, 1}};
    cache.seed_counts(state, 7);
    require(cache.saved_state().counts[0] == 7, "warm count cap");
    require(!cache.acquire(0), "warm count seed published unread bytes");
    fill(cache, 0);
    fill(cache, 1);
    const auto saved = cache.saved_state();
    require(saved.ranked == state.ranked, "warm ranking");
    rejects([&] { cache.seed_counts(state, 7); });
    const std::array<infernix::models::qwen4_exp::LayerRange, 2> ranges{{{0, 1}, {1, 2}}};
    const std::array parts{
        infernix::models::qwen4_exp::expert_cache::split_saved_state(saved, 0, 1, 2),
        infernix::models::qwen4_exp::expert_cache::split_saved_state(saved, 1, 2, 2)};
    const auto merged =
        infernix::models::qwen4_exp::expert_cache::merge_saved_states(parts, ranges, 2, 2);
    require(merged.counts == saved.counts && merged.ranked == saved.ranked,
            "segment state roundtrip");
}

void randomized_original_bytes() {
    const std::array<std::uint64_t, 16> sizes{8, 16, 24, 32, 40, 48, 56, 64,
                                              8, 16, 24, 32, 40, 48, 56, 64};
    const std::array<std::uint64_t, 2> regions{128, 128};
    ExpertClassCache cache(sizes, regions);
    std::array<std::array<unsigned char, 128>, 2> bytes{};
    std::mt19937 random(41);
    std::vector<ExpertClassCache::Lease> readers;
    for (int round = 0; round < 20000; ++round) {
        const auto key = random() % sizes.size();
        use(cache, static_cast<std::uint32_t>(key));
        auto lease = cache.acquire(static_cast<std::uint32_t>(key));
        if (!lease) {
            lease = cache.reserve(static_cast<std::uint32_t>(key));
            if (lease) {
                require(lease->offset + lease->bytes <= regions[lease->region],
                        "frame crosses region");
                for (const auto& held : readers) {
                    require(held.region != lease->region ||
                                held.offset + held.bytes <= lease->offset ||
                                lease->offset + lease->bytes <= held.offset,
                            "live frames overlap");
                }
                std::fill_n(bytes[lease->region].begin() + lease->offset, lease->bytes,
                            static_cast<unsigned char>(key + 1));
                cache.publish(*lease);
            }
        }
        if (lease) { readers.push_back(*lease); }
        for (const auto& held : readers) {
            for (std::uint64_t index = 0; index < held.bytes; ++index) {
                require(bytes[held.region][held.offset + index] == held.key + 1,
                        "resident bytes changed");
            }
        }
        if (readers.size() > 4 || (!readers.empty() && random() % 3 == 0)) {
            cache.release(readers.front());
            readers.erase(readers.begin());
        }
        std::uint64_t used = 0;
        for (const auto& usage : cache.classes()) {
            used += usage.ready_bytes + usage.loading_bytes;
        }
        require(used == cache.used_bytes() && used <= 256, "random accounting");
    }
    for (const auto& reader : readers) { cache.release(reader); }
}

void eviction_writeback_is_transactional() {
    const std::array<std::uint64_t, 4> sizes{8, 8, 16, 8};
    const std::array<std::uint64_t, 1> regions{16};
    ExpertClassCache cache(sizes, regions);
    std::array<unsigned char, 16> bytes{};
    for (auto key : {0U, 1U}) {
        use(cache, key);
        const auto lease = cache.reserve(key);
        require(lease.has_value(), "writeback fixture fill");
        std::fill_n(bytes.begin() + lease->offset, lease->bytes,
                    static_cast<unsigned char>(key + 1));
        cache.publish(*lease);
        cache.release(*lease);
    }
    for (int count = 0; count < 6; ++count) { use(cache, 2); }
    const auto before = cache.saved_state();
    unsigned callbacks = 0;
    const auto denied = cache.reserve(2, {}, true, [&](const ExpertClassCache::Lease& victim) {
        ++callbacks;
        require(bytes[victim.offset] == victim.key + 1, "victim overwritten before writeback");
        return callbacks < 2;
    });
    require(!denied && callbacks == 2 && cache.used_bytes() == 16 &&
                cache.saved_state().ranked == before.ranked,
            "second writeback denial partially evicted GPU state");
    rejects([&] {
        cache.reserve(2, {}, true, [](const ExpertClassCache::Lease&) -> bool {
            throw std::runtime_error("writeback failure");
        });
    });
    require(cache.saved_state().ranked == before.ranked, "writeback exception evicted GPU state");
    std::array<unsigned char, 16> written{};
    callbacks = 0;
    const auto admitted = cache.reserve(2, {}, true, [&](const ExpertClassCache::Lease& victim) {
        std::copy_n(bytes.begin() + victim.offset, victim.bytes,
                    written.begin() + victim.offset);
        ++callbacks;
        return true;
    });
    require(admitted && callbacks == 2 && written == bytes, "victim writeback incomplete");
    cache.publish(*admitted);
    cache.release(*admitted);
    use(cache, 3);
    const auto held = cache.acquire(2);
    require(held && !cache.reserve(3, {}, true, [&](const auto&) {
                throw std::runtime_error("leased frame offered to writeback");
                return true;
            }), "writeback evicted a leased frame");
    cache.release(*held);
}

void touch_times(ExpertClassCache& cache, std::uint32_t key, int times) {
    for (int round = 0; round < times; ++round) { use(cache, key); }
}

// plan_victim / exchange: same frame class only, lowest score, readers/protect/margin respected,
// no mutation while planning, atomic in-place exchange, stale plans rejected.
void same_class_exchange() {
    // Classes: 8 bytes (keys 0-3), 16 bytes (keys 4-7), 24 bytes (keys 8-9).
    const std::array<std::uint64_t, 10> sizes{8, 8, 8, 8, 16, 16, 16, 16, 24, 24};
    const std::array<std::uint64_t, 1> capacity{72};
    ExpertClassCache cache(sizes, capacity);
    require(cache.class_count() == 3 && cache.frame_class(0) == cache.frame_class(3) &&
                cache.frame_class(4) != cache.frame_class(0) &&
                cache.frame_class(8) == cache.frame_class(9),
            "frame classes are byte sizes");
    for (const auto key : {0U, 1U, 4U, 5U, 8U}) {
        touch_times(cache, key, 2);
        fill(cache, key);
    }
    require(cache.used_bytes() == 72 && !cache.fits_free(2) && !cache.fits_free(9),
            "fixture tier is full");
    touch_times(cache, 0, 3); // key 0 is hotter than key 1
    touch_times(cache, 2, 6);
    const auto before      = cache.saved_state();
    const auto used_before = cache.used_bytes();
    const auto plan        = cache.plan_victim(2);
    require(plan && plan->key == 1 && plan->bytes == 8, "victim is the coldest of the same class");
    require(cache.saved_state().ranked == before.ranked &&
                cache.saved_state().counts == before.counts && cache.used_bytes() == used_before,
            "planning mutated the tier");
    require(!cache.plan_victim(1) && !cache.plan_victim(0), "resident keys planned a victim");
    {
        const auto reader = cache.acquire(1);
        const auto other  = cache.plan_victim(2);
        require(other && other->key == 0, "a leased frame was planned as victim");
        cache.release(*reader);
    }
    const std::array<std::uint32_t, 1> protect_one{1};
    const auto protected_plan = cache.plan_victim(2, protect_one);
    require(protected_plan && protected_plan->key == 0, "protect was ignored");
    const std::array<std::uint32_t, 2> protect_class{0, 1};
    require(!cache.plan_victim(2, protect_class), "a protected class still planned a victim");
    require(!cache.plan_victim(2, {}, 1e9), "margin did not deny a marginal victim");
    rejects([&] { (void)cache.plan_victim(2, {}, 0.5); });
    // Key 9 (24 bytes): the only same-class resident (8) is hotter, while colder residents of
    // other classes exist; a cross-class plan would evict two frames, the same-class one none.
    touch_times(cache, 8, 10);
    use(cache, 9);
    require(!cache.plan_victim(9), "a colder victim of another frame class was planned");
    // Commit: the victim leaves, the key takes its exact frame.
    const auto victim = *cache.plan_victim(2);
    const auto lease  = cache.exchange(victim, 2);
    require(lease.key == 2 && lease.region == victim.region && lease.offset == victim.offset &&
                lease.bytes == 8 && lease.serial > victim.serial && cache.used_bytes() == 72,
            "exchange did not reuse the victim frame exactly");
    require(!cache.acquire(victim.key) && !cache.acquire(2) && cache.absent(victim.key) &&
                !cache.absent(2),
            "exchange published early or kept the victim");
    rejects([&] { cache.exchange(victim, 3); });
    cache.publish(lease);
    cache.release(lease);
    const auto published = cache.acquire(2);
    require(published && published->offset == victim.offset, "exchanged key not ready");
    cache.release(*published);
    // Stale plans: serial change (discard and refill), readers, size mismatch, present key.
    touch_times(cache, 3, 12);
    const auto stale = *cache.plan_victim(3);
    require(cache.discard_ready(stale.key), "fixture discard");
    fill(cache, stale.key);
    rejects([&] { cache.exchange(stale, 3); });
    const auto fresh = *cache.plan_victim(3);
    {
        const auto reader = cache.acquire(fresh.key);
        rejects([&] { cache.exchange(fresh, 3); });
        cache.release(*reader);
    }
    rejects([&] { cache.exchange(fresh, 6); });
    rejects([&] { cache.exchange(fresh, 4); });
    const auto idle = cache.idle(fresh.key);
    require(idle && *idle == fresh, "idle frame differs from plan");
    {
        const auto reader = cache.acquire(fresh.key);
        require(!cache.idle(fresh.key), "a leased frame reported idle");
        cache.release(*reader);
    }
    const auto committed = cache.exchange(fresh, 3);
    cache.cancel(committed);
    require(cache.absent(3) && cache.absent(fresh.key) && cache.fits_free(3) &&
                cache.used_bytes() == 64,
            "cancelled exchange did not free the frame");
}

// Background demotions spend RAM slack with exact-or-largest placement: an exact hole first,
// else the largest range, never cutting a hole another class left into a useless fragment.
void exact_or_largest_placement() {
    const std::array<std::uint64_t, 4> sizes{16, 8, 8, 8};
    const std::array<std::uint64_t, 1> capacity{64};
    ExpertClassCache cache(sizes, capacity);
    fill(cache, 0); // [0, 16)
    fill(cache, 1); // [16, 24); tail [24, 64)
    require(cache.discard_ready(0), "placement fixture");
    const auto largest = cache.reserve_exact_or_largest(2);
    require(largest && largest->offset == 24 && largest->bytes == 8,
            "no exact range: the largest range was not used");
    require(!cache.acquire(2), "a reserved frame was visible before publication");
    cache.publish(*largest);
    cache.release(*largest);
    require(!cache.reserve_exact_or_largest(2), "a present key was reserved again");
    const std::array<std::uint64_t, 3> equal{8, 8, 8};
    const std::array<std::uint64_t, 1> small{24};
    ExpertClassCache exact(equal, small);
    fill(exact, 0);
    fill(exact, 1);
    require(exact.discard_ready(0), "exact fixture");
    const auto hole = exact.reserve_exact_or_largest(2);
    require(hole && hole->offset == 0, "an exact hole was not preferred");
    exact.cancel(*hole);
    require(exact.used_bytes() == 8, "exact placement accounting");
    ExpertClassCache full(equal, std::array<std::uint64_t, 1>{8});
    fill(full, 0);
    require(!full.reserve_exact_or_largest(1), "a full tier reserved a frame");
}

// The per-class index must agree with a brute-force scan under arbitrary operations.
void randomized_victim_index() {
    std::vector<std::uint64_t> sizes;
    for (std::uint32_t key = 0; key < 48; ++key) { sizes.push_back(8 * (1 + key % 6)); }
    const std::array<std::uint64_t, 2> regions{96, 120};
    ExpertClassCache cache(sizes, regions);
    std::mt19937 random(7);
    std::vector<ExpertClassCache::Lease> readers;
    std::uint64_t exchanges = 0, plans = 0;
    const auto brute = [&](std::uint32_t key, std::span<const std::uint32_t> protect,
                           double margin) -> std::optional<std::uint32_t> {
        if (!cache.absent(key)) { return {}; }
        std::optional<std::uint32_t> best;
        for (std::uint32_t candidate = 0; candidate < sizes.size(); ++candidate) {
            if (sizes[candidate] != sizes[key] || !cache.idle(candidate) ||
                std::find(protect.begin(), protect.end(), candidate) != protect.end() ||
                !(cache.score(candidate) * margin < cache.score(key))) {
                continue;
            }
            if (!best || cache.score(candidate) < cache.score(*best) ||
                (cache.score(candidate) == cache.score(*best) && candidate < *best)) {
                best = candidate;
            }
        }
        return best;
    };
    for (int round = 0; round < 20000; ++round) {
        const auto key = static_cast<std::uint32_t>(random() % sizes.size());
        switch (random() % 7) {
        case 0: use(cache, key); break;
        case 1:
            if (const auto lease = cache.reserve(key, {}, random() % 2 == 0)) {
                if (random() % 4 == 0) {
                    cache.cancel(*lease);
                } else {
                    cache.publish(*lease);
                    cache.release(*lease);
                }
            }
            break;
        case 2:
            if (const auto lease = cache.acquire(key)) { readers.push_back(*lease); }
            break;
        case 3:
            if (!readers.empty()) {
                const auto at = random() % readers.size();
                cache.release(readers[at]);
                readers.erase(readers.begin() + static_cast<std::ptrdiff_t>(at));
            }
            break;
        case 4:
            if (cache.idle(key)) { require(cache.discard_ready(key), "discard idle"); }
            break;
        default: {
            std::vector<std::uint32_t> protect;
            for (int count = random() % 4; count > 0; --count) {
                protect.push_back(static_cast<std::uint32_t>(random() % sizes.size()));
            }
            const double margin = random() % 3 == 0 ? 2.0 : 1.0;
            const auto plan     = cache.plan_victim(key, protect, margin);
            const auto expected = brute(key, protect, margin);
            ++plans;
            require(plan.has_value() == expected.has_value() && (!plan || plan->key == *expected),
                    "class index disagrees with brute-force victim");
            if (plan && random() % 2 == 0) {
                const auto lease = cache.exchange(*plan, key);
                require(lease.offset == plan->offset && lease.region == plan->region,
                        "exchange moved the frame");
                cache.publish(lease);
                cache.release(lease);
                ++exchanges;
            }
        }
        }
        std::uint64_t used = 0;
        for (const auto& usage : cache.classes()) { used += usage.ready_bytes + usage.loading_bytes; }
        require(used == cache.used_bytes() && used <= 216, "random exchange accounting");
    }
    for (const auto& reader : readers) { cache.release(reader); }
    require(exchanges > 100 && plans > 1000, "randomized exchange coverage too small");
}

void validation() {
    using infernix::models::deepseek_v41::plan_expert_host_blocks;
    require(plan_expert_host_blocks(24ULL << 30, 16ULL << 30, 12ULL << 30, true, 100ULL << 30) ==
                std::vector<std::uint64_t>{8ULL << 30},
            "automatic global share must shrink after CUDA allocations without consuming reserve");
    require(plan_expert_host_blocks(48ULL << 30, 16ULL << 30, 12ULL << 30, true, 100ULL << 30) ==
                std::vector<std::uint64_t>{8ULL << 30, 4ULL << 30},
            "automatic global share must not grow beyond its original ledger allocation");
    const auto blocks = plan_expert_host_blocks(28ULL << 30, 8ULL << 30, 0, true, 100ULL << 30);
    require(blocks == std::vector<std::uint64_t>{8ULL << 30, 8ULL << 30, 4ULL << 30},
            "pinned RAM must use largest <=8 GiB blocks and keep reserve");
    require(plan_expert_host_blocks(3ULL << 30, 4ULL << 30, 0, true, 100ULL << 30).empty(),
            "auto pinning consumes free reserve");
    rejects(
        [&] { plan_expert_host_blocks(10ULL << 30, 4ULL << 30, 7ULL << 30, false, 100ULL << 30); });
    require(plan_expert_host_blocks(28ULL << 30, 8ULL << 30, 0, true, 256) ==
                std::vector<std::uint64_t>{256},
            "auto pinned more than useful expert bytes");
    const std::array<std::uint64_t, 1> size{8}, zero{0};
    rejects([&] { ExpertClassCache cache({}, {}); });
    rejects([&] { ExpertClassCache cache(zero, {}); });
    rejects([&] { ExpertClassCache cache(size, zero); });
    const std::array overflow{std::numeric_limits<std::uint64_t>::max(), std::uint64_t(1)};
    rejects([&] { ExpertClassCache cache(size, overflow); });
    ExpertClassCache cache(size, {});
    use(cache, 0);
    require(!cache.reserve(0), "zero budget admitted");
    rejects([&] { cache.acquire(1); });
    const std::array duplicate{0U, 0U}, invalid{0U, 1U};
    const auto before = cache.saved_state();
    rejects([&] { cache.touch(duplicate); });
    rejects([&] { cache.touch(invalid); });
    require(cache.saved_state().counts == before.counts, "invalid touch changed counts");
}
} // namespace

int main() {
    try {
        host_block_fallback();
        initial_tier_fill();
        cpu_cost_rank();
        initial_peer_tier_fill();
        budgets_and_lifetimes();
        failed_admission_is_atomic();
        eviction_writeback_is_transactional();
        warm_and_segment_state();
        randomized_original_bytes();
        same_class_exchange();
        exact_or_largest_placement();
        randomized_victim_index();
        validation();
        std::puts("class_cache=PASS groups=9 randomized_rounds=40000 CUDA=none payload_IO=none");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "class_cache=FAIL %s\n", error.what());
        return 1;
    }
}

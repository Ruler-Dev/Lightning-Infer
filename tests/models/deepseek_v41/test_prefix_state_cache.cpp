#include "models/deepseek_v41/prefix_state_cache.h"

#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

using namespace infernix::models::deepseek_v41;

namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct FakePayload {
    std::uint32_t position;
    std::uint64_t bytes, identity;
};

class FakeState {
public:
    inline static bool fail_copy = false;

    FakeState(std::uint32_t position, std::uint64_t bytes, std::uint64_t identity)
        : payload_(std::make_shared<const FakePayload>(FakePayload{position, bytes, identity})) {}

    FakeState(const FakeState& other) : payload_(other.payload_) {
        if (fail_copy) { throw std::runtime_error("injected state copy failure"); }
    }

    FakeState& operator=(const FakeState&) = default;
    std::uint32_t position() const { return payload_ ? payload_->position : 0; }
    std::uint64_t bytes() const { return payload_ ? payload_->bytes : 0; }
    std::uint64_t identity() const { return payload_->identity; }
    std::weak_ptr<const FakePayload> lifetime() const { return payload_; }
    void drop() { payload_.reset(); }

private:
    std::shared_ptr<const FakePayload> payload_;
};

using Cache = PrefixStateCache<FakeState>;
using Tokens = std::vector<std::int32_t>;

Tokens tokens(std::initializer_list<std::int32_t> values) { return Tokens(values); }

std::uint64_t collision_hash(std::uint64_t, std::span<const std::int32_t>,
                              std::uint64_t) noexcept {
    return 17;
}

void expect_match(Cache& cache, const Tokens& prompt, std::uint32_t frontier,
                  std::uint64_t identity, std::uint64_t domain = 0) {
    const auto match = cache.lookup(prompt, domain);
    require(bool(match) == (frontier != 0), "unexpected lookup availability");
    if (match) {
        require(match->reused_tokens == frontier, "not the longest legal frontier");
        require(match->state.position() == frontier, "state position differs from reuse");
        require(match->state.identity() == identity, "wrong state identity");
        require(frontier < prompt.size(), "lookup consumed the whole prompt");
    }
}

void test_longest_exact_prefix(Cache::LookupHash hash) {
    Cache cache(100000, 16, hash);
    require(cache.capture(tokens({10}), FakeState(1, 100, 1)), "capture root prefix");
    require(cache.capture(tokens({10, 20, 30}), FakeState(3, 100, 3)), "capture branch one");
    require(cache.capture(tokens({10, 20, 40}), FakeState(3, 100, 4)), "capture branch two");
    require(cache.capture(tokens({10, 20}), FakeState(2, 100, 2)), "insert ancestor after child");
    require(cache.capture(tokens({10, 20, 30, 50}), FakeState(4, 100, 5)), "capture descendant");
    expect_match(cache, tokens({10, 20, 30, 50, 60}), 4, 5);
    expect_match(cache, tokens({10, 20, 30, 50}), 3, 3);
    expect_match(cache, tokens({10, 20, 30}), 2, 2);
    expect_match(cache, tokens({10, 20}), 1, 1);
    expect_match(cache, tokens({10}), 0, 0);
    expect_match(cache, tokens({10, 20, 40, 60}), 3, 4);
    expect_match(cache, tokens({10, 20, 99, 60}), 2, 2);
    expect_match(cache, tokens({10, 99}), 1, 1);
    expect_match(cache, tokens({11, 20, 30, 50, 60}), 0, 0);
    expect_match(cache, tokens({}), 0, 0);
    const auto before = cache.stats();
    require(!cache.capture(tokens({10, 20, 30}), FakeState(3, 100, 999)), "duplicate capture");
    require(cache.stats().captured == before.captured && cache.stats().bytes == before.bytes,
            "duplicate capture changed occupancy or counters");
    expect_match(cache, tokens({10, 20, 30, 60}), 3, 3);
    require(cache.capture(tokens({0, (std::numeric_limits<std::int32_t>::max)()}),
                          FakeState(2, 100, 6)), "full positive int32 token range");
    expect_match(cache, tokens({0, (std::numeric_limits<std::int32_t>::max)(), 1}), 2, 6);
}

void test_domains(Cache::LookupHash hash) {
    Cache cache(10000, 8, hash);
    const auto prefix = tokens({10, 20});
    const auto prompt = tokens({10, 20, 30, 40});
    require(cache.capture(prefix, FakeState(2, 100, 10)), "capture default domain");
    require(cache.capture(prefix, FakeState(2, 100, 11), 1),
            "capture same tokens in another domain");
    require(cache.capture(tokens({10, 20, 30}), FakeState(3, 100, 12), 1),
            "capture longer alternate-domain prefix");
    const auto before = cache.stats();
    require(!cache.capture(prefix, FakeState(2, 100, 99)), "default-domain duplicate");
    require(!cache.capture(prefix, FakeState(2, 100, 99), 1), "alternate-domain duplicate");
    require(cache.stats().captured == before.captured && cache.stats().bytes == before.bytes,
            "domain duplicates changed global occupancy");
    for (const std::uint64_t domain : {0, 1, 1, 1, 1, 0}) {
        expect_match(cache, prompt, domain == 0 ? 2 : 3, domain == 0 ? 10 : 12, domain);
    }
    const auto before_empty_domain = cache.stats();
    expect_match(cache, prompt, 0, 0, 2);
    require(cache.stats().misses == before_empty_domain.misses + 1 &&
                cache.stats().hits == before_empty_domain.hits &&
                cache.stats().entries == before_empty_domain.entries &&
                cache.stats().bytes == before_empty_domain.bytes,
            "empty-domain lookup must miss once without touching other domains");
    const auto maximum = (std::numeric_limits<std::uint64_t>::max)();
    require(cache.capture(prefix, FakeState(2, 100, 13), maximum), "full-width domain capture");
    expect_match(cache, prompt, 2, 13, maximum);
    expect_match(cache, prompt, 2, 10);
    require(cache.stats().entries == 4 && cache.stats().evicted == 0,
            "switching domains discarded preserved prefixes");

    Cache bytes(264, 8, hash);
    require(bytes.capture(prefix, FakeState(2, 100, 20)), "domain byte budget first");
    require(bytes.capture(prefix, FakeState(2, 100, 21), 1), "domain byte budget second");
    expect_match(bytes, prompt, 2, 20);
    require(bytes.capture(prefix, FakeState(2, 100, 22), 2), "domain byte budget third");
    require(bytes.stats().bytes == 264 && bytes.stats().entries == 2 && bytes.stats().evicted == 1,
            "domains multiplied the byte budget or bypassed shared retention");
    expect_match(bytes, prompt, 2, 20);
    expect_match(bytes, prompt, 0, 0, 1);
    expect_match(bytes, prompt, 2, 22, 2);

    Cache entries(10000, 1, hash);
    require(entries.capture(prefix, FakeState(2, 100, 30)), "domain entry budget first");
    require(entries.capture(prefix, FakeState(2, 100, 31), 1), "domain entry budget second");
    require(entries.stats().entries == 1 && entries.stats().bytes == 132 &&
                entries.stats().evicted == 1,
            "domains multiplied the entry budget");
    expect_match(entries, prompt, 0, 0);
    expect_match(entries, prompt, 2, 31, 1);
    cache.clear();
    expect_match(cache, prompt, 0, 0);
    expect_match(cache, prompt, 0, 0, 1);
    expect_match(cache, prompt, 0, 0, maximum);
}

void test_bounds_and_refusal() {
    Cache exact(132, 2);
    require(exact.capture(tokens({1, 2}), FakeState(2, 100, 1)), "exact byte fit");
    require(exact.stats().bytes == 132 && exact.stats().entries == 1,
            "state plus token and hash-path accounting");
    Cache below(131, 2);
    require(!below.capture(tokens({1, 2}), FakeState(2, 100, 1)), "one byte below fit");
    for (const auto invalid : {0, 1, 2, 3, 4}) {
        bool captured = false;
        switch (invalid) {
        case 0: captured = exact.capture(tokens({}), FakeState(0, 1, 2)); break;
        case 1: captured = exact.capture(tokens({1}), FakeState(2, 100, 2)); break;
        case 2: captured = exact.capture(tokens({-1}), FakeState(1, 100, 2)); break;
        case 3: captured = exact.capture(tokens({3}), FakeState(1, 0, 2)); break;
        case 4: captured = exact.capture(tokens({3}), FakeState(1, 133, 2)); break;
        }
        require(!captured, "invalid or oversized capture accepted");
        require(exact.stats().entries == 1 && exact.stats().bytes == 132 &&
                    exact.stats().evicted == 0 && exact.stats().captured == 1,
                "refused capture evicted unrelated state");
    }
    expect_match(exact, tokens({1, 2, 3}), 2, 1);
    expect_match(exact, tokens({1, 2, -1}), 0, 0);
    Cache no_bytes(0, 1), no_entries(1000, 0);
    require(!no_bytes.capture(tokens({1}), FakeState(1, 100, 1)), "disabled byte budget");
    require(!no_entries.capture(tokens({1}), FakeState(1, 100, 1)), "disabled entry budget");
    expect_match(no_bytes, tokens({1, 2}), 0, 0);
    expect_match(no_entries, tokens({1, 2}), 0, 0);
    bool rejected = false;
    try { Cache invalid(1, 1, nullptr); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "null hash accepted");
    const auto maximum = (std::numeric_limits<std::uint64_t>::max)();
    Cache overflow(maximum, 2);
    require(!overflow.capture(tokens({1}), FakeState(1, maximum, 1)), "charge overflow");
    require(overflow.capture(tokens({1}), FakeState(1, maximum - 20, 1)), "maximum charge fit");
    require(overflow.stats().bytes == maximum, "maximum byte ledger");
    require(!overflow.capture(tokens({2}), FakeState(1, maximum, 2)), "oversized after full cache");
    require(overflow.stats().evicted == 0 && overflow.stats().bytes == maximum,
            "overflow refusal evicted a valid state");
    require(overflow.capture(tokens({2}), FakeState(1, 100, 2)), "overflow-safe reclaim");
    require(overflow.stats().bytes == 120 && overflow.stats().entries == 1 &&
                overflow.stats().evicted == 1,
            "byte ledger wrapped during reclaim");
}

void test_retention() {
    Cache cold(10000, 2);
    require(cold.capture(tokens({1}), FakeState(1, 100, 1)), "capture cold one");
    require(cold.capture(tokens({2}), FakeState(1, 100, 2)), "capture cold two");
    require(cold.capture(tokens({3}), FakeState(1, 100, 3)), "capture cold three");
    expect_match(cold, tokens({1, 9}), 0, 0);
    expect_match(cold, tokens({2, 9}), 1, 2);

    Cache reused(10000, 2);
    require(reused.capture(tokens({1}), FakeState(1, 100, 1)), "capture reused one");
    expect_match(reused, tokens({1, 9}), 1, 1);
    require(reused.capture(tokens({2}), FakeState(1, 100, 2)), "capture reused two");
    require(reused.capture(tokens({3}), FakeState(1, 100, 3)), "capture reused three");
    expect_match(reused, tokens({2, 9}), 0, 0);
    expect_match(reused, tokens({1, 9}), 1, 1);
    expect_match(reused, tokens({3, 9}), 1, 3);
    expect_match(reused, tokens({1, 9}), 1, 1);
    require(reused.capture(tokens({4}), FakeState(1, 100, 4)), "capture after real demand");
    expect_match(reused, tokens({3, 9}), 0, 0);
    expect_match(reused, tokens({1, 9}), 1, 1);

    Cache bytes(250, 16);
    require(bytes.capture(tokens({1}), FakeState(1, 100, 1)), "byte pressure one");
    require(bytes.capture(tokens({2}), FakeState(1, 100, 2)), "byte pressure two");
    require(bytes.capture(tokens({3}), FakeState(1, 200, 3)), "byte pressure three");
    require(bytes.stats().entries == 1 && bytes.stats().bytes == 220 &&
                bytes.stats().evicted == 2,
            "byte pressure did not evict enough complete states");
}

void test_protection_and_copy_failure() {
    Cache cache(10000, 1);
    FakeState original(2, 100, 7);
    const auto lifetime = original.lifetime();
    require(cache.capture(tokens({1, 2}), original), "capture protected state");
    original.drop();
    require(!lifetime.expired(), "capture borrowed state lifetime");
    auto held = cache.lookup(tokens({1, 2, 3}));
    require(held && held->state.identity() == 7, "protected lookup result");
    cache.clear();
    require(!lifetime.expired() && held->state.identity() == 7,
            "clear invalidated returned owning state");
    held.reset();
    require(lifetime.expired(), "cache retained cleared state");
    require(cache.capture(tokens({1}), FakeState(1, 100, 1)), "copy failure baseline");
    const auto before = cache.stats();
    FakeState replacement(1, 100, 2);
    bool rejected = false;
    FakeState::fail_copy = true;
    try { cache.capture(tokens({2}), replacement); } catch (const std::runtime_error&) { rejected = true; }
    FakeState::fail_copy = false;
    require(rejected, "capture did not protect state before publication");
    require(cache.stats().evicted == before.evicted && cache.stats().captured == before.captured &&
                cache.stats().bytes == before.bytes,
            "failed protection mutated cache");
    expect_match(cache, tokens({1, 9}), 1, 1);
    const auto before_lookup = cache.stats();
    rejected = false;
    FakeState::fail_copy = true;
    try { (void)cache.lookup(tokens({1, 9})); } catch (const std::runtime_error&) { rejected = true; }
    FakeState::fail_copy = false;
    require(rejected && cache.stats().hits == before_lookup.hits,
            "failed lookup copy published demand");
}

void test_churn_and_statistics() {
    Cache cache(1000, 1, collision_hash);
    for (std::int32_t identity = 1; identity <= 300; ++identity) {
        if (identity % 17 == 0) { cache.clear(); }
        require(cache.capture(tokens({identity, identity + 1}), FakeState(2, 100, identity)),
                "churn capture");
        expect_match(cache, tokens({identity - 1, identity, 999}), 0, 0);
        expect_match(cache, tokens({identity, identity + 1, 999}), 2, identity);
        require(cache.stats().entries == 1 && cache.stats().bytes == 132,
                "churn retained stale record");
    }
    require(cache.stats().captured == 300 && cache.stats().hits == 300 && cache.stats().misses == 300,
            "cumulative statistics");
    const auto evicted = cache.stats().evicted;
    cache.clear();
    require(cache.stats().bytes == 0 && cache.stats().entries == 0 &&
                cache.stats().evicted == evicted && cache.stats().captured == 300,
            "clear must reset occupancy, not demand statistics");
    expect_match(cache, tokens({300, 301, 999}), 0, 0);
}

struct OracleEntry {
    Tokens tokens;
    std::uint64_t payload, identity, capture, demand = 0;
};

std::uint64_t oracle_bytes(const OracleEntry& entry) {
    return entry.payload + entry.tokens.size() * 4 + (entry.tokens.size() + 1) * 8;
}

void test_linear_oracle(Cache::LookupHash hash) {
    Cache cache(1536, 5, hash);
    std::vector<OracleEntry> entries;
    std::uint64_t sequence = 0, demand = 0;
    PrefixStateCacheStats stats;
    std::mt19937 random(27419);
    for (unsigned trial = 0; trial < 900; ++trial) {
        Tokens prompt(1 + random() % 9);
        for (auto& token : prompt) { token = static_cast<std::int32_t>(random() % 4); }
        if (trial % 3 != 0) {
            const auto bytes = 1 + random() % 1500;
            OracleEntry candidate{prompt, bytes, trial + 1, ++sequence};
            const auto charge = oracle_bytes(candidate);
            const bool duplicate = std::any_of(entries.begin(), entries.end(), [&](const auto& entry) {
                return entry.tokens == prompt;
            });
            const bool expected = charge <= 1536 && !duplicate;
            require(cache.capture(prompt, FakeState(static_cast<std::uint32_t>(prompt.size()),
                                                    bytes, candidate.identity)) == expected,
                    "capture differs from linear oracle");
            if (expected) {
                while (entries.size() >= 5 || stats.bytes > 1536 - charge) {
                    const auto victim = std::min_element(entries.begin(), entries.end(),
                        [](const auto& left, const auto& right) {
                            if (bool(left.demand) != bool(right.demand)) { return !left.demand; }
                            return (left.demand ? left.demand : left.capture) <
                                   (right.demand ? right.demand : right.capture);
                        });
                    stats.bytes -= oracle_bytes(*victim);
                    entries.erase(victim);
                    ++stats.evicted;
                }
                entries.push_back(candidate);
                stats.bytes += charge;
                ++stats.captured;
            }
        } else {
            auto best = entries.end();
            for (auto entry = entries.begin(); entry != entries.end(); ++entry) {
                if (entry->tokens.size() >= prompt.size() ||
                    !std::equal(entry->tokens.begin(), entry->tokens.end(), prompt.begin())) {
                    continue;
                }
                if (best == entries.end() || entry->tokens.size() > best->tokens.size()) { best = entry; }
            }
            if (best == entries.end()) {
                expect_match(cache, prompt, 0, 0);
                ++stats.misses;
            } else {
                expect_match(cache, prompt, static_cast<std::uint32_t>(best->tokens.size()), best->identity);
                best->demand = ++demand;
                ++stats.hits;
            }
        }
        const auto actual = cache.stats();
        require(actual.entries == entries.size() && actual.bytes == stats.bytes &&
                    actual.hits == stats.hits && actual.misses == stats.misses &&
                    actual.captured == stats.captured && actual.evicted == stats.evicted,
                "cache ledger or retention differs from linear oracle");
    }
}

}

int main() {
    try {
        test_longest_exact_prefix(infernix::runtime::prefix_cache::block_lookup_hash);
        test_longest_exact_prefix(collision_hash);
        test_domains(infernix::runtime::prefix_cache::block_lookup_hash);
        test_domains(collision_hash);
        test_bounds_and_refusal();
        test_retention();
        test_protection_and_copy_failure();
        test_churn_and_statistics();
        test_linear_oracle(infernix::runtime::prefix_cache::block_lookup_hash);
        test_linear_oracle(collision_hash);
        std::puts("DeepSeek prefix state cache: CPU checks passed");
        return 0;
    } catch (const std::exception& error) {
        FakeState::fail_copy = false;
        std::fprintf(stderr, "DeepSeek prefix state cache: %s\n", error.what());
        return 1;
    }
}

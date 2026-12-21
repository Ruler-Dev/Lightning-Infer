// CPU qualification of ExpertTailTier: which experts keep their KV-tail slot as the context grows
// (against an independent byte-extent oracle), and the order fence -> unroute -> RAM release.
// The bank addresses are never dereferenced.
#include "models/deepseek_v41/expert_tail_tier.h"

#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix::models::deepseek_v41;

namespace {
void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <typename Error, typename Function>
void rejects(Function function, const char* message) {
    try {
        function();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

std::byte* address(std::uintptr_t value) { return reinterpret_cast<std::byte*>(value); }

constexpr std::uint32_t kKeys = 128;

struct Fixture {
    int fences = 0;
    std::map<std::uint32_t, int> released;
    ExpertTailTier tier;

    Fixture()
        : tier(kKeys, {[this] { ++fences; },
                       [this](const ExpertTailTier::Lease& ram) {
                           require(!tier.find(ram.key), "RAM released while still routed");
                           ++released[ram.key];
                       }}) {}

    void publish(std::uint32_t key, std::uint64_t bytes) {
        tier.publish({key, 0, 0, bytes, key + 1}, 0.5);
    }

    std::uint32_t fill(std::uint64_t bytes) {
        std::uint32_t key = 0;
        while (tier.vacant()) { publish(key++, bytes); }
        return key;
    }
};

std::vector<CompressedKvBank> banks(std::uint32_t capacity, std::uint32_t ratio) {
    const std::uintptr_t base = 0x100000000ULL;
    return {{address(base), std::size_t(capacity) * 1024, 1024, ratio},
            {address(base * 2), std::size_t(capacity) * 256, 256, ratio}};
}

// Every slot survives exactly while the written rows end at or before its first byte.
void growth(std::uint32_t ratio, std::uint32_t capacity, std::size_t slot_bytes,
            std::uint32_t step) {
    Fixture fixture;
    auto& tier       = fixture.tier;
    const auto lent  = banks(capacity, ratio);
    tier.attach(lent, capacity, slot_bytes, 0);
    const auto count = fixture.fill(slot_bytes);
    std::size_t expected_slots = 0;
    for (const auto& bank : lent) { expected_slots += bank.bytes / slot_bytes; }
    require(count == expected_slots && tier.stats().slots == count &&
                tier.stats().resident == count && tier.stats().uploads == count,
            "slots were not all lent and filled");
    std::vector<std::byte*> frames;
    for (std::uint32_t key = 0; key < count; ++key) { frames.push_back(tier.find(key)); }
    std::uint32_t resident = count;
    for (std::uint32_t end = 1; end <= capacity; end += step) {
        const auto fences = fixture.fences;
        tier.reserve(end);
        std::uint32_t kept = 0;
        for (std::uint32_t key = 0; key < count; ++key) {
            const auto& bank  = frames[key] < lent[1].data ? lent[0] : lent[1];
            const auto offset = static_cast<std::size_t>(frames[key] - bank.data);
            require(offset + slot_bytes <= bank.bytes && offset % 256 == 0, "slot outside its bank");
            const bool free = std::size_t(end / ratio) * bank.stride <= offset;
            require(tier.find(key) == (free ? frames[key] : nullptr),
                    "a slot was kept too long or given back too early");
            require(fixture.released[key] == (free ? 0 : 1), "RAM lease not released exactly once");
            kept += free;
        }
        require(fixture.fences - fences == (kept != resident ? 1 : 0),
                "not exactly one fence per reservation that retires an expert");
        resident = kept;
        require(tier.stats().resident == kept && tier.stats().lendable == kept &&
                    tier.stats().retired == count - kept,
                "gauges differ from the slots");
    }
    // Truncation never lends again.
    tier.reserve(1);
    require(tier.stats().lendable == resident, "a shorter prefix changed the slots");
    tier.retire_all();
    require(!tier.vacant() && !tier.stats().lendable && !tier.stats().resident,
            "retire_all left a slot");
    for (std::uint32_t key = 0; key < count; ++key) {
        require(fixture.released[key] == 1, "retire_all did not release each RAM lease once");
    }
}

void readers() {
    constexpr std::uint32_t capacity = 1024;
    constexpr std::size_t slot       = 208896;
    Fixture fixture;
    auto& tier = fixture.tier;
    tier.attach(banks(capacity, 1), capacity, slot, 0);
    const auto count = fixture.fill(slot);
    const auto last  = count - 1; // the shortest-lived slot: the first bytes of the latents
    require(tier.acquire(last) == tier.find(last) && tier.acquire(last, false),
            "resident not acquired");
    require(tier.stats().hits == 1, "uncounted acquire changed the hits");
    require(!tier.acquire(kKeys - 1), "absent key acquired");
    rejects<std::logic_error>([&] { tier.reserve(capacity); }, "a slot in use was given back");
    require(tier.find(last) && !fixture.released[last], "refused reservation changed the slot");
    rejects<std::logic_error>([&] { (void)tier.drop(last); }, "a replica in use was dropped");
    rejects<std::logic_error>([&] { tier.retire_all(); }, "retire_all ignored a reader");
    tier.release(last);
    tier.release(last);
    rejects<std::logic_error>([&] { tier.release(last); }, "release without a reader accepted");
    tier.reserve(capacity); // the refused reservation can be repeated
    require(!tier.stats().resident && fixture.released[last] == 1, "retry did not retire");
}

void drop_and_limits() {
    constexpr std::uint32_t capacity = 1024;
    constexpr std::size_t slot       = 208896;
    Fixture fixture;
    auto& tier = fixture.tier;
    tier.attach(banks(capacity, 2), capacity, slot, 3);
    require(tier.stats().slots == 3 && fixture.fill(slot) == 3, "slot limit ignored");
    auto* frame = tier.find(1);
    require(tier.drop(1) && !tier.drop(1) && fixture.released[1] == 1 && fixture.fences == 1,
            "drop did not fence and release once");
    require(tier.vacant() == frame, "dropped slot not reusable");
    rejects<std::logic_error>([&] { fixture.publish(0, slot); }, "resident published twice");
    rejects<std::logic_error>([&] { fixture.publish(9, slot + 256); }, "oversized frame accepted");
    fixture.publish(9, 256); // a smaller frame class
    require(tier.find(9) == frame && !tier.vacant(), "replacement in the wrong slot");
    rejects<std::logic_error>([&] { fixture.publish(10, slot); }, "published without a slot");
    require(tier.stats().upload_bytes == 3 * slot + 256, "upload bytes");
    tier.reset_stats();
    const auto stats = tier.stats();
    require(stats.slots == 3 && stats.lendable == 3 && stats.resident == 3 && !stats.uploads &&
                !stats.upload_bytes,
            "reset_stats must clear counters and keep gauges");
    rejects<std::out_of_range>([&] { (void)tier.find(kKeys); }, "key outside the segment");
    rejects<std::invalid_argument>([&] { tier.reserve(capacity + 1); }, "reservation past capacity");
}

void lifecycle() {
    constexpr std::uint32_t capacity = 1024;
    constexpr std::size_t slot       = 208896;
    const auto lent                  = banks(capacity, 1);
    {
        Fixture fixture;
        fixture.tier.retire_all(); // before attachment: nothing to do
        fixture.tier.attach(lent, capacity, slot, 0);
        rejects<std::logic_error>([&] { fixture.tier.attach(lent, capacity, slot, 0); },
                                  "attached twice");
        fixture.tier.reserve(capacity); // empty slots need no fence
        require(!fixture.fences && !fixture.tier.stats().lendable && !fixture.tier.stats().retired,
                "empty slots were fenced or counted as retired");
    }
    {
        Fixture fixture;
        fixture.tier.reserve(1);
        rejects<std::logic_error>([&] { fixture.tier.attach(lent, capacity, slot, 0); },
                                  "attached after rows may have been written");
    }
}
} // namespace

int main() {
    try {
        for (const std::uint32_t ratio : {1U, 2U}) {
            growth(ratio, 1024, 208896, 1);
            // The largest padded frame of DeepSeek V4.1 Flash 1214 at a 128K context.
            growth(ratio, 131072, 10229760, 97);
        }
        readers();
        drop_and_limits();
        lifecycle();
        std::puts("expert_tail_tier=PASS");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "expert_tail_tier=FAIL %s\n", error.what());
        return 1;
    }
}

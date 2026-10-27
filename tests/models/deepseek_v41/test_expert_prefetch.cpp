#include "models/deepseek_v41/expert_prefetch.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdio>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>

using infernix::models::deepseek_v41::ExpertPrefetch;
using namespace std::chrono_literals;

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
    require(rejected, "expected exception");
}

template <typename Predicate>
bool until(Predicate&& predicate) {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!predicate()) {
        if (std::chrono::steady_clock::now() >= deadline) { return false; }
        std::this_thread::yield();
    }
    return true;
}

std::byte original(std::uint32_t key, std::size_t offset) {
    return std::byte((key * 31 + offset * 7 + 19) % 256);
}

void peer_host_and_initial_fill() {
    const std::array<std::uint64_t, 2> sizes{8, 8};
    std::array<std::byte, 8> owner_bytes{}, worker_bytes{}, output{};
    const std::array owner_regions{std::span<std::byte>(owner_bytes)};
    const std::array worker_regions{std::span<std::byte>(worker_bytes)};
    unsigned source_reads = 0;
    ExpertPrefetch owner(sizes, owner_regions, [&](std::uint32_t key, std::span<std::byte> bytes) {
        ++source_reads;
        for (std::size_t offset = 0; offset < bytes.size(); ++offset) {
            bytes[offset] = original(key, offset);
        }
        return bytes.size();
    });
    require(!owner.copy_resident(0, output), "absent peer unexpectedly read source");
    const auto first = owner.load(0, {}, false);
    require(first.has_value(), "initial host fill failed");
    owner.release(*first);
    const std::array<std::uint32_t, 1> hot{1};
    for (int round = 0; round < 8; ++round) { owner.touch(hot); }
    require(!owner.load(1, {}, false) && source_reads == 1,
            "initial host fill evicted or read spill");
    ExpertPrefetch worker(sizes, worker_regions,
                          [&](std::uint32_t key, std::span<std::byte> bytes) {
                              require(owner.copy_resident(key, bytes), "peer resident copy missed");
                              return std::uint64_t(0);
                          });
    const auto copied = worker.load(0);
    require(copied.has_value() && source_reads == 1, "peer copy read source again");
    worker.release(*copied);
    require(worker.stats().read_bytes == 0 && worker.stats().source_loads == 0,
            "RAM peer copy counted as SSD traffic");
    require(worker.copy_resident(0, output) && output == owner_bytes,
            "peer copy changed original bytes");
    require(worker.stats().demand_requests == 1 && worker.stats().ready_hits == 0 &&
                owner.stats().demand_requests == 2 && owner.stats().ready_hits == 0,
            "peer copies contaminated demand RAM hit rate");
    rejects([&] { worker.copy_resident(0, std::span<std::byte>(output).first(7)); });
}

void verify(const ExpertPrefetch& cache, const ExpertPrefetch::Lease& lease) {
    const auto bytes = cache.bytes(lease);
    for (std::size_t offset = 0; offset < bytes.size(); ++offset) {
        require(bytes[offset] == original(lease.key, offset), "original bytes changed");
    }
}

struct Reader {
    std::mutex mutex;
    std::condition_variable changed;
    bool allowed = false, fail = false;
    std::uint32_t permits      = 0;
    std::uint32_t active_reads = 0, peak_reads = 0;
    std::vector<std::uint32_t> calls;
    std::vector<std::thread::id> threads;

    std::uint64_t read(std::uint32_t key, std::span<std::byte> target) {
        std::unique_lock lock(mutex);
        calls.push_back(key);
        threads.push_back(std::this_thread::get_id());
        ++active_reads;
        peak_reads     = std::max(peak_reads, active_reads);
        target.front() = std::byte{0xee};
        changed.notify_all();
        const bool completed = changed.wait_for(lock, 5s, [&] { return allowed || permits; });
        if (completed && !allowed) { --permits; }
        --active_reads;
        if (!completed) { throw std::runtime_error("synthetic reader barrier timeout"); }
        if (fail) { throw std::runtime_error("synthetic read failure"); }
        for (std::size_t offset = 0; offset < target.size(); ++offset) {
            target[offset] = original(key, offset);
        }
        return target.size();
    }

    void entered(std::size_t count) {
        std::unique_lock lock(mutex);
        require(changed.wait_for(lock, 2s, [&] { return calls.size() >= count; }),
                "reader did not enter");
    }

    void open(bool failure = false) {
        std::lock_guard lock(mutex);
        fail    = failure;
        allowed = true;
        changed.notify_all();
    }

    void allow_one() {
        std::lock_guard lock(mutex);
        ++permits;
        changed.notify_all();
    }

    ExpertPrefetch::Reader callback() {
        return [this](auto key, auto target) { return read(key, target); };
    }
};

struct OpenOnExit {
    Reader& reader;

    ~OpenOnExit() { reader.open(); }
};

void disabled_and_no_host_tier() {
    Reader reader;
    reader.open();
    std::array<std::byte, 24> memory{};
    const std::array<std::uint64_t, 2> sizes{8, 16};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback());
    const std::array keys{0U, 1U};
    require(reader.calls.empty(), "constructor performed I/O");
    cache.prefetch(keys);
    cache.drain();
    require(reader.calls.empty(), "disabled prefetch performed I/O");
    const auto lease = cache.load(0);
    require(lease.has_value(), "synchronous demand missing");
    verify(cache, *lease);
    require(cache.bytes(*lease).data() == memory.data(), "cache copied its borrowed buffer");
    cache.release(*lease);
    const auto hit = cache.load(0);
    cache.release(*hit);
    require(reader.calls.size() == 1 && reader.threads[0] == std::this_thread::get_id(),
            "disabled path did not stay synchronous");

    ExpertPrefetch no_host(sizes, {}, reader.callback(), 2);
    no_host.prefetch(keys);
    no_host.drain();
    require(reader.calls.size() == 1 && !no_host.load(0), "no-host tier started a read");
    std::array<std::byte, 8> landing{};
    no_host.read_into(0, landing);
    for (std::size_t offset = 0; offset < landing.size(); ++offset) {
        require(landing[offset] == original(0, offset), "landing bytes changed");
    }
    require(no_host.stats().submitted == 0 && no_host.stats().capacity_bytes == 0,
            "no-host tier allocated frames");
}

void completion_dedupe_and_bounds() {
    Reader reader;
    std::array<std::byte, 24> memory{};
    const std::array<std::uint64_t, 3> sizes{8, 16, 24};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback(), 2);
    OpenOnExit cleanup{reader};
    require(reader.calls.empty(), "opt-in constructor started I/O");
    const std::array predictions{0U, 0U, 1U, 2U};
    cache.prefetch(predictions);
    reader.entered(1);
    const auto loading = cache.stats();
    require(loading.loading == 1 && loading.queued == 1 && loading.used_bytes == 24,
            "in-flight queue or byte bound exceeded");
    require(cache.saved_state().ranked.empty(), "partial read published ready");
    const std::array duplicate{0U, 1U};
    cache.prefetch(duplicate);
    auto demand            = std::async(std::launch::async, [&] { return cache.load(0); });
    const bool waiting     = until([&] { return cache.stats().waits == 1; });
    const bool unpublished = demand.wait_for(0ms) != std::future_status::ready;
    reader.open();
    const auto lease = demand.get();
    require(waiting && unpublished, "matching demand did not wait for original bytes");
    require(lease.has_value(), "matching prefetch was not consumed");
    verify(cache, *lease);
    cache.release(*lease);
    cache.drain();
    const auto second = cache.load(1);
    verify(cache, *second);
    cache.release(*second);
    const auto complete = cache.stats();
    require(complete.submitted == 2 && complete.deduplicated == 3 && complete.dropped == 1,
            "prefetch admission counters");
    require(complete.demand_requests == 2 && complete.ready_hits == 1,
            "waiting on SSD prefetch counted as an already-ready RAM hit");
    require(complete.reads == 2 && complete.source_loads == 2 && complete.read_bytes == 24 &&
                complete.hits == 2 && complete.waits == 1 && complete.misses == 0,
            "prefetch consumption or read counters");
    require(reader.threads[0] != std::this_thread::get_id() &&
                reader.threads[0] == reader.threads[1],
            "prediction reads did not use one background reader");
    const auto saved = cache.saved_state();
    cache.reset_stats();
    const auto reset = cache.stats();
    require(reset.source_loads == 0 && reset.hits == 0 && reset.used_bytes == 24 &&
                reset.capacity_bytes == 24 && cache.saved_state().ranked == saved.ranked,
            "stats reset changed residency");
}

void loading_and_held_ownership() {
    Reader reader;
    reader.open();
    std::array<std::byte, 24> memory{};
    const std::array<std::uint64_t, 4> sizes{8, 8, 16, 24};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback(), 2);
    OpenOnExit cleanup{reader};
    const std::array first{0U};
    cache.touch(first);
    const auto held = cache.load(0);
    require(held.has_value(), "initial held frame missing");
    {
        std::lock_guard lock(reader.mutex);
        reader.allowed = false;
    }
    const std::array prediction{2U};
    cache.prefetch(prediction);
    reader.entered(2);
    const std::array replacement{3U};
    cache.touch(replacement);
    require(!cache.load(3), "loading or held record evicted");
    verify(cache, *held);
    require(cache.stats().used_bytes == 24, "ownership byte accounting");
    cache.release(*held);
    require(!cache.load(3), "loading frame evicted after unrelated reader release");
    reader.open();
    cache.drain();
    const auto large = cache.load(3);
    require(large.has_value() && large->bytes == 24, "exact-size rebalance failed");
    verify(cache, *large);
    rejects([&] { cache.release(*held); });
    cache.release(*large);
    rejects([&] { cache.release(*large); });
    require(cache.stats().used_bytes == 24, "rebalance exceeded host budget");
}

void queued_matching_demand() {
    Reader reader;
    std::array<std::byte, 16> memory{};
    const std::array<std::uint64_t, 2> sizes{8, 8};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback(), 2);
    OpenOnExit cleanup{reader};
    const std::array keys{0U, 1U};
    cache.prefetch(keys);
    reader.entered(1);
    auto demand            = std::async(std::launch::async, [&] { return cache.load(1); });
    const bool waited      = until([&] { return cache.stats().waits == 1; });
    const bool unpublished = demand.wait_for(0ms) != std::future_status::ready;
    reader.open();
    const auto lease = demand.get();
    cache.drain();
    require(waited && unpublished && lease.has_value(), "queued matching demand did not wait");
    verify(cache, *lease);
    cache.release(*lease);
    require(reader.calls == std::vector<std::uint32_t>{0, 1} && cache.stats().source_loads == 2 &&
                cache.stats().hits == 1,
            "queued matching demand issued duplicate source read");
}

void global_reader_serialization_and_cancel() {
    Reader reader;
    std::array<std::byte, 8> first_memory{}, second_memory{}, landing{};
    const std::array<std::uint64_t, 3> sizes{8, 8, 8};
    const std::array first_buffers{std::span<std::byte>(first_memory)};
    const std::array second_buffers{std::span<std::byte>(second_memory)};
    ExpertPrefetch first(sizes, first_buffers, reader.callback(), 1);
    ExpertPrefetch second(sizes, second_buffers, reader.callback(), 1);
    ExpertPrefetch demand_only(sizes, {}, reader.callback());
    OpenOnExit cleanup{reader};
    const std::array first_key{0U}, second_key{1U};
    first.prefetch(first_key);
    reader.entered(1);
    second.prefetch(second_key);
    const bool second_loading = until([&] { return second.stats().loading == 1; });
    std::promise<void> started;
    auto entered = started.get_future();
    auto demand  = std::async(std::launch::async, [&] {
        started.set_value();
        demand_only.read_into(2, landing);
    });
    entered.wait();
    const bool demand_queued  = until([&] { return demand_only.stats().waits == 1; });
    std::size_t blocked_calls = 0;
    {
        std::lock_guard lock(reader.mutex);
        blocked_calls = reader.calls.size();
    }
    auto cancellation = std::async(std::launch::async, [&] { second.cancel(); });
    const bool cancelled_before_release =
        until([&] { return cancellation.wait_for(0ms) == std::future_status::ready; });
    const bool blocked_demand = demand.wait_for(0ms) != std::future_status::ready;
    reader.open();
    first.drain();
    demand.get();
    cancellation.get();
    second.drain();
    require(second_loading && demand_queued && cancelled_before_release && blocked_calls == 1 &&
                blocked_demand && reader.peak_reads == 1 && second.stats().reads == 0 &&
                second.stats().used_bytes == 0,
            "source callbacks overlapped across DeepSeek residencies");
    for (std::size_t offset = 0; offset < landing.size(); ++offset) {
        require(landing[offset] == original(2, offset), "global demand bytes changed");
    }
}

void queued_demand_priority() {
    Reader reader;
    std::array<std::byte, 32 * 8> memory{};
    std::array<std::byte, 8> first_landing{}, second_landing{};
    std::array<std::uint64_t, 34> sizes;
    sizes.fill(8);
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch predictions(sizes, buffers, reader.callback(), 32);
    ExpertPrefetch first_demand(sizes, {}, reader.callback());
    ExpertPrefetch second_demand(sizes, {}, reader.callback());
    OpenOnExit cleanup{reader};
    std::array<std::uint32_t, 32> keys;
    for (std::uint32_t key = 0; key < keys.size(); ++key) { keys[key] = key; }
    predictions.prefetch(keys);
    reader.entered(1);
    auto first = std::async(std::launch::async, [&] { first_demand.read_into(32, first_landing); });
    auto second =
        std::async(std::launch::async, [&] { second_demand.read_into(33, second_landing); });
    const bool both_queued =
        until([&] { return first_demand.stats().waits == 1 && second_demand.stats().waits == 1; });
    const bool first_blocked  = first.wait_for(0ms) != std::future_status::ready;
    const bool second_blocked = second.wait_for(0ms) != std::future_status::ready;
    reader.allow_one();
    reader.entered(2);
    reader.allow_one();
    reader.entered(3);
    std::vector<std::uint32_t> admitted;
    {
        std::lock_guard lock(reader.mutex);
        admitted = reader.calls;
    }
    reader.open();
    first.get();
    second.get();
    predictions.drain();
    const bool demands_first =
        admitted.size() == 3 && admitted[0] == 0 &&
        ((admitted[1] == 32 && admitted[2] == 33) || (admitted[1] == 33 && admitted[2] == 32));
    require(both_queued && first_blocked && second_blocked && demands_first,
            "waiting demands did not precede the next prediction");
    require(reader.peak_reads == 1 && reader.calls.size() == 34 && predictions.stats().reads == 32,
            "priority gate lost reads or overlapped callbacks");
    for (std::size_t offset = 0; offset < first_landing.size(); ++offset) {
        require(first_landing[offset] == original(32, offset) &&
                    second_landing[offset] == original(33, offset),
                "priority admission changed demand bytes");
    }
}

void cancellation_and_reuse() {
    Reader reader;
    std::array<std::byte, 24> memory{};
    const std::array<std::uint64_t, 3> sizes{8, 8, 8};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback(), 3);
    OpenOnExit cleanup{reader};
    const std::array keys{0U, 1U, 2U};
    cache.prefetch(keys);
    reader.entered(1);
    auto cancellation  = std::async(std::launch::async, [&] { cache.cancel(); });
    const bool dropped = until([&] { return cache.stats().queued == 0; });
    const auto active  = cache.stats();
    const bool joined  = cancellation.wait_for(0ms) != std::future_status::ready;
    reader.open();
    cancellation.get();
    require(dropped && joined && active.used_bytes == 8 && active.loading == 1,
            "cancel reused active destination before I/O completed");
    const auto cancelled = cache.stats();
    require(cancelled.cancelled == 3 && cancelled.reads == 1 && cancelled.used_bytes == 0 &&
                cache.saved_state().ranked.empty(),
            "cancel published stale bytes or retained reservations");
    const std::array next{1U};
    cache.prefetch(next);
    cache.drain();
    const auto lease = cache.load(1);
    verify(cache, *lease);
    cache.release(*lease);
    require(cache.stats().hits == 1 && cache.stats().reads == 2, "cancel poisoned later work");
}

void worker_error_surfaces_and_releases() {
    Reader reader;
    std::array<std::byte, 16> memory{};
    const std::array<std::uint64_t, 2> sizes{8, 8};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback(), 2);
    OpenOnExit cleanup{reader};
    const std::array keys{0U, 1U};
    cache.prefetch(keys);
    reader.entered(1);
    auto demand        = std::async(std::launch::async, [&] { return cache.load(0); });
    const bool waiting = until([&] { return cache.stats().waits == 1; });
    reader.open(true);
    rejects([&] { demand.get(); });
    require(waiting, "error test demand did not reach matching wait");
    rejects([&] { cache.drain(); });
    rejects([&] { cache.prefetch(keys); });
    rejects([&] { cache.load(1); });
    rejects([&] { cache.touch(keys); });
    rejects([&] { cache.saved_state(); });
    rejects([&] { cache.reset_stats(); });
    rejects([&] { cache.cancel(); });
    const auto failed = cache.stats();
    require(failed.errors == 1 && failed.reads == 1 && failed.source_loads == 1 &&
                failed.cancelled == 1 && failed.used_bytes == 0 && failed.loading == 0 &&
                failed.queued == 0,
            "worker error leaked frames or continued queued I/O");
}

void synchronous_error_and_validation() {
    Reader reader;
    reader.open(true);
    std::array<std::byte, 8> memory{};
    const std::array<std::uint64_t, 2> sizes{8, 8};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback());
    rejects([&] { cache.load(0); });
    require(cache.stats().used_bytes == 0, "demand error leaked loading frame");
    reader.open();
    const auto lease = cache.load(0);
    verify(cache, *lease);
    cache.release(*lease);
    const std::array invalid{0U, 2U};
    rejects([&] { cache.prefetch(invalid); });
    rejects([&] { cache.load(2); });
    rejects([&] { cache.read_into(0, std::span<std::byte>(memory).first(7)); });
    rejects([&] { ExpertPrefetch invalid_cache(sizes, buffers, reader.callback(), 1025); });
    rejects([&] { ExpertPrefetch invalid_cache(sizes, buffers, {}); });
    require(cache.stats().source_loads == 2, "invalid request performed I/O");
}

void destructor_joins_reader() {
    Reader reader;
    std::array<std::byte, 8> memory{};
    const std::array<std::uint64_t, 1> sizes{8};
    const std::array buffers{std::span<std::byte>(memory)};
    auto cache = std::make_unique<ExpertPrefetch>(sizes, buffers, reader.callback(), 1);
    OpenOnExit cleanup{reader};
    const std::array key{0U};
    cache->prefetch(key);
    reader.entered(1);
    std::promise<void> started;
    auto entered = started.get_future();
    auto destruction =
        std::async(std::launch::async, [owned = std::move(cache), &started]() mutable {
            started.set_value();
            owned.reset();
        });
    entered.wait();
    const bool joined = destruction.wait_for(0ms) != std::future_status::ready;
    reader.open();
    destruction.get();
    require(joined && reader.calls.size() == 1, "destructor did not join its active reader");
    const auto stable = memory;
    std::this_thread::yield();
    require(memory == stable, "reader retained borrowed RAM after destruction");
}

void warm_state_and_prediction_serials() {
    Reader reader;
    reader.open();
    std::array<std::byte, 8> memory{};
    const std::array<std::uint64_t, 2> sizes{8, 8};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback(), 1);
    ExpertPrefetch::SavedState seed{{2, 0}, {0}};
    cache.seed_counts(seed, 1);
    require(reader.calls.empty() && cache.saved_state().ranked.empty(),
            "warm count seed published unread bytes");
    require(cache.saved_state().counts[0] == 1, "warm count cap ignored");
    const std::array first{0U};
    cache.prefetch(first);
    cache.drain();
    rejects([&] { cache.seed_counts(seed, 1); });
    const std::array second{1U};
    cache.touch(second);
    const auto replacement = cache.load(1);
    require(replacement.has_value(), "prediction victim did not rebalance");
    cache.release(*replacement);
    cache.touch(first);
    cache.touch(first);
    const auto reread = cache.load(0);
    require(reread.has_value(), "evicted prediction did not reload");
    verify(cache, *reread);
    cache.release(*reread);
    require(cache.stats().hits == 0 && cache.stats().misses == 2 && cache.stats().source_loads == 3,
            "stale prediction serial counted as a hit");
}

ExpertPrefetch::Writer original_writer(std::uint32_t key, std::uint64_t size, unsigned& calls) {
    return [key, size, &calls](std::span<std::byte> target) {
        require(target.size() == size, "writeback writer received wrong key size");
        ++calls;
        for (std::size_t offset = 0; offset < target.size(); ++offset) {
            target[offset] = original(key, offset);
        }
    };
}

void writeback_original_and_validation() {
    Reader reader;
    reader.open();
    std::array<std::byte, 24> memory{};
    const std::array<std::uint64_t, 2> sizes{8, 16};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback());
    unsigned writes = 0;
    require(cache.store(0, original_writer(0, 8, writes)) &&
                cache.store(1, original_writer(1, 16, writes)), "writeback fill failed");
    const auto filled = cache.stats();
    require(writes == 2 && filled.used_bytes == 24 && filled.source_loads == 0 &&
                filled.read_bytes == 0 && filled.reads == 0 && filled.source_seconds == 0 &&
                filled.demand_requests == 0, "writeback counted source or demand I/O");
    const auto first = cache.load(0), second = cache.load(1);
    require(first && second, "written frames were not published");
    verify(cache, *first);
    verify(cache, *second);
    require(cache.store(0, [](std::span<std::byte>) {
        throw std::runtime_error("ready writeback invoked writer");
    }), "ready leased writeback did not deduplicate");
    rejects([&] { cache.store(0, {}); });
    rejects([&] { cache.store(2, original_writer(2, 8, writes)); });
    const std::array invalid{2U};
    rejects([&] { cache.store(0, original_writer(0, 8, writes), invalid); });
    rejects([&] { cache.discard_ready(2); });
    cache.release(*first);
    cache.release(*second);
    require(reader.calls.empty() && writes == 2 && cache.stats().source_loads == 0 &&
                cache.stats().read_bytes == 0, "writeback or validation read source");
}

void writeback_capacity_protection_and_eviction() {
    Reader reader;
    reader.open();
    std::array<std::byte, 8> memory{}, output{};
    const std::array<std::uint64_t, 3> sizes{8, 8, 16};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback());
    unsigned writes = 0;
    require(cache.store(0, original_writer(0, 8, writes)), "initial writeback failed");
    const auto held = cache.load(0);
    require(held.has_value(), "written frame cannot be leased");
    const std::array hot{1U}, protect{0U};
    for (int round = 0; round < 8; ++round) { cache.touch(hot); }
    require(!cache.store(1, original_writer(1, 8, writes)), "default writeback evicted");
    require(!cache.store(1, original_writer(1, 8, writes), {}, true),
            "writeback evicted a leased frame");
    rejects([&] { cache.discard_ready(0); });
    verify(cache, *held);
    cache.release(*held);
    require(!cache.store(1, original_writer(1, 8, writes), protect, true),
            "writeback evicted a protected frame");
    require(writes == 1, "failed reservation invoked writer");
    require(cache.store(1, original_writer(1, 8, writes), {}, true),
            "explicit writeback eviction failed");
    require(!cache.copy_resident(0, output) && cache.copy_resident(1, output),
            "writeback eviction retained wrong key");
    for (std::size_t offset = 0; offset < output.size(); ++offset) {
        require(output[offset] == original(1, offset), "evicted writeback changed bytes");
    }
    require(!cache.store(2, original_writer(2, 16, writes), {}, true),
            "oversized writeback admitted");
    ExpertPrefetch no_host(sizes, {}, reader.callback());
    require(!no_host.store(0, original_writer(0, 8, writes)), "no-host writeback admitted");
    require(writes == 2 && reader.calls.empty() && cache.stats().read_bytes == 0,
            "capacity refusal invoked writer or source");
}

void writeback_failure_and_reuse() {
    Reader reader;
    reader.open();
    std::array<std::byte, 8> memory{}, output{};
    const std::array<std::uint64_t, 2> sizes{8, 8};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback());
    rejects([&] {
        cache.store(0, [](std::span<std::byte> target) {
            target.front() = std::byte{0xee};
            throw std::runtime_error("synthetic writeback failure");
        });
    });
    require(cache.stats().used_bytes == 0 && !cache.copy_resident(0, output),
            "failed writer published or retained frame");
    for (const auto& usage : cache.classes()) {
        require(usage.loading == 0 && usage.readers == 0, "failed writer leaked ownership");
    }
    cache.drain();
    cache.cancel();
    unsigned writes = 0;
    require(cache.store(1, original_writer(1, 8, writes)), "cancelled frame was not reusable");
    require(cache.discard_ready(1) && !cache.discard_ready(1), "written frame discard failed");
    require(cache.store(0, original_writer(0, 8, writes)), "failed key could not be retried");
    const auto lease = cache.load(0);
    require(lease.has_value(), "retried writer not published");
    verify(cache, *lease);
    cache.release(*lease);
    require(reader.calls.empty() && cache.stats().source_loads == 0 &&
                cache.stats().read_bytes == 0, "writeback recovery read source");
}

void writeback_pending_keys() {
    Reader reader;
    std::array<std::byte, 24> memory{};
    const std::array<std::uint64_t, 3> sizes{8, 8, 8};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback(), 3);
    OpenOnExit cleanup{reader};
    const std::array keys{0U, 1U, 2U};
    cache.prefetch(keys);
    reader.entered(1);
    std::atomic<unsigned> writes{0};
    const auto writer = [&](std::span<std::byte>) { ++writes; };
    auto first = std::async(std::launch::async, [&] { return cache.store(0, writer); });
    auto second = std::async(std::launch::async, [&] { return cache.store(1, writer); });
    const bool waited = until([&] { return cache.stats().waits == 2; });
    const bool unpublished = first.wait_for(0ms) != std::future_status::ready &&
                             second.wait_for(0ms) != std::future_status::ready;
    reader.allow_one();
    reader.entered(2);
    const bool first_finished = first.wait_for(2s) == std::future_status::ready;
    reader.allow_one();
    reader.entered(3);
    const bool second_finished = second.wait_for(2s) == std::future_status::ready;
    reader.open();
    const bool first_stored = first.get(), second_stored = second.get();
    cache.drain();
    require(waited && unpublished && first_finished && second_finished && first_stored &&
                second_stored && writes.load() == 0, "writeback did not wait only for its key");
    require(reader.calls == std::vector<std::uint32_t>{0, 1, 2} &&
                cache.stats().source_loads == 3 && cache.stats().read_bytes == 24,
            "pending writeback issued duplicate source I/O");
}

void writeback_writer_ownership() {
    Reader source, writer;
    source.open();
    std::array<std::byte, 16> memory{};
    std::array<std::byte, 8> output{};
    const std::array<std::uint64_t, 2> sizes{8, 8};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, source.callback());
    OpenOnExit cleanup{writer};
    auto stored = std::async(std::launch::async, [&] {
        return cache.store(0, [&](std::span<std::byte> target) { writer.read(0, target); });
    });
    writer.entered(1);
    const bool hidden = !cache.copy_resident(0, output);
    bool busy = false;
    try { cache.discard_ready(0); } catch (const std::logic_error&) { busy = true; }
    auto drained = std::async(std::launch::async, [&] { cache.drain(); });
    const bool drain_waited = drained.wait_for(20ms) != std::future_status::ready;
    auto cancelled = std::async(std::launch::async, [&] { cache.cancel(); });
    const bool cancel_waited = cancelled.wait_for(20ms) != std::future_status::ready;
    writer.open();
    const bool success = stored.get();
    drained.get();
    cancelled.get();
    require(hidden && busy && drain_waited && cancel_waited && success,
            "writer did not retain exclusive ownership or demand accounting");
    const auto lease = cache.load(0);
    require(lease.has_value(), "writer completion did not publish");
    verify(cache, *lease);
    cache.release(*lease);
    require(source.calls.empty() && cache.stats().read_bytes == 0,
            "writer transaction used source reader");
}

void discard_ready_key_locality() {
    Reader reader;
    std::array<std::byte, 24> memory{};
    const std::array<std::uint64_t, 3> sizes{8, 8, 8};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback(), 2);
    OpenOnExit cleanup{reader};
    unsigned writes = 0;
    require(cache.store(2, original_writer(2, 8, writes)), "ready discard setup failed");
    const std::array keys{0U, 1U};
    cache.prefetch(keys);
    reader.entered(1);
    auto ready = std::async(std::launch::async, [&] { return cache.discard_ready(2); });
    const bool ready_finished = ready.wait_for(2s) == std::future_status::ready;
    auto active = std::async(std::launch::async, [&] { return cache.discard_ready(0); });
    auto queued = std::async(std::launch::async, [&] { return cache.discard_ready(1); });
    const bool waited = until([&] { return cache.stats().waits == 2; });
    reader.allow_one();
    reader.entered(2);
    const bool active_finished = active.wait_for(2s) == std::future_status::ready;
    reader.open();
    const bool ready_removed = ready.get(), active_removed = active.get(), queued_removed = queued.get();
    cache.drain();
    require(ready_finished && waited && active_finished && ready_removed && active_removed &&
                queued_removed && cache.stats().used_bytes == 0,
            "discard drained unrelated keys or failed to wait for matching key");
}

void discard_ready_demand_busy() {
    Reader reader;
    std::array<std::byte, 16> memory{};
    const std::array<std::uint64_t, 2> sizes{8, 8};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback());
    OpenOnExit cleanup{reader};
    unsigned writes = 0;
    require(cache.store(1, original_writer(1, 8, writes)), "demand discard setup failed");
    auto demand = std::async(std::launch::async, [&] { return cache.load(0); });
    reader.entered(1);
    bool rejected = false;
    try { cache.discard_ready(0); } catch (const std::logic_error&) { rejected = true; }
    const bool unrelated_removed = cache.discard_ready(1);
    reader.open();
    const auto lease = demand.get();
    require(rejected && unrelated_removed && lease.has_value(),
            "discard waited for demand reader or removed its loading frame");
    verify(cache, *lease);
    cache.release(*lease);
}

void exclusive_writeback_exchange() {
    const std::array<std::uint64_t, 8> frame_classes{8, 16, 24, 32, 40, 48, 56, 64};
    for (const auto frame_bytes : frame_classes) {
        Reader reader;
        reader.open();
        std::vector<std::byte> gpu_memory(2 * frame_bytes), host_memory(2 * frame_bytes);
        std::vector<std::byte> stage(frame_bytes), copied(frame_bytes);
        const std::array<std::uint64_t, 4> sizes{frame_bytes, frame_bytes, frame_bytes, frame_bytes};
        const std::array gpu_regions{2 * frame_bytes};
        const std::array host_regions{std::span<std::byte>(host_memory)};
        infernix::models::deepseek_v41::ExpertClassCache gpu(sizes, gpu_regions);
        ExpertPrefetch host(sizes, host_regions, reader.callback());
        const auto gpu_bytes = [&](const ExpertPrefetch::Lease& lease) {
            require(lease.region == 0, "simulated GPU lease region changed");
            return std::span<std::byte>(gpu_memory).subspan(
                static_cast<std::size_t>(lease.offset), static_cast<std::size_t>(lease.bytes));
        };
        unsigned writes = 0;
        for (std::uint32_t key = 0; key < 2; ++key) {
            const auto lease = gpu.reserve(key);
            require(lease.has_value(), "simulated GPU fill failed");
            auto bytes = gpu_bytes(*lease);
            for (std::size_t offset = 0; offset < bytes.size(); ++offset) {
                bytes[offset] = original(key, offset);
            }
            gpu.publish(*lease);
            gpu.release(*lease);
        }
        require(host.store(2, original_writer(2, frame_bytes, writes)) &&
                    host.store(3, original_writer(3, frame_bytes, writes)), "exclusive RAM fill failed");
        const auto verify_union = [&] {
            for (std::uint32_t key = 0; key < sizes.size(); ++key) {
                if (const auto lease = gpu.acquire(key)) {
                    const auto bytes = gpu_bytes(*lease);
                    for (std::size_t offset = 0; offset < bytes.size(); ++offset) {
                        require(bytes[offset] == original(key, offset), "GPU exchange changed bytes");
                    }
                    gpu.release(*lease);
                    require(!host.copy_resident(key, copied), "GPU/RAM duplicate after exchange");
                } else {
                    require(host.copy_resident(key, copied), "exclusive union lost key");
                    for (std::size_t offset = 0; offset < copied.size(); ++offset) {
                        require(copied[offset] == original(key, offset), "RAM exchange changed bytes");
                    }
                }
            }
            require(gpu.used_bytes() == 2 * frame_bytes &&
                        host.stats().used_bytes == 2 * frame_bytes, "exchange lost capacity");
        };
        std::uint32_t swaps = 0, refusals = 0, writebacks = 0;
        const auto visit = [&](std::uint32_t key) {
            const std::array selected{key};
            gpu.touch(selected);
            host.touch(selected);
            if (const auto resident = gpu.acquire(key)) {
                gpu.release(*resident);
            } else {
                const auto incoming = host.load(key, {}, false);
                require(incoming.has_value(), "GPU miss was not resident in RAM");
                const auto bytes = host.bytes(*incoming);
                std::memcpy(stage.data(), bytes.data(), stage.size());
                host.release(*incoming);
                require(host.discard_ready(key), "incoming RAM frame was not released");
                const auto destination = gpu.reserve(key, {}, true,
                    [&](const ExpertPrefetch::Lease& victim) {
                        return host.store(victim.key, [&](std::span<std::byte> target) {
                            const auto source = gpu_bytes(victim);
                            std::memcpy(target.data(), source.data(), target.size());
                            ++writebacks;
                        });
                    });
                if (destination) {
                    const auto target = gpu_bytes(*destination);
                    std::memcpy(target.data(), stage.data(), stage.size());
                    gpu.publish(*destination);
                    gpu.release(*destination);
                    ++swaps;
                } else {
                    require(host.store(key, [&](std::span<std::byte> target) {
                        std::memcpy(target.data(), stage.data(), target.size());
                    }), "refused GPU reservation lost staged incoming");
                    ++refusals;
                }
            }
            verify_union();
        };
        verify_union();
        const std::array residents{0U, 1U};
        const std::array incoming{2U};
        for (int round = 0; round < 8; ++round) { gpu.touch(residents); }
        visit(2);
        require(refusals == 1, "exchange did not exercise refusal restore");
        for (int round = 0; round < 16; ++round) { gpu.touch(incoming); }
        visit(2);
        require(swaps == 1, "exchange did not exercise GPU victim writeback");
        std::uint32_t random = 0x5eed1234U;
        for (int round = 0; round < 2000; ++round) {
            random = random * 1664525U + 1013904223U;
            visit((random >> 16) & 3U);
        }
        const auto stats = host.stats();
        require(writebacks == swaps && reader.calls.empty() && stats.source_loads == 0 &&
                    stats.read_bytes == 0 && stats.reads == 0 && stats.source_seconds == 0,
                "exclusive exchange issued source reads or lost victim writeback");
    }
}

void ready_lookup_and_metrics() {
    Reader reader;
    reader.open();
    const std::array<std::uint64_t, 2> sizes{8, 8};
    std::array<std::byte, 8> memory{};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback());
    unsigned writes = 0;
    require(cache.store(0, original_writer(0, 8, writes)), "ready lookup fill failed");
    const auto& view = cache;
    require(view.contains(0) && !view.contains(1), "contains changed ready visibility");
    require(cache.stats().demand_requests == 0 && cache.stats().host_hits == 0 &&
                cache.stats().ready_hits == 0, "contains changed demand metrics");
    rejects([&] { cache.acquire_ready(2); });
    rejects([&] { view.contains(2); });
    const auto held = cache.acquire_ready(0);
    require(held.has_value() && !cache.acquire_ready(1), "ready-only lookup admitted a miss");
    verify(cache, *held);
    const std::array incoming{1U};
    for (int round = 0; round < 16; ++round) { cache.touch(incoming); }
    require(!cache.store(1, original_writer(1, 8, writes), {}, true) && writes == 1,
            "ready-only lease did not protect its frame");
    rejects([&] { cache.discard_ready(0); });
    cache.release(*held);
    require(cache.store(1, original_writer(1, 8, writes), {}, true),
            "released ready-only lease still protected its frame");
    require(!view.contains(0) && view.contains(1), "contains did not observe replacement");
    const auto replaced = cache.acquire_ready(1);
    require(replaced.has_value(), "replacement ready-only lookup missed");
    verify(cache, *replaced);
    cache.release(*replaced);
    const auto stats = cache.stats();
    require(stats.demand_requests == 3 && stats.host_hits == 2 && stats.ready_hits == 2 &&
                stats.waits == 0 && stats.reads == 0 && stats.source_loads == 0 &&
                stats.read_bytes == 0 && reader.calls.empty(),
            "ready-only lookup metrics or no-I/O contract changed");
    require(cache.classes().front().readers == 0, "contains leaked a reader lease");
}

void ready_lookup_loading() {
    {
        Reader source, writer;
        source.open();
        const std::array<std::uint64_t, 2> sizes{8, 8};
        std::array<std::byte, 16> memory{};
        const std::array buffers{std::span<std::byte>(memory)};
        ExpertPrefetch cache(sizes, buffers, source.callback());
        OpenOnExit cleanup{writer};
        auto stored = std::async(std::launch::async, [&] {
            return cache.store(0, [&](std::span<std::byte> target) { writer.read(0, target); });
        });
        writer.entered(1);
        const auto loading = cache.acquire_ready(0);
        const auto missing = cache.acquire_ready(1);
        const bool hidden = !cache.contains(0) && !cache.contains(1);
        const auto stats = cache.stats();
        writer.open();
        const bool published = stored.get();
        require(!loading && !missing && hidden && published && stats.demand_requests == 2 &&
                    stats.host_hits == 0 && stats.ready_hits == 0 && stats.waits == 0 &&
                    stats.reads == 0 && stats.source_loads == 0 && stats.read_bytes == 0 &&
                    source.calls.empty(), "ready lookup waited for or read a demand writer");
        const auto ready = cache.acquire_ready(0);
        require(ready.has_value(), "writer publication was not ready-visible");
        verify(cache, *ready);
        cache.release(*ready);
        require(cache.stats().demand_requests == 3 && cache.stats().host_hits == 1 &&
                    cache.stats().ready_hits == 1, "writer-ready lookup metrics changed");
    }
    {
        Reader reader;
        const std::array<std::uint64_t, 2> sizes{8, 8};
        std::array<std::byte, 16> memory{};
        const std::array buffers{std::span<std::byte>(memory)};
        ExpertPrefetch cache(sizes, buffers, reader.callback(), 2);
        OpenOnExit cleanup{reader};
        const std::array keys{0U, 1U};
        cache.prefetch(keys);
        reader.entered(1);
        const auto active = cache.acquire_ready(0);
        const auto queued = cache.acquire_ready(1);
        const bool hidden = !cache.contains(0) && !cache.contains(1);
        const auto stats = cache.stats();
        bool unchanged = false;
        {
            std::lock_guard lock(reader.mutex);
            unchanged = reader.calls == std::vector<std::uint32_t>{0};
        }
        reader.open();
        cache.drain();
        require(!active && !queued && hidden && unchanged && stats.demand_requests == 2 &&
                    stats.host_hits == 0 && stats.ready_hits == 0 && stats.waits == 0,
                "ready lookup waited for or restarted a pending prefetch");
        require(cache.contains(0) && cache.contains(1), "prefetched keys not visible");
        require(cache.stats().demand_requests == 2 && cache.stats().host_hits == 0 &&
                    cache.stats().ready_hits == 0 && cache.stats().hits == 0,
                "contains consumed prefetch hit accounting");
        const auto predicted = cache.acquire_ready(0);
        require(predicted.has_value(), "prefetch ready-only lookup missed");
        verify(cache, *predicted);
        cache.release(*predicted);
        require(cache.stats().demand_requests == 3 && cache.stats().host_hits == 1 &&
                    cache.stats().ready_hits == 1 && cache.stats().hits == 1 &&
                    cache.stats().reads == 2 && cache.stats().read_bytes == 16,
                "ready-only lookup did not preserve load-ready prediction metrics");
    }
}

void peer_exclusive_writeback_exchange() {
    using infernix::models::deepseek_v41::ExpertClassCache;
    const std::array<std::uint64_t, 8> frame_sizes{8, 16, 24, 32, 40, 48, 56, 64};
    for (const auto frame_bytes : frame_sizes) {
        Reader reader;
        reader.open();
        std::array<std::uint64_t, 6> sizes{};
        sizes.fill(frame_bytes);
        std::vector<std::byte> gpu_memory(frame_bytes * 2);
        std::vector<std::byte> local_memory(frame_bytes * 3);
        std::vector<std::byte> peer_memory(frame_bytes);
        const std::array gpu_regions{frame_bytes * 2};
        const std::array local_regions{std::span<std::byte>(local_memory)};
        const std::array peer_regions{std::span<std::byte>(peer_memory)};
        ExpertClassCache gpu(sizes, gpu_regions);
        ExpertPrefetch local(sizes, local_regions, reader.callback());
        ExpertPrefetch peer(sizes, peer_regions, reader.callback());
        const std::array hosts{&local, &peer};
        const auto gpu_bytes = [&](const ExpertPrefetch::Lease& lease) {
            require(lease.region == 0 && lease.bytes == frame_bytes &&
                        lease.offset + lease.bytes <= gpu_memory.size(), "invalid peer GPU frame");
            return std::span<std::byte>(gpu_memory).subspan(lease.offset, lease.bytes);
        };
        unsigned fills = 0;
        for (std::uint32_t key = 0; key < 2; ++key) {
            const auto lease = gpu.reserve(key);
            require(lease.has_value(), "peer exchange GPU fill failed");
            const auto target = gpu_bytes(*lease);
            for (std::size_t offset = 0; offset < target.size(); ++offset) {
                target[offset] = original(key, offset);
            }
            gpu.publish(*lease);
            gpu.release(*lease);
        }
        for (std::uint32_t key = 2; key < 5; ++key) {
            require(local.store(key, original_writer(key, frame_bytes, fills)),
                    "peer exchange local RAM fill failed");
        }
        require(peer.store(5, original_writer(5, frame_bytes, fills)),
                "peer exchange remote RAM fill failed");
        const auto verify_union = [&] {
            for (std::uint32_t key = 0; key < sizes.size(); ++key) {
                const auto device = gpu.acquire(key);
                unsigned copies = device ? 1U : 0U;
                if (device) {
                    const auto bytes = gpu_bytes(*device);
                    for (std::size_t offset = 0; offset < bytes.size(); ++offset) {
                        require(bytes[offset] == original(key, offset), "peer GPU bytes changed");
                    }
                    gpu.release(*device);
                }
                for (auto* host : hosts) {
                    if (!host->contains(key)) { continue; }
                    ++copies;
                    const auto lease = host->acquire_ready(key);
                    require(lease.has_value(), "peer RAM ready lookup lost ownership");
                    verify(*host, *lease);
                    host->release(*lease);
                }
                require(copies == 1, "peer exchange lost a key or duplicated it globally");
            }
            require(gpu.used_bytes() == frame_bytes * 2 &&
                        local.stats().used_bytes == frame_bytes * 3 &&
                        peer.stats().used_bytes == frame_bytes,
                    "peer exchange stranded RAM or GPU capacity");
            for (auto* host : hosts) {
                for (const auto& usage : host->classes()) {
                    require(usage.loading == 0 && usage.readers == 0,
                            "peer exchange leaked RAM transaction or reader");
                }
            }
        };
        const auto store_ram = [&](std::uint32_t key, std::span<const std::byte> source) {
            for (std::size_t index = 0; index < hosts.size(); ++index) {
                if (hosts[index]->store(key, [&](std::span<std::byte> target) {
                        require(target.size() == source.size(), "peer writeback size changed");
                        std::memcpy(target.data(), source.data(), target.size());
                    })) { return static_cast<int>(index); }
            }
            return -1;
        };
        unsigned swaps = 0, refusals = 0, local_writebacks = 0, peer_writebacks = 0;
        unsigned local_donors = 0, peer_donors = 0;
        const auto visit = [&](std::uint32_t key) {
            const std::array routed{key};
            gpu.touch(routed);
            local.touch(routed);
            peer.touch(routed);
            if (const auto ready = gpu.acquire(key)) {
                gpu.release(*ready);
            } else {
                std::vector<std::byte> stage(frame_bytes);
                std::size_t donor = hosts.size();
                for (std::size_t index = 0; index < hosts.size(); ++index) {
                    const auto incoming = hosts[index]->acquire_ready(key);
                    if (!incoming) { continue; }
                    std::memcpy(stage.data(), hosts[index]->bytes(*incoming).data(), stage.size());
                    hosts[index]->release(*incoming);
                    require(hosts[index]->discard_ready(key), "peer incoming RAM frame not freed");
                    donor = index;
                    break;
                }
                require(donor < hosts.size(), "peer exchange attempted a CPU source read");
                if (donor == 0) { ++local_donors; } else { ++peer_donors; }
                const auto destination = gpu.reserve(key, {}, true,
                    [&](const ExpertPrefetch::Lease& victim) {
                        const auto stored = store_ram(victim.key, gpu_bytes(victim));
                        if (stored == 0) { ++local_writebacks; }
                        if (stored == 1) { ++peer_writebacks; }
                        return stored >= 0;
                    });
                if (destination) {
                    const auto target = gpu_bytes(*destination);
                    std::memcpy(target.data(), stage.data(), stage.size());
                    gpu.publish(*destination);
                    gpu.release(*destination);
                    ++swaps;
                } else {
                    require(store_ram(key, stage) >= 0, "peer refusal failed to restore incoming");
                    ++refusals;
                }
            }
            verify_union();
        };
        verify_union();
        const std::array residents{0U, 1U};
        const std::array peer_incoming{5U};
        const std::array local_incoming{2U};
        for (int round = 0; round < 8; ++round) { gpu.touch(residents); }
        visit(5);
        require(refusals == 1 && peer.contains(5), "peer refusal did not restore donor slot");
        for (int round = 0; round < 16; ++round) { gpu.touch(peer_incoming); }
        visit(5);
        require(swaps == 1 && peer_writebacks == 1 && local_writebacks == 0 &&
                    !peer.contains(5), "freed peer slot was not reused for GPU victim");
        for (int round = 0; round < 32; ++round) { gpu.touch(local_incoming); }
        visit(2);
        require(swaps == 2 && local_writebacks == 1,
                "freed local slot was not reused for GPU victim");
        std::uint32_t random = 0x5eed1234U;
        for (int round = 0; round < 2000; ++round) {
            random = random * 1664525U + 1013904223U;
            visit((random >> 16) % 6U);
        }
        require(local_donors && peer_donors && refusals &&
                    local_writebacks + peer_writebacks == swaps,
                "peer exchange did not exercise both donors, writebacks and refusal");
        for (auto* host : hosts) {
            const auto stats = host->stats();
            require(stats.source_loads == 0 && stats.read_bytes == 0 && stats.reads == 0 &&
                        stats.source_seconds == 0, "peer exchange counted CPU source traffic");
        }
        require(reader.calls.empty(), "peer exchange invoked CPU source reader");
    }
}

void multiple_borrowed_regions() {
    Reader reader;
    reader.open();
    std::array<std::byte, 8> small{};
    std::array<std::byte, 16> large{};
    const std::array<std::uint64_t, 3> sizes{8, 16, 24};
    const std::array buffers{std::span<std::byte>(small), std::span<std::byte>(large)};
    ExpertPrefetch cache(sizes, buffers, reader.callback(), 2);
    const std::array keys{0U, 1U};
    cache.prefetch(keys);
    cache.drain();
    const auto first = cache.load(0), second = cache.load(1);
    require(first && second && first->region != second->region, "region ownership changed");
    verify(cache, *first);
    verify(cache, *second);
    require(!cache.load(2), "fragmented or held regions admitted oversized expert");
    cache.release(*first);
    cache.release(*second);
    require(cache.stats().capacity_bytes == 24 && cache.stats().used_bytes == 24,
            "borrowed region budget changed");
    require(cache.stats().demand_requests == 3 && cache.stats().ready_hits == 2,
            "RAM hit rate must count demand only, not peer copies or reader waits");
    const auto classes = cache.classes();
    require(classes.size() == 3 && classes[0].frame_bytes == 8 && classes[0].ready == 1 &&
                classes[0].ready_bytes == 8 && classes[0].loading == 0 &&
                classes[1].frame_bytes == 16 && classes[1].ready == 1 &&
                classes[1].ready_bytes == 16 && classes[1].readers == 0 &&
                classes[2].frame_bytes == 24 && classes[2].ready == 0,
            "class telemetry differs from leased payloads");
}
} // namespace

int main() {
    try {
        peer_host_and_initial_fill();
        disabled_and_no_host_tier();
        completion_dedupe_and_bounds();
        loading_and_held_ownership();
        queued_matching_demand();
        global_reader_serialization_and_cancel();
        queued_demand_priority();
        cancellation_and_reuse();
        worker_error_surfaces_and_releases();
        synchronous_error_and_validation();
        destructor_joins_reader();
        warm_state_and_prediction_serials();
        writeback_original_and_validation();
        writeback_capacity_protection_and_eviction();
        writeback_failure_and_reuse();
        writeback_pending_keys();
        writeback_writer_ownership();
        discard_ready_key_locality();
        discard_ready_demand_busy();
        exclusive_writeback_exchange();
        ready_lookup_and_metrics();
        ready_lookup_loading();
        peer_exclusive_writeback_exchange();
        multiple_borrowed_regions();
        std::puts("expert_prefetch=PASS groups=24 CUDA=none payload_IO=none");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "expert_prefetch=FAIL %s\n", error.what());
        return 1;
    }
}

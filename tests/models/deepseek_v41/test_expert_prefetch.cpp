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

void hot_prompt_miss_admission() {
    const std::array<std::uint64_t, 2> sizes{8, 8};
    std::array<std::byte, 8> resident{}, output{};
    const std::array regions{std::span<std::byte>(resident)};
    unsigned reads = 0;
    ExpertPrefetch cache(sizes, regions, [&](std::uint32_t key, std::span<std::byte> bytes) {
        ++reads;
        for (std::size_t offset = 0; offset < bytes.size(); ++offset) {
            bytes[offset] = original(key, offset);
        }
        return bytes.size();
    });
    const auto initial = cache.load(0, {}, false);
    require(initial.has_value(), "initial residency missing");
    cache.release(*initial);
    const std::array hot{1U};
    for (int round = 0; round < 8; ++round) { cache.touch(hot); }
    require(!cache.load(1, {}, false), "fixed fill unexpectedly replaced a resident");
    const auto admitted = cache.load(1, {}, true);
    require(admitted.has_value(), "hot prompt miss was not admitted to RAM");
    cache.release(*admitted);
    require(cache.copy_resident(1, output) && !cache.copy_resident(0, output),
            "hot prompt miss did not replace the cold resident");
    const auto repeated = cache.load(1, {}, true);
    require(repeated.has_value() && reads == 2 && cache.stats().read_bytes == 16,
            "repeated prompt expert reread the source");
    for (std::size_t offset = 0; offset < output.size(); ++offset) {
        require(output[offset] == original(1, offset), "admission changed original bytes");
    }
    cache.release(*repeated);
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

void host_exchange_in_place() {
    Reader reader;
    reader.open();
    const std::array<std::uint64_t, 4> sizes{8, 8, 16, 8};
    std::array<std::byte, 24> memory{};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback());
    unsigned writes = 0;
    require(cache.store(0, original_writer(0, 8, writes)) &&
                cache.store(2, original_writer(2, 16, writes)), "in-place fixture fill");
    const auto frame0 = cache.acquire_ready(0);
    require(frame0.has_value(), "fixture lookup");
    const auto* frame0_bytes = cache.bytes(*frame0).data();
    cache.release(*frame0);
    std::uint32_t calls = 0;
    const auto writer_for = [&](std::uint32_t key) {
        return [&, key](std::span<std::byte> target) {
            ++calls;
            require(target.data() == frame0_bytes, "exchange did not reuse the outgoing frame");
            for (std::size_t offset = 0; offset < target.size(); ++offset) {
                target[offset] = original(key, offset);
            }
        };
    };
    require(cache.exchange(0, 1, writer_for(1)) && calls == 1, "in-place exchange refused");
    require(!cache.contains(0) && cache.contains(1) && cache.stats().used_bytes == 24,
            "in-place exchange changed tier occupancy");
    const auto moved = cache.acquire_ready(1);
    require(moved && cache.bytes(*moved).data() == frame0_bytes, "incoming key not in old frame");
    verify(cache, *moved);
    // Refusals change nothing and never call the writer.
    require(!cache.exchange(1, 3, writer_for(3)), "leased outgoing frame was exchanged");
    cache.release(*moved);
    require(!cache.exchange(0, 3, writer_for(3)), "absent outgoing key was exchanged");
    require(!cache.exchange(1, 2, writer_for(2)), "present incoming key was exchanged");
    require(!cache.exchange(2, 3, writer_for(3)), "frame sizes differ but exchange ran");
    require(!cache.exchange(1, 1, writer_for(1)), "self exchange ran");
    require(calls == 1 && cache.contains(1) && cache.contains(2), "refusal changed the tier");
    rejects([&] { cache.exchange(1, 3, {}); });
    rejects([&] { cache.exchange(1, 9, writer_for(3)); });
    // A failing writer frees the frame; the caller restores the outgoing key into it.
    rejects([&] {
        cache.exchange(1, 3, [](std::span<std::byte> target) {
            target.front() = std::byte{0xee};
            throw std::runtime_error("synthetic writeback failure");
        });
    });
    require(!cache.contains(1) && !cache.contains(3) && cache.stats().used_bytes == 16,
            "failed exchange leaked its frame or published partial bytes");
    require(cache.store(1, original_writer(1, 8, writes)), "rollback store found no frame");
    const auto restored = cache.acquire_ready(1);
    require(restored && cache.bytes(*restored).data() == frame0_bytes, "rollback frame changed");
    verify(cache, *restored);
    cache.release(*restored);
    for (const auto& usage : cache.classes()) {
        require(usage.loading == 0 && usage.readers == 0, "exchange leaked a lease");
    }
    require(reader.calls.empty() && cache.stats().source_loads == 0,
            "in-place exchange read the source");
}

void settled_lookup_waits_for_pending() {
    Reader reader;
    const std::array<std::uint64_t, 2> sizes{8, 8};
    std::array<std::byte, 16> memory{};
    const std::array buffers{std::span<std::byte>(memory)};
    ExpertPrefetch cache(sizes, buffers, reader.callback(), 2);
    OpenOnExit cleanup{reader};
    const std::array key{0U};
    cache.prefetch(key);
    reader.entered(1);
    auto settled = std::async(std::launch::async, [&] { return cache.acquire_settled(0); });
    require(settled.wait_for(50ms) == std::future_status::timeout,
            "settled lookup did not wait for the pending read");
    reader.open();
    const auto lease = settled.get();
    require(lease.has_value(), "settled lookup missed the completed read");
    verify(cache, *lease);
    cache.release(*lease);
    require(!cache.acquire_settled(1) && reader.calls.size() == 1,
            "settled miss reserved or read the source");
}

// Simulated VRAM + local RAM + peer RAM with byte payloads, driven by exchange_expert under
// randomized routes over eight frame classes, full tiers, budgets, margins, protection,
// moves, exchanges from both RAM sources, denials, rollbacks and injected copy failures.
void transactional_exchange_simulation() {
    using infernix::models::deepseek_v41::ExpertClassCache;
    using infernix::models::deepseek_v41::ExpertExchangeIo;
    using infernix::models::deepseek_v41::ExpertExchangePeers;
    using infernix::models::deepseek_v41::ExpertExchangeRequest;
    using infernix::models::deepseek_v41::ExpertExchangeResult;
    using Outcome = ExpertExchangeResult::Outcome;
    using Source  = ExpertExchangeResult::Source;
    constexpr std::uint32_t keys = 40;
    std::vector<std::uint64_t> sizes(keys);
    for (std::uint32_t key = 0; key < keys; ++key) { sizes[key] = 8 * (1 + key % 8); }
    std::uint32_t random_state = 0x2545f491U;
    const auto random = [&] {
        random_state = random_state * 1664525U + 1013904223U;
        return random_state >> 8;
    };
    // Initial placement: a random permutation, 12 keys in VRAM, 18 local, 10 peer; every tier
    // is sized to its keys exactly, so all three are full.
    std::vector<std::uint32_t> order(keys);
    for (std::uint32_t key = 0; key < keys; ++key) { order[key] = key; }
    for (std::uint32_t index = keys - 1; index > 0; --index) {
        std::swap(order[index], order[random() % (index + 1)]);
    }
    std::uint64_t gpu_bytes = 0, local_bytes = 0, peer_bytes = 0, total_bytes = 0;
    for (std::uint32_t index = 0; index < keys; ++index) {
        auto& tier = index < 12 ? gpu_bytes : index < 30 ? local_bytes : peer_bytes;
        tier += sizes[order[index]];
        total_bytes += sizes[order[index]];
    }
    std::vector<std::byte> gpu_memory(gpu_bytes), local_memory(local_bytes),
        peer_memory(peer_bytes), staging(64);
    const std::array gpu_regions{gpu_bytes};
    const std::array local_regions{std::span<std::byte>(local_memory)};
    const std::array peer_regions{std::span<std::byte>(peer_memory)};
    Reader reader;
    reader.open();
    ExpertClassCache gpu(sizes, gpu_regions);
    ExpertPrefetch local(sizes, local_regions, reader.callback());
    ExpertPrefetch peer(sizes, peer_regions, reader.callback());
    unsigned fills = 0;
    for (std::uint32_t index = 0; index < keys; ++index) {
        const auto key = order[index];
        if (index < 12) {
            const auto lease = gpu.reserve(key, {}, false);
            require(lease.has_value(), "simulation VRAM fill");
            for (std::uint64_t offset = 0; offset < lease->bytes; ++offset) {
                gpu_memory[lease->offset + offset] = original(key, offset);
            }
            gpu.publish(*lease);
            gpu.release(*lease);
        } else {
            auto& host = index < 30 ? local : peer;
            require(host.store(key, original_writer(key, sizes[key], fills)), "simulation RAM fill");
        }
    }
    enum class Fail { none, upload, write_back, commit, peer_victim_store };
    Fail fail = Fail::none;
    std::uint64_t uploads = 0, writebacks = 0, commits = 0, restores = 0;
    std::optional<std::uint32_t> refused_victim;
    ExpertExchangeIo io;
    io.upload = [&](std::span<const std::byte> source,
                    const std::optional<ExpertClassCache::Lease>& frame) {
        if (fail == Fail::upload) { throw std::runtime_error("injected upload failure"); }
        ++uploads;
        auto* target = frame ? gpu_memory.data() + frame->offset : staging.data();
        require(!frame || frame->bytes == source.size(), "upload frame size");
        std::memcpy(target, source.data(), source.size());
    };
    io.write_back = [&](const ExpertClassCache::Lease& victim, std::span<std::byte> target) {
        require(victim.bytes == target.size(), "writeback size");
        if (fail == Fail::write_back) {
            target.front() = std::byte{0xee};
            throw std::runtime_error("injected writeback failure");
        }
        ++writebacks;
        std::memcpy(target.data(), gpu_memory.data() + victim.offset, target.size());
    };
    io.commit = [&](const ExpertClassCache::Lease& frame) {
        if (fail == Fail::commit) {
            gpu_memory[frame.offset] = std::byte{0xee};
            throw std::runtime_error("injected commit failure");
        }
        ++commits;
        std::memcpy(gpu_memory.data() + frame.offset, staging.data(), frame.bytes);
    };
    io.restore = [&](std::span<std::byte> target) {
        ++restores;
        std::memcpy(target.data(), staging.data(), target.size());
    };
    ExpertExchangePeers peers;
    peers.read = [&](std::uint32_t key, const std::function<void(std::span<const std::byte>)>& use) {
        const auto lease = peer.acquire_settled(key);
        if (!lease) { return false; }
        try {
            use(peer.bytes(*lease));
        } catch (...) {
            peer.release(*lease);
            throw;
        }
        peer.release(*lease);
        return true;
    };
    peers.retire = [&](std::uint32_t key) { (void)peer.discard_ready(key); };
    peers.store  = [&](std::uint32_t key, const ExpertPrefetch::Writer& writer) {
        if (refused_victim && *refused_victim == key) { return false; }
        return peer.store(key, writer, {}, false);
    };
    std::vector<bool> unbacked(keys, false);
    const auto check_bytes = [&](std::span<const std::byte> bytes, std::uint32_t key) {
        for (std::size_t offset = 0; offset < bytes.size(); ++offset) {
            require(bytes[offset] == original(key, offset), "simulated payload changed");
        }
    };
    const auto invariants = [&] {
        std::uint64_t resident = 0;
        for (std::uint32_t key = 0; key < keys; ++key) {
            unsigned copies = 0;
            if (const auto lease = gpu.acquire(key)) {
                ++copies;
                check_bytes(std::span<const std::byte>(gpu_memory).subspan(lease->offset, lease->bytes),
                            key);
                gpu.release(*lease);
            }
            for (auto* host : {&local, &peer}) {
                if (const auto lease = host->acquire_ready(key)) {
                    ++copies;
                    verify(*host, *lease);
                    host->release(*lease);
                }
            }
            require(copies == (unbacked[key] ? 0U : 1U), "a key is duplicated or lost");
            resident += copies * sizes[key];
        }
        require(resident == gpu.used_bytes() + local.stats().used_bytes + peer.stats().used_bytes,
                "tier byte accounting");
        for (const auto& usage : gpu.classes()) {
            require(usage.loading == 0 && usage.readers == 0, "VRAM lease leaked");
        }
        for (auto* host : {&local, &peer}) {
            for (const auto& usage : host->classes()) {
                require(usage.loading == 0 && usage.readers == 0, "RAM lease leaked");
            }
        }
    };
    invariants();
    std::uint64_t hits = 0, moves = 0, swaps_local = 0, swaps_peer = 0, streams = 0, denials = 0,
                  rollbacks = 0, injected = 0, heals = 0, unavailable = 0, commit_failures = 0;
    for (int round = 0; round < 30000; ++round) {
        const auto key = static_cast<std::uint32_t>(random() % keys);
        std::vector<std::uint32_t> group{key};
        while (group.size() < 1 + random() % 4) {
            const auto other = static_cast<std::uint32_t>(random() % keys);
            if (std::find(group.begin(), group.end(), other) == group.end()) { group.push_back(other); }
        }
        const auto touches = 1 + random() % 3;
        for (std::uint32_t count = 0; count < touches; ++count) {
            gpu.touch(group);
            local.touch(group);
            peer.touch(group);
        }
        if (const auto hit = gpu.acquire(key)) {
            gpu.release(*hit);
            ++hits;
            continue;
        }
        std::vector<std::uint32_t> protect;
        for (std::size_t index = 1; index < group.size(); ++index) {
            if (random() % 2) { protect.push_back(group[index]); }
        }
        ExpertExchangeRequest request;
        request.key     = key;
        request.protect = protect;
        request.promote = random() % 5 != 0;
        request.margin  = random() % 4 == 0 ? 3.0 : 1.0;
        const auto roll = random() % 64;
        fail = roll == 0 ? Fail::upload : roll == 1 ? Fail::write_back
             : roll == 2 ? Fail::commit : roll == 3 ? Fail::peer_victim_store : Fail::none;
        const auto local_before = local.stats().used_bytes, peer_before = peer.stats().used_bytes;
        const bool was_local = local.contains(key), was_peer = peer.contains(key);
        const auto before = std::array{uploads, writebacks, commits, restores};
        if (fail == Fail::peer_victim_store) {
            const auto planned = gpu.plan_victim(key, protect, request.margin);
            if (planned) { refused_victim = planned->key; }
        }
        ExpertExchangeResult result;
        bool threw = false;
        try {
            result = exchange_expert(gpu, local, peers, request, io);
        } catch (const std::runtime_error&) { threw = true; }
        const auto injected_failure = fail;
        fail           = Fail::none;
        refused_victim.reset();
        if (threw) {
            require(injected_failure == Fail::upload || injected_failure == Fail::write_back ||
                        injected_failure == Fail::commit,
                    "exchange failed without an injected failure");
            ++injected;
            if (injected_failure == Fail::commit) { commit_failures += writebacks - before[1]; }
            const auto in_vram = gpu.acquire(key);
            if (in_vram) { gpu.release(*in_vram); }
            if (!in_vram && !local.contains(key) && !peer.contains(key)) {
                require(injected_failure == Fail::commit, "a key was lost outside a commit failure");
                unbacked[key] = true;
            }
            if (injected_failure == Fail::upload) {
                require(local.contains(key) == was_local && peer.contains(key) == was_peer &&
                            local.stats().used_bytes == local_before &&
                            peer.stats().used_bytes == peer_before,
                        "a failed upload changed a RAM tier");
            }
            invariants();
            continue;
        }
        const auto delta = [&](std::size_t index) {
            return std::array{uploads, writebacks, commits, restores}[index] - before[index];
        };
        switch (result.outcome) {
        case Outcome::unavailable: {
            require(unbacked[key] && delta(0) == 0 && delta(1) == 0 && !result.frame,
                    "unavailable outcome for a backed key");
            ++unavailable;
            // The residency reads the original bytes for an unbacked key; heal it here.
            unbacked[key] = false;
            ++heals;
            if (gpu.fits_free(key)) {
                const auto lease = gpu.reserve(key, {}, false);
                for (std::uint64_t offset = 0; offset < lease->bytes; ++offset) {
                    gpu_memory[lease->offset + offset] = original(key, offset);
                }
                gpu.publish(*lease);
                gpu.release(*lease);
            } else if (!local.store(key, original_writer(key, sizes[key], fills), {}, false) &&
                       !peer.store(key, original_writer(key, sizes[key], fills), {}, false)) {
                unbacked[key] = true;
            }
            break;
        }
        case Outcome::streamed:
            require(delta(0) == 1 && delta(1) == 0 && delta(2) == 0 && !result.frame,
                    "a streamed miss copied more than its upload");
            check_bytes(std::span<const std::byte>(staging).first(sizes[key]), key);
            if (result.rolled_back) {
                require(delta(3) == 1 && was_peer && !result.victim, "rollback accounting");
                ++rollbacks;
            } else {
                require(delta(3) == 0 && local.contains(key) == was_local &&
                            peer.contains(key) == was_peer &&
                            local.stats().used_bytes == local_before &&
                            peer.stats().used_bytes == peer_before,
                        "a denied or unbudgeted promotion changed a RAM tier");
            }
            if (result.denied) {
                require(request.promote && !gpu.fits_free(key), "denial with a free frame");
                ++denials;
            }
            ++streams;
            break;
        case Outcome::moved:
            require(request.promote && delta(0) == 1 && delta(1) == 0 && delta(2) == 0 &&
                        result.frame && !result.victim,
                    "move accounting");
            ++moves;
            break;
        case Outcome::exchanged:
            require(request.promote && delta(0) == 1 && delta(1) == 1 && delta(2) == 1 &&
                        delta(3) == 0 && result.frame && result.victim &&
                        sizes[*result.victim] == sizes[key] &&
                        std::find(protect.begin(), protect.end(), *result.victim) == protect.end(),
                    "exchange accounting");
            require((local.contains(*result.victim) ? 1 : 0) + (peer.contains(*result.victim) ? 1 : 0) ==
                        1,
                    "victim not written back exactly once");
            ++(result.source == Source::local ? swaps_local : swaps_peer);
            break;
        }
        if (result.frame) {
            check_bytes(std::span<const std::byte>(gpu_memory).subspan(result.frame->offset,
                                                                       result.frame->bytes),
                        key);
            gpu.release(*result.frame);
        }
        invariants();
    }
    std::printf("transactional_exchange hits=%llu moves=%llu swaps_local=%llu swaps_peer=%llu "
                "streams=%llu denials=%llu rollbacks=%llu injected=%llu heals=%llu\n",
                static_cast<unsigned long long>(hits), static_cast<unsigned long long>(moves),
                static_cast<unsigned long long>(swaps_local),
                static_cast<unsigned long long>(swaps_peer),
                static_cast<unsigned long long>(streams), static_cast<unsigned long long>(denials),
                static_cast<unsigned long long>(rollbacks),
                static_cast<unsigned long long>(injected), static_cast<unsigned long long>(heals));
    require(moves && swaps_local > 100 && swaps_peer > 20 && denials > 100 && rollbacks &&
                injected > 50 && commit_failures &&
                writebacks == swaps_local + swaps_peer + commit_failures,
            "simulation did not exercise every exchange path");
    require(reader.calls.empty() && local.stats().source_loads == 0 &&
                peer.stats().source_loads == 0,
            "transactional exchange read the source");
    (void)total_bytes;
    (void)unavailable;
}

// Background moves on a simulated asynchronous copy engine whose copies execute only when a
// later poll observes completion (so a source changed in flight would corrupt the published
// bytes), interleaved with demand exchanges, CPU readers on RAM frames, GPU readers on VRAM
// frames, aborts, finishes and pageable frames that must never move asynchronously.
void background_mover_simulation() {
    using infernix::models::deepseek_v41::ExpertBackgroundIo;
    using infernix::models::deepseek_v41::ExpertBackgroundMover;
    using infernix::models::deepseek_v41::ExpertClassCache;
    using infernix::models::deepseek_v41::ExpertExchangeIo;
    using infernix::models::deepseek_v41::ExpertExchangePeers;
    using infernix::models::deepseek_v41::ExpertExchangeRequest;
    using infernix::models::deepseek_v41::ExpertExchangeResult;
    constexpr std::uint32_t keys = 40;
    std::vector<std::uint64_t> sizes(keys);
    for (std::uint32_t key = 0; key < keys; ++key) { sizes[key] = 8 * (1 + key % 8); }
    std::uint32_t random_state = 0x9e3779b9U;
    const auto random = [&] {
        random_state = random_state * 1664525U + 1013904223U;
        return random_state >> 8;
    };
    std::vector<std::uint32_t> order(keys);
    for (std::uint32_t key = 0; key < keys; ++key) { order[key] = key; }
    for (std::uint32_t index = keys - 1; index > 0; --index) {
        std::swap(order[index], order[random() % (index + 1)]);
    }
    // VRAM holds 12 keys exactly; RAM region 0 (pinned) holds 20 keys plus 128 bytes of slack,
    // region 1 (pageable: never moved asynchronously) holds the last 8 keys exactly.
    std::uint64_t gpu_bytes = 0, pinned_bytes = 128, pageable_bytes = 0;
    for (std::uint32_t index = 0; index < keys; ++index) {
        (index < 12 ? gpu_bytes : index < 32 ? pinned_bytes : pageable_bytes) += sizes[order[index]];
    }
    std::vector<std::byte> gpu_memory(gpu_bytes), pinned(pinned_bytes), pageable(pageable_bytes),
        staging(64);
    const std::array gpu_regions{gpu_bytes};
    Reader reader;
    reader.open();
    ExpertClassCache gpu(sizes, gpu_regions);
    // RAM region 0 is the pageable block, region 1 the pinned one.
    const std::array both{std::span<std::byte>(pageable), std::span<std::byte>(pinned)};
    ExpertPrefetch ram(sizes, both, reader.callback());
    unsigned fills = 0;
    for (std::uint32_t index = 0; index < keys; ++index) {
        const auto key = order[index];
        if (index < 12) {
            const auto lease = gpu.reserve(key, {}, false);
            require(lease.has_value(), "mover VRAM fill");
            for (std::uint64_t offset = 0; offset < lease->bytes; ++offset) {
                gpu_memory[lease->offset + offset] = original(key, offset);
            }
            gpu.publish(*lease);
            gpu.release(*lease);
        }
    }
    // Pageable keys first, largest first: best fit then keeps choosing the exactly sized (and
    // smaller) region 0 until it is full, before region 1 receives anything.
    std::vector<std::uint32_t> pageable_fill(order.begin() + 32, order.end());
    std::sort(pageable_fill.begin(), pageable_fill.end(),
              [&](auto left, auto right) { return sizes[left] > sizes[right]; });
    for (const auto key : pageable_fill) {
        require(ram.store(key, original_writer(key, sizes[key], fills)), "mover pageable fill");
    }
    for (std::uint32_t index = 12; index < 32; ++index) {
        require(ram.store(order[index], original_writer(order[index], sizes[order[index]], fills)),
                "mover pinned fill");
    }
    std::uint64_t pageable_resident = 0;
    for (std::uint32_t key = 0; key < keys; ++key) {
        if (const auto lease = ram.lease_ready(key)) {
            pageable_resident += lease->region == 0 ? lease->bytes : 0;
            ram.release(*lease);
        }
    }
    require(pageable_resident == pageable_bytes, "fixture did not fill the pageable block exactly");
    struct Pending {
        bool up;
        ExpertClassCache::Lease vram;
        std::span<std::byte> host;
        std::uint64_t offset, bytes;
    };
    std::vector<Pending> pending;
    std::uint32_t ticks = 0, latency = 2, fences = 0;
    std::uint64_t pageable_moves = 0;
    const auto execute = [&] {
        for (const auto& copy : pending) {
            auto* device = gpu_memory.data() + copy.vram.offset + copy.offset;
            auto* host   = copy.host.data() + copy.offset;
            if (copy.up) {
                std::memcpy(device, host, copy.bytes);
            } else {
                std::memcpy(host, device, copy.bytes);
            }
        }
        pending.clear();
        ticks = 0;
    };
    ExpertBackgroundIo io;
    io.copy = [&](bool up, const ExpertClassCache::Lease& vram, std::span<std::byte> host,
                  std::uint64_t offset, std::uint64_t bytes) {
        require(offset + bytes <= vram.bytes && host.size() == vram.bytes, "mover copy bounds");
        if (host.data() >= pageable.data() && host.data() < pageable.data() + pageable.size()) {
            ++pageable_moves;
        }
        pending.push_back({up, vram, host, offset, bytes});
    };
    io.done = [&] {
        if (pending.empty()) { return true; }
        if (++ticks < latency) { return false; }
        execute();
        return true;
    };
    io.wait      = [&] { execute(); };
    io.fence     = [&] { ++fences; };
    io.async_ram = [&](const ExpertClassCache::Lease& lease) { return lease.region == 1; };
    ExpertBackgroundMover::Options options;
    options.chunk_bytes = 16;
    options.margin      = 1;
    options.min_count   = 1;
    ExpertBackgroundMover mover(gpu, ram, options, io);
    ExpertExchangeIo demand;
    demand.upload = [&](std::span<const std::byte> source,
                        const std::optional<ExpertClassCache::Lease>& frame) {
        std::memcpy(frame ? gpu_memory.data() + frame->offset : staging.data(), source.data(),
                    source.size());
    };
    demand.write_back = [&](const ExpertClassCache::Lease& victim, std::span<std::byte> target) {
        std::memcpy(target.data(), gpu_memory.data() + victim.offset, target.size());
    };
    demand.commit = [&](const ExpertClassCache::Lease& frame) {
        std::memcpy(gpu_memory.data() + frame.offset, staging.data(), frame.bytes);
    };
    demand.restore = [&](std::span<std::byte> target) {
        std::memcpy(target.data(), staging.data(), target.size());
    };
    const ExpertExchangePeers no_peers;
    const auto check_bytes = [&](std::span<const std::byte> bytes, std::uint32_t key) {
        for (std::size_t offset = 0; offset < bytes.size(); ++offset) {
            require(bytes[offset] == original(key, offset), "background move changed bytes");
        }
    };
    const auto invariants = [&] {
        std::uint64_t vram_loading = 0, ram_loading = 0;
        for (std::uint32_t key = 0; key < keys; ++key) {
            unsigned copies = 0;
            if (const auto lease = gpu.acquire(key)) {
                ++copies;
                check_bytes(std::span<const std::byte>(gpu_memory).subspan(lease->offset, lease->bytes),
                            key);
                gpu.release(*lease);
            }
            if (const auto lease = ram.lease_ready(key)) {
                ++copies;
                verify(ram, *lease);
                ram.release(*lease);
            }
            require(copies == 1, "background move duplicated or lost a key");
        }
        for (const auto& usage : gpu.classes()) { vram_loading += usage.loading; }
        for (const auto& usage : ram.classes()) { ram_loading += usage.loading; }
        require(vram_loading + ram_loading == (mover.busy() ? 1U : 0U),
                "a loading frame exists outside the move in flight");
    };
    invariants();
    std::uint64_t demand_exchanges = 0, demand_moves = 0, cpu_holds = 0, gpu_holds = 0,
                  finishes = 0, aborts = 0;
    for (int round = 0; round < 40000; ++round) {
        if (round % 50 == 0) { mover.begin_round(); }
        latency = 1 + random() % 4;
        const auto key = static_cast<std::uint32_t>(random() % keys);
        std::vector<std::uint32_t> group{key};
        while (group.size() < 1 + random() % 4) {
            const auto other = static_cast<std::uint32_t>(random() % keys);
            if (std::find(group.begin(), group.end(), other) == group.end()) { group.push_back(other); }
        }
        gpu.touch(group);
        ram.touch(group);
        std::optional<ExpertClassCache::Lease> gpu_reader;
        std::optional<ExpertPrefetch::Lease> cpu_reader;
        if (const auto hit = gpu.acquire(key)) {
            if (random() % 2) {
                gpu_reader = hit; // an enqueued kernel still reads it during the step
                ++gpu_holds;
            } else {
                gpu.release(*hit);
            }
        } else if (random() % 2) {
            cpu_reader = ram.lease_ready(key); // the CPU computes it during the step
            if (cpu_reader) { ++cpu_holds; }
            mover.note(key);
        } else {
            ExpertExchangeRequest request;
            request.key          = key;
            request.protect      = std::span<const std::uint32_t>(group).subspan(1);
            request.promote      = random() % 3 != 0;
            request.allow_victim = random() % 2 == 0;
            const auto result    = exchange_expert(gpu, ram, no_peers, request, demand);
            if (result.frame) {
                gpu.release(*result.frame);
                ++(result.outcome == ExpertExchangeResult::Outcome::moved ? demand_moves
                                                                          : demand_exchanges);
            } else {
                mover.note(key);
            }
        }
        const std::uint64_t allowances[] = {0, 8, 16, 48, 1U << 20};
        mover.step(allowances[random() % 5], group);
        invariants();
        if (cpu_reader) { ram.release(*cpu_reader); }
        if (gpu_reader) { gpu.release(*gpu_reader); }
        switch (random() % 200) {
        case 0:
            mover.finish();
            ++finishes;
            break;
        case 1: aborts += mover.abort(static_cast<std::uint32_t>(random() % keys)); break;
        case 2:
            mover.abort_all();
            ++aborts;
            break;
        default: break;
        }
        invariants();
    }
    mover.finish();
    invariants();
    const auto stats = mover.stats();
    std::printf("background_mover started_up=%llu started_down=%llu dropped=%llu noted=%llu "
                "vram_free=%llu ram_free=%llu\n",
                static_cast<unsigned long long>(stats.started_up),
                static_cast<unsigned long long>(stats.started_down),
                static_cast<unsigned long long>(stats.dropped),
                static_cast<unsigned long long>(stats.noted),
                static_cast<unsigned long long>(gpu.capacity_bytes() - gpu.used_bytes()),
                static_cast<unsigned long long>(ram.stats().capacity_bytes - ram.stats().used_bytes));
    std::printf("background_mover up=%llu down=%llu deferred=%llu aborted=%llu chunks=%llu "
                "demand_exchanges=%llu demand_moves=%llu cpu_holds=%llu gpu_holds=%llu\n",
                static_cast<unsigned long long>(stats.committed_up),
                static_cast<unsigned long long>(stats.committed_down),
                static_cast<unsigned long long>(stats.deferred_commits),
                static_cast<unsigned long long>(stats.aborted),
                static_cast<unsigned long long>(stats.chunks),
                static_cast<unsigned long long>(demand_exchanges),
                static_cast<unsigned long long>(demand_moves),
                static_cast<unsigned long long>(cpu_holds),
                static_cast<unsigned long long>(gpu_holds));
    require(stats.committed_up > 100 && stats.committed_down > 100 && stats.deferred_commits &&
                stats.aborted && demand_exchanges && demand_moves && fences && finishes,
            "background simulation did not exercise every path");
    require(pageable_moves == 0, "a pageable RAM frame was copied asynchronously");
    require(reader.calls.empty() && ram.stats().source_loads == 0,
            "background moves read the source");
    // Validation.
    rejects([&] { ExpertBackgroundMover invalid(gpu, ram, options, ExpertBackgroundIo{}); });
    auto zero_chunk        = options;
    zero_chunk.chunk_bytes = 0;
    rejects([&] { ExpertBackgroundMover invalid(gpu, ram, zero_chunk, io); });
    rejects([&] { mover.note(keys); });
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
        hot_prompt_miss_admission();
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
        host_exchange_in_place();
        settled_lookup_waits_for_pending();
        transactional_exchange_simulation();
        background_mover_simulation();
        std::puts("expert_prefetch=PASS groups=29 CUDA=none payload_IO=none");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "expert_prefetch=FAIL %s\n", error.what());
        return 1;
    }
}

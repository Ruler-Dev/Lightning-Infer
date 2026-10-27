#include "models/deepseek_v41/expert_prefetch.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace infernix::models::deepseek_v41 {
namespace {
using Clock = std::chrono::steady_clock;

class SourceReaderGate {
public:
    template <typename OnWait>
    bool enter(bool prediction, const std::atomic<bool>* cancelled, OnWait&& on_wait) {
        std::unique_lock lock(mutex_);
        if (!prediction) { ++waiting_demands_; }
        const auto interrupted = [&] { return cancelled && cancelled->load(); };
        const auto ready       = [&] {
            return interrupted() || (!active_ && (!prediction || waiting_demands_ == 0));
        };
        try {
            if (!ready()) {
                on_wait();
                changed_.wait(lock, ready);
            }
        } catch (...) {
            if (!prediction) { --waiting_demands_; }
            changed_.notify_all();
            throw;
        }
        if (!prediction) { --waiting_demands_; }
        if (interrupted()) { return false; }
        active_ = true;
        return true;
    }

    void leave() {
        std::lock_guard lock(mutex_);
        active_ = false;
        changed_.notify_all();
    }

    void wake() {
        std::lock_guard lock(mutex_);
        changed_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::uint64_t waiting_demands_ = 0;
    bool active_                   = false;
};

SourceReaderGate& source_reader_gate() {
    static SourceReaderGate gate;
    return gate;
}

class SourceReadAdmission {
public:
    template <typename OnWait>
    SourceReadAdmission(bool prediction, const std::atomic<bool>* cancelled, OnWait&& on_wait)
        : admitted_(source_reader_gate().enter(prediction, cancelled, on_wait)) {}

    ~SourceReadAdmission() {
        if (admitted_) { source_reader_gate().leave(); }
    }

    SourceReadAdmission(const SourceReadAdmission&)            = delete;
    SourceReadAdmission& operator=(const SourceReadAdmission&) = delete;

    explicit operator bool() const { return admitted_; }

private:
    bool admitted_;
};

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::vector<std::uint64_t> capacities(std::span<const std::span<std::byte>> regions) {
    std::vector<std::uint64_t> result;
    for (auto region : regions) { result.push_back(region.size()); }
    return result;
}
} // namespace

struct ExpertPrefetch::Impl {
    std::vector<std::uint64_t> sizes;
    std::vector<std::span<std::byte>> regions;
    ExpertClassCache cache;
    Reader reader;
    const std::uint32_t capacity;
    mutable std::mutex mutex;
    std::condition_variable changed;
    std::vector<Lease> queue;
    std::optional<Lease> active;
    std::vector<std::uint64_t> predicted;
    std::exception_ptr error;
    bool stopping = false, cancelling = false, discard_active = false;
    std::atomic<bool> cancel_reads{false};
    std::uint32_t demand_reads = 0;
    Stats counters;
    std::thread worker;

    Impl(std::span<const std::uint64_t> frame_sizes, std::span<const std::span<std::byte>> buffers,
         Reader source, std::uint32_t limit)
        : sizes(frame_sizes.begin(), frame_sizes.end()), regions(buffers.begin(), buffers.end()),
          cache(frame_sizes, capacities(buffers)), reader(std::move(source)), capacity(limit) {
        if (!reader || capacity > 1024) {
            throw std::invalid_argument("DeepSeek prefetch: invalid reader or queue capacity");
        }
    }

    ~Impl() {
        {
            std::lock_guard lock(mutex);
            stopping       = true;
            discard_active = true;
            cancel_reads   = true;
            clear_queue();
            changed.notify_all();
        }
        if (worker.joinable()) {
            source_reader_gate().wake();
            worker.join();
        }
    }

    void check_key(std::uint32_t key) const {
        if (key >= sizes.size()) { throw std::out_of_range("DeepSeek prefetch: key"); }
    }

    void rethrow() const {
        if (error) { std::rethrow_exception(error); }
    }

    bool pending(std::uint32_t key) const {
        return (active && active->key == key) ||
               std::any_of(queue.begin(), queue.end(),
                           [key](const auto& lease) { return lease.key == key; });
    }

    std::span<std::byte> bytes(const Lease& lease) const {
        return regions.at(lease.region)
            .subspan(static_cast<std::size_t>(lease.offset), static_cast<std::size_t>(lease.bytes));
    }

    void clear_queue() {
        for (const auto& lease : queue) {
            cache.cancel(lease);
            ++counters.cancelled;
        }
        queue.clear();
    }

    void read(std::uint32_t key, std::span<std::byte> target, bool prediction) {
        bool waited              = false;
        const auto waiting_since = Clock::now();
        SourceReadAdmission admission(prediction, prediction ? &cancel_reads : nullptr, [&] {
            if (!prediction) {
                std::lock_guard lock(mutex);
                ++counters.waits;
                waited = true;
            }
        });
        if (!admission) { return; }
        if (waited) {
            std::lock_guard lock(mutex);
            counters.wait_seconds += elapsed(waiting_since);
        }
        const auto start       = Clock::now();
        std::uint64_t received = 0;
        std::exception_ptr failure;
        try {
            received = reader(key, target);
        } catch (...) { failure = std::current_exception(); }
        {
            std::lock_guard lock(mutex);
            counters.source_seconds += elapsed(start);
            counters.read_bytes += received;
            if (received || failure) { ++counters.source_loads; }
            if (prediction) { ++counters.reads; }
            if (failure && prediction) { ++counters.errors; }
        }
        if (failure) { std::rethrow_exception(failure); }
    }

    void run() {
        std::unique_lock lock(mutex);
        for (;;) {
            changed.wait(lock, [this] { return stopping || !queue.empty(); });
            if (stopping) { return; }
            active = queue.front();
            queue.erase(queue.begin());
            const auto lease = *active;
            lock.unlock();
            std::exception_ptr failure;
            try {
                read(lease.key, bytes(lease), true);
            } catch (...) { failure = std::current_exception(); }
            lock.lock();
            if (!failure && !discard_active && !stopping) {
                try {
                    cache.publish(lease);
                } catch (...) { failure = std::current_exception(); }
            }
            if (failure || discard_active || stopping) {
                cache.cancel(lease);
                if (!failure) { ++counters.cancelled; }
            } else {
                predicted[lease.key] = lease.serial;
                cache.release(lease);
            }
            active.reset();
            discard_active = false;
            if (failure) {
                error = failure;
                clear_queue();
            }
            changed.notify_all();
        }
    }
};

ExpertPrefetch::ExpertPrefetch(std::span<const std::uint64_t> sizes,
                               std::span<const std::span<std::byte>> regions, Reader reader,
                               std::uint32_t queue_capacity)
    : impl_(std::make_unique<Impl>(sizes, regions, std::move(reader), queue_capacity)) {}

ExpertPrefetch::~ExpertPrefetch() = default;

void ExpertPrefetch::prefetch(std::span<const std::uint32_t> keys,
                              std::span<const std::uint32_t> protect) {
    auto& state = *impl_;
    std::lock_guard lock(state.mutex);
    state.rethrow();
    for (auto key : keys) { state.check_key(key); }
    for (auto key : protect) { state.check_key(key); }
    if (!state.capacity || !state.cache.capacity_bytes() || state.cancelling || keys.empty()) {
        return;
    }
    if (!state.worker.joinable()) {
        state.queue.reserve(state.capacity);
        state.predicted.resize(state.sizes.size());
        state.worker = std::thread([state_ptr = &state] { state_ptr->run(); });
    }
    for (auto key : keys) {
        if (state.pending(key)) {
            ++state.counters.deduplicated;
            continue;
        }
        if (auto lease = state.cache.acquire(key)) {
            state.cache.release(*lease);
            ++state.counters.deduplicated;
            continue;
        }
        if (state.queue.size() + (state.active ? 1 : 0) >= state.capacity) {
            ++state.counters.dropped;
            continue;
        }
        const auto lease = state.cache.reserve(key, protect);
        if (!lease) {
            ++state.counters.dropped;
            continue;
        }
        state.queue.push_back(*lease);
        ++state.counters.submitted;
    }
    state.changed.notify_all();
}

std::optional<ExpertPrefetch::Lease> ExpertPrefetch::acquire_ready(std::uint32_t key) {
    auto& state = *impl_;
    std::lock_guard lock(state.mutex);
    state.rethrow();
    state.check_key(key);
    ++state.counters.demand_requests;
    const auto lease = state.cache.acquire(key);
    if (lease) {
        ++state.counters.host_hits;
        ++state.counters.ready_hits;
        if (!state.predicted.empty() && state.predicted[key] == lease->serial) {
            ++state.counters.hits;
            state.predicted[key] = 0;
        } else if (state.capacity) {
            ++state.counters.misses;
        }
    } else if (state.capacity) {
        ++state.counters.misses;
    }
    return lease;
}

bool ExpertPrefetch::contains(std::uint32_t key) const {
    auto& state = *impl_;
    std::lock_guard lock(state.mutex);
    state.rethrow();
    state.check_key(key);
    const auto lease = state.cache.acquire(key);
    if (!lease) { return false; }
    state.cache.release(*lease);
    return true;
}

std::optional<ExpertPrefetch::Lease> ExpertPrefetch::load(std::uint32_t key,
                                                          std::span<const std::uint32_t> protect,
                                                          bool allow_eviction) {
    auto& state = *impl_;
    std::unique_lock lock(state.mutex);
    state.rethrow();
    state.check_key(key);
    for (auto protected_key : protect) { state.check_key(protected_key); }
    ++state.counters.demand_requests;
    const bool waited = state.pending(key);
    if (waited) {
        ++state.counters.waits;
        const auto start = Clock::now();
        state.changed.wait(lock, [&] { return !state.pending(key) || state.error; });
        state.counters.wait_seconds += elapsed(start);
        state.rethrow();
    }
    if (auto lease = state.cache.acquire(key)) {
        ++state.counters.host_hits;
        state.counters.ready_hits += !waited;
        if (!state.predicted.empty() && state.predicted[key] == lease->serial) {
            ++state.counters.hits;
            state.predicted[key] = 0;
        } else {
            if (state.capacity) { ++state.counters.misses; }
        }
        return lease;
    }
    if (state.capacity) { ++state.counters.misses; }
    const auto lease = state.cache.reserve(key, protect, allow_eviction);
    if (!lease) { return {}; }
    ++state.demand_reads;
    lock.unlock();
    try {
        state.read(key, state.bytes(*lease), false);
    } catch (...) {
        lock.lock();
        state.cache.cancel(*lease);
        --state.demand_reads;
        state.changed.notify_all();
        throw;
    }
    lock.lock();
    try {
        state.cache.publish(*lease);
    } catch (...) {
        state.cache.cancel(*lease);
        --state.demand_reads;
        state.changed.notify_all();
        throw;
    }
    --state.demand_reads;
    state.changed.notify_all();
    return lease;
}

bool ExpertPrefetch::store(std::uint32_t key, Writer writer,
                            std::span<const std::uint32_t> protect, bool allow_eviction) {
    auto& state = *impl_;
    std::unique_lock lock(state.mutex);
    state.rethrow();
    state.check_key(key);
    for (auto protected_key : protect) { state.check_key(protected_key); }
    if (!writer) { throw std::invalid_argument("DeepSeek prefetch: missing writer"); }
    if (state.pending(key)) {
        ++state.counters.waits;
        const auto start = Clock::now();
        state.changed.wait(lock, [&] { return !state.pending(key) || state.error; });
        state.counters.wait_seconds += elapsed(start);
        state.rethrow();
    }
    if (const auto lease = state.cache.acquire(key)) {
        state.cache.release(*lease);
        return true;
    }
    const auto lease = state.cache.reserve(key, protect, allow_eviction);
    if (!lease) { return false; }
    ++state.demand_reads;
    lock.unlock();
    try {
        writer(state.bytes(*lease));
    } catch (...) {
        lock.lock();
        state.cache.cancel(*lease);
        --state.demand_reads;
        state.changed.notify_all();
        throw;
    }
    lock.lock();
    try {
        state.cache.publish(*lease);
    } catch (...) {
        state.cache.cancel(*lease);
        --state.demand_reads;
        state.changed.notify_all();
        throw;
    }
    state.cache.release(*lease);
    --state.demand_reads;
    state.changed.notify_all();
    return true;
}

void ExpertPrefetch::read_into(std::uint32_t key, std::span<std::byte> destination) {
    auto& state = *impl_;
    {
        std::lock_guard lock(state.mutex);
        state.rethrow();
        state.check_key(key);
        if (destination.size() != state.sizes[key]) {
            throw std::invalid_argument("DeepSeek prefetch: destination size");
        }
        ++state.demand_reads;
    }
    std::exception_ptr failure;
    try {
        state.read(key, destination, false);
    } catch (...) { failure = std::current_exception(); }
    {
        std::lock_guard lock(state.mutex);
        --state.demand_reads;
        state.changed.notify_all();
    }
    if (failure) { std::rethrow_exception(failure); }
}

bool ExpertPrefetch::copy_resident(std::uint32_t key, std::span<std::byte> destination) {
    std::lock_guard lock(impl_->mutex);
    impl_->rethrow();
    impl_->check_key(key);
    if (destination.size() != impl_->sizes[key]) {
        throw std::invalid_argument("DeepSeek peer host copy: destination size");
    }
    const auto lease = impl_->cache.acquire(key);
    if (!lease) { return false; }
    std::memcpy(destination.data(), impl_->bytes(*lease).data(), destination.size());
    impl_->cache.release(*lease);
    ++impl_->counters.host_hits;
    return true;
}

bool ExpertPrefetch::discard_ready(std::uint32_t key) {
    auto& state = *impl_;
    std::unique_lock lock(state.mutex);
    state.rethrow();
    state.check_key(key);
    if (state.pending(key)) {
        ++state.counters.waits;
        const auto start = Clock::now();
        state.changed.wait(lock, [&] { return !state.pending(key) || state.error; });
        state.counters.wait_seconds += elapsed(start);
        state.rethrow();
    }
    return state.cache.discard_ready(key);
}

std::span<std::byte> ExpertPrefetch::bytes(const Lease& lease) const { return impl_->bytes(lease); }

void ExpertPrefetch::release(const Lease& lease) {
    std::lock_guard lock(impl_->mutex);
    impl_->cache.release(lease);
}

void ExpertPrefetch::touch(std::span<const std::uint32_t> keys) {
    std::lock_guard lock(impl_->mutex);
    impl_->rethrow();
    impl_->cache.touch(keys);
}

void ExpertPrefetch::drain() {
    std::unique_lock lock(impl_->mutex);
    impl_->changed.wait(
        lock, [&] { return impl_->queue.empty() && !impl_->active && !impl_->demand_reads; });
    impl_->rethrow();
}

void ExpertPrefetch::cancel() {
    std::unique_lock lock(impl_->mutex);
    impl_->cancelling = true;
    impl_->clear_queue();
    impl_->discard_active = true;
    impl_->cancel_reads   = true;
    impl_->changed.notify_all();
    lock.unlock();
    if (impl_->worker.joinable()) { source_reader_gate().wake(); }
    lock.lock();
    impl_->changed.wait(lock, [&] { return !impl_->active && !impl_->demand_reads; });
    impl_->discard_active = false;
    impl_->cancel_reads   = false;
    impl_->cancelling     = false;
    impl_->rethrow();
}

void ExpertPrefetch::check_error() const {
    std::lock_guard lock(impl_->mutex);
    impl_->rethrow();
}

void ExpertPrefetch::reset_stats() {
    drain();
    std::lock_guard lock(impl_->mutex);
    impl_->counters = {};
}

ExpertPrefetch::Stats ExpertPrefetch::stats() const {
    std::lock_guard lock(impl_->mutex);
    auto result           = impl_->counters;
    result.queued         = impl_->queue.size();
    result.loading        = impl_->active ? 1 : 0;
    result.used_bytes     = impl_->cache.used_bytes();
    result.capacity_bytes = impl_->cache.capacity_bytes();
    return result;
}

std::vector<ExpertClassCache::ClassUsage> ExpertPrefetch::classes() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->cache.classes();
}

ExpertPrefetch::SavedState ExpertPrefetch::saved_state() const {
    std::lock_guard lock(impl_->mutex);
    impl_->rethrow();
    return impl_->cache.saved_state();
}

void ExpertPrefetch::seed_counts(const SavedState& state, std::uint32_t count_cap) {
    drain();
    std::lock_guard lock(impl_->mutex);
    impl_->cache.seed_counts(state, count_cap);
}

} // namespace infernix::models::deepseek_v41

#include "models/deepseek_v41/expert_prefetch.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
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

std::optional<ExpertPrefetch::Lease> ExpertPrefetch::acquire_settled(std::uint32_t key) {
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

bool ExpertPrefetch::exchange(std::uint32_t outgoing, std::uint32_t incoming, Writer writer) {
    auto& state = *impl_;
    std::unique_lock lock(state.mutex);
    state.rethrow();
    state.check_key(outgoing);
    state.check_key(incoming);
    if (!writer) { throw std::invalid_argument("DeepSeek prefetch: missing exchange writer"); }
    if (state.pending(outgoing) || state.pending(incoming)) {
        ++state.counters.waits;
        const auto start = Clock::now();
        state.changed.wait(lock, [&] {
            return (!state.pending(outgoing) && !state.pending(incoming)) || state.error;
        });
        state.counters.wait_seconds += elapsed(start);
        state.rethrow();
    }
    const auto frame = state.cache.idle(outgoing);
    if (outgoing == incoming || !frame || !state.cache.absent(incoming) ||
        state.sizes[outgoing] != state.sizes[incoming]) {
        return false;
    }
    const auto lease = state.cache.exchange(*frame, incoming);
    ++state.demand_reads;
    lock.unlock();
    try {
        writer(state.bytes(lease));
    } catch (...) {
        lock.lock();
        state.cache.cancel(lease);
        --state.demand_reads;
        state.changed.notify_all();
        throw;
    }
    lock.lock();
    state.cache.publish(lease);
    state.cache.release(lease);
    --state.demand_reads;
    state.changed.notify_all();
    return true;
}

std::optional<ExpertPrefetch::Lease> ExpertPrefetch::lease_ready(std::uint32_t key) {
    std::lock_guard lock(impl_->mutex);
    impl_->rethrow();
    impl_->check_key(key);
    return impl_->cache.acquire(key);
}

std::optional<ExpertPrefetch::Lease> ExpertPrefetch::reserve_frame(std::uint32_t key) {
    std::lock_guard lock(impl_->mutex);
    impl_->rethrow();
    impl_->check_key(key);
    if (impl_->pending(key) || !impl_->cache.absent(key)) { return {}; }
    return impl_->cache.reserve_exact_or_largest(key);
}

void ExpertPrefetch::publish_frame(const Lease& lease) {
    std::lock_guard lock(impl_->mutex);
    impl_->cache.publish(lease);
    impl_->cache.release(lease);
    impl_->changed.notify_all();
}

void ExpertPrefetch::cancel_frame(const Lease& lease) {
    std::lock_guard lock(impl_->mutex);
    impl_->cache.cancel(lease);
    impl_->changed.notify_all();
}

bool ExpertPrefetch::try_discard(std::uint32_t key) {
    std::lock_guard lock(impl_->mutex);
    impl_->rethrow();
    impl_->check_key(key);
    if (impl_->pending(key) || !impl_->cache.idle(key)) { return false; }
    return impl_->cache.discard_ready(key);
}

bool ExpertPrefetch::fits_free(std::uint32_t key) const {
    std::lock_guard lock(impl_->mutex);
    impl_->check_key(key);
    return impl_->cache.fits_free(key);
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

ExpertExchangeResult exchange_expert(ExpertClassCache& gpu, ExpertPrefetch& host,
                                     const ExpertExchangePeers& peers,
                                     const ExpertExchangeRequest& request,
                                     const ExpertExchangeIo& io) {
    if (!io.upload || !io.write_back || !io.commit || !io.restore ||
        (peers.read && !peers.retire)) {
        throw std::invalid_argument("DeepSeek exchange: incomplete copy or peer services");
    }
    using Result     = ExpertExchangeResult;
    const auto key   = request.key;
    Result result;
    std::optional<ExpertClassCache::Lease> frame, victim;
    if (request.promote) {
        if (gpu.fits_free(key)) { frame = gpu.reserve(key, request.protect, false); }
        if (!frame && request.allow_victim && request.victim) {
            if (gpu.frame_class(*request.victim) == gpu.frame_class(key)) {
                victim = gpu.idle(*request.victim);
            }
        } else if (!frame && request.allow_victim) {
            victim = gpu.plan_victim(key, request.protect, request.margin);
        }
        result.denied = !frame && !victim && request.allow_victim;
    }
    std::optional<ExpertPrefetch::Lease> local;
    try {
        local = host.acquire_settled(key);
        if (local) {
            io.upload(host.bytes(*local), frame);
            result.source = Result::Source::local;
        } else {
            bool used = false;
            const bool read = peers.read && peers.read(key, [&](std::span<const std::byte> bytes) {
                used = true;
                io.upload(bytes, frame);
            });
            if (read != used) {
                throw std::logic_error("DeepSeek exchange: peer read did not deliver bytes");
            }
            if (!read) {
                if (frame) { gpu.cancel(*frame); }
                result.denied = false;
                return result;
            }
            result.source = Result::Source::peer;
        }
    } catch (...) {
        if (local) { host.release(*local); }
        if (frame) { gpu.cancel(*frame); }
        throw;
    }
    if (frame) {
        // A move into free VRAM: publish, then retire the RAM copy that was just uploaded.
        gpu.publish(*frame);
        result.frame   = frame;
        result.outcome = Result::Outcome::moved;
        if (local) {
            host.release(*local);
            host.discard_ready(key);
        } else {
            peers.retire(key);
        }
        return result;
    }
    if (!victim) {
        if (local) { host.release(*local); }
        result.outcome = Result::Outcome::streamed;
        return result;
    }
    // key's bytes are in staging. The victim's bytes go to RAM before any VRAM byte changes.
    const auto plan       = *victim;
    const auto write_back = [&](std::span<std::byte> target) { io.write_back(plan, target); };
    // Best effort: puts key's staged bytes back into a free RAM frame. It cannot fail after a
    // writeback failure (key's own frame was just released); after a failed commit with every
    // tier full there is no free RAM frame and key stays unbacked, so its next miss reads the
    // original GGUF bytes (exactness is unaffected, only placement).
    const auto restore_key = [&]() noexcept {
        try {
            const auto writer = [&](std::span<std::byte> target) { io.restore(target); };
            return host.store(key, writer, {}, false) || (peers.store && peers.store(key, writer));
        } catch (...) { return false; }
    };
    result.victim = plan.key;
    if (local) {
        host.release(*local);
        local.reset();
        bool exchanged = false;
        try {
            exchanged = host.exchange(key, plan.key, write_back);
        } catch (...) {
            (void)restore_key();
            throw;
        }
        if (!exchanged) { // key's frame was busy: nothing changed, stay streamed
            result.victim.reset();
            result.denied  = true;
            result.outcome = Result::Outcome::streamed;
            return result;
        }
    } else {
        peers.retire(key);
        bool stored = false;
        try {
            stored = host.store(plan.key, write_back, {}, false) ||
                     (peers.store && peers.store(plan.key, write_back));
        } catch (...) {
            (void)restore_key();
            throw;
        }
        if (!stored) {
            (void)restore_key();
            result.victim.reset();
            result.rolled_back = true;
            result.outcome     = Result::Outcome::streamed;
            return result;
        }
    }
    const auto lease = gpu.exchange(plan, key);
    try {
        io.commit(lease);
    } catch (...) {
        gpu.cancel(lease);
        (void)restore_key();
        throw;
    }
    gpu.publish(lease);
    result.frame   = lease;
    result.outcome = Result::Outcome::exchanged;
    return result;
}

ExpertBackgroundMover::ExpertBackgroundMover(ExpertClassCache& gpu, ExpertPrefetch& host,
                                             Options options, ExpertBackgroundIo io)
    : gpu_(gpu), host_(host), options_(options), io_(std::move(io)) {
    if (!io_.copy || !io_.done || !io_.wait || !io_.fence || !io_.async_ram ||
        !options_.chunk_bytes || !options_.candidates || !std::isfinite(options_.margin) ||
        options_.margin < 1) {
        throw std::invalid_argument("DeepSeek background mover: invalid copy engine or options");
    }
}

void ExpertBackgroundMover::note(std::uint32_t key) {
    (void)gpu_.frame_class(key); // validates the key
    ++stats_.noted;
    const auto found = std::find(candidates_.begin(), candidates_.end(), key);
    if (found != candidates_.end()) { candidates_.erase(found); }
    candidates_.insert(candidates_.begin(), key);
    if (candidates_.size() > options_.candidates) { candidates_.resize(options_.candidates); }
}

bool ExpertBackgroundMover::involves(std::uint32_t key) const noexcept {
    return move_ && move_->key == key;
}

bool ExpertBackgroundMover::try_commit(std::span<const std::uint32_t> protect) {
    if (!move_ || move_->issued < move_->vram.bytes || !io_.done()) { return false; }
    auto& move = *move_;
    // A key of the routed group being served keeps its tier until the group is done: the
    // caller already chose CPU or GPU for it from its current residency.
    if (std::find(protect.begin(), protect.end(), move.key) != protect.end()) {
        ++stats_.deferred_commits;
        return false;
    }
    if (move.up) {
        // K leaves RAM only when nobody reads its frame; then its VRAM frame becomes visible.
        host_.release(move.ram);
        if (!host_.try_discard(move.key)) {
            if (const auto held = host_.lease_ready(move.key)) {
                move.ram = *held;
                ++stats_.deferred_commits;
                return false;
            }
            // K's RAM copy vanished meanwhile: its VRAM copy is now the only one.
        }
        gpu_.publish(move.vram);
        gpu_.release(move.vram);
        ++stats_.committed_up;
    } else {
        // V leaves VRAM only when no enqueued kernel holds its frame; then its RAM frame becomes
        // visible. Kernels enqueued earlier may still read the freed frame: copies into it are
        // fenced behind them (ExpertBackgroundIo::fence) and compute reuse is stream-ordered.
        gpu_.release(move.vram);
        if (!gpu_.idle(move.key)) {
            if (const auto held = gpu_.acquire(move.key)) {
                move.vram = *held;
                ++stats_.deferred_commits;
                return false;
            }
            throw std::logic_error("DeepSeek background mover: demoted key left VRAM");
        }
        (void)gpu_.discard_ready(move.key);
        host_.publish_frame(move.ram);
        ++stats_.committed_down;
        follow_up_ = move.follow;
    }
    move_.reset();
    return true;
}

void ExpertBackgroundMover::cancel() {
    if (!move_) { return; }
    io_.wait();
    const auto move = *move_;
    move_.reset();
    if (move.up) {
        gpu_.cancel(move.vram);
        host_.release(move.ram);
    } else {
        host_.cancel_frame(move.ram);
        gpu_.release(move.vram);
    }
    ++stats_.aborted;
}

bool ExpertBackgroundMover::start(std::span<const std::uint32_t> protect) {
    // Leases key's RAM frame when key may move up: absent from VRAM, used often enough, ready in
    // RAM and copyable asynchronously.
    const auto eligible = [&](std::uint32_t key) -> std::optional<ExpertPrefetch::Lease> {
        if (!gpu_.absent(key) || gpu_.count(key) < options_.min_count) { return {}; }
        auto ram = host_.lease_ready(key);
        if (ram && !io_.async_ram(*ram)) {
            host_.release(*ram);
            return {};
        }
        return ram;
    };
    const auto up = [&](std::uint32_t key, const ExpertPrefetch::Lease& ram) {
        const auto vram = gpu_.fits_free(key) ? gpu_.reserve(key, {}, false)
                                              : std::optional<ExpertClassCache::Lease>{};
        if (!vram) {
            host_.release(ram);
            return false;
        }
        move_ = Move{true, key, *vram, ram, 0, {}};
        ++stats_.started_up;
        return true;
    };
    // 1. The candidate whose demotion just freed a frame of its class.
    if (follow_up_) {
        const auto key = *follow_up_;
        follow_up_.reset();
        if (const auto ram = eligible(key); ram && up(key, *ram)) { return true; }
    }
    // 2. Any candidate that fits free VRAM moves up without a demotion (most recent first), so a
    //    freed frame is used before more RAM slack is spent on demotions.
    for (auto found = candidates_.begin(); found != candidates_.end();) {
        if (!gpu_.fits_free(*found)) {
            ++found;
            continue;
        }
        const auto key = *found;
        found          = candidates_.erase(found);
        if (const auto ram = eligible(key); ram && up(key, *ram)) { return true; }
        ++stats_.dropped;
    }
    // 3. The most recent candidate demotes a colder same-class resident into free RAM first.
    while (!candidates_.empty()) {
        const auto key = candidates_.front();
        candidates_.erase(candidates_.begin());
        if (const auto ram = eligible(key)) {
            host_.release(*ram);
        } else {
            ++stats_.dropped;
            continue;
        }
        const auto victim = gpu_.plan_victim(key, protect, options_.margin);
        if (!victim || !host_.fits_free(victim->key)) {
            ++stats_.dropped;
            continue;
        }
        const auto vram = gpu_.acquire(victim->key);
        if (!vram) {
            ++stats_.dropped;
            continue;
        }
        const auto frame = host_.reserve_frame(victim->key);
        if (!frame || !io_.async_ram(*frame)) {
            if (frame) { host_.cancel_frame(*frame); }
            gpu_.release(*vram);
            ++stats_.dropped;
            continue;
        }
        // Once the victim's frame is free, key moves up into it first.
        move_ = Move{false, victim->key, *vram, *frame, 0, key};
        ++stats_.started_down;
        return true;
    }
    return false;
}

void ExpertBackgroundMover::step(std::uint64_t allowance, std::span<const std::uint32_t> protect) {
    if (move_) { (void)try_commit(protect); }
    if (!allowance) { return; }
    if (!move_ && !start(protect)) { return; }
    auto& move = *move_;
    if (move.issued >= move.vram.bytes || !io_.done()) { return; }
    std::uint64_t budget = allowance;
    if (options_.bytes_per_round) {
        if (round_bytes_ >= options_.bytes_per_round) { return; }
        budget = std::min(budget, options_.bytes_per_round - round_bytes_);
    }
    io_.fence();
    const auto ram = host_.bytes(move.ram);
    bool issued    = false;
    while (move.issued < move.vram.bytes) {
        const auto bytes = std::min(options_.chunk_bytes, move.vram.bytes - move.issued);
        if (issued && bytes > budget) { break; }
        io_.copy(move.up, move.vram, ram, move.issued, bytes);
        issued = true;
        move.issued += bytes;
        budget = bytes >= budget ? 0 : budget - bytes;
        round_bytes_ += bytes;
        ++stats_.chunks;
        (move.up ? stats_.bytes_up : stats_.bytes_down) += bytes;
        if (!budget) { break; }
    }
}

void ExpertBackgroundMover::finish() {
    if (!move_) { return; }
    if (move_->issued >= move_->vram.bytes) {
        io_.wait();
        if (try_commit({})) { return; }
    }
    cancel();
}

bool ExpertBackgroundMover::abort(std::uint32_t key) {
    if (!involves(key)) { return false; }
    cancel();
    return true;
}

void ExpertBackgroundMover::abort_all() {
    cancel();
    candidates_.clear();
    follow_up_.reset();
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

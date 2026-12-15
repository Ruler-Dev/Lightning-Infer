#include "models/deepseek_v41/expert_miss_stager.h"

#include "core/direct_read_queue.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <new>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {
namespace {
using Clock = std::chrono::steady_clock;
constexpr std::uint64_t kBlock = DirectReadQueue::kAlignment;

double elapsed(Clock::time_point since) {
    return std::chrono::duration<double>(Clock::now() - since).count();
}

std::uint64_t round_up(std::uint64_t value) { return (value + kBlock - 1) / kBlock * kBlock; }
} // namespace

ExpertMissStager::ExpertMissStager(PathOf path_of, Options options)
    : path_of_(std::move(path_of)), options_(options) {
    if (!path_of_ || !options_.slot_bytes || !options_.depth || options_.depth > 64 ||
        options_.piece_bytes < kBlock) {
        throw std::invalid_argument("DeepSeek miss stager: invalid options");
    }
    options_.piece_bytes = options_.piece_bytes / kBlock * kBlock;
    // Each matrix widens by at most one block at either end when aligned for unbuffered reads.
    stride_     = round_up(options_.slot_bytes + 6 * kBlock);
    slot_count_ = static_cast<std::size_t>(options_.budget_bytes / stride_);
    if (!slot_count_) { return; }
    const auto bytes = static_cast<std::size_t>(slot_count_ * stride_);
    memory_ = static_cast<std::byte*>(::operator new(bytes, std::align_val_t{kBlock}));
    // Commit the pages now, so the RAM the host tiers plan against afterwards already excludes
    // them (the residency allocates the stager before it plans its RAM blocks).
    std::memset(memory_, 0, bytes);
    slots_.resize(slot_count_);
    try {
        worker_ = std::thread([this] { run(); });
    } catch (...) {
        ::operator delete(memory_, std::align_val_t{kBlock});
        memory_ = nullptr;
        throw;
    }
}

ExpertMissStager::~ExpertMissStager() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    changed_.notify_all();
    // The worker's queue cancels and waits for its reads in flight before the slots are freed.
    if (worker_.joinable()) { worker_.join(); }
    if (memory_) { ::operator delete(memory_, std::align_val_t{kBlock}); }
}

void ExpertMissStager::release(std::size_t slot) {
    auto& entry = slots_[slot];
    const auto found = index_.find(entry.key);
    if (found != index_.end() && found->second == slot) { index_.erase(found); }
    entry = Slot{};
}

ExpertMissStager::Issue ExpertMissStager::issue(const void* owner, std::uint64_t key,
                                                std::uint32_t layer,
                                                const std::array<StagedExtent, 3>& extents,
                                                std::uint64_t frame_bytes, bool lookahead) {
    std::array<Region, 3> regions{};
    std::uint64_t used = 0, pieces = 0;
    bool valid = frame_bytes > 0 && frame_bytes <= options_.slot_bytes;
    for (std::size_t m = 0; valid && m < extents.size(); ++m) {
        const auto& extent = extents[m];
        if (!extent.bytes || extent.position > frame_bytes ||
            extent.bytes > frame_bytes - extent.position ||
            extent.offset > UINT64_MAX - extent.bytes - kBlock) {
            valid = false;
            break;
        }
        for (std::size_t other = 0; other < m; ++other) {
            const auto& previous = extents[other];
            if (extent.position < previous.position + previous.bytes &&
                previous.position < extent.position + extent.bytes) {
                valid = false; // overlapping positions
            }
        }
        auto& region          = regions[m];
        region.aligned_offset = extent.offset / kBlock * kBlock;
        region.aligned_bytes  = round_up(extent.offset - region.aligned_offset + extent.bytes);
        region.slot_offset    = used;
        used += region.aligned_bytes;
        pieces += (region.aligned_bytes + options_.piece_bytes - 1) / options_.piece_bytes;
    }
    if (!valid || used > stride_) {
        std::lock_guard lock(mutex_);
        ++stats_.unstageable;
        return Issue::unstageable;
    }
    {
        std::lock_guard lock(mutex_);
        if (const auto found = index_.find(key); found != index_.end()) {
            if (!lookahead) { slots_[found->second].demanded = true; }
            ++stats_.present;
            return Issue::present;
        }
        const auto free = std::find_if(slots_.begin(), slots_.end(),
                                       [](const Slot& slot) { return slot.state == State::free; });
        if (free == slots_.end()) {
            ++stats_.no_slot;
            return Issue::no_slot;
        }
        const auto slot = static_cast<std::size_t>(free - slots_.begin());
        auto& entry       = *free;
        entry.state       = State::flight;
        entry.owner       = owner;
        entry.key         = key;
        entry.frame_bytes = frame_bytes;
        entry.read_bytes  = used;
        entry.layer       = layer;
        entry.remaining   = static_cast<std::uint32_t>(pieces);
        entry.lookahead   = lookahead;
        entry.demanded    = !lookahead;
        entry.extents     = extents;
        entry.regions     = regions;
        index_[key]       = slot;
        for (std::size_t m = 0; m < regions.size(); ++m) {
            for (std::uint64_t at = 0; at < regions[m].aligned_bytes; at += options_.piece_bytes) {
                inbox_.push_back({slot, extents[m].file, regions[m].aligned_offset + at,
                                  std::min(options_.piece_bytes, regions[m].aligned_bytes - at),
                                  regions[m].slot_offset + at, lookahead});
            }
        }
        outstanding_ += pieces;
        ++stats_.issued;
        stats_.lookahead_issued += lookahead;
        stats_.pieces += pieces;
        stats_.read_bytes += used;
    }
    changed_.notify_all();
    return Issue::issued;
}

ExpertMissStager::Take ExpertMissStager::take(std::uint64_t key, std::span<std::byte> target) {
    Take result;
    std::unique_lock lock(mutex_);
    const auto found = index_.find(key);
    if (found == index_.end()) { return result; }
    const auto slot = found->second;
    auto& entry     = slots_[slot];
    if (entry.frame_bytes != target.size() || entry.state == State::consuming) { return result; }
    result.lookahead = entry.lookahead;
    if (entry.state == State::flight) {
        result.waited      = true;
        const auto started = Clock::now();
        // A waited-on entry is never retired (consuming), so the slot stays this key's.
        entry.state = State::consuming;
        changed_.wait(lock, [&] { return entry.remaining == 0; });
        result.wait_seconds = elapsed(started);
    }
    if (entry.failure) {
        result.failed = true;
        release(slot);
        changed_.notify_all();
        return result;
    }
    entry.state       = State::consuming;
    const auto copied = Clock::now();
    lock.unlock();
    // Exactly the source reader's frame: zeros, then each matrix at its position.
    std::array<std::size_t, 3> order{0, 1, 2};
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return entry.extents[a].position < entry.extents[b].position;
    });
    std::uint64_t cursor = 0;
    for (const auto m : order) {
        const auto& extent = entry.extents[m];
        const auto& region = entry.regions[m];
        if (extent.position > cursor) {
            std::memset(target.data() + cursor, 0, static_cast<std::size_t>(extent.position - cursor));
        }
        std::memcpy(target.data() + extent.position,
                    slot_bytes(slot) + region.slot_offset + (extent.offset - region.aligned_offset),
                    static_cast<std::size_t>(extent.bytes));
        cursor = extent.position + extent.bytes;
    }
    if (cursor < target.size()) {
        std::memset(target.data() + cursor, 0, static_cast<std::size_t>(target.size() - cursor));
    }
    result.copy_seconds = elapsed(copied);
    result.read_bytes   = entry.read_bytes;
    result.staged       = true;
    lock.lock();
    release(slot);
    ++stats_.taken;
    lock.unlock();
    changed_.notify_all();
    return result;
}

bool ExpertMissStager::pending(std::uint64_t key) const {
    std::lock_guard lock(mutex_);
    const auto found = index_.find(key);
    return found != index_.end() && slots_[found->second].remaining != 0;
}

bool ExpertMissStager::contains(std::uint64_t key) const {
    std::lock_guard lock(mutex_);
    return index_.contains(key);
}

std::size_t ExpertMissStager::wait_any(std::span<const std::uint64_t> keys) {
    if (keys.empty()) { return 0; }
    std::unique_lock lock(mutex_);
    for (;;) {
        for (std::size_t index = 0; index < keys.size(); ++index) {
            const auto found = index_.find(keys[index]);
            if (found == index_.end() || slots_[found->second].remaining == 0) { return index; }
        }
        changed_.wait(lock);
    }
}

ExpertMissStager::Retired ExpertMissStager::retire(const void* owner,
                                                   const std::function<bool(std::uint32_t)>& keep) {
    Retired result;
    {
        std::lock_guard lock(mutex_);
        for (std::size_t slot = 0; slot < slots_.size(); ++slot) {
            auto& entry = slots_[slot];
            if (entry.state == State::free || entry.state == State::consuming || entry.orphan ||
                entry.owner != owner || (keep && keep(entry.layer))) {
                continue;
            }
            ++result.entries;
            result.bytes += entry.read_bytes;
            if (entry.lookahead) {
                ++result.lookahead_entries;
                result.lookahead_bytes += entry.read_bytes;
            }
            if (entry.state == State::flight) {
                // Freed by the worker when its last piece completes.
                entry.orphan = true;
                if (const auto found = index_.find(entry.key);
                    found != index_.end() && found->second == slot) {
                    index_.erase(found);
                }
            } else {
                release(slot);
            }
        }
    }
    changed_.notify_all();
    return result;
}

ExpertMissStager::Stats ExpertMissStager::stats() const {
    std::lock_guard lock(mutex_);
    return stats_;
}

void ExpertMissStager::run() {
    DirectReadQueue::Options queue_options;
    queue_options.demand_depth   = options_.depth;
    queue_options.prefetch_depth = std::max<std::uint32_t>(1, options_.depth * 3 / 4);
    queue_options.total_depth    = options_.depth;
    queue_options.prefetch_split = static_cast<std::size_t>(options_.piece_bytes);
    DirectReadQueue queue(queue_options);
    std::unordered_map<std::size_t, std::uint32_t> files;
    std::vector<Request> batch;
    std::vector<std::size_t> rejected;
    std::vector<DirectReadQueue::Completion> done;
    const auto complete = [&](std::size_t slot, bool ok) {
        auto& entry = slots_[slot];
        if (!entry.remaining) { return; }
        --outstanding_;
        entry.failure = entry.failure || !ok;
        if (--entry.remaining) { return; }
        entry.failure ? ++stats_.failed : ++stats_.completed;
        if (entry.orphan) {
            release(slot);
        } else if (entry.state == State::flight) {
            entry.state = entry.failure ? State::failed : State::landed;
        } // consuming: take() is waiting on `remaining`
    };
    std::unique_lock lock(mutex_);
    for (;;) {
        changed_.wait(lock, [&] { return stopping_ || !inbox_.empty() || outstanding_ > 0; });
        if (stopping_) { break; }
        batch.swap(inbox_);
        lock.unlock();
        rejected.clear();
        for (const auto& request : batch) {
            try {
                auto file = files.find(request.file);
                if (file == files.end()) {
                    file = files.emplace(request.file, queue.open(path_of_(request.file))).first;
                }
                if (request.offset + request.bytes > queue.file_bytes(file->second)) {
                    // A tail read past the end of the shard would be short: let the source
                    // reader handle this expert.
                    rejected.push_back(request.slot);
                    continue;
                }
                queue.submit({file->second, request.offset, static_cast<std::size_t>(request.bytes),
                              slot_bytes(request.slot) + request.slot_offset,
                              request.lookahead ? DirectReadQueue::Priority::Prefetch
                                                : DirectReadQueue::Priority::Demand,
                              request.slot});
            } catch (...) { rejected.push_back(request.slot); }
        }
        batch.clear();
        done.clear();
        if (queue.pending()) {
            try {
                queue.poll(done, std::chrono::microseconds(250));
            } catch (...) {
                // Unexpected: give up every read in flight (their callers read the source).
                queue.cancel_all();
            }
        }
        lock.lock();
        for (const auto slot : rejected) { complete(slot, false); }
        for (const auto& completion : done) {
            complete(static_cast<std::size_t>(completion.tag),
                     completion.status == DirectReadQueue::Status::Ok);
        }
        if (!rejected.empty() || !done.empty()) { changed_.notify_all(); }
    }
}

} // namespace infernix::models::deepseek_v41

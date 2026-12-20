#pragma once

// WP3 CPU lane for the DeepSeek-V4.1 decode MoE (ProgramToggles::cpu_lane_io / cpu_lane_overlap).
// Host-only: no CUDA. program.cpp keeps every residency call on the segment's own thread and uses
// CpuLaneThread only to run the canonical CPU expert while it launches the layer's GPU work.

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace infernix::models::deepseek_v41 {

// One persistent helper thread that runs a single task at a time.
class CpuLaneThread {
public:
    CpuLaneThread() : thread_([this] { run(); }) {}

    ~CpuLaneThread() {
        {
            const std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        thread_.join();
    }

    CpuLaneThread(const CpuLaneThread&)            = delete;
    CpuLaneThread& operator=(const CpuLaneThread&) = delete;

    void start(std::function<void()> task) {
        if (!task) { throw std::invalid_argument("DeepSeek CPU lane: empty task"); }
        const std::lock_guard lock(mutex_);
        if (busy_) { throw std::logic_error("DeepSeek CPU lane: task already running"); }
        task_  = std::move(task);
        error_ = nullptr;
        busy_  = true;
        ready_.notify_all();
    }

    // Waits for the running task (if any) and rethrows its exception.
    void wait() {
        std::unique_lock lock(mutex_);
        done_.wait(lock, [this] { return !busy_; });
        if (auto error = std::exchange(error_, nullptr)) { std::rethrow_exception(error); }
    }

    void wait_noexcept() noexcept {
        std::unique_lock lock(mutex_);
        done_.wait(lock, [this] { return !busy_; });
        error_ = nullptr;
    }

    bool busy() const {
        const std::lock_guard lock(mutex_);
        return busy_;
    }

private:
    void run() {
        std::unique_lock lock(mutex_);
        for (;;) {
            ready_.wait(lock, [this] { return stopping_ || static_cast<bool>(task_); });
            if (stopping_ && !task_) { return; }
            auto task = std::move(task_);
            task_     = nullptr;
            lock.unlock();
            std::exception_ptr error;
            try {
                task();
            } catch (...) { error = std::current_exception(); }
            lock.lock();
            error_ = error;
            busy_  = false;
            done_.notify_all();
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable ready_, done_;
    std::function<void()> task_;
    std::exception_ptr error_;
    bool busy_ = false, stopping_ = false;
    std::thread thread_; // last: starts after every other member is constructed
};

// Joins the lane on every exit from the scope that lent it host weights: a host lease must outlive
// every read of the leased frame, also when the scope unwinds.
class CpuLaneJoin {
public:
    explicit CpuLaneJoin(CpuLaneThread& lane) noexcept : lane_(lane) {}
    ~CpuLaneJoin() {
        if (!joined_) { lane_.wait_noexcept(); }
    }
    CpuLaneJoin(const CpuLaneJoin&)            = delete;
    CpuLaneJoin& operator=(const CpuLaneJoin&) = delete;
    void wait() {
        joined_ = true;
        lane_.wait();
    }
    // Sync-lean decode: the task no longer reads anything this scope lent it (it owns copies of
    // its inputs and the frames stay untouched until the owner joins it later); no wait here.
    void detach() noexcept { joined_ = true; }

private:
    CpuLaneThread& lane_;
    bool joined_ = false;
};

// Where each routed contribution of one decode layer lives. Routes are classified in route order;
// a borrowed batch result is the n-th packed column of the batch, a CPU result the n-th packed
// pinned/device column, every other route its own column. The combine then reads route r's
// contribution from plan.kind[r] / plan.index[r] and adds them in route order.
enum class DecodeRouteKind : std::uint8_t { packed_remote, slot_remote, cpu, gpu };

struct DecodeRoutePlan {
    std::vector<DecodeRouteKind> kind;
    std::vector<std::uint32_t> index;
    std::uint32_t packed_remote = 0, cpu = 0;

    // Appends route `kind.size()`; returns its index in its storage.
    std::uint32_t push(DecodeRouteKind value) {
        std::uint32_t slot = static_cast<std::uint32_t>(kind.size());
        if (value == DecodeRouteKind::packed_remote) { slot = packed_remote++; }
        if (value == DecodeRouteKind::cpu) { slot = cpu++; }
        kind.push_back(value);
        index.push_back(slot);
        return slot;
    }
};

} // namespace infernix::models::deepseek_v41

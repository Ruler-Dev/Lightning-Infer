#include "core/readonly_mapping_lock.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <cerrno>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace infernix {
namespace {

[[noreturn]] void lock_failure(const std::string& message) {
    throw std::runtime_error("Readonly mapping lock: " + message);
}

std::uint64_t add(std::uint64_t first, std::uint64_t second) {
    if (second > std::numeric_limits<std::uint64_t>::max() - first) {
        lock_failure("byte extent overflow");
    }
    return first + second;
}

#ifdef _WIN32
struct WorkingSetQuota {
    SIZE_T minimum = 0;
    SIZE_T maximum = 0;
    DWORD flags = 0;

    bool read() noexcept {
        return ::GetProcessWorkingSetSizeEx(::GetCurrentProcess(), &minimum, &maximum,
                                             &flags) != FALSE;
    }

    bool write() const noexcept {
        return ::SetProcessWorkingSetSizeEx(::GetCurrentProcess(), minimum, maximum,
                                             flags) != FALSE;
    }

    bool operator==(const WorkingSetQuota&) const = default;
};

class WorkingSetLease {
public:
    WorkingSetLease() = default;
    WorkingSetLease(const WorkingSetLease&) = delete;
    WorkingSetLease& operator=(const WorkingSetLease&) = delete;
    ~WorkingSetLease() { reset(); }

    void acquire(std::uint64_t bytes) {
        auto& shared = state();
        const std::lock_guard lock(shared.mutex);
        WorkingSetQuota previous;
        if (!previous.read()) {
            lock_failure("Windows working-set query failed: " +
                              std::to_string(::GetLastError()));
        }
        if (shared.bytes && previous != shared.applied) {
            lock_failure("Windows working-set quota changed during an active lock lease");
        }
        const auto baseline = shared.bytes ? shared.baseline : previous;
        const auto total = add(shared.bytes, bytes);
        const auto desired = quota(baseline, total);
        if (!desired.write()) {
            lock_failure("Windows working-set reservation failed: " +
                              std::to_string(::GetLastError()));
        }
        WorkingSetQuota applied;
        if (!applied.read() || applied.minimum < desired.minimum ||
            applied.maximum < desired.maximum || applied.flags != desired.flags) {
            if (!previous.write()) {
                std::fprintf(stderr, "Readonly mapping lock: working-set rollback failed: %lu\n",
                             static_cast<unsigned long>(::GetLastError()));
            }
            lock_failure("Windows working-set reservation was not confirmed");
        }
        shared.baseline = baseline;
        shared.applied = applied;
        shared.bytes = total;
        bytes_ = bytes;
    }

    void reset() noexcept {
        if (!bytes_) { return; }
        auto& shared = state();
        const std::lock_guard lock(shared.mutex);
        shared.bytes -= bytes_;
        bytes_ = 0;
        WorkingSetQuota current;
        if (!current.read() || current != shared.applied) {
            std::fprintf(stderr, "Readonly mapping lock: externally changed working-set quota "
                                 "left untouched during release\n");
            return;
        }
        const auto desired = shared.bytes ? quota(shared.baseline, shared.bytes) : shared.baseline;
        if (!desired.write() || !shared.applied.read()) {
            std::fprintf(stderr, "Readonly mapping lock: working-set restoration failed: %lu\n",
                         static_cast<unsigned long>(::GetLastError()));
        }
    }

private:
    struct State {
        std::mutex mutex;
        WorkingSetQuota baseline;
        WorkingSetQuota applied;
        std::uint64_t bytes = 0;
    };

    static State& state() {
        static State shared;
        return shared;
    }

    static WorkingSetQuota quota(const WorkingSetQuota& baseline, std::uint64_t bytes) {
        constexpr std::uint64_t overhead = 16ULL << 20;
        constexpr std::uint64_t maximum_above = 64ULL << 20;
        const auto minimum = add(baseline.minimum, add(bytes, overhead));
        const auto maximum = std::max<std::uint64_t>(baseline.maximum,
                                                    add(minimum, maximum_above));
        if (maximum > std::numeric_limits<SIZE_T>::max()) {
            lock_failure("Windows working-set quota exceeds native size domain");
        }
        return {static_cast<SIZE_T>(minimum), static_cast<SIZE_T>(maximum), baseline.flags};
    }

    std::uint64_t bytes_ = 0;
};
#endif

}

struct ReadOnlyMappingLock::Impl {
    explicit Impl(std::span<const std::byte> mapped) { acquire(mapped); }
    ~Impl() { reset(); }

    void acquire(std::span<const std::byte> mapped) {
        const auto page_bytes = ReadOnlyMappingLock::page_bytes();
        if (mapped.empty()) { lock_failure("readonly mapping is empty"); }
        const auto bytes = add(mapped.size(), page_bytes - 1) / page_bytes * page_bytes;
        if (reinterpret_cast<std::uintptr_t>(mapped.data()) % page_bytes ||
            bytes > std::numeric_limits<std::size_t>::max()) {
            lock_failure("mapping is not page aligned or exceeds native size domain");
        }
        address_ = const_cast<std::byte*>(mapped.data());
        page_bytes_ = page_bytes;
        try {
#ifdef _WIN32
            quota_.acquire(bytes);
            constexpr std::uint64_t chunk_bytes = 16ULL << 20;
            while (locked_bytes_ < bytes) {
                const auto count = static_cast<SIZE_T>(std::min(chunk_bytes, bytes - locked_bytes_));
                auto* chunk = address_ + static_cast<std::size_t>(locked_bytes_);
                if (!::VirtualLock(chunk, count)) {
                    const auto error = ::GetLastError();
                    for (SIZE_T offset = 0; offset < count; offset += page_bytes_) {
                        if (!::VirtualUnlock(chunk + offset, static_cast<SIZE_T>(page_bytes_)) &&
                            ::GetLastError() != ERROR_NOT_LOCKED) {
                            std::fprintf(stderr, "Readonly mapping lock: partial lock rollback "
                                                 "failed: %lu\n",
                                         static_cast<unsigned long>(::GetLastError()));
                        }
                    }
                    lock_failure("Windows VirtualLock failed: " + std::to_string(error));
                }
                locked_bytes_ += count;
            }
#elif defined(__linux__)
            rlimit limit{};
            if (::getrlimit(RLIMIT_MEMLOCK, &limit) == 0 && limit.rlim_cur != RLIM_INFINITY &&
                bytes > static_cast<std::uint64_t>(limit.rlim_cur)) {
                lock_failure("OS mlock budget exceeds RLIMIT_MEMLOCK");
            }
            if (::mlock(address_, static_cast<std::size_t>(bytes)) != 0) {
                const auto error = errno;
                (void)::munlock(address_, static_cast<std::size_t>(bytes));
                lock_failure("OS mlock failed: " + std::to_string(error));
            }
            locked_bytes_ = bytes;
#endif
        } catch (...) {
            reset();
            throw;
        }
    }

    [[nodiscard]] std::uint64_t bytes() const noexcept { return locked_bytes_; }

private:
    void reset() noexcept {
        if (locked_bytes_) {
#ifdef _WIN32
            if (!::VirtualUnlock(address_, static_cast<SIZE_T>(locked_bytes_))) {
                std::fprintf(stderr, "Readonly mapping lock: VirtualUnlock failed: %lu\n",
                             static_cast<unsigned long>(::GetLastError()));
            }
#elif defined(__linux__)
            if (::munlock(address_, static_cast<std::size_t>(locked_bytes_)) != 0) {
                std::fprintf(stderr, "Readonly mapping lock: munlock failed: %d\n", errno);
            }
#endif
            locked_bytes_ = 0;
        }
#ifdef _WIN32
        quota_.reset();
#endif
        address_ = nullptr;
    }

    std::byte* address_ = nullptr;
    std::uint64_t page_bytes_ = 0;
    std::uint64_t locked_bytes_ = 0;
#ifdef _WIN32
    WorkingSetLease quota_;
#endif
};

std::uint64_t ReadOnlyMappingLock::page_bytes() {
    std::uint64_t bytes = 0;
#ifdef _WIN32
    SYSTEM_INFO info{};
    ::GetSystemInfo(&info);
    bytes = info.dwPageSize;
#elif defined(__linux__)
    const auto native_bytes = ::sysconf(_SC_PAGESIZE);
    if (native_bytes <= 0) { lock_failure("OS page size unavailable"); }
    bytes = static_cast<std::uint64_t>(native_bytes);
#else
    lock_failure("OS readonly mapping locks are unsupported on this platform");
#endif
    if (!bytes || (bytes & (bytes - 1))) { lock_failure("invalid OS page size"); }
    return bytes;
}

ReadOnlyMappingLock::ReadOnlyMappingLock(std::span<const std::byte> mapped)
    : impl_(std::make_unique<Impl>(mapped)) {}

ReadOnlyMappingLock::~ReadOnlyMappingLock() = default;

std::uint64_t ReadOnlyMappingLock::bytes() const noexcept { return impl_->bytes(); }

}

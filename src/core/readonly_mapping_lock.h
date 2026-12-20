#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace infernix {

class ReadOnlyMappingLock {
public:
    explicit ReadOnlyMappingLock(std::span<const std::byte> mapped);
    ~ReadOnlyMappingLock();
    ReadOnlyMappingLock(const ReadOnlyMappingLock&) = delete;
    ReadOnlyMappingLock& operator=(const ReadOnlyMappingLock&) = delete;
    ReadOnlyMappingLock(ReadOnlyMappingLock&&) = delete;
    ReadOnlyMappingLock& operator=(ReadOnlyMappingLock&&) = delete;

    [[nodiscard]] static std::uint64_t page_bytes();
    [[nodiscard]] std::uint64_t bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}

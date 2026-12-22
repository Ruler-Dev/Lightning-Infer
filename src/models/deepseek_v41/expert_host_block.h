#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {

class ExpertHostBlock {
public:
    using Pin = void* (*)(std::size_t);
    using Unpin = void (*)(std::byte*);

    ExpertHostBlock(std::size_t bytes, Pin pin, Unpin unpin, std::size_t remaining = ~std::size_t{0})
        : storage_(nullptr, unpin), size_(bytes) {
        if (!bytes || bytes > (8ULL << 30) || !pin || !unpin) {
            throw std::invalid_argument("DeepSeek host block must be 1 byte..8 GiB");
        }
        auto* pinned = bytes <= remaining ? static_cast<std::byte*>(pin(bytes)) : nullptr;
        if (pinned) {
            storage_.reset(pinned);
            pinned_ = true;
        } else {
            storage_ = Storage(new std::byte[bytes](), [](std::byte* pointer) { delete[] pointer; });
        }
    }

    ExpertHostBlock(ExpertHostBlock&&) noexcept = default;
    ExpertHostBlock& operator=(ExpertHostBlock&&) noexcept = default;
    void* data() const noexcept { return storage_.get(); }
    std::size_t size() const noexcept { return size_; }
    bool pinned() const noexcept { return pinned_; }

private:
    using Storage = std::unique_ptr<std::byte[], Unpin>;
    Storage storage_;
    std::size_t size_ = 0;
    bool pinned_ = false;
};

}

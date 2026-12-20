#pragma once

#include "models/deepseek_v41/config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::deepseek_v41 {

class EngramHasher {
public:
    struct History {
        std::array<std::int32_t, 8> ids{};
        std::uint32_t count                   = 0;
        bool operator==(const History&) const = default;
    };

    EngramHasher(const EngramHash& hash, std::vector<std::int32_t> token_map);

    [[nodiscard]] const EngramHash& hash() const noexcept { return hash_; }

    [[nodiscard]] std::size_t rows_per_token() const noexcept;
    [[nodiscard]] std::int32_t compressed(std::int32_t token) const;

    void rows(History& history, std::span<const std::int32_t> tokens,
              std::span<std::uint64_t> local_rows, bool advance = true) const;

private:
    EngramHash hash_;
    std::vector<std::int32_t> token_map_;
    std::int32_t largest_id_ = 0;
};

}

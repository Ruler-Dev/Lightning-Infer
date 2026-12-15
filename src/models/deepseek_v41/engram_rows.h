#pragma once

#include "core/read_only_file.h"
#include "models/deepseek_v41/gguf_storage.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace infernix::models::deepseek_v41 {

class EngramRows {
public:
    // Largest supported stored row (Q8_0); IQ4_NL 144, Q5_K 176, Q6_K 210 bytes.
    static constexpr std::size_t max_row_bytes           = EngramRowFormat::max_row_bytes;
    static constexpr std::size_t default_hot_cache_bytes = 64 * 1024 * 1024;

    class Workspace {
    public:
        explicit Workspace(std::size_t max_rows,
                           std::size_t hot_cache_bytes = default_hot_cache_bytes);

        struct Counters {
            std::uint64_t rows = 0, blocks = 0, bytes = 0;
            std::uint64_t cache_hits = 0, cache_misses = 0, evictions = 0;
        };

        [[nodiscard]] const Counters& counters() const noexcept { return counters_; }

        [[nodiscard]] std::size_t hot_cache_bytes() const noexcept {
            return hot_rows_.capacity() * sizeof(HotRow);
        }

        [[nodiscard]] std::size_t hot_rows_capacity() const noexcept { return hot_rows_.size(); }

    private:
        friend class EngramRows;

        struct HotRow {
            std::uint64_t row   = 0;
            std::uint32_t layer = 0;
            std::uint8_t age    = 0;
            bool valid          = false;
            std::array<std::byte, max_row_bytes> bytes{};
        };

        std::size_t max_rows_;
        std::size_t cache_ways_;
        std::vector<HotRow> hot_rows_;
        std::shared_ptr<const std::byte> owner_;
        std::vector<std::uint64_t> offsets_;
        Counters counters_;
    };

    EngramRows(const GgufStorage& storage, const EngramHash& config);

    // Bytes of one stored row and its original block format, the same for every table.
    [[nodiscard]] std::size_t row_bytes() const noexcept { return row_bytes_; }
    [[nodiscard]] QType format() const noexcept { return format_; }

    void read(std::uint32_t layer, std::span<const std::uint64_t> rows, std::span<std::byte> output,
              Workspace& workspace) const;

private:
    struct Source {
        std::size_t external_file;
        ReadOnlyFile file;
        std::uint64_t bytes;
    };

    struct Table {
        std::uint32_t layer;
        std::size_t source;
        std::uint64_t offset, rows;
    };

    std::size_t row_bytes_ = 0;
    QType format_          = QType::GGUF_IQ4_NL;
    std::vector<Source> sources_;
    std::vector<Table> tables_;
    std::shared_ptr<const std::byte> owner_ = std::make_shared<const std::byte>();
};

} // namespace infernix::models::deepseek_v41

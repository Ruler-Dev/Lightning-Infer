#pragma once

#include "core/read_only_file.h"
#include "models/deepseek_v41/gguf_storage.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::deepseek_v41 {

class EngramRows {
public:
    static constexpr std::size_t row_bytes = 144;

    class Workspace {
    public:
        explicit Workspace(std::size_t max_rows);

        struct Counters {
            std::uint64_t rows = 0, blocks = 0, bytes = 0;
        };

        [[nodiscard]] const Counters& counters() const noexcept { return counters_; }

    private:
        friend class EngramRows;

        struct Part {
            std::uint64_t block;
            std::size_t destination;
            std::uint16_t source, bytes;
        };

        std::size_t max_rows_;
        std::vector<std::byte> ring_;
        std::vector<Part> parts_;
        std::vector<std::uint64_t> offsets_;
        std::vector<std::size_t> first_;
        Counters counters_;
    };

    EngramRows(const GgufStorage& storage, const EngramHash& config);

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

    std::vector<Source> sources_;
    std::vector<Table> tables_;
};

}

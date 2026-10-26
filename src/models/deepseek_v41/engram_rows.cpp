#include "models/deepseek_v41/engram_rows.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {
namespace {

constexpr std::size_t block_bytes = 4096;
constexpr std::size_t ring_blocks = 64;

std::span<std::byte> aligned_ring(std::vector<std::byte>& storage) {
    const auto address = reinterpret_cast<std::uintptr_t>(storage.data());
    const auto offset  = (block_bytes - address % block_bytes) % block_bytes;
    return {storage.data() + offset, ring_blocks * block_bytes};
}

}

EngramRows::Workspace::Workspace(std::size_t max_rows)
    : max_rows_(max_rows), ring_((ring_blocks + 1) * block_bytes) {
    if (max_rows == 0 || max_rows > std::numeric_limits<std::size_t>::max() / (2 * sizeof(Part))) {
        throw std::invalid_argument("Engram rows: invalid workspace capacity");
    }
    parts_.reserve(2 * max_rows);
    offsets_.reserve(2 * max_rows);
    first_.reserve(2 * max_rows + 1);
}

EngramRows::EngramRows(const GgufStorage& storage, const EngramHash& config) {
    if (config.head_dim != 256 || config.layers.size() != config.layer_rows.size()) {
        throw std::invalid_argument("Engram rows: expected 256-value IQ4_NL rows");
    }
    for (std::size_t index = 0; index < config.layers.size(); ++index) {
        const auto layer = config.layers[index];
        if (config.layer_rows[index] == 0 ||
            std::any_of(tables_.begin(), tables_.end(),
                        [&](const Table& table) { return table.layer == layer; })) {
            throw std::invalid_argument("Engram rows: empty or repeated table");
        }
        const auto first = storage.engram_row(layer, 0);
        const auto last  = storage.engram_row(layer, config.layer_rows[index] - 1);
        if (first.format != QType::GGUF_IQ4_NL || first.bytes != row_bytes ||
            last.file != first.file || last.bytes != row_bytes || last.offset < first.offset ||
            (last.offset - first.offset) / row_bytes != config.layer_rows[index] - 1) {
            throw std::invalid_argument("Engram rows: inconsistent stored row extents");
        }
        auto source = std::find_if(sources_.begin(), sources_.end(), [&](const Source& candidate) {
            return candidate.external_file == first.file;
        });
        if (source == sources_.end()) {
            sources_.push_back(
                {first.file, ReadOnlyFile(storage.file_path(first.file), FileMapping::None), 0});
            source        = sources_.end() - 1;
            source->bytes = source->file.current_bytes();
        }
        if (last.offset > source->bytes || row_bytes > source->bytes - last.offset) {
            throw std::runtime_error("Engram rows: stored table extends past its source file");
        }
        tables_.push_back({layer, static_cast<std::size_t>(source - sources_.begin()), first.offset,
                           config.layer_rows[index]});
    }
}

void EngramRows::read(std::uint32_t layer, std::span<const std::uint64_t> rows,
                      std::span<std::byte> output, Workspace& workspace) const {
    const auto table = std::find_if(tables_.begin(), tables_.end(),
                                    [&](const Table& value) { return value.layer == layer; });
    if (table == tables_.end() || rows.size() > workspace.max_rows_ ||
        rows.size() > std::numeric_limits<std::size_t>::max() / row_bytes ||
        output.size() != rows.size() * row_bytes) {
        throw std::invalid_argument(
            "Engram rows: unknown layer or invalid request/output capacity");
    }
    for (auto row : rows) {
        if (row >= table->rows) { throw std::out_of_range("Engram rows: row outside its table"); }
    }
    if (rows.empty()) { return; }
    const auto& source = sources_[table->source];
    if (source.file.current_bytes() != source.bytes) {
        throw std::runtime_error("Engram rows: source file size changed");
    }
    auto& parts   = workspace.parts_;
    auto& offsets = workspace.offsets_;
    auto& first   = workspace.first_;
    parts.clear();
    offsets.clear();
    first.clear();
    for (std::size_t index = 0; index < rows.size(); ++index) {
        auto address            = table->offset + rows[index] * row_bytes;
        std::size_t destination = index * row_bytes, remaining = row_bytes;
        while (remaining != 0) {
            const auto within = static_cast<std::size_t>(address % block_bytes);
            const auto count  = std::min(remaining, block_bytes - within);
            parts.push_back({address - within, destination, static_cast<std::uint16_t>(within),
                             static_cast<std::uint16_t>(count)});
            destination += count;
            address += count;
            remaining -= count;
        }
    }
    std::sort(parts.begin(), parts.end(),
              [](const Workspace::Part& left, const Workspace::Part& right) {
                  return left.block < right.block;
              });
    for (std::size_t index = 0; index < parts.size(); ++index) {
        if (offsets.empty() || offsets.back() != parts[index].block) {
            offsets.push_back(parts[index].block);
            first.push_back(index);
        }
    }
    first.push_back(parts.size());
    const auto consume = [&](std::size_t index, std::span<const std::byte> block) {
        for (auto part_index = first[index]; part_index < first[index + 1]; ++part_index) {
            const auto& part = parts[part_index];
            if (part.source > block.size() || part.bytes > block.size() - part.source) {
                throw std::runtime_error("Engram rows: source read ended inside a requested row");
            }
            std::memcpy(output.data() + part.destination, block.data() + part.source, part.bytes);
        }
        ++workspace.counters_.blocks;
        workspace.counters_.bytes += block.size();
    };
    auto ring             = aligned_ring(workspace.ring_);
    const bool tail       = source.bytes - offsets.back() < block_bytes;
    const auto full_count = offsets.size() - std::size_t(tail);
    if (full_count != 0) {
        source.file.read_direct_blocks(std::span<const std::uint64_t>(offsets).first(full_count),
                                       block_bytes, ring, consume);
    }
    if (tail) {
        const auto received = source.file.read_direct(offsets.back(), ring.first(block_bytes));
        if (received != source.bytes - offsets.back()) {
            throw std::runtime_error("Engram rows: incomplete source tail");
        }
        consume(offsets.size() - 1, ring.first(received));
    }
    workspace.counters_.rows += rows.size();
}

}

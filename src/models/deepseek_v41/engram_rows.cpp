#include "models/deepseek_v41/engram_rows.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {
namespace {

constexpr std::size_t block_bytes = 4096;

}

EngramRows::Workspace::Workspace(std::size_t max_rows, std::size_t hot_cache_bytes)
    : max_rows_(max_rows), cache_ways_(std::min<std::size_t>(4, hot_cache_bytes / sizeof(HotRow))) {
    if (max_rows == 0 ||
        max_rows > std::numeric_limits<std::size_t>::max() / (2 * sizeof(std::uint64_t))) {
        throw std::invalid_argument("Engram rows: invalid workspace capacity");
    }
    if (cache_ways_ != 0) {
        hot_rows_.resize(hot_cache_bytes / sizeof(HotRow) / cache_ways_ * cache_ways_);
        if (this->hot_cache_bytes() > hot_cache_bytes) {
            throw std::runtime_error("Engram rows: hot cache allocation exceeds its budget");
        }
    }
    offsets_.reserve(2 * max_rows);
}

EngramRows::EngramRows(const GgufStorage& storage, const EngramHash& config) {
    format_    = storage.engram_format();
    row_bytes_ = EngramRowFormat::row_bytes(format_);
    if (config.head_dim != 256 || config.layers.size() != config.layer_rows.size() || !row_bytes_) {
        throw std::invalid_argument("Engram rows: expected 256-value rows of a supported format");
    }
    const auto row_bytes = row_bytes_;
    for (std::size_t index = 0; index < config.layers.size(); ++index) {
        const auto layer = config.layers[index];
        if (config.layer_rows[index] == 0 ||
            std::any_of(tables_.begin(), tables_.end(),
                        [&](const Table& table) { return table.layer == layer; })) {
            throw std::invalid_argument("Engram rows: empty or repeated table");
        }
        const auto first = storage.engram_row(layer, 0);
        const auto last  = storage.engram_row(layer, config.layer_rows[index] - 1);
        if (first.format != format_ || first.bytes != row_bytes ||
            last.format != first.format || last.file != first.file || last.bytes != row_bytes ||
            last.offset < first.offset || (last.offset - first.offset) % row_bytes != 0 ||
            (last.offset - first.offset) / row_bytes != config.layer_rows[index] - 1) {
            throw std::invalid_argument("Engram rows: inconsistent stored row extents");
        }
        auto source = std::find_if(sources_.begin(), sources_.end(), [&](const Source& candidate) {
            return candidate.external_file == first.file;
        });
        if (source == sources_.end()) {
            sources_.push_back(
                {first.file, ReadOnlyFile(storage.file_path(first.file), FileMapping::Whole), 0});
            source        = sources_.end() - 1;
            source->bytes = source->file.mapped_bytes().size();
            if (source->file.current_bytes() != source->bytes) {
                throw std::runtime_error("Engram rows: source file size changed while mapping");
            }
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
    const auto row_bytes = row_bytes_;
    const auto table     = std::find_if(tables_.begin(), tables_.end(),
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
    if (workspace.owner_ != owner_) {
        if (workspace.owner_) {
            for (auto& cached : workspace.hot_rows_) { cached.valid = false; }
        }
        workspace.owner_ = owner_;
    }
    auto& offsets = workspace.offsets_;
    offsets.clear();
    const auto mapped = source.file.mapped_bytes();
    for (std::size_t index = 0; index < rows.size(); ++index) {
        Workspace::HotRow* selected = nullptr;
        std::span<Workspace::HotRow> candidates;
        bool hit = false;
        if (!workspace.hot_rows_.empty()) {
            auto hash = rows[index] ^ (std::uint64_t(layer) * 0x9e3779b97f4a7c15ULL);
            hash ^= hash >> 30;
            hash *= 0xbf58476d1ce4e5b9ULL;
            hash ^= hash >> 27;
            const auto sets = workspace.hot_rows_.size() / workspace.cache_ways_;
            candidates = std::span(workspace.hot_rows_)
                             .subspan((hash % sets) * workspace.cache_ways_, workspace.cache_ways_);
            selected   = &candidates.front();
            for (auto& candidate : candidates) {
                if (candidate.valid && candidate.row == rows[index] && candidate.layer == layer) {
                    selected = &candidate;
                    hit      = true;
                    break;
                }
                if (!candidate.valid || (selected->valid && candidate.age > selected->age)) {
                    selected = &candidate;
                }
            }
        }
        auto* destination = output.data() + index * row_bytes;
        if (hit) {
            std::memcpy(destination, selected->bytes.data(), row_bytes);
            ++workspace.counters_.cache_hits;
        } else {
            const auto address = table->offset + rows[index] * row_bytes;
            if (address > mapped.size() || row_bytes > mapped.size() - address) {
                throw std::runtime_error("Engram rows: mapped extent ended inside a requested row");
            }
            std::memcpy(destination, mapped.data() + address, row_bytes);
            offsets.push_back(address / block_bytes);
            offsets.push_back((address + row_bytes - 1) / block_bytes);
            ++workspace.counters_.cache_misses;
            workspace.counters_.bytes += row_bytes;
            if (selected) {
                if (selected->valid) { ++workspace.counters_.evictions; }
                std::memcpy(selected->bytes.data(), destination, row_bytes);
            }
        }
        if (selected) {
            const auto previous_age = selected->valid ? selected->age : candidates.size();
            for (auto& candidate : candidates) {
                if (&candidate != selected && candidate.valid && candidate.age < previous_age) {
                    ++candidate.age;
                }
            }
            selected->row   = rows[index];
            selected->layer = layer;
            selected->age   = 0;
            selected->valid = true;
        }
    }
    std::sort(offsets.begin(), offsets.end());
    workspace.counters_.blocks +=
        static_cast<std::uint64_t>(std::unique(offsets.begin(), offsets.end()) - offsets.begin());
    workspace.counters_.rows += rows.size();
}

} // namespace infernix::models::deepseek_v41

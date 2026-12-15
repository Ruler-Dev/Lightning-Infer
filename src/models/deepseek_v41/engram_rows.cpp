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
            sources_.push_back({first.file,
                                ReadOnlyFile(storage.file_path(first.file), FileMapping::Whole), 0,
                                storage.file_path(first.file), nullptr});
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
    if (direct_) {
        if (rows.size() > workspace.max_rows_) {
            throw std::invalid_argument("Engram rows: invalid request capacity");
        }
        auto gather = begin(layer, rows, output, workspace);
        try {
            finish(gather, workspace);
        } catch (...) {
            discard(gather);
            throw;
        }
        return;
    }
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

// ---- direct mode --------------------------------------------------------------------------

void EngramRows::set_direct(bool enabled, std::uint32_t queue_depth) {
    if (enabled) {
        for (auto& source : sources_) {
            if (!source.direct) {
                source.direct =
                    std::make_unique<EngramDirectReader>(source.path, source.bytes, queue_depth);
            }
        }
    }
    direct_ = enabled;
}

EngramDirectReader::Counters EngramRows::direct_counters() const {
    EngramDirectReader::Counters total;
    for (const auto& source : sources_) {
        if (!source.direct) { continue; }
        const auto part = source.direct->counters();
        total.batches += part.batches;
        total.rows += part.rows;
        total.pages += part.pages;
        total.reads += part.reads;
        total.bytes_read += part.bytes_read;
        total.max_in_flight = std::max(total.max_in_flight, part.max_in_flight);
        total.in_flight_sum += part.in_flight_sum;
        total.batch_seconds += part.batch_seconds;
        total.waits += part.waits;
        total.blocked_waits += part.blocked_waits;
        total.wait_seconds += part.wait_seconds;
        total.issue_seconds += part.issue_seconds;
        total.max_issue_seconds = std::max(total.max_issue_seconds, part.max_issue_seconds);
    }
    return total;
}

const EngramRows::Table& EngramRows::table_of(std::uint32_t layer,
                                              std::span<const std::uint64_t> rows,
                                              std::size_t output_bytes,
                                              const Workspace& workspace, bool bounded) const {
    const auto table = std::find_if(tables_.begin(), tables_.end(),
                                    [&](const Table& value) { return value.layer == layer; });
    if (table == tables_.end() || (bounded && rows.size() > workspace.max_rows_) ||
        rows.size() > std::numeric_limits<std::size_t>::max() / row_bytes_ ||
        output_bytes != rows.size() * row_bytes_) {
        throw std::invalid_argument(
            "Engram rows: unknown layer or invalid request/output capacity");
    }
    for (auto row : rows) {
        if (row >= table->rows) { throw std::out_of_range("Engram rows: row outside its table"); }
    }
    return *table;
}

EngramRows::Workspace::HotRow* EngramRows::lookup_hot(Workspace& workspace, std::uint32_t layer,
                                                      std::uint64_t row,
                                                      std::span<Workspace::HotRow>& set,
                                                      bool& hit) {
    hit = false;
    set = {};
    if (workspace.hot_rows_.empty()) { return nullptr; }
    // Same set function and victim choice as read().
    auto hash = row ^ (std::uint64_t(layer) * 0x9e3779b97f4a7c15ULL);
    hash ^= hash >> 30;
    hash *= 0xbf58476d1ce4e5b9ULL;
    hash ^= hash >> 27;
    const auto sets = workspace.hot_rows_.size() / workspace.cache_ways_;
    set = std::span(workspace.hot_rows_)
              .subspan((hash % sets) * workspace.cache_ways_, workspace.cache_ways_);
    auto* selected = &set.front();
    for (auto& candidate : set) {
        if (candidate.valid && candidate.row == row && candidate.layer == layer) {
            hit = true;
            return &candidate;
        }
        if (!candidate.valid || (selected->valid && candidate.age > selected->age)) {
            selected = &candidate;
        }
    }
    return selected;
}

void EngramRows::touch_hot(std::span<Workspace::HotRow> set, Workspace::HotRow* selected,
                           std::uint32_t layer, std::uint64_t row) {
    const auto previous_age = selected->valid ? selected->age : set.size();
    for (auto& candidate : set) {
        if (&candidate != selected && candidate.valid && candidate.age < previous_age) {
            ++candidate.age;
        }
    }
    selected->row   = row;
    selected->layer = layer;
    selected->age   = 0;
    selected->valid = true;
}

void EngramRows::insert_hot(Workspace& workspace, std::uint32_t layer, std::uint64_t row,
                            const std::byte* bytes, std::size_t row_bytes, bool& hit) {
    std::span<Workspace::HotRow> set;
    auto* selected = lookup_hot(workspace, layer, row, set, hit);
    if (!selected) { return; }
    if (!hit) {
        if (selected->valid) { ++workspace.counters_.evictions; }
        std::memcpy(selected->bytes.data(), bytes, row_bytes);
    }
    touch_hot(set, selected, layer, row);
}

EngramRows::Gather EngramRows::begin(std::uint32_t layer, std::span<const std::uint64_t> rows,
                                     std::span<std::byte> output, Workspace& workspace) const {
    // A gather may hold any number of rows (a prompt pass gathers every column at once).
    const auto& table  = table_of(layer, rows, output.size(), workspace, false);
    const auto& source = sources_[table.source];
    if (!direct_ || !source.direct) {
        throw std::logic_error("Engram rows: begin() requires direct mode");
    }
    if (source.file.current_bytes() != source.bytes) {
        throw std::runtime_error("Engram rows: source file size changed");
    }
    if (workspace.owner_ != owner_) {
        if (workspace.owner_) {
            for (auto& cached : workspace.hot_rows_) { cached.valid = false; }
        }
        workspace.owner_ = owner_;
    }
    const auto row_bytes = row_bytes_;
    Gather gather;
    gather.layer  = layer;
    gather.source = table.source;
    gather.output = output;
    auto& offsets = workspace.offsets_;
    offsets.clear();
    std::vector<std::uint64_t> extents;
    for (std::size_t index = 0; index < rows.size(); ++index) {
        std::span<Workspace::HotRow> set;
        bool hit       = false;
        auto* selected = lookup_hot(workspace, layer, rows[index], set, hit);
        if (hit) {
            std::memcpy(output.data() + index * row_bytes, selected->bytes.data(), row_bytes);
            ++workspace.counters_.cache_hits;
            touch_hot(set, selected, layer, rows[index]);
            continue;
        }
        const auto address = table.offset + rows[index] * row_bytes;
        gather.misses.push_back(static_cast<std::uint32_t>(index));
        gather.miss_rows.push_back(rows[index]);
        extents.push_back(address);
        offsets.push_back(address / block_bytes);
        offsets.push_back((address + row_bytes - 1) / block_bytes);
    }
    std::sort(offsets.begin(), offsets.end());
    gather.blocks = static_cast<std::uint64_t>(std::unique(offsets.begin(), offsets.end()) -
                                               offsets.begin());
    workspace.counters_.rows += rows.size();
    if (!extents.empty()) { gather.ticket = source.direct->submit(extents, row_bytes); }
    gather.active = true;
    return gather;
}

void EngramRows::finish(Gather& gather, Workspace& workspace) const {
    if (!gather.active) { return; }
    gather.active        = false;
    const auto row_bytes = row_bytes_;
    const auto misses    = gather.misses.size();
    ++workspace.counters_.direct_gathers;
    if (misses == 0) { return; }
    auto& buffer = workspace.direct_rows_;
    buffer.resize(misses * row_bytes);
    const auto seconds = sources_[gather.source].direct->wait(gather.ticket, buffer);
    if (seconds > 0) {
        ++workspace.counters_.direct_blocked;
        workspace.counters_.direct_wait_seconds += seconds;
    }
    for (std::size_t miss = 0; miss < misses; ++miss) {
        const auto* bytes = buffer.data() + miss * row_bytes;
        std::memcpy(gather.output.data() + std::size_t(gather.misses[miss]) * row_bytes, bytes,
                    row_bytes);
        bool hit = false;
        insert_hot(workspace, gather.layer, gather.miss_rows[miss], bytes, row_bytes, hit);
    }
    workspace.counters_.cache_misses += misses;
    workspace.counters_.direct_rows += misses;
    workspace.counters_.bytes += misses * row_bytes;
    workspace.counters_.blocks += gather.blocks;
}

void EngramRows::discard(Gather& gather) const noexcept {
    if (!gather.active) { return; }
    gather.active = false;
    if (!gather.misses.empty() && sources_[gather.source].direct) {
        sources_[gather.source].direct->discard(gather.ticket);
    }
}

} // namespace infernix::models::deepseek_v41

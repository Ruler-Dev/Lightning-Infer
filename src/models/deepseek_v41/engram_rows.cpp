#include "models/deepseek_v41/engram_rows.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {
namespace {

constexpr std::size_t block_bytes = 4096;

}

EngramRows::Workspace::Workspace(std::size_t max_rows, std::size_t hot_cache_bytes,
                                 std::size_t row_stride)
    : max_rows_(max_rows), row_stride_(row_stride),
      cache_ways_(std::min<std::size_t>(4, hot_cache_bytes / (sizeof(HotRow) + row_stride))) {
    if (row_stride == 0 || row_stride > max_row_bytes) {
        throw std::invalid_argument("Engram rows: invalid hot-row stride");
    }
    if (max_rows == 0 ||
        max_rows > std::numeric_limits<std::size_t>::max() / (2 * sizeof(std::uint64_t))) {
        throw std::invalid_argument("Engram rows: invalid workspace capacity");
    }
    if (cache_ways_ != 0) {
        hot_rows_.resize(hot_cache_bytes / (sizeof(HotRow) + row_stride) / cache_ways_ *
                         cache_ways_);
        hot_bytes_.resize(hot_rows_.size() * row_stride);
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
    if (!workspace.hot_rows_.empty() && workspace.row_stride_ < row_bytes) {
        throw std::invalid_argument("Engram rows: hot-row stride below the row size");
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
            std::memcpy(destination, workspace.bytes_of(selected), row_bytes);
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
                std::memcpy(workspace.bytes_of(selected), destination, row_bytes);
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
                source.direct->set_speculative_depth(speculative_depth_);
                source.direct->set_hedge_us(hedge_us_);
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
        total.read_seconds += part.read_seconds;
        total.max_issue_seconds = std::max(total.max_issue_seconds, part.max_issue_seconds);
        total.speculative_batches += part.speculative_batches;
        total.speculative_reads += part.speculative_reads;
        total.cancelled_reads += part.cancelled_reads;
        total.max_speculative_in_flight =
            std::max(total.max_speculative_in_flight, part.max_speculative_in_flight);
        total.hedged_reads += part.hedged_reads;
        total.hedge_wins += part.hedge_wins;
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
    if (!workspace.hot_rows_.empty() && workspace.row_stride_ < row_bytes_) {
        throw std::invalid_argument("Engram rows: hot-row stride below the row size");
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
        std::memcpy(workspace.bytes_of(selected), bytes, row_bytes);
    }
    touch_hot(set, selected, layer, row);
}

EngramRows::Gather EngramRows::begin(std::uint32_t layer, std::span<const std::uint64_t> rows,
                                     std::span<std::byte> output, Workspace& workspace,
                                     const Gather* pending) const {
    if (pending && (!pending->active || pending->layer != layer)) { pending = nullptr; }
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
            std::memcpy(output.data() + index * row_bytes, workspace.bytes_of(selected), row_bytes);
            ++workspace.counters_.cache_hits;
            touch_hot(set, selected, layer, rows[index]);
            continue;
        }
        if (pending && std::find(pending->miss_rows.begin(), pending->miss_rows.end(),
                                 rows[index]) != pending->miss_rows.end()) {
            gather.deferred.push_back(static_cast<std::uint32_t>(index));
            gather.deferred_rows.push_back(rows[index]);
            continue;
        }
        const auto address = table.offset + rows[index] * row_bytes;
        gather.misses.push_back(static_cast<std::uint32_t>(index));
        gather.miss_rows.push_back(rows[index]);
        extents.push_back(address);
        offsets.push_back(address / block_bytes);
        offsets.push_back((address + row_bytes - 1) / block_bytes);
    }
    if (!extents.empty()) {
        gather.ticket = source.direct->submit(extents, row_bytes, false, layer);
    }
    // Block accounting only touches workspace scratch. The reader owns its submitted extents.
    std::sort(offsets.begin(), offsets.end());
    gather.blocks = static_cast<std::uint64_t>(std::unique(offsets.begin(), offsets.end()) -
                                               offsets.begin());
    workspace.counters_.rows += rows.size();
    gather.active = true;
    return gather;
}

void EngramRows::finish(Gather& gather, Workspace& workspace) const {
    if (!gather.active) { return; }
    gather.active        = false;
    const auto row_bytes = row_bytes_;
    const auto misses    = gather.misses.size();
    ++workspace.counters_.direct_gathers;
    if (!gather.deferred.empty()) { finish_deferred(gather, workspace); }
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

// Deferred rows (read by a pending prefetch, harvested into the hot cache by now): copied from
// the hot cache; a row it does not hold (prefetch dropped or not harvested, row evicted) is read.
void EngramRows::finish_deferred(Gather& gather, Workspace& workspace) const {
    const auto row_bytes = row_bytes_;
    std::vector<std::uint32_t> missing;
    std::vector<std::uint64_t> extents;
    const auto& table = *std::find_if(tables_.begin(), tables_.end(),
                                      [&](const Table& value) { return value.layer == gather.layer; });
    for (std::size_t index = 0; index < gather.deferred.size(); ++index) {
        std::span<Workspace::HotRow> set;
        bool hit       = false;
        auto* selected = lookup_hot(workspace, gather.layer, gather.deferred_rows[index], set, hit);
        if (hit) {
            std::memcpy(gather.output.data() + std::size_t(gather.deferred[index]) * row_bytes,
                        workspace.bytes_of(selected), row_bytes);
            touch_hot(set, selected, gather.layer, gather.deferred_rows[index]);
        } else {
            missing.push_back(static_cast<std::uint32_t>(index));
            extents.push_back(table.offset + gather.deferred_rows[index] * row_bytes);
        }
    }
    workspace.counters_.cache_misses += gather.deferred.size();
    workspace.counters_.prefetch_used += gather.deferred.size() - missing.size();
    if (!missing.empty()) {
        auto& direct = *sources_[gather.source].direct;
        std::vector<std::byte> bytes(missing.size() * row_bytes);
        const auto seconds = direct.wait(direct.submit(extents, row_bytes, false, gather.layer), bytes);
        workspace.counters_.direct_wait_seconds += seconds;
        workspace.counters_.direct_rows += missing.size();
        for (std::size_t miss = 0; miss < missing.size(); ++miss) {
            const auto index = missing[miss];
            std::memcpy(gather.output.data() + std::size_t(gather.deferred[index]) * row_bytes,
                        bytes.data() + miss * row_bytes, row_bytes);
            bool hit = false;
            insert_hot(workspace, gather.layer, gather.deferred_rows[index],
                       bytes.data() + miss * row_bytes, row_bytes, hit);
        }
    }
    gather.deferred.clear();
    gather.deferred_rows.clear();
}

void EngramRows::promote(const Gather& gather) const {
    if (gather.active && !gather.misses.empty() && sources_[gather.source].direct) {
        sources_[gather.source].direct->promote(gather.ticket);
    }
}

void EngramRows::set_hedge_us(std::uint32_t micros) {
    hedge_us_ = micros;
    for (auto& source : sources_) {
        if (source.direct) { source.direct->set_hedge_us(micros); }
    }
}

void EngramRows::set_speculative_depth(std::uint32_t depth) {
    speculative_depth_ = depth;
    for (auto& source : sources_) {
        if (source.direct) { source.direct->set_speculative_depth(depth); }
    }
}

void EngramRows::discard(Gather& gather) const noexcept {
    if (!gather.active) { return; }
    gather.active = false;
    if (!gather.misses.empty() && sources_[gather.source].direct) {
        sources_[gather.source].direct->discard(gather.ticket);
    }
}

// ---- speculative prefetch ---------------------------------------------------------------------

EngramRows::Gather EngramRows::prefetch(std::uint32_t layer, std::span<const std::uint64_t> rows,
                                        Workspace& workspace, bool speculative) const {
    const auto& table  = table_of(layer, rows, rows.size() * row_bytes_, workspace, false);
    const auto& source = sources_[table.source];
    if (!direct_ || !source.direct) {
        throw std::logic_error("Engram rows: prefetch() requires direct mode");
    }
    if (workspace.owner_ != owner_) {
        if (workspace.owner_) {
            for (auto& cached : workspace.hot_rows_) { cached.valid = false; }
        }
        workspace.owner_ = owner_;
    }
    Gather gather;
    gather.layer  = layer;
    gather.source = table.source;
    std::vector<std::uint64_t> extents;
    for (std::size_t index = 0; index < rows.size(); ++index) {
        std::span<Workspace::HotRow> set;
        bool hit = false;
        (void)lookup_hot(workspace, layer, rows[index], set, hit); // peek: no touch, no counts
        if (hit || std::find(gather.miss_rows.begin(), gather.miss_rows.end(), rows[index]) !=
                       gather.miss_rows.end()) {
            continue;
        }
        gather.misses.push_back(static_cast<std::uint32_t>(gather.misses.size()));
        gather.miss_rows.push_back(rows[index]);
        extents.push_back(table.offset + rows[index] * row_bytes_);
    }
    gather.own.resize(gather.miss_rows.size() * row_bytes_);
    gather.output = gather.own;
    if (!extents.empty()) {
        gather.ticket = source.direct->submit(extents, row_bytes_, speculative, layer);
    }
    workspace.counters_.prefetch_rows += extents.size();
    gather.active = true;
    return gather;
}

bool EngramRows::ready(const Gather& gather) const {
    if (!gather.active || gather.misses.empty()) { return true; }
    return sources_[gather.source].direct->ready(gather.ticket);
}

void EngramRows::harvest(Gather& gather, Workspace& workspace) const {
    if (!gather.active) { return; }
    gather.active = false;
    if (gather.miss_rows.empty()) { return; }
    sources_[gather.source].direct->wait(gather.ticket, gather.own);
    for (std::size_t miss = 0; miss < gather.miss_rows.size(); ++miss) {
        bool hit = false;
        insert_hot(workspace, gather.layer, gather.miss_rows[miss],
                   gather.own.data() + miss * row_bytes_, row_bytes_, hit);
        workspace.counters_.prefetch_inserted += !hit;
    }
}

// ---- hot-cache persistence ----------------------------------------------------------------

namespace {

constexpr std::uint64_t state_magic   = 0x314d415247454e49ULL; // "INEGRAM1" (little endian)
constexpr std::uint32_t state_samples = 64;

std::uint64_t fnv(const std::byte* data, std::size_t bytes) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (std::size_t index = 0; index < bytes; ++index) {
        hash = (hash ^ std::to_integer<unsigned char>(data[index])) * 1099511628211ULL;
    }
    return hash;
}

} // namespace

std::vector<std::uint64_t> EngramRows::identity() const {
    std::vector<std::uint64_t> words{static_cast<std::uint64_t>(format_), row_bytes_,
                                     tables_.size()};
    for (const auto& table : tables_) {
        const auto& source = sources_[table.source];
        const auto mapped  = source.file.mapped_bytes();
        const auto page    = [&](std::uint64_t offset) {
            const auto start = offset / block_bytes * block_bytes;
            const auto bytes = std::min<std::uint64_t>(block_bytes, mapped.size() - start);
            return fnv(mapped.data() + start, bytes);
        };
        words.insert(words.end(),
                     {table.layer, table.offset, table.rows, source.bytes, page(table.offset),
                      page(table.offset + table.rows * row_bytes_ - 1)});
    }
    return words;
}

void EngramRows::save_hot(const std::filesystem::path& path, const Workspace& workspace) const {
    if (workspace.owner_ != owner_ && workspace.owner_) { return; } // rows of another service
    std::vector<const Workspace::HotRow*> entries;
    for (const auto& entry : workspace.hot_rows_) {
        if (entry.valid) { entries.push_back(&entry); }
    }
    // Least recent (oldest age) first so a load restores the recency order.
    std::stable_sort(entries.begin(), entries.end(),
                     [](auto* a, auto* b) { return a->age > b->age; });
    const auto words = identity();
    auto temporary   = path;
    temporary += ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        const auto put = [&](const void* data, std::size_t bytes) {
            out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        };
        const std::uint64_t header[] = {state_magic, words.size(), entries.size()};
        put(header, sizeof(header));
        put(words.data(), words.size() * sizeof(std::uint64_t));
        for (const auto* entry : entries) {
            const std::uint64_t key[] = {entry->layer, entry->row};
            put(key, sizeof(key));
            put(workspace.bytes_of(entry), row_bytes_);
        }
        out.flush();
        if (!out) { throw std::runtime_error("Engram state: cannot write " + temporary.string()); }
    }
    std::filesystem::rename(temporary, path);
}

std::uint64_t EngramRows::load_hot(const std::filesystem::path& path, Workspace& workspace) const {
    std::ifstream in(path, std::ios::binary);
    if (!in) { return 0; }
    const auto get = [&](void* data, std::size_t bytes) {
        in.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
        if (in.gcount() != static_cast<std::streamsize>(bytes)) {
            throw std::runtime_error("Engram state: truncated " + path.string());
        }
    };
    std::uint64_t header[3];
    get(header, sizeof(header));
    const auto words = identity();
    if (header[0] != state_magic || header[1] != words.size()) {
        throw std::runtime_error("Engram state: not a state file of this model: " + path.string());
    }
    std::vector<std::uint64_t> stored(words.size());
    get(stored.data(), stored.size() * sizeof(std::uint64_t));
    if (stored != words) {
        throw std::runtime_error("Engram state: tables differ from this model: " + path.string());
    }
    if (workspace.owner_ != owner_) {
        if (workspace.owner_) {
            for (auto& cached : workspace.hot_rows_) { cached.valid = false; }
        }
        workspace.owner_ = owner_;
    }
    if (!workspace.hot_rows_.empty() && workspace.row_stride_ < row_bytes_) {
        throw std::invalid_argument("Engram rows: hot-row stride below the row size");
    }
    const auto count = header[2];
    std::vector<std::byte> bytes(row_bytes_), check(row_bytes_);
    const auto sample_every = std::max<std::uint64_t>(1, count / state_samples);
    std::uint64_t loaded = 0;
    for (std::uint64_t index = 0; index < count; ++index) {
        std::uint64_t key[2];
        get(key, sizeof(key));
        get(bytes.data(), bytes.size());
        const auto table = std::find_if(tables_.begin(), tables_.end(), [&](const Table& value) {
            return value.layer == key[0];
        });
        if (table == tables_.end() || key[1] >= table->rows) {
            throw std::runtime_error("Engram state: row outside the tables: " + path.string());
        }
        if (index % sample_every == 0) {
            const auto mapped  = sources_[table->source].file.mapped_bytes();
            const auto address = table->offset + key[1] * row_bytes_;
            if (std::memcmp(mapped.data() + address, bytes.data(), row_bytes_) != 0) {
                throw std::runtime_error("Engram state: row bytes differ from the table: " +
                                         path.string());
            }
        }
        bool hit = false;
        insert_hot(workspace, static_cast<std::uint32_t>(key[0]), key[1], bytes.data(),
                   row_bytes_, hit);
        ++loaded;
    }
    workspace.counters_.loaded_rows += loaded;
    return loaded;
}

} // namespace infernix::models::deepseek_v41

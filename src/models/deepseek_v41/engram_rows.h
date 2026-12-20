#pragma once

#include "core/read_only_file.h"
#include "models/deepseek_v41/engram_direct.h"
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
        // `row_stride`: bytes kept per cached row (at least the EngramRows' row_bytes(); the
        // default fits every format). An entry costs row_stride + 16 bytes.
        explicit Workspace(std::size_t max_rows,
                           std::size_t hot_cache_bytes = default_hot_cache_bytes,
                           std::size_t row_stride      = max_row_bytes);

        struct Counters {
            std::uint64_t rows = 0, blocks = 0, bytes = 0;
            std::uint64_t cache_hits = 0, cache_misses = 0, evictions = 0;
            // Direct reads (set_direct): misses read unbuffered, gathers, gathers that had to
            // block in finish() and the seconds blocked there.
            std::uint64_t direct_rows = 0, direct_gathers = 0, direct_blocked = 0;
            double direct_wait_seconds = 0;
            // Speculative prefetches (prefetch/harvest): rows requested (hot-cache misses),
            // rows inserted into the hot cache, prefetches dropped unfinished.
            std::uint64_t prefetch_rows = 0, prefetch_inserted = 0, prefetch_dropped = 0;
            // Deferred rows of begin() served by the pending prefetch (not read twice).
            std::uint64_t prefetch_used = 0;
            // Hot rows loaded from a state file (load_hot).
            std::uint64_t loaded_rows = 0;
        };

        [[nodiscard]] const Counters& counters() const noexcept { return counters_; }

        [[nodiscard]] std::size_t hot_cache_bytes() const noexcept {
            return hot_rows_.size() * (sizeof(HotRow) + row_stride_);
        }
        [[nodiscard]] std::size_t row_stride() const noexcept { return row_stride_; }

        [[nodiscard]] std::size_t hot_rows_capacity() const noexcept { return hot_rows_.size(); }

    private:
        friend class EngramRows;

        struct HotRow {
            std::uint64_t row   = 0;
            std::uint32_t layer = 0;
            std::uint8_t age    = 0;
            bool valid          = false;
        };

        std::byte* bytes_of(const HotRow* entry) noexcept {
            return hot_bytes_.data() + std::size_t(entry - hot_rows_.data()) * row_stride_;
        }
        const std::byte* bytes_of(const HotRow* entry) const noexcept {
            return hot_bytes_.data() + std::size_t(entry - hot_rows_.data()) * row_stride_;
        }

        std::size_t max_rows_;
        std::size_t row_stride_;
        std::size_t cache_ways_;
        std::vector<HotRow> hot_rows_;
        std::vector<std::byte> hot_bytes_; // row_stride_ bytes per hot_rows_ entry
        std::shared_ptr<const std::byte> owner_;
        std::vector<std::uint64_t> offsets_;
        std::vector<std::byte> direct_rows_;
        Counters counters_;
    };

    // A row read started by begin() in direct mode: hot-cache hits are already in `output`, the
    // misses arrive with finish(). `output` must stay valid until finish() or discard().
    struct Gather {
        bool active          = false;
        std::uint32_t layer  = 0;
        std::size_t source   = 0;
        std::uint64_t ticket = 0, blocks = 0;
        std::vector<std::uint32_t> misses;     // indices into the request
        std::vector<std::uint64_t> miss_rows;  // their table rows
        std::span<std::byte> output;
        std::vector<std::byte> own;            // prefetch(): the rows land here
        // begin() with a pending prefetch: misses that prefetch is already reading (not read
        // again; finish() takes them from the hot cache once the prefetch was harvested).
        std::vector<std::uint32_t> deferred;
        std::vector<std::uint64_t> deferred_rows;
    };

    EngramRows(const GgufStorage& storage, const EngramHash& config);

    // Bytes of one stored row and its original block format, the same for every table.
    [[nodiscard]] std::size_t row_bytes() const noexcept { return row_bytes_; }
    [[nodiscard]] QType format() const noexcept { return format_; }

    // Fills `output` with the stored rows (row_bytes() each, request order). Mapped reads, or
    // unbuffered reads at queue depth when direct mode is on; the bytes are the same.
    void read(std::uint32_t layer, std::span<const std::uint64_t> rows, std::span<std::byte> output,
              Workspace& workspace) const;

    // Direct mode (INFERNIX_DEEPSEEK_ENGRAM_DIRECT): misses of the hot cache are read with
    // unbuffered reads of exactly their 4 KiB pages, `queue_depth` in flight, on an I/O thread
    // per source file (created on first enable, kept when disabled again).
    void set_direct(bool enabled, std::uint32_t queue_depth = EngramDirectReader::default_queue_depth);
    [[nodiscard]] bool direct() const noexcept { return direct_; }
    // Sum over the source files' readers (zero before the first enable).
    [[nodiscard]] EngramDirectReader::Counters direct_counters() const;

    // Direct mode only: starts reading the rows (hot-cache hits are copied at once) and returns
    // without waiting; finish() waits for the misses and fills them in. The same rows, bytes and
    // hot-cache contents as read(). discard() drops an unfinished gather.
    // `pending`: an active prefetch() of the same layer whose rows are not read again; harvest()
    // it before finish(), or finish() reads the rows it cannot find in the hot cache.
    [[nodiscard]] Gather begin(std::uint32_t layer, std::span<const std::uint64_t> rows,
                               std::span<std::byte> output, Workspace& workspace,
                               const Gather* pending = nullptr) const;
    void finish(Gather& gather, Workspace& workspace) const;
    void discard(Gather& gather) const noexcept;

    // Direct mode only: speculative read of the rows that miss the hot cache (no hit/miss
    // accounting, no LRU update); harvest() puts them into the hot cache. A later read/begin of
    // those rows then hits. ready(): every read of the gather completed (harvest won't block).
    // `speculative`: the reads are speculative priority (EngramDirectReader); false reads them as
    // demand reads.
    [[nodiscard]] Gather prefetch(std::uint32_t layer, std::span<const std::uint64_t> rows,
                                  Workspace& workspace, bool speculative = true) const;
    [[nodiscard]] bool ready(const Gather& gather) const;
    void harvest(Gather& gather, Workspace& workspace) const;
    // A prefetch whose candidate came true: its reads become demand reads.
    void promote(const Gather& gather) const;
    // Speculative (prefetch) reads in flight per source file (EngramDirectReader); applied to the
    // readers now and to readers created later.
    void set_speculative_depth(std::uint32_t depth);
    // Hedged demand reads (EngramDirectReader::set_hedge_us), now and for readers created later.
    void set_hedge_us(std::uint32_t micros);

    // Hot-cache persistence (INFERNIX_DEEPSEEK_ENGRAM_STATE_FILE). save_hot writes every valid hot
    // row with an identity of the tables (format, row bytes, per table: layer, offset, rows,
    // source size, fingerprints of the table's first and last 4 KiB). load_hot inserts the rows
    // of a matching file (least recent first) after checking up to 64 of them against the
    // table; returns the rows loaded, 0 for a missing file; throws for a mismatching one.
    void save_hot(const std::filesystem::path& path, const Workspace& workspace) const;
    std::uint64_t load_hot(const std::filesystem::path& path, Workspace& workspace) const;

private:
    struct Source {
        std::size_t external_file;
        ReadOnlyFile file;
        std::uint64_t bytes;
        std::filesystem::path path;
        std::unique_ptr<EngramDirectReader> direct;
    };

    struct Table {
        std::uint32_t layer;
        std::size_t source;
        std::uint64_t offset, rows;
    };

    const Table& table_of(std::uint32_t layer, std::span<const std::uint64_t> rows,
                          std::size_t output_bytes, const Workspace& workspace,
                          bool bounded) const;
    // Hot-cache set of (layer, row): returns the matching entry (hit) or the replacement victim,
    // nullptr when the cache is empty.
    static Workspace::HotRow* lookup_hot(Workspace& workspace, std::uint32_t layer,
                                         std::uint64_t row, std::span<Workspace::HotRow>& set,
                                         bool& hit);
    static void touch_hot(std::span<Workspace::HotRow> set, Workspace::HotRow* selected,
                          std::uint32_t layer, std::uint64_t row);
    std::vector<std::uint64_t> identity() const;
    void finish_deferred(Gather& gather, Workspace& workspace) const;
    static void insert_hot(Workspace& workspace, std::uint32_t layer, std::uint64_t row,
                           const std::byte* bytes, std::size_t row_bytes, bool& hit);

    std::size_t row_bytes_ = 0;
    QType format_          = QType::GGUF_IQ4_NL;
    std::vector<Source> sources_;
    std::vector<Table> tables_;
    bool direct_ = false;
    std::uint32_t speculative_depth_ = 4;
    std::uint32_t hedge_us_          = 0;
    std::shared_ptr<const std::byte> owner_ = std::make_shared<const std::byte>();
};

} // namespace infernix::models::deepseek_v41

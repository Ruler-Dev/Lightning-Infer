#pragma once

// Direct (unbuffered) Engram row reads (INFERNIX_DEEPSEEK_ENGRAM_DIRECT=1).
//
// The Engram tables (IQ4_NL, ~110 GB) are far larger than free RAM, so reading rows through the
// file mapping turns every missed row into a serial page fault on the segment thread (QD1, plus
// whatever the memory manager clusters around it). This reader fetches exactly the 4 KiB pages of
// the requested rows with unbuffered reads, all issued at once up to `queue_depth` in flight, on
// its own I/O thread, so a token's ~48 rows cost about one device round trip instead of ~48, and
// the reads overlap the layers that run before the rows are needed.
//
// A batch (submit) is a list of row extents; its pages are sorted, deduplicated and coalesced
// into reads of at most `max_read_pages` adjacent pages. Each completed read copies its rows into
// the batch's own row buffer, so a batch never writes caller memory after wait() or discard().
// wait(ticket, output) copies the rows (in request order) into `output`. The bytes are the file's
// bytes: identical to reading the same extents through the mapping.
//
// Priorities: a batch is demand (the step's own rows) or speculative (rows of a candidate next
// token). Queued demand reads are always issued before queued speculative ones, and at most
// speculative_depth() speculative reads are in flight, so the device queue a demand read lands
// behind holds at most that many speculative reads. promote() turns a speculative batch into a
// demand batch (its candidate came true); discard() of a speculative batch drops its queued reads
// and cancels its reads in flight (CancelIoEx; a read the device already serves still finishes).
//
// Thread safety: submit / wait / discard / promote / counters may be called from any thread.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace infernix::models::deepseek_v41 {

class EngramDirectReader {
public:
    static constexpr std::size_t page_bytes     = 4096;
    static constexpr std::size_t max_read_pages = 16;
    static constexpr std::uint32_t default_queue_depth = 64;

    struct Counters {
        std::uint64_t batches = 0, rows = 0, pages = 0, reads = 0, bytes_read = 0;
        std::uint64_t max_in_flight = 0;    // largest number of reads in flight observed
        std::uint64_t in_flight_sum = 0;    // reads in flight right after each issue (mean QD)
        double batch_seconds = 0;           // submit -> last read of the batch completed, summed
        std::uint64_t waits = 0, blocked_waits = 0;
        double wait_seconds = 0;            // time callers spent blocked in wait()
        // Seconds the I/O thread spent inside ReadFile (issue); close to batch_seconds means the
        // system completed the "asynchronous" reads synchronously (no device queue depth).
        double issue_seconds = 0, max_issue_seconds = 0;
        // Speculative batches / reads issued / reads cancelled in flight (discard), and the
        // largest number of speculative reads in flight.
        std::uint64_t speculative_batches = 0, speculative_reads = 0, cancelled_reads = 0;
        std::uint64_t max_speculative_in_flight = 0;
    };

    // `file_bytes`: size of the file (extents must lie inside it).
    EngramDirectReader(const std::filesystem::path& path, std::uint64_t file_bytes,
                       std::uint32_t queue_depth = default_queue_depth);
    ~EngramDirectReader(); // cancels outstanding reads and waits for those in flight

    EngramDirectReader(const EngramDirectReader&)            = delete;
    EngramDirectReader& operator=(const EngramDirectReader&) = delete;

    // Starts reading `row_bytes` bytes at each offset; returns a ticket for wait/discard. An empty
    // request is valid (its wait returns at once).
    std::uint64_t submit(std::span<const std::uint64_t> offsets, std::size_t row_bytes,
                         bool speculative = false);

    // A speculative batch becomes a demand batch (no-op for demand or unknown tickets).
    void promote(std::uint64_t ticket);

    // Cap of speculative reads in flight (default 4; 0 issues none until promoted).
    void set_speculative_depth(std::uint32_t depth);
    [[nodiscard]] std::uint32_t speculative_depth() const;

    // Blocks until every read of the batch completed, copies offsets.size() * row_bytes bytes into
    // `output` (request order) and forgets the ticket; rethrows a read failure. Returns the
    // seconds spent blocked.
    double wait(std::uint64_t ticket, std::span<std::byte> output);

    // True once every read of the batch completed (wait() returns without blocking).
    [[nodiscard]] bool ready(std::uint64_t ticket) const;

    // Forgets a ticket whose rows are no longer needed (reads in flight finish into its buffer).
    void discard(std::uint64_t ticket) noexcept;

    [[nodiscard]] Counters counters() const;
    [[nodiscard]] std::uint32_t queue_depth() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::deepseek_v41

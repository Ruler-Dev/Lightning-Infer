#include "models/deepseek_v41/engram_direct.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <unistd.h>
#endif

namespace infernix::models::deepseek_v41 {
namespace {

using Clock = std::chrono::steady_clock;

struct Op {
    std::uint64_t first_page = 0;
    std::uint32_t pages = 0, begin = 0, end = 0; // rows order[begin, end)
};

// Process-wide read trace (EngramDirectReader::trace_open).
struct Trace {
    std::atomic<bool> on{false};
    std::mutex mutex;
    std::condition_variable wake;
    std::string pending;
    std::FILE* file = nullptr;
    std::thread writer;
    bool stop = false;
    Clock::time_point origin;
    std::atomic<std::uint64_t> position{0};
    std::atomic<bool> prefill{false};

    void open(const std::filesystem::path& path) {
        std::lock_guard lock(mutex);
        if (file) { return; }
#ifdef _WIN32
        file = ::_wfopen(path.c_str(), L"wb");
#else
        file = std::fopen(path.c_str(), "wb");
#endif
        if (!file) { throw std::runtime_error("Engram trace: cannot open " + path.string()); }
        pending = "position,layer,kind,shard,offset,bytes,rows,submit_us,issue_us,complete_us,"
                  "latency_us,queue_us,hedge,ok\n";
        origin  = Clock::now();
        writer  = std::thread([this] { loop(); });
        on.store(true, std::memory_order_release);
    }
    double micros(Clock::time_point at) const {
        return std::chrono::duration<double, std::micro>(at - origin).count();
    }
    void add(const char* text, std::size_t size) {
        std::lock_guard lock(mutex);
        pending.append(text, size);
        if (pending.size() > (1U << 20)) { wake.notify_one(); }
    }
    void loop() {
        std::unique_lock lock(mutex);
        for (;;) {
            wake.wait_for(lock, std::chrono::seconds(2),
                          [&] { return stop || pending.size() > (1U << 20); });
            std::string out;
            out.swap(pending);
            const bool last = stop;
            lock.unlock();
            if (!out.empty()) {
                std::fwrite(out.data(), 1, out.size(), file);
                std::fflush(file);
            }
            lock.lock();
            if (last && pending.empty()) { return; }
        }
    }
    void close() noexcept {
        {
            std::lock_guard lock(mutex);
            if (!file || stop) { return; }
            stop = true;
            on.store(false, std::memory_order_release);
        }
        wake.notify_one();
        if (writer.joinable()) { writer.join(); }
        std::lock_guard lock(mutex);
        std::fclose(file);
        file = nullptr;
        stop = false;
        pending.clear();
    }
    ~Trace() { close(); }
};

Trace& trace() {
    static Trace instance;
    return instance;
}

struct Batch {
    std::size_t row_bytes = 0;
    std::vector<std::uint64_t> offsets;
    std::vector<std::uint32_t> order; // row indices sorted by offset
    std::vector<Op> ops;
    std::vector<std::byte> rows;
    std::size_t next_op = 0, remaining = 0;
    bool done = false, discarded = false, speculative = false;
    std::string error;
    Clock::time_point submitted;
    // trace tags
    std::uint32_t layer   = ~0U;
    std::uint64_t position = 0;
    char kind             = 'd'; // d demand, s speculative, p prefill
    bool promoted         = false;
};

} // namespace

struct EngramDirectReader::Impl {
    std::filesystem::path path;
    std::string shard; // file name (trace)
    std::uint64_t file_bytes = 0;
    std::uint32_t depth      = 0;

    std::mutex mutex;
    std::condition_variable done;
    std::deque<std::shared_ptr<Batch>> queue;       // demand batches with reads to issue
    std::deque<std::shared_ptr<Batch>> spec_queue;  // speculative batches with reads to issue
    std::uint32_t spec_depth   = 4;
    std::size_t spec_in_flight = 0;
    std::unordered_map<std::uint64_t, std::shared_ptr<Batch>> tickets;
    std::uint64_t next_ticket = 1;
    Counters counters;
    bool stopping = false;

    struct Slot {
        std::byte* buffer = nullptr;
        std::shared_ptr<Batch> batch;
        std::uint32_t op      = 0;
        bool speculative      = false; // issued as a speculative read
        bool cancel_requested = false;
        Clock::time_point issued;
        std::int32_t twin = -1; // hedging: the other read of the same op, in flight
        bool hedge        = false; // this read is the duplicate
        bool orphan       = false; // its twin delivered: completion only frees the slot
    };
    std::uint32_t hedge_us = 0;
    std::vector<Slot> slots;
    std::vector<std::uint32_t> free_slots;
    std::byte* pool = nullptr;
    std::thread thread;

#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE port = nullptr;
    std::vector<OVERLAPPED> overlapped; // one per slot
#else
    int file = -1;
#endif

    Impl(const std::filesystem::path& source, std::uint64_t bytes, std::uint32_t queue_depth)
        : path(source), shard(source.filename().string()), file_bytes(bytes),
          depth(std::clamp<std::uint32_t>(queue_depth, 1, 1024)) {
        const auto pool_bytes = std::size_t(depth) * max_read_pages * page_bytes;
#ifdef _WIN32
        file = ::CreateFileW(path.c_str(), GENERIC_READ,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                             OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
                             nullptr);
        if (file == INVALID_HANDLE_VALUE) {
            throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                                    "Engram direct: CreateFileW " + path.string());
        }
        port = ::CreateIoCompletionPort(file, nullptr, 1, 1);
        if (port == nullptr) {
            const auto error = ::GetLastError();
            ::CloseHandle(file);
            throw std::system_error(static_cast<int>(error), std::system_category(),
                                    "Engram direct: CreateIoCompletionPort");
        }
        pool = static_cast<std::byte*>(
            ::VirtualAlloc(nullptr, pool_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        if (pool == nullptr) {
            ::CloseHandle(port);
            ::CloseHandle(file);
            throw std::bad_alloc();
        }
#else
        file = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (file < 0) {
            throw std::system_error(errno, std::generic_category(),
                                    "Engram direct: open " + path.string());
        }
        pool = static_cast<std::byte*>(::operator new(pool_bytes, std::align_val_t(page_bytes)));
#endif
        slots.resize(depth);
#ifdef _WIN32
        overlapped.resize(depth);
#endif
        for (std::uint32_t index = 0; index < depth; ++index) {
            slots[index].buffer = pool + std::size_t(index) * max_read_pages * page_bytes;
            free_slots.push_back(depth - 1 - index);
        }
        thread = std::thread([this] { run(); });
    }

    ~Impl() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        wake();
        if (thread.joinable()) { thread.join(); }
#ifdef _WIN32
        ::VirtualFree(pool, 0, MEM_RELEASE);
        ::CloseHandle(port);
        ::CloseHandle(file);
#else
        ::operator delete(pool, std::align_val_t(page_bytes));
        ::close(file);
#endif
    }

    void wake() {
#ifdef _WIN32
        ::PostQueuedCompletionStatus(port, 0, 2, nullptr);
#else
        done.notify_all();
#endif
    }

    // Copies the rows of a completed read into its batch and retires the slot.
    // `failure`: system error code of a failed read (0: the read succeeded).
    void complete(std::uint32_t index, bool ok, std::size_t bytes, unsigned long failure) {
        auto& slot = slots[index];
        const auto finished = Clock::now();
        const bool traced   = trace().on.load(std::memory_order_relaxed);
        std::int32_t cancel_twin = -1;
        const char* hedge_tag = slot.hedge ? "dup" : "0";
        {
            std::lock_guard lock(mutex);
            if (slot.orphan || (!ok && slot.twin >= 0)) {
                // The twin delivered already, or this read failed while its twin may succeed.
                if (slot.twin >= 0) { slots[slot.twin].twin = -1; }
                if (traced) { trace_read(slot, finished, "lost", ok); }
                slot.batch.reset();
                slot.twin = -1;
                slot.hedge = slot.orphan = false;
                free_slots.push_back(index);
                return;
            }
            if (slot.twin >= 0) {
                auto& twin  = slots[slot.twin];
                twin.orphan = true;
                twin.twin   = -1;
                cancel_twin = slot.twin;
                slot.twin   = -1;
                counters.hedge_wins += slot.hedge;
            }
        }
#ifdef _WIN32
        if (cancel_twin >= 0) { ::CancelIoEx(file, &overlapped[cancel_twin]); }
#endif
        if (traced) { trace_read(slot, finished, hedge_tag, ok); }
        slot.hedge = false;
        auto batch        = std::move(slot.batch);
        const auto& op    = batch->ops[slot.op];
        std::string error =
            ok ? std::string() : "Engram direct: read failed (" + std::to_string(failure) + ")";
        if (ok) {
            const auto base = op.first_page * page_bytes;
            for (auto k = op.begin; k < op.end; ++k) {
                const auto row   = batch->order[k];
                const auto start = batch->offsets[row] - base;
                if (start + batch->row_bytes > bytes) {
                    error = "Engram direct: short read";
                    break;
                }
                std::memcpy(batch->rows.data() + std::size_t(row) * batch->row_bytes,
                            slot.buffer + start, batch->row_bytes);
            }
        }
        std::lock_guard lock(mutex);
        counters.read_seconds += std::chrono::duration<double>(finished - slot.issued).count();
        if (slot.speculative) { --spec_in_flight; }
        slot.speculative      = false;
        slot.cancel_requested = false;
        if (!error.empty() && batch->error.empty()) { batch->error = error; }
        if (--batch->remaining == 0) {
            batch->done = true;
            counters.batch_seconds +=
                std::chrono::duration<double>(Clock::now() - batch->submitted).count();
            done.notify_all();
        }
        free_slots.push_back(index);
    }

    void trace_read(const Slot& slot, Clock::time_point finished, const char* hedge,
                    bool ok) const {
        auto& sink     = trace();
        const auto& op = slot.batch->ops[slot.op];
        const auto& b  = *slot.batch;
        char line[320];
        const double submit = sink.micros(b.submitted), issue = sink.micros(slot.issued),
                     done_at = sink.micros(finished);
        const int size = std::snprintf(
            line, sizeof(line), "%llu,%d,%s%s,%s,%llu,%u,%u,%.1f,%.1f,%.1f,%.1f,%.1f,%s,%d\n",
            static_cast<unsigned long long>(b.position),
            b.layer == ~0U ? -1 : static_cast<int>(b.layer),
            b.kind == 's' ? "spec" : b.kind == 'p' ? "prefill" : "demand", b.promoted ? "+p" : "",
            shard.c_str(), static_cast<unsigned long long>(op.first_page * page_bytes),
            static_cast<unsigned>(op.pages * page_bytes), static_cast<unsigned>(op.end - op.begin),
            submit, issue, done_at, done_at - issue, issue - submit, hedge, ok ? 1 : 0);
        if (size > 0) { sink.add(line, std::min<std::size_t>(std::size_t(size), sizeof(line) - 1)); }
    }

    // Retires the leading discarded batches of a queue (their unissued reads are skipped).
    static void drop_discarded(std::deque<std::shared_ptr<Batch>>& from) {
        while (!from.empty() && from.front()->discarded) {
            auto& batch = from.front();
            batch->remaining -= batch->ops.size() - batch->next_op;
            batch->next_op = batch->ops.size();
            if (batch->remaining == 0) { batch->done = true; }
            from.pop_front();
        }
    }

    // Pops the next ops to issue (caller holds the lock): demand reads first; speculative reads
    // only when no demand read waits and fewer than spec_depth speculative reads are in flight.
    void take(std::vector<std::uint32_t>& issue, std::size_t in_flight) {
        while (!stopping && !free_slots.empty()) {
            drop_discarded(queue);
            drop_discarded(spec_queue);
            std::deque<std::shared_ptr<Batch>>* from = nullptr;
            if (!queue.empty()) {
                from = &queue;
            } else if (!spec_queue.empty() && spec_in_flight < spec_depth) {
                from = &spec_queue;
            } else {
                break;
            }
            auto batch       = from->front();
            const auto op    = static_cast<std::uint32_t>(batch->next_op++);
            const auto index = free_slots.back();
            free_slots.pop_back();
            auto& slot            = slots[index];
            slot.batch            = batch;
            slot.op               = op;
            slot.speculative      = from == &spec_queue;
            slot.cancel_requested = false;
            issue.push_back(index);
            if (batch->next_op == batch->ops.size()) { from->pop_front(); }
            if (slot.speculative) {
                ++spec_in_flight;
                ++counters.speculative_reads;
                counters.max_speculative_in_flight =
                    std::max<std::uint64_t>(counters.max_speculative_in_flight, spec_in_flight);
            }
            const auto flying = in_flight + issue.size();
            counters.in_flight_sum += flying;
            counters.max_in_flight = std::max<std::uint64_t>(counters.max_in_flight, flying);
            ++counters.reads;
            counters.bytes_read += std::uint64_t(batch->ops[op].pages) * page_bytes;
        }
    }

#ifdef _WIN32
    bool hedging = false; // a demand read may need a duplicate (I/O thread only)

    // Issues one duplicate for each demand read in flight longer than hedge_us (I/O thread).
    void hedge(std::size_t& in_flight) {
        std::vector<std::uint32_t> twins;
        {
            std::lock_guard lock(mutex);
            hedging = false;
            if (hedge_us == 0) { return; }
            const auto now = Clock::now();
            for (std::uint32_t index = 0; index < slots.size(); ++index) {
                auto& slot = slots[index];
                if (!slot.batch || slot.speculative || slot.hedge || slot.orphan ||
                    slot.twin >= 0 || slot.batch->discarded) {
                    continue;
                }
                hedging = true;
                if (now - slot.issued < std::chrono::microseconds(hedge_us) || free_slots.empty()) {
                    continue;
                }
                const auto dup = free_slots.back();
                free_slots.pop_back();
                auto& copy  = slots[dup];
                copy.batch  = slot.batch;
                copy.op     = slot.op;
                copy.hedge  = true;
                copy.twin   = static_cast<std::int32_t>(index);
                copy.orphan = copy.speculative = copy.cancel_requested = false;
                slot.twin   = static_cast<std::int32_t>(dup);
                ++counters.hedged_reads;
                twins.push_back(dup);
            }
        }
        for (const auto index : twins) {
            auto& slot         = slots[index];
            const auto& op     = slot.batch->ops[slot.op];
            const auto from    = op.first_page * page_bytes;
            auto& request      = overlapped[index];
            request            = OVERLAPPED{};
            request.Offset     = static_cast<DWORD>(from & 0xffffffffULL);
            request.OffsetHigh = static_cast<DWORD>(from >> 32U);
            slot.issued        = Clock::now();
            ++in_flight;
            const bool started =
                ::ReadFile(file, slot.buffer, static_cast<DWORD>(op.pages * page_bytes), nullptr,
                           &request) != FALSE;
            const auto error = started ? 0UL : ::GetLastError();
            if (!started && error != ERROR_IO_PENDING) {
                --in_flight;
                complete(index, false, 0, error);
            }
        }
    }

    void run() {
        // The I/O thread only issues and harvests; it must not wait behind the CPU workers
        // for a core while reads sit completed in the port (timing only).
        ::SetThreadPriority(::GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        std::vector<OVERLAPPED_ENTRY> entries(depth + 4);
        std::vector<std::uint32_t> issue;
        std::size_t in_flight    = 0;
        bool cancelled           = false;
        double issue_seconds     = 0;
        double max_issue_seconds = 0;
        for (;;) {
            issue.clear();
            bool stop = false;
            {
                std::lock_guard lock(mutex);
                take(issue, in_flight);
                stop = stopping;
            }
            for (const auto index : issue) {
                auto& slot      = slots[index];
                const auto& op  = slot.batch->ops[slot.op];
                const auto from = op.first_page * page_bytes;
                auto& request      = overlapped[index];
                request            = OVERLAPPED{};
                request.Offset     = static_cast<DWORD>(from & 0xffffffffULL);
                request.OffsetHigh = static_cast<DWORD>(from >> 32U);
                ++in_flight;
                const auto issued = Clock::now();
                slot.issued       = issued;
                const bool started =
                    ::ReadFile(file, slot.buffer, static_cast<DWORD>(op.pages * page_bytes),
                               nullptr, &request) != FALSE;
                const auto error = started ? 0UL : ::GetLastError();
                issue_seconds += std::chrono::duration<double>(Clock::now() - issued).count();
                max_issue_seconds = std::max(
                    max_issue_seconds,
                    std::chrono::duration<double>(Clock::now() - issued).count());
                if (!started && error != ERROR_IO_PENDING) {
                    --in_flight; // no completion packet is queued for a failed issue
                    complete(index, false, 0, error);
                }
            }
            if (!issue.empty()) {
                std::lock_guard lock(mutex);
                counters.issue_seconds     = issue_seconds;
                counters.max_issue_seconds = max_issue_seconds;
            }
            {
                // Cancel the reads in flight of discarded speculative batches.
                std::vector<std::uint32_t> cancel;
                {
                    std::lock_guard lock(mutex);
                    for (std::uint32_t index = 0; index < slots.size(); ++index) {
                        auto& slot = slots[index];
                        if (slot.batch && slot.batch->discarded && slot.batch->speculative &&
                            !slot.cancel_requested) {
                            slot.cancel_requested = true;
                            cancel.push_back(index);
                        }
                    }
                }
                std::uint64_t aborted = 0;
                for (const auto index : cancel) {
                    aborted += ::CancelIoEx(file, &overlapped[index]) != FALSE;
                }
                if (aborted) {
                    std::lock_guard lock(mutex);
                    counters.cancelled_reads += aborted;
                }
            }
            if (stop) {
                if (in_flight == 0) { return; }
                if (!cancelled) {
                    ::CancelIoEx(file, nullptr);
                    cancelled = true;
                }
            }
            if (!stop) { hedge(in_flight); }
            ULONG count = 0;
            DWORD timeout = INFINITE;
            if (hedging) {
                // poll for overdue demand reads at the hedge granularity (>= 1 ms)
                timeout = std::max<DWORD>(1, static_cast<DWORD>((hedge_us + 999) / 1000));
            }
            if (!::GetQueuedCompletionStatusEx(port, entries.data(),
                                               static_cast<ULONG>(entries.size()), &count, timeout,
                                               FALSE)) {
                continue;
            }
            for (ULONG entry = 0; entry < count; ++entry) {
                auto* request = entries[entry].lpOverlapped;
                if (request == nullptr) { continue; } // wake-up
                const auto index = static_cast<std::uint32_t>(request - overlapped.data());
                DWORD bytes   = 0;
                const bool ok = ::GetOverlappedResult(file, request, &bytes, FALSE) != FALSE;
                const auto error = ok ? 0 : ::GetLastError();
                --in_flight;
                complete(index, ok, bytes, error);
            }
        }
    }
#else
    void run() {
        std::vector<std::uint32_t> issue;
        for (;;) {
            issue.clear();
            {
                std::unique_lock lock(mutex);
                done.wait(lock, [&] {
                    return stopping || !queue.empty() ||
                           (!spec_queue.empty() && spec_in_flight < spec_depth);
                });
                if (stopping) { return; }
                take(issue, 0);
            }
            for (const auto index : issue) {
                auto& slot     = slots[index];
                const auto& op = slot.batch->ops[slot.op];
                slot.issued    = Clock::now();
                const auto got = ::pread(file, slot.buffer, op.pages * page_bytes,
                                         static_cast<off_t>(op.first_page * page_bytes));
                complete(index, got >= 0, got < 0 ? 0 : std::size_t(got),
                         got < 0 ? static_cast<unsigned long>(errno) : 0UL);
            }
        }
    }
#endif
};

EngramDirectReader::EngramDirectReader(const std::filesystem::path& path,
                                       std::uint64_t file_bytes, std::uint32_t queue_depth)
    : impl_(std::make_unique<Impl>(path, file_bytes, queue_depth)) {}

EngramDirectReader::~EngramDirectReader() = default;

std::uint32_t EngramDirectReader::queue_depth() const noexcept { return impl_->depth; }

std::uint64_t EngramDirectReader::submit(std::span<const std::uint64_t> offsets,
                                         std::size_t row_bytes, bool speculative,
                                         std::uint32_t layer) {
    if (row_bytes == 0 || row_bytes > page_bytes ||
        offsets.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("Engram direct: invalid row request");
    }
    auto batch         = std::make_shared<Batch>();
    batch->row_bytes   = row_bytes;
    batch->speculative = speculative;
    batch->layer       = layer;
    {
        auto& sink      = trace();
        batch->position = sink.position.load(std::memory_order_relaxed);
        batch->kind = speculative ? 's' : sink.prefill.load(std::memory_order_relaxed) ? 'p' : 'd';
    }
    batch->offsets.assign(offsets.begin(), offsets.end());
    for (const auto offset : offsets) {
        if (offset > impl_->file_bytes || row_bytes > impl_->file_bytes - offset) {
            throw std::out_of_range("Engram direct: row extent outside the file");
        }
    }
    batch->rows.resize(offsets.size() * row_bytes);
    batch->order.resize(offsets.size());
    std::iota(batch->order.begin(), batch->order.end(), 0U);
    std::sort(batch->order.begin(), batch->order.end(), [&](std::uint32_t a, std::uint32_t b) {
        return batch->offsets[a] < batch->offsets[b];
    });
    std::uint64_t pages = 0;
    for (std::uint32_t k = 0; k < batch->order.size(); ++k) {
        const auto offset = batch->offsets[batch->order[k]];
        const auto first  = offset / page_bytes;
        const auto last   = (offset + row_bytes - 1) / page_bytes;
        if (!batch->ops.empty()) {
            auto& op       = batch->ops.back();
            const auto end = op.first_page + op.pages; // one past the op's last page
            // adjacent or overlapping pages join the previous read, up to max_read_pages
            if (first <= end && std::max(end, last + 1) - op.first_page <= max_read_pages) {
                op.pages = static_cast<std::uint32_t>(std::max(end, last + 1) - op.first_page);
                op.end   = k + 1;
                continue;
            }
        }
        batch->ops.push_back({first, static_cast<std::uint32_t>(last - first + 1), k, k + 1});
    }
    for (const auto& op : batch->ops) { pages += op.pages; }
    batch->remaining = batch->ops.size();
    batch->submitted = Clock::now();
    std::uint64_t ticket = 0;
    {
        std::lock_guard lock(impl_->mutex);
        if (impl_->stopping) { throw std::logic_error("Engram direct: reader is stopping"); }
        ticket = impl_->next_ticket++;
        ++impl_->counters.batches;
        impl_->counters.rows += offsets.size();
        impl_->counters.pages += pages;
        impl_->counters.speculative_batches += speculative;
        if (batch->ops.empty()) {
            batch->done = true;
        } else {
            (speculative ? impl_->spec_queue : impl_->queue).push_back(batch);
        }
        impl_->tickets.emplace(ticket, std::move(batch));
    }
    impl_->wake();
    return ticket;
}

double EngramDirectReader::wait(std::uint64_t ticket, std::span<std::byte> output) {
    std::shared_ptr<Batch> batch;
    const auto started = Clock::now();
    bool blocked       = false;
    {
        std::unique_lock lock(impl_->mutex);
        const auto found = impl_->tickets.find(ticket);
        if (found == impl_->tickets.end()) {
            throw std::invalid_argument("Engram direct: unknown ticket");
        }
        batch   = found->second;
        blocked = !batch->done;
        impl_->done.wait(lock, [&] { return batch->done; });
        impl_->tickets.erase(found);
    }
    const auto seconds = std::chrono::duration<double>(Clock::now() - started).count();
    {
        std::lock_guard lock(impl_->mutex);
        ++impl_->counters.waits;
        impl_->counters.blocked_waits += blocked;
        if (blocked) { impl_->counters.wait_seconds += seconds; }
    }
    if (!batch->error.empty()) { throw std::runtime_error(batch->error); }
    if (output.size() != batch->rows.size()) {
        throw std::invalid_argument("Engram direct: output size differs from the request");
    }
    if (!output.empty()) { std::memcpy(output.data(), batch->rows.data(), output.size()); }
    return blocked ? seconds : 0.0;
}

bool EngramDirectReader::ready(std::uint64_t ticket) const {
    std::lock_guard lock(impl_->mutex);
    const auto found = impl_->tickets.find(ticket);
    return found == impl_->tickets.end() || found->second->done;
}

void EngramDirectReader::discard(std::uint64_t ticket) noexcept {
    {
        std::lock_guard lock(impl_->mutex);
        const auto found = impl_->tickets.find(ticket);
        if (found == impl_->tickets.end()) { return; }
        found->second->discarded = true;
        impl_->tickets.erase(found);
    }
    impl_->wake(); // the I/O thread cancels its speculative reads in flight
}

void EngramDirectReader::promote(std::uint64_t ticket) {
    {
        std::lock_guard lock(impl_->mutex);
        const auto found = impl_->tickets.find(ticket);
        if (found == impl_->tickets.end() || !found->second->speculative) { return; }
        auto batch         = found->second;
        batch->speculative = false;
        batch->promoted    = true;
        auto& spec         = impl_->spec_queue;
        const auto queued  = std::find(spec.begin(), spec.end(), batch);
        if (queued != spec.end()) {
            spec.erase(queued);
            impl_->queue.push_front(batch); // its remaining reads go before other demand reads
        }
    }
    impl_->wake();
}

void EngramDirectReader::set_speculative_depth(std::uint32_t depth) {
    {
        std::lock_guard lock(impl_->mutex);
        impl_->spec_depth = depth;
    }
    impl_->wake();
}

void EngramDirectReader::set_hedge_us(std::uint32_t micros) {
    {
        std::lock_guard lock(impl_->mutex);
        impl_->hedge_us = micros;
    }
    impl_->wake();
}

void EngramDirectReader::trace_open(const std::filesystem::path& path) { trace().open(path); }

void EngramDirectReader::trace_mark(std::uint64_t position, bool prefill) noexcept {
    auto& sink = trace();
    sink.position.store(position, std::memory_order_relaxed);
    sink.prefill.store(prefill, std::memory_order_relaxed);
}

void EngramDirectReader::trace_close() noexcept { trace().close(); }

std::uint32_t EngramDirectReader::speculative_depth() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->spec_depth;
}

EngramDirectReader::Counters EngramDirectReader::counters() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->counters;
}

} // namespace infernix::models::deepseek_v41

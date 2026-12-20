#pragma once

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>

namespace infernix::models::deepseek_v41 {

// One stored matrix of an expert in an original GGUF shard and where it starts in the expert's
// residency frame (ExpertResidency's offsets(): gate at 0, up and down 256-byte aligned).
struct StagedExtent {
    std::size_t file       = 0;
    std::uint64_t offset   = 0;
    std::uint64_t bytes    = 0;
    std::uint64_t position = 0;
};

// Source-miss staging for decode (INFERNIX_DEEPSEEK_MISS_PREFETCH). An expert that no tier holds
// is otherwise read from the original GGUF on the compute thread, one matrix after another, when
// its route is loaded. The stager instead reads every such expert of a layer at once, as soon as
// the layer's routing is known (and a predicted next layer's, issued as lookahead), into a fixed
// pool of host slots: each expert's three matrices are split into pieces of at most
// `piece_bytes` and issued as unbuffered overlapped reads through one DirectReadQueue with up to
// `depth` pieces in flight across experts (demand before lookahead). A worker thread issues and
// completes the reads; the compute thread keeps running the resident routes meanwhile.
//
// take() is the only consumer: the residency's source reader calls it with the frame it was going
// to fill. It waits for the expert's pieces and writes exactly what the source reader writes
// (zero frame, gate/up/down at their positions), so staging never changes a byte the model reads.
// An expert that is not staged, whose reads failed, or whose extents differ makes take() return
// staged=false and the caller reads the source itself (a wasted read costs only bandwidth).
//
// Memory: slots() * slot stride of 4 KiB-aligned host memory, committed (touched) at
// construction, never grown. Thread-safe: issue/take/retire may run on different threads.
class ExpertMissStager {
public:
    using PathOf = std::function<std::filesystem::path(std::size_t)>;

    struct Options {
        std::uint64_t budget_bytes = 256ULL << 20; // slot pool (rounded down to whole slots)
        std::uint64_t slot_bytes   = 0;            // largest expert frame to stage
        std::uint32_t depth        = 8;            // pieces in flight (queue depth)
        std::uint64_t piece_bytes  = 4ULL << 20;   // largest single read (multiple of 4 KiB)
    };

    enum class Issue : std::uint8_t {
        issued,      // reads started into a free slot
        present,     // already staged (in flight or landed); a demand issue marks it demanded
        no_slot,     // every slot holds an expert still in flight or unconsumed: not staged
        unstageable, // larger than a slot, empty, or not addressable by aligned reads
    };

    struct Take {
        bool staged    = false; // target was written from the stage
        bool lookahead = false; // the entry was issued as a lookahead prediction
        bool waited    = false; // the entry was still in flight when take() was called
        bool failed    = false; // the entry's reads failed (the caller reads the source)
        std::uint64_t read_bytes = 0; // device bytes the stage read for it
        double wait_seconds = 0;      // blocked on its reads
        double copy_seconds = 0;      // frame assembly memcpy
    };

    struct Retired {
        std::uint64_t entries = 0, bytes = 0;                     // unconsumed, forgotten
        std::uint64_t lookahead_entries = 0, lookahead_bytes = 0; // the lookahead share
    };

    struct Stats {
        std::uint64_t issued = 0, lookahead_issued = 0, present = 0, no_slot = 0;
        std::uint64_t unstageable = 0, completed = 0, failed = 0, taken = 0, pieces = 0;
        std::uint64_t read_bytes = 0;
    };

    ExpertMissStager(PathOf path_of, Options options);
    ~ExpertMissStager();
    ExpertMissStager(const ExpertMissStager&)            = delete;
    ExpertMissStager& operator=(const ExpertMissStager&) = delete;

    [[nodiscard]] std::size_t slots() const noexcept { return slot_count_; }
    [[nodiscard]] std::uint64_t slot_stride() const noexcept { return stride_; }
    [[nodiscard]] std::uint64_t memory_bytes() const noexcept { return slot_count_ * stride_; }

    // Starts reading the expert `key` (any caller-unique id) of `layer` into a free slot. `owner`
    // scopes retire(); a lookahead entry that a demand issue finds is counted as demanded.
    Issue issue(const void* owner, std::uint64_t key, std::uint32_t layer,
                const std::array<StagedExtent, 3>& extents, std::uint64_t frame_bytes,
                bool lookahead);
    // Consumes a staged `key` into `target` (its frame; size must equal the issued frame_bytes).
    Take take(std::uint64_t key, std::span<std::byte> target);
    // Whether `key` is staged and its reads are still in flight.
    [[nodiscard]] bool pending(std::uint64_t key) const;
    [[nodiscard]] bool contains(std::uint64_t key) const;
    // Blocks until some key of `keys` is not in flight (landed, failed or not staged) and returns
    // its index (the first such in list order). Empty `keys`: returns 0 at once.
    std::size_t wait_any(std::span<const std::uint64_t> keys);
    // Forgets every entry of `owner` whose layer `keep` rejects (all of them when keep is empty).
    // Landed ones free their slot now, in-flight ones when their reads complete; an entry being
    // consumed by take() is left alone. Unconsumed entries are returned as waste.
    Retired retire(const void* owner, const std::function<bool(std::uint32_t)>& keep = {});
    [[nodiscard]] Stats stats() const;

private:
    enum class State : std::uint8_t { free, flight, landed, failed, consuming };
    struct Region {
        std::uint64_t aligned_offset = 0, aligned_bytes = 0, slot_offset = 0;
    };
    struct Slot {
        State state = State::free;
        const void* owner = nullptr;
        std::uint64_t key = 0, frame_bytes = 0, read_bytes = 0;
        std::uint32_t layer = 0, remaining = 0;
        bool lookahead = false, demanded = false, orphan = false, failure = false;
        std::array<StagedExtent, 3> extents{};
        std::array<Region, 3> regions{};
    };
    struct Request {
        std::size_t slot = 0;
        std::size_t file = 0;
        std::uint64_t offset = 0, bytes = 0, slot_offset = 0;
        bool lookahead = false;
    };

    std::byte* slot_bytes(std::size_t slot) const noexcept {
        return memory_ + slot * static_cast<std::size_t>(stride_);
    }
    void release(std::size_t slot);
    void run();

    PathOf path_of_;
    Options options_;
    std::uint64_t stride_      = 0;
    std::size_t slot_count_    = 0;
    std::byte* memory_         = nullptr;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<Slot> slots_;
    std::unordered_map<std::uint64_t, std::size_t> index_;
    std::vector<Request> inbox_;
    std::uint64_t outstanding_ = 0; // pieces submitted to the worker, not yet completed
    bool stopping_             = false;
    Stats stats_;
    std::thread worker_;
};

} // namespace infernix::models::deepseek_v41

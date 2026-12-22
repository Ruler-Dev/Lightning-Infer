#include "models/deepseek_v41/expert_residency.h"

#include "core/host_memory.h"
#include "core/device_guard.h"
#include "core/read_only_file.h"
#include "core/weight_view.h"
#include "models/deepseek_v41/cpu/canonical_expert.h"
#include "models/deepseek_v41/expert_prefetch.h"
#include "models/deepseek_v41/expert_host_block.h"
#include "models/deepseek_v41/expert_miss_stager.h"
#include "models/deepseek_v41/promotion_budget.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {
namespace {
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point since) {
    return std::chrono::duration<double>(Clock::now() - since).count();
}

std::uint64_t align(std::uint64_t bytes) { return (bytes + 255) / 256 * 256; }

std::array<std::uint64_t, 4> offsets(const StoredExpert& record) {
    return {0, align(record.gate.bytes), align(record.gate.bytes) + align(record.up.bytes),
            align(record.gate.bytes) + align(record.up.bytes) + align(record.down.bytes)};
}

// The prompt-phase flag shared by the residencies over one GGUF storage (one Program's segments).
std::shared_ptr<std::atomic<bool>> shared_prompt_flag(const GgufStorage* storage) {
    static std::mutex mutex;
    static std::map<const GgufStorage*, std::weak_ptr<std::atomic<bool>>> flags;
    std::lock_guard lock(mutex);
    auto& slot = flags[storage];
    auto flag  = slot.lock();
    if (!flag) {
        flag = std::make_shared<std::atomic<bool>>(false);
        slot = flag;
    }
    return flag;
}

// The source-miss stager shared by the residencies over one GGUF storage (one Program's
// segments, which read the same shards from the same drive): one slot pool and one queue depth.
// Created by the first residency with miss_prefetch, before it plans its RAM tiers, and sized to
// leave the RAM reserve (plus two landing frames) free; null when not even one slot fits.
std::shared_ptr<ExpertMissStager> shared_stager(const GgufStorage& storage,
                                                const ExpertCacheOptions& options,
                                                std::uint64_t largest) {
    static std::mutex mutex;
    static std::map<const GgufStorage*, std::weak_ptr<ExpertMissStager>> stagers;
    std::lock_guard lock(mutex);
    auto& slot = stagers[&storage];
    if (auto existing = slot.lock()) { return existing; }
    ExpertMissStager::Options stager_options;
    stager_options.slot_bytes  = largest;
    stager_options.depth       = options.miss_prefetch_depth;
    stager_options.piece_bytes = options.miss_prefetch_piece_bytes;
    const auto available       = available_host_memory_bytes();
    const auto keep            = options.host_reserve_bytes + 2 * largest;
    stager_options.budget_bytes =
        std::min(options.miss_prefetch_bytes, available > keep ? available - keep : 0);
    auto created = std::make_shared<ExpertMissStager>(
        [&storage](std::size_t file) { return storage.file_path(file); }, stager_options);
    std::fprintf(stderr,
                 "deepseek_miss_prefetch slots=%zu slot_bytes=%llu pool_bytes=%llu depth=%u "
                 "piece_bytes=%llu requested_bytes=%llu free_host=%llu\n",
                 created->slots(), static_cast<unsigned long long>(created->slot_stride()),
                 static_cast<unsigned long long>(created->memory_bytes()),
                 static_cast<unsigned>(stager_options.depth),
                 static_cast<unsigned long long>(stager_options.piece_bytes),
                 static_cast<unsigned long long>(options.miss_prefetch_bytes),
                 static_cast<unsigned long long>(available_host_memory_bytes()));
    if (!created->slots()) { return nullptr; }
    slot = created;
    return created;
}

std::uint64_t stage_key(std::uint32_t layer, std::uint32_t expert) {
    return (std::uint64_t(layer) << 32) | expert;
}

// The copy stream and events of background promotions; destroyed (after its copies completed)
// before the VRAM and RAM frames it copies between.
struct BackgroundEngine {
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr, compute = nullptr;
    bool pending = false;

    BackgroundEngine() {
        int least = 0, greatest = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        try {
            CUDA_CHECK(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, least));
            CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&compute, cudaEventDisableTiming));
        } catch (...) {
            release();
            throw;
        }
    }

    ~BackgroundEngine() { release(); }

    BackgroundEngine(const BackgroundEngine&)            = delete;
    BackgroundEngine& operator=(const BackgroundEngine&) = delete;

    void release() noexcept {
        if (stream) { (void)cudaStreamSynchronize(stream); }
        if (done) { (void)cudaEventDestroy(done); }
        if (compute) { (void)cudaEventDestroy(compute); }
        if (stream) { (void)cudaStreamDestroy(stream); }
        stream  = nullptr;
        done    = nullptr;
        compute = nullptr;
    }

    bool finished() {
        if (!pending) { return true; }
        const auto status = cudaEventQuery(done);
        if (status == cudaErrorNotReady) {
            (void)cudaGetLastError();
            return false;
        }
        CUDA_CHECK(status);
        pending = false;
        return true;
    }

    void wait() {
        if (!pending) { return; }
        CUDA_CHECK(cudaEventSynchronize(done));
        pending = false;
    }
};
} // namespace

namespace {
std::atomic<int> g_route_phase{0};
}

struct ExpertResidency::Impl {
    const GgufStorage& storage;
    DeviceContext& device;
    std::uint32_t begin, end, experts;
    // route_counts(): [0] prefill routes of even per-layer calls, [1] decode, [2] prefill routes
    // of odd calls (a prefill touches each layer once per column in column order, so the halves
    // are alternate prompt tokens); prefill_calls counts the prefill touches of each layer.
    std::array<std::vector<std::atomic<std::uint32_t>>, 3> phase_counts;
    std::vector<std::atomic<std::uint32_t>> prefill_calls;
    std::vector<std::uint64_t> sizes;
    std::vector<ExpertHostBlock> host;
    DeviceBuffer resident, staging;
    std::unique_ptr<PinnedHostBuffer> landing;
    std::unique_ptr<ExpertClassCache> gpu_cache;
    std::optional<ExpertClassCache::Lease> active;
    // kv_tail_experts (null when off), and the replica returned by the last load().
    std::unique_ptr<ExpertTailTier> tails;
    std::optional<std::uint32_t> active_tail;
    std::map<std::size_t, ReadOnlyFile> files;
    std::vector<std::byte> ring;
    ExpertCacheStats counters;
    const ExpertCacheOptions options;
    ExpertPromotionBudget promotion_budget;
    std::unique_ptr<ExpertPrefetch> host_cache;
    ExpertResidency::HostReader host_reader;
    ExpertResidency::PeerServices peers;
    // freeze_prompt: one flag shared by every residency over the same GGUF storage (the segments
    // of one Program), set by cancel_prefetch()/set_prompt_phase(true) of any of them and cleared
    // by begin_round() of any of them. A layer-walk prefill runs the first segment's MoE on the
    // worker's residency before the worker prepares its own prompt, so a per-residency flag would
    // leave the worker unfrozen exactly where it would move the first segment's experts.
    std::shared_ptr<std::atomic<bool>> prompt_flag;

    bool prompt_phase() const noexcept { return options.freeze_prompt && prompt_flag->load(); }
    // The keys of the latest touch() (one layer's routed group in decode), kept out of victim
    // plans so a promotion never evicts an expert that a later route of the same layer reads.
    std::vector<std::uint32_t> routed_group;
    // Host memcpy of expert bytes; atomic because the prefetch worker's reader also copies.
    std::atomic<std::uint64_t> host_copy_bytes{0}, host_copy_count{0}, host_copy_nanoseconds{0};

    void count_host_copy(std::uint64_t bytes, double seconds) noexcept {
        host_copy_bytes += bytes;
        ++host_copy_count;
        host_copy_nanoseconds += static_cast<std::uint64_t>(std::max(0.0, seconds) * 1e9);
    }
    // Source-miss staging (miss_prefetch); counters guarded by miss_mutex because the source
    // reader also runs on the RAM prefetch worker.
    std::shared_ptr<ExpertMissStager> stager;
    std::function<bool(std::uint32_t, std::uint32_t)> stage_skip;
    mutable std::mutex miss_mutex;
    ExpertCacheStats miss;

    void note_take(const ExpertMissStager::Take& taken) {
        std::lock_guard lock(miss_mutex);
        if (taken.waited) {
            ++miss.miss_staged_waits;
            miss.miss_wait_seconds += taken.wait_seconds;
        }
        if (taken.failed) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true)) {
                std::fprintf(stderr, "deepseek_miss_prefetch warning: a staged read failed; the "
                                     "expert was read from the source instead\n");
            }
        }
        if (!taken.staged) { return; }
        ++miss.miss_staged_used;
        miss.lookahead_hits += taken.lookahead;
        miss.staged_copy_seconds += taken.copy_seconds;
    }

    void note_retired(const ExpertMissStager::Retired& retired) {
        std::lock_guard lock(miss_mutex);
        miss.miss_wasted_bytes += retired.bytes;
        miss.lookahead_wasted_bytes += retired.lookahead_bytes;
    }

    void retire_stages(const std::function<bool(std::uint32_t)>& keep = {}) {
        if (stager) { note_retired(stager->retire(this, keep)); }
    }

    // Background promotions (declared last: destroyed first, after their copies completed).
    std::unique_ptr<BackgroundEngine> engine;
    std::unique_ptr<ExpertBackgroundMover> mover;
    double cpu_seconds_estimate = 0; // CPU expert runs measured by on_host
    double link_estimate        = 0; // bytes per second of synchronous expert uploads

    void observe_link(std::uint64_t bytes, double seconds) noexcept {
        if (bytes < (1ULL << 20) || !(seconds > 0)) { return; }
        const double rate = static_cast<double>(bytes) / seconds;
        link_estimate     = link_estimate > 0 ? 0.8 * link_estimate + 0.2 * rate : rate;
    }

    void observe_cpu(double seconds) noexcept {
        if (!(seconds > 0)) { return; }
        cpu_seconds_estimate =
            cpu_seconds_estimate > 0 ? 0.8 * cpu_seconds_estimate + 0.2 * seconds : seconds;
    }

    double link_rate() const noexcept {
        if (options.background_link_bytes_per_second > 0) {
            return options.background_link_bytes_per_second;
        }
        return link_estimate > 0 ? link_estimate : 3e9;
    }

    // Commits finished background moves and, given link time `seconds` of an idle window ahead,
    // issues the next copies. No-op without background promotions or during a prompt.
    void background_step(double seconds) {
        if (!mover || prompt_phase()) { return; }
        if (!(seconds > 0) && !mover->busy()) { return; }
        const DeviceGuard restore(device.device);
        const auto before    = mover->stats().chunks;
        const auto allowance = seconds > 0 ? static_cast<std::uint64_t>(link_rate() * seconds) : 0;
        mover->step(allowance, routed_group);
        if (mover->stats().chunks != before) {
            // Submit now: WDDM may otherwise hold the copies in its command buffer.
            const auto status = cudaStreamQuery(engine->stream);
            if (status == cudaErrorNotReady) {
                (void)cudaGetLastError();
            } else {
                CUDA_CHECK(status);
            }
        }
    }

    void background_finish() {
        if (!mover) { return; }
        const DeviceGuard restore(device.device);
        mover->finish();
    }

    void create_tails() {
        if (!options.kv_tail_experts) { return; }
        if (options.background_promotions) {
            // A background move up retires the RAM copy, which a replica keeps leased.
            throw std::invalid_argument(
                "DeepSeek residency: KV tail experts exclude background promotions");
        }
        ExpertTailTier::Io io;
        io.fence = [this] {
            const DeviceGuard restore(device.device);
            device.bind_to_current_thread();
            device.synchronize();
            release_active_tail();
        };
        io.release_ram = [this](const ExpertTailTier::Lease& ram) { host_cache->release(ram); };
        tails          = std::make_unique<ExpertTailTier>(sizes.size(), std::move(io));
    }

    void release_active_tail() {
        if (!active_tail) { return; }
        tails->release(*active_tail);
        active_tail.reset();
    }

    // The context length decides whether a replica's expert runs on the GPU or on the CPU.
    static void require_tail_exactness() {
        if (cpu::canonical_cpu_default_kernel() == cpu::CanonicalCpuKernel::ggml) {
            throw std::invalid_argument(
                "DeepSeek residency: KV tail experts need a CPU kernel equal to the GPU's "
                "(CPU_GGML=0)");
        }
    }

    // Ends the replica of a key whose RAM copy is about to be discarded or exchanged.
    void drop_tail(std::uint32_t selected) {
        if (tails) { (void)tails->drop(selected); }
    }

    void create_background() {
        if (!options.background_promotions) { return; }
        if (!options.exclusive_tiers || !options.background_chunk_bytes ||
            !std::isfinite(options.background_link_seconds) ||
            options.background_link_seconds < 0 ||
            !std::isfinite(options.background_cpu_fraction) ||
            options.background_cpu_fraction < 0 || options.background_cpu_fraction > 1 ||
            !std::isfinite(options.background_link_bytes_per_second) ||
            options.background_link_bytes_per_second < 0 ||
            !std::isfinite(options.background_margin) || options.background_margin < 1) {
            throw std::invalid_argument(
                "DeepSeek residency: background promotions need exclusive tiers and valid pacing");
        }
        engine = std::make_unique<BackgroundEngine>();
        ExpertBackgroundIo io;
        io.copy = [this](bool up, const ExpertClassCache::Lease& vram, std::span<std::byte> ram,
                         std::uint64_t offset, std::uint64_t bytes) {
            auto* device_bytes = static_cast<std::byte*>(resident.p) + vram.offset + offset;
            auto* host_bytes   = ram.data() + offset;
            CUDA_CHECK(cudaMemcpyAsync(up ? static_cast<void*>(device_bytes) : host_bytes,
                                       up ? static_cast<const void*>(host_bytes) : device_bytes,
                                       static_cast<std::size_t>(bytes),
                                       up ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost,
                                       engine->stream));
            CUDA_CHECK(cudaEventRecord(engine->done, engine->stream));
            engine->pending = true;
        };
        io.done  = [this] { return engine->finished(); };
        io.wait  = [this] { engine->wait(); };
        io.fence = [this] {
            CUDA_CHECK(cudaEventRecord(engine->compute, device.stream));
            CUDA_CHECK(cudaStreamWaitEvent(engine->stream, engine->compute, 0));
        };
        io.async_ram = [this](const ExpertClassCache::Lease& frame) {
            return frame.region < host.size() && host[frame.region].pinned();
        };
        ExpertBackgroundMover::Options mover_options;
        mover_options.chunk_bytes     = options.background_chunk_bytes;
        mover_options.margin          = options.background_margin;
        mover_options.min_count       = options.background_min_count;
        mover_options.bytes_per_round = options.background_bytes_per_round;
        mover = std::make_unique<ExpertBackgroundMover>(*gpu_cache, *host_cache, mover_options,
                                                        std::move(io));
    }

    Impl(const GgufStorage& source, std::uint32_t first, std::uint32_t last,
         std::uint32_t expert_count, DeviceContext& execution_device,
         const ExpertCacheOptions& options)
        : storage(source), device(execution_device), begin(first), end(last), experts(expert_count),
          options(options),
          promotion_budget(options.promotion_bytes_per_round, options.promotion_seconds_per_round,
                           options.promotion_count_per_round),
          prompt_flag(shared_prompt_flag(&source)) {
        if (begin >= end || !experts ||
            std::uint64_t(end - begin) * experts > std::numeric_limits<std::uint32_t>::max() ||
            options.host_reserve_bytes < (4ULL << 30) ||
            options.host_reserve_bytes > (64ULL << 30) ||
            !std::isfinite(options.promotion_seconds_per_round) ||
            options.promotion_seconds_per_round < 0 || !std::isfinite(options.promotion_margin) ||
            options.promotion_margin < 1 ||
            (options.prefetch &&
             (!options.prefetch_queue_capacity || options.prefetch_queue_capacity > 1024))) {
            throw std::invalid_argument("DeepSeek residency: invalid segment or RAM reserve");
        }
        device.bind_to_current_thread();
        std::uint64_t largest = 0, useful_bytes = 0;
        for (auto layer = begin; layer < end; ++layer) {
            const auto bytes = offsets(storage.expert(layer, 0))[3];
            sizes.insert(sizes.end(), experts, bytes);
            largest = std::max(largest, bytes);
            useful_bytes += bytes * experts;
        }
        if (largest > std::numeric_limits<std::size_t>::max() ||
            options.device_bytes > std::numeric_limits<std::size_t>::max()) {
            throw std::invalid_argument("DeepSeek residency: capacity overflows address space");
        }
        // One direct read per stored matrix chunk of up to 8 MiB: QD1 throughput on the QLC drive
        // rises from ~0.2 GB/s at 256 KiB to ~1.3-1.7 GB/s at 4-13 MiB (ssdbench, 2026-12-15).
        constexpr std::uint64_t read_chunk_pages = 2048;
        constexpr std::uint64_t scratch_bytes = (read_chunk_pages + 1) * 4096;
        if (largest > std::numeric_limits<std::size_t>::max() - scratch_bytes) {
            throw std::invalid_argument("DeepSeek residency: staging overflows address space");
        }
        const auto host_staging = largest + scratch_bytes;
        if ((options.device_bytes && options.device_bytes < largest) ||
            (options.host_bytes && options.host_bytes < host_staging &&
             !options.host_planned_auto)) {
            throw std::invalid_argument(
                "DeepSeek residency: expert budget must cover landing frame");
        }
        if (options.host_auto && options.host_bytes) {
            throw std::invalid_argument(
                "DeepSeek residency: choose automatic or explicit host budget");
        }
        std::vector<std::uint64_t> device_regions;
        if (options.device_bytes) {
            device_regions.push_back((options.device_bytes - largest) / 256 * 256);
        }
        if (!device_regions.empty() && device_regions[0] == 0) { device_regions.clear(); }
        gpu_cache            = std::make_unique<ExpertClassCache>(sizes, device_regions);
        resident             = DeviceBuffer(static_cast<std::size_t>(gpu_cache->capacity_bytes()));
        staging              = DeviceBuffer(static_cast<std::size_t>(largest));
        if (options.miss_prefetch) { stager = shared_stager(storage, options, largest); }
        const auto available = available_host_memory_bytes();
        if (available < options.host_reserve_bytes ||
            host_staging > available - options.host_reserve_bytes) {
            throw std::runtime_error("DeepSeek residency: staging consumes RAM reserve");
        }
        const bool automatic_host = options.host_auto || options.host_planned_auto;
        const auto allocation_slack =
            automatic_host
                ? std::min<std::uint64_t>(128ULL << 20,
                                          available - options.host_reserve_bytes - host_staging)
                : 0;
        auto regions = plan_expert_host_blocks(
            available - host_staging - allocation_slack, options.host_reserve_bytes,
            options.host_bytes ? options.host_bytes - host_staging : 0,
            options.host_auto || options.host_planned_auto,
            options.host_planned_auto
                ? std::min(useful_bytes, options.host_bytes > host_staging
                                             ? options.host_bytes - host_staging
                                             : 0)
                : useful_bytes);
        ring.resize(static_cast<std::size_t>(scratch_bytes));
        landing = std::make_unique<PinnedHostBuffer>(static_cast<std::size_t>(largest));
        for (auto bytes : regions) {
            const auto available = available_host_memory_bytes();
            if (automatic_host) {
                const auto usable = available > options.host_reserve_bytes + allocation_slack
                                        ? available - options.host_reserve_bytes - allocation_slack
                                        : 0;
                bytes             = std::min(bytes, usable) / 256 * 256;
                if (!bytes) { break; }
            }
            if (available < options.host_reserve_bytes ||
                bytes > available - options.host_reserve_bytes) {
                throw std::runtime_error("DeepSeek residency: RAM changed during pinned planning");
            }
            host.emplace_back(static_cast<std::size_t>(bytes),
                [](std::size_t size) -> void* {
                    void* pointer = nullptr;
                    const auto status = cudaMallocHost(&pointer, size);
                    if (status == cudaErrorMemoryAllocation) {
                        (void)cudaGetLastError();
                        return nullptr;
                    }
                    CUDA_CHECK(status);
                    return pointer;
                }, [](std::byte* pointer) { (void)cudaFreeHost(pointer); },
                options.pin_limit_bytes - counters.host_pinned_bytes);
            const auto& allocated = host.back();
            if (allocated.pinned()) { counters.host_pinned_bytes += bytes; }
            else { counters.host_pageable_bytes += bytes; }
            std::fprintf(stderr, "deepseek_host_block device=%d bytes=%llu pinned=%d free_host=%llu\n",
                         device.device, static_cast<unsigned long long>(bytes), allocated.pinned(),
                         static_cast<unsigned long long>(available_host_memory_bytes()));
        }
        std::vector<std::span<std::byte>> host_regions;
        for (auto& buffer : host) {
            host_regions.emplace_back(static_cast<std::byte*>(buffer.data()), buffer.size());
        }
        host_cache = std::make_unique<ExpertPrefetch>(
            sizes, host_regions,
            [this](std::uint32_t selected, std::span<std::byte> target) {
                const auto copy_started = Clock::now();
                if (host_reader &&
                    host_reader(begin + selected / experts, selected % experts, target)) {
                    count_host_copy(target.size(), elapsed(copy_started));
                    return std::uint64_t(0);
                }
                const auto layer = begin + selected / experts, expert = selected % experts;
                const auto record = storage.expert(layer, expert);
                const auto positions = offsets(record);
                if (positions[3] != target.size()) {
                    throw std::runtime_error("DeepSeek residency: expert class changed");
                }
                if (stager) {
                    // Identical frame bytes from the stage (ExpertMissStager::take).
                    const auto taken = stager->take(stage_key(layer, expert), target);
                    note_take(taken);
                    if (taken.staged) { return taken.read_bytes; }
                }
                const auto read_started = Clock::now();
                std::memset(target.data(), 0, target.size());
                auto bytes = read(record.gate, target.data());
                bytes += read(record.up, target.data() + positions[1]);
                bytes += read(record.down, target.data() + positions[2]);
                if (stager) {
                    std::lock_guard lock(miss_mutex);
                    ++miss.miss_unstaged_reads;
                    miss.miss_read_seconds += elapsed(read_started);
                }
                return bytes;
            },
            options.prefetch ? options.prefetch_queue_capacity : 0);
        counters.host_capacity   = host_cache->stats().capacity_bytes;
        counters.device_capacity = gpu_cache->capacity_bytes();
        counters.landing_bytes   = largest;
        create_tails();
        create_background();
    }

    ~Impl() {
        host_cache.reset();
        if (stager) {
            try {
                (void)stager->retire(this);
            } catch (...) {}
        }
    }

    // Lean decode (ExpertResidency::load(..., true)): set for the duration of one load.
    bool stream_ordered = false;
    // ExpertResidency::load(..., hold_tiers = true): set for the duration of one load; a miss is
    // streamed without any tier move.
    bool hold_tiers = false;

    void settle() {
        if (!stream_ordered || mover) {
            const auto started = Clock::now();
            device.synchronize();
            counters.wait_seconds += elapsed(started);
        }
        if (active) {
            gpu_cache->release(*active);
            active.reset();
        }
        release_active_tail();
    }

    std::uint32_t key(std::uint32_t layer, std::uint32_t expert) const {
        if (layer < begin || layer >= end || expert >= experts) {
            throw std::out_of_range("DeepSeek residency: expert outside segment");
        }
        return (layer - begin) * experts + expert;
    }

    std::uint64_t read(const StoredMatrix& matrix, std::byte* destination) {
        auto found = files.find(matrix.file);
        if (found == files.end()) {
            found = files
                        .emplace(matrix.file,
                                 ReadOnlyFile(storage.file_path(matrix.file), FileMapping::None))
                        .first;
        }
        auto& file        = found->second;
        const auto extent = file.current_bytes();
        if (matrix.offset > extent || matrix.bytes > extent - matrix.offset) {
            throw std::runtime_error("DeepSeek residency: expert outside original GGUF");
        }
        const auto address   = reinterpret_cast<std::uintptr_t>(ring.data());
        auto* aligned        = ring.data() + ((4096 - address % 4096) % 4096);
        std::uint64_t copied = 0, total = 0;
        // Whole 2 MiB pieces inside the file are read with up to four overlapped reads in flight
        // (QD4: ~2.1-2.3 GB/s on this drive versus ~0.3 GB/s serial); the tail uses the serial path.
        constexpr std::uint64_t piece = 2ULL << 20;
        const auto end = matrix.offset + matrix.bytes;
        std::vector<std::uint64_t> pieces;
        auto at = matrix.offset / 4096 * 4096;
        while (at < end && at + piece <= extent) {
            pieces.push_back(at);
            at += piece;
        }
        if (!pieces.empty()) {
            const auto slots = (ring.size() - 4096) / piece;
            file.read_direct_blocks(
                pieces, static_cast<std::size_t>(piece),
                {aligned, static_cast<std::size_t>(slots * piece)},
                [&](std::size_t index, std::span<const std::byte> data) {
                    const auto begin = pieces[index];
                    const auto low = std::max(begin, matrix.offset);
                    const auto high = std::min(begin + piece, end);
                    std::memcpy(destination + (low - matrix.offset), data.data() + (low - begin),
                                static_cast<std::size_t>(high - low));
                });
            total += pieces.size() * piece;
            copied = std::min(at, end) - matrix.offset;
        }
        while (copied < matrix.bytes) {
            const auto at = matrix.offset + copied, block = at / 4096 * 4096;
            const auto skip      = at - block;
            const auto wanted    = std::min(matrix.bytes - copied, (ring.size() - 4096) - skip);
            const auto requested = (skip + wanted + 4095) / 4096 * 4096;
            const auto received =
                file.read_direct(block, {aligned, static_cast<std::size_t>(requested)});
            if (received < skip + wanted) {
                throw std::runtime_error("DeepSeek residency: short original GGUF read");
            }
            std::memcpy(destination + copied, aligned + skip, static_cast<std::size_t>(wanted));
            copied += wanted;
            total += received;
        }
        return total;
    }

    std::array<Weight, 3> weights(const StoredExpert& record, void* base) const {
        const auto positions = offsets(record);
        std::array<Weight, 3> result;
        std::size_t role = 0;
        for (const auto* matrix : {&record.gate, &record.up, &record.down}) {
            const auto geometry =
                weight_geometry(matrix->format, QuantLayout::GgufBlocks, matrix->shape);
            if (geometry.bytes != matrix->bytes) {
                throw std::runtime_error("DeepSeek residency: stored matrix extent mismatch");
            }
            const WeightParent parent{geometry,
                                      static_cast<const std::byte*>(base) + positions[role]};
            result[role++] = native_weight({geometry.shape, {{&parent, 0, geometry.elements}}});
        }
        return result;
    }

    void retire_host_copies(std::uint32_t selected) {
        host_cache->discard_ready(selected);
        if (peers.retire) { peers.retire(begin + selected / experts, selected % experts, false); }
    }

    bool store_anywhere(std::uint32_t selected, const ExpertResidency::HostWriter& writer,
                         std::span<const std::uint32_t> protect = {}, bool may_evict = false) {
        if (host_cache->store(selected, writer, protect, false)) { return true; }
        if (peers.store_host &&
            peers.store_host(begin + selected / experts, selected % experts, writer)) { return true; }
        return may_evict && host_cache->store(selected, writer, protect, true);
    }

    std::optional<std::array<Weight, 3>> load_exclusive(
        std::uint32_t selected, const StoredExpert& record,
        std::span<const std::uint32_t> protect, bool retain_only) {
        const auto bytes = static_cast<std::size_t>(sizes[selected]);
        const auto layer = begin + selected / experts, expert = selected % experts;
        const bool promotion_allowed = promotion_budget.admits(bytes);
        auto destination = promotion_allowed ? gpu_cache->reserve(selected, protect, false)
                                             : std::optional<ExpertClassCache::Lease>{};
        std::optional<ExpertClassCache::Lease> host_lease;
        try {
            auto* landing_bytes = static_cast<std::byte*>(landing->data());
            const bool from_device = !host_cache->contains(selected) && peers.copy_device &&
                                     peers.copy_device(layer, expert, {landing_bytes, bytes});
            if (!from_device) {
                const bool peer_resident = peers.ready && peers.ready(layer, expert);
                host_lease = host_cache->load(selected, protect, !peer_resident && !retain_only);
            }
            if (retain_only && !destination && !host_lease && !from_device) { return {}; }
            ++counters.requests;
            auto* source = host_lease ? host_cache->bytes(*host_lease).data() : landing_bytes;
            if (!host_lease && !from_device) { host_cache->read_into(selected, {source, bytes}); }
            auto* target = destination ? static_cast<std::byte*>(resident.p) + destination->offset
                                       : static_cast<std::byte*>(staging.p);
            const auto started = Clock::now();
            CUDA_CHECK(cudaMemcpyAsync(target, source, bytes, cudaMemcpyHostToDevice, device.stream));
            device.synchronize();
            const auto upload_seconds = elapsed(started);
            counters.upload_seconds += upload_seconds;
            counters.upload_bytes += bytes;
            observe_link(bytes, upload_seconds);
            if (promotion_budget.admits(bytes)) {
                promotion_budget.complete(bytes, upload_seconds);
            } else {
                ++counters.upload_budget_overrides;
            }
            const bool local_backing = host_lease.has_value();
            if (host_lease) {
                if (promotion_allowed && !destination) {
                    const auto copy_started = Clock::now();
                    std::memcpy(landing_bytes, source, bytes);
                    count_host_copy(bytes, elapsed(copy_started));
                }
                host_cache->release(*host_lease);
                host_lease.reset();
            }
            if (promotion_allowed) {
                retire_host_copies(selected);
                if (!destination) {
                    std::vector<std::uint32_t> copied_victims;
                    try {
                        destination = gpu_cache->reserve(selected, protect, true,
                            [&](const ExpertClassCache::Lease& victim) {
                                if (!promotion_budget.admits(victim.bytes)) { return false; }
                                const bool stored = store_anywhere(victim.key,
                                    [&](std::span<std::byte> output) {
                                        const auto demotion_started = Clock::now();
                                        CUDA_CHECK(cudaMemcpyAsync(output.data(),
                                            static_cast<const std::byte*>(resident.p) + victim.offset,
                                            output.size(), cudaMemcpyDeviceToHost, device.stream));
                                        device.synchronize();
                                        const auto seconds = elapsed(demotion_started);
                                        counters.demotion_seconds += seconds;
                                        counters.demotion_bytes += output.size();
                                        ++counters.demotions;
                                        promotion_budget.complete(output.size(), seconds);
                                    });
                                if (stored) { copied_victims.push_back(victim.key); }
                                return stored;
                            });
                    } catch (...) {
                        for (auto victim : copied_victims) { retire_host_copies(victim); }
                        throw;
                    }
                    if (destination) {
                        target = static_cast<std::byte*>(resident.p) + destination->offset;
                        CUDA_CHECK(cudaMemcpyAsync(target, staging.p, bytes,
                                                   cudaMemcpyDeviceToDevice, device.stream));
                        // Stream-ordered before the kernels reading the frame and the next
                        // staging upload; lean decode does not wait for it.
                        if (!stream_ordered) { device.synchronize(); }
                    } else {
                        ++counters.demotion_denials;
                        counters.wasted_writebacks += copied_victims.size();
                        for (auto victim : copied_victims) {
                            counters.wasted_writeback_bytes += sizes[victim];
                            retire_host_copies(victim);
                        }
                        if (!peers.ready || !peers.ready(layer, expert)) {
                            store_anywhere(selected, [&](std::span<std::byte> output) {
                                const auto copy_started = Clock::now();
                                std::memcpy(output.data(), landing_bytes, bytes);
                                count_host_copy(bytes, elapsed(copy_started));
                            }, protect, true);
                        }
                    }
                }
            } else {
                if (gpu_cache->capacity_bytes() >= bytes) { ++counters.promotion_skipped; }
                if (local_backing && peers.retire) { peers.retire(layer, expert, false); }
            }
            if (destination) {
                counters.promotion_bytes += bytes;
                counters.promotion_seconds += upload_seconds;
                ++counters.promotion_count;
                promotion_budget.charge(0, 0, 1);
                gpu_cache->publish(*destination);
                active = destination;
                if (peers.retire) { peers.retire(layer, expert, true); }
            }
            return weights(record, target);
        } catch (...) {
            cudaStreamSynchronize(device.stream);
            if (host_lease) { host_cache->release(*host_lease); }
            if (destination && !active) { gpu_cache->cancel(*destination); }
            throw;
        }
    }

    std::pair<std::uint32_t, std::uint32_t> coordinates(std::uint32_t selected) const {
        return {begin + selected / experts, selected % experts};
    }

    // Transactional same-class exchange (ExpertCacheOptions::transactional_exchange), and the
    // side-effect-free streaming used for every exclusive miss during a frozen prompt.
    std::array<Weight, 3> load_transactional(std::uint32_t selected, const StoredExpert& record,
                                             std::span<const std::uint32_t> protect) {
        const auto bytes          = static_cast<std::size_t>(sizes[selected]);
        const auto [layer, expert] = coordinates(selected);
        std::vector<std::uint32_t> guarded(protect.begin(), protect.end());
        for (auto key : routed_group) {
            if (key != selected && std::find(guarded.begin(), guarded.end(), key) == guarded.end()) {
                guarded.push_back(key);
            }
        }
        const bool may_promote = !prompt_phase() && !hold_tiers && promotion_budget.admits(bytes);
        if (prompt_phase()) {
            ++counters.prompt_frozen;
        } else if (!may_promote) {
            ++counters.promotion_skipped;
        }
        auto* staging_bytes = static_cast<std::byte*>(staging.p);
        auto* vram          = static_cast<std::byte*>(resident.p);
        double copy_seconds = 0;
        std::uint64_t copy_bytes = 0;
        const auto upload = [&](const std::byte* source,
                                const std::optional<ExpertClassCache::Lease>& frame) {
            auto* target          = frame ? vram + frame->offset : staging_bytes;
            const auto started    = Clock::now();
            CUDA_CHECK(cudaMemcpyAsync(target, source, bytes, cudaMemcpyHostToDevice, device.stream));
            device.synchronize();
            const auto seconds = elapsed(started);
            counters.upload_seconds += seconds;
            counters.upload_bytes += bytes;
            observe_link(bytes, seconds);
            if (frame) {
                copy_seconds += seconds;
                copy_bytes += bytes;
            }
        };
        ExpertExchangeIo io;
        io.upload = [&](std::span<const std::byte> source,
                        const std::optional<ExpertClassCache::Lease>& frame) {
            if (source.size() != bytes) {
                throw std::runtime_error("DeepSeek exchange: RAM frame size changed");
            }
            upload(source.data(), frame);
        };
        io.write_back = [&](const ExpertClassCache::Lease& victim, std::span<std::byte> target) {
            if (victim.bytes != target.size()) {
                throw std::runtime_error("DeepSeek exchange: writeback frame size changed");
            }
            const auto started = Clock::now();
            CUDA_CHECK(cudaMemcpyAsync(target.data(), vram + victim.offset, target.size(),
                                       cudaMemcpyDeviceToHost, device.stream));
            device.synchronize();
            const auto seconds = elapsed(started);
            counters.demotion_seconds += seconds;
            counters.demotion_bytes += target.size();
            ++counters.demotions;
            copy_seconds += seconds;
            copy_bytes += target.size();
        };
        io.commit = [&](const ExpertClassCache::Lease& frame) {
            // Stream-ordered: the kernels that read the frame and the next staging upload are
            // enqueued on the same stream after this copy.
            CUDA_CHECK(cudaMemcpyAsync(vram + frame.offset, staging_bytes, bytes,
                                       cudaMemcpyDeviceToDevice, device.stream));
        };
        io.restore = [&](std::span<std::byte> target) {
            CUDA_CHECK(cudaMemcpyAsync(target.data(), staging_bytes, target.size(),
                                       cudaMemcpyDeviceToHost, device.stream));
            device.synchronize();
        };
        ExpertExchangePeers peer_tiers;
        if (peers.execute_host && peers.retire) {
            peer_tiers.read = [&](std::uint32_t key,
                                  const std::function<void(std::span<const std::byte>)>& use) {
                const auto [peer_layer, peer_expert] = coordinates(key);
                return peers.execute_host(peer_layer, peer_expert,
                                          [&](const std::array<Weight, 3>& frame) {
                    // The peer holds its RAM lease during this call; the gate matrix starts
                    // its frame (offsets()[0] == 0), so the upload reads the leased frame
                    // directly (pinned memory is device-accessible under UVA) without a memcpy.
                    use({static_cast<const std::byte*>(frame[0].payload), bytes});
                    counters.peer_host_dma_bytes += bytes;
                });
            };
        }
        if (peers.retire) {
            peer_tiers.retire = [&](std::uint32_t key) {
                const auto [peer_layer, peer_expert] = coordinates(key);
                peers.retire(peer_layer, peer_expert, false);
            };
        }
        if (peers.store_host) {
            peer_tiers.store = [&](std::uint32_t key, const ExpertPrefetch::Writer& writer) {
                const auto [peer_layer, peer_expert] = coordinates(key);
                return peers.store_host(peer_layer, peer_expert, writer);
            };
        }
        ExpertExchangeRequest request;
        request.key     = selected;
        request.protect = guarded;
        request.promote = may_promote;
        request.margin  = options.promotion_margin;
        // With background promotions the exchanges run off the critical path; a demand miss only
        // takes a free VRAM frame (its upload is needed anyway, so the move costs nothing more).
        request.allow_victim = !mover;
        ExpertExchangeResult result;
        try {
            result = exchange_expert(*gpu_cache, *host_cache, peer_tiers, request, io);
        } catch (...) {
            cudaStreamSynchronize(device.stream);
            throw;
        }
        counters.demotion_denials += result.denied;
        counters.exchange_rollbacks += result.rolled_back;
        if (result.outcome == ExpertExchangeResult::Outcome::unavailable) {
            return load_unbacked(selected, record, guarded, may_promote);
        }
        ++counters.requests;
        if (!result.frame) {
            if (mover && !prompt_phase() && !hold_tiers) { mover->note(selected); }
            return weights(record, staging_bytes);
        }
        ++counters.promotion_count;
        if (result.outcome == ExpertExchangeResult::Outcome::moved) {
            ++counters.exchange_moves;
        } else {
            ++counters.exchange_swaps;
        }
        counters.promotion_bytes += bytes;
        counters.promotion_seconds += copy_seconds;
        promotion_budget.charge(copy_bytes, copy_seconds, 1);
        active = result.frame;
        // Exclusive tiers hold one copy per key; drop any stale peer copy as the original path.
        if (peers.retire) { peers.retire(layer, expert, true); }
        return weights(record, vram + result.frame->offset);
    }

    // An exclusive miss held by no RAM tier: a peer's VRAM copy or the original GGUF. It is
    // promoted only into free VRAM (there is no RAM frame to exchange a victim into).
    std::array<Weight, 3> load_unbacked(std::uint32_t selected, const StoredExpert& record,
                                        std::span<const std::uint32_t> protect,
                                        bool may_promote) {
        const auto bytes          = static_cast<std::size_t>(sizes[selected]);
        const auto [layer, expert] = coordinates(selected);
        std::optional<ExpertClassCache::Lease> frame;
        if (may_promote && gpu_cache->fits_free(selected)) {
            frame = gpu_cache->reserve(selected, protect, false);
        }
        try {
            auto* landing_bytes    = static_cast<std::byte*>(landing->data());
            const bool from_device = peers.copy_device &&
                                     peers.copy_device(layer, expert, {landing_bytes, bytes});
            if (!from_device) { host_cache->read_into(selected, {landing_bytes, bytes}); }
            auto* target = frame ? static_cast<std::byte*>(resident.p) + frame->offset
                                 : static_cast<std::byte*>(staging.p);
            const auto started = Clock::now();
            CUDA_CHECK(
                cudaMemcpyAsync(target, landing_bytes, bytes, cudaMemcpyHostToDevice, device.stream));
            device.synchronize();
            const auto seconds = elapsed(started);
            counters.upload_seconds += seconds;
            counters.upload_bytes += bytes;
            observe_link(bytes, seconds);
            ++counters.requests;
            if (!frame) { return weights(record, target); }
            gpu_cache->publish(*frame);
            active = frame;
            ++counters.promotion_count;
            ++counters.exchange_moves;
            counters.promotion_bytes += bytes;
            counters.promotion_seconds += seconds;
            promotion_budget.charge(bytes, seconds, 1);
            if (from_device) {
                if (peers.retire) { peers.retire(layer, expert, true); }
            } else {
                retire_host_copies(selected);
                if (peers.retire) { peers.retire(layer, expert, true); }
            }
            return weights(record, target);
        } catch (...) {
            cudaStreamSynchronize(device.stream);
            if (frame && !active) { gpu_cache->cancel(*frame); }
            throw;
        }
    }

    std::optional<std::array<Weight, 3>> load(std::uint32_t layer, std::uint32_t expert,
                                              std::span<const std::uint32_t> protect = {},
                                              bool retain_only                       = false) {
        const auto selected = key(layer, expert);
        host_cache->check_error();
        const auto record = storage.expert(layer, expert);
        if (offsets(record)[3] != sizes[selected]) {
            throw std::runtime_error("DeepSeek residency: layer class changed within expert bank");
        }
        settle();
        // Commit a finished background move (a cheap event query when one is in flight).
        if (mover && mover->busy() && !prompt_phase()) { mover->step(0, routed_group); }
        if (auto hit = gpu_cache->acquire(selected)) {
            active = *hit;
            ++counters.requests;
            ++counters.device_hits;
            return weights(record, static_cast<std::byte*>(resident.p) + hit->offset);
        }
        if (auto* frame = tails ? tails->acquire(selected) : nullptr) {
            active_tail = selected;
            ++counters.requests;
            ++counters.device_hits;
            return weights(record, frame);
        }
        if (options.exclusive_tiers) {
            if (!retain_only &&
                (options.transactional_exchange || prompt_phase() || mover || hold_tiers)) {
                return load_transactional(selected, record, protect);
            }
            return load_exclusive(selected, record, protect, retain_only);
        }
        const bool promotion_allowed =
            !prompt_phase() && !hold_tiers && promotion_budget.admits(sizes[selected]);
        std::optional<ExpertClassCache::Lease> destination;
        if (promotion_allowed) {
            destination = gpu_cache->reserve(selected, protect);
        } else if (prompt_phase()) {
            ++counters.prompt_frozen;
        } else if (gpu_cache->capacity_bytes() >= sizes[selected]) {
            ++counters.promotion_skipped;
        }
        std::optional<ExpertClassCache::Lease> host_lease;
        try {
            host_lease = host_cache->load(selected, protect);
            if (retain_only && !destination && !host_lease) { return {}; }
            ++counters.requests;
            auto* bytes = host_lease ? host_cache->bytes(*host_lease).data()
                                     : static_cast<std::byte*>(landing->data());
            if (!host_lease) {
                host_cache->read_into(selected, {bytes, static_cast<std::size_t>(sizes[selected])});
            }
            const auto started = Clock::now();
            auto* target = destination ? static_cast<std::byte*>(resident.p) + destination->offset
                                       : static_cast<std::byte*>(staging.p);
            CUDA_CHECK(cudaMemcpyAsync(target, bytes, static_cast<std::size_t>(sizes[selected]),
                                       cudaMemcpyHostToDevice, device.stream));
            device.synchronize();
            const auto upload_seconds = elapsed(started);
            counters.upload_seconds += upload_seconds;
            counters.upload_bytes += sizes[selected];
            if (promotion_budget.admits(sizes[selected])) {
                promotion_budget.complete(sizes[selected], upload_seconds);
            } else {
                ++counters.upload_budget_overrides;
            }
            if (destination) {
                counters.promotion_bytes += sizes[selected];
                counters.promotion_seconds += upload_seconds;
                ++counters.promotion_count;
                promotion_budget.charge(0, 0, 1);
                gpu_cache->publish(*destination);
                active = destination;
            }
            if (host_lease) {
                host_cache->release(*host_lease);
                host_lease.reset();
            }
            return weights(record, target);
        } catch (...) {
            cudaStreamSynchronize(device.stream);
            if (host_lease) { host_cache->release(*host_lease); }
            if (destination && !active) { gpu_cache->cancel(*destination); }
            throw;
        }
    }
};

ExpertResidency::ExpertResidency(const GgufStorage& storage, std::uint32_t begin, std::uint32_t end,
                                 std::uint32_t experts, DeviceContext& device,
                                 const ExpertCacheOptions& options)
    : impl_(std::make_unique<Impl>(storage, begin, end, experts, device, options)) {
    for (auto& counts : impl_->phase_counts) {
        counts = std::vector<std::atomic<std::uint32_t>>(std::size_t(end - begin) * experts);
    }
    impl_->prefill_calls = std::vector<std::atomic<std::uint32_t>>(end - begin);
}

void ExpertResidency::set_route_phase(int phase) noexcept {
    g_route_phase.store(phase ? 1 : 0, std::memory_order_relaxed);
}

std::vector<std::uint32_t> ExpertResidency::route_counts(int phase) const {
    const auto& counts = impl_->phase_counts;
    std::vector<std::uint32_t> result(counts[0].size());
    for (std::size_t key = 0; key < result.size(); ++key) {
        const auto even = counts[0][key].load(std::memory_order_relaxed);
        const auto odd  = counts[2][key].load(std::memory_order_relaxed);
        result[key]     = phase == 1 ? counts[1][key].load(std::memory_order_relaxed)
                          : phase == 2 ? even
                          : phase == 3 ? odd
                                       : even + odd;
    }
    return result;
}

ExpertResidency::~ExpertResidency() {
    if (impl_->mover) {
        try {
            const DeviceGuard restore(impl_->device.device);
            impl_->mover->abort_all();
        } catch (...) {}
        impl_->mover.reset();
    }
    impl_->host_cache.reset();
    impl_->device.bind_to_current_thread_noexcept();
    cudaStreamSynchronize(impl_->device.stream);
    if (impl_->engine) { impl_->engine->release(); }
}

void ExpertResidency::touch(std::uint32_t layer, std::span<const std::int32_t> experts) {
    std::vector<std::uint32_t> keys;
    for (auto expert : experts) {
        if (expert < 0) { throw std::out_of_range("DeepSeek residency: negative route"); }
        keys.push_back(impl_->key(layer, static_cast<std::uint32_t>(expert)));
    }
    impl_->gpu_cache->touch(keys);
    impl_->host_cache->touch(keys);
    std::size_t slot = 1;
    if (g_route_phase.load(std::memory_order_relaxed) == 0) {
        const auto call =
            impl_->prefill_calls[layer - impl_->begin].fetch_add(1, std::memory_order_relaxed);
        slot = (call & 1U) ? 2 : 0;
    }
    auto& phase = impl_->phase_counts[slot];
    for (const auto key : keys) { phase[key].fetch_add(1, std::memory_order_relaxed); }
    impl_->routed_group = std::move(keys);
}

void ExpertResidency::prefetch(std::uint32_t layer, std::span<const std::int32_t> experts) {
    std::vector<std::uint32_t> keys;
    for (auto expert : experts) {
        if (expert < 0) { throw std::out_of_range("DeepSeek residency: negative prediction"); }
        keys.push_back(impl_->key(layer, static_cast<std::uint32_t>(expert)));
    }
    // Program calls this at the start of each layer, before its attention: the link stays idle
    // for a while, so background promotion copies may fill it.
    impl_->background_step(impl_->options.background_link_seconds);
    if (!impl_->options.prefetch) { return; }
    std::vector<std::uint32_t> missing;
    for (auto key : keys) {
        if (auto lease = impl_->gpu_cache->acquire(key)) {
            impl_->gpu_cache->release(*lease);
        } else if (!impl_->options.exclusive_tiers || !impl_->peers.ready ||
                   !impl_->peers.ready(layer, key % impl_->experts)) {
            missing.push_back(key);
        }
    }
    impl_->host_cache->prefetch(missing);
}

void ExpertResidency::set_host_reader(HostReader reader) {
    drain_prefetch();
    impl_->background_finish();
    impl_->host_reader = std::move(reader);
}

void ExpertResidency::set_peer_services(PeerServices services) {
    drain_prefetch();
    impl_->background_finish();
    impl_->peers = std::move(services);
}

bool ExpertResidency::host_resident(std::uint32_t layer, std::uint32_t expert) const {
    return impl_->host_cache->contains(impl_->key(layer, expert));
}

std::optional<std::array<Weight, 3>> ExpertResidency::host_weights_hint(std::uint32_t layer,
                                                                        std::uint32_t expert) const {
    const auto selected = impl_->key(layer, expert);
    const auto lease    = impl_->host_cache->lease_ready(selected);
    if (!lease) { return std::nullopt; }
    const auto result = impl_->weights(impl_->storage.expert(layer, expert),
                                       impl_->host_cache->bytes(*lease).data());
    impl_->host_cache->release(*lease);
    return result;
}

bool ExpertResidency::store_host(std::uint32_t layer, std::uint32_t expert,
                                 const HostWriter& writer) {
    return impl_->host_cache->store(impl_->key(layer, expert), writer);
}

bool ExpertResidency::copy_device_resident(std::uint32_t layer, std::uint32_t expert,
                                           std::span<std::byte> destination) {
    const auto selected = impl_->key(layer, expert);
    if (destination.size() != impl_->sizes[selected]) {
        throw std::invalid_argument("DeepSeek peer device copy: destination size");
    }
    const auto lease = impl_->gpu_cache->acquire(selected);
    const auto* tail = !lease && impl_->tails ? impl_->tails->acquire(selected, false) : nullptr;
    if (!lease && !tail) { return false; }
    const auto release = [&] {
        if (lease) {
            impl_->gpu_cache->release(*lease);
        } else {
            impl_->tails->release(selected);
        }
    };
    try {
        const auto* source =
            lease ? static_cast<const std::byte*>(impl_->resident.p) + lease->offset : tail;
        const DeviceGuard restore(impl_->device.device);
        impl_->device.bind_to_current_thread();
        const auto started = Clock::now();
        CUDA_CHECK(cudaMemcpyAsync(destination.data(), source, destination.size(),
                                   cudaMemcpyDeviceToHost, impl_->device.stream));
        impl_->device.synchronize();
        impl_->counters.peer_device_read_seconds += elapsed(started);
        impl_->counters.peer_device_read_bytes += destination.size();
    } catch (...) {
        release();
        throw;
    }
    release();
    return true;
}

void ExpertResidency::discard_copy(std::uint32_t layer, std::uint32_t expert,
                                    bool include_device) {
    const auto selected = impl_->key(layer, expert);
    if (impl_->mover && impl_->mover->involves(selected)) {
        // A peer took the key: its background move here is cancelled first (no tier change).
        const DeviceGuard restore(impl_->device.device);
        (void)impl_->mover->abort(selected);
    }
    if (include_device) {
        if (const auto lease = impl_->gpu_cache->acquire(selected)) {
            impl_->gpu_cache->release(*lease);
            const DeviceGuard restore(impl_->device.device);
            impl_->device.bind_to_current_thread();
            impl_->settle();
            impl_->gpu_cache->discard_ready(selected);
        }
    }
    impl_->drop_tail(selected);
    impl_->host_cache->discard_ready(selected);
}

bool ExpertResidency::execute_host_resident(std::uint32_t layer, std::uint32_t expert,
                                             const HostExecute& execute) {
    const auto selected = impl_->key(layer, expert);
    const auto lease = impl_->host_cache->acquire_ready(selected);
    if (!lease) { return false; }
    const std::array used{selected};
    try {
        impl_->host_cache->touch(used);
        execute(impl_->weights(impl_->storage.expert(layer, expert),
                              impl_->host_cache->bytes(*lease).data()));
    } catch (...) {
        impl_->host_cache->release(*lease);
        throw;
    }
    impl_->host_cache->release(*lease);
    return true;
}

bool ExpertResidency::copy_host_resident(std::uint32_t layer, std::uint32_t expert,
                                         std::span<std::byte> destination) {
    return impl_->host_cache->copy_resident(impl_->key(layer, expert), destination);
}

void ExpertResidency::cancel_prefetch() {
    impl_->host_cache->cancel();
    impl_->retire_stages();
    // Program cancels prefetches exactly when it prepares a prompt (and on reset and state
    // restore, which a prompt or a decode round always follows); begin_round ends the phase.
    // A background move in flight is completed (or cancelled) first.
    impl_->background_finish();
    if (impl_->options.freeze_prompt) { impl_->prompt_flag->store(true); }
}

void ExpertResidency::set_prompt_phase(bool prompt) {
    if (impl_->options.freeze_prompt) { impl_->prompt_flag->store(prompt); }
}

bool ExpertResidency::prompt_phase() const noexcept { return impl_->prompt_phase(); }

void ExpertResidency::drain_prefetch() { impl_->host_cache->drain(); }

void ExpertResidency::begin_round() {
    impl_->host_cache->check_error();
    impl_->promotion_budget.begin_round();
    if (impl_->options.freeze_prompt) { impl_->prompt_flag->store(false); }
    // No copies are issued here: the segment handoff and the first layer's inputs follow at once.
    if (impl_->mover) { impl_->mover->begin_round(); }
}

void ExpertResidency::reset_stats() {
    impl_->host_cache->reset_stats();
    const auto old                  = impl_->counters;
    impl_->counters                 = {};
    impl_->counters.device_capacity = old.device_capacity;
    impl_->counters.host_capacity   = old.host_capacity;
    impl_->counters.landing_bytes   = old.landing_bytes;
    impl_->counters.host_pinned_bytes = old.host_pinned_bytes;
    impl_->counters.host_pageable_bytes = old.host_pageable_bytes;
    impl_->host_copy_bytes       = 0;
    impl_->host_copy_count       = 0;
    impl_->host_copy_nanoseconds = 0;
    if (impl_->tails) { impl_->tails->reset_stats(); }
    std::lock_guard lock(impl_->miss_mutex);
    impl_->miss = {};
}

std::array<Weight, 3> ExpertResidency::load(std::uint32_t layer, std::uint32_t expert) {
    impl_->device.bind_to_current_thread();
    return *impl_->load(layer, expert);
}

std::array<Weight, 3> ExpertResidency::load(std::uint32_t layer, std::uint32_t expert,
                                            bool stream_ordered) {
    if (!stream_ordered) { return load(layer, expert); }
    impl_->device.bind_to_current_thread();
    struct Ordered {
        Impl& impl;
        explicit Ordered(Impl& target) : impl(target) { impl.stream_ordered = true; }
        ~Ordered() { impl.stream_ordered = false; }
    } ordered{*impl_};
    return *impl_->load(layer, expert);
}

std::array<Weight, 3> ExpertResidency::load(std::uint32_t layer, std::uint32_t expert,
                                            bool stream_ordered, bool hold_tiers) {
    if (!hold_tiers) { return load(layer, expert, stream_ordered); }
    struct Hold {
        Impl& impl;
        explicit Hold(Impl& target) : impl(target) { impl.hold_tiers = true; }
        ~Hold() { impl.hold_tiers = false; }
    } hold{*impl_};
    return load(layer, expert, stream_ordered);
}

bool ExpertResidency::landing_contains(const void* address) const noexcept {
    if (!impl_->landing || !address) { return false; }
    const auto* begin = static_cast<const std::byte*>(impl_->landing->data());
    const auto* at    = static_cast<const std::byte*>(address);
    return at >= begin && at < begin + impl_->landing->size();
}

bool ExpertResidency::device_resident(std::uint32_t layer, std::uint32_t expert) const {
    const auto selected = impl_->key(layer, expert);
    const auto lease    = impl_->gpu_cache->acquire(selected);
    if (!lease) { return impl_->tails && impl_->tails->find(selected); }
    impl_->gpu_cache->release(*lease);
    return true;
}

bool ExpertResidency::promotion_allowed(std::uint32_t layer, std::uint32_t expert) const {
    // Background promotions own every promotion that is not free: a miss is better served by the
    // CPU (or streamed) than by a synchronous promotion on the critical path.
    if (impl_->mover) { return false; }
    return !impl_->prompt_phase() &&
           impl_->promotion_budget.admits(impl_->sizes.at(impl_->key(layer, expert)));
}

void ExpertResidency::on_host(std::uint32_t layer, std::uint32_t expert,
                              const std::function<void(const std::array<Weight, 3>&)>& user_execute) {
    if (!user_execute) { throw std::invalid_argument("DeepSeek CPU miss: missing executor"); }
    const auto selected = impl_->key(layer, expert);
    if (impl_->mover) {
        // The CPU computes this expert next and the link stays idle meanwhile: background
        // promotion copies may fill a share of that time (measured over the previous runs).
        impl_->background_step(impl_->options.background_cpu_fraction *
                               std::min(impl_->cpu_seconds_estimate, 0.005));
    }
    const HostExecute execute = [&](const std::array<Weight, 3>& weights) {
        const auto started = Clock::now();
        user_execute(weights);
        impl_->observe_cpu(elapsed(started));
    };
    struct NoteOnExit {
        Impl& impl;
        std::uint32_t key;
        ~NoteOnExit() {
            if (impl.mover && !impl.prompt_phase() && std::uncaught_exceptions() == 0) {
                try {
                    impl.mover->note(key);
                } catch (...) {} // a candidate is only a hint
            }
        }
    } candidate{*impl_, selected};
    if (impl_->options.exclusive_tiers && !impl_->host_cache->contains(selected) &&
        impl_->peers.execute_host && impl_->peers.execute_host(layer, expert, execute)) {
        ++impl_->counters.requests;
        return;
    }
    if (impl_->options.exclusive_tiers && !impl_->host_cache->contains(selected)) {
        auto destination = std::span<std::byte>(static_cast<std::byte*>(impl_->landing->data()),
                                                static_cast<std::size_t>(impl_->sizes[selected]));
        if (copy_device_resident(layer, expert, destination) ||
            (impl_->peers.copy_device && impl_->peers.copy_device(layer, expert, destination))) {
            ++impl_->counters.requests;
            execute(impl_->weights(impl_->storage.expert(layer, expert), destination.data()));
            return;
        }
    }
    auto lease          = impl_->host_cache->load(selected);
    try {
        ++impl_->counters.requests;
        auto* bytes = lease ? impl_->host_cache->bytes(*lease).data()
                            : static_cast<std::byte*>(impl_->landing->data());
        if (!lease) {
            impl_->host_cache->read_into(selected,
                                         {bytes, static_cast<std::size_t>(impl_->sizes[selected])});
        }
        execute(impl_->weights(impl_->storage.expert(layer, expert), bytes));
    } catch (...) {
        if (lease) { impl_->host_cache->release(*lease); }
        throw;
    }
    if (lease) {
        impl_->host_cache->release(*lease);
        if (impl_->options.exclusive_tiers && impl_->peers.retire) {
            impl_->peers.retire(layer, expert, false);
        }
    }
}

std::uint64_t ExpertResidency::device_capacity_bytes() const {
    return impl_->gpu_cache->capacity_bytes();
}

bool ExpertResidency::swap_into_device(std::uint32_t layer, std::uint32_t expert,
                                       std::uint32_t victim_layer, std::uint32_t victim_expert) {
    auto& state = *impl_;
    state.device.bind_to_current_thread();
    drain_prefetch();
    state.settle();
    state.device.synchronize();
    const auto selected = state.key(layer, expert);
    const auto victim   = state.key(victim_layer, victim_expert);
    const auto bytes    = static_cast<std::size_t>(state.sizes[selected]);
    if (state.sizes[victim] != state.sizes[selected] || !state.gpu_cache->absent(selected) ||
        !state.gpu_cache->idle(victim)) {
        return false;
    }
    state.drop_tail(selected);
    auto* staging_bytes = static_cast<std::byte*>(state.staging.p);
    auto* vram          = static_cast<std::byte*>(state.resident.p);
    ExpertExchangeIo io;
    io.upload = [&](std::span<const std::byte> source,
                    const std::optional<ExpertClassCache::Lease>& frame) {
        if (source.size() != bytes) {
            throw std::runtime_error("DeepSeek replace: RAM frame size changed");
        }
        auto* target = frame ? vram + frame->offset : staging_bytes;
        CUDA_CHECK(cudaMemcpyAsync(target, source.data(), bytes, cudaMemcpyHostToDevice,
                                   state.device.stream));
        state.device.synchronize();
        state.counters.upload_bytes += bytes;
    };
    io.write_back = [&](const ExpertClassCache::Lease& planned, std::span<std::byte> target) {
        if (planned.bytes != target.size()) {
            throw std::runtime_error("DeepSeek replace: writeback frame size changed");
        }
        CUDA_CHECK(cudaMemcpyAsync(target.data(), vram + planned.offset, target.size(),
                                   cudaMemcpyDeviceToHost, state.device.stream));
        state.device.synchronize();
        state.counters.demotion_bytes += target.size();
        ++state.counters.demotions;
    };
    io.commit = [&](const ExpertClassCache::Lease& frame) {
        CUDA_CHECK(cudaMemcpyAsync(vram + frame.offset, staging_bytes, bytes,
                                   cudaMemcpyDeviceToDevice, state.device.stream));
    };
    io.restore = [&](std::span<std::byte> target) {
        CUDA_CHECK(cudaMemcpyAsync(target.data(), staging_bytes, target.size(),
                                   cudaMemcpyDeviceToHost, state.device.stream));
        state.device.synchronize();
    };
    ExpertExchangePeers peer_tiers;
    if (state.peers.execute_host && state.peers.retire) {
        peer_tiers.read = [&](std::uint32_t key,
                              const std::function<void(std::span<const std::byte>)>& use) {
            const auto [peer_layer, peer_expert] = state.coordinates(key);
            return state.peers.execute_host(peer_layer, peer_expert,
                                            [&](const std::array<Weight, 3>& frame) {
                use({static_cast<const std::byte*>(frame[0].payload), bytes});
                state.counters.peer_host_dma_bytes += bytes;
            });
        };
    }
    if (state.peers.retire) {
        peer_tiers.retire = [&](std::uint32_t key) {
            const auto [peer_layer, peer_expert] = state.coordinates(key);
            state.peers.retire(peer_layer, peer_expert, false);
        };
    }
    if (state.peers.store_host) {
        peer_tiers.store = [&](std::uint32_t key, const ExpertPrefetch::Writer& writer) {
            const auto [peer_layer, peer_expert] = state.coordinates(key);
            return state.peers.store_host(peer_layer, peer_expert, writer);
        };
    }
    ExpertExchangeRequest request;
    request.key     = selected;
    request.promote = true;
    request.victim  = victim;
    ExpertExchangeResult result;
    try {
        result = exchange_expert(*state.gpu_cache, *state.host_cache, peer_tiers, request, io);
    } catch (...) {
        cudaStreamSynchronize(state.device.stream);
        throw;
    }
    if (!result.frame) { return false; }
    state.device.synchronize();
    state.gpu_cache->release(*result.frame);
    if (state.peers.retire) { state.peers.retire(layer, expert, true); }
    return true;
}

ExpertClassCache::SavedState ExpertResidency::saved_state() const {
    auto state      = impl_->gpu_cache->saved_state();
    const auto host = impl_->host_cache->saved_state();
    for (auto key : host.ranked) {
        if (std::find(state.ranked.begin(), state.ranked.end(), key) == state.ranked.end()) {
            state.ranked.push_back(key);
        }
    }
    return state;
}

std::uint32_t ExpertResidency::warm_start(const ExpertClassCache::SavedState& state,
                                          std::uint32_t count_cap, std::uint32_t max_keys,
                                          bool seed_counts) {
    impl_->device.bind_to_current_thread();
    drain_prefetch();
    if (impl_->mover) { impl_->mover->abort_all(); }
    if (seed_counts) {
        impl_->gpu_cache->seed_counts(state, count_cap);
        impl_->host_cache->seed_counts(state, count_cap);
    }
    std::uint32_t loaded = 0;
    std::vector<bool> visited(impl_->sizes.size());
    for (auto key : state.ranked) {
        if (loaded >= max_keys) { break; }
        const auto bytes = impl_->sizes.at(key);
        if (visited[key]) { continue; }
        visited[key] = true;
        impl_->settle();
        if (auto existing = impl_->gpu_cache->acquire(key)) {
            impl_->gpu_cache->release(*existing);
            impl_->host_cache->discard_ready(key);
            ++loaded;
            continue;
        }
        if (auto destination = impl_->gpu_cache->reserve(key, {}, false)) {
            bool published = false;
            try {
                impl_->drop_tail(key);
                auto* landing = static_cast<std::byte*>(impl_->landing->data());
                const auto destination_bytes =
                    std::span<std::byte>(landing, static_cast<std::size_t>(bytes));
                if (!impl_->host_cache->copy_resident(key, destination_bytes)) {
                    impl_->host_cache->read_into(key, destination_bytes);
                }
                const auto started = Clock::now();
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::byte*>(impl_->resident.p) + destination->offset, landing,
                    static_cast<std::size_t>(bytes), cudaMemcpyHostToDevice, impl_->device.stream));
                impl_->device.synchronize();
                const auto seconds = elapsed(started);
                impl_->counters.upload_seconds += seconds;
                impl_->counters.upload_bytes += bytes;
                impl_->observe_link(bytes, seconds);
                impl_->gpu_cache->publish(*destination);
                published = true;
                impl_->gpu_cache->release(*destination);
                impl_->host_cache->discard_ready(key);
                if (impl_->options.exclusive_tiers && impl_->peers.retire) {
                    impl_->peers.retire(impl_->begin + key / impl_->experts,
                                        key % impl_->experts, true);
                }
                ++loaded;
            } catch (...) {
                cudaStreamSynchronize(impl_->device.stream);
                if (!published) { impl_->gpu_cache->cancel(*destination); }
                throw;
            }
        } else if (auto host = impl_->host_cache->load(key, {}, false)) {
            impl_->host_cache->release(*host);
            ++loaded;
        } else if (impl_->options.exclusive_tiers && impl_->peers.store_host &&
                   impl_->peers.store_host(impl_->begin + key / impl_->experts,
                       key % impl_->experts, [&](std::span<std::byte> output) {
                           impl_->host_cache->read_into(key, output);
                       })) {
            ++loaded;
        }
    }
    impl_->settle();
    return loaded;
}

bool ExpertResidency::miss_prefetch() const noexcept { return impl_->stager != nullptr; }

void ExpertResidency::stage_misses(std::uint32_t layer, std::span<const std::int32_t> experts,
                                   bool lookahead) {
    auto& state = *impl_;
    if (!state.stager || layer < state.begin || layer >= state.end) { return; }
    if (!lookahead) {
        // Stages of this residency for other layers are stale (the token moved on, or a
        // prediction missed); landed ones free their slot now.
        state.retire_stages([layer](std::uint32_t staged) {
            return staged == layer || staged == layer + 1;
        });
    }
    for (const auto routed : experts) {
        if (routed < 0 || static_cast<std::uint32_t>(routed) >= state.experts) { continue; }
        const auto expert   = static_cast<std::uint32_t>(routed);
        const auto selected = state.key(layer, expert);
        if (const auto lease = state.gpu_cache->acquire(selected)) {
            state.gpu_cache->release(*lease);
            continue;
        }
        if (state.host_cache->contains(selected) ||
            (state.peers.ready && state.peers.ready(layer, expert)) ||
            (state.stage_skip && state.stage_skip(layer, expert))) {
            continue;
        }
        const auto record    = state.storage.expert(layer, expert);
        const auto positions = offsets(record);
        if (positions[3] != state.sizes[selected]) { continue; }
        const std::array<StagedExtent, 3> extents{{
            {record.gate.file, record.gate.offset, record.gate.bytes, positions[0]},
            {record.up.file, record.up.offset, record.up.bytes, positions[1]},
            {record.down.file, record.down.offset, record.down.bytes, positions[2]},
        }};
        const auto issued = state.stager->issue(&state, stage_key(layer, expert), layer, extents,
                                                state.sizes[selected], lookahead);
        std::lock_guard lock(state.miss_mutex);
        if (issued == ExpertMissStager::Issue::issued) {
            ++(lookahead ? state.miss.lookahead_issued : state.miss.miss_staged);
        } else if (issued == ExpertMissStager::Issue::no_slot) {
            ++state.miss.miss_stage_dropped;
        }
    }
}

bool ExpertResidency::stage_pending(std::uint32_t layer, std::uint32_t expert) const {
    return impl_->stager && impl_->stager->pending(stage_key(layer, expert));
}

std::size_t ExpertResidency::wait_staged_any(std::uint32_t layer,
                                             std::span<const std::uint32_t> experts) {
    if (!impl_->stager || experts.empty()) { return 0; }
    std::vector<std::uint64_t> keys;
    keys.reserve(experts.size());
    for (const auto expert : experts) { keys.push_back(stage_key(layer, expert)); }
    const auto started = Clock::now();
    const auto index   = impl_->stager->wait_any(keys);
    std::lock_guard lock(impl_->miss_mutex);
    impl_->miss.miss_wait_seconds += elapsed(started);
    return index;
}

void ExpertResidency::set_stage_skip(std::function<bool(std::uint32_t, std::uint32_t)> held) {
    impl_->stage_skip = std::move(held);
}

std::optional<ExpertResidency::PrefillLease>
ExpertResidency::acquire_prefill(std::uint32_t layer, std::uint32_t expert, bool device) {
    const auto selected = impl_->key(layer, expert);
    const auto& record  = impl_->storage.expert(layer, expert);
    PrefillLease result;
    result.size   = impl_->sizes[selected];
    result.device = device;
    if (device) {
        if (const auto lease = impl_->gpu_cache->acquire(selected)) {
            result.lease = *lease;
            result.bytes = static_cast<const std::byte*>(impl_->resident.p) + lease->offset;
        } else if (const auto* frame =
                       impl_->tails ? impl_->tails->acquire(selected, false) : nullptr) {
            result.tail      = true;
            result.lease.key = selected;
            result.bytes     = frame;
        } else {
            return std::nullopt;
        }
    } else {
        const auto lease = impl_->host_cache->lease_ready(selected);
        if (!lease) { return std::nullopt; }
        result.lease = *lease;
        result.bytes = impl_->host_cache->bytes(*lease).data();
    }
    result.weights = impl_->weights(record, const_cast<std::byte*>(result.bytes));
    return result;
}

void ExpertResidency::release_prefill(const PrefillLease& lease) {
    if (lease.tail) {
        impl_->tails->release(lease.lease.key);
    } else if (lease.device) {
        impl_->gpu_cache->release(lease.lease);
    } else {
        impl_->host_cache->release(lease.lease);
    }
}

std::uint64_t ExpertResidency::expert_bytes(std::uint32_t layer, std::uint32_t expert) const {
    return impl_->sizes[impl_->key(layer, expert)];
}

std::array<Weight, 3> ExpertResidency::weights_at(std::uint32_t layer, std::uint32_t expert,
                                                  const void* base) const {
    (void)impl_->key(layer, expert);
    return impl_->weights(impl_->storage.expert(layer, expert), const_cast<void*>(base));
}

void ExpertResidency::read_prefill_source(std::uint32_t layer, std::uint32_t expert,
                                          std::span<std::byte> destination) {
    const auto selected = impl_->key(layer, expert);
    if (destination.size() != impl_->sizes[selected]) {
        throw std::invalid_argument("DeepSeek prefill source read: destination size");
    }
    impl_->host_cache->read_into(selected, destination);
}

bool ExpertResidency::kv_tails_enabled() const noexcept { return impl_->tails != nullptr; }

void ExpertResidency::attach_kv_tails(std::span<const CompressedKvBank> banks,
                                      std::uint32_t capacity) {
    if (!impl_->tails) { return; }
    Impl::require_tail_exactness();
    const auto largest = *std::max_element(impl_->sizes.begin(), impl_->sizes.end());
    impl_->tails->attach(banks, capacity, static_cast<std::size_t>(largest),
                         impl_->options.kv_tail_max_slots);
}

void ExpertResidency::reserve_kv_positions(std::uint32_t end) {
    if (impl_->tails) { impl_->tails->reserve(end); }
}

void ExpertResidency::retire_kv_tails() {
    if (impl_->tails) { impl_->tails->retire_all(); }
}

std::uint32_t ExpertResidency::fill_kv_tails(std::uint32_t max_uploads, double max_seconds) {
    auto& state = *impl_;
    if (!state.tails || !max_uploads || !(max_seconds > 0) || !state.tails->vacant()) { return 0; }
    Impl::require_tail_exactness();
    const DeviceGuard restore(state.device.device);
    state.device.bind_to_current_thread();
    const auto started   = Clock::now();
    const auto residents = state.host_cache->saved_state();
    std::uint32_t filled = 0;
    for (const auto key : residents.ranked) {
        auto* target = state.tails->vacant();
        if (!target || filled == max_uploads || elapsed(started) >= max_seconds) { break; }
        if (state.tails->find(key) || !state.gpu_cache->absent(key)) { continue; }
        const auto ram = state.host_cache->lease_ready(key);
        if (!ram) { continue; }
        try {
            const auto copy_started = Clock::now();
            const auto source       = state.host_cache->bytes(*ram);
            CUDA_CHECK(cudaMemcpyAsync(target, source.data(), source.size(),
                                       cudaMemcpyHostToDevice, state.device.stream));
            state.device.synchronize();
            state.tails->publish(*ram, elapsed(copy_started));
        } catch (...) {
            cudaStreamSynchronize(state.device.stream);
            state.host_cache->release(*ram);
            throw;
        }
        ++filled;
    }
    return filled;
}

KvTailStats ExpertResidency::kv_tail_stats() const {
    return impl_->tails ? impl_->tails->stats() : KvTailStats{};
}

ExpertTierUsage ExpertResidency::tier_usage() const {
    ExpertTierUsage result{impl_->counters.device_capacity, impl_->counters.host_capacity,
                           impl_->gpu_cache->classes(), impl_->host_cache->classes()};
    std::vector<bool> seen(impl_->sizes.size());
    for (const auto& state : {impl_->gpu_cache->saved_state(), impl_->host_cache->saved_state()}) {
        for (auto key : state.ranked) {
            if (seen[key]) {
                result.duplicate_bytes += impl_->sizes[key];
            } else {
                seen[key] = true;
                ++result.unique_keys;
                result.resident_keys.push_back(key);
                result.unique_bytes += impl_->sizes[key];
            }
        }
    }
    return result;
}

ExpertCacheStats ExpertResidency::stats() const {
    const auto host              = impl_->host_cache->stats();
    auto result                  = impl_->counters;
    result.host_hits             = host.host_hits;
    result.host_requests         = host.demand_requests;
    result.host_ready_hits       = host.ready_hits;
    result.source_loads          = host.source_loads;
    result.read_bytes            = host.read_bytes;
    result.source_seconds        = host.source_seconds;
    result.prefetch_submitted    = host.submitted;
    result.prefetch_deduplicated = host.deduplicated;
    result.prefetch_dropped      = host.dropped;
    result.prefetch_cancelled    = host.cancelled;
    result.prefetch_hits         = host.hits;
    result.prefetch_misses       = host.misses;
    result.prefetch_reads        = host.reads;
    result.prefetch_waits        = host.waits;
    result.prefetch_errors       = host.errors;
    result.prefetch_queued       = host.queued;
    result.prefetch_loading      = host.loading;
    result.prefetch_wait_seconds = host.wait_seconds;
    result.host_copy_bytes       = impl_->host_copy_bytes.load();
    result.host_copy_count       = impl_->host_copy_count.load();
    result.host_copy_seconds     = static_cast<double>(impl_->host_copy_nanoseconds.load()) * 1e-9;
    {
        std::lock_guard lock(impl_->miss_mutex);
        const auto& miss            = impl_->miss;
        result.miss_staged          = miss.miss_staged;
        result.miss_staged_used     = miss.miss_staged_used;
        result.miss_stage_dropped   = miss.miss_stage_dropped;
        result.lookahead_issued     = miss.lookahead_issued;
        result.lookahead_hits       = miss.lookahead_hits;
        result.lookahead_wasted_bytes = miss.lookahead_wasted_bytes;
        result.miss_wasted_bytes    = miss.miss_wasted_bytes;
        result.miss_staged_waits    = miss.miss_staged_waits;
        result.miss_unstaged_reads  = miss.miss_unstaged_reads;
        result.miss_wait_seconds    = miss.miss_wait_seconds;
        result.miss_read_seconds    = miss.miss_read_seconds;
        result.staged_copy_seconds  = miss.staged_copy_seconds;
    }
    if (impl_->mover) {
        // Cumulative since construction (reset_stats does not reset the mover).
        const auto& moves          = impl_->mover->stats();
        result.background_up       = moves.committed_up;
        result.background_down     = moves.committed_down;
        result.background_bytes    = moves.bytes_up + moves.bytes_down;
        result.background_deferred = moves.deferred_commits;
        result.background_aborted  = moves.aborted;
        result.background_chunks   = moves.chunks;
    }
    return result;
}

} // namespace infernix::models::deepseek_v41

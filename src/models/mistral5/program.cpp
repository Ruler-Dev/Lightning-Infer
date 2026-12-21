#include "core/kv_expert_slots.h"
#include "models/mistral5/program.h"
#include "models/mistral5/nano_dense.h"
#include "models/mistral5/nano_storage.h"

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include "core/device_guard.h"
#include "core/read_only_file.h"
#include "models/mistral5/cpu/expert.h"
#include "models/mistral5/kernels.h"
#include "models/mistral5/router.h"

#include <infernix/ops/projection_fp32.h>

#include <algorithm>
#include <cstdlib>
#include <array>
#include <chrono>
#include <new>
#include <cmath>
#include <cstring>
#include <limits>
#include <list>
#include <map>
#include <numeric>
#include <atomic>
#include <stdexcept>
#include <condition_variable>
#include <functional>
#include <future>
#include <immintrin.h>
#include <mutex>
#include <thread>

namespace infernix::models::mistral5 {
namespace {

double log_sigmoid(double x) { return x >= 0 ? -std::log1p(std::exp(-x)) : x - std::log1p(std::exp(x)); }

float* floats(DeviceBuffer& buffer) { return static_cast<float*>(buffer.p); }

DeviceBuffer zeroed(std::size_t count) {
    DeviceBuffer buffer(std::max<std::size_t>(count, 1) * sizeof(float));
    buffer.fill(0);
    return buffer;
}

// A routed expert resident on a device: the two matrices as stored, viewed as weights.
struct ResidentExpert {
    std::size_t slot = 0;
    WeightParent up_parent, down_parent;
    Weight up, down;
    std::uint64_t bytes = 0;
};

Weight make_weight(const StoredMatrix& stored, const std::byte* data, WeightParent& parent) {
    if (stored.format == QType::NVFP4_MUL) {
        Weight w{};
        w.qtype = stored.format;
        w.payload = w.qdata = data;
        w.payload_bytes = stored.bytes;
        w.n = static_cast<int>(stored.shape[0]);
        w.k = static_cast<int>(stored.shape[1]);
        return w;
    }
    const std::array shape{stored.shape[0], stored.shape[1]};
    parent.geometry = weight_geometry(
        stored.format, stored.format == QType::FP32 ? QuantLayout::Contiguous : QuantLayout::GgufBlocks, shape);
    parent.data = data;
    const WeightView view{{shape[0], shape[1]}, {{&parent, 0, shape[0] * shape[1]}}};
    return native_weight(view);
}

} // namespace

namespace {

// A few parked threads for host copies (staging experts into pinned memory, embedding rows).
class Workers {
public:
    explicit Workers(unsigned count) {
        for (unsigned index = 0; index < count; ++index) {
            threads_.emplace_back([this] {
                for (;;) {
                    std::function<void()> job;
                    {
                        std::unique_lock lock(mutex_);
                        wake_.wait(lock, [this] { return stop_ || !jobs_.empty(); });
                        if (jobs_.empty()) { return; }
                        job = std::move(jobs_.back());
                        jobs_.pop_back();
                    }
                    job();
                    {
                        const std::lock_guard lock(mutex_);
                        --pending_;
                    }
                    done_.notify_all();
                }
            });
        }
    }
    ~Workers() {
        {
            const std::lock_guard lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (std::thread& thread : threads_) { thread.join(); }
    }
    std::future<double> submit(std::function<double()> body) {
        auto task = std::make_shared<std::packaged_task<double()>>(std::move(body));
        auto result = task->get_future();
        {
            const std::lock_guard lock(mutex_);
            jobs_.emplace_back([task] { (*task)(); });
            ++pending_;
        }
        wake_.notify_one();
        return result;
    }

    // Runs body(0..count-1) on the pool and the caller; returns when all are done. `body` must not throw.
    void each(std::size_t count, const std::function<void(std::size_t)>& body) {
        if (count == 0) { return; }
        std::atomic<std::size_t> next{0};
        const auto drain = [&] {
            for (std::size_t index; (index = next.fetch_add(1)) < count;) { body(index); }
        };
        const std::size_t helpers = std::min(threads_.size(), count - 1);
        {
            const std::lock_guard lock(mutex_);
            pending_ += helpers;
            for (std::size_t index = 0; index < helpers; ++index) { jobs_.emplace_back(drain); }
        }
        wake_.notify_all();
        drain();
        std::unique_lock lock(mutex_);
        done_.wait(lock, [this] { return pending_ == 0; });
    }

private:
    std::vector<std::thread> threads_;
    std::vector<std::function<void()>> jobs_;
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    std::size_t pending_ = 0;
    bool stop_ = false;
};

// A large copy whose destination is not read again by the CPU: streaming stores skip the read
// of the destination's cache lines, which a plain memcpy pays for. `to` is 32-byte aligned.
void stream_copy(std::byte* to, const std::byte* from, std::size_t bytes) {
    if ((reinterpret_cast<std::uintptr_t>(to) & 31U) != 0) {
        std::memcpy(to, from, bytes);
        return;
    }
    std::size_t at = 0;
    for (; at + 128 <= bytes; at += 128) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + at));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + at + 32));
        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + at + 64));
        const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + at + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(to + at), a);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(to + at + 32), b);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(to + at + 64), c);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(to + at + 96), d);
    }
    _mm_sfence();
    std::memcpy(to + at, from + at, bytes - at);
}

// Page-locked host memory (portable across the devices' contexts).
struct PinnedBuffer {
    std::byte* p = nullptr;
    std::size_t bytes = 0;
    PinnedBuffer() = default;
    PinnedBuffer(const PinnedBuffer&)            = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&& other) noexcept : p(other.p), bytes(other.bytes) { other.p = nullptr, other.bytes = 0; }
    void allocate(std::size_t size) {
        void* memory = nullptr;
        CUDA_CHECK(cudaHostAlloc(&memory, size, cudaHostAllocPortable));
        p = static_cast<std::byte*>(memory), bytes = size;
    }
    ~PinnedBuffer() {
        if (p) { (void)cudaFreeHost(p); }
    }
};

} // namespace

static thread_local void* t_scratch = nullptr; // set on prefill's second thread only

struct Program::Impl {
    struct BlockState {
        // Mixer.
        DeviceBuffer state, query_history, key_history, value_history;
        DeviceBuffer after_first;
        std::vector<std::byte> prefix;
        // Attention.
        DeviceBuffer keys, values, index_keys;
    };
    // Scratch of one segment, on its device.
    struct Segment {
        int device          = 0;
        cudaStream_t stream = nullptr;
        cudaStream_t copy_stream = nullptr; // expert uploads, beside the kernels
        std::size_t index = 0;              // of its device's segment
        bool own_stream   = false;
        std::unique_ptr<std::mutex> lock;   // a helper context serves one span at a time
        // The transient frames are two halves used in turn: what last read a half, what last filled it.
        cudaEvent_t kernels_done[2] = {nullptr, nullptr}, copy_done[2] = {nullptr, nullptr};
        bool half_used[2] = {false, false};
        std::uint64_t wave = 0;
        std::map<std::pair<std::size_t, int>, cudaGraphExec_t> mixer_graphs;
        cudaEvent_t route_ready = nullptr;
        PinnedBuffer host_result;
        std::vector<cudaEvent_t> stamps;
        std::vector<const char*> phases;
        PinnedBuffer victim;         // evicted expert during warming
        PinnedBuffer staged;         // the transient frames' host image, filled by the workers
        PinnedBuffer tables;         // slice tables and pair lists of queued expert batches
        std::size_t tables_used = 0; // reset whenever the stream is known to be idle
        DeviceBuffer residual, route, x, x2, update, update2;
        DeviceBuffer q, k, v, qc, kc, vc, decay, beta, gate, mixed, normed;
        DeviceBuffer hidden, latent, accumulated, expert_out, router;
        DeviceBuffer attention_query, attention_mixed, index_query, index_key, index_weights;
        DeviceBuffer mma_scratch;
        DeviceBuffer mx8_input;
        DeviceBuffer mx8_head;
        DeviceBuffer hidden_pairs, out_pairs, pair_rows, pair_weights; // token-batched routed experts
        DeviceBuffer slices;                                           // [2][pairs] MatmatSlice
        DeviceBuffer gather;                                           // token starts, then pair lists
        DeviceBuffer transient;                                        // host experts uploaded for one block
        std::vector<ResidentExpert> transient_entries;
        DeviceBuffer row_key, row_value, row_index; // one cache row in FP32, before it is stored as FP16
        DeviceBuffer scores, scratch, selected, logits;
        std::list<std::pair<std::uint64_t, ResidentExpert>> cache; // most recent first
        std::map<std::uint64_t, std::list<std::pair<std::uint64_t, ResidentExpert>>::iterator> cached;
        std::uint64_t cache_bytes = 0, cache_budget = 0;
        // One allocation cut into equal expert slots: per-expert cudaMalloc wastes VRAM.
        DeviceBuffer pool, local_pool, local_sum;
        size_t local_begin = SIZE_MAX;
        std::vector<KvExpertSlot> kv_slots;
        bool local_active = false;
        std::vector<std::size_t> free_slots;
        // Static residency: the expert each slot holds ((block << 32) | id) and the slot's weights.
        std::vector<std::uint64_t> slot_owner;
        std::vector<ResidentExpert> entries;
    };

    const Model& model;
    const TextConfig& c;
    ProgramOptions options;
    std::uint32_t capacity = 1; // tokens one forward can take
    std::unique_ptr<DeviceContext> expert_context;
    std::unique_ptr<Segment> remote_experts;
    std::vector<Segment> segments;
    std::vector<BlockState> blocks;
    std::vector<std::size_t> block_segment;
    std::uint32_t context_position = 0; // rows every block has taken
    std::vector<ReadOnlyFile> files;
    // Static residency: every routed expert is either in a device slot of its block's segment
    // (place[block][expert] = slot >= 0) or in a host frame in process RAM (place = -1 - frame;
    // a frame holds the up matrix then the down matrix as stored). Device slots and host frames
    // together hold each expert exactly once, so warming an expert is an exchange.
    static constexpr std::uint32_t kFramesPerChunk = 128;
    static constexpr std::size_t kTransientFrames  = 64;
    std::vector<std::byte*> host_chunks;
    std::vector<std::uint64_t> host_chunk_bytes;
    std::vector<char> chunk_pinned; // page-locked chunks go to a device without the staging copy
    std::uint64_t frame_up = 0, frame_down = 0; // stored bytes of one expert's matrices
    std::vector<std::vector<std::int32_t>> place;
    std::uint32_t first_kv_backup = UINT32_MAX;
    std::vector<std::uint32_t> route_counts;
    // Recent use of every expert (halved every kHeatHalfLife tokens); drives warming.
    static constexpr std::uint32_t kHeatHalfLife = 2048;
    std::vector<float> heat;

    ~Impl() {
        if (remote_experts) {
            const DeviceGuard guard(remote_experts->device);
            (void)cudaStreamSynchronize(remote_experts->stream);
            for (auto& entry : remote_experts->mixer_graphs) (void)cudaGraphExecDestroy(entry.second);
        }
        for (std::vector<Segment>* list : {&segments, &helpers}) {
            for (Segment& s : *list) {
                const DeviceGuard guard(s.device);
                (void)cudaStreamSynchronize(s.stream);
                if (s.copy_stream) { (void)cudaStreamSynchronize(s.copy_stream); }
                for (cudaEvent_t event : {s.kernels_done[0], s.kernels_done[1], s.copy_done[0], s.copy_done[1]}) {
                    if (event) { (void)cudaEventDestroy(event); }
                }
                for (auto& entry : s.mixer_graphs) { (void)cudaGraphExecDestroy(entry.second); }
                if (s.route_ready) { (void)cudaEventDestroy(s.route_ready); }
                for (auto event : s.stamps) { (void)cudaEventDestroy(event); }
                if (s.own_stream) { (void)cudaStreamDestroy(s.stream); }
            }
        }
        for (std::size_t index = 0; index < host_chunks.size(); ++index) {
            if (index < chunk_pinned.size() && chunk_pinned[index] && !segments.empty()) {
                const DeviceGuard guard(segments.front().device);
                (void)cudaHostUnregister(host_chunks[index]);
            }
            ::operator delete(host_chunks[index], std::align_val_t(4096));
        }
    }
    Workers pool{std::min(8U, std::max(2U, std::thread::hardware_concurrency() / 2))};

    std::byte* host_frame(std::int32_t at) const {
        const auto frame = static_cast<std::uint32_t>(-1 - at);
        return host_chunks[frame / kFramesPerChunk] + std::uint64_t{frame % kFramesPerChunk} * (frame_up + frame_down);
    }
    std::byte* slot_base(const Segment& s, std::size_t slot) const {
        if (!s.kv_slots.empty() && slot >= s.local_begin)
            return s.kv_slots.at(slot - s.local_begin).address;
        if (slot >= s.local_begin)
            return static_cast<std::byte*>(s.local_pool.p) + (slot - s.local_begin) * slot_bytes();
        return static_cast<std::byte*>(s.pool.p) + slot * slot_bytes();
    }

    void build_residency() {
        constexpr std::uint64_t kPage = 4096;
        constexpr std::uint32_t kChunk = 16; // experts per read
        const auto start = std::chrono::steady_clock::now();
        const std::uint32_t experts = c.moe.experts, block_count = static_cast<std::uint32_t>(c.blocks.size());
        const StoredExpert sample = stored_expert(first_moe(), 0);
        const bool cpu_ok = cpu::expert_format(sample.up.format) && cpu::expert_format(sample.down.format);
        frame_up = sample.up.bytes, frame_down = sample.down.bytes;
        place.assign(block_count, {});
        constexpr std::int32_t kUnset = std::numeric_limits<std::int32_t>::min();
        const auto take = [&](std::uint32_t block, std::uint32_t id) {
            if (block >= block_count || c.blocks[block].ffn != Ffn::Moe || id >= experts) {
                throw std::invalid_argument("Mistral 5 Program: expert priority names no routed expert");
            }
            Segment& s = segments[block_segment[block]];
            if (place[block][id] != kUnset || s.free_slots.empty()) { return; }
            const std::size_t slot = s.free_slots.back();
            s.free_slots.pop_back();
            place[block][id]   = static_cast<std::int32_t>(slot);
            s.slot_owner[slot] = (static_cast<std::uint64_t>(block) << 32) | id;
        };
        for (Segment& s : segments) {
            s.slot_owner.assign(s.free_slots.size(), ~0ULL);
            s.entries.resize(s.free_slots.size());
        }
        for (std::uint32_t block = 0; block < block_count; ++block) {
            if (c.blocks[block].ffn == Ffn::Moe) { place[block].assign(experts, kUnset); }
        }
        // Most wanted first; whatever the list leaves free is filled in block and expert order.
        float seed = static_cast<float>(options.expert_priority.size());
        for (const std::uint64_t key : options.expert_priority) {
            take(static_cast<std::uint32_t>(key >> 32), static_cast<std::uint32_t>(key));
            // The list's order is the only knowledge of past use: seed the heat with the rank.
            heat[(key >> 32) * experts + (key & 0xFFFFFFFFU)] = 8.0F * seed-- / static_cast<float>(options.expert_priority.size());
        }
        struct Job {
            std::uint32_t block, first, count;
            int which;
        };
        std::vector<Job> jobs;
        std::uint32_t frames = 0;
        // A priority entry left unset by take() has already exhausted its segment's slots.
        // Pack these experts into the first host chunks before assigning unranked frames.
        // The disk jobs below still visit the original contiguous stacks in file order.
        if (options.pinned_expert_bytes) {
            for (const std::uint64_t key : options.expert_priority) {
                auto& at = place[key >> 32][static_cast<std::uint32_t>(key)];
                if (at == kUnset) { at = -1 - static_cast<std::int32_t>(frames++); }
            }
        }
        for (std::uint32_t block = 0; block < block_count; ++block) {
            if (c.blocks[block].ffn != Ffn::Moe) { continue; }
            for (std::uint32_t id = 0; id < experts; ++id) { take(block, id); }
            for (std::uint32_t id = 0; id < experts; ++id) {
                const StoredExpert stored = stored_expert(block, id);
                if (stored.up.bytes != frame_up || stored.down.bytes != frame_down ||
                    stored.up.format != sample.up.format || stored.down.format != sample.down.format) {
                    throw std::runtime_error("Mistral 5 Program: routed experts differ in storage");
                }
                if (place[block][id] == kUnset) { place[block][id] = -1 - static_cast<std::int32_t>(frames++); }
            }
            for (int which = 0; which < 2; ++which) {
                for (std::uint32_t id = 0; id < experts; id += kChunk) {
                    jobs.push_back({block, id, std::min(kChunk, experts - id), which});
                }
            }
        }
        first_kv_backup = frames;
        for (auto& s : segments) {
            for (auto& slot : s.kv_slots) slot.backup = -1 - static_cast<int>(frames++);
        }
        if (frames && !cpu_ok) {
            throw std::runtime_error("Mistral 5 Program: experts the CPU cannot read do not fit the device cache");
        }
        for (std::uint32_t done = 0; done < frames; done += kFramesPerChunk) {
            host_chunk_bytes.push_back(std::uint64_t{std::min(kFramesPerChunk, frames - done)} * (frame_up + frame_down));
            host_chunks.push_back(static_cast<std::byte*>(::operator new(host_chunk_bytes.back(), std::align_val_t(4096))));
        }
        P().counters.host_bytes = std::uint64_t{frames} * (frame_up + frame_down);
        if (model.nano()) {
            std::vector<std::byte> temp(frame_up);
            for (std::uint32_t b = 0; b < block_count; ++b) {
                if (c.blocks[b].ffn != Ffn::Moe) { continue; }
                NanoExpertTable table(model.reader(), "text/blocks/" + std::to_string(b) + "/moe/experts");
                Segment& s = segments[block_segment[b]];
                const DeviceGuard guard(remote_experts ? remote_experts->device : s.device);
                for (std::uint32_t id = 0; id < experts; ++id) {
                    const auto at = place[b][id];
                    for (int down = 0; down < 2; ++down) {
                        const int backup = at >= 0 && size_t(at) >= s.local_begin && !s.kv_slots.empty()
                            ? s.kv_slots.at(at - s.local_begin).backup : at;
                        auto* dst = backup < 0 ? host_frame(backup) + (down ? frame_up : 0) : temp.data();
                        table.read_frame(id, down != 0, {dst, frame_up});
                        if (at >= 0) {
                            const DeviceGuard target(size_t(at) >= s.local_begin ? s.device :
                                                     remote_experts ? remote_experts->device : s.device);
                            CUDA_CHECK(cudaMemcpy(slot_base(s, at) + (down ? up_bytes() : 0), dst,
                                                  frame_up, cudaMemcpyHostToDevice));
                        }
                    }
                }
            }
        } else {
            std::atomic<std::size_t> next{0};
            std::atomic<bool> failed{false};
            const std::uint64_t temp_bytes = (std::max(frame_up, frame_down) * kChunk + 2 * kPage) / kPage * kPage;
            const auto work = [&] {
                // One handle per thread: overlapped reads without an event must not share a handle.
                const ReadOnlyFile file(model.storage().file_path(0), FileMapping::None);
                auto* temp = static_cast<std::byte*>(::operator new(temp_bytes, std::align_val_t(4096)));
                for (std::size_t index; !failed && (index = next.fetch_add(1)) < jobs.size();) {
                    const Job& job = jobs[index];
                    const auto matrix = [&](std::uint32_t id) {
                        const StoredExpert stored = stored_expert(job.block, id);
                        return job.which ? stored.down : stored.up;
                    };
                    const StoredMatrix head = matrix(job.first), tail = matrix(job.first + job.count - 1);
                    const std::uint64_t begin = head.offset / kPage * kPage;
                    const std::uint64_t end   = tail.offset + tail.bytes;
                    const std::uint64_t want  = (end - begin + kPage - 1) / kPage * kPage;
                    if (tail.offset < head.offset || want > temp_bytes) {
                        failed = true;
                        break;
                    }
                    // The last page of the file may be short; everything the experts need must be there.
                    if (begin + file.read_direct(begin, std::span(temp, want)) < end) {
                        failed = true;
                        break;
                    }
                    Segment& s = segments[block_segment[job.block]];
                    const DeviceGuard guard(s.device);
                    for (std::uint32_t id = job.first; id < job.first + job.count; ++id) {
                        const StoredMatrix stored = matrix(id);
                        const std::byte* source   = temp + (stored.offset - begin);
                        const std::int32_t at     = place[job.block][id];
                        if (at >= 0) {
                            CUDA_CHECK(cudaMemcpy(slot_base(s, static_cast<std::size_t>(at)) + (job.which ? up_bytes() : 0),
                                                  source, stored.bytes, cudaMemcpyHostToDevice));
                        } else {
                            std::memcpy(host_frame(at) + (job.which ? frame_up : 0), source, stored.bytes);
                        }
                    }
                }
                ::operator delete(temp, std::align_val_t(4096));
            };
            std::vector<std::thread> pool;
            for (int index = 0; index < 3; ++index) { pool.emplace_back(work); }
            work();
            for (auto& thread : pool) { thread.join(); }
            if (failed) { throw std::runtime_error("Mistral 5 Program: short read of an expert stack"); }
        }
        if (options.nano_kv_slots) {
            const DeviceGuard guard(segments.front().device);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        // Every expert has the same storage, so a slot's weights describe whichever expert it holds.
        for (Segment& s : segments) {
            for (std::size_t slot = 0; slot < s.entries.size(); ++slot) {
                ResidentExpert& entry = s.entries[slot];
                entry.slot            = slot;
                entry.up              = make_weight(sample.up, slot_base(s, slot), entry.up_parent);
                entry.down            = make_weight(sample.down, slot_base(s, slot) + up_bytes(), entry.down_parent);
                if (s.slot_owner[slot] != ~0ULL) { P().counters.device_expert_bytes += sample.bytes(); }
            }
        }
        for (Segment& s : helpers) {
            s.transient_entries.resize(kTransientFrames);
            for (std::size_t frame = 0; frame < kTransientFrames; ++frame) {
                auto* base            = static_cast<std::byte*>(s.transient.p) + frame * slot_bytes();
                ResidentExpert& entry = s.transient_entries[frame];
                helper_pending        = true;
                entry.up              = make_weight(sample.up, base, entry.up_parent);
                entry.down            = make_weight(sample.down, base + up_bytes(), entry.down_parent);
            }
        }
        // Page-locking part of the experts' RAM (options.pinned_expert_bytes): those go to a device
        // straight from where they are, at the link's full rate and without a host copy.
        chunk_pinned.assign(host_chunks.size(), 0);
        if (options.pinned_expert_bytes && !segments.empty()) {
            const DeviceGuard guard(segments.front().device);
            std::uint64_t locked = 0;
            for (std::size_t index = 0; index < host_chunks.size(); ++index) {
                if (locked + host_chunk_bytes[index] > options.pinned_expert_bytes) { break; }
                if (cudaHostRegister(host_chunks[index], host_chunk_bytes[index], cudaHostRegisterPortable) != cudaSuccess) {
                    (void)cudaGetLastError();
                    break;
                }
                chunk_pinned[index] = 1;
                locked += host_chunk_bytes[index];
            }
            P().counters.pinned_expert_bytes = locked;
        }
        P().counters.residency_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    const std::byte* host_matrix(std::uint32_t block, int which, std::uint32_t id) const {
        return host_frame(place[block][id]) + (which ? frame_up : 0);
    }

    // Warming: after a token, the hottest experts this segment computed on the CPU take the device
    // slots of its coldest ones, which move to the host frames they leave. The stream is idle.
    struct Scratch;
    // Between tokens no prefill is in flight. Batch both transfer directions
    // through pinned memory, waiting once per wave. Sort by heat with the
    // same tie order as the scalar scan (block, expert and physical slot).
    std::uint64_t warm_batch(Segment& s, std::size_t budget) {
        const auto experts = c.moe.experts;
        std::vector<std::uint64_t> incoming;
        std::vector<std::size_t> outgoing;
        for (std::size_t b = 0; b < place.size(); ++b) {
            if (place[b].empty() || block_segment[b] != s.index) { continue; }
            for (std::size_t id = 0; id < place[b].size(); ++id) {
                if (place[b][id] < 0 && heat[b * experts + id] > 2.0F) { incoming.push_back((b << 32) | id); }
            }
        }
        for (std::size_t slot = 0; slot < s.slot_owner.size(); ++slot) {
            if (s.slot_owner[slot] != ~0ULL) { outgoing.push_back(slot); }
        }
        const auto score = [&](std::uint64_t key) { return heat[(key >> 32) * experts + std::uint32_t(key)]; };
        const auto where = [&](std::uint64_t key) -> auto& { return place[key >> 32][std::uint32_t(key)]; };
        budget = std::min({budget, incoming.size(), outgoing.size()});
        std::partial_sort(incoming.begin(), incoming.begin()+budget, incoming.end(), [&](auto a, auto b) {
            return score(a) == score(b) ? a < b : score(a) > score(b);
        });
        std::partial_sort(outgoing.begin(), outgoing.begin()+budget, outgoing.end(), [&](auto a, auto b) {
            const auto x = score(s.slot_owner[a]), y = score(s.slot_owner[b]);
            return x == y ? a < b : x < y;
        });
        std::size_t count = 0;
        while (count < budget && score(incoming[count]) > 1.5F * score(s.slot_owner[outgoing[count]]) + 2.0F) { ++count; }
        if (!count) { return 0; }
        const auto bytes = frame_up + frame_down;
        constexpr std::size_t wave = 8;
        if (!exchange.p) { exchange.allocate(2 * wave * bytes); }
        const auto offset = up_bytes();
        for (std::size_t begin = 0; begin < count; begin += wave) {
            const auto end = std::min(count, begin + wave);
            for (auto k = begin; k < end; ++k) {
                auto* dev = slot_base(s, outgoing[k]);
                auto* old = exchange.p + (k - begin) * bytes;
                auto* next = old + wave * bytes;
                std::memcpy(next, host_frame(where(incoming[k])), bytes);
                if (offset == frame_up) {
                    CUDA_CHECK(cudaMemcpyAsync(old, dev, bytes, cudaMemcpyDeviceToHost, s.stream));
                    CUDA_CHECK(cudaMemcpyAsync(dev, next, bytes, cudaMemcpyHostToDevice, s.stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(old, dev, frame_up, cudaMemcpyDeviceToHost, s.stream));
                    CUDA_CHECK(cudaMemcpyAsync(old+frame_up, dev+offset, frame_down, cudaMemcpyDeviceToHost, s.stream));
                    CUDA_CHECK(cudaMemcpyAsync(dev, next, frame_up, cudaMemcpyHostToDevice, s.stream));
                    CUDA_CHECK(cudaMemcpyAsync(dev+offset, next+frame_up, frame_down, cudaMemcpyHostToDevice, s.stream));
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(s.stream));
            for (auto k = begin; k < end; ++k) {
                auto& owner = s.slot_owner[outgoing[k]];
                auto& frame = where(incoming[k]);
                std::memcpy(host_frame(frame), exchange.p + (k - begin) * bytes, bytes);
                where(owner) = frame;
                frame = static_cast<std::int32_t>(outgoing[k]);
                owner = incoming[k];
            }
        }
        return count;
    }
    PinnedBuffer exchange;

    void warm(Segment& s, Scratch& scratch, std::uint32_t budget = 0) {
        if (!budget) { budget = options.expert_swaps_per_token; }
        if (place.empty() || !budget || s.slot_owner.empty()) { return; }
        const std::uint32_t experts = c.moe.experts;
        const auto heat_of = [&](std::uint64_t key) -> float& { return heat[(key >> 32) * experts + (key & 0xFFFFFFFFU)]; };
        for (std::uint32_t swap = 0; swap < budget; ++swap) {
            std::uint64_t best = ~0ULL;
            for (std::size_t index = 0; index < scratch.routed.size(); ++index) {
                const std::uint32_t block = scratch.routed_blocks[index];
                if (&segments[block_segment[block]] != &s) { continue; }
                for (const std::uint32_t id : scratch.routed[index]) {
                    const std::uint64_t key = (static_cast<std::uint64_t>(block) << 32) | id;
                    if (place[block][id] < 0 && (best == ~0ULL || heat_of(key) > heat_of(best))) { best = key; }
                }
            }
            if (best == ~0ULL) { return; }
            std::size_t coldest = s.slot_owner.size();
            for (std::size_t slot = 0; slot < s.slot_owner.size(); ++slot) {
                if (s.slot_owner[slot] == ~0ULL) { continue; }
                if (coldest == s.slot_owner.size() || heat_of(s.slot_owner[slot]) < heat_of(s.slot_owner[coldest])) {
                    coldest = slot;
                }
            }
            if (coldest == s.slot_owner.size()) { return; }
            const std::uint64_t victim = s.slot_owner[coldest];
            // Hysteresis: an exchange costs two 6 MiB transfers, so it must clearly pay.
            if (!(heat_of(best) > 1.5F * heat_of(victim) + 2.0F)) { return; }
            const auto block_of = [](std::uint64_t key) { return static_cast<std::uint32_t>(key >> 32); };
            const auto id_of    = [](std::uint64_t key) { return static_cast<std::uint32_t>(key); };
            const std::int32_t frame = place[block_of(best)][id_of(best)];
            std::byte* host_copy     = host_frame(frame);
            std::byte* device        = slot_base(s, coldest);
            // Reuse a pinned victim buffer. All four copies are ordered on the idle segment stream.
            if (!s.victim.p) { s.victim.allocate(frame_up + frame_down); }
            CUDA_CHECK(cudaMemcpyAsync(s.victim.p, device, frame_up, cudaMemcpyDeviceToHost, s.stream));
            CUDA_CHECK(cudaMemcpyAsync(s.victim.p + frame_up, device + up_bytes(), frame_down, cudaMemcpyDeviceToHost, s.stream));
            // On the segment's stream and waited for: a small synchronous copy is not ordered
            // against the kernels this stream runs next.
            CUDA_CHECK(cudaMemcpyAsync(device, host_copy, frame_up, cudaMemcpyHostToDevice, s.stream));
            CUDA_CHECK(cudaMemcpyAsync(device + up_bytes(), host_copy + frame_up, frame_down, cudaMemcpyHostToDevice,
                                       s.stream));
            CUDA_CHECK(cudaStreamSynchronize(s.stream));
            std::memcpy(host_copy, s.victim.p, frame_up + frame_down);
            place[block_of(victim)][id_of(victim)] = frame;
            place[block_of(best)][id_of(best)]     = static_cast<std::int32_t>(coldest);
            s.slot_owner[coldest]                  = best;
            ++scratch.counters.expert_swaps;
        }
    }


    Impl(const Model& model_, std::span<DeviceContext* const> devices, ProgramOptions options_)
        : model(model_), c(model_.config()), options(options_), capacity(std::max<std::uint32_t>(1, options_.prefill_tokens)) {
        if (options.nano_kv_slots && (!options.int8_caches || options.nano_expert_device < 0 ||
            !options.nano_local_cache || options.nano_stripe_cache || options.nano_local_limit))
            throw std::invalid_argument("KV slots require INT8 Nano dual cache without fixed local slots or striping");
        if (options.int8_caches && (!model.nano() || options.half_caches || c.attention.key_length != 256 ||
                                    c.attention.value_length != 256 || c.index.head_dim != 128 ||
                                    c.index.heads != 4 || c.attention.heads != 16))
            throw std::invalid_argument("INT8 caches require Nano geometry and no FP16 cache flag");
        if (options.nano_fp4_terms && (!model.nano() || (options.nano_fp4_terms != 2 && options.nano_fp4_terms != 8))) {
            throw std::invalid_argument("Nano MMA requires NVFP4 and 2 or 8 terms");
        }
        if (model.nano()) {
            options.host_experts = true;
            if (options.overlap_nano_experts) {
                capacity = std::max<std::uint32_t>(capacity, max_window() * kernels::DecodeExperts::limit);
            }
            capacity = std::max<std::size_t>(capacity, c.moe.used);
        }
        span_cap = std::max<std::size_t>(capacity, options.span_tokens);
        if (options.nano_expert_device >= 0) {
            if (!model.nano() || devices.size() != 1 || devices.front()->device == options.nano_expert_device ||
                !options.overlap_nano_experts || !options.paired_verification || !options.four_row_verification ||
                options.expert_swaps_per_token || options.nano_fp4_terms || c.moe.latent != 768 || c.moe.width != 4096) {
                throw std::invalid_argument("Nano offload requires one distinct dense device and fixed four-row verification");
            }
            const DeviceGuard guard(options.nano_expert_device);
            expert_context = std::make_unique<DeviceContext>(options.nano_expert_device);
            remote_experts = std::make_unique<Segment>();
            auto& r = *remote_experts;
            r.device = expert_context->device;
            r.stream = expert_context->stream;
            r.latent = zeroed(span_cap * c.moe.latent);
            r.accumulated = zeroed(span_cap * c.moe.latent);
            r.hidden_pairs = zeroed(capacity * c.moe.width);
            r.out_pairs = zeroed(capacity * c.moe.latent);
            r.pair_rows = zeroed(span_cap * c.moe.used);
            r.pair_weights = zeroed(span_cap * c.moe.used);
            r.slices = DeviceBuffer(2 * capacity * c.moe.used * sizeof(kernels::MatmatSlice));
            r.gather = DeviceBuffer((span_cap + capacity + 1) * sizeof(std::int32_t));
            r.tables.allocate(std::size_t{8} << 20);
            r.host_result.allocate(span_cap * c.moe.latent * sizeof(float));
        }
        if (devices.size() != model.segments().size()) {
            throw std::invalid_argument("Mistral 5 Program: one device context per model segment");
        }
        const auto& g = c.gdp;
        const std::size_t qk = std::size_t{g.qk_heads} * g.qk_head_dim, vv = std::size_t{g.v_heads} * g.v_head_dim;
        const std::size_t hidden = std::max<std::size_t>({c.dense_ffn_width, c.moe.width, c.hidden_size});
        const std::size_t picked = std::min<std::size_t>(options.max_context, c.index.top_k);
        picked_rows = picked;
        // Tokens per attention launch set: bounded by its two scratch tables (64 MiB each).
        attention_chunk = std::min<std::size_t>(
            capacity, std::max<std::size_t>(1, std::min((std::size_t{64} << 20) / (options.max_context * 4),
                                                        (std::size_t{64} << 20) / (c.attention.heads * picked * 4))));
        blocks.resize(c.blocks.size());
        block_segment.resize(c.blocks.size());
        segments.reserve(devices.size()), helpers.reserve(devices.size());
        for (std::size_t index = 0; index < devices.size(); ++index) {
            const auto& range = model.segments()[index];
            const DeviceGuard guard(range.device);
            Segment& s = segments.emplace_back();
            s.device   = range.device;
            s.index    = index;
            s.cache_budget = index < options.segment_cache_bytes.size() ? options.segment_cache_bytes[index]
                                                                        : options.expert_cache_bytes;
            s.stream   = devices[index]->stream;
            s.copy_stream = devices[index]->transfer_stream;
            if (!model.packed_matrices().empty()) {
                std::size_t scratch = 0, bytes = 0;
                for (const auto& [name, w] : model.packed_matrices()) {
                    if (w.device != s.device) continue;
                    scratch = std::max(scratch, kernels::mx8_input_size(w.cols));
                    if (name != "text/output_head") scratch = std::max(scratch, size_t(w.rows)*w.cols*2);
                    bytes += w.data.bytes;
                }
                if (range.end == c.blocks.size() && model.host_head().empty()) {
                    const auto& w = model.weight("text/output_head");
                    s.mx8_head = DeviceBuffer(kernels::mx8_size(w.n, w.k));
                    kernels::nano_mx8_pack(w.qdata, w.n, w.k, s.mx8_head.p, s.stream);
                    scratch = std::max(scratch, kernels::mx8_input_size(w.k));
                    CUDA_CHECK(cudaStreamSynchronize(s.stream));
                }
                if (scratch) s.mx8_input = DeviceBuffer(scratch);
                std::fprintf(stderr, "Nano MXFP8 device %d: %zu MiB blocks, %zu MiB scratch, %zu MiB head\n",
                             s.device, bytes >> 20, scratch >> 20, s.mx8_head.bytes >> 20);
            }
            const std::size_t cap = capacity; // tokens per forward: every per-token buffer holds `cap` rows
            s.residual = zeroed(span_cap * c.streams * c.hidden_size);
            for (DeviceBuffer* buffer : {&s.route, &s.x, &s.x2, &s.update, &s.update2}) {
                *buffer = zeroed(cap * c.hidden_size);
            }
            s.q = zeroed(cap * qk), s.qc = zeroed(cap * qk);
            s.k = zeroed(cap * g.householder * qk), s.kc = zeroed(cap * g.householder * qk);
            s.v = zeroed(cap * g.householder * vv), s.vc = zeroed(cap * g.householder * vv);
            s.decay = zeroed(cap * g.v_heads), s.beta = zeroed(cap * g.householder * g.v_heads);
            s.gate = zeroed(cap * vv), s.mixed = zeroed(cap * vv), s.normed = zeroed(cap * vv);
            s.hidden = zeroed(cap * hidden);
            // Span rows: a block's expert inputs and sums for every token of the span.
            s.latent = zeroed(span_cap * c.moe.latent), s.accumulated = zeroed(span_cap * c.moe.latent);
            s.expert_out      = zeroed(span_cap * c.moe.latent);
            s.router          = zeroed(cap * c.moe.experts);
            s.attention_query = zeroed(cap * c.attention.heads * c.attention.key_length);
            s.attention_mixed = zeroed(cap * c.attention.heads * c.attention.value_length);
            s.index_query     = zeroed(cap * c.index.heads * c.index.head_dim);
            s.index_key       = zeroed(cap * c.index.head_dim);
            s.row_key = zeroed(cap * c.attention.key_length), s.row_value = zeroed(cap * c.attention.value_length);
            s.row_index       = zeroed(cap * c.index.head_dim);
            s.index_weights   = zeroed(cap * c.index.heads);
            if (span_cap > 1 && c.moe.experts) {
                if (options.nano_fp4_terms) {
                    s.mma_scratch = DeviceBuffer(kernels::nano_mma_scratch(max_window()));
                }
                s.hidden_pairs = zeroed(cap * c.moe.width), s.out_pairs = zeroed(cap * c.moe.latent);
                s.pair_rows    = zeroed(span_cap * c.moe.used), s.pair_weights = zeroed(span_cap * c.moe.used);
                s.slices       = DeviceBuffer(2 * cap * c.moe.used * sizeof(kernels::MatmatSlice));
                s.gather       = DeviceBuffer((span_cap + cap + 1) * sizeof(std::int32_t));
            }
            s.scores          = zeroed(attention_chunk * options.max_context);
            s.scratch         = zeroed(attention_chunk * c.attention.heads * picked);
            s.selected        = zeroed(attention_chunk * picked);
            s.logits          = zeroed(index + 1 == devices.size() ? c.vocab_size : 1);
            if (options.paired_verification && index + 1 == devices.size()) {
                picks = DeviceBuffer(4 * sizeof(int));
                pair_logits = DeviceBuffer(max_window() * c.vocab_size * sizeof(float));
                pair_inputs.allocate(max_window() * (c.moe.latent + c.moe.experts) * sizeof(float));
                pair_outputs.allocate(max_window() * c.moe.latent * sizeof(float));
            }
            for (std::uint32_t block = range.begin; block < range.end; ++block) {
                block_segment[block] = index;
                BlockState& b = blocks[block];
                if (c.blocks[block].mixer == Mixer::Gdp) {
                    b.state         = zeroed(std::size_t{g.v_heads} * g.qk_head_dim * g.v_head_dim);
                    b.query_history = zeroed((g.conv_kernel - 1) * qk);
                    b.key_history   = zeroed((g.conv_kernel - 1) * g.householder * qk);
                    b.value_history = zeroed((g.conv_kernel - 1) * g.householder * vv);
                    if (options.paired_verification) {
                        b.after_first = DeviceBuffer((max_window() - 1) * (b.state.bytes + b.query_history.bytes + b.key_history.bytes + b.value_history.bytes));
                    }
                } else if (c.blocks[block].mixer == Mixer::Attention) {
                    const auto cache = [&](size_t dim) {
                        const size_t rows = options.max_context;
                        if (options.int8_caches) return zeroed(rows * (dim + sizeof(float)) / sizeof(float));
                        return zeroed((options.half_caches ? (rows + 1) / 2 : rows) * dim);
                    };
                    b.keys = cache(c.attention.key_length);
                    b.values = cache(c.attention.value_length);
                    b.index_keys = cache(c.index.head_dim);
                }
            }
            // The expert cache comes last, so "all free" sees what the context already took.
            if (c.moe.experts && (model.nano() || model.storage().expert_bytes())) {
                if (capacity > 1 && options.host_experts) {
                    Segment& h = helpers.emplace_back();
                    h.device = range.device, h.index = index;
                    CUDA_CHECK(cudaStreamCreateWithFlags(&h.stream, cudaStreamNonBlocking));
                    h.own_stream  = true;
                    h.copy_stream = devices[index]->transfer_stream;
                    h.lock        = std::make_unique<std::mutex>();
                    h.transient   = DeviceBuffer(kTransientFrames * slot_bytes());
                    h.latent = zeroed(span_cap * c.moe.latent), h.accumulated = zeroed(span_cap * c.moe.latent);
                    h.hidden_pairs = zeroed(cap * c.moe.width), h.out_pairs = zeroed(cap * c.moe.latent);
                    h.pair_rows = zeroed(span_cap * c.moe.used), h.pair_weights = zeroed(span_cap * c.moe.used);
                    h.slices = DeviceBuffer(2 * cap * c.moe.used * sizeof(kernels::MatmatSlice));
                    h.gather = DeviceBuffer((span_cap + cap + 1) * sizeof(std::int32_t));
                    h.tables.allocate(std::size_t{8} << 20);
                    for (cudaEvent_t* event : {&h.kernels_done[0], &h.kernels_done[1], &h.copy_done[0], &h.copy_done[1]}) {
                        CUDA_CHECK(cudaEventCreateWithFlags(event, cudaEventDisableTiming));
                    }
                }
                if (capacity > 1) {
                    s.tables.allocate(std::size_t{8} << 20);
                    for (cudaEvent_t* event : {&s.kernels_done[0], &s.kernels_done[1], &s.copy_done[0], &s.copy_done[1]}) {
                        CUDA_CHECK(cudaEventCreateWithFlags(event, cudaEventDisableTiming));
                    }
                }
                const DeviceGuard cache_guard(remote_experts ? remote_experts->device : s.device);
                if (s.cache_budget == ProgramOptions::kAllFree) {
                    std::size_t free_bytes = 0, total_bytes = 0;
                    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
                    const std::uint64_t reserve = index < options.segment_reserve_bytes.size()
                                                      ? options.segment_reserve_bytes[index] : (1ULL << 30);
                    s.cache_budget = free_bytes > reserve ? free_bytes - reserve : 0;
                }
                std::size_t slots = s.cache_budget / slot_bytes();
                if (!options.fixed_slots.empty()) {
                    if (options.fixed_slots.size()!=devices.size() || options.fixed_slots[index]>slots) {
                        throw std::runtime_error("fixed expert slots exceed available VRAM after reserve");
                    }
                    slots = options.fixed_slots[index];
                }
                if (slots) { s.pool = DeviceBuffer(slots * slot_bytes()); }
                if (remote_experts && options.nano_local_cache) {
                    const DeviceGuard local(s.device);
                    s.local_sum = zeroed(max_window() * c.moe.latent);
                    if (options.nano_kv_slots) {
                        for (auto& b : blocks) {
                            if (!b.keys.p) continue;
                            for (auto* cache : {&b.keys, &b.values, &b.index_keys}) {
                                const size_t stride = (cache == &b.index_keys ? c.index.head_dim : c.attention.key_length) + sizeof(float);
                                append_kv_slots(s.kv_slots, static_cast<std::byte*>(cache->p), cache->bytes, stride, slot_bytes());
                            }
                        }
                        rank_kv_slots(s.kv_slots, options.nano_kv_slots);
                        s.local_begin = slots;
                        slots += s.kv_slots.size();
                        scratch0.counters.borrowed_slots = s.kv_slots.size();
                        std::fprintf(stderr, "Nano borrowed KV slots: %zu on device %d\n", s.kv_slots.size(), s.device);
                    } else {
                        size_t free_bytes = 0, total = 0;
                        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total));
                        constexpr size_t reserve = size_t(2) << 30;
                        size_t extra = free_bytes > reserve ? (free_bytes - reserve) / slot_bytes() : 0;
                        if (options.nano_local_limit) {
                            if (options.nano_local_limit > extra)
                                throw std::runtime_error("requested Nano local slots exceed available VRAM after reserve");
                            extra = options.nano_local_limit;
                        }
                        if (extra) {
                            s.local_pool = DeviceBuffer(extra * slot_bytes());
                            s.local_begin = slots;
                            slots += extra;
                            std::fprintf(stderr, "Nano local experts: %zu slots on device %d\n", extra, s.device);
                        }
                    }
                }
                if (options.nano_stripe_cache && s.local_pool.p) {
                    // Distribute the frequency-ranked list in proportion to capacity.
                    // Identical resident set. Only the GPU serving each slot changes.
                    const size_t extra = slots - s.local_begin;
                    size_t remote = 0, local = 0;
                    for (size_t rank = 0; rank < slots; ++rank) {
                        const bool on_dense = (rank+1) * extra / slots > local;
                        s.free_slots.push_back(on_dense ? s.local_begin + local++ : remote++);
                    }
                    std::reverse(s.free_slots.begin(), s.free_slots.end());
                } else {
                    for (std::size_t slot = slots; slot-- > 0;) { s.free_slots.push_back(slot); }
                }
                P().counters.device_cache_bytes += slots * slot_bytes();
            }
        }
        route_counts.assign(c.blocks.size() * std::size_t{c.moe.experts}, 0);
        heat.assign(route_counts.size(), 0.0F);
        if (!model.nano()) { files.emplace_back(model.storage().file_path(0)); }
        if (options.host_experts) { options.cpu_experts = true; }
        if (options.cpu_experts && c.moe.experts) {
            if (!cpu::available()) { throw std::runtime_error("Mistral 5 Program: CPU experts need AVX2/FMA/F16C"); }
            for (Scratch* scratch : {&scratch0, &scratch1}) {
                scratch->lane = std::make_unique<cpu::ExpertLane>(c.moe.latent, c.moe.width, c.moe.clamp_scale, c.moe.used);
            }
        }
        if (options.host_experts && c.moe.experts) { build_residency(); }
    }

    std::vector<float> prefix_heat;
    std::vector<std::uint32_t> prefix_counts;
    std::uint64_t heat_tokens = 0, prefix_heat_tokens = 0;
    bool prefix_valid = false;
    std::uint32_t prefix_position = 0;

    void reserve_rows(size_t rows) {
        if (rows > options.max_context) throw std::out_of_range("KV reservation exceeds context");
        if (!options.nano_kv_slots) return;
        auto& s = segments.front();
        // Only single-segment Nano may borrow. Fence both streams before
        // reassignment, including work left queued by an earlier exception.
        if (s.kv_slots.empty() || rows <= s.kv_slots.back().safe_rows) return;
        const DeviceGuard guard(s.device);
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        CUDA_CHECK(cudaStreamSynchronize(s.copy_stream));
        reserve_kv_rows(s.kv_slots, rows, [&](const KvExpertSlot& slot) {
            const auto key = s.slot_owner.back();
            if (key != ~0ULL) {
                place[key >> 32][std::uint32_t(key)] = slot.backup;
                scratch0.counters.device_expert_bytes -= frame_up + frame_down;
            }
            scratch0.counters.device_cache_bytes -= slot_bytes();
            s.slot_owner.pop_back();
            --scratch0.counters.borrowed_slots;
        });
    }

    void transfer_prefix(bool restore) {
        if (options.expert_swaps_per_token || !options.host_experts || (restore && !prefix_valid)) {
            throw std::logic_error("prefix checkpoint requires fixed host experts and a saved prefix to restore");
        }
        if (!restore) { prefix_valid = false; }
        for (auto& segment : segments) {
            const DeviceGuard guard(segment.device);
            const auto& range = model.segments()[segment.index];
            for (auto i = range.begin; i < range.end; ++i) {
                auto& b = blocks[i];
                if (!b.state.bytes) { continue; }
                if (!restore) {
                    b.prefix.resize(b.state.bytes + b.query_history.bytes + b.key_history.bytes + b.value_history.bytes);
                }
                std::size_t offset = 0;
                for (auto* buf : {&b.state, &b.query_history, &b.key_history, &b.value_history}) {
                    if (!buf->bytes) { continue; }
                    void* host = b.prefix.data() + offset;
                    CUDA_CHECK(cudaMemcpyAsync(restore ? buf->p : host, restore ? host : buf->p, buf->bytes,
                                               restore ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, segment.stream));
                    offset += buf->bytes;
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(segment.stream));
        }
        if (restore) {
            heat = prefix_heat;
            route_counts = prefix_counts;
            heat_tokens = prefix_heat_tokens;
            context_position = prefix_position;
            scratch0.routed.clear();
            scratch0.routed_blocks.clear();
        } else {
            prefix_heat = heat;
            prefix_counts = route_counts;
            prefix_heat_tokens = heat_tokens;
            prefix_position = context_position;
            prefix_valid = true;
        }
    }

    void reset() {
        prefix_valid = false;
        for (std::size_t block = 0; block < blocks.size(); ++block) {
            const DeviceGuard guard(segments[block_segment[block]].device);
            BlockState& b = blocks[block];
            for (DeviceBuffer* buffer : {&b.state, &b.query_history, &b.key_history, &b.value_history}) {
                if (buffer->p) { buffer->fill(0); }
            }
        }
        context_position = 0;
    }


    void project(Segment& s, const std::string& name, float* input, float* output) {
        if (!model.packed_matrices().empty()) {
            const auto it = model.packed_matrices().find(name);
            if (it != model.packed_matrices().end()) {
                const auto& w = it->second;
                if (P().T <= 4) {
                    kernels::nano_mx8(w.data.p, w.rows, w.cols, input, output, P().T, s.mx8_input.p, s.stream);
                } else {
                    if (name == "text/output_head") throw std::logic_error("oversize output window");
                    kernels::nano_mx8_unpack(w.data.p, w.rows, w.cols, s.mx8_input.p, s.stream);
                    kernels::nano_dense(s.mx8_input.p, w.rows, w.cols, input, output, P().T, s.stream,
                                        options.tensor_prefill && (tc_parts & 1));
                }
                return;
            }
        }
        project(s, model.weight(name), input, output, name.substr(name.rfind('/') + 1).c_str());
    }

    // output[t] = W input[rows ? rows[t] : t] for `tokens` tokens (the forward's T by default).
    void project(Segment& s, const Weight& weight, float* input, float* output, const char* kind = "expert",
                 const std::int32_t* rows = nullptr, int tokens = -1) {
        if (tokens < 0) { tokens = P().T; }
        const auto run = [&] {
            const void* data = weight.qdata ? weight.qdata : weight.payload;
            if (weight.qtype == QType::BF16 && !rows) {
                if (s.mx8_head.p && tokens <= 4 && data == model.weight("text/output_head").qdata) {
                    kernels::nano_mx8(s.mx8_head.p, weight.n, weight.k, input, output, tokens, s.mx8_input.p, s.stream);
                    return;
                }
                kernels::nano_dense(data, weight.n, weight.k, input, output, tokens, s.stream, options.tensor_prefill && (tc_parts & 1));
            } else if (verifying && tokens >= 2 && !rows) {
                if (weight.qtype == QType::GGUF_Q8_0 && tokens == 2) {
                    kernels::matvec_q8_0_pair(data, weight.n, weight.k, input, output, s.stream);
                } else {
                    for (int i = 0; i < tokens; ++i) {
                        project(s, weight, input + i * weight.k, output + i * weight.n, kind, nullptr, 1);
                    }
                }
            } else if (tokens > 1 || rows) {
                kernels::matmat(weight.qtype, data, static_cast<int>(weight.n), static_cast<int>(weight.k), input,
                                weight.k, rows, output, weight.n, tokens, s.stream,
                                options.tensor_prefill && tokens >= 4 && (tc_parts & 1));
            } else if (options.fast_matvec && weight.qtype == QType::GGUF_Q8_0 && weight.k % 32 == 0) {
                const auto kernel = decode.candidate_q8 ? kernels::matvec_q8_0_candidate : decode.short_tiles ? kernels::matvec_q8_0_short : kernels::matvec_q8_0;
                kernel(data, weight.n, weight.k, input, output, s.stream);
            } else if (options.fast_matvec && weight.qtype == QType::FP32) {
                kernels::matvec_fp32(static_cast<const float*>(data), weight.n, weight.k, input, output, s.stream);
            } else if (options.fast_matvec && weight.qtype == QType::GGUF_IQ2_XXS && weight.k % 256 == 0) {
                kernels::matvec_iq2_xxs(data, weight.n, weight.k, input, output, s.stream);
            } else if (options.fast_matvec && weight.qtype == QType::GGUF_Q2_K && weight.k % 256 == 0) {
                kernels::matvec_q2_k(data, weight.n, weight.k, input, output, s.stream);
            } else {
                // ops::projection_fp32 is not ordered against the kernels queued on this stream:
                // on the real model, running it without these waits made results vary from run
                // to run (up to 30% on a hidden state); with them they match the FP64 reference
                // to 3e-6. Costs one wait per call; the model-owned kernels above need none.
                const Tensor x(input, DType::FP32, {weight.k, 1});
                Tensor out(output, DType::FP32, {weight.n, 1});
                CUDA_CHECK(cudaStreamSynchronize(s.stream));
                ops::projection_fp32(x, weight, out, s.stream);
                CUDA_CHECK(cudaStreamSynchronize(s.stream));
            }
        };
        if (!options.profile) {
            run();
            return;
        }
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        const auto start = std::chrono::steady_clock::now();
        run();
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        auto& entry = P().profile[kind];
        entry.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        ++entry.second;
    }

    void read(Segment& s, DeviceBuffer& residual, const std::string& read_id, const std::string& gain, float* out) {
        kernels::wide_read_rms(floats(residual) + P().chunk_off * c.streams * c.hidden_size, static_cast<int>(c.streams), static_cast<int>(c.hidden_size),
                               model.host(read_id).data(), model.values(gain), c.rms_norm_eps, out, P().T, s.stream);
    }

    void write(Segment& s, float* update, const std::string& prefix) {
        kernels::wide_write(floats(s.residual) + P().chunk_off * c.streams * c.hidden_size, static_cast<int>(c.streams), static_cast<int>(c.hidden_size), update,
                            model.host(prefix + "_write").data(), model.host(prefix + "_retain").data(),
                            c.max_forget, P().T, s.stream);
    }

    void to_host(Segment& s, const float* source, std::size_t count) {
        P().host.resize(count);
        CUDA_CHECK(cudaMemcpyAsync(P().host.data(), source, count * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
    }

    // Row 1 may be rejected. Checkpoint only recurrent state after row 0;
    // uncommitted KV rows are hidden by the context cursor and overwritten.
    void restore_checkpoint(BlockState& b, DeviceBuffer& buffer, std::size_t offset, cudaStream_t stream) {
        if (!buffer.bytes) { return; }
        void* copy = static_cast<std::byte*>(b.after_first.p) + offset;
        CUDA_CHECK(cudaMemcpyAsync(buffer.p, copy, buffer.bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }

    void gdp(Segment& s, std::size_t block, const std::string& base) {
        const auto& g       = c.gdp;
        const std::string p = base + "gdp/";
        BlockState& b       = blocks[block];
        const int qk = static_cast<int>(g.qk_heads * g.qk_head_dim), vv = static_cast<int>(g.v_heads * g.v_head_dim);
        const int steps = static_cast<int>(g.householder), kernel = static_cast<int>(g.conv_kernel);
        project(s, p + "query", floats(s.x), floats(s.q));
        project(s, p + "key", floats(s.x), floats(s.k));
        project(s, p + "value", floats(s.x), floats(s.v));
        project(s, p + "decay", floats(s.x), floats(s.decay));
        project(s, p + "beta", floats(s.x), floats(s.beta));
        project(s, p + "gate", floats(s.x), floats(s.gate));
        const int stride = verifying ? static_cast<int>(b.after_first.bytes / (max_window() - 1) / sizeof(float)) : 0;
        std::size_t offset = b.state.bytes;
        const auto conv = [&](DeviceBuffer& history, DeviceBuffer& input, const char* name, int channels, DeviceBuffer& output) {
            const float* taps = model.values(p + name);
            auto* snapshot = verifying ? reinterpret_cast<float*>(static_cast<std::byte*>(b.after_first.p) + offset) : nullptr;
            kernels::conv_silu(floats(history), floats(input), taps, channels, kernel, floats(output), P().T, s.stream, snapshot, stride);
            offset += history.bytes;
        };
        conv(b.query_history, s.q, "query_conv", qk, s.qc);
        conv(b.key_history, s.k, "key_conv", steps * qk, s.kc);
        conv(b.value_history, s.v, "value_conv", steps * vv, s.vc);
        // A verified row must use the same reduction tree as serial decode.
        const int heads = static_cast<int>(g.qk_heads);
        kernels::l2_normalize_rows(floats(s.qc), heads * P().T, static_cast<int>(g.qk_head_dim),
                                   static_cast<float>(1.0 / std::sqrt(static_cast<double>(g.qk_head_dim))), s.stream,
                                   verifying ? heads : 0);
        kernels::l2_normalize_rows(floats(s.kc), heads * steps * P().T, static_cast<int>(g.qk_head_dim),
                                   1.0F, s.stream, verifying ? heads * steps : 0);
        const kernels::GdpGeometry geometry{static_cast<int>(g.v_heads), static_cast<int>(g.qk_head_dim),
                                            static_cast<int>(g.v_head_dim), steps, g.decay_lower_bound, model.nano() && g.qk_head_dim == 128};
        kernels::gdp_update(geometry, floats(b.state), floats(s.qc), floats(s.kc), floats(s.vc), floats(s.decay),
                            floats(s.beta), model.values(p + "a_log"), model.values(p + "dt_bias"), floats(s.mixed),
                            P().T, s.stream, verifying ? floats(b.after_first) : nullptr, stride);
        kernels::silu_gate(floats(s.mixed), floats(s.gate), vv * P().T, s.stream);
        kernels::group_rms(floats(s.mixed), model.values(p + "output_norm"), vv, heads, c.rms_norm_eps,
                           floats(s.normed), P().T, s.stream, verifying);
        project(s, p + "output", floats(s.normed), floats(s.update));
    }

    void attention(Segment& s, std::size_t block, const std::string& base) {
        const auto& a       = c.attention;
        const auto& x       = c.index;
        const std::string p = base + "attention/";
        BlockState& b       = blocks[block];
        const std::size_t row = P().position;
        const bool half = options.half_caches;
        // The T new cache rows are written directly in FP32, or through FP32 scratch rows as FP16.
        const auto row_of = [&](DeviceBuffer& cache, std::size_t length) {
            return static_cast<std::byte*>(cache.p) + row * length * (half ? 2 : 4);
        };
        const auto keep = [&](DeviceBuffer& scratch, DeviceBuffer& cache, std::size_t length) {
            if (options.int8_caches) {
                auto* dst = static_cast<std::byte*>(cache.p) + size_t(row) * (length + sizeof(float));
                kernels::store_int8(floats(scratch), dst, static_cast<int>(length), P().T, s.stream);
            } else if (half) {
                kernels::store_half(floats(scratch), row_of(cache, length), static_cast<int>(length) * P().T, s.stream);
            }
        };
        const auto target = [&](DeviceBuffer& scratch, DeviceBuffer& cache, std::size_t length) {
            return (half || options.int8_caches) ? floats(scratch) : reinterpret_cast<float*>(row_of(cache, length));
        };
        project(s, p + "query", floats(s.x), floats(s.attention_query));
        project(s, p + "key", floats(s.x), target(s.row_key, b.keys, a.key_length));
        keep(s.row_key, b.keys, a.key_length);
        project(s, p + "value", floats(s.x), target(s.row_value, b.values, a.value_length));
        keep(s.row_value, b.values, a.value_length);
        kernels::layer_norm(floats(s.x), model.values(p + "index/query_norm"), model.values(p + "index/query_norm_bias"),
                            static_cast<int>(c.hidden_size), 1e-6F, floats(s.x2), P().T, s.stream);
        project(s, p + "index/query", floats(s.x2), floats(s.index_query));
        project(s, p + "index/key", floats(s.x), floats(s.index_key));
        kernels::layer_norm(floats(s.index_key), model.values(p + "index/key_norm"),
                            model.values(p + "index/key_norm_bias"), static_cast<int>(x.head_dim), 1e-6F,
                            target(s.row_index, b.index_keys, x.head_dim), P().T, s.stream);
        keep(s.row_index, b.index_keys, x.head_dim);
        const bool indexed = P().position + static_cast<std::uint32_t>(P().T) > x.top_k;
        if (indexed) { project(s, p + "index/weights", floats(s.x), floats(s.index_weights)); }
        // Each token attends to the rows up to its own; a few launches serve a chunk of tokens.
        kernels::AttentionBatch batch;
        batch.keys = b.keys.p, batch.values = b.values.p, batch.index_keys = b.index_keys.p, batch.half = half;
        batch.int8 = options.int8_caches;
        batch.nano_window = model.nano() && P().T <= 4;
        batch.tensor = !verifying && options.tensor_prefill && P().T >= 4 && (tc_parts & 4);
        batch.heads = static_cast<int>(a.heads), batch.key_dim = static_cast<int>(a.key_length);
        batch.value_dim = static_cast<int>(a.value_length), batch.index_heads = static_cast<int>(x.heads);
        batch.index_dim = static_cast<int>(x.head_dim), batch.top_k = static_cast<int>(picked_rows);
        batch.scale       = static_cast<float>(1.0 / std::sqrt(static_cast<double>(a.key_length)));
        batch.index_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(x.head_dim) * x.heads));
        batch.index_scores = floats(s.scores), batch.index_pitch = static_cast<long long>(options.max_context);
        batch.selected = static_cast<std::int32_t*>(s.selected.p), batch.scores = floats(s.scratch);
        const std::size_t query_size = std::size_t{a.heads} * a.key_length, mixed_size = std::size_t{a.heads} * a.value_length;
        for (int t = 0; t < P().T; t += static_cast<int>(attention_chunk)) {
            batch.tokens        = std::min(P().T - t, static_cast<int>(attention_chunk));
            batch.first_count   = static_cast<int>(P().position) + t + 1;
            batch.queries       = floats(s.attention_query) + t * query_size;
            batch.index_queries = floats(s.index_query) + std::size_t(t) * x.heads * x.head_dim;
            batch.index_weights = floats(s.index_weights) + std::size_t(t) * x.heads;
            batch.out           = floats(s.attention_mixed) + t * mixed_size;
            kernels::attention_tokens(batch, s.stream);
        }
        project(s, p + "output", floats(s.attention_mixed), floats(s.update));
    }

    StoredExpert stored_expert(std::uint32_t block, std::uint32_t id) const {
        if (!model.nano()) { return model.storage().expert(block, id); }
        return nano_expert_layout();
    }

    std::size_t up_bytes() const { return (stored_expert(first_moe(), 0).up.bytes + 255) / 256 * 256; }
    std::size_t slot_bytes() const {
        return up_bytes() + (stored_expert(first_moe(), 0).down.bytes + 255) / 256 * 256;
    }
    std::uint32_t first_moe() const {
        for (std::uint32_t block = 0; block < c.blocks.size(); ++block) {
            if (c.blocks[block].ffn == Ffn::Moe) { return block; }
        }
        throw std::logic_error("Mistral 5 Program: no MoE block");
    }

    const std::byte* mapped(const StoredMatrix& matrix) const {
        const auto bytes = files.at(matrix.file).mapped_bytes();
        if (matrix.offset + matrix.bytes > bytes.size()) {
            throw std::runtime_error("Mistral 5 Program: an expert lies past the end of the GGUF");
        }
        return bytes.data() + matrix.offset;
    }

    // The device copy of an expert, or null when it must run on the CPU (host tier on, the
    // segment's cache full, and the storage is one the CPU lane reads).
    ResidentExpert* expert(Segment& s, std::uint32_t block, std::uint32_t id) {
        if (!place.empty()) {
            if (const std::int32_t at = place[block][id]; at >= 0) {
                ++P().counters.expert_hits;
                return &s.entries[static_cast<std::size_t>(at)];
            }
            ++P().counters.cpu_experts;
            return nullptr;
        }
        const std::uint64_t key = (static_cast<std::uint64_t>(block) << 32) | id;
        if (const auto found = s.cached.find(key); found != s.cached.end()) {
            s.cache.splice(s.cache.begin(), s.cache, found->second);
            ++P().counters.expert_hits;
            return &s.cache.front().second;
        }
        const StoredExpert stored = stored_expert(block, id);
        if (P().lane && s.free_slots.empty() &&
            cpu::expert_format(stored.up.format) && cpu::expert_format(stored.down.format)) {
            ++P().counters.cpu_experts;
            return nullptr;
        }
        ++P().counters.expert_misses;
        if (s.free_slots.empty()) {
            if (s.cache.empty()) { throw std::runtime_error("Mistral 5 Program: the device expert cache holds no expert"); }
            // Queued kernels may still read the victim: finish them before reusing its slot.
            CUDA_CHECK(cudaStreamSynchronize(s.stream));
            s.free_slots.push_back(s.cache.back().second.slot);
            s.cached.erase(s.cache.back().first);
            s.cache.pop_back();
        }
        const std::size_t slot = s.free_slots.back();
        s.free_slots.pop_back();
        auto* base = static_cast<std::byte*>(s.pool.p) + slot * slot_bytes();
        const auto load = [&](const StoredMatrix& matrix, std::byte* target) {
            CUDA_CHECK(cudaMemcpyAsync(target, mapped(matrix), matrix.bytes, cudaMemcpyHostToDevice, s.stream));
            P().counters.expert_bytes_read += matrix.bytes;
            return target;
        };
        s.cache.emplace_front(key, ResidentExpert{});
        ResidentExpert& entry = s.cache.front().second;
        entry.slot            = slot;
        entry.up              = make_weight(stored.up, load(stored.up, base), entry.up_parent);
        entry.down            = make_weight(stored.down, load(stored.down, base + up_bytes()), entry.down_parent);
        entry.bytes           = stored.bytes();
        s.cached[key] = s.cache.begin();
        return &entry;
    }


    DecodeOptions decode;
    int max_window() const { return options.four_row_verification ? 4 : 2; }
    bool verifying = false;
    DeviceBuffer pair_logits, picks;
    bool pick_only = false;
    int picked[4]{};
    std::vector<float> pair_hidden_host, pair_logits_host;
    std::array<std::vector<cpu::ExpertView>, 4> pair_cpu;
    PinnedBuffer pair_inputs, pair_outputs;
    PinnedBuffer router_readback;
    // A single outstanding window. Stay awake between adjacent layers, then
    // park during prefill, long serial checks or idle time.
    class ActiveLane {
        enum State : unsigned { idle, running, done, stop };
        alignas(64) std::atomic<unsigned> state{idle};
        std::function<double()> body;
        std::exception_ptr failure;
        double elapsed = 0;
        std::thread thread;
        void loop() {
            for (;;) {
                if (state.load(std::memory_order_acquire) == stop) return;
                if (state.load(std::memory_order_acquire) == running) {
                    try { elapsed = body(); }
                    catch (...) { failure = std::current_exception(); }
                    state.store(done, std::memory_order_release);
                    state.notify_one();
                }
                const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
                for (;;) {
                    const unsigned seen = state.load(std::memory_order_acquire);
                    if (seen == running || seen == stop) break;
                    if (std::chrono::steady_clock::now() >= until) state.wait(seen, std::memory_order_acquire);
                    else _mm_pause();
                }
            }
        }
    public:
        ActiveLane() : thread([this] { loop(); }) {}
        ~ActiveLane() {
            state.store(stop, std::memory_order_release);
            state.notify_one();
            thread.join();
        }
        void submit(std::function<double()> work) {
            body = std::move(work);
            failure = {};
            state.store(running, std::memory_order_release);
            state.notify_one();
        }
        void wait() const {
            for (int i = 0; i < 8192; ++i) {
                if (state.load(std::memory_order_acquire) == done) return;
                _mm_pause();
            }
            state.wait(running, std::memory_order_acquire);
        }
        double get() const {
            wait();
            if (failure) std::rethrow_exception(failure);
            return elapsed;
        }
    };
    std::unique_ptr<ActiveLane> active_lane, remote_lane;
    kernels::DecodeExperts remote_jobs[4]{};
    // Keep host views alive even if a CUDA call throws between dispatch and join.
    struct LaneJob {
        std::future<double> result;
        ActiveLane* active = nullptr;
        ActiveLane* remote = nullptr;
        ~LaneJob() {
            if (remote) remote->wait();
            if (active) active->wait();
            if (result.valid()) result.wait();
        }
    };
    double run_lane() {
        const auto start = std::chrono::steady_clock::now();
        scratch0.lane->run(scratch0.on_cpu, scratch0.host_latent.data(), scratch0.host_accumulated.data(), options.cpu_workers);
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    // Stream intervals include any idle time between submissions. Resolve them
    // only at the existing end-of-segment synchronization.
    void stamp(Segment& s, const char* phase) {
        if (!decode.events) { return; }
        if (s.stamps.size() == s.phases.size()) {
            cudaEvent_t event{};
            CUDA_CHECK(cudaEventCreate(&event));
            s.stamps.push_back(event);
        }
        CUDA_CHECK(cudaEventRecord(s.stamps[s.phases.size()], s.stream));
        s.phases.push_back(phase);
    }
    void resolve(Segment& s) {
        if (!decode.events) { return; }
        for (std::size_t i = 1; i < s.phases.size(); ++i) {
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, s.stamps[i - 1], s.stamps[i]));
            auto& row = P().profile["gpu " + std::to_string(s.device) + " " + s.phases[i]];
            row.first += ms * 1e-3;
            ++row.second;
        }
        s.phases.clear();
    }

    // Routing and the routed experts depend only on the block entry (s.route), not on the mixer:
    // this runs first, so the mixer's kernels are queued behind the device experts and the GPU
    // works through them while moe_finish computes the host experts on the CPU.
    template<class MixerWork>
    void moe_route(Segment& s, std::size_t block, const std::string& base, MixerWork&& independent) {
        const auto& m       = c.moe;
        const std::string p = base + "moe/";
        const auto b        = static_cast<std::uint32_t>(block);
        project(s, p + "router", floats(s.route), floats(s.router));
        project(s, p + "latent_down", floats(s.route), floats(s.latent));
        const auto wait_start = std::chrono::steady_clock::now();
        const auto latent_bytes = std::size_t{m.latent} * sizeof(float);
        const auto router_bytes = std::size_t{m.experts} * sizeof(float);
        if (decode.fast_router && !router_readback.p) { router_readback.allocate(latent_bytes + router_bytes); }
        if (P().lane) {
            P().host_latent.resize(m.latent);
            void* dest = decode.fast_router ? static_cast<void*>(router_readback.p) : P().host_latent.data();
            CUDA_CHECK(cudaMemcpyAsync(dest, s.latent.p, latent_bytes, cudaMemcpyDeviceToHost, s.stream));
            cpu::prepare(options.cpu_workers);
        }
        if (decode.fast_router) {
            CUDA_CHECK(cudaMemcpyAsync(router_readback.p + latent_bytes, s.router.p, router_bytes, cudaMemcpyDeviceToHost, s.stream));
            stamp(s, "route");
            if (decode.early_mixer) {
                if (!s.route_ready) { CUDA_CHECK(cudaEventCreateWithFlags(&s.route_ready, cudaEventDisableTiming)); }
                CUDA_CHECK(cudaEventRecord(s.route_ready, s.stream));
                independent();
                CUDA_CHECK(cudaEventSynchronize(s.route_ready));
            } else {
                CUDA_CHECK(cudaStreamSynchronize(s.stream));
            }
            P().host.resize(m.experts);
            std::memcpy(P().host.data(), router_readback.p + latent_bytes, router_bytes);
            if (P().lane) { std::memcpy(P().host_latent.data(), router_readback.p, latent_bytes); }
        } else {
            to_host(s, floats(s.router), m.experts);
        }
        P().counters.route_wait_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start).count();
        if (!decode.fast_router) { stamp(s, "route"); }
        route_row(s, b, p, P().host.data(), floats(s.latent), floats(s.accumulated));
    }

    // The pinned router input is ready when CPU selection completes. The next
    // router readback is ordered after consumption of the previous result.
    void send_experts(const kernels::DecodeExperts* jobs, int n, const void* input) {
        auto& r = *remote_experts;
        const DeviceGuard guard(r.device);
        const auto& m = c.moe;
        const size_t bytes = size_t(n) * m.latent * sizeof(float);
        const bool mapped = decode.mapped_experts && verifying;
        if (mapped && decode.graph_experts) {
            const size_t table = n * sizeof(kernels::DecodeExperts);
            if (!r.staged.p) r.staged.allocate(4 * sizeof(kernels::DecodeExperts));
            if (r.slices.bytes < table || input != pair_inputs.p) throw std::logic_error("invalid expert graph buffers");
            int most = 0;
            for (int i = 0; i < n; ++i) {
                if (!jobs[i].nano || jobs[i].count < 0 || jobs[i].count > kernels::DecodeExperts::limit)
                    throw std::logic_error("invalid Nano graph job");
                most = std::max(most, jobs[i].count);
            }
            // The previous remote stream was joined before this table can be reused.
            std::memcpy(r.staged.p, jobs, table);
            run_graph(r, most, n, [&] {
                upload_pinned(r.latent.p, input, bytes, r.stream);
                upload_pinned(r.slices.p, r.staged.p, table, r.stream);
                kernels::nano_device_jobs(static_cast<const kernels::DecodeExperts*>(r.slices.p), n, most, m.clamp_scale,
                                           floats(r.latent), floats(r.hidden_pairs), floats(r.out_pairs),
                                           reinterpret_cast<float*>(r.host_result.p), r.stream);
            });
            return;
        }
        if (mapped) upload_pinned(r.latent.p, input, bytes, r.stream);
        else CUDA_CHECK(cudaMemcpyAsync(r.latent.p, input, bytes, cudaMemcpyHostToDevice, r.stream));
        kernels::decode_nano_window(jobs, n, m.latent, m.width, m.clamp_scale, floats(r.latent),
                                    floats(r.hidden_pairs), floats(r.out_pairs),
                                    mapped ? reinterpret_cast<float*>(r.host_result.p) : floats(r.accumulated), r.stream, nullptr, 0);
        if (!mapped) CUDA_CHECK(cudaMemcpyAsync(r.host_result.p, r.accumulated.p, bytes, cudaMemcpyDeviceToHost, r.stream));
        if (decode.flush_experts && verifying) {
            const auto status = cudaStreamQuery(r.stream);
            if (status != cudaErrorNotReady) CUDA_CHECK(status);
        }
    }

    void receive_experts(Segment& s, float* dst, size_t bytes) {
        auto& r = *remote_experts;
        {
            const DeviceGuard guard(r.device);
            CUDA_CHECK(cudaStreamSynchronize(r.stream));
        }
        if (decode.mapped_experts && verifying) upload_pinned(dst, r.host_result.p, bytes, s.stream);
        else CUDA_CHECK(cudaMemcpyAsync(dst, r.host_result.p, bytes, cudaMemcpyHostToDevice, s.stream));
    }

    void launch_local(Segment& s, const kernels::DecodeExperts* jobs, int n) {
        const auto& m = c.moe;
        s.local_active = std::any_of(jobs, jobs+n, [](const auto& job) { return job.count > 0; });
        if (!s.local_active) return;
        kernels::decode_nano_window(jobs, n, m.latent, m.width, m.clamp_scale, floats(s.latent),
                                    floats(s.hidden_pairs), floats(s.out_pairs), floats(s.local_sum), s.copy_stream);
        CUDA_CHECK(cudaEventRecord(s.copy_done[0], s.copy_stream));
    }

    void join_local(Segment& s, float* dst, int n) {
        if (!s.local_active) return;
        CUDA_CHECK(cudaStreamWaitEvent(s.stream, s.copy_done[0], 0));
        kernels::axpy(dst, floats(s.local_sum), 1.f, n * c.moe.latent, s.stream);
        s.local_active = false;
    }

    void launch_resident(Segment& s, const kernels::DecodeExperts& jobs, float* latent, float* accumulated) {
        const auto& m = c.moe;
        if (jobs.count) {
            ++P().counters.expert_groups;
            P().counters.grouped_experts += jobs.count;
            if (remote_experts) {
                send_experts(&jobs, 1, decode.fast_router ? static_cast<const void*>(router_readback.p) : P().host_latent.data());
                receive_experts(s, accumulated, m.latent * sizeof(float));
                return;
            }
            if (s.mma_scratch.p) {
                kernels::decode_nano_window(&jobs, 1, m.latent, m.width, m.clamp_scale, latent, floats(s.hidden_pairs),
                                            floats(s.out_pairs), accumulated, s.stream, s.mma_scratch.p, options.nano_fp4_terms);
                return;
            }
            kernels::decode_experts(jobs, m.latent, m.width, m.clamp_scale, latent, floats(s.hidden_pairs),
                                    floats(s.out_pairs), accumulated, s.stream);
        }
        stamp(s, "resident experts");
    }

    void route_row(Segment& s, std::uint32_t b, const std::string& p, const float* scores, float* latent,
                   float* accumulated, kernels::DecodeExperts* pending = nullptr, kernels::DecodeExperts* local_pending = nullptr, int window_row = 0) {
        const auto& m = c.moe;
        const auto block = b;
        const auto& bias = model.host(p + "router_bias");
        std::vector<std::uint32_t> ranked;
        std::vector<float> selection;
        rank_experts(ranked, selection, scores, bias, m.experts, m.used, m.score_bias, decode.fast_router);
        std::vector<double> weights(m.used);
        double maximum = -INFINITY, denominator = 0;
        for (std::size_t slot = 0; slot < m.used; ++slot) {
            weights[slot] = log_sigmoid(scores[ranked[slot]]);
            maximum       = std::max(maximum, weights[slot]);
        }
        for (double& weight : weights) {
            weight = std::exp(weight - maximum);
            denominator += weight;
        }
        bool initialized = false;
        P().on_cpu.clear();
        kernels::DecodeExperts jobs{}, local_jobs{};
        local_jobs.nano = true;
        jobs.nano = model.nano();
        // Static residency guarantees uniform formats and stable slots until the
        // segment finishes. Reuse prefill scratch only when it holds all pairs.
        const bool group = decode.group_experts && !place.empty() && options.fast_matvec && !options.profile &&
                           span_cap > 1 && capacity >= m.used && m.used <= kernels::DecodeExperts::limit &&
                           m.width % 256 == 0 && m.latent % 256 == 0;
        for (std::size_t slot = 0; slot < m.used; ++slot) {
            const auto weight = static_cast<float>(m.weight_scale * weights[slot] / denominator);
            if (!verifying) {
                ++route_counts[block * m.experts + ranked[slot]];
                heat[block * m.experts + ranked[slot]] += 1.0F;
            }
            // Retirement changes storage only. Preserve the local GPU arithmetic
            // and route order on every decode, including across MTP rollback.
            // Offload prefill does not use this helper's transient staging ring.
            if (options.nano_kv_slots) {
                const auto at = place[b][ranked[slot]];
                if (at < 0 && static_cast<unsigned>(-1 - at) >= first_kv_backup) {
                    const size_t frame = window_row * m.used + slot;
                    auto& staging = helpers.at(s.index).transient;
                    if ((frame + 1) * slot_bytes() > staging.bytes)
                        throw std::logic_error("insufficient Nano staging frames");
                    auto* dst = static_cast<std::byte*>(staging.p) + frame * slot_bytes();
                    const auto* src = host_frame(at);
                    CUDA_CHECK(cudaMemcpyAsync(dst, src, frame_up, cudaMemcpyHostToDevice, s.copy_stream));
                    CUDA_CHECK(cudaMemcpyAsync(dst + up_bytes(), src + frame_up, frame_down,
                                               cudaMemcpyHostToDevice, s.copy_stream));
                    const int j = local_jobs.count++;
                    local_jobs.up[j] = dst;
                    local_jobs.down[j] = dst + up_bytes();
                    local_jobs.scale[j] = weight;
                    ++P().counters.kv_reloads;
                    continue;
                }
            }
            ResidentExpert* e = expert(s, b, ranked[slot]);
            if (!e) {
                const StoredExpert stored = stored_expert(b, ranked[slot]);
                P().on_cpu.push_back({stored.up.format, stored.down.format,
                                  place.empty() ? mapped(stored.up) : host_matrix(b, 0, ranked[slot]),
                                  place.empty() ? mapped(stored.down) : host_matrix(b, 1, ranked[slot]),
                                  weight});
                continue;
            }
            if (model.nano() || (group && e->up.qtype == QType::GGUF_IQ2_XXS && e->down.qtype == QType::GGUF_Q2_K)) {
                auto& dest = e->slot >= s.local_begin ? local_jobs : jobs;
                dest.up[dest.count] = e->up.qdata ? e->up.qdata : e->up.payload;
                dest.down[dest.count] = e->down.qdata ? e->down.qdata : e->down.payload;
                dest.scale[dest.count++] = weight;
                continue;
            }
            if (!initialized) {
                CUDA_CHECK(cudaMemsetAsync(accumulated, 0, std::size_t{m.latent} * 4, s.stream));
                initialized = true;
            }
            project(s, e->up, latent, floats(s.hidden), "expert_up");
            kernels::sqrelu(floats(s.hidden), static_cast<int>(m.width), m.clamp_scale, s.stream);
            project(s, e->down, floats(s.hidden), floats(s.expert_out), "expert_down");
            kernels::axpy(accumulated, floats(s.expert_out), weight, static_cast<int>(m.latent), s.stream);
        }
        // A grouped sum overwrites all rows. Clear only a CPU-only row.
        if (!jobs.count && !initialized && !(pending && model.nano() && options.overlap_nano_experts)) {
            CUDA_CHECK(cudaMemsetAsync(accumulated, 0, std::size_t{m.latent} * 4, s.stream));
        }
        stamp(s, "host selection gap");
        if (pending) { *pending = jobs; }
        else { launch_resident(s, jobs, latent, accumulated); }
        if (local_pending) *local_pending = local_jobs;
        else if (local_jobs.count) {
            launch_local(s, &local_jobs, 1);
            join_local(s, accumulated, 1);
        }
        P().routed.push_back(std::move(ranked));
        P().routed_blocks.push_back(b);
    }

    // Independent router selections. Use the same resident kernels and
    // AVX2 expert order as step(), never the prefill upload or tensor path.
    template<class Independent>
    void route_window(Segment& s, std::uint32_t block, const std::string& base, LaneJob& job, Independent&& independent) {
        const auto& m = c.moe;
        const auto p = base + "moe/";
        const auto wait_start = std::chrono::steady_clock::now();
        const int n = P().T;
        const auto bytes = n * m.latent * sizeof(float);
        const auto enqueue = [&] {
            read(s, s.residual, p + "shortcut_read", p + "shortcut_norm", floats(s.route));
            project(s, p + "router", floats(s.route), floats(s.router));
            project(s, p + "latent_down", floats(s.route), floats(s.latent));
            if (decode.merge_experts) {
                kernels::nano_router_rows(floats(s.latent), n*m.latent, floats(s.router), n*m.experts,
                                          reinterpret_cast<float*>(pair_inputs.p), s.stream);
                return;
            }
            CUDA_CHECK(cudaMemcpyAsync(pair_inputs.p, s.latent.p, bytes, cudaMemcpyDeviceToHost, s.stream));
            CUDA_CHECK(cudaMemcpyAsync(pair_inputs.p + bytes, s.router.p, n * m.experts * sizeof(float),
                                       cudaMemcpyDeviceToHost, s.stream));
        };
        if (window_graphs()) { run_graph(s, block, (decode.merge_experts ? 60 : 10) + n, enqueue); }
        else { enqueue(); }
        if (model.nano() && options.overlap_nano_experts) {
            // Queue the independent mixer before waiting for host routing.
            // Neither it nor the shared expert touches the latent or pair scratch.
            if (!s.route_ready) { CUDA_CHECK(cudaEventCreateWithFlags(&s.route_ready, cudaEventDisableTiming)); }
            CUDA_CHECK(cudaEventRecord(s.route_ready, s.stream));
            independent();
            cpu::prepare(options.cpu_workers);
            CUDA_CHECK(cudaEventSynchronize(s.route_ready));
        } else {
            cpu::prepare(options.cpu_workers);
            CUDA_CHECK(cudaStreamSynchronize(s.stream));
        }
        P().counters.route_wait_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start).count();
        // Previous uploads have completed before reusing the pinned result.
        const auto* scores = reinterpret_cast<const float*>(pair_inputs.p + bytes);
        kernels::DecodeExperts pending[4]{}, local[4]{};
        P().T = 1;
        for (int i = 0; i < n; ++i) {
            route_row(s, block, p, scores + i * m.experts, floats(s.latent) + i * m.latent,
                      floats(s.accumulated) + i * m.latent, &pending[i], &local[i], i);
            pair_cpu[i].swap(P().on_cpu);
        }
        P().T = n;
        if (std::any_of(pair_cpu.begin(), pair_cpu.begin() + n, [](const auto& v) { return !v.empty(); })) {
            auto compute = [this, n] {
                const auto start = std::chrono::steady_clock::now();
                const auto* x = reinterpret_cast<const float*>(pair_inputs.p);
                auto* y = reinterpret_cast<float*>(pair_outputs.p);
                if (n > 2 && model.nano() && c.moe.latent == 768 && c.moe.width == 4096) {
                    scratch0.lane->run_nano_window(std::span(pair_cpu).first(n), x, y, options.cpu_workers);
                    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                }
                for (int i = 0; i < n; i += 2) {
                    const auto off = i * c.moe.latent;
                    if (i + 1 < n) {
                        scratch0.lane->run_pair(pair_cpu[i], pair_cpu[i+1], x + off, y + off, options.cpu_workers);
                    } else if (pair_cpu[i].empty()) {
                        std::fill_n(y + off, c.moe.latent, 0.f);
                    } else {
                        scratch0.lane->run(pair_cpu[i], x + off, y + off, options.cpu_workers);
                    }
                }
                return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            };
            if (decode.active_lane && remote_experts) {
                if (!active_lane) active_lane = std::make_unique<ActiveLane>();
                active_lane->submit(std::move(compute));
                job.active = active_lane.get();
            } else {
                job.result = pool.submit(std::move(compute));
            }
        }
        if (model.nano() && options.overlap_nano_experts) {
            // The router event above has already synchronized the input.
            // Reuse the prefill transfer stream and its idle event until the join.
            if (remote_experts) {
                if (decode.threaded_experts && decode.merge_experts && verifying) {
                    if (!remote_lane) remote_lane = std::make_unique<ActiveLane>();
                    std::copy_n(pending, n, remote_jobs);
                    remote_lane->submit([this, n] {
                        const DeviceGuard guard(remote_experts->device);
                        send_experts(remote_jobs, n, pair_inputs.p);
                        CUDA_CHECK(cudaStreamSynchronize(remote_experts->stream));
                        return 0.0;
                    });
                    job.remote = remote_lane.get();
                } else {
                    send_experts(pending, n, pair_inputs.p);
                }
                if (s.local_pool.p || options.nano_kv_slots) launch_local(s, local, n);
            } else {
                kernels::decode_nano_window(pending, n, m.latent, m.width, m.clamp_scale, floats(s.latent),
                                            floats(s.hidden_pairs), floats(s.out_pairs), floats(s.accumulated), s.copy_stream,
                                            s.mma_scratch.p, options.nano_fp4_terms);
                CUDA_CHECK(cudaEventRecord(s.copy_done[0], s.copy_stream));
            }
            for (int i = 0; i < n; ++i) {
                if (pending[i].count) { ++P().counters.expert_groups; }
                P().counters.grouped_experts += pending[i].count;
            }
            return;
        }
        for (int i = 0; i < n; ++i) {
            launch_resident(s, pending[i], floats(s.latent) + i * m.latent, floats(s.accumulated) + i * m.latent);
        }
    }

    // s.x2: shared input (wide read after the mixer).
    void shared_expert(Segment& s, const std::string& base) {
        const auto& m       = c.moe;
        const std::string p = base + "moe/";
        project(s, p + "shared_up", floats(s.x2), floats(s.hidden));
        kernels::sqrelu(floats(s.hidden), static_cast<int>(m.width) * P().T, m.clamp_scale, s.stream);
        project(s, p + "shared_down", floats(s.hidden), floats(s.update2));
        stamp(s, "shared");
    }

    void submit_before_join(Segment& s) {
        const auto mode = decode.lane_fence;
        if (!mode) { return; }
        const auto start = std::chrono::steady_clock::now();
        if (mode == 1) {
            const auto status = cudaStreamQuery(s.stream);
            if (status != cudaErrorNotReady) { CUDA_CHECK(status); }
        } else if (mode == 2) {
            CUDA_CHECK(cudaStreamSynchronize(s.stream));
        } else {
            if (!s.route_ready) { CUDA_CHECK(cudaEventCreateWithFlags(&s.route_ready, cudaEventDisableTiming)); }
            CUDA_CHECK(cudaEventRecord(s.route_ready, s.stream));
            if (mode == 4) {
                const auto status = cudaEventQuery(s.route_ready);
                if (status != cudaErrorNotReady) { CUDA_CHECK(status); }
            } else if (mode == 5) {
                CUDA_CHECK(cudaEventSynchronize(s.route_ready));
            } else if (mode == 6) {
                auto status = cudaEventQuery(s.route_ready);
                while (status == cudaErrorNotReady) {
                    _mm_pause();
                    status = cudaEventQuery(s.route_ready);
                }
                CUDA_CHECK(status);
            }
        }
        P().counters.lane_fence_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    }

    void moe_finish(Segment& s, const std::string& base, LaneJob& job) {
        const auto& m = c.moe;
        const std::string p = base + "moe/";
        if (!P().on_cpu.empty()) {
            if (job.result.valid()) { submit_before_join(s); }
            if (decode.flush_lane) {
                const auto status = cudaStreamQuery(s.stream);
                if (status != cudaErrorNotReady) { CUDA_CHECK(status); }
            }
            if (!job.result.valid()) { P().host_accumulated.resize(m.latent); }
            const auto lane_start = std::chrono::steady_clock::now();
            if (job.result.valid()) {
                P().counters.cpu_seconds += job.result.get();
            } else {
                P().lane->run(P().on_cpu, P().host_latent.data(), P().host_accumulated.data(), options.cpu_workers);
                P().counters.cpu_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - lane_start).count();
            }
            P().counters.cpu_join_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - lane_start).count();
            const auto bytes = std::size_t{m.latent} * sizeof(float);
            const void* src = P().host_accumulated.data();
            if (decode.flush_lane) {
                // Next block waits for router readback on this same stream before reusing the result.
                if (!s.host_result.p) { s.host_result.allocate(bytes); }
                std::memcpy(s.host_result.p, src, bytes);
                src = s.host_result.p;
            }
            CUDA_CHECK(cudaMemcpyAsync(s.expert_out.p, src, bytes, cudaMemcpyHostToDevice, s.stream));
            stamp(s, "host result gap");
            kernels::axpy(floats(s.accumulated), floats(s.expert_out), 1.0F, static_cast<int>(m.latent), s.stream);
        }
        kernels::group_rms(floats(s.accumulated), model.values(p + "latent_norm"), static_cast<int>(m.latent), 1,
                           c.rms_norm_eps, floats(s.latent), 1, s.stream);
        project(s, p + "latent_up", floats(s.latent), floats(s.update));
        kernels::axpy(floats(s.update), floats(s.update2), 1.0F, static_cast<int>(c.hidden_size), s.stream);
    }

    // ---- Routed experts for T > 1 tokens: (token, expert) pairs grouped by expert, so an expert's
    // matrices are read once for all its tokens.
    struct Job {
        std::uint32_t id = 0;
        int offset = 0, count = 0; // its pairs in pair_rows / pair_weights
    };
    // What one thread needs while it runs a segment over a span. The thread that calls the
    // program uses scratch0; prefill's second thread (the last segment of the previous span,
    // beside the first segment of the next) uses scratch1.
    struct Scratch {
        int T = 1, S = 1;           // tokens of the chunk and of the span in progress
        std::size_t chunk_off = 0;  // the chunk's first row in the span
        std::uint32_t position = 0; // the chunk's first row in the context
        std::vector<std::vector<std::pair<std::int32_t, float>>> by_expert;
        std::vector<Job> uploads;
        std::vector<std::vector<cpu::ExpertView>> cpu_views;
        std::vector<std::int32_t> pair_rows;
        std::vector<float> pair_weights, host_latents, host_rows, helper_rows;
        std::vector<kernels::MatmatSlice> slice_up, slice_down;
        std::vector<std::int32_t> gather_lists, gather_fill;
        std::vector<std::byte> table_image;
        std::vector<float> host, host_latent, host_accumulated;
        std::vector<cpu::ExpertView> on_cpu;
        std::vector<std::vector<std::uint32_t>> routed;
        std::vector<std::uint32_t> routed_blocks;
        std::chrono::steady_clock::time_point mark_time;
        std::unique_ptr<cpu::ExpertLane> lane;
        ProgramCounters counters;
        std::map<std::string, std::pair<double, std::uint64_t>> profile;
    };
    Scratch scratch0, scratch1;
    Scratch& P() { return t_scratch ? *static_cast<Scratch*>(t_scratch) : scratch0; }
    bool helper_pending = false;
    std::size_t picked_rows = 0, attention_chunk = 1;
    std::size_t span_cap = 1; // tokens a forward takes
    // Where uploaded host experts run in prefill: one helper context per device (its own stream
    // and scratch, so it works beside that device's segment); `helper` names the one every
    // segment uses, null: each segment uses its own device's.
    std::vector<Segment> helpers;
    Segment* helper = nullptr;
    std::mutex lane_mutex; // the CPU lane's worker pool is shared

    // Picks the helper: options.prefill_helper names a segment, -1 measures every segment's host
    // link with a pageable copy into its transient frames and takes the fastest, -2 keeps experts local.
    void choose_helper() {
        if (options.prefill_helper >= 0) {
            helper = helpers.empty() ? nullptr : &helpers.at(static_cast<std::size_t>(options.prefill_helper));
            return;
        }
        if (options.prefill_helper != -1 || helpers.size() < 2) { return; }
        const std::size_t bytes = std::min<std::size_t>(kTransientFrames * slot_bytes(), std::size_t{96} << 20);
        if (bytes < (std::size_t{8} << 20)) { return; } // too small to time
        std::vector<std::byte> probe(bytes, std::byte{1});
        double best = 0;
        for (Segment& s : helpers) {
            const DeviceGuard guard(s.device);
            double rate = 0;
            // A link left idle negotiates down; the first copies wake it.
            for (int round = 0; round < 6; ++round) {
                const auto start = std::chrono::steady_clock::now();
                CUDA_CHECK(cudaMemcpy(s.transient.p, probe.data(), bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaDeviceSynchronize());
                rate = std::max(rate, static_cast<double>(bytes) /
                                          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            }
            P().counters.link_gib_per_second.push_back(rate / double(std::size_t{1} << 30));
            if (rate > best) { best = rate, helper = &s; }
        }
    }

    // Runs jobs (experts of one block with their pairs): up, squared ReLU, down and the weighted
    // scatter-add, a few launches per batch of at most `capacity` pairs instead of four per expert.
    // Debug switch: bit 0 dense products, bit 1 expert jobs on tensor cores (INFERNIX_M5_TC).
    int tc_parts = std::getenv("INFERNIX_M5_TC") ? std::atoi(std::getenv("INFERNIX_M5_TC")) : 7;
    void run_jobs(Segment& s, std::span<const std::pair<const ResidentExpert*, Job>> jobs) {
        if (jobs.empty()) { return; }
        const auto& m          = c.moe;
        const bool tensor      = options.tensor_prefill && (tc_parts & 2);
        const int most         = tensor ? 64 : 32; // pairs per slice
        const auto data        = [](const Weight& w) { return w.qdata ? w.qdata : w.payload; };
        const Weight& up0      = jobs.front().first->up;
        const Weight& down0    = jobs.front().first->down;
        const std::size_t room = capacity * m.used; // slices the device table holds per matrix
        std::size_t next       = 0;
        int piece              = 0; // pairs of jobs[next] already issued
        while (next < jobs.size()) {
            P().slice_up.clear(), P().slice_down.clear();
            const int begin = jobs[next].second.offset + piece;
            int end         = begin;
            while (next < jobs.size() && P().slice_up.size() < room) {
                const auto& [e, job] = jobs[next];
                // Batches are contiguous pair ranges: jobs arrive in pair order.
                const int count = std::min({most, job.count - piece, static_cast<int>(capacity) - (end - begin)});
                if (job.offset + piece != end || count <= 0) { break; }
                P().slice_up.push_back({data(e->up), end, count});
                P().slice_down.push_back({data(e->down), end, count});
                end += count, piece += count;
                if (piece == job.count) { ++next, piece = 0; }
            }
            if (end == begin) { throw std::logic_error("Mistral 5 Program: expert jobs out of pair order"); }
            const int count = static_cast<int>(P().slice_up.size());
            auto* table     = static_cast<kernels::MatmatSlice*>(s.slices.p);
            // The batch's pairs listed by token, in pair order.
            P().gather_lists.assign(static_cast<std::size_t>(P().S) + 1 + static_cast<std::size_t>(end - begin), 0);
            for (int p = begin; p < end; ++p) { ++P().gather_lists[static_cast<std::size_t>(P().pair_rows[p]) + 1]; }
            for (int t = 0; t < P().S; ++t) { P().gather_lists[t + 1] += P().gather_lists[t]; }
            P().gather_fill.assign(P().gather_lists.begin(), P().gather_lists.begin() + P().S);
            for (int p = begin; p < end; ++p) {
                P().gather_lists[static_cast<std::size_t>(P().S) + 1 + P().gather_fill[P().pair_rows[p]]++] = p - begin;
            }
            auto* lists = static_cast<std::int32_t*>(s.gather.p);
            // The tables go to the device on the segment's stream, behind the previous batch's
            // kernels. Their host image is page-locked and lives until the stream has drained, so
            // queueing a batch never waits for the device (a pageable source would: the copy is
            // then synchronous, and a small one is not even ordered against a non-blocking stream).
            const std::size_t slice_bytes = P().slice_up.size() * sizeof(kernels::MatmatSlice);
            const std::size_t list_bytes  = P().gather_lists.size() * 4;
            const std::size_t need        = (2 * slice_bytes + list_bytes + 63) / 64 * 64;
            std::byte* image              = nullptr;
            if (s.tables.p && need <= s.tables.bytes) {
                if (s.tables_used + need > s.tables.bytes) {
                    CUDA_CHECK(cudaStreamSynchronize(s.stream));
                    s.tables_used = 0;
                }
                image = s.tables.p + s.tables_used;
                s.tables_used += need;
            } else {
                CUDA_CHECK(cudaStreamSynchronize(s.stream));
                P().table_image.resize(need);
                image = P().table_image.data();
            }
            std::memcpy(image, P().slice_up.data(), slice_bytes);
            std::memcpy(image + slice_bytes, P().slice_down.data(), slice_bytes);
            std::memcpy(image + 2 * slice_bytes, P().gather_lists.data(), list_bytes);
            CUDA_CHECK(cudaMemcpyAsync(table, image, slice_bytes, cudaMemcpyHostToDevice, s.stream));
            CUDA_CHECK(cudaMemcpyAsync(table + room, image + slice_bytes, slice_bytes, cudaMemcpyHostToDevice, s.stream));
            CUDA_CHECK(cudaMemcpyAsync(lists, image + 2 * slice_bytes, list_bytes, cudaMemcpyHostToDevice, s.stream));
            if (image == P().table_image.data()) { CUDA_CHECK(cudaStreamSynchronize(s.stream)); }
            const auto* rows = static_cast<const std::int32_t*>(s.pair_rows.p);
            kernels::matmat_slices(up0.qtype, table, count, false, static_cast<int>(m.width), static_cast<int>(m.latent),
                                   floats(s.latent), m.latent, rows, floats(s.hidden_pairs), m.width, begin, s.stream,
                                   tensor);
            kernels::sqrelu(floats(s.hidden_pairs), (end - begin) * static_cast<int>(m.width), m.clamp_scale, s.stream);
            kernels::matmat_slices(down0.qtype, table + room, count, false, static_cast<int>(m.latent),
                                   static_cast<int>(m.width), floats(s.hidden_pairs), m.width, nullptr,
                                   floats(s.out_pairs), m.latent, begin, s.stream, tensor);
            kernels::gather_axpy(floats(s.accumulated), m.latent, lists, lists + P().S + 1, floats(s.pair_weights) + begin,
                                 floats(s.out_pairs), static_cast<int>(m.latent), P().S, s.stream);
        }
    }

    void moe_route_tokens(Segment& s, std::size_t block, const std::string& base) {
        const auto& m       = c.moe;
        const std::string p = base + "moe/";
        const auto b        = static_cast<std::uint32_t>(block);
        project(s, p + "router", floats(s.route), floats(s.router));
        float* latent = floats(s.latent) + P().chunk_off * m.latent;
        project(s, p + "latent_down", floats(s.route), latent);
        if (P().chunk_off == 0) {
            P().by_expert.assign(m.experts, {});
            P().host_latents.resize(std::size_t(P().S) * m.latent);
        }
        if (P().lane || !helpers.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(P().host_latents.data() + P().chunk_off * m.latent, latent, std::size_t(P().T) * m.latent * 4,
                                       cudaMemcpyDeviceToHost, s.stream));
        }
        const auto wait_start = std::chrono::steady_clock::now();
        to_host(s, floats(s.router), std::size_t(P().T) * m.experts);
        P().counters.route_wait_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start).count();
        const auto& bias = model.host(p + "router_bias");
        std::vector<std::uint32_t> ranked;
        std::vector<float> selection;
        std::vector<double> weights(m.used);
        for (int t = 0; t < P().T; ++t) {
            const float* score = P().host.data() + std::size_t(t) * m.experts;
            rank_experts(ranked, selection, score, bias, m.experts, m.used, m.score_bias, true);
            double maximum = -INFINITY, denominator = 0;
            for (std::size_t slot = 0; slot < m.used; ++slot) {
                weights[slot] = log_sigmoid(score[ranked[slot]]);
                maximum       = std::max(maximum, weights[slot]);
            }
            for (double& weight : weights) {
                weight = std::exp(weight - maximum);
                denominator += weight;
            }
            for (std::size_t slot = 0; slot < m.used; ++slot) {
                P().by_expert[ranked[slot]].emplace_back(static_cast<std::int32_t>(P().chunk_off) + t, static_cast<float>(m.weight_scale * weights[slot] / denominator));
                ++route_counts[block * m.experts + ranked[slot]];
                heat[block * m.experts + ranked[slot]] += 1.0F;
            }
            if (P().chunk_off + static_cast<std::size_t>(t) + 1 == static_cast<std::size_t>(P().S)) {
                P().routed.emplace_back(ranked.begin(), ranked.begin() + m.used);
                P().routed_blocks.push_back(b);
            }
        }
    }
    // After every chunk of the span was routed: the span's expert jobs, the resident ones started.
    void moe_route_span(Segment& s, std::size_t block) {
        const auto& m = c.moe;
        const auto b  = static_cast<std::uint32_t>(block);
        CUDA_CHECK(cudaMemsetAsync(s.accumulated.p, 0, std::size_t(P().S) * m.latent * 4, s.stream));
        P().pair_rows.clear(), P().pair_weights.clear(), P().uploads.clear();
        P().cpu_views.assign(static_cast<std::size_t>(P().S), {});
        std::vector<std::pair<const ResidentExpert*, Job>> resident, local;
        for (std::uint32_t id = 0; id < m.experts; ++id) {
            const auto& pairs = P().by_expert[id];
            if (pairs.empty()) { continue; }
            const Job job{id, static_cast<int>(P().pair_rows.size()), static_cast<int>(pairs.size())};
            ResidentExpert* e = expert(s, b, id);
            const bool upload = !e && !place.empty() && !helpers.empty() && pairs.size() >= options.prefill_upload_min;
            // expert() counted one use: account for the expert's other tokens.
            (e || upload ? P().counters.expert_hits : P().counters.cpu_experts) += pairs.size() - 1;
            if (upload) { --P().counters.cpu_experts, ++P().counters.expert_hits, ++P().counters.uploaded_experts; }
            if (!e && !upload) {
                const StoredExpert stored = stored_expert(b, id);
                for (const auto& [token, weight] : pairs) {
                    P().cpu_views[static_cast<std::size_t>(token)].push_back(
                        {stored.up.format, stored.down.format,
                         place.empty() ? mapped(stored.up) : host_matrix(b, 0, id),
                         place.empty() ? mapped(stored.down) : host_matrix(b, 1, id), weight});
                }
                continue;
            }
            for (const auto& [token, weight] : pairs) {
                P().pair_rows.push_back(token);
                P().pair_weights.push_back(weight);
            }
            if (e) {
                (e->slot >= s.local_begin ? local : resident).emplace_back(e, job);
            } else {
                P().uploads.push_back(job);
            }
        }
        if (remote_experts) {
            auto& r = *remote_experts;
            const size_t bytes = size_t(P().S) * m.latent * sizeof(float);
            if (!local.empty()) {
                CUDA_CHECK(cudaMemcpyAsync(s.pair_rows.p, P().pair_rows.data(), P().pair_rows.size()*4, cudaMemcpyHostToDevice, s.stream));
                CUDA_CHECK(cudaMemcpyAsync(s.pair_weights.p, P().pair_weights.data(), P().pair_weights.size()*4, cudaMemcpyHostToDevice, s.stream));
            }
            if (resident.empty()) { run_jobs(s, local); return; }
            {
                const DeviceGuard guard(r.device);
                CUDA_CHECK(cudaMemcpyAsync(r.latent.p, P().host_latents.data(), bytes, cudaMemcpyHostToDevice, r.stream));
                CUDA_CHECK(cudaMemcpyAsync(r.pair_rows.p, P().pair_rows.data(), P().pair_rows.size()*4, cudaMemcpyHostToDevice, r.stream));
                CUDA_CHECK(cudaMemcpyAsync(r.pair_weights.p, P().pair_weights.data(), P().pair_weights.size()*4, cudaMemcpyHostToDevice, r.stream));
                CUDA_CHECK(cudaMemsetAsync(r.accumulated.p, 0, bytes, r.stream));
                run_jobs(r, resident);
                CUDA_CHECK(cudaMemcpyAsync(r.host_result.p, r.accumulated.p, bytes, cudaMemcpyDeviceToHost, r.stream));
            }
            receive_experts(s, floats(s.accumulated), bytes);
            r.tables_used = 0;
            run_jobs(s, local);
            return;
        }
        if (!P().pair_rows.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(s.pair_rows.p, P().pair_rows.data(), P().pair_rows.size() * 4, cudaMemcpyHostToDevice, s.stream));
            CUDA_CHECK(cudaMemcpyAsync(s.pair_weights.p, P().pair_weights.data(), P().pair_weights.size() * 4,
                                       cudaMemcpyHostToDevice, s.stream));
        }
        run_jobs(s, resident);
    }

    // The span's experts that are not resident: uploaded (to the helper) or on the CPU lane.
    void moe_experts_span(Segment& s, std::size_t block) {
        const auto& m = c.moe;
        const auto b  = static_cast<std::uint32_t>(block);
        // Host experts with several tokens run from transient frames of a helper context, on the
        // device whose host link is fastest (an RTX 5080 on x16 takes 11 to 26 GiB/s, an x4 card
        // 2.9): the segment sends its latents there through the host and takes the summed rows
        // back, a few KiB per token. The helper has its own stream, so it works beside the
        // segment of its device; two segments running at once take it in turn.
        const bool remote = !P().uploads.empty();
        if (remote) {
            Segment& h = helper ? *helper : helpers[s.index];
            const auto asked = std::chrono::steady_clock::now();
            const std::lock_guard lock(*h.lock);
            const auto taken = std::chrono::steady_clock::now();
            struct HelperClock {
                std::pair<double, std::uint64_t>& waited;
                std::pair<double, std::uint64_t>& used;
                std::chrono::steady_clock::time_point asked, taken;
                ~HelperClock() {
                    waited.first += std::chrono::duration<double>(taken - asked).count();
                    used.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - taken).count();
                    ++waited.second, ++used.second;
                }
            } helper_clock{P().profile[s.index ? "wall: later segment waits for the helper" : "wall: first segment waits for the helper"],
                           P().profile[s.index ? "wall: later segment in the helper" : "wall: first segment in the helper"], asked, taken};
            const DeviceGuard guard(h.device);
            const auto& waiting = P().uploads;
            CUDA_CHECK(cudaMemcpyAsync(h.latent.p, P().host_latents.data(), P().host_latents.size() * 4, cudaMemcpyHostToDevice, h.stream));
            CUDA_CHECK(cudaMemcpyAsync(h.pair_rows.p, P().pair_rows.data(), P().pair_rows.size() * 4, cudaMemcpyHostToDevice, h.stream));
            CUDA_CHECK(cudaMemcpyAsync(h.pair_weights.p, P().pair_weights.data(), P().pair_weights.size() * 4,
                                       cudaMemcpyHostToDevice, h.stream));
            CUDA_CHECK(cudaMemsetAsync(h.accumulated.p, 0, std::size_t(P().S) * m.latent * 4, h.stream));
            // The transient frames are two halves used in turn. A wave's experts are gathered into
            // page-locked memory by the workers, cross the bus on the copy stream and are multiplied
            // on the helper's stream; the host only waits for the kernels of the wave before last,
            // so gathering, the transfer and the previous wave's kernels overlap.
            const std::size_t half_frames = kTransientFrames / 2;
            if (!h.staged.p) { h.staged.allocate(kTransientFrames * slot_bytes()); }
            for (std::size_t first = 0; first < waiting.size(); first += half_frames) {
                const std::size_t wave = std::min(half_frames, waiting.size() - first);
                const int half         = static_cast<int>(h.wave++ & 1U);
                const std::size_t base = half * half_frames;
                if (h.half_used[half]) { CUDA_CHECK(cudaEventSynchronize(h.kernels_done[half])); }
                std::byte* image = h.staged.p + base * slot_bytes();
                auto* target = static_cast<std::byte*>(h.transient.p) + base * slot_bytes();
                const auto locked = [&](std::size_t k) {
                    const auto frame = static_cast<std::uint32_t>(-1 - place[b][waiting[first + k].id]);
                    return chunk_pinned[frame / kFramesPerChunk] != 0;
                };
                // Start DMA from registered frames while the workers gather the rest.
                // Keep each job's original slot so compute and reduction order are unchanged.
                std::size_t direct = 0;
                for (std::size_t k = 0; k < wave; ++k) {
                    if (!locked(k)) { continue; }
                    ++direct;
                    const auto* source = host_frame(place[b][waiting[first + k].id]);
                    auto* dest = target + k * slot_bytes();
                    if (frame_up == up_bytes()) {
                        CUDA_CHECK(cudaMemcpyAsync(dest, source, frame_up + frame_down, cudaMemcpyHostToDevice, h.copy_stream));
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(dest, source, frame_up, cudaMemcpyHostToDevice, h.copy_stream));
                        CUDA_CHECK(cudaMemcpyAsync(dest + up_bytes(), source + frame_up, frame_down, cudaMemcpyHostToDevice,
                                                   h.copy_stream));
                    }
                }
                P().counters.direct_uploads += direct;
                if (direct < wave) {
                    const auto start = std::chrono::steady_clock::now();
                    pool.each(wave * 2, [&](std::size_t index) { // on the workers: no per-thread state here
                        const std::size_t k     = index / 2;
                        if (locked(k)) { return; }
                        const std::byte* source = host_frame(place[b][waiting[first + k].id]);
                        std::byte* staged       = image + k * slot_bytes();
                        if (index & 1U) {
                            stream_copy(staged + up_bytes(), source + frame_up, frame_down);
                        } else {
                            stream_copy(staged, source, frame_up);
                        }
                    });
                    P().counters.upload_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                    for (std::size_t k = 0; k < wave; ++k) {
                        if (locked(k)) { continue; }
                        CUDA_CHECK(cudaMemcpyAsync(target + k * slot_bytes(), image + k * slot_bytes(), slot_bytes(),
                                                   cudaMemcpyHostToDevice, h.copy_stream));
                    }
                }
                CUDA_CHECK(cudaEventRecord(h.copy_done[half], h.copy_stream));
                CUDA_CHECK(cudaStreamWaitEvent(h.stream, h.copy_done[half], 0));
                std::vector<std::pair<const ResidentExpert*, Job>> jobs;
                for (std::size_t k = 0; k < wave; ++k) { jobs.emplace_back(&h.transient_entries[base + k], waiting[first + k]); }
                run_jobs(h, jobs);
                CUDA_CHECK(cudaEventRecord(h.kernels_done[half], h.stream));
                h.half_used[half] = true;
            }
            P().helper_rows.resize(std::size_t(P().S) * m.latent);
            CUDA_CHECK(cudaMemcpyAsync(P().helper_rows.data(), h.accumulated.p, P().helper_rows.size() * 4, cudaMemcpyDeviceToHost, h.stream));
            CUDA_CHECK(cudaStreamSynchronize(h.stream));
            h.tables_used = 0;
        }
        bool any_cpu = false;
        for (const auto& views : P().cpu_views) { any_cpu = any_cpu || !views.empty(); }
        if (any_cpu || remote) {
            P().host_rows.assign(std::size_t(P().S) * m.latent, 0.0F);
            const auto lane_start = std::chrono::steady_clock::now();
            if (any_cpu) {
                const std::lock_guard lock(lane_mutex);
                cpu::prepare(options.cpu_workers);
                for (int t = 0; t < P().S; ++t) {
                    if (P().cpu_views[static_cast<std::size_t>(t)].empty()) { continue; }
                    P().lane->run(P().cpu_views[static_cast<std::size_t>(t)], P().host_latents.data() + std::size_t(t) * m.latent,
                              P().host_rows.data() + std::size_t(t) * m.latent, options.cpu_workers);
                }
            }
            P().counters.cpu_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - lane_start).count();
            // The lane writes its rows; the helper's sums are added to them.
            if (remote) {
                for (std::size_t i = 0; i < P().host_rows.size(); ++i) { P().host_rows[i] += P().helper_rows[i]; }
            }
            CUDA_CHECK(cudaMemcpyAsync(s.expert_out.p, P().host_rows.data(), P().host_rows.size() * 4, cudaMemcpyHostToDevice, s.stream));
            kernels::axpy(floats(s.accumulated), floats(s.expert_out), 1.0F, static_cast<int>(m.latent) * P().S, s.stream);
        }
    }
    // The chunk's rows of the block's update: shared FFN plus the experts' sums, read from s.x2.
    void moe_finish_tokens(Segment& s, std::size_t block, const std::string& base, LaneJob& lane_job) {
        const auto& m       = c.moe;
        const std::string p = base + "moe/";
        if (verifying && model.nano() && options.overlap_nano_experts) {
            if (!remote_experts) CUDA_CHECK(cudaStreamWaitEvent(s.stream, s.copy_done[0], 0));
        } else {
            shared_expert(s, base);
        }
        const bool host = lane_job.active || lane_job.result.valid();
        if (host) {
            submit_before_join(s);
            const auto before_join = std::chrono::steady_clock::now();
            P().counters.cpu_seconds += lane_job.active ? lane_job.active->get() : lane_job.result.get();
            P().counters.cpu_join_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - before_join).count();
        }
        const bool merge = remote_experts && verifying && decode.merge_experts;
        const bool local = s.local_active;
        if (merge) {
            if (lane_job.remote) lane_job.remote->get();
            else {
                const DeviceGuard guard(remote_experts->device);
                CUDA_CHECK(cudaStreamSynchronize(remote_experts->stream));
            }
            if (local) CUDA_CHECK(cudaStreamWaitEvent(s.stream, s.copy_done[0], 0));
            s.local_active = false;
        } else if (remote_experts && verifying) {
            receive_experts(s, floats(s.accumulated), size_t(P().S)*m.latent*sizeof(float));
            join_local(s, floats(s.accumulated), P().S);
        }
        const auto tail = [&] {
            if (merge) {
                kernels::nano_merge_rows(reinterpret_cast<const float*>(remote_experts->host_result.p),
                                         local ? floats(s.local_sum) : nullptr,
                                         host ? reinterpret_cast<const float*>(pair_outputs.p) : nullptr,
                                         floats(s.accumulated), P().S * m.latent, s.stream);
            } else if (host) {
                CUDA_CHECK(cudaMemcpyAsync(s.expert_out.p, pair_outputs.p, P().S * m.latent * sizeof(float),
                                           cudaMemcpyHostToDevice, s.stream));
                kernels::axpy(floats(s.accumulated), floats(s.expert_out), 1.0F, P().S * m.latent, s.stream);
            }
            float* latent = floats(s.latent) + P().chunk_off * m.latent;
            kernels::group_rms(floats(s.accumulated) + P().chunk_off * m.latent, model.values(p + "latent_norm"),
                               static_cast<int>(m.latent), 1, c.rms_norm_eps, latent, P().T, s.stream);
            project(s, p + "latent_up", latent, floats(s.update));
            kernels::axpy(floats(s.update), floats(s.update2), 1.0F, static_cast<int>(c.hidden_size) * P().T, s.stream);
            write(s, floats(s.update), base + "ffn");
        };
        const int variant = (host ? 30 : 20) + P().S + (merge ? (local ? 100 : 200) : 0);
        if (window_graphs()) { run_graph(s, block, variant, tail); }
        else { tail(); }
    }

    // Profile: the time since the previous mark goes to `name` (the stream is waited for).
    void mark(Segment& s, const char* name) {
        if (!options.profile) { return; }
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        const auto now = std::chrono::steady_clock::now();
        if (name) {
            auto& entry = P().profile[name];
            entry.first += std::chrono::duration<double>(now - P().mark_time).count();
            ++entry.second;
        }
        P().mark_time = now;
    }

    // A span between segments: its residual rows on the host.
    struct Handoff {
        std::vector<float> residual;
        std::size_t rows     = 0;
        std::uint32_t first  = 0; // the span's first row in the context
    };
    Handoff handoffs[2];

    void embed(std::span<const std::int32_t> tokens, Handoff& pass) {
        const std::size_t width = c.hidden_size, wide = std::size_t{c.streams} * width, count = tokens.size();
        const auto start = std::chrono::steady_clock::now();
        pass.rows = count;
        pass.residual.resize(count * wide);
        float* residual = pass.residual.data();
        // A prompt repeats its tokens: each distinct row is decoded once, by the workers.
        std::map<std::int32_t, std::size_t> seen;
        std::vector<std::size_t> source(count), fresh;
        for (std::size_t t = 0; t < count; ++t) {
            const auto [at, inserted] = seen.try_emplace(tokens[t], t);
            source[t] = at->second;
            if (inserted) { fresh.push_back(t); }
        }
        pool.each(fresh.size(), [&](std::size_t index) {
            const std::size_t t = fresh[index];
            model.embedding(tokens[t], std::span(residual + t * wide, width));
        });
        const std::uint32_t streams = c.streams;
        pool.each(count, [&](std::size_t t) {
            float* row = residual + t * wide;
            if (source[t] != t) { std::copy_n(residual + source[t] * wide, width, row); }
            for (std::uint32_t stream = 1; stream < streams; ++stream) { std::copy_n(row, width, row + stream * width); }
        });
        if (options.profile) {
            auto& entry = P().profile["phase: embedding"];
            entry.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            ++entry.second;
        }
    }

    // A one-token GDP step has fixed pointers, scalar parameters and grid sizes.
    // Capture only the independent subgraph; the attention row and expert slots vary.
    template<class Work>
    void run_mixer_graph(Segment& s, std::size_t block, Work&& work) {
        const int variant = verifying ? 1 + P().S : decode.candidate_q8 ? 2 : decode.short_tiles ? 1 : 0;
        run_graph(s, block, variant, work);
    }

    bool window_graphs() const {
        return verifying && model.nano() && options.overlap_nano_experts && decode.graph_mixer && !decode.events;
    }

    // Keys 0..5 are mixers, 12..14 route windows, 22..24 and 32..34
    // are tails without/with host experts and 41..43 are rollback depths.
    template<class Work>
    void run_graph(Segment& s, std::size_t block, int variant, Work&& work) {
        auto& exec = s.mixer_graphs[{block, variant}];
        if (!exec) {
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal));
            try {
                work();
            } catch (...) {
                (void)cudaStreamEndCapture(s.stream, &graph);
                if (graph) { (void)cudaGraphDestroy(graph); }
                throw;
            }
            CUDA_CHECK(cudaStreamEndCapture(s.stream, &graph));
            const auto status = cudaGraphInstantiate(&exec, graph, 0);
            (void)cudaGraphDestroy(graph);
            CUDA_CHECK(status);
        }
        CUDA_CHECK(cudaGraphLaunch(exec, s.stream));
    }

    // Runs segment `index` over the span on the calling thread's scratch; the outputs (last
    // segment only) are the span's last token's.
    void stage(std::size_t index, Handoff& pass, std::vector<float>* hidden_out, std::vector<float>* logits_out,
               LaneJob* promotion = nullptr) {
        P().S = static_cast<int>(pass.rows);
        const std::uint32_t first_position = pass.first;
        P().position = first_position;
        // A block runs chunk by chunk (at most `capacity` tokens) over the span's residual rows.
        const auto chunks = [&](const auto& body) {
            for (std::size_t off = 0; off < static_cast<std::size_t>(P().S); off += capacity) {
                P().chunk_off = off;
                P().T         = static_cast<int>(std::min<std::size_t>(capacity, static_cast<std::size_t>(P().S) - off));
                P().position  = first_position + static_cast<std::uint32_t>(off);
                body();
            }
            P().position = first_position;
        };
        const std::size_t width = c.hidden_size;
        Segment& s = segments[index];
        const DeviceGuard guard(s.device);
        // Wall time of the stage (the phases below are only timed with options.profile, which
        // also waits for the stream at every mark).
        struct StageClock {
            std::pair<double, std::uint64_t>& entry;
            std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
            ~StageClock() {
                entry.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                ++entry.second;
            }
        } stage_clock{P().profile[index ? "wall: later segment" : "wall: first segment"]};
        mark(s, nullptr);
        // The residual crosses segments through the host: 3 x width floats per token.
        CUDA_CHECK(cudaMemcpyAsync(s.residual.p, pass.residual.data(), pass.residual.size() * 4, cudaMemcpyHostToDevice, s.stream));
        mark(s, "phase: residual to device");
        if (decode.events) { s.phases.clear(); stamp(s, "start"); }
        const auto& range = model.segments()[index];
        for (std::uint32_t block = range.begin; block < range.end; ++block) {
            const Block& kind      = c.blocks[block];
            const std::string base = "text/blocks/" + std::to_string(block) + "/";
            LaneJob lane_job;
            const auto mixer = [&] {
                if (kind.mixer == Mixer::None) { return; }
                chunks([&] {
                    read(s, s.residual, base + "attn_read", base + "mixer_norm", floats(s.x));
                    if (kind.mixer == Mixer::Gdp) { gdp(s, block, base); }
                    else { attention(s, block, base); }
                    write(s, floats(s.update), base + "attn");
                });
                stamp(s, kind.mixer == Mixer::Gdp ? "gdp" : "attention");
                mark(s, kind.mixer == Mixer::Gdp ? "phase: recurrent mixer" : "phase: attention");
            };
            const auto shared = [&] {
                P().chunk_off = 0, P().T = 1;
                read(s, s.residual, base + "ffn_read", base + "ffn_norm", floats(s.x2));
                shared_expert(s, base);
            };
            const bool graph = decode.graph_mixer && options.fast_matvec && !options.profile && !decode.events &&
                               kind.mixer == Mixer::Gdp && kind.ffn == Ffn::Moe && P().S == 1;
            const auto independent = [&] {
                const auto work = [&] { mixer(); shared(); };
                if (graph) { run_mixer_graph(s, block, work); }
                else { work(); }
            };
            const bool window_overlap = verifying && model.nano() && options.overlap_nano_experts && kind.ffn == Ffn::Moe;
            const bool early = decode.fast_router && decode.early_mixer && kind.ffn == Ffn::Moe && P().S == 1;
            mark(s, nullptr);
            if (kind.ffn == Ffn::Moe && P().S == 1) {
                P().chunk_off = 0, P().T = 1;
                read(s, s.residual, base + "moe/shortcut_read", base + "moe/shortcut_norm", floats(s.route));
                // Mixer and shared projections do not use the routed latent or accumulated rows.
                moe_route(s, block, base, independent);
                if (decode.overlap_cpu && !scratch0.on_cpu.empty()) {
                    scratch0.host_accumulated.resize(c.moe.latent);
                    lane_job.result = pool.submit([this] { return run_lane(); });
                }
            } else if (kind.ffn == Ffn::Moe && verifying) {
                P().chunk_off = 0, P().T = P().S;
                route_window(s, block, base, lane_job, [&] {
                    const auto work = [&] {
                        mixer();
                        read(s, s.residual, base + "ffn_read", base + "ffn_norm", floats(s.x2));
                        shared_expert(s, base);
                    };
                    if (decode.graph_mixer && !decode.events && kind.mixer == Mixer::Gdp) {
                        run_mixer_graph(s, block, work);
                    } else { work(); }
                });
            } else if (kind.ffn == Ffn::Moe) {
                // The experts read the block's input: every chunk is routed before any is mixed.
                chunks([&] {
                    read(s, s.residual, base + "moe/shortcut_read", base + "moe/shortcut_norm", floats(s.route));
                    moe_route_tokens(s, block, base);
                });
                moe_route_span(s, block);
            }
            mark(s, "phase: route + device experts");
            if (!window_overlap && verifying && decode.graph_mixer && !decode.events && kind.mixer == Mixer::Gdp) {
                // Window rows and all checkpoint addresses are fixed for the graph lifetime.
                P().chunk_off = 0, P().T = P().S;
                run_mixer_graph(s, block, mixer);
            } else if (!window_overlap && !early && graph) { independent(); }
            else if (!window_overlap && !early) { mixer(); }
            if (kind.ffn == Ffn::Dense) {
                chunks([&] {
                    read(s, s.residual, base + "ffn_read", base + "ffn_norm", floats(s.x));
                    project(s, base + "dense/up", floats(s.x), floats(s.hidden));
                    kernels::sqrelu(floats(s.hidden), static_cast<int>(c.dense_ffn_width) * P().T, c.moe.clamp_scale, s.stream);
                    project(s, base + "dense/down", floats(s.hidden), floats(s.update));
                    write(s, floats(s.update), base + "ffn");
                });
            } else if (kind.ffn == Ffn::Moe && P().S == 1) {
                if (!early && !graph) { shared(); }
                moe_finish(s, base, lane_job);
                write(s, floats(s.update), base + "ffn");
            } else if (kind.ffn == Ffn::Moe) {
                if (!verifying) { moe_experts_span(s, block); }
                mark(s, "phase: host experts");
                chunks([&] {
                    if (!window_overlap) {
                        read(s, s.residual, base + "ffn_read", base + "ffn_norm", floats(s.x2));
                    }
                    moe_finish_tokens(s, block, base, lane_job);
                });
            }
            stamp(s, "ffn tail");
            mark(s, "phase: ffn");
        }
        mark(s, nullptr);
        if (index + 1 < segments.size()) {
            CUDA_CHECK(cudaMemcpyAsync(pass.residual.data(), s.residual.p, pass.residual.size() * 4, cudaMemcpyDeviceToHost, s.stream));
            CUDA_CHECK(cudaStreamSynchronize(s.stream));
            s.tables_used = 0;
            resolve(s);
            mark(s, "phase: residual to host");
            if (promotion && options.expert_swaps_per_token && !place.empty()) {
                // In a single step the prefill scratch is idle. Snapshot routes before the
                // next segment appends its own. Frames, slots and heat are segment-local.
                scratch1.routed = scratch0.routed;
                scratch1.routed_blocks = scratch0.routed_blocks;
                scratch1.counters.expert_swaps = 0;
                promotion->result = pool.submit([this, &s] {
                    const DeviceGuard guard(s.device);
                    const auto start = std::chrono::steady_clock::now();
                    warm(s, scratch1);
                    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                });
            } else {
                warm_inline(s);
            }
            mark(s, "phase: warming");
            return;
        }
        if (verifying) {
            P().chunk_off = 0, P().T = P().S;
            read(s, s.residual, "text/final_read", "text/final_norm", floats(s.x));
            if (model.host_head().empty())
                project(s, model.weight("text/output_head"), floats(s.x), floats(pair_logits), "output_head", nullptr, P().S);
            else project(s, "text/output_head", floats(s.x), floats(pair_logits));
            pair_hidden_host.resize(P().S * width);

            CUDA_CHECK(cudaMemcpyAsync(pair_hidden_host.data(), s.x.p, P().S * width * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
            if (pick_only) {
                kernels::nano_pick(floats(pair_logits), c.vocab_size, P().S, static_cast<int*>(picks.p), s.stream);
                CUDA_CHECK(cudaMemcpyAsync(picked, picks.p, P().S * sizeof(int), cudaMemcpyDeviceToHost, s.stream));
            } else {
                pair_logits_host.resize(P().S * c.vocab_size);
                CUDA_CHECK(cudaMemcpyAsync(pair_logits_host.data(), pair_logits.p, pair_logits_host.size() * sizeof(float),
                                           cudaMemcpyDeviceToHost, s.stream));
            }
        } else if (hidden_out || logits_out) {
            P().chunk_off = pass.rows - 1, P().T = 1;
            read(s, s.residual, "text/final_read", "text/final_norm", floats(s.x));
            float* last = floats(s.x);
            if (hidden_out) {
                to_host(s, last, width);
                *hidden_out = P().host;
            }
            if (logits_out) {
                project(s, "text/output_head", last, floats(s.logits));
                stamp(s, "output head");
                to_host(s, floats(s.logits), c.vocab_size);
                *logits_out = P().host;
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        s.tables_used = 0;
        resolve(s);
        warm_inline(s);
    }

    void warm_inline(Segment& s) {
        if (!options.expert_swaps_per_token) { return; }
        const auto start = std::chrono::steady_clock::now();
        warm(s, P());
        P().counters.warm_wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    void finish(std::size_t count) {
        context_position += static_cast<std::uint32_t>(count);
        const std::uint64_t before = heat_tokens;
        heat_tokens += count;
        P().counters.tokens += count;
        if (before / kHeatHalfLife != heat_tokens / kHeatHalfLife) {
            for (float& value : heat) { value *= 0.5F; }
        }
    }

    // Advances by tokens.size() tokens (at most span_cap); the outputs are the last token's.
    void forward(std::span<const std::int32_t> tokens, std::vector<float>* hidden_out, std::vector<float>* logits_out) {
        if (tokens.empty() || tokens.size() > span_cap) {
            throw std::invalid_argument("Mistral 5 Program: a forward takes 1 to span_tokens tokens");
        }
        if (context_position + tokens.size() > options.max_context) { throw std::runtime_error("Mistral 5 Program: context is full"); }
        reserve_rows(context_position + tokens.size());
        if (helper_pending) { helper_pending = false, choose_helper(); }
        Handoff& pass = handoffs[0];
        pass.first    = context_position;
        P().routed.clear();
        P().routed_blocks.clear();
        embed(tokens, pass);
        LaneJob promotion;
        for (std::size_t index = 0; index < segments.size(); ++index) {
            const bool final_segment = index + 1 == segments.size();
            stage(index, pass, final_segment ? hidden_out : nullptr, final_segment ? logits_out : nullptr,
                  decode.overlap_warm && segments.size() == 2 && index == 0 ? &promotion : nullptr);
        }
        // Join before heat decay, the next token, or any prefill using scratch1.
        if (promotion.result.valid()) {
            const auto start = std::chrono::steady_clock::now();
            scratch0.counters.warm_async_seconds += promotion.result.get();
            scratch0.counters.warm_wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            scratch0.counters.expert_swaps += scratch1.counters.expert_swaps;
            scratch1.counters.expert_swaps = 0;
            scratch1.routed.clear();
            scratch1.routed_blocks.clear();
        }
        if (!verifying) { finish(tokens.size()); }
    }

    // Prefill of more than one span on two segments: the second segment takes span k on its own
    // thread while the calling thread runs the first segment over span k + 1. Each segment still
    // sees the spans in order, so every result is the one the serial order gives.
    void prefill(std::span<const std::int32_t> tokens, std::size_t limit) {
        if (limit > span_cap) { throw std::invalid_argument("prefill span exceeds allocated capacity"); }
        if (!limit) { limit = span_cap; }
        if (tokens.size() > options.max_context - context_position)
            throw std::runtime_error("Mistral 5 Program: context is full");
        // Validate the entire prompt before retiring slots or mutating any prefix.
        reserve_rows(context_position + tokens.size());
        if (!options.parallel_segments || segments.size() != 2 || tokens.size() <= limit) {
            while (!tokens.empty()) {
                const std::size_t count = std::min<std::size_t>(tokens.size(), limit);
                forward(tokens.first(count), nullptr, nullptr);
                tokens = tokens.subspan(count);
            }
            return;
        }
        if (helper_pending) { helper_pending = false, choose_helper(); }
        const std::size_t total = tokens.size();
        std::uint32_t first     = context_position;
        std::shared_future<void> latest, busy[2];
        std::exception_ptr failure;
        try {
            for (std::size_t span = 0; !tokens.empty(); ++span) {
                const std::size_t count = std::min<std::size_t>(tokens.size(), limit);
                Handoff& pass           = handoffs[span & 1U];
                if (busy[span & 1U].valid()) { busy[span & 1U].get(); } // its previous span has left the second segment
                pass.first = first;
                P().routed.clear();
                P().routed_blocks.clear();
                embed(tokens.first(count), pass);
                stage(0, pass, nullptr, nullptr);
                const std::shared_future<void> previous = latest;
                latest = std::async(std::launch::async, [this, &pass, previous] {
                             if (previous.valid()) { previous.get(); }
                             t_scratch = &scratch1;
                             scratch1.routed.clear();
                             scratch1.routed_blocks.clear();
                             stage(1, pass, nullptr, nullptr);
                         }).share();
                busy[span & 1U] = latest;
                first += static_cast<std::uint32_t>(count);
                tokens = tokens.subspan(count);
            }
        } catch (...) { failure = std::current_exception(); }
        for (std::shared_future<void>* pending : {&busy[0], &busy[1], &latest}) {
            if (!pending->valid()) { continue; }
            try {
                pending->get();
            } catch (...) {
                if (!failure) { failure = std::current_exception(); }
            }
        }
        // The second thread's counts, timings and last routes join the caller's.
        ProgramCounters& from = scratch1.counters;
        ProgramCounters& into = scratch0.counters;
        into.expert_hits += from.expert_hits, into.expert_misses += from.expert_misses;
        into.expert_bytes_read += from.expert_bytes_read, into.cpu_experts += from.cpu_experts;
        into.direct_uploads += from.direct_uploads;
        into.warm_wait_seconds += from.warm_wait_seconds;
        into.cpu_join_seconds += from.cpu_join_seconds;
        into.uploaded_experts += from.uploaded_experts, into.upload_seconds += from.upload_seconds;
        into.expert_swaps += from.expert_swaps, into.cpu_seconds += from.cpu_seconds;
        into.route_wait_seconds += from.route_wait_seconds;
        from = ProgramCounters{};
        for (const auto& [name, entry] : scratch1.profile) {
            scratch0.profile[name].first += entry.first;
            scratch0.profile[name].second += entry.second;
        }
        scratch1.profile.clear();
        scratch0.routed.insert(scratch0.routed.end(), scratch1.routed.begin(), scratch1.routed.end());
        scratch0.routed_blocks.insert(scratch0.routed_blocks.end(), scratch1.routed_blocks.begin(), scratch1.routed_blocks.end());
        if (failure) { std::rethrow_exception(failure); }
        finish(total);
    }
};

Program::Program(const Model& model, std::span<DeviceContext* const> devices, ProgramOptions options)
    : impl_(std::make_unique<Impl>(model, devices, options)) {}
Program::~Program() = default;

std::uint64_t Program::prefetch_experts(unsigned threads) {
    Impl& impl = *impl_;
    if (impl.model.nano()) { return 0; }
    constexpr std::uint64_t kChunk = 32ULL << 20;
    std::vector<std::pair<const std::byte*, std::uint64_t>> chunks;
    std::uint64_t total = 0;
    for (std::uint32_t block = 0; block < impl.c.blocks.size(); ++block) {
        if (impl.c.blocks[block].ffn != Ffn::Moe) { continue; }
        const StoredExpert first = impl.stored_expert(block, 0);
        for (const StoredMatrix* matrix : {&first.up, &first.down}) {
            // Experts of a block are stacked contiguously in the file.
            const std::uint64_t bytes = matrix->bytes * impl.c.moe.experts;
            const StoredMatrix whole{matrix->file, matrix->offset, bytes, matrix->format, {0, 0}};
            const std::byte* base = impl.mapped(whole);
            for (std::uint64_t at = 0; at < bytes; at += kChunk) { chunks.emplace_back(base + at, std::min(kChunk, bytes - at)); }
            total += bytes;
        }
    }
    std::atomic<std::size_t> next{0};
    const auto work = [&] {
        for (std::size_t index; (index = next.fetch_add(1)) < chunks.size();) {
#ifdef _WIN32
            WIN32_MEMORY_RANGE_ENTRY entry{const_cast<std::byte*>(chunks[index].first), chunks[index].second};
            if (PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0)) { continue; }
#endif
            volatile unsigned char sink = 0;
            for (std::uint64_t at = 0; at < chunks[index].second; at += 4096) {
                sink = sink + static_cast<unsigned char>(chunks[index].first[at]);
            }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned index = 1; index < std::max(threads, 1U); ++index) { pool.emplace_back(work); }
    work();
    for (auto& thread : pool) { thread.join(); }
    return total;
}
void Program::step(std::int32_t token, std::vector<float>* hidden, std::vector<float>* logits, DecodeOptions decode) {
    struct Reset {
        DecodeOptions& current;
        ~Reset() { current = {}; }
    } reset{impl_->decode};
    impl_->decode = decode;
    impl_->forward(std::span(&token, 1), hidden, logits);
}
bool Program::verify_pair(std::int32_t token, std::int32_t draft, std::vector<float>& hidden, std::vector<float>& logits,
                          std::vector<float>& first_hidden, DecodeOptions decode, std::int32_t* rejected_successor) {
    const std::int32_t tokens[] = {token, draft};
    std::vector<float> rows;
    const auto kept = verify_window(tokens, rows, logits, decode, rejected_successor);
    const auto width = impl_->c.hidden_size;
    first_hidden.assign(rows.begin(), rows.begin() + width);
    hidden.assign(rows.end() - width, rows.end());
    return kept == 2;
}

std::size_t Program::window_limit() const { return impl_->max_window(); }

std::size_t Program::verify_window(std::span<const std::int32_t> tokens, std::vector<float>& rows,
                                   std::vector<float>& logits, DecodeOptions decode, std::int32_t* rejected_successor, std::int32_t* greedy_pick) {
    auto& p = *impl_;
    const auto n = tokens.size();
    if (!p.options.paired_verification || n < 2 || n > window_limit() || p.capacity < n ||
        !p.options.host_experts || p.options.expert_swaps_per_token || p.options.profile || !p.options.fast_matvec ||
        std::any_of(tokens.begin(), tokens.end(), [&](auto id) { return static_cast<unsigned>(id) >= p.c.vocab_size; })) {
        throw std::invalid_argument("invalid verification window or placement");
    }
    struct Reset {
        Impl& p;
        ~Reset() { p.verifying = p.pick_only = false; p.decode = {}; }
    } reset{p};
    p.verifying = true;
    p.pick_only = greedy_pick != nullptr;
    p.decode = decode;
    p.forward(tokens, nullptr, nullptr);
    const auto width = p.c.hidden_size, vocab = p.c.vocab_size;
    const auto h = p.pair_hidden_host.begin(), l = p.pair_logits_host.begin();
    const auto pick = [&](std::size_t row) {
        if (p.pick_only) { return p.picked[row]; }
        const auto start = l + row * vocab;
        return static_cast<int>(std::max_element(start, start + vocab) - start);
    };
    std::size_t keep = 1;
    while (keep < n && pick(keep - 1) == tokens[keep]) { ++keep; }
    rows.assign(h, h + keep * width);
    if (greedy_pick) {
        logits.clear();
        *greedy_pick = pick(keep - 1);
    } else {
        logits.assign(l + (keep - 1) * vocab, l + keep * vocab);
    }
    if (keep < n) {
        if (rejected_successor) { *rejected_successor = pick(keep); }
        for (auto& s : p.segments) {
            const DeviceGuard guard(s.device);
            const auto& range = p.model.segments()[s.index];
            const auto rollback = [&] {
                for (auto i = range.begin; i < range.end; ++i) {
                    auto& b = p.blocks[i];
                    if (!b.after_first.p) { continue; }
                    std::size_t offset = (keep - 1) * (b.after_first.bytes / (p.max_window() - 1));
                    for (auto* buf : {&b.state, &b.query_history, &b.key_history, &b.value_history}) {
                        p.restore_checkpoint(b, *buf, offset, s.stream);
                        offset += buf->bytes;
                    }
                }
            };
            if (p.window_graphs()) { p.run_graph(s, range.begin, 40 + static_cast<int>(keep), rollback); }
            else { rollback(); }
            CUDA_CHECK(cudaStreamSynchronize(s.stream));
        }
    }
    // Only committed routes affect placement statistics. Operational counters
    // include the work spent computing a rejected row.
    auto& scratch = p.scratch0;
    for (std::size_t row = 0; row < keep; ++row) {
        for (std::size_t i = row; i < scratch.routed.size(); i += n) {
            const auto offset = scratch.routed_blocks[i] * p.c.moe.experts;
            for (const auto id : scratch.routed[i]) {
                ++p.route_counts[offset + id];
                p.heat[offset + id] += 1.0F;
            }
        }
        p.finish(1);
    }
    const auto count = scratch.routed.size() / n;
    for (std::size_t i = 0; i < count; ++i) {
        const auto src = n * i + keep - 1;
        if (src != i) { scratch.routed[i] = std::move(scratch.routed[src]); }
        scratch.routed_blocks[i] = scratch.routed_blocks[src];
    }
    scratch.routed.resize(count);
    scratch.routed_blocks.resize(count);
    return keep;
}

void Program::prefill(std::span<const std::int32_t> tokens, std::size_t span_limit) {
    impl_->prefill(tokens, span_limit);
}
void Program::save_prefix() { impl_->transfer_prefix(false); }
void Program::restore_prefix() { impl_->transfer_prefix(true); }
std::uint64_t Program::warm_turn(std::uint32_t budget) {
    auto& p = *impl_;
    if (!budget || p.place.empty()) { return 0; }
    if (p.remote_experts) throw std::logic_error("Nano offload requires fixed placement");
    p.prefix_valid = false;
    if (std::getenv("INFERNIX_M5_BATCH_WARM")) {
        std::uint64_t swaps = 0;
        for (auto& s : p.segments) {
            const DeviceGuard guard(s.device);
            swaps += p.warm_batch(s, budget);
        }
        p.scratch0.counters.expert_swaps += swaps;
        return swaps;
    }
    Impl::Scratch candidates;
    for (std::uint32_t b = 0; b < p.place.size(); ++b) {
        if (p.place[b].empty()) { continue; }
        candidates.routed_blocks.push_back(b);
        auto& ids = candidates.routed.emplace_back(p.place[b].size());
        std::iota(ids.begin(), ids.end(), 0U);
    }
    for (auto& s : p.segments) {
        const DeviceGuard guard(s.device);
        p.warm(s, candidates, budget);
    }
    p.scratch0.counters.expert_swaps += candidates.counters.expert_swaps;
    return candidates.counters.expert_swaps;
}
std::vector<std::size_t> Program::resident_slots() const {
    std::vector<std::size_t> result;
    for (const auto& segment : impl_->segments) { result.push_back(segment.slot_owner.size()); }
    return result;
}
void Program::reserve_rows(std::size_t rows) { impl_->reserve_rows(rows); }
void Program::reset() { impl_->reset(); }
std::uint32_t Program::position() const noexcept { return impl_->context_position; }
const ProgramCounters& Program::counters() const noexcept { return impl_->scratch0.counters; }
std::vector<std::pair<std::string, std::pair<double, std::uint64_t>>> Program::profile() const {
    return {impl_->scratch0.profile.begin(), impl_->scratch0.profile.end()};
}
const std::vector<std::vector<std::uint32_t>>& Program::routed() const noexcept { return impl_->scratch0.routed; }
std::span<const std::uint32_t> Program::route_counts() const noexcept { return impl_->route_counts; }

} // namespace infernix::models::mistral5

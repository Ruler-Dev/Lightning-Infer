#include "models/deepseek_v41/expert_residency.h"

#include "core/host_memory.h"
#include "core/read_only_file.h"
#include "core/weight_view.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <map>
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
} // namespace

struct ExpertResidency::Impl {
    const GgufStorage& storage;
    DeviceContext& device;
    std::uint32_t begin, end, experts;
    std::vector<std::uint64_t> sizes;
    std::vector<PinnedHostBuffer> host;
    DeviceBuffer resident, staging;
    std::unique_ptr<PinnedHostBuffer> landing;
    std::unique_ptr<ExpertClassCache> gpu_cache, host_cache;
    std::optional<ExpertClassCache::Lease> active;
    std::map<std::size_t, ReadOnlyFile> files;
    std::vector<std::byte> ring = std::vector<std::byte>(65 * 4096);
    ExpertCacheStats counters;

    Impl(const GgufStorage& source, std::uint32_t first, std::uint32_t last,
         std::uint32_t expert_count, DeviceContext& execution_device,
         const ExpertCacheOptions& options)
        : storage(source), device(execution_device), begin(first), end(last),
          experts(expert_count) {
        if (begin >= end || !experts ||
            std::uint64_t(end - begin) * experts > std::numeric_limits<std::uint32_t>::max() ||
            options.host_reserve_bytes < (4ULL << 30) ||
            options.host_reserve_bytes > (8ULL << 30)) {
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
        if ((options.device_bytes && options.device_bytes < largest) ||
            (options.host_bytes && options.host_bytes < largest)) {
            throw std::invalid_argument(
                "DeepSeek residency: expert budget must cover landing frame");
        }
        if (options.host_auto && options.host_bytes) {
            throw std::invalid_argument(
                "DeepSeek residency: choose automatic or explicit host budget");
        }
        landing      = std::make_unique<PinnedHostBuffer>(static_cast<std::size_t>(largest));
        auto regions = plan_expert_host_blocks(
            available_host_memory_bytes(), options.host_reserve_bytes,
            options.host_bytes ? options.host_bytes - largest : 0, options.host_auto, useful_bytes);
        for (const auto bytes : regions) {
            const auto available = available_host_memory_bytes();
            if (available < options.host_reserve_bytes ||
                bytes > available - options.host_reserve_bytes) {
                throw std::runtime_error("DeepSeek residency: RAM changed during pinned planning");
            }
            host.emplace_back(static_cast<std::size_t>(bytes));
        }
        host_cache = std::make_unique<ExpertClassCache>(sizes, regions);
        regions.clear();
        if (options.device_bytes) {
            regions.push_back((options.device_bytes - largest) / 256 * 256);
        }
        if (!regions.empty() && regions[0] == 0) { regions.clear(); }
        gpu_cache = std::make_unique<ExpertClassCache>(sizes, regions);
        resident  = DeviceBuffer(static_cast<std::size_t>(gpu_cache->capacity_bytes()));
        staging   = DeviceBuffer(static_cast<std::size_t>(largest));
        counters.host_capacity   = host_cache->capacity_bytes();
        counters.device_capacity = gpu_cache->capacity_bytes();
        counters.landing_bytes   = largest;
    }

    void settle() {
        const auto started = Clock::now();
        device.synchronize();
        counters.wait_seconds += elapsed(started);
        if (active) {
            gpu_cache->release(*active);
            active.reset();
        }
    }

    std::uint32_t key(std::uint32_t layer, std::uint32_t expert) const {
        if (layer < begin || layer >= end || expert >= experts) {
            throw std::out_of_range("DeepSeek residency: expert outside segment");
        }
        return (layer - begin) * experts + expert;
    }

    void read(const StoredMatrix& matrix, std::byte* destination) {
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
        std::uint64_t copied = 0;
        while (copied < matrix.bytes) {
            const auto at = matrix.offset + copied, block = at / 4096 * 4096;
            const auto skip      = at - block;
            const auto wanted    = std::min(matrix.bytes - copied, 64 * 4096 - skip);
            const auto requested = (skip + wanted + 4095) / 4096 * 4096;
            const auto received =
                file.read_direct(block, {aligned, static_cast<std::size_t>(requested)});
            if (received < skip + wanted) {
                throw std::runtime_error("DeepSeek residency: short original GGUF read");
            }
            std::memcpy(destination + copied, aligned + skip, static_cast<std::size_t>(wanted));
            copied += wanted;
            counters.read_bytes += received;
        }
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

    std::optional<std::array<Weight, 3>> load(std::uint32_t layer, std::uint32_t expert,
                                              std::span<const std::uint32_t> protect = {},
                                              bool retain_only                       = false) {
        const auto selected = key(layer, expert);
        const auto record   = storage.expert(layer, expert);
        if (offsets(record)[3] != sizes[selected]) {
            throw std::runtime_error("DeepSeek residency: layer class changed within expert bank");
        }
        settle();
        if (auto hit = gpu_cache->acquire(selected)) {
            active = *hit;
            ++counters.requests;
            ++counters.device_hits;
            return weights(record, static_cast<std::byte*>(resident.p) + hit->offset);
        }
        auto destination = gpu_cache->reserve(selected, protect);
        std::optional<ExpertClassCache::Lease> host_lease;
        bool host_loading = false;
        try {
            host_lease = host_cache->acquire(selected);
            if (host_lease) {
                ++counters.host_hits;
            } else {
                host_lease   = host_cache->reserve(selected, protect);
                host_loading = host_lease.has_value();
            }
            if (retain_only && !destination && !host_lease) { return {}; }
            ++counters.requests;
            auto* bytes = host_lease ? static_cast<std::byte*>(host[host_lease->region].data()) +
                                           host_lease->offset
                                     : static_cast<std::byte*>(landing->data());
            if (!host_lease || host_loading) {
                const auto started   = Clock::now();
                const auto positions = offsets(record);
                std::memset(bytes, 0, static_cast<std::size_t>(sizes[selected]));
                read(record.gate, bytes);
                read(record.up, bytes + positions[1]);
                read(record.down, bytes + positions[2]);
                counters.source_seconds += elapsed(started);
                ++counters.source_loads;
                if (host_loading) {
                    host_cache->publish(*host_lease);
                    host_loading = false;
                }
            }
            const auto started = Clock::now();
            auto* target = destination ? static_cast<std::byte*>(resident.p) + destination->offset
                                       : static_cast<std::byte*>(staging.p);
            CUDA_CHECK(cudaMemcpyAsync(target, bytes, static_cast<std::size_t>(sizes[selected]),
                                       cudaMemcpyHostToDevice, device.stream));
            device.synchronize();
            counters.upload_seconds += elapsed(started);
            counters.upload_bytes += sizes[selected];
            if (destination) {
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
            if (host_lease) {
                if (host_loading) {
                    host_cache->cancel(*host_lease);
                } else {
                    host_cache->release(*host_lease);
                }
            }
            if (destination && !active) { gpu_cache->cancel(*destination); }
            throw;
        }
    }
};

ExpertResidency::ExpertResidency(const GgufStorage& storage, std::uint32_t begin, std::uint32_t end,
                                 std::uint32_t experts, DeviceContext& device,
                                 const ExpertCacheOptions& options)
    : impl_(std::make_unique<Impl>(storage, begin, end, experts, device, options)) {}

ExpertResidency::~ExpertResidency() {
    impl_->device.bind_to_current_thread_noexcept();
    cudaStreamSynchronize(impl_->device.stream);
}

void ExpertResidency::touch(std::uint32_t layer, std::span<const std::int32_t> experts) {
    std::vector<std::uint32_t> keys;
    for (auto expert : experts) {
        if (expert < 0) { throw std::out_of_range("DeepSeek residency: negative route"); }
        keys.push_back(impl_->key(layer, static_cast<std::uint32_t>(expert)));
    }
    impl_->gpu_cache->touch(keys);
    impl_->host_cache->touch(keys);
}

std::array<Weight, 3> ExpertResidency::load(std::uint32_t layer, std::uint32_t expert) {
    impl_->device.bind_to_current_thread();
    return *impl_->load(layer, expert);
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
                                          std::uint32_t count_cap, std::uint32_t max_keys) {
    impl_->gpu_cache->seed_counts(state, count_cap);
    impl_->host_cache->seed_counts(state, count_cap);
    std::uint32_t loaded = 0;
    std::vector<std::uint32_t> protected_keys;
    for (auto key : state.ranked) {
        if (loaded >= max_keys) { break; }
        const auto bytes = impl_->sizes.at(key);
        if (bytes > impl_->gpu_cache->capacity_bytes() - impl_->gpu_cache->used_bytes() &&
            bytes > impl_->host_cache->capacity_bytes() - impl_->host_cache->used_bytes()) {
            continue;
        }
        if (impl_->load(impl_->begin + key / impl_->experts, key % impl_->experts, protected_keys,
                        true)) {
            protected_keys.push_back(key);
            ++loaded;
        }
    }
    impl_->settle();
    return loaded;
}

ExpertCacheStats ExpertResidency::stats() const { return impl_->counters; }

} // namespace infernix::models::deepseek_v41

#include "models/deepseek_v41/expert_residency.h"

#include "core/host_memory.h"
#include "core/device_guard.h"
#include "core/read_only_file.h"
#include "core/weight_view.h"
#include "models/deepseek_v41/expert_prefetch.h"
#include "models/deepseek_v41/expert_host_block.h"
#include "models/deepseek_v41/promotion_budget.h"

#include <algorithm>
#include <chrono>
#include <cmath>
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
    std::vector<ExpertHostBlock> host;
    DeviceBuffer resident, staging;
    std::unique_ptr<PinnedHostBuffer> landing;
    std::unique_ptr<ExpertClassCache> gpu_cache;
    std::optional<ExpertClassCache::Lease> active;
    std::map<std::size_t, ReadOnlyFile> files;
    std::vector<std::byte> ring;
    ExpertCacheStats counters;
    const ExpertCacheOptions options;
    ExpertPromotionBudget promotion_budget;
    std::unique_ptr<ExpertPrefetch> host_cache;
    ExpertResidency::HostReader host_reader;
    ExpertResidency::PeerServices peers;

    Impl(const GgufStorage& source, std::uint32_t first, std::uint32_t last,
         std::uint32_t expert_count, DeviceContext& execution_device,
         const ExpertCacheOptions& options)
        : storage(source), device(execution_device), begin(first), end(last), experts(expert_count),
          options(options),
          promotion_budget(options.promotion_bytes_per_round, options.promotion_seconds_per_round) {
        if (begin >= end || !experts ||
            std::uint64_t(end - begin) * experts > std::numeric_limits<std::uint32_t>::max() ||
            options.host_reserve_bytes < (4ULL << 30) ||
            options.host_reserve_bytes > (64ULL << 30) ||
            !std::isfinite(options.promotion_seconds_per_round) ||
            options.promotion_seconds_per_round < 0 ||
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
        constexpr std::uint64_t scratch_bytes = 65 * 4096;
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
                }, [](std::byte* pointer) { (void)cudaFreeHost(pointer); });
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
                if (host_reader &&
                    host_reader(begin + selected / experts, selected % experts, target)) {
                    return std::uint64_t(0);
                }
                const auto record = storage.expert(begin + selected / experts, selected % experts);
                const auto positions = offsets(record);
                if (positions[3] != target.size()) {
                    throw std::runtime_error("DeepSeek residency: expert class changed");
                }
                std::memset(target.data(), 0, target.size());
                auto bytes = read(record.gate, target.data());
                bytes += read(record.up, target.data() + positions[1]);
                bytes += read(record.down, target.data() + positions[2]);
                return bytes;
            },
            options.prefetch ? options.prefetch_queue_capacity : 0);
        counters.host_capacity   = host_cache->stats().capacity_bytes;
        counters.device_capacity = gpu_cache->capacity_bytes();
        counters.landing_bytes   = largest;
    }

    ~Impl() { host_cache.reset(); }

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
            if (!from_device) { host_lease = host_cache->load(selected, protect, false); }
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
            if (promotion_budget.admits(bytes)) {
                promotion_budget.complete(bytes, upload_seconds);
            } else {
                ++counters.upload_budget_overrides;
            }
            const bool local_backing = host_lease.has_value();
            if (host_lease) {
                if (promotion_allowed && !destination) { std::memcpy(landing_bytes, source, bytes); }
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
                        device.synchronize();
                    } else {
                        ++counters.demotion_denials;
                        for (auto victim : copied_victims) { retire_host_copies(victim); }
                        if (!peers.ready || !peers.ready(layer, expert)) {
                            store_anywhere(selected, [&](std::span<std::byte> output) {
                                std::memcpy(output.data(), landing_bytes, bytes);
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
        if (auto hit = gpu_cache->acquire(selected)) {
            active = *hit;
            ++counters.requests;
            ++counters.device_hits;
            return weights(record, static_cast<std::byte*>(resident.p) + hit->offset);
        }
        if (options.exclusive_tiers) {
            return load_exclusive(selected, record, protect, retain_only);
        }
        const bool promotion_allowed = promotion_budget.admits(sizes[selected]);
        std::optional<ExpertClassCache::Lease> destination;
        if (promotion_allowed) {
            destination = gpu_cache->reserve(selected, protect);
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
    : impl_(std::make_unique<Impl>(storage, begin, end, experts, device, options)) {}

ExpertResidency::~ExpertResidency() {
    impl_->host_cache.reset();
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

void ExpertResidency::prefetch(std::uint32_t layer, std::span<const std::int32_t> experts) {
    std::vector<std::uint32_t> keys;
    for (auto expert : experts) {
        if (expert < 0) { throw std::out_of_range("DeepSeek residency: negative prediction"); }
        keys.push_back(impl_->key(layer, static_cast<std::uint32_t>(expert)));
    }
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
    impl_->host_reader = std::move(reader);
}

void ExpertResidency::set_peer_services(PeerServices services) {
    drain_prefetch();
    impl_->peers = std::move(services);
}

bool ExpertResidency::host_resident(std::uint32_t layer, std::uint32_t expert) const {
    return impl_->host_cache->contains(impl_->key(layer, expert));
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
    if (!lease) { return false; }
    try {
        const DeviceGuard restore(impl_->device.device);
        impl_->device.bind_to_current_thread();
        const auto started = Clock::now();
        CUDA_CHECK(cudaMemcpyAsync(destination.data(),
            static_cast<const std::byte*>(impl_->resident.p) + lease->offset, destination.size(),
            cudaMemcpyDeviceToHost, impl_->device.stream));
        impl_->device.synchronize();
        impl_->counters.peer_device_read_seconds += elapsed(started);
        impl_->counters.peer_device_read_bytes += destination.size();
    } catch (...) {
        impl_->gpu_cache->release(*lease);
        throw;
    }
    impl_->gpu_cache->release(*lease);
    return true;
}

void ExpertResidency::discard_copy(std::uint32_t layer, std::uint32_t expert,
                                    bool include_device) {
    const auto selected = impl_->key(layer, expert);
    if (include_device) {
        if (const auto lease = impl_->gpu_cache->acquire(selected)) {
            impl_->gpu_cache->release(*lease);
            const DeviceGuard restore(impl_->device.device);
            impl_->device.bind_to_current_thread();
            impl_->settle();
            impl_->gpu_cache->discard_ready(selected);
        }
    }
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

void ExpertResidency::cancel_prefetch() { impl_->host_cache->cancel(); }

void ExpertResidency::drain_prefetch() { impl_->host_cache->drain(); }

void ExpertResidency::begin_round() {
    impl_->host_cache->check_error();
    impl_->promotion_budget.begin_round();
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
}

std::array<Weight, 3> ExpertResidency::load(std::uint32_t layer, std::uint32_t expert) {
    impl_->device.bind_to_current_thread();
    return *impl_->load(layer, expert);
}

bool ExpertResidency::device_resident(std::uint32_t layer, std::uint32_t expert) const {
    const auto lease = impl_->gpu_cache->acquire(impl_->key(layer, expert));
    if (!lease) { return false; }
    impl_->gpu_cache->release(*lease);
    return true;
}

bool ExpertResidency::promotion_allowed(std::uint32_t layer, std::uint32_t expert) const {
    return impl_->promotion_budget.admits(impl_->sizes.at(impl_->key(layer, expert)));
}

void ExpertResidency::on_host(std::uint32_t layer, std::uint32_t expert,
                              const std::function<void(const std::array<Weight, 3>&)>& execute) {
    if (!execute) { throw std::invalid_argument("DeepSeek CPU miss: missing executor"); }
    const auto selected = impl_->key(layer, expert);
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
                impl_->counters.upload_seconds += elapsed(started);
                impl_->counters.upload_bytes += bytes;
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
    return result;
}

} // namespace infernix::models::deepseek_v41

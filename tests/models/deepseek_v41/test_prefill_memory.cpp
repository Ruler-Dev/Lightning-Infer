#include "models/deepseek_v41/prefill_memory.h"
#include "models/deepseek_v41/gguf_relocation.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace infernix::models::deepseek_v41;

namespace {

constexpr std::uint64_t maximum_bytes = (std::numeric_limits<std::uint64_t>::max)();
constexpr std::uint64_t workspace_bytes = 16 * 1024 * 1024;

void require(bool value, const char* message) {
    if (!value) { throw std::runtime_error(message); }
}

template <typename Exception, typename Function>
void rejects(Function&& function) {
    bool rejected = false;
    try {
        function();
    } catch (const Exception&) { rejected = true; }
    require(rejected, "expected rejection");
}

PrefillMemoryGeometry release_geometry() {
    return {5120, 4, 6, 2304, 512, 8, 131072};
}

std::array<PrefillMemoryDevice, 2> split_devices() {
    return {{{0, 1, false, 8ULL * 1024 * 1024 * 1024, 0, 0, 0},
             {1, 1, true, 8ULL * 1024 * 1024 * 1024, workspace_bytes, 0, 32 * 1024 * 1024}}};
}

std::uint64_t oracle_frame(const PrefillMemoryGeometry& geometry) {
    const auto blocks = geometry.context_capacity / geometry.candidate_block_size +
                        (geometry.context_capacity % geometry.candidate_block_size != 0);
    const auto words = blocks / 32 + (blocks % 32 != 0);
    const std::array<std::uint64_t, 4> buffers{
        geometry.hidden_size * geometry.hc_mult * 4, geometry.hc_mult * 4,
        geometry.index_topk * 4, words * 4};
    std::uint64_t bytes = 0;
    for (const auto buffer : buffers) { bytes += ((buffer + 255) / 256) * 256; }
    return bytes;
}

std::uint64_t oracle_moe(const PrefillMemoryGeometry& geometry, std::uint32_t columns,
                         bool routed) {
    const std::uint64_t count = columns;
    const std::array<std::uint64_t, 6> buffers{
        count * geometry.hidden_size * 2, count * geometry.top_k_experts * 4,
        count * geometry.top_k_experts * 4, count * geometry.hidden_size * 4,
        routed ? count * geometry.hidden_size * 4 * geometry.top_k_experts : 0,
        count * (geometry.hc_mult + geometry.hc_mult * geometry.hc_mult) * 4};
    std::uint64_t bytes = 0;
    for (const auto buffer : buffers) { bytes += buffer; }
    return bytes;
}

std::vector<std::uint64_t> oracle_live_peaks(const PrefillMemoryGeometry& geometry,
                                           std::span<const PrefillMemoryDevice> devices,
                                           std::uint32_t columns) {
    std::vector<std::size_t> owners;
    std::size_t worker_segment = 0, worker_device = 0;
    for (std::size_t index = 0; index < devices.size(); ++index) {
        for (std::uint64_t segment = 0; segment < devices[index].segment_count; ++segment) {
            if (devices[index].moe_worker) {
                worker_segment = owners.size();
                worker_device = index;
            }
            owners.push_back(index);
        }
    }
    std::vector<std::uint64_t> retained(devices.size()), peaks(devices.size());
    for (std::size_t segment = 0; segment < owners.size(); ++segment) {
        const auto owner_device = owners[segment];
        retained[owner_device] += oracle_frame(geometry) * columns;
        auto live = retained;
        for (std::size_t index = 0; index < devices.size(); ++index) {
            live[index] += devices[index].unallocated_persistent_bytes;
        }
        live[owner_device] += oracle_moe(geometry, columns, segment == worker_segment);
        if (segment != worker_segment) {
            live[worker_device] += oracle_moe(geometry, columns, true) +
                                   devices[worker_device].borrowed_shared_weights_bytes;
        }
        for (std::size_t index = 0; index < devices.size(); ++index) {
            peaks[index] = (std::max)(peaks[index], live[index]);
        }
    }
    return peaks;
}

void check_maximal(const PrefillMemoryPlan& plan, std::uint32_t remaining) {
    if (!plan.chunk_columns) { return; }
    bool next_fails = false;
    for (const auto& device : plan.devices) {
        require(device.planned_bytes <= device.budget_bytes, "selected chunk exceeds budget");
        require(device.planned_bytes == device.fixed_bytes +
                    device.bytes_per_column * plan.chunk_columns,
                "planned byte report mismatch");
        next_fails = next_fails || device.budget_bytes - device.planned_bytes <
                                      device.bytes_per_column;
    }
    require(plan.chunk_columns == remaining || next_fails, "selected chunk is not maximal");
}

void test_geometry() {
    auto geometry = release_geometry();
    const auto terms = prefill_memory_terms(geometry);
    require(terms.frame_bytes_per_column == 86272, "release carry geometry");
    require(terms.owner_moe_bytes_per_column == 30848, "release owner MoE geometry");
    require(terms.routed_moe_bytes_per_column == 153728, "release routed MoE geometry");
    require(terms.tile_workspace_bytes == 6881280, "release fixed 128-column tile");
    require(prefill_borrowed_shared_bytes({1, 256, 257}) == 1024, "shared alignment");
    require(prefill_borrowed_shared_bytes({0, 0, 0}) == 0, "empty shared payload");
    for (const auto capacity : {1ULL, 255ULL, 256ULL, 257ULL, 16384ULL, 16385ULL, 131072ULL}) {
        geometry.context_capacity = capacity;
        require(prefill_memory_terms(geometry).frame_bytes_per_column == oracle_frame(geometry),
                "candidate mask rounding");
    }
    geometry.context_capacity = maximum_bytes;
    geometry.candidate_block_size = maximum_bytes;
    require(prefill_memory_terms(geometry).frame_bytes_per_column == 84480,
            "overflow-safe candidate ceil at uint64 maximum");
    geometry.candidate_block_size = 1;
    require(prefill_memory_terms(geometry).frame_bytes_per_column > 84480,
            "large candidate mask wrapped");
}

void test_budget_boundaries() {
    const auto geometry = release_geometry();
    auto devices = split_devices();
    const auto unrestricted = plan_prefill_memory(geometry, devices, 50000);
    require(unrestricted.chunk_columns > 17000, "unexpected fixed prompt cap");
    require(unrestricted.devices[0].bytes_per_column == 117120, "owner retained frame");
    require(unrestricted.devices[1].bytes_per_column == 240000, "worker retained frame");
    require(unrestricted.devices[1].fixed_bytes == 32 * 1024 * 1024, "borrowed shared fixed");
    const std::uint64_t reserve = 64 * 1024 * 1024;
    for (const auto columns : {1U, 127U, 128U, 129U, 4096U, 17000U}) {
        const auto fixed = devices[1].borrowed_shared_weights_bytes;
        devices[1].free_bytes = reserve + fixed + 240000ULL * columns;
        const auto exact = plan_prefill_memory(geometry, devices, 50000, {reserve, 0});
        require(exact.chunk_columns == columns, "exact worker boundary");
        check_maximal(exact, 50000);
        --devices[1].free_bytes;
        require(plan_prefill_memory(geometry, devices, 50000, {reserve, 0}).chunk_columns ==
                    columns - 1,
                "one byte below boundary");
    }
    devices = split_devices();
    devices[0].unallocated_persistent_bytes = 1024;
    devices[0].free_bytes = reserve + 1024 + 117120ULL * 4096;
    auto plan = plan_prefill_memory(geometry, devices, 17000, {reserve, 0});
    require(plan.chunk_columns == 4096, "minimum device capacity must win");
    check_maximal(plan, 17000);
    devices = split_devices();
    const auto cap = devices[1].borrowed_shared_weights_bytes + 240000ULL * 4096;
    plan = plan_prefill_memory(geometry, devices, 17000, {reserve, cap});
    require(plan.chunk_columns == 4096, "explicit scratch cap");
    require(plan.devices[1].budget_bytes == cap, "scratch cap report");
    require(plan_prefill_memory(geometry, devices, 17, {reserve, cap}).chunk_columns == 17,
            "remaining prompt bound");
    require(plan_prefill_memory(geometry, devices, 17000, {0, 1}).chunk_columns == 0,
            "one-byte explicit cap must not mean unlimited");
    for (const auto free : std::array<std::uint64_t, 3>{0, reserve - 1, reserve}) {
        devices[0].free_bytes = free;
        require(plan_prefill_memory(geometry, devices, 17000, {reserve, 0}).chunk_columns == 0,
                "headroom subtraction must saturate");
    }
    devices = split_devices();
    devices[1].free_bytes = devices[1].borrowed_shared_weights_bytes;
    require(plan_prefill_memory(geometry, devices, 1).chunk_columns == 0, "fixed-only budget");
    devices[1].unallocated_persistent_bytes = devices[1].free_bytes + 1;
    require(plan_prefill_memory(geometry, devices, 1).chunk_columns == 0,
            "pending persistent allocation exceeds free budget");
}

void test_lifetimes_and_resident_arena() {
    const auto geometry = release_geometry();
    for (const auto worker_first : {false, true}) {
        for (const auto worker_segments : {1ULL, 2ULL, 4ULL}) {
            auto split = split_devices();
            split[0].segment_count = 3;
            split[1].segment_count = worker_segments;
            split[0].free_bytes = split[1].free_bytes = 32ULL * 1024 * 1024 * 1024;
            if (worker_first) { std::swap(split[0], split[1]); }
            for (const auto columns : {1U, 127U, 128U, 129U, 4096U, 17000U}) {
                const auto plan = plan_prefill_memory(geometry, split, columns);
                require(plan.chunk_columns == columns, "lifetime test budget too small");
                const auto live = oracle_live_peaks(geometry, split, columns);
                for (std::size_t index = 0; index < split.size(); ++index) {
                    require(plan.devices[index].planned_bytes >= live[index],
                            "retained frames or simultaneous borrowed owner omitted");
                }
                check_maximal(plan, columns);
            }
        }
    }
    auto devices = split_devices();
    devices[1].resident_worker_workspace_bytes = 6881280;
    const auto exact_arena = plan_prefill_memory(geometry, devices, 17000);
    devices[1].resident_worker_workspace_bytes = maximum_bytes;
    const auto large_arena = plan_prefill_memory(geometry, devices, 17000);
    require(exact_arena.chunk_columns == large_arena.chunk_columns &&
                exact_arena.devices[1].planned_bytes == large_arena.devices[1].planned_bytes,
            "resident arena charged twice or falsely credited as free memory");
    devices[1].resident_worker_workspace_bytes = 6881279;
    rejects<std::invalid_argument>([&] { plan_prefill_memory(geometry, devices, 1); });
    const std::array<PrefillMemoryDevice, 1> single{
        {{7, 1, true, 240000ULL * 17000, workspace_bytes, 0, 32 * 1024 * 1024}}};
    const auto local = plan_prefill_memory(geometry, single, 17000);
    require(local.chunk_columns == 17000 && local.devices[0].fixed_bytes == 0,
            "single-segment worker must not pay borrowed shared weights");
    const auto local_live = oracle_live_peaks(geometry, single, 17000);
    require(local.devices[0].planned_bytes == local_live[0], "single-device payload oracle");
    devices = split_devices();
    devices[1].segment_count = 2;
    const auto colocated = plan_prefill_memory(geometry, devices, 17000);
    require(colocated.devices[1].peak_moe_bytes_per_column == 184576,
            "colocated owner and borrowed MoE must coexist");
}

// Residency-aware placement (owner_routed_storage): every owner keeps routed slots for all of its
// columns and combines locally; during an owner's layers the worker holds only the borrowed input
// and packed outputs (at worst every route) and never the owner's shared-expert weights.
void test_owner_routed_storage() {
    const auto geometry = release_geometry();
    PrefillMemoryOptions local;
    local.owner_routed_storage = true;
    for (const auto worker_first : {false, true}) {
        auto devices = split_devices();
        devices[0].segment_count  = 2;
        devices[1].borrowed_shared_weights_bytes = 0;
        devices[0].free_bytes = devices[1].free_bytes = 32ULL * 1024 * 1024 * 1024;
        if (worker_first) { std::swap(devices[0], devices[1]); }
        const auto owner  = worker_first ? 1 : 0;
        const auto worker = 1 - owner;
        for (const auto columns : {1U, 23U, 128U, 129U, 4096U, 17000U}) {
            const auto plan = plan_prefill_memory(geometry, devices, columns, local);
            require(plan.chunk_columns == columns, "owner routed storage budget too small");
            require(plan.devices[owner].peak_moe_bytes_per_column ==
                        plan.terms.routed_moe_bytes_per_column,
                    "owner must be charged its routed slots");
            const auto legacy = plan_prefill_memory(geometry, devices, columns);
            require(plan.devices[worker].bytes_per_column == legacy.devices[worker].bytes_per_column &&
                        plan.devices[worker].fixed_bytes == legacy.devices[worker].fixed_bytes,
                    "worker charge must not change");
            std::vector<std::uint64_t> live(devices.size()), peak(devices.size());
            const std::uint64_t count = columns;
            live[owner] = devices[owner].segment_count * oracle_frame(geometry) * count;
            live[worker] = devices[worker].segment_count * oracle_frame(geometry) * count;
            for (std::size_t index = 0; index < devices.size(); ++index) {
                peak[index] = live[index];
            }
            // Owner layers: owner PromptMoe with routed slots; worker borrowed input + packed
            // outputs. Worker layers: worker PromptMoe with routed slots.
            peak[owner] += oracle_moe(geometry, columns, true);
            peak[worker] = (std::max)(
                peak[worker] + count * geometry.hidden_size * 2 +
                    count * geometry.top_k_experts * geometry.hidden_size * 4,
                live[worker] + oracle_moe(geometry, columns, true));
            for (std::size_t index = 0; index < devices.size(); ++index) {
                require(plan.devices[index].planned_bytes >= peak[index],
                        "owner routed storage live bytes omitted");
            }
            check_maximal(plan, columns);
        }
    }
    auto devices = split_devices();
    devices[0].free_bytes = 240000ULL * 100;
    const auto tight = plan_prefill_memory(geometry, devices, 1000, local);
    require(tight.devices[0].bytes_per_column == 240000 && tight.chunk_columns == 100,
            "owner routed column charge (frame 86272 + routed 153728)");
}

void test_monotonicity_and_exhaustive_capacity() {
    const PrefillMemoryGeometry geometry{7, 3, 2, 5, 3, 3, 1000};
    auto devices = split_devices();
    devices[1].borrowed_shared_weights_bytes = 1024;
    std::uint32_t previous_columns = 0;
    for (std::uint64_t budget = 0; budget < 50000; budget += 113) {
        devices[1].free_bytes = budget;
        const auto plan = plan_prefill_memory(geometry, devices, 200);
        require(plan.chunk_columns >= previous_columns, "more free memory reduced chunk");
        previous_columns = plan.chunk_columns;
        std::uint32_t expected = 0;
        for (std::uint32_t columns = 1; columns <= 200; ++columns) {
            const auto required = 1024 + oracle_frame(geometry) * columns +
                                  oracle_moe(geometry, columns, true);
            if (required <= budget) { expected = columns; }
        }
        require(plan.chunk_columns == expected, "exhaustive payload oracle capacity");
        check_maximal(plan, 200);
    }
    devices = split_devices();
    previous_columns = 200;
    for (std::uint64_t reserve = 0; reserve < 100000; reserve += 137) {
        devices[0].free_bytes = 100000;
        const auto plan = plan_prefill_memory(geometry, devices, 200, {reserve, 0});
        require(plan.chunk_columns <= previous_columns, "more headroom increased chunk");
        previous_columns = plan.chunk_columns;
    }
    devices[1].borrowed_shared_weights_bytes = 1024;
    devices[0].free_bytes = 1000000;
    devices[1].free_bytes = 1000000;
    previous_columns = 0;
    for (std::uint64_t cap = 1; cap < 100000; cap += 251) {
        const auto plan = plan_prefill_memory(geometry, devices, 200, {0, cap});
        require(plan.chunk_columns >= previous_columns, "larger cap reduced chunk");
        previous_columns = plan.chunk_columns;
        check_maximal(plan, 200);
    }
    const auto release = release_geometry();
    devices = split_devices();
    const auto terms = prefill_memory_terms(release);
    std::mt19937 random(170004096);
    for (unsigned trial = 0; trial < 300; ++trial) {
        devices[0].segment_count = 1 + random() % 4;
        devices[1].segment_count = 1 + random() % 4;
        devices[0].free_bytes = 1000000ULL + random();
        devices[1].free_bytes = 1000000ULL + random();
        const auto plan = plan_prefill_memory(release, devices, 17000);
        check_maximal(plan, 17000);
        require(plan.terms.tile_workspace_bytes == terms.tile_workspace_bytes,
                "tile scratch must not scale with prompt columns");
    }
}

void test_batched_budget_and_cuts() {
    struct Shape {
        unsigned hc_mult = 4, hidden_size = 5120, index_heads = 32, index_head_dim = 128;
        unsigned head_dim = 512, candidate_block_size = 8;
        unsigned hc_mixes() const { return 24; }
    };
    const auto sizes = prefill_batched_bytes(Shape{}, 8193);
    const auto front = (20480 + 52) * 128ULL * 4;
    const auto projected = (1024 + 4096 + 32) * 128ULL * 4;
    const auto index = (4096 * 2 + (8193 + 1025 + 1) * 4) * 32ULL;
    require(sizes.total(false, false) == front &&
                sizes.total(true, false) == front + projected &&
                sizes.total(true, true) == front + projected + index,
            "lazy attention allocations by segment");
    rejects<std::overflow_error>([] { prefill_batched_bytes(Shape{}, maximum_bytes); });
    require(prefill_engram_growth(1536, 100, 4, 6400, 2048) == 12800 &&
                prefill_engram_growth(64, 100, 4, 6400, 1024) == 0 &&
                prefill_engram_growth(1, 100, 4, 0, 0) == 116,
            "Engram replacement peak and reuse");

    auto devices = split_devices();
    devices[1].borrowed_shared_weights_bytes = 0;
    devices[1].unallocated_persistent_bytes = sizes.total(true, true);
    const auto g = release_geometry();
    const auto stride = oracle_frame(g) + oracle_moe(g, 1, true);
    const auto fit = front + projected + index + 1536 * stride;
    for (const auto bytes : {fit, fit - 1, fit - 500 * stride, fit - 768 * stride}) {
        devices[1].free_bytes = bytes;
        const auto plan = plan_prefill_memory(g, devices, 1536, {0, 0, true, true});
        require(plan.chunk_columns == (bytes == fit ? 1536U : 768U) &&
                    plan.devices[1].planned_bytes == front + projected + index +
                                                         plan.chunk_columns * stride,
                "expert-major cut and planned bytes");
    }
}

void test_chunk_sequence() {
    const auto geometry = release_geometry();
    const auto devices = split_devices();
    const auto cap = devices[1].borrowed_shared_weights_bytes + 240000ULL * 4096;
    std::vector<unsigned> visits(17000);
    std::vector<std::uint32_t> chunks;
    const std::uint32_t begin = 77;
    std::uint32_t position = begin;
    while (position < begin + visits.size()) {
        const auto remaining = static_cast<std::uint32_t>(begin + visits.size() - position);
        const auto plan = plan_prefill_memory(geometry, devices, remaining, {0, cap});
        require(plan.chunk_columns > 0 && plan.chunk_columns <= remaining,
                "chunk sequence must make bounded progress");
        check_maximal(plan, remaining);
        chunks.push_back(plan.chunk_columns);
        for (std::uint32_t column = 0; column < plan.chunk_columns; ++column) {
            require(++visits[position - begin + column] == 1, "chunk overlap");
        }
        position += plan.chunk_columns;
    }
    require(position == begin + visits.size(), "chunk sequence overshot prompt");
    require(std::all_of(visits.begin(), visits.end(), [](unsigned count) { return count == 1; }),
            "chunk sequence coverage gap");
    require(chunks == std::vector<std::uint32_t>{4096, 4096, 4096, 4096, 616},
            "17K prompt / 4K budget sequence");
}

void test_attention_scratch_budget() {
    auto geometry = release_geometry();
    const auto devices = split_devices();
    const auto serial = plan_prefill_memory(geometry, devices, 65536);
    geometry.attention_scratch_bytes_per_column = prefill_attention_scratch_bytes(512, 64, 4);
    require(prefill_attention_scratch_bytes(512, 64, 4, true) == 132224,
            "batched compressor must budget a group position per column");
    require(geometry.attention_scratch_bytes_per_column == 132220,
            "attention ledger must cover both Q/output, KV, coefficients and metadata");
    rejects<std::invalid_argument>([&] { prefill_attention_scratch_bytes(0, 64, 4); });
    rejects<std::overflow_error>([&] { prefill_attention_scratch_bytes(maximum_bytes, 64, 4); });
    const auto batched = plan_prefill_memory(geometry, devices, 65536);
    require(batched.chunk_columns < serial.chunk_columns,
            "attention scratch must reduce memory-limited prompt chunks");
    for (std::size_t index = 0; index < devices.size(); ++index) {
        const auto& before = serial.devices[index];
        const auto& after = batched.devices[index];
        require(after.bytes_per_column == before.bytes_per_column +
                    geometry.attention_scratch_bytes_per_column,
                "attention scratch must be charged beside simultaneously live MoE buffers");
        require(after.planned_bytes <= after.budget_bytes,
                "batched attention must stay inside each device byte budget");
        require(after.column_capacity ==
                    (after.budget_bytes - after.fixed_bytes) / after.bytes_per_column,
                "batch capacity must derive from device budget rather than a fixed chunk size");
    }
    geometry.attention_scratch_bytes_per_column = maximum_bytes;
    rejects<std::overflow_error>([&] { plan_prefill_memory(geometry, devices, 1); });
}

void test_attention_tile_scratch_budget() {
    auto geometry = release_geometry();
    geometry.attention_scratch_bytes_per_column = prefill_attention_scratch_bytes(512, 64, 4);
    const auto devices = split_devices();
    const auto before = plan_prefill_memory(geometry, devices, 8192);
    geometry.attention_tile_scratch_bytes = prefill_attention_tile_scratch_bytes(5120, 1280, 512, 64);
    const std::array<std::uint64_t, 7> tile_buffers{
        5120 * 128 * 2, 5120 * 128 * 4, 1280 * 128 * 4, 1280 * 128 * 2,
        1280 * 128 * 4, 512 * 128 * 4, 512 * 64 * 128 * 4};
    std::uint64_t tile_bytes = 0;
    for (const auto buffer : tile_buffers) { tile_bytes += buffer; }
    require(prefill_attention_tile_columns == 128 && tile_buffers.back() == 16 * 1024 * 1024 &&
                tile_bytes == geometry.attention_tile_scratch_bytes,
            "frontend ledger must cover seven buffers and cap raw Q at 16 MiB");
    const auto after = plan_prefill_memory(geometry, devices, 8192);
    for (std::size_t index = 0; index < devices.size(); ++index) {
        require(after.devices[index].fixed_bytes == before.devices[index].fixed_bytes + tile_bytes &&
                    after.devices[index].bytes_per_column == before.devices[index].bytes_per_column,
                "frontend tile must be charged once, independently of full-chunk Q/KV/output");
    }
    for (const std::uint32_t columns : {1, 127, 128, 129, 257, 8192}) {
        const std::array<std::uint64_t, 6> persistent_buffers{
            512ULL * 64 * columns * 2, 512ULL * columns * 2,
            512ULL * 64 * columns * 2, (2ULL * 4 + 4 * 4) * columns * 4,
            4ULL * columns * 4, 3ULL * columns * sizeof(std::int32_t)};
        std::uint64_t persistent_bytes = 0;
        for (const auto buffer : persistent_buffers) { persistent_bytes += buffer; }
        require(persistent_bytes == geometry.attention_scratch_bytes_per_column * columns,
                "persistent attention ledger must match every allocation at chunk boundaries");
        auto bounded = devices;
        for (std::size_t index = 0; index < devices.size(); ++index) {
            bounded[index].free_bytes = after.devices[index].fixed_bytes +
                                        after.devices[index].bytes_per_column * columns;
        }
        const auto exact = plan_prefill_memory(geometry, bounded, 8192);
        require(exact.chunk_columns == columns, "tile ledger must retain exact chunk capacity");
        check_maximal(exact, 8192);
        --bounded[0].free_bytes;
        require(plan_prefill_memory(geometry, bounded, 8192).chunk_columns == columns - 1,
                "one byte below a tile-inclusive chunk budget must reduce capacity");
    }
    for (std::size_t index = 0; index < 4; ++index) {
        std::array<std::uint64_t, 4> dimensions{5120, 1280, 512, 64};
        dimensions[index] = 0;
        rejects<std::invalid_argument>([&] {
            prefill_attention_tile_scratch_bytes(dimensions[0], dimensions[1],
                                                 dimensions[2], dimensions[3]);
        });
        dimensions[index] = maximum_bytes;
        rejects<std::overflow_error>([&] {
            prefill_attention_tile_scratch_bytes(dimensions[0], dimensions[1],
                                                 dimensions[2], dimensions[3]);
        });
    }
    rejects<std::overflow_error>([&] {
        prefill_attention_tile_scratch_bytes(maximum_bytes / 6, maximum_bytes / 10, 1, 1);
    });
    rejects<std::overflow_error>([&] {
        prefill_attention_tile_scratch_bytes(maximum_bytes / 128 / 6, 1, 1, 1);
    });
    geometry.attention_tile_scratch_bytes = maximum_bytes;
    rejects<std::overflow_error>([&] { plan_prefill_memory(geometry, devices, 1); });
}

void test_rejections_and_overflow() {
    const auto geometry = release_geometry();
    auto devices = split_devices();
    rejects<std::invalid_argument>([&] { plan_prefill_memory(geometry, {}, 1); });
    rejects<std::invalid_argument>([&] { plan_prefill_memory(geometry, devices, 0); });
    rejects<std::invalid_argument>([&] { plan_prefill_memory(geometry, devices, 131073); });
    const std::array<std::uint64_t PrefillMemoryGeometry::*, 7> fields{
        &PrefillMemoryGeometry::hidden_size, &PrefillMemoryGeometry::hc_mult,
        &PrefillMemoryGeometry::top_k_experts, &PrefillMemoryGeometry::moe_intermediate_size,
        &PrefillMemoryGeometry::index_topk, &PrefillMemoryGeometry::candidate_block_size,
        &PrefillMemoryGeometry::context_capacity};
    for (const auto field : fields) {
        auto invalid = geometry;
        invalid.*field = 0;
        rejects<std::invalid_argument>([&] { prefill_memory_terms(invalid); });
    }
    for (std::size_t index = 0; index < 5; ++index) {
        auto invalid = geometry;
        invalid.*fields[index] = maximum_bytes;
        rejects<std::overflow_error>([&] { prefill_memory_terms(invalid); });
    }
    auto overflowing = geometry;
    overflowing.hidden_size = (maximum_bytes - 255) / 16;
    rejects<std::overflow_error>([&] { prefill_memory_terms(overflowing); });
    overflowing = geometry;
    overflowing.hc_mult = 1ULL << 32;
    rejects<std::overflow_error>([&] { prefill_memory_terms(overflowing); });
    overflowing = geometry;
    overflowing.moe_intermediate_size = maximum_bytes / 1280 + 1;
    rejects<std::overflow_error>([&] { prefill_memory_terms(overflowing); });
    devices[0].device = -1;
    rejects<std::invalid_argument>([&] { plan_prefill_memory(geometry, devices, 1); });
    devices = split_devices();
    devices[0].device = 1;
    rejects<std::invalid_argument>([&] { plan_prefill_memory(geometry, devices, 1); });
    devices = split_devices();
    devices[0].segment_count = 0;
    rejects<std::invalid_argument>([&] { plan_prefill_memory(geometry, devices, 1); });
    devices = split_devices();
    devices[0].moe_worker = true;
    rejects<std::invalid_argument>([&] { plan_prefill_memory(geometry, devices, 1); });
    devices = split_devices();
    devices[1].moe_worker = false;
    devices[1].borrowed_shared_weights_bytes = 0;
    rejects<std::invalid_argument>([&] { plan_prefill_memory(geometry, devices, 1); });
    devices = split_devices();
    devices[0].borrowed_shared_weights_bytes = 1;
    rejects<std::invalid_argument>([&] { plan_prefill_memory(geometry, devices, 1); });
    devices = split_devices();
    devices[0].segment_count = maximum_bytes;
    rejects<std::overflow_error>([&] { plan_prefill_memory(geometry, devices, 1); });
    devices = split_devices();
    devices[0].segment_count = maximum_bytes / 86272 + 1;
    rejects<std::overflow_error>([&] { plan_prefill_memory(geometry, devices, 1); });
    devices = split_devices();
    devices[1].unallocated_persistent_bytes = maximum_bytes;
    rejects<std::overflow_error>([&] { plan_prefill_memory(geometry, devices, 1); });
    rejects<std::overflow_error>([&] { prefill_borrowed_shared_bytes({maximum_bytes, 0, 0}); });
    rejects<std::overflow_error>([&] {
        prefill_borrowed_shared_bytes({maximum_bytes / 2, maximum_bytes / 2, 0});
    });
    devices = split_devices();
    devices[0].free_bytes = maximum_bytes;
    devices[1].free_bytes = maximum_bytes;
    check_maximal(plan_prefill_memory(geometry, devices, 17000), 17000);
    devices[1].unallocated_persistent_bytes =
        maximum_bytes - 240000 - devices[1].borrowed_shared_weights_bytes;
    const auto one_at_limit = plan_prefill_memory(geometry, devices, 17000);
    require(one_at_limit.chunk_columns == 1 &&
                one_at_limit.devices[1].planned_bytes == maximum_bytes,
            "largest byte budget must not overflow trial prompt multiplication");
    --devices[1].free_bytes;
    require(plan_prefill_memory(geometry, devices, 17000).chunk_columns == 0,
            "near-maximum insufficient budget must not wrap");
    devices = split_devices();
    devices[0].free_bytes = maximum_bytes;
    devices[1].free_bytes = maximum_bytes;
    auto large_extent = geometry;
    large_extent.context_capacity = (std::numeric_limits<std::uint32_t>::max)();
    large_extent.candidate_block_size = maximum_bytes;
    const auto bounded = plan_prefill_memory(
        large_extent, devices, (std::numeric_limits<std::uint32_t>::max)());
    require(bounded.chunk_columns ==
                static_cast<std::uint32_t>((std::numeric_limits<std::int32_t>::max)()),
            "chunk must fit Program signed tensor extent");
}

}

int main() {
    try {
        alignas(16) std::array<std::byte, 256> parent{}, destination{};
        infernix::Weight stored;
        stored.qtype = infernix::QType::GGUF_Q5_K;
        stored.layout = infernix::QuantLayout::GgufBlocks;
        stored.payload = parent.data();
        stored.payload_bytes = parent.size();
        stored.qdata = parent.data() + 4;
        stored.n = 1;
        stored.k = 256;
        const auto relocated = relocate_gguf_payload(stored, destination.data(), destination.size());
        require(relocated.payload == destination.data() &&
                    relocated.qdata == destination.data() + 4 &&
                    relocated.payload_bytes == stored.payload_bytes && relocated.n == stored.n &&
                    relocated.k == stored.k && stored.payload == parent.data(),
                "borrowed GGUF must rebase parent and preserve packed offset and metadata");
        rejects<std::invalid_argument>([&] {
            relocate_gguf_payload(stored, destination.data(), destination.size() - 1);
        });
        rejects<std::invalid_argument>([&] {
            relocate_gguf_payload(stored, destination.data() + 1, destination.size());
        });
        rejects<std::invalid_argument>([&] {
            relocate_gguf_payload(stored, nullptr, destination.size());
        });
        auto invalid = stored;
        invalid.qdata = parent.data() + parent.size();
        rejects<std::invalid_argument>([&] {
            relocate_gguf_payload(invalid, destination.data(), destination.size());
        });
        test_geometry();
        test_budget_boundaries();
        test_lifetimes_and_resident_arena();
        test_owner_routed_storage();
        test_monotonicity_and_exhaustive_capacity();
        test_batched_budget_and_cuts();
        test_chunk_sequence();
        test_attention_scratch_budget();
        test_attention_tile_scratch_budget();
        test_rejections_and_overflow();
        std::puts("DeepSeek prefill memory: CPU planner checks passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "DeepSeek prefill memory: %s\n", error.what());
        return 1;
    }
}

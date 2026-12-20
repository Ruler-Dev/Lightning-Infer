#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::models::deepseek_v41 {

struct PrefillMemoryGeometry {
    std::uint64_t hidden_size = 0, hc_mult = 0, top_k_experts = 0;
    std::uint64_t moe_intermediate_size = 0, index_topk = 0;
    std::uint64_t candidate_block_size = 0, context_capacity = 0;
    std::uint64_t attention_scratch_bytes_per_column = 0;
    std::uint64_t attention_tile_scratch_bytes = 0;
};

struct PrefillMemoryDevice {
    int device = -1;
    std::uint64_t segment_count = 0;
    bool moe_worker = false;
    std::uint64_t free_bytes = 0;
    std::uint64_t resident_worker_workspace_bytes = 0;
    std::uint64_t unallocated_persistent_bytes = 0;
    std::uint64_t borrowed_shared_weights_bytes = 0;
    // Scratch of the expert-major prefill MoE (ProgramToggles::prefill_expert_major) per chunk
    // column on this device (Q8_1 activations, SwiGLU rows, remote input and rows); 0 otherwise.
    std::uint64_t extra_bytes_per_column = 0;
};

struct PrefillMemoryOptions {
    std::uint64_t reserve_headroom_bytes = 0;
    std::uint64_t prefill_scratch_bytes = 0;
    // Residency-aware placement (ProgramToggles::prefill_local_moe): every owner segment keeps
    // packed routed outputs for all of its columns (it combines locally), so non-worker devices
    // are charged the routed MoE term instead of the owner term. The worker's per-column peak is
    // unchanged (its borrowed input plus packed outputs never exceed the routed term) and the
    // caller passes no borrowed shared-expert bytes because shared experts stay on their owner.
    bool owner_routed_storage = false;
    bool balance_expert_major = false;
};

struct PrefillMemoryTerms {
    std::uint64_t frame_bytes_per_column = 0;
    std::uint64_t owner_moe_bytes_per_column = 0;
    std::uint64_t routed_moe_bytes_per_column = 0;
    std::uint64_t tile_workspace_bytes = 0;
};

struct PrefillDeviceMemoryPlan {
    int device = -1;
    std::uint64_t budget_bytes = 0;
    std::uint64_t fixed_bytes = 0;
    std::uint64_t retained_frames_bytes_per_column = 0;
    std::uint64_t peak_moe_bytes_per_column = 0;
    std::uint64_t bytes_per_column = 0;
    std::uint64_t required_tile_workspace_bytes = 0;
    std::uint64_t column_capacity = 0;
    std::uint64_t planned_bytes = 0;
};

struct PrefillMemoryPlan {
    std::uint32_t chunk_columns = 0;
    PrefillMemoryTerms terms;
    std::vector<PrefillDeviceMemoryPlan> devices;
};

namespace prefill_memory_detail {

inline std::uint64_t add(std::uint64_t left, std::uint64_t right) {
    if (right > (std::numeric_limits<std::uint64_t>::max)() - left) {
        throw std::overflow_error("DeepSeek prefill memory: byte sum overflow");
    }
    return left + right;
}

inline std::uint64_t multiply(std::uint64_t left, std::uint64_t right) {
    if (left && right > (std::numeric_limits<std::uint64_t>::max)() / left) {
        throw std::overflow_error("DeepSeek prefill memory: byte product overflow");
    }
    return left * right;
}

inline std::uint64_t ceil_divide(std::uint64_t value, std::uint64_t divisor) {
    return value / divisor + (value % divisor != 0);
}

inline std::uint64_t aligned(std::uint64_t bytes) {
    return add(bytes, (256 - bytes % 256) % 256);
}

}

inline std::uint64_t
prefill_borrowed_shared_bytes(const std::array<std::uint64_t, 3>& payload_bytes) {
    std::uint64_t bytes = 0;
    for (const auto payload : payload_bytes) {
        bytes = prefill_memory_detail::add(bytes, prefill_memory_detail::aligned(payload));
    }
    return bytes;
}

inline std::uint64_t prefill_attention_scratch_bytes(std::uint64_t head_dim,
                                                      std::uint64_t heads,
                                                      std::uint64_t streams,
                                                      bool groups = false) {
    using namespace prefill_memory_detail;
    if (!head_dim || !heads || !streams) {
        throw std::invalid_argument("DeepSeek prefill attention: zero geometry");
    }
    const auto attention = multiply(head_dim, add(multiply(heads, 4), 2));
    const auto coefficients = multiply(add(multiply(streams, 3), multiply(streams, streams)), 4);
    return add(add(attention, coefficients), (groups ? 4 : 3) * sizeof(std::int32_t));
}

inline constexpr std::uint32_t prefill_attention_tile_columns = 128;
inline constexpr std::uint32_t prefill_indexer_columns = 32;

// These buffers are lazy but remain live together until run_prompt returns.
struct PrefillBatchedBytes {
    std::uint64_t residuals, hc, projected, query, scores, blocks, counts;

    std::uint64_t total(bool projections, bool indexer) const {
        using namespace prefill_memory_detail;
        auto bytes = add(residuals, hc);
        if (projections || indexer) { bytes = add(bytes, projected); }
        if (indexer) { bytes = add(bytes, add(add(query, scores), add(blocks, counts))); }
        return bytes;
    }
};

template <typename Config>
inline PrefillBatchedBytes prefill_batched_bytes(const Config& c, std::uint64_t capacity) {
    using namespace prefill_memory_detail;
    constexpr auto tile = prefill_attention_tile_columns * 4;
    constexpr auto sub = prefill_indexer_columns;
    const auto streams = c.hc_mult;
    const auto hc = add(add(multiply(3, streams), multiply(streams, streams)), c.hc_mixes());
    const auto width = multiply(c.index_heads, c.index_head_dim);
    const auto projection = add(multiply(2, c.head_dim), add(width, c.index_heads));
    if (!c.candidate_block_size) { throw std::invalid_argument("DeepSeek: zero block size"); }
    return {multiply(multiply(streams, c.hidden_size), tile), multiply(hc, tile),
            multiply(projection, tile), multiply(width, sub * 2), multiply(capacity, sub * 4),
            multiply(ceil_divide(capacity, c.candidate_block_size), sub * 4), sub * 4};
}

// Growth allocates the replacement before releasing the old buffer. The latter
// is already reflected in free_bytes, so charge the entire new allocation.
inline std::uint64_t prefill_engram_growth(std::uint64_t columns, std::uint64_t packed,
                                           std::uint64_t ids, std::uint64_t resident_rows,
                                           std::uint64_t resident_ids) {
    using namespace prefill_memory_detail;
    const auto n = (std::min<std::uint64_t>)(columns, prefill_attention_tile_columns);
    const auto rows = multiply(n, packed);
    const auto indices = multiply(multiply(n, ids), 4);
    return add(rows > resident_rows ? rows : 0, indices > resident_ids ? indices : 0);
}


inline std::uint64_t prefill_attention_tile_scratch_bytes(std::uint64_t hidden_size,
                                                          std::uint64_t q_lora_rank,
                                                          std::uint64_t head_dim,
                                                          std::uint64_t heads) {
    using namespace prefill_memory_detail;
    if (!hidden_size || !q_lora_rank || !head_dim || !heads) {
        throw std::invalid_argument("DeepSeek prefill attention tile: zero geometry");
    }
    const auto input = multiply(hidden_size, 6);
    const auto query_a = multiply(q_lora_rank, 10);
    const auto kv_raw = multiply(head_dim, 4);
    const auto query_raw = multiply(multiply(head_dim, heads), 4);
    return multiply(add(add(input, query_a), add(kv_raw, query_raw)),
                    prefill_attention_tile_columns);
}

inline PrefillMemoryTerms prefill_memory_terms(const PrefillMemoryGeometry& geometry) {
    using namespace prefill_memory_detail;
    if (!geometry.hidden_size || !geometry.hc_mult || !geometry.top_k_experts ||
        !geometry.moe_intermediate_size || !geometry.index_topk ||
        !geometry.candidate_block_size || !geometry.context_capacity) {
        throw std::invalid_argument("DeepSeek prefill memory: zero geometry");
    }
    PrefillMemoryTerms terms;
    const auto residual = aligned(multiply(multiply(geometry.hc_mult, geometry.hidden_size), 4));
    const auto previous = aligned(multiply(geometry.hc_mult, 4));
    const auto topk = aligned(multiply(geometry.index_topk, 4));
    const auto blocks = ceil_divide(geometry.context_capacity, geometry.candidate_block_size);
    const auto candidates = aligned(multiply(ceil_divide(blocks, 32), 4));
    terms.frame_bytes_per_column = add(add(residual, previous), add(topk, candidates));
    const auto coefficients = multiply(
        add(geometry.hc_mult, multiply(geometry.hc_mult, geometry.hc_mult)), 4);
    terms.owner_moe_bytes_per_column =
        add(add(multiply(geometry.hidden_size, 6), multiply(geometry.top_k_experts, 8)),
            coefficients);
    terms.routed_moe_bytes_per_column =
        add(terms.owner_moe_bytes_per_column,
            multiply(multiply(geometry.hidden_size, geometry.top_k_experts), 4));
    terms.tile_workspace_bytes =
        multiply(add(multiply(geometry.hidden_size, 6),
                     multiply(geometry.moe_intermediate_size, 10)),
                 128);
    return terms;
}

inline PrefillMemoryPlan plan_prefill_memory(const PrefillMemoryGeometry& geometry,
                                            std::span<const PrefillMemoryDevice> devices,
                                            std::uint32_t remaining_columns,
                                            PrefillMemoryOptions options = {}) {
    using namespace prefill_memory_detail;
    PrefillMemoryPlan result;
    result.terms = prefill_memory_terms(geometry);
    if (devices.empty() || !remaining_columns || remaining_columns > geometry.context_capacity) {
        throw std::invalid_argument("DeepSeek prefill memory: invalid prompt extent or layout");
    }
    std::uint64_t segments = 0;
    std::size_t workers = 0;
    for (std::size_t index = 0; index < devices.size(); ++index) {
        const auto& device = devices[index];
        if (device.device < 0 || !device.segment_count ||
            (!device.moe_worker && device.borrowed_shared_weights_bytes)) {
            throw std::invalid_argument("DeepSeek prefill memory: invalid device role");
        }
        for (std::size_t earlier = 0; earlier < index; ++earlier) {
            if (devices[earlier].device == device.device) {
                throw std::invalid_argument("DeepSeek prefill memory: duplicate device");
            }
        }
        segments = add(segments, device.segment_count);
        workers += device.moe_worker;
    }
    if (workers != 1) {
        throw std::invalid_argument("DeepSeek prefill memory: exactly one MoE worker required");
    }
    result.chunk_columns = (std::min)(remaining_columns,
        static_cast<std::uint32_t>((std::numeric_limits<std::int32_t>::max)()));
    result.devices.reserve(devices.size());
    for (const auto& device : devices) {
        PrefillDeviceMemoryPlan plan;
        plan.device = device.device;
        plan.budget_bytes = device.free_bytes > options.reserve_headroom_bytes
                                ? device.free_bytes - options.reserve_headroom_bytes
                                : 0;
        if (options.prefill_scratch_bytes) {
            plan.budget_bytes = (std::min)(plan.budget_bytes, options.prefill_scratch_bytes);
        }
        plan.fixed_bytes = add(device.unallocated_persistent_bytes,
                               geometry.attention_tile_scratch_bytes);
        plan.retained_frames_bytes_per_column =
            multiply(result.terms.frame_bytes_per_column, device.segment_count);
        plan.peak_moe_bytes_per_column = options.owner_routed_storage
                                             ? result.terms.routed_moe_bytes_per_column
                                             : result.terms.owner_moe_bytes_per_column;
        if (device.moe_worker) {
            plan.required_tile_workspace_bytes = result.terms.tile_workspace_bytes;
            if (device.resident_worker_workspace_bytes < plan.required_tile_workspace_bytes) {
                throw std::invalid_argument("DeepSeek prefill memory: resident tile arena too small");
            }
            plan.peak_moe_bytes_per_column = result.terms.routed_moe_bytes_per_column;
            if (segments > 1) {
                plan.fixed_bytes = add(plan.fixed_bytes, device.borrowed_shared_weights_bytes);
                if (device.segment_count > 1) {
                    plan.peak_moe_bytes_per_column =
                        add(plan.peak_moe_bytes_per_column, result.terms.owner_moe_bytes_per_column);
                }
            }
        }
        plan.bytes_per_column = add(
            add(plan.retained_frames_bytes_per_column, plan.peak_moe_bytes_per_column),
            add(geometry.attention_scratch_bytes_per_column, device.extra_bytes_per_column));
        plan.column_capacity = plan.budget_bytes > plan.fixed_bytes
                                   ? (plan.budget_bytes - plan.fixed_bytes) / plan.bytes_per_column
                                   : 0;
        result.chunk_columns = static_cast<std::uint32_t>(
            (std::min)(std::uint64_t(result.chunk_columns), plan.column_capacity));
        result.devices.push_back(plan);
    }
    // Keep the minimum number of passes at this capacity. Within each
    // capacity interval the cut is independent of small free-memory changes.
    if (options.balance_expert_major && result.chunk_columns &&
        result.chunk_columns < remaining_columns) {
        const auto passes = ceil_divide(remaining_columns, result.chunk_columns);
        result.chunk_columns = static_cast<std::uint32_t>(ceil_divide(remaining_columns, passes));
    }
    for (auto& plan : result.devices) {
        plan.planned_bytes = add(plan.fixed_bytes, multiply(plan.bytes_per_column,
                                                          result.chunk_columns));
    }
    return result;
}

}

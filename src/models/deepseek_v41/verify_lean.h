#pragma once

// Decode-shaped DSpark verification (ProgramToggles::verify_lean,
// INFERNIX_DEEPSEEK_DSPARK_VERIFY_LEAN): device helpers of program.cpp and the host-only plan of
// one verification layer's routed experts (unit tested without CUDA).
//
// A pass verifies C <= 6 consecutive columns. Every routed job (column, rank) of a layer gets one
// packed row of a [hidden, rows] buffer; the rows of one expert are consecutive, so the expert
// runs once on all the columns that selected it. Experts are packed by placement (this device's
// VRAM experts, then the worker's, then the CPU lane's), each group in ascending expert id, the
// jobs of one expert in column order. The combine then adds, per column, the six weighted
// contributions in rank order: exactly the decode step's sequence of manifold_hc_post calls.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::models::deepseek_v41 {

// At most 6 columns x 8 routes.
inline constexpr std::uint32_t verify_lean_max_rows = 48;

enum class VerifyPlacement : std::uint8_t { none, gpu, remote, cpu };

struct VerifyLeanPlan {
    struct Expert {
        std::uint32_t id = 0, first = 0, rows = 0; // packed rows [first, first + rows)
        VerifyPlacement placement = VerifyPlacement::none;
    };
    std::vector<Expert> experts;           // packing order
    std::vector<std::int32_t> slot;        // [column * top_k + rank] -> packed row
    std::vector<std::int32_t> column;      // [row] -> column of the job
    std::uint32_t rows = 0;
    std::uint32_t first_of[4]{};           // first row of each placement group (index = enum)
    std::uint32_t rows_of[4]{};            // rows of each placement group
    std::uint32_t experts_of[4]{};         // distinct experts of each placement group
};

// ids: [columns * top_k] routing ids of the pass (column-major as PromptMoe::chosen);
// placement(id) gives an expert's placement (never none). Throws on an invalid extent or id, or
// a duplicate expert within one column.
template <typename Placement>
VerifyLeanPlan plan_verify_lean(std::span<const std::int32_t> ids, std::uint32_t columns,
                                std::uint32_t top_k, std::uint32_t experts,
                                Placement&& placement) {
    if (!columns || !top_k || top_k > experts || ids.size() != std::size_t(columns) * top_k ||
        std::size_t(columns) * top_k > verify_lean_max_rows) {
        throw std::invalid_argument("DeepSeek verify lean: routing extent");
    }
    std::vector<std::vector<std::uint32_t>> jobs(experts);
    for (std::uint32_t column = 0; column < columns; ++column) {
        for (std::uint32_t rank = 0; rank < top_k; ++rank) {
            const auto id = ids[std::size_t(column) * top_k + rank];
            if (id < 0 || std::uint32_t(id) >= experts) {
                throw std::invalid_argument("DeepSeek verify lean: invalid expert ID");
            }
            for (std::uint32_t earlier = 0; earlier < rank; ++earlier) {
                if (ids[std::size_t(column) * top_k + earlier] == id) {
                    throw std::invalid_argument("DeepSeek verify lean: duplicate expert");
                }
            }
            jobs[std::uint32_t(id)].push_back(column * top_k + rank);
        }
    }
    // placement() is asked once per expert of the union, in ascending id order.
    std::vector<VerifyPlacement> where(experts, VerifyPlacement::none);
    for (std::uint32_t id = 0; id < experts; ++id) {
        if (jobs[id].empty()) { continue; }
        where[id] = placement(id);
        if (where[id] == VerifyPlacement::none) {
            throw std::logic_error("DeepSeek verify lean: expert without placement");
        }
    }
    VerifyLeanPlan plan;
    plan.slot.assign(std::size_t(columns) * top_k, -1);
    for (const auto group : {VerifyPlacement::gpu, VerifyPlacement::remote, VerifyPlacement::cpu}) {
        const auto index = static_cast<std::size_t>(group);
        plan.first_of[index] = plan.rows;
        for (std::uint32_t id = 0; id < experts; ++id) {
            if (jobs[id].empty() || where[id] != group) { continue; }
            plan.experts.push_back({id, plan.rows, std::uint32_t(jobs[id].size()), group});
            for (const auto job : jobs[id]) {
                plan.slot[job] = static_cast<std::int32_t>(plan.rows++);
                plan.column.push_back(static_cast<std::int32_t>(job / top_k));
            }
            ++plan.experts_of[index];
        }
        plan.rows_of[index] = plan.rows - plan.first_of[index];
    }
    return plan;
}

// target + target_columns[i] * target_pitch <- source + source_columns[i] * source_pitch, each
// column `column_bytes` bytes (exact copies; at most verify_lean_max_rows columns, distinct
// targets, disjoint ranges). Stream ordered, no host wait.
void verify_copy_columns(const void* source, std::size_t source_pitch, void* target,
                         std::size_t target_pitch, std::size_t column_bytes,
                         std::span<const std::int32_t> source_columns,
                         std::span<const std::int32_t> target_columns, cudaStream_t stream);

// For each column c < columns and feature d < hidden, in rank order r = 0..top_k-1:
//   result[c * hidden + d] = RN(result[c * hidden + d] +
//                               RN(weights[c * top_k + r] * routed[slots[c * top_k + r] * hidden + d]))
// i.e. bitwise the decode step's manifold_hc_post(contribution, weight, one, 1, result) per route.
void verify_routed_combine(float* result, const float* routed, const float* weights,
                           std::span<const std::int32_t> slots, int hidden, int columns,
                           int top_k, cudaStream_t stream);

} // namespace infernix::models::deepseek_v41

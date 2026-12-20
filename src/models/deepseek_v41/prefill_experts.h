#pragma once

// Expert-major prefill MoE device helpers (ProgramToggles::prefill_expert_major,
// INFERNIX_DEEPSEEK_PREFILL_EXPERT_MAJOR): grouped ds4 expert kernels (third_party/ds4/
// ds4_grouped_experts.cuh), the column gather of the exact fallback and the routed combine.
//
// A lane (one GPU computing a set of routed experts of one layer) owns `rows` packed job rows:
// the rows of one expert are consecutive, row r reads input column row_column[r] and writes its
// FP32 output row out[r * hidden]. A tile is (expert index, first row, rows <= tile_tokens).

#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::models::deepseek_v41 {

// Device arrays of one grouped launch (all on the launching device).
struct PrefillGroupedLaunch {
    const std::int32_t* tile_expert = nullptr; // [tiles]
    const std::int32_t* tile_row    = nullptr; // [tiles]
    const std::int32_t* tile_rows   = nullptr; // [tiles]
    const std::int32_t* row_column  = nullptr; // [rows]
    const void* const* gate         = nullptr; // [experts] GgufBlocks qdata
    const void* const* up           = nullptr;
    const void* const* down         = nullptr;
    std::int32_t tile_begin = 0, tiles = 0;
    QType gate_format = QType::GGUF_IQ2_XXS, down_format = QType::GGUF_IQ2_XXS;
};

// Formats served by the grouped kernels (the ds4 set: IQ1_M, IQ2_XXS, IQ2_XS, Q8_0) with
// hidden % 256 == 0 and width % 256 == 0.
[[nodiscard]] bool prefill_grouped_supported(const Weight& gate, const Weight& up,
                                             const Weight& down);

// Bytes of the Q8_1 activations of `columns` columns of `hidden` values, and of `rows` SwiGLU
// rows of `width` values.
[[nodiscard]] std::size_t prefill_q8_bytes(int hidden, int columns);
[[nodiscard]] std::size_t prefill_mid_bytes(int width, int rows);

// xq <- Q8_1(BF16 input [hidden, columns] contiguous), one block row per column (as ds4).
void prefill_quantize_input(const void* input_bf16, int hidden, int columns, void* xq,
                            cudaStream_t stream);

// Tile tokens served (4 or 8) and output rows per half-warp of the down kernel (1, 2 or 4).
[[nodiscard]] bool prefill_grouped_shape_supported(int tile_tokens, int down_rows);

// The grouped gate/up/SwiGLU and down launches of `launch` (mid: rows x prefill_mid_bytes(width,
// 1) bytes indexed by row; out: rows x hidden FP32). Each row's result equals
// ds4_routed_experts on that row alone (top_k 1, no router weight).
void prefill_grouped_experts(const PrefillGroupedLaunch& launch, const void* xq, void* mid,
                             float* out, int hidden, int width, float limit, int tile_tokens,
                             int down_rows, cudaStream_t stream);

// target[:, i] <- source[:, columns[i]] for i < count, `column_bytes` bytes per column (exact
// copies; columns is a device array).
void prefill_gather_columns(const void* source, std::size_t source_pitch, void* target,
                            std::size_t target_pitch, std::size_t column_bytes,
                            const std::int32_t* columns, int count, cudaStream_t stream);

// For each column c and feature d, in rank order r = 0..top_k-1:
//   result[c * hidden + d] = RN(result + RN(weights[c * top_k + r] *
//                                           rows[slots[c * top_k + r] * hidden + d]))
// i.e. bitwise the sequence of manifold_hc_post(contribution, weight, one, 1, result) calls of
// the layer-walk prefill. slots is a device array [columns * top_k].
void prefill_routed_combine(float* result, const float* rows, const float* weights,
                            const std::int32_t* slots, int hidden, int columns, int top_k,
                            cudaStream_t stream);

} // namespace infernix::models::deepseek_v41

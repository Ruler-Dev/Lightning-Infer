#pragma once

// Register-resident T=1 canonical projection rows and exact vector SwiGLU (AVX2 translation unit
// canonical_fused_avx2.cpp). Each output is the same 64-lane separate-multiply/add sum as
// canonical_projection_tile_avx2_unchecked and the GPU projection kernel: lane l accumulates
// elements l, l+64, l+128, l+192 of every 256-block in block order, then a 16/8/4/2/1 tree per
// 32-lane half and half0 + half1. Octet q of a block is lane register q mod 8, processed in natural
// order, so eight YMM accumulators hold the 64 lanes without a memory round trip. Decoded weights
// come from the stored scale times the stored code exactly as the block decoder computes them.
//
// These entry points are unchecked: callers validate formats, shapes, spans and the FP state
// (round-to-nearest, no FTZ/DAZ, exceptions masked) first. Nothing allocates, throws or locks.

#include "core/weight.h"

#include <cstddef>
#include <cstdint>

namespace infernix::models::deepseek_v41::cpu::detail {

struct FusedMatrixView {
    QType format;
    const std::byte* rows; // row-major original GGUF blocks, row r at rows + r * row_bytes
    std::size_t columns;   // K, a multiple of 256
    std::size_t row_bytes;
};

// output[t * output_stride + r - output_offset] = canonical dot(row r, x[t * columns ..]) for r in
// [first_row, last_row), t in [0, tokens). x holds FP32 values widened exactly from BF16.
// prefetch_rows > 0 prefetches each K segment that many rows ahead (the next rows of a tile read
// the same segment next; see canonical_fused_avx2.cpp).
void fused_projection_rows_avx2(const FusedMatrixView& matrix, const float* x, std::size_t tokens,
                                std::size_t first_row, std::size_t last_row, float* output,
                                std::size_t output_stride, std::size_t output_offset,
                                std::size_t prefetch_rows, bool batch_reuse = false) noexcept;

// Gate and up rows [first_row, last_row) for every token, then the canonical SwiGLU of each row:
// a = widen(round_bf16(portable_silu(min(g, limit)) * clamp(u, -limit, limit))) with g and u the
// BF16-rounded projections. Writes activation[t * activation_stride + r] (FP32 bits of the BF16
// activation, exactly what the down projection widens). Row count per call is at most 64.
void fused_gate_up_rows_avx2(const FusedMatrixView& gate, const FusedMatrixView& up, const float* x,
                             std::size_t tokens, std::size_t first_row, std::size_t last_row,
                             float limit, float* activation, std::size_t activation_stride,
                             std::size_t prefetch_rows, bool batch_reuse = false) noexcept;

// The canonical SwiGLU on count FP32 gate/up projections; activation_bf16 receives the BF16 bits.
void fused_swiglu_avx2(const float* gates, const float* ups, std::size_t count, float limit,
                       std::uint16_t* activation_bf16) noexcept;

// portable_silu applied lane-wise by the same correctly rounded operation sequence.
void fused_silu_avx2(const float* input, std::size_t count, float* output) noexcept;

// Exact BF16 -> FP32 widening (bit shift).
void widen_bf16_avx2(const std::uint16_t* input, std::size_t count, float* output) noexcept;

inline constexpr std::size_t fused_gate_up_max_rows = 64;

} // namespace infernix::models::deepseek_v41::cpu::detail

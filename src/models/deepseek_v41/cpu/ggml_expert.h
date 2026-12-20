#pragma once

// llama.cpp/ggml-style CPU expert kernels (INFERNIX_DEEPSEEK_CPU_GGML=1, CanonicalCpuKernel::ggml).
// Weights are read exactly as stored (original GGUF blocks, no repacking); activations are
// quantized once per projection input to Q8_K (IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S) or Q8_0
// (MXFP4) and every row is an integer dot product (AVX2 vec_dot kernels imported from llama.cpp,
// third_party/ggml-cpu-kernels). Gate/up are rounded to BF16 and finished with the canonical
// SwiGLU (fused_swiglu_avx2), so only the Q8 activation rounding and the integer/FP32 reduction
// order differ from the canonical path: results are close to, not bitwise equal to, the GPU.
//
// The row functions below are unchecked (callers validate formats, shapes and spans first) and
// never allocate, throw or lock. Rows of one call are independent, so any row split is valid.

#include "core/weight.h"
#include "models/deepseek_v41/cpu/canonical_fused.h"

#include <cstddef>
#include <cstdint>

namespace infernix::models::deepseek_v41::cpu {

// Formats of the ggml path (every canonical CPU format).
[[nodiscard]] constexpr bool ggml_cpu_format(QType format) noexcept {
    switch (format) {
    case QType::GGUF_IQ1_M:
    case QType::GGUF_IQ2_XXS:
    case QType::GGUF_IQ2_XS:
    case QType::GGUF_IQ2_S:
    case QType::GGUF_IQ3_XXS:
    case QType::GGUF_IQ3_S:
    case QType::GGUF_MXFP4: return true;
    default: return false;
    }
}

// AVX2, FMA3, F16C and OS YMM state.
[[nodiscard]] bool ggml_cpu_available() noexcept;

// Rows per team item: INFERNIX_DEEPSEEK_CPU_GGML_GATE_UP_ROWS (16) and _DOWN_ROWS (32), read
// once; the setter overrides them (tests, benchmarks). Results do not depend on these.
struct GgmlCpuRows {
    std::size_t gate_up = 16, down = 32;
};
[[nodiscard]] GgmlCpuRows ggml_cpu_rows();
void set_ggml_cpu_rows(GgmlCpuRows rows);

namespace detail {

// INFERNIX_DEEPSEEK_CPU_GGML_FAST_DOT=1 (default 0, read once; the setter overrides it): row dot
// kernels with a cheaper decode (IQ2_XXS: one signed-grid lookup per 8 weights) that produce the
// same integer lane sums and FP32 operations as the llama.cpp kernels, i.e. bitwise equal results.
[[nodiscard]] bool ggml_cpu_fast_dot();
void set_ggml_cpu_fast_dot(bool enabled);

inline constexpr std::size_t ggml_q8_k_block_bytes = 292; // block_q8_K: d, qs[256], bsums[16]
inline constexpr std::size_t ggml_q8_0_block_bytes = 34;  // block_q8_0: fp16 d, qs[32]

// Bytes of the quantized activation of one token with `columns` values (Q8_K blocks followed by
// Q8_0 blocks; the Q8_0 part is only filled/used when some consumer is MXFP4).
[[nodiscard]] constexpr std::size_t ggml_quantized_row_bytes(std::size_t columns) noexcept {
    return columns / 256 * ggml_q8_k_block_bytes + columns / 32 * ggml_q8_0_block_bytes;
}

// Quantizes 256 consecutive values (FP32, or BF16 widened exactly) into one Q8_K block at q8k
// and, if q80 is not null, eight Q8_0 blocks at q80. The Q8_K block is bitwise equal to
// ggml's quantize_row_q8_K_ref; the Q8_0 blocks to ggml's AVX2 quantize_row_q8_0.
void ggml_quantize_block_avx2(const float* values, std::byte* q8k, std::byte* q80) noexcept;
void ggml_quantize_block_bf16_avx2(const std::uint16_t* values, std::byte* q8k,
                                   std::byte* q80) noexcept;

// One row dot product against one token's quantized activation (layout of
// ggml_quantized_row_bytes: Q8_K part at q, Q8_0 part at q + columns / 256 * 292).
[[nodiscard]] float ggml_row_dot_avx2(const FusedMatrixView& matrix, std::size_t row,
                                      const std::byte* q) noexcept;

// output[t * output_stride + r] = dot(row r, q_input + t * q_stride) for r in [first, last).
void ggml_projection_rows_avx2(const FusedMatrixView& matrix, const std::byte* q_input,
                               std::size_t q_stride, std::size_t tokens, std::size_t first,
                               std::size_t last, float* output,
                               std::size_t output_stride) noexcept;

// Gate and up rows [first, last) for every token, BF16-rounded, then the canonical SwiGLU;
// activation[t * activation_stride + r] receives the widened BF16 activation.
void ggml_gate_up_rows_avx2(const FusedMatrixView& gate, const FusedMatrixView& up,
                            const std::byte* q_input, std::size_t q_stride, std::size_t tokens,
                            std::size_t first, std::size_t last, float limit, float* activation,
                            std::size_t activation_stride) noexcept;

} // namespace detail
} // namespace infernix::models::deepseek_v41::cpu

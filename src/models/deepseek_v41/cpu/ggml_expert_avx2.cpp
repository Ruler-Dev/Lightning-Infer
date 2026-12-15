// AVX2 row kernels of the ggml CPU expert path (ggml_expert.h). The integer dot products are the
// llama.cpp kernels in third_party/ggml-cpu-kernels; this file only quantizes activations, splits
// rows/tokens and applies the canonical SwiGLU.

#include "models/deepseek_v41/cpu/ggml_expert.h"

#include "ggml_x86_iq_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#if !defined(__AVX2__)
#    error Compile the ggml CPU expert kernels with AVX2.
#endif

namespace infernix::models::deepseek_v41::cpu::detail {
namespace {

static_assert(sizeof(block_q8_K) == ggml_q8_k_block_bytes);
static_assert(sizeof(block_q8_0) == ggml_q8_0_block_bytes);

using DotFunction = void (*)(int, float*, std::size_t, const void*, std::size_t, const void*,
                             std::size_t, int);

DotFunction dot_function(QType format) noexcept {
    switch (format) {
    case QType::GGUF_IQ2_XXS: return infernix_ggml_vec_dot_iq2_xxs_q8_K;
    case QType::GGUF_IQ2_XS: return infernix_ggml_vec_dot_iq2_xs_q8_K;
    case QType::GGUF_IQ2_S: return infernix_ggml_vec_dot_iq2_s_q8_K;
    case QType::GGUF_IQ3_XXS: return infernix_ggml_vec_dot_iq3_xxs_q8_K;
    case QType::GGUF_IQ3_S: return infernix_ggml_vec_dot_iq3_s_q8_K;
    case QType::GGUF_IQ1_M: return infernix_ggml_vec_dot_iq1_m_q8_K;
    case QType::GGUF_MXFP4: return infernix_ggml_vec_dot_mxfp4_q8_0;
    default: return nullptr;
    }
}

// Per-call dispatch state: the kernel and the offset of the activation part it consumes.
struct RowDot {
    DotFunction function;
    const std::byte* rows;
    std::size_t row_bytes;
    std::size_t q_offset;
    int columns;

    explicit RowDot(const FusedMatrixView& matrix) noexcept
        : function(dot_function(matrix.format)), rows(matrix.rows), row_bytes(matrix.row_bytes),
          q_offset(matrix.format == QType::GGUF_MXFP4
                       ? matrix.columns / 256 * ggml_q8_k_block_bytes
                       : 0),
          columns(static_cast<int>(matrix.columns)) {}

    float operator()(std::size_t row, const std::byte* q) const noexcept {
        float result = 0;
        function(columns, &result, 0, rows + row * row_bytes, 0, q + q_offset, 0, 1);
        return result;
    }
};

float horizontal_max(__m256 value) noexcept {
    auto half = _mm_max_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    half      = _mm_max_ps(half, _mm_movehl_ps(half, half));
    half      = _mm_max_ss(half, _mm_movehdup_ps(half));
    return _mm_cvtss_f32(half);
}

int horizontal_sum(__m256i value) noexcept {
    auto half = _mm_add_epi32(_mm256_castsi256_si128(value), _mm256_extracti128_si256(value, 1));
    half      = _mm_add_epi32(half, _mm_unpackhi_epi64(half, half));
    half      = _mm_add_epi32(half, _mm_shuffle_epi32(half, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(half);
}

// quantize_row_q8_K_ref for one block, vectorized: the same first-maximum selection, the same
// FP32 product iscale * x and round-to-nearest-even (nearest_int == cvtps under the default
// MXCSR rounding for |v| <= 127), the same 1 / iscale.
void quantize_q8_k(const float* x, block_q8_K* y) noexcept {
    const auto sign = _mm256_set1_ps(-0.0F);
    auto maximum    = _mm256_setzero_ps();
    for (int index = 0; index < QK_K; index += 8) {
        maximum = _mm256_max_ps(maximum, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + index)));
    }
    const float amax = horizontal_max(maximum);
    if (!(amax > 0)) {
        y->d = 0;
        std::memset(y->qs, 0, sizeof(y->qs));
        std::memset(y->bsums, 0, sizeof(y->bsums));
        return;
    }
    float max = 0;
    for (int index = 0; index < QK_K; ++index) {
        if (std::fabs(x[index]) == amax) {
            max = x[index];
            break;
        }
    }
    const float iscale = -127.F / max;
    const auto scale   = _mm256_set1_ps(iscale);
    const auto order   = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int group = 0; group < QK_K / 32; ++group) {
        const float* source = x + group * 32;
        const auto i0 = _mm256_cvtps_epi32(_mm256_mul_ps(scale, _mm256_loadu_ps(source)));
        const auto i1 = _mm256_cvtps_epi32(_mm256_mul_ps(scale, _mm256_loadu_ps(source + 8)));
        const auto i2 = _mm256_cvtps_epi32(_mm256_mul_ps(scale, _mm256_loadu_ps(source + 16)));
        const auto i3 = _mm256_cvtps_epi32(_mm256_mul_ps(scale, _mm256_loadu_ps(source + 24)));
        y->bsums[2 * group]     = static_cast<std::int16_t>(horizontal_sum(_mm256_add_epi32(i0, i1)));
        y->bsums[2 * group + 1] = static_cast<std::int16_t>(horizontal_sum(_mm256_add_epi32(i2, i3)));
        const auto packed = _mm256_permutevar8x32_epi32(
            _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3)), order);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y->qs + group * 32), packed);
    }
    y->d = 1 / iscale;
}

} // namespace

void ggml_quantize_block_avx2(const float* values, std::byte* q8k, std::byte* q80) noexcept {
    quantize_q8_k(values, reinterpret_cast<block_q8_K*>(q8k));
    if (q80) { infernix_ggml_quantize_row_q8_0(values, q80, QK_K); }
}

void ggml_quantize_block_bf16_avx2(const std::uint16_t* values, std::byte* q8k,
                                   std::byte* q80) noexcept {
    alignas(32) float widened[QK_K];
    for (int index = 0; index < QK_K; index += 8) {
        const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + index));
        _mm256_store_ps(widened + index,
                        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16)));
    }
    ggml_quantize_block_avx2(widened, q8k, q80);
}

float ggml_row_dot_avx2(const FusedMatrixView& matrix, std::size_t row,
                        const std::byte* q) noexcept {
    return RowDot(matrix)(row, q);
}

void ggml_projection_rows_avx2(const FusedMatrixView& matrix, const std::byte* q_input,
                               std::size_t q_stride, std::size_t tokens, std::size_t first,
                               std::size_t last, float* output,
                               std::size_t output_stride) noexcept {
    const RowDot dot(matrix);
    if (tokens == 1) {
        for (std::size_t row = first; row < last; ++row) { output[row] = dot(row, q_input); }
        return;
    }
    for (std::size_t row = first; row < last; ++row) {
        for (std::size_t token = 0; token < tokens; ++token) {
            output[token * output_stride + row] = dot(row, q_input + token * q_stride);
        }
    }
}

void ggml_gate_up_rows_avx2(const FusedMatrixView& gate, const FusedMatrixView& up,
                            const std::byte* q_input, std::size_t q_stride, std::size_t tokens,
                            std::size_t first, std::size_t last, float limit, float* activation,
                            std::size_t activation_stride) noexcept {
    constexpr std::size_t row_block = 32, token_block = 8;
    const RowDot gate_dot(gate), up_dot(up);
    alignas(32) float gates[row_block * token_block];
    alignas(32) float ups[row_block * token_block];
    alignas(32) std::uint16_t bits[row_block * token_block];
    for (std::size_t row0 = first; row0 < last; row0 += row_block) {
        const auto rows = std::min(row_block, last - row0);
        for (std::size_t token0 = 0; token0 < tokens; token0 += token_block) {
            const auto count = std::min(token_block, tokens - token0);
            for (std::size_t row = 0; row < rows; ++row) {
                for (std::size_t token = 0; token < count; ++token) {
                    const auto* q              = q_input + (token0 + token) * q_stride;
                    gates[token * rows + row] = gate_dot(row0 + row, q);
                    ups[token * rows + row]   = up_dot(row0 + row, q);
                }
            }
            fused_swiglu_avx2(gates, ups, rows * count, limit, bits);
            for (std::size_t token = 0; token < count; ++token) {
                float* destination = activation + (token0 + token) * activation_stride + row0;
                for (std::size_t row = 0; row < rows; ++row) {
                    const std::uint32_t widened = std::uint32_t{bits[token * rows + row]} << 16;
                    std::memcpy(destination + row, &widened, sizeof(float));
                }
            }
        }
    }
}

} // namespace infernix::models::deepseek_v41::cpu::detail

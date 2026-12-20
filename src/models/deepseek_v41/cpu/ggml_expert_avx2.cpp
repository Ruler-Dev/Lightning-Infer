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
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <atomic>
#include <bit>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(__AVX2__)
#    error Compile the ggml CPU expert kernels with AVX2.
#endif

namespace infernix::models::deepseek_v41::cpu::detail {
namespace {

static_assert(sizeof(block_q8_K) == ggml_q8_k_block_bytes);
static_assert(sizeof(block_q8_0) == ggml_q8_0_block_bytes);

using DotFunction = void (*)(int, float*, std::size_t, const void*, std::size_t, const void*,
                             std::size_t, int);

// ---- fast row dots (INFERNIX_DEEPSEEK_CPU_GGML_FAST_DOT, ggml_cpu_fast_dot) ----------------------
// Same per-block integer lane sums and the same FP32 operations, in the same order, as the
// llama.cpp kernels they replace, so the results are bitwise equal; only the decode differs.

// IQ2_XXS: grid and sign of an 8-weight group from one 15-bit index (grid byte | sign7 << 8) into
// a table of the signed grid (grid[g][k] * sign[s][k], sign[s][k] = -1 for bit k of s, k < 7,
// and for k = 7 when s has odd parity: keven_signs_q2xs). |signed| is the grid (8, 25 or 43,
// never 0), so maddubs(|w|, sign(q8, w)) == maddubs(grid, sign(q8, signs)) exactly.
const std::uint64_t* iq2xxs_signed_grid() noexcept {
    static const std::vector<std::uint64_t> table = [] {
        std::vector<std::uint64_t> result(256 * 128);
        for (unsigned sign = 0; sign < 128; ++sign) {
            const unsigned parity = static_cast<unsigned>(std::popcount(sign)) & 1U;
            for (unsigned grid = 0; grid < 256; ++grid) {
                std::uint64_t packed = 0;
                for (unsigned k = 0; k < 8; ++k) {
                    const auto value = static_cast<int>((iq2xxs_grid[grid] >> (8 * k)) & 0xFF);
                    const bool negative = k < 7 ? ((sign >> k) & 1U) != 0 : parity != 0;
                    const auto signed_value = static_cast<std::int8_t>(negative ? -value : value);
                    packed |= std::uint64_t(static_cast<std::uint8_t>(signed_value)) << (8 * k);
                }
                result[(std::size_t(sign) << 8) | grid] = packed;
            }
        }
        return result;
    }();
    return table.data();
}

float hsum_float_8(__m256 x) noexcept { // ggml's hsum_float_8, same operation order
    __m128 res = _mm256_extractf128_ps(x, 1);
    res        = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res        = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res        = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

void fast_dot_iq2_xxs(int n, float* s, std::size_t, const void* vx, std::size_t, const void* vy,
                      std::size_t, int) {
    const auto* x       = static_cast<const block_iq2_xxs*>(vx);
    const auto* y       = static_cast<const block_q8_K*>(vy);
    const auto* table   = iq2xxs_signed_grid();
    const int blocks    = n / QK_K;
    __m256 accumf       = _mm256_setzero_ps();
    for (int i = 0; i < blocks; ++i) {
        const float d =
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(x[i].d)))) * y[i].d;
        const auto* q2 = reinterpret_cast<const std::uint8_t*>(x[i].qs);
        const auto* q8 = y[i].qs;
        __m256i sumi_a = _mm256_setzero_si256(), sumi_b = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            std::uint64_t w0, w1;
            std::memcpy(&w0, q2 + ib32 * 8, 8);
            std::memcpy(&w1, q2 + ib32 * 8 + 8, 8);
            const auto lo0 = static_cast<std::uint32_t>(w0), hi0 = static_cast<std::uint32_t>(w0 >> 32);
            const auto lo1 = static_cast<std::uint32_t>(w1), hi1 = static_cast<std::uint32_t>(w1 >> 32);
            const std::uint64_t idx0 = _pdep_u64(lo0, 0x00FF00FF00FF00FFULL) |
                                       _pdep_u64(hi0, 0x7F007F007F007F00ULL);
            const std::uint64_t idx1 = _pdep_u64(lo1, 0x00FF00FF00FF00FFULL) |
                                       _pdep_u64(hi1, 0x7F007F007F007F00ULL);
            const __m256i w_1 = _mm256_set_epi64x(
                static_cast<long long>(table[idx0 >> 48]),
                static_cast<long long>(table[(idx0 >> 32) & 0xFFFF]),
                static_cast<long long>(table[(idx0 >> 16) & 0xFFFF]),
                static_cast<long long>(table[idx0 & 0xFFFF]));
            const __m256i w_2 = _mm256_set_epi64x(
                static_cast<long long>(table[idx1 >> 48]),
                static_cast<long long>(table[(idx1 >> 32) & 0xFFFF]),
                static_cast<long long>(table[(idx1 >> 16) & 0xFFFF]),
                static_cast<long long>(table[idx1 & 0xFFFF]));
            const __m256i q8_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + ib32 * 32));
            const __m256i q8_2 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + ib32 * 32 + 32));
            const __m256i dot1 = _mm256_maddubs_epi16(_mm256_sign_epi8(w_1, w_1),
                                                      _mm256_sign_epi8(q8_1, w_1));
            const __m256i dot2 = _mm256_maddubs_epi16(_mm256_sign_epi8(w_2, w_2),
                                                      _mm256_sign_epi8(q8_2, w_2));
            const auto ls1 = static_cast<short>(2 * (hi0 >> 28) + 1);
            const auto ls2 = static_cast<short>(2 * (hi1 >> 28) + 1);
            sumi_a = _mm256_add_epi32(sumi_a, _mm256_madd_epi16(dot1, _mm256_set1_epi16(ls1)));
            sumi_b = _mm256_add_epi32(sumi_b, _mm256_madd_epi16(dot2, _mm256_set1_epi16(ls2)));
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi_a, sumi_b)),
                                 accumf);
    }
    *s = 0.125F * hsum_float_8(accumf);
}

std::atomic<int>& fast_dot_state() {
    static std::atomic<int> state{-1};
    return state;
}

bool fast_dot_enabled() {
    auto value = fast_dot_state().load(std::memory_order_acquire);
    if (value < 0) {
        const char* text = std::getenv("INFERNIX_DEEPSEEK_CPU_GGML_FAST_DOT");
        value            = text && std::string(text) == "1" ? 1 : 0;
        if (text && *text && std::string(text) != "0" && std::string(text) != "1") {
            value = 0;
        }
        fast_dot_state().store(value, std::memory_order_release);
        if (value) { (void)iq2xxs_signed_grid(); }
    }
    return value != 0;
}

DotFunction dot_function(QType format) noexcept {
    if (fast_dot_enabled()) {
        switch (format) {
        case QType::GGUF_IQ2_XXS: return fast_dot_iq2_xxs;
        default: break;
        }
    }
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

bool ggml_cpu_fast_dot() { return fast_dot_enabled(); }

void set_ggml_cpu_fast_dot(bool enabled) {
    if (enabled) { (void)iq2xxs_signed_grid(); }
    fast_dot_state().store(enabled ? 1 : 0, std::memory_order_release);
}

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

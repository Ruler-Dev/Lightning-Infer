#include "models/mistral5/cpu/expert.h"

#include "ggml_x86_iq_kernels.h"

#include <immintrin.h>

#include <array>
#include <cmath>
#include <cstring>

namespace infernix::models::mistral5::cpu::detail {

namespace {

// NanoExpertTable validates the E4M3 bytes (positive finite or signed zero).
constexpr auto scales = [] {
    std::array<float, 256> table{};
    for (unsigned i = 1; i < 127; ++i) {
        const unsigned exponent = i >> 3;
        table[i] = exponent ? float((8 + (i & 7)) << (exponent - 1)) / 512.0F : float(i) / 512.0F;
    }
    return table;
}();

inline float horizontal_sum(__m256 a) noexcept {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

template<bool Pair>
void nano_dot(const std::byte* matrix, std::size_t columns, std::size_t first, std::size_t last,
              const float* x, float* out, const float* x2, float* out2) noexcept {
    constexpr std::size_t elements = 768 * 4096;
    const auto* factors = matrix + elements / 2;
    float multiplier;
    std::memcpy(&multiplier, factors + elements / 16, sizeof(multiplier));
    // Twice E2M1 fits in signed bytes. Interleave low and high nibbles in column order.
    const auto lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const auto mask = _mm_set1_epi8(15);
    for (auto r = first; r < last; ++r) {
        __m256 a = _mm256_setzero_ps(), b = a, a2 = a, b2 = a;
        for (std::size_t c = 0; c < columns; c += 16) {
            const auto i = r * columns + c;
            const auto packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(matrix + i / 2));
            const auto indices = _mm_and_si128(_mm_unpacklo_epi8(packed, _mm_srli_epi16(packed, 4)), mask);
            const auto codes = _mm_shuffle_epi8(lut, indices);
            const auto scale = _mm256_set1_ps(scales[std::to_integer<unsigned>(factors[i / 16])] * 0.5F);
            const auto lo = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes)));
            const auto hi = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(codes, 8))));
            a = _mm256_fmadd_ps(lo, _mm256_loadu_ps(x + c), a);
            b = _mm256_fmadd_ps(hi, _mm256_loadu_ps(x + c + 8), b);
            if constexpr (Pair) {
                a2 = _mm256_fmadd_ps(lo, _mm256_loadu_ps(x2 + c), a2);
                b2 = _mm256_fmadd_ps(hi, _mm256_loadu_ps(x2 + c + 8), b2);
            }
        }
        out[r - first] = multiplier * horizontal_sum(_mm256_add_ps(a, b));
        if constexpr (Pair) { out2[r - first] = multiplier * horizontal_sum(_mm256_add_ps(a2, b2)); }
    }
}

} // namespace

void nano_rows(const std::byte* matrix, std::size_t columns, std::size_t first, std::size_t last,
               const float* x, float* out, const float* x2, float* out2) noexcept {
    if (x2) { nano_dot<true>(matrix, columns, first, last, x, out, x2, out2); }
    else { nano_dot<false>(matrix, columns, first, last, x, out, nullptr, nullptr); }
}

std::size_t row_bytes(QType format, std::size_t columns) noexcept {
    switch (format) {
    case QType::GGUF_IQ2_XXS: return columns / 256 * 66;
    case QType::GGUF_Q2_K: return columns / 256 * 84;
    case QType::FP32: return columns * 4;
    default: return 0; // Nano stores two separate planes and has no contiguous row.
    }
}

void rows(QType format, const std::byte* matrix, std::size_t columns, const float* x,
          const std::byte* q, std::size_t first, std::size_t last, float* out) noexcept {
    if (format == QType::NVFP4_MUL) {
        nano_rows(matrix, columns, first, last, x, out);
        return;
    }
    const std::size_t stride = row_bytes(format, columns);
    const int n              = static_cast<int>(columns);
    if (format == QType::GGUF_IQ2_XXS && iq2_mode()) {
        const auto dot = iq2_mode()==2 ? infernix_iq2_simd_one : infernix_iq2_gather_one;
        for (std::size_t r = first; r < last; ++r) {
            dot(n, matrix + r * stride, q, out + (r - first));
        }
    } else if (format == QType::GGUF_IQ2_XXS) {
        for (std::size_t r = first; r < last; ++r) {
            infernix_ggml_vec_dot_iq2_xxs_q8_K(n, out + (r - first), 0, matrix + r * stride, 0, q, 0, 1);
        }
    } else if (format == QType::GGUF_Q2_K) {
        for (std::size_t r = first; r < last; ++r) {
            infernix_ggml_vec_dot_q2_K_q8_K(n, out + (r - first), 0, matrix + r * stride, 0, q, 0, 1);
        }
    } else {
        for (std::size_t r = first; r < last; ++r) {
            const float* row = reinterpret_cast<const float*>(matrix + r * stride);
            __m256 a = _mm256_setzero_ps(), b = _mm256_setzero_ps();
            std::size_t c = 0;
            for (; c + 16 <= columns; c += 16) {
                a = _mm256_fmadd_ps(_mm256_loadu_ps(row + c), _mm256_loadu_ps(x + c), a);
                b = _mm256_fmadd_ps(_mm256_loadu_ps(row + c + 8), _mm256_loadu_ps(x + c + 8), b);
            }
            float sum = horizontal_sum(_mm256_add_ps(a, b));
            for (; c < columns; ++c) { sum += row[c] * x[c]; }
            out[r - first] = sum;
        }
    }
}

// Keep the serial expert order. FP32 products fit exactly in FP64.
void nano_reduce(std::span<const ExpertView> list, const float* rows, float* output) noexcept {
    constexpr int width = 768;
    for (int d = 0; d < width; d += 16) {
        __m256d a = _mm256_setzero_pd(), b = a, c = a, e = a;
        const float* row = rows;
        for (const auto& entry : list) {
            const auto weight = _mm256_set1_pd(entry.weight);
            a = _mm256_fmadd_pd(weight, _mm256_cvtps_pd(_mm_loadu_ps(row + d)), a);
            b = _mm256_fmadd_pd(weight, _mm256_cvtps_pd(_mm_loadu_ps(row + d + 4)), b);
            c = _mm256_fmadd_pd(weight, _mm256_cvtps_pd(_mm_loadu_ps(row + d + 8)), c);
            e = _mm256_fmadd_pd(weight, _mm256_cvtps_pd(_mm_loadu_ps(row + d + 12)), e);
            row += width;
        }
        _mm_storeu_ps(output + d, _mm256_cvtpd_ps(a));
        _mm_storeu_ps(output + d + 4, _mm256_cvtpd_ps(b));
        _mm_storeu_ps(output + d + 8, _mm256_cvtpd_ps(c));
        _mm_storeu_ps(output + d + 12, _mm256_cvtpd_ps(e));
    }
}

void sqrelu(float* x, std::size_t count, float clamp) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        float v = x[i];
        if (!(v > 0)) { // tanh keeps the sign: nothing to compute for the zero half
            x[i] = 0;
            continue;
        }
        if (clamp > 0) { v = clamp * std::tanh(v / clamp); }
        x[i] = v * v;
    }
}

} // namespace infernix::models::mistral5::cpu::detail

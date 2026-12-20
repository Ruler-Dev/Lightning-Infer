#include "models/mistral5/cpu/expert.h"

#include "ggml_x86_iq_kernels.h"

#include <immintrin.h>

#include <cmath>

namespace infernix::models::mistral5::cpu::detail {

std::size_t row_bytes(QType format, std::size_t columns) noexcept {
    switch (format) {
    case QType::GGUF_IQ2_XXS: return columns / 256 * 66;
    case QType::GGUF_Q2_K: return columns / 256 * 84;
    default: return columns * 4;
    }
}

void rows(QType format, const std::byte* matrix, std::size_t columns, const float* x,
          const std::byte* q, std::size_t first, std::size_t last, float* out) noexcept {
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
            a = _mm256_add_ps(a, b);
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
            s        = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s        = _mm_add_ss(s, _mm_movehdup_ps(s));
            float sum = _mm_cvtss_f32(s);
            for (; c < columns; ++c) { sum += row[c] * x[c]; }
            out[r - first] = sum;
        }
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

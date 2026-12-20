#include "models/deepseek_v41/cpu/gguf_projection.h"
#include "ops/linear/gguf/blocks_cpu.h"

#include <array>
#include <immintrin.h>

#if !defined(__AVX2__) || defined(__AVX512F__)
#    error Compile this file for AVX2, not AVX-512.
#endif
#if !defined(_MSC_VER) && !defined(__FMA__)
#    error Compile this file with FMA enabled.
#endif

namespace infernix::models::deepseek_v41::cpu::detail {

void gguf_projection_tile_avx2_unchecked(QType format, std::span<const std::byte> weights,
                                         std::span<const std::uint16_t> input,
                                         std::span<float> output) {
    alignas(32) std::array<float, 256> activation;
    alignas(32) std::array<float, 256> decoded;
    alignas(32) float partials[gguf_projection_tile_rows][32] = {};
    const auto block                                          = gguf_block_shape(format);
    const auto blocks_per_row                                 = input.size() / block.elements;
    const auto row_bytes                                      = blocks_per_row * block.bytes;
    for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
        const auto* words = input.data() + block_index * block.elements;
        for (std::size_t value = 0; value < block.elements; value += 8) {
            const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(words + value));
            const auto bits   = _mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16);
            _mm256_store_ps(activation.data() + value, _mm256_castsi256_ps(bits));
        }
        for (std::size_t row = 0; row < output.size(); ++row) {
            ops::gguf::decode_blocks(
                format, weights.subspan(row * row_bytes + block_index * block.bytes, block.bytes),
                std::span(decoded).first(block.elements));
            auto sum0 = _mm256_load_ps(partials[row]);
            auto sum1 = _mm256_load_ps(partials[row] + 8);
            auto sum2 = _mm256_load_ps(partials[row] + 16);
            auto sum3 = _mm256_load_ps(partials[row] + 24);
            for (std::size_t value = 0; value < block.elements; value += 32) {
                sum0 = _mm256_fmadd_ps(_mm256_load_ps(decoded.data() + value),
                                       _mm256_load_ps(activation.data() + value), sum0);
                sum1 = _mm256_fmadd_ps(_mm256_load_ps(decoded.data() + value + 8),
                                       _mm256_load_ps(activation.data() + value + 8), sum1);
                sum2 = _mm256_fmadd_ps(_mm256_load_ps(decoded.data() + value + 16),
                                       _mm256_load_ps(activation.data() + value + 16), sum2);
                sum3 = _mm256_fmadd_ps(_mm256_load_ps(decoded.data() + value + 24),
                                       _mm256_load_ps(activation.data() + value + 24), sum3);
            }
            _mm256_store_ps(partials[row], sum0);
            _mm256_store_ps(partials[row] + 8, sum1);
            _mm256_store_ps(partials[row] + 16, sum2);
            _mm256_store_ps(partials[row] + 24, sum3);
        }
    }
    for (std::size_t row = 0; row < output.size(); ++row) {
        const auto combined = _mm256_add_ps(
            _mm256_add_ps(_mm256_load_ps(partials[row]), _mm256_load_ps(partials[row] + 8)),
            _mm256_add_ps(_mm256_load_ps(partials[row] + 16), _mm256_load_ps(partials[row] + 24)));
        auto reduced =
            _mm_add_ps(_mm256_castps256_ps128(combined), _mm256_extractf128_ps(combined, 1));
        reduced = _mm_add_ps(reduced, _mm_movehl_ps(reduced, reduced));
        reduced = _mm_add_ss(reduced, _mm_shuffle_ps(reduced, reduced, _MM_SHUFFLE(1, 1, 1, 1)));
        output[row] = _mm_cvtss_f32(reduced);
    }
}

} // namespace infernix::models::deepseek_v41::cpu::detail

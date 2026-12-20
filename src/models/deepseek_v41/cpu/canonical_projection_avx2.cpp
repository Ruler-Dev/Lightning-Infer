#include "models/deepseek_v41/cpu/canonical_projection.h"
#include "models/deepseek_v41/cpu/canonical_block_decode_avx2.h"
#include "ops/linear/gguf/blocks_cpu.h"

#include <algorithm>
#include <array>
#include <immintrin.h>

#if !defined(__AVX2__) || defined(__AVX512F__)
#    error Compile canonical projection for AVX2, not AVX-512.
#endif
#if defined(__FAST_MATH__)
#    error Canonical projection requires strict floating-point compilation.
#endif

#if defined(_MSC_VER)
#    pragma float_control(precise, on, push)
#    pragma fp_contract(off)
#elif defined(__clang__)
#    pragma clang fp contract(off)
#    pragma clang fp reassociate(off)
#elif defined(__GNUC__)
#    pragma GCC push_options
#    pragma GCC optimize("no-fast-math", "fp-contract=off")
#endif

namespace infernix::models::deepseek_v41::cpu::detail {

void canonical_projection_tile_avx2_unchecked(QType format, const std::byte* packed_rows,
                                              const std::uint16_t* input, float* output,
                                              std::size_t rows, std::size_t columns,
                                              std::size_t tokens, std::size_t output_stride,
                                              bool fast_blocks) {
    constexpr std::size_t tile_rows   = 8;
    constexpr std::size_t tile_tokens = 6;
    constexpr std::size_t lanes       = 64;
    const auto decoder = fast_blocks ? canonical_block_decoder_avx2_unchecked(format) : nullptr;
    const auto block_bytes            = canonical_superblock_bytes(format); // 256 values
    const auto lane_stride            = canonical_lane_stride(format);      // 64, MXFP4 32
    const auto blocks_per_row         = columns / 256;
    const auto row_bytes              = blocks_per_row * block_bytes;
    alignas(32) float activation[tile_tokens][256];
    alignas(32) std::array<float, 256> decoded;
    alignas(32) float partials[tile_rows][tile_tokens][lanes];
    for (std::size_t first_token = 0; first_token < tokens;) {
        const auto token_count = std::min(tile_tokens, tokens - first_token);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t token = 0; token < token_count; ++token) {
                std::fill_n(partials[row][token], lanes, 0.0F);
            }
        }
        for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
            for (std::size_t token = 0; token < token_count; ++token) {
                const auto* words = input + (first_token + token) * columns + block_index * 256;
                for (std::size_t value = 0; value < 256; value += 8) {
                    const auto packed =
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(words + value));
                    const auto bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16);
                    _mm256_store_ps(activation[token] + value, _mm256_castsi256_ps(bits));
                }
            }
            for (std::size_t row = 0; row < rows; ++row) {
                const auto* packed_block =
                    packed_rows + row * row_bytes + block_index * block_bytes;
                if (decoder) {
                    decoder(packed_block, decoded.data());
                } else {
                    ops::gguf::decode_blocks(format, {packed_block, block_bytes}, decoded);
                }
                // Lanes at or above the stride (MXFP4: 32..63) are never accumulated and stay +0.
                for (std::size_t token = 0; token < token_count; ++token) {
                    for (std::size_t lane = 0; lane < lane_stride; lane += 8) {
                        auto sums = _mm256_load_ps(partials[row][token] + lane);
                        for (std::size_t value = lane; value < 256; value += lane_stride) {
                            const auto products =
                                _mm256_mul_ps(_mm256_load_ps(decoded.data() + value),
                                              _mm256_load_ps(activation[token] + value));
                            sums = _mm256_add_ps(sums, products);
                        }
                        _mm256_store_ps(partials[row][token] + lane, sums);
                    }
                }
            }
        }
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t token = 0; token < token_count; ++token) {
                auto* sums = partials[row][token];
                for (std::size_t warp : {std::size_t{0}, std::size_t{32}}) {
                    for (std::size_t offset = 16; offset; offset /= 2) {
                        for (std::size_t lane = 0; lane < offset; ++lane) {
                            sums[warp + lane] = sums[warp + lane] + sums[warp + lane + offset];
                        }
                    }
                }
                output[(first_token + token) * output_stride + row] = sums[0] + sums[32];
            }
        }
        first_token += token_count;
    }
}

} // namespace infernix::models::deepseek_v41::cpu::detail

#if defined(_MSC_VER)
#    pragma float_control(pop)
#elif defined(__GNUC__) && !defined(__clang__)
#    pragma GCC pop_options
#endif

#include "models/deepseek_v41/cpu/canonical_block_decode_avx2.h"

#include <bit>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#if !defined(__AVX2__) || defined(__AVX512F__)
#    error Compile canonical block decode for AVX2, not AVX-512.
#endif
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#    error Canonical block decode requires strict floating-point compilation.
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
namespace {

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(block_iq1_m) == 56 && offsetof(block_iq1_m, qh) == 32 &&
              offsetof(block_iq1_m, scales) == 48);
static_assert(sizeof(block_iq2_xxs) == 66 && offsetof(block_iq2_xxs, qs) == 2);
static_assert(sizeof(block_iq2_xs) == 74 && offsetof(block_iq2_xs, qs) == 2 &&
              offsetof(block_iq2_xs, scales) == 66);

std::uint32_t read_byte(const std::byte* source) noexcept {
    return std::to_integer<std::uint32_t>(*source);
}

std::uint16_t read_word(const std::byte* source) noexcept {
    std::uint16_t result;
    std::memcpy(&result, source, sizeof(result));
    return result;
}

std::uint32_t read_dword(const std::byte* source) noexcept {
    std::uint32_t result;
    std::memcpy(&result, source, sizeof(result));
    return result;
}

float half_value(std::uint16_t word) noexcept {
    const auto sign     = static_cast<std::uint32_t>(word & 0x8000U) << 16;
    const auto exponent = (word >> 10) & 31U;
    const auto fraction = word & 1023U;
    if (exponent == 0) {
        if (fraction == 0) { return std::bit_cast<float>(sign); }
        const auto shift = std::countl_zero(fraction) - 21;
        return std::bit_cast<float>(sign | ((113U - shift) << 23) |
                                    (((fraction << shift) & 1023U) << 13));
    }
    const auto widened_exponent = exponent == 31 ? 255U : exponent + 112U;
    return std::bit_cast<float>(sign | (widened_exponent << 23) | (fraction << 13));
}

void decode_iq2_octet(std::uint64_t grid, std::uint32_t sign_index, float scale,
                      float* output) noexcept {
    const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&grid));
    const auto codes = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
    const auto masks = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const auto signs = _mm256_set1_epi32(ksigns_iq2xs[sign_index]);
    const auto negative = _mm256_cmpeq_epi32(_mm256_and_si256(signs, masks), masks);
    const auto factors = _mm256_blendv_ps(_mm256_set1_ps(1.0F), _mm256_set1_ps(-1.0F),
                                         _mm256_castsi256_ps(negative));
    const auto magnitudes = _mm256_mul_ps(_mm256_set1_ps(scale), codes);
    _mm256_storeu_ps(output, _mm256_mul_ps(magnitudes, factors));
}

void decode_iq2_xxs(const std::byte* source, float* output) noexcept {
    const auto base_scale = half_value(read_word(source));
    for (std::size_t group = 0; group < 8; ++group) {
        const auto* codes = source + 2 + 8 * group;
        const auto high   = read_dword(codes + 4);
        const float scale = base_scale * (0.5F + (high >> 28)) * 0.25F;
        for (std::size_t octet = 0; octet < 4; ++octet) {
            decode_iq2_octet(iq2xxs_grid[read_byte(codes + octet)],
                              (high >> (7 * octet)) & 127U, scale,
                              output + 32 * group + 8 * octet);
        }
    }
}

void decode_iq2_xs(const std::byte* source, float* output) noexcept {
    const auto base_scale = half_value(read_word(source));
    for (std::size_t group = 0; group < 16; ++group) {
        const auto local = (read_byte(source + 66 + group / 2) >> (4 * (group % 2))) & 15U;
        const float scale = base_scale * (0.5F + local) * 0.25F;
        for (std::size_t octet = 0; octet < 2; ++octet) {
            const auto packed = read_word(source + 2 + 4 * group + 2 * octet);
            decode_iq2_octet(iq2xs_grid[packed & 511U], packed >> 9, scale,
                              output + 16 * group + 8 * octet);
        }
    }
}

void decode_iq1_m(const std::byte* source, float* output) noexcept {
    const auto packed_half = (read_word(source + 48) >> 12) |
                             ((read_word(source + 50) >> 8) & 0x00F0U) |
                             ((read_word(source + 52) >> 4) & 0x0F00U) |
                             (read_word(source + 54) & 0xF000U);
    const auto base_scale = half_value(static_cast<std::uint16_t>(packed_half));
    for (std::size_t group = 0; group < 16; ++group) {
        const auto local = (read_word(source + 48 + 2 * (group / 4)) >> (3 * (group % 4))) & 7U;
        const float scale = base_scale * (2 * local + 1);
        const auto high   = read_byte(source + 32 + group);
        for (std::size_t octet = 0; octet < 2; ++octet) {
            const auto nibble = (high >> (4 * octet)) & 15U;
            const auto grid = iq1s_grid[read_byte(source + 2 * group + octet) |
                                       ((nibble & 7U) << 8)];
            const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&grid));
            const auto codes = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            const auto delta = _mm256_set1_ps(nibble & 8U ? -IQ1M_DELTA : IQ1M_DELTA);
            const auto shifted = _mm256_add_ps(codes, delta);
            _mm256_storeu_ps(output + 16 * group + 8 * octet,
                              _mm256_mul_ps(_mm256_set1_ps(scale), shifted));
        }
    }
}

}

CanonicalBlockDecoderAvx2 canonical_block_decoder_avx2_unchecked(QType format) noexcept {
    switch (format) {
    case QType::GGUF_IQ1_M: return decode_iq1_m;
    case QType::GGUF_IQ2_XXS: return decode_iq2_xxs;
    case QType::GGUF_IQ2_XS: return decode_iq2_xs;
    default: return nullptr;
    }
}

}

#if defined(_MSC_VER)
#    pragma float_control(pop)
#elif defined(__GNUC__) && !defined(__clang__)
#    pragma GCC pop_options
#endif

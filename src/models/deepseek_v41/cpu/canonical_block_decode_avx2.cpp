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
static_assert(sizeof(block_iq2_s) == 82 && offsetof(block_iq2_s, qs) == 2 &&
              offsetof(block_iq2_s, qh) == 66 && offsetof(block_iq2_s, scales) == 74);
static_assert(sizeof(block_iq3_xxs) == 98 && offsetof(block_iq3_xxs, qs) == 2);
static_assert(sizeof(block_iq3_s) == 110 && offsetof(block_iq3_s, qs) == 2 &&
              offsetof(block_iq3_s, qh) == 66 && offsetof(block_iq3_s, signs) == 74 &&
              offsetof(block_iq3_s, scales) == 106);
static_assert(sizeof(block_mxfp4) == 17 && offsetof(block_mxfp4, qs) == 1);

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

// (scale * grid byte) * +-1 for eight values; `sign_bits` holds one sign bit per value.
void decode_signed_octet(std::uint64_t grid, std::uint32_t sign_bits, float scale,
                         float* output) noexcept {
    const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&grid));
    const auto codes = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
    const auto masks = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const auto signs = _mm256_set1_epi32(static_cast<int>(sign_bits));
    const auto negative = _mm256_cmpeq_epi32(_mm256_and_si256(signs, masks), masks);
    const auto factors = _mm256_blendv_ps(_mm256_set1_ps(1.0F), _mm256_set1_ps(-1.0F),
                                         _mm256_castsi256_ps(negative));
    const auto magnitudes = _mm256_mul_ps(_mm256_set1_ps(scale), codes);
    _mm256_storeu_ps(output, _mm256_mul_ps(magnitudes, factors));
}

void decode_iq2_octet(std::uint64_t grid, std::uint32_t sign_index, float scale,
                      float* output) noexcept {
    decode_signed_octet(grid, ksigns_iq2xs[sign_index], scale, output);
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

// The scalar decoder's (d * (0.5 + local)) * 0.25, grid index qs | 2 qh bits << 8, raw sign byte.
void decode_iq2_s(const std::byte* source, float* output) noexcept {
    const auto base_scale = half_value(read_word(source));
    for (std::size_t group = 0; group < 8; ++group) {
        const auto high = read_byte(source + 66 + group);
        const auto local_scales = read_byte(source + 74 + group);
        for (std::size_t octet = 0; octet < 4; ++octet) {
            const auto local  = (local_scales >> (4 * (octet / 2))) & 15U;
            const float scale = base_scale * (0.5F + local) * 0.25F;
            const auto index  = read_byte(source + 2 + 4 * group + octet) |
                               (((high >> (2 * octet)) & 3U) << 8);
            decode_signed_octet(iq2s_grid[index], read_byte(source + 34 + 4 * group + octet),
                                scale, output + 32 * group + 8 * octet);
        }
    }
}

// (d * (0.5 + aux >> 28)) * 0.5; two 4-value grid entries per octet, 7-bit sign index.
void decode_iq3_xxs(const std::byte* source, float* output) noexcept {
    const auto base_scale = half_value(read_word(source));
    for (std::size_t group = 0; group < 8; ++group) {
        const auto high   = read_dword(source + 66 + 4 * group);
        const float scale = base_scale * (0.5F + (high >> 28)) * 0.5F;
        for (std::size_t octet = 0; octet < 4; ++octet) {
            const std::uint64_t grid =
                iq3xxs_grid[read_byte(source + 2 + 8 * group + 2 * octet)] |
                (std::uint64_t{iq3xxs_grid[read_byte(source + 3 + 8 * group + 2 * octet)]} << 32);
            decode_iq2_octet(grid, (high >> (7 * octet)) & 127U, scale,
                             output + 32 * group + 8 * octet);
        }
    }
}

// d * (1 + 2 * nibble); 9-bit grid indices (qh bit 2 * octet, 2 * octet + 1), raw sign byte.
void decode_iq3_s(const std::byte* source, float* output) noexcept {
    const auto base_scale = half_value(read_word(source));
    for (std::size_t group = 0; group < 8; ++group) {
        const auto high = read_byte(source + 66 + group);
        const float scale =
            base_scale *
            static_cast<int>(1 + 2 * ((read_byte(source + 106 + group / 2) >> (4 * (group % 2))) & 15U));
        for (std::size_t octet = 0; octet < 4; ++octet) {
            const auto first  = read_byte(source + 2 + 8 * group + 2 * octet) |
                               (((high >> (2 * octet)) & 1U) << 8);
            const auto second = read_byte(source + 3 + 8 * group + 2 * octet) |
                                (((high >> (2 * octet + 1)) & 1U) << 8);
            const std::uint64_t grid =
                iq3s_grid[first] | (std::uint64_t{iq3s_grid[second]} << 32);
            decode_signed_octet(grid, read_byte(source + 74 + 4 * group + octet), scale,
                                output + 32 * group + 8 * octet);
        }
    }
}

// Eight consecutive 17-byte MXFP4 blocks (256 values): E8M0 scale times the FP4 code value.
void decode_mxfp4(const std::byte* source, float* output) noexcept {
    for (std::size_t block = 0; block < 8; ++block, source += 17, output += 32) {
        const auto exponent = read_byte(source);
        const auto bits     = exponent < 2 ? 0x00200000U << exponent : (exponent - 1) << 23;
        const auto scale    = std::bit_cast<float>(bits);
        for (std::size_t value = 0; value < 16; ++value) {
            const auto packed  = read_byte(source + 1 + value);
            output[value]      = scale * kvalues_mxfp4[packed & 15U];
            output[value + 16] = scale * kvalues_mxfp4[packed >> 4];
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
    case QType::GGUF_IQ2_S: return decode_iq2_s;
    case QType::GGUF_IQ3_XXS: return decode_iq3_xxs;
    case QType::GGUF_IQ3_S: return decode_iq3_s;
    case QType::GGUF_MXFP4: return decode_mxfp4;
    default: return nullptr;
    }
}

}

#if defined(_MSC_VER)
#    pragma float_control(pop)
#elif defined(__GNUC__) && !defined(__clang__)
#    pragma GCC pop_options
#endif

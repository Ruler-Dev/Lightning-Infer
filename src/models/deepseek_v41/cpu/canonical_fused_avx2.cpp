#include "models/deepseek_v41/cpu/canonical_fused.h"
#include "models/deepseek_v41/cpu/canonical_projection.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#if !defined(__AVX2__) || defined(__AVX512F__)
#    error Compile the fused canonical kernels for AVX2, not AVX-512.
#endif
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#    error The fused canonical kernels require strict floating-point compilation.
#endif

// Every multiply and add below is an explicit, separately rounded intrinsic. The only fused
// multiply-adds are the std::fma steps of portable_silu, which _mm256_fmadd_ps reproduces exactly
// (both are a single correctly rounded operation). Contraction stays off so the compiler never
// fuses a projection product into its accumulation.
#if defined(_MSC_VER)
#    pragma float_control(precise, on, push)
#    pragma fp_contract(off)
#    define INFERNIX_FUSED_INLINE __forceinline
#elif defined(__clang__)
#    pragma clang fp contract(off)
#    pragma clang fp reassociate(off)
#    define INFERNIX_FUSED_INLINE inline __attribute__((always_inline))
#elif defined(__GNUC__)
#    pragma GCC push_options
#    pragma GCC optimize("no-fast-math", "fp-contract=off")
#    define INFERNIX_FUSED_INLINE inline __attribute__((always_inline))
#endif

namespace infernix::models::deepseek_v41::cpu::detail {
namespace {

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(block_iq1_m) == 56 && offsetof(block_iq1_m, qh) == 32 &&
              offsetof(block_iq1_m, scales) == 48);
static_assert(sizeof(block_iq2_xxs) == 66 && offsetof(block_iq2_xxs, qs) == 2);
static_assert(sizeof(block_iq2_xs) == 74 && offsetof(block_iq2_xs, qs) == 2 &&
              offsetof(block_iq2_xs, scales) == 66);
static_assert(sizeof(block_iq2_s) == 82 && offsetof(block_iq2_s, qh) == 66 &&
              offsetof(block_iq2_s, scales) == 74);
static_assert(sizeof(block_iq3_xxs) == 98 && offsetof(block_iq3_xxs, qs) == 2);
static_assert(sizeof(block_iq3_s) == 110 && offsetof(block_iq3_s, qh) == 66 &&
              offsetof(block_iq3_s, signs) == 74 && offsetof(block_iq3_s, scales) == 106);
static_assert(sizeof(block_mxfp4) == 17 && offsetof(block_mxfp4, qs) == 1);

// IQ2 grid entries as unsigned FP32 codes and sign patterns as FP32 sign-bit masks. The block
// decoder computes (scale * code) * +-1; the kernel computes scale * (code xor sign). Both are
// the exact product for every finite scale (at most 16 significant bits times a code below 64),
// and infinite, NaN and signed-zero scales give the same bits (scale is the first operand).
struct FusedTables {
    alignas(64) float iq2xxs[256 * 8];
    alignas(64) float iq2xs[512 * 8];
    alignas(64) std::uint32_t signs[128 * 8]; // FP32 sign bit per component of ksigns_iq2xs
    // IQ1_M: index = grid | (qh nibble << 8) holds 8 * (code + delta) = 8 * code -+ 1 as int8 (32
    // KB, L1-resident unlike a 128 KB FP32 table). The kernel multiplies it by scale * 0.125.
    alignas(64) std::int8_t iq1m[4096 * 8];
    // IQ2_S grid rows, IQ3 4-value grid entries (unsigned FP32 codes), FP32 sign-bit masks of a
    // raw 8-bit sign byte (IQ2_S, IQ3_S) and the MXFP4 code values (kvalues_mxfp4 as FP32).
    alignas(64) float iq2s[1024 * 8];
    alignas(64) float iq3xxs[256 * 4];
    alignas(64) float iq3s[512 * 4];
    alignas(64) std::uint32_t signs8[256 * 8];
    alignas(64) float mxfp4[16];

    FusedTables() {
        for (std::size_t entry = 0; entry < 256; ++entry) {
            for (std::size_t component = 0; component < 8; ++component) {
                iq2xxs[entry * 8 + component] =
                    static_cast<float>((iq2xxs_grid[entry] >> (8 * component)) & 255U);
            }
        }
        for (std::size_t entry = 0; entry < 512; ++entry) {
            for (std::size_t component = 0; component < 8; ++component) {
                iq2xs[entry * 8 + component] =
                    static_cast<float>((iq2xs_grid[entry] >> (8 * component)) & 255U);
            }
        }
        for (std::size_t entry = 0; entry < 128; ++entry) {
            for (std::size_t component = 0; component < 8; ++component) {
                signs[entry * 8 + component] =
                    (ksigns_iq2xs[entry] >> component) & 1U ? 0x80000000U : 0U;
            }
        }
        static_assert(IQ1M_DELTA == 0.125F);
        for (std::size_t entry = 0; entry < 4096; ++entry) {
            for (std::size_t component = 0; component < 8; ++component) {
                const auto code =
                    static_cast<std::int8_t>((iq1s_grid[entry & 2047U] >> (8 * component)) & 255U);
                iq1m[entry * 8 + component] =
                    static_cast<std::int8_t>(8 * code + (entry & 2048U ? -1 : 1));
            }
        }
        for (std::size_t entry = 0; entry < 1024; ++entry) {
            for (std::size_t component = 0; component < 8; ++component) {
                iq2s[entry * 8 + component] =
                    static_cast<float>((iq2s_grid[entry] >> (8 * component)) & 255U);
            }
        }
        for (std::size_t entry = 0; entry < 256; ++entry) {
            for (std::size_t component = 0; component < 4; ++component) {
                iq3xxs[entry * 4 + component] =
                    static_cast<float>((iq3xxs_grid[entry] >> (8 * component)) & 255U);
            }
            for (std::size_t component = 0; component < 8; ++component) {
                signs8[entry * 8 + component] = (entry >> component) & 1U ? 0x80000000U : 0U;
            }
        }
        for (std::size_t entry = 0; entry < 512; ++entry) {
            for (std::size_t component = 0; component < 4; ++component) {
                iq3s[entry * 4 + component] =
                    static_cast<float>((iq3s_grid[entry] >> (8 * component)) & 255U);
            }
        }
        for (std::size_t code = 0; code < 16; ++code) {
            mxfp4[code] = static_cast<float>(kvalues_mxfp4[code]);
        }
    }
};

const FusedTables& tables() noexcept {
    static const FusedTables instance;
    return instance;
}

INFERNIX_FUSED_INLINE std::uint16_t read_word(const std::byte* source) noexcept {
    std::uint16_t result;
    std::memcpy(&result, source, sizeof(result));
    return result;
}

INFERNIX_FUSED_INLINE std::uint64_t read_qword(const std::byte* source) noexcept {
    std::uint64_t result;
    std::memcpy(&result, source, sizeof(result));
    return result;
}

// The block decoder's FP16 -> FP32 widening, including subnormal, infinite and NaN payloads.
INFERNIX_FUSED_INLINE float half_value(std::uint16_t word) noexcept {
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

INFERNIX_FUSED_INLINE void prefetch_block(const std::byte* block, std::size_t distance,
                                          std::size_t block_bytes) noexcept {
    if (distance) {
        _mm_prefetch(reinterpret_cast<const char*>(block + distance), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(block + distance + block_bytes - 1),
                     _MM_HINT_T0);
    }
}

// acc + (scale * code) * x for one octet, each operation separately rounded. Table offsets are
// entry index * 4 (16-bit lanes of a pdep result); x86 scale-8 addressing makes them * 32 bytes.
INFERNIX_FUSED_INLINE __m256 octet_iq2(__m256 accumulator, __m256 scale, const char* grid,
                                       const char* signs, std::size_t grid_offset,
                                       std::size_t sign_offset, const float* x) noexcept {
    const auto code =
        _mm256_xor_ps(_mm256_load_ps(reinterpret_cast<const float*>(grid + 8 * grid_offset)),
                      _mm256_load_ps(reinterpret_cast<const float*>(signs + 8 * sign_offset)));
    const auto weight = _mm256_mul_ps(scale, code);
    return _mm256_add_ps(accumulator, _mm256_mul_ps(weight, _mm256_loadu_ps(x)));
}

// IQ1_M weight = (scale * 0.125) * (8 * (code + delta)). The block decoder's scale * (code + delta)
// is exact for every finite scale (at most 15 significant bits times at most 4), and so are
// scale * 0.125 (the smallest nonzero scale is 2^-24) and the product here, so both are the same
// FP32 value; infinite, NaN and signed-zero scales propagate identically (scale is the first
// operand of every multiply, and code + delta is never zero). `entry` indexes 8-byte table rows.
INFERNIX_FUSED_INLINE __m256 octet_iq1(__m256 accumulator, __m256 scale_eighth, const char* grid,
                                       std::size_t entry, const float* x) noexcept {
    const auto codes = _mm256_cvtepi32_ps(
        _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(grid + 8 * entry))));
    const auto weight = _mm256_mul_ps(scale_eighth, codes);
    return _mm256_add_ps(accumulator, _mm256_mul_ps(weight, _mm256_loadu_ps(x)));
}

// 16-bit lane of a packed offset word.
template <int Lane>
INFERNIX_FUSED_INLINE std::size_t lane16(std::uint64_t packed) noexcept {
    if constexpr (Lane == 3) {
        return static_cast<std::size_t>(packed >> 48);
    } else {
        return static_cast<std::size_t>((packed >> (16 * Lane)) & 0xFFFFU);
    }
}

// Lane register r holds lanes 8r..8r+7. Half h of the 64 lanes is registers 4h..4h+3: per half,
// offset 16 (r0+r2, r1+r3), offset 8, offset 4 (low + high 128 bits), offset 2, offset 1; then
// half0 + half1. Left operands are the lower lanes, as in the scalar tree. Each half only reads
// its own octets, so a segment is accumulated in two passes with four live accumulators each
// (MSVC spills eight accumulators plus hoisted temporaries); per-lane order is unchanged.
INFERNIX_FUSED_INLINE float reduce_half(__m256 a0, __m256 a1, __m256 a2, __m256 a3) noexcept {
    const auto sixteen = _mm256_add_ps(_mm256_add_ps(a0, a2), _mm256_add_ps(a1, a3));
    const auto four =
        _mm_add_ps(_mm256_castps256_ps128(sixteen), _mm256_extractf128_ps(sixteen, 1));
    const auto two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    const auto one = _mm_add_ss(two, _mm_shuffle_ps(two, two, 1));
    return _mm_cvtss_f32(one);
}

// Block scales are computed eight lanes at a time with the scalar decoder's operations, in its
// order: IQ2 (base * (0.5 + local)) * 0.25, IQ1_M base * (2 * local + 1) (then * 0.125, see
// octet_iq1); every lane is the same correctly rounded value the scalar expression produces. A
// segment's scales (and IQ1_M table entries) are written by a short pre-pass and read back by the
// two half passes with broadcasts; the stores retire long before the loads, so there is no
// store-to-load forwarding stall (a 256-bit store reloaded at once by 32-bit loads costs ~20
// cycles per block), and the passes do no scale or index arithmetic.
inline constexpr std::size_t x_segment_blocks = 10; // K segment: 2560 columns of FP32 input
inline constexpr std::size_t row_tile         = 16; // rows sharing one K segment

// IQ2_XXS: scales[8 * block + group].
INFERNIX_FUSED_INLINE void scales_iq2_xxs(const std::byte* row, std::size_t blocks, float* scales,
                                          std::uint16_t*, std::size_t prefetch) noexcept {
    for (std::size_t block = 0; block < blocks; ++block, row += 66, scales += 8) {
        prefetch_block(row, prefetch, 66);
        // Dwords [L0 H0 L1 H1 L2 H2 L3 H3] and [L4 H4 ... H7] -> highs in group order.
        const auto first  = _mm256_loadu_ps(reinterpret_cast<const float*>(row + 2));
        const auto second = _mm256_loadu_ps(reinterpret_cast<const float*>(row + 34));
        const auto highs  = _mm256_permute4x64_epi64(
            _mm256_castps_si256(_mm256_shuffle_ps(first, second, _MM_SHUFFLE(3, 1, 3, 1))),
            _MM_SHUFFLE(3, 1, 2, 0));
        const auto local = _mm256_cvtepi32_ps(_mm256_srli_epi32(highs, 28));
        _mm256_store_ps(scales,
                        _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(half_value(read_word(row))),
                                                    _mm256_add_ps(_mm256_set1_ps(0.5F), local)),
                                      _mm256_set1_ps(0.25F)));
    }
}

// IQ2_XS: scales[16 * block + P] for group 2P, scales[16 * block + 8 + P] for group 2P + 1.
INFERNIX_FUSED_INLINE void scales_iq2_xs(const std::byte* row, std::size_t blocks, float* scales,
                                         std::uint16_t*, std::size_t prefetch) noexcept {
    for (std::size_t block = 0; block < blocks; ++block, row += 74, scales += 16) {
        prefetch_block(row, prefetch, 74);
        const auto bytes =
            _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + 66)));
        const auto base    = _mm256_set1_ps(half_value(read_word(row)));
        const auto half    = _mm256_set1_ps(0.5F);
        const auto quarter = _mm256_set1_ps(0.25F);
        const auto low     = _mm256_cvtepi32_ps(_mm256_and_si256(bytes, _mm256_set1_epi32(15)));
        const auto high    = _mm256_cvtepi32_ps(_mm256_srli_epi32(bytes, 4));
        _mm256_store_ps(scales,
                        _mm256_mul_ps(_mm256_mul_ps(base, _mm256_add_ps(half, low)), quarter));
        _mm256_store_ps(scales + 8,
                        _mm256_mul_ps(_mm256_mul_ps(base, _mm256_add_ps(half, high)), quarter));
    }
}

// IQ1_M: scales[16 * block + group] = base * (2 * local + 1) * 0.125, and the table entry of
// octet q, entries[32 * block + q] = grid byte q | qh nibble q << 8 (qh byte g holds the nibbles
// of octets 2g and 2g + 1, low first): byte interleaving builds the little-endian words directly.
INFERNIX_FUSED_INLINE void scales_iq1_m(const std::byte* row, std::size_t blocks, float* scales,
                                        std::uint16_t* entries, std::size_t prefetch) noexcept {
    for (std::size_t block = 0; block < blocks; ++block, row += 56, scales += 16, entries += 32) {
        prefetch_block(row, prefetch, 56);
        {
            const auto first  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row));
            const auto second = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 16));
            const auto highs  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 32));
            const auto mask   = _mm_set1_epi8(0x0F);
            const auto low    = _mm_and_si128(highs, mask);
            const auto high   = _mm_and_si128(_mm_srli_epi16(highs, 4), mask);
            const auto early  = _mm_unpacklo_epi8(low, high); // nibbles of octets 0..15
            const auto late   = _mm_unpackhi_epi8(low, high); // nibbles of octets 16..31
            auto* out         = reinterpret_cast<__m128i*>(entries);
            _mm_store_si128(out, _mm_unpacklo_epi8(first, early));
            _mm_store_si128(out + 1, _mm_unpackhi_epi8(first, early));
            _mm_store_si128(out + 2, _mm_unpacklo_epi8(second, late));
            _mm_store_si128(out + 3, _mm_unpackhi_epi8(second, late));
        }
        const auto packed_half =
            (read_word(row + 48) >> 12) | ((read_word(row + 50) >> 8) & 0x00F0U) |
            ((read_word(row + 52) >> 4) & 0x0F00U) | (read_word(row + 54) & 0xF000U);
        const auto base = _mm256_set1_ps(half_value(static_cast<std::uint16_t>(packed_half)));
        // [W0 W1 W2 W3 0 0 0 0] widened in a YMM register directly: MSVC lowers a 128 -> 256-bit
        // cast through a stack temporary whose 32-byte reload stalls on store forwarding.
        const auto words =
            _mm256_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + 48)));
        const auto shifts = _mm256_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9);
        const auto seven  = _mm256_set1_epi32(7);
        const auto one    = _mm256_set1_epi32(1);
        const auto eighth = _mm256_set1_ps(0.125F);
        const auto low    = _mm256_and_si256(
            _mm256_srlv_epi32(
                _mm256_permutevar8x32_epi32(words, _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1)),
                shifts),
            seven);
        const auto high = _mm256_and_si256(
            _mm256_srlv_epi32(
                _mm256_permutevar8x32_epi32(words, _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3)),
                shifts),
            seven);
        const auto low_odd  = _mm256_or_si256(_mm256_slli_epi32(low, 1), one);
        const auto high_odd = _mm256_or_si256(_mm256_slli_epi32(high, 1), one);
        _mm256_store_ps(scales,
                        _mm256_mul_ps(_mm256_mul_ps(base, _mm256_cvtepi32_ps(low_odd)), eighth));
        _mm256_store_ps(scales + 8,
                        _mm256_mul_ps(_mm256_mul_ps(base, _mm256_cvtepi32_ps(high_odd)), eighth));
    }
}

// IQ2_XXS: group g (32 values, octets 4g..4g+3) feeds registers 4(g mod 2)..4(g mod 2)+3, so half
// h is the groups g = 2j + h. Group record: 4 grid bytes, then 4 x 7 sign bits and a 4-bit scale.
template <int Half>
INFERNIX_FUSED_INLINE void half_iq2_xxs(const FusedTables& table, const std::byte* row,
                                        const float* x, std::size_t blocks, const float* scales,
                                        const std::uint16_t*, __m256& a0, __m256& a1, __m256& a2,
                                        __m256& a3) noexcept {
    const auto* grid  = reinterpret_cast<const char*>(table.iq2xxs);
    const auto* signs = reinterpret_cast<const char*>(table.signs);
    for (std::size_t block = 0; block < blocks; ++block, row += 66, x += 256, scales += 8) {
        for (std::size_t pair = 0; pair < 4; ++pair) {
            const auto group        = 2 * pair + Half;
            const auto codes        = read_qword(row + 2 + 8 * group);
            const auto grid_offsets = _pdep_u64(codes, 0x03FC03FC03FC03FCULL);
            const auto sign_offsets = _pdep_u64(codes >> 32, 0x01FC01FC01FC01FCULL);
            const auto scale        = _mm256_broadcast_ss(scales + group);
            const float* xg         = x + 32 * group;
            a0 = octet_iq2(a0, scale, grid, signs, lane16<0>(grid_offsets), lane16<0>(sign_offsets),
                           xg);
            a1 = octet_iq2(a1, scale, grid, signs, lane16<1>(grid_offsets), lane16<1>(sign_offsets),
                           xg + 8);
            a2 = octet_iq2(a2, scale, grid, signs, lane16<2>(grid_offsets), lane16<2>(sign_offsets),
                           xg + 16);
            a3 = octet_iq2(a3, scale, grid, signs, lane16<3>(grid_offsets), lane16<3>(sign_offsets),
                           xg + 24);
        }
    }
}

// IQ2_XS: groups 2P and 2P+1 (16 values each, octets 4P..4P+3) feed registers 4(P mod 2)..+3, so
// half h is the group pairs P = 2j + h. Octet word: 9-bit grid index, 7-bit sign index.
template <int Half>
INFERNIX_FUSED_INLINE void half_iq2_xs(const FusedTables& table, const std::byte* row,
                                       const float* x, std::size_t blocks, const float* scales,
                                       const std::uint16_t*, __m256& a0, __m256& a1, __m256& a2,
                                       __m256& a3) noexcept {
    const auto* grid  = reinterpret_cast<const char*>(table.iq2xs);
    const auto* signs = reinterpret_cast<const char*>(table.signs);
    for (std::size_t block = 0; block < blocks; ++block, row += 74, x += 256, scales += 16) {
        for (std::size_t step = 0; step < 4; ++step) {
            const auto pair         = 2 * step + Half;
            const auto words        = read_qword(row + 2 + 8 * pair);
            const auto grid_offsets = (words & 0x01FF01FF01FF01FFULL) << 2;
            const auto sign_offsets = (words >> 7) & 0x01FC01FC01FC01FCULL;
            const auto scale0       = _mm256_broadcast_ss(scales + pair);
            const auto scale1       = _mm256_broadcast_ss(scales + 8 + pair);
            const float* xg         = x + 32 * pair;
            a0                      = octet_iq2(a0, scale0, grid, signs, lane16<0>(grid_offsets),
                                                lane16<0>(sign_offsets), xg);
            a1                      = octet_iq2(a1, scale0, grid, signs, lane16<1>(grid_offsets),
                                                lane16<1>(sign_offsets), xg + 8);
            a2                      = octet_iq2(a2, scale1, grid, signs, lane16<2>(grid_offsets),
                                                lane16<2>(sign_offsets), xg + 16);
            a3                      = octet_iq2(a3, scale1, grid, signs, lane16<3>(grid_offsets),
                                                lane16<3>(sign_offsets), xg + 24);
        }
    }
}

// IQ1_M: group g = 4Q + J (16 values, octets 8Q + 2J and 8Q + 2J + 1) feeds registers 2J and
// 2J + 1, so half h is J = 2h and J = 2h + 1 of every quad Q. Octet index: grid byte | qh nibble
// (3 high grid bits and the delta sign) << 8, into the code + delta table.
template <int Half>
INFERNIX_FUSED_INLINE void half_iq1_m(const FusedTables& table, const std::byte*, const float* x,
                                      std::size_t blocks, const float* scales,
                                      const std::uint16_t* entries, __m256& a0, __m256& a1,
                                      __m256& a2, __m256& a3) noexcept {
    const auto* grid = reinterpret_cast<const char*>(table.iq1m);
    for (std::size_t block = 0; block < blocks; ++block, x += 256, scales += 16, entries += 32) {
        for (std::size_t quad = 0; quad < 4; ++quad) {
            const auto* entry = entries + 8 * quad + 4 * Half;
            const auto scale0 = _mm256_broadcast_ss(scales + 4 * quad + 2 * Half);
            const auto scale1 = _mm256_broadcast_ss(scales + 4 * quad + 2 * Half + 1);
            const float* xg   = x + 64 * quad + 32 * Half;
            a0                = octet_iq1(a0, scale0, grid, entry[0], xg);
            a1                = octet_iq1(a1, scale0, grid, entry[1], xg + 8);
            a2                = octet_iq1(a2, scale1, grid, entry[2], xg + 16);
            a3                = octet_iq1(a3, scale1, grid, entry[3], xg + 24);
        }
    }
}

// One row segment of `count` <= x_segment_blocks blocks accumulated into the row's eight lane
// registers (acc[0..3] half 0, acc[4..7] half 1): scales and entries first, then half 0 and half 1
// over the segment. Lanes of different halves are disjoint, so each lane still sees its elements
// in block order, whatever the segmentation.
#define INFERNIX_FUSED_SEGMENT(NAME, SCALES_PER_BLOCK)                                             \
    void segment_##NAME(const FusedTables& table, const std::byte* row, const float* x,            \
                        std::size_t count, std::size_t prefetch, __m256* acc) noexcept {           \
        alignas(32) float scales[x_segment_blocks * SCALES_PER_BLOCK];                             \
        alignas(32) std::uint16_t entries[x_segment_blocks * 32];                                  \
        auto a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3];                                   \
        auto b0 = acc[4], b1 = acc[5], b2 = acc[6], b3 = acc[7];                                   \
        scales_##NAME(row, count, scales, entries, prefetch);                                      \
        half_##NAME<0>(table, row, x, count, scales, entries, a0, a1, a2, a3);                     \
        half_##NAME<1>(table, row, x, count, scales, entries, b0, b1, b2, b3);                     \
        acc[0] = a0;                                                                               \
        acc[1] = a1;                                                                               \
        acc[2] = a2;                                                                               \
        acc[3] = a3;                                                                               \
        acc[4] = b0;                                                                               \
        acc[5] = b1;                                                                               \
        acc[6] = b2;                                                                               \
        acc[7] = b3;                                                                               \
    }
INFERNIX_FUSED_SEGMENT(iq2_xxs, 8)
INFERNIX_FUSED_SEGMENT(iq2_xs, 16)
INFERNIX_FUSED_SEGMENT(iq1_m, 16)
#undef INFERNIX_FUSED_SEGMENT

INFERNIX_FUSED_INLINE std::uint32_t read_u8(const std::byte* source) noexcept {
    return std::to_integer<std::uint32_t>(*source);
}

INFERNIX_FUSED_INLINE std::uint32_t read_u32(const std::byte* source) noexcept {
    std::uint32_t result;
    std::memcpy(&result, source, sizeof(result));
    return result;
}

// Two 4-value grid entries (values 0..3 and 4..7 of an octet) as one FP32 vector.
INFERNIX_FUSED_INLINE __m256 grid_pair(const float* table, std::size_t first,
                                       std::size_t second) noexcept {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(table + 4 * first)),
                                _mm_load_ps(table + 4 * second), 1);
}

// Decoded FP32 weights of one 256-value superblock (one IQ2_S / IQ3_XXS / IQ3_S block, or eight
// MXFP4 blocks) as 32 octets, weights[q] = values 8q..8q+7, each the value ops::gguf::decode_blocks
// produces. Group scales use the decoder's own scalar expressions in its order: IQ2_S
// (d * (0.5 + local)) * 0.25, IQ3_XXS (d * (0.5 + local)) * 0.5, IQ3_S d * (1 + 2 * local) (an
// int operand, as in the decoder); MXFP4 is the E8M0 power of two. The decoder's
// (scale * grid) * +-1 is computed as scale * (grid xor sign): the grid product is exact for every
// finite scale (at most 16 significant bits times a code below 64), and infinite, NaN and
// signed-zero scales give the same bits because the scale is the first operand. MXFP4 multiplies
// the scale by the FP32 code value exactly as the decoder does.
template <QType Format>
INFERNIX_FUSED_INLINE void decode_superblock(const FusedTables& table, const std::byte* block,
                                             __m256* weights) noexcept {
    if constexpr (Format == QType::GGUF_MXFP4) {
        const auto low_codes  = _mm256_load_ps(table.mxfp4);
        const auto high_codes = _mm256_load_ps(table.mxfp4 + 8);
        const auto fifteen    = _mm256_set1_epi32(15);
        const auto seven      = _mm256_set1_epi32(7);
        for (std::size_t part = 0; part < 8; ++part, block += 17) {
            const auto exponent = read_u8(block);
            const auto bits     = exponent < 2 ? 0x00200000U << exponent : (exponent - 1) << 23;
            const auto scale    = _mm256_set1_ps(std::bit_cast<float>(bits));
            const auto packed   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 1));
            for (std::size_t octet = 0; octet < 4; ++octet) {
                // Values 0..15 are the low nibbles of qs[0..15], values 16..31 the high nibbles.
                const auto bytes  = _mm256_cvtepu8_epi32(octet % 2 ? _mm_srli_si128(packed, 8) : packed);
                const auto codes  = octet < 2 ? _mm256_and_si256(bytes, fifteen)
                                              : _mm256_srli_epi32(bytes, 4);
                const auto value  = _mm256_blendv_ps(
                    _mm256_permutevar8x32_ps(low_codes, codes),
                    _mm256_permutevar8x32_ps(high_codes, codes),
                    _mm256_castsi256_ps(_mm256_cmpgt_epi32(codes, seven)));
                weights[4 * part + octet] = _mm256_mul_ps(scale, value);
            }
        }
    } else {
        const float base = half_value(read_word(block));
        for (std::size_t group = 0; group < 8; ++group) {
            for (std::size_t octet = 0; octet < 4; ++octet) {
                float scale;
                __m256 code;
                if constexpr (Format == QType::GGUF_IQ2_S) {
                    const auto local =
                        (read_u8(block + 74 + group) >> (4 * (octet / 2))) & 15U;
                    scale = base * (0.5F + local) * 0.25F;
                    const auto index = read_u8(block + 2 + 4 * group + octet) |
                                       (((read_u8(block + 66 + group) >> (2 * octet)) & 3U) << 8);
                    code = _mm256_xor_ps(
                        _mm256_load_ps(table.iq2s + 8 * index),
                        _mm256_load_ps(reinterpret_cast<const float*>(
                            table.signs8 + 8 * read_u8(block + 34 + 4 * group + octet))));
                } else if constexpr (Format == QType::GGUF_IQ3_XXS) {
                    const auto high = read_u32(block + 66 + 4 * group);
                    scale           = base * (0.5F + (high >> 28)) * 0.5F;
                    code            = _mm256_xor_ps(
                        grid_pair(table.iq3xxs, read_u8(block + 2 + 8 * group + 2 * octet),
                                  read_u8(block + 3 + 8 * group + 2 * octet)),
                        _mm256_load_ps(reinterpret_cast<const float*>(
                            table.signs + 8 * ((high >> (7 * octet)) & 127U))));
                } else {
                    static_assert(Format == QType::GGUF_IQ3_S);
                    const auto local =
                        (read_u8(block + 106 + group / 2) >> (4 * (group % 2))) & 15U;
                    scale = base * static_cast<int>(1 + 2 * local);
                    const auto high  = read_u8(block + 66 + group);
                    const auto first = read_u8(block + 2 + 8 * group + 2 * octet) |
                                       (((high >> (2 * octet)) & 1U) << 8);
                    const auto second = read_u8(block + 3 + 8 * group + 2 * octet) |
                                        (((high >> (2 * octet + 1)) & 1U) << 8);
                    code = _mm256_xor_ps(
                        grid_pair(table.iq3s, first, second),
                        _mm256_load_ps(reinterpret_cast<const float*>(
                            table.signs8 + 8 * read_u8(block + 74 + 4 * group + octet))));
                }
                weights[4 * group + octet] = _mm256_mul_ps(_mm256_set1_ps(scale), code);
            }
        }
    }
}

// acc[r] += w[q] * x[8q..8q+7] for octets in natural order: a 256-value block feeds register
// q mod 8 (lanes l, l + 64, l + 128, l + 192); an MXFP4 superblock feeds register q mod 4 (lane l
// takes l + 32 j), so registers 4..7 (lanes 32..63) are never touched and remain +0.
template <QType Format>
INFERNIX_FUSED_INLINE void accumulate_superblock(const __m256* weights, const float* x,
                                                 __m256* acc) noexcept {
    constexpr std::size_t registers = Format == QType::GGUF_MXFP4 ? 4 : 8;
    for (std::size_t octet = 0; octet < 32; ++octet) {
        acc[octet % registers] = _mm256_add_ps(
            acc[octet % registers], _mm256_mul_ps(weights[octet], _mm256_loadu_ps(x + 8 * octet)));
    }
}

// Segment of `count` superblocks for the formats decoded block by block (IQ2_S, IQ3_XXS, IQ3_S,
// MXFP4): every lane still sees its elements in block order.
template <QType Format>
void segment_decoded(const FusedTables& table, const std::byte* row, const float* x,
                     std::size_t count, std::size_t prefetch, __m256* acc) noexcept {
    constexpr auto bytes = canonical_superblock_bytes(Format);
    __m256 lanes[8];
    for (std::size_t index = 0; index < 8; ++index) { lanes[index] = acc[index]; }
    __m256 weights[32];
    for (std::size_t block = 0; block < count; ++block, row += bytes, x += 256) {
        prefetch_block(row, prefetch, bytes);
        decode_superblock<Format>(table, row, weights);
        accumulate_superblock<Format>(weights, x, lanes);
    }
    for (std::size_t index = 0; index < 8; ++index) { acc[index] = lanes[index]; }
}

using SegmentFn = void (*)(const FusedTables&, const std::byte*, const float*, std::size_t,
                           std::size_t, __m256*) noexcept;

SegmentFn segment_function(QType format) noexcept {
    switch (format) {
    case QType::GGUF_IQ1_M:
        return segment_iq1_m;
    case QType::GGUF_IQ2_XXS:
        return segment_iq2_xxs;
    case QType::GGUF_IQ2_XS:
        return segment_iq2_xs;
    case QType::GGUF_IQ2_S:
        return segment_decoded<QType::GGUF_IQ2_S>;
    case QType::GGUF_IQ3_XXS:
        return segment_decoded<QType::GGUF_IQ3_XXS>;
    case QType::GGUF_IQ3_S:
        return segment_decoded<QType::GGUF_IQ3_S>;
    case QType::GGUF_MXFP4:
        return segment_decoded<QType::GGUF_MXFP4>;
    default:
        return nullptr;
    }
}

INFERNIX_FUSED_INLINE float finish(const __m256* acc) noexcept {
    const float low  = reduce_half(acc[0], acc[1], acc[2], acc[3]);
    const float high = reduce_half(acc[4], acc[5], acc[6], acc[7]);
    return low + high;
}

inline constexpr std::size_t batch_reuse_max_tokens = 5;

template <QType Format>
void decode_reuse_block(const FusedTables& table, const std::byte* block,
                        std::size_t prefetch, __m256* weights) noexcept {
    alignas(32) float scales[16];
    alignas(32) std::uint16_t entries[32];
    if constexpr (Format == QType::GGUF_IQ1_M) {
        scales_iq1_m(block, 1, scales, entries, prefetch);
    } else if constexpr (Format == QType::GGUF_IQ2_XXS) {
        scales_iq2_xxs(block, 1, scales, entries, prefetch);
    } else {
        scales_iq2_xs(block, 1, scales, entries, prefetch);
    }
    for (std::size_t octet = 0; octet < 32; ++octet) {
        if constexpr (Format == QType::GGUF_IQ1_M) {
            const auto codes = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(table.iq1m + 8 * entries[octet]))));
            weights[octet] = _mm256_mul_ps(_mm256_broadcast_ss(scales + octet / 2), codes);
        } else {
            std::size_t grid_index;
            std::size_t sign_index;
            std::size_t scale_index;
            const float* grid;
            if constexpr (Format == QType::GGUF_IQ2_XXS) {
                const auto codes = read_qword(block + 2 + 8 * (octet / 4));
                grid_index = (codes >> (8 * (octet % 4))) & 255U;
                sign_index = (codes >> (32 + 7 * (octet % 4))) & 127U;
                scale_index = octet / 4;
                grid = table.iq2xxs;
            } else {
                const auto codes = read_word(block + 2 + 2 * octet);
                grid_index = codes & 511U;
                sign_index = codes >> 9;
                scale_index = octet / 4 + (octet % 4 >= 2 ? 8 : 0);
                grid = table.iq2xs;
            }
            const auto codes = _mm256_xor_ps(_mm256_load_ps(grid + 8 * grid_index),
                _mm256_load_ps(reinterpret_cast<const float*>(table.signs + 8 * sign_index)));
            weights[octet] = _mm256_mul_ps(_mm256_broadcast_ss(scales + scale_index), codes);
        }
    }
}

template <QType Format>
void decode_reuse_superblock(const FusedTables& table, const std::byte* block,
                             std::size_t prefetch, __m256* weights) noexcept {
    prefetch_block(block, prefetch, canonical_superblock_bytes(Format));
    decode_superblock<Format>(table, block, weights);
}

using ReuseBlockFn = void (*)(const FusedTables&, const std::byte*, std::size_t, __m256*) noexcept;

ReuseBlockFn reuse_block_function(QType format) noexcept {
    switch (format) {
    case QType::GGUF_IQ1_M:
        return decode_reuse_block<QType::GGUF_IQ1_M>;
    case QType::GGUF_IQ2_XXS:
        return decode_reuse_block<QType::GGUF_IQ2_XXS>;
    case QType::GGUF_IQ2_XS:
        return decode_reuse_block<QType::GGUF_IQ2_XS>;
    case QType::GGUF_IQ2_S:
        return decode_reuse_superblock<QType::GGUF_IQ2_S>;
    case QType::GGUF_IQ3_XXS:
        return decode_reuse_superblock<QType::GGUF_IQ3_XXS>;
    case QType::GGUF_IQ3_S:
        return decode_reuse_superblock<QType::GGUF_IQ3_S>;
    case QType::GGUF_MXFP4:
        return decode_reuse_superblock<QType::GGUF_MXFP4>;
    default:
        return nullptr;
    }
}

template <std::size_t Half>
INFERNIX_FUSED_INLINE void accumulate_reuse_half(const __m256* weights, const float* input,
                                                __m256* accumulators) noexcept {
    auto first = accumulators[4 * Half];
    auto second = accumulators[4 * Half + 1];
    auto third = accumulators[4 * Half + 2];
    auto fourth = accumulators[4 * Half + 3];
    for (std::size_t step = 0; step < 4; ++step) {
        const auto octet = 8 * step + 4 * Half;
        first = _mm256_add_ps(first, _mm256_mul_ps(weights[octet],
                                                   _mm256_loadu_ps(input + 8 * octet)));
        second = _mm256_add_ps(second, _mm256_mul_ps(weights[octet + 1],
                                                     _mm256_loadu_ps(input + 8 * octet + 8)));
        third = _mm256_add_ps(third, _mm256_mul_ps(weights[octet + 2],
                                                   _mm256_loadu_ps(input + 8 * octet + 16)));
        fourth = _mm256_add_ps(fourth, _mm256_mul_ps(weights[octet + 3],
                                                     _mm256_loadu_ps(input + 8 * octet + 24)));
    }
    accumulators[4 * Half] = first;
    accumulators[4 * Half + 1] = second;
    accumulators[4 * Half + 2] = third;
    accumulators[4 * Half + 3] = fourth;
}

void dot_rows_batch_reuse(const FusedTables& table, const FusedMatrixView& matrix,
                          const float* input, std::size_t tokens, std::size_t first_row,
                          std::size_t last_row, std::size_t prefetch_rows, float* output,
                          std::size_t output_stride, std::size_t output_offset) noexcept {
    const auto decode = reuse_block_function(matrix.format);
    const bool mxfp4  = matrix.format == QType::GGUF_MXFP4;
    const auto blocks = matrix.columns / 256;
    const auto block_bytes = matrix.row_bytes / blocks;
    const auto prefetch = prefetch_rows * matrix.row_bytes;
    __m256 accumulators[batch_reuse_max_tokens][8];
    __m256 weights[32];
    for (std::size_t row = first_row; row < last_row; ++row) {
        for (std::size_t token = 0; token < tokens; ++token) {
            for (auto& lanes : accumulators[token]) { lanes = _mm256_setzero_ps(); }
        }
        for (std::size_t block = 0; block < blocks; ++block) {
            decode(table, matrix.rows + row * matrix.row_bytes + block * block_bytes,
                   prefetch, weights);
            for (std::size_t token = 0; token < tokens; ++token) {
                const auto* values = input + token * matrix.columns + block * 256;
                if (mxfp4) {
                    accumulate_superblock<QType::GGUF_MXFP4>(weights, values, accumulators[token]);
                } else {
                    accumulate_reuse_half<0>(weights, values, accumulators[token]);
                    accumulate_reuse_half<1>(weights, values, accumulators[token]);
                }
            }
        }
        for (std::size_t token = 0; token < tokens; ++token) {
            output[token * output_stride + row - output_offset] = finish(accumulators[token]);
        }
    }
}

// Rows are processed in tiles of row_tile, K in segments of x_segment_blocks blocks: every row of
// the tile accumulates segment s before any row starts segment s + 1, so the segment's FP32 input
// (10 KB) stays in L1 next to the code tables while the tile's rows stream through. Each row's
// eight lane registers are parked in `acc` between segments (exact: stores and loads).
struct RowTile {
    __m256 acc[row_tile][8];
};

void dot_rows(const FusedTables& table, const FusedMatrixView& matrix, const float* x,
              std::size_t first_row, std::size_t rows, std::size_t prefetch_rows, RowTile& tile,
              float* out) noexcept {
    const auto segment     = segment_function(matrix.format);
    const auto blocks      = matrix.columns / 256;
    const auto block_bytes = matrix.row_bytes / blocks;
    const auto prefetch    = prefetch_rows * matrix.row_bytes; // same segment, rows ahead
    for (std::size_t row = 0; row < rows; ++row) {
        for (auto& lanes : tile.acc[row]) { lanes = _mm256_setzero_ps(); }
    }
    for (std::size_t first = 0; first < blocks; first += x_segment_blocks) {
        const auto count    = std::min(x_segment_blocks, blocks - first);
        const auto* weights = matrix.rows + first_row * matrix.row_bytes + first * block_bytes;
        for (std::size_t row = 0; row < rows; ++row, weights += matrix.row_bytes) {
            segment(table, weights, x + 256 * first, count, prefetch, tile.acc[row]);
        }
    }
    for (std::size_t row = 0; row < rows; ++row) { out[row] = finish(tile.acc[row]); }
}

// round_bf16 of the scalar path: NaN -> 0x7FFF, otherwise round to nearest even on the bits.
INFERNIX_FUSED_INLINE __m256i round_bf16(__m256 value) noexcept {
    const auto bits    = _mm256_castps_si256(value);
    const auto nan     = _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7FFFFFFF)),
                                            _mm256_set1_epi32(0x7F800000));
    const auto odd     = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const auto rounded = _mm256_srli_epi32(
        _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), odd)), 16);
    return _mm256_blendv_epi8(rounded, _mm256_set1_epi32(0x7FFF), nan);
}

INFERNIX_FUSED_INLINE __m256 widen(__m256i bf16) noexcept {
    return _mm256_castsi256_ps(_mm256_slli_epi32(bf16, 16));
}

// ops::portable_silu, lane-wise: the same multiplies, adds, fused multiply-adds, round-to-nearest
// integer, power-of-two scaling and division, with the scalar early returns as final blends.
INFERNIX_FUSED_INLINE __m256 silu(__m256 x) noexcept {
    const auto y = _mm256_xor_ps(x, _mm256_set1_ps(-0.0F));
    const auto n = _mm256_round_ps(_mm256_mul_ps(y, _mm256_set1_ps(1.44269504F)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    auto r       = _mm256_fmadd_ps(n, _mm256_set1_ps(-0.693145751953125F), y);
    r            = _mm256_fmadd_ps(n, _mm256_set1_ps(-1.42860677e-6F), r);
    auto p = _mm256_fmadd_ps(_mm256_set1_ps(1.9875691500e-4F), r, _mm256_set1_ps(1.3981999507e-3F));
    p      = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3F));
    p      = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2F));
    p      = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1F));
    p      = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1F));
    p      = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r);
    p      = _mm256_add_ps(p, _mm256_set1_ps(1.0F));
    const auto k       = _mm256_cvttps_epi32(n);
    const auto big     = _mm256_cmpgt_epi32(k, _mm256_set1_epi32(127));
    const auto clamped = _mm256_min_epi32(k, _mm256_set1_epi32(127));
    const auto power   = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(clamped, _mm256_set1_epi32(127)), 23));
    const auto factor =
        _mm256_blendv_ps(_mm256_set1_ps(1.0F), _mm256_set1_ps(2.0F), _mm256_castsi256_ps(big));
    auto e = _mm256_mul_ps(_mm256_mul_ps(p, power), factor);
    e      = _mm256_blendv_ps(e, _mm256_setzero_ps(),
                              _mm256_cmp_ps(y, _mm256_set1_ps(-87.3365479F), _CMP_LT_OQ));
    e      = _mm256_blendv_ps(e, _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000)),
                              _mm256_cmp_ps(y, _mm256_set1_ps(88.7228394F), _CMP_GE_OQ));
    e      = _mm256_blendv_ps(e, y, _mm256_cmp_ps(y, y, _CMP_UNORD_Q));
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0F), e));
}

// One vector of the canonical clamped SwiGLU; returns BF16 bits in the low half of each lane.
// _mm256_min_ps/_mm256_max_ps return their second operand when either is NaN, as std::fmin and
// std::fmax return the non-NaN limit; the limit is positive and finite, so no signed-zero ties.
INFERNIX_FUSED_INLINE __m256i swiglu(__m256 gate, __m256 up, __m256 limit) noexcept {
    const auto g       = widen(round_bf16(gate));
    const auto u       = widen(round_bf16(up));
    const auto negated = _mm256_xor_ps(limit, _mm256_set1_ps(-0.0F));
    const auto product = _mm256_mul_ps(silu(_mm256_min_ps(g, limit)),
                                       _mm256_min_ps(_mm256_max_ps(u, negated), limit));
    return round_bf16(product);
}

void gate_up_rows_batch_reuse(const FusedTables& table, const FusedMatrixView& gate,
                              const FusedMatrixView& up, const float* input,
                              std::size_t tokens, std::size_t first_row, std::size_t last_row,
                              __m256 limit, float* activation, std::size_t activation_stride,
                              std::size_t prefetch_rows) noexcept {
    constexpr auto stride = fused_gate_up_max_rows + 8;
    alignas(32) float gates[batch_reuse_max_tokens * stride]{};
    alignas(32) float ups[batch_reuse_max_tokens * stride]{};
    const auto rows = last_row - first_row;
    dot_rows_batch_reuse(table, gate, input, tokens, first_row, last_row, prefetch_rows,
                         gates, stride, first_row);
    dot_rows_batch_reuse(table, up, input, tokens, first_row, last_row, prefetch_rows,
                         ups, stride, first_row);
    for (std::size_t token = 0; token < tokens; ++token) {
        float* destination = activation + token * activation_stride + first_row;
        for (std::size_t row = 0; row < rows; row += 8) {
            const auto values = widen(swiglu(_mm256_load_ps(gates + token * stride + row),
                                              _mm256_load_ps(ups + token * stride + row), limit));
            if (rows - row >= 8) {
                _mm256_storeu_ps(destination + row, values);
            } else {
                alignas(32) float tail[8];
                _mm256_store_ps(tail, values);
                std::copy_n(tail, rows - row, destination + row);
            }
        }
    }
}

} // namespace

void fused_projection_rows_avx2(const FusedMatrixView& matrix, const float* x, std::size_t tokens,
                                std::size_t first_row, std::size_t last_row, float* output,
                                std::size_t output_stride, std::size_t output_offset,
                                std::size_t prefetch_rows, bool batch_reuse) noexcept {
    const auto& table = tables();
    if (batch_reuse && tokens >= 2 && tokens <= batch_reuse_max_tokens) {
        dot_rows_batch_reuse(table, matrix, x, tokens, first_row, last_row, prefetch_rows,
                             output, output_stride, output_offset);
        return;
    }
    RowTile tile;
    alignas(32) float dots[row_tile];
    for (std::size_t token = 0; token < tokens; ++token) {
        const float* input = x + token * matrix.columns;
        for (std::size_t first = first_row; first < last_row; first += row_tile) {
            const auto rows = std::min(row_tile, last_row - first);
            dot_rows(table, matrix, input, first, rows, prefetch_rows, tile, dots);
            std::copy_n(dots, rows, output + token * output_stride + first - output_offset);
        }
    }
}

void fused_gate_up_rows_avx2(const FusedMatrixView& gate, const FusedMatrixView& up, const float* x,
                             std::size_t tokens, std::size_t first_row, std::size_t last_row,
                             float limit, float* activation, std::size_t activation_stride,
                             std::size_t prefetch_rows, bool batch_reuse) noexcept {
    const auto& table     = tables();
    const auto limit_lane = _mm256_set1_ps(limit);
    if (batch_reuse && tokens >= 2 && tokens <= batch_reuse_max_tokens) {
        gate_up_rows_batch_reuse(table, gate, up, x, tokens, first_row, last_row, limit_lane,
                                 activation, activation_stride, prefetch_rows);
        return;
    }
    RowTile tile;
    alignas(32) float gates[fused_gate_up_max_rows + 8];
    alignas(32) float ups[fused_gate_up_max_rows + 8];
    const auto rows = last_row - first_row;
    for (std::size_t token = 0; token < tokens; ++token) {
        const float* input = x + token * gate.columns;
        for (std::size_t first = 0; first < rows; first += row_tile) {
            const auto count = std::min(row_tile, rows - first);
            dot_rows(table, gate, input, first_row + first, count, prefetch_rows, tile,
                     gates + first);
            dot_rows(table, up, input, first_row + first, count, prefetch_rows, tile, ups + first);
        }
        // Padding lanes are computed on zeros and never stored.
        for (std::size_t row = rows; row % 8; ++row) {
            gates[row] = 0.0F;
            ups[row]   = 0.0F;
        }
        float* destination = activation + token * activation_stride + first_row;
        for (std::size_t row = 0; row < rows; row += 8) {
            const auto values =
                widen(swiglu(_mm256_load_ps(gates + row), _mm256_load_ps(ups + row), limit_lane));
            if (rows - row >= 8) {
                _mm256_storeu_ps(destination + row, values);
            } else {
                alignas(32) float tail[8];
                _mm256_store_ps(tail, values);
                std::copy_n(tail, rows - row, destination + row);
            }
        }
    }
}

void fused_swiglu_avx2(const float* gates, const float* ups, std::size_t count, float limit,
                       std::uint16_t* activation_bf16) noexcept {
    const auto limit_lane = _mm256_set1_ps(limit);
    for (std::size_t index = 0; index < count; index += 8) {
        alignas(32) float gate[8]{};
        alignas(32) float up[8]{};
        const auto lanes = std::min<std::size_t>(8, count - index);
        std::copy_n(gates + index, lanes, gate);
        std::copy_n(ups + index, lanes, up);
        alignas(32) std::uint32_t bits[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(bits),
                           swiglu(_mm256_load_ps(gate), _mm256_load_ps(up), limit_lane));
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            activation_bf16[index + lane] = static_cast<std::uint16_t>(bits[lane]);
        }
    }
}

void fused_silu_avx2(const float* input, std::size_t count, float* output) noexcept {
    for (std::size_t index = 0; index < count; index += 8) {
        alignas(32) float lanes[8]{};
        const auto valid = std::min<std::size_t>(8, count - index);
        std::copy_n(input + index, valid, lanes);
        _mm256_store_ps(lanes, silu(_mm256_load_ps(lanes)));
        std::copy_n(lanes, valid, output + index);
    }
}

void widen_bf16_avx2(const std::uint16_t* input, std::size_t count, float* output) noexcept {
    std::size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(input + index));
        _mm256_storeu_ps(output + index,
                         _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16)));
    }
    for (; index < count; ++index) {
        output[index] = std::bit_cast<float>(static_cast<std::uint32_t>(input[index]) << 16);
    }
}

} // namespace infernix::models::deepseek_v41::cpu::detail

#if defined(_MSC_VER)
#    pragma float_control(pop)
#elif defined(__GNUC__) && !defined(__clang__)
#    pragma GCC pop_options
#endif
#undef INFERNIX_FUSED_INLINE

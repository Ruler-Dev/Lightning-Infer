#pragma once

#include "core/weight.h"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

namespace gguf_prefill_test {

inline unsigned byte(const std::byte* source, int index) {
    return std::to_integer<unsigned>(source[index]);
}

inline unsigned word(const std::byte* source, int index) {
    return byte(source, index) | (byte(source, index + 1) << 8);
}

inline std::uint32_t dword(const std::byte* source, int index) {
    return word(source, index) | (std::uint32_t(word(source, index + 2)) << 16);
}

inline float half(unsigned bits) {
    const auto exponent = (bits >> 10) & 31;
    const auto fraction = bits & 1023;
    const double value  = exponent == 0 ? std::ldexp(double(fraction), -24)
                          : exponent == 31
                              ? (fraction ? NAN : INFINITY)
                              : std::ldexp(1.0 + double(fraction) / 1024, int(exponent) - 15);
    return static_cast<float>(bits & 0x8000 ? -value : value);
}

inline float decode(infernix::QType format, const std::byte* source, int index) {
    using infernix::QType;
    const int group  = index / 32;
    const int octet  = (index % 32) / 8;
    const int within = index % 8;
    if (format == QType::GGUF_MXFP4) {
        const auto exponent = byte(source, 0);
        const float scale = std::bit_cast<float>(exponent < 2 ? 0x00200000U << exponent
                                                              : std::uint32_t(exponent - 1) << 23);
        constexpr int codes[] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        const int code        = (byte(source, 1 + index % 16) >> (index / 16 * 4)) & 15;
        return scale * codes[code];
    }
    if (format == QType::GGUF_Q5_K) {
        const int subgroup    = index / 64;
        const int halfgroup   = (index % 64) / 32;
        const int scale_index = 2 * subgroup + halfgroup;
        const int scale       = scale_index < 4 ? byte(source, 4 + scale_index) & 63
                                                : (byte(source, 8 + scale_index) & 15) |
                                                      ((byte(source, scale_index) >> 6) << 4);
        const int minimum     = scale_index < 4 ? byte(source, 8 + scale_index) & 63
                                                : (byte(source, 8 + scale_index) >> 4) |
                                                      ((byte(source, 4 + scale_index) >> 6) << 4);
        const int low  = (byte(source, 48 + subgroup * 32 + index % 32) >> (4 * halfgroup)) & 15;
        const int high = (byte(source, 16 + index % 32) >> scale_index) & 1;
        const float scaled  = half(word(source, 0)) * scale;
        const float shifted = half(word(source, 2)) * minimum;
        const float product = scaled * (low + 16 * high);
        return product - shifted;
    }
    if (format == QType::GGUF_Q6_K) {
        // ggml-quants.c dequantize_row_q6_K: ql[128], qh[64], int8 scales[16], FP16 d at 208.
        const int half_block = index / 128;
        const int quarter    = (index % 128) / 32;
        const int position   = index % 32;
        const auto low  = byte(source, 64 * half_block + position + 32 * (quarter % 2));
        const auto high = byte(source, 128 + 32 * half_block + position);
        const int code  = int(((quarter < 2 ? low : low >> 4) & 15) |
                             (((high >> (2 * quarter)) & 3) << 4)) - 32;
        const auto packed_scale = byte(source, 192 + 8 * half_block + position / 16 + 2 * quarter);
        const int scale         = packed_scale < 128 ? int(packed_scale) : int(packed_scale) - 256;
        const float scaled      = half(word(source, 208)) * scale;
        return scaled * code;
    }
    if (format == QType::GGUF_IQ3_S) {
        // ggml-quants.c dequantize_row_iq3_s: d, qs[64], qh[8], signs[32], scales[4].
        const int high_bit   = (byte(source, 66 + group) >> (2 * octet + within / 4)) & 1;
        const int grid_index = byte(source, 2 + 8 * group + 2 * octet + within / 4) | (high_bit << 8);
        const int magnitude  = (iq3s_grid[grid_index] >> (8 * (within % 4))) & 255;
        const int local      = (byte(source, 106 + group / 2) >> (4 * (group % 2))) & 15;
        const float scale    = half(word(source, 0)) * (1 + 2 * local);
        const auto signs     = byte(source, 74 + 4 * group + octet);
        return (scale * magnitude) * ((signs >> within) & 1 ? -1.0F : 1.0F);
    }
    if (format == QType::GGUF_IQ1_M) {
        unsigned scale_bits = 0;
        for (int part = 0; part < 4; ++part) {
            scale_bits |= (word(source, 48 + 2 * part) >> 12) << (4 * part);
        }
        const int subgroup    = index / 16;
        const int local       = (word(source, 48 + 2 * (subgroup / 4)) >> (3 * (subgroup % 4))) & 7;
        const auto packed     = byte(source, 32 + index / 16) >> (4 * ((index / 8) % 2));
        const int grid        = byte(source, index / 8) | ((packed & 7) << 8);
        const auto raw        = (iq1s_grid[grid] >> (8 * within)) & 255;
        const int signed_code = raw < 128 ? int(raw) : int(raw) - 256;
        const float scale     = half(scale_bits) * (2 * local + 1);
        const float shifted   = signed_code + (packed & 8 ? -0.125F : 0.125F);
        return scale * shifted;
    }
    std::uint64_t grid = 0;
    unsigned signs     = 0;
    float scale        = half(word(source, 0));
    if (format == QType::GGUF_IQ2_XXS) {
        const auto packed = dword(source, 2 + group * 8 + 4);
        grid              = iq2xxs_grid[byte(source, 2 + group * 8 + octet)];
        signs             = ksigns_iq2xs[(packed >> (7 * octet)) & 127];
        scale             = (scale * (0.5F + (packed >> 28))) * 0.25F;
    } else if (format == QType::GGUF_IQ2_XS) {
        const auto packed = word(source, 2 + group * 8 + octet * 2);
        grid              = iq2xs_grid[packed & 511];
        signs             = ksigns_iq2xs[packed >> 9];
        scale = (scale * (0.5F + ((byte(source, 66 + group) >> (4 * (octet / 2))) & 15))) * 0.25F;
    } else if (format == QType::GGUF_IQ2_S) {
        const int grid_index = byte(source, 2 + group * 4 + octet) |
                               (((byte(source, 66 + group) >> (2 * octet)) & 3) << 8);
        grid                 = iq2s_grid[grid_index];
        signs                = byte(source, 34 + group * 4 + octet);
        scale = (scale * (0.5F + ((byte(source, 74 + group) >> (4 * (octet / 2))) & 15))) * 0.25F;
    } else if (format == QType::GGUF_IQ3_XXS) {
        const auto packed    = dword(source, 66 + group * 4);
        const int grid_index = byte(source, 2 + group * 8 + 2 * octet + within / 4);
        const int magnitude  = (iq3xxs_grid[grid_index] >> (8 * (within % 4))) & 255;
        signs                = ksigns_iq2xs[(packed >> (7 * octet)) & 127];
        scale                = (scale * (0.5F + (packed >> 28))) * 0.5F;
        return (scale * magnitude) * ((signs >> within) & 1 ? -1.0F : 1.0F);
    } else {
        throw std::invalid_argument("unsupported byte-oracle format");
    }
    const int magnitude = (grid >> (8 * within)) & 255;
    return (scale * magnitude) * ((signs >> within) & 1 ? -1.0F : 1.0F);
}

} // namespace gguf_prefill_test

#pragma once

#include "core/weight.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

namespace infernix::test::gguf_fast {

inline constexpr std::array formats = {
    QType::GGUF_IQ1_M, QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XS,
    QType::GGUF_IQ2_S, QType::GGUF_IQ3_XXS, QType::GGUF_MXFP4, QType::GGUF_Q5_K,
    QType::GGUF_Q8_0, QType::GGUF_Q6_K, QType::GGUF_IQ3_S};

inline void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

inline unsigned byte(std::span<const std::byte> bytes, std::size_t offset) {
    return std::to_integer<unsigned>(bytes[offset]);
}

inline unsigned word(std::span<const std::byte> bytes, std::size_t offset) {
    return byte(bytes, offset) | (byte(bytes, offset + 1) << 8);
}

inline unsigned dword(std::span<const std::byte> bytes, std::size_t offset) {
    return word(bytes, offset) | (word(bytes, offset + 2) << 16);
}

inline void store_word(std::span<std::byte> bytes, std::size_t offset, unsigned value) {
    bytes[offset] = std::byte(value & 255);
    bytes[offset + 1] = std::byte((value >> 8) & 255);
}

inline double half_value(unsigned bits) {
    const unsigned exponent = (bits >> 10) & 31;
    const unsigned mantissa = bits & 1023;
    require(exponent != 31, "nonfinite FP16 scale is outside the test domain");
    const double magnitude = exponent ? std::ldexp(1024.0 + mantissa, int(exponent) - 25)
                                      : std::ldexp(double(mantissa), -24);
    return bits & 0x8000 ? -magnitude : magnitude;
}

inline double bf16_value(std::uint16_t bits) {
    const unsigned exponent = (bits >> 7) & 255;
    const unsigned mantissa = bits & 127;
    require(exponent != 255, "nonfinite BF16 input is outside the test domain");
    const double magnitude = exponent ? std::ldexp(128.0 + mantissa, int(exponent) - 134)
                                      : std::ldexp(double(mantissa), -133);
    return bits & 0x8000 ? -magnitude : magnitude;
}

inline float represented_weight(QType format, std::span<const std::byte> block, int column) {
    const auto shape = gguf_block_shape(format);
    require(shape.bytes && block.size() == shape.bytes && column >= 0 &&
                unsigned(column) < shape.elements, "incorrect oracle block extent/index");
    const int subgroup = column / 32;
    const int octet = (column / 8) % 4;
    const int component = column % 8;
    if (format == QType::GGUF_IQ1_M) {
        unsigned scale_bits = 0;
        for (int part = 0; part < 4; ++part) {
            scale_bits |= ((word(block, 48 + 2 * part) >> 12) & 15) << (4 * part);
        }
        const unsigned local = (word(block, 48 + 2 * (column / 64)) >>
                                (3 * ((column / 16) % 4))) & 7;
        const unsigned nibble = (byte(block, 32 + column / 16) >>
                                 (4 * ((column / 8) % 2))) & 15;
        const unsigned index = byte(block, column / 8) + 256 * (nibble & 7);
        const unsigned packed_code = unsigned((iq1s_grid[index] >> (8 * component)) & 255);
        const int code = packed_code < 128 ? int(packed_code) : int(packed_code) - 256;
        const double shifted = double(code) + (nibble & 8 ? -0.125 : 0.125);
        return static_cast<float>(half_value(scale_bits) * (2 * local + 1) * shifted);
    }
    if (format == QType::GGUF_Q8_0) {
        const unsigned packed = byte(block, 2 + column);
        const int code = packed < 128 ? static_cast<int>(packed) : static_cast<int>(packed) - 256;
        return static_cast<float>(half_value(word(block, 0)) * code);
    }
    if (format == QType::GGUF_Q5_K) {
        unsigned scale;
        unsigned minimum;
        if (subgroup < 4) {
            scale = byte(block, 4 + subgroup) & 63;
            minimum = byte(block, 8 + subgroup) & 63;
        } else {
            scale = (byte(block, 8 + subgroup) & 15) +
                    16 * (byte(block, subgroup) >> 6);
            minimum = (byte(block, 8 + subgroup) >> 4) +
                      16 * (byte(block, 4 + subgroup) >> 6);
        }
        const unsigned low = (byte(block, 48 + (column / 64) * 32 + column % 32) >>
                              (4 * (subgroup % 2))) & 15;
        const unsigned high = (byte(block, 16 + column % 32) >> subgroup) & 1;
        return static_cast<float>(half_value(word(block, 0)) * scale * (low + 16 * high) -
                                  half_value(word(block, 2)) * minimum);
    }
    if (format == QType::GGUF_Q6_K) {
        // ggml-quants.c dequantize_row_q6_K: y[l + 32 * quarter] of each 128-value half uses
        // ql[l] (quarters 0, 2) or ql[l + 32] (1, 3), low then high nibble, qh[l] bits 2*quarter,
        // and the int8 scale sc[l / 16 + 2 * quarter]; ql at 0, qh at 128, sc at 192, d at 208.
        const int half_block = column / 128;
        const int quarter = (column % 128) / 32;
        const int position = column % 32;
        const unsigned packed_low = byte(block, 64 * half_block + position + (quarter % 2 ? 32 : 0));
        const unsigned packed_high = byte(block, 128 + 32 * half_block + position);
        const unsigned low = quarter >= 2 ? packed_low >> 4 : packed_low & 15;
        const int code = int(low + 16 * ((packed_high >> (2 * quarter)) & 3)) - 32;
        const unsigned packed_scale = byte(block, 192 + 8 * half_block + position / 16 + 2 * quarter);
        const int scale = packed_scale < 128 ? int(packed_scale) : int(packed_scale) - 256;
        // d * scale is exact in FP32, so one rounding of the exact product is the reference value.
        return static_cast<float>(half_value(word(block, 208)) * scale * code);
    }
    if (format == QType::GGUF_IQ3_S) {
        // ggml-quants.c dequantize_row_iq3_s: d, qs[64] at 2, qh[8] at 66, signs[32] at 74,
        // scales[4] at 106; qh bit 2*octet (+1 for the second grid entry) is the 9th index bit.
        const unsigned second = component / 4;
        const unsigned index = byte(block, 2 + 8 * subgroup + 2 * octet + second) +
                               256 * ((byte(block, 66 + subgroup) >> (2 * octet + second)) & 1);
        const unsigned magnitude = (iq3s_grid[index] >> (8 * (component % 4))) & 255;
        const unsigned local = (byte(block, 106 + subgroup / 2) >> (4 * (subgroup % 2))) & 15;
        const double decoded = half_value(word(block, 0)) * (1 + 2 * double(local)) * magnitude;
        const unsigned signs = byte(block, 74 + 4 * subgroup + octet);
        return static_cast<float>(signs & (1U << component) ? -decoded : decoded);
    }
    if (format == QType::GGUF_MXFP4) {
        constexpr std::array<int, 16> codes = {
            0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        const unsigned index = (byte(block, 1 + column % 16) >> (4 * (column / 16))) & 15;
        const double decoded = std::ldexp(double(codes[index]), int(byte(block, 0)) - 128);
        require(std::abs(decoded) <= double(std::numeric_limits<float>::max()),
                "MXFP4 represented weight overflows FP32; outside the finite test domain");
        return static_cast<float>(decoded);
    }
    unsigned magnitude;
    unsigned signs;
    double factor;
    if (format == QType::GGUF_IQ2_XS) {
        const unsigned packed = word(block, 2 + 2 * (column / 8));
        const std::uint64_t grid = iq2xs_grid[packed & 511];
        magnitude = unsigned((grid >> (8 * component)) & 255);
        signs = ksigns_iq2xs[packed >> 9];
        factor = (double((byte(block, 66 + subgroup) >> (4 * (octet / 2))) & 15) + 0.5) / 4;
    } else if (format == QType::GGUF_IQ2_XXS) {
        const unsigned metadata = dword(block, 6 + 8 * subgroup);
        const unsigned index = byte(block, 2 + 8 * subgroup + octet);
        magnitude = unsigned((iq2xxs_grid[index] >> (8 * component)) & 255);
        signs = ksigns_iq2xs[(metadata >> (7 * octet)) & 127];
        factor = (double(metadata >> 28) + 0.5) / 4;
    } else if (format == QType::GGUF_IQ2_S) {
        const unsigned index = byte(block, 2 + column / 8) +
                               256 * ((byte(block, 66 + subgroup) >> (2 * octet)) & 3);
        magnitude = unsigned((iq2s_grid[index] >> (8 * component)) & 255);
        signs = byte(block, 34 + column / 8);
        factor = (double((byte(block, 74 + subgroup) >> (4 * (octet / 2))) & 15) + 0.5) / 4;
    } else {
        require(format == QType::GGUF_IQ3_XXS, "unsupported independent oracle format");
        const unsigned metadata = dword(block, 66 + 4 * subgroup);
        const unsigned index = byte(block, 2 + 8 * subgroup + 2 * octet + component / 4);
        magnitude = (iq3xxs_grid[index] >> (8 * (component % 4))) & 255;
        signs = ksigns_iq2xs[(metadata >> (7 * octet)) & 127];
        factor = (double(metadata >> 28) + 0.5) / 2;
    }
    const double decoded = half_value(word(block, 0)) * factor * double(magnitude);
    return static_cast<float>(signs & (1U << component) ? -decoded : decoded);
}

struct Dot {
    double value = 0;
    double magnitude = 0;
};

inline std::vector<Dot> projection_oracle(QType format, std::span<const std::byte> encoded,
                                         int rows, int columns,
                                         std::span<const std::uint16_t> input, int tokens) {
    const auto shape = gguf_block_shape(format);
    const auto block_bytes = shape.bytes;
    require(rows > 0 && columns > 0 && tokens > 0 && shape.elements &&
                columns % shape.elements == 0, "incorrect oracle matrix shape");
    require(encoded.size() == std::size_t(rows) * (columns / shape.elements) * block_bytes &&
                input.size() == std::size_t(columns) * tokens, "incorrect oracle extent");
    std::vector<Dot> result(std::size_t(rows) * tokens);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            const auto block_index = std::size_t(row) * (columns / shape.elements) + column / shape.elements;
            const double decoded = represented_weight(
                format, encoded.subspan(block_index * block_bytes, block_bytes), column % shape.elements);
            require(std::isfinite(decoded), "nonfinite represented weight is outside the test domain");
            for (int token = 0; token < tokens; ++token) {
                const double product = decoded * bf16_value(input[std::size_t(token) * columns + column]);
                auto& dot = result[std::size_t(token) * rows + row];
                dot.value += product;
                dot.magnitude += std::abs(product);
            }
        }
    }
    return result;
}

inline double verify_fp64(std::span<const float> actual, const std::vector<Dot>& expected,
                           int columns, bool underflow) {
    require(actual.size() == expected.size(), "incorrect result extent");
    double worst = 0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const auto& dot = expected[index];
        const double bound = std::ldexp(dot.magnitude * columns, -24) +
                             (underflow ? std::ldexp(double(columns) + 1, -150) : 0.0);
        const double error = std::abs(double(actual[index]) - dot.value);
        require(std::isfinite(actual[index]) && std::isfinite(dot.value) && error <= bound,
                "projection failed the independent complete FP64 dot bound");
        if (bound > 0) { worst = std::max(worst, error / bound); }
    }
    return worst;
}

inline void verify_bits(std::span<const float> actual, std::span<const float> expected) {
    require(actual.size() == expected.size(), "bitwise extent mismatch");
    for (std::size_t index = 0; index < actual.size(); ++index) {
        require(std::bit_cast<std::uint32_t>(actual[index]) ==
                    std::bit_cast<std::uint32_t>(expected[index]), "FP32 bitwise regression");
    }
}

}

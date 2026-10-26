#pragma once

#include "core/weight.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

namespace infernix::test::gguf_fast {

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
    const int subgroup = column / 32;
    const int octet = (column / 8) % 4;
    const int component = column % 8;
    unsigned magnitude;
    unsigned signs;
    double factor;
    if (format == QType::GGUF_IQ2_XS) {
        const unsigned packed = word(block, 2 + 2 * (column / 8));
        const std::uint64_t grid = iq2xs_grid[packed & 511];
        magnitude = unsigned((grid >> (8 * component)) & 255);
        signs = ksigns_iq2xs[packed >> 9];
        factor = (double((byte(block, 66 + subgroup) >> (4 * (octet / 2))) & 15) + 0.5) / 4;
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
    const auto block_bytes = gguf_block_shape(format).bytes;
    require(encoded.size() == std::size_t(rows) * (columns / 256) * block_bytes &&
                input.size() == std::size_t(columns) * tokens, "incorrect oracle extent");
    std::vector<Dot> result(std::size_t(rows) * tokens);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            const auto block_index = std::size_t(row) * (columns / 256) + column / 256;
            const double decoded = represented_weight(
                format, encoded.subspan(block_index * block_bytes, block_bytes), column % 256);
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

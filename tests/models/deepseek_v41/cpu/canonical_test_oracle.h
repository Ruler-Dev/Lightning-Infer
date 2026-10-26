#pragma once

#include "models/deepseek_v41/cpu/canonical_expert.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

namespace infernix::test::deepseek_canonical {

inline constexpr std::array formats{QType::GGUF_IQ1_M, QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XS};

inline void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

inline float rn_add(float left, float right) {
    volatile float result = left + right;
    return result;
}

inline float rn_mul(float left, float right) {
    volatile float result = left * right;
    return result;
}

inline std::uint32_t read_byte(std::span<const std::byte> bytes, std::size_t offset) {
    return std::to_integer<std::uint32_t>(bytes[offset]);
}

inline std::uint32_t read_word(std::span<const std::byte> bytes, std::size_t offset) {
    return read_byte(bytes, offset) | (read_byte(bytes, offset + 1) << 8);
}

inline void write_word(std::span<std::byte> bytes, std::size_t offset, std::uint32_t value) {
    bytes[offset]     = std::byte(value & 255);
    bytes[offset + 1] = std::byte((value >> 8) & 255);
}

inline double half_value(std::uint32_t bits) {
    const auto exponent = (bits >> 10) & 31;
    const auto fraction = bits & 1023;
    require(exponent != 31, "nonfinite fixture scale");
    const double magnitude = exponent ? std::ldexp(1024.0 + fraction, int(exponent) - 25)
                                      : std::ldexp(double(fraction), -24);
    return bits & 0x8000 ? -magnitude : magnitude;
}

inline float bf16_value(std::uint16_t bits) {
    const auto exponent = (bits >> 7) & 255;
    const auto fraction = bits & 127;
    require(exponent != 255, "nonfinite fixture activation");
    const double magnitude = exponent ? std::ldexp(128.0 + fraction, int(exponent) - 134)
                                      : std::ldexp(double(fraction), -133);
    return static_cast<float>(bits & 0x8000 ? -magnitude : magnitude);
}

inline std::uint16_t bf16_round(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) { return 0x7FFFU; }
    auto retained        = bits >> 16;
    const auto discarded = bits & 65535;
    if (discarded > 32768 || (discarded == 32768 && (retained & 1))) { ++retained; }
    return static_cast<std::uint16_t>(retained);
}

inline void set_scale(QType format, std::span<std::byte> block, std::uint16_t scale) {
    if (format != QType::GGUF_IQ1_M) {
        write_word(block, 0, scale);
    } else {
        for (std::size_t nibble = 0; nibble < 4; ++nibble) {
            write_word(block, 48 + 2 * nibble,
                       (read_word(block, 48 + 2 * nibble) & 4095) |
                           (((scale >> (4 * nibble)) & 15) << 12));
        }
    }
}

inline float decode_value(QType format, std::span<const std::byte> block, std::size_t column) {
    const auto octet     = column / 8;
    const auto component = column % 8;
    std::uint64_t grid;
    double scale;
    double code;
    if (format == QType::GGUF_IQ1_M) {
        std::uint32_t half = 0;
        for (std::size_t nibble = 0; nibble < 4; ++nibble) {
            half |= (read_word(block, 48 + 2 * nibble) >> 12) << (4 * nibble);
        }
        const auto local =
            (read_word(block, 48 + 2 * (column / 64)) >> (3 * ((column / 16) % 4))) & 7;
        const auto high = (read_byte(block, 32 + octet / 2) >> (4 * (octet % 2))) & 15;
        grid = iq1s_grid[read_byte(block, octet) | ((high & 7) << 8)];
        const int packed = int((grid >> (8 * component)) & 255);
        code = double(packed < 128 ? packed : packed - 256) + (high & 8 ? -0.125 : 0.125);
        scale = half_value(half) * (2 * local + 1);
    } else {
        std::uint32_t signs;
        std::uint32_t local;
        if (format == QType::GGUF_IQ2_XXS) {
            const auto base = 2 + (column / 32) * 8;
            const auto high = read_word(block, base + 4) | (read_word(block, base + 6) << 16);
            grid  = iq2xxs_grid[read_byte(block, base + octet % 4)];
            signs = (high >> (7 * (octet % 4))) & 127;
            local = high >> 28;
        } else {
            require(format == QType::GGUF_IQ2_XS, "unsupported oracle format");
            const auto packed = read_word(block, 2 + 2 * octet);
            grid  = iq2xs_grid[packed & 511];
            signs = packed >> 9;
            local = (read_byte(block, 66 + column / 32) >> (4 * ((column / 16) % 2))) & 15;
        }
        signs |= (std::popcount(signs) % 2) << 7;
        code = double((grid >> (8 * component)) & 255) * ((signs >> component) & 1 ? -1 : 1);
        scale = half_value(read_word(block, 0)) * (2 * local + 1) / 8.0;
    }
    return static_cast<float>(scale * code);
}

struct PackedMatrix {
    QType format;
    std::size_t rows;
    std::size_t columns;
    std::vector<std::byte> storage;

    std::span<const std::byte> bytes() const {
        return std::span(storage).subspan(1, storage.size() - 2);
    }

    std::span<std::byte> bytes() {
        return std::span(storage).subspan(1, storage.size() - 2);
    }

    Weight view() const {
        Weight result;
        result.payload       = storage.data();
        result.payload_bytes = storage.size();
        result.qdata         = bytes().data();
        result.qtype         = format;
        result.layout        = QuantLayout::GgufBlocks;
        result.n             = static_cast<std::int32_t>(rows);
        result.k             = static_cast<std::int32_t>(columns);
        return result;
    }
};

inline PackedMatrix make_matrix(QType format, std::size_t rows, std::size_t columns,
                                 std::uint32_t seed = 0xD541U) {
    const auto block_bytes = gguf_block_shape(format).bytes;
    PackedMatrix result{format, rows, columns,
                        std::vector<std::byte>(rows * (columns / 256) * block_bytes + 2,
                                               std::byte{0xA5})};
    auto packed = result.bytes();
    for (auto& value : packed) {
        seed  = seed * 1664525U + 1013904223U;
        value = std::byte(seed >> 24);
    }
    constexpr std::array<std::uint16_t, 16> scales{
        0, 0x8000, 1, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x8400,
        0x2801, 0xA801, 0x3C01, 0xBC01, 0x7BFF, 0xFBFF, 0x3555, 0xB555};
    for (std::size_t index = 0; index < packed.size() / block_bytes; ++index) {
        set_scale(format, packed.subspan(index * block_bytes, block_bytes),
                  scales[(index + 8) % scales.size()]);
    }
    return result;
}

inline std::vector<std::uint16_t> make_input(std::size_t columns, std::size_t tokens) {
    constexpr std::array<std::uint16_t, 16> edges{
        0, 0x8000, 1, 0x8001, 0x007F, 0x807F, 0x0080, 0x8080,
        0x3F80, 0xBF80, 0x3F81, 0xBF81, 0x4120, 0xC120, 0x3DAB, 0xBDAB};
    std::vector<std::uint16_t> result(columns * tokens);
    std::uint32_t state = 0x12345678U;
    for (std::size_t index = 0; index < result.size(); ++index) {
        state = state * 1664525U + 1013904223U;
        result[index] = index % 5 == 0 ? edges[(index / 5) % edges.size()]
                                      : static_cast<std::uint16_t>(
                                            (state & 0x807FU) | ((112U + state % 28U) << 7));
    }
    return result;
}

inline std::vector<float> decode_matrix(const PackedMatrix& matrix) {
    const auto block_bytes = gguf_block_shape(matrix.format).bytes;
    const auto row_bytes   = matrix.columns / 256 * block_bytes;
    std::vector<float> result(matrix.rows * matrix.columns);
    for (std::size_t row = 0; row < matrix.rows; ++row) {
        for (std::size_t column = 0; column < matrix.columns; ++column) {
            const auto block = matrix.bytes().subspan(
                row * row_bytes + (column / 256) * block_bytes, block_bytes);
            result[row * matrix.columns + column] = decode_value(matrix.format, block, column % 256);
        }
    }
    return result;
}

inline float reduction_tree(const float* lanes, std::size_t first = 0, std::size_t stride = 1) {
    if (stride == 32) { return lanes[first]; }
    return rn_add(reduction_tree(lanes, first, stride * 2),
                  reduction_tree(lanes, first + stride, stride * 2));
}

inline std::vector<float> projection_oracle(std::span<const float> decoded,
                                            std::span<const std::uint16_t> input,
                                            std::size_t rows, std::size_t columns,
                                            std::size_t tokens) {
    std::vector<float> result(rows * tokens);
    for (std::size_t token = 0; token < tokens; ++token) {
        for (std::size_t row = 0; row < rows; ++row) {
            std::array<float, 64> lanes{};
            for (std::size_t lane = 0; lane < lanes.size(); ++lane) {
                for (std::size_t column = lane; column < columns; column += lanes.size()) {
                    lanes[lane] = rn_add(lanes[lane], rn_mul(decoded[row * columns + column],
                                                           bf16_value(input[token * columns + column])));
                }
            }
            result[token * rows + row] = rn_add(reduction_tree(lanes.data()),
                                                reduction_tree(lanes.data() + 32));
        }
    }
    return result;
}

inline float silu_oracle(float value) {
    const float exponent = -value;
    float exponential;
    if (exponent >= 88.7228394F) {
        exponential = std::bit_cast<float>(0x7F800000U);
    } else if (exponent < -87.3365479F) {
        exponential = 0;
    } else {
        const float integer = std::nearbyint(rn_mul(exponent, 1.44269504F));
        const float reduced = std::fma(integer, -1.42860677e-6F,
                                       std::fma(integer, -0.693145751953125F, exponent));
        constexpr std::array coefficients{1.9875691500e-4F, 1.3981999507e-3F, 8.3334519073e-3F,
                                          4.1665795894e-2F, 1.6666665459e-1F, 5.0000001201e-1F};
        float polynomial = coefficients.front();
        for (std::size_t index = 1; index < coefficients.size(); ++index) {
            polynomial = std::fma(polynomial, reduced, coefficients[index]);
        }
        polynomial = rn_add(std::fma(polynomial, rn_mul(reduced, reduced), reduced), 1.0F);
        const int power = static_cast<int>(integer);
        exponential = rn_mul(rn_mul(polynomial, std::ldexp(1.0F, std::min(power, 127))),
                              power > 127 ? 2.0F : 1.0F);
    }
    volatile float result = value / rn_add(1.0F, exponential);
    return result;
}

inline std::vector<std::uint16_t> activation_oracle(std::span<const float> gates,
                                                    std::span<const float> ups, float limit) {
    std::vector<std::uint16_t> result(gates.size());
    for (std::size_t index = 0; index < gates.size(); ++index) {
        const auto gate = bf16_value(bf16_round(gates[index]));
        const auto up   = bf16_value(bf16_round(ups[index]));
        const float gate_clamped = gate < limit ? gate : limit;
        const float up_clamped   = up < -limit ? -limit : (up > limit ? limit : up);
        result[index] = bf16_round(rn_mul(silu_oracle(gate_clamped), up_clamped));
    }
    return result;
}

inline std::vector<float> expert_oracle(const PackedMatrix& gate, const PackedMatrix& up,
                                        const PackedMatrix& down,
                                        std::span<const std::uint16_t> input,
                                        std::size_t tokens, float limit) {
    const auto gates = projection_oracle(decode_matrix(gate), input, gate.rows, gate.columns, tokens);
    const auto ups   = projection_oracle(decode_matrix(up), input, up.rows, up.columns, tokens);
    const auto activation = activation_oracle(gates, ups, limit);
    return projection_oracle(decode_matrix(down), activation, down.rows, down.columns, tokens);
}

inline void exact(std::span<const float> actual, std::span<const float> expected) {
    require(actual.size() == expected.size(), "comparison shape mismatch");
    for (std::size_t index = 0; index < actual.size(); ++index) {
        require(std::bit_cast<std::uint32_t>(actual[index]) ==
                    std::bit_cast<std::uint32_t>(expected[index]),
                "canonical FP32 bit mismatch");
    }
}

}

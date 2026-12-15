#include "models/deepseek_v41/cpu/gguf_projection.h"
#include "ops/linear/gguf/blocks_cpu.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <immintrin.h>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

using namespace infernix;
using namespace infernix::models::deepseek_v41::cpu;

namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

std::uint32_t byte(std::span<const std::byte> bytes, std::size_t offset) {
    return std::to_integer<std::uint32_t>(bytes[offset]);
}

std::uint32_t word(std::span<const std::byte> bytes, std::size_t offset) {
    return byte(bytes, offset) + 256 * byte(bytes, offset + 1);
}

std::uint32_t dword(std::span<const std::byte> bytes, std::size_t offset) {
    return word(bytes, offset) | (word(bytes, offset + 2) << 16);
}

void store_word(std::span<std::byte> bytes, std::size_t offset, std::uint32_t value) {
    bytes[offset]     = std::byte(value & 255);
    bytes[offset + 1] = std::byte((value >> 8) & 255);
}

double half_oracle(std::uint32_t bits) {
    const auto exponent = (bits >> 10) & 31;
    const auto mantissa = bits & 1023;
    require(exponent != 31, "test generated a nonfinite scale");
    const double magnitude = exponent ? std::ldexp(1024.0 + mantissa, int(exponent) - 25)
                                      : std::ldexp(double(mantissa), -24);
    return bits & 0x8000 ? -magnitude : magnitude;
}

double bf16_oracle(std::uint16_t bits) {
    const auto exponent = (bits >> 7) & 255;
    const auto mantissa = bits & 127;
    require(exponent != 255, "test generated a nonfinite BF16 input");
    const double magnitude = exponent ? std::ldexp(128.0 + mantissa, int(exponent) - 134)
                                      : std::ldexp(double(mantissa), -133);
    return bits & 0x8000 ? -magnitude : magnitude;
}

// Bytes per 256 values (one block, or eight 32-value MXFP4 blocks).
std::size_t super_bytes(QType format) {
    const auto shape = gguf_block_shape(format);
    return shape.bytes * (256 / shape.elements);
}

float weight_oracle(QType format, std::span<const std::byte> block, std::size_t column) {
    const auto octet     = column / 8;
    const auto component = column % 8;
    std::uint64_t grid;
    double scale;
    double value;
    if (format == QType::GGUF_MXFP4) {
        constexpr std::array<int, 16> codes{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        const auto part   = column / 32;
        const auto within = column % 32;
        const auto packed = byte(block, 17 * part + 1 + within % 16);
        const auto code   = within < 16 ? packed & 15 : packed >> 4;
        // codes are twice the FP4 values; E8M0 exponent e scales by 2^(e-127), so 2^(e-128) here.
        return static_cast<float>(std::ldexp(double(codes[code]), int(byte(block, 17 * part)) - 128));
    }
    if (format == QType::GGUF_IQ2_S || format == QType::GGUF_IQ3_XXS ||
        format == QType::GGUF_IQ3_S) {
        const auto group  = column / 32;
        const auto local  = (column % 32) / 8;
        std::uint32_t signs;
        if (format == QType::GGUF_IQ2_S) {
            const auto index = byte(block, 2 + 4 * group + local) |
                               (((byte(block, 66 + group) >> (2 * local)) & 3) << 8);
            grid  = iq2s_grid[index];
            signs = byte(block, 34 + 4 * group + local);
            const auto nibble = (byte(block, 74 + group) >> (4 * ((column / 16) % 2))) & 15;
            scale = half_oracle(word(block, 0)) * (2 * nibble + 1) / 8;
            value = double((grid >> (8 * component)) & 255);
        } else {
            const auto slot = 8 * group + 2 * local + component / 4;
            std::uint32_t nibble;
            if (format == QType::GGUF_IQ3_XXS) {
                const auto packed = dword(block, 66 + 4 * group);
                const auto index  = (packed >> (7 * local)) & 127;
                signs  = index | ((std::popcount(index) % 2) << 7);
                grid   = iq3xxs_grid[byte(block, 2 + slot)];
                nibble = packed >> 28;
                scale  = half_oracle(word(block, 0)) * (2 * nibble + 1) / 4;
            } else {
                const auto high = (byte(block, 66 + group) >> (2 * local + component / 4)) & 1;
                grid   = iq3s_grid[byte(block, 2 + slot) | (high << 8)];
                signs  = byte(block, 74 + 4 * group + local);
                nibble = (byte(block, 106 + group / 2) >> (4 * (group % 2))) & 15;
                scale  = half_oracle(word(block, 0)) * (2 * nibble + 1);
            }
            value = double((grid >> (8 * (component % 4))) & 255);
        }
        value *= (signs >> component) & 1 ? -1 : 1;
        return static_cast<float>(scale * value);
    }
    if (format == QType::GGUF_IQ1_M) {
        std::uint32_t half = 0;
        for (std::size_t nibble = 0; nibble < 4; ++nibble) {
            half |= (word(block, 48 + 2 * nibble) >> 12) << (4 * nibble);
        }
        const auto local_scale =
            (word(block, 48 + 2 * (column / 64)) >> (3 * ((column / 16) % 4))) & 7;
        const auto high = (byte(block, 32 + octet / 2) >> (4 * (octet % 2))) & 15;
        grid            = iq1s_grid[byte(block, octet) + 256 * (high & 7)];
        const int code  = int((grid >> (8 * component)) & 255);
        value           = (code < 128 ? code : code - 256) + (high & 8 ? -0.125 : 0.125);
        scale           = half_oracle(half) * (2 * local_scale + 1);
    } else {
        std::uint32_t sign_index;
        std::uint32_t local_scale;
        if (format == QType::GGUF_IQ2_XXS) {
            const auto base   = 2 + (column / 32) * 8;
            const auto packed = dword(block, base + 4);
            grid              = iq2xxs_grid[byte(block, base + octet % 4)];
            sign_index        = (packed >> (7 * (octet % 4))) & 127;
            local_scale       = packed >> 28;
        } else {
            const auto packed = word(block, 2 + 2 * octet);
            grid              = iq2xs_grid[packed & 511];
            sign_index        = packed >> 9;
            local_scale       = (byte(block, 66 + column / 32) >> (4 * ((column / 16) % 2))) & 15;
        }
        const auto signs = sign_index | ((std::popcount(sign_index) % 2) << 7);
        value = double((grid >> (8 * component)) & 255) * ((signs >> component) & 1 ? -1 : 1);
        scale = half_oracle(word(block, 0)) * (2 * local_scale + 1) / 8;
    }
    return static_cast<float>(scale * value);
}

void set_scale(QType format, std::span<std::byte> block, std::uint16_t scale) {
    if (format == QType::GGUF_MXFP4) {
        // Map the half scale onto E8M0: +0 -> 0 (2^-128), -0 -> 1, subnormal -> 2, normal E -> E+113.
        const auto exponent = (scale >> 10) & 31;
        const auto e        = scale == 0        ? 0
                              : scale == 0x8000 ? 1
                              : exponent == 0   ? 2
                                                : exponent + 113;
        for (std::size_t part = 0; part < 8; ++part) {
            block[17 * part] = std::byte(e + (part & 1));
        }
        return;
    }
    if (format != QType::GGUF_IQ1_M) {
        store_word(block, 0, scale);
        return;
    }
    for (std::size_t nibble = 0; nibble < 4; ++nibble) {
        store_word(block, 48 + 2 * nibble,
                   (word(block, 48 + 2 * nibble) & 4095) | (((scale >> (4 * nibble)) & 15) << 12));
    }
}

std::vector<std::byte> make_weights(QType format, std::size_t rows, std::size_t columns) {
    const auto shape = super_bytes(format);
    std::vector<std::byte> storage(rows * (columns / 256) * shape + 2, std::byte{0xA5});
    std::minstd_rand random(0xD541 + static_cast<unsigned>(format));
    auto weights = std::span(storage).subspan(1, storage.size() - 2);
    for (auto& value : weights) { value = std::byte(random() & 255); }
    constexpr std::array<std::uint16_t, 14> scales{0,      0x8000, 1,      0x8001, 0x03FF,
                                                   0x83FF, 0x0400, 0x8400, 0x2801, 0xA801,
                                                   0x3C01, 0xBC01, 0x7BFF, 0xFBFF};
    for (std::size_t index = 0; index < weights.size() / shape; ++index) {
        set_scale(format, weights.subspan(index * shape, shape),
                  scales[(index + 4) % scales.size()]);
    }
    return storage;
}

void project_rows(QType format, std::span<const std::byte> weights,
                  std::span<const std::uint16_t> input, std::span<float> output,
                  std::size_t tile_rows) {
    const auto row_bytes = input.size() / 256 * super_bytes(format);
    for (std::size_t first = 0; first < output.size(); first += tile_rows) {
        const auto count = std::min(tile_rows, output.size() - first);
        gguf_projection_tile_avx2(format, weights.subspan(first * row_bytes, count * row_bytes),
                                  input, output.subspan(first, count));
    }
}

void check_matrix(QType format, std::span<const std::byte> weights,
                  std::span<const std::uint16_t> input, std::size_t rows) {
    const std::vector<std::byte> original_weights(weights.begin(), weights.end());
    const std::vector<std::uint16_t> original_input(input.begin(), input.end());
    constexpr float canary = -123456.0F;
    std::vector<float> storage(rows + 2, canary);
    auto output         = std::span(storage).subspan(1, rows);
    const auto controls = _mm_getcsr() & 0xFFC0U;
    project_rows(format, weights, input, output, gguf_projection_tile_rows);
    require((_mm_getcsr() & 0xFFC0U) == controls, "projection changed MXCSR controls");
    require(storage.front() == canary && storage.back() == canary, "output canary overwritten");
    const auto shape     = super_bytes(format);
    const auto row_bytes = input.size() / 256 * shape;
    for (std::size_t row = 0; row < rows; ++row) {
        double expected  = 0;
        double magnitude = 0;
        for (std::size_t first = 0; first < input.size(); first += 256) {
            const auto block = weights.subspan(row * row_bytes + (first / 256) * shape, shape);
            std::array<float, 256> qualified;
            ops::gguf::decode_blocks(format, block, qualified);
            for (std::size_t column = 0; column < 256; ++column) {
                const float decoded = weight_oracle(format, block, column);
                require(std::bit_cast<std::uint32_t>(decoded) ==
                            std::bit_cast<std::uint32_t>(qualified[column]),
                        "independent unpack differs from qualified codec");
                const double product = double(decoded) * bf16_oracle(input[first + column]);
                expected += product;
                magnitude += std::abs(product);
            }
        }
        const double bound = std::ldexp(magnitude * double(input.size()), -24) +
                             std::ldexp(double(input.size()) + 1, -150);
        if (!std::isfinite(output[row]) || std::abs(double(output[row]) - expected) > bound) {
            std::cerr << "format=" << static_cast<unsigned>(format) << " K=" << input.size()
                      << " row=" << row << " actual=" << output[row] << " expected=" << expected
                      << " bound=" << bound << '\n';
            throw std::runtime_error("CPU projection failed independent FP64 oracle");
        }
    }
    std::vector<float> sliced(rows);
    for (const std::size_t tile_rows : {1, 3, 7}) {
        project_rows(format, weights, input, sliced, tile_rows);
        require(std::memcmp(sliced.data(), output.data(), rows * sizeof(float)) == 0,
                "row tile partition changed FP32 output bits");
    }
    require(std::equal(weights.begin(), weights.end(), original_weights.begin()),
            "projection modified stored GGUF bytes");
    require(std::equal(input.begin(), input.end(), original_input.begin()),
            "projection modified BF16 input");
}

void check_shape(QType format, std::size_t rows, std::size_t columns, bool cancellation = false) {
    const auto storage = make_weights(format, rows, columns);
    std::vector<std::uint16_t> input_storage(columns + 2, 0xCAFE);
    auto input = std::span(input_storage).subspan(1, columns);
    std::minstd_rand random(149);
    for (std::size_t column = 0; column < columns; ++column) {
        input[column] = cancellation
                            ? (column & 1 ? 0xBF80 : 0x3F80)
                            : std::uint16_t(((random() & 1) << 15) | ((120 + random() % 11) << 7) |
                                            (random() & 127));
    }
    check_matrix(format, std::span(storage).subspan(1, storage.size() - 2), input, rows);
    require(storage.front() == std::byte{0xA5} && storage.back() == std::byte{0xA5} &&
                input_storage.front() == 0xCAFE && input_storage.back() == 0xCAFE,
            "read operand boundary changed");
}

void check_codebooks(QType format) {
    auto storage     = make_weights(format, 1, 64 * 256);
    auto weights     = std::span(storage).subspan(1, storage.size() - 2);
    const auto shape = super_bytes(format);
    for (std::size_t index = 0; index < 64; ++index) {
        auto block = weights.subspan(index * shape, shape);
        for (std::size_t octet = 0; octet < 32; ++octet) {
            const auto code = std::uint32_t(index * 32 + octet);
            if (format == QType::GGUF_MXFP4) {
                // Every FP4 code in both nibbles of every byte position.
                block[17 * (octet / 4) + 1 + 4 * (octet % 4)]     = std::byte(code & 255);
                block[17 * (octet / 4) + 1 + 4 * (octet % 4) + 1] = std::byte((code * 7) & 255);
                block[17 * (octet / 4) + 1 + 4 * (octet % 4) + 2] = std::byte((code * 13) & 255);
                block[17 * (octet / 4) + 1 + 4 * (octet % 4) + 3] = std::byte((code * 29) & 255);
            } else if (format == QType::GGUF_IQ2_S) {
                // Every 10-bit grid index, every raw sign byte.
                const auto shift = 2 * (octet % 4);
                block[2 + octet]  = std::byte(code & 255);
                block[34 + octet] = std::byte((code * 37 + index) & 255);
                block[66 + octet / 4] = std::byte((byte(block, 66 + octet / 4) & ~(3U << shift)) |
                                                  (((code >> 8) & 3) << shift));
                block[74 + octet / 4] = std::byte((index + octet) & 255);
            } else if (format == QType::GGUF_IQ3_XXS) {
                // Every grid byte in both halves, every 7-bit sign index, every scale nibble.
                block[2 + 2 * octet]     = std::byte(code & 255);
                block[2 + 2 * octet + 1] = std::byte((code * 3 + 1) & 255);
                const auto base   = 66 + 4 * (octet / 4);
                const auto shift  = 7 * (octet % 4);
                auto packed = (dword(block, base) & ~(127U << shift)) | ((code & 127) << shift);
                packed = (packed & 0x0FFFFFFFU) | ((std::uint32_t(index + octet / 4) & 15) << 28);
                store_word(block, base, packed);
                store_word(block, base + 2, packed >> 16);
            } else if (format == QType::GGUF_IQ3_S) {
                // Every 9-bit grid index in both halves, every raw sign byte, every scale nibble.
                for (std::size_t half = 0; half < 2; ++half) {
                    const auto slot  = 2 * octet + half;
                    const auto index9 = (2 * code + half) & 511;
                    block[2 + slot]  = std::byte(index9 & 255);
                    const auto shift = slot % 8;
                    block[66 + slot / 8] = std::byte((byte(block, 66 + slot / 8) & ~(1U << shift)) |
                                                     ((index9 >> 8) << shift));
                }
                block[74 + octet] = std::byte((code * 37 + index) & 255);
                block[106 + octet % 4] = std::byte((index * 4 + octet) & 255);
            } else if (format == QType::GGUF_IQ1_M) {
                block[octet]     = std::byte(code & 255);
                const auto high  = ((code >> 8) & 7) | ((code & 1) << 3);
                const auto shift = 4 * (octet % 2);
                block[32 + octet / 2] =
                    std::byte((byte(block, 32 + octet / 2) & ~(15U << shift)) | (high << shift));
            } else if (format == QType::GGUF_IQ2_XS) {
                store_word(block, 2 + 2 * octet, (code & 511) | ((code & 127) << 9));
            } else {
                const auto base         = 2 + 8 * (octet / 4);
                block[base + octet % 4] = std::byte(code & 255);
                const auto shift        = 7 * (octet % 4);
                auto packed = (dword(block, base + 4) & ~(127U << shift)) | ((code & 127) << shift);
                packed = (packed & 0x0FFFFFFFU) | ((std::uint32_t(index + octet / 4) & 15) << 28);
                store_word(block, base + 4, packed);
                store_word(block, base + 6, packed >> 16);
            }
        }
        if (format == QType::GGUF_IQ2_XS) {
            for (std::size_t group = 0; group < 8; ++group) {
                block[66 + group] =
                    std::byte(((index + 2 * group) & 15) | (((index + 2 * group + 1) & 15) << 4));
            }
        }
        if (format == QType::GGUF_IQ1_M) {
            for (std::size_t group = 0; group < 4; ++group) {
                std::uint32_t scales = 0;
                for (std::size_t local = 0; local < 4; ++local) {
                    scales |= ((index + group * 4 + local) & 7) << (3 * local);
                }
                store_word(block, 48 + 2 * group, scales);
            }
        }
        set_scale(format, block, index & 1 ? 0xBC01 : 0x3C01);
    }
    std::vector<std::uint16_t> input(64 * 256, 0x3F81);
    check_matrix(format, weights, input, 1);
}

void check_one_hot(QType format) {
    auto storage = make_weights(format, 1, 256);
    auto weights = std::span(storage).subspan(1, storage.size() - 2);
    std::array<std::uint16_t, 256> input{};
    std::array<float, 1> output;
    constexpr std::array<std::uint16_t, 12> words{0,      0x8000, 1,      0x8001, 0x007F, 0x807F,
                                                  0x0080, 0x8080, 0x3F80, 0xBF80, 0x3F81, 0xBF81};
    set_scale(format, weights, 0x3C01);
    bool observed_non_bf16 = false;
    for (std::size_t column = 0; column < input.size(); ++column) {
        const auto weight = weight_oracle(format, weights, column);
        observed_non_bf16 |= (std::bit_cast<std::uint32_t>(weight) & 65535) != 0;
        for (const auto bits : words) {
            input[column] = bits;
            gguf_projection_tile_avx2(format, weights, input, output);
            const auto expected = static_cast<float>(double(weight) * bf16_oracle(bits));
            require(output[0] == expected, "one-hot BF16/FP32 cast or gradual-underflow mismatch");
        }
        input[column] = 0;
    }
    // MXFP4 weights are FP4 codes times powers of two, which BF16 represents exactly.
    require(observed_non_bf16 || format == QType::GGUF_MXFP4,
            "one-hot fixture failed to distinguish weight BF16 narrowing");
    set_scale(format, weights, 1);
    for (const std::uint16_t bits : {0x7F7F, 0xFF7F}) {
        input[255] = bits;
        gguf_projection_tile_avx2(format, weights, input, output);
        require(output[0] == static_cast<float>(double(weight_oracle(format, weights, 255)) *
                                                bf16_oracle(bits)),
                "maximum finite BF16 input was narrowed or overflowed unexpectedly");
    }
    input.fill(0);
    gguf_projection_tile_avx2(format, weights, input, output);
    require(output[0] == 0, "zero input did not overwrite output with zero");
}

void check_all_finite_bf16(QType format) {
    constexpr std::size_t columns = 65536;
    auto storage                  = make_weights(format, 1, columns);
    auto weights                  = std::span(storage).subspan(1, storage.size() - 2);
    const auto shape              = super_bytes(format);
    for (std::size_t offset = 0; offset < weights.size(); offset += shape) {
        set_scale(format, weights.subspan(offset, shape), 1);
    }
    std::vector<std::uint16_t> input(columns);
    for (std::size_t bits = 0; bits < columns; ++bits) {
        input[bits] = (bits & 0x7F80) == 0x7F80 ? 0 : std::uint16_t(bits);
    }
    check_matrix(format, weights, input, 1);
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid CPU projection call was accepted");
}

void check_validation() {
    std::array<std::byte, 67> weights{};
    std::array<std::uint16_t, 257> input{};
    std::array<float, 9> output;
    output.fill(47);
    const auto format     = QType::GGUF_IQ2_XXS;
    const auto encoded    = std::span(weights).first(66);
    const auto activation = std::span(input).first(256);
    const auto result     = std::span(output).first(1);
    for (const auto unsupported : {QType::FP32, QType::GGUF_IQ1_S, QType::GGUF_Q6_K,
                                   QType::GGUF_Q8_0, static_cast<QType>(65535)}) {
        rejects([&] { gguf_projection_tile_avx2(unsupported, encoded, activation, result); });
    }
    rejects([&] { gguf_projection_tile_avx2(format, encoded, {}, result); });
    rejects([&] { gguf_projection_tile_avx2(format, encoded, activation.first(255), result); });
    rejects([&] { gguf_projection_tile_avx2(format, encoded, input, result); });
    rejects([&] { gguf_projection_tile_avx2(format, encoded, activation, {}); });
    rejects([&] { gguf_projection_tile_avx2(format, encoded, activation, output); });
    rejects([&] { gguf_projection_tile_avx2(format, encoded.first(65), activation, result); });
    rejects([&] { gguf_projection_tile_avx2(format, weights, activation, result); });
    rejects([&] { gguf_projection_tile_avx2(format, {}, activation, result); });
    rejects([&] {
        gguf_projection_tile_avx2(format, std::as_bytes(activation).first(66), activation, result);
    });
    alignas(32) std::array<float, 128> shared{};
    rejects([&] {
        gguf_projection_tile_avx2(format, std::as_bytes(std::span(shared)).first(66), activation,
                                  std::span(shared).first(1));
    });
    rejects([&] {
        gguf_projection_tile_avx2(format, encoded,
                                  {reinterpret_cast<const std::uint16_t*>(shared.data()), 256},
                                  std::span(shared).first(1));
    });
    require(std::all_of(output.begin(), output.end(), [](float value) { return value == 47; }) &&
                std::all_of(shared.begin(), shared.end(), [](float value) { return value == 0; }),
            "rejected shape or overlap wrote output");
}

struct FloatEnvironment {
    unsigned original = _mm_getcsr();

    ~FloatEnvironment() { _mm_setcsr(original); }
};

void check_float_environment() {
    const FloatEnvironment environment;
    const auto normal  = environment.original & ~(0x6000U | 0x8000U | 0x0040U);
    const auto storage = make_weights(QType::GGUF_IQ2_XXS, 1, 256);
    const auto weights = std::span(storage).subspan(1, storage.size() - 2);
    std::array<std::uint16_t, 256> input{};
    std::array<float, 1> output{47};
    for (const unsigned setting : {0x2000U, 0x4000U, 0x6000U, 0x8000U, 0x0040U}) {
        _mm_setcsr(normal | setting);
        const auto before = _mm_getcsr();
        rejects([&] { gguf_projection_tile_avx2(QType::GGUF_IQ2_XXS, weights, input, output); });
        require(_mm_getcsr() == before && output[0] == 47,
                "FP-environment rejection modified FP state or output");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--expert-shapes"),
                "usage: test_gguf_projection [--expert-shapes]");
        check_validation();
        if (!gguf_projection_avx2_available()) {
            std::array<std::byte, 66> weights{};
            std::array<std::uint16_t, 256> input{};
            std::array<float, 1> output{47};
            bool rejected = false;
            try {
                gguf_projection_tile_avx2(QType::GGUF_IQ2_XXS, weights, input, output);
            } catch (const std::runtime_error&) { rejected = true; }
            require(rejected && output[0] == 47, "unsupported CPU was not safely rejected");
            std::cout << "Validation PASS; numerical tests SKIP: AVX2/FMA unavailable\n";
            return 77;
        }
        const FloatEnvironment environment;
        _mm_setcsr(environment.original & ~(0x6000U | 0x8000U | 0x0040U));
        check_float_environment();
        for (const auto format : {QType::GGUF_IQ1_M, QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XS,
                                  QType::GGUF_IQ2_S, QType::GGUF_IQ3_XXS, QType::GGUF_IQ3_S,
                                  QType::GGUF_MXFP4}) {
            for (const std::size_t columns : {256, 512, 768, 2304, 5120}) {
                for (const std::size_t rows : {1, 2, 7, 8, 9, 17}) {
                    check_shape(format, rows, columns);
                }
                check_shape(format, 8, columns, true);
            }
            check_codebooks(format);
            check_one_hot(format);
            check_all_finite_bf16(format);
            if (argc == 2) {
                check_shape(format, 2304, 5120);
                check_shape(format, 5120, 2304);
            }
        }
        std::cout << "CPU GGUF AVX2/FMA projection: independent unpack, FP64, BF16 seams, "
                     "row slicing, bounds and FP environment PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

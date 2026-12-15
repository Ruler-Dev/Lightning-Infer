// Fused register-resident canonical CPU expert path (canonical_fused_avx2.cpp, canonical_team.cpp)
// against the original tile path and the independent FP64-free 64-lane oracle: bitwise equality
// for every format, the model's projection shapes (gate/up 5120 -> 2304, down 2304 -> 5120),
// every grid and sign index, all worker counts and team settings, the exhaustive SwiGLU domain,
// and (with --real) original expert bytes read read-only from the DeepSeek GGUF shards.
// --bench measures cold-weight ms/expert (weights rotated over >= 1 GB, larger than the L3).

#include "canonical_test_oracle.h"
#include "models/deepseek_v41/cpu/canonical_fused.h"
#include "models/deepseek_v41/cpu/canonical_team.h"
#include "ops/moe_gates/portable_silu.h"

#include <cfenv>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <immintrin.h>

using namespace infernix;
using namespace infernix::models::deepseek_v41::cpu;
using namespace infernix::test::deepseek_canonical;

namespace {

constexpr float canary = -123456.0F;

struct SavedEnvironment {
    std::fenv_t state;
    unsigned mxcsr = _mm_getcsr();

    SavedEnvironment() { require(std::fegetenv(&state) == 0, "cannot save test FP state"); }

    ~SavedEnvironment() {
        std::fesetenv(&state);
        _mm_setcsr(mxcsr);
    }
};

template <class Function>
void rejects(Function&& function) {
    bool rejected = false;
    try {
        function();
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "invalid operands were accepted");
}

struct TeamSetting {
    std::uint32_t gate_up_rows, down_rows, prefetch_rows;
    bool pin;
};

constexpr std::array team_settings{TeamSetting{16, 32, 1, true}, TeamSetting{1, 1, 0, false},
                                   TeamSetting{7, 13, 3, true}, TeamSetting{64, 640, 16, true}};

void apply(const TeamSetting& setting) {
    auto options          = canonical_team_options();
    options.gate_up_rows  = setting.gate_up_rows;
    options.down_rows     = setting.down_rows;
    options.prefetch_rows = setting.prefetch_rows;
    options.pin           = setting.pin;
    set_canonical_team_options(options);
}

// ---- Scalar SwiGLU exactly as canonical_expert.cpp's tile path computes it. ----

std::uint16_t scalar_round_bf16(float value) {
    auto bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) { return 0x7FFFU; }
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

float scalar_widen(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

std::uint16_t scalar_swiglu(float gate, float up, float limit) {
    const float gate_value = scalar_widen(scalar_round_bf16(gate));
    const float up_value   = scalar_widen(scalar_round_bf16(up));
    const float product    = ops::portable_silu(std::fmin(gate_value, limit)) *
                             std::fmin(std::fmax(up_value, -limit), limit);
    return scalar_round_bf16(product);
}

void swiglu_cases() {
    // portable_silu on every BF16 pattern (gate inputs are BF16 values or the limit) and on a
    // pseudo-random sample of all FP32 patterns.
    std::vector<float> inputs;
    for (std::uint32_t bits = 0; bits < 65536; ++bits) {
        inputs.push_back(std::bit_cast<float>(bits << 16));
    }
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    for (std::size_t sample = 0; sample < (1U << 22); ++sample) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        inputs.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(state)));
    }
    for (const float limit : {0.5F, 7.0F, 10.0F, 12.25F, 88.0F, 100.0F, 3.0e38F}) {
        inputs.push_back(limit);
        inputs.push_back(-limit);
    }
    std::vector<float> vector(inputs.size());
    detail::fused_silu_avx2(inputs.data(), inputs.size(), vector.data());
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        const float scalar  = ops::portable_silu(inputs[index]);
        const bool both_nan = std::isnan(scalar) && std::isnan(vector[index]);
        require(both_nan || std::bit_cast<std::uint32_t>(scalar) ==
                                std::bit_cast<std::uint32_t>(vector[index]),
                "vector portable_silu bit mismatch");
    }
    std::cout << "silu exact on " << inputs.size() << " inputs (all BF16 + 4M random FP32)\n";

    // Clamped SwiGLU: every BF16 gate pattern (incl. NaN/inf) x a set of up values x limits,
    // then pseudo-random FP32 gate/up pairs (exercising the FP32 -> BF16 rounding).
    std::vector<float> ups{0.0F,
                           -0.0F,
                           1.0F,
                           -1.0F,
                           0.5F,
                           -3.25F,
                           9.96875F,
                           10.03125F,
                           -10.03125F,
                           12.25F,
                           100.0F,
                           -100.0F,
                           1e-40F,
                           -1e-40F,
                           std::bit_cast<float>(0x3F808000U),
                           std::bit_cast<float>(0x3F818000U),
                           std::numeric_limits<float>::infinity(),
                           -std::numeric_limits<float>::infinity(),
                           std::numeric_limits<float>::quiet_NaN(),
                           3.0e38F,
                           -3.0e38F};
    std::size_t checked = 0;
    for (const float limit : {0.5F, 7.0F, 10.0F, 12.25F, 3.0e38F}) {
        std::vector<float> gates(65536);
        std::vector<float> up_values(65536);
        std::vector<std::uint16_t> actual(65536);
        for (const float up : ups) {
            for (std::uint32_t bits = 0; bits < 65536; ++bits) {
                gates[bits]     = std::bit_cast<float>(bits << 16);
                up_values[bits] = up;
            }
            detail::fused_swiglu_avx2(gates.data(), up_values.data(), gates.size(), limit,
                                      actual.data());
            for (std::uint32_t bits = 0; bits < 65536; ++bits) {
                require(actual[bits] == scalar_swiglu(gates[bits], up, limit),
                        "vector SwiGLU mismatch on BF16 gate pattern");
            }
            checked += gates.size();
        }
        // Up sweep against a fixed set of gates.
        for (const float gate : ups) {
            for (std::uint32_t bits = 0; bits < 65536; ++bits) {
                gates[bits]     = gate;
                up_values[bits] = std::bit_cast<float>(bits << 16);
            }
            detail::fused_swiglu_avx2(gates.data(), up_values.data(), gates.size(), limit,
                                      actual.data());
            for (std::uint32_t bits = 0; bits < 65536; ++bits) {
                require(actual[bits] == scalar_swiglu(gate, up_values[bits], limit),
                        "vector SwiGLU mismatch on BF16 up pattern");
            }
            checked += gates.size();
        }
        for (std::size_t round = 0; round < 16; ++round) {
            for (std::size_t index = 0; index < gates.size(); ++index) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                gates[index]     = std::bit_cast<float>(static_cast<std::uint32_t>(state));
                up_values[index] = std::bit_cast<float>(static_cast<std::uint32_t>(state >> 32));
            }
            detail::fused_swiglu_avx2(gates.data(), up_values.data(), gates.size(), limit,
                                      actual.data());
            for (std::size_t index = 0; index < gates.size(); ++index) {
                require(actual[index] == scalar_swiglu(gates[index], up_values[index], limit),
                        "vector SwiGLU mismatch on random FP32 pair");
            }
            checked += gates.size();
        }
    }
    // Tails shorter than one vector.
    for (std::size_t count = 1; count < 8; ++count) {
        std::array<float, 7> gates{-3.0F, 2.5F, 11.0F, -0.0F, 0.125F, 9.0F, -7.5F};
        std::array<float, 7> up_values{1.0F, -12.0F, 0.75F, 3.0F, -0.5F, 10.5F, 2.0F};
        std::array<std::uint16_t, 8> actual{};
        actual.fill(0xABCD);
        detail::fused_swiglu_avx2(gates.data(), up_values.data(), count, 10.0F, actual.data());
        for (std::size_t index = 0; index < 8; ++index) {
            require(index < count
                        ? actual[index] == scalar_swiglu(gates[index], up_values[index], 10.0F)
                        : actual[index] == 0xABCD,
                    "vector SwiGLU tail mismatch");
        }
    }
    std::cout << "SwiGLU exact on " << checked << " gate/up pairs\n";
}

// ---- Matrices covering every grid entry, sign pattern, delta and local scale. ----

PackedMatrix exhaustive_matrix(QType format) {
    const std::size_t columns = 4096;
    const std::size_t rows    = format == QType::GGUF_IQ2_XS  ? 128
                                : format == QType::GGUF_IQ1_M ? 8
                                                              : 64;
    auto matrix               = make_matrix(format, rows, columns, 0x5151U);
    auto bytes                = matrix.bytes();
    const auto block_bytes    = block_bytes_256(format);
    constexpr std::array<std::uint16_t, 8> scales{0x2E66, 0x1C00, 0x3C00, 0xA400,
                                                  0x0001, 0x0000, 0x7BFF, 0x8400};
    for (std::size_t block = 0; block < bytes.size() / block_bytes; ++block) {
        auto record = bytes.subspan(block * block_bytes, block_bytes);
        if (format == QType::GGUF_MXFP4) {
            // Every FP4 code pair; E8M0 exponents 0..200 (subnormal 2^-128, 2^-127 and normal
            // scales without FP32 overflow of the products and sums).
            for (std::size_t part = 0; part < 8; ++part) {
                record[17 * part] = std::byte((block * 8 + part) % 201);
                for (std::size_t value = 0; value < 16; ++value) {
                    record[17 * part + 1 + value] = std::byte((block * 128 + part * 16 + value) & 255U);
                }
            }
            continue;
        }
        if (format == QType::GGUF_IQ2_S) {
            // Every 10-bit grid index and every raw sign byte; all scale nibbles.
            for (std::size_t octet = 0; octet < 32; ++octet) {
                const auto counter = block * 32 + octet;
                const auto index   = counter & 1023U;
                record[2 + octet]  = std::byte(index & 255U);
                record[34 + octet] = std::byte((counter * 7 + (counter >> 10)) & 255U);
                auto& high = record[66 + octet / 4];
                high = std::byte((std::to_integer<std::uint32_t>(high) & ~(3U << (2 * (octet % 4)))) |
                                 ((index >> 8) << (2 * (octet % 4))));
            }
            for (std::size_t group = 0; group < 8; ++group) {
                record[74 + group] = std::byte((block * 8 + group * 7) & 255U);
            }
        } else if (format == QType::GGUF_IQ3_XXS) {
            // Every grid byte in both halves of an octet, every 7-bit sign index, all scales.
            for (std::size_t group = 0; group < 8; ++group) {
                std::uint32_t high = static_cast<std::uint32_t>((block + group) & 15U) << 28;
                for (std::size_t octet = 0; octet < 4; ++octet) {
                    const auto counter = (block * 8 + group) * 4 + octet;
                    record[2 + 8 * group + 2 * octet] = std::byte(counter & 255U);
                    record[3 + 8 * group + 2 * octet] = std::byte((counter * 3 + 1) & 255U);
                    high |= static_cast<std::uint32_t>((counter >> 8) & 127U) << (7 * octet);
                }
                for (std::size_t part = 0; part < 4; ++part) {
                    record[66 + 4 * group + part] = std::byte((high >> (8 * part)) & 255U);
                }
            }
        } else if (format == QType::GGUF_IQ3_S) {
            // Every 9-bit grid index in both octet halves, every raw sign byte, all scales.
            for (std::size_t group = 0; group < 8; ++group) {
                std::uint32_t high = 0;
                for (std::size_t slot = 0; slot < 8; ++slot) {
                    const auto counter = (block * 8 + group) * 8 + slot;
                    const auto index   = (counter + (slot % 2) * 256) & 511U;
                    record[2 + 8 * group + slot] = std::byte(index & 255U);
                    high |= static_cast<std::uint32_t>(index >> 8) << slot;
                }
                record[66 + group] = std::byte(high);
                for (std::size_t octet = 0; octet < 4; ++octet) {
                    const auto counter = (block * 8 + group) * 4 + octet;
                    record[74 + 4 * group + octet] = std::byte((counter * 5 + (counter >> 9)) & 255U);
                }
            }
            for (std::size_t pair = 0; pair < 4; ++pair) {
                record[106 + pair] = std::byte((block * 4 + pair * 37) & 255U);
            }
        } else if (format == QType::GGUF_IQ2_XXS) {
            for (std::size_t group = 0; group < 8; ++group) {
                std::uint32_t high = static_cast<std::uint32_t>((block + group) & 15U) << 28;
                for (std::size_t octet = 0; octet < 4; ++octet) {
                    const auto counter            = (block * 8 + group) * 4 + octet;
                    record[2 + 8 * group + octet] = std::byte(counter & 255U);
                    high |= static_cast<std::uint32_t>((counter >> 8) & 127U) << (7 * octet);
                }
                for (std::size_t part = 0; part < 4; ++part) {
                    record[2 + 8 * group + 4 + part] = std::byte((high >> (8 * part)) & 255U);
                }
            }
        } else if (format == QType::GGUF_IQ2_XS) {
            for (std::size_t octet = 0; octet < 32; ++octet) {
                const auto counter = block * 32 + octet;
                const auto word =
                    static_cast<std::uint32_t>((counter & 511U) | (((counter >> 9) & 127U) << 9));
                write_word(record, 2 + 2 * octet, word);
            }
            for (std::size_t pair = 0; pair < 8; ++pair) {
                record[66 + pair] = std::byte((block * 8 + pair * 7) & 255U);
            }
        } else {
            require(format == QType::GGUF_IQ1_M, "exhaustive fixture format");
            for (std::size_t octet = 0; octet < 32; ++octet) {
                const auto counter = block * 32 + octet;
                record[octet]      = std::byte(counter & 255U);
                const auto nibble  = static_cast<std::uint32_t>((counter >> 8) & 15U);
                auto& high         = record[32 + octet / 2];
                high =
                    std::byte((std::to_integer<std::uint32_t>(high) & (octet % 2 ? 0x0FU : 0xF0U)) |
                              (nibble << (4 * (octet % 2))));
            }
            for (std::size_t word = 0; word < 4; ++word) {
                write_word(record, 48 + 2 * word,
                           static_cast<std::uint32_t>((block * 37 + word * 1111) & 4095U));
            }
        }
        set_scale(format, record, scales[block % scales.size()]);
    }
    return matrix;
}

// ---- Projection-level equality. ----

std::vector<float> tile_projection(const PackedMatrix& matrix, std::span<const std::uint16_t> input,
                                   std::size_t tokens, unsigned workers, bool fast_blocks) {
    std::vector<float> output(matrix.rows * tokens, canary);
    canonical_projection_avx2(matrix.format, matrix.bytes(), input, output, matrix.rows,
                              matrix.columns, tokens, workers, fast_blocks);
    return output;
}

void check_fused_projection(const PackedMatrix& matrix, std::span<const std::uint16_t> input,
                            std::size_t tokens, std::span<const float> expected,
                            std::initializer_list<unsigned> worker_counts) {
    const auto original = matrix.storage;
    std::vector<float> storage(expected.size() + 2, canary);
    const auto output = std::span(storage).subspan(1, expected.size());
    for (const auto workers : worker_counts) {
        std::fill(output.begin(), output.end(), canary);
        canonical_projection_fused_avx2(matrix.format, matrix.bytes(), input, output, matrix.rows,
                                        matrix.columns, tokens, workers);
        exact(output, expected);
        require(storage.front() == canary && storage.back() == canary,
                "fused projection wrote its output canary");
    }
    std::vector<float> widened(input.size());
    for (std::size_t index = 0; index < input.size(); ++index) {
        widened[index] = scalar_widen(input[index]);
    }
    const detail::FusedMatrixView view{matrix.format, matrix.bytes().data(), matrix.columns,
                                       matrix.bytes().size() / matrix.rows};
    const detail::CanonicalFloatEnvironment environment;
    std::fill(output.begin(), output.end(), canary);
    detail::fused_projection_rows_avx2(view, widened.data(), tokens, 0, matrix.rows,
                                      output.data(), matrix.rows, 0, 1, true);
    exact(output, expected);
    require(storage.front() == canary && storage.back() == canary,
            "batch-reuse projection wrote its output canary");
    require(matrix.storage == original, "fused projection changed packed bytes");
}

void projection_cases() {
    for (const auto format : formats) {
        // Every grid entry / sign index / delta against the independent oracle and the tile path.
        const auto codes = exhaustive_matrix(format);
        for (const std::size_t tokens : {1, 2, 3, 4, 5}) {
            const auto input = make_input(codes.columns, tokens);
            const auto expected = projection_oracle(decode_matrix(codes), input, codes.rows,
                                                    codes.columns, tokens, lane_stride(format));
            exact(tile_projection(codes, input, tokens, 1, true), expected);
            check_fused_projection(codes, input, tokens, expected, {1, 5, 11});
        }
        // Small shapes, tails and token counts, with every team setting.
        for (const auto& setting : team_settings) {
            apply(setting);
            for (const std::size_t columns : {256, 512, 2304, 5120}) {
                for (const std::size_t rows : {1, 7, 8, 9, 17, 41}) {
                    const auto matrix = make_matrix(format, rows, columns,
                                                    static_cast<std::uint32_t>(0x777U + rows));
                    for (std::size_t tokens = 1; tokens <= 7; tokens += 3) {
                        const auto input = make_input(columns, tokens);
                        const auto expected = projection_oracle(
                            decode_matrix(matrix), input, rows, columns, tokens, lane_stride(format));
                        check_fused_projection(matrix, input, tokens, expected, {1, 3, 11});
                    }
                }
            }
        }
        apply(team_settings[0]);
        // The model's full projection shapes: gate/up [2304, 5120] and down [5120, 2304].
        for (const auto& [rows, columns] : {std::pair<std::size_t, std::size_t>{2304, 5120},
                                            std::pair<std::size_t, std::size_t>{5120, 2304}}) {
            const auto matrix =
                make_matrix(format, rows, columns, static_cast<std::uint32_t>(0xABCDU + rows));
            for (const std::size_t tokens : {1, 2}) {
                const auto input    = make_input(columns, tokens);
                const auto expected = tile_projection(matrix, input, tokens, 11, true);
                exact(tile_projection(matrix, input, tokens, 6, false), expected);
                check_fused_projection(matrix, input, tokens, expected, {1, 6, 8, 10, 11});
                std::cout << "full projection format=" << static_cast<unsigned>(format)
                          << " N=" << rows << " K=" << columns << " T=" << tokens << " exact\n";
            }
        }
    }
}

// The basis/subnormal/cancellation fixtures of the tile suite, through the fused path.
void basis_and_subnormals() {
    for (const auto format : formats) {
        const auto stride = lane_stride(format);
        auto matrix = make_matrix(format, 1, 256);
        set_scale(format, matrix.bytes(), 0x3800);
        if (format == QType::GGUF_MXFP4) { // value 0 must be nonzero for the subnormal probe
            matrix.bytes()[1] = (matrix.bytes()[1] & std::byte{0xF0}) | std::byte{0x02};
        }
        for (std::size_t first = 0; first < 256; first += 6) {
            const auto count = std::min<std::size_t>(6, 256 - first);
            std::vector<std::uint16_t> input(256 * count);
            for (std::size_t token = 0; token < count; ++token) {
                input[token * 256 + first + token] = 0x3F80;
            }
            const auto expected =
                projection_oracle(decode_matrix(matrix), input, 1, 256, count, stride);
            check_fused_projection(matrix, input, count, expected, {1, 2});
        }
        std::vector<std::uint16_t> input(256);
        for (const std::uint16_t value : {std::uint16_t{1}, std::uint16_t{0x8001}}) {
            input[0]            = value;
            const auto expected = projection_oracle(decode_matrix(matrix), input, 1, 256, 1, stride);
            check_fused_projection(matrix, input, 1, expected, {1});
            const auto bits = std::bit_cast<std::uint32_t>(expected[0]) & 0x7FFFFFFFU;
            require(bits != 0 && bits < 0x00800000U, "subnormal fixture is ineffective");
        }
        std::fill(matrix.bytes().begin(), matrix.bytes().end(),
                  std::byte{format == QType::GGUF_MXFP4 ? std::uint8_t{0x22} : std::uint8_t{0}});
        set_scale(format, matrix.bytes(), 0x3C00);
        input.assign(256, 0);
        input[0]            = 0x3F80;
        input[32]           = 0x3080;
        input[64]           = 0xBF80;
        const auto expected = projection_oracle(decode_matrix(matrix), input, 1, 256, 1, stride);
        // 64 lanes keep the 2^-30 term; MXFP4's canonical 32-lane order cancels it.
        require((expected[0] != 0) == (stride == 64), "lane association fixture is ineffective");
        check_fused_projection(matrix, input, 1, expected, {1});
        // Signed zero: all-zero input gives +0 from +0 accumulators.
        input.assign(256, 0x8000);
        const auto zero = projection_oracle(decode_matrix(matrix), input, 1, 256, 1, stride);
        check_fused_projection(matrix, input, 1, zero, {1});
    }
}

void projection_rejections() {
    const auto matrix  = make_matrix(QType::GGUF_IQ2_XXS, 1, 256);
    const auto weights = matrix.bytes();
    std::vector<std::uint16_t> input(257);
    std::array<float, 2> output{canary, canary};
    const auto invoke = [&](QType format, std::span<const std::byte> packed,
                            std::span<const std::uint16_t> activations, std::span<float> result,
                            std::size_t rows, std::size_t columns, std::size_t tokens,
                            unsigned workers = 1) {
        rejects([&] {
            canonical_projection_fused_avx2(format, packed, activations, result, rows, columns,
                                            tokens, workers);
        });
        require(output[0] == canary && output[1] == canary, "rejected projection wrote output");
    };
    const auto valid_input  = std::span(input).first(256);
    const auto valid_output = std::span(output).first(1);
    for (const auto format :
         {QType::BF16, QType::GGUF_Q8_0, QType::GGUF_IQ1_S, QType::GGUF_Q6_K}) {
        invoke(format, weights, valid_input, valid_output, 1, 256, 1);
    }
    const auto format = matrix.format;
    invoke(format, weights, valid_input, valid_output, 0, 256, 1);
    invoke(format, weights, valid_input, valid_output, 1, 255, 1);
    invoke(format, weights, valid_input, valid_output, 1, 256, 0);
    invoke(format, weights, valid_input, valid_output, 1, 256, 1, 0);
    invoke(format, weights, valid_input, valid_output, 1, 256, 1,
           canonical_projection_max_workers + 1);
    invoke(format, weights.first(weights.size() - 1), valid_input, valid_output, 1, 256, 1);
    invoke(format, weights, valid_input.first(255), valid_output, 1, 256, 1);
    invoke(format, weights, valid_input, output, 1, 256, 1);
    alignas(32) std::array<std::byte, 1024> aliases{};
    const auto alias_input = std::span(reinterpret_cast<const std::uint16_t*>(aliases.data()), 256);
    const auto alias_output = std::span(reinterpret_cast<float*>(aliases.data()), 1);
    invoke(format, weights, alias_input, alias_output, 1, 256, 1);
}

// ---- Expert-level equality. ----

std::vector<float> tile_expert(const PackedMatrix& gate, const PackedMatrix& up,
                               const PackedMatrix& down, std::span<const std::uint16_t> input,
                               std::size_t tokens, float limit, unsigned workers) {
    std::vector<float> output(input.size(), canary);
    const CanonicalExpertJob job{gate.view(), up.view(), down.view(), input, output};
    canonical_experts_avx2({&job, 1}, tokens, limit, {workers, true, CanonicalCpuKernel::tile});
    return output;
}

void check_fused_expert(const PackedMatrix& gate, const PackedMatrix& up, const PackedMatrix& down,
                        std::span<const std::uint16_t> input, std::size_t tokens, float limit,
                        std::span<const float> expected,
                        std::initializer_list<unsigned> worker_counts) {
    std::vector<float> storage(expected.size() + 2, canary);
    const auto output = std::span(storage).subspan(1, expected.size());
    for (const auto workers : worker_counts) {
        for (const bool batch_reuse : {false, true}) {
            std::fill(output.begin(), output.end(), canary);
            const CanonicalExpertJob job{gate.view(), up.view(), down.view(), input, output};
            canonical_experts_avx2({&job, 1}, tokens, limit,
                                   {workers, false, CanonicalCpuKernel::fused, batch_reuse});
            exact(output, expected);
            require(storage.front() == canary && storage.back() == canary,
                    "fused expert wrote its output canary");
        }
    }
}

void expert_cases() {
    // Small experts against the independent oracle, every format rotation and team setting.
    for (std::size_t index = 0; index < formats.size(); ++index) {
        const auto gate = make_matrix(formats[index], 256, 512, 0x11111U);
        const auto up   = make_matrix(formats[(index + 1) % formats.size()], 256, 512, 0x22222U);
        const auto down = make_matrix(formats[(index + 2) % formats.size()], 512, 256, 0x33333U);
        for (const std::size_t tokens : {1, 2, 3, 4, 5, 7}) {
            const auto input = make_input(512, tokens);
            for (const float limit : {0.5F, 10.0F, 12.25F}) {
                const auto expected = expert_oracle(gate, up, down, input, tokens, limit);
                exact(tile_expert(gate, up, down, input, tokens, limit, 3), expected);
                for (const auto& setting : team_settings) {
                    apply(setting);
                    check_fused_expert(gate, up, down, input, tokens, limit, expected, {1, 4, 11});
                }
                apply(team_settings[0]);
            }
        }
    }
    // Full model shape, each uniform class and the real mixed classes, T = 1, 3 and 5.
    // The last four are DeepSeek-V4.1-Flash-1214 UD-Q2_K_XL style mixes (IQ2_S/IQ3_XXS gate/up,
    // IQ3_S/IQ3_XXS/MXFP4/IQ2_XXS down).
    const std::array<std::array<QType, 3>, 9> classes{
        std::array{QType::GGUF_IQ1_M, QType::GGUF_IQ1_M, QType::GGUF_IQ1_M},
        std::array{QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS},
        std::array{QType::GGUF_IQ2_XS, QType::GGUF_IQ2_XS, QType::GGUF_IQ2_XS},
        std::array{QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS, QType::GGUF_IQ1_M},
        std::array{QType::GGUF_IQ2_XS, QType::GGUF_IQ2_XS, QType::GGUF_IQ2_XXS},
        std::array{QType::GGUF_IQ2_S, QType::GGUF_IQ2_S, QType::GGUF_IQ3_S},
        std::array{QType::GGUF_IQ3_XXS, QType::GGUF_IQ3_XXS, QType::GGUF_IQ3_XXS},
        std::array{QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS, QType::GGUF_MXFP4},
        std::array{QType::GGUF_IQ2_S, QType::GGUF_IQ2_XS, QType::GGUF_IQ2_XXS}};
    for (std::size_t index = 0; index < classes.size(); ++index) {
        const auto& formats_of = classes[index];
        const auto gate =
            make_matrix(formats_of[0], 2304, 5120, static_cast<std::uint32_t>(0x1000U + index));
        const auto up =
            make_matrix(formats_of[1], 2304, 5120, static_cast<std::uint32_t>(0x2000U + index));
        const auto down =
            make_matrix(formats_of[2], 5120, 2304, static_cast<std::uint32_t>(0x3000U + index));
        for (const std::size_t tokens : {1, 3, 5}) {
            const auto input    = make_input(5120, tokens);
            const auto expected = tile_expert(gate, up, down, input, tokens, 10.0F, 11);
            check_fused_expert(gate, up, down, input, tokens, 10.0F, expected, {1, 6, 8, 10, 11});
            std::cout << "full expert class=" << index << " T=" << tokens << " exact\n";
        }
    }
}

// Several experts of a layer in one call (shared and distinct inputs) equal single calls.
void batch_cases() {
    std::vector<PackedMatrix> matrices;
    for (std::size_t job = 0; job < 6; ++job) {
        matrices.push_back(
            make_matrix(formats[job % 3], 2304, 5120, static_cast<std::uint32_t>(0x900U + job)));
        matrices.push_back(make_matrix(formats[(job + 1) % 3], 2304, 5120,
                                       static_cast<std::uint32_t>(0xA00U + job)));
        matrices.push_back(make_matrix(formats[(job + 2) % 3], 5120, 2304,
                                       static_cast<std::uint32_t>(0xB00U + job)));
    }
    const auto shared = make_input(5120, 1);
    std::vector<std::vector<std::uint16_t>> distinct;
    for (std::size_t job = 0; job < 6; ++job) {
        auto input = make_input(5120, 1);
        std::rotate(input.begin(), input.begin() + 97 * (job + 1), input.end());
        distinct.push_back(std::move(input));
    }
    for (const bool same_input : {true, false}) {
        std::vector<std::vector<float>> expected;
        std::vector<std::vector<float>> outputs(6, std::vector<float>(5120, canary));
        std::vector<CanonicalExpertJob> jobs;
        for (std::size_t job = 0; job < 6; ++job) {
            const std::span<const std::uint16_t> input =
                same_input ? std::span<const std::uint16_t>(shared) : distinct[job];
            expected.push_back(tile_expert(matrices[3 * job], matrices[3 * job + 1],
                                           matrices[3 * job + 2], input, 1, 10.0F, 11));
            jobs.push_back({matrices[3 * job].view(), matrices[3 * job + 1].view(),
                            matrices[3 * job + 2].view(), input, outputs[job]});
        }
        for (const unsigned workers : {1U, 6U, 11U}) {
            for (auto& output : outputs) { std::fill(output.begin(), output.end(), canary); }
            canonical_experts_avx2(jobs, 1, 10.0F, {workers, false, CanonicalCpuKernel::fused});
            for (std::size_t job = 0; job < 6; ++job) { exact(outputs[job], expected[job]); }
            // The tile kernel through the batched entry point as well.
            for (auto& output : outputs) { std::fill(output.begin(), output.end(), canary); }
            canonical_experts_avx2(jobs, 1, 10.0F, {workers, true, CanonicalCpuKernel::tile});
            for (std::size_t job = 0; job < 6; ++job) { exact(outputs[job], expected[job]); }
        }
        std::cout << "6-expert batch shared_input=" << same_input << " exact\n";
    }
    // Rejections: aliasing outputs, mismatched shapes.
    auto aliased = std::vector<CanonicalExpertJob>{
        {matrices[0].view(), matrices[1].view(), matrices[2].view(), shared, std::span<float>()}};
    std::vector<float> one(5120), two(5120);
    std::vector<CanonicalExpertJob> pair{
        {matrices[0].view(), matrices[1].view(), matrices[2].view(), shared, one},
        {matrices[3].view(), matrices[4].view(), matrices[5].view(), shared, one}};
    rejects([&] { canonical_experts_avx2(pair, 1, 10.0F, {2, false, CanonicalCpuKernel::fused}); });
    pair[1].output_tn     = two;
    const auto small      = make_matrix(QType::GGUF_IQ1_M, 256, 512);
    const auto small_down = make_matrix(QType::GGUF_IQ1_M, 512, 256);
    std::vector<float> small_out(512);
    const auto small_in = make_input(512, 1);
    pair[1]             = {small.view(), small.view(), small_down.view(), small_in, small_out};
    rejects([&] { canonical_experts_avx2(pair, 1, 10.0F, {2, false, CanonicalCpuKernel::fused}); });
    rejects(
        [&] { canonical_experts_avx2(aliased, 1, 10.0F, {2, false, CanonicalCpuKernel::fused}); });
    rejects([&] {
        canonical_experts_avx2(
            pair, 1, 10.0F,
            {canonical_projection_max_workers + 1, false, CanonicalCpuKernel::fused});
    });
}

void batch_reuse_boundary_cases() {
    const detail::CanonicalFloatEnvironment environment;
    for (std::size_t format_index = 0; format_index < formats.size(); ++format_index) {
        for (const std::size_t columns : {2560, 2816}) {
            auto matrix = make_matrix(formats[format_index], 17, columns, 0xB471U);
            const auto block_bytes = block_bytes_256(matrix.format);
            const auto row_bytes = matrix.bytes().size() / matrix.rows;
            for (std::size_t block = 0; block < matrix.bytes().size(); block += block_bytes) {
                set_scale(matrix.format, matrix.bytes().subspan(block, block_bytes), 0x2800);
            }
            std::copy_n(matrix.bytes().data(), row_bytes, matrix.bytes().data() + row_bytes);
            std::copy_n(matrix.bytes().data(), row_bytes, matrix.bytes().data() + 2 * row_bytes);
            std::copy_n(matrix.bytes().data(), row_bytes, matrix.bytes().data() + 3 * row_bytes);
            set_scale(matrix.format, matrix.bytes().subspan(2 * row_bytes, block_bytes), 0x2801);
            const auto decoded = decode_matrix(matrix);
            for (const std::size_t tokens : {1, 2, 3, 4, 5}) {
                const auto input = make_input(columns, tokens);
                const auto expected = projection_oracle(decoded, input, matrix.rows, columns,
                                                         tokens, lane_stride(matrix.format));
                check_fused_projection(matrix, input, tokens, expected, {1});
                std::vector<float> widened(input.size());
                for (std::size_t index = 0; index < input.size(); ++index) {
                    widened[index] = scalar_widen(input[index]);
                }
                const detail::FusedMatrixView view{matrix.format, matrix.bytes().data(), columns,
                                                   row_bytes};
                const auto stride = matrix.rows + 3;
                std::vector<float> actual(tokens * stride + 2, canary);
                for (const bool batch_reuse : {false, true}) {
                    std::fill(actual.begin(), actual.end(), canary);
                    detail::fused_projection_rows_avx2(view, widened.data(), tokens, 1, 17,
                                                      actual.data() + 1, stride, 1, 0,
                                                      batch_reuse);
                    for (std::size_t token = 0; token < tokens; ++token) {
                        exact(std::span(actual).subspan(1 + token * stride, 16),
                              std::span(expected).subspan(token * matrix.rows + 1, 16));
                        std::vector<std::size_t> expected_rank(16), actual_rank(16);
                        std::iota(expected_rank.begin(), expected_rank.end(), 0);
                        std::iota(actual_rank.begin(), actual_rank.end(), 0);
                        std::stable_sort(expected_rank.begin(), expected_rank.end(),
                            [&](std::size_t left, std::size_t right) {
                                return expected[token * matrix.rows + 1 + left] >
                                       expected[token * matrix.rows + 1 + right];
                            });
                        std::stable_sort(actual_rank.begin(), actual_rank.end(),
                            [&](std::size_t left, std::size_t right) {
                                return actual[1 + token * stride + left] >
                                       actual[1 + token * stride + right];
                            });
                        require(actual_rank == expected_rank, "batch reuse changed boundary rank");
                        for (std::size_t row = 16; row < stride; ++row) {
                            require(actual[1 + token * stride + row] == canary,
                                    "batch-reuse projection overwrote row padding");
                        }
                    }
                    require(actual.front() == canary && actual.back() == canary,
                            "batch-reuse projection overwrote boundary canary");
                }
            }
        }
        const auto gate = make_matrix(formats[format_index], 65, 256, 0xC1A0U);
        const auto up = make_matrix(formats[(format_index + 1) % formats.size()], 65, 256,
                                     0xC1A1U);
        const detail::FusedMatrixView gate_view{gate.format, gate.bytes().data(), gate.columns,
                                                gate.bytes().size() / gate.rows};
        const detail::FusedMatrixView up_view{up.format, up.bytes().data(), up.columns,
                                              up.bytes().size() / up.rows};
        for (const std::size_t tokens : {1, 2, 3, 4, 5}) {
            const auto input = make_input(256, tokens);
            const auto gates = projection_oracle(decode_matrix(gate), input, 65, 256, tokens,
                                                 lane_stride(gate.format));
            const auto ups = projection_oracle(decode_matrix(up), input, 65, 256, tokens,
                                               lane_stride(up.format));
            std::vector<float> widened(input.size());
            for (std::size_t index = 0; index < input.size(); ++index) {
                widened[index] = scalar_widen(input[index]);
            }
            std::vector<float> limits{10.0F};
            for (const auto& projections : {gates, ups}) {
                for (const bool positive : {false, true}) {
                    const auto found = std::find_if(projections.begin(), projections.end(),
                        [&](float value) {
                            return std::isfinite(value) && (positive ? value > 0 : value < 0);
                        });
                    require(found != projections.end(), "clamp boundary fixture lacks a sign");
                    const auto boundary = std::fabs(scalar_widen(scalar_round_bf16(*found)));
                    require(boundary > 0 && std::isfinite(boundary),
                            "clamp boundary fixture is not finite and nonzero");
                    limits.push_back(std::nextafter(boundary, 0.0F));
                    limits.push_back(boundary);
                    limits.push_back(std::nextafter(boundary,
                                                     std::numeric_limits<float>::infinity()));
                }
            }
            constexpr std::size_t stride = 69;
            std::vector<float> actual(tokens * stride + 2, canary);
            for (const auto limit : limits) {
                const auto expected = activation_oracle(gates, ups, limit);
                for (const auto& range : {std::pair<std::size_t, std::size_t>{1, 2},
                                          {7, 16}, {15, 22}, {1, 65}}) {
                    for (const bool batch_reuse : {false, true}) {
                        std::fill(actual.begin(), actual.end(), canary);
                        detail::fused_gate_up_rows_avx2(gate_view, up_view, widened.data(), tokens,
                            range.first, range.second, limit, actual.data() + 1, stride, 0,
                            batch_reuse);
                        for (std::size_t token = 0; token < tokens; ++token) {
                            for (std::size_t row = 0; row < stride; ++row) {
                                const auto value = row >= range.first && row < range.second
                                    ? scalar_widen(expected[token * 65 + row]) : canary;
                                require(std::bit_cast<std::uint32_t>(actual[1 + token * stride + row]) ==
                                            std::bit_cast<std::uint32_t>(value),
                                        "batch-reuse gate/up clamp or row-boundary mismatch");
                            }
                        }
                        require(actual.front() == canary && actual.back() == canary,
                                "batch-reuse gate/up overwrote boundary canary");
                    }
                }
            }
        }
    }
}

void default_kernel_cases() {
    require(!CanonicalExpertOptions{}.batch_reuse, "batch reuse must default off");
    canonical_cpu_team_prepare(canonical_projection_max_workers);
    rejects([] { canonical_cpu_team_prepare(0); });
    const auto gate     = make_matrix(QType::GGUF_IQ2_XXS, 256, 256, 1);
    const auto up       = make_matrix(QType::GGUF_IQ2_XS, 256, 256, 2);
    const auto down     = make_matrix(QType::GGUF_IQ1_M, 256, 256, 3);
    const auto saved_batch_reuse = canonical_cpu_default_batch_reuse();
    for (const auto kernel : {CanonicalCpuKernel::tile, CanonicalCpuKernel::fused}) {
        set_canonical_cpu_default_kernel(kernel);
        require(canonical_cpu_default_kernel() == kernel, "default kernel override ignored");
        for (const std::size_t tokens : {1, 2, 3, 4, 5}) {
            const auto input = make_input(256, tokens);
            const auto expected = expert_oracle(gate, up, down, input, tokens, 10.0F);
            std::vector<float> output(input.size());
            for (const bool batch_reuse : {false, true, false}) {
                set_canonical_cpu_default_batch_reuse(batch_reuse);
                require(canonical_cpu_default_batch_reuse() == batch_reuse,
                        "default batch-reuse override ignored");
                canonical_expert_avx2(gate.view(), up.view(), down.view(), input, output,
                                      tokens, 10.0F, 4, true);
                exact(output, expected);
            }
        }
    }
    set_canonical_cpu_default_kernel(CanonicalCpuKernel::tile);
    set_canonical_cpu_default_batch_reuse(saved_batch_reuse);
}

void float_environment_cases() {
    const auto gate     = make_matrix(QType::GGUF_IQ2_XS, 256, 512, 5);
    const auto up       = make_matrix(QType::GGUF_IQ1_M, 256, 512, 6);
    const auto down     = make_matrix(QType::GGUF_IQ2_XXS, 512, 256, 7);
    const auto input    = make_input(512, 2);
    const auto expected = expert_oracle(gate, up, down, input, 2, 10.0F);
    std::vector<float> output(expected.size());
    for (const auto rounding : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        for (const auto flush : {0U, 0x0040U, 0x8000U, 0x8040U}) {
            for (const unsigned workers : {1U, 11U}) {
                const SavedEnvironment saved;
                require(std::fesetround(rounding) == 0, "cannot select test rounding mode");
                std::feraiseexcept(FE_INEXACT);
                _mm_setcsr((_mm_getcsr() & ~0x8040U) | flush);
                const auto before_mxcsr = _mm_getcsr();
                const auto before_flags = std::fetestexcept(FE_ALL_EXCEPT);
                const CanonicalExpertJob job{gate.view(), up.view(), down.view(), input, output};
                canonical_experts_avx2({&job, 1}, 2, 10.0F,
                                       {workers, false, CanonicalCpuKernel::fused});
                require(_mm_getcsr() == before_mxcsr && std::fegetround() == rounding &&
                            std::fetestexcept(FE_ALL_EXCEPT) == before_flags,
                        "fused expert did not restore the caller FP environment");
                exact(output, expected);
            }
        }
    }
}

// ---- Original GGUF expert bytes (read-only, a few experts). ----

struct GgufTensor {
    std::string path;
    std::uint64_t offset = 0; // absolute file offset of element 0
    std::vector<std::uint64_t> dims;
    std::uint32_t type = 0;
};

std::map<std::string, GgufTensor> gguf_tensors(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    require(file.good(), "cannot open GGUF shard");
    const auto read = [&](void* data, std::size_t bytes) {
        file.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
        require(file.good(), "truncated GGUF header");
    };
    const auto u32 = [&] {
        std::uint32_t v;
        read(&v, 4);
        return v;
    };
    const auto u64 = [&] {
        std::uint64_t v;
        read(&v, 8);
        return v;
    };
    const auto text = [&] {
        const auto length = u64();
        require(length < (1ULL << 24), "GGUF string too long");
        std::string value(length, '\0');
        if (length) { read(value.data(), length); }
        return value;
    };
    const auto scalar_size = [](std::uint32_t type) -> std::size_t {
        switch (type) {
        case 0:
        case 1:
        case 7:
            return 1;
        case 2:
        case 3:
            return 2;
        case 4:
        case 5:
        case 6:
            return 4;
        case 10:
        case 11:
        case 12:
            return 8;
        default:
            throw std::runtime_error("unknown GGUF scalar type");
        }
    };
    require(u32() == 0x46554747U, "not a GGUF file");
    require(u32() == 3, "unsupported GGUF version");
    const auto tensors      = u64();
    const auto values       = u64();
    std::uint64_t alignment = 32;
    for (std::uint64_t index = 0; index < values; ++index) {
        const auto key  = text();
        const auto type = u32();
        if (type == 8) {
            text();
        } else if (type == 9) {
            const auto element = u32();
            const auto count   = u64();
            if (element == 8) {
                for (std::uint64_t item = 0; item < count; ++item) { text(); }
            } else {
                file.seekg(static_cast<std::streamoff>(count * scalar_size(element)),
                           std::ios::cur);
            }
        } else {
            std::uint64_t value = 0;
            read(&value, scalar_size(type));
            if (key == "general.alignment") { alignment = value; }
        }
    }
    std::vector<GgufTensor> list;
    std::vector<std::string> names;
    for (std::uint64_t index = 0; index < tensors; ++index) {
        GgufTensor tensor;
        names.push_back(text());
        const auto dims = u32();
        for (std::uint32_t dim = 0; dim < dims; ++dim) { tensor.dims.push_back(u64()); }
        tensor.type   = u32();
        tensor.offset = u64();
        tensor.path   = path;
        list.push_back(tensor);
    }
    const auto header = static_cast<std::uint64_t>(file.tellg());
    const auto data   = (header + alignment - 1) / alignment * alignment;
    std::map<std::string, GgufTensor> result;
    for (std::size_t index = 0; index < list.size(); ++index) {
        list[index].offset += data;
        result.emplace(names[index], list[index]);
    }
    return result;
}

QType ggml_format(std::uint32_t type) {
    switch (type) {
    case 16:
        return QType::GGUF_IQ2_XXS;
    case 17:
        return QType::GGUF_IQ2_XS;
    case 29:
        return QType::GGUF_IQ1_M;
    case 18:
        return QType::GGUF_IQ3_XXS;
    case 21:
        return QType::GGUF_IQ3_S;
    case 22:
        return QType::GGUF_IQ2_S;
    case 39:
        return QType::GGUF_MXFP4;
    default:
        throw std::runtime_error("unexpected expert tensor type");
    }
}

PackedMatrix read_rows(const GgufTensor& tensor, std::size_t expert, std::size_t rows) {
    const auto format    = ggml_format(tensor.type);
    const auto columns   = static_cast<std::size_t>(tensor.dims.at(0));
    const auto all_rows  = static_cast<std::size_t>(tensor.dims.at(1));
    const auto row_bytes = columns / 256 * block_bytes_256(format);
    require(expert < tensor.dims.at(2) && rows <= all_rows, "expert outside tensor");
    PackedMatrix matrix{format, rows, columns, std::vector<std::byte>(rows * row_bytes + 2)};
    std::ifstream file(tensor.path, std::ios::binary);
    file.seekg(static_cast<std::streamoff>(tensor.offset + expert * all_rows * row_bytes));
    file.read(reinterpret_cast<char*>(matrix.bytes().data()),
              static_cast<std::streamsize>(rows * row_bytes));
    require(file.good(), "cannot read expert bytes");
    return matrix;
}

std::vector<std::uint16_t> realistic_input(std::size_t columns, std::size_t tokens,
                                           std::uint64_t seed) {
    std::vector<std::uint16_t> result(columns * tokens);
    for (auto& value : result) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        const float uniform = static_cast<float>(seed >> 40) / static_cast<float>(1ULL << 24);
        value               = scalar_round_bf16((uniform - 0.5F) * 6.0F);
    }
    return result;
}

void real_cases(std::span<char*> paths) {
    std::map<std::string, GgufTensor> tensors;
    for (char* path : paths) { tensors.merge(gguf_tensors(path)); }
    std::size_t experts = 0, projections = 0;
    for (const auto& [name, tensor] : tensors) {
        const auto layer_end = name.find(".ffn_gate_exps.weight");
        if (name.rfind("blk.", 0) != 0 || layer_end == std::string::npos) { continue; }
        const auto layer = name.substr(4, layer_end - 4);
        // Layers 36 and 38 as complete experts (IQ2_XXS/IQ2_XXS/IQ1_M, IQ2_XS/IQ2_XS/IQ2_XXS);
        // 128-row slices of layers 0 (IQ1_M) and 39 (IQ2_XS) for the remaining format/K pairs.
        if (layer != "0" && layer != "36" && layer != "38" && layer != "39") { continue; }
        const auto up_it   = tensors.find("blk." + layer + ".ffn_up_exps.weight");
        const auto down_it = tensors.find("blk." + layer + ".ffn_down_exps.weight");
        if (up_it == tensors.end() || down_it == tensors.end()) { continue; }
        const auto& up           = up_it->second;
        const auto& down         = down_it->second;
        const std::size_t expert = 7 + 61 * std::stoul(layer) % 377;
        if (layer == "0" || layer == "39") {
            // Row subsets of the remaining (format, K) combinations: 128 rows each.
            for (const auto* matrix_tensor : {&tensor, &down}) {
                const auto matrix = read_rows(*matrix_tensor, expert, 128);
                for (const std::size_t tokens : {1, 2}) {
                    const auto input    = realistic_input(matrix.columns, tokens, 0x5EED + tokens);
                    const auto expected =
                        projection_oracle(decode_matrix(matrix), input, matrix.rows,
                                          matrix.columns, tokens, lane_stride(matrix.format));
                    exact(tile_projection(matrix, input, tokens, 4, true), expected);
                    check_fused_projection(matrix, input, tokens, expected, {1, 11});
                    ++projections;
                }
                std::cout << "real rows layer=" << layer << " expert=" << expert
                          << " format=" << static_cast<unsigned>(matrix.format)
                          << " K=" << matrix.columns << " exact\n";
            }
            continue;
        }
        const auto gate_matrix =
            read_rows(tensor, expert, static_cast<std::size_t>(tensor.dims[1]));
        const auto up_matrix   = read_rows(up, expert, static_cast<std::size_t>(up.dims[1]));
        const auto down_matrix = read_rows(down, expert, static_cast<std::size_t>(down.dims[1]));
        for (const std::size_t tokens : {1, 2}) {
            const auto input = realistic_input(5120, tokens, 0xC0FFEE + tokens);
            const auto expected =
                tile_expert(gate_matrix, up_matrix, down_matrix, input, tokens, 10.0F, 11);
            check_fused_expert(gate_matrix, up_matrix, down_matrix, input, tokens, 10.0F, expected,
                               {1, 6, 11});
            for (const auto* matrix : {&gate_matrix, &down_matrix}) {
                const auto in        = realistic_input(matrix->columns, tokens, 0xBEEF + tokens);
                const auto reference = tile_projection(*matrix, in, tokens, 11, false);
                check_fused_projection(*matrix, in, tokens, reference, {1, 11});
                ++projections;
            }
            ++experts;
        }
        std::cout << "real expert layer=" << layer << " expert=" << expert
                  << " formats=" << static_cast<unsigned>(gate_matrix.format) << '/'
                  << static_cast<unsigned>(up_matrix.format) << '/'
                  << static_cast<unsigned>(down_matrix.format) << " exact\n";
    }
    require(experts + projections > 0, "no expert tensors found in the given shards");
    std::cout << "real GGUF bytes: " << experts << " expert and " << projections
              << " projection comparisons exact\n";
}

// ---- Cold-weight benchmark. ----

struct BenchPool {
    std::vector<std::byte> storage;
    std::vector<std::array<Weight, 3>> experts;
    std::size_t expert_bytes = 0;
};

BenchPool make_pool(const std::array<QType, 3>& classes, std::size_t pool_bytes) {
    BenchPool pool;
    const std::array<std::pair<std::size_t, std::size_t>, 3> shapes{
        std::pair{std::size_t{2304}, std::size_t{5120}},
        std::pair{std::size_t{2304}, std::size_t{5120}},
        std::pair{std::size_t{5120}, std::size_t{2304}}};
    std::array<std::size_t, 3> bytes{};
    for (std::size_t role = 0; role < 3; ++role) {
        bytes[role] =
            shapes[role].first * shapes[role].second / 256 * gguf_block_shape(classes[role]).bytes;
        pool.expert_bytes += bytes[role];
    }
    const auto count = (pool_bytes + pool.expert_bytes - 1) / pool.expert_bytes;
    pool.storage.resize(count * pool.expert_bytes);
    std::uint64_t state = 0x243F6A8885A308D3ULL;
    auto* words         = reinterpret_cast<std::uint64_t*>(pool.storage.data());
    for (std::size_t index = 0; index < pool.storage.size() / 8; ++index) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        words[index] = state;
    }
    std::size_t offset = 0;
    for (std::size_t expert = 0; expert < count; ++expert) {
        std::array<Weight, 3> weights;
        for (std::size_t role = 0; role < 3; ++role) {
            const auto block_bytes = gguf_block_shape(classes[role]).bytes;
            auto span              = std::span(pool.storage).subspan(offset, bytes[role]);
            for (std::size_t block = 0; block < bytes[role] / block_bytes; ++block) {
                // Realistic FP16 block scales, 2^-8 .. 2^-6.
                set_scale(
                    classes[role], span.subspan(block * block_bytes, block_bytes),
                    static_cast<std::uint16_t>(0x1C00 + (block * 2654435761U >> 20) % 0x0800));
            }
            Weight& weight       = weights[role];
            weight.payload       = pool.storage.data();
            weight.payload_bytes = pool.storage.size();
            weight.qdata         = span.data();
            weight.qtype         = classes[role];
            weight.layout        = QuantLayout::GgufBlocks;
            weight.n             = static_cast<std::int32_t>(shapes[role].first);
            weight.k             = static_cast<std::int32_t>(shapes[role].second);
            offset += bytes[role];
        }
        pool.experts.push_back(weights);
    }
    return pool;
}

std::vector<unsigned> parse_list(std::string_view text) {
    std::vector<unsigned> result;
    while (!text.empty()) {
        const auto comma  = text.find(',');
        const auto item   = text.substr(0, comma);
        unsigned value    = 0;
        const auto parsed = std::from_chars(item.data(), item.data() + item.size(), value);
        require(parsed.ec == std::errc{} && parsed.ptr == item.data() + item.size(),
                "invalid number list");
        result.push_back(value);
        text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1);
    }
    return result;
}

void benchmark(int argc, char** argv) {
    std::vector<unsigned> worker_counts{6, 8, 10, 11};
    std::vector<unsigned> batches{1, 6};
    std::size_t pool_mb     = 1100;
    std::size_t iterations  = 0;
    bool tile               = true;
    unsigned gap_us         = 0;
    unsigned prepare_us     = 0; // wake-ahead this long before each call (within the gap)
    std::string classes_arg = "all";
    for (int index = 2; index + 1 < argc; index += 2) {
        const std::string_view key(argv[index]);
        const std::string_view value(argv[index + 1]);
        if (key == "--workers") {
            worker_counts = parse_list(value);
        } else if (key == "--batch") {
            batches = parse_list(value);
        } else if (key == "--pool-mb") {
            pool_mb = parse_list(value).at(0);
        } else if (key == "--iterations") {
            iterations = parse_list(value).at(0);
        } else if (key == "--tile") {
            tile = parse_list(value).at(0) != 0;
        } else if (key == "--gap-us") {
            gap_us = parse_list(value).at(0);
        } else if (key == "--prepare-us") {
            prepare_us = parse_list(value).at(0);
        } else if (key == "--classes") {
            classes_arg = value;
        } else {
            throw std::runtime_error("unknown benchmark option");
        }
    }
    const std::map<std::string, std::array<QType, 3>> all_classes{
        {"iq1m", {QType::GGUF_IQ1_M, QType::GGUF_IQ1_M, QType::GGUF_IQ1_M}},
        {"xxs", {QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS}},
        {"xs", {QType::GGUF_IQ2_XS, QType::GGUF_IQ2_XS, QType::GGUF_IQ2_XS}},
        {"xxs_xxs_iq1m", {QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XXS, QType::GGUF_IQ1_M}}};
    const auto options = canonical_team_options();
    std::cout << "cold-weight CPU expert benchmark K=5120 M=2304 T=1, pool >= " << pool_mb
              << " MB rotated, pin=" << options.pin << " spin_us=" << options.spin_us
              << " prefetch_rows=" << options.prefetch_rows
              << " gate_up_rows=" << options.gate_up_rows << " down_rows=" << options.down_rows
              << " gap_us=" << gap_us << " prepare_us=" << prepare_us << '\n';
    const auto input = realistic_input(5120, 1, 0x1234);
    for (const auto& [name, classes] : all_classes) {
        if (classes_arg != "all" && classes_arg.find(name) == std::string::npos) { continue; }
        const auto pool  = make_pool(classes, pool_mb << 20);
        const auto count = pool.experts.size();
        for (const auto batch : batches) {
            std::vector<std::vector<float>> outputs(batch, std::vector<float>(5120));
            for (const auto kernel : {CanonicalCpuKernel::tile, CanonicalCpuKernel::fused}) {
                if (kernel == CanonicalCpuKernel::tile && !tile) { continue; }
                for (const auto workers : worker_counts) {
                    const auto calls =
                        iterations ? iterations : std::max<std::size_t>(2 * count / batch, 8);
                    std::vector<double> samples;
                    std::size_t cursor     = 0;
                    std::uint64_t checksum = 1469598103934665603ULL;
                    for (std::size_t call = 0; call < calls + 2; ++call) {
                        std::vector<CanonicalExpertJob> jobs;
                        for (std::size_t job = 0; job < batch; ++job) {
                            const auto& weights = pool.experts[cursor++ % count];
                            jobs.push_back(
                                {weights[0], weights[1], weights[2], input, outputs[job]});
                        }
                        if (gap_us) {
                            // Busy gap, like the engine thread spinning on a CUDA sync between
                            // CPU experts (sleep_for rounds up to the OS timer tick).
                            const auto begin = std::chrono::steady_clock::now();
                            const auto until = begin + std::chrono::microseconds(gap_us);
                            const auto wake =
                                until - std::chrono::microseconds(std::min(prepare_us, gap_us));
                            bool prepared = prepare_us == 0;
                            for (auto now = begin; now < until;
                                 now      = std::chrono::steady_clock::now()) {
                                if (!prepared && now >= wake) {
                                    canonical_cpu_team_prepare(workers);
                                    prepared = true;
                                }
                                _mm_pause();
                            }
                        }
                        const auto start = std::chrono::steady_clock::now();
                        canonical_experts_avx2(jobs, 1, 10.0F, {workers, true, kernel});
                        const auto end = std::chrono::steady_clock::now();
                        if (call >= 2) {
                            samples.push_back(
                                std::chrono::duration<double, std::milli>(end - start).count());
                        }
                        for (const auto value : outputs[0]) {
                            checksum =
                                (checksum ^ std::bit_cast<std::uint32_t>(value)) * 1099511628211ULL;
                        }
                    }
                    std::sort(samples.begin(), samples.end());
                    const double mean =
                        std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
                    const double median     = samples[samples.size() / 2];
                    const double per_expert = mean / batch;
                    std::printf("class=%s kernel=%s workers=%u batch=%u calls=%zu mean_ms=%.4f "
                                "median_ms=%.4f min_ms=%.4f ms_per_expert=%.4f GB/s=%.2f "
                                "expert_MB=%.2f pool_experts=%zu checksum=%llu\n",
                                name.c_str(), kernel == CanonicalCpuKernel::tile ? "tile" : "fused",
                                workers, batch, samples.size(), mean, median, samples.front(),
                                per_expert, pool.expert_bytes / (per_expert * 1e6),
                                pool.expert_bytes / 1e6, count,
                                static_cast<unsigned long long>(checksum));
                    std::fflush(stdout);
                }
            }
        }
    }
}

// Hot single-projection throughput (weights reused, L2/L3 resident): ns per 8-weight octet.
// Effective core clock from a dependent 1-cycle-latency integer vector add chain.
double clock_ghz() {
    auto value                = _mm_set1_epi32(1);
    const auto one            = _mm_set1_epi32(1);
    const auto start          = std::chrono::steady_clock::now();
    constexpr long long steps = 400'000'000;
    for (long long step = 0; step < steps; step += 4) {
        value = _mm_add_epi32(value, one);
        value = _mm_add_epi32(value, one);
        value = _mm_add_epi32(value, one);
        value = _mm_add_epi32(value, one);
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    require(_mm_cvtsi128_si32(value) != 0, "clock chain folded");
    return steps / seconds / 1e9;
}

void projection_benchmark(unsigned workers) {
    std::printf("single-thread clock estimate %.2f GHz\n", clock_ghz());
    for (const auto format : formats) {
        for (const auto& [rows, columns] : {std::pair<std::size_t, std::size_t>{2304, 5120},
                                            std::pair<std::size_t, std::size_t>{5120, 2304},
                                            std::pair<std::size_t, std::size_t>{512, 5120}}) {
            auto matrix = make_matrix(format, rows, columns, 0x51U);
            for (std::size_t block = 0;
                 block < matrix.bytes().size() / gguf_block_shape(format).bytes; ++block) {
                set_scale(format,
                          matrix.bytes().subspan(block * gguf_block_shape(format).bytes,
                                                 gguf_block_shape(format).bytes),
                          static_cast<std::uint16_t>(0x1C00 + block % 0x0800));
            }
            const auto input = realistic_input(columns, 1, 0x77);
            std::vector<float> output(rows);
            for (const bool fused : {false, true}) {
                const auto run = [&] {
                    if (fused) {
                        canonical_projection_fused_avx2(format, matrix.bytes(), input, output, rows,
                                                        columns, 1, workers);
                    } else {
                        canonical_projection_avx2(format, matrix.bytes(), input, output, rows,
                                                  columns, 1, workers, true);
                    }
                };
                run();
                std::vector<double> samples;
                for (int repeat = 0; repeat < 40; ++repeat) {
                    const auto start = std::chrono::steady_clock::now();
                    run();
                    samples.push_back(std::chrono::duration<double, std::nano>(
                                          std::chrono::steady_clock::now() - start)
                                          .count());
                }
                std::sort(samples.begin(), samples.end());
                const double octets = static_cast<double>(rows) * columns / 8;
                std::printf("hot projection format=%u N=%zu K=%zu workers=%u kernel=%s "
                            "median_us=%.1f ns_per_octet_per_worker=%.3f\n",
                            static_cast<unsigned>(format), rows, columns, workers,
                            fused ? "fused" : "tile", samples[samples.size() / 2] / 1e3,
                            samples[samples.size() / 2] * workers / octets);
            }
        }
    }
}

// Plain DRAM read bandwidth with n threads over a 1 GiB buffer (the CPU tier's floor).
void bandwidth_probe(std::span<const unsigned> thread_counts) {
    constexpr std::size_t bytes = std::size_t{1} << 30;
    std::vector<__m128i> buffer(bytes / sizeof(__m128i));
    for (std::size_t index = 0; index < buffer.size(); ++index) {
        buffer[index] = _mm_set1_epi64x(static_cast<long long>(index));
    }
    for (const auto threads : thread_counts) {
        double best = 0;
        for (int repeat = 0; repeat < 3; ++repeat) {
            std::vector<std::thread> pool;
            std::vector<long long> sums(threads);
            const auto start = std::chrono::steady_clock::now();
            for (unsigned thread = 0; thread < threads; ++thread) {
                pool.emplace_back([&, thread] {
                    const auto chunk = buffer.size() / threads;
                    auto sum0 = _mm_setzero_si128(), sum1 = _mm_setzero_si128();
                    for (std::size_t index = thread * chunk; index < (thread + 1) * chunk;
                         index += 2) {
                        sum0 = _mm_add_epi64(sum0, buffer[index]);
                        sum1 = _mm_add_epi64(sum1, buffer[index + 1]);
                    }
                    sums[thread] = _mm_cvtsi128_si64(_mm_add_epi64(sum0, sum1));
                });
            }
            for (auto& thread : pool) { thread.join(); }
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            best = std::max(best, bytes / seconds / 1e9);
        }
        std::printf("read bandwidth threads=%u best_GB/s=%.2f (unpinned)\n", threads, best);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (!canonical_fused_avx2_available()) {
        std::cout << "SKIP: fused canonical CPU path requires AVX2, FMA, BMI2 and OS YMM state\n";
        return 77;
    }
    try {
        const SavedEnvironment saved;
        require(std::fesetround(FE_TONEAREST) == 0, "cannot establish test RN");
        _mm_setcsr((_mm_getcsr() & ~0xE040U) | 0x1F80U);
        if (argc > 1 && std::string_view(argv[1]) == "--cpus") {
            std::cout << "default helper CPUs:";
            for (const int cpu : canonical_team_default_cpus(canonical_projection_max_workers)) {
                std::cout << ' ' << cpu;
            }
            std::cout << '\n';
            return 0;
        }
        if (argc > 1 && std::string_view(argv[1]) == "--bandwidth") {
            const auto counts = parse_list(argc > 2 ? argv[2] : "1,2,4,6,8,10,11,12");
            bandwidth_probe(counts);
            return 0;
        }
        if (argc > 1 && std::string_view(argv[1]) == "--bench-projection") {
            for (const auto workers : parse_list(argc > 2 ? argv[2] : "1")) {
                projection_benchmark(workers);
            }
            return 0;
        }
        if (argc > 1 && std::string_view(argv[1]) == "--bench") {
            benchmark(argc, argv);
            return 0;
        }
        if (argc > 1 && std::string_view(argv[1]) == "--real") {
            require(argc > 2, "usage: --real <shard.gguf>...");
            real_cases(std::span(argv + 2, static_cast<std::size_t>(argc - 2)));
            return 0;
        }
        require(argc == 1 || (argc == 3 && std::string_view(argv[1]) == "--section"),
                "usage: test_canonical_fused [--section <name> | --real <gguf>... | "
                "--bench [options]]");
        const std::string_view section = argc == 3 ? argv[2] : "all";
        const auto selected            = [&](std::string_view name) {
            return section == "all" || section == name;
        };
        const auto started = std::chrono::steady_clock::now();
        if (selected("rejections")) { projection_rejections(); }
        if (selected("swiglu")) { swiglu_cases(); }
        if (selected("basis")) { basis_and_subnormals(); }
        if (selected("projection")) { projection_cases(); }
        if (selected("expert")) { expert_cases(); }
        if (selected("batch")) { batch_cases(); }
        if (selected("batch-reuse")) { batch_reuse_boundary_cases(); }
        if (selected("default")) { default_kernel_cases(); }
        if (selected("environment")) { float_environment_cases(); }
        std::cout
            << "fused canonical CPU path bitwise equal to the tile path and oracle ("
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
            << " s)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}

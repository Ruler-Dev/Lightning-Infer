#include "artifact/formats.h"
#include "core/weight_view.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/projection_fp32.h"
#include "ops/linear/gguf/blocks_cpu.h"
#include "ops/linear/gguf/gguf_dispatch.h"
#include "ops/op_tester.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Shared immutable GGML codebooks only (iq3s_grid, kmask_iq2xs); MIT, third_party/ggml-quants.
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../../../third_party/ggml-quants/src/ggml-common.h"

using namespace infernix;
using namespace infernix::test;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid GGUF linear input was accepted");
}

namespace cpu_oracle {

// Independent row decoders written from ggml-quants.c dequantize_row_q6_K and
// dequantize_row_iq3_s (llama.cpp a25c9865): byte-indexed wire fields, float arithmetic in the
// reference's operation order. They share no code with ops::gguf::decode_blocks.
unsigned byte_at(const std::byte* block, int offset) {
    return std::to_integer<unsigned>(block[offset]);
}

float fp16(unsigned bits) {
    const unsigned exponent = (bits >> 10) & 31;
    const unsigned fraction = bits & 1023;
    float magnitude;
    if (exponent == 31) {
        magnitude = std::bit_cast<float>(0x7F800000U | (fraction << 13));
    } else if (exponent == 0) {
        magnitude = static_cast<float>(std::ldexp(double(fraction), -24));
    } else {
        magnitude = static_cast<float>(std::ldexp(1024.0 + fraction, int(exponent) - 25));
    }
    return bits & 0x8000 ? -magnitude : magnitude;
}

void row_q6_K(const std::byte* x, float* y) {
    const float d    = fp16(byte_at(x, 208) | (byte_at(x, 209) << 8));
    const auto* ql   = x;
    const auto* qh   = x + 128;
    const auto* sc   = x + 192;
    const auto scale = [](const std::byte* field, int index) {
        return static_cast<std::int8_t>(byte_at(field, index));
    };
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is    = l / 16;
            const auto q1   = static_cast<std::int8_t>(
                ((byte_at(ql, l + 0) & 0xF) | (((byte_at(qh, l) >> 0) & 3) << 4)) - 32);
            const auto q2   = static_cast<std::int8_t>(
                ((byte_at(ql, l + 32) & 0xF) | (((byte_at(qh, l) >> 2) & 3) << 4)) - 32);
            const auto q3   = static_cast<std::int8_t>(
                ((byte_at(ql, l + 0) >> 4) | (((byte_at(qh, l) >> 4) & 3) << 4)) - 32);
            const auto q4   = static_cast<std::int8_t>(
                ((byte_at(ql, l + 32) >> 4) | (((byte_at(qh, l) >> 6) & 3) << 4)) - 32);
            y[l + 0]  = d * scale(sc, is + 0) * q1;
            y[l + 32] = d * scale(sc, is + 2) * q2;
            y[l + 64] = d * scale(sc, is + 4) * q3;
            y[l + 96] = d * scale(sc, is + 6) * q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

// ggml-quants.c dequantize_row_q2_K, transcribed loop for loop.
void row_q2_K(const std::byte* x, float* y) {
    const float d   = fp16(byte_at(x, 80) | (byte_at(x, 81) << 8));
    const float min = fp16(byte_at(x, 82) | (byte_at(x, 83) << 8));
    const auto* sc  = x;
    const auto* q   = x + 16;
    int is          = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            auto packed = byte_at(sc, is++);
            float dl    = d * (packed & 0xF);
            float ml    = min * (packed >> 4);
            for (int l = 0; l < 16; ++l) {
                const float product = dl * static_cast<std::int8_t>((byte_at(q, l) >> shift) & 3);
                *y++                = product - ml;
            }
            packed = byte_at(sc, is++);
            dl     = d * (packed & 0xF);
            ml     = min * (packed >> 4);
            for (int l = 0; l < 16; ++l) {
                const float product =
                    dl * static_cast<std::int8_t>((byte_at(q, l + 16) >> shift) & 3);
                *y++ = product - ml;
            }
            shift += 2;
        }
        q += 32;
    }
}

void row_iq3_s(const std::byte* x, float* y) {
    const float d = fp16(byte_at(x, 0) | (byte_at(x, 1) << 8));
    const auto* qs     = x + 2;
    const auto* qh     = x + 66;
    const auto* signs  = x + 74;
    const auto* scales = x + 106;
    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
        const float db1 = d * (1 + 2 * (byte_at(scales, ib32 / 2) & 0xf));
        const float db2 = d * (1 + 2 * (byte_at(scales, ib32 / 2) >> 4));
        for (int half = 0; half < 2; ++half) {
            const float db = half ? db2 : db1;
            for (int l = 0; l < 4; ++l) {
                const auto* grid1 = reinterpret_cast<const std::uint8_t*>(
                    iq3s_grid + (byte_at(qs, 2 * l + 0) | ((byte_at(qh, half) << (8 - 2 * l)) & 256)));
                const auto* grid2 = reinterpret_cast<const std::uint8_t*>(
                    iq3s_grid + (byte_at(qs, 2 * l + 1) | ((byte_at(qh, half) << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * grid1[j] * (byte_at(signs, l) & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db * grid2[j] * (byte_at(signs, l) & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
        }
        qh += 2;
    }
}

std::size_t compared_blocks = 0;

// Decodes `blocks` (copied to an odd offset so the implementation sees unaligned input) with
// ops::gguf::decode_blocks and requires bitwise equality with the oracle for every value.
void compare(QType format, const std::vector<std::byte>& blocks) {
    const auto shape = gguf_block_shape(format);
    const auto count = blocks.size() / shape.bytes;
    std::vector<std::byte> shifted(blocks.size() + 3, std::byte{0x5A});
    std::copy(blocks.begin(), blocks.end(), shifted.begin() + 3);
    std::vector<float> actual(count * shape.elements, std::bit_cast<float>(0x7FC0DEADU));
    ops::gguf::decode_blocks(format, std::span(shifted).subspan(3, blocks.size()), actual);
    std::array<float, 256> expected;
    for (std::size_t index = 0; index < count; ++index) {
        const auto* block = blocks.data() + index * shape.bytes;
        if (format == QType::GGUF_Q6_K) {
            row_q6_K(block, expected.data());
        } else if (format == QType::GGUF_Q2_K) {
            row_q2_K(block, expected.data());
        } else {
            row_iq3_s(block, expected.data());
        }
        for (std::size_t value = 0; value < shape.elements; ++value) {
            const float got = actual[index * shape.elements + value];
            const bool same = std::bit_cast<std::uint32_t>(got) ==
                                  std::bit_cast<std::uint32_t>(expected[value]) ||
                              (std::isnan(got) && std::isnan(expected[value]));
            if (!same) {
                std::cerr << artifact::format_name(format) << " block " << index << " value "
                          << value << " actual " << got << " expected " << expected[value]
                          << '\n';
                throw std::runtime_error("GGUF CPU decode differs from ggml-quants.c oracle");
            }
        }
    }
    compared_blocks += count;
}

void store_half(std::vector<std::byte>& blocks, std::size_t offset, unsigned bits) {
    blocks[offset]     = std::byte(bits & 255);
    blocks[offset + 1] = std::byte(bits >> 8);
}

void q6_K_cases() {
    constexpr int bytes = 210;
    std::minstd_rand random(0x6B);
    // Every int8 scale x every 6-bit code at every scale slot and value position.
    std::vector<std::byte> blocks(256 * 64 * bytes);
    for (int scale = 0; scale < 256; ++scale) {
        for (int code = 0; code < 64; ++code) {
            auto* block = blocks.data() + (scale * 64 + code) * bytes;
            for (int value = 0; value < 128; ++value) {
                const int low  = (code + value) & 15;
                const int high = (code + 3 * value) & 15;
                block[value]   = std::byte(low | (high << 4));
            }
            for (int value = 0; value < 64; ++value) {
                block[128 + value] = std::byte(((code >> 4) | ((code + value) & 63) << 2) & 255);
            }
            for (int slot = 0; slot < 16; ++slot) { block[192 + slot] = std::byte((scale + 17 * slot) & 255); }
            const unsigned d = (scale * 64 + code) % 3 == 0 ? 0x3C00U : 0x2E66U | ((code & 1) << 15);
            block[208] = std::byte(d & 255);
            block[209] = std::byte(d >> 8);
        }
    }
    compare(QType::GGUF_Q6_K, blocks);
    // Every FP16 d (zero, subnormal, normal, max, infinities, NaN) with random fields.
    blocks.assign(65536 * std::size_t(bytes), std::byte{});
    for (auto& value : blocks) { value = std::byte(random() & 255); }
    for (unsigned bits = 0; bits < 65536; ++bits) { store_half(blocks, bits * bytes + 208, bits); }
    compare(QType::GGUF_Q6_K, blocks);
    // Extreme magnitudes: max FP16 d with scale -128 and codes -32 / 31.
    blocks.assign(4 * bytes, std::byte{});
    for (int index = 0; index < 4; ++index) {
        auto* block = blocks.data() + index * bytes;
        std::fill(block, block + 192, std::byte(index % 2 ? 0xFF : 0x00));
        std::fill(block + 192, block + 208, std::byte(index / 2 ? 0x80 : 0x7F));
        store_half(blocks, index * bytes + 208, index % 2 ? 0x7BFFU : 0xFBFFU);
    }
    compare(QType::GGUF_Q6_K, blocks);
}

void iq3_s_cases() {
    constexpr int bytes = 110;
    std::minstd_rand random(0x35);
    // Every 9-bit grid index in both qh positions of every octet, every sign byte, every scale
    // nibble in both halves of each scale byte, signed FP16 d.
    std::vector<std::byte> blocks(512 * 2 * bytes);
    for (int grid = 0; grid < 512; ++grid) {
        for (int variant = 0; variant < 2; ++variant) {
            const int index = grid * 2 + variant;
            auto* block     = blocks.data() + index * bytes;
            for (int group = 0; group < 8; ++group) {
                unsigned high = 0;
                for (int slot = 0; slot < 8; ++slot) {
                    const int entry = (grid + 61 * slot + 167 * group + 7 * variant) & 511;
                    block[2 + 8 * group + slot] = std::byte(entry & 255);
                    high |= unsigned(entry >> 8) << slot;
                }
                block[66 + group] = std::byte(high);
                for (int octet = 0; octet < 4; ++octet) {
                    block[74 + 4 * group + octet] = std::byte((grid + 4 * group + octet + variant * 128) & 255);
                }
            }
            for (int pair = 0; pair < 4; ++pair) {
                block[106 + pair] = std::byte(((grid + 2 * pair) & 15) | (((grid / 16 + 2 * pair + 1) & 15) << 4));
            }
            const unsigned d = variant ? 0xBC00U | (grid & 1023) : 0x3555U;
            store_half(blocks, index * bytes, d);
        }
    }
    compare(QType::GGUF_IQ3_S, blocks);
    blocks.assign(65536 * std::size_t(bytes), std::byte{});
    for (auto& value : blocks) { value = std::byte(random() & 255); }
    for (unsigned bits = 0; bits < 65536; ++bits) { store_half(blocks, bits * bytes, bits); }
    compare(QType::GGUF_IQ3_S, blocks);
}

void q2_K_cases() {
    constexpr int bytes = 84;
    std::minstd_rand random(0x2B);
    // Every scale/min byte in every scale slot, with every 2-bit code at every value position.
    std::vector<std::byte> blocks(256 * 4 * bytes);
    for (int packed = 0; packed < 256; ++packed) {
        for (int code = 0; code < 4; ++code) {
            auto* block = blocks.data() + (packed * 4 + code) * bytes;
            for (int slot = 0; slot < 16; ++slot) {
                block[slot] = std::byte((packed + 17 * slot) & 255);
            }
            for (int value = 0; value < 64; ++value) {
                unsigned field = 0;
                for (int pair = 0; pair < 4; ++pair) {
                    field |= unsigned((code + value + pair) & 3) << (2 * pair);
                }
                block[16 + value] = std::byte(field);
            }
            store_half(blocks, (packed * 4 + code) * bytes + 80, 0x3555U + packed);
            store_half(blocks, (packed * 4 + code) * bytes + 82, code % 2 ? 0xB123U : 0x2ABCU);
        }
    }
    compare(QType::GGUF_Q2_K, blocks);
    // Every FP16 d and every FP16 dmin (zero, subnormal, normal, max, infinities, NaN).
    for (int field = 0; field < 2; ++field) {
        blocks.assign(65536 * std::size_t(bytes), std::byte{});
        for (auto& value : blocks) { value = std::byte(random() & 255); }
        for (unsigned bits = 0; bits < 65536; ++bits) {
            store_half(blocks, bits * bytes + 80 + 2 * field, bits);
        }
        compare(QType::GGUF_Q2_K, blocks);
    }
    // Extreme magnitudes: max FP16 d and dmin of both signs with scale and min 15, code 3.
    blocks.assign(4 * bytes, std::byte{0xFF});
    for (int index = 0; index < 4; ++index) {
        store_half(blocks, index * bytes + 80, index % 2 ? 0x7BFFU : 0xFBFFU);
        store_half(blocks, index * bytes + 82, index / 2 ? 0x7BFFU : 0xFBFFU);
    }
    compare(QType::GGUF_Q2_K, blocks);
}

void run() {
    q6_K_cases();
    iq3_s_cases();
    q2_K_cases();
    std::cout << "GGUF Q6_K/IQ3_S/Q2_K CPU decode vs independent ggml-quants.c oracle: PASS, blocks="
              << compared_blocks << '\n';
}

} // namespace cpu_oracle

std::vector<std::byte> make_blocks(QType format, int rows, int columns) {
    const auto block = gguf_block_shape(format);
    std::vector<std::byte> encoded(static_cast<std::size_t>(rows) * (columns / block.elements) *
                                   block.bytes);
    std::minstd_rand random(41 + static_cast<unsigned>(format));
    for (auto& value : encoded) { value = static_cast<std::byte>(random() & 255); }
    for (std::size_t offset = 0; offset < encoded.size(); offset += block.bytes) {
        const std::uint16_t scale = ((random() & 1) ? 0x2800 : 0xA800) | (random() & 1023);
        if (format == QType::GGUF_MXFP4) {
            encoded[offset] = std::byte{120};
        } else if (format == QType::GGUF_IQ1_M) {
            for (int word = 0; word < 4; ++word) {
                auto& high = encoded[offset + 49 + 2 * word];
                high       = (high & std::byte{15}) |
                             static_cast<std::byte>(((scale >> (4 * word)) & 15) << 4);
            }
        } else if (format == QType::GGUF_Q6_K) {
            std::memcpy(encoded.data() + offset + 208, &scale, 2);
        } else if (format == QType::GGUF_Q2_K) {
            const std::uint16_t minimum = 0x2400 | (random() & 1023);
            std::memcpy(encoded.data() + offset + 80, &scale, 2);
            std::memcpy(encoded.data() + offset + 82, &minimum, 2);
        } else {
            std::memcpy(encoded.data() + offset, &scale, 2);
            if (format == QType::GGUF_Q5_K) {
                const std::uint16_t minimum = 0x2400 | (random() & 1023);
                std::memcpy(encoded.data() + offset + 2, &minimum, 2);
            }
        }
    }
    return encoded;
}

void run_projection(QType format, int rows, int columns, int tokens, bool graph_replay) {
    const auto encoded = make_blocks(format, rows + 2, columns);
    const auto geometry =
        weight_geometry(format, QuantLayout::GgufBlocks,
                        std::array<std::uint64_t, 2>{static_cast<unsigned>(rows + 2),
                                                     static_cast<unsigned>(columns)});
    const auto row_bytes = encoded.size() / (rows + 2);
    std::vector<float> decoded(static_cast<std::size_t>(rows) * columns);
    ops::gguf::decode_blocks(format, std::span(encoded).subspan(row_bytes, rows * row_bytes),
                             decoded);
    auto device_weight = to_device(encoded);
    const WeightParent parent{geometry, static_cast<const std::byte*>(device_weight.p)};
    const WeightView view{{static_cast<unsigned>(rows), static_cast<unsigned>(columns)},
                          {{&parent, static_cast<unsigned>(columns),
                            static_cast<std::uint64_t>(rows + 1) * columns}}};
    auto weight = native_weight(view);
    std::vector<float> activation(static_cast<std::size_t>(columns) * tokens);
    fill_uniform(activation, 0xD541 + static_cast<unsigned>(format), -3.0F, 3.0F);
    round_to_bf16(activation);
    auto device_input = to_device_bf16(activation);
    DeviceBuffer device_output(static_cast<std::size_t>(rows) * tokens * 2);
    Tensor input(device_input.p, DType::BF16, {columns, tokens});
    Tensor output(device_output.p, DType::BF16, {rows, tokens});
    std::vector<double> expected(static_cast<std::size_t>(rows) * tokens);
    std::vector<double> limits(expected.size());
    for (int token = 0; token < tokens; ++token) {
        for (int row = 0; row < rows; ++row) {
            double sum       = 0.0;
            double magnitude = 0.0;
            for (int column = 0; column < columns; ++column) {
                const double product =
                    static_cast<double>(decoded[static_cast<std::size_t>(row) * columns + column]) *
                    activation[static_cast<std::size_t>(token) * columns + column];
                sum += product;
                magnitude += std::abs(product);
            }
            expected[static_cast<std::size_t>(token) * rows + row] = sum;
            limits[static_cast<std::size_t>(token) * rows + row] =
                std::ldexp(magnitude * columns, -24);
        }
    }
    for (const auto policy :
         {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8, ops::LinearPolicy::AllowA4}) {
        require(ops::linear_workspace_capacity_bytes(format, rows, columns, policy, 1, tokens) == 0,
                "GGUF linear unexpectedly requires workspace");
        WorkspaceArena workspace(256);
        ops::linear(input, weight, output, policy, workspace, nullptr);
        require(workspace.used() == 0 && workspace.peak_used() == 0,
                "GGUF linear consumed transient workspace");
        cuda_synchronize();
        constexpr ReductionCriterion criterion{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
        const auto actual = from_device_bf16(device_output, expected.size());
        const auto label  = std::string(artifact::format_name(format)) +
                            " N=" + std::to_string(rows) + " K=" + std::to_string(columns) +
                            " T=" + std::to_string(tokens);
        require(verify_reduction(label, actual, expected, criterion) == 0,
                "GGUF FP64 oracle failed");
    }
    DeviceBuffer device_logits(expected.size() * sizeof(float));
    Tensor logits(device_logits.p, DType::FP32, {rows, tokens});
    ops::projection_fp32(input, weight, logits, nullptr);
    cuda_synchronize();
    const auto baseline_logits = from_device<float>(device_logits, expected.size());
    for (std::size_t index = 0; index < expected.size(); ++index) {
        require(std::isfinite(baseline_logits[index]) &&
                    std::abs(baseline_logits[index] - expected[index]) <= limits[index],
                "GGUF FP32 projection exceeded FP64 dot-product error bound");
    }
    DeviceBuffer single_logits(static_cast<std::size_t>(rows) * sizeof(float));
    Tensor single_output(single_logits.p, DType::FP32, {rows, 1});
    for (const int token : {0, tokens / 2, tokens - 1}) {
        Tensor single_input(static_cast<std::uint16_t*>(device_input.p) +
                                static_cast<std::size_t>(token) * columns,
                            DType::BF16, {columns, 1});
        ops::projection_fp32(single_input, weight, single_output, nullptr);
        cuda_synchronize();
        const auto single = from_device<float>(single_logits, rows);
        require(std::memcmp(single.data(),
                            baseline_logits.data() + static_cast<std::size_t>(token) * rows,
                            rows * sizeof(float)) == 0,
                "GGUF FP32 logits depend on batch shape");
    }
    const std::vector<int> ids{0, rows - 1, rows / 2, 0};
    auto device_ids = to_device(ids);
    DeviceBuffer device_embeddings(static_cast<std::size_t>(columns) * ids.size() * 2);
    Tensor ids_tensor(device_ids.p, DType::I32, {static_cast<int>(ids.size())});
    Tensor embeddings(device_embeddings.p, DType::BF16, {columns, static_cast<int>(ids.size())});
    DeviceBuffer device_embeddings32(static_cast<std::size_t>(columns) * ids.size() * 4);
    Tensor embeddings32(device_embeddings32.p, DType::FP32,
                        {columns, static_cast<int>(ids.size())});
    std::vector<float> expected_embeddings32(static_cast<std::size_t>(columns) * ids.size());
    std::vector<std::uint16_t> expected_embeddings(static_cast<std::size_t>(columns) * ids.size());
    for (std::size_t token = 0; token < ids.size(); ++token) {
        for (int column = 0; column < columns; ++column) {
            expected_embeddings[token * columns + column] =
                f32_to_bf16(decoded[static_cast<std::size_t>(ids[token]) * columns + column]);
        }
    }
    ops::embedding(ids_tensor, weight, embeddings, nullptr);
    for (std::size_t token = 0; token < ids.size(); ++token) {
        std::copy_n(decoded.data() + static_cast<std::size_t>(ids[token]) * columns, columns,
                    expected_embeddings32.data() + token * columns);
    }
    ops::embedding(ids_tensor, weight, embeddings32, nullptr);
    cuda_synchronize();
    require(from_device<std::uint16_t>(device_embeddings, expected_embeddings.size()) ==
                expected_embeddings,
            "GGUF embedding differs from exact stored blocks rounded to BF16");
    const auto actual_embeddings32 =
        from_device<float>(device_embeddings32, expected_embeddings32.size());
    require(std::memcmp(actual_embeddings32.data(), expected_embeddings32.data(),
                        expected_embeddings32.size() * 4) == 0,
            "GGUF FP32 embedding differs from exact stored blocks");
    if (graph_replay) {
        cudaStream_t stream;
        cuda_check(cudaStreamCreate(&stream), "create graph stream");
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                   "begin capture");
        ops::linear(input, weight, output, stream);
        ops::projection_fp32(input, weight, logits, stream);
        ops::embedding(ids_tensor, weight, embeddings, stream);
        ops::embedding(ids_tensor, weight, embeddings32, stream);
        cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
        cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
                   "instantiate graph");
        for (int replay = 0; replay < 3; ++replay) {
            cuda_check(cudaGraphLaunch(executable, stream), "replay graph");
        }
        cuda_synchronize(stream);
        const auto actual = from_device_bf16(device_output, expected.size());
        constexpr ReductionCriterion criterion{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
        require(verify_reduction("GGUF graph replay", actual, expected, criterion) == 0,
                "GGUF graph FP64 oracle failed");
        require(from_device<float>(device_logits, expected.size()) == baseline_logits,
                "GGUF FP32 logits changed during graph replay");
        require(from_device<std::uint16_t>(device_embeddings, expected_embeddings.size()) ==
                    expected_embeddings,
                "GGUF embeddings changed during graph replay");
        const auto replay_embeddings32 =
            from_device<float>(device_embeddings32, expected_embeddings32.size());
        require(std::memcmp(replay_embeddings32.data(), expected_embeddings32.data(),
                            expected_embeddings32.size() * 4) == 0,
                "GGUF FP32 embeddings changed during graph replay");
        cuda_check(cudaGraphExecDestroy(executable), "destroy graph executable");
        cuda_check(cudaGraphDestroy(graph), "destroy graph");
        cuda_check(cudaStreamDestroy(stream), "destroy graph stream");
    }
    require(from_device<std::byte>(device_weight, encoded.size()) == encoded,
            "GGUF linear modified stored weights");
    require(from_device<int>(device_ids, ids.size()) == ids, "GGUF gather modified token ids");
    rejects([&] { ops::projection_fp32(input, weight, output, nullptr); });
    Tensor empty_ids;
    empty_ids.dtype = DType::I32;
    empty_ids.ne[0] = 0;
    Tensor empty_output;
    empty_output.ne[0] = columns;
    empty_output.ne[1] = 0;
    ops::embedding(empty_ids, weight, empty_output, nullptr);
    const auto original_activation = from_device<std::uint16_t>(device_input, activation.size());
    for (std::size_t index = 0; index < activation.size(); ++index) {
        require(original_activation[index] == f32_to_bf16(activation[index]),
                "GGUF linear modified input");
    }
    auto malformed   = weight;
    malformed.layout = QuantLayout::RowSplit;
    rejects([&] { ops::linear(input, malformed, output, nullptr); });
    malformed               = weight;
    malformed.payload_bytes = 0;
    rejects([&] { ops::linear(input, malformed, output, nullptr); });
    rejects([&] {
        (void)ops::linear_workspace_capacity_bytes(format, rows, columns - 1,
                                                   ops::LinearPolicy::A16Only, 1, tokens);
    });
}

void decode_file(int argc, char** argv) {
    require(argc == 4, "usage: test_gguf_linear [FORMAT INPUT OUTPUT]");
    const auto format = artifact::parse_format(argv[1]);
    const auto block  = gguf_block_shape(format);
    const auto bytes  = std::filesystem::file_size(argv[2]);
    require(block.bytes && bytes && bytes <= 64 * 1024 * 1024 && bytes % block.bytes == 0,
            "test input requires whole GGUF blocks within 64 MiB");
    std::vector<std::byte> encoded(bytes);
    std::ifstream source(argv[2], std::ios::binary);
    require(static_cast<bool>(source.read(reinterpret_cast<char*>(encoded.data()), bytes)),
            "cannot read encoded blocks");
    auto device_encoded = to_device(encoded);
    const auto values   = bytes / block.bytes * block.elements;
    DeviceBuffer device_decoded(values * sizeof(float));
    ops::gguf::decode_blocks_cuda(format, device_encoded.p, bytes,
                                  static_cast<float*>(device_decoded.p), values, nullptr);
    cuda_synchronize();
    const auto decoded = from_device<float>(device_decoded, values);
    std::ofstream destination(argv[3], std::ios::binary);
    require(static_cast<bool>(
                destination.write(reinterpret_cast<const char*>(decoded.data()), values * 4)),
            "cannot write decoded test values");
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--cpu-oracle") {
            cpu_oracle::run();
            return 0;
        }
        if (argc == 1) { cpu_oracle::run(); }
        if (cuda_unavailable()) { return 77; }
        const auto* selected = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        cuda_check(cudaSetDevice(selected ? std::stoi(selected) : 0), "select CUDA device");
        if (argc > 1) {
            decode_file(argc, argv);
            return 0;
        }
        constexpr std::array formats = {
            QType::GGUF_Q8_0,    QType::GGUF_Q5_K,  QType::GGUF_IQ2_XXS, QType::GGUF_IQ2_XS,
            QType::GGUF_IQ3_XXS, QType::GGUF_IQ1_S, QType::GGUF_IQ4_NL,  QType::GGUF_IQ2_S,
            QType::GGUF_IQ1_M,   QType::GGUF_MXFP4, QType::GGUF_Q6_K,   QType::GGUF_IQ3_S,
            QType::GGUF_Q2_K};
        for (const auto format : formats) {
            run_projection(format, 37, 256, 1, false);
            run_projection(format, 65, 768, 9, true);
            run_projection(format, 17, 5120, 33, false);
            run_projection(format, 2304, 5120, 1, false);
            run_projection(format, 5120, 2304, 1, false);
            run_projection(format, 257, 256, 257, false);
        }
        std::cout << "GGUF public Linear FP64 qualification: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

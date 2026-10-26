#include "artifact/formats.h"
#include "core/weight_view.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/projection_fp32.h"
#include "ops/linear/gguf/blocks_cpu.h"
#include "ops/linear/gguf/gguf_dispatch.h"
#include "ops/op_tester.h"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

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
            QType::GGUF_IQ1_M,   QType::GGUF_MXFP4};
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

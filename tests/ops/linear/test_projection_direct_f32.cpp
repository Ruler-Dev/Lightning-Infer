#include "core/decode_graph.h"
#include "core/weight_view.h"
#include "infernix/ops/projection_fp32.h"
#include "ops/op_tester.h"

#include <array>

using namespace infernix;
using namespace infernix::test;

namespace {

double worst_ratio = 0;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("native FP32 projection accepted an invalid operand");
}

void run_case(int rows, int columns, int tokens, DType dtype, bool graph, bool subnormal = false) {
    const int input_pitch = columns + 5, output_pitch = rows + 3;
    std::vector<float> host_weights(static_cast<std::size_t>(rows + 2) * columns);
    std::vector<float> activations(static_cast<std::size_t>(input_pitch) * tokens);
    fill_uniform(host_weights, 2331 + columns, -2, 2);
    fill_uniform(activations, 5331 + tokens, -4, 4);
    if (subnormal) {
        for (std::size_t index = 0; index < host_weights.size(); ++index) {
            host_weights[index] = std::numeric_limits<float>::denorm_min() *
                                  static_cast<float>(static_cast<int>(index % 9) - 4);
        }
        for (std::size_t index = 0; index < activations.size(); ++index) {
            activations[index] = 0.5F * static_cast<float>(static_cast<int>(index % 7) - 3);
        }
    }
    if (dtype == DType::BF16) { round_to_bf16(activations); }
    auto weights = to_device(host_weights);
    auto input   = dtype == DType::FP32 ? to_device(activations) : to_device_bf16(activations);
    const std::array<std::uint64_t, 2> parent_shape{static_cast<std::uint64_t>(rows + 2),
                                                    static_cast<std::uint64_t>(columns)};
    WeightParent parent{weight_geometry(QType::FP32, QuantLayout::Contiguous, parent_shape),
                        static_cast<const std::byte*>(weights.p)};
    WeightView view{{static_cast<std::uint64_t>(rows), static_cast<std::uint64_t>(columns)},
                    {{&parent, static_cast<std::uint64_t>(columns),
                      static_cast<std::uint64_t>(rows + 1) * columns}}};
    const auto native = native_weight(view);
    GuardedDeviceBuffer output(static_cast<std::size_t>(output_pitch) * tokens * 4);
    output.fill(0xa5);
    Tensor activations_tensor(input.p, dtype, {columns, tokens});
    activations_tensor.nb[1] = std::int64_t(input_pitch) * dtype_size(dtype);
    Tensor output_tensor(output.data(), DType::FP32, {rows, tokens});
    output_tensor.nb[1] = std::int64_t(output_pitch) * 4;
    const auto launch   = [&](cudaStream_t stream) {
        ops::projection_fp32(activations_tensor, native, output_tensor, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    std::vector<float> actual(static_cast<std::size_t>(output_pitch) * tokens);
    output.copy_to_host(actual.data(), actual.size() * 4);
    for (int token = 0; token < tokens; ++token) {
        for (int row = 0; row < rows; ++row) {
            double reference = 0, magnitude = 0;
            for (int column = 0; column < columns; ++column) {
                const double product =
                    double(host_weights[static_cast<std::size_t>(row + 1) * columns + column]) *
                    activations[static_cast<std::size_t>(token) * input_pitch + column];
                reference += product;
                magnitude += std::abs(product);
            }
            const double bound =
                std::ldexp(magnitude * columns, -24) + std::ldexp(double(columns) + 1, -150);
            const double difference =
                std::abs(actual[static_cast<std::size_t>(token) * output_pitch + row] - reference);
            const double ratio = bound == 0 ? (difference == 0 ? 0 : INFINITY) : difference / bound;
            worst_ratio        = std::max(worst_ratio, ratio);
            require(ratio <= 1, "native FP32 projection differs from FP64 dot-product bound");
        }
        for (int row = rows; row < output_pitch; ++row) {
            std::uint32_t bits;
            std::memcpy(&bits, &actual[static_cast<std::size_t>(token) * output_pitch + row], 4);
            require(bits == 0xa5a5a5a5U, "native FP32 projection overwrote output pitch padding");
        }
    }
    if (graph) {
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                   "create graph stream");
        {
            DecodeGraphDefinition definition;
            DecodeGraphExecutable executable;
            definition.capture(stream, [&] { launch(stream); });
            executable.instantiate(definition);
            for (int repeat = 0; repeat < 3; ++repeat) { executable.launch(stream); }
            cuda_synchronize(stream);
            std::vector<float> replayed(actual.size());
            output.copy_to_host(replayed.data(), replayed.size() * 4);
            require(std::memcmp(replayed.data(), actual.data(), actual.size() * 4) == 0,
                    "native FP32 projection graph changed output");
        }
        cuda_check(cudaStreamDestroy(stream), "destroy graph stream");
    }
    GuardedDeviceBuffer single(rows * 4);
    Tensor single_out(single.data(), DType::FP32, {rows, 1});
    for (int token : {0, tokens / 2, tokens - 1}) {
        auto column = activations_tensor.slice(1, token, 1);
        ops::projection_fp32(column, native, single_out, nullptr);
        cuda_synchronize();
        std::vector<float> result(rows);
        single.copy_to_host(result.data(), rows * 4);
        require(std::memcmp(result.data(),
                            actual.data() + static_cast<std::size_t>(token) * output_pitch,
                            rows * 4) == 0,
                "native FP32 projection depends on batch extent");
    }
    require(output.verify_guards("native FP32 projection") == 0 &&
                single.verify_guards("native FP32 projection single") == 0,
            "native FP32 projection damaged output guards");
    require(from_device<float>(weights, host_weights.size()) == host_weights,
            "native FP32 projection modified weights");
    if (dtype == DType::FP32) {
        require(from_device<float>(input, activations.size()) == activations,
                "native FP32 projection modified input");
    } else {
        const auto input_after = from_device_bf16(input, activations.size());
        for (std::size_t index = 0; index < activations.size(); ++index) {
            require(input_after[index] == activations[index],
                    "native FP32 projection modified input");
        }
    }
    auto bad          = native;
    bad.payload_bytes = columns * 4;
    rejects([&] { ops::projection_fp32(activations_tensor, bad, output_tensor, nullptr); });
    bad        = native;
    bad.layout = QuantLayout::GgufBlocks;
    rejects([&] { ops::projection_fp32(activations_tensor, bad, output_tensor, nullptr); });
    auto bad_out  = output_tensor;
    bad_out.dtype = DType::BF16;
    rejects([&] { ops::projection_fp32(activations_tensor, native, bad_out, nullptr); });
    auto bad_input  = activations_tensor;
    bad_input.nb[1] = 1;
    rejects([&] { ops::projection_fp32(bad_input, native, output_tensor, nullptr); });
    std::printf("native FP32 projection N=%d K=%d T=%d input=%s: PASS\n", rows, columns, tokens,
                dtype == DType::FP32 ? "FP32" : "BF16");
}

}

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        const auto* selected = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        cuda_check(cudaSetDevice(selected ? std::stoi(selected) : 0), "select CUDA device");
        for (auto dtype : {DType::FP32, DType::BF16}) {
            run_case(24, 20480, 1, dtype, false);
            run_case(24, 20480, 9, dtype, true);
            run_case(384, 5120, 1, dtype, false);
            run_case(384, 5120, 9, dtype, true);
            run_case(37, 6144, 17, dtype, true);
            run_case(17, 33, 257, dtype, false);
            run_case(257, 1, 257, dtype, false);
            run_case(1, 1, 65537, dtype, true);
            run_case(37, 1, 9, dtype, true, true);
        }
        std::printf("native FP32 projection FP64 qualification: PASS; worst criterion ratio=%.9g\n",
                    worst_ratio);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

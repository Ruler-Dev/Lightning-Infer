#include "core/decode_graph.h"
#include "infernix/ops/normalized_key_gate.h"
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
    throw std::runtime_error("normalized key gate accepted malformed input");
}

void qualify(int streams, int hidden, int tokens, bool pitched, int mode, bool graph) {
    const int residual_width = streams * hidden, key_width = (streams + 1) * hidden;
    const int residual_pitch = residual_width + (pitched ? 7 : 0);
    const int key_pitch      = key_width + (pitched ? 11 : 0);
    std::vector<float> residual(static_cast<std::size_t>(residual_pitch) * tokens, -931.0F);
    std::vector<float> keys(static_cast<std::size_t>(key_pitch) * tokens, 1337.0F);
    std::vector<float> weight(residual_width);
    fill_uniform(residual, 71 + tokens, -8, 8);
    fill_uniform(keys, 123 + hidden, -6, 6);
    fill_uniform(weight, 451 + streams, -2, 2);
    for (int token = 0; token < tokens; ++token) {
        for (int feature = 0; feature < residual_width; ++feature) {
            auto& value = residual[static_cast<std::size_t>(token) * residual_pitch + feature];
            auto& key   = keys[static_cast<std::size_t>(token) * key_pitch + feature];
            if (mode == 1) { value = 0; }
            if (mode == 2) { key = 0; }
            if (mode >= 3) {
                value           = 1;
                key             = 1;
                weight[feature] = mode == 4 ? (token % 2 ? 1e20F : -1e20F)
                                            : (feature % hidden % 2 ? -1.0F : 1.0F);
            }
        }
        if (mode == 5) {
            for (int branch = 0; branch < streams; ++branch) {
                const int last = (branch + 1) * hidden - 1;
                weight[last] += std::ldexp(1.0F, -20);
            }
        }
    }
    auto device_keys = to_device(keys), device_weight = to_device(weight);
    auto device_initial = to_device(residual);
    GuardedDeviceBuffer device_residual(residual.size() * 4);
    device_residual.copy_from_host(residual.data(), residual.size() * 4);
    Tensor key_tensor(device_keys.p, DType::FP32, {key_width, tokens});
    key_tensor.nb[1] = std::int64_t(key_pitch) * 4;
    Tensor weight_tensor(device_weight.p, DType::FP32, {residual_width});
    Tensor output(device_residual.data(), DType::FP32, {residual_width, tokens});
    output.nb[1]      = std::int64_t(residual_pitch) * 4;
    const auto launch = [&](cudaStream_t stream) {
        ops::normalized_key_gate(key_tensor, weight_tensor, streams, 1e-20F, output, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    std::vector<float> actual(residual.size());
    device_residual.copy_to_host(actual.data(), actual.size() * 4);
    for (int token = 0; token < tokens; ++token) {
        for (int branch = 0; branch < streams; ++branch) {
            double dot = 0, residual_squares = 0, key_squares = 0;
            for (int feature = 0; feature < hidden; ++feature) {
                const auto position = branch * hidden + feature;
                const double old =
                    residual[static_cast<std::size_t>(token) * residual_pitch + position];
                const double key = bf16_to_f32(
                    f32_to_bf16(keys[static_cast<std::size_t>(token) * key_pitch + position]));
                dot += old * weight[position] * key;
                residual_squares += old * old;
                key_squares += key * key;
            }
            const double normalized = dot / std::sqrt(residual_squares / hidden + double(1e-20F)) /
                                      std::sqrt(key_squares / hidden + double(1e-20F)) /
                                      std::sqrt(double(hidden));
            const double gate =
                1.0 / (1.0 + std::exp(-std::copysign(
                                 std::sqrt(std::max(std::abs(normalized), 1e-6)), normalized)));
            for (int feature = 0; feature < hidden; ++feature) {
                const auto index =
                    static_cast<std::size_t>(token) * residual_pitch + branch * hidden + feature;
                const double value =
                    bf16_to_f32(f32_to_bf16(keys[static_cast<std::size_t>(token) * key_pitch +
                                                 streams * hidden + feature]));
                const double reference = double(residual[index]) + gate * value;
                const double limit     = 3 * std::ldexp(1.0, -24) *
                                         (1 + std::abs(double(residual[index])) + std::abs(value));
                const double ratio     = std::abs(actual[index] - reference) / limit;
                worst_ratio            = std::max(worst_ratio, ratio);
                if (!(ratio <= 1)) {
                    std::fprintf(stderr,
                                 "gate S=%d H=%d T=%d mode=%d token=%d stream=%d feature=%d "
                                 "got=%.12g ref=%.12g ratio=%.12g\n",
                                 streams, hidden, tokens, mode, token, branch, feature,
                                 actual[index], reference, ratio);
                    throw std::runtime_error(
                        "normalized key gate differs from independent FP64 formula");
                }
            }
        }
        for (int feature = residual_width; feature < residual_pitch; ++feature) {
            const auto index = static_cast<std::size_t>(token) * residual_pitch + feature;
            require(std::memcmp(&actual[index], &residual[index], 4) == 0,
                    "normalized key gate overwrote pitched padding");
        }
    }
    device_residual.copy_from_host(residual.data(), residual.size() * 4);
    for (int token : std::array<int, 3>{0, tokens / 2, tokens - 1}) {
        auto key_column    = key_tensor.slice(1, token, 1);
        auto output_column = output.slice(1, token, 1);
        device_residual.copy_from_host(residual.data(), residual.size() * 4);
        ops::normalized_key_gate(key_column, weight_tensor, streams, 1e-20F, output_column,
                                 nullptr);
        cuda_synchronize();
        std::vector<float> column(residual_pitch);
        device_residual.copy_to_host(column.data(), column.size() * 4,
                                     static_cast<std::size_t>(token) * residual_pitch * 4);
        require(std::memcmp(column.data(),
                            actual.data() + static_cast<std::size_t>(token) * residual_pitch,
                            column.size() * 4) == 0,
                "normalized key gate batch/column mismatch");
    }
    if (graph) {
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                   "create graph stream");
        try {
            DecodeGraphDefinition definition;
            DecodeGraphExecutable executable;
            definition.capture(stream, [&] {
                cuda_check(cudaMemcpyAsync(output.data, device_initial.p, residual.size() * 4,
                                           cudaMemcpyDeviceToDevice, stream),
                           "graph reset residual");
                launch(stream);
            });
            executable.instantiate(definition);
            for (int repeat = 0; repeat < 3; ++repeat) { executable.launch(stream); }
            cuda_synchronize(stream);
        } catch (...) {
            (void)cudaStreamDestroy(stream);
            throw;
        }
        cuda_check(cudaStreamDestroy(stream), "destroy graph stream");
        std::vector<float> replay(actual.size());
        device_residual.copy_to_host(replay.data(), replay.size() * 4);
        require(replay == actual, "normalized key gate graph changed output");
    }
    require(from_device<float>(device_keys, keys.size()) == keys &&
                from_device<float>(device_weight, weight.size()) == weight,
            "normalized key gate changed a read-only operand");
    require(device_residual.verify_guards("normalized key gate") == 0,
            "normalized key gate corrupted guards");
    for (float invalid : {0.0F, -1.0F, std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
        rejects([&] {
            ops::normalized_key_gate(key_tensor, weight_tensor, streams, invalid, output, nullptr);
        });
    }
    rejects(
        [&] { ops::normalized_key_gate(key_tensor, weight_tensor, 0, 1e-20F, output, nullptr); });
    rejects(
        [&] { ops::normalized_key_gate(key_tensor, weight_tensor, 5, 1e-20F, output, nullptr); });
    auto malformed  = key_tensor;
    malformed.nb[0] = 8;
    rejects([&] {
        ops::normalized_key_gate(malformed, weight_tensor, streams, 1e-20F, output, nullptr);
    });
    malformed = weight_tensor;
    malformed.ne[0] -= 1;
    rejects(
        [&] { ops::normalized_key_gate(key_tensor, malformed, streams, 1e-20F, output, nullptr); });
    malformed       = output;
    malformed.dtype = DType::BF16;
    rejects([&] {
        ops::normalized_key_gate(key_tensor, weight_tensor, streams, 1e-20F, malformed, nullptr);
    });
    malformed       = output;
    malformed.nb[1] = std::numeric_limits<std::int64_t>::max() - 3;
    rejects([&] {
        ops::normalized_key_gate(key_tensor, weight_tensor, streams, 1e-20F, malformed, nullptr);
    });
    std::printf("normalized key gate S=%d H=%d T=%d pitched=%d mode=%d graph=%d: PASS\n", streams,
                hidden, tokens, pitched, mode, graph);
}

}

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        const auto* selected = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        cuda_check(cudaSetDevice(selected ? std::stoi(selected) : 0), "select CUDA device");
        for (int streams : {1, 2, 3, 4}) {
            qualify(streams, 1, 1, true, 0, true);
            qualify(streams, 33, 17, true, 0, true);
            qualify(streams, 5120, 1, false, 0, false);
            qualify(streams, 5120, 9, true, 0, true);
        }
        qualify(4, 5120, 257, false, 0, false);
        qualify(4, 1, 65537, true, 0, true);
        for (int mode : {1, 2, 3, 4, 5}) { qualify(4, 128, 9, true, mode, true); }
        std::printf("Normalized key gate FP64 qualification: PASS; worst criterion ratio=%.9g\n",
                    worst_ratio);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

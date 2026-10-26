#include "core/decode_graph.h"
#include "infernix/ops/moe_gates.h"
#include "ops/op_tester.h"

#include <array>
#include <numeric>

using namespace infernix;
using namespace infernix::test;

namespace {

double worst_router_ratio = 0;
double worst_swiglu_ratio = 0;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("MoE gates accepted malformed input");
}

template <class Callback>
void replay(Callback callback) {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create graph stream");
    try {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        definition.capture(stream, [&] { callback(stream); });
        executable.instantiate(definition);
        for (int repeat = 0; repeat < 3; ++repeat) { executable.launch(stream); }
        cuda_synchronize(stream);
    } catch (...) {
        (void)cudaStreamDestroy(stream);
        throw;
    }
    cuda_check(cudaStreamDestroy(stream), "destroy graph stream");
}

double score(double logit) {
    return std::sqrt(std::max(logit, 0.0) + std::log1p(std::exp(-std::abs(logit))));
}

void routing(int experts, int tokens, int selected, float scale, bool tied, bool graph) {
    std::vector<float> logits(static_cast<std::size_t>(experts) * tokens), bias(experts);
    fill_uniform(logits, 231 + tokens, -80, 80);
    fill_uniform(bias, 771 + experts, -2, 2);
    if (tied) {
        std::fill(logits.begin(), logits.end(), -2.0F);
        for (int expert = 0; expert < experts; ++expert) { bias[expert] = float(expert % 3); }
    }
    if (tokens > 1 && !tied) {
        std::fill_n(logits.begin(), experts, -1000.0F);
        std::fill_n(logits.begin() + experts, experts, 1000.0F);
    }
    auto device_logits = to_device(logits), device_bias = to_device(bias);
    const auto count = static_cast<std::size_t>(tokens) * selected;
    GuardedDeviceBuffer device_ids(count * sizeof(std::int32_t));
    GuardedDeviceBuffer device_weights(count * sizeof(float));
    Tensor input(device_logits.p, DType::FP32, {experts, tokens});
    Tensor offset(device_bias.p, DType::FP32, {experts});
    Tensor ids(device_ids.data(), DType::I32, {selected, tokens});
    Tensor weights(device_weights.data(), DType::FP32, {selected, tokens});
    const auto launch = [&](cudaStream_t stream) {
        ops::sqrt_softplus_topk(input, offset, selected, scale, ids, weights, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    std::vector<std::int32_t> actual_ids(count);
    std::vector<float> actual_weights(count);
    device_ids.copy_to_host(actual_ids.data(), count * 4);
    device_weights.copy_to_host(actual_weights.data(), count * 4);
    std::vector<int> order(experts);
    std::vector<double> scores(experts);
    for (int token = 0; token < tokens; ++token) {
        std::iota(order.begin(), order.end(), 0);
        for (int expert = 0; expert < experts; ++expert) {
            scores[expert] = score(logits[static_cast<std::size_t>(token) * experts + expert]);
        }
        std::stable_sort(order.begin(), order.end(), [&](int left, int right) {
            return scores[left] + bias[left] > scores[right] + bias[right];
        });
        double sum = 1e-20;
        for (int rank = 0; rank < selected; ++rank) { sum += scores[order[rank]]; }
        for (int rank = 0; rank < selected; ++rank) {
            const auto index = static_cast<std::size_t>(token) * selected + rank;
            require(actual_ids[index] == order[rank], "router expert ID differs from FP64 oracle");
            const double reference = scale * scores[order[rank]] / sum;
            const double ratio =
                std::abs(actual_weights[index] - reference) / (2e-6 * (1 + std::abs(reference)));
            worst_router_ratio = std::max(worst_router_ratio, ratio);
            require(ratio <= 1, "router weight differs from FP64 oracle");
        }
    }
    if (graph) {
        device_ids.fill(0xa5);
        device_weights.fill(0xa5);
        replay(launch);
        std::vector<std::int32_t> replay_ids(count);
        std::vector<float> replay_weights(count);
        device_ids.copy_to_host(replay_ids.data(), count * 4);
        device_weights.copy_to_host(replay_weights.data(), count * 4);
        require(replay_ids == actual_ids && replay_weights == actual_weights,
                "router graph changed output");
    }
    if (tokens > 1) {
        GuardedDeviceBuffer single_ids(selected * 4), single_weights(selected * 4);
        Tensor ids_one(single_ids.data(), DType::I32, {selected, 1});
        Tensor weights_one(single_weights.data(), DType::FP32, {selected, 1});
        for (int token : {0, tokens / 2, tokens - 1}) {
            auto column = input.slice(1, token, 1);
            ops::sqrt_softplus_topk(column, offset, selected, scale, ids_one, weights_one, nullptr);
            cuda_synchronize();
            std::vector<std::int32_t> one_ids(selected);
            std::vector<float> one_weights(selected);
            single_ids.copy_to_host(one_ids.data(), selected * 4);
            single_weights.copy_to_host(one_weights.data(), selected * 4);
            require(
                std::memcmp(one_ids.data(),
                            actual_ids.data() + static_cast<std::size_t>(token) * selected,
                            selected * 4) == 0 &&
                    std::memcmp(one_weights.data(),
                                actual_weights.data() + static_cast<std::size_t>(token) * selected,
                                selected * 4) == 0,
                "router depends on batch extent");
        }
    }
    require(from_device<float>(device_logits, logits.size()) == logits &&
                from_device<float>(device_bias, bias.size()) == bias,
            "router modified inputs");
    require(device_ids.verify_guards("router ids") == 0 &&
                device_weights.verify_guards("router weights") == 0,
            "router wrote outside output");
    rejects([&] { ops::sqrt_softplus_topk(input, offset, 0, scale, ids, weights, nullptr); });
    rejects([&] { ops::sqrt_softplus_topk(input, offset, selected, -1, ids, weights, nullptr); });
    auto malformed  = input;
    malformed.nb[0] = 8;
    rejects([&] {
        ops::sqrt_softplus_topk(malformed, offset, selected, scale, ids, weights, nullptr);
    });
    malformed       = ids;
    malformed.dtype = DType::FP32;
    rejects([&] {
        ops::sqrt_softplus_topk(input, offset, selected, scale, malformed, weights, nullptr);
    });
    std::printf("router E=%d T=%d K=%d scale=%g ties=%d: PASS\n", experts, tokens, selected, scale,
                tied);
}

void swiglu(int width, int rows, int group, bool scaled, bool pitched, bool graph) {
    const int input_pitch  = 2 * width + (pitched ? 13 : 0);
    const int output_pitch = width + (pitched ? 7 : 0);
    std::vector<float> host(static_cast<std::size_t>(input_pitch) * rows);
    fill_uniform(host, 947 + rows, -32, 32);
    constexpr std::array edge = {-1000.F,     -87.5F, -10.03125F, -10.F, -0.0F,     0.F,
                                 0.00390625F, 1.F,    9.96875F,   10.F,  10.03125F, 1000.F};
    for (int index = 0; index < std::min<int>(2 * width, edge.size()); ++index) {
        host[index] = edge[index];
    }
    const int groups = 1 + (rows - 1) / group;
    std::vector<float> factors(groups);
    constexpr std::array scales = {1.0F, -0.5F, 0.F, 0.125F, 2.0F};
    for (int index = 0; index < groups; ++index) { factors[index] = scales[index % scales.size()]; }
    auto device_input = to_device(host), device_scales = to_device(factors);
    GuardedDeviceBuffer device_output(static_cast<std::size_t>(output_pitch) * rows * 2);
    device_output.fill(0xa5);
    Tensor input(device_input.p, DType::FP32, {2 * width, rows});
    input.nb[1] = std::int64_t(input_pitch) * 4;
    Tensor out(device_output.data(), DType::BF16, {width, rows});
    out.nb[1] = std::int64_t(output_pitch) * 2;
    Tensor scale(device_scales.p, DType::FP32, {groups});
    const auto launch = [&](cudaStream_t stream) {
        ops::clamped_swiglu(input, 10, scaled ? &scale : nullptr, group, out, stream);
    };
    launch(nullptr);
    cuda_synchronize();
    std::vector<std::uint16_t> actual(static_cast<std::size_t>(output_pitch) * rows);
    device_output.copy_to_host(actual.data(), actual.size() * 2);
    for (int row = 0; row < rows; ++row) {
        const float factor = scaled ? factors[row / group] : 1;
        for (int feature = 0; feature < output_pitch; ++feature) {
            const auto index = static_cast<std::size_t>(row) * output_pitch + feature;
            if (feature >= width) {
                require(actual[index] == 0xa5a5, "SwiGLU wrote outside pitched columns");
                continue;
            }
            const auto input_index = static_cast<std::size_t>(row) * input_pitch + feature;
            const double gate =
                std::min<double>(bf16_to_f32(f32_to_bf16(host[input_index] * factor)), 10);
            const double up = std::clamp<double>(
                bf16_to_f32(f32_to_bf16(host[input_index + width] * factor)), -10, 10);
            const double reference = gate / (1 + std::exp(-gate)) * up;
            const double ratio     = std::abs(bf16_to_f32(actual[index]) - reference) /
                                     (1e-6 + std::abs(reference) / 256);
            worst_swiglu_ratio     = std::max(worst_swiglu_ratio, ratio);
            require(ratio <= 1, "clamped SwiGLU differs from FP64 oracle");
        }
    }
    if (graph) {
        device_output.fill(0xa5);
        replay(launch);
        std::vector<std::uint16_t> replayed(actual.size());
        device_output.copy_to_host(replayed.data(), replayed.size() * 2);
        require(std::memcmp(replayed.data(), actual.data(), actual.size() * 2) == 0,
                "SwiGLU graph changed output");
    }
    if (rows > 1) {
        GuardedDeviceBuffer single(width * 2);
        Tensor single_out(single.data(), DType::BF16, {width, 1});
        for (int row : {0, rows / 2, rows - 1}) {
            auto column    = input.slice(1, row, 1);
            auto scale_one = scale.slice(0, row / group, 1);
            ops::clamped_swiglu(column, 10, scaled ? &scale_one : nullptr, 1, single_out, nullptr);
            cuda_synchronize();
            std::vector<std::uint16_t> single_values(width);
            single.copy_to_host(single_values.data(), width * 2);
            require(std::memcmp(single_values.data(),
                                actual.data() + static_cast<std::size_t>(row) * output_pitch,
                                width * 2) == 0,
                    "SwiGLU depends on batch extent");
        }
    }
    require(from_device<float>(device_input, host.size()) == host &&
                from_device<float>(device_scales, factors.size()) == factors,
            "SwiGLU modified inputs");
    require(device_output.verify_guards("SwiGLU") == 0, "SwiGLU wrote outside output");
    rejects([&] { ops::clamped_swiglu(input, 0, nullptr, group, out, nullptr); });
    rejects([&] { ops::clamped_swiglu(input, 10, &scale, 0, out, nullptr); });
    auto malformed  = out;
    malformed.nb[1] = 1;
    rejects([&] { ops::clamped_swiglu(input, 10, nullptr, group, malformed, nullptr); });
    malformed = scale;
    ++malformed.ne[0];
    rejects([&] { ops::clamped_swiglu(input, 10, &malformed, group, out, nullptr); });
    std::printf("clamped SwiGLU W=%d R=%d group=%d scaled=%d pitched=%d: PASS\n", width, rows,
                group, scaled, pitched);
}

}

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        const auto* selected = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        cuda_check(cudaSetDevice(selected ? std::stoi(selected) : 0), "select CUDA device");
        routing(384, 1, 6, 1.5F, false, false);
        routing(384, 9, 6, 1.5F, false, true);
        routing(384, 257, 6, 1.5F, false, false);
        routing(128, 9, 6, 1.5F, false, true);
        routing(512, 17, 8, 1.5F, false, true);
        routing(33, 33, 8, 0, false, false);
        routing(31, 5, 7, 1.5F, true, true);
        routing(384, 3, 6, 1.5F, true, false);
        routing(1, 65537, 1, 1.5F, false, false);
        for (int width : {1, 31, 33, 2304}) {
            for (bool scaled : {false, true}) {
                swiglu(width, 1, 1, scaled, false, false);
                swiglu(width, 54, 6, scaled, true, true);
                swiglu(width, 257, 7, scaled, false, false);
            }
        }
        swiglu(1, 65537, 6, true, true, true);
        swiglu(2304, 8193, 6, true, true, false);
        std::printf(
            "MoE gates FP64 qualification: PASS; worst criterion ratios routing=%.9g SwiGLU=%.9g\n",
            worst_router_ratio, worst_swiglu_ratio);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

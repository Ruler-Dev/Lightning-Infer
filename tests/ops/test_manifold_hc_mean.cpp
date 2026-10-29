#include "core/decode_graph.h"
#include "core/device.h"
#include "infernix/ops/manifold_hyper_connection.h"
#include "ops/op_tester.h"

#include <array>
#include <bit>
#include <cstdlib>

using namespace infernix;
using namespace infernix::test;

namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Callback>
void rejects(const char* label, Callback callback) {
    try {
        callback();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error(std::string("manifold HC mean accepted ") + label);
}

void exact_words(const std::vector<float>& actual, const std::vector<float>& expected,
                 const char* label) {
    require(actual.size() == expected.size(), "mean comparison extent");
    for (std::size_t index = 0; index < actual.size(); ++index) {
        if (std::bit_cast<std::uint32_t>(actual[index]) !=
            std::bit_cast<std::uint32_t>(expected[index])) {
            throw std::runtime_error(std::string(label) + " word mismatch at " +
                                     std::to_string(index));
        }
    }
}

float reference_mean(const std::vector<float>& source, std::size_t column, int feature,
                      int hidden, int streams) {
    volatile float rounded_sum = 0.0F;
    for (int stream_index = 0; stream_index < streams; ++stream_index) {
        const auto offset = column + static_cast<std::size_t>(stream_index) * hidden + feature;
        rounded_sum = static_cast<float>(static_cast<double>(rounded_sum) + source[offset]);
    }
    volatile float inverse_streams = static_cast<float>(1.0 / static_cast<double>(streams));
    volatile float result = static_cast<float>(static_cast<double>(rounded_sum) * inverse_streams);
    return result;
}

void run_case(int streams, int hidden, int tokens, bool pitched, bool graph, cudaStream_t stream) {
    constexpr std::uint32_t sentinel = 0x4f123456U;
    const int width = streams * hidden;
    const int input_pitch = width + (pitched ? 7 : 0);
    const int output_pitch = pitched ? 3 * hidden : hidden;
    const std::array<std::array<std::uint32_t, 4>, 16> special = {{
        {0x80000000U, 0x80000000U, 0x80000000U, 0x80000000U},
        {0U, 0U, 0U, 0U},
        {0x80000000U, 0U, 0x80000000U, 0U},
        {1U, 1U, 1U, 1U},
        {0x80000001U, 0U, 0U, 0U},
        {0x007fffffU, 0x007fffffU, 0x007fffffU, 0x007fffffU},
        {0x00800000U, 0x00800000U, 0x00800000U, 0x00800000U},
        {0x4b800000U, 0x3f800000U, 0xcb800000U, 0x40400000U},
        {0x3f800000U, 0x33800000U, 0xb3800000U, 0U},
        {0x3f800000U, 0xbf800000U, 1U, 0x80000001U},
        {0x00800000U, 0x80800000U, 1U, 0x80000001U},
        {0x3f000001U, 0U, 0U, 0U},
        {0x7f7fffffU, 0xff7fffffU, 0x3f800000U, 0U},
        {0x3eaaaaabU, 0x3eaaaaabU, 0x3eaaaaabU, 0x3eaaaaabU},
        {0x00800001U, 0x80800000U, 0U, 0U},
        {3U, 0x80000001U, 1U, 0x80000003U},
    }};
    std::vector<float> source(static_cast<std::size_t>(input_pitch) * tokens,
                               std::bit_cast<float>(sentinel));
    const std::vector<float> initial_output(static_cast<std::size_t>(output_pitch) * tokens,
                                            std::bit_cast<float>(sentinel));
    std::mt19937 generator(8301 + streams * 17 + hidden + tokens);
    std::uniform_real_distribution<float> distribution(-1000.0F, 1000.0F);
    for (int token = 0; token < tokens; ++token) {
        for (int stream_index = 0; stream_index < streams; ++stream_index) {
            for (int feature = 0; feature < hidden; ++feature) {
                const auto offset = static_cast<std::size_t>(token) * input_pitch +
                                    static_cast<std::size_t>(stream_index) * hidden + feature;
                source[offset] = feature < static_cast<int>(special.size())
                                     ? std::bit_cast<float>(special[feature][stream_index])
                                     : distribution(generator);
            }
        }
    }
    GuardedDeviceBuffer input(source.size() * sizeof(float));
    GuardedDeviceBuffer output(initial_output.size() * sizeof(float));
    Tensor residual(input.data(), DType::FP32, {width, tokens});
    Tensor out(output.data(), DType::FP32, {hidden, tokens});
    residual.nb[1] = static_cast<std::int64_t>(input_pitch) * sizeof(float);
    out.nb[1] = static_cast<std::int64_t>(output_pitch) * sizeof(float);
    const auto upload = [&] {
        input.copy_from_host(source.data(), source.size() * sizeof(float));
        output.copy_from_host(initial_output.data(), initial_output.size() * sizeof(float));
    };
    const auto verify = [&] {
        auto expected = initial_output;
        for (int token = 0; token < tokens; ++token) {
            for (int feature = 0; feature < hidden; ++feature) {
                expected[static_cast<std::size_t>(token) * output_pitch + feature] =
                    reference_mean(source, static_cast<std::size_t>(token) * input_pitch,
                                   feature, hidden, streams);
            }
        }
        std::vector<float> actual(expected.size()), unchanged(source.size());
        output.copy_to_host(actual.data(), actual.size() * sizeof(float));
        input.copy_to_host(unchanged.data(), unchanged.size() * sizeof(float));
        exact_words(actual, expected, "mean output/padding");
        exact_words(unchanged, source, "mean read-only input/padding");
        require(input.verify_guards("mean input") == 0 &&
                    output.verify_guards("mean output") == 0,
                "mean storage guard changed");
    };
    const auto launch = [&] { ops::manifold_hc_mean(residual, streams, out, stream); };
    upload();
    launch();
    cuda_synchronize(stream);
    verify();
    if (graph) {
        DecodeGraphDefinition definition;
        definition.capture(stream, launch);
        DecodeGraphExecutable executable;
        executable.instantiate(definition);
        for (int replay = 0; replay < 2; ++replay) {
            for (int token = 0; token < tokens; ++token) {
                for (int feature = 0; feature < width; ++feature) {
                    auto& value = source[static_cast<std::size_t>(token) * input_pitch + feature];
                    value = std::bit_cast<float>(std::bit_cast<std::uint32_t>(value) ^ 0x80000000U);
                }
            }
            upload();
            executable.launch(stream);
            cuda_synchronize(stream);
            verify();
        }
    }
    std::printf("manifold HC mean S=%d H=%d T=%d pitched=%d graph=%d: PASS\n",
                streams, hidden, tokens, pitched, graph);
}

void invalid_views(cudaStream_t stream) {
    GuardedDeviceBuffer input(1024), output(256);
    input.fill();
    output.fill();
    Tensor residual(input.data(), DType::FP32, {16, 3});
    Tensor out(output.data(), DType::FP32, {8, 3});
    for (const auto streams : {0, -1, 5, std::numeric_limits<int>::max()}) {
        rejects("stream count", [&] { ops::manifold_hc_mean(residual, streams, out, stream); });
    }
    for (const bool source_operand : {false, true}) {
        const auto check = [&](const char* label, auto change) {
            auto source = residual;
            auto target = out;
            change(source_operand ? source : target);
            rejects(label, [&] { ops::manifold_hc_mean(source, 2, target, stream); });
        };
        check("null storage", [](Tensor& value) { value.data = nullptr; });
        check("non-FP32 dtype", [](Tensor& value) { value.dtype = DType::BF16; });
        check("zero width", [](Tensor& value) { value.ne[0] = 0; });
        check("negative width", [](Tensor& value) { value.ne[0] = -8; });
        check("incorrect width", [](Tensor& value) { --value.ne[0]; });
        check("zero tokens", [](Tensor& value) { value.ne[1] = 0; });
        check("negative tokens", [](Tensor& value) { value.ne[1] = -1; });
        check("token mismatch", [](Tensor& value) { value.ne[1] = 2; });
        check("third dimension", [](Tensor& value) { value.ne[2] = 2; });
        check("fourth dimension", [](Tensor& value) { value.ne[3] = 2; });
        check("zero feature stride", [](Tensor& value) { value.nb[0] = 0; });
        check("negative feature stride", [](Tensor& value) { value.nb[0] = -4; });
        check("noncontiguous features", [](Tensor& value) { value.nb[0] = 8; });
        check("zero column stride", [](Tensor& value) { value.nb[1] = 0; });
        check("negative column stride", [](Tensor& value) { value.nb[1] = -4; });
        check("overlapping columns", [](Tensor& value) { value.nb[1] = 4; });
        check("misaligned column stride", [](Tensor& value) { ++value.nb[1]; });
        check("misaligned storage", [](Tensor& value) {
            value.data = static_cast<char*>(value.data) + 1;
        });
        check("overflowing column span", [](Tensor& value) {
            value.nb[1] = std::numeric_limits<std::int64_t>::max() & ~std::int64_t{3};
        });
        check("overflowing address span", [](Tensor& value) {
            value.data = reinterpret_cast<void*>(std::numeric_limits<std::uintptr_t>::max() &
                                                 ~std::uintptr_t{3});
        });
    }
    auto overlap = out;
    for (const int offset : {0, 4, 188}) {
        overlap.data = static_cast<char*>(input.data()) + offset;
        rejects("forward storage overlap", [&] {
            ops::manifold_hc_mean(residual, 2, overlap, stream);
        });
    }
    auto shifted = residual;
    shifted.data = static_cast<char*>(input.data()) + 32;
    overlap.data = input.data();
    rejects("reverse storage overlap", [&] {
        ops::manifold_hc_mean(shifted, 2, overlap, stream);
    });
    auto interleaved = residual;
    interleaved.nb[1] = 256;
    overlap.data = static_cast<char*>(input.data()) + 64;
    overlap.nb[1] = 256;
    rejects("overlapping padded storage spans", [&] {
        ops::manifold_hc_mean(interleaved, 2, overlap, stream);
    });
    for (const bool reversed : {false, true}) {
        input.fill();
        auto adjacent_input = residual;
        auto adjacent_output = out;
        adjacent_input.data = static_cast<char*>(input.data()) + (reversed ? 96 : 0);
        adjacent_output.data = static_cast<char*>(input.data()) + (reversed ? 0 : 192);
        ops::manifold_hc_mean(adjacent_input, 2, adjacent_output, stream);
        cuda_synchronize(stream);
        std::vector<float> actual(24);
        input.copy_to_host(actual.data(), actual.size() * sizeof(float), reversed ? 0 : 192);
        exact_words(actual, std::vector<float>(24, 0.0F), "adjacent disjoint spans");
    }
    require(input.verify_guards("invalid mean input") == 0 &&
                output.verify_guards("invalid mean output") == 0,
            "mean validation storage guard changed");
    std::printf("manifold HC mean validation and adjacent disjoint storage: PASS\n");
}

}

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        const auto* selected = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        DeviceContext device(selected ? std::stoi(selected) : 0);
        invalid_views(device.stream);
        for (int streams = 1; streams <= 4; ++streams) {
            run_case(streams, 1, 1, false, false, device.stream);
            run_case(streams, 7, 9, true, false, device.stream);
            run_case(streams, 257, 3, false, false, device.stream);
            run_case(streams, 33, 129, true, true, device.stream);
        }
        run_case(4, 5120, 129, true, false, device.stream);
        run_case(1, 1, 65537, true, false, device.stream);
        std::printf("manifold HC mean ordered FP32 qualification: PASS\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "manifold HC mean: %s\n", error.what());
        return 1;
    }
}

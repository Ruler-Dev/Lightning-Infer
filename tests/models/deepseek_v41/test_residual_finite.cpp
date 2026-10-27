// WP3 residual guard (GPU): record_first_nonfinite keeps the smallest flagged layer index, flags
// exactly +-Inf/NaN (never FLT_MAX, subnormals or -0), never writes the values, and matches a host
// std::isfinite scan on random residual-shaped vectors (hc_mult * hidden = 20480 floats).
#include "ops/manifold_hyper_connection/residual_finite.h"
#include "core/device.h"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace infernix;

namespace {

void require(bool value, const char* message) {
    if (!value) { throw std::runtime_error(message); }
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::puts("residual_finite=SKIP no CUDA device");
        return 77;
    }
    try {
        const char* ordinal = std::getenv("INFERNIX_TEST_CUDA_DEVICE");
        DeviceContext device(ordinal ? std::atoi(ordinal) : 0);
        device.bind_to_current_thread();
        constexpr std::size_t elements = 4 * 5120;
        float* values = nullptr;
        std::int32_t* first = nullptr;
        CUDA_CHECK(cudaMalloc(&values, elements * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&first, sizeof(std::int32_t)));
        const Tensor tensor(values, DType::FP32, {int(elements), 1});
        const auto reset = [&] {
            const std::int32_t none = std::numeric_limits<std::int32_t>::max();
            CUDA_CHECK(cudaMemcpy(first, &none, sizeof(none), cudaMemcpyHostToDevice));
        };
        const auto read = [&] {
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            std::int32_t value = 0;
            CUDA_CHECK(cudaMemcpy(&value, first, sizeof(value), cudaMemcpyDeviceToHost));
            return value;
        };
        std::mt19937 random(9001);
        std::normal_distribution<float> normal(0.0F, 3.0F);
        std::uniform_int_distribution<std::size_t> position(0, elements - 1);
        const float specials[] = {std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity(),
                                  -std::numeric_limits<float>::infinity(),
                                  std::bit_cast<float>(0x7F800001U), std::bit_cast<float>(0xFFC00000U)};
        const float benign[] = {std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
                                std::numeric_limits<float>::denorm_min(), -0.0F, 0.0F,
                                std::numeric_limits<float>::min()};
        std::size_t cases = 0;
        for (int trial = 0; trial < 400; ++trial) {
            std::vector<float> host(elements);
            for (auto& value : host) { value = normal(random); }
            for (int index = 0; index < 8; ++index) {
                host[position(random)] = benign[std::size_t(index) % std::size(benign)];
            }
            const bool poisoned = trial % 2 == 1;
            if (poisoned) {
                host[position(random)] = specials[std::size_t(trial / 2) % std::size(specials)];
            }
            bool expected_bad = false;
            for (const auto value : host) { expected_bad = expected_bad || !std::isfinite(value); }
            require(expected_bad == poisoned, "fixture classification");
            CUDA_CHECK(cudaMemcpy(values, host.data(), elements * 4, cudaMemcpyHostToDevice));
            reset();
            const auto layer = trial % 40;
            ops::detail::record_first_nonfinite(tensor, layer, first, device.stream);
            const auto flagged = read();
            require(flagged == (poisoned ? layer : std::numeric_limits<std::int32_t>::max()),
                    "flag differs from host isfinite scan");
            std::vector<float> after(elements);
            CUDA_CHECK(cudaMemcpy(after.data(), values, elements * 4, cudaMemcpyDeviceToHost));
            require(std::memcmp(after.data(), host.data(), elements * 4) == 0,
                    "guard modified the residual");
            ++cases;
        }
        // Minimum across layers, whatever the launch order.
        std::vector<float> bad(elements, 1.0F), good(elements, 1.0F);
        bad[elements - 1] = std::numeric_limits<float>::quiet_NaN();
        float *bad_device = nullptr, *good_device = nullptr;
        CUDA_CHECK(cudaMalloc(&bad_device, elements * 4));
        CUDA_CHECK(cudaMalloc(&good_device, elements * 4));
        CUDA_CHECK(cudaMemcpy(bad_device, bad.data(), elements * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(good_device, good.data(), elements * 4, cudaMemcpyHostToDevice));
        reset();
        const Tensor bad_tensor(bad_device, DType::FP32, {int(elements), 1});
        const Tensor good_tensor(good_device, DType::FP32, {int(elements), 1});
        ops::detail::record_first_nonfinite(good_tensor, 2, first, device.stream);
        ops::detail::record_first_nonfinite(bad_tensor, 9, first, device.stream);
        ops::detail::record_first_nonfinite(bad_tensor, 5, first, device.stream);
        ops::detail::record_first_nonfinite(good_tensor, 1, first, device.stream);
        ops::detail::record_first_nonfinite(bad_tensor, 7, first, device.stream);
        require(read() == 5, "first non-finite layer is not the minimum flagged index");
        bool rejected = false;
        try {
            const Tensor wrong(bad_device, DType::BF16, {int(elements), 1});
            ops::detail::record_first_nonfinite(wrong, 0, first, device.stream);
        } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "non-FP32 values accepted");
        CUDA_CHECK(cudaFree(bad_device));
        CUDA_CHECK(cudaFree(good_device));
        CUDA_CHECK(cudaFree(values));
        CUDA_CHECK(cudaFree(first));
        std::printf("residual_finite=PASS cases=%zu\n", cases + 1);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "residual_finite: %s\n", error.what());
        return 1;
    }
}

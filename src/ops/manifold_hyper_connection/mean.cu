#include "infernix/ops/manifold_hyper_connection.h"

#include "core/device.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace infernix::ops {
namespace {

struct MeanSpan {
    std::uintptr_t begin, end;
};

MeanSpan mean_span(const Tensor& value, std::int64_t width, std::int32_t tokens) {
    constexpr std::int64_t scalar_bytes = sizeof(float);
    const auto begin = reinterpret_cast<std::uintptr_t>(value.data);
    if (!value.data || value.dtype != DType::FP32 || width <= 0 || tokens <= 0 ||
        value.ne[0] != width || value.ne[1] != tokens || value.ne[2] != 1 ||
        value.ne[3] != 1 || value.nb[0] != scalar_bytes ||
        value.nb[1] < width * scalar_bytes || value.nb[1] % scalar_bytes ||
        begin % scalar_bytes) {
        throw std::invalid_argument("manifold HC mean: invalid FP32 matrix view");
    }
    const auto row_bytes = width * scalar_bytes;
    if (tokens > 1 && value.nb[1] >
                          (std::numeric_limits<std::int64_t>::max() - row_bytes) / (tokens - 1)) {
        throw std::invalid_argument("manifold HC mean: column span overflows");
    }
    const auto bytes = static_cast<std::uint64_t>(tokens - 1) * value.nb[1] + row_bytes;
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::invalid_argument("manifold HC mean: address span overflows");
    }
    return {begin, begin + static_cast<std::uintptr_t>(bytes)};
}

template <int Streams>
__global__ void mean_kernel(const float* __restrict__ residual, std::int64_t input_pitch,
                            float* __restrict__ out, std::int64_t output_pitch,
                            std::int32_t hidden, std::int64_t elements) {
    constexpr float inverse_streams = 1.0F / static_cast<float>(Streams);
    const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
    for (auto index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < elements; index += step) {
        const auto token = index / hidden;
        const auto feature = index % hidden;
        float sum = 0.0F;
        for (int stream_index = 0; stream_index < Streams; ++stream_index) {
            const auto source = token * input_pitch +
                                static_cast<std::int64_t>(stream_index) * hidden + feature;
            sum = __fadd_rn(sum, residual[source]);
        }
        out[token * output_pitch + feature] = __fmul_rn(sum, inverse_streams);
    }
}

template <int Streams>
void launch_mean(const Tensor& residual, Tensor& out, std::int32_t hidden,
                  std::int64_t elements, cudaStream_t stream) {
    const auto blocks = static_cast<unsigned>(std::min<std::int64_t>((elements + 255) / 256, 65535));
    mean_kernel<Streams><<<blocks, 256, 0, stream>>>(
        static_cast<const float*>(residual.data), residual.nb[1] / sizeof(float),
        static_cast<float*>(out.data), out.nb[1] / sizeof(float), hidden, elements);
}

}

void manifold_hc_mean(const Tensor& residual, std::int32_t streams, Tensor& out,
                      cudaStream_t stream) {
    if (streams < 1 || streams > 4 || residual.ne[0] <= 0 || residual.ne[0] % streams) {
        throw std::invalid_argument("manifold HC mean: invalid stream geometry");
    }
    const auto hidden = residual.ne[0] / streams;
    const auto input = mean_span(residual, residual.ne[0], residual.ne[1]);
    const auto output = mean_span(out, hidden, residual.ne[1]);
    if (input.begin < output.end && output.begin < input.end) {
        throw std::invalid_argument("manifold HC mean: operands must have disjoint storage spans");
    }
    const auto elements = static_cast<std::int64_t>(hidden) * residual.ne[1];
    switch (streams) {
    case 1: launch_mean<1>(residual, out, hidden, elements, stream); break;
    case 2: launch_mean<2>(residual, out, hidden, elements, stream); break;
    case 3: launch_mean<3>(residual, out, hidden, elements, stream); break;
    case 4: launch_mean<4>(residual, out, hidden, elements, stream); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

}

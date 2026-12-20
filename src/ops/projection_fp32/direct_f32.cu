#include "ops/projection_fp32/direct_f32.h"

#include "core/device.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace infernix::ops::detail {
namespace {

template <class Input, class WeightValue>
__global__ void projection_kernel(const Input* input, std::int64_t input_pitch, const WeightValue* weight,
                                  float* out, std::int64_t output_pitch, int rows, int columns,
                                  std::int64_t jobs) {
    __shared__ float sums[4];
    for (std::int64_t job = blockIdx.x; job < jobs; job += gridDim.x) {
        const auto row = job % rows, token = job / rows;
        float sum = 0;
        for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
            float value;
            if constexpr (std::is_same_v<Input, float>) {
                value = input[token * input_pitch + column];
            } else {
                value = __bfloat162float(input[token * input_pitch + column]);
            }
            float coefficient;
            if constexpr (std::is_same_v<WeightValue, float>) {
                coefficient = weight[row * columns + column];
            } else {
                coefficient = __bfloat162float(weight[row * columns + column]);
            }
            sum = fmaf(coefficient, value, sum);
        }
        sum = block_reduce_sum<128>(sum, sums);
        if (threadIdx.x == 0) { out[token * output_pitch + row] = sum; }
        __syncthreads();
    }
}

void matrix(const Tensor& tensor, DType dtype, int width, int tokens) {
    const auto bytes = static_cast<std::int64_t>(dtype_size(dtype));
    if (!tensor.data || width < 1 || tokens < 1 || tensor.dtype != dtype || tensor.ne[0] != width ||
        tensor.ne[1] != tokens || tensor.ne[2] != 1 || tensor.ne[3] != 1 || tensor.nb[0] != bytes ||
        tensor.nb[1] < std::int64_t(width) * bytes || tensor.nb[1] % bytes ||
        reinterpret_cast<std::uintptr_t>(tensor.data) % bytes ||
        tensor.nb[1] > (std::numeric_limits<std::int64_t>::max() - std::int64_t(width) * bytes) /
                           std::max<std::int64_t>(tokens - 1, 1)) {
        throw std::invalid_argument(
            "FP32 weight projection: invalid tensor geometry, dtype or alignment");
    }
}

}

void projection_direct_f32(const Tensor& input, const Weight& weight, Tensor& out,
                           cudaStream_t stream) {
    if ((weight.qtype != QType::FP32 && weight.qtype != QType::BF16) ||
        weight.layout != QuantLayout::Contiguous ||
        weight.ndim != 2 || weight.n < 1 || weight.k < 1 || weight.shape[0] != weight.n ||
        weight.shape[1] != weight.k || !weight.payload || !weight.qdata || weight.scales ||
        weight.qhigh || weight.high_plane_bytes) {
        throw std::invalid_argument(
            "direct projection requires a native contiguous FP32 or BF16 matrix");
    }
    const auto scalar_bytes = weight.qtype == QType::FP32 ? sizeof(float) : sizeof(__nv_bfloat16);
    const auto bytes  = std::uint64_t(weight.n) * weight.k * scalar_bytes;
    const auto parent = reinterpret_cast<std::uintptr_t>(weight.payload);
    const auto begin  = reinterpret_cast<std::uintptr_t>(weight.qdata);
    if (begin % scalar_bytes || begin < parent || begin - parent > weight.payload_bytes ||
        bytes > weight.payload_bytes - (begin - parent)) {
        throw std::invalid_argument("FP32 weight projection matrix exceeds its native parent");
    }
    if (input.dtype != DType::BF16 && input.dtype != DType::FP32) {
        throw std::invalid_argument("FP32 weight projection requires BF16 or FP32 input");
    }
    matrix(input, input.dtype, weight.k, input.ne[1]);
    matrix(out, DType::FP32, weight.n, input.ne[1]);
    const auto jobs   = std::int64_t(weight.n) * input.ne[1];
    const auto blocks = static_cast<int>(std::min<std::int64_t>(jobs, 65535));
    if (weight.qtype == QType::BF16) {
        if (input.dtype != DType::FP32) {
            throw std::invalid_argument("BF16 direct projection requires FP32 input");
        }
        projection_kernel<<<blocks, 128, 0, stream>>>(
            static_cast<const float*>(input.data), input.nb[1] / 4,
            static_cast<const __nv_bfloat16*>(weight.qdata), static_cast<float*>(out.data),
            out.nb[1] / 4, weight.n, weight.k, jobs);
    } else if (input.dtype == DType::FP32) {
        projection_kernel<<<blocks, 128, 0, stream>>>(
            static_cast<const float*>(input.data), input.nb[1] / 4,
            static_cast<const float*>(weight.qdata), static_cast<float*>(out.data), out.nb[1] / 4,
            weight.n, weight.k, jobs);
    } else {
        projection_kernel<<<blocks, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input.data), input.nb[1] / 2,
            static_cast<const float*>(weight.qdata), static_cast<float*>(out.data), out.nb[1] / 4,
            weight.n, weight.k, jobs);
    }
    CUDA_CHECK(cudaGetLastError());
}

}

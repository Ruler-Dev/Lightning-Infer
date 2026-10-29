// Tail-pair convention adapted from NInfer deepseek_v41/kernels.cu, Apache-2.0.
#include "infernix/ops/rotary_tail.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace infernix::ops {
namespace {

void vector(const Tensor& value, DType dtype, int count) {
    if (value.data == nullptr || value.dtype != dtype || value.ne[0] != count || value.ne[1] != 1 ||
        value.ne[2] != 1 || value.ne[3] != 1 || !value.is_contiguous()) {
        throw std::invalid_argument("rotary tail: malformed position or frequency vector");
    }
}

void heads(const Tensor& value, int width, int count, int tokens) {
    const auto bytes = static_cast<std::int64_t>(dtype_size(value.dtype));
    if (std::int64_t(width) >
        std::numeric_limits<std::int64_t>::max() / (std::int64_t(count) * bytes)) {
        throw std::invalid_argument("rotary tail: head extent overflows the byte domain");
    }
    const auto token_bytes = std::int64_t(width) * count * bytes;
    if (value.data == nullptr || (value.dtype != DType::BF16 && value.dtype != DType::FP32) ||
        value.ne[0] != width || value.ne[1] != count || value.ne[2] != tokens || value.ne[3] != 1 ||
        value.nb[0] != bytes || value.nb[1] != std::int64_t(width) * bytes ||
        value.nb[2] < token_bytes || value.nb[2] % bytes != 0 ||
        value.nb[2] > (std::numeric_limits<std::int64_t>::max() - token_bytes) / tokens) {
        throw std::invalid_argument("rotary tail: malformed head tensor");
    }
}

template <typename Input>
__device__ float rounded(Input value) {
    return __bfloat162float(__float2bfloat16_rn(float(value)));
}

template <>
__device__ float rounded(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename Input, typename Output>
__global__ void rotary_kernel(const Input* input, std::int64_t input_pitch,
                              const std::int32_t* positions, const float* frequency, int width,
                              int head_count, int rotary_dim, bool inverse, std::int64_t pairs,
                              Output* out, std::int64_t output_pitch) {
    for (auto index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < pairs;
         index += std::int64_t(gridDim.x) * blockDim.x) {
        const auto row     = index / (width / 2);
        const auto feature = int(index % (width / 2)) * 2;
        const auto token   = row / head_count;
        const auto offset  = row % head_count * width + feature;
        float first, second;
        if constexpr (std::is_same_v<Output, float>) {
            first = input[token * input_pitch + offset];
            second = input[token * input_pitch + offset + 1];
        } else {
            first = rounded(input[token * input_pitch + offset]);
            second = rounded(input[token * input_pitch + offset + 1]);
        }
        float result_first = first, result_second = second;
        if (feature >= width - rotary_dim) {
            float angle =
                __fmul_rn(float(positions[token]), frequency[(feature - width + rotary_dim) / 2]);
            if (inverse) { angle = -angle; }
            float sine, cosine;
            sincosf(angle, &sine, &cosine);
            result_first  = fmaf(first, cosine, -second * sine);
            result_second = fmaf(first, sine, second * cosine);
        }
        if constexpr (std::is_same_v<Output, float>) {
            out[token * output_pitch + offset] = result_first;
            out[token * output_pitch + offset + 1] = result_second;
        } else {
            out[token * output_pitch + offset] = __float2bfloat16_rn(result_first);
            out[token * output_pitch + offset + 1] = __float2bfloat16_rn(result_second);
        }
    }
}

}

void rotary_tail(const Tensor& input, const Tensor& positions, const Tensor& frequency,
                 std::int32_t rotary_dim, bool inverse, Tensor& out, cudaStream_t stream) {
    const int width = input.ne[0], head_count = input.ne[1], tokens = input.ne[2];
    if (width <= 0 || width % 2 != 0 || head_count <= 0 || tokens <= 0 || rotary_dim <= 0 ||
        rotary_dim > width || rotary_dim % 2 != 0 || out.dtype != DType::BF16) {
        throw std::invalid_argument("rotary tail: invalid shape, rotation or output dtype");
    }
    heads(input, width, head_count, tokens);
    heads(out, width, head_count, tokens);
    vector(positions, DType::I32, tokens);
    vector(frequency, DType::FP32, rotary_dim / 2);
    const auto pairs  = std::int64_t(width / 2) * head_count * tokens;
    const auto blocks = static_cast<int>(std::min<std::int64_t>((pairs + 127) / 128, 65535));
    if (input.dtype == DType::FP32) {
        rotary_kernel<<<blocks, 128, 0, stream>>>(
            static_cast<const float*>(input.data), input.nb[2] / 4,
            static_cast<const std::int32_t*>(positions.data),
            static_cast<const float*>(frequency.data), width, head_count, rotary_dim, inverse,
            pairs, static_cast<__nv_bfloat16*>(out.data), out.nb[2] / 2);
    } else {
        rotary_kernel<<<blocks, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input.data), input.nb[2] / 2,
            static_cast<const std::int32_t*>(positions.data),
            static_cast<const float*>(frequency.data), width, head_count, rotary_dim, inverse,
            pairs, static_cast<__nv_bfloat16*>(out.data), out.nb[2] / 2);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rotary_tail_fp32(const Tensor& input, const Tensor& positions, const Tensor& frequency,
                      std::int32_t rotary_dim, bool inverse, Tensor& out, cudaStream_t stream) {
    const int width = input.ne[0], head_count = input.ne[1], tokens = input.ne[2];
    if (width <= 0 || width % 2 || head_count <= 0 || tokens <= 0 || rotary_dim <= 0 ||
        rotary_dim > width || rotary_dim % 2 || input.dtype != DType::FP32 ||
        out.dtype != DType::FP32 || reinterpret_cast<std::uintptr_t>(input.data) % 4 ||
        reinterpret_cast<std::uintptr_t>(out.data) % 4 ||
        reinterpret_cast<std::uintptr_t>(positions.data) % 4 ||
        reinterpret_cast<std::uintptr_t>(frequency.data) % 4) {
        throw std::invalid_argument("rotary tail FP32: invalid geometry or dtype");
    }
    heads(input, width, head_count, tokens);
    heads(out, width, head_count, tokens);
    vector(positions, DType::I32, tokens);
    vector(frequency, DType::FP32, rotary_dim / 2);
    const auto pairs = std::int64_t(width / 2) * head_count * tokens;
    const auto blocks = static_cast<int>(std::min<std::int64_t>((pairs + 127) / 128, 65535));
    rotary_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const float*>(input.data), input.nb[2] / 4,
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const float*>(frequency.data), width, head_count, rotary_dim, inverse, pairs,
        static_cast<float*>(out.data), out.nb[2] / 4);
    CUDA_CHECK(cudaGetLastError());
}

}

// Adapted from NInfer deepseek_v41/kernels.cu, Apache-2.0; see THIRD_PARTY_NOTICES.md.
#include "infernix/ops/moe_gates.h"

#include "core/device.h"
#include "ops/moe_gates/portable_silu.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace infernix::ops {
namespace {

void matrix(const Tensor& value, DType dtype, std::int64_t width, std::int32_t columns,
            bool contiguous) {
    const auto bytes = static_cast<std::int64_t>(dtype_size(dtype));
    if (value.data == nullptr || value.dtype != dtype || width <= 0 || columns <= 0 ||
        value.ne[0] != width || value.ne[1] != columns || value.ne[2] != 1 || value.ne[3] != 1 ||
        value.nb[0] != bytes || value.nb[1] < width * bytes ||
        (contiguous && columns > 1 && value.nb[1] != width * bytes) ||
        value.nb[1] > (std::numeric_limits<std::int64_t>::max() - width * bytes) /
                          std::max<std::int64_t>(columns - 1, 1) ||
        (reinterpret_cast<std::uintptr_t>(value.data) % bytes) != 0 || value.nb[1] % bytes != 0) {
        throw std::invalid_argument("MoE gates: invalid tensor geometry, dtype or alignment");
    }
}

__global__ void route_kernel(const float* logits, const float* bias, int experts, int top_k,
                             int tokens, float scale, std::int32_t* ids, float* weights) {
    __shared__ float selection[512];
    __shared__ float chosen_scores[8];
    __shared__ int chosen_ids[8];
    const int expert = threadIdx.x;
    for (std::int64_t token = blockIdx.x; token < tokens; token += gridDim.x) {
        float score = 0;
        if (expert < experts) {
            const float logit = logits[token * experts + expert];
            score             = sqrtf(logit > 20.0F ? logit : log1pf(expf(logit)));
            selection[expert] = score + bias[expert];
        }
        __syncthreads();
        if (expert < experts) {
            const float mine = selection[expert];
            int rank         = 0;
            for (int other = 0; other < experts; ++other) {
                rank += selection[other] > mine || (selection[other] == mine && other < expert);
            }
            if (rank < top_k) {
                chosen_scores[rank] = score;
                chosen_ids[rank]    = expert;
            }
        }
        __syncthreads();
        if (expert < top_k) {
            float sum = 0;
            for (int selected = 0; selected < top_k; ++selected) { sum += chosen_scores[selected]; }
            ids[token * top_k + expert]     = chosen_ids[expert];
            weights[token * top_k + expert] = chosen_scores[expert] / (sum + 1e-20F) * scale;
        }
        __syncthreads();
    }
}

__global__ void swiglu_kernel(const float* input, std::int64_t input_pitch, int width,
                              std::int64_t elements, float limit, const float* scale,
                              int rows_per_scale, __nv_bfloat16* out, std::int64_t output_pitch) {
    for (std::int64_t index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
         index += std::int64_t(gridDim.x) * blockDim.x) {
        const std::int64_t row = index / width;
        const int feature      = static_cast<int>(index % width);
        const float factor     = scale == nullptr ? 1.0F : scale[row / rows_per_scale];
        const float gate =
            __bfloat162float(__float2bfloat16_rn(input[row * input_pitch + feature] * factor));
        const float up = __bfloat162float(
            __float2bfloat16_rn(input[row * input_pitch + width + feature] * factor));
        out[row * output_pitch + feature] = __float2bfloat16_rn(portable_silu(fminf(gate, limit)) *
                                                                fminf(fmaxf(up, -limit), limit));
    }
}

__global__ void swiglu_fp32_kernel(const float* input, std::int64_t input_pitch, int width,
                                  std::int64_t elements, float limit, const float* scale,
                                  int rows_per_scale, const float* output_scale, float* out,
                                  std::int64_t output_pitch) {
    for (auto index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
         index += std::int64_t(gridDim.x) * blockDim.x) {
        const auto row = index / width;
        const int feature = int(index % width);
        const float factor = scale ? scale[row / rows_per_scale] : 1.0F;
        const float gate = __fmul_rn(input[row * input_pitch + feature], factor);
        const float up = __fmul_rn(input[row * input_pitch + width + feature], factor);
        float product = __fmul_rn(portable_silu(fminf(gate, limit)),
                                  fminf(fmaxf(up, -limit), limit));
        if (output_scale) { product = __fmul_rn(product, output_scale[row]); }
        out[row * output_pitch + feature] = product;
    }
}

}

void sqrt_softplus_topk(const Tensor& logits, const Tensor& bias, std::int32_t top_k, float scale,
                        Tensor& ids, Tensor& weights, cudaStream_t stream) {
    const int experts = logits.ne[0], tokens = logits.ne[1];
    if (experts < 1 || experts > 512 || top_k < 1 || top_k > 8 || top_k > experts ||
        !std::isfinite(scale) || scale < 0) {
        throw std::invalid_argument("sqrt_softplus_topk: invalid expert count, top-k or scale");
    }
    matrix(logits, DType::FP32, experts, tokens, true);
    matrix(bias, DType::FP32, experts, 1, true);
    matrix(ids, DType::I32, top_k, tokens, true);
    matrix(weights, DType::FP32, top_k, tokens, true);
    route_kernel<<<std::min(tokens, 65535), (experts + 31) / 32 * 32, 0, stream>>>(
        static_cast<const float*>(logits.data), static_cast<const float*>(bias.data), experts,
        top_k, tokens, scale, static_cast<std::int32_t*>(ids.data),
        static_cast<float*>(weights.data));
    CUDA_CHECK(cudaGetLastError());
}

void clamped_swiglu(const Tensor& input, float limit, const Tensor* scale,
                    std::int32_t rows_per_scale, Tensor& out, cudaStream_t stream) {
    const int width = out.ne[0], rows = out.ne[1];
    if (!std::isfinite(limit) || limit <= 0 || rows_per_scale <= 0) {
        throw std::invalid_argument("clamped_swiglu: limit and rows_per_scale must be positive");
    }
    matrix(input, DType::FP32, std::int64_t(width) * 2, rows, false);
    matrix(out, DType::BF16, width, rows, false);
    if (scale != nullptr) {
        matrix(*scale, DType::FP32, 1 + (std::int64_t(rows) - 1) / rows_per_scale, 1, true);
    }
    const std::int64_t elements = std::int64_t(width) * rows;
    const int blocks = static_cast<int>(std::min<std::int64_t>((elements + 255) / 256, 65535));
    swiglu_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const float*>(input.data), input.nb[1] / sizeof(float), width, elements, limit,
        scale == nullptr ? nullptr : static_cast<const float*>(scale->data), rows_per_scale,
        static_cast<__nv_bfloat16*>(out.data), out.nb[1] / sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaGetLastError());
}

void clamped_swiglu_fp32(const Tensor& input, float limit, const Tensor* scale,
                         std::int32_t rows_per_scale, Tensor& out, cudaStream_t stream,
                         const Tensor* output_scale) {
    const int width = out.ne[0], rows = out.ne[1];
    if (!std::isfinite(limit) || limit <= 0 || rows_per_scale <= 0) {
        throw std::invalid_argument("clamped_swiglu FP32: invalid limit or scale grouping");
    }
    matrix(input, DType::FP32, std::int64_t(width) * 2, rows, false);
    matrix(out, DType::FP32, width, rows, false);
    if (scale) {
        matrix(*scale, DType::FP32, 1 + (std::int64_t(rows) - 1) / rows_per_scale, 1, true);
    }
    if (output_scale) { matrix(*output_scale, DType::FP32, rows, 1, true); }
    const auto elements = std::int64_t(width) * rows;
    const auto blocks = int(std::min<std::int64_t>((elements + 255) / 256, 65535));
    swiglu_fp32_kernel<<<blocks, 256, 0, stream>>>(static_cast<const float*>(input.data),
        input.nb[1] / 4, width, elements, limit,
        scale ? static_cast<const float*>(scale->data) : nullptr, rows_per_scale,
        output_scale ? static_cast<const float*>(output_scale->data) : nullptr,
        static_cast<float*>(out.data), out.nb[1] / 4);
    CUDA_CHECK(cudaGetLastError());
}

}

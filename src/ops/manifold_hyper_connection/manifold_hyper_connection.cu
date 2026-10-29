// Adapted from NInfer deepseek_v41/kernels.cu, Apache-2.0; see THIRD_PARTY_NOTICES.md.
#include "infernix/ops/manifold_hyper_connection.h"

#include "core/device.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace infernix::ops {
namespace {

void matrix(const Tensor& value, DType dtype, std::int64_t width, int tokens,
            bool pitched = false) {
    const auto bytes = static_cast<std::int64_t>(dtype_size(dtype));
    if (value.data == nullptr || value.dtype != dtype || width <= 0 || tokens <= 0 ||
        value.ne[0] != width || value.ne[1] != tokens || value.ne[2] != 1 || value.ne[3] != 1 ||
        value.nb[0] != bytes || value.nb[1] < width * bytes ||
        (!pitched && tokens > 1 && value.nb[1] != width * bytes) ||
        value.nb[1] > (std::numeric_limits<std::int64_t>::max() - width * bytes) /
                          std::max<std::int64_t>(tokens - 1, 1) ||
        reinterpret_cast<std::uintptr_t>(value.data) % bytes || value.nb[1] % bytes) {
        throw std::invalid_argument("manifold hyper-connection: invalid tensor view");
    }
}

int hidden_size(const Tensor& residual, int streams) {
    if (streams < 1 || streams > 4 || residual.ne[0] <= 0 || residual.ne[0] % streams) {
        throw std::invalid_argument("manifold hyper-connection: invalid stream geometry");
    }
    return residual.ne[0] / streams;
}

void epsilon(float eps) {
    if (!std::isfinite(eps) || eps <= 0) {
        throw std::invalid_argument(
            "manifold hyper-connection: epsilon must be finite and positive");
    }
}

__device__ float sigmoid(float value) { return 1.0F / (1.0F + expf(-value)); }

struct Coefficients {
    const float* residual;
    const float* mixes;
    const float* scale;
    const float* base;
    float* pre;
    float* post;
    float* comb;
    int tokens, width, streams, iterations;
    float norm_eps, hc_eps;
};

__global__ void coefficients_kernel(Coefficients args) {
    __shared__ float sums[8];
    const int streams = args.streams, coefficients = (2 + streams) * streams;
    for (std::int64_t token = blockIdx.x; token < args.tokens; token += gridDim.x) {
        float sum = 0;
        for (std::int64_t index = threadIdx.x; index < args.width; index += blockDim.x) {
            const float value = args.residual[token * args.width + index];
            sum               = fmaf(value, value, sum);
        }
        sum = block_reduce_sum<256>(sum, sums);
        if (threadIdx.x == 0) {
            const float inverse = rsqrtf(sum / args.width + args.norm_eps);
            const auto* mix     = args.mixes + token * coefficients;
            for (int stream = 0; stream < streams; ++stream) {
                args.pre[token * streams + stream] =
                    sigmoid(mix[stream] * inverse * args.scale[0] + args.base[stream]) +
                    args.hc_eps;
                args.post[token * streams + stream] =
                    2.0F * sigmoid(mix[streams + stream] * inverse * args.scale[1] +
                                   args.base[streams + stream]);
            }
            float combination[4][4];
            for (int row = 0; row < streams; ++row) {
                float largest = -INFINITY;
                for (int column = 0; column < streams; ++column) {
                    const int index = 2 * streams + row * streams + column;
                    combination[row][column] =
                        mix[index] * inverse * args.scale[2] + args.base[index];
                    largest = fmaxf(largest, combination[row][column]);
                }
                float total = 0;
                for (int column = 0; column < streams; ++column) {
                    combination[row][column] = expf(combination[row][column] - largest);
                    total += combination[row][column];
                }
                for (int column = 0; column < streams; ++column) {
                    combination[row][column] = combination[row][column] / total + args.hc_eps;
                }
            }
            for (int iteration = 0; iteration < args.iterations; ++iteration) {
                if (iteration) {
                    for (int row = 0; row < streams; ++row) {
                        float total = 0;
                        for (int column = 0; column < streams; ++column) {
                            total += combination[row][column];
                        }
                        for (int column = 0; column < streams; ++column) {
                            combination[row][column] /= total + args.hc_eps;
                        }
                    }
                }
                for (int column = 0; column < streams; ++column) {
                    float total = 0;
                    for (int row = 0; row < streams; ++row) { total += combination[row][column]; }
                    for (int row = 0; row < streams; ++row) {
                        combination[row][column] /= total + args.hc_eps;
                    }
                }
            }
            for (int row = 0; row < streams; ++row) {
                for (int column = 0; column < streams; ++column) {
                    args.comb[token * streams * streams + row * streams + column] =
                        combination[row][column];
                }
            }
        }
        __syncthreads();
    }
}

template <bool Rounded>
__device__ float collapse(const float* residual, const float* mix, int streams, int hidden,
                          int feature) {
    if constexpr (!Rounded) {
        if (mix == nullptr) { return residual[feature]; }
        float value = 0;
        for (int branch = 0; branch < streams; ++branch) {
            value = __fadd_rn(value, __fmul_rn(mix[branch],
                residual[std::int64_t(branch) * hidden + feature]));
        }
        return value;
    }
    double value = 0;
    if (mix == nullptr) {
        value = residual[feature];
    } else {
        for (int stream = 0; stream < streams; ++stream) {
            value += double(mix[stream]) * residual[std::int64_t(stream) * hidden + feature];
        }
    }
    if constexpr (Rounded) { return __bfloat162float(__float2bfloat16_rn(static_cast<float>(value))); }
    return static_cast<float>(value);
}

struct PreNorm {
    const float* residual;
    const float* mix;
    const float* weight;
    __nv_bfloat16* out;
    float* out_f32;
    std::int64_t input_pitch, output_pitch, fp32_pitch;
    int tokens, streams, hidden;
    float eps;
};

template <bool Rounded>
__global__ void pre_norm_kernel(PreNorm args) {
    __shared__ float sums[8];
    __shared__ float inverse;
    for (std::int64_t token = blockIdx.x; token < args.tokens; token += gridDim.x) {
        const auto* residual = args.residual + token * args.input_pitch;
        const auto* mix      = args.mix == nullptr ? nullptr : args.mix + token * args.streams;
        float sum            = 0;
        for (std::int64_t feature = threadIdx.x; feature < args.hidden; feature += blockDim.x) {
            const float value =
                collapse<Rounded>(residual, mix, args.streams, args.hidden, static_cast<int>(feature));
            sum = fmaf(value, value, sum);
        }
        sum = block_reduce_sum<256>(sum, sums);
        if (threadIdx.x == 0) { inverse = rsqrtf(sum / args.hidden + args.eps); }
        __syncthreads();
        for (std::int64_t feature = threadIdx.x; feature < args.hidden; feature += blockDim.x) {
            const float value =
                collapse<Rounded>(residual, mix, args.streams, args.hidden, static_cast<int>(feature));
            if constexpr (Rounded) {
                const auto result = __float2bfloat16_rn(value * inverse * args.weight[feature]);
                args.out[token * args.output_pitch + feature] = result;
                if (args.out_f32 != nullptr) {
                    args.out_f32[token * args.fp32_pitch + feature] = __bfloat162float(result);
                }
            } else {
                args.out_f32[token * args.fp32_pitch + feature] = value * inverse * args.weight[feature];
            }
        }
        __syncthreads();
    }
}

__global__ void post_kernel(const float* block_output, const float* post, const float* comb,
                            int streams, int hidden, std::int64_t elements, float* residual) {
    for (std::int64_t index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
         index += std::int64_t(gridDim.x) * blockDim.x) {
        const auto token   = index / hidden;
        const auto feature = index % hidden;
        float old[4];
        for (int stream = 0; stream < streams; ++stream) {
            old[stream] = residual[(token * streams + stream) * hidden + feature];
        }
        for (int target = 0; target < streams; ++target) {
            float result = post[token * streams + target] * block_output[index];
            for (int source = 0; source < streams; ++source) {
                result =
                    fmaf(comb[(token * streams + source) * streams + target], old[source], result);
            }
            residual[(token * streams + target) * hidden + feature] = result;
        }
    }
}

__global__ void expand_kernel(const float* input, int streams, int hidden, std::int64_t elements,
                              float* residual) {
    for (std::int64_t index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
         index += std::int64_t(gridDim.x) * blockDim.x) {
        residual[index] = input[index / (std::int64_t(streams) * hidden) * hidden + index % hidden];
    }
}

int blocks(std::int64_t elements) {
    return static_cast<int>(std::min<std::int64_t>((elements + 255) / 256, 65535));
}

}

void manifold_hc_coefficients(const Tensor& residual, const Tensor& mixes, const Tensor& scale,
                              const Tensor& base, std::int32_t streams, float norm_eps,
                              float hc_eps, std::int32_t iterations, Tensor& pre, Tensor& post,
                              Tensor& comb, cudaStream_t stream) {
    (void)hidden_size(residual, streams);
    const int tokens = residual.ne[1], count = (2 + streams) * streams;
    epsilon(norm_eps);
    epsilon(hc_eps);
    if (iterations < 1) {
        throw std::invalid_argument("manifold hyper-connection: iterations must be positive");
    }
    matrix(residual, DType::FP32, residual.ne[0], tokens);
    matrix(mixes, DType::FP32, count, tokens);
    matrix(scale, DType::FP32, 3, 1);
    matrix(base, DType::FP32, count, 1);
    matrix(pre, DType::FP32, streams, tokens);
    matrix(post, DType::FP32, streams, tokens);
    matrix(comb, DType::FP32, streams * streams, tokens);
    Coefficients args{static_cast<const float*>(residual.data),
                      static_cast<const float*>(mixes.data),
                      static_cast<const float*>(scale.data),
                      static_cast<const float*>(base.data),
                      static_cast<float*>(pre.data),
                      static_cast<float*>(post.data),
                      static_cast<float*>(comb.data),
                      tokens,
                      residual.ne[0],
                      streams,
                      iterations,
                      norm_eps,
                      hc_eps};
    coefficients_kernel<<<std::min(tokens, 65535), 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void manifold_hc_pre_norm(const Tensor& residual, const Tensor* mix, const Tensor& norm_weight,
                          std::int32_t streams, float eps, Tensor& out, Tensor* out_f32,
                          cudaStream_t stream) {
    const int hidden = hidden_size(residual, streams), tokens = residual.ne[1];
    epsilon(eps);
    matrix(residual, DType::FP32, residual.ne[0], tokens, true);
    matrix(norm_weight, DType::FP32, hidden, 1);
    matrix(out, DType::BF16, hidden, tokens, true);
    if (mix != nullptr) { matrix(*mix, DType::FP32, streams, tokens); }
    if (out_f32 != nullptr) { matrix(*out_f32, DType::FP32, hidden, tokens, true); }
    PreNorm args{static_cast<const float*>(residual.data),
                 mix == nullptr ? nullptr : static_cast<const float*>(mix->data),
                 static_cast<const float*>(norm_weight.data),
                 static_cast<__nv_bfloat16*>(out.data),
                 out_f32 == nullptr ? nullptr : static_cast<float*>(out_f32->data),
                 residual.nb[1] / 4,
                 out.nb[1] / 2,
                 out_f32 == nullptr ? 0 : out_f32->nb[1] / 4,
                 tokens,
                 streams,
                 hidden,
                 eps};
    pre_norm_kernel<true><<<std::min(tokens, 65535), 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void manifold_hc_pre_norm_fp32(const Tensor& residual, const Tensor* mix,
                               const Tensor& norm_weight, std::int32_t streams,
                               float eps, Tensor& out, cudaStream_t stream) {
    const int hidden = hidden_size(residual, streams), tokens = residual.ne[1];
    epsilon(eps);
    matrix(residual, DType::FP32, residual.ne[0], tokens, true);
    matrix(norm_weight, DType::FP32, hidden, 1);
    matrix(out, DType::FP32, hidden, tokens, true);
    if (mix != nullptr) { matrix(*mix, DType::FP32, streams, tokens); }
    PreNorm args{static_cast<const float*>(residual.data),
                 mix == nullptr ? nullptr : static_cast<const float*>(mix->data),
                 static_cast<const float*>(norm_weight.data), nullptr,
                 static_cast<float*>(out.data), residual.nb[1] / 4, 0,
                 out.nb[1] / 4, tokens, streams, hidden, eps};
    pre_norm_kernel<false><<<std::min(tokens, 65535), 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void manifold_hc_post(const Tensor& block_output, const Tensor& post, const Tensor& comb,
                      std::int32_t streams, Tensor& residual, cudaStream_t stream) {
    const int hidden = hidden_size(residual, streams), tokens = residual.ne[1];
    matrix(residual, DType::FP32, residual.ne[0], tokens);
    matrix(block_output, DType::FP32, hidden, tokens);
    matrix(post, DType::FP32, streams, tokens);
    matrix(comb, DType::FP32, streams * streams, tokens);
    const auto elements = std::int64_t(hidden) * tokens;
    post_kernel<<<blocks(elements), 256, 0, stream>>>(
        static_cast<const float*>(block_output.data), static_cast<const float*>(post.data),
        static_cast<const float*>(comb.data), streams, hidden, elements,
        static_cast<float*>(residual.data));
    CUDA_CHECK(cudaGetLastError());
}

void manifold_hc_expand(const Tensor& input, std::int32_t streams, Tensor& residual,
                        cudaStream_t stream) {
    const int hidden = hidden_size(residual, streams), tokens = residual.ne[1];
    matrix(input, DType::FP32, hidden, tokens);
    matrix(residual, DType::FP32, residual.ne[0], tokens);
    const auto elements = std::int64_t(residual.ne[0]) * tokens;
    expand_kernel<<<blocks(elements), 256, 0, stream>>>(static_cast<const float*>(input.data),
                                                        streams, hidden, elements,
                                                        static_cast<float*>(residual.data));
    CUDA_CHECK(cudaGetLastError());
}

}

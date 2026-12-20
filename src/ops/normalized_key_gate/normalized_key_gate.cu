// Adapted from NInfer deepseek_v41/kernels.cu, Apache-2.0; see THIRD_PARTY_NOTICES.md.
#include "infernix/ops/normalized_key_gate.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace infernix::ops {
namespace {

void matrix(const Tensor& tensor, std::int64_t features, int tokens) {
    if (tensor.data == nullptr || tensor.dtype != DType::FP32 || features <= 0 ||
        features > std::numeric_limits<int>::max() || tokens <= 0 || tensor.ne[0] != features ||
        tensor.ne[1] != tokens || tensor.ne[2] != 1 || tensor.ne[3] != 1 || tensor.nb[0] != 4 ||
        tensor.nb[1] < features * 4 || tensor.nb[1] % 4 != 0 ||
        tensor.nb[1] > (std::numeric_limits<std::int64_t>::max() - features * 4) / tokens) {
        throw std::invalid_argument("normalized key gate: malformed FP32 matrix");
    }
}

__device__ double sum_block(double value, double* shared) {
    shared[threadIdx.x] = value;
    __syncthreads();
    for (int offset = 128; offset != 0; offset /= 2) {
        if (threadIdx.x < offset) { shared[threadIdx.x] += shared[threadIdx.x + offset]; }
        __syncthreads();
    }
    return shared[0];
}

struct Arguments {
    const float* keys_values;
    const float* weight;
    float* residual;
    std::int64_t key_pitch;
    std::int64_t residual_pitch;
    std::int64_t jobs;
    int streams;
    int hidden;
    float eps;
};

__global__ void gate_kernel(Arguments args) {
    __shared__ double shared[256];
    for (std::int64_t job = blockIdx.x; job < args.jobs; job += gridDim.x) {
        const auto token   = job / args.streams;
        const auto branch  = job % args.streams;
        const auto* key    = args.keys_values + token * args.key_pitch + branch * args.hidden;
        const auto* value  = args.keys_values + token * args.key_pitch + args.streams * args.hidden;
        const auto* weight = args.weight + branch * args.hidden;
        auto* residual     = args.residual + token * args.residual_pitch + branch * args.hidden;
        double dot = 0, residual_square = 0, key_square = 0;
        for (int feature = threadIdx.x; feature < args.hidden; feature += blockDim.x) {
            const double old         = residual[feature];
            const double rounded_key = __bfloat162float(__float2bfloat16_rn(key[feature]));
            dot += old * double(weight[feature]) * rounded_key;
            residual_square += old * old;
            key_square += rounded_key * rounded_key;
        }
        dot = sum_block(dot, shared);
        __syncthreads();
        residual_square = sum_block(residual_square, shared);
        __syncthreads();
        key_square = sum_block(key_square, shared);
        __syncthreads();
        const double normalized  = dot / sqrt(residual_square / args.hidden + args.eps) /
                                   sqrt(key_square / args.hidden + args.eps) /
                                   sqrt(double(args.hidden));
        const double signed_root = copysign(sqrt(fmax(fabs(normalized), 1e-6)), normalized);
        const float gate         = float(1.0 / (1.0 + exp(-signed_root)));
        for (int feature = threadIdx.x; feature < args.hidden; feature += blockDim.x) {
            const float rounded_value = __bfloat162float(__float2bfloat16_rn(value[feature]));
            residual[feature]         = fmaf(gate, rounded_value, residual[feature]);
        }
        __syncthreads();
    }
}

}

void normalized_key_gate(const Tensor& keys_values, const Tensor& weight, std::int32_t streams,
                         float eps, Tensor& residual, cudaStream_t stream) {
    if (streams < 1 || streams > 4 || residual.ne[0] <= 0 || residual.ne[0] % streams != 0 ||
        !std::isfinite(eps) || eps <= 0) {
        throw std::invalid_argument("normalized key gate: invalid streams, hidden size or epsilon");
    }
    const int hidden = residual.ne[0] / streams, tokens = residual.ne[1];
    matrix(residual, residual.ne[0], tokens);
    matrix(keys_values, std::int64_t(streams + 1) * hidden, tokens);
    matrix(weight, residual.ne[0], 1);
    const auto jobs = std::int64_t(tokens) * streams;
    Arguments args{static_cast<const float*>(keys_values.data),
                   static_cast<const float*>(weight.data),
                   static_cast<float*>(residual.data),
                   keys_values.nb[1] / 4,
                   residual.nb[1] / 4,
                   jobs,
                   streams,
                   hidden,
                   eps};
    gate_kernel<<<static_cast<int>(std::min<std::int64_t>(jobs, 65535)), 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

}

// Activation conventions adapted from NInfer deepseek_v41/kernels.cu, Apache-2.0.
#include "infernix/ops/block_float_round.h"

#include "core/device.h"
#include "ops/common/canonical_math.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace infernix::ops {
namespace {

void matrix(const Tensor& value, int width, int tokens) {
    if (value.data == nullptr || value.dtype != DType::BF16 || width <= 0 || tokens <= 0 ||
        value.ne[0] != width || value.ne[1] != tokens || value.ne[2] != 1 || value.ne[3] != 1 ||
        value.nb[0] != 2 || value.nb[1] < std::int64_t(width) * 2 || value.nb[1] % 2 != 0 ||
        value.nb[1] >
            (std::numeric_limits<std::int64_t>::max() - std::int64_t(width) * 2) / tokens) {
        throw std::invalid_argument("block float rounding: malformed BF16 matrix");
    }
}

__device__ float pow2_ceil(float value) {
    const auto bits     = __float_as_uint(value);
    const auto exponent = (bits >> 23) + std::uint32_t((bits & 0x7fffffU) != 0);
    return __uint_as_float(exponent << 23);
}

__global__ void round_kernel(const __nv_bfloat16* input, std::int64_t input_pitch,
                             __nv_bfloat16* out, std::int64_t output_pitch, int groups_per_token,
                             int group_size, std::int64_t jobs, BlockFloatRounding rounding) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (std::int64_t job = std::int64_t(blockIdx.x) * 4 + warp; job < jobs;
         job += std::int64_t(gridDim.x) * 4) {
        const auto token   = job / groups_per_token;
        const auto feature = job % groups_per_token * group_size + lane;
        const float value =
            lane < group_size ? __bfloat162float(input[token * input_pitch + feature]) : 0;
        const float maximum = warp_max(fabsf(value));
        float scale;
        if (rounding == BlockFloatRounding::E4M3_E8M0) {
            scale = pow2_ceil(canon::mul_rn(fmaxf(maximum, 1e-4F), 1.0F / 448.0F));
        } else if (rounding == BlockFloatRounding::E2M1_E8M0) {
            scale = pow2_ceil(canon::mul_rn(fmaxf(maximum, 6.0F * 0x1p-126F), 1.0F / 6.0F));
        } else {
            const float bounded =
                fminf(canon::div_rn(fmaxf(maximum, 6.0F * 0x1p-9F), 6.0F), 448.0F);
            scale = canon::e4m3_value(canon::e4m3_rn_satfinite(bounded));
        }
        if (lane < group_size) {
            const float normalized = canon::div_rn(value, scale);
            const float rounded =
                rounding == BlockFloatRounding::E4M3_E8M0
                    ? copysignf(canon::e4m3_value(canon::e4m3_rn_satfinite(fabsf(normalized))),
                                value)
                    : copysignf(0.5F * canon::e2m1_x2(canon::e2m1_rn_satfinite(fabsf(normalized))),
                                value);
            out[token * output_pitch + feature] =
                __float2bfloat16_rn(canon::mul_rn(rounded, scale));
        }
    }
}

}

void block_float_round(const Tensor& input, BlockFloatRounding rounding, Tensor& out,
                       cudaStream_t stream) {
    int group_size = 32;
    switch (rounding) {
    case BlockFloatRounding::E4M3_E8M0:
    case BlockFloatRounding::E2M1_E8M0:
        break;
    case BlockFloatRounding::E2M1_E4M3:
        group_size = 16;
        break;
    default:
        throw std::invalid_argument("block float rounding: unknown format");
    }
    const int width = input.ne[0], tokens = input.ne[1];
    matrix(input, width, tokens);
    matrix(out, width, tokens);
    if (width % group_size != 0) {
        throw std::invalid_argument("block float rounding: incomplete group");
    }
    const auto jobs   = std::int64_t(width / group_size) * tokens;
    const auto blocks = static_cast<int>(std::min<std::int64_t>((jobs + 3) / 4, 65535));
    round_kernel<<<blocks, 128, 0, stream>>>(static_cast<const __nv_bfloat16*>(input.data),
                                             input.nb[1] / 2, static_cast<__nv_bfloat16*>(out.data),
                                             out.nb[1] / 2, width / group_size, group_size, jobs,
                                             rounding);
    CUDA_CHECK(cudaGetLastError());
}

}

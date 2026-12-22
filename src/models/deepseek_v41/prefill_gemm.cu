// Multi-column canonical GGUF projection (prefill_gemm.h). Compiled with --fmad=false
// --ftz=false like gguf_dispatch.cu: the decode (decode_lane) and the lane chains must not be
// contracted, so that every output equals gguf::linear_dispatch bit for bit.
#include "models/deepseek_v41/prefill_gemm.h"

#include "core/device.h"
#include "ops/linear/gguf/blocks_cuda.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace infernix::models::deepseek_v41::prefill {
namespace {

constexpr int kRows = 16, kTokens = 16, kThreads = 256;

template <class Input>
__device__ __forceinline__ float activation(Input value) {
    if constexpr (std::is_same_v<Input, float>) {
        return value;
    } else {
        return __bfloat162float(value);
    }
}

// Four groups of 64 lanes. Smaller tiles leave some threads idle only
// during the final stores. The 64-lane arithmetic per output is unchanged.
template <class Input, int Rows = kRows, int Tokens = kTokens, bool Q5 = false>
__global__ void __launch_bounds__(kThreads)
    gemm_kernel(QType format, const unsigned char* __restrict__ encoded, const Input* __restrict__ input,
                float* __restrict__ out, int rows, int columns, int tokens, int bytes,
                int elements) {
    constexpr int rows_per_group = Rows / 4;
    static_assert(Rows * Tokens <= kThreads && Rows % 4 == 0);
    const int block_elements = Q5 ? 256 : elements;
    const int block_bytes = Q5 ? int(sizeof(block_q5_K)) : bytes;
    // Each z slice owns contiguous weight rows and a slice of each token.
    const auto input_pitch = std::size_t(columns) * (Q5 ? gridDim.z : 1);
    const auto output_pitch = std::size_t(rows) * (Q5 ? gridDim.z : 1);
    input += std::size_t(Q5 ? blockIdx.z : 0) * columns;
    out += std::size_t(Q5 ? blockIdx.z : 0) * rows;
    __shared__ float decoded[Rows][256];
    __shared__ float x[Tokens][256];
    __shared__ float halves[2][Rows][Tokens]; // [warp half][row][token]
    const int t = threadIdx.x, lane = t % 64, group = t / 64;
    const int row0 = blockIdx.x * Rows, token0 = blockIdx.y * Tokens;
    const auto row_bytes = static_cast<std::size_t>(columns / block_elements) * block_bytes;
    encoded += std::size_t(Q5 ? blockIdx.z : 0) * rows * row_bytes;
    float acc[rows_per_group][Tokens];
#pragma unroll
    for (int r = 0; r < rows_per_group; ++r) {
#pragma unroll
        for (int k = 0; k < Tokens; ++k) { acc[r][k] = 0.0F; }
    }
    for (int start = 0; start < columns; start += block_elements) {
        // decode the 16 rows' blocks (4 per group, decode_lane with this lane index)
#pragma unroll
        for (int r = 0; r < rows_per_group; ++r) {
            const int local = group * rows_per_group + r, row = row0 + local;
            if (row < rows) {
                const auto* source = encoded + std::size_t(row) * row_bytes +
                                     std::size_t(start / block_elements) * block_bytes;
                ::infernix::ops::gguf::device::decode_lane(
                    Q5 ? QType::GGUF_Q5_K : format, source, decoded[local], lane);
            } else if (lane < block_elements) {
                for (int value = lane; value < block_elements; value += 64) {
                    decoded[local][value] = 0.0F;
                }
            }
        }
        for (int i = t; i < Tokens * block_elements; i += kThreads) {
            const int k = i / block_elements, value = i % block_elements, token = token0 + k;
            x[k][value] = token < tokens
                              ? activation(input[std::size_t(token) * input_pitch + start + value])
                              : 0.0F;
        }
        __syncthreads();
        for (int value = lane; value < block_elements; value += 64) {
            float xv[Tokens];
#pragma unroll
            for (int k = 0; k < Tokens; ++k) { xv[k] = x[k][value]; }
#pragma unroll
            for (int r = 0; r < rows_per_group; ++r) {
                const float w = decoded[group * rows_per_group + r][value];
#pragma unroll
                for (int k = 0; k < Tokens; ++k) {
                    acc[r][k] = __fadd_rn(acc[r][k], __fmul_rn(w, xv[k]));
                }
            }
        }
        __syncthreads();
    }
    // linear_kernel's reduction: shfl_down 16..1 inside each 32-lane half, then half0 + half1
    const int half = lane / 32, in_half = lane % 32;
#pragma unroll
    for (int r = 0; r < rows_per_group; ++r) {
#pragma unroll
        for (int k = 0; k < Tokens; ++k) {
            float sum = acc[r][k];
            for (int offset = 16; offset; offset >>= 1) {
                sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
            }
            if (in_half == 0) { halves[half][group * rows_per_group + r][k] = sum; }
        }
    }
    __syncthreads();
    for (int i = t; i < Rows * Tokens; i += kThreads) {
        const int local = i / Tokens, k = i % Tokens, row = row0 + local, token = token0 + k;
        if (row < rows && token < tokens) {
            out[std::size_t(token) * output_pitch + row] = halves[0][local][k] + halves[1][local][k];
        }
    }
}

template <int rows, int tokens>
void launch_q5_tile(const Tensor& input, const Weight& weight, Tensor& out, int groups,
                    cudaStream_t stream) {
    const int n = weight.n / groups;
    const dim3 grid((n - 1) / rows + 1, (input.ne[1] - 1) / tokens + 1, groups);
    gemm_kernel<__nv_bfloat16, rows, tokens, true><<<grid, kThreads, 0, stream>>>(
        weight.qtype, static_cast<const unsigned char*>(weight.qdata),
        static_cast<const __nv_bfloat16*>(input.data), static_cast<float*>(out.data),
        n, weight.k, input.ne[1], sizeof(block_q5_K), 256);
    CUDA_CHECK(cudaGetLastError());
}

void launch_q5(const Tensor& input, const Weight& weight, Tensor& out, int groups,
               cudaStream_t stream) {
    // Process-wide benchmark selection. Keep the original 8x32 as control.
    enum class Tile { r8t32, r8t16, r16t16 };
    static const Tile tile = [] {
        const char* value = std::getenv("INFERNIX_DEEPSEEK_PREFILL_Q5_TILE");
        if (value && std::strcmp(value, "8x16") == 0) { return Tile::r8t16; }
        if (value && std::strcmp(value, "16x16") == 0) { return Tile::r16t16; }
        return Tile::r8t32;
    }();
    switch (tile) {
    case Tile::r8t16: return launch_q5_tile<8, 16>(input, weight, out, groups, stream);
    case Tile::r16t16: return launch_q5_tile<16, 16>(input, weight, out, groups, stream);
    case Tile::r8t32: return launch_q5_tile<8, 32>(input, weight, out, groups, stream);
    }
}

} // namespace

bool gguf_gemm(const Tensor& input, const Weight& weight, Tensor& out, cudaStream_t stream, bool wide_q5) {
    const auto block = gguf_block_shape(weight.qtype);
    if (!block.elements || block.elements > 256 || weight.layout != QuantLayout::GgufBlocks ||
        !weight.qdata || weight.scales || weight.qhigh || weight.n <= 0 || weight.k <= 0 ||
        weight.k % block.elements || !input.data || !out.data ||
        (input.dtype != DType::BF16 && input.dtype != DType::FP32) || out.dtype != DType::FP32 ||
        !input.is_contiguous() || !out.is_contiguous() || input.ne[0] != weight.k ||
        input.ne[1] <= 0 || input.ne[2] != 1 || input.ne[3] != 1 || out.ne[0] != weight.n ||
        out.ne[1] != input.ne[1] || out.ne[2] != 1 || out.ne[3] != 1 ||
        reinterpret_cast<std::uintptr_t>(weight.qdata) % (weight.qtype == QType::GGUF_Q5_K ? 4 : 2)) {
        return false;
    }
    const int tokens = input.ne[1];
    const dim3 grid((weight.n + kRows - 1) / kRows, (tokens + kTokens - 1) / kTokens);
    if (grid.y > 65535) { return false; }
    if (wide_q5 && input.dtype == DType::BF16 && weight.qtype == QType::GGUF_Q5_K &&
        tokens >= 32 && tokens % 32 == 0) {
        launch_q5(input, weight, out, 1, stream);
        return true;
    }
    const auto* encoded = static_cast<const unsigned char*>(weight.qdata);
    if (input.dtype == DType::BF16) {
        gemm_kernel<<<grid, kThreads, 0, stream>>>(
            weight.qtype, encoded, static_cast<const __nv_bfloat16*>(input.data),
            static_cast<float*>(out.data), weight.n, weight.k, tokens, block.bytes,
            block.elements);
    } else {
        gemm_kernel<<<grid, kThreads, 0, stream>>>(
            weight.qtype, encoded, static_cast<const float*>(input.data),
            static_cast<float*>(out.data), weight.n, weight.k, tokens, block.bytes,
            block.elements);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool grouped_output_a(const Tensor& input, const Weight& weight, Tensor& out,
                      cudaStream_t stream) {
    constexpr int groups = 8, rank = 1024, width = 4096;
    constexpr auto bytes = std::size_t(groups) * rank * (width / 256) * sizeof(block_q5_K);
    if (weight.qtype != QType::GGUF_Q5_K || weight.layout != QuantLayout::GgufBlocks ||
        weight.n != groups * rank || weight.k != width || weight.payload_bytes != bytes ||
        !weight.qdata || weight.scales || weight.qhigh ||
        reinterpret_cast<std::uintptr_t>(weight.qdata) % 4 ||
        !input.data || input.dtype != DType::BF16 || !input.is_contiguous() ||
        input.ne[0] != groups * width || input.ne[1] <= 0 || input.ne[1] > 128 ||
        input.ne[2] != 1 || input.ne[3] != 1 || !out.data || out.dtype != DType::FP32 ||
        !out.is_contiguous() || out.ne[0] != groups * rank || out.ne[1] != input.ne[1] ||
        out.ne[2] != 1 || out.ne[3] != 1) {
        return false;
    }
    launch_q5(input, weight, out, groups, stream);
    return true;
}

namespace {

constexpr int kDirectRows = 4, kDirectTokens = 16, kDirectThreads = 128;

template <class Input, class WeightValue>
__device__ __forceinline__ float widen(Input value) {
    if constexpr (std::is_same_v<Input, float>) {
        return value;
    } else {
        return __bfloat162float(value);
    }
}

// Thread t of the CTA is thread t of projection_kernel (direct_f32.cu) for each of the 4 x 16
// outputs of the tile: the same fmaf chain over columns t, t+128, ..., then block_reduce_sum<128>
// (shfl_down 16..1 per warp; warp sums s0..s3 reduced as (s0 + s2) + (s1 + s3)).
template <class Input, class WeightValue>
__global__ void __launch_bounds__(kDirectThreads)
    direct_kernel(const Input* __restrict__ input, std::int64_t input_pitch,
                  const WeightValue* __restrict__ weight, float* __restrict__ out, int rows,
                  int columns, int tokens) {
    __shared__ float sums[4][kDirectRows][kDirectTokens];
    const int t = threadIdx.x, row0 = blockIdx.x * kDirectRows, token0 = blockIdx.y * kDirectTokens;
    float acc[kDirectRows][kDirectTokens];
#pragma unroll
    for (int r = 0; r < kDirectRows; ++r) {
#pragma unroll
        for (int k = 0; k < kDirectTokens; ++k) { acc[r][k] = 0.0F; }
    }
    for (int column = t; column < columns; column += kDirectThreads) {
        float w[kDirectRows];
#pragma unroll
        for (int r = 0; r < kDirectRows; ++r) {
            const int row = min(row0 + r, rows - 1);
            w[r] = widen<WeightValue, WeightValue>(weight[std::int64_t(row) * columns + column]);
        }
#pragma unroll
        for (int k = 0; k < kDirectTokens; ++k) {
            const int token = min(token0 + k, tokens - 1);
            const float x = widen<Input, Input>(input[std::int64_t(token) * input_pitch + column]);
#pragma unroll
            for (int r = 0; r < kDirectRows; ++r) { acc[r][k] = fmaf(w[r], x, acc[r][k]); }
        }
    }
    const int lane = t & 31, warp = t >> 5;
#pragma unroll
    for (int r = 0; r < kDirectRows; ++r) {
#pragma unroll
        for (int k = 0; k < kDirectTokens; ++k) {
            float x = acc[r][k];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                x += __shfl_down_sync(0xFFFFFFFFU, x, offset);
            }
            if (lane == 0) { sums[warp][r][k] = x; }
        }
    }
    __syncthreads();
    if (t < kDirectRows * kDirectTokens) {
        const int r = t / kDirectTokens, k = t % kDirectTokens;
        const int row = row0 + r, token = token0 + k;
        if (row < rows && token < tokens) {
            out[std::int64_t(token) * rows + row] =
                (sums[0][r][k] + sums[2][r][k]) + (sums[1][r][k] + sums[3][r][k]);
        }
    }
}

} // namespace

bool direct_gemm(const Tensor& input, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const bool f32_weight = weight.qtype == QType::FP32, bf16_weight = weight.qtype == QType::BF16;
    if ((!f32_weight && !bf16_weight) || weight.layout != QuantLayout::Contiguous ||
        weight.ndim != 2 || weight.n < 1 || weight.k < 1 || !weight.qdata || weight.scales ||
        weight.qhigh || !input.data || !out.data || out.dtype != DType::FP32 ||
        (input.dtype != DType::FP32 && input.dtype != DType::BF16) ||
        (bf16_weight && input.dtype != DType::FP32) || input.ne[0] != weight.k ||
        input.ne[1] < 1 || input.ne[2] != 1 || input.ne[3] != 1 ||
        input.nb[0] != static_cast<std::int64_t>(dtype_size(input.dtype)) ||
        input.nb[1] % input.nb[0] || !out.is_contiguous() || out.ne[0] != weight.n ||
        out.ne[1] != input.ne[1] || out.ne[2] != 1 || out.ne[3] != 1) {
        return false;
    }
    const int tokens = input.ne[1];
    const dim3 grid((weight.n + kDirectRows - 1) / kDirectRows,
                    (tokens + kDirectTokens - 1) / kDirectTokens);
    if (grid.y > 65535) { return false; }
    const auto pitch = input.nb[1] / input.nb[0];
    auto* result = static_cast<float*>(out.data);
    if (bf16_weight) {
        direct_kernel<<<grid, kDirectThreads, 0, stream>>>(
            static_cast<const float*>(input.data), pitch,
            static_cast<const __nv_bfloat16*>(weight.qdata), result, weight.n, weight.k, tokens);
    } else if (input.dtype == DType::FP32) {
        direct_kernel<<<grid, kDirectThreads, 0, stream>>>(
            static_cast<const float*>(input.data), pitch, static_cast<const float*>(weight.qdata),
            result, weight.n, weight.k, tokens);
    } else {
        direct_kernel<<<grid, kDirectThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input.data), pitch,
            static_cast<const float*>(weight.qdata), result, weight.n, weight.k, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

}

#include "ops/gguf_decode_fast/projection.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

namespace infernix::ops::detail {
namespace {

constexpr int kRowsPerCta = 4;
constexpr int kThreadsPerRow = 64;

template <QType Format>
__device__ __forceinline__ float decode_value(const unsigned char* source, float delta,
                                              int group, int octet, int component) {
    unsigned sign_index;
    unsigned local_scale;
    unsigned magnitude;
    if constexpr (Format == QType::GGUF_IQ2_XS) {
        const auto* block = reinterpret_cast<const block_iq2_xs*>(source);
        const unsigned packed = block->qs[4 * group + octet];
        const auto grid = iq2xs_grid[packed & 511U];
        magnitude = static_cast<unsigned>((grid >> (8 * component)) & 255U);
        sign_index = packed >> 9;
        local_scale = (block->scales[group] >> (4 * (octet / 2))) & 15U;
    } else {
        const auto* block = reinterpret_cast<const block_iq3_xxs*>(source);
        const auto* words = reinterpret_cast<const std::uint16_t*>(block->qs + 64);
        const unsigned packed = unsigned(words[2 * group]) | (unsigned(words[2 * group + 1]) << 16);
        const auto grid = iq3xxs_grid[block->qs[8 * group + 2 * octet + component / 4]];
        magnitude = (grid >> (8 * (component % 4))) & 255U;
        sign_index = (packed >> (7 * octet)) & 127U;
        local_scale = packed >> 28;
    }
    const unsigned signs = sign_index | ((__popc(sign_index) & 1U) << 7);
    const float signed_code = static_cast<float>((signs & (1U << component))
                                                     ? -static_cast<int>(magnitude)
                                                     : static_cast<int>(magnitude));
    const float scaled = __fmul_rn(delta, 0.5F + static_cast<float>(local_scale));
    const float scale = __fmul_rn(scaled, Format == QType::GGUF_IQ2_XS ? 0.25F : 0.5F);
    return __fmul_rn(scale, signed_code);
}

template <QType Format>
__global__ void projection_kernel(const unsigned char* encoded, const __nv_bfloat16* input,
                                   float* output, int rows, int columns, std::int64_t jobs) {
    __shared__ float upper_warp[kRowsPerCta];
    const int row_in_cta = threadIdx.x / kThreadsPerRow;
    const int thread_in_row = threadIdx.x % kThreadsPerRow;
    const int lane = thread_in_row % 32;
    const int warp = thread_in_row / 32;
    const int octet = lane / 8;
    const int component = lane % 8;
    constexpr int block_bytes = Format == QType::GGUF_IQ2_XS ? 74 : 98;
    const std::size_t row_bytes = std::size_t(columns / 256) * block_bytes;
    const std::int64_t stride = std::int64_t(gridDim.x) * kRowsPerCta;
    for (std::int64_t base = std::int64_t(blockIdx.x) * kRowsPerCta; base < jobs;
         base += stride) {
        const auto job = base + row_in_cta;
        float sum = 0.0F;
        if (job < jobs) {
            const auto* source = encoded + std::size_t(job % rows) * row_bytes;
            const auto* activation = input + std::size_t(job / rows) * columns;
            for (int start = 0; start < columns; start += 256, source += block_bytes) {
                const float delta = __half2float(__ushort_as_half(
                    *reinterpret_cast<const std::uint16_t*>(source)));
#pragma unroll
                for (int quarter = 0; quarter < 4; ++quarter) {
                    const int group = warp + 2 * quarter;
                    const float decoded = decode_value<Format>(source, delta, group, octet, component);
                    const float value = __bfloat162float(
                        activation[start + thread_in_row + 64 * quarter]);
                    sum = __fadd_rn(sum, __fmul_rn(decoded, value));
                }
            }
        }
#pragma unroll
        for (int offset = 16; offset; offset >>= 1) {
            sum = __fadd_rn(sum, __shfl_down_sync(0xFFFFFFFFU, sum, offset));
        }
        if (warp == 1 && lane == 0) { upper_warp[row_in_cta] = sum; }
        __syncthreads();
        if (thread_in_row == 0 && job < jobs) {
            output[job] = __fadd_rn(sum, upper_warp[row_in_cta]);
        }
        if (base + stride < jobs) { __syncthreads(); }
    }
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(std::string("GGUF FP32 register projection: ") + message);
    }
}

struct Range {
    std::uintptr_t begin;
    std::uintptr_t end;
};

Range range(const void* pointer, std::uint64_t bytes) {
    const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
    require(pointer && bytes && bytes <= std::numeric_limits<std::uintptr_t>::max() - begin,
            "invalid or overflowing storage range");
    return {begin, begin + static_cast<std::uintptr_t>(bytes)};
}

bool disjoint(Range first, Range second) {
    return first.end <= second.begin || second.end <= first.begin;
}

void validate(const Tensor& input, const Weight& weight, const Tensor& output) {
    require(weight.n > 0 && weight.k > 0 && weight.k % 256 == 0,
            "positive N and whole-block K required");
    require(weight.layout == QuantLayout::GgufBlocks && !weight.scales && !weight.qhigh,
            "original contiguous embedded-scale GGUF blocks required");
    require(input.dtype == DType::BF16 && output.dtype == DType::FP32 && input.data && output.data,
            "BF16 input and FP32 output required");
    require(input.ne[0] == weight.k && input.ne[1] > 0 && input.ne[2] == 1 && input.ne[3] == 1 &&
                output.ne[0] == weight.n && output.ne[1] == input.ne[1] &&
                output.ne[2] == 1 && output.ne[3] == 1 &&
                input.is_contiguous() && output.is_contiguous(),
            "contiguous input [K,T] and output [N,T] required");
    require(reinterpret_cast<std::uintptr_t>(input.data) % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(output.data) % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(weight.qdata) % 2 == 0,
            "aligned operands required");
    const auto bytes = std::uint64_t(weight.n) * (weight.k / 256) *
                       gguf_block_shape(weight.qtype).bytes;
    const auto parent = range(weight.payload, weight.payload_bytes);
    const auto packed = range(weight.qdata, bytes);
    require(packed.begin >= parent.begin && packed.end <= parent.end,
            "qdata must be contained in payload");
    const auto activations = range(input.data, std::uint64_t(weight.k) * input.ne[1] * 2);
    const auto result = range(output.data, std::uint64_t(weight.n) * input.ne[1] * 4);
    require(disjoint(packed, activations) && disjoint(packed, result) &&
                disjoint(activations, result), "operands must be disjoint");
}

}

bool try_gguf_projection_fp32(const Tensor& input, const Weight& weight, Tensor& output,
                               cudaStream_t stream) {
    if (weight.qtype != QType::GGUF_IQ2_XS && weight.qtype != QType::GGUF_IQ3_XXS) { return false; }
    validate(input, weight, output);
    const auto jobs = std::int64_t(weight.n) * input.ne[1];
    const auto grid = static_cast<unsigned>(std::min<std::int64_t>(
        (jobs + kRowsPerCta - 1) / kRowsPerCta, 65535));
    const auto* encoded = static_cast<const unsigned char*>(weight.qdata);
    const auto* activations = static_cast<const __nv_bfloat16*>(input.data);
    auto* result = static_cast<float*>(output.data);
    if (weight.qtype == QType::GGUF_IQ2_XS) {
        projection_kernel<QType::GGUF_IQ2_XS><<<grid, kRowsPerCta * kThreadsPerRow, 0, stream>>>(
            encoded, activations, result, weight.n, weight.k, jobs);
    } else {
        projection_kernel<QType::GGUF_IQ3_XXS><<<grid, kRowsPerCta * kThreadsPerRow, 0, stream>>>(
            encoded, activations, result, weight.n, weight.k, jobs);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("GGUF FP32 register projection launch: ") +
                                 cudaGetErrorString(error));
    }
    return true;
}

}

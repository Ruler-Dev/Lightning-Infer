#include "ops/linear/gguf/gguf_dispatch.h"
#include "ops/linear/gguf/blocks_cuda.cuh"

#include <cuda_bf16.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace infernix::ops::gguf {
namespace {

__global__ void decode_kernel(QType format, const unsigned char* encoded, float* decoded,
                              std::size_t blocks, int block_bytes, int block_elements) {
    for (std::size_t block = blockIdx.x; block < blocks; block += gridDim.x) {
        device::decode_lane(format, encoded + block * block_bytes, decoded + block * block_elements,
                            threadIdx.x);
    }
}

template <class Input, class Output>
__global__ void linear_kernel(QType format, const unsigned char* encoded,
                              const Input* input, Output* output, int rows, int columns,
                              std::int64_t jobs, int block_bytes, int block_elements) {
    __shared__ float decoded[256];
    __shared__ float warp_sums[2];
    const auto lane      = static_cast<int>(threadIdx.x);
    const auto row_bytes = static_cast<std::size_t>(columns / block_elements) * block_bytes;
    for (std::int64_t job = blockIdx.x; job < jobs; job += gridDim.x) {
        const auto row         = job % rows;
        const auto token       = job / rows;
        const auto* source     = encoded + row * row_bytes;
        const auto* activation = input + token * columns;
        float sum              = 0.0F;
        for (int start = 0; start < columns; start += block_elements) {
            device::decode_lane(format, source, decoded, lane);
            __syncthreads();
            for (int value = lane; value < block_elements; value += 64) {
                if constexpr (std::is_same_v<Input, float>) {
                    sum += decoded[value] * activation[start + value];
                } else {
                    sum += decoded[value] * __bfloat162float(activation[start + value]);
                }
            }
            __syncthreads();
            source += block_bytes;
        }
        for (int offset = 16; offset; offset >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
        }
        if (lane % 32 == 0) { warp_sums[lane / 32] = sum; }
        __syncthreads();
        if (lane == 0) {
            const auto value = warp_sums[0] + warp_sums[1];
            if constexpr (std::is_same_v<Output, float>) {
                output[job] = value;
            } else {
                output[job] = __float2bfloat16_rn(value);
            }
        }
        __syncthreads();
    }
}

template <class Output>
__global__ void gather_kernel(QType format, const unsigned char* encoded, const int* ids,
                              Output* output, int rows, int columns, std::int64_t jobs,
                              int block_bytes, int block_elements) {
    __shared__ float decoded[256];
    const auto blocks_per_row = columns / block_elements;
    for (std::int64_t job = blockIdx.x; job < jobs; job += gridDim.x) {
        const auto token = job / blocks_per_row;
        const auto block = job % blocks_per_row;
        const auto row   = ids[token];
        if (row >= 0 && row < rows) {
            const auto source_block = static_cast<std::size_t>(row) * blocks_per_row + block;
            device::decode_lane(format, encoded + source_block * block_bytes, decoded, threadIdx.x);
        } else {
            for (int value = threadIdx.x; value < block_elements; value += 64) {
                decoded[value] = 0.0F;
            }
        }
        __syncthreads();
        for (int value = threadIdx.x; value < block_elements; value += 64) {
            if constexpr (std::is_same_v<Output, float>) {
                output[token * columns + block * block_elements + value] = decoded[value];
            } else {
                output[token * columns + block * block_elements + value] =
                    __float2bfloat16_rn(decoded[value]);
            }
        }
        __syncthreads();
    }
}

void validate_weight(const Weight& weight) {
    validate_matrix_shape(weight.qtype, weight.n, weight.k);
    const auto block = gguf_block_shape(weight.qtype);
    const auto bytes =
        static_cast<std::size_t>(weight.n) * (weight.k / block.elements) * block.bytes;
    const auto parent = reinterpret_cast<std::uintptr_t>(weight.payload);
    const auto begin  = reinterpret_cast<std::uintptr_t>(weight.qdata);
    if (weight.layout != QuantLayout::GgufBlocks || !weight.payload || !weight.qdata ||
        weight.scales || weight.qhigh || begin < parent || begin - parent > weight.payload_bytes ||
        bytes > weight.payload_bytes - (begin - parent) ||
        begin % (weight.qtype == QType::GGUF_Q5_K ? 4 : 2)) {
        throw std::invalid_argument(
            "GGUF operand requires original contiguous blocks with embedded scales");
    }
}

void check_launch() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("GGUF CUDA launch: ") + cudaGetErrorString(error));
    }
}

}

void validate_matrix_shape(QType format, std::int32_t rows, std::int32_t columns) {
    const auto block = gguf_block_shape(format);
    if (!block.elements || rows <= 0 || columns <= 0 || columns % block.elements) {
        throw std::invalid_argument("GGUF linear requires positive whole-block rows");
    }
}

void decode_blocks_cuda(QType format, const void* encoded, std::size_t bytes, float* decoded,
                        std::size_t values, cudaStream_t stream) {
    const auto block = gguf_block_shape(format);
    if (!block.elements || !encoded || !decoded || !bytes || bytes % block.bytes ||
        values % block.elements || values / block.elements != bytes / block.bytes ||
        reinterpret_cast<std::uintptr_t>(encoded) % (format == QType::GGUF_Q5_K ? 4 : 2)) {
        throw std::invalid_argument(
            "GGUF CUDA decode requires aligned whole blocks and exact output size");
    }
    const auto blocks = bytes / block.bytes;
    const auto grid   = static_cast<unsigned>(std::min<std::size_t>(blocks, 65535));
    decode_kernel<<<grid, 64, 0, stream>>>(format, static_cast<const unsigned char*>(encoded),
                                           decoded, blocks, block.bytes, block.elements);
    check_launch();
}

void linear_dispatch(const Tensor& input, const Weight& weight, Tensor& output,
                     cudaStream_t stream) {
    validate_weight(weight);
    const auto block = gguf_block_shape(weight.qtype);
    if (!input.data || !output.data || (input.dtype != DType::BF16 && input.dtype != DType::FP32) ||
        (input.dtype == DType::FP32 && output.dtype != DType::FP32) ||
        (output.dtype != DType::BF16 && output.dtype != DType::FP32) || !input.is_contiguous() ||
        !output.is_contiguous() || input.ne[0] != weight.k || input.ne[1] <= 0 ||
        input.ne[2] != 1 || input.ne[3] != 1 || output.ne[0] != weight.n ||
        output.ne[1] != input.ne[1] || output.ne[2] != 1 || output.ne[3] != 1 ||
        reinterpret_cast<std::uintptr_t>(input.data) % 16 ||
        reinterpret_cast<std::uintptr_t>(output.data) % 16) {
        throw std::invalid_argument(
            "GGUF projection requires aligned contiguous BF16/FP32 [K,T] and valid [N,T] output");
    }
    const auto jobs = static_cast<std::int64_t>(weight.n) * input.ne[1];
    const auto grid = static_cast<unsigned>(std::min<std::int64_t>(jobs, 65535));
    if (input.dtype == DType::FP32) {
        linear_kernel<<<grid, 64, 0, stream>>>(
            weight.qtype, static_cast<const unsigned char*>(weight.qdata),
            static_cast<const float*>(input.data), static_cast<float*>(output.data),
            weight.n, weight.k, jobs, block.bytes, block.elements);
    } else if (output.dtype == DType::FP32) {
        linear_kernel<<<grid, 64, 0, stream>>>(
            weight.qtype, static_cast<const unsigned char*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(input.data), static_cast<float*>(output.data),
            weight.n, weight.k, jobs, block.bytes, block.elements);
    } else {
        linear_kernel<<<grid, 64, 0, stream>>>(
            weight.qtype, static_cast<const unsigned char*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(input.data), static_cast<__nv_bfloat16*>(output.data),
            weight.n, weight.k, jobs, block.bytes, block.elements);
    }
    check_launch();
}

void gather_dispatch(const Tensor& ids, const Weight& weight, Tensor& output, cudaStream_t stream) {
    validate_weight(weight);
    if (ids.dtype != DType::I32 || ids.ne[0] <= 0 || ids.ne[1] != 1 || ids.ne[2] != 1 ||
        ids.ne[3] != 1 || (output.dtype != DType::BF16 && output.dtype != DType::FP32) ||
        output.ne[0] != weight.k || output.ne[1] != ids.ne[0] || output.ne[2] != 1 ||
        output.ne[3] != 1 || !ids.data || !output.data || !ids.is_contiguous() ||
        !output.is_contiguous()) {
        throw std::invalid_argument("GGUF gather requires contiguous I32 [T] and BF16/FP32 [K,T]");
    }
    const auto block = gguf_block_shape(weight.qtype);
    const auto jobs  = static_cast<std::int64_t>(ids.ne[0]) * (weight.k / block.elements);
    const auto grid  = static_cast<unsigned>(std::min<std::int64_t>(jobs, 65535));
    if (output.dtype == DType::FP32) {
        gather_kernel<<<grid, 64, 0, stream>>>(
            weight.qtype, static_cast<const unsigned char*>(weight.qdata),
            static_cast<const int*>(ids.data), static_cast<float*>(output.data), weight.n, weight.k,
            jobs, block.bytes, block.elements);
    } else {
        gather_kernel<<<grid, 64, 0, stream>>>(
            weight.qtype, static_cast<const unsigned char*>(weight.qdata),
            static_cast<const int*>(ids.data), static_cast<__nv_bfloat16*>(output.data), weight.n,
            weight.k, jobs, block.bytes, block.elements);
    }
    check_launch();
}

}

#include "ops/gguf_prefill/gguf_prefill.h"
#include "ops/linear/gguf/blocks_cuda.cuh"

#include <cuda_bf16.h>
#include <mma.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::ops::detail {
namespace {

bool supported(QType format) {
    switch (format) {
    case QType::GGUF_IQ1_M:
    case QType::GGUF_IQ2_XXS:
    case QType::GGUF_IQ2_XS:
    case QType::GGUF_Q5_K:
    case QType::GGUF_IQ2_S:
    case QType::GGUF_IQ3_XXS:
    case QType::GGUF_MXFP4:
    case QType::GGUF_Q6_K:
    case QType::GGUF_IQ3_S:
        return true;
    default:
        return false;
    }
}

std::size_t validate_weight(const Weight& weight, int slab_rows) {
    const auto block = gguf_block_shape(weight.qtype);
    if (!supported(weight.qtype) || weight.layout != QuantLayout::GgufBlocks || weight.ndim != 2 ||
        weight.n < 1 || weight.k < 1 || weight.k % block.elements || weight.shape[0] != weight.n ||
        weight.shape[1] != weight.k || slab_rows < 1 || !weight.payload || !weight.qdata ||
        weight.scales || weight.qhigh || weight.high_plane_bytes) {
        throw std::invalid_argument("GGUF prefill: invalid original-block matrix or slab size");
    }
    const auto bytes     = std::uint64_t(weight.n) * (weight.k / block.elements) * block.bytes;
    const auto parent    = reinterpret_cast<std::uintptr_t>(weight.payload);
    const auto begin     = reinterpret_cast<std::uintptr_t>(weight.qdata);
    const auto alignment = weight.qtype == QType::GGUF_MXFP4  ? 1U
                           : weight.qtype == QType::GGUF_Q5_K ? 4U
                                                              : 2U;
    if (begin % alignment || begin < parent || begin - parent > weight.payload_bytes ||
        bytes > weight.payload_bytes - (begin - parent)) {
        throw std::invalid_argument("GGUF prefill: matrix exceeds parent or is misaligned");
    }
    const auto capacity = std::uint64_t(std::min(slab_rows, weight.n)) * weight.k * sizeof(float);
    if (capacity > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("GGUF prefill: workspace size overflow");
    }
    return static_cast<std::size_t>(capacity);
}

std::size_t matrix_bytes(const Tensor& tensor, DType dtype, int width, int tokens) {
    const auto element_bytes = static_cast<std::int64_t>(dtype_size(dtype));
    if (!tensor.data || tensor.dtype != dtype || width < 1 || tokens < 1 || tensor.ne[0] != width ||
        tensor.ne[1] != tokens || tensor.ne[2] != 1 || tensor.ne[3] != 1 ||
        tensor.nb[0] != element_bytes || tensor.nb[1] < std::int64_t(width) * element_bytes ||
        tensor.nb[1] % element_bytes ||
        reinterpret_cast<std::uintptr_t>(tensor.data) % element_bytes ||
        tensor.nb[1] >
            (std::numeric_limits<std::int64_t>::max() - std::int64_t(width) * element_bytes) /
                std::max(tokens - 1, 1)) {
        throw std::invalid_argument("GGUF prefill: invalid tensor shape, pitch or alignment");
    }
    return static_cast<std::size_t>(std::int64_t(tokens - 1) * tensor.nb[1] +
                                    std::int64_t(width) * element_bytes);
}

bool overlaps(const void* first, std::size_t first_bytes, const void* second,
              std::size_t second_bytes) {
    const auto first_address  = reinterpret_cast<std::uintptr_t>(first);
    const auto second_address = reinterpret_cast<std::uintptr_t>(second);
    return first_address <= second_address ? second_address - first_address < first_bytes
                                           : first_address - second_address < second_bytes;
}

void check_launch() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("GGUF prefill launch: ") + cudaGetErrorString(error));
    }
}

__global__ void decode_slab(QType format, const unsigned char* packed, float* decoded,
                            std::int64_t blocks, int block_bytes, int block_elements) {
    for (std::int64_t block = blockIdx.x; block < blocks; block += gridDim.x) {
        gguf::device::decode_lane(format, packed + block * block_bytes,
                                  decoded + block * block_elements, threadIdx.x);
    }
}

__device__ bool tensor_safe(float value) {
    const auto bits     = __float_as_uint(value) & 0x7fffffffU;
    const auto exponent = bits >> 23;
    return bits == 0 || (exponent >= 87 && exponent <= 167);
}

__global__ void gemm_slab(const __nv_bfloat16* input, std::int64_t input_pitch,
                          const float* weights, float* output, std::int64_t output_pitch, int rows,
                          int columns, int tokens, int row_offset, std::int64_t tiles) {
    namespace wmma = nvcuda::wmma;
    __shared__ __align__(32) float activation[128];
    __shared__ __align__(32) float original_weight[128];
    __shared__ __align__(32) float tensor_activation[128];
    __shared__ __align__(32) float high[128];
    __shared__ __align__(32) float middle[128];
    __shared__ __align__(32) float low[128];
    __shared__ __align__(32) float result[256];
    const int lane       = threadIdx.x;
    const auto row_tiles = (std::int64_t(rows) + 15) / 16;
    for (std::int64_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const auto row_start   = (tile % row_tiles) * 16;
        const auto token_start = (tile / row_tiles) * 16;
        float totals[8]        = {};
        for (std::int64_t column_start = 0; column_start < columns; column_start += 8) {
            wmma::fragment<wmma::accumulator, 16, 16, 8, float> accumulator;
            wmma::fill_fragment(accumulator, 0.0F);
            bool safe = true;
            for (int index = lane; index < 128; index += 32) {
                const auto column = column_start + index % 8;
                const auto token  = token_start + index / 8;
                const auto row    = row_start + index / 8;
                const float input_value =
                    token < tokens ? __bfloat162float(input[token * input_pitch + column]) : 0.0F;
                const float weight_value = row < rows ? weights[row * columns + column] : 0.0F;
                activation[index]        = input_value;
                original_weight[index]   = weight_value;
                high[index]              = tensor_safe(weight_value) ? weight_value : 0.0F;
                tensor_activation[index] = tensor_safe(input_value) ? input_value : 0.0F;
                safe = safe && tensor_safe(input_value) && tensor_safe(weight_value);
            }
            const bool needs_wide = !__all_sync(0xffffffffU, safe);
            __syncwarp();
            {
                for (int index = lane; index < 128; index += 32) {
                    const float weight_value = high[index];
                    const float first =
                        __uint_as_float(__float_as_uint(weight_value) & 0xffffe000U);
                    const float residual = __fsub_rn(weight_value, first);
                    const float second   = __uint_as_float(__float_as_uint(residual) & 0xffffe000U);
                    const float third    = __fsub_rn(residual, second);
                    tensor_activation[index] = wmma::__float_to_tf32(tensor_activation[index]);
                    high[index]              = wmma::__float_to_tf32(first);
                    middle[index]            = wmma::__float_to_tf32(second);
                    low[index]               = wmma::__float_to_tf32(third);
                }
                __syncwarp();
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major>
                    operand_a;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major>
                    operand_b;
                wmma::load_matrix_sync(operand_a, tensor_activation, 8);
                wmma::load_matrix_sync(operand_b, high, 8);
                wmma::mma_sync(accumulator, operand_a, operand_b, accumulator);
                wmma::load_matrix_sync(operand_b, middle, 8);
                wmma::mma_sync(accumulator, operand_a, operand_b, accumulator);
                wmma::load_matrix_sync(operand_b, low, 8);
                wmma::mma_sync(accumulator, operand_a, operand_b, accumulator);
            }
            wmma::store_matrix_sync(result, accumulator, 16, wmma::mem_row_major);
            __syncwarp();
#pragma unroll
            for (int slot = 0; slot < 8; ++slot) {
                const int index = lane + 32 * slot;
                float sum       = __fadd_rn(totals[slot], result[index]);
                if (needs_wide) {
                    for (int column = 0; column < 8; ++column) {
                        const float input_value  = activation[(index / 16) * 8 + column];
                        const float weight_value = original_weight[(index % 16) * 8 + column];
                        if (!tensor_safe(input_value) || !tensor_safe(weight_value)) {
                            sum = __fmaf_rn(input_value, weight_value, sum);
                        }
                    }
                }
                totals[slot] = sum;
            }
            __syncwarp();
        }
#pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const int index  = lane + 32 * slot;
            const auto token = token_start + index / 16;
            const auto row   = row_start + index % 16;
            if (token < tokens && row < rows) {
                output[token * output_pitch + row_offset + row] = totals[slot];
            }
        }
        __syncwarp();
    }
}

} // namespace

std::size_t gguf_prefill_workspace_bytes(const Weight& weight, int slab_rows) {
    return validate_weight(weight, slab_rows);
}

void gguf_prefill(const Tensor& input, const Weight& weight, Tensor& out, void* workspace,
                  std::size_t workspace_bytes, cudaStream_t stream, int slab_rows) {
    const auto required     = validate_weight(weight, slab_rows);
    const auto input_bytes  = matrix_bytes(input, DType::BF16, weight.k, input.ne[1]);
    const auto output_bytes = matrix_bytes(out, DType::FP32, weight.n, input.ne[1]);
    const auto block        = gguf_block_shape(weight.qtype);
    const auto weight_bytes = std::size_t(weight.n) * (weight.k / block.elements) * block.bytes;
    if (!workspace || reinterpret_cast<std::uintptr_t>(workspace) % 256 ||
        workspace_bytes < required || overlaps(input.data, input_bytes, out.data, output_bytes) ||
        overlaps(input.data, input_bytes, weight.qdata, weight_bytes) ||
        overlaps(out.data, output_bytes, weight.qdata, weight_bytes) ||
        overlaps(workspace, required, input.data, input_bytes) ||
        overlaps(workspace, required, out.data, output_bytes) ||
        overlaps(workspace, required, weight.qdata, weight_bytes)) {
        throw std::invalid_argument(
            "GGUF prefill: insufficient/misaligned scratch or aliased operands");
    }
    const auto step = std::min(slab_rows, weight.n);
    for (std::int64_t row = 0; row < weight.n; row += step) {
        const auto rows   = static_cast<int>(std::min<std::int64_t>(step, weight.n - row));
        const auto blocks = std::int64_t(rows) * (weight.k / block.elements);
        const auto tiles =
            ((std::int64_t(rows) + 15) / 16) * ((std::int64_t(input.ne[1]) + 15) / 16);
        decode_slab<<<static_cast<unsigned>(std::min<std::int64_t>(blocks, 65535)), 64, 0,
                      stream>>>(weight.qtype,
                                static_cast<const unsigned char*>(weight.qdata) +
                                    row * (weight.k / block.elements) * block.bytes,
                                static_cast<float*>(workspace), blocks, block.bytes,
                                block.elements);
        check_launch();
        gemm_slab<<<static_cast<unsigned>(std::min<std::int64_t>(tiles, 65535)), 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input.data), input.nb[1] / 2,
            static_cast<const float*>(workspace), static_cast<float*>(out.data), out.nb[1] / 4,
            rows, weight.k, input.ne[1], static_cast<int>(row), tiles);
        check_launch();
    }
}

} // namespace infernix::ops::detail

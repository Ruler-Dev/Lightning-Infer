#include "ops/gguf_decode_fast/projection.h"
#include "ops/gguf_decode_fast/gemv_v2.h"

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

__device__ __forceinline__ unsigned wire_word(const unsigned char* source) {
    return unsigned(source[0]) | (unsigned(source[1]) << 8);
}

__device__ __forceinline__ float half_value(unsigned bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

// Activation widening: BF16 exactly to FP32, FP32 as is (gguf::linear_kernel's two inputs).
__device__ __forceinline__ float input_value(const __nv_bfloat16* input, std::size_t index) {
    return __bfloat162float(input[index]);
}

__device__ __forceinline__ float input_value(const float* input, std::size_t index) {
    return input[index];
}

template <QType Format>
__device__ __forceinline__ float decode_value(const unsigned char* source, int column) {
    const int group = column / 32;
    const int octet = (column / 8) % 4;
    const int component = column % 8;
    if constexpr (Format == QType::GGUF_Q8_0) {
        const auto* codes = reinterpret_cast<const std::int8_t*>(source + 2);
        return __fmul_rn(half_value(wire_word(source)), static_cast<float>(codes[column]));
    } else if constexpr (Format == QType::GGUF_IQ1_M) {
        const unsigned scale_bits = (wire_word(source + 48) >> 12) |
                                   ((wire_word(source + 50) >> 8) & 0xF0U) |
                                   ((wire_word(source + 52) >> 4) & 0xF00U) |
                                   (wire_word(source + 54) & 0xF000U);
        const int subblock = column / 16;
        const unsigned local = (wire_word(source + 48 + 2 * (subblock / 4)) >>
                                (3 * (subblock % 4))) & 7U;
        const unsigned high = (source[32 + column / 16] >> (4 * ((column / 8) % 2))) & 15U;
        const unsigned grid = iq1s_grid_gpu[source[column / 8] | ((high & 7U) << 8)];
        const int code = int((grid >> (8 * (component % 4) + 4 * (component / 4))) & 15U) - 1;
        const float scale = __fmul_rn(half_value(scale_bits), float(2 * local + 1));
        const float shifted = __fadd_rn(float(code), high & 8U ? -0.125F : 0.125F);
        return __fmul_rn(scale, shifted);
    } else if constexpr (Format == QType::GGUF_Q5_K) {
        const int subgroup = column / 32;
        const auto* scales = source + 4;
        const unsigned scale = subgroup < 4 ? scales[subgroup] & 63U :
            (scales[subgroup + 4] & 15U) | ((scales[subgroup - 4] >> 6) << 4);
        const unsigned minimum = subgroup < 4 ? scales[subgroup + 4] & 63U :
            (scales[subgroup + 4] >> 4) | ((scales[subgroup] >> 6) << 4);
        const unsigned packed = source[48 + 32 * (column / 64) + column % 32];
        const unsigned code = ((packed >> (4 * (subgroup % 2))) & 15U) |
                              (((source[16 + column % 32] >> subgroup) & 1U) << 4);
        const float scaled = __fmul_rn(half_value(wire_word(source)), float(scale));
        const float bias = __fmul_rn(half_value(wire_word(source + 2)), float(minimum));
        return __fsub_rn(__fmul_rn(scaled, float(code)), bias);
    } else if constexpr (Format == QType::GGUF_Q6_K) {
        // dequantize_q6_K: (d * int8 scale) * (6-bit code - 32); ql at 0, qh at 128,
        // scales at 192, d at 208.
        const int half_block = column / 128;
        const int quarter = (column % 128) / 32;
        const int position = column % 32;
        const unsigned low = source[64 * half_block + position + 32 * (quarter % 2)];
        const unsigned high = source[128 + 32 * half_block + position];
        const int code = int(((quarter < 2 ? low : low >> 4) & 15U) |
                             (((high >> (2 * quarter)) & 3U) << 4)) - 32;
        const int scale = static_cast<std::int8_t>(
            source[192 + 8 * half_block + position / 16 + 2 * quarter]);
        const float scaled = __fmul_rn(half_value(wire_word(source + 208)), float(scale));
        return __fmul_rn(scaled, float(code));
    } else if constexpr (Format == QType::GGUF_IQ3_S) {
        // dequantize_iq3_s: ((d * (1 + 2 * nibble)) * grid) * sign; qs at 2, qh at 66,
        // signs at 74, scales at 106.
        const unsigned high = (source[66 + group] >> (2 * octet + component / 4)) & 1U;
        const unsigned index = source[2 + 8 * group + 2 * octet + component / 4] | (high << 8);
        const unsigned magnitude = (iq3s_grid[index] >> (8 * (component % 4))) & 255U;
        const unsigned local = (source[106 + group / 2] >> (4 * (group % 2))) & 15U;
        const float scale = __fmul_rn(half_value(wire_word(source)), float(int(1 + 2 * local)));
        const float value = __fmul_rn(scale, float(magnitude));
        return __fmul_rn(value, (source[74 + 4 * group + octet] >> component) & 1U ? -1.0F : 1.0F);
    } else if constexpr (Format == QType::GGUF_MXFP4) {
        const unsigned exponent = source[0];
        const unsigned bits = exponent < 2 ? 0x00200000U << exponent : (exponent - 1) << 23;
        const unsigned code = (source[1 + column % 16] >> (4 * (column / 16))) & 15U;
        return __fmul_rn(__uint_as_float(bits), float(kvalues_mxfp4[code]));
    } else {
        unsigned sign_index;
        unsigned local_scale;
        unsigned magnitude;
        unsigned signs;
        if constexpr (Format == QType::GGUF_IQ2_XS) {
            const auto* block = reinterpret_cast<const block_iq2_xs*>(source);
            const unsigned packed = block->qs[4 * group + octet];
            const auto grid = iq2xs_grid[packed & 511U];
            magnitude = static_cast<unsigned>((grid >> (8 * component)) & 255U);
            sign_index = packed >> 9;
            local_scale = (block->scales[group] >> (4 * (octet / 2))) & 15U;
        } else if constexpr (Format == QType::GGUF_IQ2_XXS) {
            const auto* codes = source + 2 + 8 * group;
            const unsigned packed = wire_word(codes + 4) | (wire_word(codes + 6) << 16);
            const auto grid = iq2xxs_grid[codes[octet]];
            magnitude = static_cast<unsigned>((grid >> (8 * component)) & 255U);
            sign_index = (packed >> (7 * octet)) & 127U;
            local_scale = packed >> 28;
        } else if constexpr (Format == QType::GGUF_IQ2_S) {
            const unsigned index = source[2 + column / 8] |
                                   (((source[66 + group] >> (2 * octet)) & 3U) << 8);
            const auto grid = iq2s_grid[index];
            magnitude = static_cast<unsigned>((grid >> (8 * component)) & 255U);
            signs = source[34 + column / 8];
            local_scale = (source[74 + group] >> (4 * (octet / 2))) & 15U;
        } else {
            const auto* block = reinterpret_cast<const block_iq3_xxs*>(source);
            const auto* words = reinterpret_cast<const std::uint16_t*>(block->qs + 64);
            const unsigned packed = unsigned(words[2 * group]) | (unsigned(words[2 * group + 1]) << 16);
            const auto grid = iq3xxs_grid[block->qs[8 * group + 2 * octet + component / 4]];
            magnitude = (grid >> (8 * (component % 4))) & 255U;
            sign_index = (packed >> (7 * octet)) & 127U;
            local_scale = packed >> 28;
        }
        if constexpr (Format != QType::GGUF_IQ2_S) {
            signs = sign_index | ((__popc(sign_index) & 1U) << 7);
        }
        const float signed_code = static_cast<float>((signs & (1U << component))
                                                         ? -static_cast<int>(magnitude)
                                                         : static_cast<int>(magnitude));
        const float scaled = __fmul_rn(half_value(wire_word(source)), 0.5F + float(local_scale));
        const float scale = __fmul_rn(scaled, Format == QType::GGUF_IQ3_XXS ? 0.5F : 0.25F);
        return __fmul_rn(scale, signed_code);
    }
}

template <QType Format, int BlockElements, int BlockBytes, bool Grouped = false,
          class Input = __nv_bfloat16>
__global__ void projection_kernel(const unsigned char* encoded, const Input* input,
                                   float* output, int rows, int columns, std::int64_t jobs) {
    __shared__ float upper_warp[kRowsPerCta];
    const int row_in_cta = threadIdx.x / kThreadsPerRow;
    const int thread_in_row = threadIdx.x % kThreadsPerRow;
    const int lane = thread_in_row % 32;
    const int warp = thread_in_row / 32;
    constexpr int block_bytes = BlockBytes;
    constexpr int block_elements = BlockElements;
    const std::size_t row_bytes = std::size_t(columns / block_elements) * block_bytes;
    const std::int64_t stride = std::int64_t(gridDim.x) * kRowsPerCta;
    for (std::int64_t base = std::int64_t(blockIdx.x) * kRowsPerCta; base < jobs;
         base += stride) {
        const auto job = base + row_in_cta;
        float sum = 0.0F;
        if (job < jobs) {
            const auto* source = encoded + std::size_t(Grouped ? job : job % rows) * row_bytes;
            const auto* activation = input + std::size_t(job / rows) * columns;
            for (int start = 0; start < columns; start += block_elements, source += block_bytes) {
#pragma unroll
                for (int column = thread_in_row; column < block_elements; column += 64) {
                    const float decoded = decode_value<Format>(source, column);
                    const float value = input_value(activation, std::size_t(start + column));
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

template <QType Format, int Tokens, int BlockElements, int BlockBytes, class Input>
__global__ void projection_columns_kernel(const unsigned char* encoded, const Input* input,
                                          float* output, int rows, int columns) {
    __shared__ float upper_warp[kRowsPerCta][Tokens];
    const int row_in_cta        = threadIdx.x / kThreadsPerRow;
    const int thread_in_row     = threadIdx.x % kThreadsPerRow;
    const int lane              = thread_in_row % 32;
    const int warp              = thread_in_row / 32;
    const std::size_t row_bytes = std::size_t(columns / BlockElements) * BlockBytes;
    const std::int64_t stride   = std::int64_t(gridDim.x) * kRowsPerCta;
    for (std::int64_t base = std::int64_t(blockIdx.x) * kRowsPerCta; base < rows; base += stride) {
        const auto row     = base + row_in_cta;
        float sums[Tokens] = {};
        if (row < rows) {
            const auto* source = encoded + std::size_t(row) * row_bytes;
            for (int start = 0; start < columns; start += BlockElements, source += BlockBytes) {
#pragma unroll
                for (int column = thread_in_row; column < BlockElements; column += kThreadsPerRow) {
                    const float decoded = decode_value<Format>(source, column);
#pragma unroll
                    for (int token = 0; token < Tokens; ++token) {
                        const float value =
                            input_value(input, std::size_t(token) * columns + start + column);
                        sums[token] = __fadd_rn(sums[token], __fmul_rn(decoded, value));
                    }
                }
            }
        }
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
#pragma unroll
            for (int offset = 16; offset; offset >>= 1) {
                sums[token] =
                    __fadd_rn(sums[token], __shfl_down_sync(0xFFFFFFFFU, sums[token], offset));
            }
            if (warp == 1 && lane == 0) { upper_warp[row_in_cta][token] = sums[token]; }
        }
        __syncthreads();
        if (thread_in_row == 0 && row < rows) {
#pragma unroll
            for (int token = 0; token < Tokens; ++token) {
                output[std::size_t(token) * rows + row] =
                    __fadd_rn(sums[token], upper_warp[row_in_cta][token]);
            }
        }
        if (base + stride < rows) { __syncthreads(); }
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

void validate(const Tensor& input, const Weight& weight, const Tensor& output,
              DType input_type = DType::BF16) {
    const auto block = gguf_block_shape(weight.qtype);
    require(weight.n > 0 && weight.k > 0 && weight.k % block.elements == 0,
            "positive N and whole-block K required");
    require(weight.layout == QuantLayout::GgufBlocks && !weight.scales && !weight.qhigh,
            "original contiguous embedded-scale GGUF blocks required");
    require(input.dtype == input_type && output.dtype == DType::FP32 && input.data && output.data,
            input_type == DType::BF16 ? "BF16 input and FP32 output required"
                                      : "FP32 input and FP32 output required");
    require(input.ne[0] == weight.k && input.ne[1] > 0 && input.ne[2] == 1 && input.ne[3] == 1 &&
                output.ne[0] == weight.n && output.ne[1] == input.ne[1] &&
                output.ne[2] == 1 && output.ne[3] == 1 &&
                input.is_contiguous() && output.is_contiguous(),
            "contiguous input [K,T] and output [N,T] required");
    require(reinterpret_cast<std::uintptr_t>(input.data) % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(output.data) % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(weight.qdata) %
                    (weight.qtype == QType::GGUF_Q5_K ? 4 : 2) == 0,
            "aligned operands required");
    const auto bytes = std::uint64_t(weight.n) * (weight.k / block.elements) * block.bytes;
    const auto parent = range(weight.payload, weight.payload_bytes);
    const auto packed = range(weight.qdata, bytes);
    require(packed.begin >= parent.begin && packed.end <= parent.end,
            "qdata must be contained in payload");
    const auto activations = range(input.data, std::uint64_t(weight.k) * input.ne[1] *
                                                   (input_type == DType::FP32 ? 4 : 2));
    const auto result = range(output.data, std::uint64_t(weight.n) * input.ne[1] * 4);
    require(disjoint(packed, activations) && disjoint(packed, result) &&
                disjoint(activations, result), "operands must be disjoint");
}

}

bool try_gguf_grouped_projection_fp32(const Tensor& input, const Weight& weight, Tensor& output,
                                      int groups, cudaStream_t stream, bool use_gemv_v2) {
    if (weight.qtype != QType::GGUF_Q5_K) { return false; }
    require(groups == 8 && weight.n == 8 * 1024 && weight.k == 4096,
            "grouped output_a requires groups=8, weight [8192,4096]");
    require(input.ne[1] == groups && output.ne[0] == 1024 && output.ne[1] == groups,
            "grouped output_a requires input [4096,8] and output [1024,8]");
    auto group_weight = weight;
    group_weight.n = 1024;
    validate(input, group_weight, output);
    constexpr auto block = gguf_block_shape(QType::GGUF_Q5_K);
    constexpr std::uint64_t bytes = std::uint64_t(8 * 1024) * (4096 / block.elements) * block.bytes;
    const auto parent = range(weight.payload, weight.payload_bytes);
    const auto packed = range(weight.qdata, bytes);
    require(packed.begin >= parent.begin && packed.end <= parent.end,
            "entire grouped qdata must be contained in payload");
    require(disjoint(packed, range(input.data, std::uint64_t(4096) * 8 * 2)) &&
                disjoint(packed, range(output.data, std::uint64_t(1024) * 8 * 4)),
            "entire grouped weight must be disjoint from activations and output");
    if (use_gemv_v2 && gguf_gemv_v2_mode() != GemvV2Mode::Off) {
        // GEMV v2: the 8 groups as 8 problems of one launch (bitwise the per-group results).
        const std::size_t group_bytes = std::size_t(1024) * (4096 / block.elements) * block.bytes;
        Weight parts[8];
        Tensor inputs[8], outputs[8];
        GgufGemvProblem problems[8];
        for (int group = 0; group < 8; ++group) {
            parts[group]       = group_weight;
            parts[group].qdata = static_cast<const unsigned char*>(weight.qdata) + group * group_bytes;
            inputs[group]  = Tensor(static_cast<std::uint16_t*>(input.data) + group * 4096,
                                    DType::BF16, {4096, 1});
            outputs[group] = Tensor(static_cast<float*>(output.data) + group * 1024, DType::FP32,
                                    {1024, 1});
            problems[group] = {&parts[group], &inputs[group], &outputs[group]};
        }
        if (try_gguf_gemv_v2_grouped(problems, stream)) { return true; }
    }
    projection_kernel<QType::GGUF_Q5_K, block.elements, block.bytes, true>
        <<<8 * 1024 / kRowsPerCta, kRowsPerCta * kThreadsPerRow, 0, stream>>>(
            static_cast<const unsigned char*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(input.data), static_cast<float*>(output.data),
            1024, 4096, 8 * 1024);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("GGUF grouped FP32 projection launch: ") +
                                 cudaGetErrorString(error));
    }
    return true;
}

namespace {

// One launch of the kernels above for x of either input type (no validation).
template <class Input>
void launch_projection(const Input* activations, const Tensor& input, const Weight& weight,
                       Tensor& output, cudaStream_t stream) {
    const auto jobs = std::int64_t(weight.n) * input.ne[1];
    const auto grid = static_cast<unsigned>(std::min<std::int64_t>(
        (jobs + kRowsPerCta - 1) / kRowsPerCta, 65535));
    const auto* encoded = static_cast<const unsigned char*>(weight.qdata);
    auto* result = static_cast<float*>(output.data);
    const auto launch       = [&]<QType Format>() {
        const auto columns_grid   = static_cast<unsigned>(std::min<std::int64_t>(
            (std::int64_t(weight.n) + kRowsPerCta - 1) / kRowsPerCta, 65535));
        const auto launch_columns = [&]<int Tokens>() {
            projection_columns_kernel<Format, Tokens, gguf_block_shape(Format).elements,
                                      gguf_block_shape(Format).bytes>
                <<<columns_grid, kRowsPerCta * kThreadsPerRow, 0, stream>>>(
                    encoded, activations, result, weight.n, weight.k);
        };
        switch (input.ne[1]) {
        case 1:
            break;
        case 2:
            launch_columns.template operator()<2>();
            return;
        case 3:
            launch_columns.template operator()<3>();
            return;
        case 4:
            launch_columns.template operator()<4>();
            return;
        case 5:
            launch_columns.template operator()<5>();
            return;
        case 6:
            launch_columns.template operator()<6>();
            return;
        default:
            break;
        }
        projection_kernel<Format, gguf_block_shape(Format).elements, gguf_block_shape(Format).bytes>
            <<<grid, kRowsPerCta * kThreadsPerRow, 0, stream>>>(
            encoded, activations, result, weight.n, weight.k, jobs);
    };
    switch (weight.qtype) {
    case QType::GGUF_Q8_0: launch.template operator()<QType::GGUF_Q8_0>(); break;
    case QType::GGUF_IQ1_M: launch.template operator()<QType::GGUF_IQ1_M>(); break;
    case QType::GGUF_IQ2_XXS: launch.template operator()<QType::GGUF_IQ2_XXS>(); break;
    case QType::GGUF_IQ2_XS: launch.template operator()<QType::GGUF_IQ2_XS>(); break;
    case QType::GGUF_IQ2_S: launch.template operator()<QType::GGUF_IQ2_S>(); break;
    case QType::GGUF_IQ3_XXS: launch.template operator()<QType::GGUF_IQ3_XXS>(); break;
    case QType::GGUF_Q5_K: launch.template operator()<QType::GGUF_Q5_K>(); break;
    case QType::GGUF_Q6_K: launch.template operator()<QType::GGUF_Q6_K>(); break;
    case QType::GGUF_IQ3_S: launch.template operator()<QType::GGUF_IQ3_S>(); break;
    case QType::GGUF_MXFP4: launch.template operator()<QType::GGUF_MXFP4>(); break;
    default: break;
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("GGUF FP32 register projection launch: ") +
                                 cudaGetErrorString(error));
    }
}

}

bool try_gguf_projection_fp32(const Tensor& input, const Weight& weight, Tensor& output,
                              cudaStream_t stream, bool use_gemv_v2) {
    switch (weight.qtype) {
    case QType::GGUF_Q8_0:
    case QType::GGUF_IQ1_M:
    case QType::GGUF_IQ2_XXS:
    case QType::GGUF_IQ2_XS:
    case QType::GGUF_IQ2_S:
    case QType::GGUF_IQ3_XXS:
    case QType::GGUF_Q5_K:
    case QType::GGUF_Q6_K:
    case QType::GGUF_IQ3_S:
    case QType::GGUF_MXFP4: break;
    default: return false;
    }
    validate(input, weight, output);
    // GEMV v2 (INFERNIX_DEEPSEEK_GEMV_V2): bitwise-identical T=1 path for IQ2_XXS, IQ2_XS,
    // IQ1_M, Q5_K and Q8_0; anything it does not serve keeps the kernels below.
    if (use_gemv_v2 && input.ne[1] == 1 && gguf_gemv_v2_mode() != GemvV2Mode::Off &&
        try_gguf_gemv_v2(input, weight, output, stream)) {
        return true;
    }
    launch_projection(static_cast<const __nv_bfloat16*>(input.data), input, weight, output, stream);
    return true;
}

bool try_gguf_projection_fp32_float_input(const Tensor& input, const Weight& weight,
                                          Tensor& output, cudaStream_t stream) {
    switch (weight.qtype) {
    case QType::GGUF_Q8_0:
    case QType::GGUF_IQ1_M:
    case QType::GGUF_IQ2_XXS:
    case QType::GGUF_IQ2_XS:
    case QType::GGUF_IQ2_S:
    case QType::GGUF_IQ3_XXS:
    case QType::GGUF_Q5_K:
    case QType::GGUF_Q6_K:
    case QType::GGUF_IQ3_S:
    case QType::GGUF_MXFP4: break;
    default: return false;
    }
    validate(input, weight, output, DType::FP32);
    launch_projection(static_cast<const float*>(input.data), input, weight, output, stream);
    return true;
}
}

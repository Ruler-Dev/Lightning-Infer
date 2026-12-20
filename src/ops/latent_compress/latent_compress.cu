// Pool/RMS mathematics adapted from NInfer deepseek_v41/kernels.cu, Apache-2.0.
#include "infernix/ops/latent_compress.h"

#include "core/device.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace infernix::ops {
namespace {

void matrix(const Tensor& value, DType dtype, int width, int tokens) {
    const auto bytes     = std::int64_t(dtype == DType::BF16 ? 2 : 4);
    const auto row_bytes = std::int64_t(width) * bytes;
    if (value.data == nullptr || value.dtype != dtype || width <= 0 || tokens <= 0 ||
        value.ne[0] != width || value.ne[1] != tokens || value.ne[2] != 1 || value.ne[3] != 1 ||
        value.nb[0] != bytes || value.nb[1] < row_bytes || value.nb[1] % bytes != 0 ||
        value.nb[1] > (std::numeric_limits<std::int64_t>::max() - row_bytes) / tokens) {
        throw std::invalid_argument("latent compression: malformed matrix");
    }
}

void vector(const Tensor& value, DType dtype, int width) {
    if (value.data == nullptr || value.dtype != dtype || width <= 0 || value.ne[0] != width ||
        value.ne[1] != 1 || value.ne[2] != 1 || value.ne[3] != 1 || !value.is_contiguous()) {
        throw std::invalid_argument("latent compression: malformed vector");
    }
}

void bank(const Tensor& value, int width, int rows, int batches) {
    const auto slab = std::int64_t(width) * rows * 4;
    if (value.data == nullptr || value.dtype != DType::FP32 || width <= 0 || rows <= 0 ||
        batches <= 0 || value.ne[0] != width || value.ne[1] != rows || value.ne[2] != batches ||
        value.ne[3] != 1 || value.nb[0] != 4 || value.nb[1] != std::int64_t(width) * 4 ||
        value.nb[2] < slab || value.nb[2] % 4 != 0 ||
        value.nb[2] > (std::numeric_limits<std::int64_t>::max() - slab) / batches) {
        throw std::invalid_argument("latent compression: malformed tail bank");
    }
}

struct Compression {
    const float* values;
    const float* logits;
    const float* norm;
    const std::int32_t* positions;
    const std::int32_t* sequences;
    const float* old_values;
    const float* old_logits;
    __nv_bfloat16* out;
    std::int64_t value_pitch, logit_pitch, old_value_pitch, old_logit_pitch, output_pitch;
    int width, tokens, ratio, ring;
    double eps;
};

__global__ void compress_kernel(Compression args) {
    const int lane = threadIdx.x & 31;
    for (auto token = std::int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
         token < args.tokens; token += std::int64_t(gridDim.x) * (blockDim.x / 32)) {
        const auto position          = args.positions[token];
        const bool complete          = args.ratio == 1 || (position & 1) != 0;
        const auto* current          = args.values + token * args.value_pitch;
        const float* previous        = nullptr;
        const float* previous_logits = nullptr;
        if (args.ratio == 2 && complete) {
            const auto sequence = args.sequences[token];
            const bool adjacent = token > 0 && args.positions[token - 1] == position - 1 &&
                                  args.sequences[token - 1] == sequence;
            const auto slot     = std::int64_t((position - 1) % args.ring) * args.width;
            previous = adjacent
                           ? args.values + (token - 1) * args.value_pitch
                           : args.old_values + std::int64_t(sequence) * args.old_value_pitch + slot;
            previous_logits =
                adjacent ? args.logits + (token - 1) * args.logit_pitch
                         : args.old_logits + std::int64_t(sequence) * args.old_logit_pitch + slot;
        }
        float pooled[16];
        double sum_squares = 0;
        for (int part = 0; part < 16; ++part) {
            const int feature = lane + part * 32;
            pooled[part]      = 0;
            if (feature < args.width && complete) {
                double value = current[feature];
                if (args.ratio == 2) {
                    const double score0  = previous_logits[feature];
                    const double score1  = args.logits[token * args.logit_pitch + feature];
                    const double maximum = fmax(score0, score1);
                    const double mass0 = exp(score0 - maximum), mass1 = exp(score1 - maximum);
                    value = (double(previous[feature]) * mass0 + value * mass1) / (mass0 + mass1);
                }
                pooled[part] = __bfloat162float(__float2bfloat16_rn(static_cast<float>(value)));
                sum_squares += double(pooled[part]) * pooled[part];
            }
        }
        const double inverse = 1.0 / sqrt(warp_sum(sum_squares) / args.width + args.eps);
        for (int part = 0; part < 16; ++part) {
            const int feature = lane + part * 32;
            if (feature < args.width) {
                const double value =
                    complete ? double(pooled[part]) * inverse * args.norm[feature] : 0.0;
                args.out[token * args.output_pitch + feature] =
                    __float2bfloat16_rn(static_cast<float>(value));
            }
        }
    }
}

struct Assignment {
    const std::uint32_t* values;
    const std::uint32_t* logits;
    const std::int32_t* positions;
    const std::int32_t* sequences;
    const std::int32_t* rows;
    std::uint32_t* tail_values;
    std::uint32_t* tail_logits;
    std::int64_t value_pitch, logit_pitch, tail_value_pitch, tail_logit_pitch, elements;
    int width, ring;
};

__global__ void assign_kernel(Assignment args) {
    for (auto index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < args.elements;
         index += std::int64_t(gridDim.x) * blockDim.x) {
        const auto row      = args.rows[index / args.width];
        const auto feature  = index % args.width;
        const auto offset   = std::int64_t(args.positions[row] % args.ring) * args.width + feature;
        const auto sequence = args.sequences[row];
        args.tail_values[std::int64_t(sequence) * args.tail_value_pitch + offset] =
            args.values[std::int64_t(row) * args.value_pitch + feature];
        args.tail_logits[std::int64_t(sequence) * args.tail_logit_pitch + offset] =
            args.logits[std::int64_t(row) * args.logit_pitch + feature];
    }
}

} // namespace

void latent_compress(const Tensor& values, const Tensor* logits, const Tensor& norm,
                     const Tensor& positions, const Tensor& sequences, std::int32_t ratio,
                     const Tensor* old_values, const Tensor* old_logits, float eps, Tensor& out,
                     cudaStream_t stream) {
    const int width = values.ne[0], tokens = values.ne[1];
    if (width < 1 || width > 512 || (ratio != 1 && ratio != 2) || !std::isfinite(eps) || eps <= 0 ||
        (ratio == 1 && (logits != nullptr || old_values != nullptr || old_logits != nullptr)) ||
        (ratio == 2 && (logits == nullptr || old_values == nullptr || old_logits == nullptr))) {
        throw std::invalid_argument("latent compression: invalid geometry, operands or epsilon");
    }
    matrix(values, DType::FP32, width, tokens);
    matrix(out, DType::BF16, width, tokens);
    vector(norm, DType::FP32, width);
    vector(positions, DType::I32, tokens);
    vector(sequences, DType::I32, tokens);
    if (ratio == 2) {
        matrix(*logits, DType::FP32, width, tokens);
        bank(*old_values, width, old_values->ne[1], old_values->ne[2]);
        bank(*old_logits, width, old_values->ne[1], old_values->ne[2]);
    }
    Compression args{static_cast<const float*>(values.data),
                     logits == nullptr ? nullptr : static_cast<const float*>(logits->data),
                     static_cast<const float*>(norm.data),
                     static_cast<const std::int32_t*>(positions.data),
                     static_cast<const std::int32_t*>(sequences.data),
                     old_values == nullptr ? nullptr : static_cast<const float*>(old_values->data),
                     old_logits == nullptr ? nullptr : static_cast<const float*>(old_logits->data),
                     static_cast<__nv_bfloat16*>(out.data),
                     values.nb[1] / 4,
                     logits == nullptr ? 0 : logits->nb[1] / 4,
                     old_values == nullptr ? 0 : old_values->nb[2] / 4,
                     old_logits == nullptr ? 0 : old_logits->nb[2] / 4,
                     out.nb[1] / 2,
                     width,
                     tokens,
                     ratio,
                     old_values == nullptr ? 1 : old_values->ne[1],
                     eps};
    compress_kernel<<<static_cast<unsigned>(
                          std::min<std::int64_t>((std::int64_t(tokens) + 3) / 4, 65535)),
                      128, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void paired_ring_write(const Tensor& values, const Tensor& logits, const Tensor& positions,
                       const Tensor& sequences, const Tensor& source_rows, Tensor& tail_values,
                       Tensor& tail_logits, cudaStream_t stream) {
    const int width = values.ne[0], tokens = values.ne[1];
    matrix(values, DType::FP32, width, tokens);
    matrix(logits, DType::FP32, width, tokens);
    vector(positions, DType::I32, tokens);
    vector(sequences, DType::I32, tokens);
    vector(source_rows, DType::I32, source_rows.ne[0]);
    bank(tail_values, width, tail_values.ne[1], tail_values.ne[2]);
    bank(tail_logits, width, tail_values.ne[1], tail_values.ne[2]);
    const auto elements = std::int64_t(width) * source_rows.ne[0];
    Assignment args{static_cast<const std::uint32_t*>(values.data),
                    static_cast<const std::uint32_t*>(logits.data),
                    static_cast<const std::int32_t*>(positions.data),
                    static_cast<const std::int32_t*>(sequences.data),
                    static_cast<const std::int32_t*>(source_rows.data),
                    static_cast<std::uint32_t*>(tail_values.data),
                    static_cast<std::uint32_t*>(tail_logits.data),
                    values.nb[1] / 4,
                    logits.nb[1] / 4,
                    tail_values.nb[2] / 4,
                    tail_logits.nb[2] / 4,
                    elements,
                    width,
                    tail_values.ne[1]};
    assign_kernel<<<static_cast<unsigned>(std::min<std::int64_t>((elements + 255) / 256, 65535)),
                    256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops

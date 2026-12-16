// Index-score mathematics adapted from NInfer deepseek_v41/kernels.cu, Apache-2.0.
#include "infernix/ops/weighted_relu_scores.h"

#include "core/device.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace infernix::ops {
namespace {

void matrix(const Tensor& value, DType dtype, int width, int tokens) {
    const auto row_bytes = std::int64_t(width) * 4;
    if (value.data == nullptr || value.dtype != dtype || width <= 0 || tokens <= 0 ||
        value.ne[0] != width || value.ne[1] != tokens || value.ne[2] != 1 || value.ne[3] != 1 ||
        value.nb[0] != 4 || value.nb[1] < row_bytes || value.nb[1] % 4 != 0 ||
        value.nb[1] > (std::numeric_limits<std::int64_t>::max() - row_bytes) / tokens) {
        throw std::invalid_argument("weighted ReLU scores: malformed matrix");
    }
}

void volume(const Tensor& value, int width, int rows, int batches) {
    const auto slab_bytes = std::int64_t(width) * rows * 2;
    if (value.data == nullptr || value.dtype != DType::BF16 || width <= 0 || rows <= 0 ||
        batches <= 0 || value.ne[0] != width || value.ne[1] != rows || value.ne[2] != batches ||
        value.ne[3] != 1 || value.nb[0] != 2 || value.nb[1] != std::int64_t(width) * 2 ||
        value.nb[2] < slab_bytes || value.nb[2] % 2 != 0 ||
        value.nb[2] > (std::numeric_limits<std::int64_t>::max() - slab_bytes) / batches) {
        throw std::invalid_argument("weighted ReLU scores: malformed BF16 volume");
    }
}

void vector(const Tensor& value, int tokens) {
    if (value.data == nullptr || value.dtype != DType::I32 || value.ne[0] != tokens ||
        value.ne[1] != 1 || value.ne[2] != 1 || value.ne[3] != 1 || !value.is_contiguous()) {
        throw std::invalid_argument("weighted ReLU scores: malformed metadata vector");
    }
}

struct Arguments {
    const __nv_bfloat16* query;
    const float* weights;
    const __nv_bfloat16* keys;
    const std::int32_t* counts;
    const std::int32_t* sequences;
    const std::uint32_t* candidates;
    float* out;
    std::int64_t query_pitch, weight_pitch, key_pitch, mask_pitch, output_pitch;
    int width, heads, rows, tokens, block_size;
    float scale;
    int exact_integer;
};

// INFERNIX_DEEPSEEK_INDEX_SCORE_INT=1: one head's FP64 dot without FP64 arithmetic. A product
// of two BF16 values is exact in FP32 (8 x 8 significand bits) unless it overflows or leaves
// the normal range, and exact in FP64. If the products span at most 53 bits including the
// log2(width <= 128) = 7 carry bits (top bit of the largest product + 7 down to the lowest set
// bit of any product), every partial sum of the FP64 path (lane chain, xor tree) is exact, so
// that path returns the exact sum, which the integer sum reproduces bit for bit (+0 for zero).
// Otherwise (or for non-finite / underflowing products) it returns false: FP64 path.
__device__ bool exact_dot(const __nv_bfloat16* query, const __nv_bfloat16* key, int width,
                          int lane, double& result) {
    constexpr int kNone = 1 << 20;
    float products[4];
    bool bad = false;
    int top = -kNone, low = kNone, count = 0;
    for (int feature = lane; feature < width; feature += 32, ++count) {
        const float a = __bfloat162float(query[feature]), b = __bfloat162float(key[feature]);
        const float p       = __fmul_rn(a, b);
        products[count]     = p;
        const auto bits     = __float_as_uint(p);
        const int exponent  = int((bits >> 23) & 255U);
        if (exponent == 255 || (exponent == 0 && a != 0.0F && b != 0.0F)) {
            bad = true; // Inf/NaN, or a product outside the normal range
        } else if (exponent) {
            const unsigned mantissa = (bits & 0x7FFFFFU) | 0x800000U;
            top = max(top, exponent - 150 + 24);
            low = min(low, exponent - 150 + __ffs(int(mantissa)) - 1);
        }
    }
    if (__any_sync(kFullWarpMask, bad)) { return false; }
    for (int offset = 16; offset > 0; offset >>= 1) {
        top = max(top, __shfl_xor_sync(kFullWarpMask, top, offset));
        low = min(low, __shfl_xor_sync(kFullWarpMask, low, offset));
    }
    if (top == -kNone) {
        result = 0.0;
        return true;
    }
    if (top + 7 - low > 53) { return false; }
    long long sum = 0;
    for (int index = 0; index < count; ++index) {
        const auto bits    = __float_as_uint(products[index]);
        const int exponent = int((bits >> 23) & 255U);
        if (!exponent) { continue; }
        // exponent - 150 >= low - 23; the mantissa's trailing zeros cover the difference
        const long long mantissa = (bits & 0x7FFFFFU) | 0x800000U;
        const int shift          = exponent - 150 - low;
        const long long term     = shift >= 0 ? (mantissa << shift) : (mantissa >> -shift);
        sum += (bits >> 31) ? -term : term;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(kFullWarpMask, sum, offset);
    }
    // |sum| < 2^53: exact conversion; 2^low (low >= -149) is a normal double.
    result = __ll2double_rn(sum) * __longlong_as_double(static_cast<long long>(1023 + low) << 52);
    return true;
}

__global__ void score_kernel(Arguments args) {
    const int lane  = threadIdx.x & 31;
    const auto jobs = std::int64_t(args.rows) * args.tokens;
    for (auto job = std::int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32; job < jobs;
         job += std::int64_t(gridDim.x) * (blockDim.x / 32)) {
        const auto token = job / args.rows;
        const int row    = static_cast<int>(job % args.rows);
        if (row >= args.counts[token]) { continue; }
        if (args.candidates != nullptr) {
            const int block = row / args.block_size;
            const auto bits = args.candidates[token * args.mask_pitch + block / 32];
            if (((bits >> (block % 32)) & 1u) == 0) {
                if (lane == 0) { args.out[token * args.output_pitch + row] = -INFINITY; }
                continue;
            }
        }
        const auto* key = args.keys + std::int64_t(args.sequences[token]) * args.key_pitch +
                          std::int64_t(row) * args.width;
        double sum      = 0;
        for (int head = 0; head < args.heads; ++head) {
            const auto* query = args.query + token * args.query_pitch + head * args.width;
            double dot        = 0;
            if (!args.exact_integer || !exact_dot(query, key, args.width, lane, dot)) {
                dot = 0;
                for (int feature = lane; feature < args.width; feature += 32) {
                    dot += double(__bfloat162float(query[feature])) *
                           __bfloat162float(key[feature]);
                }
                dot = warp_sum(dot);
            }
            const auto weight =
                __fmul_rn(args.weights[token * args.weight_pitch + head], args.scale);
            sum += fmax(dot, 0.0) * double(weight);
        }
        if (lane == 0) { args.out[token * args.output_pitch + row] = static_cast<float>(sum); }
    }
}

std::atomic<bool>& exact_integer_flag() {
    static std::atomic<bool> enabled{[] {
        const char* value = std::getenv("INFERNIX_DEEPSEEK_INDEX_SCORE_INT");
        return value != nullptr && value[0] == '1';
    }()};
    return enabled;
}

}

void set_weighted_relu_scores_exact_integer(bool enabled) noexcept {
    exact_integer_flag().store(enabled, std::memory_order_relaxed);
}

bool weighted_relu_scores_exact_integer() noexcept {
    return exact_integer_flag().load(std::memory_order_relaxed);
}

void weighted_relu_scores(const Tensor& query, const Tensor& weights, const Tensor& keys,
                          const Tensor& counts, const Tensor& sequences, float scale,
                          const Tensor* candidates, std::int32_t block_size, Tensor& out,
                          cudaStream_t stream, std::int32_t maximum_count) {
    const int width = query.ne[0], heads = query.ne[1], tokens = query.ne[2], rows = keys.ne[1];
    if (width < 1 || width > 128 || heads < 1 || heads > 32 || !std::isfinite(scale) ||
        block_size <= 0 || maximum_count < -1 || maximum_count > rows) {
        throw std::invalid_argument("weighted ReLU scores: invalid geometry or scale");
    }
    volume(query, width, heads, tokens);
    volume(keys, width, rows, keys.ne[2]);
    matrix(weights, DType::FP32, heads, tokens);
    matrix(out, DType::FP32, rows, tokens);
    vector(counts, tokens);
    vector(sequences, tokens);
    if (candidates != nullptr) {
        const auto blocks = (std::int64_t(rows) + block_size - 1) / block_size;
        matrix(*candidates, DType::I32, static_cast<int>((blocks + 31) / 32), tokens);
    }
    const auto scheduled_rows = maximum_count < 0 ? rows : maximum_count;
    if (!scheduled_rows) { return; }
    Arguments args{static_cast<const __nv_bfloat16*>(query.data),
                   static_cast<const float*>(weights.data),
                   static_cast<const __nv_bfloat16*>(keys.data),
                   static_cast<const std::int32_t*>(counts.data),
                   static_cast<const std::int32_t*>(sequences.data),
                   candidates == nullptr ? nullptr
                                         : static_cast<const std::uint32_t*>(candidates->data),
                   static_cast<float*>(out.data),
                   query.nb[2] / 2,
                   weights.nb[1] / 4,
                   keys.nb[2] / 2,
                   candidates == nullptr ? 0 : candidates->nb[1] / 4,
                   out.nb[1] / 4,
                   width,
                   heads,
                   scheduled_rows,
                   tokens,
                   block_size,
                   scale,
                   weighted_relu_scores_exact_integer() ? 1 : 0};
    const auto jobs = std::int64_t(scheduled_rows) * tokens;
    score_kernel<<<static_cast<unsigned>(std::min<std::int64_t>((jobs + 3) / 4, 65535)), 128, 0,
                   stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

}

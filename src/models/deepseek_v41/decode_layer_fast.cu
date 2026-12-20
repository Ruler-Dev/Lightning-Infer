// Faster exact decode-step kernels for the DeepSeek V4.1 attention block and HC ops
// (decode_layer_fast.h). Each kernel reproduces the arithmetic of the reference kernel it
// replaces expression by expression (manifold_hyper_connection.cu, direct_f32.cu,
// sparse_mqa.cu, rotary_tail.cu, block_float_round.cu); the per-thread accumulation chains and
// the reduction trees are kept, only loads are batched and launches merged.
#include "models/deepseek_v41/decode_layer_fast.h"

#include "core/device.h"
#include "ops/common/canonical_math.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace infernix::models::deepseek_v41::fast {
namespace {

using ops::block_reduce_sum;
using ops::warp_max;
using ops::warp_reduce_sum;
using ops::warp_sum;
namespace canon = ops::canon;

constexpr int kThreads   = 256;
constexpr int kMaxHidden = 8192;
constexpr int kMaxMixes  = 24;

bool contiguous_vector(const Tensor& value, DType dtype, std::int64_t width) {
    return value.data != nullptr && value.dtype == dtype && value.ne[0] == width &&
           value.ne[1] == 1 && value.ne[2] == 1 && value.ne[3] == 1 && value.is_contiguous() &&
           reinterpret_cast<std::uintptr_t>(value.data) % dtype_size(dtype) == 0;
}

bool native_f32(const Weight& weight, int rows, int columns) {
    if (weight.qtype != QType::FP32 || weight.layout != QuantLayout::Contiguous ||
        weight.ndim != 2 || weight.n != rows || weight.k != columns || weight.shape[0] != rows ||
        weight.shape[1] != columns || !weight.payload || !weight.qdata || weight.scales ||
        weight.qhigh || weight.high_plane_bytes ||
        reinterpret_cast<std::uintptr_t>(weight.qdata) % 4) {
        return false;
    }
    const auto parent = reinterpret_cast<std::uintptr_t>(weight.payload);
    const auto begin  = reinterpret_cast<std::uintptr_t>(weight.qdata);
    const auto bytes  = std::uint64_t(rows) * columns * 4;
    return begin >= parent && begin - parent <= weight.payload_bytes &&
           bytes <= weight.payload_bytes - (begin - parent);
}

__device__ __forceinline__ float value_of(float v) { return v; }
__device__ __forceinline__ float value_of(__nv_bfloat16 v) { return __bfloat162float(v); }

// sum = fmaf(w[c], x[c], sum) for c = first, first+Stride, ... < k, in that order, with Batch
// iterations' loads issued before their FMAs (direct_f32.cu projection_kernel's chain).
template <int Stride, int Batch, class Input>
__device__ __forceinline__ float strided_dot(const float* __restrict__ w,
                                             const Input* __restrict__ x, int k, int first) {
    float sum  = 0;
    int column = first;
    for (; column + (Batch - 1) * Stride < k; column += Batch * Stride) {
        float coefficient[Batch], value[Batch];
#pragma unroll
        for (int i = 0; i < Batch; ++i) {
            coefficient[i] = __ldg(w + column + i * Stride);
            value[i]       = value_of(__ldg(x + column + i * Stride));
        }
#pragma unroll
        for (int i = 0; i < Batch; ++i) { sum = fmaf(coefficient[i], value[i], sum); }
    }
    for (; column < k; column += Stride) {
        const float coefficient = __ldg(w + column);
        const float value       = value_of(__ldg(x + column));
        sum                     = fmaf(coefficient, value, sum);
    }
    return sum;
}

// sum = fmaf(v, v, sum) over x[first + i*Stride] (coefficients_kernel's RMS chain).
template <int Stride, int Batch>
__device__ __forceinline__ float strided_squares(const float* __restrict__ x, int k, int first) {
    float sum = 0;
    int index = first;
    for (; index + (Batch - 1) * Stride < k; index += Batch * Stride) {
        float value[Batch];
#pragma unroll
        for (int i = 0; i < Batch; ++i) { value[i] = __ldg(x + index + i * Stride); }
#pragma unroll
        for (int i = 0; i < Batch; ++i) { sum = fmaf(value[i], value[i], sum); }
    }
    for (; index < k; index += Stride) {
        const float value = __ldg(x + index);
        sum               = fmaf(value, value, sum);
    }
    return sum;
}

// Two 128-thread rows per 256-thread block: block_reduce_sum<128> of each half, exactly.
// Returns the row sum in lane 0 of warps 0 and 4.
__device__ __forceinline__ float half_block_reduce(float sum, float* sums) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    sum = warp_reduce_sum(sum);
    if (lane == 0) { sums[warp] = sum; }
    __syncthreads();
    float x = 0;
    if ((warp & 3) == 0) {
        x = lane < 4 ? sums[warp + lane] : 0.0F;
        x = warp_reduce_sum<4>(x);
    }
    return x;
}

__device__ float sigmoid(float value) { return 1.0F / (1.0F + expf(-value)); }

__device__ float pow2_ceil(float value) {
    const auto bits     = __float_as_uint(value);
    const auto exponent = (bits >> 23) + std::uint32_t((bits & 0x7fffffU) != 0);
    return __uint_as_float(exponent << 23);
}

__device__ __forceinline__ float bf16_round(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

// block_float_round E4M3_E8M0 of one 32-value group held one value per lane (round_kernel).
__device__ __forceinline__ float round_e4m3_e8m0(float value) {
    const float maximum = warp_max(fabsf(value));
    const float scale   = pow2_ceil(canon::mul_rn(fmaxf(maximum, 1e-4F), 1.0F / 448.0F));
    const float normalized = canon::div_rn(value, scale);
    const float rounded =
        copysignf(canon::e4m3_value(canon::e4m3_rn_satfinite(fabsf(normalized))), value);
    return canon::mul_rn(rounded, scale);
}

// rotary_kernel on one BF16 pair (first, second are BF16-represented values).
__device__ __forceinline__ void rotate_pair(float& first, float& second, int position,
                                            float frequency, bool inverse) {
    float angle = __fmul_rn(float(position), frequency);
    if (inverse) { angle = -angle; }
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    const float result_first  = fmaf(first, cosine, -second * sine);
    const float result_second = fmaf(first, sine, second * cosine);
    first  = bf16_round(result_first);
    second = bf16_round(result_second);
}

// manifold_hc_pre_norm (pre_norm_kernel<true>, 256 threads, one token) with batched loads.
// The collapsed BF16 values are kept in `cache` (identical to the reference's recomputation).
// keep: results go back to cache (BF16-represented) instead of out/out_f32.
__device__ void pre_norm_block(const float* __restrict__ residual, const float* mix,
                               const float* __restrict__ weight, int streams, int hidden,
                               float eps, __nv_bfloat16* out, float* out_f32, float* cache,
                               float* sums, float* inverse_shared, bool keep) {
    const int t = threadIdx.x;
    float m[4] = {0, 0, 0, 0};
    if (mix != nullptr) {
        for (int s = 0; s < streams; ++s) { m[s] = mix[s]; }
    }
    const int used = mix == nullptr ? 1 : streams;
    for (int base = t; base < hidden; base += 4 * kThreads) {
        float r[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int feature = base + j * kThreads;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                r[j][s] = feature < hidden && s < used
                              ? __ldg(residual + std::int64_t(s) * hidden + feature)
                              : 0.0F;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int feature = base + j * kThreads;
            if (feature >= hidden) { continue; }
            double value = 0;
            if (mix == nullptr) {
                value = r[j][0];
            } else {
                for (int s = 0; s < streams; ++s) { value += double(m[s]) * r[j][s]; }
            }
            cache[feature] = bf16_round(static_cast<float>(value));
        }
    }
    __syncthreads();
    float sum = 0;
    for (int feature = t; feature < hidden; feature += kThreads) {
        const float value = cache[feature];
        sum               = fmaf(value, value, sum);
    }
    sum = block_reduce_sum<kThreads>(sum, sums);
    if (t == 0) { *inverse_shared = rsqrtf(sum / hidden + eps); }
    __syncthreads();
    const float inverse = *inverse_shared;
    for (int feature = t; feature < hidden; feature += kThreads) {
        const auto result = __float2bfloat16_rn(cache[feature] * inverse * weight[feature]);
        if (keep) {
            cache[feature] = __bfloat162float(result);
        } else {
            out[feature] = result;
            if (out_f32 != nullptr) { out_f32[feature] = __bfloat162float(result); }
        }
    }
}

// ---- hc_pre ---------------------------------------------------------------------------------
struct HcArgs {
    const float* residual;
    const float* fn;
    const float* scale;
    const float* base;
    float* mixes;
    float* pre;
    float* post;
    float* comb;
    const float* norm_mix;
    const float* norm_weight;
    __nv_bfloat16* norm_out;
    float* norm_out_f32;
    unsigned* ticket; // [0]: mix/RMS blocks, [1]: collapse blocks
    float* rms_sum;
    float* collapsed; // [hidden]
    int width, streams, iterations, mix_blocks, mix_count, hidden, norm_blocks;
    float norm_eps, hc_eps, rms_eps;
    int parallel_tail; // HC_TAIL_PARALLEL: coefficients_parallel (streams == 4) on warp 0
};

// coefficients_kernel's thread-0 body (manifold_hyper_connection.cu), expression by expression,
// with the stream count as a template parameter (fully unrolled, register-resident matrix; the
// same IEEE operations in the same order).
template <int Streams>
__device__ void coefficients_body(const HcArgs& args, const float* mix, float sum) {
    constexpr int streams = Streams;
    const float inverse   = rsqrtf(sum / args.width + args.norm_eps);
#pragma unroll
    for (int stream = 0; stream < streams; ++stream) {
        args.pre[stream] =
            sigmoid(mix[stream] * inverse * args.scale[0] + args.base[stream]) + args.hc_eps;
        args.post[stream] = 2.0F * sigmoid(mix[streams + stream] * inverse * args.scale[1] +
                                           args.base[streams + stream]);
    }
    float combination[streams][streams];
#pragma unroll
    for (int row = 0; row < streams; ++row) {
        float largest = -INFINITY;
#pragma unroll
        for (int column = 0; column < streams; ++column) {
            const int index = 2 * streams + row * streams + column;
            combination[row][column] = mix[index] * inverse * args.scale[2] + args.base[index];
            largest                  = fmaxf(largest, combination[row][column]);
        }
        float total = 0;
#pragma unroll
        for (int column = 0; column < streams; ++column) {
            combination[row][column] = expf(combination[row][column] - largest);
            total += combination[row][column];
        }
#pragma unroll
        for (int column = 0; column < streams; ++column) {
            combination[row][column] = combination[row][column] / total + args.hc_eps;
        }
    }
    for (int iteration = 0; iteration < args.iterations; ++iteration) {
        if (iteration) {
#pragma unroll
            for (int row = 0; row < streams; ++row) {
                float total = 0;
#pragma unroll
                for (int column = 0; column < streams; ++column) {
                    total += combination[row][column];
                }
#pragma unroll
                for (int column = 0; column < streams; ++column) {
                    combination[row][column] /= total + args.hc_eps;
                }
            }
        }
#pragma unroll
        for (int column = 0; column < streams; ++column) {
            float total = 0;
#pragma unroll
            for (int row = 0; row < streams; ++row) { total += combination[row][column]; }
#pragma unroll
            for (int row = 0; row < streams; ++row) {
                combination[row][column] /= total + args.hc_eps;
            }
        }
    }
#pragma unroll
    for (int row = 0; row < streams; ++row) {
#pragma unroll
        for (int column = 0; column < streams; ++column) {
            args.comb[row * streams + column] = combination[row][column];
        }
    }
}

// HC_TAIL_PARALLEL: coefficients_body<Streams> with one lane per matrix element (lanes
// 0..S*S-1 of a warp; the others mirror lanes and write nothing). Every element goes through
// exactly the operations of coefficients_body: the same expressions for the logits, pre and
// post; the row maximum and every row / column total are recomputed by each lane from the
// row's / column's values (exchanged exactly with shuffles) in the same sequential order, and
// each element is divided by that total. Only the work of the other elements runs in parallel.
template <int Streams>
__device__ void coefficients_parallel(const HcArgs& args, const float* mix, float sum, int lane) {
    constexpr int streams = Streams;
    constexpr unsigned all = 0xFFFFFFFFU;
    const float inverse = rsqrtf(sum / args.width + args.norm_eps);
    if (lane < streams) {
        const int stream = lane;
        args.pre[stream] =
            sigmoid(mix[stream] * inverse * args.scale[0] + args.base[stream]) + args.hc_eps;
        args.post[stream] = 2.0F * sigmoid(mix[streams + stream] * inverse * args.scale[1] +
                                           args.base[streams + stream]);
    }
    const int element = lane % (streams * streams);
    const int row = element / streams, column = element % streams;
    const int index = 2 * streams + row * streams + column;
    float value     = mix[index] * inverse * args.scale[2] + args.base[index];
    float gathered[streams];
#pragma unroll
    for (int other = 0; other < streams; ++other) {
        gathered[other] = __shfl_sync(all, value, row * streams + other);
    }
    float largest = -INFINITY;
#pragma unroll
    for (int other = 0; other < streams; ++other) { largest = fmaxf(largest, gathered[other]); }
    value = expf(value - largest);
#pragma unroll
    for (int other = 0; other < streams; ++other) {
        gathered[other] = __shfl_sync(all, value, row * streams + other);
    }
    {
        float total = 0;
#pragma unroll
        for (int other = 0; other < streams; ++other) { total += gathered[other]; }
        value = value / total + args.hc_eps;
    }
    for (int iteration = 0; iteration < args.iterations; ++iteration) {
        if (iteration) {
#pragma unroll
            for (int other = 0; other < streams; ++other) {
                gathered[other] = __shfl_sync(all, value, row * streams + other);
            }
            float total = 0;
#pragma unroll
            for (int other = 0; other < streams; ++other) { total += gathered[other]; }
            value /= total + args.hc_eps;
        }
#pragma unroll
        for (int other = 0; other < streams; ++other) {
            gathered[other] = __shfl_sync(all, value, other * streams + column);
        }
        float total = 0;
#pragma unroll
        for (int other = 0; other < streams; ++other) { total += gathered[other]; }
        value /= total + args.hc_eps;
    }
    if (lane < streams * streams) { args.comb[row * streams + column] = value; }
}

__device__ void coefficients_dispatch(const HcArgs& args, const float* mix, float sum) {
    switch (args.streams) {
    case 1: coefficients_body<1>(args, mix, sum); break;
    case 2: coefficients_body<2>(args, mix, sum); break;
    case 3: coefficients_body<3>(args, mix, sum); break;
    default: coefficients_body<4>(args, mix, sum); break;
    }
}

// Block roles: [0, mix_blocks) mixes (two 128-thread rows each); mix_blocks: RMS sum;
// then norm_blocks collapse blocks (256 features each, pre_norm's FP64 stream collapse and BF16
// cast into `collapsed`). The last of the mix/RMS blocks computes the coefficients; the last
// collapse block finishes the norm (pre_norm's 256-thread sum order, then the output pass).
__global__ void __launch_bounds__(kThreads) hc_pre_kernel(HcArgs args) {
    __shared__ float cache[kMaxHidden];
    __shared__ float sums[8];
    __shared__ float inverse;
    __shared__ bool last;
    const int t = threadIdx.x, block = blockIdx.x;
    if (block > args.mix_blocks) {
        const int feature = (block - args.mix_blocks - 1) * kThreads + t;
        if (feature < args.hidden) {
            double value = 0;
            if (args.norm_mix == nullptr) {
                value = __ldg(args.residual + feature);
            } else {
                float r[4];
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    r[s] = s < args.streams
                               ? __ldg(args.residual + std::int64_t(s) * args.hidden + feature)
                               : 0.0F;
                }
                for (int s = 0; s < args.streams; ++s) {
                    value += double(args.norm_mix[s]) * r[s];
                }
            }
            args.collapsed[feature] = bf16_round(static_cast<float>(value));
        }
        __threadfence();
        __syncthreads();
        if (t == 0) { last = atomicAdd(args.ticket + 1, 1U) == unsigned(args.norm_blocks - 1); }
        __syncthreads();
        if (!last) { return; }
        __threadfence();
        // pre_norm_kernel<true>'s reduction and output pass over the collapsed values (staged
        // into shared memory with batched L2 loads; .cg bypasses the non-coherent L1)
        for (int base = t; base < args.hidden; base += 8 * kThreads) {
            float value[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int f = base + i * kThreads;
                value[i]    = f < args.hidden ? __ldcg(args.collapsed + f) : 0.0F;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int f = base + i * kThreads;
                if (f < args.hidden) { cache[f] = value[i]; }
            }
        }
        __syncthreads();
        float sum = 0;
        for (int feature = t; feature < args.hidden; feature += kThreads) {
            const float value = cache[feature];
            sum               = fmaf(value, value, sum);
        }
        sum = block_reduce_sum<kThreads>(sum, sums);
        if (t == 0) { inverse = rsqrtf(sum / args.hidden + args.rms_eps); }
        __syncthreads();
        const float scale = inverse;
        for (int feature = t; feature < args.hidden; feature += kThreads) {
            const auto result =
                __float2bfloat16_rn(cache[feature] * scale * args.norm_weight[feature]);
            args.norm_out[feature] = result;
            if (args.norm_out_f32 != nullptr) {
                args.norm_out_f32[feature] = __bfloat162float(result);
            }
        }
        if (t == 0) { args.ticket[1] = 0; }
        return;
    }
    if (block < args.mix_blocks) {
        // projection_kernel<float, float> (128 threads per row), two rows per block
        const int row = 2 * block + t / 128;
        float sum     = 0;
        if (row < args.mix_count) {
            sum = strided_dot<128, 32>(args.fn + std::int64_t(row) * args.width, args.residual,
                                       args.width, t % 128);
        }
        sum = half_block_reduce(sum, sums);
        if (t % 128 == 0 && row < args.mix_count) { args.mixes[row] = sum; }
    } else {
        // coefficients_kernel's RMS sum (256 threads)
        float sum = strided_squares<kThreads, 32>(args.residual, args.width, t);
        sum       = block_reduce_sum<kThreads>(sum, sums);
        if (t == 0) { *args.rms_sum = sum; }
    }
    __threadfence();
    __syncthreads();
    if (t == 0) { last = atomicAdd(args.ticket, 1U) == unsigned(args.mix_blocks); }
    __syncthreads();
    if (!last) { return; }
    if (args.parallel_tail && args.streams == 4) {
        if (t >= 32) { return; }
        __threadfence();
        float mix[kMaxMixes];
        for (int i = 0; i < args.mix_count; ++i) { mix[i] = __ldcg(args.mixes + i); }
        const float sum = __ldcg(args.rms_sum);
        coefficients_parallel<4>(args, mix, sum, t);
        if (t == 0) { *args.ticket = 0; }
        return;
    }
    if (t != 0) { return; }
    __threadfence();
    float mix[kMaxMixes];
    for (int i = 0; i < args.mix_count; ++i) { mix[i] = __ldcg(args.mixes + i); }
    const float sum = __ldcg(args.rms_sum);
    coefficients_dispatch(args, mix, sum);
    *args.ticket = 0;
}

// ---- query/kv norms + kv rope/round/window write --------------------------------------------
struct QkvArgs {
    const float* query_a;
    const float* query_norm;
    __nv_bfloat16* query_out;
    float* query_out_f32;
    const float* kv_raw;
    const float* kv_norm;
    __nv_bfloat16* kv_out;
    __nv_bfloat16* window;
    const std::int32_t* positions;
    const std::int32_t* sequences;
    const float* frequency;
    std::int64_t window_pitch;
    int query_width, kv_width, rotary_dim, ring;
    float eps;
};

__global__ void __launch_bounds__(kThreads) query_kv_kernel(QkvArgs args) {
    __shared__ float cache[kMaxHidden];
    __shared__ float sums[8];
    __shared__ float inverse;
    if (blockIdx.x == 0) {
        pre_norm_block(args.query_a, nullptr, args.query_norm, 1, args.query_width, args.eps,
                       args.query_out, args.query_out_f32, cache, sums, &inverse, false);
        return;
    }
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    pre_norm_block(args.kv_raw, nullptr, args.kv_norm, 1, args.kv_width, args.eps, nullptr,
                   nullptr, cache, sums, &inverse, true);
    __syncthreads();
    const int position = args.positions[0];
    for (int pair = t; pair < args.rotary_dim / 2; pair += kThreads) {
        const int feature = args.kv_width - args.rotary_dim + 2 * pair;
        float first = cache[feature], second = cache[feature + 1];
        rotate_pair(first, second, position, args.frequency[pair], false);
        cache[feature]     = first;
        cache[feature + 1] = second;
    }
    __syncthreads();
    auto* slot = args.window + std::int64_t(args.sequences[0]) * args.window_pitch +
                 std::int64_t(position % args.ring) * args.kv_width;
    for (int group = warp; group < args.kv_width / 32; group += kThreads / 32) {
        const int feature = group * 32 + lane;
        const auto result = __float2bfloat16_rn(round_e4m3_e8m0(cache[feature]));
        args.kv_out[feature] = result;
        slot[feature]        = result;
    }
}

// ---- FP32-weight projection -----------------------------------------------------------------
template <class Input>
__global__ void __launch_bounds__(kThreads)
    projection_kernel(const Input* __restrict__ x, const float* __restrict__ w, float* out,
                      int rows, int k) {
    __shared__ float sums[8];
    const int row = blockIdx.x * 2 + threadIdx.x / 128;
    float sum     = 0;
    if (row < rows) { sum = strided_dot<128, 8>(w + std::int64_t(row) * k, x, k, threadIdx.x % 128); }
    sum = half_block_reduce(sum, sums);
    if (threadIdx.x % 128 == 0 && row < rows) { out[row] = sum; }
}

// ---- sparse MQA (FP32 partitioned, 8 warps per head) ----------------------------------------
constexpr int kMqaWarps = 8, kMqaWidth = 512, kMqaMaxRows = 1024, kMqaBatch = 4;

struct MqaArgs {
    const __nv_bfloat16* query;
    const __nv_bfloat16* window;
    const __nv_bfloat16* compressed;
    const std::int32_t* positions;
    const std::int32_t* sequences;
    const std::int32_t* selected;
    const float* sinks;
    const float* frequency;
    __nv_bfloat16* out;
    std::int64_t window_pitch, compressed_pitch;
    int heads, ring, window_size, selected_count, rotary_dim;
    float scale;
};

template <bool Epilogue>
__global__ void __launch_bounds__(kMqaWarps * 32, 1) mqa_kernel(MqaArgs args) {
    __shared__ float partial[kMqaWarps][kMqaWidth];
    __shared__ float maxima[kMqaWarps], denominators[kMqaWarps], weights[kMqaWarps];
    __shared__ float denominator;
    __shared__ int rows[kMqaMaxRows];
    __shared__ float result[Epilogue ? kMqaWidth : 1];
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    const int head          = blockIdx.x;
    const auto sequence     = std::int64_t(args.sequences[0]);
    const int position_i    = args.positions[0];
    const auto position     = std::int64_t(position_i);
    const auto first        = max(std::int64_t(0), position - args.window_size + 1);
    const auto window_count = position - first + 1;
    const auto count        = window_count + args.selected_count;
    for (int i = t; i < count; i += kMqaWarps * 32) {
        rows[i] = i < window_count ? int((first + i) % args.ring)
                                   : args.selected[i - window_count];
    }
    __syncthreads();
    float query[16], accumulator[16];
#pragma unroll
    for (int part = 0; part < 16; ++part) {
        query[part]       = __bfloat162float(args.query[head * kMqaWidth + lane + part * 32]);
        accumulator[part] = 0;
    }
    float maximum = warp == 0 ? args.sinks[head] : -CUDART_INF_F;
    float mass    = warp == 0 ? 1.0F : 0.0F;
    const auto begin = count * warp / kMqaWarps, end = count * (warp + 1) / kMqaWarps;
    for (auto base = begin; base < end; base += kMqaBatch) {
        __nv_bfloat16 values[kMqaBatch][16];
        bool valid[kMqaBatch];
#pragma unroll
        for (int b = 0; b < kMqaBatch; ++b) {
            const auto index = base + b;
            const __nv_bfloat16* key = nullptr;
            if (index < end) {
                const int row = rows[index];
                if (index < window_count) {
                    key = args.window + sequence * args.window_pitch +
                          std::int64_t(row) * kMqaWidth;
                } else if (row >= 0) {
                    key = args.compressed + sequence * args.compressed_pitch +
                          std::int64_t(row) * kMqaWidth;
                }
            }
            valid[b] = key != nullptr;
#pragma unroll
            for (int part = 0; part < 16; ++part) {
                values[b][part] = key != nullptr ? __ldg(key + lane + part * 32)
                                                 : __float2bfloat16_rn(0.0F);
            }
        }
        float score[kMqaBatch];
#pragma unroll
        for (int b = 0; b < kMqaBatch; ++b) {
            float dot = 0;
#pragma unroll
            for (int part = 0; part < 16; ++part) {
                const float value = __bfloat162float(values[b][part]);
                dot = __fmaf_rn(query[part], value, dot); // reference: FFMA chain from 0
            }
            score[b] = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * args.scale;
        }
#pragma unroll
        for (int b = 0; b < kMqaBatch; ++b) {
            if (!valid[b]) { continue; }
            const float next_maximum = fmaxf(maximum, score[b]);
            const float old_mass     = expf(maximum - next_maximum);
            const float new_mass     = expf(score[b] - next_maximum);
            mass                     = __fmaf_rn(mass, old_mass, new_mass);
            maximum                  = next_maximum;
            // The reference's compiled contraction (attention_partitioned_fp32_kernel<8> SASS):
            // FMUL new_mass * value, then FFMA accumulator * old_mass + that product. Left to
            // nvcc, this kernel contracted it the other way (FMUL accumulator * old_mass, FFMA
            // value * new_mass + that), a 1-ulp difference on real data.
#pragma unroll
            for (int part = 0; part < 16; ++part) {
                const float value = __bfloat162float(values[b][part]);
                accumulator[part] =
                    __fmaf_rn(accumulator[part], old_mass, __fmul_rn(new_mass, value));
            }
        }
    }
    if (lane == 0) {
        maxima[warp]       = maximum;
        denominators[warp] = mass;
    }
#pragma unroll
    for (int part = 0; part < 16; ++part) { partial[warp][lane + part * 32] = accumulator[part]; }
    __syncthreads();
    if (t == 0) {
        float maximum_all = maxima[0];
        for (int part = 1; part < kMqaWarps; ++part) { maximum_all = fmaxf(maximum_all, maxima[part]); }
        float mass_all = 0;
        for (int part = 0; part < kMqaWarps; ++part) {
            weights[part] = expf(maxima[part] - maximum_all);
            mass_all = __fmaf_rn(denominators[part], weights[part], mass_all);
        }
        denominator = mass_all;
    }
    __syncthreads();
    for (int feature = t; feature < kMqaWidth; feature += kMqaWarps * 32) {
        float numerator = 0;
        for (int part = 0; part < kMqaWarps; ++part) {
            numerator = __fmaf_rn(partial[part][feature], weights[part], numerator);
        }
        const auto value = __float2bfloat16_rn(numerator / denominator);
        if constexpr (Epilogue) {
            result[feature] = __bfloat162float(value);
        } else {
            args.out[head * kMqaWidth + feature] = value;
        }
    }
    if constexpr (Epilogue) {
        // rotary_tail(out, inverse) then block_float_round(out, E4M3_E8M0), per head
        __syncthreads();
        for (int pair = t; pair < args.rotary_dim / 2; pair += kMqaWarps * 32) {
            const int feature = kMqaWidth - args.rotary_dim + 2 * pair;
            float a = result[feature], b = result[feature + 1];
            rotate_pair(a, b, position_i, args.frequency[pair], true);
            result[feature]     = a;
            result[feature + 1] = b;
        }
        __syncthreads();
        for (int group = warp; group < kMqaWidth / 32; group += kMqaWarps) {
            const int feature = group * 32 + lane;
            args.out[head * kMqaWidth + feature] =
                __float2bfloat16_rn(round_e4m3_e8m0(result[feature]));
        }
    }
}

// ---- shadow check ---------------------------------------------------------------------------
__global__ void compare_kernel(const std::uint16_t* a, const std::uint16_t* b, std::int64_t n,
                               unsigned* result) {
    for (auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        if (a[i] != b[i]) {
            atomicAdd(result, 1U);
            atomicMin(result + 1, unsigned(i));
        }
    }
}

// ---- routed combine -------------------------------------------------------------------------
struct CombineArgs {
    const float* columns[kMaxCombineColumns];
    const float* weights;
    const float* one;
    float* result;
    const float* post;
    const float* comb;
    float* residual;
    int count, streams, hidden;
};

__global__ void combine_kernel(CombineArgs args) {
    for (int feature = blockIdx.x * blockDim.x + threadIdx.x; feature < args.hidden;
         feature += gridDim.x * blockDim.x) {
        float current = args.result[feature];
        for (int route = 0; route < args.count; ++route) {
            // post_kernel, streams=1: post=weights[route], comb=one, residual=result
            float value = args.weights[route] * args.columns[route][feature];
            value       = fmaf(args.one[0], current, value);
            current     = value;
        }
        args.result[feature] = current;
        float old[4];
        for (int stream = 0; stream < args.streams; ++stream) {
            old[stream] = args.residual[std::int64_t(stream) * args.hidden + feature];
        }
        for (int target = 0; target < args.streams; ++target) {
            float value = args.post[target] * current;
            for (int source = 0; source < args.streams; ++source) {
                value = fmaf(args.comb[source * args.streams + target], old[source], value);
            }
            args.residual[std::int64_t(target) * args.hidden + feature] = value;
        }
    }
}

std::atomic<bool>& hc_tail_flag() {
    static std::atomic<bool> enabled{[] {
        const char* value = std::getenv("INFERNIX_DEEPSEEK_HC_TAIL_PARALLEL");
        return value != nullptr && value[0] == '1';
    }()};
    return enabled;
}

} // namespace

void set_hc_tail_parallel(bool enabled) noexcept {
    hc_tail_flag().store(enabled, std::memory_order_relaxed);
}

bool hc_tail_parallel() noexcept { return hc_tail_flag().load(std::memory_order_relaxed); }

bool hc_pre(const Tensor& residual, const Weight& fn, const Tensor& scale, const Tensor& base,
            int streams, float norm_eps, float hc_eps, int iterations, Tensor& mixes, Tensor& pre,
            Tensor& post, Tensor& comb, const Tensor* norm_mix, const Tensor* norm_weight,
            float rms_eps, Tensor* norm_out, Tensor* norm_out_f32, void* scratch,
            cudaStream_t stream) {
    if (streams < 1 || streams > 4 || residual.ne[0] % streams || iterations < 1 || !scratch ||
        reinterpret_cast<std::uintptr_t>(scratch) % 4) {
        return false;
    }
    const int width = residual.ne[0], hidden = width / streams, count = (2 + streams) * streams;
    if (!contiguous_vector(residual, DType::FP32, width) || !native_f32(fn, count, width) ||
        !contiguous_vector(scale, DType::FP32, 3) || !contiguous_vector(base, DType::FP32, count) ||
        !contiguous_vector(mixes, DType::FP32, count) ||
        !contiguous_vector(pre, DType::FP32, streams) ||
        !contiguous_vector(post, DType::FP32, streams) ||
        !contiguous_vector(comb, DType::FP32, streams * streams)) {
        return false;
    }
    if (norm_weight != nullptr) {
        if (hidden > kMaxHidden || norm_out == nullptr ||
            !contiguous_vector(*norm_weight, DType::FP32, hidden) ||
            !contiguous_vector(*norm_out, DType::BF16, hidden) ||
            (norm_out_f32 != nullptr && !contiguous_vector(*norm_out_f32, DType::FP32, hidden)) ||
            (norm_mix != nullptr && !contiguous_vector(*norm_mix, DType::FP32, streams))) {
            return false;
        }
    }
    auto* words = static_cast<unsigned*>(scratch);
    HcArgs args{static_cast<const float*>(residual.data),
                static_cast<const float*>(fn.qdata),
                static_cast<const float*>(scale.data),
                static_cast<const float*>(base.data),
                static_cast<float*>(mixes.data),
                static_cast<float*>(pre.data),
                static_cast<float*>(post.data),
                static_cast<float*>(comb.data),
                norm_mix ? static_cast<const float*>(norm_mix->data) : nullptr,
                norm_weight ? static_cast<const float*>(norm_weight->data) : nullptr,
                norm_out ? static_cast<__nv_bfloat16*>(norm_out->data) : nullptr,
                norm_out_f32 ? static_cast<float*>(norm_out_f32->data) : nullptr,
                words,
                reinterpret_cast<float*>(words + 2),
                reinterpret_cast<float*>(words + 4),
                width,
                streams,
                iterations,
                (count + 1) / 2,
                count,
                hidden,
                norm_weight != nullptr ? (hidden + kThreads - 1) / kThreads : 0,
                norm_eps,
                hc_eps,
                rms_eps,
                hc_tail_parallel() ? 1 : 0};
    const int blocks = args.mix_blocks + 1 + args.norm_blocks;
    hc_pre_kernel<<<blocks, kThreads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool query_kv_norm(const Tensor& query_a, const Tensor& query_norm, const Tensor& kv_raw,
                   const Tensor& kv_norm, float eps, const Tensor& positions,
                   const Tensor& sequences, const Tensor& frequency, int rotary_dim,
                   Tensor& query_out, Tensor& query_out_f32, Tensor& kv_out, Tensor& window,
                   cudaStream_t stream) {
    const int qw = query_a.ne[0], kw = kv_raw.ne[0];
    if (qw > kMaxHidden || kw > kMaxHidden || kw % 32 || rotary_dim <= 0 || rotary_dim % 2 ||
        rotary_dim > kw || !contiguous_vector(query_a, DType::FP32, qw) ||
        !contiguous_vector(query_norm, DType::FP32, qw) ||
        !contiguous_vector(query_out, DType::BF16, qw) ||
        !contiguous_vector(query_out_f32, DType::FP32, qw) ||
        !contiguous_vector(kv_raw, DType::FP32, kw) || !contiguous_vector(kv_norm, DType::FP32, kw) ||
        !contiguous_vector(kv_out, DType::BF16, kw) ||
        !contiguous_vector(positions, DType::I32, 1) ||
        !contiguous_vector(sequences, DType::I32, 1) ||
        !contiguous_vector(frequency, DType::FP32, rotary_dim / 2) || window.data == nullptr ||
        window.dtype != DType::BF16 || window.ne[0] != kw || window.ne[1] <= 0 ||
        window.nb[0] != 2 || window.nb[1] != std::int64_t(kw) * 2 || window.nb[2] % 2) {
        return false;
    }
    QkvArgs args{static_cast<const float*>(query_a.data),
                 static_cast<const float*>(query_norm.data),
                 static_cast<__nv_bfloat16*>(query_out.data),
                 static_cast<float*>(query_out_f32.data),
                 static_cast<const float*>(kv_raw.data),
                 static_cast<const float*>(kv_norm.data),
                 static_cast<__nv_bfloat16*>(kv_out.data),
                 static_cast<__nv_bfloat16*>(window.data),
                 static_cast<const std::int32_t*>(positions.data),
                 static_cast<const std::int32_t*>(sequences.data),
                 static_cast<const float*>(frequency.data),
                 window.nb[2] / 2,
                 qw,
                 kw,
                 rotary_dim,
                 window.ne[1],
                 eps};
    query_kv_kernel<<<2, kThreads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool projection_f32(const Tensor& input, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const int rows = weight.n, k = weight.k;
    if (!native_f32(weight, rows, k) || !contiguous_vector(out, DType::FP32, rows) ||
        (input.dtype != DType::FP32 && input.dtype != DType::BF16) ||
        !contiguous_vector(input, input.dtype, k)) {
        return false;
    }
    const int blocks = (rows + 1) / 2;
    if (input.dtype == DType::FP32) {
        projection_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const float*>(input.data), static_cast<const float*>(weight.qdata),
            static_cast<float*>(out.data), rows, k);
    } else {
        projection_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input.data), static_cast<const float*>(weight.qdata),
            static_cast<float*>(out.data), rows, k);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool sparse_mqa_fp32(const Tensor& query, const Tensor& window, const Tensor& positions,
                     const Tensor& sequences, const Tensor& sinks, int window_size,
                     const Tensor* compressed, const Tensor* selected, float scale, Tensor& out,
                     const Tensor* epilogue_frequency, int rotary_dim, cudaStream_t stream) {
    const int width = query.ne[0], heads = query.ne[1], tokens = query.ne[2];
    const auto volume = [&](const Tensor& value, int rows) {
        return value.data && value.dtype == DType::BF16 && value.ne[0] == width &&
               value.ne[1] == rows && value.ne[3] == 1 && value.nb[0] == 2 &&
               value.nb[1] == std::int64_t(width) * 2 && value.nb[2] % 2 == 0;
    };
    if (width != kMqaWidth || tokens != 1 || heads <= 0 || window_size <= 0 ||
        window_size > window.ne[1] || !std::isfinite(scale) ||
        (compressed == nullptr) != (selected == nullptr) || !volume(query, heads) ||
        !volume(out, heads) || out.ne[2] != 1 || !volume(window, window.ne[1]) ||
        !contiguous_vector(positions, DType::I32, 1) ||
        !contiguous_vector(sequences, DType::I32, 1) ||
        !contiguous_vector(sinks, DType::FP32, heads)) {
        return false;
    }
    int selected_count = 0;
    if (compressed != nullptr) {
        if (!volume(*compressed, compressed->ne[1]) || compressed->ne[2] != window.ne[2] ||
            selected->data == nullptr || selected->dtype != DType::I32 || selected->ne[0] <= 0 ||
            selected->ne[1] != 1 || !selected->is_contiguous()) {
            return false;
        }
        selected_count = selected->ne[0];
    }
    if (window_size + selected_count > kMqaMaxRows) { return false; }
    if (epilogue_frequency != nullptr &&
        (rotary_dim <= 0 || rotary_dim % 2 || rotary_dim > width ||
         !contiguous_vector(*epilogue_frequency, DType::FP32, rotary_dim / 2))) {
        return false;
    }
    MqaArgs args{static_cast<const __nv_bfloat16*>(query.data),
                 static_cast<const __nv_bfloat16*>(window.data),
                 compressed ? static_cast<const __nv_bfloat16*>(compressed->data) : nullptr,
                 static_cast<const std::int32_t*>(positions.data),
                 static_cast<const std::int32_t*>(sequences.data),
                 selected ? static_cast<const std::int32_t*>(selected->data) : nullptr,
                 static_cast<const float*>(sinks.data),
                 epilogue_frequency ? static_cast<const float*>(epilogue_frequency->data)
                                    : nullptr,
                 static_cast<__nv_bfloat16*>(out.data),
                 window.nb[2] / 2,
                 compressed ? compressed->nb[2] / 2 : 0,
                 heads,
                 window.ne[1],
                 window_size,
                 selected_count,
                 rotary_dim,
                 scale};
    if (epilogue_frequency != nullptr) {
        mqa_kernel<true><<<heads, kMqaWarps * 32, 0, stream>>>(args);
    } else {
        mqa_kernel<false><<<heads, kMqaWarps * 32, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool routed_combine(const float* const* columns, int count, const Tensor& weights,
                    const Tensor& one, Tensor& result, const Tensor& post, const Tensor& comb,
                    int streams, Tensor& residual, cudaStream_t stream) {
    if (count < 0 || count > kMaxCombineColumns || streams < 1 || streams > 4 ||
        residual.ne[0] % streams) {
        return false;
    }
    const int hidden = residual.ne[0] / streams;
    if (!contiguous_vector(residual, DType::FP32, residual.ne[0]) ||
        !contiguous_vector(result, DType::FP32, hidden) || weights.data == nullptr ||
        weights.dtype != DType::FP32 || weights.numel() < count || one.data == nullptr ||
        one.dtype != DType::FP32 || !contiguous_vector(post, DType::FP32, streams) ||
        !contiguous_vector(comb, DType::FP32, streams * streams)) {
        return false;
    }
    CombineArgs args{};
    for (int route = 0; route < count; ++route) {
        if (columns[route] == nullptr) { return false; }
        args.columns[route] = columns[route];
    }
    args.weights  = static_cast<const float*>(weights.data);
    args.one      = static_cast<const float*>(one.data);
    args.result   = static_cast<float*>(result.data);
    args.post     = static_cast<const float*>(post.data);
    args.comb     = static_cast<const float*>(comb.data);
    args.residual = static_cast<float*>(residual.data);
    args.count    = count;
    args.streams  = streams;
    args.hidden   = hidden;
    const int blocks = std::min((hidden + 255) / 256, 1024);
    combine_kernel<<<blocks, 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool compare_bf16(const Tensor& a, const Tensor& b, unsigned* result, cudaStream_t stream) {
    if (a.data == nullptr || b.data == nullptr || a.dtype != DType::BF16 ||
        b.dtype != DType::BF16 || a.numel() != b.numel() || !a.is_contiguous() ||
        !b.is_contiguous() || result == nullptr) {
        return false;
    }
    const auto n = std::int64_t(a.numel());
    compare_kernel<<<int(std::min<std::int64_t>((n + 255) / 256, 1024)), 256, 0, stream>>>(
        static_cast<const std::uint16_t*>(a.data), static_cast<const std::uint16_t*>(b.data), n,
        result);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

}

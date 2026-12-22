#include "infernix/ops/sparse_mqa_prefill.h"

#include "core/device.h"
#include "ops/common/warp.cuh"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace infernix::ops {
namespace {

void vector(const Tensor& value, DType dtype, int width) {
    if (value.data == nullptr || value.dtype != dtype || width <= 0 || value.ne[0] != width ||
        value.ne[1] != 1 || value.ne[2] != 1 || value.ne[3] != 1 || !value.is_contiguous()) {
        throw std::invalid_argument("sparse MQA prefill: malformed vector");
    }
}

void volume(const Tensor& value, int width, int heads, int tokens) {
    const auto slab = std::int64_t(width) * heads * 2;
    if (value.data == nullptr || value.dtype != DType::BF16 || width <= 0 || heads <= 0 ||
        tokens <= 0 || value.ne[0] != width || value.ne[1] != heads || value.ne[2] != tokens ||
        value.ne[3] != 1 || value.nb[0] != 2 || value.nb[1] != std::int64_t(width) * 2 ||
        value.nb[2] < slab || value.nb[2] % 2 != 0 ||
        value.nb[2] > (std::numeric_limits<std::int64_t>::max() - slab) / tokens) {
        throw std::invalid_argument("sparse MQA prefill: malformed BF16 volume");
    }
}

void matrix(const Tensor& value, DType dtype, int width, int columns, bool packed) {
    const auto element_bytes = dtype == DType::I32 ? 4 : 2;
    const auto row_bytes = std::int64_t(width) * element_bytes;
    if (value.data == nullptr || value.dtype != dtype || width <= 0 || columns <= 0 ||
        value.ne[0] != width || value.ne[1] != columns || value.ne[2] != 1 || value.ne[3] != 1 ||
        value.nb[0] != element_bytes || value.nb[1] < row_bytes ||
        value.nb[1] % element_bytes != 0 || (packed && value.nb[1] != row_bytes) ||
        value.nb[1] > (std::numeric_limits<std::int64_t>::max() - row_bytes) / columns) {
        throw std::invalid_argument("sparse MQA prefill: malformed matrix");
    }
}

struct Attention {
    const __nv_bfloat16* query;
    const __nv_bfloat16* old_window;
    const __nv_bfloat16* chunk_kv;
    const __nv_bfloat16* compressed;
    const std::int32_t* selected;
    const std::int32_t* selected_counts;
    const float* sinks;
    __nv_bfloat16* out;
    std::int64_t query_pitch, chunk_pitch, selected_pitch, output_pitch, jobs;
    int width, heads, ring, window_size, begin, selected_count;
    float scale;
    int first; // query column t is chunk column first + t (sparse_mqa_prefill_tile)
};

__device__ __forceinline__ const __nv_bfloat16* window_row(const Attention& args,
                                                         std::int64_t position) {
    if (position < args.begin) {
        return args.old_window + (position % args.ring) * args.width;
    }
    return args.chunk_kv + (position - args.begin) * args.chunk_pitch;
}

__global__ void attention_fp64_kernel(Attention args) {
    const int lane = threadIdx.x % 32;
    for (auto job = std::int64_t(blockIdx.x) * 4 + threadIdx.x / 32; job < args.jobs;
         job += std::int64_t(gridDim.x) * 4) {
        const auto token = job / args.heads, head = job % args.heads;
        const auto position = std::int64_t(args.begin) + args.first + token;
        const auto first = max(std::int64_t(0), position - args.window_size + 1);
        const int window_count = static_cast<int>(position - first + 1);
        const int selected_count = args.selected_counts == nullptr
                                       ? args.selected_count : args.selected_counts[token];
        double query[16] = {}, accumulator[16] = {};
        for (int part = 0; part < 16; ++part) {
            const int feature = lane + part * 32;
            if (feature < args.width) {
                query[part] = __bfloat162float(
                    args.query[token * args.query_pitch + head * args.width + feature]);
            }
        }
        double maximum = args.sinks[head], denominator = 1;
        const auto count = std::int64_t(window_count) + selected_count;
        for (std::int64_t index = 0; index < count; ++index) {
            const __nv_bfloat16* key;
            if (index < window_count) {
                key = window_row(args, first + index);
            } else {
                const int row = args.selected[token * args.selected_pitch + index - window_count];
                if (row < 0) { continue; }
                key = args.compressed + std::int64_t(row) * args.width;
            }
            double values[16] = {}, dot = 0;
            for (int part = 0; part < 16; ++part) {
                const int feature = lane + part * 32;
                if (feature < args.width) {
                    values[part] = __bfloat162float(key[feature]);
                    dot += query[part] * values[part];
                }
            }
            const double score = warp_sum(dot) * args.scale;
            const double next_maximum = fmax(maximum, score);
            const double old_mass = exp(maximum - next_maximum);
            const double new_mass = exp(score - next_maximum);
            denominator = denominator * old_mass + new_mass;
            maximum = next_maximum;
            for (int part = 0; part < 16; ++part) {
                accumulator[part] = accumulator[part] * old_mass + new_mass * values[part];
            }
        }
        for (int part = 0; part < 16; ++part) {
            const int feature = lane + part * 32;
            if (feature < args.width) {
                args.out[token * args.output_pitch + head * args.width + feature] =
                    __float2bfloat16_rn(float(accumulator[part] / denominator));
            }
        }
    }
}

template <int Warps>
__global__ void attention_partitioned_fp32_kernel(Attention args) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    __shared__ float partial[Warps][512];
    __shared__ float maxima[Warps], denominators[Warps], weights[Warps];
    __shared__ float denominator;
    for (auto job = std::int64_t(blockIdx.x); job < args.jobs; job += gridDim.x) {
        const auto token = job / args.heads, head = job % args.heads;
        const auto position = std::int64_t(args.begin) + args.first + token;
        const auto first = max(std::int64_t(0), position - args.window_size + 1);
        const auto window_count = position - first + 1;
        const int selected_count = args.selected_counts == nullptr
                                       ? args.selected_count : args.selected_counts[token];
        const auto count = window_count + selected_count;
        float query[16]{}, accumulator[16]{};
        for (int part = 0; part < 16; ++part) {
            const int feature = lane + part * 32;
            if (feature < args.width) {
                query[part] = __bfloat162float(
                    args.query[token * args.query_pitch + head * args.width + feature]);
            }
        }
        float maximum = warp == 0 ? args.sinks[head] : -CUDART_INF_F;
        float mass = warp == 0 ? 1.0F : 0.0F;
        const auto begin = count * warp / Warps, end = count * (warp + 1) / Warps;
        for (auto index = begin; index < end; ++index) {
            const __nv_bfloat16* key;
            if (index < window_count) {
                key = window_row(args, first + index);
            } else {
                const int row = args.selected[token * args.selected_pitch + index - window_count];
                if (row < 0) { continue; }
                key = args.compressed + std::int64_t(row) * args.width;
            }
            float values[16]{}, dot = 0;
            for (int part = 0; part < 16; ++part) {
                const int feature = lane + part * 32;
                if (feature < args.width) {
                    values[part] = __bfloat162float(key[feature]);
                    dot += query[part] * values[part];
                }
            }
            const float score = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * args.scale;
            const float next_maximum = fmaxf(maximum, score);
            const float old_mass = expf(maximum - next_maximum);
            const float new_mass = expf(score - next_maximum);
            mass = mass * old_mass + new_mass;
            maximum = next_maximum;
            for (int part = 0; part < 16; ++part) {
                accumulator[part] = accumulator[part] * old_mass + new_mass * values[part];
            }
        }
        if (lane == 0) {
            maxima[warp] = maximum;
            denominators[warp] = mass;
        }
        for (int part = 0; part < 16; ++part) {
            const int feature = lane + part * 32;
            if (feature < args.width) { partial[warp][feature] = accumulator[part]; }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float maximum_all = maxima[0];
            for (int part = 1; part < Warps; ++part) {
                maximum_all = fmaxf(maximum_all, maxima[part]);
            }
            float mass_all = 0;
            for (int part = 0; part < Warps; ++part) {
                weights[part] = expf(maxima[part] - maximum_all);
                mass_all += denominators[part] * weights[part];
            }
            denominator = mass_all;
        }
        __syncthreads();
        for (int feature = threadIdx.x; feature < args.width; feature += blockDim.x) {
            float numerator = 0;
            for (int part = 0; part < Warps; ++part) {
                numerator += partial[part][feature] * weights[part];
            }
            args.out[token * args.output_pitch + head * args.width + feature] =
                __float2bfloat16_rn(numerator / denominator);
        }
        __syncthreads();
    }
}

// One CTA owns two adjacent heads. Each warp visits exactly the same eighth
// of the logical list as in attention_partitioned_fp32_kernel for both heads.
__global__ void attention_pair_inverse_kernel(Attention args, const float* frequency) {
    constexpr int Warps = 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float partial[2][Warps][512];
    __shared__ float maxima[2][Warps], denominators[2][Warps], weights[2][Warps];
    __shared__ float denominator[2];
    for (auto job = std::int64_t(blockIdx.x) * 2; job < args.jobs; job += 2 * gridDim.x) {
        const auto token = job / args.heads, head = job % args.heads;
        const auto position = std::int64_t(args.begin) + args.first + token;
        const auto first = max(std::int64_t(0), position - args.window_size + 1);
        const auto window_count = position - first + 1;
        const auto count = window_count + (args.selected_counts == nullptr
            ? args.selected_count : args.selected_counts[token]);
        float query[2][16], accumulator[2][16]{}, maximum[2], mass[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            maximum[h] = warp == 0 ? args.sinks[head + h] : -CUDART_INF_F;
            mass[h] = warp == 0 ? 1.0F : 0.0F;
#pragma unroll
            for (int part = 0; part < 16; ++part) {
                query[h][part] = __bfloat162float(
                    args.query[token * args.query_pitch + (head + h) * 512 + lane + part * 32]);
            }
        }
        const auto begin = count * warp / Warps, end = count * (warp + 1) / Warps;
        for (auto index = begin; index < end; ++index) {
            const __nv_bfloat16* key;
            if (index < window_count) {
                key = window_row(args, first + index);
            } else {
                const int row = args.selected[token * args.selected_pitch + index - window_count];
                if (row < 0) { continue; }
                key = args.compressed + std::int64_t(row) * 512;
            }
            float values[16], dot[2]{};
#pragma unroll
            for (int part = 0; part < 16; ++part) {
                values[part] = __bfloat162float(key[lane + part * 32]);
                dot[0] += query[0][part] * values[part];
                dot[1] += query[1][part] * values[part];
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float score = __shfl_sync(0xffffffffu, warp_sum(dot[h]), 0) * args.scale;
                const float next_maximum = fmaxf(maximum[h], score);
                const float old_mass = expf(maximum[h] - next_maximum);
                const float new_mass = expf(score - next_maximum);
                mass[h] = mass[h] * old_mass + new_mass;
                maximum[h] = next_maximum;
#pragma unroll
                for (int part = 0; part < 16; ++part) {
                    accumulator[h][part] =
                        accumulator[h][part] * old_mass + new_mass * values[part];
                }
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (lane == 0) {
                maxima[h][warp] = maximum[h];
                denominators[h][warp] = mass[h];
            }
#pragma unroll
            for (int part = 0; part < 16; ++part) {
                partial[h][warp][lane + part * 32] = accumulator[h][part];
            }
        }
        __syncthreads();
        if (threadIdx.x < 2) {
            const int h = threadIdx.x;
            float peak = maxima[h][0];
            for (int i = 1; i < Warps; ++i) { peak = fmaxf(peak, maxima[h][i]); }
            float total = 0;
            for (int i = 0; i < Warps; ++i) {
                weights[h][i] = expf(maxima[h][i] - peak);
                total += denominators[h][i] * weights[h][i];
            }
            denominator[h] = total;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int half_index = 0; half_index < 2; ++half_index) {
                const int feature = threadIdx.x + 256 * half_index;
                float numerator = 0;
                for (int i = 0; i < Warps; ++i) {
                    numerator += partial[h][i][feature] * weights[h][i];
                }
                auto value = __float2bfloat16_rn(numerator / denominator[h]);
                // Complete warps only. Keep the BF16 boundary and rotary_tail's
                // operand order, including which product rounds before the FMA.
                if (feature >= 448) {
                    const float own = __bfloat162float(value);
                    const float other = __shfl_xor_sync(0xffffffffu, own, 1);
                    const float angle = -__fmul_rn(float(position), frequency[(feature - 448) / 2]);
                    float sine, cosine;
                    sincosf(angle, &sine, &cosine);
                    value = __float2bfloat16_rn((lane & 1) ? fmaf(other, sine, own * cosine)
                                                           : fmaf(own, cosine, -other * sine));
                }
                args.out[token * args.output_pitch + (head + h) * 512 + feature] = value;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ unsigned pack_mqa(__nv_bfloat16 x, __nv_bfloat16 y) {
    return __bfloat16_as_ushort(x) | (unsigned(__bfloat16_as_ushort(y)) << 16);
}

// Each warp owns 128 features of 16 heads. Share a 16-key tile across all
// four warps and combine their QK partials before the online softmax.
__global__ void attention_mma_kernel(Attention args, const float* frequency) {
    __shared__ __align__(16) __nv_bfloat16 kv[16][520];
    __shared__ float scores[4][8][32];
    __shared__ int valid[16];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int g = lane / 4, t = lane % 4;
    for (auto job = std::int64_t(blockIdx.x) * 16; job < args.jobs; job += 16 * gridDim.x) {
        const auto token = job / args.heads, head = job % args.heads;
        const auto position = std::int64_t(args.begin) + args.first + token;
        const auto first = max(std::int64_t(0), position - args.window_size + 1);
        const auto window = position - first + 1;
        const auto count = window + (args.selected_counts ? args.selected_counts[token] : args.selected_count);
        unsigned q[8][4];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto* p = args.query + token * args.query_pitch + (head + g + 8 * (i % 2)) * 512
                                + warp * 128 + k * 16 + 8 * (i / 2) + 2 * t;
                q[k][i] = pack_mqa(p[0], p[1]);
            }
        }
        float acc[16][4]{};
        float peak[2] = {args.sinks[head + g], args.sinks[head + g + 8]};
        float mass[2] = {1, 1};
        for (std::int64_t base = 0; base < count; base += 16) {
#pragma unroll
            for (int r = warp; r < 16; r += 4) {
                const auto index = base + r;
                const __nv_bfloat16* key = nullptr;
                if (index < window) {
                    key = window_row(args, first + index);
                } else if (index < count) {
                    const int row = args.selected[token * args.selected_pitch + index - window];
                    if (row >= 0) { key = args.compressed + std::int64_t(row) * 512; }
                }
                if (!lane) { valid[r] = key != nullptr; }
#pragma unroll
                for (int d = lane; d < 512; d += 32) {
                    kv[r][d] = key ? key[d] : __float2bfloat16_rn(0.0F);
                }
            }
            __syncthreads();
            float dot[2][4]{};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    unsigned b0, b1;
                    ldmatrix_x2(b0, b1, smem_addr(&kv[8 * j + lane % 8]
                                [warp * 128 + 16 * k + 8 * ((lane / 8) % 2)]));
                    mma_bf16(dot[j][0], dot[j][1], dot[j][2], dot[j][3],
                             q[k][0], q[k][1], q[k][2], q[k][3], b0, b1);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) { scores[warp][i][lane] = dot[i / 4][i % 4]; }
            __syncthreads();
            unsigned high[4], low[4];
            float rescale[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float p[4], maximum = peak[h];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int slot = 4 * (i / 2) + h * 2 + i % 2;
                    float score = scores[0][slot][lane] + scores[1][slot][lane]
                                + scores[2][slot][lane] + scores[3][slot][lane];
                    p[i] = valid[8 * (i / 2) + 2 * t + i % 2] ? score * args.scale : -CUDART_INF_F;
                    maximum = fmaxf(maximum, p[i]);
                }
                maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 1));
                maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 2));
                rescale[h] = expf(peak[h] - maximum);
                peak[h] = maximum;
                float sum = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    p[i] = expf(p[i] - maximum);
                    sum += p[i];
                }
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                mass[h] = mass[h] * rescale[h] + sum;
                // Keep the BF16 rounding residual as a second PV product.
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const auto a = __float2bfloat16_rn(p[2 * j]);
                    const auto b = __float2bfloat16_rn(p[2 * j + 1]);
                    high[2 * j + h] = pack_mqa(a, b);
                    low[2 * j + h] = pack_mqa(__float2bfloat16_rn(p[2 * j] - __bfloat162float(a)),
                                               __float2bfloat16_rn(p[2 * j + 1] - __bfloat162float(b)));
                }
            }
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                unsigned v0, v1;
                ldmatrix_x2_t(v0, v1, smem_addr(&kv[lane % 16][warp * 128 + 8 * k]));
                float a = 0, b = 0, c = 0, d = 0;
                mma_bf16(a, b, c, d, high[0], high[1], high[2], high[3], v0, v1);
                mma_bf16(a, b, c, d, low[0], low[1], low[2], low[3], v0, v1);
                acc[k][0] = acc[k][0] * rescale[0] + a;
                acc[k][1] = acc[k][1] * rescale[0] + b;
                acc[k][2] = acc[k][2] * rescale[1] + c;
                acc[k][3] = acc[k][3] * rescale[1] + d;
            }
            __syncthreads();
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int feature = warp * 128 + k * 8 + 2 * t;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                auto a = __float2bfloat16_rn(acc[k][2 * h] / mass[h]);
                auto b = __float2bfloat16_rn(acc[k][2 * h + 1] / mass[h]);
                if (frequency && feature >= 448) {
                    const float x = __bfloat162float(a), y = __bfloat162float(b);
                    float sine, cosine;
                    sincosf(-__fmul_rn(float(position), frequency[(feature - 448) / 2]), &sine, &cosine);
                    a = __float2bfloat16_rn(fmaf(x, cosine, -y * sine));
                    b = __float2bfloat16_rn(fmaf(x, sine, y * cosine));
                }
                auto* out = args.out + token * args.output_pitch + (head + g + 8 * h) * 512 + feature;
                out[0] = a;
                out[1] = b;
            }
        }
    }
}

template <int Warps, typename Accumulation>
__global__ void attention_partitioned_fp64_kernel(Attention args) {
    static_assert(std::is_same_v<Accumulation, double>);
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    __shared__ Accumulation partial[Warps][512];
    __shared__ Accumulation maxima[Warps], denominators[Warps], weights[Warps];
    __shared__ Accumulation denominator;
    for (auto job = std::int64_t(blockIdx.x); job < args.jobs; job += gridDim.x) {
        const auto token = job / args.heads, head = job % args.heads;
        const auto position = std::int64_t(args.begin) + args.first + token;
        const auto first = max(std::int64_t(0), position - args.window_size + 1);
        const auto window_count = position - first + 1;
        const int selected_count = args.selected_counts == nullptr
                                       ? args.selected_count : args.selected_counts[token];
        const auto count = window_count + selected_count;
        Accumulation query[16]{}, accumulator[16]{};
        for (int part = 0; part < 16; ++part) {
            const int feature = lane + part * 32;
            if (feature < args.width) {
                query[part] = __bfloat162float(
                    args.query[token * args.query_pitch + head * args.width + feature]);
            }
        }
        Accumulation maximum = warp == 0 ? double(args.sinks[head]) : -CUDART_INF;
        Accumulation mass = warp == 0 ? 1.0F : 0.0F;
        const auto begin = count * warp / Warps, end = count * (warp + 1) / Warps;
        for (auto index = begin; index < end; ++index) {
            const __nv_bfloat16* key;
            if (index < window_count) {
                key = window_row(args, first + index);
            } else {
                const int row = args.selected[token * args.selected_pitch + index - window_count];
                if (row < 0) { continue; }
                key = args.compressed + std::int64_t(row) * args.width;
            }
            Accumulation values[16]{}, dot = 0;
            for (int part = 0; part < 16; ++part) {
                const int feature = lane + part * 32;
                if (feature < args.width) {
                    values[part] = __bfloat162float(key[feature]);
                    dot += query[part] * values[part];
                }
            }
            const Accumulation score = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * args.scale;
            Accumulation next_maximum, old_mass, new_mass;
            next_maximum = lane == 0 ? fmax(maximum, score) : 0;
            old_mass = lane == 0 ? exp(maximum - next_maximum) : 0;
            new_mass = lane == 0 ? exp(score - next_maximum) : 0;
            next_maximum = __shfl_sync(0xffffffffu, next_maximum, 0);
            old_mass = __shfl_sync(0xffffffffu, old_mass, 0);
            new_mass = __shfl_sync(0xffffffffu, new_mass, 0);
            mass = mass * old_mass + new_mass;
            maximum = next_maximum;
            for (int part = 0; part < 16; ++part) {
                accumulator[part] = accumulator[part] * old_mass + new_mass * values[part];
            }
        }
        if (lane == 0) {
            maxima[warp] = maximum;
            denominators[warp] = mass;
        }
        for (int part = 0; part < 16; ++part) {
            const int feature = lane + part * 32;
            if (feature < args.width) { partial[warp][feature] = accumulator[part]; }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            Accumulation maximum_all = maxima[0];
            for (int part = 1; part < Warps; ++part) {
                maximum_all = fmax(maximum_all, maxima[part]);
            }
            Accumulation mass_all = 0;
            for (int part = 0; part < Warps; ++part) {
                weights[part] = exp(maxima[part] - maximum_all);
                mass_all += denominators[part] * weights[part];
            }
            denominator = mass_all;
        }
        __syncthreads();
        for (int feature = threadIdx.x; feature < args.width; feature += blockDim.x) {
            Accumulation numerator = 0;
            for (int part = 0; part < Warps; ++part) {
                numerator += partial[part][feature] * weights[part];
            }
            args.out[token * args.output_pitch + head * args.width + feature] =
                __float2bfloat16_rn(float(numerator / denominator));
        }
        __syncthreads();
    }
}

}

void sparse_mqa_prefill(const Tensor& query, const Tensor& old_window, const Tensor& chunk_kv,
                        std::int32_t begin, const Tensor& sinks, std::int32_t window_size,
                        const Tensor* compressed, const Tensor* selected,
                        const Tensor* selected_counts, float scale, Tensor& out,
                        cudaStream_t stream, SparseMqaPrecision precision, bool fp64_partitioned) {
    sparse_mqa_prefill_tile(query, old_window, chunk_kv, begin, 0, sinks, window_size, compressed,
                            selected, selected_counts, scale, out, stream, precision,
                            fp64_partitioned);
}

static void prefill_tile_impl(const Tensor& query, const Tensor& old_window,
                             const Tensor& chunk_kv, std::int32_t begin, std::int32_t first,
                             const Tensor& sinks, std::int32_t window_size,
                             const Tensor* compressed, const Tensor* selected,
                             const Tensor* selected_counts, float scale, Tensor& out,
                             cudaStream_t stream, SparseMqaPrecision precision,
                             bool fp64_partitioned, const Tensor* inverse_frequency, bool mma) {
    if (fp64_partitioned && precision != SparseMqaPrecision::fp64) {
        throw std::invalid_argument("sparse MQA prefill: partitioned FP64 requires FP64 precision");
    }
    const int width = query.ne[0], heads = query.ne[1], tokens = query.ne[2];
    if (first < 0 || (tokens > 0 && first > std::numeric_limits<std::int32_t>::max() - tokens)) {
        throw std::invalid_argument("sparse MQA prefill: invalid tile offset");
    }
    if (width < 1 || width > 512 || heads <= 0 || tokens <= 0 || window_size <= 0 ||
        window_size > old_window.ne[1] || begin < 0 ||
        (tokens > 0 && begin > std::numeric_limits<std::int32_t>::max() - (first + tokens - 1)) ||
        !std::isfinite(scale) || (compressed == nullptr) != (selected == nullptr) ||
        (selected_counts != nullptr && selected == nullptr) ||
        (precision != SparseMqaPrecision::fp64 && precision != SparseMqaPrecision::fp32)) {
        throw std::invalid_argument("sparse MQA prefill: invalid geometry, scale or bank pair");
    }
    volume(query, width, heads, tokens);
    volume(out, width, heads, tokens);
    matrix(old_window, DType::BF16, width, old_window.ne[1], true);
    matrix(chunk_kv, DType::BF16, width, first + tokens, false);
    vector(sinks, DType::FP32, heads);
    if (compressed != nullptr) {
        matrix(*compressed, DType::BF16, width, compressed->ne[1], true);
        matrix(*selected, DType::I32, selected->ne[0], tokens, false);
    }
    if (selected_counts != nullptr) { vector(*selected_counts, DType::I32, tokens); }
    const auto jobs = std::int64_t(heads) * tokens;
    Attention args{static_cast<const __nv_bfloat16*>(query.data),
                   static_cast<const __nv_bfloat16*>(old_window.data),
                   static_cast<const __nv_bfloat16*>(chunk_kv.data),
                   compressed == nullptr ? nullptr
                                         : static_cast<const __nv_bfloat16*>(compressed->data),
                   selected == nullptr ? nullptr : static_cast<const std::int32_t*>(selected->data),
                   selected_counts == nullptr ? nullptr
                                  : static_cast<const std::int32_t*>(selected_counts->data),
                   static_cast<const float*>(sinks.data),
                   static_cast<__nv_bfloat16*>(out.data),
                   query.nb[2] / 2,
                   chunk_kv.nb[1] / 2,
                   selected == nullptr ? 0 : selected->nb[1] / 4,
                   out.nb[2] / 2,
                   jobs,
                   width,
                   heads,
                   old_window.ne[1],
                   window_size,
                   begin,
                   selected == nullptr ? 0 : selected->ne[0],
                   scale,
                   first};
    if (mma) {
        if (precision != SparseMqaPrecision::fp32 || width != 512 || heads % 16 != 0) {
            throw std::invalid_argument("sparse MQA prefill: invalid MMA profile");
        }
        if (inverse_frequency) { vector(*inverse_frequency, DType::FP32, 32); }
        const auto blocks = static_cast<int>(std::min<std::int64_t>(jobs / 16, 65535));
        attention_mma_kernel<<<blocks, 128, 0, stream>>>(
            args, inverse_frequency ? static_cast<const float*>(inverse_frequency->data) : nullptr);
    } else if (inverse_frequency != nullptr) {
        if (precision != SparseMqaPrecision::fp32 || width != 512 || heads % 2 != 0) {
            throw std::invalid_argument("sparse MQA prefill: invalid inverse rotary profile");
        }
        vector(*inverse_frequency, DType::FP32, 32);
        const auto blocks = static_cast<int>(std::min<std::int64_t>(jobs / 2, 65535));
        attention_pair_inverse_kernel<<<blocks, 256, 0, stream>>>(
            args, static_cast<const float*>(inverse_frequency->data));
    } else if (precision == SparseMqaPrecision::fp32) {
        const auto blocks = static_cast<int>(std::min<std::int64_t>(jobs, 65535));
        attention_partitioned_fp32_kernel<8><<<blocks, 256, 0, stream>>>(args);
    } else if (fp64_partitioned) {
        const auto blocks = static_cast<int>(std::min<std::int64_t>(jobs, 65535));
        attention_partitioned_fp64_kernel<8, double><<<blocks, 256, 0, stream>>>(args);
    } else {
        const auto blocks = static_cast<int>(std::min<std::int64_t>((jobs + 3) / 4, 65535));
        attention_fp64_kernel<<<blocks, 128, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

void sparse_mqa_prefill_tile(const Tensor& query, const Tensor& old_window,
                             const Tensor& chunk_kv, std::int32_t begin, std::int32_t first,
                             const Tensor& sinks, std::int32_t window_size,
                             const Tensor* compressed, const Tensor* selected,
                             const Tensor* selected_counts, float scale, Tensor& out,
                             cudaStream_t stream, SparseMqaPrecision precision,
                             bool fp64_partitioned, const Tensor* inverse_frequency) {
    prefill_tile_impl(query, old_window, chunk_kv, begin, first, sinks, window_size, compressed,
                      selected, selected_counts, scale, out, stream, precision, fp64_partitioned,
                      inverse_frequency, false);
}

void sparse_mqa_prefill_tile_mma(const Tensor& query, const Tensor& old_window,
                             const Tensor& chunk_kv, std::int32_t begin, std::int32_t first,
                             const Tensor& sinks, std::int32_t window_size,
                             const Tensor* compressed, const Tensor* selected,
                             const Tensor* selected_counts, float scale, Tensor& out,
                             cudaStream_t stream, SparseMqaPrecision precision,
                             bool fp64_partitioned, const Tensor* inverse_frequency) {
    prefill_tile_impl(query, old_window, chunk_kv, begin, first, sinks, window_size, compressed,
                      selected, selected_counts, scale, out, stream, precision, fp64_partitioned,
                      inverse_frequency, true);
}

}

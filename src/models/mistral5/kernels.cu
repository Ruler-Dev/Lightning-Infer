#include "models/mistral5/kernels.h"

#include "core/device.h"
#include "ops/linear/gguf/blocks_cuda.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_residual.cuh"

#include <cuda_fp16.h>
#include <cstdlib>
#include <type_traits>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace infernix::models::mistral5::kernels {
namespace {

constexpr int kThreads = 256;

__device__ inline double sigmoid_d(double x) {
    return x >= 0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x));
}
__device__ inline float silu_f(float x) { return static_cast<float>(x * sigmoid_d(x)); }
__device__ inline double softplus_d(double x) { return x > 0 ? x + log1p(exp(-x)) : log1p(exp(x)); }

// Sum of one double per thread over the block; the result is in shared[0].
__device__ inline double block_sum(double* shared, double value) {
    shared[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) { shared[threadIdx.x] += shared[threadIdx.x + stride]; }
        __syncthreads();
    }
    const double total = shared[0];
    __syncthreads();
    return total;
}

__device__ inline double block_max(double* shared, double value) {
    shared[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] = fmax(shared[threadIdx.x], shared[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const double total = shared[0];
    __syncthreads();
    return total;
}

struct Scalars {
    float value[4];
};

__global__ void wide_read_rms_kernel(const float* residual, int streams, int width, Scalars mix,
                                     const float* gain, float eps, float* out) {
    __shared__ double shared[kThreads];
    residual += static_cast<long long>(blockIdx.x) * streams * width; // one block per token
    out += static_cast<long long>(blockIdx.x) * width;
    double squares = 0;
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        double sum = 0;
        for (int s = 0; s < streams; ++s) {
            sum += static_cast<double>(mix.value[s]) * residual[static_cast<long long>(s) * width + d];
        }
        const float mixed = static_cast<float>(sum);
        out[d] = mixed;
        squares += static_cast<double>(mixed) * mixed;
    }
    const double inverse = 1.0 / sqrt(block_sum(shared, squares) / width + static_cast<double>(eps));
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        out[d] = static_cast<float>(out[d] * inverse * gain[d]);
    }
}

__global__ void wide_write_kernel(float* residual, int streams, int width, const float* update,
                                  Scalars keep, Scalars add, int tokens) {
    const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long token = index / width;
    const int d           = static_cast<int>(index % width);
    if (token >= tokens) { return; }
    for (int s = 0; s < streams; ++s) {
        float* cell = residual + (token * streams + s) * width + d;
        *cell = __fmaf_rn(keep.value[s], *cell, __fmul_rn(add.value[s], update[token * width + d]));
    }
}

__global__ void group_rms_kernel(const float* x, const float* gain, int size, float eps, float* out,
                                 int groups) {
    __shared__ double shared[kThreads];
    const long long base = static_cast<long long>(blockIdx.x) * size;
    gain += static_cast<long long>(blockIdx.x % groups) * size - base; // the gain repeats per token
    double squares = 0;
    for (int d = threadIdx.x; d < size; d += blockDim.x) {
        squares += static_cast<double>(x[base + d]) * x[base + d];
    }
    const double inverse = 1.0 / sqrt(block_sum(shared, squares) / size + static_cast<double>(eps));
    for (int d = threadIdx.x; d < size; d += blockDim.x) {
        out[base + d] = static_cast<float>(x[base + d] * inverse * gain[base + d]);
    }
}

__global__ void layer_norm_kernel(const float* x, const float* gain, const float* bias, int width,
                                  float eps, float* out) {
    __shared__ double shared[kThreads];
    x += static_cast<long long>(blockIdx.x) * width; // one block per token
    out += static_cast<long long>(blockIdx.x) * width;
    double sum = 0;
    for (int d = threadIdx.x; d < width; d += blockDim.x) { sum += x[d]; }
    const double mean = block_sum(shared, sum) / width;
    double squares = 0;
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        const double centred = x[d] - mean;
        squares += centred * centred;
    }
    const double inverse = 1.0 / sqrt(block_sum(shared, squares) / width + static_cast<double>(eps));
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        out[d] = static_cast<float>((x[d] - mean) * inverse * gain[d] + bias[d]);
    }
}

__global__ void sqrelu_kernel(float* x, int count, float clamp) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= count) { return; }
    float v = x[d];
    if (clamp > 0) { v = clamp * tanhf(v / clamp); }
    x[d] = v > 0 ? v * v : 0.0F;
}

__global__ void axpy_kernel(float* y, const float* x, float a, int count) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < count) { y[d] = __fmaf_rn(a, x[d], y[d]); }
}

__global__ void silu_gate_kernel(float* x, const float* gate, int count) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < count) { x[d] = x[d] * silu_f(gate[d]); }
}

// Token-batched causal conv: out[t][c] over inputs x[0..tokens) preceded by `history`, then the
// history is advanced to the last kernel-1 inputs. One thread per channel.
__global__ void conv_silu_tokens_kernel(float* history, const float* x, const float* taps, int channels,
                                        int kernel, float* out, int tokens, float* after_first, int snapshot_stride) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) { return; }
    const float* tap = taps + static_cast<long long>(c) * kernel;
    // input at time u (u < 0 reaches into the history: history[kernel - 1 + u])
    const auto input = [&](int u) {
        return u >= 0 ? x[static_cast<long long>(u) * channels + c]
                      : history[static_cast<long long>(kernel - 1 + u) * channels + c];
    };
    // blockIdx.y picks a slice of the tokens; conv_history_kernel rolls the history afterwards.
    const int per = (tokens + gridDim.y - 1) / gridDim.y, first = blockIdx.y * per;
    const int last = first + per < tokens ? first + per : tokens;
    for (int t = first; t < last; ++t) {
        double sum = 0;
        for (int j = 0; j < kernel; ++j) { sum += static_cast<double>(tap[j]) * input(t - (kernel - 1) + j); }
        out[static_cast<long long>(t) * channels + c] = static_cast<float>(sum * sigmoid_d(sum));
    }
    // With a single token slice this thread owns the entire channel. Roll it
    // forward here in ascending order, before any old sample is overwritten.
    if (blockIdx.y == 0 && (after_first || gridDim.y == 1)) {
        for (int j = 0; j < kernel - 1; ++j) {
            const auto idx = static_cast<long long>(j) * channels + c;
            if (after_first) {
                const int snapshots = snapshot_stride ? tokens - 1 : 1;
                for (int t = 0; t < snapshots; ++t) {
                    after_first[t * snapshot_stride + idx] = input(t + j + 2 - kernel);
                }
            }
            if (gridDim.y == 1) { history[idx] = input(tokens + j + 1 - kernel); }
        }
    }
}

__global__ void l2_normalize_rows_kernel(float* data, int dim, float scale) {
    __shared__ double shared[kThreads];
    float* row = data + static_cast<long long>(blockIdx.x) * dim;
    double squares = 0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) { squares += static_cast<double>(row[d]) * row[d]; }
    const double factor = scale / sqrt(block_sum(shared, squares) + 1e-6);
    for (int d = threadIdx.x; d < dim; d += blockDim.x) { row[d] = static_cast<float>(row[d] * factor); }
}

// One block per head, one thread per value column j (it owns state[:, j]).
__global__ void gdp_update_kernel(GdpGeometry g, float* state, const float* q, const float* k,
                                  const float* v, const float* decay, const float* beta,
                                  const float* a_log, const float* dt_bias, float* out, int tokens, float* after_first, int snapshot_stride) {
    const int head = blockIdx.x;
    float* s       = state + static_cast<long long>(head) * g.key_dim * g.value_dim;
    // Tokens in order; per token the inputs are [heads][...] rows, contiguous token after token.
    for (int t = 0; t < tokens; ++t) {
        const float* qt = q + static_cast<long long>(t) * g.heads * g.key_dim;
        const float* kt = k + static_cast<long long>(t) * g.heads * g.steps * g.key_dim;
        const float* vt = v + static_cast<long long>(t) * g.heads * g.steps * g.value_dim;
        const float* bt = beta + static_cast<long long>(t) * g.heads * g.steps;
        double log_decay = -exp(static_cast<double>(a_log[head])) *
                           softplus_d(static_cast<double>(decay[static_cast<long long>(t) * g.heads + head]) + dt_bias[head]);
        if (g.decay_lower_bound < 0 && log_decay < g.decay_lower_bound) { log_decay = g.decay_lower_bound; }
        const float factor = static_cast<float>(exp(log_decay));
        for (int j = threadIdx.x; j < g.value_dim; j += blockDim.x) {
            for (int i = 0; i < g.key_dim; ++i) { s[i * g.value_dim + j] *= factor; }
            for (int step = 0; step < g.steps; ++step) {
                const float* kk = kt + (static_cast<long long>(head) * g.steps + step) * g.key_dim;
                const float target = vt[(static_cast<long long>(head) * g.steps + step) * g.value_dim + j];
                const double b = sigmoid_d(bt[head * g.steps + step]);
                double predicted = 0;
                for (int i = 0; i < g.key_dim; ++i) {
                    predicted += static_cast<double>(s[i * g.value_dim + j]) * kk[i];
                }
                const double difference = (target - predicted) * b;
                for (int i = 0; i < g.key_dim; ++i) {
                    s[i * g.value_dim + j] = static_cast<float>(s[i * g.value_dim + j] + kk[i] * difference);
                }
            }
            const float* qq = qt + static_cast<long long>(head) * g.key_dim;
            if (after_first && (snapshot_stride ? t + 1 < tokens : t == 0)) {
                for (int i = 0; i < g.key_dim; ++i) {
                    after_first[t * snapshot_stride + (static_cast<long long>(head) * g.key_dim + i) * g.value_dim + j] = s[i * g.value_dim + j];
                }
            }
            double sum = 0;
            for (int i = 0; i < g.key_dim; ++i) { sum += static_cast<double>(s[i * g.value_dim + j]) * qq[i]; }
            out[(static_cast<long long>(t) * g.heads + head) * g.value_dim + j] = static_cast<float>(sum);
        }
    }
}

__device__ inline float as_float(float value) { return value; }
__device__ inline float as_float(__half value) { return __half2float(value); }

__global__ void store_half_kernel(const float* x, __half* out, int count) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < count) { out[d] = __float2half_rn(x[d]); }
}

template <typename T>
__global__ void index_scores_kernel(const float* query, const T* keys, const float* weights,
                                    int heads, int dim, int rows, float scale, float* scores) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) { return; }
    const T* key = keys + static_cast<long long>(row) * dim;
    double score = 0;
    for (int head = 0; head < heads; ++head) {
        double dot = 0;
        for (int d = 0; d < dim; ++d) { dot += static_cast<double>(query[head * dim + d]) * as_float(key[d]); }
        if (dot > 0) { score += static_cast<double>(weights[head]) * scale * dot; }
    }
    scores[row] = static_cast<float>(score);
}

template <typename T>
__global__ void attention_scores_kernel(const float* query, const T* keys,
                                        const std::int32_t* selected, int key_dim, int count,
                                        float scale, float* scratch) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int head  = blockIdx.y;
    if (index >= count) { return; }
    const T* key = keys + static_cast<long long>(selected ? selected[index] : index) * key_dim;
    const float* q   = query + static_cast<long long>(head) * key_dim;
    double dot = 0;
    for (int d = 0; d < key_dim; ++d) { dot += static_cast<double>(q[d]) * as_float(key[d]); }
    scratch[static_cast<long long>(head) * count + index] = static_cast<float>(dot * scale);
}

// One block per head: normalise the scores in place, then mix the value rows.
template <typename T>
__global__ void attention_mix_kernel(const T* values, const std::int32_t* selected,
                                     int value_dim, int count, float* scratch, float* out) {
    __shared__ double shared[kThreads];
    float* scores = scratch + static_cast<long long>(blockIdx.x) * count;
    double local  = -INFINITY;
    for (int index = threadIdx.x; index < count; index += blockDim.x) {
        local = fmax(local, static_cast<double>(scores[index]));
    }
    const double maximum = block_max(shared, local);
    double partial = 0;
    for (int index = threadIdx.x; index < count; index += blockDim.x) {
        const double weight = exp(static_cast<double>(scores[index]) - maximum);
        scores[index]       = static_cast<float>(weight);
        partial += weight;
    }
    const double denominator = block_sum(shared, partial);
    for (int d = threadIdx.x; d < value_dim; d += blockDim.x) {
        double sum = 0;
        for (int index = 0; index < count; ++index) {
            const long long row = selected ? selected[index] : index;
            sum += static_cast<double>(scores[index]) * as_float(values[row * value_dim + d]);
        }
        out[static_cast<long long>(blockIdx.x) * value_dim + d] = static_cast<float>(sum / denominator);
    }
}

// One warp per row; lane l takes blocks l, l + 32, ... so a warp reads 32 consecutive blocks
// (1088 bytes) per iteration. 16-bit loads: the 34-byte blocks are only 2-byte aligned.
__global__ void matvec_q8_0_kernel(const unsigned short* weight, int rows, int blocks, const float* x,
                                   float* out) {
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) { return; }
    const unsigned short* base = weight + static_cast<long long>(row) * blocks * 17;
    float sum = 0.0F;
    for (int block = lane; block < blocks; block += 32) {
        const unsigned short* p = base + block * 17;
        const float* xb         = x + block * 32;
        float partial           = 0.0F;
        for (int i = 0; i < 16; ++i) {
            const unsigned short pair = p[1 + i];
            partial += static_cast<float>(static_cast<signed char>(pair & 0xFF)) * xb[2 * i];
            partial += static_cast<float>(static_cast<signed char>(pair >> 8)) * xb[2 * i + 1];
        }
        sum += __half2float(__ushort_as_half(p[0])) * partial;
    }
    for (int offset = 16; offset > 0; offset >>= 1) { sum += __shfl_down_sync(0xffffffffU, sum, offset); }
    if (lane == 0) { out[row] = sum; }
}

// Q8_0, columns held in registers: a warp owns 32 column blocks (lane = block, its 32 inputs in
// registers) and walks kRows rows; the warps of the CUDA block cover the whole row and their
// partial sums are added in warp order. Each 34-byte block is read as nine aligned 32-bit words
// (2 bytes of a neighbouring block of the same row ride along), so the block count per row must
// be even and the matrix 4-byte aligned.
template<int kWideRows>
__global__ void matvec_q8_0_wide_kernel(const unsigned char* weight, int rows, int blocks, const float* x,
                                        float* out) {
    __shared__ float partial[kWideRows][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int block   = warp * 32 + lane;
    const bool active = block < blocks;
    const int first   = blockIdx.x * kWideRows;
    float xr[32];
    for (int i = 0; i < 32; ++i) { xr[i] = active ? x[block * 32 + i] : 0.0F; }
    const bool odd = block & 1;
    for (int r = 0; r < kWideRows; ++r) {
        const int row = first + r;
        float sum     = 0.0F;
        if (active && row < rows) {
            const unsigned int* w = reinterpret_cast<const unsigned int*>(
                weight + (static_cast<long long>(row) * blocks + block) * 34 - (odd ? 2 : 0));
            unsigned int word[9];
            for (int i = 0; i < 9; ++i) { word[i] = w[i]; }
            const float scale = __half2float(__ushort_as_half(
                static_cast<unsigned short>(odd ? word[0] >> 16 : word[0] & 0xFFFFU)));
            float value = 0.0F;
            for (int k = 0; k < 8; ++k) {
                const unsigned int q = odd ? word[k + 1] : (word[k] >> 16) | (word[k + 1] << 16);
                value += static_cast<float>(static_cast<signed char>(q & 0xFF)) * xr[4 * k];
                value += static_cast<float>(static_cast<signed char>((q >> 8) & 0xFF)) * xr[4 * k + 1];
                value += static_cast<float>(static_cast<signed char>((q >> 16) & 0xFF)) * xr[4 * k + 2];
                value += static_cast<float>(static_cast<signed char>(q >> 24)) * xr[4 * k + 3];
            }
            sum = scale * value;
        }
        for (int offset = 16; offset > 0; offset >>= 1) { sum += __shfl_down_sync(0xffffffffU, sum, offset); }
        if (lane == 0) { partial[r][warp] = sum; }
    }
    __syncthreads();
    if (threadIdx.x < kWideRows && first + static_cast<int>(threadIdx.x) < rows) {
        float sum = 0.0F;
        for (int w = 0; w < warps; ++w) { sum += partial[threadIdx.x][w]; }
        out[first + threadIdx.x] = sum;
    }
}

__global__ void matvec_fp32_kernel(const float* weight, int rows, int cols, const float* x, float* out) {
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) { return; }
    const float* base = weight + static_cast<long long>(row) * cols;
    float sum = 0.0F;
    for (int c = lane; c < cols; c += 32) { sum += base[c] * x[c]; }
    for (int offset = 16; offset > 0; offset >>= 1) { sum += __shfl_down_sync(0xffffffffU, sum, offset); }
    if (lane == 0) { out[row] = sum; }
}

// IQ2_XXS rows of `blocks` 66-byte blocks {fp16 scale, 8 x {4 grid indices, 28 sign bits, 4 scale
// bits}}: a lane owns one group of 8 values per block. Same value map as ops/linear/gguf.
__device__ __forceinline__ float dot_iq2_xxs(const unsigned short* weight, int row, int blocks, const float* x) {
    const int lane = threadIdx.x & 31;
    const unsigned short* base = weight + static_cast<long long>(row) * blocks * 33;
    const int sub = lane >> 2, part = lane & 3;
    float sum = 0.0F;
    for (int block = 0; block < blocks; ++block) {
        const unsigned short* p  = base + block * 33;
        const unsigned short* qs = p + 1 + sub * 4;
        const unsigned int aux32 = qs[2] | (static_cast<unsigned int>(qs[3]) << 16);
        const unsigned int index = (qs[part >> 1] >> (8 * (part & 1))) & 0xFFU;
        const float scale = __half2float(__ushort_as_half(p[0])) * (0.5F + static_cast<float>(aux32 >> 28)) * 0.25F;
        const unsigned char* grid = reinterpret_cast<const unsigned char*>(iq2xxs_grid + index);
        const unsigned char signs = ksigns_iq2xs[(aux32 >> (7 * part)) & 127U];
        const float* xb           = x + block * 256 + sub * 32 + part * 8;
        float partial             = 0.0F;
        for (int v = 0; v < 8; ++v) {
            const float value = static_cast<float>(grid[v]);
            partial += (signs & kmask_iq2xs[v] ? -value : value) * xb[v];
        }
        sum += scale * partial;
    }
    for (int offset = 16; offset > 0; offset >>= 1) { sum += __shfl_down_sync(0xffffffffU, sum, offset); }
    return sum;
}

__global__ void matvec_iq2_xxs_kernel(const unsigned short* weight, int rows, int blocks, const float* x,
                                      float* out) {
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) { return; }
    const float sum = dot_iq2_xxs(weight, row, blocks, x);
    if (lane == 0) { out[row] = sum; }
}

// Q2_K rows of `blocks` 84-byte blocks {16 scale/min nibble pairs, 64 code bytes, fp16 d, fp16
// dmin}: a lane owns one code byte (4 values) per half block.
__device__ __forceinline__ float dot_q2_k(const unsigned char* weight, int row, int blocks, const float* x) {
    const int lane = threadIdx.x & 31;
    const unsigned char* base = weight + static_cast<long long>(row) * blocks * 84;
    float sum = 0.0F;
    for (int unit = 0; unit < blocks * 2; ++unit) {
        const int block = unit >> 1, half = unit & 1;
        const unsigned char* p = base + block * 84;
        const float dall = __half2float(__ushort_as_half(static_cast<unsigned short>(p[80] | (p[81] << 8))));
        const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(p[82] | (p[83] << 8))));
        const unsigned char codes = p[16 + 32 * half + lane];
        const float* xb           = x + block * 256 + 128 * half + lane;
        for (int pair = 0; pair < 4; ++pair) {
            const unsigned char packed = p[8 * half + 2 * pair + (lane >> 4)];
            const float scale   = __fmul_rn(dall, static_cast<float>(packed & 0xF));
            const float minimum = __fmul_rn(dmin, static_cast<float>(packed >> 4));
            const float value   = __fsub_rn(__fmul_rn(scale, static_cast<float>((codes >> (2 * pair)) & 3)), minimum);
            sum += value * xb[32 * pair];
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) { sum += __shfl_down_sync(0xffffffffU, sum, offset); }
    return sum;
}

__global__ void matvec_q2_k_kernel(const unsigned char* weight, int rows, int blocks, const float* x,
                                   float* out) {
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) { return; }
    const float sum = dot_q2_k(weight, row, blocks, x);
    if (lane == 0) { out[row] = sum; }
}

void check_nano_shape(int rows, int cols) {
    if (!((rows == 4096 && cols == 768) || (rows == 768 && cols == 4096))) {
        throw std::invalid_argument("Mistral 5 NVFP4_MUL: invalid Nano projection shape");
    }
}

// Both Nano projections have the same number of elements. Scale bytes are row-major.
struct DecodeNano {
    static constexpr int elements = 4096 * 768;

    __device__ static float factor(const unsigned char* w) {
        const auto* p = w + elements * 9 / 16;
        return __uint_as_float(p[0] | (p[1] << 8) | (p[2] << 16) | (unsigned(p[3]) << 24));
    }

    __device__ static float scale(const unsigned char* w, int group) {
        return ops::detail::decode_nvfp4_e4m3(w[elements / 2 + group]);
    }

    __device__ static void half16(const unsigned char* w, int row, int cb, int blocks, int part, __half* out) {
        const int group = (row * blocks + cb) * 2 + part;
        const float gain = scale(w, group) * factor(w);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 pair = ops::detail::decode_nvfp4_e2m1x2(w[group * 8 + i]);
            reinterpret_cast<__half2*>(out)[i] = __floats2half2_rn(pair.x * gain, pair.y * gain);
        }
    }

    __device__ static float dot(const unsigned char* w, int row, int cb, int blocks, int, const float* x) {
        float sum = 0;
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int group = (row * blocks + cb) * 2 + part;
            float acc = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 pair = ops::detail::decode_nvfp4_e2m1x2(w[group * 8 + i]);
                acc += pair.x * x[part * 16 + 2 * i] + pair.y * x[part * 16 + 2 * i + 1];
            }
            sum += scale(w, group) * acc;
        }
        return sum * factor(w);
    }

    // Same pair order and warp reduction as nano_gemv.
    __device__ static float gemv(const void* weight, int row, int cols, const float* x) {
        const auto* w = static_cast<const unsigned char*>(weight);
        float sum = 0;
        for (int col = 2 * (threadIdx.x & 31); col < cols; col += 64) {
            const int index = row * cols + col;
            const float2 pair = ops::detail::decode_nvfp4_e2m1x2(w[index / 2]);
            sum = fmaf(scale(w, index / 16), fmaf(pair.x, x[col], pair.y * x[col + 1]), sum);
        }
        for (int delta = 16; delta; delta /= 2) { sum += __shfl_down_sync(0xffffffffU, sum, delta); }
        return factor(w) * sum;
    }
    // Specialize the two Nano widths so four lane-stripes can be in flight
    // while preserving the original accumulator order in every warp.
    template<int K>
    __device__ static float window_dot(const void* weight, int row, const float* x) {
        const auto* w = static_cast<const unsigned char*>(weight);
        const int lane = threadIdx.x & 31;
        float sum = 0;
        #pragma unroll 4
        for (int slice = 0; slice < K/64; ++slice) {
            const int col = 2*lane + 64*slice;
            const int index = row*K + col;
            const float2 pair = ops::detail::decode_nvfp4_e2m1x2(w[index/2]);
            const float2 v = reinterpret_cast<const float2*>(x)[col/2];
            sum = fmaf(scale(w, index/16), fmaf(pair.x, v.x, pair.y*v.y), sum);
        }
        for (int delta = 16; delta; delta /= 2) sum += __shfl_down_sync(0xffffffffU, sum, delta);
        return factor(w) * sum;
    }

};

// The grid's second dimension selects a resident expert. Keep each dot's warp
// reduction and the final router-order FP32 FMA chain identical to serial decode.
template<bool Nano>
__global__ void experts_up(DecodeExperts jobs, int latent, int width, float clamp, const float* x, float* hidden) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= width) { return; }
    const int e = blockIdx.y;
    float v = Nano ? DecodeNano::gemv(jobs.up[e], row, latent, x)
                   : dot_iq2_xxs(static_cast<const unsigned short*>(jobs.up[e]), row, latent / 256, x);
    if ((threadIdx.x & 31) == 0) {
        if (clamp > 0) { v = clamp * tanhf(v / clamp); }
        hidden[e * width + row] = v > 0 ? v * v : 0.0F;
    }
}

template<bool Nano>
__global__ void experts_down(DecodeExperts jobs, int latent, int width, const float* hidden, float* rows) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= latent) { return; }
    const int e = blockIdx.y;
    const float* x = hidden + e * width;
    const float v = Nano ? DecodeNano::gemv(jobs.down[e], row, width, x)
                         : dot_q2_k(static_cast<const unsigned char*>(jobs.down[e]), row, width / 256, x);
    if ((threadIdx.x & 31) == 0) { rows[e * latent + row] = v; }
}

// Adjacent virtual lanes share the same scale/min pair. Keep the
// reduction tree of dot_q2_k, including the last two in-thread levels.
template<int Lanes>
__global__ void experts_down_packed(DecodeExperts jobs, int latent, int width, const float* hidden, float* rows) {
    static_assert(Lanes == 2 || Lanes == 4);
    constexpr int group = 32/Lanes;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / group;
    if (row >= latent) { return; }
    const int lane = threadIdx.x % group, e = blockIdx.y;
    const auto* w = static_cast<const unsigned*>(jobs.down[e]) + static_cast<long long>(row)*(width/256)*21;
    const auto* x = hidden + e * width;
    float acc[Lanes] = {};
    for (int b = 0; b < width/256; ++b) {
        const auto* block = w + b*21;
        const unsigned dm = block[20];
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(dm)));
        const float m = __half2float(__ushort_as_half(static_cast<unsigned short>(dm >> 16)));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const unsigned codes = block[4 + h*8 + (lane*Lanes)/4] >> ((lane*Lanes%4)*8);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned sm = (block[h*2 + j/2] >> ((j%2)*16 + (lane*Lanes/16)*8)) & 255U;
                const float scale = __fmul_rn(d, float(sm & 15));
                const float minimum = __fmul_rn(m, float(sm >> 4));
                const float* a = x + b*256 + h*128 + j*32 + lane*Lanes;
#pragma unroll
                for (int k = 0; k < Lanes; ++k) {
                    const unsigned q = (codes >> (8*k + 2*j)) & 3U;
                    // Half scale times two small integers fits exactly in FP32.
                    const float value = __fmaf_rn(float(q), scale, -minimum);
                    acc[k] = __fadd_rn(acc[k], __fmul_rn(value, a[k]));
                }
            }
        }
    }
#pragma unroll
    for (int step = group/2; step; step >>= 1) {
#pragma unroll
        for (int k=0; k<Lanes; ++k) { acc[k] += __shfl_down_sync(0xffffffffU, acc[k], step, group); }
    }
    if (!lane) {
        if constexpr (Lanes == 4) { rows[e*latent+row] = (acc[0]+acc[2]) + (acc[1]+acc[3]); }
        else { rows[e*latent+row] = acc[0]+acc[1]; }
    }
}

__global__ void experts_sum(DecodeExperts jobs, int latent, const float* rows, float* sum) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= latent) { return; }
    float v = 0.0F;
    for (int e = 0; e < jobs.count; ++e) { v = __fmaf_rn(jobs.scale[e], rows[e * latent + row], v); }
    sum[row] = v;
}

// Keep the arithmetic order of experts_up/down and experts_sum while
// submitting all token rows in three launches. CPU-only rows emit zero.
struct NanoWindow {
    DecodeExperts jobs[4];
};

template<bool Up, int Terms>
__global__ void pack_window(const __grid_constant__ NanoWindow window, const float* x, unsigned char* packed) {
    constexpr int cols = Up ? 768 : 4096;
    const int t = blockIdx.z, e = blockIdx.y;
    if (e >= window.jobs[t].count) { return; }
    const int index = Up ? t : t * DecodeExperts::limit + e;
    const int pair = blockDim.x * blockIdx.x + threadIdx.x;
    const auto value = reinterpret_cast<const float2*>(x + index * cols)[pair];
    ops::detail::pack_residual8<Terms>(value, packed + index * (cols * 9 / 2), cols, pair);
}

template<bool Up, int Terms>
__global__ void mma_window(const __grid_constant__ NanoWindow window, const unsigned char* packed,
                           float clamp, float* out) {
    constexpr int cols = Up ? 768 : 4096, rows = Up ? 4096 : 768;
    const int t = blockIdx.z, e = blockIdx.y;
    const auto& job = window.jobs[t];
    if (e >= job.count) { return; }
    const int index = t * DecodeExperts::limit + e;
    constexpr int splits = Up ? 1 : 8;
    const int base = (blockIdx.x * blockDim.x + threadIdx.x) / (32 * splits) * 16;
    const auto* w = static_cast<const unsigned char*>(Up ? job.up[e] : job.down[e]);
    const auto* a = reinterpret_cast<const unsigned*>(w);
    const auto* x = packed + (Up ? t : index) * (cols * 9 / 2);
    auto dots = ops::detail::residual8_mma<Terms, splits>(a, a + cols * rows / 8, x, base, cols);
    if constexpr (!Up) {
        __shared__ float2 partial[8][8];
        const int group = (threadIdx.x & 31) / 4;
        if (!(threadIdx.x & 3)) { partial[threadIdx.x / 32][group] = dots; }
        __syncthreads();
        if (threadIdx.x >= 32) { return; }
#pragma unroll
        for (int j = 1; j < splits; ++j) {
            dots.x += partial[j][group].x;
            dots.y += partial[j][group].y;
        }
    }
    if ((threadIdx.x & 3) != 0) { return; }
    const float gain = DecodeNano::factor(w);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float v = (i ? dots.y : dots.x) * gain;
        if constexpr (Up) {
            if (clamp > 0) { v = clamp * tanhf(v / clamp); }
            v = v > 0 ? v * v : 0.f;
        }
        out[index * rows + base + (threadIdx.x & 31) / 4 + i * 8] = v;
    }
}

struct JobView { const DecodeExperts* jobs; };
template<bool Up, class Window>
__global__ void window_project(const __grid_constant__ Window window, int latent, int width,
                               float clamp, const float* x, float* out) {
    const int t = blockIdx.z, e = blockIdx.y;
    const auto& job = window.jobs[t];
    if (e >= job.count) { return; }
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int index = t * DecodeExperts::limit + e;
    float value = Up ? DecodeNano::window_dot<768>(job.up[e], row, x + t * latent)
                     : DecodeNano::window_dot<4096>(job.down[e], row, x + index * width);
    if ((threadIdx.x & 31) != 0) { return; }
    if constexpr (Up) {
        if (clamp > 0) { value = clamp * tanhf(value / clamp); }
        out[index * width + row] = value > 0 ? value * value : 0.f;
    } else {
        out[index * latent + row] = value;
    }
}

__global__ void router_rows(const float* latent, int n, const float* scores, int m, float* host) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n + m) host[i] = i < n ? latent[i] : scores[i - n];
}

__global__ void merge_rows(const float* remote, const float* local, const float* cpu, float* result, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float value = remote[i];
    if (local) value = __fmaf_rn(1.f, local[i], value);
    if (cpu) value = __fmaf_rn(1.f, cpu[i], value);
    result[i] = value;
}

template<class Window>
__global__ void window_sum(const __grid_constant__ Window window, int latent, const float* rows, float* sum) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= latent) { return; }
    const int t = blockIdx.y;
    const auto& job = window.jobs[t];
    float v = 0;
    for (int e = 0; e < job.count; ++e) {
        v = __fmaf_rn(job.scale[e], rows[(t * DecodeExperts::limit + e) * latent + row], v);
    }
    sum[t * latent + row] = v;
}

// ---- Token-batched products (prefill): out[t][r] = sum_c W[r][c] x[t][c].
// A lane is a token: it keeps 32 inputs of one column block in registers and walks kTokenRows
// rows, whose 32 weights every lane of the warp decodes alike. The warps of a CUDA block share
// the column blocks; their partial sums meet in shared memory and are added in warp order.
constexpr int kTokenRows = 16, kTokenWarps = 8;

struct DecodeQ8 { // 34-byte blocks read as nine aligned words; even block count, aligned matrix
    __device__ static float dot(const unsigned char* weight, long long row, int cb, int col_blocks, int,
                                const float* xr) {
        const bool odd = cb & 1;
        const unsigned int* w = reinterpret_cast<const unsigned int*>(
            weight + (row * col_blocks + cb) * 34 - (odd ? 2 : 0));
        unsigned int word[9];
        for (int i = 0; i < 9; ++i) { word[i] = w[i]; }
        const float scale = __half2float(__ushort_as_half(
            static_cast<unsigned short>(odd ? word[0] >> 16 : word[0] & 0xFFFFU)));
        float value = 0.0F;
        for (int k = 0; k < 8; ++k) {
            const unsigned int q = odd ? word[k + 1] : (word[k] >> 16) | (word[k + 1] << 16);
            value += static_cast<float>(static_cast<signed char>(q & 0xFF)) * xr[4 * k];
            value += static_cast<float>(static_cast<signed char>((q >> 8) & 0xFF)) * xr[4 * k + 1];
            value += static_cast<float>(static_cast<signed char>((q >> 16) & 0xFF)) * xr[4 * k + 2];
            value += static_cast<float>(static_cast<signed char>(q >> 24)) * xr[4 * k + 3];
        }
        return scale * value;
    }
};

struct DecodeQ8Bytes { // any block count or alignment
    // The 16 values at columns cb * 32 + part * 16 of `row`, true values rounded to binary16.
    __device__ static void half16(const unsigned char* weight, long long row, int cb, int col_blocks, int part,
                                  __half* out) {
        const unsigned char* p = weight + (row * col_blocks + cb) * 34;
        const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(p[0] | (p[1] << 8))));
        for (int i = 0; i < 16; ++i) {
            out[i] = __float2half_rn(scale * static_cast<float>(static_cast<signed char>(p[2 + part * 16 + i])));
        }
    }
    __device__ static float dot(const unsigned char* weight, long long row, int cb, int col_blocks, int,
                                const float* xr) {
        const unsigned char* p = weight + (row * col_blocks + cb) * 34;
        const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(p[0] | (p[1] << 8))));
        float value = 0.0F;
        for (int i = 0; i < 32; ++i) { value += static_cast<float>(static_cast<signed char>(p[2 + i])) * xr[i]; }
        return scale * value;
    }
};

struct DecodeFp32 { // any column count: the last block may be short
    __device__ static void half16(const unsigned char* weight, long long row, int cb, int col_blocks, int part,
                                  __half* out) {
        const float* p = reinterpret_cast<const float*>(weight) + (row * col_blocks + cb) * 32 + part * 16;
        for (int i = 0; i < 16; ++i) { out[i] = __float2half_rn(p[i]); }
    }
    __device__ static float dot(const unsigned char* weight, long long row, int cb, int, int cols, const float* xr) {
        const float* p = reinterpret_cast<const float*>(weight) + row * cols + cb * 32;
        const int count = min(32, cols - cb * 32);
        float value = 0.0F;
        for (int i = 0; i < count; ++i) { value += p[i] * xr[i]; }
        return value;
    }
};

struct DecodeIq2Xxs { // column block = one 32-value sub-block of a 66-byte block
    __device__ static void half16(const unsigned char* weight, long long row, int cb, int col_blocks, int half,
                                  __half* out) {
        const unsigned short* p = reinterpret_cast<const unsigned short*>(weight) +
                                  (row * (col_blocks >> 3) + (cb >> 3)) * 33;
        const unsigned short* qs = p + 1 + (cb & 7) * 4;
        const unsigned int aux32 = qs[2] | (static_cast<unsigned int>(qs[3]) << 16);
        const float scale = __half2float(__ushort_as_half(p[0])) * (0.5F + static_cast<float>(aux32 >> 28)) * 0.25F;
        for (int part = 2 * half; part < 2 * half + 2; ++part) {
            const unsigned int index  = (qs[part >> 1] >> (8 * (part & 1))) & 0xFFU;
            const unsigned char* grid = reinterpret_cast<const unsigned char*>(iq2xxs_grid + index);
            const unsigned char signs = ksigns_iq2xs[(aux32 >> (7 * part)) & 127U];
            for (int v = 0; v < 8; ++v) {
                const float w = scale * static_cast<float>(grid[v]);
                out[(part & 1) * 8 + v] = __float2half_rn(signs & kmask_iq2xs[v] ? -w : w);
            }
        }
    }
    __device__ static float dot(const unsigned char* weight, long long row, int cb, int col_blocks, int,
                                const float* xr) {
        const unsigned short* p = reinterpret_cast<const unsigned short*>(weight) +
                                  (row * (col_blocks >> 3) + (cb >> 3)) * 33;
        const unsigned short* qs = p + 1 + (cb & 7) * 4;
        const unsigned int aux32 = qs[2] | (static_cast<unsigned int>(qs[3]) << 16);
        const float scale = __half2float(__ushort_as_half(p[0])) * (0.5F + static_cast<float>(aux32 >> 28)) * 0.25F;
        float value = 0.0F;
        for (int part = 0; part < 4; ++part) {
            const unsigned int index  = (qs[part >> 1] >> (8 * (part & 1))) & 0xFFU;
            const unsigned char* grid = reinterpret_cast<const unsigned char*>(iq2xxs_grid + index);
            const unsigned char signs = ksigns_iq2xs[(aux32 >> (7 * part)) & 127U];
            for (int v = 0; v < 8; ++v) {
                const float w = static_cast<float>(grid[v]);
                value += (signs & kmask_iq2xs[v] ? -w : w) * xr[part * 8 + v];
            }
        }
        return scale * value;
    }
};

struct DecodeQ2K { // column block = 32 values of an 84-byte block (half h, bit pair p)
    __device__ static void half16(const unsigned char* weight, long long row, int cb, int col_blocks, int group,
                                  __half* out) {
        const unsigned char* p = weight + (row * (col_blocks >> 3) + (cb >> 3)) * 84;
        const int half = (cb >> 2) & 1, pair = cb & 3;
        const float dall = __half2float(__ushort_as_half(static_cast<unsigned short>(p[80] | (p[81] << 8))));
        const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(p[82] | (p[83] << 8))));
        const unsigned char packed = p[8 * half + 2 * pair + group];
        const float scale   = __fmul_rn(dall, static_cast<float>(packed & 0xF));
        const float minimum = __fmul_rn(dmin, static_cast<float>(packed >> 4));
        // A sub-block has four possible weights: build them once (the same expression as `dot`
        // below, so both forms hold identical values) and pick by code, four codes per word.
        unsigned long long table = 0;
        for (int q = 0; q < 4; ++q) {
            const __half value = __float2half_rn(__fsub_rn(__fmul_rn(scale, static_cast<float>(q)), minimum));
            table |= static_cast<unsigned long long>(__half_as_ushort(value)) << (16 * q);
        }
        const unsigned char* codes = p + 16 + 32 * half + group * 16;
        const bool whole = (reinterpret_cast<unsigned long long>(codes) & 3U) == 0;
        unsigned* words  = reinterpret_cast<unsigned*>(out);
        for (int word = 0; word < 4; ++word) {
            const unsigned char* at = codes + 4 * word;
            const unsigned bits = (whole ? *reinterpret_cast<const unsigned*>(at)
                                         : static_cast<unsigned>(at[0] | (at[1] << 8) | (at[2] << 16)) |
                                               (static_cast<unsigned>(at[3]) << 24)) >> (2 * pair);
            for (int i = 0; i < 2; ++i) {
                const unsigned low  = static_cast<unsigned>(table >> (16 * ((bits >> (16 * i)) & 3U))) & 0xFFFFU;
                const unsigned high = static_cast<unsigned>(table >> (16 * ((bits >> (16 * i + 8)) & 3U))) & 0xFFFFU;
                words[2 * word + i] = low | (high << 16);
            }
        }
    }
    __device__ static float dot(const unsigned char* weight, long long row, int cb, int col_blocks, int,
                                const float* xr) {
        const unsigned char* p = weight + (row * (col_blocks >> 3) + (cb >> 3)) * 84;
        const int half = (cb >> 2) & 1, pair = cb & 3;
        const float dall = __half2float(__ushort_as_half(static_cast<unsigned short>(p[80] | (p[81] << 8))));
        const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(p[82] | (p[83] << 8))));
        float value = 0.0F;
        for (int group = 0; group < 2; ++group) {
            const unsigned char packed = p[8 * half + 2 * pair + group];
            const float scale   = __fmul_rn(dall, static_cast<float>(packed & 0xF));
            const float minimum = __fmul_rn(dmin, static_cast<float>(packed >> 4));
            for (int i = 0; i < 16; ++i) {
                const int rest = group * 16 + i;
                const unsigned char codes = p[16 + 32 * half + rest];
                const float w = __fsub_rn(__fmul_rn(scale, static_cast<float>((codes >> (2 * pair)) & 3)), minimum);
                value += w * xr[rest];
            }
        }
        return value;
    }
};

// With `slices`, grid row y is one slice: up to 32 consecutive pairs [first, first + count) that
// share the slice's matrix; pair p reads x row (x_rows ? x_rows[p] : p - base) and writes out row
// p - base. Without, y is a group of 32 tokens of one matrix.
template <typename D>
__global__ void matmat_kernel(const unsigned char* weight, int rows, int cols, int col_blocks, const float* x,
                              long long x_pitch, const int* x_rows, float* out, long long out_pitch,
                              int tokens, const MatmatSlice* slices, int base) {
    __shared__ float partial[kTokenWarps][kTokenRows][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    int token = blockIdx.y * 32 + lane;
    bool active = token < tokens;
    int source  = token;
    if (slices) {
        const MatmatSlice slice = slices[blockIdx.y];
        weight = static_cast<const unsigned char*>(slice.weight);
        active = lane < slice.count;
        source = slice.first + lane;
        token  = source - base;
        if (!x_rows) { source = token; }
    }
    const float* xt = active ? x + static_cast<long long>(x_rows ? x_rows[source] : source) * x_pitch : x;
    const int first   = blockIdx.x * kTokenRows;
    float acc[kTokenRows];
    for (int r = 0; r < kTokenRows; ++r) { acc[r] = 0.0F; }
    for (int cb = warp; cb < col_blocks; cb += warps) {
        float xr[32];
        for (int i = 0; i < 32; ++i) { xr[i] = active && cb * 32 + i < cols ? xt[cb * 32 + i] : 0.0F; }
        for (int r = 0; r < kTokenRows; ++r) {
            if (first + r < rows) { acc[r] += D::dot(weight, first + r, cb, col_blocks, cols, xr); }
        }
    }
    for (int r = 0; r < kTokenRows; ++r) { partial[warp][r][lane] = acc[r]; }
    __syncthreads();
    for (int r = warp; r < kTokenRows; r += warps) {
        if (!active || first + r >= rows) { continue; }
        float sum = 0.0F;
        for (int w = 0; w < warps; ++w) { sum += partial[w][r][lane]; }
        out[static_cast<long long>(token) * out_pitch + first + r] = sum;
    }
}

// y[rows[p]][d] += weights[p] * x[p][d]: pairs that share a row are added in pair order.
// ---- Tensor cores: a 64-row x 64-token tile per CUDA block (four warps of 16 rows), 32 columns
// per step. Weights and activations are rounded to binary16, sums are FP32 (not bit-exact with the
// FP32 kernels: about 5e-4 relative per product). Slices hold up to 64 pairs here.
constexpr int kTcStride = 40; // halves per shared row: 80 bytes, rows on distinct banks

__device__ __forceinline__ void mma_f16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <typename D>
__global__ void matmat_tc_kernel(const unsigned char* weight, int rows, int cols, int col_blocks, const float* x,
                                 long long x_pitch, const int* x_rows, float* out, long long out_pitch,
                                 int tokens, const MatmatSlice* slices, int base) {
    __shared__ __half w[64 * kTcStride];
    __shared__ __half b[64 * kTcStride];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, group = lane >> 2, quad = lane & 3;
    const int unit = tid >> 1, part = tid & 1; // decode / load: row or token `unit`, 16 values
    int first = blockIdx.y * 64, count = tokens - first;
    if (slices) {
        const MatmatSlice slice = slices[blockIdx.y];
        weight = static_cast<const unsigned char*>(slice.weight);
        first  = slice.first;
        count  = slice.count;
    }
    if (count > 64) { count = 64; }
    const int row0 = blockIdx.x * 64;
    const bool row_ok = row0 + unit < rows, token_ok = unit < count;
    const int pair   = first + unit;
    const int source = x_rows ? x_rows[token_ok ? pair : first] : pair - base;
    const float* xt  = x + static_cast<long long>(source) * x_pitch + part * 16;
    __half* wrow     = w + unit * kTcStride + part * 16;
    __half* brow     = b + unit * kTcStride + part * 16;
    if (!row_ok) {
        for (int i = 0; i < 16; ++i) { wrow[i] = __float2half_rn(0.0F); }
    }
    if (!token_ok) {
        for (int i = 0; i < 16; ++i) { brow[i] = __float2half_rn(0.0F); }
    }
    float c[8][4];
    for (int j = 0; j < 8; ++j) { c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.0F; }
    const unsigned* wa = reinterpret_cast<const unsigned*>(w + (warp * 16 + group) * kTcStride) + quad;
    for (int cb = 0; cb < col_blocks; ++cb) {
        if (row_ok) { D::half16(weight, row0 + unit, cb, col_blocks, part, wrow); }
        if (token_ok) {
            const float4* v = reinterpret_cast<const float4*>(xt + cb * 32);
            for (int i = 0; i < 4; ++i) {
                const float4 f = v[i];
                reinterpret_cast<__half2*>(brow)[2 * i]     = __floats2half2_rn(f.x, f.y);
                reinterpret_cast<__half2*>(brow)[2 * i + 1] = __floats2half2_rn(f.z, f.w);
            }
        }
        __syncthreads();
        for (int k = 0; k < 2; ++k) { // 16 columns each
            const unsigned a[4] = {wa[8 * k], wa[8 * k + 4 * kTcStride], wa[8 * k + 4],
                                   wa[8 * k + 4 * kTcStride + 4]};
            for (int j = 0; j < 8; ++j) {
                const unsigned* bt = reinterpret_cast<const unsigned*>(b + (j * 8 + group) * kTcStride) + quad + 8 * k;
                mma_f16(c[j], a, bt[0], bt[4]);
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 4; ++i) {
            const int row = row0 + warp * 16 + group + (i >> 1) * 8, token = j * 8 + quad * 2 + (i & 1);
            if (row < rows && token < count) {
                out[static_cast<long long>(first + token - base) * out_pitch + row] = c[j][i];
            }
        }
    }
}

// y[t][d] += sum over the pairs i in [starts[t], starts[t + 1]) of weights[pairs[i]] * x[pairs[i]][d],
// in list order: one thread per (t, d), so the sum does not depend on scheduling.
__global__ void gather_axpy_kernel(float* y, long long y_pitch, const int* starts, const int* pairs,
                                   const float* weights, const float* x, int width) {
    const int token = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) { return; }
    const int begin = starts[token], end = starts[token + 1];
    if (begin == end) { return; }
    float sum = y[token * y_pitch + d];
    for (int i = begin; i < end; ++i) { sum += weights[pairs[i]] * x[static_cast<long long>(pairs[i]) * width + d]; }
    y[token * y_pitch + d] = sum;
}

__global__ void scatter_axpy_kernel(float* y, long long y_pitch, const int* rows, const float* weights,
                                    const float* x, int width, int pairs) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) { return; }
    for (int p = 0; p < pairs; ++p) {
        float* cell = y + static_cast<long long>(rows[p]) * y_pitch + d;
        *cell = __fmaf_rn(weights[p], x[static_cast<long long>(p) * width + d], *cell);
    }
}

int blocks_for(int count) { return (count + kThreads - 1) / kThreads; }

double host_sigmoid(double x) { return x >= 0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x)); }

} // namespace

template<int kWideRows>
void launch_q8_0(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream) {
    const int blocks = cols / 32, warps = (blocks + 31) / 32;
    if (blocks % 2 == 0 && warps <= 32 && reinterpret_cast<std::uintptr_t>(weight) % 4 == 0) {
        matvec_q8_0_wide_kernel<kWideRows><<<(rows + kWideRows - 1) / kWideRows, warps * 32, 0, stream>>>(
            static_cast<const unsigned char*>(weight), rows, blocks, x, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    matvec_q8_0_rows(weight, rows, cols, x, out, stream);
}

void matvec_q8_0(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream) {
    launch_q8_0<8>(weight, rows, cols, x, out, stream);
}

void matvec_q8_0_short(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream) {
    launch_q8_0<4>(weight, rows, cols, x, out, stream);
}

#include "q8_decode.cuh"
#include "q8_decode_pair.cuh"

void matvec_q8_0_rows(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream) {
    matvec_q8_0_kernel<<<(rows + 7) / 8, kThreads, 0, stream>>>(static_cast<const unsigned short*>(weight), rows,
                                                                cols / 32, x, out);
    CUDA_CHECK(cudaGetLastError());
}

void matvec_fp32(const float* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream) {
    matvec_fp32_kernel<<<(rows + 7) / 8, kThreads, 0, stream>>>(weight, rows, cols, x, out);
    CUDA_CHECK(cudaGetLastError());
}

void nano_device_jobs(const DecodeExperts* jobs, int count, int most, float clamp,
                      const float* x, float* hidden, float* rows, float* sum, cudaStream_t stream) {
    if (!jobs || count < 1 || count > 4 || most < 0 || most > DecodeExperts::limit)
        throw std::invalid_argument("invalid device jobs");
    const JobView view{jobs};
    if (most) {
        window_project<true><<<dim3(4096 / 8, most, count), kThreads, 0, stream>>>(view, 768, 4096, clamp, x, hidden);
        CUDA_CHECK(cudaGetLastError());
        window_project<false><<<dim3(768 / 8, most, count), kThreads, 0, stream>>>(view, 768, 4096, clamp, hidden, rows);
        CUDA_CHECK(cudaGetLastError());
    }
    window_sum<<<dim3(blocks_for(768), count), kThreads, 0, stream>>>(view, 768, rows, sum);
    CUDA_CHECK(cudaGetLastError());
}

void nano_router_rows(const float* latent, int n, const float* scores, int m, float* host, cudaStream_t stream) {
    router_rows<<<blocks_for(n+m), kThreads, 0, stream>>>(latent, n, scores, m, host);
    CUDA_CHECK(cudaGetLastError());
}

void nano_merge_rows(const float* remote, const float* local, const float* cpu,
                     float* result, int count, cudaStream_t stream) {
    merge_rows<<<blocks_for(count), kThreads, 0, stream>>>(remote, local, cpu, result, count);
    CUDA_CHECK(cudaGetLastError());
}

void decode_nano_window(const DecodeExperts* jobs, int tokens, int latent, int width, float clamp,
                        const float* x, float* hidden, float* rows, float* sum, cudaStream_t stream, void* mma, int terms) {
    if (!jobs || tokens < 1 || tokens > 4 || latent != 768 || width != 4096) {
        throw std::invalid_argument("invalid Nano expert window");
    }
    NanoWindow window{};
    int most = 0;
    for (int i = 0; i < tokens; ++i) {
        if (jobs[i].count < 0 || jobs[i].count > DecodeExperts::limit || (jobs[i].count && !jobs[i].nano)) {
            throw std::invalid_argument("invalid Nano expert job");
        }
        window.jobs[i] = jobs[i];
        most = std::max(most, jobs[i].count);
    }
    if (most && mma) {
        auto* packed = static_cast<unsigned char*>(mma);
        const auto launch = [&]<int Terms>() {
            pack_window<true, Terms><<<dim3(latent / 256, 1, tokens), 128, 0, stream>>>(window, x, packed);
            CUDA_CHECK(cudaGetLastError());
            mma_window<true, Terms><<<dim3(width / 64, most, tokens), 128, 0, stream>>>(window, packed, clamp, hidden);
            CUDA_CHECK(cudaGetLastError());
            pack_window<false, Terms><<<dim3(width / 256, most, tokens), 128, 0, stream>>>(window, hidden, packed);
            CUDA_CHECK(cudaGetLastError());
            mma_window<false, Terms><<<dim3(latent / 16, most, tokens), 256, 0, stream>>>(window, packed, clamp, rows);
            CUDA_CHECK(cudaGetLastError());
        };
        if (terms == 2) { launch.operator()<2>(); }
        else if (terms == 8) { launch.operator()<8>(); }
        else { throw std::invalid_argument("NVFP4 MMA expects 2 or 8 terms"); }
    } else if (most) {
        window_project<true><<<dim3(width / 8, most, tokens), kThreads, 0, stream>>>(window, latent, width, clamp, x, hidden);
        CUDA_CHECK(cudaGetLastError());
        window_project<false><<<dim3(latent / 8, most, tokens), kThreads, 0, stream>>>(window, latent, width, clamp, hidden, rows);
        CUDA_CHECK(cudaGetLastError());
    }
    window_sum<<<dim3(blocks_for(latent), tokens), kThreads, 0, stream>>>(window, latent, rows, sum);
    CUDA_CHECK(cudaGetLastError());
}

void decode_experts(DecodeExperts jobs, int latent, int width, float clamp, const float* x, float* hidden,
                    float* rows, float* sum, cudaStream_t stream) {
    if (jobs.nano) {
        check_nano_shape(width, latent);
        experts_up<true><<<dim3(width / 8, jobs.count), kThreads, 0, stream>>>(jobs, latent, width, clamp, x, hidden);
        CUDA_CHECK(cudaGetLastError());
        experts_down<true><<<dim3(latent / 8, jobs.count), kThreads, 0, stream>>>(jobs, latent, width, hidden, rows);
        CUDA_CHECK(cudaGetLastError());
        experts_sum<<<blocks_for(latent), kThreads, 0, stream>>>(jobs, latent, rows, sum);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    experts_up<false><<<dim3((width + 7) / 8, jobs.count), kThreads, 0, stream>>>(jobs, latent, width, clamp, x, hidden);
    CUDA_CHECK(cudaGetLastError());
    static const int wide = [] {
        const auto* value = std::getenv("INFERNIX_M5_Q2_WIDE");
        return value && *value >= '1' && *value <= '6' ? *value - '0' : 0;
    }();
    bool aligned = wide && !(latent % 32) && !(reinterpret_cast<std::uintptr_t>(hidden) & 15);
    for (int e = 0; aligned && e < jobs.count; ++e) {
        aligned = !(reinterpret_cast<std::uintptr_t>(jobs.down[e]) & 3);
    }
    if (aligned) {
        const int threads = wide > 4 ? 64 : (wide%2 ? 256 : 128);
        if (wide <= 2 || wide == 5) {
            experts_down_packed<4><<<dim3(latent*8/threads, jobs.count), threads, 0, stream>>>(jobs, latent, width, hidden, rows);
        } else {
            experts_down_packed<2><<<dim3(latent*16/threads, jobs.count), threads, 0, stream>>>(jobs, latent, width, hidden, rows);
        }
    } else {
        experts_down<false><<<dim3((latent + 7) / 8, jobs.count), kThreads, 0, stream>>>(jobs, latent, width, hidden, rows);
    }
    CUDA_CHECK(cudaGetLastError());
    experts_sum<<<blocks_for(latent), kThreads, 0, stream>>>(jobs, latent, rows, sum);
    CUDA_CHECK(cudaGetLastError());
}

void matvec_iq2_xxs(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream) {
    matvec_iq2_xxs_kernel<<<(rows + 7) / 8, kThreads, 0, stream>>>(static_cast<const unsigned short*>(weight), rows,
                                                                   cols / 256, x, out);
    CUDA_CHECK(cudaGetLastError());
}

void matvec_q2_k(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream) {
    matvec_q2_k_kernel<<<(rows + 7) / 8, kThreads, 0, stream>>>(static_cast<const unsigned char*>(weight), rows,
                                                                cols / 256, x, out);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// INFERNIX_M5_Q8_TILE=0 keeps Q8_0 on the generic tensor kernel (a check for the tile below).
bool q8_tile_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("INFERNIX_M5_Q8_TILE");
        return !(value && value[0] == '0');
    }();
    return enabled;
}

// Q8_0 on tensor cores, the tile of hy4's q8_gemm (docs/maintainer/hy4-flash-port.md) reading
// GGUF's interleaved 34-byte blocks: 64 rows x 64 tokens per CUDA block, four warps of 32 x 32,
// 64 columns per step with the next step's operands fetched while the current one multiplies.
// The int8 codes are exact in binary16; a block's scale multiplies its 32-column partial sum in
// FP32. Activations are rounded to binary16. cols % 64 == 0, 4-byte aligned matrix.
constexpr int kQ8Ld = 72; // shared row stride in halves: ldmatrix rows on distinct banks

struct Q8Tile {
    __half a[64 * kQ8Ld];
    __half b[64 * kQ8Ld];
    float s[64 * 2]; // [row][block of the step]
};

__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p))));
}
// Byte i of v as an exact float (int8), without I2F.
__device__ __forceinline__ float sbyte_exact(unsigned v, int i) {
    const unsigned f = __byte_perm(v ^ 0x80808080U, 0x4B000000U, 0x7440U | static_cast<unsigned>(i));
    return __fsub_rn(__uint_as_float(f), 8388736.0F);
}
__device__ __forceinline__ unsigned h2_bits(__half2 v) { return *reinterpret_cast<unsigned*>(&v); }
__device__ __forceinline__ uint2 i8x4_h(unsigned w) {
    uint2 r;
    r.x = h2_bits(__floats2half2_rn(sbyte_exact(w, 0), sbyte_exact(w, 1)));
    r.y = h2_bits(__floats2half2_rn(sbyte_exact(w, 2), sbyte_exact(w, 3)));
    return r;
}

__global__ void __launch_bounds__(128) q8_tc_kernel(const unsigned* weight, int rows, int cols, int col_blocks,
                                                    const float* x, long long x_pitch, float* out,
                                                    long long out_pitch, int tokens) {
    __shared__ __align__(16) Q8Tile s;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    const int r0 = blockIdx.x * 64, c0 = blockIdx.y * 64;
    // Load slots: weight row tid / 2 and token tid / 2, the 32 columns of half tid & 1.
    const int lr = tid >> 1, lh = tid & 1;
    const bool row_ok = r0 + lr < rows, col_ok = c0 + lr < tokens;
    const long long block0 = static_cast<long long>(r0 + lr) * col_blocks + lh;
    const float* xrow      = x + static_cast<long long>(c0 + lr) * x_pitch + lh * 32;
    unsigned wr[8];
    float sr = 0.0F;
    float4 br[8];
    const auto fetch = [&](int k0) {
        if (row_ok) {
            // Block `index` starts at byte 34 * index: at a word boundary when index is even, two
            // bytes into a word when it is odd. Nine aligned words hold it either way.
            const long long index = block0 + k0 / 32;
            const unsigned* p     = weight + ((17 * index) >> 1);
            unsigned previous     = __ldg(p);
            if (index & 1) {
                sr = __half2float(__ushort_as_half(static_cast<unsigned short>(previous >> 16)));
#pragma unroll
                for (int i = 0; i < 8; ++i) { wr[i] = __ldg(p + 1 + i); }
            } else {
                sr = __half2float(__ushort_as_half(static_cast<unsigned short>(previous & 0xFFFFU)));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned next = __ldg(p + 1 + i);
                    wr[i]               = (previous >> 16) | (next << 16);
                    previous            = next;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) { wr[i] = 0x00000000U; }
            sr = 0.0F;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            br[i] = col_ok ? __ldg(reinterpret_cast<const float4*>(xrow + k0) + i) : make_float4(0.F, 0.F, 0.F, 0.F);
        }
    };
    float acc[2][4][4], tmp[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
            for (int e = 0; e < 4; ++e) { acc[mi][ni][e] = tmp[mi][ni][e] = 0.0F; }
        }
    }
    fetch(0);
    for (int k0 = 0; k0 < cols; k0 += 64) {
        __syncthreads();
        {
            uint4* da = reinterpret_cast<uint4*>(s.a + lr * kQ8Ld + lh * 32);
            uint4* db = reinterpret_cast<uint4*>(s.b + lr * kQ8Ld + lh * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint2 p = i8x4_h(wr[2 * i]), q = i8x4_h(wr[2 * i + 1]);
                da[i]         = make_uint4(p.x, p.y, q.x, q.y);
                const float4 u = br[2 * i], v = br[2 * i + 1];
                db[i] = make_uint4(h2_bits(__floats2half2_rn(u.x, u.y)), h2_bits(__floats2half2_rn(u.z, u.w)),
                                   h2_bits(__floats2half2_rn(v.x, v.y)), h2_bits(__floats2half2_rn(v.z, v.w)));
            }
            s.s[lr * 2 + lh] = sr;
        }
        __syncthreads();
        if (k0 + 64 < cols) { fetch(k0 + 64); }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned a[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                ldsm_x4(a[mi], s.a + (wm * 32 + mi * 16 + (lane & 15)) * kQ8Ld + ks * 16 + (lane >> 4) * 8);
            }
            const int bn = (lane & 7) + ((lane >> 4) << 3), bk = ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                unsigned bh[4];
                ldsm_x4(bh, s.b + (wn * 32 + nj * 16 + bn) * kQ8Ld + ks * 16 + bk);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_f16(tmp[mi][2 * nj], a[mi], bh[0], bh[1]);
                    mma_f16(tmp[mi][2 * nj + 1], a[mi], bh[2], bh[3]);
                }
            }
            if (ks & 1) { // a 32-column block is complete: its scale, then the next block's sum
                const int g = lane >> 2;
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int r    = wm * 32 + mi * 16 + g;
                    const float s0 = s.s[r * 2 + (ks >> 1)], s1 = s.s[(r + 8) * 2 + (ks >> 1)];
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        acc[mi][ni][0] = __fmaf_rn(tmp[mi][ni][0], s0, acc[mi][ni][0]);
                        acc[mi][ni][1] = __fmaf_rn(tmp[mi][ni][1], s0, acc[mi][ni][1]);
                        acc[mi][ni][2] = __fmaf_rn(tmp[mi][ni][2], s1, acc[mi][ni][2]);
                        acc[mi][ni][3] = __fmaf_rn(tmp[mi][ni][3], s1, acc[mi][ni][3]);
                        tmp[mi][ni][0] = tmp[mi][ni][1] = tmp[mi][ni][2] = tmp[mi][ni][3] = 0.0F;
                    }
                }
            }
        }
    }
    const int gq = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = r0 + wm * 32 + mi * 16 + gq + (e >= 2 ? 8 : 0);
                const int tok = c0 + wn * 32 + ni * 8 + 2 * tq + (e & 1);
                if (row < rows && tok < tokens) { out[static_cast<long long>(tok) * out_pitch + row] = acc[mi][ni][e]; }
            }
        }
    }
}

void launch_matmat(QType format, const void* weight, bool aligned, int rows, int cols, const float* x,
                   long long x_pitch, const std::int32_t* x_rows, float* out, long long out_pitch, int tokens,
                   const MatmatSlice* slices, int slice_count, int base, bool tensor, cudaStream_t stream) {
    if (format == QType::NVFP4_MUL) {
        check_nano_shape(rows, cols);
    }
    const auto* w        = static_cast<const unsigned char*>(weight);
    const int col_blocks = (cols + 31) / 32;
    if (tensor && format == QType::GGUF_Q8_0 && aligned && !slices && !x_rows && base == 0 && cols % 64 == 0 &&
        reinterpret_cast<std::uintptr_t>(x) % 16 == 0 && x_pitch % 4 == 0 && q8_tile_enabled()) {
        q8_tc_kernel<<<dim3((rows + 63) / 64, (tokens + 63) / 64), 128, 0, stream>>>(
            static_cast<const unsigned*>(weight), rows, cols, col_blocks, x, x_pitch, out, out_pitch, tokens);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (tensor && cols % 32 == 0 && reinterpret_cast<std::uintptr_t>(x) % 16 == 0 && x_pitch % 4 == 0) {
        const dim3 tiles((rows + 63) / 64, slices ? slice_count : (tokens + 63) / 64);
#define INFERNIX_M5_TC(D) \
    matmat_tc_kernel<D><<<tiles, 128, 0, stream>>>(w, rows, cols, col_blocks, x, x_pitch, x_rows, out, out_pitch, \
                                                   tokens, slices, base)
        switch (format) {
        case QType::GGUF_Q8_0: INFERNIX_M5_TC(DecodeQ8Bytes); break;
        case QType::NVFP4_MUL: INFERNIX_M5_TC(DecodeNano); break;
        case QType::FP32: INFERNIX_M5_TC(DecodeFp32); break;
        case QType::GGUF_IQ2_XXS:
            if (cols % 256) { throw std::invalid_argument("Mistral 5 matmat: 256-value blocks need whole blocks"); }
            INFERNIX_M5_TC(DecodeIq2Xxs);
            break;
        case QType::GGUF_Q2_K:
            if (cols % 256) { throw std::invalid_argument("Mistral 5 matmat: 256-value blocks need whole blocks"); }
            INFERNIX_M5_TC(DecodeQ2K);
            break;
        default: throw std::invalid_argument("Mistral 5 matmat: unsupported weight format");
        }
#undef INFERNIX_M5_TC
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int warps      = col_blocks < kTokenWarps ? col_blocks : kTokenWarps;
    const dim3 grid((rows + kTokenRows - 1) / kTokenRows, slices ? slice_count : (tokens + 31) / 32);
    const int threads = warps * 32;
#define INFERNIX_M5_MATMAT(D) \
    matmat_kernel<D><<<grid, threads, 0, stream>>>(w, rows, cols, col_blocks, x, x_pitch, x_rows, out, out_pitch, \
                                                   tokens, slices, base)
    switch (format) {
    case QType::GGUF_Q8_0:
        if (cols % 32) { throw std::invalid_argument("Mistral 5 matmat: Q8_0 columns must be a multiple of 32"); }
        if (col_blocks % 2 == 0 && aligned) {
            INFERNIX_M5_MATMAT(DecodeQ8);
        } else {
            INFERNIX_M5_MATMAT(DecodeQ8Bytes);
        }
        break;
    case QType::NVFP4_MUL: INFERNIX_M5_MATMAT(DecodeNano); break;
    case QType::FP32: INFERNIX_M5_MATMAT(DecodeFp32); break;
    case QType::GGUF_IQ2_XXS:
    case QType::GGUF_Q2_K:
        if (cols % 256) { throw std::invalid_argument("Mistral 5 matmat: 256-value blocks need whole blocks"); }
        if (format == QType::GGUF_IQ2_XXS) {
            INFERNIX_M5_MATMAT(DecodeIq2Xxs);
        } else {
            INFERNIX_M5_MATMAT(DecodeQ2K);
        }
        break;
    default: throw std::invalid_argument("Mistral 5 matmat: unsupported weight format");
    }
#undef INFERNIX_M5_MATMAT
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void matmat(QType format, const void* weight, int rows, int cols, const float* x, long long x_pitch,
            const std::int32_t* x_rows, float* out, long long out_pitch, int tokens, cudaStream_t stream,
            bool tensor) {
    launch_matmat(format, weight, reinterpret_cast<std::uintptr_t>(weight) % 4 == 0, rows, cols, x, x_pitch, x_rows,
                  out, out_pitch, tokens, nullptr, 0, 0, tensor, stream);
}

void matmat_slices(QType format, const MatmatSlice* slices, int slice_count, bool aligned, int rows, int cols,
                   const float* x, long long x_pitch, const std::int32_t* x_rows, float* out, long long out_pitch,
                   int base, cudaStream_t stream, bool tensor) {
    launch_matmat(format, nullptr, aligned, rows, cols, x, x_pitch, x_rows, out, out_pitch, 0, slices, slice_count,
                  base, tensor, stream);
}

void gather_axpy(float* y, long long y_pitch, const std::int32_t* starts, const std::int32_t* pairs,
                 const float* weights, const float* x, int width, int tokens, cudaStream_t stream) {
    gather_axpy_kernel<<<dim3((width + kThreads - 1) / kThreads, tokens), kThreads, 0, stream>>>(
        y, y_pitch, starts, pairs, weights, x, width);
    CUDA_CHECK(cudaGetLastError());
}

void scatter_axpy(float* y, long long y_pitch, const std::int32_t* rows, const float* weights, const float* x,
                  int width, int pairs, cudaStream_t stream) {
    scatter_axpy_kernel<<<blocks_for(width), kThreads, 0, stream>>>(y, y_pitch, rows, weights, x, width, pairs);
    CUDA_CHECK(cudaGetLastError());
}

void wide_read_rms(const float* residual, int streams, int width, const float* read_logits,
                   const float* gain, float eps, float* out, int tokens, cudaStream_t stream) {
    Scalars mix{};
    for (int s = 0; s < streams; ++s) { mix.value[s] = static_cast<float>(host_sigmoid(read_logits[s])); }
    wide_read_rms_kernel<<<tokens, kThreads, 0, stream>>>(residual, streams, width, mix, gain, eps, out);
    CUDA_CHECK(cudaGetLastError());
}

void wide_write(float* residual, int streams, int width, const float* update,
                const float* write_logits, const float* retain_logits, float max_forget, int tokens,
                cudaStream_t stream) {
    Scalars keep{}, add{};
    for (int s = 0; s < streams; ++s) {
        keep.value[s] = static_cast<float>(1.0 - static_cast<double>(max_forget) * host_sigmoid(-retain_logits[s]));
        add.value[s]  = static_cast<float>(2.0 * host_sigmoid(write_logits[s]));
    }
    wide_write_kernel<<<blocks_for(width) * tokens, kThreads, 0, stream>>>(residual, streams, width, update, keep,
                                                                          add, tokens);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__device__ __forceinline__ float lanes_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) { value += __shfl_xor_sync(0xFFFFFFFFU, value, offset); }
    return value;
}

// Many short rows: one warp per row, eight rows per block, FP32 sums in a fixed order. The
// block-per-row forms above cost a launch slot and two block reductions for 64 or 128 values.
__global__ void group_rms_rows_kernel(const float* x, const float* gain, int size, float eps, float* out,
                                      int groups, long long rows) {
    const long long row = static_cast<long long>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) { return; }
    const int lane   = threadIdx.x & 31;
    const float* in  = x + row * size;
    const float* g   = gain + (row % groups) * size;
    float squares    = 0.0F;
    for (int d = lane; d < size; d += 32) { squares += in[d] * in[d]; }
    const float inverse = static_cast<float>(1.0 / sqrt(static_cast<double>(lanes_sum(squares)) / size + eps));
    for (int d = lane; d < size; d += 32) { out[row * size + d] = in[d] * inverse * g[d]; }
}
__global__ void l2_rows_kernel(float* data, int dim, float scale, long long rows) {
    const long long row = static_cast<long long>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) { return; }
    const int lane = threadIdx.x & 31;
    float* p       = data + row * dim;
    float squares  = 0.0F;
    for (int d = lane; d < dim; d += 32) { squares += p[d] * p[d]; }
    const float factor = static_cast<float>(scale / sqrt(static_cast<double>(lanes_sum(squares)) + 1e-6));
    for (int d = lane; d < dim; d += 32) { p[d] *= factor; }
}

} // namespace

void group_rms(const float* x, const float* gain, int width, int groups, float eps, float* out, int tokens,
               cudaStream_t stream, bool serial_order) {
    const long long rows = static_cast<long long>(groups) * tokens;
    if ((serial_order ? groups : rows) >= 64 && width / groups <= 2048) {
        group_rms_rows_kernel<<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x, gain, width / groups, eps,
                                                                                       out, groups, rows);
    } else {
        group_rms_kernel<<<groups * tokens, kThreads, 0, stream>>>(x, gain, width / groups, eps, out, groups);
    }
    CUDA_CHECK(cudaGetLastError());
}

void layer_norm(const float* x, const float* gain, const float* bias, int width, float eps,
                float* out, int tokens, cudaStream_t stream) {
    layer_norm_kernel<<<tokens, kThreads, 0, stream>>>(x, gain, bias, width, eps, out);
    CUDA_CHECK(cudaGetLastError());
}

void sqrelu(float* x, int count, float clamp, cudaStream_t stream) {
    sqrelu_kernel<<<blocks_for(count), kThreads, 0, stream>>>(x, count, clamp);
    CUDA_CHECK(cudaGetLastError());
}

void axpy(float* y, const float* x, float a, int count, cudaStream_t stream) {
    axpy_kernel<<<blocks_for(count), kThreads, 0, stream>>>(y, x, a, count);
    CUDA_CHECK(cudaGetLastError());
}

void silu_gate(float* x, const float* gate, int count, cudaStream_t stream) {
    silu_gate_kernel<<<blocks_for(count), kThreads, 0, stream>>>(x, gate, count);
    CUDA_CHECK(cudaGetLastError());
}

// The last kernel - 1 inputs become the history (after every slice above has read the old one).
__global__ void conv_history_kernel(float* history, const float* x, int channels, int kernel, int tokens) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) { return; }
    for (int j = 0; j + 1 < kernel; ++j) { // ascending: reads only entries not yet overwritten
        const int u = tokens - (kernel - 1) + j;
        history[static_cast<long long>(j) * channels + c] =
            u >= 0 ? x[static_cast<long long>(u) * channels + c] : history[static_cast<long long>(kernel - 1 + u) * channels + c];
    }
}

void conv_silu(float* history, const float* x, const float* taps, int channels, int kernel,
               float* out, int tokens, cudaStream_t stream, float* after_first, int snapshot_stride) {
    const dim3 grid(blocks_for(channels), (tokens + 15) / 16);
    conv_silu_tokens_kernel<<<grid, kThreads, 0, stream>>>(history, x, taps, channels, kernel, out, tokens, after_first, snapshot_stride);
    CUDA_CHECK(cudaGetLastError());
    if (grid.y == 1) { return; }
    conv_history_kernel<<<blocks_for(channels), kThreads, 0, stream>>>(history, x, channels, kernel, tokens);
    CUDA_CHECK(cudaGetLastError());
}

void l2_normalize_rows(float* data, int rows, int dim, float scale, cudaStream_t stream, int dispatch_rows) {
    if ((dispatch_rows ? dispatch_rows : rows) >= 64 && dim <= 2048) {
        l2_rows_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(data, dim, scale, rows);
    } else {
        l2_normalize_rows_kernel<<<rows, kThreads, 0, stream>>>(data, dim, scale);
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) { value += __shfl_xor_sync(0xFFFFFFFFU, value, offset); }
    return value;
}

// The same recurrence with one warp per (value column, head): a lane keeps key_dim / 32 state
// values in registers for the whole scan, so a token costs a few dozen register operations and
// five shuffles per dot product instead of a walk over global memory. Sums are FP32 in a fixed
// tree order. key_dim is R * 32.
// In place, one thread per (token, head): decay logits become decay factors and beta logits become
// gates, so the scan does no transcendental (FP64 ones dominated it).
__global__ void gdp_prepare_kernel(GdpGeometry g, float* decay, float* beta, const float* a_log,
                                   const float* dt_bias, int tokens) {
    const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(tokens) * g.heads) { return; }
    const int head = static_cast<int>(index % g.heads);
    double log_decay = -exp(static_cast<double>(a_log[head])) * softplus_d(static_cast<double>(decay[index]) + dt_bias[head]);
    if (g.decay_lower_bound < 0 && log_decay < g.decay_lower_bound) { log_decay = g.decay_lower_bound; }
    decay[index] = static_cast<float>(exp(log_decay));
    for (int step = 0; step < g.steps; ++step) {
        beta[index * g.steps + step] = static_cast<float>(sigmoid_d(beta[index * g.steps + step]));
    }
}

template <int R, bool Contiguous = false>
__global__ void gdp_scan_kernel(GdpGeometry g, float* state, const float* q, const float* k, const float* v,
                                const float* decay, const float* beta, float* out, int tokens, float* after_first, int snapshot_stride) {
    const int j = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    float* base = state + static_cast<long long>(head) * g.key_dim * g.value_dim + j;
    if constexpr (Contiguous) { base = state + (head * g.value_dim + j) * g.key_dim; }
    const int stride = Contiguous ? 1 : g.value_dim;
    float s[R];
    for (int r = 0; r < R; ++r) { s[r] = base[(lane + 32 * r) * stride]; }
    for (int t = 0; t < tokens; ++t) {
        const float* kt = k + (static_cast<long long>(t) * g.heads + head) * g.steps * g.key_dim + lane;
        const float* vt = v + (static_cast<long long>(t) * g.heads + head) * g.steps * g.value_dim + j;
        const float* bt = beta + (static_cast<long long>(t) * g.heads + head) * g.steps;
        const float factor = decay[static_cast<long long>(t) * g.heads + head]; // prepared
        for (int r = 0; r < R; ++r) { s[r] *= factor; }
        for (int step = 0; step < g.steps; ++step) {
            float kk[R], partial = 0.0F;
            for (int r = 0; r < R; ++r) {
                kk[r] = kt[step * g.key_dim + 32 * r];
                partial += s[r] * kk[r];
            }
            const float predicted = warp_sum(partial);
            const float difference = (vt[step * g.value_dim] - predicted) * bt[step]; // prepared
            for (int r = 0; r < R; ++r) { s[r] += kk[r] * difference; }
        }
        const float* qt = q + (static_cast<long long>(t) * g.heads + head) * g.key_dim + lane;
        float partial   = 0.0F;
        for (int r = 0; r < R; ++r) { partial += s[r] * qt[32 * r]; }
        const float sum = warp_sum(partial);
        if (lane == 0) { out[(static_cast<long long>(t) * g.heads + head) * g.value_dim + j] = sum; }
        if (after_first && (snapshot_stride ? t + 1 < tokens : t == 0)) {
            for (int r = 0; r < R; ++r) {
                const auto row = static_cast<long long>(head) * g.key_dim + lane + 32 * r;
                const auto at = Contiguous ? (head * g.value_dim + j) * g.key_dim + lane + 32 * r : row * g.value_dim + j;
                after_first[t * snapshot_stride + at] = s[r];
            }
        }
    }
    for (int r = 0; r < R; ++r) { base[(lane + 32 * r) * stride] = s[r]; }
}

} // namespace

void gdp_update_reference(const GdpGeometry& geometry, float* state, const float* q, const float* k,
                          const float* v, const float* decay, const float* beta, const float* a_log,
                          const float* dt_bias, float* out, int tokens, cudaStream_t stream) {
    gdp_update_kernel<<<geometry.heads, geometry.value_dim < 1024 ? geometry.value_dim : 1024, 0, stream>>>(
        geometry, state, q, k, v, decay, beta, a_log, dt_bias, out, tokens, nullptr, 0);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_update(const GdpGeometry& geometry, float* state, const float* q, const float* k,
                const float* v, float* decay, float* beta, const float* a_log,
                const float* dt_bias, float* out, int tokens, cudaStream_t stream, float* after_first, int snapshot_stride) {
    const dim3 grid(geometry.value_dim, geometry.heads);
    if ((geometry.key_dim == 128 || geometry.key_dim == 64) && geometry.value_dim <= 65535) {
        const long long count = static_cast<long long>(tokens) * geometry.heads;
        gdp_prepare_kernel<<<static_cast<unsigned>((count + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
            geometry, decay, beta, a_log, dt_bias, tokens);
        if (geometry.key_contiguous && geometry.key_dim == 128) {
            gdp_scan_kernel<4, true><<<grid, 32, 0, stream>>>(geometry, state, q, k, v, decay, beta, out, tokens, after_first, snapshot_stride);
        } else if (geometry.key_dim == 128) {
            gdp_scan_kernel<4><<<grid, 32, 0, stream>>>(geometry, state, q, k, v, decay, beta, out, tokens, after_first, snapshot_stride);
        } else {
            gdp_scan_kernel<2><<<grid, 32, 0, stream>>>(geometry, state, q, k, v, decay, beta, out, tokens, after_first, snapshot_stride);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    gdp_update_kernel<<<geometry.heads, geometry.value_dim < 1024 ? geometry.value_dim : 1024, 0, stream>>>(
        geometry, state, q, k, v, decay, beta, a_log, dt_bias, out, tokens, after_first, snapshot_stride);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void store_i8_rows(const float* input, signed char* output, int dim) {
    __shared__ double shared[kThreads];
    const int d = threadIdx.x;
    const float value = d < dim ? input[size_t(blockIdx.x) * dim + d] : 0.f;
    const float magnitude = fabsf(value);
    const double peak = block_max(shared, magnitude < INFINITY ? magnitude : INFINITY);
    // Invalid projections must not be hidden as finite zero rows.
    const float scale = peak < INFINITY ? float(peak / 127.0) : __uint_as_float(0x7FC00000U);
    auto* row = output + size_t(blockIdx.x) * (dim + sizeof(float));
    if (!d) *reinterpret_cast<float*>(row + dim) = scale;
    if (d < dim) row[d] = scale > 0.f ? max(-127, min(127, __float2int_rn(value / scale))) : 0;
}

void store_int8(const float* x, void* out, int dim, int rows, cudaStream_t stream) {
    if (!x || !out || (dim != 128 && dim != 256) || rows < 1 || reinterpret_cast<std::uintptr_t>(out) % alignof(float))
        throw std::invalid_argument("invalid INT8 cache geometry");
    store_i8_rows<<<rows, kThreads, 0, stream>>>(x, static_cast<signed char*>(out), dim);
    CUDA_CHECK(cudaGetLastError());
}

template<class T>
__device__ __forceinline__ float read_cache(const T* base, long long row, int width, int d) {
    if constexpr (std::is_same_v<T, signed char>) {
        const auto* p = base + row * (width + sizeof(float));
        return float(p[d]) * *reinterpret_cast<const float*>(p + width);
    } else {
        return as_float(base[row * width + d]);
    }
}

void store_half(const float* x, void* out, int count, cudaStream_t stream) {
    store_half_kernel<<<blocks_for(count), kThreads, 0, stream>>>(x, static_cast<__half*>(out), count);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

constexpr int kMaxBatchHeads = 32;

// Token-batched forms. Token t of the pass sees rows [0, first_count + t). FP32 sums; one launch
// serves every token.

// scores[token][row] = sum over index heads of weight * scale * relu(query_head . key_row).
// grid (row tiles, tokens).
template <typename T, int FixedHeads = 0>
__global__ void index_scores_batch_kernel(const float* queries, const T* keys, const float* weights, int dynamic_heads,
                                          int dim, int first_count, float scale, float* scores, long long pitch) {
    const int heads = FixedHeads ? FixedHeads : dynamic_heads;
    extern __shared__ float q[]; // [heads][dim] then [heads]
    const int token = blockIdx.y, count = first_count + token;
    if (static_cast<int>(blockIdx.x * blockDim.x) >= count) { return; }
    for (int i = threadIdx.x; i < heads * dim; i += blockDim.x) {
        q[i] = queries[static_cast<long long>(token) * heads * dim + i];
    }
    if (static_cast<int>(threadIdx.x) < heads) {
        q[heads * dim + threadIdx.x] = weights[static_cast<long long>(token) * heads + threadIdx.x] * scale;
    }
    __syncthreads();
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) { return; }

    float dot[FixedHeads ? FixedHeads : kMaxBatchHeads];
    for (int head = 0; head < heads; ++head) { dot[head] = 0.0F; }
    for (int d = 0; d < dim; ++d) {
        const float value = read_cache(keys, row, dim, d);
        for (int head = 0; head < heads; ++head) { dot[head] += q[head * dim + d] * value; }
    }
    float score = 0.0F;
    for (int head = 0; head < heads; ++head) {
        if (dot[head] > 0.0F) { score += q[heads * dim + head] * dot[head]; }
    }
    scores[static_cast<long long>(token) * pitch + row] = score + 0.0F; // never -0
}

__device__ __forceinline__ unsigned sortable(float value) {
    const unsigned bits = __float_as_uint(value);
    return (bits & 0x80000000U) ? ~bits : bits | 0x80000000U;
}

// The top_k best rows of each token in ascending row order, ties to the earlier row; a token with
// no more than top_k rows gets them all. One block per token: a radix select of the k-th best
// score, then an ordered compaction.
__global__ void index_select_kernel(const float* scores, long long pitch, int first_count, int top_k,
                                    std::int32_t* selected) {
    __shared__ unsigned histogram[256];
    __shared__ unsigned prefix, mask, remaining;
    __shared__ int greater[1024], equal[1024];
    const int token = blockIdx.x, count = first_count + token;
    const float* s      = scores + static_cast<long long>(token) * pitch;
    std::int32_t* out   = selected + static_cast<long long>(token) * top_k;
    if (count <= top_k) {
        for (int i = threadIdx.x; i < count; i += blockDim.x) { out[i] = i; }
        return;
    }
    if (threadIdx.x == 0) { prefix = 0, mask = 0, remaining = static_cast<unsigned>(top_k); }
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) { histogram[threadIdx.x] = 0; }
        __syncthreads();
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            const unsigned key = sortable(s[i]);
            if ((key & mask) == prefix) { atomicAdd(&histogram[(key >> shift) & 255U], 1U); }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int bin = 255;
            while (bin > 0 && remaining > histogram[bin]) { remaining -= histogram[bin--]; }
            prefix |= static_cast<unsigned>(bin) << shift;
            mask |= 255U << shift;
        }
        __syncthreads();
    }
    // prefix is the k-th best key; `remaining` rows equal to it are taken, the earliest ones.
    const unsigned threshold = prefix, need = remaining;
    const int segment = (count + blockDim.x - 1) / blockDim.x;
    const int begin = threadIdx.x * segment, end = min(count, begin + segment);
    int above = 0, same = 0;
    for (int i = begin; i < end; ++i) {
        const unsigned key = sortable(s[i]);
        above += key > threshold;
        same += key == threshold;
    }
    greater[threadIdx.x] = above, equal[threadIdx.x] = same;
    __syncthreads();
    if (threadIdx.x == 0) {
        int position = 0;
        unsigned before = 0;
        for (unsigned thread = 0; thread < blockDim.x; ++thread) {
            const unsigned e     = static_cast<unsigned>(equal[thread]);
            const unsigned taken = before >= need ? 0U : min(e, need - before);
            const int total      = greater[thread] + static_cast<int>(taken);
            greater[thread]      = position;
            equal[thread]        = static_cast<int>(before);
            position += total;
            before += e;
        }
    }
    __syncthreads();
    int position    = greater[threadIdx.x];
    unsigned before = static_cast<unsigned>(equal[threadIdx.x]);
    for (int i = begin; i < end; ++i) {
        const unsigned key = sortable(s[i]);
        if (key > threshold) {
            out[position++] = i;
        } else if (key == threshold) {
            if (before < need) { out[position++] = i; }
            ++before;
        }
    }
}

// A decode window has too few tokens to fill the GPU with the prefill
// mapping. Expose independent heads without splitting any FP32 reduction.
template<class T>
__global__ void nano_scores(AttentionBatch a) {
    const int t = blockIdx.z, head = t * 16 + blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= min(a.top_k, a.first_count + t)) { return; }
    const int row = a.selected[t * a.top_k + i];
    const auto* key = static_cast<const T*>(a.keys);
    const float* query = a.queries + head * 256;
    float sum = 0;
#pragma unroll 16
    for (int d = 0; d < 256; ++d) { sum += query[d] * read_cache(key, row, 256, d); }
    a.scores[head * a.top_k + i] = sum * a.scale;
}

template<class T>
__global__ void nano_mix(AttentionBatch a) {
    const int t = blockIdx.z, head = t * 16 + blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int used = min(a.top_k, a.first_count + t);
    const auto* values = static_cast<const T*>(a.values);
    const auto* selected = a.selected + t * a.top_k;
    const float* scores = a.scores + head * a.top_k;
    float sum = 0;
#pragma unroll 16
    for (int i = 0; i < used; ++i) { sum += scores[i] * read_cache(values, selected[i], 256, d); }
    a.out[head * 256 + d] = sum;
}

// scores[token][head][index] = scale * query_head . key(selected[token][index]). The key heads are
// shared (one KV head), so a row is read once for every query head. grid (index tiles, tokens).
template <typename T>
__global__ void attention_scores_batch_kernel(const float* queries, const T* keys, const std::int32_t* selected,
                                              int top_k, int first_count, int heads, int key_dim, float scale,
                                              float* scores) {
    extern __shared__ float q[]; // [heads][key_dim]
    const int token = blockIdx.y, used = min(first_count + token, top_k);
    if (static_cast<int>(blockIdx.x * blockDim.x) >= used) { return; }
    for (int i = threadIdx.x; i < heads * key_dim; i += blockDim.x) {
        q[i] = queries[static_cast<long long>(token) * heads * key_dim + i];
    }
    __syncthreads();
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= used) { return; }
    const int key_row = selected[static_cast<long long>(token) * top_k + index];
    float dot[kMaxBatchHeads];
    for (int head = 0; head < heads; ++head) { dot[head] = 0.0F; }
    for (int d = 0; d < key_dim; ++d) {
        const float value = read_cache(keys, key_row, key_dim, d);
        for (int head = 0; head < heads; ++head) { dot[head] += q[head * key_dim + d] * value; }
    }
    for (int head = 0; head < heads; ++head) {
        scores[(static_cast<long long>(token) * heads + head) * top_k + index] = dot[head] * scale;
    }
}

// Softmax in place over each (token, head) row of scores. grid (heads, tokens).
__global__ void attention_normalize_kernel(float* scores, int top_k, int first_count, int heads) {
    __shared__ double shared[kThreads];
    const int token = blockIdx.y, used = min(first_count + token, top_k);
    float* row = scores + (static_cast<long long>(token) * heads + blockIdx.x) * top_k;
    double local = -INFINITY;
    for (int index = threadIdx.x; index < used; index += blockDim.x) { local = fmax(local, static_cast<double>(row[index])); }
    const float maximum = static_cast<float>(block_max(shared, local));
    double partial = 0;
    for (int index = threadIdx.x; index < used; index += blockDim.x) {
        const float weight = expf(row[index] - maximum);
        row[index]         = weight;
        partial += weight;
    }
    const float inverse = static_cast<float>(1.0 / block_sum(shared, partial));
    for (int index = threadIdx.x; index < used; index += blockDim.x) { row[index] *= inverse; }
}

// out[token][head][d] = sum over indices of weight[token][head][index] * value(selected[index])[d].
// A value row is read once for every head. grid (value tiles, tokens).
template <typename T>
__global__ void attention_mix_batch_kernel(const float* weights, const T* values, const std::int32_t* selected,
                                           int top_k, int first_count, int heads, int value_dim, float* out) {
    constexpr int kTile = 32;
    __shared__ float w[kMaxBatchHeads * kTile];
    __shared__ std::int32_t rows[kTile];
    const int token = blockIdx.y, used = min(first_count + token, top_k);
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const float* weight      = weights + static_cast<long long>(token) * heads * top_k;
    const std::int32_t* pick = selected + static_cast<long long>(token) * top_k;
    float sum[kMaxBatchHeads];
    for (int head = 0; head < heads; ++head) { sum[head] = 0.0F; }
    for (int base = 0; base < used; base += kTile) {
        const int tile = min(kTile, used - base);
        for (int i = threadIdx.x; i < heads * kTile; i += blockDim.x) {
            const int head = i / kTile, r = i % kTile;
            w[i] = r < tile ? weight[static_cast<long long>(head) * top_k + base + r] : 0.0F;
        }
        if (static_cast<int>(threadIdx.x) < kTile) { rows[threadIdx.x] = threadIdx.x < tile ? pick[base + threadIdx.x] : 0; }
        __syncthreads();
        if (d < value_dim) {
            for (int r = 0; r < tile; ++r) {
                const float value = read_cache(values, rows[r], value_dim, d);
                for (int head = 0; head < heads; ++head) { sum[head] += w[head * kTile + r] * value; }
            }
        }
        __syncthreads();
    }
    if (d < value_dim) {
        for (int head = 0; head < heads; ++head) {
            out[(static_cast<long long>(token) * heads + head) * value_dim + d] = sum[head];
        }
    }
}

} // namespace

namespace {

// 32 cache values as halves: FP16 caches are copied, FP32 ones rounded. `ok` false gives zeros.
__device__ __forceinline__ void load_half32(const __half* p, bool ok, uint4 (&out)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { out[i] = ok ? __ldg(reinterpret_cast<const uint4*>(p) + i) : make_uint4(0, 0, 0, 0); }
}
__device__ __forceinline__ void load_half32(const float* p, bool ok, uint4 (&out)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 u = ok ? __ldg(reinterpret_cast<const float4*>(p) + 2 * i) : make_float4(0.F, 0.F, 0.F, 0.F);
        const float4 v = ok ? __ldg(reinterpret_cast<const float4*>(p) + 2 * i + 1) : make_float4(0.F, 0.F, 0.F, 0.F);
        out[i] = make_uint4(h2_bits(__floats2half2_rn(u.x, u.y)), h2_bits(__floats2half2_rn(u.z, u.w)),
                            h2_bits(__floats2half2_rn(v.x, v.y)), h2_bits(__floats2half2_rn(v.z, v.w)));
    }
}
__device__ __forceinline__ float cache_value(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float cache_value(const float* p) { return *p; }

// Tensor-core forms of the batched attention kernels (binary16 operands, FP32 sums).

// Index scores: 64 rows x 8 tokens (x 8 index heads) per block; the heads' weighted ReLU sum is
// taken in the epilogue. The top-k taken from these scores is sensitive to their rounding, so a
// query enters as two binary16 terms (its rounding and the remainder): with FP16 caches the
// products are those of the FP32 kernel up to the order of the sums. heads == 8, dim % 64 == 0.
// grid (row tiles, token groups of 8).
template <typename T>
__global__ void __launch_bounds__(128) index_scores_tc_kernel(const float* queries, const T* keys, const float* weights,
                                                              int dim, int first_count, int tokens, float scale,
                                                              float* scores, long long pitch) {
    __shared__ __align__(16) __half sa[64 * kQ8Ld];
    __shared__ __align__(16) __half sb[64 * kQ8Ld];
    __shared__ __align__(16) __half sl[64 * kQ8Ld];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    const int r0 = blockIdx.x * 64, t0 = blockIdx.y * 8;
    const int last_token = min(t0 + 7, tokens - 1);
    if (r0 >= first_count + last_token) { return; }
    const int lr = tid >> 1, lh = tid & 1;
    const bool row_ok = r0 + lr < first_count + last_token, col_ok = t0 + (lr >> 3) < tokens;
    const T* krow     = keys + static_cast<long long>(r0 + lr) * dim + lh * 32;
    const float* qrow = queries + (static_cast<long long>(t0 + (lr >> 3)) * 8 + (lr & 7)) * dim + lh * 32;
    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) { acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0F; }
    }
    for (int k0 = 0; k0 < dim; k0 += 64) {
        uint4 a[4];
        unsigned hi[16], lo[16];
        load_half32(krow + k0, row_ok, a);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float u = col_ok ? qrow[k0 + 2 * i] : 0.0F, v = col_ok ? qrow[k0 + 2 * i + 1] : 0.0F;
            const __half2 h = __floats2half2_rn(u, v);
            const float2 hf = __half22float2(h);
            hi[i]           = h2_bits(h);
            lo[i]           = h2_bits(__floats2half2_rn(__fsub_rn(u, hf.x), __fsub_rn(v, hf.y)));
        }
        __syncthreads();
        uint4* da = reinterpret_cast<uint4*>(sa + lr * kQ8Ld + lh * 32);
        uint4* db = reinterpret_cast<uint4*>(sb + lr * kQ8Ld + lh * 32);
        uint4* dl = reinterpret_cast<uint4*>(sl + lr * kQ8Ld + lh * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            da[i] = a[i];
            db[i] = make_uint4(hi[4 * i], hi[4 * i + 1], hi[4 * i + 2], hi[4 * i + 3]);
            dl[i] = make_uint4(lo[4 * i], lo[4 * i + 1], lo[4 * i + 2], lo[4 * i + 3]);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned fa[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                ldsm_x4(fa[mi], sa + (wm * 32 + mi * 16 + (lane & 15)) * kQ8Ld + ks * 16 + (lane >> 4) * 8);
            }
            const int bn = (lane & 7) + ((lane >> 4) << 3), bk = ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                unsigned fb[4], fl[4];
                ldsm_x4(fb, sb + (wn * 32 + nj * 16 + bn) * kQ8Ld + ks * 16 + bk);
                ldsm_x4(fl, sl + (wn * 32 + nj * 16 + bn) * kQ8Ld + ks * 16 + bk);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_f16(acc[mi][2 * nj], fa[mi], fb[0], fb[1]);
                    mma_f16(acc[mi][2 * nj + 1], fa[mi], fb[2], fb[3]);
                    mma_f16(acc[mi][2 * nj], fa[mi], fl[0], fl[1]);
                    mma_f16(acc[mi][2 * nj + 1], fa[mi], fl[2], fl[3]);
                }
            }
        }
    }
    const int gq = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int token = t0 + wn * 4 + ni;
        float w0 = 0.0F, w1 = 0.0F;
        if (token < tokens) {
            w0 = weights[static_cast<long long>(token) * 8 + 2 * tq];
            w1 = weights[static_cast<long long>(token) * 8 + 2 * tq + 1];
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            float lower = fmaxf(acc[mi][ni][0], 0.0F) * w0 + fmaxf(acc[mi][ni][1], 0.0F) * w1;
            float upper = fmaxf(acc[mi][ni][2], 0.0F) * w0 + fmaxf(acc[mi][ni][3], 0.0F) * w1;
            lower += __shfl_xor_sync(0xFFFFFFFFU, lower, 1);
            lower += __shfl_xor_sync(0xFFFFFFFFU, lower, 2);
            upper += __shfl_xor_sync(0xFFFFFFFFU, upper, 1);
            upper += __shfl_xor_sync(0xFFFFFFFFU, upper, 2);
            if (tq == 0 && token < tokens) {
                const int row = r0 + wm * 32 + mi * 16 + gq, count = first_count + token;
                if (row < count) { scores[static_cast<long long>(token) * pitch + row] = lower * scale + 0.0F; }
                if (row + 8 < count) { scores[static_cast<long long>(token) * pitch + row + 8] = upper * scale + 0.0F; }
            }
        }
    }
}

// Attention scores: 64 selected rows x 32 heads per block. key_dim % 64 == 0, heads <= 32.
// grid (index tiles of 64, tokens).
template <typename T>
__global__ void __launch_bounds__(128) attention_scores_tc_kernel(const float* queries, const T* keys,
                                                                  const std::int32_t* selected, int top_k,
                                                                  int first_count, int heads, int key_dim, float scale,
                                                                  float* scores) {
    __shared__ __align__(16) __half sa[64 * kQ8Ld];
    __shared__ __align__(16) __half sb[32 * kQ8Ld];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    const int token = blockIdx.y, used = min(first_count + token, top_k), r0 = blockIdx.x * 64;
    if (r0 >= used) { return; }
    const int lr = tid >> 1, lh = tid & 1;
    const bool row_ok = r0 + lr < used, col_ok = lr < heads;
    const long long key_row = row_ok ? selected[static_cast<long long>(token) * top_k + r0 + lr] : 0;

    const float* qrow       = queries + (static_cast<long long>(token) * heads + (col_ok ? lr : 0)) * key_dim + lh * 32;
    float acc[2][2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) { acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0F; }
    }
    for (int k0 = 0; k0 < key_dim; k0 += 64) {
        uint4 a[4], b[4];
        if constexpr (std::is_same_v<T, signed char>) {
            __half* target = reinterpret_cast<__half*>(a);
#pragma unroll
            for (int j = 0; j < 32; ++j)
                target[j] = __float2half_rn(row_ok ? read_cache(keys, key_row, key_dim, k0 + lh*32 + j) : 0.f);
        } else {
            load_half32(keys + key_row * key_dim + lh * 32 + k0, row_ok, a);
        }
        if (lr < 32) { load_half32(qrow + k0, col_ok, b); }
        __syncthreads();
        uint4* da = reinterpret_cast<uint4*>(sa + lr * kQ8Ld + lh * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) { da[i] = a[i]; }
        if (lr < 32) {
            uint4* db = reinterpret_cast<uint4*>(sb + lr * kQ8Ld + lh * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) { db[i] = b[i]; }
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int bn = (lane & 7) + ((lane >> 4) << 3), bk = ((lane >> 3) & 1) * 8;
            unsigned fb[4];
            ldsm_x4(fb, sb + (wn * 16 + bn) * kQ8Ld + ks * 16 + bk);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                unsigned fa[4];
                ldsm_x4(fa, sa + (wm * 32 + mi * 16 + (lane & 15)) * kQ8Ld + ks * 16 + (lane >> 4) * 8);
                mma_f16(acc[mi][0], fa, fb[0], fb[1]);
                mma_f16(acc[mi][1], fa, fb[2], fb[3]);
            }
        }
    }
    const int gq = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = r0 + wm * 32 + mi * 16 + gq + (e >= 2 ? 8 : 0), head = wn * 16 + ni * 8 + 2 * tq + (e & 1);
                if (row < used && head < heads) {
                    scores[(static_cast<long long>(token) * heads + head) * top_k + row] = acc[mi][ni][e] * scale;
                }
            }
        }
    }
}

// Mix: out[head][d] = sum over indices of weight[head][index] * value(selected[index])[d], one
// block per token, 64 indices per step. heads <= 32, value_dim <= 256.
template <typename T>
__global__ void __launch_bounds__(128) attention_mix_tc_kernel(const float* weights, const T* values,
                                                               const std::int32_t* selected, int top_k, int first_count,
                                                               int heads, int value_dim, float* out) {
    __shared__ __align__(16) __half sa[32 * kQ8Ld];  // [head][index of the step]
    __shared__ __align__(16) __half sb[256 * kQ8Ld]; // [d][index of the step]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int token = blockIdx.x, used = min(first_count + token, top_k);
    const float* weight      = weights + static_cast<long long>(token) * heads * top_k;
    const std::int32_t* pick = selected + static_cast<long long>(token) * top_k;
    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) { acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0F; }
    }
    const int head = tid >> 2, quarter = tid & 3; // weights: 16 indices of one head
    const int r = tid >> 1, part = tid & 1;       // values: 128 columns of one index
    for (int k0 = 0; k0 < used; k0 += 64) {
        __syncthreads();
        {
            __half2* target = reinterpret_cast<__half2*>(sa + head * kQ8Ld + quarter * 16);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int index = k0 + quarter * 16 + 2 * i;
                float u = 0.0F, v = 0.0F;
                if (head < heads) {
                    const float* p = weight + static_cast<long long>(head) * top_k + index;
                    if (index < used) { u = p[0]; }
                    if (index + 1 < used) { v = p[1]; }
                }
                target[i] = __floats2half2_rn(u, v);
            }
            const bool ok = k0 + r < used;
            const int row = ok ? pick[k0 + r] : 0;
            for (int d = part * 128; d < part * 128 + 128; ++d) {
                sb[d * kQ8Ld + r] = __float2half_rn(ok && d < value_dim ? read_cache(values, row, value_dim, d) : 0.0F);
            }
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned fa[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                ldsm_x4(fa[mi], sa + (mi * 16 + (lane & 15)) * kQ8Ld + ks * 16 + (lane >> 4) * 8);
            }
            const int bn = (lane & 7) + ((lane >> 4) << 3), bk = ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                unsigned fb[4];
                ldsm_x4(fb, sb + (warp * 64 + nj * 16 + bn) * kQ8Ld + ks * 16 + bk);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_f16(acc[mi][2 * nj], fa[mi], fb[0], fb[1]);
                    mma_f16(acc[mi][2 * nj + 1], fa[mi], fb[2], fb[3]);
                }
            }
        }
    }
    const int gq = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = mi * 16 + gq + (e >= 2 ? 8 : 0), d = warp * 64 + ni * 8 + 2 * tq + (e & 1);
                if (h < heads && d < value_dim) {
                    out[(static_cast<long long>(token) * heads + h) * value_dim + d] = acc[mi][ni][e];
                }
            }
        }
    }
}

} // namespace

void attention_tokens(const AttentionBatch& a, cudaStream_t stream) {
    if (a.int8 && (a.half || a.index_heads != 4 || a.index_dim != 128 ||
                   a.key_dim != 256 || a.value_dim != 256 || a.heads != 16))
        throw std::invalid_argument("INT8 attention requires Nano geometry");
    if (a.heads > kMaxBatchHeads || a.index_heads > kMaxBatchHeads) {
        throw std::runtime_error("mistral5 attention: more heads than the batched kernels hold");
    }
    const int last = a.first_count + a.tokens - 1;
    const bool tensor = a.tensor && a.key_dim % 64 == 0 && a.value_dim <= 256 && a.top_k % 4 == 0;
    // The tensor index needs FP16 caches: rounding FP32 keys would move picks.
    if (last > a.top_k && tensor && a.half && a.index_heads == 8 && a.index_dim % 64 == 0) {
        const dim3 grid((last + 63) / 64, (a.tokens + 7) / 8);
        if (a.half) {
            index_scores_tc_kernel<__half><<<grid, 128, 0, stream>>>(
                a.index_queries, static_cast<const __half*>(a.index_keys), a.index_weights, a.index_dim, a.first_count,
                a.tokens, a.index_scale, a.index_scores, a.index_pitch);
        } else {
            index_scores_tc_kernel<float><<<grid, 128, 0, stream>>>(
                a.index_queries, static_cast<const float*>(a.index_keys), a.index_weights, a.index_dim, a.first_count,
                a.tokens, a.index_scale, a.index_scores, a.index_pitch);
        }
        CUDA_CHECK(cudaGetLastError());
    } else if (last > a.top_k) {
        const dim3 grid(blocks_for(last), a.tokens);
        const std::size_t shared = static_cast<std::size_t>(a.index_heads) * (a.index_dim + 1) * sizeof(float);
        if (a.int8) {
            index_scores_batch_kernel<signed char, 4><<<grid, kThreads, shared, stream>>>(
                a.index_queries, static_cast<const signed char*>(a.index_keys), a.index_weights, a.index_heads, a.index_dim,
                a.first_count, a.index_scale, a.index_scores, a.index_pitch);
        } else if (a.nano_window && a.index_heads == 4 && a.half) {
            index_scores_batch_kernel<__half, 4><<<grid, kThreads, shared, stream>>>(
                a.index_queries, static_cast<const __half*>(a.index_keys), a.index_weights, a.index_heads, a.index_dim,
                a.first_count, a.index_scale, a.index_scores, a.index_pitch);
        } else if (a.half) {
            index_scores_batch_kernel<__half><<<grid, kThreads, shared, stream>>>(
                a.index_queries, static_cast<const __half*>(a.index_keys), a.index_weights, a.index_heads, a.index_dim,
                a.first_count, a.index_scale, a.index_scores, a.index_pitch);
        } else {
            index_scores_batch_kernel<float><<<grid, kThreads, shared, stream>>>(
                a.index_queries, static_cast<const float*>(a.index_keys), a.index_weights, a.index_heads, a.index_dim,
                a.first_count, a.index_scale, a.index_scores, a.index_pitch);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    index_select_kernel<<<a.tokens, 1024, 0, stream>>>(a.index_scores, a.index_pitch, a.first_count, a.top_k, a.selected);
    CUDA_CHECK(cudaGetLastError());
    const int used = last < a.top_k ? last : a.top_k;
    if (tensor) {
        const dim3 tiles((used + 63) / 64, a.tokens);
        if (a.int8) {
            attention_scores_tc_kernel<signed char><<<tiles, 128, 0, stream>>>(
                a.queries, static_cast<const signed char*>(a.keys), a.selected, a.top_k, a.first_count, a.heads, a.key_dim,
                a.scale, a.scores);
        } else if (a.half) {
            attention_scores_tc_kernel<__half><<<tiles, 128, 0, stream>>>(
                a.queries, static_cast<const __half*>(a.keys), a.selected, a.top_k, a.first_count, a.heads, a.key_dim,
                a.scale, a.scores);
        } else {
            attention_scores_tc_kernel<float><<<tiles, 128, 0, stream>>>(
                a.queries, static_cast<const float*>(a.keys), a.selected, a.top_k, a.first_count, a.heads, a.key_dim,
                a.scale, a.scores);
        }
        CUDA_CHECK(cudaGetLastError());
        attention_normalize_kernel<<<dim3(a.heads, a.tokens), kThreads, 0, stream>>>(a.scores, a.top_k, a.first_count,
                                                                                    a.heads);
        CUDA_CHECK(cudaGetLastError());
        if (a.int8) {
            attention_mix_tc_kernel<signed char><<<a.tokens, 128, 0, stream>>>(
                a.scores, static_cast<const signed char*>(a.values), a.selected, a.top_k, a.first_count, a.heads, a.value_dim,
                a.out);
        } else if (a.half) {
            attention_mix_tc_kernel<__half><<<a.tokens, 128, 0, stream>>>(
                a.scores, static_cast<const __half*>(a.values), a.selected, a.top_k, a.first_count, a.heads, a.value_dim,
                a.out);
        } else {
            attention_mix_tc_kernel<float><<<a.tokens, 128, 0, stream>>>(
                a.scores, static_cast<const float*>(a.values), a.selected, a.top_k, a.first_count, a.heads, a.value_dim,
                a.out);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (a.nano_window && a.heads == 16 && a.key_dim == 256 && a.value_dim == 256 && a.tokens <= 4) {
        const auto launch = [&]<class T>() {
            nano_scores<T><<<dim3((used + 63) / 64, 16, a.tokens), 64, 0, stream>>>(a);
            CUDA_CHECK(cudaGetLastError());
            attention_normalize_kernel<<<dim3(a.heads, a.tokens), kThreads, 0, stream>>>(
                a.scores, a.top_k, a.first_count, a.heads);
            CUDA_CHECK(cudaGetLastError());
            nano_mix<T><<<dim3(4, 16, a.tokens), 64, 0, stream>>>(a);
            CUDA_CHECK(cudaGetLastError());
        };
        if (a.int8) { launch.operator()<signed char>(); }
        else if (a.half) { launch.operator()<__half>(); }
        else { launch.operator()<float>(); }
        return;
    }
    const dim3 score_grid(blocks_for(used), a.tokens);
    const std::size_t shared = static_cast<std::size_t>(a.heads) * a.key_dim * sizeof(float);
    if (a.int8) {
        attention_scores_batch_kernel<signed char><<<score_grid, kThreads, shared, stream>>>(
            a.queries, static_cast<const signed char*>(a.keys), a.selected, a.top_k, a.first_count, a.heads, a.key_dim,
            a.scale, a.scores);
    } else if (a.half) {
        attention_scores_batch_kernel<__half><<<score_grid, kThreads, shared, stream>>>(
            a.queries, static_cast<const __half*>(a.keys), a.selected, a.top_k, a.first_count, a.heads, a.key_dim,
            a.scale, a.scores);
    } else {
        attention_scores_batch_kernel<float><<<score_grid, kThreads, shared, stream>>>(
            a.queries, static_cast<const float*>(a.keys), a.selected, a.top_k, a.first_count, a.heads, a.key_dim,
            a.scale, a.scores);
    }
    CUDA_CHECK(cudaGetLastError());
    attention_normalize_kernel<<<dim3(a.heads, a.tokens), kThreads, 0, stream>>>(a.scores, a.top_k, a.first_count, a.heads);
    CUDA_CHECK(cudaGetLastError());
    const dim3 mix_grid(blocks_for(a.value_dim), a.tokens);
    if (a.int8) {
        attention_mix_batch_kernel<signed char><<<mix_grid, kThreads, 0, stream>>>(
            a.scores, static_cast<const signed char*>(a.values), a.selected, a.top_k, a.first_count, a.heads, a.value_dim, a.out);
    } else if (a.half) {
        attention_mix_batch_kernel<__half><<<mix_grid, kThreads, 0, stream>>>(
            a.scores, static_cast<const __half*>(a.values), a.selected, a.top_k, a.first_count, a.heads, a.value_dim, a.out);
    } else {
        attention_mix_batch_kernel<float><<<mix_grid, kThreads, 0, stream>>>(
            a.scores, static_cast<const float*>(a.values), a.selected, a.top_k, a.first_count, a.heads, a.value_dim, a.out);
    }
    CUDA_CHECK(cudaGetLastError());
}

void index_scores(const float* query, const void* keys, bool half, const float* weights, int heads, int dim,
                  int rows, float scale, float* scores, cudaStream_t stream) {
    if (half) {
        index_scores_kernel<__half><<<blocks_for(rows), kThreads, 0, stream>>>(
            query, static_cast<const __half*>(keys), weights, heads, dim, rows, scale, scores);
    } else {
        index_scores_kernel<float><<<blocks_for(rows), kThreads, 0, stream>>>(
            query, static_cast<const float*>(keys), weights, heads, dim, rows, scale, scores);
    }
    CUDA_CHECK(cudaGetLastError());
}

void attention(const float* query, const void* keys, const void* values, bool half, const std::int32_t* selected,
               int heads, int key_dim, int value_dim, int count, float scale, float* scratch,
               float* out, cudaStream_t stream) {
    const dim3 grid(blocks_for(count), heads);
    if (half) {
        attention_scores_kernel<__half><<<grid, kThreads, 0, stream>>>(
            query, static_cast<const __half*>(keys), selected, key_dim, count, scale, scratch);
        CUDA_CHECK(cudaGetLastError());
        attention_mix_kernel<__half><<<heads, kThreads, 0, stream>>>(static_cast<const __half*>(values), selected,
                                                                   value_dim, count, scratch, out);
    } else {
        attention_scores_kernel<float><<<grid, kThreads, 0, stream>>>(
            query, static_cast<const float*>(keys), selected, key_dim, count, scale, scratch);
        CUDA_CHECK(cudaGetLastError());
        attention_mix_kernel<float><<<heads, kThreads, 0, stream>>>(static_cast<const float*>(values), selected,
                                                                  value_dim, count, scratch, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::models::mistral5::kernels

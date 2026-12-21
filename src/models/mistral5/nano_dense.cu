#include "models/mistral5/nano_dense.h"

#include "core/device.h"

#include <cuda_bf16.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace infernix::models::mistral5::kernels {
namespace {

// Four warps cover 64 output channels by 64 tokens. Both inputs have
// contiguous K. A token-major store avoids a separate transpose.
__global__ void dense_tc(const __nv_bfloat16* weights, int rows, int cols, const float* x,
                         float* out, int tokens) {
    using namespace nvcuda;
    __shared__ __align__(32) __nv_bfloat16 a[64][40], b[64][40];
    __shared__ __align__(32) float scratch[4][256];
    const int tid = threadIdx.x, warp = tid / 32;
    const int t0 = blockIdx.y * 64, r0 = blockIdx.x * 64;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> sums[2][2];
    for (auto& pair : sums) { for (auto& sum : pair) { wmma::fill_fragment(sum, 0.f); } }
    for (int k = 0; k < cols; k += 32) {
        const int row = tid / 32, col = tid % 32;
#pragma unroll
        for (int i = row; i < 64; i += 4) {
            a[i][col] = __float2bfloat16_rn(t0 + i < tokens ? x[(t0 + i) * cols + k + col] : 0.f);
            b[i][col] = r0 + i < rows ? weights[(r0 + i) * cols + k + col] : __float2bfloat16_rn(0.f);
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 32; h += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(fa[i], &a[warp / 2 * 32 + i * 16][h], 40);
                wmma::load_matrix_sync(fb[i], &b[warp % 2 * 32 + i * 16][h], 40);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int j = 0; j < 2; ++j) { wmma::mma_sync(sums[i][j], fa[i], fb[j], sums[i][j]); }
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(scratch[warp], sums[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            for (int n = tid % 32; n < 256; n += 32) {
                const int t = t0 + warp / 2 * 32 + i * 16 + n / 16;
                const int r = r0 + warp % 2 * 32 + j * 16 + n % 16;
                if (t < tokens && r < rows) { out[t * rows + r] = scratch[warp][n]; }
            }
            __syncwarp();
        }
    }
}

// One warp per row. Reuse each weight across a small tile of prefill tokens.
template<int Tile>
__global__ void dense_kernel(const __nv_bfloat16* weights, int rows, unsigned cols,
                             const float* x, float* out, unsigned tokens) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) { return; }
    const unsigned lane = threadIdx.x;
    const auto offset = static_cast<std::size_t>(row) * cols;
    for (unsigned first = blockIdx.y * Tile; first < tokens; first += gridDim.y * Tile) {
        float sums[Tile]{};
        for (unsigned col = lane; col < cols; col += 32) {
            const float w = __bfloat162float(weights[offset + col]);
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (first + t < tokens) {
                    const auto base = static_cast<std::size_t>(first + t) * cols;
                    sums[t] = fmaf(w, x[base + col], sums[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
            if (first + t < tokens) {
                float sum = sums[t];
                for (int delta = 16; delta; delta /= 2) {
                    sum += __shfl_down_sync(0xffffffffU, sum, delta);
                }
                if (lane == 0) { out[static_cast<std::size_t>(first + t) * rows + row] = sum; }
            }
        }
    }
}

// Keep each lane's original FP32 accumulator order. Independent loads
// across successive 32-column stripes hide latency on short MTP windows.
template<int T, int Stripes, int Warps>
__global__ void window_dense(const __nv_bfloat16* __restrict__ weights, int rows, int cols,
                             const float* __restrict__ x, float* out) {
    const int row = blockIdx.x * Warps + threadIdx.y;
    if (row >= rows) { return; }
    const int lane = threadIdx.x;
    const auto* w = weights + std::size_t(row) * cols;
    float sum[T]{};
    for (int base = 0; base < cols; base += 32 * Stripes) {
#pragma unroll
        for (int j = 0; j < Stripes; ++j) {
            const int c = base + j * 32 + lane;
            const float weight = __bfloat162float(w[c]);
#pragma unroll
            for (int t = 0; t < T; ++t) { sum[t] = fmaf(weight, x[t * cols + c], sum[t]); }
        }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
#pragma unroll
        for (int t = 0; t < T; ++t) { sum[t] += __shfl_down_sync(0xffffffffU, sum[t], d); }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (!lane) { out[t * rows + row] = sum[t]; }
    }
}

} // namespace

__global__ void pick_rows(const float* logits, int vocab, int* picks) {
    __shared__ float scores[512];
    __shared__ int ids[512];
    const int lane = threadIdx.x;
    const auto* row = logits + blockIdx.x * vocab;
    float best = -INFINITY;
    int id = vocab;
    for (int i = lane; i < vocab; i += blockDim.x) {
        if (row[i] > best || (row[i] == best && i < id)) { best = row[i]; id = i; }
    }
    scores[lane] = best;
    ids[lane] = id;
    for (int step = blockDim.x / 2; step; step /= 2) {
        __syncthreads();
        if (lane < step) {
            const int j = lane + step;
            if (scores[j] > scores[lane] || (scores[j] == scores[lane] && ids[j] < ids[lane])) {
                scores[lane] = scores[j];
                ids[lane] = ids[j];
            }
        }
    }
    if (!lane) { picks[blockIdx.x] = isnan(row[0]) ? 0 : ids[0]; }
}

void nano_pick(const float* logits, int vocab, int tokens, int* picks, cudaStream_t stream) {
    pick_rows<<<tokens, 512, 0, stream>>>(logits, vocab, picks);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void gather_rows(const unsigned short* weights, const int* ids, int cols, unsigned short* out) {
    const auto row = blockIdx.x;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        out[row * cols + i] = weights[ids[row] * cols + i];
    }
}

void nano_gather(const void* weights, const int* ids, int count, int cols, void* out, cudaStream_t stream) {
    gather_rows<<<count, 256, 0, stream>>>(static_cast<const unsigned short*>(weights), ids, cols,
                                          static_cast<unsigned short*>(out));
    CUDA_CHECK(cudaGetLastError());
}

void nano_dense(const void* bf16, int rows, int cols, const float* x, float* out,
                int tokens, cudaStream_t stream, bool tensor, int mode) {
    if (!bf16 || !x || !out || rows <= 0 || cols <= 0 || tokens <= 0) {
        throw std::invalid_argument("invalid Nano BF16 projection");
    }
    const auto* weights = static_cast<const __nv_bfloat16*>(bf16);
    const dim3 block(32, 4);
    const unsigned blocks = (rows - 1) / 4 + 1;
    if (mode && tokens > 1 && tokens <= 4 && cols % 256 == 0) {
        const auto dispatch = [&]<int N, int W>() {
            const auto launch = [&]<int T>() {
                window_dense<T, N, W><<<(rows - 1) / W + 1, dim3(32, W), 0, stream>>>(weights, rows, cols, x, out);
            };
            switch (tokens) {
            case 1: launch.operator()<1>(); break;
            case 2: launch.operator()<2>(); break;
            case 3: launch.operator()<3>(); break;
            case 4: launch.operator()<4>(); break;
            }
        };
        switch (mode) {
        case 1: dispatch.operator()<4, 4>(); break;
        case 2: dispatch.operator()<8, 4>(); break;
        case 3: dispatch.operator()<4, 8>(); break;
        case 4: dispatch.operator()<8, 2>(); break;
        default: throw std::invalid_argument("invalid dense mode");
        }
    } else if (tensor && tokens >= 16 && cols % 32 == 0) {
        dense_tc<<<dim3((rows + 63) / 64, (tokens + 63) / 64), 128, 0, stream>>>(weights, rows, cols, x, out, tokens);
    } else if (tokens == 1) {
        dense_kernel<1><<<blocks, block, 0, stream>>>(weights, rows, cols, x, out, tokens);
    } else {
        const dim3 grid(blocks, std::min(65535, (tokens - 1) / 4 + 1));
        dense_kernel<4><<<grid, block, 0, stream>>>(weights, rows, cols, x, out, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::models::mistral5::kernels

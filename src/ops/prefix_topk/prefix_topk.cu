// Radix selection adapted from NInfer deepseek_v41/kernels.cu, Apache-2.0.
#include "infernix/ops/prefix_topk.h"

#include "core/device.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace infernix::ops {
namespace {

constexpr int threads = 256;

void matrix(const Tensor& value, DType dtype, int width, int tokens) {
    const auto row_bytes = std::int64_t(width) * 4;
    if (value.data == nullptr || value.dtype != dtype || width <= 0 || tokens <= 0 ||
        value.ne[0] != width || value.ne[1] != tokens || value.ne[2] != 1 || value.ne[3] != 1 ||
        value.nb[0] != 4 || value.nb[1] < row_bytes || value.nb[1] % 4 != 0 ||
        value.nb[1] > (std::numeric_limits<std::int64_t>::max() - row_bytes) / tokens) {
        throw std::invalid_argument("prefix selection: malformed matrix");
    }
}

void inputs(const Tensor& scores, const Tensor& counts) {
    matrix(scores, DType::FP32, scores.ne[0], scores.ne[1]);
    if (counts.data == nullptr || counts.dtype != DType::I32 || counts.ne[0] != scores.ne[1] ||
        counts.ne[1] != 1 || counts.ne[2] != 1 || counts.ne[3] != 1 || !counts.is_contiguous()) {
        throw std::invalid_argument("prefix selection: malformed counts");
    }
}

__device__ unsigned order_key(float value) {
    const unsigned bits = value == 0.0f ? 0u : __float_as_uint(value);
    return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
}

__device__ bool selectable(float value) { return value != -INFINITY && !isnan(value); }

__device__ int block_scan(int value, int& total) {
    __shared__ int warp_totals[threads / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inclusive = value;
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int previous = __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= offset) { inclusive += previous; }
    }
    __syncthreads();
    if (lane == 31) { warp_totals[warp] = inclusive; }
    __syncthreads();
    int before = 0, all = 0;
    for (int index = 0; index < threads / 32; ++index) {
        const int count = warp_totals[index];
        if (index < warp) { before += count; }
        all += count;
    }
    total = all;
    return before + inclusive - value;
}

__device__ void radix_threshold(const float* values, int count, int keep, unsigned& threshold,
                                int& equal) {
    __shared__ int histogram[256];
    __shared__ unsigned selected_prefix;
    __shared__ int selected_remaining;
    int local_count = 0;
    for (std::int64_t index = threadIdx.x; index < count; index += threads) {
        local_count += selectable(values[index]);
    }
    int total = 0;
    block_scan(local_count, total);
    if (total <= keep) {
        threshold = 0;
        equal     = -1;
        return;
    }
    unsigned prefix = 0, mask = 0;
    int remaining = keep;
    for (int shift = 24; shift >= 0; shift -= 8) {
        histogram[threadIdx.x] = 0;
        __syncthreads();
        for (std::int64_t index = threadIdx.x; index < count; index += threads) {
            const float value = values[index];
            if (!selectable(value)) { continue; }
            const auto key = order_key(value);
            if ((key & mask) == prefix) { atomicAdd(&histogram[(key >> shift) & 255u], 1); }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int above = 0, digit = 255;
            for (; digit > 0; --digit) {
                if (above + histogram[digit] >= remaining) { break; }
                above += histogram[digit];
            }
            selected_prefix    = prefix | (unsigned(digit) << shift);
            selected_remaining = remaining - above;
        }
        __syncthreads();
        prefix    = selected_prefix;
        remaining = selected_remaining;
        mask |= 255u << shift;
        __syncthreads();
    }
    threshold = prefix;
    equal     = remaining;
}

__device__ bool chosen(float value, bool in_range, unsigned threshold, int equal, int& equal_seen) {
    const bool valid = in_range && selectable(value);
    if (equal < 0) { return valid; }
    const auto key   = valid ? order_key(value) : 0u;
    const bool same  = valid && key == threshold;
    int total        = 0;
    const int before = block_scan(same, total) + equal_seen;
    equal_seen += total;
    return valid && (key > threshold || (same && before < equal));
}

__global__ void __launch_bounds__(threads)
    topk_kernel(const float* scores, std::int64_t score_pitch, const std::int32_t* counts,
                int tokens, int keep, std::int64_t output_pitch, std::int32_t* out) {
    for (std::int64_t token = blockIdx.x; token < tokens; token += gridDim.x) {
        const int count    = counts[token];
        const auto* row    = scores + token * score_pitch;
        auto* output       = out + token * output_pitch;
        unsigned threshold = 0;
        int equal          = 0;
        radix_threshold(row, count, keep, threshold, equal);
        int equal_seen = 0, written = 0;
        for (std::int64_t base = 0; base < count; base += threads) {
            const auto index  = base + threadIdx.x;
            const float value = index < count ? row[index] : -INFINITY;
            const bool take   = chosen(value, index < count, threshold, equal, equal_seen);
            int total         = 0;
            const int at      = block_scan(take, total) + written;
            if (take) { output[at] = static_cast<std::int32_t>(index); }
            written += total;
        }
        for (std::int64_t index = written + std::int64_t(threadIdx.x); index < keep;
             index += threads) {
            output[index] = -1;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(threads)
    candidates_kernel(const float* scores, std::int64_t score_pitch, const std::int32_t* counts,
                      int tokens, int block_size, int keep, int words, std::int64_t mask_pitch,
                      std::uint32_t* mask, std::int64_t scratch_pitch, float* scratch) {
    for (std::int64_t token = blockIdx.x; token < tokens; token += gridDim.x) {
        const int count  = counts[token];
        const int blocks = static_cast<int>((std::int64_t(count) + block_size - 1) / block_size);
        const auto* row  = scores + token * score_pitch;
        auto* maxima     = scratch + token * scratch_pitch;
        auto* bits       = mask + token * mask_pitch;
        for (int word = threadIdx.x; word < words; word += threads) { bits[word] = 0; }
        for (std::int64_t block = threadIdx.x; block < blocks; block += threads) {
            float maximum  = -INFINITY;
            const auto end = min(std::int64_t(count), (block + 1) * block_size);
            for (auto index = block * block_size; index < end; ++index) {
                maximum = fmaxf(maximum, row[index]);
            }
            maxima[block] = block == blocks - 1 ? INFINITY : maximum;
        }
        __syncthreads();
        if (blocks > 0 && threadIdx.x == 0) {
            bits[(blocks - 1) / 32] |= 1u << ((blocks - 1) % 32);
        }
        __syncthreads();
        if (keep > 1 && blocks > 1) {
            unsigned threshold = 0;
            int equal          = 0;
            radix_threshold(maxima, blocks - 1, keep - 1, threshold, equal);
            int equal_seen = 0;
            for (std::int64_t base = 0; base < blocks - 1; base += threads) {
                const auto block  = base + threadIdx.x;
                const float value = block < blocks - 1 ? maxima[block] : -INFINITY;
                if (chosen(value, block < blocks - 1, threshold, equal, equal_seen)) {
                    atomicOr(bits + block / 32, 1u << (block % 32));
                }
            }
        }
        __syncthreads();
    }
}

}

void prefix_topk(const Tensor& scores, const Tensor& counts, Tensor& out, cudaStream_t stream) {
    inputs(scores, counts);
    matrix(out, DType::I32, out.ne[0], scores.ne[1]);
    topk_kernel<<<std::min(scores.ne[1], 65535), threads, 0, stream>>>(
        static_cast<const float*>(scores.data), scores.nb[1] / 4,
        static_cast<const std::int32_t*>(counts.data), scores.ne[1], out.ne[0], out.nb[1] / 4,
        static_cast<std::int32_t*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void prefix_block_candidates(const Tensor& scores, const Tensor& counts, std::int32_t block_size,
                             std::int32_t keep, Tensor& mask, Tensor& scratch,
                             cudaStream_t stream) {
    inputs(scores, counts);
    if (block_size <= 0 || keep <= 0) {
        throw std::invalid_argument("prefix candidates: block size and keep must be positive");
    }
    const int blocks = static_cast<int>((std::int64_t(scores.ne[0]) + block_size - 1) / block_size);
    const int words  = static_cast<int>((std::int64_t(blocks) + 31) / 32);
    matrix(mask, DType::I32, words, scores.ne[1]);
    matrix(scratch, DType::FP32, blocks, scores.ne[1]);
    candidates_kernel<<<std::min(scores.ne[1], 65535), threads, 0, stream>>>(
        static_cast<const float*>(scores.data), scores.nb[1] / 4,
        static_cast<const std::int32_t*>(counts.data), scores.ne[1], block_size, keep, words,
        mask.nb[1] / 4, static_cast<std::uint32_t*>(mask.data), scratch.nb[1] / 4,
        static_cast<float*>(scratch.data));
    CUDA_CHECK(cudaGetLastError());
}

}

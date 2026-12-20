#pragma once

// Included inside infernix::models::mistral5::kernels by kernels.cu.
namespace {

__global__ void __launch_bounds__(256) q8_vector_rows(const uint4* weight, int rows, int blocks,
                                                     const float4* x, float* out) {
    constexpr int tile = 8;
    __shared__ float partial[tile][9];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int block = threadIdx.x, first = blockIdx.x * tile;
    const bool active = block < blocks;
    float4 xr[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        xr[k] = active ? x[block * 8 + k] : make_float4(0, 0, 0, 0);
    }
    const int stride = (blocks / 8) * 17;
    const int offset = (block * 17) / 8;
    // 34-byte records and 16-byte alignment: three vectors cover bytes
    // [0,34) through [14,48). The last record ends at the row boundary.
#pragma unroll 2
    for (int r = 0; r < tile; ++r) {
        float sum = 0.0F;
        if (active && first + r < rows) {
            const uint4* p = weight + static_cast<long long>(first + r) * stride + offset;
            const uint4 a = p[0], b = p[1], c = p[2];
            const unsigned words[12] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w};
            unsigned aligned[9];
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                const unsigned lo = (lane & 2) ? words[i + 1] : words[i];
                const unsigned hi = (lane & 2) ? words[i + 3] : words[i + 2];
                aligned[i] = (lane & 4) ? hi : lo;
            }
            const unsigned scale_bits = aligned[0] >> ((lane & 1) * 16);
            const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(scale_bits)));
            float value = 0.0F;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const unsigned q = __funnelshift_rc(aligned[k], aligned[k + 1], 16 + (lane & 1) * 16);
                value += static_cast<float>(static_cast<signed char>(q & 255U)) * xr[k].x;
                value += static_cast<float>(static_cast<signed char>((q >> 8) & 255U)) * xr[k].y;
                value += static_cast<float>(static_cast<signed char>((q >> 16) & 255U)) * xr[k].z;
                value += static_cast<float>(static_cast<signed char>(q >> 24)) * xr[k].w;
            }
            sum = scale * value;
        }
        for (int d = 16; d > 0; d >>= 1) { sum += __shfl_down_sync(0xffffffffU, sum, d); }
        if (lane == 0) { partial[r][warp] = sum; }
    }
    __syncthreads();
    if (threadIdx.x < tile && first + static_cast<int>(threadIdx.x) < rows) {
        float sum = 0.0F;
        for (int w = 0; w < (blockDim.x >> 5); ++w) { sum += partial[threadIdx.x][w]; }
        out[first + threadIdx.x] = sum;
    }
}

} // namespace

void matvec_q8_0_candidate(const void* weight, int rows, int cols, const float* x, float* out, cudaStream_t stream) {
    if (cols % 256 || cols > 8192 || reinterpret_cast<std::uintptr_t>(weight) % 16 ||
        reinterpret_cast<std::uintptr_t>(x) % 16) {
        matvec_q8_0(weight, rows, cols, x, out, stream);
        return;
    }
    const int blocks = cols / 32;
    q8_vector_rows<<<(rows + 7) / 8, ((blocks + 31) / 32) * 32, 0, stream>>>(
        static_cast<const uint4*>(weight), rows, blocks, reinterpret_cast<const float4*>(x), out);
    CUDA_CHECK(cudaGetLastError());
}

#pragma once

#include "ops/common/mma.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

namespace infernix::ops::detail {

// One activation vector fills eight B columns with successive errors.
// Each pass represents a scaled residual using a fresh E4M3 scale per
// group of 16. The sum of the eight columns uses powers of 1/8.
// One CUDA lane owns two contiguous values. Eight lanes share one scale.
template<int Terms>
__device__ inline void pack_residual8(float2 v, unsigned char* dst, int cols, int pair) {
    const int pitch = cols * 9 / 16;
#pragma unroll
    for (int term = 0; term < Terms; ++term) {
        float peak = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
        for (int bit = 4; bit; bit >>= 1) {
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, bit, 8));
        }
        const unsigned char code = __nv_cvt_float_to_fp8(peak / 6.f, __NV_SATFINITE, __NV_E4M3);
        const float scale = decode_nvfp4_e4m3(code);
        const float inv = code ? 1.f / scale : 0.f;
        unsigned short bits;
        asm volatile("{ .reg .b8 a; cvt.rn.satfinite.e2m1x2.f32 a, %2, %1; mov.b16 %0, {a,0}; }"
                     : "=h"(bits) : "f"(v.x * inv), "f"(v.y * inv));
        dst[pair] = static_cast<unsigned char>(bits);
        if (!(pair & 7)) { dst[cols / 2 + pair / 8] = code; }
        const float2 q = decode_nvfp4_e2m1x2(static_cast<unsigned char>(bits));
        v.x = fmaf(-q.x, scale, v.x) * 8.f;
        v.y = fmaf(-q.y, scale, v.y) * 8.f;
        dst += pitch;
    }
}

// One warp computes sixteen rows of a row-major NVFP4 matrix. The local
// lane group holds two rows (r, r+8) and two consecutive residual terms.
// Both K and the row stride are multiples of 64 elements.
template<int Terms, int Splits = 1>
__device__ inline float2 residual8_mma(const unsigned* codes, const unsigned* scales, const unsigned char* x,
                                      int row_base, int cols) {
    const int lane = threadIdx.x & 31, group = lane / 4, l = lane % 4;
    const int row = row_base + group;
    const auto* b = x + (group % Terms) * (cols * 9 / 16);
    const auto* br = reinterpret_cast<const unsigned*>(b);
    const auto* bs = reinterpret_cast<const unsigned*>(b + cols / 2);
    const auto* ar = codes + row * (cols / 8);
    const auto* as = scales + (row + (l & 1) * 8) * (cols / 64);
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll 4
    for (int k = (threadIdx.x / 32) % Splits; k < cols / 64; k += Splits) {
        const int at = k * 8 + l;
        mma_nvfp4_e4m3(c0, c1, c2, c3, ar[at], ar[at + cols], ar[at + 4], ar[at + cols + 4],
                       br[at], br[at + 4], as[k] & 0x7f7f7f7fu, group < Terms ? bs[k] : 0u);
    }
    const float gain = __uint_as_float((127 - 6 * l) << 23);
    float lo = (c0 + 0.125f * c1) * gain, hi = (c2 + 0.125f * c3) * gain;
    lo += __shfl_down_sync(0xffffffff, lo, 2, 4);
    hi += __shfl_down_sync(0xffffffff, hi, 2, 4);
    lo += __shfl_down_sync(0xffffffff, lo, 1, 4);
    hi += __shfl_down_sync(0xffffffff, hi, 1, 4);
    return make_float2(lo, hi);
}

} // namespace infernix::ops::detail

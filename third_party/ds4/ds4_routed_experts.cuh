// SPDX-License-Identifier: MIT
//
// Routed-expert decode / short-batch kernels imported from antirez/ds4 ("DwarfStar"),
// commit 2c2efba, MIT License:
//   Copyright (c) 2026 The ds4.c authors
//   Copyright (c) 2023-2026 The ggml authors
//   Copyright (c) 2023 DeepSeek
// See third_party/ds4/LICENSE for the full notice and third_party/ds4/IMPORTS.md for the
// upstream paths and the list of changes.
//
// Modified for Infernix:
//  - vec_dot_*_q8_1, unpack_ksigns, get_int_b2/b4 and the Q8_1 quantizer are taken from
//    ds4 cuda/mmq/vecdotq.cuh and quantize.cu (verbatim llama.cpp ggml-cuda code vendored
//    by ds4), reduced to the formats of the DeepSeek V4.1 1214 GGUFs (IQ1_M, IQ2_XXS,
//    IQ2_XS, Q2_K, Q8_0) and built against Infernix's third_party/ggml-quants/ggml-common.h.
//  - The gate/up/SwiGLU and down+sum kernels follow ds4 cuda/mmq/ds4_mmq.cu
//    ds4_mmq_moe_gate_up_mid_q8_1_qwarp32_kernel and ds4_mmq_moe_down_sum6_q8_1_qwarp32_kernel
//    (half-warp per row, 64 rows per CTA, router weight folded into the activation, ordered
//    slot sum), but take one weight pointer per (token, slot) assignment instead of a stacked
//    [n_expert, rows, K] tensor (Infernix keeps experts in independent cache slots), accept any
//    top_k <= kMaxAssignments / tokens, read BF16 input, and quantize the SwiGLU output to Q8_1
//    inside the gate/up CTA (a CTA owns two whole 32-row Q8_1 blocks) instead of a separate
//    quantize launch.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

#ifndef GGML_COMMON_DECL_CUDA
#define GGML_COMMON_DECL_CUDA
#endif
#ifndef GGML_COMMON_IMPL_CUDA
#define GGML_COMMON_IMPL_CUDA
#endif
#include "ggml-common.h"

namespace infernix::third_party::ds4 {

constexpr int kMaxAssignments = 48;

enum class Format : int { IQ1_M, IQ2_XXS, IQ2_XS, Q2_K, Q8_0 };

struct Assignments {
    const void* gate[kMaxAssignments];
    const void* up[kMaxAssignments];
    const void* down[kMaxAssignments];
    float* out[kMaxAssignments]; // per-slot outputs (down_sum_q8_1<..., false>), else unused
};

// ---- ggml vecdotq.cuh (via ds4 cuda/mmq) --------------------------------------------------
static __device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*)x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}

static __device__ __forceinline__ int get_int_b4(const void* x, const int& i32) {
    return ((const int*)x)[i32];
}

static __device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    return s * 0x01010101;
}

// Host dispatch only. The option never enables DS4 or changes the stored format.
inline bool iq2_packed_signs_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("INFERNIX_DEEPSEEK_DS4_IQ2_PACKED_SIGNS");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

template <typename Fn> inline void dispatch_iq2_xxs(Fn& fn) {
    if (iq2_packed_signs_enabled()) {
        fn.template operator()<Format::IQ2_XXS, true>();
    } else {
        fn.template operator()<Format::IQ2_XXS, false>();
    }
}

template <bool PackedSigns>
static __device__ __forceinline__ int2 iq2_signed_grid(uint2 grid, unsigned field) {
    if constexpr (PackedSigns) {
        // Replicate the seven signs at offsets 0, 7, 14 and 21. Bits 0,8,16,24
        // select signs 0..3. Bits 4,12,20 select 4..6 and bit 28 holds parity.
        const unsigned seven = field & 127U;
        const unsigned spread = (seven * 0x00204081U) | (unsigned(__popc(seven)) << 28);
        const unsigned lo = spread & 0x01010101U;
        const unsigned hi = (spread >> 4) & 0x01010101U;
        // Each 0/1 byte expands to 0/255. The nonzero IQ2_XXS magnitudes
        // (8, 25, 43) prevent carries when adding one to complemented bytes.
        return make_int2(int((grid.x ^ (lo * 255U)) + lo),
                         int((grid.y ^ (hi * 255U)) + hi));
    } else {
        const uint32_t signs = unpack_ksigns(field);
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        return make_int2(__vsub4(grid.x ^ signs0, signs0), __vsub4(grid.y ^ signs1, signs1));
    }
}

template <bool PackedSigns>
static __device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(const void* __restrict__ vbq,
                                                            const block_q8_1* __restrict__ bq8_1,
                                                            const int& kbx, const int& iqs) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*)vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*)&q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*)iq2xxs_grid)[aux8[k0 / 2]];
        const int2 signed_grid = iq2_signed_grid<PackedSigns>(grid_pos, aux32 >> (7 * k0 / 2));
        const int grid0 = signed_grid.x;
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = __dp4a(grid0, u0, sumi);
        const int grid1 = signed_grid.y;
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = __dp4a(grid1, u1, sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

static __device__ __forceinline__ float vec_dot_iq2_xs_q8_1(const void* __restrict__ vbq,
                                                           const block_q8_1* __restrict__ bq8_1,
                                                           const int& kbx, const int& iqs) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*)vbq + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t* q2 = (const uint16_t*)&q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*)iq2xs_grid)[q2[l0 / 2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = __dp4a(grid_l, u0, sumi0);
            sumi0 = __dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = __dp4a(grid_l, u0, sumi1);
            sumi1 = __dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

static __device__ __forceinline__ float vec_dot_iq1_m_q8_1(const void* __restrict__ vbq,
                                                          const block_q8_1* __restrict__ bq8_1,
                                                          const int& kbx, const int& iqs) {
    const block_iq1_m* bq1 = (const block_iq1_m*)vbq + kbx;
    const int qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*)&qs_packed;
    int sumi[2] = {0};
    float sumf[2] = {0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | ((qhl & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi[l0 / 4] = __dp4a(grid0, u0, sumi[l0 / 4]);
        sumi[l0 / 4] = __dp4a(grid1, u1, sumi[l0 / 4]);
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        int sumy = 0;
        sumy = __dp4a(u0, 0x01010101, sumy);
        sumy = __dp4a(u1, 0x01010101, sumy);
        sumf[l0 / 4] += delta * sumy;
    }
    const uint16_t* sc = (const uint16_t*)bq1->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

static __device__ __forceinline__ float vec_dot_q2_K_q8_1(const void* __restrict__ vbq,
                                                         const block_q8_1* __restrict__ bq8_1,
                                                         const int& kbx, const int& iqs) {
    const block_q2_K* bq2_K = (const block_q2_K*)vbq + kbx;
    const int bq8_offset = QR2_K * (iqs / QI8_1);
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1 / 2);
    const uint8_t* scales = bq2_K->scales + scale_offset;
    const int v = get_int_b4(bq2_K->qs, iqs);
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
        const int u = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
        const float d8 = __low2float(bq8_1[bq8_offset + i].ds);
        const int sc = scales[2 * i];
        const int vi = (v >> (2 * i)) & 0x03030303;
        sumf_d += d8 * (__dp4a(vi, u, 0) * (sc & 0xF));
        int m = sc >> 4;
        m |= m << 8;
        m |= m << 16;
        sumf_m += d8 * __dp4a(m, u, 0);
    }
    const float2 dm2f = __half22float2(bq2_K->dm);
    return dm2f.x * sumf_d - dm2f.y * sumf_m;
}

static __device__ __forceinline__ float vec_dot_q8_0_q8_1(const void* __restrict__ vbq,
                                                         const block_q8_1* __restrict__ bq8_1,
                                                         const int& kbx, const int& iqs) {
    const block_q8_0* bq8_0 = (const block_q8_0*)vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        sumi = __dp4a(get_int_b2(bq8_0->qs, iqs + i), get_int_b4(bq8_1->qs, iqs + i), sumi);
    }
    return __half2float(bq8_0->d) * __low2float(bq8_1->ds) * (float)sumi;
}

template <Format F, bool PackedSigns = false> struct Traits;
template <bool PackedSigns> struct Traits<Format::IQ2_XXS, PackedSigns> {
    static constexpr int qk = QK_K, qi = QI2_XXS, vdr = 2;
    static __device__ __forceinline__ float dot(const void* w, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq2_xxs_q8_1<PackedSigns>(w, y, kbx, iqs);
    }
};
template <> struct Traits<Format::IQ2_XS> {
    static constexpr int qk = QK_K, qi = QI2_XS, vdr = 2;
    static __device__ __forceinline__ float dot(const void* w, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq2_xs_q8_1(w, y, kbx, iqs);
    }
};
template <> struct Traits<Format::IQ1_M> {
    static constexpr int qk = QK_K, qi = QI1_M, vdr = 1;
    static __device__ __forceinline__ float dot(const void* w, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq1_m_q8_1(w, y, kbx, iqs);
    }
};
template <> struct Traits<Format::Q2_K> {
    static constexpr int qk = QK_K, qi = QI2_K, vdr = 1;
    static __device__ __forceinline__ float dot(const void* w, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q2_K_q8_1(w, y, kbx, iqs);
    }
};
template <> struct Traits<Format::Q8_0> {
    static constexpr int qk = QK8_0, qi = QI8_0, vdr = 2;
    static __device__ __forceinline__ float dot(const void* w, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q8_0_q8_1(w, y, kbx, iqs);
    }
};

// ---- ggml quantize.cu quantize_q8_1 (BF16 input) -------------------------------------------
// One thread per value, 32 consecutive threads form one Q8_1 block. grid (ceil(K/256), tokens).
static __global__ void quantize_bf16_q8_1(const __nv_bfloat16* __restrict__ x,
                                          block_q8_1* __restrict__ y, int k) {
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i0 >= k) { return; }
    const int token = blockIdx.y;
    const float xi = __bfloat162float(x[(int64_t)token * k + i0]);
    float amax = fabsf(xi);
    float sum = xi;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, 32));
        sum += __shfl_xor_sync(0xffffffff, sum, offset, 32);
    }
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    block_q8_1* yb = y + (int64_t)token * (k / QK8_1) + i0 / QK8_1;
    yb->qs[i0 % QK8_1] = q;
    if (i0 % QK8_1 == 0) { yb->ds = make_half2(d, sum); }
}

static __device__ __forceinline__ float half_warp_sum(float v) {
    const uint32_t mask = 0xffffu << (threadIdx.x & 16u);
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) { v += __shfl_down_sync(mask, v, offset, 16); }
    return v;
}

// ---- gate + up + clamped SwiGLU (* router weight) -> Q8_1 mid --------------------------------
// ds4_mmq_moe_gate_up_mid_q8_1_qwarp32_kernel with per-assignment pointers and an in-CTA Q8_1
// epilogue. 256 threads: 16 half-warps x 4 rows = 64 rows per CTA. grid (width / 64, assignments).
template <Format F, bool PackedSigns = false>
static __global__ void __launch_bounds__(256)
    gate_up_mid_q8_1(const Assignments a, const block_q8_1* __restrict__ xq,
                     const float* __restrict__ weights, block_q8_1* __restrict__ midq,
                     float* __restrict__ mid_f32, int hidden, int width, int top_k, float clamp) {
    using T = Traits<F, PackedSigns>;
    constexpr int lanes_per_k = T::qi / T::vdr;
    constexpr int blocks_per_iter = T::vdr * 16 / T::qi;
    const int lane = threadIdx.x & 15, row_lane = threadIdx.x >> 4;
    const int assignment = blockIdx.y, token = assignment / top_k;
    const void* wg = a.gate[assignment];
    const void* wu = a.up[assignment];
    const block_q8_1* x = xq + (int64_t)token * (hidden / QK8_1);
    const int blocks_per_row = hidden / T::qk;
    const int kbx0 = lane / lanes_per_k;
    const int kqs = T::vdr * (lane % lanes_per_k);
    const float w = weights ? weights[assignment] : 1.0f;
    __shared__ float mid_s[64];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int local = row_lane + rr * 16;
        const int row = blockIdx.x * 64 + local;
        const int base = row * blocks_per_row;
        float gate = 0.0f, up = 0.0f;
        for (int b = kbx0; b < blocks_per_row; b += blocks_per_iter) {
            const block_q8_1* xb = x + b * (T::qk / QK8_1);
            gate += T::dot(wg, xb, base + b, kqs);
            up += T::dot(wu, xb, base + b, kqs);
        }
        gate = half_warp_sum(gate);
        up = half_warp_sum(up);
        if (lane == 0) {
            if (!isfinite(gate)) { gate = 0.0f; }
            if (!isfinite(up)) { up = 0.0f; }
            if (clamp > 1.0e-6f) {
                if (gate > clamp) { gate = clamp; }
                if (up > clamp) { up = clamp; }
                if (up < -clamp) { up = -clamp; }
            }
            mid_s[local] = (gate / (1.0f + expf(-gate))) * up * w;
        }
    }
    __syncthreads();
    if (threadIdx.x < 64) {
        const float xi = mid_s[threadIdx.x];
        if (mid_f32) { mid_f32[(int64_t)assignment * width + blockIdx.x * 64 + threadIdx.x] = xi; }
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, 32));
            sum += __shfl_xor_sync(0xffffffff, sum, offset, 32);
        }
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        block_q8_1* yb = midq + (int64_t)assignment * (width / QK8_1) + blockIdx.x * 2 + threadIdx.x / 32;
        yb->qs[threadIdx.x % 32] = q;
        if (threadIdx.x % 32 == 0) { yb->ds = make_half2(d, sum); }
    }
}

// ---- down projection + ordered slot sum ------------------------------------------------------
// ds4_mmq_moe_down_sum6_q8_1_qwarp32_kernel with per-assignment pointers and runtime top_k.
// SUM = false (Infernix): each slot's result goes to its own a.out[assignment] column.
// 128 threads: 8 half-warps x ROWS rows. grid (ceil(hidden / (8 * ROWS)), tokens).
template <Format F, int ROWS, bool SUM = true, bool PackedSigns = false>
static __global__ void __launch_bounds__(128)
    down_sum_q8_1(const Assignments a, const block_q8_1* __restrict__ midq, float* __restrict__ out,
                  int hidden, int width, int top_k) {
    using T = Traits<F, PackedSigns>;
    constexpr int lanes_per_k = T::qi / T::vdr;
    constexpr int blocks_per_iter = T::vdr * 16 / T::qi;
    const int lane = threadIdx.x & 15, row_lane = threadIdx.x >> 4;
    const int token = blockIdx.y;
    const int blocks_per_row = width / T::qk;
    const int kbx0 = lane / lanes_per_k;
    const int kqs = T::vdr * (lane % lanes_per_k);
#pragma unroll
    for (int rr = 0; rr < ROWS; ++rr) {
        const int row = blockIdx.x * (8 * ROWS) + row_lane + rr * 8;
        if (row >= hidden) { continue; }
        float total = 0.0f;
        for (int slot = 0; slot < top_k; ++slot) {
            const int assignment = token * top_k + slot;
            const void* wd = a.down[assignment];
            const block_q8_1* xq = midq + (int64_t)assignment * (width / QK8_1);
            const int base = row * blocks_per_row;
            float acc = 0.0f;
            for (int b = kbx0; b < blocks_per_row; b += blocks_per_iter) {
                acc += T::dot(wd, xq + b * (T::qk / QK8_1), base + b, kqs);
            }
            acc = half_warp_sum(acc);
            if (lane == 0) {
                if (!isfinite(acc)) { acc = 0.0f; }
                if constexpr (SUM) {
                    total += acc;
                } else {
                    a.out[assignment][row] = acc; // Infernix: one column per slot, no sum
                }
            }
        }
        if (SUM && lane == 0) { out[(int64_t)token * hidden + row] = total; }
    }
}

} // namespace infernix::third_party::ds4

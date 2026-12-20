// SPDX-License-Identifier: MIT
//
// Expert-major (prefill) variants of the routed-expert kernels imported from antirez/ds4
// ("DwarfStar"), commit 2c2efba, MIT License:
//   Copyright (c) 2026 The ds4.c authors
//   Copyright (c) 2023-2026 The ggml authors
//   Copyright (c) 2023 DeepSeek
// See third_party/ds4/LICENSE for the full notice and third_party/ds4/IMPORTS.md for the
// upstream paths and the list of changes.
//
// Modified for Infernix (on top of ds4_routed_experts.cuh):
//  - One CTA computes up to NC tokens ("rows") of the SAME expert: every weight block is decoded
//    once and dotted with the Q8_1 activations of all NC rows (the ggml mmvq multi-column idea,
//    applied to ds4's gate_up_mid / down kernels). For IQ2_XXS, IQ2_XS and IQ1_M the decode is
//    hoisted out of the per-row loop; the integer dot products and every float operation of a row
//    are the ones of vec_dot_*_q8_1, in the same order, so each row's result equals the
//    single-assignment kernel (ds4_routed_experts with top_k = 1, no router weight).
//  - Work is a list of tiles (expert, first row, rows <= NC) over a lane's rows; each row names
//    its input column (Q8_1 of all columns quantized once) and writes its own output row
//    out[row * hidden] (no slot sum: the caller combines in route order).
#pragma once

#include "ds4/ds4_routed_experts.cuh"

namespace infernix::third_party::ds4 {

struct GroupedArgs {
    const int* tile_expert; // [tiles] index into gate/up/down
    const int* tile_row;    // [tiles] first row of the tile
    const int* tile_rows;   // [tiles] rows of the tile (1..NC)
    const int* row_column;  // [rows] input column of each row
    const void* const* gate; // [experts] device pointers (GgufBlocks)
    const void* const* up;
    const void* const* down;
    int tile_begin;          // first tile of this launch
};

// ---- multi-row dot products: out[j] += vec_dot_*_q8_1(w, y[j], kbx, iqs) for j < n ---------
// Accumulating in the same expression as the product keeps ds4's `acc += dot()` contraction.
template <Format F, int NC> struct Multi {
    static __device__ __forceinline__ void dot(const void* w, const block_q8_1* const (&y)[NC],
                                               int n, int kbx, int iqs, float (&out)[NC]) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < n) { out[j] += Traits<F>::dot(w, y[j], kbx, iqs); }
        }
    }
};

template <int NC> struct Multi<Format::IQ2_XXS, NC> {
    static __device__ __forceinline__ void dot(const void* vbq, const block_q8_1* const (&y)[NC],
                                               int n, int kbx, int iqs, float (&out)[NC]) {
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*)vbq + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t* aux8 = (const uint8_t*)&q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
        int sumi[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) { sumi[j] = 0; }
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = ((const uint2*)iq2xxs_grid)[aux8[k0 / 2]];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < n) {
                    const int u0 = get_int_b4(y[j][iqs / 2].qs, k0 + 0);
                    sumi[j] = __dp4a(grid0, u0, sumi[j]);
                    const int u1 = get_int_b4(y[j][iqs / 2].qs, k0 + 1);
                    sumi[j] = __dp4a(grid1, u1, sumi[j]);
                }
            }
        }
        const int ls = aux32 >> 27 | 1;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < n) {
                const int s = sumi[j] * ls / 8;
                const float d = __half2float(bq2->d) * __low2float(y[j][iqs / 2].ds);
                out[j] += d * s;
            }
        }
    }
};

template <int NC> struct Multi<Format::IQ2_XS, NC> {
    static __device__ __forceinline__ void dot(const void* vbq, const block_q8_1* const (&y)[NC],
                                               int n, int kbx, int iqs, float (&out)[NC]) {
        const block_iq2_xs* bq2 = (const block_iq2_xs*)vbq + kbx;
        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
        const uint16_t* q2 = (const uint16_t*)&q2_packed;
        const int ls0 = bq2->scales[iqs / 2] & 0x0F;
        const int ls1 = bq2->scales[iqs / 2] >> 4;
        int sumi0[NC], sumi1[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) { sumi0[j] = sumi1[j] = 0; }
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = ((const uint2*)iq2xs_grid)[q2[l0 / 2] & 0x1FF];
            const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < n) {
                    const int u0 = get_int_b4(y[j][iqs / 2].qs, l0 + 0);
                    const int u1 = get_int_b4(y[j][iqs / 2].qs, l0 + 1);
                    if (l0 < 4) {
                        sumi0[j] = __dp4a(grid_l, u0, sumi0[j]);
                        sumi0[j] = __dp4a(grid_h, u1, sumi0[j]);
                    } else {
                        sumi1[j] = __dp4a(grid_l, u0, sumi1[j]);
                        sumi1[j] = __dp4a(grid_h, u1, sumi1[j]);
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < n) {
                const int sumi = (sumi0[j] * ls0 + sumi1[j] * ls1 + (sumi0[j] + sumi1[j]) / 2) / 4;
                const float d = __half2float(bq2->d) * __low2float(y[j][iqs / 2].ds);
                out[j] += d * sumi;
            }
        }
    }
};

template <int NC> struct Multi<Format::IQ1_M, NC> {
    static __device__ __forceinline__ void dot(const void* vbq, const block_q8_1* const (&y)[NC],
                                               int n, int kbx, int iqs, float (&out)[NC]) {
        const block_iq1_m* bq1 = (const block_iq1_m*)vbq + kbx;
        const int qs_packed = get_int_b4(bq1->qs, iqs);
        const uint8_t* qs = (const uint8_t*)&qs_packed;
        int sumi[NC][2];
        float sumf[NC][2];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            sumi[j][0] = sumi[j][1] = 0;
            sumf[j][0] = sumf[j][1] = 0.0f;
        }
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
            const int grid = iq1s_grid_gpu[qs[l0 / 2] | ((qhl & 0x07) << 8)];
            const int grid0 = (grid >> 0) & 0x0F0F0F0F;
            const int grid1 = (grid >> 4) & 0x0F0F0F0F;
            const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < n) {
                    const int u0 = get_int_b4(y[j][iqs].qs, l0 + 0);
                    const int u1 = get_int_b4(y[j][iqs].qs, l0 + 1);
                    sumi[j][l0 / 4] = __dp4a(grid0, u0, sumi[j][l0 / 4]);
                    sumi[j][l0 / 4] = __dp4a(grid1, u1, sumi[j][l0 / 4]);
                    int sumy = 0;
                    sumy = __dp4a(u0, 0x01010101, sumy);
                    sumy = __dp4a(u1, 0x01010101, sumy);
                    sumf[j][l0 / 4] += delta * sumy;
                }
            }
        }
        const uint16_t* sc = (const uint16_t*)bq1->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
        const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < n) {
                const float d = __half2float(scale.f16) * __low2float(y[j][iqs].ds);
                out[j] += d * ((sumi[j][0] + sumf[j][0]) * sc0 + (sumi[j][1] + sumf[j][1]) * sc1);
            }
        }
    }
};

// ---- gate + up + clamped SwiGLU -> Q8_1 mid, NC rows of one expert per CTA -----------------
// gate_up_mid_q8_1 (router weight 1) with the row loop inside. 256 threads: 16 half-warps x 4
// rows = 64 weight rows per CTA. grid (width / 64, tiles of this launch).
// FullDot only changes the inner dot length. Both input arrays alias row zero of
// the tile for missing rows. Reductions, quantization and stores still use n.
template <Format F, int NC, bool FullDot = false>
static __global__ void __launch_bounds__(256)
    gate_up_grouped(const GroupedArgs a, const block_q8_1* __restrict__ xq,
                    block_q8_1* __restrict__ midq, int hidden, int width, float clamp) {
    using T = Traits<F>;
    constexpr int lanes_per_k = T::qi / T::vdr;
    constexpr int blocks_per_iter = T::vdr * 16 / T::qi;
    const int lane = threadIdx.x & 15, row_lane = threadIdx.x >> 4;
    const int tile = a.tile_begin + blockIdx.y;
    const int expert = a.tile_expert[tile], first = a.tile_row[tile], n = a.tile_rows[tile];
    const void* wg = a.gate[expert];
    const void* wu = a.up[expert];
    const block_q8_1* x[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        x[j] = xq + (int64_t)a.row_column[first + (j < n ? j : 0)] * (hidden / QK8_1);
    }
    const int blocks_per_row = hidden / T::qk;
    const int kbx0 = lane / lanes_per_k;
    const int kqs = T::vdr * (lane % lanes_per_k);
    __shared__ float mid_s[NC][64];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int local = row_lane + rr * 16;
        const int row = blockIdx.x * 64 + local;
        const int base = row * blocks_per_row;
        float gate[NC], up[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) { gate[j] = up[j] = 0.0f; }
        for (int b = kbx0; b < blocks_per_row; b += blocks_per_iter) {
            const block_q8_1* xb[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) { xb[j] = x[j] + b * (T::qk / QK8_1); }
            Multi<F, NC>::dot(wg, xb, FullDot ? NC : n, base + b, kqs, gate);
            Multi<F, NC>::dot(wu, xb, FullDot ? NC : n, base + b, kqs, up);
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < n) {
                float gj = half_warp_sum(gate[j]);
                float uj = half_warp_sum(up[j]);
                if (lane == 0) {
                    if (!isfinite(gj)) { gj = 0.0f; }
                    if (!isfinite(uj)) { uj = 0.0f; }
                    if (clamp > 1.0e-6f) {
                        if (gj > clamp) { gj = clamp; }
                        if (uj > clamp) { uj = clamp; }
                        if (uj < -clamp) { uj = -clamp; }
                    }
                    mid_s[j][local] = (gj / (1.0f + expf(-gj))) * uj;
                }
            }
        }
    }
    __syncthreads();
    // Four groups of 64 threads (two whole warps each) quantize one row's 64 values at a time.
    for (int j = threadIdx.x / 64; j < n; j += 4) {
        const int t = threadIdx.x & 63;
        const float xi = mid_s[j][t];
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, 32));
            sum += __shfl_xor_sync(0xffffffff, sum, offset, 32);
        }
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        block_q8_1* yb = midq + (int64_t)(first + j) * (width / QK8_1) + blockIdx.x * 2 + t / 32;
        yb->qs[t % 32] = q;
        if (t % 32 == 0) { yb->ds = make_half2(d, sum); }
    }
}

// ---- down projection, NC rows of one expert per CTA ----------------------------------------
// down_sum_q8_1 with top_k = 1 (out = 0 + acc, as its ordered sum over one slot).
// 128 threads: 8 half-warps x ROWS output rows. grid (ceil(hidden / (8 * ROWS)), tiles).
template <Format F, int ROWS, int NC, bool FullDot = false>
static __global__ void __launch_bounds__(128)
    down_grouped(const GroupedArgs a, const block_q8_1* __restrict__ midq, float* __restrict__ out,
                 int hidden, int width) {
    using T = Traits<F>;
    constexpr int lanes_per_k = T::qi / T::vdr;
    constexpr int blocks_per_iter = T::vdr * 16 / T::qi;
    const int lane = threadIdx.x & 15, row_lane = threadIdx.x >> 4;
    const int tile = a.tile_begin + blockIdx.y;
    const int expert = a.tile_expert[tile], first = a.tile_row[tile], n = a.tile_rows[tile];
    const void* wd = a.down[expert];
    const block_q8_1* m[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        m[j] = midq + (int64_t)(first + (j < n ? j : 0)) * (width / QK8_1);
    }
    const int blocks_per_row = width / T::qk;
    const int kbx0 = lane / lanes_per_k;
    const int kqs = T::vdr * (lane % lanes_per_k);
#pragma unroll
    for (int rr = 0; rr < ROWS; ++rr) {
        const int row = blockIdx.x * (8 * ROWS) + row_lane + rr * 8;
        if (row >= hidden) { continue; }
        const int base = row * blocks_per_row;
        float acc[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) { acc[j] = 0.0f; }
        for (int b = kbx0; b < blocks_per_row; b += blocks_per_iter) {
            const block_q8_1* xb[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) { xb[j] = m[j] + b * (T::qk / QK8_1); }
            Multi<F, NC>::dot(wd, xb, FullDot ? NC : n, base + b, kqs, acc);
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < n) {
                float s = half_warp_sum(acc[j]);
                if (lane == 0) {
                    if (!isfinite(s)) { s = 0.0f; }
                    float total = 0.0f;
                    total += s;
                    out[(int64_t)(first + j) * hidden + row] = total;
                }
            }
        }
    }
}

} // namespace infernix::third_party::ds4

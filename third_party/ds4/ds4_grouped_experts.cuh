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
//  - The optional Infernix INT8 MMA implementation below keeps these same
//    packed inputs, scale boundaries and reduction order on eight-token tiles.
//  - Work is a list of tiles (expert, first row, rows <= NC) over a lane's rows; each row names
//    its input column (Q8_1 of all columns quantized once) and writes its own output row
//    out[row * hidden] (no slot sum: the caller combines in route order).
#pragma once

#include "ops/common/mma.cuh"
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
template <Format F, int NC, bool PackedSigns = false> struct Multi {
    static __device__ __forceinline__ void dot(const void* w, const block_q8_1* const (&y)[NC],
                                               int n, int kbx, int iqs, float (&out)[NC]) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < n) { out[j] += Traits<F>::dot(w, y[j], kbx, iqs); }
        }
    }
};

template <int NC, bool PackedSigns> struct Multi<Format::IQ2_XXS, NC, PackedSigns> {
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
            const int2 signed_grid = iq2_signed_grid<PackedSigns>(grid_pos, aux32 >> (7 * k0 / 2));
            const int grid0 = signed_grid.x, grid1 = signed_grid.y;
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
template <Format F, int NC, bool FullDot = false, bool PackedSigns = false>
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
            Multi<F, NC, PackedSigns>::dot(wg, xb, FullDot ? NC : n, base + b, kqs, gate);
            Multi<F, NC, PackedSigns>::dot(wu, xb, FullDot ? NC : n, base + b, kqs, up);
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
template <Format F, int ROWS, int NC, bool FullDot = false, bool PackedSigns = false>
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
            Multi<F, NC, PackedSigns>::dot(wd, xb, FullDot ? NC : n, base + b, kqs, acc);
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

// ---- Infernix INT8 Tensor Core prefill, eight tokens by 32 output channels ----------------
inline bool imma_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("INFERNIX_DEEPSEEK_EM_IMMA");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

// An MMA covers one group of 32 K values, never a scale boundary. The split
// formats need separate integer dots for the low and high 16 values.
static __device__ __forceinline__ void mma_s8_k16(int (&c)[4], unsigned a0, unsigned a1,
                                                  unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
}

struct ImmaWeight {
    unsigned lo, hi;
    float d;
    int sc0, sc1;
};

template <Format F, bool PackedSigns>
static __device__ __forceinline__ ImmaWeight imma_weight(const void* weights, int block,
                                                          int group, int quad) {
    // Lanes 0..3 within a quad decode octets 0,2,1,3. One exchange between
    // adjacent lanes converts these octets to MMA words (0,4),(1,5),(2,6),(3,7).
    const int oct = (quad >> 1) + 2 * (quad & 1);
    ImmaWeight a{};
    unsigned x, y;
    if constexpr (F == Format::IQ1_M) {
        const auto& w = static_cast<const block_iq1_m*>(weights)[block];
        const unsigned h = w.qh[2 * group + oct / 2] >> (4 * (oct & 1));
        const unsigned grid = iq1s_grid_gpu[w.qs[group * 4 + oct] | ((h & 7U) << 8)];
        // Eight times the logical grid value, exactly representable in s8.
        // Add a 128 bias before flipping the sign bit to avoid byte borrows.
        static_assert(IQ1M_DELTA == 0.125F);
        const unsigned bias = (h & 8U) ? 0x77777777U : 0x79797979U;
        x = (((grid & 0x0F0F0F0FU) << 3) + bias) ^ 0x80808080U;
        y = ((((grid >> 4) & 0x0F0F0F0FU) << 3) + bias) ^ 0x80808080U;
        const auto* sc = reinterpret_cast<const uint16_t*>(w.scales);
        const unsigned bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) |
                              ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000);
        a.d = __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
        const int scales = sc[group / 2] >> (6 * (group % 2));
        a.sc0 = 2 * (scales & 7) + 1;
        a.sc1 = 2 * ((scales >> 3) & 7) + 1;
    } else {
        static_assert(F == Format::IQ2_XXS || F == Format::IQ2_XS);
        uint64_t grid;
        unsigned signs;
        if constexpr (F == Format::IQ2_XXS) {
            const auto& w = static_cast<const block_iq2_xxs*>(weights)[block];
            const unsigned meta = get_int_b2(w.qs, 2 * group + 1);
            grid = iq2xxs_grid[reinterpret_cast<const uint8_t*>(w.qs)[8 * group + oct]];
            signs = meta >> (7 * oct);
            a.sc0 = (meta >> 27) | 1;
            a.d = __half2float(w.d);
        } else {
            const auto& w = static_cast<const block_iq2_xs*>(weights)[block];
            const unsigned code = w.qs[group * 4 + oct];
            grid = iq2xs_grid[code & 511U];
            signs = code >> 9;
            a.sc0 = w.scales[group] & 15;
            a.sc1 = w.scales[group] >> 4;
            a.d = __half2float(w.d);
        }
        const int2 bytes = iq2_signed_grid<PackedSigns>(make_uint2(unsigned(grid), unsigned(grid >> 32)),
                                                        signs);
        x = unsigned(bytes.x);
        y = unsigned(bytes.y);
    }
    const unsigned peer = __shfl_xor_sync(0xffffffff, (quad & 1) ? x : y, 1);
    a.lo = (quad & 1) ? peer : x;
    a.hi = (quad & 1) ? y : peer;
    return a;
}

template <Format F>
static __device__ __forceinline__ float imma_scaled_dot(const ImmaWeight& a, int lo, int hi) {
    if constexpr (F == Format::IQ2_XXS) {
        return float(lo * a.sc0 / 8);
    } else if constexpr (F == Format::IQ2_XS) {
        return float((lo * a.sc0 + hi * a.sc1 + (lo + hi) / 2) / 4);
    } else {
        // The original IQ1_M intermediate sums are exact multiples of 1/8.
        // Even 32 * 128 * 9 * 15 fits in the FP32 significand before rescaling.
        return float(lo * a.sc0 + hi * a.sc1) * 0.125F;
    }
}

template <Format F, bool PackedSigns>
static __device__ __forceinline__ void imma_accumulate(const void* w, int base, int stride,
                                                       int group, int quad, unsigned b0,
                                                       unsigned b1, float d0, float d1,
                                                       float (&acc)[4]) {
    const auto a0 = imma_weight<F, PackedSigns>(w, base, group, quad);
    const auto a1 = imma_weight<F, PackedSigns>(w, base + 8 * stride, group, quad);
    int lo[4]{}, hi[4]{};
    if constexpr (F == Format::IQ2_XXS) {
        ::infernix::ops::mma_s8(lo[0], lo[1], lo[2], lo[3], a0.lo, a1.lo, a0.hi, a1.hi, b0, b1);
    } else {
        mma_s8_k16(lo, a0.lo, a1.lo, b0);
        mma_s8_k16(hi, a0.hi, a1.hi, b1);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto& a = i < 2 ? a0 : a1;
        const float d = a.d * ((i & 1) ? d1 : d0);
        acc[i] += d * imma_scaled_dot<F>(a, lo[i], hi[i]);
    }
}

// Permit conflict-free stores by MMA fragment and reads by contiguous channel.
static __device__ __forceinline__ int imma_column(int token, int channel) {
    return channel ^ ((token >> 1) * 8);
}

template <Format F, bool GateUp, bool PackedSigns = false>
static __global__ void __launch_bounds__(256)
    imma_grouped(GroupedArgs a, const block_q8_1* __restrict__ input,
                 block_q8_1* __restrict__ mid, float* __restrict__ out,
                 int k, int channels, float clamp) {
    constexpr int projections = GateUp ? 2 : 1;
    static_assert(Traits<F>::qi / Traits<F>::vdr == 8);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int tile = a.tile_begin + blockIdx.y;
    const int expert = a.tile_expert[tile], first = a.tile_row[tile], n = a.tile_rows[tile];
    const int row = first + (g < n ? g : 0);
    const int input_row = GateUp ? a.row_column[row] : row;
    const auto* x = input + int64_t(input_row) * (k / 32);
    const void* weights[projections];
    if constexpr (GateUp) {
        weights[0] = a.gate[expert];
        weights[1] = a.up[expert];
    } else {
        weights[0] = a.down[expert];
    }
    const int blocks = k / 256, start = blockIdx.x * 32;
    // Warp p computes DS4 half-warp lanes p and p+8 separately. Both own
    // group p and walk alternating 256-element blocks in increasing order.
    float acc[2][projections][2][4]{};
#pragma unroll
    for (int parity = 0; parity < 2; ++parity) {
#pragma unroll 1
        for (int b = parity; b < blocks; b += 2) {
            const auto& q = x[b * 8 + warp];
            const unsigned b0 = get_int_b4(q.qs, t), b1 = get_int_b4(q.qs, t + 4);
            // B is loaded by token g. The C fragment owns tokens 2t and 2t+1.
            const float dx = __low2float(q.ds);
            const float d0 = __shfl_sync(0xffffffff, dx, 8 * t);
            const float d1 = __shfl_sync(0xffffffff, dx, 8 * t + 4);
#pragma unroll
            for (int p = 0; p < projections; ++p) {
#pragma unroll
                for (int half_tile = 0; half_tile < 2; ++half_tile) {
                    const int base = (start + 16 * half_tile + g) * blocks + b;
                    imma_accumulate<F, PackedSigns>(weights[p], base, blocks, warp, t,
                                                    b0, b1, d0, d1, acc[parity][p][half_tile]);
                }
            }
        }
    }

    __shared__ float partial[projections][8][8][32];
#pragma unroll
    for (int p = 0; p < projections; ++p) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int token = 2 * t + (i & 1), channel = 16 * h + g + 8 * (i >> 1);
                partial[p][warp][token][imma_column(token, channel)] =
                    __fadd_rn(acc[0][p][h][i], acc[1][p][h][i]); // offset 8
            }
        }
    }
    __syncthreads();
    // Warp now owns one whole Q8_1 output group for a single valid token.
    if (warp >= n) { return; }
    float result[projections];
    const int col = imma_column(warp, lane);
#pragma unroll
    for (int p = 0; p < projections; ++p) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = __fadd_rn(partial[p][i][warp][col], partial[p][i + 4][warp][col]);
        }
        const float s = __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]));
        result[p] = isfinite(s) ? s : 0.0F;
    }
    const int64_t output_row = int64_t(first) + warp;
    if constexpr (GateUp) {
        float gj = result[0], uj = result[1];
        if (clamp > 1.0e-6F) {
            if (gj > clamp) { gj = clamp; }
            if (uj > clamp) { uj = clamp; }
            if (uj < -clamp) { uj = -clamp; }
        }
        const float xi = (gj / (1.0F + expf(-gj))) * uj;
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
            sum += __shfl_xor_sync(0xffffffff, sum, offset);
        }
        const float d = amax / 127.0F;
        auto& dst = mid[output_row * (channels / 32) + blockIdx.x];
        dst.qs[lane] = amax == 0.0F ? 0 : roundf(xi / d);
        if (!lane) { dst.ds = make_half2(d, sum); }
    } else {
        out[output_row * channels + start + lane] = __fadd_rn(0.0F, result[0]);
    }
}

} // namespace infernix::third_party::ds4

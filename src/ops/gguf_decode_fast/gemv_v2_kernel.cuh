#pragma once
// Bandwidth-oriented exact T=1 GEMV for original GGUF blocks (WP4, "GEMV v2").
//
// Bitwise contract: every output row equals the canonical GGUF linear_dispatch
// (src/ops/linear/gguf/gguf_dispatch.cu linear_kernel + blocks_cuda.cuh decode) and the
// gguf_decode_fast projection_kernel at T=1:
//   * the same decoded FP32 weight value for every element,
//   * 64 virtual lanes per row; lane v accumulates the products of columns v, v+64, v+128,
//     v+192 of every 256-value block (column v < 32 of every 32-value block for Q8_0), blocks
//     in order, as acc = RN(acc + RN(w * x)) with a separate multiply and add (FMUL, FADD),
//   * the canonical reduction: shfl_down 16, 8, 4, 2, 1 inside lanes 0..31 and inside lanes
//     32..63, then half0 + half1.
// Thread mapping: a row is owned by a row group of kTpr threads; thread q owns the eight
// consecutive virtual lanes 8q..8q+7, i.e. octets q, q+8, q+16, q+24 of every 256-block (the
// block drivers can serve several rows per thread; the kernel uses one). The shuffle tree is
// reproduced exactly: offset 16 = thread q+2, offset 8 = thread q+1, offsets 4, 2, 1 inside
// the thread's registers, then thread 0 + thread 4. A row's result therefore does not depend
// on the grid, the CTA, the SM count or the segment layout of a launch.
//
// Decoded weights. Two exact variants (template flag Fused):
//   Fused=false: the canonical operation chain with RN multiplies/adds only. Integer codes are
//     converted with an exact magic-number subtraction ((2^23 + b) - 2^23 = b), signs are
//     applied by flipping bit 31 (the canonical multiply by +-1 is exact).
//   Fused=true: each canonical *single* product RN(s * k) of a scale s and an integer or
//     dyadic code k is computed as one FFMA(u, s, c) where u = M + k is an exactly
//     represented float assembled from code bytes with PRMT and c = -M * s is exact (M is a
//     power of two times at most 3; every scale involved has at most 16 significant bits, so
//     c needs at most 18). FFMA rounds the exact value u*s + c = s*k once, i.e. returns
//     RN(s*k) bit for bit. This replaces single canonical multiplications; it never
//     contracts a canonical multiply-add: products with the activation and the accumulation
//     stay separate FMUL + FADD, and the Q5_K minimum subtraction stays a separate FSUB.
//     Zero results may differ in sign; a zero weight's sign never reaches the output
//     (accumulators start at +0, RN sums of values that are not -0 are never -0, and
//     acc + (+-0) == acc; 0 * Inf/NaN is NaN either way). Blocks whose FP16 scale is Inf/NaN
//     take the Fused=false path, which matches canonical Inf/NaN propagation.
//
// Memory path: per-warp multi-stage cp.async (16 B, L2-only) staging of row segments into
// shared memory, FP32 activation in shared memory, re-encoded codebooks in shared memory, one
// CTA per SM with an even row split across CTAs; segments (several matrices sharing format
// and K, e.g. gate+up of several experts) are served by one launch.

#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#ifndef GGML_COMMON_DECL_CPP
#define GGML_COMMON_DECL_CPP
#endif
#ifndef GGML_COMMON_IMPL_CUDA
#define GGML_COMMON_IMPL_CUDA
#endif
#include "ggml-common.h"

namespace infernix::ops::detail::gemv_v2 {

constexpr int kMaxSegments = 16;

struct Segment {
    const unsigned char* qdata; // [rows, K / elements] original blocks, 16-byte aligned
    const __nv_bfloat16* input; // [K] BF16, 16-byte aligned
    float* output;              // [rows] FP32
    int rows;
    int first_row;    // first row of this segment in the concatenation of all segments
    int first_cta;    // per-segment plan only: first CTA of this segment
    int rows_per_cta; // per-segment plan only: rows per CTA of this segment
};

struct Params {
    Segment segments[kMaxSegments];
    int segment_count;
    int k;            // columns (multiple of the block width)
    int warps;        // warps with staging buffers
    int total_rows;   // rows of all segments
    int rows_per_cta; // > 0: uniform ranges over the concatenated rows; 0: per-segment plan
    int x_slots;      // 1, or 2 when a CTA range meets two segments with different inputs
};

// kTpr threads per row group, kStageBlocks blocks per row per stage, kStages pipeline depth,
// kEntries/kSigns re-encoded codebook / sign-selector table sizes.
template <QType Format> struct Traits;
template <> struct Traits<QType::GGUF_IQ2_XXS> {
    static constexpr int kElements = 256, kBytes = 66, kTpr = 8;
    static constexpr int kStageBlocks = 5, kStages = 2, kEntries = 256, kSigns = 128;
};
template <> struct Traits<QType::GGUF_IQ2_XS> {
    static constexpr int kElements = 256, kBytes = 74, kTpr = 8;
    static constexpr int kStageBlocks = 5, kStages = 2, kEntries = 512, kSigns = 128;
};
template <> struct Traits<QType::GGUF_IQ1_M> {
    static constexpr int kElements = 256, kBytes = 56, kTpr = 8;
    static constexpr int kStageBlocks = 5, kStages = 2, kEntries = 2048, kSigns = 0;
};
template <> struct Traits<QType::GGUF_Q5_K> {
    static constexpr int kElements = 256, kBytes = 176, kTpr = 8;
    static constexpr int kStageBlocks = 1, kStages = 4, kEntries = 0, kSigns = 0;
};
template <> struct Traits<QType::GGUF_Q8_0> {
    static constexpr int kElements = 32, kBytes = 34, kTpr = 4;
    static constexpr int kStageBlocks = 8, kStages = 6, kEntries = 0, kSigns = 0;
};

// Row-group stride in a stage, padded so that the four row groups of a warp start in
// different shared-memory bank quarters (stride = 32 or 96 mod 128 bytes).
constexpr int padded_group_stride(int bytes) {
    int stride = (bytes + 15) / 16 * 16;
    while (stride % 128 != 32 && stride % 128 != 96) { stride += 16; }
    return stride;
}

// One row per thread group, 768 threads per CTA, one CTA per SM.
template <QType Format> struct Layout {
    using T = Traits<Format>;
    static constexpr int kThreads       = 768;
    static constexpr int kGroupsPerWarp = 32 / T::kTpr;
    static constexpr int kWarps         = kThreads / 32;
    static constexpr int kChunks        = (15 + T::kStageBlocks * T::kBytes + 15) / 16;
    static constexpr int kSlotBytes     = kChunks * 16;
    static constexpr int kGroupStride   = padded_group_stride(kSlotBytes);
    static constexpr int kStageBytes    = kGroupsPerWarp * kGroupStride;
    static constexpr int kWarpBytes     = T::kStages * kStageBytes;
    static constexpr int kTableBytes    = 4 * (T::kEntries + T::kSigns);
};

__device__ __forceinline__ unsigned smem_u32(const void* pointer) {
    return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}
__device__ __forceinline__ void cp_async16(unsigned destination, const void* source) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(destination), "l"(source)
                 : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int Pending> __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(Pending) : "memory");
}

__device__ __forceinline__ unsigned ld_u8(const unsigned char* p) { return *p; }
__device__ __forceinline__ unsigned ld_u16(const unsigned char* p) {
    return *reinterpret_cast<const unsigned short*>(p);
}
__device__ __forceinline__ unsigned ld_u32(const unsigned char* p) {
    return *reinterpret_cast<const unsigned*>(p);
}
__device__ __forceinline__ uint2 ld_u64(const unsigned char* p) {
    return *reinterpret_cast<const uint2*>(p);
}

__device__ __forceinline__ float half_bits(unsigned bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}
__device__ __forceinline__ bool finite_half(unsigned bits) { return (bits & 0x7C00U) != 0x7C00U; }

// prmt.b32 with an immediate selector.
template <unsigned Selector> __device__ __forceinline__ unsigned prmt(unsigned a, unsigned b) {
    unsigned result;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "n"(Selector));
    return result;
}
// prmt.b32 with a register selector (low 16 bits, nibbles 0..7, no sign replication).
__device__ __forceinline__ unsigned prmt_reg(unsigned a, unsigned b, unsigned selector) {
    unsigned result;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(selector));
    return result;
}

// Exact float of byte `Index` of `word`: bits 0x4B0000bb are 2^23 + b, minus 2^23 is exact.
template <int Index> __device__ __forceinline__ float byte_float(unsigned word) {
    return __fsub_rn(__uint_as_float(prmt<0x7440U | Index>(word, 0x4B000000U)), 8388608.0F);
}
// 2^23 + byte `Index` of `word` (exact).
template <int Index> __device__ __forceinline__ float byte_magic23(unsigned word) {
    return __uint_as_float(prmt<0x7440U | Index>(word, 0x4B000000U));
}
// Exponent | (byte `Index` << 16) for bytes < 128: 2^e * (1 + n / 128) (exact). The exponent
// word must have a zero byte 2 (odd powers of two: 0x40000000, 0x41000000, 0x42000000, ...).
template <int Index, unsigned Exponent> __device__ __forceinline__ float byte_mantissa(unsigned word) {
    return __uint_as_float(prmt<0x7044U | (Index << 8)>(word, Exponent));
}

__device__ __forceinline__ float flip(float value, unsigned signs, int bit) {
    return __uint_as_float(__float_as_uint(value) ^ ((signs << (31 - bit)) & 0x80000000U));
}

__device__ __forceinline__ void load_x(const float* x, float (&xv)[8]) {
    const float4 x0 = *reinterpret_cast<const float4*>(x);
    const float4 x1 = *reinterpret_cast<const float4*>(x + 4);
    xv[0] = x0.x; xv[1] = x0.y; xv[2] = x0.z; xv[3] = x0.w;
    xv[4] = x1.x; xv[5] = x1.y; xv[6] = x1.z; xv[7] = x1.w;
}

__device__ __forceinline__ void dot8(const float (&w)[8], const float (&xv)[8], float (&acc)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc[i] = __fadd_rn(acc[i], __fmul_rn(w[i], xv[i])); }
}

// Re-encoded shared tables.
//  IQ2: entry nibble i = code of grid byte i (8 -> 0, 25 -> 1, 43 -> 2; the codebooks hold
//       only these magnitudes, checked by the unit test); sign selector bit 4i+2 = sign of
//       element i (the eighth sign is the parity of the seven stored bits).
//       PRMT(kIq2Positive, kIq2Negative, entry | signs) yields bytes n = 64 + sign * b.
//  IQ1_M: entry nibble i = grid value + 1 of element i (0..2).
//       PRMT(kIq1Positive, kIq1Negative, entry | (delta < 0 ? 0x44444444 : 0)) yields bytes
//       n = 64 + 8 * (code - 1 + delta) = 8 * code + 57 or + 55.
constexpr unsigned kIq2Positive = 0x006B5948U; // 72, 89, 107 (64 + 8, 25, 43)
constexpr unsigned kIq2Negative = 0x00152738U; // 56, 39, 21  (64 - 8, 25, 43)
constexpr unsigned kIq2Bytes    = 0x002B1908U; // 8, 25, 43
constexpr unsigned kIq1Positive = 0x00494139U; // 57, 65, 73
constexpr unsigned kIq1Negative = 0x00473F37U; // 55, 63, 71
constexpr unsigned kIq1Codes    = 0x00020100U; // 0, 1, 2

__device__ __forceinline__ unsigned iq2_code(unsigned byte) {
    return byte == 8U ? 0U : byte == 25U ? 1U : byte == 43U ? 2U : 3U;
}

template <QType Format, int Threads>
__device__ __forceinline__ void build_tables(unsigned* entries, unsigned* signs) {
    using T = Traits<Format>;
    if constexpr (Format == QType::GGUF_IQ2_XXS || Format == QType::GGUF_IQ2_XS) {
        const auto* grid = Format == QType::GGUF_IQ2_XXS ? iq2xxs_grid : iq2xs_grid;
        for (int index = int(threadIdx.x); index < T::kEntries; index += Threads) {
            const std::uint64_t value = grid[index];
            unsigned word = 0;
            for (int i = 0; i < 8; ++i) { word |= iq2_code(unsigned(value >> (8 * i)) & 255U) << (4 * i); }
            entries[index] = word;
        }
        for (int seven = int(threadIdx.x); seven < 128; seven += Threads) {
            const unsigned bits = unsigned(seven) | ((__popc(unsigned(seven)) & 1U) << 7);
            unsigned word = 0;
            for (int i = 0; i < 8; ++i) { word |= ((bits >> i) & 1U) << (4 * i + 2); }
            signs[seven] = word;
        }
    } else if constexpr (Format == QType::GGUF_IQ1_M) {
        for (int index = int(threadIdx.x); index < T::kEntries; index += Threads) {
            const unsigned value = iq1s_grid_gpu[index];
            unsigned word = 0;
            for (int i = 0; i < 4; ++i) {
                word |= ((value >> (8 * i)) & 15U) << (4 * i);
                word |= ((value >> (8 * i + 4)) & 15U) << (4 * (i + 4));
            }
            entries[index] = word;
        }
    }
}

// ---- IQ2_XXS / IQ2_XS ------------------------------------------------------------------
// Canonical: w = RN(RN(RN(d * (0.5 + l)) * 0.25) * b) * (+-1).
// Fused: t = RN(d * (l + 0.5)) = FFMA(2^22 + l + 0.5, d, -2^22 d); u = 32 + n/4 with
// n = 64 + sign*b; FFMA(u, t, -48 t) = RN(t/4 * sign*b) = RN(s * sign*b), s = t/4 exactly.
struct Iq2Octet {
    unsigned entry;   // nibble codes
    unsigned seven;   // seven stored sign bits
    unsigned twice;   // 2l + 1 (0..31)
};

__device__ __forceinline__ void iq2_fused(const Iq2Octet& o, const unsigned* signs, float d,
                                          float d22, const float (&xv)[8], float (&acc)[8]) {
    const float t = __fmaf_rn(__uint_as_float(0x4A800000U | o.twice), d, d22);
    const float c = __fmul_rn(t, -48.0F);
    const unsigned selector = o.entry | signs[o.seven];
    const unsigned n0 = prmt_reg(kIq2Positive, kIq2Negative, selector);
    const unsigned n1 = prmt_reg(kIq2Positive, kIq2Negative, selector >> 16);
    float w[8];
    w[0] = __fmaf_rn(byte_mantissa<0, 0x42000000U>(n0), t, c);
    w[1] = __fmaf_rn(byte_mantissa<1, 0x42000000U>(n0), t, c);
    w[2] = __fmaf_rn(byte_mantissa<2, 0x42000000U>(n0), t, c);
    w[3] = __fmaf_rn(byte_mantissa<3, 0x42000000U>(n0), t, c);
    w[4] = __fmaf_rn(byte_mantissa<0, 0x42000000U>(n1), t, c);
    w[5] = __fmaf_rn(byte_mantissa<1, 0x42000000U>(n1), t, c);
    w[6] = __fmaf_rn(byte_mantissa<2, 0x42000000U>(n1), t, c);
    w[7] = __fmaf_rn(byte_mantissa<3, 0x42000000U>(n1), t, c);
    dot8(w, xv, acc);
}

__device__ __forceinline__ void iq2_plain(const Iq2Octet& o, float d, const float (&xv)[8],
                                          float (&acc)[8]) {
    const float half_local = __fsub_rn(__uint_as_float(0x4B000000U | (o.twice >> 1)), 8388607.5F);
    const float s          = __fmul_rn(__fmul_rn(d, half_local), 0.25F);
    const unsigned signs   = o.seven | ((__popc(o.seven) & 1U) << 7);
    const unsigned b0 = prmt_reg(kIq2Bytes, 0, o.entry);
    const unsigned b1 = prmt_reg(kIq2Bytes, 0, o.entry >> 16);
    float w[8];
    w[0] = flip(__fmul_rn(s, byte_float<0>(b0)), signs, 0);
    w[1] = flip(__fmul_rn(s, byte_float<1>(b0)), signs, 1);
    w[2] = flip(__fmul_rn(s, byte_float<2>(b0)), signs, 2);
    w[3] = flip(__fmul_rn(s, byte_float<3>(b0)), signs, 3);
    w[4] = flip(__fmul_rn(s, byte_float<0>(b1)), signs, 4);
    w[5] = flip(__fmul_rn(s, byte_float<1>(b1)), signs, 5);
    w[6] = flip(__fmul_rn(s, byte_float<2>(b1)), signs, 6);
    w[7] = flip(__fmul_rn(s, byte_float<3>(b1)), signs, 7);
    dot8(w, xv, acc);
}

// IQ2_XXS: d, 8 groups of [4 grid bytes, aux32 (4 x 7 sign bits, 4-bit scale)].
__device__ __forceinline__ Iq2Octet iq2xxs_octet(const unsigned char* block, const unsigned* entries,
                                                 int q, int j) {
    const unsigned char* group = block + 2 + 8 * (2 * j + (q >> 2));
    const int sub              = q & 3;
    const unsigned aux         = ld_u16(group + 4) | (ld_u16(group + 6) << 16);
    return {entries[ld_u8(group + sub)], (aux >> (7 * sub)) & 127U, (aux >> 27) | 1U};
}
// IQ2_XS: d, 32 x u16 (9-bit grid index, 7 sign bits), 8 scale bytes (two nibbles).
__device__ __forceinline__ Iq2Octet iq2xs_octet(const unsigned char* block, const unsigned* entries,
                                                int q, int j) {
    const int octet       = q + 8 * j;
    const unsigned packed = ld_u16(block + 2 + 2 * octet);
    const unsigned scale  = ld_u8(block + 66 + (octet >> 2)) >> (4 * ((q & 3) >> 1));
    return {entries[packed & 511U], packed >> 9, ((scale << 1) & 30U) | 1U};
}

// ---- IQ1_M -----------------------------------------------------------------------------
// qs[32] grid low bytes, qh[16] (3 grid high bits + delta sign per octet), 4 x u16 scales
// (3-bit sub-block scales, FP16 d in the top nibbles).
// Canonical: RN(RN(d * (2l+1)) * t), t = (code - 1) + delta exact, delta = +-1/8, code 0..2.
// Fused: h = scale/2 = RN(d/2 * (2l+1)) = FFMA(2^23 + 2l+1, d/2, -2^23 d/2) (d/2 exact for
// every FP16 d); t = (n - 64)/8 with n = 8 code + 57 or + 55; u = 32 + n/4 (bits 0x42nn0000;
// only odd powers of two leave byte 2 of the exponent word zero);
// FFMA(u, h, -48 h) = RN(h * (n - 64)/4) = RN(scale * t).
// Plain: 2^20 + code is built exactly (ulp 1/8, 8 code in the low byte); one exact FADD with
// -(2^20 + 1) + delta (24 significant bits) yields t.
struct Iq1Octet {
    unsigned entry;
    unsigned negative; // delta < 0
    unsigned twice;    // 2l + 1
};
__device__ __forceinline__ Iq1Octet iq1m_octet(const unsigned char* block, const unsigned* entries,
                                               const unsigned (&scales)[4], int q, int j) {
    const int octet      = q + 8 * j;
    const unsigned high  = ld_u8(block + 32 + (octet >> 1)) >> (4 * (q & 1));
    const unsigned local = (scales[j] >> (3 * ((q >> 1) & 3))) & 7U;
    return {entries[ld_u8(block + octet) | ((high & 7U) << 8)], high & 8U, 2 * local + 1};
}
__device__ __forceinline__ void iq1_fused(const Iq1Octet& o, float d_half, float d23,
                                          const float (&xv)[8], float (&acc)[8]) {
    const float scale = __fmaf_rn(__uint_as_float(0x4B000000U | o.twice), d_half, d23);
    const float c     = __fmul_rn(scale, -48.0F);
    const unsigned selector = o.entry | (o.negative ? 0x44444444U : 0U);
    const unsigned n0 = prmt_reg(kIq1Positive, kIq1Negative, selector);
    const unsigned n1 = prmt_reg(kIq1Positive, kIq1Negative, selector >> 16);
    float w[8];
    w[0] = __fmaf_rn(byte_mantissa<0, 0x42000000U>(n0), scale, c);
    w[1] = __fmaf_rn(byte_mantissa<1, 0x42000000U>(n0), scale, c);
    w[2] = __fmaf_rn(byte_mantissa<2, 0x42000000U>(n0), scale, c);
    w[3] = __fmaf_rn(byte_mantissa<3, 0x42000000U>(n0), scale, c);
    w[4] = __fmaf_rn(byte_mantissa<0, 0x42000000U>(n1), scale, c);
    w[5] = __fmaf_rn(byte_mantissa<1, 0x42000000U>(n1), scale, c);
    w[6] = __fmaf_rn(byte_mantissa<2, 0x42000000U>(n1), scale, c);
    w[7] = __fmaf_rn(byte_mantissa<3, 0x42000000U>(n1), scale, c);
    dot8(w, xv, acc);
}
__device__ __forceinline__ void iq1_plain(const Iq1Octet& o, float d, const float (&xv)[8],
                                          float (&acc)[8]) {
    const float scale =
        __fmul_rn(d, __fsub_rn(__uint_as_float(0x4B000000U | o.twice), 8388608.0F));
    const float offset   = o.negative ? -1048577.125F : -1048576.875F;
    const unsigned low8  = prmt_reg(kIq1Codes, 0, o.entry) << 3;
    const unsigned high8 = prmt_reg(kIq1Codes, 0, o.entry >> 16) << 3;
    float w[8];
    w[0] = __fmul_rn(scale, __fadd_rn(__uint_as_float(prmt<0x7640U>(low8, 0x49800000U)), offset));
    w[1] = __fmul_rn(scale, __fadd_rn(__uint_as_float(prmt<0x7641U>(low8, 0x49800000U)), offset));
    w[2] = __fmul_rn(scale, __fadd_rn(__uint_as_float(prmt<0x7642U>(low8, 0x49800000U)), offset));
    w[3] = __fmul_rn(scale, __fadd_rn(__uint_as_float(prmt<0x7643U>(low8, 0x49800000U)), offset));
    w[4] = __fmul_rn(scale, __fadd_rn(__uint_as_float(prmt<0x7640U>(high8, 0x49800000U)), offset));
    w[5] = __fmul_rn(scale, __fadd_rn(__uint_as_float(prmt<0x7641U>(high8, 0x49800000U)), offset));
    w[6] = __fmul_rn(scale, __fadd_rn(__uint_as_float(prmt<0x7642U>(high8, 0x49800000U)), offset));
    w[7] = __fmul_rn(scale, __fadd_rn(__uint_as_float(prmt<0x7643U>(high8, 0x49800000U)), offset));
    dot8(w, xv, acc);
}

// ---- Block drivers: one block of each of the thread's kRows rows ----------------------
template <QType Format, bool Fused, int Rows> struct Block;

template <bool Fused, int Rows, bool Xs> struct Iq2Block {
    static __device__ __forceinline__ void run(const unsigned char* const (&blocks)[Rows],
                                               const unsigned* entries, const unsigned* signs,
                                               int q, const float* x, float (&acc)[Rows][8]) {
        float d[Rows], d22[Rows];
        bool fused = Fused;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const unsigned bits = ld_u16(blocks[r]);
            d[r]                = half_bits(bits);
            d22[r]              = __fmul_rn(d[r], -4194304.0F);
            fused               = fused && finite_half(bits);
        }
        if (fused) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float xv[8];
                load_x(x + 64 * j, xv);
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const Iq2Octet o = Xs ? iq2xs_octet(blocks[r], entries, q, j)
                                          : iq2xxs_octet(blocks[r], entries, q, j);
                    iq2_fused(o, signs, d[r], d22[r], xv, acc[r]);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float xv[8];
                load_x(x + 64 * j, xv);
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const Iq2Octet o = Xs ? iq2xs_octet(blocks[r], entries, q, j)
                                          : iq2xxs_octet(blocks[r], entries, q, j);
                    iq2_plain(o, d[r], xv, acc[r]);
                }
            }
        }
    }
};
template <bool Fused, int Rows> struct Block<QType::GGUF_IQ2_XXS, Fused, Rows>
    : Iq2Block<Fused, Rows, false> {};
template <bool Fused, int Rows> struct Block<QType::GGUF_IQ2_XS, Fused, Rows>
    : Iq2Block<Fused, Rows, true> {};

template <bool Fused, int Rows> struct Block<QType::GGUF_IQ1_M, Fused, Rows> {
    static __device__ __forceinline__ void run(const unsigned char* const (&blocks)[Rows],
                                               const unsigned* entries, const unsigned*, int q,
                                               const float* x, float (&acc)[Rows][8]) {
        unsigned scales[Rows][4];
        float d[Rows], d_half[Rows], d23[Rows];
        bool fused = Fused;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int part = 0; part < 4; ++part) { scales[r][part] = ld_u16(blocks[r] + 48 + 2 * part); }
            const unsigned bits = (scales[r][0] >> 12) | ((scales[r][1] >> 8) & 0xF0U) |
                                  ((scales[r][2] >> 4) & 0xF00U) | (scales[r][3] & 0xF000U);
            d[r]      = half_bits(bits);
            d_half[r] = __fmul_rn(d[r], 0.5F);
            d23[r]    = __fmul_rn(d_half[r], -8388608.0F);
            fused  = fused && finite_half(bits);
        }
        if (fused) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float xv[8];
                load_x(x + 64 * j, xv);
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    iq1_fused(iq1m_octet(blocks[r], entries, scales[r], q, j), d_half[r], d23[r], xv, acc[r]);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float xv[8];
                load_x(x + 64 * j, xv);
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    iq1_plain(iq1m_octet(blocks[r], entries, scales[r], q, j), d[r], xv, acc[r]);
                }
            }
        }
    }
};

// Q5_K: d, dmin, 12 packed 6-bit scale/min bytes, qh[32], qs[128].
// Canonical: RN(RN(RN(d * sc) * code) - RN(dmin * m)). Fused: RN(d1 * code) =
// FFMA(2^23 + code, d1, -2^23 d1) (d1 finite, 2^23 d1 exact); the subtraction stays separate.
template <bool Fused, int Rows> struct Block<QType::GGUF_Q5_K, Fused, Rows> {
    static __device__ __forceinline__ void run(const unsigned char* const (&blocks)[Rows],
                                               const unsigned*, const unsigned*, int q,
                                               const float* x, float (&acc)[Rows][8]) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const unsigned char* block = blocks[r];
            const unsigned dm = ld_u32(block);
            const float d     = half_bits(dm & 0xFFFFU);
            const float dmin  = half_bits(dm >> 16);
            const unsigned s0 = ld_u32(block + 4), s1 = ld_u32(block + 8), s2 = ld_u32(block + 12);
            const uint2 qh    = ld_u64(block + 16 + 8 * (q & 3));
            const int h       = q >> 2;
            const bool fused  = Fused && finite_half(dm);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int subgroup = 2 * j + h;
                unsigned scale, minimum;
                if (j < 2) {
                    const int shift = 8 * subgroup;
                    scale   = (s0 >> shift) & 63U;
                    minimum = (s1 >> shift) & 63U;
                } else {
                    const int shift = 8 * (subgroup - 4);
                    scale   = ((s2 >> shift) & 0xFU) | ((((s0 >> shift) >> 6) & 3U) << 4);
                    minimum = (((s2 >> shift) >> 4) & 0xFU) | ((((s1 >> shift) >> 6) & 3U) << 4);
                }
                const float d1 =
                    __fmul_rn(d, __fsub_rn(__uint_as_float(0x4B000000U | scale), 8388608.0F));
                const float m1 =
                    __fmul_rn(dmin, __fsub_rn(__uint_as_float(0x4B000000U | minimum), 8388608.0F));
                const uint2 qs    = ld_u64(block + 48 + 32 * j + 8 * (q & 3));
                const unsigned c0 = ((qs.x >> (4 * h)) & 0x0F0F0F0FU) | (((qh.x >> subgroup) & 0x01010101U) << 4);
                const unsigned c1 = ((qs.y >> (4 * h)) & 0x0F0F0F0FU) | (((qh.y >> subgroup) & 0x01010101U) << 4);
                float xv[8];
                load_x(x + 64 * j, xv);
                float w[8];
                if (fused) {
                    const float c = __fmul_rn(d1, -8388608.0F);
                    w[0] = __fsub_rn(__fmaf_rn(byte_magic23<0>(c0), d1, c), m1);
                    w[1] = __fsub_rn(__fmaf_rn(byte_magic23<1>(c0), d1, c), m1);
                    w[2] = __fsub_rn(__fmaf_rn(byte_magic23<2>(c0), d1, c), m1);
                    w[3] = __fsub_rn(__fmaf_rn(byte_magic23<3>(c0), d1, c), m1);
                    w[4] = __fsub_rn(__fmaf_rn(byte_magic23<0>(c1), d1, c), m1);
                    w[5] = __fsub_rn(__fmaf_rn(byte_magic23<1>(c1), d1, c), m1);
                    w[6] = __fsub_rn(__fmaf_rn(byte_magic23<2>(c1), d1, c), m1);
                    w[7] = __fsub_rn(__fmaf_rn(byte_magic23<3>(c1), d1, c), m1);
                } else {
                    w[0] = __fsub_rn(__fmul_rn(d1, byte_float<0>(c0)), m1);
                    w[1] = __fsub_rn(__fmul_rn(d1, byte_float<1>(c0)), m1);
                    w[2] = __fsub_rn(__fmul_rn(d1, byte_float<2>(c0)), m1);
                    w[3] = __fsub_rn(__fmul_rn(d1, byte_float<3>(c0)), m1);
                    w[4] = __fsub_rn(__fmul_rn(d1, byte_float<0>(c1)), m1);
                    w[5] = __fsub_rn(__fmul_rn(d1, byte_float<1>(c1)), m1);
                    w[6] = __fsub_rn(__fmul_rn(d1, byte_float<2>(c1)), m1);
                    w[7] = __fsub_rn(__fmul_rn(d1, byte_float<3>(c1)), m1);
                }
                dot8(w, xv, acc[r]);
            }
        }
    }
};

// Q8_0: d, 32 signed bytes. Only virtual lanes 0..31 (threads q = 0..3) accumulate.
// Signed byte c: (c ^ 0x80) = c + 128 in 0..255, (2^23 + c + 128) - (2^23 + 128) = c exactly.
// (Q8_0 has ample instruction budget; it always uses the plain chain.)
template <bool Fused, int Rows> struct Block<QType::GGUF_Q8_0, Fused, Rows> {
    static __device__ __forceinline__ void run(const unsigned char* const (&blocks)[Rows],
                                               const unsigned*, const unsigned*, int q,
                                               const float* x, float (&acc)[Rows][8]) {
        float xv[8];
        load_x(x, xv);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float d              = half_bits(ld_u16(blocks[r]));
            const unsigned char* codes = blocks[r] + 2 + 8 * q;
            const unsigned c0 = (ld_u16(codes) | (ld_u16(codes + 2) << 16)) ^ 0x80808080U;
            const unsigned c1 = (ld_u16(codes + 4) | (ld_u16(codes + 6) << 16)) ^ 0x80808080U;
            float w[8];
            w[0] = __fmul_rn(d, __fsub_rn(__uint_as_float(prmt<0x7440U>(c0, 0x4B000000U)), 8388736.0F));
            w[1] = __fmul_rn(d, __fsub_rn(__uint_as_float(prmt<0x7441U>(c0, 0x4B000000U)), 8388736.0F));
            w[2] = __fmul_rn(d, __fsub_rn(__uint_as_float(prmt<0x7442U>(c0, 0x4B000000U)), 8388736.0F));
            w[3] = __fmul_rn(d, __fsub_rn(__uint_as_float(prmt<0x7443U>(c0, 0x4B000000U)), 8388736.0F));
            w[4] = __fmul_rn(d, __fsub_rn(__uint_as_float(prmt<0x7440U>(c1, 0x4B000000U)), 8388736.0F));
            w[5] = __fmul_rn(d, __fsub_rn(__uint_as_float(prmt<0x7441U>(c1, 0x4B000000U)), 8388736.0F));
            w[6] = __fmul_rn(d, __fsub_rn(__uint_as_float(prmt<0x7442U>(c1, 0x4B000000U)), 8388736.0F));
            w[7] = __fmul_rn(d, __fsub_rn(__uint_as_float(prmt<0x7443U>(c1, 0x4B000000U)), 8388736.0F));
            dot8(w, xv, acc[r]);
        }
    }
};

// Canonical reduction of the 64 virtual lanes of a row group (see header comment).
// Lane layout: lane = q * kGroupsPerWarp + g, so thread q + m is m * kGroupsPerWarp lanes away.
template <int Tpr> __device__ __forceinline__ float reduce_row(const float (&acc)[8]) {
    constexpr int kStride = 32 / Tpr;
    float a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { // offset 16: lane L < 16 adds lane L + 16 = thread q + 2
        a[i] = __fadd_rn(acc[i], __shfl_down_sync(0xFFFFFFFFU, acc[i], 2 * kStride));
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) { // offset 8: thread q + 1
        a[i] = __fadd_rn(a[i], __shfl_down_sync(0xFFFFFFFFU, a[i], kStride));
    }
    const float c0 = __fadd_rn(a[0], a[4]), c1 = __fadd_rn(a[1], a[5]); // offset 4
    const float c2 = __fadd_rn(a[2], a[6]), c3 = __fadd_rn(a[3], a[7]);
    const float d0 = __fadd_rn(c0, c2), d1 = __fadd_rn(c1, c3); // offset 2
    const float half = __fadd_rn(d0, d1);                      // offset 1
    if constexpr (Tpr == 8) {
        return __fadd_rn(half, __shfl_down_sync(0xFFFFFFFFU, half, 4 * kStride));
    } else {
        return __fadd_rn(half, 0.0F); // canonical upper half: 32 zero lanes sum to +0
    }
}

template <QType Format, bool Fused>
__global__ void __launch_bounds__(Layout<Format>::kThreads, 1)
    gemv_kernel(const __grid_constant__ Params params) {
    using T = Traits<Format>;
    using L = Layout<Format>;
    extern __shared__ __align__(16) unsigned char shared[];
    const std::size_t x_bytes = std::size_t(params.k) * 4;
    float* xs0                = reinterpret_cast<float*>(shared);
    float* xs1                = params.x_slots == 2 ? xs0 + params.k : xs0;
    unsigned* entries = reinterpret_cast<unsigned*>(shared + params.x_slots * x_bytes);
    unsigned* signs   = entries + T::kEntries;
    unsigned char* staging = shared + params.x_slots * x_bytes + L::kTableBytes;

    // The CTA's range of the concatenated rows of all segments: [first, last).
    int first, last;
    if (params.rows_per_cta > 0) {
        first = int(blockIdx.x) * params.rows_per_cta;
        last  = min(first + params.rows_per_cta, params.total_rows);
    } else {
        int index = 0;
#pragma unroll 1
        while (index + 1 < params.segment_count &&
               int(blockIdx.x) >= params.segments[index + 1].first_cta) {
            ++index;
        }
        const Segment& segment = params.segments[index];
        first = segment.first_row + (int(blockIdx.x) - segment.first_cta) * segment.rows_per_cta;
        last  = min(first + segment.rows_per_cta, segment.first_row + segment.rows);
    }
    // At most two segments meet in a CTA range (guaranteed by the plan).
    int s0 = 0;
#pragma unroll 1
    while (s0 + 1 < params.segment_count && first >= params.segments[s0 + 1].first_row) { ++s0; }
    const int boundary = params.segments[s0].first_row + params.segments[s0].rows;
    const int s1       = last > boundary ? s0 + 1 : s0;
    const int rows     = last - first;

    const int warp  = int(threadIdx.x) / 32;
    const int lane  = int(threadIdx.x) % 32;
    const int q     = lane / L::kGroupsPerWarp;
    const int g     = lane % L::kGroupsPerWarp;
    const int group = warp * L::kGroupsPerWarp + g;

    const int blocks            = params.k / T::kElements;
    const std::size_t row_bytes = std::size_t(blocks) * T::kBytes;
    const int stages_per_row    = (blocks + T::kStageBlocks - 1) / T::kStageBlocks;
    const int groups            = params.warps * L::kGroupsPerWarp;
    // Pass p of row group gr serves row p * groups + gr of the CTA's range.
    const int first_row_of_warp = warp * L::kGroupsPerWarp;
    const int passes = warp < params.warps && rows > first_row_of_warp
                           ? (rows - first_row_of_warp + groups - 1) / groups
                           : 0;

    unsigned char* my_slot = staging + std::size_t(warp) * L::kWarpBytes + g * L::kGroupStride;
    const unsigned my_slot_shared = smem_u32(my_slot);
    const auto row_address = [&](int pass) {
        const int global = first + pass * groups + group;
        const Segment& segment = params.segments[global < boundary ? s0 : s1];
        return reinterpret_cast<std::uintptr_t>(segment.qdata) +
               std::size_t(global - segment.first_row) * row_bytes;
    };

    int issue_pass = 0, issue_stage = 0, issue_buffer = 0;
    std::uintptr_t issue_row = passes > 0 && group < rows ? row_address(0) : 0;
    const auto issue = [&]() {
        if (issue_pass < passes) {
            if (issue_pass * groups + group < rows) {
                const int count = min(T::kStageBlocks, blocks - issue_stage * T::kStageBlocks);
                const std::uintptr_t address =
                    issue_row + std::size_t(issue_stage) * T::kStageBlocks * T::kBytes;
                const std::uintptr_t aligned = address & ~std::uintptr_t(15);
                const int chunks = int(((address + std::uintptr_t(count) * T::kBytes + 15) &
                                        ~std::uintptr_t(15)) - aligned) / 16;
                const unsigned destination = my_slot_shared + issue_buffer * L::kStageBytes;
#pragma unroll 1
                for (int chunk = q; chunk < chunks; chunk += T::kTpr) {
                    cp_async16(destination + 16 * chunk,
                               reinterpret_cast<const void*>(aligned + std::uintptr_t(16) * chunk));
                }
            }
            if (++issue_stage == stages_per_row) {
                issue_stage = 0;
                ++issue_pass;
                if (issue_pass < passes && issue_pass * groups + group < rows) {
                    issue_row = row_address(issue_pass);
                }
            }
        }
        cp_async_commit();
        issue_buffer = issue_buffer + 1 == T::kStages ? 0 : issue_buffer + 1;
    };

    // Weight prefetch first, then the activations and the tables.
#pragma unroll
    for (int step = 0; step < T::kStages - 1; ++step) { issue(); }

    const auto stage_x = [&](const __nv_bfloat16* input, float* xs) {
        for (int column = int(threadIdx.x) * 8; column < params.k; column += L::kThreads * 8) {
            const uint4 packed = *reinterpret_cast<const uint4*>(input + column);
            float4 low, high;
            low.x  = __uint_as_float(packed.x << 16);
            low.y  = __uint_as_float(packed.x & 0xFFFF0000U);
            low.z  = __uint_as_float(packed.y << 16);
            low.w  = __uint_as_float(packed.y & 0xFFFF0000U);
            high.x = __uint_as_float(packed.z << 16);
            high.y = __uint_as_float(packed.z & 0xFFFF0000U);
            high.z = __uint_as_float(packed.w << 16);
            high.w = __uint_as_float(packed.w & 0xFFFF0000U);
            *reinterpret_cast<float4*>(xs + column)     = low;
            *reinterpret_cast<float4*>(xs + column + 4) = high;
        }
    };
    stage_x(params.segments[s0].input, xs0);
    if (xs1 != xs0 && s1 != s0) { stage_x(params.segments[s1].input, xs1); }
    build_tables<Format, L::kThreads>(entries, signs);
    __syncthreads();
    if (passes == 0) {
        cp_async_wait<0>();
        return;
    }

    float acc[1][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc[0][i] = 0.0F; }
    int buffer = 0;

#pragma unroll 1
    for (int pass = 0; pass < passes; ++pass) {
        const int local  = pass * groups + group;
        const bool live  = local < rows;
        const int global = first + local;
        const int index  = global < boundary ? s0 : s1;
        const std::uintptr_t address = live ? row_address(pass) : 0;
        const float* xs = index == s0 ? xs0 : xs1;
#pragma unroll 1
        for (int stage = 0; stage < stages_per_row; ++stage) {
            issue();
            cp_async_wait<T::kStages - 1>();
            __syncwarp();
            if (live && (T::kTpr == 8 || q < 4)) {
                const int count = min(T::kStageBlocks, blocks - stage * T::kStageBlocks);
                const std::uintptr_t begin =
                    address + std::size_t(stage) * T::kStageBlocks * T::kBytes;
                const unsigned char* data = my_slot + buffer * L::kStageBytes + (begin & 15);
                const float* x = xs + std::size_t(stage) * T::kStageBlocks * T::kElements + 8 * q;
#pragma unroll 1
                for (int block = 0; block < T::kStageBlocks; ++block) {
                    if (block < count) {
                        const unsigned char* const current[1] = {data + block * T::kBytes};
                        Block<Format, Fused, 1>::run(current, entries, signs, q,
                                                     x + block * T::kElements, acc);
                    }
                }
            }
            __syncwarp();
            buffer = buffer + 1 == T::kStages ? 0 : buffer + 1;
        }
        const float value = reduce_row<T::kTpr>(acc[0]);
        if (q == 0 && live) {
            const Segment& segment = params.segments[index];
            segment.output[global - segment.first_row] = value;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[0][i] = 0.0F; }
    }
    cp_async_wait<0>();
}

// ---------------------------------------------------------------------------------------
// Host launcher. Segments share the format and K.

struct HostSegment {
    const void* qdata;
    const void* input;
    float* output;
    int rows;
};

constexpr std::size_t kMaxSharedBytes = 99 * 1024;

inline int device_sm_count() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { return 0; }
    int count = 0;
    if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
        return 0;
    }
    return count;
}

template <QType Format, bool Fused> inline bool configure_once() {
    static bool configured[64] = {};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) { return false; }
    if (!configured[device]) {
        if (cudaFuncSetAttribute(gemv_kernel<Format, Fused>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(kMaxSharedBytes)) != cudaSuccess) {
            return false;
        }
        configured[device] = true;
    }
    return true;
}

// Plans CTAs (one per SM). Preferred: every CTA gets the same number of consecutive rows of
// the concatenated segments (a CTA range then meets at most two segments; a second
// activation copy is kept only when those two segments have different inputs). When a
// segment is shorter than a CTA range, segments get CTAs in proportion to their rows
// instead. The plan only decides which CTA computes a row; a row's arithmetic is independent
// of it.
template <QType Format>
inline bool plan(const HostSegment* segments, int count, int k, int sms, Params& params,
                 int& grid, std::size_t& shared) {
    using T = Traits<Format>;
    using L = Layout<Format>;
    if (count <= 0 || count > kMaxSegments || k <= 0 || k % T::kElements || sms <= 0) {
        return false;
    }
    long long total = 0;
    int shortest    = segments[0].rows;
    for (int index = 0; index < count; ++index) {
        if (segments[index].rows <= 0) { return false; }
        total += segments[index].rows;
        shortest = shortest < segments[index].rows ? shortest : segments[index].rows;
    }
    if (total > (1LL << 30)) { return false; }
    params               = {};
    params.segment_count = count;
    params.k             = k;
    params.total_rows    = int(total);
    int first_row        = 0;
    for (int index = 0; index < count; ++index) {
        auto& segment     = params.segments[index];
        segment.qdata     = static_cast<const unsigned char*>(segments[index].qdata);
        segment.input     = static_cast<const __nv_bfloat16*>(segments[index].input);
        segment.output    = segments[index].output;
        segment.rows      = segments[index].rows;
        segment.first_row = first_row;
        first_row += segment.rows;
    }
    const std::size_t x_bytes = std::size_t(k) * 4;
    const auto finish = [&](int widest, int x_slots) {
        const std::size_t fixed = x_slots * x_bytes + L::kTableBytes;
        if (fixed + L::kWarpBytes > kMaxSharedBytes) { return false; }
        int most = static_cast<int>((kMaxSharedBytes - fixed) / L::kWarpBytes);
        if (most > L::kWarps) { most = L::kWarps; }
        // As few passes as the CTA allows, then the fewest warps that keep every pass full.
        const int passes = (widest + most * L::kGroupsPerWarp - 1) / (most * L::kGroupsPerWarp);
        int warps = (widest + passes * L::kGroupsPerWarp - 1) / (passes * L::kGroupsPerWarp);
        if (warps > most) { warps = most; }
        params.warps   = warps;
        params.x_slots = x_slots;
        shared         = fixed + std::size_t(warps) * L::kWarpBytes;
        return true;
    };
    const int per_cta = int((total + sms - 1) / sms);
    if (count == 1 || shortest >= per_cta) {
        bool distinct = false;
        for (int index = 0; index + 1 < count; ++index) {
            const int boundary = params.segments[index + 1].first_row;
            if (boundary % per_cta != 0 && segments[index].input != segments[index + 1].input) {
                distinct = true;
            }
        }
        params.rows_per_cta = per_cta;
        grid                = int((total + per_cta - 1) / per_cta);
        if (finish(per_cta, distinct ? 2 : 1)) { return true; }
    }
    // Per-segment plan.
    params.rows_per_cta = 0;
    const int budget = sms > count ? sms : count;
    int assigned     = 0;
    int ctas[kMaxSegments];
    for (int index = 0; index < count; ++index) {
        long long share = (static_cast<long long>(budget) * segments[index].rows) / total;
        if (share < 1) { share = 1; }
        if (share > segments[index].rows) { share = segments[index].rows; }
        ctas[index] = static_cast<int>(share);
        assigned += ctas[index];
    }
    while (assigned < budget) { // the remaining CTAs go to the most loaded segments
        int best     = -1;
        double worst = 0;
        for (int index = 0; index < count; ++index) {
            if (ctas[index] >= segments[index].rows) { continue; }
            const double load = double(segments[index].rows) / ctas[index];
            if (load > worst) {
                worst = load;
                best  = index;
            }
        }
        if (best < 0) { break; }
        ++ctas[best];
        ++assigned;
    }
    int next = 0, widest = 0;
    for (int index = 0; index < count; ++index) {
        auto& segment        = params.segments[index];
        segment.rows_per_cta = (segment.rows + ctas[index] - 1) / ctas[index];
        segment.first_cta    = next;
        next += (segment.rows + segment.rows_per_cta - 1) / segment.rows_per_cta;
        widest = widest > segment.rows_per_cta ? widest : segment.rows_per_cta;
    }
    grid = next;
    return finish(widest, 1);
}

template <QType Format, bool Fused>
inline cudaError_t launch(const HostSegment* segments, int count, int k, cudaStream_t stream,
                          int sms) {
    Params params{};
    int grid           = 0;
    std::size_t shared = 0;
    if (!plan<Format>(segments, count, k, sms, params, grid, shared)) {
        return cudaErrorInvalidValue;
    }
    if (!configure_once<Format, Fused>()) { return cudaErrorInvalidConfiguration; }
    gemv_kernel<Format, Fused><<<grid, Layout<Format>::kThreads, shared, stream>>>(params);
    return cudaGetLastError();
}

inline bool supported(QType format) {
    switch (format) {
    case QType::GGUF_IQ2_XXS:
    case QType::GGUF_IQ2_XS:
    case QType::GGUF_IQ1_M:
    case QType::GGUF_Q5_K:
    case QType::GGUF_Q8_0: return true;
    default: return false;
    }
}

// Whether plan() accepts the problem (no launch).
inline bool can_plan(QType format, const HostSegment* segments, int count, int k, int sms) {
    Params params{};
    int grid           = 0;
    std::size_t shared = 0;
    switch (format) {
    case QType::GGUF_IQ2_XXS: return plan<QType::GGUF_IQ2_XXS>(segments, count, k, sms, params, grid, shared);
    case QType::GGUF_IQ2_XS: return plan<QType::GGUF_IQ2_XS>(segments, count, k, sms, params, grid, shared);
    case QType::GGUF_IQ1_M: return plan<QType::GGUF_IQ1_M>(segments, count, k, sms, params, grid, shared);
    case QType::GGUF_Q5_K: return plan<QType::GGUF_Q5_K>(segments, count, k, sms, params, grid, shared);
    case QType::GGUF_Q8_0: return plan<QType::GGUF_Q8_0>(segments, count, k, sms, params, grid, shared);
    default: return false;
    }
}

template <bool Fused>
inline cudaError_t launch_variant(QType format, const HostSegment* segments, int count, int k,
                                  cudaStream_t stream, int sms) {
    switch (format) {
    case QType::GGUF_IQ2_XXS: return launch<QType::GGUF_IQ2_XXS, Fused>(segments, count, k, stream, sms);
    case QType::GGUF_IQ2_XS: return launch<QType::GGUF_IQ2_XS, Fused>(segments, count, k, stream, sms);
    case QType::GGUF_IQ1_M: return launch<QType::GGUF_IQ1_M, Fused>(segments, count, k, stream, sms);
    case QType::GGUF_Q5_K: return launch<QType::GGUF_Q5_K, Fused>(segments, count, k, stream, sms);
    case QType::GGUF_Q8_0: return launch<QType::GGUF_Q8_0, false>(segments, count, k, stream, sms);
    default: return cudaErrorInvalidValue;
    }
}

// fused: use the exact single-rounding decode (see header). Both variants are bitwise equal.
// sms: the plan's CTA budget (0: the current device's SM count); results never depend on it.
inline cudaError_t launch(QType format, const HostSegment* segments, int count, int k,
                          cudaStream_t stream, bool fused, int sms = 0) {
    if (sms <= 0) { sms = device_sm_count(); }
    return fused ? launch_variant<true>(format, segments, count, k, stream, sms)
                 : launch_variant<false>(format, segments, count, k, stream, sms);
}

} // namespace infernix::ops::detail::gemv_v2

/* Adapted from NInfer 7c80f1553e41c207eff762073f74822accdc832b,
 * third_party/ggml-quants/src/ggml-cuda/dequantize.cuh (llama.cpp
 * a25c9865fe03c954c93fd755b5d79ae86ba99750), MIT licensed.
 * Infernix adaptation: FP32 outputs, explicit wire-word half conversion,
 * scalar CUDA lane entry and GGML CPU-compatible MXFP4 exponent arithmetic.
 * Q6_K (64 lanes) and IQ3_S (32 lanes) keep the reference operation order.
 * Original license: third_party/ggml-quants/LICENSE.
 */
#pragma once

#include "core/weight.h"
#include <cuda_fp16.h>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

namespace infernix::ops::gguf::device {

__device__ __forceinline__ float decode_half(uint16_t word) {
    return __half2float(__ushort_as_half(word));
}

__device__ __forceinline__ float low_half(std::uint32_t word) {
    return decode_half(static_cast<std::uint16_t>(word));
}

__device__ __forceinline__ float high_half(std::uint32_t word) {
    return decode_half(static_cast<std::uint16_t>(word >> 16));
}

__device__ __forceinline__ static inline void get_scale_min_k4(int value, const uint8_t* codes,
                                                               uint8_t& scale, uint8_t& minimum) {
    if (value < 4) {
        scale   = codes[value] & 63;
        minimum = codes[value + 4] & 63;
    } else {
        scale   = (codes[value + 4] & 0xF) | ((codes[value - 4] >> 6) << 4);
        minimum = (codes[value + 4] >> 4) | ((codes[value - 0] >> 6) << 4);
    }
}

__device__ __forceinline__ static inline void
dequantize_q5_K(const void* source, const int64_t block, float* destination, const int thread) {
    const block_q5_K* blocks = (const block_q5_K*)source;


    const int64_t lane  = thread / 16;
    const int64_t pair  = thread % 16;
    const int64_t group = 2 * lane;

    float* output = destination + 64 * lane + 2 * pair;

    const float dall = low_half(blocks[block].data.dm);
    const float dmin = high_half(blocks[block].data.dm);

    const uint8_t* low_codes  = blocks[block].qs + 32 * lane + 2 * pair;
    const uint8_t* high_codes = blocks[block].qh + 2 * pair;

    uint8_t group_scale, minimum;
    get_scale_min_k4(group + 0, blocks[block].scales, group_scale, minimum);
    const float d1 = dall * group_scale;
    const float m1 = dmin * minimum;
    get_scale_min_k4(group + 1, blocks[block].scales, group_scale, minimum);
    const float d2 = dall * group_scale;
    const float m2 = dmin * minimum;

    uint8_t high_mask = 1 << (2 * lane);
    output[0] =
        static_cast<float>(d1 * ((low_codes[0] & 0xF) + (high_codes[0] & high_mask ? 16 : 0)) - m1);
    output[1] =
        static_cast<float>(d1 * ((low_codes[1] & 0xF) + (high_codes[1] & high_mask ? 16 : 0)) - m1);
    high_mask <<= 1;
    output[32] =
        static_cast<float>(d2 * ((low_codes[0] >> 4) + (high_codes[0] & high_mask ? 16 : 0)) - m2);
    output[33] =
        static_cast<float>(d2 * ((low_codes[1] >> 4) + (high_codes[1] & high_mask ? 16 : 0)) - m2);
}

/* Q2_K: same value map as blocks_cpu.cpp. The products and the subtraction are rounded
 * separately (no FMA contraction) so the result matches the CPU decoder bit for bit. */
__device__ __forceinline__ static inline void
dequantize_q2_K(const void* source, const int64_t block, float* destination, const int thread) {
    const block_q2_K* blocks = (const block_q2_K*)source;
    const int64_t half       = thread / 32;
    const int64_t rest       = thread % 32;
    const float dall         = low_half(blocks[block].data.dm);
    const float dmin         = high_half(blocks[block].data.dm);
    const uint8_t codes      = blocks[block].qs[thread];
    for (int pair = 0; pair < 4; ++pair) {
        const uint8_t packed = blocks[block].scales[8 * half + 2 * pair + rest / 16];
        const float scale    = __fmul_rn(dall, static_cast<float>(packed & 0xF));
        const float minimum  = __fmul_rn(dmin, static_cast<float>(packed >> 4));
        const float product  = __fmul_rn(scale, static_cast<float>((codes >> (2 * pair)) & 3));
        destination[128 * half + 32 * pair + rest] = __fsub_rn(product, minimum);
    }
}

__device__ __forceinline__ static inline void
dequantize_q6_K(const void* source, const int64_t block, float* destination, const int thread) {
    const block_q6_K* blocks = (const block_q6_K*)source;

    const int64_t half_block  = thread / 32;
    const int64_t lane        = thread - 32 * half_block;
    const int64_t scale_index = 8 * half_block + lane / 16;

    float* output = destination + 128 * half_block + lane;

    const float scale = decode_half(blocks[block].d);

    const uint8_t* low_codes  = blocks[block].ql + 64 * half_block + lane;
    const uint8_t high_codes  = blocks[block].qh[32 * half_block + lane];
    const int8_t* group_scale = blocks[block].scales + scale_index;

    output[0]  = static_cast<float>(scale * group_scale[0] *
                                   ((int8_t)((low_codes[0] & 0xF) | (((high_codes >> 0) & 3) << 4)) -
                                    32));
    output[32] = static_cast<float>(scale * group_scale[2] *
                                    ((int8_t)((low_codes[32] & 0xF) | (((high_codes >> 2) & 3) << 4)) -
                                     32));
    output[64] = static_cast<float>(scale * group_scale[4] *
                                    ((int8_t)((low_codes[0] >> 4) | (((high_codes >> 4) & 3) << 4)) -
                                     32));
    output[96] = static_cast<float>(scale * group_scale[6] *
                                    ((int8_t)((low_codes[32] >> 4) | (((high_codes >> 6) & 3) << 4)) -
                                     32));
}

__device__ __forceinline__ static inline void dequantize_iq2_xxs(const void* source,
                                                                 const int64_t block_index,
                                                                 float* destination,
                                                                 const int thread) {

    const block_iq2_xxs* blocks = (const block_iq2_xxs*)source;

    const int64_t lane           = thread / 8;
    const int64_t block          = thread % 8;
    float* output                = destination + 32 * block + 8 * lane;
    const uint16_t* packed_codes = blocks[block_index].qs + 4 * block;
    const uint8_t* aux8          = (const uint8_t*)packed_codes;
    const uint8_t* grid          = (const uint8_t*)(iq2xxs_grid + aux8[lane]);
    const uint32_t aux32         = packed_codes[2] | (packed_codes[3] << 16);
    const float scale   = decode_half(blocks[block_index].d) * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * lane) & 127];
    for (int value = 0; value < 8; ++value) {
        output[value] =
            static_cast<float>(scale * grid[value] * (signs & kmask_iq2xs[value] ? -1.f : 1.f));
    }
}

__device__ __forceinline__ static inline void dequantize_iq2_xs(const void* source,
                                                                const int64_t block_index,
                                                                float* destination,
                                                                const int thread) {

    const block_iq2_xs* blocks = (const block_iq2_xs*)source;

    const int64_t lane           = thread / 8;
    const int64_t block          = thread % 8;
    float* output                = destination + 32 * block + 8 * lane;
    const uint16_t* packed_codes = blocks[block_index].qs + 4 * block;
    const uint8_t* grid          = (const uint8_t*)(iq2xs_grid + (packed_codes[lane] & 511));
    const float scale   = decode_half(blocks[block_index].d) *
                          (0.5f + ((blocks[block_index].scales[block] >> 4 * (lane / 2)) & 0xf)) *
                          0.25f;
    const uint8_t signs = ksigns_iq2xs[packed_codes[lane] >> 9];
    for (int value = 0; value < 8; ++value) {
        output[value] =
            static_cast<float>(scale * grid[value] * (signs & kmask_iq2xs[value] ? -1.f : 1.f));
    }
}

__device__ __forceinline__ static inline void dequantize_iq2_s(const void* source,
                                                               const int64_t block_index,
                                                               float* destination,
                                                               const int thread) {

    const block_iq2_s* blocks = (const block_iq2_s*)source;

    const int64_t lane  = thread / 8;
    const int64_t block = thread % 8;
    float* output       = destination + 32 * block + 8 * lane;
    const uint8_t* grid =
        (const uint8_t*)(iq2s_grid + (blocks[block_index].qs[4 * block + lane] |
                                      ((blocks[block_index].qh[block] << (8 - 2 * lane)) & 0x300)));
    const float scale   = decode_half(blocks[block_index].d) *
                          (0.5f + ((blocks[block_index].scales[block] >> 4 * (lane / 2)) & 0xf)) *
                          0.25f;
    const uint8_t signs = blocks[block_index].qs[QK_K / 8 + 4 * block + lane];
    for (int value = 0; value < 8; ++value) {
        output[value] =
            static_cast<float>(scale * grid[value] * (signs & kmask_iq2xs[value] ? -1.f : 1.f));
    }
}

__device__ __forceinline__ static inline void dequantize_iq3_xxs(const void* source,
                                                                 const int64_t block_index,
                                                                 float* destination,
                                                                 const int thread) {

    const block_iq3_xxs* blocks = (const block_iq3_xxs*)source;

    const int64_t lane          = thread / 8;
    const int64_t block         = thread % 8;
    float* output               = destination + 32 * block + 8 * lane;
    const uint8_t* packed_codes = blocks[block_index].qs + 8 * block;
    const uint16_t* gas         = (const uint16_t*)(blocks[block_index].qs + QK_K / 4) + 2 * block;
    const uint8_t* grid1        = (const uint8_t*)(iq3xxs_grid + packed_codes[2 * lane + 0]);
    const uint8_t* grid2        = (const uint8_t*)(iq3xxs_grid + packed_codes[2 * lane + 1]);
    const uint32_t aux32        = gas[0] | (gas[1] << 16);
    const float scale   = decode_half(blocks[block_index].d) * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * lane) & 127];
    for (int value = 0; value < 4; ++value) {
        output[value + 0] = static_cast<float>(scale * grid1[value] *
                                               (signs & kmask_iq2xs[value + 0] ? -1.f : 1.f));
        output[value + 4] = static_cast<float>(scale * grid2[value] *
                                               (signs & kmask_iq2xs[value + 4] ? -1.f : 1.f));
    }
}

__device__ __forceinline__ static inline void dequantize_iq3_s(const void* source,
                                                               const int64_t block_index,
                                                               float* destination,
                                                               const int thread) {

    const block_iq3_s* blocks = (const block_iq3_s*)source;

    const int64_t lane          = thread / 8;
    const int64_t block         = thread % 8;
    float* output               = destination + 32 * block + 8 * lane;
    const uint8_t* packed_codes = blocks[block_index].qs + 8 * block;
    const uint8_t* grid1 =
        (const uint8_t*)(iq3s_grid + (packed_codes[2 * lane + 0] |
                                      ((blocks[block_index].qh[block] << (8 - 2 * lane)) & 256)));
    const uint8_t* grid2 =
        (const uint8_t*)(iq3s_grid + (packed_codes[2 * lane + 1] |
                                      ((blocks[block_index].qh[block] << (7 - 2 * lane)) & 256)));
    const float scale   = decode_half(blocks[block_index].d) *
                          (1 + 2 * ((blocks[block_index].scales[block / 2] >> 4 * (block % 2)) & 0xf));
    const uint8_t signs = blocks[block_index].signs[4 * block + lane];
    for (int value = 0; value < 4; ++value) {
        output[value + 0] = static_cast<float>(scale * grid1[value] *
                                               (signs & kmask_iq2xs[value + 0] ? -1.f : 1.f));
        output[value + 4] = static_cast<float>(scale * grid2[value] *
                                               (signs & kmask_iq2xs[value + 4] ? -1.f : 1.f));
    }
}

__device__ __forceinline__ static inline void dequantize_iq1_s(const void* source,
                                                               const int64_t block_index,
                                                               float* destination,
                                                               const int thread) {

    const block_iq1_s* blocks = (const block_iq1_s*)source;

    const int64_t lane  = thread / 8;
    const int64_t block = thread % 8;
    float* output       = destination + 32 * block + 8 * lane;
    const float delta   = blocks[block_index].qh[block] & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
    const float scale =
        decode_half(blocks[block_index].d) * (2 * ((blocks[block_index].qh[block] >> 12) & 7) + 1);
    uint32_t grid32[2];
    grid32[0] = iq1s_grid_gpu[blocks[block_index].qs[4 * block + lane] |
                              (((blocks[block_index].qh[block] >> 3 * lane) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    const int8_t* codes = reinterpret_cast<const int8_t*>(grid32);
    for (int value = 0; value < 8; ++value) {
        output[value] = static_cast<float>(scale * (codes[value] - 1.0F + delta));
    }
}

__device__ __forceinline__ static inline void dequantize_iq1_m(const void* source,
                                                               const int64_t block_index,
                                                               float* destination,
                                                               const int thread) {

    const block_iq1_m* blocks = (const block_iq1_m*)source;

    const int64_t lane          = thread / 8;
    const int64_t block         = thread % 8;
    float* output               = destination + 32 * block + 8 * lane;
    const uint16_t* group_scale = (const uint16_t*)blocks[block_index].scales;
    iq1m_scale_t packed_scale;
    packed_scale.u16   = (group_scale[0] >> 12) | ((group_scale[1] >> 8) & 0x00f0) |
                         ((group_scale[2] >> 4) & 0x0f00) | (group_scale[3] & 0xf000);
    const int64_t ib16 = 2 * block + lane / 2;
    const float scale =
        decode_half(packed_scale.f16) * (2 * ((group_scale[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const float delta = blocks[block_index].qh[2 * block + lane / 2] & (0x08 << 4 * (lane % 2))
                            ? -IQ1M_DELTA
                            : IQ1M_DELTA;
    uint32_t grid32[2];
    grid32[0] =
        iq1s_grid_gpu[blocks[block_index].qs[4 * block + lane] |
                      (((blocks[block_index].qh[2 * block + lane / 2] >> 4 * (lane % 2)) & 7)
                       << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    const int8_t* codes = reinterpret_cast<const int8_t*>(grid32);
    for (int value = 0; value < 8; ++value) {
        output[value] = static_cast<float>(scale * (codes[value] - 1.0F + delta));
    }
}

__device__ __forceinline__ void decode_lane(QType format, const void* source, float* destination,
                                            int lane) {
    switch (format) {
    case QType::GGUF_Q8_0:
        if (lane < 32) {
            const auto* values = static_cast<const block_q8_0*>(source);
            destination[lane]  = decode_half(values->d) * values->qs[lane];
        }
        break;
    case QType::GGUF_IQ4_NL:
        if (lane < 16) {
            const auto* values     = static_cast<const block_iq4_nl*>(source);
            const auto scale       = decode_half(values->d);
            destination[lane]      = scale * kvalues_iq4nl[values->qs[lane] & 15];
            destination[lane + 16] = scale * kvalues_iq4nl[values->qs[lane] >> 4];
        }
        break;
    case QType::GGUF_MXFP4:
        if (lane < 16) {
            const auto* values     = static_cast<const block_mxfp4*>(source);
            const auto bits        = values->e < 2 ? 0x00200000U << values->e
                                                   : static_cast<uint32_t>(values->e - 1) << 23;
            const auto scale       = __uint_as_float(bits);
            destination[lane]      = scale * kvalues_mxfp4[values->qs[lane] & 15];
            destination[lane + 16] = scale * kvalues_mxfp4[values->qs[lane] >> 4];
        }
        break;
    case QType::GGUF_Q5_K:
        if (lane < 64) { dequantize_q5_K(source, 0, destination, lane); }
        break;
    case QType::GGUF_Q6_K:
        if (lane < 64) { dequantize_q6_K(source, 0, destination, lane); }
        break;
    case QType::GGUF_Q2_K:
        if (lane < 64) { dequantize_q2_K(source, 0, destination, lane); }
        break;
    case QType::GGUF_IQ2_XXS:
        if (lane < 32) { dequantize_iq2_xxs(source, 0, destination, lane); }
        break;
    case QType::GGUF_IQ2_XS:
        if (lane < 32) { dequantize_iq2_xs(source, 0, destination, lane); }
        break;
    case QType::GGUF_IQ2_S:
        if (lane < 32) { dequantize_iq2_s(source, 0, destination, lane); }
        break;
    case QType::GGUF_IQ3_XXS:
        if (lane < 32) { dequantize_iq3_xxs(source, 0, destination, lane); }
        break;
    case QType::GGUF_IQ3_S:
        if (lane < 32) { dequantize_iq3_s(source, 0, destination, lane); }
        break;
    case QType::GGUF_IQ1_S:
        if (lane < 32) { dequantize_iq1_s(source, 0, destination, lane); }
        break;
    case QType::GGUF_IQ1_M:
        if (lane < 32) { dequantize_iq1_m(source, 0, destination, lane); }
        break;
    default:
        break;
    }
}

}

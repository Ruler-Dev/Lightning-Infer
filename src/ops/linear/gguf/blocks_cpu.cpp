/* Adapted from NInfer 7c80f1553e41c207eff762073f74822accdc832b,
 * third_party/ggml-quants/src/ggml-cuda/dequantize.cuh (llama.cpp
 * a25c9865fe03c954c93fd755b5d79ae86ba99750), MIT licensed.
 * CPU adaptation: scalar FP32, explicit half conversion and signed IQ1 tables.
 * Q6_K and IQ3_S follow the same reference functions (dequantize_q6_K: (d * sc) * q;
 * dequantize_iq3_s: (d * (1 + 2 * scale)) * grid * sign), one FP32 rounding per multiply.
 * Original license: third_party/ggml-quants/LICENSE.
 */
#include "ops/linear/gguf/blocks_cpu.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

namespace infernix::ops::gguf {
namespace {

static_assert(std::endian::native == std::endian::little);

float decode_half(std::uint16_t word) {
    const auto exponent = (word >> 10) & 31;
    const auto mantissa = word & 1023;
    float magnitude;
    if (exponent == 0) {
        magnitude = std::ldexp(static_cast<float>(mantissa), -24);
    } else if (exponent == 31) {
        magnitude = std::bit_cast<float>(0x7F800000U | static_cast<std::uint32_t>(mantissa << 13));
    } else {
        magnitude = std::ldexp(1.0F + static_cast<float>(mantissa) / 1024.0F, exponent - 15);
    }
    return word & 0x8000 ? -magnitude : magnitude;
}

float low_half(std::uint32_t word) { return decode_half(static_cast<std::uint16_t>(word)); }

float high_half(std::uint32_t word) { return decode_half(static_cast<std::uint16_t>(word >> 16)); }

static inline void get_scale_min_k4(int value, const uint8_t* codes, uint8_t& scale,
                                    uint8_t& minimum) {
    if (value < 4) {
        scale   = codes[value] & 63;
        minimum = codes[value + 4] & 63;
    } else {
        scale   = (codes[value + 4] & 0xF) | ((codes[value - 4] >> 6) << 4);
        minimum = (codes[value + 4] >> 4) | ((codes[value - 0] >> 6) << 4);
    }
}

static inline void dequantize_q5_K(const void* source, const int64_t block, float* destination,
                                   const int thread) {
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

/* Q2_K, ggml-quants.c dequantize_row_q2_K: y = (d * (sc & 0xF)) * q - (dmin * (sc >> 4)), each
 * product rounded to FP32 before the subtraction. Block: scales[16], qs[64], FP16 d, FP16 dmin.
 * Byte b of qs holds four 2-bit codes; code j of byte 32 * n + r is value 128 * n + 32 * j + r
 * and uses scale 8 * n + 2 * j + r / 16. */
static inline void dequantize_q2_K(const void* source, const int64_t block, float* destination,
                                   const int thread) {
    const block_q2_K* blocks = (const block_q2_K*)source;
    const int64_t half       = thread / 32;
    const int64_t rest       = thread % 32;
    const float dall         = low_half(blocks[block].data.dm);
    const float dmin         = high_half(blocks[block].data.dm);
    const uint8_t codes      = blocks[block].qs[thread];
    for (int pair = 0; pair < 4; ++pair) {
        const uint8_t packed = blocks[block].scales[8 * half + 2 * pair + rest / 16];
        const float scale    = dall * static_cast<float>(packed & 0xF);
        const float minimum  = dmin * static_cast<float>(packed >> 4);
        const float product  = scale * static_cast<float>((codes >> (2 * pair)) & 3);
        destination[128 * half + 32 * pair + rest] = product - minimum;
    }
}

static inline void dequantize_q6_K(const void* source, const int64_t block, float* destination,
                                   const int thread) {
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

static inline void dequantize_iq2_xxs(const void* source, const int64_t block_index,
                                      float* destination, const int thread) {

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

static inline void dequantize_iq2_xs(const void* source, const int64_t block_index,
                                     float* destination, const int thread) {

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

static inline void dequantize_iq2_s(const void* source, const int64_t block_index,
                                    float* destination, const int thread) {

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

static inline void dequantize_iq3_xxs(const void* source, const int64_t block_index,
                                      float* destination, const int thread) {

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

static inline void dequantize_iq3_s(const void* source, const int64_t block_index,
                                    float* destination, const int thread) {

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

static inline void dequantize_iq1_s(const void* source, const int64_t block_index,
                                    float* destination, const int thread) {

    const block_iq1_s* blocks = (const block_iq1_s*)source;

    const int64_t lane  = thread / 8;
    const int64_t block = thread % 8;
    float* output       = destination + 32 * block + 8 * lane;
    const float delta   = blocks[block_index].qh[block] & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
    const float scale =
        decode_half(blocks[block_index].d) * (2 * ((blocks[block_index].qh[block] >> 12) & 7) + 1);
    const uint64_t grid = iq1s_grid[blocks[block_index].qs[4 * block + lane] |
                                    (((blocks[block_index].qh[block] >> 3 * lane) & 7) << 8)];
    const int8_t* codes = reinterpret_cast<const int8_t*>(&grid);
    for (int value = 0; value < 8; ++value) {
        output[value] = static_cast<float>(scale * (codes[value] + delta));
    }
}

static inline void dequantize_iq1_m(const void* source, const int64_t block_index,
                                    float* destination, const int thread) {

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
    const uint64_t grid =
        iq1s_grid[blocks[block_index].qs[4 * block + lane] |
                  (((blocks[block_index].qh[2 * block + lane / 2] >> 4 * (lane % 2)) & 7) << 8)];
    const int8_t* codes = reinterpret_cast<const int8_t*>(&grid);
    for (int value = 0; value < 8; ++value) {
        output[value] = static_cast<float>(scale * (codes[value] + delta));
    }
}

constexpr std::size_t largest_block =
    std::max({sizeof(block_q8_0), sizeof(block_iq4_nl), sizeof(block_mxfp4), sizeof(block_q5_K),
              sizeof(block_q6_K), sizeof(block_iq2_xxs), sizeof(block_iq2_xs), sizeof(block_iq2_s),
              sizeof(block_iq3_xxs), sizeof(block_iq3_s), sizeof(block_iq1_s),
              sizeof(block_iq1_m)});

}

void decode_blocks(QType format, std::span<const std::byte> encoded, std::span<float> decoded) {
    const auto block = gguf_block_shape(format);
    if (!block.elements || encoded.empty() || encoded.size() % block.bytes ||
        decoded.size() / block.elements != encoded.size() / block.bytes ||
        decoded.size() % block.elements) {
        throw std::invalid_argument(
            "GGUF decode requires exact whole blocks and matching output values");
    }
    for (std::size_t index = 0; index < encoded.size() / block.bytes; ++index) {
        alignas(std::max_align_t) std::array<std::byte, largest_block> aligned_block;
        std::memcpy(aligned_block.data(), encoded.data() + index * block.bytes, block.bytes);
        const auto* source = aligned_block.data();
        auto* destination  = decoded.data() + index * block.elements;
        if (format == QType::GGUF_Q8_0) {
            const auto* values = reinterpret_cast<const block_q8_0*>(source);
            const auto scale   = decode_half(values->d);
            for (int value = 0; value < 32; ++value) {
                destination[value] = scale * values->qs[value];
            }
        } else if (format == QType::GGUF_IQ4_NL) {
            const auto* values = reinterpret_cast<const block_iq4_nl*>(source);
            const auto scale   = decode_half(values->d);
            for (int value = 0; value < 16; ++value) {
                destination[value]      = scale * kvalues_iq4nl[values->qs[value] & 15];
                destination[value + 16] = scale * kvalues_iq4nl[values->qs[value] >> 4];
            }
        } else if (format == QType::GGUF_MXFP4) {
            const auto* values = reinterpret_cast<const block_mxfp4*>(source);
            const auto bits    = values->e < 2 ? 0x00200000U << values->e
                                               : static_cast<std::uint32_t>(values->e - 1) << 23;
            const auto scale   = std::bit_cast<float>(bits);
            for (int value = 0; value < 16; ++value) {
                destination[value]      = scale * kvalues_mxfp4[values->qs[value] & 15];
                destination[value + 16] = scale * kvalues_mxfp4[values->qs[value] >> 4];
            }
        } else {
            const auto threads =
                format == QType::GGUF_Q5_K || format == QType::GGUF_Q6_K ||
                        format == QType::GGUF_Q2_K
                    ? 64
                    : 32;
            for (int thread = 0; thread < threads; ++thread) {
                switch (format) {
                case QType::GGUF_Q5_K:
                    dequantize_q5_K(source, 0, destination, thread);
                    break;
                case QType::GGUF_Q6_K:
                    dequantize_q6_K(source, 0, destination, thread);
                    break;
                case QType::GGUF_Q2_K:
                    dequantize_q2_K(source, 0, destination, thread);
                    break;
                case QType::GGUF_IQ2_XXS:
                    dequantize_iq2_xxs(source, 0, destination, thread);
                    break;
                case QType::GGUF_IQ2_XS:
                    dequantize_iq2_xs(source, 0, destination, thread);
                    break;
                case QType::GGUF_IQ2_S:
                    dequantize_iq2_s(source, 0, destination, thread);
                    break;
                case QType::GGUF_IQ3_XXS:
                    dequantize_iq3_xxs(source, 0, destination, thread);
                    break;
                case QType::GGUF_IQ3_S:
                    dequantize_iq3_s(source, 0, destination, thread);
                    break;
                case QType::GGUF_IQ1_S:
                    dequantize_iq1_s(source, 0, destination, thread);
                    break;
                case QType::GGUF_IQ1_M:
                    dequantize_iq1_m(source, 0, destination, thread);
                    break;
                default:
                    throw std::invalid_argument("unsupported GGUF block decoder");
                }
            }
        }
    }
}

}

#pragma once

#include "core/dtype.h"

#include <cstdint>

namespace infernix {

enum class QType : std::uint16_t {
    Q4_G64_FP16         = 0,
    Q5_G64_FP16         = 1,
    Q6_G64_FP16         = 2,
    Q8_G32_FP16         = 3,
    BF16                = 4,
    FP32                = 5,
    INT32               = 6,
    NVFP4               = 7,
    FP8_E4M3FN_ROW_BF16 = 8,
    // ModelOpt NVFP4: E2M1 codes, E4M3FN scale per 16, FP32 *multiplier* per matrix.
    NVFP4_MUL = 9,
    GGUF_Q8_0 = 10,
    GGUF_Q5_K = 11,
    GGUF_IQ2_XXS = 12,
    GGUF_IQ2_XS = 13,
    GGUF_IQ3_XXS = 14,
    GGUF_IQ1_S = 15,
    GGUF_IQ4_NL = 16,
    GGUF_IQ2_S = 17,
    GGUF_IQ1_M = 18,
    GGUF_MXFP4 = 19,
    GGUF_Q6_K = 20,
    GGUF_IQ3_S = 21,
    GGUF_Q2_K = 22,
};

struct GgufBlockShape {
    std::uint32_t elements = 0;
    std::uint32_t bytes = 0;
};

[[nodiscard]] constexpr GgufBlockShape gguf_block_shape(QType format) {
    switch (format) {
    case QType::GGUF_Q8_0: return {32, 34};
    case QType::GGUF_Q5_K: return {256, 176};
    case QType::GGUF_IQ2_XXS: return {256, 66};
    case QType::GGUF_IQ2_XS: return {256, 74};
    case QType::GGUF_IQ3_XXS: return {256, 98};
    case QType::GGUF_IQ1_S: return {256, 50};
    case QType::GGUF_IQ4_NL: return {32, 18};
    case QType::GGUF_IQ2_S: return {256, 82};
    case QType::GGUF_IQ1_M: return {256, 56};
    case QType::GGUF_MXFP4: return {32, 17};
    case QType::GGUF_Q6_K: return {256, 210};
    case QType::GGUF_IQ3_S: return {256, 110};
    case QType::GGUF_Q2_K: return {256, 84};
    default: return {};
    }
}

[[nodiscard]] constexpr bool is_gguf(QType format) {
    return gguf_block_shape(format).elements != 0;
}

enum class QuantLayout : std::uint16_t {
    RowSplit            = 0,
    Contiguous          = 1,
    BlockScaleK16M128x4 = 2,
    RowScale            = 3,
    // nvfp4_expert_rg16_v1: [experts, hidden, intermediate] banks of 4 KiB-aligned expert
    // records in 144-byte row-group units, then an [experts, 3] FP32 multiplier plane.
    ExpertRg16 = 4,
    GgufBlocks = 5,
};

struct Weight {
    const void* payload            = nullptr;
    std::uint64_t payload_bytes    = 0;
    std::uint64_t high_plane_bytes = 0;
    QType qtype                    = QType::Q4_G64_FP16;
    std::uint32_t group_size       = 0;
    std::int32_t shape[4]          = {1, 1, 1, 1};
    std::int32_t padded_shape[4]   = {1, 1, 1, 1};
    std::uint32_t ndim             = 0;

    const void* qdata          = nullptr;
    const void* qhigh          = nullptr;
    const void* scales         = nullptr;
    std::int32_t n             = 0;
    std::int32_t k             = 0;
    std::int32_t group         = 0;
    QuantLayout layout         = QuantLayout::RowSplit;
    DType scale_dtype          = DType::FP32;
    std::int32_t scale_ne[4]   = {1, 1, 1, 1};
    std::int64_t scale_nb[4]   = {0, 0, 0, 0};
    float weight_scale_divisor = 0.0F;
    float input_scale_divisor  = 0.0F;
};

} // namespace infernix

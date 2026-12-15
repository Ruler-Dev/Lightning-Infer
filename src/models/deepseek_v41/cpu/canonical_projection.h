#pragma once

#include "core/weight.h"

#include <cstddef>
#include <cfenv>
#include <cstdint>
#include <span>

namespace infernix::models::deepseek_v41::cpu {

// Workers per call, the calling thread included (INFERNIX_DEEPSEEK_CPU_WORKERS). A 12-core
// Ryzen 9 5900X keeps one core for the CUDA host threads; results do not depend on the count.
inline constexpr unsigned canonical_projection_max_workers = 11;

// Formats of the canonical CPU expert path: IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S
// (256-value blocks) and MXFP4 (32-value blocks). K must be a multiple of 256 for all of them;
// a 256-column "superblock" of a row is one block, or eight consecutive MXFP4 blocks.
[[nodiscard]] constexpr bool canonical_cpu_format(QType format) noexcept {
    switch (format) {
    case QType::GGUF_IQ1_M:
    case QType::GGUF_IQ2_XXS:
    case QType::GGUF_IQ2_XS:
    case QType::GGUF_IQ2_S:
    case QType::GGUF_IQ3_XXS:
    case QType::GGUF_IQ3_S:
    case QType::GGUF_MXFP4: return true;
    default: return false;
    }
}

// Packed bytes of 256 consecutive values of one row.
[[nodiscard]] constexpr std::size_t canonical_superblock_bytes(QType format) noexcept {
    const auto block = gguf_block_shape(format);
    return block.elements ? std::size_t{block.bytes} * (256 / block.elements) : 0;
}

// Canonical lane stride: the GPU projection gives lane l (of 64) the values l, l + 64, ... of
// every block, so a 256-value block uses all 64 lanes (stride 64) while a 32-value MXFP4 block
// uses lanes 0..31 only (lane l takes l + 32 j along the row; lanes 32..63 stay +0).
[[nodiscard]] constexpr std::size_t canonical_lane_stride(QType format) noexcept {
    return gguf_block_shape(format).elements < 64 ? gguf_block_shape(format).elements : 64;
}

[[nodiscard]] bool canonical_projection_avx2_available() noexcept;

// AVX2, FMA3, BMI1/BMI2 and OS YMM state: required by the fused register-resident path.
[[nodiscard]] bool canonical_fused_avx2_available() noexcept;

void canonical_projection_avx2(QType format, std::span<const std::byte> packed_rows_nk,
                               std::span<const std::uint16_t> input_tk,
                               std::span<float> output_tn, std::size_t rows_n,
                               std::size_t columns_k, std::size_t tokens_t,
                               unsigned workers = 1, bool fast_blocks = false);

// The same projection through the fused register-resident row kernel and the persistent CPU team
// (canonical_fused.h, canonical_team.h): bitwise equal to canonical_projection_avx2 for every
// format, shape, token count and worker count. Same operand contract and rejections.
void canonical_projection_fused_avx2(QType format, std::span<const std::byte> packed_rows_nk,
                                     std::span<const std::uint16_t> input_tk,
                                     std::span<float> output_tn, std::size_t rows_n,
                                     std::size_t columns_k, std::size_t tokens_t,
                                     unsigned workers = 1);

namespace detail {

class CanonicalFloatEnvironment {
public:
    CanonicalFloatEnvironment();
    ~CanonicalFloatEnvironment();
    CanonicalFloatEnvironment(const CanonicalFloatEnvironment&) = delete;
    CanonicalFloatEnvironment& operator=(const CanonicalFloatEnvironment&) = delete;

private:
    std::fenv_t saved_environment_{};
    unsigned saved_mxcsr_;
};

}

}

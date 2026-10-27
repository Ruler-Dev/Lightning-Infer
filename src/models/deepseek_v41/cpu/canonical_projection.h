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

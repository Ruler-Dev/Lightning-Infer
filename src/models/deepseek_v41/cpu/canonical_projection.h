#pragma once

#include "core/weight.h"

#include <cstddef>
#include <cfenv>
#include <cstdint>
#include <span>

namespace infernix::models::deepseek_v41::cpu {

inline constexpr unsigned canonical_projection_max_workers = 6;

[[nodiscard]] bool canonical_projection_avx2_available() noexcept;

void canonical_projection_avx2(QType format, std::span<const std::byte> packed_rows_nk,
                               std::span<const std::uint16_t> input_tk,
                               std::span<float> output_tn, std::size_t rows_n,
                               std::size_t columns_k, std::size_t tokens_t,
                               unsigned workers = 1, bool fast_blocks = false);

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

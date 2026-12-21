// Mistral 5 routed experts on the CPU (AVX2), for experts resident in host RAM.
//
// accumulated = sum_e weight_e * down_e(sqrelu(up_e(latent)))
//
// Nano NVFP4_MUL projections store E2M1 pairs, then one E4M3 scale per 16 weights, then a
// float multiplier. Activations stay FP32. For GGUF IQ2_XXS and Q2_K matrices the
// activation is quantized once to Q8_K and every row is an integer dot product (the llama.cpp AVX2
// kernels of third_party/ggml-cpu-kernels), so the result is close to, not bitwise equal to, the
// GPU path, exactly like DwarfStar's and llama.cpp's CPU inference. FP32 matrices (synthetic test
// models) use plain FP32 dot products. Rows are independent, so the worker count never changes
// the result.
#pragma once

#include "core/weight.h"

#include <cstddef>
#include <span>
#include <vector>

namespace infernix::models::mistral5::cpu {

struct ExpertView {
    QType up_format, down_format;
    const std::byte* up;   // [width][latent], row-major stored blocks
    const std::byte* down; // [latent][width]
    float weight;
};

[[nodiscard]] constexpr bool expert_format(QType format) noexcept {
    return format == QType::NVFP4_MUL || format == QType::GGUF_IQ2_XXS || format == QType::GGUF_Q2_K || format == QType::FP32;
}
[[nodiscard]] bool available() noexcept; // AVX2, FMA3, F16C
// Wakes parked workers ahead of a run (cheap, never changes results).
void prepare(unsigned workers);

class ExpertLane {
public:
    // latent and width are multiples of 256; clamp <= 0 disables the tanh clamp.
    ExpertLane(std::size_t latent, std::size_t width, float clamp, std::size_t max_experts);
    // One token. The result overwrites accumulated.
    void run(std::span<const ExpertView> experts, const float* latent, float* accumulated,
             unsigned workers);
    // Two contiguous latent vectors and outputs. Each route list retains its
    // own reduction order. Empty lists produce zero vectors.
    void run_pair(std::span<const ExpertView> first, std::span<const ExpertView> second,
                  const float* latent, float* accumulated, unsigned workers);

    // Up to four NVFP4 rows share one pair of worker phases.
    void run_nano_window(std::span<const std::vector<ExpertView>> routes, const float* latent,
                         float* accumulated, unsigned workers);

    std::size_t latent() const noexcept { return latent_; }
    std::size_t width() const noexcept { return width_; }

private:
    void run_batch(std::span<const ExpertView> first, std::span<const ExpertView> second,
                   const float* latent, float* accumulated, unsigned workers, std::size_t tokens);
    std::size_t latent_, width_, max_experts_;
    float clamp_;
    std::size_t sample_round_ = 0, nonzero_ = 0, zero_groups_ = 0, groups_seen_ = 0;
    std::vector<std::byte> q_latent_, q_hidden_;
    std::vector<float> hidden_, out_;
};

namespace detail {
int iq2_mode() noexcept;
// Optional second input shares the decoded weights. Outputs begin at the first requested row.
void nano_rows(const std::byte* matrix, std::size_t columns, std::size_t first, std::size_t last,
               const float* x, float* out, const float* x2 = nullptr, float* out2 = nullptr) noexcept;
// out[r - first] = dot(row r, x) for r in [first, last); q is the Q8_K activation (unused for FP32).
void rows(QType format, const std::byte* matrix, std::size_t columns, const float* x,
          const std::byte* q, std::size_t first, std::size_t last, float* out) noexcept;
void nano_reduce(std::span<const ExpertView> list, const float* rows, float* output) noexcept;
void sqrelu(float* x, std::size_t count, float clamp) noexcept;
[[nodiscard]] std::size_t row_bytes(QType format, std::size_t columns) noexcept;
} // namespace detail

} // namespace infernix::models::mistral5::cpu

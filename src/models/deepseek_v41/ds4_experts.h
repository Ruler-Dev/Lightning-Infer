#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <span>

namespace infernix::models::deepseek_v41 {

/**
 * Routed experts with the ds4 (antirez/ds4, MIT, see third_party/ds4/IMPORTS.md) integer-dot
 * kernels: BF16 input -> Q8_1, fused gate+up+clamped SwiGLU (* router weight) -> Q8_1 mid,
 * down projection with the ordered sum over the top_k slots of each token.
 *
 * out[:, t] = sum_s weight[t*top_k+s] * down_s(SwiGLU(gate_s x_t, up_s x_t)), FP32 [hidden, T].
 * Not bitwise to ExpertBlock (activations are quantized to Q8_1 as in llama.cpp / ds4);
 * opt-in via INFERNIX_DEEPSEEK_DS4_EXPERTS=1.
 *
 * experts: tokens * top_k {gate, up, down} original GgufBlocks weights, one entry per
 * (token, slot), all with the same formats (gate/up IQ1_M | IQ2_XXS | IQ2_XS | Q8_0, down
 * likewise; the kernel header also serves Q2_K, which Infernix has no QType for), gate/up [width, hidden], down [hidden, width], width % 256 == 0,
 * hidden % 256 == 0, tokens * top_k <= 48. weights: device FP32 [tokens * top_k] or nullptr
 * (all ones). workspace: device bytes >= ds4_experts_workspace_bytes(). Returns false without
 * launching when a format/shape is not served.
 */
struct Ds4ExpertWeights {
    const Weight* gate;
    const Weight* up;
    const Weight* down;
};

[[nodiscard]] std::size_t ds4_experts_workspace_bytes(int hidden, int width, int tokens, int top_k);

[[nodiscard]] bool ds4_experts_supported(const Weight& gate, const Weight& down);

[[nodiscard]] bool ds4_routed_experts(const Tensor& input, std::span<const Ds4ExpertWeights> experts,
                                      int top_k, const float* weights, float limit,
                                      void* workspace, std::size_t workspace_bytes,
                                      Tensor& output, cudaStream_t stream);

// Decode (one token, BF16 input [hidden, 1]): several experts in one launch set, each
// unweighted result written to its own FP32 column [hidden, 1] (columns[i] for experts[i]),
// e.g. the VRAM-resident routes of a layer; the caller keeps its per-route combine.
[[nodiscard]] bool ds4_expert_columns(const Tensor& input, std::span<const Ds4ExpertWeights> experts,
                                      std::span<Tensor* const> columns, float limit,
                                      void* workspace, std::size_t workspace_bytes,
                                      cudaStream_t stream);

// Process-wide switch: INFERNIX_DEEPSEEK_DS4_EXPERTS (default 0), read once.
[[nodiscard]] bool ds4_experts_enabled();

} // namespace infernix::models::deepseek_v41

#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <span>

namespace infernix::ops::detail {

/**
 * GEMV v2 (WP4): bandwidth-oriented exact T=1 projection for original GGUF blocks of
 * IQ2_XXS, IQ2_XS, IQ1_M (routed experts), Q5_K and Q8_0 (shared expert, attention
 * projections, head). Private implementation detail of the Weight overload of
 * projection_fp32 (include/infernix/ops/projection_fp32.h stays the semantic authority).
 *
 * Bitwise contract: every FP32 output equals ops::projection_fp32 (GGUF linear_dispatch:
 * same decoded FP32 weights, 64 virtual lanes with lane v accumulating columns v, v+64,
 * v+128, v+192 of every 256-value block (v < 32 of every 32-value Q8_0 block) in block order
 * with separate RN multiply and add, shfl_down 16..1 tree per 32-lane half, then half0 +
 * half1) and therefore the gguf_decode_fast projection kernel at T=1. Results do not depend
 * on the GPU, SM count, grid, CTA or on which other problems share a grouped launch.
 * See gemv_v2_kernel.cuh for the mapping and for the exactness argument of the Fused decode.
 *
 * Operands: original contiguous GgufBlocks (no scales/qhigh planes), qdata 16-byte aligned,
 * N * (K / block) * block_bytes a multiple of 16 and contained in payload; BF16 input [K, 1]
 * and FP32 output [N, 1], contiguous, 16-byte aligned; all ranges of one problem disjoint.
 * K * 4 bytes of activation must fit in shared memory with the format tables (K <= ~23000).
 * Anything else returns false without launching, and the caller keeps its current path.
 * No allocation, workspace, synchronization or state beyond a per-device one-time
 * cudaFuncSetAttribute; explicit streams and CUDA Graph capture are supported.
 */
enum class GemvV2Mode {
    Off,   // never used by try_gguf_projection_fp32 (default)
    Fused, // exact single-rounding decode (FFMA computes canonical single products exactly)
    Plain, // canonical decode with RN multiplies/adds only (no FFMA in the kernel)
};

// Process-wide mode: INFERNIX_DEEPSEEK_GEMV_V2 = 0 (Off, default) | 1 (Fused) | 2 (Plain),
// read once on first use; set_gguf_gemv_v2_mode overrides it (tests, ProgramOptions wiring).
[[nodiscard]] GemvV2Mode gguf_gemv_v2_mode();
void set_gguf_gemv_v2_mode(GemvV2Mode mode);

[[nodiscard]] bool gguf_gemv_v2_supports(QType format);

// One projection with an explicit mode (Off returns false).
[[nodiscard]] bool try_gguf_gemv_v2(const Tensor& input, const Weight& weight, Tensor& output,
                                    cudaStream_t stream, GemvV2Mode mode);
// Same with the process-wide mode.
[[nodiscard]] bool try_gguf_gemv_v2(const Tensor& input, const Weight& weight, Tensor& output,
                                    cudaStream_t stream);

// Grouped launch: up to 16 problems sharing the format and K (e.g. gate+up of one or several
// experts, the shared expert's gate+up, the 8 output_a groups, several experts' down
// projections with their own inputs). One kernel launch; every output is bitwise the
// single-problem result. All-or-nothing: returns false without launching if any problem is
// not served (the caller then runs its per-problem path).
struct GgufGemvProblem {
    const Weight* weight;
    const Tensor* input;
    Tensor* output;
};
[[nodiscard]] bool try_gguf_gemv_v2_grouped(std::span<const GgufGemvProblem> problems,
                                            cudaStream_t stream, GemvV2Mode mode);
[[nodiscard]] bool try_gguf_gemv_v2_grouped(std::span<const GgufGemvProblem> problems,
                                            cudaStream_t stream);

} // namespace infernix::ops::detail

#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

/**
 * Private implementation candidate of the Weight overload of projection_fp32;
 * the semantic authority remains include/infernix/ops/projection_fp32.h.
 *
 * Returns false, without inspecting tensors or launching CUDA, for formats other
 * than GGUF_IQ1_M, GGUF_IQ2_XXS, GGUF_IQ2_XS, GGUF_IQ2_S, GGUF_IQ3_XXS, GGUF_IQ3_S,
 * GGUF_MXFP4, GGUF_Q5_K, GGUF_Q6_K and GGUF_Q8_0. For a supported format, malformed views throw
 * invalid_argument before launch; success enqueues the projection and returns true.
 * Original contiguous embedded-scale blocks, BF16 x[K,T], FP32 out[N,T], N,T>0,
 * K>0 divisible by the format block width (32 for MXFP4 and Q8_0, otherwise 256).
 * x/out are contiguous and 16-byte aligned; qdata is at least 2-byte aligned
 * (4 for Q5_K) and contained in payload; Q6_K (210-byte blocks, FP16 d at byte 208) and
 * IQ3_S (110-byte blocks) use 2-byte alignment. MXFP4 retains its 17-byte block stride;
 * Q8_0 uses 34-byte blocks: a 2-byte FP16 scale followed by 32 signed int8 codes.
 * All three active ranges disjoint. Every positive T, including decode/verify 1..6.
 * No workspace, allocation, synchronization, repacking, activation quantization,
 * or state; caller owns device storage/lifetimes and current-device selection.
 * T=2..6 specializes a register accumulator per column and decodes each stored
 * weight once for all columns. T=1 and larger T retain the independent-column kernel.
 * Explicit streams and CUDA Graph capture/replay are supported.
 *
 * Numeric seam: decode stored scales/codes to FP32 without BF16 narrowing;
 * widen BF16 x exactly, multiply and accumulate separately in round-to-nearest
 * FP32, write FP32. No FMA. Column results do not depend on T, column position,
 * CTA scheduling or physical/numerics SM count. The candidate retains the current
 * GGUF linear_dispatch lane association/reduction, including its non-FMA policy;
 * equality to that baseline is an additional regression check, not the oracle.
 *
 * Oracle: complete FP64 dot of independently decoded represented weights and
 * BF16 values. For finite inputs/products/accumulations, the existing normal-range
 * acceptance bound is abs(error) <= sum(abs(w*x))*K*2^-24. Gradual-underflow probes
 * additionally allow (K+1)*2^-150, independently of baseline bitwise comparisons.
 * This is an unqualified candidate until both GPU conformance and measurements.
 *
 * With INFERNIX_DEEPSEEK_GEMV_V2 != 0 (see gemv_v2.h), T=1 problems of IQ2_XXS, IQ2_XS,
 * IQ1_M, Q5_K and Q8_0 that GEMV v2 serves are launched there instead (bitwise identical
 * results); everything else (including IQ2_S, IQ3_XXS, IQ3_S, Q6_K, MXFP4) keeps the kernels
 * of this file. The grouped output_a entry below
 * routes its 8 groups to one v2 launch in that case.
 */
[[nodiscard]] bool try_gguf_projection_fp32(const Tensor& input, const Weight& weight,
                                            Tensor& output, cudaStream_t stream,
                                            bool use_gemv_v2 = true);

/**
 * The same kernels for FP32 activations x[K,T] (contiguous, 16-byte aligned; the K*T*4 bytes
 * take part in the disjointness check), never GEMV v2. Each product is decoded weight times the
 * FP32 activation, accumulated in RN FP32 without FMA in the lane association of
 * gguf::linear_kernel's FP32-input path, so every column is bitwise the GGUF projection_fp32
 * result for FP32 x (linear_dispatch) while T=2..6 decodes each stored weight once. Same formats
 * (others return false without inspection); malformed views throw before launch.
 */
[[nodiscard]] bool try_gguf_projection_fp32_float_input(const Tensor& input, const Weight& weight,
                                                        Tensor& output, cudaStream_t stream);

/**
 * Private, unqualified DeepSeek output_a T=1 candidate, never selected by public
 * or Model dispatch. Only Q5_K is supported (other formats return false without
 * tensor inspection). Exactly groups=8, N=1024, K=4096: weight.n=groups*N,
 * contiguous original weight [groups*N,K], distinct BF16 input [K,groups],
 * FP32 output [N,groups]. Invalid geometry/storage throws before CUDA launch.
 * Uses one kernel with the existing T=1 lane association, RN separate FP32
 * multiply/add and reduction; each group must match its independent baseline
 * bitwise and satisfy the independent FP64 oracle bound described above.
 * Same alignment, payload containment and active-range disjointness contract,
 * applied to the entire grouped weight. No allocation, repacking, workspace,
 * state or synchronization; explicit-stream graph capture/replay supported.
 */
[[nodiscard]] bool try_gguf_grouped_projection_fp32(const Tensor& input, const Weight& weight,
                                                    Tensor& output, int groups, cudaStream_t stream,
                                                    bool use_gemv_v2 = true);
}

#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

/**
 * Op: sqrt-softplus biased expert routing.
 * Math: s[e,t] = sqrt(log(1 + exp(logits[e,t]))). Select top_k experts by
 * s[e,t] + bias[e], descending, with lower expert ID first on equal scores.
 * ids[k,t] is the selected ID; weights[k,t] = scale * s[ids[k,t],t] /
 * (sum_j s[ids[j,t],t] + 1e-20). Bias affects selection, not normalization.
 * Shapes/domain: contiguous FP32 logits [E,T], FP32 bias [E], I32 ids [top_k,T],
 * FP32 weights [top_k,T]; 1 <= E <= 512, 1 <= top_k <= min(E,8), every positive T.
 * Inputs and scale are finite; scale >= 0. Floating-point score evaluation can
 * change near-tied rankings; exact ties choose the lower ID. Weights use FP32
 * evaluation with an FP64 formula oracle, absolute/relative tolerance 2e-6.
 * Effects: writes ids and weights only; operands must not overlap.
 * Workspace: none. Execution: asynchronous on stream, CUDA Graph capture supported.
 */
void sqrt_softplus_topk(const Tensor& logits, const Tensor& bias, std::int32_t top_k, float scale,
                        Tensor& ids, Tensor& weights, cudaStream_t stream);

/**
 * Op: clamped SwiGLU with optional grouped input scale.
 * Math: for row r and feature i, a = scale[floor(r / rows_per_scale)] or 1;
 * g = BF16_RNE(input[i,r] * a), u = BF16_RNE(input[W+i,r] * a), then
 * out[i,r] = BF16_RNE(SiLU(min(g,limit)) * clamp(u,-limit,limit)). The two input
 * BF16 casts are semantic activation boundaries. The gate has no lower clamp.
 * Shapes/domain: FP32 input [2W,R], BF16 out [W,R], every positive W,R; contiguous
 * feature axes and nonoverlapping columns, including pitched views. Optional
 * contiguous FP32 scale [ceil(R / rows_per_scale)], rows_per_scale > 0.
 * Finite inputs/products, finite limit > 0; scalar values use FP32 representation.
 * Numeric: FP64 formula after the semantic casts, final BF16 rounding; acceptance
 * is relative 1/256 plus absolute 1e-6. No weight or activation quantization.
 * Effects: writes out only; operands must not overlap. Workspace: none.
 * Execution: asynchronous on stream, CUDA Graph capture supported.
 */
void clamped_swiglu(const Tensor& input, float limit, const Tensor* scale,
                    std::int32_t rows_per_scale, Tensor& out, cudaStream_t stream);

/**
 * FP32 SwiGLU variant: g=input[i,r]*a, u=input[W+i,r]*a, then
 * out=SiLU(min(g,limit))*clamp(u,-limit,limit), without BF16 activation casts.
 * Same input/scale geometry as clamped_swiglu, FP32 out [W,R].
 * Optional contiguous FP32 output_scale [R] multiplies each completed product
 * before storage, with a separate FP32 multiplication (no activation cast).
 * FP64 formula oracle: 3e-6 absolute plus 3e-6 relative error for finite products.
 * Disjoint operands, no allocation/workspace, stream ordered and capture safe.
 */
void clamped_swiglu_fp32(const Tensor& input, float limit, const Tensor* scale,
                         std::int32_t rows_per_scale, Tensor& out, cudaStream_t stream,
                         const Tensor* output_scale = nullptr);

}

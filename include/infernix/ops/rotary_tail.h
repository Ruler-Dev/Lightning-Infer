#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

/**
 * Op: adjacent-pair rotation of a head's final R features.
 * First v=BF16_RNE(input). For each adjacent tail pair (a,b), angle is the semantic
 * FP32_RNE(float(position[t])*frequency[pair]); negate it for inverse rotation.
 * out_pair=BF16_RNE((a*cos(angle)-b*sin(angle),a*sin(angle)+b*cos(angle))).
 * Unrotated features are the exact v words. There is no RMS normalization here.
 * Shapes/domain: FP32/BF16 input [D,H,T], BF16 out [D,H,T], I32 positions [T],
 * FP32 frequency [R/2]; positive even D,R<=D, positive H,T. Finite represented
 * values, BF16 casts and angles. Feature/head axes contiguous, pitched tokens
 * permitted. Frequencies may include any already-prepared positional scaling.
 * Numeric: FP64 trig/rotation oracle at the represented semantic angle, error <=
 * abs(ideal)/256 + 2e-6*(1+abs(a)+abs(b)). Unrotated casts are exact.
 * Effects: writes out only; exact input==out alias permitted for BF16, otherwise
 * operands disjoint. No allocation/workspace; stream/capture compatible.
 */
void rotary_tail(const Tensor& input, const Tensor& positions, const Tensor& frequency,
                 std::int32_t rotary_dim, bool inverse, Tensor& out, cudaStream_t stream);

/**
 * FP32 variant: FP32 input/out [D,H,T], no BF16 casts before or after rotation.
 * Same geometry and semantic FP32 angle as rotary_tail. Unrotated words are exact.
 * Independent FP64 rotation oracle: 3e-6*(1+abs(a)+abs(b)) absolute error.
 * Exact in-place alias allowed; otherwise disjoint. Workspace: none; no allocation.
 * Execution: stream ordered and CUDA Graph capture safe.
 */
void rotary_tail_fp32(const Tensor& input, const Tensor& positions, const Tensor& frequency,
                      std::int32_t rotary_dim, bool inverse, Tensor& out, cudaStream_t stream);

}

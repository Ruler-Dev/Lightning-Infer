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

}

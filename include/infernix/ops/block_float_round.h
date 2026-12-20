#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

enum class BlockFloatRounding { E4M3_E8M0, E2M1_E8M0, E2M1_E4M3 };

/**
 * Op: block-floating activation rounding, returning represented values in BF16.
 * For each group, let a=max(abs(input)). E4M3_E8M0 groups have 32 values and
 * s=pow2ceil(fl32(max(a,1e-4)*fl32(1/448))). E2M1_E8M0 groups have 32 values and
 * s=pow2ceil(fl32(max(a,fl32(6*2^-126))*fl32(1/6))). E2M1_E4M3 groups have 16
 * values and s=E4M3_RNE(min(fl32(max(a,6*2^-9)/6),448)).
 * out=BF16_RNE(fl32(round_format(clamp(fl32(input/s),-limit,limit))*s)),
 * with limit=448 for E4M3, 6 for E2M1, round-to-nearest-even and finite saturation.
 * All fl32 operations use IEEE round-to-nearest-even. Zero signs are preserved.
 * Shapes/domain: BF16 input/out [D,T], D a positive multiple of the group size,
 * T positive, finite represented inputs. Feature axes contiguous, pitched columns
 * permitted. IEEE overflow to infinity of the reconstructed result is retained.
 * Numeric: exact encoded rounding of represented inputs, independently enumerated
 * FP64 codebook oracle. No weights are modified or requantized.
 * Effects: writes out only; exact input==out alias permitted, other operands disjoint.
 * Workspace: none; no allocation, stream ordered, CUDA Graph capture supported.
 */
void block_float_round(const Tensor& input, BlockFloatRounding rounding, Tensor& out,
                       cudaStream_t stream);

/**
 * FP32 input variant with no pre-rounding. Same group/scale/codebook formula as
 * block_float_round; FP32 out retains the reconstructed values without BF16 casts.
 * BF16 out is allowed only for E4M3_E8M0 KV storage; its represented values are
 * exact when finite and BF16-representable. Same shapes and stream contract.
 * Exact in-place alias is allowed only for identical FP32 input/output views;
 * BF16 output and all other operands must be disjoint.
 * Independent enumerated-codebook oracle, exact encoded rounding on FP32 input.
 */
void block_float_round_fp32(const Tensor& input, BlockFloatRounding rounding,
                            Tensor& out, cudaStream_t stream);

}

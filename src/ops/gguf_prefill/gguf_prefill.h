#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace infernix::ops::detail {

/**
 * Private projection_fp32 implementation candidate; not a model-facing Op.
 * out[n,t] = sum_k float(BF16 input[k,t]) * decode_fp32(weight[n,k]).
 * Original contiguous GGUF blocks with embedded scales, a two-dimensional Weight,
 * BF16 input and FP32 output with positive token pitches are required.
 * Supports IQ1_M, IQ2_XXS, IQ2_XS, Q5_K, IQ2_S, IQ3_XXS, MXFP4, Q6_K, IQ3_S.
 * All operands and scratch are disjoint device ranges; input/weights are read-only.
 * Only logical output elements are written. Scratch has 256-byte alignment and
 * remains live, exclusively stream-ordered, through the last enqueued kernel.
 * slab_rows is a positive execution resource, not a semantic chunk size.
 * No allocation, synchronization, device query, caching or graph lifecycle occurs.
 * Three exact TF32 terms retain the entire decoded FP32 weight; extreme/subnormal
 * pairs use FP32 FMA. Accumulation association differs from the scalar baseline.
 * See README.md for the finite/no-overflow error contract and qualification gates.
 */
[[nodiscard]] std::size_t gguf_prefill_workspace_bytes(const Weight& weight, int slab_rows = 64);

void gguf_prefill(const Tensor& input, const Weight& weight, Tensor& out, void* workspace,
                  std::size_t workspace_bytes, cudaStream_t stream, int slab_rows = 64);

} // namespace infernix::ops::detail

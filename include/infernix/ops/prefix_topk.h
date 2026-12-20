#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

/**
 * Op: exact top-k selection from visible score prefixes.
 * FP32 scores [W,T], I32 counts [T], I32 out [K,T], positive W,T,K.
 * Only scores[0..counts[t]) are visible; counts are caller-validated in [0,W].
 * NaN and -infinity are excluded, +infinity is selectable, both zeros tie.
 * Select greatest scores, resolving ties by lower source index; emit selected
 * indices in ascending index order and pad unused output slots with -1.
 * No floating-point arithmetic changes scores. Output is exact versus a full
 * stable score sort. Feature axes contiguous, pitched token columns permitted.
 * Effects: writes out only; disjoint operands. No allocation or workspace;
 * stream ordered, CUDA Graph compatible, batch/column results bit-identical.
 */
void prefix_topk(const Tensor& scores, const Tensor& counts, Tensor& out, cudaStream_t stream);

/**
 * Op: exact top-block candidate mask over visible score prefixes.
 * Same scores/counts domain as prefix_topk, positive block_size and keep.
 * A visible block's score is the maximum of its selectable scores. The final
 * visible block is always included, even if all its scores are excluded; choose
 * up to keep-1 other blocks by descending maximum, ties by lower block index.
 * I32 mask [ceil(ceil(W/block_size)/32),T] stores unsigned bit words, with
 * bit b%32 of word b/32 set for selected block b; all other bits are zero.
 * Caller-owned FP32 scratch [ceil(W/block_size),T]; writes the visible block
 * maxima, last visible maximum +infinity; other scratch entries are untouched.
 * Exact output versus full block reduction/sort. Counts=0 gives an empty mask.
 * Contiguous feature axes, pitched token columns. All operands disjoint. No
 * allocation; stream ordered, CUDA Graph compatible and batch independent.
 */
void prefix_block_candidates(const Tensor& scores, const Tensor& counts, std::int32_t block_size,
                             std::int32_t keep, Tensor& mask, Tensor& scratch, cudaStream_t stream);

}

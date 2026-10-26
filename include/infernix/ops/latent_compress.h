#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

/**
 * Op: causal pair pooling and RMS-normalized latent rows.
 * FP32 values [D,T], norm [D], I32 positions/sequences [T], BF16 out [D,T].
 * Positive D<=512,T, finite eps>0, ratio 1 or 2, nonnegative positions.
 * Ratio 1: pooled=BF16_RNE(values[:,t]). No logits/tails are supplied.
 * Ratio 2 requires FP32 logits [D,T], old_values/old_logits [D,R,B], R,B>0,
 * sequences in [0,B). Even positions produce a zero row. For odd position p,
 * source 1 is the current row. Source 0 is the immediately preceding input row
 * if it has the same sequence and position p-1, otherwise that sequence's old
 * tail slot (p-1)%R. Caller supplies the named old tail rows.
 * Per feature, pool=v0*softmax(s0,s1)[0]+v1*softmax(s0,s1)[1], then
 * pooled=BF16_RNE(FP32_RNE(pool)). Both ratios produce
 * out=BF16_RNE(FP32_RNE(pooled*norm/sqrt(mean_d(pooled^2)+eps))).
 * Pooling/RMS arithmetic uses FP64. Independent FP64 oracle after the explicit
 * pooled cast: error <= abs(ideal)/256+2e-6*(1+abs(ideal)) for finite outputs.
 * Inputs, pooled BF16 values and normalized products are finite. Contiguous
 * feature/row axes; pitched token/sequence axes allowed. No state is mutated.
 * Disjoint operands, no allocation/workspace, stream/graph compatible. Batch
 * results are independent when the same predecessor value/logit is supplied.
 */
void latent_compress(const Tensor& values, const Tensor* logits, const Tensor& norm,
                     const Tensor& positions, const Tensor& sequences, std::int32_t ratio,
                     const Tensor* old_values, const Tensor* old_logits, float eps, Tensor& out,
                     cudaStream_t stream);

/**
 * Op: exact paired FP32 sequence-ring assignment from selected source rows.
 * FP32 values/logits [D,T], I32 positions/sequences [T], I32 source_rows [N],
 * FP32 tail_values/tail_logits [D,R,B], positive D,T,N,R,B. Each source row i
 * writes both planes to [d,positions[i]%R,sequences[i]]. IDs and sequence/position
 * values are caller-validated; destination slots must be distinct in the call.
 * All FP32 bits, including NaN payloads, are copied exactly; unselected slots and
 * padding are untouched. Feature/row axes contiguous; token/sequence pitches
 * allowed. All operands disjoint. No allocation, stream/graph compatible.
 * Caller chooses the committed row set; this Op owns no frontier or rollback.
 */
void paired_ring_write(const Tensor& values, const Tensor& logits, const Tensor& positions,
                       const Tensor& sequences, const Tensor& source_rows, Tensor& tail_values,
                       Tensor& tail_logits, cudaStream_t stream);

} // namespace infernix::ops

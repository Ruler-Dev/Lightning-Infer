#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

enum class SparseMqaPrecision { fp64, fp32 };

/**
 * Op: causal-window multi-query attention with selected compressed keys/values.
 * Each query head attends the window positions max(0,p-W+1)..p, read from ring
 * slot position%R of its sequence, then every nonnegative selected row from the
 * optional compressed bank. The key is also the value. A sink logit contributes
 * exp(sink[head]) to the denominator and zero to the numerator.
 * score[row]=scale*sum_d(query[d,head,t]*key[d,row,sequence[t]]).
 * out=BF16_RNE(sum_rows(softmax(score with sink)*key)). Repeated selected rows
 * have repeated mass; -1 slots are ignored, without terminating the list.
 * Shapes/domain: BF16 query/out [D,H,T], window [D,R,B], optional compressed
 * [D,C,B] with selected I32 [K,T], I32 positions/sequences [T], FP32 sinks [H].
 * D=1..512, positive H,T,R,B, 1<=W<=R. positions>=0; sequence in [0,B), selected
 * entries -1 or [0,C). C,K positive when supplied; bank/list must both be present
 * or both absent. Finite inputs, scale and sinks. Caller has populated the named
 * window/selected rows; visibility of compressed rows is represented by the list.
 * Feature/head or feature/row axes contiguous, pitched token/sequence axes allowed.
 * Numeric: explicit FP64 (default) or FP32 dot products and stable softmax
 * accumulation. FP32 requires its unscaled dot partials, scaled scores and
 * online weighted sums to remain representable as finite FP32 values; the
 * FP64 profile retains the full finite BF16 input domain. Independent FP64
 * closed-form oracle, pointwise error
 * <= 2e-6+abs(ideal)/256 after BF16 storage for either arithmetic profile.
 * Effects: writes out only; operands disjoint from out. No allocation/workspace;
 * stream ordered, CUDA Graph compatible, batch/column results bit-identical.
 */
void sparse_mqa(const Tensor& query, const Tensor& window, const Tensor& positions,
                const Tensor& sequences, const Tensor& sinks, std::int32_t window_size,
                const Tensor* compressed, const Tensor* selected, float scale, Tensor& out,
                cudaStream_t stream, SparseMqaPrecision precision = SparseMqaPrecision::fp64);

/**
 * FP32 query/out variant with original BF16 represented window/selected KV rows.
 * Same geometry, visibility, sink and alias contracts as sparse_mqa; query/out
 * are FP32 [D,H,T]. FP64 dot/softmax accumulation, FP32 final storage only.
 * Independent FP64 closed-form oracle: 3e-6 absolute plus 3e-6 relative error.
 * No allocation/workspace; stream ordered and CUDA Graph compatible.
 */
void sparse_mqa_fp32(const Tensor& query, const Tensor& window, const Tensor& positions,
                     const Tensor& sequences, const Tensor& sinks, std::int32_t window_size,
                     const Tensor* compressed, const Tensor* selected, float scale,
                     Tensor& out, cudaStream_t stream);

/**
 * Op: exact BF16 row assignment to sequence rings.
 * bank[d,positions[t]%R,sequences[t]]=rows[d,t], BF16 rows [D,T], bank [D,R,B],
 * I32 positions/sequences [T], positive extents and nonnegative positions.
 * Features/rows contiguous, pitched token/sequence axes permitted. Named slots
 * must be distinct within the call; rows and bank are disjoint. Only named bank
 * slots are written, with exact bits. No allocation/workspace; stream/capture safe.
 */
void mqa_ring_write(const Tensor& rows, const Tensor& positions, const Tensor& sequences,
                    Tensor& bank, cudaStream_t stream);

}

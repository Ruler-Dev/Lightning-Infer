#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

/**
 * Op: visible-prefix weighted ReLU multi-head query/key scores.
 * BF16 query [D,H,T], keys [D,C,B], FP32 weights [H,T], I32 counts/sequences [T],
 * FP32 out [C,T]. Positive extents, D<=128, H<=32; counts in [0,C];
 * sequences in [0,B), all caller-validated. Finite inputs and scale, including
 * represented FP32 scaled weights. For every visible row j<count[t]:
 * out[j,t]=FP32_RNE(sum_h max(sum_d(query[d,h,t]*keys[d,j,sequence[t]]),0)
 *                              * FP32_RNE(weights[h,t]*scale)).
 * Optional I32 candidates [ceil(ceil(C/block_size)/32),T], positive block_size:
 * a zero bit for block j/block_size writes -infinity instead of computing j.
 * Rows j>=count[t] are untouched. Dot/sum arithmetic uses FP64, with IEEE FP32
 * storage conversion (including signed overflow). For finite outputs, pointwise
 * FP64 oracle bound is abs(ideal)*2^-24+2^-150+2e-12*sum_h(abs(scaled_weight[h])*
 * sum_d(abs(query[d,h,t]*key[d,j,sequence[t]]))). No narrowed/requantized weights.
 * Feature/head and feature/row axes contiguous; token/sequence pitches allowed.
 * Effects: writes visible output only; disjoint operands. No workspace/allocation;
 * stream ordered, CUDA Graph compatible, batch/column results bit-identical.
 * Optional maximum_count=-1 schedules full capacity (default); otherwise it is a
 * caller-proven upper bound on every count[t], in [0,C]. Only that prefix is
 * scheduled, with identical arithmetic, visibility and untouched output suffix.
 */
void weighted_relu_scores(const Tensor& query, const Tensor& weights, const Tensor& keys,
                          const Tensor& counts, const Tensor& sequences, float scale,
                          const Tensor* candidates, std::int32_t block_size, Tensor& out,
                          cudaStream_t stream, std::int32_t maximum_count = -1);

/**
 * Process-wide schedule switch (DeepSeek ProgramToggles::index_score_int, set by the program at
 * construction and by every runtime option update; initial value from
 * INFERNIX_DEEPSEEK_INDEX_SCORE_INT=1 for standalone users): each head's dot is summed exactly
 * in integer fixed point when the FP64 path is provably exact (bitwise the same result), the
 * FP64 path otherwise. Read at launch time.
 */
void set_weighted_relu_scores_exact_integer(bool enabled) noexcept;
bool weighted_relu_scores_exact_integer() noexcept;

}

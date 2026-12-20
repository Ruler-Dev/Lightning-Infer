#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {

/**
 * Op (private, DeepSeek-V4.1 residual guard): first non-finite layer flag
 *
 * Math / indexing:
 *   if any element of `values` is +-Inf or NaN (exponent field all ones):
 *       *first' = min(*first, index)
 *   otherwise *first is unchanged.
 *
 * Logical shapes:
 *   `values` is one contiguous FP32 tensor of any positive element count; `first` is one device
 *   int32 word that the caller initializes (INT32_MAX means "no non-finite layer seen").
 *
 * Numeric:
 *   Reads `values` only (bit test, independent of fast-math flags); never writes it. The flag is
 *   an atomic minimum, so the word holds the smallest flagged index whatever the launch order.
 *
 * Effects:
 *   One launch on `stream`, stream ordered. No host synchronization.
 */
void record_first_nonfinite(const Tensor& values, std::int32_t index, std::int32_t* first,
                            cudaStream_t stream);

} // namespace infernix::ops::detail

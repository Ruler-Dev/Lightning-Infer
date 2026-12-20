#pragma once

#include "infernix/ops/sparse_mqa.h"

namespace infernix::ops::detail {

void sparse_mqa_candidate(bool uniform_normalization, const Tensor& query, const Tensor& window,
                          const Tensor& positions, const Tensor& sequences, const Tensor& sinks,
                          std::int32_t window_size, const Tensor* compressed,
                          const Tensor* selected, float scale, Tensor& out, cudaStream_t stream,
                          bool fp32 = false, bool partitioned_fp32 = false,
                          bool fp64_one_warp = false, bool fp64_partitioned = false);

}

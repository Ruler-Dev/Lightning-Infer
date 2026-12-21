#pragma once

#include <cuda_runtime_api.h>

namespace infernix::models::mistral5::kernels {

// Row-major out[tokens, rows] = x[tokens, cols] * bf16[rows, cols]^T.
void nano_dense(const void* bf16, int rows, int cols, const float* x, float* out,
                int tokens, cudaStream_t stream, bool tensor = false);

} // namespace infernix::models::mistral5::kernels

#pragma once

#include <cuda_runtime_api.h>

namespace infernix::models::mistral5::kernels {

// Greedy over each full row. Lowest ID wins ties.
void nano_pick(const float* logits, int vocab, int tokens, int* picks, cudaStream_t stream);

void nano_gather(const void* weights, const int* ids, int count, int cols, void* out, cudaStream_t stream);

// Row-major out[tokens, rows] = x[tokens, cols] * bf16[rows, cols]^T.
void nano_dense(const void* bf16, int rows, int cols, const float* x, float* out,
                int tokens, cudaStream_t stream, bool tensor = false, int mode = 1);

} // namespace infernix::models::mistral5::kernels

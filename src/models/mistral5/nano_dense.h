#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>

namespace infernix::models::mistral5::kernels {

// MXFP8 experiment. Rows must be multiples of 16, columns multiples of 32.
constexpr std::size_t mx8_size(int rows, int cols) { return std::size_t(rows) * (cols / 32) * 33; }
constexpr std::size_t mx8_input_size(int cols) { return std::size_t(cols / 32) * 288; }
void nano_mx8_pack(const void* bf16, int rows, int cols, void* packed, cudaStream_t stream);
void nano_mx8_unpack(const void* packed, int rows, int cols, void* bf16, cudaStream_t stream);
void nano_mx8(const void* packed, int rows, int cols, const float* x, float* out, int tokens,
              void* input, cudaStream_t stream);

// Greedy over each full row. Lowest ID wins ties.
void nano_pick(const float* logits, int vocab, int tokens, int* picks, cudaStream_t stream, float* probabilities = nullptr);

void nano_gather(const void* weights, const int* ids, int count, int cols, void* out, cudaStream_t stream);

// Row-major out[tokens, rows] = x[tokens, cols] * bf16[rows, cols]^T.
void nano_dense(const void* bf16, int rows, int cols, const float* x, float* out,
                int tokens, cudaStream_t stream, bool tensor = false, int mode = 1);

} // namespace infernix::models::mistral5::kernels

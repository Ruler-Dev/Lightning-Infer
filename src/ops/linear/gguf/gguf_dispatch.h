#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace infernix::ops::gguf {

void decode_blocks_cuda(QType format, const void* encoded, std::size_t bytes, float* decoded,
                        std::size_t values, cudaStream_t stream);

void linear_dispatch(const Tensor& input, const Weight& weight, Tensor& output,
                     cudaStream_t stream);

void gather_dispatch(const Tensor& ids, const Weight& weight, Tensor& output, cudaStream_t stream);

void validate_matrix_shape(QType format, std::int32_t rows, std::int32_t columns);

}

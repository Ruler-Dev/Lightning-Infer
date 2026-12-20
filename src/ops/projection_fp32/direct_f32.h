#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void projection_direct_f32(const Tensor& input, const Weight& weight, Tensor& out,
                           cudaStream_t stream);

}

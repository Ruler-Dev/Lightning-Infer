#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace infernix::models::deepseek_v41 {

class ExpertBlock {
public:
    ExpertBlock(Weight gate, Weight up, Weight down, float limit, bool fast_projection = false);

    void execute(const Tensor& input, Tensor& gate_up, Tensor& activation, Tensor& output,
                 cudaStream_t stream) const;

private:
    Weight gate_, up_, down_;
    float limit_;
    bool fast_projection_;
};

} // namespace infernix::models::deepseek_v41

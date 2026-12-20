#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace infernix::models::deepseek_v41 {

class ExpertBlock {
public:
    ExpertBlock(Weight gate, Weight up, Weight down, float limit, bool fast_projection = false);

    // batch_columns (decode-shaped verification, ProgramToggles::verify_lean): for 2..6
    // columns, gate and up each run as one projection of all columns (the GGUF projections'
    // columns are bitwise independent of T, see gguf_decode_fast/projection.h) instead of one
    // projection per column; `output` [hidden, T] is their scratch before the down projection.
    void execute(const Tensor& input, Tensor& gate_up, Tensor& activation, Tensor& output,
                 cudaStream_t stream, int gemv_v2_mode = 0, bool batch_columns = false) const;

    const Weight& gate() const noexcept { return gate_; }
    const Weight& up() const noexcept { return up_; }
    const Weight& down() const noexcept { return down_; }
    float limit() const noexcept { return limit_; }

private:
    Weight gate_, up_, down_;
    float limit_;
    bool fast_projection_;
};

} // namespace infernix::models::deepseek_v41

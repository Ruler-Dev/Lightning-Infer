#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::models::deepseek_v41 {

class EngramBlock {
public:
    EngramBlock(Weight projection, Tensor gate, std::int32_t streams, float eps);

    [[nodiscard]] std::int32_t rows_per_token() const noexcept { return projection_.k / 256; }

    void execute(const Weight& packed_rows, const Tensor& row_ids, Tensor& residual,
                 Tensor& row_vectors, Tensor& keys_values, cudaStream_t stream,
                 int gemv_v2_mode = 0) const; // nonzero: GEMV v2 projection (bitwise) at T=1

    // execute() in two parts (the same kernels in the same order on the same inputs, so the
    // residual is bitwise execute()'s): project() gathers and projects the rows of `tokens`
    // tokens into keys_values (it does not read the residual, so it may run earlier, e.g. while
    // the previous layer waits); gate() mixes keys_values into the residual.
    void project(const Weight& packed_rows, const Tensor& row_ids, int tokens,
                 Tensor& row_vectors, Tensor& keys_values, cudaStream_t stream,
                 int gemv_v2_mode = 0) const;
    void gate(const Tensor& keys_values, Tensor& residual, cudaStream_t stream) const;

private:
    Weight projection_;
    Tensor gate_;
    std::int32_t streams_, hidden_;
    float eps_;
};

}
